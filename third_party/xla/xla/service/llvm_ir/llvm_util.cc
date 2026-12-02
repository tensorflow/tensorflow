/* Copyright 2017 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/service/llvm_ir/llvm_util.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OwningOpRef.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/primitive_util.h"
#include "xla/service/dump.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/llvm_ir/llvm_type_conversion_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/profiler/lib/scoped_annotation.h"

namespace xla {
namespace llvm_ir {

namespace {

// Note, this function is only useful in an insertion context; in a global
// (e.g. constants) context it will CHECK fail.
llvm::Module* ModuleFromIRBuilder(llvm::IRBuilderBase* b) {
  auto block = CHECK_NOTNULL(b->GetInsertBlock());
  auto fn = CHECK_NOTNULL(block->getParent());
  auto module = CHECK_NOTNULL(fn->getParent());
  return module;
}

PrimitiveType PrimitiveTypeFromIrIntegerType(
    llvm::IntegerType* type, bool default_to_signed_for_integers) {
  // PRED (boolean) is typically a 1-bit integer.
  if (type->getBitWidth() == 1) {
    return PRED;
  }

  // LLVM's llvm::IntegerType (e.g., i8, i32) does not distinguish between
  // signed and unsigned types by itself. The interpretation (signed/unsigned)
  // depends on the operations using these types (e.g., sdiv vs. udiv).
  // The 'default_to_signed_for_integers' flag helps make a choice here.
  switch (type->getBitWidth()) {
    case 8:
      return default_to_signed_for_integers ? S8 : U8;
    case 16:
      return default_to_signed_for_integers ? S16 : U16;
    case 32:
      return default_to_signed_for_integers ? S32 : U32;
    case 64:
      return default_to_signed_for_integers ? S64 : U64;
    default:
      return PRIMITIVE_TYPE_INVALID;
  }
}

std::optional<PrimitiveType> PrimitiveComplexTypeFromIrStructType(
    llvm::StructType* struct_type) {
  // XLA C64 is typically represented as an LLVM struct {float, float}.
  // XLA C128 is typically represented as an LLVM struct {double, double}.
  if (struct_type->getNumElements() == 2) {
    llvm::Type* el_type0 = struct_type->getElementType(0);
    llvm::Type* el_type1 = struct_type->getElementType(1);
    if (el_type0->isFloatTy() && el_type1->isFloatTy()) {
      return C64;  // Complex64
    }
    if (el_type0->isDoubleTy() && el_type1->isDoubleTy()) {
      return C128;  // Complex128
    }
  }
  return std::nullopt;
}

}  // namespace

llvm::CallInst* EmitCallToIntrinsic(
    llvm::Intrinsic::ID intrinsic_id, absl::Span<llvm::Value* const> operands,
    absl::Span<llvm::Type* const> overloaded_types, llvm::IRBuilderBase* b,
    absl::string_view name) {
  llvm::Module* module = ModuleFromIRBuilder(b);
  llvm::Function* intrinsic = llvm::Intrinsic::getOrInsertDeclaration(
      module, intrinsic_id, AsArrayRef(overloaded_types));
  return b->CreateCall(intrinsic, AsArrayRef(operands), AsStringRef(name));
}

llvm::Value* EmitFloatMax(llvm::Value* lhs_value, llvm::Value* rhs_value,
                          llvm::IRBuilderBase* b, bool enable_fast_min_max,
                          absl::string_view name) {
  if (b->getFastMathFlags().noNaNs() || enable_fast_min_max) {
    auto cmp = b->CreateFCmpUGE(lhs_value, rhs_value);
    return b->CreateSelect(cmp, lhs_value, rhs_value, AsStringRef(name));
  }
  return llvm_ir::EmitCallToIntrinsic(llvm::Intrinsic::maximum,
                                      {lhs_value, rhs_value},
                                      {lhs_value->getType()}, b);
}

llvm::Value* EmitFloatMin(llvm::Value* lhs_value, llvm::Value* rhs_value,
                          llvm::IRBuilderBase* b, bool enable_fast_min_max,
                          absl::string_view name) {
  if (b->getFastMathFlags().noNaNs() || enable_fast_min_max) {
    auto cmp = b->CreateFCmpULE(lhs_value, rhs_value);
    return b->CreateSelect(cmp, lhs_value, rhs_value, AsStringRef(name));
  }
  return llvm_ir::EmitCallToIntrinsic(llvm::Intrinsic::minimum,
                                      {lhs_value, rhs_value},
                                      {lhs_value->getType()}, b);
}

llvm::Type* PrimitiveTypeToIrType(PrimitiveType element_type,
                                  llvm::LLVMContext& context) {
  switch (element_type) {
    case S1:
    case U1:
      return llvm::Type::getIntNTy(context, 1);
    case S2:
    case U2:
      return llvm::Type::getIntNTy(context, 2);
    case S4:
    case U4:
      return llvm::Type::getIntNTy(context, 4);
    case PRED:
    case S8:
    case U8:
      return llvm::Type::getInt8Ty(context);
    case S16:
    case U16:
      return llvm::Type::getInt16Ty(context);
    case F4E2M1FN:
      return llvm::Type::getIntNTy(context, 4);
    case F8E5M2:
    case F8E5M2FNUZ:
    case F8E4M3:
    case F8E4M3FN:
    case F8E4M3B11FNUZ:
    case F8E4M3FNUZ:
    case F8E3M4:
    case F8E8M0FNU:
    case F8E5M3FNU:
      // We represent F8 as an int since there is no LLVM F8 dtype.
      return llvm::Type::getInt8Ty(context);
    case BF16:
      return llvm::Type::getBFloatTy(context);
    case F16:
      return llvm::Type::getHalfTy(context);
    case S32:
    case U32:
      return llvm::Type::getInt32Ty(context);
    case S64:
    case U64:
      return llvm::Type::getInt64Ty(context);
    case F32:
      return llvm::Type::getFloatTy(context);
    case F64:
      return llvm::Type::getDoubleTy(context);
    case C64: {
      auto cplx_t = llvm::StructType::getTypeByName(context, "complex64");
      if (cplx_t == nullptr) {
        // C++ standard dictates the memory layout of std::complex is contiguous
        // real followed by imaginary. C++11 section 26.4 [complex.numbers]:
        // If z is an lvalue expression of type cv std::complex<T> then the
        // expression reinterpret_cast<cv T(&)[2]>(z) shall be well-formed,
        // reinterpret_cast<cv T(&)[2]>(z)[0] shall designate the real part of
        // z, and reinterpret_cast<cv T(&)[2]>(z)[1] shall designate the
        // imaginary part of z.
        return llvm::StructType::create(
            {llvm::Type::getFloatTy(context), llvm::Type::getFloatTy(context)},
            "complex64", /*isPacked=*/true);
      }
      return cplx_t;
    }
    case C128: {
      auto cplx_t = llvm::StructType::getTypeByName(context, "complex128");
      if (cplx_t == nullptr) {
        return llvm::StructType::create({llvm::Type::getDoubleTy(context),
                                         llvm::Type::getDoubleTy(context)},
                                        "complex128", /*isPacked=*/true);
      }
      return cplx_t;
    }  // A Tuple contains an array of pointers. Use i8*.
    case TUPLE:
    // An Opaque is like a void*, use i8*.
    case OPAQUE_TYPE:
      return llvm::PointerType::getUnqual(context);
    case TOKEN:
      // Tokens do not have a physical representation, but the compiler needs
      // some placeholder type, so use int8_t*.
      return llvm::PointerType::getUnqual(context);
    default:
      LOG(FATAL) << "unsupported type " << element_type;
  }
}

PrimitiveType PrimitiveTypeFromIrType(llvm::Type* type,
                                      bool default_to_signed_for_integers) {
  if (!type) {
    return PRIMITIVE_TYPE_INVALID;
  }

  // If it's a vector type, XLA PrimitiveType refers to the element type.
  // So, we get the underlying element type for further checks.
  if (type->isVectorTy()) {
    type = llvm::cast<llvm::VectorType>(type)->getElementType();
  }

  // Floating-point types
  if (type->isHalfTy()) {
    return F16;
  }
  if (type->isBFloatTy()) {
    return BF16;
  }
  if (type->isFloatTy()) {
    return F32;
  }
  if (type->isDoubleTy()) {
    return F64;
  }

  if (type->isIntegerTy()) {
    return PrimitiveTypeFromIrIntegerType(llvm::cast<llvm::IntegerType>(type),
                                          default_to_signed_for_integers);
  }

  if (type->isStructTy()) {
    if (auto result = PrimitiveComplexTypeFromIrStructType(
            llvm::cast<llvm::StructType>(type))) {
      return *result;
    }
  }

  if (type->isPointerTy()) {
    return OPAQUE_TYPE;
  }

  return PRIMITIVE_TYPE_INVALID;
}

absl::StatusOr<std::unique_ptr<llvm::Module>> CloneModuleToContext(
    const llvm::Module& module, llvm::LLVMContext& context,
    absl::string_view module_id) {
  llvm::SmallString<0> bitcode;
  llvm::raw_svector_ostream stream(bitcode);
  llvm::WriteBitcodeToFile(module, stream);
  llvm::Expected<std::unique_ptr<llvm::Module>> clone = llvm::parseBitcodeFile(
      llvm::MemoryBufferRef(bitcode.str(), AsStringRef(module_id)), context);
  if (!clone) {
    return Internal("Failed to clone LLVM module %s into a new context: %s",
                    module.getModuleIdentifier(),
                    llvm::toString(clone.takeError()));
  }
  return std::move(*clone);
}

void SetAlignmentMetadataForLoad(llvm::LoadInst* load, uint64_t alignment) {
  llvm::LLVMContext& context = load->getContext();
  llvm::Type* int64_ty = llvm::Type::getInt64Ty(context);
  llvm::Constant* alignment_constant =
      llvm::ConstantInt::get(int64_ty, alignment);
  llvm::MDBuilder metadata_builder(context);
  auto* alignment_metadata =
      metadata_builder.createConstant(alignment_constant);
  load->setMetadata(llvm::LLVMContext::MD_align,
                    llvm::MDNode::get(context, alignment_metadata));
}

void SetDereferenceableMetadataForLoad(llvm::LoadInst* load,
                                       uint64_t dereferenceable_bytes) {
  llvm::LLVMContext& context = load->getContext();
  llvm::Type* int64_ty = llvm::Type::getInt64Ty(context);
  llvm::Constant* dereferenceable_bytes_constant =
      llvm::ConstantInt::get(int64_ty, dereferenceable_bytes);
  llvm::MDBuilder metadata_builder(context);
  auto* dereferenceable_bytes_metadata =
      metadata_builder.createConstant(dereferenceable_bytes_constant);
  load->setMetadata(llvm::LLVMContext::MD_dereferenceable,
                    llvm::MDNode::get(context, dereferenceable_bytes_metadata));
}

llvm::Instruction* AddRangeMetadata(int32_t lower, int32_t upper,
                                    llvm::Instruction* inst,
                                    llvm::Module* module) {
  llvm::LLVMContext& context = inst->getParent()->getContext();
  llvm::IntegerType* int_type = llvm::Type::getInt32Ty(context);
  if (llvm::Triple(module->getTargetTriple()).isSPIROrSPIRV()) {
    // SPIRV builtins might return int of varying widths
    int_type = llvm::dyn_cast<llvm::IntegerType>(inst->getType());
    if (!int_type) {
      return inst;
    }
  }
  inst->setMetadata(
      llvm::LLVMContext::MD_range,
      llvm::MDNode::get(context,
                        {llvm::ConstantAsMetadata::get(
                             llvm::ConstantInt::get(int_type, lower)),
                         llvm::ConstantAsMetadata::get(
                             llvm::ConstantInt::get(int_type, upper))}));
  return inst;
}

mlir::OwningOpRef<mlir::ModuleOp> CreateMlirModuleOp(
    mlir::Location loc, std::optional<llvm::StringRef> name) {
  return mlir::OwningOpRef<mlir::ModuleOp>(
      /*ALLOW_MLIR_MODULE_OP_CREATE*/ mlir::ModuleOp::create(std::move(loc),
                                                             std::move(name)));
}

std::string SanitizeFunctionName(std::string function_name) {
  // The backend with the strictest requirements on function names is NVPTX, so
  // we sanitize to its requirements.
  //
  // A slightly stricter version of the NVPTX requirements is that names match
  // /[a-zA-Z_$][a-zA-Z0-9_$]*/, with the exception that the names "_" and "$"
  // are illegal.

  // Sanitize chars in function_name.
  absl::c_transform(function_name, function_name.begin(), [](char c) {
    if (absl::ascii_isalnum(c) || c == '_' || c == '$') {
      return c;
    }
    return '_';
  });

  // Ensure the name isn't empty.
  if (function_name.empty()) {
    function_name = "__unnamed";
  }

  // Ensure the name doesn't start with a number.
  if (!function_name.empty() && absl::ascii_isdigit(function_name[0])) {
    function_name.insert(function_name.begin(), '_');
  }

  // Ensure the name isn't "_" or "$".
  if (function_name == "_" || function_name == "$") {
    function_name += '_';
  }

  return function_name;
}

llvm::FastMathFlags GetCpuFastMathFlags(const HloModuleConfig& module_config) {
  llvm::FastMathFlags flags;
  const auto& options = module_config.debug_options();
  if (!options.xla_cpu_enable_fast_math()) {
    return flags;
  }
  // Fast implies AllowReassoc, NoInfs, NoNaNs, NoSignedZeros, AllowReciprocal,
  // AllowContract, and ApproxFunc.
  flags.setFast();
  flags.setNoNaNs(!options.xla_cpu_fast_math_honor_nans());
  flags.setNoInfs(!options.xla_cpu_fast_math_honor_infs());
  flags.setAllowReciprocal(!options.xla_cpu_fast_math_honor_division());
  flags.setApproxFunc(!options.xla_cpu_fast_math_honor_functions());
  return flags;
}

void SetAllowContractOnFpArithmetic(llvm::Module& module) {
  for (llvm::Function& function : module) {
    if (function.hasFnAttribute(kNoFpContractAttr)) {
      continue;
    }
    for (llvm::Instruction& instruction : llvm::instructions(function)) {
      const unsigned opcode = instruction.getOpcode();
      if (opcode == llvm::Instruction::FAdd ||
          opcode == llvm::Instruction::FSub ||
          opcode == llvm::Instruction::FMul) {
        instruction.setHasAllowContract(true);
      }
    }
  }
}

void SinkContractableFMulToFAddFSub(llvm::Module& module) {
  for (llvm::Function& function : module) {
    for (llvm::Instruction& instruction : llvm::instructions(function)) {
      const unsigned opcode = instruction.getOpcode();
      if ((opcode != llvm::Instruction::FAdd &&
           opcode != llvm::Instruction::FSub) ||
          !instruction.hasAllowContract()) {
        continue;
      }
      for (llvm::Value* operand : instruction.operands()) {
        auto* fmul = llvm::dyn_cast<llvm::BinaryOperator>(operand);
        // `fmul` is an operand of `instruction` and has exactly one use, so it
        // dominates and (being in the same block) precedes `instruction`.
        // Moving it forward therefore never disturbs the iteration above.
        if (fmul != nullptr && fmul->getOpcode() == llvm::Instruction::FMul &&
            fmul->hasAllowContract() && fmul->hasOneUse() &&
            fmul->getParent() == instruction.getParent() &&
            fmul->getNextNode() != &instruction) {
          fmul->moveBefore(instruction.getIterator());
        }
      }
    }
  }
}

void DumpIrIfEnabled(const HloModule& hlo_module,
                     const llvm::Module& llvm_module, bool optimized,
                     absl::string_view filename_suffix) {
  if (!DumpingEnabledForHloModule(hlo_module) ||
      !DumpingEnabledForEmitter("llvm", hlo_module.config().debug_options())) {
    return;
  }
  tsl::profiler::ScopedAnnotation annotation([&] {
    return absl::StrFormat("XlaDumpLlvmIr:#module=%s,program_id=%d#",
                           hlo_module.name(), hlo_module.unique_id());
  });
  // We can end up compiling different modules with the same name when using
  // XlaJitCompiledCpuFunction::Compile.  Avoid overwriting IR files previously
  // dumped from the same process in such cases.
  std::string suffix =
      absl::StrCat(filename_suffix, filename_suffix.empty() ? "" : ".", "ir-",
                   optimized ? "with" : "no", "-opt");
  DumpToFileInDirOrStdout(hlo_module, "", absl::StrCat(suffix, ".ll"),
                          DumpToString(&llvm_module));
}

}  // namespace llvm_ir
}  // namespace xla
