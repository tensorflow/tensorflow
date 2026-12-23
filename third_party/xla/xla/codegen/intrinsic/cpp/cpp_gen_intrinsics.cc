/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/codegen/intrinsic/cpp/cpp_gen_intrinsics.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Analysis/VectorUtils.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/BinaryFormat/Magic.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/IR/Argument.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/DiagnosticPrinter.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalValue.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Use.h"
#include "llvm/IR/Value.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Linker/IRMover.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TypeSize.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include "xla/codegen/intrinsic/cpp/atan_ll.h"
#include "xla/codegen/intrinsic/cpp/custom_cpp_intrinsics_ll.h"
#include "xla/codegen/intrinsic/cpp/exp2_ll.h"
#include "xla/codegen/intrinsic/cpp/trig_ll.h"
#include "xla/codegen/intrinsic/cpp/ynnpack_binary_ll.h"
#include "xla/codegen/intrinsic/cpp/ynnpack_unary_ll.h"
#include "xla/codegen/intrinsic/intrinsic.h"
#include "xla/codegen/intrinsic/type.h"
#include "xla/codegen/intrinsic/vec_name_mangler.h"
#include "xla/primitive_util.h"
#include "xla/service/llvm_ir/llvm_util.h"

namespace xla::codegen {

bool AreCppGenIntrinsicsAvailable() { return !::llvm_ir::kExp2LlIr.empty(); }

bool AreYnnpackUnaryIntrinsicsAvailable() {
  return !::llvm_ir::kYnnpackUnaryLlIr.empty();
}

bool AreYnnpackBinaryIntrinsicsAvailable() {
  return !::llvm_ir::kYnnpackBinaryLlIr.empty();
}

std::vector<CppGenIntrinsicLibrary> GetCppGenLibraries(
    const intrinsics::IntrinsicOptions& options) {
  std::vector<CppGenIntrinsicLibrary> libraries;
  if (options.device_type != intrinsics::DeviceType::kIntelCpu &&
      options.device_type != intrinsics::DeviceType::kAmdCpu &&
      options.device_type != intrinsics::DeviceType::kArmCpu &&
      options.device_type != intrinsics::DeviceType::kSystemZCpu) {
    return libraries;
  }
  static constexpr absl::string_view kAtanFns[] = {"atan"};
  static constexpr absl::string_view kExp2Fns[] = {"exp2"};
  static constexpr absl::string_view kCustomFns[] = {"sin", "cos"};
  static constexpr absl::string_view kTrigFns[] = {"sinh", "cosh", "asin",
                                                   "acos"};
  static constexpr absl::string_view kYnnpackFns[] = {"exp", "expm1", "log",
                                                      "log1p"};
  static constexpr absl::string_view kYnnpackBinaryFns[] = {"pow"};
  if (!::llvm_ir::kAtanLlIr.empty()) {
    libraries.emplace_back(::llvm_ir::kAtanLlIr, "atan", kAtanFns);
  }
  if (!::llvm_ir::kExp2LlIr.empty()) {
    libraries.emplace_back(::llvm_ir::kExp2LlIr, "exp2", kExp2Fns);
  }
  if (!::llvm_ir::kCustomCppIntrinsicsLlIr.empty()) {
    libraries.emplace_back(::llvm_ir::kCustomCppIntrinsicsLlIr,
                           "custom_cpp_intrinsics", kCustomFns);
  }
  if (!::llvm_ir::kTrigLlIr.empty()) {
    libraries.emplace_back(::llvm_ir::kTrigLlIr, "trig", kTrigFns);
  }
  if (!::llvm_ir::kYnnpackUnaryLlIr.empty()) {
    libraries.emplace_back(::llvm_ir::kYnnpackUnaryLlIr, "ynnpack_unary",
                           kYnnpackFns);
  }
  if (!::llvm_ir::kYnnpackBinaryLlIr.empty()) {
    libraries.emplace_back(::llvm_ir::kYnnpackBinaryLlIr, "ynnpack_binary",
                           kYnnpackBinaryFns);
  }
  return libraries;
}

namespace {

// Strips host target-cpu/target-features (which block AlwaysInliner TTI checks)
// and SSP/stack-probe attributes (which AlwaysInliner merges into the caller).
void StripHostFunctionAttributes(llvm::Function* func) {
  for (llvm::StringRef attr :
       {"probe-stack", "stack-probe-size", "stack-protector-buffer-size",
        "target-cpu", "target-features"}) {
    func->removeFnAttr(attr);
  }
  func->removeFnAttr(llvm::Attribute::StackProtect);
  func->removeFnAttr(llvm::Attribute::StackProtectReq);
  func->removeFnAttr(llvm::Attribute::StackProtectStrong);
}

void PrepareForInlining(llvm::Function* func) {
  func->setLinkage(llvm::Function::InternalLinkage);
  func->setComdat(nullptr);
  if (!func->hasFnAttribute(llvm::Attribute::NoInline)) {
    func->addFnAttr(llvm::Attribute::AlwaysInline);
  }
}

// Marks `root` and any reachable local-linkage callees (such as `noinline`
// helpers when bitcode is loaded without `LinkIntoModule`) with
// `kNoFpContractAttr`.
void TagWithNoFpContract(llvm::Function* root) {
  std::vector<llvm::Function*> worklist = {root};
  while (!worklist.empty()) {
    llvm::Function* fn = worklist.back();
    worklist.pop_back();
    if (fn->isDeclaration() || fn->hasFnAttribute(llvm_ir::kNoFpContractAttr)) {
      continue;
    }
    fn->addFnAttr(llvm_ir::kNoFpContractAttr);
    for (llvm::BasicBlock& bb : *fn) {
      for (llvm::Instruction& inst : bb) {
        if (auto* call = llvm::dyn_cast<llvm::CallBase>(&inst)) {
          llvm::Function* callee = call->getCalledFunction();
          if (callee != nullptr && callee->hasLocalLinkage()) {
            worklist.push_back(callee);
          }
        }
      }
    }
  }
}

// Wraps `body`, whose host C ABI signature returns through sret and/or takes
// arguments through pointers, in a function of the requested value signature.
llvm::Function* CreateDirectAdapter(llvm::Module* module, llvm::Function* body,
                                    llvm::FunctionType* type) {
  const llvm::DataLayout& data_layout = module->getDataLayout();
  std::string name = body->getName().str();
  body->setName(name + ".body");
  PrepareForInlining(body);

  llvm::Function* adapter = llvm::Function::Create(
      type, llvm::Function::InternalLinkage, name, module);
  PrepareForInlining(adapter);
  llvm::IRBuilder<> builder(
      llvm::BasicBlock::Create(module->getContext(), "entry", adapter));
  auto create_slot = [&](llvm::Type* slot_type, llvm::MaybeAlign param_align) {
    llvm::AllocaInst* slot = builder.CreateAlloca(slot_type);
    llvm::Align alignment = data_layout.getPrefTypeAlign(slot_type);
    if (param_align) {
      alignment = std::max(alignment, *param_align);
    }
    slot->setAlignment(alignment);
    return slot;
  };

  std::vector<llvm::Value*> args;
  unsigned body_arg = 0;
  llvm::AllocaInst* ret_slot = nullptr;
  if (body->getReturnType()->isVoidTy() && body->arg_size() > 0 &&
      body->hasParamAttribute(0, llvm::Attribute::StructRet)) {
    ret_slot =
        create_slot(body->getParamStructRetType(0), body->getParamAlign(0));
    args.push_back(ret_slot);
    body_arg = 1;
  }
  args.reserve(args.size() + adapter->arg_size());
  for (llvm::Argument& arg : adapter->args()) {
    CHECK_LT(body_arg, body->arg_size())
        << "CppGen function '" << name << "' has fewer parameters than "
        << llvm_ir::DumpToString(type);
    if (body->getArg(body_arg)->getType()->isPointerTy() &&
        !arg.getType()->isPointerTy()) {
      llvm::AllocaInst* slot =
          create_slot(arg.getType(), body->getParamAlign(body_arg));
      builder.CreateStore(&arg, slot);
      args.push_back(slot);
    } else if (body->getArg(body_arg)->getType() != arg.getType()) {
      llvm::Type* target_type = body->getArg(body_arg)->getType();
      CHECK_EQ(data_layout.getTypeSizeInBits(arg.getType()),
               data_layout.getTypeSizeInBits(target_type))
          << "Adapter argument size mismatch for " << name;
      args.push_back(builder.CreateBitCast(&arg, target_type));
    } else {
      args.push_back(&arg);
    }
    ++body_arg;
  }
  CHECK_EQ(body_arg, body->arg_size())
      << "CppGen function '" << name << "' has more parameters than "
      << llvm_ir::DumpToString(type);

  llvm::CallInst* call = builder.CreateCall(body, args);
  for (unsigned i = 0; i < body->arg_size(); ++i) {
    call->addParamAttrs(
        i, llvm::AttrBuilder(module->getContext(),
                             body->getAttributes().getParamAttrs(i)));
  }
  llvm::Value* result = call;
  if (ret_slot != nullptr) {
    result = builder.CreateLoad(type->getReturnType(), ret_slot);
  } else if (result->getType() != type->getReturnType()) {
    llvm::Type* ret_type = type->getReturnType();
    CHECK_EQ(data_layout.getTypeSizeInBits(result->getType()),
             data_layout.getTypeSizeInBits(ret_type))
        << "Adapter return size mismatch for " << name;
    result = builder.CreateBitCast(result, ret_type);
  }
  CHECK(result->getType() == type->getReturnType())
      << "CppGen function '" << name << "' returns "
      << llvm_ir::DumpToString(body->getReturnType()) << ", expected "
      << llvm_ir::DumpToString(type->getReturnType());
  builder.CreateRet(result);
  return adapter;
}

class VectorWidthTypeRemapper final : public llvm::ValueMapTypeRemapper {
 public:
  VectorWidthTypeRemapper(unsigned src_width, unsigned dst_width)
      : src_width_(src_width), dst_width_(dst_width) {}

  llvm::Type* remapType(llvm::Type* ty) override {
    if (auto* vec = llvm::dyn_cast<llvm::FixedVectorType>(ty);
        vec != nullptr && vec->getNumElements() == src_width_) {
      return dst_width_ == 1 ? vec->getElementType()
                             : llvm::FixedVectorType::get(vec->getElementType(),
                                                          dst_width_);
    }
    return ty;
  }

 private:
  unsigned src_width_;
  unsigned dst_width_;
};

class VectorWidthMaterializer final : public llvm::ValueMaterializer {
 public:
  VectorWidthMaterializer(llvm::Module& dst_module,
                          VectorWidthTypeRemapper& type_mapper,
                          unsigned src_width, unsigned dst_width)
      : dst_module_(dst_module),
        type_mapper_(type_mapper),
        src_width_(src_width),
        dst_width_(dst_width) {}

  llvm::Value* materialize(llvm::Value* v) override {
    if (auto* fn = llvm::dyn_cast<llvm::Function>(v);
        fn != nullptr && fn->isIntrinsic()) {
      llvm::SmallVector<llvm::Type*, 4> arg_tys;
      arg_tys.reserve(fn->getFunctionType()->getNumParams());
      for (llvm::Type* param_ty : fn->getFunctionType()->params()) {
        arg_tys.push_back(type_mapper_.remapType(param_ty));
      }
      return llvm::Intrinsic::getOrInsertDeclaration(
          &dst_module_, fn->getIntrinsicID(),
          type_mapper_.remapType(fn->getReturnType()), arg_tys);
    }
    if (auto* c = llvm::dyn_cast<llvm::Constant>(v)) {
      if (auto* vec = llvm::dyn_cast<llvm::FixedVectorType>(c->getType());
          vec != nullptr && vec->getNumElements() == src_width_) {
        if (llvm::isa<llvm::PoisonValue>(c)) {
          return llvm::PoisonValue::get(type_mapper_.remapType(vec));
        }
        if (llvm::isa<llvm::UndefValue>(c)) {
          return llvm::UndefValue::get(type_mapper_.remapType(vec));
        }
        if (llvm::isa<llvm::ConstantAggregateZero>(c)) {
          return llvm::Constant::getNullValue(type_mapper_.remapType(vec));
        }
        llvm::Constant* splat = c->getSplatValue();
        CHECK(splat != nullptr) << "Cannot resize non-splat vector constant: "
                                << llvm_ir::DumpToString(c);
        return dst_width_ == 1
                   ? splat
                   : llvm::ConstantVector::getSplat(
                         llvm::ElementCount::getFixed(dst_width_), splat);
      }
    }
    return nullptr;
  }

 private:
  llvm::Module& dst_module_;
  VectorWidthTypeRemapper& type_mapper_;
  unsigned src_width_;
  unsigned dst_width_;
};

// Returns true if `v` is, or is a constant that contains, a GEP or a global
// other than a function. Callees are checked separately.
bool RefersToGlobalOrGep(const llvm::Value* v) {
  if (llvm::isa<llvm::Function>(v)) {
    return false;
  }
  if (llvm::isa<llvm::GlobalValue>(v) || llvm::isa<llvm::GEPOperator>(v)) {
    return true;
  }
  const auto* c = llvm::dyn_cast<llvm::Constant>(v);
  return c != nullptr && llvm::any_of(c->operands(), [](const llvm::Use& op) {
           return RefersToGlobalOrGep(op);
         });
}

struct CanonicalTemplate {
  llvm::Function* src_func;
  unsigned src_width;
  unsigned dst_width;
};

// Finds the 128-bit canonical vector function in `src_module` (e.g. v4f32 or
// v2f64) that can be resized to satisfy `name`.
std::optional<CanonicalTemplate> FindCanonicalTemplate(llvm::Module& src_module,
                                                       absl::string_view name) {
  absl::StatusOr<intrinsic::ParsedFunctionName> parsed =
      intrinsic::ParseFunctionName(name);
  if (!parsed.ok() || parsed->types.empty()) {
    return std::nullopt;
  }
  const unsigned dst_width = parsed->types.front().vector_width().value_or(1);
  const int bit_width =
      primitive_util::BitWidth(parsed->types.front().element_type());
  if (bit_width == 0 || 128 % bit_width != 0) {
    return std::nullopt;
  }
  const unsigned src_width = 128 / bit_width;
  if (dst_width == src_width) {
    return std::nullopt;
  }
  std::vector<intrinsics::Type> canonical_types;
  canonical_types.reserve(parsed->types.size());
  for (const intrinsics::Type& t : parsed->types) {
    if (t.vector_width().value_or(1) != dst_width) {
      return std::nullopt;
    }
    canonical_types.push_back(intrinsics::Type::V(t.element_type(), src_width));
  }
  std::string canonical_name = intrinsic::GetTypedName(
      parsed->last_arg_is_return_type, canonical_types, parsed->base_name);
  // CreateDirectAdapter renames an indirect-ABI template to `<name>.body` and
  // gives its name to a wrapper, which is not resizable.
  llvm::Function* src_func = src_module.getFunction(canonical_name + ".body");
  if (src_func == nullptr || src_func->isDeclaration()) {
    src_func = src_module.getFunction(canonical_name);
  }
  if (src_func == nullptr || src_func->isDeclaration()) {
    return std::nullopt;
  }
  return CanonicalTemplate{src_func, src_width, dst_width};
}

// Clones pure-elementwise `src_func` (compiled at `src_width`) into
// `dst_module` as `new_name` with all `src_width`-lane vectors remapped to
// `dst_width` (or scalars when `dst_width == 1`).
llvm::Function* CloneResizedFunction(
    llvm::Module& dst_module, llvm::Function& src_func,
    absl::string_view new_name, unsigned src_width, unsigned dst_width,
    std::vector<std::pair<llvm::Function*, std::string>>* mismatched_decls) {
  llvm::Error mat_err = src_func.materialize();
  CHECK(!mat_err) << "Failed to materialize " << src_func.getName().str()
                  << ": " << llvm::toString(std::move(mat_err));

  for (const llvm::BasicBlock& bb : src_func) {
    for (const llvm::Instruction& inst : bb) {
      // GEPs and globals can encode byte offsets and sizes of the 128-bit
      // layout, which resizing does not update.
      CHECK(!llvm::isa<llvm::ShuffleVectorInst>(&inst) &&
            !llvm::isa<llvm::ExtractElementInst>(&inst) &&
            !llvm::isa<llvm::InsertElementInst>(&inst) &&
            !llvm::isa<llvm::GetElementPtrInst>(&inst) &&
            llvm::none_of(
                inst.operands(),
                [](const llvm::Use& op) { return RefersToGlobalOrGep(op); }))
          << "Cannot resize lane- or layout-dependent instruction in "
          << src_func.getName().str() << ": " << llvm_ir::DumpToString(&inst);
      if (const auto* call = llvm::dyn_cast<llvm::CallBase>(&inst)) {
        // Only elementwise intrinsics keep their meaning at another width.
        // This excludes memcpy/memset (byte sizes), reductions, and lane
        // reordering. Struct returns are not remapped.
        llvm::Function* callee = call->getCalledFunction();
        CHECK(callee != nullptr &&
              llvm::isTriviallyVectorizable(callee->getIntrinsicID()) &&
              !callee->getReturnType()->isStructTy())
            << "Cannot resize call to a non-elementwise function in "
            << src_func.getName().str() << ": " << llvm_ir::DumpToString(&inst);
      }
    }
  }

  VectorWidthTypeRemapper type_mapper(src_width, dst_width);
  VectorWidthMaterializer materializer(dst_module, type_mapper, src_width,
                                       dst_width);

  llvm::FunctionType* src_ty = src_func.getFunctionType();
  llvm::SmallVector<llvm::Type*, 4> new_param_tys;
  new_param_tys.reserve(src_ty->getNumParams());
  for (llvm::Type* param_ty : src_ty->params()) {
    new_param_tys.push_back(type_mapper.remapType(param_ty));
  }
  llvm::FunctionType* new_fn_ty =
      llvm::FunctionType::get(type_mapper.remapType(src_ty->getReturnType()),
                              new_param_tys, src_ty->isVarArg());

  llvm::StringRef new_name_ref(new_name.data(), new_name.size());
  llvm::Function* existing = dst_module.getFunction(new_name_ref);
  if (existing != nullptr && !existing->isDeclaration()) {
    return existing;
  }
  llvm::Function* new_func = nullptr;
  if (existing != nullptr && existing->getFunctionType() == new_fn_ty) {
    new_func = existing;
  } else {
    if (existing != nullptr) {
      CHECK(mismatched_decls != nullptr);
      mismatched_decls->emplace_back(existing, std::string(new_name));
      existing->setName(new_name_ref + ".old_decl");
    }
    new_func = llvm::Function::Create(
        new_fn_ty, llvm::Function::InternalLinkage, new_name_ref, &dst_module);
  }

  llvm::ValueToValueMapTy vmap;
  for (auto [old_arg, new_arg] : llvm::zip(src_func.args(), new_func->args())) {
    vmap[&old_arg] = &new_arg;
  }
  llvm::SmallVector<llvm::ReturnInst*, 4> returns;
  const auto change_type = src_func.getParent() == &dst_module
                               ? llvm::CloneFunctionChangeType::LocalChangesOnly
                               : llvm::CloneFunctionChangeType::DifferentModule;
  llvm::CloneFunctionInto(new_func, &src_func, vmap, change_type, returns,
                          /*NameSuffix=*/"", /*CodeInfo=*/nullptr, &type_mapper,
                          &materializer);

  // CloneFunctionAttributesInto copies typed parameter attributes (such as
  // sret/byval on indirect-ABI platforms) without remapping their types.
  const llvm::DataLayout& data_layout = dst_module.getDataLayout();
  llvm::AttributeList attrs = new_func->getAttributes();
  llvm::LLVMContext& ctx = dst_module.getContext();
  for (unsigned i = 0; i < new_func->arg_size(); ++i) {
    // Byte counts and the alignment of an untyped pointer describe the
    // source-width vector, so they are wrong for the resized pointee.
    for (llvm::Attribute::AttrKind stale :
         {llvm::Attribute::Dereferenceable,
          llvm::Attribute::DereferenceableOrNull, llvm::Attribute::Initializes,
          llvm::Attribute::DeadOnReturn}) {
      attrs = attrs.removeParamAttribute(ctx, i, stale);
    }
    bool has_type_attr = false;
    for (unsigned kind = llvm::Attribute::FirstTypeAttr;
         kind <= llvm::Attribute::LastTypeAttr; ++kind) {
      auto attr_kind = static_cast<llvm::Attribute::AttrKind>(kind);
      if (llvm::Type* attr_ty =
              attrs.getParamAttr(i, attr_kind).getValueAsType()) {
        has_type_attr = true;
        llvm::Type* remapped = type_mapper.remapType(attr_ty);
        if (remapped != attr_ty) {
          attrs = attrs.replaceAttributeTypeAtIndex(
              ctx, llvm::AttributeList::FirstArgIndex + i, attr_kind, remapped);
          if (attrs.hasParamAttr(i, llvm::Attribute::Alignment)) {
            attrs =
                attrs.removeParamAttribute(ctx, i, llvm::Attribute::Alignment);
            attrs = attrs.addParamAttribute(
                ctx, i,
                llvm::Attribute::getWithAlignment(
                    ctx, data_layout.getABITypeAlign(remapped)));
          }
        }
        break;
      }
    }
    if (!has_type_attr) {
      attrs = attrs.removeParamAttribute(ctx, i, llvm::Attribute::Alignment);
    }
  }
  new_func->setAttributes(attrs);

  // Keep memory alignments sound after resizing: raise widened allocas to at
  // least the new ABI alignment, and clamp loads/stores down when narrowing
  // without ever promoting an under-aligned access.
  for (llvm::BasicBlock& bb : *new_func) {
    for (llvm::Instruction& inst : bb) {
      if (auto* alloca = llvm::dyn_cast<llvm::AllocaInst>(&inst)) {
        alloca->setAlignment(
            std::max(alloca->getAlign(),
                     data_layout.getABITypeAlign(alloca->getAllocatedType())));
      } else if (auto* load = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
        load->setAlignment(std::min(
            load->getAlign(), data_layout.getABITypeAlign(load->getType())));
      } else if (auto* store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
        store->setAlignment(std::min(
            store->getAlign(),
            data_layout.getABITypeAlign(store->getValueOperand()->getType())));
      }
    }
  }

  StripHostFunctionAttributes(new_func);
  PrepareForInlining(new_func);
  new_func->addFnAttr(llvm_ir::kNoFpContractAttr);
  CHECK(!llvm::verifyFunction(*new_func, &llvm::errs()))
      << "Resized function '" << new_name << "' failed verification:\n"
      << llvm_ir::DumpToString(new_func);
  return new_func;
}

}  // namespace

llvm::Function* GetCppGenFunction(llvm::Module* module, absl::string_view name,
                                  llvm::FunctionType* type) {
  llvm::Function* func =
      module->getFunction(llvm::StringRef(name.data(), name.size()));
  // A declaration of a width that only exists as a 128-bit template is
  // replaced by the synthesized definition below.
  llvm::Function* old_decl = nullptr;
  if (func == nullptr || func->isDeclaration()) {
    if (std::optional<CanonicalTemplate> tmpl =
            FindCanonicalTemplate(*module, name)) {
      if (func != nullptr) {
        old_decl = func;
        old_decl->setName(func->getName() + ".old_decl");
      }
      func = CloneResizedFunction(*module, *tmpl->src_func, name,
                                  tmpl->src_width, tmpl->dst_width,
                                  /*mismatched_decls=*/nullptr);
    }
  }
  CHECK(func != nullptr)
      << "CppGen function '" << name
      << "' was not found in the module. Ensure the "
         "function name is correct and the library "
         "containing it was linked by IntrinsicFunctionLib.\n"
      << llvm_ir::DumpToString(module);

  if (func->isDeclaration()) {
    return func;
  }
  TagWithNoFpContract(func);
  if (func->getFunctionType() != type) {
    func = CreateDirectAdapter(module, func, type);
  } else {
    PrepareForInlining(func);
  }
  if (old_decl != nullptr) {
    old_decl->replaceAllUsesWith(func);
    old_decl->eraseFromParent();
  }
  return func;
}

std::unique_ptr<llvm::Module> ParseEmbeddedBitcode(
    llvm::LLVMContext& context, absl::string_view bitcode,
    absl::string_view source_name) {
  if (bitcode.empty()) {
    LOG_FIRST_N(INFO, 1)
        << "Empty bitcode string provided for " << source_name
        << ". Optimizations relying on this IR will be disabled.";
    return std::make_unique<llvm::Module>("empty", context);
  }

  llvm::StringRef bitcode_ref(bitcode.data(), bitcode.size());
  llvm::StringRef source_ref(source_name.data(), source_name.size());
  std::unique_ptr<llvm::Module> module;
  if (llvm::identify_magic(bitcode_ref) == llvm::file_magic::bitcode) {
    llvm::Expected<std::unique_ptr<llvm::Module>> mod_or_err =
        llvm::parseBitcodeFile(llvm::MemoryBufferRef(bitcode_ref, source_ref),
                               context);
    CHECK(mod_or_err) << "Failed to parse bitcode for " << source_name << ": "
                      << llvm::toString(mod_or_err.takeError());
    module = std::move(*mod_or_err);
  } else {
    llvm::SMDiagnostic diagnostic;
    std::unique_ptr<llvm::MemoryBuffer> buffer =
        llvm::MemoryBuffer::getMemBufferCopy(bitcode_ref, source_ref);
    module =
        llvm::parseAssembly(buffer->getMemBufferRef(), diagnostic, context);
    CHECK(module != nullptr)
        << "Failed to parse IR: " << diagnostic.getMessage().str() << "\n"
        << bitcode;
  }
  // Mach-O clang emits asm("name") labels as "\01name"; match ELF naming.
  for (llvm::Function& func : *module) {
    llvm::StringRef name = func.getName();
    if (name.consume_front("\01")) {
      func.setName(name);
    }
  }

  // Clear module inline asm from standard library headers (e.g. GCC
  // libstdc++'s `module asm ".globl _ZSt21ios_base_library_initv"` from
  // <iostream>) so it does not pollute JIT modules.
  module->removeModuleInlineAsm();

  // Strip any global constructors (e.g. static std::ios_base::Init from
  // standard library headers) and unreferenced runtime declarations/functions
  // so they do not pollute JIT modules.
  if (llvm::GlobalVariable* ctors =
          module->getNamedGlobal("llvm.global_ctors")) {
    ctors->eraseFromParent();
  }
  bool changed = true;
  while (changed) {
    changed = false;
    for (llvm::Function& func :
         llvm::make_early_inc_range(module->functions())) {
      if (func.use_empty() &&
          (func.isDeclaration() || func.hasInternalLinkage())) {
        func.eraseFromParent();
        changed = true;
      }
    }
    for (llvm::GlobalVariable& gv :
         llvm::make_early_inc_range(module->globals())) {
      if (gv.use_empty()) {
        gv.eraseFromParent();
        changed = true;
      }
    }
  }

  return module;
}

// The default LLVM diagnostic handler uses llvm::errs(), which is not
// thread-safe.
static void DiagnosticHandler(const llvm::DiagnosticInfo* diag_info,
                              void* context) {
  std::string error_string;
  llvm::raw_string_ostream string_printer(error_string);
  llvm::DiagnosticPrinterRawOStream diagnostic_printer(string_printer);
  diag_info->print(diagnostic_printer);

  if (diag_info->getSeverity() == llvm::DS_Error) {
    LOG(ERROR) << error_string;
  } else {
    VLOG(1) << error_string;
  }
}

namespace {

std::unique_ptr<llvm::Module> LoadLibraryModule(llvm::LLVMContext& context,
                                                absl::string_view ir_text,
                                                absl::string_view source_name,
                                                bool lazy) {
  llvm::StringRef ir_ref(ir_text.data(), ir_text.size());
  if (lazy && llvm::identify_magic(ir_ref) == llvm::file_magic::bitcode) {
    llvm::MemoryBufferRef buf(
        ir_ref, llvm::StringRef(source_name.data(), source_name.size()));
    llvm::Expected<std::unique_ptr<llvm::Module>> mod_or_err =
        llvm::getLazyBitcodeModule(buf, context,
                                   /*ShouldLazyLoadMetadata=*/true);
    CHECK(mod_or_err) << "Failed to lazily parse bitcode for " << source_name
                      << ": " << llvm::toString(mod_or_err.takeError());
    std::unique_ptr<llvm::Module> module = std::move(*mod_or_err);
    for (llvm::Function& func : *module) {
      llvm::StringRef name = func.getName();
      if (name.consume_front("\01")) {
        func.setName(name);
      }
    }
    module->removeModuleInlineAsm();
    return module;
  }
  return ParseEmbeddedBitcode(context, ir_text, source_name);
}

void LinkSelectedFunctions(
    llvm::Module& dst_module, absl::string_view ir_text,
    absl::string_view source_name,
    std::optional<absl::Span<const absl::string_view>> function_names) {
  if (ir_text.empty() || (function_names && function_names->empty())) {
    return;
  }
  llvm::LLVMContext& context = dst_module.getContext();
  std::unique_ptr<llvm::Module> lib_module = LoadLibraryModule(
      context, ir_text, source_name, /*lazy=*/function_names.has_value());

  llvm::SmallVector<llvm::GlobalValue*, 8> values_to_link;
  std::vector<std::string> linked_external_names;
  // IRMover merges same-named external symbols regardless of signature.
  std::vector<std::pair<llvm::Function*, std::string>> mismatched_decls;

  auto register_func = [&](llvm::Function& func) {
    if (func.isDeclaration()) {
      return;
    }
    // Tag before moving so colliding internal helpers renamed by IRMover keep
    // the attribute and pre-existing destination functions are untouched.
    func.addFnAttr(llvm_ir::kNoFpContractAttr);
    StripHostFunctionAttributes(&func);
    if (func.hasLocalLinkage()) {
      PrepareForInlining(&func);
      values_to_link.push_back(&func);
      return;
    }
    llvm::Function* existing = dst_module.getFunction(func.getName());
    if (existing != nullptr && !existing->isDeclaration()) {
      return;
    }
    if (existing != nullptr &&
        existing->getFunctionType() != func.getFunctionType()) {
      mismatched_decls.emplace_back(existing, func.getName().str());
      existing->setName(func.getName() + ".old_decl");
    }
    values_to_link.push_back(&func);
    linked_external_names.push_back(func.getName().str());
  };

  if (function_names.has_value()) {
    // IRMover pulls referenced local-linkage helpers automatically without
    // invoking AddLazyFor, so prepare all local-linkage definitions in the
    // symbol table up front (without materializing their bodies).
    for (llvm::Function& func : *lib_module) {
      if (!func.isDeclaration() && func.hasLocalLinkage()) {
        func.addFnAttr(llvm_ir::kNoFpContractAttr);
        StripHostFunctionAttributes(&func);
        PrepareForInlining(&func);
      }
    }
    for (absl::string_view name : *function_names) {
      if (llvm::Function* func = lib_module->getFunction(
              llvm::StringRef(name.data(), name.size()));
          func != nullptr && !func->isDeclaration()) {
        register_func(*func);
      } else if (std::optional<CanonicalTemplate> tmpl =
                     FindCanonicalTemplate(*lib_module, name)) {
        CloneResizedFunction(dst_module, *tmpl->src_func, name, tmpl->src_width,
                             tmpl->dst_width, &mismatched_decls);
      }
    }
  } else {
    for (llvm::Function& func : *lib_module) {
      register_func(func);
    }
  }

  if (!values_to_link.empty()) {
    lib_module->setDataLayout(dst_module.getDataLayout());

    auto old_handler = context.getDiagnosticHandlerCallBack();
    void* old_handler_context = context.getDiagnosticContext();
    context.setDiagnosticHandlerCallBack(DiagnosticHandler, nullptr);

    llvm::IRMover mover(dst_module);
    llvm::Error err = mover.move(
        std::move(lib_module), values_to_link,
        [](llvm::GlobalValue& gv, llvm::IRMover::ValueAdder add) {
          if (gv.isDeclaration()) {
            return;
          }
          if (auto* fn = llvm::dyn_cast<llvm::Function>(&gv)) {
            fn->addFnAttr(llvm_ir::kNoFpContractAttr);
            StripHostFunctionAttributes(fn);
            PrepareForInlining(fn);
          }
          add(gv);
        },
        /*IsPerformingImport=*/false);
    context.setDiagnosticHandlerCallBack(old_handler, old_handler_context);
    CHECK(!err) << "LLVM IRMover failed to link CppGen functions from "
                << source_name << ": " << llvm::toString(std::move(err));

    for (const auto& name : linked_external_names) {
      llvm::Function* linked_func = dst_module.getFunction(name);
      if (linked_func != nullptr && !linked_func->isDeclaration()) {
        PrepareForInlining(linked_func);
      }
    }
  }

  for (const auto& [decl, name] : mismatched_decls) {
    llvm::Function* adapter =
        GetCppGenFunction(&dst_module, name, decl->getFunctionType());
    decl->replaceAllUsesWith(adapter);
    decl->eraseFromParent();
  }
}

}  // namespace

void CppGenIntrinsicLibrary::LinkIntoModule(llvm::Module& dst_module) const {
  LinkSelectedFunctions(dst_module, ir_text_, source_name_, std::nullopt);
}

void CppGenIntrinsicLibrary::LinkFunctionsIntoModule(
    llvm::Module& dst_module,
    absl::Span<const absl::string_view> function_names) const {
  LinkSelectedFunctions(dst_module, ir_text_, source_name_, function_names);
}

}  // namespace xla::codegen
