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

#include "xla/backends/gpu/codegen/emitters/transforms/lower_to_llvm.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/LogicalResult.h"
#include "mlir/Conversion/AMDGPUToROCDL/AMDGPUToROCDL.h"
#include "mlir/Conversion/GPUToLLVMSPV/GPUToLLVMSPVPass.h"
#include "mlir/Conversion/GPUToNVVM/GPUToNVVMPass.h"
#include "mlir/Conversion/GPUToROCDL/GPUToROCDLPass.h"
#include "mlir/Conversion/GPUToROCDL/Runtimes.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/AMDGPU/IR/AMDGPUDialectDecl.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMArithOps.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMCallOps.h"
#include "mlir/Dialect/LLVMIR/LLVMConstantOps.h"
#include "mlir/Dialect/LLVMIR/LLVMConversionOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialectDecl.h"  // IWYU pragma: keep
#include "mlir/Dialect/LLVMIR/LLVMFloatIntrinsicOps.h"
#include "mlir/Dialect/LLVMIR/LLVMMemoryOps.h"
#include "mlir/Dialect/LLVMIR/LLVMModuleOps.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"  // IWYU pragma: keep
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"  // IWYU pragma: keep
#include "mlir/Dialect/LLVMIR/ROCDLTargetInfo.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "google/protobuf/text_format.h"
#include "xla/codegen/emitters/transforms/lower_to_llvm_common.h"
#include "xla/stream_executor/gpu_compute_capability.h"
#include "xla/stream_executor/gpu_compute_capability.pb.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"

namespace xla::gpu {

#define GEN_PASS_DEF_LOWERTOLLVMPASS
#include "xla/backends/gpu/codegen/emitters/transforms/lower_to_llvm.h.inc"

namespace {

namespace se = ::stream_executor;

// Ensure AMDGPU allocas use address space 5 (private).
// AMDGPU requires allocas in AS5, but MLIR lowering creates them in AS0.
void EnsureAMDGPUAllocasUseAS5(mlir::Operation* operation) {
  operation->walk([](mlir::LLVM::AllocaOp alloca) {
    auto ptr_type =
        mlir::cast<mlir::LLVM::LLVMPointerType>(alloca.getResult().getType());
    // Check if address space is 0 (default/generic)
    if (ptr_type.getAddressSpace() == 0) {
      mlir::OpBuilder builder(alloca);
      // Create new alloca in address space 5
      auto new_ptr_type =
          mlir::LLVM::LLVMPointerType::get(builder.getContext(), 5);
      auto new_alloca = mlir::LLVM::AllocaOp::create(
          builder, alloca.getLoc(), new_ptr_type, alloca.getElemType(),
          alloca.getArraySize(), alloca.getAlignment().value_or(0));
      alloca.replaceAllUsesWith(new_alloca.getResult());
      alloca.erase();
    }
  });
  VLOG(3) << "Ensured AMDGPU allocas use address space 5";
}

namespace spirv {
namespace mm = ::mlir::math;
namespace ml = ::mlir::LLVM;

template <typename... Ops>
struct SPIRVMathOps {};

auto getSPIRVMathOps() {
  return SPIRVMathOps<mm::AcosOp, mm::AcoshOp, mm::AsinOp, mm::AsinhOp,
                      mm::Atan2Op, mm::AtanOp, mm::AtanhOp, mm::CbrtOp,
                      mm::CosOp, mm::CoshOp, mm::ErfOp, mm::ExpM1Op, mm::ExpOp,
                      mm::Log1pOp, mm::LogOp, mm::SinOp, mm::SinhOp, mm::TanOp,
                      mm::TanhOp>{};
}

template <typename Op>
struct OpToSPVFuncCallLowering : public mlir::ConvertOpToLLVMPattern<Op> {
 public:
  explicit OpToSPVFuncCallLowering(const mlir::LLVMTypeConverter& converter,
                                   mlir::StringRef base)
      : mlir::ConvertOpToLLVMPattern<Op>(converter, 1), base(base) {}

  mlir::LogicalResult matchAndRewrite(
      Op op, typename Op::Adaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    mlir::Type result_type = op->getResultTypes().front();
    mlir::SmallVector<mlir::Value> operands;

    bool can_lower =
        mlir::isa<mlir::BFloat16Type, mlir::Float16Type, mlir::Float32Type,
                  mlir::Float64Type>(result_type);

    for (mlir::Value value : adaptor.getOperands()) {
      can_lower = can_lower && (value.getType() == result_type);
      if (value.getType().getIntOrFloatBitWidth() < 32) {
        value = mlir::LLVM::FPExtOp::create(
            rewriter, value.getLoc(),
            mlir::Float32Type::get(rewriter.getContext()), value);
      }
      operands.push_back(value);
    }

    if (!can_lower) {
      return rewriter.notifyMatchFailure(
          op, " expected BF16, F16, F32 or F64 result and operand types");
    }

    mlir::Type new_result_type = operands.front().getType();
    std::string name =
        base + (mlir::isa<mlir::Float32Type>(new_result_type) ? "f" : "d");

    auto symbol_table =
        op->template getParentWithTrait<mlir::OpTrait::SymbolTable>();
    auto func = mlir::dyn_cast_or_null<ml::LLVMFuncOp>(
        mlir::SymbolTable::lookupSymbolIn(symbol_table, name));
    if (!func) {
      mlir::OpBuilder b(symbol_table->getRegion(0));
      func = ml::LLVMFuncOp::create(
          b, symbol_table->getLoc(), name,
          ml::LLVMFunctionType::get(
              new_result_type,
              llvm::to_vector(llvm::map_range(
                  operands, [](mlir::Value v) { return v.getType(); }))));
      func.setCConv(ml::cconv::CConv::SPIR_FUNC);
    }
    auto call = ml::CallOp::create(rewriter, op->getLoc(), func, operands);
    call.setCConv(func.getCConv());

    mlir::Value result = call.getResult();
    if (result_type != new_result_type) {
      result = mlir::LLVM::FPTruncOp::create(rewriter, op->getLoc(),
                                             result_type, result);
    }
    rewriter.replaceOp(op, result);
    return mlir::success();
  }

  const std::string base;
};

// Lowers single/double precision math ops to SPIR-V OCL driver intrinsics to
// preserve accuracy, particularly for small-magnitude inputs where generic MLIR
// lowering may lose precision.
template <typename Op>
void populateLLVMSPVMathOpPatterns(mlir::LLVMTypeConverter& converter,
                                   mlir::RewritePatternSet& patterns) {
  auto op_name =
      mlir::OperationName(Op::getOperationName(), &converter.getContext())
          .stripDialect();
  auto base =
      absl::StrFormat("_Z%u__spirv_ocl_%s", op_name.size() + 12, op_name.str());
  patterns.add<OpToSPVFuncCallLowering<Op>>(converter, base);
}

template <typename... Ops>
void populateMathToLLVMSPVConversionPatterns(
    spirv::SPIRVMathOps<Ops...>, mlir::LLVMTypeConverter& converter,
    mlir::RewritePatternSet& patterns) {
  (spirv::populateLLVMSPVMathOpPatterns<Ops>(converter, patterns), ...);
}

}  // namespace spirv

// ln(2), used to express log(x) = log2(x) * ln(2).
constexpr double kLn2 = 0.6931471805599453;

// log2(e), used to express exp(x) = exp2(x * log2(e)).
constexpr double kLog2e = 1.4426950408889634;

// Smallest normal f32; v_log_f32 flushes anything below it to zero.
constexpr double kMinNormalF32 = 0x1p-126;

// Scale applied to subnormal log arguments, and its correction in ln(2) units.
constexpr double kSubnormalScale = 0x1p64;
constexpr double kSubnormalScaleLn2 = 64 * kLn2;

// Lowers a scalar bf16 unary `math` op to the matching native gfx1250 bf16
// transcendental instruction (v_exp_bf16, v_sqrt_bf16, v_rsq_bf16, v_tanh_bf16,
// v_log_bf16, ...) via its `llvm.amdgcn.*` intrinsic, when the op maps 1:1 to
// the instruction. Without this, the default MathToROCDL lowering upcasts bf16
// to f32 and calls an `__ocml_*_f32` library function, never using the hardware
// bf16 transcendental unit. Vector ops are scalarized first by MathToROCDL's
// ScalarizeVectorOpLowering (lower benefit), so this pattern only needs to
// handle the scalar case.
template <typename OpTy>
struct TranscendentalBF16ToAMDGPU : public mlir::ConvertOpToLLVMPattern<OpTy> {
  TranscendentalBF16ToAMDGPU(const mlir::LLVMTypeConverter& converter,
                             llvm::StringRef intrinsic,
                             mlir::PatternBenefit benefit)
      : mlir::ConvertOpToLLVMPattern<OpTy>(converter, benefit),
        intrinsic(intrinsic) {}

  mlir::LogicalResult matchAndRewrite(
      OpTy op, typename OpTy::Adaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    if (!op.getType().isBF16()) {
      return rewriter.notifyMatchFailure(op, "not a scalar bf16 op");
    }
    mlir::Value operand = adaptor.getOperands().front();
    rewriter.replaceOpWithNewOp<mlir::LLVM::CallIntrinsicOp>(
        op, /*resultType=*/operand.getType(), rewriter.getStringAttr(intrinsic),
        mlir::ValueRange{operand});
    return mlir::success();
  }

  llvm::StringRef intrinsic;
};

// Lowers a scalar bf16 `math.log` by rewriting log(x) = log2(x) * ln(2) and
// computing log2 with the native `v_log_f32` transcendental (the
// `llvm.amdgcn.log` intrinsic) in f32.
//
// Everything is computed in f32 and rounded to bf16 once, which makes every
// bf16 input correctly rounded. Only f32 instructions are needed, so this
// applies to every AMD GPU, and it stays well under the cost of upcasting the
// op to f32 and calling `__ocml_log_f32`.
struct LogBF16ToAMDGPU
    : public mlir::ConvertOpToLLVMPattern<mlir::math::LogOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::math::LogOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    if (!op.getType().isBF16()) {
      return rewriter.notifyMatchFailure(op, "not a scalar bf16 log");
    }
    mlir::Location loc = op.getLoc();
    mlir::Value operand = adaptor.getOperands().front();
    mlir::Type bf16 = operand.getType();
    mlir::Type f32 = rewriter.getF32Type();
    mlir::Value x_f32 =
        mlir::LLVM::FPExtOp::create(rewriter, loc, f32, operand);
    // v_log_f32 flushes subnormals to zero and a bf16 subnormal is still
    // subnormal in f32, so scale those up first and correct the result below.
    // The abs costs nothing; it folds into a source modifier on the compare.
    mlir::Value min_normal = mlir::LLVM::ConstantOp::create(
        rewriter, loc, f32, rewriter.getFloatAttr(f32, kMinNormalF32));
    mlir::Value abs_x = mlir::LLVM::FAbsOp::create(rewriter, loc, x_f32);
    mlir::Value is_subnormal = mlir::LLVM::FCmpOp::create(
        rewriter, loc, mlir::LLVM::FCmpPredicate::olt, abs_x, min_normal);
    mlir::Value scale = mlir::LLVM::ConstantOp::create(
        rewriter, loc, f32, rewriter.getFloatAttr(f32, kSubnormalScale));
    mlir::Value scaled_x =
        mlir::LLVM::FMulOp::create(rewriter, loc, x_f32, scale);
    mlir::Value log_arg = mlir::LLVM::SelectOp::create(
        rewriter, loc, is_subnormal, scaled_x, x_f32);
    mlir::Value log2x = mlir::LLVM::CallIntrinsicOp::create(
                            rewriter, loc, /*resultType=*/f32,
                            rewriter.getStringAttr("llvm.amdgcn.log"),
                            mlir::ValueRange{log_arg})
                            .getResults();
    mlir::Value ln2_f32 = mlir::LLVM::ConstantOp::create(
        rewriter, loc, f32, rewriter.getFloatAttr(f32, kLn2));
    mlir::Value logx_f32 =
        mlir::LLVM::FMulOp::create(rewriter, loc, log2x, ln2_f32);
    mlir::Value zero = mlir::LLVM::ConstantOp::create(
        rewriter, loc, f32, rewriter.getFloatAttr(f32, 0.0));
    mlir::Value scale_ln2 = mlir::LLVM::ConstantOp::create(
        rewriter, loc, f32, rewriter.getFloatAttr(f32, kSubnormalScaleLn2));
    mlir::Value correction = mlir::LLVM::SelectOp::create(
        rewriter, loc, is_subnormal, scale_ln2, zero);
    // Multiply then subtract so the two contract into one fma.
    mlir::Value result =
        mlir::LLVM::FSubOp::create(rewriter, loc, logx_f32, correction);
    rewriter.replaceOpWithNewOp<mlir::LLVM::FPTruncOp>(op, bf16, result);
    return mlir::success();
  }
};

// Lowers a scalar bf16 `math.exp` by rewriting exp(x) = 2^(x * log2(e)) and
// computing exp2 with the native `v_exp_f32` transcendental (the
// `llvm.amdgcn.exp2` intrinsic) in f32.
//
// Everything is computed in f32 and rounded to bf16 once. Doing it in f32
// rather than with the native bf16 `v_exp_bf16` (which would round x * log2(e)
// to bf16 before exponentiating) keeps the error from growing with |x| and
// overflowing to inf, which is why the native bf16 exp path was removed. Only
// f32 instructions are needed, so this applies to every AMD GPU, and every
// bf16 input is correctly rounded apart from two near-ties.
struct ExpBF16ToAMDGPU
    : public mlir::ConvertOpToLLVMPattern<mlir::math::ExpOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::math::ExpOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    if (!op.getType().isBF16()) {
      return rewriter.notifyMatchFailure(op, "not a scalar bf16 exp");
    }
    mlir::Location loc = op.getLoc();
    mlir::Value operand = adaptor.getOperands().front();
    mlir::Type bf16 = operand.getType();
    mlir::Type f32 = rewriter.getF32Type();
    mlir::Value x_f32 =
        mlir::LLVM::FPExtOp::create(rewriter, loc, f32, operand);
    // v_exp_f32 flushes subnormal results to zero. Halving the exponent keeps
    // exp2 normal, and squaring below reaches the subnormals because an
    // ordinary f32 multiply does round to them.
    mlir::Value half_log2e = mlir::LLVM::ConstantOp::create(
        rewriter, loc, f32, rewriter.getFloatAttr(f32, kLog2e / 2));
    mlir::Value scaled =
        mlir::LLVM::FMulOp::create(rewriter, loc, x_f32, half_log2e);
    mlir::Value root = mlir::LLVM::CallIntrinsicOp::create(
                           rewriter, loc, /*resultType=*/f32,
                           rewriter.getStringAttr("llvm.amdgcn.exp2"),
                           mlir::ValueRange{scaled})
                           .getResults();
    mlir::Value exp2x = mlir::LLVM::FMulOp::create(rewriter, loc, root, root);
    rewriter.replaceOpWithNewOp<mlir::LLVM::FPTruncOp>(op, bf16, exp2x);
    return mlir::success();
  }
};

// Lowers scalar `math.fma` directly to `llvm.intr.fma` instead of
// MathToNVVM's libdevice `@__nv_fmaf` / `@__nv_fma` call. In particular,
// MathToNVVM (`populateOpPatterns<math::FmaOp>` in `MathToNVVM.cpp` via
// `OpToFuncCallLowering::maybeCast` in `OpToFuncCallLowering.h`) upcasts `f16`
// and `bf16` `math.fma` to `f32`, calls `@__nv_fmaf`, and truncates back, which
// double-rounds instead of using the native `fma.rn.f16` / `fma.rn.bf16`
// instruction.
class FmaToLLVM : public mlir::ConvertOpToLLVMPattern<mlir::math::FmaOp> {
 public:
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::math::FmaOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    if (!mlir::isa<mlir::FloatType>(op.getType())) {
      return rewriter.notifyMatchFailure(op, "not a scalar float fma");
    }
    rewriter.replaceOpWithNewOp<mlir::LLVM::FMAOp>(
        op, adaptor.getA(), adaptor.getB(), adaptor.getC());
    return mlir::success();
  }
};

class LowerToLLVMPass : public impl::LowerToLLVMPassBase<LowerToLLVMPass> {
 public:
  using LowerToLLVMPassBase::LowerToLLVMPassBase;

  explicit LowerToLLVMPass(const se::GpuComputeCapability& gpu_cc,
                           int32_t threads_per_warp)
      : gpu_cc_(gpu_cc) {
    threads_per_warp_ = threads_per_warp;
  }

  void runOnOperation() override {
    if (!gpu_compute_capability_.empty()) {
      se::GpuComputeCapabilityProto gpu_cc_proto;
      CHECK(google::protobuf::TextFormat::ParseFromString(gpu_compute_capability_,
                                                &gpu_cc_proto));
      absl::StatusOr<se::GpuComputeCapability> gpu_cc =
          se::GpuComputeCapability::FromProto(gpu_cc_proto);
      CHECK_OK(gpu_cc.status());
      gpu_cc_ = *std::move(gpu_cc);
    }

    auto populate_patterns =
        [&](mlir::LLVMTypeConverter& converter,
            mlir::RewritePatternSet& patterns,
            mlir::ConversionTarget& target) -> mlir::LogicalResult {
      if (const se::RocmComputeCapability* rocm_cc =
              gpu_cc_.rocm_compute_capability()) {
        std::string chipset = rocm_cc->gfx_version();
        llvm::FailureOr<mlir::ROCDL::TargetInfo> targetInfo =
            mlir::ROCDL::TargetInfo::get(chipset);
        if (mlir::failed(targetInfo)) {
          mlir::emitError(mlir::UnknownLoc::get(&getContext()),
                          "Invalid chipset/target name: " + chipset);
          return mlir::failure();
        }
        mlir::populateGpuToROCDLConversionPatterns(
            converter, patterns, mlir::gpu::amd::Runtime::Unknown, *targetInfo);
        mlir::configureGpuToROCDLConversionLegality(target);
        mlir::populateAMDGPUToROCDLConversionPatterns(converter, patterns,
                                                      *targetInfo);
        // Higher benefit than the default MathToROCDL patterns so these win for
        // scalar bf16 ops.
        mlir::PatternBenefit benefit(2);
        // exp and log need only f32 transcendentals, so they apply everywhere;
        // MathToROCDL has no bf16 lowering for them at all.
        patterns.add<LogBF16ToAMDGPU>(converter, benefit);
        patterns.add<ExpBF16ToAMDGPU>(converter, benefit);
        // The rest map 1:1 onto native bf16 transcendentals, which only gfx1250
        // has; elsewhere MathToROCDL upcasts to f32 and calls __ocml_*_f32.
        if (rocm_cc->has_bf16_transcendental_support()) {
          patterns.add<TranscendentalBF16ToAMDGPU<mlir::math::Exp2Op>>(
              converter, "llvm.amdgcn.exp2", benefit);
          patterns.add<TranscendentalBF16ToAMDGPU<mlir::math::SqrtOp>>(
              converter, "llvm.amdgcn.sqrt", benefit);
          patterns.add<TranscendentalBF16ToAMDGPU<mlir::math::RsqrtOp>>(
              converter, "llvm.amdgcn.rsq", benefit);
          patterns.add<TranscendentalBF16ToAMDGPU<mlir::math::TanhOp>>(
              converter, "llvm.amdgcn.tanh", benefit);
          patterns.add<TranscendentalBF16ToAMDGPU<mlir::math::Log2Op>>(
              converter, "llvm.amdgcn.log", benefit);
        }
        target.addIllegalDialect<mlir::amdgpu::AMDGPUDialect>();
      } else if (gpu_cc_.IsOneAPI()) {
        // Add sub-group-size attribute to functions.
        if (threads_per_warp_ > 0) {
          int32_t sub_group_size = threads_per_warp_;
          getOperation().walk([sub_group_size](mlir::func::FuncOp func) {
            if (!func.getBody().empty()) {
              mlir::OpBuilder b(func.getContext());
              auto sub_group_attr = b.getI32IntegerAttr(sub_group_size);
              func->setAttr("llvm.intel_reqd_sub_group_size", sub_group_attr);
            }
          });
        }
        populateGpuToLLVMSPVConversionPatterns(converter, patterns);
        spirv::populateMathToLLVMSPVConversionPatterns(spirv::getSPIRVMathOps(),
                                                       converter, patterns);
        populateGpuMemorySpaceAttributeConversions(converter);
      } else {
        mlir::populateGpuToNVVMConversionPatterns(converter, patterns);
        mlir::configureGpuToNVVMConversionLegality(target);
        patterns.add<FmaToLLVM>(converter, mlir::PatternBenefit(2));
      }
      return mlir::success();
    };

    if (mlir::failed(
            emitters::LowerToLLVM(getOperation(), populate_patterns))) {
      signalPassFailure();
      return;
    }

    if (gpu_cc_.IsRocm()) {
      EnsureAMDGPUAllocasUseAS5(getOperation());
    }
  }

 private:
  se::GpuComputeCapability gpu_cc_;
};

}  // namespace

std::unique_ptr<mlir::Pass> createLowerToLLVMPass(
    const se::GpuComputeCapability& gpu_cc, int32_t threads_per_warp) {
  return std::make_unique<LowerToLLVMPass>(gpu_cc, threads_per_warp);
}

}  // namespace xla::gpu
