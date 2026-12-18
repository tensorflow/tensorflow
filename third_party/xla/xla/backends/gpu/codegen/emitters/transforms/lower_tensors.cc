/* Copyright 2026 The OpenXLA Authors.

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
#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/log/check.h"
#include "absl/numeric/bits.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/LogicalResult.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"  // IWYU pragma: keep
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/GPU/IR/GPUDialectDecl.h"
#include "mlir/Dialect/LLVMIR/LLVMAggregateOps.h"
#include "mlir/Dialect/LLVMIR/LLVMArithOps.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMCallOps.h"
#include "mlir/Dialect/LLVMIR/LLVMConstantOps.h"
#include "mlir/Dialect/LLVMIR/LLVMConversionOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"  // IWYU pragma: keep
#include "mlir/Dialect/LLVMIR/LLVMMemoryOps.h"
#include "mlir/Dialect/LLVMIR/LLVMModuleOps.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/NVVMAttributes.h"
#include "mlir/Dialect/LLVMIR/NVVMDataMovementOps.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialectDecl.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "google/protobuf/text_format.h"
#include "xla/backends/gpu/codegen/emitters/ir/xla_gpu_ops.h"
#include "xla/backends/gpu/codegen/emitters/transforms/nontemporal_hint_targets.h"
#include "xla/backends/gpu/codegen/emitters/transforms/passes.h"
#include "xla/codegen/emitters/ir/xla_dialect.h"  // IWYU pragma: keep
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/transforms/atomic_rmw_utils.h"
#include "xla/codegen/emitters/transforms/lower_tensors_common.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/gpu_compute_capability.h"
#include "xla/stream_executor/gpu_compute_capability.pb.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/util.h"

namespace xla::gpu {

#define GEN_PASS_DEF_LOWERTENSORSPASS
#include "xla/backends/gpu/codegen/emitters/transforms/passes.h.inc"

namespace {

using ::mlir::failure;
using ::mlir::Location;
using ::mlir::LogicalResult;
using ::mlir::OpBuilder;
using ::mlir::OpRewritePattern;
using ::mlir::SmallVector;
using ::mlir::success;
using ::mlir::Type;
using ::mlir::TypeRange;
using ::mlir::UnrealizedConversionCastOp;
using ::mlir::Value;
using ::mlir::ValueRange;

namespace arith = ::mlir::arith;
namespace scf = ::mlir::scf;
namespace ml = ::mlir::LLVM;
namespace se = ::stream_executor;
namespace vector = ::mlir::vector;

constexpr int kGPUSharedMemoryAddrSpace = 3;

Value GetPtr(Value value) {
  if (!mlir::isa<ml::LLVMPointerType>(value.getType())) {
    if (auto cast = value.getDefiningOp<UnrealizedConversionCastOp>()) {
      if (cast.getNumOperands() == 1 &&
          mlir::isa<ml::LLVMPointerType>(cast.getOperand(0).getType())) {
        return cast.getOperand(0);
      }
    }
    return nullptr;
  }
  return value;
}

bool IsSharedMemoryBuffer(Value dest) {
  Value root = emitters::TraceDestinationBuffer(dest);
  if (!root) {
    return false;
  }
  if (root.getDefiningOp<AllocateSharedOp>() != nullptr) {
    return true;
  }
  Value ptr = GetPtr(root);
  llvm::SmallPtrSet<Value, 8> visited_ptrs;
  while (ptr) {
    if (!visited_ptrs.insert(ptr).second) {
      break;
    }
    auto ptr_ty = mlir::dyn_cast<ml::LLVMPointerType>(ptr.getType());
    if (ptr_ty && ptr_ty.getAddressSpace() == kGPUSharedMemoryAddrSpace) {
      return true;
    }
    if (auto cast = ptr.getDefiningOp<ml::AddrSpaceCastOp>()) {
      ptr = cast.getArg();
      continue;
    }
    if (auto gep = ptr.getDefiningOp<ml::GEPOp>()) {
      ptr = gep.getBase();
      continue;
    }
    break;
  }
  return false;
}

struct RewriteAllocateShared : OpRewritePattern<AllocateSharedOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(
      AllocateSharedOp op, mlir::PatternRewriter& rewriter) const override {
    auto module = op->getParentOfType<mlir::ModuleOp>();
    auto shaped_ty = mlir::cast<mlir::ShapedType>(op.getResult().getType());
    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);

    ml::GlobalOp global = emitters::CreateGlobalOp(
        mlir::Attribute{}, "shared_", shaped_ty, module,
        /*is_constant=*/false, kGPUSharedMemoryAddrSpace, b);
    // Narrow GPU atomics (including packed sub byte inserts) use a 32 bit CAS
    // on the containing `ptrmask`ed word, so pad and align narrow allocations
    // to 4 bytes; align wider elements (including complex and 128 bit types) to
    // their full power of two element size.
    auto array_ty = mlir::cast<ml::LLVMArrayType>(global.getGlobalType());
    const uint64_t elem_bytes = mlir::DataLayout::closest(op).getTypeAllocSize(
        array_ty.getElementType());
    const uint64_t align_bytes =
        std::max<uint64_t>(4, absl::bit_ceil(elem_bytes));
    if (elem_bytes > 0 && elem_bytes < align_bytes) {
      const uint64_t padded = CeilOfRatio(
          RoundUpTo(array_ty.getNumElements() * elem_bytes, align_bytes),
          elem_bytes);
      global.setGlobalTypeAttr(mlir::TypeAttr::get(
          ml::LLVMArrayType::get(array_ty.getElementType(), padded)));
    }
    global.setAlignment(align_bytes);

    rewriter.setInsertionPoint(op);
    auto addr = ml::AddressOfOp::create(rewriter, op.getLoc(), global);
    rewriter.replaceOpWithNewOp<UnrealizedConversionCastOp>(
        op, op.getResult().getType(),
        ml::AddrSpaceCastOp::create(rewriter, op.getLoc(),
                                    ml::LLVMPointerType::get(op.getContext()),
                                    addr)
            .getResult());
    return success();
  }
};

// Maps `tensor`'s shared-memory pointer to peer CTA `cta_rank` via `nvvm.mapa`
// in explicit `shared` -> `shared::cluster` address spaces (3 -> 7) so LLVM's
// InferAddressSpaces emits `ld/st.shared::cluster` rather than generic ops.
mlir::TypedValue<mlir::RankedTensorType> MapDsmemTensor(
    mlir::ImplicitLocOpBuilder& b, Value tensor, Value cta_rank,
    mlir::RankedTensorType result_type) {
  ml::LLVMPointerType generic_ptr_type =
      ml::LLVMPointerType::get(b.getContext());
  ml::LLVMPointerType shared_ptr_type = ml::LLVMPointerType::get(
      b.getContext(),
      static_cast<unsigned>(mlir::NVVM::NVVMMemorySpace::Shared));
  ml::LLVMPointerType cluster_ptr_type = ml::LLVMPointerType::get(
      b.getContext(),
      static_cast<unsigned>(mlir::NVVM::NVVMMemorySpace::SharedCluster));
  Value generic_ptr =
      UnrealizedConversionCastOp::create(b, generic_ptr_type, tensor)
          .getResult(0);
  Value shared_ptr =
      ml::AddrSpaceCastOp::create(b, shared_ptr_type, generic_ptr);
  Value cta_rank_i32 =
      arith::IndexCastUIOp::create(b, b.getI32Type(), cta_rank);
  Value cluster_ptr =
      mlir::NVVM::MapaOp::create(b, cluster_ptr_type, shared_ptr, cta_rank_i32);
  Value dsmem_ptr =
      ml::AddrSpaceCastOp::create(b, generic_ptr_type, cluster_ptr);
  return mlir::cast<mlir::TypedValue<mlir::RankedTensorType>>(
      UnrealizedConversionCastOp::create(b, result_type, dsmem_ptr)
          .getResult(0));
}

LogicalResult ValidateClusterOps(mlir::ModuleOp module,
                                 bool supports_cta_cluster) {
  bool valid = true;
  module.walk([&](mlir::Operation* op) {
    Value dsmem_tensor;
    if (auto extract = mlir::dyn_cast<DsmemExtractOp>(op)) {
      dsmem_tensor = extract.getTensor();
    } else if (auto insert = mlir::dyn_cast<DsmemInsertOp>(op)) {
      dsmem_tensor = insert.getDest();
    }
    if (dsmem_tensor) {
      if (!supports_cta_cluster) {
        op->emitOpError(
            "DSMEM accesses are only supported on Hopper+ CUDA GPUs");
        valid = false;
      } else if (!IsSharedMemoryBuffer(dsmem_tensor)) {
        op->emitOpError("DSMEM accesses require a shared memory tensor");
        valid = false;
      }
      return;
    }
    if (auto sync = mlir::dyn_cast<SyncThreadsOp>(op);
        sync && sync.getScope() == mlir::gpu::BarrierScope::Cluster &&
        !supports_cta_cluster) {
      op->emitOpError(
          "cluster-scoped sync_threads is only supported on Hopper+ CUDA GPUs");
      valid = false;
    }
  });
  return mlir::success(valid);
}

struct RewriteDsmemExtract : OpRewritePattern<DsmemExtractOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(
      DsmemExtractOp op, mlir::PatternRewriter& rewriter) const override {
    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    // Do not trace past upstream inserts/syncs here: dropping their SSA uses
    // would let greedy-rewriter DCE erase `tensor.insert` before it lowers.
    mlir::TypedValue<mlir::RankedTensorType> peer_tensor = MapDsmemTensor(
        b, op.getTensor(), op.getCtaRank(), op.getTensor().getType());
    rewriter.replaceOpWithNewOp<mlir::tensor::ExtractOp>(
        op, peer_tensor, ValueRange{op.getLocalIndex()});
    return success();
  }
};

class RewriteDsmemInsert : public OpRewritePattern<DsmemInsertOp> {
 public:
  RewriteDsmemInsert(mlir::MLIRContext* context,
                     const emitters::LowerTensorsConfig& config)
      : OpRewritePattern<DsmemInsertOp>(context), config_(config) {}

  LogicalResult matchAndRewrite(
      DsmemInsertOp op, mlir::PatternRewriter& rewriter) const override {
    Value dest = emitters::TraceDestinationBuffer(op.getDest());
    if (!dest) {
      return failure();
    }
    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    mlir::TypedValue<mlir::RankedTensorType> peer_tensor =
        MapDsmemTensor(b, dest, op.getCtaRank(), op.getDest().getType());
    // Emit the store directly instead of lowering to `tensor.insert` on
    // `peer_tensor`: `op` must return `op.getDest()`, so an unused
    // `tensor.insert` would be DCE'd.
    emitters::EmitTensorElementStore(op, peer_tensor,
                                     ValueRange{op.getLocalIndex()},
                                     op.getScalar(), config_, rewriter);
    rewriter.replaceOp(op, op.getDest());
    return success();
  }

 private:
  emitters::LowerTensorsConfig config_;
};

struct RewriteSyncThreads : OpRewritePattern<SyncThreadsOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(
      SyncThreadsOp op, mlir::PatternRewriter& rewriter) const override {
    auto barrier = mlir::gpu::BarrierOp::create(rewriter, op.getLoc());
    barrier.setScope(op.getScope());
    rewriter.replaceOp(op, op.getOperands());
    return success();
  }
};

llvm::StringRef GetAtomicSyncScope(const se::GpuComputeCapability& gpu_cc) {
  if (gpu_cc.IsRocm()) {
    return llvm::StringRef("agent-one-as");
  }
  return llvm::StringRef();
}

// AMDGPU SIMemoryLegalizer only applies agent scope L1 cache bypass when
// ordering is at least monotonic. CUDA and Intel GPU use unordered so atomic
// loads remain Ref only in LLVM alias analysis.
ml::AtomicOrdering GetAtomicLoadStoreOrdering(
    const se::GpuComputeCapability& gpu_cc) {
  return gpu_cc.IsRocm() ? ml::AtomicOrdering::monotonic
                         : ml::AtomicOrdering::unordered;
}

void SetAmdAtomicRMWAttrs(mlir::OpBuilder& b, ml::AtomicRMWOp rmw_op,
                          const se::GpuComputeCapability& gpu_cc) {
  if (!gpu_cc.IsRocm()) {
    return;
  }
  mlir::UnitAttr unit_attr = b.getUnitAttr();
  rmw_op->setDiscardableAttr(
      mlir::ROCDL::ROCDLDialect::NoRemoteMemoryAttrHelper::getNameStr(),
      unit_attr);
  rmw_op->setDiscardableAttr(
      mlir::ROCDL::ROCDLDialect::NoFineGrainedMemoryAttrHelper::getNameStr(),
      unit_attr);
}

bool IsGpuAtomicIntegral(Type element_type) {
  if (!element_type.isSignlessInteger()) {
    return false;
  }
  unsigned bit_width = element_type.getIntOrFloatBitWidth();
  return bit_width == 32 || bit_width == 64;
}

// Certain computations, such as float addition and integer maximization, can
// be implemented directly with an LLVM atomic instruction.
class RewriteGpuDirectAtomicRMW : public OpRewritePattern<AtomicRMWOp> {
 public:
  // Uses `benefit = 1` so `SimplifyAtomicRMWBody` (3) and
  // `ConvertInvariantAtomicRMWToStore` (2) run first, while shared vector
  // scalarization / CAS fallback (`PatternBenefit(0)`) runs only when direct
  // hardware atomic emission declines.
  RewriteGpuDirectAtomicRMW(mlir::MLIRContext* context,
                            const se::GpuComputeCapability& gpu_cc)
      : OpRewritePattern<AtomicRMWOp>(context, /*benefit=*/1),
        gpu_cc_(gpu_cc) {}

  LogicalResult matchAndRewrite(
      AtomicRMWOp op, mlir::PatternRewriter& rewriter) const override {
    if (op.getIndices().size() > 1 || op.getInput() == op.getResult()) {
      return rewriter.notifyMatchFailure(
          op, "only acyclic 0D and 1D tensors are supported");
    }
    if (!emitters::TraceDestinationBuffer(op.getInput())) {
      return rewriter.notifyMatchFailure(op,
                                         "cannot trace the destination buffer");
    }
    std::optional<emitters::AtomicModifierParameters> modifier_parameters =
        emitters::GetAtomicModifierParameters(op);
    if (!modifier_parameters.has_value()) {
      return rewriter.notifyMatchFailure(
          op, "atomic_rmw body is not a direct hardware modifier");
    }
    if (failed(rewriteAsDirectAtomicRMW(op, *modifier_parameters, rewriter))) {
      return rewriter.notifyMatchFailure(
          op, "target does not support direct hardware atomic_rmw");
    }
    rewriter.replaceOp(op, op.getInput());
    return success();
  }

 private:
  LogicalResult rewriteAsDirectAtomicRMW(
      AtomicRMWOp op,
      const emitters::AtomicModifierParameters& modifier_parameters,
      mlir::PatternRewriter& rewriter) const {
    Type element_type = op.getCurrentValue().getType();
    if (auto vector_type = mlir::dyn_cast<mlir::VectorType>(element_type)) {
      if (vector_type.isScalable() ||
          !vector_type.getElementType().isIntOrFloat()) {
        return failure();
      }
      const int64_t vector_bytes = CeilOfRatio<int64_t>(
          vector_type.getNumElements() *
              vector_type.getElementType().getIntOrFloatBitWidth(),
          8);
      if (emitters::GetGuaranteedByteAlignment(op.getInput(), op.getIndices(),
                                               op) < vector_bytes) {
        return failure();
      }
    }

    Location loc = op.getLoc();
    llvm::StringRef sync_scope = GetAtomicSyncScope(gpu_cc_);
    mlir::ImplicitLocOpBuilder b(loc, rewriter);

    auto materialize_addr_and_modifier = [&]() -> std::pair<Value, Value> {
      Value addr = emitters::CreateAtomicGep(op.getInput(), op.getIndices(), b);
      Value modifier_arg = emitters::MaterializeAtomicModifier(
          rewriter, loc, modifier_parameters.modifier);
      return {addr, modifier_arg};
    };

    if (std::optional<ml::AtomicBinOp> atomic_bin_op =
            emitters::GetIntegralAtomicBinOp(modifier_parameters.kind)) {
      if (!IsGpuAtomicIntegral(element_type)) {
        return failure();
      }
      auto [addr, modifier_arg] = materialize_addr_and_modifier();
      auto rmw_op = ml::AtomicRMWOp::create(
          rewriter, loc, *atomic_bin_op, addr, modifier_arg,
          ml::AtomicOrdering::monotonic, sync_scope);
      SetAmdAtomicRMWAttrs(rewriter, rmw_op, gpu_cc_);
      return success();
    }

    switch (modifier_parameters.kind) {
      case emitters::AtomicRMWKind::kFAdd:
      case emitters::AtomicRMWKind::kFSub: {
        bool negated =
            (modifier_parameters.kind == emitters::AtomicRMWKind::kFSub);
        if (const auto* rocm_cc = gpu_cc_.rocm_compute_capability()) {
          return emitAMDAtomicFAdd(loc, op, modifier_parameters.modifier,
                                   element_type, *rocm_cc, rewriter, negated);
        }
        if (gpu_cc_.IsOneAPI()) {
          return emitSPIRVAtomicFAdd(loc, op, modifier_parameters.modifier,
                                     element_type, rewriter, negated);
        }
        return emitNVidiaAtomicFAdd(
            loc, op, modifier_parameters.modifier, element_type,
            *gpu_cc_.cuda_compute_capability(), rewriter, negated);
      }
      case emitters::AtomicRMWKind::kFMax: {
        if (!element_type.isF32()) {
          return failure();
        }
        auto [addr, modifier_arg] = materialize_addr_and_modifier();
        rewriteAtomicFMaxAsIntAtomics(loc, modifier_arg, addr, sync_scope,
                                      rewriter);
        return success();
      }
      default:
        return failure();
    }
  }

  LogicalResult emitNVidiaAtomicFAdd(
      Location loc, AtomicRMWOp op, mlir::OpFoldResult modifier,
      Type element_type,
      const se::CudaComputeCapability& cuda_compute_capability, OpBuilder& b,
      bool negated) const {
    if (auto vector_type = mlir::dyn_cast<mlir::VectorType>(element_type)) {
      return emitNvidiaVectorizedAtomicFAdd(
          loc, op, modifier, vector_type, cuda_compute_capability, b, negated);
    }
    // "atom.add.f64 requires sm_60 or higher."
    // https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-atom
    bool is_supported_f16_atomic =
        element_type.isF16() &&
        cuda_compute_capability.IsAtLeast(se::CudaComputeCapability::kVolta);
    bool is_supported_bf16_atomic =
        element_type.isBF16() &&
        cuda_compute_capability.IsAtLeast(se::CudaComputeCapability::kHopper);
    bool is_supported_f64_atomic =
        element_type.isF64() &&
        cuda_compute_capability.IsAtLeast(se::CudaComputeCapability::kPascal);
    if (!element_type.isF32() && !is_supported_f16_atomic &&
        !is_supported_bf16_atomic && !is_supported_f64_atomic) {
      return failure();
    }
    mlir::ImplicitLocOpBuilder implicit_b(loc, b);
    Value addr =
        emitters::CreateAtomicGep(op.getInput(), op.getIndices(), implicit_b);
    Value modifier_arg = emitters::MaterializeAtomicModifier(b, loc, modifier);
    if (negated) {
      modifier_arg = arith::NegFOp::create(b, loc, modifier_arg);
    }

    auto rmw_op =
        ml::AtomicRMWOp::create(b, loc, ml::AtomicBinOp::fadd, addr,
                                modifier_arg, ml::AtomicOrdering::monotonic);
    rmw_op.setIgnoreDenormalMode(true);
    return success();
  }

  LogicalResult emitNvidiaVectorizedAtomicFAdd(
      Location loc, AtomicRMWOp op, mlir::OpFoldResult modifier,
      mlir::VectorType vector_type,
      const se::CudaComputeCapability& cuda_compute_capability, OpBuilder& b,
      bool negated) const {
    // Hopper supports 2 element and 4 element vectors of f32 in global memory.
    if (!(vector_type.getElementType().isF32() &&
          (vector_type.getNumElements() == 2 ||
           vector_type.getNumElements() == 4) &&
          cuda_compute_capability.IsAtLeast(
              se::CudaComputeCapability::kHopper)) ||
        IsSharedMemoryBuffer(op.getInput())) {
      return failure();
    }
    mlir::ImplicitLocOpBuilder implicit_b(loc, b);
    Value addr =
        emitters::CreateAtomicGep(op.getInput(), op.getIndices(), implicit_b);
    Value modifier_arg = emitters::MaterializeAtomicModifier(b, loc, modifier);
    if (negated) {
      modifier_arg = arith::NegFOp::create(b, loc, modifier_arg);
    }

    // TODO(https://github.com/llvm/llvm-project/issues/122760): Switch to
    // AtomicRMWOp once the bug is fixed. Currently vectorized AtomicRMWOp
    // lowers incorrectly to PTX due to a bug in NVPTX.  We use inline asm to
    // work around this.
    auto asm_dialect_attr =
        ml::AsmDialectAttr::get(b.getContext(), ml::AsmDialect::AD_ATT);
    std::string asm_string;
    std::string constraints;
    if (vector_type.getNumElements() == 2) {
      asm_string = "atom.global.v2.f32.add {$0, $1}, [$2], {$3, $4};";
      constraints = "=f,=f,l,f,f";
    } else if (vector_type.getNumElements() == 4) {
      asm_string =
          "atom.global.v4.f32.add {$0, $1, $2, $3}, [$4], {$5, $6, $7, $8};";
      constraints = "=f,=f,=f,=f,l,f,f,f,f";
    }
    SmallVector<Value> asm_operands{addr};
    for (int i = 0; i < vector_type.getNumElements(); ++i) {
      asm_operands.push_back(vector::ExtractOp::create(
          b, loc, modifier_arg,
          arith::ConstantIndexOp::create(b, loc, i).getResult()));
    }
    SmallVector<Type> output_types(vector_type.getNumElements(),
                                   vector_type.getElementType());
    auto output_type =
        ml::LLVMStructType::getLiteral(b.getContext(), output_types);
    ml::InlineAsmOp::create(b, loc, output_type, asm_operands, asm_string,
                            constraints,
                            /*has_side_effects=*/true,
                            /*is_align_stack=*/true, ml::TailCallKind::None,
                            /*convergent=*/false, asm_dialect_attr,
                            /*operand_attrs=*/mlir::ArrayAttr());
    return success();
  }

  LogicalResult emitAMDAtomicFAdd(
      Location loc, AtomicRMWOp op, mlir::OpFoldResult modifier,
      Type element_type,
      const se::RocmComputeCapability& rocm_compute_capability, OpBuilder& b,
      bool negated) const {
    if (auto vector_type = mlir::dyn_cast<mlir::VectorType>(element_type)) {
      bool supported_v2f16 =
          vector_type.getElementType().isF16() &&
          rocm_compute_capability.has_packed_fp16_atomics_support();
      bool supported_v2bf16 =
          vector_type.getElementType().isBF16() &&
          rocm_compute_capability.has_packed_bf16_atomics_support();
      if (vector_type.getNumElements() != 2 ||
          (!supported_v2f16 && !supported_v2bf16) ||
          IsSharedMemoryBuffer(op.getInput())) {
        return failure();
      }
    } else if (!element_type.isF32() && !element_type.isF16() &&
               !element_type.isBF16() && !element_type.isF64()) {
      return failure();
    } else if ((element_type.isF16() || element_type.isBF16()) &&
               IsSharedMemoryBuffer(op.getInput())) {
      return failure();
    }
    mlir::ImplicitLocOpBuilder implicit_b(loc, b);
    Value addr =
        emitters::CreateAtomicGep(op.getInput(), op.getIndices(), implicit_b);
    Value modifier_arg = emitters::MaterializeAtomicModifier(b, loc, modifier);
    if (negated) {
      modifier_arg = arith::NegFOp::create(b, loc, modifier_arg);
    }

    if ((element_type.isF16() &&
         rocm_compute_capability.has_packed_fp16_atomics_support()) ||
        (element_type.isBF16() &&
         rocm_compute_capability.has_packed_bf16_atomics_support())) {
      auto packed_type = mlir::VectorType::get({2}, element_type);
      auto i64_type = b.getI64Type();
      auto i32_type = b.getI32Type();
      auto i16_type = b.getI16Type();
      Value addr_int = ml::PtrToIntOp::create(b, loc, i64_type, addr);
      Value addr_masked = ml::AndOp::create(
          b, loc, addr_int, ml::ConstantOp::create(b, loc, i64_type, -4));

      Value offset = ml::AndOp::create(
          b, loc, ml::TruncOp::create(b, loc, i32_type, addr_int),
          ml::ConstantOp::create(b, loc, i32_type, 2));

      Value shift = ml::MulOp::create(
          b, loc, offset, ml::ConstantOp::create(b, loc, i32_type, 8));

      Value modifier_int =
          ml::BitcastOp::create(b, loc, i16_type, modifier_arg);

      Value modifier_masked = ml::ShlOp::create(
          b, loc, ml::ZExtOp::create(b, loc, i32_type, modifier_int), shift);

      constexpr int kGlobalMemory = 1;
      addr = ml::IntToPtrOp::create(
          b, loc, ml::LLVMPointerType::get(b.getContext(), kGlobalMemory),
          addr_masked);

      modifier_arg =
          ml::BitcastOp::create(b, loc, packed_type, modifier_masked);
    }

    auto rmw_op = ml::AtomicRMWOp::create(
        b, loc, ml::AtomicBinOp::fadd, addr, modifier_arg,
        ml::AtomicOrdering::monotonic, GetAtomicSyncScope(gpu_cc_));
    rmw_op.setIgnoreDenormalMode(true);
    SetAmdAtomicRMWAttrs(b, rmw_op, gpu_cc_);

    return success();
  }

  LogicalResult emitSPIRVAtomicFAdd(Location loc, AtomicRMWOp op,
                                    mlir::OpFoldResult modifier,
                                    Type element_type, OpBuilder& b,
                                    bool negated) const {
    if (mlir::isa<mlir::VectorType>(element_type)) {
      return failure();
    }
    // TODO(intel-tf): Expand support to 16 bit floating precisions on supported
    // platforms.
    if (!element_type.isF32() && !element_type.isF64()) {
      return failure();
    }
    mlir::ImplicitLocOpBuilder implicit_b(loc, b);
    Value addr =
        emitters::CreateAtomicGep(op.getInput(), op.getIndices(), implicit_b);
    Value modifier_arg = emitters::MaterializeAtomicModifier(b, loc, modifier);
    if (negated) {
      modifier_arg = arith::NegFOp::create(b, loc, modifier_arg);
    }

    auto rmw_op =
        ml::AtomicRMWOp::create(b, loc, ml::AtomicBinOp::fadd, addr,
                                modifier_arg, ml::AtomicOrdering::monotonic);
    rmw_op.setIgnoreDenormalMode(true);
    return success();
  }

  void rewriteAtomicFMaxAsIntAtomics(Location loc, Value modifier_arg,
                                     Value addr, llvm::StringRef sync_scope,
                                     OpBuilder& b) const {
    Type element_type = modifier_arg.getType();
    CHECK(element_type.isF32());
    // Evaluating floating max using integer atomics has the limitation of not
    // propagating -NaNs. To handle this, we check if the update value is -NaN
    // and convert it to a positive one by dropping the sign-bit.
    Value current = emitters::CreateAtomicLoad(
        b, loc, element_type, addr, GetAtomicLoadStoreOrdering(gpu_cc_),
        sync_scope);

    Value current_is_nan =
        ml::FCmpOp::create(b, loc, ml::FCmpPredicate::uno, current, current);
    auto is_current_nan =
        scf::IfOp::create(b, loc, /*resultTypes=*/TypeRange{}, current_is_nan,
                          /*addThenBlock=*/true, /*addElseBlock=*/true);
    auto if_current_nan_then_builder =
        OpBuilder::atBlockEnd(is_current_nan.thenBlock(), b.getListener());
    scf::YieldOp::create(if_current_nan_then_builder, loc);

    auto if_current_nan_else_builder =
        OpBuilder::atBlockEnd(is_current_nan.elseBlock(), b.getListener());
    Value is_modifier_nan =
        ml::FCmpOp::create(if_current_nan_else_builder, loc,
                           ml::FCmpPredicate::uno, modifier_arg, modifier_arg);
    auto f32_nan = mlir::APFloat::getNaN(mlir::APFloat::IEEEsingle());
    Value nan = ml::ConstantOp::create(if_current_nan_else_builder, loc,
                                       b.getF32Type(), f32_nan);
    Value no_negative_nan_source = ml::SelectOp::create(
        if_current_nan_else_builder, loc, is_modifier_nan, nan, modifier_arg);
    Value current_less_than_modifier = ml::FCmpOp::create(
        if_current_nan_else_builder, loc, ml::FCmpPredicate::ult, current,
        no_negative_nan_source);

    // This check allows us to skip the atomic update all-together at the
    // expense of reading the value in memory for every update.
    auto if_need_update = scf::IfOp::create(if_current_nan_else_builder, loc,
                                            /*resultTypes=*/TypeRange{},
                                            current_less_than_modifier,
                                            /*withElseRegion=*/true,
                                            /*addElseBlock=*/false);
    scf::YieldOp::create(if_current_nan_else_builder, loc);

    auto then_builder =
        OpBuilder::atBlockEnd(if_need_update.thenBlock(), b.getListener());
    Value source_float_as_int = arith::BitcastOp::create(
        then_builder, loc, then_builder.getI32Type(), no_negative_nan_source);
    Value c0 = ml::ConstantOp::create(then_builder, loc, b.getI32Type(), 0);
    Value is_not_negative = ml::ICmpOp::create(
        then_builder, loc, ml::ICmpPredicate::sge, source_float_as_int, c0);
    scf::IfOp::create(
        then_builder, loc, is_not_negative,
        [&](OpBuilder& nested_b, Location nested_loc) {
          // atomicMax((int *)address, __float_as_int(val))
          auto rmw_op = ml::AtomicRMWOp::create(
              nested_b, loc, ml::AtomicBinOp::max, addr, source_float_as_int,
              ml::AtomicOrdering::monotonic, sync_scope);
          SetAmdAtomicRMWAttrs(nested_b, rmw_op, gpu_cc_);
          scf::YieldOp::create(nested_b, nested_loc);
        },
        [&](OpBuilder& nested_b, Location nested_loc) {
          // atomicMin((unsigned int *)address, __float_as_uint(val))
          auto rmw_op = ml::AtomicRMWOp::create(
              nested_b, loc, ml::AtomicBinOp::umin, addr, source_float_as_int,
              ml::AtomicOrdering::monotonic, sync_scope);
          SetAmdAtomicRMWAttrs(nested_b, rmw_op, gpu_cc_);
          scf::YieldOp::create(nested_b, nested_loc);
        });
    scf::YieldOp::create(then_builder, loc);
  }

  se::GpuComputeCapability gpu_cc_;
};

class RewriteGpuSetDynamicDimSize
    : public OpRewritePattern<SetDynamicDimSizeOp> {
 public:
  RewriteGpuSetDynamicDimSize(mlir::MLIRContext* context,
                              const se::GpuComputeCapability& gpu_cc)
      : OpRewritePattern<SetDynamicDimSizeOp>(context, /*benefit=*/2),
        load_ordering_(GetAtomicLoadStoreOrdering(gpu_cc)),
        sync_scope_(GetAtomicSyncScope(gpu_cc)) {}

  LogicalResult matchAndRewrite(
      SetDynamicDimSizeOp op, mlir::PatternRewriter& rewriter) const override {
    if (static_cast<int64_t>(op.getDim()) != 0) {
      return rewriter.notifyMatchFailure(op, "only dim 0 can start mid-word");
    }
    auto tensor_type =
        mlir::cast<mlir::RankedTensorType>(op.getTensor().getType());
    std::optional<int> sub_byte_width =
        emitters::GetSubByteBitWidth(tensor_type.getElementType());
    if (!sub_byte_width) {
      return rewriter.notifyMatchFailure(op, "element type is byte-sized");
    }
    int64_t packed_bytes =
        CeilOfRatio<int64_t>(tensor_type.getNumElements(), 8 / *sub_byte_width);
    int64_t misalign = packed_bytes % 4;
    if (misalign == 0) {
      return rewriter.notifyMatchFailure(op, "dim 0 metadata is word-aligned");
    }
    Value base_tensor = emitters::TraceDestinationBuffer(op.getTensor());
    if (!base_tensor) {
      return rewriter.notifyMatchFailure(
          op, "deferring untraceable buffer error to fallback pattern");
    }

    // On GPU, sub-byte writes use 32-bit cmpxchg on the enclosing aligned
    // word. When dim 0 starts mid-word, update the overlapping aligned word
    // with cmpxchg so concurrent tail writes cannot clobber the low bytes of
    // the size, then write only the remaining bytes in the next word.
    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    Value tensor_ptr =
        UnrealizedConversionCastOp::create(
            b, ml::LLVMPointerType::get(b.getContext()), base_tensor)
            .getResult(0);
    Type i32_type = b.getI32Type();
    int64_t aligned_offset = packed_bytes - misalign;
    int low_bits = static_cast<int>(misalign * 8);
    uint32_t low_mask_val = (uint32_t{1} << low_bits) - 1;

    Value aligned_addr =
        emitters::AddByteOffsetToPointer(b, tensor_ptr, aligned_offset);
    Value low_mask =
        ml::ConstantOp::create(b, i32_type, static_cast<int32_t>(low_mask_val));
    Value low_shift = ml::ConstantOp::create(b, i32_type, low_bits);
    Value shifted_size = ml::ShlOp::create(b, op.getSize(), low_shift);
    Value initial = emitters::CreateAtomicLoad(
        b, op.getLoc(), i32_type, aligned_addr, load_ordering_, sync_scope_);

    scf::WhileOp::create(
        b, TypeRange{i32_type}, ValueRange{initial},
        [&](mlir::OpBuilder& builder, Location loc, ValueRange values) {
          mlir::ImplicitLocOpBuilder loop_b(loc, builder);
          Value old_value = values[0];
          Value preserved = ml::AndOp::create(loop_b, old_value, low_mask);
          Value new_value = ml::OrOp::create(loop_b, preserved, shifted_size);
          Value cmpxchg = ml::AtomicCmpXchgOp::create(
              loop_b, loc, aligned_addr, old_value, new_value,
              /*success_ordering=*/ml::AtomicOrdering::monotonic,
              /*failure_ordering=*/ml::AtomicOrdering::monotonic, sync_scope_);
          Value next = ml::ExtractValueOp::create(loop_b, cmpxchg, 0);
          Value ok = ml::ExtractValueOp::create(loop_b, cmpxchg, 1);
          Value low_bit = ml::ConstantOp::create(
              loop_b, loop_b.getOneAttr(loop_b.getI1Type()));
          Value not_ok = ml::XOrOp::create(loop_b, ok, low_bit);
          scf::ConditionOp::create(loop_b, not_ok, ValueRange{next});
        },
        [&](mlir::OpBuilder& builder, Location loc, ValueRange values) {
          scf::YieldOp::create(builder, loc, values);
        });

    Value tail_addr =
        emitters::AddByteOffsetToPointer(b, tensor_ptr, aligned_offset + 4);
    int high_shift_bits = 32 - low_bits;
    Value high_shifted = ml::LShrOp::create(
        b, op.getSize(), ml::ConstantOp::create(b, i32_type, high_shift_bits));
    if (misalign == 1) {
      Value byte_val = ml::TruncOp::create(b, b.getI8Type(), high_shifted);
      ml::StoreOp::create(b, byte_val, tail_addr, /*alignment=*/1);
    } else if (misalign == 2) {
      Value i16_val = ml::TruncOp::create(b, b.getI16Type(), high_shifted);
      ml::StoreOp::create(b, i16_val, tail_addr, /*alignment=*/2);
    } else {
      Value low_i16 = ml::TruncOp::create(b, b.getI16Type(), high_shifted);
      ml::StoreOp::create(b, low_i16, tail_addr, /*alignment=*/2);
      Value top_byte = ml::TruncOp::create(
          b, b.getI8Type(),
          ml::LShrOp::create(b, high_shifted,
                             ml::ConstantOp::create(b, i32_type, 16)));
      Value top_addr =
          emitters::AddByteOffsetToPointer(b, tensor_ptr, aligned_offset + 6);
      ml::StoreOp::create(b, top_byte, top_addr, /*alignment=*/1);
    }

    rewriter.replaceOp(op, op.getTensor());
    return success();
  }

 private:
  ml::AtomicOrdering load_ordering_;
  llvm::StringRef sync_scope_;
};

// Traces an address to its function argument; null for shared memory,
// constants, allocas and arguments of non-entry blocks.
mlir::BlockArgument GetGlobalBufferArg(Value addr) {
  while (auto gep = addr.getDefiningOp<ml::GEPOp>()) {
    addr = gep.getBase();
  }
  while (auto cast = addr.getDefiningOp<UnrealizedConversionCastOp>()) {
    addr = cast.getOperand(0);
  }
  if (addr.getDefiningOp<ml::AddrSpaceCastOp>() ||
      addr.getDefiningOp<ml::AddressOfOp>() ||
      addr.getDefiningOp<ml::AllocaOp>()) {
    return nullptr;
  }
  auto arg = mlir::dyn_cast<mlir::BlockArgument>(addr);
  if (!arg || !arg.getOwner()->isEntryBlock() ||
      !mlir::isa<mlir::func::FuncOp>(arg.getOwner()->getParentOp())) {
    return nullptr;
  }
  return arg;
}

bool ArgHasAttr(mlir::BlockArgument arg, llvm::StringRef name) {
  auto func = mlir::dyn_cast<mlir::func::FuncOp>(arg.getOwner()->getParentOp());
  return func && func.getArgAttr(arg.getArgNumber(), name) != nullptr;
}

// Slice index of an arg; args with the same index share a buffer.
std::optional<int64_t> GetSliceIndex(mlir::BlockArgument arg) {
  auto func = mlir::dyn_cast<mlir::func::FuncOp>(arg.getOwner()->getParentOp());
  if (!func) {
    return std::nullopt;
  }
  auto index = func.getArgAttrOfType<mlir::IntegerAttr>(arg.getArgNumber(),
                                                        "xla.slice_index");
  if (!index) {
    return std::nullopt;
  }
  return index.getInt();
}

// What the entry functions tell about the buffers behind the args.
class EntryArgInfo {
 public:
  explicit EntryArgInfo(mlir::ModuleOp module) {
    for (auto func : module.getOps<mlir::func::FuncOp>()) {
      if (!func->hasAttr("xla.entry")) {
        continue;
      }
      contiguous_output_ |= func->hasAttr(emitters::kXlaContiguousOutputAttr);
      for (mlir::BlockArgument arg : func.getArguments()) {
        auto size = func.getArgAttrOfType<mlir::IntegerAttr>(
            arg.getArgNumber(), ml::LLVMDialect::getDereferenceableAttrName());
        if (std::optional<int64_t> index = GetSliceIndex(arg); index && size) {
          int64_t& bytes = slice_bytes_[*index];
          bytes = std::max(bytes, size.getInt());
        }
      }
    }
  }

  // Buffer size behind an arg; 0 if unknown.
  int64_t ArgBytes(mlir::BlockArgument arg) const {
    auto func =
        mlir::dyn_cast<mlir::func::FuncOp>(arg.getOwner()->getParentOp());
    if (!func) {
      return 0;
    }
    if (auto size = func.getArgAttrOfType<mlir::IntegerAttr>(
            arg.getArgNumber(),
            ml::LLVMDialect::getDereferenceableAttrName())) {
      return size.getInt();
    }
    std::optional<int64_t> index = GetSliceIndex(arg);
    return index ? slice_bytes_.lookup(*index) : 0;
  }

  // Set by loop and concatenate emitters.
  bool contiguous_output() const { return contiguous_output_; }

 private:
  // Slice sizes from the entry function; args of the functions it calls have
  // no llvm.dereferenceable.
  llvm::DenseMap<int64_t, int64_t> slice_bytes_;
  bool contiguous_output_ = false;
};

// Whether `arg` is a large invariant input read once, or not broadcast in a
// non-contiguous kernel.
bool IsStreamedInput(mlir::BlockArgument arg, const EntryArgInfo& entry_args,
                     int64_t stream_bytes) {
  if (!ArgHasAttr(arg, emitters::kXlaInvariantAttr) ||
      entry_args.ArgBytes(arg) < stream_bytes) {
    return false;
  }
  return ArgHasAttr(arg, emitters::kXlaStreamedOnceAttr) ||
         (!entry_args.contiguous_output() &&
          ArgHasAttr(arg, emitters::kXlaNotBroadcastAttr));
}

struct BufferAccesses {
  // A load streams an input, see IsStreamedInput.
  bool streams_input = false;
  // An output shares a slice with a loaded input.
  bool overwrites_input = false;
  // Large outputs not read back.
  llvm::DenseSet<Value> streamable_outputs;
};

BufferAccesses CollectBufferAccesses(mlir::ModuleOp module,
                                     const EntryArgInfo& entry_args,
                                     int64_t stream_bytes) {
  BufferAccesses accesses;
  // Buffer args read in the kernel, and the slices behind them.
  llvm::DenseSet<Value> loaded_args;
  llvm::DenseSet<int64_t> loaded_slices;
  module->walk([&](ml::LoadOp load) {
    mlir::BlockArgument arg = GetGlobalBufferArg(load.getAddr());
    if (!arg) {
      return;
    }
    loaded_args.insert(arg);
    if (std::optional<int64_t> index = GetSliceIndex(arg)) {
      loaded_slices.insert(*index);
    }
    accesses.streams_input |= IsStreamedInput(arg, entry_args, stream_bytes);
  });
  module->walk([&](ml::StoreOp store) {
    mlir::BlockArgument arg = GetGlobalBufferArg(store.getAddr());
    if (!arg || ArgHasAttr(arg, emitters::kXlaInvariantAttr) ||
        loaded_args.contains(arg)) {
      return;
    }
    if (std::optional<int64_t> index = GetSliceIndex(arg)) {
      accesses.overwrites_input |= loaded_slices.contains(*index);
    }
    if (entry_args.ArgBytes(arg) >= stream_bytes) {
      accesses.streamable_outputs.insert(arg);
    }
  });
  return accesses;
}

// Hints the loads of streamed inputs. Pieces, and inputs another instruction
// also reads below `read_elsewhere_bytes`, stay temporal.
void EmitNontemporalLoadHints(mlir::ModuleOp module,
                              const EntryArgInfo& entry_args,
                              int64_t stream_bytes,
                              int64_t read_elsewhere_bytes) {
  module->walk([&](ml::LoadOp load) {
    mlir::BlockArgument arg = GetGlobalBufferArg(load.getAddr());
    if (arg && IsStreamedInput(arg, entry_args, stream_bytes) &&
        !ArgHasAttr(arg, emitters::kXlaPiecewiseReadsAttr) &&
        (!ArgHasAttr(arg, emitters::kXlaReadElsewhereAttr) ||
         entry_args.ArgBytes(arg) >= read_elsewhere_bytes)) {
      load.setNontemporal(true);
    }
  });
}

void EmitNontemporalStoreHints(mlir::ModuleOp module,
                               const llvm::DenseSet<Value>& outputs) {
  module->walk([&](ml::StoreOp store) {
    mlir::BlockArgument arg = GetGlobalBufferArg(store.getAddr());
    if (arg && outputs.contains(arg)) {
      store.setNontemporal(true);
    }
  });
}

// ROCm only: gfx942 and gfx950 loads and stores.
void EmitNontemporalHints(mlir::ModuleOp module,
                          const se::GpuComputeCapability& gpu_cc,
                          int64_t l2_bytes) {
  const NontemporalHintTargets nt_targets = GetNontemporalHintTargets(gpu_cc);
  if (!nt_targets.loads && !nt_targets.stores) {
    return;
  }
  // Stream buffers of the target's multiple of L2 or more; L2 = 0 disables the
  // hints. Inputs another instruction also reads stay temporal below 64x L2
  // (MI300X Infinity Cache).
  static constexpr int64_t kNontemporalReadElsewhereL2Multiple = 64;
  if (l2_bytes <= 0) {
    return;
  }
  const int64_t stream_bytes =
      static_cast<int64_t>(nt_targets.stream_l2_multiple) * l2_bytes;
  const int64_t read_elsewhere_bytes =
      kNontemporalReadElsewhereL2Multiple * l2_bytes;

  const EntryArgInfo entry_args(module);
  const BufferAccesses accesses =
      CollectBufferAccesses(module, entry_args, stream_bytes);
  // No load hints if the kernel overwrites an input.
  if (nt_targets.loads &&
      !(nt_targets.out_of_place_loads && accesses.overwrites_input)) {
    EmitNontemporalLoadHints(module, entry_args, stream_bytes,
                             read_elsewhere_bytes);
  }
  // Stores: only in contiguous kernels that stream an input; gfx942 hints one
  // output.
  if (nt_targets.stores && entry_args.contiguous_output() &&
      accesses.streams_input &&
      !(nt_targets.single_output_stores &&
        accesses.streamable_outputs.size() > 1)) {
    EmitNontemporalStoreHints(module, accesses.streamable_outputs);
  }
}

// The facts are only for EmitNontemporalHints.
void RemoveNontemporalHintFacts(mlir::ModuleOp module) {
  for (auto func : module.getOps<mlir::func::FuncOp>()) {
    func->removeAttr(emitters::kXlaContiguousOutputAttr);
    for (unsigned i = 0; i < func.getNumArguments(); ++i) {
      for (llvm::StringRef name :
           {emitters::kXlaStreamedOnceAttr, emitters::kXlaNotBroadcastAttr,
            emitters::kXlaReadElsewhereAttr,
            emitters::kXlaPiecewiseReadsAttr}) {
        func.removeArgAttr(i, name);
      }
    }
  }
}

class LowerTensorsPass : public impl::LowerTensorsPassBase<LowerTensorsPass> {
 public:
  using LowerTensorsPassBase::LowerTensorsPassBase;

  explicit LowerTensorsPass(const se::GpuComputeCapability& gpu_cc,
                            int64_t l2_cache_size)
      : gpu_cc_(gpu_cc) {
    l2_cache_size_ = l2_cache_size;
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

    mlir::MLIRContext* context = &getContext();
    mlir::RewritePatternSet alloc_patterns(context);
    alloc_patterns.add<RewriteAllocateShared>(context);
    mlir::walkAndApplyPatterns(getOperation(), std::move(alloc_patterns));

    const se::CudaComputeCapability* cuda_cc =
        gpu_cc_.cuda_compute_capability();
    emitters::LowerTensorsConfig config;
    config.allow_mixed_tensor_results = false;
    config.atomic_sub_byte_inserts = true;
    config.min_atomic_bit_width = 32;
    config.max_cas_bit_width =
        (cuda_cc != nullptr && cuda_cc->IsAtLeastHopper()) ? 128 : 64;
    config.max_direct_atomic_store_bit_width = 64;
    config.bitcast_fp64_atomic_store = gpu_cc_.IsOneAPI();
    config.atomic_sync_scope = std::string(GetAtomicSyncScope(gpu_cc_));
    config.atomic_load_store_ordering = GetAtomicLoadStoreOrdering(gpu_cc_);

    const bool supports_cta_cluster =
        cuda_cc != nullptr && cuda_cc->IsAtLeastHopper();
    if (mlir::failed(
            ValidateClusterOps(getOperation(), supports_cta_cluster))) {
      signalPassFailure();
      return;
    }

    if (mlir::failed(emitters::LowerTensors(
            getOperation(), config, [&](mlir::RewritePatternSet& patterns) {
              patterns.add<RewriteSyncThreads, RewriteDsmemExtract>(context);
              patterns.add<RewriteDsmemInsert>(context, config);
              patterns
                  .add<RewriteGpuDirectAtomicRMW, RewriteGpuSetDynamicDimSize>(
                      context, gpu_cc_);
            }))) {
      signalPassFailure();
      return;
    }

    EmitNontemporalHints(getOperation(), gpu_cc_, l2_cache_size_);
    RemoveNontemporalHintFacts(getOperation());
  }

 private:
  se::GpuComputeCapability gpu_cc_;
};

}  // namespace

std::unique_ptr<mlir::Pass> createLowerTensorsPass(
    const se::GpuComputeCapability& gpu_cc, int64_t l2_cache_size) {
  return std::make_unique<LowerTensorsPass>(gpu_cc, l2_cache_size);
}

}  // namespace xla::gpu
