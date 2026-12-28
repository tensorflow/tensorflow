/* Copyright 2024 The OpenXLA Authors.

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
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/numeric/bits.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "google/protobuf/text_format.h"
#include "xla/backends/gpu/codegen/emitters/ir/xla_gpu_ops.h"
#include "xla/backends/gpu/codegen/emitters/transforms/passes.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/transforms/atomic_rmw_utils.h"
#include "xla/codegen/emitters/transforms/lower_tensors_common.h"
#include "xla/hlo/analysis/indexing/symbolic_map.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/gpu_compute_capability.h"
#include "xla/stream_executor/gpu_compute_capability.pb.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"

namespace xla {
namespace gpu {

#define GEN_PASS_DEF_VECTORIZELOADSANDSTORESPASS
#include "xla/backends/gpu/codegen/emitters/transforms/passes.h.inc"

namespace {

using mlir::Value;

namespace arith = ::mlir::arith;
namespace scf = mlir::scf;
namespace se = stream_executor;

// Tries to find the stride of a symbol or dimension in an affine expression.
// Returns std::nullopt if the stride could not be determined.
//
// Note: this function only attempts to handle the cases where the stride is
// known to be 0 or 1.
//
// Example: the stride of `d0` in `(d0 + d1)` is 1.
// Example: the stride of `d0` in `d0 * 2` is unknown (nullopt).
std::optional<int> GetStride(SymbolicExpr expr, SymbolicExpr dim_or_sym) {
  if (expr.IsBinaryOp()) {
    auto lhs_stride = GetStride(expr.GetLHS(), dim_or_sym);
    auto rhs_stride = GetStride(expr.GetRHS(), dim_or_sym);

    if (expr.GetType() == SymbolicExprType::kAdd) {
      if (lhs_stride && rhs_stride) {
        return *lhs_stride + *rhs_stride;
      }
      return std::nullopt;
    }
    // Just return 0 if the expression doesn't occur on either side.
    if (lhs_stride == 0 && rhs_stride == 0) {
      return 0;
    }
    // Otherwise, we don't know the stride.
    return std::nullopt;
  }
  return expr == dim_or_sym ? 1 : 0;
}

int64_t GetAlignmentOfRemainder(SymbolicExpr expr, SymbolicExpr dim_or_sym) {
  if (expr.IsBinaryOp()) {
    auto lhs_align = GetAlignmentOfRemainder(expr.GetLHS(), dim_or_sym);
    auto rhs_align = GetAlignmentOfRemainder(expr.GetRHS(), dim_or_sym);

    std::optional<int64_t> rhs_cst = std::nullopt;
    if (expr.GetRHS().GetType() == SymbolicExprType::kConstant) {
      rhs_cst = expr.GetRHS().GetValue();
    }

    switch (expr.GetType()) {
      case SymbolicExprType::kAdd:
        if (expr.GetLHS() == dim_or_sym) {
          return rhs_align;
        }
        if (expr.GetRHS() == dim_or_sym) {
          return lhs_align;
        }
        return std::gcd(lhs_align, rhs_align);
      case SymbolicExprType::kMul:
        return lhs_align * rhs_align;
      case SymbolicExprType::kFloorDiv:
      case SymbolicExprType::kCeilDiv:
        return 1;
      case SymbolicExprType::kMod:
        // (a * c) % (b * c) = (a % b) * c.
        return std::gcd(lhs_align, rhs_align);
      default:
        llvm_unreachable("expr is none of the binary expressions");
    }
  }
  if (expr.GetType() == SymbolicExprType::kConstant) {
    return expr.GetValue();
  }
  return 1;
}

// Attempts to extract the vector type for the given loop. This means:
// - checks that the lower bound is 0
// - checks that the step is 1
// - checks that the upper bound is a power of 2 between 2 and 32.
// Returns a vector type with the given upper bound and the tensor's element
// type.
// All tensors are 1D after flatten-tensors pass.
mlir::VectorType GetVectorType(mlir::RankedTensorType tensor_type,
                               scf::ForOp loop) {
  if (tensor_type.getEncoding()) {
    return nullptr;
  }
  if (tensor_type.getRank() != 1) {
    return nullptr;
  }
  if (!mlir::VectorType::isValidElementType(tensor_type.getElementType())) {
    return nullptr;
  }
  if (mlir::getConstantIntValue(loop.getStep()) != 1 ||
      mlir::getConstantIntValue(loop.getLowerBound()) != 0) {
    return nullptr;
  }
  std::optional<int64_t> vector_size =
      mlir::getConstantIntValue(loop.getUpperBound());
  if (vector_size < 2 || vector_size > 32 ||
      !absl::has_single_bit(static_cast<unsigned int>(*vector_size))) {
    return nullptr;  // Unsupported vector size.
  }
  int vector_bit_width = tensor_type.getElementTypeBitWidth() * *vector_size;
  if (vector_bit_width < 8 || vector_bit_width > 256) {
    return nullptr;  // Vector size is not byte-aligned or is too large.
  }
  if (tensor_type.getShape().back() < *vector_size ||
      tensor_type.getShape().back() % *vector_size) {
    return nullptr;  // Misaligned start indices.
  }
  return mlir::VectorType::get({*vector_size}, tensor_type.getElementType());
}

// The result of matching an atomic_rmw loop for vectorization: the loop's
// `accumulator` (vector<N>) is added to memory with N / `atom_width` atomics.
// `atom_width` is N on CUDA and 2 on ROCm (packed 16-bit atomics).
struct AtomicVectorization {
  mlir::VectorType accumulator;
  int atom_width;
};

bool TypeHasPackedAtomics(mlir::Type elem,
                          const se::RocmComputeCapability& rocm_cc) {
  return (elem.isF16() && rocm_cc.has_packed_fp16_atomics_support()) ||
         (elem.isBF16() && rocm_cc.has_packed_bf16_atomics_support());
}

// Support 2xf32 and 4xf32 vectors on CUDA (Hopper+) as described in
// https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-atom
// and 2x/4x/8x f16/bf16 on ROCm GPUs with packed 16-bit atomics (paired into
// `vector<2>` atomics). Support for more vector types can be added here.
std::optional<AtomicVectorization> GetVectorTypeForAtomicRMW(
    mlir::RankedTensorType tensor_type, scf::ForOp loop,
    const se::GpuComputeCapability& gpu_cc) {
  if (tensor_type.getEncoding()) {
    return std::nullopt;
  }
  if (tensor_type.getRank() != 1) {
    return std::nullopt;
  }
  if (mlir::getConstantIntValue(loop.getStep()) != 1 ||
      mlir::getConstantIntValue(loop.getLowerBound()) != 0) {
    return std::nullopt;
  }

  mlir::Type elem = tensor_type.getElementType();
  std::optional<int> vector_size =
      mlir::getConstantIntValue(loop.getUpperBound());

  int atom_width = 0;
  if (const auto* cuda_cc = gpu_cc.cuda_compute_capability();
      cuda_cc != nullptr) {
    // CUDA Hopper+: 2xf32 and 4xf32, a single vectorized atomic.
    if (!cuda_cc->IsAtLeastHopper()) {
      return std::nullopt;
    }
    if (elem != mlir::Float32Type::get(loop.getContext())) {
      return std::nullopt;
    }
    if (vector_size != 2 && vector_size != 4) {
      return std::nullopt;
    }
    atom_width = *vector_size;
  } else if (const auto* rocm_cc = gpu_cc.rocm_compute_capability();
             rocm_cc != nullptr) {
    // ROCm: 2x/4x/8x f16/bf16 where the arch has packed 16-bit atomics, paired
    // into `vector<2>` atomics.
    if (!TypeHasPackedAtomics(elem, *rocm_cc)) {
      return std::nullopt;
    }
    if (vector_size != 2 && vector_size != 4 && vector_size != 8) {
      return std::nullopt;
    }
    atom_width = 2;
  } else {
    return std::nullopt;
  }

  // Misaligned start indices.
  if (tensor_type.getShape().back() < *vector_size ||
      tensor_type.getShape().back() % atom_width) {
    return std::nullopt;
  }
  return AtomicVectorization{mlir::VectorType::get({*vector_size}, elem),
                             atom_width};
}

// Returns `index` with the induction variable of `loop` replaced by 0, if
// `index` is contiguous in the induction variable and the rest of it is a
// multiple of `alignment` elements.
std::optional<Value> GetVectorBaseIndices(Value index, scf::ForOp loop,
                                          int64_t alignment,
                                          mlir::ImplicitLocOpBuilder& b) {
  Value induction_var = loop.getInductionVar();
  if (index == induction_var) {
    return arith::ConstantIndexOp::create(b, 0);
  }

  auto apply_indexing =
      mlir::dyn_cast_or_null<ApplyIndexingOp>(index.getDefiningOp());
  if (!apply_indexing) {
    return std::nullopt;
  }

  // We don't generate these, but they are allowed in theory.
  if (apply_indexing->getNumResults() != 1) {
    return std::nullopt;
  }
  auto map = apply_indexing.getSymbolicMap();

  int induction_var_operand_index;
  SymbolicExpr induction_var_expr;
  for (auto [index, operand] : llvm::enumerate(apply_indexing.getOperands())) {
    if (operand == induction_var) {
      if (induction_var_expr) {
        // The induction variable should be used only once.
        return std::nullopt;
      }
      induction_var_operand_index = index;
      induction_var_expr =
          index < map.GetNumDims()
              ? map.GetDimExpression(index)
              : map.GetSymbolExpression(index - map.GetNumDims());
    } else if (!operand.getParentRegion()->isProperAncestor(
                   &loop.getBodyRegion())) {
      // If the operand is defined inside the loop, we can't hoist the
      // apply_indexing outside the loop.
      return std::nullopt;
    }
  }
  if (!induction_var_expr) {
    return std::nullopt;
  }

  if (GetStride(map.GetResult(0), induction_var_expr) != 1) {
    // The indexing map is not contiguous in the vectorized dimension.
    return std::nullopt;
  }

  if (GetAlignmentOfRemainder(map.GetResult(0), induction_var_expr) %
      alignment) {
    return std::nullopt;
  }

  auto operands = llvm::to_vector(apply_indexing.getOperands());
  operands[induction_var_operand_index] = arith::ConstantIndexOp::create(b, 0);

  return ApplyIndexingOp::create(b, operands, apply_indexing.getIndexingMap())
      ->getResult(0);
}

bool IsSubByteIntOrFloatType(mlir::Type type) {
  return type.isIntOrFloat() && type.getIntOrFloatBitWidth() < 8;
}

bool IsConflictFree(mlir::tensor::ExtractOp op) {
  return op.getTensor().getParentRegion()->isProperAncestor(
      op->getParentRegion());
}

class VectorizeLoad : public mlir::OpRewritePattern<mlir::tensor::ExtractOp> {
 public:
  VectorizeLoad(mlir::MLIRContext* context,
                const se::GpuComputeCapability& gpu_cc)
      : OpRewritePattern<mlir::tensor::ExtractOp>(context), gpu_cc_(gpu_cc) {}

  mlir::LogicalResult matchAndRewrite(
      mlir::tensor::ExtractOp op,
      mlir::PatternRewriter& rewriter) const override {
    auto loop = mlir::dyn_cast_or_null<scf::ForOp>(op->getParentOp());
    if (!loop) {
      return rewriter.notifyMatchFailure(op, "no loop found");
    }
    if (!IsConflictFree(op)) {
      return rewriter.notifyMatchFailure(op,
                                         "source may be written in the loop");
    }

    auto vector_type = GetVectorType(op.getTensor().getType(), loop);
    if (!vector_type) {
      return rewriter.notifyMatchFailure(op, "not a vectorizable loop");
    }
    // Prevent vectorization when a (possibly transitive) user of the extract op
    // truncates to a sub-byte type. The LLVM's InstCombine pass folds trunc op.
    // For example,
    // trunc (extractelement <4 x i8> %X, i64 0) to i2 ->
    // extractelement <16 x i2> (bitcast <4 x i8> %X to <16 x i2>), i64 0. The
    // sub-byte vector types are not supported in the LLVM SPIR-V backend.
    llvm::DenseSet<mlir::Operation*> visited;
    std::function<bool(mlir::Operation*)> has_sub_byte_trunc_user =
        [&](mlir::Operation* op) {
          if (!visited.insert(op).second) {
            return false;
          }
          return absl::c_any_of(op->getUsers(), [&](mlir::Operation* user) {
            auto trunc = mlir::dyn_cast<mlir::arith::TruncIOp>(user);
            if (trunc && IsSubByteIntOrFloatType(trunc.getResult().getType())) {
              return true;
            }
            return llvm::all_of(
                       user->getResultTypes(),
                       [](mlir::Type t) { return t.isIntOrFloat(); }) &&
                   has_sub_byte_trunc_user(user);
          });
        };
    auto element_type = vector_type.getElementType();
    if (gpu_cc_.IsOneAPI() && (IsSubByteIntOrFloatType(element_type) ||
                               has_sub_byte_trunc_user(op))) {
      return rewriter.notifyMatchFailure(
          op, "sub-byte types are not supported for vector loads on Intel GPU");
    }

    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    b.setInsertionPoint(loop);
    auto vector_index = GetVectorBaseIndices(op.getIndices().front(), loop,
                                             vector_type.getNumElements(), b);
    if (!vector_index) {
      return rewriter.notifyMatchFailure(
          op, "the instruction does not access contiguous elements");
    }
    auto loaded_vector = mlir::vector::TransferReadOp::create(
        b, vector_type, op.getTensor(), *vector_index, /*padding=*/std::nullopt,
        llvm::ArrayRef<bool>{true});
    rewriter.replaceOpWithNewOp<mlir::vector::ExtractOp>(
        op, loaded_vector, loop.getInductionVar());
    return mlir::success();
  }

 private:
  const se::GpuComputeCapability& gpu_cc_;
};

// Verifies that the insertions happening in the loop can all safely be batched
// in the end.
bool IsConflictFree(mlir::Operation* op, Value destination) {
  // The insertion's only use must be the yield.
  if (!op->hasOneUse() || !mlir::isa<scf::YieldOp>(*op->user_begin())) {
    return false;
  }
  // The destination must be one of the loop's block arguments, and the
  // destination must be the argument's only use.
  auto bbarg = mlir::dyn_cast<mlir::BlockArgument>(destination);
  return bbarg && bbarg.hasOneUse() &&
         bbarg.getOwner()->getParentOp() == op->getParentOp();
}

bool IsSharedMemoryTensor(Value tensor) {
  Value root = emitters::TraceDestinationBuffer(tensor);
  return root && root.getDefiningOp<AllocateSharedOp>() != nullptr;
}

class VectorizeAtomicRMW : public mlir::OpRewritePattern<AtomicRMWOp> {
 public:
  VectorizeAtomicRMW(mlir::MLIRContext* context,
                     const se::GpuComputeCapability& gpu_cc)
      : OpRewritePattern<AtomicRMWOp>(context), gpu_cc_(gpu_cc) {}

  mlir::LogicalResult matchAndRewrite(
      AtomicRMWOp op, mlir::PatternRewriter& rewriter) const override {
    if (op.getCurrentValue().getType() != op.getType().getElementType() ||
        op.getIndices().size() != 1) {
      return rewriter.notifyMatchFailure(op, "expected scalar 1D atomic_rmw");
    }
    if (IsSharedMemoryTensor(op.getInput())) {
      return rewriter.notifyMatchFailure(
          op, "vectorized atomic_rmw is only supported on global memory");
    }
    auto loop = mlir::dyn_cast_or_null<scf::ForOp>(op->getParentOp());
    if (!loop) {
      return rewriter.notifyMatchFailure(op, "no loop found");
    }

    if (!IsConflictFree(op, op.getOperand(0))) {
      return rewriter.notifyMatchFailure(op, "write may be read back by loop");
    }

    auto vectorization = GetVectorTypeForAtomicRMW(op.getType(), loop, gpu_cc_);
    if (!vectorization) {
      return rewriter.notifyMatchFailure(op, "loop is not vectorizable");
    }
    mlir::VectorType vector_type = vectorization->accumulator;
    const int atom_width = vectorization->atom_width;

    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    b.setInsertionPoint(loop);
    auto atomic_modifier_parameters = emitters::GetAtomicModifierParameters(op);
    if (!atomic_modifier_parameters.has_value() ||
        (atomic_modifier_parameters->kind != emitters::AtomicRMWKind::kFAdd &&
         atomic_modifier_parameters->kind != emitters::AtomicRMWKind::kFSub)) {
      return rewriter.notifyMatchFailure(
          op,
          "atomic modifier is not vectorizable. "
          "Currently only supporting fadd and fsub.");
    }

    auto vector_index =
        GetVectorBaseIndices(op.getIndices().front(), loop, atom_width, b);
    if (!vector_index) {
      return rewriter.notifyMatchFailure(
          op, "the instruction does not access contiguous elements");
    }

    auto init =
        arith::ConstantOp::create(b, b.getZeroAttr(vector_type)).getResult();

    auto yield_fn = [&](mlir::OpBuilder& yield_b, mlir::Location yield_loc,
                        llvm::ArrayRef<mlir::BlockArgument> bbarg) {
      auto induction_var =
          mlir::cast<scf::ForOp>(bbarg.front().getOwner()->getParentOp())
              .getInductionVar();
      Value modifier = emitters::MaterializeAtomicModifier(
          yield_b, yield_loc, atomic_modifier_parameters->modifier);
      if (atomic_modifier_parameters->kind == emitters::AtomicRMWKind::kFSub) {
        modifier = arith::NegFOp::create(yield_b, yield_loc, modifier);
      }
      auto insert_op = mlir::vector::InsertOp::create(
          yield_b, yield_loc, modifier, bbarg.front(), induction_var);
      return llvm::SmallVector<Value>{insert_op.getResult()};
    };
    int result_index = op->use_begin()->getOperandNumber();
    auto new_for = *loop.replaceWithAdditionalYields(
        rewriter, init,
        /*replaceInitOperandUsesInLoop=*/false, yield_fn);

    b.setInsertionPointAfter(new_for);
    rewriter.replaceOp(op, op->getOpOperand(0).get());

    Value filled_vector = new_for->getResults().back();
    mlir::Type elem_type = vector_type.getElementType();
    const int num_elements = vector_type.getNumElements();
    auto atom_type = mlir::VectorType::get({atom_width}, elem_type);

    // Emit N / atom_width chained atomics: a single one on CUDA, and N / 2
    // `vector<2>` packed atomics on ROCm. GetVectorBaseIndices proved that the
    // base index is a multiple of atom_width, so every chunk starts on an
    // atom_width boundary.
    Value cur_tensor = new_for.getInits()[result_index];
    for (int offset = 0; offset < num_elements; offset += atom_width) {
      Value idx = *vector_index;
      if (offset != 0) {
        idx = arith::AddIOp::create(b, idx,
                                    arith::ConstantIndexOp::create(b, offset));
      }
      Value modifier_chunk = filled_vector;
      if (atom_width != num_elements) {
        modifier_chunk = mlir::vector::ExtractStridedSliceOp::create(
            b, filled_vector, /*offsets=*/llvm::SmallVector<int64_t>{offset},
            /*sizes=*/llvm::SmallVector<int64_t>{atom_width},
            /*strides=*/llvm::SmallVector<int64_t>{1});
      }
      auto atom = AtomicRMWOp::create(b, cur_tensor, idx, atom_type);
      mlir::ImplicitLocOpBuilder body_builder(atom.getLoc(),
                                              atom.getBodyBuilder());
      auto addf_op =
          arith::AddFOp::create(body_builder, body_builder.getLoc(), atom_type,
                                atom.getCurrentValue(), modifier_chunk);
      xla::YieldOp::create(body_builder, addf_op.getResult());
      cur_tensor = atom.getResult();
    }
    new_for->getResult(result_index).replaceAllUsesWith(cur_tensor);

    return mlir::success();
  }

 private:
  const se::GpuComputeCapability& gpu_cc_;
};

class VectorizeStore : public mlir::OpRewritePattern<mlir::tensor::InsertOp> {
 public:
  VectorizeStore(mlir::MLIRContext* context,
                 const se::GpuComputeCapability& gpu_cc)
      : OpRewritePattern<mlir::tensor::InsertOp>(context), gpu_cc_(gpu_cc) {}

  mlir::LogicalResult matchAndRewrite(
      mlir::tensor::InsertOp op,
      mlir::PatternRewriter& rewriter) const override {
    auto loop = mlir::dyn_cast_or_null<scf::ForOp>(op->getParentOp());
    if (!loop) {
      return rewriter.notifyMatchFailure(op, "no loop found");
    }
    if (!IsConflictFree(op, op.getDest())) {
      return rewriter.notifyMatchFailure(op, "write may be read back by loop");
    }
    auto vector_type = GetVectorType(op.getDest().getType(), loop);
    if (!vector_type) {
      return rewriter.notifyMatchFailure(op, "loop is not vectorizable");
    }

    // Disable vectorization for the data types that result in sub-byte vector
    // loads and stores in the optimized LLVM IR on Intel GPUs. These
    // types are packed (e.g., 2 int4s per byte) and are currently not
    // supported in the LLVM SPIR-V backend as vector store operations.
    auto element_type = vector_type.getElementType();
    if (gpu_cc_.IsOneAPI() && IsSubByteIntOrFloatType(element_type)) {
      return rewriter.notifyMatchFailure(
          op,
          "sub-byte types are not supported for vector stores on Intel GPU");
    }

    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    b.setInsertionPoint(loop);
    auto vector_index = GetVectorBaseIndices(op.getIndices().front(), loop,
                                             vector_type.getNumElements(), b);
    if (!vector_index) {
      return rewriter.notifyMatchFailure(
          op, "the instruction does not access contiguous elements");
    }

    auto init =
        arith::ConstantOp::create(b, b.getZeroAttr(vector_type)).getResult();

    auto yield_fn = [&](mlir::OpBuilder& yield_b, mlir::Location yield_loc,
                        llvm::ArrayRef<mlir::BlockArgument> bbarg) {
      auto induction_var =
          mlir::cast<scf::ForOp>(bbarg.front().getOwner()->getParentOp())
              .getInductionVar();
      auto insert_op = mlir::vector::InsertOp::create(
          yield_b, yield_loc, op.getScalar(), bbarg.front(), induction_var);
      return llvm::SmallVector<Value>{insert_op.getResult()};
    };
    int result_index = op->use_begin()->getOperandNumber();
    auto new_for = *loop.replaceWithAdditionalYields(
        rewriter, init,
        /*replaceInitOperandUsesInLoop=*/false, yield_fn);

    b.setInsertionPointAfter(new_for);
    rewriter.replaceOp(op, op.getDest());

    auto filled_vector = new_for->getResults().back();
    auto written = mlir::vector::TransferWriteOp::create(
        b, filled_vector, new_for.getInits()[result_index], *vector_index,
        llvm::ArrayRef<bool>{true});
    new_for->getResult(result_index).replaceAllUsesWith(written.getResult());

    return mlir::success();
  }

 private:
  const se::GpuComputeCapability& gpu_cc_;
};

struct FoldVectorInsertExtractPairs
    : mlir::OpRewritePattern<mlir::vector::InsertOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::vector::InsertOp insert,
      mlir::PatternRewriter& rewriter) const override {
    // Check that the vector is 1D and the index is dynamic.
    auto vector_type = insert.getDest().getType();
    if (vector_type.getRank() != 1 || !insert.hasDynamicPosition()) {
      return rewriter.notifyMatchFailure(insert, "the vector should be 1D");
    }
    Value index = insert.getDynamicPosition().front();

    // Check that the value that we insert is produced by a vector.extract.
    auto extract = mlir::dyn_cast_or_null<mlir::vector::ExtractOp>(
        insert.getValueToStore().getDefiningOp());
    if (!extract || !extract.hasDynamicPosition() || !extract->hasOneUse()) {
      return rewriter.notifyMatchFailure(insert,
                                         "no single-use vector.extract found");
    }
    if (extract.getSourceVectorType() != vector_type) {
      return rewriter.notifyMatchFailure(
          insert, "source and destination vector types don't match");
    }

    // Check that the insert is in the loop and is used only by the yield.
    auto loop = mlir::dyn_cast_or_null<scf::ForOp>(insert->getParentOp());
    if (!loop) {
      return rewriter.notifyMatchFailure(insert, "no scf.for loop found");
    }
    if (!IsConflictFree(insert, insert.getDest())) {
      return rewriter.notifyMatchFailure(insert,
                                         "write may be read back by loop");
    }

    // Avoid folding the vector.transfer_read from the vector-sized tensors.
    // Otherwise, the following function:
    //
    // func.func @example(%arg0: tensor<2xi4>, %arg1: tensor<2xi4>)
    //     -> tensor<2xi4> {
    //   %0 = scf.for %arg2 = %c0 to %c2 step %c1
    //       iter_args(%arg3 = %arg1) -> (tensor<2xi4>) {
    //     %extracted = tensor.extract %arg0[%arg2] : tensor<2xi4>
    //     %inserted = tensor.insert %extracted into %arg3[%arg2] : tensor<2xi4>
    //     scf.yield %inserted : tensor<2xi4>
    //   }
    //   return %0 : tensor<2xi4>
    // }
    //
    // will be folded into:
    //
    // func.func @example(%arg0: tensor<2xi4>,
    //     %arg1: tensor<2xi4>) -> tensor<2xi4> {
    //   return %arg0 : tensor<2xi4>
    // }
    // and the data won't be copied.
    auto bbarg = mlir::cast<mlir::BlockArgument>(insert.getDest());
    int64_t result_index = bbarg.getArgNumber() - 1;
    if (auto transfer_read =
            extract.getSource().getDefiningOp<mlir::vector::TransferReadOp>()) {
      if (transfer_read.getBase().getType().getNumElements() ==
          vector_type.getNumElements()) {
        return rewriter.notifyMatchFailure(
            insert,
            "do not fold the vector.transfer_read from the vector-sized "
            "tensors.");
      }
    }

    // Check that the extract and insert use the same IV.
    if (extract.getDynamicPosition().front() != index ||
        index != loop.getInductionVar()) {
      return rewriter.notifyMatchFailure(
          insert,
          "both insert and extract should use the IV of the parent loop");
    }
    // Check the loop spans the whole vector.
    if (mlir::getConstantIntValue(loop.getUpperBound()) !=
            vector_type.getDimSize(0) ||
        mlir::getConstantIntValue(loop.getStep()) != 1 ||
        mlir::getConstantIntValue(loop.getLowerBound()) != 0) {
      return rewriter.notifyMatchFailure(
          insert, "loop bounds don't match the vector type");
    }

    // Replace the loop result with the corresponding init.
    auto yield_op = loop.getBody()->getTerminator();
    rewriter.modifyOpInPlace(yield_op, [&]() {
      yield_op->setOperand(result_index, insert.getDest());
    });
    rewriter.replaceAllUsesWith(loop->getResult(result_index),
                                extract.getSource());
    return mlir::success();
  }
};

class VectorizeLoadsAndStoresPass
    : public impl::VectorizeLoadsAndStoresPassBase<
          VectorizeLoadsAndStoresPass> {
 public:
  using VectorizeLoadsAndStoresPassBase::VectorizeLoadsAndStoresPassBase;

  explicit VectorizeLoadsAndStoresPass(const se::GpuComputeCapability& gpu_cc)
      : gpu_cc_(gpu_cc) {}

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
    mlir::MLIRContext* mlir_context = &getContext();
    mlir::RewritePatternSet patterns(mlir_context);
    patterns.add<VectorizeLoad, VectorizeStore>(mlir_context, gpu_cc_);
    patterns.add<FoldVectorInsertExtractPairs>(mlir_context);
    patterns.add<VectorizeAtomicRMW>(mlir_context, gpu_cc_);
    AtomicRMWOp::getCanonicalizationPatterns(patterns, mlir_context);
    if (mlir::failed(
            mlir::applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }

 private:
  se::GpuComputeCapability gpu_cc_;
};

}  // namespace

std::unique_ptr<mlir::Pass> createVectorizeLoadsAndStoresPass(
    const se::GpuComputeCapability& gpu_cc) {
  return std::make_unique<VectorizeLoadsAndStoresPass>(gpu_cc);
}

}  // namespace gpu
}  // namespace xla
