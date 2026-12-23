/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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

// This file defines the operations used in the tf_framework dialect.

#include "tensorflow/compiler/mlir/tools/kernel_gen/ir/tf_framework_ops.h"

#include <optional>

#include "absl/status/status.h"
#include "llvm/Support/ErrorHandling.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/Dialect/MemRef/IR/MemRef.h"  // from @llvm-project
#include "mlir/IR/Builders.h"  // from @llvm-project
#include "mlir/IR/DialectImplementation.h"  // from @llvm-project
#include "mlir/IR/MLIRContext.h"  // from @llvm-project
#include "mlir/IR/OpDefinition.h"  // from @llvm-project
#include "mlir/IR/Operation.h"  // from @llvm-project
#include "mlir/IR/PatternMatch.h"  // from @llvm-project
#include "mlir/IR/Value.h"  // from @llvm-project
#include "mlir/Interfaces/SideEffectInterfaces.h"  // from @llvm-project
#include "mlir/Interfaces/ViewLikeInterface.h"  // from @llvm-project
#include "mlir/Support/LLVM.h"  // from @llvm-project
#include "tensorflow/compiler/mlir/tools/kernel_gen/ir/tf_status.cc.inc"

// Generated dialect definitions.
#include "tensorflow/compiler/mlir/tools/kernel_gen/ir/tf_framework_dialect.cc.inc"
#include "xla/tsl/protobuf/error_codes.pb.h"

namespace mlir {
namespace kernel_gen {
namespace tf_framework {

void TFFrameworkDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "tensorflow/compiler/mlir/tools/kernel_gen/ir/tf_framework_ops.cc.inc"
      >();
  addTypes<JITCallableType, OpKernelContextType>();
}

/// Parse a type registered to this dialect.
Type TFFrameworkDialect::parseType(DialectAsmParser &parser) const {
  StringRef keyword;
  if (parser.parseKeyword(&keyword)) return Type();

  if (keyword == "op_kernel_context") {
    return OpKernelContextType::get(getContext());
  }
  if (keyword == "jit_callable") {
    return JITCallableType::get(getContext());
  }

  parser.emitError(parser.getNameLoc(), "unknown TF Framework type: ")
      << keyword;
  return Type();
}

/// Print a type registered to this dialect.
void TFFrameworkDialect::printType(Type type, DialectAsmPrinter &os) const {
  if (mlir::isa<OpKernelContextType>(type)) {
    os << "op_kernel_context";
    return;
  }
  if (mlir::isa<JITCallableType>(type)) {
    os << "jit_callable";
    return;
  }
  llvm_unreachable("unexpected TF Framework type kind");
}

//===----------------------------------------------------------------------===//
// TFAllocOp
//===----------------------------------------------------------------------===//
LogicalResult TFAllocOp::verify() {
  TFAllocOp op = *this;
  // Check that the total number of operands matches the number of dynamic
  // dimensions specified in the memref type.
  unsigned result_dyn_dims = op.getType().getNumDynamicDims();
  unsigned dyn_sizes_count = op.getDynSizes().size();
  if (dyn_sizes_count != result_dyn_dims)
    return op.emitOpError()
           << "`dyn_sizes` count " << dyn_sizes_count
           << " does not match dynamic dimensions count in the result type"
           << op.getType();
  return success();
}

std::optional<Operation *> TFAllocOp::buildDealloc(OpBuilder &builder,
                                                   Value alloc) {
  auto funcop = alloc.getParentRegion()->getParentOfType<func::FuncOp>();
  return TFDeallocOp::create(builder, alloc.getLoc(), funcop.getArgument(0),
                             alloc)
      .getOperation();
}

std::optional<Value> TFAllocOp::buildClone(OpBuilder &builder, Value alloc) {
  return TFCloneOp::create(builder, alloc.getLoc(), alloc).getResult();
}

//===----------------------------------------------------------------------===//
// TFCloneOp
//===----------------------------------------------------------------------===//

std::optional<Operation*> TFCloneOp::buildDealloc(OpBuilder& builder,
                                                  Value alloc) {
  auto funcop = alloc.getParentRegion()->getParentOfType<func::FuncOp>();
  if (!funcop || funcop.getNumArguments() == 0 ||
      !isa<OpKernelContextType>(funcop.getArgument(0).getType())) {
    return std::nullopt;
  }
  return TFDeallocOp::create(builder, alloc.getLoc(), funcop.getArgument(0),
                             alloc)
      .getOperation();
}

std::optional<Value> TFCloneOp::buildClone(OpBuilder& builder, Value alloc) {
  return TFCloneOp::create(builder, alloc.getLoc(), alloc).getResult();
}

OpFoldResult TFCloneOp::fold(FoldAdaptor adaptor) {
  return succeeded(memref::foldMemRefCast(*this)) ? getResult() : Value();
}

namespace {

/// Merge the clone and its source (by converting the clone to a cast) when
/// possible.
struct SimplifyClones : public OpRewritePattern<TFCloneOp> {
  using OpRewritePattern<TFCloneOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(TFCloneOp cloneOp,
                                PatternRewriter& rewriter) const override {
    if (cloneOp.use_empty()) {
      rewriter.eraseOp(cloneOp);
      return success();
    }

    Value source = cloneOp.getInput();
    Type resultType = cloneOp.getOutput().getType();
    if (source.getType() != resultType &&
        !memref::CastOp::areCastCompatible({source.getType()}, {resultType})) {
      return failure();
    }

    // Aims to find the dealloc op for the canonical source
    // which otherwise could prevent removal of unnecessary allocs.
    Value canonicalSource = source;
    while (auto iface = dyn_cast_or_null<ViewLikeOpInterface>(
               canonicalSource.getDefiningOp())) {
      if (canonicalSource != iface.getViewDest()) {
        break;
      }
      canonicalSource = iface.getViewSource();
    }

    std::optional<Operation*> maybeCloneDeallocOp =
        memref::findDealloc(cloneOp.getOutput());
    // Skip if either of them has > 1 deallocate operations.
    if (!maybeCloneDeallocOp.has_value()) {
      return failure();
    }
    std::optional<Operation*> maybeSourceDeallocOp =
        memref::findDealloc(canonicalSource);
    if (!maybeSourceDeallocOp.has_value()) {
      return failure();
    }
    Operation* cloneDeallocOp = *maybeCloneDeallocOp;
    Operation* sourceDeallocOp = *maybeSourceDeallocOp;

    // If both are deallocated in the same block, their in-block lifetimes
    // might not fully overlap, so we cannot decide which one to drop.
    if (cloneDeallocOp && sourceDeallocOp &&
        cloneDeallocOp->getBlock() == sourceDeallocOp->getBlock()) {
      return failure();
    }

    Block* currentBlock = cloneOp->getBlock();
    Operation* redundantDealloc = nullptr;
    if (cloneDeallocOp && cloneDeallocOp->getBlock() == currentBlock) {
      redundantDealloc = cloneDeallocOp;
    } else if (sourceDeallocOp && sourceDeallocOp->getBlock() == currentBlock) {
      redundantDealloc = sourceDeallocOp;
    }

    if (!redundantDealloc) {
      return failure();
    }

    // Safety check that there are no other deallocations in between
    // cloneOp and redundantDealloc, as otherwise we might deallocate an alias
    // of source before the uses of the clone.
    for (Operation* pos = cloneOp->getNextNode(); pos != redundantDealloc;
         pos = pos->getNextNode()) {
      if (!pos) {
        return failure();
      }
      auto effectInterface = dyn_cast<MemoryEffectOpInterface>(pos);
      if (!effectInterface) {
        continue;
      }
      if (effectInterface.hasEffect<MemoryEffects::Free>()) {
        return failure();
      }
    }

    if (source.getType() != resultType) {
      source = memref::CastOp::create(rewriter, cloneOp.getLoc(), resultType,
                                      source);
    }
    rewriter.replaceOp(cloneOp, source);
    rewriter.eraseOp(redundantDealloc);
    return success();
  }
};

}  // namespace

void TFCloneOp::getCanonicalizationPatterns(RewritePatternSet& results,
                                            MLIRContext* context) {
  results.add<SimplifyClones>(context);
}

//===----------------------------------------------------------------------===//
// JITExecuteOp
//===----------------------------------------------------------------------===//

std::optional<Operation *> JITExecuteOp::buildDealloc(OpBuilder &builder,
                                                      Value alloc) {
  auto funcop = alloc.getParentRegion()->getParentOfType<func::FuncOp>();
  return TFDeallocOp::create(builder, alloc.getLoc(), funcop.getArgument(0),
                             alloc)
      .getOperation();
}

std::optional<Value> JITExecuteOp::buildClone(OpBuilder &builder, Value alloc) {
  return TFCloneOp::create(builder, alloc.getLoc(), alloc).getResult();
}

absl::StatusCode ConvertAttrToEnumValue(ErrorCode error_code) {
  using ::tensorflow::error::Code;
  switch (error_code) {
    case ErrorCode::OK:
      return absl::StatusCode::kOk;
    case ErrorCode::CANCELLED:
      return absl::StatusCode::kCancelled;
    case ErrorCode::UNKNOWN:
      return absl::StatusCode::kUnknown;
    case ErrorCode::INVALID_ARGUMENT:
      return absl::StatusCode::kInvalidArgument;
    case ErrorCode::DEADLINE_EXCEEDED:
      return absl::StatusCode::kDeadlineExceeded;
    case ErrorCode::NOT_FOUND:
      return absl::StatusCode::kNotFound;
    case ErrorCode::ALREADY_EXISTS:
      return absl::StatusCode::kAlreadyExists;
    case ErrorCode::PERMISSION_DENIED:
      return absl::StatusCode::kPermissionDenied;
    case ErrorCode::UNAUTHENTICATED:
      return absl::StatusCode::kUnauthenticated;
    case ErrorCode::RESOURCE_EXHAUSTED:
      return absl::StatusCode::kResourceExhausted;
    case ErrorCode::FAILED_PRECONDITION:
      return absl::StatusCode::kFailedPrecondition;
    case ErrorCode::ABORTED:
      return absl::StatusCode::kAborted;
    case ErrorCode::OUT_OF_RANGE:
      return absl::StatusCode::kOutOfRange;
    case ErrorCode::UNIMPLEMENTED:
      return absl::StatusCode::kUnimplemented;
    case ErrorCode::INTERNAL:
      return absl::StatusCode::kInternal;
    case ErrorCode::UNAVAILABLE:
      return absl::StatusCode::kUnavailable;
    case ErrorCode::DATA_LOSS:
      return absl::StatusCode::kDataLoss;
  }
}

}  // namespace tf_framework
}  // namespace kernel_gen
}  // namespace mlir

#define GET_OP_CLASSES
#include "tensorflow/compiler/mlir/tools/kernel_gen/ir/tf_framework_ops.cc.inc"
