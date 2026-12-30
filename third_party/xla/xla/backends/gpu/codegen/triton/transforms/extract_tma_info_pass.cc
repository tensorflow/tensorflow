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

#include <cstdint>
#include <optional>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"
#include "xla/backends/gpu/codegen/triton/ir/triton_xla_ops.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.h"

namespace mlir::triton::xla {

#define GEN_PASS_DEF_EXTRACTTMAINFOPASS
#include "xla/backends/gpu/codegen/triton/transforms/passes.h.inc"

namespace {

// Returns the per-CTA tile shape for `tma_descriptor_attr` by dividing any
// dimension split across CTAs in `tensor_desc_type`'s shared layout.
//
// When `num_ctas > 1`, Triton's CGA layout assignment can split a tensor
// descriptor's shared-memory layout across the CTAs of a cluster, so that each
// CTA's TMA load only fills its own slice. Triton sizes device-side boxes the
// same way (`getShapePerCTA` in `createTMADesc`, TMAUtilities.cpp).
// `tt.tma_descriptor` still carries the cluster-wide tile shape, so dividing
// each split dimension by its CTA split factor (`getCTASplitNum`) keeps host
// TMA `box_dims` from overflowing each CTA's shared-memory slice and mbarrier
// transaction byte count. Unsplit dimensions (including all dimensions when
// `num_ctas == 1`) are left untouched. Emits an error and returns
// `std::nullopt` if descriptor ranks mismatch or a split dimension is not
// divisible by its CTA split factor.
std::optional<llvm::SmallVector<int64_t>> ComputePerCtaTileShape(
    Location loc, TensorDescType tensor_desc_type,
    TmaDescriptorAttr tma_descriptor_attr) {
  llvm::SmallVector<int64_t> tile_shape(tma_descriptor_attr.getTileShape());
  mlir::Attribute shared_layout = tensor_desc_type.getSharedLayout();
  if (!shared_layout) {
    return tile_shape;
  }
  // `desc_shape` and `split_num` are ordered major-to-minor, while `layout`
  // lists the dimensions of `tile_shape` minor-to-major.
  llvm::ArrayRef<int64_t> desc_shape = tensor_desc_type.getShape();
  llvm::ArrayRef<int64_t> layout = tma_descriptor_attr.getLayout();
  const int64_t rank = desc_shape.size();
  if (static_cast<int64_t>(layout.size()) != rank ||
      static_cast<int64_t>(tile_shape.size()) != rank) {
    emitError(loc,
              "Unable to split the TMA tile shape across CTAs: "
              "TMA descriptor layout/tile_shape rank does not match tensor "
              "descriptor rank");
    return std::nullopt;
  }
  llvm::SmallVector<unsigned> split_num =
      mlir::triton::gpu::getCTASplitNum(shared_layout, desc_shape);
  if (static_cast<int64_t>(split_num.size()) != rank) {
    emitError(loc,
              "Unable to split the TMA tile shape across CTAs: "
              "CTA split rank does not match tensor descriptor rank");
    return std::nullopt;
  }
  for (int64_t desc_dim = 0; desc_dim < rank; ++desc_dim) {
    const int64_t split = split_num[desc_dim];
    if (split == 1) {
      continue;
    }
    const int64_t tile_dim = layout[rank - 1 - desc_dim];
    if (split <= 0 || tile_dim < 0 || tile_dim >= rank ||
        tile_shape[tile_dim] <= 0 || tile_shape[tile_dim] % split != 0) {
      emitError(loc,
                "Unable to split the TMA tile shape across CTAs: "
                "cluster tile dimension is not divisible by the CTA "
                "split factor");
      return std::nullopt;
    }
    tile_shape[tile_dim] /= split;
  }
  return tile_shape;
}

struct ExtractTmaInfoPass
    : public impl::ExtractTmaInfoPassBase<ExtractTmaInfoPass> {
  std::optional<SwizzleMode> GetSwizzleMode(Location loc, TensorDescType type) {
    auto swizzle_mode = nvidia_gpu::getTMASwizzleMode(loc, type);
    if (failed(swizzle_mode)) {
      return std::nullopt;
    }
    SwizzleMode swizzle_mode_enum;
    switch (swizzle_mode.value()) {
      case 0:
        swizzle_mode_enum = SwizzleMode::kNone;
        break;
      case 1:
        swizzle_mode_enum = SwizzleMode::k32b;
        break;
      case 2:
        swizzle_mode_enum = SwizzleMode::k64b;
        break;
      case 3:
        swizzle_mode_enum = SwizzleMode::k128b;
        break;
      default:
        return std::nullopt;
    }
    return swizzle_mode_enum;
  }

  void runOnOperation() override {
    mlir::ModuleOp mod = getOperation();
    mod.walk([&](mlir::triton::FuncOp func_op) -> void {
      for (auto arg : func_op.getArguments()) {
        if (!isa<TensorDescType>(arg.getType())) {
          continue;
        }

        auto tma_descriptor_attr = func_op.getArgAttrOfType<TmaDescriptorAttr>(
            arg.getArgNumber(), "tt.tma_descriptor");
        if (!tma_descriptor_attr) {
          emitError(arg.getLoc(),
                    "Argument of type tt.tensordesc must have attribute "
                    "tt.tma_descriptor");
          signalPassFailure();
          return;
        }

        auto tensor_desc_type = mlir::cast<TensorDescType>(arg.getType());
        auto swizzle_mode = GetSwizzleMode(arg.getLoc(), tensor_desc_type);
        if (!swizzle_mode.has_value()) {
          emitError(arg.getLoc(),
                    "Unable to determine swizzle mode from TensorDescType");
          signalPassFailure();
          return;
        }

        std::optional<llvm::SmallVector<int64_t>> tile_shape =
            ComputePerCtaTileShape(arg.getLoc(), tensor_desc_type,
                                   tma_descriptor_attr);
        if (!tile_shape.has_value()) {
          signalPassFailure();
          return;
        }

        IRRewriter rewriter(&getContext());
        func_op.setArgAttr(
            arg.getArgNumber(), "tt.tma_descriptor",
            rewriter.getAttr<TmaDescriptorAttr>(
                tma_descriptor_attr.getGlobalShape(), *tile_shape,
                tma_descriptor_attr.getTileStrides(),
                tma_descriptor_attr.getLayout(),
                tma_descriptor_attr.getElementByteSize(),
                SwizzleModeAttr::get(&getContext(), swizzle_mode.value()),
                tma_descriptor_attr.getFloatOobFill()));
      }
    });
  }
};

}  // namespace

}  // namespace mlir::triton::xla
