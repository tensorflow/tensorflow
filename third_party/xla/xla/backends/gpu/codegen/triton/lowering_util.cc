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

#include "xla/backends/gpu/codegen/triton/lowering_util.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/IR/ArithAttributes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "xla/backends/gpu/codegen/triton/ir/triton_xla_ops.h"
#include "xla/backends/gpu/codegen/triton/tma_utils.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/permutation_util.h"
#include "xla/stream_executor/gpu/tma_metadata.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/util.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace xla::gpu::triton {
namespace {
namespace ttir = ::mlir::triton;
namespace arith = ::mlir::arith;
}  // namespace

absl::StatusOr<stream_executor::ThreadDim> ExtractThreadDims(
    mlir::ModuleOp triton_module, mlir::LLVM::LLVMFuncOp func_op) {
  // Extract the launch information from the Triton module.
  auto threads_per_warp_attr =
      triton_module->getAttrOfType<mlir::IntegerAttr>("ttg.threads-per-warp");
  if (!threads_per_warp_attr) {
    return absl::InternalError("ttg.threads-per-warp attribute not found.");
  }
  auto num_warps_attr =
      triton_module->getAttrOfType<mlir::IntegerAttr>("ttg.num-warps");
  if (!num_warps_attr) {
    return absl::InternalError("ttg.num-warps attribute not found.");
  }
  // AMD/ROCm and Intel XPU Triton backends do not support warp specialization.
  // Consequently, `ttg.total-num-warps` and  `nvvm.reqntid` are not added
  // to triton module/function.
  // ThreadDim is therefore calculated from the Module attributes and not
  // retrieved from `nvvm.reqntid`.
  auto target = triton_module->getAttrOfType<mlir::StringAttr>("ttg.target");
  if (!target) {
    return absl::InternalError("ttg.target attribute not found.");
  }
  if (target.getValue().find("gfx") != std::string::npos ||
      target.getValue().find("xpu") != std::string::npos) {
    stream_executor::ThreadDim thread_dims(
        num_warps_attr.getInt() * threads_per_warp_attr.getInt(), 1, 1);
    return thread_dims;
  }
  auto total_num_warps_attr =
      triton_module->getAttrOfType<mlir::IntegerAttr>("ttg.total-num-warps");
  if (!total_num_warps_attr) {
    return absl::InternalError("ttg.total-num-warps attribute not found.");
  }
  auto reqntid_attr =
      func_op->getAttrOfType<mlir::DenseI32ArrayAttr>("nvvm.reqntid");
  if (!reqntid_attr) {
    return absl::InternalError("nvvm.reqntid attribute not found.");
  }
  auto reqntids = reqntid_attr.asArrayRef();
  if (reqntids.empty()) {
    return absl::InternalError("nvvm.reqntid attribute is empty.");
  }
  if (reqntids.size() > 3) {
    return absl::InternalError(
        "nvvm.reqntid attribute has more than 3 dimensions.");
  }

  // Validate the launch information.
  if (num_warps_attr.getInt() != total_num_warps_attr.getInt()) {
    VLOG(6)
        << "num_warps and total_num_warps are different! This can happen if "
           "Triton compilation decides to use a different number of warps than "
           "configured. e.g. auto warp specialization can do that.";
  }
  int64_t expected_total_threads = xla::Product<int32_t>(reqntids);
  int64_t actual_total_threads =
      total_num_warps_attr.getInt() * threads_per_warp_attr.getInt();
  if (actual_total_threads != expected_total_threads) {
    return absl::InternalError(absl::StrCat(
        "Expected total threads as per reqntid attribute to be ",
        expected_total_threads, " but got ", actual_total_threads,
        " as per ttg.total-num-warps and tt.threads-per-warp attributes."));
  }

  stream_executor::ThreadDim thread_dims(reqntids[0],
                                         reqntids.size() > 1 ? reqntids[1] : 1,
                                         reqntids.size() > 2 ? reqntids[2] : 1);
  return thread_dims;
}

absl::StatusOr<stream_executor::gpu::TmaMetadata> ExtractTmaMetadata(
    mlir::LLVM::LLVMFuncOp func_op) {
  stream_executor::gpu::TmaMetadata tma_metadata;
  for (auto [idx, arg] : llvm::enumerate(func_op.getArguments())) {
    if (auto attr =
            func_op.getArgAttrOfType<mlir::triton::xla::TmaDescriptorAttr>(
                idx, "tt.tma_descriptor")) {
      if (!attr.getSwizzleMode()) {
        return absl::InvalidArgumentError(
            absl::StrCat("tt.tma_descriptor for argument ", idx,
                         " is missing swizzle_mode."));
      }
      ABSL_ASSIGN_OR_RETURN(
          auto tma_desc,
          CreateTmaDescriptor(
              attr.getGlobalShape(), attr.getTileShape(), attr.getTileStrides(),
              attr.getLayout(), attr.getElementByteSize(),
              attr.getSwizzleMode().getValue(), attr.getFloatOobFill()));
      tma_metadata.arg_index_to_tma_info.insert({idx, tma_desc});
    }
  }
  return tma_metadata;
}

std::vector<llvm::Metadata*> ExtractNvvmAnnotations(
    llvm::Module* ll_triton_module) {
  std::vector<llvm::Metadata*> captured_nvvm_annotations;
  llvm::NamedMDNode* nvvm_annotations =
      ll_triton_module->getNamedMetadata("nvvm.annotations");
  if (nvvm_annotations) {
    for (llvm::MDNode* operand : nvvm_annotations->operands()) {
      captured_nvvm_annotations.push_back(operand);
    }
    ll_triton_module->eraseNamedMetadata(nvvm_annotations);
  }
  return captured_nvvm_annotations;
}

llvm::SmallVector<int64_t> ComputeStrides(llvm::ArrayRef<int64_t> shape,
                                          llvm::ArrayRef<int64_t> layout) {
  CHECK_EQ(shape.size(), layout.size());
  llvm::SmallVector<int64_t> result(shape.size());
  int64_t stride = 1;
  for (int64_t dim : layout) {
    result[dim] = stride;
    stride *= shape[dim];
  }
  return result;
}

bool IsMajorToMinorLayout(llvm::ArrayRef<int64_t> layout) {
  for (auto [i, value] : llvm::enumerate(layout)) {
    if (value != layout.size() - 1 - i) {
      return false;
    }
  }
  return true;
}

llvm::SmallVector<mlir::Value> GetMajorToMinorOrder(
    mlir::ValueRange values, llvm::ArrayRef<int64_t> layout) {
  return GetMajorToMinorOrder(
      llvm::ArrayRef<mlir::Value>(llvm::to_vector(values)), layout);
}

llvm::SmallVector<int32_t> GetInverseLayoutPermutation(
    llvm::ArrayRef<int64_t> layout) {
  auto reversed_layout = llvm::to_vector(layout);
  std::reverse(reversed_layout.begin(), reversed_layout.end());
  auto permutation =
      llvm::to_vector_of<int32_t>(::xla::InversePermutation(reversed_layout));
  return llvm::SmallVector<int32_t>(permutation.begin(), permutation.end());
}

llvm::SmallVector<unsigned> GetRetainedDims(
    llvm::ArrayRef<unsigned> reduced_dims, size_t rank) {
  llvm::SmallVector<unsigned> result;
  result.reserve(rank);
  for (auto [i, dim] : llvm::enumerate(reduced_dims)) {
    for (unsigned j = result.size() + i; j < dim; ++j) {
      result.push_back(j);
    }
  }
  while (result.size() < rank) {
    result.push_back(result.size() + reduced_dims.size());
  }
  return result;
}

llvm::SmallVector<mlir::Value> IndexCast(mlir::ImplicitLocOpBuilder& builder,
                                         mlir::Type type,
                                         mlir::ValueRange values) {
  llvm::SmallVector<mlir::Value> result;
  result.reserve(values.size());
  for (auto value : values) {
    result.push_back(arith::IndexCastOp::create(builder, type, value));
  }
  return result;
}

mlir::Value ExpandAndBroadcastValue(mlir::ImplicitLocOpBuilder& builder,
                                    mlir::Value value, int dim,
                                    mlir::RankedTensorType tile_type) {
  for (int i = 0; i < tile_type.getRank(); ++i) {
    if (i != dim) {
      value = ttir::ExpandDimsOp::create(builder, value, i);
    }
  }
  return ttir::BroadcastOp::create(builder, tile_type, value);
}

bool IsGuaranteedDivisible(mlir::Value value, int64_t divisor) {
  if (auto const_op = value.getDefiningOp<arith::ConstantIndexOp>()) {
    return const_op.value() % divisor == 0;
  }
  if (auto apply_indexing = value.getDefiningOp<::xla::ApplyIndexingOp>()) {
    SymbolicMap symbolic_map = apply_indexing.getIndexingMap().GetSymbolicMap();
    if (symbolic_map.GetNumResults() != 1) {
      return false;
    }
    return symbolic_map.GetResult(0).IsMultipleOf(divisor);
  }
  return false;
}

bool IsGuaranteedInBounds(mlir::Value offset, int64_t tile_size,
                          int64_t tile_stride, int64_t original_shape) {
  std::optional<Interval> range = ::xla::GetRange(offset);
  if (tile_size <= 0 || !range.has_value() || !range->IsFeasible()) {
    return false;
  }
  // Relative positions of the first and last accessed element of the tile,
  // i.e. `offset + i * tile_stride` for `i` in `[0, tile_size)`.
  const int64_t last = (tile_size - 1) * tile_stride;
  const int64_t min_delta = std::min<int64_t>(0, last);
  const int64_t max_delta = std::max<int64_t>(0, last);
  // Written as `lower >= -min_delta` and `upper < original_shape - max_delta`
  // rather than `lower + min_delta >= 0` and `upper + max_delta <
  // original_shape` so that unbounded ranges (e.g. `[0, INT64_MAX]`) cannot
  // overflow.
  return range->lower >= -min_delta &&
         range->upper < original_shape - max_delta;
}

std::pair<mlir::Value, mlir::Value> CreateTensorOfPointersAndMask(
    mlir::ImplicitLocOpBuilder& builder, mlir::Value base_ptr,
    llvm::ArrayRef<int64_t> original_shape, llvm::ArrayRef<int64_t> layout,
    mlir::ValueRange offsets, llvm::ArrayRef<int64_t> sizes,
    llvm::ArrayRef<int64_t> strides, llvm::ArrayRef<unsigned> reduced_dims,
    llvm::ArrayRef<int64_t> tile_shape, mlir::ValueRange upper_bounds) {
  CHECK_EQ(original_shape.size(), layout.size());
  CHECK_EQ(original_shape.size(), offsets.size());
  CHECK_EQ(original_shape.size(), sizes.size());
  CHECK_EQ(original_shape.size(), strides.size());
  CHECK_EQ(original_shape.size(), reduced_dims.size() + tile_shape.size());
  CHECK(upper_bounds.empty() || upper_bounds.size() == original_shape.size());

  llvm::SmallVector<int64_t> shape_strides =
      ComputeStrides(original_shape, layout);
  llvm::SmallVector<unsigned> retained_dims =
      GetRetainedDims(reduced_dims, tile_shape.size());

  mlir::Type i64_type = builder.getI64Type();
  auto i64_tile_type = mlir::RankedTensorType::get(tile_shape, i64_type);

  // Combines the values using op, if rhs is present. Otherwise returns lhs.
  auto add_if = [&](auto op, mlir::Value lhs, mlir::Value rhs) -> mlir::Value {
    if (rhs) {
      return decltype(op)::create(builder, lhs.getType(), lhs, rhs);
    }
    return lhs;
  };

  llvm::SmallVector<mlir::Value> cast_offsets =
      IndexCast(builder, i64_type, offsets);
  llvm::SmallVector<mlir::Value> cast_upper_bounds =
      IndexCast(builder, i64_type, upper_bounds);
  const bool has_upper_bounds = !upper_bounds.empty();
  auto get_upper_bound = [&](unsigned dim) -> mlir::Value {
    mlir::Value static_upper_bound =
        arith::ConstantIntOp::create(builder, i64_type, original_shape[dim]);
    if (!has_upper_bounds) {
      return static_upper_bound;
    }
    mlir::Value clamped = arith::MinSIOp::create(builder, static_upper_bound,
                                                 cast_upper_bounds[dim]);
    return arith::MaxSIOp::create(
        builder, arith::ConstantIntOp::create(builder, i64_type, 0), clamped);
  };

  mlir::Value range_tile, mask_tile;
  for (auto [i, dim] : llvm::enumerate(retained_dims)) {
    auto i64_row_type = mlir::RankedTensorType::get({sizes[dim]}, i64_type);

    // Create iota range row tensor.
    mlir::Value range = ttir::MakeRangeOp::create(
        builder, i64_row_type.clone(builder.getI32Type()), 0, sizes[dim]);
    range = arith::ExtSIOp::create(builder, i64_row_type, range);

    // Multiply range by tile stride.
    mlir::Value stride = arith::ConstantOp::create(
        builder, mlir::DenseIntElementsAttr::get(i64_row_type, strides[dim]));
    range = arith::MulIOp::create(builder, range, stride);

    // Expand and broadcast range to tile shape.
    range = ExpandAndBroadcastValue(builder, range, i, i64_tile_type);

    // Create a mask for values that are inside bounds, unless every accessed
    // element `offset + i * stride` is provably within `[0, original_shape)`,
    // in which case the mask would be all-true. When dynamic `upper_bounds` are
    // provided, always emit the mask against `upper_bounds[dim]` clamped to
    // `[0, original_shape[dim]]`.
    if (has_upper_bounds ||
        !IsGuaranteedInBounds(offsets[dim], sizes[dim], strides[dim],
                              original_shape[dim])) {
      mlir::Value upper_bound = arith::SubIOp::create(
          builder, get_upper_bound(dim), cast_offsets[dim]);
      upper_bound = ttir::SplatOp::create(builder, i64_tile_type, upper_bound);
      mlir::Value mask_right = arith::CmpIOp::create(
          builder, arith::CmpIPredicate::slt, range, upper_bound);

      mlir::Value lower_bound =
          arith::ConstantIntOp::create(builder, i64_type, 0);
      lower_bound =
          arith::SubIOp::create(builder, lower_bound, cast_offsets[dim]);
      lower_bound = ttir::SplatOp::create(builder, i64_tile_type, lower_bound);
      mlir::Value mask_left = arith::CmpIOp::create(
          builder, arith::CmpIPredicate::sge, range, lower_bound);
      mlir::Value mask = arith::AndIOp::create(builder, mask_left, mask_right);

      // Combine mask with previous iteration.
      mask_tile = add_if(arith::AndIOp(), mask, mask_tile);
    }

    // Multiply range by shape strides.
    mlir::Value shape_stride = arith::ConstantOp::create(
        builder,
        mlir::DenseIntElementsAttr::get(i64_tile_type, shape_strides[dim]));
    range = arith::MulIOp::create(builder, range, shape_stride);

    // Combine range with previous iteration.
    range_tile = add_if(arith::AddIOp(), range, range_tile);
  }

  mlir::Value reduced_mask;
  for (unsigned dim : reduced_dims) {
    if (has_upper_bounds ||
        !IsGuaranteedInBounds(offsets[dim], sizes[dim], strides[dim],
                              original_shape[dim])) {
      mlir::Value mask_right =
          arith::CmpIOp::create(builder, arith::CmpIPredicate::slt,
                                cast_offsets[dim], get_upper_bound(dim));

      mlir::Value lower_bound =
          arith::ConstantIntOp::create(builder, i64_type, 0);
      mlir::Value mask_left = arith::CmpIOp::create(
          builder, arith::CmpIPredicate::sge, cast_offsets[dim], lower_bound);
      mlir::Value mask = arith::AndIOp::create(builder, mask_left, mask_right);
      reduced_mask = add_if(arith::AndIOp(), mask, reduced_mask);
    }
  }
  if (reduced_mask) {
    reduced_mask = ttir::SplatOp::create(
        builder, i64_tile_type.clone(builder.getI1Type()), reduced_mask);
    mask_tile = add_if(arith::AndIOp(), reduced_mask, mask_tile);
  }

  // Sum up block-uniform offsets multiplied by strides.
  mlir::Value block_offset;
  for (auto [cast_offset, shape_stride] :
       llvm::zip_equal(cast_offsets, shape_strides)) {
    mlir::Value offset = arith::MulIOp::create(
        builder, cast_offset,
        arith::ConstantIntOp::create(builder, i64_type, shape_stride));
    // Combine offset with previous iteration.
    block_offset = add_if(arith::AddIOp(), offset, block_offset);
  }
  if (block_offset && mlir::isa<mlir::RankedTensorType>(base_ptr.getType())) {
    // Splat block_offset if base_ptr is a tensor otherwise AddPtrOp will fail.
    block_offset = ttir::SplatOp::create(builder, i64_tile_type, block_offset);
  }
  // Add the accumulated offsets to the base pointer.
  mlir::Value block_ptr = add_if(ttir::AddPtrOp(), base_ptr, block_offset);

  // Splat block-uniform pointer and add range offsets.
  // In case the base_ptr is already a tensor, we can skip the splat.
  mlir::Value ptr_tile = block_ptr;
  if (!mlir::isa<mlir::RankedTensorType>(ptr_tile.getType())) {
    auto ptr_tile_type =
        mlir::RankedTensorType::get(tile_shape, base_ptr.getType());
    ptr_tile = ttir::SplatOp::create(builder, ptr_tile_type, block_ptr);
  }
  ptr_tile = add_if(ttir::AddPtrOp(), ptr_tile, range_tile);

  return std::make_pair(ptr_tile, mask_tile);
}

}  // namespace xla::gpu::triton
