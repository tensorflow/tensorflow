/* Copyright 2019 The OpenXLA Authors.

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

#include "xla/hlo/translate/hlo_to_mhlo/attribute_importer.h"

#include <sys/types.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/SymbolTable.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_original_value.h"
#include "xla/hlo/ir/mesh_and_axis.h"
#include "xla/hlo/ir/replica_group.h"
#include "xla/layout.h"
#include "xla/mlir_hlo/mhlo/IR/hlo_ops.h"
#include "xla/service/hlo.pb.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace stablehlo {

mlir::stablehlo::GatherDimensionNumbersAttr ConvertGatherDimensionNumbers(
    const xla::GatherDimensionNumbers& dnums, mlir::Builder* builder) {
  std::vector<int64_t> offset_dims(dnums.offset_dims().begin(),
                                   dnums.offset_dims().end());
  std::vector<int64_t> collapsed_slice_dims(
      dnums.collapsed_slice_dims().begin(), dnums.collapsed_slice_dims().end());
  std::vector<int64_t> operand_batching_dims(
      dnums.operand_batching_dims().begin(),
      dnums.operand_batching_dims().end());
  std::vector<int64_t> start_indices_batching_dims(
      dnums.start_indices_batching_dims().begin(),
      dnums.start_indices_batching_dims().end());
  std::vector<int64_t> start_index_map(dnums.start_index_map().begin(),
                                       dnums.start_index_map().end());
  return mlir::stablehlo::GatherDimensionNumbersAttr::get(
      builder->getContext(), offset_dims, collapsed_slice_dims,
      operand_batching_dims, start_indices_batching_dims, start_index_map,
      dnums.index_vector_dim());
}

mlir::stablehlo::ScatterDimensionNumbersAttr ConvertScatterDimensionNumbers(
    const xla::ScatterDimensionNumbers& dnums, mlir::Builder* builder) {
  std::vector<int64_t> update_window_dims(dnums.update_window_dims().begin(),
                                          dnums.update_window_dims().end());
  std::vector<int64_t> inserted_window_dims(
      dnums.inserted_window_dims().begin(), dnums.inserted_window_dims().end());
  std::vector<int64_t> input_batching_dims(dnums.input_batching_dims().begin(),
                                           dnums.input_batching_dims().end());
  std::vector<int64_t> scatter_indices_batching_dims(
      dnums.scatter_indices_batching_dims().begin(),
      dnums.scatter_indices_batching_dims().end());
  std::vector<int64_t> scatter_dims_to_operand_dims(
      dnums.scatter_dims_to_operand_dims().begin(),
      dnums.scatter_dims_to_operand_dims().end());
  return mlir::stablehlo::ScatterDimensionNumbersAttr::get(
      builder->getContext(), update_window_dims, inserted_window_dims,
      input_batching_dims, scatter_indices_batching_dims,
      scatter_dims_to_operand_dims, dnums.index_vector_dim());
}

mlir::NamedAttribute ConvertChannelHandle(const ChannelHandle& channel,
                                          mlir::Builder* builder) {
  return builder->getNamedAttr(
      "channel_handle",
      mlir::stablehlo::ChannelHandleAttr::get(
          builder->getContext(), channel.handle(), channel.type()));
}

mlir::NamedAttribute ConvertChannelHandle(std::optional<int64_t> channel_id,
                                          mlir::Builder* builder) {
  ChannelHandle channel_handle;
  if (channel_id) {
    channel_handle.set_handle(*channel_id);
  }
  return stablehlo::ConvertChannelHandle(channel_handle, builder);
}

mlir::stablehlo::ConvDimensionNumbersAttr ConvertConvDimensionNumbers(
    const xla::ConvolutionDimensionNumbers& dnums, mlir::Builder* builder) {
  auto arrayref = [](absl::Span<const int64_t> array) {
    return llvm::ArrayRef<int64_t>{array.data(), array.size()};
  };
  llvm::SmallVector<int64_t, 4> input_spatial_dims(
      dnums.input_spatial_dimensions().begin(),
      dnums.input_spatial_dimensions().end());
  llvm::SmallVector<int64_t, 4> kernel_spatial_dims(
      dnums.kernel_spatial_dimensions().begin(),
      dnums.kernel_spatial_dimensions().end());
  llvm::SmallVector<int64_t, 4> output_spatial_dims(
      dnums.output_spatial_dimensions().begin(),
      dnums.output_spatial_dimensions().end());
  return mlir::stablehlo::ConvDimensionNumbersAttr::get(
      builder->getContext(), dnums.input_batch_dimension(),
      dnums.input_feature_dimension(),
      arrayref(dnums.input_spatial_dimensions()),
      dnums.kernel_input_feature_dimension(),
      dnums.kernel_output_feature_dimension(),
      arrayref(dnums.kernel_spatial_dimensions()),
      dnums.output_batch_dimension(), dnums.output_feature_dimension(),
      arrayref(dnums.output_spatial_dimensions()));
}

absl::StatusOr<mlir::stablehlo::CustomCallApiVersion>
ConvertCustomCallApiVersion(xla::CustomCallApiVersion api_version) {
  switch (api_version) {
    case xla::CustomCallApiVersion::API_VERSION_UNSPECIFIED:
      return mlir::stablehlo::CustomCallApiVersion::API_VERSION_UNSPECIFIED;
    case xla::CustomCallApiVersion::API_VERSION_ORIGINAL:
      return mlir::stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL;
    case xla::CustomCallApiVersion::API_VERSION_STATUS_RETURNING:
      return mlir::stablehlo::CustomCallApiVersion::
          API_VERSION_STATUS_RETURNING;
    case xla::CustomCallApiVersion::API_VERSION_STATUS_RETURNING_UNIFIED:
      return mlir::stablehlo::CustomCallApiVersion::
          API_VERSION_STATUS_RETURNING_UNIFIED;
    case xla::CustomCallApiVersion::API_VERSION_TYPED_FFI:
      return mlir::stablehlo::CustomCallApiVersion::API_VERSION_TYPED_FFI;
    default:
      return InvalidArgument("Unknown CustomCallApiVersion enum value #%d (%s)",
                             api_version,
                             xla::CustomCallApiVersion_Name(api_version));
  }
}

absl::StatusOr<mlir::stablehlo::DotAlgorithmAttr> ConvertDotAlgorithm(
    const PrecisionConfig::Algorithm algorithm, mlir::Builder* builder) {
  mlir::Type lhs, rhs, accum;
  int64_t lhsComponentCount = 1, rhsComponentCount = 1,
          numPrimitiveOperations = 1;
  bool allowImpreciseAccumulation = false;
  switch (algorithm) {
    case PrecisionConfig::ALG_UNSET: {
      return mlir::stablehlo::DotAlgorithmAttr{};
    }
    case PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32: {
      lhs = rhs = builder->getType<mlir::Float8E5M2Type>();
      accum = builder->getF32Type();
      break;
    }
    case PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32_FAST_ACCUM: {
      lhs = rhs = builder->getType<mlir::Float8E5M2Type>();
      accum = builder->getF32Type();
      allowImpreciseAccumulation = true;
      break;
    }
    case PrecisionConfig::ALG_DOT_F16_F16_F16: {
      lhs = rhs = accum = builder->getF16Type();
      break;
    }
    case PrecisionConfig::ALG_DOT_F16_F16_F32: {
      lhs = rhs = builder->getF16Type();
      accum = builder->getF32Type();
      break;
    }
    case PrecisionConfig::ALG_DOT_BF16_BF16_BF16: {
      lhs = rhs = accum = builder->getBF16Type();
      break;
    }
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32: {
      lhs = rhs = builder->getBF16Type();
      accum = builder->getF32Type();
      break;
    }
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X3: {
      lhs = rhs = builder->getBF16Type();
      accum = builder->getF32Type();
      numPrimitiveOperations = 3;
      break;
    }
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X6: {
      lhs = rhs = builder->getBF16Type();
      accum = builder->getF32Type();
      numPrimitiveOperations = 6;
      break;
    }
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X9: {
      lhs = rhs = builder->getBF16Type();
      accum = builder->getF32Type();
      numPrimitiveOperations = 9;
      break;
    }
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32: {
      lhs = rhs = builder->getTF32Type();
      accum = builder->getF32Type();
      break;
    }
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3: {
      lhs = rhs = builder->getTF32Type();
      accum = builder->getF32Type();
      numPrimitiveOperations = 3;
      break;
    }
    case PrecisionConfig::ALG_DOT_F32_F32_F32: {
      lhs = rhs = accum = builder->getF32Type();
      break;
    }
    case PrecisionConfig::ALG_DOT_F64_F64_F64: {
      lhs = rhs = accum = builder->getF64Type();
      break;
    }
    case PrecisionConfig::ALG_DOT_BF16_BF16_FP8X3: {
      lhs = rhs = builder->getType<mlir::Float8E4M3FNType>();
      accum = builder->getF32Type();
      numPrimitiveOperations = 3;
      break;
    }
    case PrecisionConfig::ALG_DOT_BF16_BF16_FP8X4: {
      lhs = rhs = builder->getType<mlir::Float8E4M3FNType>();
      accum = builder->getF32Type();
      numPrimitiveOperations = 4;
      break;
    }
    default:
      return InvalidArgument("Unknown dot algorithm enum value #%d (%s)",
                             algorithm,
                             PrecisionConfig::Algorithm_Name(algorithm));
  }
  return mlir::stablehlo::DotAlgorithmAttr::get(
      builder->getContext(), lhs, rhs, accum, lhsComponentCount,
      rhsComponentCount, numPrimitiveOperations, allowImpreciseAccumulation);
}

mlir::stablehlo::DotDimensionNumbersAttr ConvertDotDimensionNumbers(
    const DotDimensionNumbers& dnums, mlir::Builder* builder) {
  auto arrayref = [](absl::Span<const int64_t> array) {
    return llvm::ArrayRef<int64_t>{array.data(), array.size()};
  };
  return mlir::stablehlo::DotDimensionNumbersAttr::get(
      builder->getContext(), arrayref(dnums.lhs_batch_dimensions()),
      arrayref(dnums.rhs_batch_dimensions()),
      arrayref(dnums.lhs_contracting_dimensions()),
      arrayref(dnums.rhs_contracting_dimensions()));
}

mlir::ArrayAttr ConvertOutputOperandAliasing(
    const std::vector<std::pair<
        xla::ShapeIndex, std::pair<int64_t, xla::ShapeIndex>>>& aliasInfo,
    mlir::Builder* builder) {
  auto arrayref = [](absl::Span<const int64_t> array) {
    return llvm::ArrayRef<int64_t>{array.data(), array.size()};
  };
  std::vector<mlir::Attribute> attrs;
  for (auto& [output_tuple_idx, operand_idx] : aliasInfo) {
    auto attr = mlir::stablehlo::OutputOperandAliasAttr::get(
        builder->getContext(), arrayref(output_tuple_idx), operand_idx.first,
        arrayref(operand_idx.second));
    attrs.push_back(attr);
  }
  return builder->getArrayAttr(attrs);
}

mlir::ArrayAttr ConvertPrecisionConfig(const PrecisionConfig* config,
                                       mlir::Builder* builder) {
  if (!config) {
    return {};
  }

  // TODO(b/129709049) The HLO text format elides this in the all DEFAULT
  // case and the parser sticks it in. Maybe we should too.
  llvm::SmallVector<mlir::Attribute, 4> operand_precision_attrs;

  for (auto prec : config->operand_precision()) {
    operand_precision_attrs.push_back(mlir::stablehlo::PrecisionAttr::get(
        builder->getContext(), mlir::stablehlo::symbolizePrecision(
                                   PrecisionConfig_Precision_Name(prec))
                                   .value()));
  }
  return builder->getArrayAttr(operand_precision_attrs);
}

mlir::stablehlo::ResultAccuracyAttr ConvertResultAccuracy(
    const ResultAccuracy& result_accuracy, mlir::Builder* builder) {
  if (result_accuracy.has_tolerance()) {
    return mlir::stablehlo::ResultAccuracyAttr::get(
        builder->getContext(),
        llvm::APFloat(result_accuracy.tolerance().atol()),
        llvm::APFloat(result_accuracy.tolerance().rtol()),
        result_accuracy.tolerance().ulps(),
        // Explicitly set the mode to TOLERANCE since ResultAccuracy has no
        // TOLERANCE enum.
        mlir::stablehlo::ResultAccuracyModeAttr::get(
            builder->getContext(),
            mlir::stablehlo::ResultAccuracyMode::TOLERANCE));
  }
  return mlir::stablehlo::ResultAccuracyAttr::get(
      builder->getContext(), llvm::APFloat(0.0), llvm::APFloat(0.0), 0,
      mlir::stablehlo::ResultAccuracyModeAttr::get(
          builder->getContext(),
          mlir::stablehlo::symbolizeResultAccuracyMode(result_accuracy.mode())
              .value()));
}

}  // namespace stablehlo

mlir::ArrayAttr ConvertPrecisionConfig(const PrecisionConfig* config,
                                       mlir::Builder* builder) {
  if (!config) {
    return {};
  }

  // TODO(b/129709049) The HLO text format elides this in the all DEFAULT
  // case and the parser sticks it in. Maybe we should too.
  llvm::SmallVector<mlir::Attribute, 4> operand_precision_attrs;

  for (auto prec : config->operand_precision()) {
    operand_precision_attrs.push_back(mlir::mhlo::PrecisionAttr::get(
        builder->getContext(),
        mlir::mhlo::symbolizePrecision(PrecisionConfig_Precision_Name(prec))
            .value()));
  }
  return builder->getArrayAttr(operand_precision_attrs);
}

// Converts the gather dimensions to attribute.
mlir::mhlo::GatherDimensionNumbersAttr ConvertGatherDimensionNumbers(
    const xla::GatherDimensionNumbers& dnums, mlir::Builder* builder) {
  std::vector<int64_t> offset_dims(dnums.offset_dims().begin(),
                                   dnums.offset_dims().end());
  std::vector<int64_t> collapsed_slice_dims(
      dnums.collapsed_slice_dims().begin(), dnums.collapsed_slice_dims().end());
  std::vector<int64_t> operand_batching_dims(
      dnums.operand_batching_dims().begin(),
      dnums.operand_batching_dims().end());
  std::vector<int64_t> start_indices_batching_dims(
      dnums.start_indices_batching_dims().begin(),
      dnums.start_indices_batching_dims().end());
  std::vector<int64_t> start_index_map(dnums.start_index_map().begin(),
                                       dnums.start_index_map().end());
  return mlir::mhlo::GatherDimensionNumbersAttr::get(
      builder->getContext(), offset_dims, collapsed_slice_dims,
      operand_batching_dims, start_indices_batching_dims, start_index_map,
      dnums.index_vector_dim());
}

mlir::mhlo::ScatterDimensionNumbersAttr ConvertScatterDimensionNumbers(
    const xla::ScatterDimensionNumbers& dnums, mlir::Builder* builder) {
  std::vector<int64_t> update_window_dims(dnums.update_window_dims().begin(),
                                          dnums.update_window_dims().end());
  std::vector<int64_t> inserted_window_dims(
      dnums.inserted_window_dims().begin(), dnums.inserted_window_dims().end());
  std::vector<int64_t> input_batching_dims(dnums.input_batching_dims().begin(),
                                           dnums.input_batching_dims().end());
  std::vector<int64_t> scatter_indices_batching_dims(
      dnums.scatter_indices_batching_dims().begin(),
      dnums.scatter_indices_batching_dims().end());
  std::vector<int64_t> scatter_dims_to_operand_dims(
      dnums.scatter_dims_to_operand_dims().begin(),
      dnums.scatter_dims_to_operand_dims().end());
  return mlir::mhlo::ScatterDimensionNumbersAttr::get(
      builder->getContext(), update_window_dims, inserted_window_dims,
      input_batching_dims, scatter_indices_batching_dims,
      scatter_dims_to_operand_dims, dnums.index_vector_dim());
}

mlir::mhlo::DotDimensionNumbersAttr ConvertDotDimensionNumbers(
    const DotDimensionNumbers& dnums, mlir::Builder* builder) {
  auto arrayref = [](absl::Span<const int64_t> array) {
    return llvm::ArrayRef<int64_t>{array.data(), array.size()};
  };
  return mlir::mhlo::DotDimensionNumbersAttr::get(
      builder->getContext(), arrayref(dnums.lhs_batch_dimensions()),
      arrayref(dnums.rhs_batch_dimensions()),
      arrayref(dnums.lhs_contracting_dimensions()),
      arrayref(dnums.rhs_contracting_dimensions()));
}

mlir::mhlo::RaggedDotDimensionNumbersAttr ConvertRaggedDotDimensionNumbers(
    const RaggedDotDimensionNumbers& dnums, mlir::Builder* builder) {
  auto arrayref = [](absl::Span<const int64_t> array) {
    return llvm::ArrayRef<int64_t>{array.data(), array.size()};
  };
  return mlir::mhlo::RaggedDotDimensionNumbersAttr::get(
      builder->getContext(),
      ConvertDotDimensionNumbers(dnums.dot_dimension_numbers(), builder),
      arrayref(dnums.lhs_ragged_dimensions()),
      arrayref(dnums.rhs_group_dimensions()));
}

mlir::mhlo::ConvDimensionNumbersAttr ConvertConvDimensionNumbers(
    const xla::ConvolutionDimensionNumbers& dnums, mlir::Builder* builder) {
  auto arrayref = [](absl::Span<const int64_t> array) {
    return llvm::ArrayRef<int64_t>{array.data(), array.size()};
  };
  llvm::SmallVector<int64_t, 4> input_spatial_dims(
      dnums.input_spatial_dimensions().begin(),
      dnums.input_spatial_dimensions().end());
  llvm::SmallVector<int64_t, 4> kernel_spatial_dims(
      dnums.kernel_spatial_dimensions().begin(),
      dnums.kernel_spatial_dimensions().end());
  llvm::SmallVector<int64_t, 4> output_spatial_dims(
      dnums.output_spatial_dimensions().begin(),
      dnums.output_spatial_dimensions().end());
  return mlir::mhlo::ConvDimensionNumbersAttr::get(
      builder->getContext(), dnums.input_batch_dimension(),
      dnums.input_feature_dimension(),
      arrayref(dnums.input_spatial_dimensions()),
      dnums.kernel_input_feature_dimension(),
      dnums.kernel_output_feature_dimension(),
      arrayref(dnums.kernel_spatial_dimensions()),
      dnums.output_batch_dimension(), dnums.output_feature_dimension(),
      arrayref(dnums.output_spatial_dimensions()));
}

mlir::ArrayAttr ConvertOutputOperandAliasing(
    const std::vector<std::pair<xla::ShapeIndex,
                                std::pair<int64_t, xla::ShapeIndex>>>& aliaInfo,
    mlir::Builder* builder) {
  auto arrayref = [](absl::Span<const int64_t> array) {
    return llvm::ArrayRef<int64_t>{array.data(), array.size()};
  };
  std::vector<mlir::Attribute> attrs;
  for (auto& aliasing : aliaInfo) {
    auto attr = mlir::mhlo::OutputOperandAliasAttr::get(
        builder->getContext(), arrayref(aliasing.first), aliasing.second.first,
        arrayref(aliasing.second.second));
    attrs.push_back(attr);
  }
  return builder->getArrayAttr(attrs);
}

absl::StatusOr<mlir::mhlo::CustomCallApiVersion> ConvertCustomCallApiVersion(
    xla::CustomCallApiVersion api_version) {
  ABSL_ASSIGN_OR_RETURN(auto stablehlo_api_version,
                   stablehlo::ConvertCustomCallApiVersion(api_version));
  auto mhlo_api_version = mlir::mhlo::symbolizeCustomCallApiVersion(
      mlir::stablehlo::stringifyCustomCallApiVersion(stablehlo_api_version));
  if (!mhlo_api_version.has_value()) {
    return InvalidArgument("Unknown CustomCallApiVersion enum value #%d",
                           api_version);
  }
  return mhlo_api_version.value();
}

mlir::NamedAttribute ConvertChannelHandle(const ChannelHandle& channel,
                                          mlir::Builder* builder) {
  return builder->getNamedAttr(
      "channel_handle",
      mlir::mhlo::ChannelHandleAttr::get(builder->getContext(),
                                         channel.handle(), channel.type()));
}

mlir::NamedAttribute ConvertChannelHandle(std::optional<int64_t> channel_id,
                                          mlir::Builder* builder) {
  ChannelHandle channel_handle;
  if (channel_id) {
    channel_handle.set_handle(*channel_id);
  }
  return ConvertChannelHandle(channel_handle, builder);
}

mlir::NamedAttribute ConvertReplicaGroups(
    absl::Span<const ReplicaGroup> replica_groups, mlir::Builder* builder) {
  const int64_t num_groups = replica_groups.size();
  // Replica groups in HLO can be non-uniform in size, for example:
  // replica_groups={{0},{1,2},{3}}. Since we are representing them as a 2D
  // tensor, pad the smaller sized replica groups with -1.
  const int64_t group_size = absl::c_accumulate(
      replica_groups, static_cast<int64_t>(0),
      [](int64_t current, const ReplicaGroup& g) {
        return std::max<int64_t>(current, g.replica_ids_size());
      });
  // Initialize all elements to -1 to support non-uniform replica groups.
  std::vector<int64_t> attr(num_groups * group_size, -1);
  for (int i = 0; i < num_groups; ++i) {
    int index = i * group_size;
    for (const int64_t& id : replica_groups[i].replica_ids()) {
      attr[index++] = id;
    }
  }
  auto type = mlir::RankedTensorType::get({num_groups, group_size},
                                          builder->getIntegerType(64));
  return builder->getNamedAttr("replica_groups",
                               mlir::DenseIntElementsAttr::get(type, attr));
}

mlir::StringAttr FindOrInsertSdyMesh(const Mesh& mesh,
                                     mlir::SymbolTable* symbol_table,
                                     mlir::OpBuilder* builder) {
  if (!symbol_table) {
    return {};
  }

  auto module_op = llvm::cast<mlir::ModuleOp>(symbol_table->getOp());
  for (auto mesh_op : module_op.getOps<mlir::sdy::MeshOp>()) {
    if (mesh_op.getMesh().getAxes().size() != mesh.num_axes()) {
      continue;
    }

    bool compatible = true;
    auto mesh_axes = mesh_op.getMesh().getAxes();
    for (size_t i = 0; i < mesh_axes.size(); ++i) {
      auto axis_attr = llvm::cast<mlir::sdy::MeshAxisAttr>(mesh_axes[i]);
      if (axis_attr.getName() != mesh.axis_names()[i] ||
          axis_attr.getSize() != mesh.axis_size(i)) {
        compatible = false;
        break;
      }
    }
    if (compatible) {
      return builder->getStringAttr(mesh_op.getSymName());
    }
  }

  std::string name = "mesh";
  int counter = 0;
  while (symbol_table->lookup(name)) {
    name = "mesh_" + std::to_string(++counter);
  }
  auto mesh_name_attr = builder->getStringAttr(name);

  llvm::SmallVector<mlir::sdy::MeshAxisAttr> mesh_axes;
  for (int i = 0; i < mesh.num_axes(); ++i) {
    mesh_axes.push_back(mlir::sdy::MeshAxisAttr::get(
        builder->getContext(), builder->getStringAttr(mesh.axis_names()[i]),
        mesh.axis_size(i)));
  }

  mlir::OpBuilder::InsertionGuard guard(*builder);
  builder->setInsertionPointToStart(module_op.getBody());
  auto mesh_op = builder->create<mlir::sdy::MeshOp>(
      builder->getUnknownLoc(), mesh_name_attr,
      mlir::sdy::MeshAttr::get(builder->getContext(), mesh_axes));
  symbol_table->insert(mesh_op);

  return mesh_name_attr;
}

mlir::Attribute BuildMeshAxesAttr(
    const MeshAxesReplicaGroupList& mesh_axes_list,
    mlir::StringAttr mesh_name_attr, mlir::OpBuilder* builder) {
  const Mesh& mesh = mesh_axes_list.mesh();
  llvm::SmallVector<mlir::Attribute> axes_attrs;
  for (const auto& axis_ref : mesh_axes_list.axes()) {
    auto name = mesh.axis_names()[axis_ref.mesh_axis_index()];
    mlir::stablehlo::SubAxisInfoAttr sub_axis_attr;
    if (auto sub = axis_ref.sub_axis_info()) {
      sub_axis_attr = mlir::stablehlo::SubAxisInfoAttr::get(
          builder->getContext(), sub->pre_size, sub->size);
    }
    axes_attrs.push_back(mlir::stablehlo::AxisRefAttr::get(
        builder->getContext(), builder->getStringAttr(name), sub_axis_attr));
  }
  return mlir::stablehlo::ReplicaGroupMeshAxesAttr::get(
      builder->getContext(), mlir::FlatSymbolRefAttr::get(mesh_name_attr),
      builder->getArrayAttr(axes_attrs));
}

mlir::NamedAttribute ConvertReplicaGroups(const HloInstruction* instruction,
                                          mlir::SymbolTable* symbol_table,
                                          mlir::OpBuilder* builder) {
  if (instruction->device_list()->version() ==
      CollectiveDeviceListVersion::kMeshAxes) {
    DCHECK(symbol_table != nullptr)
        << "Translating MeshAxesReplicaGroupList without a SymbolTable will "
           "cause silent fallback to flattened representation.";
    const auto& mesh_axes_list = static_cast<const MeshAxesReplicaGroupList&>(
        *instruction->device_list());
    if (auto mesh_name =
            FindOrInsertSdyMesh(mesh_axes_list.mesh(), symbol_table, builder)) {
      auto attr = BuildMeshAxesAttr(mesh_axes_list, mesh_name, builder);
      return builder->getNamedAttr("replica_groups", attr);
    }
  }
  return ConvertReplicaGroups(instruction->replica_groups(), builder);
}

mlir::NamedAttribute ConvertSourceTargetPairs(
    const std::vector<std::pair<int64_t, int64_t>>& source_target_pairs,
    mlir::Builder* builder) {
  std::vector<int64_t> attr(source_target_pairs.size() * 2);
  for (const auto& p : llvm::enumerate(source_target_pairs)) {
    attr[2 * p.index()] = p.value().first;
    attr[2 * p.index() + 1] = p.value().second;
  }
  auto type = mlir::RankedTensorType::get(
      {static_cast<int64_t>(attr.size() / 2), 2}, builder->getIntegerType(64));
  return builder->getNamedAttr("source_target_pairs",
                               mlir::DenseIntElementsAttr::get(type, attr));
}

mlir::NamedAttribute ConvertUseGlobalDeviceIds(mlir::Builder* builder) {
  return builder->getNamedAttr("use_global_device_ids", builder->getUnitAttr());
}

// Converts the original value to attributes.
mlir::mhlo::OriginalValueAttr ConvertOriginalValue(
    const xla::OriginalValue& original_value, mlir::Builder* builder) {
  if (original_value.is_synthetic_call()) {
    return mlir::mhlo::OriginalValueAttr::get(builder->getContext(),
                                              /*is_synthetic_call=*/true,
                                              /*original_value_elements=*/{});
  }
  llvm::SmallVector<mlir::mhlo::OriginalValueElementAttr>
      original_value_elements;
  for (const auto& [shape_index, original_array] :
       original_value.tree().leaves()) {
    std::optional<mlir::mhlo::OriginalArrayAttr> original_array_attr;
    if (original_array.has_value()) {
      original_array_attr = mlir::mhlo::OriginalArrayAttr::get(
          builder->getContext(),
          builder->getStringAttr(original_array->instruction_name),
          original_array->shape_index);
    }
    mlir::mhlo::OriginalValueElementAttr original_element_attr =
        mlir::mhlo::OriginalValueElementAttr::get(
            builder->getContext(), shape_index, original_array_attr);
    original_value_elements.push_back(original_element_attr);
  }
  mlir::mhlo::OriginalValueAttr original_value_attr =
      mlir::mhlo::OriginalValueAttr::get(builder->getContext(),
                                         original_value.is_synthetic_call(),
                                         original_value_elements);
  return original_value_attr;
}

absl::StatusOr<mlir::ArrayAttr> ExtractLayoutsFromShapes(
    const absl::Span<const Shape> shapes_with_layouts, mlir::Builder* builder) {
  std::vector<mlir::Attribute> layouts;
  for (auto& shape_and_layout : shapes_with_layouts) {
    if (shape_and_layout.IsTuple()) {
      return Unimplemented(
          "Layout support for nested tuples is not implemented.");
    }
    // XLA can have invalid layout for certain values (such as token types).
    // These are imported as empty layout in MHLO.
    if (!shape_and_layout.IsArray()) {
      layouts.push_back(builder->getIndexTensorAttr({}));
      continue;
    }

    // Only the dimension order (minor-to-major) of an XLA layout is encoded in
    // the MHLO layout index tensor. Tilings and non-default memory spaces are
    // carried separately (see ExtractTilingsFromShapes /
    // ExtractMemorySpacesFromShapes) because the index tensor has no slot for
    // them.
    if (!shape_and_layout.IsArray()) {
      return Unimplemented("Only dense arrays are supported.");
    }

    const xla::Layout& xla_layout = shape_and_layout.layout();

    llvm::SmallVector<int64_t> layout;
    for (int64_t dim_index : xla_layout.minor_to_major()) {
      layout.push_back(dim_index);
    }
    layouts.push_back(builder->getIndexTensorAttr(layout));
  }
  return builder->getArrayAttr(layouts);
}

absl::StatusOr<mlir::ArrayAttr> ExtractLayoutsFromTuple(
    const Shape shape, mlir::Builder* builder) {
  if (!shape.IsTuple()) {
    return InvalidArgument("Expected shape to be Tuple");
  }
  return ExtractLayoutsFromShapes(shape.tuple_shapes(), builder);
}

absl::StatusOr<mlir::ArrayAttr> ExtractTilingsFromShapes(
    const absl::Span<const Shape> shapes_with_layouts, mlir::Builder* builder) {
  std::vector<mlir::Attribute> tilings;
  tilings.reserve(shapes_with_layouts.size());
  for (auto& shape_and_layout : shapes_with_layouts) {
    if (shape_and_layout.IsTuple()) {
      return Unimplemented(
          "Tiling support for nested tuples is not implemented.");
    }
    // XLA can have invalid layout for certain values (such as token types).
    // These are imported as empty tiling in MHLO.
    if (!shape_and_layout.IsArray()) {
      tilings.push_back(builder->getArrayAttr({}));
      continue;
    }

    const xla::Layout& xla_layout = shape_and_layout.layout();
    std::vector<mlir::Attribute> tiles;
    tiles.reserve(xla_layout.tiles().size());
    for (const auto& tile : xla_layout.tiles()) {
      tiles.push_back(builder->getIndexTensorAttr(tile.dimensions()));
    }
    tilings.push_back(builder->getArrayAttr(tiles));
  }
  return builder->getArrayAttr(tilings);
}

absl::StatusOr<mlir::ArrayAttr> ExtractTilingsFromTuple(
    xla::Shape shape, mlir::Builder* builder) {
  if (!shape.IsTuple()) {
    return InvalidArgument("Expected shape to be Tuple");
  }
  return ExtractTilingsFromShapes(shape.tuple_shapes(), builder);
}

namespace {

// Returns the memory space of a single (array) shape's layout, or the default
// memory space for shapes without an array layout (e.g. tokens).
int64_t GetMemorySpaceOrDefault(const Shape& shape) {
  if (shape.IsArray() && shape.has_layout()) {
    return shape.layout().memory_space();
  }
  return xla::Layout::kDefaultMemorySpace;
}

}  // namespace

std::optional<mlir::DenseI64ArrayAttr> ExtractMemorySpacesFromShapes(
    const absl::Span<const Shape> shapes_with_layouts, mlir::Builder* builder) {
  llvm::SmallVector<int64_t> memory_spaces;
  memory_spaces.reserve(shapes_with_layouts.size());
  bool has_non_default = false;
  for (const Shape& shape : shapes_with_layouts) {
    int64_t memory_space = GetMemorySpaceOrDefault(shape);
    has_non_default |= memory_space != xla::Layout::kDefaultMemorySpace;
    memory_spaces.push_back(memory_space);
  }
  // Only emit the attribute when it carries information beyond the default, so
  // the common (HBM-only) case keeps its existing representation.
  if (!has_non_default) {
    return std::nullopt;
  }
  return builder->getDenseI64ArrayAttr(memory_spaces);
}

std::optional<mlir::DenseI64ArrayAttr> ExtractMemorySpacesFromTuple(
    const Shape shape, mlir::Builder* builder) {
  if (!shape.IsTuple()) {
    return ExtractMemorySpacesFromShapes({shape}, builder);
  }
  return ExtractMemorySpacesFromShapes(shape.tuple_shapes(), builder);
}

}  // namespace xla
