/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "flatbuffers/base.h"  // from @flatbuffers
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/ErrorHandling.h"
#include "mlir/IR/Attributes.h"  // from @llvm-project
#include "mlir/IR/Builders.h"  // from @llvm-project
#include "mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/Support/LLVM.h"  // from @llvm-project
#include "stablehlo/dialect/StablehloOps.h"  // from @stablehlo
#include "stablehlo/dialect/VhloOps.h"  // from @stablehlo
#include "tensorflow/compiler/mlir/lite/core/c/builtin_op_data.h"
#include "tensorflow/compiler/mlir/lite/flatbuffer_operator.h"
#include "tensorflow/compiler/mlir/lite/ir/tfl_ops.h"
#include "tensorflow/compiler/mlir/lite/schema/mutable/schema_generated.h"
#include "tensorflow/compiler/mlir/lite/utils/convert_type.h"
#include "tensorflow/compiler/mlir/lite/utils/shape_and_size_utils.h"
#include "tensorflow/compiler/mlir/lite/utils/tf_convert_type.h"

namespace {

using ::absl::StatusOr;

StatusOr<mlir::StringAttr> GetPaddingAttr(TfLitePadding pad_params,
                                          mlir::Builder builder,
                                          mlir::Location loc) {
  auto padding = tflite::Padding::Padding_VALID;
  if (pad_params == TfLitePadding::kTfLitePaddingSame) {
    padding = tflite::Padding_SAME;
  } else if (pad_params == TfLitePadding::kTfLitePaddingValid) {
    padding = tflite::Padding_VALID;
  } else {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid padding type", std::to_string(pad_params)));
  }

  const char* option_name = tflite::EnumNamePadding(padding);
  return builder.getStringAttr(option_name);
}

// Verifies `buffer` as a FlexBuffer containing a root map with matching
// key/value vector lengths and unique, non-empty keys before decoding.
std::optional<flexbuffers::Map> ParseVerifiedFlexBufferMap(
    const std::vector<uint8_t>& buffer) {
  if (buffer.empty() || buffer.size() >= FLATBUFFERS_MAX_BUFFER_SIZE) {
    return std::nullopt;
  }
  std::vector<uint8_t> reuse_tracker;
  if (!flexbuffers::VerifyBuffer(buffer.data(), buffer.size(),
                                 &reuse_tracker)) {
    return std::nullopt;
  }
  flexbuffers::Reference root = flexbuffers::GetRoot(buffer);
  if (!root.IsMap()) {
    return std::nullopt;
  }
  flexbuffers::Map map = root.AsMap();
  flexbuffers::TypedVector keys = map.Keys();
  if (keys.size() != map.Values().size()) {
    return std::nullopt;
  }
  llvm::StringSet<> seen_keys;
  for (size_t i = 0; i < keys.size(); ++i) {
    llvm::StringRef key(keys[i].AsKey());
    if (key.empty() || !seen_keys.insert(key).second) {
      return std::nullopt;
    }
  }
  return map;
}

template <typename T, typename ExtractFn>
std::optional<std::vector<T>> CopyFlexBufferVector(flexbuffers::Vector vec,
                                                   ExtractFn extract) {
  std::vector<T> result;
  result.reserve(vec.size());
  for (size_t i = 0; i < vec.size(); ++i) {
    std::optional<T> value = extract(vec[i]);
    if (!value.has_value()) {
      return std::nullopt;
    }
    result.push_back(*value);
  }
  return result;
}

std::optional<int64_t> ExtractFlexBufferInt64(flexbuffers::Reference ref) {
  if (ref.IsInt()) return ref.AsInt64();
  if (ref.IsUInt() &&
      ref.AsUInt64() <=
          static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return static_cast<int64_t>(ref.AsUInt64());
  }
  return std::nullopt;
}

std::optional<int32_t> ExtractFlexBufferInt32(flexbuffers::Reference ref) {
  std::optional<int64_t> val = ExtractFlexBufferInt64(ref);
  if (!val.has_value() || *val < std::numeric_limits<int32_t>::min() ||
      *val > std::numeric_limits<int32_t>::max()) {
    return std::nullopt;
  }
  return static_cast<int32_t>(*val);
}

std::optional<float> ExtractFlexBufferFloat(flexbuffers::Reference ref) {
  if (ref.IsFloat()) return ref.AsFloat();
  return std::nullopt;
}

// Looks up `target_key` in a verified FlexBuffer map without relying on sorted
// keys, returning std::nullopt if not found or if key/value sizes differ.
std::optional<flexbuffers::Reference> FindFlexBufferMapValue(
    flexbuffers::Map map, llvm::StringRef target_key) {
  flexbuffers::TypedVector keys = map.Keys();
  flexbuffers::Vector values = map.Values();
  if (keys.size() != values.size()) {
    return std::nullopt;
  }
  for (size_t i = 0; i < keys.size(); ++i) {
    if (llvm::StringRef(keys[i].AsKey()) == target_key) {
      return values[i];
    }
  }
  return std::nullopt;
}

// Returns true iff `shape` has all non-negative dimensions whose product
// does not overflow int64_t and matches `num_values` (or `num_values == 1`
// for a splat of a non-empty tensor).
bool IsValidTensorShapeForValues(const std::vector<int64_t>& shape,
                                 size_t num_values) {
  int64_t num_elements = 1;
  for (int64_t dim : shape) {
    if (dim < 0) return false;
    if (dim == 0) {
      num_elements = 0;
      continue;
    }
    if (num_elements > std::numeric_limits<int64_t>::max() / dim) {
      return false;
    }
    num_elements *= dim;
  }
  return static_cast<uint64_t>(num_values) ==
             static_cast<uint64_t>(num_elements) ||
         (num_elements > 0 && num_values == 1);
}

}  // namespace

static mlir::DictionaryAttr BuildDerivedQuantSpecAttr(
    const std::vector<uint8_t>& quant_spec, mlir::Builder builder) {
  std::optional<flexbuffers::Map> map = ParseVerifiedFlexBufferMap(quant_spec);
  if (!map.has_value()) return nullptr;
  flexbuffers::TypedVector keys = map->Keys();
  flexbuffers::Vector values = map->Values();

  llvm::SmallVector<mlir::NamedAttribute> entries;
  entries.reserve(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    llvm::StringRef key = keys[i].AsKey();
    flexbuffers::Reference val = values[i];
    mlir::Attribute attr;
    if (val.IsString()) {
      attr = builder.getStringAttr(val.AsString().str());
    } else if (val.IsBool()) {
      attr = builder.getBoolAttr(val.AsBool());
    } else if (val.IsIntOrUint()) {
      attr = builder.getI64IntegerAttr(val.AsInt64());
    } else if (val.IsFloat()) {
      attr = builder.getF32FloatAttr(val.AsFloat());
    } else {
      return nullptr;
    }
    entries.push_back(builder.getNamedAttr(key, attr));
  }
  return builder.getDictionaryAttr(entries);
}

static mlir::Attribute BuildBoolAttr(bool value, mlir::Builder builder) {
  return builder.getBoolAttr(value);
}

static mlir::Attribute BuildStrAttr(llvm::StringRef str,
                                    mlir::Builder builder) {
  return builder.getStringAttr(str);
}

static mlir::Attribute BuildF32Attr(float value, mlir::Builder builder) {
  return builder.getF32FloatAttr(value);
}

static mlir::Attribute BuildI32Attr(int32_t value, mlir::Builder builder) {
  return builder.getI32IntegerAttr(value);
}

static mlir::Attribute BuildI64Attr(int64_t value, mlir::Builder builder) {
  return builder.getI64IntegerAttr(value);
}

static mlir::Attribute BuildI64ArrayAttr(std::vector<int32_t> value,
                                         mlir::Builder builder) {
  std::vector<int64_t> typecast(value.begin(), value.end());
  return builder.getI64ArrayAttr(typecast);
}

static mlir::Attribute BuildVhloBooleanV1Attr(bool value,
                                              mlir::Builder builder) {
  return mlir::vhlo::BooleanV1Attr::get(builder.getContext(), value);
}

static mlir::Attribute BuildVhloIntV1Attr(int64_t value,
                                          mlir::Builder builder) {
  mlir::StablehloVhloTypeConverter type_converter;
  auto vhlo_type =
      type_converter.convertType(builder.getI64IntegerAttr(value).getType());
  return mlir::vhlo::IntegerV1Attr::get(builder.getContext(), vhlo_type,
                                        llvm::APInt(64, value));
}

static mlir::Attribute BuildVhloStringV1Attr(llvm::StringRef str,
                                             mlir::Builder builder) {
  return mlir::vhlo::StringV1Attr::get(builder.getContext(), str);
}

static mlir::Attribute BuildVhloArrayV1Attr(std::vector<mlir::Attribute> value,
                                            mlir::Builder builder) {
  return mlir::vhlo::ArrayV1Attr::get(builder.getContext(), value);
}

static mlir::Attribute BuildVhloDictionaryV1Attr(
    std::vector<std::pair<mlir::Attribute, mlir::Attribute>> value,
    mlir::Builder builder) {
  return mlir::vhlo::DictionaryV1Attr::get(builder.getContext(), value);
}

static mlir::Attribute BuildVhloFloatV1Attr(float value,
                                            mlir::Builder builder) {
  mlir::StablehloVhloTypeConverter type_converter;
  auto vhlo_type =
      type_converter.convertType(builder.getF32FloatAttr(value).getType());
  return mlir::vhlo::FloatV1Attr::get(builder.getContext(), vhlo_type,
                                      ::llvm::APFloat(value));
}

static mlir::Attribute BuildRankedTensorAttr(std::vector<int64_t> shape,
                                             std::vector<bool> value,
                                             mlir::Builder builder) {
  // The implementation of getBoolVectorAttr is flawed, so we bypass it here
  std::vector<llvm::APInt> extendVec;
  extendVec.resize(value.size());
  for (size_t i = 0; i < value.size(); ++i) {
    extendVec[i] = llvm::APInt(1, value[i]);
  }
  mlir::RankedTensorType ty =
      mlir::TFL::GetTypeFromTFLiteShape(shape, builder.getIntegerType(1));
  return mlir::DenseIntElementsAttr::get(ty, extendVec);
}

static mlir::Attribute BuildRankedTensorAttr(std::vector<int64_t> shape,
                                             std::vector<int32_t> value,
                                             mlir::Builder builder) {
  mlir::RankedTensorType ty =
      mlir::TFL::GetTypeFromTFLiteShape(shape, builder.getIntegerType(32));
  return mlir::DenseIntElementsAttr::get(ty, value);
}

static mlir::Attribute BuildRankedTensorAttr(std::vector<int64_t> shape,
                                             std::vector<int64_t> value,
                                             mlir::Builder builder) {
  mlir::RankedTensorType ty =
      mlir::TFL::GetTypeFromTFLiteShape(shape, builder.getIntegerType(64));
  return mlir::DenseIntElementsAttr::get(ty, value);
}

static mlir::Attribute BuildRankedTensorAttr(std::vector<int64_t> shape,
                                             std::vector<float> value,
                                             mlir::Builder builder) {
  mlir::RankedTensorType ty =
      mlir::TFL::GetTypeFromTFLiteShape(shape, builder.getF32Type());
  return mlir::DenseFPElementsAttr::get(ty, value);
}

static mlir::Attribute BuildVhloTensorV1Attr(std::vector<int64_t> shape,
                                             std::vector<int32_t> value,
                                             mlir::Builder builder) {
  mlir::StablehloVhloTypeConverter type_converter;
  auto builtin_attr = mlir::dyn_cast<mlir::DenseIntElementsAttr>(
      BuildRankedTensorAttr(shape, value, builder));
  auto vhlo_type = type_converter.convertType(builtin_attr.getType());
  return mlir::vhlo::TensorV1Attr::get(builder.getContext(), vhlo_type,
                                       builtin_attr);
}

static mlir::Attribute BuildVhloTensorV1Attr(std::vector<int64_t> shape,
                                             std::vector<float> value,
                                             mlir::Builder builder) {
  mlir::StablehloVhloTypeConverter type_converter;
  auto builtin_attr = mlir::dyn_cast<mlir::DenseFPElementsAttr>(
      BuildRankedTensorAttr(shape, value, builder));
  auto vhlo_type = type_converter.convertType(builtin_attr.getType());
  return mlir::vhlo::TensorV1Attr::get(builder.getContext(), vhlo_type,
                                       builtin_attr);
}

static mlir::Attribute BuildVhloTensorV1Attr(std::vector<int64_t> shape,
                                             std::vector<int64_t> value,
                                             mlir::Builder builder) {
  mlir::StablehloVhloTypeConverter type_converter;
  auto builtin_attr = mlir::dyn_cast<mlir::DenseIntElementsAttr>(
      BuildRankedTensorAttr(shape, value, builder));
  auto vhlo_type = type_converter.convertType(builtin_attr.getType());
  return mlir::vhlo::TensorV1Attr::get(builder.getContext(), vhlo_type,
                                       builtin_attr);
}

static mlir::Attribute BuildVhloTensorV1Attr(std::vector<int64_t> shape,
                                             std::vector<bool> value,
                                             mlir::Builder builder) {
  mlir::StablehloVhloTypeConverter type_converter;
  auto builtin_attr = mlir::dyn_cast<mlir::DenseIntElementsAttr>(
      BuildRankedTensorAttr(shape, value, builder));
  auto vhlo_type = type_converter.convertType(builtin_attr.getType());
  return mlir::vhlo::TensorV1Attr::get(builder.getContext(), vhlo_type,
                                       builtin_attr);
}

// Decodes a verified `_TENSOR_V1_` FlexBuffer map (`TENSOR_SHAPE`,
// `TENSOR_TYPE`, `TENSOR_DATA`) into a VHLO TensorV1Attr, or returns nullptr
// if any required field is missing, mistyped, or incompatible with the shape.
static mlir::Attribute BuildVhloTensorAttrFromFlexBufferMap(
    flexbuffers::Map tensor_attr, mlir::Builder builder) {
  if (tensor_attr.Keys().size() != tensor_attr.Values().size()) {
    return nullptr;
  }
  std::optional<flexbuffers::Reference> shape_ref =
      FindFlexBufferMapValue(tensor_attr, "TENSOR_SHAPE");
  std::optional<flexbuffers::Reference> type_ref =
      FindFlexBufferMapValue(tensor_attr, "TENSOR_TYPE");
  std::optional<flexbuffers::Reference> data_ref =
      FindFlexBufferMapValue(tensor_attr, "TENSOR_DATA");
  if (!shape_ref.has_value() || shape_ref->IsMap() || !shape_ref->IsVector() ||
      !type_ref.has_value() || !type_ref->IsIntOrUint() ||
      !data_ref.has_value() || data_ref->IsMap() || !data_ref->IsVector()) {
    return nullptr;
  }

  std::optional<std::vector<int64_t>> shape = CopyFlexBufferVector<int64_t>(
      shape_ref->AsVector(), ExtractFlexBufferInt64);
  flexbuffers::Vector data = data_ref->AsVector();
  if (!shape.has_value() || !IsValidTensorShapeForValues(*shape, data.size())) {
    return nullptr;
  }
  if (type_ref->IsInt() && type_ref->AsInt64() < 0) {
    return nullptr;
  }

  switch (type_ref->AsUInt64()) {
    case tflite::TensorType_INT32: {
      std::optional<std::vector<int32_t>> values =
          CopyFlexBufferVector<int32_t>(data, ExtractFlexBufferInt32);
      if (!values.has_value()) return nullptr;
      return BuildVhloTensorV1Attr(std::move(*shape), std::move(*values),
                                   builder);
    }
    case tflite::TensorType_INT64: {
      std::optional<std::vector<int64_t>> values =
          CopyFlexBufferVector<int64_t>(data, ExtractFlexBufferInt64);
      if (!values.has_value()) return nullptr;
      return BuildVhloTensorV1Attr(std::move(*shape), std::move(*values),
                                   builder);
    }
    case tflite::TensorType_FLOAT32: {
      std::optional<std::vector<float>> values =
          CopyFlexBufferVector<float>(data, ExtractFlexBufferFloat);
      if (!values.has_value()) return nullptr;
      return BuildVhloTensorV1Attr(std::move(*shape), std::move(*values),
                                   builder);
    }
    default:
      return nullptr;
  }
}

static mlir::Attribute BuildVhloPrecisionConfigV1Attr(
    std::vector<tflite::StablehloPrecisionConfig> value,
    mlir::Builder builder) {
  llvm::SmallVector<mlir::Attribute> precision_attrs;
  precision_attrs.reserve(value.size());
  for (tflite::StablehloPrecisionConfig entry : value) {
    auto precision =
        mlir::vhlo::symbolizePrecisionV1(static_cast<uint32_t>(entry));
    if (!precision.has_value()) {
      // Reject the whole attribute instead of dropping an entry and shifting
      // positional operand meanings.
      return nullptr;
    }
    precision_attrs.push_back(
        mlir::vhlo::PrecisionV1Attr::get(builder.getContext(), *precision));
  }
  return mlir::vhlo::ArrayV1Attr::get(builder.getContext(), precision_attrs);
}

static mlir::Attribute BuildF32ArrayAttr(std::vector<float> value,
                                         mlir::Builder builder) {
  std::vector<float> typecast(value.begin(), value.end());
  return builder.getF32ArrayAttr(typecast);
}

static mlir::Attribute BuildPositiveI32Attr(int32_t value,
                                            mlir::Builder builder) {
  return builder.getI32IntegerAttr(value);
}

static mlir::Attribute BuildTypeAttr(tflite::TensorType value,
                                     mlir::Builder builder) {
  return mlir::TypeAttr::get(
      tflite::ConvertElementTypeToTfType(value, builder));
}

static mlir::Attribute BuildTFL_AFAttr(tflite::ActivationFunctionType value,
                                       mlir::Builder builder) {
  const char* option_name = tflite::EnumNameActivationFunctionType(value);
  return builder.getStringAttr(option_name);
}

static mlir::Attribute BuildTFL_FullyConnectedOptionsWeightFormatAttr(
    tflite::FullyConnectedOptionsWeightsFormat value, mlir::Builder builder) {
  const char* option_name =
      tflite::EnumNameFullyConnectedOptionsWeightsFormat(value);
  return builder.getStringAttr(option_name);
}

static mlir::Attribute BuildTFL_LSTMKernelTypeAttr(tflite::LSTMKernelType value,
                                                   mlir::Builder builder) {
  mlir::TFL::LSTMKernelType kernel_type;
  switch (value) {
    case tflite::LSTMKernelType_BASIC:
      kernel_type = mlir::TFL::LSTMKernelType::BASIC;
      break;
    case tflite::LSTMKernelType_FULL:
    default:
      kernel_type = mlir::TFL::LSTMKernelType::FULL;
      break;
  }
  return mlir::TFL::LSTMKernelTypeAttr::get(builder.getContext(), kernel_type);
}

static mlir::Attribute BuildTFL_MirrorPaddingAttr(tflite::MirrorPadMode value,
                                                  mlir::Builder builder) {
  mlir::TFL::MirrorPaddingType padding;
  switch (value) {
    case tflite::MirrorPadMode_REFLECT:
      padding = mlir::TFL::MirrorPaddingType::REFLECT;
      break;
    case tflite::MirrorPadMode_SYMMETRIC:
    default:
      padding = mlir::TFL::MirrorPaddingType::SYMMETRIC;
      break;
  }
  return mlir::TFL::MirrorPaddingTypeAttr::get(builder.getContext(), padding);
}

static std::vector<mlir::Attribute> BuildAttributeVectorFromFlatbuffer(
    flexbuffers::Vector flatbuffer_vector, mlir::Builder builder) {
  std::vector<mlir::Attribute> mlir_vector;

  for (size_t i = 0; i < flatbuffer_vector.size(); ++i) {
    auto value = flatbuffer_vector[i];

    if (value.IsBool()) {
      mlir_vector.push_back(BuildVhloBooleanV1Attr(value.AsBool(), builder));
    } else if (value.IsString()) {
      mlir_vector.push_back(
          BuildVhloStringV1Attr(value.AsString().str(), builder));
    } else if (value.IsInt()) {
      mlir_vector.push_back(BuildVhloIntV1Attr(value.AsInt64(), builder));
    } else if (value.IsFloat()) {
      mlir_vector.push_back(BuildVhloFloatV1Attr(value.AsFloat(), builder));
    } else if (!value.IsMap() && value.IsVector()) {
      std::vector<mlir::Attribute> nested_mlir_vector =
          BuildAttributeVectorFromFlatbuffer(value.AsVector(), builder);
      mlir_vector.push_back(
          BuildVhloArrayV1Attr(std::move(nested_mlir_vector), builder));
    }
  }

  return mlir_vector;
}

static mlir::Attribute BuildTFL_PaddingAttr(tflite::Padding value,
                                            mlir::Builder builder) {
  const char* option_name = tflite::EnumNamePadding(value);
  return builder.getStringAttr(option_name);
}

static mlir::Attribute BuildStablehlo_PrecisionConfigAttr(
    std::vector<tflite::StablehloPrecisionConfig> value,
    mlir::Builder builder) {
  llvm::SmallVector<mlir::Attribute> precision_attrs;
  precision_attrs.reserve(value.size());
  for (tflite::StablehloPrecisionConfig entry : value) {
    auto precision =
        mlir::stablehlo::symbolizePrecision(static_cast<uint32_t>(entry));
    if (!precision.has_value()) {
      // Return a non-null empty ArrayAttr so TableGen getNamedAttr callers do
      // not receive nullptr while avoiding positional shifts on invalid enums.
      return builder.getArrayAttr({});
    }
    precision_attrs.push_back(
        mlir::stablehlo::PrecisionAttr::get(builder.getContext(), *precision));
  }
  return builder.getArrayAttr(precision_attrs);
}

absl::Status mlir::CustomOptionsToAttributes(
    const std::string& custom_code, llvm::ArrayRef<uint8_t> custom_options,
    mlir::Builder builder, mlir::Location loc,
    llvm::SmallVectorImpl<mlir::NamedAttribute>* attributes) {
  attributes->emplace_back(
      builder.getNamedAttr("custom_code", builder.getStringAttr(custom_code)));
  std::string content;
  content.assign(reinterpret_cast<const char*>(custom_options.data()),
                 custom_options.size());
  attributes->emplace_back(builder.getNamedAttr(
      "custom_option",
      mlir::TFL::ConstBytesAttr::get(builder.getContext(), content)));

  return absl::OkStatus();
}

// TODO(zichuanwei@): Populate Builtin_options_2 manual for now, should
// automate these in the future
void BuiltinOptions2ToAttributesManual(
    tflite::BuiltinOptions2Union op_union, mlir::Builder builder,
    llvm::SmallVectorImpl<mlir::NamedAttribute>& attributes) {
  if (const auto* op = op_union.AsStablehloConcatenateOptions()) {
    attributes.emplace_back(builder.getNamedAttr(
        "dimension", BuildVhloIntV1Attr(op->dimension, builder)));
    return;
  }
  if (const auto* op = op_union.AsStablehloBroadcastInDimOptions()) {
    attributes.emplace_back(builder.getNamedAttr(
        "broadcast_dimensions",
        BuildVhloTensorV1Attr(
            {static_cast<int64_t>(op->broadcast_dimensions.size())},
            op->broadcast_dimensions, builder)));
    return;
  }
  if (const auto* op = op_union.AsStablehloSliceOptions()) {
    attributes.emplace_back(builder.getNamedAttr(
        "start_indices",
        BuildVhloTensorV1Attr({static_cast<int64_t>(op->start_indices.size())},
                              op->start_indices, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "limit_indices",
        BuildVhloTensorV1Attr({static_cast<int64_t>(op->limit_indices.size())},
                              op->limit_indices, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "strides",
        BuildVhloTensorV1Attr({static_cast<int64_t>(op->strides.size())},
                              op->strides, builder)));
    return;
  }
  if (const auto* op = op_union.AsStablehloConvolutionOptions()) {
    if (!(op->window_strides.empty())) {
      std::vector<int64_t> shape;
      shape.push_back(static_cast<int64_t>(op->window_strides.size()));
      attributes.emplace_back(builder.getNamedAttr(
          "window_strides",
          BuildVhloTensorV1Attr(shape, op->window_strides, builder)));
    } else {
      std::vector<int64_t> data(op->input_spatial_dimensions.size(), 1);
      std::vector<int64_t> shape;
      shape.push_back(static_cast<int64_t>(data.size()));
      attributes.emplace_back(builder.getNamedAttr(
          "window_strides", BuildVhloTensorV1Attr(shape, data, builder)));
    }
    if (!(op->padding.empty())) {
      if (op->padding.size() % 2 == 0) {
        std::vector<int64_t> shape;
        shape.push_back(static_cast<int64_t>(op->padding.size()) / 2);
        shape.push_back(2);
        attributes.emplace_back(builder.getNamedAttr(
            "padding", BuildVhloTensorV1Attr(shape, op->padding, builder)));
      }
    } else {
      std::vector<int64_t> data(op->input_spatial_dimensions.size() * 2, 0);
      std::vector<int64_t> shape;
      shape.push_back(static_cast<int64_t>(data.size()) / 2);
      shape.push_back(2);
      attributes.emplace_back(builder.getNamedAttr(
          "padding", BuildVhloTensorV1Attr(shape, data, builder)));
    }
    if (!(op->lhs_dilation.empty())) {
      std::vector<int64_t> shape;
      shape.push_back(static_cast<int64_t>(op->lhs_dilation.size()));
      attributes.emplace_back(builder.getNamedAttr(
          "lhs_dilation",
          BuildVhloTensorV1Attr(shape, op->lhs_dilation, builder)));
    } else {
      std::vector<int64_t> data(op->input_spatial_dimensions.size(), 1);
      std::vector<int64_t> shape;
      shape.push_back(static_cast<int64_t>(data.size()));
      attributes.emplace_back(builder.getNamedAttr(
          "lhs_dilation", BuildVhloTensorV1Attr(shape, data, builder)));
    }
    if (!(op->rhs_dilation.empty())) {
      std::vector<int64_t> shape;
      shape.push_back(static_cast<int64_t>(op->rhs_dilation.size()));
      attributes.emplace_back(builder.getNamedAttr(
          "rhs_dilation",
          BuildVhloTensorV1Attr(shape, op->rhs_dilation, builder)));
    } else {
      std::vector<int64_t> data(op->input_spatial_dimensions.size(), 1);
      std::vector<int64_t> shape;
      shape.push_back(static_cast<int64_t>(data.size()));
      attributes.emplace_back(builder.getNamedAttr(
          "rhs_dilation", BuildVhloTensorV1Attr(shape, data, builder)));
    }
    attributes.emplace_back(builder.getNamedAttr(
        "window_reversal",
        BuildVhloTensorV1Attr(
            {static_cast<int64_t>(op->window_reversal.size())},
            op->window_reversal, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "input_batch_dimension",
        BuildVhloIntV1Attr(op->input_batch_dimension, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "input_feature_dimension",
        BuildVhloIntV1Attr(op->input_feature_dimension, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "kernel_input_feature_dimension",
        BuildVhloIntV1Attr(op->kernel_input_feature_dimension, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "kernel_output_feature_dimension",
        BuildVhloIntV1Attr(op->kernel_output_feature_dimension, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "output_batch_dimension",
        BuildVhloIntV1Attr(op->output_batch_dimension, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "output_feature_dimension",
        BuildVhloIntV1Attr(op->output_feature_dimension, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "input_spatial_dimensions",
        BuildVhloTensorV1Attr(
            {static_cast<int64_t>(op->input_spatial_dimensions.size())},
            op->input_spatial_dimensions, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "kernel_spatial_dimensions",
        BuildVhloTensorV1Attr(
            {static_cast<int64_t>(op->kernel_spatial_dimensions.size())},
            op->kernel_spatial_dimensions, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "output_spatial_dimensions",
        BuildVhloTensorV1Attr(
            {static_cast<int64_t>(op->output_spatial_dimensions.size())},
            op->output_spatial_dimensions, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "feature_group_count",
        BuildVhloIntV1Attr(op->feature_group_count, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "batch_group_count",
        BuildVhloIntV1Attr(op->batch_group_count, builder)));
    if (mlir::Attribute precision_config =
            BuildVhloPrecisionConfigV1Attr(op->precision_config, builder)) {
      attributes.emplace_back(
          builder.getNamedAttr("precision_config", precision_config));
    }

    return;
  }
  if (const auto* op = op_union.AsStablehloCustomCallOptions()) {
    // hard coding api version for now, we should rework this by updating the
    // STABLEHLO_CUSTOM_CALL definition
    if (auto api_version =
            mlir::vhlo::symbolizeCustomCallApiVersionV1(op->api_version)) {
      attributes.emplace_back(builder.getNamedAttr(
          "api_version", mlir::vhlo::CustomCallApiVersionV1Attr::get(
                             builder.getContext(), *api_version)));
    }
    attributes.emplace_back(builder.getNamedAttr(
        "call_target_name",
        BuildVhloStringV1Attr(op->call_target_name, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "backend_config", BuildVhloStringV1Attr(op->backend_config, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "called_computations", BuildVhloArrayV1Attr({}, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "operand_layouts", BuildVhloArrayV1Attr({}, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "output_operand_aliases", BuildVhloArrayV1Attr({}, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "result_layouts", BuildVhloArrayV1Attr({}, builder)));

    llvm::StringSet<> seen_attr_names;
    seen_attr_names.insert("api_version");
    for (const mlir::NamedAttribute& attr : attributes) {
      seen_attr_names.insert(attr.getName().strref());
    }
    if (std::optional<flexbuffers::Map> computation_map =
            ParseVerifiedFlexBufferMap(op->custom_attributes);
        computation_map.has_value()) {
      const flexbuffers::TypedVector keys = computation_map->Keys();
      const flexbuffers::Vector values = computation_map->Values();
      for (size_t i = 0; i < keys.size(); ++i) {
        const llvm::StringRef key(keys[i].AsKey());
        const flexbuffers::Reference value = values[i];
        mlir::Attribute attr;
        if (value.IsBool()) {
          attr = BuildVhloBooleanV1Attr(value.AsBool(), builder);
        } else if (value.IsString()) {
          attr = BuildVhloStringV1Attr(value.AsString().str(), builder);
        }
        if (attr != nullptr && seen_attr_names.insert(key).second) {
          attributes.emplace_back(builder.getNamedAttr(key, attr));
        }
      }
    }
    if (!seen_attr_names.contains("has_side_effect")) {
      attributes.emplace_back(builder.getNamedAttr(
          "has_side_effect", BuildVhloBooleanV1Attr(false, builder)));
    }
    return;
  }
  if (const auto* op = op_union.AsStableHLOCompositeOptions()) {
    attributes.emplace_back(
        builder.getNamedAttr("name", BuildVhloStringV1Attr(op->name, builder)));

    attributes.emplace_back(builder.getNamedAttr(
        "version", BuildVhloIntV1Attr(op->version, builder)));

    auto composite_attribute_pairs =
        std::vector<std::pair<mlir::Attribute, mlir::Attribute>>();

    if (std::optional<flexbuffers::Map> composite_attributes =
            ParseVerifiedFlexBufferMap(op->composite_attributes);
        composite_attributes.has_value()) {
      const flexbuffers::TypedVector keys = composite_attributes->Keys();
      const flexbuffers::Vector values = composite_attributes->Values();
      llvm::StringSet<> seen_attr_names;
      for (size_t i = 0; i < keys.size(); ++i) {
        llvm::StringRef attr_name(keys[i].AsKey());
        const flexbuffers::Reference value = values[i];
        mlir::Attribute attr_value;

        if (value.IsBool()) {
          attr_value = BuildVhloBooleanV1Attr(value.AsBool(), builder);
        } else if (value.IsString()) {
          attr_value = BuildVhloStringV1Attr(value.AsString().str(), builder);
        } else if (value.IsInt()) {
          attr_value = BuildVhloIntV1Attr(value.AsInt64(), builder);
        } else if (value.IsFloat()) {
          attr_value = BuildVhloFloatV1Attr(value.AsFloat(), builder);
        } else if (value.IsMap()) {
          // Check IsMap() before IsVector() because FlexBuffer maps also
          // satisfy IsVector().
          constexpr llvm::StringRef kTensorV1Prefix = "_TENSOR_V1_";
          if (attr_name.starts_with(kTensorV1Prefix)) {
            attr_name = attr_name.drop_front(kTensorV1Prefix.size());
            attr_value =
                BuildVhloTensorAttrFromFlexBufferMap(value.AsMap(), builder);
          }
        } else if (value.IsVector()) {
          std::vector<mlir::Attribute> mlir_vector =
              BuildAttributeVectorFromFlatbuffer(value.AsVector(), builder);
          attr_value = BuildVhloArrayV1Attr(std::move(mlir_vector), builder);
        }

        if (!attr_name.empty() && attr_value != nullptr &&
            seen_attr_names.insert(attr_name).second) {
          composite_attribute_pairs.emplace_back(
              BuildVhloStringV1Attr(attr_name, builder), attr_value);
        }
      }
    }

    attributes.emplace_back(builder.getNamedAttr(
        "composite_attributes",
        BuildVhloDictionaryV1Attr(std::move(composite_attribute_pairs),
                                  builder)));
    return;
  }
  if (const auto* op = op_union.AsStablehloPadOptions()) {
    attributes.emplace_back(builder.getNamedAttr(
        "edge_padding_low",
        BuildVhloTensorV1Attr(
            {static_cast<int64_t>(op->edge_padding_low.size())},
            op->edge_padding_low, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "edge_padding_high",
        BuildVhloTensorV1Attr(
            {static_cast<int64_t>(op->edge_padding_high.size())},
            op->edge_padding_high, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "interior_padding",
        BuildVhloTensorV1Attr(
            {static_cast<int64_t>(op->interior_padding.size())},
            op->interior_padding, builder)));
    return;
  }
  if (const auto* op = op_union.AsStablehloDynamicSliceOptions()) {
    attributes.emplace_back(builder.getNamedAttr(
        "slice_sizes",
        BuildVhloTensorV1Attr({static_cast<int64_t>(op->slice_sizes.size())},
                              op->slice_sizes, builder)));
    return;
  }
  if (const auto* op = op_union.AsStablehloCompareOptions()) {
    if (auto direction = mlir::vhlo::symbolizeComparisonDirectionV1(
            op->comparison_direction)) {
      attributes.emplace_back(builder.getNamedAttr(
          "comparison_direction", mlir::vhlo::ComparisonDirectionV1Attr::get(
                                      builder.getContext(), *direction)));
    }
    if (auto compare_type =
            mlir::vhlo::symbolizeComparisonTypeV1(op->compare_type)) {
      attributes.emplace_back(builder.getNamedAttr(
          "compare_type", mlir::vhlo::ComparisonTypeV1Attr::get(
                              builder.getContext(), *compare_type)));
    }
    return;
  }
  if (const auto* op = op_union.AsStablehloIotaOptions()) {
    attributes.emplace_back(builder.getNamedAttr(
        "iota_dimension", BuildVhloIntV1Attr(op->iota_dimension, builder)));
    return;
  }
  if (const auto* op = op_union.AsStablehloReduceOptions()) {
    attributes.emplace_back(builder.getNamedAttr(
        "dimensions",
        BuildVhloTensorV1Attr({static_cast<int64_t>(op->dimensions.size())},
                              op->dimensions, builder)));
    return;
  }
  if (const auto* op = op_union.AsStablehloReduceWindowOptions()) {
    if (!op->window_dimensions.empty()) {
      attributes.emplace_back(builder.getNamedAttr(
          "window_dimensions",
          BuildVhloTensorV1Attr(
              {static_cast<int64_t>(op->window_dimensions.size())},
              op->window_dimensions, builder)));
    }
    if (!op->window_strides.empty()) {
      attributes.emplace_back(builder.getNamedAttr(
          "window_strides",
          BuildVhloTensorV1Attr(
              {static_cast<int64_t>(op->window_strides.size())},
              op->window_strides, builder)));
    }
    if (!op->base_dilations.empty()) {
      attributes.emplace_back(builder.getNamedAttr(
          "base_dilations",
          BuildVhloTensorV1Attr(
              {static_cast<int64_t>(op->base_dilations.size())},
              op->base_dilations, builder)));
    }
    if (!op->window_dilations.empty()) {
      attributes.emplace_back(builder.getNamedAttr(
          "window_dilations",
          BuildVhloTensorV1Attr(
              {static_cast<int64_t>(op->window_dilations.size())},
              op->window_dilations, builder)));
    }
    if (!op->padding.empty() && op->padding.size() % 2 == 0) {
      attributes.emplace_back(builder.getNamedAttr(
          "padding", BuildVhloTensorV1Attr(
                         {static_cast<int64_t>(op->padding.size()) / 2, 2},
                         op->padding, builder)));
    }
    return;
  }
  if (const auto* op = op_union.AsStablehloDotGeneralOptions()) {
    attributes.emplace_back(builder.getNamedAttr(
        "lhs_batching_dimensions",
        BuildVhloTensorV1Attr(
            {static_cast<int64_t>(op->lhs_batching_dimensions.size())},
            op->lhs_batching_dimensions, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "rhs_batching_dimensions",
        BuildVhloTensorV1Attr(
            {static_cast<int64_t>(op->rhs_batching_dimensions.size())},
            op->rhs_batching_dimensions, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "lhs_contracting_dimensions",
        BuildVhloTensorV1Attr(
            {static_cast<int64_t>(op->lhs_contracting_dimensions.size())},
            op->lhs_contracting_dimensions, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "rhs_contracting_dimensions",
        BuildVhloTensorV1Attr(
            {static_cast<int64_t>(op->rhs_contracting_dimensions.size())},
            op->rhs_contracting_dimensions, builder)));
    if (mlir::Attribute precision_config =
            BuildVhloPrecisionConfigV1Attr(op->precision_config, builder)) {
      attributes.emplace_back(
          builder.getNamedAttr("precision_config", precision_config));
    }
    return;
  }
  if (const auto* op = op_union.AsStablehloSortOptions()) {
    attributes.emplace_back(builder.getNamedAttr(
        "dimension", BuildVhloIntV1Attr(op->dimension, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "is_stable",
        mlir::vhlo::BooleanV1Attr::get(builder.getContext(), op->is_stable)));
    return;
  }
  if (const auto* op = op_union.AsStablehloScatterOptions()) {
    attributes.emplace_back(builder.getNamedAttr(
        "update_window_dims",
        BuildVhloTensorV1Attr(
            {static_cast<int64_t>(op->update_window_dims.size())},
            op->update_window_dims, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "inserted_window_dims",
        BuildVhloTensorV1Attr(
            {static_cast<int64_t>(op->inserted_window_dims.size())},
            op->inserted_window_dims, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "scatter_dims_to_operand_dims",
        BuildVhloTensorV1Attr(
            {static_cast<int64_t>(op->scatter_dims_to_operand_dims.size())},
            op->scatter_dims_to_operand_dims, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "unique_indices", mlir::vhlo::BooleanV1Attr::get(builder.getContext(),
                                                         op->unique_indices)));
    attributes.emplace_back(builder.getNamedAttr(
        "indices_are_sorted",
        mlir::vhlo::BooleanV1Attr::get(builder.getContext(),
                                       op->indices_are_sorted)));
    attributes.emplace_back(builder.getNamedAttr(
        "index_vector_dim", BuildVhloIntV1Attr(op->index_vector_dim, builder)));
    return;
  }
  if (const auto* op = op_union.AsStablehloGatherOptions()) {
    attributes.emplace_back(builder.getNamedAttr(
        "slice_sizes",
        BuildVhloTensorV1Attr({static_cast<int64_t>(op->slice_sizes.size())},
                              op->slice_sizes, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "collapsed_slice_dims",
        BuildVhloTensorV1Attr(
            {static_cast<int64_t>(op->collapsed_slice_dims.size())},
            op->collapsed_slice_dims, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "start_index_map",
        BuildVhloTensorV1Attr(
            {static_cast<int64_t>(op->start_index_map.size())},
            op->start_index_map, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "index_vector_dim", BuildVhloIntV1Attr(op->index_vector_dim, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "offset_dims",
        BuildVhloTensorV1Attr({static_cast<int64_t>(op->offset_dims.size())},
                              op->offset_dims, builder)));
    attributes.emplace_back(builder.getNamedAttr(
        "indices_are_sorted",
        mlir::vhlo::BooleanV1Attr::get(builder.getContext(),
                                       op->indices_are_sorted)));
    return;
  }
  if (const auto* op = op_union.AsStablehloTransposeOptions()) {
    if (!op->permutation.empty()) {
      attributes.emplace_back(builder.getNamedAttr(
          "permutation",
          BuildVhloTensorV1Attr({static_cast<int64_t>(op->permutation.size())},
                                op->permutation, builder)));
    }
    return;
  }
  if (const auto* op = op_union.AsStablehloRngBitGeneratorOptions()) {
    mlir::vhlo::RngAlgorithmV1 algorithm;
    switch (op->algorithm) {
      case tflite::RngAlgorithm_THREEFRY:
        algorithm = mlir::vhlo::RngAlgorithmV1::THREE_FRY;
        break;
      case tflite::RngAlgorithm_PHILOX:
        algorithm = mlir::vhlo::RngAlgorithmV1::PHILOX;
        break;
      case tflite::RngAlgorithm_DEFAULT:
      default:
        algorithm = mlir::vhlo::RngAlgorithmV1::DEFAULT;
        break;
    }
    auto attr =
        mlir::vhlo::RngAlgorithmV1Attr::get(builder.getContext(), algorithm);
    attributes.emplace_back(builder.getNamedAttr("rng_algorithm", attr));
    return;
  }
}

// Pull in FlatBuffer option readers for TFLite generated using TableGen
#include "tensorflow/compiler/mlir/lite/operator_readers.inc"
