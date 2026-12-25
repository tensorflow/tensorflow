/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/compiler/mlir/tensorflow/utils/mangling_util.h"

#include <cstring>
#include <string>

#include "absl/log/log.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "tensorflow/compiler/mlir/tensorflow/utils/parse_text_proto.h"
#include "tensorflow/core/framework/tensor.pb.h"
#include "tensorflow/core/framework/tensor_shape.pb.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/ir/importexport/mangling.h"
#include "tensorflow/core/lib/core/errors.h"
#include "tensorflow/core/platform/byte_order.h"
#include "tensorflow/core/platform/protobuf.h"
#include "tensorflow/core/util/tensor_bundle/byte_swap_tensor.h"

namespace tensorflow {
namespace mangling_util {
namespace {

using ::mlir::tfg::mangling_util::PrintShortTextProto;

const char kAttributePrefix[] = "tf.";
const char kDataTypePrefix[] = "tfdtype$";
const char kTensorShapePrefix[] = "tfshape$";
const char kTensorPrefix[] = "tftensor$";

// `tensor_content` of a mangled TensorProto (e.g. the payload of
// #tf_type<tensor_proto : "...">) is always stored in little-endian byte
// order, so that MLIR text and bytecode containing such attributes mean the
// same thing on every host. In memory, TensorProto::tensor_content follows the
// TensorFlow convention of host byte order, so on big-endian hosts the bytes
// are swapped when mangling and demangling. On little-endian hosts this is a
// no-op.
bool NeedsByteSwap(const TensorProto& tensor) {
  return !port::kLittleEndian && !tensor.tensor_content().empty() &&
         IsByteSwappable(tensor.dtype());
}

}  // namespace

std::string MangleAttributeName(absl::string_view str) {
  return absl::StrCat(kAttributePrefix, str);
}

bool IsMangledAttributeName(absl::string_view str) {
  return absl::StartsWith(str, kAttributePrefix);
}

absl::string_view DemangleAttributeName(absl::string_view str) {
  DCHECK(IsMangledAttributeName(str));
  return str.substr(std::strlen(kAttributePrefix));
}

MangledKind GetMangledKind(absl::string_view str) {
  if (absl::StartsWith(str, kDataTypePrefix)) {
    return MangledKind::kDataType;
  } else if (absl::StartsWith(str, kTensorShapePrefix)) {
    return MangledKind::kTensorShape;
  } else if (absl::StartsWith(str, kTensorPrefix)) {
    return MangledKind::kTensor;
  } else {
    return MangledKind::kUnknown;
  }
}

std::string MangleShape(const TensorShapeProto& shape) {
  return absl::StrCat(kTensorShapePrefix, PrintShortTextProto(shape));
}

absl::Status DemangleShape(absl::string_view str, TensorShapeProto* proto) {
  return ParseTextProto(str, kTensorShapePrefix, proto);
}

std::string MangleTensor(const TensorProto& tensor) {
  if (NeedsByteSwap(tensor)) {
    TensorProto little_endian_tensor = tensor;
    absl::Status status = ByteSwapTensorProto(&little_endian_tensor);
    if (status.ok()) {
      return absl::StrCat(kTensorPrefix,
                          PrintShortTextProto(little_endian_tensor));
    }
    LOG(ERROR) << "Failed to byte-swap TensorProto to little-endian: "
               << status;
  }
  return absl::StrCat(kTensorPrefix, PrintShortTextProto(tensor));
}

absl::Status DemangleTensor(absl::string_view str, TensorProto* proto) {
  TF_RETURN_IF_ERROR(ParseTextProto(str, kTensorPrefix, proto));
  if (NeedsByteSwap(*proto)) {
    TF_RETURN_IF_ERROR(ByteSwapTensorProto(proto));
  }
  return absl::OkStatus();
}

std::string MangleDataType(const DataType& dtype) {
  return absl::StrCat(kDataTypePrefix, DataType_Name(dtype));
}

absl::Status DemangleDataType(absl::string_view str, DataType* proto) {
  absl::string_view pbtxt;
  TF_RETURN_IF_ERROR(ConsumePrefix(str, kDataTypePrefix, &pbtxt));
  if (!DataType_Parse(pbtxt, proto)) {
    return absl::FailedPreconditionError(
        "Could not parse TFDataType mangled proto");
  }
  return absl::OkStatus();
}

}  // namespace mangling_util
}  // namespace tensorflow
