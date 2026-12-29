/* Copyright 2018 The TensorFlow Authors. All Rights Reserved.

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

// DecodeProto is a TensorFlow op which extracts arbitrary fields from protos
// serialized as strings.
//
// See docs in ../ops/decode_proto_op.cc.
//
// This implementation reads the serialized format using a handful of calls from
// the WireFormatLite API used by generated proto code. WireFormatLite is marked
// as an "internal" proto API but is widely used in practice and highly unlikely
// to change. This will be much faster than the previous implementation based on
// constructing a temporary dynamic message in memory and using the proto
// reflection api to read it. It can be used with any proto whose descriptors
// are available at runtime but should be competitive in speed with approaches
// that compile in the proto definitions.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "Eigen/Core"  // from @eigen_archive
#include "absl/base/optimization.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "absl/types/variant.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/tensor_types.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/lib/core/errors.h"
#include "tensorflow/core/platform/logging.h"
#include "tensorflow/core/platform/protobuf.h"
#include "tensorflow/core/platform/tstring.h"
#include "tensorflow/core/util/overflow.h"
#include "tensorflow/core/util/proto/decode.h"
#include "tensorflow/core/util/proto/descriptors.h"
#include "tensorflow/core/util/proto/proto_utils.h"

namespace tensorflow {
namespace {

using ::tensorflow::protobuf::Descriptor;
using ::tensorflow::protobuf::DescriptorPool;
using ::tensorflow::protobuf::DynamicMessageFactory;
using ::tensorflow::protobuf::FieldDescriptor;
using ::tensorflow::protobuf::Message;
using ::tensorflow::protobuf::TextFormat;
using ::tensorflow::protobuf::internal::WireFormatLite;
using ::tensorflow::protobuf::io::CodedInputStream;

const bool kFailOnDecodeError = true;

// Used to store the default value of a protocol message field, casted to the
// type of the output tensor.
struct DefaultValue {
  DataType dtype = DataType::DT_INVALID;
  std::variant<bool,      // DT_BOOL
               double,    // DT_DOUBLE
               float,     // DT_FLOAT
               int8_t,    // DT_INT8
               int32_t,   // DT_INT32
               int64_t,   // DT_INT64
               tstring,   // DT_STRING
               uint8_t,   // DT_UINT8
               uint32_t,  // DT_UINT32
               uint64_t>  // DT_UINT64
      value;
};

// Initializes a DefaultValue object.  This generic template handles numeric
// types and strings are handled by a template specialization below.
//
// Args:
//   dtype: the type of the output tensor
//   value: the default value as obtained from the FieldDescriptor
//   result: the object to initialize
template <typename T>
absl::Status InitDefaultValue(DataType dtype, const T value,
                              DefaultValue* result) {
  result->dtype = dtype;
  switch (dtype) {
    case DT_BOOL:
      result->value = static_cast<bool>(value);
      break;
    case DT_DOUBLE:
      result->value = static_cast<double>(value);
      break;
    case DT_FLOAT:
      result->value = static_cast<float>(value);
      break;
    case DT_INT8:
      result->value = static_cast<int8_t>(value);
      break;
    case DT_INT32:
      result->value = static_cast<int32_t>(value);
      break;
    case DT_INT64:
      result->value = static_cast<int64_t>(value);
      break;
    case DT_UINT8:
      result->value = static_cast<uint8_t>(value);
      break;
    case DT_UINT32:
      result->value = static_cast<uint32_t>(value);
      break;
    case DT_UINT64:
      result->value = static_cast<uint64_t>(value);
      break;
    default:
      // We should never get here, given the type checking that occurs earlier.
      return absl::InternalError(
          absl::StrCat("Cannot initialize default value for unsupported type: ",
                       DataTypeString(dtype)));
  }
  return absl::OkStatus();
}

template <>
absl::Status InitDefaultValue(DataType dtype, const tstring value,
                              DefaultValue* result) {
  // These are sanity checks that should never trigger given the code that
  // leads here.
  if (TF_PREDICT_FALSE(dtype != DT_STRING)) {
    return absl::InvalidArgumentError(
        "Cannot cast field to anything but DT_STRING");
  }
  result->dtype = DT_STRING;
  result->value = value;
  return absl::OkStatus();
}

// Initializes a default value from the output data type and the field
// descriptor.
absl::Status InitDefaultValueFromFieldDescriptor(
    DataType dtype, const FieldDescriptor* field_desc, DefaultValue* result) {
  switch (field_desc->type()) {
    case WireFormatLite::TYPE_DOUBLE:
      return InitDefaultValue(dtype, field_desc->default_value_double(),
                              result);
    case WireFormatLite::TYPE_FLOAT:
      return InitDefaultValue(dtype, field_desc->default_value_float(), result);
    case WireFormatLite::TYPE_INT64:
    case WireFormatLite::TYPE_SINT64:
    case WireFormatLite::TYPE_SFIXED64:
      return InitDefaultValue(dtype, field_desc->default_value_int64(), result);
    case WireFormatLite::TYPE_FIXED64:
    case WireFormatLite::TYPE_UINT64:
      return InitDefaultValue(dtype, field_desc->default_value_uint64(),
                              result);
    case WireFormatLite::TYPE_INT32:
    case WireFormatLite::TYPE_SINT32:
    case WireFormatLite::TYPE_SFIXED32:
      return InitDefaultValue(dtype, field_desc->default_value_int32(), result);
    case WireFormatLite::TYPE_FIXED32:
    case WireFormatLite::TYPE_UINT32:
      return InitDefaultValue(dtype, field_desc->default_value_uint32(),
                              result);
    case WireFormatLite::TYPE_BOOL:
      return InitDefaultValue(dtype, field_desc->default_value_bool(), result);
    case WireFormatLite::TYPE_ENUM:
      return InitDefaultValue(dtype, field_desc->default_value_enum()->number(),
                              result);
    case WireFormatLite::TYPE_BYTES:
    case WireFormatLite::TYPE_STRING:
      // Storing default string values by reference should be OK for typical
      // code-generated protocol messages.  It is possible in principle to
      // register a message descriptor on the fly, and these references may not
      // be stable if that descriptor has a weird implementation.
      return InitDefaultValue(
          dtype, tstring().assign_as_view(field_desc->default_value_string()),
          result);
    case WireFormatLite::TYPE_GROUP:
    case WireFormatLite::TYPE_MESSAGE:
      return InitDefaultValue(dtype, tstring(), result);
      // default: intentionally omitted in order to enable static checking.
  }
  return absl::OkStatus();
}

// A FieldInfo holds a handful of information from the FieldDescriptor
// and user attributes.
struct FieldInfo {
  FieldInfo(const FieldDescriptor* field_desc, int user_index,
            DefaultValue def_value)
      : output_index(user_index), default_value(def_value) {
    // Without this intermediate data structure, the profile had hotspots
    // calling methods of FieldDescriptor.
    number = field_desc->number();

    // The wire format library defines the same constants used in
    // descriptor.proto. This static_cast is safe because they are guaranteed to
    // stay in sync. We need the field type from the FieldDescriptor here
    // because the wire format doesn't tell us anything about what happens
    // inside a packed repeated field: there is enough information in the wire
    // format to skip the whole field but not enough to know how to parse what's
    // inside. For that we go to the schema.
    type = static_cast<WireFormatLite::FieldType>(field_desc->type());
    is_repeated = field_desc->is_repeated();
  }

  // Disable copy and move.
  FieldInfo(const FieldInfo&) = delete;
  FieldInfo& operator=(const FieldInfo&) = delete;

  // Internally we sort field descriptors by wire number for fast lookup. In
  // general this is different from the order given by the user. Output_index
  // gives the index into the field_names and output_types attributes and into
  // the output tensor list.
  int output_index = -1;

  // This is a cache of the relevant fields from `FieldDescriptorProto`. This
  // was added after noticing that FieldDescriptor->type() was using 6% of the
  // cpu profile.
  WireFormatLite::FieldType type;
  int number;
  bool is_repeated;
  DefaultValue default_value;
};

// A CountCollector counts sizes of repeated and optional fields in a proto.
//
// Each field is tracked by a single CountCollector instance. The instance
// manages a single count, which is stored as a pointer (it is intended to be a
// reference to the `sizes` output which is being filled in). The pointer is
// passed in at initialization.
//
// Counting is done as a separate pass in order to allocate output tensors all
// at once. This allows the TensorFlow runtime to optimize allocation for the
// consumer, while removing the need for copying inside this op. After this
// pass, the DenseCollector class (below) gathers the data: it is more complex
// and provides better motivation for the API here.
class CountCollector {
 public:
  CountCollector() = delete;

  // The count may be stored inside an Eigen Tensor to eliminate copying.
  explicit CountCollector(int32_t* count) : count_ptr_(count) {}

  // Reads (in this case counts) a single value.
  absl::Status ReadValue(CodedInputStream* input, const FieldInfo& field) {
    // Only repeated fields can have count > 1.
    if (*count_ptr_ == 0 || field.is_repeated) {
      (*count_ptr_)++;
    }
    // We expect a wire type based on the schema field_type, to allow a little
    // more checking.
    if (!SkipValue(input, field)) {
      return absl::DataLossError(
          "ReadValue: Failed skipping field when counting");
    }
    return absl::OkStatus();
  }

  // Reads (in this case counts) a length-delimited list of values.
  absl::Status ReadPackedValues(CodedInputStream* input, const FieldInfo& field,
                                int buf_size) {
    if (buf_size == 0) {
      return absl::OkStatus();
    }

    const void* tmpbuf;
    int available;

    input->GetDirectBufferPointerInline(&tmpbuf, &available);
    // The stream is backed by the tensor, so the view remains valid after Skip.
    if (buf_size < 0 || buf_size > available || !input->Skip(buf_size)) {
      return absl::DataLossError(
          "ReadPackedValues: Skipping packed field failed");
    }
    const auto bytes =
        absl::MakeConstSpan(static_cast<const uint8_t*>(tmpbuf), buf_size);

    // Dispatch to the appropriately typed field reader based on the schema
    // type.
    absl::Status st;
    switch (field.type) {
      case WireFormatLite::TYPE_DOUBLE:
        st = CountPackedFixed<double>(bytes.size());
        break;
      case WireFormatLite::TYPE_FLOAT:
        st = CountPackedFixed<float>(bytes.size());
        break;
      case WireFormatLite::TYPE_INT64:
        st = CountPackedVarint(bytes);
        break;
      case WireFormatLite::TYPE_UINT64:
        st = CountPackedVarint(bytes);
        break;
      case WireFormatLite::TYPE_INT32:
        st = CountPackedVarint(bytes);
        break;
      case WireFormatLite::TYPE_FIXED64:
        st = CountPackedFixed<uint64_t>(bytes.size());
        break;
      case WireFormatLite::TYPE_FIXED32:
        st = CountPackedFixed<uint32_t>(bytes.size());
        break;
      case WireFormatLite::TYPE_BOOL:
        st = CountPackedVarint(bytes);
        break;
      case WireFormatLite::TYPE_STRING:
        st = absl::DataLossError("TYPE_STRING encountered as packed");
        break;
      case WireFormatLite::TYPE_GROUP:
        st = absl::DataLossError("TYPE_GROUP encountered as packed");
        break;
      case WireFormatLite::TYPE_MESSAGE:
        st = absl::DataLossError("TYPE_MESSAGE encountered as packed");
        break;
      case WireFormatLite::TYPE_BYTES:
        st = absl::DataLossError("TYPE_BYTES encountered as packed");
        break;
      case WireFormatLite::TYPE_UINT32:
        st = CountPackedVarint(bytes);
        break;
      case WireFormatLite::TYPE_ENUM:
        st = CountPackedVarint(bytes);
        break;
      case WireFormatLite::TYPE_SFIXED32:
        st = CountPackedFixed<int32_t>(bytes.size());
        break;
      case WireFormatLite::TYPE_SFIXED64:
        st = CountPackedFixed<int64_t>(bytes.size());
        break;
      case WireFormatLite::TYPE_SINT32:
        st = CountPackedVarint(bytes);
        break;
      case WireFormatLite::TYPE_SINT64:
        st = CountPackedVarint(bytes);
        break;
        // default: intentionally omitted in order to enable static checking.
    }
    if (!st.ok()) {
      return st;
    }

    if (!field.is_repeated && *count_ptr_ > 1) {
      *count_ptr_ = 1;
    }
    return absl::OkStatus();
  }

 private:
  // Skips a length-delimited value.
  static bool SkipBytes(CodedInputStream* input) {
    int length;
    if (!input->ReadVarintSizeAsInt(&length)) {
      return false;
    }
    return input->Skip(length);
  }

  absl::Status CountPackedVarint(absl::Span<const uint8_t> bytes) {
    if (bytes.empty()) return absl::OkStatus();

    // The last byte in a valid encoded varint is guaranteed to have the high
    // bit unset. We rely on this property to prevent ReadVarint64FromArray from
    // going out of bounds, so validate the end of the buf before scanning
    // anything.
    if (bytes.back() & 0x80) {
      return absl::DataLossError("Corrupt packed varint");
    }

    // Now we can trust ReadVarint64FromArray to stay in bounds.
    const uint8_t* const bound = bytes.data() + bytes.size();
    const uint8_t* buf = bytes.data();
    int32_t count = 0;
    for (; buf < bound; ++count) {
      uint64_t temp;
      bool ok;
      buf = internal::ReadVarint64FromArray(buf, &ok, &temp);
      if (!ok) {
        return absl::DataLossError("Corrupt packed varint");
      }
    }

    return AddPackedCount(count);
  }

  // Counts the number of fixed-size values in a packed field. This can be done
  // without actually parsing anything.
  template <typename T>
  absl::Status CountPackedFixed(size_t len) {
    if (len % sizeof(T) != 0) {
      return absl::DataLossError(absl::StrCat(
          "Illegal data length for packed fixed-size type: ", len));
    }
    return AddPackedCount(len / sizeof(T));
  }

  absl::Status AddPackedCount(size_t added) {
    const int32_t remaining = std::numeric_limits<int32_t>::max() - *count_ptr_;
    if (ABSL_PREDICT_FALSE(added > static_cast<size_t>(remaining))) {
      return absl::DataLossError("Field repeat count exceeds int32 range");
    }
    *count_ptr_ += static_cast<int32_t>(added);
    return absl::OkStatus();
  }

  // Skips a single value in the input stream. Dispatches to the appropriately
  // typed field skipper based on the schema type tag. This is not as permissive
  // as just handling the wire type.
  static bool SkipValue(CodedInputStream* input, const FieldInfo& field) {
    uint32_t tmp32;
    protobuf_uint64 tmp64;
    switch (field.type) {
      case WireFormatLite::TYPE_DOUBLE:
        return input->ReadLittleEndian64(&tmp64);
      case WireFormatLite::TYPE_FLOAT:
        return input->ReadLittleEndian32(&tmp32);
      case WireFormatLite::TYPE_INT64:
        return input->ReadVarint64(&tmp64);
      case WireFormatLite::TYPE_UINT64:
        return input->ReadVarint64(&tmp64);
      case WireFormatLite::TYPE_INT32:
        return input->ReadVarint32(&tmp32);
      case WireFormatLite::TYPE_FIXED64:
        return input->ReadLittleEndian64(&tmp64);
      case WireFormatLite::TYPE_FIXED32:
        return input->ReadLittleEndian32(&tmp32);
      case WireFormatLite::TYPE_BOOL:
        return input->ReadVarint32(&tmp32);
      case WireFormatLite::TYPE_STRING:
        return SkipBytes(input);
      case WireFormatLite::TYPE_GROUP:
        return WireFormatLite::SkipField(
            input, WireFormatLite::MakeTag(
                       field.number, WireFormatLite::WIRETYPE_START_GROUP));
      case WireFormatLite::TYPE_MESSAGE:
        return SkipBytes(input);
      case WireFormatLite::TYPE_BYTES:
        return SkipBytes(input);
      case WireFormatLite::TYPE_UINT32:
        return input->ReadVarint32(&tmp32);
      case WireFormatLite::TYPE_ENUM:
        return input->ReadVarint32(&tmp32);
      case WireFormatLite::TYPE_SFIXED32:
        return input->ReadLittleEndian32(&tmp32);
      case WireFormatLite::TYPE_SFIXED64:
        return input->ReadLittleEndian64(&tmp64);
      case WireFormatLite::TYPE_SINT32:
        return input->ReadVarint32(&tmp32);
      case WireFormatLite::TYPE_SINT64:
        return input->ReadVarint64(&tmp64);
        // default: intentionally omitted in order to enable static checking.
    }
  }

  int32_t* count_ptr_ = nullptr;
};

// A DenseCollector accumulates values from a proto into a tensor.
//
// There is an instance of DenseCollector for each field of each proto. The
// DenseCollector deserializes the value from the wire directly into the
// preallocated output Tensor.
//
// This class is named DenseCollector because in the future there should be a
// SparseCollector that accumulates field data into sparse tensors if the user
// requests it.
class DenseCollector {
 public:
  DenseCollector() = delete;

  // A DenseCollector applies to one field of a serialized message.
  // Note that default_value.dtype is the type of the output tensor.
  DenseCollector(uint8_t* datap, DefaultValue default_value,
                 int max_repeat_count)
      : datap_(datap),
        default_value_(default_value),
        max_repeat_count_(max_repeat_count) {}

  // Reads a value from the input stream and stores it.
  //
  // Always inlining gave a ~50% speedup on microbenchmarks at one point.
  // TODO(nix): try removing it to see if that still holds.
  // TODO(jsimsa): ABSL_ATTRIBUTE_ALWAYS_INLINE
  absl::Status ReadValue(CodedInputStream* input, const FieldInfo& field) {
    // For required and optional fields, we overwrite values[0] with
    // the latest one in the wire stream.
    // See https://developers.google.com/protocol-buffers/docs/encoding#optional
    // Only for repeated fields do we advance the next_repeat_index_ past 1.
    // TODO(nix): to handle oneof we must also zero out any previous values
    //  seen on the wire.
    int32_t index = 0;
    if (field.is_repeated) {
      index = next_repeat_index_;
    }
    if (index >= max_repeat_count_) {
      return absl::DataLossError(absl::StrCat(
          "ReadValue: Tried to write more entries than allowed.  Field tag: ",
          field.number, ", Max entries allowed: ", max_repeat_count_));
    }
    next_repeat_index_ = index + 1;

    return internal::ReadValue(input, field.type, field.number,
                               default_value_.dtype, index, datap_);
  }

  // Reads and stores a length-delimited list of values.
  absl::Status ReadPackedValues(CodedInputStream* input, const FieldInfo& field,
                                const int buf_size) {
    // An empty packed run holds no values (CountCollector counts none), so it
    // must not fail the bounds check below when the output is already full.
    if (buf_size == 0) {
      return absl::OkStatus();
    }

    const void* buf;
    int available;
    input->GetDirectBufferPointerInline(&buf, &available);
    // This is safe because the underlying storage for the CodedInputStream is
    // owned by the input tensor. If it were a Cord or file-backed stream this
    // pointer would go stale after the bytes were skipped.
    if (buf_size < 0 || buf_size > available || !input->Skip(buf_size)) {
      return absl::DataLossError(absl::StrCat(
          "ReadPackedValues: Skipping packed field failed.  Field tag: ",
          field.number));
    }

    // Setting stride=0 causes new values to overwrite old ones for
    // non-repeated fields, which always write at index 0 (as in ReadValue).
    const int stride = field.is_repeated ? 1 : 0;
    int32_t index = 0;
    if (field.is_repeated) {
      index = next_repeat_index_;
    }
    if (index >= max_repeat_count_) {
      return absl::DataLossError(absl::StrCat(
          "ReadPackedValues: Tried to write more entries than allowed.  "
          "Field tag: ",
          field.number, ", Max entries allowed: ", max_repeat_count_));
    }

    absl::Status status = internal::ReadPackedFromArray(
        buf, buf_size, field.type, field.number, default_value_.dtype, stride,
        max_repeat_count_, &index, datap_);
    // A non-repeated field ends at index 1 once it holds a value, and stays
    // filled when it later appears again (including as an empty packed run).
    next_repeat_index_ = std::max(next_repeat_index_, index);
    return status;
  }

  // Fills in any missing values in the output array with defaults. Dispatches
  // to the appropriately typed field default based on the runtime type tag.
  absl::Status FillWithDefaults() {
    switch (default_value_.dtype) {
      case DataType::DT_BOOL:
        return FillDefault(absl::get<bool>(default_value_.value));
      case DataType::DT_FLOAT:
        return FillDefault(absl::get<float>(default_value_.value));
      case DataType::DT_DOUBLE:
        return FillDefault(absl::get<double>(default_value_.value));
      case DataType::DT_INT8:
        return FillDefault(absl::get<int8_t>(default_value_.value));
      case DataType::DT_INT32:
        return FillDefault(absl::get<int32_t>(default_value_.value));
      case DataType::DT_INT64:
        return FillDefault(absl::get<int64_t>(default_value_.value));
      case DataType::DT_STRING:
        return FillDefault(absl::get<tstring>(default_value_.value));
      case DataType::DT_UINT8:
        return FillDefault(absl::get<uint8_t>(default_value_.value));
      case DataType::DT_UINT32:
        return FillDefault(absl::get<uint32_t>(default_value_.value));
      case DataType::DT_UINT64:
        return FillDefault(absl::get<uint64_t>(default_value_.value));
      default:
        // There are many tensorflow dtypes not handled here, but they
        // should not come up unless type casting is added to the Op.
        // Chaining with tf.cast() should do the right thing until then.
        return absl::DataLossError(
            absl::StrCat("Failed filling defaults for ",
                         DataTypeString(default_value_.dtype)));
    }
  }

 private:
  // Fills empty values in the dense representation with a default value. This
  // uses next_repeat_index_ which counts the number of parsed values for the
  // field.
  template <class T>
  absl::Status FillDefault(const T& default_value) {
    for (int i = next_repeat_index_; i < max_repeat_count_; i++) {
      reinterpret_cast<T*>(datap_)[i] = default_value;
    }
    return absl::OkStatus();
  }

  int32_t next_repeat_index_ = 0;

  // This is a pointer to data_[message_index_], which has room for
  // max_repeat_count_ values. We computed the max repeat size for each field in
  // CountCollector and use the same code to traverse it here, but every write
  // is still checked against max_repeat_count_ so that a disagreement between
  // the two passes is reported as an error instead of writing out of bounds.
  void* const datap_ = nullptr;

  const DefaultValue default_value_;
  const int max_repeat_count_ = 0;
};

class DecodeProtoOp : public OpKernel {
 public:
  explicit DecodeProtoOp(OpKernelConstruction* context) : OpKernel(context) {
    std::string descriptor_source;
    OP_REQUIRES_OK(context,
                   context->GetAttr("descriptor_source", &descriptor_source));

    // We always get back a desc_pool, but we may not own it. If we own it,
    // owned_desc_pool_ will be filled in.
    DescriptorPool const* desc_pool;
    OP_REQUIRES_OK(context, GetDescriptorPool(context->env(), descriptor_source,
                                              &desc_pool, &owned_desc_pool_));

    std::string message_type;
    OP_REQUIRES_OK(context, context->GetAttr("message_type", &message_type));

    const Descriptor* message_desc =
        desc_pool->FindMessageTypeByName(message_type);
    OP_REQUIRES(context, message_desc != nullptr,
                absl::InvalidArgumentError(absl::StrCat(
                    "No descriptor found for message type ", message_type)));

    std::vector<std::string> field_names;
    OP_REQUIRES_OK(context, context->GetAttr("field_names", &field_names));
    std::vector<DataType> output_types;
    OP_REQUIRES_OK(context, context->GetAttr("output_types", &output_types));
    OP_REQUIRES(context, field_names.size() == output_types.size(),
                absl::InvalidArgumentError(
                    "field_names and output_types attributes must "
                    "have the same length"));

    // Gather the field descriptors and check that requested output types match.
    OP_REQUIRES(context, field_names.size() < std::numeric_limits<int>::max(),
                absl::InvalidArgumentError("Too many DecodeProto fields"));
    int field_index = 0;
    std::vector<const FieldDescriptor*> field_descs;
    std::vector<const FieldDescriptor*> exts;
    absl::flat_hash_map<std::string, const FieldDescriptor*> ext_name_to_field;
    std::vector<const FieldDescriptor*>::iterator ext_it = exts.begin();
    for (const std::string& name : field_names) {
      auto fd = message_desc->FindFieldByName(name);
      if (fd == nullptr) {
        // If field can't be found in original message, try to find a matching
        // extension (by its full_name). First check a hashmap for a matching
        // extension, and if not found, then iterate through available
        // extensions to find a match (updating the hashmap while iterating.)
        auto lookup_result = ext_name_to_field.find(name);
        if (lookup_result != ext_name_to_field.end()) {
          fd = lookup_result->second;
        } else {
          if (ext_it == exts.begin()) {
            desc_pool->FindAllExtensions(message_desc, &exts);
            ext_it = exts.begin();
          }
          while (ext_it != exts.end()) {
            auto ext_name = (*ext_it)->full_name();
            auto ext_field = *ext_it;
            ++ext_it;

            ext_name_to_field.try_emplace(ext_name, ext_field);
            if (ext_name == name) {
              fd = ext_field;
              break;
            }
          }
        }
      }
      OP_REQUIRES(
          context, fd != nullptr,
          absl::InvalidArgumentError(absl::StrCat(
              "Unknown field: ", name, " in message type ", message_type)));
      OP_REQUIRES(
          context,
          proto_utils::IsCompatibleType(fd->type(), output_types[field_index]),
          // Many TensorFlow types don't have corresponding proto types and the
          // user will get an error if they are requested. It would be nice to
          // allow conversions here, but tf.cast already exists so we don't
          // duplicate the functionality.
          absl::InvalidArgumentError(
              absl::StrCat("Unexpected output type for ", fd->full_name(), ": ",
                           fd->cpp_type_name(), " to ",
                           DataType_Name(output_types[field_index]))));

      field_index++;
      field_descs.push_back(fd);
    }

    // Internally we want the field_descs sorted by their number on the wire.
    // But the output tensors are allocated in the order given by the caller.
    // Build a mapping i->j, where field_descs[i] corresponds to outputs[j].
    std::vector<int> output_indices;
    output_indices.reserve(field_names.size());
    for (int i = 0; i < field_names.size(); i++) {
      output_indices.push_back(i);
    }
    std::sort(output_indices.begin(), output_indices.end(),
              [field_descs](int a, int b) {
                return field_descs[a]->number() < field_descs[b]->number();
              });

    // Now store the fields in sorted order.
    for (int i = 0; i < field_names.size(); i++) {
      const int output_index = output_indices[i];
      const DataType dtype = output_types[output_index];
      const FieldDescriptor* field_descriptor = field_descs[output_index];
      DefaultValue default_value;
      OP_REQUIRES_OK(context, InitDefaultValueFromFieldDescriptor(
                                  dtype, field_descriptor, &default_value));
      fields_.push_back(std::make_unique<FieldInfo>(
          field_descriptor, output_index, default_value));
    }

    message_prototype_ = message_factory_.GetPrototype(message_desc);
    OP_REQUIRES(
        context, message_prototype_ != nullptr,
        absl::InvalidArgumentError(absl::StrCat(
            "Couldn't get prototype message: ", message_desc->full_name())));
    std::string format;
    OP_REQUIRES_OK(context, context->GetAttr("message_format", &format));
    OP_REQUIRES(
        context, format == "binary" || format == "text",
        absl::InvalidArgumentError("format must be one of binary or text"));
    is_binary_ = format == "binary";

    // Enable the initial protobuf sanitizer, which is much more expensive than
    // the decoder.
    // TODO(nix): Remove this once the fast decoder has passed security review.
    OP_REQUIRES_OK(context, context->GetAttr("sanitize", &sanitize_));
  }

  void Compute(OpKernelContext* ctx) override {
    const Tensor& buf_tensor = ctx->input(0);
    const int64_t message_count = buf_tensor.NumElements();
    OP_REQUIRES(ctx, message_count >= 1,
                absl::InvalidArgumentError(
                    "Bufs argument must contain at least one value"));

    const int field_count = static_cast<int>(fields_.size());

    // Save the argument shape for later, then flatten the input Tensor since we
    // are working componentwise. We will restore the same shape in the returned
    // Tensor.
    const TensorShape& shape_prefix = buf_tensor.shape();

    TensorShape sizes_shape = shape_prefix;
    OP_REQUIRES_OK(ctx, sizes_shape.AddDimWithStatus(field_count));
    Tensor* sizes_tensor = nullptr;
    OP_REQUIRES_OK(ctx, ctx->allocate_output(0, sizes_shape, &sizes_tensor));

    // This is used to allocate binary bufs if used. It serves only to define
    // memory ownership.
    std::vector<tstring> tmp_binary_bufs(message_count);

    // These are the actual buffers to use, which may be in tmp_binary_bufs
    // or may be pointers into the buf_tensor. Either way they are not owned
    // here.
    std::vector<const tstring*> bufs;
    bufs.reserve(message_count);

    if (is_binary_ && !sanitize_) {
      // Fast path.
      for (int64_t mi = 0; mi < message_count; ++mi) {
        const tstring* buf = &buf_tensor.flat<tstring>()(mi);
        bufs.push_back(buf);
      }
    } else {
      // We will have to allocate a copy, either to convert from text to binary
      // or to sanitize a binary proto.
      for (int64_t mi = 0; mi < message_count; ++mi) {
        OP_REQUIRES_OK(ctx, ReserializeMessage(buf_tensor.flat<tstring>()(mi),
                                               &tmp_binary_bufs[mi]));
        bufs.push_back(&tmp_binary_bufs[mi]);
      }
    }

    // Walk through all the strings in the input tensor, counting the number of
    // fields in each. We can't allocate our actual output Tensor until we know
    // the maximum repeat count, so we do a first pass through the serialized
    // proto just counting fields. We always allocate at least one value so that
    // optional fields are populated with default values - this avoids a TF
    // conditional when handling the output data. The caller can distinguish
    // between real data and defaults using the repeat count matrix that is
    // returned by decode_proto.
    std::vector<int32_t> max_sizes(field_count, 1);
    for (int64_t mi = 0; mi < message_count; ++mi) {
      // Both passes use int-sized, array-backed CodedInputStreams.
      OP_REQUIRES(ctx, bufs[mi]->size() <= std::numeric_limits<int>::max(),
                  absl::InvalidArgumentError(
                      "Serialized message too large for protobuf"));
      OP_REQUIRES_OK(ctx, CountFields(mi, *bufs[mi], sizes_tensor, &max_sizes));
    }

    // Allocate the output tensors now that we've seen the max size.
    // TODO(nix): Use allocate_output_or_forward_input for the largest
    //   output tensor. This can avoid one large allocation by re-using
    //   the memory of the input tensor.
    std::vector<Tensor*> outputs(field_count);
    for (int fi = 0; fi < field_count; ++fi) {
      TensorShape out_shape = shape_prefix;
      OP_REQUIRES_OK(ctx, out_shape.AddDimWithStatus(max_sizes[fi]));

      // Surprisingly we don't specify the types from the output_types
      // attribute: that is done for us based on the Op declaration:
      //  REGISTER_OP(...)
      //    .Attr("output_types: list(type) >= 0")
      //    .Output("values: output_types")
      OP_REQUIRES_OK(ctx, ctx->allocate_output(fields_[fi]->output_index + 1,
                                               out_shape, &outputs[fi]));
    }

    // Make the second pass through the serialized proto, decoding into
    // preallocated tensors.
    OP_REQUIRES_OK(ctx, AccumulateFields(bufs, outputs));
  }

 private:
  // Copy a serialized message to binary, e.g. to handle text proto inputs.
  absl::Status ReserializeMessage(const tstring& buf, tstring* binary_buf) {
    std::unique_ptr<Message> message(message_prototype_->New());
    if (!message) return absl::DataLossError("Initializing message failed");

    if (is_binary_) {
      if (buf.size() > std::numeric_limits<int>::max() ||
          !message->ParseFromString(buf)) {
        return absl::DataLossError("Unable to parse binary protobuf");
      }
    } else if (buf.size() > std::numeric_limits<int>::max() ||
               !TextFormat::ParseFromString(buf, message.get())) {
      return absl::DataLossError("Unable to parse text protobuf");
    }

    if (message->ByteSizeLong() > std::numeric_limits<int>::max() ||
        !SerializeToTString(*message, binary_buf)) {
      return absl::DataLossError("Unable to reserialize text proto as binary");
    }
    return absl::OkStatus();
  }

  // Count the number of occurrences of each requested field in a message batch.
  absl::Status CountFields(int64_t message_index, const tstring& buf,
                           Tensor* sizes_tensor,
                           std::vector<int32_t>* max_sizes) {
    const int field_count = static_cast<int>(fields_.size());

    CodedInputStream input(reinterpret_cast<const uint8_t*>(buf.data()),
                           static_cast<int>(buf.size()));

    std::vector<int32_t> field_sizes(field_count, 0);
    std::vector<CountCollector> counters;
    counters.reserve(field_count);
    for (int i = 0; i < field_count; i++) {
      counters.emplace_back(&field_sizes[i]);
    }

    absl::Status st = Collect(&input, absl::MakeSpan(counters));
    if (st.ok() && !input.ConsumedEntireMessage()) {
      st = absl::DataLossError("CountFields: Failed to consume entire buffer");
    }
    if (kFailOnDecodeError) {
      TF_RETURN_IF_ERROR(st);
    }
    if (!st.ok()) {
      // This code suppresses the corrupt proto, treating it as empty
      // to avoid crashing the process.
      LOG(WARNING) << "Proto counting error for message type " << message_type_
                   << ": " << st;

      for (int fi = 0; fi < field_count; fi++) {
        field_sizes[fi] = 0;
      }
      return absl::OkStatus();
    }

    // Update the size tensor and max repeat size for each field.
    auto sizes = sizes_tensor->flat_inner_dims<int32_t>();
    for (int fi = 0; fi < field_count; fi++) {
      int32_t size = field_sizes[fi];
      sizes(message_index, fields_[fi]->output_index) = size;
      if ((*max_sizes)[fi] < size) {
        (*max_sizes)[fi] = size;
      }
    }
    return absl::OkStatus();
  }

  // Parse fields from a serialized message into preallocated tensors.
  absl::Status AccumulateFields(const std::vector<const tstring*>& bufs,
                                absl::Span<Tensor* const> outputs) {
    struct TensorInfo {
      absl::Status Init(Tensor* tensor) {
        const int64_t repeats = tensor->dim_size(tensor->dims() - 1);
        if (repeats > std::numeric_limits<int32_t>::max()) {
          return absl::InvalidArgumentError("Repeat count exceeds int32 range");
        }
        last_dim_size = static_cast<int32_t>(repeats);
        const DataType dtype = tensor->dtype();
        const int64_t element_size = dtype == DT_STRING
                                         ? static_cast<int64_t>(sizeof(tstring))
                                         : DataTypeSize(dtype);
        CHECK_GT(element_size, 0);
        stride = MultiplyWithoutOverflow(repeats, element_size);
        const int64_t bytes =
            MultiplyWithoutOverflow(tensor->NumElements(), element_size);
        if (stride < 0 || bytes < 0) {
          return absl::InvalidArgumentError(
              "DecodeProto output byte size overflow");
        }
        if (dtype == DT_STRING) {
          data = reinterpret_cast<uint8_t*>(tensor->flat<tstring>().data());
        } else {
          const int64_t flatshape[1] = {bytes};
          data = tensor->bit_casted_shaped<uint8_t, 1>(flatshape).data();
        }
        return absl::OkStatus();
      }

      int32_t last_dim_size;
      int64_t stride;
      uint8_t* data;
    };

    const int field_count = static_cast<int>(fields_.size());

    std::vector<TensorInfo> tensors(field_count);
    for (int fi = 0; fi < field_count; fi++) {
      TF_RETURN_IF_ERROR(tensors[fi].Init(outputs[fi]));
    }

    const int64_t message_count = bufs.size();
    for (int64_t message_index = 0; message_index < message_count;
         ++message_index) {
      const tstring& buf = *bufs[message_index];

      std::vector<DenseCollector> collectors;
      collectors.reserve(field_count);
      for (int output_index = 0; output_index < field_count; ++output_index) {
        const TensorInfo& info = tensors[output_index];
        const FieldInfo* field_info = fields_[output_index].get();
        DCHECK(field_info != nullptr);
        const DefaultValue default_value = field_info->default_value;
        collectors.emplace_back(info.data + message_index * info.stride,
                                default_value, info.last_dim_size);
      }

      // Fill in output tensors from the wire.
      CodedInputStream input(reinterpret_cast<const uint8_t*>(buf.data()),
                             static_cast<int>(buf.size()));
      absl::Status st = Collect(&input, absl::MakeSpan(collectors));
      if (st.ok() && !input.ConsumedEntireMessage()) {
        st = absl::DataLossError(
            "AccumulateFields: Failed to consume entire buffer");
      }
      if (kFailOnDecodeError) {
        TF_RETURN_IF_ERROR(st);
      }
      if (!st.ok()) {
        // This code suppresses the corrupt proto, treating it as empty
        // to avoid crashing training.
        LOG(WARNING) << "Proto counting error for message type "
                     << message_type_ << ": " << st;
      }

      // Fill the remainder of the dense outputs with default values.
      for (auto& collector : collectors) {
        TF_RETURN_IF_ERROR(collector.FillWithDefaults());
      }
    }
    return absl::OkStatus();
  }

  // Traverses a serialized protobuf, dispatching values to the collectors.
  template <class CollectorClass>
  absl::Status Collect(CodedInputStream* input,
                       absl::Span<CollectorClass> collectors) {
    // At the beginning of each loop, the last field number that was seen,
    // regardless of whether it was collected or not, or -1 if no field has
    // been seen before.
    int last_seen_field_number = -1;
    // The FieldInfo that is expected to be used next.
    // It was either used to collect the last seen field number, or if the
    // last seen field number was not in fields_, it is the next FieldInfo after
    // the last seen field number. At the beginning it is the first FieldInfo.
    auto expected_field_info_iter = fields_.begin();

    // The 'tag' variable should always be treated as tainted.
    for (uint32_t tag = input->ReadTag();
         tag != 0 && WireFormatLite::GetTagWireType(tag) !=
                         WireFormatLite::WIRETYPE_END_GROUP;
         tag = input->ReadTag()) {
      DCHECK(expected_field_info_iter == fields_.begin() ||
             last_seen_field_number >
                 (*(expected_field_info_iter - 1))->number);
      DCHECK(expected_field_info_iter == fields_.end() ||
             last_seen_field_number <= (*expected_field_info_iter)->number);

      // The field wire number.
      const int field_number = WireFormatLite::GetTagFieldNumber(tag);
      // The field info associated with the field wire number.
      const FieldInfo* field_info = nullptr;

      // fields_ are ordered by their field numbers. If the field numbers
      // on wire are also ordered (which is a convention), then we can
      // monotonically increment `expected_field_info_iter` as the field
      // numbers on wire get larger. If we detect any out-of-order
      // field number, we reset `expected_field_info_iter`, and expect that
      // future wire numbers are ordered. This algorithm is quadratic in the
      // worst case where field numbers on wire are in descending order, however
      // it works well in the case where two serialized protobufs are
      // concatenated together.
      if (field_number < last_seen_field_number) {
        expected_field_info_iter = fields_.begin();
      }

      // Advance expected_field_info_iter until
      // field_number <= expected_field_number.
      for (; expected_field_info_iter != fields_.end();
           ++expected_field_info_iter) {
        DCHECK(expected_field_info_iter == fields_.begin() ||
               field_number > (*(expected_field_info_iter - 1))->number);
        const FieldInfo* expected_field_info = expected_field_info_iter->get();
        if (field_number <= expected_field_info->number) {
          if (field_number == expected_field_info->number) {
            field_info = expected_field_info;
          }
          break;
        }
      }
      last_seen_field_number = field_number;
      if (!field_info) {
        // This DCHECK verifies that if we skip a field, we didn't want it.
        // In particular, field_builders is empty or the field_number is either:
        // before fields_.begin().number or  after (fields_.end() - 1).number or
        // in-between expected_field_info_iter and expected_field_info_iter - 1.
        DCHECK(fields_.empty() || (field_number < (*fields_.begin())->number) ||
               (field_number > (*(fields_.end() - 1))->number) ||
               (((*(expected_field_info_iter - 1))->number < field_number) &&
                (field_number < (*(expected_field_info_iter))->number)));
        // Unknown and unrequested fields are skipped.
        if (!WireFormatLite::SkipField(input, tag)) {
          return absl::DataLossError("Failed skipping unrequested field");
        }
        continue;
      }

      TF_RETURN_IF_ERROR(CollectField(
          *field_info, WireFormatLite::GetTagWireType(tag), input,
          &collectors[expected_field_info_iter - fields_.begin()]));
    }
    return absl::OkStatus();
  }

  // Collects values for a single field.
  template <class CollectorClass>
  absl::Status CollectField(const FieldInfo& field,
                            WireFormatLite::WireType wire_type,
                            CodedInputStream* input,
                            CollectorClass* collector) {
    // The wire format library defines the same constants used in
    // descriptor.proto. This static_cast is safe because they are guaranteed to
    // stay in sync.
    //
    // We need the field type from the FieldDescriptor here because the wire
    // format doesn't tell us anything about what happens inside a packed
    // repeated field: there is enough information in the wire format to skip
    // the whole field but not enough to know how to parse what's inside. For
    // that we go to the schema.
    WireFormatLite::WireType schema_wire_type =
        WireFormatLite::WireTypeForFieldType(field.type);

    // Handle packed repeated fields. SkipField would skip the whole
    // length-delimited blob without letting us count the values, so we have to
    // scan them ourselves.
    if (wire_type == WireFormatLite::WIRETYPE_LENGTH_DELIMITED &&
        schema_wire_type != WireFormatLite::WIRETYPE_LENGTH_DELIMITED) {
      // Handle packed repeated primitives.
      int length;
      if (!input->ReadVarintSizeAsInt(&length)) {
        return absl::DataLossError("CollectField: Failed reading packed size");
      }
      return collector->ReadPackedValues(input, field, length);
    }

    // Read ordinary values, including strings, bytes, and messages.
    if (wire_type != schema_wire_type) {
      if (!WireFormatLite::SkipField(
              input, WireFormatLite::MakeTag(field.number, wire_type))) {
        return absl::DataLossError(
            "CollectField: Failed skipping malformed field");
      }
      return absl::OkStatus();
    }
    return collector->ReadValue(input, field);
  }

  std::string message_type_;
  // Note that fields are sorted by increasing field number, which is not in
  // general the order given by the user-specified field_names and output_types
  // Op attributes.
  std::vector<std::unique_ptr<const FieldInfo>> fields_;

  // Owned_desc_pool_ is null when using descriptor_source=local.
  std::unique_ptr<DescriptorPool> owned_desc_pool_;
  DynamicMessageFactory message_factory_;
  const Message* message_prototype_;

  // True if decoding binary format, false if decoding text format.
  bool is_binary_;

  // True if the protos should be sanitized before parsing. Enables the initial
  // protobuf sanitizer, which is much more expensive than the decoder. The flag
  // defaults to true but can be set to false for trusted sources.
  //
  // TODO(nix): Flip the default to false when the fast decoder has passed
  // security review.
  bool sanitize_;

  DecodeProtoOp(const DecodeProtoOp&) = delete;
  void operator=(const DecodeProtoOp&) = delete;
};

REGISTER_KERNEL_BUILDER(Name("DecodeProtoV2").Device(DEVICE_CPU),
                        DecodeProtoOp);

}  // namespace
}  // namespace tensorflow
