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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "tensorflow/core/framework/common_shape_fns.h"
#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/op_requires.h"
#include "tensorflow/core/framework/shape_inference.h"
#include "tensorflow/core/platform/byte_order.h"

namespace tensorflow {
namespace {

// Byte-swaps a single kSize-byte element from src to dst. Safe for unaligned
// pointers, with fixed-width specializations for 2, 4, and 8 bytes.
template <size_t kSize>
inline void ByteSwapElement(const char* src, char* dst) {
  std::reverse_copy(src, src + kSize, dst);
}

template <>
inline void ByteSwapElement<2>(const char* src, char* dst) {
  uint16_t v;
  memcpy(&v, src, sizeof(v));
  v = static_cast<uint16_t>((v >> 8) | (v << 8));
  memcpy(dst, &v, sizeof(v));
}

template <>
inline void ByteSwapElement<4>(const char* src, char* dst) {
  uint32_t v;
  memcpy(&v, src, sizeof(v));
  v = ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
      ((v & 0x00FF0000u) >> 8) | ((v & 0xFF000000u) >> 24);
  memcpy(dst, &v, sizeof(v));
}

template <>
inline void ByteSwapElement<8>(const char* src, char* dst) {
  uint64_t v;
  memcpy(&v, src, sizeof(v));
  v = ((v & 0x00000000000000FFull) << 56) |
      ((v & 0x000000000000FF00ull) << 40) |
      ((v & 0x0000000000FF0000ull) << 24) | ((v & 0x00000000FF000000ull) << 8) |
      ((v & 0x000000FF00000000ull) >> 8) | ((v & 0x0000FF0000000000ull) >> 24) |
      ((v & 0x00FF000000000000ull) >> 40) | ((v & 0xFF00000000000000ull) >> 56);
  memcpy(dst, &v, sizeof(v));
}

}  // namespace

template <typename T>
class DecodePaddedRawOp : public OpKernel {
 public:
  explicit DecodePaddedRawOp(OpKernelConstruction* context)
      : OpKernel(context) {
    OP_REQUIRES_OK(context, context->GetAttr("out_type", &out_type_));

    const bool host_is_little_endian = port::kLittleEndian;
    bool data_is_little_endian;
    OP_REQUIRES_OK(context,
                   context->GetAttr("little_endian", &data_is_little_endian));
    convert_data_endianness_ = host_is_little_endian != data_is_little_endian;
  }

  void Compute(OpKernelContext* context) override {
    const auto& input = context->input(0);
    auto flat_in = input.flat<tstring>();

    int fixed_length;
    const auto& length_input = context->input(1);
    OP_REQUIRES(context, TensorShapeUtils::IsScalar(length_input.shape()),
                absl::InvalidArgumentError(
                    absl::StrCat("k must be scalar, got shape ",
                                 length_input.shape().DebugString())));
    fixed_length = length_input.scalar<int32_t>()();

    OP_REQUIRES(
        context, fixed_length % sizeof(T) == 0,
        absl::InvalidArgumentError(absl::StrCat(
            "fixed_length (", fixed_length,
            ") must be a multiple of the size of out_type (", sizeof(T), ")")));

    OP_REQUIRES(
        context, fixed_length > 0,
        absl::InvalidArgumentError(absl::StrCat(
            "fixed_length (", fixed_length, ") must be greater than zero.")));

    int width = fixed_length / sizeof(T);

    TensorShape out_shape = input.shape();
    OP_REQUIRES_OK(context, out_shape.AddDimWithStatus(width));
    Tensor* output_tensor = nullptr;
    OP_REQUIRES_OK(
        context, context->allocate_output("output", out_shape, &output_tensor));

    if (flat_in.size() == 0) {  // Empty input
      return;
    }

    auto out = output_tensor->flat_inner_dims<T>();
    char* out_bytes = reinterpret_cast<char*>(out.data());
    const size_t fixed_len = static_cast<size_t>(fixed_length);

    // If the data is already in the host's byte order, or if the width of the
    // output type is a single byte (meaning the ordering doesn't matter), we
    // can copy the memory directly. Zero trailing bytes past to_copy.
    if (!convert_data_endianness_ || sizeof(T) == 1) {
      for (int64_t i = 0; i < flat_in.size(); ++i) {
        const size_t to_copy = std::min(flat_in(i).size(), fixed_len);
        if (to_copy > 0) {
          memcpy(out_bytes, flat_in(i).data(), to_copy);
        }
        if (to_copy < fixed_len) {
          memset(out_bytes + to_copy, 0, fixed_len - to_copy);
        }
        out_bytes += fixed_len;
      }
    } else {
      // Otherwise, the data is not in the host's byte order, and rather than a
      // direct copy, we need to reverse the byte ordering of each element.
      for (int64_t i = 0; i < flat_in.size(); ++i) {
        const char* in_data_bytes =
            reinterpret_cast<const char*>(flat_in(i).data());

        // Only reverse up to the end of flat_in(i).  There is also an edge-case
        // where the input has fewer bytes than required for the final element,
        // in which case we need to extend the input bytes with zeros prior to
        // converting endianness.  There are internal workloads that seem to
        // rely on this zero-padding behavior.
        const size_t to_copy = std::min(flat_in(i).size(), fixed_len);
        const size_t full_bytes = to_copy - (to_copy % sizeof(T));
        for (size_t off = 0; off < full_bytes; off += sizeof(T)) {
          ByteSwapElement<sizeof(T)>(in_data_bytes + off, out_bytes + off);
        }
        // Final element - reverse with appended zeros if required.
        size_t written = full_bytes;
        const size_t trailing = to_copy - full_bytes;
        if (trailing > 0) {
          const size_t offset = sizeof(T) - trailing;
          memset(out_bytes + full_bytes, 0, offset);
          std::reverse_copy(in_data_bytes + full_bytes,
                            in_data_bytes + full_bytes + trailing,
                            out_bytes + full_bytes + offset);
          written += sizeof(T);
        }
        if (written < fixed_len) {
          memset(out_bytes + written, 0, fixed_len - written);
        }

        out_bytes += fixed_len;
      }
    }
  }

 private:
  // True if the endianness of the data and the endianness of the host are
  // different, and the data needs conversion.
  bool convert_data_endianness_;

  // Data type of the output tensor.
  DataType out_type_;
};

#define REGISTER(type)                                           \
  REGISTER_KERNEL_BUILDER(Name("DecodePaddedRaw")                \
                              .Device(DEVICE_CPU)                \
                              .TypeConstraint<type>("out_type"), \
                          DecodePaddedRawOp<type>)

REGISTER(float);
REGISTER(double);
REGISTER(int32_t);
REGISTER(uint16_t);
REGISTER(uint8_t);
REGISTER(int16_t);
REGISTER(int8_t);
REGISTER(int64_t);
REGISTER(bfloat16);

#undef REGISTER

}  // namespace tensorflow
