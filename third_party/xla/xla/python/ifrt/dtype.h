/* Copyright 2022 The OpenXLA Authors.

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

#ifndef XLA_PYTHON_IFRT_DTYPE_H_
#define XLA_PYTHON_IFRT_DTYPE_H_

#include <optional>
#include <ostream>
#include <string>

#include "absl/status/statusor.h"
#include "xla/python/ifrt/dtype.pb.h"
#include "xla/python/ifrt/serdes_default_version_accessor.h"
#include "xla/python/ifrt/serdes_version.h"

namespace xla {
namespace ifrt {

// Data type of an element.
//
// Based on `xla::PrimitiveType`. Differences:
//
// * Match the Google C++ style guide for enumerator naming.
// * Rename PRIMITIVE_TYPE_INVALID to kInvalid.
// * Remove TUPLE, OPAQUE_TYPE.
// * Add kString.
class DType {
 public:
  // LINT.IfChange
  enum Kind {
    // Invalid data type.
    kInvalid = 0,

    // Predicates are two-state booleans.
    kPred = 1,

    // Signed integral values of fixed width.
    kS1 = 30,
    kS2 = 26,
    kS4 = 21,
    kS8 = 2,
    kS16 = 3,
    kS32 = 4,
    kS64 = 5,

    // Unsigned integral values of fixed width.
    kU1 = 31,
    kU2 = 27,
    kU4 = 22,
    kU8 = 6,
    kU16 = 7,
    kU32 = 8,
    kU64 = 9,

    // Floating-point values of fixed width.
    kF16 = 10,
    kF32 = 11,
    kF64 = 12,

    // Truncated 16 bit floating-point format. This is similar to IEEE's 16 bit
    // floating-point format, but uses 1 bit for the sign, 8 bits for the
    // exponent and 7 bits for the mantissa.
    kBF16 = 16,

    // Complex values of fixed width.
    kC64 = 15,   // Paired F32 (real, imag), as in std::complex<float>.
    kC128 = 18,  // Paired F64 (real, imag), as in std::complex<double>.

    // A token type threaded between side-effecting operations. Shapes of this
    // dtype will have empty dimensions.
    kToken = 17,

    // Opaque objects.
    kOpaque = 14,

    kF8E3M4 = 29,
    kF8E4M3 = 28,
    kF8E4M3FN = 20,
    kF8E4M3B11FNUZ = 23,
    kF8E4M3FNUZ = 25,
    kF8E5M2 = 19,
    kF8E5M2FNUZ = 24,
    kF8E5M3FNU = 37,
    kF8E8M0FNU = 33,

    // MX floating point types.
    kF4E2M1FN = 32,
    kF6E3M2FN = 35,
    kF6E2M3FN = 36,

    // Next = 38

    // Variable-length UTF-8 string. Not supported in XLA. DType.Kind needs to
    // match xla.PrimitiveType enum, so choose a large enum to avoid collision.
    kString = 99,

    // Variable-length raw bytes with no encoding enforcement. Not supported in
    // XLA. Shares the same host buffer and wire representation as kString,
    // while keeping raw binary bytes distinct from Unicode text at
    // layers that enforce encoding.
    kBytes = 100,
  };
  // LINT.ThenChange(dtype.proto:DTypeProtoKind)

  explicit DType(Kind kind) : kind_(kind) {}
  DType(const DType&) = default;
  DType(DType&&) = default;
  DType& operator=(const DType&) = default;
  DType& operator=(DType&&) = default;

  Kind kind() const { return kind_; }

  bool operator==(const DType& other) const = default;

  template <typename H>
  friend H AbslHashValue(H h, const DType& value) {
    return H::combine(std::move(h), value.kind());
  }

  // Returns the byte size of a single element of this DType. Returns
  // std::nullopt if not aligned to a byte boundary or there is no fixed size
  // (such as kString).
  std::optional<int> byte_size() const;

  // Returns the bit size of a single element of this DType. Returns
  // std::nullopt if there is no fixed size.
  std::optional<int> bit_size() const;

  // Constructs `DType` from `DTypeProto`.
  static absl::StatusOr<DType> FromProto(const DTypeProto& proto);

  // Converts the dtype to a protobuf.
  void ToProto(
      DTypeProto& dtype_proto,
      SerDesVersion version = SerDesDefaultVersionAccessor::Get()) const;

  // Returns a `DTypeProto` representation.
  DTypeProto ToProto(
      SerDesVersion version = SerDesDefaultVersionAccessor::Get()) const {
    DTypeProto proto;
    ToProto(proto, version);
    return proto;
  }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const DType& dtype) {
    sink.Append(dtype.DebugString());
  }

 private:
  std::string DebugString() const;

  Kind kind_;
};

std::ostream& operator<<(std::ostream& os, const DType& dtype);

}  // namespace ifrt
}  // namespace xla

#endif  // XLA_PYTHON_IFRT_DTYPE_H_
