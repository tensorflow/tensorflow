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

#ifndef XLA_PYTHON_IFRT_SHARDING_SPEC_H_
#define XLA_PYTHON_IFRT_SHARDING_SPEC_H_

#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/call_once.h"
#include "absl/base/nullability.h"
#include "absl/container/inlined_vector.h"
#include "absl/hash/hash.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/index_domain.h"
#include "xla/python/ifrt/memory.h"
#include "xla/python/ifrt/rtti.h"
#include "xla/python/ifrt/serdes.h"
#include "xla/python/ifrt/serdes_default_version_accessor.h"
#include "xla/python/ifrt/serdes_version.h"
#include "xla/python/ifrt/shape.h"
#include "xla/python/ifrt/sharding_spec.pb.h"

namespace xla {
namespace ifrt {

class Sharding;
class ShardingSpec;

using ShardingRef = absl_nonnull std::shared_ptr<const Sharding>;
using ShardingSpecRef = absl_nonnull std::shared_ptr<const ShardingSpec>;

// `ShardingSpec` represents partitioning of a logical array into a certain
// ordered list of shards.
//
// Shards may contain duplicate or exclusive data, depending on the partitioning
// scheme. One well-known case of "fully replicated" sharding spec indicates
// that every shard contains the entire data of the logical array.
//
// Shards are order-sensitive. The ordering of individual shards in a sharding
// spec must be respected, in particular when the list of the shards is used in
// parallel to another order-sensitive list, such as `DeviceList`. For example,
// the first shard from `ShardingSpec` would be placed on the first device from
// `DeviceList`, the second shard from `ShardingSpec` would be placed on the
// second device from `DeviceList`, and so on.
//
// Depending on the type of a sharding spec, the partitioning of the sharding
// spec is applicable only to a particular array shape, but that of some others
// may be applicable to a broad set of shapes.
class ShardingSpec : public RTTIExtends<ShardingSpec, Serializable>,
                     public std::enable_shared_from_this<ShardingSpec> {
 public:
  // Returns the number of shards. Guaranteed to be >= 1.
  int num_shards() const { return num_shards_; }

  // Returns if this sharding spec is fully replicated. A fully replicated
  // sharding spec means that the logical shape and shard shapes are identical
  // (`GetShardShape(shape) == shape`), and every shard of the array contains
  // the entire data of the logical array.
  bool IsFullyReplicated() const { return is_fully_replicated_; }

  // Returns if this sharding spec is equal to `other`.
  bool operator==(const ShardingSpec& other) const;

  // Converts this sharding spec into a sharding with the specified devices and
  // memory kind.
  virtual absl::StatusOr<ShardingRef> ToSharding(
      DeviceListRef devices, MemoryKind memory_kind) const = 0;

  // Returns a shard shape if the sharding spec always has the equal shape for
  // all shards. Returns an error if the sharding spec may not have a single
  // shard shape, or `shape` is not a valid shape for this sharding spec.
  virtual absl::StatusOr<Shape> GetShardShape(const Shape& shape) const = 0;

  // Returns if this sharding spec has the same logical partitioning as `other`.
  // By the same logical partitioning, we mean that `ShardingSpec` type is the
  // same, and the partitioning scheme within the sharding spec is equivalent.
  // It does not need to check if `Disassemble()` would return the same result.
  virtual bool HasSamePartitioning(const ShardingSpec& other) const = 0;

  // Breaks a shape up into per-device shapes and sharding specs. See
  // Array::DisassembleIntoSingleDeviceArrays(). It may return an error if
  // disassembly is unsupported.
  virtual absl::StatusOr<std::vector<std::pair<Shape, ShardingSpecRef>>>
  Disassemble(const Shape& shape) const = 0;

  // Variant of `Disassemble` that takes a dynamic shape.
  virtual absl::StatusOr<std::vector<std::pair<DynamicShape, ShardingSpecRef>>>
  Disassemble(const DynamicShape& dynamic_shape) const = 0;

  // Result of `Slice()`.
  struct SliceResult {
    // Sharding spec of the sliced array over the participating shards.
    ShardingSpecRef sharding_spec;

    // Strictly increasing indices into `[0, num_shards())` of the participating
    // shards, with size equal to `sharding_spec->num_shards()`. `std::nullopt`
    // if and only if all shards participate in their original order.
    std::optional<std::vector<int>> shard_indices;
  };

  // Returns the sharding spec and participating shard indices for the slice
  // `index_domain` of an array with logical `shape`.
  //
  // `index_domain` must be non-empty, contained within `shape`, and intersect
  // at least one shard. Non-intersecting shards are omitted, and participating
  // shards preserve their relative order from this sharding spec. The returned
  // spec may be a different `ShardingSpec` subclass. Returns an error if this
  // sharding spec lacks index domain information or if the slice is invalid.
  virtual absl::StatusOr<SliceResult> Slice(
      const Shape& shape, const IndexDomain& index_domain) const = 0;

  // Maps each shard to an `IndexDomain` over `shape`. The result is a list of
  // `index_domain_i` such that `array[index_domain_i] = disassembled_array_i`.
  // Note that multiple shards may map onto equal `IndexDomain`. For instance, a
  // fully replicated sharding spec would return a vector of
  // `[IndexDomain(shape)] * num_shards()`.
  virtual absl::StatusOr<std::vector<IndexDomain>> IndexDomains(
      const Shape& shape) const = 0;

  struct IndexDomainAndShardIndices {
    // The index domain mapped from shards.
    IndexDomain index_domain;

    // All shard indices that map to this index domain.
    absl::Span<const int> shard_indices;

    bool operator==(const IndexDomainAndShardIndices& other) const = default;
  };

  // Breaks a shape up into unique `IndexDomain`s and the shard indices mapped
  // to it.
  //
  // The result is valid for the lifetime of this `ShardingSpec`.
  virtual absl::StatusOr<absl::InlinedVector<IndexDomainAndShardIndices, 1>>
  UniqueIndexDomains(const Shape& shape) const
      ABSL_ATTRIBUTE_LIFETIME_BOUND = 0;

  // Inverse of `UniqueIndexDomains()` for `shard_indices`. Does not take
  // `shape` because the result is independent of `shape`.
  //
  // Suppose `j` be `unique_index_domain_indices[shard_i]`. Then,
  // `unique_index_domains[j].shard_indices` contains `shard_i`.
  //
  // The result is valid for the lifetime of this `ShardingSpec`.
  virtual absl::StatusOr<absl::Span<const int>> ShardToUniqueIndexDomainIndex()
      const ABSL_ATTRIBUTE_LIFETIME_BOUND = 0;

  template <typename H>
  friend H AbslHashValue(H h, const ShardingSpec& value) {
    value.Hash(absl::HashState::Create(&h));
    return std::move(h);
  }

  // Deserializes `ShardingSpecProto` into `ShardingSpec`.
  // Note that `ShardingSpec` serialization uses `SerDes` to handle an open set
  // of `ShardingSpec` subclasses. See `serdes.h`.
  static absl::StatusOr<ShardingSpecRef> FromProto(
      const ShardingSpecProto& sharding_spec_proto);

  // Converts `Sharding` into a protobuf.
  absl::Status ToProto(
      ShardingSpecProto& sharding_spec_proto,
      SerDesVersion version = SerDesDefaultVersionAccessor::Get()) const;

  // Serializes `ShardingSpec` into `ShardingSpecProto`.
  // Note that `ShardingSpec` serialization uses `SerDes` to handle an open set
  // of `ShardingSpec` subclasses. See `serdes.h`.
  absl::StatusOr<ShardingSpecProto> ToProto(
      SerDesVersion version = SerDesDefaultVersionAccessor::Get()) const {
    ShardingSpecProto proto;
    ABSL_RETURN_IF_ERROR(ToProto(proto, version));
    return proto;
  }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const ShardingSpec& sharding_spec) {
    sink.Append(sharding_spec.DebugString());
  }

  // TODO(hyeontaek): Remove this template definition. In theory,
  // `std::shared_ptr<>` is responsible for defining it. Consider introducing a
  // `std::shared_ptr<>` version of `RCReferenceWrapper` to own this template
  // definition.
  template <class Sink>
  friend void AbslStringify(
      Sink& sink, std::shared_ptr<const ShardingSpec>& sharding_spec) {
    if (sharding_spec == nullptr) {
      sink.Append("<nullptr>");
    } else {
      sink.Append(sharding_spec->DebugString());
    }
  }

  static char ID;  // NOLINT

 protected:
  ShardingSpec(int num_shards, bool is_fully_replicated);

  // Validates that `index_domain` is non-empty and contained within `shape`.
  static absl::Status ValidateSliceIndexDomain(const Shape& shape,
                                               const IndexDomain& index_domain);

  // Implements `Slice()` by validating `index_domain` against `shape` and
  // intersecting each entry of `shard_index_domains` with `index_domain`.
  // Returns `SingleDeviceShardingSpec` when a single intersecting shard covers
  // the entire slice, `ConcreteShardingSpec` otherwise, and
  // `InvalidArgumentError` if no shard intersects `index_domain`.
  static absl::StatusOr<SliceResult> SliceShardingSpecFromIndexDomains(
      absl::Span<const IndexDomain> shard_index_domains, const Shape& shape,
      const IndexDomain& index_domain);

  virtual std::string DebugString() const = 0;

  virtual void Hash(absl::HashState state) const = 0;

  int num_shards_;
  bool is_fully_replicated_;
};

std::ostream& operator<<(std::ostream& os, const ShardingSpec& sharding_spec);

// TODO(hyeontaek): Move the subclasses of `ShardingSpec` to a seperate file,
// making this sharding_spec.{h,cc} only define interface and common functions.

// Single-device sharding spec.
//
// TODO(hyeontaek): `SingleDeviceShardingSpec` tends to be created or consumed
// in a large quantity. It may be useful for performance optimization to
// special-case this sharding type rather than expressing it as a general
// `ShardingSpec`.
class SingleDeviceShardingSpec final
    : public RTTIExtends<SingleDeviceShardingSpec, ShardingSpec> {
 public:
  // Creates a single-device sharding spec.
  static std::unique_ptr<SingleDeviceShardingSpec> Create();

  // ShardingSpec implementation.

  ~SingleDeviceShardingSpec() override = default;

  absl::StatusOr<ShardingRef> ToSharding(DeviceListRef devices,
                                         MemoryKind memory_kind) const override;

  absl::StatusOr<Shape> GetShardShape(const Shape& shape) const override;

  bool HasSamePartitioning(const ShardingSpec& other) const override;

  absl::StatusOr<std::vector<std::pair<Shape, ShardingSpecRef>>> Disassemble(
      const Shape& shape) const override;

  absl::StatusOr<std::vector<std::pair<DynamicShape, ShardingSpecRef>>>
  Disassemble(const DynamicShape& dynamic_shape) const override;

  absl::StatusOr<SliceResult> Slice(
      const Shape& shape, const IndexDomain& index_domain) const override;

  absl::StatusOr<std::vector<IndexDomain>> IndexDomains(
      const Shape& shape) const override;

  absl::StatusOr<absl::InlinedVector<IndexDomainAndShardIndices, 1>>
  UniqueIndexDomains(const Shape& shape) const override;

  absl::StatusOr<absl::Span<const int>> ShardToUniqueIndexDomainIndex()
      const override;

  static char ID;  // NOLINT

 private:
  SingleDeviceShardingSpec();

  std::string DebugString() const override;

  void Hash(absl::HashState state) const override;
};

// Opaque sharding spec that does not define a fixed semantics for conversion
// between a logical shape and per-device shapes, and device placements.
class OpaqueShardingSpec
    : public RTTIExtends<OpaqueShardingSpec, ShardingSpec> {
 public:
  // Creates an opaque sharding spec. Returns `InvalidArgumentError` if
  // `num_shards < 1`.
  static absl::StatusOr<std::unique_ptr<OpaqueShardingSpec>> CreateIfValid(
      int num_shards);

  // Creates an opaque sharding spec. `Disassemble()` will fail.
  // REQUIRES: `num_shards >= 1`.
  static std::unique_ptr<OpaqueShardingSpec> Create(int num_shards);

  // ShardingSpec implementation.

  ~OpaqueShardingSpec() override = default;

  absl::StatusOr<ShardingRef> ToSharding(DeviceListRef devices,
                                         MemoryKind memory_kind) const override;

  absl::StatusOr<Shape> GetShardShape(const Shape& shape) const override;

  bool HasSamePartitioning(const ShardingSpec& other) const override;

  absl::StatusOr<std::vector<std::pair<Shape, ShardingSpecRef>>> Disassemble(
      const Shape& shape) const override;

  absl::StatusOr<std::vector<std::pair<DynamicShape, ShardingSpecRef>>>
  Disassemble(const DynamicShape& dynamic_shape) const override;

  absl::StatusOr<SliceResult> Slice(
      const Shape& shape, const IndexDomain& index_domain) const override;

  absl::StatusOr<std::vector<IndexDomain>> IndexDomains(
      const Shape& shape) const override;

  absl::StatusOr<absl::InlinedVector<IndexDomainAndShardIndices, 1>>
  UniqueIndexDomains(const Shape& shape) const override;

  absl::StatusOr<absl::Span<const int>> ShardToUniqueIndexDomainIndex()
      const override;

  static char ID;  // NOLINT

 private:
  explicit OpaqueShardingSpec(int num_shards);

  std::string DebugString() const override;

  void Hash(absl::HashState state) const override;
};

// Opaque sharding spec that does not define a fixed semantics for conversion
// between a logical shape and shard shapes, and device placements. It can
// disassemble a certain shape into shard shapes that may not be identical. It
// is advised to use `ConcreteEvenShardingSpec` if all shard shapes are
// identical.
class ConcreteShardingSpec
    : public RTTIExtends<ConcreteShardingSpec, ShardingSpec> {
 public:
  // Creates a concrete sharding spec that may contain non-identical shard
  // shapes. Returns `InvalidArgumentError` if `shard_shapes` is empty or
  // exceeds `INT_MAX`, or if `index_domains` is present and inconsistent with
  // `shape` or `shard_shapes` (different size, mismatched shard shape, or not
  // contained within `shape`).
  static absl::StatusOr<std::unique_ptr<ConcreteShardingSpec>> CreateIfValid(
      Shape shape, std::vector<Shape> shard_shapes,
      std::optional<std::vector<xla::ifrt::IndexDomain>> index_domains);

  // Creates a concrete sharding spec that may contain non-identical shard
  // shapes.
  // REQUIRES: `!shard_shapes.empty()`, `shard_shapes.size() <= INT_MAX`, and
  // when `index_domains` is present, it matches `shard_shapes` in size and
  // shapes and every entry is contained within `shape`.
  static std::unique_ptr<ConcreteShardingSpec> Create(
      Shape shape, std::vector<Shape> shard_shapes,
      std::optional<std::vector<xla::ifrt::IndexDomain>> index_domains =
          std::nullopt);

  // Creates a concrete sharding spec that may contain non-identical shard
  // dynamic shapes. Returns `InvalidArgumentError` if `shard_dynamic_shapes`
  // is empty or exceeds `INT_MAX`.
  static absl::StatusOr<std::unique_ptr<ConcreteShardingSpec>> CreateIfValid(
      DynamicShape dynamic_shape,
      std::vector<DynamicShape> shard_dynamic_shapes);

  // Creates a concrete sharding spec that may contain non-identical shard
  // dynamic shapes.
  // REQUIRES: `!shard_dynamic_shapes.empty()` and
  // `shard_dynamic_shapes.size() <= INT_MAX`.
  static std::unique_ptr<ConcreteShardingSpec> Create(
      DynamicShape dynamic_shape,
      std::vector<DynamicShape> shard_dynamic_shapes);

  bool has_dynamic_shape() const {
    return std::holds_alternative<DynamicShape>(shape_) &&
           std::holds_alternative<std::vector<DynamicShape>>(shard_shapes_);
  }

  bool has_static_shape() const {
    return std::holds_alternative<Shape>(shape_) &&
           std::holds_alternative<std::vector<Shape>>(shard_shapes_);
  }

  const Shape& shape() const {
    DCHECK(has_static_shape());
    return std::get<Shape>(shape_);
  }

  const DynamicShape& dynamic_shape() const {
    DCHECK(has_dynamic_shape());
    return std::get<DynamicShape>(shape_);
  }

  const std::vector<Shape>& shard_shapes() const {
    DCHECK(std::holds_alternative<std::vector<Shape>>(shard_shapes_));
    return std::get<std::vector<Shape>>(shard_shapes_);
  }

  const std::vector<DynamicShape>& shard_dynamic_shapes() const {
    DCHECK(std::holds_alternative<std::vector<DynamicShape>>(shard_shapes_));
    return std::get<std::vector<DynamicShape>>(shard_shapes_);
  }

  const std::optional<std::vector<xla::ifrt::IndexDomain>>& index_domains()
      const {
    return index_domains_;
  }

  // ShardingSpec implementation.

  ~ConcreteShardingSpec() override = default;

  absl::StatusOr<ShardingRef> ToSharding(DeviceListRef devices,
                                         MemoryKind memory_kind) const override;

  absl::StatusOr<Shape> GetShardShape(const Shape& shape) const override;

  bool HasSamePartitioning(const ShardingSpec& other) const override;

  absl::StatusOr<std::vector<std::pair<Shape, ShardingSpecRef>>> Disassemble(
      const Shape& shape) const override;

  absl::StatusOr<std::vector<std::pair<DynamicShape, ShardingSpecRef>>>
  Disassemble(const DynamicShape& dynamic_shape) const override;

  absl::StatusOr<SliceResult> Slice(
      const Shape& shape, const IndexDomain& index_domain) const override;

  absl::StatusOr<std::vector<IndexDomain>> IndexDomains(
      const Shape& shape) const override;

  absl::StatusOr<absl::InlinedVector<IndexDomainAndShardIndices, 1>>
  UniqueIndexDomains(const Shape& shape) const override;

  absl::StatusOr<absl::Span<const int>> ShardToUniqueIndexDomainIndex()
      const override;

  static char ID;  // NOLINT

  ConcreteShardingSpec(const ConcreteShardingSpec& other);

 private:
  friend class ConcreteSharding;

  ConcreteShardingSpec(
      int num_shards, Shape shape, std::vector<Shape> shard_shapes,
      std::optional<std::vector<xla::ifrt::IndexDomain>> index_domains);

  ConcreteShardingSpec(int num_shards, DynamicShape dynamic_shape,
                       std::vector<DynamicShape> shard_dynamic_shapes);

  // Validates that `index_domains` has the same size as `shard_shapes`, and
  // that every entry matches the corresponding `shard_shapes` entry and is
  // contained within `shape`.
  static absl::Status ValidateIndexDomains(
      const Shape& shape, absl::Span<const Shape> shard_shapes,
      absl::Span<const xla::ifrt::IndexDomain> index_domains);

  std::string DebugString() const override;

  void Hash(absl::HashState state) const override;

  std::variant<Shape, DynamicShape> shape_;
  std::variant<std::vector<Shape>, std::vector<DynamicShape>> shard_shapes_;
  std::optional<Shape> shard_shape_;
  std::optional<std::vector<xla::ifrt::IndexDomain>> index_domains_;

  mutable absl::once_flag unique_shard_indices_once_;
  mutable std::vector<int> cached_shard_indices_;
  mutable std::vector<int> cached_shard_indices_offsets_;
  mutable absl::once_flag shard_to_unique_index_domain_index_once_;
  mutable std::vector<int> cached_shard_to_unique_index_domain_index_;
};

// Opaque sharding spec that does not define a fixed semantics for conversion
// between a logical shape and shard shapes, and device placements. It can
// disassemble a certain shape into shard shapes that are identical.
class ConcreteEvenShardingSpec
    : public RTTIExtends<ConcreteEvenShardingSpec, ShardingSpec> {
 public:
  // Creates a concrete even sharding spec. Returns `InvalidArgumentError` if
  // `num_shards < 1` or if `is_fully_replicated` is true and
  // `shape != shard_shape`.
  static absl::StatusOr<std::unique_ptr<ConcreteEvenShardingSpec>>
  CreateIfValid(int num_shards, Shape shape, Shape shard_shape,
                bool is_fully_replicated);

  // Creates a concrete even sharding spec.
  // TODO(hyeontaek): Remove the default value of `is_fully_replicated` once all
  // callers are updated to provide it explicitly.
  // REQUIRES: `num_shards >= 1`, and `!is_fully_replicated || shape ==
  // shard_shape`.
  static std::unique_ptr<ConcreteEvenShardingSpec> Create(
      int num_shards, Shape shape, Shape shard_shape,
      bool is_fully_replicated = false);

  Shape shape() const {
    return shape_;
  }
  const Shape& shard_shape() const {
    return shard_shape_;
  }

  // ShardingSpec implementation.

  ~ConcreteEvenShardingSpec() override = default;

  absl::StatusOr<ShardingRef> ToSharding(DeviceListRef devices,
                                         MemoryKind memory_kind) const override;

  absl::StatusOr<Shape> GetShardShape(const Shape& shape) const override;

  bool HasSamePartitioning(const ShardingSpec& other) const override;

  absl::StatusOr<std::vector<std::pair<Shape, ShardingSpecRef>>> Disassemble(
      const Shape& shape) const override;

  absl::StatusOr<std::vector<std::pair<DynamicShape, ShardingSpecRef>>>
  Disassemble(const DynamicShape& dynamic_shape) const override;

  absl::StatusOr<SliceResult> Slice(
      const Shape& shape, const IndexDomain& index_domain) const override;

  absl::StatusOr<std::vector<IndexDomain>> IndexDomains(
      const Shape& shape) const override;

  absl::StatusOr<absl::InlinedVector<IndexDomainAndShardIndices, 1>>
  UniqueIndexDomains(const Shape& shape) const override;

  absl::StatusOr<absl::Span<const int>> ShardToUniqueIndexDomainIndex()
      const override;

  static char ID;  // NOLINT

  ConcreteEvenShardingSpec(const ConcreteEvenShardingSpec& other);

 private:
  ConcreteEvenShardingSpec(int num_shards, Shape shape, Shape shard_shape,
                           bool is_fully_replicated);

  std::string DebugString() const override;

  void Hash(absl::HashState state) const override;

  Shape shape_;
  Shape shard_shape_;

  mutable absl::once_flag unique_shard_indices_once_;
  mutable std::vector<int> cached_shard_indices_;
  mutable absl::once_flag shard_to_unique_index_domain_index_once_;
  mutable std::vector<int> cached_shard_to_unique_index_domain_index_;
};

}  // namespace ifrt
}  // namespace xla

#endif  // XLA_PYTHON_IFRT_SHARDING_SPEC_H_
