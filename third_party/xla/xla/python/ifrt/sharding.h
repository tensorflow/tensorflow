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

#ifndef XLA_PYTHON_IFRT_SHARDING_H_
#define XLA_PYTHON_IFRT_SHARDING_H_

#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/nullability.h"
#include "absl/container/inlined_vector.h"
#include "absl/hash/hash.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/python/ifrt/device.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/index_domain.h"
#include "xla/python/ifrt/memory.h"
#include "xla/python/ifrt/rtti.h"
#include "xla/python/ifrt/serdes.h"
#include "xla/python/ifrt/serdes_default_version_accessor.h"
#include "xla/python/ifrt/serdes_version.h"
#include "xla/python/ifrt/shape.h"
#include "xla/python/ifrt/sharding.pb.h"
#include "xla/python/ifrt/sharding_spec.h"

namespace xla {
namespace ifrt {

// TODO(hyeontaek): Unify sharding types with jax::Sharding.

class Sharding;
struct DeserializeShardingOptions;

using ShardingRef = absl_nonnull std::shared_ptr<const Sharding>;

// Semantics for operations that take or return single-device shards of arrays
// or shardings.
enum class SingleDeviceShardSemantics : int {
  // Processes only the single-device shards on addresable devices.
  //
  // * Assembly takes single-device arrays/shards for every addressable shard of
  // an assembled array/sharding.
  //
  // * Disassembly returns single-device arrays/shards for every addressable
  // shard of an assembled array/sharding.
  kAddressableShards = 0,

  // Processes single-device shards on all devices.
  //
  // * Assembly takes single-device arrays/shards for every
  // addressable/non-addressable shard of an assembled array/sharding.
  //
  // * Disassembly returns single-device arrays/shards for every
  // addressable/non-addressable shard of an assembled array/sharding.
  //
  // Runtimes that cannot express single-device arrays on a non-addressable
  // device does not support this semantics no array operations.
  kAllShards,
};

// Abstract sharding type.
//
// TODO(hyeontaek): There is an indication that we may prefer to split logical
// partitioning and device assignment into two separate data structures. It is
// common that an operation preserves the logical partitioning and only updates
// devices (e.g., "copy to devices" and portable execution). This fine-grained
// sharding design may help reduce overhead around these operations.
class Sharding : public RTTIExtends<Sharding, Serializable> {
 public:
  using DeserializeOptions = DeserializeShardingOptions;

  // All devices in this sharding. Guaranteed to be non-empty. Devices may
  // appear more than once.
  const DeviceListRef& devices() const { return devices_; }

  // Returns the memory kind for all shards in this sharding.
  MemoryKind memory_kind() const { return memory_kind_; }

  // Returns if this sharding is fully replicated. A fully replicated sharding
  // means that the logical shape and shard shapes are identical
  // (`GetShardShape(shape) == shape`), and every shard of the array contains
  // the entire data of the logical array.
  bool IsFullyReplicated() const { return is_fully_replicated_; }

  // Returns if this sharding is equal to `other`.
  bool operator==(const Sharding& other) const;

  // Returns the sharding spec projected from this sharding. Always satisfies
  // `sharding_spec()->num_shards() == devices()->size()`.
  virtual ShardingSpecRef sharding_spec() const = 0;

  // Returns a shard shape if the sharding always has the equal shape for all
  // shards. Returns an error if the sharding may not have a single shard
  // shape, or `shape` is not a valid shape for this sharding.
  virtual absl::StatusOr<Shape> GetShardShape(const Shape& shape) const = 0;

  // Returns if this sharding has the same logical partitioning as `other`. By
  // the same logical partitioning, we mean that `Sharding` type is the same,
  // and the partitioning scheme within the sharding is equivalent. It does not
  // need to check if `Disassemble()` would return the same result.
  virtual bool HasSamePartitioning(const Sharding& other) const = 0;

  // Returns a new sharding with the same logical partitioning as this sharding,
  // but with different devices and/or a different memory kind. If `devices` is
  // provided, the number of devices must be the same as the number of devices
  // in this sharding. If `memory_kind` is provided, it must be a valid memory
  // kind for the devices used.
  virtual absl::StatusOr<std::unique_ptr<Sharding>> WithDeviceAssignment(
      std::optional<DeviceListRef> devices,
      std::optional<MemoryKind> memory_kind) const = 0;

  // Breaks a shape up into per-device shapes and shardings. See
  // Array::DisassembleIntoSingleDeviceArrays(). It may return an error if
  // disassembly is unsupported.
  virtual absl::StatusOr<std::vector<std::pair<Shape, ShardingRef>>>
  Disassemble(
      const Shape& shape,
      SingleDeviceShardSemantics single_device_shard_semantics) const = 0;

  // Variant of `Disassemble` that takes a dynamic shape.
  virtual absl::StatusOr<std::vector<std::pair<DynamicShape, ShardingRef>>>
  Disassemble(
      const DynamicShape& dynamic_shape,
      SingleDeviceShardSemantics single_device_shard_semantics) const = 0;

  // Returns the sharding for the slice `index_domain` of an array with logical
  // `shape`, preserving `memory_kind()`.
  //
  // `index_domain` must be non-empty, contained within `shape`, and intersect
  // at least one shard. Non-intersecting shards are omitted, and participating
  // devices preserve their relative order from `devices()`. Always considers
  // all shards (including non-addressable shards). The returned sharding may be
  // a different `Sharding` subclass. Returns an error if slicing is
  // unsupported, the slice is invalid, or selecting a device subset fails
  // (including when the devices have no associated `Client`).
  absl::StatusOr<ShardingRef> Slice(const Shape& shape,
                                    const IndexDomain& index_domain) const;

  // Maps each shard to an `IndexDomain` over `shape`. The result is a list of
  // `index_domain_i` such that `array[index_domain_i] = disassembled_array_i`.
  // Note that multiple shards may map onto equal `IndexDomain`. For instance, a
  // fully replicated sharding would return a vector of `[IndexDomain(shape)] *
  // devices().size()` if `single_device_shard_semantics ==
  // SingleDeviceShardSemantics::kAllShards`.
  virtual absl::StatusOr<std::vector<IndexDomain>> IndexDomains(
      const Shape& shape,
      SingleDeviceShardSemantics single_device_shard_semantics) const = 0;

  using IndexDomainAndShardIndices = ShardingSpec::IndexDomainAndShardIndices;

  // Breaks a shape up into unique `IndexDomain`s and the shard indices mapped
  // to it. The result is calculated for all shards.
  //
  // The result is valid for the lifetime of this `Sharding`.
  absl::StatusOr<absl::InlinedVector<IndexDomainAndShardIndices, 1>>
  UniqueIndexDomains(const Shape& shape) const ABSL_ATTRIBUTE_LIFETIME_BOUND;

  // Inverse of `UniqueIndexDomains()` for `shard_indices`. Does not take
  // `shape` because the result is independent of `shape`.
  //
  // Suppose `j` be `unique_index_domain_indices[shard_i]`. Then,
  // `unique_index_domains[j].shard_indices` contains `shard_i`.
  //
  // The result is valid for the lifetime of this `Sharding`.
  absl::StatusOr<absl::Span<const int>> ShardToUniqueIndexDomainIndex() const
      ABSL_ATTRIBUTE_LIFETIME_BOUND;

  template <typename H>
  friend H AbslHashValue(H h, const Sharding& value) {
    value.Hash(absl::HashState::Create(&h));
    return std::move(h);
  }

  // Deserializes `ShardingProto` into `Sharding`.
  // Note that `Sharding` serialization uses `SerDes` to handle an open set of
  // `Sharding` subclasses. See `serdes.h`.
  static absl::StatusOr<ShardingRef> FromProto(
      Client* absl_nonnull client, const ShardingProto& sharding_proto);

  // Converts `Sharding` into a protobuf.
  absl::Status ToProto(
      ShardingProto& sharding_proto,
      SerDesVersion version = SerDesDefaultVersionAccessor::Get()) const;

  // Serializes `Sharding` into `ShardingProto`.
  // Note that `Sharding` serialization uses `SerDes` to handle an open set of
  // `Sharding` subclasses. See `serdes.h`.
  absl::StatusOr<ShardingProto> ToProto(
      SerDesVersion version = SerDesDefaultVersionAccessor::Get()) const {
    ShardingProto proto;
    ABSL_RETURN_IF_ERROR(ToProto(proto, version));
    return proto;
  }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const Sharding& sharding) {
    sink.Append(sharding.DebugString());
  }

  // TODO(hyeontaek): Remove this template definition. In theory,
  // `std::shared_ptr<>` is responsible for defining it. Consider introducing a
  // `std::shared_ptr<>` version of `RCReferenceWrapper` to own this template
  // definition.
  template <class Sink>
  friend void AbslStringify(Sink& sink,
                            const std::shared_ptr<const Sharding>& sharding) {
    if (sharding == nullptr) {
      sink.Append("<nullptr>");
    } else {
      sink.Append(sharding->DebugString());
    }
  }

  static char ID;  // NOLINT

 protected:
  Sharding(DeviceListRef devices, MemoryKind memory_kind,
           bool is_fully_replicated);

  virtual std::string DebugString() const = 0;

  virtual void Hash(absl::HashState state) const = 0;

  DeviceListRef devices_;
  MemoryKind memory_kind_;
  bool is_fully_replicated_;
};

std::ostream& operator<<(std::ostream& os, const Sharding& sharding);

// TODO(hyeontaek): Move the subclasses of `Sharding` to a seperate file,
// making this sharding.{h,cc} only define interface and common functions.

// Single-device sharding.
//
// TODO(hyeontaek): `SingleDeviceSharding` tends to be created or consumed in a
// large quantity. It may be useful for performance optimization to special-case
// this sharding type rather than expressing it as a general `Sharding`.
class SingleDeviceSharding final
    : public RTTIExtends<SingleDeviceSharding, Sharding> {
 public:
  // Creates a single-device sharding.
  static std::unique_ptr<SingleDeviceSharding> Create(
      Device* absl_nonnull device, MemoryKind memory_kind);

  // Sharding implementation.

  ~SingleDeviceSharding() override = default;

  ShardingSpecRef sharding_spec() const override;

  absl::StatusOr<Shape> GetShardShape(const Shape& shape) const override;

  bool HasSamePartitioning(const Sharding& other) const override;

  absl::StatusOr<std::unique_ptr<Sharding>> WithDeviceAssignment(
      std::optional<DeviceListRef> devices,
      std::optional<MemoryKind> memory_kind) const override;

  using Sharding::Disassemble;
  absl::StatusOr<std::vector<std::pair<Shape, ShardingRef>>> Disassemble(
      const Shape& shape,
      SingleDeviceShardSemantics single_device_shard_semantics) const override;

  absl::StatusOr<std::vector<std::pair<DynamicShape, ShardingRef>>> Disassemble(
      const DynamicShape& dynamic_shape,
      SingleDeviceShardSemantics single_device_shard_semantics) const override;

  using Sharding::IndexDomains;
  absl::StatusOr<std::vector<IndexDomain>> IndexDomains(
      const Shape& shape,
      SingleDeviceShardSemantics single_device_shard_semantics) const override;

  static char ID;  // NOLINT

 private:
  friend class SingleDeviceShardingSpec;

  SingleDeviceSharding(
      DeviceListRef device_list, MemoryKind memory_kind,
      std::shared_ptr<const SingleDeviceShardingSpec> sharding_spec);

  std::string DebugString() const override;

  void Hash(absl::HashState state) const override;

  std::shared_ptr<const SingleDeviceShardingSpec> sharding_spec_;
};

// Opaque sharding that does not define a fixed semantics for conversion between
// a logical shape and per-device shapes, and device placements.
class OpaqueSharding : public RTTIExtends<OpaqueSharding, Sharding> {
 public:
  // Creates an opaque sharding. Returns `InvalidArgumentError` if `devices` is
  // empty.
  static absl::StatusOr<std::unique_ptr<OpaqueSharding>> CreateIfValid(
      DeviceListRef devices, MemoryKind memory_kind);

  // Creates an opaque sharding. `Disassemble()` will fail.
  // REQUIRES: !devices->empty()
  static std::unique_ptr<OpaqueSharding> Create(DeviceListRef devices,
                                                MemoryKind memory_kind);

  // Sharding implementation.

  ~OpaqueSharding() override = default;

  ShardingSpecRef sharding_spec() const override;

  absl::StatusOr<Shape> GetShardShape(const Shape& shape) const override;

  bool HasSamePartitioning(const Sharding& other) const override;

  absl::StatusOr<std::unique_ptr<Sharding>> WithDeviceAssignment(
      std::optional<DeviceListRef> devices,
      std::optional<MemoryKind> memory_kind) const override;

  using Sharding::Disassemble;
  absl::StatusOr<std::vector<std::pair<Shape, ShardingRef>>> Disassemble(
      const Shape& shape,
      SingleDeviceShardSemantics single_device_shard_semantics) const override;

  absl::StatusOr<std::vector<std::pair<DynamicShape, ShardingRef>>> Disassemble(
      const DynamicShape& dynamic_shape,
      SingleDeviceShardSemantics single_device_shard_semantics) const override;

  using Sharding::IndexDomains;
  absl::StatusOr<std::vector<IndexDomain>> IndexDomains(
      const Shape& shape,
      SingleDeviceShardSemantics single_device_shard_semantics) const override;

  static char ID;  // NOLINT

 private:
  friend class OpaqueShardingSpec;

  OpaqueSharding(DeviceListRef devices, MemoryKind memory_kind,
                 std::shared_ptr<const OpaqueShardingSpec> sharding_spec);

  std::string DebugString() const override;

  void Hash(absl::HashState state) const override;

  std::shared_ptr<const OpaqueShardingSpec> sharding_spec_;
};

// Opaque sharding that does not define a fixed semantics for conversion between
// a logical shape and shard shapes, and device placements. It can disassemble a
// certain shape into shard shapes that may not be identical. It is advised to
// use `ConcreteEvenSharding` if all shard shapes are identical.
class ConcreteSharding : public RTTIExtends<ConcreteSharding, Sharding> {
 public:
  // Creates a concrete sharding that may contain non-identical shard shapes.
  // Returns `InvalidArgumentError` if `devices` is empty, if
  // `shard_shapes.size()` matches neither
  // `devices->AddressableDeviceList()->size()` nor `devices->size()`, or if
  // `index_domains` is present and inconsistent with `shape` or `shard_shapes`
  // (different size, mismatched shard shape, or not contained within `shape`).
  static absl::StatusOr<std::unique_ptr<ConcreteSharding>> CreateIfValid(
      DeviceListRef devices, MemoryKind memory_kind, Shape shape,
      std::vector<Shape> shard_shapes,
      std::optional<std::vector<xla::ifrt::IndexDomain>> index_domains);

  // Creates a concrete sharding that may contain non-identical shard shapes.
  // REQUIRES: `!devices->empty()`, `shard_shapes.size()` equals either
  // `devices->AddressableDeviceList()->size()` or `devices->size()`, and when
  // `index_domains` is present, it matches `shard_shapes` in size and shapes
  // and every entry is contained within `shape`.
  static std::unique_ptr<ConcreteSharding> Create(
      DeviceListRef devices, MemoryKind memory_kind, Shape shape,
      std::vector<Shape> shard_shapes,
      std::optional<std::vector<xla::ifrt::IndexDomain>> index_domains =
          std::nullopt);

  // Creates a concrete sharding that may contain non-identical shard dynamic
  // shapes. Returns `InvalidArgumentError` if `devices` is empty or if
  // `shard_dynamic_shapes.size()` matches neither
  // `devices->AddressableDeviceList()->size()` nor `devices->size()`.
  static absl::StatusOr<std::unique_ptr<ConcreteSharding>> CreateIfValid(
      DeviceListRef devices, MemoryKind memory_kind, DynamicShape dynamic_shape,
      std::vector<DynamicShape> shard_dynamic_shapes);

  // Creates a concrete sharding that may contain non-identical shard dynamic
  // shapes.
  // REQUIRES: `!devices->empty()`, and `shard_dynamic_shapes.size()` equals
  // either `devices->AddressableDeviceList()->size()` or `devices->size()`.
  static std::unique_ptr<ConcreteSharding> Create(
      DeviceListRef devices, MemoryKind memory_kind, DynamicShape dynamic_shape,
      std::vector<DynamicShape> shard_dynamic_shapes);

  bool has_dynamic_shape() const {
    return sharding_spec_->has_dynamic_shape();
  }

  bool has_static_shape() const {
    return sharding_spec_->has_static_shape();
  }

  const Shape& shape() const {
    DCHECK(has_static_shape());
    return sharding_spec_->shape();
  }

  const DynamicShape& dynamic_shape() const {
    DCHECK(has_dynamic_shape());
    return sharding_spec_->dynamic_shape();
  }

  const std::vector<Shape>& shard_shapes() const {
    return sharding_spec_->shard_shapes();
  }

  const std::vector<DynamicShape>& shard_dynamic_shapes() const {
    return sharding_spec_->shard_dynamic_shapes();
  }

  const std::optional<std::vector<xla::ifrt::IndexDomain>>& index_domains()
      const {
    return sharding_spec_->index_domains();
  }

  // Sharding implementation.

  ~ConcreteSharding() override = default;

  ShardingSpecRef sharding_spec() const override;

  absl::StatusOr<Shape> GetShardShape(const Shape& shape) const override;

  bool HasSamePartitioning(const Sharding& other) const override;

  absl::StatusOr<std::unique_ptr<Sharding>> WithDeviceAssignment(
      std::optional<DeviceListRef> devices,
      std::optional<MemoryKind> memory_kind) const override;

  using Sharding::Disassemble;
  absl::StatusOr<std::vector<std::pair<Shape, ShardingRef>>> Disassemble(
      const Shape& shape,
      SingleDeviceShardSemantics single_device_shard_semantics) const override;

  absl::StatusOr<std::vector<std::pair<DynamicShape, ShardingRef>>> Disassemble(
      const DynamicShape& dynamic_shape,
      SingleDeviceShardSemantics single_device_shard_semantics) const override;

  using Sharding::IndexDomains;
  absl::StatusOr<std::vector<IndexDomain>> IndexDomains(
      const Shape& shape,
      SingleDeviceShardSemantics single_device_shard_semantics) const override;

  static char ID;  // NOLINT

 private:
  friend class ConcreteShardingSpec;

  ConcreteSharding(DeviceListRef devices, MemoryKind memory_kind,
                   std::shared_ptr<const ConcreteShardingSpec> sharding_spec);

  std::string DebugString() const override;

  void Hash(absl::HashState state) const override;

  std::shared_ptr<const ConcreteShardingSpec> sharding_spec_;
};

// Opaque sharding that does not define a fixed semantics for conversion between
// a logical shape and shard shapes, and device placements. It can disassemble a
// certain shape into shard shapes that are identical.
class ConcreteEvenSharding
    : public RTTIExtends<ConcreteEvenSharding, Sharding> {
 public:
  // Creates a concrete even sharding. Returns `InvalidArgumentError` if
  // `devices` is empty or if `is_fully_replicated` is true and
  // `shape != shard_shape`.
  static absl::StatusOr<std::unique_ptr<ConcreteEvenSharding>> CreateIfValid(
      DeviceListRef devices, MemoryKind memory_kind, Shape shape,
      Shape shard_shape, bool is_fully_replicated);

  // Creates a concrete even sharding.
  // TODO(hyeontaek): Remove the default value of `is_fully_replicated` once all
  // callers are updated to provide it explicitly.
  // REQUIRES: `!devices->empty()`, and `!is_fully_replicated || shape ==
  // shard_shape`.
  static std::unique_ptr<ConcreteEvenSharding> Create(
      DeviceListRef devices, MemoryKind memory_kind, Shape shape,
      Shape shard_shape, bool is_fully_replicated = false);

  Shape shape() const {
    return sharding_spec_->shape();
  }
  const Shape& shard_shape() const {
    return sharding_spec_->shard_shape();
  }

  // Sharding implementation.

  ~ConcreteEvenSharding() override = default;

  ShardingSpecRef sharding_spec() const override;

  absl::StatusOr<Shape> GetShardShape(const Shape& shape) const override;

  bool HasSamePartitioning(const Sharding& other) const override;

  absl::StatusOr<std::unique_ptr<Sharding>> WithDeviceAssignment(
      std::optional<DeviceListRef> devices,
      std::optional<MemoryKind> memory_kind) const override;

  using Sharding::Disassemble;
  absl::StatusOr<std::vector<std::pair<Shape, ShardingRef>>> Disassemble(
      const Shape& shape,
      SingleDeviceShardSemantics single_device_shard_semantics) const override;

  absl::StatusOr<std::vector<std::pair<DynamicShape, ShardingRef>>> Disassemble(
      const DynamicShape& dynamic_shape,
      SingleDeviceShardSemantics single_device_shard_semantics) const override;

  using Sharding::IndexDomains;
  absl::StatusOr<std::vector<IndexDomain>> IndexDomains(
      const Shape& shape,
      SingleDeviceShardSemantics single_device_shard_semantics) const override;

  static char ID;  // NOLINT

 private:
  friend class ConcreteEvenShardingSpec;

  ConcreteEvenSharding(
      DeviceListRef devices, MemoryKind memory_kind,
      std::shared_ptr<const ConcreteEvenShardingSpec> sharding_spec);

  std::string DebugString() const override;

  void Hash(absl::HashState state) const override;

  std::shared_ptr<const ConcreteEvenShardingSpec> sharding_spec_;
};

// Options for deserializing shardings. Function referenced by `lookup_device`
// must remain valid during deserialization.
struct DeserializeShardingOptions
    : RTTIExtends<DeserializeShardingOptions, DeserializeOptions> {
  explicit DeserializeShardingOptions(Client* absl_nonnull client)
      : client(client) {}

  static char ID;  // NOLINT

  Client* absl_nonnull client;
};

}  // namespace ifrt
}  // namespace xla

#endif  // XLA_PYTHON_IFRT_SHARDING_H_
