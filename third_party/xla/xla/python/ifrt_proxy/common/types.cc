// Copyright 2023 The OpenXLA Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "xla/python/ifrt_proxy/common/types.h"

#include <cstdint>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/python/ifrt/array.h"
#include "xla/python/ifrt/client.h"
#include "xla/python/ifrt/sharding.h"
#include "xla/python/ifrt_proxy/common/ifrt_service.pb.h"
#include "xla/python/ifrt_proxy/common/types.pb.h"

namespace xla {
namespace ifrt {
namespace proxy {

proto::ArrayCopySemantics ToArrayCopySemanticsProto(ArrayCopySemantics s) {
  switch (s) {
    case ArrayCopySemantics::kAlwaysCopy:
      return proto::ARRAY_COPY_SEMANTICS_ALWAYS_COPY;
    case ArrayCopySemantics::kDonateInput:
      return proto::ARRAY_COPY_SEMANTICS_DONATE_INPUT;
    case ArrayCopySemantics::kReuseInput:
      return proto::ARRAY_COPY_SEMANTICS_REUSE_INPUT;
  }
}

absl::StatusOr<ArrayCopySemantics> FromArrayCopySemanticsProto(
    proto::ArrayCopySemantics s) {
  switch (s) {
    case proto::ARRAY_COPY_SEMANTICS_ALWAYS_COPY:
      return ArrayCopySemantics::kAlwaysCopy;
    case proto::ARRAY_COPY_SEMANTICS_DONATE_INPUT:
      return ArrayCopySemantics::kDonateInput;
    case proto::ARRAY_COPY_SEMANTICS_REUSE_INPUT:
      return ArrayCopySemantics::kReuseInput;
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Unhandled proto-enum value ", s, ":",
                       proto::ArrayCopySemantics_Name(s)));
  }
}

proto::SingleDeviceShardSemantics ToSingleDeviceShardSemanticsProto(
    SingleDeviceShardSemantics s) {
  switch (s) {
    case SingleDeviceShardSemantics::kAddressableShards:
      return proto::SINGLE_DEVICE_SHARD_SEMANTICS_ADDRESSABLE_SHARDS;
    case SingleDeviceShardSemantics::kAllShards:
      return proto::SINGLE_DEVICE_SHARD_SEMANTICS_ALL_SHARDS;
  }
}

absl::StatusOr<SingleDeviceShardSemantics> FromSingleDeviceShardSemanticsProto(
    proto::SingleDeviceShardSemantics s) {
  switch (s) {
    case proto::SINGLE_DEVICE_SHARD_SEMANTICS_ADDRESSABLE_SHARDS:
      return SingleDeviceShardSemantics::kAddressableShards;
    case proto::SINGLE_DEVICE_SHARD_SEMANTICS_ALL_SHARDS:
      return SingleDeviceShardSemantics::kAllShards;
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Unhandled proto-enum value ", s, ":",
                       proto::SingleDeviceShardSemantics_Name(s)));
  }
}

proto::HashMode ToHashModeProto(Client::HashMode m) {
  switch (m) {
    case Client::HashMode::kPhysical:
      return proto::HASH_MODE_PHYSICAL;
    case Client::HashMode::kLogical:
      return proto::HASH_MODE_LOGICAL;
  }
}

absl::StatusOr<Client::HashMode> FromHashModeProto(proto::HashMode m) {
  switch (m) {
    case proto::HASH_MODE_PHYSICAL:
      return Client::HashMode::kPhysical;
    case proto::HASH_MODE_LOGICAL:
      return Client::HashMode::kLogical;
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Unhandled proto-enum value ", m, ":", proto::HashMode_Name(m)));
  }
}

std::vector<int64_t> FromByteStridesProto(const proto::ByteStrides& strides) {
  std::vector<int64_t> result;
  result.reserve(strides.strides_size());
  for (auto x : strides.strides()) {
    result.push_back(x);
  }
  return result;
}

proto::ByteStrides ToByteStridesProto(const absl::Span<const int64_t> strides) {
  proto::ByteStrides result;
  for (auto x : strides) {
    result.add_strides(x);
  }
  return result;
}

}  // namespace proxy
}  // namespace ifrt
}  // namespace xla
