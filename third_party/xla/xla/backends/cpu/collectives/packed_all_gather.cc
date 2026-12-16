/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/backends/cpu/collectives/packed_all_gather.h"

#include <cstddef>
#include <cstring>
#include <optional>

#include "absl/status/status.h"
#include "absl/types/span.h"

namespace xla::cpu {

std::optional<PackedAllGather> PackedAllGather::Create(
    absl::Span<const Buffer> buffers, size_t ranks, size_t scratch_limit) {
  if (ranks == 0 || ranks >= scratch_limit) {
    return std::nullopt;
  }
  const size_t max_packet_bytes = scratch_limit / (ranks + 1);
  PackedAllGather layout;
  layout.ranks_ = ranks;
  layout.offsets_.reserve(buffers.size());
  layout.sizes_.reserve(buffers.size());
  for (const Buffer& buffer : buffers) {
    if (buffer.bytes > max_packet_bytes - layout.packet_bytes_) {
      return std::nullopt;
    }
    layout.offsets_.push_back(layout.packet_bytes_);
    layout.sizes_.push_back(buffer.bytes);
    layout.packet_bytes_ += buffer.bytes;
  }
  return layout;
}

absl::Status PackedAllGather::Pack(absl::Span<const Buffer> buffers,
                                   char* packet) const {
  if (buffers.size() != offsets_.size()) {
    return absl::InvalidArgumentError(
        "PackedAllGather::Pack buffer count mismatch");
  }
  if (packet_bytes_ != 0 && packet == nullptr) {
    return absl::InvalidArgumentError("PackedAllGather::Pack null packet");
  }
  for (size_t i = 0; i < buffers.size(); ++i) {
    const Buffer& buffer = buffers[i];
    if (buffer.bytes != sizes_[i]) {
      return absl::InvalidArgumentError(
          "PackedAllGather::Pack buffer size mismatch");
    }
    if (buffer.bytes != 0 && buffer.input == nullptr) {
      return absl::InvalidArgumentError("PackedAllGather::Pack null input");
    }
  }
  for (size_t i = 0; i < buffers.size(); ++i) {
    const Buffer& buffer = buffers[i];
    if (buffer.bytes != 0) {
      std::memcpy(packet + offsets_[i], buffer.input, buffer.bytes);
    }
  }
  return absl::OkStatus();
}

absl::Status PackedAllGather::Unpack(absl::Span<const Buffer> buffers,
                                     const char* received) const {
  if (buffers.size() != offsets_.size()) {
    return absl::InvalidArgumentError(
        "PackedAllGather::Unpack buffer count mismatch");
  }
  if (receive_bytes() != 0 && received == nullptr) {
    return absl::InvalidArgumentError(
        "PackedAllGather::Unpack null received buffer");
  }
  for (size_t i = 0; i < buffers.size(); ++i) {
    const Buffer& buffer = buffers[i];
    if (buffer.bytes != sizes_[i]) {
      return absl::InvalidArgumentError(
          "PackedAllGather::Unpack buffer size mismatch");
    }
    if (buffer.bytes != 0 && buffer.output == nullptr) {
      return absl::InvalidArgumentError("PackedAllGather::Unpack null output");
    }
  }
  for (size_t i = 0; i < buffers.size(); ++i) {
    const Buffer& buffer = buffers[i];
    if (buffer.bytes == 0) {
      continue;
    }
    for (size_t rank = 0; rank < ranks_; ++rank) {
      auto* destination = static_cast<char*>(buffer.output);
      std::memcpy(destination + rank * buffer.bytes,
                  received + rank * packet_bytes_ + offsets_[i], buffer.bytes);
    }
  }
  return absl::OkStatus();
}

}  // namespace xla::cpu
