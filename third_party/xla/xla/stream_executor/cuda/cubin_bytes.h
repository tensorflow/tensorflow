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

#ifndef XLA_STREAM_EXECUTOR_CUDA_CUBIN_BYTES_H_
#define XLA_STREAM_EXECUTOR_CUDA_CUBIN_BYTES_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/types/span.h"

namespace stream_executor::cuda {

// Holds a CUBIN ELF image either as a non-owning view into an uncompressed
// buffer or as an owning byte vector (for example, after decompressing a
// compressed fatbinary entry).
class CubinBytes {
 public:
  // Borrows `borrowed`; the underlying buffer must outlive this `CubinBytes`.
  explicit CubinBytes(
      absl::Span<const uint8_t> borrowed ABSL_ATTRIBUTE_LIFETIME_BOUND)
      : storage_(borrowed) {}
  explicit CubinBytes(std::vector<uint8_t> owned)
      : storage_(std::move(owned)) {}

  CubinBytes(const CubinBytes&) = delete;
  CubinBytes& operator=(const CubinBytes&) = delete;
  CubinBytes(CubinBytes&&) = default;
  CubinBytes& operator=(CubinBytes&&) = default;

  absl::Span<const uint8_t> span() const ABSL_ATTRIBUTE_LIFETIME_BOUND {
    return std::visit(
        [](const auto& bytes) -> absl::Span<const uint8_t> { return bytes; },
        storage_);
  }

  // Returns the non-owning view if this `CubinBytes` borrows an external
  // buffer, or std::nullopt if it owns its bytes. The returned span is bound to
  // the lifetime of the underlying borrowed buffer, not to this `CubinBytes`.
  std::optional<absl::Span<const uint8_t>> borrowed() const {
    if (const auto* view = std::get_if<absl::Span<const uint8_t>>(&storage_)) {
      return *view;
    }
    return std::nullopt;
  }

  const uint8_t* data() const ABSL_ATTRIBUTE_LIFETIME_BOUND {
    return span().data();
  }

  size_t size() const { return span().size(); }
  bool empty() const { return span().empty(); }
  bool is_owned() const {
    return std::holds_alternative<std::vector<uint8_t>>(storage_);
  }

  // Returns an owning byte vector, moving the underlying buffer if owned or
  // copying the viewed bytes if borrowed.
  std::vector<uint8_t> TakeOwned() && {
    if (std::vector<uint8_t>* owned =
            std::get_if<std::vector<uint8_t>>(&storage_)) {
      return std::move(*owned);
    }
    absl::Span<const uint8_t> borrowed =
        std::get<absl::Span<const uint8_t>>(storage_);
    return std::vector<uint8_t>(borrowed.begin(), borrowed.end());
  }

 private:
  std::variant<absl::Span<const uint8_t>, std::vector<uint8_t>> storage_;
};

}  // namespace stream_executor::cuda

#endif  // XLA_STREAM_EXECUTOR_CUDA_CUBIN_BYTES_H_
