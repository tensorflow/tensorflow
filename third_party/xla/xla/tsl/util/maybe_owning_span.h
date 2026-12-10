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

#ifndef XLA_TSL_UTIL_MAYBE_OWNING_SPAN_H_
#define XLA_TSL_UTIL_MAYBE_OWNING_SPAN_H_

#include <cstddef>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/types/span.h"

namespace tsl {

// Holds a read-only contiguous sequence of `T` either as a non-owning view into
// an external buffer or as an owning `std::vector<T>`.
template <typename T>
class MaybeOwningSpan {
  static_assert(!std::is_const_v<T>,
                "MaybeOwningSpan<T> requires a non-const element type T");

 public:
  // Borrows `borrowed`; the underlying buffer must outlive this
  // `MaybeOwningSpan`.
  explicit MaybeOwningSpan(
      absl::Span<const T> borrowed ABSL_ATTRIBUTE_LIFETIME_BOUND)
      : storage_(borrowed) {}
  explicit MaybeOwningSpan(std::vector<T> owned) : storage_(std::move(owned)) {}

  MaybeOwningSpan(const MaybeOwningSpan&) = delete;
  MaybeOwningSpan& operator=(const MaybeOwningSpan&) = delete;
  MaybeOwningSpan(MaybeOwningSpan&&) = default;
  MaybeOwningSpan& operator=(MaybeOwningSpan&&) = default;

  absl::Span<const T> span() const ABSL_ATTRIBUTE_LIFETIME_BOUND {
    return std::visit(
        [](const auto& elements) -> absl::Span<const T> { return elements; },
        storage_);
  }

  // Returns the non-owning view if this `MaybeOwningSpan` borrows an external
  // buffer, or std::nullopt if it owns its elements. The returned span is bound
  // to the lifetime of the underlying borrowed buffer, not to this
  // `MaybeOwningSpan`.
  std::optional<absl::Span<const T>> borrowed() const {
    if (const auto* view = std::get_if<absl::Span<const T>>(&storage_)) {
      return *view;
    }
    return std::nullopt;
  }

  const T* data() const ABSL_ATTRIBUTE_LIFETIME_BOUND { return span().data(); }

  size_t size() const { return span().size(); }
  bool empty() const { return span().empty(); }
  bool is_owned() const {
    return std::holds_alternative<std::vector<T>>(storage_);
  }

  // Returns an owning vector, moving the underlying buffer if owned or copying
  // the viewed elements if borrowed.
  std::vector<T> TakeOwned() && {
    if (std::vector<T>* owned = std::get_if<std::vector<T>>(&storage_)) {
      return std::move(*owned);
    }
    absl::Span<const T> borrowed = std::get<absl::Span<const T>>(storage_);
    return std::vector<T>(borrowed.begin(), borrowed.end());
  }

 private:
  std::variant<absl::Span<const T>, std::vector<T>> storage_;
};

}  // namespace tsl

#endif  // XLA_TSL_UTIL_MAYBE_OWNING_SPAN_H_
