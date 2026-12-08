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

#include "xla/pjrt/distributed/coordination/key_value_store.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "xla/pjrt/distributed/coordination/coordination_service.pb.h"

namespace xla {

KeyValueStore::~KeyValueStore() {
  absl::MutexLock l(mu_);

  absl::Status cancelled = absl::CancelledError("KeyValueStore destructed");
  for (auto& [key, callbacks] : callbacks_) {
    for (Callback& callback : callbacks) {
      callback(cancelled);
    }
  }
}

absl::Status KeyValueStore::Put(absl::string_view key, absl::string_view value,
                                bool allow_overwrite) {
  std::vector<Callback> callbacks;
  {
    absl::MutexLock l(mu_);
    if (allow_overwrite) {
      data_[key] = value;
    } else {
      auto [it, inserted] = data_.try_emplace(key, value);
      if (!inserted) {
        return absl::AlreadyExistsError(
            absl::StrCat("key ", key, " already exists."));
      }
    }
    callbacks = ExtractCallbacksForKey(key);
  }

  for (Callback& callback : callbacks) {
    callback(value);
  }
  return absl::OkStatus();
}

std::optional<std::string> KeyValueStore::Get(absl::string_view key) {
  absl::MutexLock l(mu_);
  auto it = data_.find(key);
  if (it == data_.end()) {
    return std::nullopt;
  }
  return it->second;
}

absl::StatusOr<std::string> KeyValueStore::IncrementBy(absl::string_view key,
                                                       int64_t increment) {
  std::string result_value;
  std::vector<Callback> callbacks;
  {
    absl::MutexLock l(mu_);
    auto [it, inserted] = data_.try_emplace(key, "0");
    int64_t val;
    if (!absl::SimpleAtoi(it->second, &val)) {
      return absl::FailedPreconditionError(absl::StrFormat(
          "Failed to parse value \"%s\" as an integer.", it->second));
    }
    if ((increment > 0 &&
         val > std::numeric_limits<int64_t>::max() - increment) ||
        (increment < 0 &&
         val < std::numeric_limits<int64_t>::min() - increment)) {
      return absl::OutOfRangeError(absl::StrFormat(
          "Incrementing value %d by %d overflows int64_t.", val, increment));
    }
    it->second = absl::StrCat(val + increment);
    result_value = it->second;
    callbacks = ExtractCallbacksForKey(key);
  }

  for (Callback& callback : callbacks) {
    callback(result_value);
  }
  return result_value;
}

std::vector<xla::coordination::KeyValueEntry> KeyValueStore::GetPrefix(
    absl::string_view prefix) {
  absl::MutexLock l(mu_);

  std::vector<xla::coordination::KeyValueEntry> entries;
  for (auto it = data_.lower_bound(prefix); it != data_.end(); ++it) {
    const auto& [key, value] = *it;
    if (!absl::StartsWith(key, prefix)) {
      break;
    }
    xla::coordination::KeyValueEntry entry;
    entry.set_key(key);
    entry.set_value(value);
    entries.push_back(std::move(entry));
  }
  return entries;
}

void KeyValueStore::Delete(absl::string_view key) {
  absl::MutexLock l(mu_);
  data_.erase(key);
}

void KeyValueStore::DeletePrefix(absl::string_view prefix) {
  absl::MutexLock l(mu_);

  auto begin = data_.lower_bound(prefix);
  auto it = begin;
  for (; it != data_.end(); ++it) {
    const auto& [key, value] = *it;
    if (!absl::StartsWith(key, prefix)) {
      break;
    }
  }
  data_.erase(begin, it);
}

void KeyValueStore::AddCallbackForKey(absl::string_view key,
                                      Callback callback) {
  std::string value;
  {
    absl::MutexLock l(mu_);
    if (auto it = data_.find(key); it != data_.end()) {
      value = it->second;
    } else {
      callbacks_[key].push_back(std::move(callback));
      return;
    }
  }

  callback(value);
}

std::vector<KeyValueStore::Callback> KeyValueStore::ExtractCallbacksForKey(
    absl::string_view key) {
  std::vector<Callback> callbacks;
  if (auto it = callbacks_.find(key); it != callbacks_.end()) {
    callbacks = std::move(it->second);
    callbacks_.erase(it);
  }
  return callbacks;
}

std::string KeyValueStore::NormalizeKey(absl::string_view key) {
  std::string norm_key = std::string(key);
  const char* src = norm_key.c_str();
  std::string::iterator dst = norm_key.begin();

  // Parse all characters
  while (*src) {
    // Skip leading slashes
    while (*src == '/') {
      src++;
    }
    // Copy over all non-slash characters
    while (*src && *src != '/') {
      *dst++ = *src++;
    }
    // Allow one slash at the end of current directory
    if (*src) {
      *dst++ = *src++;
    }
  }
  // If ending with slash, remove the trailing slash
  if (dst > norm_key.begin() && *(dst - 1) == '/') {
    dst--;
  }
  norm_key.resize(dst - norm_key.begin());
  return norm_key;
}

}  // namespace xla
