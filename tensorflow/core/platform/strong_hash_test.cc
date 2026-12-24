/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/core/platform/strong_hash.h"

#include <cstddef>
#include <cstdint>
#include <string>

#include "absl/strings/string_view.h"
#include "tensorflow/core/platform/test.h"

namespace tensorflow {
namespace {

TEST(StrongHashTest, ViewMatchesStrongKeyedHash) {
  const uint64_t key[2] = {0x0706050403020100ULL, 0x0F0E0D0C0B0A0908ULL};

  const absl::string_view null_empty;
  EXPECT_EQ(null_empty.data(), nullptr);
  EXPECT_EQ(StrongKeyedHashView(key, null_empty),
            StrongKeyedHash(key, std::string()));
  EXPECT_EQ(StrongKeyedHashView(key, ""), StrongKeyedHash(key, std::string()));

  std::string payload;
  for (size_t size = 0; size <= 64; ++size) {
    EXPECT_EQ(StrongKeyedHashView(key, payload), StrongKeyedHash(key, payload))
        << "size=" << size;
    payload.push_back(static_cast<char>((size * 37u) ^ 0x80u));
  }

  const std::string with_nul("prefix\0a\0b\xffsuffix", 17);
  const absl::string_view slice = absl::string_view(with_nul).substr(6, 5);
  EXPECT_EQ(StrongKeyedHashView(key, slice),
            StrongKeyedHash(key, std::string(slice)));
}

}  // namespace
}  // namespace tensorflow
