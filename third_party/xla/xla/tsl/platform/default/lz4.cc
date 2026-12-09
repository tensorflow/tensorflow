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

#include "xla/tsl/platform/lz4.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

#include "lz4.h"  // NOLINT(build/include)
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"

namespace tsl::lz4 {

namespace {
bool SpansOverlap(absl::Span<const uint8_t> a, absl::Span<const uint8_t> b) {
  if (a.empty() || b.empty()) {
    return false;
  }
  std::less<const uint8_t*> less;
  return less(a.data(), b.data() + b.size()) &&
         less(b.data(), a.data() + a.size());
}
}  // namespace

absl::StatusOr<std::vector<uint8_t>> CompressBlock(
    absl::Span<const uint8_t> input) {
  if (input.size() > static_cast<size_t>(LZ4_MAX_INPUT_SIZE)) {
    return absl::InvalidArgumentError(
        absl::StrCat("LZ4 block input size (", input.size(),
                     ") exceeds maximum (", LZ4_MAX_INPUT_SIZE, ")"));
  }
  const int max_output_size = LZ4_compressBound(static_cast<int>(input.size()));
  if (max_output_size <= 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("LZ4_compressBound failed for input size ", input.size()));
  }
  std::vector<uint8_t> output(static_cast<size_t>(max_output_size));
  const char empty_sentinel = 0;
  const char* src = input.empty() ? &empty_sentinel
                                  : reinterpret_cast<const char*>(input.data());
  const int compressed_size =
      LZ4_compress_default(src, reinterpret_cast<char*>(output.data()),
                           static_cast<int>(input.size()), max_output_size);
  if (compressed_size <= 0) {
    return absl::InternalError("LZ4 block compression failed");
  }
  output.resize(static_cast<size_t>(compressed_size));
  return output;
}

absl::StatusOr<size_t> DecompressBlock(absl::Span<const uint8_t> compressed,
                                       absl::Span<uint8_t> output) {
  constexpr size_t kMaxSize =
      static_cast<size_t>(std::numeric_limits<int>::max());
  if (compressed.size() > kMaxSize) {
    return absl::InvalidArgumentError(
        absl::StrCat("LZ4 compressed block size (", compressed.size(),
                     ") exceeds maximum (", kMaxSize, ")"));
  }
  if (output.size() > kMaxSize) {
    return absl::InvalidArgumentError(
        absl::StrCat("LZ4 output buffer size (", output.size(),
                     ") exceeds maximum (", kMaxSize, ")"));
  }
  if (SpansOverlap(compressed, output)) {
    return absl::InvalidArgumentError(
        "LZ4 compressed and output buffers must not overlap");
  }
  const char empty_src = 0;
  char empty_dst = 0;
  const char* src = compressed.empty()
                        ? &empty_src
                        : reinterpret_cast<const char*>(compressed.data());
  char* dst =
      output.empty() ? &empty_dst : reinterpret_cast<char*>(output.data());
  const int result =
      LZ4_decompress_safe(src, dst, static_cast<int>(compressed.size()),
                          static_cast<int>(output.size()));
  if (result < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "LZ4 block decompression failed with error code ", result));
  }
  return static_cast<size_t>(result);
}

}  // namespace tsl::lz4
