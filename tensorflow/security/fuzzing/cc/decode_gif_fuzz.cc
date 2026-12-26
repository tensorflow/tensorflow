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

// Fuzzer for tensorflow::gif::Decode (underlying decoder for
// tf.image.decode_gif).
//
// This fuzzer exercises the GIF decoder directly, without going through the
// TF op layer, to catch memory-safety issues (OOM, buffer overflow, etc.)
// in the giflib wrapper code.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "fuzztest/fuzztest.h"
#include "tensorflow/core/lib/gif/gif_io.h"

namespace {

void FuzzDecodeGif(absl::string_view data) {
  std::string error_string;
  // Allocate at most 256 MB of output to avoid OOM in the fuzzer itself.
  // The cap is handed to gif::Decode as well, which refuses a frame that would
  // bring the output past it before reading the pixel data of that frame, so
  // a small input cannot make the decoder allocate frames of any size while
  // the file is read.
  constexpr int64_t kMaxFuzzerAlloc = 256 * 1024 * 1024;  // 256 MB

  std::vector<uint8_t> output;
  auto allocate_output = [&](int num_frames, int width, int height,
                             int channels) -> absl::Span<uint8_t> {
    int64_t total =
        static_cast<int64_t>(num_frames) * width * height * channels;
    if (total <= 0 || total > kMaxFuzzerAlloc) {
      return absl::Span<uint8_t>();
    }
    output.resize(static_cast<size_t>(total));
    return absl::MakeSpan(output);
  };

  tensorflow::gif::Decode(data, kMaxFuzzerAlloc, allocate_output, &error_string,
                          /*expand_animations=*/true);
}

FUZZ_TEST(TF_GIF_FUZZING, FuzzDecodeGif);

}  // namespace
