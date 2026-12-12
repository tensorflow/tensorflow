/* Copyright 2016 The TensorFlow Authors. All Rights Reserved.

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

// Function to read images in GIF format.
//
// The encoded image is passed as an absl::string_view and the pixel buffer as
// an absl::Span, so that the length of a buffer travels with its pointer.

#ifndef TENSORFLOW_CORE_LIB_GIF_GIF_IO_H_
#define TENSORFLOW_CORE_LIB_GIF_GIF_IO_H_

#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tensorflow/core/platform/types.h"

namespace tensorflow {
namespace gif {

// Decodes the GIF data in `srcdata` into RGB frames.
//
// `max_output_bytes` is the size of output the caller accepts, in bytes. The
// output is as large as the number of frames returned times the size of the
// largest frame, with three bytes per pixel. A frame that would bring the
// output past `max_output_bytes` is refused as soon as its size is known,
// before any of its pixel data is read, since giflib would otherwise allocate
// and decode all of it: a file of a few kilobytes can declare frames of
// gigabytes. Nothing is returned in that case, `error_string` says which
// frame was refused, and `output_too_large` is set to true when it is not
// null. `allocate_output` is never asked for more than `max_output_bytes`
// bytes.
//
// `allocate_output` provides the buffer for the frames (frame major, then row,
// then pixel) and receives the number of frames, the width and height of the
// largest frame and the channel count (3). The buffer must have room for
// num_frames * height * width * channels bytes. If it is shorter, decoding
// fails with the reason in `error_string` instead of writing past its end. An
// empty buffer means that the output could not be provided.
//
// Returns the frames, or an empty span on failure, with the reason in
// `error_string`, which stays empty when `allocate_output` returned one.
//
// A frame is returned only if giflib could decode all of its pixels and the
// data blocks that hold them end with the block terminator. If the data is
// defective after at least one complete frame, for example a last frame that
// is cut short or a missing trailer, the complete frames are still returned
// and `error_string` describes the defect.
//
// With `expand_animations` false only the first frame is returned. The output
// still has the size of the largest frame of the file, so the other frames
// are read as well, one row of pixels at a time, and not kept.
absl::Span<uint8_t> Decode(
    absl::string_view srcdata, int64_t max_output_bytes,
    const std::function<absl::Span<uint8_t>(int, int, int, int)>&
        allocate_output,
    std::string* error_string, bool expand_animations = true,
    bool* output_too_large = nullptr);

}  // namespace gif
}  // namespace tensorflow

#endif  // TENSORFLOW_CORE_LIB_GIF_GIF_IO_H_
