/* Copyright 2015 The TensorFlow Authors. All Rights Reserved.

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

// Functions to read and write images in PNG format.
//
// The advantage over image/codec/png{enc,dec}coder.h is that this library
// supports both 8 and 16 bit images.
//
// Encoded image data is passed as an absl::string_view and pixel data as an
// absl::Span, so that the length of a buffer travels with its pointer. The
// functions refuse a pixel buffer that is too small for the image it is used
// for instead of reading or writing past its end.

#ifndef TENSORFLOW_CORE_LIB_PNG_PNG_IO_H_
#define TENSORFLOW_CORE_LIB_PNG_PNG_IO_H_

#include <string>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tensorflow/core/platform/png.h"
#include "tensorflow/core/platform/stringpiece.h"
#include "tensorflow/core/platform/types.h"

namespace tensorflow {
namespace png {

// Handy container for decoding information and struct pointers
struct DecodeContext {
  // The encoded image, positioned at the first byte libpng has not read yet.
  absl::Span<const uint8_t> data;
  png_structp png_ptr;
  png_infop info_ptr;
  png_uint_32 width, height;
  int num_passes;
  int color_type;
  int bit_depth;
  int channels;
  bool need_to_synthesize_16;
  bool error_condition;
  DecodeContext() : png_ptr(nullptr), info_ptr(nullptr) {}
};

bool DecodeHeader(absl::string_view png_string, int* width, int* height,
                  int* components, int* channel_bit_depth,
                  std::vector<std::pair<std::string, std::string> >* metadata);

// Sample usage for reading PNG:
//
// string png_string;  /* fill with input PNG format data */
// DecodeContext context;
// CHECK(CommonInitDecode(png_string, 3 /*RGB*/, 8 /*uint8*/, &context));
// std::vector<uint8_t> image_buffer(3 * context.width * context.height);
// CHECK(CommonFinishDecode(absl::Span<uint8_t>(image_buffer),
//       3 * context.width /*row_bytes*/, &context));
//
// CommonFinishDecode() decodes context.height rows into `data`, each at
// row_bytes from the previous one. row_bytes has to be at least the size of
// one row, and `data` at least context.height * row_bytes bytes. The function
// returns false without touching the buffer otherwise.
//
// desired_channels may be 0 to detect it from the input.

bool CommonInitDecode(absl::string_view png_string, int desired_channels,
                      int desired_channel_bits, DecodeContext* context);

bool CommonFinishDecode(absl::Span<uint8_t> data, int row_bytes,
                        DecodeContext* context);

// Normally called automatically from CommonFinishDecode.  If CommonInitDecode
// is called but not CommonFinishDecode, call this to clean up.  Safe to call
// extra times.
void CommonFreeDecode(DecodeContext* context);

// Sample usage for writing PNG:
//
// std::vector<uint16_t> image_buffer(width * height);  /* fill with pixels */
// string png_string;
// CHECK(WriteImageToBuffer(
//     absl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(
//         image_buffer.data()), image_buffer.size() * sizeof(uint16_t)),
//     width, height, 2 * width /*row_bytes*/, 1 /*gray*/, 16 /*uint16*/,
//     -1 /*compression*/, &png_string, nullptr));
//
// `image` holds the pixels row after row, each row starting row_bytes after
// the previous one. row_bytes has to be at least the size of one row, which
// is width * num_channels * (channel_bits / 8) bytes. Only the samples are
// read, so `image` has to hold at least (height - 1) * row_bytes +
// width * num_channels * (channel_bits / 8) bytes, and the function returns
// false otherwise.
//
// compression is in [-1,9], where 0 is fast and weak compression, 9 is slow
// and strong, and -1 is the zlib default.

template <typename T>
bool WriteImageToBuffer(
    absl::Span<const uint8_t> image, int width, int height, int row_bytes,
    int num_channels, int channel_bits, int compression, T* png_string,
    const std::vector<std::pair<std::string, std::string> >* metadata);

// Explicit instantiations defined in png_io.cc.
extern template bool WriteImageToBuffer<std::string>(
    absl::Span<const uint8_t> image, int width, int height, int row_bytes,
    int num_channels, int channel_bits, int compression,
    std::string* png_string,
    const std::vector<std::pair<std::string, std::string> >* metadata);
extern template bool WriteImageToBuffer<tstring>(
    absl::Span<const uint8_t> image, int width, int height, int row_bytes,
    int num_channels, int channel_bits, int compression, tstring* png_string,
    const std::vector<std::pair<std::string, std::string> >* metadata);

}  // namespace png
}  // namespace tensorflow

#endif  // TENSORFLOW_CORE_LIB_PNG_PNG_IO_H_
