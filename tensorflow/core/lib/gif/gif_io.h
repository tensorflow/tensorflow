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

// Functions to read and write images in GIF format.
//
// The advantage over image/codec/png{enc,dec}oder.h is that this library
// supports both 8 and 16 bit images.
//
// The decoding routine accepts binary image data as a StringPiece.  These are
// implicitly constructed from strings or char* so they're completely
// transparent to the caller.  They're also very cheap to construct so this
// doesn't introduce any additional overhead.
//
// The primary benefit of StringPieces being, in this case, that APIs already
// returning StringPieces (e.g., Bigtable Scanner) or Cords (e.g., IOBuffer;
// only when they're flat, though) or protocol buffer fields typed to either of
// these can be decoded without copying the data into a C++ string.

#ifndef TENSORFLOW_CORE_LIB_GIF_GIF_IO_H_
#define TENSORFLOW_CORE_LIB_GIF_GIF_IO_H_

#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "tensorflow/core/lib/core/stringpiece.h"
#include "tensorflow/core/platform/types.h"

namespace tensorflow {
namespace gif {

// Decodes the GIF data at `srcdata` (`datasize` bytes) into RGB frames.
//
// `allocate_output` provides the buffer for the frames (frame major, then row,
// then pixel) and receives the number of frames, the width and height of the
// largest frame and the channel count (3). The buffer is returned on success
// and nullptr on failure, with the reason in `error_string`, which stays
// empty when `allocate_output` returned nullptr.
//
// A frame is returned only if giflib could decode all of its pixels and the
// data blocks that hold them end with the block terminator. If the data is
// defective after at least one complete frame, for example a last frame that
// is cut short or a missing trailer, the complete frames are still returned
// and `error_string` describes the defect.
uint8_t* Decode(
    const void* srcdata, int datasize,
    const std::function<uint8_t*(int, int, int, int)>& allocate_output,
    std::string* error_string, bool expand_animations = true);

}  // namespace gif
}  // namespace tensorflow

#endif  // TENSORFLOW_CORE_LIB_GIF_GIF_IO_H_
