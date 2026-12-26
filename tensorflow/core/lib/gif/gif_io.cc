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

// Functions to read images in GIF format.

#include "tensorflow/core/lib/gif/gif_io.h"

#include <algorithm>
#include <cstdlib>
#include <limits>

#include "absl/strings/str_cat.h"
#include "gif_lib.h"  // from @gif
#include "tensorflow/core/lib/gtl/cleanup.h"
#include "tensorflow/core/platform/gif.h"
#include "tensorflow/core/platform/logging.h"
#include "tensorflow/core/platform/mem.h"
#include "tensorflow/core/platform/types.h"

namespace tensorflow {
namespace gif {

struct InputBufferInfo {
  const uint8_t* buf;
  int bytes_left;
};

int input_callback(GifFileType* gif_file, GifByteType* buf, int size) {
  InputBufferInfo* const info =
      reinterpret_cast<InputBufferInfo*>(gif_file->UserData);
  if (info != nullptr) {
    if (size > info->bytes_left) size = info->bytes_left;
    memcpy(buf, info->buf, size);
    info->buf += size;
    info->bytes_left -= size;
    return size;
  }
  return 0;
}

static const char* GifErrorStringNonNull(int error_code) {
  const char* error_string = GifErrorString(error_code);
  if (error_string == nullptr) {
    return "Unknown error";
  }
  return error_string;
}

namespace {

// Drops the frame that DGifGetImageDesc() counted last.
//
// DGifGetImageDesc() adds a frame to SavedImages and counts it in ImageCount
// before any of its pixel data has been read. The color table copy it made for
// the frame is released here because DGifCloseFile() only walks frames below
// ImageCount.
void DiscardLastFrame(GifFileType* gif_file) {
  SavedImage& frame = gif_file->SavedImages[gif_file->ImageCount - 1];
  std::free(frame.RasterBits);
  frame.RasterBits = nullptr;
  GifFreeMapObject(frame.ImageDesc.ColorMap);
  frame.ImageDesc.ColorMap = nullptr;
  --gif_file->ImageCount;
}

// Sets the error of `gif_file` to `error` when giflib left none, so that a
// failure always has a reason in GifFileType::Error.
void SetErrorIfNone(GifFileType* gif_file, int error) {
  if (gif_file->Error == D_GIF_SUCCEEDED) {
    gif_file->Error = error;
  }
}

// Reads the descriptor and the pixel data of the next frame, which
// DGifGetImageDesc() counts in ImageCount as soon as it has parsed the
// descriptor. Returns false if the frame could not be read completely, block
// terminator included, in which case the frame is dropped again.
bool ReadFrame(GifFileType* gif_file) {
  if (DGifGetImageDesc(gif_file) != GIF_OK) {
    return false;
  }
  SavedImage* const frame = &gif_file->SavedImages[gif_file->ImageCount - 1];
  const int width = frame->ImageDesc.Width;
  const int height = frame->ImageDesc.Height;
  if (width <= 0 || height <= 0 ||
      width > std::numeric_limits<int>::max() / height) {
    gif_file->Error = D_GIF_ERR_IMAGE_DEFECT;
    DiscardLastFrame(gif_file);
    return false;
  }
  const int image_size = width * height;
  // DGifCloseFile() releases RasterBits with free(). The buffer is zeroed so
  // that no pixel of a frame can hold stale heap contents whatever happens
  // after this point.
  frame->RasterBits = static_cast<unsigned char*>(std::calloc(image_size, 1));
  if (frame->RasterBits == nullptr) {
    gif_file->Error = D_GIF_ERR_NOT_ENOUGH_MEM;
    DiscardLastFrame(gif_file);
    return false;
  }

  bool complete;
  if (frame->ImageDesc.Interlace) {
    // The rows arrive in four passes: every 8th starting at 0, every 8th
    // starting at 4, every 4th starting at 2 and every 2nd starting at 1.
    static const int kRowOffset[] = {0, 4, 2, 1};
    static const int kRowStep[] = {8, 8, 4, 2};
    complete = true;
    for (int pass = 0; pass < 4 && complete; ++pass) {
      for (int row = kRowOffset[pass]; row < height; row += kRowStep[pass]) {
        if (DGifGetLine(gif_file, frame->RasterBits + row * width, width) !=
            GIF_OK) {
          complete = false;
          break;
        }
      }
    }
  } else {
    complete = DGifGetLine(gif_file, frame->RasterBits, image_size) == GIF_OK;
  }
  if (!complete) {
    DiscardLastFrame(gif_file);
    return false;
  }

  // The extensions read since the previous frame, the graphic control
  // extension in particular, belong to this one.
  if (gif_file->ExtensionBlocks != nullptr) {
    frame->ExtensionBlocks = gif_file->ExtensionBlocks;
    frame->ExtensionBlockCount = gif_file->ExtensionBlockCount;
    gif_file->ExtensionBlocks = nullptr;
    gif_file->ExtensionBlockCount = 0;
  }
  return true;
}

// Reads one extension record into gif_file->ExtensionBlocks. Each data
// sub-block arrives from giflib as its length followed by that many bytes.
bool ReadExtension(GifFileType* gif_file) {
  int function;
  GifByteType* data;
  if (DGifGetExtension(gif_file, &function, &data) != GIF_OK) {
    return false;
  }
  if (data != nullptr &&
      GifAddExtensionBlock(&gif_file->ExtensionBlockCount,
                           &gif_file->ExtensionBlocks, function, data[0],
                           &data[1]) != GIF_OK) {
    SetErrorIfNone(gif_file, D_GIF_ERR_NOT_ENOUGH_MEM);
    return false;
  }
  // DGifGetExtension() read the first sub-block. An extension without any
  // sub-block ends right there and the next byte is the next record;
  // DGifSlurp() asks for one more block anyway and loses that record.
  while (data != nullptr) {
    if (DGifGetExtensionNext(gif_file, &data) != GIF_OK) {
      return false;
    }
    if (data != nullptr &&
        GifAddExtensionBlock(&gif_file->ExtensionBlockCount,
                             &gif_file->ExtensionBlocks,
                             CONTINUE_EXT_FUNC_CODE, data[0],
                             &data[1]) != GIF_OK) {
      SetErrorIfNone(gif_file, D_GIF_ERR_NOT_ENOUGH_MEM);
      return false;
    }
  }
  return true;
}

// Reads every record of |gif_file| into gif_file->SavedImages, which is what
// giflib's DGifSlurp() does, except that a frame whose pixel data could not
// be read completely is dropped instead of staying counted.
//
// giflib counts a frame in ImageCount as soon as DGifGetImageDesc() has
// parsed its descriptor. If the pixel data that follows is cut short, the
// undecoded part of the frame's RasterBits is never written, which is
// uninitialized heap memory. giflib 5.2.2 drops such a frame itself and the
// copy bundled with TensorFlow is patched to do the same, but a build against
// a system giflib of 5.2.1 or older keeps it, and nothing in GifFileType
// tells the two apart. Reading the records here keeps the frame accounting
// the same for every giflib version.
//
// Returns GIF_ERROR when a record could not be read, as DGifSlurp() does.
// Records after that point are not read, and ImageCount is the number of
// frames that were decoded completely.
int SlurpCompleteFrames(GifFileType* gif_file) {
  gif_file->ExtensionBlocks = nullptr;
  gif_file->ExtensionBlockCount = 0;

  GifRecordType record_type;
  do {
    if (DGifGetRecordType(gif_file, &record_type) != GIF_OK) {
      SetErrorIfNone(gif_file, D_GIF_ERR_READ_FAILED);
      return GIF_ERROR;
    }
    switch (record_type) {
      case IMAGE_DESC_RECORD_TYPE:
        if (!ReadFrame(gif_file)) {
          SetErrorIfNone(gif_file, D_GIF_ERR_IMAGE_DEFECT);
          return GIF_ERROR;
        }
        break;
      case EXTENSION_RECORD_TYPE:
        if (!ReadExtension(gif_file)) {
          SetErrorIfNone(gif_file, D_GIF_ERR_READ_FAILED);
          return GIF_ERROR;
        }
        break;
      case TERMINATE_RECORD_TYPE:
        break;
      default:  // Should be trapped by DGifGetRecordType().
        break;
    }
  } while (record_type != TERMINATE_RECORD_TYPE);

  if (gif_file->ImageCount == 0) {
    gif_file->Error = D_GIF_ERR_NO_IMAG_DSCR;
    return GIF_ERROR;
  }
  return GIF_OK;
}

}  // namespace

uint8_t* Decode(
    const void* srcdata, int datasize,
    const std::function<uint8_t*(int, int, int, int)>& allocate_output,
    std::string* error_string, bool expand_animations) {
  int error_code = D_GIF_SUCCEEDED;
  InputBufferInfo info = {reinterpret_cast<const uint8_t*>(srcdata), datasize};
  /// NOTE: After this, gif file is mostly not initialized!
  GifFileType* gif_file =
      DGifOpen(static_cast<void*>(&info), &input_callback, &error_code);
  const auto cleanup = gtl::MakeCleanup([gif_file]() {
    int error_code = D_GIF_SUCCEEDED;
    if (gif_file && DGifCloseFile(gif_file, &error_code) != GIF_OK) {
      LOG(WARNING) << "Fail to close gif file, reason: "
                   << GifErrorStringNonNull(error_code);
    }
  });
  if (error_code != D_GIF_SUCCEEDED) {
    *error_string = absl::StrCat("failed to open gif file: ",
                                 GifErrorStringNonNull(error_code));
    return nullptr;
  }

  // Reject implausibly large logical-screen sizes before reading the frames.
  // Note that giflib allocates RasterBits per frame (from each frame's
  // ImageDesc), and the output tensor is sized from the frames, not from the
  // logical screen, so this is only a cheap early rejection of pathological
  // headers; the op-level check on the total output size is the actual
  // allocation bound. A 0x0 logical screen is valid (the output uses the
  // frame sizes), so only the upper bound is enforced here.
  {
    const int64_t screen_w = static_cast<int64_t>(gif_file->SWidth);
    const int64_t screen_h = static_cast<int64_t>(gif_file->SHeight);
    const int64_t screen_bytes = screen_w * screen_h * 3;
    if (screen_bytes >= (1LL << 30)) {
      *error_string = absl::StrCat(
          "GIF logical screen too large: ", gif_file->SWidth, "x",
          gif_file->SHeight, ". Canvas must be less than 2^30 bytes (RGB)");
      return nullptr;
    }
  }

  if (SlurpCompleteFrames(gif_file) != GIF_OK) {
    *error_string = absl::StrCat("failed to slurp gif file: ",
                                 GifErrorStringNonNull(gif_file->Error));
    // The frames decoded before the error are complete and can still be used.
    if (gif_file->ImageCount <= 0) {
      return nullptr;
    }
    LOG(ERROR) << *error_string;
  }
  int target_num_frames = gif_file->ImageCount;

  if (target_num_frames <= 0) {
    *error_string = "gif file does not contain any image";
    return nullptr;
  }

  // Don't request more memory than needed for each frame, preventing OOM
  int max_frame_width = 0;
  int max_frame_height = 0;
  for (int k = 0; k < target_num_frames; k++) {
    SavedImage* si = &gif_file->SavedImages[k];
    if (max_frame_height < si->ImageDesc.Height)
      max_frame_height = si->ImageDesc.Height;
    if (max_frame_width < si->ImageDesc.Width)
      max_frame_width = si->ImageDesc.Width;
  }

  const int width = max_frame_width;
  const int height = max_frame_height;
  const int channel = 3;
  if (!expand_animations) target_num_frames = 1;

  uint8_t* const dstdata =
      allocate_output(target_num_frames, width, height, channel);
  if (!dstdata) return nullptr;
  for (int64_t k = 0; k < target_num_frames; k++) {
    uint8_t* this_dst = dstdata + k * width * channel * height;

    SavedImage* this_image = &gif_file->SavedImages[k];
    GifImageDesc* img_desc = &this_image->ImageDesc;

    // The Graphics Control Block tells us which index in the color map
    // correspond to "transparent color", i.e. no need to update the pixel
    // on the canvas. The "transparent color index" is specific to each
    // sub-frame.
    GraphicsControlBlock gcb;
    DGifSavedExtensionToGCB(gif_file, k, &gcb);

    int imgLeft = img_desc->Left;
    int imgTop = img_desc->Top;
    int imgRight = img_desc->Left + img_desc->Width;
    int imgBottom = img_desc->Top + img_desc->Height;

    if (k > 0) {
      uint8_t* last_dst = dstdata + (k - 1) * width * channel * height;
      for (int64_t i = 0; i < height; ++i) {
        uint8_t* p_dst = this_dst + i * width * channel;
        uint8_t* l_dst = last_dst + i * width * channel;
        for (int64_t j = 0; j < width; ++j) {
          p_dst[j * channel + 0] = l_dst[j * channel + 0];
          p_dst[j * channel + 1] = l_dst[j * channel + 1];
          p_dst[j * channel + 2] = l_dst[j * channel + 2];
        }
      }
    }

    if (img_desc->Left != 0 || img_desc->Top != 0 || img_desc->Width != width ||
        img_desc->Height != height) {
      // If the first frame does not fill the entire canvas then fill the
      // unoccupied canvas with zeros (black).
      if (k == 0) {
        for (int64_t i = 0; i < height; ++i) {
          uint8_t* p_dst = this_dst + i * width * channel;
          for (int64_t j = 0; j < width; ++j) {
            p_dst[j * channel + 0] = 0;
            p_dst[j * channel + 1] = 0;
            p_dst[j * channel + 2] = 0;
          }
        }
      }

      imgLeft = std::max(imgLeft, 0);
      imgTop = std::max(imgTop, 0);
      imgRight = std::min(imgRight, width);
      imgBottom = std::min(imgBottom, height);
    }

    ColorMapObject* color_map = this_image->ImageDesc.ColorMap
                                    ? this_image->ImageDesc.ColorMap
                                    : gif_file->SColorMap;
    if (color_map == nullptr) {
      *error_string = absl::StrCat("missing color map for frame ", k);
      return nullptr;
    }

    for (int64_t i = imgTop; i < imgBottom; ++i) {
      uint8_t* p_dst = this_dst + i * width * channel;
      for (int64_t j = imgLeft; j < imgRight; ++j) {
        GifByteType color_index =
            this_image->RasterBits[(i - img_desc->Top) * (img_desc->Width) +
                                   (j - img_desc->Left)];

        if (color_index == gcb.TransparentColor) {
          // Use the pixel from the previous frame, or 0 if there was no
          // previous frame.
          if (k == 0) {
            p_dst[j * channel + 0] = 0;
            p_dst[j * channel + 1] = 0;
            p_dst[j * channel + 2] = 0;
          }
          continue;
        }

        if (color_index >= color_map->ColorCount) {
          *error_string = absl::StrCat("found color index ", color_index,
                                       " outside of color map range ",
                                       color_map->ColorCount);
          return nullptr;
        }

        const GifColorType& gif_color = color_map->Colors[color_index];
        p_dst[j * channel + 0] = gif_color.Red;
        p_dst[j * channel + 1] = gif_color.Green;
        p_dst[j * channel + 2] = gif_color.Blue;
      }
    }
  }

  return dstdata;
}

}  // namespace gif
}  // namespace tensorflow
