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
#include <array>
#include <cstdlib>
#include <limits>
#include <vector>

#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "gif_lib.h"  // from @gif
#include "tensorflow/core/lib/gtl/cleanup.h"
#include "tensorflow/core/platform/gif.h"
#include "tensorflow/core/platform/logging.h"
#include "tensorflow/core/platform/mem.h"
#include "tensorflow/core/platform/types.h"

// The code below is held to the Safe Buffers programming model: with the
// unsafe buffer usage warning of clang enabled on the command line, the
// pragma below makes pointer arithmetic on the encoded data or on the pixel
// buffers an error here. The warning is not enabled on the target because
// the headers included above are not free of unsafe pointer arithmetic yet,
// and an include has to go above this point for the same reason. Clang runs
// the analysis only when the warning is enabled on the command line, so a
// build without it does not get this check.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic error "-Wunsafe-buffer-usage"
#endif

namespace tensorflow {
namespace gif {

struct InputBufferInfo {
  // The encoded GIF, positioned at the first byte giflib has not read yet.
  absl::Span<const uint8_t> data;
};

int input_callback(GifFileType* gif_file, GifByteType* buf, int size) {
  InputBufferInfo* const info =
      reinterpret_cast<InputBufferInfo*>(gif_file->UserData);
  if (info != nullptr) {
    const size_t bytes_to_copy =
        std::min<size_t>(std::max(size, 0), info->data.size());
    std::copy_n(info->data.begin(), bytes_to_copy, buf);
    info->data = info->data.subspan(bytes_to_copy);
    return static_cast<int>(bytes_to_copy);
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

// The frames giflib has counted so far, in file order.
absl::Span<SavedImage> CountedFrames(const GifFileType* gif_file) {
  return absl::Span<SavedImage>(gif_file->SavedImages,
                                static_cast<size_t>(gif_file->ImageCount));
}

// Drops the frame that DGifGetImageDesc() counted last.
//
// DGifGetImageDesc() adds a frame to SavedImages and counts it in ImageCount
// before any of its pixel data has been read. The color table copy it made for
// the frame is released here because DGifCloseFile() only walks frames below
// ImageCount.
void DiscardLastFrame(GifFileType* gif_file) {
  SavedImage& frame = CountedFrames(gif_file).back();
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

// The output of the frames read so far. Every frame is written into the size
// of the largest one, so the output is that size times the number of frames
// returned.
struct OutputShape {
  // The number of frames that will be returned.
  int num_frames = 0;
  // The largest width and height among the frames read so far.
  int max_width = 0;
  int max_height = 0;

  // The size of the output in bytes, with three bytes per pixel.
  int64_t bytes() const {
    return static_cast<int64_t>(num_frames) * max_width * max_height * 3;
  }
};

// What ReadFrame() made of a frame.
enum class FrameRead {
  // The frame was read completely, block terminator included.
  kComplete,
  // The frame would bring the output past `max_output_bytes`. None of its
  // pixel data was read, and it is not counted.
  kTooLarge,
  // The frame could not be read completely, and is not counted.
  kDefective,
};

// Reads the image record that follows, which becomes the frame that
// DGifGetImageDesc() counted last.
//
// With `returned` false the pixel data is decoded and dropped again, one row
// at a time. Such a frame is not part of the output, but its size still
// counts, since the output has the size of the largest frame of the file, and
// its data is read like the data of any other frame, so a defect in it is
// seen.
//
// Every frame counts towards the output with the size of the largest one, as
// in the output buffer. A frame that would bring the output past
// `max_output_bytes` is refused as soon as its size is known, before any of
// its pixel data is read: giflib allocates and decodes the whole frame
// otherwise. `shape` is the output before this frame, and it is updated when
// the frame was read completely. The frame is dropped in the other two cases,
// and `error` says which frame was refused when its size was the reason.
FrameRead ReadFrame(GifFileType* gif_file, bool returned,
                    int64_t max_output_bytes, OutputShape* shape,
                    std::string* error) {
  if (DGifGetImageDesc(gif_file) != GIF_OK) {
    return FrameRead::kDefective;
  }
  SavedImage& frame = CountedFrames(gif_file).back();
  const int width = frame.ImageDesc.Width;
  const int height = frame.ImageDesc.Height;
  if (width <= 0 || height <= 0 ||
      width > std::numeric_limits<int>::max() / height) {
    gif_file->Error = D_GIF_ERR_IMAGE_DEFECT;
    DiscardLastFrame(gif_file);
    return FrameRead::kDefective;
  }
  OutputShape with_frame = *shape;
  if (returned) {
    ++with_frame.num_frames;
  }
  with_frame.max_width = std::max(with_frame.max_width, width);
  with_frame.max_height = std::max(with_frame.max_height, height);
  if (with_frame.bytes() > max_output_bytes) {
    *error = absl::StrCat("frame ", gif_file->ImageCount - 1, " is ", width,
                          "x", height, " pixels, which brings the output to ",
                          with_frame.bytes(), " bytes as RGB, more than the ",
                          max_output_bytes, " bytes accepted");
    DiscardLastFrame(gif_file);
    return FrameRead::kTooLarge;
  }

  bool complete;
  if (returned) {
    const int image_size = width * height;
    // DGifCloseFile() releases RasterBits with free(). The buffer is zeroed so
    // that no pixel of a frame can hold stale heap contents whatever happens
    // after this point.
    frame.RasterBits = static_cast<unsigned char*>(std::calloc(image_size, 1));
    if (frame.RasterBits == nullptr) {
      gif_file->Error = D_GIF_ERR_NOT_ENOUGH_MEM;
      DiscardLastFrame(gif_file);
      return FrameRead::kDefective;
    }
    const absl::Span<GifByteType> raster(frame.RasterBits, image_size);

    if (frame.ImageDesc.Interlace) {
      // The rows arrive in four passes: every 8th starting at 0, every 8th
      // starting at 4, every 4th starting at 2 and every 2nd starting at 1.
      static constexpr std::array<int, 4> kRowOffset = {0, 4, 2, 1};
      static constexpr std::array<int, 4> kRowStep = {8, 8, 4, 2};
      complete = true;
      for (int pass = 0; pass < 4 && complete; ++pass) {
        for (int row = kRowOffset[pass]; row < height; row += kRowStep[pass]) {
          if (DGifGetLine(
                  gif_file,
                  raster.subspan(static_cast<size_t>(row) * width, width)
                      .data(),
                  width) != GIF_OK) {
            complete = false;
            break;
          }
        }
      }
    } else {
      complete = DGifGetLine(gif_file, raster.data(), image_size) == GIF_OK;
    }
  } else {
    // One row of the frame is held at a time.
    std::vector<GifByteType> row(width);
    complete = true;
    for (int i = 0; i < height && complete; ++i) {
      complete = DGifGetLine(gif_file, row.data(), width) == GIF_OK;
    }
  }
  if (!complete) {
    DiscardLastFrame(gif_file);
    return FrameRead::kDefective;
  }
  *shape = with_frame;

  // The extensions read since the previous frame, the graphic control
  // extension in particular, belong to this one.
  if (gif_file->ExtensionBlocks != nullptr) {
    frame.ExtensionBlocks = gif_file->ExtensionBlocks;
    frame.ExtensionBlockCount = gif_file->ExtensionBlockCount;
    gif_file->ExtensionBlocks = nullptr;
    gif_file->ExtensionBlockCount = 0;
  }
  return FrameRead::kComplete;
}

// Copies one data sub-block of an extension record into
// gif_file->ExtensionBlocks. giflib keeps the sub-block in a buffer of its
// own, as its length byte followed by that many bytes. Returns false if the
// block could not be added.
bool AddExtensionData(GifFileType* gif_file, int function, GifByteType* data) {
  // Reading one element through a plain pointer is safe under the warning.
  const unsigned int length = *data;
  const absl::Span<GifByteType> sub_block(data, 1 + length);
  return GifAddExtensionBlock(&gif_file->ExtensionBlockCount,
                              &gif_file->ExtensionBlocks, function, length,
                              sub_block.subspan(1).data()) == GIF_OK;
}

// Reads one extension record into gif_file->ExtensionBlocks. Each data
// sub-block arrives from giflib as its length followed by that many bytes.
bool ReadExtension(GifFileType* gif_file) {
  int function;
  GifByteType* data;
  if (DGifGetExtension(gif_file, &function, &data) != GIF_OK) {
    return false;
  }
  if (data != nullptr && !AddExtensionData(gif_file, function, data)) {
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
        !AddExtensionData(gif_file, CONTINUE_EXT_FUNC_CODE, data)) {
      SetErrorIfNone(gif_file, D_GIF_ERR_NOT_ENOUGH_MEM);
      return false;
    }
  }
  return true;
}

// The result of reading the records of a file.
struct RecordRead {
  // False when a record could not be read. The frames before that record
  // were read completely and stay counted.
  bool ok = true;
  // True when the frame that stopped the reading would have brought the
  // output past the size the caller accepts. Nothing of that frame was read
  // beyond its descriptor.
  bool output_too_large = false;
};

// Reads every record of |gif_file| into gif_file->SavedImages, which is what
// giflib's DGifSlurp() does, with two differences: a frame whose pixel data
// could not be read completely is dropped instead of staying counted, and a
// frame that would bring the output past `max_output_bytes` is not read.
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
// With `all_frames` false only the first frame is returned, so only that one
// keeps its pixel data. The other frames are read as well, since the output
// has the size of the largest frame of the file.
//
// The records are read up to the first one that fails, as with DGifSlurp(),
// and ImageCount is then the number of frames that were read completely
// before it. The fields of the result tell the two kinds of failure apart:
// `ok` is false in both, and `output_too_large` says that the size of the
// output and not the data was the reason, in which case `error` names the
// frame that was refused.
RecordRead ReadRecords(GifFileType* gif_file, int64_t max_output_bytes,
                       bool all_frames, std::string* error) {
  gif_file->ExtensionBlocks = nullptr;
  gif_file->ExtensionBlockCount = 0;

  RecordRead read;
  OutputShape shape;

  GifRecordType record_type;
  do {
    if (DGifGetRecordType(gif_file, &record_type) != GIF_OK) {
      SetErrorIfNone(gif_file, D_GIF_ERR_READ_FAILED);
      read.ok = false;
      return read;
    }
    switch (record_type) {
      case IMAGE_DESC_RECORD_TYPE: {
        const bool returned = all_frames || gif_file->ImageCount == 0;
        const FrameRead frame_read =
            ReadFrame(gif_file, returned, max_output_bytes, &shape, error);
        if (frame_read != FrameRead::kComplete) {
          if (frame_read == FrameRead::kDefective) {
            SetErrorIfNone(gif_file, D_GIF_ERR_IMAGE_DEFECT);
          }
          read.ok = false;
          read.output_too_large = frame_read == FrameRead::kTooLarge;
          return read;
        }
        break;
      }
      case EXTENSION_RECORD_TYPE:
        if (!ReadExtension(gif_file)) {
          SetErrorIfNone(gif_file, D_GIF_ERR_READ_FAILED);
          read.ok = false;
          return read;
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
    read.ok = false;
  }
  return read;
}

}  // namespace

absl::Span<uint8_t> Decode(
    absl::string_view srcdata, int64_t max_output_bytes,
    const std::function<absl::Span<uint8_t>(int, int, int, int)>&
        allocate_output,
    std::string* error_string, bool expand_animations, bool* output_too_large) {
  if (output_too_large != nullptr) {
    *output_too_large = false;
  }
  int error_code = D_GIF_SUCCEEDED;
  InputBufferInfo info = {absl::Span<const uint8_t>(
      reinterpret_cast<const uint8_t*>(srcdata.data()), srcdata.size())};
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
    return {};
  }

  // Reject implausibly large logical-screen sizes before reading the frames.
  // Note that giflib allocates RasterBits per frame (from each frame's
  // ImageDesc), and the output tensor is sized from the frames, not from the
  // logical screen, so this is only a cheap early rejection of pathological
  // headers. The bound that holds while the frames are read is
  // `max_output_bytes`, which ReadFrame() checks before the pixel data of a
  // frame is read. A 0x0 logical screen is valid (the output uses the frame
  // sizes), so only the upper bound is enforced here.
  {
    const int64_t screen_w = static_cast<int64_t>(gif_file->SWidth);
    const int64_t screen_h = static_cast<int64_t>(gif_file->SHeight);
    const int64_t screen_bytes = screen_w * screen_h * 3;
    if (screen_bytes >= (1LL << 30)) {
      *error_string = absl::StrCat(
          "GIF logical screen too large: ", gif_file->SWidth, "x",
          gif_file->SHeight, ". Canvas must be less than 2^30 bytes (RGB)");
      return {};
    }
  }

  std::string read_error;
  const RecordRead read =
      ReadRecords(gif_file, max_output_bytes, expand_animations, &read_error);
  if (output_too_large != nullptr) {
    *output_too_large = read.output_too_large;
  }
  if (!read.ok) {
    *error_string = read.output_too_large
                        ? read_error
                        : absl::StrCat("failed to slurp gif file: ",
                                       GifErrorStringNonNull(gif_file->Error));
    // The frames before a defect of the data are complete and can still be
    // used, as before. A frame beyond the output size is not a defect of the
    // data, and the frames before it would be a truncated file.
    if (read.output_too_large || gif_file->ImageCount <= 0) {
      return {};
    }
    LOG(ERROR) << *error_string;
  }
  int target_num_frames = gif_file->ImageCount;

  if (target_num_frames <= 0) {
    *error_string = "gif file does not contain any image";
    return {};
  }
  const absl::Span<SavedImage> frames = CountedFrames(gif_file);

  // Don't request more memory than needed for each frame, preventing OOM
  int max_frame_width = 0;
  int max_frame_height = 0;
  for (const SavedImage& frame : frames) {
    if (max_frame_height < frame.ImageDesc.Height)
      max_frame_height = frame.ImageDesc.Height;
    if (max_frame_width < frame.ImageDesc.Width)
      max_frame_width = frame.ImageDesc.Width;
  }

  const int width = max_frame_width;
  const int height = max_frame_height;
  const int channel = 3;
  if (!expand_animations) target_num_frames = 1;

  const int64_t frame_bytes = static_cast<int64_t>(width) * height * channel;
  const int64_t output_bytes = frame_bytes * target_num_frames;

  absl::Span<uint8_t> dstdata =
      allocate_output(target_num_frames, width, height, channel);
  if (dstdata.empty()) return {};
  if (static_cast<int64_t>(dstdata.size()) < output_bytes) {
    *error_string = absl::StrCat(
        "allocate_output provided ", dstdata.size(), " bytes for ",
        target_num_frames, " frame(s) of ", width, "x", height, "x", channel,
        " pixels, which need ", output_bytes, " bytes");
    return {};
  }
  for (int64_t k = 0; k < target_num_frames; k++) {
    const absl::Span<uint8_t> this_dst = dstdata.subspan(
        static_cast<size_t>(k * frame_bytes), static_cast<size_t>(frame_bytes));

    const SavedImage& this_image = frames[k];
    const GifImageDesc* img_desc = &this_image.ImageDesc;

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

    // Every frame starts as a copy of the one before it.
    if (k > 0) {
      const absl::Span<uint8_t> last_dst =
          dstdata.subspan(static_cast<size_t>((k - 1) * frame_bytes),
                          static_cast<size_t>(frame_bytes));
      std::copy(last_dst.begin(), last_dst.end(), this_dst.begin());
    }

    if (img_desc->Left != 0 || img_desc->Top != 0 || img_desc->Width != width ||
        img_desc->Height != height) {
      // If the first frame does not fill the entire canvas then fill the
      // unoccupied canvas with zeros (black).
      if (k == 0) {
        std::fill(this_dst.begin(), this_dst.end(), 0);
      }

      imgLeft = std::max(imgLeft, 0);
      imgTop = std::max(imgTop, 0);
      imgRight = std::min(imgRight, width);
      imgBottom = std::min(imgBottom, height);
    }

    const ColorMapObject* color_map = this_image.ImageDesc.ColorMap
                                          ? this_image.ImageDesc.ColorMap
                                          : gif_file->SColorMap;
    if (color_map == nullptr) {
      *error_string = absl::StrCat("missing color map for frame ", k);
      return {};
    }
    const absl::Span<const GifColorType> colors(color_map->Colors,
                                                color_map->ColorCount);
    const absl::Span<const GifByteType> raster(
        this_image.RasterBits,
        static_cast<size_t>(img_desc->Width) * img_desc->Height);
    const int64_t row_bytes = static_cast<int64_t>(width) * channel;

    for (int64_t i = imgTop; i < imgBottom; ++i) {
      const absl::Span<uint8_t> p_dst = this_dst.subspan(
          static_cast<size_t>(i * row_bytes), static_cast<size_t>(row_bytes));
      for (int64_t j = imgLeft; j < imgRight; ++j) {
        const GifByteType color_index =
            raster[(i - img_desc->Top) * (img_desc->Width) +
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
          return {};
        }

        const GifColorType& gif_color = colors[color_index];
        p_dst[j * channel + 0] = gif_color.Red;
        p_dst[j * channel + 1] = gif_color.Green;
        p_dst[j * channel + 2] = gif_color.Blue;
      }
    }
  }

  return dstdata.first(static_cast<size_t>(output_bytes));
}

}  // namespace gif
}  // namespace tensorflow

#if defined(__clang__)
#pragma clang diagnostic pop
#endif
