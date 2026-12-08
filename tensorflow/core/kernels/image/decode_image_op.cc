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

// See docs in ../ops/image_ops.cc

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <string>

#define EIGEN_USE_THREADS

#include "absl/status/status.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/util/byte_swap_array.h"
#include "tensorflow/core/framework/bounds_check.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/op_requires.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_types.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/lib/gif/gif_io.h"
#include "tensorflow/core/lib/gtl/cleanup.h"
#include "tensorflow/core/lib/jpeg/jpeg_mem.h"
#include "tensorflow/core/lib/jxl/jxl_io.h"
#include "tensorflow/core/lib/png/png_io.h"
#include "tensorflow/core/lib/webp/webp_io.h"
#include "tensorflow/core/platform/byte_order.h"
#include "tensorflow/core/platform/logging.h"
#include "tensorflow/core/platform/tstring.h"
#include "tsl/profiler/lib/traceme.h"

namespace tensorflow {
namespace {

// Magic bytes (hex) for each image format.
// https://en.wikipedia.org/wiki/List_of_file_signatures
// WARNING: Changing `static const` to `constexpr` requires first checking that
// it works with supported MSVC version.
// https://docs.microsoft.com/en-us/cpp/cpp/constexpr-cpp?redirectedfrom=MSDN&view=vs-2019
static const char kPngMagicBytes[] = "\x89\x50\x4E\x47\x0D\x0A\x1A\x0A";
static const char kGifMagicBytes[] = "\x47\x49\x46\x38";
static const char kBmpMagicBytes[] = "\x42\x4d";
// The 4th byte of JPEG is '\xe0' or '\xe1', so check just the first three.
static const char kJpegMagicBytes[] = "\xff\xd8\xff";
// WebP is RIFF????WEBP
static const char kRiffMagicBytes[] = "\x52\x49\x46\x46";
static const char kWebpMagicBytes[] = "\x57\x45\x42\x50";

enum FileFormat {
  kUnknownFormat = 0,
  kPngFormat = 1,
  kJpgFormat = 2,
  kGifFormat = 3,
  kBmpFormat = 4,
  kWebpFormat = 5,
  kJxlFormat = 6,
};

// Classify the contents of a file based on starting bytes (the magic number).
FileFormat ClassifyFileFormat(absl::string_view data) {
  if (absl::StartsWith(data, kJpegMagicBytes)) return kJpgFormat;
  if (absl::StartsWith(data, kPngMagicBytes)) return kPngFormat;
  if (absl::StartsWith(data, kGifMagicBytes)) return kGifFormat;
  if (absl::StartsWith(data, kBmpMagicBytes)) return kBmpFormat;

  if (absl::StartsWith(data, kRiffMagicBytes) && data.size() > 12) {
    // Move forward by RIFF plus 4 size bytes.
    data.remove_prefix(8);
    if (absl::StartsWith(data, kWebpMagicBytes)) return kWebpFormat;
  }

  if (tensorflow::jxl::HasJxlHeader(data)) {
    return kJxlFormat;
  };

  return kUnknownFormat;
}

// Given a FileFormat, return the corresponding image format name.
absl::string_view GetImageFormatName(FileFormat format) {
  switch (format) {
    case kJpgFormat:
      return "JPEG";
    case kPngFormat:
      return "PNG";
    case kGifFormat:
      return "GIF";
    case kBmpFormat:
      return "BMP";
    case kWebpFormat:
      return "WebP";
    case kJxlFormat:
      return "JPEG XL";
    default:
      return "UNKNOWN";
  }
}

// Decode an image. Supported image formats are JPEG, JPEG XL, PNG, GIF, BMP,
// and WebP. This is a newer version of `DecodeImageOp` for enabling image data
// parsing to take place in kernels only, reducing security vulnerabilities and
// redundancy.
class DecodeImageV2Op : public OpKernel {
 public:
  explicit DecodeImageV2Op(OpKernelConstruction* context) : OpKernel(context) {
    // Keep track of op string information because:
    // [1] Currently by the API, PNG, JPEG and GIF can decode each other and
    //     depending on the op type, we need to return either 3-D or 4-D shapes.
    // [2] Different ops have different attributes. e.g. `DecodeImage` op has
    //     `expand_animations` attribute that other ops don't.
    //     `DecodeAndDropJpeg` also has additional attributes.
    op_type_ = type_string();

    // Validate op type.
    OP_REQUIRES(
        context,
        op_type_ == "DecodeJpeg" || op_type_ == "DecodeAndCropJpeg" ||
            op_type_ == "DecodePng" || op_type_ == "DecodeGif" ||
            op_type_ == "DecodeBmp" || op_type_ == "DecodeWebP" ||
            op_type_ == "DecodeJxl" || op_type_ == "DecodeImage",
        absl::InvalidArgumentError(absl::StrCat("Bad op type ", op_type_)));

    // Get attributes from `DecodeJpeg` and `DecodeAndCropJpeg` op
    // invocations. For `DecodeImage` op, set JPEG decoding setting to TF
    // default.
    if (op_type_ == "DecodeJpeg" || op_type_ == "DecodeAndCropJpeg") {
      OP_REQUIRES_OK(context, context->GetAttr("ratio", &flags_.ratio));
      OP_REQUIRES(context,
                  flags_.ratio == 1 || flags_.ratio == 2 || flags_.ratio == 4 ||
                      flags_.ratio == 8,
                  absl::InvalidArgumentError(absl::StrCat(
                      "ratio must be 1, 2, 4, or 8, got ", flags_.ratio)));
      OP_REQUIRES_OK(context, context->GetAttr("fancy_upscaling",
                                               &flags_.fancy_upscaling));
      OP_REQUIRES_OK(context,
                     context->GetAttr("try_recover_truncated",
                                      &flags_.try_recover_truncated_jpeg));
      OP_REQUIRES_OK(context,
                     context->GetAttr("acceptable_fraction",
                                      &flags_.min_acceptable_fraction));
      std::string dct_method;
      OP_REQUIRES_OK(context, context->GetAttr("dct_method", &dct_method));
      OP_REQUIRES(
          context,
          (dct_method.empty() || dct_method == "INTEGER_FAST" ||
           dct_method == "INTEGER_ACCURATE"),
          absl::InvalidArgumentError("dct_method must be one of {'', "
                                     "'INTEGER_FAST', 'INTEGER_ACCURATE'}"));
      // The TensorFlow-chosen default for JPEG decoding is IFAST, sacrificing
      // image quality for speed.
      if (dct_method.empty() || dct_method == "INTEGER_FAST") {
        flags_.dct_method = JDCT_IFAST;
      } else if (dct_method == "INTEGER_ACCURATE") {
        flags_.dct_method = JDCT_ISLOW;
      }
    } else {
      flags_ = jpeg::UncompressFlags();
      flags_.dct_method = JDCT_IFAST;
    }

    // Get `dtype` attribute from `DecodePng`, `DecodeJxl` or `DecodeImage` op
    // invocations.
    if (op_type_ == "DecodePng" || op_type_ == "DecodeJxl" ||
        op_type_ == "DecodeImage") {
      OP_REQUIRES_OK(context, context->GetAttr("dtype", &data_type_));
      if (op_type_ == "DecodePng" || op_type_ == "DecodeJxl") {
        OP_REQUIRES(context,
                    data_type_ == DataType::DT_UINT8 ||
                        data_type_ == DataType::DT_UINT16,
                    absl::InvalidArgumentError(absl::StrCat(
                        "`dtype` for `", op_type_,
                        "` must be uint8, uint16 but got: ", data_type_)));
      } else {
        OP_REQUIRES(context,
                    data_type_ == DataType::DT_UINT8 ||
                        data_type_ == DataType::DT_UINT16 ||
                        data_type_ == DataType::DT_FLOAT,
                    absl::InvalidArgumentError(
                        absl::StrCat("`dtype` for `DecodeImage` must be "
                                     "uint8, uint16, float but got: ",
                                     data_type_)));
        OP_REQUIRES_OK(context, context->GetAttr("expand_animations",
                                                 &expand_animations_));
      }
    }

    // Get `channels` attribute for all ops except `DecodeGif` op.
    // `DecodeGif` doesn't have `channels` attribute but it supports 3
    // channels by default.
    if (op_type_ != "DecodeGif") {
      OP_REQUIRES_OK(context, context->GetAttr("channels", &channels_));
      OP_REQUIRES(
          context,
          channels_ == 0 || channels_ == 1 || channels_ == 3 || channels_ == 4,
          absl::InvalidArgumentError(absl::StrCat(
              "`channels` must be 0, 1, 3 or 4 but got ", channels_)));
    } else {
      channels_ = 3;
    }
  }

  // Helper for decoding BMP.
  inline int32_t ByteSwapInt32ForBigEndian(int32_t x) {
    if (!port::kLittleEndian) {
      return BYTE_SWAP_32(x);
    } else {
      return x;
    }
  }

  // Helper for decoding BMP.
  inline int16_t ByteSwapInt16ForBigEndian(int16_t x) {
    if (!port::kLittleEndian) {
      return BYTE_SWAP_16(x);
    } else {
      return x;
    }
  }

  void Compute(OpKernelContext* context) override {
    const Tensor& contents = context->input(0);
    OP_REQUIRES(context, TensorShapeUtils::IsScalar(contents.shape()),
                absl::InvalidArgumentError(
                    absl::StrCat("`contents` must be scalar but got shape",
                                 contents.shape().DebugString())));
    const absl::string_view input = contents.scalar<tstring>()();
    OP_REQUIRES(context, !input.empty(),
                absl::InvalidArgumentError("Input is empty."));
    OP_REQUIRES(context, input.size() <= std::numeric_limits<int>::max(),
                absl::InvalidArgumentError(absl::StrCat(
                    "Input contents are too large for int: ", input.size())));

    const FileFormat format = ClassifyFileFormat(input);

    // Leave a trace of the op_type_, so we see the image format in profiles.
    tsl::profiler::TraceMe trace_me([&]() {
      return absl::StrCat("DecodeImageV2Op::", GetImageFormatName(format));
    });

    // Parse magic bytes to determine file format.
    switch (format) {
      case kJpgFormat:
        DecodeJpegV2(context, input);
        break;
      case kPngFormat:
        DecodePngV2(context, input);
        break;
      case kGifFormat:
        DecodeGifV2(context, input);
        break;
      case kBmpFormat:
        DecodeBmpV2(context, input);
        break;
      case kWebpFormat:
        DecodeWebP(context, input);
        break;
      case kJxlFormat:
        DecodeJxl(context, input);
        break;
      case kUnknownFormat:
        OP_REQUIRES(context, false,
                    absl::InvalidArgumentError(
                        "Unknown image file format. One of "
                        "JPEG, JPEG XL, PNG, GIF, BMP, WebP required."));
        break;
    }
  }

  void DecodeJpegV2(OpKernelContext* context, absl::string_view input) {
    OP_REQUIRES(context, channels_ == 0 || channels_ == 1 || channels_ == 3,
                absl::InvalidArgumentError("JPEG does not support 4 channels"));

    // Use local copy of flags to avoid race condition as the class member is
    // shared among different invocations.
    jpeg::UncompressFlags flags = flags_;
    flags.components = channels_;

    if (op_type_ == "DecodeAndCropJpeg") {
      flags.crop = true;
      // Update flags to include crop window.
      const Tensor& crop_window = context->input(1);
      OP_REQUIRES(context, crop_window.dims() == 1,
                  absl::InvalidArgumentError(
                      absl::StrCat("crop_window must be 1-D, got shape ",
                                   crop_window.shape().DebugString())));
      OP_REQUIRES(context, crop_window.dim_size(0) == 4,
                  absl::InvalidArgumentError(
                      absl::StrCat("crop_size must have four elements ",
                                   crop_window.shape().DebugString())));
      auto crop_window_vec = crop_window.vec<int32_t>();
      flags.crop_y = crop_window_vec(0);
      flags.crop_x = crop_window_vec(1);
      flags.crop_height = crop_window_vec(2);
      flags.crop_width = crop_window_vec(3);
    } else if (op_type_ == "DecodeBmp") {
      // TODO(b/171060723): Only DecodeBmp as op_type_ is not acceptable here
      // because currently `decode_(jpeg|png|gif)` ops can decode any one of
      // jpeg, png or gif but not bmp. Similarly, `decode_bmp` cannot decode
      // anything but bmp formats. This behavior needs to be revisited. For more
      // details, please refer to the bug.
      OP_REQUIRES(context, false,
                  absl::InvalidArgumentError(
                      "Trying to decode JPEG format using DecodeBmp op. Use "
                      "`decode_jpeg` or `decode_image` instead."));
    }

    // Output tensor and the image buffer size.
    Tensor* output = nullptr;
    int buffer_size = 0;

    // Decode JPEG. Directly allocate to the output buffer if data type is
    // uint8 (to save extra copying). Otherwise, allocate a new uint8 buffer
    // with buffer size. `jpeg::Uncompress` supports unit8 only.
    uint8_t* buffer = jpeg::Uncompress(
        input.data(), input.size(), flags, nullptr /* nwarn */,
        [&](int width, int height, int channels) -> uint8_t* {
          // NOTE: jpeg::Uncompress already rejects images with total_size >=
          // 512 MiB (1LL << 29) in jpeg_mem.cc *before* this callback is
          // invoked. An additional op-level 1 GiB bound here is unreachable
          // and was removed after review.
          buffer_size = height * width * channels;
          absl::Status status;
          // By the existing API, we support decoding JPEG with `DecodeGif`
          // op. We need to make sure to return 4-D shapes when using
          // `DecodeGif`.
          if (op_type_ == "DecodeGif") {
            status = context->allocate_output(
                0, TensorShape({1, height, width, channels}), &output);
          } else {
            status = context->allocate_output(
                0, TensorShape({height, width, channels}), &output);
          }
          if (!status.ok()) {
            VLOG(1) << status;
            context->SetStatus(status);
            return nullptr;
          }

          if (data_type_ == DataType::DT_UINT8) {
            return output->flat<uint8_t>().data();
          } else {
            return new uint8_t[buffer_size];
          }
        });

    OP_REQUIRES(
        context, buffer,
        absl::InvalidArgumentError(
            "jpeg::Uncompress failed. Invalid JPEG data or crop window."));

    // For when desired data type if unit8, the output buffer is already
    // allocated during the `jpeg::Uncompress` call above; return.
    if (data_type_ == DataType::DT_UINT8) {
      return;
    }
    // Make sure we don't forget to deallocate `buffer`.
    std::unique_ptr<uint8_t[]> buffer_unique_ptr(buffer);

    // Convert uint8 image data to desired data type.
    // Use eigen threadpooling to speed up the copy operation.
    const auto& device = context->eigen_device<Eigen::ThreadPoolDevice>();
    TTypes<uint8_t>::UnalignedConstFlat buffer_view(buffer, buffer_size);
    if (data_type_ == DataType::DT_UINT16) {
      uint16_t scale = floor((std::numeric_limits<uint16_t>::max() + 1) /
                             (std::numeric_limits<uint8_t>::max() + 1));
      // Fill output tensor with desired dtype.
      output->flat<uint16_t>().device(device) =
          buffer_view.cast<uint16_t>() * scale;
    } else if (data_type_ == DataType::DT_FLOAT) {
      float scale = 1. / std::numeric_limits<uint8_t>::max();
      // Fill output tensor with desired dtype.
      output->flat<float>().device(device) = buffer_view.cast<float>() * scale;
    }
  }

  void DecodePngV2(OpKernelContext* context, absl::string_view input) {
    int channel_bits = (data_type_ == DataType::DT_UINT8) ? 8 : 16;
    png::DecodeContext decode;
    OP_REQUIRES(context,
                png::CommonInitDecode(input, channels_, channel_bits, &decode),
                absl::InvalidArgumentError(
                    "Invalid PNG. Failed to initialize decoder."));

    // If we reach this point, then there is data in `decode` which must be
    // freed by the time we end execution in this function. We cannot call
    // `png::CommonFreeDecode()` before an `OP_REQUIRES` because if
    // `OP_REQUIRES` constraint is satisfied then the data would be freed
    // prematurely. Instead, let's use a `Cleanup` object.
    auto cleanup =
        gtl::MakeCleanup([&decode]() { png::CommonFreeDecode(&decode); });

    // Verify that width and height are not too large:
    // - verify width and height don't overflow int.
    // - width can later be multiplied by channels_ and sizeof(uint16), so
    //   verify single dimension is not too large.
    // - verify when width and height are multiplied together, there are a few
    //   bits to spare as well.
    const int width = static_cast<int>(decode.width);
    const int height = static_cast<int>(decode.height);
    const int64_t total_size =
        static_cast<int64_t>(width) * static_cast<int64_t>(height);
    if (width != static_cast<int64_t>(decode.width) || width <= 0 ||
        width >= (1LL << 27) || height != static_cast<int64_t>(decode.height) ||
        height <= 0 || height >= (1LL << 27) || total_size >= (1LL << 29)) {
      OP_REQUIRES(context, false,
                  absl::InvalidArgumentError(
                      absl::StrCat("PNG size too large for int: ", decode.width,
                                   " by ", decode.height)));
    }

    Tensor* output = nullptr;
    // By the existing API, we support decoding PNG with `DecodeGif` op.
    // We need to make sure to return 4-D shapes when using `DecodeGif`.
    if (op_type_ == "DecodeGif") {
      OP_REQUIRES_OK(
          context,
          context->allocate_output(
              0, TensorShape({1, height, width, decode.channels}), &output));
    } else {
      OP_REQUIRES_OK(
          context,
          context->allocate_output(
              0, TensorShape({height, width, decode.channels}), &output));
    }

    if (op_type_ == "DecodeBmp") {
      // TODO(b/171060723): Only DecodeBmp as op_type_ is not acceptable here
      // because currently `decode_(jpeg|png|gif)` ops can decode any one of
      // jpeg, png or gif but not bmp. Similarly, `decode_bmp` cannot decode
      // anything but bmp formats. This behavior needs to be revisited. For more
      // details, please refer to the bug.
      OP_REQUIRES(context, false,
                  absl::InvalidArgumentError(
                      "Trying to decode PNG format using DecodeBmp op. Use "
                      "`decode_png` or `decode_image` instead."));
    } else if (op_type_ == "DecodeAndCropJpeg") {
      OP_REQUIRES(context, false,
                  absl::InvalidArgumentError(
                      "DecodeAndCropJpeg operation can run on JPEG only, but "
                      "detected PNG."));
    }

    if (data_type_ == DataType::DT_UINT8) {
      OP_REQUIRES(
          context,
          png::CommonFinishDecode(
              reinterpret_cast<png_bytep>(output->flat<uint8_t>().data()),
              decode.channels * width * sizeof(uint8_t), &decode),
          absl::InvalidArgumentError(
              absl::StrCat("Invalid PNG data, size ", input.size())));
    } else if (data_type_ == DataType::DT_UINT16) {
      OP_REQUIRES(
          context,
          png::CommonFinishDecode(
              reinterpret_cast<png_bytep>(output->flat<uint16_t>().data()),
              decode.channels * width * sizeof(uint16_t), &decode),
          absl::InvalidArgumentError(
              absl::StrCat("Invalid PNG data, size ", input.size())));
    } else if (data_type_ == DataType::DT_FLOAT) {
      // `png::CommonFinishDecode` does not support `float`. First allocate
      // uint16 buffer for the image and decode in uint16 (lossless). Wrap the
      // buffer in `unique_ptr` so that we don't forget to delete the buffer.
      std::unique_ptr<uint16_t[]> buffer(
          new uint16_t[height * width * decode.channels]);
      OP_REQUIRES(context,
                  png::CommonFinishDecode(
                      reinterpret_cast<png_bytep>(buffer.get()),
                      decode.channels * width * sizeof(uint16_t), &decode),
                  absl::InvalidArgumentError(
                      absl::StrCat("Invalid PNG data, size ", input.size())));

      // Convert uint16 image data to desired data type.
      // Use eigen threadpooling to speed up the copy operation.
      const auto& device = context->eigen_device<Eigen::ThreadPoolDevice>();
      TTypes<uint16_t, 3>::UnalignedConstTensor buf(buffer.get(), height, width,
                                                    decode.channels);
      float scale = 1. / std::numeric_limits<uint16_t>::max();
      // Fill output tensor with desired dtype.
      output->tensor<float, 3>().device(device) = buf.cast<float>() * scale;
    }
  }

  void DecodeGifV2(OpKernelContext* context, absl::string_view input) {
    // GIF has 3 channels.
    OP_REQUIRES(context, channels_ == 0 || channels_ == 3,
                absl::InvalidArgumentError(absl::StrCat(
                    "channels must be 0 or 3 for GIF, got ", channels_)));

    if (op_type_ == "DecodeBmp") {
      // TODO(b/171060723): Only DecodeBmp as op_type_ is not acceptable here
      // because currently `decode_(jpeg|png|gif)` ops can decode any one of
      // jpeg, png or gif but not bmp. Similarly, `decode_bmp` cannot decode
      // anything but bmp formats. This behavior needs to be revisited. For more
      // details, please refer to the bug.
      OP_REQUIRES(context, false,
                  absl::InvalidArgumentError(
                      "Trying to decode GIF format using DecodeBmp op. Use "
                      "`decode_gif` or `decode_image` instead."));
    } else if (op_type_ == "DecodeAndCropJpeg") {
      OP_REQUIRES(context, false,
                  absl::InvalidArgumentError(
                      "DecodeAndCropJpeg operation can run on JPEG only, but "
                      "detected GIF."));
    }

    // Decode GIF, allocating tensor if dtype is uint8, otherwise defer tensor
    // allocation til after dtype conversion is done. `gif`::Decode` supports
    // uint8 only.
    Tensor* output = nullptr;
    int64_t buffer_size = 0;
    std::string error_string;
    uint8_t* buffer = gif::Decode(
        input.data(), input.size(),
        [&](int num_frames, int width, int height, int channels) -> uint8_t* {
          buffer_size =
              static_cast<int64_t>(num_frames) * height * width * channels;

          // Post-decode bound on the *final* TF output tensor only. gif::Decode
          // calls DGifSlurp before this callback, so giflib may already have
          // allocated SavedImages/RasterBits; a pre-slurp logical-screen check
          // lives in gif_io.cc. Total-bytes matter for multi-frame output DoS.
          if (buffer_size >= (1LL << 30)) {
            context->SetStatus(absl::InvalidArgumentError(absl::StrCat(
                "GIF image too large: ", buffer_size, " bytes (", num_frames,
                " frame(s) x ", height, "x", width, "x", channels,
                "). Total allocation must be less than 2^30 bytes")));
            return nullptr;
          }

          absl::Status status;
          // By the existing API, we support decoding GIF with `decode_jpeg` or
          // with `decode_png` if the GIF is a single-frame GIF (non-animated).
          // We need to make sure to return 3-D shapes when using in this case.
          if (op_type_ == "DecodePng" || op_type_ == "DecodeJpeg") {
            if (num_frames == 1) {
              status = context->allocate_output(
                  0, TensorShape({height, width, channels}), &output);
            } else {
              status = absl::InvalidArgumentError(absl::StrCat(
                  "Got ", num_frames, " frames, but animated gifs ",
                  "can only be decoded by tf.io.decode_gif or ",
                  "tf.io.decode_image"));
            }
          } else if (op_type_ == "DecodeGif" ||
                     (op_type_ == "DecodeImage" && expand_animations_)) {
            status = context->allocate_output(
                0, TensorShape({num_frames, height, width, channels}), &output);
          } else if (op_type_ == "DecodeImage" && !expand_animations_) {
            status = context->allocate_output(
                0, TensorShape({height, width, channels}), &output);
          } else {
            status = absl::InvalidArgumentError(
                absl::StrCat("Bad op type ", op_type_));
          }
          if (!status.ok()) {
            VLOG(1) << status;
            context->SetStatus(status);
            return nullptr;
          }

          if (data_type_ == DataType::DT_UINT8) {
            return output->flat<uint8_t>().data();
          } else {
            return new uint8_t[buffer_size];
          }
        },
        &error_string, expand_animations_);

    OP_REQUIRES(
        context, buffer,
        absl::InvalidArgumentError(absl::StrCat(
            "Invalid GIF data (size ", input.size(), "), ", error_string)));

    // For when desired data type is uint8, the output buffer is already
    // allocated during the `gif::Decode` call above; return.
    if (data_type_ == DataType::DT_UINT8) {
      return;
    }
    // Make sure we don't forget to deallocate `buffer`.
    std::unique_ptr<uint8_t[]> buffer_unique_ptr(buffer);

    // Convert the raw uint8 buffer to desired dtype.
    // Use eigen threadpooling to speed up the copy operation.
    TTypes<uint8_t>::UnalignedConstFlat buffer_view(buffer, buffer_size);
    const auto& device = context->eigen_device<Eigen::ThreadPoolDevice>();
    if (data_type_ == DataType::DT_UINT16) {
      uint16_t scale = floor((std::numeric_limits<uint16_t>::max() + 1) /
                             (std::numeric_limits<uint8_t>::max() + 1));
      // Fill output tensor with desired dtype.
      output->flat<uint16_t>().device(device) =
          buffer_view.cast<uint16_t>() * scale;
    } else if (data_type_ == DataType::DT_FLOAT) {
      float scale = 1. / std::numeric_limits<uint8_t>::max();
      // Fill output tensor with desired dtype.
      output->flat<float>().device(device) = buffer_view.cast<float>() * scale;
    }
  }

  void DecodeBmpV2(OpKernelContext* context, absl::string_view input) {
    OP_REQUIRES(
        context, channels_ != 1,
        absl::InvalidArgumentError(absl::StrCat(
            "`channels` must be 0, 3 or 4 for BMP, but got ", channels_)));

    if (op_type_ != "DecodeBmp" && op_type_ != "DecodeImage") {
      if (op_type_ == "DecodeAndCropJpeg") {
        OP_REQUIRES(context, false,
                    absl::InvalidArgumentError(
                        "DecodeAndCropJpeg operation can run on JPEG only, but "
                        "detected BMP."));
      } else {
        OP_REQUIRES(context, false,
                    absl::InvalidArgumentError(absl::StrCat(
                        "Trying to decode BMP format using a wrong op. Use "
                        "`decode_bmp` or `decode_image` instead. Op used: ",
                        op_type_)));
      }
    }

    OP_REQUIRES(context, (32 <= input.size()),
                absl::InvalidArgumentError(
                    absl::StrCat("Incomplete bmp content, requires at "
                                 "least 32 bytes to find the header "
                                 "size, width, height, and bpp, got ",
                                 input.size(), " bytes")));

    const uint8_t* img_bytes = reinterpret_cast<const uint8_t*>(input.data());
    int32_t header_size_ = internal::SubtleMustCopy(
        *(reinterpret_cast<const int32_t*>(img_bytes + 10)));
    const int32_t header_size = ByteSwapInt32ForBigEndian(header_size_);
    int32_t width_ = internal::SubtleMustCopy(
        *(reinterpret_cast<const int32_t*>(img_bytes + 18)));
    const int32_t width = ByteSwapInt32ForBigEndian(width_);
    int32_t height_ = internal::SubtleMustCopy(
        *(reinterpret_cast<const int32_t*>(img_bytes + 22)));
    const int32_t height = ByteSwapInt32ForBigEndian(height_);
    int16_t bpp_ = internal::SubtleMustCopy(
        *(reinterpret_cast<const int16_t*>(img_bytes + 28)));
    const int16_t bpp = ByteSwapInt16ForBigEndian(bpp_);

    // `channels_` is desired number of channels. `img_channels` is number of
    // channels inherent in the image.
    int img_channels = bpp / 8;
    OP_REQUIRES(
        context, (img_channels == 1 || img_channels == 3 || img_channels == 4),
        absl::InvalidArgumentError(absl::StrCat(
            "Number of channels inherent in the image must be 1, 3 or 4, was ",
            img_channels)));
    const int requested_channels = channels_ ? channels_ : img_channels;

    OP_REQUIRES(context, width > 0,
                absl::InvalidArgumentError("Width must be positive"));
    OP_REQUIRES(context, height != 0,
                absl::InvalidArgumentError("Height must be nonzero"));
    OP_REQUIRES(context, header_size >= 0,
                absl::InvalidArgumentError("header size must be nonnegative"));

    // The real requirement is < 2^31 minus some headers and channel data,
    // so rounding down to something that's still ridiculously big.
    OP_REQUIRES(
        context,
        (static_cast<int64_t>(width) * std::abs(static_cast<int64_t>(height))) <
            static_cast<int64_t>(std::numeric_limits<int32_t>::max() / 8),
        absl::InvalidArgumentError(
            "Total possible pixel bytes must be less than 2^30"));

    const int32_t abs_height = abs(height);

    // there may be padding bytes when the width is not a multiple of 4 bytes
    const int row_size = (img_channels * width + 3) / 4 * 4;

    // Make sure the size of input data matches up with the total size of
    // headers plus height * row_size.
    int size_diff = input.size() - header_size - (row_size * abs_height);
    OP_REQUIRES(
        context, size_diff == 0,
        absl::InvalidArgumentError(absl::StrCat(
            "Input size should match (header_size + row_size * abs_height) but "
            "they differ by ",
            size_diff)));

    const int64_t last_pixel_offset = static_cast<int64_t>(header_size) +
                                      (abs_height - 1) * row_size +
                                      (width - 1) * img_channels;

    // [expected file size] = [last pixel offset] + [last pixel size=channels]
    const int64_t expected_file_size = last_pixel_offset + img_channels;

    OP_REQUIRES(
        context, (expected_file_size <= input.size()),
        absl::InvalidArgumentError(absl::StrCat(
            "Incomplete bmp content, requires at least ", expected_file_size,
            " bytes, got ", input.size(), " bytes")));

    // if height is negative, data layout is top down
    // otherwise, it's bottom up.
    bool top_down = (height < 0);

    // Decode image, allocating tensor once the image size is known.
    Tensor* output = nullptr;
    OP_REQUIRES_OK(
        context,
        context->allocate_output(
            0, TensorShape({abs_height, width, requested_channels}), &output));

    const uint8_t* bmp_pixels = &img_bytes[header_size];

    if (data_type_ == DataType::DT_UINT8) {
      DecodeBMP(bmp_pixels, row_size, output->flat<uint8_t>().data(), width,
                abs_height, requested_channels, img_channels, top_down);
    } else {
      const int64_t buffer_size =
          static_cast<int64_t>(abs_height) * width * requested_channels;
      std::unique_ptr<uint8_t[]> buffer(new uint8_t[buffer_size]);
      DecodeBMP(bmp_pixels, row_size, buffer.get(), width, abs_height,
                requested_channels, img_channels, top_down);
      TTypes<uint8_t, 3>::UnalignedConstTensor buf(buffer.get(), abs_height,
                                                   width, requested_channels);
      // Convert the raw uint8 buffer to desired dtype.
      // Use eigen threadpooling to speed up the copy operation.
      const auto& device = context->eigen_device<Eigen::ThreadPoolDevice>();
      if (data_type_ == DataType::DT_UINT16) {
        uint16_t scale = floor((std::numeric_limits<uint16_t>::max() + 1) /
                               (std::numeric_limits<uint8_t>::max() + 1));
        // Fill output tensor with desired dtype.
        output->tensor<uint16_t, 3>().device(device) =
            buf.cast<uint16_t>() * scale;
      } else if (data_type_ == DataType::DT_FLOAT) {
        float scale = 1. / std::numeric_limits<uint8_t>::max();
        // Fill output tensor with desired dtype.
        output->tensor<float, 3>().device(device) = buf.cast<float>() * scale;
      }
    }
  }

  void DecodeWebP(OpKernelContext* context, absl::string_view input) {
    OP_REQUIRES(
        context, channels_ == 0 || channels_ == 3 || channels_ == 4,
        absl::InvalidArgumentError("WebP only supports 3 or 4 channels"));

    OP_REQUIRES(
        context, data_type_ == DataType::DT_UINT8,
        absl::InvalidArgumentError("WebP only supports uint8 for dtype"));

    int width, height, channels;
    bool has_animation;

    OP_REQUIRES(context,
                webp::DecodeWebPHeader(input, &width, &height, &channels,
                                       &has_animation),
                absl::InvalidArgumentError("Failed to decode WebP header."));

    // We either wanted auto-detection of channels or that they match the input
    // image.
    OP_REQUIRES(context, channels_ == 0 || channels_ == channels,
                absl::InvalidArgumentError(
                    "Number of channels requested does not match input"));

    // Check width, height, and overflow for width x height.
    OP_REQUIRES(context, width > 0 && height > 0,
                absl::InvalidArgumentError("Got negative width or height."));

    // Check for overflow
    const size_t total_pixels =
        static_cast<size_t>(width) * static_cast<size_t>(height);
    OP_REQUIRES(
        context,
        // Both the 32-bit and 64-bit values should be the same.
        static_cast<int>(total_pixels) == static_cast<int64_t>(total_pixels),
        absl::InvalidArgumentError("Width x Height > 32-bits"));

    // Indicate in traces what the input image dimensions are.
    tsl::profiler::TraceMe activity([&] {
      return tsl::profiler::TraceMeEncode(
          "DecodeWebP",
          {{"width", width}, {"height", height}, {"channels", channels}});
    });

    if (!has_animation) {
      Tensor* output = nullptr;

      // If this is DecodeImage w/ expand_animations_ = False, return a 3D
      // tensor. Otherwise, return a 4D tensor with num_frames = 1.
      if (expand_animations_) {
        OP_REQUIRES_OK(
            context,
            context->allocate_output(
                0, TensorShape({1, height, width, channels}), &output));
      } else {
        OP_REQUIRES_OK(context,
                       context->allocate_output(
                           0, TensorShape({height, width, channels}), &output));
      }

      // Actually decode the image into the output buffer.
      // Use multi-threaded decoding for images larger than 1 megapixel.
      // TODO(boulos): Add an attribute to DecodeImage to allow manually
      // controlling this.
      const bool use_threads = (width * height > 1024 * 1024);
      OP_REQUIRES(context,
                  webp::DecodeWebPImage(input, output->flat<uint8_t>().data(),
                                        width, height, channels, use_threads),
                  absl::InvalidArgumentError("Failed to decode WebP image."));
      // Note: Here we could also perform casting to other dtypes, but users can
      // also just convert in their own code.
      return;
    }

    // Handle the animation case.
    OP_REQUIRES(
        context, channels_ == 0 || channels_ == 4,
        absl::InvalidArgumentError("WebP Animation must be 4 channel RGBA"));

    Tensor* output = nullptr;
    std::string error_string;

    const bool use_threads = (width * height > 1024 * 1024);
    uint8_t* buffer = webp::DecodeWebPAnimation(
        input,
        [&](int num_frames, int width, int height, int channels) -> uint8_t* {
          // If expand_animations is false, we want {height, width, channels}
          // otherwise, we want {num_frames, height, width, channels} even if
          // it's a single frame.
          absl::Status status;

          if (expand_animations_) {
            status = context->allocate_output(
                0, TensorShape({num_frames, height, width, channels}), &output);
          } else {
            status = context->allocate_output(
                0, TensorShape({height, width, channels}), &output);
          }

          if (!status.ok()) {
            VLOG(1) << status;
            context->SetStatus(status);
            return nullptr;
          }

          return output->flat<uint8_t>().data();
        },
        &error_string, expand_animations_, use_threads);

    OP_REQUIRES(context, buffer != nullptr,
                absl::InvalidArgumentError(absl::StrCat(
                    "Failed to decode WebP Animation: ", error_string)));
    // All done, output should have been filled in by DecodeWebPAnimation.
  }

  void DecodeJxl(OpKernelContext* context, absl::string_view input) {
    OP_REQUIRES(
        context,
        data_type_ == DataType::DT_UINT8 || data_type_ == DataType::DT_UINT16 ||
            (op_type_ == "DecodeImage" && data_type_ == DataType::DT_FLOAT),
        absl::InvalidArgumentError(absl::StrCat(
            "`dtype` for `", op_type_, "` on JXL input must be uint8, uint16",
            op_type_ == "DecodeImage" ? ", float" : "",
            " but got: ", data_type_)));

    int width = 0, height = 0, channels = 0;
    OP_REQUIRES(context, jxl::DecodeHeader(input, &width, &height, &channels),
                absl::InvalidArgumentError("Failed to decode JXL header"));
    OP_REQUIRES(
        context, width > 0 && height > 0,
        absl::InvalidArgumentError("Invalid image dimensions in JXL header"));
    OP_REQUIRES(context, channels == 1 || channels == 3 || channels == 4,
                absl::InvalidArgumentError(absl::StrCat(
                    "JXL only supports 1, 3, or 4 channels, got ", channels)));

    OP_REQUIRES(context, channels_ == 0 || channels_ == channels,
                absl::InvalidArgumentError(
                    "Number of channels requested does not match input"));

    // Validate dimensions first so width * height (< 2^54) cannot overflow
    // int64_t, then enforce the DecodePngV2 pixel limit (< 2^29) and
    // DecodeGifV2 output-byte cap (< 2^30) before allocating.
    constexpr int64_t kMaxDimension = 1LL << 27;
    constexpr int64_t kMaxPixels = 1LL << 29;
    constexpr int64_t kMaxOutputBytes = 1LL << 30;
    OP_REQUIRES(
        context, width < kMaxDimension && height < kMaxDimension,
        absl::InvalidArgumentError(
            absl::StrCat("JXL size too large: ", width, " by ", height)));

    const int64_t total_pixels =
        static_cast<int64_t>(width) * static_cast<int64_t>(height);
    OP_REQUIRES(
        context, total_pixels < kMaxPixels,
        absl::InvalidArgumentError(
            absl::StrCat("JXL size too large: ", width, " by ", height)));

    const int64_t element_size = DataTypeSize(data_type_);
    OP_REQUIRES(
        context, element_size > 0,
        absl::InvalidArgumentError(absl::StrCat(
            "Invalid dtype size for `", op_type_, "`: ", data_type_)));
    const int64_t total_bytes = total_pixels * channels * element_size;
    OP_REQUIRES(
        context, total_bytes < kMaxOutputBytes,
        absl::InvalidArgumentError(absl::StrCat(
            "JXL image too large: ", total_bytes, " bytes (", height, "x",
            width, "x", channels, "x", element_size,
            "). Total allocation must be less than 2^30 bytes")));

    Tensor* output = nullptr;
    OP_REQUIRES_OK(context,
                   context->allocate_output(
                       0, TensorShape({height, width, channels}), &output));

    if (data_type_ == DataType::DT_UINT8) {
      OP_REQUIRES(
          context,
          jxl::DecodeImage(input, channels, output->flat<uint8_t>().data(),
                           output->TotalBytes()),
          absl::InvalidArgumentError("Failed to decode JXL image"));
    } else if (data_type_ == DataType::DT_UINT16) {
      OP_REQUIRES(
          context,
          jxl::DecodeImage16(input, channels, output->flat<uint16_t>().data(),
                             output->TotalBytes()),
          absl::InvalidArgumentError("Failed to decode JXL image"));
    } else if (data_type_ == DataType::DT_FLOAT) {
      OP_REQUIRES(
          context,
          jxl::DecodeImageFloat(input, channels, output->flat<float>().data(),
                                output->TotalBytes()),
          absl::InvalidArgumentError("Failed to decode JXL image"));
    }
  }

 private:
  void DecodeBMP(const uint8_t* input, const int row_size,
                 uint8_t* const output, const int width, const int height,
                 const int output_channels, const int input_channels,
                 bool top_down);

  int channels_ = 0;
  DataType data_type_ = DataType::DT_UINT8;
  bool expand_animations_ = true;
  jpeg::UncompressFlags flags_;
  std::string op_type_;
};

REGISTER_KERNEL_BUILDER(Name("DecodeJpeg").Device(DEVICE_CPU), DecodeImageV2Op);
REGISTER_KERNEL_BUILDER(Name("DecodePng").Device(DEVICE_CPU), DecodeImageV2Op);
REGISTER_KERNEL_BUILDER(Name("DecodeGif").Device(DEVICE_CPU), DecodeImageV2Op);
REGISTER_KERNEL_BUILDER(Name("DecodeAndCropJpeg").Device(DEVICE_CPU),
                        DecodeImageV2Op);
REGISTER_KERNEL_BUILDER(Name("DecodeImage").Device(DEVICE_CPU),
                        DecodeImageV2Op);
REGISTER_KERNEL_BUILDER(Name("DecodeBmp").Device(DEVICE_CPU), DecodeImageV2Op);
REGISTER_KERNEL_BUILDER(Name("DecodeWebP").Device(DEVICE_CPU), DecodeImageV2Op);
REGISTER_KERNEL_BUILDER(Name("DecodeJxl").Device(DEVICE_CPU), DecodeImageV2Op);

void DecodeImageV2Op::DecodeBMP(const uint8_t* input, const int row_size,
                                uint8_t* const output, const int width,
                                const int height, const int output_channels,
                                const int input_channels, bool top_down) {
  for (int i = 0; i < height; i++) {
    int src_pos;
    int dst_pos;

    for (int j = 0; j < width; j++) {
      if (!top_down) {
        src_pos = ((height - 1 - i) * row_size) + j * input_channels;
      } else {
        src_pos = i * row_size + j * input_channels;
      }

      dst_pos = (i * width + j) * output_channels;

      switch (input_channels) {
        case 1:
          output[dst_pos] = input[src_pos];
          // Set 2nd and 3rd channels if user requested for 3 or 4 channels.
          // Repeat 1st channel's value.
          if (output_channels == 3 || output_channels == 4) {
            output[dst_pos + 1] = input[src_pos];
            output[dst_pos + 2] = input[src_pos];
          }
          // Set 4th channel (alpha) to maximum value if user requested for
          // 4 channels.
          if (output_channels == 4) {
            output[dst_pos + 3] = UINT8_MAX;
          }
          break;
        case 3:
          // BGR -> RGB
          output[dst_pos] = input[src_pos + 2];
          output[dst_pos + 1] = input[src_pos + 1];
          output[dst_pos + 2] = input[src_pos];
          // Set 4th channel (alpha) to maximum value if the user requested for
          // 4 channels and the input image has 3 channels only.
          if (output_channels == 4) {
            output[dst_pos + 3] = UINT8_MAX;
          }
          break;
        case 4:
          // BGRA -> RGBA
          output[dst_pos] = input[src_pos + 2];
          output[dst_pos + 1] = input[src_pos + 1];
          output[dst_pos + 2] = input[src_pos];
          // Set 4th channel only if the user requested for 4 channels. If not,
          // then user requested 3 channels; skip this step.
          if (output_channels == 4) {
            output[dst_pos + 3] = input[src_pos + 3];
          }
          break;
        default:
          LOG(FATAL) << "Unexpected number of channels: " << input_channels;
          break;
      }
    }
  }
}

}  // namespace
}  // namespace tensorflow
