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

// Functions to write audio in WAV format.

#include "tensorflow/core/lib/wav/wav_io.h"

#include <math.h>
#include <string.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "absl/base/casts.h"
#include "absl/base/optimization.h"
#include "absl/strings/string_view.h"
#include "tensorflow/core/lib/core/coding.h"
#include "tensorflow/core/lib/core/errors.h"
#include "tensorflow/core/platform/byte_order.h"
#include "tensorflow/core/platform/logging.h"
#include "tensorflow/core/platform/macros.h"

namespace tensorflow {
namespace wav {
namespace {

struct TF_PACKED RiffChunk {
  char chunk_id[4];
  char chunk_data_size[4];
  char riff_type[4];
};
static_assert(sizeof(RiffChunk) == 12, "TF_PACKED does not work.");

struct TF_PACKED FormatChunk {
  char chunk_id[4];
  char chunk_data_size[4];
  char compression_code[2];
  char channel_numbers[2];
  char sample_rate[4];
  char bytes_per_second[4];
  char bytes_per_frame[2];
  char bits_per_sample[2];
};
static_assert(sizeof(FormatChunk) == 24, "TF_PACKED does not work.");

struct TF_PACKED DataChunk {
  char chunk_id[4];
  char chunk_data_size[4];
};
static_assert(sizeof(DataChunk) == 8, "TF_PACKED does not work.");

struct TF_PACKED WavHeader {
  RiffChunk riff_chunk;
  FormatChunk format_chunk;
  DataChunk data_chunk;
};
static_assert(sizeof(WavHeader) ==
                  sizeof(RiffChunk) + sizeof(FormatChunk) + sizeof(DataChunk),
              "TF_PACKED does not work.");

constexpr char kRiffChunkId[] = "RIFF";
constexpr char kRiffType[] = "WAVE";
constexpr char kFormatChunkId[] = "fmt ";
constexpr char kDataChunkId[] = "data";

inline int16_t FloatToInt16Sample(float data) {
  constexpr float kMultiplier = 1.0f * (1 << 15);
  return std::min<float>(std::max<float>(roundf(data * kMultiplier),
                                         std::numeric_limits<int16_t>::min()),
                         std::numeric_limits<int16_t>::max());
}

inline float Int16SampleToFloat(int16_t data) {
  constexpr float kMultiplier = 1.0f / (1 << 15);
  return data * kMultiplier;
}

}  // namespace

// Handles moving the data index forward, validating the arguments, and avoiding
// overflow or underflow.
absl::Status IncrementOffset(int old_offset, int64_t increment, size_t max_size,
                             int* new_offset) {
  if (ABSL_PREDICT_FALSE(old_offset < 0)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Negative offsets are not allowed: ", old_offset));
  }
  if (ABSL_PREDICT_FALSE(increment < 0)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Negative increment is not allowed: ", increment));
  }
  const size_t start = static_cast<size_t>(old_offset);
  if (ABSL_PREDICT_FALSE(start > max_size)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Initial offset is outside data range: ", old_offset));
  }
  if (ABSL_PREDICT_FALSE(static_cast<uint64_t>(increment) > max_size - start)) {
    return absl::InvalidArgumentError(
        "Data too short when trying to read string");
  }
  if (ABSL_PREDICT_FALSE(increment >
                         std::numeric_limits<int>::max() - old_offset)) {
    return absl::InvalidArgumentError("Offset too large, overflowed");
  }
  *new_offset = old_offset + static_cast<int>(increment);
  return absl::OkStatus();
}

namespace {

absl::Status ReadBytes(absl::string_view data, int64_t length,
                       absl::string_view* bytes, int* offset) {
  int end;
  TF_RETURN_IF_ERROR(IncrementOffset(*offset, length, data.size(), &end));
  *bytes = data.substr(*offset, length);
  *offset = end;
  return absl::OkStatus();
}

}  // namespace

absl::Status ExpectText(const std::string& data,
                        const std::string& expected_text, int* offset) {
  int new_offset = *offset;
  absl::string_view found_text;
  TF_RETURN_IF_ERROR(
      ReadBytes(data, expected_text.size(), &found_text, &new_offset));
  if (ABSL_PREDICT_FALSE(found_text != expected_text)) {
    return absl::InvalidArgumentError(absl::StrCat("Header mismatch: Expected ",
                                                   expected_text, " but found ",
                                                   found_text));
  }
  *offset = new_offset;
  return absl::OkStatus();
}

absl::Status ReadString(const std::string& data, int expected_length,
                        std::string* value, int* offset) {
  absl::string_view bytes;
  TF_RETURN_IF_ERROR(ReadBytes(data, expected_length, &bytes, offset));
  value->assign(bytes.data(), bytes.size());
  return absl::OkStatus();
}

template <typename T>
absl::Status EncodeAudioAsS16LEWav(const float* audio, size_t sample_rate,
                                   size_t num_channels, size_t num_frames,
                                   T* wav_string) {
  constexpr size_t kFormatChunkSize = 16;
  constexpr size_t kCompressionCodePcm = 1;
  constexpr size_t kBitsPerSample = 16;
  constexpr size_t kBytesPerSample = kBitsPerSample / 8;
  constexpr size_t kHeaderSize = sizeof(WavHeader);

  // If num_frames is zero, audio can be nullptr.
  if (audio == nullptr && num_frames > 0) {
    return absl::InvalidArgumentError("audio is null");
  }
  if (wav_string == nullptr) {
    return absl::InvalidArgumentError("wav_string is null");
  }
  if (sample_rate == 0 || sample_rate > std::numeric_limits<uint32_t>::max()) {
    return absl::InvalidArgumentError(
        absl::StrCat("sample_rate must be in (0, 2^32), got: ", sample_rate));
  }
  if (num_channels == 0 ||
      num_channels > std::numeric_limits<uint16_t>::max()) {
    return absl::InvalidArgumentError(
        absl::StrCat("num_channels must be in (0, 2^16), got: ", num_channels));
  }

  const size_t bytes_per_second = sample_rate * kBytesPerSample * num_channels;
  const size_t num_samples = num_frames * num_channels;
  const size_t data_size = num_samples * kBytesPerSample;
  const size_t file_size = kHeaderSize + num_samples * kBytesPerSample;
  const size_t bytes_per_frame = kBytesPerSample * num_channels;

  // WAV represents the length of the file as a uint32 so file_size cannot
  // exceed std::numeric_limits<uint32_t>::max().
  if (file_size > std::numeric_limits<uint32_t>::max()) {
    return absl::InvalidArgumentError(
        "Provided channels and frames cannot be encoded as a WAV.");
  }

  wav_string->resize(file_size);
  char* data = &(*wav_string)[0];
  WavHeader* header = absl::bit_cast<WavHeader*>(data);

  // Fill RIFF chunk.
  auto* riff_chunk = &header->riff_chunk;
  memcpy(riff_chunk->chunk_id, kRiffChunkId, 4);
  core::EncodeFixed32(riff_chunk->chunk_data_size, file_size - 8);
  memcpy(riff_chunk->riff_type, kRiffType, 4);

  // Fill format chunk.
  auto* format_chunk = &header->format_chunk;
  memcpy(format_chunk->chunk_id, kFormatChunkId, 4);
  core::EncodeFixed32(format_chunk->chunk_data_size, kFormatChunkSize);
  core::EncodeFixed16(format_chunk->compression_code, kCompressionCodePcm);
  core::EncodeFixed16(format_chunk->channel_numbers, num_channels);
  core::EncodeFixed32(format_chunk->sample_rate, sample_rate);
  core::EncodeFixed32(format_chunk->bytes_per_second, bytes_per_second);
  core::EncodeFixed16(format_chunk->bytes_per_frame, bytes_per_frame);
  core::EncodeFixed16(format_chunk->bits_per_sample, kBitsPerSample);

  // Fill data chunk.
  auto* data_chunk = &header->data_chunk;
  memcpy(data_chunk->chunk_id, kDataChunkId, 4);
  core::EncodeFixed32(data_chunk->chunk_data_size, data_size);

  // Write the audio.
  data += kHeaderSize;
  for (size_t i = 0; i < num_samples; ++i) {
    int16_t sample = FloatToInt16Sample(audio[i]);
    core::EncodeFixed16(&data[i * kBytesPerSample],
                        static_cast<uint16_t>(sample));
  }
  return absl::OkStatus();
}

template absl::Status EncodeAudioAsS16LEWav<std::string>(
    const float* audio, size_t sample_rate, size_t num_channels,
    size_t num_frames, std::string* wav_string);
template absl::Status EncodeAudioAsS16LEWav<tstring>(const float* audio,
                                                     size_t sample_rate,
                                                     size_t num_channels,
                                                     size_t num_frames,
                                                     tstring* wav_string);

absl::Status DecodeLin16WaveAsFloatVector(const std::string& wav_string,
                                          std::vector<float>* float_values,
                                          uint32_t* sample_count,
                                          uint16_t* channel_count,
                                          uint32_t* sample_rate) {
  int offset = 0;
  TF_RETURN_IF_ERROR(ExpectText(wav_string, kRiffChunkId, &offset));
  // Some writers use a placeholder RIFF length. Bound all reads by the
  // actual input, as before, without doing arithmetic on this field.
  uint32_t total_file_size;
  TF_RETURN_IF_ERROR(
      ReadValue<uint32_t>(wav_string, &total_file_size, &offset));
  TF_RETURN_IF_ERROR(ExpectText(wav_string, kRiffType, &offset));
  absl::string_view found_text;
  TF_RETURN_IF_ERROR(ReadBytes(wav_string, 4, &found_text, &offset));
  while (found_text != kFormatChunkId) {
    // Padding chunk may occur between "WAVE" and "fmt ".
    // Skip JUNK/bext/etc field to support for WAV file with either JUNK Chunk,
    // or broadcast WAV where additional tags might appear.
    // Reference: the implementation of tfio in audio_video_wav_kernels.cc,
    //            https://www.daubnet.com/en/file-format-riff,
    //            https://en.wikipedia.org/wiki/Broadcast_Wave_Format
    if (found_text != "JUNK" && found_text != "bext" && found_text != "iXML" &&
        found_text != "qlty" && found_text != "mext" && found_text != "levl" &&
        found_text != "link" && found_text != "axml") {
      return absl::InvalidArgumentError(
          absl::StrCat("Unexpected field ", found_text));
    }
    uint32_t size_of_chunk;
    TF_RETURN_IF_ERROR(
        ReadValue<uint32_t>(wav_string, &size_of_chunk, &offset));
    TF_RETURN_IF_ERROR(
        IncrementOffset(offset, size_of_chunk, wav_string.size(), &offset));
    TF_RETURN_IF_ERROR(ReadBytes(wav_string, 4, &found_text, &offset));
  }
  uint32_t format_chunk_size;
  TF_RETURN_IF_ERROR(
      ReadValue<uint32_t>(wav_string, &format_chunk_size, &offset));
  if (ABSL_PREDICT_FALSE((format_chunk_size != 16) &&
                         (format_chunk_size != 18))) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Bad format chunk size for WAV: Expected 16 or 18, but got",
        format_chunk_size));
  }
  uint16_t audio_format;
  TF_RETURN_IF_ERROR(ReadValue<uint16_t>(wav_string, &audio_format, &offset));
  if (ABSL_PREDICT_FALSE(audio_format != 1)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Bad audio format for WAV: Expected 1 (PCM), but got", audio_format));
  }
  TF_RETURN_IF_ERROR(ReadValue<uint16_t>(wav_string, channel_count, &offset));
  if (ABSL_PREDICT_FALSE(*channel_count < 1)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Bad number of channels for WAV: Expected at least 1, but got ",
        *channel_count));
  }
  TF_RETURN_IF_ERROR(ReadValue<uint32_t>(wav_string, sample_rate, &offset));
  uint32_t bytes_per_second;
  TF_RETURN_IF_ERROR(
      ReadValue<uint32_t>(wav_string, &bytes_per_second, &offset));
  uint16_t bytes_per_sample;
  TF_RETURN_IF_ERROR(
      ReadValue<uint16_t>(wav_string, &bytes_per_sample, &offset));
  // Confusingly, bits per sample is defined as holding the number of bits for
  // one channel, unlike the definition of sample used elsewhere in the WAV
  // spec. For example, bytes per sample is the memory needed for all channels
  // for one point in time.
  uint16_t bits_per_sample;
  TF_RETURN_IF_ERROR(
      ReadValue<uint16_t>(wav_string, &bits_per_sample, &offset));
  if (ABSL_PREDICT_FALSE(bits_per_sample != 16)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Can only read 16-bit WAV files, but received ", bits_per_sample));
  }
  const uint32_t expected_bytes_per_sample =
      ((bits_per_sample * *channel_count) + 7) / 8;
  if (ABSL_PREDICT_FALSE(bytes_per_sample != expected_bytes_per_sample)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Bad bytes per sample in WAV header: Expected ",
                     expected_bytes_per_sample, " but got ", bytes_per_sample));
  }
  const uint64_t expected_bytes_per_second =
      static_cast<uint64_t>(bytes_per_sample) * *sample_rate;
  if (ABSL_PREDICT_FALSE(static_cast<uint64_t>(bytes_per_second) !=
                         expected_bytes_per_second)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Bad bytes per second in WAV header: Expected ",
                     expected_bytes_per_second, " but got ", bytes_per_second,
                     " (sample_rate=", *sample_rate,
                     ", bytes_per_sample=", bytes_per_sample, ")"));
  }
  if (format_chunk_size == 18) {
    // Skip over this unused section.
    TF_RETURN_IF_ERROR(IncrementOffset(offset, 2, wav_string.size(), &offset));
  }

  bool was_data_found = false;
  while (static_cast<size_t>(offset) < wav_string.size()) {
    absl::string_view chunk_id;
    TF_RETURN_IF_ERROR(ReadBytes(wav_string, 4, &chunk_id, &offset));
    uint32_t chunk_size;
    TF_RETURN_IF_ERROR(ReadValue<uint32_t>(wav_string, &chunk_size, &offset));
    if (ABSL_PREDICT_FALSE(chunk_size > std::numeric_limits<int32_t>::max())) {
      return absl::InvalidArgumentError(absl::StrCat(
          "WAV data chunk '", chunk_id, "' is too large: ", chunk_size,
          " bytes, but the limit is ", std::numeric_limits<int32_t>::max()));
    }
    if (chunk_id != kDataChunkId) {
      TF_RETURN_IF_ERROR(
          IncrementOffset(offset, chunk_size, wav_string.size(), &offset));
      continue;
    }
    if (ABSL_PREDICT_FALSE(was_data_found)) {
      return absl::InvalidArgumentError(
          "More than one data chunk found in WAV");
    }
    was_data_found = true;
    absl::string_view pcm;
    TF_RETURN_IF_ERROR(ReadBytes(wav_string, chunk_size, &pcm, &offset));

    // The validated frame size is exactly two bytes per channel. Derive
    // both counts by division so no frame/channel product can overflow.
    if (ABSL_PREDICT_FALSE(chunk_size % bytes_per_sample != 0)) {
      return absl::InvalidArgumentError("Incomplete sample frame in WAV data");
    }
    *sample_count = chunk_size / bytes_per_sample;
    const uint64_t data_count = pcm.size() / sizeof(int16_t);
    if (ABSL_PREDICT_FALSE(data_count > float_values->max_size())) {
      return absl::InvalidArgumentError("WAV data is too large to decode");
    }
    float_values->resize(data_count);
    for (float& value : *float_values) {
      value = Int16SampleToFloat(
          absl::bit_cast<int16_t>(core::DecodeFixed16(pcm.data())));
      pcm.remove_prefix(sizeof(int16_t));
    }
  }
  if (ABSL_PREDICT_FALSE(!was_data_found)) {
    return absl::InvalidArgumentError("No data chunk found in WAV");
  }
  return absl::OkStatus();
}

}  // namespace wav
}  // namespace tensorflow
