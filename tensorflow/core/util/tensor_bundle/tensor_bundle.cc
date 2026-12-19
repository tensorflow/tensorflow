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

#include "tensorflow/core/util/tensor_bundle/tensor_bundle.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <utility>

#include "absl/base/call_once.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/synchronization/mutex.h"
#include "xla/tsl/lib/io/buffered_file.h"
#include "xla/tsl/util/byte_swap_array.h"
#include "tensorflow/core/framework/register_types.h"
#include "tensorflow/core/framework/tensor.pb.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_shape.pb.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/framework/variant.h"
#include "tensorflow/core/framework/variant_op_registry.h"
#include "tensorflow/core/framework/variant_tensor_data.h"
#include "tensorflow/core/framework/versions.h"
#include "tensorflow/core/framework/versions.pb.h"
#include "tensorflow/core/lib/core/coding.h"
#include "tensorflow/core/lib/core/errors.h"
#include "tensorflow/core/lib/core/threadpool.h"
#include "tensorflow/core/lib/gtl/map_util.h"
#include "tensorflow/core/lib/hash/crc32c.h"
#include "tensorflow/core/lib/io/table_builder.h"
#include "tensorflow/core/lib/strings/str_util.h"
#include "tensorflow/core/platform/bfloat16.h"
#include "tensorflow/core/platform/cord.h"
#include "tensorflow/core/platform/errors.h"
#include "tensorflow/core/platform/mem.h"
#include "tensorflow/core/platform/path.h"
#include "tensorflow/core/platform/random.h"
#include "tensorflow/core/platform/status.h"
#include "tensorflow/core/platform/stringprintf.h"
#include "tensorflow/core/platform/tstring.h"
#include "tensorflow/core/util/env_var.h"
#include "tensorflow/core/util/overflow.h"
#include "tensorflow/core/util/saved_tensor_slice_util.h"
#include "tensorflow/core/util/tensor_bundle/byte_swap_tensor.h"
#include "tensorflow/core/util/tensor_bundle/naming.h"
#include "tensorflow/core/util/tensor_slice_util.h"

#ifdef PLATFORM_WINDOWS
#undef DeleteFile
#endif

namespace tensorflow {

// Versioning of the tensor bundle format.
const int kTensorBundleMinProducer = 0;
const int kTensorBundleMinConsumer = 0;
const int kTensorBundleVersion = 1;

// Size of our input buffer for streaming reads
static const int kBufferSize = 1024 * 1024;

// Key to the special BundleHeaderProto entry.  Do not change this, as clients
// can make the assumption that the header is always the first entry in the
// bundle.
const char* const kHeaderEntryKey = "";

// The size threshold for multi-threaded tensor loading.
const int64_t kLargeTensorThreshold = static_cast<int64_t>(1) << 32;
// Maximum number of threads to load the tensor from the file.
const int kMaxFileReadThreads = 8;
// Minimum size of a file section handled by each thread.
const int64_t kMinSectionSize = static_cast<int64_t>(1) << 31;

namespace {

// Checks the bytes that every encoded element must occupy. Call before
// allocating from a recorded shape; a full partitioned-tensor entry has no
// payload and must be checked through its individual stored slice entries.
absl::Status ValidateVariableLengthEntrySize(const BundleEntryProto& entry,
                                             int64_t num_elements,
                                             absl::string_view key) {
  if (entry.size() < 0) {
    return errors::DataLoss("Invalid size in bundle entry: ", entry.size());
  }
  if (num_elements < 0) {
    return errors::DataLoss("Invalid element count in bundle entry: key ", key,
                            "; element count ", num_elements);
  }
  const uint64_t elements = static_cast<uint64_t>(num_elements);
  const uint64_t entry_size = static_cast<uint64_t>(entry.size());
  if (entry.dtype() == DT_STRING && !(elements == 0 && entry_size == 0) &&
      (entry_size < sizeof(uint32_t) ||
       elements > entry_size - sizeof(uint32_t))) {
    return errors::DataLoss("Invalid size in bundle entry: key ", key,
                            "; stored size ", entry.size(),
                            "; string element count ", elements);
  }
  if (entry.dtype() == DT_VARIANT &&
      elements > entry_size / (1 + sizeof(uint32_t))) {
    return errors::DataLoss("Invalid size in bundle entry: key ", key,
                            "; stored size ", entry.size(),
                            "; variant element count ", elements);
  }
  return absl::OkStatus();
}

// Reads "num_elements" string elements from file[offset, offset+size) into the
// length-N "destination".  Discards the original content of "destination".
//
// Checksums the string lengths (as restored uint32 or uint64, not varint64
// bytes) and string bytes, and stores it into "actual_crc32c".
absl::Status ReadStringTensor(io::InputBuffer* buffered_file,
                              size_t num_elements, size_t offset, size_t size,
                              tstring* destination, uint32_t* actual_crc32c,
                              bool need_to_swap_bytes) {
  if (size == 0) {
    if (num_elements == 0) return absl::OkStatus();
    return errors::DataLoss("Nonempty string tensor has an empty bundle entry");
  }
  // Every element needs at least one length byte, followed by the checksum.
  // Check before allocating the length table from untrusted shape metadata.
  if (size < sizeof(uint32_t) || num_elements > size - sizeof(uint32_t)) {
    return errors::DataLoss("String element count exceeds bundle entry size ",
                            size);
  }

  // Reads "num_elements" varint64's from "buffered_file".
  TF_RETURN_IF_ERROR(buffered_file->Seek(offset));
  TF_RETURN_IF_ERROR(buffered_file->Hint(size));
  std::vector<uint64_t> string_lengths(num_elements);
  for (size_t i = 0; i < num_elements; ++i) {
    TF_RETURN_IF_ERROR(buffered_file->ReadVarint64(&string_lengths[i]));
    if (string_lengths[i] <= UINT32_MAX) {
      // We need to do this because older checkpoints only used uint32s and we
      // should still support them.
      uint32_t elem_size_uint32 = static_cast<uint32_t>(string_lengths[i]);
      if (need_to_swap_bytes) {
        // Checksum would have been computed on the source machine's byte order
        elem_size_uint32 = BYTE_SWAP_32(elem_size_uint32);
      }
      *actual_crc32c = crc32c::Extend(
          *actual_crc32c, reinterpret_cast<const char*>(&elem_size_uint32),
          sizeof(uint32_t));
    } else {
      uint64_t length = string_lengths[i];
      if (need_to_swap_bytes) {
        length = BYTE_SWAP_64(length);
      }
      *actual_crc32c =
          crc32c::Extend(*actual_crc32c, reinterpret_cast<const char*>(&length),
                         sizeof(uint64_t));
    }
  }
  const size_t length_bytes = buffered_file->Tell() - offset;
  if (length_bytes > size || size - length_bytes < sizeof(uint32_t)) {
    return errors::DataLoss(
        "String lengths and checksum exceed bundle entry size ", size);
  }

  // Reads the length-checksum.
  uint32_t raw_length_checksum = 0;  // Bytes in file
  uint32_t length_checksum = 0;      // In-memory representation
  size_t unused_bytes_read = 0;
  TF_RETURN_IF_ERROR(buffered_file->ReadNBytes(
      sizeof(uint32_t), reinterpret_cast<char*>(&raw_length_checksum),
      &unused_bytes_read));
  length_checksum = need_to_swap_bytes ? BYTE_SWAP_32(raw_length_checksum)
                                       : raw_length_checksum;
  if (crc32c::Unmask(length_checksum) != *actual_crc32c) {
    return absl::DataLossError(absl::StrCat(
        "The length checksum does not match: expected ",
        absl::StrFormat("%08u", crc32c::Unmask(length_checksum)),
        " but actual is ", absl::StrFormat("%08u", *actual_crc32c)));
  }
  *actual_crc32c = crc32c::Extend(*actual_crc32c,
                                  reinterpret_cast<char*>(&raw_length_checksum),
                                  sizeof(uint32_t));

  // Validate the combined payload against the bytes left after the length
  // table and its checksum, without overflowing a sum of string lengths.
  size_t remaining_bytes = size - length_bytes - sizeof(uint32_t);
  for (const uint64_t string_length : string_lengths) {
    if (string_length > remaining_bytes) {
      return errors::DataLoss(
          "String data exceeds remaining bundle entry bytes: ", string_length,
          " > ", remaining_bytes);
    }
    remaining_bytes -= string_length;
  }

  // Reads the actual string bytes.
  for (size_t i = 0; i < num_elements; ++i) {
    const uint64_t string_length = string_lengths[i];
    tstring* buffer = &destination[i];

    buffer->resize(string_length);
    size_t bytes_read = 0;
    TF_RETURN_IF_ERROR(
        buffered_file->ReadNBytes(string_length, &(*buffer)[0], &bytes_read));
    *actual_crc32c = crc32c::Extend(*actual_crc32c, buffer->data(), bytes_read);
  }
  return absl::OkStatus();
}

absl::Status ReadVariantTensor(io::InputBuffer* buffered_file, Tensor* ret,
                               size_t offset, size_t size,
                               uint32_t* actual_crc32c) {
  // On-disk format:
  //   [varint64 len1][bytes variant1][4 byte checksum]
  //   ..
  //   [varint64 lenN][bytes variantN][4 byte checksum]
  // Var "crc32c" checksums all the lens, variant bytes, individual variant
  // checksums (as uint32, not varint32 bytes).
  size_t num_elements = ret->NumElements();
  if (size == 0) {
    if (num_elements == 0) return absl::OkStatus();
    return errors::DataLoss(
        "Nonempty variant tensor has an empty bundle entry");
  }
  // Each element needs at least one length byte and a four-byte checksum.
  if (num_elements > size / (1 + sizeof(uint32_t))) {
    return errors::DataLoss("Variant element count exceeds bundle entry size ",
                            size);
  }

  // Reads the actual string bytes.
  TF_RETURN_IF_ERROR(buffered_file->Seek(offset));
  TF_RETURN_IF_ERROR(buffered_file->Hint(size));
  for (size_t i = 0; i < num_elements; ++i) {
    // Read the serialized variant length.
    uint64_t string_length = 0;
    TF_RETURN_IF_ERROR(buffered_file->ReadVarint64(&string_length));
    // Tell() includes all preceding elements and the current length varint.
    // Reserve the checksum bytes before allocating or reading the payload.
    const size_t consumed_bytes = buffered_file->Tell() - offset;
    if (consumed_bytes > size || size - consumed_bytes < sizeof(uint32_t) ||
        string_length > size - consumed_bytes - sizeof(uint32_t)) {
      return errors::DataLoss(
          "Variant data and checksum exceed remaining bundle entry bytes");
    }
    *actual_crc32c = crc32c::Extend(
        *actual_crc32c, reinterpret_cast<const char*>(&string_length),
        sizeof(uint64_t));
    // Read the actual serialized variant.
    std::string buffer;
    buffer.resize(string_length);
    size_t bytes_read = 0;
    TF_RETURN_IF_ERROR(
        buffered_file->ReadNBytes(string_length, &buffer[0], &bytes_read));
    *actual_crc32c = crc32c::Extend(*actual_crc32c, buffer.data(), bytes_read);
    VariantTensorDataProto proto;
    if (!proto.ParseFromString(buffer)) {
      return absl::DataLossError(
          absl::StrCat("Unable to parse VariantTensorDataProto from ",
                       "buffer of size ", string_length, ". ",
                       "Bundle entry offset: ", offset, " size: ", size));
    }
    Variant v = proto;
    const std::string variant_type_name = v.TypeName();
    if (!DecodeUnaryVariant(&v)) {
      return absl::InternalError(absl::StrCat(
          "Could not decode variant with type_name: \"", variant_type_name,
          "\".  Perhaps you forgot to ", "register a decoder via ",
          "REGISTER_UNARY_VARIANT_DECODE_FUNCTION?"));
    }

    // Read the checksum.
    uint32_t checksum = 0;
    size_t unused_bytes_read = 0;
    TF_RETURN_IF_ERROR(buffered_file->ReadNBytes(
        sizeof(uint32_t), reinterpret_cast<char*>(&checksum),
        &unused_bytes_read));
    if (crc32c::Unmask(checksum) != *actual_crc32c) {
      return absl::DataLossError(absl::StrCat(
          "The checksum after Variant ", i, " does not match.",
          " Expected: ", absl::StrFormat("%08u", crc32c::Unmask(checksum)),
          " Actual: ", absl::StrFormat("%08u", *actual_crc32c)));
    }
    *actual_crc32c = crc32c::Extend(
        *actual_crc32c, reinterpret_cast<char*>(&checksum), sizeof(uint32_t));

    ret->flat<Variant>()(i) = std::move(v);
  }

  return absl::OkStatus();
}

char* GetBackingBuffer(const Tensor& val) {
  CHECK(DataTypeCanUseMemcpy(val.dtype())) << val.dtype();
  return const_cast<char*>(val.tensor_data().data());
}

tstring* GetStringBackingBuffer(const Tensor& val) {
  CHECK_EQ(DT_STRING, val.dtype());
  return const_cast<tstring*>(val.flat<tstring>().data());
}

absl::Status ParseEntryProto(absl::string_view key, absl::string_view value,
                             protobuf::MessageLite* out) {
  if (!out->ParseFromString(value)) {
    return absl::DataLossError(
        absl::StrCat("Entry for key ", key, " not parseable."));
  }
  return absl::OkStatus();
}

// Serializes the data bytes of the non-string tensor "val".  Discards the
// original content of "bytes_written", and on OK updates it with number of
// bytes written.
// REQUIRES: val.dtype() != DT_STRING
absl::Status WriteTensor(const Tensor& val, tsl::BufferedWritableFile* out,
                         size_t* bytes_written) {
  DCHECK_NE(val.dtype(), DT_STRING);
  DCHECK_NE(val.dtype(), DT_VARIANT);
  *bytes_written = val.TotalBytes();
  char* buf = GetBackingBuffer(val);
  VLOG(1) << "Appending " << *bytes_written << " bytes to file";
  return out->Append(absl::string_view(buf, *bytes_written));
}

// Serializes string tensor "val".  "bytes_written" is treated in the same
// fashion as WriteTensor().
//
// Checksums all bytes written and stores it into "crc32c".
// REQUIRES: val.dtype() == DT_STRING
absl::Status WriteStringTensor(const Tensor& val,
                               tsl::BufferedWritableFile* out,
                               size_t* bytes_written, uint32_t* crc32c) {
  // On-disk format:
  //   [varint64 len0]..[varint64 lenL][4 byte cksum on lengths][string bytes]
  // Var "crc32c" checksums the string lengths (as uint64, not varint64 bytes),
  // the length-checksum, and all the string bytes.
  DCHECK_EQ(val.dtype(), DT_STRING);
  const tstring* strings = GetStringBackingBuffer(val);

  // Writes the varint lengths.
  std::string lengths;
  lengths.reserve(val.NumElements());  // At least 1 byte per element.
  *crc32c = 0;
  for (int64_t i = 0; i < val.NumElements(); ++i) {
    const tstring* elem = &strings[i];
    DCHECK_EQ(elem->size(), static_cast<uint64_t>(elem->size()));
    const uint64_t elem_size = static_cast<uint64_t>(elem->size());

    core::PutVarint64(&lengths, elem_size);
    if (elem_size <= UINT32_MAX) {
      // We need to do this because older checkpoints only used uint32s and we
      // should still support them.
      const uint32_t elem_size_uint32 = static_cast<uint32_t>(elem_size);
      *crc32c = crc32c::Extend(*crc32c,
                               reinterpret_cast<const char*>(&elem_size_uint32),
                               sizeof(uint32_t));
    } else {
      *crc32c = crc32c::Extend(
          *crc32c, reinterpret_cast<const char*>(&elem_size), sizeof(uint64_t));
    }
  }
  TF_RETURN_IF_ERROR(out->Append(lengths));
  *bytes_written = lengths.size();

  // Writes the length checksum.
  const uint32_t length_checksum = crc32c::Mask(*crc32c);
  TF_RETURN_IF_ERROR(out->Append(absl::string_view(
      reinterpret_cast<const char*>(&length_checksum), sizeof(uint32_t))));
  *crc32c =
      crc32c::Extend(*crc32c, reinterpret_cast<const char*>(&length_checksum),
                     sizeof(uint32_t));
  *bytes_written += sizeof(uint32_t);

  // Writes all the string bytes out.
  for (int64_t i = 0; i < val.NumElements(); ++i) {
    const tstring* string = &strings[i];
    TF_RETURN_IF_ERROR(out->Append(*string));
    *bytes_written += string->size();
    *crc32c = crc32c::Extend(*crc32c, string->data(), string->size());
  }
  return absl::OkStatus();
}

absl::Status WriteVariantTensor(const Tensor& val,
                                tsl::BufferedWritableFile* out,
                                size_t* bytes_written, uint32_t* crc32c) {
  // On-disk format:
  //   [varint64 len1][bytes variant1][4 byte checksum]
  //   ..
  //   [varint64 lenN][bytes variantN][4 byte checksum]
  // Var "crc32c" checksums all the lens, variant bytes, individual variant
  // checksums (as uint32, not varint32 bytes).
  DCHECK_EQ(val.dtype(), DT_VARIANT);

  *crc32c = 0;
  *bytes_written = 0;
  for (int64_t i = 0; i < val.NumElements(); ++i) {
    VariantTensorData data;
    val.flat<Variant>()(i).Encode(&data);
    VariantTensorDataProto proto;
    data.ToProto(&proto);
    std::string elem;
    if (!proto.SerializeToString(&elem)) {
      return absl::UnknownError(absl::StrCat(
          "Failed to serialize tensor data of size ", proto.ByteSizeLong(),
          ". Tensor: ", val.flat<Variant>()(i).DebugString()));
    }

    // Write the length of the serialized variant.
    DCHECK_EQ(elem.size(), static_cast<uint64_t>(elem.size()));
    const auto elem_size = static_cast<uint64_t>(elem.size());
    std::string len;
    core::PutVarint64(&len, elem_size);
    TF_RETURN_IF_ERROR(out->Append(len));
    *crc32c = crc32c::Extend(*crc32c, reinterpret_cast<const char*>(&elem_size),
                             sizeof(uint64_t));
    *bytes_written += len.size();

    // Write the serialized variant.
    TF_RETURN_IF_ERROR(out->Append(elem));
    *crc32c = crc32c::Extend(*crc32c, elem.data(), elem.size());
    *bytes_written += elem.size();

    // Write the checksum.
    const uint32_t length_checksum = crc32c::Mask(*crc32c);
    TF_RETURN_IF_ERROR(out->Append(absl::string_view(
        reinterpret_cast<const char*>(&length_checksum), sizeof(uint32_t))));
    *crc32c =
        crc32c::Extend(*crc32c, reinterpret_cast<const char*>(&length_checksum),
                       sizeof(uint32_t));
    *bytes_written += sizeof(uint32_t);
  }

  return absl::OkStatus();
}

// Returns whether "slice_spec" is a full slice, with respect to the full shape.
//
// This can happen say, when "slice_spec" is
// "TensorSlice(full_tensor_shape.dims())", or when it is "TensorSlice({{0,
// dim(0)}, ..., {0, dim(N)}})" -- a degenerate case we need to guard against.
bool IsFullSlice(const TensorSlice& slice_spec,
                 const TensorShape& full_tensor_shape) {
  if (slice_spec.IsFull()) {
    return true;
  } else {
    TensorShape sliced_shape;
    slice_spec.SliceTensorShape(full_tensor_shape, &sliced_shape).IgnoreError();
    return sliced_shape == full_tensor_shape;
  }
}

// Returns whether BundleReader::ReadSlicesInParallel() supports "dtype": the
// types that the sequential slice copy below supports, except the 4-bit types.
// Other types, including the 4-bit types, are read one slice after another.
bool CanReadSlicesInParallel(DataType dtype) {
  switch (dtype) {
    case DT_FLOAT:
    case DT_DOUBLE:
    case DT_INT32:
    case DT_UINT8:
    case DT_INT16:
    case DT_INT8:
    case DT_COMPLEX64:
    case DT_COMPLEX128:
    case DT_INT64:
    case DT_BOOL:
    case DT_QINT32:
    case DT_QUINT8:
    case DT_QINT8:
    case DT_BFLOAT16:
      return true;
    default:
      return false;
  }
}

// Returns whether "slice" covers all of "shape" in every dimension after the
// first, so that it is a block of whole rows in row-major order.
bool IsFullAfterFirstDim(const TensorSlice& slice, const TensorShape& shape) {
  for (int d = 1; d < shape.dims(); ++d) {
    if (!slice.IsFullAt(d) &&
        (slice.start(d) != 0 || slice.length(d) != shape.dim_size(d))) {
      return false;
    }
  }
  return true;
}

absl::Status CorruptFileError(const absl::Status& in_status,
                              const std::string& filename,
                              const std::string& detail) {
  if (in_status.ok()) {
    return absl::InternalError(
        absl::StrCat("Unable to read file (", filename,
                     "). Perhaps the file is corrupt or was produced by "
                     "a newer version of TensorFlow with format changes "
                     "(",
                     detail, ")"));
  }
  return absl::Status(
      in_status.code(),
      strings::StrCat("Unable to read file (", filename,
                      "). Perhaps the file is corrupt or was produced by a "
                      "newer version of TensorFlow with format changes (",
                      detail, "): ", in_status.message()));
}

table::Options TableBuilderOptions() {
  table::Options o;
  // Compressed tables cannot be read by TensorFlow releases prior to 1.1.
  // To smoothen the transition, compressed writes are disabled for now
  // (version 1.2) with the intention that they will be enabled again at
  // some point (perhaps the 1.3 release?).
  o.compression = table::kNoCompression;
  return o;
}

// Writes zeros to output buffer to align the next write to the requested
// alignment. "size" is the current size of the buffer and is updated to the
// new size.
absl::Status PadAlignment(tsl::BufferedWritableFile* out, int alignment,
                          int64_t* size) {
  int bytes_over = *size % alignment;
  if (bytes_over == 0) {
    return absl::OkStatus();
  }
  int bytes_to_write = alignment - bytes_over;
  absl::Status status = out->Append(std::string(bytes_to_write, '\0'));
  if (status.ok()) {
    *size += bytes_to_write;
  }
  return status;
}

}  // namespace

BundleWriter::BundleWriter(Env* env, absl::string_view prefix,
                           const Options& options)
    : env_(env), options_(options), prefix_(prefix), out_(nullptr), size_(0) {
  status_ = env_->HasAtomicMove(prefix_, &use_temp_file_);
  if (!status_.ok()) return;

  data_path_ = DataFilename(prefix_, 0, 1);
  metadata_path_ = MetaFilename(prefix_);
  if (use_temp_file_) {
    data_path_ = absl::StrCat(data_path_, ".tempstate", random::New64());
    metadata_path_ =
        absl::StrCat(metadata_path_, ".tempstate", random::New64());
  }

  status_ = env_->CreateDir(std::string(io::Dirname(prefix_)));
  if (!status_.ok() && !absl::IsAlreadyExists(status_)) {
    return;
  }

  std::unique_ptr<WritableFile> wrapper;
  status_ = env_->NewWritableFile(data_path_, &wrapper);
  if (!status_.ok()) return;
  out_ = std::make_unique<tsl::BufferedWritableFile>(
      std::move(wrapper), 8 << 20 /* 8MB write buffer */);

  VLOG(1) << "Writing to file " << data_path_;
}

absl::Status BundleWriter::Add(absl::string_view key, const Tensor& val) {
  if (!status_.ok()) return status_;
  CHECK_NE(key, kHeaderEntryKey);
  const std::string key_string(key);
  if (entries_.find(key_string) != entries_.end()) {
    status_ =
        absl::InvalidArgumentError(absl::StrCat("Adding duplicate key: ", key));
    return status_;
  }

  BundleEntryProto* entry = &entries_[key_string];
  entry->set_dtype(val.dtype());
  val.shape().AsProto(entry->mutable_shape());
  entry->set_shard_id(0);
  entry->set_offset(size_);

  // Updates the data file.
  size_t data_bytes_written = 0;
  uint32_t crc32c = 0;
  out_->reset_crc32();
  if (val.dtype() == DT_STRING) {
    status_ = WriteStringTensor(val, out_.get(), &data_bytes_written, &crc32c);
  } else if (val.dtype() == DT_VARIANT) {
    status_ = WriteVariantTensor(val, out_.get(), &data_bytes_written, &crc32c);
  } else {
    status_ = WriteTensor(val, out_.get(), &data_bytes_written);
    crc32c = out_->crc32();
  }

  if (status_.ok()) {
    entry->set_size(data_bytes_written);
    entry->set_crc32c(crc32c::Mask(crc32c));
    size_ += data_bytes_written;
    status_ = PadAlignment(out_.get(), options_.data_alignment, &size_);
  }
  return status_;
}

absl::Status BundleWriter::AddSlice(absl::string_view full_tensor_key,
                                    const TensorShape& full_tensor_shape,
                                    const TensorSlice& slice_spec,
                                    const Tensor& slice_tensor) {
  if (!status_.ok()) return status_;
  CHECK_NE(full_tensor_key, kHeaderEntryKey);

  // If just a singleton full slice, use the regular Add() to be more efficient.
  if (IsFullSlice(slice_spec, full_tensor_shape)) {
    return Add(full_tensor_key, slice_tensor);
  }

  // Inserts/updates the full tensor's metadata entry.
  //
  // In the case of a sharded save, MergeBundles() is responsible for merging
  // the "slices" field of multiple metadata entries corresponding to the same
  // full tensor.
  const std::string full_tensor_key_string(full_tensor_key);
  BundleEntryProto* full_entry = &entries_[full_tensor_key_string];
  if (full_entry->dtype() != DT_INVALID) {
    CHECK_EQ(full_entry->dtype(), slice_tensor.dtype());
  }
  if (full_entry->has_shape()) {
    CHECK(TensorShape(full_entry->shape()) == full_tensor_shape);
  }

  // Populates dtype, shape, and slices.  Intentionally leaving out shard_id and
  // offset, which do not make sense for this full tensor entry.
  full_entry->set_dtype(slice_tensor.dtype());
  full_tensor_shape.AsProto(full_entry->mutable_shape());
  TensorSliceProto* slice_proto = full_entry->add_slices();
  slice_spec.AsProto(slice_proto);

  // The slice itself is handled by a regular Add(), which includes adding its
  // own metadata entry, and writing out the slice's values.
  const std::string slice_name =
      checkpoint::EncodeTensorNameSlice(full_tensor_key_string, slice_spec);
  status_ = Add(slice_name, slice_tensor);
  return status_;
}

// TODO(zongheng): on metadata write failure or !status_.ok(), consider removing
// the orphaned data file.
absl::Status BundleWriter::Finish() {
  if (out_) {
    status_.Update(out_->Close());
    out_ = nullptr;
    if (status_.ok()) {
      if (use_temp_file_) {
        status_ =
            Env::Default()->RenameFile(data_path_, DataFilename(prefix_, 0, 1));
      }
    } else {
      Env::Default()->DeleteFile(data_path_).IgnoreError();
    }
  }
  if (!status_.ok()) return status_;
  // Build key -> BundleEntryProto table.
  std::unique_ptr<WritableFile> file;
  status_ = env_->NewWritableFile(metadata_path_, &file);
  if (!status_.ok()) return status_;
  {
    // N.B.: the default use of Snappy compression may not be supported on all
    // platforms (e.g. Android).  The metadata file is small, so this is fine.
    table::Options options;
    options.compression = table::kNoCompression;
    table::TableBuilder builder(options, file.get());
    // Header entry.
    BundleHeaderProto header;
    header.set_num_shards(1);
    header.set_endianness(BundleHeaderProto::LITTLE);
    if (!port::kLittleEndian) header.set_endianness(BundleHeaderProto::BIG);
    VersionDef* version = header.mutable_version();
    version->set_producer(kTensorBundleVersion);
    version->set_min_consumer(kTensorBundleMinConsumer);

    builder.Add(kHeaderEntryKey, header.SerializeAsString());

    // All others.
    for (const auto& p : entries_) {
      builder.Add(p.first, p.second.SerializeAsString());
    }
    status_ = builder.Finish();
  }
  status_.Update(file->Close());
  if (!status_.ok()) {
    Env::Default()->DeleteFile(metadata_path_).IgnoreError();
    return status_;
  } else if (use_temp_file_) {
    status_ = Env::Default()->RenameFile(metadata_path_, MetaFilename(prefix_));
    if (!status_.ok()) return status_;
  }
  status_ = absl::InternalError("BundleWriter is closed");
  return absl::OkStatus();
}

// Merging tensor bundles.

// Accumulator of metadata states during a merge.
struct MergeState {
  // Accumulated from the header entries.
  int num_shards = 0;

  // Derives "endianness" and "version" from the first bundle merged (hence the
  // "seen_first_bundle" guard).  The two fields must be the same for all
  // bundles in a merge.
  bool seen_first_bundle = false;
  BundleHeaderProto_Endianness endianness;
  VersionDef version;

  // Tensor key -> BundleEntryProto.
  std::map<std::string, BundleEntryProto> entries;
  // Data file path -> new shard id in the final merged bundle.
  std::unordered_map<std::string, int32_t> shard_ids;
};

// Merges entries of "prefix" into the accumulator state "merge".
// Returns OK iff the merge succeeds.
static absl::Status MergeOneBundle(Env* env, absl::string_view prefix,
                                   MergeState* merge_state) {
  VLOG(1) << "Merging bundle:" << prefix;
  const std::string filename = MetaFilename(prefix);
  uint64_t file_size;
  TF_RETURN_IF_ERROR(env->GetFileSize(filename, &file_size));
  std::unique_ptr<RandomAccessFile> file;
  TF_RETURN_IF_ERROR(env->NewRandomAccessFile(filename, &file));

  table::Table* table = nullptr;
  TF_RETURN_IF_ERROR(
      table::Table::Open(TableBuilderOptions(), file.get(), file_size, &table));
  std::unique_ptr<table::Table> table_deleter(table);
  std::unique_ptr<table::Iterator> iter(table->NewIterator());

  int num_shards;
  // Process header.
  {
    iter->Seek(kHeaderEntryKey);
    if (!iter->Valid()) {
      return CorruptFileError(iter->status(), filename,
                              "failed to seek to header entry");
    }
    BundleHeaderProto header;
    absl::Status s = ParseEntryProto(iter->key(), iter->value(), &header);
    if (!s.ok()) return CorruptFileError(s, filename, "unable to parse header");

    merge_state->num_shards += header.num_shards();
    if (!merge_state->seen_first_bundle) {
      merge_state->seen_first_bundle = true;
      merge_state->endianness = header.endianness();
      merge_state->version = header.version();
    } else {
      // Validates "endianness".
      if (merge_state->endianness != header.endianness()) {
        return absl::InvalidArgumentError(
            "Merging bundles with conflicting endianness; inputs corrupted?");
      }
      // Validates "version".
      std::string curr_version, merge_version;
      header.version().SerializeToString(&curr_version);
      merge_state->version.SerializeToString(&merge_version);
      if (curr_version != merge_version) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Merging bundles with different format versions: merged ",
            merge_version, " vs. curr ", curr_version));
      }
    }
    num_shards = header.num_shards();
    iter->Next();
  }

  // Loops through the non-header to-merge entries.
  BundleEntryProto to_merge_entry;
  for (; iter->Valid(); iter->Next()) {
    const std::string key(iter->key());
    const auto entry_iter = merge_state->entries.find(key);

    // Illegal: the duplicated entry is a non-slice tensor.
    if (entry_iter != merge_state->entries.end() &&
        entry_iter->second.slices().empty()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Duplicate tensor keyed by ", key,
                       " encountered, when merging prefix: ", prefix));
    }

    TF_RETURN_IF_ERROR(
        ParseEntryProto(iter->key(), iter->value(), &to_merge_entry));
    TensorShape to_merge_shape;
    if (absl::Status shape_status = TensorShape::BuildTensorShape(
            to_merge_entry.shape(), &to_merge_shape);
        !shape_status.ok()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Invalid tensor shape for key ", key, " when merging prefix ", prefix,
          ": ", shape_status.message()));
    }

    // The duplicated entry holds metadata for a sliced full tensor.
    // Allows the duplication and merges "slices".
    if (entry_iter != merge_state->entries.end()) {
      BundleEntryProto& existing_entry = entry_iter->second;
      if (to_merge_entry.slices().empty()) {
        return absl::InternalError(
            absl::StrCat("Duplicate tensor keyed by ", key,
                         "; attempting to merge in a non-slice bundle entry"));
      }
      if (existing_entry.dtype() != to_merge_entry.dtype()) {
        return absl::InvalidArgumentError(
            absl::StrCat("Conflicting dtype for sliced tensor keyed by ", key,
                         " when merging prefix ", prefix, ": ",
                         DataTypeString(existing_entry.dtype()), " vs. ",
                         DataTypeString(to_merge_entry.dtype())));
      }
      // Validated by TensorShape::BuildTensorShape before insertion below.
      const TensorShape existing_shape(existing_entry.shape());
      if (existing_shape != to_merge_shape) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Conflicting shape for sliced tensor keyed by ", key,
            " when merging prefix ", prefix, ": ", existing_shape.DebugString(),
            " vs. ", to_merge_shape.DebugString()));
      }
      // Only needs merge the "slices" field after dtype/shape validation.
      for (int i = 0; i < to_merge_entry.slices_size(); ++i) {
        TensorSliceProto* slot = existing_entry.add_slices();
        *slot = to_merge_entry.slices(i);
      }
      continue;
    }

    // Key doesn't duplicate: a fresh tensor/slice entry.
    auto result = merge_state->shard_ids.insert(
        {DataFilename(prefix, to_merge_entry.shard_id(), num_shards),
         merge_state->shard_ids.size()});
    to_merge_entry.set_shard_id(result.first->second);
    merge_state->entries[key] = to_merge_entry;
  }
  return iter->status();
}

absl::Status MergeBundles(Env* env, absl::Span<const tstring> prefixes,
                          absl::string_view merged_prefix,
                          bool allow_missing_files) {
  // Merges all metadata tables.
  // TODO(zhifengc): KeyValue sorter if it becomes too big.
  MergeState merge;
  absl::Status status = env->CreateDir(std::string(io::Dirname(merged_prefix)));
  if (!status.ok() && !absl::IsAlreadyExists(status)) return status;
  bool atleast_one_file_exists = false;
  for (auto& prefix : prefixes) {
    if (!env->FileExists(MetaFilename(prefix)).ok()) {
      if (allow_missing_files) continue;
      return absl::InvalidArgumentError(
          absl::StrCat("allow_missing_files was set to false and ", prefix,
                       " did not exist.", env->FileExists(prefix).ToString()));
    }
    atleast_one_file_exists = true;
    TF_RETURN_IF_ERROR(MergeOneBundle(env, prefix, &merge));
  }
  if (!atleast_one_file_exists) {
    return absl::InvalidArgumentError(
        "At least one prefix checkpoint file must exist, but none existed.");
  }
  // Renames data files to contain the merged bundle prefix.
  for (const auto& p : merge.shard_ids) {
    VLOG(1) << "Renaming " << p.first << " to "
            << DataFilename(merged_prefix, p.second, merge.shard_ids.size());
    TF_RETURN_IF_ERROR(env->RenameFile(
        p.first,
        DataFilename(merged_prefix, p.second, merge.shard_ids.size())));
  }

  // Writes the final metadata table under the merged prefix.
  std::unique_ptr<WritableFile> merged_metadata;
  TF_RETURN_IF_ERROR(
      env->NewWritableFile(MetaFilename(merged_prefix), &merged_metadata));
  {
    table::TableBuilder builder(TableBuilderOptions(), merged_metadata.get());
    // Header entry.
    BundleHeaderProto header;
    header.set_num_shards(merge.num_shards);
    header.set_endianness(merge.endianness);
    *header.mutable_version() = merge.version;
    builder.Add(kHeaderEntryKey, header.SerializeAsString());
    // All others.
    for (const auto& p : merge.entries) {
      builder.Add(p.first, p.second.SerializeAsString());
    }
    status = builder.Finish();
  }
  status.Update(merged_metadata->Close());
  if (!status.ok()) return status;
  VLOG(1) << "Merged bundles to:" << merged_prefix;

  // Cleanup: best effort based and ignores errors.
  for (const tstring& prefix : prefixes) {
    env->DeleteFile(MetaFilename(prefix)).IgnoreError();
  }
  return status;
}

// Interface for reading a tensor bundle.

BundleReader::BundleReader(
    Env* env, absl::string_view prefix,
    bool enable_multi_threading_for_testing /* = false */)
    : BundleReader(env, prefix, {nullptr, enable_multi_threading_for_testing}) {
}

BundleReader::BundleReader(Env* env, absl::string_view prefix, Options options)
    : env_(env),
      prefix_(prefix),
      cache_(options.cache),
      metadata_(nullptr),
      table_(nullptr),
      index_cache_(nullptr),
      iter_(nullptr),
      need_to_swap_bytes_(false),
      enable_multi_threading_for_testing_(
          options.enable_multi_threading_for_testing) {
  if (cache_ == nullptr) {
    // Make a cache for use just by this BundleReader.
    owned_cache_ = std::make_unique<BundleCache>(env);
    cache_ = owned_cache_.get();
  }

  const std::string filename = MetaFilename(prefix_);
  uint64_t file_size;
  status_ = env_->GetFileSize(filename, &file_size);
  if (!status_.ok()) return;

  // Opens the metadata table.
  std::unique_ptr<RandomAccessFile> wrapper;
  status_ = env_->NewRandomAccessFile(filename, &wrapper);
  if (!status_.ok()) return;
  metadata_ = wrapper.release();

  table::Options o;
  int64_t cache_size;
  absl::Status s =
      ReadInt64FromEnvVar("TF_TABLE_INDEX_CACHE_SIZE_IN_MB", 0, &cache_size);
  if (s.ok() && cache_size > 0) {
    index_cache_ = table::NewLRUCache(cache_size << 20);
    o.block_cache = index_cache_;
  }

  status_ = table::Table::Open(o, metadata_, file_size, &table_);
  if (!status_.ok()) return;
  iter_ = table_->NewIterator();

  // Reads "num_shards_" from the first entry.
  iter_->Seek(kHeaderEntryKey);
  if (!iter_->Valid()) {
    status_ = CorruptFileError(iter_->status(), filename,
                               "failed to seek to header entry");
    return;
  }
  BundleHeaderProto header;
  status_ = ParseEntryProto(iter_->key(), iter_->value(), &header);
  if (!status_.ok()) {
    status_ = CorruptFileError(status_, filename, "unable to parse header");
    return;
  }
  num_shards_ = header.num_shards();
  if ((header.endianness() == BundleHeaderProto::BIG && port::kLittleEndian) ||
      (header.endianness() == BundleHeaderProto::LITTLE &&
       !port::kLittleEndian)) {
    need_to_swap_bytes_ = true;
  }
  status_ = CheckVersions(header.version(), kTensorBundleVersion,
                          kTensorBundleMinProducer, "Checkpoint", "checkpoint");
}

BundleReader::~BundleReader() {
  delete metadata_;
  delete iter_;
  delete table_;
  if (index_cache_) {
    delete index_cache_;
  }
  for (auto& temp : data_) {
    delete temp.second;
  }
  for (auto& temp : tensor_slices_) {
    delete temp.second;
  }
  data_.clear();
  tensor_slices_.clear();
}

absl::Status BundleReader::GetBundleEntryProto(absl::string_view key,
                                               BundleEntryProto* entry) {
  entry->Clear();
  TF_CHECK_OK(status_);
  Seek(key);
  if (!iter_->Valid() || iter_->key() != key) {
    return absl::NotFoundError(
        absl::StrCat("Key ", key, " not found in checkpoint"));
  }

  BundleEntryProto entry_copy;
  TF_RETURN_IF_ERROR(
      ParseEntryProto(iter_->key(), iter_->value(), &entry_copy));
  if (!TensorShape::IsValid(entry_copy.shape())) {
    return absl::DataLossError(
        absl::StrCat("Invalid tensor shape: ", key, " ",
                     entry_copy.shape().ShortDebugString()));
  }

  entry->Swap(&entry_copy);
  return absl::OkStatus();
}

absl::Status BundleReader::GetValue(const BundleEntryProto& entry,
                                    Tensor* val) {
  if (!TensorShape::IsValid(entry.shape())) {
    return absl::DataLossError(absl::StrCat("Invalid tensor shape: ", key(),
                                            " ",
                                            entry.shape().ShortDebugString()));
  }
  const TensorShape stored_shape(entry.shape());
  TF_RETURN_IF_ERROR(ValidateVariableLengthEntrySize(
      entry, stored_shape.num_elements(), key()));
  if (entry.offset() < 0 ||
      entry.offset() > (std::numeric_limits<int64_t>::max)() - entry.size()) {
    return absl::DataLossError(
        absl::StrCat("Invalid offset in bundle entry: key ", key(), "; offset ",
                     entry.offset(), "; size ", entry.size()));
  }

  std::optional<Tensor> owned_ret;
  Tensor* ret = val;
  if (val->NumElements() == 0) {
    ret = &owned_ret.emplace(entry.dtype(), stored_shape);
  } else if (val->NumElements() != stored_shape.num_elements()) {
    return absl::DataLossError(
        absl::StrCat("Invalid element count in bundle entry: key ", key(),
                     "; stored elements ", stored_shape.num_elements(),
                     "; expected elements ", val->NumElements()));
  }

  // Validates the "size" field.
  if (entry.dtype() != DT_STRING && entry.dtype() != DT_VARIANT) {
    if (entry.size() != ret->TotalBytes()) {
      return absl::DataLossError(absl::StrCat(
          "Invalid size in bundle entry: key ", key(), "; stored size ",
          entry.size(), "; expected size ", ret->TotalBytes()));
    }
  }

  // Open the data file if it has not been opened.
  io::InputBuffer* buffered_file = data_[entry.shard_id()];
  if (buffered_file == nullptr) {
    RandomAccessFile* file = nullptr;
    TF_RETURN_IF_ERROR(cache_->GetFile(
        DataFilename(prefix_, entry.shard_id(), num_shards_), &file));
    buffered_file = new io::InputBuffer(file, kBufferSize);
    data_[entry.shard_id()] = buffered_file;
  }
  CHECK(buffered_file != nullptr);

  TF_RETURN_IF_ERROR(buffered_file->Seek(entry.offset()));
  uint32_t actual_crc32c = 0;

  if (DataTypeCanUseMemcpy(entry.dtype())) {
    char* backing_buffer = const_cast<char*>((ret->tensor_data().data()));
    auto short_read_error = [&entry, this](size_t actual, int64_t expected) {
      return absl::DataLossError(absl::StrCat(
          "Read ", actual, " bytes instead of ", expected,
          " for tensor in shard ", entry.shard_id(), " of ", prefix_));
    };
    if (entry.size() > kBufferSize || enable_multi_threading_for_testing_) {
      if (!enable_multi_threading_for_testing_ &&
          entry.size() < kLargeTensorThreshold) {
        absl::string_view sp;
        TF_RETURN_IF_ERROR(buffered_file->file()->Read(
            entry.offset(), sp, absl::MakeSpan(backing_buffer, entry.size())));
        if (sp.size() != static_cast<size_t>(entry.size())) {
          return short_read_error(sp.size(), entry.size());
        }
        if (sp.data() != backing_buffer) {
          memmove(backing_buffer, sp.data(), entry.size());
        }
      } else if (entry.size() > 0) {
        int64_t section_size = kMinSectionSize;
        int64_t thread_pool_size = 1 + (entry.size() - 1) / kMinSectionSize;
        if (thread_pool_size > kMaxFileReadThreads ||
            enable_multi_threading_for_testing_) {
          section_size = 1 + (entry.size() - 1) / kMaxFileReadThreads;
          thread_pool_size = 1 + (entry.size() - 1) / section_size;
        }

        std::vector<absl::Status> statuses(thread_pool_size);
        auto reader_pool = std::make_unique<thread::ThreadPool>(
            Env::Default(), "restore_large_tensor", thread_pool_size);

        for (int i = 0; i < thread_pool_size; ++i) {
          reader_pool->Schedule([&, i]() {
            const int64_t offset = static_cast<int64_t>(i) * section_size;
            const int64_t size = std::min(section_size, entry.size() - offset);
            std::unique_ptr<RandomAccessFile> section_reader = nullptr;
            absl::string_view sp;
            if (auto file_status = env_->NewRandomAccessFile(
                    DataFilename(prefix_, entry.shard_id(), num_shards_),
                    &section_reader);
                !file_status.ok()) {
              statuses[i] = file_status;
              return;
            }

            auto backing_buffer_current_pos = backing_buffer + offset;
            auto status = section_reader->Read(
                entry.offset() + offset, sp,
                absl::MakeSpan(backing_buffer_current_pos, size));
            if (!status.ok()) {
              statuses[i] = std::move(status);
              return;
            }
            if (sp.size() != static_cast<size_t>(size)) {
              statuses[i] = short_read_error(sp.size(), size);
              return;
            }
            if (sp.data() != backing_buffer_current_pos) {
              memmove(backing_buffer_current_pos, sp.data(), size);
            }
          });
        }
        reader_pool = nullptr;  // Wait for reads to finish

        for (const auto& status : statuses) {
          TF_RETURN_IF_ERROR(status);
        }
      }
    } else {
      size_t bytes_read = 0;
      TF_RETURN_IF_ERROR(
          buffered_file->ReadNBytes(entry.size(), backing_buffer, &bytes_read));
      if (bytes_read != static_cast<size_t>(entry.size())) {
        return short_read_error(bytes_read, entry.size());
      }
    }
    // Note that we compute the checksum *before* byte-swapping. The checksum
    // should be on the bytes in the order they appear in the file.
    actual_crc32c = crc32c::Value(backing_buffer, entry.size());
    if (need_to_swap_bytes_) {
      TF_RETURN_IF_ERROR(ByteSwapTensor(ret));
    }
  } else if (entry.dtype() == DT_VARIANT) {
    if (need_to_swap_bytes_) {
      return absl::UnimplementedError(absl::StrCat(
          "TensorBundle at ", prefix_,
          "is of a different endianness than this machine's hardware, and "
          "the bundle contains a variant (arbitrary C++ type) tensor. "
          "Byte-swapping of variant tensors is not currently implemented."));
    }
    // Relies on io::InputBuffer's buffering, because we issue many neighboring
    // reads for a single string tensor.
    TF_RETURN_IF_ERROR(ReadVariantTensor(buffered_file, ret, entry.offset(),
                                         entry.size(), &actual_crc32c));
  } else {
    // Relies on io::InputBuffer's buffering, because we issue many neighboring
    // reads for a single string tensor.
    TF_RETURN_IF_ERROR(ReadStringTensor(
        buffered_file, ret->NumElements(), entry.offset(), entry.size(),
        GetStringBackingBuffer(*ret), &actual_crc32c, need_to_swap_bytes_));
  }
  if (crc32c::Unmask(entry.crc32c()) != actual_crc32c) {
    return absl::DataLossError(absl::StrCat(
        "TensorBundle at ", prefix_, " shard ", entry.shard_id(), " (",
        entry.size(), " bytes): Checksum does not match: stored ",
        absl::StrFormat("%08u", crc32c::Unmask(entry.crc32c())),
        " vs. calculated on the restored bytes ", actual_crc32c));
  }

  if (owned_ret.has_value()) {
    *val = std::move(*owned_ret);
  }
  return absl::OkStatus();
}

absl::Status BundleReader::Lookup(absl::string_view key, Tensor* val) {
  CHECK(val != nullptr);
  BundleEntryProto entry;
  TF_RETURN_IF_ERROR(GetBundleEntryProto(key, &entry));

  if (entry.slices().empty()) {
    return GetValue(entry, val);
  } else {
    return GetSliceValue(
        key, entry,
        /* a full slice */ TensorSlice(TensorShape(entry.shape()).dims()), val);
  }
}

absl::Status BundleReader::ReadCurrent(Tensor* val) {
  CHECK(val != nullptr);
  BundleEntryProto entry;
  TF_RETURN_IF_ERROR(ParseEntryProto(iter_->key(), iter_->value(), &entry));
  if (!TensorShape::IsValid(entry.shape())) {
    return absl::DataLossError(
        absl::StrCat("Invalid tensor shape: ", iter_->key(), " ",
                     entry.shape().ShortDebugString()));
  }

  if (entry.slices().empty()) {
    return GetValue(entry, val);
  } else {
    return GetSliceValue(
        iter_->key(), entry,
        /* a full slice */ TensorSlice(TensorShape(entry.shape()).dims()), val);
  }
}

absl::Status BundleReader::LookupTensorSlices(
    absl::string_view key, std::vector<TensorSlice>* slices) {
  DCHECK(slices != nullptr);
  slices->clear();
  BundleEntryProto entry;
  TF_RETURN_IF_ERROR(GetBundleEntryProto(key, &entry));
  std::vector<TensorSlice> parsed_slices;
  parsed_slices.reserve(entry.slices_size());
  for (const auto& slice : entry.slices()) {
    TensorSlice parsed_slice;
    TF_RETURN_IF_ERROR(TensorSlice::BuildTensorSlice(slice, &parsed_slice));
    parsed_slices.push_back(std::move(parsed_slice));
  }
  slices->swap(parsed_slices);
  return absl::OkStatus();
}

absl::Status BundleReader::LookupSlice(absl::string_view full_tensor_key,
                                       const TensorSlice& slice_spec,
                                       Tensor* val) {
  CHECK(val != nullptr);
  BundleEntryProto entry;
  TF_RETURN_IF_ERROR(GetBundleEntryProto(full_tensor_key, &entry));
  return GetSliceValue(full_tensor_key, entry, slice_spec, val);
}

absl::Status BundleReader::GetSliceValue(
    absl::string_view full_tensor_key,
    const BundleEntryProto& full_tensor_entry, const TensorSlice& slice_spec,
    Tensor* val) {
  using checkpoint::TensorSliceSet;
  DCHECK_GE(full_tensor_entry.slices_size(), 0);

  const TensorShape full_shape(TensorShape(full_tensor_entry.shape()));
  // SliceTensorShape only checks the rank and the extent end, so the extents
  // are checked here as TensorSlice::BuildTensorSlice checks them.
  for (int d = 0; d < slice_spec.dims(); ++d) {
    if (slice_spec.IsFullAt(d)) continue;
    const int64_t start = slice_spec.start(d);
    const int64_t length = slice_spec.length(d);
    if (start < 0 || length <= 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Expected non-negative start and positive length but got start = ",
          start, ", length = ", length, ": requested slice for ",
          full_tensor_key, " in dimension ", d));
    }
    // Calculating the extent end must not cause signed integer overflow.
    if (static_cast<uint64_t>(start) + static_cast<uint64_t>(length) >
        (std::numeric_limits<int64_t>::max)()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Extent end exceeds the maximum possible size: requested slice for ",
          full_tensor_key, " in dimension ", d, ", start = ", start,
          ", length = ", length));
    }
  }

  TensorShape destination_shape;
  const absl::Status slice_status =
      slice_spec.SliceTensorShape(full_shape, &destination_shape);
  if (!slice_status.ok()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid requested slice for ", full_tensor_key, ": ",
                     slice_status.message()));
  }
  bool allocate_destination = (val->NumElements() == 0);
  if (!allocate_destination && (val->dtype() != full_tensor_entry.dtype() ||
                                val->shape() != destination_shape)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Destination tensor for ", full_tensor_key, " has dtype ",
        DataTypeString(val->dtype()), " and shape ", val->shape().DebugString(),
        "; expected dtype ", DataTypeString(full_tensor_entry.dtype()),
        " and shape ", destination_shape.DebugString()));
  }

  std::vector<std::pair<TensorSlice, std::string>> details;
  const std::string full_tensor_key_string(full_tensor_key);
  const TensorSliceSet* tss =
      gtl::FindPtrOrNull(tensor_slices_, full_tensor_key_string);

  // Populates the "full tensor key -> TensorSliceSet" cache.
  if (tss == nullptr) {
    // Build the set locally and add it to the cache only after every slice
    // registers, so a malformed slice cannot leave an incomplete set behind
    // for a subsequent lookup.
    auto new_tss =
        std::make_unique<TensorSliceSet>(full_shape, full_tensor_entry.dtype());
    if (full_tensor_entry.slices().empty()) {
      // Special case: a writer has saved a tensor fully, but the reader wants
      // to read in slices.  We therefore register the full slice on-demand here
      // without further complicating the on-disk bundle format.
      TF_RETURN_IF_ERROR(
          new_tss->Register(TensorSlice(full_shape.dims()), /*tag=*/""));
    }
    for (const TensorSliceProto& slice : full_tensor_entry.slices()) {
      TensorSlice stored_slice;
      TF_RETURN_IF_ERROR(TensorSlice::BuildTensorSlice(slice, &stored_slice));
      TF_RETURN_IF_ERROR(new_tss->Register(stored_slice, /*tag=*/""));
    }
    tss = new_tss.get();
    tensor_slices_[full_tensor_key_string] = new_tss.release();
  }
  if (!tss->QueryMeta(slice_spec, &details)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Does not have sufficient slices for partitioned tensor ",
                     full_tensor_key,
                     " to restore in slice_spec: ", slice_spec.DebugString()));
  }

  // With several stored slices, read them in parallel, each from its own file
  // handle, instead of one after another below. Errors here are about this
  // tensor only, so they don't change status_ and the reader stays usable.
  if (details.size() > 1 && !need_to_swap_bytes_ &&
      full_shape.dims() <= kTensorSliceMaxRank &&
      CanReadSlicesInParallel(full_tensor_entry.dtype())) {
    const int64_t element_size_bytes = DataTypeSize(full_tensor_entry.dtype());
    if (MultiplyWithoutOverflow(destination_shape.num_elements(),
                                element_size_bytes) < 0) {
      return absl::DataLossError(
          absl::StrCat("Slice ", slice_spec.DebugString(), " of tensor ",
                       full_tensor_key_string, " with shape ",
                       full_shape.DebugString(), " is too large to restore"));
    }
    std::vector<std::pair<TensorSlice, BundleEntryProto>> stored_slices;
    stored_slices.reserve(details.size());
    // Looks up every stored slice's metadata first: the table iterator is not
    // thread-safe.
    for (const auto& slice_tag_pair : details) {
      const TensorSlice& stored_slice = slice_tag_pair.first;
      BundleEntryProto stored_slice_entry = full_tensor_entry;
      if (!stored_slice.IsFull()) {
        TF_RETURN_IF_ERROR(
            GetBundleEntryProto(checkpoint::EncodeTensorNameSlice(
                                    full_tensor_key_string, stored_slice),
                                &stored_slice_entry));
      }
      if (stored_slice_entry.dtype() != full_tensor_entry.dtype()) {
        return absl::DataLossError(absl::StrCat(
            "Stored slice dtype ", DataTypeString(stored_slice_entry.dtype()),
            " for tensor ", full_tensor_key_string,
            " does not match full tensor dtype ",
            DataTypeString(full_tensor_entry.dtype())));
      }
      TensorShape expected_slice_shape;
      TF_RETURN_IF_ERROR(
          stored_slice.SliceTensorShape(full_shape, &expected_slice_shape));
      if (TensorShape(stored_slice_entry.shape()) != expected_slice_shape) {
        return absl::DataLossError(absl::StrCat(
            "Stored slice shape ",
            TensorShape(stored_slice_entry.shape()).DebugString(),
            " for tensor ", full_tensor_key_string,
            " does not match the expected slice shape ",
            expected_slice_shape.DebugString(), " derived from full shape ",
            full_shape.DebugString()));
      }
      // Checks every slice's size before allocating the destination, so a
      // corrupted bundle can't cause a large allocation.
      const int64_t expected_slice_bytes = MultiplyWithoutOverflow(
          expected_slice_shape.num_elements(), element_size_bytes);
      if (expected_slice_bytes < 0 ||
          stored_slice_entry.size() != expected_slice_bytes) {
        return absl::DataLossError(absl::StrCat(
            "Invalid size in bundle entry for slice ",
            stored_slice.DebugString(), " of tensor ", full_tensor_key_string,
            ": ", stored_slice_entry.size(), " bytes for shape ",
            expected_slice_shape.DebugString()));
      }
      if (stored_slice_entry.shard_id() < 0 ||
          stored_slice_entry.shard_id() >= num_shards_ ||
          stored_slice_entry.offset() < 0) {
        return absl::DataLossError(absl::StrCat(
            "Invalid location in bundle entry for slice ",
            stored_slice.DebugString(), " of tensor ", full_tensor_key_string,
            ": shard ", stored_slice_entry.shard_id(), " of ", num_shards_,
            ", offset ", stored_slice_entry.offset()));
      }
      stored_slices.emplace_back(stored_slice, std::move(stored_slice_entry));
    }
    if (allocate_destination) {
      *val = Tensor(full_tensor_entry.dtype(), destination_shape);
    }
    if (!val->IsInitialized()) {
      return absl::ResourceExhaustedError(
          absl::StrCat("Failed to allocate ", destination_shape.DebugString(),
                       " ", DataTypeString(full_tensor_entry.dtype()),
                       " tensor to restore ", full_tensor_key_string));
    }
    return ReadSlicesInParallel(full_shape, slice_spec, stored_slices, val);
  }

  // The union of the slices in "details" covers "slice_spec".  Performs the
  // copies from each.
  BundleEntryProto stored_slice_entry = full_tensor_entry;
  for (const auto& slice_tag_pair : details) {
    // Seeks for the stored slice.
    const TensorSlice& stored_slice = slice_tag_pair.first;

    // We already have the entry for the full tensor, so don't query again if
    // the slice is full.
    if (!stored_slice.IsFull()) {
      const std::string encoded_stored_slice_name =
          checkpoint::EncodeTensorNameSlice(full_tensor_key_string,
                                            stored_slice);
      status_ =
          GetBundleEntryProto(encoded_stored_slice_name, &stored_slice_entry);
      if (!status_.ok()) return status_;
    }

    if (stored_slice_entry.dtype() != full_tensor_entry.dtype()) {
      return absl::DataLossError(absl::StrCat(
          "Stored slice dtype ", DataTypeString(stored_slice_entry.dtype()),
          " for tensor ", full_tensor_key_string,
          " does not match full tensor dtype ",
          DataTypeString(full_tensor_entry.dtype())));
    }

    // TODO(zongheng): should we take an OpKernelContext, so that we can call
    // allocate_temp()?  Note that without major refactorings to Saver, it's
    // hard for the caller of the tensor bundle module to allocate these
    // precisely-shaped scratch storage.

    // Optimization for the common case: the stored slice can be directly
    // copied to the destination without additional slicing. This is true when
    // either the slices are equal or when they are both full slices having the
    // same shape.
    TensorShape stored_slice_shape(stored_slice_entry.shape());
    if (stored_slice == slice_spec ||
        (stored_slice_shape == destination_shape &&
         IsFullSlice(stored_slice, stored_slice_shape) &&
         IsFullSlice(slice_spec, stored_slice_shape))) {
      VLOG(1) << "Optimized for common case: directly copying into "
                 "pre-allocated buffer; spec: "
              << slice_spec.DebugString();
      if (destination_shape.num_elements() > 0 &&
          stored_slice_shape != destination_shape) {
        return errors::InvalidArgument("Stored slice shape ",
                                       stored_slice_shape.DebugString(),
                                       " for tensor ", full_tensor_key_string,
                                       " does not match destination shape ",
                                       destination_shape.DebugString());
      }
      status_ = GetValue(stored_slice_entry, val);
      return status_;
    }

    // The stored slice's recorded shape must match the geometry obtained by
    // applying "stored_slice" to the full tensor shape. The copy below walks
    // "stored_slice_tensor" using the latter, so a smaller recorded shape (from
    // a crafted checkpoint) would read past the backing buffer. This mirrors
    // the size check in TensorSliceReader::CopySliceData.
    TensorShape expected_slice_shape;
    status_ = stored_slice.SliceTensorShape(full_shape, &expected_slice_shape);
    if (!status_.ok()) return status_;
    if (stored_slice_shape != expected_slice_shape) {
      status_ = absl::DataLossError(
          absl::StrCat("Stored slice shape ", stored_slice_shape.DebugString(),
                       " for tensor ", full_tensor_key_string,
                       " does not match the expected slice shape ",
                       expected_slice_shape.DebugString(),
                       " derived from full shape ", full_shape.DebugString()));
      return status_;
    }

    // Partial string/variant slice copying is unsupported. Reject before
    // constructing a potentially large scratch tensor from stored metadata.
    if (stored_slice_entry.dtype() == DT_STRING ||
        stored_slice_entry.dtype() == DT_VARIANT) {
      return absl::InvalidArgumentError(
          absl::StrCat("Dtype ", DataTypeString(stored_slice_entry.dtype()),
                       " not supported."));
    }

    if (full_shape.dims() > kTensorSliceMaxRank) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Partitioned tensor ", full_tensor_key_string, " has rank ",
          full_shape.dims(), "; slice copying supports at most rank ",
          kTensorSliceMaxRank));
    }

    Tensor stored_slice_tensor(stored_slice_entry.dtype(), stored_slice_shape);
    status_ = GetValue(stored_slice_entry, &stored_slice_tensor);
    if (!status_.ok()) return status_;

    // Copies the intersection over.
    const DataType common_dtype = full_tensor_entry.dtype();
    switch (common_dtype) {
#define HANDLE_COPY(T)                                                 \
  case DataTypeToEnum<T>::value:                                       \
    if (allocate_destination) {                                        \
      *val = Tensor(common_dtype, destination_shape);                  \
      allocate_destination = false;                                    \
    }                                                                  \
    CHECK(CopyDataFromTensorSliceToTensorSlice(                        \
        full_shape, stored_slice, slice_spec,                          \
        stored_slice_tensor.flat<T>().data(), val->flat<T>().data())); \
    break;

      HANDLE_COPY(float)
      HANDLE_COPY(double)
      HANDLE_COPY(int32_t)
      HANDLE_COPY(uint8_t)
      HANDLE_COPY(int16_t)
      HANDLE_COPY(int8_t)
      HANDLE_COPY(complex64)
      HANDLE_COPY(complex128)
      HANDLE_COPY(int64_t)
      HANDLE_COPY(bool)
      HANDLE_COPY(qint32)
      HANDLE_COPY(quint8)
      HANDLE_COPY(qint8)
      HANDLE_COPY(bfloat16)
      HANDLE_COPY(int4)
      HANDLE_COPY(uint4)
      default:
        return absl::InvalidArgumentError(absl::StrCat(
            "Dtype ", DataTypeString(common_dtype), " not supported."));
    }
#undef HANDLE_COPY
  }
  if (allocate_destination) {
    TF_RETURN_IF_ERROR(
        Tensor::BuildTensor(full_tensor_entry.dtype(), destination_shape, val));
  }
  return absl::OkStatus();
}

absl::Status BundleReader::ReadSlicesInParallel(
    const TensorShape& full_shape, const TensorSlice& slice_spec,
    const std::vector<std::pair<TensorSlice, BundleEntryProto>>& stored_slices,
    Tensor* val) {
  const DataType dtype = val->dtype();
  char* const destination = const_cast<char*>(val->tensor_data().data());
  // GetSliceValue checked that the destination's size fits in int64_t.
  const int64_t destination_size_bytes =
      val->NumElements() * DataTypeSize(dtype);

  // If both "slice_spec" and a stored slice are blocks of whole rows, the
  // stored slice's bytes are one contiguous range of "val": tensors of the
  // supported types are dense in row-major order, with no padding.
  const int64_t destination_rows =
      full_shape.dims() > 0 ? val->shape().dim_size(0) : 0;
  const bool destination_is_rows =
      destination_rows > 0 && IsFullAfterFirstDim(slice_spec, full_shape);
  // Exact, since the destination holds whole rows.
  const int64_t row_size_bytes =
      destination_is_rows ? destination_size_bytes / destination_rows : 0;
  const int64_t destination_first_row =
      destination_is_rows && !slice_spec.IsFullAt(0) ? slice_spec.start(0) : 0;

  auto read_one = [&](const TensorSlice& stored_slice,
                      const BundleEntryProto& entry) -> absl::Status {
    // GetSliceValue checked that entry.size() matches the slice's shape.
    const TensorShape stored_shape(entry.shape());
    char* buffer = nullptr;
    bool read_into_place = false;
    if (destination_is_rows && stored_shape.dims() > 0 &&
        IsFullAfterFirstDim(stored_slice, full_shape)) {
      const int64_t first_row =
          stored_slice.IsFullAt(0) ? 0 : stored_slice.start(0);
      if (first_row >= destination_first_row &&
          first_row + stored_shape.dim_size(0) <=
              destination_first_row + destination_rows) {
        // The slice's rows lie within the destination, whose size in bytes
        // fits in int64_t, so neither of these can overflow.
        const int64_t offset_bytes =
            (first_row - destination_first_row) * row_size_bytes;
        if (entry.size() <= destination_size_bytes - offset_bytes) {
          buffer = destination + offset_bytes;
          read_into_place = true;
        }
      }
    }
    Tensor scratch;
    if (!read_into_place) {
      scratch = Tensor(dtype, stored_shape);
      if (!scratch.IsInitialized()) {
        return absl::ResourceExhaustedError(absl::StrCat(
            "Failed to allocate ", entry.size(),
            " bytes to read a slice of shape ", stored_shape.DebugString()));
      }
      buffer = const_cast<char*>(scratch.tensor_data().data());
    }

    // Opens the shard even for a slice with no bytes, so a missing shard is
    // still reported.
    std::unique_ptr<RandomAccessFile> file;
    TF_RETURN_IF_ERROR(env_->NewRandomAccessFile(
        DataFilename(prefix_, entry.shard_id(), num_shards_), &file));
    uint32_t actual_crc32c = 0;  // The checksum of no bytes.
    if (entry.size() > 0) {
      absl::string_view result;
      TF_RETURN_IF_ERROR(file->Read(entry.offset(), result,
                                    absl::MakeSpan(buffer, entry.size())));
      if (result.size() != entry.size()) {
        return absl::DataLossError(absl::StrCat(
            "Read ", result.size(), " bytes instead of ", entry.size(),
            " for a slice in shard ", entry.shard_id(), " of ", prefix_));
      }
      if (result.data() != buffer) {
        memmove(buffer, result.data(), entry.size());
      }
      actual_crc32c = crc32c::Value(buffer, entry.size());
    }
    if (crc32c::Unmask(entry.crc32c()) != actual_crc32c) {
      return absl::DataLossError(absl::StrCat(
          "TensorBundle at ", prefix_, " shard ", entry.shard_id(), " (",
          entry.size(), " bytes): Checksum does not match: stored ",
          absl::StrFormat("%08u", crc32c::Unmask(entry.crc32c())),
          " vs. calculated on the restored bytes ", actual_crc32c));
    }
    if (read_into_place || entry.size() == 0) return absl::OkStatus();

    // Copies the part of the scratch tensor that "slice_spec" covers.
    bool copied = false;
    switch (dtype) {
#define HANDLE_COPY(T)                                                  \
  case DataTypeToEnum<T>::value:                                        \
    copied = CopyDataFromTensorSliceToTensorSlice(                      \
        full_shape, stored_slice, slice_spec, scratch.flat<T>().data(), \
        val->flat<T>().data());                                         \
    break;
      HANDLE_COPY(float)
      HANDLE_COPY(double)
      HANDLE_COPY(int32_t)
      HANDLE_COPY(uint8_t)
      HANDLE_COPY(int16_t)
      HANDLE_COPY(int8_t)
      HANDLE_COPY(complex64)
      HANDLE_COPY(complex128)
      HANDLE_COPY(int64_t)
      HANDLE_COPY(bool)
      HANDLE_COPY(qint32)
      HANDLE_COPY(quint8)
      HANDLE_COPY(qint8)
      HANDLE_COPY(bfloat16)
#undef HANDLE_COPY
      default:
        return absl::InvalidArgumentError(
            absl::StrCat("Dtype ", DataTypeString(dtype), " not supported."));
    }
    if (!copied) {
      return absl::InternalError(
          absl::StrCat("Stored slice ", stored_slice.DebugString(),
                       " does not intersect the requested slice ",
                       slice_spec.DebugString()));
    }
    return absl::OkStatus();
  };

  std::vector<absl::Status> statuses(stored_slices.size());
  {
    const int num_threads = static_cast<int>(
        std::min<size_t>(kMaxFileReadThreads, stored_slices.size()));
    thread::ThreadPool pool(Env::Default(), "restore_tensor_slices",
                            num_threads);
    for (size_t i = 0; i < stored_slices.size(); ++i) {
      pool.Schedule([&, i]() {
        statuses[i] = read_one(stored_slices[i].first, stored_slices[i].second);
      });
    }
  }  // Waits for all reads.
  for (const absl::Status& status : statuses) {
    TF_RETURN_IF_ERROR(status);
  }
  return absl::OkStatus();
}

bool BundleReader::Contains(absl::string_view key) {
  Seek(key);
  return Valid() && (this->key() == key);
}

absl::Status BundleReader::LookupDtypeAndShape(absl::string_view key,
                                               DataType* dtype,
                                               TensorShape* shape) {
  BundleEntryProto entry;
  TF_RETURN_IF_ERROR(GetBundleEntryProto(key, &entry));
  if (!TensorShape::IsValid(entry.shape())) {
    return absl::DataLossError(absl::StrCat("Invalid tensor shape: ", key, " ",
                                            entry.shape().ShortDebugString()));
  }
  const TensorShape stored_shape(entry.shape());
  if (entry.slices().empty()) {
    TF_RETURN_IF_ERROR(ValidateVariableLengthEntrySize(
        entry, stored_shape.num_elements(), key));
  }
  *dtype = entry.dtype();
  *shape = stored_shape;
  return absl::OkStatus();
}

absl::Status BundleReader::LookupTensorShape(absl::string_view key,
                                             TensorShape* shape) {
  DataType ignored;
  return LookupDtypeAndShape(key, &ignored, shape);
}

std::string BundleReader::DebugString() {
  // Format used below emulates that of TensorSliceReader::DebugString().
  std::string shape_str;
  BundleEntryProto entry;
  Seek(kHeaderEntryKey);
  for (Next(); Valid(); Next()) {
    CHECK(entry.ParseFromString(value()));
    if (entry.slices_size() > 0) continue;  // Slice of some partitioned var.

    strings::StrAppend(&shape_str, key(), " (", DataType_Name(entry.dtype()),
                       ") ", TensorShape(entry.shape()).DebugString());
    absl::StrAppend(&shape_str, "\n");
  }
  return shape_str;
}

BundleCache::BundleCache(Env* env) : env_(env) {}

BundleCache::FileState* BundleCache::EnsureOpened(std::string name) {
  // Get the file, opening it if necessary.
  FileState* f;
  {
    absl::MutexLock l(mu_);
    auto& slot = opened_files_[name];
    if (slot == nullptr) {
      slot = std::make_unique<FileState>();
    }
    f = slot.get();
  }

  // Open the file or wait for a concurrent open to complete. We do not hold
  // mu_ here to avoid blocking threads reading from other files.
  absl::call_once(f->once, [this, name = std::move(name), f] {
    f->open_status = env_->NewRandomAccessFile(name, &f->file);
  });

  return f;
}

absl::Status BundleCache::GetFile(const std::string& fname,
                                  RandomAccessFile** file) {
  FileState* f = EnsureOpened(fname);
  *file = f->file.get();
  return f->open_status;
}

namespace {
inline char* AlignedMalloc(size_t size) {
  char* buffer = static_cast<char*>(
      tsl::port::AlignedMalloc(size, static_cast<std::align_val_t>(64)));
  DCHECK(buffer);
  return buffer;
}
}  // namespace

}  // namespace tensorflow
