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
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
// <windows.h> redefines DeleteFile as DeleteFileA/W after env.h undefined it.
// Undefine it again so the Env::DeleteFile calls below compile.
#undef DeleteFile
#endif  // _WIN32

#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/platform/ram_file_system.h"
#include "tensorflow/core/framework/tensor.pb.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_shape.pb.h"
#include "tensorflow/core/framework/tensor_slice.h"
#include "tensorflow/core/framework/tensor_testutil.h"
#include "tensorflow/core/framework/tensor_util.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/framework/variant.h"
#include "tensorflow/core/framework/variant_op_registry.h"
#include "tensorflow/core/framework/versions.pb.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/lib/core/threadpool.h"
#include "tensorflow/core/lib/io/iterator.h"
#include "tensorflow/core/lib/io/path.h"
#include "tensorflow/core/lib/io/table.h"
#include "tensorflow/core/lib/io/table_builder.h"
#include "tensorflow/core/lib/io/table_options.h"
#include "tensorflow/core/lib/strings/str_util.h"
#include "tensorflow/core/lib/strings/strcat.h"
#include "tensorflow/core/platform/env.h"
#include "tensorflow/core/platform/file_system.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/platform/test_benchmark.h"
#include "tensorflow/core/platform/tstring.h"
#include "tensorflow/core/protobuf/error_codes.pb.h"
#include "tensorflow/core/protobuf/tensor_bundle.pb.h"
#include "tensorflow/core/util/saved_tensor_slice_util.h"
#include "tensorflow/core/util/tensor_bundle/byte_swap_tensor.h"
#include "tensorflow/core/util/tensor_bundle/naming.h"

namespace tensorflow {
using ::testing::ElementsAre;

namespace {

// Prepend the current test case's working temporary directory to <prefix>
std::string Prefix(const std::string& prefix) {
  return absl::StrCat(testing::TmpDir(), "/", prefix);
}

// Construct a data input directory by prepending the test data root
// directory to <prefix>
std::string TestdataPrefix(const std::string& prefix) {
  return absl::StrCat(testing::TensorFlowSrcRoot(),
                      "/core/util/tensor_bundle/testdata/", prefix);
}

template <typename T>
Tensor Constant(T v, TensorShape shape) {
  Tensor ret(DataTypeToEnum<T>::value, shape);
  ret.flat<T>().setConstant(v);
  return ret;
}

template <typename T>
Tensor Constant_2x3(T v) {
  return Constant(v, TensorShape({2, 3}));
}

template <typename T>
Tensor Constant_100x100(T v) {
  return Constant(v, TensorShape({100, 100}));
}

Tensor ByteSwap(Tensor t) {
  Tensor ret = tensor::DeepCopy(t);
  TF_EXPECT_OK(ByteSwapTensor(&ret));
  return ret;
}

// Assert that <reader> has a tensor under <key> matching <expected_val> in
// terms of both shape, dtype, and value
template <typename T>
void Expect(BundleReader* reader, const std::string& key,
            const Tensor& expected_val) {
  // Tests for Contains().
  EXPECT_TRUE(reader->Contains(key));
  // Tests for LookupDtypeAndShape().
  DataType dtype;
  TensorShape shape;
  TF_ASSERT_OK(reader->LookupDtypeAndShape(key, &dtype, &shape));
  EXPECT_EQ(expected_val.dtype(), dtype);
  EXPECT_EQ(expected_val.shape(), shape);
  // Tests for Lookup(), checking tensor contents.
  Tensor val(expected_val.dtype(), shape);
  TF_ASSERT_OK(reader->Lookup(key, &val));
  test::ExpectTensorEqual<T>(val, expected_val);
}

template <class T>
void ExpectVariant(BundleReader* reader, const std::string& key,
                   const Tensor& expected_t) {
  // Tests for Contains().
  EXPECT_TRUE(reader->Contains(key));
  // Tests for LookupDtypeAndShape().
  DataType dtype;
  TensorShape shape;
  TF_ASSERT_OK(reader->LookupDtypeAndShape(key, &dtype, &shape));
  // Tests for Lookup(), checking tensor contents.
  EXPECT_EQ(expected_t.dtype(), dtype);
  EXPECT_EQ(expected_t.shape(), shape);
  Tensor actual_t(dtype, shape);
  TF_ASSERT_OK(reader->Lookup(key, &actual_t));
  for (int i = 0; i < expected_t.NumElements(); i++) {
    Variant actual_var = actual_t.flat<Variant>()(i);
    Variant expected_var = expected_t.flat<Variant>()(i);
    EXPECT_EQ(actual_var.TypeName(), expected_var.TypeName());
    auto* actual_val = actual_var.get<T>();
    auto* expected_val = expected_var.get<T>();
    EXPECT_EQ(*expected_val, *actual_val);
  }
}

template <typename T>
void ExpectNext(BundleReader* reader, const Tensor& expected_val) {
  EXPECT_TRUE(reader->Valid());
  reader->Next();
  TF_ASSERT_OK(reader->status());
  Tensor val;
  TF_ASSERT_OK(reader->ReadCurrent(&val));
  test::ExpectTensorEqual<T>(val, expected_val);
}

std::vector<std::string> AllTensorKeys(BundleReader* reader) {
  std::vector<std::string> ret;
  reader->Seek(kHeaderEntryKey);
  reader->Next();
  for (; reader->Valid(); reader->Next()) {
    ret.emplace_back(reader->key());
  }
  return ret;
}

// Writes out the metadata file of a bundle again, with the endianness marker
// bit flipped.
absl::Status FlipEndiannessBit(const std::string& prefix) {
  Env* env = Env::Default();
  const std::string metadata_tmp_path = Prefix("some_tmp_path");
  std::unique_ptr<WritableFile> metadata_file;
  TF_RETURN_IF_ERROR(env->NewWritableFile(metadata_tmp_path, &metadata_file));
  // We create the builder lazily in case we run into an exception earlier, in
  // which case we'd forget to call Finish() and TableBuilder's destructor
  // would complain.
  std::unique_ptr<table::TableBuilder> builder;

  // Reads the existing metadata file, and fills the builder.
  {
    const std::string filename = MetaFilename(prefix);
    uint64_t file_size;
    TF_RETURN_IF_ERROR(env->GetFileSize(filename, &file_size));
    std::unique_ptr<RandomAccessFile> file;
    TF_RETURN_IF_ERROR(env->NewRandomAccessFile(filename, &file));

    table::Table* table = nullptr;
    TF_RETURN_IF_ERROR(
        table::Table::Open(table::Options(), file.get(), file_size, &table));
    std::unique_ptr<table::Table> table_deleter(table);
    std::unique_ptr<table::Iterator> iter(table->NewIterator());

    // Reads the header entry.
    iter->Seek(kHeaderEntryKey);
    CHECK(iter->Valid());
    BundleHeaderProto header;
    CHECK(header.ParseFromString(iter->value()));
    // Flips the endianness.
    if (header.endianness() == BundleHeaderProto::LITTLE) {
      header.set_endianness(BundleHeaderProto::BIG);
    } else {
      header.set_endianness(BundleHeaderProto::LITTLE);
    }
    builder.reset(
        new table::TableBuilder(table::Options(), metadata_file.get()));
    builder->Add(iter->key(), header.SerializeAsString());
    iter->Next();

    // Adds the non-header entries unmodified.
    for (; iter->Valid(); iter->Next())
      builder->Add(iter->key(), iter->value());
  }
  TF_RETURN_IF_ERROR(builder->Finish());
  TF_RETURN_IF_ERROR(env->RenameFile(metadata_tmp_path, MetaFilename(prefix)));
  return metadata_file->Close();
}

// Rewrites one metadata entry while preserving the data file and other entries.
template <typename Rewrite>
absl::Status RewriteEntry(const std::string& prefix, const std::string& key,
                          const Rewrite& rewrite) {
  Env* env = Env::Default();
  const std::string metadata_tmp_path = Prefix("rewrite_tmp_path");
  std::unique_ptr<WritableFile> metadata_file;
  TF_RETURN_IF_ERROR(env->NewWritableFile(metadata_tmp_path, &metadata_file));
  std::unique_ptr<table::TableBuilder> builder;
  {
    const std::string filename = MetaFilename(prefix);
    uint64_t file_size;
    TF_RETURN_IF_ERROR(env->GetFileSize(filename, &file_size));
    std::unique_ptr<RandomAccessFile> file;
    TF_RETURN_IF_ERROR(env->NewRandomAccessFile(filename, &file));

    table::Table* table = nullptr;
    TF_RETURN_IF_ERROR(
        table::Table::Open(table::Options(), file.get(), file_size, &table));
    std::unique_ptr<table::Table> table_deleter(table);
    std::unique_ptr<table::Iterator> iter(table->NewIterator());

    builder = std::make_unique<table::TableBuilder>(table::Options(),
                                                    metadata_file.get());
    for (iter->SeekToFirst(); iter->Valid(); iter->Next()) {
      if (iter->key() == key) {
        BundleEntryProto entry;
        CHECK(entry.ParseFromArray(iter->value().data(), iter->value().size()));
        rewrite(&entry);
        builder->Add(iter->key(), entry.SerializeAsString());
      } else {
        builder->Add(iter->key(), iter->value());
      }
    }
  }
  TF_RETURN_IF_ERROR(builder->Finish());
  builder.reset();
  TF_RETURN_IF_ERROR(metadata_file->Close());
  return env->RenameFile(metadata_tmp_path, MetaFilename(prefix));
}

absl::Status RewriteEntryShape(const std::string& prefix,
                               const std::string& key,
                               const TensorShape& new_shape) {
  return RewriteEntry(prefix, key, [&new_shape](BundleEntryProto* entry) {
    new_shape.AsProto(entry->mutable_shape());
  });
}

template <typename T>
void TestBasic() {
  {
    BundleWriter writer(Env::Default(), Prefix("foo"));
    TF_EXPECT_OK(writer.Add("foo_003", Constant_2x3(T(3))));
    TF_EXPECT_OK(writer.Add("foo_000", Constant_2x3(T(0))));
    TF_EXPECT_OK(writer.Add("foo_002", Constant_2x3(T(2))));
    TF_EXPECT_OK(writer.Add("foo_001", Constant_2x3(T(1))));
    TF_ASSERT_OK(writer.Finish());
  }
  {
    BundleReader reader(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(reader.status());
    EXPECT_EQ(
        AllTensorKeys(&reader),
        std::vector<std::string>({"foo_000", "foo_001", "foo_002", "foo_003"}));
    Expect<T>(&reader, "foo_000", Constant_2x3(T(0)));
    Expect<T>(&reader, "foo_001", Constant_2x3(T(1)));
    Expect<T>(&reader, "foo_002", Constant_2x3(T(2)));
    Expect<T>(&reader, "foo_003", Constant_2x3(T(3)));
  }
  {
    BundleReader reader(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(reader.status());
    ExpectNext<T>(&reader, Constant_2x3(T(0)));
    ExpectNext<T>(&reader, Constant_2x3(T(1)));
    ExpectNext<T>(&reader, Constant_2x3(T(2)));
    ExpectNext<T>(&reader, Constant_2x3(T(3)));
    EXPECT_TRUE(reader.Valid());
    reader.Next();
    EXPECT_FALSE(reader.Valid());
  }
  {
    BundleWriter writer(Env::Default(), Prefix("bar"));
    TF_EXPECT_OK(writer.Add("bar_003", Constant_2x3(T(3))));
    TF_EXPECT_OK(writer.Add("bar_000", Constant_2x3(T(0))));
    TF_EXPECT_OK(writer.Add("bar_002", Constant_2x3(T(2))));
    TF_EXPECT_OK(writer.Add("bar_001", Constant_2x3(T(1))));
    TF_ASSERT_OK(writer.Finish());
  }
  {
    BundleReader reader(Env::Default(), Prefix("bar"));
    TF_ASSERT_OK(reader.status());
    EXPECT_EQ(
        AllTensorKeys(&reader),
        std::vector<std::string>({"bar_000", "bar_001", "bar_002", "bar_003"}));
    Expect<T>(&reader, "bar_003", Constant_2x3(T(3)));
    Expect<T>(&reader, "bar_002", Constant_2x3(T(2)));
    Expect<T>(&reader, "bar_001", Constant_2x3(T(1)));
    Expect<T>(&reader, "bar_000", Constant_2x3(T(0)));
  }
  {
    BundleReader reader(Env::Default(), Prefix("bar"));
    TF_ASSERT_OK(reader.status());
    ExpectNext<T>(&reader, Constant_2x3(T(0)));
    ExpectNext<T>(&reader, Constant_2x3(T(1)));
    ExpectNext<T>(&reader, Constant_2x3(T(2)));
    ExpectNext<T>(&reader, Constant_2x3(T(3)));
    EXPECT_TRUE(reader.Valid());
    reader.Next();
    EXPECT_FALSE(reader.Valid());
  }
  TF_ASSERT_OK(MergeBundles(Env::Default(), {Prefix("foo"), Prefix("bar")},
                            Prefix("merged")));
  {
    BundleReader reader(Env::Default(), Prefix("merged"));
    TF_ASSERT_OK(reader.status());
    EXPECT_EQ(
        AllTensorKeys(&reader),
        std::vector<std::string>({"bar_000", "bar_001", "bar_002", "bar_003",
                                  "foo_000", "foo_001", "foo_002", "foo_003"}));
    Expect<T>(&reader, "bar_000", Constant_2x3(T(0)));
    Expect<T>(&reader, "bar_001", Constant_2x3(T(1)));
    Expect<T>(&reader, "bar_002", Constant_2x3(T(2)));
    Expect<T>(&reader, "bar_003", Constant_2x3(T(3)));
    Expect<T>(&reader, "foo_000", Constant_2x3(T(0)));
    Expect<T>(&reader, "foo_001", Constant_2x3(T(1)));
    Expect<T>(&reader, "foo_002", Constant_2x3(T(2)));
    Expect<T>(&reader, "foo_003", Constant_2x3(T(3)));
  }
  {
    BundleReader reader(Env::Default(), Prefix("merged"));
    TF_ASSERT_OK(reader.status());
    ExpectNext<T>(&reader, Constant_2x3(T(0)));
    ExpectNext<T>(&reader, Constant_2x3(T(1)));
    ExpectNext<T>(&reader, Constant_2x3(T(2)));
    ExpectNext<T>(&reader, Constant_2x3(T(3)));
    ExpectNext<T>(&reader, Constant_2x3(T(0)));
    ExpectNext<T>(&reader, Constant_2x3(T(1)));
    ExpectNext<T>(&reader, Constant_2x3(T(2)));
    ExpectNext<T>(&reader, Constant_2x3(T(3)));
    EXPECT_TRUE(reader.Valid());
    reader.Next();
    EXPECT_FALSE(reader.Valid());
  }
}

// Type-specific subroutine of SwapBytes test below
template <typename T>
void TestByteSwap(const T* forward, const T* swapped, int array_len) {
  auto bytes_per_elem = sizeof(T);

  // Convert the entire array at once
  std::unique_ptr<T[]> forward_copy(new T[array_len]);
  std::memcpy(forward_copy.get(), forward, array_len * bytes_per_elem);
  TF_EXPECT_OK(ByteSwapArray(reinterpret_cast<char*>(forward_copy.get()),
                             bytes_per_elem, array_len));
  for (int i = 0; i < array_len; i++) {
    EXPECT_EQ(forward_copy.get()[i], swapped[i]);
  }

  // Then the array wrapped in a tensor
  auto shape = TensorShape({array_len});
  auto dtype = DataTypeToEnum<T>::value;
  Tensor forward_tensor(dtype, shape);
  Tensor swapped_tensor(dtype, shape);
  std::memcpy(const_cast<char*>(forward_tensor.tensor_data().data()), forward,
              array_len * bytes_per_elem);
  std::memcpy(const_cast<char*>(swapped_tensor.tensor_data().data()), swapped,
              array_len * bytes_per_elem);
  TF_EXPECT_OK(ByteSwapTensor(&forward_tensor));
  test::ExpectTensorEqual<T>(forward_tensor, swapped_tensor);
}

// Unit test of the byte-swapping operations that TensorBundle uses.
TEST(TensorBundleTest, SwapBytes) {
  // A bug in the compiler on MacOS causes ByteSwap() and FlipEndiannessBit()
  // to be removed from the executable if they are only called from templated
  // functions. As a workaround, we make some dummy calls here.
  // TODO(frreiss): Remove this workaround when the compiler bug is fixed.
  ByteSwap(Constant_2x3<int>(42));
  EXPECT_NE(absl::OkStatus(), FlipEndiannessBit(Prefix("not_a_valid_prefix")));

  // Test patterns, manually swapped so that we aren't relying on the
  // correctness of our own byte-swapping macros when testing those macros.
  // At least one of the entries in each list has the sign bit set when
  // interpreted as a signed int.
  const int arr_len_16 = 4;
  const uint16_t forward_16[] = {0x1de5, 0xd017, 0xf1ea, 0xc0a1};
  const uint16_t swapped_16[] = {0xe51d, 0x17d0, 0xeaf1, 0xa1c0};
  const int arr_len_32 = 2;
  const uint32_t forward_32[] = {0x0ddba115, 0xf01dab1e};
  const uint32_t swapped_32[] = {0x15a1db0d, 0x1eab1df0};
  const int arr_len_64 = 2;
  const uint64_t forward_64[] = {0xf005ba11caba1000, 0x5ca1ab1ecab005e5};
  const uint64_t swapped_64[] = {0x0010baca11ba05f0, 0xe505b0ca1eaba15c};

  // 16-bit types
  TestByteSwap(forward_16, swapped_16, arr_len_16);
  TestByteSwap(reinterpret_cast<const int16_t*>(forward_16),
               reinterpret_cast<const int16_t*>(swapped_16), arr_len_16);
  TestByteSwap(reinterpret_cast<const bfloat16*>(forward_16),
               reinterpret_cast<const bfloat16*>(swapped_16), arr_len_16);

  // 32-bit types
  TestByteSwap(forward_32, swapped_32, arr_len_32);
  TestByteSwap(reinterpret_cast<const int32_t*>(forward_32),
               reinterpret_cast<const int32_t*>(swapped_32), arr_len_32);
  TestByteSwap(reinterpret_cast<const float*>(forward_32),
               reinterpret_cast<const float*>(swapped_32), arr_len_32);

  // 64-bit types
  // Cast to uint64*/int64* to make DataTypeToEnum<T> happy
  TestByteSwap(reinterpret_cast<const uint64_t*>(forward_64),
               reinterpret_cast<const uint64_t*>(swapped_64), arr_len_64);
  TestByteSwap(reinterpret_cast<const int64_t*>(forward_64),
               reinterpret_cast<const int64_t*>(swapped_64), arr_len_64);
  TestByteSwap(reinterpret_cast<const double*>(forward_64),
               reinterpret_cast<const double*>(swapped_64), arr_len_64);

  // Complex types.
  // Logic for complex number handling is only in ByteSwapTensor, so don't test
  // ByteSwapArray
  const float* forward_float = reinterpret_cast<const float*>(forward_32);
  const float* swapped_float = reinterpret_cast<const float*>(swapped_32);
  const double* forward_double = reinterpret_cast<const double*>(forward_64);
  const double* swapped_double = reinterpret_cast<const double*>(swapped_64);
  Tensor forward_complex64 = Constant_2x3<complex64>(
      std::complex<float>(forward_float[0], forward_float[1]));
  Tensor swapped_complex64 = Constant_2x3<complex64>(
      std::complex<float>(swapped_float[0], swapped_float[1]));
  Tensor forward_complex128 = Constant_2x3<complex128>(
      std::complex<double>(forward_double[0], forward_double[1]));
  Tensor swapped_complex128 = Constant_2x3<complex128>(
      std::complex<double>(swapped_double[0], swapped_double[1]));

  TF_EXPECT_OK(ByteSwapTensor(&forward_complex64));
  test::ExpectTensorEqual<complex64>(forward_complex64, swapped_complex64);

  TF_EXPECT_OK(ByteSwapTensor(&forward_complex128));
  test::ExpectTensorEqual<complex128>(forward_complex128, swapped_complex128);
}

// ByteSwapTensorProto reaches ByteSwapBuffer with num_of_elem == -1, so the
// element count is derived from the byte size. For complex dtypes that count
// already covers both components, so it must not be doubled again or the swap
// runs past the end of the tensor_content buffer.
TEST(TensorBundleTest, ByteSwapTensorProtoComplex) {
  Tensor forward_complex64 =
      Constant_2x3<complex64>(std::complex<float>(1.5f, -2.5f));
  Tensor forward_complex128 =
      Constant_2x3<complex128>(std::complex<double>(3.5, -4.5));

  for (const Tensor* forward : {&forward_complex64, &forward_complex128}) {
    TensorProto proto;
    forward->AsProtoTensorContent(&proto);
    const size_t content_size = proto.tensor_content().size();

    // Swapping twice must restore the original bytes without overrunning the
    // content buffer (an out-of-bounds write is caught here under ASAN).
    TF_EXPECT_OK(ByteSwapTensorProto(&proto));
    EXPECT_EQ(proto.tensor_content().size(), content_size);
    TF_EXPECT_OK(ByteSwapTensorProto(&proto));
    EXPECT_EQ(proto.tensor_content().size(), content_size);

    Tensor roundtrip(forward->dtype());
    ASSERT_TRUE(roundtrip.FromProto(proto));
    if (forward->dtype() == DT_COMPLEX64) {
      test::ExpectTensorEqual<complex64>(roundtrip, *forward);
    } else {
      test::ExpectTensorEqual<complex128>(roundtrip, *forward);
    }
  }
}

// Basic test of alternate-endianness support. Generates a bundle in
// the opposite of the current system's endianness and attempts to
// read the bundle back in. Does not exercise sharding or access to
// nonaligned tensors. Does cover the major access types exercised
// in TestBasic.
template <typename T>
void TestEndianness() {
  {
    // Write out a TensorBundle in the opposite of this host's endianness.
    BundleWriter writer(Env::Default(), Prefix("foo"));
    TF_EXPECT_OK(writer.Add("foo_003", ByteSwap(Constant_2x3<T>(T(3)))));
    TF_EXPECT_OK(writer.Add("foo_000", ByteSwap(Constant_2x3<T>(T(0)))));
    TF_EXPECT_OK(writer.Add("foo_002", ByteSwap(Constant_2x3<T>(T(2)))));
    TF_EXPECT_OK(writer.Add("foo_001", ByteSwap(Constant_2x3<T>(T(1)))));
    TF_ASSERT_OK(writer.Finish());
    TF_ASSERT_OK(FlipEndiannessBit(Prefix("foo")));
  }
  {
    BundleReader reader(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(reader.status());
    EXPECT_EQ(
        AllTensorKeys(&reader),
        std::vector<std::string>({"foo_000", "foo_001", "foo_002", "foo_003"}));
    Expect<T>(&reader, "foo_000", Constant_2x3<T>(T(0)));
    Expect<T>(&reader, "foo_001", Constant_2x3<T>(T(1)));
    Expect<T>(&reader, "foo_002", Constant_2x3<T>(T(2)));
    Expect<T>(&reader, "foo_003", Constant_2x3<T>(T(3)));
  }
  {
    BundleReader reader(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(reader.status());
    ExpectNext<T>(&reader, Constant_2x3<T>(T(0)));
    ExpectNext<T>(&reader, Constant_2x3<T>(T(1)));
    ExpectNext<T>(&reader, Constant_2x3<T>(T(2)));
    ExpectNext<T>(&reader, Constant_2x3<T>(T(3)));
    EXPECT_TRUE(reader.Valid());
    reader.Next();
    EXPECT_FALSE(reader.Valid());
  }
  {
    BundleWriter writer(Env::Default(), Prefix("bar"));
    TF_EXPECT_OK(writer.Add("bar_003", ByteSwap(Constant_2x3<T>(T(3)))));
    TF_EXPECT_OK(writer.Add("bar_000", ByteSwap(Constant_2x3<T>(T(0)))));
    TF_EXPECT_OK(writer.Add("bar_002", ByteSwap(Constant_2x3<T>(T(2)))));
    TF_EXPECT_OK(writer.Add("bar_001", ByteSwap(Constant_2x3<T>(T(1)))));
    TF_ASSERT_OK(writer.Finish());
    TF_ASSERT_OK(FlipEndiannessBit(Prefix("bar")));
  }
  {
    BundleReader reader(Env::Default(), Prefix("bar"));
    TF_ASSERT_OK(reader.status());
    EXPECT_EQ(
        AllTensorKeys(&reader),
        std::vector<std::string>({"bar_000", "bar_001", "bar_002", "bar_003"}));
    Expect<T>(&reader, "bar_003", Constant_2x3<T>(T(3)));
    Expect<T>(&reader, "bar_002", Constant_2x3<T>(T(2)));
    Expect<T>(&reader, "bar_001", Constant_2x3<T>(T(1)));
    Expect<T>(&reader, "bar_000", Constant_2x3<T>(T(0)));
  }
  {
    BundleReader reader(Env::Default(), Prefix("bar"));
    TF_ASSERT_OK(reader.status());
    ExpectNext<T>(&reader, Constant_2x3<T>(T(0)));
    ExpectNext<T>(&reader, Constant_2x3<T>(T(1)));
    ExpectNext<T>(&reader, Constant_2x3<T>(T(2)));
    ExpectNext<T>(&reader, Constant_2x3<T>(T(3)));
    EXPECT_TRUE(reader.Valid());
    reader.Next();
    EXPECT_FALSE(reader.Valid());
  }
  TF_ASSERT_OK(MergeBundles(Env::Default(), {Prefix("foo"), Prefix("bar")},
                            Prefix("merged")));
  {
    BundleReader reader(Env::Default(), Prefix("merged"));
    TF_ASSERT_OK(reader.status());
    EXPECT_EQ(
        AllTensorKeys(&reader),
        std::vector<std::string>({"bar_000", "bar_001", "bar_002", "bar_003",
                                  "foo_000", "foo_001", "foo_002", "foo_003"}));
    Expect<T>(&reader, "bar_000", Constant_2x3<T>(T(0)));
    Expect<T>(&reader, "bar_001", Constant_2x3<T>(T(1)));
    Expect<T>(&reader, "bar_002", Constant_2x3<T>(T(2)));
    Expect<T>(&reader, "bar_003", Constant_2x3<T>(T(3)));
    Expect<T>(&reader, "foo_000", Constant_2x3<T>(T(0)));
    Expect<T>(&reader, "foo_001", Constant_2x3<T>(T(1)));
    Expect<T>(&reader, "foo_002", Constant_2x3<T>(T(2)));
    Expect<T>(&reader, "foo_003", Constant_2x3<T>(T(3)));
  }
  {
    BundleReader reader(Env::Default(), Prefix("merged"));
    TF_ASSERT_OK(reader.status());
    ExpectNext<T>(&reader, Constant_2x3<T>(T(0)));
    ExpectNext<T>(&reader, Constant_2x3<T>(T(1)));
    ExpectNext<T>(&reader, Constant_2x3<T>(T(2)));
    ExpectNext<T>(&reader, Constant_2x3<T>(T(3)));
    ExpectNext<T>(&reader, Constant_2x3<T>(T(0)));
    ExpectNext<T>(&reader, Constant_2x3<T>(T(1)));
    ExpectNext<T>(&reader, Constant_2x3<T>(T(2)));
    ExpectNext<T>(&reader, Constant_2x3<T>(T(3)));
    EXPECT_TRUE(reader.Valid());
    reader.Next();
    EXPECT_FALSE(reader.Valid());
  }
}

template <typename T>
void TestNonStandardShapes() {
  {
    BundleWriter writer(Env::Default(), Prefix("nonstandard"));
    TF_EXPECT_OK(writer.Add("scalar", Constant(T(0), TensorShape())));
    TF_EXPECT_OK(
        writer.Add("non_standard0", Constant(T(0), TensorShape({0, 1618}))));
    TF_EXPECT_OK(
        writer.Add("non_standard1", Constant(T(0), TensorShape({16, 0, 18}))));
    TF_ASSERT_OK(writer.Finish());
  }
  {
    BundleReader reader(Env::Default(), Prefix("nonstandard"));
    TF_ASSERT_OK(reader.status());
    Expect<T>(&reader, "scalar", Constant(T(0), TensorShape()));
    Expect<T>(&reader, "non_standard0", Constant(T(0), TensorShape({0, 1618})));
    Expect<T>(&reader, "non_standard1",
              Constant(T(0), TensorShape({16, 0, 18})));
  }
}

// Writes a bundle to disk with a bad "version"; checks for "expected_error".
void VersionTest(const VersionDef& version, absl::string_view expected_error) {
  const std::string path = Prefix("version_test");
  {
    // Prepare an empty bundle with the given version information.
    BundleHeaderProto header;
    *header.mutable_version() = version;

    // Write the metadata file to disk.
    std::unique_ptr<WritableFile> file;
    TF_ASSERT_OK(Env::Default()->NewWritableFile(MetaFilename(path), &file));
    table::TableBuilder builder(table::Options(), file.get());
    builder.Add(kHeaderEntryKey, header.SerializeAsString());
    TF_ASSERT_OK(builder.Finish());
  }
  // Read it back in and verify that we get the expected error.
  BundleReader reader(Env::Default(), path);
  EXPECT_TRUE(absl::IsInvalidArgument(reader.status()));
  EXPECT_TRUE(absl::StartsWith(reader.status().message(), expected_error));
}

}  // namespace

TEST(TensorBundleTest, Basic) {
  TestBasic<float>();
  TestBasic<double>();
  TestBasic<int32_t>();
  TestBasic<uint8_t>();
  TestBasic<int16_t>();
  TestBasic<int8_t>();
  TestBasic<complex64>();
  TestBasic<complex128>();
  TestBasic<int64_t>();
  TestBasic<bool>();
  TestBasic<qint32>();
  TestBasic<quint8>();
  TestBasic<qint8>();
  TestBasic<bfloat16>();
}

TEST(TensorBundleTest, Endianness) {
  TestEndianness<float>();
  TestEndianness<double>();
  TestEndianness<int32_t>();
  TestEndianness<uint8_t>();
  TestEndianness<int16_t>();
  TestEndianness<int8_t>();
  TestEndianness<complex64>();
  TestEndianness<complex128>();
  TestEndianness<int64_t>();
  TestEndianness<bool>();
  TestEndianness<qint32>();
  TestEndianness<quint8>();
  TestEndianness<qint8>();
  TestEndianness<bfloat16>();
}

TEST(TensorBundleTest, PartitionedVariables) {
  const TensorShape kFullShape({5, 10});
  // Adds two slices.
  // First slice: column 0, all zeros.
  // Second slice: column 1 to rest, all ones.
  TensorSlice slice1 = TensorSlice::ParseOrDie("-:0,1");
  TensorSlice slice2 = TensorSlice::ParseOrDie("-:1,9");
  {
    BundleWriter writer(Env::Default(), Prefix("foo"));

    TF_ASSERT_OK(writer.AddSlice("foo", kFullShape, slice1,
                                 Constant<float>(0., TensorShape({5, 1}))));
    TF_ASSERT_OK(writer.AddSlice("foo", kFullShape, slice2,
                                 Constant<float>(1., TensorShape({5, 9}))));
    TF_ASSERT_OK(writer.Finish());
  }
  // Reads in full.
  {
    BundleReader reader(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(reader.status());

    Tensor expected_val(DT_FLOAT, kFullShape);
    test::FillFn<float>(&expected_val, [](int offset) -> float {
      if (offset % 10 == 0) {
        return 0;  // First column zeros.
      }
      return 1;  // Other columns ones.
    });

    Tensor val(DT_FLOAT, kFullShape);
    TF_ASSERT_OK(reader.Lookup("foo", &val));
    test::ExpectTensorEqual<float>(val, expected_val);
  }
  // Reads all slices.
  {
    BundleReader reader(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(reader.status());

    std::vector<TensorSlice> slices;
    TF_ASSERT_OK(reader.LookupTensorSlices("foo", &slices));

    EXPECT_EQ(2, slices.size());
    EXPECT_EQ(slice1.DebugString(), slices[0].DebugString());
    EXPECT_EQ(slice2.DebugString(), slices[1].DebugString());
  }
  // Reads a slice consisting of first two columns, "cutting" both slices.
  {
    BundleReader reader(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(reader.status());

    // First two columns, "cutting" both slices.
    const TensorSlice distinct_slice = TensorSlice::ParseOrDie("-:0,2");
    Tensor expected_val(DT_FLOAT, TensorShape({5, 2}));
    test::FillFn<float>(&expected_val, [](int offset) -> float {
      if (offset % 2 == 0) {
        return 0;  // First column zeros.
      }
      return 1;  // Other columns ones.
    });

    Tensor val(DT_FLOAT, TensorShape({5, 2}));
    TF_ASSERT_OK(reader.LookupSlice("foo", distinct_slice, &val));
    test::ExpectTensorEqual<float>(val, expected_val);
  }
  // Reads a slice consisting of columns 2-4, "cutting" the second slice only.
  {
    BundleReader reader(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(reader.status());

    const TensorSlice distinct_slice = TensorSlice::ParseOrDie("-:2,2");
    Tensor val(DT_FLOAT, TensorShape({5, 2}));
    TF_ASSERT_OK(reader.LookupSlice("foo", distinct_slice, &val));
    test::ExpectTensorEqual<float>(val,
                                   Constant<float>(1., TensorShape({5, 2})));
  }
}

namespace {

// Writes "full" as slices of at most "rows_per_slice" rows, spread round-robin
// over "num_shards" bundles that are then merged into "prefix", like a
// checkpoint saved with a max shard size.
void WriteRowSlices(const std::string& prefix, const std::string& key,
                    const Tensor& full, int64_t rows_per_slice,
                    int num_shards) {
  std::vector<tstring> shard_prefixes;
  std::vector<std::unique_ptr<BundleWriter>> writers;
  for (int i = 0; i < num_shards; ++i) {
    shard_prefixes.push_back(absl::StrCat(prefix, "_shard", i));
    writers.push_back(
        std::make_unique<BundleWriter>(Env::Default(), shard_prefixes.back()));
  }
  const int64_t rows = full.dim_size(0);
  int shard = 0;
  for (int64_t start = 0; start < rows; start += rows_per_slice) {
    const int64_t length = std::min(rows_per_slice, rows - start);
    TensorSlice slice(full.dims());
    slice.set_start(0, start);
    slice.set_length(0, length);
    TF_ASSERT_OK(writers[shard]->AddSlice(key, full.shape(), slice,
                                          full.Slice(start, start + length)));
    shard = (shard + 1) % num_shards;
  }
  for (auto& writer : writers) TF_ASSERT_OK(writer->Finish());
  TF_ASSERT_OK(MergeBundles(Env::Default(), shard_prefixes, prefix));
}

}  // namespace

// Restores a tensor stored as many row slices in several data files.
TEST(TensorBundleTest, ManyRowSlicesInSeveralShards) {
  const TensorShape full_shape({37, 3, 5});
  Tensor full(DT_FLOAT, full_shape);
  test::FillIota<float>(&full, 0.0f);
  WriteRowSlices(Prefix("row_slices"), "t", full, /*rows_per_slice=*/4,
                 /*num_shards=*/3);

  const TensorShape bf16_shape({101, 7});
  Tensor bf16(DT_BFLOAT16, bf16_shape);
  test::FillFn<bfloat16>(&bf16,
                         [](int i) { return static_cast<bfloat16>(i % 251); });
  WriteRowSlices(Prefix("bf16_row_slices"), "b", bf16, /*rows_per_slice=*/9,
                 /*num_shards=*/4);

  {
    BundleReader reader(Env::Default(), Prefix("row_slices"));
    TF_ASSERT_OK(reader.status());
    // The whole tensor: every stored slice is a block of whole rows of it.
    Tensor val(DT_FLOAT, full_shape);
    TF_ASSERT_OK(reader.Lookup("t", &val));
    test::ExpectTensorEqual<float>(val, full);

    // Rows 5 to 22: the first and last stored slices are cut.
    Tensor rows(DT_FLOAT, TensorShape({18, 3, 5}));
    TF_ASSERT_OK(
        reader.LookupSlice("t", TensorSlice::ParseOrDie("5,18:-:-"), &rows));
    test::ExpectTensorEqual<float>(rows, full.Slice(5, 23));

    // Columns 1 and 2 of every row: no stored slice is contiguous in it.
    Tensor cols(DT_FLOAT, TensorShape({37, 2, 5}));
    TF_ASSERT_OK(
        reader.LookupSlice("t", TensorSlice::ParseOrDie("-:1,2:-"), &cols));
    Tensor expected_cols(DT_FLOAT, TensorShape({37, 2, 5}));
    test::FillFn<float>(&expected_cols, [](int i) -> float {
      // Element i is at [i / 10, 1 + (i % 10) / 5, i % 5] in "full".
      return (i / 10) * 15 + 5 + i % 10;
    });
    test::ExpectTensorEqual<float>(cols, expected_cols);
  }
  {
    BundleReader reader(Env::Default(), Prefix("bf16_row_slices"));
    TF_ASSERT_OK(reader.status());
    Tensor val(DT_BFLOAT16, bf16_shape);
    TF_ASSERT_OK(reader.Lookup("b", &val));
    test::ExpectTensorEqual<bfloat16>(val, bf16);
  }
}

// Restores a tensor whose stored slices hold no bytes.
TEST(TensorBundleTest, ManyEmptyRowSlices) {
  const TensorShape full_shape({6, 0});
  Tensor full(DT_FLOAT, full_shape);
  WriteRowSlices(Prefix("empty_row_slices"), "t", full, /*rows_per_slice=*/2,
                 /*num_shards=*/2);

  BundleReader reader(Env::Default(), Prefix("empty_row_slices"));
  TF_ASSERT_OK(reader.status());
  Tensor val(DT_FLOAT, full_shape);
  TF_ASSERT_OK(reader.Lookup("t", &val));
  test::ExpectTensorEqual<float>(val, full);
}

// A zero-byte slice still has its checksum checked and its shard opened.
TEST(TensorBundleTest, EmptyRowSlicesChecksumAndMissingShard) {
  const TensorShape full_shape({6, 0});
  Tensor full(DT_FLOAT, full_shape);
  {
    const std::string prefix = Prefix("empty_row_slices_checksum");
    WriteRowSlices(prefix, "t", full, /*rows_per_slice=*/2, /*num_shards=*/2);
    TF_ASSERT_OK(RewriteEntry(prefix,
                              checkpoint::EncodeTensorNameSlice(
                                  "t", TensorSlice::ParseOrDie("2,2:-")),
                              [](BundleEntryProto* entry) {
                                entry->set_crc32c(entry->crc32c() ^ 1);
                              }));
    BundleReader reader(Env::Default(), prefix);
    TF_ASSERT_OK(reader.status());
    Tensor val(DT_FLOAT, full_shape);
    const absl::Status status = reader.Lookup("t", &val);
    EXPECT_TRUE(absl::IsDataLoss(status)) << status;
  }
  {
    const std::string prefix = Prefix("empty_row_slices_missing_shard");
    WriteRowSlices(prefix, "t", full, /*rows_per_slice=*/2, /*num_shards=*/2);
    TF_ASSERT_OK(Env::Default()->DeleteFile(DataFilename(prefix, 1, 2)));
    BundleReader reader(Env::Default(), prefix);
    TF_ASSERT_OK(reader.status());
    Tensor val(DT_FLOAT, full_shape);
    const absl::Status status = reader.Lookup("t", &val);
    EXPECT_TRUE(absl::IsNotFound(status)) << status;
  }
}

// Rejects stored slices whose sizes fit in int64_t one by one but whose
// restored tensor doesn't, before allocating it.
TEST(TensorBundleTest, RowSlicesTooLargeToRestore) {
  const std::string prefix = Prefix("row_slices_too_large");
  Tensor small(DT_DOUBLE, TensorShape({4, 1}));
  test::FillIota<double>(&small, 0.0);
  WriteRowSlices(prefix, "t", small, /*rows_per_slice=*/1, /*num_shards=*/1);
  const int64_t kColumns = int64_t{1} << 59;  // 2^62 bytes per row.
  TF_ASSERT_OK(RewriteEntryShape(prefix, "t", TensorShape({4, kColumns})));
  for (int row = 0; row < 4; ++row) {
    TensorSlice slice(2);
    slice.set_start(0, row);
    slice.set_length(0, 1);
    TF_ASSERT_OK(RewriteEntry(
        prefix, checkpoint::EncodeTensorNameSlice("t", slice),
        [kColumns](BundleEntryProto* entry) {
          TensorShape({1, kColumns}).AsProto(entry->mutable_shape());
          entry->set_size(kColumns * sizeof(double));
        }));
  }

  BundleReader reader(Env::Default(), prefix);
  TF_ASSERT_OK(reader.status());
  Tensor val;
  const absl::Status status = reader.Lookup("t", &val);
  EXPECT_TRUE(absl::IsDataLoss(status)) << status;
  EXPECT_TRUE(absl::StrContains(status.message(), "too large to restore"))
      << status;
}

namespace {

// Writes "full" as row slices in several shards, then restores it whole and
// as cut rows.
template <typename T>
void TestRowSlicesOfType(const std::string& name) {
  SCOPED_TRACE(name);
  const TensorShape full_shape({23, 3});
  Tensor full(DataTypeToEnum<T>::value, full_shape);
  test::FillFn<T>(&full, [](int i) { return T(i % 100); });
  const std::string prefix = Prefix(name);
  WriteRowSlices(prefix, "t", full, /*rows_per_slice=*/4, /*num_shards=*/3);

  BundleReader reader(Env::Default(), prefix);
  TF_ASSERT_OK(reader.status());
  Tensor val(DataTypeToEnum<T>::value, full_shape);
  TF_ASSERT_OK(reader.Lookup("t", &val));
  test::ExpectTensorEqual<T>(val, full);

  // Rows 2 to 18: the first and last stored slices are cut.
  Tensor rows(DataTypeToEnum<T>::value, TensorShape({17, 3}));
  TF_ASSERT_OK(
      reader.LookupSlice("t", TensorSlice::ParseOrDie("2,17:-"), &rows));
  test::ExpectTensorEqual<T>(rows, full.Slice(2, 19));
}

}  // namespace

// Restores row slices of every type that parallel slice reads support.
TEST(TensorBundleTest, ManyRowSlicesAllTypes) {
  TestRowSlicesOfType<float>("row_slices_float");
  TestRowSlicesOfType<double>("row_slices_double");
  TestRowSlicesOfType<int32_t>("row_slices_int32");
  TestRowSlicesOfType<uint8_t>("row_slices_uint8");
  TestRowSlicesOfType<int16_t>("row_slices_int16");
  TestRowSlicesOfType<int8_t>("row_slices_int8");
  TestRowSlicesOfType<complex64>("row_slices_complex64");
  TestRowSlicesOfType<complex128>("row_slices_complex128");
  TestRowSlicesOfType<int64_t>("row_slices_int64");
  TestRowSlicesOfType<bool>("row_slices_bool");
  TestRowSlicesOfType<qint32>("row_slices_qint32");
  TestRowSlicesOfType<quint8>("row_slices_quint8");
  TestRowSlicesOfType<qint8>("row_slices_qint8");
  TestRowSlicesOfType<bfloat16>("row_slices_bfloat16");
}

// A corrupted stored slice fails the restore with parallel slice reads too.
TEST(TensorBundleTest, ManyRowSlicesChecksum) {
  const TensorShape full_shape({20, 4});
  Tensor full(DT_FLOAT, full_shape);
  test::FillIota<float>(&full, 0.0f);
  const std::string prefix = Prefix("row_slices_checksum");
  WriteRowSlices(prefix, "t", full, /*rows_per_slice=*/3, /*num_shards=*/2);

  // Flips one byte in the middle of the first data file.
  const std::string data_file = DataFilename(prefix, 0, 2);
  std::string contents;
  TF_ASSERT_OK(ReadFileToString(Env::Default(), data_file, &contents));
  ASSERT_FALSE(contents.empty());
  contents[contents.size() / 2] ^= 0x7f;
  TF_ASSERT_OK(WriteStringToFile(Env::Default(), data_file, contents));

  {
    // Every stored slice is read straight into the destination.
    BundleReader reader(Env::Default(), prefix);
    TF_ASSERT_OK(reader.status());
    Tensor val(DT_FLOAT, full_shape);
    const absl::Status status = reader.Lookup("t", &val);
    EXPECT_TRUE(absl::IsDataLoss(status)) << status;
  }
  {
    // Every stored slice is read into a scratch tensor and copied.
    BundleReader reader(Env::Default(), prefix);
    TF_ASSERT_OK(reader.status());
    Tensor cols(DT_FLOAT, TensorShape({20, 2}));
    const absl::Status status =
        reader.LookupSlice("t", TensorSlice::ParseOrDie("-:1,2"), &cols);
    EXPECT_TRUE(absl::IsDataLoss(status)) << status;
  }
}

// A truncated or missing data file fails the restore of a sliced tensor.
TEST(TensorBundleTest, ManyRowSlicesTruncatedOrMissingShard) {
  const TensorShape full_shape({20, 4});
  Tensor full(DT_FLOAT, full_shape);
  test::FillIota<float>(&full, 0.0f);
  {
    const std::string prefix = Prefix("row_slices_truncated");
    WriteRowSlices(prefix, "t", full, /*rows_per_slice=*/3, /*num_shards=*/2);
    const std::string data_file = DataFilename(prefix, 0, 2);
    std::string contents;
    TF_ASSERT_OK(ReadFileToString(Env::Default(), data_file, &contents));
    contents.resize(contents.size() / 2);
    TF_ASSERT_OK(WriteStringToFile(Env::Default(), data_file, contents));

    BundleReader reader(Env::Default(), prefix);
    TF_ASSERT_OK(reader.status());
    Tensor val(DT_FLOAT, full_shape);
    EXPECT_FALSE(reader.Lookup("t", &val).ok());
  }
  {
    const std::string prefix = Prefix("row_slices_missing_shard");
    WriteRowSlices(prefix, "t", full, /*rows_per_slice=*/3, /*num_shards=*/2);
    TF_ASSERT_OK(Env::Default()->DeleteFile(DataFilename(prefix, 1, 2)));

    BundleReader reader(Env::Default(), prefix);
    TF_ASSERT_OK(reader.status());
    Tensor val(DT_FLOAT, full_shape);
    const absl::Status status = reader.Lookup("t", &val);
    EXPECT_TRUE(absl::IsNotFound(status)) << status;
  }
}

// Invalid metadata of one stored slice fails the restore before the
// destination is allocated.
TEST(TensorBundleTest, ManyRowSlicesInvalidSliceMetadata) {
  const TensorShape full_shape({8, 2});
  Tensor full(DT_FLOAT, full_shape);
  test::FillIota<float>(&full, 0.0f);
  const std::string slice_key =
      checkpoint::EncodeTensorNameSlice("t", TensorSlice::ParseOrDie("2,2:-"));
  struct Case {
    const char* name;
    std::function<void(BundleEntryProto*)> rewrite;
    const char* message;
  };
  const Case cases[] = {
      {"size", [](BundleEntryProto* entry) { entry->set_size(4); },
       "Invalid size in bundle entry"},
      {"shard", [](BundleEntryProto* entry) { entry->set_shard_id(2); },
       "Invalid location in bundle entry"},
      {"offset", [](BundleEntryProto* entry) { entry->set_offset(-1); },
       "Invalid location in bundle entry"},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    const std::string prefix = Prefix(absl::StrCat("row_slices_bad_", c.name));
    WriteRowSlices(prefix, "t", full, /*rows_per_slice=*/2, /*num_shards=*/2);
    TF_ASSERT_OK(RewriteEntry(prefix, slice_key, c.rewrite));

    BundleReader reader(Env::Default(), prefix);
    TF_ASSERT_OK(reader.status());
    Tensor val;
    const absl::Status status = reader.Lookup("t", &val);
    EXPECT_TRUE(absl::IsDataLoss(status)) << status;
    EXPECT_TRUE(absl::StrContains(status.message(), c.message)) << status;
    EXPECT_EQ(val.NumElements(), 0);
    // The error is about this tensor only, so the reader stays usable.
    TF_EXPECT_OK(reader.status());
    TensorShape shape;
    TF_EXPECT_OK(reader.LookupTensorShape("t", &shape));
    EXPECT_EQ(shape, full_shape);
  }
}

// Row slices of a bundle with the other byte order are restored one after
// another, and byte-swapped.
TEST(TensorBundleTest, ManyRowSlicesOtherEndianness) {
  const TensorShape full_shape({9, 3});
  Tensor full(DT_FLOAT, full_shape);
  test::FillIota<float>(&full, 0.0f);
  const std::string prefix = Prefix("row_slices_other_endianness");
  WriteRowSlices(prefix, "t", full, /*rows_per_slice=*/2, /*num_shards=*/2);
  TF_ASSERT_OK(FlipEndiannessBit(prefix));

  BundleReader reader(Env::Default(), prefix);
  TF_ASSERT_OK(reader.status());
  Tensor val(DT_FLOAT, full_shape);
  TF_ASSERT_OK(reader.Lookup("t", &val));
  Tensor expected = tensor::DeepCopy(full);
  TF_ASSERT_OK(ByteSwapTensor(&expected));
  test::ExpectTensorEqual<float>(val, expected);
}

// Row slices of a 4-bit type are restored one after another.
TEST(TensorBundleTest, ManyRowSlicesInt4) {
  const TensorShape full_shape({9, 4});
  Tensor full(DT_INT4, full_shape);
  auto flat = full.flat<int4>();
  for (int i = 0; i < flat.size(); ++i) flat(i) = int4(i % 8);
  const std::string prefix = Prefix("row_slices_int4");
  WriteRowSlices(prefix, "t", full, /*rows_per_slice=*/2, /*num_shards=*/2);

  BundleReader reader(Env::Default(), prefix);
  TF_ASSERT_OK(reader.status());
  Tensor val(DT_INT4, full_shape);
  TF_ASSERT_OK(reader.Lookup("t", &val));
  auto restored = val.flat<int4>();
  for (int i = 0; i < flat.size(); ++i) {
    EXPECT_EQ(static_cast<int>(restored(i)), static_cast<int>(flat(i))) << i;
  }
}

TEST(TensorBundleTest, ValidatedPartitionedTensorSlices) {
  const std::string prefix = Prefix("validated_slices");
  const TensorShape full_shape({4});
  const TensorSlice first = TensorSlice::ParseOrDie("0,2");
  const TensorSlice second = TensorSlice::ParseOrDie("2,2");
  {
    BundleWriter writer(Env::Default(), prefix);
    TF_ASSERT_OK(writer.AddSlice("tensor", full_shape, first,
                                 test::AsTensor<float>({1, 2})));
    TF_ASSERT_OK(writer.AddSlice("tensor", full_shape, second,
                                 test::AsTensor<float>({3, 4})));
    TF_ASSERT_OK(writer.Finish());
  }
  BundleReader reader(Env::Default(), prefix);
  TF_ASSERT_OK(reader.status());
  std::vector<TensorSlice> slices;
  TF_ASSERT_OK(reader.LookupTensorSlices("tensor", &slices));
  ASSERT_EQ(slices.size(), 2);
  EXPECT_EQ(slices[0].DebugString(), first.DebugString());
  EXPECT_EQ(slices[1].DebugString(), second.DebugString());
  Tensor full(DT_FLOAT, full_shape);
  TF_ASSERT_OK(reader.Lookup("tensor", &full));
  test::ExpectTensorEqual<float>(full, test::AsTensor<float>({1, 2, 3, 4}));
  Tensor part(DT_FLOAT, TensorShape({2}));
  TF_ASSERT_OK(
      reader.LookupSlice("tensor", TensorSlice::ParseOrDie("1,2"), &part));
  test::ExpectTensorEqual<float>(part, test::AsTensor<float>({2, 3}));
}

TEST(TensorBundleTest, ValidatedEmptyFullTensorSlice) {
  const std::string prefix = Prefix("validated_empty_full_slice");
  const TensorShape full_shape({0});
  const TensorSlice full_extent(1);
  {
    BundleWriter writer(Env::Default(), prefix);
    TF_ASSERT_OK(writer.AddSlice("tensor", full_shape, full_extent,
                                 Tensor(DT_FLOAT, full_shape)));
    TF_ASSERT_OK(writer.Finish());
  }
  // AddSlice() writes a full slice as a plain entry. Store the full extent in
  // the entry so that the first read parses and registers it as a slice.
  TF_ASSERT_OK(
      RewriteEntry(prefix, "tensor", [&full_extent](BundleEntryProto* entry) {
        full_extent.AsProto(entry->add_slices());
      }));
  BundleReader reader(Env::Default(), prefix);
  TF_ASSERT_OK(reader.status());
  Tensor full(DT_FLOAT, full_shape);
  TF_ASSERT_OK(reader.Lookup("tensor", &full));
  EXPECT_EQ(full.NumElements(), 0);
  Tensor sliced(DT_FLOAT, full_shape);
  TF_ASSERT_OK(reader.LookupSlice("tensor", full_extent, &sliced));
  EXPECT_EQ(sliced.NumElements(), 0);
}

TEST(TensorBundleTest, InvalidStoredSliceExtents) {
  const TensorShape full_shape({4});
  const TensorSlice first = TensorSlice::ParseOrDie("0,2");
  const TensorSlice second = TensorSlice::ParseOrDie("2,2");
  // The first three extents fail when the stored slice is built. The last two
  // build, but fail to register on the full shape: {2, 5} ends past the end
  // and {1, 2} overlaps the first slice.
  struct InvalidExtent {
    int64_t start;
    int64_t length;
    absl::StatusCode code;
  };
  for (const InvalidExtent& extent :
       std::vector<InvalidExtent>{{-1, 2, absl::StatusCode::kInvalidArgument},
                                  {2, 0, absl::StatusCode::kInvalidArgument},
                                  {2, -2, absl::StatusCode::kInvalidArgument},
                                  {2, 5, absl::StatusCode::kInternal},
                                  {1, 2, absl::StatusCode::kInternal}}) {
    const std::string prefix = Prefix(
        absl::StrCat("invalid_extent_", extent.start, "_", extent.length));
    {
      BundleWriter writer(Env::Default(), prefix);
      TF_ASSERT_OK(writer.AddSlice("tensor", full_shape, first,
                                   test::AsTensor<float>({1, 2})));
      TF_ASSERT_OK(writer.AddSlice("tensor", full_shape, second,
                                   test::AsTensor<float>({3, 4})));
      TF_ASSERT_OK(writer.Finish());
    }
    TF_ASSERT_OK(
        RewriteEntry(prefix, "tensor", [&extent](BundleEntryProto* entry) {
          auto* stored_extent = entry->mutable_slices(1)->mutable_extent(0);
          stored_extent->set_start(extent.start);
          stored_extent->set_length(extent.length);
        }));
    BundleReader reader(Env::Default(), prefix);
    TF_ASSERT_OK(reader.status());
    const bool fails_build = extent.code == absl::StatusCode::kInvalidArgument;
    if (fails_build) {
      std::vector<TensorSlice> slices;
      EXPECT_TRUE(absl::IsInvalidArgument(
          reader.LookupTensorSlices("tensor", &slices)));
      EXPECT_TRUE(slices.empty());
    }
    // Retrying must still validate the malformed second slice, even when the
    // requested data is entirely in the valid first slice.
    for (int attempt = 0; attempt < 2; ++attempt) {
      Tensor full(DT_FLOAT, full_shape);
      const absl::Status full_status = reader.Lookup("tensor", &full);
      EXPECT_EQ(full_status.code(), extent.code) << full_status;
      Tensor part(DT_FLOAT, TensorShape({2}));
      const absl::Status slice_status =
          reader.LookupSlice("tensor", first, &part);
      EXPECT_EQ(slice_status.code(), extent.code) << slice_status;
      if (fails_build) {
        EXPECT_TRUE(absl::StrContains(full_status.message(),
                                      "Expected non-negative start"))
            << full_status;
        EXPECT_TRUE(absl::StrContains(slice_status.message(),
                                      "Expected non-negative start"))
            << slice_status;
      }
    }
  }
}

TEST(TensorBundleTest, StoredSliceDtypeMismatch) {
  const std::string prefix = Prefix("slice_dtype_mismatch");
  const TensorShape full_shape({4});
  const TensorSlice first = TensorSlice::ParseOrDie("0,2");
  const TensorSlice second = TensorSlice::ParseOrDie("2,2");
  {
    BundleWriter writer(Env::Default(), prefix);
    TF_ASSERT_OK(writer.AddSlice("tensor", full_shape, first,
                                 test::AsTensor<float>({1, 2})));
    TF_ASSERT_OK(writer.AddSlice("tensor", full_shape, second,
                                 test::AsTensor<float>({3, 4})));
    TF_ASSERT_OK(writer.Finish());
  }
  TF_ASSERT_OK(RewriteEntry(
      prefix, checkpoint::EncodeTensorNameSlice("tensor", second),
      [](BundleEntryProto* entry) { entry->set_dtype(DT_INT32); }));
  {
    BundleReader reader(Env::Default(), prefix);
    TF_ASSERT_OK(reader.status());
    Tensor full(DT_FLOAT, full_shape);
    const absl::Status status = reader.Lookup("tensor", &full);
    EXPECT_TRUE(absl::IsDataLoss(status)) << status;
    EXPECT_TRUE(absl::StrContains(status.message(), "Stored slice dtype int32"))
        << status;
  }
  // Cover both the direct-copy path and a proper subset of the stored slice.
  for (const auto& spec : {"2,2", "2,1"}) {
    BundleReader reader(Env::Default(), prefix);
    TF_ASSERT_OK(reader.status());
    const TensorSlice slice = TensorSlice::ParseOrDie(spec);
    Tensor part(DT_FLOAT, TensorShape({slice.length(0)}));
    const absl::Status status = reader.LookupSlice("tensor", slice, &part);
    EXPECT_TRUE(absl::IsDataLoss(status)) << status;
    EXPECT_TRUE(absl::StrContains(status.message(), "Stored slice dtype int32"))
        << status;
  }
}

// A crafted checkpoint can record a full-tensor shape that is inconsistent with
// the shapes of the tensor's stored slices. Reading such a slice must not walk
// the stored-slice buffer using the (larger) geometry implied by the full
// shape, which would read out of bounds.
TEST(TensorBundleTest, SliceShapeMismatch) {
  const TensorShape kFullShape({5, 10});
  const TensorSlice slice1 = TensorSlice::ParseOrDie("-:0,1");
  const TensorSlice slice2 = TensorSlice::ParseOrDie("-:1,9");
  {
    BundleWriter writer(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(writer.AddSlice("foo", kFullShape, slice1,
                                 Constant<float>(0., TensorShape({5, 1}))));
    TF_ASSERT_OK(writer.AddSlice("foo", kFullShape, slice2,
                                 Constant<float>(1., TensorShape({5, 9}))));
    TF_ASSERT_OK(writer.Finish());
  }
  // Enlarge the recorded full shape. Applying either stored slice to it now
  // yields more rows than the stored slice buffers actually hold.
  const TensorShape kTamperedShape({50, 10});
  TF_ASSERT_OK(RewriteEntryShape(Prefix("foo"), "foo", kTamperedShape));
  {
    BundleReader reader(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(reader.status());
    Tensor val(DT_FLOAT, kTamperedShape);
    const absl::Status status = reader.Lookup("foo", &val);
    EXPECT_TRUE(absl::IsDataLoss(status)) << status;
    EXPECT_TRUE(absl::StrContains(status.ToString(), "Stored slice shape"))
        << status;
  }
}

TEST(TensorBundleTest, SliceDestinationValidation) {
  const std::string prefix = Prefix("slice_destination_validation");
  const TensorShape full_shape({4});
  const TensorSlice first = TensorSlice::ParseOrDie("0,2");
  const TensorSlice second = TensorSlice::ParseOrDie("2,2");
  {
    BundleWriter writer(Env::Default(), prefix);
    TF_ASSERT_OK(writer.AddSlice("tensor", full_shape, first,
                                 test::AsTensor<float>({1, 2})));
    TF_ASSERT_OK(writer.AddSlice("tensor", full_shape, second,
                                 test::AsTensor<float>({3, 4})));
    TF_ASSERT_OK(writer.Finish());
  }

  BundleReader reader(Env::Default(), prefix);
  TF_ASSERT_OK(reader.status());
  const TensorSlice middle = TensorSlice::ParseOrDie("1,2");

  Tensor empty;
  TF_ASSERT_OK(reader.LookupSlice("tensor", middle, &empty));
  test::ExpectTensorEqual<float>(empty, test::AsTensor<float>({2, 3}));

  Tensor undersized(DT_FLOAT, TensorShape({1}));
  const absl::Status undersized_status =
      reader.LookupSlice("tensor", middle, &undersized);
  EXPECT_EQ(undersized_status.code(), absl::StatusCode::kInvalidArgument)
      << undersized_status;

  Tensor wrong_dtype(DT_INT32, TensorShape({2}));
  const absl::Status wrong_dtype_status =
      reader.LookupSlice("tensor", middle, &wrong_dtype);
  EXPECT_EQ(wrong_dtype_status.code(), absl::StatusCode::kInvalidArgument)
      << wrong_dtype_status;

  Tensor wrong_shape(DT_FLOAT, TensorShape({1, 2}));
  const absl::Status wrong_shape_status =
      reader.LookupSlice("tensor", middle, &wrong_shape);
  EXPECT_EQ(wrong_shape_status.code(), absl::StatusCode::kInvalidArgument)
      << wrong_shape_status;

  Tensor oversized(DT_FLOAT, TensorShape({3}));
  const absl::Status oversized_status =
      reader.LookupSlice("tensor", middle, &oversized);
  EXPECT_EQ(oversized_status.code(), absl::StatusCode::kInvalidArgument)
      << oversized_status;

  TensorSliceProto negative_extent_proto;
  TensorSliceProto::Extent* negative_extent =
      negative_extent_proto.add_extent();
  negative_extent->set_start(-1);
  negative_extent->set_length(2);
  const TensorSlice negative_extent_slice(negative_extent_proto);
  Tensor negative_extent_destination(DT_FLOAT, TensorShape({2}));
  const absl::Status negative_extent_status = reader.LookupSlice(
      "tensor", negative_extent_slice, &negative_extent_destination);
  EXPECT_EQ(negative_extent_status.code(), absl::StatusCode::kInvalidArgument)
      << negative_extent_status;
  EXPECT_TRUE(absl::StrContains(
      negative_extent_status.message(),
      "Expected non-negative start and positive length but got start = -1, "
      "length = 2"))
      << negative_extent_status;

  const TensorSlice out_of_bounds_slice = TensorSlice::ParseOrDie("3,2");
  Tensor out_of_bounds_destination(DT_FLOAT, TensorShape({2}));
  const absl::Status out_of_bounds_status = reader.LookupSlice(
      "tensor", out_of_bounds_slice, &out_of_bounds_destination);
  EXPECT_EQ(out_of_bounds_status.code(), absl::StatusCode::kInvalidArgument)
      << out_of_bounds_status;
  EXPECT_TRUE(absl::StrContains(
      out_of_bounds_status.message(),
      "Extent in dimension 0 out of bounds: shape = [4], slice = 3,2"))
      << out_of_bounds_status;

  reader.Seek("tensor");
  ASSERT_TRUE(reader.Valid());
  Tensor wrong_full_shape(DT_FLOAT, TensorShape({2, 2}));
  const absl::Status read_current_status =
      reader.ReadCurrent(&wrong_full_shape);
  EXPECT_EQ(read_current_status.code(), absl::StatusCode::kInvalidArgument)
      << read_current_status;

  Tensor read_current_undersized(DT_FLOAT, TensorShape({2}));
  const absl::Status read_current_undersized_status =
      reader.ReadCurrent(&read_current_undersized);
  EXPECT_EQ(read_current_undersized_status.code(),
            absl::StatusCode::kInvalidArgument)
      << read_current_undersized_status;

  Tensor read_current_empty;
  TF_ASSERT_OK(reader.ReadCurrent(&read_current_empty));
  test::ExpectTensorEqual<float>(read_current_empty,
                                 test::AsTensor<float>({1, 2, 3, 4}));

  Tensor restored_slice(DT_FLOAT, TensorShape({2}));
  TF_ASSERT_OK(reader.LookupSlice("tensor", middle, &restored_slice));
  test::ExpectTensorEqual<float>(restored_slice, test::AsTensor<float>({2, 3}));

  reader.Seek("tensor");
  ASSERT_TRUE(reader.Valid());
  Tensor restored_full(DT_FLOAT, full_shape);
  TF_ASSERT_OK(reader.ReadCurrent(&restored_full));
  test::ExpectTensorEqual<float>(restored_full,
                                 test::AsTensor<float>({1, 2, 3, 4}));

  // An exact slice must also match the stored shape, not just its element
  // count.
  TF_ASSERT_OK(RewriteEntryShape(
      prefix, checkpoint::EncodeTensorNameSlice("tensor", first),
      TensorShape({1, 2})));
  BundleReader mismatched_reader(Env::Default(), prefix);
  TF_ASSERT_OK(mismatched_reader.status());
  Tensor exact_slice_destination(DT_FLOAT, TensorShape({2}));
  const absl::Status exact_slice_status =
      mismatched_reader.LookupSlice("tensor", first, &exact_slice_destination);
  EXPECT_EQ(exact_slice_status.code(), absl::StatusCode::kInvalidArgument)
      << exact_slice_status;

  mismatched_reader.Seek("tensor");
  ASSERT_TRUE(mismatched_reader.Valid());
  Tensor mismatched_full;
  const absl::Status mismatched_read_current_status =
      mismatched_reader.ReadCurrent(&mismatched_full);
  EXPECT_EQ(mismatched_read_current_status.code(), absl::StatusCode::kDataLoss)
      << mismatched_read_current_status;
  EXPECT_TRUE(absl::StrContains(mismatched_read_current_status.message(),
                                "for tensor tensor does not match"))
      << mismatched_read_current_status;
}

TEST(TensorBundleTest, SliceNonPositiveLengthRejected) {
  const std::string prefix = Prefix("slice_non_positive_length");
  const TensorShape full_shape({4});
  {
    BundleWriter writer(Env::Default(), prefix);
    TF_ASSERT_OK(writer.AddSlice("tensor", full_shape,
                                 TensorSlice::ParseOrDie("0,2"),
                                 test::AsTensor<float>({1, 2})));
    TF_ASSERT_OK(writer.AddSlice("tensor", full_shape,
                                 TensorSlice::ParseOrDie("2,2"),
                                 test::AsTensor<float>({3, 4})));
    TF_ASSERT_OK(writer.Finish());
  }

  BundleReader reader(Env::Default(), prefix);
  TF_ASSERT_OK(reader.status());

  TensorSlice zero_length(1);
  zero_length.set_start(0, 1);
  zero_length.set_length(0, 0);
  Tensor zero_length_destination(DT_FLOAT, TensorShape({2}));
  const absl::Status zero_length_status =
      reader.LookupSlice("tensor", zero_length, &zero_length_destination);
  EXPECT_EQ(zero_length_status.code(), absl::StatusCode::kInvalidArgument)
      << zero_length_status;
  EXPECT_TRUE(absl::StrContains(
      zero_length_status.message(),
      "Expected non-negative start and positive length but got start = 1, "
      "length = 0"))
      << zero_length_status;

  TensorSlice negative_length(1);
  negative_length.set_start(0, 1);
  negative_length.set_length(0, -3);
  Tensor negative_length_destination(DT_FLOAT, TensorShape({2}));
  const absl::Status negative_length_status = reader.LookupSlice(
      "tensor", negative_length, &negative_length_destination);
  EXPECT_EQ(negative_length_status.code(), absl::StatusCode::kInvalidArgument)
      << negative_length_status;
  EXPECT_TRUE(absl::StrContains(
      negative_length_status.message(),
      "Expected non-negative start and positive length but got start = 1, "
      "length = -3"))
      << negative_length_status;

  Tensor restored(DT_FLOAT, TensorShape({2}));
  TF_ASSERT_OK(
      reader.LookupSlice("tensor", TensorSlice::ParseOrDie("1,2"), &restored));
  test::ExpectTensorEqual<float>(restored, test::AsTensor<float>({2, 3}));
}

TEST(TensorBundleTest, SliceExtentEndOverflowRejected) {
  const std::string prefix = Prefix("slice_extent_end_overflow");
  const TensorShape full_shape({4});
  {
    BundleWriter writer(Env::Default(), prefix);
    TF_ASSERT_OK(writer.AddSlice("tensor", full_shape,
                                 TensorSlice::ParseOrDie("0,2"),
                                 test::AsTensor<float>({1, 2})));
    TF_ASSERT_OK(writer.AddSlice("tensor", full_shape,
                                 TensorSlice::ParseOrDie("2,2"),
                                 test::AsTensor<float>({3, 4})));
    TF_ASSERT_OK(writer.Finish());
  }

  BundleReader reader(Env::Default(), prefix);
  TF_ASSERT_OK(reader.status());

  // start + length does not fit in int64_t.
  TensorSlice overflowing(1);
  overflowing.set_start(0, (std::numeric_limits<int64_t>::max)());
  overflowing.set_length(0, 1);
  Tensor destination(DT_FLOAT, TensorShape({1}));
  const absl::Status status =
      reader.LookupSlice("tensor", overflowing, &destination);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument) << status;
  EXPECT_TRUE(absl::StrContains(status.message(),
                                "Extent end exceeds the maximum possible size"))
      << status;
}

TEST(TensorBundleTest, PartitionedTensorRankExceedsCopyLimit) {
  // uint32_t supports direct reads but not partial copies. If the rank check is
  // omitted, the unsupported-copy status lets the diagnostic assertion fail.
  const std::string prefix = Prefix("partitioned_tensor_rank_limit");
  const TensorShape full_shape({2, 1, 1, 1, 1, 1, 1, 1, 1});
  TensorSlice first(full_shape.dims());
  first.set_length(0, 1);
  TensorSlice second(full_shape.dims());
  second.set_start(0, 1);
  second.set_length(0, 1);
  const TensorShape stored_shape({1, 1, 1, 1, 1, 1, 1, 1, 1});
  {
    BundleWriter writer(Env::Default(), prefix);
    TF_ASSERT_OK(writer.AddSlice("tensor", full_shape, first,
                                 Constant<uint32_t>(1, stored_shape)));
    TF_ASSERT_OK(writer.AddSlice("tensor", full_shape, second,
                                 Constant<uint32_t>(2, stored_shape)));
    TF_ASSERT_OK(writer.Finish());
  }

  BundleReader reader(Env::Default(), prefix);
  TF_ASSERT_OK(reader.status());
  Tensor restored(DT_UINT32, full_shape);
  const absl::Status status = reader.Lookup("tensor", &restored);
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument) << status;
  EXPECT_TRUE(absl::StrContains(status.message(), "supports at most rank"))
      << status;

  Tensor restored_direct(DT_UINT32, stored_shape);
  TF_ASSERT_OK(reader.LookupSlice("tensor", first, &restored_direct));
  test::ExpectTensorEqual<uint32_t>(restored_direct,
                                    Constant<uint32_t>(1, stored_shape));
}

TEST(TensorBundleTest, EquivalentSliceTest) {
  const TensorShape kFullShape({5, 10});
  const Tensor kExpected(Constant<float>(1., kFullShape));
  {
    BundleWriter writer(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(writer.AddSlice("no_extents", kFullShape,
                                 TensorSlice::ParseOrDie("-:-"), kExpected));
    TF_ASSERT_OK(writer.AddSlice("both_extents", kFullShape,
                                 TensorSlice::ParseOrDie("0,5:0,10"),
                                 kExpected));
    TF_ASSERT_OK(writer.Finish());
  }
  // Slices match exactly and are fully abbreviated.
  {
    BundleReader reader(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(reader.status());
    const TensorSlice slice = TensorSlice::ParseOrDie("-:-");
    Tensor val(DT_FLOAT, TensorShape(kFullShape));
    TF_ASSERT_OK(reader.LookupSlice("no_extents", slice, &val));
    test::ExpectTensorEqual<float>(val, kExpected);
  }
  // Slice match exactly and are fully specified.
  {
    BundleReader reader(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(reader.status());
    const TensorSlice slice = TensorSlice::ParseOrDie("0,5:0,10");
    Tensor val(DT_FLOAT, TensorShape(kFullShape));
    TF_ASSERT_OK(reader.LookupSlice("both_extents", slice, &val));
    test::ExpectTensorEqual<float>(val, kExpected);
  }
  // Stored slice has no extents, spec has extents.
  {
    BundleReader reader(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(reader.status());
    const TensorSlice slice = TensorSlice::ParseOrDie("0,5:0,10");
    Tensor val(DT_FLOAT, TensorShape(kFullShape));
    TF_ASSERT_OK(reader.LookupSlice("no_extents", slice, &val));
    test::ExpectTensorEqual<float>(val, kExpected);
  }
  // Stored slice has both extents, spec has no extents.
  {
    BundleReader reader(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(reader.status());
    const TensorSlice slice = TensorSlice::ParseOrDie("-:-");
    Tensor val(DT_FLOAT, TensorShape(kFullShape));
    TF_ASSERT_OK(reader.LookupSlice("both_extents", slice, &val));
    test::ExpectTensorEqual<float>(val, kExpected);
  }
}

TEST(TensorBundleTest, NonStandardShapes) {
  TestNonStandardShapes<float>();
  TestNonStandardShapes<double>();
  TestNonStandardShapes<int32_t>();
  TestNonStandardShapes<uint8_t>();
  TestNonStandardShapes<int16_t>();
  TestNonStandardShapes<int8_t>();
  TestNonStandardShapes<complex64>();
  TestNonStandardShapes<complex128>();
  TestNonStandardShapes<int64_t>();
  TestNonStandardShapes<bool>();
  TestNonStandardShapes<qint32>();
  TestNonStandardShapes<quint8>();
  TestNonStandardShapes<qint8>();
  TestNonStandardShapes<bfloat16>();
}

TEST(TensorBundleTest, StringTensorsOldFormat) {
  // Test string tensor bundle made with previous version of code that use
  // varint32s to store string lengths (we now use varint64s).
  BundleReader reader(Env::Default(), TestdataPrefix("old_string_tensors/foo"));
  TF_ASSERT_OK(reader.status());
  EXPECT_EQ(
      AllTensorKeys(&reader),
      std::vector<std::string>({"floats", "scalar", "string_tensor", "strs"}));

  Expect<tstring>(&reader, "string_tensor",
                  Tensor(DT_STRING, TensorShape({1})));
  Expect<tstring>(&reader, "scalar", test::AsTensor<tstring>({"hello"}));
  Expect<tstring>(
      &reader, "strs",
      test::AsTensor<tstring>({"hello", "", "x01", std::string(1 << 10, 'c')}));
  Expect<float>(&reader, "floats", Constant_2x3<float>(16.18));
}

// Copied from absl code.
size_t GetPageSize() {
#ifdef _WIN32
  SYSTEM_INFO system_info;
  GetSystemInfo(&system_info);
  return std::max(system_info.dwPageSize, system_info.dwAllocationGranularity);
#elif defined(__wasm__) || defined(__asmjs__)
  return getpagesize();
#else
  return sysconf(_SC_PAGESIZE);
#endif
}

TEST(TensorBundleTest, StringTensors) {
  constexpr size_t kLongLength = static_cast<size_t>(UINT32_MAX) + 1;
  Tensor long_string_tensor(DT_STRING, TensorShape({1}));

  {
    BundleWriter writer(Env::Default(), Prefix("foo"));
    TF_EXPECT_OK(writer.Add("string_tensor",
                            Tensor(DT_STRING, TensorShape({1}))));  // Empty.
    TF_EXPECT_OK(writer.Add("scalar", test::AsTensor<tstring>({"hello"})));
    TF_EXPECT_OK(writer.Add(
        "strs", test::AsTensor<tstring>(
                    {"hello", "", "x01", std::string(1 << 25, 'c')})));

    // Requires a 64-bit length.
    tstring* backing_string = long_string_tensor.flat<tstring>().data();
    backing_string->resize_uninitialized(kLongLength);
    memset(backing_string->data(), 'd', kLongLength);
    TF_EXPECT_OK(writer.Add("long_scalar", long_string_tensor));

    // Mixes in some floats.
    TF_EXPECT_OK(writer.Add("floats", Constant_2x3<float>(16.18)));
    TF_ASSERT_OK(writer.Finish());
  }
  {
    BundleReader reader(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(reader.status());
    EXPECT_EQ(AllTensorKeys(&reader),
              std::vector<std::string>({"floats", "long_scalar", "scalar",
                                        "string_tensor", "strs"}));

    Expect<tstring>(&reader, "string_tensor",
                    Tensor(DT_STRING, TensorShape({1})));
    Expect<tstring>(&reader, "scalar", test::AsTensor<tstring>({"hello"}));
    Expect<tstring>(&reader, "strs",
                    test::AsTensor<tstring>(
                        {"hello", "", "x01", std::string(1 << 25, 'c')}));

    Expect<float>(&reader, "floats", Constant_2x3<float>(16.18));

    // We don't use the Expect function so we can re-use the
    // `long_string_tensor` buffer for reading out long_scalar to keep memory
    // usage reasonable.
    EXPECT_TRUE(reader.Contains("long_scalar"));
    DataType dtype;
    TensorShape shape;
    TF_ASSERT_OK(reader.LookupDtypeAndShape("long_scalar", &dtype, &shape));
    EXPECT_EQ(DT_STRING, dtype);
    EXPECT_EQ(TensorShape({1}), shape);

    // Fill the string differently so that we can be sure the new one is read
    // in. Because fragmentation in tc-malloc and we have such a big tensor
    // of 4GB, therefore it is not ideal to free the buffer right now.
    // The rationale is to make allocation/free close to each other.
    tstring* backing_string = long_string_tensor.flat<tstring>().data();
    memset(backing_string->data(), 'e', kLongLength);

    // Read long_scalar and check it contains kLongLength 'd's.
    TF_ASSERT_OK(reader.Lookup("long_scalar", &long_string_tensor));
    ASSERT_EQ(backing_string, long_string_tensor.flat<tstring>().data());
    EXPECT_EQ(kLongLength, backing_string->length());

    const size_t kPageSize = GetPageSize();
    char* testblock = new char[kPageSize];
    memset(testblock, 'd', sizeof(char) * kPageSize);
    for (size_t i = 0; i < kLongLength; i += kPageSize) {
      if (memcmp(testblock, backing_string->data() + i, kPageSize) != 0) {
        FAIL() << "long_scalar is not full of 'd's as expected.";
        break;
      }
    }
    delete[] testblock;
  }
}

class VariantObject {
 public:
  VariantObject() {}
  VariantObject(const std::string& metadata, int64_t value)
      : metadata_(metadata), value_(value) {}

  std::string TypeName() const { return "TEST VariantObject"; }
  void Encode(VariantTensorData* data) const {
    data->set_type_name(TypeName());
    data->set_metadata(metadata_);
    Tensor val_t = Tensor(DT_INT64, TensorShape({}));
    val_t.scalar<int64_t>()() = value_;
    *(data->add_tensors()) = val_t;
  }
  bool Decode(const VariantTensorData& data) {
    EXPECT_EQ(data.type_name(), TypeName());
    data.get_metadata(&metadata_);
    EXPECT_EQ(data.tensors_size(), 1);
    value_ = data.tensors(0).scalar<int64_t>()();
    return true;
  }
  bool operator==(const VariantObject other) const {
    return metadata_ == other.metadata_ && value_ == other.value_;
  }
  std::string metadata_;
  int64_t value_;
};

REGISTER_UNARY_VARIANT_DECODE_FUNCTION(VariantObject, "TEST VariantObject");

TEST(TensorBundleTest, VariantTensors) {
  {
    BundleWriter writer(Env::Default(), Prefix("foo"));
    TF_EXPECT_OK(
        writer.Add("variant_tensor",
                   test::AsTensor<Variant>({VariantObject("test", 10),
                                            VariantObject("test1", 20)})));
    TF_ASSERT_OK(writer.Finish());
  }
  {
    BundleReader reader(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(reader.status());
    ExpectVariant<VariantObject>(
        &reader, "variant_tensor",
        test::AsTensor<Variant>(
            {VariantObject("test", 10), VariantObject("test1", 20)}));
  }
}

// Rewrites one metadata entry while preserving the data file and other entries.
template <typename Rewrite>
absl::Status RewriteBundleEntry(const std::string& prefix,
                                const std::string& key,
                                const Rewrite& rewrite) {
  Env* env = Env::Default();
  const std::string metadata_tmp_path =
      absl::StrCat(MetaFilename(prefix), ".tmp");
  std::unique_ptr<WritableFile> metadata_file;
  TF_RETURN_IF_ERROR(env->NewWritableFile(metadata_tmp_path, &metadata_file));
  std::unique_ptr<table::TableBuilder> builder;
  {
    const std::string filename = MetaFilename(prefix);
    uint64_t file_size;
    TF_RETURN_IF_ERROR(env->GetFileSize(filename, &file_size));
    std::unique_ptr<RandomAccessFile> file;
    TF_RETURN_IF_ERROR(env->NewRandomAccessFile(filename, &file));

    table::Table* table = nullptr;
    TF_RETURN_IF_ERROR(
        table::Table::Open(table::Options(), file.get(), file_size, &table));
    std::unique_ptr<table::Table> table_deleter(table);
    std::unique_ptr<table::Iterator> iter(table->NewIterator());

    builder = std::make_unique<table::TableBuilder>(table::Options(),
                                                    metadata_file.get());
    for (iter->SeekToFirst(); iter->Valid(); iter->Next()) {
      if (iter->key() == key) {
        BundleEntryProto entry;
        CHECK(entry.ParseFromArray(iter->value().data(), iter->value().size()));
        rewrite(&entry);
        builder->Add(iter->key(), entry.SerializeAsString());
      } else {
        builder->Add(iter->key(), iter->value());
      }
    }
  }
  TF_RETURN_IF_ERROR(builder->Finish());
  builder.reset();
  TF_RETURN_IF_ERROR(metadata_file->Close());
  return env->RenameFile(metadata_tmp_path, MetaFilename(prefix));
}

int64_t CurrentResidentPages() {
  std::string statm;
  if (!ReadFileToString(Env::Default(), "/proc/self/statm", &statm).ok()) {
    return 0;
  }
  const std::vector<std::string> fields =
      str_util::Split(statm, " ", str_util::SkipEmpty());
  int64_t resident_pages = 0;
  if (fields.size() < 2 || !absl::SimpleAtoi(fields[1], &resident_pages)) {
    return 0;
  }
  return resident_pages;
}

TEST(TensorBundleTest, StringEntryRemainingBytes) {
  {
    const std::string empty_prefix = Prefix("string_all_empty_minimal");
    {
      BundleWriter writer(Env::Default(), empty_prefix);
      TF_ASSERT_OK(writer.Add("strings", test::AsTensor<tstring>({"", ""})));
      TF_ASSERT_OK(writer.Finish());
    }
    int64_t recorded_size = -1;
    TF_ASSERT_OK(RewriteBundleEntry(empty_prefix, "strings",
                                    [&recorded_size](BundleEntryProto* entry) {
                                      recorded_size = entry->size();
                                    }));
    EXPECT_EQ(recorded_size, 6);
    BundleReader empty_reader(Env::Default(), empty_prefix);
    TF_ASSERT_OK(empty_reader.status());
    Tensor empty_strings(DT_STRING, TensorShape({2}));
    TF_ASSERT_OK(empty_reader.Lookup("strings", &empty_strings));
    test::ExpectTensorEqual<tstring>(empty_strings,
                                     test::AsTensor<tstring>({"", ""}));
  }

  // Two one-byte varints, a four-byte checksum, and four payload bytes.
  // The entry-size check rejects sizes below six before allocating the
  // length table; sizes six and nine reach the remaining-payload check.
  for (const int64_t entry_size : {2, 5, 6, 9, 10}) {
    const std::string prefix =
        Prefix(absl::StrCat("string_entry_size_", entry_size));
    {
      BundleWriter writer(Env::Default(), prefix);
      TF_ASSERT_OK(
          writer.Add("strings", test::AsTensor<tstring>({"ab", "cd"})));
      TF_ASSERT_OK(writer.Finish());
    }
    TF_ASSERT_OK(RewriteBundleEntry(prefix, "strings",
                                    [entry_size](BundleEntryProto* entry) {
                                      entry->set_size(entry_size);
                                    }));
    BundleReader reader(Env::Default(), prefix);
    TF_ASSERT_OK(reader.status());
    Tensor strings(DT_STRING, TensorShape({2}));
    if (entry_size == 10) {
      // A reused destination may hold more bytes than the saved value.
      strings.flat<tstring>()(0) = std::string(100, 'x');
    }
    const absl::Status status = reader.Lookup("strings", &strings);
    if (entry_size == 10) {
      TF_EXPECT_OK(status);
      test::ExpectTensorEqual<tstring>(strings,
                                       test::AsTensor<tstring>({"ab", "cd"}));
      Tensor wrong_count(DT_STRING, TensorShape({1}));
      const absl::Status mismatch_status =
          reader.Lookup("strings", &wrong_count);
      EXPECT_TRUE(absl::IsDataLoss(mismatch_status)) << mismatch_status;
      EXPECT_TRUE(absl::StrContains(mismatch_status.message(),
                                    "Invalid element count in bundle entry"))
          << mismatch_status;
    } else {
      EXPECT_TRUE(absl::IsDataLoss(status)) << status;
      const char* expected = entry_size < 6 ? "string element count"
                                            : "String data exceeds remaining";
      EXPECT_TRUE(absl::StrContains(status.message(), expected)) << status;
      // Validate the entire payload budget before resizing either string.
      EXPECT_TRUE(strings.flat<tstring>()(0).empty());
      EXPECT_TRUE(strings.flat<tstring>()(1).empty());
    }
  }

  const std::string prefix = Prefix("string_oversized_element_count");
  {
    BundleWriter writer(Env::Default(), prefix);
    TF_ASSERT_OK(writer.Add("strings", test::AsTensor<tstring>({"ab", "cd"})));
    TF_ASSERT_OK(writer.Finish());
  }
  TF_ASSERT_OK(
      RewriteBundleEntry(prefix, "strings", [](BundleEntryProto* entry) {
        entry->mutable_shape()->mutable_dim(0)->set_size(1LL << 30);
        entry->set_size(6);
      }));
  BundleReader reader(Env::Default(), prefix);
  TF_ASSERT_OK(reader.status());
  const int64_t rss_pages_before = CurrentResidentPages();
  TensorShape stored_shape;
  const absl::Status shape_status =
      reader.LookupTensorShape("strings", &stored_shape);
  EXPECT_TRUE(absl::IsDataLoss(shape_status)) << shape_status;
  Tensor strings;
  const absl::Status status = reader.Lookup("strings", &strings);
  const int64_t rss_pages_after = CurrentResidentPages();
  EXPECT_TRUE(absl::IsDataLoss(status)) << status;
  EXPECT_TRUE(absl::StrContains(status.message(), "string element count"))
      << status;
  // GetValue rejects the metadata before constructing the billion-element
  // destination tensor or length table.
  EXPECT_EQ(strings.NumElements(), 0);
  EXPECT_LT(rss_pages_after - rss_pages_before, 16384);
  Tensor partial(DT_STRING, TensorShape({1}));
  const absl::Status preallocated_status = reader.Lookup("strings", &partial);
  EXPECT_TRUE(absl::IsDataLoss(preallocated_status)) << preallocated_status;
  EXPECT_TRUE(
      absl::StrContains(preallocated_status.message(), "string element count"))
      << preallocated_status;
  const absl::Status slice_status =
      reader.LookupSlice("strings", TensorSlice::ParseOrDie("0,1"), &partial);
  EXPECT_TRUE(absl::IsInvalidArgument(slice_status)) << slice_status;
}

TEST(TensorBundleTest, NegativeEntrySize) {
  for (const DataType dtype : {DT_STRING, DT_VARIANT}) {
    const std::string prefix =
        Prefix(absl::StrCat("negative_entry_size_", DataTypeString(dtype)));
    {
      BundleWriter writer(Env::Default(), prefix);
      if (dtype == DT_STRING) {
        TF_ASSERT_OK(writer.Add("tensor", test::AsTensor<tstring>({"value"})));
      } else {
        TF_ASSERT_OK(writer.Add(
            "tensor", test::AsTensor<Variant>({VariantObject("value", 1)})));
      }
      TF_ASSERT_OK(writer.Finish());
    }
    TF_ASSERT_OK(RewriteBundleEntry(
        prefix, "tensor",
        [](BundleEntryProto* entry) { entry->set_size(-1); }));
    BundleReader reader(Env::Default(), prefix);
    TF_ASSERT_OK(reader.status());
    Tensor value(dtype, TensorShape({1}));
    const absl::Status status = reader.Lookup("tensor", &value);
    EXPECT_TRUE(absl::IsDataLoss(status)) << status;
    EXPECT_EQ(status.message(), "Invalid size in bundle entry: -1");
  }
}

TEST(TensorBundleTest, EmptyVariantEntry) {
  const std::string prefix = Prefix("empty_variant_entry");
  {
    BundleWriter writer(Env::Default(), prefix);
    TF_ASSERT_OK(writer.Add("variants", Tensor(DT_VARIANT, TensorShape({0}))));
    TF_ASSERT_OK(writer.Finish());
  }
  BundleReader reader(Env::Default(), prefix);
  TF_ASSERT_OK(reader.status());
  Tensor variants(DT_VARIANT, TensorShape({0}));
  TF_ASSERT_OK(reader.Lookup("variants", &variants));
  EXPECT_EQ(variants.NumElements(), 0);
}

TEST(TensorBundleTest, VariantEntryRemainingBytes) {
  {
    const std::string minimal_prefix = Prefix("variant_empty_payload_minimal");
    {
      BundleWriter writer(Env::Default(), minimal_prefix);
      TF_ASSERT_OK(writer.Add("variants",
                              test::AsTensor<Variant>({Variant(), Variant()})));
      TF_ASSERT_OK(writer.Finish());
    }
    int64_t recorded_size = -1;
    TF_ASSERT_OK(RewriteBundleEntry(minimal_prefix, "variants",
                                    [&recorded_size](BundleEntryProto* entry) {
                                      recorded_size = entry->size();
                                    }));
    EXPECT_EQ(recorded_size, 10);
    BundleReader minimal_reader(Env::Default(), minimal_prefix);
    TF_ASSERT_OK(minimal_reader.status());
    Tensor minimal_variants(DT_VARIANT, TensorShape({2}));
    TF_ASSERT_OK(minimal_reader.Lookup("variants", &minimal_variants));
    EXPECT_TRUE(minimal_variants.flat<Variant>()(0).is_empty());
    EXPECT_TRUE(minimal_variants.flat<Variant>()(1).is_empty());
    Tensor wrong_count(DT_VARIANT, TensorShape({1}));
    const absl::Status mismatch_status =
        minimal_reader.Lookup("variants", &wrong_count);
    EXPECT_TRUE(absl::IsDataLoss(mismatch_status)) << mismatch_status;
    EXPECT_TRUE(absl::StrContains(mismatch_status.message(),
                                  "Invalid element count in bundle entry"))
        << mismatch_status;
  }

  for (const int64_t entry_size : {-1, 0, 1, 9}) {
    const std::string prefix =
        Prefix(absl::StrCat("variant_entry_budget_", entry_size));
    {
      BundleWriter writer(Env::Default(), prefix);
      TF_ASSERT_OK(writer.Add(
          "variants", test::AsTensor<Variant>({VariantObject("first", 1),
                                               VariantObject("second", 2)})));
      TF_ASSERT_OK(writer.Finish());
    }
    // Keep the complete data file so only the recorded entry budget changes.
    TF_ASSERT_OK(RewriteBundleEntry(
        prefix, "variants", [entry_size](BundleEntryProto* entry) {
          entry->set_size(entry_size < 0 ? entry->size() - 1 : entry_size);
        }));
    BundleReader reader(Env::Default(), prefix);
    TF_ASSERT_OK(reader.status());
    Tensor variants(DT_VARIANT, TensorShape({2}));
    const absl::Status status = reader.Lookup("variants", &variants);
    EXPECT_TRUE(absl::IsDataLoss(status)) << status;
    const char* expected =
        entry_size < 0 ? "Variant data and checksum" : "variant element count";
    EXPECT_TRUE(absl::StrContains(status.message(), expected)) << status;
  }

  const std::string prefix = Prefix("variant_oversized_element_count");
  {
    BundleWriter writer(Env::Default(), prefix);
    TF_ASSERT_OK(writer.Add(
        "variants", test::AsTensor<Variant>({VariantObject("first", 1),
                                             VariantObject("second", 2)})));
    TF_ASSERT_OK(writer.Finish());
  }
  TF_ASSERT_OK(
      RewriteBundleEntry(prefix, "variants", [](BundleEntryProto* entry) {
        entry->mutable_shape()->mutable_dim(0)->set_size(1LL << 30);
        entry->set_size(5);
      }));
  BundleReader reader(Env::Default(), prefix);
  TF_ASSERT_OK(reader.status());
  const int64_t rss_pages_before = CurrentResidentPages();
  TensorShape stored_shape;
  const absl::Status shape_status =
      reader.LookupTensorShape("variants", &stored_shape);
  EXPECT_TRUE(absl::IsDataLoss(shape_status)) << shape_status;
  Tensor variants;
  const absl::Status status = reader.Lookup("variants", &variants);
  const int64_t rss_pages_after = CurrentResidentPages();
  EXPECT_TRUE(absl::IsDataLoss(status)) << status;
  EXPECT_TRUE(absl::StrContains(status.message(), "variant element count"))
      << status;
  EXPECT_EQ(variants.NumElements(), 0);
  EXPECT_LT(rss_pages_after - rss_pages_before, 16384);
  Tensor partial(DT_VARIANT, TensorShape({1}));
  const absl::Status preallocated_status = reader.Lookup("variants", &partial);
  EXPECT_TRUE(absl::IsDataLoss(preallocated_status)) << preallocated_status;
  EXPECT_TRUE(
      absl::StrContains(preallocated_status.message(), "variant element count"))
      << preallocated_status;
  const absl::Status slice_status =
      reader.LookupSlice("variants", TensorSlice::ParseOrDie("0,1"), &partial);
  EXPECT_TRUE(absl::IsInvalidArgument(slice_status)) << slice_status;
}

TEST(TensorBundleTest, DirectoryStructure) {
  Env* env = Env::Default();
  // Writes two bundles.
  const std::vector<std::string> kBundlePrefixes = {Prefix("worker0"),
                                                    Prefix("worker1")};
  for (int i = 0; i < 2; ++i) {
    BundleWriter writer(env, kBundlePrefixes[i]);
    TF_EXPECT_OK(
        writer.Add(absl::StrCat("tensor", i), Constant_2x3<float>(0.)));
    TF_ASSERT_OK(writer.Finish());
  }

  // Ensures we have the expected files.
  auto CheckDirFiles = [env](const std::string& bundle_prefix,
                             absl::Span<const std::string> expected_files) {
    absl::string_view dir = io::Dirname(bundle_prefix);
    for (const std::string& expected_file : expected_files) {
      TF_EXPECT_OK(env->FileExists(io::JoinPath(dir, expected_file)));
    }
  };

  // Check we have:
  //   worker<i>.index
  //   worker<i>.data-00000-of-00001
  CheckDirFiles(kBundlePrefixes[0],
                {"worker0.index", "worker0.data-00000-of-00001"});
  CheckDirFiles(kBundlePrefixes[1],
                {"worker1.index", "worker1.data-00000-of-00001"});

  // Trivially "merge" one bundle to some other location (i.e., a renaming).
  const std::string kAnotherPrefix = Prefix("another");
  TF_ASSERT_OK(MergeBundles(env, {kBundlePrefixes[0]}, kAnotherPrefix));
  CheckDirFiles(kAnotherPrefix,
                {"another.index", "another.data-00000-of-00001"});

  // Performs actual merge of the two bundles.  Check we have:
  //   merged.index
  //   merged.data-00000-of-00002
  //   merged.data-00001-of-00002
  const std::string kMerged = Prefix("merged");
  TF_ASSERT_OK(
      MergeBundles(env, {kAnotherPrefix, kBundlePrefixes[1]}, kMerged));
  CheckDirFiles(kMerged, {"merged.index", "merged.data-00000-of-00002",
                          "merged.data-00001-of-00002"});
}

TEST(TensorBundleTest, SortForSequentialAccess) {
  Env* env = Env::Default();
  const std::vector<std::string> kBundlePrefixes = {Prefix("worker0"),
                                                    Prefix("worker1")};
  BundleWriter writer0(env, kBundlePrefixes[0]);
  for (int i = 0; i < 3; ++i) {
    TF_EXPECT_OK(
        writer0.Add(absl::StrCat("tensor-0-", i), Constant_2x3<float>(0.)));
  }
  TF_ASSERT_OK(writer0.Finish());

  BundleWriter writer1(env, kBundlePrefixes[1]);
  for (int i = 2; i >= 0; --i) {
    TF_EXPECT_OK(
        writer1.Add(absl::StrCat("tensor-1-", i), Constant_2x3<float>(0.)));
  }
  TF_ASSERT_OK(writer1.Finish());

  const std::string kMerged = Prefix("merged");
  TF_ASSERT_OK(
      MergeBundles(env, {kBundlePrefixes[0], kBundlePrefixes[1]}, kMerged));

  // We now have:
  //   merged.data-00000-of-00002 with tensor-0-0, tensor-0-1, tensor-0-2
  //   merged.data-00001-of-00002 with tensor-1-2, tensor-1-1, tensor-1-0

  BundleReader reader(env, kMerged);
  TF_ASSERT_OK(reader.status());
  std::vector<std::string> tensor_names = {"tensor-1-0", "tensor-0-1",
                                           "tensor-1-2", "tensor-0-0",
                                           "tensor-1-1", "tensor-0-2"};
  TF_ASSERT_OK(reader.SortForSequentialAccess<std::string>(
      tensor_names, [](const std::string& element) { return element; }));
  EXPECT_THAT(tensor_names,
              ElementsAre("tensor-0-0", "tensor-0-1", "tensor-0-2",
                          "tensor-1-2", "tensor-1-1", "tensor-1-0"));
}

TEST(TensorBundleTest, Error) {
  {  // Dup keys.
    BundleWriter writer(Env::Default(), Prefix("dup"));
    TF_EXPECT_OK(writer.Add("foo", Constant_2x3(1.f)));
    EXPECT_FALSE(writer.Add("foo", Constant_2x3(2.f)).ok());
    EXPECT_TRUE(absl::StrContains(writer.status().ToString(), "duplicate key"));
    EXPECT_FALSE(writer.Finish().ok());
  }
  {  // Double finish
    BundleWriter writer(Env::Default(), Prefix("bad"));
    EXPECT_TRUE(writer.Finish().ok());
    EXPECT_FALSE(writer.Finish().ok());
  }
  {  // Not found.
    BundleReader reader(Env::Default(), Prefix("nonexist"));
    EXPECT_EQ(reader.status().code(), error::NOT_FOUND);
  }
}

TEST(TensorBundleTest, Checksum) {
  // Randomly flips a byte in [pos_lhs, end of data file), or exactly byte
  // pos_lhs if exact_pos == True.
  auto FlipByte = [](const std::string& prefix, int pos_lhs,
                     bool exact_pos = false) {
    DCHECK_GE(pos_lhs, 0);
    const std::string& datafile = DataFilename(Prefix(prefix), 0, 1);
    std::string data;
    TF_ASSERT_OK(ReadFileToString(Env::Default(), datafile, &data));

    int byte_pos = 0;
    if (!exact_pos) {
      std::mt19937 rng;
      std::uniform_int_distribution<int> dist(pos_lhs, data.size() - 1);
      byte_pos = dist(rng);
    } else {
      byte_pos = pos_lhs;
    }
    data[byte_pos] = ~data[byte_pos];
    TF_ASSERT_OK(WriteStringToFile(Env::Default(), datafile, data));
  };
  // The lookup should fail with a checksum-related message.
  auto ExpectLookupFails = [](const std::string& prefix, const std::string& key,
                              const std::string& expected_msg, Tensor& val) {
    BundleReader reader(Env::Default(), Prefix(prefix));
    absl::Status status = reader.Lookup(key, &val);
    EXPECT_TRUE(absl::IsDataLoss(status));
    EXPECT_TRUE(absl::StrContains(status.ToString(), expected_msg));
  };

  // Corrupts a float tensor.
  {
    BundleWriter writer(Env::Default(), Prefix("singleton"));
    TF_EXPECT_OK(writer.Add("foo", Constant_2x3(1.f)));
    TF_ASSERT_OK(writer.Finish());

    FlipByte("singleton", 0 /* corrupts any byte */);
    Tensor val(DT_FLOAT, TensorShape({2, 3}));
    ExpectLookupFails("singleton", "foo",
                      "Checksum does not match" /* expected fail msg */, val);
  }
  // Corrupts a string tensor.
  {
    auto WriteStrings = []() {
      BundleWriter writer(Env::Default(), Prefix("strings"));
      TF_EXPECT_OK(
          writer.Add("foo", test::AsTensor<tstring>({"hello", "world"})));
      TF_ASSERT_OK(writer.Finish());
    };
    // Corrupts the first two bytes, which are the varint32-encoded lengths
    // of the two string elements.  Should hit mismatch on length cksum.
    for (int i = 0; i < 2; ++i) {
      WriteStrings();
      FlipByte("strings", i, true /* corrupts exactly byte i */);
      Tensor val(DT_STRING, TensorShape({2}));
      ExpectLookupFails(
          "strings", "foo",
          "length checksum does not match" /* expected fail msg */, val);
    }
    // Corrupts the string bytes, should hit an overall cksum mismatch.
    WriteStrings();
    FlipByte("strings", 2 /* corrupts starting from byte 2 */);
    Tensor val(DT_STRING, TensorShape({2}));
    ExpectLookupFails("strings", "foo",
                      "Checksum does not match" /* expected fail msg */, val);
  }
}

TEST(TensorBundleTest, TruncatedTensorContents) {
  Env* env = Env::Default();
  BundleWriter writer(env, Prefix("end"));
  TF_EXPECT_OK(writer.Add("key", Constant_2x3<float>(1.0)));
  TF_ASSERT_OK(writer.Finish());

  // Truncates the data file by one byte, so that we hit EOF.
  const std::string datafile = DataFilename(Prefix("end"), 0, 1);
  std::string data;
  TF_ASSERT_OK(ReadFileToString(env, datafile, &data));
  ASSERT_TRUE(!data.empty());
  TF_ASSERT_OK(WriteStringToFile(
      env, datafile, absl::string_view(data.data(), data.size() - 1)));

  BundleReader reader(env, Prefix("end"));
  TF_ASSERT_OK(reader.status());
  Tensor val(DT_FLOAT, TensorShape({2, 3}));
  EXPECT_TRUE(absl::IsOutOfRange(reader.Lookup("key", &val)));
}

TEST(TensorBundleTest, HeaderEntry) {
  {
    BundleWriter writer(Env::Default(), Prefix("b"));
    TF_EXPECT_OK(writer.Add("key", Constant_2x3<float>(1.0)));
    TF_ASSERT_OK(writer.Finish());
  }

  // Extracts out the header.
  BundleHeaderProto header;
  {
    BundleReader reader(Env::Default(), Prefix("b"));
    TF_ASSERT_OK(reader.status());
    reader.Seek(kHeaderEntryKey);
    ASSERT_TRUE(reader.Valid());
    ASSERT_TRUE(ParseProtoUnlimited(&header, reader.value().data(),
                                    reader.value().size()));
  }

  // num_shards
  EXPECT_EQ(1, header.num_shards());
  // endianness
  if (port::kLittleEndian) {
    EXPECT_EQ(BundleHeaderProto::LITTLE, header.endianness());
  } else {
    EXPECT_EQ(BundleHeaderProto::BIG, header.endianness());
  }
  // version
  EXPECT_GT(kTensorBundleVersion, 0);
  EXPECT_EQ(kTensorBundleVersion, header.version().producer());
  EXPECT_EQ(kTensorBundleMinConsumer, header.version().min_consumer());
}

TEST(TensorBundleTest, VersionTest) {
  // Min consumer.
  {
    VersionDef versions;
    versions.set_producer(kTensorBundleVersion + 1);
    versions.set_min_consumer(kTensorBundleVersion + 1);
    VersionTest(
        versions,
        strings::StrCat("Checkpoint min consumer version ",
                        kTensorBundleVersion + 1, " above current version ",
                        kTensorBundleVersion, " for TensorFlow"));
  }
  // Min producer.
  {
    VersionDef versions;
    versions.set_producer(kTensorBundleMinProducer - 1);
    VersionTest(
        versions,
        strings::StrCat("Checkpoint producer version ",
                        kTensorBundleMinProducer - 1, " below min producer ",
                        kTensorBundleMinProducer, " supported by TensorFlow"));
  }
  // Bad consumer.
  {
    VersionDef versions;
    versions.set_producer(kTensorBundleVersion + 1);
    versions.add_bad_consumers(kTensorBundleVersion);
    VersionTest(
        versions,
        absl::StrCat(
            "Checkpoint disallows consumer version ", kTensorBundleVersion,
            ".  Please upgrade TensorFlow: this version is likely buggy."));
  }
}

TEST(TensorBundleTest, LargeVariableLoadingTest) {
  {
    BundleWriter writer(Env::Default(), Prefix("foo"));
    TF_EXPECT_OK(writer.Add("foo_003", Constant_100x100<float>(3)));
    TF_EXPECT_OK(writer.Add("foo_000", Constant_100x100<float>(0)));
    TF_EXPECT_OK(writer.Add("foo_002", Constant_100x100<float>(2)));
    TF_EXPECT_OK(writer.Add("foo_001", Constant_100x100<float>(1)));
    TF_ASSERT_OK(writer.Finish());
  }
  {
    BundleReader reader(Env::Default(), Prefix("foo"),
                        /* enable_multi_threading_for_testing = */ true);
    TF_ASSERT_OK(reader.status());
    EXPECT_EQ(
        AllTensorKeys(&reader),
        std::vector<std::string>({"foo_000", "foo_001", "foo_002", "foo_003"}));
    Expect<float>(&reader, "foo_000", Constant_100x100<float>(0));
    Expect<float>(&reader, "foo_001", Constant_100x100<float>(1));
    Expect<float>(&reader, "foo_002", Constant_100x100<float>(2));
    Expect<float>(&reader, "foo_003", Constant_100x100<float>(3));
  }
}

namespace {

struct RecordedRead {
  uint64_t offset;
  size_t size;
};

enum class ReadInterceptionMode {
  kPassThrough,
  kReturnError,
  kReturnShortOk,
};

class InterceptingRandomAccessFile : public RandomAccessFile {
 public:
  using RandomAccessFile::Read;

  InterceptingRandomAccessFile(std::unique_ptr<RandomAccessFile> underlying,
                               uint64_t min_fail_offset,
                               ReadInterceptionMode mode,
                               absl::Status error_status, absl::Mutex* mu,
                               std::vector<RecordedRead>* reads)
      : underlying_(std::move(underlying)),
        min_fail_offset_(min_fail_offset),
        mode_(mode),
        error_status_(std::move(error_status)),
        mu_(mu),
        reads_(reads) {}

  absl::Status Read(uint64_t offset, absl::string_view& result,
                    absl::Span<char> scratch) const override {
    {
      absl::MutexLock lock(*mu_);
      reads_->push_back({offset, scratch.size()});
    }
    if (offset >= min_fail_offset_) {
      if (mode_ == ReadInterceptionMode::kReturnError) {
        result = absl::string_view();
        return error_status_;
      }
      if (mode_ == ReadInterceptionMode::kReturnShortOk) {
        // Keep data() non-null for InputBuffer::FillBuffer's memmove while
        // avoiding bugprone-string-constructor on the two-argument ("", 0)
        // form.
        result = "";
        return absl::OkStatus();
      }
    }
    return underlying_->Read(offset, result, scratch);
  }

 private:
  std::unique_ptr<RandomAccessFile> underlying_;
  uint64_t min_fail_offset_;
  ReadInterceptionMode mode_;
  absl::Status error_status_;
  absl::Mutex* mu_;
  std::vector<RecordedRead>* reads_;
};

class InterceptingRamFileSystem : public tsl::RamFileSystem {
 public:
  void InterceptPath(std::string fname, uint64_t min_fail_offset = 0,
                     absl::Status error_status = absl::OkStatus()) {
    absl::MutexLock lock(mu_);
    intercept_path_ = std::move(fname);
    min_fail_offset_ = min_fail_offset;
    mode_ = error_status.ok() ? ReadInterceptionMode::kPassThrough
                              : ReadInterceptionMode::kReturnError;
    error_status_ = std::move(error_status);
    reads_.clear();
  }

  void InterceptPathWithShortOkRead(std::string fname,
                                    uint64_t min_fail_offset = 0) {
    absl::MutexLock lock(mu_);
    intercept_path_ = std::move(fname);
    min_fail_offset_ = min_fail_offset;
    mode_ = ReadInterceptionMode::kReturnShortOk;
    error_status_ = absl::OkStatus();
    reads_.clear();
  }

  std::vector<RecordedRead> TakeReads() {
    absl::MutexLock lock(mu_);
    std::vector<RecordedRead> out;
    out.swap(reads_);
    return out;
  }

  absl::Status NewRandomAccessFile(
      const std::string& fname,
      std::unique_ptr<RandomAccessFile>* result) override {
    std::unique_ptr<RandomAccessFile> file;
    TF_RETURN_IF_ERROR(tsl::RamFileSystem::NewRandomAccessFile(fname, &file));
    absl::MutexLock lock(mu_);
    if (!intercept_path_.empty() && fname == intercept_path_) {
      *result = std::make_unique<InterceptingRandomAccessFile>(
          std::move(file), min_fail_offset_, mode_, error_status_, &mu_,
          &reads_);
    } else {
      *result = std::move(file);
    }
    return absl::OkStatus();
  }

 private:
  absl::Mutex mu_;
  std::string intercept_path_ ABSL_GUARDED_BY(mu_);
  uint64_t min_fail_offset_ ABSL_GUARDED_BY(mu_) = 0;
  ReadInterceptionMode mode_ ABSL_GUARDED_BY(mu_) =
      ReadInterceptionMode::kPassThrough;
  absl::Status error_status_ ABSL_GUARDED_BY(mu_);
  std::vector<RecordedRead> reads_ ABSL_GUARDED_BY(mu_);
};

class SingleFileSystemEnv : public EnvWrapper {
 public:
  SingleFileSystemEnv(Env* target, FileSystem* fs)
      : EnvWrapper(target), fs_(fs) {}

  absl::Status GetFileSystemForFile(absl::string_view fname,
                                    FileSystem** result) override {
    *result = fs_;
    return absl::OkStatus();
  }

 private:
  FileSystem* fs_;
};

// Writes a single-tensor bundle to Env::Default() and copies its index and
// single data shard into dst_env so tests can intercept RamFileSystem reads.
absl::Status WriteSingleTensorBundleToEnv(const std::string& name,
                                          const Tensor& tensor, Env* dst_env,
                                          const std::string& dst_prefix) {
  Env* src_env = Env::Default();
  const std::string src_prefix = Prefix(name);
  {
    BundleWriter writer(src_env, src_prefix);
    TF_RETURN_IF_ERROR(writer.Add("key", tensor));
    TF_RETURN_IF_ERROR(writer.Finish());
  }
  std::string contents;
  TF_RETURN_IF_ERROR(
      ReadFileToString(src_env, MetaFilename(src_prefix), &contents));
  TF_RETURN_IF_ERROR(
      WriteStringToFile(dst_env, MetaFilename(dst_prefix), contents));
  TF_RETURN_IF_ERROR(
      ReadFileToString(src_env, DataFilename(src_prefix, 0, 1), &contents));
  return WriteStringToFile(dst_env, DataFilename(dst_prefix, 0, 1), contents);
}

}  // namespace

TEST(TensorBundleTest, MultiThreadedRestoreEmptyAndSmallTensors) {
  const std::vector<int64_t> sizes = {0,  1,  2,  7,  8,  9, 15,
                                      16, 17, 24, 55, 56, 57};
  for (int64_t size : sizes) {
    Tensor expected(DT_UINT8, TensorShape({size}));
    auto flat = expected.flat<uint8_t>();
    for (int64_t j = 0; j < size; ++j) {
      flat(j) = static_cast<uint8_t>((j * 31 + 7) & 0xff);
    }

    InterceptingRamFileSystem fs;
    SingleFileSystemEnv env(Env::Default(), &fs);
    const std::string name = absl::StrCat("mt_small_", size);
    const std::string prefix = absl::StrCat("ram://", name);
    TF_ASSERT_OK(WriteSingleTensorBundleToEnv(name, expected, &env, prefix));
    fs.InterceptPath(DataFilename(prefix, 0, 1));

    BundleReader reader(&env, prefix,
                        /*enable_multi_threading_for_testing=*/true);
    TF_ASSERT_OK(reader.status());
    Expect<uint8_t>(&reader, "key", expected);

    const std::vector<RecordedRead> reads = fs.TakeReads();
    if (size == 0) {
      EXPECT_TRUE(reads.empty());
    } else {
      EXPECT_LE(reads.size(), 8u) << "size=" << size;
      if (size > 1) {
        EXPECT_GT(reads.size(), 1u) << "size=" << size;
      }
    }
    const size_t total_size = static_cast<size_t>(size);
    std::vector<int> byte_counts(total_size, 0);
    for (const RecordedRead& read : reads) {
      EXPECT_GT(read.size, 0u) << "size=" << size;
      ASSERT_LE(read.offset, total_size) << "size=" << size;
      ASSERT_LE(read.size, total_size - read.offset) << "size=" << size;
      for (size_t k = 0; k < read.size; ++k) {
        ++byte_counts[read.offset + k];
      }
    }
    EXPECT_EQ(byte_counts, std::vector<int>(total_size, 1)) << "size=" << size;
  }
}

TEST(TensorBundleTest, MultiThreadedRestoreTruncatedAndFailedReads) {
  {
    Env* env = Env::Default();
    const std::string prefix = Prefix("mt_truncated_shard");
    {
      BundleWriter writer(env, prefix);
      TF_ASSERT_OK(writer.Add("key", Constant_2x3<float>(2.0f)));
      TF_ASSERT_OK(writer.Finish());
    }
    const std::string datafile = DataFilename(prefix, 0, 1);
    std::string data;
    TF_ASSERT_OK(ReadFileToString(env, datafile, &data));
    ASSERT_FALSE(data.empty());
    TF_ASSERT_OK(WriteStringToFile(
        env, datafile, absl::string_view(data).substr(0, data.size() - 1)));

    BundleReader reader(env, prefix,
                        /*enable_multi_threading_for_testing=*/true);
    TF_ASSERT_OK(reader.status());
    Tensor val(DT_FLOAT, TensorShape({2, 3}));
    const absl::Status status = reader.Lookup("key", &val);
    EXPECT_TRUE(absl::IsOutOfRange(status)) << status;
  }

  {
    InterceptingRamFileSystem fs;
    SingleFileSystemEnv env(Env::Default(), &fs);
    const std::string prefix = "ram://mt_failed_read_all";
    TF_ASSERT_OK(WriteSingleTensorBundleToEnv(
        "mt_failed_read_all", Constant_2x3<float>(3.0f), &env, prefix));
    fs.InterceptPath(DataFilename(prefix, 0, 1), /*min_fail_offset=*/0,
                     absl::DataLossError("injected read error"));

    BundleReader reader(&env, prefix,
                        /*enable_multi_threading_for_testing=*/true);
    TF_ASSERT_OK(reader.status());
    Tensor val(DT_FLOAT, TensorShape({2, 3}));
    const absl::Status status = reader.Lookup("key", &val);
    EXPECT_TRUE(absl::IsDataLoss(status)) << status;
    EXPECT_TRUE(absl::StrContains(status.message(), "injected read error"))
        << status;
  }

  {
    InterceptingRamFileSystem fs;
    SingleFileSystemEnv env(Env::Default(), &fs);
    const std::string prefix = "ram://mt_failed_read_later_section";
    TF_ASSERT_OK(WriteSingleTensorBundleToEnv("mt_failed_read_later_section",
                                              Constant_2x3<float>(4.0f), &env,
                                              prefix));
    fs.InterceptPath(DataFilename(prefix, 0, 1), /*min_fail_offset=*/6,
                     absl::OutOfRangeError("injected short read"));

    BundleReader reader(&env, prefix,
                        /*enable_multi_threading_for_testing=*/true);
    TF_ASSERT_OK(reader.status());
    Tensor val(DT_FLOAT, TensorShape({2, 3}));
    const absl::Status status = reader.Lookup("key", &val);
    EXPECT_TRUE(absl::IsOutOfRange(status)) << status;
    EXPECT_TRUE(absl::StrContains(status.message(), "injected short read"))
        << status;
  }

  {
    InterceptingRamFileSystem fs;
    SingleFileSystemEnv env(Env::Default(), &fs);
    const std::string prefix = "ram://mt_short_ok_read";
    TF_ASSERT_OK(WriteSingleTensorBundleToEnv(
        "mt_short_ok_read", Constant_2x3<float>(5.0f), &env, prefix));
    fs.InterceptPathWithShortOkRead(DataFilename(prefix, 0, 1),
                                    /*min_fail_offset=*/6);

    BundleReader reader(&env, prefix,
                        /*enable_multi_threading_for_testing=*/true);
    TF_ASSERT_OK(reader.status());
    Tensor val(DT_FLOAT, TensorShape({2, 3}));
    const absl::Status status = reader.Lookup("key", &val);
    EXPECT_TRUE(absl::IsDataLoss(status)) << status;
    EXPECT_TRUE(absl::StrContains(status.message(), "Read 0 bytes instead of"))
        << status;

    Tensor empty_val;
    const absl::Status empty_status = reader.Lookup("key", &empty_val);
    EXPECT_TRUE(absl::IsDataLoss(empty_status)) << empty_status;
    EXPECT_TRUE(
        absl::StrContains(empty_status.message(), "Read 0 bytes instead of"))
        << empty_status;
    EXPECT_EQ(empty_val.NumElements(), 0);
  }
}

TEST(TensorBundleTest, DirectReadRejectsShortOkRead) {
  InterceptingRamFileSystem fs;
  SingleFileSystemEnv env(Env::Default(), &fs);
  const std::string prefix = "ram://st_short_ok_read";
  Tensor large(DT_UINT8, TensorShape({(1 << 20) + 1}));
  large.flat<uint8_t>().setConstant(7);
  TF_ASSERT_OK(
      WriteSingleTensorBundleToEnv("st_short_ok_read", large, &env, prefix));
  fs.InterceptPathWithShortOkRead(DataFilename(prefix, 0, 1));

  BundleReader reader(&env, prefix);
  TF_ASSERT_OK(reader.status());
  Tensor val(DT_UINT8, TensorShape({(1 << 20) + 1}));
  const absl::Status status = reader.Lookup("key", &val);
  EXPECT_TRUE(absl::IsDataLoss(status)) << status;
  EXPECT_TRUE(absl::StrContains(status.message(), "Read 0 bytes instead of"))
      << status;
  const std::vector<RecordedRead> reads = fs.TakeReads();
  ASSERT_EQ(reads.size(), 1u);
  EXPECT_EQ(reads[0].offset, 0u);
  EXPECT_EQ(reads[0].size, (size_t{1} << 20) + 1);

  Tensor empty_val;
  const absl::Status empty_status = reader.Lookup("key", &empty_val);
  EXPECT_TRUE(absl::IsDataLoss(empty_status)) << empty_status;
  EXPECT_TRUE(
      absl::StrContains(empty_status.message(), "Read 0 bytes instead of"))
      << empty_status;
  EXPECT_EQ(empty_val.NumElements(), 0);
}

TEST(TensorBundleTest, BufferedReadRejectsShortOkRead) {
  InterceptingRamFileSystem fs;
  SingleFileSystemEnv env(Env::Default(), &fs);
  const std::string prefix = "ram://buffered_short_ok";
  Tensor val = Constant_2x3<float>(5.0f);
  TF_ASSERT_OK(
      WriteSingleTensorBundleToEnv("buffered_short_ok", val, &env, prefix));
  fs.InterceptPathWithShortOkRead(DataFilename(prefix, 0, 1));

  BundleReader reader(&env, prefix);
  TF_ASSERT_OK(reader.status());
  const absl::Status status = reader.Lookup("key", &val);
  EXPECT_TRUE(absl::IsDataLoss(status)) << status;
  EXPECT_TRUE(absl::StrContains(status.message(), "Read 0 bytes instead of"))
      << status;

  Tensor empty_val;
  const absl::Status empty_status = reader.Lookup("key", &empty_val);
  EXPECT_TRUE(absl::IsDataLoss(empty_status)) << empty_status;
  EXPECT_TRUE(
      absl::StrContains(empty_status.message(), "Read 0 bytes instead of"))
      << empty_status;
  EXPECT_EQ(empty_val.NumElements(), 0);
}

TEST(TensorBundleTest, MultiThreadedRestoreRejectsInvalidOffset) {
  struct Case {
    const char* name;
    int64_t offset;
  };
  const Case cases[] = {
      {"negative", -1},
      {"max", (std::numeric_limits<int64_t>::max)()},
      {"above_limit", (std::numeric_limits<int64_t>::max)() - 23},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    const std::string prefix =
        Prefix(absl::StrCat("mt_invalid_offset_", c.name));
    {
      BundleWriter writer(Env::Default(), prefix);
      TF_ASSERT_OK(writer.Add("key", Constant_2x3<float>(1.0f)));
      TF_ASSERT_OK(writer.Finish());
    }
    TF_ASSERT_OK(RewriteEntry(prefix, "key", [&](BundleEntryProto* entry) {
      entry->set_offset(c.offset);
    }));

    BundleReader reader(Env::Default(), prefix,
                        /*enable_multi_threading_for_testing=*/true);
    TF_ASSERT_OK(reader.status());
    Tensor val;
    const absl::Status status = reader.Lookup("key", &val);
    EXPECT_TRUE(absl::IsDataLoss(status)) << status;
    EXPECT_TRUE(absl::StrContains(status.message(), "Invalid offset"))
        << status;
    EXPECT_EQ(val.NumElements(), 0);
  }

  {
    const std::string name = "mt_max_valid_offset";
    const std::string prefix = absl::StrCat("ram://", name);
    InterceptingRamFileSystem fs;
    SingleFileSystemEnv env(Env::Default(), &fs);
    TF_ASSERT_OK(WriteSingleTensorBundleToEnv(name, Constant_2x3<float>(1.0f),
                                              &env, prefix));
    TF_ASSERT_OK(RewriteEntry(Prefix(name), "key", [](BundleEntryProto* entry) {
      entry->set_offset((std::numeric_limits<int64_t>::max)() - 24);
    }));
    std::string meta;
    TF_ASSERT_OK(
        ReadFileToString(Env::Default(), MetaFilename(Prefix(name)), &meta));
    TF_ASSERT_OK(WriteStringToFile(&env, MetaFilename(prefix), meta));
    fs.InterceptPath(DataFilename(prefix, 0, 1));

    BundleReader reader(&env, prefix,
                        /*enable_multi_threading_for_testing=*/true);
    TF_ASSERT_OK(reader.status());
    Tensor val;
    const absl::Status status = reader.Lookup("key", &val);
    EXPECT_TRUE(absl::IsOutOfRange(status)) << status;
    EXPECT_FALSE(fs.TakeReads().empty());
    EXPECT_EQ(val.NumElements(), 0);
  }
}

TEST(TensorBundleTest, MergeBundlesPartitionedSlicesSucceeds) {
  Env* env = Env::Default();
  const TensorShape full_shape({4, 3});
  const TensorSlice first_slice = TensorSlice::ParseOrDie("0,2:-");
  const TensorSlice second_slice = TensorSlice::ParseOrDie("2,2:-");
  const std::string prefix0 = Prefix("merge_slices_valid_0");
  const std::string prefix1 = Prefix("merge_slices_valid_1");
  const std::string merged = Prefix("merge_slices_valid_merged");

  {
    BundleWriter writer(env, prefix0);
    TF_ASSERT_OK(writer.AddSlice("part_var", full_shape, first_slice,
                                 Constant<float>(1.0f, TensorShape({2, 3}))));
    TF_ASSERT_OK(writer.Finish());
  }
  {
    BundleWriter writer(env, prefix1);
    TF_ASSERT_OK(writer.AddSlice("part_var", full_shape, second_slice,
                                 Constant<float>(2.0f, TensorShape({2, 3}))));
    TF_ASSERT_OK(writer.Finish());
  }

  TF_ASSERT_OK(MergeBundles(env, {prefix0, prefix1}, merged));

  BundleReader reader(env, merged);
  TF_ASSERT_OK(reader.status());
  std::vector<TensorSlice> slices;
  TF_ASSERT_OK(reader.LookupTensorSlices("part_var", &slices));
  ASSERT_EQ(slices.size(), 2u);
  const std::string a = slices[0].DebugString();
  const std::string b = slices[1].DebugString();
  const std::string first = first_slice.DebugString();
  const std::string second = second_slice.DebugString();
  EXPECT_TRUE((a == first && b == second) || (a == second && b == first));

  Tensor expected(DT_FLOAT, full_shape);
  auto flat = expected.flat<float>();
  for (int i = 0; i < 6; ++i) {
    flat(i) = 1.0f;
  }
  for (int i = 6; i < 12; ++i) {
    flat(i) = 2.0f;
  }
  Expect<float>(&reader, "part_var", expected);
}

TEST(TensorBundleTest, MergeBundlesRejectsInvalidShapes) {
  Env* env = Env::Default();
  struct ShapeCase {
    const char* name;
    std::function<void(TensorShapeProto*)> populate;
  };
  const ShapeCase cases[] = {
      {"negative_dim",
       [](TensorShapeProto* shape) {
         shape->Clear();
         shape->add_dim()->set_size(-1);
       }},
      {"rank_exceeds_limit",
       [](TensorShapeProto* shape) {
         shape->Clear();
         for (int i = 0; i <= TensorShape::MaxDimensions(); ++i) {
           shape->add_dim()->set_size(1);
         }
       }},
      {"element_count_exceeds_int64",
       [](TensorShapeProto* shape) {
         shape->Clear();
         shape->add_dim()->set_size(int64_t{1} << 40);
         shape->add_dim()->set_size(int64_t{1} << 40);
       }},
      {"zero_dim_with_excessive_product",
       [](TensorShapeProto* shape) {
         shape->Clear();
         shape->add_dim()->set_size(0);
         shape->add_dim()->set_size(int64_t{1} << 40);
         shape->add_dim()->set_size(int64_t{1} << 40);
       }},
  };

  for (const ShapeCase& c : cases) {
    SCOPED_TRACE(c.name);
    const std::string src =
        Prefix(absl::StrCat("merge_bad_shape_src_", c.name));
    const std::string dst =
        Prefix(absl::StrCat("merge_bad_shape_dst_", c.name));
    {
      BundleWriter writer(env, src);
      TF_ASSERT_OK(writer.Add("tensor", Constant_2x3<float>(1.0f)));
      TF_ASSERT_OK(writer.Finish());
    }
    TF_ASSERT_OK(RewriteEntry(src, "tensor", [&](BundleEntryProto* entry) {
      c.populate(entry->mutable_shape());
    }));

    const absl::Status status = MergeBundles(env, {src}, dst);
    EXPECT_TRUE(absl::IsInvalidArgument(status)) << status;
    EXPECT_TRUE(absl::StrContains(status.message(), "Invalid tensor shape"))
        << status;
    EXPECT_FALSE(env->FileExists(MetaFilename(dst)).ok());
  }

  // Also reject an invalid shape on a duplicate sliced metadata entry without
  // crashing when comparing against the existing entry.
  {
    const TensorShape full_shape({4});
    const std::string prefix0 = Prefix("merge_bad_sliced_shape_0");
    const std::string prefix1 = Prefix("merge_bad_sliced_shape_1");
    const std::string merged = Prefix("merge_bad_sliced_shape_merged");
    {
      BundleWriter writer(env, prefix0);
      TF_ASSERT_OK(writer.AddSlice("part_var", full_shape,
                                   TensorSlice::ParseOrDie("0,2"),
                                   test::AsTensor<float>({1.0f, 2.0f})));
      TF_ASSERT_OK(writer.Finish());
    }
    {
      BundleWriter writer(env, prefix1);
      TF_ASSERT_OK(writer.AddSlice("part_var", full_shape,
                                   TensorSlice::ParseOrDie("2,2"),
                                   test::AsTensor<float>({3.0f, 4.0f})));
      TF_ASSERT_OK(writer.Finish());
    }
    TF_ASSERT_OK(RewriteEntry(prefix1, "part_var", [](BundleEntryProto* entry) {
      entry->mutable_shape()->Clear();
      entry->mutable_shape()->add_dim()->set_size(-2);
    }));

    const absl::Status status = MergeBundles(env, {prefix0, prefix1}, merged);
    EXPECT_TRUE(absl::IsInvalidArgument(status)) << status;
    EXPECT_TRUE(absl::StrContains(status.message(), "Invalid tensor shape"))
        << status;
    EXPECT_FALSE(env->FileExists(MetaFilename(merged)).ok());
  }
}

TEST(TensorBundleTest, MergeBundlesRejectsConflictingSlicedDtype) {
  Env* env = Env::Default();
  const TensorShape full_shape({4});
  const std::string prefix0 = Prefix("merge_conflict_dtype_0");
  const std::string prefix1 = Prefix("merge_conflict_dtype_1");
  const std::string merged = Prefix("merge_conflict_dtype_merged");

  {
    BundleWriter writer(env, prefix0);
    TF_ASSERT_OK(writer.AddSlice("part_var", full_shape,
                                 TensorSlice::ParseOrDie("0,2"),
                                 test::AsTensor<float>({1.0f, 2.0f})));
    TF_ASSERT_OK(writer.Finish());
  }
  {
    BundleWriter writer(env, prefix1);
    TF_ASSERT_OK(writer.AddSlice("part_var", full_shape,
                                 TensorSlice::ParseOrDie("2,2"),
                                 test::AsTensor<int32_t>({3, 4})));
    TF_ASSERT_OK(writer.Finish());
  }

  const absl::Status status = MergeBundles(env, {prefix0, prefix1}, merged);
  EXPECT_TRUE(absl::IsInvalidArgument(status)) << status;
  EXPECT_TRUE(absl::StrContains(status.message(), "Conflicting dtype"))
      << status;
  EXPECT_FALSE(env->FileExists(MetaFilename(merged)).ok());
}

TEST(TensorBundleTest, MergeBundlesRejectsConflictingSlicedShape) {
  Env* env = Env::Default();
  const std::string prefix0 = Prefix("merge_conflict_shape_0");
  const std::string prefix1 = Prefix("merge_conflict_shape_1");
  const std::string merged = Prefix("merge_conflict_shape_merged");

  {
    BundleWriter writer(env, prefix0);
    TF_ASSERT_OK(writer.AddSlice("part_var", TensorShape({4}),
                                 TensorSlice::ParseOrDie("0,2"),
                                 test::AsTensor<float>({1.0f, 2.0f})));
    TF_ASSERT_OK(writer.Finish());
  }
  {
    BundleWriter writer(env, prefix1);
    TF_ASSERT_OK(writer.AddSlice("part_var", TensorShape({6}),
                                 TensorSlice::ParseOrDie("2,2"),
                                 test::AsTensor<float>({3.0f, 4.0f})));
    TF_ASSERT_OK(writer.Finish());
  }

  const absl::Status status = MergeBundles(env, {prefix0, prefix1}, merged);
  EXPECT_TRUE(absl::IsInvalidArgument(status)) << status;
  EXPECT_TRUE(absl::StrContains(status.message(), "Conflicting shape"))
      << status;
  EXPECT_FALSE(env->FileExists(MetaFilename(merged)).ok());
}

TEST(TensorBundleTest, MergeBundlesPropagatesMetadataIteratorError) {
  Env* env = Env::Default();
  const std::string src = Prefix("merge_iter_error_src");
  const std::string dst = Prefix("merge_iter_error_dst");
  {
    BundleWriter writer(env, src);
    TF_ASSERT_OK(writer.Add("a", Constant<float>(1.0f, {1})));
    TF_ASSERT_OK(writer.Add("b", Constant<float>(2.0f, {1})));
    TF_ASSERT_OK(writer.Finish());
  }

  // Rewrite the .index table with explicit block flushes so the header, "a",
  // and "b" each occupy their own data block, and record the start offset of
  // the last data block so only that block's checksum fails mid-iteration.
  const std::string src_meta = MetaFilename(src);
  const std::string tmp_meta = absl::StrCat(src_meta, ".tmp");
  uint64_t last_block_offset = 0;
  {
    uint64_t file_size = 0;
    TF_ASSERT_OK(env->GetFileSize(src_meta, &file_size));
    std::unique_ptr<RandomAccessFile> in_file;
    TF_ASSERT_OK(env->NewRandomAccessFile(src_meta, &in_file));
    table::Table* table = nullptr;
    TF_ASSERT_OK(
        table::Table::Open(table::Options(), in_file.get(), file_size, &table));
    std::unique_ptr<table::Table> table_deleter(table);
    std::unique_ptr<table::Iterator> iter(table->NewIterator());

    std::unique_ptr<WritableFile> out_file;
    TF_ASSERT_OK(env->NewWritableFile(tmp_meta, &out_file));
    table::TableBuilder builder(table::Options(), out_file.get());
    int block_count = 0;
    for (iter->SeekToFirst(); iter->Valid(); iter->Next()) {
      last_block_offset = builder.FileSize();
      builder.Add(iter->key(), iter->value());
      builder.Flush();
      ++block_count;
    }
    TF_ASSERT_OK(builder.Finish());
    TF_ASSERT_OK(out_file->Close());
    ASSERT_GE(block_count, 3);
  }
  TF_ASSERT_OK(env->RenameFile(tmp_meta, src_meta));

  std::string index_bytes;
  TF_ASSERT_OK(ReadFileToString(env, src_meta, &index_bytes));
  ASSERT_GT(last_block_offset, 0u);
  ASSERT_LT(last_block_offset, index_bytes.size());
  index_bytes[last_block_offset] ^= 0xff;
  TF_ASSERT_OK(WriteStringToFile(env, src_meta, index_bytes));

  const absl::Status status = MergeBundles(env, {src}, dst);
  EXPECT_TRUE(absl::IsDataLoss(status)) << status;
  EXPECT_TRUE(absl::StrContains(status.message(), "checksum")) << status;
  EXPECT_TRUE(env->FileExists(src_meta).ok());
  EXPECT_FALSE(env->FileExists(MetaFilename(dst)).ok());
}

absl::Status CreateFile(Env* env, const std::string& fname) {
  std::unique_ptr<WritableFile> file;
  TF_RETURN_IF_ERROR(env->NewWritableFile(fname, &file));
  return file->Close();
}

TEST(BundleCacheTest, SameFile) {
  Env* env = Env::Default();
  BundleCache cache(env);
  const std::string fname = Prefix("foo");
  TF_EXPECT_OK(CreateFile(env, fname));

  RandomAccessFile* f1;
  RandomAccessFile* f2;
  TF_EXPECT_OK(cache.GetFile(fname, &f1));
  TF_EXPECT_OK(cache.GetFile(fname, &f2));
  EXPECT_EQ(f1, f2);
}

TEST(BundleCacheTest, DifferentFiles) {
  Env* env = Env::Default();
  BundleCache cache(env);
  const std::string fname1 = Prefix("foo");
  const std::string fname2 = Prefix("bar");
  TF_EXPECT_OK(CreateFile(env, fname1));
  TF_EXPECT_OK(CreateFile(env, fname2));

  RandomAccessFile* f1;
  RandomAccessFile* f2;
  TF_EXPECT_OK(cache.GetFile(fname1, &f1));
  TF_EXPECT_OK(cache.GetFile(fname2, &f2));
  EXPECT_NE(f1, f2);
}

TEST(BundleCacheTest, OpenError) {
  Env* env = Env::Default();
  BundleCache cache(env);
  const std::string fname = Prefix("no_such_file");

  RandomAccessFile* f;
  absl::Status s = cache.GetFile(fname, &f);
  EXPECT_TRUE(absl::IsNotFound(s)) << s;
}

TEST(BundleCacheTest, ConcurrentGetFile) {
  // Have several threads attempt to open files. They should get same files
  // back.
  Env* env = Env::Default();
  BundleCache cache(env);
  const std::string fname = Prefix("foo");
  TF_EXPECT_OK(CreateFile(env, fname));

  constexpr int n = 10;
  RandomAccessFile* files[n];
  {
    thread::ThreadPool threads(Env::Default(), "concurrent_reads", n);
    for (int i = 0; i < n; i++) {
      threads.Schedule(
          [&, i] { TF_EXPECT_OK(cache.GetFile(fname, &files[i])); });
    }
  }
  for (int i = 0; i < n; i++) {
    EXPECT_EQ(files[i], files[0]);
  }
}

class TensorBundleAlignmentTest : public ::testing::Test {
 protected:
  template <typename T>
  void ExpectAlignment(BundleReader* reader, const std::string& key,
                       int alignment) {
    BundleEntryProto full_tensor_entry;
    TF_ASSERT_OK(reader->GetBundleEntryProto(key, &full_tensor_entry));
    EXPECT_EQ(0, full_tensor_entry.offset() % alignment);
  }
};

TEST_F(TensorBundleAlignmentTest, AlignmentTest) {
  {
    BundleWriter::Options opts;
    opts.data_alignment = 42;
    BundleWriter writer(Env::Default(), Prefix("foo"), opts);
    TF_EXPECT_OK(writer.Add("foo_003", Constant_2x3<float>(3)));
    TF_EXPECT_OK(writer.Add("foo_000", Constant_2x3<float>(0)));
    TF_EXPECT_OK(writer.Add("foo_002", Constant_2x3<float>(2)));
    TF_EXPECT_OK(writer.Add("foo_001", Constant_2x3<float>(1)));
    TF_ASSERT_OK(writer.Finish());
  }
  {
    BundleReader reader(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(reader.status());
    EXPECT_EQ(
        AllTensorKeys(&reader),
        std::vector<std::string>({"foo_000", "foo_001", "foo_002", "foo_003"}));
    Expect<float>(&reader, "foo_000", Constant_2x3<float>(0));
    Expect<float>(&reader, "foo_001", Constant_2x3<float>(1));
    Expect<float>(&reader, "foo_002", Constant_2x3<float>(2));
    Expect<float>(&reader, "foo_003", Constant_2x3<float>(3));
  }
  {
    BundleReader reader(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(reader.status());
    ExpectNext<float>(&reader, Constant_2x3<float>(0));
    ExpectNext<float>(&reader, Constant_2x3<float>(1));
    ExpectNext<float>(&reader, Constant_2x3<float>(2));
    ExpectNext<float>(&reader, Constant_2x3<float>(3));
    EXPECT_TRUE(reader.Valid());
    reader.Next();
    EXPECT_FALSE(reader.Valid());
  }
  {
    BundleReader reader(Env::Default(), Prefix("foo"));
    TF_ASSERT_OK(reader.status());
    ExpectAlignment<float>(&reader, "foo_000", 42);
    ExpectAlignment<float>(&reader, "foo_001", 42);
    ExpectAlignment<float>(&reader, "foo_002", 42);
    ExpectAlignment<float>(&reader, "foo_003", 42);
  }
}

static void BM_BundleAlignment(::testing::benchmark::State& state) {
  {
    const int alignment = state.range(0);
    const int tensor_size = state.range(1);
    BundleWriter::Options opts;
    opts.data_alignment = alignment;
    BundleWriter writer(Env::Default(), Prefix("foo"), opts);
    TF_CHECK_OK(writer.Add("small", Constant(true, TensorShape({1}))));
    TF_CHECK_OK(writer.Add("big", Constant(32.1, TensorShape({tensor_size}))));
    TF_CHECK_OK(writer.Finish());
  }
  BundleReader reader(Env::Default(), Prefix("foo"));
  TF_CHECK_OK(reader.status());
  for (auto s : state) {
    Tensor t;
    TF_CHECK_OK(reader.Lookup("big", &t));
  }
}

BENCHMARK(BM_BundleAlignment)->ArgPair(1, 512);
BENCHMARK(BM_BundleAlignment)->ArgPair(1, 4096);
BENCHMARK(BM_BundleAlignment)->ArgPair(1, 1048576);
BENCHMARK(BM_BundleAlignment)->ArgPair(4096, 512);
BENCHMARK(BM_BundleAlignment)->ArgPair(4096, 4096);
BENCHMARK(BM_BundleAlignment)->ArgPair(4096, 1048576);

static void BM_BundleWriterSmallTensor(::testing::benchmark::State& state) {
  const int64_t bytes = state.range(0);
  Tensor t = Constant(static_cast<int8_t>('a'), TensorShape{bytes});
  BundleWriter writer(Env::Default(), Prefix("foo"));
  int suffix = 0;
  for (auto s : state) {
    TF_CHECK_OK(writer.Add(absl::StrCat("small", suffix++), t));
  }
}

BENCHMARK(BM_BundleWriterSmallTensor)->Range(1, 1 << 20);

static void BM_BundleWriterLargeTensor(::testing::benchmark::State& state) {
  const int mb = state.range(0);
  const int64_t bytes = static_cast<int64_t>(mb) * (1 << 20);
  Tensor t = Constant(static_cast<int8_t>('a'), TensorShape{bytes});
  for (auto s : state) {
    BundleWriter writer(Env::Default(), Prefix("foo"));
    TF_CHECK_OK(writer.Add("big", t));
  }
}

BENCHMARK(BM_BundleWriterLargeTensor)->Arg(1 << 10);
BENCHMARK(BM_BundleWriterLargeTensor)->Arg(4 << 10);

}  // namespace tensorflow
