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

// Tests that BundleReader reads the stored slices of a partitioned tensor
// concurrently. Unlike tensor_bundle_test, this test runs under
// ThreadSanitizer.

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/tsl/platform/ram_file_system.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_slice.h"
#include "tensorflow/core/framework/tensor_testutil.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/env.h"
#include "tensorflow/core/platform/file_system.h"
#include "tensorflow/core/platform/path.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/util/tensor_bundle/naming.h"
#include "tensorflow/core/util/tensor_bundle/tensor_bundle.h"

namespace tensorflow {
namespace {

constexpr char kScheme[] = "slowram";

// Counts the reads that are in progress at the same time.
class ReadTracker {
 public:
  void Begin() {
    absl::MutexLock lock(mu_);
    ++in_flight_;
    max_in_flight_ = std::max(max_in_flight_, in_flight_);
  }
  void End() {
    absl::MutexLock lock(mu_);
    --in_flight_;
  }
  int max_in_flight() {
    absl::MutexLock lock(mu_);
    return max_in_flight_;
  }
  void Reset() {
    absl::MutexLock lock(mu_);
    in_flight_ = 0;
    max_in_flight_ = 0;
  }

 private:
  absl::Mutex mu_;
  int in_flight_ ABSL_GUARDED_BY(mu_) = 0;
  int max_in_flight_ ABSL_GUARDED_BY(mu_) = 0;
};

ReadTracker& Tracker() {
  static ReadTracker* tracker = new ReadTracker();
  return *tracker;
}

// Reads from another file slowly, so concurrent reads overlap.
class SlowRandomAccessFile : public RandomAccessFile {
 public:
  explicit SlowRandomAccessFile(std::unique_ptr<RandomAccessFile> file)
      : file_(std::move(file)) {}

  absl::Status Read(uint64_t offset, absl::string_view& result,
                    absl::Span<char> scratch) const override {
    Tracker().Begin();
    Env::Default()->SleepForMicroseconds(20000);
    absl::Status status = file_->Read(offset, result, scratch);
    Tracker().End();
    return status;
  }

 private:
  std::unique_ptr<RandomAccessFile> file_;
};

// An in-memory file system whose files are read slowly.
class SlowRamFileSystem : public tsl::RamFileSystem {
 public:
  SlowRamFileSystem() : RamFileSystem(absl::StrCat(kScheme, "://")) {}

  absl::Status NewRandomAccessFile(
      const std::string& fname,
      std::unique_ptr<RandomAccessFile>* result) override {
    std::unique_ptr<RandomAccessFile> file;
    TF_RETURN_IF_ERROR(RamFileSystem::NewRandomAccessFile(fname, &file));
    *result = std::make_unique<SlowRandomAccessFile>(std::move(file));
    return absl::OkStatus();
  }
};

// Writes "full" as slices of "rows_per_slice" rows, spread round-robin over
// "num_shards" bundles that are merged into "prefix", then copies the merged
// bundle's files to "copy_prefix".
void WriteRowSlicesAndCopy(const std::string& prefix,
                           const std::string& copy_prefix, const Tensor& full,
                           int64_t rows_per_slice, int num_shards) {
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
    TF_ASSERT_OK(writers[shard]->AddSlice("t", full.shape(), slice,
                                          full.Slice(start, start + length)));
    shard = (shard + 1) % num_shards;
  }
  for (auto& writer : writers) TF_ASSERT_OK(writer->Finish());
  TF_ASSERT_OK(MergeBundles(Env::Default(), shard_prefixes, prefix));

  std::vector<std::pair<std::string, std::string>> files = {
      {MetaFilename(prefix), MetaFilename(copy_prefix)}};
  for (int i = 0; i < num_shards; ++i) {
    files.emplace_back(DataFilename(prefix, i, num_shards),
                       DataFilename(copy_prefix, i, num_shards));
  }
  for (const auto& [from, to] : files) {
    std::string contents;
    TF_ASSERT_OK(ReadFileToString(Env::Default(), from, &contents));
    TF_ASSERT_OK(WriteStringToFile(Env::Default(), to, contents));
  }
}

class ParallelSliceReadTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    TF_CHECK_OK(Env::Default()->RegisterFileSystem(
        kScheme, []() -> FileSystem* { return new SlowRamFileSystem(); }));
  }
  void SetUp() override { Tracker().Reset(); }
};

TEST_F(ParallelSliceReadTest, ReadsStoredSlicesConcurrently) {
  const TensorShape full_shape({32, 3});
  Tensor full(DT_FLOAT, full_shape);
  test::FillIota<float>(&full, 0.0f);
  WriteRowSlicesAndCopy(io::JoinPath(testing::TmpDir(), "concurrent"),
                        absl::StrCat(kScheme, "://concurrent"), full,
                        /*rows_per_slice=*/4, /*num_shards=*/4);

  BundleReader reader(Env::Default(), absl::StrCat(kScheme, "://concurrent"));
  TF_ASSERT_OK(reader.status());
  Tracker().Reset();
  Tensor val(DT_FLOAT, full_shape);
  TF_ASSERT_OK(reader.Lookup("t", &val));

  test::ExpectTensorEqual<float>(val, full);
  EXPECT_GT(Tracker().max_in_flight(), 1);
}

TEST_F(ParallelSliceReadTest, CopiesStoredSlicesConcurrently) {
  const TensorShape full_shape({32, 3});
  Tensor full(DT_FLOAT, full_shape);
  test::FillIota<float>(&full, 0.0f);
  WriteRowSlicesAndCopy(io::JoinPath(testing::TmpDir(), "columns"),
                        absl::StrCat(kScheme, "://columns"), full,
                        /*rows_per_slice=*/4, /*num_shards=*/4);

  BundleReader reader(Env::Default(), absl::StrCat(kScheme, "://columns"));
  TF_ASSERT_OK(reader.status());
  Tracker().Reset();
  // Columns 1 and 2: every stored slice is read into a scratch tensor and
  // copied.
  Tensor cols(DT_FLOAT, TensorShape({32, 2}));
  TF_ASSERT_OK(
      reader.LookupSlice("t", TensorSlice::ParseOrDie("-:1,2"), &cols));

  Tensor expected(DT_FLOAT, TensorShape({32, 2}));
  test::FillFn<float>(&expected, [](int i) -> float {
    // Element i is at [i / 2, 1 + i % 2] in "full".
    return (i / 2) * 3 + 1 + i % 2;
  });
  test::ExpectTensorEqual<float>(cols, expected);
  EXPECT_GT(Tracker().max_in_flight(), 1);
}

}  // namespace
}  // namespace tensorflow
