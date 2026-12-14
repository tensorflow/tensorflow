/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/backends/core/autotuner/directory_store.h"

#include <fstream>
#include <ios>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/barrier.h"
#include "xla/autotune_cache.pb.h"
#include "xla/backends/core/autotuner/autotuner_cache_interface.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/testing/temporary_directory.h"
#include "tsl/platform/path.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;

autotuner::AutotuneEntry MakeEntry(std::string device,
                                   std::string explicit_version,
                                   std::string hlo_fingerprint,
                                   std::string codegen_version,
                                   std::string codegen_options_fingerprint,
                                   autotuner::Backend backend) {
  autotuner::AutotuneEntry entry;
  entry.mutable_key()->mutable_target()->set_device(device);
  entry.mutable_key()->mutable_target()->set_explicit_version(explicit_version);
  entry.mutable_key()->mutable_target()->set_hlo_fingerprint(hlo_fingerprint);
  entry.mutable_key()->mutable_environment()->set_codegen_version(
      codegen_version);
  entry.mutable_key()->mutable_environment()->set_codegen_options_fingerprint(
      codegen_options_fingerprint);
  entry.mutable_value()->mutable_optimal_config()->set_backend(backend);
  return entry;
}

autotuner::AutotuneTargetKey MakeTargetKey(std::string device,
                                           std::string explicit_version,
                                           std::string hlo_fingerprint) {
  autotuner::AutotuneTargetKey target_key;
  target_key.set_device(std::move(device));
  target_key.set_explicit_version(std::move(explicit_version));
  target_key.set_hlo_fingerprint(std::move(hlo_fingerprint));
  return target_key;
}

class DirectoryStoreTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(
        auto temp,
        tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
    temp_dir_ =
        std::make_unique<tsl::testing::TemporaryDirectory>(std::move(temp));
    cache_dir_ = temp_dir_->path();
  }

  void TearDown() override { temp_dir_.reset(); }

  std::unique_ptr<tsl::testing::TemporaryDirectory> temp_dir_;
  std::string cache_dir_;
};

TEST_F(DirectoryStoreTest, FileRoundTrip) {
  DirectoryStore store(cache_dir_, CacheMode::kReadWrite);

  autotuner::AutotuneTargetKey target_key;
  target_key.set_device("gpu");
  target_key.set_explicit_version("v1.0");
  target_key.set_hlo_fingerprint("fp1");

  // Read empty.
  ASSERT_OK_AND_ASSIGN(std::vector<autotuner::AutotuneEntry> entries1,
                       store.Read(target_key));
  EXPECT_THAT(entries1, SizeIs(0));

  // Write and Read.
  autotuner::AutotuneEntry entry1 = MakeEntry(
      "gpu", "v1.0", "fp1", "cg1", "opt1", autotuner::Backend::TRITON);
  EXPECT_OK(store.Write(entry1));

  ASSERT_OK_AND_ASSIGN(std::vector<autotuner::AutotuneEntry> entries2,
                       store.Read(target_key));
  ASSERT_THAT(entries2, SizeIs(1));
  EXPECT_EQ(entries2[0].value().optimal_config().backend(),
            autotuner::Backend::TRITON);
}

TEST_F(DirectoryStoreTest, EmptyExplicitVersionLayout) {
  DirectoryStore store(cache_dir_, CacheMode::kReadWrite);

  autotuner::AutotuneTargetKey target_key;
  target_key.set_device("gpu");
  target_key.set_explicit_version("");  // empty
  target_key.set_hlo_fingerprint("fp1");

  autotuner::AutotuneEntry entry1 =
      MakeEntry("gpu", "", "fp1", "cg1", "opt1", autotuner::Backend::TRITON);
  EXPECT_OK(store.Write(entry1));
  store.Flush();

  EXPECT_OK(
      tsl::Env::Default()->FileExists(cache_dir_ + "/gpu/autotuner_cache.pb"));
  ASSERT_OK_AND_ASSIGN(std::vector<autotuner::AutotuneEntry> entries,
                       store.Read(target_key));
  ASSERT_THAT(entries, SizeIs(1));
}

TEST_F(DirectoryStoreTest, ReadAllReturnsUnimplemented) {
  DirectoryStore store(cache_dir_, CacheMode::kReadWrite);
  EXPECT_THAT(store.ReadAll(), StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(DirectoryStoreTest, PersistenceAcrossInstances) {
  {
    DirectoryStore store1(cache_dir_, CacheMode::kReadWrite);
    EXPECT_OK(store1.Write(MakeEntry("gpu", "v1.0", "fp1", "cg1", "opt1",
                                     autotuner::Backend::TRITON)));
    EXPECT_OK(store1.Write(MakeEntry("gpu", "v1.0", "fp2", "cg1", "opt1",
                                     autotuner::Backend::CUBLASLT)));
  }

  // Create fresh instance pointing to the same folder.
  DirectoryStore store2(cache_dir_, CacheMode::kReadOnly);
  ASSERT_OK_AND_ASSIGN(std::vector<autotuner::AutotuneEntry> entries1,
                       store2.Read(MakeTargetKey("gpu", "v1.0", "fp1")));
  ASSERT_THAT(entries1, SizeIs(1));
  EXPECT_EQ(entries1[0].value().optimal_config().backend(),
            autotuner::Backend::TRITON);

  ASSERT_OK_AND_ASSIGN(std::vector<autotuner::AutotuneEntry> entries2,
                       store2.Read(MakeTargetKey("gpu", "v1.0", "fp2")));
  ASSERT_THAT(entries2, SizeIs(1));
  EXPECT_EQ(entries2[0].value().optimal_config().backend(),
            autotuner::Backend::CUBLASLT);
}

TEST_F(DirectoryStoreTest,
       PreservesDifferentEnvironmentsAndOverwritesSameSlot) {
  {
    DirectoryStore store(cache_dir_, CacheMode::kReadWrite);
    EXPECT_OK(store.Write(MakeEntry("gpu", "v1.0", "fp1", "cg1", "opt1",
                                    autotuner::Backend::TRITON)));
    EXPECT_OK(store.Write(MakeEntry("gpu", "v1.0", "fp1", "cg2", "opt2",
                                    autotuner::Backend::CUBLASLT)));
    EXPECT_OK(store.Write(MakeEntry("gpu", "v1.0", "fp1", "cg1", "opt1",
                                    autotuner::Backend::CUDNN)));
  }

  DirectoryStore reader(cache_dir_, CacheMode::kReadOnly);
  ASSERT_OK_AND_ASSIGN(std::vector<autotuner::AutotuneEntry> entries,
                       reader.Read(MakeTargetKey("gpu", "v1.0", "fp1")));
  ASSERT_THAT(entries, SizeIs(2));
  EXPECT_THAT((std::vector<std::pair<std::string, autotuner::Backend>>{
                  {entries[0].key().environment().codegen_version(),
                   entries[0].value().optimal_config().backend()},
                  {entries[1].key().environment().codegen_version(),
                   entries[1].value().optimal_config().backend()}}),
              UnorderedElementsAre(
                  std::make_pair("cg1", autotuner::Backend::CUDNN),
                  std::make_pair("cg2", autotuner::Backend::CUBLASLT)));
}

TEST_F(DirectoryStoreTest, ReadOnlyWriteIsIgnored) {
  {
    DirectoryStore store(cache_dir_, CacheMode::kReadOnly);
    autotuner::AutotuneEntry entry = MakeEntry(
        "gpu", "v1.0", "fp1", "cg1", "opt1", autotuner::Backend::TRITON);
    EXPECT_OK(store.Write(entry));
  }

  // Verify it was not written to disk.
  DirectoryStore store_rw(cache_dir_, CacheMode::kReadWrite);
  autotuner::AutotuneTargetKey target_key;
  target_key.set_device("gpu");
  target_key.set_explicit_version("v1.0");
  target_key.set_hlo_fingerprint("fp1");

  ASSERT_OK_AND_ASSIGN(std::vector<autotuner::AutotuneEntry> entries,
                       store_rw.Read(target_key));
  EXPECT_THAT(entries, SizeIs(0));
}

TEST_F(DirectoryStoreTest, ReadInvalidProtoReturnsEmpty) {
  {
    DirectoryStore store(cache_dir_, CacheMode::kReadWrite);
    EXPECT_OK(store.Write(MakeEntry("gpu", "v1.0", "fp1", "cg1", "opt1",
                                    autotuner::Backend::TRITON)));
  }

  // Overwrite the file with invalid content.
  // The file path should be <cache_dir_>/gpu/v1.0/autotuner_cache.pb
  std::string file_path = cache_dir_ + "/gpu/v1.0/autotuner_cache.pb";

  std::ofstream ofs(file_path, std::ios::trunc);
  ofs << "invalid garbage proto content";
  ofs.close();

  DirectoryStore reader(cache_dir_, CacheMode::kReadOnly);
  ASSERT_OK_AND_ASSIGN(std::vector<autotuner::AutotuneEntry> entries,
                       reader.Read(MakeTargetKey("gpu", "v1.0", "fp1")));
  EXPECT_THAT(entries, SizeIs(0));
}

TEST_F(DirectoryStoreTest, NoTemporaryFilesLeftBehind) {
  DirectoryStore store(cache_dir_, CacheMode::kReadWrite);
  autotuner::AutotuneEntry entry = MakeEntry(
      "gpu", "v1.0", "fp1", "cg1", "opt1", autotuner::Backend::TRITON);
  EXPECT_OK(store.Write(entry));
  store.Flush();

  std::vector<std::string> children;
  ASSERT_OK(
      tsl::Env::Default()->GetChildren(cache_dir_ + "/gpu/v1.0", &children));
  EXPECT_THAT(children, testing::ElementsAre("autotuner_cache.pb"));
}

TEST_F(DirectoryStoreTest, WriteToInvalidPathIsNonFatal) {
  // Create a file at a path where a directory is expected so that directory
  // creation fails.
  std::string blocking_file = cache_dir_ + "/blocked_dir";
  std::ofstream ofs(blocking_file);
  ofs << "blocking file";
  ofs.close();

  // Try to use a cache dir underneath the regular file.
  DirectoryStore store(blocking_file + "/subpath", CacheMode::kReadWrite);
  autotuner::AutotuneEntry entry = MakeEntry(
      "gpu", "v1.0", "fp1", "cg1", "opt1", autotuner::Backend::TRITON);
  // Write should be non-fatal (log warning and return OK).
  EXPECT_OK(store.Write(entry));
  store.Flush();
}

TEST_F(DirectoryStoreTest, WarmReadPerformsZeroDiskWrites) {
  std::string scope_dir = tsl::io::JoinPath(cache_dir_, "gpu", "v1.0");
  ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(scope_dir));
  std::string cache_path = tsl::io::JoinPath(scope_dir, "autotuner_cache.pb");

  autotuner::AutotuneCache sentinel_cache;
  sentinel_cache.set_device_scope("sentinel_untouched");
  sentinel_cache.set_explicit_version_scope("v1.0");
  *sentinel_cache.add_entries() = MakeEntry("gpu", "v1.0", "fp1", "cg1", "opt1",
                                            autotuner::Backend::TRITON);
  std::string initial_bytes;
  ASSERT_TRUE(sentinel_cache.SerializeToString(&initial_bytes));
  ASSERT_OK(
      tsl::WriteStringToFile(tsl::Env::Default(), cache_path, initial_bytes));

  {
    DirectoryStore store(cache_dir_, CacheMode::kReadWrite);
    EXPECT_THAT(store.Read(MakeTargetKey("gpu", "v1.0", "fp1")),
                IsOkAndHolds(SizeIs(1)));
  }

  std::string after_bytes;
  ASSERT_OK(
      tsl::ReadFileToString(tsl::Env::Default(), cache_path, &after_bytes));
  EXPECT_EQ(after_bytes, initial_bytes);
}

TEST_F(DirectoryStoreTest, MultiWriterMergePreservesExistingEntries) {
  DirectoryStore rw1(cache_dir_, CacheMode::kReadWrite);
  DirectoryStore rw2(cache_dir_, CacheMode::kReadWrite);
  DirectoryStore wo(cache_dir_, CacheMode::kWriteOnly);

  EXPECT_OK(rw1.Write(MakeEntry("gpu", "v1.0", "fp1", "cg1", "opt1",
                                autotuner::Backend::TRITON)));
  EXPECT_OK(rw1.Write(MakeEntry("gpu", "v1.0", "fp_shared", "cg1", "opt1",
                                autotuner::Backend::TRITON)));
  rw1.Flush();

  EXPECT_OK(rw2.Write(MakeEntry("gpu", "v1.0", "fp2", "cg1", "opt1",
                                autotuner::Backend::CUBLASLT)));
  EXPECT_OK(rw2.Write(MakeEntry("gpu", "v1.0", "fp_shared", "cg2", "opt1",
                                autotuner::Backend::CUDNN)));
  rw2.Flush();

  EXPECT_OK(wo.Write(MakeEntry("gpu", "v1.0", "fp3", "cg1", "opt1",
                               autotuner::Backend::TRITON)));
  wo.Flush();

  DirectoryStore reader(cache_dir_, CacheMode::kReadOnly);
  EXPECT_THAT(reader.Read(MakeTargetKey("gpu", "v1.0", "fp1")),
              IsOkAndHolds(SizeIs(1)));
  EXPECT_THAT(reader.Read(MakeTargetKey("gpu", "v1.0", "fp2")),
              IsOkAndHolds(SizeIs(1)));
  EXPECT_THAT(reader.Read(MakeTargetKey("gpu", "v1.0", "fp3")),
              IsOkAndHolds(SizeIs(1)));
  EXPECT_THAT(reader.Read(MakeTargetKey("gpu", "v1.0", "fp_shared")),
              IsOkAndHolds(SizeIs(2)));
}

TEST_F(DirectoryStoreTest, WriteBeforeFirstReadOverridesDiskEntry) {
  {
    DirectoryStore initial(cache_dir_, CacheMode::kReadWrite);
    EXPECT_OK(initial.Write(MakeEntry("gpu", "v1.0", "fp_override", "cg1",
                                      "opt1", autotuner::Backend::TRITON)));
    EXPECT_OK(initial.Write(MakeEntry("gpu", "v1.0", "fp_disk", "cg1", "opt1",
                                      autotuner::Backend::TRITON)));
  }

  DirectoryStore store(cache_dir_, CacheMode::kReadAppend);
  EXPECT_OK(store.Write(MakeEntry("gpu", "v1.0", "fp_override", "cg1", "opt1",
                                  autotuner::Backend::CUBLASLT)));

  ASSERT_OK_AND_ASSIGN(std::vector<autotuner::AutotuneEntry> override_entries,
                       store.Read(MakeTargetKey("gpu", "v1.0", "fp_override")));
  ASSERT_THAT(override_entries, SizeIs(1));
  EXPECT_EQ(override_entries[0].value().optimal_config().backend(),
            autotuner::Backend::CUBLASLT);
  EXPECT_THAT(store.Read(MakeTargetKey("gpu", "v1.0", "fp_disk")),
              IsOkAndHolds(SizeIs(1)));
}

TEST_F(DirectoryStoreTest, FlushKeepsConcurrentUpdateOfPreviouslyReadEntry) {
  {
    DirectoryStore initial(cache_dir_, CacheMode::kReadWrite);
    EXPECT_OK(initial.Write(MakeEntry("gpu", "v1.0", "fp_read", "cg1", "opt1",
                                      autotuner::Backend::TRITON)));
  }

  DirectoryStore store(cache_dir_, CacheMode::kReadWrite);
  EXPECT_THAT(store.Read(MakeTargetKey("gpu", "v1.0", "fp_read")),
              IsOkAndHolds(SizeIs(1)));

  {
    DirectoryStore concurrent(cache_dir_, CacheMode::kReadWrite);
    EXPECT_OK(
        concurrent.Write(MakeEntry("gpu", "v1.0", "fp_read", "cg1", "opt1",
                                   autotuner::Backend::CUBLASLT)));
  }

  EXPECT_OK(store.Write(MakeEntry("gpu", "v1.0", "fp_written", "cg1", "opt1",
                                  autotuner::Backend::TRITON)));
  store.Flush();

  DirectoryStore reader(cache_dir_, CacheMode::kReadOnly);
  ASSERT_OK_AND_ASSIGN(std::vector<autotuner::AutotuneEntry> read_entries,
                       reader.Read(MakeTargetKey("gpu", "v1.0", "fp_read")));
  ASSERT_THAT(read_entries, SizeIs(1));
  EXPECT_EQ(read_entries[0].value().optimal_config().backend(),
            autotuner::Backend::CUBLASLT);
  EXPECT_THAT(reader.Read(MakeTargetKey("gpu", "v1.0", "fp_written")),
              IsOkAndHolds(SizeIs(1)));
}

TEST_F(DirectoryStoreTest, IgnoresEntriesFromOtherScopes) {
  std::string scope_dir = tsl::io::JoinPath(cache_dir_, "gpu", "v1.0");
  ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(scope_dir));
  std::string cache_path = tsl::io::JoinPath(scope_dir, "autotuner_cache.pb");

  autotuner::AutotuneCache cache;
  *cache.add_entries() = MakeEntry("gpu", "v1.0", "fp1", "cg1", "opt1",
                                   autotuner::Backend::TRITON);
  *cache.add_entries() = MakeEntry("other_gpu", "v1.0", "fp1", "cg1", "opt1",
                                   autotuner::Backend::CUBLASLT);
  *cache.add_entries() =
      MakeEntry("gpu", "v2.0", "fp1", "cg1", "opt1", autotuner::Backend::CUDNN);
  std::string bytes;
  ASSERT_TRUE(cache.SerializeToString(&bytes));
  ASSERT_OK(tsl::WriteStringToFile(tsl::Env::Default(), cache_path, bytes));

  DirectoryStore reader(cache_dir_, CacheMode::kReadOnly);
  ASSERT_OK_AND_ASSIGN(std::vector<autotuner::AutotuneEntry> entries,
                       reader.Read(MakeTargetKey("gpu", "v1.0", "fp1")));
  ASSERT_THAT(entries, SizeIs(1));
  EXPECT_EQ(entries[0].value().optimal_config().backend(),
            autotuner::Backend::TRITON);
}

TEST_F(DirectoryStoreTest, ConcurrentFlushesAcrossInstancesPreserveAllEntries) {
  constexpr int kNumThreads = 16;
  constexpr int kNumRounds = 10;

  std::vector<std::unique_ptr<absl::Barrier>> barriers;
  barriers.reserve(kNumRounds);
  for (int r = 0; r < kNumRounds; ++r) {
    barriers.push_back(std::make_unique<absl::Barrier>(kNumThreads));
  }

  {
    tsl::thread::ThreadPool pool(tsl::Env::Default(), "test", kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      pool.Schedule([&, t] {
        std::string dir =
            (t % 2 == 0) ? cache_dir_ : absl::StrCat(cache_dir_, "/");
        DirectoryStore store(dir, CacheMode::kReadWrite);
        for (int r = 0; r < kNumRounds; ++r) {
          EXPECT_OK(store.Write(MakeEntry("gpu", "v1.0",
                                          absl::StrCat("fp_", t, "_", r), "cg1",
                                          "opt1", autotuner::Backend::TRITON)));
          barriers[r]->Block();
          store.Flush();
        }
      });
    }
  }

  DirectoryStore reader(cache_dir_, CacheMode::kReadOnly);
  for (int t = 0; t < kNumThreads; ++t) {
    for (int r = 0; r < kNumRounds; ++r) {
      EXPECT_THAT(reader.Read(MakeTargetKey("gpu", "v1.0",
                                            absl::StrCat("fp_", t, "_", r))),
                  IsOkAndHolds(SizeIs(1)));
    }
  }
}

}  // namespace
}  // namespace xla
