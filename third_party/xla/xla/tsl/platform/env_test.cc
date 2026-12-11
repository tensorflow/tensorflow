/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/tsl/platform/env.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/protobuf/status.pb.h"
#include "xla/tsl/testing/temporary_directory.h"
#include "tsl/platform/null_file_system.h"
#include "tsl/platform/path.h"

namespace tsl {
namespace {

using absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

TEST(EnvTest, StartDetachedThread) {
  Env* env = Env::Default();
  const int num_threads = 10;
  absl::BlockingCounter counter(num_threads);

  ThreadOptions thread_options;
  for (int i = 0; i < num_threads; ++i) {
    env->StartDetachedThread(thread_options, "MyDetachedThread", [&]() {
      absl::SleepFor(absl::Milliseconds(50));
      counter.DecrementCount();
    });
  }

  counter.Wait();
}

// Consumes `depth * 64 KiB` of call stack without being optimized away.
uint32_t TouchDeepStack(int depth, uint32_t seed) {
  volatile uint8_t frame[64 * 1024];
  frame[0] = static_cast<uint8_t>(seed);
  frame[sizeof(frame) - 1] = static_cast<uint8_t>(depth);
  uint32_t acc = seed + frame[0] + frame[sizeof(frame) - 1];
  if (depth > 1) {
    acc += TouchDeepStack(depth - 1, acc);
  }
  return acc + frame[0];
}

TEST(EnvTest, StartThreadHonorsStackSizeAndThreadName) {
  Env* env = Env::Default();
  ThreadOptions thread_options;
  thread_options.stack_size = 4 * 1024 * 1024;

  std::string observed_name;
  bool found_name = false;
  uint32_t stack_checksum = 0;
  {
    std::unique_ptr<Thread> thread(
        env->StartThread(thread_options, "LargeStackWorker", [&]() {
          found_name = env->GetCurrentThreadName(&observed_name);
          // Consume ~2 MiB of stack, which exceeds Windows's default 1 MiB
          // thread stack limit unless `thread_options.stack_size` is honored.
          stack_checksum = TouchDeepStack(/*depth=*/32, /*seed=*/1);
        }));
  }
  EXPECT_TRUE(found_name);
  EXPECT_THAT(observed_name, HasSubstr("LargeStackWorker"));
  EXPECT_GT(stack_checksum, 0u);

  std::string detached_name;
  bool found_detached_name = false;
  absl::BlockingCounter done(1);
  env->StartDetachedThread(thread_options, "NamedDetachedWorker", [&]() {
    found_detached_name = env->GetCurrentThreadName(&detached_name);
    done.DecrementCount();
  });
  done.Wait();
  EXPECT_TRUE(found_detached_name);
  EXPECT_FALSE(detached_name.empty());
}

TEST(EnvTest, FileOperations) {
  Env* env = Env::Default();
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory temp_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  std::string file_path = tsl::io::JoinPath(temp_dir.path(), "test.txt");
  EXPECT_THAT(WriteStringToFile(env, file_path, "test1"), IsOk());
  EXPECT_THAT(AppendStringToFile(env, file_path, "test2"), IsOk());
  std::string content;
  EXPECT_THAT(ReadFileToString(env, file_path, &content), IsOk());
  EXPECT_EQ(content, "test1test2");
}

TEST(EnvTest, ReadFileToStringEmptyFile) {
  Env* env = Env::Default();
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory temp_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  std::string file_path = tsl::io::JoinPath(temp_dir.path(), "empty.txt");
  EXPECT_THAT(WriteStringToFile(env, file_path, ""), IsOk());
  std::string content = "pre_populated_garbage";
  EXPECT_THAT(ReadFileToString(env, file_path, &content), IsOk());
  EXPECT_TRUE(content.empty());
}

TEST(EnvTest, SimpleFileSystemConformance) {
  std::vector<std::string> schemes;
  Env* env = Env::Default();
  ASSERT_OK(env->GetRegisteredFileSystemSchemes(&schemes));

  ASSERT_OK_AND_ASSIGN(testing::TemporaryDirectory temp_dir,
                       testing::TemporaryDirectory::CreateForCurrentTestcase());
  for (const absl::string_view scheme : schemes) {
    std::string contents = "data";
    std::string file_path;
    if (!scheme.empty()) {
      file_path = io::JoinPath(
          absl::StrCat(scheme, "://", temp_dir.path(), "data.txt"));
    } else {
      file_path = io::JoinPath(temp_dir.path(), "data.txt");
    }
    EXPECT_OK(WriteStringToFile(env, file_path, contents));
    EXPECT_OK(WriteStringToFile(env, file_path, contents));
    std::string content;
    EXPECT_OK(ReadFileToString(env, file_path, &content));
    EXPECT_EQ(content, contents) << file_path;
  }
}

TEST(EnvTest, RenameFile) {
  Env* env = Env::Default();
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory temp_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  std::string src_path = tsl::io::JoinPath(temp_dir.path(), "src.txt");
  std::string target_path = tsl::io::JoinPath(temp_dir.path(), "target.txt");
  EXPECT_THAT(WriteStringToFile(env, src_path, "source content"), IsOk());
  EXPECT_THAT(env->FileExists(src_path), IsOk());

  EXPECT_THAT(WriteStringToFile(env, target_path, "target content"), IsOk());
  EXPECT_THAT(env->RenameFile(src_path, target_path, /*overwrite=*/true),
              IsOk());
  EXPECT_TRUE(absl::IsNotFound(env->FileExists(src_path)));
  std::string target_content;
  EXPECT_THAT(ReadFileToString(env, target_path, &target_content), IsOk());
  EXPECT_EQ(target_content, "source content");
}

TEST(EnvTest, NonAsciiDirectoryNames) {
  Env* env = Env::Default();
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory temp_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  // U+00E9 and U+738B in UTF-8: "caf\u00e9/\u738b".
  std::string parent = tsl::io::JoinPath(temp_dir.path(), "caf\xc3\xa9");
  std::string dir = tsl::io::JoinPath(parent, "\xe7\x8e\x8b");
  ASSERT_THAT(env->RecursivelyCreateDir(dir), IsOk());
  EXPECT_THAT(env->IsDirectory(parent), IsOk());
  EXPECT_THAT(env->IsDirectory(dir), IsOk());
  EXPECT_THAT(env->RecursivelyCreateDir(tsl::io::JoinPath(dir, "sub")), IsOk());
  ASSERT_THAT(WriteStringToFile(env, tsl::io::JoinPath(dir, "f.txt"), "x"),
              IsOk());

  int64_t undeleted_files = 0;
  int64_t undeleted_dirs = 0;
  EXPECT_THAT(env->DeleteRecursively(parent, &undeleted_files, &undeleted_dirs),
              IsOk());
  EXPECT_EQ(undeleted_files, 0);
  EXPECT_EQ(undeleted_dirs, 0);
  EXPECT_TRUE(absl::IsNotFound(env->FileExists(parent)));
}

TEST(EnvTest, GetMatchingPaths) {
  Env* env = Env::Default();
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory temp_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  std::string dir_a = tsl::io::JoinPath(temp_dir.path(), "dir_a");
  std::string dir_b = tsl::io::JoinPath(temp_dir.path(), "dir_b");
  ASSERT_THAT(env->RecursivelyCreateDir(dir_a), IsOk());
  ASSERT_THAT(env->RecursivelyCreateDir(dir_b), IsOk());

  std::string file_1 = tsl::io::JoinPath(dir_a, "file_1.txt");
  std::string file_2 = tsl::io::JoinPath(dir_b, "file_2.txt");
  ASSERT_THAT(WriteStringToFile(env, file_1, "1"), IsOk());
  ASSERT_THAT(WriteStringToFile(env, file_2, "2"), IsOk());

  std::string pattern =
      tsl::io::JoinPath(temp_dir.path(), "dir_*", "file_*.txt");
  absl::string_view pattern_sv = pattern;
  for (bool multithreaded : {false, true}) {
    std::vector<std::string> results;
    EXPECT_THAT(env->GetMatchingPaths(pattern, &results, multithreaded),
                IsOk());
    EXPECT_THAT(results, ElementsAre(file_1, file_2));

    results.clear();
    EXPECT_THAT(env->GetMatchingPaths(pattern_sv, &results, multithreaded),
                IsOk());
    EXPECT_THAT(results, ElementsAre(file_1, file_2));
  }
}

// Returns the matches in reverse lexicographic order.
class ReverseOrderFileSystem : public NullFileSystem {
 public:
  absl::Status GetMatchingPaths(const std::string& pattern,
                                std::vector<std::string>* results) override {
    *results = {"c", "b", "a"};
    return absl::OkStatus();
  }
};

// Uses `fs` for all paths.
class SingleFileSystemEnv : public EnvWrapper {
 public:
  explicit SingleFileSystemEnv(FileSystem* fs)
      : EnvWrapper(Env::Default()), fs_(fs) {}

  absl::Status GetFileSystemForFile(absl::string_view fname,
                                    FileSystem** result) override {
    *result = fs_;
    return absl::OkStatus();
  }

 private:
  FileSystem* fs_;
};

TEST(EnvTest, GetMatchingPathsSortsResultsOfAnyFileSystem) {
  ReverseOrderFileSystem fs;
  SingleFileSystemEnv env(&fs);

  std::vector<std::string> results;
  ASSERT_OK(env.GetMatchingPaths("*", &results));
  EXPECT_THAT(results, ElementsAre("a", "b", "c"));
}

#if defined(__linux__)
TEST(EnvTest, ReadFileToStringAllowsShortReadsForSystemFiles) {
  std::string content;
  absl::Status s = ReadFileToString(
      Env::Default(), "/sys/devices/system/cpu/kernel_max", &content);
  if (absl::IsNotFound(s)) {
    GTEST_SKIP() << "/sys/devices/system/cpu/kernel_max not available: " << s;
  }
  EXPECT_OK(s);
  EXPECT_FALSE(content.empty());
}
#endif

// A RandomAccessFile test double that optionally serves an initial chunk at
// offset 0 and then fails with `status`. When `fail_once` is true, subsequent
// Read() calls after the first failure return `OutOfRangeError` (EOF).
class FailingRandomAccessFile : public RandomAccessFile {
 public:
  explicit FailingRandomAccessFile(absl::Status status,
                                   std::string initial_chunk = "",
                                   bool fail_once = false)
      : status_(std::move(status)),
        initial_chunk_(std::move(initial_chunk)),
        fail_once_(fail_once) {}

  absl::Status Read(uint64_t offset, absl::string_view& result,
                    absl::Span<char> /*scratch*/) const override {
    if (offset == 0 && !initial_chunk_.empty()) {
      result = initial_chunk_;
      return absl::OkStatus();
    }
    result = {};
    if (fail_once_ && failed_.exchange(true)) {
      return absl::OutOfRangeError("EOF");
    }
    return status_;
  }

 private:
  absl::Status status_;
  std::string initial_chunk_;
  bool fail_once_;
  mutable std::atomic<bool> failed_{false};
};

// A FileSystem test double that succeeds on NewRandomAccessFile() and returns a
// FailingRandomAccessFile whose Read() fails with the configured status.
class FailingRandomAccessFileSystem : public NullFileSystem {
 public:
  explicit FailingRandomAccessFileSystem(absl::Status status,
                                         std::string initial_chunk = "",
                                         bool fail_once = false)
      : status_(std::move(status)),
        initial_chunk_(std::move(initial_chunk)),
        fail_once_(fail_once) {}

  absl::Status NewRandomAccessFile(
      const std::string& /*fname*/,
      std::unique_ptr<RandomAccessFile>* result) override {
    ++open_count_;
    *result = std::make_unique<FailingRandomAccessFile>(status_, initial_chunk_,
                                                        fail_once_);
    return absl::OkStatus();
  }

  int open_count() const { return open_count_.load(); }

 private:
  absl::Status status_;
  std::string initial_chunk_;
  bool fail_once_;
  std::atomic<int> open_count_{0};
};

TEST(EnvTest, ReadProtoSucceedsOnEmptyAndValidFiles) {
  Env* default_env = Env::Default();
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory temp_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  const std::string empty_path =
      tsl::io::JoinPath(temp_dir.path(), "empty.proto");
  ASSERT_THAT(WriteStringToFile(default_env, empty_path, ""), IsOk());
  tensorflow::StatusProto proto;
  EXPECT_THAT(ReadBinaryProto(default_env, empty_path, &proto), IsOk());
  EXPECT_THAT(ReadTextProto(default_env, empty_path, &proto), IsOk());
  EXPECT_THAT(ReadTextOrBinaryProto(default_env, empty_path, &proto), IsOk());

  // Verify `ReadTextOrBinaryProto` still falls back to `ReadBinaryProto` on a
  // valid non-empty binary proto (> 16 `kSlopBytes`).
  tensorflow::StatusProto expected;
  expected.set_message("binary_payload_longer_than_sixteen_slop_bytes");
  const std::string binary_path =
      tsl::io::JoinPath(temp_dir.path(), "valid.pb");
  ASSERT_THAT(WriteBinaryProto(default_env, binary_path, expected), IsOk());
  EXPECT_THAT(ReadTextOrBinaryProto(default_env, binary_path, &proto), IsOk());
  EXPECT_EQ(proto.message(), expected.message());
}

TEST(EnvTest, ReadProtoFailsOnTruncatedFile) {
  Env* default_env = Env::Default();
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory temp_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  tensorflow::StatusProto proto;

  // When parsing fails after reading until EOF (`OutOfRangeError` on empty
  // final `Read()`), `Read*Proto` returns `kOutOfRange` from
  // `stream->status()`.
  const std::string truncated_binary_path =
      tsl::io::JoinPath(temp_dir.path(), "truncated.pb");
  ASSERT_THAT(WriteStringToFile(default_env, truncated_binary_path, "\n"),
              IsOk());
  EXPECT_THAT(ReadBinaryProto(default_env, truncated_binary_path, &proto),
              StatusIs(absl::StatusCode::kOutOfRange));

  const std::string truncated_text_path =
      tsl::io::JoinPath(temp_dir.path(), "truncated.txtpb");
  ASSERT_THAT(WriteStringToFile(default_env, truncated_text_path, "test"),
              IsOk());
  EXPECT_THAT(ReadTextProto(default_env, truncated_text_path, &proto),
              StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_THAT(ReadTextOrBinaryProto(default_env, truncated_text_path, &proto),
              StatusIs(absl::StatusCode::kDataLoss));
}

TEST(EnvTest, ReadProtoPropagatesLazyRandomAccessFileError) {
  tensorflow::StatusProto proto;

  FailingRandomAccessFileSystem not_found_fs(
      absl::NotFoundError("Object not found"));
  SingleFileSystemEnv not_found_env(&not_found_fs);
  EXPECT_THAT(ReadBinaryProto(&not_found_env, "missing.pb", &proto),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(ReadTextProto(&not_found_env, "missing.txtpb", &proto),
              StatusIs(absl::StatusCode::kNotFound));
  const int opens_before = not_found_fs.open_count();
  EXPECT_THAT(ReadTextOrBinaryProto(&not_found_env, "missing", &proto),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_EQ(not_found_fs.open_count() - opens_before, 1);

  // `CodedInputStream` calls `FileStream::Next()` twice on an initially empty
  // stream; ensure a one-shot read error is sticky and not overwritten by EOF.
  FailingRandomAccessFileSystem fail_once_fs(
      absl::UnavailableError("Transient reset"), /*initial_chunk=*/"",
      /*fail_once=*/true);
  SingleFileSystemEnv fail_once_env(&fail_once_fs);
  EXPECT_THAT(ReadBinaryProto(&fail_once_env, "once.pb", &proto),
              StatusIs(absl::StatusCode::kUnavailable));

  // Use payloads > 16 bytes (`EpsCopyInputStream::kSlopBytes`) so mid-stream
  // `ReadTextOrBinaryProto` does not rely on a prefetch before byte 0.
  std::string valid_binary;
  tensorflow::StatusProto source_proto;
  source_proto.set_message("payload_longer_than_sixteen_slop_bytes");
  ASSERT_TRUE(source_proto.SerializeToString(&valid_binary));
  FailingRandomAccessFileSystem mid_stream_binary_fs(
      absl::UnavailableError("Connection reset"), valid_binary);
  SingleFileSystemEnv mid_stream_binary_env(&mid_stream_binary_fs);
  EXPECT_THAT(ReadBinaryProto(&mid_stream_binary_env, "mid_stream.pb", &proto),
              StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_THAT(
      ReadTextOrBinaryProto(&mid_stream_binary_env, "mid_stream.pb", &proto),
      StatusIs(absl::StatusCode::kUnavailable));

  FailingRandomAccessFileSystem mid_stream_text_fs(
      absl::UnavailableError("Connection reset"),
      "message: \"payload_longer_than_sixteen_slop_bytes\"\n");
  SingleFileSystemEnv mid_stream_text_env(&mid_stream_text_fs);
  EXPECT_THAT(ReadTextProto(&mid_stream_text_env, "mid_stream.txtpb", &proto),
              StatusIs(absl::StatusCode::kUnavailable));
  const int text_opens_before = mid_stream_text_fs.open_count();
  EXPECT_THAT(
      ReadTextOrBinaryProto(&mid_stream_text_env, "mid_stream.txtpb", &proto),
      StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_EQ(mid_stream_text_fs.open_count() - text_opens_before, 1);
}

}  // namespace
}  // namespace tsl
