/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/service/dump.h"

#include <sys/types.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/text_format.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/runtime/large_hlo_snapshot_serialization/serialization.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/buffer_value.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/logical_buffer.h"
#include "xla/shape_util.h"
#include "xla/tsl/lib/strings/proto_serialization.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/testing/temporary_directory.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "tsl/platform/host_info.h"
#include "tsl/platform/path.h"
#include "tsl/platform/platform.h"

namespace xla {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::SizeIs;
using ::tsl::proto_testing::EqualsProto;

TEST(DumpHloIfEnabled, LargeConstantElided) {
  HloModuleConfig config;
  DebugOptions options = GetDebugOptionsFromFlags();
  auto env = tsl::Env::Default();
  std::string dump_dir;
  EXPECT_TRUE(env->LocalTempFilename(&dump_dir));
  options.set_xla_dump_to(dump_dir);
  options.set_xla_dump_hlo_as_text(true);
  options.set_xla_dump_large_constants(false);
  config.set_debug_options(options);
  const char* kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[11] parameter(0)
      c = s32[11] constant({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
      ROOT x = s32[11] multiply(p0, c)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  std::string dump_name = "dump";
  auto paths = DumpHloModuleIfEnabled(*m, dump_name);
  DrainAsyncDumpWriter();
  EXPECT_EQ(paths.size(), 2);  // debug options dump + HLO dump.
  std::string data;
  EXPECT_TRUE(ReadFileToString(env, paths[0], &data).ok());
  EXPECT_TRUE(absl::StrContains(data, "{...}"));
  EXPECT_TRUE(ReadFileToString(env, paths[1], &data).ok());
  EXPECT_TRUE(absl::StrContains(data, "xla_dump_to:"));
}

TEST(DumpHloIfEnabled, LargeConstantPrinted) {
  HloModuleConfig config;
  DebugOptions options = GetDebugOptionsFromFlags();
  auto env = tsl::Env::Default();
  std::string dump_dir;
  EXPECT_TRUE(env->LocalTempFilename(&dump_dir));
  options.set_xla_dump_to(dump_dir);
  options.set_xla_dump_hlo_as_text(true);
  options.set_xla_dump_large_constants(true);
  config.set_debug_options(options);
  const char* kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[11] parameter(0)
      c = s32[11] constant({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
      ROOT x = s32[11] multiply(p0, c)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  std::string dump_name = "dump";
  auto paths = DumpHloModuleIfEnabled(*m, dump_name);
  DrainAsyncDumpWriter();
  EXPECT_EQ(paths.size(), 2);
  std::string data;
  EXPECT_TRUE(ReadFileToString(env, paths[0], &data).ok());
  EXPECT_TRUE(!absl::StrContains(data, "{...}"));
  EXPECT_TRUE(ReadFileToString(env, paths[1], &data).ok());
  EXPECT_TRUE(absl::StrContains(data, "xla_dump_to:"));
  EXPECT_TRUE(absl::StrContains(data, "xla_dump_hlo_as_text: true"));
  EXPECT_TRUE(absl::StrContains(data, "xla_dump_large_constants: true"));
}

TEST(DumpHloModule, WithBufferAssignment) {
  HloModuleConfig config;
  DebugOptions options = GetDebugOptionsFromFlags();
  tsl::Env* env = tsl::Env::Default();
  std::string dump_dir;
  EXPECT_TRUE(env->LocalTempFilename(&dump_dir));
  options.set_xla_dump_to(dump_dir);
  config.set_debug_options(options);
  const char* kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[11] parameter(0)
      c = s32[11] constant({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
      ROOT x = s32[11] multiply(p0, c)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  AliasInfo alias_info;
  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  std::unique_ptr<BufferAssignment> buffer_assignment =
      BufferAssigner::Run(
          /*module=*/&*m,
          /*hlo_ordering=*/std::make_unique<DependencyHloOrdering>(&*m),
          /*buffer_size=*/
          [](const BufferValue& buffer) -> int64_t {
            return ShapeUtil::ByteSizeOf(buffer.shape(), sizeof(void*));
          },
          &alias_info,
          /*color_alignment=*/[](LogicalBuffer::Color) -> int64_t { return 1; },
          /*opts=*/std::move(opts))
          .value();
  std::string dump_name = "dump";
  std::vector<std::string> paths =
      DumpHloModuleIfEnabled(*m, *buffer_assignment, dump_name);
  DrainAsyncDumpWriter();
  EXPECT_EQ(paths.size(), 6);
  std::string data;
  // First file is the HLO.
  EXPECT_TRUE(ReadFileToString(env, paths[0], &data).ok());
  EXPECT_TRUE(absl::StrContains(data, "HloModule m"));
  // Second file is the buffer assignment.
  EXPECT_TRUE(ReadFileToString(env, paths[1], &data).ok());
  EXPECT_TRUE(absl::StrContains(data, "BufferAssignment:"));
  // Third file is HloDataflowAnalysis.
  EXPECT_TRUE(ReadFileToString(env, paths[2], &data).ok());
  EXPECT_TRUE(absl::StrContains(data, "Used values:"));
  // Fourch file is HloLiveRangeAnalysis.
  EXPECT_TRUE(ReadFileToString(env, paths[3], &data).ok());
  EXPECT_TRUE(absl::StrContains(data, "HloLiveRange"));
  // Fifth file is the memory usage report.
  EXPECT_TRUE(ReadFileToString(env, paths[4], &data).ok());
  EXPECT_TRUE(absl::StrContains(data, "Total bytes:"));
  // Sixth file is the debug options.
  EXPECT_TRUE(ReadFileToString(env, paths[5], &data).ok());
}

TEST(DumpHloModule, DumpRiegeli) {
  HloModuleConfig config;
  DebugOptions options = config.debug_options();
  tsl::Env* env = tsl::Env::Default();
  std::string dump_dir;
  EXPECT_TRUE(env->LocalTempFilename(&dump_dir));
  options.set_xla_dump_to(dump_dir);
  options.set_xla_dump_hlo_as_riegeli(true);
  config.set_debug_options(options);
  const char* kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[11] parameter(0)
      c = s32[11] constant({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
      ROOT x = s32[11] multiply(p0, c)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  AliasInfo alias_info;
  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  std::unique_ptr<BufferAssignment> buffer_assignment =
      BufferAssigner::Run(
          /*module=*/&*m,
          /*hlo_ordering=*/std::make_unique<DependencyHloOrdering>(&*m),
          /*buffer_size=*/
          [](const BufferValue& buffer) -> int64_t {
            return ShapeUtil::ByteSizeOf(buffer.shape(), sizeof(void*));
          },
          &alias_info,
          /*color_alignment=*/[](LogicalBuffer::Color) -> int64_t { return 1; },
          /*opts=*/std::move(opts))
          .value();
  std::string dump_name = "dump";
  std::vector<std::string> paths =
      DumpHloModuleIfEnabled(*m, *buffer_assignment, dump_name);
  EXPECT_EQ(paths.size(), 2);
}

TEST(DumpTest, NoDumpingToFileWhenNotEnabled) {
  std::string filename =
      tsl::io::JoinPath(tsl::testing::TmpDir(), "disable_override");
  std::string contents = "hello";
  DebugOptions options = GetDebugOptionsFromFlags();
  options.set_xla_enable_dumping(false);
  options.set_xla_dump_to(filename);
  DumpToFileInDir(options, "disable_override", contents);

  std::vector<std::string> matches;
  ASSERT_OK(tsl::Env::Default()->GetMatchingPaths(filename, &matches));
  EXPECT_THAT(matches, IsEmpty());
}

TEST(DumpTest, DumpingToFileWorksWhenEnabled) {
  std::string filename =
      tsl::io::JoinPath(tsl::testing::TmpDir(), "enable_dumping");
  std::string contents = "hello";
  DebugOptions options = GetDebugOptionsFromFlags();
  options.set_xla_dump_to(tsl::testing::TmpDir());
  options.set_xla_enable_dumping(true);
  DumpToFileInDir(options, "enable_dumping", contents);

  std::string real_contents;
  ASSERT_OK(
      tsl::ReadFileToString(tsl::Env::Default(), filename, &real_contents));
  EXPECT_EQ(contents, real_contents);
}

TEST(DumpTest, DumpProtobufToFileWhenEnabled) {
  HloModuleProto module;
  module.set_name("hello");
  std::string filename =
      tsl::io::JoinPath(tsl::testing::TmpDir(), "enable_proto_dumping.txt");

  DebugOptions options = GetDebugOptionsFromFlags();
  options.set_xla_dump_to(tsl::testing::TmpDir());
  options.set_xla_enable_dumping(true);
  DumpProtobufToFile(module, options, "enable_proto_dumping");
  DrainAsyncDumpWriter();

  HloModuleProto mod;
  ASSERT_OK(tsl::ReadTextProto(tsl::Env::Default(), filename, &mod));
  EXPECT_EQ(mod.name(), module.name());
}

TEST(DumpTest, DumpProtobufToFileWhenDisabled) {
  HloModuleProto module;
  module.set_name("hello");
  std::string filename =
      tsl::io::JoinPath(tsl::testing::TmpDir(), "disable_proto_dumping.txt");

  DebugOptions options = GetDebugOptionsFromFlags();
  options.set_xla_dump_to(tsl::testing::TmpDir());
  options.set_xla_enable_dumping(false);
  DumpProtobufToFile(module, options, "disable_proto_dumping");

  std::vector<std::string> matches;
  ASSERT_OK(tsl::Env::Default()->GetMatchingPaths(filename, &matches));
  EXPECT_THAT(matches, IsEmpty());
}

TEST(DumpTest, DumpFdoProfileToFileWhenEnabled) {
  std::string fdo_profile = "fdo_profile";
  HloModuleConfig config;
  config.set_fdo_profile(fdo_profile);
  DebugOptions options = GetDebugOptionsFromFlags();
  auto env = tsl::Env::Default();
  std::string dump_dir;
  ASSERT_TRUE(env->LocalTempFilename(&dump_dir));
  options.set_xla_dump_to(dump_dir);
  options.set_xla_gpu_experimental_dump_fdo_profiles(true);
  config.set_debug_options(options);
  const char* kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[11] parameter(0)
      c = s32[11] constant({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
      ROOT x = s32[11] multiply(p0, c)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  std::string dump_name = "dump";
  auto paths = DumpHloModuleIfEnabled(*m, dump_name);
  DrainAsyncDumpWriter();
  EXPECT_EQ(paths.size(), 3);

  std::string data;
  EXPECT_TRUE(ReadFileToString(env, paths[1], &data).ok());
  EXPECT_TRUE(absl::StrContains(data, fdo_profile));
  EXPECT_TRUE(ReadFileToString(env, paths[2], &data).ok());
  EXPECT_TRUE(
      absl::StrContains(data, "xla_gpu_experimental_dump_fdo_profiles: true"));
  EXPECT_TRUE(absl::StrContains(data, "xla_dump_to:"));
}

TEST(DumpTest, DumpHloUnoptimizedSnapshot) {
  HloUnoptimizedSnapshot hlo_snapshot;
  HloModuleProto module;
  module.set_name("hello");
  *hlo_snapshot.mutable_hlo_module() = module;
  *hlo_snapshot.add_partitions() = HloInputs();

  DebugOptions options = GetDebugOptionsFromFlags();

  options.set_xla_dump_to(tsl::testing::TmpDir());
  options.set_xla_dump_hlo_as_text(true);
  options.set_xla_dump_hlo_unoptimized_snapshots(true);

  DumpHloUnoptimizedSnapshotIfEnabled(hlo_snapshot, options);
  DrainAsyncDumpWriter();

  std::vector<std::string> matches;
  std::string pattern_filename =
      tsl::io::JoinPath(tsl::testing::TmpDir(), "*hlo_unoptimized_snapshot*");
  ASSERT_OK(tsl::Env::Default()->GetMatchingPaths(pattern_filename, &matches));
  EXPECT_THAT(matches, Not(IsEmpty()));

  HloUnoptimizedSnapshot hlo_snapshot_loaded;
  ASSERT_OK(tsl::ReadTextProto(tsl::Env::Default(), matches.front(),
                               &hlo_snapshot_loaded));
  EXPECT_EQ(hlo_snapshot_loaded.hlo_module().name(), module.name());
}

TEST(DumpHloIfEnabled, DumpsBuildClNumber) {
  // BuildData isn't available in OSS.
  if (tsl::kIsOpenSource) {
    GTEST_SKIP() << "BuildData isn't available in OSS.";
  }

  HloModuleConfig config;
  DebugOptions options = GetDebugOptionsFromFlags();
  auto env = tsl::Env::Default();

  std::string dump_dir;
  EXPECT_TRUE(env->LocalTempFilename(&dump_dir));

  options.set_xla_dump_to(dump_dir);
  options.set_xla_dump_hlo_as_text(true);
  options.set_xla_dump_large_constants(false);
  config.set_debug_options(options);
  const char* kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[11] parameter(0)
      c = s32[11] constant({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
      ROOT x = s32[11] multiply(p0, c)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));

  std::string dump_name = "dump";
  auto paths = DumpHloModuleIfEnabled(*m, dump_name);
  EXPECT_EQ(paths.size(), 2);

  EXPECT_TRUE(absl::StrContains(paths[0], ".cl_"));
}

TEST(DumpTest, DumpHloUnoptimizedSnapshotProtoBinary) {
  HloUnoptimizedSnapshot hlo_snapshot;
  HloModuleProto module;
  module.set_name("hello");
  *hlo_snapshot.mutable_hlo_module() = module;
  *hlo_snapshot.add_partitions() = HloInputs();

  DebugOptions options = GetDebugOptionsFromFlags();

  auto env = tsl::Env::Default();
  std::string dump_dir;
  EXPECT_TRUE(env->LocalTempFilename(&dump_dir));
  options.set_xla_dump_to(dump_dir);
  options.set_xla_dump_hlo_as_proto(true);
  options.set_xla_dump_hlo_unoptimized_snapshots(true);

  DumpHloUnoptimizedSnapshotIfEnabled(hlo_snapshot, options);

  std::vector<std::string> matches;
  std::string pattern_filename =
      tsl::io::JoinPath(dump_dir, "*hlo_unoptimized_snapshot*");
  ASSERT_OK(tsl::Env::Default()->GetMatchingPaths(pattern_filename, &matches));
  EXPECT_THAT(matches, Not(IsEmpty()));

  std::string file_contents;
  ASSERT_OK(tsl::ReadFileToString(tsl::Env::Default(), matches.front(),
                                  &file_contents));
  tsl::protobuf::io::ArrayInputStream input_stream(file_contents.data(),
                                                   file_contents.size());
  ASSERT_OK_AND_ASSIGN(HloUnoptimizedSnapshot hlo_snapshot_loaded,
                       DeserializeHloUnoptimizedSnapshot(&input_stream));
  EXPECT_EQ(hlo_snapshot_loaded.hlo_module().name(), module.name());
}

TEST(DumpTest, GetNonDefaultDebugOptionsKeepsExplicitValueOfUnsetDefault) {
  DebugOptions default_options = DefaultDebugOptionsIgnoringFlags();
  // The flag is unset by default, which means automatic.
  ASSERT_FALSE(
      default_options
          .has_xla_gpu_command_buffer_keep_collectives_out_of_outputs());
  EXPECT_THAT(GetNonDefaultDebugOptions(default_options),
              testing::Not(testing::HasSubstr(
                  "xla_gpu_command_buffer_keep_collectives_out_of_outputs")));

  // An explicit `false` equals the value of the unset default but must still
  // be dumped, so that replaying the dump does not re-enable the automatic
  // behavior.
  DebugOptions explicit_false = default_options;
  explicit_false.set_xla_gpu_command_buffer_keep_collectives_out_of_outputs(
      false);
  EXPECT_THAT(
      GetNonDefaultDebugOptions(explicit_false),
      testing::HasSubstr(
          "xla_gpu_command_buffer_keep_collectives_out_of_outputs: false"));
}

TEST(DumpTest, DotReduceScatterRewriteHasExplicitDisabledDefault) {
  DebugOptions options = DefaultDebugOptionsIgnoringFlags();
  EXPECT_TRUE(options.has_xla_gpu_experimental_dot_reduce_scatter_rewrite());
  EXPECT_FALSE(options.xla_gpu_experimental_dot_reduce_scatter_rewrite());
  options.set_xla_gpu_experimental_dot_reduce_scatter_rewrite(false);
  EXPECT_THAT(GetNonDefaultDebugOptions(options),
              testing::Not(HasSubstr(
                  "xla_gpu_experimental_dot_reduce_scatter_rewrite")));
  options.set_xla_gpu_experimental_dot_reduce_scatter_rewrite(true);
  EXPECT_THAT(
      GetNonDefaultDebugOptions(options),
      HasSubstr("xla_gpu_experimental_dot_reduce_scatter_rewrite: true"));
}

TEST(DumpTest, GetNonDefaultDebugOptions) {
  DebugOptions options = GetDebugOptionsFromFlags();
  DebugOptions default_options = DefaultDebugOptionsIgnoringFlags();
  std::string dump_folder = tsl::testing::TmpDir();

  // String field
  options.set_xla_dump_to(dump_folder);
  // Int32 field
  options.set_xla_gpu_dot_merger_threshold_mb(
      default_options.xla_gpu_dot_merger_threshold_mb() + 100);
  // Int64 field
  options.set_xla_gpu_experimental_collective_cse_distance_threshold(
      default_options.xla_gpu_experimental_collective_cse_distance_threshold() +
      100);
  // Bool field
  options.set_xla_gpu_enable_nccl_user_buffers(
      !default_options.xla_gpu_enable_nccl_user_buffers());
  options.set_xla_enable_dumping(true);
  // Enum field
  options.clear_xla_gpu_enable_command_buffer();
  options.add_xla_gpu_enable_command_buffer(DebugOptions::CUBLAS);
  options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
  // Optional enum field explicitly set to a non-default value.
  options.set_xla_gpu_pipeline_all_reduce(
      DebugOptions::COLLECTIVE_PIPELINING_MODE_OFF);
  // Message field
  int gpus_per_node;
  EXPECT_TRUE(absl::SimpleAtoi(
      default_options.xla_gpu_analytical_latency_estimator_options().at(
          "gpus_per_node"),
      &gpus_per_node));
  int chunk_size_bytes;
  EXPECT_TRUE(absl::SimpleAtoi(
      default_options.xla_gpu_analytical_latency_estimator_options().at(
          "chunk_size_bytes"),
      &chunk_size_bytes));
  (*options.mutable_xla_gpu_analytical_latency_estimator_options())
      ["gpus_per_node"] = std::to_string(gpus_per_node + 1);
  (*options.mutable_xla_gpu_analytical_latency_estimator_options())
      ["chunk_size_bytes"] = std::to_string(chunk_size_bytes);

  auto non_default_options = GetNonDefaultDebugOptions(options);
  EXPECT_THAT(non_default_options,
              testing::HasSubstr("xla_dump_to: \"" + dump_folder + "\""));
  EXPECT_THAT(
      non_default_options,
      testing::HasSubstr(
          "xla_gpu_dot_merger_threshold_mb: " +
          std::to_string(default_options.xla_gpu_dot_merger_threshold_mb() +
                         100)));
  EXPECT_THAT(
      non_default_options,
      testing::HasSubstr(
          "xla_gpu_experimental_collective_cse_distance_threshold: " +
          std::to_string(
              default_options
                  .xla_gpu_experimental_collective_cse_distance_threshold() +
              100)));
  EXPECT_THAT(non_default_options,
              testing::HasSubstr("xla_gpu_enable_nccl_user_buffers: true"));
  EXPECT_THAT(non_default_options,
              testing::HasSubstr("xla_gpu_enable_command_buffer: CUBLAS"));
  EXPECT_THAT(non_default_options,
              testing::HasSubstr("xla_gpu_enable_command_buffer: FUSION"));
  EXPECT_THAT(non_default_options,
              testing::HasSubstr("xla_gpu_pipeline_all_reduce: "
                                 "COLLECTIVE_PIPELINING_MODE_OFF"));
  EXPECT_THAT(
      non_default_options,
      testing::HasSubstr("xla_gpu_analytical_latency_estimator_options: {\n"
                         "  key: \"gpus_per_node\"\n"
                         "  value: \"" +
                         std::to_string(gpus_per_node + 1) +
                         "\"\n"
                         "}"));
  EXPECT_THAT(
      non_default_options,
      testing::HasSubstr("xla_gpu_analytical_latency_estimator_options: {\n"
                         "  key: \"chunk_size_bytes\"\n"
                         "  value: \"" +
                         std::to_string(chunk_size_bytes) +
                         "\"\n"
                         "}"));
  tsl::protobuf::TextFormat::Parser parser;
  DebugOptions parsed_options = DefaultDebugOptionsIgnoringFlags();
  parser.ParseFromString(non_default_options, &parsed_options);
  EXPECT_EQ(parsed_options.xla_dump_to(), dump_folder);
  EXPECT_EQ(parsed_options.xla_gpu_dot_merger_threshold_mb(),
            default_options.xla_gpu_dot_merger_threshold_mb() + 100);
  EXPECT_EQ(
      parsed_options.xla_gpu_experimental_collective_cse_distance_threshold(),
      default_options.xla_gpu_experimental_collective_cse_distance_threshold() +
          100);
  EXPECT_EQ(parsed_options.xla_gpu_enable_nccl_user_buffers(),
            !default_options.xla_gpu_enable_nccl_user_buffers());
  EXPECT_EQ(parsed_options.xla_gpu_enable_command_buffer_size(), 2);
  EXPECT_EQ(parsed_options.xla_gpu_enable_command_buffer(0),
            DebugOptions::CUBLAS);
  EXPECT_EQ(parsed_options.xla_gpu_enable_command_buffer(1),
            DebugOptions::FUSION);
  EXPECT_TRUE(parsed_options.has_xla_gpu_pipeline_all_reduce());
  EXPECT_EQ(parsed_options.xla_gpu_pipeline_all_reduce(),
            DebugOptions::COLLECTIVE_PIPELINING_MODE_OFF);
  EXPECT_EQ(parsed_options.xla_gpu_analytical_latency_estimator_options().at(
                "gpus_per_node"),
            std::to_string(gpus_per_node + 1));
  EXPECT_EQ(parsed_options.xla_gpu_analytical_latency_estimator_options().at(
                "chunk_size_bytes"),
            std::to_string(chunk_size_bytes));

  HloModuleConfig config;
  config.set_debug_options(options);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnUnverifiedModule(R"(
    HloModule test
    ENTRY test {
      p0 = s32[11] parameter(0)
      c = s32[11] constant({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
      ROOT x = s32[11] multiply(p0, c)
    }
  )",
                                                      config));
  DumpNonDefaultDebugOptions(*m, kNonDefaultDebugOptionsDumpSuffix);
  DrainAsyncDumpWriter();
  std::string real_contents;
  ASSERT_OK(tsl::ReadFileToString(
      tsl::Env::Default(),
      tsl::io::JoinPath(dump_folder,
                        FilenameFor(*m, "", kNonDefaultDebugOptionsDumpSuffix)),
      &real_contents));
  EXPECT_THAT(real_contents, testing::Eq(non_default_options));
}

TEST(DumpTest, DumpRepeatedStringTest) {
  DebugOptions options = DefaultDebugOptionsIgnoringFlags();
  options.add_xla_disable_hlo_passes("layout-assignment");

  std::string non_default_options = GetNonDefaultDebugOptions(options);
  EXPECT_THAT(
      non_default_options,
      testing::HasSubstr("xla_disable_hlo_passes: \"layout-assignment\"\n"));
}

TEST(DumpTest, DumpPerExecutionProtoToFile) {
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory dump_folder,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  const HloModule hlo_module("test_module", HloModuleConfig());
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  debug_options.set_xla_dump_to(dump_folder.path());
  // Arbitrary proto.
  HloModuleProto proto;
  tsl::Env* env = tsl::Env::Default();

  proto.set_name("test_module_1");
  DumpPerExecutionProtobufToFile(hlo_module, proto, debug_options,
                                 /*name=*/"test_name",
                                 /*text_formatter=*/nullptr);
  proto.set_name("test_module_2");
  DumpPerExecutionProtobufToFile(hlo_module, proto, debug_options,
                                 /*name=*/"test_name",
                                 /*text_formatter=*/nullptr);
  DrainAsyncDumpWriter();

  std::vector<std::string> matches;
  ASSERT_OK(tsl::Env::Default()->GetMatchingPaths(
      tsl::io::JoinPath(dump_folder.path(), "*test_name*execution_*"),
      &matches));
  // The output of GetMatchingPaths is not stable, therefore we sort the vector.
  absl::c_sort(matches);
  ASSERT_THAT(matches, ElementsAre(HasSubstr("execution_0000"),
                                   HasSubstr("execution_0001")));

  HloModuleProto loaded_proto1;
  HloModuleProto loaded_proto2;
  ASSERT_OK(tsl::ReadTextOrBinaryProto(env, matches[0], &loaded_proto1));
  ASSERT_OK(tsl::ReadTextOrBinaryProto(env, matches[1], &loaded_proto2));
  EXPECT_THAT(loaded_proto1, EqualsProto(R"pb(name: "test_module_1")pb"));
  EXPECT_THAT(loaded_proto2, EqualsProto(R"pb(name: "test_module_2")pb"));
}

TEST(DumpTest, DumpHloSnapshotWithAndWithoutHloModuleMatch) {
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory dump_folder,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  debug_options.set_xla_dump_to(dump_folder.path());
  debug_options.set_xla_dump_hlo_snapshots(true);
  HloModuleConfig config;
  config.set_debug_options(debug_options);
  const HloModule hlo_module("snapshot_module", config);
  HloSnapshot snapshot;
  snapshot.set_execution_platform("test_platform");

  // Both overloads share the per-module execution counter and timestamp, so the
  // two dumps should only differ in the execution number.
  DumpHloSnapshotIfEnabled(hlo_module, snapshot);
  DumpHloSnapshotIfEnabled(hlo_module.unique_id(), hlo_module.name(),
                           debug_options, snapshot);

  tsl::Env* env = tsl::Env::Default();
  std::vector<std::string> matches;
  ASSERT_OK(env->GetMatchingPaths(
      tsl::io::JoinPath(dump_folder.path(), "*hlo_snapshot.pb"), &matches));
  absl::c_sort(matches);
  ASSERT_THAT(matches, ElementsAre(HasSubstr("execution_0000"),
                                   HasSubstr("execution_0001")));
  EXPECT_EQ(
      absl::StrReplaceAll(matches[0], {{"execution_0000", "execution_X"}}),
      absl::StrReplaceAll(matches[1], {{"execution_0001", "execution_X"}}));
  EXPECT_THAT(matches[0],
              HasSubstr(absl::StrFormat("module_%04d.snapshot_module.",
                                        hlo_module.unique_id())));

  std::string expected_contents;
  ASSERT_TRUE(
      tsl::SerializeToStringDeterministic(snapshot, &expected_contents));
  for (const std::string& match : matches) {
    std::string contents;
    ASSERT_OK(tsl::ReadFileToString(env, match, &contents));
    EXPECT_EQ(contents, expected_contents);
  }
}

TEST(DumpTest, DumpHloSnapshotDoesNothingWhenDisabled) {
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory dump_folder,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  debug_options.set_xla_dump_to(dump_folder.path());
  debug_options.set_xla_dump_hlo_snapshots(false);
  HloModuleConfig config;
  config.set_debug_options(debug_options);
  const HloModule hlo_module("snapshot_module", config);

  DumpHloSnapshotIfEnabled(hlo_module, HloSnapshot());
  DumpHloSnapshotIfEnabled(hlo_module.unique_id(), hlo_module.name(),
                           debug_options, HloSnapshot());

  std::vector<std::string> matches;
  ASSERT_OK(tsl::Env::Default()->GetMatchingPaths(
      tsl::io::JoinPath(dump_folder.path(), "*"), &matches));
  EXPECT_THAT(matches, IsEmpty());
}

TEST(DumpHloIfEnabled, DumpsToSubfolder) {
  HloModuleConfig config;
  DebugOptions options = GetDebugOptionsFromFlags();
  auto env = tsl::Env::Default();
  std::string dump_dir;
  EXPECT_TRUE(env->LocalTempFilename(&dump_dir));
  options.set_xla_dump_to(dump_dir);
  options.set_xla_dump_hlo_as_text(true);
  options.set_xla_dump_hlo_to_subfolder(true);
  config.set_debug_options(options);
  const char* kModuleStr = R"(
    HloModule my_module
    test {
      p0 = s32[11] parameter(0)
      c = s32[11] constant({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
      ROOT x = s32[11] multiply(p0, c)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  std::string dump_name = "dump";
  auto paths = DumpHloModuleIfEnabled(*m, dump_name);
  EXPECT_EQ(paths.size(), 2);

  std::string pid_hostname_dir = SanitizeFileName(absl::StrFormat(
      "%s_%d", tsl::port::Hostname(), tsl::Env::Default()->GetProcessId()));
  std::string expected_subfolder =
      tsl::io::JoinPath(dump_dir, "my_module", pid_hostname_dir);

  for (const auto& path : paths) {
    EXPECT_TRUE(absl::StartsWith(path, expected_subfolder))
        << "Path " << path << " does not start with " << expected_subfolder;
  }
}

TEST(DumpHloIfEnabled, DumpsToStdoutWhenToSubfolderIsTrueAndDumpToIsEmpty) {
  HloModuleConfig config;
  DebugOptions options = GetDebugOptionsFromFlags();
  options.clear_xla_dump_to();
  options.set_xla_dump_hlo_as_text(true);
  options.set_xla_dump_hlo_to_subfolder(true);
  config.set_debug_options(options);
  const char* kModuleStr = R"(
    HloModule my_module
    test {
      p0 = s32[11] parameter(0)
      c = s32[11] constant({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
      ROOT x = s32[11] multiply(p0, c)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  std::string dump_name = "dump";
  auto paths = DumpHloModuleIfEnabled(*m, dump_name);
  // It shouldn't return any paths because it dumps to stdout, not to a file.
  EXPECT_TRUE(paths.empty());
}

TEST(DumpPerModuleProtobufToFile, DumpsToSubfolder) {
  HloModuleConfig config;
  DebugOptions options = GetDebugOptionsFromFlags();
  auto env = tsl::Env::Default();
  std::string dump_dir;
  EXPECT_TRUE(env->LocalTempFilename(&dump_dir));
  options.set_xla_dump_to(dump_dir);
  options.set_xla_dump_hlo_as_text(true);
  options.set_xla_dump_hlo_to_subfolder(true);
  config.set_debug_options(options);
  const char* kModuleStr = R"(
    HloModule my_module
    test {
      p0 = s32[11] parameter(0)
      c = s32[11] constant({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
      ROOT x = s32[11] multiply(p0, c)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));

  HloModuleProto proto;
  proto.set_name("my_proto");
  DumpPerModuleProtobufToFile(*m, proto, options, "my_name");
  DrainAsyncDumpWriter();

  std::string pid_hostname_dir = SanitizeFileName(absl::StrFormat(
      "%s_%d", tsl::port::Hostname(), tsl::Env::Default()->GetProcessId()));
  std::string expected_subfolder =
      tsl::io::JoinPath(dump_dir, "my_module", pid_hostname_dir);
  std::vector<std::string> matches;
  std::string pattern_filename =
      tsl::io::JoinPath(expected_subfolder, "*my_name*");
  ASSERT_OK(tsl::Env::Default()->GetMatchingPaths(pattern_filename, &matches));
  EXPECT_THAT(matches, Not(IsEmpty()));
}

TEST(DumpTest, DumpToFileInDirAsyncWorksWhenEnabled) {
  HloModuleConfig config;
  DebugOptions options = GetDebugOptionsFromFlags();
  auto env = tsl::Env::Default();
  std::string dump_dir;
  EXPECT_TRUE(env->LocalTempFilename(&dump_dir));
  options.set_xla_dump_to(dump_dir);
  options.set_xla_enable_dumping(true);
  config.set_debug_options(options);
  const char* kModuleStr = R"(
    HloModule m
    test {
      ROOT c = s32[] constant(42)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  std::string contents = "async_content";
  DumpToFileInDirAsync(*m, "prefix", "suffix", contents);
  DrainAsyncDumpWriter();

  std::vector<std::string> matches;
  ASSERT_OK(
      env->GetMatchingPaths(tsl::io::JoinPath(dump_dir, "*suffix*"), &matches));
  ASSERT_EQ(matches.size(), 1);
  std::string read_contents;
  ASSERT_OK(tsl::ReadFileToString(env, matches[0], &read_contents));
  EXPECT_EQ(read_contents, contents);
}

TEST(DumpHloIfEnabled, CompactGte) {
  HloModuleConfig config;
  DebugOptions options = GetDebugOptionsFromFlags();
  auto env = tsl::Env::Default();
  std::string dump_dir;
  EXPECT_TRUE(env->LocalTempFilename(&dump_dir));
  options.set_xla_dump_to(dump_dir);
  options.set_xla_dump_hlo_as_text(true);
  options.set_xla_dump_compact_gte(true);
  config.set_debug_options(options);
  const char* kModuleStr = R"(
    HloModule m
    test {
      p0 = (f32[10], f32[20]) parameter(0)
      gte0 = f32[10] get-tuple-element(p0), index=0
      gte1 = f32[20] get-tuple-element(p0), index=1
      ROOT out = (f32[10], f32[20]) tuple(gte0, gte1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));
  std::string dump_name = "dump";
  auto paths = DumpHloModuleIfEnabled(*m, dump_name);
  DrainAsyncDumpWriter();
  EXPECT_EQ(paths.size(), 2);
  std::string data;
  EXPECT_TRUE(ReadFileToString(env, paths[0], &data).ok());
  EXPECT_FALSE(absl::StrContains(data, "get-tuple-element"));
  EXPECT_TRUE(absl::StrContains(data, "%p0#0"));
  EXPECT_TRUE(absl::StrContains(data, "%p0#1"));
}

class DumpModuleFilterTest : public ::testing::Test {
 protected:
  void SetUp() override {
    env_ = tsl::Env::Default();
    ASSERT_TRUE(env_->LocalTempFilename(&dump_dir_));
    options_ = GetDebugOptionsFromFlags();
    options_.set_xla_dump_to(dump_dir_);
    options_.set_xla_dump_hlo_as_text(true);
  }

  bool Run(absl::string_view module_re) {
    options_.set_xla_dump_hlo_module_re(module_re);
    HloModuleConfig config;
    config.set_debug_options(options_);
    auto m_or_status = ParseAndReturnUnverifiedModule(kModuleStr, config);
    if (!m_or_status.ok()) {
      return false;
    }
    auto m = std::move(m_or_status).value();

    bool hlo_dumped = !DumpHloModuleIfEnabled(*m, "dump").empty();

    HloModuleProto proto;
    proto.set_name("my_proto");
    DumpPerModuleProtobufToFile(*m, proto, options_, "my_name");
    DrainAsyncDumpWriter();

    std::vector<std::string> matches;
    if (!env_->GetMatchingPaths(tsl::io::JoinPath(dump_dir_, "*my_name*"),
                                &matches)
             .ok()) {
      return false;
    }
    bool proto_dumped = !matches.empty();

    return hlo_dumped && proto_dumped;
  }

  tsl::Env* env_;
  std::string dump_dir_;
  DebugOptions options_;
  const char* const kModuleStr = R"(
    HloModule my_module
    test {
      p0 = s32[11] parameter(0)
      ROOT x = s32[11] negate(p0)
    }
  )";
};

TEST_F(DumpModuleFilterTest, DisablesDumpWhenFilterDoesNotMatch) {
  EXPECT_FALSE(Run("other_module"));
}

TEST_F(DumpModuleFilterTest, EnablesDumpWhenFilterMatches) {
  EXPECT_TRUE(Run("my_.*"));
}

TEST(DumpEmitterFilterTest, EmitterFilterControlsDumping) {
  DebugOptions options;
  EXPECT_FALSE(DumpingEnabledForEmitter("llvm", options));
  EXPECT_FALSE(DumpingEnabledForEmitter("ptx", options));

  options.set_xla_dump_emitter_re("llvm");
  EXPECT_TRUE(DumpingEnabledForEmitter("llvm", options));
  EXPECT_FALSE(DumpingEnabledForEmitter("ptx", options));

  options.set_xla_dump_emitter_re("ptx");
  EXPECT_FALSE(DumpingEnabledForEmitter("llvm", options));
  EXPECT_TRUE(DumpingEnabledForEmitter("ptx", options));

  options.set_xla_dump_emitter_re("llvm|ptx");
  EXPECT_TRUE(DumpingEnabledForEmitter("llvm", options));
  EXPECT_TRUE(DumpingEnabledForEmitter("ptx", options));

  options.set_xla_dump_emitter_re(".*");
  EXPECT_TRUE(DumpingEnabledForEmitter("llvm", options));
  EXPECT_TRUE(DumpingEnabledForEmitter("ptx", options));
  EXPECT_TRUE(DumpingEnabledForEmitter("triton-fusion", options));
}

TEST(DumpTest, FilenameForSanitizesPathComponents) {
  std::string filename =
      FilenameFor(1, "/../../evil_module", "pre/fix", "suf\\fix[0] ");
  EXPECT_FALSE(absl::StrContains(filename, "/"));
  EXPECT_FALSE(absl::StrContains(filename, "\\"));
  EXPECT_FALSE(absl::StrContains(filename, "["));
  EXPECT_FALSE(absl::StrContains(filename, "]"));
  EXPECT_FALSE(absl::StrContains(filename, " "));
  EXPECT_THAT(filename, HasSubstr("pre_fix."));
  EXPECT_THAT(filename, HasSubstr("._.._.._evil_module"));
  EXPECT_THAT(filename, HasSubstr(".suf_fix_0__"));

  std::string truncated =
      FilenameFor(1, std::string(300, '/'), "pre/fix", "suf/fix");
  EXPECT_FALSE(absl::StrContains(truncated, "/"));
  EXPECT_THAT(truncated, HasSubstr("pre_fix.module_0001"));
  EXPECT_THAT(truncated, HasSubstr(".suf_fix"));
}

TEST(DumpTest, DumpToFileInDirUsesDebugOptionsOverride) {
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory temp_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  tsl::Env* env = tsl::Env::Default();
  std::string compile_dir = tsl::io::JoinPath(temp_dir.path(), "compile");
  std::string override_dir = tsl::io::JoinPath(temp_dir.path(), "override");
  ASSERT_OK(env->CreateDir(compile_dir));
  ASSERT_OK(env->CreateDir(override_dir));

  HloModuleConfig config;
  DebugOptions compile_options = GetDebugOptionsFromFlags();
  compile_options.set_xla_dump_to(compile_dir);
  compile_options.set_xla_dump_hlo_to_subfolder(false);
  config.set_debug_options(compile_options);
  constexpr absl::string_view kModuleStr = R"(
    HloModule my_module
    ENTRY main {
      p0 = s32[4] parameter(0)
      ROOT x = s32[4] negate(p0)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));

  DebugOptions override_options = GetDebugOptionsFromFlags();
  override_options.set_xla_dump_to(override_dir);
  override_options.set_xla_dump_hlo_to_subfolder(true);

  DumpToFileInDir(*module, /*file_prefix=*/"", "snapshot.1.pb", "payload",
                  &override_options);

  std::vector<std::string> compile_paths;
  ASSERT_OK(env->GetMatchingPaths(tsl::io::JoinPath(compile_dir, "*"),
                                  &compile_paths));
  EXPECT_THAT(compile_paths, IsEmpty());

  std::vector<std::string> override_paths;
  ASSERT_OK(env->GetMatchingPaths(
      tsl::io::JoinPath(override_dir, "my_module", "*", "*.snapshot.1.pb"),
      &override_paths));
  ASSERT_THAT(override_paths, SizeIs(1));
  std::string contents;
  ASSERT_OK(tsl::ReadFileToString(env, override_paths[0], &contents));
  EXPECT_EQ(contents, "payload");
}

}  // namespace
}  // namespace xla
