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

#include "xla/debug_options_flags.h"

#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"
#include "google/protobuf/descriptor.h"
#include "xla/parse_flags_from_env.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/util/command_line_flags.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/protobuf.h"

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

namespace xla {
namespace {

TEST(DebugOptions, GetDebugOptionsFromProtoAndFlags_WithEmptyProto) {
  int* pargc;
  std::vector<char*>* pargv;
  ResetFlagsFromEnvForTesting("XLA_FLAGS", &pargc, &pargv);
  tsl::setenv("XLA_FLAGS", "--xla_cpu_enable_fast_math=true", 1);

  DebugOptions empty_options;
  DebugOptions options = GetDebugOptionsFromProtoAndFlags(&empty_options);
  EXPECT_TRUE(options.xla_cpu_enable_fast_math());
}

TEST(DebugOptions, GetDebugOptionsFromProtoAndFlags_WithExistingProto) {
  int* pargc;
  std::vector<char*>* pargv;
  ResetFlagsFromEnvForTesting("XLA_FLAGS", &pargc, &pargv);

  DebugOptions proto_options;
  proto_options.set_xla_cpu_enable_fast_math(false);
  proto_options.set_xla_backend_optimization_level(1);

  tsl::setenv("XLA_FLAGS", "--xla_cpu_enable_fast_math=true", 1);
  DebugOptions options = GetDebugOptionsFromProtoAndFlags(&proto_options);

  EXPECT_TRUE(options.xla_cpu_enable_fast_math());
  EXPECT_EQ(options.xla_backend_optimization_level(), 1);
}

TEST(DebugOptions, GetDebugOptionsFromProtoAndFlags_PtxCompilerExtraFlags) {
  int* pargc;
  std::vector<char*>* pargv;
  ResetFlagsFromEnvForTesting("XLA_FLAGS", &pargc, &pargv);

  // Needed to avoid using globally-set and cached flags set by other tests.
  DebugOptions empty_options;
  tsl::setenv("XLA_FLAGS",
              "--xla_gpu_ptx_compiler_extra_flags='--maxntid=8,8,8 "
              "--register-usage-level=10'",
              1);

  DebugOptions options = GetDebugOptionsFromProtoAndFlags(&empty_options);
  EXPECT_THAT(options.xla_gpu_ptx_compiler_extra_flags(),
              ElementsAre("--maxntid=8,8,8", "--register-usage-level=10"));
}

TEST(DebugOptions, CommandBufferUpdateModeDefaultsToAlwaysUpdate) {
  EXPECT_EQ(
      DefaultDebugOptionsIgnoringFlags().xla_gpu_command_buffer_update_mode(),
      DebugOptions::ALWAYS_UPDATE);
}

TEST(DebugOptions, CommandBufferKeepCollectivesOutOfOutputsIsUnsetByDefault) {
  // Unset lets the GPU compiler enable it only with collective command buffers
  // and the SKIP_TEMP or SKIP_PROFILED update mode.
  DebugOptions options = DefaultDebugOptionsIgnoringFlags();
  EXPECT_FALSE(
      options.has_xla_gpu_command_buffer_keep_collectives_out_of_outputs());
  EXPECT_FALSE(
      options.xla_gpu_command_buffer_keep_collectives_out_of_outputs());
}

TEST(DebugOptions,
     SchedulerMemoryFencingDefaultsToAutomaticWithOneSlackWindow) {
  EXPECT_EQ(
      DefaultDebugOptionsIgnoringFlags()
          .xla_gpu_experimental_scheduler_memory_fencing_threshold_bytes(),
      0);
  EXPECT_EQ(DefaultDebugOptionsIgnoringFlags()
                .xla_gpu_experimental_scheduler_memory_fencing_slack_windows(),
            1);
}

TEST(DebugOptions, CommandBufferUpdateModesParseFromFlags) {
  for (const auto& [name, expected] : std::vector<
           std::pair<const char*, DebugOptions::CommandBufferUpdateMode>>{
           {"ALWAYS_UPDATE", DebugOptions::ALWAYS_UPDATE},
           {"SKIP_TEMP", DebugOptions::SKIP_TEMP},
           {"SKIP_PROFILED", DebugOptions::SKIP_PROFILED}}) {
    int* pargc;
    std::vector<char*>* pargv;
    ResetFlagsFromEnvForTesting("XLA_FLAGS", &pargc, &pargv);
    std::string flag = "--xla_gpu_command_buffer_update_mode=";
    flag += name;
    tsl::setenv("XLA_FLAGS", flag.c_str(), 1);

    DebugOptions proto_options;
    DebugOptions options = GetDebugOptionsFromProtoAndFlags(&proto_options);

    EXPECT_EQ(options.xla_gpu_command_buffer_update_mode(), expected);
  }
}

TEST(DebugOptions, TempBufferModeDefaultsToIsolateTempsFromNonDonatedOutputs) {
  EXPECT_EQ(DefaultDebugOptionsIgnoringFlags()
                .xla_gpu_experimental_temp_buffer_mode(),
            DebugOptions::ISOLATE_TEMPS_FROM_NON_DONATED_OUTPUTS);
}

struct TempBufferModeFlagTestParam {
  std::string name;
  std::string flag_value;
  DebugOptions::TempBufferMode expected;
};

class TempBufferModeFlagTest
    : public ::testing::TestWithParam<TempBufferModeFlagTestParam> {};

TEST_P(TempBufferModeFlagTest, ParsesFromFlags) {
  int* pargc;
  std::vector<char*>* pargv;
  ResetFlagsFromEnvForTesting("XLA_FLAGS", &pargc, &pargv);
  std::string flag =
      "--xla_gpu_experimental_temp_buffer_mode=" + GetParam().flag_value;
  tsl::setenv("XLA_FLAGS", flag.c_str(), 1);

  DebugOptions proto_options;
  DebugOptions options = GetDebugOptionsFromProtoAndFlags(&proto_options);

  EXPECT_EQ(options.xla_gpu_experimental_temp_buffer_mode(),
            GetParam().expected);
  tsl::unsetenv("XLA_FLAGS");
}

INSTANTIATE_TEST_SUITE_P(
    DebugOptions, TempBufferModeFlagTest,
    ::testing::Values(
        TempBufferModeFlagTestParam{"TempsMayShareOutputs",
                                    "TEMPS_MAY_SHARE_OUTPUTS",
                                    DebugOptions::TEMPS_MAY_SHARE_OUTPUTS},
        TempBufferModeFlagTestParam{
            "IsolateTempsFromAllOutputs", "ISOLATE_TEMPS_FROM_ALL_OUTPUTS",
            DebugOptions::ISOLATE_TEMPS_FROM_ALL_OUTPUTS},
        TempBufferModeFlagTestParam{
            "IsolateTempsFromNonDonatedOutputs",
            "ISOLATE_TEMPS_FROM_NON_DONATED_OUTPUTS",
            DebugOptions::ISOLATE_TEMPS_FROM_NON_DONATED_OUTPUTS},
        TempBufferModeFlagTestParam{
            "IsolateTempsFromNonDonatedOutputsLowercase",
            "isolate_temps_from_non_donated_outputs",
            DebugOptions::ISOLATE_TEMPS_FROM_NON_DONATED_OUTPUTS}),
    [](const ::testing::TestParamInfo<TempBufferModeFlagTestParam>& info) {
      return info.param.name;
    });

TEST(DebugOptions, TempBufferModeUnspecifiedRejectedByFlags) {
  DebugOptions opts = DefaultDebugOptionsIgnoringFlags();
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  std::vector<std::string> args = {
      "--xla_gpu_experimental_temp_buffer_mode=TEMP_BUFFER_MODE_UNSPECIFIED"};
  EXPECT_FALSE(tsl::Flags::Parse(args, flags));
}

TEST(DebugOptions, RemovedCommandBufferUpdateModesRejectedByTextProto) {
  for (const char* name : {"DYNAMIC_ALLOCATE", "VMM_PERSISTENT_TEMP",
                           "NEVER_UPDATE", "CAPTURE_CMD_NEVER_UPDATE"}) {
    DebugOptions options;
    std::string text = "xla_gpu_command_buffer_update_mode: ";
    text += name;
    EXPECT_FALSE(tsl::protobuf::TextFormat::ParseFromString(text, &options));
  }
}

TEST(DebugOptionsDeathTest, RemovedCommandBufferUpdateModesRejectedByFlags) {
  for (const char* name : {"DYNAMIC_ALLOCATE", "VMM_PERSISTENT_TEMP",
                           "NEVER_UPDATE", "CAPTURE_CMD_NEVER_UPDATE"}) {
    int* pargc;
    std::vector<char*>* pargv;
    ResetFlagsFromEnvForTesting("XLA_FLAGS", &pargc, &pargv);
    std::string flag = "--xla_gpu_command_buffer_update_mode=";
    flag += name;
    tsl::setenv("XLA_FLAGS", flag.c_str(), 1);

    DebugOptions proto_options;
    EXPECT_DEATH((void)GetDebugOptionsFromProtoAndFlags(&proto_options),
                 "Flag parsing failed")
        << name;
    tsl::unsetenv("XLA_FLAGS");
  }
}

TEST(DebugOptions, AllFieldsHavePresence) {
  absl::flat_hash_set<std::string> fields_missing_presence;

  const tsl::protobuf::Descriptor* debug_options = DebugOptions::descriptor();
  for (int i = 0; i < debug_options->field_count(); ++i) {
    const tsl::protobuf::FieldDescriptor* field = debug_options->field(i);
    // Repeated fields don't technically have presence (no has_foo) but
    // foo().empty() is just as good.
    if (!field->is_repeated() && !field->has_presence()) {
      fields_missing_presence.insert(std::string(field->name()));
    }
  }

  EXPECT_THAT(fields_missing_presence, IsEmpty())
      << "All scalar fields in DebugOptions must have presence defined by "
         "being labeled `optional`.";
}

TEST(DebugOptions, EnableNcclSymmetricBuffersForCollectives) {
  int* pargc;
  std::vector<char*>* pargv;
  ResetFlagsFromEnvForTesting("XLA_FLAGS", &pargc, &pargv);

  DebugOptions empty_options;
  tsl::setenv("XLA_FLAGS",
              "--xla_enable_nccl_symmetric_buffers_for_collectives="
              "AllReduce:1024:f32,AllGather:2048:S32,ReduceScatter,all",
              1);

  DebugOptions options = GetDebugOptionsFromProtoAndFlags(&empty_options);
  ASSERT_EQ(options.xla_gpu_use_symmetric_memory_for_collectives_size(), 4);

  {
    const auto& filter =
        options.xla_gpu_use_symmetric_memory_for_collectives(0);
    EXPECT_EQ(filter.collective(), DebugOptions::ALLREDUCE);
    EXPECT_EQ(filter.max_size_bytes(), 1024);
    EXPECT_EQ(filter.op_type(), xla::F32);
  }
  {
    const auto& filter =
        options.xla_gpu_use_symmetric_memory_for_collectives(1);
    EXPECT_EQ(filter.collective(), DebugOptions::ALLGATHER);
    EXPECT_EQ(filter.max_size_bytes(), 2048);
    EXPECT_EQ(filter.op_type(), xla::S32);
  }
  {
    const auto& filter =
        options.xla_gpu_use_symmetric_memory_for_collectives(2);
    EXPECT_EQ(filter.collective(), DebugOptions::REDUCESCATTER);
    EXPECT_FALSE(filter.has_max_size_bytes());
    EXPECT_FALSE(filter.has_op_type());
  }
  {
    const auto& filter =
        options.xla_gpu_use_symmetric_memory_for_collectives(3);
    EXPECT_EQ(filter.collective(), DebugOptions::ALLCOLLECTIVES);
    EXPECT_FALSE(filter.has_max_size_bytes());
    EXPECT_FALSE(filter.has_op_type());
  }
}

// Helper that parses a single flag value using MakeDebugOptionsFlags and
// returns the resulting DebugOptions.  The flag is passed as "--name=value".
DebugOptions ParseCollectiveKernelsFlag(const std::string& value) {
  DebugOptions opts;
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  std::vector<std::string> flag_args = {
      "--xla_gpu_experimental_use_collective_kernels=" + value};
  EXPECT_TRUE(tsl::Flags::Parse(flag_args, flags));
  return opts;
}

// ---- xla_gpu_experimental_use_collective_kernels user-friendly name tests ---

TEST(DebugOptions, CollectiveKernelsFlagHyphenatedAllReduce) {
  DebugOptions opts = ParseCollectiveKernelsFlag("ALL_REDUCE");
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
              ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_REDUCE));
}

TEST(DebugOptions, CollectiveKernelsFlagUnderscoreAllReduce) {
  DebugOptions opts = ParseCollectiveKernelsFlag("all_reduce");
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
              ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_REDUCE));
}

TEST(DebugOptions, CollectiveKernelsFlagHyphenatedAllGather) {
  DebugOptions opts = ParseCollectiveKernelsFlag("ALL_GATHER");
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
              ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_GATHER));
}

TEST(DebugOptions, CollectiveKernelsFlagUnderscoreAllGather) {
  DebugOptions opts = ParseCollectiveKernelsFlag("all_gather");
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
              ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_GATHER));
}

TEST(DebugOptions, CollectiveKernelsFlagAllToAll) {
  DebugOptions opts = ParseCollectiveKernelsFlag("ALL_TO_ALL");
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
              ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_TO_ALL));
}

TEST(DebugOptions, CollectiveKernelsFlagBothHyphenated) {
  DebugOptions opts = ParseCollectiveKernelsFlag("ALL_REDUCE,ALL_GATHER");
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
              ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_REDUCE,
                          DebugOptions::COLLECTIVE_KERNEL_ALL_GATHER));
}

TEST(DebugOptions, CollectiveKernelsFlagFullEnumName) {
  DebugOptions opts =
      ParseCollectiveKernelsFlag("COLLECTIVE_KERNEL_ALL_REDUCE");
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
              ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_REDUCE));
}

TEST(DebugOptions, CollectiveKernelsFlagShortEnumNameUppercase) {
  DebugOptions opts = ParseCollectiveKernelsFlag("ALL_REDUCE");
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
              ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_REDUCE));
}

TEST(DebugOptions, CollectiveKernelsFlagAllCollectives) {
  DebugOptions opts = ParseCollectiveKernelsFlag("ALL_COLLECTIVES");
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
              ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_COLLECTIVES));
}

TEST(DebugOptions, CollectiveKernelsFlagLowercaseAllCollectives) {
  DebugOptions opts = ParseCollectiveKernelsFlag("all_collectives");
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
              ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_COLLECTIVES));
}

TEST(DebugOptions, CollectiveKernelsFlagFullEnumNameAllCollectives) {
  DebugOptions opts =
      ParseCollectiveKernelsFlag("COLLECTIVE_KERNEL_ALL_COLLECTIVES");
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
              ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_COLLECTIVES));
}

TEST(DebugOptions, CollectiveKernelsFlagEmptyDisablesAll) {
  DebugOptions opts = ParseCollectiveKernelsFlag("");
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(), IsEmpty());
}

TEST(DebugOptions, CollectiveKernelsFlagIncrementalAdd) {
  // Start with all-reduce (from default), then add all-gather via +.
  DebugOptions opts;
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  // First parse: set to all-reduce only.
  {
    std::vector<std::string> flag_args = {
        "--xla_gpu_experimental_use_collective_kernels=ALL_REDUCE"};
    EXPECT_TRUE(tsl::Flags::Parse(flag_args, flags));
  }
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
              ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_REDUCE));
  // Second parse: incrementally add all-gather.
  {
    std::vector<std::string> flag_args = {
        "--xla_gpu_experimental_use_collective_kernels=+ALL_GATHER"};
    EXPECT_TRUE(tsl::Flags::Parse(flag_args, flags));
  }
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
              ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_REDUCE,
                          DebugOptions::COLLECTIVE_KERNEL_ALL_GATHER));
}

TEST(DebugOptions, CollectiveKernelsFlagIncrementalRemove) {
  // Start with both, then remove all-reduce via -.
  DebugOptions opts;
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  // First parse: set to both.
  {
    std::vector<std::string> flag_args = {
        "--xla_gpu_experimental_use_collective_kernels=ALL_REDUCE,ALL_GATHER"};
    EXPECT_TRUE(tsl::Flags::Parse(flag_args, flags));
  }
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
              ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_REDUCE,
                          DebugOptions::COLLECTIVE_KERNEL_ALL_GATHER));
  // Second parse: incrementally remove all-reduce.
  {
    std::vector<std::string> flag_args = {
        "--xla_gpu_experimental_use_collective_kernels=-ALL_REDUCE"};
    EXPECT_TRUE(tsl::Flags::Parse(flag_args, flags));
  }
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
              ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_GATHER));
}

TEST(DebugOptions, CollectivePeerOpRewritesFlagDefaultAndParsing) {
  DebugOptions opts = DefaultDebugOptionsIgnoringFlags();
  EXPECT_FALSE(opts.xla_gpu_experimental_collective_peer_op_rewrites());
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  std::vector<std::string> flag_args = {
      "--xla_gpu_experimental_collective_peer_op_rewrites=true"};
  EXPECT_TRUE(tsl::Flags::Parse(flag_args, flags));
  EXPECT_TRUE(opts.xla_gpu_experimental_collective_peer_op_rewrites());
}

TEST(DebugOptions, CollectiveKernelsFlagNoDuplicates) {
  // Parsing the same value twice should not produce duplicates.
  DebugOptions opts;
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  for (int i = 0; i < 2; ++i) {
    std::vector<std::string> flag_args = {
        "--xla_gpu_experimental_use_collective_kernels=+ALL_REDUCE"};
    EXPECT_TRUE(tsl::Flags::Parse(flag_args, flags));
  }
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
              ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_REDUCE));
}

TEST(DebugOptions,
     AllReduceOneShotKernelFlagFalseAfterClearingCollectiveKernels) {
  DebugOptions opts = DefaultDebugOptionsIgnoringFlags();
  ASSERT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
              ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_REDUCE));
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  std::vector<std::string> flag_args = {
      "--xla_gpu_experimental_use_collective_kernels=",
      "--xla_gpu_unsupported_use_all_reduce_one_shot_kernel=false"};
  EXPECT_TRUE(tsl::Flags::Parse(flag_args, flags));
  EXPECT_THAT(flag_args, IsEmpty());
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(), IsEmpty());
}

TEST(DebugOptions, AllReduceOneShotKernelFlagFalseRepeatedIsIdempotent) {
  DebugOptions opts = DefaultDebugOptionsIgnoringFlags();
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  std::vector<std::string> flag_args = {
      "--xla_gpu_unsupported_use_all_reduce_one_shot_kernel=false",
      "--xla_gpu_unsupported_use_all_reduce_one_shot_kernel=false"};
  EXPECT_TRUE(tsl::Flags::Parse(flag_args, flags));
  EXPECT_THAT(flag_args, IsEmpty());
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(), IsEmpty());
}

TEST(DebugOptions, AllReduceOneShotKernelFlagToggleAndIdempotentEnable) {
  DebugOptions opts = DefaultDebugOptionsIgnoringFlags();
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  {
    std::vector<std::string> flag_args = {
        "--xla_gpu_unsupported_use_all_reduce_one_shot_kernel=false"};
    EXPECT_TRUE(tsl::Flags::Parse(flag_args, flags));
    EXPECT_THAT(flag_args, IsEmpty());
    EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(), IsEmpty());
  }
  {
    std::vector<std::string> flag_args = {
        "--xla_gpu_unsupported_use_all_reduce_one_shot_kernel=true",
        "--xla_gpu_unsupported_use_all_reduce_one_shot_kernel=true"};
    EXPECT_TRUE(tsl::Flags::Parse(flag_args, flags));
    EXPECT_THAT(flag_args, IsEmpty());
    EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
                ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_REDUCE));
  }
}

TEST(DebugOptions, AllReduceOneShotKernelFlagFalsePreservesOtherKernels) {
  DebugOptions opts;
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  std::vector<std::string> flag_args = {
      "--xla_gpu_experimental_use_collective_kernels=ALL_REDUCE,ALL_GATHER",
      "--xla_gpu_unsupported_use_all_reduce_one_shot_kernel=false",
      "--xla_gpu_unsupported_use_all_reduce_one_shot_kernel=false"};
  EXPECT_TRUE(tsl::Flags::Parse(flag_args, flags));
  EXPECT_THAT(flag_args, IsEmpty());
  EXPECT_THAT(opts.xla_gpu_experimental_use_collective_kernels(),
              ElementsAre(DebugOptions::COLLECTIVE_KERNEL_ALL_GATHER));
}

// -------------------------------------------------------------------------
// xla_gpu_hlo_custom_call_allowlist flag/proto tests
// (feature: XLA:GPU custom-call AOT allowlist enforcement).
// -------------------------------------------------------------------------

// Helper that parses a single --xla_gpu_hlo_custom_call_allowlist value using
// MakeDebugOptionsFlags and returns the resulting DebugOptions.
DebugOptions ParseAotAllowlistFlag(const std::string& value) {
  DebugOptions opts;
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  std::vector<std::string> flag_args = {"--xla_gpu_hlo_custom_call_allowlist=" +
                                        value};
  EXPECT_TRUE(tsl::Flags::Parse(flag_args, flags));
  return opts;
}

// UT-7: comma-separated values are split into individual allowlist entries.
TEST(DebugOptions, HloCustomCallAllowlistFlagCommaSplit) {
  DebugOptions opts = ParseAotAllowlistFlag("target_a,target_b,target_c");
  EXPECT_THAT(opts.xla_gpu_hlo_custom_call_allowlist(),
              ElementsAre("target_a", "target_b", "target_c"));
}

// UT-7: a single value produces a single allowlist entry.
TEST(DebugOptions, HloCustomCallAllowlistFlagSingleValue) {
  DebugOptions opts = ParseAotAllowlistFlag("only_target");
  EXPECT_THAT(opts.xla_gpu_hlo_custom_call_allowlist(),
              ElementsAre("only_target"));
}

// UT-7: the empty flag value leaves the allowlist empty (feature disabled).
TEST(DebugOptions, HloCustomCallAllowlistFlagEmptyIsDisabled) {
  DebugOptions opts = ParseAotAllowlistFlag("");
  EXPECT_THAT(opts.xla_gpu_hlo_custom_call_allowlist(), IsEmpty());
}

// UT-7: empty tokens (from absl::SkipEmpty) are dropped during parsing.
TEST(DebugOptions, HloCustomCallAllowlistFlagSkipsEmptyTokens) {
  DebugOptions opts = ParseAotAllowlistFlag("a,,b,");
  EXPECT_THAT(opts.xla_gpu_hlo_custom_call_allowlist(), ElementsAre("a", "b"));
}

// UT-7: surrounding whitespace around each token is trimmed, and
// whitespace-only tokens are dropped, so "a, b , ,c" yields exactly {a,b,c}.
TEST(DebugOptions, HloCustomCallAllowlistFlagTrimsWhitespace) {
  DebugOptions opts = ParseAotAllowlistFlag("a, b , ,c");
  EXPECT_THAT(opts.xla_gpu_hlo_custom_call_allowlist(),
              ElementsAre("a", "b", "c"));
}

// UT-7: repeated flag occurrences accumulate (setter appends, never clears).
TEST(DebugOptions, HloCustomCallAllowlistFlagRepeatedAccumulates) {
  DebugOptions opts;
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  std::vector<std::string> first = {"--xla_gpu_hlo_custom_call_allowlist=a,b"};
  std::vector<std::string> second = {"--xla_gpu_hlo_custom_call_allowlist=c"};
  EXPECT_TRUE(tsl::Flags::Parse(first, flags));
  EXPECT_TRUE(tsl::Flags::Parse(second, flags));
  EXPECT_THAT(opts.xla_gpu_hlo_custom_call_allowlist(),
              ElementsAre("a", "b", "c"));
}

// UT-8: the repeated proto field (id 537) survives a serialize/parse
// round-trip, confirming the field id does not collide and set/get works as
// expected.
TEST(DebugOptions, HloCustomCallAllowlistProtoRoundTrip) {
  DebugOptions opts;
  opts.add_xla_gpu_hlo_custom_call_allowlist("foo");
  opts.add_xla_gpu_hlo_custom_call_allowlist("bar");

  std::string wire;
  ASSERT_TRUE(opts.SerializeToString(&wire));

  DebugOptions parsed;
  ASSERT_TRUE(parsed.ParseFromString(wire));
  EXPECT_THAT(parsed.xla_gpu_hlo_custom_call_allowlist(),
              ElementsAre("foo", "bar"));
}

// -------------------------------------------------------------------------
// xla_disable_hlo_passes / xla_enable_hlo_passes_only flag setter tests
// (feature: richer entry syntax with occurrence / scope / pass_id).
// -------------------------------------------------------------------------

// Helper that parses a single --xla_disable_hlo_passes value and returns the
// parse result together with the resulting DebugOptions.
std::pair<bool, DebugOptions> ParseDisableHloPassesFlag(
    const std::string& value) {
  DebugOptions opts;
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  std::vector<std::string> flag_args = {"--xla_disable_hlo_passes=" + value};
  bool ok = tsl::Flags::Parse(flag_args, flags);
  return {ok, opts};
}

std::pair<bool, DebugOptions> ParseEnableHloPassesOnlyFlag(
    const std::string& value) {
  DebugOptions opts;
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  std::vector<std::string> flag_args = {"--xla_enable_hlo_passes_only=" +
                                        value};
  bool ok = tsl::Flags::Parse(flag_args, flags);
  return {ok, opts};
}

// All five supported entry formats parse successfully.
TEST(DebugOptions, DisableHloPassesRichSyntaxIsAccepted) {
  auto [ok, opts] = ParseDisableHloPassesFlag(
      "algsimp,algsimp:2,simplification/algsimp,simplification/algsimp:2,@42");
  EXPECT_TRUE(ok);
  EXPECT_THAT(opts.xla_disable_hlo_passes(),
              ElementsAre("algsimp", "algsimp:2", "simplification/algsimp",
                          "simplification/algsimp:2", "@42"));
}

TEST(DebugOptions, EnableHloPassesOnlyRichSyntaxIsAccepted) {
  auto [ok, opts] = ParseEnableHloPassesOnlyFlag("simplification/algsimp:2,@7");
  EXPECT_TRUE(ok);
  EXPECT_THAT(opts.xla_enable_hlo_passes_only(),
              ElementsAre("simplification/algsimp:2", "@7"));
}

// Malformed entries are rejected at flag-parse time.
TEST(DebugOptions, DisableHloPassesRejectsMalformedEntries) {
  EXPECT_FALSE(ParseDisableHloPassesFlag("@notanumber").first);
  EXPECT_FALSE(ParseDisableHloPassesFlag("algsimp:notanumber").first);
  EXPECT_FALSE(ParseEnableHloPassesOnlyFlag("@").first);
}

TEST(DebugOptions, DeduplicateBackendConfigsMinSizeDefaultIsMaxInt) {
  DebugOptions opts = DefaultDebugOptionsIgnoringFlags();
  EXPECT_EQ(opts.xla_deduplicate_backend_configs_min_size(),
            std::numeric_limits<int64_t>::max());
}

TEST(DebugOptions, DeduplicateBackendConfigsMinSizeFlagsParsing) {
  DebugOptions opts;
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  std::vector<std::string> flag_args = {
      "--xla_deduplicate_backend_configs_min_size=128"};
  EXPECT_TRUE(tsl::Flags::Parse(flag_args, flags));
  EXPECT_EQ(opts.xla_deduplicate_backend_configs_min_size(), 128);
}

TEST(DebugOptions, DeterministicOpsTriton) {
  DebugOptions opts = DefaultDebugOptionsIgnoringFlags();
  EXPECT_EQ(opts.xla_gpu_experimental_deterministic_ops_triton(),
            DebugOptions::DETERMINISTIC_OPS_TRITON_MODE_OFF);

  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  auto parse = [&](std::string value) {
    std::vector<std::string> args = {
        "--xla_gpu_experimental_deterministic_ops_triton=" + value};
    return tsl::Flags::Parse(args, flags);
  };

  EXPECT_TRUE(parse("unchecked"));
  EXPECT_EQ(opts.xla_gpu_experimental_deterministic_ops_triton(),
            DebugOptions::DETERMINISTIC_OPS_TRITON_MODE_UNCHECKED);

  EXPECT_TRUE(parse("off"));
  EXPECT_EQ(opts.xla_gpu_experimental_deterministic_ops_triton(),
            DebugOptions::DETERMINISTIC_OPS_TRITON_MODE_OFF);

  EXPECT_FALSE(parse("unset"));
  EXPECT_FALSE(parse("invalid"));
}

TEST(DebugOptions, AutotuneCacheRequireStrictCodegenMatchDefaultIsFalse) {
  DebugOptions opts = DefaultDebugOptionsIgnoringFlags();
  EXPECT_FALSE(opts.xla_autotune_cache_require_strict_codegen_match());
}

TEST(DebugOptions, AutotuneCacheRequireStrictCodegenMatchFlagsParsing) {
  DebugOptions opts;
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  std::vector<std::string> flag_args = {
      "--xla_autotune_cache_require_strict_codegen_match=true"};
  EXPECT_TRUE(tsl::Flags::Parse(flag_args, flags));
  EXPECT_TRUE(opts.xla_autotune_cache_require_strict_codegen_match());
}

TEST(DebugOptions,
     ExperimentalUseAutotuneCacheAlsoForDeterministicOpsDefaultIsFalse) {
  const DebugOptions opts = DefaultDebugOptionsIgnoringFlags();
  const bool use_cache =
      opts.xla_gpu_experimental_use_autotune_cache_also_for_deterministic_ops();
  EXPECT_FALSE(use_cache);
}

TEST(DebugOptions,
     ExperimentalUseAutotuneCacheAlsoForDeterministicOpsFlagsParsing) {
  DebugOptions opts = DefaultDebugOptionsIgnoringFlags();
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  std::vector<std::string> flag_args = {
      "--xla_gpu_experimental_use_autotune_cache_also_for_deterministic_ops="
      "true"};
  EXPECT_TRUE(tsl::Flags::Parse(flag_args, flags));
  const bool use_cache =
      opts.xla_gpu_experimental_use_autotune_cache_also_for_deterministic_ops();
  EXPECT_TRUE(use_cache);
}

TEST(DebugOptions, ResetFlagValuesPreservesCudaDataDirFromEnv) {
  // Allocates the process-wide flags before the reset under test.
  (void)GetDebugOptionsFromFlags();
  tsl::setenv("XLA_FLAGS", "--xla_gpu_cuda_data_dir=/custom/cuda/dir", 1);

  ResetFlagValues();
  ParseDebugOptionFlagsFromEnv(/*reset_envvar=*/true);

  EXPECT_EQ(GetDebugOptionsFromFlags().xla_gpu_cuda_data_dir(),
            "/custom/cuda/dir");

  tsl::unsetenv("XLA_FLAGS");
  ResetFlagValues();
  ParseDebugOptionFlagsFromEnv(/*reset_envvar=*/true);
}
TEST(DebugOptions, XlaCpuMaxIsaDefaultIsEmpty) {
  EXPECT_EQ(DefaultDebugOptionsIgnoringFlags().xla_cpu_max_isa(), "");
}

TEST(DebugOptions, ExecutionWarnStuckTimeoutFlagsParsing) {
  DebugOptions opts = DefaultDebugOptionsIgnoringFlags();
  EXPECT_EQ(opts.xla_gpu_execution_warn_stuck_timeout(), "");
  EXPECT_EQ(opts.xla_gpu_device_execution_warn_stuck_timeout(), "");

  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  std::vector<std::string> flag_args = {
      "--xla_gpu_execution_warn_stuck_timeout=15s",
      "--xla_gpu_device_execution_warn_stuck_timeout=30s"};
  EXPECT_TRUE(tsl::Flags::Parse(flag_args, flags));
  EXPECT_EQ(opts.xla_gpu_execution_warn_stuck_timeout(), "15s");
  EXPECT_EQ(opts.xla_gpu_device_execution_warn_stuck_timeout(), "30s");

  std::vector<std::string> inf_args = {
      "--xla_gpu_execution_warn_stuck_timeout=inf",
      "--xla_gpu_device_execution_warn_stuck_timeout=inf"};
  EXPECT_TRUE(tsl::Flags::Parse(inf_args, flags));
  EXPECT_EQ(opts.xla_gpu_execution_warn_stuck_timeout(), "inf");
  EXPECT_EQ(opts.xla_gpu_device_execution_warn_stuck_timeout(), "inf");

  std::vector<std::string> empty_args = {
      "--xla_gpu_execution_warn_stuck_timeout=",
      "--xla_gpu_device_execution_warn_stuck_timeout="};
  EXPECT_TRUE(tsl::Flags::Parse(empty_args, flags));
  EXPECT_EQ(opts.xla_gpu_execution_warn_stuck_timeout(), "");
  EXPECT_EQ(opts.xla_gpu_device_execution_warn_stuck_timeout(), "");

  std::vector<std::string> zero_args = {
      "--xla_gpu_execution_warn_stuck_timeout=0s",
      "--xla_gpu_device_execution_warn_stuck_timeout=0s"};
  EXPECT_TRUE(tsl::Flags::Parse(zero_args, flags));
  EXPECT_EQ(opts.xla_gpu_execution_warn_stuck_timeout(), "0s");
  EXPECT_EQ(opts.xla_gpu_device_execution_warn_stuck_timeout(), "0s");

  for (const std::string& invalid : {"not_a_duration", "-5s", "-inf"}) {
    std::vector<std::string> invalid_warn_args = {
        "--xla_gpu_device_execution_warn_stuck_timeout=" + invalid};
    EXPECT_FALSE(tsl::Flags::Parse(invalid_warn_args, flags)) << invalid;
    std::vector<std::string> invalid_terminate_args = {
        "--xla_gpu_execution_terminate_timeout=" + invalid};
    EXPECT_FALSE(tsl::Flags::Parse(invalid_terminate_args, flags)) << invalid;
  }
}

TEST(DebugOptions, DefaultToAlgDotBf16ExplicitlySetIndicator) {
  int* pargc;
  std::vector<char*>* pargv;
  ResetFlagsFromEnvForTesting("XLA_FLAGS", &pargc, &pargv);
  tsl::unsetenv("XLA_FLAGS");

  DebugOptions default_opts = DefaultDebugOptionsIgnoringFlags();
  EXPECT_FALSE(default_opts.xla_gpu_default_to_alg_dot_bf16_bf16_f32());
  EXPECT_FALSE(default_opts.has_xla_gpu_unsupported_explicit_bf16_default());
  EXPECT_FALSE(default_opts.xla_gpu_unsupported_explicit_bf16_default());

  {
    ResetFlagsFromEnvForTesting("XLA_FLAGS", &pargc, &pargv);
    tsl::setenv("XLA_FLAGS", "--xla_gpu_default_to_alg_dot_bf16_bf16_f32=true",
                1);
    DebugOptions proto_opts = DefaultDebugOptionsIgnoringFlags();
    DebugOptions opts = GetDebugOptionsFromProtoAndFlags(&proto_opts);
    EXPECT_TRUE(opts.xla_gpu_default_to_alg_dot_bf16_bf16_f32());
    EXPECT_TRUE(opts.has_xla_gpu_unsupported_explicit_bf16_default());
    EXPECT_TRUE(opts.xla_gpu_unsupported_explicit_bf16_default());
  }

  {
    ResetFlagsFromEnvForTesting("XLA_FLAGS", &pargc, &pargv);
    tsl::setenv("XLA_FLAGS", "--xla_gpu_default_to_alg_dot_bf16_bf16_f32=false",
                1);
    DebugOptions proto_opts = DefaultDebugOptionsIgnoringFlags();
    DebugOptions opts = GetDebugOptionsFromProtoAndFlags(&proto_opts);
    EXPECT_FALSE(opts.xla_gpu_default_to_alg_dot_bf16_bf16_f32());
    EXPECT_TRUE(opts.has_xla_gpu_unsupported_explicit_bf16_default());
    EXPECT_TRUE(opts.xla_gpu_unsupported_explicit_bf16_default());
  }

  tsl::unsetenv("XLA_FLAGS");
  ResetFlagsFromEnvForTesting("XLA_FLAGS", &pargc, &pargv);
}

TEST(DebugOptions, ApplyLoadTimeDebugOptionsOverrides) {
  DebugOptions target = DefaultDebugOptionsIgnoringFlags();
  target.set_xla_llvm_enable_alias_scope_metadata(false);
  target.set_xla_dump_to("/compile/dump");
  target.set_xla_gpu_experimental_nccl_window_symmetric(false);
  target.set_xla_gpu_experimental_explicit_launch_ordering(false);
  target.set_xla_gpu_execution_warn_stuck_timeout("45s");
  target.set_xla_gpu_execution_terminate_timeout("123s");
  target.set_xla_gpu_device_execution_warn_stuck_timeout("90s");
  target.set_xla_gpu_device_execution_terminate_timeout("456s");
  target.set_xla_gpu_execution_progress_tracking(7);
  target.set_xla_gpu_executable_warn_stuck_timeout_seconds(99);
  target.set_xla_gpu_executable_terminate_timeout_seconds(199);

  // Bare DebugOptions leaves every target field untouched.
  ApplyLoadTimeDebugOptionsOverrides(DebugOptions(), target);
  EXPECT_FALSE(target.xla_llvm_enable_alias_scope_metadata());
  EXPECT_EQ(target.xla_dump_to(), "/compile/dump");
  EXPECT_FALSE(target.xla_gpu_experimental_nccl_window_symmetric());
  EXPECT_FALSE(target.xla_gpu_experimental_explicit_launch_ordering());
  EXPECT_EQ(target.xla_gpu_execution_warn_stuck_timeout(), "45s");
  EXPECT_EQ(target.xla_gpu_execution_terminate_timeout(), "123s");
  EXPECT_EQ(target.xla_gpu_device_execution_warn_stuck_timeout(), "90s");
  EXPECT_EQ(target.xla_gpu_device_execution_terminate_timeout(), "456s");
  EXPECT_EQ(target.xla_gpu_execution_progress_tracking(), 7);
  EXPECT_EQ(target.xla_gpu_executable_warn_stuck_timeout_seconds(), 99);
  EXPECT_EQ(target.xla_gpu_executable_terminate_timeout_seconds(), 199);

  // Explicit values overwrite all 10 load-time fields without touching others.
  DebugOptions load_time;
  load_time.set_xla_llvm_enable_alias_scope_metadata(true);
  load_time.set_xla_dump_to("/serve/dump");
  load_time.set_xla_gpu_experimental_nccl_window_symmetric(true);
  load_time.set_xla_gpu_experimental_explicit_launch_ordering(true);
  load_time.set_xla_gpu_execution_warn_stuck_timeout("150s");
  load_time.set_xla_gpu_execution_terminate_timeout("300s");
  load_time.set_xla_gpu_device_execution_warn_stuck_timeout("450s");
  load_time.set_xla_gpu_device_execution_terminate_timeout("600s");
  load_time.set_xla_gpu_execution_progress_tracking(5);
  load_time.set_xla_gpu_executable_warn_stuck_timeout_seconds(15);
  load_time.set_xla_gpu_executable_terminate_timeout_seconds(45);
  ApplyLoadTimeDebugOptionsOverrides(load_time, target);

  EXPECT_FALSE(target.xla_llvm_enable_alias_scope_metadata());
  EXPECT_EQ(target.xla_dump_to(), "/serve/dump");
  EXPECT_TRUE(target.xla_gpu_experimental_nccl_window_symmetric());
  EXPECT_TRUE(target.xla_gpu_experimental_explicit_launch_ordering());
  EXPECT_EQ(target.xla_gpu_execution_warn_stuck_timeout(), "150s");
  EXPECT_EQ(target.xla_gpu_execution_terminate_timeout(), "300s");
  EXPECT_EQ(target.xla_gpu_device_execution_warn_stuck_timeout(), "450s");
  EXPECT_EQ(target.xla_gpu_device_execution_terminate_timeout(), "600s");
  EXPECT_EQ(target.xla_gpu_execution_progress_tracking(), 5);
  EXPECT_EQ(target.xla_gpu_executable_warn_stuck_timeout_seconds(), 15);
  EXPECT_EQ(target.xla_gpu_executable_terminate_timeout_seconds(), 45);

  // Sticky-enable flags are copied only when true (explicit `false` does not
  // clear `true`).
  DebugOptions disable_sticky;
  disable_sticky.set_xla_gpu_experimental_nccl_window_symmetric(false);
  disable_sticky.set_xla_gpu_experimental_explicit_launch_ordering(false);
  ApplyLoadTimeDebugOptionsOverrides(disable_sticky, target);
  EXPECT_TRUE(target.xla_gpu_experimental_nccl_window_symmetric());
  EXPECT_TRUE(target.xla_gpu_experimental_explicit_launch_ordering());

  // DefaultDebugOptionsIgnoringFlags() populates the 7 timeout/progress fields
  // (replacing target values with defaults) while leaving `xla_dump_to` unset
  // and sticky-enable flags unchanged when false.
  const DebugOptions defaults = DefaultDebugOptionsIgnoringFlags();
  ApplyLoadTimeDebugOptionsOverrides(defaults, target);
  EXPECT_EQ(target.xla_dump_to(), "/serve/dump");
  EXPECT_TRUE(target.xla_gpu_experimental_nccl_window_symmetric());
  EXPECT_TRUE(target.xla_gpu_experimental_explicit_launch_ordering());
  EXPECT_EQ(target.xla_gpu_execution_warn_stuck_timeout(),
            defaults.xla_gpu_execution_warn_stuck_timeout());
  EXPECT_EQ(target.xla_gpu_execution_terminate_timeout(),
            defaults.xla_gpu_execution_terminate_timeout());
  EXPECT_EQ(target.xla_gpu_device_execution_warn_stuck_timeout(),
            defaults.xla_gpu_device_execution_warn_stuck_timeout());
  EXPECT_EQ(target.xla_gpu_device_execution_terminate_timeout(),
            defaults.xla_gpu_device_execution_terminate_timeout());
  EXPECT_EQ(target.xla_gpu_execution_progress_tracking(),
            defaults.xla_gpu_execution_progress_tracking());
  EXPECT_EQ(target.xla_gpu_executable_warn_stuck_timeout_seconds(),
            defaults.xla_gpu_executable_warn_stuck_timeout_seconds());
  EXPECT_EQ(target.xla_gpu_executable_terminate_timeout_seconds(),
            defaults.xla_gpu_executable_terminate_timeout_seconds());

  // When target leaves `xla_gpu_experimental_nccl_window_symmetric` unset,
  // defaults keep it unset while an explicit `false` at load time sets it.
  DebugOptions unset_target = DefaultDebugOptionsIgnoringFlags();
  EXPECT_FALSE(unset_target.has_xla_gpu_experimental_nccl_window_symmetric());
  ApplyLoadTimeDebugOptionsOverrides(defaults, unset_target);
  EXPECT_FALSE(unset_target.has_xla_gpu_experimental_nccl_window_symmetric());
  ApplyLoadTimeDebugOptionsOverrides(disable_sticky, unset_target);
  EXPECT_TRUE(unset_target.has_xla_gpu_experimental_nccl_window_symmetric());
  EXPECT_FALSE(unset_target.xla_gpu_experimental_nccl_window_symmetric());
}

bool ParseExperimentalTilingOptionsFlag(const std::string& value,
                                        DebugOptions& opts) {
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &opts);
  std::vector<std::string> args = {"--xla_experimental_tiling_options=" +
                                   value};
  return tsl::Flags::Parse(args, flags);
}

TEST(DebugOptions, ExperimentalTilingOptionsFlagWiring) {
  DebugOptions opts = DefaultDebugOptionsIgnoringFlags();
  EXPECT_THAT(opts.xla_experimental_tiling_options(),
              ElementsAre(DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG));

  std::vector<tsl::Flag> default_flags;
  MakeDebugOptionsFlags(&default_flags, &opts);
  EXPECT_THAT(tsl::Flags::Usage("", default_flags),
              HasSubstr("--xla_experimental_tiling_options=\"new_config\""));

  DebugOptions cleared_opts = DefaultDebugOptionsIgnoringFlags();
  cleared_opts.clear_xla_experimental_tiling_options();
  std::vector<tsl::Flag> cleared_flags;
  MakeDebugOptionsFlags(&cleared_flags, &cleared_opts);
  EXPECT_THAT(tsl::Flags::Usage("", cleared_flags),
              HasSubstr("--xla_experimental_tiling_options=\"\""));

  EXPECT_TRUE(ParseExperimentalTilingOptionsFlag("+new_config", opts));
  EXPECT_THAT(opts.xla_experimental_tiling_options(),
              ElementsAre(DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG));

  EXPECT_TRUE(ParseExperimentalTilingOptionsFlag("+gather", opts));
  EXPECT_THAT(opts.xla_experimental_tiling_options(),
              ElementsAre(DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG,
                          DebugOptions::EXPERIMENTAL_TILING_OPTION_GATHER));

  EXPECT_TRUE(ParseExperimentalTilingOptionsFlag("-gather", opts));
  EXPECT_THAT(opts.xla_experimental_tiling_options(),
              ElementsAre(DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG));

  EXPECT_TRUE(ParseExperimentalTilingOptionsFlag("-new_config", opts));
  EXPECT_THAT(opts.xla_experimental_tiling_options(), IsEmpty());

  EXPECT_TRUE(ParseExperimentalTilingOptionsFlag("+new_config", opts));
  EXPECT_THAT(opts.xla_experimental_tiling_options(),
              ElementsAre(DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG));

  EXPECT_TRUE(ParseExperimentalTilingOptionsFlag("all", opts));
  EXPECT_THAT(opts.xla_experimental_tiling_options(),
              ElementsAre(DebugOptions::EXPERIMENTAL_TILING_OPTION_ALL));

  EXPECT_TRUE(ParseExperimentalTilingOptionsFlag("-all", opts));
  EXPECT_THAT(opts.xla_experimental_tiling_options(), IsEmpty());

  EXPECT_TRUE(ParseExperimentalTilingOptionsFlag("+all", opts));
  EXPECT_THAT(opts.xla_experimental_tiling_options(),
              ElementsAre(DebugOptions::EXPERIMENTAL_TILING_OPTION_ALL));

  EXPECT_TRUE(ParseExperimentalTilingOptionsFlag("ALL", opts));
  EXPECT_THAT(opts.xla_experimental_tiling_options(),
              ElementsAre(DebugOptions::EXPERIMENTAL_TILING_OPTION_ALL));

  EXPECT_TRUE(ParseExperimentalTilingOptionsFlag(
      "EXPERIMENTAL_TILING_OPTION_ALL", opts));
  EXPECT_THAT(opts.xla_experimental_tiling_options(),
              ElementsAre(DebugOptions::EXPERIMENTAL_TILING_OPTION_ALL));

  EXPECT_TRUE(ParseExperimentalTilingOptionsFlag("low_padding", opts));
  EXPECT_THAT(
      opts.xla_experimental_tiling_options(),
      ElementsAre(DebugOptions::EXPERIMENTAL_TILING_OPTION_LOW_PADDING));

  EXPECT_TRUE(ParseExperimentalTilingOptionsFlag("new_config", opts));
  EXPECT_THAT(opts.xla_experimental_tiling_options(),
              ElementsAre(DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG));

  EXPECT_TRUE(ParseExperimentalTilingOptionsFlag("gather", opts));
  EXPECT_THAT(opts.xla_experimental_tiling_options(),
              ElementsAre(DebugOptions::EXPERIMENTAL_TILING_OPTION_GATHER));

  EXPECT_TRUE(ParseExperimentalTilingOptionsFlag("reduce_window", opts));
  EXPECT_THAT(
      opts.xla_experimental_tiling_options(),
      ElementsAre(DebugOptions::EXPERIMENTAL_TILING_OPTION_REDUCE_WINDOW));

  EXPECT_TRUE(
      ParseExperimentalTilingOptionsFlag("unaligned_concatenate", opts));
  EXPECT_THAT(
      opts.xla_experimental_tiling_options(),
      ElementsAre(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_UNALIGNED_CONCATENATE));

  EXPECT_TRUE(ParseExperimentalTilingOptionsFlag("scatter", opts));
  EXPECT_THAT(opts.xla_experimental_tiling_options(),
              ElementsAre(DebugOptions::EXPERIMENTAL_TILING_OPTION_SCATTER));

  EXPECT_TRUE(ParseExperimentalTilingOptionsFlag("", opts));
  EXPECT_THAT(opts.xla_experimental_tiling_options(), IsEmpty());
}

TEST(DebugOptions, ExperimentalTilingOptionsInvalidFlagReturnsFalse) {
  DebugOptions opts = DefaultDebugOptionsIgnoringFlags();
  EXPECT_FALSE(ParseExperimentalTilingOptionsFlag("unknown", opts));
  EXPECT_FALSE(ParseExperimentalTilingOptionsFlag("unspecified", opts));
}

TEST(DebugOptions, RepeatedEnumRemoveErasesDuplicates) {
  DebugOptions opts = DefaultDebugOptionsIgnoringFlags();
  opts.clear_xla_experimental_tiling_options();
  opts.add_xla_experimental_tiling_options(
      DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
  opts.add_xla_experimental_tiling_options(
      DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
  opts.add_xla_experimental_tiling_options(
      DebugOptions::EXPERIMENTAL_TILING_OPTION_GATHER);
  opts.add_xla_experimental_tiling_options(
      DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);

  EXPECT_TRUE(ParseExperimentalTilingOptionsFlag("-new_config", opts));
  EXPECT_THAT(opts.xla_experimental_tiling_options(),
              ElementsAre(DebugOptions::EXPERIMENTAL_TILING_OPTION_GATHER));
}

TEST(DebugOptions, RepeatedEnumInvalidParsePreservesExistingValues) {
  for (const std::string& flag_value :
       {"unknown", "gather,unknown", "-new_config,+unknown"}) {
    SCOPED_TRACE(flag_value);
    DebugOptions opts = DefaultDebugOptionsIgnoringFlags();
    opts.clear_xla_experimental_tiling_options();
    opts.add_xla_experimental_tiling_options(
        DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);

    EXPECT_FALSE(ParseExperimentalTilingOptionsFlag(flag_value, opts));
    EXPECT_THAT(
        opts.xla_experimental_tiling_options(),
        ElementsAre(DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG));
  }
}
}  // namespace
}  // namespace xla
