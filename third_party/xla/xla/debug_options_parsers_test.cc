/* Copyright 2017 The OpenXLA Authors.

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

// Test for parse_flags_from_env.cc

#include "xla/debug_options_parsers.h"

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/repeated_field.h"
#include "xla/core/autotuner/backends.pb.h"
#include "xla/debug_options_flags.h"
#include "xla/parse_flags_from_env.h"
#include "xla/service/dump.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/util/command_line_flags.h"
#include "xla/xla.pb.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::xla::details::ParseIntRangeInclusive;
using ::xla::details::ParseRepeatedEnumModifiers;
using ::xla::details::RepeatedFlagModifier;

void SetXlaFlagsEnvVar(const std::string& value) {
  int* pargc;
  std::vector<char*>* pargv;
  ResetFlagsFromEnvForTesting("XLA_FLAGS", &pargc, &pargv);
  tsl::setenv("XLA_FLAGS", value.c_str(), true /*overwrite*/);
}

// Test that the comma-separated flags can be parsed correctly.
TEST(DebugOptionsFlags, ParseCommaSeparatedValues) {
  absl::flat_hash_map<std::string, std::string> test_map;
  std::string test_string = "aa=bb,cc,dd=,ee=ff=gg";
  parse_comma_separated_values(&test_map, test_string);
  EXPECT_EQ(test_map.size(), 4);
  EXPECT_EQ(test_map.at("aa"), "bb");
  EXPECT_EQ(test_map.at("cc"), "");
  EXPECT_EQ(test_map.at("dd"), "");
  EXPECT_EQ(test_map.at("ee"), "ff=gg");
}

struct UppercaseStringSetterTestSpec {
  std::string user_max_isa;
  std::string expected_max_isa;
};

class UppercaseStringSetterTest
    : public ::testing::Test,
      public ::testing::WithParamInterface<UppercaseStringSetterTestSpec> {
 public:
  UppercaseStringSetterTest()
      : flag_values_(DefaultDebugOptionsIgnoringFlags()) {
    MakeDebugOptionsFlags(&flag_objects_, &flag_values_);
  }
  static std::string Name(
      const ::testing::TestParamInfo<UppercaseStringSetterTestSpec>& info) {
    return info.param.user_max_isa;
  }
  DebugOptions flag_values() const { return flag_values_; }
  std::vector<tsl::Flag> flag_objects() { return flag_objects_; }

 private:
  DebugOptions flag_values_;
  std::vector<tsl::Flag> flag_objects_;
};

TEST_P(UppercaseStringSetterTest, XlaCpuMaxIsa) {
  UppercaseStringSetterTestSpec spec = GetParam();
  SetXlaFlagsEnvVar(absl::StrCat("--xla_cpu_max_isa=", spec.user_max_isa));
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects());
  EXPECT_EQ(flag_values().xla_cpu_max_isa(), spec.expected_max_isa);
}

std::vector<UppercaseStringSetterTestSpec> GetUppercaseStringSetterTestCases() {
  return std::vector<UppercaseStringSetterTestSpec>({
      UppercaseStringSetterTestSpec{"sse4_2", "SSE4_2"},
      UppercaseStringSetterTestSpec{"aVx512", "AVX512"},
      UppercaseStringSetterTestSpec{"AMx_fP16", "AMX_FP16"},
      UppercaseStringSetterTestSpec{"amx_FP8", "AMX_FP8"},
  });
}

INSTANTIATE_TEST_SUITE_P(
    UppercaseStringSetterTestInstantiation, UppercaseStringSetterTest,
    ::testing::ValuesIn(GetUppercaseStringSetterTestCases()),
    UppercaseStringSetterTest::Name);

TEST(FuelTest, FuelPassCountsAreSeparate) {
  tsl::setenv("XLA_FLAGS", "--xla_fuel=ABC=1,PQR=2", /*overwrite=*/true);
  // Parse flags from the environment variable.
  int* pargc;
  std::vector<char*>* pargv;
  ResetFlagsFromEnvForTesting("XLA_FLAGS", &pargc, &pargv);
  ParseDebugOptionFlagsFromEnv(false);

  EXPECT_TRUE(ConsumeFuel("ABC"));
  EXPECT_FALSE(ConsumeFuel("ABC"));

  EXPECT_TRUE(ConsumeFuel("PQR"));
  EXPECT_TRUE(ConsumeFuel("PQR"));
  EXPECT_FALSE(ConsumeFuel("PQR"));
}

TEST(FuelTest,
     PassFuelIsSetReturnsTrueOnExplicitlyFueledPassesAndFalseOtherwise) {
  tsl::setenv("XLA_FLAGS", "--xla_fuel=MNO=1,XYZ=2", /*overwrite=*/true);
  // Parse flags from the environment variable.
  int* pargc;
  std::vector<char*>* pargv;
  ResetFlagsFromEnvForTesting("XLA_FLAGS", &pargc, &pargv);
  ParseDebugOptionFlagsFromEnv(true);
  EXPECT_FALSE(PassFuelIsSet("ABC"));
  EXPECT_TRUE(PassFuelIsSet("MNO"));
  EXPECT_FALSE(PassFuelIsSet("PQR"));
  EXPECT_TRUE(PassFuelIsSet("XYZ"));
}

std::string WriteDebugOptionsToTempFile(const DebugOptions& debug_options,
                                        std::string* contents) {
  *contents = GetNonDefaultDebugOptions(debug_options);
  tsl::Env* env = tsl::Env::Default();
  std::string fname;
  EXPECT_TRUE(env->LocalTempFilename(&fname));
  EXPECT_TRUE(
      tsl::WriteStringToFile(tsl::Env::Default(), fname, *contents).ok());
  return fname;
}

TEST(ParsingDebugOptionsTest, FailedParsing) {
  tsl::Env* env = tsl::Env::Default();
  std::string fname;
  ASSERT_TRUE(env->LocalTempFilename(&fname));
  // The debug options file does not exist.
  EXPECT_FALSE(ParseFlagsFromDebugOptionsFile(fname));
}

TEST(ParsingDebugOptionsTest, ParsingRepeatedFields) {
  // Using the flag xla_gpu_disable_async_collectives
  // Sanity checks: default value: empty
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  EXPECT_TRUE(debug_options.xla_gpu_disable_async_collectives().empty());
  debug_options.add_xla_gpu_disable_async_collectives(DebugOptions::ALLGATHER);
  debug_options.add_xla_gpu_disable_async_collectives(
      DebugOptions::REDUCESCATTER);

  ResetFlagValues();
  std::string contents;
  ASSERT_TRUE(ParseFlagsFromDebugOptionsFile(
      WriteDebugOptionsToTempFile(debug_options, &contents)));
  DebugOptions parsed_debug_options = GetDebugOptionsFromFlags();
  EXPECT_TRUE(absl::StrContains(
      contents, "xla_gpu_disable_async_collectives: ALLGATHER"));
  EXPECT_TRUE(absl::StrContains(
      contents, "xla_gpu_disable_async_collectives: REDUCESCATTER"));
  EXPECT_EQ(parsed_debug_options.xla_gpu_disable_async_collectives_size(), 2);
  EXPECT_EQ(parsed_debug_options.xla_gpu_disable_async_collectives(0),
            DebugOptions::ALLGATHER);
  EXPECT_EQ(parsed_debug_options.xla_gpu_disable_async_collectives(1),
            DebugOptions::REDUCESCATTER);

  // We are not resetting the flags here, because we want to ensure that
  // [ALLGATHER, REDUCESCATTER] gets overwritted to [ALLTOALL] and not simply
  // appended.
  debug_options.clear_xla_gpu_disable_async_collectives();
  debug_options.add_xla_gpu_disable_async_collectives(DebugOptions::ALLTOALL);
  ASSERT_TRUE(ParseFlagsFromDebugOptionsFile(
      WriteDebugOptionsToTempFile(debug_options, &contents)));
  parsed_debug_options = GetDebugOptionsFromFlags();
  EXPECT_TRUE(absl::StrContains(contents,
                                "xla_gpu_disable_async_collectives: ALLTOALL"));
  EXPECT_FALSE(absl::StrContains(
      contents, "xla_gpu_disable_async_collectives: ALLGATHER"));
  EXPECT_FALSE(absl::StrContains(
      contents, "xla_gpu_disable_async_collectives: REDUCESCATTER"));
  EXPECT_EQ(parsed_debug_options.xla_gpu_disable_async_collectives_size(), 1);
  EXPECT_EQ(parsed_debug_options.xla_gpu_disable_async_collectives(0),
            DebugOptions::ALLTOALL);
}

TEST(ParsingDebugOptionsTest, ParsingCrossHostOneShotKernel) {
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  EXPECT_THAT(
      debug_options.xla_gpu_unsupported_use_cross_host_one_shot_kernel(),
      ElementsAre(DebugOptions::ALLCOLLECTIVES));
  debug_options.clear_xla_gpu_unsupported_use_cross_host_one_shot_kernel();
  debug_options.add_xla_gpu_unsupported_use_cross_host_one_shot_kernel(
      DebugOptions::ALLGATHER);
  debug_options.add_xla_gpu_unsupported_use_cross_host_one_shot_kernel(
      DebugOptions::REDUCESCATTER);

  ResetFlagValues();
  std::string contents;
  ASSERT_TRUE(ParseFlagsFromDebugOptionsFile(
      WriteDebugOptionsToTempFile(debug_options, &contents)));
  DebugOptions parsed_debug_options = GetDebugOptionsFromFlags();
  EXPECT_TRUE(absl::StrContains(
      contents,
      "xla_gpu_unsupported_use_cross_host_one_shot_kernel: ALLGATHER"));
  EXPECT_TRUE(absl::StrContains(
      contents,
      "xla_gpu_unsupported_use_cross_host_one_shot_kernel: REDUCESCATTER"));
  EXPECT_EQ(parsed_debug_options
                .xla_gpu_unsupported_use_cross_host_one_shot_kernel_size(),
            2);
  EXPECT_EQ(
      parsed_debug_options.xla_gpu_unsupported_use_cross_host_one_shot_kernel(
          0),
      DebugOptions::ALLGATHER);
  EXPECT_EQ(
      parsed_debug_options.xla_gpu_unsupported_use_cross_host_one_shot_kernel(
          1),
      DebugOptions::REDUCESCATTER);
}

TEST(ParsingDebugOptionsTest, ParseFromDebugOptionsFile) {
  // Sanity checks: The test needs to use two flags that have false and true
  // default values.
  // Default value of xla_hlo_pass_fix_detect_cycles is false.
  // Default value of xla_dump_hlo_as_long_text is true.
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  EXPECT_TRUE(debug_options.xla_dump_hlo_as_long_text());
  EXPECT_FALSE(debug_options.xla_hlo_pass_fix_detect_cycles());

  // default value (should not be in debug_options file).
  debug_options.set_xla_dump_hlo_as_long_text(true);
  // non-default value (should be in debug_options file).
  debug_options.set_xla_hlo_pass_fix_detect_cycles(true);
  std::string contents;
  auto temp_file = WriteDebugOptionsToTempFile(debug_options, &contents);
  ResetFlagValues();
  ASSERT_TRUE(ParseFlagsFromDebugOptionsFile(temp_file));
  auto parsed_debug_options = GetDebugOptionsFromFlags();
  EXPECT_TRUE(absl::StrContains(contents, "xla_hlo_pass_fix_detect_cycles"));
  EXPECT_FALSE(absl::StrContains(contents, "xla_dump_hlo_as_long_text"));
  EXPECT_TRUE(parsed_debug_options.xla_hlo_pass_fix_detect_cycles());
  EXPECT_TRUE(parsed_debug_options.xla_dump_hlo_as_long_text());

  // non-default value (should be in debug_options file).
  debug_options.set_xla_dump_hlo_as_long_text(false);
  // default value (should not be in debug_options file).
  debug_options.set_xla_hlo_pass_fix_detect_cycles(false);
  contents.clear();
  temp_file = WriteDebugOptionsToTempFile(debug_options, &contents);
  ResetFlagValues();
  ASSERT_TRUE(ParseFlagsFromDebugOptionsFile(temp_file));
  parsed_debug_options = GetDebugOptionsFromFlags();
  EXPECT_TRUE(absl::StrContains(contents, "xla_dump_hlo_as_long_text"));
  EXPECT_FALSE(absl::StrContains(contents, "xla_hlo_pass_fix_detect_cycles"));
  EXPECT_FALSE(parsed_debug_options.xla_hlo_pass_fix_detect_cycles());
  EXPECT_FALSE(parsed_debug_options.xla_dump_hlo_as_long_text());

  // default value (should not be in debug_options file).
  debug_options.set_xla_dump_hlo_as_long_text(true);
  // default value (should not be in debug_options file).
  debug_options.set_xla_hlo_pass_fix_detect_cycles(false);
  contents.clear();
  temp_file = WriteDebugOptionsToTempFile(debug_options, &contents);
  ResetFlagValues();
  ASSERT_TRUE(ParseFlagsFromDebugOptionsFile(temp_file));
  parsed_debug_options = GetDebugOptionsFromFlags();
  EXPECT_FALSE(absl::StrContains(contents, "xla_dump_hlo_as_long_text"));
  EXPECT_FALSE(absl::StrContains(contents, "xla_hlo_pass_fix_detect_cycles"));
  EXPECT_FALSE(parsed_debug_options.xla_hlo_pass_fix_detect_cycles());
  EXPECT_TRUE(parsed_debug_options.xla_dump_hlo_as_long_text());

  // non-default value. (should be in debug_options file).
  debug_options.set_xla_dump_hlo_as_long_text(false);
  // non-default value. (should be in debug_options file).
  debug_options.set_xla_hlo_pass_fix_detect_cycles(true);
  contents.clear();
  temp_file = WriteDebugOptionsToTempFile(debug_options, &contents);
  ResetFlagValues();
  ASSERT_TRUE(ParseFlagsFromDebugOptionsFile(temp_file));
  parsed_debug_options = GetDebugOptionsFromFlags();
  EXPECT_TRUE(absl::StrContains(contents, "xla_dump_hlo_as_long_text"));
  EXPECT_TRUE(absl::StrContains(contents, "xla_hlo_pass_fix_detect_cycles"));
  EXPECT_FALSE(parsed_debug_options.xla_dump_hlo_as_long_text());
  EXPECT_TRUE(parsed_debug_options.xla_hlo_pass_fix_detect_cycles());
}

TEST(ParsingDebugOptionsTest, DefaultCollectivePipeliningModes) {
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  EXPECT_TRUE(debug_options.has_xla_gpu_pipeline_all_reduce());
  EXPECT_TRUE(debug_options.has_xla_gpu_pipeline_all_gather());
  EXPECT_TRUE(debug_options.has_xla_gpu_pipeline_reduce_scatter());
  EXPECT_EQ(debug_options.xla_gpu_pipeline_all_reduce(),
            DebugOptions::COLLECTIVE_PIPELINING_MODE_DEFAULT);
  EXPECT_EQ(debug_options.xla_gpu_pipeline_all_gather(),
            DebugOptions::COLLECTIVE_PIPELINING_MODE_DEFAULT);
  EXPECT_EQ(debug_options.xla_gpu_pipeline_reduce_scatter(),
            DebugOptions::COLLECTIVE_PIPELINING_MODE_ON);
}

TEST(ParsingDebugOptionsTest, EnvOverwritesDebugOptionsFile) {
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  debug_options.set_xla_dump_to("/path/from/debug/options/file");
  debug_options.set_xla_gpu_target_config_filename(
      "/gpu/target/config/from/debug/options/file");
  std::string contents;
  std::string debug_options_file =
      WriteDebugOptionsToTempFile(debug_options, &contents);
  EXPECT_TRUE(absl::StrContains(
      contents, "xla_dump_to: \"/path/from/debug/options/file\""));
  EXPECT_TRUE(
      absl::StrContains(contents,
                        "xla_gpu_target_config_filename: "
                        "\"/gpu/target/config/from/debug/options/file\""));

  ResetFlagValues();
  tsl::setenv("XLA_FLAGS",
              "--xla_dump_to=/path/from/env/var "
              "--xla_gpu_per_fusion_autotune_cache_dir=/path/to/autotune/cache/"
              "dir/from/env",
              /*overwrite=*/true);
  int* pargc;
  std::vector<char*>* pargv;
  ResetFlagsFromEnvForTesting("XLA_FLAGS", &pargc, &pargv);

  // This is a proxy for the allocate call in run_hlo_module, which parses the
  // options from env.
  ParseDebugOptionFlagsFromEnv(false);

  ASSERT_TRUE(ParseFlagsFromDebugOptionsFile(debug_options_file));
  DebugOptions parsed_debug_options = GetDebugOptionsFromFlags();
  EXPECT_EQ(parsed_debug_options.xla_dump_to(),
            "/path/from/debug/options/file");
  EXPECT_EQ(parsed_debug_options.xla_gpu_target_config_filename(),
            "/gpu/target/config/from/debug/options/file");

  // This is a proxy for the second parsing from env var after parsing from the
  // file.
  ParseDebugOptionFlagsFromEnv(true);
  parsed_debug_options = GetDebugOptionsFromFlags();
  EXPECT_EQ(parsed_debug_options.xla_dump_to(), "/path/from/env/var");
  EXPECT_EQ(parsed_debug_options.xla_gpu_target_config_filename(),
            "/gpu/target/config/from/debug/options/file");
  EXPECT_EQ(parsed_debug_options.xla_gpu_per_fusion_autotune_cache_dir(),
            "/path/to/autotune/cache/dir/from/env");
  std::vector<tsl::Flag> flag_list;
  xla::AppendDebugOptionsFlags(&flag_list);
  std::vector<std::string> flag_list_str = {
      "--xla_dump_to=/path/from/command/line/flags",
      "--xla_gpu_experimental_collective_perf_table_path=/path/to/collective/"
      "perf/table/from/command/line/flags"};
  tsl::Flags::Parse(flag_list_str, flag_list);
  parsed_debug_options = GetDebugOptionsFromFlags();
  EXPECT_EQ(parsed_debug_options.xla_dump_to(),
            "/path/from/command/line/flags");
  EXPECT_EQ(parsed_debug_options.xla_gpu_target_config_filename(),
            "/gpu/target/config/from/debug/options/file");
  EXPECT_EQ(parsed_debug_options.xla_gpu_per_fusion_autotune_cache_dir(),
            "/path/to/autotune/cache/dir/from/env");
  EXPECT_EQ(
      parsed_debug_options.xla_gpu_experimental_collective_perf_table_path(),
      "/path/to/collective/perf/table/from/command/line/flags");
}

TEST(ParseRepeatedEnumModifiersTest, Replace) {
  EXPECT_THAT(ParseRepeatedEnumModifiers("a,b"),
              IsOkAndHolds(ElementsAre(
                  RepeatedFlagModifier{RepeatedFlagModifier::Op::kClear, ""},
                  RepeatedFlagModifier{RepeatedFlagModifier::Op::kAdd, "A"},
                  RepeatedFlagModifier{RepeatedFlagModifier::Op::kAdd, "B"})));
}

TEST(ParseRepeatedEnumModifiersTest, Empty) {
  EXPECT_THAT(ParseRepeatedEnumModifiers(" "), IsOkAndHolds(IsEmpty()));
}

TEST(ParseRepeatedEnumModifiersTest, ReplaceWithPrefix) {
  EXPECT_THAT(
      ParseRepeatedEnumModifiers("a,b", "PRE_"),
      IsOkAndHolds(ElementsAre(
          RepeatedFlagModifier{RepeatedFlagModifier::Op::kClear, ""},
          RepeatedFlagModifier{RepeatedFlagModifier::Op::kAdd, "PRE_A"},
          RepeatedFlagModifier{RepeatedFlagModifier::Op::kAdd, "PRE_B"})));
}

TEST(ParseRepeatedEnumModifiersTest, ReplaceWithPrefixAlreadyPresent) {
  EXPECT_THAT(
      ParseRepeatedEnumModifiers("PRE_A,b", "pre_"),
      IsOkAndHolds(ElementsAre(
          RepeatedFlagModifier{RepeatedFlagModifier::Op::kClear, ""},
          RepeatedFlagModifier{RepeatedFlagModifier::Op::kAdd, "PRE_A"},
          RepeatedFlagModifier{RepeatedFlagModifier::Op::kAdd, "PRE_B"})));
}

TEST(ParseRepeatedEnumModifiersTest, AddRemove) {
  EXPECT_THAT(ParseRepeatedEnumModifiers("+a,-b,+c"),
              IsOkAndHolds(ElementsAre(
                  RepeatedFlagModifier{RepeatedFlagModifier::Op::kAdd, "A"},
                  RepeatedFlagModifier{RepeatedFlagModifier::Op::kRemove, "B"},
                  RepeatedFlagModifier{RepeatedFlagModifier::Op::kAdd, "C"})));
}

TEST(ParseRepeatedEnumModifiersTest, AddRemoveWithPrefix) {
  EXPECT_THAT(
      ParseRepeatedEnumModifiers("+a,-b,+c", "pre_"),
      IsOkAndHolds(ElementsAre(
          RepeatedFlagModifier{RepeatedFlagModifier::Op::kAdd, "PRE_A"},
          RepeatedFlagModifier{RepeatedFlagModifier::Op::kRemove, "PRE_B"},
          RepeatedFlagModifier{RepeatedFlagModifier::Op::kAdd, "PRE_C"})));
}

TEST(ParseRepeatedEnumModifiersTest, Invalid) {
  EXPECT_THAT(ParseRepeatedEnumModifiers("+a,b"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ParseRepeatedEnumFlagsTest, CommandBufferCmdType) {
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();

  // Check that the default setting has 8 types.
  const auto& enabled_types = debug_options.xla_gpu_enable_command_buffer();
  ASSERT_EQ(enabled_types.size(), 8);
  ASSERT_THAT(
      enabled_types,
      ElementsAre(DebugOptions::COLLECTIVES_KERNEL, DebugOptions::CONDITIONAL,
                  DebugOptions::CUBLAS, DebugOptions::CUBLASLT,
                  DebugOptions::CUDNN, DebugOptions::CUSTOM_CALL,
                  DebugOptions::DYNAMIC_SLICE_FUSION, DebugOptions::FUSION));

  // Initialize the flag objects.
  std::vector<tsl::Flag> flag_objects;
  MakeDebugOptionsFlags(&flag_objects, &debug_options);

  // Removing options from the existing setting.
  SetXlaFlagsEnvVar("--xla_gpu_enable_command_buffer=-fusion,-cublas");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(enabled_types.size(), 6);
  EXPECT_THAT(enabled_types,
              ElementsAre(DebugOptions::COLLECTIVES_KERNEL,
                          DebugOptions::CONDITIONAL, DebugOptions::CUBLASLT,
                          DebugOptions::CUDNN, DebugOptions::CUSTOM_CALL,
                          DebugOptions::DYNAMIC_SLICE_FUSION));

  // Removing an option that isn't there and adding a duplicate.
  SetXlaFlagsEnvVar("--xla_gpu_enable_command_buffer=+cublaslt,-fusion");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(enabled_types.size(), 6);
  EXPECT_THAT(enabled_types,
              ElementsAre(DebugOptions::COLLECTIVES_KERNEL,
                          DebugOptions::CONDITIONAL, DebugOptions::CUBLASLT,
                          DebugOptions::CUDNN, DebugOptions::CUSTOM_CALL,
                          DebugOptions::DYNAMIC_SLICE_FUSION));

  // Adding an option.
  SetXlaFlagsEnvVar("--xla_gpu_enable_command_buffer=+cublas");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(enabled_types.size(), 7);
  EXPECT_THAT(
      enabled_types,
      ElementsAre(DebugOptions::COLLECTIVES_KERNEL, DebugOptions::CONDITIONAL,
                  DebugOptions::CUBLASLT, DebugOptions::CUDNN,
                  DebugOptions::CUSTOM_CALL, DebugOptions::DYNAMIC_SLICE_FUSION,
                  DebugOptions::CUBLAS));

  // Overwriting the default setting.
  SetXlaFlagsEnvVar("--xla_gpu_enable_command_buffer=custom_call,fusion");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(enabled_types.size(), 2);
  EXPECT_THAT(enabled_types,
              ElementsAre(DebugOptions::CUSTOM_CALL, DebugOptions::FUSION));

  // Unset everything.
  SetXlaFlagsEnvVar("--xla_gpu_enable_command_buffer=''");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_THAT(enabled_types, IsEmpty());
}

TEST(ParseRepeatedEnumFlagsTest, CollectivesCommandBufferFilter) {
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();

  const auto& filter =
      debug_options.xla_gpu_enable_collectives_command_buffer_filter();
  ASSERT_EQ(filter.size(), 1);
  ASSERT_THAT(filter, ElementsAre(DebugOptions::ALLCOLLECTIVES));

  std::vector<tsl::Flag> flag_objects;
  MakeDebugOptionsFlags(&flag_objects, &debug_options);

  SetXlaFlagsEnvVar(
      "--xla_gpu_enable_collectives_command_buffer_filter=-allcollectives");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_THAT(filter, IsEmpty());

  SetXlaFlagsEnvVar(
      "--xla_gpu_enable_collectives_command_buffer_filter=+allreduce,+"
      "allgather");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(filter.size(), 2);
  EXPECT_THAT(filter,
              ElementsAre(DebugOptions::ALLREDUCE, DebugOptions::ALLGATHER));

  SetXlaFlagsEnvVar(
      "--xla_gpu_enable_collectives_command_buffer_filter=reducescatter");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(filter.size(), 1);
  EXPECT_THAT(filter, ElementsAre(DebugOptions::REDUCESCATTER));
}

// Common function to test oneDNN and XNN fusion type.
void TestLibraryFusionType(absl::string_view lib) {
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  // Initialize the flag objects.
  std::vector<tsl::Flag> flag_objects;
  MakeDebugOptionsFlags(&flag_objects, &debug_options);
  std::string flag_name =
      absl::StrCat("--xla_cpu_experimental_", lib, "_fusion_type");

  {
    const google::protobuf::RepeatedField<int> enabled_types =
        lib == "onednn"
            ? debug_options.xla_cpu_experimental_onednn_fusion_type()
            : debug_options.xla_cpu_experimental_xnn_fusion_type();

    // Check that the default setting is empty.
    ASSERT_THAT(enabled_types, IsEmpty());
  }

  {
    // Overwriting the default setting.
    SetXlaFlagsEnvVar(absl::StrCat(flag_name, "=dot,eltwise"));
    ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
    const google::protobuf::RepeatedField<int> enabled_types =
        lib == "onednn"
            ? debug_options.xla_cpu_experimental_onednn_fusion_type()
            : debug_options.xla_cpu_experimental_xnn_fusion_type();

    EXPECT_EQ(enabled_types.size(), 2);
    EXPECT_THAT(enabled_types,
                ElementsAre(DebugOptions::LIBRARY_FUSION_TYPE_DOT,
                            DebugOptions::LIBRARY_FUSION_TYPE_ELTWISE));
  }

  {
    // Adding / removing options from the existing setting.
    SetXlaFlagsEnvVar(absl::StrCat(flag_name, "=+reduce,-eltwise"));
    ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
    const google::protobuf::RepeatedField<int> enabled_types =
        lib == "onednn"
            ? debug_options.xla_cpu_experimental_onednn_fusion_type()
            : debug_options.xla_cpu_experimental_xnn_fusion_type();

    EXPECT_EQ(enabled_types.size(), 2);
    EXPECT_THAT(enabled_types,
                ElementsAre(DebugOptions::LIBRARY_FUSION_TYPE_DOT,
                            DebugOptions::LIBRARY_FUSION_TYPE_REDUCE));
  }
}

TEST(ParseRepeatedEnumFlagsTest, OneDnnFusionType) {
  TestLibraryFusionType("onednn");
}

TEST(ParseRepeatedEnumFlagsTest, XnnFusionType) {
  TestLibraryFusionType("xnn");
}

TEST(ParseRepeatedEnumFlagsTest, AutotuneBackend) {
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  std::vector<tsl::Flag> flag_objects;
  MakeDebugOptionsFlags(&flag_objects, &debug_options);

  // Check that the default setting is populated.
  ASSERT_THAT(debug_options.xla_config_assigner_backends(), Not(IsEmpty()));

  // Overwriting the default setting.
  SetXlaFlagsEnvVar("--xla_config_assigner_backends=cudnn,triton");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_THAT(
      debug_options.xla_config_assigner_backends(),
      ElementsAre(autotuner::Backend::CUDNN, autotuner::Backend::TRITON));

  // Adding / removing options from the existing setting.
  SetXlaFlagsEnvVar("--xla_config_assigner_backends=+cublaslt,-triton");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_THAT(
      debug_options.xla_config_assigner_backends(),
      ElementsAre(autotuner::Backend::CUDNN, autotuner::Backend::CUBLASLT));

  // Test starting from defaults and applying modifiers.
  debug_options = DefaultDebugOptionsIgnoringFlags();
  SetXlaFlagsEnvVar("--xla_config_assigner_backends=-triton");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_THAT(debug_options.xla_config_assigner_backends(),
              Not(Contains(autotuner::Backend::TRITON)));
  EXPECT_THAT(debug_options.xla_config_assigner_backends(), Not(IsEmpty()));
  // It should still contain CUDNN (which was in defaults).
  EXPECT_THAT(debug_options.xla_config_assigner_backends(),
              Contains(autotuner::Backend::CUDNN));

  // Deprecated flag also populates xla_config_assigner_backends.
  SetXlaFlagsEnvVar("--xla_gpu_experimental_autotune_backends=cudnn,triton");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_THAT(
      debug_options.xla_config_assigner_backends(),
      ElementsAre(autotuner::Backend::CUDNN, autotuner::Backend::TRITON));
}

TEST(AutotunerFlagsAliasTest, DeprecatedFlagsPopulateNewProtoFields) {
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  std::vector<tsl::Flag> flag_objects;
  MakeDebugOptionsFlags(&flag_objects, &debug_options);

  SetXlaFlagsEnvVar(
      "--xla_gpu_autotune_gemm_rtol=0.25 "
      "--xla_gpu_dump_autotuned_instructions=true "
      "--xla_gpu_dump_autotune_logs_to=/tmp/logs.txt "
      "--xla_gpu_override_gemm_autotuner=block_m:64 "
      "--xla_gpu_gemm_autotuner_override_file=/tmp/configs.pbtxt");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);

  EXPECT_FLOAT_EQ(debug_options.xla_autotune_rtol(), 0.25f);
  EXPECT_TRUE(
      debug_options.xla_dump_isolated_hlos_pre_and_post_config_assignment());
  EXPECT_EQ(debug_options.xla_dump_autotune_logs_to(), "/tmp/logs.txt");
  EXPECT_EQ(debug_options.xla_gpu_override_triton_config(), "block_m:64");
  EXPECT_EQ(debug_options.xla_gpu_override_triton_configs_file(),
            "/tmp/configs.pbtxt");
}

TEST(AutotuneCacheFlagsTest, NewFieldsAreUnsetByDefault) {
  // Leaving the new fields unset lets readers fall back to values that users
  // set on the deprecated xla_gpu_* fields.
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  EXPECT_FALSE(debug_options.has_xla_dump_autotune_cache_to());
  EXPECT_FALSE(debug_options.has_xla_load_autotune_cache_from());
  EXPECT_FALSE(debug_options.has_xla_autotune_cache_dir());
  EXPECT_FALSE(debug_options.has_xla_autotune_cache_mode());
  EXPECT_FALSE(debug_options.has_xla_fail_on_autotune_cache_miss());
  EXPECT_EQ(debug_options.xla_gpu_experimental_autotune_cache_mode(),
            DebugOptions::AUTOTUNE_CACHE_MODE_UPDATE);
}

TEST(AutotuneCacheFlagsTest, NewFlagsPopulateNewProtoFields) {
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  std::vector<tsl::Flag> flag_objects;
  MakeDebugOptionsFlags(&flag_objects, &debug_options);

  SetXlaFlagsEnvVar(
      "--xla_dump_autotune_cache_to=/tmp/dump.textproto "
      "--xla_load_autotune_cache_from=/tmp/load.textproto "
      "--xla_autotune_cache_dir=/tmp/cache_dir "
      "--xla_autotune_cache_mode=AUTOTUNE_CACHE_MODE_READ "
      "--xla_fail_on_autotune_cache_miss=true");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);

  EXPECT_EQ(debug_options.xla_dump_autotune_cache_to(), "/tmp/dump.textproto");
  EXPECT_EQ(debug_options.xla_load_autotune_cache_from(),
            "/tmp/load.textproto");
  EXPECT_EQ(debug_options.xla_autotune_cache_dir(), "/tmp/cache_dir");
  EXPECT_EQ(debug_options.xla_autotune_cache_mode(),
            DebugOptions::AUTOTUNE_CACHE_MODE_READ);
  EXPECT_TRUE(debug_options.xla_fail_on_autotune_cache_miss());
}

TEST(AutotuneCacheFlagsTest, DeprecatedFlagsPopulateDeprecatedProtoFields) {
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  std::vector<tsl::Flag> flag_objects;
  MakeDebugOptionsFlags(&flag_objects, &debug_options);

  SetXlaFlagsEnvVar(
      "--xla_gpu_dump_autotune_results_to=/tmp/dump.textproto "
      "--xla_gpu_load_autotune_results_from=/tmp/load.textproto "
      "--xla_gpu_per_fusion_autotune_cache_dir=/tmp/cache_dir "
      "--xla_gpu_experimental_autotune_cache_mode=AUTOTUNE_CACHE_MODE_READ "
      "--xla_gpu_require_complete_aot_autotune_results=true");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);

  EXPECT_EQ(debug_options.xla_gpu_dump_autotune_results_to(),
            "/tmp/dump.textproto");
  EXPECT_EQ(debug_options.xla_gpu_load_autotune_results_from(),
            "/tmp/load.textproto");
  EXPECT_EQ(debug_options.xla_gpu_per_fusion_autotune_cache_dir(),
            "/tmp/cache_dir");
  EXPECT_EQ(debug_options.xla_gpu_experimental_autotune_cache_mode(),
            DebugOptions::AUTOTUNE_CACHE_MODE_READ);
  EXPECT_TRUE(debug_options.xla_gpu_require_complete_aot_autotune_results());
  // The new fields stay unset, so readers fall back to the deprecated ones.
  EXPECT_FALSE(debug_options.has_xla_autotune_cache_mode());
  EXPECT_FALSE(debug_options.has_xla_autotune_cache_dir());
}

TEST(PreferredBackendParsingTest, CaseInsensitive) {
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  std::vector<tsl::Flag> flag_objects;
  MakeDebugOptionsFlags(&flag_objects, &debug_options);

  EXPECT_EQ(debug_options.xla_autotuner_preferred_backend(),
            autotuner::Backend::UNSPECIFIED_BACKEND);

  SetXlaFlagsEnvVar("--xla_autotuner_preferred_backend=cudnn");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(debug_options.xla_autotuner_preferred_backend(),
            autotuner::Backend::CUDNN);

  SetXlaFlagsEnvVar("--xla_autotuner_preferred_backend=TRITON");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(debug_options.xla_autotuner_preferred_backend(),
            autotuner::Backend::TRITON);

  SetXlaFlagsEnvVar("--xla_autotuner_preferred_backend=block_level_emitter");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(debug_options.xla_autotuner_preferred_backend(),
            autotuner::Backend::BLOCK_LEVEL_EMITTER);

  SetXlaFlagsEnvVar("--xla_autotuner_preferred_backend=none");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(debug_options.xla_autotuner_preferred_backend(),
            autotuner::Backend::UNSPECIFIED_BACKEND);
}

TEST(RaggedAllToAllImplParsingTest, CaseInsensitive) {
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  std::vector<tsl::Flag> flag_objects;
  MakeDebugOptionsFlags(&flag_objects, &debug_options);

  EXPECT_EQ(debug_options.xla_gpu_ragged_all_to_all_impl(),
            DebugOptions::RAGGED_ALL_TO_ALL_IMPL_ONE_SHOT);

  SetXlaFlagsEnvVar("--xla_gpu_ragged_all_to_all_impl=device_kernel");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(debug_options.xla_gpu_ragged_all_to_all_impl(),
            DebugOptions::RAGGED_ALL_TO_ALL_IMPL_DEVICE_KERNEL);

  SetXlaFlagsEnvVar("--xla_gpu_ragged_all_to_all_impl=NCCL_FALLBACK");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(debug_options.xla_gpu_ragged_all_to_all_impl(),
            DebugOptions::RAGGED_ALL_TO_ALL_IMPL_NCCL_FALLBACK);

  SetXlaFlagsEnvVar(
      "--xla_gpu_ragged_all_to_all_impl=RAGGED_ALL_TO_ALL_IMPL_REFERENCE_"
      "DECOMPOSER");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(debug_options.xla_gpu_ragged_all_to_all_impl(),
            DebugOptions::RAGGED_ALL_TO_ALL_IMPL_REFERENCE_DECOMPOSER);

  SetXlaFlagsEnvVar("--xla_gpu_ragged_all_to_all_impl=gxl");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(debug_options.xla_gpu_ragged_all_to_all_impl(),
            DebugOptions::RAGGED_ALL_TO_ALL_IMPL_GXL);

  SetXlaFlagsEnvVar("--xla_gpu_ragged_all_to_all_impl=one_shot");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(debug_options.xla_gpu_ragged_all_to_all_impl(),
            DebugOptions::RAGGED_ALL_TO_ALL_IMPL_ONE_SHOT);

  const std::string usage = tsl::Flags::Usage("", flag_objects);
  EXPECT_THAT(usage,
              HasSubstr("--xla_gpu_ragged_all_to_all_impl=\"RAGGED_ALL_TO_ALL_"
                        "IMPL_ONE_SHOT\""));
}

TEST(CollectivesModeParsingTest, CaseInsensitive) {
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  std::vector<tsl::Flag> flag_objects;
  MakeDebugOptionsFlags(&flag_objects, &debug_options);

  SetXlaFlagsEnvVar("--xla_gpu_collective_permute_mode=private");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(debug_options.xla_gpu_collective_permute_mode(),
            DebugOptions::COLLECTIVES_PRIVATE_MEMORY);

  SetXlaFlagsEnvVar("--xla_gpu_collective_permute_mode=Symmetric");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(debug_options.xla_gpu_collective_permute_mode(),
            DebugOptions::COLLECTIVES_SYMMETRIC_MEMORY);

  SetXlaFlagsEnvVar("--xla_gpu_collective_permute_mode=Peer");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(debug_options.xla_gpu_collective_permute_mode(),
            DebugOptions::COLLECTIVES_PEER_MEMORY);
}

TEST(CollectivesModeParsingTest, DisplaysConfiguredValues) {
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  debug_options.set_xla_gpu_collective_permute_mode(
      DebugOptions::COLLECTIVES_SYMMETRIC_MEMORY);
  debug_options.set_xla_gpu_all_gather_mode(
      DebugOptions::COLLECTIVES_PEER_MEMORY);
  debug_options.set_xla_gpu_ragged_all_to_all_mode(
      DebugOptions::COLLECTIVES_SYMMETRIC_MEMORY);

  std::vector<tsl::Flag> flag_objects;
  MakeDebugOptionsFlags(&flag_objects, &debug_options);

  const std::string usage = tsl::Flags::Usage("", flag_objects);

  EXPECT_THAT(usage,
              HasSubstr("--xla_gpu_collective_permute_mode=\"symmetric\""));
  EXPECT_THAT(usage, HasSubstr("--xla_gpu_all_gather_mode=\"peer\""));
  EXPECT_THAT(usage,
              HasSubstr("--xla_gpu_ragged_all_to_all_mode=\"symmetric\""));
}

TEST(CollectivePipeliningModeParsingTest, CaseInsensitive) {
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  std::vector<tsl::Flag> flag_objects;
  MakeDebugOptionsFlags(&flag_objects, &debug_options);

  debug_options.set_xla_gpu_pipeline_all_gather(
      DebugOptions::COLLECTIVE_PIPELINING_MODE_ON);
  SetXlaFlagsEnvVar(
      "--xla_gpu_pipeline_all_gather=DeFaUlT "
      "--xla_gpu_pipeline_all_reduce=On "
      "--xla_gpu_pipeline_reduce_scatter=EXPLICIT");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);

  EXPECT_EQ(debug_options.xla_gpu_pipeline_all_gather(),
            DebugOptions::COLLECTIVE_PIPELINING_MODE_DEFAULT);
  EXPECT_EQ(debug_options.xla_gpu_pipeline_all_reduce(),
            DebugOptions::COLLECTIVE_PIPELINING_MODE_ON);
  EXPECT_EQ(debug_options.xla_gpu_pipeline_reduce_scatter(),
            DebugOptions::COLLECTIVE_PIPELINING_MODE_EXPLICIT);
}

TEST(CollectivePipeliningModeParsingTest, DisplaysConfiguredValues) {
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  debug_options.set_xla_gpu_pipeline_all_reduce(
      DebugOptions::COLLECTIVE_PIPELINING_MODE_DEFAULT);
  debug_options.set_xla_gpu_pipeline_all_gather(
      DebugOptions::COLLECTIVE_PIPELINING_MODE_ON);
  debug_options.set_xla_gpu_pipeline_reduce_scatter(
      DebugOptions::COLLECTIVE_PIPELINING_MODE_OFF);

  std::vector<tsl::Flag> flag_objects;
  MakeDebugOptionsFlags(&flag_objects, &debug_options);

  const std::string usage = tsl::Flags::Usage("", flag_objects);

  EXPECT_THAT(usage, HasSubstr("--xla_gpu_pipeline_all_reduce=\"default\""));
  EXPECT_THAT(usage, HasSubstr("--xla_gpu_pipeline_all_gather=\"on\""));
  EXPECT_THAT(usage, HasSubstr("--xla_gpu_pipeline_reduce_scatter=\"off\""));
}

TEST(CollectivePipeliningModeParsingTest, LegacyBooleanCompatibility) {
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  std::vector<tsl::Flag> flag_objects;
  MakeDebugOptionsFlags(&flag_objects, &debug_options);

  SetXlaFlagsEnvVar(
      "--xla_gpu_enable_pipelined_all_gather=true "
      "--xla_gpu_enable_pipelined_all_reduce=true "
      "--xla_gpu_enable_pipelined_reduce_scatter=true");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_TRUE(debug_options.has_xla_gpu_pipeline_all_gather());
  EXPECT_TRUE(debug_options.has_xla_gpu_pipeline_all_reduce());
  EXPECT_TRUE(debug_options.has_xla_gpu_pipeline_reduce_scatter());
  EXPECT_EQ(debug_options.xla_gpu_pipeline_all_gather(),
            DebugOptions::COLLECTIVE_PIPELINING_MODE_ON);
  EXPECT_EQ(debug_options.xla_gpu_pipeline_all_reduce(),
            DebugOptions::COLLECTIVE_PIPELINING_MODE_ON);
  EXPECT_EQ(debug_options.xla_gpu_pipeline_reduce_scatter(),
            DebugOptions::COLLECTIVE_PIPELINING_MODE_ON);

  SetXlaFlagsEnvVar(
      "--xla_gpu_enable_pipelined_all_gather=false "
      "--xla_gpu_enable_pipelined_all_reduce=false "
      "--xla_gpu_enable_pipelined_reduce_scatter=false");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_TRUE(debug_options.has_xla_gpu_pipeline_all_gather());
  EXPECT_TRUE(debug_options.has_xla_gpu_pipeline_all_reduce());
  EXPECT_TRUE(debug_options.has_xla_gpu_pipeline_reduce_scatter());
  EXPECT_EQ(debug_options.xla_gpu_pipeline_all_gather(),
            DebugOptions::COLLECTIVE_PIPELINING_MODE_DEFAULT);
  EXPECT_EQ(debug_options.xla_gpu_pipeline_all_reduce(),
            DebugOptions::COLLECTIVE_PIPELINING_MODE_DEFAULT);
  EXPECT_EQ(debug_options.xla_gpu_pipeline_reduce_scatter(),
            DebugOptions::COLLECTIVE_PIPELINING_MODE_DEFAULT);
}

TEST(CollectivePipeliningModeParsingTest, LastFlagWins) {
  DebugOptions debug_options = DefaultDebugOptionsIgnoringFlags();
  std::vector<tsl::Flag> flag_objects;
  MakeDebugOptionsFlags(&flag_objects, &debug_options);

  SetXlaFlagsEnvVar(
      "--xla_gpu_enable_pipelined_all_gather=true "
      "--xla_gpu_pipeline_all_gather=explicit");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(debug_options.xla_gpu_pipeline_all_gather(),
            DebugOptions::COLLECTIVE_PIPELINING_MODE_EXPLICIT);

  SetXlaFlagsEnvVar(
      "--xla_gpu_pipeline_all_gather=explicit "
      "--xla_gpu_enable_pipelined_all_gather=true");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_EQ(debug_options.xla_gpu_pipeline_all_gather(),
            DebugOptions::COLLECTIVE_PIPELINING_MODE_ON);

  SetXlaFlagsEnvVar(
      "--xla_gpu_pipeline_all_gather=off "
      "--xla_gpu_enable_pipelined_all_gather=false");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_TRUE(debug_options.has_xla_gpu_pipeline_all_gather());
  EXPECT_EQ(debug_options.xla_gpu_pipeline_all_gather(),
            DebugOptions::COLLECTIVE_PIPELINING_MODE_DEFAULT);

  SetXlaFlagsEnvVar(
      "--xla_gpu_enable_pipelined_all_gather=false "
      "--xla_gpu_pipeline_all_gather=off");
  ParseFlagsFromEnvAndDieIfUnknown("XLA_FLAGS", flag_objects);
  EXPECT_TRUE(debug_options.has_xla_gpu_pipeline_all_gather());
  EXPECT_EQ(debug_options.xla_gpu_pipeline_all_gather(),
            DebugOptions::COLLECTIVE_PIPELINING_MODE_OFF);
}

TEST(ParseIntRangeInclusiveTest, SingleInteger) {
  IntRangeInclusive range;
  EXPECT_TRUE(ParseIntRangeInclusive("10", range));
  EXPECT_EQ(range.first(), 10);
  EXPECT_EQ(range.last(), 10);
}

TEST(ParseIntRangeInclusiveTest, Range) {
  IntRangeInclusive range;
  EXPECT_TRUE(ParseIntRangeInclusive("10:20", range));
  EXPECT_EQ(range.first(), 10);
  EXPECT_EQ(range.last(), 20);
}

TEST(ParseIntRangeInclusiveTest, HalfOpenRangeWithMin) {
  IntRangeInclusive range;
  EXPECT_TRUE(ParseIntRangeInclusive("10:", range));
  EXPECT_EQ(range.first(), 10);
  EXPECT_EQ(range.last(), std::numeric_limits<int64_t>::max());
}

TEST(ParseIntRangeInclusiveTest, HalfOpenRangeWithMax) {
  IntRangeInclusive range;
  EXPECT_TRUE(ParseIntRangeInclusive(":100", range));
  EXPECT_EQ(range.first(), std::numeric_limits<int64_t>::min());
  EXPECT_EQ(range.last(), 100);
}

TEST(ParseIntRangeInclusiveTest, InvalidRange) {
  IntRangeInclusive range;
  EXPECT_FALSE(ParseIntRangeInclusive("10:20:30", range));
}

TEST(ParseIntRangeInclusiveTest, InvalidHalfOpenRange) {
  IntRangeInclusive range;
  EXPECT_FALSE(ParseIntRangeInclusive(":", range));
}

TEST(ParseIntRangeInclusiveTest, ReversedRange) {
  IntRangeInclusive range;
  EXPECT_FALSE(ParseIntRangeInclusive("20:10", range));
}

}  // namespace
}  // namespace xla

int main(int argc, char* argv[]) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
