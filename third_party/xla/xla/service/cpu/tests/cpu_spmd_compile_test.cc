/* Copyright 2022 The OpenXLA Authors.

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

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/array3d.h"
#include "xla/array4d.h"
#include "xla/debug_options_flags.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/cpu/cpu_compiler.h"
#include "xla/service/cpu/test_target_triple_helper.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_runner_interface.h"
#include "xla/tests/hlo_pjrt_test_base.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/platform/test.h"
#include "xla/types.h"

namespace xla {
namespace cpu {
namespace {

class CpuSpmdCompileTest : public HloTestBase {};

TEST_F(CpuSpmdCompileTest, SinglePartition) {
  // Module with "Sharding" custom call and use_spmd_partitioning enabled.
  const char *const hlo_string = R"(
HloModule module

ENTRY entry {
 %parameter.3379 = f32[1,1]{1,0} parameter(0)
 %custom-call.3380 = f32[1,1]{1,0} custom-call(f32[1,1]{1,0} %parameter.3379),
   custom_call_target="Sharding", sharding={replicated}
 ROOT %reshape.6032 = f32[] reshape(f32[1,1]{1,0} %custom-call.3380)
})";

  HloModuleConfig config;
  config.set_use_spmd_partitioning(true);
  auto hlo_module = ParseAndReturnVerifiedModule(hlo_string, config);
  ASSERT_OK(hlo_module.status());

  // Verify that compilation succeeded.
  absl::StatusOr<std::unique_ptr<OpaqueExecutable>> executable =
      CreateExecutable(std::move(hlo_module.value()),
                       /*run_hlo_passes=*/true);
  EXPECT_OK(executable.status());
}

TEST_F(CpuSpmdCompileTest, SpatialHaloCompactConvolutionMasksOutOfBounds) {
  ASSERT_GE(test_runner().device_count(), 4);
  constexpr absl::string_view kHlo = R"(
HloModule conv_compact_halo_4p

ENTRY entry {
  %lhs = f32[1,1,24] parameter(0)
  %lhs.copy = f32[1,1,24] copy(%lhs), sharding={devices=[1,1,4]<=[4]}
  %rhs = f32[1,1,12] parameter(1)
  %rhs.copy = f32[1,1,12] copy(%rhs), sharding={devices=[1,1,4]<=[4]}
  %conv = f32[1,1,1] convolution(%lhs.copy, %rhs.copy),
    window={size=12 pad=0_21 rhs_dilate=4}, dim_labels=bf0_oi0->bf0,
    sharding={replicated}
  ROOT %out = f32[1,1,1] copy(%conv), sharding={replicated}
})";

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/1, /*num_partitions=*/4);
  config.set_use_spmd_partitioning(true);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo, config));

  Array3D<float> lhs_arr(1, 1, 24);
  lhs_arr.FillIota(1.0f);
  Array3D<float> rhs_arr(1, 1, 12);
  rhs_arr.FillIota(1.0f);
  Literal lhs_lit = LiteralUtil::CreateR3FromArray3D(lhs_arr);
  Literal rhs_lit = LiteralUtil::CreateR3FromArray3D(rhs_arr);

  ASSERT_OK_AND_ASSIGN(
      std::vector<Literal> results,
      ExecuteReplicated(std::move(module), {&lhs_lit, &rhs_lit},
                        /*num_devices=*/4, /*use_threads=*/true,
                        /*run_hlo_passes=*/true));
  ASSERT_EQ(results.size(), 4);
  Literal expected = LiteralUtil::CreateR3<float>({{{301.0f}}});
  for (int64_t i = 0; i < 4; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(
        LiteralTestUtil::Near(expected, results[i], ErrorSpec{1e-4, 1e-4}));
  }
}

TEST_F(CpuSpmdCompileTest, ShardedFftBeforeNonMajorAllGather) {
  ASSERT_GE(test_runner().device_count(), 2);
  constexpr absl::string_view kShardedHlo = R"(
HloModule sharded_fft_all_gather

ENTRY entry {
  %p = c128[4,4,2,4] parameter(0)
  %sharded = c128[4,4,2,4] copy(%p), sharding={devices=[1,1,1,2]<=[2]}
  %transpose = c128[2,4,4,4] transpose(%sharded), dimensions={2,3,1,0},
      sharding={devices=[1,2,1,1]<=[2]}
  %fft = c128[2,4,4,4] fft(%transpose), fft_type=FFT, fft_length={4,4},
      sharding={devices=[1,2,1,1]<=[2]}
  %reshape = c128[128] reshape(%fft), sharding={replicated}
  ROOT %out = c128[128] copy(%reshape), sharding={replicated}
})";

  constexpr absl::string_view kUnshardedHlo = R"(
HloModule unsharded_fft

ENTRY entry {
  %p = c128[4,4,2,4] parameter(0)
  %transpose = c128[2,4,4,4] transpose(%p), dimensions={2,3,1,0}
  %fft = c128[2,4,4,4] fft(%transpose), fft_type=FFT, fft_length={4,4}
  ROOT %reshape = c128[128] reshape(%fft)
})";

  Array4D<complex128> input_arr(4, 4, 2, 4);
  int64_t val = 0;
  input_arr.Each([&val](absl::Span<const int64_t>, complex128* elem) {
    *elem = complex128(static_cast<double>(val), static_cast<double>(-val));
    ++val;
  });
  Literal input_lit = LiteralUtil::CreateR4FromArray4D(input_arr);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> unsharded_module,
                       ParseAndReturnVerifiedModule(kUnshardedHlo));
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       Execute(std::move(unsharded_module), {&input_lit},
                               /*run_hlo_passes=*/true));

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/1, /*num_partitions=*/2);
  config.set_use_spmd_partitioning(true);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> sharded_module,
                       ParseAndReturnVerifiedModule(kShardedHlo, config));
  ASSERT_OK_AND_ASSIGN(
      std::vector<Literal> results,
      ExecuteReplicated(std::move(sharded_module), {&input_lit},
                        /*num_devices=*/2, /*use_threads=*/true,
                        /*run_hlo_passes=*/true));
  ASSERT_EQ(results.size(), 2);
  for (int64_t i = 0; i < 2; ++i) {
    SCOPED_TRACE(i);
    EXPECT_TRUE(
        LiteralTestUtil::Near(expected, results[i], ErrorSpec{1e-10, 1e-10}));
  }
}

}  // namespace
}  // namespace cpu
}  // namespace xla
