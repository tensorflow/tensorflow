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

// AOT compatibility of RngGetAndUpdateStateThunk, on CPU.

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/numeric/int128.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/tests/aot_compatibility/cpu/cpu_aot_test_lib.h"
#include "xla/tests/aot_compatibility/test_lib.h"
#include "xla/tsl/platform/test.h"

namespace xla::aot_compatibility {
namespace {

using ::testing::ValuesIn;

constexpr absl::string_view kTargetBase = "rng_get_and_update_state_aot_test";

class RngGetAndUpdateStateAotTest
    : public CpuAotCompatibilityTest,
      public ::testing::WithParamInterface<AotTestParam> {
 public:
  RngGetAndUpdateStateAotTest() : CpuAotCompatibilityTest(GetParam()) {}
};

// Two ops verify both the thunk proto and the shared RNG_STATE resource
// ordering/state propagation across deserialized thunks without hardcoding the
// initial seed.
TEST_P(RngGetAndUpdateStateAotTest, RngGetAndUpdateState) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule test
    ENTRY main {
      state0 = u64[2] rng-get-and-update-state(), delta=1
      state1 = u64[2] rng-get-and-update-state(), delta=2
      ROOT out = (u64[2], u64[2]) tuple(state0, state1)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kHlo, GetModuleConfigForTest()));
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {}));
  std::vector<Literal> outputs = result.DecomposeTuple();
  ASSERT_EQ(outputs.size(), 2);
  absl::uint128 first = absl::MakeUint128(outputs[0].Get<uint64_t>({1}),
                                          outputs[0].Get<uint64_t>({0}));
  absl::uint128 second = absl::MakeUint128(outputs[1].Get<uint64_t>({1}),
                                           outputs[1].Get<uint64_t>({0}));
  EXPECT_NE(first, 0);
  EXPECT_EQ(second, first + 1);
}

INSTANTIATE_TEST_SUITE_P(BackwardsCompatibility, RngGetAndUpdateStateAotTest,
                         ValuesIn(CpuBackwardsCompatibilityParams(kTargetBase)),
                         AotTestParamName);
INSTANTIATE_TEST_SUITE_P(GoldenFileVerification, RngGetAndUpdateStateAotTest,
                         ValuesIn(CpuGoldenFileVerificationParams(kTargetBase)),
                         AotTestParamName);

}  // namespace
}  // namespace xla::aot_compatibility
