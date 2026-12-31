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

// AOT compatibility of TopKThunk, on CPU.

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/strings/string_view.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/tests/aot_compatibility/cpu/cpu_aot_test_lib.h"
#include "xla/tests/aot_compatibility/test_lib.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/platform/test.h"

namespace xla::aot_compatibility {
namespace {

using ::testing::ValuesIn;

constexpr absl::string_view kTargetBase = "topk_aot_test";

class TopKAotTest : public CpuAotCompatibilityTest,
                    public ::testing::WithParamInterface<AotTestParam> {
 public:
  TopKAotTest() : CpuAotCompatibilityTest(GetParam()) {}
};

// Uses a 2D batched input (`batch_size=2, input_size=4, k=2`) so every field of
// TopKThunkProto is non-trivial.
TEST_P(TopKAotTest, TopK) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule test
    compare_topk {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      p2 = s32[] parameter(2)
      p3 = s32[] parameter(3)
      ROOT cmp = pred[] compare(p0, p1), direction=GT, type=TOTALORDER
    }
    ENTRY main {
      p = f32[2,4] parameter(0)
      ROOT topk = (f32[2,2], s32[2,2]) custom-call(p),
          custom_call_target="TopK", called_computations={compare_topk}
    }
  )hlo";
  Literal p = LiteralUtil::CreateR2<float>({{3, 1, 4, 1}, {5, 9, 2, 6}});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kHlo, GetModuleConfigForTest()));
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&p}));
  std::vector<Literal> outputs = result.DecomposeTuple();
  ASSERT_EQ(outputs.size(), 2);
  LiteralTestUtil::ExpectR2Equal<float>({{4, 3}, {9, 6}}, outputs[0]);
  LiteralTestUtil::ExpectR2Equal<int32_t>({{2, 0}, {1, 3}}, outputs[1]);
}

INSTANTIATE_TEST_SUITE_P(BackwardsCompatibility, TopKAotTest,
                         ValuesIn(CpuBackwardsCompatibilityParams(kTargetBase)),
                         AotTestParamName);
INSTANTIATE_TEST_SUITE_P(GoldenFileVerification, TopKAotTest,
                         ValuesIn(CpuGoldenFileVerificationParams(kTargetBase)),
                         AotTestParamName);

}  // namespace
}  // namespace xla::aot_compatibility
