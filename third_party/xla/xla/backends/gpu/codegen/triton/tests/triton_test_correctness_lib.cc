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

#include "xla/backends/gpu/codegen/triton/tests/triton_test_correctness_lib.h"

#include <initializer_list>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/functional/function_ref.h"
#include "absl/status/statusor.h"
#include "xla/error_spec.h"
#include "xla/literal.h"
#include "xla/tests/literal_test_util.h"

namespace xla::gpu {

void RunAndCompareWithPoisonOob(
    const Literal& reference, const ErrorSpec& error_spec,
    bool run_with_poison_oob_loads,
    absl::FunctionRef<absl::StatusOr<Literal>(bool poison_oob_loads)>
        execute_fn) {
  bool unpoisoned_passed = false;
  for (bool poison_oob_loads : {false, true}) {
    if (poison_oob_loads && !run_with_poison_oob_loads) {
      continue;
    }
    SCOPED_TRACE(poison_oob_loads
                     ? "xla_gpu_unsupported_triton_poison_oob_loads=true"
                     : "xla_gpu_unsupported_triton_poison_oob_loads=false");
    ASSERT_OK_AND_ASSIGN(Literal result, execute_fn(poison_oob_loads));
    ::testing::AssertionResult near =
        LiteralTestUtil::Near(reference, result, error_spec);
    if (!poison_oob_loads) {
      unpoisoned_passed = static_cast<bool>(near);
    }
    if (!near) {
      if (poison_oob_loads && unpoisoned_passed) {
        ADD_FAILURE()
            << "Passed with xla_gpu_unsupported_triton_poison_oob_loads=false, "
               "but failed with =true (OOB tile load lanes filled with "
               "NaN / 0x5A / true instead of 0). This usually indicates a "
               "missing mask on a padded-tile consumer. If this test genuinely "
               "relies on zero-filled OOB lanes, pass "
               "--run_with_poison_oob_loads=false with a comment explaining "
               "why.\n"
            << near.message();
      } else {
        ADD_FAILURE() << near.message();
      }
    }
  }
}

}  // namespace xla::gpu
