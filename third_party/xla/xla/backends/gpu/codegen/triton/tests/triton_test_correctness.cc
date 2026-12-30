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
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/log.h"
#include "xla/backends/gpu/codegen/triton/tests/triton_test_correctness_lib.h"
#include "xla/debug_options_flags.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/parse_flags_from_env.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/tests/hlo_test_base.h"
#include "xla/tests/test_utils.h"
#include "xla/tools/hlo_module_loader.h"
#include "xla/tsl/util/command_line_flags.h"

namespace xla::gpu {

namespace {

const char* input_file = "";
float abs_error_bound = 0.0;
float rel_error_bound = 0.0;
bool run_with_poison_oob_loads = true;

using CorrectnessTest = HloInterpreterReferenceMixin<HloTestBase>;

TEST_F(CorrectnessTest, RunAndCompare) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       LoadModuleFromFile(input_file));
  ASSERT_OK(verifier().Run(module.get()).status());
  ASSERT_OK_AND_ASSIGN(std::vector<Literal> arguments,
                       MakeFakeArguments(module.get(), GetArgumentOptions()));
  const std::vector<const Literal*> argument_ptrs =
      LiteralUtil::MakePointers(arguments);
  ASSERT_OK_AND_ASSIGN(Literal reference, reference_runner().Execute(
                                              module->Clone(), argument_ptrs,
                                              /*run_hlo_passes=*/false));

  if (reference.IsAll(0)) {
    LOG(WARNING) << "Reference value is only zeros.";
  }

  RunAndCompareWithPoisonOob(
      reference, ErrorSpec{abs_error_bound, rel_error_bound},
      run_with_poison_oob_loads, [&](bool poison_oob_loads) {
        std::unique_ptr<HloModule> test_module = module->Clone(
            poison_oob_loads ? "poison_oob_on" : "poison_oob_off");
        test_module->mutable_config()
            .mutable_debug_options()
            .set_xla_gpu_unsupported_triton_poison_oob_loads(poison_oob_loads);
        return Execute(std::move(test_module), argument_ptrs,
                       /*run_hlo_passes=*/false);
      });
}

}  // namespace
}  // namespace xla::gpu

int main(int argc, char* argv[]) {
  std::vector<tsl::Flag> flag_list = {
      tsl::Flag("abs_error_bound", &xla::gpu::abs_error_bound,
                "Absolute error bound."),
      tsl::Flag("rel_error_bound", &xla::gpu::rel_error_bound,
                "Relative error bound."),
      tsl::Flag("run_with_poison_oob_loads",
                &xla::gpu::run_with_poison_oob_loads,
                "If true, also runs the module with "
                "xla_gpu_unsupported_triton_poison_oob_loads=true, which fills "
                "out-of-bounds lanes of Triton tile loads with NaN or another "
                "poison value. Set it to false only for a test that needs zero "
                "in these lanes, with a comment that says why. The harness "
                "sets xla_gpu_unsupported_triton_poison_oob_loads itself.")};

  bool poison_flag_passed = false;
  tsl::Flag reject_poison_flag(
      "xla_gpu_unsupported_triton_poison_oob_loads",
      [&poison_flag_passed](bool) {
        poison_flag_passed = true;
        // ParseFlagsFromEnvAndIgnoreUnknown wraps Flags::Parse in QCHECK.
        return true;
      },
      /*default_value_for_display=*/false, "");
  xla::ParseFlagsFromEnvAndIgnoreUnknown("XLA_FLAGS", {reject_poison_flag});

  xla::AppendDebugOptionsFlags(&flag_list);
  std::string usage = tsl::Flags::Usage(argv[0], flag_list);
  // Prepend after building `usage` to avoid a duplicate blank entry.
  // tsl::Flags::Parse stops at the first match, shadowing the flag from
  // AppendDebugOptionsFlags.
  flag_list.insert(flag_list.begin(), std::move(reject_poison_flag));
  bool parseResult = tsl::Flags::Parse(&argc, argv, flag_list);
  if (poison_flag_passed) {
    LOG(ERROR)
        << "--xla_gpu_unsupported_triton_poison_oob_loads is controlled by "
           "triton_test_correctness; use --run_with_poison_oob_loads=false "
           "to disable the poisoned run.";
    return 1;
  }
  if (!parseResult || argc != 2) {
    LOG(ERROR) << "\n" << usage;
    return 1;
  }

  xla::gpu::input_file = argv[1];
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
