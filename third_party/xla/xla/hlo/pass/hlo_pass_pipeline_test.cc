/* Copyright 2018 The OpenXLA Authors.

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

#include "xla/hlo/pass/hlo_pass_pipeline.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/barrier.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/pass/hlo_pass_fix.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test_helpers.h"
#include "xla/layout.h"
#include "xla/service/hlo.pb.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::SizeIs;
using ::testing::StrEq;

using HloPassPipelineTest = HloHardwareIndependentTestBase;

// A module pass which renames instructions named 'foo' to 'bar'.
class FooToBarModulePass : public HloModulePass {
  absl::string_view name() const override { return "foo2bar"; }

 protected:
  absl::StatusOr<bool> RunImpl(HloModule* module,
                               const absl::flat_hash_set<absl::string_view>&
                                   execution_threads) override {
    bool changed = false;
    for (HloComputation* computation :
         module->computations(execution_threads)) {
      for (HloInstruction* instruction : computation->instructions()) {
        if (instruction->name() == "foo") {
          instruction->SetAndSanitizeName("bar");
          changed = true;
        }
      }
    }
    return changed;
  }
};

// A module pass with a configurable name that appends a unique tag to a shared
// log every time it runs. Used to verify the richer xla_disable_hlo_passes /
// xla_enable_hlo_passes_only entry syntax (occurrence, pipeline scope, and
// pass_id).
class RecordingPass : public HloModulePass {
 public:
  RecordingPass(absl::string_view name, absl::string_view tag,
                std::vector<std::string>* run_log)
      : name_(name), tag_(tag), run_log_(run_log) {}

  absl::string_view name() const override { return name_; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* /*module*/,
      const absl::flat_hash_set<absl::string_view>& /*execution_threads*/)
      override {
    run_log_->push_back(tag_);
    return false;
  }

 private:
  std::string name_;
  std::string tag_;
  std::vector<std::string>* run_log_;
};

// A module pass which renames root instructions names in reverse string order,
// e.g. "xyz" becomes "zyx".
class ReverseStringModulePass : public HloModulePass {
  absl::string_view name() const override { return "reverse"; }

 protected:
  absl::StatusOr<bool> RunImpl(HloModule* module,
                               const absl::flat_hash_set<absl::string_view>&
                                   execution_threads) override {
    bool changed = false;
    for (HloComputation* computation :
         module->computations(execution_threads)) {
      HloInstruction* root = computation->root_instruction();
      std::string name(root->name());
      absl::c_reverse(name);
      root->SetAndSanitizeName(name);
      changed = true;
    }
    return changed;
  }
};

// A module pass which renames instructions named 'baz' to 'qux'.
class BazToQuxModulePass : public HloModulePass {
  absl::string_view name() const override { return "baz2qux"; }

  absl::StatusOr<bool> RunImpl(HloModule* module,
                               const absl::flat_hash_set<absl::string_view>&
                                   execution_threads) override {
    bool changed = false;
    for (HloComputation* computation :
         module->computations(execution_threads)) {
      for (HloInstruction* instruction : computation->instructions()) {
        if (instruction->name() == "baz") {
          instruction->SetAndSanitizeName("qux");
          changed = true;
        }
      }
    }
    return changed;
  }
};

// An invariant checker pass which returns an error if there exists an
// instruction named 'bar'.
class BarBlowerUpper : public HloModulePass {
  absl::string_view name() const override { return "bar-blower-upper"; }

 protected:
  absl::StatusOr<bool> RunImpl(HloModule* module,
                               const absl::flat_hash_set<absl::string_view>&
                                   execution_threads) override {
    for (HloComputation* computation :
         module->computations(execution_threads)) {
      for (HloInstruction* instruction : computation->instructions()) {
        if (instruction->name() == "bar") {
          return Internal("Module has instruction named bar");
        }
      }
    }
    return false;
  }
};

TEST_F(HloPassPipelineTest, ModulePassChanged) {
  // Test an HLO module pass which changes a module.
  const std::string module_str = R"(
HloModule ModulePassChanged

ENTRY main {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT foo = f32[] multiply(a, b)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(module_str));
  HloPassPipeline pipeline(TestName());
  pipeline.AddPass<FooToBarModulePass>();

  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->name(), "foo");
  ASSERT_OK_AND_ASSIGN(bool changed, pipeline.Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_EQ(root->name(), "bar");
}

TEST_F(HloPassPipelineTest, ModulePassUnchanged) {
  // Test an HLO module pass which does not change a module.
  const std::string module_str = R"(
HloModule ModulePassUnchanged

ENTRY main {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT blahblah = f32[] multiply(a, b)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(module_str));
  HloPassPipeline pipeline(TestName());
  pipeline.AddPass<FooToBarModulePass>();

  ASSERT_OK_AND_ASSIGN(bool changed, pipeline.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(HloPassPipelineTest, ModulePassChangedForParallelThread) {
  // Test an HLO module pass which changes a module.
  const std::string module_str = R"(
HloModule ModulePassChanged
%async_builder {
  %p0 = f32[10] parameter(0)
  %p1 = f32[10] parameter(1)
  ROOT %foo = add(%p0, %p1)
}, execution_thread="parallel_thread"


ENTRY %Entry (p0: f32[10], p1: f32[10]) -> f32[10] {
  %p0 = f32[10] parameter(0)
  %p1 = f32[10] parameter(1)
  %async-start = ((f32[10], f32[10]), f32[10], s32[]) async-start(f32[10] %p0, f32[10] %p1), async_execution_thread="parallel_thread",calls=%async_builder
  ROOT %baz = f32[10]{0} async-done(((f32[10], f32[10]), f32[10], s32[]) %async-start), async_execution_thread="parallel_thread", calls=%async_builder
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(module_str));
  HloPassPipeline pipeline(TestName());
  pipeline.AddPass<ReverseStringModulePass>();

  HloInstruction* main_root = module->entry_computation()->root_instruction();
  HloInstruction* parallel_thread_root =
      main_root->async_wrapped_computation()->root_instruction();
  EXPECT_EQ(main_root->name(), "baz");
  EXPECT_EQ(parallel_thread_root->name(), "foo");
  ASSERT_OK_AND_ASSIGN(bool changed,
                       pipeline.Run(module.get(), {"parallel_thread"}));
  EXPECT_TRUE(changed);
  EXPECT_EQ(main_root->name(), "baz");
  EXPECT_EQ(parallel_thread_root->name(), "oof");
}

TEST_F(HloPassPipelineTest, ModulePassChangedForAllexecution_threads) {
  // Test an HLO module pass which changes a module.
  const std::string module_str = R"(
HloModule ModulePassChanged
%async_builder {
  %p0 = f32[10] parameter(0)
  %p1 = f32[10] parameter(1)
  ROOT %foo = add(%p0, %p1)

}, execution_thread="parallel_thread"


ENTRY %Entry (p0: f32[10], p1: f32[10]) -> f32[10] {
  %p0 = f32[10] parameter(0)
  %p1 = f32[10] parameter(1)
  %async-start = ((f32[10], f32[10]), f32[10], s32[]) async-start(f32[10] %p0, f32[10] %p1), async_execution_thread="parallel_thread",calls=%async_builder
  ROOT %baz = f32[10]{0} async-done(((f32[10], f32[10]), f32[10], s32[]) %async-start), async_execution_thread="parallel_thread", calls=%async_builder
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(module_str));
  HloPassPipeline pipeline(TestName());
  pipeline.AddPass<ReverseStringModulePass>();

  HloInstruction* main_root = module->entry_computation()->root_instruction();
  HloInstruction* parallel_thread_root =
      main_root->async_wrapped_computation()->root_instruction();
  EXPECT_EQ(main_root->name(), "baz");
  EXPECT_EQ(parallel_thread_root->name(), "foo");
  ASSERT_OK_AND_ASSIGN(bool changed, pipeline.Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_EQ(main_root->name(), "zab");
  EXPECT_EQ(parallel_thread_root->name(), "oof");
}

TEST_F(HloPassPipelineTest, MixedPipeline) {
  const std::string module_0_str = R"(
HloModule MixedPipeline.1

ENTRY main {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT baz = f32[] multiply(a, b)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(module_0_str));

  HloPassPipeline pipeline(TestName());
  pipeline.AddPass<BazToQuxModulePass>();
  pipeline.AddPass<FooToBarModulePass>();

  HloInstruction* root0 = module->entry_computation()->root_instruction();
  EXPECT_EQ(root0->name(), "baz");

  ASSERT_OK_AND_ASSIGN(bool changed, pipeline.Run(module.get()));
  EXPECT_TRUE(changed);

  EXPECT_EQ(root0->name(), "qux");
}

TEST_F(HloPassPipelineTest, InvariantChecker) {
  const std::string module_str = R"(
HloModule InvariantChecker

ENTRY main {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT foo = f32[] multiply(a, b)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(module_str));
  {
    // Run a pipeline with just the invariant checker. It should not fail
    // because there is no 'bar' instruction in the module.
    HloPassPipeline pipeline(TestName());
    pipeline.AddInvariantChecker<BarBlowerUpper>();

    ASSERT_OK_AND_ASSIGN(bool changed, pipeline.Run(module.get()));
    EXPECT_FALSE(changed);
  }

  {
    // Run a pipeline which renames 'foo' to 'bar' then an invariant checker
    // which fails if there is an instruction named 'bar'.
    HloPassPipeline pipeline(TestName());
    pipeline.AddInvariantChecker<BarBlowerUpper>();
    pipeline.AddPass<FooToBarModulePass>();

    absl::Status status = pipeline.Run(module.get()).status();
    ASSERT_IS_NOT_OK(status);
    EXPECT_THAT(status.message(),
                ::testing::HasSubstr("Module has instruction named bar"));
    EXPECT_THAT(status.message(), ::testing::HasSubstr("Failed after foo2bar"));
  }

  {
    // Run the invariant-checker only pipeline again. It should fail this time.
    HloPassPipeline pipeline(TestName());
    pipeline.AddInvariantChecker<BarBlowerUpper>();

    absl::Status status = pipeline.Run(module.get()).status();
    ASSERT_IS_NOT_OK(status);
    EXPECT_THAT(status.message(),
                ::testing::HasSubstr("Module has instruction named bar"));
    EXPECT_THAT(status.message(),
                ::testing::HasSubstr("Failed after pipeline-start"));
  }
}

// Test that metadata is set when a module goes through a pass pipeline.
TEST_F(HloPassPipelineTest, SetHloModuleMetadata) {
  std::unique_ptr<VerifiedHloModule> module = CreateNewVerifiedModule();

  HloPassPipeline pipeline(TestName());
  pipeline.AddPass<BazToQuxModulePass>();
  pipeline.AddPass<FooToBarModulePass>();
  TF_ASSERT_OK(pipeline.Run(module.get()).status());

  std::vector<std::string> pass_names = {"pipeline-start", "baz2qux",
                                         "foo2bar"};
  std::string pipeline_name = std::string(pipeline.name());
  const HloModuleMetadataProto& metadata = module->metadata()->proto();
  EXPECT_EQ(metadata.canonical_module_id(), module->unique_id());

  ASSERT_THAT(metadata.pass_metadata(), SizeIs(3));
  for (int pass = 0; pass < metadata.pass_metadata().size(); pass++) {
    const HloPassMetadata& pass_metadata = metadata.pass_metadata(pass);
    EXPECT_NE(pass_metadata.pass_id(), 0);
    EXPECT_THAT(pass_metadata.pass_name(), StrEq(pass_names[pass]));
    EXPECT_THAT(pass_metadata.pipeline_name(), StrEq(pipeline_name));
    EXPECT_FALSE(pass_metadata.module_changed());
    EXPECT_EQ(pass_metadata.module_id(), module->unique_id());
    EXPECT_GT(pass_metadata.start_timestamp_usec(), 0);
    EXPECT_LE(pass_metadata.start_timestamp_usec(),
              pass_metadata.end_timestamp_usec());
  }
}

class NoOpModulePass : public HloModulePass {
  absl::string_view name() const override { return "noop"; }

 protected:
  absl::StatusOr<bool> RunImpl(HloModule* module,
                               const absl::flat_hash_set<absl::string_view>&
                                   execution_threads) override {
    return false;
  }
};

TEST_F(HloPassPipelineTest, NoCrashOnNoChange) {
  const std::string module_str = R"(
HloModule ModuleGroupPassOnModule

ENTRY main {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT foo = f32[] multiply(a, b)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(module_str));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_unsupported_crash_on_hlo_pass_silent_hlo_change(true);
  HloPassPipeline pipeline(TestName());
  pipeline.AddPass<NoOpModulePass>();

  absl::Status status = pipeline.Run(module.get()).status();
  TF_EXPECT_OK(status);
}

class AppendPass : public HloModulePass {
 public:
  AppendPass(std::string name, std::string suffix)
      : name_(name), suffix_(suffix) {}
  absl::string_view name() const override { return name_; }

 protected:
  absl::StatusOr<bool> RunImpl(HloModule* module,
                               const absl::flat_hash_set<absl::string_view>&
                                   execution_threads) override {
    HloInstruction* root = module->entry_computation()->root_instruction();
    root->SetAndSanitizeName(absl::StrCat(root->name(), "_", suffix_));
    return true;
  }

 private:
  std::string name_;
  std::string suffix_;
};

TEST_F(HloPassPipelineTest, RunPassesStartingFrom) {
  const std::string module_str = R"(
HloModule test_module

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT foo = f32[] multiply(p0, p1)
}
)";

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(module_str));
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_run_hlo_passes_starting_from("reverse");

    HloPassPipeline pipeline(TestName());
    pipeline.AddPass<FooToBarModulePass>();
    pipeline.AddPass<ReverseStringModulePass>();

    ASSERT_OK(pipeline.Run(module.get()).status());

    EXPECT_EQ(module->entry_computation()->root_instruction()->name(), "oof");
  }

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(module_str));
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_run_hlo_passes_starting_from("foo2bar");

    HloPassPipeline pipeline(TestName());
    pipeline.AddPass<FooToBarModulePass>();
    pipeline.AddPass<ReverseStringModulePass>();

    ASSERT_OK(pipeline.Run(module.get()).status());

    EXPECT_EQ(module->entry_computation()->root_instruction()->name(), "rab");
  }

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(module_str));
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_run_hlo_passes_starting_from("non-existent");

    HloPassPipeline pipeline(TestName());
    pipeline.AddPass<FooToBarModulePass>();
    pipeline.AddPass<ReverseStringModulePass>();

    ASSERT_OK(pipeline.Run(module.get()).status());

    EXPECT_EQ(module->entry_computation()->root_instruction()->name(), "foo");
  }
}

TEST_F(HloPassPipelineTest, RunPassesStartingFromNested) {
  const std::string module_str = R"(
HloModule test_module

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT foo = f32[] multiply(p0, p1)
}
)";

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(module_str));
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_run_hlo_passes_starting_from("B");

    HloPassPipeline pipeline(TestName());
    pipeline.AddPass<AppendPass>("A", "A");
    auto& sub = pipeline.AddPass<HloPassPipeline>("sub");
    sub.AddPass<AppendPass>("A2", "A2");
    sub.AddPass<AppendPass>("B", "B");
    sub.AddPass<AppendPass>("C", "C");
    pipeline.AddPass<AppendPass>("D", "D");

    ASSERT_OK(pipeline.Run(module.get()).status());

    EXPECT_EQ(module->entry_computation()->root_instruction()->name(),
              "foo_B_C_D");
  }

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(module_str));
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_run_hlo_passes_starting_from("sub");

    HloPassPipeline pipeline(TestName());
    pipeline.AddPass<AppendPass>("A", "A");
    auto& sub = pipeline.AddPass<HloPassPipeline>("sub");
    sub.AddPass<AppendPass>("A2", "A2");
    sub.AddPass<AppendPass>("B", "B");
    sub.AddPass<AppendPass>("C", "C");
    pipeline.AddPass<AppendPass>("D", "D");

    ASSERT_OK(pipeline.Run(module.get()).status());

    EXPECT_EQ(module->entry_computation()->root_instruction()->name(),
              "foo_A2_B_C_D");
  }
}

// Tests for the richer xla_disable_hlo_passes / xla_enable_hlo_passes_only
// entry syntax. RecordingPass instances share the same pass name but log a
// distinct tag, so we can tell exactly which invocation ran.
constexpr absl::string_view kSimpleModule = R"(
HloModule test_module

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT foo = f32[] multiply(p0, p1)
}
)";

// Backward compatibility: a plain name disables every invocation of that pass.
TEST_F(HloPassPipelineTest, DisablePlainNameSkipsAllInvocations) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  module->mutable_config().mutable_debug_options().add_xla_disable_hlo_passes(
      "algsimp");

  std::vector<std::string> run_log;
  HloPassPipeline pipeline(TestName());
  pipeline.AddPass<RecordingPass>("algsimp", "a0", &run_log);
  pipeline.AddPass<RecordingPass>("dce", "d0", &run_log);
  pipeline.AddPass<RecordingPass>("algsimp", "a1", &run_log);

  ASSERT_OK(pipeline.Run(module.get()).status());
  EXPECT_THAT(run_log, ElementsAre("d0"));
}

// Disabling a pipeline's own name skips all its passes (backward compatibility
// with directly-Run()'d pipelines like the GPU "fusion" pipeline).
TEST_F(HloPassPipelineTest, DisablePipelineOwnNameSkipsAllPasses) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  module->mutable_config().mutable_debug_options().add_xla_disable_hlo_passes(
      "my-pipeline");

  std::vector<std::string> run_log;
  HloPassPipeline pipeline("my-pipeline");
  pipeline.AddPass<RecordingPass>("algsimp", "a0", &run_log);
  pipeline.AddPass<RecordingPass>("dce", "d0", &run_log);

  ASSERT_OK(pipeline.Run(module.get()).status());
  EXPECT_THAT(run_log, ::testing::IsEmpty());
}

// "algsimp:1" disables the global (per-module) 0-based invocation index 1.
TEST_F(HloPassPipelineTest, DisableGlobalOccurrence) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  module->mutable_config().mutable_debug_options().add_xla_disable_hlo_passes(
      "algsimp:1");

  std::vector<std::string> run_log;
  HloPassPipeline pipeline(TestName());
  pipeline.AddPass<RecordingPass>("algsimp", "a0", &run_log);
  pipeline.AddPass<RecordingPass>("algsimp", "a1", &run_log);
  pipeline.AddPass<RecordingPass>("algsimp", "a2", &run_log);

  ASSERT_OK(pipeline.Run(module.get()).status());
  EXPECT_THAT(run_log, ElementsAre("a0", "a2"));
}

// "simplification/algsimp" disables algsimp only under its immediate parent
// pipeline named "simplification".
TEST_F(HloPassPipelineTest, DisablePipelineScope) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  module->mutable_config().mutable_debug_options().add_xla_disable_hlo_passes(
      "simplification/algsimp");

  std::vector<std::string> run_log;
  HloPassPipeline pipeline(TestName());
  pipeline.AddPass<RecordingPass>("algsimp", "top", &run_log);
  auto& sub = pipeline.AddPass<HloPassPipeline>("simplification");
  sub.AddPass<RecordingPass>("algsimp", "in_sub", &run_log);

  ASSERT_OK(pipeline.Run(module.get()).status());
  // The top-level algsimp runs (its parent is not "simplification"); the one
  // inside the "simplification" pipeline is skipped.
  EXPECT_THAT(run_log, ElementsAre("top"));
}

// "simplification/algsimp:1" disables the invocation at index 1 counted WITHIN
// the "simplification" pipeline instance (not the global index).
TEST_F(HloPassPipelineTest, DisableScopedOccurrence) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  module->mutable_config().mutable_debug_options().add_xla_disable_hlo_passes(
      "simplification/algsimp:1");

  std::vector<std::string> run_log;
  HloPassPipeline pipeline(TestName());
  pipeline.AddPass<RecordingPass>("algsimp", "t0", &run_log);
  auto& sub = pipeline.AddPass<HloPassPipeline>("simplification");
  sub.AddPass<RecordingPass>("algsimp", "s0", &run_log);
  sub.AddPass<RecordingPass>("algsimp", "s1", &run_log);
  sub.AddPass<RecordingPass>("algsimp", "s2", &run_log);
  pipeline.AddPass<RecordingPass>("algsimp", "t1", &run_log);

  ASSERT_OK(pipeline.Run(module.get()).status());
  // Within "simplification": s0=0, s1=1, s2=2; only s1 is skipped. The global
  // occurrence index of s1 is 2, which is intentionally NOT used here.
  EXPECT_THAT(run_log, ElementsAre("t0", "s0", "s2", "t1"));
}

// "@N" disables the pass with the exact raw pass_id N. In a flat pipeline the
// pipeline-start pseudo-pass takes id 1, so the first real pass is id 2.
TEST_F(HloPassPipelineTest, DisableByPassId) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  module->mutable_config().mutable_debug_options().add_xla_disable_hlo_passes(
      "@3");

  std::vector<std::string> run_log;
  HloPassPipeline pipeline(TestName());
  pipeline.AddPass<RecordingPass>("pa", "a", &run_log);  // pass_id 2
  pipeline.AddPass<RecordingPass>("pb", "b", &run_log);  // pass_id 3
  pipeline.AddPass<RecordingPass>("pc", "c", &run_log);  // pass_id 4

  ASSERT_OK(pipeline.Run(module.get()).status());
  EXPECT_THAT(run_log, ElementsAre("a", "c"));
}

// Backward compatibility: a plain enable-only list keeps the exact legacy
// behavior (only the named passes run).
TEST_F(HloPassPipelineTest, EnableOnlyPlainName) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  // The test base disables "constant_folding" by default; clear it so the
  // enable-only list is not rejected by the disable/enable exclusivity check.
  module->mutable_config()
      .mutable_debug_options()
      .clear_xla_disable_hlo_passes();
  module->mutable_config()
      .mutable_debug_options()
      .add_xla_enable_hlo_passes_only("dce");

  std::vector<std::string> run_log;
  HloPassPipeline pipeline(TestName());
  pipeline.AddPass<RecordingPass>("algsimp", "a0", &run_log);
  pipeline.AddPass<RecordingPass>("dce", "d0", &run_log);

  ASSERT_OK(pipeline.Run(module.get()).status());
  EXPECT_THAT(run_log, ElementsAre("d0"));
}

// Enable-only with the richer occurrence syntax: only the matching invocation
// runs.
TEST_F(HloPassPipelineTest, EnableOnlyOccurrence) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  module->mutable_config()
      .mutable_debug_options()
      .clear_xla_disable_hlo_passes();
  module->mutable_config()
      .mutable_debug_options()
      .add_xla_enable_hlo_passes_only("algsimp:1");

  std::vector<std::string> run_log;
  HloPassPipeline pipeline(TestName());
  pipeline.AddPass<RecordingPass>("algsimp", "a0", &run_log);
  pipeline.AddPass<RecordingPass>("algsimp", "a1", &run_log);
  pipeline.AddPass<RecordingPass>("algsimp", "a2", &run_log);

  ASSERT_OK(pipeline.Run(module.get()).status());
  EXPECT_THAT(run_log, ElementsAre("a1"));
}

// Enable-only with rich syntax descends into nested pipelines so a scoped entry
// can match a pass nested inside a sub-pipeline.
TEST_F(HloPassPipelineTest, EnableOnlyScopedDescendsIntoNestedPipeline) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  module->mutable_config()
      .mutable_debug_options()
      .clear_xla_disable_hlo_passes();
  module->mutable_config()
      .mutable_debug_options()
      .add_xla_enable_hlo_passes_only("simplification/algsimp");

  std::vector<std::string> run_log;
  HloPassPipeline pipeline(TestName());
  pipeline.AddPass<RecordingPass>("algsimp", "top", &run_log);
  auto& sub = pipeline.AddPass<HloPassPipeline>("simplification");
  sub.AddPass<RecordingPass>("algsimp", "in_sub", &run_log);

  ASSERT_OK(pipeline.Run(module.get()).status());
  // Only the algsimp scoped to "simplification" runs; the top-level algsimp is
  // gated out even though the sub-pipeline is still entered.
  EXPECT_THAT(run_log, ElementsAre("in_sub"));
}

// Enable-only with a mix of a plain entry and a rich entry in the same list:
// the union of both matchers runs (every dce invocation plus algsimp #1).
TEST_F(HloPassPipelineTest, EnableOnlyMixedPlainAndRich) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  module->mutable_config()
      .mutable_debug_options()
      .clear_xla_disable_hlo_passes();
  module->mutable_config()
      .mutable_debug_options()
      .add_xla_enable_hlo_passes_only("dce");
  module->mutable_config()
      .mutable_debug_options()
      .add_xla_enable_hlo_passes_only("algsimp:1");

  std::vector<std::string> run_log;
  HloPassPipeline pipeline(TestName());
  pipeline.AddPass<RecordingPass>("algsimp", "a0", &run_log);
  pipeline.AddPass<RecordingPass>("dce", "d0", &run_log);
  pipeline.AddPass<RecordingPass>("algsimp", "a1", &run_log);
  pipeline.AddPass<RecordingPass>("dce", "d1", &run_log);
  pipeline.AddPass<RecordingPass>("algsimp", "a2", &run_log);

  ASSERT_OK(pipeline.Run(module.get()).status());
  // All dce invocations run (plain "dce"); among algsimp only global index 1
  // (a1) runs.
  EXPECT_THAT(run_log, ElementsAre("d0", "a1", "d1"));
}

// "@N" matches the raw pass_id even across nested sub-pipelines. Ids are
// assigned in start order including the pipeline-start pseudo-passes:
//   1 top pipeline-start
//   2 pa (top leaf)
//   3 sub (sub-pipeline pass itself)
//   4 sub pipeline-start
//   5 sb (sub leaf)   <-- target
//   6 sc (sub leaf)
//   7 pd (top leaf)
TEST_F(HloPassPipelineTest, DisableByPassIdNested) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  module->mutable_config().mutable_debug_options().add_xla_disable_hlo_passes(
      "@5");

  std::vector<std::string> run_log;
  HloPassPipeline pipeline(TestName());
  pipeline.AddPass<RecordingPass>("pa", "pa", &run_log);
  auto& sub = pipeline.AddPass<HloPassPipeline>("sub");
  sub.AddPass<RecordingPass>("sb", "sb", &run_log);
  sub.AddPass<RecordingPass>("sc", "sc", &run_log);
  pipeline.AddPass<RecordingPass>("pd", "pd", &run_log);

  ASSERT_OK(pipeline.Run(module.get()).status());
  EXPECT_THAT(run_log, ElementsAre("pa", "sc", "pd"));
}

// A module pass that calls UpdateLayout() on a target Shape during RunImpl().
class LayoutUpdatingPass : public HloModulePass {
 public:
  LayoutUpdatingPass(absl::string_view name, Shape* shape, int changes = 0)
      : name_(name), shape_(shape), remaining_changes_(changes) {}

  absl::string_view name() const override { return name_; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* /*module*/,
      const absl::flat_hash_set<absl::string_view>& /*execution_threads*/)
      override {
    UpdateLayout(shape_);
    return remaining_changes_-- > 0;
  }

 private:
  std::string name_;
  Shape* shape_;
  int remaining_changes_;
};

// A subclass that overrides UpdateLayout() virtually.
class CustomVirtualLayoutUpdatingPass : public LayoutUpdatingPass {
 public:
  CustomVirtualLayoutUpdatingPass(absl::string_view name, Shape* shape)
      : LayoutUpdatingPass(name, shape) {}

  void UpdateLayout(Shape* shape) override {
    shape->mutable_layout()->clear_tiles();
    *shape->mutable_layout()->add_tiles() = Tile{{2, 128}};
  }
};

// A module pass that executes a callback during RunImpl(), allowing tests to
// invoke nested passes or pipelines dynamically inside another pass.
class CallbackModulePass : public HloModulePass {
 public:
  using Callback = std::function<absl::StatusOr<bool>(
      HloModule*, const absl::flat_hash_set<absl::string_view>&,
      CallbackModulePass*)>;

  CallbackModulePass(absl::string_view name, Callback callback)
      : name_(name), callback_(std::move(callback)) {}

  absl::string_view name() const override { return name_; }

 protected:
  absl::StatusOr<bool> RunImpl(HloModule* module,
                               const absl::flat_hash_set<absl::string_view>&
                                   execution_threads) override {
    return callback_(module, execution_threads, this);
  }

 private:
  std::string name_;
  Callback callback_;
};

// Replaces `shape`'s tiles with a single (sublane_tile, 128) tile.
void SetSublaneTile(int64_t sublane_tile, Shape* shape) {
  shape->mutable_layout()->clear_tiles();
  *shape->mutable_layout()->add_tiles() = Tile{{sublane_tile, 128}};
}

TEST_F(HloPassPipelineTest, ModulePassSetLayoutUpdaterOverridesDefault) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  Shape run_shape = ShapeUtil::MakeShapeWithDenseLayout(S4, {8, 128}, {1, 0});
  Shape direct_shape =
      ShapeUtil::MakeShapeWithDenseLayout(S4, {8, 128}, {1, 0});

  LayoutUpdatingPass pass("custom-pass", &run_shape);
  pass.SetLayoutUpdater([](Shape* s) { SetSublaneTile(8, s); });

  pass.UpdateLayout(&direct_shape);
  EXPECT_THAT(direct_shape.layout().tiles(), ElementsAre(Tile{{8, 128}}));
  EXPECT_EQ(direct_shape.layout().element_size_in_bits(), 0);

  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(false));
  EXPECT_THAT(run_shape.layout().tiles(), ElementsAre(Tile{{8, 128}}));
  EXPECT_EQ(run_shape.layout().element_size_in_bits(), 0);
}

TEST_F(HloPassPipelineTest, PipelinePropagatesLayoutUpdaterToPassesAndPassFix) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  Shape before_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});
  Shape before_sub_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});
  Shape after_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});
  Shape fix_shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});
  int fix_updates = 0;

  HloPassPipeline pipeline(TestName());
  pipeline.AddPass<LayoutUpdatingPass>("before", &before_shape);
  pipeline.AddPass<HloPassPipeline>("before-sub")
      .AddPass<LayoutUpdatingPass>("before-sub-leaf", &before_sub_shape);
  pipeline.SetLayoutUpdater([&](Shape* s) {
    if (s == &fix_shape) {
      ++fix_updates;
    }
    SetSublaneTile(4, s);
  });
  pipeline.AddPass<LayoutUpdatingPass>("after", &after_shape);
  pipeline.AddPass<HloPassFix<LayoutUpdatingPass>>("fix", &fix_shape,
                                                   /*changes=*/2);

  EXPECT_THAT(pipeline.Run(module.get()), IsOkAndHolds(true));
  EXPECT_EQ(fix_updates, 3);  // Two changes and the final unchanged iteration.
  EXPECT_THAT(before_shape.layout().tiles(), ElementsAre(Tile{{4, 128}}));
  EXPECT_THAT(before_sub_shape.layout().tiles(), ElementsAre(Tile{{4, 128}}));
  EXPECT_THAT(after_shape.layout().tiles(), ElementsAre(Tile{{4, 128}}));
  EXPECT_THAT(fix_shape.layout().tiles(), ElementsAre(Tile{{4, 128}}));
}

TEST_F(HloPassPipelineTest,
       NestedPipelineSetNullLayoutUpdaterResetsToDefaultSubbytePacking) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  Shape s4_shape = ShapeUtil::MakeShapeWithDenseLayout(S4, {8, 128}, {1, 0});
  s4_shape.mutable_layout()->set_element_size_in_bits(0);

  HloPassPipeline outer(TestName());
  outer.SetLayoutUpdater([](Shape* s) { SetSublaneTile(8, s); });
  HloPassPipeline& reset_sub = outer.AddPass<HloPassPipeline>("reset");
  reset_sub.SetLayoutUpdater(nullptr);
  reset_sub.AddPass<LayoutUpdatingPass>("reset-leaf", &s4_shape);

  EXPECT_THAT(outer.Run(module.get()), IsOkAndHolds(false));
  EXPECT_THAT(s4_shape.layout().tiles(), IsEmpty());
  EXPECT_EQ(s4_shape.layout().element_size_in_bits(), 4);
}

// An explicit layout updater on an inner pass or sub-pipeline wins over the
// enclosing pipeline's updater regardless of AddPass/SetLayoutUpdater order.
TEST_F(HloPassPipelineTest,
       InnerExplicitLayoutUpdaterTakesPrecedenceOverOuterPipeline) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  Shape leaf_before_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});
  Shape leaf_after_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});
  Shape sub_leaf_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});
  Shape reset_leaf_shape =
      ShapeUtil::MakeShapeWithDenseLayout(S4, {8, 128}, {1, 0});
  reset_leaf_shape.mutable_layout()->set_element_size_in_bits(0);
  Shape inherited_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});

  auto leaf_before =
      std::make_unique<LayoutUpdatingPass>("preset-before", &leaf_before_shape);
  leaf_before->SetLayoutUpdater([](Shape* s) { SetSublaneTile(4, s); });
  auto leaf_after =
      std::make_unique<LayoutUpdatingPass>("preset-after", &leaf_after_shape);
  leaf_after->SetLayoutUpdater([](Shape* s) { SetSublaneTile(4, s); });
  auto sub = std::make_unique<HloPassPipeline>("preset-sub");
  sub->AddPass<LayoutUpdatingPass>("preset-sub-leaf", &sub_leaf_shape);
  sub->SetLayoutUpdater([](Shape* s) { SetSublaneTile(2, s); });
  auto reset_leaf =
      std::make_unique<LayoutUpdatingPass>("preset-reset", &reset_leaf_shape);
  reset_leaf->SetLayoutUpdater(nullptr);

  HloPassPipeline pipeline(TestName());
  pipeline.AddPass(std::move(leaf_before));
  pipeline.SetLayoutUpdater([](Shape* s) { SetSublaneTile(8, s); });
  pipeline.AddPass(std::move(leaf_after));
  pipeline.AddPass(std::move(sub));
  pipeline.AddPass(std::move(reset_leaf));
  pipeline.AddPass<LayoutUpdatingPass>("inherited-leaf", &inherited_shape);

  EXPECT_THAT(pipeline.Run(module.get()), IsOkAndHolds(false));
  EXPECT_THAT(leaf_before_shape.layout().tiles(), ElementsAre(Tile{{4, 128}}));
  EXPECT_THAT(leaf_after_shape.layout().tiles(), ElementsAre(Tile{{4, 128}}));
  EXPECT_THAT(sub_leaf_shape.layout().tiles(), ElementsAre(Tile{{2, 128}}));
  EXPECT_THAT(reset_leaf_shape.layout().tiles(), IsEmpty());
  EXPECT_EQ(reset_leaf_shape.layout().element_size_in_bits(), 4);
  EXPECT_THAT(inherited_shape.layout().tiles(), ElementsAre(Tile{{8, 128}}));
}

TEST_F(HloPassPipelineTest,
       VirtualUpdateLayoutOverrideTakesPrecedenceOverLayoutUpdater) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  Shape shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});

  HloPassPipeline outer(TestName());
  outer.SetLayoutUpdater([](Shape* s) { SetSublaneTile(8, s); });
  outer.AddPass<HloPassPipeline>("sub")
      .AddPass<CustomVirtualLayoutUpdatingPass>("virtual-leaf", &shape);

  EXPECT_THAT(outer.Run(module.get()), IsOkAndHolds(false));
  EXPECT_THAT(shape.layout().tiles(), ElementsAre(Tile{{2, 128}}));
}

TEST_F(HloPassPipelineTest,
       PassesAndPipelinesRunInsideAnotherPassInheritLayoutUpdater) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  Shape inner_pass_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});
  Shape inner_pipeline_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});

  HloPassPipeline outer(TestName());
  outer.SetLayoutUpdater([](Shape* s) { SetSublaneTile(8, s); });
  outer.AddPass<CallbackModulePass>(
      "outer-pass",
      [&](HloModule* m,
          const absl::flat_hash_set<absl::string_view>& execution_threads,
          CallbackModulePass*) -> absl::StatusOr<bool> {
        LayoutUpdatingPass inner_pass("inner-pass", &inner_pass_shape);
        absl::StatusOr<bool> pass_changed =
            inner_pass.Run(m, execution_threads);
        if (!pass_changed.ok()) {
          return pass_changed.status();
        }
        HloPassPipeline inner_pipeline("inner-pipeline");
        inner_pipeline.AddPass<LayoutUpdatingPass>("inner-pipeline-leaf",
                                                   &inner_pipeline_shape);
        absl::StatusOr<bool> pipeline_changed =
            inner_pipeline.Run(m, execution_threads);
        if (!pipeline_changed.ok()) {
          return pipeline_changed.status();
        }
        return *pass_changed || *pipeline_changed;
      });

  EXPECT_THAT(outer.Run(module.get()), IsOkAndHolds(false));
  EXPECT_THAT(inner_pass_shape.layout().tiles(), ElementsAre(Tile{{8, 128}}));
  EXPECT_THAT(inner_pipeline_shape.layout().tiles(),
              ElementsAre(Tile{{8, 128}}));
}

TEST_F(HloPassPipelineTest,
       StandalonePassPropagatesLayoutUpdaterToNestedPassAndRestoresOnExit) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  Shape inner_pass_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});
  Shape after_shape = ShapeUtil::MakeShapeWithDenseLayout(S4, {8, 128}, {1, 0});
  after_shape.mutable_layout()->set_element_size_in_bits(0);

  CallbackModulePass outer_pass(
      "standalone-outer",
      [&](HloModule* m,
          const absl::flat_hash_set<absl::string_view>& execution_threads,
          CallbackModulePass*) -> absl::StatusOr<bool> {
        LayoutUpdatingPass inner_pass("inner-pass", &inner_pass_shape);
        return inner_pass.Run(m, execution_threads);
      });
  outer_pass.SetLayoutUpdater([](Shape* s) { SetSublaneTile(4, s); });

  EXPECT_THAT(outer_pass.Run(module.get()), IsOkAndHolds(false));
  EXPECT_THAT(inner_pass_shape.layout().tiles(), ElementsAre(Tile{{4, 128}}));

  // Verify the module's active layout updater was restored after Run() exited.
  LayoutUpdatingPass after_pass("after-pass", &after_shape);
  EXPECT_THAT(after_pass.Run(module.get()), IsOkAndHolds(false));
  EXPECT_THAT(after_shape.layout().tiles(), IsEmpty());
  EXPECT_EQ(after_shape.layout().element_size_in_bits(), 4);
}

TEST_F(HloPassPipelineTest,
       NestedPassAndPipelineOverridesRestoreOuterLayoutUpdater) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  Shape reset_shape = ShapeUtil::MakeShapeWithDenseLayout(S4, {8, 128}, {1, 0});
  reset_shape.mutable_layout()->set_element_size_in_bits(0);
  Shape override_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});
  Shape restored_self_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});
  Shape restored_inner_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});
  Shape sibling_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});

  HloPassPipeline outer(TestName());
  outer.SetLayoutUpdater([](Shape* s) { SetSublaneTile(8, s); });
  outer.AddPass<CallbackModulePass>(
      "outer-pass",
      [&](HloModule* m,
          const absl::flat_hash_set<absl::string_view>& execution_threads,
          CallbackModulePass* self) -> absl::StatusOr<bool> {
        HloPassPipeline reset_pipeline("reset-inner");
        reset_pipeline.SetLayoutUpdater(nullptr);
        reset_pipeline.AddPass<LayoutUpdatingPass>("reset-leaf", &reset_shape);
        absl::StatusOr<bool> status = reset_pipeline.Run(m, execution_threads);
        if (!status.ok()) {
          return status.status();
        }

        LayoutUpdatingPass override_pass("override-inner", &override_shape);
        override_pass.SetLayoutUpdater([](Shape* s) { SetSublaneTile(4, s); });
        status = override_pass.Run(m, execution_threads);
        if (!status.ok()) {
          return status.status();
        }

        self->UpdateLayout(&restored_self_shape);
        LayoutUpdatingPass restored_pass("restored-inner",
                                         &restored_inner_shape);
        return restored_pass.Run(m, execution_threads);
      });
  outer.AddPass<LayoutUpdatingPass>("sibling", &sibling_shape);

  EXPECT_THAT(outer.Run(module.get()), IsOkAndHolds(false));
  EXPECT_THAT(reset_shape.layout().tiles(), IsEmpty());
  EXPECT_EQ(reset_shape.layout().element_size_in_bits(), 4);
  EXPECT_THAT(override_shape.layout().tiles(), ElementsAre(Tile{{4, 128}}));
  EXPECT_THAT(restored_self_shape.layout().tiles(),
              ElementsAre(Tile{{8, 128}}));
  EXPECT_THAT(restored_inner_shape.layout().tiles(),
              ElementsAre(Tile{{8, 128}}));
  EXPECT_THAT(sibling_shape.layout().tiles(), ElementsAre(Tile{{8, 128}}));
}

TEST_F(HloPassPipelineTest, LayoutUpdaterRestoredOnError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  Shape after_shape = ShapeUtil::MakeShapeWithDenseLayout(S4, {8, 128}, {1, 0});
  after_shape.mutable_layout()->set_element_size_in_bits(0);

  HloPassPipeline outer(TestName());
  outer.SetLayoutUpdater([](Shape* s) { SetSublaneTile(8, s); });
  outer.AddPass<CallbackModulePass>(
      "failing-pass",
      [](HloModule*, const absl::flat_hash_set<absl::string_view>&,
         CallbackModulePass*) -> absl::StatusOr<bool> {
        return absl::InternalError("boom");
      });

  EXPECT_THAT(outer.Run(module.get()),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("boom")));

  LayoutUpdatingPass after_pass("after-pass", &after_shape);
  EXPECT_THAT(after_pass.Run(module.get()), IsOkAndHolds(false));
  EXPECT_THAT(after_shape.layout().tiles(), IsEmpty());
  EXPECT_EQ(after_shape.layout().element_size_in_bits(), 4);
}

TEST_F(HloPassPipelineTest,
       HloPassFixRunOnChangedComputationsBindsLayoutUpdater) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  Shape inherited_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});
  Shape override_inner_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});

  HloPassPipeline outer(TestName());
  outer.SetLayoutUpdater([](Shape* s) { SetSublaneTile(8, s); });
  outer.AddPass<CallbackModulePass>(
      "invoke-run-on-changed",
      [&](HloModule* m,
          const absl::flat_hash_set<absl::string_view>& execution_threads,
          CallbackModulePass*) -> absl::StatusOr<bool> {
        HloPassInterface::RunState run_state(m);
        HloPassFix<LayoutUpdatingPass> inherited_fix("inherited-fix",
                                                     &inherited_shape);
        absl::Status status = inherited_fix.RunOnChangedComputations(
            m, &run_state, execution_threads);
        if (!status.ok()) {
          return status;
        }

        HloPassInterface::RunState override_run_state(m);
        HloPassFix<CallbackModulePass> override_fix(
            "override-fix",
            [&](HloModule* inner_m,
                const absl::flat_hash_set<absl::string_view>& inner_threads,
                CallbackModulePass*) -> absl::StatusOr<bool> {
              LayoutUpdatingPass inner_leaf("inner-leaf",
                                            &override_inner_shape);
              return inner_leaf.Run(inner_m, inner_threads);
            });
        override_fix.SetLayoutUpdater([](Shape* s) { SetSublaneTile(4, s); });
        status = override_fix.RunOnChangedComputations(m, &override_run_state,
                                                       execution_threads);
        if (!status.ok()) {
          return status;
        }
        return false;
      });

  EXPECT_THAT(outer.Run(module.get()), IsOkAndHolds(false));
  EXPECT_THAT(inherited_shape.layout().tiles(), ElementsAre(Tile{{8, 128}}));
  EXPECT_THAT(override_inner_shape.layout().tiles(),
              ElementsAre(Tile{{4, 128}}));
}

TEST_F(HloPassPipelineTest, ClonedModuleDoesNotInheritActiveLayoutUpdater) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  Shape clone_shape = ShapeUtil::MakeShapeWithDenseLayout(S4, {8, 128}, {1, 0});
  clone_shape.mutable_layout()->set_element_size_in_bits(0);
  Shape restored_self_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});

  HloPassPipeline outer(TestName());
  outer.SetLayoutUpdater([](Shape* s) { SetSublaneTile(8, s); });
  outer.AddPass<CallbackModulePass>(
      "cross-module-pass",
      [&](HloModule* m,
          const absl::flat_hash_set<absl::string_view>& execution_threads,
          CallbackModulePass* self) -> absl::StatusOr<bool> {
        std::unique_ptr<HloModule> clone = m->Clone();
        LayoutUpdatingPass inner_pass("clone-pass", &clone_shape);
        absl::StatusOr<bool> changed =
            inner_pass.Run(clone.get(), execution_threads);
        self->UpdateLayout(&restored_self_shape);
        return changed;
      });

  EXPECT_THAT(outer.Run(module.get()), IsOkAndHolds(false));
  EXPECT_THAT(clone_shape.layout().tiles(), IsEmpty());
  EXPECT_EQ(clone_shape.layout().element_size_in_bits(), 4);
  EXPECT_THAT(restored_self_shape.layout().tiles(),
              ElementsAre(Tile{{8, 128}}));
}

TEST_F(HloPassPipelineTest,
       ConcurrentRunOnSharedStatelessPassIsolatesLayoutUpdaterPerThread) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module1,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module2,
                       ParseAndReturnVerifiedModule(kSimpleModule));
  Shape shape1 = ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0});
  Shape shape2 = shape1;
  auto both_active = std::make_unique<absl::Barrier>(2);
  auto both_updated = std::make_unique<absl::Barrier>(2);
  CallbackModulePass shared_pass(
      "shared-stateless",
      [&](HloModule* m, const absl::flat_hash_set<absl::string_view>&,
          CallbackModulePass* self) -> absl::StatusOr<bool> {
        // Keep both bindings active until both threads have read their updater.
        both_active->Block();
        self->UpdateLayout(m == module1.get() ? &shape1 : &shape2);
        both_updated->Block();
        return false;
      });

  auto run_worker = [&](HloModule* module, int64_t tile) {
    CallbackModulePass caller(
        "caller",
        [&](HloModule* m,
            const absl::flat_hash_set<absl::string_view>& execution_threads,
            CallbackModulePass*) {
          return shared_pass.Run(m, execution_threads);
        });
    caller.SetLayoutUpdater([tile](Shape* s) { SetSublaneTile(tile, s); });
    return caller.Run(module);
  };

  absl::StatusOr<bool> result1;
  absl::StatusOr<bool> result2;
  {
    tsl::thread::ThreadPool pool(tsl::Env::Default(), "layout-updater", 2);
    pool.Schedule([&] { result1 = run_worker(module1.get(), 8); });
    pool.Schedule([&] { result2 = run_worker(module2.get(), 4); });
  }
  EXPECT_THAT(result1, IsOkAndHolds(false));
  EXPECT_THAT(result2, IsOkAndHolds(false));
  EXPECT_THAT(shape1.layout().tiles(), ElementsAre(Tile{{8, 128}}));
  EXPECT_THAT(shape2.layout().tiles(), ElementsAre(Tile{{4, 128}}));
}

}  // namespace
}  // namespace xla
