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

#include "xla/hlo/parallel/hlo_module_linking.h"

#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/parallel/hlo_linking_manifest.h"
#include "xla/hlo/parallel/hlo_module_splitting.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/compilation_environments.h"
#include "xla/service/compiler.h"
#include "xla/service/computation_layout.h"
#include "xla/service/hlo_verifier.h"
#include "xla/service/platform_util.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/platform.h"
#include "xla/xla_data.pb.h"

namespace xla::parallel {
namespace {

// Function to normalize an HloModule by removing/replacing names.
void NormalizeHloModule(xla::HloModule& module) {
  // 1. Clear names from module (as clone keeps the original names)
  module.set_name("module");
  VLOG(6) << module.name() << " instr count: " << module.instruction_count();

  // 2. Get computations in post order
  std::vector<HloComputation*> computations_post_order =
      module.MakeComputationPostOrder(/*dfs_postorder=*/true);

  // 3. Initialize visited set and counter
  absl::flat_hash_set<const HloComputation*> visited;
  int computation_counter = 0;
  // 4. Number computations in post order
  for (HloComputation* computation : computations_post_order) {
    if (!visited.insert(computation).second) {
      continue;
    }
    VLOG(6) << computation->ToString()
            << " instr count: " << computation->instruction_count();
    module.SetAndUniquifyComputationName(
        computation, absl::StrCat("computation_", computation_counter++));
    // 5. Number instructions inside the computation
    int instruction_counter = 0;
    for (HloInstruction* instruction :
         computation->MakeInstructionPostOrder()) {
      VLOG(6) << "  " << instruction->ToString();
      module.SetAndUniquifyInstrName(
          instruction, absl::StrCat("instruction_", instruction_counter++));
    }
  }
}

bool AreHloModulesEquivalent(xla::HloModule& module1, xla::HloModule& module2) {
  auto module1_copy = module1.Clone("module1_copy");
  auto module2_copy = module2.Clone("module2_copy");

  NormalizeHloModule(*module1_copy);
  NormalizeHloModule(*module2_copy);

  xla::HloPrintOptions options;
  options.set_canonicalize_computations(true);

  auto module1_str = module1_copy->ToString(options);
  auto module2_str = module2_copy->ToString(options);

  VLOG(6) << module2_str;
  VLOG(6) << "Module 1 normalized string: " << module1_str << "\n"
          << "Module 2 normalized string: " << module2_str;
  return module1_str == module2_str;
}

class LinkingTest : public HloHardwareIndependentTestBase {};

TEST_F(LinkingTest, SingleCallLinking) {
  constexpr absl::string_view module_text = R"(
    HloModule simple_module

    %comp {
      %p = f32[] parameter(0)
      ROOT %result = f32[] negate(%p)
    }

    ENTRY %main {
      %p = f32[] parameter(0)
      ROOT %result = f32[] call(%p), to_apply=%comp
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto original_module,
                       ParseAndReturnVerifiedModule(module_text));

  ASSERT_OK_AND_ASSIGN(auto module_split_group,
                       CreateHloModuleSplitGroup(*original_module));
  // LOG the split group.
  // NOLINTBEGIN(*-custom-deterministic-iteration-order)
  for (const auto& split : module_split_group->module_splits) {
    LOG(INFO) << "Split: " << split->submodule->name();
    LOG(INFO) << "Split module: " << split->submodule->ToString();
    LOG(INFO) << "Computation map:";
    for (const auto& [original, cloned] : split->computation_map) {
      LOG(INFO) << "original: " << original->name()
                << " ==>> clones: " << cloned->name();
    }
    LOG(INFO) << "Call sites:";
    for (const auto* call_site : split->call_sites) {
      LOG(INFO) << "  " << call_site->name();
    }
    LOG(INFO) << " Stub links:";
    for (const auto& [stub, comp] : split->stub_map) {
      LOG(INFO) << " stub: " << stub->name()
                << " ==>> original: " << comp->name();
    }
  }
  // LOG the address book.
  for (const auto& [comp, split] : module_split_group->address_book) {
    LOG(INFO) << "Original: " << comp->name()
              << " Split: " << split->submodule->name();
  }
  // LOG the linking manifest stub links
  LOG(INFO) << "Linking manifest stub links:";
  for (const auto& [stub, comp] :
       module_split_group->linking_manifest.stub_links) {
    LOG(INFO) << "  " << stub->name() << " ==>> " << comp->name();
  }
  // NOLINTEND(*-custom-deterministic-iteration-order)

  const HloLinkingManifest& linking_manifest =
      module_split_group->linking_manifest;
  auto* original_root = FindComputation(original_module.get(), "main");
  ASSERT_OK_AND_ASSIGN(const HloComputation* split_group_root,
                       module_split_group->GetClonedComputation(original_root));

  ASSERT_OK_AND_ASSIGN(auto linked_module,
                       LinkComputation(linking_manifest, split_group_root));
  HloVerifier verifier(HloVerifierOpts{});
  ASSERT_OK(verifier.Run(linked_module.get()));

  EXPECT_TRUE(AreHloModulesEquivalent(*original_module, *linked_module));

  ASSERT_OK_AND_ASSIGN(stream_executor::Platform * platform,
                       PlatformUtil::GetPlatform("cpu"));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Compiler> compiler,
                       Compiler::GetForPlatform(platform->id()));
  EXPECT_OK(compiler->RunHloPasses(original_module->Clone(),
                                   /*executor=*/nullptr,
                                   Compiler::CompileOptions{}));
  VLOG(6) << linked_module->ToString();
  ASSERT_OK(compiler->RunHloPasses(std::move(linked_module),
                                   /*executor=*/nullptr,
                                   Compiler::CompileOptions{}));
}

TEST_F(LinkingTest, ChainGraphLinking) {
  constexpr absl::string_view module_text = R"(
    HloModule nested_calls

    %comp3 {
      %p = f32[] parameter(0)
      ROOT %result = f32[] exponential(%p)
    }

    %comp2 {
      %p = f32[] parameter(0)
      %c = f32[] constant(3.0)
      %call_res = f32[] call(%p), to_apply=%comp3
      ROOT %result = f32[] add(%call_res, %c)
    }

    %comp1 {
      %p = f32[] parameter(0)
      %c = f32[] constant(2.0)
      %call_res = f32[] call(%p), to_apply=%comp2
      ROOT %result = f32[] multiply(%call_res, %c)
    }

    ENTRY %main {
      %p = f32[] parameter(0)
      %call_res = f32[] call(%p), to_apply=%comp1
      ROOT %result = f32[] add(%call_res, %p)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto original_module,
                       ParseAndReturnVerifiedModule(module_text));

  ASSERT_OK_AND_ASSIGN(auto module_split_group,
                       CreateHloModuleSplitGroup(*original_module));

  const HloLinkingManifest& linking_manifest =
      module_split_group->linking_manifest;
  auto* original_root = FindComputation(original_module.get(), "main");
  ASSERT_OK_AND_ASSIGN(const HloComputation* split_group_root,
                       module_split_group->GetClonedComputation(original_root));

  ASSERT_OK_AND_ASSIGN(auto linked_module,
                       LinkComputation(linking_manifest, split_group_root));
  HloVerifier verifier(HloVerifierOpts{});
  ASSERT_OK(verifier.Run(linked_module.get()));

  EXPECT_TRUE(AreHloModulesEquivalent(*original_module, *linked_module));
  ASSERT_OK_AND_ASSIGN(stream_executor::Platform * platform,
                       PlatformUtil::GetPlatform("cpu"));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Compiler> compiler,
                       Compiler::GetForPlatform(platform->id()));
  VLOG(6) << linked_module->ToString();
  EXPECT_OK(compiler->RunHloPasses(std::move(linked_module),
                                   /*executor=*/nullptr,
                                   Compiler::CompileOptions{}));
  EXPECT_OK(compiler->RunHloPasses(original_module->Clone(),
                                   /*executor=*/nullptr,
                                   Compiler::CompileOptions{}));
}

TEST_F(LinkingTest, DiamondGraphLinking) {
  constexpr absl::string_view module_text = R"(
    HloModule shared_callee_module

    %fusion.2 (x: f32[]) -> f32[] {
      %x = f32[] parameter(0)
      ROOT %add = f32[] negate(f32[] %x)
    }

    %y {
      %p = f32[] parameter(0)
      ROOT %result = f32[] exponential(%p)
    }

    %x {
      %p = f32[] parameter(0)
      %call_y = f32[] call(%p), to_apply=%y
      ROOT %result = f32[] cosine(%call_y)
    }

    %a {
      %p = f32[] parameter(0)
      %c = f32[] constant(5.0)
      %call_x = f32[] call(%p), to_apply=%x
      ROOT %result = f32[] add(%call_x, %c)
    }

    %b {
      %p = f32[] parameter(0)
      %f = f32[] fusion(%p), kind=kLoop, calls=%fusion.2
      %call_x = f32[] call(%p), to_apply=%x
      ROOT %result = f32[] subtract(%call_x, %f)
    }

    ENTRY %main {
      %p_entry = f32[] parameter(0)
      %call_a = f32[] call(%p_entry), to_apply=%a
      %call_b = f32[] call(%p_entry), to_apply=%b
      ROOT %result = f32[] add(%call_a, %call_b)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto original_module,
                       ParseAndReturnVerifiedModule(module_text));

  ASSERT_OK_AND_ASSIGN(auto module_split_group,
                       CreateHloModuleSplitGroup(*original_module));

  const HloLinkingManifest& linking_manifest =
      module_split_group->linking_manifest;
  auto* original_root = FindComputation(original_module.get(), "main");
  ASSERT_OK_AND_ASSIGN(const HloComputation* split_group_root,
                       module_split_group->GetClonedComputation(original_root));

  ASSERT_OK_AND_ASSIGN(auto linked_module,
                       LinkComputation(linking_manifest, split_group_root));
  HloVerifier verifier(HloVerifierOpts{});
  ASSERT_OK(verifier.Run(linked_module.get()));

  EXPECT_TRUE(AreHloModulesEquivalent(*original_module, *linked_module));

  ASSERT_OK_AND_ASSIGN(stream_executor::Platform * platform,
                       PlatformUtil::GetPlatform("cpu"));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Compiler> compiler,
                       Compiler::GetForPlatform(platform->id()));
  EXPECT_OK(compiler->RunHloPasses(original_module->Clone(),
                                   /*executor=*/nullptr,
                                   Compiler::CompileOptions{}));
  VLOG(6) << linked_module->ToString();
  EXPECT_OK(compiler->RunHloPasses(std::move(linked_module),
                                   /*executor=*/nullptr,
                                   Compiler::CompileOptions{}));
}

TEST_F(LinkingTest, LinkedNamesDoNotCollideWithClonedComputations) {
  // Nested computations are cloned into the linked module under their original
  // names, so one can already hold a name the linker assigns.
  constexpr absl::string_view module_text = R"(
    HloModule linked_name_clash

    linked.0 {
      x = f32[] parameter(0)
      ROOT neg = f32[] negate(x)
    }

    comp {
      p = f32[] parameter(0)
      ROOT f = f32[] fusion(p), kind=kLoop, calls=linked.0
    }

    ENTRY main {
      p = f32[] parameter(0)
      ROOT result = f32[] call(p), to_apply=comp
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto original_module,
                       ParseAndReturnVerifiedModule(module_text));
  ASSERT_OK_AND_ASSIGN(auto module_split_group,
                       CreateHloModuleSplitGroup(*original_module));
  auto* original_root = FindComputation(original_module.get(), "main");
  ASSERT_OK_AND_ASSIGN(const HloComputation* split_group_root,
                       module_split_group->GetClonedComputation(original_root));

  ASSERT_OK_AND_ASSIGN(
      auto linked_module,
      LinkComputation(module_split_group->linking_manifest, split_group_root));

  EXPECT_OK(
      linked_module->CheckUniqueNamesAndIdsForComputationsAndInstructions());
}

TEST_F(LinkingTest, LinkNonEntryComputationDoesNotCopyParentEntryConfigs) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule non_entry_link, input_output_alias={ {}: (0, {}, may-alias) }

%helper (x: s32[]) -> s32[] {
  %x = s32[] parameter(0)
  ROOT %neg = s32[] negate(s32[] %x)
}

ENTRY %main (p0: f32[4], p1: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  %p1 = f32[4] parameter(1)
  ROOT %add = f32[4] add(f32[4] %p0, f32[4] %p1)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloComputation* helper = FindComputation(module.get(), "helper");
  ASSERT_NE(helper, nullptr);

  HloLinkingManifest manifest;
  manifest.module_config = module->shared_config();
  manifest.compilation_environment =
      std::make_unique<CompilationEnvironments>(module->comp_envs());

  ASSERT_OK_AND_ASSIGN(auto linked_module, LinkComputation(manifest, helper));
  HloVerifier verifier(HloVerifierOpts{});
  EXPECT_OK(verifier.Run(linked_module.get()));
  EXPECT_FALSE(linked_module->input_output_alias_config().OutputHasAlias({}));
  EXPECT_EQ(linked_module->entry_computation_layout().parameter_count(), 1);
  EXPECT_EQ(
      linked_module->entry_computation_layout().result_shape().element_type(),
      S32);
}

TEST_F(LinkingTest, LinksComputationFromModuleWithoutEntryComputation) {
  auto source_module =
      std::make_unique<HloModule>("source", GetModuleConfigForTest());
  HloComputation::Builder builder("comp");
  builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {4}), "p0"));
  HloComputation* comp = source_module->AddEmbeddedComputation(builder.Build());

  HloLinkingManifest manifest;
  manifest.module_config = source_module->shared_config();
  manifest.compilation_environment =
      std::make_unique<CompilationEnvironments>(source_module->comp_envs());

  ASSERT_OK_AND_ASSIGN(auto linked_module, LinkComputation(manifest, comp));
  EXPECT_EQ(linked_module->entry_computation()->num_parameters(), 1);
}

TEST_F(LinkingTest, LinkComputationRejectsCallGraphCycle) {
  constexpr absl::string_view kModHlo = R"hlo(
HloModule cycle_mod

%stub (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %cc = f32[4] custom-call(f32[4] %p0), custom_call_target="stub"
}

ENTRY %main (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %c = f32[4] call(f32[4] %p0), to_apply=%stub
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto mod_a, ParseAndReturnVerifiedModule(kModHlo));
  ASSERT_OK_AND_ASSIGN(auto mod_b, ParseAndReturnVerifiedModule(kModHlo));

  HloLinkingManifest manifest;
  manifest.module_config = mod_a->shared_config();
  manifest.compilation_environment =
      std::make_unique<CompilationEnvironments>(mod_a->comp_envs());
  manifest.stub_links[mod_a->GetComputationWithName("stub")] =
      mod_b->entry_computation();
  manifest.stub_links[mod_b->GetComputationWithName("stub")] =
      mod_a->entry_computation();

  EXPECT_THAT(LinkComputation(manifest, mod_a->entry_computation()),
              absl_testing::StatusIs(absl::StatusCode::kInternal));
}

TEST_F(LinkingTest, LinkComputationIntoPreservesTargetCanonicalModuleId) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule metadata_test

ENTRY %main (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %neg = f32[4] negate(f32[4] %p0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto source_module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto target_module, ParseAndReturnVerifiedModule(kHlo));
  source_module->metadata()->set_module_group_name("source_group");
  source_module->metadata()->set_canonical_module_id(1111);
  target_module->metadata()->set_canonical_module_id(2222);

  HloLinkingManifest manifest;
  manifest.module_config = source_module->shared_config();
  manifest.compilation_environment =
      std::make_unique<CompilationEnvironments>(source_module->comp_envs());

  ASSERT_OK(LinkComputationInto(target_module.get(), manifest,
                                source_module->entry_computation())
                .status());
  EXPECT_EQ(target_module->metadata()->proto().module_group_name(),
            "source_group");
  EXPECT_EQ(target_module->metadata()->proto().canonical_module_id(), 2222);

  ASSERT_OK_AND_ASSIGN(
      auto linked_module,
      LinkComputation(manifest, source_module->entry_computation()));
  EXPECT_EQ(linked_module->metadata()->proto().module_group_name(),
            "source_group");
  EXPECT_EQ(linked_module->metadata()->proto().canonical_module_id(),
            linked_module->unique_id());
}

TEST_F(LinkingTest, LinkComputationIntoRejectsSameModuleRootOrPrincipal) {
  constexpr absl::string_view kRootHlo = R"hlo(
HloModule root_mod

%stub (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %cc = f32[4] custom-call(f32[4] %p0), custom_call_target="stub"
}

ENTRY %main (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %c = f32[4] call(f32[4] %p0), to_apply=%stub
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto root_mod, ParseAndReturnVerifiedModule(kRootHlo));
  ASSERT_OK_AND_ASSIGN(auto target_mod, ParseAndReturnVerifiedModule(kRootHlo));

  HloLinkingManifest empty_manifest;
  EXPECT_THAT(LinkComputationInto(target_mod.get(), empty_manifest,
                                  target_mod->entry_computation()),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  HloLinkingManifest same_module_principal_manifest;
  same_module_principal_manifest
      .stub_links[root_mod->GetComputationWithName("stub")] =
      target_mod->GetComputationWithName("stub");
  EXPECT_THAT(
      LinkComputationInto(target_mod.get(), same_module_principal_manifest,
                          root_mod->entry_computation()),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(LinkingTest, LinkComputationIntoLinksChainOfSplits) {
  constexpr absl::string_view kTargetHlo = R"hlo(
HloModule target_mod

ENTRY %old_main (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %old = f32[4] abs(f32[4] %p0)
}
)hlo";
  constexpr absl::string_view kSplit0Hlo = R"hlo(
HloModule split0

%stub1 (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %cc = f32[4] custom-call(f32[4] %p0), custom_call_target="stub"
}

ENTRY %main (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %c0 = f32[4] call(f32[4] %p0), to_apply=%stub1
}
)hlo";
  constexpr absl::string_view kSplit1Hlo = R"hlo(
HloModule split1

%stub2 (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %cc = f32[4] custom-call(f32[4] %p0), custom_call_target="stub"
}

ENTRY %mid (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %c1 = f32[4] call(f32[4] %p0), to_apply=%stub2
}
)hlo";
  constexpr absl::string_view kSplit2Hlo = R"hlo(
HloModule split2

ENTRY %leaf (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %neg = f32[4] negate(f32[4] %p0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto target_mod,
                       ParseAndReturnVerifiedModule(kTargetHlo));
  ASSERT_OK_AND_ASSIGN(auto split0, ParseAndReturnVerifiedModule(kSplit0Hlo));
  ASSERT_OK_AND_ASSIGN(auto split1, ParseAndReturnVerifiedModule(kSplit1Hlo));
  ASSERT_OK_AND_ASSIGN(auto split2, ParseAndReturnVerifiedModule(kSplit2Hlo));
  HloLinkingManifest manifest;
  manifest.stub_links[split0->GetComputationWithName("stub1")] =
      split1->entry_computation();
  manifest.stub_links[split1->GetComputationWithName("stub2")] =
      split2->entry_computation();

  ASSERT_OK_AND_ASSIGN(HloComputation * linked_entry,
                       LinkComputationInto(target_mod.get(), manifest,
                                           split0->entry_computation()));

  HloVerifier verifier(HloVerifierOpts{});
  EXPECT_OK(verifier.Run(target_mod.get()));
  EXPECT_EQ(target_mod->entry_computation(), linked_entry);
  EXPECT_EQ(target_mod->computation_count(), 3);
  const HloComputation* mid = linked_entry->root_instruction()->to_apply();
  const HloComputation* leaf = mid->root_instruction()->to_apply();
  EXPECT_EQ(leaf->root_instruction()->opcode(), HloOpcode::kNegate);
}

TEST_F(LinkingTest, LinkComputationIntoPreservesNonFlatDiamondCallGraph) {
  constexpr absl::string_view kTargetHlo = R"hlo(
HloModule target_mod

ENTRY %old_main (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %old = f32[4] abs(f32[4] %p0)
}
)hlo";
  constexpr absl::string_view kSplit0Hlo = R"hlo(
HloModule split0

%stub_a (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %cc = f32[4] custom-call(f32[4] %p0), custom_call_target="stub"
}

%stub_b (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %cc = f32[4] custom-call(f32[4] %p0), custom_call_target="stub"
}

ENTRY %main (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  %ca = f32[4] call(f32[4] %p0), to_apply=%stub_a
  %cb = f32[4] call(f32[4] %p0), to_apply=%stub_b
  ROOT %sum = f32[4] add(f32[4] %ca, f32[4] %cb)
}
)hlo";
  constexpr absl::string_view kBranchHlo = R"hlo(
HloModule branch

%stub_shared (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %cc = f32[4] custom-call(f32[4] %p0), custom_call_target="stub"
}

ENTRY %branch_entry (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %cs = f32[4] call(f32[4] %p0), to_apply=%stub_shared
}
)hlo";
  constexpr absl::string_view kSharedHlo = R"hlo(
HloModule shared_mod

ENTRY %shared (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %exp = f32[4] exponential(f32[4] %p0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto target_mod,
                       ParseAndReturnVerifiedModule(kTargetHlo));
  ASSERT_OK_AND_ASSIGN(auto split0, ParseAndReturnVerifiedModule(kSplit0Hlo));
  ASSERT_OK_AND_ASSIGN(auto split_a, ParseAndReturnVerifiedModule(kBranchHlo));
  ASSERT_OK_AND_ASSIGN(auto split_b, ParseAndReturnVerifiedModule(kBranchHlo));
  ASSERT_OK_AND_ASSIGN(auto split_shared,
                       ParseAndReturnVerifiedModule(kSharedHlo));
  HloLinkingManifest manifest;
  manifest.stub_links[split0->GetComputationWithName("stub_a")] =
      split_a->entry_computation();
  manifest.stub_links[split0->GetComputationWithName("stub_b")] =
      split_b->entry_computation();
  manifest.stub_links[split_a->GetComputationWithName("stub_shared")] =
      split_shared->entry_computation();
  manifest.stub_links[split_b->GetComputationWithName("stub_shared")] =
      split_shared->entry_computation();

  ASSERT_OK_AND_ASSIGN(HloComputation * linked_entry,
                       LinkComputationInto(target_mod.get(), manifest,
                                           split0->entry_computation()));

  HloVerifier verifier(HloVerifierOpts{});
  EXPECT_OK(verifier.Run(target_mod.get()));
  EXPECT_EQ(target_mod->computation_count(), 4);
  const HloInstruction* sum = linked_entry->root_instruction();
  const HloComputation* callee_a = sum->operand(0)->to_apply();
  const HloComputation* callee_b = sum->operand(1)->to_apply();
  const HloComputation* shared_from_a =
      callee_a->root_instruction()->to_apply();
  const HloComputation* shared_from_b =
      callee_b->root_instruction()->to_apply();
  EXPECT_EQ(shared_from_a, shared_from_b);
  EXPECT_EQ(shared_from_a->root_instruction()->opcode(), HloOpcode::kExp);
}

TEST_F(LinkingTest, LinkComputationIntoPreservesSharedNonStubWithinSplit) {
  constexpr absl::string_view kTargetHlo = R"hlo(
HloModule target_mod

ENTRY %old_main (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %old = f32[4] abs(f32[4] %p0)
}
)hlo";
  constexpr absl::string_view kSplit0Hlo = R"hlo(
HloModule split0

%helper (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %neg = f32[4] negate(f32[4] %p0)
}

ENTRY %main (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  %c0 = f32[4] call(f32[4] %p0), to_apply=%helper
  %c1 = f32[4] call(f32[4] %c0), to_apply=%helper
  ROOT %sum = f32[4] add(f32[4] %c0, f32[4] %c1)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto target_mod,
                       ParseAndReturnVerifiedModule(kTargetHlo));
  ASSERT_OK_AND_ASSIGN(auto split0, ParseAndReturnVerifiedModule(kSplit0Hlo));
  HloLinkingManifest manifest;

  ASSERT_OK_AND_ASSIGN(HloComputation * linked_entry,
                       LinkComputationInto(target_mod.get(), manifest,
                                           split0->entry_computation()));

  HloVerifier verifier(HloVerifierOpts{});
  EXPECT_OK(verifier.Run(target_mod.get()));
  EXPECT_EQ(target_mod->computation_count(), 2);
  const HloInstruction* sum = linked_entry->root_instruction();
  EXPECT_EQ(sum->operand(0)->to_apply(), sum->operand(1)->to_apply());
  EXPECT_EQ(sum->operand(0)->to_apply()->root_instruction()->opcode(),
            HloOpcode::kNegate);
}

TEST_F(LinkingTest, LinkComputationIntoClonesNonStubIndependentlyAcrossSplits) {
  constexpr absl::string_view kTargetHlo = R"hlo(
HloModule target_mod

ENTRY %old_main (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %old = f32[4] abs(f32[4] %p0)
}
)hlo";
  constexpr absl::string_view kSplit0Hlo = R"hlo(
HloModule split0

%helper (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %neg = f32[4] negate(f32[4] %p0)
}

%stub1 (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %cc = f32[4] custom-call(f32[4] %p0), custom_call_target="stub"
}

ENTRY %main (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  %h0 = f32[4] call(f32[4] %p0), to_apply=%helper
  %c1 = f32[4] call(f32[4] %p0), to_apply=%stub1
  ROOT %sum = f32[4] add(f32[4] %h0, f32[4] %c1)
}
)hlo";
  constexpr absl::string_view kSplit1Hlo = R"hlo(
HloModule split1

%helper (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %exp = f32[4] exponential(f32[4] %p0)
}

ENTRY %callee (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %h1 = f32[4] call(f32[4] %p0), to_apply=%helper
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto target_mod,
                       ParseAndReturnVerifiedModule(kTargetHlo));
  ASSERT_OK_AND_ASSIGN(auto split0, ParseAndReturnVerifiedModule(kSplit0Hlo));
  ASSERT_OK_AND_ASSIGN(auto split1, ParseAndReturnVerifiedModule(kSplit1Hlo));
  HloLinkingManifest manifest;
  manifest.stub_links[split0->GetComputationWithName("stub1")] =
      split1->entry_computation();

  ASSERT_OK_AND_ASSIGN(HloComputation * linked_entry,
                       LinkComputationInto(target_mod.get(), manifest,
                                           split0->entry_computation()));

  HloVerifier verifier(HloVerifierOpts{});
  EXPECT_OK(verifier.Run(target_mod.get()));
  EXPECT_EQ(target_mod->computation_count(), 4);
  const HloInstruction* sum = linked_entry->root_instruction();
  const HloComputation* helper0 = sum->operand(0)->to_apply();
  const HloComputation* callee1 = sum->operand(1)->to_apply();
  const HloComputation* helper1 = callee1->root_instruction()->to_apply();
  EXPECT_NE(helper0, helper1);
  EXPECT_EQ(helper0->root_instruction()->opcode(), HloOpcode::kNegate);
  EXPECT_EQ(helper1->root_instruction()->opcode(), HloOpcode::kExp);
}

TEST_F(LinkingTest, LinksStubNestedInsideNonStubSubcomputation) {
  constexpr absl::string_view kRootHlo = R"hlo(
HloModule root_mod

%stub (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %cc = f32[4] custom-call(f32[4] %p0), custom_call_target="stub"
}

%wrapper (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %c = f32[4] call(f32[4] %p0), to_apply=%stub
}

ENTRY %main (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %w = f32[4] call(f32[4] %p0), to_apply=%wrapper
}
)hlo";
  constexpr absl::string_view kPrincipalHlo = R"hlo(
HloModule principal_mod

ENTRY %impl (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %neg = f32[4] negate(f32[4] %p0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto root_mod, ParseAndReturnVerifiedModule(kRootHlo));
  ASSERT_OK_AND_ASSIGN(auto principal_mod,
                       ParseAndReturnVerifiedModule(kPrincipalHlo));

  HloLinkingManifest manifest;
  manifest.module_config = root_mod->shared_config();
  manifest.compilation_environment =
      std::make_unique<CompilationEnvironments>(root_mod->comp_envs());
  manifest.stub_links[root_mod->GetComputationWithName("stub")] =
      principal_mod->entry_computation();

  ASSERT_OK_AND_ASSIGN(
      auto linked_module,
      LinkComputation(manifest, root_mod->entry_computation()));
  const HloComputation* wrapper =
      linked_module->entry_computation()->root_instruction()->to_apply();
  const HloComputation* linked_callee = wrapper->root_instruction()->to_apply();
  EXPECT_EQ(linked_callee->root_instruction()->opcode(), HloOpcode::kNegate);
}

TEST_F(LinkingTest, LinksStubInMultiLevelNestedNonStubDiamond) {
  constexpr absl::string_view kRootHlo = R"hlo(
HloModule root_mod

%stub (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %cc = f32[4] custom-call(f32[4] %p0), custom_call_target="stub"
}

%shared (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %c = f32[4] call(f32[4] %p0), to_apply=%stub
}

%left (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %c = f32[4] call(f32[4] %p0), to_apply=%shared
}

%right (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %c = f32[4] call(f32[4] %p0), to_apply=%shared
}

ENTRY %main (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  %l = f32[4] call(f32[4] %p0), to_apply=%left
  %r = f32[4] call(f32[4] %p0), to_apply=%right
  ROOT %sum = f32[4] add(f32[4] %l, f32[4] %r)
}
)hlo";
  constexpr absl::string_view kPrincipalHlo = R"hlo(
HloModule principal_mod

ENTRY %impl (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %neg = f32[4] negate(f32[4] %p0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto root_mod, ParseAndReturnVerifiedModule(kRootHlo));
  ASSERT_OK_AND_ASSIGN(auto principal_mod,
                       ParseAndReturnVerifiedModule(kPrincipalHlo));

  HloLinkingManifest manifest;
  manifest.module_config = root_mod->shared_config();
  manifest.compilation_environment =
      std::make_unique<CompilationEnvironments>(root_mod->comp_envs());
  manifest.stub_links[root_mod->GetComputationWithName("stub")] =
      principal_mod->entry_computation();

  ASSERT_OK_AND_ASSIGN(
      auto linked_module,
      LinkComputation(manifest, root_mod->entry_computation()));
  const HloInstruction* sum =
      linked_module->entry_computation()->root_instruction();
  const HloComputation* left = sum->operand(0)->to_apply();
  const HloComputation* right = sum->operand(1)->to_apply();
  const HloComputation* left_shared = left->root_instruction()->to_apply();
  const HloComputation* right_shared = right->root_instruction()->to_apply();
  EXPECT_EQ(left_shared, right_shared);
  const HloComputation* linked_callee =
      left_shared->root_instruction()->to_apply();
  EXPECT_EQ(linked_callee->root_instruction()->opcode(), HloOpcode::kNegate);
}

TEST_F(LinkingTest, LinksStubInNonFirstConditionalBranch) {
  constexpr absl::string_view kRootHlo = R"hlo(
HloModule root_mod

%stub (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %cc = f32[4] custom-call(f32[4] %p0), custom_call_target="stub"
}

%true_branch (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %exp = f32[4] exponential(f32[4] %p0)
}

%false_branch (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %c = f32[4] call(f32[4] %p0), to_apply=%stub
}

ENTRY %main (cond_pred: pred[], p0: f32[4]) -> f32[4] {
  %cond_pred = pred[] parameter(0)
  %p0 = f32[4] parameter(1)
  ROOT %cond = f32[4] conditional(pred[] %cond_pred, f32[4] %p0, f32[4] %p0),
      true_computation=%true_branch, false_computation=%false_branch
}
)hlo";
  constexpr absl::string_view kPrincipalHlo = R"hlo(
HloModule principal_mod

ENTRY %impl (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %neg = f32[4] negate(f32[4] %p0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto root_mod, ParseAndReturnVerifiedModule(kRootHlo));
  ASSERT_OK_AND_ASSIGN(auto principal_mod,
                       ParseAndReturnVerifiedModule(kPrincipalHlo));

  HloLinkingManifest manifest;
  manifest.module_config = root_mod->shared_config();
  manifest.compilation_environment =
      std::make_unique<CompilationEnvironments>(root_mod->comp_envs());
  manifest.stub_links[root_mod->GetComputationWithName("stub")] =
      principal_mod->entry_computation();

  ASSERT_OK_AND_ASSIGN(
      auto linked_module,
      LinkComputation(manifest, root_mod->entry_computation()));
  const HloInstruction* cond =
      linked_module->entry_computation()->root_instruction();
  const HloComputation* false_branch = cond->false_computation();
  const HloComputation* linked_callee =
      false_branch->root_instruction()->to_apply();
  EXPECT_EQ(linked_callee->root_instruction()->opcode(), HloOpcode::kNegate);
}

TEST_F(LinkingTest, LinksStubNestedInsideAsyncStart) {
  constexpr absl::string_view kRootHlo = R"hlo(
HloModule root_mod

%stub (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %cc = f32[4] custom-call(f32[4] %p0), custom_call_target="stub"
}

%async_body (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %c = f32[4] call(f32[4] %p0), to_apply=%stub
}

ENTRY %main (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  %start = ((f32[4]), f32[4]) async-start(f32[4] %p0), calls=%async_body
  ROOT %done = f32[4] async-done(((f32[4]), f32[4]) %start)
}
)hlo";
  constexpr absl::string_view kPrincipalHlo = R"hlo(
HloModule principal_mod

ENTRY %impl (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %neg = f32[4] negate(f32[4] %p0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto root_mod, ParseAndReturnVerifiedModule(kRootHlo));
  ASSERT_OK_AND_ASSIGN(auto principal_mod,
                       ParseAndReturnVerifiedModule(kPrincipalHlo));

  HloLinkingManifest manifest;
  manifest.module_config = root_mod->shared_config();
  manifest.compilation_environment =
      std::make_unique<CompilationEnvironments>(root_mod->comp_envs());
  manifest.stub_links[root_mod->GetComputationWithName("stub")] =
      principal_mod->entry_computation();

  ASSERT_OK_AND_ASSIGN(
      auto linked_module,
      LinkComputation(manifest, root_mod->entry_computation()));
  const HloInstruction* done =
      linked_module->entry_computation()->root_instruction();
  const HloComputation* async_body = done->async_wrapped_computation();
  const HloComputation* linked_callee =
      async_body->root_instruction()->to_apply();
  EXPECT_EQ(linked_callee->root_instruction()->opcode(), HloOpcode::kNegate);
}

}  // namespace
}  // namespace xla::parallel
