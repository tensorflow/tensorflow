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

#include "xla/hlo/ir/hlo_module.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/hash/hash.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/text_format.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/ir/stack_frames.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/buffer_value.h"
#include "xla/service/compilation_environments.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_proto_util.h"
#include "xla/service/logical_buffer.h"
#include "xla/shape.h"
#include "xla/shape_layout.h"
#include "xla/shape_util.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/fingerprint.h"

namespace xla {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Pointwise;
using ::testing::Property;
using ::testing::StrEq;
using ::testing::UnorderedElementsAre;
using ::tsl::proto_testing::EqualsProto;

// Adapts the internal equals proto to work with PointWise
MATCHER(EqualsProto, "") {
  const auto& a = ::testing::get<0>(arg);
  const auto& b = ::testing::get<1>(arg);
  return ::testing::Matches(tsl::proto_testing::EqualsProto(b))(a);
}

OriginalValueRecoveryTableProto ClearRecoveryModuleIds(
    OriginalValueRecoveryTableProto proto) {
  for (auto& entry : *proto.mutable_entries()) {
    if (entry.has_recovery_module()) {
      entry.mutable_recovery_module()->clear_id();
    }
  }
  return proto;
}

TEST(HloModuleTest, AbslHashValue) {
  HloModule module1("temp_module", HloModuleConfig());
  HloModule module2("temp_module3", HloModuleConfig());
  EXPECT_EQ(absl::HashOf(module1), absl::HashOf(module2));

  absl::string_view hlo = R"(
      HloModule m1
        ENTRY main {
          a = f32[] parameter(0)
          b = f32[] parameter(1)
        ROOT res = f32[] multiply(a, b)
      })";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module3,
                          ParseAndReturnUnverifiedModule(hlo));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module4,
                          ParseAndReturnUnverifiedModule(hlo));
  EXPECT_EQ(absl::HashOf(*module3), absl::HashOf(*module4));
  EXPECT_NE(absl::HashOf(module1), absl::HashOf(*module4));
}

TEST(HloModuleTest, ToFingerprint) {
  auto fp = [](const HloModule& module,
               std::optional<absl::btree_map<std::string, NumericOrString>>
                   custom_fields) {
    return custom_fields.has_value()
               ? module.ToFingerprint(HloPrintOptions::ModuleFingerprint(),
                                      *custom_fields)
               : module.ToFingerprint(HloPrintOptions::ModuleFingerprint());
  };
  HloModule module1("m1", HloModuleConfig());
  HloModule module2("m2", HloModuleConfig());
  EXPECT_EQ(fp(module1, std::nullopt), fp(module2, std::nullopt));

  absl::string_view hlo = R"(
      HloModule m3
        ENTRY main {
          a = f32[] parameter(0)
          b = f32[] parameter(1)
        ROOT res = f32[] multiply(a, b)
      })";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module3,
                          ParseAndReturnUnverifiedModule(hlo));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module4,
                          ParseAndReturnUnverifiedModule(hlo));
  EXPECT_EQ(fp(*module3, std::nullopt), fp(*module4, std::nullopt));
  EXPECT_NE(fp(module1, std::nullopt), fp(*module4, std::nullopt));

  const absl::btree_map<std::string, NumericOrString> custom_fields = {
      {"parameter_0", int64_t{50}},
      {"parameter_1", "string_value"},
      {"parameter_2", 10.594},
  };

  EXPECT_NE(fp(*module3, custom_fields), fp(*module3, std::nullopt));
  EXPECT_NE(fp(module1, custom_fields), fp(*module4, custom_fields));

  EXPECT_EQ(fp(*module3, custom_fields), fp(*module4, custom_fields));
  EXPECT_EQ(fp(*module4, custom_fields), fp(*module4, custom_fields));

  const absl::btree_map<std::string, NumericOrString> custom_fields2 = {
      {"parameter_0", int64_t{1}},
  };
  EXPECT_NE(fp(*module3, custom_fields), fp(*module3, custom_fields2));
}

TEST(HloModuleTest, MutableAndReadOnlyConfigEquals) {
  HloModuleConfig config1;
  config1.set_device_type("GPU");
  HloModule m1("-", config1);
  EXPECT_EQ(m1.config().device_type(), "GPU");
  EXPECT_EQ(&m1.mutable_config(), &m1.config());
  EXPECT_EQ(m1.shared_config().get(), &m1.config());

  m1.mutable_config().set_device_type("TPU");

  EXPECT_EQ(m1.config().device_type(), "TPU");
  EXPECT_EQ(&m1.mutable_config(), &m1.config());
}

TEST(HloModuleTest, SharedConfig) {
  HloModuleConfig config1;
  config1.set_device_type("first");
  config1.set_device_memory_size(7);
  HloModule m1("-", config1);
  HloModule m2("-", m1.shared_config(),
               std::make_unique<CompilationEnvironments>());
  EXPECT_EQ(&m1.config(), &m2.config())
      << "Shared config referres to the same object.";
  EXPECT_EQ(m1.shared_config().use_count(), 3);
  m1.mutable_config().set_device_type("second");
  EXPECT_NE(&m1.config(), &m2.config()) << "Config is copied on modification.";
  EXPECT_EQ(m1.config().device_type(), "second");
  EXPECT_EQ(m2.config().device_type(), "first");
  EXPECT_EQ(m1.config().device_memory_size(), m2.config().device_memory_size());
  EXPECT_EQ(m1.shared_config().use_count(), 2);
  EXPECT_EQ(m2.shared_config().use_count(), 2);
}

TEST(HloModuleTest, CanonicalizeComputationLocalIds) {
  absl::string_view hlo_string = R"(
HloModule my_module

comp1 {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  mul0 = f32[] multiply(p0, p1)
  add0 = f32[] add(p0, p1)
  ROOT out = f32[] add(add0, mul0)
}

ENTRY entry {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  mul0 = f32[] multiply(p0, p1)
  add0 = f32[] add(p0, p1)
  ROOT out = f32[] add(add0, mul0)
})";

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnUnverifiedModule(hlo_string));

  HloComputation* comp1 = module->GetComputationWithName("comp1");
  HloComputation* entry = module->entry_computation();

  auto get_local_id = [](HloComputation* comp, absl::string_view name) {
    for (const auto& inst : comp->instructions()) {
      if (absl::StrContains(inst->name(), name)) {
        return inst->local_id();
      }
    }
    return -1;
  };

  // Verify initial IDs reflect construction order (mul0 then add0).
  EXPECT_EQ(get_local_id(comp1, "mul0"), 2);
  EXPECT_EQ(get_local_id(comp1, "add0"), 3);
  EXPECT_EQ(get_local_id(entry, "mul0"), 2);
  EXPECT_EQ(get_local_id(entry, "add0"), 3);

  module->CanonicalizeComputationLocalIds();

  // We expect the post-order: p0, p1, add0, mul0, out
  // So IDs should be 0, 1, 2, 3, 4 respectively.

  EXPECT_EQ(get_local_id(comp1, "p0"), 0);
  EXPECT_EQ(get_local_id(comp1, "p1"), 1);
  EXPECT_EQ(get_local_id(comp1, "add0"), 2);
  EXPECT_EQ(get_local_id(comp1, "mul0"), 3);
  EXPECT_EQ(get_local_id(comp1, "out"), 4);

  EXPECT_EQ(get_local_id(entry, "p0"), 0);
  EXPECT_EQ(get_local_id(entry, "p1"), 1);
  EXPECT_EQ(get_local_id(entry, "add0"), 2);
  EXPECT_EQ(get_local_id(entry, "mul0"), 3);
  EXPECT_EQ(get_local_id(entry, "out"), 4);
}

// Common patter across XLA. Besides possibility of a dangling pointer issue
// this pattern creates 2 copies. A better way is to use
// HloModule::shared_config()
TEST(HloModuleTest, GetModifySetConfig) {
  HloModuleConfig config1;
  config1.set_device_type("GPU");
  config1.set_device_memory_size(7);
  HloModule m1("-", config1);
  HloModuleConfig temp = m1.config();  // copy
  EXPECT_NE(&temp, &m1.config());
  temp.set_device_type("TPU");
  m1.set_config(temp);  // copy
  EXPECT_EQ(m1.config().device_type(), "TPU");
  EXPECT_EQ(m1.config().device_memory_size(), 7);
  EXPECT_EQ(&m1.config(), &m1.mutable_config());
}

void CreateComputation(HloModule& module, absl::string_view name, bool is_entry,
                       HloSchedule& schedule) {
  HloComputation::Builder builder(name);
  Shape shape = ShapeUtil::MakeShape(F32, {2, 3});

  builder.AddInstruction(HloInstruction::CreateParameter(0, shape, "p0"));

  HloComputation* c =
      module.AddComputationAndUnifyNamesAndIds(builder.Build(), is_entry);
  schedule.set_sequence(c, {c->root_instruction()});

  if (!is_entry) {
    HloInstruction* call = module.entry_computation()->AddInstruction(
        HloInstruction::CreateCall(shape, {}, c));
    HloInstructionSequence& sequence =
        schedule.GetOrCreateSequence(module.entry_computation());
    sequence.push_back(call);
  }
}

const char* kCloneSuffix = "clone";

std::string GetCloneName(absl::string_view name) {
  return absl::StrCat(name, ".", kCloneSuffix);
}

TEST(HloModuleTest, CloneGeneral) {
  HloModule m1("temp_module", HloModuleConfig());
  HloSchedule schedule(&m1);
  CreateComputation(m1, "TestComputation1", true, schedule);
  CreateComputation(m1, "TestComputation3", false, schedule);
  CreateComputation(m1, "TestComputation2", false, schedule);
  m1.metadata()->set_module_group_name("test");
  CHECK_OK(m1.set_schedule(schedule));
  m1.AddCrossProgramPrefetch(7, ShapeIndex({8}), 100);

  std::unique_ptr<HloModule> m2 = m1.Clone(kCloneSuffix);

  EXPECT_EQ(&m1.config(), &m2->config());
  EXPECT_EQ(GetCloneName(m1.entry_computation()->name()),
            m2->entry_computation()->name());

  EXPECT_EQ(m1.schedule()
                .sequence(m1.entry_computation())
                .instructions()
                .front()
                ->name(),
            m2->schedule()
                .sequence(m2->entry_computation())
                .instructions()
                .front()
                ->name());
  EXPECT_EQ(m1.metadata()->proto().module_group_name(), "test");
  EXPECT_EQ(m2->metadata()->proto().module_group_name(), "test");
  EXPECT_EQ(m1.metadata()->proto().canonical_module_id(), m1.unique_id());
  EXPECT_EQ(m2->metadata()->proto().canonical_module_id(), m2->unique_id());

  EXPECT_EQ(m1.CrossProgramPrefetches().front().alt_memory_offset,
            m2->CrossProgramPrefetches().front().alt_memory_offset);

  EXPECT_EQ(m1.computation_count(), m2->computation_count());
  size_t i = 0;
  auto m1_computations = m1.computations();
  auto m2_computations = m2->computations();
  for (auto it1 = m1_computations.begin(), it2 = m2_computations.begin();
       it1 != m1_computations.end() && it2 != m2_computations.end();
       ++it1, ++it2) {
    const HloComputation *c1 = *it1, *c2 = *it2;
    EXPECT_EQ(GetCloneName(c1->name()), c2->name())
        << "Computation sequence mismatch at " << i;
  }
}

TEST(HloModuleTest, CloneWithContextGeneral) {
  HloModule m1("temp_module", HloModuleConfig());
  HloSchedule schedule(&m1);
  CreateComputation(m1, "TestComputation1", true, schedule);
  CreateComputation(m1, "TestComputation3", false, schedule);
  CreateComputation(m1, "TestComputation2", false, schedule);
  CHECK_OK(m1.set_schedule(schedule));
  m1.AddCrossProgramPrefetch(7, ShapeIndex({8}), 100);

  auto [m2, clone_context] = m1.CloneWithContext(kCloneSuffix);

  EXPECT_EQ(&m1.config(), &m2->config());
  EXPECT_EQ(GetCloneName(m1.entry_computation()->name()),
            m2->entry_computation()->name());

  EXPECT_EQ(m1.schedule()
                .sequence(m1.entry_computation())
                .instructions()
                .front()
                ->name(),
            m2->schedule()
                .sequence(m2->entry_computation())
                .instructions()
                .front()
                ->name());

  EXPECT_EQ(m1.CrossProgramPrefetches().front().alt_memory_offset,
            m2->CrossProgramPrefetches().front().alt_memory_offset);

  EXPECT_EQ(m1.computation_count(), m2->computation_count());
  size_t i = 0;
  auto m1_computations = m1.computations();
  auto m2_computations = m2->computations();
  for (auto it1 = m1_computations.begin(), it2 = m2_computations.begin();
       it1 != m1_computations.end() && it2 != m2_computations.end();
       ++it1, ++it2) {
    const HloComputation *c1 = *it1, *c2 = *it2;
    EXPECT_EQ(GetCloneName(c1->name()), c2->name())
        << "Computation sequence mismatch at " << i;
    EXPECT_EQ(clone_context->FindComputation(c1), c2);
  }
}

TEST(HloModuleTest, CloneAndShareConfig) {
  HloModule m1("-", HloModuleConfig());
  std::unique_ptr<HloModule> pm2 = m1.Clone(kCloneSuffix);
  EXPECT_EQ(&m1.config(), &pm2->config());
  EXPECT_EQ(m1.shared_config().use_count(), 3);
}

TEST(HloModuleTest, CloneWithNewConfig) {
  HloModuleConfig config1;
  config1.set_device_type("GPU");
  config1.set_device_memory_size(7);
  HloModule m1("-", HloModuleConfig());

  HloModuleConfig temp = m1.config();  // copy
  temp.set_device_memory_size(10);

  std::unique_ptr<HloModule> pm2 = m1.Clone("clone", temp);

  EXPECT_NE(&m1.config(), &pm2->config());
  EXPECT_EQ(m1.shared_config().use_count(), 2);
  EXPECT_EQ(pm2->shared_config().use_count(), 2);
  EXPECT_EQ(pm2->config().device_type(), m1.config().device_type());
  EXPECT_NE(pm2->config().device_memory_size(),
            m1.config().device_memory_size());
}

TEST(HloModuleTest, ClonePreservesStackFrameIndex) {
  HloModule m1("temp_module", HloModuleConfig());
  HloSchedule schedule(&m1);
  CreateComputation(m1, "TestComputation1", true, schedule);
  CHECK_OK(m1.set_schedule(schedule));

  StackFrameIndexProto stack_frame_index;
  stack_frame_index.add_file_names("file1.cc");
  stack_frame_index.add_function_names("func1");
  auto* file_location = stack_frame_index.add_file_locations();
  file_location->set_file_name_id(1);
  file_location->set_function_name_id(1);
  file_location->set_line(10);
  file_location->set_column(5);
  auto* stack_frame = stack_frame_index.add_stack_frames();
  stack_frame->set_file_location_id(1);
  stack_frame->set_parent_frame_id(0);
  m1.set_stack_frames(StackFrames::FromProto(stack_frame_index).value());

  std::unique_ptr<HloModule> m2 = m1.Clone(kCloneSuffix);

  EXPECT_FALSE(m2->stack_frames().empty());
  EXPECT_THAT(m2->stack_frames().proto(),
              tsl::proto_testing::EqualsProto(stack_frame_index));
}

TEST(HloModuleTest, UniqueIdProvidesComputationPrefix) {
  HloModule m1("temp_module", HloModuleConfig());
  HloSchedule schedule(&m1);
  CreateComputation(m1, "TestComputation1", true, schedule);
  CreateComputation(m1, "TestComputation2", false, schedule);
  CreateComputation(m1, "TestComputation3", false, schedule);
  TF_EXPECT_OK(m1.set_schedule(schedule));

  EXPECT_EQ(m1.GetComputationWithName("TestComputation1")
                ->GetInstructionWithName("p0")
                ->unique_id(),
            0);
  EXPECT_EQ(m1.GetComputationWithName("TestComputation2")
                ->GetInstructionWithName("p0.1")
                ->unique_id(),
            (static_cast<int64_t>(1) << 32) + 0);
  EXPECT_EQ(m1.GetComputationWithName("TestComputation1")
                ->GetInstructionWithName("call")
                ->unique_id(),
            1);
  EXPECT_EQ(m1.GetComputationWithName("TestComputation3")
                ->GetInstructionWithName("p0.2")
                ->unique_id(),
            (static_cast<int64_t>(2) << 32) + 0);
  EXPECT_EQ(m1.GetComputationWithName("TestComputation1")
                ->GetInstructionWithName("call.1")
                ->unique_id(),
            2);
}

TEST(HloModuleTest, ClonePreservesUniqueId) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnUnverifiedModule(R"(
    HloModule m

    add {
      p0 = f16[] parameter(0)
      p1 = f16[] parameter(1)
      ROOT add = f16[] add(p0, p1)
    }

    // HloModule::Clone() deletes dead code.
    dead_code {
      p0 = f16[] parameter(0)
      p1 = f16[] parameter(1)
      ROOT add = f16[] add(p0, p1)
    }

    ENTRY main {
      p0 = f16[10000000]{0} parameter(0)
      p1 = f16[10000000]{0} parameter(1)
      ar0 = f16[10000000]{0} all-reduce(p0), replica_groups={}, to_apply=add
      ar1 = f16[10000000]{0} all-reduce(p1), replica_groups={}, to_apply=add
      ROOT result = tuple(ar0, ar1)
    }
  )"));

  // Annotate all instructions with a unique id. Frontend attributes are
  // preserved when cloning.
  static constexpr char kUniqueIdAttr[] = "collective_id";
  hlo_query::ForEachInstructionWithPred(
      *module, HloPredicateTrue, [](HloInstruction* instr) {
        instr->set_frontend_attribute(kUniqueIdAttr,
                                      absl::StrCat(instr->unique_id()));
      });

  std::unique_ptr<HloModule> clone = module->Clone(kCloneSuffix);
  hlo_query::ForEachInstructionWithPred(
      *clone, HloPredicateTrue, [](HloInstruction* instr) {
        EXPECT_EQ(instr->get_frontend_attribute(kUniqueIdAttr),
                  absl::StrCat(instr->unique_id()))
            << "unique_id differs for " << instr->ToString();
      });
}

TEST(HloModuleTest, AbslHashInstructionOrdering) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module1,
                          ParseAndReturnUnverifiedModule(R"(
      HloModule HashTest

      ENTRY main {
        a = f32[32,32] parameter(0)
        b = f32[32,32] parameter(1)
        c = f32[32,32] parameter(2)
        add.0 = f32[32,32] add(a, b)
        add.1 = f32[32,32] add(b, c)
        ROOT result = f32[32,32] add(add.0, add.1)
      }
      )"));

  // Add.0 and add.1 are swapped.
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module2,
                          ParseAndReturnUnverifiedModule(R"(
    HloModule HashTest
      ENTRY main {
        a = f32[32,32] parameter(0)
        b = f32[32,32] parameter(1)
        c = f32[32,32] parameter(2)
        add.1 = f32[32,32] add(b, c)    // Swapped with below
        add.0 = f32[32,32] add(a, b)    // Swapped with above
        ROOT result = f32[32,32] add(add.0, add.1)
      }
    )"));

  EXPECT_EQ(absl::HashOf(*module1), absl::HashOf(*module2));
}

TEST(HloModuleTest, AbslHashInstructionOpcodes) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module1,
                          ParseAndReturnUnverifiedModule(R"(
      HloModule HashTest

      ENTRY main {
        a = f32[32,32] parameter(0)
        b = f32[32,32] parameter(1)
        c = f32[32,32] parameter(2)
        add.0 = f32[32,32] add(a, b)
        add.1 = f32[32,32] add(b, c)
        ROOT result = f32[32,32] add(add.0, add.1)
      }
      )"));

  // Second add changed to sub
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module2,
                          ParseAndReturnUnverifiedModule(R"(
    HloModule HashTest
      ENTRY main {
        a = f32[32,32] parameter(0)
        b = f32[32,32] parameter(1)
        c = f32[32,32] parameter(2)
        add.0 = f32[32,32] add(a, b)
        add.1 = f32[32,32] subtract(b, c)  // Changed from add to subtract
        ROOT result = f32[32,32] add(add.0, add.1)
      }
    )"));

  EXPECT_NE(absl::HashOf(*module1), absl::HashOf(*module2));
}

TEST(HloModuleTest, AbslHashInstructionShapes) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module1,
                          ParseAndReturnUnverifiedModule(R"(
      HloModule HashTest

      ENTRY main {
        a = f32[32,32] parameter(0)
        b = f32[32,32] parameter(1)
        c = f32[32,32] parameter(2)
        add.0 = f32[32,32] add(a, b)
        add.1 = f32[32,32] add(b, c)
        ROOT result = f32[32,32] add(add.0, add.1)
      }
      )"));

  // Second add has different shape.
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module2,
                          ParseAndReturnUnverifiedModule(R"(
    HloModule HashTest
      ENTRY main {
        // Shapes changed from [32,32] to [16,16]
        a = f32[16,16] parameter(0)
        b = f32[16,16] parameter(1)
        c = f32[16,16] parameter(2)
        add.0 = f32[16,16] add(a, b)
        add.1 = f32[16,16] add(b, c)
        ROOT result = f32[16,16] add(add.0, add.1)
      }
    )"));

  EXPECT_NE(absl::HashOf(*module1), absl::HashOf(*module2));
}

TEST(HloModuleTest, AbslHashInstructionNaming) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module1,
                          ParseAndReturnUnverifiedModule(R"(
      HloModule HashTest

      ENTRY main {
        a = f32[32,32] parameter(0)
        b = f32[32,32] parameter(1)
        c = f32[32,32] parameter(2)
        add.0 = f32[32,32] add(a, b)
        add.1 = f32[32,32] add(b, c)
        ROOT result = f32[32,32] add(add.0, add.1)
      }
      )"));

  // Add x to all names
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module2,
                          ParseAndReturnUnverifiedModule(R"(
      HloModule HashTest

      ENTRY main {
        // All names changed to <name>x
        ax = f32[32,32] parameter(0)
        bx = f32[32,32] parameter(1)
        cx = f32[32,32] parameter(2)
        add.0x = f32[32,32] add(ax, bx)
        add.1x = f32[32,32] add(bx, cx)
        ROOT resultx = f32[32,32] add(add.0x, add.1x)
      }
      )"));

  EXPECT_EQ(absl::HashOf(*module1), absl::HashOf(*module2));
}

TEST(HloModuleTest, AbslHashGraphChanges) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module1,
                          ParseAndReturnUnverifiedModule(R"(
      HloModule HashTest

      ENTRY main {
        a = f32[32,32] parameter(0)
        b = f32[32,32] parameter(1)
        c = f32[32,32] parameter(2)
        add.0 = f32[32,32] add(a, b)
        add.1 = f32[32,32] add(b, c)
        ROOT result = f32[32,32] add(add.0, add.1)
      }
      )"));

  // Changed from (a+b)+(b+c) to ((a+b)+c)+a
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module2,
                          ParseAndReturnUnverifiedModule(R"(
      HloModule HashTest

      ENTRY main {
        a = f32[32,32] parameter(0)
        b = f32[32,32] parameter(1)
        c = f32[32,32] parameter(2)
        add.0 = f32[32,32] add(a, b)
        add.1 = f32[32,32] add(add.0, c)       // Changed from add(b, c)
        ROOT result = f32[32,32] add(add.1, a) // Changed from add(add.0, add.1)
      }
      )"));

  EXPECT_NE(absl::HashOf(*module1), absl::HashOf(*module2));
}

TEST(HloModuleTest, AbslHashParameterChanges) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module1,
                          ParseAndReturnUnverifiedModule(R"(
      HloModule HashTest

      ENTRY main {
        a = f32[32,32] parameter(0)
        b = f32[32,32] parameter(1)
        c = f32[32,32] parameter(2)
        add.0 = f32[32,32] add(a, b)
        add.1 = f32[32,32] add(b, c)
        ROOT result = f32[32,32] add(add.0, add.1)
      }
      )"));

  // Change parameter numbers
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module2,
                          ParseAndReturnUnverifiedModule(R"(
      HloModule HashTest

      ENTRY main {
        a = f32[32,32] parameter(1)  // Changed from parameter(0)
        b = f32[32,32] parameter(0)  // Changed from parameter(1)
        c = f32[32,32] parameter(2)
        add.0 = f32[32,32] add(a, b)
        add.1 = f32[32,32] add(b, c)
        ROOT result = f32[32,32] add(add.0, add.1)
      }
      )"));

  EXPECT_NE(absl::HashOf(*module1), absl::HashOf(*module2));
}

TEST(HloModuleTest, AbslHashConstantValues) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module1,
                          ParseAndReturnUnverifiedModule(R"(
    HloModule HashTest

    ENTRY main {
      a = s32[32,32] parameter(0)
      c = s32[] constant(42)
      b = s32[32,32] broadcast(c), dimensions={}
      ROOT result = s32[32,32] add(a, b)
    }
      )"));

  // Changed from 42 to 43
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module2,
                          ParseAndReturnUnverifiedModule(R"(
    HloModule HashTest

    ENTRY main {
      a = s32[32,32] parameter(0)
      c = s32[] constant(43)  // Changed from constant(42)
      b = s32[32,32] broadcast(c), dimensions={}
      ROOT result = s32[32,32] add(a, b)
    }
      )"));

  EXPECT_NE(absl::HashOf(*module1), absl::HashOf(*module2));
}

TEST(HloModuleTest, CheckToStringHonorsDebugOptions) {
  // Check that the debug options xla_dump_large_constants,
  // xla_syntax_sugar_async_ops are honored.
  const char* hlo = R"(
  HloModule test

  async_computation {
    a = f32[32,32] parameter(0)
    b = f32[32,32] parameter(1)
    ROOT result = f32[32,32] subtract(a, b)
  }

  ENTRY main {
    a = f32[32,32] parameter(0)
    b = f32[32,32] parameter(1)
    c = f32[32,32] parameter(2)
    add = f32[32,32] add(a, b), metadata={op_type="add", op_name="my_add", source_file="my_file.cc", source_line=123}
    large_constant = f32[16]{0} constant({42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42})
    async_start = ((f32[32,32], f32[32,32]), f32[32,32]) async-start(add, c), calls=async_computation
    async_done = f32[32,32] async-done(async_start)
    ROOT result = tuple(async_done, large_constant)
  })";

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnUnverifiedModule(hlo));
  DebugOptions& db_options = module->mutable_config().mutable_debug_options();
  // Setting non-default values for these w.r.t the PrintOptions class.
  db_options.set_xla_dump_large_constants(true);
  db_options.set_xla_dump_disable_metadata(true);
  db_options.set_xla_syntax_sugar_async_ops(false);
  TF_ASSERT_OK_AND_ASSIGN(bool filecheck_matched,
                          RunFileCheck(module->ToString(), R"(
    // CHECK:     {{.+}} = f32[32,32]{1,0} add({{.+}}){{$}}
    // CHECK-NOT: subtract-start
    // CHECK-DAG: {{.+}} = f32[16]{0} constant({42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42})
    // CHECK-DAG: {{.+}} = ((f32[32,32]{1,0}, f32[32,32]{1,0}), f32[32,32]{1,0}) async-start({{.+}})
    // CHECK-NOT: subtract-done
  )"));
  EXPECT_TRUE(filecheck_matched);
}

TEST(HloModuleTest, CheckToStringSortsBackendConfig) {
  const char* hlo = R"(
  HloModule test

  ENTRY main {
    ROOT custom-call = () custom-call(), custom_call_target="test", backend_config={"tuning_knobs":{"3":"0","2":"2"}}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  EXPECT_THAT(
      module->ToString(),
      ::testing::HasSubstr(
          R"json(backend_config={"tuning_knobs":{"2":"2","3":"0"}})json"));
}

TEST(HloModuleTest, TestCallersAndCallees) {
  const char* hlo = R"(
    HloModule jit_h

    f {
      p0 = f32[] parameter(0)
      ROOT sine.4 = f32[] sine(p0)
    }

    g {
      p0 = f32[] parameter(0)
      call.f.0 = f32[] call(p0), to_apply=f
      ROOT call.f.1 = f32[] call(call.f.0), to_apply=f
    }

    h {
      ROOT p0 = f32[] parameter(0)
    }

    uncalled {
      p0 = f32[] parameter(0)
      ROOT call.h = f32[] call(p0), to_apply=h
    }

    ENTRY main {
      Arg_0.1 = f32[] parameter(0)
      call.f.2 = f32[] call(Arg_0.1), to_apply=f
      call.g.0 = f32[] call(call.f.2), to_apply=g
      ROOT call.g.1 = f32[] call(call.g.0), to_apply=g
    })";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnUnverifiedModule(hlo));
  EXPECT_EQ(module->computation_count(), 5);
  HloComputation* main = module->GetComputationWithName("main");
  HloComputation* f = module->GetComputationWithName("f");
  HloComputation* g = module->GetComputationWithName("g");
  HloComputation* h = module->GetComputationWithName("h");
  HloComputation* uncalled = module->GetComputationWithName("uncalled");
  EXPECT_THAT(main->callee_computations(),
              ElementsAre(std::make_pair(f, 1), std::make_pair(g, 2)));
  EXPECT_THAT(f->callee_computations(), ElementsAre());
  EXPECT_THAT(g->callee_computations(), ElementsAre(std::make_pair(f, 2)));
  EXPECT_THAT(f->caller_computations(),
              ElementsAre(std::make_pair(g, 2), std::make_pair(main, 1)));
  EXPECT_THAT(g->caller_computations(), ElementsAre(std::make_pair(main, 2)));

  HloInstruction* call_f_0 = g->GetInstructionWithName("call.f.0");
  HloInstruction* call_f_1 = g->GetInstructionWithName("call.f.1");
  HloInstruction* call_f_2 = main->GetInstructionWithName("call.f.2");
  HloInstruction* call_g_0 = main->GetInstructionWithName("call.g.0");
  HloInstruction* call_g_1 = main->GetInstructionWithName("call.g.1");
  HloInstruction* call_h = uncalled->GetInstructionWithName("call.h");

  EXPECT_THAT(f->caller_instructions(),
              ElementsAre(call_f_0, call_f_1, call_f_2));
  EXPECT_THAT(g->caller_instructions(), ElementsAre(call_g_0, call_g_1));
  EXPECT_THAT(h->caller_instructions(), ElementsAre(call_h));
  EXPECT_THAT(uncalled->caller_instructions(), IsEmpty());
}

TEST(HloModuleTest, MultipleCallsFromOneInstruction) {
  const char* hlo = R"(
    f {
      tparam = f32[4] parameter(0)
      ROOT tuple = (f32[4]) tuple(tparam)
    }

    g {
      fparam = f32[4] parameter(0)
      ROOT tuple = (f32[4]) tuple(fparam)
    }

    ENTRY main {
      p0 = f32[4] parameter(0)
      b0 = s32[] parameter(1)
      ROOT conditional = (f32[4]) conditional(b0, p0, p0, p0),
        branch_computations={f, f, g}
    })";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnUnverifiedModule(hlo));
  EXPECT_EQ(module->computation_count(), 3);
  HloComputation* main = module->GetComputationWithName("main");
  HloComputation* f = module->GetComputationWithName("f");
  HloComputation* g = module->GetComputationWithName("g");

  HloInstruction* conditional = main->GetInstructionWithName("conditional");

  EXPECT_THAT(f->caller_instructions(), ElementsAre(conditional));
  EXPECT_THAT(g->caller_instructions(), ElementsAre(conditional));
}

TEST(HloModuleTest, TestUniqueIdIs64Bits) {
  const char* hlo = R"(
    f {
      ROOT tparam = f32[4] parameter(0)
    }

    g {
      ROOT fparam = f32[4] parameter(0)
    }

    ENTRY main {
      p0 = f32[4] parameter(0)
      b0 = f32[4] parameter(1)
      call.f.0 = f32[4] call(p0), to_apply=f
      call.g.0 = f32[4] call(b0), to_apply=g
      ROOT sum = f32[4] add(call.f.0, call.g.0)
    })";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnUnverifiedModule(hlo));
  HloComputation* f = module->GetComputationWithName("f");
  HloInstruction* tparam = f->GetInstructionWithName("tparam");
  HloComputation* g = module->GetComputationWithName("g");
  HloInstruction* fparam = g->GetInstructionWithName("fparam");

  // Upper 32 bits should make them different
  EXPECT_NE(tparam->unique_id(), fparam->unique_id());
  // Lower 32 bits should be preserved and therefore the same
  EXPECT_EQ(tparam->unique_id() & 0xFFFFFFFF, fparam->unique_id() & 0xFFFFFFFF);
  TF_EXPECT_OK(module->CheckUniqueNamesAndIdsForComputationsAndInstructions());
}

TEST(HloModuleTest, TestRemapInstructionIdsResolvesOperands) {
  HloModuleProto hlo_module_proto;
  ASSERT_TRUE(tsl::protobuf::TextFormat::ParseFromString(R"(
  name: "hlo_module_proto"
  entry_computation_id: 1
computations {
  name: "basic_computation"
  id: 2
  root_id: 1
  instructions {
    name: "parameter.0"
    opcode: "parameter"
    id: 1
  }
  instructions {
    name: "parameter.1"
    opcode: "parameter"
    id: 2
  }
  instructions {
    name: "add.0"
    opcode: "add"
    id: 3
    operand_ids: 1
    operand_ids: 2
  }
  instructions {
    name: "add.1"
    opcode: "add"
    id: 4
    operand_ids: 1
    operand_ids: 3
  }
  instructions {
    name: "add.2"
    opcode: "add"
    id: 5
    operand_ids: 2
    operand_ids: 3
  }
}

computations {
  name: "entry_computation"
  id: 1
  root_id: 12884901895
  instructions {
    name: "Arg_0.1"
    opcode: "parameter"
    id: 12884901889
  }
  instructions {
    name: "slice.2"
    opcode: "slice"
    id: 12884901890
    operand_ids: 1
  }
  instructions {
    name: "squeeze.2"
    opcode: "reshape"
    id: 12884901891
    operand_ids: 2
  }
  instructions {
    name: "add.39"
    opcode: "broadcast"
    id: 12884901892
    operand_ids: 3
  }
  instructions {
    name: "iota_2x32_shape.1"
    opcode: "iota"
    id: 12884901893
  }
  instructions {
    name: "slice.3"
    opcode: "slice"
    id: 12884901894
    operand_ids: 1
  }
  instructions {
    name: "squeeze.3"
    opcode: "reshape"
    id: 7
    operand_ids: 6
  }
}

)",
                                                         &hlo_module_proto));

  TF_ASSERT_OK_AND_ASSIGN(HloModuleProto remapped_hlo_module_proto,
                          HloModule::RemapInstructionIds(hlo_module_proto));

  HloInstructionProto squeeze_3_instr =
      remapped_hlo_module_proto.computations(1).instructions(6);

  // Instruction squeeze.3's operand is slice.3, which should be remapped to
  // id 5.
  EXPECT_THAT(
      remapped_hlo_module_proto.computations(1).instructions(6).operand_ids(),
      ElementsAre(5));
  // squeeze.3 is the root because its local id matches the local part of the
  // root id specified in the proto.
  EXPECT_THAT(remapped_hlo_module_proto.computations(1).instructions(6).id(),
              Eq(remapped_hlo_module_proto.computations(1).root_id()));
}

TEST(HloModuleTest, LoadAndFixNonConsecutiveInstructionIds) {
  xla::HloModuleProto hlo_module_proto;
  ASSERT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
      R"pb(
        name: "some_module"
        entry_computation_name: "entry_computation"
        computations {
          name: "comp2"
          instructions {
            name: "arg0.comp2"
            opcode: "parameter"
            shape {
              element_type: S32
              layout { tail_padding_alignment_in_elements: 1 }
            }
            id: 21474836499
          }
          instructions {
            name: "arg1.comp2"
            opcode: "parameter"
            shape {
              element_type: S32
              layout { tail_padding_alignment_in_elements: 1 }
            }
            parameter_number: 1
            id: 21474836480
          }
          instructions {
            name: "add.comp2"
            opcode: "tuple"
            shape {
              element_type: TUPLE
              tuple_shapes {
                element_type: S32
                layout { tail_padding_alignment_in_elements: 1 }
              }
            }
            id: 21474836488
            operand_ids: 0
            operand_ids: 19
          }
          instructions {
            name: "XLA_Retvals.comp2"
            opcode: "tuple"
            shape {
              element_type: TUPLE
              tuple_shapes {
                element_type: S32
                layout { tail_padding_alignment_in_elements: 1 }
              }
            }
            id: 21474836487
            operand_ids: 0
          }
          id: 21
          root_id: 21474836487
        }
        computations {
          name: "entry_computation"
          instructions {
            name: "arg0.1"
            opcode: "parameter"
            shape {
              element_type: S32
              layout { tail_padding_alignment_in_elements: 1 }
            }
            id: 4294967297
          }
          instructions {
            name: "arg1.1"
            opcode: "parameter"
            shape {
              element_type: S32
              layout { tail_padding_alignment_in_elements: 1 }
            }
            parameter_number: 1
            id: 4294967298
          }
          instructions {
            name: "XLA_Retvals.1"
            opcode: "tuple"
            shape {
              element_type: TUPLE
              tuple_shapes {
                element_type: S32
                layout { tail_padding_alignment_in_elements: 1 }
              }
            }
            id: 4294967303
            operand_ids: 1
          }
          id: 1
          root_id: 4294967303
        }
        host_program_shape {
          parameters {
            element_type: S32
            layout { tail_padding_alignment_in_elements: 1 }
          }
          parameters {
            element_type: S32
            layout { tail_padding_alignment_in_elements: 1 }
          }
          result {
            element_type: TUPLE
            tuple_shapes {
              element_type: S32
              layout { tail_padding_alignment_in_elements: 1 }
            }
          }
          parameter_names: "arg0"
          parameter_names: "arg1"
        }
        id: 1
        entry_computation_id: 1
        schedule {
          sequences {
            key: 1
            value {
              instruction_ids: 4294967297
              instruction_ids: 4294967298
              instruction_ids: 4294967303
            }
          }
          sequences {
            key: 21
            value {
              instruction_ids: 21474836499
              instruction_ids: 21474836480
              instruction_ids: 21474836488
              instruction_ids: 21474836487
            }
          }
        }
      )pb",
      &hlo_module_proto));

  TF_ASSERT_OK_AND_ASSIGN(HloModuleConfig config,
                          xla::HloModule::CreateModuleConfigFromProto(
                              hlo_module_proto, GetDebugOptionsFromFlags()));
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      xla::HloModule::CreateFromProto(hlo_module_proto, config,
                                      /* prohibit_empty_literal= */ true,
                                      /* comp_envs= */ nullptr,
                                      /* preserve_instruction_ids= */ false));

  EXPECT_EQ(module->computation_count(), 2);
  HloComputation* entry_computation = module->entry_computation();
  HloComputation* computation_2 = module->GetComputationWithName("comp2");
  ASSERT_NE(computation_2, nullptr);
  EXPECT_EQ(entry_computation->instruction_count(), 3);

  EXPECT_EQ(computation_2->instruction_count(), 4);
  // Check that ids are consecutive
  EXPECT_THAT(entry_computation->instructions(),
              ElementsAre(Property(&xla::HloInstruction::local_id, 0),
                          Property(&xla::HloInstruction::local_id, 1),
                          Property(&xla::HloInstruction::local_id, 2)));
  // Check correct operand translation for entry computation
  EXPECT_EQ(entry_computation->parameter_instruction(0)->name(), "arg0.1");
  EXPECT_EQ(entry_computation->parameter_instruction(0)->local_id(), 0);
  EXPECT_THAT(entry_computation->root_instruction()->operands(),
              ElementsAre(entry_computation->parameter_instruction(0)));
  // Check correct operand translation for computation 2
  EXPECT_THAT(computation_2->parameter_instructions(),
              ElementsAre(Property(&xla::HloInstruction::local_id, 0),
                          Property(&xla::HloInstruction::local_id, 1)));
  EXPECT_THAT(computation_2->parameter_instructions(),
              ElementsAre(Property(&xla::HloInstruction::name, "arg0.comp2"),
                          Property(&xla::HloInstruction::name, "arg1.comp2")));
  // Retvals has operand with local id 0, which in the proto was arg1.comp2
  EXPECT_THAT(computation_2->root_instruction()->operands(),
              ElementsAre(computation_2->parameter_instruction(1)));
  // Check operands for add.comp2
  EXPECT_THAT(computation_2->GetInstructionWithName("add.comp2")->operands(),
              ElementsAre(computation_2->parameter_instruction(1),
                          computation_2->parameter_instruction(0)));
  // Check Hlo Schedule
  EXPECT_THAT(
      module->schedule().GetOrCreateSequence(entry_computation).instructions(),
      ElementsAre(Property(&xla::HloInstruction::local_id, 0),
                  Property(&xla::HloInstruction::local_id, 1),
                  Property(&xla::HloInstruction::local_id, 2)));
  EXPECT_THAT(
      module->schedule().GetOrCreateSequence(computation_2).instructions(),
      ElementsAre(Property(&xla::HloInstruction::local_id, 0),
                  Property(&xla::HloInstruction::local_id, 1),
                  Property(&xla::HloInstruction::local_id, 2),
                  Property(&xla::HloInstruction::local_id, 3)));
}

TEST(HloModuleTest, TestHloModuleToFromProtoInvarianceInComputation) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnUnverifiedModule(R"(
  HloModule test_module, is_scheduled=true, entry_computation_layout={(f32[]{:T(256)}, f32[100]{0:T(256)}, f32[100]{0:T(256)})->f32[100]{0:T(256)}}

  %fused_computation (param_0.1: f32[100], param_1.3: f32[100], param_2.1: f32[]) -> f32[100] {
    %param_2.1 = f32[]{:T(256)S(6)} parameter(2)
    %broadcast.1 = f32[100]{0:T(256)} broadcast(%param_2.1), dimensions={}
    %param_0.1 = f32[100]{0:T(256)} parameter(0)
    %param_1.3 = f32[100]{0:T(256)} parameter(1)
    %multiply.1 = f32[100]{0:T(256)} multiply(%broadcast.1, %param_1.3)
    %add.1 = f32[100]{0:T(256)} add(%multiply.1, %param_0.1)
    ROOT %subtract.1 = f32[100]{0:T(256)} subtract(%add.1, %param_0.1)
  }

  ENTRY %EntryComputation (p: f32[], p1: f32[100], p2: f32[100]) -> f32[100] {
    %p = f32[]{:T(256)} parameter(0)
    %copy = f32[]{:T(256)S(6)} copy(%p)
    %p2 = f32[100]{0:T(256)} parameter(2)
    %p1 = f32[100]{0:T(256)} parameter(1)
    ROOT %add_subtract_fusion = f32[100]{0:T(256)} fusion(%p2, %p1, %copy), kind=kLoop, calls=%fused_computation
                            })"));
  HloModuleProto module_proto = module->ToProto();
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module_from_proto,
      HloModule::CreateFromProto(module_proto, module->config(),
                                 /*buffer_assignment_proto=*/nullptr,
                                 /*preserve_instruction_ids=*/true));

  EXPECT_THAT(
      module_proto.computations(),
      Pointwise(EqualsProto(), module_from_proto->ToProto().computations()));
}

TEST(HloModuleTest, ReorderComputationsToPostOrderPreservesSemantics) {
  // Test graph structure:
  //
  //     comp0
  //    /     \
  //  comp1   comp2
  //    \     /
  //     entry

  auto module = std::make_unique<HloModule>("test_module", HloModuleConfig());

  Shape shape = ShapeUtil::MakeShape(F32, {});

  auto make_comp = [&](absl::string_view name,
                       HloComputation* callee = nullptr) {
    HloComputation::Builder builder(name);
    auto p =
        builder.AddInstruction(HloInstruction::CreateParameter(0, shape, "p0"));
    if (callee) {
      builder.AddInstruction(HloInstruction::CreateCall(shape, {p}, callee));
    }
    return builder.Build();
  };

  auto comp0 = make_comp("comp0");
  HloComputation* comp0_ptr = comp0.get();

  auto comp1 = make_comp("comp1", comp0_ptr);
  HloComputation* comp1_ptr = comp1.get();

  auto comp2 = make_comp("comp2", comp0_ptr);
  HloComputation* comp2_ptr = comp2.get();

  HloComputation::Builder entry_builder("entry");
  auto p_entry = entry_builder.AddInstruction(
      HloInstruction::CreateParameter(0, shape, "p0"));
  auto call1 = entry_builder.AddInstruction(
      HloInstruction::CreateCall(shape, {p_entry}, comp1_ptr));
  auto call2 = entry_builder.AddInstruction(
      HloInstruction::CreateCall(shape, {p_entry}, comp2_ptr));
  entry_builder.AddInstruction(
      HloInstruction::CreateBinary(shape, HloOpcode::kAdd, call1, call2));
  auto entry_comp = entry_builder.Build();
  HloComputation* entry_ptr = entry_comp.get();

  // Add computations in a non-post-order: entry, comp1, comp2, comp0
  module->AddEntryComputation(std::move(entry_comp));
  module->AddEmbeddedComputation(std::move(comp1));
  module->AddEmbeddedComputation(std::move(comp2));
  module->AddEmbeddedComputation(std::move(comp0));

  // Verify initial non-post-order
  EXPECT_THAT(module->computations(),
              ElementsAre(entry_ptr, comp1_ptr, comp2_ptr, comp0_ptr));

  TF_ASSERT_OK(module->ReorderComputationsToPostOrder());

  // Verify post-order. So:
  // comp0 must be before comp1 and comp2.
  // comp1 and comp2 must be before entry.
  // Earliest calling instructions in postorder should appear first.
  int index0 = -1, index1 = -1, index2 = -1, index_entry = -1;
  int i = 0;
  for (HloComputation* comp : module->computations()) {
    if (comp == comp0_ptr) {
      index0 = i;
    } else if (comp == comp1_ptr) {
      index1 = i;
    } else if (comp == comp2_ptr) {
      index2 = i;
    } else if (comp == entry_ptr) {
      index_entry = i;
    }
    i++;
  }

  EXPECT_GE(index0, 0);
  EXPECT_GE(index1, 0);
  EXPECT_GE(index2, 0);
  EXPECT_GE(index_entry, 0);

  EXPECT_LT(index0, index1);
  EXPECT_LT(index0, index2);
  EXPECT_LT(index1, index_entry);
  EXPECT_LT(index2, index_entry);

  EXPECT_EQ(module->entry_computation(), entry_ptr);
  EXPECT_EQ(entry_ptr->root_instruction()->operands()[0]->to_apply(),
            comp1_ptr);
  EXPECT_EQ(entry_ptr->root_instruction()->operands()[1]->to_apply(),
            comp2_ptr);
}

TEST(HloModuleTest, ReorderComputationsToPostOrderEquivalenceCheck) {
  // This test is an equivalence check. It verifies that reordering computations
  // to post-order does not lose or corrupt any computations.
  // We use ToString() with canonicalize_computations(true) to sort computations
  // by name when printing. This ignores the storage order in the module and
  // allows us to verify that the content is identical before and after
  // reordering.
  const std::string text = R"(
HloModule test_module

callee {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

ENTRY entry_comp {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT call = f32[] call(p0, p1), to_apply=callee
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(text));

  HloPrintOptions options;
  options.set_canonicalize_computations(true);
  options.set_canonicalize_instruction_names(true);
  options.set_print_percent(false);

  std::string string_before = module->ToString(options);

  TF_ASSERT_OK(module->ReorderComputationsToPostOrder());

  std::string string_after = module->ToString(options);

  EXPECT_THAT(string_before, StrEq(string_after));
}

TEST(HloModuleTest, OriginalValueRecoveryTableProtoRoundTrip) {
  const char* const hlo_string =
      R"(HloModule module, entry_computation_layout={()->s32[1,3]{1,0}}, num_partitions=2, origin_recovery_table={
  {"constant"} : {"constant__ovp0"},
  "
    HloModule recovery_module, entry_computation_layout={(s32[2,3]{1,0})->s32[2,3]{1,0}}

    %add (x: s32[], y: s32[]) -> s32[] {
      %x = s32[] parameter(0)
      %y = s32[] parameter(1)
      ROOT %add = s32[] add(%x, %y)
    }

    %add.clone (x.1: s32[], y.1: s32[]) -> s32[] {
      %x.1 = s32[] parameter(0)
      %y.1 = s32[] parameter(1)
      ROOT %add.1 = s32[] add(%x.1, %y.1)
    }

    ENTRY %recovery_computation (param: s32[2,3]) -> s32[2,3] {
      %partition-id = u32[] partition-id()
      %constant = u32[] constant(0)
      %compare = pred[] compare(%partition-id, %constant), direction=EQ
      %broadcast = pred[2,3]{1,0} broadcast(%compare), dimensions={}
      %param = s32[2,3]{1,0} parameter(0), sharding={maximal device=0}
      %constant.1 = s32[] constant(0)
      %broadcast.1 = s32[2,3]{1,0} broadcast(%constant.1), dimensions={}
      %select = s32[2,3]{1,0} select(%broadcast, %param, %broadcast.1)
      ROOT %all-reduce = s32[2,3]{1,0} all-reduce(%select), channel_id=1, replica_groups={{0,1}}, use_global_device_ids=true, to_apply=%add.clone, sharding={replicated}
    }
  "
}

%add.clone (x.1: s32[], y.1: s32[]) -> s32[] {
  %x.1 = s32[] parameter(0)
  %y.1 = s32[] parameter(1)
  ROOT %add.1 = s32[] add(s32[] %x.1, s32[] %y.1)
}

ENTRY %entry_spmd () -> s32[1,3] {
  %partition-id = u32[] partition-id()
  %constant.2 = u32[] constant(0)
  %compare = pred[] compare(u32[] %partition-id, u32[] %constant.2), direction=EQ
  %broadcast = pred[2,3]{1,0} broadcast(pred[] %compare), dimensions={}
  %constant.1 = s32[2,3]{1,0} constant({ { 1, 1, 1 }, { 1, 1, 1 } }), origin={{"constant__ovp0"}}
  %constant.3 = s32[] constant(0)
  %broadcast.1 = s32[2,3]{1,0} broadcast(s32[] %constant.3), dimensions={}
  %select = s32[2,3]{1,0} select(pred[2,3]{1,0} %broadcast, s32[2,3]{1,0} %constant.1, s32[2,3]{1,0} %broadcast.1)
  %all-reduce = s32[2,3]{1,0} all-reduce(s32[2,3]{1,0} %select), channel_id=1, replica_groups={{0,1}}, use_global_device_ids=true, to_apply=%add.clone
  %constant.4 = s32[2]{0} constant({1, 0})
  %dynamic-slice = s32[1]{0} dynamic-slice(s32[2]{0} %constant.4, u32[] %partition-id), dynamic_slice_sizes={1}
  %reshape = s32[] reshape(s32[1]{0} %dynamic-slice)
  %dynamic-slice.1 = s32[1,3]{1,0} dynamic-slice(s32[2,3]{1,0} %all-reduce, s32[] %reshape, s32[] %constant.3), dynamic_slice_sizes={1,3}
  ROOT %copy.1 = s32[1,3]{1,0} copy(s32[1,3]{1,0} %dynamic-slice.1)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloModuleProto module_proto = module->ToProto();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module_from_proto,
      HloModule::CreateFromProto(module_proto, module->config()));
  EXPECT_THAT(ClearRecoveryModuleIds(
                  module_from_proto->original_value_recovery_table().ToProto()),
              EqualsProto(ClearRecoveryModuleIds(
                  module->original_value_recovery_table().ToProto())));
}

TEST(HloModuleTest, DebugAttributesProtoRoundTrip) {
  const char* const hlo_string =
      R"(HloModule module, entry_computation_layout={()->s32[2,3]{1,0}},
debug_attributes={
  {"constant"}:({log_mode=default,callback_id=123,partitioned=true}),
  {"constant.1"}:({log_mode=fusion_debugger,callback_id=456,partitioned=false})
}


ENTRY %entry_comp () -> s32[2,3] {
  %c = s32[2,3]{1,0} constant({ { 1, 1, 1 }, { 1, 1, 1 } }), origin={{"constant"}}
  ROOT %c1 = s32[2,3]{1,0} copy(%c), origin={{"constant.1"}}
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloModuleProto module_proto = module->ToProto();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module_from_proto,
      HloModule::CreateFromProto(module_proto, module->config()));
  EXPECT_THAT(module_from_proto->ToProto().debug_attributes(),
              Pointwise(EqualsProto(), module->ToProto().debug_attributes()));
}

TEST(HloModuleTest,
     OriginalValueRecoveryTableAndDebugAttributesProtoRoundTrip) {
  const char* const hlo_string =
      R"(HloModule module, entry_computation_layout={()->s32[1,3]{1,0}}, num_partitions=2,
origin_recovery_table={
  {"constant"} : {"constant__ovp0"},
  "
    HloModule recovery_module, entry_computation_layout={(s32[2,3]{1,0})->s32[2,3]{1,0}}

    %add (x: s32[], y: s32[]) -> s32[] {
      %x = s32[] parameter(0)
      %y = s32[] parameter(1)
      ROOT %add = s32[] add(%x, %y)
    }

    %add.clone (x.1: s32[], y.1: s32[]) -> s32[] {
      %x.1 = s32[] parameter(0)
      %y.1 = s32[] parameter(1)
      ROOT %add.1 = s32[] add(%x.1, %y.1)
    }

    ENTRY %recovery_computation (param: s32[2,3]) -> s32[2,3] {
      %partition-id = u32[] partition-id()
      %constant = u32[] constant(0)
      %compare = pred[] compare(%partition-id, %constant), direction=EQ
      %broadcast = pred[2,3]{1,0} broadcast(%compare), dimensions={}
      %param = s32[2,3]{1,0} parameter(0), sharding={maximal device=0}
      %constant.1 = s32[] constant(0)
      %broadcast.1 = s32[2,3]{1,0} broadcast(%constant.1), dimensions={}
      %select = s32[2,3]{1,0} select(%broadcast, %param, %broadcast.1)
      ROOT %all-reduce = s32[2,3]{1,0} all-reduce(%select), channel_id=1, replica_groups={{0,1}}, use_global_device_ids=true, to_apply=%add.clone, sharding={replicated}
    }
  "
},
debug_attributes={
  {"constant"}:({log_mode=default,callback_id=123,partitioned=true}),
  {"constant.1"}:({log_mode=fusion_debugger,callback_id=456,partitioned=false})
}

%add.clone (x.1: s32[], y.1: s32[]) -> s32[] {
  %x.1 = s32[] parameter(0)
  %y.1 = s32[] parameter(1)
  ROOT %add.1 = s32[] add(s32[] %x.1, s32[] %y.1)
}

ENTRY %entry_spmd () -> s32[1,3] {
  %partition-id = u32[] partition-id()
  %constant.2 = u32[] constant(0)
  %compare = pred[] compare(u32[] %partition-id, u32[] %constant.2), direction=EQ
  %broadcast = pred[2,3]{1,0} broadcast(pred[] %compare), dimensions={}
  %constant.1 = s32[2,3]{1,0} constant({ { 1, 1, 1 }, { 1, 1, 1 } }), origin={{"constant__ovp0"}}
  %constant.3 = s32[] constant(0)
  %broadcast.1 = s32[2,3]{1,0} broadcast(s32[] %constant.3), dimensions={}
  %select = s32[2,3]{1,0} select(pred[2,3]{1,0} %broadcast, s32[2,3]{1,0} %constant.1, s32[2,3]{1,0} %broadcast.1)
  %all-reduce = s32[2,3]{1,0} all-reduce(s32[2,3]{1,0} %select), channel_id=1, replica_groups={{0,1}}, use_global_device_ids=true, to_apply=%add.clone
  %constant.4 = s32[2]{0} constant({1, 0})
  %dynamic-slice = s32[1]{0} dynamic-slice(s32[2]{0} %constant.4, u32[] %partition-id), dynamic_slice_sizes={1}
  %reshape = s32[] reshape(s32[1]{0} %dynamic-slice)
  %dynamic-slice.1 = s32[1,3]{1,0} dynamic-slice(s32[2,3]{1,0} %all-reduce, s32[] %reshape, s32[] %constant.3), dynamic_slice_sizes={1,3}
  ROOT %copy.1 = s32[1,3]{1,0} copy(s32[1,3]{1,0} %dynamic-slice.1)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo_string));
  HloModuleProto module_proto = module->ToProto();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module_from_proto,
      HloModule::CreateFromProto(module_proto, module->config()));
  EXPECT_THAT(ClearRecoveryModuleIds(
                  module_from_proto->original_value_recovery_table().ToProto()),
              EqualsProto(ClearRecoveryModuleIds(
                  module->original_value_recovery_table().ToProto())));
  EXPECT_THAT(module_from_proto->ToProto().debug_attributes(),
              Pointwise(EqualsProto(), module->ToProto().debug_attributes()));
}

TEST(HloModuleTest, TestCreateFromProtoUpdatesBufferAssignment) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnUnverifiedModule(R"(
  HloModule test_module, is_scheduled=true, entry_computation_layout={(f32[]{:T(256)}, f32[100]{0:T(256)}, f32[100]{0:T(256)})->f32[100]{0:T(256)}}

  %fused_computation (param_0.1: f32[100], param_1.3: f32[100], param_2.1: f32[]) -> f32[100] {
    %param_2.1 = f32[]{:T(256)S(6)} parameter(2)
    %broadcast.1 = f32[100]{0:T(256)} broadcast(%param_2.1), dimensions={}
    %param_0.1 = f32[100]{0:T(256)} parameter(0)
    %param_1.3 = f32[100]{0:T(256)} parameter(1)
    %multiply.1 = f32[100]{0:T(256)} multiply(%broadcast.1, %param_1.3)
    %add.1 = f32[100]{0:T(256)} add(%multiply.1, %param_0.1)
    ROOT %subtract.1 = f32[100]{0:T(256)} subtract(%add.1, %param_0.1)
  }

  ENTRY %EntryComputation (p: f32[], p1: f32[100], p2: f32[100]) -> f32[100] {
    %p = f32[]{:T(256)} parameter(0)
    %copy = f32[]{:T(256)S(6)} copy(%p)
    %p2 = f32[100]{0:T(256)} parameter(2)
    %p1 = f32[100]{0:T(256)} parameter(1)
    ROOT %add_subtract_fusion = f32[100]{0:T(256)} fusion(%p2, %p1, %copy), kind=kLoop, calls=%fused_computation
                            })"));

  TF_ASSERT_OK_AND_ASSIGN(
      HloModuleConfig config,
      HloModule::CreateModuleConfigFromShape(
          module->entry_computation()->ComputeProgramShape(),
          GetDebugOptionsFromFlags()));

  module->set_config(std::move(config));

  // Create and save the HLO proto and the buffer assignment proto for the HLO
  // module.
  HloProto opt_hlo_module_proto = MakeHloProto(*module);

  AliasInfo alias_info;
  BufferValue::SizeFunction buffer_size_func =
      [](const BufferValue& buffer) -> int64_t {
    return ShapeUtil::ByteSizeOf(buffer.shape(), sizeof(void*));
  };

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer_assignment,
      BufferAssigner::Run(
          /*module=*/module.get(),
          /*hlo_ordering=*/
          std::make_unique<DependencyHloOrdering>(module.get()),
          /*buffer_size=*/std::move(buffer_size_func),
          /*alias_info=*/&alias_info,
          /*color_alignment=*/[](LogicalBuffer::Color) -> int64_t { return 1; },
          /*opts=*/std::move(opts)));

  BufferAssignmentProto buffer_assignment_proto = buffer_assignment->ToProto();
  *opt_hlo_module_proto.mutable_buffer_assignment() = buffer_assignment_proto;

  // Replace instruction ids with non-consecutive ones
  absl::flat_hash_map<std::string, std::string> instruction_id_remap_map = {
      {"4294967298", "4294967323"},
      {"4294967299", "4294967324"},
      {"4294967296", "4294967363"},
      {"4294967297", "4294967423"},
      {"4294967300", "4294967523"}};

  std::string opt_hlo_module_proto_str;
  ASSERT_TRUE(tsl::protobuf::TextFormat::PrintToString(
      opt_hlo_module_proto, &opt_hlo_module_proto_str));

  ASSERT_GT(
      absl::StrReplaceAll(instruction_id_remap_map, &opt_hlo_module_proto_str),
      5);

  // Load modified HloProto from string and reassign ids instead of preserving
  // them.
  HloProto opt_hlo_module_proto_modified;
  ASSERT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
      opt_hlo_module_proto_str, &opt_hlo_module_proto_modified));

  // Recreate the hlo module from the altered protos.
  TF_ASSERT_OK_AND_ASSIGN(HloModuleConfig module_config_recreated,
                          HloModule::CreateModuleConfigFromProto(
                              opt_hlo_module_proto_modified.hlo_module(),
                              GetDebugOptionsFromFlags()));

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> hlo_module_recreated,
      HloModule::CreateFromProto(
          opt_hlo_module_proto_modified.hlo_module(), module_config_recreated,
          opt_hlo_module_proto_modified.mutable_buffer_assignment(),
          /*preserve_instruction_ids=*/false));

  buffer_size_func = [](const BufferValue& buffer) -> int64_t {
    return ShapeUtil::ByteSizeOf(buffer.shape(), sizeof(void*));
  };
  // Will fail if buffer assignment is not updated in the HLO proto.
  TF_EXPECT_OK(BufferAssignment::FromProto(
      opt_hlo_module_proto_modified.buffer_assignment(),
      hlo_module_recreated.get(), std::move(buffer_size_func), &alias_info));
}

TEST(HloModuleTest, OnTheFlyCanonicalizeStackFrameId) {
  HloModuleProto proto;
  proto.set_name("test_module");
  proto.set_entry_computation_id(1);

  auto* entry = proto.add_computations();
  entry->set_name("main");
  entry->set_id(1);

  auto* inst1 = entry->add_instructions();
  inst1->set_name("inst1");
  inst1->set_opcode("parameter");
  inst1->set_id(2);
  *inst1->mutable_shape() = ShapeUtil::MakeShape(F32, {}).ToProto();
  inst1->set_parameter_number(0);
  inst1->mutable_metadata()->set_stack_frame_id(1);

  auto* inst2 = entry->add_instructions();
  inst2->set_name("inst2");
  inst2->set_opcode("parameter");
  inst2->set_id(3);
  *inst2->mutable_shape() = ShapeUtil::MakeShape(F32, {}).ToProto();
  inst2->set_parameter_number(1);
  inst2->mutable_metadata()->set_stack_frame_id(3);

  auto* root = entry->add_instructions();
  root->set_name("root");
  root->set_opcode("add");
  root->set_id(4);
  *root->mutable_shape() = ShapeUtil::MakeShape(F32, {}).ToProto();
  root->add_operand_ids(2);
  root->add_operand_ids(3);
  entry->set_root_id(4);

  // Set host_program_shape
  auto* shape_proto = proto.mutable_host_program_shape();
  *shape_proto->add_parameters() = ShapeUtil::MakeShape(F32, {}).ToProto();
  *shape_proto->add_parameters() = ShapeUtil::MakeShape(F32, {}).ToProto();
  shape_proto->add_parameter_names("p0");
  shape_proto->add_parameter_names("p1");
  *shape_proto->mutable_result() = ShapeUtil::MakeShape(F32, {}).ToProto();

  auto* index = proto.mutable_stack_frame_index();
  index->add_file_names("file.py");
  index->add_function_names("func");

  auto* loc = index->add_file_locations();
  loc->set_file_name_id(1);
  loc->set_function_name_id(1);
  loc->set_line(10);

  // Frame 1: referenced by inst1
  auto* frame1 = index->add_stack_frames();
  frame1->set_file_location_id(1);
  frame1->set_parent_frame_id(0);

  // Frame 2: UNREFERENCED
  auto* frame2 = index->add_stack_frames();
  frame2->set_file_location_id(1);
  frame2->set_parent_frame_id(0);

  // Frame 3: referenced by inst2, structurally identical to Frame 1
  auto* frame3 = index->add_stack_frames();
  frame3->set_file_location_id(1);
  frame3->set_parent_frame_id(0);

  TF_ASSERT_OK_AND_ASSIGN(HloModuleConfig config,
                          HloModule::CreateModuleConfigFromProto(
                              proto, GetDebugOptionsFromFlags()));

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          HloModule::CreateFromProto(proto, config));

  // Only referenced and deduplicated frames should be present.
  // Frame 1 and 3 are identical, Frame 2 is unreferenced.
  // So we expect exactly 1 frame in the final DAG.
  EXPECT_EQ(module->stack_frames().proto().stack_frames_size(), 1);

  // Both instructions should now point to the same canonical frame ID.
  HloInstruction* i1 =
      module->entry_computation()->GetInstructionWithName("inst1");
  HloInstruction* i2 =
      module->entry_computation()->GetInstructionWithName("inst2");
  EXPECT_EQ(i1->metadata().stack_frame_id(), 1);
  EXPECT_EQ(i2->metadata().stack_frame_id(), 1);

  // Make sure we didn't accidentally populate an instruction with no
  // metadata with empty metadata instead.
  HloInstruction* r =
      module->entry_computation()->GetInstructionWithName("root");
  ASSERT_FALSE(r->has_metadata());
}

TEST(HloModuleTest, DeviceTypeSerialization) {
  const char* hlo = R"(
    HloModule test_module
    ENTRY main {
      ROOT p0 = f32[128] parameter(0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnUnverifiedModule(hlo));
  module->mutable_config().set_device_type("GPU");

  // Test ToProto
  HloModuleProto proto = module->ToProto();
  EXPECT_EQ(proto.device_type(), "GPU");

  // Verify CreateFromProto picks it up

  // Case 1: Config matches but has different device type (should be
  // overwritten).
  HloModuleConfig config_tpu = module->config();
  config_tpu.set_device_type("TPU");

  auto status_or_module_from_proto =
      HloModule::CreateFromProto(proto, config_tpu);
  ASSERT_TRUE(status_or_module_from_proto.ok());
  std::unique_ptr<HloModule> module_from_proto =
      std::move(status_or_module_from_proto).value();

  EXPECT_EQ(module_from_proto->config().device_type(), "GPU");

  // Case 2: Config is default (should be set)
  // Create config from proto (which we verified sets device type)
  // But let's unset it to be sure CreateFromProto does the work.
  auto status_or_config_default =
      HloModule::CreateModuleConfigFromProto(proto, GetDebugOptionsFromFlags());
  ASSERT_TRUE(status_or_config_default.ok());
  HloModuleConfig config_default = std::move(status_or_config_default).value();
  config_default.set_device_type("");

  auto status_or_module_from_proto_2 =
      HloModule::CreateFromProto(proto, config_default);
  ASSERT_TRUE(status_or_module_from_proto_2.ok());
  std::unique_ptr<HloModule> module_from_proto_2 =
      std::move(status_or_module_from_proto_2).value();
  EXPECT_EQ(module_from_proto_2->config().device_type(), "GPU");
}

TEST(HloModuleTest, CreateFromProto_DecodesBackendConfigPayload) {
  HloModuleProto proto;
  ASSERT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
      R"pb(
        name: "test_module"
        entry_computation_id: 1
        payloads: "inlined_large_payload_string"
        computations {
          name: "main"
          id: 1
          instructions {
            name: "inst1"
            opcode: "parameter"
            shape { element_type: F32 }
            id: 2
            backend_config_payload { id: 0 }
          }
          instructions {
            name: "inst2"
            opcode: "parameter"
            shape { element_type: F32 }
            parameter_number: 1
            id: 3
            backend_config_payload { value: "small_inline_payload" }
          }
          instructions {
            name: "root"
            opcode: "add"
            shape { element_type: F32 }
            id: 4
            operand_ids: 2
            operand_ids: 3
          }
          root_id: 4
        }
        host_program_shape {
          parameters { element_type: F32 }
          parameters { element_type: F32 }
          result { element_type: F32 }
          parameter_names: "p0"
          parameter_names: "p1"
        }
      )pb",
      &proto));

  TF_ASSERT_OK_AND_ASSIGN(HloModuleConfig config,
                          HloModule::CreateModuleConfigFromProto(
                              proto, GetDebugOptionsFromFlags()));

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          HloModule::CreateFromProto(proto, config));

  HloInstruction* i1 =
      module->entry_computation()->GetInstructionWithName("inst1");
  HloInstruction* i2 =
      module->entry_computation()->GetInstructionWithName("inst2");

  EXPECT_EQ(i1->raw_backend_config_string(), "inlined_large_payload_string");
  EXPECT_EQ(i2->raw_backend_config_string(), "small_inline_payload");
}

TEST(HloModuleTest, CreateFromProto_DeduplicatedBackendConfig) {
  HloModuleProto proto;
  ASSERT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
      R"pb(
        name: "test_module"
        entry_computation_id: 1
        payloads: "inlined_large_payload_string"
        computations {
          name: "main"
          id: 1
          instructions {
            name: "inst1"
            opcode: "parameter"
            shape { element_type: F32 }
            id: 2
            backend_config_payload { id: 0 }
          }
          instructions {
            name: "inst2"
            opcode: "parameter"
            shape { element_type: F32 }
            parameter_number: 1
            id: 3
            backend_config_payload { id: 0 }
          }
          instructions {
            name: "root"
            opcode: "add"
            shape { element_type: F32 }
            id: 4
            operand_ids: 2
            operand_ids: 3
          }
          root_id: 4
        }
        host_program_shape {
          parameters { element_type: F32 }
          parameters { element_type: F32 }
          result { element_type: F32 }
          parameter_names: "p0"
          parameter_names: "p1"
        }
      )pb",
      &proto));

  TF_ASSERT_OK_AND_ASSIGN(HloModuleConfig config,
                          HloModule::CreateModuleConfigFromProto(
                              proto, GetDebugOptionsFromFlags()));

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          HloModule::CreateFromProto(proto, config));

  HloInstruction* i1 =
      module->entry_computation()->GetInstructionWithName("inst1");
  HloInstruction* i2 =
      module->entry_computation()->GetInstructionWithName("inst2");

  EXPECT_EQ(i1->raw_backend_config_string(), "inlined_large_payload_string");
  EXPECT_EQ(i2->raw_backend_config_string(), "inlined_large_payload_string");

  // Verify that the backend config strings are backed by the same object.
  EXPECT_EQ(&i1->raw_backend_config_string(), &i2->raw_backend_config_string());
}

class TestCacheEntry : public HloModule::CacheEntry {
 public:
  explicit TestCacheEntry(tsl::Fprint128 key, int value)
      : key_(key), value_(value) {}
  tsl::Fprint128 GetCacheKey() const override { return key_; }
  int value() const { return value_; }

 private:
  tsl::Fprint128 key_;
  int value_;
};

TEST(HloModuleTest, ModuleLevelCacheAPIs) {
  HloModule module("test_module", HloModuleConfig());
  tsl::Fprint128 key1{1, 2};
  tsl::Fprint128 key2{3, 4};

  auto entry1 = std::make_shared<TestCacheEntry>(key1, 10);
  auto entry2 = std::make_shared<TestCacheEntry>(key2, 20);

  EXPECT_TRUE(module.SetCacheEntry(entry1));
  EXPECT_TRUE(module.SetCacheEntry(entry2));

  auto retrieved1 = module.GetCacheEntry<TestCacheEntry>(key1);
  ASSERT_NE(retrieved1, nullptr);
  EXPECT_EQ(retrieved1->value(), 10);

  auto retrieved2 = module.GetCacheEntry<TestCacheEntry>(key2);
  ASSERT_NE(retrieved2, nullptr);
  EXPECT_EQ(retrieved2->value(), 20);

  // Test non-existent entry
  tsl::Fprint128 key3{5, 6};
  EXPECT_EQ(module.GetCacheEntry<TestCacheEntry>(key3), nullptr);

  // Test overwrite = false (default)
  auto entry1_new = std::make_shared<TestCacheEntry>(key1, 100);
  EXPECT_FALSE(module.SetCacheEntry(entry1_new));
  EXPECT_EQ(module.GetCacheEntry<TestCacheEntry>(key1)->value(), 10);

  // Test overwrite = true
  EXPECT_TRUE(module.SetCacheEntry(entry1_new, /*overwrite=*/true));
  EXPECT_EQ(module.GetCacheEntry<TestCacheEntry>(key1)->value(), 100);
}

TEST(HloModuleTest, BackendConfigDeduplicationAndRoundtrip) {
  const char* hlo_text = R"(
    HloModule test_module
    ENTRY comp {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT add = f32[] add(p0, p1)
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnUnverifiedModule(hlo_text));
  HloInstruction* p0 = m->entry_computation()->GetInstructionWithName("p0");
  HloInstruction* p1 = m->entry_computation()->GetInstructionWithName("p1");

  p0->set_raw_backend_config_string("tokamax:{\"data\": 1}");
  p1->CopyBackendConfigFrom(p0);  // Force in-memory sharing to test fast path.

  // Verify in-memory deduplication is active.
  EXPECT_EQ(&p0->raw_backend_config_string(), &p1->raw_backend_config_string());

  HloModuleProto proto =
      m->ToProto(HloProtoOptions{/*deduplicate_backend_config=*/true});

  // Verify the serialized proto structure partially using proto matchers.
  using ::tsl::proto_testing::Partially;
  EXPECT_THAT(proto, Partially(EqualsProto(R"pb(
                payloads: "tokamax:{\"data\": 1}"
                computations {
                  instructions {
                    name: "p0"
                    backend_config_payload { id: 0 }
                    backend_config: ""
                  }
                  instructions {
                    name: "p1"
                    backend_config_payload { id: 0 }
                    backend_config: ""
                  }
                  instructions { name: "add" }
                }
              )pb")));

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> loaded,
                          HloModule::CreateFromProto(proto, m->config()));
  const HloInstruction* loaded_p0 =
      loaded->entry_computation()->GetInstructionWithName("p0");
  const HloInstruction* loaded_p1 =
      loaded->entry_computation()->GetInstructionWithName("p1");

  // Verify identical string object in memory is shared post-deserialization.
  EXPECT_EQ(loaded_p0->raw_backend_config_string(), "tokamax:{\"data\": 1}");
  EXPECT_EQ(&loaded_p0->raw_backend_config_string(),
            &loaded_p1->raw_backend_config_string());
}

TEST(HloModuleTest, BackendConfigDeduplicationRespectsMinSize) {
  const char* hlo_text = R"(
    HloModule test_module
    ENTRY comp {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT add = f32[] add(p0, p1)
    })";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnUnverifiedModule(hlo_text));
  HloInstruction* p0 = m->entry_computation()->GetInstructionWithName("p0");
  HloInstruction* p1 = m->entry_computation()->GetInstructionWithName("p1");

  std::string small_config = "short";                // 5 bytes
  std::string large_config = std::string(200, 'x');  // 200 bytes

  p0->set_raw_backend_config_string(small_config);
  p1->set_raw_backend_config_string(large_config);

  // Threshold=128: only the large config should be deduplicated.
  HloModuleProto proto = m->ToProto(HloProtoOptions{
      /*deduplicate_backend_config=*/true, /*deduplicate_metadata=*/true,
      /*min_backend_config_size=*/128});

  ASSERT_EQ(proto.payloads_size(), 1);
  EXPECT_EQ(proto.payloads(0), large_config);

  const auto& instructions = proto.computations(0).instructions();
  const auto* small = &instructions[0];
  const auto* large = &instructions[1];
  if (small->name() != "p0") {
    std::swap(small, large);
  }

  // Small config stays inline.
  EXPECT_EQ(small->backend_config(), small_config);
  EXPECT_FALSE(small->has_backend_config_payload());

  // Large config is deduplicated into a payload.
  EXPECT_EQ(large->backend_config(), "");
  EXPECT_TRUE(large->has_backend_config_payload());
  EXPECT_EQ(large->backend_config_payload().id(), 0);
}

TEST(HloModuleTest, BackendConfigDeduplicationViaDebugOptionsFlag) {
  const char* hlo_text = R"(
    HloModule test_module
    ENTRY comp {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT add = f32[] add(p0, p1)
    })";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnUnverifiedModule(hlo_text));
  HloInstruction* p0 = m->entry_computation()->GetInstructionWithName("p0");
  HloInstruction* p1 = m->entry_computation()->GetInstructionWithName("p1");

  std::string small_config = "short";                // 5 bytes
  std::string large_config = std::string(200, 'x');  // 200 bytes

  p0->set_raw_backend_config_string(small_config);
  p1->set_raw_backend_config_string(large_config);

  // By default (min_size == MAX_INT), ToProto() does NOT deduplicate configs.
  HloModuleProto default_proto = m->ToProto();
  EXPECT_EQ(default_proto.payloads_size(), 0);

  // Enable via DebugOptions flag with min size threshold = 128.
  m->mutable_config()
      .mutable_debug_options()
      .set_xla_deduplicate_backend_configs_min_size(128);

  // Default ToProto() should now deduplicate large_config.
  HloModuleProto proto = m->ToProto();

  ASSERT_EQ(proto.payloads_size(), 1);
  EXPECT_EQ(proto.payloads(0), large_config);

  const auto& instructions = proto.computations(0).instructions();
  const auto* small = &instructions[0];
  const auto* large = &instructions[1];
  if (small->name() != "p0") {
    std::swap(small, large);
  }

  // Small config stays inline.
  EXPECT_EQ(small->backend_config(), small_config);
  EXPECT_FALSE(small->has_backend_config_payload());

  // Large config is deduplicated into a payload.
  EXPECT_EQ(large->backend_config(), "");
  EXPECT_TRUE(large->has_backend_config_payload());
  EXPECT_EQ(large->backend_config_payload().id(), 0);

  // Verify that explicit HloProtoOptions overrides are preserved:
  // e.g. caller explicitly sets min_backend_config_size to 256, so large_config
  // (200 bytes) is kept inline.
  HloModuleProto proto_manual = m->ToProto(HloProtoOptions{
      /*deduplicate_backend_config=*/true, /*deduplicate_metadata=*/false,
      /*min_backend_config_size=*/256});
  EXPECT_EQ(proto_manual.payloads_size(), 0);
}

TEST(HloModuleTest, BackendConfigNoInternByDefault) {
  const char* hlo_text = R"(
    HloModule test_module
    ENTRY comp {
      ROOT p0 = f32[] parameter(0)
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnUnverifiedModule(hlo_text));
  HloInstruction* p0 = m->entry_computation()->root_instruction();
  p0->set_raw_backend_config_string("tokamax:{\"data\": 1}");

  HloModuleProto proto = m->ToProto();
  // Config is NOT interned in payloads.
  ASSERT_EQ(proto.payloads_size(), 0);

  using ::tsl::proto_testing::EqualsProto;
  using ::tsl::proto_testing::Partially;
  EXPECT_THAT(
      proto, Partially(EqualsProto(R"pb(
        computations {
          instructions { name: "p0" backend_config: "tokamax:{\"data\": 1}" }
        }
      )pb")));
  EXPECT_FALSE(
      proto.computations(0).instructions(0).has_backend_config_payload());

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> loaded,
                          HloModule::CreateFromProto(proto, m->config()));
  const HloInstruction* loaded_p0 =
      loaded->entry_computation()->root_instruction();
  EXPECT_EQ(loaded_p0->raw_backend_config_string(), "tokamax:{\"data\": 1}");
}

TEST(HloModuleTest, BackendConfigDeduplicationWithBaseOffset) {
  const char* hlo_text = R"(
    HloModule test_module
    ENTRY comp {
      ROOT p0 = f32[] parameter(0)
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnUnverifiedModule(hlo_text));
  HloInstruction* p0 = m->entry_computation()->root_instruction();
  p0->set_raw_backend_config_string("tokamax:{\"data\": 1}");

  // 1. Create a proto and pre-fill its payloads with an existing string!
  HloModuleProto proto;
  proto.add_payloads("pre_existing_metadata");

  // 2. Serialize to this pre-filled proto with interning!
  m->ToProto(&proto, HloProtoOptions{/*deduplicate_backend_config=*/true});

  // Verify shifted ID and combined payloads.
  using ::tsl::proto_testing::EqualsProto;
  using ::tsl::proto_testing::Partially;
  EXPECT_THAT(proto, Partially(EqualsProto(R"pb(
                payloads: "pre_existing_metadata"
                payloads: "tokamax:{\"data\": 1}"
                computations {
                  instructions {
                    name: "p0"
                    backend_config_payload { id: 1 }
                  }
                }
              )pb")));
}

TEST(HloModuleTest, MetadataValueSerializesAsPayloadId) {
  HloModule m("test_module", HloModuleConfig());
  HloComputation::Builder builder("comp");
  Shape shape = ShapeUtil::MakeShape(F32, {});
  HloInstruction* inst =
      builder.AddInstruction(HloInstruction::CreateParameter(0, shape, "inst"));
  OpMetadata metadata;
  metadata.mutable_metadata_payload()->set_value("abc");
  inst->set_metadata(metadata);
  m.AddEntryComputation(builder.Build());

  HloModuleProto proto = m.ToProto(HloProtoOptions());

  // Expect that the serialized payloads contains "abc"
  ASSERT_EQ(proto.payloads_size(), 1);
  EXPECT_EQ(proto.payloads(0), "abc");

  // Expect the instruction to use the ID instead of the value
  const HloInstructionProto& inst_proto = proto.computations(0).instructions(0);
  EXPECT_THAT(inst_proto.metadata(), EqualsProto(R"pb(
                metadata_payload { id: 0 }
              )pb"));
}

TEST(HloModuleTest, RepeatedMetadataPayloadValuesDedupInStorage) {
  HloModule m("test_module", HloModuleConfig());
  HloComputation::Builder builder("comp");
  Shape shape = ShapeUtil::MakeShape(F32, {});
  HloInstruction* p0 =
      builder.AddInstruction(HloInstruction::CreateParameter(0, shape, "p0"));
  HloInstruction* p1 =
      builder.AddInstruction(HloInstruction::CreateParameter(1, shape, "p1"));

  OpMetadata metadata;
  metadata.mutable_metadata_payload()->set_value("abc");
  p0->set_metadata(metadata);
  p1->set_metadata(metadata);

  m.AddEntryComputation(builder.Build());

  HloModuleProto proto = m.ToProto(HloProtoOptions());

  // Only 1 payload entry should exist (deduplicated!)
  ASSERT_EQ(proto.payloads_size(), 1);
  EXPECT_EQ(proto.payloads(0), "abc");

  // Both instructions point to ID 0
  const HloInstructionProto& inst0_proto =
      proto.computations(0).instructions(0);
  const HloInstructionProto& inst1_proto =
      proto.computations(0).instructions(1);
  EXPECT_THAT(inst0_proto.metadata(), EqualsProto(R"pb(
                metadata_payload { id: 0 }
              )pb"));
  EXPECT_THAT(inst1_proto.metadata(), EqualsProto(R"pb(
                metadata_payload { id: 0 }
              )pb"));
}

TEST(HloModuleTest, CreateFromProtoInlinesMetadataPayloadIds) {
  HloModuleProto proto;
  proto.set_name("test_module");
  proto.set_entry_computation_id(1);
  ProgramShapeProto program_shape;
  *program_shape.mutable_result() = ShapeUtil::MakeShape(F32, {}).ToProto();
  *proto.mutable_host_program_shape() = program_shape;
  proto.add_payloads("abc");

  HloComputationProto* comp_proto = proto.add_computations();
  comp_proto->set_id(1);
  comp_proto->set_name("comp");
  comp_proto->set_root_id(0);

  HloInstructionProto* inst_proto = comp_proto->add_instructions();
  inst_proto->set_id(0);
  inst_proto->set_name("inst");
  inst_proto->set_opcode("parameter");
  *inst_proto->mutable_shape() = ShapeUtil::MakeShape(F32, {}).ToProto();
  inst_proto->mutable_metadata()->mutable_metadata_payload()->set_id(0);

  TF_ASSERT_OK_AND_ASSIGN(HloModuleConfig config,
                          HloModule::CreateModuleConfigFromProto(
                              proto, GetDebugOptionsFromFlags()));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> loaded,
                          HloModule::CreateFromProto(proto, config));

  const HloInstruction* loaded_inst =
      loaded->entry_computation()->root_instruction();

  // In-memory instruction must have the value inlined and no ID!
  EXPECT_TRUE(loaded_inst->has_metadata_payload());
  EXPECT_EQ(loaded_inst->metadata_payload_string(), "abc");
  EXPECT_EQ(loaded_inst->metadata().metadata_payload().payload_source_case(),
            xla::Payload::kValue);
}

TEST(HloModuleTest, InvalidMetadataIdFails) {
  HloModuleProto proto;
  proto.set_name("test_module");
  proto.set_entry_computation_id(1);
  ProgramShapeProto program_shape;
  *program_shape.mutable_result() = ShapeUtil::MakeShape(F32, {}).ToProto();
  *proto.mutable_host_program_shape() = program_shape;
  proto.add_payloads("abc");  // payloads size is 1 (valid ID is 0 only)

  HloComputationProto* comp_proto = proto.add_computations();
  comp_proto->set_id(1);
  comp_proto->set_name("comp");
  comp_proto->set_root_id(0);

  HloInstructionProto* inst_proto = comp_proto->add_instructions();
  inst_proto->set_id(0);
  inst_proto->set_name("inst");
  inst_proto->set_opcode("parameter");
  *inst_proto->mutable_shape() = ShapeUtil::MakeShape(F32, {}).ToProto();
  inst_proto->mutable_metadata()->mutable_metadata_payload()->set_id(
      5);  // Invalid ID!

  TF_ASSERT_OK_AND_ASSIGN(HloModuleConfig config,
                          HloModule::CreateModuleConfigFromProto(
                              proto, GetDebugOptionsFromFlags()));
  absl::Status status = HloModule::CreateFromProto(proto, config).status();
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              ::testing::HasSubstr("Invalid metadata payload id 5"));
}

TEST(HloModuleTest, CloneWorksNaturally) {
  HloModule m("test_module", HloModuleConfig());
  HloComputation::Builder builder("comp");
  Shape shape = ShapeUtil::MakeShape(F32, {});
  HloInstruction* inst =
      builder.AddInstruction(HloInstruction::CreateParameter(0, shape, "inst"));
  OpMetadata metadata;
  metadata.mutable_metadata_payload()->set_value("abc");
  inst->set_metadata(metadata);
  m.AddEntryComputation(builder.Build());

  std::unique_ptr<HloModule> cloned = m.Clone();
  const HloInstruction* cloned_inst =
      cloned->entry_computation()->root_instruction();

  EXPECT_TRUE(cloned_inst->has_metadata_payload());
  EXPECT_EQ(cloned_inst->metadata_payload_string(), "abc");
  EXPECT_EQ(cloned_inst->metadata().metadata_payload().payload_source_case(),
            xla::Payload::kValue);
}

TEST(HloModuleTest, PreFilledProtoSafety) {
  HloModule m("test_module", HloModuleConfig());
  HloComputation::Builder builder("comp");
  Shape shape = ShapeUtil::MakeShape(F32, {});
  HloInstruction* inst =
      builder.AddInstruction(HloInstruction::CreateParameter(0, shape, "inst"));
  OpMetadata metadata;
  metadata.mutable_metadata_payload()->set_value("new_payload");
  inst->set_metadata(metadata);
  m.AddEntryComputation(builder.Build());

  HloModuleProto proto;
  proto.add_payloads("existing_payload");
  HloComputationProto* existing_comp = proto.add_computations();
  existing_comp->set_id(0);
  existing_comp->set_name("existing_comp");
  existing_comp->set_root_id(0);
  HloInstructionProto* existing_inst = existing_comp->add_instructions();
  existing_inst->set_id(0);
  existing_inst->set_name("existing_inst");
  existing_inst->set_opcode("parameter");
  *existing_inst->mutable_shape() = ShapeUtil::MakeShape(F32, {}).ToProto();

  // Serialize on top of pre-filled proto
  m.ToProto(&proto, HloProtoOptions());

  // Expect:
  // - payloads: ["existing_payload", "new_payload"]
  // - new computation metadata id is shifted by 1 pointing to index 1
  ASSERT_EQ(proto.payloads_size(), 2);
  EXPECT_EQ(proto.payloads(0), "existing_payload");
  EXPECT_EQ(proto.payloads(1), "new_payload");

  // New instruction points to ID 1
  const HloInstructionProto& new_inst_proto =
      proto.computations(1).instructions(0);
  EXPECT_EQ(new_inst_proto.metadata().metadata_payload().id(), 1);

  // Existing computation instructions are COMPLETELY untouched (no metadata
  // added or modified!)
  const HloInstructionProto& old_inst_proto =
      proto.computations(0).instructions(0);
  EXPECT_FALSE(old_inst_proto.has_metadata());
}

TEST(HloModuleTest, OrdinaryMetadataNotPolluted) {
  HloModule m("test_module", HloModuleConfig());
  HloComputation::Builder builder("comp");
  Shape shape = ShapeUtil::MakeShape(F32, {});
  HloInstruction* inst =
      builder.AddInstruction(HloInstruction::CreateParameter(0, shape, "inst"));

  // Set standard metadata but NO interned payload!
  OpMetadata metadata;
  metadata.set_op_name("x");
  inst->set_metadata(metadata);
  m.AddEntryComputation(builder.Build());

  HloModuleProto proto = m.ToProto(HloProtoOptions());

  const HloInstructionProto& inst_proto = proto.computations(0).instructions(0);
  EXPECT_TRUE(inst_proto.has_metadata());
  EXPECT_EQ(inst_proto.metadata().op_name(), "x");

  // Must NOT contain an empty metadata_payload field!
  EXPECT_FALSE(inst_proto.metadata().has_metadata_payload());
}

TEST(HloModuleTest, NoDeduplicateMetadataOption) {
  HloModule m("test_module", HloModuleConfig());
  HloComputation::Builder builder("comp");
  Shape shape = ShapeUtil::MakeShape(F32, {});
  HloInstruction* inst =
      builder.AddInstruction(HloInstruction::CreateParameter(0, shape, "inst"));

  OpMetadata metadata;
  metadata.mutable_metadata_payload()->set_value("abc");
  inst->set_metadata(metadata);
  m.AddEntryComputation(builder.Build());

  HloModuleProto proto = m.ToProto(HloProtoOptions{
      /*deduplicate_backend_config=*/false, /*deduplicate_metadata=*/false});

  // Payloads array must be completely empty!
  ASSERT_EQ(proto.payloads_size(), 0);

  // Value is stored directly inline inside the instruction metadata!
  const HloInstructionProto& inst_proto = proto.computations(0).instructions(0);
  EXPECT_TRUE(inst_proto.has_metadata());
  EXPECT_TRUE(inst_proto.metadata().has_metadata_payload());
  EXPECT_EQ(inst_proto.metadata().metadata_payload().payload_source_case(),
            xla::Payload::kValue);
  EXPECT_EQ(inst_proto.metadata().metadata_payload().value(), "abc");
}

TEST(HloModuleTest, TextHloRoundtripStrict) {
  const char* hlo_text = R"(
    HloModule text_module
    ENTRY comp {
      ROOT inst = f32[] parameter(0), metadata={metadata_payload="abc"}
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnUnverifiedModule(hlo_text));

  // 1. Verify initial parsed state
  const HloInstruction* inst = m->entry_computation()->root_instruction();
  EXPECT_TRUE(inst->has_metadata_payload());
  EXPECT_EQ(inst->metadata_payload_string(), "abc");

  // 2. Print textual representation
  std::string printed = m->ToString();

  // 3. Parse the printed textual HLO string back again!
  TF_ASSERT_OK_AND_ASSIGN(auto m_again,
                          ParseAndReturnUnverifiedModule(printed));
  const HloInstruction* inst_again =
      m_again->entry_computation()->root_instruction();

  // 4. Verify strict round-trip equivalence
  EXPECT_TRUE(inst_again->has_metadata_payload());
  EXPECT_EQ(inst_again->metadata_payload_string(), "abc");
}

TEST(HloModuleTest, CombinedDeduplicationSharesPayloadId) {
  HloModule m("test_module", HloModuleConfig());
  HloComputation::Builder builder("comp");
  Shape shape = ShapeUtil::MakeShape(F32, {});
  HloInstruction* inst =
      builder.AddInstruction(HloInstruction::CreateParameter(0, shape, "inst"));

  // Set identical backend config and interned metadata value!
  inst->set_raw_backend_config_string("abc");
  OpMetadata metadata;
  metadata.mutable_metadata_payload()->set_value("abc");
  inst->set_metadata(metadata);
  m.AddEntryComputation(builder.Build());

  HloModuleProto proto = m.ToProto(HloProtoOptions{
      /*deduplicate_backend_config=*/true, /*deduplicate_metadata=*/true});

  // Verify that the unified payloads array has EXACTLY 1 shared payload entry!
  ASSERT_EQ(proto.payloads_size(), 1);
  EXPECT_EQ(proto.payloads(0), "abc");

  // Both backend config and metadata must point to ID 0!
  const HloInstructionProto& inst_proto = proto.computations(0).instructions(0);
  EXPECT_TRUE(inst_proto.has_backend_config_payload());
  EXPECT_EQ(inst_proto.backend_config_payload().id(), 0);

  EXPECT_TRUE(inst_proto.has_metadata());
  EXPECT_TRUE(inst_proto.metadata().has_metadata_payload());
  EXPECT_EQ(inst_proto.metadata().metadata_payload().id(), 0);
}

TEST(HloModuleTest, RemoveComputationAndCleanupPreservesPostOrder) {
  HloModule m("test_module", HloModuleConfig());
  Shape shape = ShapeUtil::MakeShape(F32, {});

  // Create 3 computations: entry -> sub2, and unused sub1 in between.
  HloComputation::Builder b1("sub1");
  b1.AddInstruction(HloInstruction::CreateParameter(0, shape, "p"));
  HloComputation* sub1 = m.AddEmbeddedComputation(b1.Build());

  HloComputation::Builder b2("sub2");
  b2.AddInstruction(HloInstruction::CreateParameter(0, shape, "p"));
  HloComputation* sub2 = m.AddEmbeddedComputation(b2.Build());

  HloComputation::Builder b_entry("entry");
  auto* p =
      b_entry.AddInstruction(HloInstruction::CreateParameter(0, shape, "p"));
  b_entry.AddInstruction(HloInstruction::CreateCall(shape, {p}, sub2));
  HloComputation* entry = m.AddEntryComputation(b_entry.Build());

  // Remove sub1 (which is at index 0 in computations_), then compact.
  TF_ASSERT_OK(m.RemoveEmbeddedComputation(sub1));
  m.CleanupComputations();

  std::vector<HloComputation*> post_order = m.MakeComputationPostOrder();
  EXPECT_THAT(post_order, ElementsAre(sub2, entry));
}

TEST(HloModuleTest, BackendConfig) {
  HloModule module("test_module", HloModuleConfig());
  HloComputation::Builder builder("comp");
  builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {}), "p0"));
  module.AddEntryComputation(builder.Build());

  EXPECT_FALSE(module.has_backend_config());
  module.set_raw_backend_config_string("custom_backend_config");
  EXPECT_TRUE(module.has_backend_config());
  EXPECT_EQ(module.raw_backend_config_string(), "custom_backend_config");

  std::unique_ptr<HloModule> cloned = module.Clone();
  EXPECT_TRUE(cloned->has_backend_config());
  EXPECT_EQ(cloned->raw_backend_config_string(), "custom_backend_config");

  module.clear_backend_config();
  EXPECT_FALSE(module.has_backend_config());
}

TEST(HloModuleTest, BackendConfigProtoRoundTrip) {
  HloModule module("test_module", HloModuleConfig());
  HloComputation::Builder builder("comp");
  builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {}), "p0"));
  HloComputation* entry = module.AddEntryComputation(builder.Build());

  module.set_raw_backend_config_string(R"({"module_key":"module_val"})");
  entry->set_raw_backend_config_string(R"({"comp_key":"comp_val"})");

  HloModuleProto proto;
  module.ToProto(&proto);
  EXPECT_EQ(proto.backend_config(), R"({"module_key":"module_val"})");

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> deserialized,
                       HloModule::CreateFromProto(proto, module.config()));
  EXPECT_TRUE(deserialized->has_backend_config());
  EXPECT_EQ(deserialized->raw_backend_config_string(),
            R"({"module_key":"module_val"})");
  EXPECT_TRUE(deserialized->entry_computation()->has_backend_config());
  EXPECT_EQ(deserialized->entry_computation()->raw_backend_config_string(),
            R"({"comp_key":"comp_val"})");

  HloModuleProto roundtrip_proto;
  deserialized->ToProto(&roundtrip_proto);
  EXPECT_EQ(roundtrip_proto.backend_config(), proto.backend_config());
  EXPECT_EQ(roundtrip_proto.computations(0).backend_config(),
            proto.computations(0).backend_config());
}

absl::StatusOr<HloModuleProto> ParseHloToProto(absl::string_view hlo) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                   ParseAndReturnUnverifiedModule(hlo));
  return module->ToProto();
}

TEST(HloModuleTest, UpdateFromProtoPropagatesLayouts) {
  constexpr absl::string_view kDefaultHlo = R"hlo(
    HloModule m
    ENTRY main {
      p0 = f32[2,3] parameter(0)
      ROOT neg = f32[2,3] negate(p0)
    })hlo";
  constexpr absl::string_view kMinorToMajor01Hlo = R"hlo(
    HloModule m
    ENTRY main {
      p0 = f32[2,3]{0,1} parameter(0)
      ROOT neg = f32[2,3]{0,1} negate(p0)
    })hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kDefaultHlo));
  ASSERT_OK_AND_ASSIGN(HloModuleProto non_default_proto,
                       ParseHloToProto(kMinorToMajor01Hlo));
  ASSERT_OK_AND_ASSIGN(HloModuleProto default_proto,
                       ParseHloToProto(kDefaultHlo));

  ShapeLayout non_default_layout(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 3}, {0, 1}));
  ShapeLayout default_layout(ShapeUtil::MakeShape(F32, {2, 3}));

  ASSERT_OK(module->UpdateFromProto(non_default_proto));
  EXPECT_EQ(module->entry_computation_layout().parameter_layout(0),
            non_default_layout);
  EXPECT_EQ(module->entry_computation_layout().result_layout(),
            non_default_layout);

  ASSERT_OK(module->UpdateFromProto(default_proto));
  EXPECT_EQ(module->entry_computation_layout().parameter_layout(0),
            default_layout);
  EXPECT_EQ(module->entry_computation_layout().result_layout(), default_layout);
}

TEST(HloModuleTest, UpdateFromProtoRejectsIncompatibleInterface) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(R"hlo(
    HloModule m
    ENTRY main {
      p0 = f32[2,3]{0,1} parameter(0)
      ROOT neg = f32[2,3]{0,1} negate(p0)
    })hlo"));
  ShapeLayout expected_layout(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 3}, {0, 1}));

  ASSERT_OK_AND_ASSIGN(HloModuleProto wrong_shape, ParseHloToProto(R"hlo(
    HloModule m
    ENTRY main {
      p0 = f32[3,4] parameter(0)
      ROOT neg = f32[3,4] negate(p0)
    })hlo"));
  EXPECT_THAT(module->UpdateFromProto(wrong_shape),
              absl_testing::StatusIs(
                  absl::StatusCode::kInternal,
                  ::testing::HasSubstr("different shape for parameter 0")));
  EXPECT_EQ(module->entry_computation_layout().parameter_layout(0),
            expected_layout);

  ASSERT_OK_AND_ASSIGN(HloModuleProto wrong_arity, ParseHloToProto(R"hlo(
    HloModule m
    ENTRY main {
      p0 = f32[2,3] parameter(0)
      p1 = f32[2,3] parameter(1)
      ROOT add = f32[2,3] add(p0, p1)
    })hlo"));
  EXPECT_THAT(module->UpdateFromProto(wrong_arity),
              absl_testing::StatusIs(absl::StatusCode::kInternal,
                                     ::testing::HasSubstr("parameter_count")));
  EXPECT_EQ(module->entry_computation_layout().parameter_layout(0),
            expected_layout);
}

TEST(HloModuleTest, UpdateFromProtoPreservesAliasAndDonorConfigs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(R"hlo(
    HloModule m
    ENTRY main {
      p0 = f32[2,3] parameter(0)
      ROOT neg = f32[2,3] negate(p0)
    })hlo"));
  HloInputOutputAliasConfig alias_config(
      module->entry_computation()->root_instruction()->shape());
  ASSERT_OK(alias_config.SetUpAlias({}, 0, {}));
  module->set_input_output_alias_config(alias_config);
  HloBufferDonorConfig donor_config;
  ASSERT_OK(donor_config.AddBufferDonor(0, {}));
  module->set_buffer_donor_config(donor_config);

  ASSERT_OK(module->UpdateFromProto(module->ToProto()));
  EXPECT_TRUE(module->input_output_alias_config().ParameterHasAlias(0, {}));
  EXPECT_TRUE(module->buffer_donor_config().ParameterIsBufferDonor(0, {}));
}

TEST(HloModuleTest, UpdateFromProtoPreservesAndClearsSchedule) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(R"hlo(
    HloModule m, is_scheduled=true
    unused {
      u0 = f32[] parameter(0)
      ROOT u_neg = f32[] negate(u0)
    }
    ENTRY main {
      p0 = f32[] parameter(0)
      add = f32[] add(p0, p0)
      neg = f32[] negate(p0)
      ROOT tuple = (f32[], f32[]) tuple(add, neg)
    })hlo"));
  ASSERT_TRUE(module->has_schedule());

  ASSERT_OK(module->UpdateFromProto(module->ToProto()));
  ASSERT_TRUE(module->has_schedule());
  EXPECT_OK(module->schedule().Verify());
  EXPECT_EQ(module->computation_count(), 1);
  EXPECT_THAT(
      module->schedule().sequence(module->entry_computation()).instructions(),
      ElementsAre(Property(&HloInstruction::name, "p0"),
                  Property(&HloInstruction::name, "add"),
                  Property(&HloInstruction::name, "neg"),
                  Property(&HloInstruction::name, "tuple")));

  ASSERT_OK_AND_ASSIGN(HloModuleProto unscheduled_proto, ParseHloToProto(R"hlo(
    HloModule m
    ENTRY main {
      p0 = f32[] parameter(0)
      ROOT tuple = (f32[], f32[]) tuple(p0, p0)
    })hlo"));
  ASSERT_OK(module->UpdateFromProto(unscheduled_proto));
  EXPECT_FALSE(module->has_schedule());
}

TEST(HloModuleTest, GetFingerprint128IgnoresChannelIdInComputationSorting) {
  // Topology: 4-instruction ENTRY wrapping a 4-instruction callee (all-reduce
  //           with channel_id=N), tying on instruction_count().
  // Expected: With print_channel_id(false) and canonicalize_computations(true),
  //           GetFingerprint128 is identical across all channel_id values.
  auto make_module = [](int64_t channel_id) {
    return ParseAndReturnUnverifiedModule(absl::StrCat(
        R"hlo(
    HloModule m
    add_fn {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT sum = f32[] add(a, b)
    }
    callee {
      p0 = f32[4] parameter(0)
      p1 = f32[4] parameter(1)
      ar = f32[4] all-reduce(p0), channel_id=)hlo",
        channel_id, R"hlo(, replica_groups={{0,1}}, to_apply=add_fn
      ROOT out = f32[4] add(ar, p1)
    }
    ENTRY main {
      p0 = f32[4] parameter(0)
      p1 = f32[4] parameter(1)
      call = f32[4] call(p0, p1), to_apply=callee
      ROOT res = f32[4] negate(call)
    })hlo"));
  };

  HloPrintOptions options = HloPrintOptions::ModuleFingerprint()
                                .set_canonicalize_computations(true)
                                .set_print_channel_id(false);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> base_module, make_module(1));
  base_module->mutable_config().set_content_aware_computation_sorting(true);
  const std::string base_fingerprint = base_module->GetFingerprint128(options);

  for (int64_t channel_id = 2; channel_id <= 32; ++channel_id) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         make_module(channel_id));
    module->mutable_config().set_content_aware_computation_sorting(true);
    EXPECT_EQ(module->GetFingerprint128(options), base_fingerprint)
        << "channel_id=" << channel_id;
  }
}

TEST(HloModuleTest, MakeNonfusionComputationsSortedIgnoresChannelId) {
  // Topology: ENTRY calls fusion(fused_comp) and two 4-instruction non-fusion
  //           callees (comp_a, comp_b) with distinct channel_ids.
  // Expected: MakeNonfusionComputationsSorted({}, /*print_channel_id=*/false)
  //           excludes fused_comp and keeps computation order invariant to
  //           channel_id values.
  auto make_module = [](int64_t id_a, int64_t id_b) {
    return ParseAndReturnUnverifiedModule(absl::StrCat(
        R"hlo(
    HloModule m
    add_fn {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT sum = f32[] add(a, b)
    }
    fused_comp {
      fp = f32[4] parameter(0)
      ROOT fneg = f32[4] negate(fp)
    }
    comp_a {
      p0 = f32[4] parameter(0)
      p1 = f32[4] parameter(1)
      ar = f32[4] all-reduce(p0), channel_id=)hlo",
        id_a, R"hlo(, replica_groups={{0,1}}, to_apply=add_fn
      ROOT out = f32[4] add(ar, p1)
    }
    comp_b {
      p0 = f32[4] parameter(0)
      p1 = f32[4] parameter(1)
      ar = f32[4] all-reduce(p0), channel_id=)hlo",
        id_b, R"hlo(, replica_groups={{0,1}}, to_apply=add_fn
      ROOT out = f32[4] add(ar, p1)
    }
    ENTRY main {
      p0 = f32[4] parameter(0)
      p1 = f32[4] parameter(1)
      f = f32[4] fusion(p0), kind=kLoop, calls=fused_comp
      ca = f32[4] call(f, p1), to_apply=comp_a
      ROOT cb = f32[4] call(ca, p1), to_apply=comp_b
    })hlo"));
  };

  auto sorted_names = [](const HloModule& module, bool print_channel_id) {
    std::vector<std::string> names;
    for (const HloComputation* comp : module.MakeNonfusionComputationsSorted(
             /*execution_threads=*/{},
             HloPrintOptions::ModuleFingerprint().set_print_channel_id(
                 print_channel_id))) {
      names.push_back(std::string(comp->name()));
    }
    return names;
  };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module, make_module(1, 2));
  module->mutable_config().set_content_aware_computation_sorting(true);
  const std::vector<std::string> base_names =
      sorted_names(*module, /*print_channel_id=*/false);
  EXPECT_THAT(base_names,
              UnorderedElementsAre("add_fn", "comp_a", "comp_b", "main"));

  HloInstruction* ar_a =
      module->GetComputationWithName("comp_a")->GetInstructionWithName("ar");
  ASSERT_NE(ar_a, nullptr);
  for (int64_t channel_id = 3; channel_id <= 32; ++channel_id) {
    ar_a->set_channel_id(channel_id);
    EXPECT_EQ(sorted_names(*module, /*print_channel_id=*/false), base_names)
        << "channel_id=" << channel_id;
  }
}

TEST(HloModuleTest, MakeComputationSortedDefaultUsesDfsPostOrder) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    parallel_comp {
      p0 = f32[] parameter(0)
      ROOT abs = f32[] abs(p0)
    }, execution_thread="parallel"

    leaf_b {
      p0 = f32[] parameter(0)
      ROOT neg = f32[] negate(p0)
    }

    fused_comp {
      p0 = f32[] parameter(0)
      ROOT exp = f32[] exponential(p0)
    }

    leaf_a {
      p0 = f32[] parameter(0)
      ROOT neg = f32[] negate(p0)
    }

    ENTRY main {
      p0 = f32[] parameter(0)
      a = f32[] call(p0), to_apply=leaf_a
      f = f32[] fusion(p0), kind=kLoop, calls=fused_comp
      b = f32[] call(p0), to_apply=leaf_b
      async_start = ((f32[]), f32[], s32[]) async-start(p0),
          calls=parallel_comp, async_execution_thread="parallel"
      async_done = f32[] async-done(async_start)
      ROOT out = (f32[], f32[], f32[], f32[]) tuple(a, f, b, async_done)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  ASSERT_FALSE(module->config().content_aware_computation_sorting());

  EXPECT_THAT(module->MakeComputationSorted(),
              ElementsAre(Property(&HloComputation::name, "leaf_a"),
                          Property(&HloComputation::name, "fused_comp"),
                          Property(&HloComputation::name, "leaf_b"),
                          Property(&HloComputation::name, "parallel_comp"),
                          Property(&HloComputation::name, "main")));
  EXPECT_THAT(module->MakeNonfusionComputationsSorted(),
              ElementsAre(Property(&HloComputation::name, "leaf_a"),
                          Property(&HloComputation::name, "leaf_b"),
                          Property(&HloComputation::name, "parallel_comp"),
                          Property(&HloComputation::name, "main")));

  EXPECT_THAT(module->MakeComputationSorted({"parallel"}),
              ElementsAre(Property(&HloComputation::name, "parallel_comp")));
  EXPECT_THAT(module->MakeNonfusionComputationsSorted({"parallel"}),
              ElementsAre(Property(&HloComputation::name, "parallel_comp")));
  EXPECT_THAT(
      module->MakeComputationSorted({HloInstruction::kMainExecutionThread}),
      ElementsAre(Property(&HloComputation::name, "leaf_a"),
                  Property(&HloComputation::name, "fused_comp"),
                  Property(&HloComputation::name, "leaf_b"),
                  Property(&HloComputation::name, "main")));
  EXPECT_THAT(module->MakeNonfusionComputationsSorted(
                  {HloInstruction::kMainExecutionThread}),
              ElementsAre(Property(&HloComputation::name, "leaf_a"),
                          Property(&HloComputation::name, "leaf_b"),
                          Property(&HloComputation::name, "main")));

  EXPECT_THAT(module->ToProto().computations(),
              ElementsAre(Property(&HloComputationProto::name, "leaf_a"),
                          Property(&HloComputationProto::name, "fused_comp"),
                          Property(&HloComputationProto::name, "leaf_b"),
                          Property(&HloComputationProto::name, "parallel_comp"),
                          Property(&HloComputationProto::name, "main")));

  ASSERT_OK(module->ReorderComputationsToPostOrder());
  EXPECT_THAT(module->computations(),
              ElementsAre(Property(&HloComputation::name, "leaf_a"),
                          Property(&HloComputation::name, "fused_comp"),
                          Property(&HloComputation::name, "leaf_b"),
                          Property(&HloComputation::name, "parallel_comp"),
                          Property(&HloComputation::name, "main")));
}

TEST(HloModuleTest, MakeComputationSortedContentAware) {
  auto parse_with_content_sorting = [](absl::string_view hlo) {
    HloModuleConfig config;
    config.set_content_aware_computation_sorting(true);
    return ParseAndReturnUnverifiedModule(hlo, config);
  };

  constexpr absl::string_view kHloAB = R"hlo(
    HloModule m

    parallel_comp {
      ROOT p0 = f32[] parameter(0)
    }, execution_thread="parallel"

    fused_comp {
      p0 = f32[] parameter(0)
      ROOT neg = f32[] negate(p0)
    }

    mid_a {
      p0 = f32[] parameter(0)
      n = f32[] negate(p0)
      ROOT exp = f32[] exponential(n)
    }

    mid_b {
      p0 = f32[] parameter(0)
      n = f32[] negate(p0)
      ROOT cos = f32[] cosine(n)
    }

    ENTRY main {
      p0 = f32[] parameter(0)
      a = f32[] call(p0), to_apply=mid_a
      b = f32[] call(p0), to_apply=mid_b
      f = f32[] fusion(p0), kind=kLoop, calls=fused_comp
      async_start = ((f32[]), f32[], s32[]) async-start(p0),
          calls=parallel_comp, async_execution_thread="parallel"
      async_done = f32[] async-done(async_start)
      ROOT out = (f32[], f32[], f32[], f32[]) tuple(a, b, f, async_done)
    }
  )hlo";

  constexpr absl::string_view kHloBA = R"hlo(
    HloModule m

    mid_b {
      p0 = f32[] parameter(0)
      n = f32[] negate(p0)
      ROOT cos = f32[] cosine(n)
    }

    mid_a {
      p0 = f32[] parameter(0)
      n = f32[] negate(p0)
      ROOT exp = f32[] exponential(n)
    }

    fused_comp {
      p0 = f32[] parameter(0)
      ROOT neg = f32[] negate(p0)
    }

    parallel_comp {
      ROOT p0 = f32[] parameter(0)
    }, execution_thread="parallel"

    ENTRY main {
      p0 = f32[] parameter(0)
      b = f32[] call(p0), to_apply=mid_b
      a = f32[] call(p0), to_apply=mid_a
      f = f32[] fusion(p0), kind=kLoop, calls=fused_comp
      async_start = ((f32[]), f32[], s32[]) async-start(p0),
          calls=parallel_comp, async_execution_thread="parallel"
      async_done = f32[] async-done(async_start)
      ROOT out = (f32[], f32[], f32[], f32[]) tuple(b, a, f, async_done)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m1,
                       parse_with_content_sorting(kHloAB));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m2,
                       parse_with_content_sorting(kHloBA));

  auto names_of = [](const std::vector<HloComputation*>& comps) {
    std::vector<std::string> names;
    names.reserve(comps.size());
    for (const HloComputation* comp : comps) {
      names.push_back(std::string(comp->name()));
    }
    return names;
  };

  std::vector<std::string> sorted1 = names_of(m1->MakeComputationSorted());
  std::vector<std::string> sorted2 = names_of(m2->MakeComputationSorted());
  ASSERT_EQ(sorted1.size(), 5);
  // Ordered by instruction_count() ascending: parallel_comp (1),
  // fused_comp (2), {mid_a, mid_b} (3 each, ordered by fingerprint), main (7).
  EXPECT_EQ(sorted1[0], "parallel_comp");
  EXPECT_EQ(sorted1[1], "fused_comp");
  EXPECT_THAT((std::vector<std::string>{sorted1[2], sorted1[3]}),
              UnorderedElementsAre("mid_a", "mid_b"));
  EXPECT_EQ(sorted1[4], "main");
  EXPECT_EQ(sorted1, sorted2);

  std::vector<std::string> nonfusion1 =
      names_of(m1->MakeNonfusionComputationsSorted());
  std::vector<std::string> nonfusion2 =
      names_of(m2->MakeNonfusionComputationsSorted());
  EXPECT_THAT(nonfusion1,
              ElementsAre("parallel_comp", sorted1[2], sorted1[3], "main"));
  EXPECT_EQ(nonfusion1, nonfusion2);

  EXPECT_THAT(m1->MakeComputationSorted({"parallel"}),
              ElementsAre(Property(&HloComputation::name, "parallel_comp")));
  EXPECT_THAT(names_of(m1->MakeNonfusionComputationsSorted(
                  {HloInstruction::kMainExecutionThread})),
              ElementsAre(sorted1[2], sorted1[3], "main"));
}

TEST(HloModuleTest, MakeComputationPostOrderDfsEmptyAfterRemoval) {
  HloModule module("test_module", HloModuleConfig());
  HloComputation::Builder builder("comp");
  builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {}), "p0"));
  HloComputation* comp = module.AddEmbeddedComputation(builder.Build());
  ASSERT_OK(module.RemoveEmbeddedComputation(comp));
  EXPECT_EQ(module.computation_count(), 0);
  EXPECT_THAT(module.MakeComputationPostOrder(/*dfs_postorder=*/true),
              IsEmpty());
}

TEST(HloModuleTest, MakeComputationPostOrderDfsMultipleRootsSharingSubgraph) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    leaf {
      p0 = f32[] parameter(0)
      ROOT neg = f32[] negate(p0)
    }

    extra_leaf {
      p0 = f32[] parameter(0)
      ROOT abs = f32[] abs(p0)
    }

    mid {
      p0 = f32[] parameter(0)
      ROOT c = f32[] call(p0), to_apply=leaf
    }

    uncalled_root {
      p0 = f32[] parameter(0)
      c1 = f32[] call(p0), to_apply=mid
      c2 = f32[] call(p0), to_apply=extra_leaf
      ROOT add = f32[] add(c1, c2)
    }

    ENTRY main {
      p0 = f32[] parameter(0)
      ROOT c = f32[] call(p0), to_apply=mid
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  auto name_is = [](absl::string_view name) {
    return Property(&HloComputation::name, name);
  };
  std::vector<HloComputation*> post_order =
      module->MakeComputationPostOrder(/*dfs_postorder=*/true);
  ASSERT_THAT(post_order,
              UnorderedElementsAre(name_is("leaf"), name_is("mid"),
                                   name_is("extra_leaf"),
                                   name_is("uncalled_root"), name_is("main")));
  absl::flat_hash_map<absl::string_view, size_t> index;
  for (size_t i = 0; i < post_order.size(); ++i) {
    index[post_order[i]->name()] = i;
  }
  EXPECT_LT(index.at("leaf"), index.at("mid"));
  EXPECT_LT(index.at("mid"), index.at("main"));
  EXPECT_LT(index.at("mid"), index.at("uncalled_root"));
  EXPECT_LT(index.at("extra_leaf"), index.at("uncalled_root"));
}

TEST(HloModuleTest, MakeComputationPostOrderDfsSingleInstructionNestedCallee) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    shared_branch {
      p0 = f32[] parameter(0)
      ROOT neg = f32[] negate(p0)
    }

    caller_branch {
      p0 = f32[] parameter(0)
      ROOT c = f32[] call(p0), to_apply=shared_branch
    }

    ENTRY main {
      p0 = pred[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT cond = f32[] conditional(p0, p1, p1),
          true_computation=caller_branch, false_computation=shared_branch
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  EXPECT_THAT(module->MakeComputationPostOrder(/*dfs_postorder=*/true),
              ElementsAre(Property(&HloComputation::name, "shared_branch"),
                          Property(&HloComputation::name, "caller_branch"),
                          Property(&HloComputation::name, "main")));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> round_tripped,
      HloModule::CreateFromProto(module->ToProto(), module->config()));
  EXPECT_THAT(round_tripped->MakeComputationPostOrder(/*dfs_postorder=*/true),
              ElementsAre(Property(&HloComputation::name, "shared_branch"),
                          Property(&HloComputation::name, "caller_branch"),
                          Property(&HloComputation::name, "main")));
}

TEST(HloModuleTest, SortComputationsByContentPreservesEqualFingerprintOrder) {
  // Swapping two small computations of different sizes at the start of post
  // order must not scramble the relative order of later equal fingerprint
  // computations (for example repeated transformer layers).
  auto make_module = [](bool swap_small) {
    std::string hlo = "HloModule stable_content_sort\n";
    const std::string small_a = R"hlo(
      small_a {
        p = f32[4] parameter(0)
        a = f32[4] add(p, p)
        b = f32[4] multiply(a, p)
        c = f32[4] negate(b)
        ROOT d = f32[4] abs(c)
      }
    )hlo";
    const std::string small_b = R"hlo(
      small_b {
        p = f32[4] parameter(0)
        ROOT a = f32[4] negate(p)
      }
    )hlo";
    for (int i = 0; i < 32; ++i) {
      absl::StrAppend(&hlo, "layer_", i, R"hlo( {
        p = f32[4] parameter(0)
        n = f32[4] negate(p)
        ROOT r = f32[4] add(n, p)
      }
      )hlo");
      absl::StrAppend(&hlo, "big_", i, R"hlo( {
        p = f32[4] parameter(0)
        a = f32[4] add(p, p)
        b = f32[4] multiply(a, p)
        c = f32[4] negate(b)
        ROOT d = f32[4] abs(c)
      }
      )hlo");
      absl::StrAppend(&hlo, "tiny_", i, R"hlo( {
        p = f32[4] parameter(0)
        ROOT r = f32[4] abs(p)
      }
      )hlo");
    }
    absl::StrAppend(&hlo, small_a, small_b,
                    "ENTRY main {\n  x = f32[4] parameter(0)\n");
    if (swap_small) {
      absl::StrAppend(&hlo, "  c0 = f32[4] call(x), to_apply=small_b\n");
      absl::StrAppend(&hlo, "  c1 = f32[4] call(c0), to_apply=small_a\n");
    } else {
      absl::StrAppend(&hlo, "  c0 = f32[4] call(x), to_apply=small_a\n");
      absl::StrAppend(&hlo, "  c1 = f32[4] call(c0), to_apply=small_b\n");
    }
    std::string cur = "c1";
    for (int i = 0; i < 32; ++i) {
      std::string n1 = absl::StrCat("b", i);
      std::string n2 = absl::StrCat("l", i);
      std::string n3 = absl::StrCat("t", i);
      absl::StrAppend(&hlo, "  ", n1, " = f32[4] call(", cur,
                      "), to_apply=big_", i, "\n");
      absl::StrAppend(&hlo, "  ", n2, " = f32[4] call(", n1,
                      "), to_apply=layer_", i, "\n");
      absl::StrAppend(&hlo, "  ", n3, " = f32[4] call(", n2,
                      "), to_apply=tiny_", i, "\n");
      cur = n3;
    }
    absl::StrAppend(&hlo, "  ROOT out = f32[4] copy(", cur, ")\n}\n");
    return ParseAndReturnUnverifiedModule(hlo);
  };

  auto layer_order = [](const HloModule& module, bool sorted) {
    std::vector<std::string> names;
    const auto comps = sorted ? module.MakeComputationSorted()
                              : module.MakeComputationPostOrder();
    for (const HloComputation* comp : comps) {
      if (absl::StartsWith(comp->name(), "layer_")) {
        names.push_back(std::string(comp->name()));
      }
    }
    return names;
  };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mod_a, make_module(false));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mod_b, make_module(true));
  mod_a->mutable_config().set_content_aware_computation_sorting(true);
  mod_b->mutable_config().set_content_aware_computation_sorting(true);
  const std::vector<std::string> expected_post_order =
      layer_order(*mod_a, /*sorted=*/false);
  ASSERT_EQ(expected_post_order.size(), 32);
  EXPECT_EQ(layer_order(*mod_a, /*sorted=*/true), expected_post_order);
  EXPECT_EQ(layer_order(*mod_b, /*sorted=*/true), expected_post_order);
}

TEST(HloModuleTest, CreateFromProtoValidatesCrossProgramPrefetches) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m
    ENTRY main {
      p0 = f32[2,3] parameter(0)
      p1 = (f32[2,3], s32[]) parameter(1)
      gte = f32[2,3] get-tuple-element(p1), index=0
      ROOT add = f32[2,3] add(p0, gte)
    })hlo";
  ASSERT_OK_AND_ASSIGN(HloModuleProto base_proto, ParseHloToProto(kHlo));
  const DebugOptions debug_options = GetDebugOptionsFromFlags();
  ASSERT_OK_AND_ASSIGN(
      const HloModuleConfig config,
      HloModule::CreateModuleConfigFromProto(base_proto, debug_options));

  {
    HloModuleProto proto = base_proto;
    auto* prefetch = proto.add_cross_program_prefetches();
    prefetch->set_parameter(-1);
    EXPECT_THAT(HloModule::CreateFromProto(proto, config),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("out of bounds")));
  }

  {
    HloModuleProto proto = base_proto;
    auto* prefetch = proto.add_cross_program_prefetches();
    prefetch->set_parameter(2);
    EXPECT_THAT(HloModule::CreateFromProto(proto, config),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("out of bounds")));
  }

  {
    HloModuleProto proto = base_proto;
    auto* prefetch = proto.add_cross_program_prefetches();
    prefetch->set_parameter(1337);
    EXPECT_THAT(HloModule::CreateFromProto(proto, config),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("out of bounds")));
  }

  {
    HloModuleProto proto = base_proto;
    auto* prefetch = proto.add_cross_program_prefetches();
    prefetch->set_parameter(1);
    prefetch->add_index(2);
    EXPECT_THAT(HloModule::CreateFromProto(proto, config),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  {
    HloModuleProto proto = base_proto;
    auto* prefetch = proto.add_cross_program_prefetches();
    prefetch->set_parameter(1);
    // Empty index refers to the tuple itself rather than a leaf buffer.
    EXPECT_THAT(
        HloModule::CreateFromProto(proto, config),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("tuple shape")));
  }

  {
    HloModuleProto proto = base_proto;
    auto* p0_prefetch = proto.add_cross_program_prefetches();
    p0_prefetch->set_parameter(0);
    p0_prefetch->set_offset(64);
    auto* p1_prefetch = proto.add_cross_program_prefetches();
    p1_prefetch->set_parameter(1);
    p1_prefetch->add_index(0);
    p1_prefetch->set_offset(128);
    ASSERT_OK_AND_ASSIGN(const std::unique_ptr<HloModule> module,
                         HloModule::CreateFromProto(proto, config));
    ASSERT_EQ(module->CrossProgramPrefetches().size(), 2);
    EXPECT_EQ(module->CrossProgramPrefetches()[0].parameter, 0);
    EXPECT_EQ(module->CrossProgramPrefetches()[0].alt_memory_offset, 64);
    EXPECT_EQ(module->CrossProgramPrefetches()[1].parameter, 1);
    EXPECT_EQ(module->CrossProgramPrefetches()[1].index, ShapeIndex({0}));
    EXPECT_EQ(module->CrossProgramPrefetches()[1].alt_memory_offset, 128);
  }
}

}  // namespace
}  // namespace xla
