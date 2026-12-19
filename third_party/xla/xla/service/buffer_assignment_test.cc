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

#include "xla/service/buffer_assignment.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/comparison_util.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test.h"
#include "xla/hlo/testlib/test_helpers.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/transforms/copy_insertion.h"
#include "xla/hlo/transforms/simplifiers/flatten_call_graph.h"
#include "xla/hlo/transforms/simplifiers/hlo_memory_scheduler.h"
#include "xla/layout.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/buffer_assignment.pb.h"
#include "xla/service/buffer_value.h"
#include "xla/service/call_graph.h"
#include "xla/service/heap_simulator/heap_simulator.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_buffer.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_value.h"
#include "xla/service/logical_buffer.h"
#include "xla/service/memory_space_assignment/memory_space_assignment.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using memory_space_assignment::PresetAssignments;
using ::testing::ElementsAre;
using ::testing::FieldsAre;
using ::testing::HasSubstr;
using ::testing::Pair;
using ::testing::Pointwise;
using ::testing::UnorderedElementsAre;
using ::tsl::proto_testing::EqualsProto;

// DFS visitor that collects the instructions referenced by a computation
// without descending into nested computations, i.e., only from the operands.
class InstructionListVisitor : public DfsHloVisitorWithDefault {
 public:
  explicit InstructionListVisitor(const HloInstruction* root) {}

  absl::Status DefaultAction(HloInstruction* hlo) override {
    // For each instruction, just push it on the list after walking the
    // operands.
    instructions_.push_back(hlo);
    VLOG(0) << "List instruction " << hlo->ToString();
    return absl::OkStatus();
  }

  std::vector<const HloInstruction*> GetInstructions() { return instructions_; }

 private:
  // The full set of instructions found (may be duplicates, e.g., kParameter).
  std::vector<const HloInstruction*> instructions_;

  InstructionListVisitor(const InstructionListVisitor&) = delete;
  InstructionListVisitor& operator=(const InstructionListVisitor&) = delete;
};

std::vector<const HloInstruction*> GetInstructions(HloInstruction* root) {
  InstructionListVisitor main_list(root);
  CHECK_OK(root->Accept(&main_list));
  return main_list.GetInstructions();
}

int64_t BufferSizeBytes(const BufferValue& buffer) {
  return ShapeUtil::ByteSizeOf(buffer.shape(), sizeof(void*));
}

class BufferAssignmentTest : public HloHardwareIndependentTestBase {
 protected:
  ~BufferAssignmentTest() override = default;

  std::unique_ptr<BufferAssignment> RunBufferAssignment(
      HloModule* module, int64_t alignment = 1,
      BufferAssigner::CanUseAllocation can_use_allocation =
          BufferAssigner::DefaultCanUseAllocation()) {
    BufferAssigner::Options opts;
    opts.allocate_buffers_for_constants = true;
    opts.can_use_allocation = std::move(can_use_allocation);
    return BufferAssigner::Run(
               module, std::make_unique<DependencyHloOrdering>(module),
               &BufferSizeBytes, &alias_info_,
               [alignment](LogicalBuffer::Color) { return alignment; },
               std::move(opts))
        .value();
  }

  absl::StatusOr<std::unique_ptr<BufferAssignment>> ConvertToProtoAndBack(
      const BufferAssignment* buffers, const HloModule* module) {
    // Dump proto for buffer assignments.
    auto proto = buffers->ToProto();
    // Recreate buffer assignment from proto.
    return BufferAssignment::FromProto(proto, module, &BufferSizeBytes,
                                       &alias_info_);
  }

  std::unique_ptr<BufferAssignment> RunBufferAssignmentWithSequentialOrdering(
      HloModule* module, int64_t alignment = 1,
      BufferAssigner::Colorer colorer = BufferAssigner::DefaultColorer(),
      std::optional<BufferAssignment::BufferIsolationOptions>
          isolation_options = std::nullopt) {
    BufferAssigner::Options opts;
    opts.allocate_buffers_for_constants = true;
    opts.colorer = colorer;
    opts.isolation_options = isolation_options;
    return BufferAssigner::Run(
               module,
               std::make_unique<SequentialHloOrdering>(module->schedule()),
               &BufferSizeBytes, &alias_info_,
               [alignment](LogicalBuffer::Color) { return alignment; },
               std::move(opts))
        .value();
  }

  std::unique_ptr<BufferAssignment> RunBufferAssignmentNoBuffersForConstants(
      HloModule* module, int64_t alignment = 1) {
    BufferAssigner::Options opts;
    opts.allocate_buffers_for_constants = false;
    return BufferAssigner::Run(
               module, std::make_unique<DependencyHloOrdering>(module),
               &BufferSizeBytes, &alias_info_,
               [alignment](LogicalBuffer::Color) { return alignment; },
               std::move(opts))
        .value();
  }

  std::unique_ptr<BufferAssignment> RunBufferAssignmentNoBuffersReuseForAdd(
      HloModule* module, int64_t alignment = 1) {
    auto must_not_live_out = [](const HloAliasAnalysis& alias_analysis,
                                const HloInstruction* instruction,
                                const ShapeIndex&) {
      return instruction->opcode() == HloOpcode::kAdd;
    };

    BufferAssigner::Options opts;
    opts.allocate_buffers_for_constants = false;
    opts.must_not_live_out = must_not_live_out;
    return BufferAssigner::Run(
               module, std::make_unique<DependencyHloOrdering>(module),
               &BufferSizeBytes, &alias_info_,
               [alignment](LogicalBuffer::Color) { return alignment; },
               std::move(opts))
        .value();
  }

  std::unique_ptr<BufferAssignment> RunColoredBufferAssignment(
      HloModule* module, BufferAssigner::Colorer colorer,
      int64_t alignment = 1) {
    BufferAssigner::Options opts;
    opts.allocate_buffers_for_constants = true;
    opts.colorer = std::move(colorer);
    return BufferAssigner::Run(
               module, std::make_unique<DependencyHloOrdering>(module),
               &BufferSizeBytes, &alias_info_,
               [alignment](LogicalBuffer::Color) { return alignment; },
               std::move(opts))
        .value();
  }

  // Runs buffer assignment after coloring the value defined by
  // `view_instruction_name` with `view_color` (and everything else color 0).
  // When `dus_view_color` is set, buffers of that color are skipped (given no
  // allocation). Used to exercise Options::dus_view_color without depending on
  // any backend that supplies the real view color.
  std::unique_ptr<BufferAssignment> RunBufferAssignmentWithDusViewColor(
      HloModule* module, absl::string_view view_instruction_name,
      BufferValue::Color view_color,
      std::optional<BufferValue::Color> dus_view_color) {
    BufferAssigner::Options opts;
    opts.allocate_buffers_for_constants = true;
    opts.dus_view_color = dus_view_color;
    opts.colorer = [name = std::string(view_instruction_name), view_color](
                       HloAliasAnalysis* alias_analysis, const HloOrdering&) {
      for (HloValue* value : alias_analysis->dataflow_analysis().values()) {
        value->set_color(value->instruction()->name() == name
                             ? view_color
                             : BufferValue::Color(0));
      }
      return absl::OkStatus();
    };
    absl::StatusOr<std::unique_ptr<BufferAssignment>> assignment =
        BufferAssigner::Run(
            module, std::make_unique<DependencyHloOrdering>(module),
            &BufferSizeBytes, &alias_info_,
            [](LogicalBuffer::Color) { return 1; }, std::move(opts));
    CHECK_OK(assignment.status());
    return std::move(assignment).value();
  }

  // Like RunBufferAssignmentWithDusViewColor, but with the module's own
  // sequential schedule, so temp buffers are packed by the heap simulator
  // (which is where view base live range extension matters).
  std::unique_ptr<BufferAssignment>
  RunSequentialBufferAssignmentWithDusViewColor(
      HloModule* module, absl::string_view view_instruction_name,
      BufferValue::Color view_color,
      std::optional<BufferValue::Color> dus_view_color) {
    BufferAssigner::Options opts;
    opts.allocate_buffers_for_constants = true;
    opts.dus_view_color = dus_view_color;
    opts.colorer = [name = std::string(view_instruction_name), view_color](
                       HloAliasAnalysis* alias_analysis, const HloOrdering&) {
      for (HloValue* value : alias_analysis->dataflow_analysis().values()) {
        value->set_color(value->instruction()->name() == name
                             ? view_color
                             : BufferValue::Color(0));
      }
      return absl::OkStatus();
    };
    absl::StatusOr<std::unique_ptr<BufferAssignment>> assignment =
        BufferAssigner::Run(
            module, std::make_unique<SequentialHloOrdering>(module->schedule()),
            &BufferSizeBytes, &alias_info_,
            [](LogicalBuffer::Color) { return 1; }, std::move(opts));
    CHECK_OK(assignment.status());
    return std::move(assignment).value();
  }

  std::unique_ptr<BufferAssignment> RunBufferAssignmentWithInstructionSequence(
      HloModule* module, absl::Span<HloInstruction* const> instruction_sequence,
      int64_t alignment = 1,
      BufferAssigner::CanUseAllocation can_use_allocation =
          BufferAssigner::DefaultCanUseAllocation(),
      buffer_assignment::BufferAssignmentAlgorithmProto::Value algorithm =
          buffer_assignment::BufferAssignmentAlgorithmProto::DEFAULT) {
    HloSchedule schedule(module);
    schedule.set_sequence(module->entry_computation(), instruction_sequence);
    CHECK_OK(schedule.Update());
    BufferAssigner::Options opts;
    opts.allocate_buffers_for_constants = true;
    opts.can_use_allocation = std::move(can_use_allocation);
    opts.buffer_assignment_algorithm = algorithm;
    return BufferAssigner::Run(
               module, std::make_unique<SequentialHloOrdering>(schedule),
               &BufferSizeBytes, &alias_info_,
               [alignment](LogicalBuffer::Color) { return alignment; },
               std::move(opts))
        .value();
  }

  std::unique_ptr<BufferAssignment> RunBufferAssignmentWithPresetAssignments(
      HloModule* module, std::unique_ptr<PresetAssignments> preset_assignments,
      int64_t alignment = 1) {
    BufferAssigner::Options opts;
    opts.allocate_buffers_for_constants = true;
    opts.preset_assignments = std::move(preset_assignments);
    return BufferAssigner::Run(
               module, std::make_unique<DependencyHloOrdering>(module),
               &BufferSizeBytes, &alias_info_,
               [alignment](LogicalBuffer::Color) { return alignment; },
               std::move(opts))
        .value();
  }

  struct WhilePhiRemapTestModule {
    std::unique_ptr<VerifiedHloModule> module;
    HloComputation* entry;
    HloComputation* body_computation;
    HloInstruction* data;
    HloInstruction* negate;
    HloInstruction* body_param;
    HloInstruction* body_data;
    HloInstruction* body_data_increment;
    HloInstruction* body_data_next;
    HloInstruction* body_root;
    HloInstruction* while_op;
  };

  WhilePhiRemapTestModule BuildWhilePhiRemapTestModule() {
    auto module = CreateNewVerifiedModule();
    Shape f32vec10_color1 = ShapeUtil::MakeShapeWithDenseLayout(
        F32, {10}, {0}, /*tiles=*/{}, /*tail_padding_alignment_in_elements=*/1,
        /*element_size_in_bits=*/0, /*memory_space=*/1);
    Shape t_s32_f32v10_color1 =
        ShapeUtil::MakeTupleShape({s32_, f32vec10_color1});

    auto cond_builder = HloComputation::Builder("WhileCond");
    HloInstruction* cond_param = cond_builder.AddInstruction(
        HloInstruction::CreateParameter(0, t_s32_f32v10_color1, "cond_param"));
    HloInstruction* cond_iter = cond_builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(s32_, cond_param, 0));
    HloInstruction* cond_limit = cond_builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int>(50)));
    cond_builder.AddInstruction(
        HloInstruction::CreateCompare(ShapeUtil::MakeShape(PRED, {}), cond_iter,
                                      cond_limit, ComparisonDirection::kLt));
    HloComputation* cond_computation =
        module->AddEmbeddedComputation(cond_builder.Build());

    auto body_builder = HloComputation::Builder("WhileBody");
    HloInstruction* body_param = body_builder.AddInstruction(
        HloInstruction::CreateParameter(0, t_s32_f32v10_color1, "body_param"));
    HloInstruction* body_iter = body_builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(s32_, body_param, 0));
    HloInstruction* body_data = body_builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(f32vec10_color1, body_param, 1));
    HloInstruction* body_data_increment = body_builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR1<float>(
            {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f})));
    HloInstruction* body_data_next =
        body_builder.AddInstruction(HloInstruction::CreateBinary(
            f32vec10_color1, HloOpcode::kAdd, body_data, body_data_increment));
    HloInstruction* body_iter_increment = body_builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int>(1)));
    HloInstruction* body_iter_next =
        body_builder.AddInstruction(HloInstruction::CreateBinary(
            s32_, HloOpcode::kAdd, body_iter, body_iter_increment));
    HloInstruction* body_root = body_builder.AddInstruction(
        HloInstruction::CreateTuple({body_iter_next, body_data_next}));
    HloComputation* body_computation =
        module->AddEmbeddedComputation(body_builder.Build());

    auto builder = HloComputation::Builder(TestName());
    HloInstruction* iter = builder.AddInstruction(
        HloInstruction::CreateParameter(0, s32_, "param_iter"));
    HloInstruction* data = builder.AddInstruction(
        HloInstruction::CreateParameter(1, f32vec10_, "param_data"));
    HloInstruction* negate = builder.AddInstruction(
        HloInstruction::CreateUnary(f32vec10_color1, HloOpcode::kNegate, data));
    HloInstruction* tuple =
        builder.AddInstruction(HloInstruction::CreateTuple({iter, negate}));
    HloInstruction* while_op =
        builder.AddInstruction(HloInstruction::CreateWhile(
            t_s32_f32v10_color1, cond_computation, body_computation, tuple));
    HloInstruction* while_data = builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(f32vec10_color1, while_op, 1));
    builder.AddInstruction(HloInstruction::CreateBinary(
        f32vec10_, HloOpcode::kAdd, while_data, data));
    HloComputation* entry = module->AddEntryComputation(builder.Build());
    return WhilePhiRemapTestModule{std::move(module),
                                   entry,
                                   body_computation,
                                   data,
                                   negate,
                                   body_param,
                                   body_data,
                                   body_data_increment,
                                   body_data_next,
                                   body_root,
                                   while_op};
  }

  static void AddHeapTraceEvent(
      PresetAssignments::AssignmentInformation* info,
      HeapSimulatorTrace::Event::Kind kind, int64_t buffer_id,
      const HloInstruction* instr,
      std::optional<int64_t> canonical_id = std::nullopt) {
    HeapSimulatorTrace::Event* event = info->heap_simulator_trace.add_events();
    event->set_kind(kind);
    event->set_buffer_id(buffer_id);
    event->set_computation_name(std::string(instr->parent()->name()));
    event->set_instruction_name(std::string(instr->name()));
    if (canonical_id.has_value()) {
      event->set_share_with_canonical_id(*canonical_id);
    }
  }

  std::unique_ptr<BufferAssignment> RunBufferAssignmentWithIsolationOptions(
      HloModule* module, std::optional<BufferAssignment::BufferIsolationOptions>
                             isolation_options = std::nullopt) {
    BufferAssigner::Options opts;
    opts.allocate_buffers_for_constants = true;
    opts.isolation_options = isolation_options;
    return BufferAssigner::Run(
               module,
               std::make_unique<SequentialHloOrdering>(module->schedule()),
               &BufferSizeBytes, &alias_info_,
               [](LogicalBuffer::Color) { return 1; }, std::move(opts))
        .value();
  }

  // Builds an x+1.0 computation to use in a Map.
  std::unique_ptr<HloComputation> BuildMapComputationPlus1(
      const std::string& name) {
    auto builder = HloComputation::Builder(name);
    auto param =
        builder.AddInstruction(HloInstruction::CreateParameter(0, r0f32_, "x"));
    auto value = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0)));
    builder.AddInstruction(
        HloInstruction::CreateBinary(r0f32_, HloOpcode::kAdd, param, value));
    return builder.Build();
  }

  std::unique_ptr<HloComputation> BuildReduceComputation(
      const std::string& name) {
    auto builder = HloComputation::Builder(name);
    auto param =
        builder.AddInstruction(HloInstruction::CreateParameter(0, r0f32_, "x"));
    auto param2 =
        builder.AddInstruction(HloInstruction::CreateParameter(1, r0f32_, "y"));
    builder.AddInstruction(
        HloInstruction::CreateBinary(r0f32_, HloOpcode::kAdd, param, param2));
    return builder.Build();
  }

  // Builds a simple compare-to-limit (x < 4) computation for a While.
  //
  // condition:
  //   const4[s32] -----------------------------------\
  //                                                   \
  //   param[(s32,f32[4])] --- get-tuple-element[0] --- less-than
  //
  std::unique_ptr<HloComputation> BuildWhileConditionComputation(
      const std::string& name) {
    auto builder = HloComputation::Builder(name);
    auto const4 = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int>(4)));
    auto param = builder.AddInstruction(
        HloInstruction::CreateParameter(0, t_s32_f32v4_, "x"));
    auto index = builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(const4->shape(), param, 0));
    builder.AddInstruction(
        HloInstruction::CreateCompare(ShapeUtil::MakeShape(PRED, {}), index,
                                      const4, ComparisonDirection::kLt));
    return builder.Build();
  }

  // Builds a simple body computation for a While.
  //
  // body:
  //   constv[f32[4]] --------------------------------------\
  //                                                         \
  //                           /--- get-tuple-elementv[1] --- addv ---\
  //   param[(s32,f32[4])] ---|                                    tuple
  //                           \--- get-tuple-elementc[0] --- addc ---/
  //                                                         /
  //   const1[s32] -----------------------------------------/
  //
  std::unique_ptr<HloComputation> BuildWhileBodyComputation(
      const std::string& name) {
    auto builder = HloComputation::Builder(name);
    auto const1 = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int>(1)));
    auto constv = builder.AddInstruction(HloInstruction::CreateConstant(
        LiteralUtil::CreateR1<float>({1.1f, 2.2f, 3.3f, 4.4f})));
    auto param = builder.AddInstruction(
        HloInstruction::CreateParameter(0, t_s32_f32v4_, "x"));
    auto indexc = builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(const1->shape(), param, 0));
    auto addc = builder.AddInstruction(HloInstruction::CreateBinary(
        indexc->shape(), HloOpcode::kAdd, indexc, const1));
    auto indexv = builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(constv->shape(), param, 1));
    auto addv = builder.AddInstruction(HloInstruction::CreateBinary(
        constv->shape(), HloOpcode::kAdd, indexv, constv));
    builder.AddInstruction(HloInstruction::CreateTuple({addc, addv}));
    return builder.Build();
  }

  std::unique_ptr<HloComputation> BuildR0F32UnaryOpComputation(
      HloOpcode opcode, const std::string& name) {
    auto builder = HloComputation::Builder(name);
    auto param =
        builder.AddInstruction(HloInstruction::CreateParameter(0, r0f32_, "x"));
    builder.AddInstruction(HloInstruction::CreateUnary(r0f32_, opcode, param));
    return builder.Build();
  }

  // Verifies that the given instruction hlo has a valid input buffer assigned,
  // i.e., the parameter number matches the op's.
  const BufferAllocation& GetAssignedInputAllocation(
      const BufferAssignment& buffers, HloInstruction* hlo) {
    LOG(INFO) << "Checking input: " << hlo->ToString();
    const BufferAllocation& buffer =
        *buffers.GetUniqueTopLevelSlice(hlo).value().allocation();
    EXPECT_EQ(hlo->parameter_number(), buffer.parameter_number());
    return buffer;
  }

  // Verifies that the given instruction hlo has a valid output buffer
  // assigned, and returns it.
  const BufferAllocation& GetAssignedOutputAllocation(
      const BufferAssignment& buffers, HloInstruction* hlo) {
    LOG(INFO) << "Checking output: " << hlo->ToString();
    const BufferAllocation& buffer = GetTopLevelAllocation(buffers, hlo);
    return buffer;
  }

  // Returns the allocation for the given instruction.
  const BufferAllocation& GetAllocation(const BufferAssignment& buffers,
                                        const HloInstruction* hlo,
                                        const ShapeIndex& index) {
    return *buffers.GetUniqueSlice(hlo, index).value().allocation();
  }
  const BufferAllocation& GetTopLevelAllocation(const BufferAssignment& buffers,
                                                const HloInstruction* hlo) {
    return *buffers.GetUniqueTopLevelSlice(hlo).value().allocation();
  }

  // Verifies that all instructions in the given instruction list except
  // kConstant have assigned buffers, and returns their total size. If min_index
  // and max_index are not nullptr, the minimum and maximum buffer indices in
  // the assignment are written into them.
  int64_t ValidateBuffers(
      const std::vector<const HloInstruction*>& instructions,
      const BufferAssignment& buffers) {
    // Verifies all instructions have buffers, and gets the index ranges.
    for (const HloInstruction* hlo : instructions) {
      if (!buffers.HasTopLevelAllocation(hlo)) {
        // If `hlo` has no assigned buffer, it is either a constant or a nested
        // parameter.
        EXPECT_TRUE(HloOpcode::kConstant == hlo->opcode() ||
                    HloOpcode::kParameter == hlo->opcode());
        continue;
      }
    }

    // Gets the total size of all buffers assigned.
    int64_t total_size = 0;
    for (auto& allocation : buffers.Allocations()) {
      total_size += allocation.size();
    }
    return total_size;
  }

  // Shapes for use in the examples.
  Shape s32_ = ShapeUtil::MakeShape(xla::S32, {});
  Shape r0f32_ = ShapeUtil::MakeShape(xla::F32, {});
  Shape f32vec4_ = ShapeUtil::MakeShape(F32, {4});
  Shape f32vec10_ = ShapeUtil::MakeShape(F32, {10});
  Shape f32vec100_ = ShapeUtil::MakeShape(F32, {100});
  Shape f32a100x10_ = ShapeUtil::MakeShape(F32, {100, 10});
  Shape t_s32_f32v4_ = ShapeUtil::MakeTupleShape({s32_, f32vec4_});
  Shape t_s32_f32v10_ = ShapeUtil::MakeTupleShape({s32_, f32vec10_});
  AliasInfo alias_info_;
};

// Returns true if the buffers assigned to instructions in "a" are distinct
// from the buffers assigned to those in "b" (ie, intersection is empty).
static bool BuffersDistinct(const std::vector<const HloInstruction*>& a,
                            const std::vector<const HloInstruction*>& b,
                            const BufferAssignment& assignment) {
  absl::flat_hash_set<BufferAllocation::Slice> a_slices;
  for (const HloInstruction* instruction : a) {
    if (assignment.HasTopLevelAllocation(instruction)) {
      a_slices.insert(assignment.GetUniqueTopLevelSlice(instruction).value());
    }
  }

  for (const HloInstruction* instruction : b) {
    if (assignment.HasTopLevelAllocation(instruction)) {
      if (a_slices.contains(
              assignment.GetUniqueTopLevelSlice(instruction).value())) {
        return false;
      }
    }
  }
  return true;
}

// Tests a computation consisting of a single scalar constant node.
TEST_F(BufferAssignmentTest, ScalarConstant) {
  auto builder = HloComputation::Builder(TestName());
  auto const0 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0)));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  {
    auto buffers = RunBufferAssignment(module.get());
    EXPECT_TRUE(buffers->HasTopLevelAllocation(const0));
  }

  {
    auto buffers = RunBufferAssignmentNoBuffersForConstants(module.get());
    EXPECT_FALSE(buffers->HasTopLevelAllocation(const0));
  }
}

TEST_F(BufferAssignmentTest, BufferForConst) {
  // Addition of two vector constants: checks that internal constant nodes have
  // no buffers assigned, and their consumer has a buffer.
  auto builder = HloComputation::Builder(TestName());
  auto const0 = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR1<float>({1.1f, 2.2f, 3.3f, 4.4f})));
  auto const1 = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR1<float>({4.1f, 4.2f, 4.3f, 4.4f})));
  auto add = builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec4_, HloOpcode::kAdd, const0, const1));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  {
    auto buffers = RunBufferAssignment(module.get());
    EXPECT_TRUE(buffers->HasTopLevelAllocation(const0));
    EXPECT_TRUE(buffers->HasTopLevelAllocation(const1));
    GetAssignedOutputAllocation(*buffers, add);
  }
  {
    auto buffers = RunBufferAssignmentNoBuffersForConstants(module.get());
    EXPECT_FALSE(buffers->HasTopLevelAllocation(const0));
    EXPECT_FALSE(buffers->HasTopLevelAllocation(const1));
    GetAssignedOutputAllocation(*buffers, add);
  }
}

TEST_F(BufferAssignmentTest, HasAllocationAt) {
  // Create a tuple with non-const and const elements and check that
  // HasAllocationAt works correctly.
  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec100_, "param0"));
  auto constant = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<int>(1)));
  auto negate = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100_, HloOpcode::kNegate, param0));
  auto tuple = builder.AddInstruction(
      HloInstruction::CreateTuple({negate, param0, constant}));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  auto buffers = RunBufferAssignment(module.get());
  // Make sure that HasAllocationAt() agrees with what HasTopLevelAllocation()
  // reports for the instruction directly.
  EXPECT_EQ(buffers->HasTopLevelAllocation(tuple),
            buffers->HasAllocationAt(tuple, /*index=*/{}));
  EXPECT_EQ(buffers->HasTopLevelAllocation(negate),
            buffers->HasAllocationAt(tuple, /*index=*/{0}));
  EXPECT_EQ(buffers->HasTopLevelAllocation(param0),
            buffers->HasAllocationAt(tuple, /*index=*/{1}));
  EXPECT_EQ(buffers->HasTopLevelAllocation(constant),
            buffers->HasAllocationAt(tuple, /*index=*/{2}));
}

TEST_F(BufferAssignmentTest, BufferForOutputConst) {
  // This computation copies a constant to output.
  auto builder = HloComputation::Builder(TestName());
  auto const0 = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR1<float>({1.1f, 2.2f, 3.3f, 4.4f})));
  auto copy = builder.AddInstruction(
      HloInstruction::CreateUnary(const0->shape(), HloOpcode::kCopy, const0));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  auto buffers = RunBufferAssignment(module.get());
  // The copy node now has an output buffer.
  GetAssignedOutputAllocation(*buffers, copy);
}

TEST_F(BufferAssignmentTest, Basic) {
  // paramscalar ------- (mul) -- (add) -- (sub)
  //                     /        /        /
  // param0[100] -------/        /        /
  //                            /        /
  // param1[100] --------------/--------/
  auto builder = HloComputation::Builder(TestName());
  auto paramscalar =
      builder.AddInstruction(HloInstruction::CreateParameter(0, r0f32_, "p"));
  auto broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(f32vec100_, paramscalar, {}));
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32vec100_, "p1"));
  auto param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, f32vec100_, "p2"));
  auto mul = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_, HloOpcode::kMultiply, broadcast, param0));
  auto add = builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec100_, HloOpcode::kAdd, mul, param1));
  auto sub = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_, HloOpcode::kSubtract, add, param1));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  auto buffers_orig = RunBufferAssignment(module.get());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BufferAssignment> buffers,
                       ConvertToProtoAndBack(buffers_orig.get(), module.get()));

  // Distinct input buffers were assigned for parameters.
  BufferAllocation paramscalar_buffer =
      GetAssignedInputAllocation(*buffers, paramscalar);
  BufferAllocation param0_buffer = GetAssignedInputAllocation(*buffers, param0);
  BufferAllocation param1_buffer = GetAssignedInputAllocation(*buffers, param1);
  EXPECT_NE(paramscalar_buffer.index(), param0_buffer.index());
  EXPECT_NE(paramscalar_buffer.index(), param1_buffer.index());
  EXPECT_NE(param0_buffer.index(), param1_buffer.index());

  // The mul node has a valid buffer assigned, doesn't share with input.
  const BufferAllocation& mul_buffer = GetTopLevelAllocation(*buffers, mul);
  EXPECT_NE(mul_buffer.index(), param0_buffer.index());

  // The add node can reuse the mul node's buffer.
  const BufferAllocation& add_buffer = GetTopLevelAllocation(*buffers, add);
  EXPECT_EQ(add_buffer.index(), mul_buffer.index());

  // The sub node has a valid output buffer assigned.
  GetAssignedOutputAllocation(*buffers, sub);
}

// Verifies the fallback mechanism for FAST_MERGE on potential OOM.
// Constructs a graph with sequentially growing buffers.
// FAST_MERGE allocates sequentially by time, resulting in more fragmentation.
// DEFAULT (fallback) allocates largest-first, packing smaller buffers tighter.
// We trigger an OOM to verify the fallback uses DEFAULT packing.
TEST_F(BufferAssignmentTest, OOMFallbackToDefault) {
  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {}), "p1"));

  Shape s10 = ShapeUtil::MakeShape(F32, {10});  // 40 bytes
  Shape s20 = ShapeUtil::MakeShape(F32, {20});  // 80 bytes
  Shape s30 = ShapeUtil::MakeShape(F32, {30});  // 120 bytes
  Shape s40 = ShapeUtil::MakeShape(F32, {40});  // 160 bytes
  Shape s1 = ShapeUtil::MakeShape(F32, {1});    // 4 bytes

  auto a = builder.AddInstruction(
      HloInstruction::CreateCustomCall(s10, {param}, "dummy"));
  auto b = builder.AddInstruction(
      HloInstruction::CreateCustomCall(s20, {a}, "dummy"));
  auto c = builder.AddInstruction(
      HloInstruction::CreateCustomCall(s30, {b}, "dummy"));
  auto d = builder.AddInstruction(
      HloInstruction::CreateCustomCall(s40, {c}, "dummy"));
  auto root = builder.AddInstruction(
      HloInstruction::CreateCustomCall(s1, {d}, "dummy"));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  HloSchedule schedule(module.get());
  schedule.set_sequence(module->entry_computation(), {param, a, b, c, d, root});
  CHECK_OK(module->set_schedule(schedule));

  // Options enabling the fallback, starting with FAST_MERGE.
  BufferAssigner::Options opts;
  opts.assignment_algorithm_for_computations_without_ordering =
      buffer_assignment::
          AssignmentAlgorithmForComputationsWithoutOrderingProto::FAST_MERGE;
  opts.buffer_assignment_algorithm =
      buffer_assignment::BufferAssignmentAlgorithmProto::FAST_MERGE;
  opts.enable_fallback = true;
  opts.fallback_algorithm =
      buffer_assignment::BufferAssignmentAlgorithmProto::DEFAULT;

  // Run 1: Severely constrained memory -> triggers fallback to DEFAULT.
  int limit_calls_fallback = 0;
  constexpr int64_t kSafetyMargin = int64_t{5} << 29;
  opts.color_memory_limit = [&](LogicalBuffer::Color color) {
    limit_calls_fallback++;
    return kSafetyMargin + 10;
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment_fallback,
      BufferAssigner::Run(
          module.get(), std::make_unique<SequentialHloOrdering>(schedule),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  // Run 2: Unconstrained memory -> runs optimally on FAST_MERGE.
  BufferAssigner::Options opts_fast;
  opts_fast.assignment_algorithm_for_computations_without_ordering =
      buffer_assignment::
          AssignmentAlgorithmForComputationsWithoutOrderingProto::FAST_MERGE;
  opts_fast.enable_fallback = true;
  opts_fast.buffer_assignment_algorithm =
      buffer_assignment::BufferAssignmentAlgorithmProto::FAST_MERGE;
  opts_fast.fallback_algorithm =
      buffer_assignment::BufferAssignmentAlgorithmProto::DEFAULT;

  int limit_calls_fast = 0;
  opts_fast.color_memory_limit = [&](LogicalBuffer::Color color) {
    limit_calls_fast++;
    return kSafetyMargin + 10000000;
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment_fast,
      BufferAssigner::Run(
          module.get(), std::make_unique<SequentialHloOrdering>(schedule),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts_fast)));

  // Verify both assignments succeeded and independently queried their limits.
  EXPECT_NE(assignment_fallback, nullptr);
  EXPECT_NE(assignment_fast, nullptr);
  EXPECT_GT(limit_calls_fallback, 0);
  EXPECT_GT(limit_calls_fast, 0);

  // Validate that the DEFAULT fallback achieves a tighter layout
  // (288 bytes) compared to FAST_MERGE (408 bytes).
  EXPECT_EQ(assignment_fallback->GetStats().total_allocation_bytes, 288);
  EXPECT_EQ(assignment_fast->GetStats().total_allocation_bytes, 408);
}

// Thread-local allocations (the buffers of embedded computations, e.g. custom
// call callees) are alloca-style and never part of the preallocated footprint,
// so they must not count against the memory limit that decides whether to fall
// back from FAST_MERGE to DEFAULT.
TEST_F(BufferAssignmentTest, OOMFallbackIgnoresThreadLocalAllocations) {
  // Same sequentially growing chain as in OOMFallbackToDefault, except that the
  // first custom call carries an embedded computation whose root is far larger
  // than the whole chain.
  Shape s0 = ShapeUtil::MakeShape(F32, {});         // 4 bytes
  Shape s1 = ShapeUtil::MakeShape(F32, {1});        // 4 bytes
  Shape s10 = ShapeUtil::MakeShape(F32, {10});      // 40 bytes
  Shape s20 = ShapeUtil::MakeShape(F32, {20});      // 80 bytes
  Shape s30 = ShapeUtil::MakeShape(F32, {30});      // 120 bytes
  Shape s40 = ShapeUtil::MakeShape(F32, {40});      // 160 bytes
  Shape s1000 = ShapeUtil::MakeShape(F32, {1000});  // 4000 bytes

  auto module = CreateNewVerifiedModule();

  auto embedded_builder = HloComputation::Builder("embedded");
  auto embedded_param = embedded_builder.AddInstruction(
      HloInstruction::CreateParameter(0, s0, "ep"));
  auto embedded_root = embedded_builder.AddInstruction(
      HloInstruction::CreateBroadcast(s1000, embedded_param, {}));
  HloComputation* embedded =
      module->AddEmbeddedComputation(embedded_builder.Build());

  auto builder = HloComputation::Builder(TestName());
  auto param =
      builder.AddInstruction(HloInstruction::CreateParameter(0, s0, "p1"));
  auto a = builder.AddInstruction(
      HloInstruction::CreateCustomCall(s10, {param}, embedded, "dummy"));
  auto b = builder.AddInstruction(
      HloInstruction::CreateCustomCall(s20, {a}, "dummy"));
  auto c = builder.AddInstruction(
      HloInstruction::CreateCustomCall(s30, {b}, "dummy"));
  auto d = builder.AddInstruction(
      HloInstruction::CreateCustomCall(s40, {c}, "dummy"));
  auto root = builder.AddInstruction(
      HloInstruction::CreateCustomCall(s1, {d}, "dummy"));
  module->AddEntryComputation(builder.Build());

  HloSchedule schedule(module.get());
  schedule.set_sequence(module->entry_computation(), {param, a, b, c, d, root});
  schedule.set_sequence(embedded, {embedded_param, embedded_root});
  CHECK_OK(module->set_schedule(schedule));

  constexpr int64_t kSafetyMargin = int64_t{5} << 29;
  auto run = [&](int64_t limit) {
    BufferAssigner::Options opts;
    opts.assignment_algorithm_for_computations_without_ordering =
        buffer_assignment::
            AssignmentAlgorithmForComputationsWithoutOrderingProto::FAST_MERGE;
    opts.buffer_assignment_algorithm =
        buffer_assignment::BufferAssignmentAlgorithmProto::FAST_MERGE;
    opts.enable_fallback = true;
    opts.fallback_algorithm =
        buffer_assignment::BufferAssignmentAlgorithmProto::DEFAULT;
    opts.color_memory_limit = [limit](LogicalBuffer::Color) {
      return kSafetyMargin + limit;
    };
    return BufferAssigner::Run(
        module.get(), std::make_unique<SequentialHloOrdering>(schedule),
        &BufferSizeBytes, &alias_info_, [](LogicalBuffer::Color) { return 1; },
        std::move(opts));
  };
  auto allocated_bytes = [](const BufferAssignment& assignment) {
    int64_t thread_local_bytes = 0;
    int64_t other_bytes = 0;
    for (const BufferAllocation& allocation : assignment.Allocations()) {
      (allocation.is_thread_local() ? thread_local_bytes : other_bytes) +=
          allocation.size();
    }
    return std::make_pair(thread_local_bytes, other_bytes);
  };

  // Run 1: the limit holds the chain under FAST_MERGE (408 bytes) but not the
  // chain plus the embedded computation's parameter and root (4004 bytes),
  // which are thread-local. No fallback must happen.
  constexpr int64_t kLimit = 1000;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BufferAssignment> assignment,
                       run(kLimit));
  auto [thread_local_bytes, other_bytes] = allocated_bytes(*assignment);
  EXPECT_EQ(thread_local_bytes, 4004);
  EXPECT_GT(thread_local_bytes, kLimit);
  EXPECT_EQ(other_bytes, 408);

  // Run 2: a limit the chain itself exceeds does trigger the fallback, which
  // produces the tighter DEFAULT layout (288 bytes).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BufferAssignment> assignment_fallback,
                       run(/*limit=*/100));
  auto [thread_local_bytes_fallback, other_bytes_fallback] =
      allocated_bytes(*assignment_fallback);
  EXPECT_EQ(thread_local_bytes_fallback, 4004);
  EXPECT_EQ(other_bytes_fallback, 288);
}

TEST_F(BufferAssignmentTest, OOMFallbackOnlyForExceededColor) {
  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {}), "p1"));

  auto with_space = [](Shape s, int64_t space) {
    s.mutable_layout()->set_memory_space(space);
    return s;
  };
  Shape s10 = ShapeUtil::MakeShape(F32, {10});  // 40 bytes
  Shape s20 = ShapeUtil::MakeShape(F32, {20});  // 80 bytes
  Shape s30 = ShapeUtil::MakeShape(F32, {30});  // 120 bytes
  Shape s40 = ShapeUtil::MakeShape(F32, {40});  // 160 bytes
  Shape s1 = ShapeUtil::MakeShape(F32, {1});    // 4 bytes

  // Chain in memory space 0 (exceeds limit -> falls back to DEFAULT: 288B).
  auto a0 = builder.AddInstruction(
      HloInstruction::CreateCustomCall(with_space(s10, 0), {param}, "dummy"));
  auto b0 = builder.AddInstruction(
      HloInstruction::CreateCustomCall(with_space(s20, 0), {a0}, "dummy"));
  auto c0 = builder.AddInstruction(
      HloInstruction::CreateCustomCall(with_space(s30, 0), {b0}, "dummy"));
  auto d0 = builder.AddInstruction(
      HloInstruction::CreateCustomCall(with_space(s40, 0), {c0}, "dummy"));

  // Identical chain in memory space 2 (within limit -> stays FAST_MERGE: 404B).
  auto a2 = builder.AddInstruction(
      HloInstruction::CreateCustomCall(with_space(s10, 2), {param}, "dummy"));
  auto b2 = builder.AddInstruction(
      HloInstruction::CreateCustomCall(with_space(s20, 2), {a2}, "dummy"));
  auto c2 = builder.AddInstruction(
      HloInstruction::CreateCustomCall(with_space(s30, 2), {b2}, "dummy"));
  auto d2 = builder.AddInstruction(
      HloInstruction::CreateCustomCall(with_space(s40, 2), {c2}, "dummy"));

  auto root = builder.AddInstruction(
      HloInstruction::CreateCustomCall(with_space(s1, 0), {d0, d2}, "dummy"));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  HloSchedule schedule(module.get());
  schedule.set_sequence(module->entry_computation(),
                        {param, a0, b0, c0, d0, a2, b2, c2, d2, root});
  CHECK_OK(module->set_schedule(schedule));

  BufferAssigner::Options opts;
  opts.assignment_algorithm_for_computations_without_ordering =
      buffer_assignment::
          AssignmentAlgorithmForComputationsWithoutOrderingProto::FAST_MERGE;
  opts.buffer_assignment_algorithm =
      buffer_assignment::BufferAssignmentAlgorithmProto::FAST_MERGE;
  opts.enable_fallback = true;
  opts.fallback_algorithm =
      buffer_assignment::BufferAssignmentAlgorithmProto::DEFAULT;

  constexpr int64_t kSafetyMargin = int64_t{5} << 29;
  opts.color_memory_limit = [&](LogicalBuffer::Color color) {
    // Color 0 exceeds limit (tight limit); Color 2 fits comfortably.
    return color == 0 ? (kSafetyMargin + 10) : (kSafetyMargin + 10000000);
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<SequentialHloOrdering>(schedule),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  int64_t color0_bytes = 0;
  int64_t color2_bytes = 0;
  for (const BufferAllocation& alloc : assignment->Allocations()) {
    if (alloc.color() == 0) {
      color0_bytes += alloc.size();
    } else if (alloc.color() == 2) {
      color2_bytes += alloc.size();
    }
  }
  // Color 0 fell back to DEFAULT (288 bytes), while Color 2 kept FAST_MERGE
  // (400 bytes of temps without param/root).
  EXPECT_EQ(color0_bytes, 288);
  EXPECT_EQ(color2_bytes, 400);
}

// Verifies which assignment the fallback keeps, using the chain from
// OOMFallbackToDefault. The strategies are evaluated in this order:
//  * FAST_MERGE (408 bytes)
//  * FAST_SPLIT (288 bytes)
//  * the fallback algorithm
// The fallback algorithm is set to FAST_MERGE (408 bytes), so the FAST_SPLIT
// result can be told apart from the result of the last strategy.
TEST_F(BufferAssignmentTest, OOMFallbackStrategySelection) {
  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {}), "p1"));
  auto a = builder.AddInstruction(HloInstruction::CreateCustomCall(
      ShapeUtil::MakeShape(F32, {10}), {param}, "dummy"));
  auto b = builder.AddInstruction(HloInstruction::CreateCustomCall(
      ShapeUtil::MakeShape(F32, {20}), {a}, "dummy"));
  auto c = builder.AddInstruction(HloInstruction::CreateCustomCall(
      ShapeUtil::MakeShape(F32, {30}), {b}, "dummy"));
  auto d = builder.AddInstruction(HloInstruction::CreateCustomCall(
      ShapeUtil::MakeShape(F32, {40}), {c}, "dummy"));
  auto root = builder.AddInstruction(HloInstruction::CreateCustomCall(
      ShapeUtil::MakeShape(F32, {1}), {d}, "dummy"));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  HloSchedule schedule(module.get());
  schedule.set_sequence(module->entry_computation(), {param, a, b, c, d, root});
  CHECK_OK(module->set_schedule(schedule));

  constexpr int64_t kSafetyMargin = int64_t{5} << 29;
  auto run = [&](int64_t limit) {
    BufferAssigner::Options opts;
    opts.enable_fallback = true;
    opts.assignment_algorithm_for_computations_without_ordering =
        buffer_assignment::
            AssignmentAlgorithmForComputationsWithoutOrderingProto::FAST_MERGE;
    opts.buffer_assignment_algorithm =
        buffer_assignment::BufferAssignmentAlgorithmProto::FAST_MERGE;
    opts.fallback_algorithm =
        buffer_assignment::BufferAssignmentAlgorithmProto::FAST_MERGE;
    opts.color_memory_limit = [limit](LogicalBuffer::Color) {
      return kSafetyMargin + limit;
    };
    return BufferAssigner::Run(
        module.get(), std::make_unique<SequentialHloOrdering>(schedule),
        &BufferSizeBytes, &alias_info_, [](LogicalBuffer::Color) { return 1; },
        std::move(opts));
  };

  // FAST_MERGE fits: it is kept, although FAST_SPLIT would use less memory.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BufferAssignment> fast_merge_fits,
                       run(/*limit=*/1000));
  EXPECT_EQ(fast_merge_fits->GetStats().total_allocation_bytes, 408);

  // FAST_MERGE exceeds the limit and FAST_SPLIT fits: FAST_SPLIT is kept.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BufferAssignment> fast_split_fits,
                       run(/*limit=*/300));
  EXPECT_EQ(fast_split_fits->GetStats().total_allocation_bytes, 288);

  // No strategy fits: the assignment with the lowest memory usage (FAST_SPLIT)
  // is restored, although the fallback algorithm was evaluated last.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BufferAssignment> none_fits,
                       run(/*limit=*/10));
  EXPECT_EQ(none_fits->GetStats().total_allocation_bytes, 288);
}

// With the fallback, FAST_MERGE first falls back to FAST_SPLIT, and then the
// algorithms that may use more memory than BEST_OF_SPATIAL_TEMPORAL fall back
// to SPATIAL and then TEMPORAL, skipping the strategies already tried. So only
// SPATIAL for the computations without a sequential ordering, with DEFAULT or
// BEST_OF_SPATIAL_TEMPORAL for the others, has no fallback.
TEST_F(BufferAssignmentTest, OOMFallbackStrategiesDependOnAlgorithms) {
  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec4_, "param"));
  builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec4_, HloOpcode::kAdd, param, param));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  using NonSequentialAlgorithm =
      buffer_assignment::AssignmentAlgorithmForComputationsWithoutOrderingProto;
  using SequentialAlgorithm = buffer_assignment::BufferAssignmentAlgorithmProto;
  // Returns the number of evaluated strategies. The limit is below the safety
  // margin, so no strategy fits, and the module has a single color, so the
  // limit is queried once per evaluated strategy.
  auto count_strategies = [&](NonSequentialAlgorithm::Value non_sequential,
                              SequentialAlgorithm::Value sequential) {
    BufferAssigner::Options opts;
    opts.enable_fallback = true;
    opts.assignment_algorithm_for_computations_without_ordering =
        non_sequential;
    opts.buffer_assignment_algorithm = sequential;
    int num_strategies = 0;
    opts.color_memory_limit = [&](LogicalBuffer::Color) -> int64_t {
      ++num_strategies;
      return 1;
    };
    EXPECT_THAT(
        BufferAssigner::Run(
            module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
            &BufferSizeBytes, &alias_info_,
            [](LogicalBuffer::Color) { return 1; }, std::move(opts)),
        ::absl_testing::IsOk());
    return num_strategies;
  };

  struct TestCase {
    SequentialAlgorithm::Value sequential;
    // With SPATIAL and FAST_MERGE for the computations without a sequential
    // ordering.
    int num_strategies_with_spatial;
    int num_strategies_with_fast_merge;
  };
  for (const TestCase& test_case : std::vector<TestCase>{
           {SequentialAlgorithm::FAST_MERGE, 4, 4},
           {SequentialAlgorithm::FAST_SPLIT, 3, 3},
           {SequentialAlgorithm::TEMPORAL, 2, 3},
           {SequentialAlgorithm::SPATIAL, 2, 3},
           {SequentialAlgorithm::DEFAULT, 1, 2},
           {SequentialAlgorithm::BEST_OF_SPATIAL_TEMPORAL, 1, 2}}) {
    SCOPED_TRACE(SequentialAlgorithm::Value_Name(test_case.sequential));
    EXPECT_EQ(
        count_strategies(NonSequentialAlgorithm::SPATIAL, test_case.sequential),
        test_case.num_strategies_with_spatial);
    EXPECT_EQ(count_strategies(NonSequentialAlgorithm::FAST_MERGE,
                               test_case.sequential),
              test_case.num_strategies_with_fast_merge);
  }
}

// The DEFAULT fallback algorithm tries SPATIAL and then TEMPORAL. TEMPORAL is
// skipped if SPATIAL fits, and otherwise the better of the two is kept, as with
// BEST_OF_SPATIAL_TEMPORAL.
TEST_F(BufferAssignmentTest, OOMFallbackTriesSpatialThenTemporal) {
  // Live ranges (positions in the sequence below) and sizes of the large temp
  // buffers:
  //   w:   [1, 5],   800B
  //   a:   [2, 3],  1600B
  //   mid: [4, 7],  1200B
  //   big: [6, 10], 2000B
  // SPATIAL packs the largest buffers first, so `w` does not fit into the gap
  // between `a` and `mid` and is placed on top of them. TEMPORAL packs the
  // long-lived `big` and `w` first and needs less memory.
  const char* const kHloText = R"(
HloModule OOMFallbackTriesSpatialThenTemporal

add {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT r = f32[] add(x, y)
}

ENTRY entry {
  p = f32[] parameter(0)
  w = f32[200] broadcast(p), dimensions={}
  a = f32[400] broadcast(p), dimensions={}
  a_sum = f32[] reduce(a, p), dimensions={0}, to_apply=add
  mid = f32[300] broadcast(a_sum), dimensions={}
  w_sum = f32[] reduce(w, p), dimensions={0}, to_apply=add
  big = f32[500] broadcast(w_sum), dimensions={}
  mid_sum = f32[] reduce(mid, p), dimensions={0}, to_apply=add
  f1 = f32[] add(mid_sum, mid_sum)
  f2 = f32[] add(f1, f1)
  ROOT big_sum = f32[] reduce(big, f2), dimensions={0}, to_apply=add
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));
  std::vector<HloInstruction*> sequence;
  for (const char* name : {"p", "w", "a", "a_sum", "mid", "w_sum", "big",
                           "mid_sum", "f1", "f2", "big_sum"}) {
    sequence.push_back(FindInstruction(module.get(), name));
  }
  HloSchedule schedule(module.get());
  schedule.set_sequence(module->entry_computation(), sequence);
  ASSERT_OK(schedule.Update());
  const HloInstruction* big = FindInstruction(module.get(), "big");

  using SequentialAlgorithm = buffer_assignment::BufferAssignmentAlgorithmProto;
  struct Result {
    int64_t temp_allocation_size;
    int num_strategies;
  };
  // Runs buffer assignment with `limit` bytes on top of the safety margin and
  // returns the size of the temp allocation and the number of evaluated
  // strategies. The module has a single color, so the limit is queried once
  // per evaluated strategy.
  auto run = [&](SequentialAlgorithm::Value sequential, bool enable_fallback,
                 int64_t limit) {
    constexpr int64_t kSafetyMargin = int64_t{5} << 29;
    BufferAssigner::Options opts;
    opts.allocate_buffers_for_constants = true;
    opts.enable_fallback = enable_fallback;
    opts.buffer_assignment_algorithm = sequential;
    int num_strategies = 0;
    opts.color_memory_limit = [&](LogicalBuffer::Color) -> int64_t {
      ++num_strategies;
      return kSafetyMargin + limit;
    };
    absl::StatusOr<std::unique_ptr<BufferAssignment>> assignment =
        BufferAssigner::Run(
            module.get(), std::make_unique<SequentialHloOrdering>(schedule),
            &BufferSizeBytes, &alias_info_,
            [](LogicalBuffer::Color) { return 1; }, std::move(opts));
    CHECK_OK(assignment.status());
    const BufferAllocation& allocation =
        GetTopLevelAllocation(**assignment, big);
    EXPECT_TRUE(allocation.IsPreallocatedTempBuffer());
    return Result{allocation.size(), num_strategies};
  };

  constexpr int64_t kNoLimit = 0;
  const int64_t spatial_size =
      run(SequentialAlgorithm::SPATIAL, /*enable_fallback=*/false, kNoLimit)
          .temp_allocation_size;
  const int64_t temporal_size =
      run(SequentialAlgorithm::TEMPORAL, /*enable_fallback=*/false, kNoLimit)
          .temp_allocation_size;
  // The test is only meaningful if the two packing strategies differ.
  ASSERT_LT(temporal_size, spatial_size);

  // SPATIAL fits: TEMPORAL is not tried.
  Result spatial_fits = run(SequentialAlgorithm::SPATIAL,
                            /*enable_fallback=*/true, /*limit=*/1000000);
  EXPECT_EQ(spatial_fits.num_strategies, 1);
  EXPECT_EQ(spatial_fits.temp_allocation_size, spatial_size);

  // SPATIAL exceeds the limit: TEMPORAL is tried and kept.
  Result spatial_exceeds = run(SequentialAlgorithm::SPATIAL,
                               /*enable_fallback=*/true, /*limit=*/1);
  EXPECT_EQ(spatial_exceeds.num_strategies, 2);
  EXPECT_EQ(spatial_exceeds.temp_allocation_size, temporal_size);

  // TEMPORAL exceeds the limit: SPATIAL is tried, but TEMPORAL is kept since it
  // uses less memory.
  Result temporal_exceeds = run(SequentialAlgorithm::TEMPORAL,
                                /*enable_fallback=*/true, /*limit=*/1);
  EXPECT_EQ(temporal_exceeds.num_strategies, 2);
  EXPECT_EQ(temporal_exceeds.temp_allocation_size, temporal_size);
}

// Verifies that clearing and restoring the allocations of one color from a
// snapshot leaves the other colors untouched and keeps the indices consistent.
TEST_F(BufferAssignmentTest, RestoreStateForColorsOnlyReplacesGivenColors) {
  auto with_space = [](Shape s, int64_t space) {
    s.mutable_layout()->set_memory_space(space);
    return s;
  };
  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {}), "p1"));
  // A chain of two buffers in each of memory spaces 0 and 2.
  auto a0 = builder.AddInstruction(HloInstruction::CreateCustomCall(
      with_space(ShapeUtil::MakeShape(F32, {10}), 0), {param}, "dummy"));
  auto b0 = builder.AddInstruction(HloInstruction::CreateCustomCall(
      with_space(ShapeUtil::MakeShape(F32, {20}), 0), {a0}, "dummy"));
  auto a2 = builder.AddInstruction(HloInstruction::CreateCustomCall(
      with_space(ShapeUtil::MakeShape(F32, {10}), 2), {param}, "dummy"));
  auto b2 = builder.AddInstruction(HloInstruction::CreateCustomCall(
      with_space(ShapeUtil::MakeShape(F32, {20}), 2), {a2}, "dummy"));
  auto root = builder.AddInstruction(HloInstruction::CreateCustomCall(
      with_space(ShapeUtil::MakeShape(F32, {1}), 0), {b0, b2}, "dummy"));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  HloSchedule schedule(module.get());
  schedule.set_sequence(module->entry_computation(),
                        {param, a0, b0, a2, b2, root});
  CHECK_OK(module->set_schedule(schedule));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<SequentialHloOrdering>(schedule),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, BufferAssigner::Options()));

  auto bytes_of_color = [&](LogicalBuffer::Color color) {
    int64_t bytes = 0;
    for (const BufferAllocation& allocation : assignment->Allocations()) {
      if (allocation.color() == color) {
        bytes += allocation.size();
      }
    }
    return bytes;
  };
  const int64_t color0_bytes = bytes_of_color(0);
  const int64_t color2_bytes = bytes_of_color(2);
  ASSERT_GT(color0_bytes, 0);
  ASSERT_GT(color2_bytes, 0);
  const int64_t temp_allocation_total_size =
      assignment->temp_allocation_total_size();
  const BufferAssignment::State state = assignment->GetState();

  assignment->ClearAllocationsForColors({0});
  EXPECT_EQ(bytes_of_color(0), 0);
  EXPECT_EQ(bytes_of_color(2), color2_bytes);
  // All allocations of color 2 are temp allocations.
  EXPECT_EQ(assignment->temp_allocation_total_size(), color2_bytes);

  assignment->RestoreStateForColors(state, {0});
  EXPECT_EQ(bytes_of_color(0), color0_bytes);
  EXPECT_EQ(bytes_of_color(2), color2_bytes);
  EXPECT_EQ(assignment->temp_allocation_total_size(),
            temp_allocation_total_size);
  // The allocation indices and the value to allocation map are rebuilt.
  for (BufferAllocation::Index index = 0;
       index < assignment->Allocations().size(); ++index) {
    const BufferAllocation& allocation = assignment->GetAllocation(index);
    EXPECT_EQ(allocation.index(), index);
    for (const auto& [value, offset_size] :
         // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
         assignment->assigned_buffers(allocation)) {
      EXPECT_EQ(assignment->GetAssignedAllocation(*value).index(), index);
    }
  }
  // The heap traces point at the new index of the allocation holding their
  // buffers.
  const BufferAssignmentProto proto = assignment->ToProto();
  EXPECT_GT(proto.heap_simulator_traces_size(), 1);
  for (const HeapSimulatorTrace& trace : proto.heap_simulator_traces()) {
    for (const HeapSimulatorTrace::Event& event : trace.events()) {
      const HloValue& value =
          assignment->dataflow_analysis().GetValue(event.buffer_id());
      EXPECT_EQ(assignment->GetAssignedAllocation(value).index(),
                trace.buffer_allocation_index());
    }
  }
}

// When no strategy fits all colors, each color keeps its own best assignment.
//  * Color 0 is the chain from OOMFallbackToDefault: FAST_MERGE (408 bytes)
//    exceeds its limit, and FAST_SPLIT (288 bytes) fits.
//  * Color 2 is a chain of more than 500 buffers of the same size, for which
//    FAST_SPLIT uses more memory than FAST_MERGE (800 bytes). Its expensive
//    pass handles 500 buffers, and the others are placed on top.
// Color 2 never fits, but the total memory usage over all colors is lowest
// with FAST_MERGE, where color 0 doesn't fit.
TEST_F(BufferAssignmentTest, OOMFallbackKeepsBestAssignmentPerColor) {
  auto with_space = [](Shape s, int64_t space) {
    s.mutable_layout()->set_memory_space(space);
    return s;
  };
  auto builder = HloComputation::Builder(TestName());
  std::vector<HloInstruction*> sequence;
  auto add = [&](std::unique_ptr<HloInstruction> instruction) {
    sequence.push_back(builder.AddInstruction(std::move(instruction)));
    return sequence.back();
  };
  HloInstruction* param = add(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {}), "p1"));
  HloInstruction* chain0 = param;
  for (int64_t size : {10, 20, 30, 40}) {
    chain0 = add(HloInstruction::CreateCustomCall(
        with_space(ShapeUtil::MakeShape(F32, {size}), 0), {chain0}, "dummy"));
  }
  HloInstruction* chain2 = param;
  for (int i = 0; i < 502; ++i) {
    chain2 = add(HloInstruction::CreateCustomCall(
        with_space(ShapeUtil::MakeShape(F32, {100}), 2), {chain2}, "dummy"));
  }
  add(HloInstruction::CreateCustomCall(
      with_space(ShapeUtil::MakeShape(F32, {1}), 0), {chain0, chain2},
      "dummy"));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  HloSchedule schedule(module.get());
  schedule.set_sequence(module->entry_computation(), sequence);
  CHECK_OK(module->set_schedule(schedule));

  // The strategies are FAST_MERGE, FAST_SPLIT, and the fallback, FAST_SPLIT.
  BufferAssigner::Options opts;
  opts.enable_fallback = true;
  opts.assignment_algorithm_for_computations_without_ordering =
      buffer_assignment::
          AssignmentAlgorithmForComputationsWithoutOrderingProto::FAST_MERGE;
  opts.buffer_assignment_algorithm =
      buffer_assignment::BufferAssignmentAlgorithmProto::FAST_MERGE;
  opts.fallback_algorithm =
      buffer_assignment::BufferAssignmentAlgorithmProto::FAST_SPLIT;
  constexpr int64_t kSafetyMargin = int64_t{5} << 29;
  opts.color_memory_limit = [](LogicalBuffer::Color color) -> int64_t {
    return kSafetyMargin + (color == 0 ? 300 : 100);
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<SequentialHloOrdering>(schedule),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  absl::flat_hash_map<LogicalBuffer::Color, int64_t> bytes_by_color;
  for (const BufferAllocation& allocation : assignment->Allocations()) {
    bytes_by_color[allocation.color()] += allocation.size();
  }
  // Color 0 keeps the FAST_SPLIT assignment, which fits, and color 2 gets its
  // FAST_MERGE assignment back. The parameter and the root (4 bytes each) are
  // the only allocations that are not temp allocations.
  EXPECT_EQ(bytes_by_color[0], 288);
  EXPECT_EQ(bytes_by_color[2], 800);
  EXPECT_EQ(assignment->temp_allocation_total_size(), 288 - 8 + 800);
}

MATCHER(IdEq, "") {
  auto* actual = std::get<0>(arg);
  auto* expected = std::get<1>(arg);
  if (actual == nullptr || expected == nullptr) {
    return actual == expected;
  }
  if (actual->id() == expected->id()) {
    return true;
  }
  *result_listener << "whose id is " << actual->id() << ", expected id "
                   << expected->id();
  return false;
}

TEST_F(BufferAssignmentTest, BasicToFromProto) {
  // paramscalar ------- (mul) -- (add) -- (sub)
  //                     /        /        /
  // param0[100] -------/        /        /
  //                            /        /
  // param1[100] --------------/--------/
  // Create HLO module.
  auto builder = HloComputation::Builder(TestName());
  auto paramscalar =
      builder.AddInstruction(HloInstruction::CreateParameter(0, r0f32_, "p"));
  auto broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(f32vec100_, paramscalar, {}));
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32vec100_, "p1"));
  auto param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, f32vec100_, "p2"));
  auto mul = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_, HloOpcode::kMultiply, broadcast, param0));
  auto add = builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec100_, HloOpcode::kAdd, mul, param1));
  builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_, HloOpcode::kSubtract, add, param1));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  // Run the buffer assignment.
  auto buffers_orig = RunBufferAssignment(module.get());

  // Dump the original buffer assignment into a proto and read it back.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BufferAssignment> buffers_from_proto,
                       ConvertToProtoAndBack(buffers_orig.get(), module.get()));

  EXPECT_EQ(buffers_from_proto->GetStats().parameter_allocation_bytes, 804);
  EXPECT_EQ(buffers_from_proto->GetStats().maybe_live_out_allocation_bytes,
            400);
  EXPECT_EQ(buffers_from_proto->GetStats().total_allocation_count, 4);
  EXPECT_EQ(buffers_from_proto->GetStats().total_allocation_bytes, 1204);

  // Compare the two buffer assignments and ensure that they are identical.
  const HloDataflowAnalysis& dataflow_orig = buffers_orig->dataflow_analysis();
  const HloDataflowAnalysis& dataflow_proto =
      buffers_from_proto->dataflow_analysis();

  // Ensure that both buffer assignments have equal number of allocations.
  EXPECT_EQ(buffers_orig->Allocations().size(),
            buffers_from_proto->Allocations().size());

  // Ensure that each logical buffer in each buffer assignment is assigned to
  // the same allocation.
  for (BufferValue::Id id = 0; id < dataflow_orig.values().size(); id++) {
    auto& orig_value = dataflow_orig.values().at(id);
    if (buffers_orig->HasAllocation(*orig_value)) {
      // If there was an allocation for a logical buffer in the original
      // assignment, then it should be there in the buffer assignment recreated
      // from a proto dump as well.
      auto& value_proto = dataflow_proto.GetUniqueValueAt(
          orig_value->instruction(), orig_value->index());
      EXPECT_TRUE(buffers_from_proto->HasAllocation(value_proto));
      EXPECT_EQ(orig_value->color(), value_proto.color());
      auto& alloc_orig = buffers_orig->GetAssignedAllocation(*orig_value);
      auto& alloc_from_proto =
          buffers_from_proto->GetAssignedAllocation(value_proto);
      EXPECT_EQ(alloc_orig.index(), alloc_from_proto.index());

      // Ensure peak buffers survived the round-trip.
      auto& peak_buffers_orig =
          buffers_orig->PeakMemoryLogicalBuffers(alloc_orig);
      auto& peak_buffers_from_proto =
          buffers_from_proto->PeakMemoryLogicalBuffers(alloc_from_proto);
      EXPECT_THAT(peak_buffers_from_proto,
                  Pointwise(IdEq(), peak_buffers_orig));
    }
  }
}

TEST_F(BufferAssignmentTest, PersistentAllocationToFromProto) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule PersistentAllocationToFromProto, is_scheduled=true
    ENTRY main {
      p0 = f32[4]{0} parameter(0)
      ROOT neg = f32[4]{0} negate(p0)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::unique_ptr<BufferAssignment> assignment =
      RunBufferAssignmentWithSequentialOrdering(module.get());
  const int64_t num_allocations = assignment->Allocations().size();
  const int64_t total_bytes = assignment->GetStats().total_allocation_bytes;
  AliasInfo alias_info;
  EXPECT_THAT(assignment->StatsString(&alias_info),
              HasSubstr("total fragmentation:         0B (0.00%)"));
  const BufferAssignmentProto base_proto = assignment->ToProto();
  ASSERT_OK_AND_ASSIGN(const int64_t base_peak, ComputePeakMemory(base_proto));
  const int64_t base_indefinite =
      ComputeIndefiniteAllocationsInBytes(base_proto, /*memory_color=*/0);

  ASSERT_OK_AND_ASSIGN(
      BufferAllocation * persistent,
      assignment->AddPersistentAllocation(/*size=*/4, {9, 8, 7, 6}));
  EXPECT_EQ(persistent->index(), num_allocations);
  EXPECT_EQ(persistent->color(), Layout::kDefaultMemorySpace);
  EXPECT_FALSE(persistent->is_reusable());
  EXPECT_FALSE(persistent->IsPreallocatedTempBuffer());
  EXPECT_EQ(assignment->GetStats().persistent_allocation_count, 1);
  EXPECT_EQ(assignment->GetStats().persistent_allocation_bytes, 4);
  EXPECT_EQ(assignment->GetStats().total_allocation_bytes, total_bytes + 4);
  // Persistent state buffers have no HLO LogicalBuffers and must not be
  // counted as heap fragmentation, while both peak and indefinite memory must
  // include them.
  EXPECT_THAT(assignment->StatsString(&alias_info),
              HasSubstr("total fragmentation:         0B (0.00%)"));
  const BufferAssignmentProto proto = assignment->ToProto();
  EXPECT_THAT(ComputePeakMemory(proto),
              absl_testing::IsOkAndHolds(base_peak + 4));
  EXPECT_EQ(ComputeIndefiniteAllocationsInBytes(proto, /*memory_color=*/0),
            base_indefinite + 4);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BufferAssignment> from_proto,
                       ConvertToProtoAndBack(assignment.get(), module.get()));
  ASSERT_EQ(from_proto->Allocations().size(), num_allocations + 1);
  const BufferAllocation& restored = from_proto->Allocations().back();
  EXPECT_TRUE(restored.is_persistent());
  EXPECT_THAT(restored.initial_data(), ElementsAre(9, 8, 7, 6));
  EXPECT_EQ(from_proto->GetStats().persistent_allocation_count, 1);
  EXPECT_EQ(from_proto->GetStats().persistent_allocation_bytes, 4);
  EXPECT_EQ(from_proto->GetStats().total_allocation_bytes, total_bytes + 4);
}

TEST_F(BufferAssignmentTest, PersistentAllocationRejectsInvalidArguments) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule PersistentAllocationRejectsInvalidArguments
    ENTRY main {
      ROOT p0 = f32[4]{0} parameter(0)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::unique_ptr<BufferAssignment> assignment =
      RunBufferAssignment(module.get());
  const int64_t num_allocations = assignment->Allocations().size();

  EXPECT_THAT(assignment->AddPersistentAllocation(/*size=*/0),
              absl_testing::StatusIs(
                  absl::StatusCode::kInternal,
                  HasSubstr("Persistent allocation size must be positive")));
  EXPECT_THAT(assignment->AddPersistentAllocation(/*size=*/-4),
              absl_testing::StatusIs(
                  absl::StatusCode::kInternal,
                  HasSubstr("Persistent allocation size must be positive")));
  EXPECT_THAT(assignment->AddPersistentAllocation(/*size=*/4, {1, 2}),
              absl_testing::StatusIs(absl::StatusCode::kInternal,
                                     HasSubstr("Initial data has 2 bytes")));
  EXPECT_EQ(assignment->Allocations().size(), num_allocations);
  EXPECT_EQ(assignment->GetStats().persistent_allocation_count, 0);
}

TEST_F(BufferAssignmentTest, FromProtoRejectsInvalidPersistentAllocation) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule FromProtoRejectsInvalidPersistentAllocation
    ENTRY main {
      p0 = f32[4]{0} parameter(0)
      ROOT neg = f32[4]{0} negate(p0)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::unique_ptr<BufferAssignment> assignment =
      RunBufferAssignment(module.get());
  ASSERT_OK_AND_ASSIGN(
      BufferAllocation * persistent,
      assignment->AddPersistentAllocation(/*size=*/4, {1, 2, 3, 4}));
  ASSERT_NE(persistent, nullptr);
  const BufferAssignmentProto valid_proto = assignment->ToProto();
  auto from_proto = [&](const BufferAssignmentProto& proto) {
    return BufferAssignment::FromProto(proto, module.get(), &BufferSizeBytes,
                                       &alias_info_);
  };

  {
    BufferAssignmentProto bad = valid_proto;
    bad.mutable_buffer_allocations(0)->set_initial_data("abcd");
    EXPECT_THAT(from_proto(bad),
                absl_testing::StatusIs(
                    absl::StatusCode::kInternal,
                    HasSubstr("Non-persistent allocation 0 must not have "
                              "initial_data")));
  }
  {
    BufferAssignmentProto bad = valid_proto;
    auto* alloc = bad.mutable_buffer_allocations()->Mutable(
        bad.buffer_allocations_size() - 1);
    alloc->set_size(0);
    alloc->clear_initial_data();
    EXPECT_THAT(
        from_proto(bad),
        absl_testing::StatusIs(absl::StatusCode::kInternal,
                               HasSubstr("size must be positive, got 0")));
  }
  {
    BufferAssignmentProto bad = valid_proto;
    bad.mutable_buffer_allocations()
        ->Mutable(bad.buffer_allocations_size() - 1)
        ->set_color(1);
    EXPECT_THAT(from_proto(bad),
                absl_testing::StatusIs(
                    absl::StatusCode::kInternal,
                    HasSubstr("Unsupported persistent allocation color 1")));
  }
  {
    BufferAssignmentProto bad = valid_proto;
    bad.mutable_buffer_allocations()
        ->Mutable(bad.buffer_allocations_size() - 1)
        ->set_initial_data("ab");
    EXPECT_THAT(from_proto(bad),
                absl_testing::StatusIs(absl::StatusCode::kInternal,
                                       HasSubstr("initial_data has 2 bytes")));
  }
  {
    BufferAssignmentProto bad = valid_proto;
    auto* assigned = bad.mutable_buffer_allocations()
                         ->Mutable(bad.buffer_allocations_size() - 1)
                         ->add_assigned();
    assigned->set_logical_buffer_id(bad.logical_buffers(0).id());
    assigned->set_offset(0);
    assigned->set_size(4);
    EXPECT_THAT(from_proto(bad),
                absl_testing::StatusIs(
                    absl::StatusCode::kInternal,
                    HasSubstr("must not have assigned logical buffers")));
  }
  {
    BufferAssignmentProto bad = valid_proto;
    bad.mutable_buffer_allocations()
        ->Mutable(bad.buffer_allocations_size() - 1)
        ->set_is_constant(true);
    EXPECT_THAT(
        from_proto(bad),
        absl_testing::StatusIs(absl::StatusCode::kInternal,
                               HasSubstr("incompatible allocation flags")));
  }
}

TEST_F(BufferAssignmentTest, AliasedParamCanBeReused) {
  // If an input buffer and output buffer aliases, the input buffer can be
  // reused for other intermediate results.
  //
  // param0[100] ----- (neg1) -- (neg2)
  //    |                           |
  //    + -------- Aliased ---------+

  const char* const hlo_text = R"(
HloModule test, input_output_alias={ {}: (0, {}, may-alias) }

ENTRY main {
  p0 = f32[100]{0} parameter(0)
  neg1 = f32[100]{0} negate(p0)
  ROOT neg2 = f32[100]{0} negate(neg1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  HloInstruction* param = FindInstruction(module.get(), "p0");
  HloInstruction* neg_1 = FindInstruction(module.get(), "neg1");
  HloInstruction* neg_2 = FindInstruction(module.get(), "neg2");

  auto buffers_orig = RunBufferAssignment(module.get());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BufferAssignment> buffers,
                       ConvertToProtoAndBack(buffers_orig.get(), module.get()));

  BufferAllocation param_buffer = GetAssignedInputAllocation(*buffers, param);
  BufferAllocation neg_1_buffer = GetAllocation(*buffers, neg_1, {});
  BufferAllocation neg_2_buffer = GetAllocation(*buffers, neg_2, {});

  // Everything use one buffer.
  EXPECT_EQ(param_buffer.index(), neg_1_buffer.index());
  EXPECT_EQ(neg_2_buffer.index(), neg_1_buffer.index());
}

TEST_F(BufferAssignmentTest, AliasedParamNotReusedForTempWhenDisabled) {
  // Verifies that when `allow_reusing_aliased_entry_params_for_temp` is false,
  // an entry parameter aliased with an output still shares its allocation with
  // that output, but intermediate temporary values (`neg1`, which consumes `p0`
  // directly, and `temp_p1` and `sum`, whose live ranges fall between `p0`'s
  // last use and `out`'s definition) cannot reuse the aliased parameter's
  // allocation.
  const char* const hlo_text = R"(
HloModule test, is_scheduled=true, input_output_alias={ {}: (0, {}, must-alias) }

ENTRY main {
  p0 = f32[100]{0} parameter(0)
  p1 = f32[100]{0} parameter(1)
  neg1 = f32[100]{0} negate(p0)
  temp_p1 = f32[100]{0} negate(p1), control-predecessors={neg1}
  sum = f32[100]{0} add(neg1, temp_p1)
  ROOT out = f32[100]{0} negate(sum)
}
)";

  for (bool use_sequential_ordering : {false, true}) {
    for (auto algo :
         {buffer_assignment::BufferAssignmentAlgorithmProto::DEFAULT,
          buffer_assignment::BufferAssignmentAlgorithmProto::FAST_MERGE}) {
      ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
      HloInstruction* p0 = FindInstruction(module.get(), "p0");
      HloInstruction* neg1 = FindInstruction(module.get(), "neg1");
      HloInstruction* temp_p1 = FindInstruction(module.get(), "temp_p1");
      HloInstruction* sum = FindInstruction(module.get(), "sum");
      HloInstruction* out = FindInstruction(module.get(), "out");

      BufferAssigner::Options opts;
      opts.allocate_buffers_for_constants = true;
      opts.allow_reusing_aliased_entry_params_for_temp = false;
      opts.buffer_assignment_algorithm = algo;
      opts.assignment_algorithm_for_computations_without_ordering =
          algo == buffer_assignment::BufferAssignmentAlgorithmProto::FAST_MERGE
              ? buffer_assignment::
                    AssignmentAlgorithmForComputationsWithoutOrderingProto::
                        FAST_MERGE
              : buffer_assignment::
                    AssignmentAlgorithmForComputationsWithoutOrderingProto::
                        SPATIAL;

      std::unique_ptr<HloOrdering> ordering =
          use_sequential_ordering
              ? std::unique_ptr<HloOrdering>(
                    std::make_unique<SequentialHloOrdering>(module->schedule()))
              : std::unique_ptr<HloOrdering>(
                    std::make_unique<DependencyHloOrdering>(module.get()));
      ASSERT_OK_AND_ASSIGN(
          std::unique_ptr<BufferAssignment> buffers,
          BufferAssigner::Run(
              module.get(), std::move(ordering), &BufferSizeBytes, &alias_info_,
              [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

      BufferAllocation p0_buffer = GetAssignedInputAllocation(*buffers, p0);
      BufferAllocation neg1_buffer = GetAllocation(*buffers, neg1, {});
      BufferAllocation temp_p1_buffer = GetAllocation(*buffers, temp_p1, {});
      BufferAllocation sum_buffer = GetAllocation(*buffers, sum, {});
      BufferAllocation out_buffer = GetAllocation(*buffers, out, {});

      // The aliased parameter `p0` and root output `out` must still share the
      // donated input/output allocation, while all intermediate temporary
      // buffers (`neg1`, `temp_p1`, `sum`) must be assigned to separate
      // temporary allocations instead of reusing `p0_buffer`.
      EXPECT_EQ(p0_buffer.index(), out_buffer.index());
      EXPECT_NE(p0_buffer.index(), neg1_buffer.index());
      EXPECT_NE(p0_buffer.index(), temp_p1_buffer.index());
      EXPECT_NE(p0_buffer.index(), sum_buffer.index());
      EXPECT_EQ(buffers->assigned_buffers(p0_buffer).size(), 2);
      EXPECT_TRUE(neg1_buffer.IsPreallocatedTempBuffer());
    }
  }
}

TEST_F(BufferAssignmentTest,
       IntermediateValueWithMultiplePositionsCanBeReused) {
  // Verifies that an intermediate value with multiple positions (e.g. passed
  // into a while loop via a tuple as well as a subsequent elementwise
  // instruction) can share its buffer with the subsequent instruction even when
  // its end_position recorded in HloLiveRange points to a secondary position
  // inside the loop.
  const char* const hlo_text = R"(
HloModule test, is_scheduled=true

while_cond {
  param = (s32[], f32[100]) parameter(0)
  i = s32[] get-tuple-element(param), index=0
  five = s32[] constant(5)
  ROOT cmp = pred[] compare(i, five), direction=LT
}

while_body {
  param = (s32[], f32[100]) parameter(0)
  i = s32[] get-tuple-element(param), index=0
  val = f32[100] get-tuple-element(param), index=1
  one = s32[] constant(1)
  i_next = s32[] add(i, one)
  ROOT tuple = (s32[], f32[100]) tuple(i_next, val)
}

ENTRY main {
  p0 = f32[100]{0} parameter(0)
  x_intermediate = f32[100]{0} negate(p0)
  zero = s32[] constant(0)
  init_tuple = (s32[], f32[100]) tuple(zero, x_intermediate)
  loop = (s32[], f32[100]) while(init_tuple), condition=while_cond, body=while_body
  s = f32[100] get-tuple-element(loop), index=1
  abs = f32[100] abs(s)
  x_final = f32[100] add(x_intermediate, abs)
  ROOT res = (f32[100], f32[100]) tuple(x_final, abs)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  HloInstruction* x_intermediate =
      FindInstruction(module.get(), "x_intermediate");
  HloInstruction* x_final = FindInstruction(module.get(), "x_final");

  auto buffers = RunBufferAssignmentWithSequentialOrdering(module.get());
  BufferAllocation x_inter_buffer = GetAllocation(*buffers, x_intermediate, {});
  BufferAllocation x_final_buffer = GetAllocation(*buffers, x_final, {});

  EXPECT_EQ(x_inter_buffer.index(), x_final_buffer.index());
}

TEST_F(BufferAssignmentTest, ValueAlsoReadThroughBitcastIsNotReusedForOutput) {
  // The fusion reads the value defined by `x` twice: elementwise through `x`,
  // and in reversed order through `view`, a bitcast of `x`. The fusion's result
  // must not be placed in the buffer of `x`: the fusion would overwrite
  // elements that it still has to read.
  const char* const hlo_text = R"(
HloModule test, is_scheduled=true

fused_computation {
  p0 = s32[8]{0} parameter(0)
  p1 = s32[1,8]{1,0} parameter(1)
  reverse = s32[1,8]{1,0} reverse(p1), dimensions={1}
  bitcast = s32[8]{0} bitcast(reverse)
  ROOT add = s32[8]{0} add(p0, bitcast)
}

ENTRY main {
  a = s32[8]{0} parameter(0)
  x = s32[8]{0} negate(a)
  view = s32[1,8]{1,0} bitcast(x)
  ROOT out = s32[8]{0} fusion(x, view), kind=kLoop, calls=fused_computation
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  HloInstruction* x = FindInstruction(module.get(), "x");
  HloInstruction* out = FindInstruction(module.get(), "out");

  auto buffers = RunBufferAssignmentWithSequentialOrdering(module.get());
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice x_slice,
                       buffers->GetUniqueSlice(x, {}));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice out_slice,
                       buffers->GetUniqueSlice(out, {}));
  EXPECT_FALSE(x_slice.OverlapsWith(out_slice));
}

TEST_F(BufferAssignmentTest,
       ValueReadElementwiseOnlyThroughBitcastIsNotReusedForOutput) {
  // Like ValueAlsoReadThroughBitcastIsNotReusedForOutput, but mirrored: `view`
  // is read elementwise and has the shape of the result, and `x` itself is read
  // in reversed order.
  const char* const hlo_text = R"(
HloModule test, is_scheduled=true

fused_computation {
  p0 = s32[1,8]{1,0} parameter(0)
  p1 = s32[8]{0} parameter(1)
  reverse = s32[8]{0} reverse(p1), dimensions={0}
  bitcast = s32[1,8]{1,0} bitcast(reverse)
  ROOT add = s32[1,8]{1,0} add(p0, bitcast)
}

ENTRY main {
  a = s32[8]{0} parameter(0)
  x = s32[8]{0} negate(a)
  view = s32[1,8]{1,0} bitcast(x)
  ROOT out = s32[1,8]{1,0} fusion(view, x), kind=kLoop, calls=fused_computation
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  HloInstruction* x = FindInstruction(module.get(), "x");
  HloInstruction* out = FindInstruction(module.get(), "out");

  auto buffers = RunBufferAssignmentWithSequentialOrdering(module.get());
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice x_slice,
                       buffers->GetUniqueSlice(x, {}));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice out_slice,
                       buffers->GetUniqueSlice(out, {}));
  EXPECT_FALSE(x_slice.OverlapsWith(out_slice));
}

TEST_F(BufferAssignmentTest, ValueReadTwiceThroughTupleIsNotReusedForOutput) {
  // The fusion reads the value defined by `x` through two get-tuple-elements of
  // the same shape, so it is not a user of `x` itself. It reads `gte0`
  // elementwise and `gte1` in reversed order.
  const char* const hlo_text = R"(
HloModule test, is_scheduled=true

fused_computation {
  p0 = s32[8]{0} parameter(0)
  p1 = s32[8]{0} parameter(1)
  reverse = s32[8]{0} reverse(p1), dimensions={0}
  ROOT add = s32[8]{0} add(p0, reverse)
}

ENTRY main {
  a = s32[8]{0} parameter(0)
  x = s32[8]{0} negate(a)
  tuple = (s32[8]{0}, s32[8]{0}) tuple(x, x)
  gte0 = s32[8]{0} get-tuple-element(tuple), index=0
  gte1 = s32[8]{0} get-tuple-element(tuple), index=1
  ROOT out = s32[8]{0} fusion(gte0, gte1), kind=kLoop, calls=fused_computation
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  HloInstruction* x = FindInstruction(module.get(), "x");
  HloInstruction* out = FindInstruction(module.get(), "out");

  auto buffers = RunBufferAssignmentWithSequentialOrdering(module.get());
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice x_slice,
                       buffers->GetUniqueSlice(x, {}));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice out_slice,
                       buffers->GetUniqueSlice(out, {}));
  EXPECT_FALSE(x_slice.OverlapsWith(out_slice));
}

TEST_F(BufferAssignmentTest, ValueReadElementwiseTwiceThroughTupleIsReused) {
  // Like ValueReadTwiceThroughTupleIsNotReusedForOutput, but the fusion reads
  // both get-tuple-elements elementwise, so its result can be placed in the
  // buffer of `x`.
  const char* const hlo_text = R"(
HloModule test, is_scheduled=true

fused_computation {
  p0 = s32[8]{0} parameter(0)
  p1 = s32[8]{0} parameter(1)
  ROOT add = s32[8]{0} add(p0, p1)
}

ENTRY main {
  a = s32[8]{0} parameter(0)
  x = s32[8]{0} negate(a)
  tuple = (s32[8]{0}, s32[8]{0}) tuple(x, x)
  gte0 = s32[8]{0} get-tuple-element(tuple), index=0
  gte1 = s32[8]{0} get-tuple-element(tuple), index=1
  ROOT out = s32[8]{0} fusion(gte0, gte1), kind=kLoop, calls=fused_computation
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  HloInstruction* x = FindInstruction(module.get(), "x");
  HloInstruction* out = FindInstruction(module.get(), "out");

  auto buffers = RunBufferAssignmentWithSequentialOrdering(module.get());
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice x_slice,
                       buffers->GetUniqueSlice(x, {}));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice out_slice,
                       buffers->GetUniqueSlice(out, {}));
  EXPECT_EQ(x_slice, out_slice);
}

TEST_F(BufferAssignmentTest, ValueAlsoReadThroughBitcastIsNotReusedForTemp) {
  // Like ValueAlsoReadThroughBitcastIsNotReusedForOutput, but the fusion's
  // result is a temporary, so both buffers are placed by the heap simulator.
  const char* const hlo_text = R"(
HloModule test, is_scheduled=true

fused_computation {
  p0 = s32[8]{0} parameter(0)
  p1 = s32[1,8]{1,0} parameter(1)
  reverse = s32[1,8]{1,0} reverse(p1), dimensions={1}
  bitcast = s32[8]{0} bitcast(reverse)
  ROOT add = s32[8]{0} add(p0, bitcast)
}

ENTRY main {
  a = s32[8]{0} parameter(0)
  x = s32[8]{0} negate(a)
  view = s32[1,8]{1,0} bitcast(x)
  temp = s32[8]{0} fusion(x, view), kind=kLoop, calls=fused_computation
  ROOT out = s32[4]{0} slice(temp), slice={[0:8:2]}
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  HloInstruction* x = FindInstruction(module.get(), "x");
  HloInstruction* temp = FindInstruction(module.get(), "temp");

  auto buffers = RunBufferAssignmentWithSequentialOrdering(module.get());
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice x_slice,
                       buffers->GetUniqueSlice(x, {}));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice temp_slice,
                       buffers->GetUniqueSlice(temp, {}));
  EXPECT_FALSE(x_slice.OverlapsWith(temp_slice));
}

TEST_F(BufferAssignmentTest, ValuePassedTwiceAsOperandIsNotReusedForOutput) {
  // The fusion reads `x` through two distinct operand slots of the same shape:
  // `p0` is read elementwise, while `p1` is read in reversed order.
  const char* const hlo_text = R"(
HloModule test, is_scheduled=true

fused_computation {
  p0 = s32[8]{0} parameter(0)
  p1 = s32[8]{0} parameter(1)
  reverse = s32[8]{0} reverse(p1), dimensions={0}
  ROOT add = s32[8]{0} add(p0, reverse)
}

ENTRY main {
  a = s32[8]{0} parameter(0)
  x = s32[8]{0} negate(a)
  ROOT out = s32[8]{0} fusion(x, x), kind=kLoop, calls=fused_computation
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  HloInstruction* x = FindInstruction(module.get(), "x");
  HloInstruction* out = FindInstruction(module.get(), "out");

  auto buffers = RunBufferAssignmentWithSequentialOrdering(module.get());
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice x_slice,
                       buffers->GetUniqueSlice(x, {}));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice out_slice,
                       buffers->GetUniqueSlice(out, {}));
  EXPECT_FALSE(x_slice.OverlapsWith(out_slice));
}

TEST_F(BufferAssignmentTest, CanUseAllocationDoesNotMixInputOutputColors) {
  // Even when a backend allows S(0) temps to be assigned to S(1) temp
  // allocations, input/output allocations must match raw colors. They are
  // caller-provided or live-out storage, so buffer assignment cannot strengthen
  // their runtime allocation requirements after the fact.
  //
  // p0 S(1) -X- (neg1 S(0)) -- (neg2 S(1))
  //    |                                   |
  //    + -------------- Aliased -----------+

  const char* const hlo_text = R"(
HloModule test, input_output_alias={ {}: (0, {}, may-alias) }

ENTRY main {
  p0 = f32[100]{0:S(1)} parameter(0)
  neg1 = f32[100]{0} negate(p0)
  ROOT neg2 = f32[100]{0:S(1)} negate(neg1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));

  std::unique_ptr<BufferAssignment> buffers =
      RunBufferAssignment(module.get(), /*alignment=*/1,
                          BufferAssigner::AllowCrossColorReuse(0, 1));

  HloInstruction* param = FindInstruction(module.get(), "p0");
  HloInstruction* neg_1 = FindInstruction(module.get(), "neg1");
  HloInstruction* neg_2 = FindInstruction(module.get(), "neg2");

  BufferAllocation param_buffer = GetAssignedInputAllocation(*buffers, param);
  BufferAllocation neg_1_buffer = GetAllocation(*buffers, neg_1, {});
  BufferAllocation neg_2_buffer = GetAllocation(*buffers, neg_2, {});

  EXPECT_TRUE(param_buffer.is_entry_computation_parameter());
  EXPECT_TRUE(param_buffer.is_parameter_aliased_with_output());
  EXPECT_EQ(param_buffer.color(), 1);
  EXPECT_EQ(buffers->dataflow_analysis().GetUniqueValueAt(neg_1, {}).color(),
            0);

  EXPECT_NE(param_buffer.index(), neg_1_buffer.index());
  EXPECT_EQ(param_buffer.index(), neg_2_buffer.index());
}

TEST_F(BufferAssignmentTest,
       TempBufferColorMergesDefaultAndTargetColorTempAllocations) {
  const char* const hlo_text = R"(
    HloModule test, is_scheduled=true

    ENTRY main {
      p0 = f32[100]{0} parameter(0)
      p1 = f32[200]{0} parameter(1)
      temp_s7 = f32[100]{0:S(7)} negate(p0)
      use_s7 = f32[10]{0} slice(temp_s7), slice={[0:10]}
      temp_s0 = f32[200]{0} negate(p1)
      use_s0 = f32[10]{0} slice(temp_s0), slice={[0:10]}
      ROOT out = (f32[10]{0}, f32[10]{0}) tuple(use_s7, use_s0)
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));

  constexpr int64_t kAlignment = 1;
  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.temp_buffer_color = Layout::kCollectiveMemorySpace;
  opts.can_use_allocation = BufferAssigner::AllowCrossColorReuse(
      Layout::kDefaultMemorySpace, Layout::kCollectiveMemorySpace);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          /*color_alignment=*/[](LogicalBuffer::Color) { return kAlignment; },
          std::move(opts)));

  HloInstruction* temp_s7 = FindInstruction(module.get(), "temp_s7");
  HloInstruction* temp_s0 = FindInstruction(module.get(), "temp_s0");

  const BufferAllocation& temp_s7_alloc = GetAllocation(*buffers, temp_s7, {});
  const BufferAllocation& temp_s0_alloc = GetAllocation(*buffers, temp_s0, {});

  EXPECT_TRUE(temp_s7_alloc.IsPreallocatedTempBuffer());
  EXPECT_TRUE(temp_s0_alloc.IsPreallocatedTempBuffer());
  EXPECT_EQ(temp_s7_alloc.color(), Layout::kCollectiveMemorySpace);
  EXPECT_EQ(temp_s0_alloc.color(), Layout::kCollectiveMemorySpace);
  EXPECT_EQ(temp_s7_alloc.index(), temp_s0_alloc.index());
  EXPECT_EQ(temp_s7_alloc.size(),
            BufferSizeBytes(
                buffers->dataflow_analysis().GetUniqueValueAt(temp_s0, {})));
}

TEST_F(BufferAssignmentTest,
       TempBufferColorRecolorsSingleDefaultTempAllocation) {
  const char* const hlo_text = R"(
HloModule test

ENTRY main {
  p0 = f32[3]{0} parameter(0)
  a = f32[3]{0} negate(p0)
  ROOT out = f32[1]{0} slice(a), slice={[0:1]}
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.temp_buffer_color = Layout::kCollectiveMemorySpace;
  // Non-sequential ordering skips heap simulation, so `a` gets its own S(0)
  // temp allocation. It is the only temp allocation, so CombineTempAllocations
  // never merges anything into it and must still recolor it.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info_,
          /*color_alignment=*/[](LogicalBuffer::Color) { return 1; },
          std::move(opts)));

  HloInstruction* a = FindInstruction(module.get(), "a");
  const BufferAllocation& a_alloc = GetAllocation(*buffers, a, {});

  EXPECT_TRUE(a_alloc.IsPreallocatedTempBuffer());
  EXPECT_EQ(a_alloc.color(), Layout::kCollectiveMemorySpace);
  int64_t num_temp_allocations = absl::c_count_if(
      buffers->Allocations(), [](const BufferAllocation& allocation) {
        return allocation.IsPreallocatedTempBuffer();
      });
  EXPECT_EQ(num_temp_allocations, 1);
}

TEST_F(BufferAssignmentTest,
       TempBufferColorAlignsMergedDefaultTempAllocationsToTargetColor) {
  const char* const hlo_text = R"(
HloModule test

ENTRY main {
  p0 = f32[3]{0} parameter(0)
  a = f32[3]{0} negate(p0)
  b = f32[3]{0} exponential(p0)
  sum = f32[3]{0} add(a, b)
  ROOT out = f32[1]{0} slice(sum), slice={[0:1]}
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.temp_buffer_color = Layout::kCollectiveMemorySpace;
  // Non-sequential ordering assigns `a` (12B) and `b` (12B) to separate S(0)
  // temp allocations that CombineTempAllocations recolors to
  // kCollectiveMemorySpace and merges end-to-end using kCollectiveMemorySpace
  // alignment.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color color) -> int64_t {
            return color == Layout::kCollectiveMemorySpace ? 64 : 1;
          },
          std::move(opts)));

  HloInstruction* a = FindInstruction(module.get(), "a");
  HloInstruction* b = FindInstruction(module.get(), "b");
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice a_slice,
                       buffers->GetUniqueSlice(a, {}));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice b_slice,
                       buffers->GetUniqueSlice(b, {}));

  EXPECT_EQ(a_slice.allocation()->index(), b_slice.allocation()->index());
  EXPECT_EQ(a_slice.allocation()->color(), Layout::kCollectiveMemorySpace);
  EXPECT_EQ(a_slice.offset() % 64, 0);
  EXPECT_EQ(b_slice.offset() % 64, 0);
}

TEST_F(BufferAssignmentTest,
       TempBufferColorAlignsSequentialDefaultTempAllocationsToTargetColor) {
  const char* const hlo_text = R"(
HloModule test, is_scheduled=true

ENTRY main {
  p0 = f32[3]{0} parameter(0)
  a = f32[3]{0} negate(p0)
  b = f32[3]{0} exponential(p0)
  sum = f32[3]{0} add(a, b)
  ROOT out = f32[1]{0} slice(sum), slice={[0:1]}
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.temp_buffer_color = Layout::kCollectiveMemorySpace;
  // Sequential ordering packs `a` (12B) and `b` (12B) into a single
  // HeapSimulator allocation using `temp_buffer_color` (kCollectiveMemorySpace)
  // alignment.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color color) -> int64_t {
            return color == Layout::kCollectiveMemorySpace ? 64 : 1;
          },
          std::move(opts)));

  HloInstruction* a = FindInstruction(module.get(), "a");
  HloInstruction* b = FindInstruction(module.get(), "b");
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice a_slice,
                       buffers->GetUniqueSlice(a, {}));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice b_slice,
                       buffers->GetUniqueSlice(b, {}));

  EXPECT_EQ(a_slice.allocation()->index(), b_slice.allocation()->index());
  EXPECT_EQ(a_slice.allocation()->color(), Layout::kCollectiveMemorySpace);
  EXPECT_NE(a_slice.offset(), b_slice.offset());
  EXPECT_EQ(a_slice.offset() % 64, 0);
  EXPECT_EQ(b_slice.offset() % 64, 0);
}

TEST_F(BufferAssignmentTest, CanUseAllocationReusesCrossColorTempAllocation) {
  // AllowCrossColorReuse enables directional temp reuse: an S(0) temp may be
  // placed in already-free space inside an S(1) temp allocation, while keeping
  // its raw HLO color and without increasing the S(1) allocation size.

  const char* const hlo_text = R"(
HloModule test

add_s {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY main {
  p0 = f32[2048]{0} parameter(0)
  p1 = f32[1024]{0} parameter(1)
  neg0 = f32[2048]{0:S(1)} negate(p0)
  zero = f32[] constant(0)
  r1 = f32[] reduce(neg0, zero), dimensions={0}, to_apply=add_s
  neg1 = f32[1024]{0} negate(p1)
  r0 = f32[] reduce(neg1, zero), dimensions={0}, to_apply=add_s
  ROOT out = f32[] add(r1, r0)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));

  HloInstruction* p0 = FindInstruction(module.get(), "p0");
  HloInstruction* p1 = FindInstruction(module.get(), "p1");
  HloInstruction* neg0 = FindInstruction(module.get(), "neg0");
  HloInstruction* zero = FindInstruction(module.get(), "zero");
  HloInstruction* r1 = FindInstruction(module.get(), "r1");
  HloInstruction* neg1 = FindInstruction(module.get(), "neg1");
  HloInstruction* r0 = FindInstruction(module.get(), "r0");
  HloInstruction* out = FindInstruction(module.get(), "out");

  std::vector<HloInstruction*> sequence = {p0, p1,   neg0, zero,
                                           r1, neg1, r0,   out};
  auto assignment = RunBufferAssignmentWithInstructionSequence(
      module.get(), sequence, /*alignment=*/1,
      BufferAssigner::AllowCrossColorReuse(0, 1));

  const HloValue& neg0_value =
      assignment->dataflow_analysis().GetUniqueValueAt(neg0, {});
  const HloValue& neg1_value =
      assignment->dataflow_analysis().GetUniqueValueAt(neg1, {});
  const BufferAllocation& neg0_allocation =
      GetAllocation(*assignment, neg0, {});
  const BufferAllocation& neg1_allocation =
      GetAllocation(*assignment, neg1, {});

  // The S(0) buffer is placed inside the S(1) allocation, which keeps its S(1)
  // color and is not grown to make room.
  EXPECT_EQ(neg0_value.color(), 1);
  EXPECT_EQ(neg1_value.color(), 0);
  EXPECT_EQ(neg0_allocation.index(), neg1_allocation.index());
  EXPECT_EQ(neg0_allocation.color(), 1);
  EXPECT_TRUE(neg0_allocation.IsPreallocatedTempBuffer());
  EXPECT_EQ(neg0_allocation.size(), BufferSizeBytes(neg0_value));
  EXPECT_TRUE(
      assignment->assigned_buffers(neg0_allocation).contains(&neg1_value));

  // The S(0) buffer is reported as a cross-color reuse on the S(1) allocation
  // (informational only); the allocation's own S(1) buffer is not.
  EXPECT_THAT(assignment->CrossColorBuffers(neg0_allocation),
              ::testing::Contains(&neg1_value));
  EXPECT_THAT(assignment->CrossColorBuffers(neg0_allocation),
              ::testing::Not(::testing::Contains(&neg0_value)));
}

TEST_F(BufferAssignmentTest, CrossColorReuseDoesNotPartiallyOverlapOperand) {
  // Operand/user buffer sharing is only safe when the user is assigned the
  // operand's exact chunk. Cross-color best-fit placement cannot use that
  // exception because it may choose a different offset.
  const char* const hlo_text = R"(
HloModule test

add_s {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY main {
  p_d = f32[2048]{0} parameter(0)
  p_a = f32[1024]{0} parameter(1)
  p_k = f32[256]{0} parameter(2)
  d = f32[2048]{0:S(1)} negate(p_d)
  zero = f32[] constant(0)
  d_sum = f32[] reduce(d, zero), dimensions={0}, to_apply=add_s
  a = f32[1024]{0} negate(p_a)
  b = f32[1024]{0} abs(a)
  k = f32[256]{0:S(1)} negate(p_k)
  k_sum = f32[] reduce(k, zero), dimensions={0}, to_apply=add_s
  b_sum = f32[] reduce(b, zero), dimensions={0}, to_apply=add_s
  partial = f32[] add(d_sum, k_sum)
  ROOT out = f32[] add(partial, b_sum)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));

  HloInstruction* p_d = FindInstruction(module.get(), "p_d");
  HloInstruction* p_a = FindInstruction(module.get(), "p_a");
  HloInstruction* p_k = FindInstruction(module.get(), "p_k");
  HloInstruction* d = FindInstruction(module.get(), "d");
  HloInstruction* zero = FindInstruction(module.get(), "zero");
  HloInstruction* d_sum = FindInstruction(module.get(), "d_sum");
  HloInstruction* a = FindInstruction(module.get(), "a");
  HloInstruction* b = FindInstruction(module.get(), "b");
  HloInstruction* k = FindInstruction(module.get(), "k");
  HloInstruction* k_sum = FindInstruction(module.get(), "k_sum");
  HloInstruction* b_sum = FindInstruction(module.get(), "b_sum");
  HloInstruction* partial = FindInstruction(module.get(), "partial");
  HloInstruction* out = FindInstruction(module.get(), "out");

  std::vector<HloInstruction*> sequence = {
      p_d, p_a, p_k, d, zero, d_sum, a, b, k, k_sum, b_sum, partial, out};
  auto assignment = RunBufferAssignmentWithInstructionSequence(
      module.get(), sequence, /*alignment=*/1,
      BufferAssigner::AllowCrossColorReuse(0, 1),
      buffer_assignment::BufferAssignmentAlgorithmProto::TEMPORAL);

  const HloValue& d_value =
      assignment->dataflow_analysis().GetUniqueValueAt(d, {});
  const HloValue& k_value =
      assignment->dataflow_analysis().GetUniqueValueAt(k, {});
  const HloValue& a_value =
      assignment->dataflow_analysis().GetUniqueValueAt(a, {});
  const HloValue& b_value =
      assignment->dataflow_analysis().GetUniqueValueAt(b, {});
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice d_slice,
                       assignment->GetUniqueSlice(d, {}));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice k_slice,
                       assignment->GetUniqueSlice(k, {}));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice a_slice,
                       assignment->GetUniqueSlice(a, {}));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice b_slice,
                       assignment->GetUniqueSlice(b, {}));

  EXPECT_EQ(d_value.shape().layout().memory_space(), 1);
  EXPECT_EQ(k_value.shape().layout().memory_space(), 1);
  EXPECT_EQ(a_value.shape().layout().memory_space(), 0);
  EXPECT_EQ(b_value.shape().layout().memory_space(), 0);
  EXPECT_EQ(d_slice.index(), k_slice.index());
  EXPECT_EQ(d_slice.index(), a_slice.index());
  EXPECT_EQ(d_slice.index(), b_slice.index());
  EXPECT_EQ(d_slice.allocation()->color(), 1);
  EXPECT_EQ(d_slice.allocation()->size(), 8192);
  EXPECT_EQ(d_slice.offset(), 0);
  EXPECT_EQ(k_slice.offset(), 0);
  EXPECT_EQ(a_slice.offset(), 0);
  EXPECT_EQ(b_slice.offset(), 4096);
  EXPECT_EQ(a_slice.size(), 4096);
  EXPECT_EQ(b_slice.size(), 4096);
  EXPECT_FALSE(a_slice.OverlapsWith(b_slice));
  EXPECT_THAT(assignment->CrossColorBuffers(*d_slice.allocation()),
              ::testing::Contains(&a_value));
  EXPECT_THAT(assignment->CrossColorBuffers(*d_slice.allocation()),
              ::testing::Contains(&b_value));
}

TEST_F(BufferAssignmentTest,
       CanUseAllocationDoesNotGrowCrossColorTempAllocation) {
  // Cross-color reuse is opportunistic. If an S(0) temp does not fit in the
  // existing S(1) allocation, it remains in an S(0) allocation instead of
  // increasing the S(1) allocation size.

  const char* const hlo_text = R"(
HloModule test

add_s {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY main {
  p0 = f32[1024]{0} parameter(0)
  p1 = f32[2048]{0} parameter(1)
  neg0 = f32[1024]{0:S(1)} negate(p0)
  zero = f32[] constant(0)
  r1 = f32[] reduce(neg0, zero), dimensions={0}, to_apply=add_s
  neg1 = f32[2048]{0} negate(p1)
  r0 = f32[] reduce(neg1, zero), dimensions={0}, to_apply=add_s
  ROOT out = f32[] add(r1, r0)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));

  HloInstruction* p0 = FindInstruction(module.get(), "p0");
  HloInstruction* p1 = FindInstruction(module.get(), "p1");
  HloInstruction* neg0 = FindInstruction(module.get(), "neg0");
  HloInstruction* zero = FindInstruction(module.get(), "zero");
  HloInstruction* r1 = FindInstruction(module.get(), "r1");
  HloInstruction* neg1 = FindInstruction(module.get(), "neg1");
  HloInstruction* r0 = FindInstruction(module.get(), "r0");
  HloInstruction* out = FindInstruction(module.get(), "out");

  std::vector<HloInstruction*> sequence = {p0, p1,   neg0, zero,
                                           r1, neg1, r0,   out};
  auto assignment = RunBufferAssignmentWithInstructionSequence(
      module.get(), sequence, /*alignment=*/1,
      BufferAssigner::AllowCrossColorReuse(0, 1));

  const HloValue& neg0_value =
      assignment->dataflow_analysis().GetUniqueValueAt(neg0, {});
  const BufferAllocation& neg0_allocation =
      GetAllocation(*assignment, neg0, {});
  const BufferAllocation& neg1_allocation =
      GetAllocation(*assignment, neg1, {});

  EXPECT_NE(neg0_allocation.index(), neg1_allocation.index());
  EXPECT_EQ(neg0_allocation.color(), 1);
  EXPECT_EQ(neg0_allocation.size(), BufferSizeBytes(neg0_value));
  EXPECT_EQ(neg1_allocation.color(), 0);
}

TEST_F(BufferAssignmentTest, AddCannotReuse) {
  // Pass in a special rule to indicate that "add" cannot be live out.
  //
  // paramscalar ------- (mul) -- (add) -- (sub)
  //                     /        /        /
  // param0[100] -------/        /        /
  //                            /        /
  // param1[100] --------------/--------/
  auto builder = HloComputation::Builder(TestName());
  auto paramscalar =
      builder.AddInstruction(HloInstruction::CreateParameter(0, r0f32_, "p"));
  auto broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(f32vec100_, paramscalar, {}));
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32vec100_, "p1"));
  auto param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, f32vec100_, "p2"));
  auto mul = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_, HloOpcode::kMultiply, broadcast, param0));
  auto add = builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec100_, HloOpcode::kAdd, mul, param1));
  auto sub = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_, HloOpcode::kSubtract, add, param1));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  auto buffers_orig = RunBufferAssignmentNoBuffersReuseForAdd(module.get());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BufferAssignment> buffers,
                       ConvertToProtoAndBack(buffers_orig.get(), module.get()));

  // Distinct input buffers were assigned for parameters.
  BufferAllocation paramscalar_buffer =
      GetAssignedInputAllocation(*buffers, paramscalar);
  BufferAllocation param0_buffer = GetAssignedInputAllocation(*buffers, param0);
  BufferAllocation param1_buffer = GetAssignedInputAllocation(*buffers, param1);
  EXPECT_NE(paramscalar_buffer.index(), param0_buffer.index());
  EXPECT_NE(paramscalar_buffer.index(), param1_buffer.index());
  EXPECT_NE(param0_buffer.index(), param1_buffer.index());

  // The mul node has a valid buffer assigned, doesn't share with input.
  const BufferAllocation& sub_buffer = GetTopLevelAllocation(*buffers, sub);
  EXPECT_NE(sub_buffer.index(), param0_buffer.index());

  // The add node cannot reuse the mul node's buffer since we told buffer
  // assignment so.
  const BufferAllocation& add_buffer = GetTopLevelAllocation(*buffers, add);
  EXPECT_NE(add_buffer.index(), sub_buffer.index());

  // The sub node has a valid output buffer assigned.
  GetAssignedOutputAllocation(*buffers, sub);
}

TEST_F(BufferAssignmentTest, BasicUniquelyColored) {
  // paramscalar ------- (mul) -- (add) -- (sub)
  //                     /        /        /
  // param0[100] -------/        /        /
  //                            /        /
  // param1[100] --------------/--------/
  // The output of each op is colored with a different color, so we can not
  // share anything.
  auto builder = HloComputation::Builder(TestName());
  auto paramscalar =
      builder.AddInstruction(HloInstruction::CreateParameter(0, r0f32_, "p"));
  auto broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(f32vec100_, paramscalar, {}));
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32vec100_, "p1"));
  auto param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, f32vec100_, "p2"));
  auto mul = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_, HloOpcode::kMultiply, broadcast, param0));
  auto add = builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec100_, HloOpcode::kAdd, mul, param1));
  auto sub = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_, HloOpcode::kSubtract, add, param1));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  absl::flat_hash_map<const HloInstruction*, int> color_map;
  auto colorer = [&](HloAliasAnalysis* alias_analysis, const HloOrdering&) {
    int color = 0;
    for (HloValue::Id id = 0;
         id < alias_analysis->dataflow_analysis().values().size(); id++) {
      auto& value = alias_analysis->dataflow_analysis().GetValue(id);
      color_map[value.defining_instruction()] = color;
      value.set_color(BufferValue::Color(color++));
    }
    return absl::OkStatus();
  };

  auto buffers = RunColoredBufferAssignment(module.get(), colorer);

  // Distinct input buffers were assigned for parameters.
  BufferAllocation paramscalar_buffer =
      GetAssignedInputAllocation(*buffers, paramscalar);
  BufferAllocation param0_buffer = GetAssignedInputAllocation(*buffers, param0);
  BufferAllocation param1_buffer = GetAssignedInputAllocation(*buffers, param1);
  EXPECT_NE(paramscalar_buffer.index(), param0_buffer.index());
  EXPECT_NE(paramscalar_buffer.index(), param1_buffer.index());
  EXPECT_NE(param0_buffer.index(), param1_buffer.index());

  // The mul node has a valid buffer assigned, doesn't share with input.
  const BufferAllocation& mul_buffer = GetTopLevelAllocation(*buffers, mul);
  EXPECT_NE(mul_buffer.index(), param0_buffer.index());

  // The add node can not reuse the mul node's buffer due to coloring.
  const BufferAllocation& add_buffer = GetTopLevelAllocation(*buffers, add);
  EXPECT_NE(add_buffer.index(), mul_buffer.index());

  // The sub node has a valid output buffer assigned.
  GetAssignedOutputAllocation(*buffers, sub);

  // Check if the HLO instructions have the correct colors in the layout.
  EXPECT_EQ(param0->shape().layout().memory_space(), color_map[param0]);
  EXPECT_EQ(param1->shape().layout().memory_space(), color_map[param1]);
  EXPECT_EQ(mul->shape().layout().memory_space(), color_map[mul]);
  EXPECT_EQ(add->shape().layout().memory_space(), color_map[add]);
  EXPECT_EQ(sub->shape().layout().memory_space(), color_map[sub]);
}

TEST_F(BufferAssignmentTest, BasicPartiallyColored) {
  // paramscalar ------- (mul) -- (add) -- (sub)
  //                     /        /        /
  // param0[100] -------/        /        /
  //                            /        /
  // param1[100] --------------/--------/
  // The output of the mul and the add have the color 1, and the other buffers
  // have the color 0, which allows the mul and add to share buffers.
  auto builder = HloComputation::Builder(TestName());
  auto paramscalar =
      builder.AddInstruction(HloInstruction::CreateParameter(0, r0f32_, "p"));
  auto broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(f32vec100_, paramscalar, {}));
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32vec100_, "p1"));
  auto param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, f32vec100_, "p2"));
  auto mul = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_, HloOpcode::kMultiply, broadcast, param0));
  auto add = builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec100_, HloOpcode::kAdd, mul, param1));
  auto sub = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_, HloOpcode::kSubtract, add, param1));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  auto colorer = [](HloAliasAnalysis* alias_analysis, const HloOrdering&) {
    for (HloValue::Id id = 0;
         id < alias_analysis->dataflow_analysis().values().size(); id++) {
      auto& value = alias_analysis->dataflow_analysis().GetValue(id);
      auto& buffer = alias_analysis->GetBufferContainingValue(value);
      for (const auto& alias : buffer.values()) {
        if (alias->instruction()->opcode() == HloOpcode::kAdd ||
            alias->instruction()->opcode() == HloOpcode::kMultiply) {
          value.set_color(LogicalBuffer::Color(1));
        }
      }
      if (!value.has_color()) {
        value.set_color(LogicalBuffer::Color(0));
      }
    }
    return absl::OkStatus();
  };

  auto buffers = RunColoredBufferAssignment(module.get(), colorer);

  // Distinct input buffers were assigned for parameters.
  BufferAllocation paramscalar_buffer =
      GetAssignedInputAllocation(*buffers, paramscalar);
  BufferAllocation param0_buffer = GetAssignedInputAllocation(*buffers, param0);
  BufferAllocation param1_buffer = GetAssignedInputAllocation(*buffers, param1);
  EXPECT_NE(paramscalar_buffer.index(), param0_buffer.index());
  EXPECT_NE(paramscalar_buffer.index(), param1_buffer.index());
  EXPECT_NE(param0_buffer.index(), param1_buffer.index());

  // The mul node has a valid buffer assigned, doesn't share with input.
  const BufferAllocation& mul_buffer = GetTopLevelAllocation(*buffers, mul);
  EXPECT_NE(mul_buffer.index(), param0_buffer.index());

  // The add node can reuse the mul node's buffer.
  const BufferAllocation& add_buffer = GetTopLevelAllocation(*buffers, add);
  EXPECT_EQ(add_buffer.index(), mul_buffer.index());

  // The sub node has a valid output buffer assigned.
  GetAssignedOutputAllocation(*buffers, sub);

  // Check if the HLO instructions have the correct colors in the layout.
  EXPECT_EQ(mul->shape().layout().memory_space(), 1);
  EXPECT_EQ(add->shape().layout().memory_space(), 1);
  EXPECT_EQ(sub->shape().layout().memory_space(), 0);
  EXPECT_EQ(param0->shape().layout().memory_space(), 0);
  EXPECT_EQ(param1->shape().layout().memory_space(), 0);
}

TEST_F(BufferAssignmentTest, PresetAssignments) {
  // paramscalar ------- (mul) -- (add) -- (sub)
  //                     /        /        /
  // param0[100] -------/        /        /
  //                            /        /
  // param1[100] --------------/--------/
  // Similar to BasicPartiallyColored, but the color is set in the layout.
  // The output of the mul and the add have the color 1 and have preset
  // assignments, and the other buffers have the color 0, which allows the mul
  // and add to share buffers.
  auto builder = HloComputation::Builder(TestName());
  auto paramscalar =
      builder.AddInstruction(HloInstruction::CreateParameter(0, r0f32_, "p"));
  auto broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(f32vec100_, paramscalar, {}));
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32vec100_, "p1"));
  auto param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, f32vec100_, "p2"));
  Shape f32vec100_color1 = ShapeUtil::MakeShapeWithDenseLayout(
      F32, {100}, {0}, /*tiles=*/{}, /*tail_padding_alignment_in_elements=*/1,
      /*element_size_in_bits=*/0,
      /*memory_space=*/1);
  auto mul = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_color1, HloOpcode::kMultiply, broadcast, param0));
  auto add = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_color1, HloOpcode::kAdd, mul, param1));
  auto sub = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_, HloOpcode::kSubtract, add, param1));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  auto preset_assignments = std::make_unique<PresetAssignments>();
  preset_assignments->add_chunk({mul, {}},
                                HeapSimulator::Chunk::FromOffsetSize(100, 400));
  preset_assignments->add_chunk({add, {}},
                                HeapSimulator::Chunk::FromOffsetSize(550, 400));
  preset_assignments->assignment_information_for_space(/*memory_space=*/1)
      ->size = 950;

  auto buffers = RunBufferAssignmentWithPresetAssignments(
      module.get(), std::move(preset_assignments));

  // Distinct input buffers were assigned for parameters.
  BufferAllocation paramscalar_buffer =
      GetAssignedInputAllocation(*buffers, paramscalar);
  BufferAllocation param0_buffer = GetAssignedInputAllocation(*buffers, param0);
  BufferAllocation param1_buffer = GetAssignedInputAllocation(*buffers, param1);
  EXPECT_NE(paramscalar_buffer.index(), param0_buffer.index());
  EXPECT_NE(paramscalar_buffer.index(), param1_buffer.index());
  EXPECT_EQ(paramscalar_buffer.color(), LogicalBuffer::Color(0));
  EXPECT_NE(param0_buffer.index(), param1_buffer.index());
  EXPECT_EQ(param0_buffer.color(), LogicalBuffer::Color(0));

  // The mul and add use the same preset buffer. Ensure it has the correct color
  // and offsets.
  const BufferAllocation& mul_buffer = GetTopLevelAllocation(*buffers, mul);
  const BufferAllocation& add_buffer = GetTopLevelAllocation(*buffers, add);
  EXPECT_EQ(mul_buffer, add_buffer);
  EXPECT_NE(mul_buffer.index(), param0_buffer.index());
  EXPECT_EQ(mul_buffer.color(), LogicalBuffer::Color(1));

  EXPECT_EQ(buffers->assigned_buffers(mul_buffer).size(), 2);
  for (const auto& value_and_offsetsize :
       // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
       buffers->assigned_buffers(mul_buffer)) {
    if (value_and_offsetsize.first->instruction() == mul) {
      EXPECT_EQ(value_and_offsetsize.second.offset, 100);
      EXPECT_EQ(value_and_offsetsize.second.size, 400);
    } else {
      EXPECT_EQ(value_and_offsetsize.first->instruction(), add);
      EXPECT_EQ(value_and_offsetsize.second.offset, 550);
      EXPECT_EQ(value_and_offsetsize.second.size, 400);
    }
  }

  // The sub node has a valid output buffer assigned.
  GetAssignedOutputAllocation(*buffers, sub);
}

TEST_F(BufferAssignmentTest, PresetAssignmentsWhile) {
  // Tests preset assignments when there is no 1-to-1 correspondence between
  // HloValue and HloBuffer (i.e., a while loop).
  auto module = CreateNewVerifiedModule();
  Shape f32vec10_color1 = ShapeUtil::MakeShapeWithDenseLayout(
      F32, {10}, {0}, /*tiles=*/{}, /*tail_padding_alignment_in_elements=*/1,
      /*element_size_in_bits=*/0,
      /*memory_space=*/1);
  Shape t_s32_f32v10_color1 =
      ShapeUtil::MakeTupleShape({s32_, f32vec10_color1});

  auto cond_builder = HloComputation::Builder("WhileCond");
  HloInstruction* cond_param = cond_builder.AddInstruction(
      HloInstruction::CreateParameter(0, t_s32_f32v10_color1, "cond_param"));
  HloInstruction* cond_iter = cond_builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(s32_, cond_param, 0));
  HloInstruction* cond_limit = cond_builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<int>(50)));
  cond_builder.AddInstruction(
      HloInstruction::CreateCompare(ShapeUtil::MakeShape(PRED, {}), cond_iter,
                                    cond_limit, ComparisonDirection::kLt));
  HloComputation* cond_computation =
      module->AddEmbeddedComputation(cond_builder.Build());

  auto body_builder = HloComputation::Builder("WhileBody");
  HloInstruction* body_param = body_builder.AddInstruction(
      HloInstruction::CreateParameter(0, t_s32_f32v10_color1, "body_param"));
  HloInstruction* body_iter = body_builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(s32_, body_param, 0));
  HloInstruction* body_data = body_builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(f32vec10_color1, body_param, 1));
  HloInstruction* body_data_increment = body_builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR1<float>(
          {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f})));
  HloInstruction* body_data_next =
      body_builder.AddInstruction(HloInstruction::CreateBinary(
          f32vec10_color1, HloOpcode::kAdd, body_data, body_data_increment));
  HloInstruction* body_iter_increment = body_builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<int>(1)));
  HloInstruction* body_iter_next =
      body_builder.AddInstruction(HloInstruction::CreateBinary(
          s32_, HloOpcode::kAdd, body_iter, body_iter_increment));
  body_builder.AddInstruction(
      HloInstruction::CreateTuple({body_iter_next, body_data_next}));
  HloComputation* body_computation =
      module->AddEmbeddedComputation(body_builder.Build());

  auto builder = HloComputation::Builder(TestName());
  HloInstruction* iter = builder.AddInstruction(
      HloInstruction::CreateParameter(0, s32_, "param_iter"));
  HloInstruction* data = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32vec10_, "param_data"));
  HloInstruction* negate = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec10_color1, HloOpcode::kNegate, data));
  HloInstruction* tuple =
      builder.AddInstruction(HloInstruction::CreateTuple({iter, negate}));
  HloInstruction* while_op = builder.AddInstruction(HloInstruction::CreateWhile(
      t_s32_f32v10_color1, cond_computation, body_computation, tuple));
  HloInstruction* while_data = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(f32vec10_color1, while_op, 1));
  builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec10_, HloOpcode::kAdd, while_data, data));
  module->AddEntryComputation(builder.Build());

  // Set only one preset assignment for while data and its aliases.
  auto preset_assignments = std::make_unique<PresetAssignments>();
  preset_assignments->add_chunk({negate, {}},
                                HeapSimulator::Chunk::FromOffsetSize(100, 40));
  preset_assignments->assignment_information_for_space(/*memory_space=*/1)
      ->size = 140;

  auto buffers_orig = RunBufferAssignmentWithPresetAssignments(
      module.get(), std::move(preset_assignments));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BufferAssignment> buffers,
                       ConvertToProtoAndBack(buffers_orig.get(), module.get()));

  // All assigned buffers are aliased so they should have the same offset and
  // size.
  const BufferAllocation& data_buffer = GetTopLevelAllocation(*buffers, negate);
  EXPECT_EQ(buffers->assigned_buffers(data_buffer).size(), 5);
  for (const auto& value_and_offsetsize :
       // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
       buffers->assigned_buffers(data_buffer)) {
    EXPECT_EQ(value_and_offsetsize.second.offset, 100);
    EXPECT_EQ(value_and_offsetsize.second.size, 40);
    EXPECT_EQ(value_and_offsetsize.first->color(), LogicalBuffer::Color(1));
  }
}

TEST_F(BufferAssignmentTest, PresetAssignmentsRemapsHeapTraceBufferIds) {
  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec100_, "p0"));
  auto param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32vec100_, "p1"));
  Shape f32vec100_color1 = ShapeUtil::MakeShapeWithDenseLayout(
      F32, {100}, {0}, /*tiles=*/{}, /*tail_padding_alignment_in_elements=*/1,
      /*element_size_in_bits=*/0,
      /*memory_space=*/1);
  auto mul = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_color1, HloOpcode::kMultiply, param0, param1));
  auto add = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_color1, HloOpcode::kAdd, mul, param1));
  builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_, HloOpcode::kSubtract, add, param0));
  auto module = CreateNewVerifiedModule();
  HloComputation* entry = module->AddEntryComputation(builder.Build());

  // Record HloValue IDs before inserting an instruction before `mul`.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloDataflowAnalysis> pre_analysis,
      HloDataflowAnalysis::Run(*module, /*ssa_form=*/true,
                               /*bitcast_defines_value=*/false));
  const int64_t old_mul_id = pre_analysis->GetUniqueValueAt(mul, {}).id();
  const int64_t old_add_id = pre_analysis->GetUniqueValueAt(add, {}).id();

  auto preset_assignments = std::make_unique<PresetAssignments>();
  preset_assignments->add_chunk({mul, {}},
                                HeapSimulator::Chunk::FromOffsetSize(0, 400));
  preset_assignments->add_chunk({add, {}},
                                HeapSimulator::Chunk::FromOffsetSize(400, 400));
  PresetAssignments::AssignmentInformation* alt_info =
      preset_assignments->assignment_information_for_space(/*memory_space=*/1);
  alt_info->size = 800;
  alt_info->buffer_id_to_position[old_mul_id] = HloPosition{mul, {}};
  alt_info->buffer_id_to_position[old_add_id] = HloPosition{add, {}};

  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::ALLOC, old_mul_id,
                    mul);
  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::SHARE_WITH, old_add_id,
                    add, old_mul_id);
  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::FREE, old_mul_id, mul);
  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::FREE, old_add_id, add);

  // Insert an unrelated instruction before `mul` in postorder to shift all
  // subsequent HloValue IDs in BufferAssigner's HloDataflowAnalysis.
  HloInstruction* inserted_copy = entry->AddInstruction(
      HloInstruction::CreateUnary(f32vec100_, HloOpcode::kCopy, param0));
  ASSERT_OK(mul->ReplaceOperandWith(0, inserted_copy));

  // ClonePresetAssignments must preserve buffer_id_to_position.
  auto buffers = RunBufferAssignmentWithPresetAssignments(
      module.get(), preset_assignments->ClonePresetAssignments());
  const BufferAssignmentProto ba_proto = buffers->ToProto();

  ASSERT_OK_AND_ASSIGN(PeakMemorySizes peak,
                       ComputePeakMemorySizes(ba_proto, module->ToProto()));
  EXPECT_EQ(peak.padded, 1600);

  const int64_t new_mul_id =
      buffers->dataflow_analysis().GetUniqueValueAt(mul, {}).id();
  const int64_t new_add_id =
      buffers->dataflow_analysis().GetUniqueValueAt(add, {}).id();
  EXPECT_NE(new_mul_id, old_mul_id);
  EXPECT_NE(new_add_id, old_add_id);

  absl::flat_hash_map<int64_t, const LogicalBufferProto*> id_to_lb;
  for (const LogicalBufferProto& lb : ba_proto.logical_buffers()) {
    id_to_lb[lb.id()] = &lb;
  }

  ASSERT_EQ(ba_proto.heap_simulator_traces_size(), 1);
  const HeapSimulatorTrace& trace = ba_proto.heap_simulator_traces(0);
  ASSERT_EQ(trace.events_size(), 4);
  EXPECT_EQ(trace.events(0).buffer_id(), new_mul_id);
  EXPECT_EQ(trace.events(1).buffer_id(), new_add_id);
  EXPECT_EQ(trace.events(1).share_with_canonical_id(), new_mul_id);
  EXPECT_EQ(trace.events(2).buffer_id(), new_mul_id);
  EXPECT_EQ(trace.events(3).buffer_id(), new_add_id);
  for (const HeapSimulatorTrace::Event& event : trace.events()) {
    ASSERT_TRUE(id_to_lb.contains(event.buffer_id()));
    const LogicalBufferProto* lb = id_to_lb.at(event.buffer_id());
    if (event.instruction_name() == mul->name()) {
      EXPECT_EQ(lb->defined_at().instruction_id(), mul->unique_id());
    } else {
      EXPECT_EQ(lb->defined_at().instruction_id(), add->unique_id());
    }
  }
}

TEST_F(BufferAssignmentTest,
       PresetAssignmentsRemapsWhilePhiHeapTraceBufferIds) {
  WhilePhiRemapTestModule tm = BuildWhilePhiRemapTestModule();

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloDataflowAnalysis> pre_analysis,
      HloDataflowAnalysis::Run(*tm.module, /*ssa_form=*/true,
                               /*bitcast_defines_value=*/false));
  const HloValue& old_negate_val =
      pre_analysis->GetUniqueValueAt(tm.negate, {});
  const HloValue& old_body_phi =
      pre_analysis->GetUniqueValueAt(tm.body_param, {1});
  const HloValue& old_while_phi =
      pre_analysis->GetUniqueValueAt(tm.while_op, {1});
  ASSERT_TRUE(old_body_phi.is_phi());
  ASSERT_TRUE(old_while_phi.is_phi());
  const int64_t old_negate_id = old_negate_val.id();
  const int64_t old_body_phi_id = old_body_phi.id();
  const int64_t old_while_phi_id = old_while_phi.id();

  auto preset_assignments = std::make_unique<PresetAssignments>();
  preset_assignments->add_chunk({tm.negate, {}},
                                HeapSimulator::Chunk::FromOffsetSize(0, 40));
  PresetAssignments::AssignmentInformation* alt_info =
      preset_assignments->assignment_information_for_space(/*memory_space=*/1);
  alt_info->size = 40;
  alt_info->buffer_id_to_position[old_negate_id] =
      old_negate_val.defining_position();
  alt_info->buffer_id_to_position[old_body_phi_id] =
      old_body_phi.defining_position();
  alt_info->buffer_id_to_position[old_while_phi_id] =
      old_while_phi.defining_position();

  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::ALLOC, old_negate_id,
                    tm.negate);
  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::FREE, old_negate_id,
                    tm.negate);
  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::ALLOC, old_body_phi_id,
                    tm.body_param);
  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::FREE, old_body_phi_id,
                    tm.body_param);
  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::ALLOC,
                    old_while_phi_id, tm.while_op);
  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::FREE, old_while_phi_id,
                    tm.while_op);

  // Insert an instruction in entry before `negate` to shift both regular and
  // phi HloValue IDs in BufferAssigner's HloDataflowAnalysis.
  HloInstruction* inserted_copy = tm.entry->AddInstruction(
      HloInstruction::CreateUnary(f32vec10_, HloOpcode::kCopy, tm.data));
  ASSERT_OK(tm.negate->ReplaceOperandWith(0, inserted_copy));

  auto buffers = RunBufferAssignmentWithPresetAssignments(
      tm.module.get(), std::move(preset_assignments));
  const BufferAssignmentProto ba_proto = buffers->ToProto();

  ASSERT_OK_AND_ASSIGN(PeakMemorySizes peak,
                       ComputePeakMemorySizes(ba_proto, tm.module->ToProto()));
  EXPECT_EQ(peak.padded, 172);

  const int64_t new_negate_id =
      buffers->dataflow_analysis().GetUniqueValueAt(tm.negate, {}).id();
  const int64_t new_body_phi_id =
      buffers->dataflow_analysis().GetUniqueValueAt(tm.body_param, {1}).id();
  const int64_t new_while_phi_id =
      buffers->dataflow_analysis().GetUniqueValueAt(tm.while_op, {1}).id();
  EXPECT_NE(new_negate_id, old_negate_id);
  EXPECT_NE(new_body_phi_id, old_body_phi_id);
  EXPECT_NE(new_while_phi_id, old_while_phi_id);

  absl::flat_hash_map<int64_t, const LogicalBufferProto*> id_to_lb;
  for (const LogicalBufferProto& lb : ba_proto.logical_buffers()) {
    id_to_lb[lb.id()] = &lb;
  }

  ASSERT_EQ(ba_proto.heap_simulator_traces_size(), 1);
  const HeapSimulatorTrace& trace = ba_proto.heap_simulator_traces(0);
  ASSERT_EQ(trace.events_size(), 6);
  EXPECT_EQ(trace.events(0).buffer_id(), new_negate_id);
  EXPECT_EQ(trace.events(1).buffer_id(), new_negate_id);
  EXPECT_EQ(trace.events(2).buffer_id(), new_body_phi_id);
  EXPECT_EQ(trace.events(3).buffer_id(), new_body_phi_id);
  EXPECT_EQ(trace.events(4).buffer_id(), new_while_phi_id);
  EXPECT_EQ(trace.events(5).buffer_id(), new_while_phi_id);
  ASSERT_TRUE(id_to_lb.contains(new_body_phi_id));
  EXPECT_EQ(id_to_lb.at(new_body_phi_id)->defined_at().instruction_id(),
            tm.body_param->unique_id());
  ASSERT_TRUE(id_to_lb.contains(new_while_phi_id));
  EXPECT_EQ(id_to_lb.at(new_while_phi_id)->defined_at().instruction_id(),
            tm.while_op->unique_id());
}

TEST_F(BufferAssignmentTest,
       PresetAssignmentsRemapsCollapsedWhilePhiAndSelfSharingTraceEvents) {
  WhilePhiRemapTestModule tm = BuildWhilePhiRemapTestModule();

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloDataflowAnalysis> pre_analysis,
      HloDataflowAnalysis::Run(*tm.module, /*ssa_form=*/true,
                               /*bitcast_defines_value=*/false));
  const HloValue& old_negate_val =
      pre_analysis->GetUniqueValueAt(tm.negate, {});
  const HloValue& old_body_phi =
      pre_analysis->GetUniqueValueAt(tm.body_param, {1});
  const HloValue& old_while_phi =
      pre_analysis->GetUniqueValueAt(tm.while_op, {1});
  ASSERT_TRUE(old_body_phi.is_phi());
  ASSERT_TRUE(old_while_phi.is_phi());
  const int64_t old_negate_id = old_negate_val.id();
  const int64_t old_body_phi_id = old_body_phi.id();
  const int64_t old_while_phi_id = old_while_phi.id();

  auto preset_assignments = std::make_unique<PresetAssignments>();
  preset_assignments->add_chunk({tm.negate, {}},
                                HeapSimulator::Chunk::FromOffsetSize(0, 40));
  PresetAssignments::AssignmentInformation* alt_info =
      preset_assignments->assignment_information_for_space(/*memory_space=*/1);
  alt_info->size = 40;
  alt_info->buffer_id_to_position[old_negate_id] =
      old_negate_val.defining_position();
  alt_info->buffer_id_to_position[old_body_phi_id] =
      old_body_phi.defining_position();
  alt_info->buffer_id_to_position[old_while_phi_id] =
      old_while_phi.defining_position();

  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::ALLOC, old_negate_id,
                    tm.negate);
  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::ALLOC, old_body_phi_id,
                    tm.body_param);
  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::SHARE_WITH,
                    old_while_phi_id, tm.while_op, old_negate_id);
  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::FREE, old_negate_id,
                    tm.negate);
  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::FREE, old_body_phi_id,
                    tm.body_param);
  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::FREE, old_while_phi_id,
                    tm.while_op);

  // Collapse the loop carried phi by forwarding `body_data` unchanged, and
  // insert an instruction in entry to shift HloValue IDs.
  ASSERT_OK(tm.body_root->ReplaceOperandWith(1, tm.body_data));
  ASSERT_OK(tm.body_computation->RemoveInstruction(tm.body_data_next));
  ASSERT_OK(tm.body_computation->RemoveInstruction(tm.body_data_increment));
  HloInstruction* inserted_copy = tm.entry->AddInstruction(
      HloInstruction::CreateUnary(f32vec10_, HloOpcode::kCopy, tm.data));
  ASSERT_OK(tm.negate->ReplaceOperandWith(0, inserted_copy));

  auto buffers = RunBufferAssignmentWithPresetAssignments(
      tm.module.get(), std::move(preset_assignments));
  EXPECT_FALSE(
      buffers->dataflow_analysis().ValueIsDefinedAt(tm.body_param, {1}));
  EXPECT_FALSE(buffers->dataflow_analysis().ValueIsDefinedAt(tm.while_op, {1}));

  const BufferAssignmentProto ba_proto = buffers->ToProto();
  ASSERT_OK_AND_ASSIGN(PeakMemorySizes peak,
                       ComputePeakMemorySizes(ba_proto, tm.module->ToProto()));
  EXPECT_EQ(peak.padded, 132);

  const int64_t new_negate_id =
      buffers->dataflow_analysis().GetUniqueValueAt(tm.negate, {}).id();
  EXPECT_NE(new_negate_id, old_negate_id);

  // All three old IDs collapse onto `negate`'s value. The nested ALLOC and
  // FREE events are dropped so XProf counts the buffer once.
  ASSERT_EQ(ba_proto.heap_simulator_traces_size(), 1);
  const HeapSimulatorTrace& trace = ba_proto.heap_simulator_traces(0);
  ASSERT_EQ(trace.events_size(), 2);
  for (const HeapSimulatorTrace::Event& event : trace.events()) {
    EXPECT_EQ(event.buffer_id(), new_negate_id);
    EXPECT_EQ(event.share_with_canonical_id(), 0);
  }
  EXPECT_EQ(trace.events(0).kind(), HeapSimulatorTrace::Event::ALLOC);
  EXPECT_EQ(trace.events(0).instruction_name(), tm.negate->name());
  EXPECT_EQ(trace.events(1).kind(), HeapSimulatorTrace::Event::FREE);
  EXPECT_EQ(trace.events(1).instruction_name(), tm.while_op->name());
}

TEST_F(BufferAssignmentTest,
       PresetAssignmentsRemapDropsTransitiveSelfSharingAfterPhiCollapse) {
  WhilePhiRemapTestModule tm = BuildWhilePhiRemapTestModule();

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloDataflowAnalysis> pre_analysis,
      HloDataflowAnalysis::Run(*tm.module, /*ssa_form=*/true,
                               /*bitcast_defines_value=*/false));
  const HloValue& old_negate_val =
      pre_analysis->GetUniqueValueAt(tm.negate, {});
  const HloValue& old_while_phi =
      pre_analysis->GetUniqueValueAt(tm.while_op, {1});
  ASSERT_TRUE(old_while_phi.is_phi());
  const int64_t old_negate_id = old_negate_val.id();
  const int64_t old_while_phi_id = old_while_phi.id();

  // Collapse the loop carried phi onto `negate`, and add a separate value that
  // the trace shares in between: negate <- extra <- while phi.
  ASSERT_OK(tm.body_root->ReplaceOperandWith(1, tm.body_data));
  ASSERT_OK(tm.body_computation->RemoveInstruction(tm.body_data_next));
  ASSERT_OK(tm.body_computation->RemoveInstruction(tm.body_data_increment));
  HloInstruction* extra = tm.entry->AddInstruction(HloInstruction::CreateUnary(
      tm.negate->shape(), HloOpcode::kNegate, tm.data));
  HloInstruction* old_root = tm.entry->root_instruction();
  tm.entry->set_root_instruction(
      tm.entry->AddInstruction(HloInstruction::CreateBinary(
          f32vec10_, HloOpcode::kAdd, old_root, extra)));
  // Any ID unused by the pre insertion analysis works for the new value.
  const int64_t old_extra_id = pre_analysis->values().size() + 100;

  auto preset_assignments = std::make_unique<PresetAssignments>();
  preset_assignments->add_chunk({tm.negate, {}},
                                HeapSimulator::Chunk::FromOffsetSize(0, 40));
  PresetAssignments::AssignmentInformation* alt_info =
      preset_assignments->assignment_information_for_space(/*memory_space=*/1);
  alt_info->size = 40;
  alt_info->buffer_id_to_position[old_negate_id] =
      old_negate_val.defining_position();
  alt_info->buffer_id_to_position[old_extra_id] = HloPosition{extra, {}};
  alt_info->buffer_id_to_position[old_while_phi_id] =
      old_while_phi.defining_position();

  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::ALLOC, old_negate_id,
                    tm.negate);
  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::SHARE_WITH,
                    old_extra_id, extra, old_negate_id);
  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::SHARE_WITH,
                    old_while_phi_id, tm.while_op, old_extra_id);
  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::FREE, old_while_phi_id,
                    tm.while_op);
  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::FREE, old_extra_id,
                    extra);
  AddHeapTraceEvent(alt_info, HeapSimulatorTrace::Event::FREE, old_negate_id,
                    tm.negate);

  auto buffers = RunBufferAssignmentWithPresetAssignments(
      tm.module.get(), std::move(preset_assignments));
  const int64_t new_negate_id =
      buffers->dataflow_analysis().GetUniqueValueAt(tm.negate, {}).id();
  const int64_t new_extra_id =
      buffers->dataflow_analysis().GetUniqueValueAt(extra, {}).id();
  ASSERT_EQ(
      buffers->dataflow_analysis().GetUniqueValueAt(tm.while_op, {1}).id(),
      new_negate_id);

  // The while phi SHARE_WITH now names `negate`, the root of its canonical
  // `extra`. It and its FREE nest inside `negate`'s live range and are dropped
  // instead of tripping the self sharing check.
  const BufferAssignmentProto ba_proto = buffers->ToProto();
  ASSERT_OK_AND_ASSIGN(PeakMemorySizes peak,
                       ComputePeakMemorySizes(ba_proto, tm.module->ToProto()));
  EXPECT_EQ(peak.padded, 132);
  ASSERT_EQ(ba_proto.heap_simulator_traces_size(), 1);
  const HeapSimulatorTrace& trace = ba_proto.heap_simulator_traces(0);
  ASSERT_EQ(trace.events_size(), 4);
  EXPECT_EQ(trace.events(0).kind(), HeapSimulatorTrace::Event::ALLOC);
  EXPECT_EQ(trace.events(0).buffer_id(), new_negate_id);
  EXPECT_EQ(trace.events(1).kind(), HeapSimulatorTrace::Event::SHARE_WITH);
  EXPECT_EQ(trace.events(1).buffer_id(), new_extra_id);
  EXPECT_EQ(trace.events(1).share_with_canonical_id(), new_negate_id);
  EXPECT_EQ(trace.events(2).kind(), HeapSimulatorTrace::Event::FREE);
  EXPECT_EQ(trace.events(2).buffer_id(), new_extra_id);
  EXPECT_EQ(trace.events(3).kind(), HeapSimulatorTrace::Event::FREE);
  EXPECT_EQ(trace.events(3).buffer_id(), new_negate_id);
}

TEST_F(BufferAssignmentTest,
       PresetAssignmentsRemapValidationErrorsReturnInternal) {
  auto build_base = [&]() {
    auto module = CreateNewVerifiedModule();
    auto builder = HloComputation::Builder(TestName());
    Shape f32vec10_color1 = ShapeUtil::MakeShapeWithDenseLayout(
        F32, {10}, {0}, /*tiles=*/{}, /*tail_padding_alignment_in_elements=*/1,
        /*element_size_in_bits=*/0,
        /*memory_space=*/1);
    HloInstruction* param = builder.AddInstruction(
        HloInstruction::CreateParameter(0, f32vec10_, "p0"));
    HloInstruction* neg = builder.AddInstruction(HloInstruction::CreateUnary(
        f32vec10_color1, HloOpcode::kNegate, param));
    HloInstruction* neg_hbm = builder.AddInstruction(
        HloInstruction::CreateUnary(f32vec10_, HloOpcode::kNegate, param));
    HloInstruction* tup =
        builder.AddInstruction(HloInstruction::CreateTuple({neg, neg_hbm}));
    HloInstruction* gte = builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(f32vec10_color1, tup, 0));
    builder.AddInstruction(
        HloInstruction::CreateBinary(f32vec10_, HloOpcode::kAdd, gte, neg_hbm));
    module->AddEntryComputation(builder.Build());
    return std::tuple{std::move(module), neg, neg_hbm, gte};
  };

  auto run_preset = [&](HloModule* module,
                        std::unique_ptr<PresetAssignments> preset,
                        BufferAssigner::Colorer colorer = nullptr) {
    BufferAssigner::Options opts;
    opts.allocate_buffers_for_constants = true;
    opts.preset_assignments = std::move(preset);
    if (colorer != nullptr) {
      opts.colorer = std::move(colorer);
    }
    return BufferAssigner::Run(
        module, std::make_unique<DependencyHloOrdering>(module),
        &BufferSizeBytes, &alias_info_, [](LogicalBuffer::Color) { return 1; },
        std::move(opts));
  };

  auto make_single_event_preset = [](HloPosition pos, int64_t event_buffer_id,
                                     HeapSimulatorTrace::Event::Kind kind =
                                         HeapSimulatorTrace::Event::ALLOC,
                                     std::optional<int64_t> canonical_id =
                                         std::nullopt) {
    auto preset = std::make_unique<PresetAssignments>();
    auto* info = preset->assignment_information_for_space(1);
    info->size = 40;
    info->buffer_id_to_position[1] = std::move(pos);
    auto* ev = info->heap_simulator_trace.add_events();
    ev->set_kind(kind);
    ev->set_buffer_id(event_buffer_id);
    if (canonical_id.has_value()) {
      ev->set_share_with_canonical_id(*canonical_id);
    }
    return preset;
  };

  // 1. Missing buffer_id in buffer_id_to_position.
  {
    auto [module, neg, neg_hbm, gte] = build_base();
    EXPECT_THAT(
        run_preset(module.get(), make_single_event_preset({neg, {}}, 999)),
        absl_testing::StatusIs(absl::StatusCode::kInternal));
  }

  // 2. Missing share_with_canonical_id in buffer_id_to_position.
  {
    auto [module, neg, neg_hbm, gte] = build_base();
    EXPECT_THAT(run_preset(module.get(),
                           make_single_event_preset(
                               {neg, {}}, 1,
                               HeapSimulatorTrace::Event::SHARE_WITH, 999)),
                absl_testing::StatusIs(absl::StatusCode::kInternal));
  }

  // 3. Dangling HloInstruction* removed from module.
  {
    auto [module, neg, neg_hbm, gte] = build_base();
    HloInstruction* dead = module->entry_computation()->AddInstruction(
        HloInstruction::CreateUnary(neg->shape(), HloOpcode::kCopy, neg));
    auto preset = make_single_event_preset({dead, {}}, 1);
    ASSERT_OK(module->entry_computation()->RemoveInstruction(dead));
    EXPECT_THAT(run_preset(module.get(), std::move(preset)),
                absl_testing::StatusIs(absl::StatusCode::kInternal));
  }

  // 4. Invalid shape index on preset trace position.
  {
    auto [module, neg, neg_hbm, gte] = build_base();
    EXPECT_THAT(
        run_preset(module.get(), make_single_event_preset({neg, {0}}, 1)),
        absl_testing::StatusIs(absl::StatusCode::kInternal));
  }

  // 5. Disallowed nondefining opcode (kGetTupleElement).
  {
    auto [module, neg, neg_hbm, gte] = build_base();
    EXPECT_THAT(
        run_preset(module.get(), make_single_event_preset({gte, {}}, 1)),
        absl_testing::StatusIs(absl::StatusCode::kInternal));
  }

  // 6. Uncolored HloValue at preset trace position.
  {
    auto [module, neg, neg_hbm, gte] = build_base();
    auto noop_colorer = [](HloAliasAnalysis*, const HloOrdering&) {
      return absl::OkStatus();
    };
    EXPECT_THAT(run_preset(module.get(), make_single_event_preset({neg, {}}, 1),
                           noop_colorer),
                absl_testing::StatusIs(absl::StatusCode::kInternal));
  }

  // 7. Color mismatch between preset trace color and HloValue color.
  {
    auto [module, neg, neg_hbm, gte] = build_base();
    EXPECT_THAT(
        run_preset(module.get(), make_single_event_preset({neg_hbm, {}}, 1)),
        absl_testing::StatusIs(absl::StatusCode::kInternal));
  }
}

TEST_F(BufferAssignmentTest, MultipleUsersForNode) {
  // This is similar to the Basic test, with the difference that (sub) is
  // another user of (mul)'s result, so (mul)'s buffer cannot be reused for
  // (add)'s output.
  //
  // paramscalar -------\     /-----------\
  //                     \   /             \
  // param0[100] ------- (mul) -- (add) -- (sub)
  //                              /
  // param1[100] ----------------/
  //
  auto builder = HloComputation::Builder(TestName());
  auto paramscalar =
      builder.AddInstruction(HloInstruction::CreateParameter(0, r0f32_, "p"));
  auto broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(f32vec100_, paramscalar, {}));
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32vec100_, "p1"));
  auto param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, f32vec100_, "p2"));
  auto mul = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_, HloOpcode::kMultiply, broadcast, param0));
  auto add = builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec100_, HloOpcode::kAdd, mul, param1));
  auto sub = builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec100_, HloOpcode::kSubtract, add, mul));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  auto buffers_orig = RunBufferAssignment(module.get());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BufferAssignment> buffers,
                       ConvertToProtoAndBack(buffers_orig.get(), module.get()));

  // Input buffers were assigned for parameters.
  BufferAllocation paramscalar_buffer =
      GetAssignedInputAllocation(*buffers, paramscalar);
  BufferAllocation param0_buffer = GetAssignedInputAllocation(*buffers, param0);
  BufferAllocation param1_index = GetAssignedInputAllocation(*buffers, param1);
  EXPECT_NE(paramscalar_buffer.index(), param0_buffer.index());
  EXPECT_NE(paramscalar_buffer.index(), param1_index.index());
  EXPECT_NE(param0_buffer.index(), param1_index.index());

  // The mul node had a buffer allocated.
  const BufferAllocation& mul_buffer = GetTopLevelAllocation(*buffers, mul);

  // Now the add node can't reuse the mul node's buffer.
  const BufferAllocation& add_buffer = GetTopLevelAllocation(*buffers, add);
  EXPECT_NE(add_buffer.index(), mul_buffer.index());

  // Log size information for inspection.
  const std::vector<const HloInstruction*> level0 = GetInstructions(sub);
  int64_t size0 = ValidateBuffers(level0, *buffers);
  LOG(INFO) << "LogicalBuffer count " << buffers->Allocations().size()
            << " for " << level0.size() << " instructions; "
            << "total buffer size " << size0;
}

TEST_F(BufferAssignmentTest, TrivialMap) {
  // This tests a trivial x+1 map as the only operation.
  //
  // param0[100x10] ---> (map x+1)
  //
  // Builds the map function.
  auto module = CreateNewVerifiedModule();
  auto map_computation =
      module->AddEmbeddedComputation(BuildMapComputationPlus1("f32+1"));
  auto inner_last = map_computation->root_instruction();

  // Creates the main kernel and verifies instruction counts.
  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32a100x10_, "p"));
  auto map = builder.AddInstruction(
      HloInstruction::CreateMap(f32a100x10_, {param0}, map_computation));
  module->AddEntryComputation(builder.Build());

  const std::vector<const HloInstruction*> level0 = GetInstructions(map);
  EXPECT_EQ(2, level0.size()) << "Invalid main kernel size";
  const std::vector<const HloInstruction*> level1 = GetInstructions(inner_last);
  EXPECT_EQ(3, level1.size()) << "Invalid nested add+1 size";

  // Assigns buffers and fetches sizes.
  auto buffers = RunBufferAssignment(module.get());
  int64_t size0 = ValidateBuffers(level0, *buffers);
  int64_t size1 = ValidateBuffers(level1, *buffers);

  // Both algorithms assign the map's buffer before processing the embedded
  // computation, so we can verify that the buffers aren't shared between them
  // by checking:
  EXPECT_TRUE(BuffersDistinct(level0, level1, *buffers))
      << "Reuse between main kernel and embedded mapping.";

  // An input buffer was assigned for the parameter.
  BufferAllocation param0_buffer = GetAssignedInputAllocation(*buffers, param0);

  // An output buffer was assigned for the map.
  BufferAllocation map_buffer = GetAssignedOutputAllocation(*buffers, map);
  EXPECT_NE(param0_buffer.index(), map_buffer.index());

  // The final computation node of the map is an add of an f32 param and a
  // constant.
  EXPECT_EQ(HloOpcode::kAdd, inner_last->opcode());
  const BufferAllocation& inner_add_buffer =
      GetTopLevelAllocation(*buffers, inner_last);
  EXPECT_NE(inner_add_buffer.index(), map_buffer.index());

  // Log size information for inspection.
  LOG(INFO) << "LogicalBuffer count " << buffers->Allocations().size()
            << " for " << level0.size() + level1.size() << " instructions; "
            << "total buffer size " << size0 + size1;
}

TEST_F(BufferAssignmentTest, CannotReuseInputBufferOfReduce) {
  // Make sure that the input buffer of a reduce cannot be reused for its
  // output.  (Reuse is not safe in the general case, as it reshapes and some
  // out-of-order reductions could overwrite an element before a use.)
  //
  // param0[100] --- (exp1) --- (exp2) --- (reduce x+y) --- (exp3)
  auto module = CreateNewVerifiedModule();
  auto reduce_computation =
      module->AddEmbeddedComputation(BuildReduceComputation("f32+f32"));

  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32a100x10_, "p"));
  auto exp1 = builder.AddInstruction(
      HloInstruction::CreateUnary(f32a100x10_, HloOpcode::kExp, param0));
  auto exp2 = builder.AddInstruction(
      HloInstruction::CreateUnary(f32a100x10_, HloOpcode::kExp, exp1));
  auto const0 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
  auto reduce = builder.AddInstruction(HloInstruction::CreateReduce(
      /*shape=*/f32vec10_,
      /*operand=*/exp2,
      /*init_value=*/const0,
      /*dimensions_to_reduce=*/{0}, reduce_computation));
  auto exp3 = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec10_, HloOpcode::kExp, reduce));

  module->AddEntryComputation(builder.Build());

  auto buffers = RunBufferAssignment(module.get());
  const std::vector<const HloInstruction*> instrs = GetInstructions(exp3);
  ValidateBuffers(instrs, *buffers);

  const BufferAllocation& exp1_buffer = GetTopLevelAllocation(*buffers, exp1);
  const BufferAllocation& exp2_buffer = GetTopLevelAllocation(*buffers, exp2);
  const BufferAllocation& reduce_buffer =
      GetTopLevelAllocation(*buffers, reduce);

  // The buffer of exp1 is trivially reusable for exp2 - this is just for sanity
  // checking.
  EXPECT_EQ(exp1_buffer.index(), exp2_buffer.index());

  // The buffer of exp2 cannot be used for reduce, even though it's the only
  // operand.
  EXPECT_NE(exp2_buffer.index(), reduce_buffer.index());
}

TEST_F(BufferAssignmentTest, ExampleWhile) {
  // This tests a While loop example from the ir_semantics document.
  //
  // condition (s32,f32[4]) -> bool -- see BuildWhileConditionComputation.
  // body: (s32,f32[4]) -> (s32,f32[4]) -- see BuildWhileBodyComputation.
  //
  // const3[s32] -------\
  // const4[f32[4]] --- tuple --- while[condition, body]
  //
  // Builds the nested condition and body.
  auto module = CreateNewVerifiedModule();
  auto condition_computation =
      module->AddEmbeddedComputation(BuildWhileConditionComputation("if<4"));
  auto body_computation =
      module->AddEmbeddedComputation(BuildWhileBodyComputation("add-update"));

  // Creates the main kernel and verifies instruction counts.
  auto builder = HloComputation::Builder(TestName());
  auto const3 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<int>(0)));
  auto const4 = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR1<float>({1.1f, 2.2f, 3.3f, 4.4f})));
  auto tuple =
      builder.AddInstruction(HloInstruction::CreateTuple({const3, const4}));
  auto while_op = builder.AddInstruction(HloInstruction::CreateWhile(
      t_s32_f32v4_, condition_computation, body_computation, tuple));
  module->AddEntryComputation(builder.Build());

  const std::vector<const HloInstruction*> level0 = GetInstructions(while_op);
  EXPECT_EQ(4, level0.size()) << "Invalid while kernel size";
  const std::vector<const HloInstruction*> levelc =
      GetInstructions(condition_computation->root_instruction());
  EXPECT_EQ(4, levelc.size()) << "Invalid nested condition size";
  const std::vector<const HloInstruction*> levelb =
      GetInstructions(body_computation->root_instruction());
  EXPECT_EQ(8, levelb.size()) << "Invalid nested body size";

  // Assigns buffers and fetches sizes.
  auto buffers = RunBufferAssignment(module.get());
  int64_t size0 = ValidateBuffers(level0, *buffers);
  int64_t sizec = ValidateBuffers(levelc, *buffers);
  int64_t sizeb = ValidateBuffers(levelb, *buffers);

  // BufferAssignment will assign a single allocation for the following
  // instructions: while, while.cond.param, while.body.param, while.body.result.
  EXPECT_FALSE(BuffersDistinct(level0, levelc, *buffers))
      << "Should be reuse between main kernel and embedded condition.";
  EXPECT_FALSE(BuffersDistinct(levelb, levelc, *buffers))
      << "Should be reuse between embedded condition and body.";
  // Expect buffer reuse between main kernel and body computation.
  EXPECT_FALSE(BuffersDistinct(level0, levelb, *buffers))
      << "Should be reuse between main kernel and embedded body.";

  // The final computation node of the while body is a tuple of s32 and
  // f32[4] adds.
  HloInstruction* body_root = body_computation->root_instruction();
  EXPECT_EQ(HloOpcode::kTuple, body_root->opcode());

  // Check that buffer for each subshape of 'while_op' shares allocation with
  // corresponding buffer from while body computation at same index.
  ShapeUtil::ForEachSubshape(
      while_op->shape(),
      [this, &buffers, while_op, body_root](const Shape& /*subshape*/,
                                            const ShapeIndex& index) {
        auto while_op_allocation = GetAllocation(*buffers, while_op, index);
        auto body_root_allocation = GetAllocation(*buffers, body_root, index);
        EXPECT_EQ(while_op_allocation.index(), body_root_allocation.index());
      });

  // Log size information for inspection.
  LOG(INFO) << "LogicalBuffer count " << buffers->Allocations().size()
            << " for " << level0.size() + levelc.size() + levelb.size()
            << " instructions; total buffer size " << size0 + sizec + sizeb;
}

TEST_F(BufferAssignmentTest, ExampleConditional) {
  auto module = CreateNewVerifiedModule();
  auto true_computation = module->AddEmbeddedComputation(
      BuildR0F32UnaryOpComputation(HloOpcode::kCeil, "Ceil"));
  auto false_computation = module->AddEmbeddedComputation(
      BuildR0F32UnaryOpComputation(HloOpcode::kFloor, "Floor"));

  auto builder = HloComputation::Builder(TestName());
  auto pred = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
  auto const1 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(56.4f)));
  auto const2 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(12.4f)));
  auto conditional = builder.AddInstruction(HloInstruction::CreateConditional(
      r0f32_, pred, const1, true_computation, const2, false_computation));
  module->AddEntryComputation(builder.Build());

  const std::vector<const HloInstruction*> conditional_instrs =
      GetInstructions(conditional);
  const std::vector<const HloInstruction*> true_instrs =
      GetInstructions(true_computation->root_instruction());
  const std::vector<const HloInstruction*> false_instrs =
      GetInstructions(false_computation->root_instruction());
  EXPECT_EQ(4, conditional_instrs.size());
  EXPECT_EQ(2, true_instrs.size());
  EXPECT_EQ(2, false_instrs.size());

  auto buffers = RunBufferAssignment(module.get());
  ValidateBuffers(conditional_instrs, *buffers);
  ValidateBuffers(true_instrs, *buffers);
  ValidateBuffers(false_instrs, *buffers);

  EXPECT_FALSE(BuffersDistinct(conditional_instrs, true_instrs, *buffers))
      << "Should be reuse between conditional and true computation.";
  EXPECT_FALSE(BuffersDistinct(conditional_instrs, false_instrs, *buffers))
      << "Should be reuse between conditional and false computation.";
  EXPECT_FALSE(BuffersDistinct(true_instrs, false_instrs, *buffers))
      << "Should be reuse between true and false computations.";

  const BufferAllocation& conditional_buffer =
      GetTopLevelAllocation(*buffers, conditional);
  const BufferAllocation& true_buffer =
      GetTopLevelAllocation(*buffers, true_computation->root_instruction());
  const BufferAllocation& false_buffer =
      GetTopLevelAllocation(*buffers, false_computation->root_instruction());
  EXPECT_EQ(conditional_buffer.size(), true_buffer.size());
  EXPECT_EQ(conditional_buffer.size(), false_buffer.size());
}

TEST_F(BufferAssignmentTest, UnaryOpReuseChain) {
  // param0[100] ---> (exp) ---> (tanh) ---> (exp) ---> (neg)
  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec100_, "p"));
  auto exp1 = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100_, HloOpcode::kExp, param0));
  auto tanh = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100_, HloOpcode::kTanh, exp1));
  auto exp2 = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100_, HloOpcode::kExp, tanh));
  auto neg = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100_, HloOpcode::kNegate, exp2));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());
  auto assignment = RunBufferAssignment(module.get());

  // tanh and exp2 can reuse exp1's buffer
  EXPECT_TRUE(assignment->HasTopLevelAllocation(exp1));
  auto& buffer_for_exp1 = GetTopLevelAllocation(*assignment, exp1);
  EXPECT_EQ(buffer_for_exp1, GetTopLevelAllocation(*assignment, tanh));
  EXPECT_EQ(buffer_for_exp1, GetTopLevelAllocation(*assignment, exp2));
  EXPECT_EQ(buffer_for_exp1, GetTopLevelAllocation(*assignment, neg));
}

TEST_F(BufferAssignmentTest, ReuseNonOperandBuffer) {
  // This computation is a chain of operations which decreases in buffer size
  // (via slice) then increases in size (via broadcast):
  //
  // param ---> (negate) ---> (slice) ---> (broadcast)
  //
  // The negate should share a buffer with broadcast.
  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec100_, "param0"));
  auto negate = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100_, HloOpcode::kNegate, param0));
  auto slice = builder.AddInstruction(
      HloInstruction::CreateSlice(f32vec10_, negate, {0}, {10}, {1}));
  auto broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(f32a100x10_, slice, {1}));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());
  auto assignment = RunBufferAssignment(module.get());

  // negate and broadcast should share a buffer.
  EXPECT_TRUE(assignment->HasTopLevelAllocation(broadcast));
  auto& buffer_for_bcast = GetTopLevelAllocation(*assignment, broadcast);
  EXPECT_EQ(buffer_for_bcast, GetTopLevelAllocation(*assignment, negate));

  // Slice should have its own buffer.
  EXPECT_NE(buffer_for_bcast, GetTopLevelAllocation(*assignment, slice));
}

TEST_F(BufferAssignmentTest, NoReuseLiveBuffer) {
  // This computation is identical to that in ReuseNonOperandBuffer, but the
  // negate value is live until the end of the computation (due to it being an
  // operand of the output tuple) preventing reuse.
  //
  // param ---> (negate) ---> (slice) ---> (broadcast)-> (tuple)
  //                  \-----------------------------------/
  //
  // The negate should not share a buffer with broadcast.
  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec100_, "param0"));
  auto negate = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100_, HloOpcode::kNegate, param0));
  auto slice = builder.AddInstruction(
      HloInstruction::CreateSlice(f32vec10_, negate, {0}, {10}, {1}));
  auto broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(f32a100x10_, slice, {1}));
  builder.AddInstruction(HloInstruction::CreateTuple({negate, broadcast}));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());
  auto assignment_orig = RunBufferAssignment(module.get());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      ConvertToProtoAndBack(assignment_orig.get(), module.get()));

  // The instructions should not share buffers.
  EXPECT_NE(GetTopLevelAllocation(*assignment, broadcast),
            GetTopLevelAllocation(*assignment, negate));
  EXPECT_NE(GetTopLevelAllocation(*assignment, broadcast),
            GetTopLevelAllocation(*assignment, slice));
  EXPECT_NE(GetTopLevelAllocation(*assignment, negate),
            GetTopLevelAllocation(*assignment, slice));
}

TEST_F(BufferAssignmentTest, NoReuseAliasedBuffer) {
  // This computation is identical to that in ReuseNonOperandBuffer, but the
  // negate value is placed into a tuple which lives to the end of the
  // computation. This extends the live range of negate's buffer preventing
  // reuse due to buffer aliasing.
  //
  // param ---> (negate) ---> (tuple) -> (slice) ---> (broadcast)-> (tuple)
  //                              \-----------------------------------/
  //
  // The negate should not share a buffer with broadcast.
  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec100_, "param0"));
  auto negate = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100_, HloOpcode::kNegate, param0));
  auto tuple = builder.AddInstruction(HloInstruction::CreateTuple({negate}));
  auto tuple_element = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(f32vec100_, tuple, 0));
  auto slice = builder.AddInstruction(
      HloInstruction::CreateSlice(f32vec10_, tuple_element, {0}, {10}, {1}));
  auto broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(f32a100x10_, slice, {1}));
  builder.AddInstruction(HloInstruction::CreateTuple({tuple, broadcast}));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());
  auto assignment_orig = RunBufferAssignment(module.get());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      ConvertToProtoAndBack(assignment_orig.get(), module.get()));

  // The instructions should not share buffers.
  EXPECT_NE(GetTopLevelAllocation(*assignment, broadcast),
            GetTopLevelAllocation(*assignment, negate));
  EXPECT_NE(GetTopLevelAllocation(*assignment, broadcast),
            GetTopLevelAllocation(*assignment, slice));
  EXPECT_NE(GetTopLevelAllocation(*assignment, negate),
            GetTopLevelAllocation(*assignment, slice));
}

TEST_F(BufferAssignmentTest, DoNotReuseOversizedOutputBuffer) {
  // This computation is very similar to ReuseNonOperandBuffer except the
  // broadcast has a smaller output than the negate. This should block reuse of
  // negate's buffer by broadcast because the output buffer(s) of a computation
  // should be exactly sized for the value.
  //
  // param ---> (negate) ---> (slice) ---> (broadcast)
  //
  // Neither negate nor slice may share a buffer with broadcast.
  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec100_, "param0"));
  // Negate output is 100 elements.
  auto negate = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100_, HloOpcode::kNegate, param0));
  // Slice output is 10 elements.
  auto slice = builder.AddInstruction(
      HloInstruction::CreateSlice(f32vec10_, negate, {0}, {10}, {1}));
  // Broadcast output is 40 elements.
  auto broadcast = builder.AddInstruction(HloInstruction::CreateBroadcast(
      ShapeUtil::MakeShape(F32, {10, 4}), slice, {0}));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());
  auto assignment = RunBufferAssignment(module.get());

  // The broadcast output buffer cannot be shared.
  EXPECT_NE(GetTopLevelAllocation(*assignment, broadcast),
            GetTopLevelAllocation(*assignment, negate));
  EXPECT_NE(GetTopLevelAllocation(*assignment, broadcast),
            GetTopLevelAllocation(*assignment, slice));
}

TEST_F(BufferAssignmentTest, ReuseOutputBufferIfExactlySized) {
  // This is identical to DoNotReuseOversizedOutputBuffer except the broadcast
  // output is exactly the same size as the negate (rather than being
  // smaller). This enables reuse of negate's buffer by the broadcast because
  // the output buffer will be sized exactly to its value.
  //
  // param ---> (negate) ---> (slice) ---> (broadcast)
  //
  // The negate should *not* share a buffer with broadcast.
  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec100_, "param0"));
  // Negate output is 100 elements.
  auto negate = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100_, HloOpcode::kNegate, param0));
  auto slice = builder.AddInstruction(
      HloInstruction::CreateSlice(f32vec10_, negate, {0}, {10}, {1}));
  // Broadcast output is 40 elements.
  auto broadcast = builder.AddInstruction(HloInstruction::CreateBroadcast(
      ShapeUtil::MakeShape(F32, {10, 10}), slice, {0}));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());
  auto assignment = RunBufferAssignment(module.get());

  // negate and broadcast should share a buffer.
  EXPECT_TRUE(assignment->HasTopLevelAllocation(broadcast));
  auto& buffer_for_bcast = GetTopLevelAllocation(*assignment, broadcast);
  EXPECT_EQ(buffer_for_bcast, GetTopLevelAllocation(*assignment, negate));

  // Slice should have its own buffer.
  EXPECT_NE(buffer_for_bcast, GetTopLevelAllocation(*assignment, slice));
}

TEST_F(BufferAssignmentTest, DoNotReuseOversizedOutputBufferInTuple) {
  // This computation is very similar to ReuseNonOperandBuffer except the
  // broadcast has a smaller output than the negate, and the broadcast is
  // contained in the computation output as a tuple element. This should block
  // reuse of the negate's buffer by the broadcast because the output buffer(s)
  // of a computation should be exactly sized for the value. This includes those
  // buffers aliased in the output (eg, contained as tuple elements).
  //
  // param ---> (negate) ---> (slice) ---> (broadcast) --> (tuple)
  //
  // Neither negate nor slice may share a buffer with broadcast.
  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec100_, "param0"));
  // Negate output is 100 elements.
  auto negate = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100_, HloOpcode::kNegate, param0));
  // Slice output is 10 elements.
  auto slice = builder.AddInstruction(
      HloInstruction::CreateSlice(f32vec10_, negate, {0}, {10}, {1}));
  // Broadcast output is 40 elements.
  auto broadcast = builder.AddInstruction(HloInstruction::CreateBroadcast(
      ShapeUtil::MakeShape(F32, {10, 4}), slice, {0}));
  builder.AddInstruction(HloInstruction::CreateTuple({broadcast}));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());
  auto assignment = RunBufferAssignment(module.get());

  // The broadcast output buffer cannot be shared.
  EXPECT_NE(GetTopLevelAllocation(*assignment, broadcast),
            GetTopLevelAllocation(*assignment, negate));
  EXPECT_NE(GetTopLevelAllocation(*assignment, broadcast),
            GetTopLevelAllocation(*assignment, slice));
}

TEST_F(BufferAssignmentTest, EmbeddedComputationBuffers) {
  // Verify that buffers for embedded computations are properly marked as
  // thread-local and that embedded parameters are not marked as
  // is_entry_computation_parameter.
  auto module = CreateNewVerifiedModule();
  auto vec_shape = ShapeUtil::MakeShape(F32, {42});
  auto scalar_shape = ShapeUtil::MakeShape(F32, {});

  // Create a scalar computation to use in a map.
  auto map_builder = HloComputation::Builder(TestName() + "_map");
  auto map_param = map_builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_shape, "map_param"));
  auto map_root = map_builder.AddInstruction(
      HloInstruction::CreateUnary(scalar_shape, HloOpcode::kNegate, map_param));
  auto map_computation = module->AddEmbeddedComputation(map_builder.Build());

  // Create a vector computation to use in a kCall.
  auto call_builder = HloComputation::Builder(TestName() + "_call");
  auto call_param = call_builder.AddInstruction(
      HloInstruction::CreateParameter(0, vec_shape, "vec_param"));
  auto call_root = call_builder.AddInstruction(
      HloInstruction::CreateUnary(vec_shape, HloOpcode::kExp, call_param));
  auto call_computation = module->AddEmbeddedComputation(call_builder.Build());

  // Create entry computation which kCalls call_computation and then calls map
  // with map_computation on the result.
  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, vec_shape, "param"));
  auto call = builder.AddInstruction(
      HloInstruction::CreateCall(vec_shape, {param}, call_computation));
  auto map = builder.AddInstruction(
      HloInstruction::CreateMap(vec_shape, {call}, map_computation));
  module->AddEntryComputation(builder.Build());

  auto assignment = RunBufferAssignment(module.get());

  // Allocations for the map computation should be thread-local and not
  // live-out.
  auto& map_param_alloc = GetTopLevelAllocation(*assignment, map_param);
  EXPECT_FALSE(map_param_alloc.is_entry_computation_parameter());
  EXPECT_FALSE(map_param_alloc.maybe_live_out());
  EXPECT_TRUE(map_param_alloc.is_thread_local());

  auto& map_root_alloc = GetTopLevelAllocation(*assignment, map_root);
  EXPECT_FALSE(map_root_alloc.is_entry_computation_parameter());
  EXPECT_FALSE(map_root_alloc.maybe_live_out());
  EXPECT_TRUE(map_root_alloc.is_thread_local());

  // Allocations for the call computation should not be thread-local.
  auto& call_param_alloc = GetTopLevelAllocation(*assignment, call_param);
  EXPECT_TRUE(call_param_alloc.is_entry_computation_parameter());
  EXPECT_FALSE(call_param_alloc.maybe_live_out());
  EXPECT_FALSE(call_param_alloc.is_thread_local());

  auto& call_root_alloc = GetTopLevelAllocation(*assignment, call_root);
  EXPECT_FALSE(call_root_alloc.is_entry_computation_parameter());
  EXPECT_FALSE(call_root_alloc.is_thread_local());

  // Entry computation allocations can be marked liveout and
  // is_entry_computation_parameter.
  auto& param_alloc = GetTopLevelAllocation(*assignment, param);
  EXPECT_TRUE(param_alloc.is_entry_computation_parameter());
  EXPECT_FALSE(param_alloc.maybe_live_out());
  EXPECT_FALSE(param_alloc.is_thread_local());

  auto& map_alloc = GetTopLevelAllocation(*assignment, map);
  EXPECT_FALSE(map_alloc.is_entry_computation_parameter());
  EXPECT_TRUE(map_alloc.maybe_live_out());
  EXPECT_FALSE(map_alloc.is_thread_local());
}

TEST_F(BufferAssignmentTest, EmbeddedComputationConstantAndTupleBuffers) {
  // Verify that constants in thread-local computations respect
  // allocate_buffers_for_constants (marked as constant rather than
  // thread-local, or omitted when disabled), and tuple buffers in thread-local
  // computations are marked as thread-local.
  auto module = CreateNewVerifiedModule();
  Shape scalar_shape = ShapeUtil::MakeShape(F32, {});

  auto map_builder = HloComputation::Builder(TestName() + "_map");
  auto map_param = map_builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_shape, "map_param"));
  auto map_const = map_builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(2.0f)));
  auto map_tuple = map_builder.AddInstruction(
      HloInstruction::CreateTuple({map_param, map_const}));
  auto map_gte0 = map_builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape, map_tuple, 0));
  auto map_gte1 = map_builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape, map_tuple, 1));
  auto map_root = map_builder.AddInstruction(HloInstruction::CreateBinary(
      scalar_shape, HloOpcode::kAdd, map_gte0, map_gte1));
  HloComputation* map_computation =
      module->AddEmbeddedComputation(map_builder.Build());

  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_shape, "param"));
  builder.AddInstruction(
      HloInstruction::CreateMap(scalar_shape, {param}, map_computation));
  module->AddEntryComputation(builder.Build());

  // 1. With allocate_buffers_for_constants = true:
  std::unique_ptr<BufferAssignment> assignment_with_consts =
      RunBufferAssignment(module.get());
  EXPECT_TRUE(assignment_with_consts->HasTopLevelAllocation(map_const));
  const BufferAllocation& const_alloc =
      GetTopLevelAllocation(*assignment_with_consts, map_const);
  EXPECT_TRUE(const_alloc.is_constant());
  EXPECT_FALSE(const_alloc.is_thread_local());

  const BufferAllocation& tuple_alloc =
      GetTopLevelAllocation(*assignment_with_consts, map_tuple);
  EXPECT_TRUE(tuple_alloc.is_thread_local());
  EXPECT_FALSE(tuple_alloc.is_tuple());

  const BufferAllocation& root_alloc =
      GetTopLevelAllocation(*assignment_with_consts, map_root);
  EXPECT_TRUE(root_alloc.is_thread_local());

  // 2. With allocate_buffers_for_constants = false:
  std::unique_ptr<BufferAssignment> assignment_no_consts =
      RunBufferAssignmentNoBuffersForConstants(module.get());
  EXPECT_FALSE(assignment_no_consts->HasTopLevelAllocation(map_const));
  EXPECT_TRUE(GetTopLevelAllocation(*assignment_no_consts, map_tuple)
                  .is_thread_local());
  EXPECT_TRUE(
      GetTopLevelAllocation(*assignment_no_consts, map_root).is_thread_local());
}

TEST_F(BufferAssignmentTest, CustomCallEmbeddedComputationBuffers) {
  // Verify that buffers for embedded computations in a custom call are properly
  // marked as thread-local.
  auto module = CreateNewVerifiedModule();
  auto scalar_shape = ShapeUtil::MakeShape(F32, {});

  // Create a scalar computation to use in a map.
  auto map_builder = HloComputation::Builder(TestName() + "_map");
  auto map_param = map_builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_shape, "map_param"));
  auto map_root = map_builder.AddInstruction(
      HloInstruction::CreateUnary(scalar_shape, HloOpcode::kNegate, map_param));
  auto map_computation = module->AddEmbeddedComputation(map_builder.Build());

  // Create entry computation with a custom call on map_computation.
  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_shape, "param"));
  builder.AddInstruction(HloInstruction::CreateCustomCall(
      scalar_shape, {param}, map_computation, "call_name"));
  module->AddEntryComputation(builder.Build());

  auto assignment = RunBufferAssignment(module.get());

  // Allocations for the map computation should be thread-local and not
  // live-out.
  auto& map_param_alloc = GetTopLevelAllocation(*assignment, map_param);
  EXPECT_FALSE(map_param_alloc.is_entry_computation_parameter());
  EXPECT_FALSE(map_param_alloc.maybe_live_out());
  EXPECT_TRUE(map_param_alloc.is_thread_local());

  auto& map_root_alloc = GetTopLevelAllocation(*assignment, map_root);
  EXPECT_FALSE(map_root_alloc.is_entry_computation_parameter());
  EXPECT_FALSE(map_root_alloc.maybe_live_out());
  EXPECT_TRUE(map_root_alloc.is_thread_local());
}

TEST_F(BufferAssignmentTest, CustomCallSubcomputationBuffers) {
  // Verify that buffers for subcomputations in a custom call are properly
  // marked as thread-local.
  auto module = CreateNewVerifiedModule();
  auto scalar_shape = ShapeUtil::MakeShape(F32, {});

  auto subcomputation_builder =
      HloComputation::Builder(TestName() + "_subcomputation");
  auto subcomputation_param = subcomputation_builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_shape, "subcomputation_param"));
  auto subcomputation_root =
      subcomputation_builder.AddInstruction(HloInstruction::CreateUnary(
          scalar_shape, HloOpcode::kNegate, subcomputation_param));
  auto subcomputation =
      module->AddEmbeddedComputation(subcomputation_builder.Build());

  // Create a scalar computation to use in a map.
  auto map_builder = HloComputation::Builder(TestName() + "_map");
  auto map_param = map_builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_shape, "map_param"));
  auto map_root = map_builder.AddInstruction(
      HloInstruction::CreateCall(scalar_shape, {map_param}, subcomputation));
  auto map_computation = module->AddEmbeddedComputation(map_builder.Build());

  // Create entry computation with a custom call on map_computation.
  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_shape, "param"));
  builder.AddInstruction(HloInstruction::CreateCustomCall(
      scalar_shape, {param}, map_computation, "call_name"));
  module->AddEntryComputation(builder.Build());

  auto assignment = RunBufferAssignment(module.get());

  // Allocations for the map computation should be thread-local and not
  // live-out.
  auto& map_param_alloc = GetTopLevelAllocation(*assignment, map_param);
  EXPECT_FALSE(map_param_alloc.is_entry_computation_parameter());
  EXPECT_FALSE(map_param_alloc.maybe_live_out());
  EXPECT_TRUE(map_param_alloc.is_thread_local());

  auto& map_root_alloc = GetTopLevelAllocation(*assignment, map_root);
  EXPECT_FALSE(map_root_alloc.is_entry_computation_parameter());
  EXPECT_FALSE(map_root_alloc.maybe_live_out());
  EXPECT_TRUE(map_root_alloc.is_thread_local());

  // Allocations for the subcomputation should be thread-local and not
  // live-out.
  auto& subcomputation_param_alloc =
      GetTopLevelAllocation(*assignment, subcomputation_param);
  EXPECT_FALSE(subcomputation_param_alloc.is_entry_computation_parameter());
  EXPECT_FALSE(subcomputation_param_alloc.maybe_live_out());
  EXPECT_TRUE(subcomputation_param_alloc.is_thread_local());

  auto& subcomputation_root_alloc =
      GetTopLevelAllocation(*assignment, subcomputation_root);
  EXPECT_FALSE(subcomputation_root_alloc.is_entry_computation_parameter());
  EXPECT_FALSE(subcomputation_root_alloc.maybe_live_out());
  EXPECT_TRUE(subcomputation_root_alloc.is_thread_local());
}

TEST_F(BufferAssignmentTest, TupleParameterAsOutput) {
  // Test a computation that returns a tuple parameter.
  auto builder = HloComputation::Builder(TestName());
  auto tuple_param = builder.AddInstruction(HloInstruction::CreateParameter(
      0,
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(PRED, {1, 2, 3, 4}),
                                 ShapeUtil::MakeShape(F32, {}),
                                 ShapeUtil::MakeShape(S32, {42})}),
      "param0"));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());
  auto assignment = RunBufferAssignment(module.get());

  // There should be four allocations: one for vector of pointers, and one for
  // each tuple element.
  EXPECT_EQ(4, assignment->Allocations().size());

  // Verify each buffer allocation is marked as an entry computation parameter
  // and is liveout.
  ShapeUtil::ForEachSubshape(
      tuple_param->shape(),
      [this, &assignment, tuple_param](const Shape& /*subshape*/,
                                       const ShapeIndex& index) {
        auto allocation = GetAllocation(*assignment, tuple_param, index);
        EXPECT_TRUE(allocation.is_entry_computation_parameter());
        EXPECT_EQ(0, allocation.parameter_number());
        EXPECT_TRUE(allocation.maybe_live_out());
      });
}

TEST_F(BufferAssignmentTest, ElementOfNestedTupleParameterAsOutput) {
  // Test a computation which returns a GetElementTuple of a nested tuple
  // parameter.
  auto builder = HloComputation::Builder(TestName());
  auto tuple_param = builder.AddInstruction(HloInstruction::CreateParameter(
      0,
      ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeShape(PRED, {1, 2, 3, 4}),
           ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(S32, {42}),
                                      ShapeUtil::MakeShape(S32, {101})})}),
      "param0"));
  auto tuple_element =
      builder.AddInstruction(HloInstruction::CreateGetTupleElement(
          ShapeUtil::GetSubshape(tuple_param->shape(), {1}), tuple_param, 1));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());
  auto assignment = RunBufferAssignment(module.get());

  // Only some of the elements of the input param are liveout.
  EXPECT_FALSE(
      GetAllocation(*assignment, tuple_param, /*index=*/{}).maybe_live_out());
  // Tuple element at index={1} is live out because GetTupleElement({1})
  // forwards a pointer to this allocation (instead of defining its own buffer).
  EXPECT_TRUE(
      GetAllocation(*assignment, tuple_param, /*index=*/{1}).maybe_live_out());
  EXPECT_TRUE(GetAllocation(*assignment, tuple_param, /*index=*/{1, 0})
                  .maybe_live_out());
  EXPECT_TRUE(GetAllocation(*assignment, tuple_param, /*index=*/{1, 1})
                  .maybe_live_out());

  // The GetTupleElement output is liveout.
  EXPECT_TRUE(
      GetTopLevelAllocation(*assignment, tuple_element).maybe_live_out());

  // Verify that the GetTupleElement allocations of its elements match the
  // corresponding tuple parameter allocations because they alias.
  EXPECT_EQ(GetAllocation(*assignment, tuple_param, /*index=*/{1, 0}),
            GetAllocation(*assignment, tuple_element, /*index=*/{0}));
  EXPECT_EQ(GetAllocation(*assignment, tuple_param, /*index=*/{1, 1}),
            GetAllocation(*assignment, tuple_element, /*index=*/{1}));

  // GetTupleElement forwards a pointer to its underlying buffer, so verify
  // that it has the same allocation than the corresponding parameter element.
  EXPECT_EQ(GetAllocation(*assignment, tuple_param, /*index=*/{1}),
            GetTopLevelAllocation(*assignment, tuple_element));
}

TEST_F(BufferAssignmentTest, TupleConstantAsOutput) {
  // Test that a tuple constant which is forwarded to the computation output
  // is properly handled.
  auto builder = HloComputation::Builder(TestName());
  Literal elements[] = {LiteralUtil::CreateR0<int64_t>(0),
                        LiteralUtil::CreateR0<int64_t>(1)};
  builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::MakeTuple({&elements[0], &elements[1]})));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());
  auto assignment = RunBufferAssignment(module.get());

  EXPECT_EQ(3, assignment->Allocations().size());
}

TEST_F(BufferAssignmentTest, TupleCustomCallAsOutput) {
  // Test a computation which returns a tuple custom call value.
  auto builder = HloComputation::Builder(TestName());
  auto custom_call = builder.AddInstruction(HloInstruction::CreateCustomCall(
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(PRED, {1, 2, 3, 4}),
                                 ShapeUtil::MakeShape(S32, {101})}),
      /*operands=*/{}, /*custom_call_target=*/"foo_function"));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());
  auto assignment = RunBufferAssignment(module.get());

  EXPECT_EQ(3, assignment->Allocations().size());
  EXPECT_TRUE(
      GetAllocation(*assignment, custom_call, /*index=*/{}).maybe_live_out());
  EXPECT_TRUE(
      GetAllocation(*assignment, custom_call, /*index=*/{0}).maybe_live_out());
  EXPECT_TRUE(
      GetAllocation(*assignment, custom_call, /*index=*/{1}).maybe_live_out());
}

TEST_F(BufferAssignmentTest, CustomCallAliasedBuffer) {
  // Test a computation with custom call aliasing.
  const char* const kModuleString = R"(
    HloModule xla_computation_f
    ENTRY xla_computation_f {
      parameter.1 = f32[2,3,4,5] parameter(0)
      parameter.2 = f32[2,3,4,5] parameter(1)
      add = f32[2,3,4,5] add(parameter.1, parameter.2)
      ROOT custom-call = f32[2,3,4,5] custom-call(add, parameter.2), custom_call_target="dm_softmax", operand_layout_constraints={f32[2,3,4,5], f32[2,3,4,5]}, output_to_operand_aliasing={{}: (0, {})}
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnUnverifiedModule(kModuleString));
  std::unique_ptr<BufferAssignment> assignment =
      RunBufferAssignment(module.get());
  HloInstruction* custom_call = module->entry_computation()->root_instruction();
  EXPECT_TRUE(
      assignment->SharesTopLevelSlice(custom_call, custom_call->operand(0)));
}

TEST_F(BufferAssignmentTest, TupleCallAsOutput) {
  // Test a computation which returns a tuple call value.
  auto module = CreateNewVerifiedModule();
  auto elem_shape = f32vec4_;
  auto tuple_shape = ShapeUtil::MakeTupleShape({elem_shape});

  auto sub_builder = HloComputation::Builder(TestName() + "_sub");
  auto sub_param = sub_builder.AddInstruction(
      HloInstruction::CreateParameter(0, elem_shape, "sub_param"));
  auto sub_tuple =
      sub_builder.AddInstruction(HloInstruction::CreateTuple({sub_param}));
  auto sub_computation = module->AddEmbeddedComputation(sub_builder.Build());

  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, elem_shape, "param"));
  auto call = builder.AddInstruction(
      HloInstruction::CreateCall(tuple_shape, {param}, sub_computation));
  module->AddEntryComputation(builder.Build());

  auto assignment = RunBufferAssignment(module.get());

  EXPECT_EQ(2, assignment->Allocations().size());
  // Buffers for call are colocated with the sub-computation.
  EXPECT_EQ(GetAllocation(*assignment, call, /*index=*/{}),
            GetAllocation(*assignment, sub_tuple, /*index=*/{}));
  EXPECT_EQ(GetAllocation(*assignment, call, /*index=*/{0}),
            GetAllocation(*assignment, sub_param, /*index=*/{}));

  // The parameter isn't aliased with the result tuple, but it is aliased with
  // the call operand.
  EXPECT_NE(GetTopLevelAllocation(*assignment, param),
            GetTopLevelAllocation(*assignment, sub_tuple));
  EXPECT_EQ(GetTopLevelAllocation(*assignment, param),
            GetTopLevelAllocation(*assignment, sub_param));
}

TEST_F(BufferAssignmentTest, TupleChainedCallAsOutput) {
  // Test a chain of calls with tuple output. The chain looks like:
  // A: call(B, tuple(param))
  // B: call(C, param)
  // C: call(D, param)
  // D: param
  auto module = CreateNewVerifiedModule();
  auto elem_shape = f32vec4_;
  auto tuple_shape = ShapeUtil::MakeTupleShape({elem_shape});

  auto d_builder = HloComputation::Builder(TestName() + "_d");
  auto d_param = d_builder.AddInstruction(
      HloInstruction::CreateParameter(0, tuple_shape, "d_param"));
  auto d_computation = d_builder.Build();

  auto c_builder = HloComputation::Builder(TestName() + "_c");
  auto c_param = c_builder.AddInstruction(
      HloInstruction::CreateParameter(0, tuple_shape, "c_param"));
  auto c_call = c_builder.AddInstruction(
      HloInstruction::CreateCall(tuple_shape, {c_param}, d_computation.get()));
  auto c_computation = c_builder.Build();

  auto b_builder = HloComputation::Builder(TestName() + "_b");
  auto b_param = b_builder.AddInstruction(
      HloInstruction::CreateParameter(0, tuple_shape, "b_param"));
  auto b_call = b_builder.AddInstruction(
      HloInstruction::CreateCall(tuple_shape, {b_param}, c_computation.get()));
  auto b_computation = b_builder.Build();

  auto a_builder = HloComputation::Builder(TestName());
  auto a_param = a_builder.AddInstruction(
      HloInstruction::CreateParameter(0, elem_shape, "param"));
  auto a_tuple =
      a_builder.AddInstruction(HloInstruction::CreateTuple({a_param}));
  auto a_call = a_builder.AddInstruction(
      HloInstruction::CreateCall(tuple_shape, {a_tuple}, b_computation.get()));
  auto a_computation = a_builder.Build();

  // Add the computations in an order that doesn't match the dependency
  // post-order, to shake out more possible bugs.
  module->AddEmbeddedComputation(std::move(d_computation));
  module->AddEmbeddedComputation(std::move(c_computation));
  module->AddEntryComputation(std::move(a_computation));
  module->AddEmbeddedComputation(std::move(b_computation));

  auto assignment = RunBufferAssignment(module.get());

  // Buffers for call are colocated with the sub-computations.
  EXPECT_EQ(GetAllocation(*assignment, a_call, /*index=*/{}),
            GetAllocation(*assignment, b_call, /*index=*/{}));
  EXPECT_EQ(GetAllocation(*assignment, b_call, /*index=*/{}),
            GetAllocation(*assignment, c_call, /*index=*/{}));
  EXPECT_EQ(GetAllocation(*assignment, c_call, /*index=*/{}),
            GetAllocation(*assignment, d_param, /*index=*/{}));
  EXPECT_EQ(GetAllocation(*assignment, a_call, /*index=*/{0}),
            GetAllocation(*assignment, b_call, /*index=*/{0}));
  EXPECT_EQ(GetAllocation(*assignment, b_call, /*index=*/{0}),
            GetAllocation(*assignment, c_call, /*index=*/{0}));
  EXPECT_EQ(GetAllocation(*assignment, c_call, /*index=*/{0}),
            GetAllocation(*assignment, d_param, /*index=*/{0}));

  EXPECT_TRUE(BuffersDistinct({a_param}, {b_param}, *assignment));
  EXPECT_TRUE(BuffersDistinct({a_param}, {c_param}, *assignment));
  EXPECT_TRUE(BuffersDistinct({a_param}, {d_param}, *assignment));

  EXPECT_EQ(GetAllocation(*assignment, b_param, /*index=*/{0}),
            GetAllocation(*assignment, c_param, /*index=*/{0}));
  EXPECT_EQ(GetAllocation(*assignment, c_param, /*index=*/{0}),
            GetAllocation(*assignment, d_param, /*index=*/{0}));
}

TEST_F(BufferAssignmentTest, BitcastAsOutput) {
  // Test a computation which returns a bitcast value.
  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {42}), "param"));
  auto bitcast = builder.AddInstruction(
      HloInstruction::CreateBitcast(param->shape(), param));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());
  auto assignment = RunBufferAssignment(module.get());

  // Bitcast should get the same allocation as the param.
  EXPECT_EQ(1, assignment->Allocations().size());
  EXPECT_EQ(GetTopLevelAllocation(*assignment, param),
            GetTopLevelAllocation(*assignment, bitcast));
}

TEST_F(BufferAssignmentTest, TupleBufferNotReused) {
  // Test a computation that returns a tuple parameter.
  auto builder = HloComputation::Builder(TestName());
  auto scalar_shape = ShapeUtil::MakeShape(F32, {});
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_shape, "param0"));
  auto tuple = builder.AddInstruction(HloInstruction::CreateTuple({param}));
  auto tuple_element = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape, tuple, 0));
  auto copy = builder.AddInstruction(HloInstruction::CreateUnary(
      scalar_shape, HloOpcode::kCopy, tuple_element));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());
  auto assignment_orig = RunBufferAssignment(module.get());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      ConvertToProtoAndBack(assignment_orig.get(), module.get()));

  // There should be no buffer reuse. The copy should not reuse the tuple
  // buffer.
  EXPECT_EQ(3, assignment->Allocations().size());
  EXPECT_NE(GetTopLevelAllocation(*assignment, tuple),
            GetTopLevelAllocation(*assignment, copy));
}

TEST_F(BufferAssignmentTest, OneTempAllocation) {
  // Test a computation that requires multiple temp buffers, and ensure they
  // are combined into a single allocation.
  auto builder = HloComputation::Builder(TestName());
  Shape shape_2x3 = ShapeUtil::MakeShape(F32, {2, 3});
  Shape shape_2x4 = ShapeUtil::MakeShape(F32, {2, 4});
  Shape shape_3x4 = ShapeUtil::MakeShape(F32, {3, 4});
  Shape shape_4x4 = ShapeUtil::MakeShape(F32, {4, 4});
  Shape shape_5x4 = ShapeUtil::MakeShape(F32, {5, 4});

  // There should be separate temp buffers for dot_ab and dot_bc.
  auto param_a = builder.AddInstruction(
      HloInstruction::CreateParameter(0, shape_2x3, "param_a"));
  auto param_b = builder.AddInstruction(
      HloInstruction::CreateParameter(1, shape_3x4, "param_b"));
  auto param_c = builder.AddInstruction(
      HloInstruction::CreateParameter(2, shape_4x4, "param_c"));
  DotDimensionNumbers dot_dnums;
  dot_dnums.add_lhs_contracting_dimensions(1);
  dot_dnums.add_rhs_contracting_dimensions(0);
  PrecisionConfig precision_config;
  precision_config.mutable_operand_precision()->Resize(
      2, PrecisionConfig::DEFAULT);
  auto dot_ab = builder.AddInstruction(HloInstruction::CreateDot(
      shape_2x4, param_a, param_b, dot_dnums, precision_config));
  auto dot_bc = builder.AddInstruction(HloInstruction::CreateDot(
      shape_3x4, param_b, param_c, dot_dnums, precision_config));
  builder.AddInstruction(
      HloInstruction::CreateConcatenate(shape_5x4, {dot_ab, dot_bc}, 0));

  // Run buffer assignment with alignment=1.
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());
  auto assignment = RunBufferAssignment(module.get(), /*alignment=*/1);

  // There are 5 allocations: 3 parameters, 1 output, and 1 temp.
  EXPECT_EQ(5, assignment->Allocations().size());

  // Ensure the temp buffers for dot_ab and dot_bc share a single allocation,
  // and each occupies different slices of that allocation.
  BufferAllocation::Slice slice_ab =
      assignment->GetUniqueTopLevelSlice(dot_ab).value();
  BufferAllocation::Slice slice_bc =
      assignment->GetUniqueTopLevelSlice(dot_bc).value();
  EXPECT_EQ(slice_ab.allocation(), slice_bc.allocation());
  EXPECT_NE(slice_ab, slice_bc);
  EXPECT_EQ(32, slice_ab.size());
  EXPECT_EQ(48, slice_bc.size());
  EXPECT_EQ(80, slice_ab.allocation()->size());
  EXPECT_EQ(80, slice_bc.allocation()->size());

  // Re-run buffer assignment with alignment=64.
  assignment = RunBufferAssignment(module.get(), /*alignment=*/64);
  EXPECT_EQ(5, assignment->Allocations().size());
  slice_ab = assignment->GetUniqueTopLevelSlice(dot_ab).value();
  slice_bc = assignment->GetUniqueTopLevelSlice(dot_bc).value();
  EXPECT_EQ(slice_ab.allocation(), slice_bc.allocation());
  EXPECT_NE(slice_ab, slice_bc);
  EXPECT_EQ(32, slice_ab.size());
  EXPECT_EQ(48, slice_bc.size());
  // Ensure the offsets and allocation size account for the alignment, without
  // assuming which buffer gets assigned first.
  if (slice_ab.offset() == 0) {
    EXPECT_EQ(64, slice_bc.offset());
    EXPECT_EQ(64 + 48, slice_ab.allocation()->size());
    EXPECT_EQ(64 + 48, slice_bc.allocation()->size());
  } else {
    EXPECT_EQ(64, slice_ab.offset());
    EXPECT_EQ(0, slice_bc.offset());
    EXPECT_EQ(64 + 32, slice_ab.allocation()->size());
    EXPECT_EQ(64 + 32, slice_bc.allocation()->size());
  }
}

TEST_F(BufferAssignmentTest, TempAllocationLimitResetsBuffer) {
  // Test that temporary buffers are combined into allocations up to the limit
  // specified by xla_multiheap_size_constraint_per_heap.
  auto builder = HloComputation::Builder(TestName());
  Shape shape_10x10 = ShapeUtil::MakeShape(F32, {10, 10});
  Shape shape_40x10 = ShapeUtil::MakeShape(F32, {40, 10});

  auto param_a = builder.AddInstruction(
      HloInstruction::CreateParameter(0, shape_10x10, "param_a"));
  auto param_b = builder.AddInstruction(
      HloInstruction::CreateParameter(1, shape_10x10, "param_b"));
  auto param_c = builder.AddInstruction(
      HloInstruction::CreateParameter(2, shape_10x10, "param_c"));
  auto param_d = builder.AddInstruction(
      HloInstruction::CreateParameter(3, shape_10x10, "param_d"));
  auto param_e = builder.AddInstruction(
      HloInstruction::CreateParameter(4, shape_10x10, "param_e"));
  DotDimensionNumbers dot_dnums;
  dot_dnums.add_lhs_contracting_dimensions(1);
  dot_dnums.add_rhs_contracting_dimensions(0);
  PrecisionConfig precision_config;
  precision_config.mutable_operand_precision()->Resize(
      2, PrecisionConfig::DEFAULT);
  auto dot_ab = builder.AddInstruction(HloInstruction::CreateDot(
      shape_10x10, param_a, param_b, dot_dnums, precision_config));
  auto dot_bc = builder.AddInstruction(HloInstruction::CreateDot(
      shape_10x10, param_b, param_c, dot_dnums, precision_config));
  auto dot_cd = builder.AddInstruction(HloInstruction::CreateDot(
      shape_10x10, param_c, param_d, dot_dnums, precision_config));
  auto dot_de = builder.AddInstruction(HloInstruction::CreateDot(
      shape_10x10, param_d, param_e, dot_dnums, precision_config));
  builder.AddInstruction(HloInstruction::CreateConcatenate(
      shape_40x10, {dot_ab, dot_bc, dot_cd, dot_de}, 0));

  // Run buffer assignment with alignment=1.
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_multiheap_size_constraint_per_heap(801);
  auto assignment = RunBufferAssignment(module.get(), /*alignment=*/1);

  // 5 params allocations, 1 output, and 2 temp allocations.
  // Dots are size 400. 400+400=800 < 801, so two dots fit in one allocation.
  // The next dot comes: 800+400=1200 >= 801, so we reset to a new allocation.
  // The new allocation takes 400, and 400+400=800 < 801 for the next dot.
  // So we expect 2 allocations of size 800.
  EXPECT_EQ(8, assignment->Allocations().size());

  BufferAllocation::Slice slice_ab =
      assignment->GetUniqueTopLevelSlice(dot_ab).value();
  BufferAllocation::Slice slice_bc =
      assignment->GetUniqueTopLevelSlice(dot_bc).value();
  BufferAllocation::Slice slice_cd =
      assignment->GetUniqueTopLevelSlice(dot_cd).value();
  BufferAllocation::Slice slice_de =
      assignment->GetUniqueTopLevelSlice(dot_de).value();

  EXPECT_EQ(400, slice_ab.size());
  EXPECT_EQ(400, slice_bc.size());
  EXPECT_EQ(400, slice_cd.size());
  EXPECT_EQ(400, slice_de.size());

  EXPECT_EQ(800, slice_ab.allocation()->size());
  EXPECT_EQ(800, slice_bc.allocation()->size());
  EXPECT_EQ(800, slice_cd.allocation()->size());
  EXPECT_EQ(800, slice_de.allocation()->size());

  absl::flat_hash_set<const BufferAllocation*> allocs = {
      slice_ab.allocation(), slice_bc.allocation(), slice_cd.allocation(),
      slice_de.allocation()};
  EXPECT_EQ(allocs.size(), 2);
}

TEST_F(BufferAssignmentTest, TrivialPeakBuffers) {
  // paramscalar -(bc)- (mul) -- (add) -- (sub)
  //                     /        /        /
  // param0[100] -------/        /        /
  //                            /        /
  // param1[100] --------------/--------/
  auto builder = HloComputation::Builder(TestName());
  auto paramscalar =
      builder.AddInstruction(HloInstruction::CreateParameter(0, r0f32_, "p"));
  auto broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(f32vec100_, paramscalar, {}));
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32vec100_, "p1"));
  auto param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, f32vec100_, "p2"));
  auto mul = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_, HloOpcode::kMultiply, broadcast, param0));
  auto add = builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec100_, HloOpcode::kAdd, mul, param1));
  auto sub = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec100_, HloOpcode::kSubtract, add, param1));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  auto buffers = RunBufferAssignment(module.get());

  const BufferAllocation& mul_buffer = GetTopLevelAllocation(*buffers, mul);
  const std::vector<const HloValue*>& peak_buffers =
      buffers->PeakMemoryLogicalBuffers(mul_buffer);
  ASSERT_EQ(peak_buffers.size(), 1);
  EXPECT_EQ(peak_buffers[0]->instruction(), sub);
}

TEST_F(BufferAssignmentTest, PeakBuffers) {
  // Compute the peak liveness buffers of the following sequence:
  //
  //   %param = ...
  //   %log = log(%param)
  //   %rev = reverse(%log)
  //   %neg = neg(%param)
  //   %concat = concat(%rev, %neg)
  //   ROOT %root = slice(concat)
  //
  // In the temporary block, the set of live buffers at peak memory use should
  // be {%rev, %neg, %concat}. This occurs right at the concat itself.
  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec100_, "p"));
  auto log = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100_, HloOpcode::kLog, param));
  auto rev = builder.AddInstruction(
      HloInstruction::CreateReverse(f32vec100_, log, {0}));
  auto neg = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100_, HloOpcode::kNegate, param));
  const Shape concat_shape = ShapeUtil::MakeShape(F32, {200});
  auto concat = builder.AddInstruction(
      HloInstruction::CreateConcatenate(concat_shape, {rev, neg}, 0));
  // Make the root tiny so no interior nodes can share its buffer.
  auto root = builder.AddInstruction(HloInstruction::CreateSlice(

      ShapeUtil::MakeShape(F32, {1}), concat, {0}, {1}, {1}));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  HloSchedule schedule(module.get());
  schedule.set_sequence(module->entry_computation(),
                        {param, log, rev, neg, concat, root});
  CHECK_OK(module->set_schedule(schedule));

  const char* const kExpectedSpatialReport =
      R"(cumulative_size;       size;       offset; used_by_n_values; shapes_list
------------------------------------------------------------
     800B( 50%);       800B;            0;                2; f32[100], f32[200]
   1.2KiB( 75%);       400B;          800;                1; f32[100]
   1.6KiB(100%);       400B;         1200;                1; f32[100]
)";

  const char* const kExpectedTemporalReport =
      R"(cumulative_size;       size;       offset; used_by_n_values; shapes_list
------------------------------------------------------------
     800B( 50%);       800B;          400;                2; f32[100], f32[200]
   1.2KiB( 75%);       400B;            0;                1; f32[100]
   1.6KiB(100%);       400B;         1200;                1; f32[100]
)";

  for (auto algorithm :
       {buffer_assignment::BufferAssignmentAlgorithmProto::DEFAULT,
        buffer_assignment::BufferAssignmentAlgorithmProto::SPATIAL,
        buffer_assignment::BufferAssignmentAlgorithmProto::TEMPORAL,
        buffer_assignment::BufferAssignmentAlgorithmProto::
            BEST_OF_SPATIAL_TEMPORAL}) {
    BufferAssigner::Options opts;
    opts.allocate_buffers_for_constants = true;
    opts.buffer_assignment_algorithm = algorithm;
    auto assignment =
        BufferAssigner::Run(
            module.get(),
            std::make_unique<SequentialHloOrdering>(module->schedule()),
            &BufferSizeBytes, &alias_info_,
            [](LogicalBuffer::Color) { return 1; }, std::move(opts))
            .value();
    const BufferAllocation& buffer = GetTopLevelAllocation(*assignment, concat);
    EXPECT_FALSE(buffer.IsInputOrOutput());
    EXPECT_TRUE(buffer.IsPreallocatedTempBuffer());
    ASSERT_EQ(assignment->assigned_buffers(buffer).size(), 4);

    if (algorithm ==
        buffer_assignment::BufferAssignmentAlgorithmProto::TEMPORAL) {
      EXPECT_EQ(assignment->MemoryUsageReport(buffer, ""),
                kExpectedTemporalReport);
    } else {
      EXPECT_EQ(assignment->MemoryUsageReport(buffer, ""),
                kExpectedSpatialReport);
    }
    const std::vector<const HloValue*>& peak_buffers =
        assignment->PeakMemoryLogicalBuffers(buffer);

    // The peak live set should be concat and its inputs.
    ASSERT_EQ(peak_buffers.size(), 3);
    std::vector<const HloInstruction*> peak_instructions;
    for (const HloValue* logical_buffer : peak_buffers) {
      peak_instructions.push_back(logical_buffer->instruction());
    }
    EXPECT_THAT(peak_instructions, UnorderedElementsAre(rev, neg, concat));
  }
}

TEST_F(BufferAssignmentTest, MemoryUsageReportGroupedByMemorySpace) {
  // Test that MemoryUsageReport and MemoryUsageReportProto correctly group
  // allocations by memory space (color).
  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec100_, "p"));
  builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100_, HloOpcode::kNegate, param));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  auto buffers = RunBufferAssignment(module.get());

  // Test text report: should contain memory space header and total bytes.
  std::string text_report = buffers->MemoryUsageReport();
  EXPECT_THAT(text_report, ::testing::HasSubstr("Memory Space:"));
  EXPECT_THAT(text_report, ::testing::HasSubstr("Total bytes:"));

  // Test proto report: should have at least one memory space entry.
  MemoryUsageReportProto proto_report = buffers->GetMemoryUsageReportProto();
  ASSERT_GE(proto_report.memory_space_allocation_entries_size(), 1);

  // Verify the memory space entry has expected fields.
  const auto& memory_space = proto_report.memory_space_allocation_entries(0);
  EXPECT_GE(memory_space.total_bytes(), 0);
  EXPECT_GE(memory_space.allocation_entries_size(), 1);

  for (const auto& entry : memory_space.allocation_entries()) {
    EXPECT_GE(entry.defining_positions_size(), 1);
  }
}

TEST_F(BufferAssignmentTest, MemoryUsageReportExcludesThreadLocalAllocations) {
  constexpr absl::string_view kHloText = R"(
HloModule host_async_module

%host_computation (host_param: f32[4096]) -> () {
  %host_param = f32[4096]{0} parameter(0)
  ROOT %host_tuple = () tuple()
}, execution_thread="host"

%async_computation (async_param: f32[4096]) -> () {
  %async_param = f32[4096]{0} parameter(0)
  ROOT %host_execute = () custom-call(%async_param), custom_call_target="HostExecute", to_apply=%host_computation
}, execution_thread="host"

ENTRY %main (p: f32[4096]) -> () {
  %p = f32[4096]{0} parameter(0)
  %async_start = ((f32[4096]{0}), (), u32[]) async-start(%p), async_execution_thread="host", calls=%async_computation
  ROOT %async_done = () custom-call-done(%async_start)
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  std::unique_ptr<BufferAssignment> buffers = RunBufferAssignment(module.get());

  const BufferAllocation& host_param_alloc = GetTopLevelAllocation(
      *buffers, FindInstruction(module.get(), "host_param"));
  ASSERT_TRUE(host_param_alloc.is_thread_local());
  EXPECT_EQ(host_param_alloc.color(), 0);
  EXPECT_EQ(host_param_alloc.size(), 4096 * sizeof(float));

  const int64_t expected_total_bytes =
      ComputeTotalAllocationBytes(buffers->ToProto(), /*memory_color=*/0);
  EXPECT_GT(expected_total_bytes, 0);
  MemoryUsageReportProto proto_report =
      buffers->GetMemoryUsageReportProto(/*percentile=*/0.0f);
  ASSERT_EQ(proto_report.memory_space_allocation_entries_size(), 1);
  const MemoryUsageReportProto::AllocationEntryInMemorySpace& memory_space =
      proto_report.memory_space_allocation_entries(0);
  EXPECT_EQ(memory_space.memory_space_color(), 0);
  EXPECT_EQ(memory_space.total_bytes(), expected_total_bytes);
  ASSERT_FALSE(memory_space.allocation_entries().empty());
  EXPECT_EQ(memory_space.allocation_entries().rbegin()->cumulative_size(),
            expected_total_bytes);
  for (const MemoryUsageReportProto::AllocationEntry& entry :
       memory_space.allocation_entries()) {
    EXPECT_NE(entry.index(), host_param_alloc.index());
  }

  EXPECT_THAT(
      buffers->MemoryUsageReport(),
      HasSubstr(absl::StrCat("Total bytes: ", expected_total_bytes, " (")));
}

TEST_F(BufferAssignmentTest, AliasedBuffersShouldntCoexistInPeakBuffers) {
  std::string hlo_text = R"(
HloModule test_module, is_scheduled=true

cond {
  param = (s32[], s32[]) parameter(0)
  ROOT constant = pred[] constant(true)
}

body {
  param.0 = (s32[], s32[]) parameter(0)
  gte = s32[] get-tuple-element(param.0), index=0
  add = s32[] add(gte, gte)
  ROOT tuple = (s32[], s32[]) tuple(add, add)
}

ENTRY test_module {
  param.3 = s32[] parameter(0)
  copy = s32[] copy(param.3)
  tuple = (s32[], s32[]) tuple(copy, copy)
  while = (s32[], s32[]) while(tuple), condition=cond, body=body
  gte = s32[] get-tuple-element(while), index=0
  ROOT negate = s32[] negate(gte)
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  auto assignment = RunBufferAssignmentWithSequentialOrdering(module.get());
  const BufferAllocation& buffer =
      GetTopLevelAllocation(*assignment, FindInstruction(module.get(), "copy"));
  const std::vector<const HloValue*>& peak_buffers =
      assignment->PeakMemoryLogicalBuffers(buffer);

  // Since the same aliased buffer (copy) is passed into while, we expect the
  // number of peak array buffers to be one.
  int num_peak_buffers = 0;
  for (const HloValue* peak_buffer : peak_buffers) {
    if (peak_buffer->shape().IsArray()) {
      ++num_peak_buffers;
    }
  }
  EXPECT_EQ(num_peak_buffers, 1);
}

TEST_F(BufferAssignmentTest, InPlaceBuffer) {
  const char* hlo_text = R"(
HloModule Module

ENTRY main {
  state = (s32[], f32[1280,1,128]{2,1,0}) parameter(0)
  constant.1 = f32[] constant(0)
  broadcast.6 = f32[128,1,128]{2,1,0} broadcast(constant.1), dimensions={}
  get-tuple-element.4 = f32[1280,1,128]{2,1,0} get-tuple-element(state), index=1
  get-tuple-element.3 = s32[] get-tuple-element(state), index=0
  constant.2 = s32[] constant(128)
  add.5 = s32[] add(get-tuple-element.3, constant.2)
  constant.3 = s32[] constant(0)
  dynamic-update-slice.5 = f32[1280,1,128]{2,1,0} dynamic-update-slice(get-tuple-element.4, broadcast.6, constant.3, constant.3, constant.3)
  dynamic-update-slice.9 = f32[1280,1,128]{2,1,0} dynamic-update-slice(dynamic-update-slice.5, broadcast.6, constant.3, constant.3, constant.3)
  ROOT tuple.85 = (s32[], f32[1280,1,128]{2,1,0}) tuple(add.5, dynamic-update-slice.9)
}
)";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_text));
  HloInstruction* parameter =
      m->entry_computation()->GetInstructionWithName("get-tuple-element.4");
  HloInstruction* dus1 =
      m->entry_computation()->GetInstructionWithName("dynamic-update-slice.5");
  HloInstruction* dus2 =
      m->entry_computation()->GetInstructionWithName("dynamic-update-slice.9");

  auto buffers = RunBufferAssignment(m.get());

  {
    const BufferAllocation& parameter_alloc =
        GetTopLevelAllocation(*buffers, parameter);

    const BufferAllocation& dus1_alloc = GetTopLevelAllocation(*buffers, dus1);
    EXPECT_EQ(parameter_alloc, dus1_alloc);
    const BufferAllocation& dus2_alloc = GetTopLevelAllocation(*buffers, dus2);
    EXPECT_EQ(parameter_alloc, dus2_alloc);
  }
}

TEST_F(BufferAssignmentTest, ConstantBuffersAreNotReused) {
  const char* hlo_text = R"(
HloModule Module

True {
  ROOT x.0.1 = f32[] parameter(0)
}

False {
  x.0.0 = f32[] parameter(0)
  ROOT copy.1 = f32[] copy(x.0.0)
}

ENTRY main {
  pred.1.0 = pred[] parameter(0)
  constant.1.1 = f32[] constant(56)
  copy.2 = f32[] copy(constant.1.1)
  constant.1.2 = f32[] constant(12)
  ROOT conditional.1.3 = f32[] conditional(pred.1.0, copy.2, constant.1.2),
      true_computation=True, false_computation=False
}
)";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_text));
  HloInstruction* constant_1 =
      m->entry_computation()->GetInstructionWithName("constant.1.1");
  HloInstruction* constant_2 =
      m->entry_computation()->GetInstructionWithName("constant.1.2");

  auto buffers = RunBufferAssignment(m.get());

  {
    const BufferAllocation& allocation_for_const_1 =
        GetTopLevelAllocation(*buffers, constant_1);
    EXPECT_TRUE(allocation_for_const_1.is_constant());
    for (const auto& buffer_offset_pair :
         // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
         buffers->assigned_buffers(allocation_for_const_1)) {
      EXPECT_NE(buffer_offset_pair.first->instruction()->opcode(),
                HloOpcode::kCopy);
      EXPECT_NE(buffer_offset_pair.first->instruction()->opcode(),
                HloOpcode::kConditional);
    }
  }

  {
    const BufferAllocation& allocation_for_const_2 =
        GetTopLevelAllocation(*buffers, constant_2);
    EXPECT_TRUE(allocation_for_const_2.is_constant());
    for (const auto& buffer_offset_pair :
         // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
         buffers->assigned_buffers(allocation_for_const_2)) {
      EXPECT_NE(buffer_offset_pair.first->instruction()->opcode(),
                HloOpcode::kCopy);
      EXPECT_NE(buffer_offset_pair.first->instruction()->opcode(),
                HloOpcode::kConditional);
    }
  }
}

// Positive: when Options::dus_view_color is set, a buffer colored with that
// color is a pointer stand-in and gets no allocation of its own, while other
// buffers (e.g. the consumer) are still allocated normally.
TEST_F(BufferAssignmentTest, DusViewColoredBufferAllocationSkipped) {
  const char* const kHlo = R"(
HloModule DusViewSkip

ENTRY e {
  p0 = f32[100,10]{1,0} parameter(0)
  view = f32[100,10]{1,0} custom-call(p0), custom_call_target="view"
  ROOT out = f32[100,10]{1,0} add(view, view)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* view = FindInstruction(module.get(), "view");
  const HloInstruction* out = FindInstruction(module.get(), "out");

  constexpr BufferValue::Color kViewColor = 7;
  std::unique_ptr<BufferAssignment> assignment =
      RunBufferAssignmentWithDusViewColor(module.get(), "view", kViewColor,
                                          /*dus_view_color=*/kViewColor);

  // The view buffer was skipped: no allocation of its own.
  EXPECT_FALSE(assignment->HasTopLevelAllocation(view));
  // The consumer is still allocated normally.
  EXPECT_TRUE(assignment->HasTopLevelAllocation(out));
}

// Negative: when Options::dus_view_color is unset (the shipped default), the
// same colored buffer is allocated normally; the color carries no special
// meaning on its own.
TEST_F(BufferAssignmentTest, DusViewColorUnsetAllocatesBuffer) {
  const char* const kHlo = R"(
HloModule DusViewDisabled

ENTRY e {
  p0 = f32[100,10]{1,0} parameter(0)
  view = f32[100,10]{1,0} custom-call(p0), custom_call_target="view"
  ROOT out = f32[100,10]{1,0} add(view, view)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* view = FindInstruction(module.get(), "view");

  constexpr BufferValue::Color kViewColor = 7;
  std::unique_ptr<BufferAssignment> assignment =
      RunBufferAssignmentWithDusViewColor(module.get(), "view", kViewColor,
                                          /*dus_view_color=*/std::nullopt);

  // No skip color set, so the buffer is allocated like any other.
  EXPECT_TRUE(assignment->HasTopLevelAllocation(view));
}

// A view is an address into its base's buffer, so consumers of the view read
// the BASE's storage at their own (later) schedule times. The heap simulator
// must keep the base buffer reserved until the view's last transitive reader;
// without that extension the base's slot is recycled for an unrelated temp
// defined between the view and the reader, and the reader loads the temp's
// bytes.
TEST_F(BufferAssignmentTest, DusViewBaseLiveRangeExtendsToViewReaders) {
  const char* const kHlo = R"(
HloModule DusViewBaseLiveRange, is_scheduled=true

ENTRY e {
  p0 = f32[64]{0} parameter(0)
  base = f32[64]{0} negate(p0)
  view = f32[64]{0:S(7)} custom-call(base), custom_call_target="view"
  filler = f32[64]{0} exponential(p0)
  ROOT out = f32[64]{0} add(view, filler)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* base = FindInstruction(module.get(), "base");
  const HloInstruction* filler = FindInstruction(module.get(), "filler");

  constexpr BufferValue::Color kViewColor = 7;
  std::unique_ptr<BufferAssignment> assignment =
      RunSequentialBufferAssignmentWithDusViewColor(module.get(), "view",
                                                    kViewColor, kViewColor);

  // `base` is only directly used by the view, while `out` reads base's
  // storage through the view two schedule steps later. `filler`, live in
  // between, must not be packed on top of base's bytes.
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice base_slice,
                       assignment->GetUniqueTopLevelSlice(base));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice filler_slice,
                       assignment->GetUniqueTopLevelSlice(filler));
  const bool same_allocation =
      base_slice.allocation() == filler_slice.allocation();
  const bool bytes_overlap =
      same_allocation &&
      base_slice.offset() < filler_slice.offset() + filler_slice.size() &&
      filler_slice.offset() < base_slice.offset() + base_slice.size();
  EXPECT_FALSE(bytes_overlap)
      << "view base was recycled while still read through the view: base "
      << base_slice.ToString() << " vs filler " << filler_slice.ToString();
}

class WhileBufferAssignmentTest : public HloHardwareIndependentTestBase {
 protected:
  std::unique_ptr<HloComputation> BuildWhileConditionComputation(
      const std::string& name) {
    auto builder = HloComputation::Builder(name);
    builder.AddInstruction(
        HloInstruction::CreateParameter(0, loop_state_shape_, "loop_state"));
    auto zero = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int>(0)));
    auto ten = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int>(10)));
    builder.AddInstruction(HloInstruction::CreateCompare(
        ShapeUtil::MakeShape(PRED, {}), zero, ten, ComparisonDirection::kLt));
    return builder.Build();
  }

  std::unique_ptr<HloComputation> BuildWhileBodyComputation(
      const std::string& name) {
    auto builder = HloComputation::Builder(name);
    auto loop_state = builder.AddInstruction(
        HloInstruction::CreateParameter(0, loop_state_shape_, "loop_state"));
    auto input = builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(data_shape_, loop_state, 0));
    auto weights = builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(data_shape_, loop_state, 1));
    auto output = builder.AddInstruction(HloInstruction::CreateBinary(
        data_shape_, HloOpcode::kMultiply, input, weights));
    builder.AddInstruction(
        HloInstruction::CreateTuple({input, weights, output}));
    return builder.Build();
  }

  std::unique_ptr<BufferAssignment> RunBufferAssignment(HloModule* module,
                                                        int64_t alignment = 1) {
    HloSchedule schedule =
        ScheduleModule(module, &alias_info_, ByteSizeOf).value();
    BufferAssigner::Options opts;
    opts.allocate_buffers_for_constants = true;
    opts.buffer_order = BufferAssigner::BufferOrder::kBiggestFirst;
    return BufferAssigner::Run(
               module, std::make_unique<SequentialHloOrdering>(schedule),
               ByteSizeOf, &alias_info_,
               [alignment](LogicalBuffer::Color) { return alignment; },
               std::move(opts))
        .value();
  }

  static int64_t ByteSizeOf(const BufferValue& buffer) {
    return ShapeUtil::ByteSizeOf(buffer.shape(), sizeof(void*));
  }

  Shape data_shape_ = ShapeUtil::MakeShape(F32, {4});
  Shape loop_state_shape_ =
      ShapeUtil::MakeTupleShape({data_shape_, data_shape_, data_shape_});
  AliasInfo alias_info_;
};

static void RunCopyInsertion(HloModule* module) {
  AliasInfo alias_info;
  CopyInsertion copy_insertion(&alias_info);
  EXPECT_IS_OK(copy_insertion.Run(module).status());
}

TEST_F(WhileBufferAssignmentTest, TwoForwardWhileLoops) {
  auto module = CreateNewVerifiedModule();
  auto builder = HloComputation::Builder("entry");

  auto input0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, data_shape_, "input0"));
  auto weights0 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, data_shape_, "weights0"));
  auto weights1 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, data_shape_, "weights1"));

  auto zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0)));
  auto output0 = builder.AddInstruction(
      HloInstruction::CreateBroadcast(data_shape_, zero, {}));
  auto output1 = builder.AddInstruction(
      HloInstruction::CreateBroadcast(data_shape_, zero, {}));

  auto cond0 =
      module->AddEmbeddedComputation(BuildWhileConditionComputation("cond"));
  auto body0 =
      module->AddEmbeddedComputation(BuildWhileBodyComputation("body"));

  auto tuple0 = builder.AddInstruction(
      HloInstruction::CreateTuple({input0, weights0, output0}));
  auto while0 = builder.AddInstruction(
      HloInstruction::CreateWhile(loop_state_shape_, cond0, body0, tuple0));

  auto cond1 =
      module->AddEmbeddedComputation(BuildWhileConditionComputation("cond"));
  auto body1 =
      module->AddEmbeddedComputation(BuildWhileBodyComputation("body"));
  auto input1 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(data_shape_, while0, 2));
  auto tuple1 = builder.AddInstruction(
      HloInstruction::CreateTuple({input1, weights1, output1}));
  auto while1 = builder.AddInstruction(
      HloInstruction::CreateWhile(loop_state_shape_, cond1, body1, tuple1));

  module->AddEntryComputation(builder.Build());
  RunCopyInsertion(module.get());
  auto assignment = RunBufferAssignment(module.get());

  // Verify 'input0' and read-only use while0{0} alias.
  EXPECT_EQ(assignment->GetUniqueSlice(input0, {}).value(),
            assignment->GetUniqueSlice(while0, {0}).value());
  // Verify 'weights0' and read-only use while0{1} alias.
  EXPECT_EQ(assignment->GetUniqueSlice(weights0, {}).value(),
            assignment->GetUniqueSlice(while0, {1}).value());
  // Verify 'while0{2}' and read-only use while1{0} alias.
  EXPECT_EQ(assignment->GetUniqueSlice(while0, {2}).value(),
            assignment->GetUniqueSlice(while1, {0}).value());
  // Verify 'weights1' and read-only use while1{1} alias.
  EXPECT_EQ(assignment->GetUniqueSlice(weights1, {}).value(),
            assignment->GetUniqueSlice(while1, {1}).value());

  ASSERT_OK_AND_ASSIGN(Shape shape,
                       assignment->GetShapeForUniqueSlice(while1, {1}));
  EXPECT_EQ(shape, data_shape_);
}

// Tests that two colocated buffer sets are not merged if an entry parameter
// buffer belongs to either of the colocation sets (b/73267882).
//
// %param --> %while.0 --> %mul --> %while.1 --> %broadcast
//
// %while.0 body just forwards the init value, so the loop carried variable
// remains the constant, whereas %while.1 changes the loop carried variable.
TEST_F(WhileBufferAssignmentTest, ColocatedBufferWithEntryParameter) {
  const Shape r0s32 = ShapeUtil::MakeShape(S32, {});

  const char* module_str = R"(
HloModule test_module

%cond.v0 {
  %param = s32[] parameter(0)
  ROOT %constant = pred[] constant(true)
}

%cond.v1 {
  %param.0 = s32[] parameter(0)
  ROOT %constant.0 = pred[] constant(true)
}

%body.v0 {
  ROOT %param.1 = s32[] parameter(0)
}

%body.v1 {
  %param.2 = s32[] parameter(0)
  ROOT add = s32[] add(%param.2, %param.2)
}

ENTRY %test_module {
  %param.3 = s32[] parameter(0)
  %while.0 = s32[] while(%param.3), condition=%cond.v0, body=%body.v0
  %mul = s32[] multiply(%while.0, %while.0)
  %while.1 = s32[] while(%mul), condition=%cond.v1, body=%body.v1
  ROOT %bcast = s32[1024,1024]{1,0} broadcast(s32[] %while.1), dimensions={}
})";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(module_str));

  // Run CopyInsertion and check if the graph constructed above doesn't need
  // any copies inserted for BufferAssignment to run.
  int64_t instruction_count = m->instruction_count();
  AliasInfo alias_info;
  CopyInsertion copy_insertion(&alias_info);
  ASSERT_IS_OK(copy_insertion.Run(m.get()).status());
  ASSERT_EQ(instruction_count, m->instruction_count());

  // Get the instructions in the module.
  const HloInstruction* bcast = m->entry_computation()->root_instruction();
  const HloInstruction* param =
      m->entry_computation()->parameter_instruction(0);
  ASSERT_EQ(bcast->opcode(), HloOpcode::kBroadcast);
  const HloInstruction* while1 = bcast->operand(0);
  ASSERT_EQ(while1->opcode(), HloOpcode::kWhile);
  const HloInstruction* while0 = while1->operand(0)->operand(0);
  ASSERT_EQ(while0->opcode(), HloOpcode::kWhile);

  // Run buffer assignment.
  auto assignment = RunBufferAssignment(m.get());
  ASSERT_OK_AND_ASSIGN(auto slice_param, assignment->GetUniqueSlice(param, {}));
  ASSERT_OK_AND_ASSIGN(auto slice_while0,
                       assignment->GetUniqueSlice(while0, {}));
  ASSERT_OK_AND_ASSIGN(auto slice_while1,
                       assignment->GetUniqueSlice(while1, {}));

  // The parameter slice is part of the while0's colocation set (init value),
  // but not merged into the while1's colocation set.
  EXPECT_EQ(slice_param, slice_while0);
  EXPECT_NE(slice_param, slice_while1);
}

TEST_F(WhileBufferAssignmentTest, ColocatedBufferWithConstant) {
  const Shape r0s32 = ShapeUtil::MakeShape(S32, {});

  const char* module_str = R"(
HloModule test_module

%cond.v0 {
  %param = s32[] parameter(0)
  ROOT %constant = pred[] constant(true)
}

%cond.v1 {
  %param.0 = s32[] parameter(0)
  ROOT %constant.0 = pred[] constant(true)
}

%body.v0 {
  ROOT %param.1 = s32[] parameter(0)
}

%body.v1 {
  %param.2 = s32[] parameter(0)
  ROOT add = s32[] add(%param.2, %param.2)
}

ENTRY %test_module {
  %constant.42 = s32[] constant(42)
  %while.0 = s32[] while(%constant.42), condition=%cond.v0, body=%body.v0
  %mul = s32[] multiply(%while.0, %while.0)
  %while.1 = s32[] while(%mul), condition=%cond.v1, body=%body.v1
  ROOT %bcast = s32[1024,1024]{1,0} broadcast(s32[] %while.1), dimensions={}
})";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(module_str));

  // Run CopyInsertion and check if the graph constructed above doesn't need
  // any copies inserted for BufferAssignment to run.
  int64_t instruction_count = m->instruction_count();
  AliasInfo alias_info;
  CopyInsertion copy_insertion(&alias_info);
  ASSERT_IS_OK(copy_insertion.Run(m.get()).status());
  ASSERT_EQ(instruction_count, m->instruction_count());

  // Get the instructions in the module.
  const HloInstruction* bcast = m->entry_computation()->root_instruction();
  const HloInstruction* constant =
      m->entry_computation()->GetInstructionWithName("constant.42");
  ASSERT_EQ(bcast->opcode(), HloOpcode::kBroadcast);
  const HloInstruction* while1 = bcast->operand(0);
  ASSERT_EQ(while1->opcode(), HloOpcode::kWhile);
  const HloInstruction* while0 = while1->operand(0)->operand(0);
  ASSERT_EQ(while0->opcode(), HloOpcode::kWhile);

  // Run buffer assignment.
  auto assignment = RunBufferAssignment(m.get());
  ASSERT_OK_AND_ASSIGN(auto slice_constant,
                       assignment->GetUniqueSlice(constant, {}));
  ASSERT_OK_AND_ASSIGN(auto slice_while0,
                       assignment->GetUniqueSlice(while0, {}));
  ASSERT_OK_AND_ASSIGN(auto slice_while1,
                       assignment->GetUniqueSlice(while1, {}));

  // The constant slice is part of the while0's colocation set (init value), but
  // not merged into the while1's colocation set.
  EXPECT_EQ(slice_constant, slice_while0);
  EXPECT_NE(slice_constant, slice_while1);
}

// Tests that the colocated buffers for while instructions are properly assigned
// during buffer assignment such that the result tuple elements are not assigned
// to the same buffer.
//
// %infeed --> %while.0 --> %while.1 --+
//                                     +-- %tuple
//   %zero -->   %add   --> %while.2 --+
//
// Execution Order:
// %infeed -> %while.0 -> %while.1 -> %zero -> %add -> %while.2 -> %tuple
//
// The HLO computation used in this test requires specific ordering to expose
// the bug (b/72496031). During buffer assignment, the visitation order of
// colocated buffers is %while.2 -> while.0 -> while.1, and the buffer
// assignment was coalescing the colocated buffers for all 3 while instructions,
// therefore assigning the same buffer to the two result tuple elements.
TEST_F(WhileBufferAssignmentTest, ColocatedBuffers) {
  const Shape r0s32 = ShapeUtil::MakeShape(S32, {});

  // Builds a condition computation: x -> x < 4
  auto build_cond = [&]() {
    auto builder = HloComputation::Builder("cond");
    auto const4 = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int>(4)));
    auto param =
        builder.AddInstruction(HloInstruction::CreateParameter(0, r0s32, "x"));
    builder.AddInstruction(
        HloInstruction::CreateCompare(ShapeUtil::MakeShape(PRED, {}), param,
                                      const4, ComparisonDirection::kLt));
    return builder.Build();
  };

  // Builds a body computation: x -> x + 9
  auto build_body = [&]() {
    auto builder = HloComputation::Builder("body");
    auto const9 = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int>(9)));
    auto param =
        builder.AddInstruction(HloInstruction::CreateParameter(0, r0s32, "x"));
    builder.AddInstruction(
        HloInstruction::CreateBinary(r0s32, HloOpcode::kAdd, param, const9));
    return builder.Build();
  };

  // Build the entry computation as described in the comment above.
  auto module = CreateNewVerifiedModule();
  auto builder = HloComputation::Builder("entry");

  auto token = builder.AddInstruction(HloInstruction::CreateToken());
  auto infeed =
      builder.AddInstruction(HloInstruction::CreateInfeed(r0s32, token, ""));
  auto infeed_data = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(r0s32, infeed, 0));
  auto cond0 = module->AddEmbeddedComputation(build_cond());
  auto body0 = module->AddEmbeddedComputation(build_body());
  auto while0 = builder.AddInstruction(
      HloInstruction::CreateWhile(r0s32, cond0, body0, infeed_data));

  auto cond1 = module->AddEmbeddedComputation(build_cond());
  auto body1 = module->AddEmbeddedComputation(build_body());
  auto while1 = builder.AddInstruction(
      HloInstruction::CreateWhile(r0s32, cond1, body1, while0));

  auto zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(0)));
  auto add = builder.AddInstruction(
      HloInstruction::CreateBinary(r0s32, HloOpcode::kAdd, zero, zero));
  auto cond2 = module->AddEmbeddedComputation(build_cond());
  auto body2 = module->AddEmbeddedComputation(build_body());
  auto while2 = builder.AddInstruction(
      HloInstruction::CreateWhile(r0s32, cond2, body2, add));

  auto tuple =
      builder.AddInstruction(HloInstruction::CreateTuple({while2, while1}));
  module->AddEntryComputation(builder.Build());

  // Run CopyInsertion and check if the graph constructed above doesn't need
  // any copies inserted for BufferAssignment to run.
  int64_t instruction_count = module->instruction_count();
  AliasInfo alias_info;
  CopyInsertion copy_insertion(&alias_info);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  ASSERT_EQ(instruction_count, module->instruction_count());

  // Create a sequential order among all the instructions in the entry
  // computation, since the issue this test stresses depends on the order the
  // nodes are traversed during BufferAssignment.
  ASSERT_OK_AND_ASSIGN(
      HloSchedule schedule,
      ScheduleModule(module.get(), &alias_info_, [](const BufferValue& buffer) {
        return ShapeUtil::ByteSizeOf(buffer.shape(),
                                     /*pointer_size=*/sizeof(void*));
      }));
  schedule.set_sequence(
      module->entry_computation(),
      {token, infeed, infeed_data, while0, while1, zero, add, while2, tuple});
  ASSERT_OK(schedule.Verify());

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  ASSERT_OK_AND_ASSIGN(
      auto assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<SequentialHloOrdering>(schedule),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  // The result tuple elements must be assigned with different buffers.
  ASSERT_OK_AND_ASSIGN(auto slice0, assignment->GetUniqueSlice(tuple, {0}));
  ASSERT_OK_AND_ASSIGN(auto slice1, assignment->GetUniqueSlice(tuple, {1}));
  EXPECT_NE(slice0, slice1);

  // while0 and while1 result buffers must be equal to slice1.
  ASSERT_OK_AND_ASSIGN(auto slice_while0,
                       assignment->GetUniqueSlice(while0, {}));
  ASSERT_OK_AND_ASSIGN(auto slice_while1,
                       assignment->GetUniqueSlice(while1, {}));
  EXPECT_EQ(slice1, slice_while0);
  EXPECT_EQ(slice1, slice_while1);

  // while2 result buffer must be equal to slice0.
  ASSERT_OK_AND_ASSIGN(auto slice_while2,
                       assignment->GetUniqueSlice(while2, {}));
  EXPECT_EQ(slice0, slice_while2);
}

TEST_F(WhileBufferAssignmentTest, OneForwardBackwardWhileLoopSet) {
  auto module = CreateNewVerifiedModule();
  auto builder = HloComputation::Builder("entry");

  auto input0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, data_shape_, "input0"));
  auto weights0 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, data_shape_, "weights0"));

  auto zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0)));
  auto output0 = builder.AddInstruction(
      HloInstruction::CreateBroadcast(data_shape_, zero, {}));

  auto cond0 =
      module->AddEmbeddedComputation(BuildWhileConditionComputation("cond"));
  auto body0 =
      module->AddEmbeddedComputation(BuildWhileBodyComputation("body"));

  auto tuple0 = builder.AddInstruction(
      HloInstruction::CreateTuple({input0, weights0, output0}));
  auto while0 = builder.AddInstruction(
      HloInstruction::CreateWhile(loop_state_shape_, cond0, body0, tuple0));

  auto cond1 =
      module->AddEmbeddedComputation(BuildWhileConditionComputation("cond"));
  auto body1 =
      module->AddEmbeddedComputation(BuildWhileBodyComputation("body"));

  auto while1 = builder.AddInstruction(
      HloInstruction::CreateWhile(loop_state_shape_, cond1, body1, while0));

  module->AddEntryComputation(builder.Build());
  RunCopyInsertion(module.get());
  auto assignment = RunBufferAssignment(module.get());

  // while0 and while1 buffers should be completely aligned.
  EXPECT_EQ(assignment->GetUniqueSlice(while0, {0}).value(),
            assignment->GetUniqueSlice(while1, {0}).value());
  EXPECT_EQ(assignment->GetUniqueSlice(while0, {1}).value(),
            assignment->GetUniqueSlice(while1, {1}).value());
  EXPECT_EQ(assignment->GetUniqueSlice(while0, {2}).value(),
            assignment->GetUniqueSlice(while1, {2}).value());
}

TEST_F(BufferAssignmentTest, TwoCalls) {
  auto module = CreateNewVerifiedModule();
  Shape r0f32 = ShapeUtil::MakeShape(xla::F32, {});
  HloComputation* sub_computation;
  {
    auto builder = HloComputation::Builder(TestName() + "_sub_comp");
    auto param = builder.AddInstruction(
        HloInstruction::CreateParameter(0, r0f32, "param"));
    auto constant1 = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0)));
    auto add = builder.AddInstruction(
        HloInstruction::CreateBinary(r0f32, HloOpcode::kAdd, param, constant1));
    sub_computation = module->AddEmbeddedComputation(builder.Build(add));
  }
  auto builder = HloComputation::Builder(TestName());
  auto constant2 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(2.0)));
  auto constant3 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(3.0)));
  auto call1 = builder.AddInstruction(
      HloInstruction::CreateCall(r0f32, {constant2}, sub_computation));
  auto call2 = builder.AddInstruction(
      HloInstruction::CreateCall(r0f32, {constant3}, sub_computation));
  auto add1 = builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kAdd, call1, constant2));
  auto add2 = builder.AddInstruction(
      HloInstruction::CreateBinary(r0f32, HloOpcode::kAdd, call2, add1));
  module->AddEntryComputation(builder.Build(add2));

  {
    FlattenCallGraph flatten;
    ASSERT_OK_AND_ASSIGN(bool result, flatten.Run(module.get()));
    EXPECT_TRUE(result);
    std::unique_ptr<CallGraph> call_graph = CallGraph::Build(module.get());
  }

  RunCopyInsertion(module.get());
  auto assignment = RunBufferAssignment(module.get());

  EXPECT_TRUE(BuffersDistinct({call1}, {call2}, *assignment));
}

TEST_F(BufferAssignmentTest, CallParamCoAllocation) {
  const char* hlo_text = R"(
HloModule CallParamCoAllocation

Callee {
  param0 = (f32[100],(f32[200],f32[300])) parameter(0)
  param1 = s32[20] parameter(1)
  ROOT constant = f32[] constant(1)
}

ENTRY Main {
  entry_param0 = f32[100] parameter(0)
  entry_param1 = s32[20]  parameter(1)
  custom_call = (f32[200],f32[300]) custom-call(), custom_call_target="call-target"
  call_op0 = (f32[100],(f32[200],f32[300])) tuple(entry_param0, custom_call)
  ROOT call_result = f32[] call(call_op0, entry_param1), to_apply=Callee
}
)";

  HloModuleConfig config;
  config.set_debug_options(GetDebugOptionsFromFlags());
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_text, config));

  auto buffers = RunBufferAssignment(m.get());

  HloComputation* main = m->entry_computation();
  HloComputation* callee = m->GetComputationWithName("Callee");
  EXPECT_NE(callee, nullptr);

  HloInstruction* param0 = callee->parameter_instruction(0);
  HloInstruction* param1 = callee->parameter_instruction(1);

  HloInstruction* entry_param0 = main->parameter_instruction(0);
  HloInstruction* entry_param1 = main->parameter_instruction(1);
  HloInstruction* custom_call = main->GetInstructionWithName("custom_call");

  EXPECT_EQ(GetAllocation(*buffers, entry_param0, {}),
            GetAllocation(*buffers, param0, {0}));
  EXPECT_EQ(GetAllocation(*buffers, entry_param1, {}),
            GetAllocation(*buffers, param1, {}));

  EXPECT_EQ(GetAllocation(*buffers, custom_call, {}),
            GetAllocation(*buffers, param0, {1}));
  EXPECT_EQ(GetAllocation(*buffers, custom_call, {0}),
            GetAllocation(*buffers, param0, {1, 0}));
  EXPECT_EQ(GetAllocation(*buffers, custom_call, {1}),
            GetAllocation(*buffers, param0, {1, 1}));
}

class IsolateTempsFromNonDonatedOutputsOrderTest
    : public BufferAssignmentTest,
      public ::testing::WithParamInterface<bool> {};

TEST_P(IsolateTempsFromNonDonatedOutputsOrderTest, PreventsTempSharing) {
  constexpr absl::string_view kHlo = R"(
HloModule IsolateTempsFromNonDonatedOutputs, is_scheduled=true

ENTRY main {
  p0 = f32[16] parameter(0)
  temp = f32[16] negate(p0)
  ROOT out = f32[16] exponential(temp)
}
)";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* temp = FindInstruction(m.get(), "temp");
  const HloInstruction* out = FindInstruction(m.get(), "out");
  const bool temp_first = GetParam();

  auto assign = [&](bool isolate_temps_from_non_donated_outputs) {
    BufferAssigner::Options opts;
    opts.isolate_temps_from_non_donated_outputs =
        isolate_temps_from_non_donated_outputs;
    opts.buffer_order = temp_first ? BufferAssigner::BufferOrder::kTopological
                                   : BufferAssigner::BufferOrder::kBiggestFirst;
    std::unique_ptr<HloOrdering> ordering =
        temp_first
            ? std::unique_ptr<HloOrdering>(
                  std::make_unique<DependencyHloOrdering>(m.get()))
            : std::unique_ptr<HloOrdering>(
                  std::make_unique<SequentialHloOrdering>(m->schedule()));
    return BufferAssigner::Run(
        m.get(), std::move(ordering), &BufferSizeBytes, &alias_info_,
        [](LogicalBuffer::Color) { return 1; }, std::move(opts));
  };

  ASSERT_OK_AND_ASSIGN(
      auto shared, assign(/*isolate_temps_from_non_donated_outputs=*/false));
  EXPECT_EQ(GetAllocation(*shared, temp, {}), GetAllocation(*shared, out, {}));

  ASSERT_OK_AND_ASSIGN(auto isolated,
                       assign(/*isolate_temps_from_non_donated_outputs=*/true));
  const BufferAllocation& temp_alloc = GetAllocation(*isolated, temp, {});
  const BufferAllocation& out_alloc = GetAllocation(*isolated, out, {});
  EXPECT_FALSE(temp_alloc.maybe_live_out());
  EXPECT_TRUE(out_alloc.maybe_live_out());
  EXPECT_NE(temp_alloc, out_alloc);
}

INSTANTIATE_TEST_SUITE_P(BufferAssignmentTest,
                         IsolateTempsFromNonDonatedOutputsOrderTest,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "TempFirst" : "LiveOutFirst";
                         });

TEST_F(BufferAssignmentTest,
       IsolateTempsFromNonDonatedOutputsPreservesParameterOutputAlias) {
  constexpr absl::string_view kAliasedHlo = R"(
HloModule AliasedLiveOut, is_scheduled=true,
  input_output_alias={ {}: (0, {}) }

ENTRY main {
  p0 = f32[16] parameter(0)
  temp = f32[16] negate(p0)
  ROOT out = f32[16] exponential(temp)
}
)";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kAliasedHlo));
  BufferAssigner::Options opts;
  opts.isolate_temps_from_non_donated_outputs = true;
  ASSERT_OK_AND_ASSIGN(
      auto buffers,
      BufferAssigner::Run(
          m.get(), std::make_unique<SequentialHloOrdering>(m->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  const BufferAllocation& out_alloc =
      GetAllocation(*buffers, FindInstruction(m.get(), "out"), {});
  EXPECT_TRUE(out_alloc.is_parameter_aliased_with_output());
  EXPECT_EQ(GetAllocation(*buffers, FindInstruction(m.get(), "p0"), {}),
            out_alloc);
  EXPECT_EQ(GetAllocation(*buffers, FindInstruction(m.get(), "temp"), {}),
            out_alloc);
}

TEST_F(BufferAssignmentTest, AsyncCall) {
  const char* hlo_text = R"(
HloModule AsyncCall, is_scheduled=true

%called_computation (param_0: f32[4096], param_1: f32[4096]) -> f32[4096] {
  %param_0 = f32[4096]{0} parameter(0)
  %param_1 = f32[4096]{0} parameter(1)
  %negate_0 = f32[4096]{0} negate(f32[4096]{0} %param_0)
  %negate_1 = f32[4096]{0} negate(f32[4096]{0} %param_1)
  %negate_2 = f32[4096]{0} negate(f32[4096]{0} %negate_1)
  %negate_3 = f32[4096]{0} negate(f32[4096]{0} %negate_2)
  ROOT %result.1 = f32[4096]{0} add(f32[4096]{0} %negate_0, f32[4096]{0} %negate_3)
}

ENTRY %main (a: f32[4096], b: f32[4096]) -> f32[4096] {
  %a = f32[4096]{0} parameter(0)
  %b = f32[4096]{0} parameter(1)
  %async-start = ((f32[4096]{0}, f32[4096]{0}), f32[4096]{0}, u32[]) call-start(f32[4096]{0} %a, f32[4096]{0} %b), to_apply=%called_computation
  %negate_4 = f32[4096]{0} negate(f32[4096]{0} %a)
  %negate_5 = f32[4096]{0} negate(f32[4096]{0} %b)
  %negate_6 = f32[4096]{0} negate(f32[4096]{0} %negate_5)
  %negate_7 = f32[4096]{0} negate(f32[4096]{0} %negate_6)
  %add_0 = f32[4096]{0} add(f32[4096]{0} %negate_4, f32[4096]{0} %negate_7)
  %async-done = f32[4096]{0} call-done(((f32[4096]{0}, f32[4096]{0}), f32[4096]{0}, u32[]) %async-start)
  ROOT %add_1 = f32[4096]{0} add(f32[4096]{0} %add_0, f32[4096]{0} %async-done)
}
)";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_text));

  auto buffers = RunBufferAssignmentWithSequentialOrdering(m.get());

  LOG(INFO) << buffers->ToString();

  auto get_slice = [&](absl::string_view hlo_name, const ShapeIndex& index) {
    return buffers->GetUniqueSlice(FindInstruction(m.get(), hlo_name), index)
        .value();
  };

  // Make sure the parameters and root of the async called computation has the
  // same slice as the async call operands/output.
  EXPECT_EQ(get_slice("param_0", {}), get_slice("a", {}));
  EXPECT_EQ(get_slice("param_1", {}), get_slice("b", {}));
  EXPECT_EQ(get_slice("result.1", {}), get_slice("async-done", {}));

  // Make sure the intermediate values in the async called computation have
  // different allocated slices than the values that overlap it.
  for (const auto& hlo_name :
       {"negate_0", "negate_1", "negate_2", "negate_3"}) {
    EXPECT_NE(get_slice(hlo_name, {}), get_slice("negate_4", {}));
    EXPECT_NE(get_slice(hlo_name, {}), get_slice("negate_5", {}));
    EXPECT_NE(get_slice(hlo_name, {}), get_slice("negate_6", {}));
    EXPECT_NE(get_slice(hlo_name, {}), get_slice("negate_7", {}));
    EXPECT_NE(get_slice(hlo_name, {}), get_slice("add_0", {}));
  }
}

TEST_F(BufferAssignmentTest, AsyncCallImplicitSharding) {
  std::string hlo_string = R"(
  HloModule module, is_scheduled=true

  called_computation {
    param0 = f32[4] parameter(0)
    constant = f32[1] constant(1)
    dynamic-update-slice = f32[4] dynamic-update-slice(param0, constant, constant)
    ROOT negate = f32[4] negate(dynamic-update-slice)
  }

  ENTRY entry {
    p0 = f32[8] parameter(0)
    call-start = ((f32[8]), f32[8], s32[]) call-start(p0), async_execution_thread="foo", to_apply=called_computation
    ROOT call-done = f32[8] call-done(call-start)
  }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo_string));

  auto buffers = RunBufferAssignmentWithSequentialOrdering(module.get());

  LOG(INFO) << buffers->ToString();

  auto get_slice = [&](absl::string_view hlo_name, const ShapeIndex& index) {
    return buffers
        ->GetUniqueSlice(FindInstruction(module.get(), hlo_name), index)
        .value();
  };

  EXPECT_EQ(get_slice("p0", {}).size(), 32);
  EXPECT_EQ(get_slice("dynamic-update-slice", {}).size(), 32);
}

TEST_F(BufferAssignmentTest, AsyncCustomCall) {
  const char* hlo_text = R"(
HloModule AsyncCustomCall, is_scheduled=true

ENTRY %main (a: f32[4096]) -> f32[4096] {
  %a = f32[4096]{0} parameter(0)
  %neg_0 = f32[4096]{0} negate(f32[4096]{0} %a)
  %async-start = ((f32[4096]{0}), f32[4096]{0}, u32[])
                 custom-call-start(f32[4096]{0} %neg_0),
                 custom_call_target="Foo"
  %async-done = f32[4096]{0} custom-call-done(((f32[4096]{0}), f32[4096]{0}, u32[]) %async-start)
  ROOT %neg_1 = f32[4096]{0} negate(f32[4096]{0} %async-done)
}
)";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_text));
  auto buffers = RunBufferAssignmentWithSequentialOrdering(m.get());

  HloInstruction* neg_0 = FindInstruction(m.get(), "neg_0");
  HloInstruction* async_done = FindInstruction(m.get(), "async-done");
  EXPECT_FALSE(buffers->SharesTopLevelSlice(neg_0, async_done));
}

TEST_F(BufferAssignmentTest, AsyncCustomCallWithAliasing) {
  const char* hlo_text = R"(
HloModule AsyncCustomCall, is_scheduled=true

ENTRY %main (a: f32[4096]) -> f32[4096] {
  %a = f32[4096]{0} parameter(0)
  %neg_0 = f32[4096]{0} negate(f32[4096]{0} %a)
  %async-start = ((f32[4096]{0}), f32[4096]{0}, u32[])
                 custom-call-start(f32[4096]{0} %neg_0),
                 custom_call_target="Foo",
                 output_to_operand_aliasing={{}: (0, {})}
  %async-done = f32[4096]{0} custom-call-done(((f32[4096]{0}), f32[4096]{0}, u32[]) %async-start)
  ROOT %neg_1 = f32[4096]{0} negate(f32[4096]{0} %async-done)
}
)";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_text));
  auto buffers = RunBufferAssignmentWithSequentialOrdering(m.get());

  HloInstruction* neg_0 = FindInstruction(m.get(), "neg_0");
  HloInstruction* async_done = FindInstruction(m.get(), "async-done");
  EXPECT_TRUE(buffers->SharesTopLevelSlice(neg_0, async_done));
}

TEST_F(BufferAssignmentTest, BufferIsolation) {
  absl::string_view module_str = R"(
HloModule test_module, is_scheduled=true

ENTRY %test_module {
  param.0 = s32[1024]{0} parameter(0)
  param.1 = s32[1024]{0} parameter(1)
  mul1 = s32[1024]{0} multiply(param.0, param.1)
  bcast1 = s32[4,1024]{1,0} broadcast(mul1), dimensions={1}
  bcast2 = s32[4,1024]{1,0} broadcast(param.0), dimensions={1}
  mul2 = s32[1024]{0} multiply(mul1, param.0)
  add1 = s32[1024]{0} add(mul1, mul2)
  sub2 = s32[1024]{0} subtract(mul1, mul2)
  mul3 = s32[1024]{0} multiply(mul2, add1)
  mul4 = s32[1024]{0} multiply(mul3, sub2)
  bcast3 = s32[4,1024]{1,0} broadcast(mul4), dimensions={1}
  add2 = s32[4,1024]{1,0} add(bcast3, bcast2)
  ROOT add3 = s32[4,1024]{1,0} add(add2, bcast1)
})";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(module_str));

  // First run buffer assignment as usual.
  std::unique_ptr<BufferAssignment> nonisolation_assignment =
      RunBufferAssignmentWithIsolationOptions(m.get());
  auto nonisolation_allocation =
      absl::c_find_if(nonisolation_assignment->Allocations(),
                      [](const BufferAllocation& allocation) {
                        return allocation.IsPreallocatedTempBuffer();
                      });
  ASSERT_NE(nonisolation_allocation,
            nonisolation_assignment->Allocations().end());
  LOG(INFO) << "Non-isolation buffers";
  for (const auto& [value, offset_size] :
       // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
       nonisolation_assignment->assigned_buffers(*nonisolation_allocation)) {
    LOG(INFO) << value->ToShortString() << ": off: " << offset_size.offset
              << ", size: " << offset_size.size;
  }

  // Then re-run buffer assignment with isolation options.
  BufferAssignment::BufferIsolationOptions isolation_options;
  isolation_options.hlo_value_compare =
      [](const HloValue* a, const HloValue* b) { return a->id() < b->id(); };
  isolation_options.config.add_isolation_colors(0);
  isolation_options.config.set_isolation_order_salt(10);
  isolation_options.config.set_isolation_fuel(5);
  isolation_options.config.set_isolation_padding_bytes(1024);
  isolation_options.config.set_base_offset_bytes(12288);
  std::unique_ptr<BufferAssignment> isolation_assignment =
      RunBufferAssignmentWithIsolationOptions(m.get(), isolation_options);
  auto isolation_allocation =
      absl::c_find_if(isolation_assignment->Allocations(),
                      [](const BufferAllocation& allocation) {
                        return allocation.IsPreallocatedTempBuffer();
                      });
  ASSERT_NE(isolation_allocation, isolation_assignment->Allocations().end());
  // The buffer isolation uses the provided comparison function to sort the
  // values. Create these values in this order.
  std::vector<const HloValue*> ordered_values;
  for (const auto& [value, _] :
       // NOLINTNEXTLINE(google*-custom-deterministic-iteration-order)
       isolation_assignment->assigned_buffers(*isolation_allocation)) {
    ordered_values.push_back(value);
  }
  absl::c_sort(ordered_values, isolation_options.hlo_value_compare);

  int i;
  // The initial expected offset would consist of the isolation base offset, the
  // size of the old heap, and the isolation padding.
  int64_t expected_offset = nonisolation_allocation->size() +
                            isolation_options.config.base_offset_bytes() +
                            isolation_options.config.isolation_padding_bytes();
  ASSERT_GT(ordered_values.size(), isolation_options.config.isolation_fuel());
  LOG(INFO) << "Isolation buffers";
  // Iterate over the values in the sorted order. The number of buffers that are
  // isolated are determined by the fuel.
  for (i = 0; i < isolation_options.config.isolation_fuel(); ++i) {
    const HloValue* value = ordered_values[i];
    auto offset_size =
        isolation_assignment->assigned_buffers(*isolation_allocation).at(value);
    LOG(INFO) << value->ToShortString() << ": off: " << offset_size.offset
              << ", size: " << offset_size.size;
    EXPECT_EQ(offset_size.offset, expected_offset);
    // Create the expected offset for the next buffer. This will be the padded
    // size of this buffer.
    expected_offset +=
        offset_size.size + isolation_options.config.isolation_padding_bytes();
  }

  // Iterate from the fuel size to the total size of buffers. These buffers will
  // use the old heap-packed offsets plus the isolation base offset.
  for (; i < ordered_values.size(); ++i) {
    const HloValue* value = ordered_values[i];
    auto offset_size =
        isolation_assignment->assigned_buffers(*isolation_allocation).at(value);
    // We can't simply look up the HloValue in the nonisolation buffers because
    // those are different HloValue objects.
    const auto& noniso_assigned =
        nonisolation_assignment->assigned_buffers(*nonisolation_allocation);
    auto nonisolation_offset_size =
        absl::c_find_if(noniso_assigned, [&](const auto& pair) {
          return pair.first->defining_position() == value->defining_position();
        });
    ASSERT_NE(nonisolation_offset_size, noniso_assigned.end());
    LOG(INFO) << value->ToShortString() << ": off: " << offset_size.offset
              << ", size: " << offset_size.size;
    EXPECT_EQ(offset_size.offset,
              nonisolation_offset_size->second.offset +
                  isolation_options.config.base_offset_bytes());
  }
}

TEST_F(BufferAssignmentTest, BufferInfoStringTest) {
  absl::string_view module_str = R"(
HloModule test_module

ENTRY %test_module {
  %param.0 = s32[1024]{0} parameter(0)
  %param.1 = s32[1024]{0} parameter(1)
  %mul = s32[1024]{0} multiply(%param.0, %param.1)
  %add = s32[1024]{0} add(%mul, %param.0)
  ROOT %bcast = s32[1024,1024]{1,0} broadcast(s32[1024] %add), dimensions={0}
})";

  absl::string_view reference_str =
      R"(buffer_id,buffer_name,offset,size,definition_time,end_time,num_uses,use_times,use_names
0,"<0 param.0 @0>",0,4096,0,5,2,"2;3","mul, operand 0;add, operand 1"
1,"<1 param.1 @0>",0,4096,1,5,1,"2","mul, operand 1"
2,"<2 mul @0>",0,4096,2,3,1,"3","add, operand 0"
3,"<3 add @0>",0,4096,3,4,1,"4","bcast, operand 0"
4,"<4 bcast @0>",0,4194304,4,5,0,"",""
)";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(module_str));
  HloInstruction* const param0 = FindInstruction(m.get(), "param.0");
  HloInstruction* const param1 = FindInstruction(m.get(), "param.1");
  HloInstruction* const mul = FindInstruction(m.get(), "mul");
  HloInstruction* const add = FindInstruction(m.get(), "add");
  HloInstruction* const bcast = FindInstruction(m.get(), "bcast");
  // Run buffer assignment.
  auto assignment = RunBufferAssignmentWithInstructionSequence(
      m.get(), {param0, param1, mul, add, bcast});
  const std::string buffer_info_str = assignment->BufferInfoString();

  EXPECT_EQ(buffer_info_str, reference_str);
}

TEST_F(WhileBufferAssignmentTest, WhileLoopsInterferingResultRange) {
  auto module = CreateNewVerifiedModule();
  auto builder = HloComputation::Builder(TestName());

  auto zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0)));
  auto one = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0)));

  auto input0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, data_shape_, "input0"));
  auto weights0 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, data_shape_, "weights0"));
  auto output0 = builder.AddInstruction(
      HloInstruction::CreateBroadcast(data_shape_, zero, {}));

  auto input1 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, data_shape_, "input1"));
  auto weights1 = builder.AddInstruction(
      HloInstruction::CreateParameter(3, data_shape_, "weights1"));
  auto output1 = builder.AddInstruction(
      HloInstruction::CreateBroadcast(data_shape_, one, {}));

  auto cond =
      module->AddEmbeddedComputation(BuildWhileConditionComputation("cond"));
  auto body = module->AddEmbeddedComputation(BuildWhileBodyComputation("body"));

  auto tuple0 = builder.AddInstruction(
      HloInstruction::CreateTuple({input0, weights0, output0}));
  auto tuple1 = builder.AddInstruction(
      HloInstruction::CreateTuple({input1, weights1, output1}));

  auto while0 = builder.AddInstruction(
      HloInstruction::CreateWhile(loop_state_shape_, cond, body, tuple0));
  auto while1 = builder.AddInstruction(
      HloInstruction::CreateWhile(loop_state_shape_, cond, body, tuple1));

  auto gte0 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(data_shape_, while0, 0));
  auto gte1 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(data_shape_, while1, 1));
  auto root_add = builder.AddInstruction(
      HloInstruction::CreateBinary(data_shape_, HloOpcode::kAdd, gte0, gte1));

  module->AddEntryComputation(builder.Build());

  {
    FlattenCallGraph flatten;
    ASSERT_OK_AND_ASSIGN(bool result, flatten.Run(module.get()));
    EXPECT_TRUE(result);
  }

  RunCopyInsertion(module.get());

  HloSchedule schedule =
      ScheduleModule(module.get(), &alias_info_, ByteSizeOf).value();

  // To trigger b/38494731, we want a specific Hlo schedule for the
  // root computation, so we overwrite that entry with a manually
  // crafted sequence.
  schedule.set_sequence(
      module->entry_computation(),
      {input1, weights1, one, output1, while1->mutable_operand(0), while1,
       input0, weights0, zero, output0, while0->mutable_operand(0), while0,
       gte0, gte1, root_add});

  // If this ASSERT fails, we constructed a bogus sequence above and this test
  // itself is buggy.
  ASSERT_OK(schedule.Verify());

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  auto assignment =
      BufferAssigner::Run(
          module.get(), std::make_unique<SequentialHloOrdering>(schedule),
          ByteSizeOf, &alias_info_, [](LogicalBuffer::Color) { return 1; },
          std::move(opts))
          .value();

  EXPECT_TRUE(BuffersDistinct({while0}, {while1}, *assignment));
}

TEST_F(WhileBufferAssignmentTest, WhilesDontShareEntryParamIfLiveOut) {
  auto module = CreateNewVerifiedModule();
  auto builder = HloComputation::Builder("entry");

  auto input0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, data_shape_, "input0"));
  auto weights0 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, data_shape_, "weights0"));

  auto zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0)));
  auto output0 = builder.AddInstruction(
      HloInstruction::CreateBroadcast(data_shape_, zero, {}));
  auto output1 = builder.AddInstruction(
      HloInstruction::CreateBroadcast(data_shape_, zero, {}));

  auto cond0 =
      module->AddEmbeddedComputation(BuildWhileConditionComputation("cond"));
  auto body0 =
      module->AddEmbeddedComputation(BuildWhileBodyComputation("body"));

  auto tuple0 = builder.AddInstruction(
      HloInstruction::CreateTuple({input0, weights0, output0}));
  auto while0 = builder.AddInstruction(
      HloInstruction::CreateWhile(loop_state_shape_, cond0, body0, tuple0));

  // Get output of 'while0' and feed as input to 'while1'.
  auto while0_out = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(data_shape_, while0, 2));

  auto cond1 =
      module->AddEmbeddedComputation(BuildWhileConditionComputation("cond"));
  auto body1 =
      module->AddEmbeddedComputation(BuildWhileBodyComputation("body"));

  auto tuple1 = builder.AddInstruction(
      HloInstruction::CreateTuple({while0_out, weights0, output1}));
  auto while1 = builder.AddInstruction(
      HloInstruction::CreateWhile(loop_state_shape_, cond1, body1, tuple1));

  // Get output of 'while1' so that it is live out of computation.
  auto while1_out = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(data_shape_, while1, 2));

  module->AddEntryComputation(builder.Build());
  RunCopyInsertion(module.get());
  auto assignment = RunBufferAssignment(module.get());
  // Get BufferAllocation for root instruction.
  auto* root_alloc =
      assignment->GetUniqueTopLevelSlice(while1_out).value().allocation();
  // Test that root instruction allocation is live out.
  EXPECT_TRUE(root_alloc->maybe_live_out());
  // Test that root instruction allocation is not an entry parameter.
  EXPECT_FALSE(root_alloc->is_entry_computation_parameter());
}

TEST_F(WhileBufferAssignmentTest, WhileWithDynamicUpdateSliceShare) {
  const char* const hlo_string = R"(
HloModule test

while_body {
  state = (s32[], f32[1280,1,128]{2,1,0}) parameter(0)
  constant.1 = f32[] constant(0)
  broadcast.6 = f32[128,1,128]{2,1,0} broadcast(constant.1), dimensions={}
  get-tuple-element.4 = f32[1280,1,128]{2,1,0} get-tuple-element(state), index=1
  get-tuple-element.3 = s32[] get-tuple-element(state), index=0
  constant.2 = s32[] constant(128)
  add.5 = s32[] add(get-tuple-element.3, constant.2)
  constant.3 = s32[] constant(0)
  dynamic-update-slice.5 = f32[1280,1,128]{2,1,0} dynamic-update-slice(get-tuple-element.4, broadcast.6, constant.3, constant.3, constant.3)
  dynamic-update-slice.9 = f32[1280,1,128]{2,1,0} dynamic-update-slice(dynamic-update-slice.5, broadcast.6, constant.3, constant.3, constant.3)
  ROOT tuple.85 = (s32[], f32[1280,1,128]{2,1,0}) tuple(add.5, dynamic-update-slice.9)
}

while_condition {
  state = (s32[], f32[1280,1,128]{2,1,0}) parameter(0)
  get-tuple-element = s32[] get-tuple-element(state), index=0
  get-tuple-element.1 = s32[] constant(3)
  ROOT less-than.339.338 = pred[] compare(get-tuple-element, get-tuple-element.1), direction=LT
}

ENTRY entry_computation {
  constant.7 = s32[] constant(0)
  copy.1 = s32[] copy(constant.7)
  constant.6 = f32[] constant(0)
  broadcast.6 = f32[1280,1,128]{2,1,0} broadcast(constant.6), dimensions={}
  tuple.1 = (s32[], f32[1280,1,128]{2,1,0}) tuple(copy.1, broadcast.6)
  while.0 = (s32[], f32[1280,1,128]{2,1,0}) while(tuple.1), condition=while_condition, body=while_body
  ROOT get-tuple-element.2 = s32[] get-tuple-element(while.0), index=0
}

)";
  auto module = ParseAndReturnVerifiedModule(hlo_string).value();

  RunCopyInsertion(module.get());
  auto assignment = RunBufferAssignment(module.get());
  // Get BufferAllocation for root instruction.
  auto dus9 = FindInstruction(module.get(), "dynamic-update-slice.9");
  auto dus9_alloc_slice = assignment->GetUniqueTopLevelSlice(dus9).value();
  auto dus5 = FindInstruction(module.get(), "dynamic-update-slice.5");
  auto dus5_alloc_slice = assignment->GetUniqueTopLevelSlice(dus5).value();
  // Test that the two dynamic-update-slice ops share the same allocation slice.
  EXPECT_EQ(dus9_alloc_slice.allocation(), dus5_alloc_slice.allocation());
  EXPECT_EQ(dus9_alloc_slice, dus5_alloc_slice);
}

TEST_F(WhileBufferAssignmentTest, TupleSortSharesBuffers) {
  const char* const kHloString = R"(
HloModule test

less_than {
  p0 = s32[] parameter(0)
  p1 = s32[] parameter(1)
  p2 = s32[] parameter(2)
  p3 = s32[] parameter(3)
  ROOT res = pred[] compare(p0, p1), direction=LT
}

ENTRY main {
  p0 = s32[] parameter(0)
  broadcast = s32[128] broadcast(p0), dimensions={}
  p1 = s32[128] parameter(1)
  add = s32[128] add(broadcast, p1)
  iota = s32[128] iota(), iota_dimension=0
  ROOT sort = (s32[128], s32[128]) sort(add, iota), dimensions={0}, to_apply=less_than, is_stable=true
}

)";
  auto module = ParseAndReturnVerifiedModule(kHloString).value();

  RunCopyInsertion(module.get());
  auto assignment = RunBufferAssignment(module.get());
  auto sort = FindInstruction(module.get(), "sort");
  auto sort_alloc_slice_0 = assignment->GetUniqueSlice(sort, {0}).value();
  auto sort_alloc_slice_1 = assignment->GetUniqueSlice(sort, {1}).value();
  auto add = FindInstruction(module.get(), "add");
  auto add_alloc_slice = assignment->GetUniqueTopLevelSlice(add).value();
  EXPECT_EQ(sort_alloc_slice_0, add_alloc_slice);
  auto iota = FindInstruction(module.get(), "iota");
  auto iota_alloc_slice = assignment->GetUniqueTopLevelSlice(iota).value();
  EXPECT_EQ(sort_alloc_slice_1, iota_alloc_slice);
}

TEST(BufferAllocationSliceProtoTest, RoundTripProto) {
  BufferAllocation original_alloc =
      BufferAllocation(/*index=*/1, /*size=*/500, /*color=*/0);
  BufferAllocation::Slice original_slice(&original_alloc, /*offset=*/50,
                                         /*size=*/100);

  // Convert to proto
  ASSERT_OK_AND_ASSIGN(xla::buffer_assignment::BufferAllocationSliceProto proto,
                       original_slice.ToProto());

  // Convert back from proto
  std::vector<BufferAllocation> allocations_for_from_proto = {
      BufferAllocation(/*index=*/0, /*size=*/50, /*color=*/0),
      original_alloc,
      BufferAllocation(/*index=*/2, /*size=*/600, /*color=*/0),
  };
  ASSERT_OK_AND_ASSIGN(
      BufferAllocation::Slice round_tripped_slice,
      BufferAllocation::Slice::FromProto(proto, allocations_for_from_proto));

  EXPECT_EQ(round_tripped_slice.allocation(), &allocations_for_from_proto[1]);
  EXPECT_EQ(round_tripped_slice.offset(), original_slice.offset());
  EXPECT_EQ(round_tripped_slice.size(), original_slice.size());
}

TEST(BufferAllocationSliceProtoTest, FromProtoErrorAllocationNotFound) {
  xla::buffer_assignment::BufferAllocationSliceProto proto;
  proto.set_buffer_allocation_index(2);
  proto.set_offset(50);
  proto.set_size(60);

  std::vector<BufferAllocation> allocations;
  allocations.push_back(
      BufferAllocation(/*index=*/0, /*size=*/50, /*color=*/0));
  allocations.push_back(
      BufferAllocation(/*index=*/1, /*size=*/200, /*color=*/0));

  EXPECT_THAT(BufferAllocation::Slice::FromProto(proto, allocations),
              absl_testing::StatusIs(
                  absl::StatusCode::kOutOfRange,
                  HasSubstr("Buffer allocation index 2 is out of range.")));
}

TEST(BufferAllocationSliceProtoTest, FromProtoErrorNegativeOffsetOrSize) {
  std::vector<BufferAllocation> allocations;
  allocations.push_back(
      BufferAllocation(/*index=*/0, /*size=*/200, /*color=*/0));

  xla::buffer_assignment::BufferAllocationSliceProto proto;
  proto.set_buffer_allocation_index(0);
  proto.set_offset(-1);
  proto.set_size(60);
  EXPECT_THAT(BufferAllocation::Slice::FromProto(proto, allocations),
              absl_testing::StatusIs(
                  absl::StatusCode::kOutOfRange,
                  HasSubstr("Buffer slice has negative offset/size")));

  proto.set_offset(50);
  proto.set_size(-1);
  EXPECT_THAT(BufferAllocation::Slice::FromProto(proto, allocations),
              absl_testing::StatusIs(
                  absl::StatusCode::kOutOfRange,
                  HasSubstr("Buffer slice has negative offset/size")));
}

TEST(BufferAllocationSliceProtoTest, FromProtoErrorSliceOutOfRange) {
  std::vector<BufferAllocation> allocations;
  allocations.push_back(
      BufferAllocation(/*index=*/0, /*size=*/200, /*color=*/0));

  xla::buffer_assignment::BufferAllocationSliceProto proto;
  proto.set_buffer_allocation_index(0);
  proto.set_offset(150);
  proto.set_size(60);

  EXPECT_THAT(BufferAllocation::Slice::FromProto(proto, allocations),
              absl_testing::StatusIs(
                  absl::StatusCode::kOutOfRange,
                  HasSubstr("Buffer slice [offset=150, size=60] is out of "
                            "range for allocation #0 of size 200")));
}

TEST(BufferAllocationSliceTest, Empty) {
  BufferAllocation alloc(/*index=*/0, /*size=*/100, /*color=*/0);
  BufferAllocation::Slice default_slice;
  EXPECT_TRUE(default_slice.empty());

  BufferAllocation::Slice empty_slice(&alloc, /*offset=*/0, /*size=*/0);
  EXPECT_TRUE(empty_slice.empty());

  BufferAllocation::Slice non_empty_slice(&alloc, /*offset=*/0, /*size=*/10);
  EXPECT_FALSE(non_empty_slice.empty());
}

TEST(BufferAllocationTest, ToProto) {
  BufferAllocation alloc{42, 64, 3};
  alloc.set_constant(true);

  BufferAllocationProto proto = alloc.ToProto();
  EXPECT_THAT(proto,
              EqualsProto(R"pb(
                index: 42, size: 64, color: 3, is_constant: true
              )pb"));

  alloc.set_constant(false);
  alloc.set_is_thread_local(true);
  alloc.set_is_tuple(true);
  alloc.set_entry_computation_parameter(11, {9, 8, 7}, true);

  proto = alloc.ToProto();
  EXPECT_THAT(proto, EqualsProto(R"pb(
                index: 42,
                size: 64,
                color: 3,
                is_thread_local: true
                is_tuple: true
                is_entry_computation_parameter: true
                parameter_number: 11
                parameter_shape_index: [ 9, 8, 7 ]
                is_parameter_aliased_with_output: true
              )pb"));
}

// Since BufferAllocation carries so many booleans this function creates
// the cartesian product of all those boolean value combinations to make sure
// none of them are mixed up.
template <typename Func>
void ForEachExampleBufferAllocation(Func func) {
  for (int index : {42, 43}) {
    for (int size : {128, 256}) {
      for (int color : {44, 55}) {
        for (bool is_constant : {true, false}) {
          for (bool is_persistent : {true, false}) {
            for (bool is_thread_local : {true, false}) {
              for (bool is_tuple : {true, false}) {
                for (bool maybe_live_out : {true, false}) {
                  BufferAllocation buf_allocation{index, size, color};
                  buf_allocation.set_constant(is_constant);
                  buf_allocation.set_persistent(is_persistent);
                  if (is_persistent) {
                    buf_allocation.set_initial_data(
                        std::vector<uint8_t>{1, 2, 3, 4});
                  }
                  buf_allocation.set_is_thread_local(is_thread_local);
                  buf_allocation.set_is_tuple(is_tuple);
                  buf_allocation.set_maybe_live_out(maybe_live_out);
                  func(buf_allocation);

                  buf_allocation.set_entry_computation_parameter(
                      33, ShapeIndex{1, 2, 3, 4},
                      /*parameter_aliased_with_output=*/true);
                  func(buf_allocation);
                }
              }
            }
          }
        }
      }
    }
  }
}

TEST(BufferAllocationTest, ToAndFromProto) {
  ForEachExampleBufferAllocation([](const BufferAllocation& allocation) {
    auto new_allocation = BufferAllocation::FromProto(allocation.ToProto());
    EXPECT_EQ(allocation.index(), new_allocation.index());
    EXPECT_EQ(allocation.size(), new_allocation.size());
    EXPECT_EQ(allocation.color(), new_allocation.color());
    EXPECT_EQ(allocation.is_constant(), new_allocation.is_constant());
    EXPECT_EQ(allocation.is_persistent(), new_allocation.is_persistent());
    EXPECT_EQ(allocation.initial_data(), new_allocation.initial_data());
    EXPECT_EQ(allocation.is_thread_local(), new_allocation.is_thread_local());
    EXPECT_EQ(allocation.is_tuple(), new_allocation.is_tuple());
    EXPECT_EQ(allocation.maybe_live_out(), new_allocation.maybe_live_out());
    EXPECT_EQ(allocation.is_parameter_aliased_with_output(),
              new_allocation.is_parameter_aliased_with_output());
    EXPECT_EQ(allocation.is_entry_computation_parameter(),
              new_allocation.is_entry_computation_parameter());

    if (allocation.is_entry_computation_parameter() &&
        new_allocation.is_entry_computation_parameter()) {
      // `BufferAllocation::parameter_number` and
      // `BufferAllocation::param_shape_index` abort if
      // `is_entry_computation_parameter` is not set to true. Therefore we can't
      // unconditionally add these expectations here.
      EXPECT_EQ(allocation.parameter_number(),
                new_allocation.parameter_number());
      EXPECT_EQ(allocation.param_shape_index(),
                new_allocation.param_shape_index());
    }
  });
}

void SetUnpaddedSize(HloComputationProto* computation, int64_t id,
                     int64_t size) {
  HloInstructionProto* i = computation->add_instructions();
  i->set_id(id);
  *i->mutable_shape() = ShapeUtil::MakeShape(U8, {size}).ToProto();
}

template <typename T>
inline T ValueOrDie(absl::StatusOr<T> status) {
  CHECK(status.ok());
  return *status;
}

TEST(ComputePeakMemoryTest, SimpleAllocation) {
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  BufferAssignmentProto proto;
  HeapSimulatorTrace* trace = proto.add_heap_simulator_traces();
  LogicalBufferProto* buffer = proto.add_logical_buffers();
  buffer->set_id(0);
  buffer->mutable_defined_at()->set_instruction_id(10);
  SetUnpaddedSize(computation, /*id=*/10, /*size=*/10);
  buffer->set_size(10);
  HeapSimulatorTrace::Event* event1 = trace->add_events();
  event1->set_buffer_id(0);
  event1->set_kind(HeapSimulatorTrace::Event::ALLOC);
  HeapSimulatorTrace::Event* event2 = trace->add_events();
  event2->set_buffer_id(0);
  event2->set_kind(HeapSimulatorTrace::Event::FREE);

  ASSERT_OK_AND_ASSIGN(auto result, ComputePeakMemorySizes(proto, hlo));
  EXPECT_EQ(result.padded, 10);
  EXPECT_EQ(result.unpadded, 10);
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 10);
}

TEST(ComputePeakMemoryTest, PaddedAllocation) {
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  BufferAssignmentProto proto;
  HeapSimulatorTrace* trace = proto.add_heap_simulator_traces();
  absl::flat_hash_map<int64_t, int64_t> logical_buffer_unpadded_sizes;
  LogicalBufferProto* buffer = proto.add_logical_buffers();
  buffer->set_id(0);
  buffer->mutable_defined_at()->set_instruction_id(10);
  SetUnpaddedSize(computation, /*id=*/10, /*size=*/36);
  buffer->set_size(64);
  HeapSimulatorTrace::Event* event1 = trace->add_events();
  event1->set_buffer_id(0);
  event1->set_kind(HeapSimulatorTrace::Event::ALLOC);
  HeapSimulatorTrace::Event* event2 = trace->add_events();
  event2->set_buffer_id(0);
  event2->set_kind(HeapSimulatorTrace::Event::FREE);

  ASSERT_OK_AND_ASSIGN(auto result, ComputePeakMemorySizes(proto, hlo));
  EXPECT_THAT(result, FieldsAre(64, 36));
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 64);
}

TEST(ComputePeakMemoryTest, MultipleBuffersSomePadded) {
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  BufferAssignmentProto proto;
  HeapSimulatorTrace* trace = proto.add_heap_simulator_traces();

  // Buffer 0 - padded
  LogicalBufferProto* buffer0 = proto.add_logical_buffers();
  buffer0->set_id(0);
  buffer0->mutable_defined_at()->set_instruction_id(10);
  buffer0->set_size(64);
  SetUnpaddedSize(computation, /*id=*/10, /*size=*/36);
  HeapSimulatorTrace::Event* event1 = trace->add_events();
  event1->set_buffer_id(buffer0->id());
  event1->set_kind(HeapSimulatorTrace::Event::ALLOC);

  // Buffer 1 - not padded
  LogicalBufferProto* buffer1 = proto.add_logical_buffers();
  buffer1->set_id(1);
  buffer1->mutable_defined_at()->set_instruction_id(11);
  buffer1->set_size(20);
  SetUnpaddedSize(computation, /*id=*/11, /*size=*/20);
  HeapSimulatorTrace::Event* event2 = trace->add_events();
  event2->set_buffer_id(buffer1->id());
  event2->set_kind(HeapSimulatorTrace::Event::ALLOC);

  // Peak memory should be 64 + 20 = 84 padded, and 36 + 20 = 56 unpadded.

  // Free buffer 0
  HeapSimulatorTrace::Event* event3 = trace->add_events();
  event3->set_buffer_id(buffer0->id());
  event3->set_kind(HeapSimulatorTrace::Event::FREE);

  // Free buffer 1
  HeapSimulatorTrace::Event* event4 = trace->add_events();
  event4->set_buffer_id(buffer1->id());
  event4->set_kind(HeapSimulatorTrace::Event::FREE);

  ASSERT_OK_AND_ASSIGN(auto result, ComputePeakMemorySizes(proto, hlo));
  EXPECT_THAT(result, FieldsAre(84, 56));
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 84);
}

TEST(ComputePeakMemoryTest, MultipleBuffers) {
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  BufferAssignmentProto proto;
  HeapSimulatorTrace* trace = proto.add_heap_simulator_traces();

  // Buffer 0
  LogicalBufferProto* buffer0 = proto.add_logical_buffers();
  buffer0->set_id(0);
  buffer0->mutable_defined_at()->set_instruction_id(10);
  buffer0->set_size(10);
  SetUnpaddedSize(computation, /*id=*/10, /*size=*/buffer0->size());
  HeapSimulatorTrace::Event* event1 = trace->add_events();
  event1->set_buffer_id(buffer0->id());
  event1->set_kind(HeapSimulatorTrace::Event::ALLOC);

  // Buffer 1
  LogicalBufferProto* buffer1 = proto.add_logical_buffers();
  buffer1->set_id(1);
  buffer1->mutable_defined_at()->set_instruction_id(11);
  buffer1->set_size(20);
  SetUnpaddedSize(computation, /*id=*/11, /*size=*/buffer1->size());
  HeapSimulatorTrace::Event* event2 = trace->add_events();
  event2->set_buffer_id(buffer1->id());
  event2->set_kind(HeapSimulatorTrace::Event::ALLOC);

  // Buffer 2
  LogicalBufferProto* buffer2 = proto.add_logical_buffers();
  buffer2->set_id(2);
  buffer2->mutable_defined_at()->set_instruction_id(12);
  buffer2->set_size(30);
  SetUnpaddedSize(computation, /*id=*/12, /*size=*/buffer2->size());
  HeapSimulatorTrace::Event* event3 = trace->add_events();
  event3->set_buffer_id(buffer2->id());
  event3->set_kind(HeapSimulatorTrace::Event::ALLOC);

  // Free buffer 0
  HeapSimulatorTrace::Event* event4 = trace->add_events();
  event4->set_buffer_id(buffer0->id());
  event4->set_kind(HeapSimulatorTrace::Event::FREE);

  // Free buffer 2
  HeapSimulatorTrace::Event* event5 = trace->add_events();
  event5->set_buffer_id(buffer2->id());
  event5->set_kind(HeapSimulatorTrace::Event::FREE);

  // Free buffer 1
  HeapSimulatorTrace::Event* event6 = trace->add_events();
  event6->set_buffer_id(buffer1->id());
  event6->set_kind(HeapSimulatorTrace::Event::FREE);

  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).padded, 60);
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).unpadded, 60);
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 60);
}

TEST(ComputePeakMemoryTest, SharedBuffers) {
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  BufferAssignmentProto proto;
  HeapSimulatorTrace* trace = proto.add_heap_simulator_traces();

  // Buffer 0
  LogicalBufferProto* buffer0 = proto.add_logical_buffers();
  buffer0->set_id(0);
  buffer0->mutable_defined_at()->set_instruction_id(10);
  buffer0->set_size(10);
  SetUnpaddedSize(computation, /*id=*/10, /*size=*/buffer0->size());

  // Buffer 1
  LogicalBufferProto* buffer1 = proto.add_logical_buffers();
  buffer1->set_id(1);
  buffer1->mutable_defined_at()->set_instruction_id(11);
  buffer1->set_size(10);  // same as buffer 0
  SetUnpaddedSize(computation, /*id=*/11, /*size=*/buffer1->size());

  // Allocate buffer 0
  HeapSimulatorTrace::Event* event1 = trace->add_events();
  event1->set_buffer_id(0);
  event1->set_kind(HeapSimulatorTrace::Event::ALLOC);

  // Make buffer 0 also visible as buffer 1.
  HeapSimulatorTrace::Event* event2 = trace->add_events();
  event2->set_buffer_id(1);
  event2->set_kind(HeapSimulatorTrace::Event::SHARE_WITH);
  event2->set_share_with_canonical_id(0);

  // Free buffer 1. This doesn't change mem usage, since
  // we explicitly allocated buffer 0 earlier.
  HeapSimulatorTrace::Event* event3 = trace->add_events();
  event3->set_buffer_id(1);
  event3->set_kind(HeapSimulatorTrace::Event::FREE);

  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).padded, 10);
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).unpadded, 10);
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 10);

  // Now allocate and free buffer 1 without sharing.
  HeapSimulatorTrace::Event* event4 = trace->add_events();
  event4->set_buffer_id(1);
  event4->set_kind(HeapSimulatorTrace::Event::ALLOC);
  HeapSimulatorTrace::Event* event5 = trace->add_events();
  event5->set_buffer_id(1);
  event5->set_kind(HeapSimulatorTrace::Event::FREE);

  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).padded, 20);
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).unpadded, 20);
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 20);
}

TEST(ComputePeakMemoryTest, SharedChain) {
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  BufferAssignmentProto proto;
  HeapSimulatorTrace* trace = proto.add_heap_simulator_traces();
  HeapSimulatorTrace::Event* e;

  // Buffer 0
  LogicalBufferProto* buffer0 = proto.add_logical_buffers();
  buffer0->set_id(0);
  buffer0->mutable_defined_at()->set_instruction_id(10);
  buffer0->set_size(10);
  SetUnpaddedSize(computation, /*id=*/10, /*size=*/buffer0->size());
  // Buffer 1
  LogicalBufferProto* buffer1 = proto.add_logical_buffers();
  buffer1->set_id(1);
  buffer1->mutable_defined_at()->set_instruction_id(11);
  buffer1->set_size(10);  // same as buffer 0
  SetUnpaddedSize(computation, /*id=*/11, /*size=*/buffer1->size());
  // Buffer 2
  LogicalBufferProto* buffer2 = proto.add_logical_buffers();
  buffer2->set_id(2);
  buffer2->mutable_defined_at()->set_instruction_id(12);
  buffer2->set_size(10);  // same as buffer 0
  SetUnpaddedSize(computation, /*id=*/12, /*size=*/buffer2->size());
  // Buffer 3
  LogicalBufferProto* buffer3 = proto.add_logical_buffers();
  buffer3->set_id(3);
  buffer3->mutable_defined_at()->set_instruction_id(13);
  buffer3->set_size(300);
  SetUnpaddedSize(computation, /*id=*/13, /*size=*/buffer3->size());
  // Buffer 4
  LogicalBufferProto* buffer4 = proto.add_logical_buffers();
  buffer4->set_id(4);
  buffer4->mutable_defined_at()->set_instruction_id(14);
  buffer4->set_size(4000);
  SetUnpaddedSize(computation, /*id=*/14, /*size=*/buffer4->size());

  // Make buffer 0 visible as buffer 1.
  e = trace->add_events();
  e->set_buffer_id(1);
  e->set_kind(HeapSimulatorTrace::Event::SHARE_WITH);
  e->set_share_with_canonical_id(0);

  // Make buffer 1 visible as buffer 2.
  e = trace->add_events();
  e->set_buffer_id(2);
  e->set_kind(HeapSimulatorTrace::Event::SHARE_WITH);
  e->set_share_with_canonical_id(1);

  // Free buffer 2. This doesn't deallocate any memory, since buffer 1
  // is sharing buffer 0 as well.
  e = trace->add_events();
  e->set_buffer_id(2);
  e->set_kind(HeapSimulatorTrace::Event::FREE);

  e = trace->add_events();
  e->set_buffer_id(3);
  e->set_kind(HeapSimulatorTrace::Event::ALLOC);
  e = trace->add_events();
  e->set_buffer_id(3);
  e->set_kind(HeapSimulatorTrace::Event::FREE);

  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).padded, 310);
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).unpadded, 310);
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 310);

  // Free buffer 1, as well. Now all buffers (including 0) are deallocated.
  e = trace->add_events();
  e->set_buffer_id(1);
  e->set_kind(HeapSimulatorTrace::Event::FREE);

  e = trace->add_events();
  e->set_buffer_id(4);
  e->set_kind(HeapSimulatorTrace::Event::ALLOC);
  e = trace->add_events();
  e->set_buffer_id(4);
  e->set_kind(HeapSimulatorTrace::Event::FREE);

  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).padded, 4000);
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).unpadded, 4000);
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 4000);
}

TEST(ComputePeakMemoryTest, SharedChainReverseOrder) {
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  BufferAssignmentProto proto;
  HeapSimulatorTrace* trace = proto.add_heap_simulator_traces();
  HeapSimulatorTrace::Event* e;

  // Buffer 0
  LogicalBufferProto* buffer0 = proto.add_logical_buffers();
  buffer0->set_id(0);
  buffer0->mutable_defined_at()->set_instruction_id(10);
  buffer0->set_size(10);
  SetUnpaddedSize(computation, /*id=*/10, /*size=*/buffer0->size());
  // Buffer 1
  LogicalBufferProto* buffer1 = proto.add_logical_buffers();
  buffer1->set_id(1);
  buffer1->mutable_defined_at()->set_instruction_id(11);
  buffer1->set_size(10);  // same as buffer 0
  SetUnpaddedSize(computation, /*id=*/11, /*size=*/buffer1->size());
  // Buffer 2
  LogicalBufferProto* buffer2 = proto.add_logical_buffers();
  buffer2->set_id(2);
  buffer2->mutable_defined_at()->set_instruction_id(12);
  buffer2->set_size(10);  // same as buffer 0
  SetUnpaddedSize(computation, /*id=*/12, /*size=*/buffer2->size());
  // Buffer 3
  LogicalBufferProto* buffer3 = proto.add_logical_buffers();
  buffer3->set_id(3);
  buffer3->mutable_defined_at()->set_instruction_id(13);
  buffer3->set_size(300);
  SetUnpaddedSize(computation, /*id=*/13, /*size=*/buffer3->size());
  // Buffer 4
  LogicalBufferProto* buffer4 = proto.add_logical_buffers();
  buffer4->set_id(4);
  buffer4->mutable_defined_at()->set_instruction_id(14);
  buffer4->set_size(4000);
  SetUnpaddedSize(computation, /*id=*/14, /*size=*/buffer4->size());

  // Make buffer 0 visible as buffer 1.
  e = trace->add_events();
  e->set_buffer_id(1);
  e->set_kind(HeapSimulatorTrace::Event::SHARE_WITH);
  e->set_share_with_canonical_id(0);

  // Make buffer 1 visible as buffer 2.
  e = trace->add_events();
  e->set_buffer_id(2);
  e->set_kind(HeapSimulatorTrace::Event::SHARE_WITH);
  e->set_share_with_canonical_id(1);

  // Free buffer 1, and set the first peak.
  e = trace->add_events();
  e->set_buffer_id(1);
  e->set_kind(HeapSimulatorTrace::Event::FREE);
  e = trace->add_events();
  e->set_buffer_id(3);
  e->set_kind(HeapSimulatorTrace::Event::ALLOC);

  // We expect buffer 0 to still be alive here.
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).padded, 310);
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).unpadded, 310);
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 310);
  e = trace->add_events();
  e->set_buffer_id(3);
  e->set_kind(HeapSimulatorTrace::Event::FREE);

  // Free buffer 0, as well. Memory usage should now be 0.
  e = trace->add_events();
  e->set_buffer_id(0);
  e->set_kind(HeapSimulatorTrace::Event::FREE);

  // Set second peak.
  e = trace->add_events();
  e->set_buffer_id(4);
  e->set_kind(HeapSimulatorTrace::Event::ALLOC);
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).padded, 4000);
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).unpadded, 4000);
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 4000);
}

TEST(ComputePeakMemoryTest, SharingAllocatesBuffers) {
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  BufferAssignmentProto proto;
  HeapSimulatorTrace* trace = proto.add_heap_simulator_traces();
  HeapSimulatorTrace::Event* e;

  // Buffer 0
  LogicalBufferProto* buffer0 = proto.add_logical_buffers();
  buffer0->set_id(0);
  buffer0->mutable_defined_at()->set_instruction_id(10);
  buffer0->set_size(10);
  SetUnpaddedSize(computation, /*id=*/10, /*size=*/buffer0->size());
  // logical_buffer_unpadded_sizes[buffer0->id()] = buffer0->size();

  // Buffer 1
  LogicalBufferProto* buffer1 = proto.add_logical_buffers();
  buffer1->set_id(1);
  buffer1->mutable_defined_at()->set_instruction_id(11);
  buffer1->set_size(10);  // same as buffer 0
  SetUnpaddedSize(computation, /*id=*/11, /*size=*/buffer1->size());

  // Buffer 2
  LogicalBufferProto* buffer2 = proto.add_logical_buffers();
  buffer2->set_id(2);
  buffer2->mutable_defined_at()->set_instruction_id(12);
  buffer2->set_size(200);
  SetUnpaddedSize(computation, /*id=*/12, /*size=*/buffer2->size());

  // Make buffer 0 visible as buffer 1. This allocates buffer 0.
  e = trace->add_events();
  e->set_buffer_id(1);
  e->set_kind(HeapSimulatorTrace::Event::SHARE_WITH);
  e->set_share_with_canonical_id(0);

  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).padded, 10);
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).unpadded, 10);
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 10);

  // Free buffer 1. This also deallocates buffer 0 since it wasn't explicitly
  // allocated before.
  e->set_buffer_id(1);
  e->set_kind(HeapSimulatorTrace::Event::FREE);

  // Alloc and then free buffer 2, thus making this point in time the new peak.
  e = trace->add_events();
  e->set_buffer_id(2);
  e->set_kind(HeapSimulatorTrace::Event::ALLOC);
  e = trace->add_events();
  e->set_buffer_id(2);
  e->set_kind(HeapSimulatorTrace::Event::FREE);

  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).padded, 200);
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).unpadded, 200);
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 200);
}

TEST(ComputePeakMemoryTest, EmptyProto) {
  HloModuleProto hlo;
  BufferAssignmentProto proto;
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).padded, 0);
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).unpadded, 0);
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 0);
}

TEST(ComputePeakMemoryTest, ProtoWithNoEvents) {
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  BufferAssignmentProto proto;
  proto.add_heap_simulator_traces();

  // Buffer 0
  LogicalBufferProto* buffer0 = proto.add_logical_buffers();
  buffer0->set_id(0);
  buffer0->mutable_defined_at()->set_instruction_id(10);
  buffer0->set_size(42);
  SetUnpaddedSize(computation, /*id=*/10, /*size=*/buffer0->size());
  // Buffer 1
  LogicalBufferProto* buffer1 = proto.add_logical_buffers();
  buffer1->set_id(1);
  buffer1->mutable_defined_at()->set_instruction_id(11);
  buffer1->set_size(23);
  SetUnpaddedSize(computation, /*id=*/11, /*size=*/buffer1->size());

  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).padded, 0);
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).unpadded, 0);
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 0);
}

TEST(ComputePeakMemoryTest, BufferAllocations) {
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  BufferAssignmentProto proto;
  LogicalBufferProto* buffer42 = proto.add_logical_buffers();
  buffer42->set_id(42);
  buffer42->mutable_defined_at()->set_instruction_id(42);
  buffer42->set_size(1024);
  SetUnpaddedSize(computation, /*id=*/42, /*size=*/buffer42->size());
  BufferAllocationProto* alloc = proto.add_buffer_allocations();

  auto TestAllocation = [&](bool is_entry_computation_parameter,
                            bool is_thread_local, bool is_constant,
                            bool maybe_live_out) -> PeakMemorySizes {
    alloc->set_is_entry_computation_parameter(is_entry_computation_parameter);
    alloc->set_is_thread_local(is_thread_local);
    alloc->set_is_constant(is_constant);
    alloc->set_maybe_live_out(maybe_live_out);
    return *ComputePeakMemorySizes(proto, hlo);
  };

  BufferAllocationProto::Assigned* assigned = alloc->add_assigned();
  assigned->set_logical_buffer_id(42);
  EXPECT_THAT(TestAllocation(false, false, false, false), FieldsAre(0, 0));
  EXPECT_THAT(TestAllocation(false, true, false, false), FieldsAre(0, 0));
  EXPECT_THAT(TestAllocation(false, false, true, false), FieldsAre(1024, 1024));
  EXPECT_THAT(TestAllocation(true, false, false, false), FieldsAre(1024, 1024));
  EXPECT_THAT(TestAllocation(false, false, false, true), FieldsAre(1024, 1024));
  EXPECT_THAT(TestAllocation(true, true, false, true), FieldsAre(0, 0));
}

TEST(ComputePeakMemoryTest, MultipleAssignments) {
  BufferAssignmentProto proto;
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  LogicalBufferProto* buffer1 = proto.add_logical_buffers();
  buffer1->set_id(1);
  buffer1->mutable_defined_at()->set_instruction_id(11);
  buffer1->set_size(1);
  SetUnpaddedSize(computation, /*id=*/11, /*size=*/buffer1->size());
  LogicalBufferProto* buffer2 = proto.add_logical_buffers();
  buffer2->set_id(2);
  buffer2->mutable_defined_at()->set_instruction_id(12);
  buffer2->set_size(22);
  SetUnpaddedSize(computation, /*id=*/12, /*size=*/buffer2->size());
  LogicalBufferProto* buffer3 = proto.add_logical_buffers();
  buffer3->set_id(3);
  buffer3->mutable_defined_at()->set_instruction_id(13);
  buffer3->set_size(333);
  SetUnpaddedSize(computation, /*id=*/13, /*size=*/buffer3->size());
  LogicalBufferProto* buffer4 = proto.add_logical_buffers();
  buffer4->set_id(4);
  buffer4->mutable_defined_at()->set_instruction_id(14);
  buffer4->set_size(4444);
  SetUnpaddedSize(computation, /*id=*/14, /*size=*/buffer4->size());
  LogicalBufferProto* buffer5 = proto.add_logical_buffers();
  buffer5->set_id(5);
  buffer5->mutable_defined_at()->set_instruction_id(15);
  buffer5->set_size(55555);
  SetUnpaddedSize(computation, /*id=*/15, /*size=*/buffer5->size());

  BufferAllocationProto* alloc = proto.add_buffer_allocations();
  alloc->add_assigned()->set_logical_buffer_id(1);
  alloc->add_assigned()->set_logical_buffer_id(2);
  alloc->add_assigned()->set_logical_buffer_id(3);
  alloc->add_assigned()->set_logical_buffer_id(23);  // doesn't exit
  alloc->set_is_entry_computation_parameter(true);
  alloc->set_is_thread_local(false);
  alloc->set_is_constant(false);
  alloc->set_maybe_live_out(false);
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).padded, 333);
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).unpadded, 333);
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 333);
}

TEST(ComputePeakMemoryTest, ShareParameter) {
  BufferAssignmentProto proto;
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  HeapSimulatorTrace* trace = proto.add_heap_simulator_traces();
  LogicalBufferProto* buffer0 = proto.add_logical_buffers();
  buffer0->set_id(0);
  buffer0->mutable_defined_at()->set_instruction_id(10);
  buffer0->set_size(1024);
  SetUnpaddedSize(computation, /*id=*/10, /*size=*/buffer0->size());
  LogicalBufferProto* buffer1 = proto.add_logical_buffers();
  buffer1->set_id(1);
  buffer1->mutable_defined_at()->set_instruction_id(11);
  buffer1->set_size(1024);
  SetUnpaddedSize(computation, /*id=*/11, /*size=*/buffer1->size());

  // buffer 0 is a parameter
  BufferAllocationProto* alloc = proto.add_buffer_allocations();
  alloc->add_assigned()->set_logical_buffer_id(0);
  alloc->set_is_entry_computation_parameter(true);
  alloc->set_is_thread_local(false);

  // buffer 0 is shared with buffer 1
  HeapSimulatorTrace::Event* e;
  e = trace->add_events();
  e->set_buffer_id(1);
  e->set_kind(HeapSimulatorTrace::Event::SHARE_WITH);
  e->set_share_with_canonical_id(0);

  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).padded, 1024);
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).unpadded, 1024);
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 1024);
}

TEST(ComputePeakMemoryTest, StaticBufferAlsoGetsAllocated) {
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  BufferAssignmentProto proto;
  HeapSimulatorTrace* trace = proto.add_heap_simulator_traces();
  LogicalBufferProto* buffer0 = proto.add_logical_buffers();
  buffer0->set_id(0);
  buffer0->mutable_defined_at()->set_instruction_id(10);
  buffer0->set_size(1024);
  SetUnpaddedSize(computation, /*id=*/10, /*size=*/buffer0->size());

  // buffer 0 is a parameter
  BufferAllocationProto* alloc = proto.add_buffer_allocations();
  alloc->add_assigned()->set_logical_buffer_id(0);
  alloc->set_is_entry_computation_parameter(true);
  alloc->set_is_thread_local(false);

  // now we "allocate" buffer 0. It's already live, so this doesn't
  // do anything.
  HeapSimulatorTrace::Event* e;
  e = trace->add_events();
  e->set_buffer_id(0);
  e->set_kind(HeapSimulatorTrace::Event::ALLOC);

  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).padded, 1024);
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).unpadded, 1024);
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 1024);
}

TEST(ComputePeakMemoryTest, ParamBufferAndAllocationBuffer) {
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  BufferAssignmentProto proto;
  HeapSimulatorTrace* trace = proto.add_heap_simulator_traces();
  LogicalBufferProto* buffer0 = proto.add_logical_buffers();
  buffer0->set_id(0);
  buffer0->mutable_defined_at()->set_instruction_id(10);
  buffer0->set_size(123);
  SetUnpaddedSize(computation, /*id=*/10, /*size=*/buffer0->size());
  LogicalBufferProto* buffer1 = proto.add_logical_buffers();
  buffer1->set_id(1);
  buffer1->mutable_defined_at()->set_instruction_id(11);
  buffer1->set_size(321);
  SetUnpaddedSize(computation, /*id=*/11, /*size=*/buffer1->size());

  // buffer 0 is a parameter.
  BufferAllocationProto* alloc = proto.add_buffer_allocations();
  alloc->add_assigned()->set_logical_buffer_id(0);
  alloc->set_is_entry_computation_parameter(true);
  alloc->set_is_thread_local(false);

  // buffer 1 is allocated through an event.
  HeapSimulatorTrace::Event* e;
  e = trace->add_events();
  e->set_buffer_id(1);
  e->set_kind(HeapSimulatorTrace::Event::ALLOC);

  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).padded, 123 + 321);
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).unpadded, 123 + 321);
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 123 + 321);
}

TEST(ComputePeakMemoryTest, LargeResult) {
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  BufferAssignmentProto proto;
  LogicalBufferProto* buffer0 = proto.add_logical_buffers();
  buffer0->set_id(0);
  buffer0->mutable_defined_at()->set_instruction_id(10);
  buffer0->set_size(1LL << 33);
  SetUnpaddedSize(computation, /*id=*/10, /*size=*/buffer0->size());

  BufferAllocationProto* alloc = proto.add_buffer_allocations();
  alloc->add_assigned()->set_logical_buffer_id(0);
  alloc->set_is_entry_computation_parameter(true);

  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).padded, 1LL << 33);
  EXPECT_EQ(ValueOrDie(ComputePeakMemorySizes(proto, hlo)).unpadded, 1LL << 33);
  EXPECT_EQ(ValueOrDie(ComputePeakMemory(proto)), 1LL << 33);
}

TEST(ComputePeakMemoryTest, UnknownBufferIdReturnsInternalError) {
  HloModuleProto hlo;
  BufferAssignmentProto proto;
  HeapSimulatorTrace* trace = proto.add_heap_simulator_traces();
  HeapSimulatorTrace::Event* event = trace->add_events();
  event->set_buffer_id(999);
  event->set_kind(HeapSimulatorTrace::Event::ALLOC);
  event->set_instruction_name("missing");

  EXPECT_THAT(ComputePeakMemorySizes(proto, hlo),
              absl_testing::StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(ComputePeakMemory(proto),
              absl_testing::StatusIs(absl::StatusCode::kInternal));
}

TEST(ComputePeakMemoryTest, UnknownShareWithCanonicalIdReturnsInternalError) {
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  BufferAssignmentProto proto;
  LogicalBufferProto* buffer0 = proto.add_logical_buffers();
  buffer0->set_id(0);
  buffer0->mutable_defined_at()->set_instruction_id(10);
  buffer0->set_size(16);
  SetUnpaddedSize(computation, /*id=*/10, /*size=*/16);

  HeapSimulatorTrace* trace = proto.add_heap_simulator_traces();
  HeapSimulatorTrace::Event* event = trace->add_events();
  event->set_buffer_id(0);
  event->set_kind(HeapSimulatorTrace::Event::SHARE_WITH);
  event->set_share_with_canonical_id(999);
  event->set_instruction_name("share_missing");

  EXPECT_THAT(ComputePeakMemorySizes(proto, hlo),
              absl_testing::StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(ComputePeakMemory(proto),
              absl_testing::StatusIs(absl::StatusCode::kInternal));
}

TEST(ComputePeakMemoryTest, SelfSharingShareWithReturnsInternalError) {
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  BufferAssignmentProto proto;
  LogicalBufferProto* buffer0 = proto.add_logical_buffers();
  buffer0->set_id(0);
  buffer0->mutable_defined_at()->set_instruction_id(10);
  buffer0->set_size(16);
  SetUnpaddedSize(computation, /*id=*/10, /*size=*/16);

  HeapSimulatorTrace* trace = proto.add_heap_simulator_traces();
  HeapSimulatorTrace::Event* event = trace->add_events();
  event->set_buffer_id(0);
  event->set_kind(HeapSimulatorTrace::Event::SHARE_WITH);
  event->set_share_with_canonical_id(0);
  event->set_instruction_name("share_self");

  EXPECT_THAT(ComputePeakMemorySizes(proto, hlo),
              absl_testing::StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(ComputePeakMemory(proto),
              absl_testing::StatusIs(absl::StatusCode::kInternal));
}

TEST(ComputeLogicalBufferUnpaddedSizesTest, Basic) {
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  BufferAssignmentProto proto;

  LogicalBufferProto* buffer0 = proto.add_logical_buffers();
  buffer0->set_id(0);
  buffer0->mutable_defined_at()->set_instruction_id(10);
  buffer0->set_size(123);
  SetUnpaddedSize(computation, /*id=*/10, /*size=*/100);

  LogicalBufferProto* buffer1 = proto.add_logical_buffers();
  buffer1->set_id(1);
  buffer1->mutable_defined_at()->set_instruction_id(11);
  buffer1->set_size(456);
  SetUnpaddedSize(computation, /*id=*/11, /*size=*/400);

  ASSERT_OK_AND_ASSIGN(auto sizes,
                       ComputeLogicalBufferUnpaddedSizes(hlo, proto));

  EXPECT_EQ(sizes.size(), 2);
  EXPECT_EQ(sizes[0], 100);
  EXPECT_EQ(sizes[1], 400);
}

TEST(ComputeLogicalBufferUnpaddedSizesTest, NestedTuple) {
  HloModuleProto hlo;
  HloComputationProto* computation = hlo.add_computations();
  BufferAssignmentProto proto;

  // Instruction 10: flat tuple (f32[10], s32[20]) to verify depth <= 1 is
  // unchanged.
  HloInstructionProto* flat_inst = computation->add_instructions();
  flat_inst->set_id(10);
  *flat_inst->mutable_shape() =
      ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeShape(F32, {10}), ShapeUtil::MakeShape(S32, {20})})
          .ToProto();

  LogicalBufferProto* flat_buf0 = proto.add_logical_buffers();
  flat_buf0->set_id(0);
  flat_buf0->mutable_defined_at()->set_instruction_id(10);
  flat_buf0->mutable_defined_at()->add_shape_index(0);
  flat_buf0->set_size(64);

  LogicalBufferProto* flat_buf1 = proto.add_logical_buffers();
  flat_buf1->set_id(1);
  flat_buf1->mutable_defined_at()->set_instruction_id(10);
  flat_buf1->mutable_defined_at()->add_shape_index(1);
  flat_buf1->set_size(128);

  // Instruction 20: nested 2-element top-level tuple:
  //   ((s32[10]), (f32[8,8], f32[16], f32[100]))
  // Top-level tuple has arity 2 (pointer table size = 2 * 8 = 16 bytes).
  // Subtuple 0 has arity 1 (pointer table size = 1 * 8 = 8 bytes).
  HloInstructionProto* nested_inst = computation->add_instructions();
  nested_inst->set_id(20);
  *nested_inst->mutable_shape() =
      ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(S32, {10})}),
           ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {8, 8}),
                                      ShapeUtil::MakeShape(F32, {16}),
                                      ShapeUtil::MakeShape(F32, {100})})})
          .ToProto();

  // Buffer at {0, 0}: leaf s32[10] -> 40 bytes.
  LogicalBufferProto* nested_buf0 = proto.add_logical_buffers();
  nested_buf0->set_id(2);
  nested_buf0->mutable_defined_at()->set_instruction_id(20);
  nested_buf0->mutable_defined_at()->add_shape_index(0);
  nested_buf0->mutable_defined_at()->add_shape_index(0);
  nested_buf0->set_size(64);

  // Buffer at {1, 0} (Branch B regression: last component 0 is < top-level
  // arity 2, so old code resolved top-level element 0 and returned 8 bytes).
  // Leaf f32[8,8] -> 256 bytes.
  LogicalBufferProto* nested_buf1 = proto.add_logical_buffers();
  nested_buf1->set_id(3);
  nested_buf1->mutable_defined_at()->set_instruction_id(20);
  nested_buf1->mutable_defined_at()->add_shape_index(1);
  nested_buf1->mutable_defined_at()->add_shape_index(0);
  nested_buf1->set_size(512);

  // Buffer at {1, 2} (Branch A regression: last component 2 is >= top-level
  // arity 2, so old code kept the top-level 2-tuple and returned 16 bytes).
  // Leaf f32[100] -> 400 bytes.
  LogicalBufferProto* nested_buf2 = proto.add_logical_buffers();
  nested_buf2->set_id(4);
  nested_buf2->mutable_defined_at()->set_instruction_id(20);
  nested_buf2->mutable_defined_at()->add_shape_index(1);
  nested_buf2->mutable_defined_at()->add_shape_index(2);
  nested_buf2->set_size(512);

  // Buffer at {0, 99}: out-of-range component 99 degrades gracefully to
  // historical behavior (last component 99 >= top-level arity 2 -> top-level
  // 2-tuple pointer table size = 16 bytes) without crashing.
  LogicalBufferProto* oob_buf = proto.add_logical_buffers();
  oob_buf->set_id(5);
  oob_buf->mutable_defined_at()->set_instruction_id(20);
  oob_buf->mutable_defined_at()->add_shape_index(0);
  oob_buf->mutable_defined_at()->add_shape_index(99);
  oob_buf->set_size(64);

  ASSERT_OK_AND_ASSIGN(auto sizes,
                       ComputeLogicalBufferUnpaddedSizes(hlo, proto));

  EXPECT_EQ(sizes.size(), 6);
  EXPECT_EQ(sizes[0], 40);   // flat {0}: 10 * 4 bytes
  EXPECT_EQ(sizes[1], 80);   // flat {1}: 20 * 4 bytes
  EXPECT_EQ(sizes[2], 40);   // nested {0, 0}: 10 * 4 bytes (not 8)
  EXPECT_EQ(sizes[3], 256);  // nested {1, 0}: 8 * 8 * 4 bytes (not 8)
  EXPECT_EQ(sizes[4], 400);  // nested {1, 2}: 100 * 4 bytes (not 16)
  EXPECT_EQ(sizes[5], 16);   // out-of-range {0, 99}: fallback -> 16 bytes
}

TEST(ComputeLogicalBufferUnpaddedSizesTest, UnknownInstructionId) {
  HloModuleProto hlo;
  BufferAssignmentProto proto;

  LogicalBufferProto* buffer = proto.add_logical_buffers();
  buffer->set_id(0);
  buffer->mutable_defined_at()->set_instruction_id(99);
  buffer->set_size(128);

  EXPECT_THAT(ComputeLogicalBufferUnpaddedSizes(hlo, proto),
              absl_testing::StatusIs(absl::StatusCode::kInternal,
                                     HasSubstr("unknown instruction_id 99")));
  EXPECT_THAT(ComputePeakMemorySizes(proto, hlo),
              absl_testing::StatusIs(absl::StatusCode::kInternal,
                                     HasSubstr("unknown instruction_id 99")));
}

TEST(ComputeTotalAllocationBytesTest, EmptyProto) {
  BufferAssignmentProto proto;
  EXPECT_EQ(ComputeTotalAllocationBytes(proto, /*memory_color=*/0), 0);
}

TEST(ComputeTotalAllocationBytesTest, MixedColorAllocations) {
  BufferAssignmentProto proto;
  BufferAllocationProto* alloc1 = proto.add_buffer_allocations();
  alloc1->set_size(10);
  alloc1->set_color(0);
  BufferAllocationProto* alloc2 = proto.add_buffer_allocations();
  alloc2->set_size(20);
  alloc2->set_color(1);
  BufferAllocationProto* alloc3 = proto.add_buffer_allocations();
  alloc3->set_size(30);
  alloc3->set_color(0);
  EXPECT_EQ(ComputeTotalAllocationBytes(proto, /*memory_color=*/0), 40);
}

TEST(ComputeTotalAllocationBytesTest, LargeAllocations) {
  BufferAssignmentProto proto;
  BufferAllocationProto* alloc1 = proto.add_buffer_allocations();
  alloc1->set_size(1LL << 33);
  alloc1->set_color(0);
  BufferAllocationProto* alloc3 = proto.add_buffer_allocations();
  alloc3->set_size(1LL << 33);
  alloc3->set_color(0);
  EXPECT_EQ(ComputeTotalAllocationBytes(proto, /*memory_color=*/0), 1LL << 34);
}

TEST(ComputeIndefiniteAllocationsTest, Empty) {
  BufferAssignmentProto proto;
  EXPECT_EQ(ComputeIndefiniteAllocationsInBytes(proto, /*memory_color=*/0), 0);
}

TEST(ComputeIndefiniteAllocationsTest, AllConditionsFalse) {
  BufferAssignmentProto proto;
  BufferAllocationProto* alloc1 = proto.add_buffer_allocations();
  alloc1->set_size(10);
  alloc1->set_is_thread_local(false);
  alloc1->set_is_entry_computation_parameter(false);
  alloc1->set_is_constant(false);
  alloc1->set_maybe_live_out(false);
  EXPECT_EQ(ComputeIndefiniteAllocationsInBytes(proto, /*memory_color=*/0), 0);
}

TEST(ComputeIndefiniteAllocationsTest, IsThreadLocal) {
  // Thread-local allocations are never materialized, so they do not count.
  BufferAssignmentProto proto;
  BufferAllocationProto* alloc1 = proto.add_buffer_allocations();
  alloc1->set_size(10);
  alloc1->set_is_thread_local(true);
  EXPECT_EQ(ComputeIndefiniteAllocationsInBytes(proto, /*memory_color=*/0), 0);
}

TEST(ComputeIndefiniteAllocationsTest, IsEntryComputationParameter) {
  BufferAssignmentProto proto;
  BufferAllocationProto* alloc1 = proto.add_buffer_allocations();
  alloc1->set_size(10);
  alloc1->set_is_entry_computation_parameter(true);
  EXPECT_EQ(ComputeIndefiniteAllocationsInBytes(proto, /*memory_color=*/0), 10);
}

TEST(ComputeIndefiniteAllocationsTest, IsConstant) {
  BufferAssignmentProto proto;
  BufferAllocationProto* alloc1 = proto.add_buffer_allocations();
  alloc1->set_size(10);
  alloc1->set_is_constant(true);
  EXPECT_EQ(ComputeIndefiniteAllocationsInBytes(proto, /*memory_color=*/0), 10);
}

TEST(ComputeIndefiniteAllocationsTest, MaybeLiveOut) {
  BufferAssignmentProto proto;
  BufferAllocationProto* alloc1 = proto.add_buffer_allocations();
  alloc1->set_size(10);
  alloc1->set_maybe_live_out(true);
  EXPECT_EQ(ComputeIndefiniteAllocationsInBytes(proto, /*memory_color=*/0), 10);
}

TEST(ComputeIndefiniteAllocationsTest, AllConditionsTrue) {
  BufferAssignmentProto proto;
  BufferAllocationProto* alloc1 = proto.add_buffer_allocations();
  alloc1->set_size(10);
  alloc1->set_is_thread_local(true);
  alloc1->set_is_entry_computation_parameter(true);
  alloc1->set_is_constant(true);
  alloc1->set_maybe_live_out(true);
  // Thread-local wins: such an allocation is never materialized.
  EXPECT_EQ(ComputeIndefiniteAllocationsInBytes(proto, /*memory_color=*/0), 0);
}

TEST(ComputeIndefiniteAllocationsTest, MultipleAllocations) {
  BufferAssignmentProto proto;
  BufferAllocationProto* alloc1 = proto.add_buffer_allocations();
  alloc1->set_size(10);
  alloc1->set_is_thread_local(true);
  BufferAllocationProto* alloc2 = proto.add_buffer_allocations();
  alloc2->set_size(20);
  alloc2->set_is_entry_computation_parameter(true);
  BufferAllocationProto* alloc3 = proto.add_buffer_allocations();
  alloc3->set_size(30);
  alloc3->set_is_constant(true);
  BufferAllocationProto* alloc4 = proto.add_buffer_allocations();
  alloc4->set_size(40);
  alloc4->set_maybe_live_out(true);
  BufferAllocationProto* alloc5 = proto.add_buffer_allocations();
  alloc5->set_size(500);
  EXPECT_EQ(ComputeIndefiniteAllocationsInBytes(proto, /*memory_color=*/0), 90);
}

TEST(ComputeIndefiniteAllocationsTest, NonMatchingColorAllocations) {
  BufferAssignmentProto proto;
  BufferAllocationProto* alloc1 = proto.add_buffer_allocations();
  alloc1->set_size(10);
  alloc1->set_color(1);
  alloc1->set_is_thread_local(true);
  BufferAllocationProto* alloc2 = proto.add_buffer_allocations();
  alloc2->set_size(20);
  alloc2->set_color(2);
  alloc2->set_is_constant(true);
  EXPECT_EQ(ComputeIndefiniteAllocationsInBytes(proto, /*memory_color=*/0), 0);
}

TEST(ComputeIndefiniteAllocationsTest, OnlyMatchingColorAllocations) {
  BufferAssignmentProto proto;
  BufferAllocationProto* alloc1 = proto.add_buffer_allocations();
  alloc1->set_size(10);
  alloc1->set_color(0);
  alloc1->set_is_thread_local(true);
  BufferAllocationProto* alloc2 = proto.add_buffer_allocations();
  alloc2->set_size(20);
  alloc2->set_color(0);
  alloc2->set_is_constant(true);
  EXPECT_EQ(ComputeIndefiniteAllocationsInBytes(proto, /*memory_color=*/0), 20);
}

TEST(ComputeIndefiniteAllocationsTest, MixedColorAllocations) {
  BufferAssignmentProto proto;
  BufferAllocationProto* alloc1 = proto.add_buffer_allocations();
  alloc1->set_size(10);
  alloc1->set_color(0);
  alloc1->set_is_thread_local(true);
  BufferAllocationProto* alloc2 = proto.add_buffer_allocations();
  alloc2->set_size(20);
  alloc2->set_color(1);
  alloc2->set_is_constant(true);
  BufferAllocationProto* alloc3 = proto.add_buffer_allocations();
  alloc3->set_size(30);
  alloc3->set_color(0);
  alloc3->set_maybe_live_out(true);
  EXPECT_EQ(ComputeIndefiniteAllocationsInBytes(proto, /*memory_color=*/0), 30);
}

TEST_F(BufferAssignmentTest, TopologicalOrder) {
  auto module = CreateNewVerifiedModule();
  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32_, "param0"));

  // small: f32[] (4 bytes)
  auto small = builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32_, HloOpcode::kNegate, param0));

  // large: f32[100] (400 bytes).
  // large depends on small, enforcing topological order: small then large.
  auto large = builder.AddInstruction(
      HloInstruction::CreateBroadcast(f32vec100_, small, {}));

  // Return a tuple containing both to ensure they are both live/output.
  builder.AddInstruction(HloInstruction::CreateTuple({small, large}));
  module->AddEntryComputation(builder.Build());

  // Even though we use DependencyHloOrdering, we must set a valid schedule
  // for the module to pass verification/setup.
  HloSchedule schedule(module.get());
  schedule.set_sequence(
      module->entry_computation(),
      {param0, small, large, module->entry_computation()->root_instruction()});
  CHECK_OK(module->set_schedule(schedule));

  // Run with kBiggestFirst
  {
    BufferAssigner::Options opts;
    opts.buffer_order = BufferAssigner::BufferOrder::kBiggestFirst;
    auto assignment =
        BufferAssigner::Run(
            module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
            &BufferSizeBytes, &alias_info_,
            [](LogicalBuffer::Color) { return 1; }, std::move(opts))
            .value();

    const BufferAllocation& alloc_small =
        GetAssignedOutputAllocation(*assignment, small);
    const BufferAllocation& alloc_large =
        GetAssignedOutputAllocation(*assignment, large);

    // Expect large assigned before small (lower index) because it's bigger.
    EXPECT_LT(alloc_large.index(), alloc_small.index());
  }

  // Run with kTopological
  {
    BufferAssigner::Options opts;
    opts.buffer_order = BufferAssigner::BufferOrder::kTopological;
    auto assignment =
        BufferAssigner::Run(
            module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
            &BufferSizeBytes, &alias_info_,
            [](LogicalBuffer::Color) { return 1; }, std::move(opts))
            .value();

    const BufferAllocation& alloc_small =
        GetAssignedOutputAllocation(*assignment, small);
    const BufferAllocation& alloc_large =
        GetAssignedOutputAllocation(*assignment, large);

    // Expect small assigned before large (lower index) because it comes first
    // in topological order (dependency).
    EXPECT_LT(alloc_small.index(), alloc_large.index());
  }
}

TEST_F(BufferAssignmentTest, LiveRangeStartOrder) {
  auto module = CreateNewVerifiedModule();
  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32_, "param0"));

  // small: f32[] (4 bytes)
  auto small = builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32_, HloOpcode::kNegate, param0));

  // large: f32[100] (400 bytes).
  // large depends on small, enforcing topological order: small then large.
  auto large = builder.AddInstruction(
      HloInstruction::CreateBroadcast(f32vec100_, small, {}));

  // Return a tuple containing both to ensure they are both live/output.
  builder.AddInstruction(HloInstruction::CreateTuple({small, large}));
  module->AddEntryComputation(builder.Build());

  // Even though we use DependencyHloOrdering, we must set a valid schedule
  // for the module to pass verification/setup.
  HloSchedule schedule(module.get());
  schedule.set_sequence(
      module->entry_computation(),
      {param0, small, large, module->entry_computation()->root_instruction()});
  CHECK_OK(module->set_schedule(schedule));

  // Run with FAST_MERGE (inherits kLiveRangeStart buffer_order)
  {
    BufferAssigner::Options opts;
    opts.assignment_algorithm_for_computations_without_ordering =
        buffer_assignment::
            AssignmentAlgorithmForComputationsWithoutOrderingProto::FAST_MERGE;
    ASSERT_OK_AND_ASSIGN(
        auto assignment,
        BufferAssigner::Run(
            module.get(), std::make_unique<SequentialHloOrdering>(schedule),
            &BufferSizeBytes, &alias_info_,
            [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

    const BufferAllocation& alloc_small =
        GetAssignedOutputAllocation(*assignment, small);
    const BufferAllocation& alloc_large =
        GetAssignedOutputAllocation(*assignment, large);

    // Expect small assigned before large (lower index) because small starts
    // its live range earlier.
    EXPECT_LT(alloc_small.index(), alloc_large.index());
  }
}

// Verifies that FastMergeBufferAllocationsManagerForComputationsWithoutOrdering
// correctly tracks active allocations and prevents reuse when live ranges
// overlap.
TEST_F(BufferAssignmentTest, FastMergeManagerDirectTest) {
  auto module = CreateNewVerifiedModule();
  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32_, "param0"));
  auto small = builder.AddInstruction(
      HloInstruction::CreateUnary(r0f32_, HloOpcode::kNegate, param0));
  auto large = builder.AddInstruction(
      HloInstruction::CreateBroadcast(f32vec100_, small, {}));
  builder.AddInstruction(HloInstruction::CreateTuple({small, large}));
  module->AddEntryComputation(builder.Build());

  HloSchedule schedule(module.get());
  schedule.set_sequence(
      module->entry_computation(),
      {param0, small, large, module->entry_computation()->root_instruction()});
  CHECK_OK(module->set_schedule(schedule));

  BufferAssigner::Options opts;
  opts.assignment_algorithm_for_computations_without_ordering =
      buffer_assignment::
          AssignmentAlgorithmForComputationsWithoutOrderingProto::FAST_MERGE;

  BufferAssigner assigner(&alias_info_, std::move(opts));
  ASSERT_OK_AND_ASSIGN(
      auto assignment,
      assigner.CreateAssignment(
          module.get(), std::make_unique<SequentialHloOrdering>(schedule),
          &BufferSizeBytes, [](LogicalBuffer::Color) { return 1; }));

  auto manager = BufferAssigner::CreateFastMergeManagerForTest(assignment.get(),
                                                               &assigner);

  const HloBuffer& buffer_small =
      assignment->alias_analysis().GetBufferContainingValue(
          assignment->dataflow_analysis().GetUniqueValueAt(small, {}));
  const HloBuffer& buffer_large =
      assignment->alias_analysis().GetBufferContainingValue(
          assignment->dataflow_analysis().GetUniqueValueAt(large, {}));

  ASSERT_OK_AND_ASSIGN(auto large_color, buffer_large.color());
  BufferAllocation* alloc_large = assignment->NewEmptyAllocation(
      assignment->HloBufferSize(buffer_large), large_color);
  manager->RegisterNewAllocation(&buffer_large, alloc_large->index());

  ASSERT_OK_AND_ASSIGN(
      bool reused, manager->TryAssignToExistingAllocation(
                       &buffer_small, assignment->HloBufferSize(buffer_small)));
  EXPECT_FALSE(reused);
}

TEST(ComputeTotalAllocationBytesTest, NonMatchingColorAllocations) {
  BufferAssignmentProto proto;
  BufferAllocationProto* alloc1 = proto.add_buffer_allocations();
  alloc1->set_size(10);
  alloc1->set_color(1);
  BufferAllocationProto* alloc2 = proto.add_buffer_allocations();
  alloc2->set_size(20);
  alloc2->set_color(2);
  EXPECT_EQ(ComputeTotalAllocationBytes(proto, /*memory_color=*/0), 0);
}

TEST(ComputeTotalAllocationBytesTest, OnlyMatchingColorAllocations) {
  BufferAssignmentProto proto;
  BufferAllocationProto* alloc1 = proto.add_buffer_allocations();
  alloc1->set_size(10);
  alloc1->set_color(0);
  BufferAllocationProto* alloc2 = proto.add_buffer_allocations();
  alloc2->set_size(20);
  alloc2->set_color(0);
  EXPECT_EQ(ComputeTotalAllocationBytes(proto, /*memory_color=*/0), 30);
}

TEST(ComputeTotalAllocationBytesTest, ThreadLocalAllocationsAreExcluded) {
  BufferAssignmentProto proto;
  BufferAllocationProto* alloc1 = proto.add_buffer_allocations();
  alloc1->set_size(10);
  alloc1->set_color(0);
  BufferAllocationProto* alloc2 = proto.add_buffer_allocations();
  alloc2->set_size(20);
  alloc2->set_color(0);
  alloc2->set_is_thread_local(true);
  EXPECT_EQ(ComputeTotalAllocationBytes(proto, /*memory_color=*/0), 10);
}

TEST_F(BufferAssignmentTest, ScanComputation) {
  auto module = CreateNewVerifiedModule();

  auto scan_builder = HloComputation::Builder("scan_add");
  auto scan_param0 = scan_builder.AddInstruction(
      HloInstruction::CreateParameter(0, r0f32_, "x"));
  auto scan_param1 = scan_builder.AddInstruction(
      HloInstruction::CreateParameter(1, r0f32_, "y"));
  auto add = scan_builder.AddInstruction(HloInstruction::CreateBinary(
      r0f32_, HloOpcode::kAdd, scan_param0, scan_param1));
  scan_builder.AddInstruction(HloInstruction::CreateTuple({add, add}));
  auto scan_computation = module->AddEmbeddedComputation(scan_builder.Build());

  auto builder = HloComputation::Builder(TestName());
  auto input = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec100_, "input"));
  auto init = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
  Shape tuple_shape = ShapeUtil::MakeTupleShape({f32vec100_, r0f32_});
  auto scan = builder.AddInstruction(HloInstruction::CreateScan(
      tuple_shape, {input}, {init}, scan_computation, /*scan_dimension=*/0,
      /*is_reverse=*/false));
  module->AddEntryComputation(builder.Build());

  const std::vector<const HloInstruction*> level0 = GetInstructions(scan);
  const std::vector<const HloInstruction*> level1 =
      GetInstructions(scan_computation->root_instruction());

  auto buffers = RunBufferAssignment(module.get());

  EXPECT_TRUE(BuffersDistinct(level0, level1, *buffers))
      << "Reuse between main kernel and embedded scan.";
}

TEST_F(BufferAssignmentTest, FastMergeFallbackWithZeroMemoryLimit) {
  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec4_, "param"));
  builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec4_, HloOpcode::kAdd, param, param));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.buffer_assignment_algorithm =
      buffer_assignment::BufferAssignmentAlgorithmProto::FAST_MERGE;
  opts.enable_fallback = true;
  opts.fallback_algorithm =
      buffer_assignment::BufferAssignmentAlgorithmProto::FAST_SPLIT;
  opts.color_memory_limit = [](LogicalBuffer::Color) -> int64_t { return 0; };

  ASSERT_OK_AND_ASSIGN(
      auto assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));
  EXPECT_NE(assignment, nullptr);
}

TEST_F(BufferAssignmentTest, FastMergeFallbackWithLowMemoryLimit) {
  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec4_, "param"));
  builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec4_, HloOpcode::kAdd, param, param));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.buffer_assignment_algorithm =
      buffer_assignment::BufferAssignmentAlgorithmProto::FAST_MERGE;
  opts.enable_fallback = true;
  opts.fallback_algorithm =
      buffer_assignment::BufferAssignmentAlgorithmProto::FAST_SPLIT;
  // 100 bytes memory limit is less than 1.5GiB safety margin, so adjusted
  // memory limit is 0.
  opts.color_memory_limit = [](LogicalBuffer::Color) -> int64_t { return 100; };

  ASSERT_OK_AND_ASSIGN(
      auto assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));
  EXPECT_NE(assignment, nullptr);
}

TEST_F(BufferAssignmentTest, MultiPage) {
  Shape f32vec100_ = ShapeUtil::MakeShape(F32, {100});
  Shape f32vec200_ = ShapeUtil::MakeShape(F32, {200});
  Shape f32vec300_ = ShapeUtil::MakeShape(F32, {300});
  Shape f32vec400_ = ShapeUtil::MakeShape(F32, {400});
  Shape f32vec500_ = ShapeUtil::MakeShape(F32, {500});
  Shape f32vec600_ = ShapeUtil::MakeShape(F32, {600});

  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec100_, "p"));
  auto a = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100_, HloOpcode::kNegate, param0));
  auto b = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100_, HloOpcode::kExp, param0));
  auto c = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100_, HloOpcode::kSign, param0));

  // Add extra instructions with different shapes to increase buffer diversity
  auto const200 = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR1<float>(std::vector<float>(200, 1.0f))));
  auto d = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec200_, HloOpcode::kNegate, const200));

  auto const300 = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR1<float>(std::vector<float>(300, 2.0f))));
  auto e_inst = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec300_, HloOpcode::kFloor, const300));

  auto const400 = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR1<float>(std::vector<float>(400, 3.0f))));
  auto f_inst = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec400_, HloOpcode::kCeil, const400));

  auto const500 = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR1<float>(std::vector<float>(500, 4.0f))));
  auto g = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec500_, HloOpcode::kAbs, const500));

  auto const600 = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR1<float>(std::vector<float>(600, 5.0f))));
  auto h = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec600_, HloOpcode::kSign, const600));

  auto sum1 = builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec100_, HloOpcode::kAdd, a, b));
  auto sum2 = builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec100_, HloOpcode::kAdd, sum1, c));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());
  module->mutable_config().set_page_size_kib(3);

  HloSchedule schedule(module.get());
  schedule.set_sequence(
      computation, {param0, a, b, c, const200, d, const300, e_inst, const400,
                    f_inst, const500, g, const600, h, sum1, sum2});
  CHECK_OK(module->set_schedule(std::move(schedule)));

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.colorer = BufferAssigner::DefaultColorer();

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  std::vector<std::pair<int64_t, int64_t>> pages_and_sizes;
  for (const BufferAllocation& alloc : buffers->Allocations()) {
    if (!alloc.is_entry_computation_parameter() && !alloc.maybe_live_out() &&
        !alloc.is_constant()) {
      LOG(INFO) << "alloc: " << alloc.ToString()
                << " page: " << alloc.page_id();
      pages_and_sizes.push_back({alloc.page_id(), alloc.size()});
    };
  }

  EXPECT_EQ(pages_and_sizes.size(), 2);
  EXPECT_THAT(pages_and_sizes,
              UnorderedElementsAre(Pair(0, 2800), Pair(1, 400)));
}

TEST_F(BufferAssignmentTest, MultiPageSkipsNonDefaultColors) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule MultiPageSkipsNonDefaultColors, is_scheduled=true

ENTRY main {
  p0 = f32[150]{0:S(0)} parameter(0)
  p1 = f32[400]{0:S(0)} parameter(1)
  hbm_a = f32[150]{0:S(0)} negate(p0)
  hbm_b = f32[150]{0:S(0)} exponential(p0)
  vmem_big = f32[400]{0:S(1)} negate(p1)
  vmem_first = f32[150]{0:S(1)} copy(hbm_a)
  vmem_second = f32[150]{0:S(1)} copy(hbm_b)
  vmem_sum = f32[150]{0:S(1)} add(vmem_first, vmem_second)
  vmem_big_slice = f32[150]{0:S(1)} slice(vmem_big), slice={[0:150]}
  vmem_out = f32[150]{0:S(1)} add(vmem_sum, vmem_big_slice)
  vmem_small = f32[4]{0:S(1)} slice(vmem_out), slice={[0:4]}
  ROOT out = f32[4]{0:S(0)} copy(vmem_small)
}
)hlo";

  // 1 KiB pages: `hbm_a` and `hbm_b` (600B each, live together) split
  // across two Color(0) pages, while `vmem_big` (1600B > 1024B) is in
  // Color(1) and must neither fail the page size check nor drop custom
  // buffer ordering.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  module->mutable_config().set_page_size_kib(1);

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.colorer = BufferAssigner::DefaultColorer();
  opts.heap_buffer_interval_compare =
      [](const GlobalDecreasingSizeBestFitHeap<HloValue>::BufferInterval& lhs,
         const GlobalDecreasingSizeBestFitHeap<HloValue>::BufferInterval& rhs) {
        const bool lhs_pri =
            lhs.buffer->defining_instruction()->name() == "vmem_second";
        const bool rhs_pri =
            rhs.buffer->defining_instruction()->name() == "vmem_second";
        if (lhs_pri != rhs_pri) {
          return lhs_pri > rhs_pri;
        }
        return lhs.buffer->id() < rhs.buffer->id();
      };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  std::vector<std::pair<int64_t, int64_t>> color0_pages;
  std::vector<std::pair<int64_t, int64_t>> color1_pages;
  for (const BufferAllocation& alloc : assignment->Allocations()) {
    if (!alloc.IsPreallocatedTempBuffer()) {
      continue;
    }
    if (alloc.color() == BufferAssignment::kPagingColor) {
      color0_pages.push_back({alloc.page_id(), alloc.size()});
    } else if (alloc.color() == LogicalBuffer::Color(1)) {
      color1_pages.push_back({alloc.page_id(), alloc.size()});
    }
  }
  EXPECT_THAT(color0_pages, UnorderedElementsAre(Pair(0, 600), Pair(1, 600)));
  EXPECT_THAT(color1_pages, UnorderedElementsAre(Pair(0, 2800)));

  ASSERT_OK_AND_ASSIGN(
      BufferAllocation::Slice vmem_second_slice,
      assignment->GetUniqueTopLevelSlice(
          module->entry_computation()->GetInstructionWithName("vmem_second")));
  EXPECT_EQ(vmem_second_slice.offset(), 0);
}

TEST_F(BufferAssignmentTest, MultiPageCombineTempAllocationsRespectsPageSize) {
  Shape f32vec700 = ShapeUtil::MakeShape(F32, {700});  // 2800 bytes
  Shape f32vec100 = ShapeUtil::MakeShape(F32, {100});  // 400 bytes
  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec700, "p0"));
  auto param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32vec100, "p1"));
  auto a = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec700, HloOpcode::kNegate, param0));
  auto b = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100, HloOpcode::kExp, param1));
  // `a` (2800 bytes, page 0) and `b` (400 bytes, page 1) live concurrently and
  // cannot fit in a single 3 KiB (3072 byte) page. `tup` (16 bytes, default
  // page_id=0) does not fit in page 0 (2800 + 16 > 3072 when aligned to 512),
  // so CombineTempAllocations packs `tup` into page 1 at disjoint offset 512
  // (total size 528 <= 3072) without allocating a third page.
  auto tup = builder.AddInstruction(HloInstruction::CreateTuple({a, b}));
  auto gte0 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(f32vec700, tup, 0));
  auto gte1 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(f32vec100, tup, 1));
  auto slice0 = builder.AddInstruction(
      HloInstruction::CreateSlice(f32vec4_, gte0, {0}, {4}, {1}));
  auto slice1 = builder.AddInstruction(
      HloInstruction::CreateSlice(f32vec4_, gte1, {0}, {4}, {1}));
  auto out = builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec4_, HloOpcode::kAdd, slice0, slice1));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());
  module->mutable_config().set_page_size_kib(3);  // 3072 bytes

  HloSchedule schedule(module.get());
  schedule.set_sequence(computation, {param0, param1, a, b, tup, gte0, gte1,
                                      slice0, slice1, out});
  CHECK_OK(module->set_schedule(std::move(schedule)));

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.colorer = BufferAssigner::DefaultColorer();

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 512; }, std::move(opts)));

  std::vector<std::pair<int64_t, int64_t>> pages_and_sizes;
  for (const BufferAllocation& alloc : buffers->Allocations()) {
    if (alloc.IsPreallocatedTempBuffer()) {
      EXPECT_LE(alloc.size(), 3 * 1024);
      pages_and_sizes.push_back({alloc.page_id(), alloc.size()});
    }
  }
  EXPECT_THAT(pages_and_sizes,
              UnorderedElementsAre(Pair(0, 2800), Pair(1, 528)));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice tup_slice,
                       buffers->GetUniqueTopLevelSlice(tup));
  EXPECT_EQ(tup_slice.allocation()->page_id(), 1);
  EXPECT_EQ(tup_slice.offset(), 512);
}

TEST_F(BufferAssignmentTest,
       MultiPageCombineTempAllocationsSplitsWhenNoExistingPageFits) {
  Shape f32vec700 = ShapeUtil::MakeShape(F32, {700});  // 2800 bytes
  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec700, "p"));
  auto a = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec700, HloOpcode::kNegate, param0));
  // Only page 0 (2800 bytes) exists from the heap simulator. With alignment=512
  // and page_size=3072, `tup` (16 bytes) cannot fit in page 0 (3072 + 16 >
  // 3072), so it is assigned a new page_id (1).
  auto tup = builder.AddInstruction(HloInstruction::CreateTuple({a, param0}));
  auto gte = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(f32vec700, tup, 0));
  auto out = builder.AddInstruction(
      HloInstruction::CreateSlice(f32vec4_, gte, {0}, {4}, {1}));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());
  module->mutable_config().set_page_size_kib(3);  // 3072 bytes

  HloSchedule schedule(module.get());
  schedule.set_sequence(computation, {param0, a, tup, gte, out});
  CHECK_OK(module->set_schedule(std::move(schedule)));

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.colorer = BufferAssigner::DefaultColorer();

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 512; }, std::move(opts)));

  std::vector<std::pair<int64_t, int64_t>> pages_and_sizes;
  for (const BufferAllocation& alloc : buffers->Allocations()) {
    if (alloc.IsPreallocatedTempBuffer()) {
      EXPECT_LE(alloc.size(), 3 * 1024);
      pages_and_sizes.push_back({alloc.page_id(), alloc.size()});
    }
  }
  EXPECT_THAT(pages_and_sizes,
              UnorderedElementsAre(Pair(0, 2800), Pair(1, 16)));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice tup_slice,
                       buffers->GetUniqueTopLevelSlice(tup));
  EXPECT_EQ(tup_slice.allocation()->page_id(), 1);
  EXPECT_EQ(tup_slice.offset(), 0);
}

TEST_F(BufferAssignmentTest,
       MultiPageCombineTempAllocationsAssignsUniquePageIdForFixedOffset) {
  Shape f32vec700 = ShapeUtil::MakeShape(F32, {700});  // 2800 bytes
  Shape f32vec100 = ShapeUtil::MakeShape(F32, {100});  // 400 bytes
  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec700, "p0"));
  auto param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32vec100, "p1"));
  auto a = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec700, HloOpcode::kNegate, param0));
  auto b = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec100, HloOpcode::kExp, param1));
  auto slice0 = builder.AddInstruction(
      HloInstruction::CreateSlice(f32vec4_, a, {0}, {4}, {1}));
  auto slice1 = builder.AddInstruction(
      HloInstruction::CreateSlice(f32vec4_, b, {0}, {4}, {1}));
  auto out = builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec4_, HloOpcode::kAdd, slice0, slice1));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());
  module->mutable_config().set_page_size_kib(3);  // 3072 bytes

  HloSchedule schedule(module.get());
  schedule.set_sequence(computation,
                        {param0, param1, a, b, slice0, slice1, out});
  CHECK_OK(module->set_schedule(std::move(schedule)));

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.colorer = BufferAssigner::DefaultColorer();
  // `b` requires fixed offset 512, so it bypasses the heap simulator with
  // default page_id 0 and must not keep page_id 0 alongside `a`.
  opts.fixed_offset = [b](const HloAliasAnalysis&, const HloInstruction* inst,
                          const ShapeIndex& index) -> std::optional<int64_t> {
    if (inst == b && index.empty()) {
      return 512;
    }
    return std::nullopt;
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 512; }, std::move(opts)));

  std::vector<std::pair<int64_t, int64_t>> pages_and_sizes;
  for (const BufferAllocation& alloc : buffers->Allocations()) {
    if (alloc.IsPreallocatedTempBuffer()) {
      EXPECT_LE(alloc.size(), 3 * 1024);
      pages_and_sizes.push_back({alloc.page_id(), alloc.size()});
    }
  }
  EXPECT_THAT(pages_and_sizes,
              UnorderedElementsAre(Pair(0, 2800), Pair(1, 912)));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice b_slice,
                       buffers->GetUniqueTopLevelSlice(b));
  EXPECT_EQ(b_slice.allocation()->page_id(), 1);
  EXPECT_EQ(b_slice.offset(), 512);
}

// Returns the sorted [start_page, end_page) ranges of all preallocated temp
// allocations in `buffers`.
std::vector<std::pair<int64_t, int64_t>> CollectTempPageRanges(
    const BufferAssignment& buffers) {
  std::vector<std::pair<int64_t, int64_t>> ranges;
  for (const BufferAllocation& alloc : buffers.Allocations()) {
    if (alloc.IsPreallocatedTempBuffer()) {
      ranges.push_back({alloc.page_id(),
                        alloc.page_id() + buffers.AllocationNumPages(alloc)});
    }
  }
  absl::c_sort(ranges);
  return ranges;
}

// A temp buffer larger than the page size gets its own run of consecutive
// pages after the single pages, and unpaged temp allocations (such as tuples)
// that overflow page 0 pack into fresh pages after the multi page range.
TEST_F(BufferAssignmentTest, MultiPageBufferLargerThanPage) {
  constexpr absl::string_view kHloText = R"(
HloModule test, is_scheduled=true

ENTRY main {
  input = f32[600] parameter(0)
  large_temp = f32[600] negate(input)
  small_temp_0 = f32[255] slice(large_temp), slice={[0:255]}
  small_temp_1 = f32[255] negate(small_temp_0)
  tuple_0 = (f32[255], f32[255]) tuple(small_temp_1, small_temp_1)
  tuple_1 = (f32[600], f32[255]) tuple(input, small_temp_1)
  ROOT root_slice = f32[1] slice(small_temp_1), slice={[0:1]}
}
)";
  constexpr int64_t kPageSizeBytes = 1024;
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));
  module->mutable_config().set_page_size_kib(kPageSizeBytes / 1024);
  std::unique_ptr<BufferAssignment> buffers =
      RunBufferAssignmentWithSequentialOrdering(module.get());

  // small_temp_0 and small_temp_1 fill page 0 (1020 B), large_temp (2400 B)
  // spans pages [1, 4), and both 16 B tuple tables pack into page 4.
  EXPECT_THAT(CollectTempPageRanges(*buffers),
              ElementsAre(Pair(0, 1), Pair(1, 4), Pair(4, 5)));
  EXPECT_EQ(buffers->AllocationNumPages(BufferAllocation(0, 0, 0)), 1);
  EXPECT_EQ(buffers->AllocationNumPages(BufferAllocation(0, kPageSizeBytes, 0)),
            1);
  EXPECT_EQ(
      buffers->AllocationNumPages(BufferAllocation(0, kPageSizeBytes + 1, 0)),
      2);
  EXPECT_EQ(buffers->AllocationNumPages(
                BufferAllocation(0, kPageSizeBytes + 1, /*color=*/1)),
            1);
}

// Verifies CombineTempAllocations edge cases under paging:
// 1. Without single page heap allocations, unpaged tuples do not join a multi
//    page allocation on page 0.
// 2. Alignment rounding pushes a near full single page allocation over
//    page_size and moves the tuple to a fresh page.
// 3. An unpaged multi page tuple moves past taken pages without overlap.
TEST_F(BufferAssignmentTest, MultiPageBufferCombiningAndAlignmentEdgeCases) {
  constexpr int64_t kPageSizeBytes = 1024;
  auto run_and_collect = [&](absl::string_view hlo_text, int64_t alignment = 1)
      -> absl::StatusOr<std::vector<std::pair<int64_t, int64_t>>> {
    auto module = ParseAndReturnVerifiedModule(hlo_text);
    if (!module.ok()) {
      return module.status();
    }
    (*module)->mutable_config().set_page_size_kib(kPageSizeBytes / 1024);
    std::unique_ptr<BufferAssignment> buffers =
        RunBufferAssignmentWithSequentialOrdering(module->get(), alignment);
    return CollectTempPageRanges(*buffers);
  };

  // Case 1: Only a multi page temp buffer (large_temp) and a tuple table.
  EXPECT_THAT(run_and_collect(R"(
HloModule no_single_page, is_scheduled=true

ENTRY main {
  input = f32[600] parameter(0)
  large_temp = f32[600] negate(input)
  tuple_0 = (f32[600], f32[600]) tuple(large_temp, input)
  ROOT root_slice = f32[1] slice(large_temp), slice={[0:1]}
}
)"),
              absl_testing::IsOkAndHolds(ElementsAre(Pair(0, 3), Pair(3, 4))));

  // Case 2: Alignment rounding (512 B) pushes 516 B to 1024 B, so adding a
  // 16 B tuple exceeds 1024 B and moves the tuple to page 1.
  EXPECT_THAT(run_and_collect(R"(
HloModule align_overflow, is_scheduled=true

ENTRY main {
  input = f32[129] parameter(0)
  small_temp = f32[129] negate(input)
  tuple_0 = (f32[129], f32[129]) tuple(small_temp, input)
  ROOT root_slice = f32[1] slice(small_temp), slice={[0:1]}
}
)",
                              /*alignment=*/512),
              absl_testing::IsOkAndHolds(ElementsAre(Pair(0, 1), Pair(1, 2))));

  // Case 3: A large unpaged tuple (> 1 page: 129 elements * 8 B = 1032 B)
  // collides with small_temp on page 0 and moves immediately to [1, 3) without
  // leaving an empty page hole.
  const std::string huge_tuple_hlo = absl::StrCat(
      "HloModule huge_tuple, is_scheduled=true\nENTRY main {\n"
      "  input = f32[10] parameter(0)\n"
      "  small_temp = f32[10] negate(input)\n"
      "  large_tuple = (",
      absl::StrJoin(std::vector<absl::string_view>(129, "f32[10]"), ", "),
      ") tuple(",
      absl::StrJoin(std::vector<absl::string_view>(129, "small_temp"), ", "),
      ")\n"
      "  ROOT root_slice = f32[1] slice(small_temp), slice={[0:1]}\n"
      "}\n");
  EXPECT_THAT(run_and_collect(huge_tuple_hlo),
              absl_testing::IsOkAndHolds(ElementsAre(Pair(0, 1), Pair(1, 3))));

  // Case 4: Three concurrent multi page heaps (3, 2, and 2 pages) get
  // contiguous non overlapping page ranges without holes.
  EXPECT_THAT(run_and_collect(R"(
HloModule three_multi_page, is_scheduled=true

ENTRY main {
  input = f32[600] parameter(0)
  a = f32[600] negate(input)
  b = f32[400] slice(input), slice={[0:400]}
  c = f32[400] negate(b)
  a_slice = f32[1] slice(a), slice={[0:1]}
  b_slice = f32[1] slice(b), slice={[0:1]}
  c_slice = f32[1] slice(c), slice={[0:1]}
  ab = f32[1] add(a_slice, b_slice)
  ROOT out = f32[1] add(ab, c_slice)
}
)"),
              absl_testing::IsOkAndHolds(
                  ElementsAre(Pair(0, 1), Pair(1, 4), Pair(4, 6), Pair(6, 8))));

  // Case 5: Under FAST_MERGE (which preserves live range start order for
  // unpaged tuples), CombineTempAllocations orders unpaged kPagingColor
  // allocations largest first so (400, 400, 600, 600) packs into 2 pages.
  auto tuple_of = [](int count, absl::string_view type,
                     absl::string_view elem) {
    return absl::StrCat(
        "(", absl::StrJoin(std::vector<absl::string_view>(count, type), ", "),
        ") tuple(",
        absl::StrJoin(std::vector<absl::string_view>(count, elem), ", "), ")");
  };
  const std::string unpaged_size_sort_hlo = absl::StrCat(
      "HloModule unpaged_size_sort, is_scheduled=true\nENTRY main {\n"
      "  p = f32[10] parameter(0)\n"
      "  t0 = ",
      tuple_of(50, "f32[10]", "p"), "\n  t1 = ", tuple_of(50, "f32[10]", "p"),
      "\n  t2 = ", tuple_of(75, "f32[10]", "p"),
      "\n  t3 = ", tuple_of(75, "f32[10]", "p"),
      "\n"
      "  g0 = f32[10] get-tuple-element(t0), index=0\n"
      "  g1 = f32[10] get-tuple-element(t1), index=0\n"
      "  g2 = f32[10] get-tuple-element(t2), index=0\n"
      "  g3 = f32[10] get-tuple-element(t3), index=0\n"
      "  ROOT r = (f32[10], f32[10], f32[10], f32[10]) tuple(g0, g1, g2, g3)\n"
      "}\n");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> unpaged_module,
                       ParseAndReturnVerifiedModule(unpaged_size_sort_hlo));
  unpaged_module->mutable_config().set_page_size_kib(kPageSizeBytes / 1024);
  BufferAssigner::Options fast_opts;
  fast_opts.allocate_buffers_for_constants = true;
  fast_opts.colorer = BufferAssigner::DefaultColorer();
  fast_opts.assignment_algorithm_for_computations_without_ordering =
      buffer_assignment::
          AssignmentAlgorithmForComputationsWithoutOrderingProto::FAST_MERGE;
  fast_opts.supports_fast_buffer_assignment = [](LogicalBuffer::Color) {
    return true;
  };
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> unpaged_buffers,
      BufferAssigner::Run(
          unpaged_module.get(),
          std::make_unique<SequentialHloOrdering>(unpaged_module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(fast_opts)));
  EXPECT_THAT(CollectTempPageRanges(*unpaged_buffers),
              ElementsAre(Pair(0, 1), Pair(1, 2)));
}

TEST_F(BufferAssignmentTest,
       MultiPageCombineTempAllocationsPreservesNonPagingFixedZeroOffsetFirst) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule MultiPageCombineTempAllocationsPreservesNonPagingFixedZeroOffsetFirst, is_scheduled=true

ENTRY main {
  p0 = f32[150]{0:S(0)} parameter(0)
  sflag_heap = f32[32]{0:S(8)} custom-call(p0), custom_call_target="HeapTemp"
  sflag_fixed = f32[16]{0:S(8)} custom-call(p0), custom_call_target="FixedZero"
  hbm_heap = f32[32]{0:S(0)} custom-call(p0), custom_call_target="HbmHeapTemp"
  hbm_fixed = f32[16]{0:S(0)} custom-call(p0), custom_call_target="HbmFixedZero"
  use_heap = f32[32]{0:S(8)} negate(sflag_heap)
  use_heap_slice = f32[16]{0:S(8)} slice(use_heap), slice={[0:16]}
  use_fixed = f32[16]{0:S(8)} negate(sflag_fixed)
  out_s8 = f32[16]{0:S(8)} add(use_heap_slice, use_fixed)
  use_hbm_heap = f32[32]{0:S(0)} negate(hbm_heap)
  use_hbm_heap_slice = f32[16]{0:S(0)} slice(use_hbm_heap), slice={[0:16]}
  use_hbm_fixed = f32[16]{0:S(0)} negate(hbm_fixed)
  out_s0 = f32[16]{0:S(0)} add(use_hbm_heap_slice, use_hbm_fixed)
  out_s8_copy = f32[16]{0:S(0)} copy(out_s8)
  ROOT out = f32[16]{0:S(0)} add(out_s8_copy, out_s0)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  module->mutable_config().set_page_size_kib(1);

  const HloInstruction* sflag_fixed =
      module->entry_computation()->GetInstructionWithName("sflag_fixed");
  const HloInstruction* sflag_heap =
      module->entry_computation()->GetInstructionWithName("sflag_heap");
  const HloInstruction* hbm_fixed =
      module->entry_computation()->GetInstructionWithName("hbm_fixed");
  const HloInstruction* hbm_heap =
      module->entry_computation()->GetInstructionWithName("hbm_heap");

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.colorer = BufferAssigner::DefaultColorer();
  opts.fixed_offset = [sflag_fixed, hbm_fixed](
                          const HloAliasAnalysis&, const HloInstruction* inst,
                          const ShapeIndex& index) -> std::optional<int64_t> {
    if ((inst == sflag_fixed || inst == hbm_fixed) && index.empty()) {
      return 0;
    }
    return std::nullopt;
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice fixed_slice,
                       buffers->GetUniqueTopLevelSlice(sflag_fixed));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice heap_slice,
                       buffers->GetUniqueTopLevelSlice(sflag_heap));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice hbm_fixed_slice,
                       buffers->GetUniqueTopLevelSlice(hbm_fixed));
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice hbm_heap_slice,
                       buffers->GetUniqueTopLevelSlice(hbm_heap));

  EXPECT_EQ(fixed_slice.offset(), 0);
  EXPECT_EQ(heap_slice.index(), fixed_slice.index());
  EXPECT_GE(heap_slice.offset(), fixed_slice.size());
  EXPECT_EQ(hbm_fixed_slice.offset(), 0);
  EXPECT_EQ(hbm_fixed_slice.allocation()->page_id(), 0);
  EXPECT_EQ(hbm_heap_slice.index(), hbm_fixed_slice.index());
  EXPECT_GE(hbm_heap_slice.offset(), hbm_fixed_slice.size());
}

// Verifies that BufferAssignment builds successfully when using a dependency
// ordering, which triggers
// DefaultBufferAllocationsManagerForComputationsWithoutOrdering.
TEST_F(BufferAssignmentTest,
       BufferAssignmentBuildsSuccessfullyWithDependencyOrdering) {
  HloComputation::Builder builder(TestName());
  HloInstruction* param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec4_, "param"));
  HloInstruction* add = builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec4_, HloOpcode::kAdd, param, param));
  std::unique_ptr<VerifiedHloModule> module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));
  EXPECT_NE(assignment, nullptr);
  EXPECT_TRUE(assignment->HasTopLevelAllocation(param));
  EXPECT_TRUE(assignment->HasTopLevelAllocation(add));
}

void BM_FastMergeManagerStress(::testing::benchmark::State& state) {
  // 1. Module Setup: Generate a chain of unary HLO instructions to establish
  // realistic live ranges.
  const int64_t num_buffers = state.range(0);
  HloModuleConfig config;
  config.set_debug_options(GetDebugOptionsFromFlags());
  HloModule module("BM_FastMergeManagerStress", config);
  auto builder = HloComputation::Builder("entry");

  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {}), "p"));
  std::vector<HloInstruction*> insts;
  insts.reserve(num_buffers);
  insts.push_back(param0);

  for (int64_t i = 1; i < num_buffers; ++i) {
    insts.push_back(builder.AddInstruction(HloInstruction::CreateUnary(
        ShapeUtil::MakeShape(F32, {i}), HloOpcode::kNegate, insts.back())));
  }
  HloComputation* entry = module.AddEntryComputation(builder.Build());

  HloSchedule schedule(&module);
  schedule.set_sequence(entry, insts);
  CHECK_OK(module.set_schedule(schedule));

  AliasInfo alias_info;
  BufferAssigner::Options opts;
  opts.assignment_algorithm_for_computations_without_ordering =
      buffer_assignment::
          AssignmentAlgorithmForComputationsWithoutOrderingProto::FAST_MERGE;
  opts.buffer_assignment_algorithm =
      buffer_assignment::BufferAssignmentAlgorithmProto::FAST_MERGE;
  BufferAssigner assigner(&alias_info, std::move(opts));

  // 2. Precomputation: Perform alias analysis, HloLiveRange construction, and
  // buffer collection once outside the benchmark loop to eliminate graph setup
  // overhead.
  ASSERT_OK_AND_ASSIGN(
      auto base_assignment,
      assigner.CreateAssignment(
          &module, std::make_unique<SequentialHloOrdering>(schedule),
          &BufferSizeBytes, [](LogicalBuffer::Color) { return 1; }));

  std::vector<const HloBuffer*> buffers;
  buffers.reserve(num_buffers);
  for (HloInstruction* inst : insts) {
    buffers.push_back(
        &base_assignment->alias_analysis().GetBufferContainingValue(
            base_assignment->dataflow_analysis().GetUniqueValueAt(inst, {})));
  }

  std::mt19937 generator;
  std::bernoulli_distribution reuse_dist(0.5);

  for (auto s : state) {
    // 3. Benchmark Loop: Measure the exact sweep-line pooling and reuse
    // performance.
    base_assignment->ClearAllocations();
    auto manager = BufferAssigner::CreateFastMergeManagerForTest(
        base_assignment.get(), &assigner);

    for (int64_t i = 0; i < num_buffers; ++i) {
      const HloBuffer* buffer = buffers[i];
      ASSERT_OK_AND_ASSIGN(auto color, buffer->color());
      if (i == 0 || !reuse_dist(generator)) {
        BufferAllocation* alloc = base_assignment->NewEmptyAllocation(
            base_assignment->HloBufferSize(*buffer), color);
        manager->RegisterNewAllocation(buffer, alloc->index());
      } else {
        auto status_or = manager->TryAssignToExistingAllocation(
            buffer, base_assignment->HloBufferSize(*buffer));
        if (!status_or.ok() || !status_or.value()) {
          BufferAllocation* alloc = base_assignment->NewEmptyAllocation(
              base_assignment->HloBufferSize(*buffer), color);
          manager->RegisterNewAllocation(buffer, alloc->index());
        }
      }
    }
  }
}

BENCHMARK(BM_FastMergeManagerStress)->Range(1'000, 10'000'000);

void BM_MaybeAssignBufferStress(::testing::benchmark::State& state) {
  const int64_t num_buffers = state.range(0);
  HloModuleConfig config;
  config.set_debug_options(GetDebugOptionsFromFlags());
  HloModule module("BM_MaybeAssignBufferStress", config);
  auto builder = HloComputation::Builder("entry");

  Shape shape = ShapeUtil::MakeShape(F32, {16});
  auto param0 =
      builder.AddInstruction(HloInstruction::CreateParameter(0, shape, "p"));
  std::vector<HloInstruction*> insts;
  insts.reserve(num_buffers);
  insts.push_back(param0);

  std::vector<HloInstruction*> root_elements;
  for (int64_t i = 1; i < num_buffers; ++i) {
    HloOpcode opcode = (i % 4 == 0) ? HloOpcode::kCopy : HloOpcode::kNegate;
    HloInstruction* inst = builder.AddInstruction(
        HloInstruction::CreateUnary(shape, opcode, insts.back()));
    insts.push_back(inst);
    if (i % 64 == 0) {
      root_elements.push_back(inst);
    }
  }
  if (root_elements.empty()) {
    root_elements.push_back(insts.back());
  }
  HloInstruction* root =
      builder.AddInstruction(HloInstruction::CreateTuple(root_elements));
  insts.push_back(root);
  HloComputation* entry = module.AddEntryComputation(builder.Build());

  HloSchedule schedule(&module);
  schedule.set_sequence(entry, insts);
  CHECK_OK(module.set_schedule(schedule));

  AliasInfo alias_info;
  BufferAssigner::Options opts;
  opts.assignment_algorithm_for_computations_without_ordering =
      buffer_assignment::
          AssignmentAlgorithmForComputationsWithoutOrderingProto::FAST_MERGE;
  opts.buffer_assignment_algorithm =
      buffer_assignment::BufferAssignmentAlgorithmProto::FAST_MERGE;
  opts.color_memory_limit = [](LogicalBuffer::Color) -> int64_t {
    return int64_t{1} << 40;
  };
  opts.must_not_live_out = [](const HloAliasAnalysis&,
                              const HloInstruction* instr, const ShapeIndex&) {
    return instr->opcode() == HloOpcode::kNegate &&
           (instr->unique_id() % 5 == 0);
  };
  BufferAssigner assigner(&alias_info, std::move(opts));

  ASSERT_OK_AND_ASSIGN(
      auto base_assignment,
      assigner.CreateAssignment(
          &module, std::make_unique<SequentialHloOrdering>(schedule),
          &BufferSizeBytes, [](LogicalBuffer::Color) { return 1; }));

  std::vector<const HloBuffer*> buffers;
  buffers.reserve(num_buffers);
  for (int64_t i = 0; i < num_buffers; ++i) {
    buffers.push_back(
        &base_assignment->alias_analysis().GetBufferContainingValue(
            base_assignment->dataflow_analysis().GetUniqueValueAt(insts[i],
                                                                  {})));
  }

  constexpr int kWindowSize = 8;
  constexpr int kMaxAssignedPerAlloc = 32;

  for (auto s : state) {
    base_assignment->ClearAllocations();
    std::vector<BufferAllocation::Index> active_allocs;
    active_allocs.reserve(kWindowSize);
    for (int k = 0; k < kWindowSize; ++k) {
      BufferAllocation* alloc = base_assignment->NewEmptyAllocation(
          (k % 2 == 0) ? 64 : 128, LogicalBuffer::Color(0));
      if (k < kWindowSize / 2) {
        alloc->set_maybe_live_out(true);
      }
      active_allocs.push_back(alloc->index());
    }

    int replace_idx = 0;
    for (int64_t i = 0; i < num_buffers; ++i) {
      const HloBuffer* buffer = buffers[i];
      bool assigned = false;
      for (int k = 0; k < kWindowSize; ++k) {
        BufferAllocation::Index idx = active_allocs[(i + k) % kWindowSize];
        BufferAllocation* alloc = base_assignment->GetMutableAllocation(idx);
        auto status_or =
            assigner.MaybeAssignBuffer(alloc, *buffer, base_assignment.get());
        if (status_or.ok() && status_or.value()) {
          assigned = true;
          if (base_assignment->assigned_buffers(*alloc).size() >=
              kMaxAssignedPerAlloc) {
            BufferAllocation* new_alloc = base_assignment->NewEmptyAllocation(
                ((i + k) % 2 == 0) ? 64 : 128, LogicalBuffer::Color(0));
            if (((i + k) % kWindowSize) < kWindowSize / 2) {
              new_alloc->set_maybe_live_out(true);
            }
            active_allocs[(i + k) % kWindowSize] = new_alloc->index();
          }
          break;
        }
      }
      if (!assigned) {
        BufferAllocation* new_alloc =
            base_assignment->NewEmptyAllocation(64, LogicalBuffer::Color(0));
        active_allocs[replace_idx] = new_alloc->index();
        replace_idx = (replace_idx + 1) % kWindowSize;
        CHECK_OK(
            assigner
                .MaybeAssignBuffer(new_alloc, *buffer, base_assignment.get())
                .status());
      }
    }
  }
}

BENCHMARK(BM_MaybeAssignBufferStress)->Range(1'000, 1'000'000);

// Tests that BufferAssignment::FromProto rejects a malformed proto containing
// an assigned buffer with a negative offset or size.
//
// Without the fix, such values bypass the CHECK_LE guards in AddAssignment
// (e.g. CHECK_LE(-1, 1024) is true for any real allocation size) and get
// stored in assigned_buffers_. They are later used in LLVM IR pointer
// arithmetic:
//   tempbuf_address_base + b()->getInt64(slice.offset())
// producing an out-of-bounds address.
//
// The fix mirrors the check added to Slice::FromProto in PR #44653, applied
// to the Assigned buffer path in BufferAssignment::FromProto that PR missed.
TEST_F(BufferAssignmentTest, FromProtoRejectsNegativeOffset) {
  const char* const hlo_text = R"(
    HloModule test
    ENTRY e {
      p0 = f32[4]{0} parameter(0)
      ROOT neg = f32[4]{0} negate(p0)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));

  // Get a valid proto via normal round-trip, then corrupt one offset field.
  // This simulates a malformed serialized AOT executable supplied by an
  // attacker to CpuAotLoader::LoadAotCompilationResult().
  auto buffers = RunBufferAssignment(module.get());
  auto proto = buffers->ToProto();

  bool mutated = false;
  for (auto& alloc : *proto.mutable_buffer_allocations()) {
    if (alloc.assigned_size() > 0) {
      alloc.mutable_assigned(0)->set_offset(-1);
      mutated = true;
      break;
    }
  }
  ASSERT_TRUE(mutated) << "Test setup: expected at least one assigned buffer";

  // Must return an error — not crash via CHECK_LE, not silently store -1.
  auto result = BufferAssignment::FromProto(proto, module.get(),
                                            &BufferSizeBytes, &alias_info_);
  EXPECT_FALSE(result.ok());
  EXPECT_THAT(result.status().message(), ::testing::HasSubstr("negative"));
}

TEST_F(BufferAssignmentTest, FromProtoRejectsNegativeSize) {
  const char* const hlo_text = R"(
    HloModule test
    ENTRY e {
      p0 = f32[4]{0} parameter(0)
      ROOT neg = f32[4]{0} negate(p0)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));

  auto buffers = RunBufferAssignment(module.get());
  auto proto = buffers->ToProto();

  bool mutated = false;
  for (auto& alloc : *proto.mutable_buffer_allocations()) {
    if (alloc.assigned_size() > 0) {
      alloc.mutable_assigned(0)->set_size(-1);
      mutated = true;
      break;
    }
  }
  ASSERT_TRUE(mutated) << "Test setup: expected at least one assigned buffer";

  auto result = BufferAssignment::FromProto(proto, module.get(),
                                            &BufferSizeBytes, &alias_info_);
  EXPECT_FALSE(result.ok());
  EXPECT_THAT(result.status().message(), ::testing::HasSubstr("negative"));
}

TEST_F(BufferAssignmentTest,
       ToProtoSortsAssignedBuffersAndPopulatesNestedTupleAliases) {
  const char* const hlo_text = R"(
    HloModule test
    cond {
      p = (f32[4]{0}, f32[8]{0}) parameter(0)
      ROOT cond_res = pred[] constant(true)
    }
    body {
      p = (f32[4]{0}, f32[8]{0}) parameter(0)
      gte0 = f32[4]{0} get-tuple-element(p), index=0
      gte1 = f32[8]{0} get-tuple-element(p), index=1
      neg0 = f32[4]{0} negate(gte0)
      ROOT out = (f32[4]{0}, f32[8]{0}) tuple(neg0, gte1)
    }
    ENTRY e {
      p0 = (f32[4]{0}, f32[8]{0}) parameter(0)
      ROOT loop = (f32[4]{0}, f32[8]{0}) while(p0), condition=cond, body=body
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  std::unique_ptr<BufferAssignment> buffers = RunBufferAssignment(module.get());
  BufferAssignmentProto proto = buffers->ToProto();

  EXPECT_FALSE(proto.logical_buffers().empty());
  EXPECT_FALSE(proto.buffer_aliases().empty());
  int64_t expected_aliases = 0;
  for (const HloBuffer& buffer : buffers->alias_analysis().buffers()) {
    if (buffers->HasAllocation(buffer) && buffer.values().size() > 1) {
      expected_aliases += buffer.values().size() - 1;
    }
  }
  EXPECT_EQ(proto.buffer_aliases_size(), expected_aliases);
  for (const BufferAllocationProto& alloc : proto.buffer_allocations()) {
    for (int i = 1; i < alloc.assigned_size(); ++i) {
      EXPECT_LT(alloc.assigned(i - 1).logical_buffer_id(),
                alloc.assigned(i).logical_buffer_id());
    }
  }

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> roundtrip,
      BufferAssignment::FromProto(proto, module.get(), &BufferSizeBytes,
                                  &alias_info_));
  EXPECT_EQ(roundtrip->Allocations().size(), buffers->Allocations().size());
}

TEST_F(BufferAssignmentTest, HasLiveRangeInterferenceOption) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main, is_scheduled=true

ENTRY main {
  call-start.0 = ((), (), (s32[4096]{0})) call-start(), to_apply={
    ROOT tuple.0 = tuple()
  }
  call-start.1 = ((), (), (s32[4096]{0})) call-start(), to_apply={
    ROOT tuple.0 = tuple()
  }
  call-done.0 = () call-done(call-start.0)
  call-done.1 = () call-done(call-start.1)
  buffer.0 = s32[4096]{0} custom-call(), custom_call_target="AllocateBuffer"
  ROOT copy.0 = s32[4096]{0} copy(buffer.0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.must_not_live_out = [](const HloAliasAnalysis& alias_analysis,
                              const HloInstruction* instruction,
                              const ShapeIndex& index) -> bool {
    return absl::StartsWith(instruction->name(), "call-start");
  };
  BufferAssignment::LiveRangeInterferenceOptions live_range_opts;
  live_range_opts.has_custom_interference =
      [](const HloAliasAnalysis& alias_analysis,
         const HloValue& value) -> bool {
    return absl::StartsWith(value.instruction()->name(), "call-start") &&
           value.index() == ShapeIndex{2, 0};
  };
  live_range_opts.interferes = [](const HloAliasAnalysis& alias_analysis,
                                  const HloValue& lhs,
                                  const HloValue& rhs) -> std::optional<bool> {
    if (absl::StartsWith(lhs.instruction()->name(), "call-start") &&
        absl::StartsWith(rhs.instruction()->name(), "call-start") &&
        lhs.index() == ShapeIndex{2, 0} && rhs.index() == ShapeIndex{2, 0}) {
      return false;
    }
    return std::nullopt;
  };
  opts.live_range_interference_options = live_range_opts;

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  const HloInstruction* call_start0 =
      module->entry_computation()->GetInstructionWithName("call-start.0");
  const HloInstruction* call_start1 =
      module->entry_computation()->GetInstructionWithName("call-start.1");
  const HloInstruction* buffer0 =
      module->entry_computation()->GetInstructionWithName("buffer.0");

  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice slice0,
                       buffers->GetUniqueSlice(call_start0, ShapeIndex{2, 0}));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice slice1,
                       buffers->GetUniqueSlice(call_start1, ShapeIndex{2, 0}));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice buffer0_slice,
                       buffers->GetUniqueTopLevelSlice(buffer0));

  EXPECT_EQ(slice0.index(), slice1.index());
  EXPECT_EQ(slice0.offset(), slice1.offset());
  EXPECT_EQ(buffer0_slice.index(), slice0.index());
  EXPECT_EQ(buffer0_slice.offset(), slice0.offset());
}

TEST_F(BufferAssignmentTest,
       CustomInterferenceIgnoredWhenLiveRangesDoNotOverlap) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main, is_scheduled=true

ENTRY main {
  buffer.0 = s32[4096]{0} custom-call(), custom_call_target="AllocateBuffer"
  use.0 = (s32[4096]{0}) tuple(buffer.0)
  buffer.1 = s32[4096]{0} custom-call(), custom_call_target="AllocateBuffer"
  use.1 = (s32[4096]{0}) tuple(buffer.1)
  ROOT root = tuple()
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  BufferAssignment::LiveRangeInterferenceOptions live_range_opts;
  live_range_opts.has_custom_interference =
      [](const HloAliasAnalysis& alias_analysis,
         const HloValue& value) -> bool {
    return absl::StartsWith(value.instruction()->name(), "buffer.");
  };
  live_range_opts.interferes = [](const HloAliasAnalysis& alias_analysis,
                                  const HloValue& lhs,
                                  const HloValue& rhs) -> std::optional<bool> {
    if (absl::StartsWith(lhs.instruction()->name(), "buffer.") &&
        absl::StartsWith(rhs.instruction()->name(), "buffer.")) {
      return true;
    }
    return std::nullopt;
  };
  opts.live_range_interference_options = live_range_opts;

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  const HloInstruction* buffer0 =
      module->entry_computation()->GetInstructionWithName("buffer.0");
  const HloInstruction* buffer1 =
      module->entry_computation()->GetInstructionWithName("buffer.1");

  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice buffer0_slice,
                       buffers->GetUniqueTopLevelSlice(buffer0));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice buffer1_slice,
                       buffers->GetUniqueTopLevelSlice(buffer1));

  // buffer.0 and buffer.1 have non-overlapping HLO live ranges, so custom
  // interference returning true is ignored and they still share an allocation.
  EXPECT_EQ(buffer0_slice, buffer1_slice);
}

TEST_F(BufferAssignmentTest, HasLiveRangeInterferenceOptionFastMerge) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main, is_scheduled=true

ENTRY main {
  call-start.0 = ((), (), (s32[4096]{0})) call-start(), to_apply={
    ROOT tuple.0 = tuple()
  }
  call-start.1 = ((), (), (s32[4096]{0})) call-start(), to_apply={
    ROOT tuple.0 = tuple()
  }
  call-done.0 = () call-done(call-start.0)
  call-done.1 = () call-done(call-start.1)
  buffer.0 = s32[4096]{0} custom-call(), custom_call_target="AllocateBuffer"
  ROOT copy.0 = s32[4096]{0} copy(buffer.0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.assignment_algorithm_for_computations_without_ordering =
      buffer_assignment::
          AssignmentAlgorithmForComputationsWithoutOrderingProto::FAST_MERGE;
  opts.color_memory_limit = [](LogicalBuffer::Color) { return 1024 * 1024; };
  opts.must_not_live_out = [](const HloAliasAnalysis& alias_analysis,
                              const HloInstruction* instruction,
                              const ShapeIndex& index) -> bool {
    return absl::StartsWith(instruction->name(), "call-start");
  };
  BufferAssignment::LiveRangeInterferenceOptions live_range_opts;
  live_range_opts.has_custom_interference =
      [](const HloAliasAnalysis& alias_analysis,
         const HloValue& value) -> bool {
    return absl::StartsWith(value.instruction()->name(), "call-start") &&
           value.index() == ShapeIndex{2, 0};
  };
  live_range_opts.interferes = [](const HloAliasAnalysis& alias_analysis,
                                  const HloValue& lhs,
                                  const HloValue& rhs) -> std::optional<bool> {
    if (absl::StartsWith(lhs.instruction()->name(), "call-start") &&
        absl::StartsWith(rhs.instruction()->name(), "call-start") &&
        lhs.index() == ShapeIndex{2, 0} && rhs.index() == ShapeIndex{2, 0}) {
      return false;
    }
    return std::nullopt;
  };
  opts.live_range_interference_options = live_range_opts;

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  const HloInstruction* call_start0 =
      module->entry_computation()->GetInstructionWithName("call-start.0");
  const HloInstruction* call_start1 =
      module->entry_computation()->GetInstructionWithName("call-start.1");
  const HloInstruction* buffer0 =
      module->entry_computation()->GetInstructionWithName("buffer.0");

  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice slice0,
                       buffers->GetUniqueSlice(call_start0, ShapeIndex{2, 0}));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice slice1,
                       buffers->GetUniqueSlice(call_start1, ShapeIndex{2, 0}));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice buffer0_slice,
                       buffers->GetUniqueTopLevelSlice(buffer0));

  EXPECT_EQ(slice0.index(), slice1.index());
  EXPECT_EQ(slice0.offset(), slice1.offset());
  EXPECT_EQ(buffer0_slice.index(), slice0.index());
  EXPECT_EQ(buffer0_slice.offset(), slice0.offset());
}

TEST_F(BufferAssignmentTest, FixedOffsetOption) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main, is_scheduled=true

ENTRY main {
  buffer.0 = s32[4096]{0} custom-call(), custom_call_target="AllocateBuffer"
  call-start.0 = ((), (), (s32[4096]{0})) call-start(), to_apply={
    ROOT tuple.0 = tuple()
  }
  call-done.0 = () call-done(call-start.0)
  ROOT copy.0 = s32[4096]{0} copy(buffer.0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.must_not_live_out = [](const HloAliasAnalysis& alias_analysis,
                              const HloInstruction* instruction,
                              const ShapeIndex& index) -> bool {
    return absl::StartsWith(instruction->name(), "call-start");
  };
  opts.fixed_offset = [](const HloAliasAnalysis& alias_analysis,
                         const HloInstruction* instruction,
                         const ShapeIndex& index) -> std::optional<int64_t> {
    if (absl::StartsWith(instruction->name(), "call-start") &&
        index == ShapeIndex{2, 0}) {
      return 0;
    }
    return std::nullopt;
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  const HloInstruction* call_start0 =
      module->entry_computation()->GetInstructionWithName("call-start.0");
  const HloInstruction* buffer0 =
      module->entry_computation()->GetInstructionWithName("buffer.0");

  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice call_start_slice,
                       buffers->GetUniqueSlice(call_start0, ShapeIndex{2, 0}));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice buffer0_slice,
                       buffers->GetUniqueTopLevelSlice(buffer0));

  EXPECT_EQ(call_start_slice.offset(), 0);
  EXPECT_NE(buffer0_slice.offset(), 0);
  EXPECT_EQ(call_start_slice.index(), buffer0_slice.index());
}

TEST_F(BufferAssignmentTest, FixedNonZeroOffset) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main, is_scheduled=true

ENTRY main {
  buffer.0 = s32[4096]{0} custom-call(), custom_call_target="AllocateBuffer"
  call-start.0 = ((), (), (s32[4096]{0})) call-start(), to_apply={
    ROOT tuple.0 = tuple()
  }
  call-done.0 = () call-done(call-start.0)
  ROOT copy.0 = s32[4096]{0} copy(buffer.0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  constexpr int64_t kFixedOffset = 1024;
  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.must_not_live_out = [](const HloAliasAnalysis& alias_analysis,
                              const HloInstruction* instruction,
                              const ShapeIndex& index) -> bool {
    return absl::StartsWith(instruction->name(), "call-start");
  };
  opts.fixed_offset = [kFixedOffset](
                          const HloAliasAnalysis& alias_analysis,
                          const HloInstruction* instruction,
                          const ShapeIndex& index) -> std::optional<int64_t> {
    if (absl::StartsWith(instruction->name(), "call-start") &&
        index == ShapeIndex{2, 0}) {
      return kFixedOffset;
    }
    return std::nullopt;
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  const HloInstruction* call_start0 =
      module->entry_computation()->GetInstructionWithName("call-start.0");
  const HloInstruction* buffer0 =
      module->entry_computation()->GetInstructionWithName("buffer.0");

  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice call_start_slice,
                       buffers->GetUniqueSlice(call_start0, ShapeIndex{2, 0}));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice buffer0_slice,
                       buffers->GetUniqueTopLevelSlice(buffer0));

  EXPECT_EQ(call_start_slice.offset(), kFixedOffset);
  EXPECT_NE(buffer0_slice.offset(), kFixedOffset);
  const BufferAllocation& call_start_alloc =
      buffers->GetAllocation(call_start_slice.index());
  EXPECT_GE(call_start_alloc.size(), kFixedOffset + call_start_slice.size());
}

TEST_F(BufferAssignmentTest,
       FixedZeroOffsetInterferingBuffersGetDistinctAllocations) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main, is_scheduled=true

ENTRY main {
  call-start.0 = ((), (), (s32[4096]{0})) call-start(), to_apply={
    ROOT tuple.0 = tuple()
  }
  call-start.1 = ((), (), (s32[4096]{0})) call-start(), to_apply={
    ROOT tuple.0 = tuple()
  }
  call-done.0 = () call-done(call-start.0)
  call-done.1 = () call-done(call-start.1)
  buffer.0 = s32[4096]{0} custom-call(), custom_call_target="AllocateBuffer"
  ROOT copy.0 = s32[4096]{0} copy(buffer.0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.must_not_live_out = [](const HloAliasAnalysis& alias_analysis,
                              const HloInstruction* instruction,
                              const ShapeIndex& index) -> bool {
    return absl::StartsWith(instruction->name(), "call-start");
  };
  opts.fixed_offset = [](const HloAliasAnalysis& alias_analysis,
                         const HloInstruction* instruction,
                         const ShapeIndex& index) -> std::optional<int64_t> {
    if (absl::StartsWith(instruction->name(), "call-start") &&
        index == ShapeIndex{2, 0}) {
      return 0;
    }
    return std::nullopt;
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  const HloInstruction* call_start0 =
      module->entry_computation()->GetInstructionWithName("call-start.0");
  const HloInstruction* call_start1 =
      module->entry_computation()->GetInstructionWithName("call-start.1");

  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice slice0,
                       buffers->GetUniqueSlice(call_start0, ShapeIndex{2, 0}));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice slice1,
                       buffers->GetUniqueSlice(call_start1, ShapeIndex{2, 0}));

  EXPECT_EQ(slice0.offset(), 0);
  EXPECT_EQ(slice1.offset(), 0);
  EXPECT_NE(slice0.index(), slice1.index());
}

TEST_F(BufferAssignmentTest,
       FixedZeroOffsetNonOverlappingBuffersReuseAllocation) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main, is_scheduled=true

ENTRY main {
  call-start.0 = ((), (), (s32[4096]{0})) call-start(), to_apply={
    ROOT tuple.0 = tuple()
  }
  call-done.0 = () call-done(call-start.0)
  call-start.1 = ((), (), (s32[8192]{0})) call-start(), to_apply={
    ROOT tuple.0 = tuple()
  }
  call-done.1 = () call-done(call-start.1)
  buffer.0 = s32[4096]{0} custom-call(), custom_call_target="AllocateBuffer"
  ROOT copy.0 = s32[4096]{0} copy(buffer.0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.assignment_algorithm_for_computations_without_ordering =
      buffer_assignment::
          AssignmentAlgorithmForComputationsWithoutOrderingProto::FAST_MERGE;
  opts.color_memory_limit = [](LogicalBuffer::Color) { return 1024 * 1024; };
  opts.must_not_live_out = [](const HloAliasAnalysis& alias_analysis,
                              const HloInstruction* instruction,
                              const ShapeIndex& index) -> bool {
    return absl::StartsWith(instruction->name(), "call-start");
  };
  opts.fixed_offset = [](const HloAliasAnalysis& alias_analysis,
                         const HloInstruction* instruction,
                         const ShapeIndex& index) -> std::optional<int64_t> {
    if (absl::StartsWith(instruction->name(), "call-start") &&
        index == ShapeIndex{2, 0}) {
      return 0;
    }
    return std::nullopt;
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  const HloInstruction* call_start0 =
      module->entry_computation()->GetInstructionWithName("call-start.0");
  const HloInstruction* call_start1 =
      module->entry_computation()->GetInstructionWithName("call-start.1");
  const HloInstruction* buffer0 =
      module->entry_computation()->GetInstructionWithName("buffer.0");

  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice slice0,
                       buffers->GetUniqueSlice(call_start0, ShapeIndex{2, 0}));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice slice1,
                       buffers->GetUniqueSlice(call_start1, ShapeIndex{2, 0}));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice buffer0_slice,
                       buffers->GetUniqueTopLevelSlice(buffer0));

  EXPECT_EQ(slice0.offset(), 0);
  EXPECT_EQ(slice1.offset(), 0);
  EXPECT_EQ(slice0.index(), slice1.index());
  EXPECT_EQ(buffer0_slice.index(), slice0.index());
  EXPECT_NE(buffer0_slice.offset(), 0);
}

TEST_F(BufferAssignmentTest, ConflictingFixedOffsetsReturnsError) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main, is_scheduled=true

ENTRY main {
  buffer.0 = s32[4096]{0} custom-call(), custom_call_target="AllocateBuffer"
  alias.0 = s32[4096]{0} custom-call(buffer.0),
    custom_call_target="InPlaceOp",
    output_to_operand_aliasing={{}: (0, {})}
  ROOT copy.0 = s32[4096]{0} copy(alias.0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.fixed_offset = [](const HloAliasAnalysis& alias_analysis,
                         const HloInstruction* instruction,
                         const ShapeIndex& index) -> std::optional<int64_t> {
    if (instruction->name() == "buffer.0") {
      return 0;
    }
    if (instruction->name() == "alias.0") {
      return 1024;
    }
    return std::nullopt;
  };

  EXPECT_THAT(BufferAssigner::Run(
                  module.get(),
                  std::make_unique<SequentialHloOrdering>(module->schedule()),
                  &BufferSizeBytes, &alias_info_,
                  [](LogicalBuffer::Color) { return 1; }, std::move(opts)),
              absl_testing::StatusIs(
                  absl::StatusCode::kInternal,
                  HasSubstr("Conflicting fixed offset requirements")));
}

TEST_F(BufferAssignmentTest,
       FixedZeroOffsetDoesNotReuseNonFixedOffsetAllocation) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main, is_scheduled=true

ENTRY main {
  buffer.0 = s32[8192]{0} custom-call(), custom_call_target="AllocateBuffer"
  use.0 = () custom-call(buffer.0), custom_call_target="UseBuffer"
  call-start.0 = ((), (), (s32[4096]{0})) call-start(), to_apply={
    ROOT tuple.0 = tuple()
  }
  call-done.0 = () call-done(call-start.0)
  ROOT root_tuple = () tuple()
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.must_not_live_out = [](const HloAliasAnalysis& alias_analysis,
                              const HloInstruction* instruction,
                              const ShapeIndex& index) -> bool {
    return absl::StartsWith(instruction->name(), "call-start");
  };
  opts.fixed_offset = [](const HloAliasAnalysis& alias_analysis,
                         const HloInstruction* instruction,
                         const ShapeIndex& index) -> std::optional<int64_t> {
    if (absl::StartsWith(instruction->name(), "call-start") &&
        index == ShapeIndex{2, 0}) {
      return 0;
    }
    return std::nullopt;
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  const HloInstruction* call_start0 =
      module->entry_computation()->GetInstructionWithName("call-start.0");
  const HloInstruction* buffer0 =
      module->entry_computation()->GetInstructionWithName("buffer.0");

  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice slice0,
                       buffers->GetUniqueSlice(call_start0, ShapeIndex{2, 0}));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice buffer0_slice,
                       buffers->GetUniqueTopLevelSlice(buffer0));

  EXPECT_EQ(slice0.index(), buffer0_slice.index());
  EXPECT_EQ(slice0.offset(), 0);
  EXPECT_GE(buffer0_slice.offset(), slice0.size());
}

TEST_F(BufferAssignmentTest, PerAllocationHloAccessors) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule PerAllocationHloAccessors, is_scheduled=true
    ENTRY main {
      p0 = f32[100] parameter(0)
      c0 = f32[100] constant(0)
      add = f32[100] add(p0, c0)
      log = f32[100] log(add)
      ROOT slice = f32[1] slice(log), slice={[0:1]}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  const HloInstruction* add =
      module->entry_computation()->GetInstructionWithName("add");
  const HloValue& add_value =
      assignment->dataflow_analysis().GetUniqueValueAt(add);
  const BufferAllocation& alloc = assignment->GetAssignedAllocation(add_value);
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice expected_slice,
                       assignment->GetUniqueTopLevelSlice(add));

  EXPECT_TRUE(assignment->assigned_buffers(alloc).contains(&add_value));
  EXPECT_EQ(assignment->GetAssignedSlice(add_value), expected_slice);
  EXPECT_FALSE(assignment->PeakMemoryLogicalBuffers(alloc).empty());
  EXPECT_TRUE(assignment->CrossColorBuffers(alloc).empty());
  EXPECT_FALSE(assignment->MemoryUsageReport(alloc, "").empty());
}

TEST_F(BufferAssignmentTest, FixedOffsetPrecomputedOncePerValue) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main, is_scheduled=true

ENTRY main {
  buffer.0 = s32[4096]{0} custom-call(), custom_call_target="AllocateBuffer"
  call-start.0 = ((), (), (s32[4096]{0})) call-start(), to_apply={
    ROOT tuple.0 = tuple()
  }
  call-done.0 = () call-done(call-start.0)
  call-start.1 = ((), (), (s32[4096]{0})) call-start(), to_apply={
    ROOT tuple.1 = tuple()
  }
  call-done.1 = () call-done(call-start.1)
  ROOT copy.0 = s32[4096]{0} copy(buffer.0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  int64_t fixed_offset_call_count = 0;
  absl::flat_hash_set<std::pair<const HloInstruction*, ShapeIndex>>
      queried_positions;
  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.must_not_live_out = [](const HloAliasAnalysis& alias_analysis,
                              const HloInstruction* instruction,
                              const ShapeIndex& index) -> bool {
    return absl::StartsWith(instruction->name(), "call-start");
  };
  opts.fixed_offset = [&fixed_offset_call_count, &queried_positions](
                          const HloAliasAnalysis& alias_analysis,
                          const HloInstruction* instruction,
                          const ShapeIndex& index) -> std::optional<int64_t> {
    ++fixed_offset_call_count;
    queried_positions.emplace(instruction, index);
    if (absl::StartsWith(instruction->name(), "call-start") &&
        index == ShapeIndex{2, 0}) {
      return 0;
    }
    return std::nullopt;
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  EXPECT_EQ(fixed_offset_call_count,
            buffers->dataflow_analysis().values().size());
  EXPECT_EQ(queried_positions.size(), fixed_offset_call_count);
}

TEST_F(BufferAssignmentTest, NegativeFixedOffsetReturnsError) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main, is_scheduled=true

ENTRY main {
  ROOT p0 = s32[16]{0} parameter(0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  BufferAssigner::Options opts;
  opts.fixed_offset = [](const HloAliasAnalysis& alias_analysis,
                         const HloInstruction* instruction,
                         const ShapeIndex& index) -> std::optional<int64_t> {
    return -1;
  };

  EXPECT_THAT(
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)),
      absl_testing::StatusIs(absl::StatusCode::kInternal,
                             ::testing::HasSubstr("Negative fixed offset")));
}

// Topology: while(init.val -> copy.body) [aliased HloBuffer, only init.val has
//           fixed offset 0] -> call-start.0 (fixed 0) -> non_fixed (nullopt).
// Expected: sibling propagation lets call-start.0 reuse while's allocation at
//           offset 0, while non_fixed cannot reuse offset 0.
TEST_F(BufferAssignmentTest, FixedOffsetAliasedSiblingPropagation) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main, is_scheduled=true

cond {
  param = (s32[4096]{0}) parameter(0)
  ROOT c = pred[] constant(false)
}

body {
  param = (s32[4096]{0}) parameter(0)
  gte = s32[4096]{0} get-tuple-element(param), index=0
  copy.body = s32[4096]{0} copy(gte)
  ROOT out = (s32[4096]{0}) tuple(copy.body)
}

ENTRY main {
  init.val = s32[4096]{0} custom-call(), custom_call_target="AllocateBuffer"
  init.tuple = (s32[4096]{0}) tuple(init.val)
  while.0 = (s32[4096]{0}) while(init.tuple), condition=cond, body=body
  while.out = s32[4096]{0} get-tuple-element(while.0), index=0
  call-start.0 = ((), (), (s32[4096]{0})) call-start(), to_apply={
    ROOT tuple.0 = tuple()
  }
  call-done.0 = () call-done(call-start.0)
  non_fixed = s32[4096]{0} custom-call(), custom_call_target="AllocateBuffer"
  ROOT sink = s32[4096]{0} copy(non_fixed)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.must_not_live_out = [](const HloAliasAnalysis& alias_analysis,
                              const HloInstruction* instruction,
                              const ShapeIndex& index) -> bool {
    return absl::StartsWith(instruction->name(), "call-start");
  };
  opts.fixed_offset = [](const HloAliasAnalysis& alias_analysis,
                         const HloInstruction* instruction,
                         const ShapeIndex& index) -> std::optional<int64_t> {
    if (instruction->name() == "init.val") {
      return 0;
    }
    if (absl::StartsWith(instruction->name(), "call-start") &&
        index == ShapeIndex{2, 0}) {
      return 0;
    }
    return std::nullopt;
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  const HloInstruction* init_val =
      module->entry_computation()->GetInstructionWithName("init.val");
  const HloInstruction* call_start0 =
      module->entry_computation()->GetInstructionWithName("call-start.0");
  const HloInstruction* non_fixed =
      module->entry_computation()->GetInstructionWithName("non_fixed");

  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice init_slice,
                       buffers->GetUniqueTopLevelSlice(init_val));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice call_start_slice,
                       buffers->GetUniqueSlice(call_start0, ShapeIndex{2, 0}));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice non_fixed_slice,
                       buffers->GetUniqueTopLevelSlice(non_fixed));

  EXPECT_EQ(init_slice.offset(), 0);
  EXPECT_EQ(call_start_slice.offset(), 0);
  EXPECT_EQ(call_start_slice.index(), init_slice.index());
  EXPECT_TRUE(non_fixed_slice.index() != init_slice.index() ||
              non_fixed_slice.offset() != 0);
}

// Topology: p0 -> copy.0 with fixed_offset returning std::nullopt everywhere.
// Expected: empty-table fast path succeeds and assigns all buffers normally.
TEST_F(BufferAssignmentTest, FixedOffsetAllNulloptFastPath) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main, is_scheduled=true

ENTRY main {
  p0 = s32[16]{0} parameter(0)
  ROOT copy.0 = s32[16]{0} copy(p0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  BufferAssigner::Options opts;
  opts.fixed_offset = [](const HloAliasAnalysis& alias_analysis,
                         const HloInstruction* instruction,
                         const ShapeIndex& index) -> std::optional<int64_t> {
    return std::nullopt;
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  const HloInstruction* copy0 =
      module->entry_computation()->GetInstructionWithName("copy.0");
  EXPECT_OK(buffers->GetUniqueTopLevelSlice(copy0).status());
}

// Topology: is_scheduled=false (DependencyHloOrdering): call-start.0 (fixed 0)
//           -> call-start.1 (fixed 0) -> call-start.2 (fixed 1024, fits in
//           16384) -> non_fixed (disjoint, nullopt).
// Expected: call-start.1 reuses call-start.0 at offset 0; call-start.2 is
//           rejected by common_offset != target_offset; non_fixed reaches
//           MaybeAssignBuffer and is rejected by
//           vals.has_fixed_offset_buffer().
TEST_F(BufferAssignmentTest, FixedOffsetAllocationCachedStateAndReuse) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main, is_scheduled=false

ENTRY main {
  call-start.0 = ((), (), (s32[4096]{0})) call-start(), to_apply={
    ROOT tuple.0 = tuple()
  }
  call-done.0 = () call-done(call-start.0)
  call-start.1 = ((), (), (s32[4096]{0})) call-start(), control-predecessors={call-done.0}, to_apply={
    ROOT tuple.1 = tuple()
  }
  call-done.1 = () call-done(call-start.1)
  call-start.2 = ((), (), (s32[2048]{0})) call-start(), control-predecessors={call-done.1}, to_apply={
    ROOT tuple.2 = tuple()
  }
  call-done.2 = () call-done(call-start.2)
  non_fixed = s32[2048]{0} custom-call(), custom_call_target="AllocateBuffer", control-predecessors={call-done.2}
  consume = s32[16]{0} custom-call(non_fixed), custom_call_target="Consume"
  ROOT copy.0 = s32[16]{0} copy(consume)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  constexpr int64_t kNonZeroOffset = 1024;
  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.must_not_live_out = [](const HloAliasAnalysis& alias_analysis,
                              const HloInstruction* instruction,
                              const ShapeIndex& index) -> bool {
    return absl::StartsWith(instruction->name(), "call-start");
  };
  opts.fixed_offset = [kNonZeroOffset](
                          const HloAliasAnalysis& alias_analysis,
                          const HloInstruction* instruction,
                          const ShapeIndex& index) -> std::optional<int64_t> {
    if ((instruction->name() == "call-start.0" ||
         instruction->name() == "call-start.1") &&
        index == ShapeIndex{2, 0}) {
      return 0;
    }
    if (instruction->name() == "call-start.2" && index == ShapeIndex{2, 0}) {
      return kNonZeroOffset;
    }
    return std::nullopt;
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  const HloInstruction* cs0 =
      module->entry_computation()->GetInstructionWithName("call-start.0");
  const HloInstruction* cs1 =
      module->entry_computation()->GetInstructionWithName("call-start.1");
  const HloInstruction* cs2 =
      module->entry_computation()->GetInstructionWithName("call-start.2");
  const HloInstruction* non_fixed =
      module->entry_computation()->GetInstructionWithName("non_fixed");

  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice s0,
                       buffers->GetUniqueSlice(cs0, ShapeIndex{2, 0}));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice s1,
                       buffers->GetUniqueSlice(cs1, ShapeIndex{2, 0}));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice s2,
                       buffers->GetUniqueSlice(cs2, ShapeIndex{2, 0}));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice snf,
                       buffers->GetUniqueTopLevelSlice(non_fixed));

  EXPECT_EQ(s0.offset(), 0);
  EXPECT_EQ(s1.offset(), 0);
  EXPECT_EQ(s0.index(), s1.index());

  EXPECT_EQ(s2.offset(), kNonZeroOffset);
  EXPECT_NE(s2.index(), s0.index());

  EXPECT_EQ(snf.index(), s0.index());
  EXPECT_GE(snf.offset(), 16384);
}

// Topology: other_0 (color 0 temp) -> non-live-out tuple (color 0, fixed 1024,
//           16 bytes) -> non_fixed (color 1 temp, 16 bytes, fits in tuple).
// Expected: non-live-out fixed-offset tuple is neither merged with other_0 in
//           CombineTempAllocations nor reused by non_fixed in
//           ReuseCompatibleTempHeaps.
TEST_F(BufferAssignmentTest, FixedOffsetNonLiveOutTuplePreserved) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main, is_scheduled=true

ENTRY main {
  p0 = s32[16]{0} parameter(0)
  p1 = s32[16]{0} parameter(1)
  other_0 = s32[16]{0} custom-call(), custom_call_target="AllocateBuffer"
  temp_tuple = (s32[16]{0}, s32[16]{0}) tuple(p0, p1)
  non_fixed = s32[4]{0} custom-call(), custom_call_target="AllocateBuffer"
  ROOT copy.0 = s32[16]{0} copy(other_0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  constexpr int64_t kTupleOffset = 1024;
  BufferAssigner::Options opts;
  opts.fixed_offset = [kTupleOffset](
                          const HloAliasAnalysis& alias_analysis,
                          const HloInstruction* instruction,
                          const ShapeIndex& index) -> std::optional<int64_t> {
    if (instruction->name() == "temp_tuple" && index.empty()) {
      return kTupleOffset;
    }
    return std::nullopt;
  };
  opts.colorer = [](HloAliasAnalysis* alias_analysis,
                    const HloOrdering&) -> absl::Status {
    for (HloValue* value : alias_analysis->dataflow_analysis().values()) {
      value->set_color(value->instruction()->name() == "non_fixed" ? 1 : 0);
    }
    return absl::OkStatus();
  };
  opts.can_use_allocation = [](LogicalBuffer::Color user_color,
                               LogicalBuffer::Color alloc_color) {
    return user_color == alloc_color || (user_color == 1 && alloc_color == 0);
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  const HloInstruction* tuple =
      module->entry_computation()->GetInstructionWithName("temp_tuple");
  const HloInstruction* other_0 =
      module->entry_computation()->GetInstructionWithName("other_0");
  const HloInstruction* non_fixed =
      module->entry_computation()->GetInstructionWithName("non_fixed");
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice tuple_slice,
                       buffers->GetUniqueTopLevelSlice(tuple));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice other0_slice,
                       buffers->GetUniqueTopLevelSlice(other_0));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice nf_slice,
                       buffers->GetUniqueTopLevelSlice(non_fixed));

  EXPECT_NE(tuple_slice.index(), other0_slice.index());
  EXPECT_NE(nf_slice.index(), tuple_slice.index());
}

// Topology: color 0 non_fixed (nullopt) -> color 1 fixed_c1 (fixed 0, equal
//           size) -> color 0 ROOT out; fallback re-assigns color 1 while color
//           0 survives with can_use_allocation(1, 0) == true.
// Expected: fixed_c1 attempts operand reuse on non_fixed's surviving color 0
//           allocation in MaybeAssignBuffer and is rejected by
//           vals.has_non_fixed_offset_buffer.
TEST_F(BufferAssignmentTest, FixedOffsetNonFixedAllocationRejectedForFixed) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main, is_scheduled=true

ENTRY main {
  non_fixed = s32[4096]{0} custom-call(), custom_call_target="AllocateBuffer"
  fixed_c1 = s32[4096]{0:S(1)} negate(non_fixed)
  ROOT out = s32[16]{0} custom-call(fixed_c1), custom_call_target="Consume"
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.assignment_algorithm_for_computations_without_ordering =
      buffer_assignment::
          AssignmentAlgorithmForComputationsWithoutOrderingProto::FAST_MERGE;
  opts.fallback_algorithm_for_computations_without_ordering =
      buffer_assignment::
          AssignmentAlgorithmForComputationsWithoutOrderingProto::SPATIAL;
  opts.buffer_assignment_algorithm =
      buffer_assignment::BufferAssignmentAlgorithmProto::FAST_MERGE;
  opts.enable_fallback = true;
  opts.fallback_algorithm =
      buffer_assignment::BufferAssignmentAlgorithmProto::DEFAULT;
  constexpr int64_t kSafetyMargin = int64_t{5} << 29;
  opts.color_memory_limit = [](LogicalBuffer::Color color) -> int64_t {
    return color == 0 ? kSafetyMargin + 10000000 : kSafetyMargin + 10;
  };
  opts.can_use_allocation = [](LogicalBuffer::Color user_color,
                               LogicalBuffer::Color alloc_color) {
    return user_color == alloc_color || (user_color == 1 && alloc_color == 0);
  };
  opts.fixed_offset = [](const HloAliasAnalysis& alias_analysis,
                         const HloInstruction* instruction,
                         const ShapeIndex& index) -> std::optional<int64_t> {
    if (instruction->name() == "fixed_c1") {
      return 0;
    }
    return std::nullopt;
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  const HloInstruction* non_fixed =
      module->entry_computation()->GetInstructionWithName("non_fixed");
  const HloInstruction* fixed_c1 =
      module->entry_computation()->GetInstructionWithName("fixed_c1");
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice nf_slice,
                       buffers->GetUniqueTopLevelSlice(non_fixed));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice fc1_slice,
                       buffers->GetUniqueTopLevelSlice(fixed_c1));

  EXPECT_NE(fc1_slice.index(), nf_slice.index());
}

// Topology: p0 (aliased with ROOT out, fixed 0) -> neg1 = negate(p0) ->
//           temp_p1 -> sum -> ROOT out, with
//           allow_reusing_aliased_entry_params_for_temp = true.
// Expected: neg1 attempts operand reuse on p0's allocation in MaybeAssignBuffer
//           and is rejected by vals.has_fixed_offset_buffer().
TEST_F(BufferAssignmentTest, FixedOffsetAliasedEntryParamNotReusedByNonFixed) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main, is_scheduled=true, input_output_alias={ {}: (0, {}, must-alias) }

ENTRY main {
  p0 = f32[100]{0} parameter(0)
  p1 = f32[100]{0} parameter(1)
  neg1 = f32[100]{0} negate(p0)
  temp_p1 = f32[100]{0} negate(p1), control-predecessors={neg1}
  sum = f32[100]{0} add(neg1, temp_p1)
  ROOT out = f32[100]{0} negate(sum)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  opts.allow_reusing_aliased_entry_params_for_temp = true;
  opts.fixed_offset = [](const HloAliasAnalysis& alias_analysis,
                         const HloInstruction* instruction,
                         const ShapeIndex& index) -> std::optional<int64_t> {
    if (instruction->name() == "p0") {
      return 0;
    }
    return std::nullopt;
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffers,
      BufferAssigner::Run(
          module.get(),
          std::make_unique<SequentialHloOrdering>(module->schedule()),
          &BufferSizeBytes, &alias_info_,
          [](LogicalBuffer::Color) { return 1; }, std::move(opts)));

  const HloInstruction* p0 =
      module->entry_computation()->GetInstructionWithName("p0");
  const HloInstruction* neg1 =
      module->entry_computation()->GetInstructionWithName("neg1");
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice p0_slice,
                       buffers->GetUniqueTopLevelSlice(p0));
  ASSERT_OK_AND_ASSIGN(const BufferAllocation::Slice neg1_slice,
                       buffers->GetUniqueTopLevelSlice(neg1));

  EXPECT_NE(neg1_slice.index(), p0_slice.index());
}

TEST_F(BufferAssignmentTest, BlockQuantizedConvolutionWithCalledComputation) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule BlockQuantizedConvolution
    %scale_fn (amax: bf16[]) -> bf16[] {
      ROOT %amax = bf16[] parameter(0)
    }
    ENTRY main {
      p0 = bf16[16,256] parameter(0)
      p1 = f8e4m3fn[256,16] parameter(1)
      ROOT conv = f32[16,16] convolution(p0, p1),
        dim_labels=bf_io->bf,
        block_scaling_config={lhs={block_sizes=1x256 quantization_config={scales_type=f8e8m0fnu values_type=f8e4m3fn scale_fn=%scale_fn}}}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::unique_ptr<BufferAssignment> assignment =
      RunBufferAssignment(module.get());
  const HloInstruction* conv = module->entry_computation()->root_instruction();
  EXPECT_OK(assignment->GetUniqueTopLevelSlice(conv));
  const HloInstruction* scale_root =
      conv->called_computations()[0]->root_instruction();
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice scale_slice,
                       assignment->GetUniqueTopLevelSlice(scale_root));
  EXPECT_TRUE(scale_slice.allocation()->is_thread_local());
}
}  // namespace
}  // namespace xla
