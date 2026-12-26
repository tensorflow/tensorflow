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

#include "xla/service/heap_simulator/heap_simulator.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "xla/comparison_util.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/literal_util.h"
#include "xla/service/buffer_value.h"
#include "xla/service/heap_simulator/allocation_block.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_value.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::testing::ContainerEq;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;
using ::testing::StrEq;

class MinimumMemoryForSequenceTest : public HloHardwareIndependentTestBase {
 protected:
  AliasInfo alias_info_;
};

TEST_F(MinimumMemoryForSequenceTest, MultiComputation) {
  auto module = CreateNewVerifiedModule();
  const Shape scalar_shape = ShapeUtil::MakeShape(xla::F32, {});
  const Shape tuple_shape =
      ShapeUtil::MakeTupleShape({scalar_shape, scalar_shape});

  auto cond_builder = HloComputation::Builder("WhileCond");
  // Tuple param: 24 bytes (each elem has 8 byte pointer, 4 byte element)
  HloInstruction* cond_param = cond_builder.AddInstruction(
      HloInstruction::CreateParameter(0, tuple_shape, "cond_param"));
  HloInstruction* cond_iter = cond_builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape, cond_param, 0));
  HloInstruction* cond_data = cond_builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape, cond_param, 1));
  // Free cond_param[] (16 bytes), Alloc PRED[] (1 byte)
  HloInstruction* cond_lt = cond_builder.AddInstruction(
      HloInstruction::CreateCompare(ShapeUtil::MakeShape(PRED, {}), cond_iter,
                                    cond_data, ComparisonDirection::kLt));
  HloComputation* cond_computation =
      module->AddEmbeddedComputation(cond_builder.Build());

  auto body_builder = HloComputation::Builder("WhileBody");
  // Tuple param: 24 bytes (each elem has 8 byte pointer, 4 byte element)
  HloInstruction* body_param = body_builder.AddInstruction(
      HloInstruction::CreateParameter(0, tuple_shape, "body_param"));
  HloComputation* body_computation =
      module->AddEmbeddedComputation(body_builder.Build());

  auto builder = HloComputation::Builder(TestName());
  // Entry params: 8 bytes (4 bytes per param), TOTAL=8
  HloInstruction* iter = builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_shape, "param_iter"));
  HloInstruction* data = builder.AddInstruction(
      HloInstruction::CreateParameter(1, scalar_shape, "param_data"));
  // Tuple: 16 bytes (8 bytes per pointer), TOTAL=24
  HloInstruction* tuple =
      builder.AddInstruction(HloInstruction::CreateTuple({iter, data}));
  // While: 8 bytes (4 bytes per element), TOTAL=32
  // Both cond and body use a max of 24 bytes, TOTAL=56
  HloInstruction* while_op = builder.AddInstruction(HloInstruction::CreateWhile(
      tuple_shape, cond_computation, body_computation, tuple));
  HloComputation* entry_computation =
      module->AddEntryComputation(builder.Build());

  BufferValue::SizeFunction size_fn = [](const BufferValue& buffer) {
    return ShapeUtil::ByteSizeOf(buffer.shape(), /*pointer_size=*/8);
  };

  HloSchedule schedule(module.get());
  schedule.set_sequence(cond_computation,
                        {cond_param, cond_iter, cond_data, cond_lt});
  schedule.set_sequence(body_computation, {body_param});
  schedule.set_sequence(entry_computation, {iter, data, tuple, while_op});
  ASSERT_OK(schedule.Verify());

  std::unique_ptr<HloAliasAnalysis> alias_analysis =
      HloAliasAnalysis::Run(module.get(), &alias_info_).value();
  EXPECT_EQ(25, HeapSimulator::MinimumMemoryForModule(schedule, *alias_analysis,
                                                      &alias_info_, &size_fn)
                    .value());
}

TEST_F(MinimumMemoryForSequenceTest, SubcomputationAccounting) {
  // HloModule SubcomputationAccounting

  // %WhileBody (body_param: f32[4]) -> f32[4] {
  //   %body_param = f32[4]{0} parameter(0)
  //   %constant.1 = f32[4]{0} constant({1, 1, 1, 1})
  //   ROOT %subtract = f32[4]{0} subtract(f32[4]{0} %body_param, f32[4]{0}
  //   %constant.1)
  // }

  // %WhileCond (cond_param: f32[4]) -> pred[] {
  //   %cond_param = f32[4]{0} parameter(0)
  //   %slice = f32[1]{0} slice(f32[4]{0} %cond_param), slice={[0:1]}
  //   %reshape = f32[] reshape(f32[1]{0} %slice)
  //   %constant = f32[] constant(0)
  //   ROOT %not-equal-to = pred[] compare(f32[] %reshape, f32[] %constant),
  //   direction=NE
  // }

  // ENTRY %SubcomputationAccounting () -> f32[2,4] {
  //   %constant.3 = f32[2,4]{1,0} constant(f32[2,4] { { 1, 2, 3, 4 }, { 1, 2,
  //   3, 4 } }) %transpose = f32[2,4]{1,0} transpose(f32[2,4]{1,0}
  //   %constant.3), dimensions={0,1} %constant.2 = f32[4]{0} constant({1, 1, 1,
  //   1}) %while = f32[4]{0} while(f32[4]{0} %constant.2),
  //   condition=%WhileCond, body=%WhileBody %broadcast = f32[2,4]{1,0}
  //   broadcast(f32[4]{0} %while), dimensions={1} ROOT %add = f32[2,4]{1,0}
  //   add(f32[2,4]{1,0} %transpose, f32[2,4]{1,0} %broadcast)
  // }

  auto module = CreateNewVerifiedModule();
  const Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  const Shape r1f32 = ShapeUtil::MakeShape(F32, {4});
  const Shape r2f32 = ShapeUtil::MakeShape(F32, {2, 4});

  // reshape(slice(param)) != 0
  // Needs 5 bytes
  auto cond_builder = HloComputation::Builder("WhileCond");
  HloInstruction* cond_param = cond_builder.AddInstruction(
      HloInstruction::CreateParameter(0, r1f32, "cond_param"));
  HloInstruction* slice =
      cond_builder.AddInstruction(HloInstruction::CreateSlice(
          ShapeUtil::MakeShape(F32, {1}), cond_param, {0}, {1}, {1}));
  HloInstruction* reshape =
      cond_builder.AddInstruction(HloInstruction::CreateReshape(r0f32, slice));
  HloInstruction* zero = cond_builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0)));
  HloInstruction* cond_comparison = cond_builder.AddInstruction(
      HloInstruction::CreateCompare(ShapeUtil::MakeShape(PRED, {}), reshape,
                                    zero, ComparisonDirection::kNe));
  auto cond_computation = module->AddEmbeddedComputation(cond_builder.Build());

  // param - 1
  // Needs 16 bytes
  auto body_builder = HloComputation::Builder("WhileBody");
  HloInstruction* body_param = body_builder.AddInstruction(
      HloInstruction::CreateParameter(0, r1f32, "body_param"));
  HloInstruction* one_vector =
      body_builder.AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::CreateR1<float>({1, 1, 1, 1})));
  HloInstruction* subtract =
      body_builder.AddInstruction(HloInstruction::CreateBinary(
          r1f32, HloOpcode::kSubtract, body_param, one_vector));
  auto body_computation = module->AddEmbeddedComputation(body_builder.Build());

  // transpose(matrix) + bcast(while)
  auto builder = HloComputation::Builder(TestName());
  HloInstruction* while_init =
      builder.AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::CreateR1<float>({1, 1, 1, 1})));
  // Creates 16 bytes, ignoring subcomputations
  HloInstruction* while_loop =
      builder.AddInstruction(HloInstruction::CreateWhile(
          r1f32, cond_computation, body_computation, while_init));

  // Creates 32 bytes and frees 16
  HloInstruction* bcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(r2f32, while_loop, {1}));

  HloInstruction* matrix = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR2<float>(
          {{1.0, 2.0, 3.0, 4.0}, {1.0, 2.0, 3.0, 4.0}})));
  // Creates 32 bytes
  HloInstruction* transpose = builder.AddInstruction(
      HloInstruction::CreateTranspose(r2f32, matrix, {0, 1}));

  // Creates 32 bytes and frees 64
  HloInstruction* add = builder.AddInstruction(
      HloInstruction::CreateBinary(r2f32, HloOpcode::kAdd, transpose, bcast));

  auto entry_computation = module->AddEntryComputation(builder.Build());

  HloSchedule schedule(module.get());
  std::vector<HloInstruction*> cond_vec = {cond_param, slice, reshape, zero,
                                           cond_comparison};
  std::vector<HloInstruction*> while_body_vec = {body_param, one_vector,
                                                 subtract};
  std::vector<HloInstruction*> entry_comp_vec = {while_init, while_loop, bcast,
                                                 matrix,     transpose,  add};
  schedule.set_sequence(cond_computation, cond_vec);
  schedule.set_sequence(body_computation, while_body_vec);
  schedule.set_sequence(entry_computation, entry_comp_vec);

  BufferValue::SizeFunction size_fn = [](const BufferValue& buffer) {
    return ShapeUtil::ByteSizeOf(buffer.shape());
  };

  std::unique_ptr<HloAliasAnalysis> alias_analysis =
      HloAliasAnalysis::Run(module.get(), &alias_info_).value();

  // HeapSimulator accounts for subcomputations. The output buffer is aliased,
  // so we don't double count.
  EXPECT_EQ(64, HeapSimulator::MinimumMemoryForComputation(
                    *entry_computation, schedule.sequence(entry_computation),
                    *alias_analysis, &alias_info_, &size_fn)
                    .value());
}

const char kAlloc[] = "Alloc";
const char kFree[] = "Free";
const char kShare[] = "Share";
const char kFinish[] = "Finish";

// CallSequence records a sequence of Alloc/Free/Finish calls.
using CallSequence = std::vector<std::pair<std::string, const HloValue*>>;

// HeapCallRecorder is a dummy heap algorithm that simply records its calls.
class HeapCallRecorder : public HeapAlgorithm<HloValue> {
 public:
  explicit HeapCallRecorder(CallSequence* calls) : calls_(calls) {}
  ~HeapCallRecorder() override = default;

  void Alloc(const HloValue* buffer, int64_t size) override {
    calls_->emplace_back(kAlloc, buffer);
    // Instead of assigning a real offset, we set the cardinality of the Alloc
    // call.  This isn't a valid assignment, but allows us to easily test for
    // buffer sharing.
    const int64_t offset = result_.chunk_map.size();
    result_.chunk_map.emplace(buffer, Chunk::FromOffsetSize(offset, size));
  }

  void ShareWith(const HloValue* buffer, const HloValue* shared,
                 int64_t size) override {
    calls_->emplace_back(kShare, buffer);
    // Instead of assigning a real offset, we set the cardinality of the Alloc
    // call.  This isn't a valid assignment, but allows us to easily test for
    // buffer sharing.
    const int64_t offset = result_.chunk_map[shared].offset;
    result_.chunk_map.emplace(buffer, Chunk::FromOffsetSize(offset, size));
  }
  void Free(const HloValue* buffer, int64_t size) override {
    calls_->emplace_back(kFree, buffer);
  }
  absl::StatusOr<Result> Finish() override {
    calls_->emplace_back(kFinish, nullptr);
    HeapSimulator::Result<HloValue> result;
    result.heap_size = result_.heap_size;
    result.heap_results.emplace_back(std::move(result_));
    return result;
  }

 private:
  CallSequence* calls_;
  HeapSimulator::HeapResult<HloValue> result_;
};

// HeapSimulatorTracker runs the heap simulator, recording the sequence of calls
// made to the underlying heap algorithm.  Tests compare the actual call
// sequence against an expected sequence.
class HeapSimulatorTracker {
 public:
  explicit HeapSimulatorTracker(
      std::unique_ptr<HloModule> module,
      const std::vector<HloInstruction*>& instruction_sequence,
      const std::vector<HloInstruction*>& must_alias_set = {},
      const AliasInfo* alias_info = nullptr) {
    module_ = std::move(module);
    if (alias_info == nullptr) {
      alias_info = &alias_info_;
    }
    Init(instruction_sequence, alias_info);
  }

  // Constructor for testing a single entry computation.
  explicit HeapSimulatorTracker(
      const std::string& name,
      std::unique_ptr<HloComputation> entry_computation,
      const std::vector<HloInstruction*>& instruction_sequence,
      const std::vector<HloInstruction*>& must_alias_set = {},
      const AliasInfo* alias_info = nullptr) {
    HloModuleConfig config;
    module_ = std::make_unique<HloModule>(name, config);
    module_->AddEntryComputation(std::move(entry_computation));
    if (alias_info == nullptr) {
      alias_info = &alias_info_;
    }
    Init(instruction_sequence, alias_info);
  }

  explicit HeapSimulatorTracker(const std::string& name) {
    HloModuleConfig config;
    module_ = std::make_unique<HloModule>(name, config);
  }

  // Similar to the single entry computation constructor above, but runs the
  // simulation over the entire module.
  void RunWholeModule(
      const std::vector<HloInstruction*>& full_module_sequence) {
    alias_analysis_ =
        HloAliasAnalysis::Run(module_.get(), &alias_info_).value();

    // Construct the module sequence grouped by computation.
    HloSchedule schedule(module_.get());
    absl::flat_hash_map<const HloInstruction*, int> reverse_position;
    for (int i = 0; i < full_module_sequence.size(); ++i) {
      HloInstruction* instruction = full_module_sequence[i];
      schedule.GetOrCreateSequence(instruction->parent())
          .push_back(instruction);
      reverse_position[instruction] = full_module_sequence.size() - i;
    }

    // Hack the size_fn so that it returns a decreasing value as we step through
    // the sequence. This lets us ensure the Alloc calls are in the sequence
    // order. The Free calls are sorted by BufferValue.id, which is at least
    // deterministic.
    BufferValue::SizeFunction size_fn =
        [&reverse_position](const BufferValue& buffer) {
          return reverse_position[buffer.instruction()];
        };
    auto algorithm = std::make_unique<HeapCallRecorder>(&actual_calls_);
    result_ = HeapSimulator::Run(std::move(algorithm), *module_, schedule,
                                 *alias_analysis_, &alias_info_, &size_fn)
                  .value();
  }

  HloModule* module() { return module_.get(); }

  // Returns the buffer defined at the given instruction and index.
  const HloValue* BufferAt(const HloInstruction* instruction,
                           const ShapeIndex& index) const {
    return &alias_analysis_->dataflow_analysis().GetUniqueValueAt(instruction,
                                                                  index);
  }

  int64_t OffsetAt(const HloInstruction* instruction, const ShapeIndex& index) {
    const HloValue* buffer = BufferAt(instruction, index);
    CHECK_EQ(1, result_.heap_results.size());
    return result_.heap_results.at(0).chunk_map.at(buffer).offset;
  }

  // Ensures the expected sequence of Alloc/Free/Finish calls was performed.
  void ExpectCallSequence(const CallSequence& expected) const {
    auto to_string = [](const CallSequence& sequence) {
      std::string output;
      for (int64_t i = 0; i < sequence.size(); ++i) {
        auto pair = sequence.at(i);
        absl::StrAppendFormat(&output, "%d", i);
        absl::StrAppendFormat(&output, " :%s", pair.first);
        if (pair.second != nullptr) {
          absl::StrAppendFormat(&output, " - %s{%s}\n",
                                pair.second->instruction()->name(),
                                pair.second->index().ToString());
        }
      }
      return output;
    };
    EXPECT_EQ(expected, actual_calls_) << "Expected:\n"
                                       << to_string(expected) << " \nActual:\n"
                                       << to_string(actual_calls_) << "\n";
  }

  // Ensures the buffers defined by the respective (instruction,index) pairs are
  // shared, relying on the unique offsets assigned in
  // HeapCallRecorder::Alloc.
  void ExpectSharedBuffers(const HloInstruction* instruction_a,
                           const ShapeIndex& index_a,
                           const HloInstruction* instruction_b,
                           const ShapeIndex& index_b) {
    int64_t offset_a = OffsetAt(instruction_a, index_a);
    int64_t offset_b = OffsetAt(instruction_b, index_b);
    EXPECT_EQ(offset_a, offset_b);
  }

 private:
  void Init(const std::vector<HloInstruction*>& instruction_sequence,
            const AliasInfo* alias_info) {
    // Since we're only tracking the sequence of Alloc/Free calls, the actual
    // size of the buffers doesn't matter, so we always return 0.  We rely on
    // the secondary sorting criteria of DecreasingSizeRunsHeap to sort calls
    // by buffer id, for determinism in the tests.
    BufferValue::SizeFunction zero_size = [](const BufferValue& buffer) {
      return 0;
    };
    auto algorithm = std::make_unique<HeapCallRecorder>(&actual_calls_);

    alias_analysis_ = HloAliasAnalysis::Run(module_.get(), alias_info).value();

    HeapSimulator::Options options;

    result_ =
        HeapSimulator::Run(std::move(algorithm), *module_->entry_computation(),
                           HloInstructionSequence(instruction_sequence),
                           *alias_analysis_, &alias_info_, &zero_size, options)
            .value();
  }

  std::unique_ptr<HloModule> module_;
  std::unique_ptr<HloAliasAnalysis> alias_analysis_;
  AliasInfo alias_info_;
  CallSequence actual_calls_;
  HeapSimulator::Result<HloValue> result_;
};

class HeapSimulatorTest : public HloHardwareIndependentTestBase {
 protected:
  HeapSimulatorTest() = default;
  ~HeapSimulatorTest() override = default;

  // Shapes for use in the examples.
  Shape f32scalar_ = ShapeUtil::MakeShape(xla::F32, {});
  Shape f32vec4_ = ShapeUtil::MakeShape(F32, {4});
  AliasInfo alias_info_;
};

TEST_F(HeapSimulatorTest, ScalarConstant) {
  auto builder = HloComputation::Builder(TestName());
  auto const0 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0)));

  // Constants aren't assigned.  See b/32248867
  HeapSimulatorTracker tracker(TestName(), builder.Build(), {const0});
  tracker.ExpectCallSequence({{kFinish, nullptr}});
}

TEST_F(HeapSimulatorTest, OneParam) {
  auto builder = HloComputation::Builder(TestName());
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32scalar_, "param0"));

  // A single parameter which is also the output.
  HeapSimulatorTracker tracker(TestName(), builder.Build(), {param0});
  tracker.ExpectCallSequence({
      {kAlloc, tracker.BufferAt(param0, {})},
      {kFree, tracker.BufferAt(param0, {})},
      {kFinish, nullptr},
  });
}

TEST_F(HeapSimulatorTest, Multiply) {
  auto builder = HloComputation::Builder(TestName());
  auto paramA = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32scalar_, "paramA"));
  auto paramX = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32vec4_, "paramX"));
  auto mul = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec4_, HloOpcode::kMultiply, paramA, paramX));

  // We must keep all parameters and outputs.
  HeapSimulatorTracker tracker(TestName(), builder.Build(),
                               {paramA, paramX, mul});
  tracker.ExpectCallSequence({
      {kAlloc, tracker.BufferAt(paramA, {})},
      {kAlloc, tracker.BufferAt(paramX, {})},
      {kAlloc, tracker.BufferAt(mul, {})},
      // All params and outputs are freed at the end.
      {kFree, tracker.BufferAt(paramA, {})},
      {kFree, tracker.BufferAt(paramX, {})},
      {kFree, tracker.BufferAt(mul, {})},
      {kFinish, nullptr},
  });
}

TEST_F(HeapSimulatorTest, MultiplyAdd) {
  auto builder = HloComputation::Builder(TestName());
  auto paramA = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32scalar_, "paramA"));
  auto paramX = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32vec4_, "paramX"));
  auto paramY = builder.AddInstruction(
      HloInstruction::CreateParameter(2, f32vec4_, "paramY"));
  auto mul = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec4_, HloOpcode::kMultiply, paramA, paramX));
  auto add = builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec4_, HloOpcode::kAdd, mul, paramY));

  // The buffer for add is the output, and it's shared with the buffer for
  // mul.
  HeapSimulatorTracker tracker(TestName(), builder.Build(),
                               {paramA, paramX, mul, paramY, add});
  tracker.ExpectCallSequence({
      {kAlloc, tracker.BufferAt(paramA, {})},
      {kAlloc, tracker.BufferAt(paramX, {})},
      {kAlloc, tracker.BufferAt(paramY, {})},
      {kAlloc, tracker.BufferAt(mul, {})},
      {kFree, tracker.BufferAt(mul, {})},
      {kShare, tracker.BufferAt(add, {})},
      // All params and outputs are freed at the end.
      {kFree, tracker.BufferAt(paramA, {})},
      {kFree, tracker.BufferAt(paramX, {})},
      {kFree, tracker.BufferAt(paramY, {})},
      {kFree, tracker.BufferAt(add, {})},
      {kFinish, nullptr},
  });
  tracker.ExpectSharedBuffers(add, {}, mul, {});
}

TEST_F(HeapSimulatorTest,
       CannotShareOperandWhenSecondaryBitcastPositionCannotShare) {
  const char* const hlo_text = R"(
HloModule CannotShareOperandWhenSecondaryBitcastPositionCannotShare

fused_add {
  p0 = f32[4] parameter(0)
  p1 = f32[1,4] parameter(1)
  rev = f32[1,4] reverse(p1), dimensions={1}
  bc_rev = f32[4] bitcast(rev)
  ROOT add = f32[4] add(p0, bc_rev)
}

ENTRY main {
  param = f32[4] parameter(0)
  mul = f32[4] negate(param)
  bc = f32[1,4] bitcast(mul)
  fusion = f32[4] fusion(mul, bc), kind=kLoop, calls=fused_add
  ROOT out = f32[4] exponential(fusion)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  HloInstruction* param = FindInstruction(module.get(), "param");
  HloInstruction* mul = FindInstruction(module.get(), "mul");
  HloInstruction* bc = FindInstruction(module.get(), "bc");
  HloInstruction* fusion = FindInstruction(module.get(), "fusion");
  HloInstruction* out = FindInstruction(module.get(), "out");

  HeapSimulatorTracker tracker(std::move(module),
                               {param, mul, bc, fusion, out});
  EXPECT_NE(tracker.OffsetAt(mul, {}), tracker.OffsetAt(fusion, {}));
  EXPECT_EQ(tracker.OffsetAt(fusion, {}), tracker.OffsetAt(out, {}));
}

class CanShareWithSameShapeAliasInfo : public AliasInfo {
 public:
  std::optional<bool> MayAlias(const HloInstruction* operand, const ShapeIndex&,
                               const HloInstruction* instr,
                               const ShapeIndex& user_index) const override {
    return instr->opcode() == HloOpcode::kFusion &&
           operand->shape().IsArray() &&
           ShapeUtil::Equal(operand->shape(),
                            ShapeUtil::GetSubshape(instr->shape(), user_index));
  }
};

TEST_F(HeapSimulatorTest, FusionOutputsOnlyShareOnce) {
  // Test that only one output of a fusion node will be shared with its operand.
  HloModuleConfig config;
  auto module = std::make_unique<HloModule>(TestName(), config);

  auto builder = HloComputation::Builder(TestName());
  auto paramA = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec4_, "paramA"));
  auto negate = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec4_, HloOpcode::kNegate, paramA));

  // The fusion node has two outputs, both are eligible for being reused with
  // operand.
  auto fusion_builder = HloComputation::Builder("simple_two_way_forwarding");
  {
    auto param = fusion_builder.AddInstruction(
        HloInstruction::CreateParameter(0, f32vec4_, "x"));
    fusion_builder.AddInstruction(HloInstruction::CreateTuple({param, param}));
  }
  auto fusion_computation =
      module->AddEmbeddedComputation(fusion_builder.Build());

  auto fusion = builder.AddInstruction(HloInstruction::CreateFusion(
      ShapeUtil::MakeTupleShape({f32vec4_, f32vec4_}),
      HloInstruction::FusionKind::kLoop, {negate}, fusion_computation));

  auto element0 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(f32scalar_, fusion, 0));

  auto element1 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(f32scalar_, fusion, 1));

  auto negate0 = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec4_, HloOpcode::kNegate, element0));
  auto negate1 = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec4_, HloOpcode::kNegate, element1));

  builder.AddInstruction(HloInstruction::CreateBinary(f32vec4_, HloOpcode::kAdd,
                                                      negate0, negate1));

  module->AddEntryComputation(builder.Build());
  CanShareWithSameShapeAliasInfo alias_info;
  HeapSimulatorTracker tracker(
      std::move(module),
      {paramA, negate, fusion, element0, element1, negate0, negate1}, {},
      &alias_info);
  tracker.ExpectCallSequence({
      {kAlloc, tracker.BufferAt(paramA, {})},
      {kAlloc, tracker.BufferAt(negate, {})},
      {kAlloc, tracker.BufferAt(fusion, {})},
      {kFree, tracker.BufferAt(negate, {})},
      {kShare, tracker.BufferAt(fusion, {0})},
      {kAlloc, tracker.BufferAt(fusion, {1})},
      {kFree, tracker.BufferAt(fusion, {})},
      {kAlloc, tracker.BufferAt(negate0, {})},
      {kFree, tracker.BufferAt(fusion, {0})},
      {kFree, tracker.BufferAt(negate0, {})},
      {kAlloc, tracker.BufferAt(negate1, {})},
      {kFree, tracker.BufferAt(fusion, {1})},
      {kFree, tracker.BufferAt(negate1, {})},
      {kFree, tracker.BufferAt(paramA, {})},
      {kFinish, nullptr},
  });
}

class FusionCanAlwaysShareAliasInfo : public AliasInfo {
 public:
  std::optional<bool> MayAlias(const HloInstruction* operand, const ShapeIndex&,
                               const HloInstruction* instr,
                               const ShapeIndex& user_index) const override {
    return instr->opcode() == HloOpcode::kFusion;
  }
};

TEST_F(HeapSimulatorTest, FusionOutputsOnlyShareOnceOutputShortLived) {
  // Test that only one output of a fusion node will be shared with its operand.
  // This variant of the test has a fusion node that dies immediately.
  HloModuleConfig config;
  auto module = std::make_unique<HloModule>(TestName(), config);

  auto builder = HloComputation::Builder(TestName());
  auto paramA = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec4_, "paramA"));
  auto negate = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec4_, HloOpcode::kNegate, paramA));

  // The fusion node has two outputs, both are eligible for being reused with
  // operand.
  auto fusion_builder = HloComputation::Builder("simple_two_way_forwarding");
  {
    auto param = fusion_builder.AddInstruction(
        HloInstruction::CreateParameter(0, f32vec4_, "x"));
    fusion_builder.AddInstruction(HloInstruction::CreateTuple({param, param}));
  }
  auto fusion_computation =
      module->AddEmbeddedComputation(fusion_builder.Build());

  auto fusion = builder.AddInstruction(HloInstruction::CreateFusion(
      ShapeUtil::MakeTupleShape({f32vec4_, f32vec4_}),
      HloInstruction::FusionKind::kLoop, {negate}, fusion_computation));

  auto element1 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(f32scalar_, fusion, 1));

  auto negate1 = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec4_, HloOpcode::kNegate, element1));

  module->AddEntryComputation(builder.Build());
  FusionCanAlwaysShareAliasInfo alias_info;
  HeapSimulatorTracker tracker(std::move(module),
                               {paramA, negate, fusion, element1, negate1}, {},
                               &alias_info);
  tracker.ExpectCallSequence({
      {kAlloc, tracker.BufferAt(paramA, {})},
      {kAlloc, tracker.BufferAt(negate, {})},
      {kFree, tracker.BufferAt(negate, {})},
      {kShare, tracker.BufferAt(fusion, {0})},
      {kAlloc, tracker.BufferAt(fusion, {})},
      {kAlloc, tracker.BufferAt(fusion, {1})},
      {kFree, tracker.BufferAt(fusion, {0})},
      {kFree, tracker.BufferAt(fusion, {})},
      {kAlloc, tracker.BufferAt(negate1, {})},
      {kFree, tracker.BufferAt(fusion, {1})},
      {kFree, tracker.BufferAt(paramA, {})},
      {kFree, tracker.BufferAt(negate1, {})},
      {kFinish, nullptr},
  });
}

TEST_F(HeapSimulatorTest, BufferReusedOnce) {
  HeapSimulatorTracker tracker(TestName());
  auto builder = HloComputation::Builder(TestName());

  HloComputation::Builder fusion_builder("fusion");
  {
    HloComputation::Builder& builder = fusion_builder;
    auto* a_param = builder.AddInstruction(HloInstruction::CreateParameter(
        /*parameter_number=*/0, f32vec4_, "A"));
    auto exp = builder.AddInstruction(
        HloInstruction::CreateUnary(f32vec4_, HloOpcode::kExp, a_param));
    auto neg = builder.AddInstruction(
        HloInstruction::CreateUnary(f32vec4_, HloOpcode::kNegate, a_param));

    builder.AddInstruction(HloInstruction::CreateTuple({exp, neg}));
  }
  auto fusion_computation =
      tracker.module()->AddEmbeddedComputation(fusion_builder.Build());
  auto a_param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32vec4_, "paramA"));
  auto neg = builder.AddInstruction(
      HloInstruction::CreateUnary(f32vec4_, HloOpcode::kNegate, a_param));
  auto fusion = builder.AddInstruction(HloInstruction::CreateFusion(
      ShapeUtil::MakeTupleShape({f32vec4_, f32vec4_}),
      HloInstruction::FusionKind::kLoop, {neg}, fusion_computation));
  tracker.module()->AddEntryComputation(builder.Build());

  tracker.RunWholeModule({a_param, neg, fusion});

  auto neg_buffer = tracker.OffsetAt(neg, {});
  int64_t output_buffer_0 = tracker.OffsetAt(fusion, {0});
  int64_t output_buffer_1 = tracker.OffsetAt(fusion, {1});
  // Only one buffer should be shared.
  EXPECT_TRUE((neg_buffer == output_buffer_0) ^
              (neg_buffer == output_buffer_1));
}

TEST_F(HeapSimulatorTest, MultiplyDot) {
  auto builder = HloComputation::Builder(TestName());
  auto paramA = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32scalar_, "paramA"));
  auto paramX = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32vec4_, "paramX"));
  auto paramY = builder.AddInstruction(
      HloInstruction::CreateParameter(2, f32scalar_, "paramY"));
  auto mul = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec4_, HloOpcode::kMultiply, paramA, paramX));
  DotDimensionNumbers dot_dnums;
  dot_dnums.add_lhs_contracting_dimensions(1);
  dot_dnums.add_rhs_contracting_dimensions(0);
  auto dot = builder.AddInstruction(HloInstruction::CreateDot(
      f32vec4_, mul, paramY, dot_dnums, DefaultPrecisionConfig(2)));

  // The buffer for dot is the output, and it cannot be shared with the buffer
  // for mul, since dot isn't elementwise.
  HeapSimulatorTracker tracker(TestName(), builder.Build(),
                               {paramA, paramX, mul, paramY, dot});
  tracker.ExpectCallSequence({
      {kAlloc, tracker.BufferAt(paramA, {})},
      {kAlloc, tracker.BufferAt(paramX, {})},
      {kAlloc, tracker.BufferAt(paramY, {})},
      {kAlloc, tracker.BufferAt(mul, {})},
      {kAlloc, tracker.BufferAt(dot, {})},
      // All params and outputs are freed at the end.
      {kFree, tracker.BufferAt(mul, {})},
      {kFree, tracker.BufferAt(paramA, {})},
      {kFree, tracker.BufferAt(paramX, {})},
      {kFree, tracker.BufferAt(paramY, {})},
      {kFree, tracker.BufferAt(dot, {})},
      {kFinish, nullptr},
  });
}

TEST_F(HeapSimulatorTest, MultiplyDotAdd) {
  auto builder = HloComputation::Builder(TestName());
  auto paramA = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32scalar_, "paramA"));
  auto paramX = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32vec4_, "paramX"));
  auto paramY = builder.AddInstruction(
      HloInstruction::CreateParameter(2, f32scalar_, "paramY"));
  auto mul = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec4_, HloOpcode::kMultiply, paramA, paramX));
  DotDimensionNumbers dot_dnums;
  dot_dnums.add_lhs_contracting_dimensions(1);
  dot_dnums.add_rhs_contracting_dimensions(0);
  auto dot = builder.AddInstruction(HloInstruction::CreateDot(
      f32vec4_, mul, paramY, dot_dnums, DefaultPrecisionConfig(2)));
  auto add = builder.AddInstruction(
      HloInstruction::CreateBinary(f32vec4_, HloOpcode::kAdd, dot, paramA));

  // The buffer for add is the output, and it's shared with the buffer for
  // dot.
  HeapSimulatorTracker tracker(TestName(), builder.Build(),
                               {paramA, paramX, mul, paramY, dot, add});
  tracker.ExpectCallSequence({
      {kAlloc, tracker.BufferAt(paramA, {})},
      {kAlloc, tracker.BufferAt(paramX, {})},
      {kAlloc, tracker.BufferAt(paramY, {})},
      {kAlloc, tracker.BufferAt(mul, {})},
      {kAlloc, tracker.BufferAt(dot, {})},
      {kFree, tracker.BufferAt(mul, {})},
      {kFree, tracker.BufferAt(dot, {})},
      {kShare, tracker.BufferAt(add, {})},
      // All params and outputs are freed at the end.
      {kFree, tracker.BufferAt(paramA, {})},
      {kFree, tracker.BufferAt(paramX, {})},
      {kFree, tracker.BufferAt(paramY, {})},
      {kFree, tracker.BufferAt(add, {})},
      {kFinish, nullptr},
  });
  tracker.ExpectSharedBuffers(add, {}, dot, {});
}

TEST_F(HeapSimulatorTest, MultiplyDotDot) {
  auto builder = HloComputation::Builder(TestName());
  auto paramA = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32scalar_, "paramA"));
  auto paramX = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32vec4_, "paramX"));
  auto paramY = builder.AddInstruction(
      HloInstruction::CreateParameter(2, f32scalar_, "paramY"));
  auto mul = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec4_, HloOpcode::kMultiply, paramA, paramX));
  DotDimensionNumbers dot_dnums;
  dot_dnums.add_lhs_contracting_dimensions(1);
  dot_dnums.add_rhs_contracting_dimensions(0);
  auto dot0 = builder.AddInstruction(HloInstruction::CreateDot(
      f32vec4_, mul, paramY, dot_dnums, DefaultPrecisionConfig(2)));
  auto dot1 = builder.AddInstruction(HloInstruction::CreateDot(
      f32vec4_, dot0, paramY, dot_dnums, DefaultPrecisionConfig(2)));

  // The buffer for dot1 is the output.  No buffers can be shared.  The buffer
  // for mul is freed before the end, since it's no longer used after dot0
  // finishes.
  HeapSimulatorTracker tracker(TestName(), builder.Build(),
                               {paramA, paramX, mul, paramY, dot0, dot1});
  tracker.ExpectCallSequence({
      {kAlloc, tracker.BufferAt(paramA, {})},
      {kAlloc, tracker.BufferAt(paramX, {})},
      {kAlloc, tracker.BufferAt(paramY, {})},
      {kAlloc, tracker.BufferAt(mul, {})},
      {kAlloc, tracker.BufferAt(dot0, {})},
      {kFree, tracker.BufferAt(mul, {})},  // mul no longer used
      {kAlloc, tracker.BufferAt(dot1, {})},
      {kFree, tracker.BufferAt(dot0, {})},
      // All params and outputs are freed at the end.
      {kFree, tracker.BufferAt(paramA, {})},
      {kFree, tracker.BufferAt(paramX, {})},
      {kFree, tracker.BufferAt(paramY, {})},
      {kFree, tracker.BufferAt(dot1, {})},
      {kFinish, nullptr},
  });
}

TEST_F(HeapSimulatorTest, MultiplyDotDotTuple) {
  auto builder = HloComputation::Builder(TestName());
  auto paramA = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32scalar_, "paramA"));
  auto paramX = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32vec4_, "paramX"));
  auto paramY = builder.AddInstruction(
      HloInstruction::CreateParameter(2, f32scalar_, "paramY"));
  auto mul = builder.AddInstruction(HloInstruction::CreateBinary(
      f32vec4_, HloOpcode::kMultiply, paramA, paramX));
  DotDimensionNumbers dot_dnums;
  dot_dnums.add_lhs_contracting_dimensions(1);
  dot_dnums.add_rhs_contracting_dimensions(0);
  auto dot0 = builder.AddInstruction(HloInstruction::CreateDot(
      f32vec4_, mul, paramY, dot_dnums, DefaultPrecisionConfig(2)));
  auto dot1 = builder.AddInstruction(HloInstruction::CreateDot(
      f32vec4_, dot0, paramY, dot_dnums, DefaultPrecisionConfig(2)));
  auto tuple =
      builder.AddInstruction(HloInstruction::CreateTuple({dot0, dot1}));

  // The buffers for dot0, dot1 and tuple are the output.  No buffers can be
  // shared.  The buffer for mul is freed before the end, since it's no longer
  // used after dot0 finishes.
  HeapSimulatorTracker tracker(
      TestName(), builder.Build(),
      {paramA, paramX, mul, paramY, dot0, dot1, tuple});
  tracker.ExpectCallSequence({
      {kAlloc, tracker.BufferAt(paramA, {})},
      {kAlloc, tracker.BufferAt(paramX, {})},
      {kAlloc, tracker.BufferAt(paramY, {})},
      {kAlloc, tracker.BufferAt(mul, {})},
      {kAlloc, tracker.BufferAt(dot0, {})},
      {kFree, tracker.BufferAt(mul, {})},  // mul no longer used
      {kAlloc, tracker.BufferAt(dot1, {})},
      {kAlloc, tracker.BufferAt(tuple, {})},
      // All params and outputs are freed at the end.
      {kFree, tracker.BufferAt(paramA, {})},
      {kFree, tracker.BufferAt(paramX, {})},
      {kFree, tracker.BufferAt(paramY, {})},
      {kFree, tracker.BufferAt(dot0, {})},
      {kFree, tracker.BufferAt(dot1, {})},
      {kFree, tracker.BufferAt(tuple, {})},
      {kFinish, nullptr},
  });
}

TEST_F(HeapSimulatorTest, IndependentTupleElements) {
  auto builder = HloComputation::Builder(TestName());
  auto paramA = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32scalar_, "paramA"));
  auto paramB = builder.AddInstruction(
      HloInstruction::CreateParameter(1, f32scalar_, "paramB"));
  auto mul = builder.AddInstruction(HloInstruction::CreateBinary(
      f32scalar_, HloOpcode::kMultiply, paramA, paramB));
  auto add = builder.AddInstruction(HloInstruction::CreateBinary(
      f32scalar_, HloOpcode::kAdd, paramA, paramB));
  auto tuple = builder.AddInstruction(HloInstruction::CreateTuple({mul, add}));
  auto element0 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(f32scalar_, tuple, 0));
  auto broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(f32vec4_, element0, {0}));
  auto sub = builder.AddInstruction(HloInstruction::CreateBinary(
      f32scalar_, HloOpcode::kSubtract, paramA, paramB));
  auto element1 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(f32scalar_, tuple, 1));
  auto output = builder.AddInstruction(
      HloInstruction::CreateTuple({broadcast, sub, element1}));

  HeapSimulatorTracker tracker(TestName(), builder.Build(),
                               {paramA, paramB, mul, add, tuple, element0,
                                broadcast, sub, element1, output});
  tracker.ExpectCallSequence({
      {kAlloc, tracker.BufferAt(paramA, {})},
      {kAlloc, tracker.BufferAt(paramB, {})},
      {kAlloc, tracker.BufferAt(mul, {})},
      {kAlloc, tracker.BufferAt(add, {})},
      {kAlloc, tracker.BufferAt(tuple, {})},
      {kAlloc, tracker.BufferAt(broadcast, {})},
      // The mul can be freed right after the broadcast happens, even though
      // The other GetTupleElement is still alive.
      {kFree, tracker.BufferAt(mul, {})},
      {kAlloc, tracker.BufferAt(sub, {})},
      // The temporary tuple is now dead.
      {kFree, tracker.BufferAt(tuple, {})},
      {kAlloc, tracker.BufferAt(output, {})},
      // All params and outputs are freed at the end.
      {kFree, tracker.BufferAt(paramA, {})},
      {kFree, tracker.BufferAt(paramB, {})},
      {kFree, tracker.BufferAt(add, {})},
      {kFree, tracker.BufferAt(broadcast, {})},
      {kFree, tracker.BufferAt(sub, {})},
      {kFree, tracker.BufferAt(output, {})},
      {kFinish, nullptr},
  });
}

TEST_F(HeapSimulatorTest, WholeModule) {
  HeapSimulatorTracker tracker(TestName());

  const Shape scalar_shape = ShapeUtil::MakeShape(xla::F32, {});
  const Shape tuple_shape =
      ShapeUtil::MakeTupleShape({scalar_shape, scalar_shape});

  auto cond_builder = HloComputation::Builder("WhileCond");
  HloInstruction* cond_param = cond_builder.AddInstruction(
      HloInstruction::CreateParameter(0, tuple_shape, "cond_param"));
  HloInstruction* cond_iter = cond_builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape, cond_param, 0));
  HloInstruction* cond_data = cond_builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape, cond_param, 1));
  HloInstruction* cond_lt = cond_builder.AddInstruction(
      HloInstruction::CreateCompare(ShapeUtil::MakeShape(PRED, {}), cond_iter,
                                    cond_data, ComparisonDirection::kLt));
  HloComputation* cond_computation =
      tracker.module()->AddEmbeddedComputation(cond_builder.Build());

  auto body_builder = HloComputation::Builder("WhileBody");
  HloInstruction* body_param = body_builder.AddInstruction(
      HloInstruction::CreateParameter(0, tuple_shape, "body_param"));
  HloComputation* body_computation =
      tracker.module()->AddEmbeddedComputation(body_builder.Build());

  auto builder = HloComputation::Builder(TestName());
  HloInstruction* param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, tuple_shape, "param"));
  HloInstruction* while_op = builder.AddInstruction(HloInstruction::CreateWhile(
      tuple_shape, cond_computation, body_computation, param));
  tracker.module()->AddEntryComputation(builder.Build());

  tracker.RunWholeModule(
      {param, while_op, body_param, cond_param, cond_iter, cond_data, cond_lt});
  tracker.ExpectCallSequence({
      // The entry computation param and while_op are allocated first.
      {kAlloc, tracker.BufferAt(param, {})},
      {kAlloc, tracker.BufferAt(param, {0})},
      {kAlloc, tracker.BufferAt(param, {1})},

      // Now the final cond less-than buffer is allocated.
      {kAlloc, tracker.BufferAt(cond_lt, {})},

      // The order of the remaining Free calls is based on the BufferValue.id,
      // which is deterministic, but not obvious.
      {kFree, tracker.BufferAt(cond_lt, {})},
      {kFree, tracker.BufferAt(param, {})},
      {kFree, tracker.BufferAt(param, {0})},
      {kFree, tracker.BufferAt(param, {1})},
      {kFinish, nullptr},
  });
}

TEST_F(HeapSimulatorTest, AsyncCallImplicitSharding) {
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
  ASSERT_OK_AND_ASSIGN(auto alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  BufferValue::SizeFunction size_fn = [](const BufferValue& buffer) -> int64_t {
    const Shape& shape = buffer.shape();
    if (!shape.IsArray()) {
      return 0;
    }
    return ShapeUtil::ByteSizeOf(shape);
  };
  auto algorithm = std::make_unique<GlobalDecreasingSizeBestFitHeap<HloValue>>(
      /*alignment=*/1);

  HeapSimulator::Result<HloValue> result =
      HeapSimulator::Run(std::move(algorithm), *module, module->schedule(),
                         *alias_analysis, &alias_info_, &size_fn)
          .value();
  for (const auto& [value, chunk] : result.heap_results[0].chunk_map) {
    if (value->instruction()->name() == "dynamic-update-slice") {
      EXPECT_EQ(chunk.size, 32);
    }
  }
}

// Base class for heap algorithm tests.
class HeapAlgorithmTestBase : public ::testing::Test {
 protected:
  HeapAlgorithmTestBase() : builder_("heap_simulator_test") {
    buffer_a_ = DummyBufferValue();
    buffer_b_ = DummyBufferValue();
    buffer_c_ = DummyBufferValue();
    buffer_d_ = DummyBufferValue();
    buffer_e_ = DummyBufferValue();
    buffer_f_ = DummyBufferValue();
    buffer_g_ = DummyBufferValue();
    buffer_h_ = DummyBufferValue();
    buffer_i_ = DummyBufferValue();
  }
  ~HeapAlgorithmTestBase() override = default;

  const HloValue* buffer_a_;
  const HloValue* buffer_b_;
  const HloValue* buffer_c_;
  const HloValue* buffer_d_;
  const HloValue* buffer_e_;
  const HloValue* buffer_f_;
  const HloValue* buffer_g_;
  const HloValue* buffer_h_;
  const HloValue* buffer_i_;

  // Create a dummy HloValue to pass to the heap algorithm.
  const HloValue* DummyBufferValue() {
    const HloValue::Id id = buffers_.size();
    auto const0 = builder_.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0)));
    buffers_.emplace_back(std::make_unique<HloValue>(id, const0, ShapeIndex{}));
    return buffers_.back().get();
  }

 private:
  friend class GlobalDecreasingSizeBestFitHeapBenchmark;
  friend class ConstrainedGlobalDecreasingSizeBestFitHeapBenchmark;

  HloComputation::Builder builder_;
  std::vector<std::unique_ptr<HloValue>> buffers_;
};

class NoFragmentationStatsHeapTest : public HeapAlgorithmTestBase {};

TEST_F(NoFragmentationStatsHeapTest, Empty) {
  NoFragmentationStatsHeap<HloValue> heap;
  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> result,
                       heap.Finish());
  EXPECT_EQ(0, result.heap_size);
}

TEST_F(NoFragmentationStatsHeapTest, Simple) {
  NoFragmentationStatsHeap<HloValue> heap;
  heap.Alloc(buffer_a_, 10);
  heap.Alloc(buffer_b_, 20);
  heap.Alloc(buffer_c_, 30);
  heap.Alloc(buffer_d_, 30);
  heap.Free(buffer_a_, 10);
  heap.Free(buffer_b_, 20);
  heap.Free(buffer_c_, 30);
  heap.Free(buffer_d_, 30);
  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> result,
                       heap.Finish());
  EXPECT_EQ(90, result.heap_size);
}

TEST_F(NoFragmentationStatsHeapTest, Mixed) {
  NoFragmentationStatsHeap<HloValue> heap;
  heap.Alloc(buffer_a_, 10);  // max: A

  heap.Alloc(buffer_b_, 20);  // max: A+B
  heap.Free(buffer_b_, 20);

  heap.Alloc(buffer_c_, 30);  // max: A+C
  heap.Free(buffer_c_, 30);

  heap.Alloc(buffer_d_, 5);  // max: A+C
  heap.Free(buffer_d_, 5);

  heap.Free(buffer_a_, 10);
  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> result,
                       heap.Finish());
  EXPECT_EQ(40, result.heap_size);
}

class GlobalDecreasingSizeBestFitHeapTest : public HeapAlgorithmTestBase {};

TEST_F(GlobalDecreasingSizeBestFitHeapTest, Empty) {
  GlobalDecreasingSizeBestFitHeap<HloValue> heap(/*alignment=*/1);
  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> result,
                       heap.Finish());
  EXPECT_EQ(0, result.heap_size);
  EXPECT_EQ(1, result.heap_results.size());
  EXPECT_EQ(0, result.heap_results.at(0).chunk_map.size());
}

TEST_F(GlobalDecreasingSizeBestFitHeapTest, DecreasingSize) {
  // space
  //   ^
  //   |  +---a---+
  //   |      +-------+
  //   |      +---c---+
  //   |    +-------+
  //   |    |   b   |
  //   |    +-------+
  //   |         +-------+
  //   |         |       |
  //   |         |   d   |
  //   |         +-------+
  //   -----------------> time
  GlobalDecreasingSizeBestFitHeap<HloValue> heap(/*alignment=*/1);
  heap.Alloc(buffer_a_, 10);
  heap.Alloc(buffer_b_, 30);
  heap.Alloc(buffer_c_, 20);
  heap.Alloc(buffer_d_, 40);
  heap.Free(buffer_a_, 10);
  heap.Free(buffer_b_, 30);
  heap.Free(buffer_c_, 20);
  heap.Free(buffer_d_, 40);

  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> results,
                       heap.Finish());
  EXPECT_EQ(1, results.heap_results.size());
  const HeapSimulator::HeapResult<HloValue>& result =
      results.heap_results.at(0);
  EXPECT_EQ(100, result.heap_size);
  EXPECT_EQ(10, result.chunk_map.at(buffer_a_).size);
  EXPECT_EQ(30, result.chunk_map.at(buffer_b_).size);
  EXPECT_EQ(20, result.chunk_map.at(buffer_c_).size);
  EXPECT_EQ(40, result.chunk_map.at(buffer_d_).size);

  EXPECT_EQ(90, result.chunk_map.at(buffer_a_).offset);
  EXPECT_EQ(40, result.chunk_map.at(buffer_b_).offset);
  EXPECT_EQ(70, result.chunk_map.at(buffer_c_).offset);
  EXPECT_EQ(0, result.chunk_map.at(buffer_d_).offset);
}

TEST_F(GlobalDecreasingSizeBestFitHeapTest, DecreasingSizeWithAlignment) {
  // space
  //   ^
  //   |      +-------+
  //   |      +---b---+
  //   |            +-------+
  //   |            |       |
  //   |            |   d   |
  //   |  +---a---+ +-------+
  //   |
  //   |         +-------+
  //   |         |       |
  //   |         |   c   |
  //   |         |       |
  //   |         +-------+
  //   ---------------------> time
  GlobalDecreasingSizeBestFitHeap<HloValue> heap(/*alignment=*/20);
  heap.Alloc(buffer_a_, 10);
  heap.Alloc(buffer_b_, 20);
  heap.Alloc(buffer_c_, 50);
  heap.Free(buffer_a_, 10);
  heap.Alloc(buffer_d_, 40);
  heap.Free(buffer_b_, 20);
  heap.Free(buffer_c_, 50);
  heap.Free(buffer_d_, 40);

  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> results,
                       heap.Finish());
  EXPECT_EQ(1, results.heap_results.size());
  const HeapSimulator::HeapResult<HloValue>& result =
      results.heap_results.at(0);
  EXPECT_EQ(120, result.heap_size);
  EXPECT_EQ(10, result.chunk_map.at(buffer_a_).size);
  EXPECT_EQ(20, result.chunk_map.at(buffer_b_).size);
  EXPECT_EQ(50, result.chunk_map.at(buffer_c_).size);
  EXPECT_EQ(40, result.chunk_map.at(buffer_d_).size);

  EXPECT_EQ(60, result.chunk_map.at(buffer_a_).offset);
  EXPECT_EQ(100, result.chunk_map.at(buffer_b_).offset);
  EXPECT_EQ(0, result.chunk_map.at(buffer_c_).offset);
  EXPECT_EQ(60, result.chunk_map.at(buffer_d_).offset);
}

TEST_F(GlobalDecreasingSizeBestFitHeapTest, BestFit) {
  // space
  //   ^
  //   |    +-------+
  //   |    +---b---+
  //   |         +-------+
  //   |         |   d   |
  //   | +--a--+ +-------+
  //   |      +-------+
  //   |      |       |
  //   |      |   c   |
  //   |      +-------+
  //   |           +-------+
  //   |           |       |
  //   |           |   e   |
  //   |           |       |
  //   |           +-------+
  //   ---------------------> time
  GlobalDecreasingSizeBestFitHeap<HloValue> heap(/*alignment=*/1);
  heap.Alloc(buffer_a_, 10);
  heap.Alloc(buffer_b_, 20);
  heap.Alloc(buffer_c_, 40);
  heap.Free(buffer_a_, 10);
  heap.Alloc(buffer_d_, 30);
  heap.Alloc(buffer_e_, 50);
  heap.Free(buffer_b_, 20);
  heap.Free(buffer_c_, 40);
  heap.Free(buffer_d_, 30);
  heap.Free(buffer_e_, 50);

  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> results,
                       heap.Finish());
  EXPECT_EQ(1, results.heap_results.size());
  const HeapSimulator::HeapResult<HloValue>& result =
      results.heap_results.at(0);
  EXPECT_EQ(140, result.heap_size);
  EXPECT_EQ(10, result.chunk_map.at(buffer_a_).size);
  EXPECT_EQ(20, result.chunk_map.at(buffer_b_).size);
  EXPECT_EQ(40, result.chunk_map.at(buffer_c_).size);
  EXPECT_EQ(30, result.chunk_map.at(buffer_d_).size);
  EXPECT_EQ(50, result.chunk_map.at(buffer_e_).size);

  EXPECT_EQ(90, result.chunk_map.at(buffer_a_).offset);
  EXPECT_EQ(120, result.chunk_map.at(buffer_b_).offset);
  EXPECT_EQ(50, result.chunk_map.at(buffer_c_).offset);
  EXPECT_EQ(90, result.chunk_map.at(buffer_d_).offset);
  EXPECT_EQ(0, result.chunk_map.at(buffer_e_).offset);
}

TEST_F(GlobalDecreasingSizeBestFitHeapTest, Colocated) {
  // space      colocate
  //   ^   +--------------+
  //   |   v              v
  //   |+------+      +-------+
  //   ||      |      |       |
  //   ||      |+----+|       |
  //   |+--a---++-b--++---c---+
  //   ---------------------> time
  GlobalDecreasingSizeBestFitHeap<HloValue> heap(/*alignment=*/1);
  heap.Alloc(buffer_a_, 40);
  heap.Free(buffer_a_, 40);
  heap.Alloc(buffer_b_, 20);
  heap.Free(buffer_b_, 20);
  heap.ShareWith(buffer_c_, buffer_a_, 40);
  heap.Free(buffer_c_, 40);

  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> results,
                       heap.Finish());
  EXPECT_EQ(1, results.heap_results.size());
  const HeapSimulator::HeapResult<HloValue>& result =
      results.heap_results.at(0);
  EXPECT_EQ(40, result.heap_size);
  EXPECT_EQ(40, result.chunk_map.at(buffer_a_).size);
  EXPECT_EQ(20, result.chunk_map.at(buffer_b_).size);
  EXPECT_EQ(40, result.chunk_map.at(buffer_c_).size);

  EXPECT_EQ(0, result.chunk_map.at(buffer_a_).offset);
  EXPECT_EQ(0, result.chunk_map.at(buffer_b_).offset);
  EXPECT_EQ(0, result.chunk_map.at(buffer_c_).offset);
}

TEST_F(GlobalDecreasingSizeBestFitHeapTest, ColocatedII) {
  // space
  //   ^       +---------------+
  //   |       +-------b-------+
  //   |+------+      +-------+
  //   ||      |      |       |
  //   ||      |      |       | <--- colocate with a
  //   |+--a---+      +---c---+
  //   ---------------------> time
  GlobalDecreasingSizeBestFitHeap<HloValue> heap(/*alignment=*/1);
  heap.Alloc(buffer_a_, 40);
  heap.Free(buffer_a_, 40);
  heap.Alloc(buffer_b_, 20);

  heap.ShareWith(buffer_c_, buffer_a_, 40);
  heap.Free(buffer_c_, 40);
  heap.Free(buffer_b_, 20);

  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> results,
                       heap.Finish());
  EXPECT_EQ(1, results.heap_results.size());
  const HeapSimulator::HeapResult<HloValue>& result =
      results.heap_results.at(0);
  EXPECT_EQ(60, result.heap_size);
  EXPECT_EQ(40, result.chunk_map.at(buffer_a_).size);
  EXPECT_EQ(20, result.chunk_map.at(buffer_b_).size);
  EXPECT_EQ(40, result.chunk_map.at(buffer_c_).size);

  EXPECT_EQ(0, result.chunk_map.at(buffer_a_).offset);
  EXPECT_EQ(40, result.chunk_map.at(buffer_b_).offset);
  EXPECT_EQ(0, result.chunk_map.at(buffer_c_).offset);
}

TEST_F(GlobalDecreasingSizeBestFitHeapTest, ColocatedIII) {
  // space
  //   ^+------+      +-------+
  //   ||      |      |       | <--- colocate with a
  //   |+--a---+      +---c---+
  //   |       +---------------+
  //   |       |               |
  //   |       |               |
  //   |       +-------b-------+
  //   ---------------------> time
  GlobalDecreasingSizeBestFitHeap<HloValue> heap(/*alignment=*/1);
  heap.Alloc(buffer_a_, 10);
  heap.Free(buffer_a_, 10);
  heap.Alloc(buffer_b_, 30);

  heap.ShareWith(buffer_c_, buffer_a_, 10);
  heap.Free(buffer_c_, 10);
  heap.Free(buffer_b_, 30);

  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> results,
                       heap.Finish());
  EXPECT_EQ(1, results.heap_results.size());
  const HeapSimulator::HeapResult<HloValue>& result =
      results.heap_results.at(0);
  EXPECT_EQ(40, result.heap_size);
  EXPECT_EQ(10, result.chunk_map.at(buffer_a_).size);
  EXPECT_EQ(30, result.chunk_map.at(buffer_b_).size);
  EXPECT_EQ(10, result.chunk_map.at(buffer_c_).size);

  EXPECT_EQ(30, result.chunk_map.at(buffer_a_).offset);
  EXPECT_EQ(0, result.chunk_map.at(buffer_b_).offset);
  EXPECT_EQ(30, result.chunk_map.at(buffer_c_).offset);
}

TEST_F(GlobalDecreasingSizeBestFitHeapTest, ColocatedDifferentSize1) {
  // space
  //   ^
  //   |         +---------------+
  //   |+------+ +-------b-------+
  //   ||      |      +-------+
  //   ||      |      |       | <--- colocate with a
  //   |+--a---+      +---c---+
  //   ---------------------> time
  GlobalDecreasingSizeBestFitHeap<HloValue> heap(/*alignment=*/1);
  heap.Alloc(buffer_a_, 40);
  heap.Free(buffer_a_, 40);
  heap.Alloc(buffer_b_, 20);

  heap.ShareWith(buffer_c_, buffer_a_, 30);
  heap.Free(buffer_c_, 30);
  heap.Free(buffer_b_, 20);

  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> results,
                       heap.Finish());
  EXPECT_EQ(1, results.heap_results.size());
  const HeapSimulator::HeapResult<HloValue>& result =
      results.heap_results.at(0);
  EXPECT_EQ(60, result.heap_size);
  EXPECT_EQ(40, result.chunk_map.at(buffer_a_).size);
  EXPECT_EQ(20, result.chunk_map.at(buffer_b_).size);
  EXPECT_EQ(40, result.chunk_map.at(buffer_c_).size);

  EXPECT_EQ(0, result.chunk_map.at(buffer_a_).offset);
  EXPECT_EQ(40, result.chunk_map.at(buffer_b_).offset);
  EXPECT_EQ(0, result.chunk_map.at(buffer_c_).offset);
}

TEST_F(GlobalDecreasingSizeBestFitHeapTest, ColocatedDifferentSize2) {
  // space
  //   ^         +-------------+
  //   |         +-----b-------+
  //   |              +-------+
  //   |+------+      |       |
  //   ||      |      |       |
  //   ||      |      |       | <--- colocate with a
  //   |+--a---+      +---c---+
  //   ---------------------> time
  GlobalDecreasingSizeBestFitHeap<HloValue> heap(/*alignment=*/1);
  heap.Alloc(buffer_a_, 40);
  heap.Free(buffer_a_, 40);
  heap.Alloc(buffer_b_, 20);

  heap.ShareWith(buffer_c_, buffer_a_, 50);
  heap.Free(buffer_c_, 50);
  heap.Free(buffer_b_, 20);

  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> results,
                       heap.Finish());
  EXPECT_EQ(1, results.heap_results.size());
  const HeapSimulator::HeapResult<HloValue>& result =
      results.heap_results.at(0);
  EXPECT_EQ(70, result.heap_size);
  EXPECT_EQ(50, result.chunk_map.at(buffer_a_).size);
  EXPECT_EQ(20, result.chunk_map.at(buffer_b_).size);
  EXPECT_EQ(50, result.chunk_map.at(buffer_c_).size);

  EXPECT_EQ(0, result.chunk_map.at(buffer_a_).offset);
  EXPECT_EQ(50, result.chunk_map.at(buffer_b_).offset);
  EXPECT_EQ(0, result.chunk_map.at(buffer_c_).offset);
}

// Free lists built from the occupied range index must place every buffer
// where free lists built by enumerating the interval tree's nodes place it.
TEST_F(GlobalDecreasingSizeBestFitHeapTest,
       PlacementsMatchWithoutOccupiedRangeIndex) {
  using HeapTy = GlobalDecreasingSizeBestFitHeap<HloValue>;
  class Heap : public HeapTy {
   public:
    Heap(int64_t alignment, PackingStrategy strategy, bool use_index)
        : HeapTy(alignment, strategy) {
      if (!use_index) {
        interval_tree_.DisableOccupiedRangeIndexForTesting();
      }
    }
    bool index_active() const {
      return interval_tree_.IsOccupiedRangeIndexActiveForTesting();
    }
  };
  struct Event {
    enum Kind { kAlloc, kShare, kFree } kind;
    const HloValue* buffer;
    const HloValue* share_with;
    int64_t size;
  };
  std::mt19937_64 rng(2026);
  for (int round = 0; round < 8; ++round) {
    const int64_t alignment = (round % 2 == 0) ? 1 : 64;
    const HeapTy::PackingStrategy strategy =
        (round % 4 < 2) ? HeapTy::kSpatial : HeapTy::kTemporal;
    // A random alloc, share and free trace; sizes with and without alignment
    // slack, shares with buffers that may already be freed (as the heap
    // simulator issues them).
    std::vector<Event> trace;
    std::vector<std::pair<const HloValue*, int64_t>> live;
    std::vector<const HloValue*> all;
    for (int step = 0; step < 500; ++step) {
      if (live.empty() || rng() % 2 == 0) {
        const HloValue* buffer = DummyBufferValue();
        const int64_t size = 8 * (1 + rng() % 12);
        if (!all.empty() && rng() % 4 == 0) {
          trace.push_back(
              {Event::kShare, buffer, all[rng() % all.size()], size});
        } else {
          trace.push_back({Event::kAlloc, buffer, nullptr, size});
        }
        live.push_back({buffer, size});
        all.push_back(buffer);
      } else {
        const size_t i = rng() % live.size();
        trace.push_back({Event::kFree, live[i].first, nullptr, live[i].second});
        live.erase(live.begin() + i);
      }
    }
    for (const auto& [buffer, size] : live) {
      trace.push_back({Event::kFree, buffer, nullptr, size});
    }

    std::vector<HeapSimulator::HeapResult<HloValue>> results;
    for (bool use_index : {true, false}) {
      Heap heap(alignment, strategy, use_index);
      for (const Event& event : trace) {
        switch (event.kind) {
          case Event::kAlloc:
            heap.Alloc(event.buffer, event.size);
            break;
          case Event::kShare:
            heap.ShareWith(event.buffer, event.share_with, event.size);
            break;
          case Event::kFree:
            heap.Free(event.buffer, event.size);
            break;
        }
      }
      ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> result,
                           heap.Finish());
      ASSERT_EQ(result.heap_results.size(), 1);
      ASSERT_EQ(heap.index_active(), use_index);
      results.push_back(result.heap_results[0]);
    }
    EXPECT_EQ(results[0].heap_size, results[1].heap_size) << "round " << round;
    ASSERT_EQ(results[0].chunk_map.size(), results[1].chunk_map.size());
    for (const auto& [buffer, chunk] : results[0].chunk_map) {
      EXPECT_EQ(chunk, results[1].chunk_map.at(buffer))
          << "round " << round << " buffer " << buffer->id();
    }
  }
}

class FindGlobalDecreasingSizeBestFitTest : public HeapAlgorithmTestBase {
 protected:
  class InheritedGlobalDecreasingSizeBestFitHeap
      : public GlobalDecreasingSizeBestFitHeap<HloValue> {
   public:
    InheritedGlobalDecreasingSizeBestFitHeap()
        : GlobalDecreasingSizeBestFitHeap(/*alignment=*/1) {}

    // Makes a BufferInterval from the input specifications, find a chunk
    // candidate for it, with the preferred_offset if > -1, and commit that
    // chunk. Returns the offset and the new heap size.
    std::pair<int64_t, int64_t> MakeFindAndCommit(
        const HloValue* buffer, int64_t size, int64_t start, int64_t end,
        int64_t preferred_offset = -1) {
      // Make the BufferInterval.
      MakeBufferInterval(buffer, size, start, end);
      BufferInterval* buffer_interval = &GetBufferInterval(buffer);

      // Find a chunk candidate.
      Chunk chunk_candidate =
          FindChunkCandidate(*buffer_interval, preferred_offset);
      EXPECT_EQ(chunk_candidate.size, size);
      std::pair<int64_t, int64_t> result = std::make_pair(
          chunk_candidate.offset, result_.UpdatedHeapSize(chunk_candidate));

      // Commit the chunk.
      CommitChunkAndInterval(*buffer_interval, chunk_candidate);

      return result;
    }

    // Creates a BufferInterval from the inputs and adds it to
    // buffer_intervals_.
    void MakeBufferInterval(const HloValue* buffer, int64_t size, int64_t start,
                            int64_t end) {
      BufferInterval* buffer_interval = &buffer_intervals_[buffer];
      buffer_interval->buffer = buffer;
      buffer_interval->size = size;
      buffer_interval->start = start;
      buffer_interval->end = end;
    }

    // Adds a colocation to buffer_intervals_[buffer] for colocation.
    void AddColocationToBuffer(const HloValue* buffer,
                               const HloValue* colocation) {
      CHECK(buffer_intervals_.contains(buffer));
      buffer_intervals_[buffer].colocations.push_back(colocation);
    }

    // Returns buffer_intervals_[buffer]. The returned reference is invalidated
    // if any elements are added or removed from buffer_intervals_, e.g., if
    // MakeBufferInterval() is called.
    BufferInterval& GetBufferInterval(const HloValue* buffer) {
      CHECK(buffer_intervals_.contains(buffer));
      return buffer_intervals_[buffer];
    }

    bool index_active() const {
      return interval_tree_.IsOccupiedRangeIndexActiveForTesting();
    }

    // Expose protected function.
    std::vector<Chunk> FindChunkCandidates(
        const SlicedBufferInterval& sliced_buffer_interval,
        int64_t preferred_offset = -1) const {
      return GlobalDecreasingSizeBestFitHeap<HloValue>::FindChunkCandidates(
          sliced_buffer_interval, preferred_offset);
    }

    // Expose protected function.
    void CommitChunkAndInterval(const BufferInterval& buffer_interval,
                                Chunk chunk) {
      GlobalDecreasingSizeBestFitHeap<HloValue>::CommitChunkAndInterval(
          buffer_interval, chunk);
    }

    // Typically, only one chunk is allowed to be assigned to each buffer in
    // HeapSimulator. That limitation is insufficient for slices. However, MSA
    // is the only code that generates slices, and it gets around that
    // limitation by making this method a no-op. For testing, we'll allow
    // multiple chunks to be assigned to a buffer (as would be allowed in MSA).
    void AddToChunkMap(const HloValue* buffer, Chunk chunk) override {
      committed_[buffer].push_back(chunk);
    }

    const absl::flat_hash_map<const HloValue*, std::vector<Chunk>>& committed()
        const {
      return committed_;
    }

    int64_t heap_size() const { return result_.heap_size; }

   private:
    absl::flat_hash_map<const HloValue*, std::vector<Chunk>> committed_;
  };

  using BufferInterval =
      InheritedGlobalDecreasingSizeBestFitHeap::BufferInterval;
  using SlicedBufferInterval =
      InheritedGlobalDecreasingSizeBestFitHeap::SlicedBufferInterval;
  using Chunk = InheritedGlobalDecreasingSizeBestFitHeap::Chunk;

  InheritedGlobalDecreasingSizeBestFitHeap heap_;
};

TEST_F(FindGlobalDecreasingSizeBestFitTest, ChunkCandidate) {
  // space
  //   ^
  // 35|
  //   |            +-----------+
  //   |            |           |
  // 30|            |           |
  //   |            |  po: 15   |
  //   |            |           |
  // 25|            +-----g-----+
  //   |         +-----+
  //   |         |po:20|
  // 20|         +--f--+
  //   |                                +-----+
  //   |                                |     |
  // 15|                                |     |
  //   |      +-----------------+       |po:10|
  //   |      |                 |       |     |
  // 10|      +-------c---------+       +--e--+
  //   |         +-----+  +-----------+
  //   |         |     |  |   po: 5   |
  //  5|         |     |  +-----a-----+
  //   |+-----+  |     |
  //   ||po:10|  |     |
  //  0|+--d--+  +--b--+
  //   -----------------------------------------> time
  //    0  1  2  3  4  5  6  7  8  9 10 11 12 13
  using pair = std::pair<int64_t, int64_t>;

  // offset: 5, size: 5, start: 6, end: 10
  // Preferred offset 5 is returned.
  EXPECT_EQ(pair(5, 10), heap_.MakeFindAndCommit(buffer_a_, 5, 6, 10, 5));

  // offset: 0, size: 10, start: 3, end: 5
  EXPECT_EQ(pair(0, 10), heap_.MakeFindAndCommit(buffer_b_, 10, 3, 5));

  // offset: 10, size: 5, start: 2, end: 8
  EXPECT_EQ(pair(10, 15), heap_.MakeFindAndCommit(buffer_c_, 5, 2, 8));

  // offset: 0, size: 5, start: 0, end: 2
  // Preferred offset 10 could not be given because it is occupied.
  EXPECT_EQ(pair(0, 15), heap_.MakeFindAndCommit(buffer_d_, 5, 0, 2, 10));

  // offset: 10, size: 10, start: 11, end: 13
  // Preferred offset 10 is returned.
  EXPECT_EQ(pair(10, 20), heap_.MakeFindAndCommit(buffer_e_, 10, 11, 13, 10));

  // offset: 20, size: 5, start: 3, end: 5
  // Preferred offset 20 is returned.
  EXPECT_EQ(pair(20, 25), heap_.MakeFindAndCommit(buffer_f_, 5, 3, 5, 20));

  // offset: 25, size: 10, start: 4, end: 8
  // Preferred offset 15 could not be given because it is occupied.
  EXPECT_EQ(pair(25, 35), heap_.MakeFindAndCommit(buffer_g_, 10, 4, 8, 15));
}

TEST_F(FindGlobalDecreasingSizeBestFitTest, ZeroSizeBufferFitsTouchingGap) {
  using pair = std::pair<int64_t, int64_t>;
  // Two touching chunks [8, 16) and [16, 32), live over [0, 10].
  EXPECT_EQ(pair(8, 16), heap_.MakeFindAndCommit(buffer_a_, 8, 0, 10, 8));
  EXPECT_EQ(pair(16, 32), heap_.MakeFindAndCommit(buffer_b_, 16, 0, 10, 16));
  // A sized buffer is placed from the occupied range index, which merges the
  // two chunks; its preferred offset 32 is free.
  EXPECT_EQ(pair(32, 36), heap_.MakeFindAndCommit(buffer_c_, 4, 0, 10, 32));
  ASSERT_TRUE(heap_.index_active());
  // A zero size buffer fits the zero width gap at 16 between the touching
  // chunks, the smallest gap, which only the chunks themselves reveal.
  EXPECT_EQ(pair(16, 36), heap_.MakeFindAndCommit(buffer_d_, 0, 0, 10));
}

TEST_F(FindGlobalDecreasingSizeBestFitTest, FindChunkCandidates) {
  //  space
  //    ^
  //    |
  // 30 -                             +----+
  //    |                             |    |
  //    -         +---------+    +---+|  E |
  //    |         |         |    |   ||    |
  // 20 -         |         |    | F |+----+
  //    |         |    C    |    |   ||    |
  //    -         |         |    +---++    |
  //    |         |         |    |     B   |
  // 10 -    +----+----+----+    +---------+
  //    |    |         |
  //    -    |    A    |         +---------+
  //    |    |         |         |    D    |
  //    +----|----|----|----|----|----|----|----> time
  //              10        20        30

  // Place and commit A.
  {  // Force sliced buffers to go out of scope before they are invalidated by
     // calls to MakeBufferInterval.
    heap_.MakeBufferInterval(buffer_a_, 10, 5, 15);
    auto sliced_buffer_a = SlicedBufferInterval::CreateMutableInterval(
        heap_.GetBufferInterval(buffer_a_));
    auto chunks = heap_.FindChunkCandidates(sliced_buffer_a);
    EXPECT_THAT(chunks, ::testing::ElementsAre(Chunk::FromOffsetSize(0, 10)));
    heap_.CommitChunkAndInterval(sliced_buffer_a.full_buffer_interval(),
                                 Chunk::FromOffsetSize(0, 10));
    EXPECT_THAT(
        heap_.committed(),
        ::testing::UnorderedElementsAre(::testing::Pair(
            buffer_a_, ::testing::ElementsAre(Chunk::FromOffsetSize(0, 10)))));
    EXPECT_EQ(heap_.heap_size(), 10);
  }

  // Colocate B and C.
  {  // Force sliced buffers to go out of scope before they are invalidated by
     // calls to MakeBufferInterval.
    heap_.MakeBufferInterval(buffer_b_, 10, 25, 35);
    heap_.MakeBufferInterval(buffer_c_, 15, 10, 20);
    // Note, HeapSimulator uses GetTransitiveColocations(), so we can colocate
    // b with c, without doing the reverse.
    heap_.AddColocationToBuffer(buffer_b_, buffer_c_);
    auto sliced_buffer_b = SlicedBufferInterval::CreateMutableInterval(
        heap_.GetBufferInterval(buffer_b_));
    auto sliced_buffer_c = SlicedBufferInterval::CreateMutableInterval(
        heap_.GetBufferInterval(buffer_c_));

    // // Slice B.
    sliced_buffer_b.Slice({5, 5});
    sliced_buffer_b.UpdateInclusiveSliceStartTimes({25, 30});

    // Place and commit B (and C transitively via colocation). B should be
    // placed at an offset that accommodates C; however, it should not have the
    // size of C.
    auto chunks = heap_.FindChunkCandidates(sliced_buffer_b);
    EXPECT_THAT(chunks, ::testing::ElementsAre(Chunk::FromOffsetSize(10, 5),
                                               Chunk::FromOffsetSize(15, 5)));
    // In today's code, MSA would massage the SlicedBufferInterval and returned
    // chunks before calling CommitChunks. We hard-code simulations of those
    // changes here.
    //
    // We turn:
    //      +----+          +----+
    //      |    |          |    |
    // +----+----+  => +----+    |
    // |         |     |    |    |
    // +---------+     +----+----+
    heap_.CommitChunkAndInterval(
        BufferInterval{buffer_b_, 5, 25, 30, /*colocations=*/{},
                       /*need_allocation=*/true},
        Chunk::FromOffsetSize(10, 5));
    heap_.CommitChunkAndInterval(
        BufferInterval{buffer_b_, 10, 30, 35, /*colocations=*/{buffer_c_},
                       /*need_allocation=*/true},
        Chunk::FromOffsetSize(10, 10));
    EXPECT_THAT(
        heap_.committed(),
        ::testing::UnorderedElementsAre(
            ::testing::Pair(buffer_a_, ::testing::ElementsAre(
                                           Chunk::FromOffsetSize(0, 10))),
            ::testing::Pair(buffer_b_, ::testing::ElementsAre(
                                           Chunk::FromOffsetSize(10, 5),
                                           Chunk::FromOffsetSize(10, 15))),
            ::testing::Pair(buffer_c_, ::testing::ElementsAre(
                                           Chunk::FromOffsetSize(10, 15)))));
    EXPECT_EQ(heap_.heap_size(), 25);
  }

  // Place and commit D.
  {  // Force sliced buffers to go out of scope before they are invalidated by
     // calls to MakeBufferInterval.
    heap_.MakeBufferInterval(buffer_d_, 5, 25, 35);
    auto sliced_buffer_d = SlicedBufferInterval::CreateMutableInterval(
        heap_.GetBufferInterval(buffer_d_));
    auto chunks = heap_.FindChunkCandidates(sliced_buffer_d);
    EXPECT_THAT(chunks, ::testing::ElementsAre(Chunk::FromOffsetSize(0, 5)));
    heap_.CommitChunkAndInterval(sliced_buffer_d.full_buffer_interval(),
                                 Chunk::FromOffsetSize(0, 5));
    EXPECT_THAT(
        heap_.committed(),
        ::testing::UnorderedElementsAre(
            ::testing::Pair(buffer_a_, ::testing::ElementsAre(
                                           Chunk::FromOffsetSize(0, 10))),
            ::testing::Pair(buffer_b_, ::testing::ElementsAre(
                                           Chunk::FromOffsetSize(10, 5),
                                           Chunk::FromOffsetSize(10, 15))),
            ::testing::Pair(buffer_c_, ::testing::ElementsAre(
                                           Chunk::FromOffsetSize(10, 15))),
            ::testing::Pair(buffer_d_, ::testing::ElementsAre(
                                           Chunk::FromOffsetSize(0, 5)))));
    EXPECT_EQ(heap_.heap_size(), 25);
  }

  // Place and commit E. It should fit just on top of B.
  {  // Force sliced buffers to go out of scope before they are invalidated by
     // calls to MakeBufferInterval.
    heap_.MakeBufferInterval(buffer_e_, 10, 30, 35);
    auto sliced_buffer_e = SlicedBufferInterval::CreateMutableInterval(
        heap_.GetBufferInterval(buffer_e_));
    auto chunks = heap_.FindChunkCandidates(sliced_buffer_e);
    EXPECT_THAT(chunks, ::testing::ElementsAre(Chunk::FromOffsetSize(25, 10)));
    heap_.CommitChunkAndInterval(sliced_buffer_e.full_buffer_interval(),
                                 Chunk::FromOffsetSize(25, 10));
    EXPECT_THAT(
        heap_.committed(),
        ::testing::UnorderedElementsAre(
            ::testing::Pair(buffer_a_, ::testing::ElementsAre(
                                           Chunk::FromOffsetSize(0, 10))),
            ::testing::Pair(buffer_b_, ::testing::ElementsAre(
                                           Chunk::FromOffsetSize(10, 5),
                                           Chunk::FromOffsetSize(10, 15))),
            ::testing::Pair(buffer_c_, ::testing::ElementsAre(
                                           Chunk::FromOffsetSize(10, 15))),
            ::testing::Pair(
                buffer_d_, ::testing::ElementsAre(Chunk::FromOffsetSize(0, 5))),
            ::testing::Pair(buffer_e_, ::testing::ElementsAre(
                                           Chunk::FromOffsetSize(25, 10)))));
    EXPECT_EQ(heap_.heap_size(), 35);
  }

  // Place and commit F. It should fit on top of B's first slice.
  {  // Force sliced buffers to go out of scope before they are invalidated by
     // calls to MakeBufferInterval.
    heap_.MakeBufferInterval(buffer_f_, 10, 25, 29);
    auto sliced_buffer_f = SlicedBufferInterval::CreateMutableInterval(
        heap_.GetBufferInterval(buffer_f_));
    auto chunks = heap_.FindChunkCandidates(sliced_buffer_f);
    EXPECT_THAT(chunks, ::testing::ElementsAre(Chunk::FromOffsetSize(15, 10)));
    heap_.CommitChunkAndInterval(sliced_buffer_f.full_buffer_interval(),
                                 Chunk::FromOffsetSize(15, 10));
    EXPECT_THAT(
        heap_.committed(),
        ::testing::UnorderedElementsAre(
            ::testing::Pair(buffer_a_, ::testing::ElementsAre(
                                           Chunk::FromOffsetSize(0, 10))),
            ::testing::Pair(buffer_b_, ::testing::ElementsAre(
                                           Chunk::FromOffsetSize(10, 5),
                                           Chunk::FromOffsetSize(10, 15))),
            ::testing::Pair(buffer_c_, ::testing::ElementsAre(
                                           Chunk::FromOffsetSize(10, 15))),
            ::testing::Pair(
                buffer_d_, ::testing::ElementsAre(Chunk::FromOffsetSize(0, 5))),
            ::testing::Pair(buffer_e_, ::testing::ElementsAre(
                                           Chunk::FromOffsetSize(25, 10))),
            ::testing::Pair(buffer_f_, ::testing::ElementsAre(
                                           Chunk::FromOffsetSize(15, 10)))));
    EXPECT_EQ(heap_.heap_size(), 35);
  }
}

class ConstrainedGlobalDecreasingSizeBestFitHeapTest
    : public HeapAlgorithmTestBase {};

TEST_F(ConstrainedGlobalDecreasingSizeBestFitHeapTest, DecreasingSize) {
  // space
  //   ^
  //   |      +-------+
  //   |      +---c---+
  //   |    +-------+
  //   |    |   b   |
  //   |    +-------+
  //   | ................ // split into two allocations.
  //   |  +---a---+
  //   |         +-------+
  //   |         |       |
  //   |         |   d   |
  //   |         +-------+
  //   -----------------> time
  ConstrainedGlobalDecreasingSizeBestFitHeap heap(/*size_limit_per_heap=*/50,
                                                  /*alignment=*/1);
  heap.Alloc(buffer_a_, 10);
  heap.Alloc(buffer_b_, 30);
  heap.Alloc(buffer_c_, 20);
  heap.Alloc(buffer_d_, 40);
  heap.Free(buffer_a_, 10);
  heap.Free(buffer_b_, 30);
  heap.Free(buffer_c_, 20);
  heap.Free(buffer_d_, 40);

  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> result,
                       heap.Finish());
  EXPECT_EQ(100, result.heap_size);
  EXPECT_EQ(2, result.heap_results.size());

  EXPECT_TRUE(result.heap_results[0].chunk_map.contains(buffer_a_));
  EXPECT_TRUE(result.heap_results[0].chunk_map.contains(buffer_d_));
  EXPECT_EQ(10, result.heap_results[0].chunk_map.at(buffer_a_).size);
  EXPECT_EQ(40, result.heap_results[0].chunk_map.at(buffer_d_).size);
  EXPECT_EQ(40, result.heap_results[0].chunk_map.at(buffer_a_).offset);
  EXPECT_EQ(0, result.heap_results[0].chunk_map.at(buffer_d_).offset);
}

TEST_F(ConstrainedGlobalDecreasingSizeBestFitHeapTest,
       DecreasingSizeWithAlignment) {
  // space
  //   ^
  //   |      +-------+
  //   |      +---b---+
  //   |            +-------+
  //   |            |       |
  //   |            |   d   |
  //   |            +-------+
  //   | ...................
  //   |  +---a---+
  //   |
  //   |         +-------+
  //   |         |       |
  //   |         |   c   |
  //   |         |       |
  //   |         +-------+
  //   ---------------------> time
  ConstrainedGlobalDecreasingSizeBestFitHeap heap(/*size_limit_per_heap=*/70,
                                                  /*alignment=*/20);
  heap.Alloc(buffer_a_, 10);
  heap.Alloc(buffer_b_, 20);
  heap.Alloc(buffer_c_, 50);
  heap.Free(buffer_a_, 10);
  heap.Alloc(buffer_d_, 40);
  heap.Free(buffer_b_, 20);
  heap.Free(buffer_c_, 50);
  heap.Free(buffer_d_, 40);

  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> result,
                       heap.Finish());
  EXPECT_EQ(130, result.heap_size);  // 70 + 60
  EXPECT_EQ(2, result.heap_results.size());

  EXPECT_TRUE(result.heap_results[0].chunk_map.contains(buffer_a_));
  EXPECT_TRUE(result.heap_results[0].chunk_map.contains(buffer_c_));
  EXPECT_EQ(10, result.heap_results[0].chunk_map.at(buffer_a_).size);
  EXPECT_EQ(50, result.heap_results[0].chunk_map.at(buffer_c_).size);
  EXPECT_EQ(60, result.heap_results[0].chunk_map.at(buffer_a_).offset);
  EXPECT_EQ(0, result.heap_results[0].chunk_map.at(buffer_c_).offset);
}

TEST_F(ConstrainedGlobalDecreasingSizeBestFitHeapTest,
       OversizedHeapsShareOnlyWithBuffersNeedingAllPages) {
  // a (size 40, colocated with e of size 120) and b (size 110) each need 3
  // pages of 50 and share one heap of 150. c (100, exact 2 page boundary where
  // 100 + 50 == 150), d (30, 1 page), and f (0) are all temporally disjoint
  // from a+e and b so offset == 0 and chunk_end <= 150; only the page count
  // guard keeps them out of the 3 page heap.
  ConstrainedGlobalDecreasingSizeBestFitHeap heap(
      /*size_limit_per_heap=*/50, /*alignment=*/1,
      GlobalDecreasingSizeBestFitHeap<HloValue>::kSpatial);
  heap.Alloc(buffer_a_, 40);
  heap.Free(buffer_a_, 40);
  heap.ShareWith(buffer_e_, buffer_a_, 120);
  heap.Free(buffer_e_, 120);
  heap.Alloc(buffer_b_, 110);
  heap.Free(buffer_b_, 110);
  heap.Alloc(buffer_c_, 100);
  heap.Free(buffer_c_, 100);
  heap.Alloc(buffer_d_, 30);
  heap.Free(buffer_d_, 30);
  heap.Alloc(buffer_f_, 0);
  heap.Free(buffer_f_, 0);

  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> result,
                       heap.Finish());
  ASSERT_EQ(result.heap_results.size(), 3);
  EXPECT_EQ(result.heap_results[0].heap_size, 30);
  EXPECT_TRUE(result.heap_results[0].chunk_map.contains(buffer_d_));
  EXPECT_TRUE(result.heap_results[0].chunk_map.contains(buffer_f_));
  EXPECT_EQ(result.heap_results[1].heap_size, 120);
  EXPECT_EQ(result.heap_results[1].chunk_map.at(buffer_a_).offset, 0);
  EXPECT_EQ(result.heap_results[1].chunk_map.at(buffer_e_).offset, 0);
  EXPECT_EQ(result.heap_results[1].chunk_map.at(buffer_b_).offset, 0);
  EXPECT_EQ(result.heap_results[2].heap_size, 100);
  EXPECT_TRUE(result.heap_results[2].chunk_map.contains(buffer_c_));

  // Under kPhaseWindow, small and 2 page buffers precede and follow the 3 page
  // buffer in schedule order while remaining temporally disjoint, and still
  // stay in heaps matching their own page count.
  ConstrainedGlobalDecreasingSizeBestFitHeap phase_window_heap(
      /*size_limit_per_heap=*/50, /*alignment=*/1,
      GlobalDecreasingSizeBestFitHeap<HloValue>::kPhaseWindow);
  phase_window_heap.Alloc(buffer_d_, 30);
  phase_window_heap.Free(buffer_d_, 30);
  phase_window_heap.Alloc(buffer_a_, 120);
  phase_window_heap.Free(buffer_a_, 120);
  phase_window_heap.Alloc(buffer_c_, 90);
  phase_window_heap.Free(buffer_c_, 90);
  phase_window_heap.Alloc(buffer_b_, 110);
  phase_window_heap.Free(buffer_b_, 110);

  ASSERT_OK_AND_ASSIGN(
      const HeapSimulator::Result<HloValue> phase_window_result,
      phase_window_heap.Finish());
  ASSERT_EQ(phase_window_result.heap_results.size(), 3);
  EXPECT_EQ(phase_window_result.heap_results[0].heap_size, 30);
  EXPECT_TRUE(
      phase_window_result.heap_results[0].chunk_map.contains(buffer_d_));
  EXPECT_EQ(phase_window_result.heap_results[1].heap_size, 120);
  EXPECT_TRUE(
      phase_window_result.heap_results[1].chunk_map.contains(buffer_a_));
  EXPECT_TRUE(
      phase_window_result.heap_results[1].chunk_map.contains(buffer_b_));
  EXPECT_EQ(phase_window_result.heap_results[2].heap_size, 90);
  EXPECT_TRUE(
      phase_window_result.heap_results[2].chunk_map.contains(buffer_c_));

  // Even without single page buffers, a 0 byte buffer stays in its own single
  // page heap rather than joining an oversized heap.
  ConstrainedGlobalDecreasingSizeBestFitHeap zero_and_oversized_heap(
      /*size_limit_per_heap=*/50, /*alignment=*/1,
      GlobalDecreasingSizeBestFitHeap<HloValue>::kSpatial);
  zero_and_oversized_heap.Alloc(buffer_f_, 0);
  zero_and_oversized_heap.Free(buffer_f_, 0);
  zero_and_oversized_heap.Alloc(buffer_a_, 120);
  zero_and_oversized_heap.Free(buffer_a_, 120);

  ASSERT_OK_AND_ASSIGN(
      const HeapSimulator::Result<HloValue> zero_and_oversized_result,
      zero_and_oversized_heap.Finish());
  ASSERT_EQ(zero_and_oversized_result.heap_results.size(), 2);
  EXPECT_EQ(zero_and_oversized_result.heap_results[0].heap_size, 0);
  EXPECT_TRUE(
      zero_and_oversized_result.heap_results[0].chunk_map.contains(buffer_f_));
  EXPECT_EQ(zero_and_oversized_result.heap_results[1].heap_size, 120);
  EXPECT_TRUE(
      zero_and_oversized_result.heap_results[1].chunk_map.contains(buffer_a_));
}

TEST_F(ConstrainedGlobalDecreasingSizeBestFitHeapTest,
       FastSplitReservesMaxColocationSizeFromPhaseOne) {
  // Under kFastSplit with an unconstrained heap, phase 1 must reserve the full
  // colocation size (100, not buffer_a_'s 50) so phase 2 does not overlap
  // buffer_b_.
  ConstrainedGlobalDecreasingSizeBestFitHeap heap(
      /*size_limit_per_heap=*/UINT64_MAX, /*alignment=*/1,
      GlobalDecreasingSizeBestFitHeap<HloValue>::kFastSplit);
  heap.Alloc(buffer_a_, 50);
  heap.Free(buffer_a_, 50);
  heap.ShareWith(buffer_b_, buffer_a_, 100);
  heap.Free(buffer_b_, 100);
  // 501st non colocated buffer enters phase 2 (`fast_pass_sorted_buffers`).
  std::vector<std::unique_ptr<HloValue>> extra_buffers;
  std::vector<std::unique_ptr<HloInstruction>> extra_insts;
  for (int i = 0; i < 501; ++i) {
    extra_insts.push_back(HloInstruction::CreateParameter(
        i + 10, ShapeUtil::MakeShape(F32, {1}), absl::StrFormat("extra%d", i)));
    extra_buffers.push_back(std::make_unique<HloValue>(
        100 + i, extra_insts.back().get(), ShapeIndex{}, /*is_phi=*/false));
    const int64_t sz = i == 500 ? 1 : 2;
    heap.Alloc(extra_buffers.back().get(), sz);
    heap.Free(extra_buffers.back().get(), sz);
  }

  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> result,
                       heap.Finish());
  ASSERT_EQ(result.heap_results.size(), 1);
  // Phase 1 placed buffer_a (size 50, colocation max 100) at offset 0 and the
  // 500 size 2 buffers; phase 2 places the size 1 buffer starting at
  // max_end == 100.
  EXPECT_EQ(result.heap_results[0].heap_size, 101);
  EXPECT_EQ(
      result.heap_results[0].chunk_map.at(extra_buffers.back().get()).offset,
      100);
}

TEST_F(ConstrainedGlobalDecreasingSizeBestFitHeapTest, ColocatedII) {
  // space
  //   ^
  //   |       +---------------+
  //   |       +-------b-------+
  //   | ....................
  //   |+------+      +-------+
  //   ||      |      |       |
  //   ||      |      |       | <--- colocate with a
  //   |+--a---+      +---c---+
  //   ---------------------> time
  ConstrainedGlobalDecreasingSizeBestFitHeap heap(/*size_limit_per_heap=*/50,
                                                  /*alignment=*/20);
  heap.Alloc(buffer_a_, 30);
  heap.Free(buffer_a_, 30);
  heap.Alloc(buffer_b_, 20);

  heap.ShareWith(buffer_c_, buffer_a_, 40);
  heap.Free(buffer_c_, 40);
  heap.Free(buffer_b_, 20);

  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> result,
                       heap.Finish());
  EXPECT_EQ(60, result.heap_size);  // 40 + 20
  EXPECT_EQ(2, result.heap_results.size());

  EXPECT_TRUE(result.heap_results[0].chunk_map.contains(buffer_a_));
  EXPECT_TRUE(result.heap_results[0].chunk_map.contains(buffer_c_));
  EXPECT_EQ(40, result.heap_results[0].chunk_map.at(buffer_a_).size);
  EXPECT_EQ(40, result.heap_results[0].chunk_map.at(buffer_c_).size);
  EXPECT_EQ(0, result.heap_results[0].chunk_map.at(buffer_a_).offset);
  EXPECT_EQ(0, result.heap_results[0].chunk_map.at(buffer_c_).offset);
}

TEST_F(ConstrainedGlobalDecreasingSizeBestFitHeapTest,
       DecreasingSizeFastMerge) {
  ConstrainedGlobalDecreasingSizeBestFitHeap heap(
      /*size_limit_per_heap=*/50, /*alignment=*/1,
      GlobalDecreasingSizeBestFitHeap<HloValue>::kFastMerge);
  heap.Alloc(buffer_a_, 10);
  heap.Alloc(buffer_b_, 30);
  heap.Alloc(buffer_c_, 20);
  heap.Alloc(buffer_d_, 40);
  heap.Free(buffer_a_, 10);
  heap.Free(buffer_b_, 30);
  heap.Free(buffer_c_, 20);
  heap.Free(buffer_d_, 40);

  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> result,
                       heap.Finish());
  EXPECT_EQ(100, result.heap_size);
  // The FastMerge algorithm processes buffers sorted by their start time. Given
  // the heap limit of 50, the buffers are distributed into three heaps as
  // follows:
  //
  // Heap 1 (total size 40):
  //   - `buffer_a_` (size 10) is allocated at offset 0.
  //   - `buffer_b_` (size 30) is allocated at offset 10.
  //   - `buffer_c_` (size 20) and `buffer_d_` (size 40) cannot fit within the
  //     50 limit.
  //
  // Heap 2 (total size 20):
  //   - `buffer_c_` (size 20) is allocated at offset 0.
  //   - `buffer_d_` (size 40) cannot fit.
  //
  // Heap 3 (total size 40):
  //   - `buffer_d_` (size 40) is allocated at offset 0.
  EXPECT_EQ(3, result.heap_results.size());
}

TEST_F(ConstrainedGlobalDecreasingSizeBestFitHeapTest,
       DecreasingSizeFastSplit) {
  ConstrainedGlobalDecreasingSizeBestFitHeap heap(
      /*size_limit_per_heap=*/50, /*alignment=*/1,
      GlobalDecreasingSizeBestFitHeap<HloValue>::kFastSplit);
  heap.Alloc(buffer_a_, 10);
  heap.Alloc(buffer_b_, 30);
  heap.Alloc(buffer_c_, 20);
  heap.Alloc(buffer_d_, 40);
  heap.Free(buffer_a_, 10);
  heap.Free(buffer_b_, 30);
  heap.Free(buffer_c_, 20);
  heap.Free(buffer_d_, 40);

  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> result,
                       heap.Finish());
  EXPECT_EQ(100, result.heap_size);
  // The FastSplit algorithm sorts buffers by decreasing size: d(40), b(30),
  // c(20), a(10). Given the heap limit of 50, the buffers are distributed
  // into two heaps as follows:
  //
  // Heap 1 (total size 50):
  // - `buffer_d_` (size 40) is allocated.
  // - `buffer_b_` (size 30) and `buffer_c_` (size 20) cannot fit.
  // - `buffer_a_` (size 10) is allocated.
  //
  // Heap 2 (total size 50):
  // - `buffer_b_` (size 30) is allocated.
  // - `buffer_c_` (size 20) is allocated.
  EXPECT_EQ(2, result.heap_results.size());
}

// Returns true if both buffers were assigned to the same heap (page).
static bool InSameHeap(const HeapSimulator::Result<HloValue>& result,
                       const HloValue* x, const HloValue* y) {
  for (const auto& heap_result : result.heap_results) {
    if (heap_result.chunk_map.contains(x) &&
        heap_result.chunk_map.contains(y)) {
      return true;
    }
  }
  return false;
}

TEST_F(ConstrainedGlobalDecreasingSizeBestFitHeapTest,
       PhaseWindowEndClustersByExpiry) {
  // Three mutually-overlapping buffers with distinct sizes and distinct end
  // times:
  //   a: size 40, live [0, 5]  (expires last)
  //   b: size 35, live [1, 3]  (expires first)
  //   c: size 10, live [2, 4]  (expires in the middle)
  // With a per-heap (page) size limit of 50, a and b cannot share a page
  // (75 > 50), but the small buffer c fits alongside either one.
  //
  //  - kSpatial orders by decreasing size (a, b, c), so the small buffer is
  //    packed with the largest buffer: pages {a, c} and {b}.
  //  - kPhaseWindowEnd orders by ascending end time (b, c, a), so the two
  //    earliest-expiring buffers are grouped: pages {b, c} and {a}. This is the
  //    expiry clustering that lets the runtime pager retire a whole page at
  //    once (and, with dead-page elision, discard it without a write-back).
  auto build =
      [&](GlobalDecreasingSizeBestFitHeap<HloValue>::PackingStrategy strategy) {
        ConstrainedGlobalDecreasingSizeBestFitHeap heap(
            /*size_limit_per_heap=*/50,
            /*alignment=*/1, strategy);
        heap.Alloc(buffer_a_, 40);  // start 0
        heap.Alloc(buffer_b_, 35);  // start 1
        heap.Alloc(buffer_c_, 10);  // start 2
        heap.Free(buffer_b_, 35);   // b end 3
        heap.Free(buffer_c_, 10);   // c end 4
        heap.Free(buffer_a_, 40);   // a end 5
        return heap.Finish();
      };

  ASSERT_OK_AND_ASSIGN(
      const HeapSimulator::Result<HloValue> spatial,
      build(GlobalDecreasingSizeBestFitHeap<HloValue>::kSpatial));
  EXPECT_EQ(2, spatial.heap_results.size());
  EXPECT_TRUE(InSameHeap(spatial, buffer_a_, buffer_c_));
  EXPECT_FALSE(InSameHeap(spatial, buffer_b_, buffer_c_));

  ASSERT_OK_AND_ASSIGN(
      const HeapSimulator::Result<HloValue> end_time,
      build(GlobalDecreasingSizeBestFitHeap<HloValue>::kPhaseWindowEnd));
  EXPECT_EQ(2, end_time.heap_results.size());
  EXPECT_TRUE(InSameHeap(end_time, buffer_b_, buffer_c_));
  EXPECT_FALSE(InSameHeap(end_time, buffer_a_, buffer_c_));
}

TEST_F(ConstrainedGlobalDecreasingSizeBestFitHeapTest,
       PhaseWindowOrdersByStartTime) {
  // Same three buffers as above. kPhaseWindow orders by ascending START time
  // (a, b, c). Here that coincides with decreasing size, so the packing matches
  // kSpatial: pages {a, c} and {b}. This pins the start-time ordering as the
  // baseline that kPhaseWindowEnd refines.
  ConstrainedGlobalDecreasingSizeBestFitHeap heap(
      /*size_limit_per_heap=*/50, /*alignment=*/1,
      GlobalDecreasingSizeBestFitHeap<HloValue>::kPhaseWindow);
  heap.Alloc(buffer_a_, 40);  // start 0
  heap.Alloc(buffer_b_, 35);  // start 1
  heap.Alloc(buffer_c_, 10);  // start 2
  heap.Free(buffer_b_, 35);
  heap.Free(buffer_c_, 10);
  heap.Free(buffer_a_, 40);

  ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> result,
                       heap.Finish());
  EXPECT_EQ(2, result.heap_results.size());
  EXPECT_TRUE(InSameHeap(result, buffer_a_, buffer_c_));
  EXPECT_FALSE(InSameHeap(result, buffer_b_, buffer_c_));
}

class IntervalTreeTest : public ::testing::Test {};

TEST_F(IntervalTreeTest, InsertAndRemove) {
  HeapSimulator::Chunk chunk = HeapSimulator::Chunk::FromOffsetSize(1, 2);
  BufferIntervalTree tree;
  tree.Add(1, 2, chunk);
  EXPECT_TRUE(tree.Remove(1, 2, chunk));
  EXPECT_FALSE(tree.Remove(1, 2, chunk));
  ASSERT_EQ(tree.GetRoot(), nullptr);
  // Do it again.
  tree.Add(1, 2, chunk);
  EXPECT_TRUE(tree.Remove(1, 2, chunk));
  EXPECT_FALSE(tree.Remove(1, 2, chunk));
  ASSERT_EQ(tree.GetRoot(), nullptr);
}

TEST_F(IntervalTreeTest, InsertAndRemoveTwoLevelsLeft) {
  HeapSimulator::Chunk chunk = HeapSimulator::Chunk::FromOffsetSize(
      1, 2);  // Value in chunk doesn't matter here.
  //    [20, 36] (45)
  //     /
  //  [1, 45] (45)

  BufferIntervalTree tree;
  tree.Add(20, 36, chunk);
  tree.Add(1, 45, chunk);
  EXPECT_EQ(tree.NumChunksOverlappingInTime(10, 25), 2);
  EXPECT_EQ(tree.NumChunksOverlappingInTime(5, 15), 1);
  EXPECT_TRUE(tree.Remove(1, 45, chunk));
  EXPECT_EQ(tree.NumChunksOverlappingInTime(10, 25), 1);
  EXPECT_EQ(tree.NumChunksOverlappingInTime(5, 15), 0);
  EXPECT_EQ(tree.GetRoot()->subtree_end, 36);
  EXPECT_TRUE(tree.Remove(20, 36, chunk));
  ASSERT_EQ(tree.GetRoot(), nullptr);
  EXPECT_EQ(tree.NumChunksOverlappingInTime(10, 25), 0);
  EXPECT_EQ(tree.NumChunksOverlappingInTime(5, 15), 0);
}

TEST_F(IntervalTreeTest, InsertAndRemoveTwoLevelsRight) {
  HeapSimulator::Chunk chunk = HeapSimulator::Chunk::FromOffsetSize(
      1, 2);  // Value in chunk doesn't matter here.
  //    [20, 36] (45)
  //          \
  //         [21, 45] (45)
  BufferIntervalTree tree;
  tree.Add(20, 36, chunk);
  tree.Add(21, 45, chunk);
  EXPECT_TRUE(tree.Remove(21, 45, chunk));
  EXPECT_EQ(tree.GetRoot()->subtree_end, 36);
  EXPECT_TRUE(tree.Remove(20, 36, chunk));
  ASSERT_EQ(tree.GetRoot(), nullptr);
}

TEST_F(IntervalTreeTest, TwoLevelsRight_RootFirst) {
  HeapSimulator::Chunk chunk = HeapSimulator::Chunk::FromOffsetSize(
      1, 2);  // Value in chunk doesn't matter here.
  //    [20, 36] (45)
  //          \
  //         [21, 45] (45)
  BufferIntervalTree tree;
  tree.Add(20, 36, chunk);
  tree.Add(21, 45, chunk);
  EXPECT_TRUE(tree.Remove(20, 36, chunk));
  EXPECT_EQ(tree.GetRoot()->subtree_end, 45);
  EXPECT_EQ(tree.GetRoot()->start, 21);
  EXPECT_EQ(tree.GetRoot()->end, 45);
  EXPECT_EQ(tree.GetRoot()->left, nullptr);
  EXPECT_EQ(tree.GetRoot()->right, nullptr);
  EXPECT_TRUE(tree.Remove(21, 45, chunk));
  ASSERT_EQ(tree.GetRoot(), nullptr);
}

TEST_F(IntervalTreeTest, TwoLevelsLeft_RootFirst) {
  HeapSimulator::Chunk chunk = HeapSimulator::Chunk::FromOffsetSize(
      1, 2);  // Value in chunk doesn't matter here.
  //    [20, 36] (45)
  //      /
  //  [1, 45] (45)
  BufferIntervalTree tree;
  tree.Add(20, 36, chunk);
  tree.Add(1, 45, chunk);
  EXPECT_TRUE(tree.Remove(20, 36, chunk));
  EXPECT_EQ(tree.GetRoot()->subtree_end, 45);
  EXPECT_EQ(tree.GetRoot()->start, 1);
  EXPECT_EQ(tree.GetRoot()->end, 45);
  EXPECT_EQ(tree.GetRoot()->left, nullptr);
  EXPECT_EQ(tree.GetRoot()->right, nullptr);
  EXPECT_TRUE(tree.Remove(1, 45, chunk));
  ASSERT_EQ(tree.GetRoot(), nullptr);
}

TEST_F(IntervalTreeTest, ThreeLevelsRight) {
  HeapSimulator::Chunk chunk = HeapSimulator::Chunk::FromOffsetSize(
      1, 2);  // Value in chunk doesn't matter here.
  //    [20, 36] (45)
  //          \
  //         [21, 45] (45)
  //              \
  //              [22, 40] (40)
  BufferIntervalTree tree;
  tree.Add(20, 36, chunk);
  tree.Add(21, 45, chunk);
  tree.Add(22, 40, chunk);
  EXPECT_TRUE(tree.Remove(21, 45, chunk));
  EXPECT_EQ(tree.GetRoot()->subtree_end, 40);
  EXPECT_TRUE(tree.Remove(20, 36, chunk));
  EXPECT_EQ(tree.GetRoot()->subtree_end, 40);
  EXPECT_TRUE(tree.Remove(22, 40, chunk));
  ASSERT_EQ(tree.GetRoot(), nullptr);
}
TEST_F(IntervalTreeTest, ThreeLevelsLeftLeft) {
  HeapSimulator::Chunk chunk = HeapSimulator::Chunk::FromOffsetSize(
      1, 2);  // Value in chunk doesn't matter here.
  //    [20, 36] (45)
  //       /
  //  [10, 45] (45)
  //      /
  // [1, 40] (40)
  BufferIntervalTree tree;
  tree.Add(20, 36, chunk);
  tree.Add(10, 45, chunk);
  tree.Add(1, 40, chunk);
  EXPECT_TRUE(tree.Remove(10, 45, chunk));
  EXPECT_EQ(tree.GetRoot()->subtree_end, 40);
  EXPECT_TRUE(tree.Remove(1, 40, chunk));
  EXPECT_EQ(tree.GetRoot()->subtree_end, 36);
  EXPECT_TRUE(tree.Remove(20, 36, chunk));
  ASSERT_EQ(tree.GetRoot(), nullptr);
}

TEST_F(IntervalTreeTest, ThreeLevelsLeftRight) {
  HeapSimulator::Chunk chunk = HeapSimulator::Chunk::FromOffsetSize(
      1, 2);  // Value in chunk doesn't matter here.
  //    [20, 36] (45)
  //       /
  //  [10, 45] (45)
  //      \
  //     [15, 40] (40)
  BufferIntervalTree tree;
  tree.Add(20, 36, chunk);
  tree.Add(10, 45, chunk);
  tree.Add(15, 40, chunk);
  EXPECT_TRUE(tree.Remove(10, 45, chunk));
  EXPECT_EQ(tree.GetRoot()->subtree_end, 40);
  EXPECT_TRUE(tree.Remove(15, 40, chunk));
  EXPECT_EQ(tree.GetRoot()->subtree_end, 36);
  EXPECT_TRUE(tree.Remove(20, 36, chunk));
  ASSERT_EQ(tree.GetRoot(), nullptr);
}

TEST_F(IntervalTreeTest, ThreeLevelsRightLeft) {
  HeapSimulator::Chunk chunk = HeapSimulator::Chunk::FromOffsetSize(
      1, 2);  // Value in chunk doesn't matter here.
  //    [20, 36] (45)
  //          \
  //         [25, 45] (45)
  //           /
  //       [22, 40] (40)
  BufferIntervalTree tree;
  tree.Add(20, 36, chunk);
  tree.Add(25, 45, chunk);
  tree.Add(22, 40, chunk);
  EXPECT_TRUE(tree.Remove(25, 45, chunk));
  EXPECT_EQ(tree.GetRoot()->subtree_end, 40);
  EXPECT_TRUE(tree.Remove(20, 36, chunk));
  EXPECT_EQ(tree.GetRoot()->subtree_end, 40);
  EXPECT_TRUE(tree.Remove(22, 40, chunk));
  ASSERT_EQ(tree.GetRoot(), nullptr);
}

TEST_F(IntervalTreeTest, ThreeLevelsRightLeftChunkDifferent) {
  HeapSimulator::Chunk chunk1 = HeapSimulator::Chunk::FromOffsetSize(1, 2);
  HeapSimulator::Chunk chunk2 = HeapSimulator::Chunk::FromOffsetSize(2, 3);
  HeapSimulator::Chunk chunk3 = HeapSimulator::Chunk::FromOffsetSize(3, 4);
  //    [20, 36] (45) Chunk1({1, 2})
  //          \
  //         [25, 45] (45) Chunk2({2, 3})
  //           /
  //       [22, 40] (40) Chunk3({3, 4})
  BufferIntervalTree tree;
  tree.Add(20, 36, chunk1);
  tree.Add(25, 45, chunk2);
  tree.Add(22, 40, chunk3);
  EXPECT_TRUE(tree.Remove(25, 45, chunk2));
  // Chunk 1 is till the root after removing chunk 2.
  EXPECT_EQ(tree.GetRoot()->subtree_end, 40);
  EXPECT_EQ(tree.GetRoot()->chunk.offset, 1);
  EXPECT_EQ(tree.GetRoot()->chunk.size, 2);
  EXPECT_TRUE(tree.Remove(20, 36, chunk1));
  // Chunk 3 becomes the root now.
  EXPECT_EQ(tree.GetRoot()->subtree_end, 40);
  EXPECT_EQ(tree.GetRoot()->chunk.offset, 3);
  EXPECT_EQ(tree.GetRoot()->chunk.size, 4);
  EXPECT_TRUE(tree.Remove(22, 40, chunk3));
  ASSERT_EQ(tree.GetRoot(), nullptr);
}

TEST_F(IntervalTreeTest, BufferIntervalTreeToAsciiArt) {
  // Buffer 1: memory block [0, 16), time interval [15, 25]
  // Buffer 2: memory block [16, 48), time interval [15, 19]
  // Buffer 3: memory block [32, 64), time interval [20, 22]
  BufferIntervalTree tree;
  tree.Add(15, 25, HeapSimulator::Chunk::FromOffsetEnd(0, 16));
  tree.Add(15, 19, HeapSimulator::Chunk::FromOffsetEnd(16, 48));
  tree.Add(20, 22, HeapSimulator::Chunk::FromOffsetEnd(32, 64));
  std::string output = tree.NodesOverlappingInTimeToAsciiArt(
      /*start=*/18, /*end=*/23, /*group_size=*/3);
  EXPECT_THAT(output, HasSubstr("Memory map for time: [18,23], "
                                "memory_block_size: 16, group_size: 3"));
  EXPECT_THAT(output, HasSubstr("..# ##. 64"));
  EXPECT_THAT(output, HasSubstr("### ##. 48"));
  EXPECT_THAT(output, HasSubstr("##. ... 32"));
  EXPECT_THAT(output, HasSubstr("### ### 16"));
  EXPECT_THAT(output, HasSubstr("890 123"));
}

TEST_F(IntervalTreeTest, BufferIntervalTreeToAsciiArtTooLarge) {
  BufferIntervalTree tree;
  tree.Add(0, 4, HeapSimulator::Chunk::FromOffsetEnd(0, 128));
  tree.Add(5, 10, HeapSimulator::Chunk::FromOffsetEnd(1, 129));
  std::string output = tree.NodesOverlappingInTimeToAsciiArt(
      /*start=*/0, /*end=*/10, /*group_size=*/3);
  EXPECT_THAT(
      output,
      HasSubstr(
          "Cannot print memory usage to ASCII art. Printing nodes instead!"));
  EXPECT_THAT(output, HasSubstr("start: 0 end: 4 chunk: [0,128)"));
  EXPECT_THAT(output, HasSubstr("start: 5 end: 10 chunk: [1,129)"));
}

TEST_F(IntervalTreeTest, BufferIntervalTreeToAsciiArtFreeMemory) {
  BufferIntervalTree tree;
  tree.Add(5, 10, HeapSimulator::Chunk::FromOffsetEnd(0, 16));
  std::string output = tree.NodesOverlappingInTimeToAsciiArt(
      /*start=*/0, /*end=*/4, /*group_size=*/10);
  EXPECT_THAT(output, StrEq("No nodes overlapping in time. Memory is free!"));
}

TEST_F(IntervalTreeTest, BufferIntervalTreeMemoryUsedInInterval) {
  // Buffer 1: memory block [0, 16), time interval [15, 25]
  // Buffer 2: memory block [16, 48), time interval [15, 19]
  // Buffer 3: memory block [32, 64), time interval [20, 22]
  BufferIntervalTree tree;
  tree.Add(15, 25, HeapSimulator::Chunk::FromOffsetEnd(0, 16));
  tree.Add(15, 19, HeapSimulator::Chunk::FromOffsetEnd(16, 48));
  tree.Add(20, 22, HeapSimulator::Chunk::FromOffsetEnd(32, 64));
  std::vector<int64_t> memory_used_by_time = tree.MemoryUsedInInterval(
      /*start=*/18, /*end=*/23);
  std::vector<int64_t> expected_memory_used_by_time = {48, 48, 48, 48, 48, 16};
  EXPECT_THAT(memory_used_by_time, ContainerEq(expected_memory_used_by_time));
}

TEST_F(IntervalTreeTest, BufferIntervalTreeHeapSize) {
  // Buffer 1: memory block [0, 16), time interval [15, 26]
  // Buffer 2: memory block [16, 48), time interval [17, 24]
  // Buffer 3: memory block [32, 64), time interval [20, 22]
  BufferIntervalTree tree;
  tree.Add(15, 26, HeapSimulator::Chunk::FromOffsetEnd(0, 16));
  tree.Add(17, 24, HeapSimulator::Chunk::FromOffsetEnd(16, 48));
  tree.Add(20, 22, HeapSimulator::Chunk::FromOffsetEnd(32, 64));
  EXPECT_THAT(tree.HeapSizeInInterval(15, 16), 16);
  EXPECT_THAT(tree.HeapSizeInInterval(15, 19), 48);
  EXPECT_THAT(tree.HeapSizeInInterval(15, 22), 64);
  EXPECT_THAT(tree.HeapSizeInInterval(23, 24), 48);
  EXPECT_THAT(tree.HeapSizeInInterval(25, 26), 16);
}

// Sorted, disjoint memory ranges covered by `chunks`; adjacent ranges merge.
std::vector<std::pair<int64_t, int64_t>> UnionOfRanges(
    std::vector<HeapSimulator::Chunk> chunks) {
  std::sort(chunks.begin(), chunks.end(),
            [](const HeapSimulator::Chunk& a, const HeapSimulator::Chunk& b) {
              return a.offset < b.offset;
            });
  std::vector<std::pair<int64_t, int64_t>> ranges;
  for (const HeapSimulator::Chunk& chunk : chunks) {
    if (!ranges.empty() && chunk.offset <= ranges.back().second) {
      ranges.back().second = std::max(ranges.back().second, chunk.chunk_end());
    } else {
      ranges.push_back({chunk.offset, chunk.chunk_end()});
    }
  }
  return ranges;
}

std::vector<HeapSimulator::Chunk> ChunksOfNodesOverlapping(
    const BufferIntervalTree& tree, int64_t start, int64_t end) {
  std::vector<HeapSimulator::Chunk> chunks;
  tree.ApplyToNodesOverlappingInTime(
      start, end, [&chunks](const BufferIntervalTreeNode* node) {
        chunks.push_back(node->chunk);
      });
  return chunks;
}

std::vector<HeapSimulator::Chunk> OccupiedRangesOverlapping(
    const BufferIntervalTree& tree, int64_t start, int64_t end) {
  std::vector<HeapSimulator::Chunk> chunks;
  tree.AppendOccupiedRangesOverlappingInTime(start, end, &chunks);
  return chunks;
}

TEST_F(IntervalTreeTest, OccupiedRangesMatchNodeUnionUnderRandomAdds) {
  // Random chunks whose offsets reuse a small set of slots, so ranges merge
  // and split in every combination, interleaved with random queries, some of
  // them partly or wholly outside the time span seen so far. The last round
  // runs near 2^40 so the index grows through many capacity doublings.
  std::mt19937_64 rng(1234);
  for (int round = 0; round < 5; ++round) {
    BufferIntervalTree tree;
    const int64_t base_time = round == 4 ? (int64_t{1} << 40) : 0;
    const int64_t max_time = 1 + (round * 977) % 3000;
    for (int step = 0; step < 600; ++step) {
      int64_t start = base_time + rng() % max_time;
      int64_t end = start + rng() % (base_time + max_time - start);
      if (rng() % 3 != 0) {
        int64_t offset = 16 * (rng() % 24);
        int64_t size = 16 * (1 + rng() % 5);
        tree.Add(start, end,
                 HeapSimulator::Chunk::FromOffsetSize(offset, size));
      }
      if (rng() % 4 == 0) {
        start -= static_cast<int64_t>(rng() % 50);
        end += static_cast<int64_t>(rng() % 50);
      }
      ASSERT_EQ(UnionOfRanges(OccupiedRangesOverlapping(tree, start, end)),
                UnionOfRanges(ChunksOfNodesOverlapping(tree, start, end)))
          << "round " << round << " step " << step << " query [" << start
          << ", " << end << "]";
      ASSERT_TRUE(tree.IsOccupiedRangeIndexActiveForTesting());
      if (step % 50 == 0) {
        // A query covering every time reads the root's own subtree list,
        // which capacity growth must carry over.
        const int64_t all = std::numeric_limits<int64_t>::max();
        ASSERT_EQ(UnionOfRanges(OccupiedRangesOverlapping(tree, 0, all)),
                  UnionOfRanges(ChunksOfNodesOverlapping(tree, 0, all)))
            << "round " << round << " step " << step;
      }
    }
    // Clear restarts the index: the next query builds an empty one.
    tree.Clear();
    EXPECT_FALSE(tree.IsOccupiedRangeIndexActiveForTesting());
    EXPECT_TRUE(OccupiedRangesOverlapping(tree, 0, max_time).empty());
    EXPECT_TRUE(tree.IsOccupiedRangeIndexActiveForTesting());
  }
}

TEST_F(IntervalTreeTest, OccupiedRangesFollowRemove) {
  BufferIntervalTree tree;
  const HeapSimulator::Chunk low = HeapSimulator::Chunk::FromOffsetEnd(0, 16);
  const HeapSimulator::Chunk high = HeapSimulator::Chunk::FromOffsetEnd(32, 64);
  tree.Add(10, 20, low);
  tree.Add(15, 30, high);
  EXPECT_THAT(UnionOfRanges(OccupiedRangesOverlapping(tree, 0, 12)),
              ContainerEq(std::vector<std::pair<int64_t, int64_t>>{{0, 16}}));
  ASSERT_TRUE(tree.IsOccupiedRangeIndexActiveForTesting());
  // A built index cannot follow a Remove; the nodes answer until Clear.
  ASSERT_TRUE(tree.Remove(10, 20, low));
  EXPECT_FALSE(tree.IsOccupiedRangeIndexActiveForTesting());
  EXPECT_TRUE(OccupiedRangesOverlapping(tree, 0, 12).empty());
  EXPECT_THAT(UnionOfRanges(OccupiedRangesOverlapping(tree, 18, 40)),
              ContainerEq(std::vector<std::pair<int64_t, int64_t>>{{32, 64}}));
  tree.Add(0, 5, low);
  EXPECT_THAT(UnionOfRanges(OccupiedRangesOverlapping(tree, 0, 12)),
              ContainerEq(std::vector<std::pair<int64_t, int64_t>>{{0, 16}}));
  EXPECT_FALSE(tree.IsOccupiedRangeIndexActiveForTesting());
  tree.Clear();
  tree.Add(10, 20, high);
  EXPECT_THAT(UnionOfRanges(OccupiedRangesOverlapping(tree, 0, 12)),
              ContainerEq(std::vector<std::pair<int64_t, int64_t>>{{32, 64}}));
  EXPECT_TRUE(tree.IsOccupiedRangeIndexActiveForTesting());

  // A Remove before the first query leaves an exact index to be built.
  BufferIntervalTree unbuilt;
  unbuilt.Add(10, 20, low);
  unbuilt.Add(15, 30, high);
  ASSERT_TRUE(unbuilt.Remove(10, 20, low));
  EXPECT_TRUE(OccupiedRangesOverlapping(unbuilt, 0, 12).empty());
  EXPECT_THAT(UnionOfRanges(OccupiedRangesOverlapping(unbuilt, 18, 40)),
              ContainerEq(std::vector<std::pair<int64_t, int64_t>>{{32, 64}}));
  EXPECT_TRUE(unbuilt.IsOccupiedRangeIndexActiveForTesting());
}

TEST_F(IntervalTreeTest, OccupiedRangesKeepNodeSemanticsForOddInputs) {
  // An inverted query interval matches the nodes containing [end, start]
  // (the index would report nothing).
  BufferIntervalTree tree;
  tree.Add(2, 8, HeapSimulator::Chunk::FromOffsetEnd(0, 16));
  tree.Add(5, 6, HeapSimulator::Chunk::FromOffsetEnd(16, 32));
  EXPECT_THAT(UnionOfRanges(OccupiedRangesOverlapping(tree, 6, 4)),
              ContainerEq(std::vector<std::pair<int64_t, int64_t>>{{0, 16}}));

  // A zero sized chunk is reported as is, even inside an occupied range where
  // merging would swallow it: it separates free space without occupying any.
  // Adding it to a built index turns the index off.
  BufferIntervalTree walls;
  walls.Add(0, 10, HeapSimulator::Chunk::FromOffsetSize(4, 4));
  ASSERT_EQ(OccupiedRangesOverlapping(walls, 3, 4).size(), 1);
  ASSERT_TRUE(walls.IsOccupiedRangeIndexActiveForTesting());
  walls.Add(0, 10, HeapSimulator::Chunk::FromOffsetSize(5, 0));
  std::vector<HeapSimulator::Chunk> chunks =
      OccupiedRangesOverlapping(walls, 3, 4);
  ASSERT_EQ(chunks.size(), 2);
  std::sort(chunks.begin(), chunks.end(),
            [](const HeapSimulator::Chunk& a, const HeapSimulator::Chunk& b) {
              return a.offset < b.offset;
            });
  EXPECT_EQ(chunks[0], HeapSimulator::Chunk::FromOffsetSize(4, 4));
  EXPECT_EQ(chunks[1], HeapSimulator::Chunk::FromOffsetSize(5, 0));
  EXPECT_FALSE(walls.IsOccupiedRangeIndexActiveForTesting());

  // Negative start times are outside the index's domain.
  BufferIntervalTree negative;
  negative.Add(-3, 4, HeapSimulator::Chunk::FromOffsetEnd(0, 16));
  negative.Add(2, 9, HeapSimulator::Chunk::FromOffsetEnd(16, 32));
  EXPECT_THAT(UnionOfRanges(OccupiedRangesOverlapping(negative, -5, -1)),
              ContainerEq(std::vector<std::pair<int64_t, int64_t>>{{0, 16}}));
  EXPECT_THAT(UnionOfRanges(OccupiedRangesOverlapping(negative, 3, 3)),
              ContainerEq(std::vector<std::pair<int64_t, int64_t>>{{0, 32}}));
  EXPECT_FALSE(negative.IsOccupiedRangeIndexActiveForTesting());

  // So are inverted intervals and times at or beyond 2^62.
  BufferIntervalTree inverted;
  inverted.Add(8, 3, HeapSimulator::Chunk::FromOffsetEnd(0, 16));
  EXPECT_THAT(UnionOfRanges(OccupiedRangesOverlapping(inverted, 0, 10)),
              ContainerEq(std::vector<std::pair<int64_t, int64_t>>{{0, 16}}));
  EXPECT_FALSE(inverted.IsOccupiedRangeIndexActiveForTesting());
  BufferIntervalTree far;
  far.Add(0, int64_t{1} << 62, HeapSimulator::Chunk::FromOffsetEnd(0, 16));
  EXPECT_THAT(UnionOfRanges(OccupiedRangesOverlapping(far, 5, 5)),
              ContainerEq(std::vector<std::pair<int64_t, int64_t>>{{0, 16}}));
  EXPECT_FALSE(far.IsOccupiedRangeIndexActiveForTesting());
}

class SlicedBufferIntervalTest : public ::testing::Test {
 public:
  using HeapTy = GlobalDecreasingSizeBestFitHeap<HloValue>;
  using ColocationTy = absl::InlinedVector<const HloValue*, 2>;

  static std::tuple<const HloValue*, int64_t, int64_t, int64_t,
                    const ColocationTy&, bool>
  BufferIntervalToTuple(const HeapTy::BufferInterval& buffer_interval) {
    return std::make_tuple(buffer_interval.buffer, buffer_interval.size,
                           buffer_interval.start, buffer_interval.end,
                           std::ref(buffer_interval.colocations),
                           buffer_interval.need_allocation);
  }

  SlicedBufferIntervalTest() {
    HloModuleConfig config;
    module_ = std::make_unique<HloModule>("TestModule", config);

    Shape f32vec4 = ShapeUtil::MakeShape(F32, {4});

    auto builder = HloComputation::Builder("TestComputation");
    auto p0 = builder.AddInstruction(
        HloInstruction::CreateParameter(0, f32vec4, "p0"));
    auto p1 = builder.AddInstruction(
        HloInstruction::CreateParameter(1, f32vec4, "p1"));
    builder.AddInstruction(
        HloInstruction::CreateBinary(f32vec4, HloOpcode::kAdd, p0, p1));

    module_->AddEntryComputation(builder.Build());

    p0_value_ = std::make_unique<HloValue>(0, p0, ShapeIndex{});
    p1_value_ = std::make_unique<HloValue>(0, p1, ShapeIndex{});

    full_buffer_interval_ = HeapTy::BufferInterval({
        p0_value_.get(),
        /*size=*/20,
        /*start=*/100,
        /*end=*/200,
        /*colocations=*/{p1_value_.get()},
        /*need_allocation=*/true,
    });
    sliced_buffer_interval_ = std::make_unique<HeapTy::SlicedBufferInterval>(
        HeapTy::SlicedBufferInterval::CreateConstInterval(
            full_buffer_interval_));
    mutable_sliced_buffer_interval_ =
        std::make_unique<HeapTy::SlicedBufferInterval>(
            HeapTy::SlicedBufferInterval::CreateMutableInterval(
                full_buffer_interval_));
  }

 protected:
  std::unique_ptr<HloModule> module_;
  std::unique_ptr<HloValue> p0_value_;
  std::unique_ptr<HloValue> p1_value_;
  HeapTy::BufferInterval full_buffer_interval_;
  std::unique_ptr<const HeapTy::SlicedBufferInterval> sliced_buffer_interval_;
  std::unique_ptr<HeapTy::SlicedBufferInterval> mutable_sliced_buffer_interval_;
};

TEST_F(SlicedBufferIntervalTest, NoSlices) {
  EXPECT_EQ(
      BufferIntervalToTuple(sliced_buffer_interval_->full_buffer_interval()),
      BufferIntervalToTuple(full_buffer_interval_));
  EXPECT_EQ(sliced_buffer_interval_->num_slices(), 1);
  EXPECT_THAT(sliced_buffer_interval_->SliceSizesSortedByOffset(),
              ::testing::ElementsAre(20));
  EXPECT_EQ(BufferIntervalToTuple(
                sliced_buffer_interval_->IntervalForMakeFreeChunks(0)),
            BufferIntervalToTuple(full_buffer_interval_));
  EXPECT_EQ(BufferIntervalToTuple(
                mutable_sliced_buffer_interval_->full_buffer_interval()),
            BufferIntervalToTuple(full_buffer_interval_));
}

TEST_F(SlicedBufferIntervalTest, Sliced) {
  std::vector<int64_t> slice_sizes = {4, 5, 5, 6};
  mutable_sliced_buffer_interval_->Slice(absl::Span<int64_t>(slice_sizes));

  EXPECT_EQ(mutable_sliced_buffer_interval_->num_slices(), 4);
  EXPECT_THAT(mutable_sliced_buffer_interval_->SliceSizesSortedByOffset(),
              ::testing::ElementsAre(4, 5, 5, 6));

  mutable_sliced_buffer_interval_->UpdateInclusiveSliceStartTimes(
      {100, 125, 150, 175});

  EXPECT_EQ(BufferIntervalToTuple(
                mutable_sliced_buffer_interval_->IntervalForMakeFreeChunks(0)),
            BufferIntervalToTuple(
                {p0_value_.get(), 4, 100, 124, ColocationTy(), true}));
  EXPECT_EQ(BufferIntervalToTuple(
                mutable_sliced_buffer_interval_->IntervalForMakeFreeChunks(1)),
            BufferIntervalToTuple(
                {p0_value_.get(), 4, 125, 149, ColocationTy(), true}));
  EXPECT_EQ(BufferIntervalToTuple(
                mutable_sliced_buffer_interval_->IntervalForMakeFreeChunks(2)),
            BufferIntervalToTuple(
                {p0_value_.get(), 4, 150, 174, ColocationTy(), true}));
  EXPECT_EQ(BufferIntervalToTuple(
                mutable_sliced_buffer_interval_->IntervalForMakeFreeChunks(3)),
            BufferIntervalToTuple({p0_value_.get(), 20, 175, 200,
                                   ColocationTy({p1_value_.get()}), true}));
  EXPECT_EQ(BufferIntervalToTuple(
                mutable_sliced_buffer_interval_->full_buffer_interval()),
            BufferIntervalToTuple({p0_value_.get(), 20, 100, 200,
                                   ColocationTy({p1_value_.get()}), true}));

  mutable_sliced_buffer_interval_->UpdateExclusiveSliceStartTimes(
      {100, 125, 150, 175});

  EXPECT_EQ(BufferIntervalToTuple(
                mutable_sliced_buffer_interval_->IntervalForMakeFreeChunks(0)),
            BufferIntervalToTuple(
                {p0_value_.get(), 4, 101, 125, ColocationTy(), true}));
  EXPECT_EQ(BufferIntervalToTuple(
                mutable_sliced_buffer_interval_->IntervalForMakeFreeChunks(1)),
            BufferIntervalToTuple(
                {p0_value_.get(), 4, 126, 150, ColocationTy(), true}));
  EXPECT_EQ(BufferIntervalToTuple(
                mutable_sliced_buffer_interval_->IntervalForMakeFreeChunks(2)),
            BufferIntervalToTuple(
                {p0_value_.get(), 4, 151, 175, ColocationTy(), true}));
  EXPECT_EQ(BufferIntervalToTuple(
                mutable_sliced_buffer_interval_->IntervalForMakeFreeChunks(3)),
            BufferIntervalToTuple({p0_value_.get(), 20, 176, 200,
                                   ColocationTy({p1_value_.get()}), true}));
  EXPECT_EQ(BufferIntervalToTuple(
                mutable_sliced_buffer_interval_->full_buffer_interval()),
            BufferIntervalToTuple({p0_value_.get(), 20, 101, 200,
                                   ColocationTy({p1_value_.get()}), true}));

  mutable_sliced_buffer_interval_->UpdateEndTime(300);

  // Only the BufferInterval for the last slice time should have changed end
  // times.
  EXPECT_EQ(mutable_sliced_buffer_interval_->IntervalForMakeFreeChunks(2).end,
            175);
  EXPECT_EQ(BufferIntervalToTuple(
                mutable_sliced_buffer_interval_->IntervalForMakeFreeChunks(3)),
            BufferIntervalToTuple({p0_value_.get(), 20, 176, 300,
                                   ColocationTy({p1_value_.get()}), true}));
  EXPECT_EQ(BufferIntervalToTuple(
                mutable_sliced_buffer_interval_->full_buffer_interval()),
            BufferIntervalToTuple({p0_value_.get(), 20, 101, 300,
                                   ColocationTy({p1_value_.get()}), true}));
}

class SlicedAllocationFinderTest : public ::testing::Test {
 public:
  using HeapTy = GlobalDecreasingSizeBestFitHeap<HloValue>;
  using FreeChunks = typename HeapTy::FreeChunks;
  using Chunk = HeapSimulator::Chunk;
  using Finder = typename HeapTy::SlicedAllocationFinder;

 protected:
  std::unique_ptr<SliceTimePermutationIterator> NewPermutationIterator(
      int64_t num_slices) {
    // For these tests, map each slice time to a unique incrementing start time.
    std::vector<int64_t> inclusive_start_times;
    inclusive_start_times.reserve(num_slices);
    for (int64_t start_time = 0; start_time < num_slices; ++start_time) {
      inclusive_start_times.push_back(start_time);
    }

    return SliceTimePermutationIterator::CreateForNewAllocation(
        SliceTimePermutationIterator::Ty::kAll, inclusive_start_times);
  }
};

TEST_F(SlicedAllocationFinderTest, NoSlices) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t0 |xxxxx  xxx                              xxxxx000xxxxxxxxxxxx          x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space

The full buffer goes in the smallest chunk that fits.
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 7},
          {10, 40},
          {45, 48},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(free_chunks_per_slice_time, sorted_slice_sizes,
                max_colocation_size, preferred_offset, alignment,
                NewPermutationIterator(sorted_slice_sizes.size()));

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(Chunk::FromOffsetSize(45, 3),
                                     Chunk::FromOffsetSize(48, 0)));
}

TEST_F(SlicedAllocationFinderTest, NoSlicesLargerMaxColloc) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t0 |xxxxx  xxx                              xxxxx   xxxxxxxxxxxx000       x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space

The max colocation size does not fit in the smallest free chunk.
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 7},
          {10, 40},
          {45, 48},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3};
  int64_t max_colocation_size = 6;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(free_chunks_per_slice_time, sorted_slice_sizes,
                max_colocation_size, preferred_offset, alignment,
                NewPermutationIterator(sorted_slice_sizes.size()));

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(Chunk::FromOffsetSize(60, 3),
                                     Chunk::FromOffsetSize(63, 3)));
}

TEST_F(SlicedAllocationFinderTest, NoSlicesSmallestTie) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t0 |xxxxx  xxx000xx                         xxxxx   xxxxxxxxxxxx          x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space

Multiple free chunks have size 3. We pick the one with the smallest offset.
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 7},
          {10, 13},
          {15, 40},
          {45, 48},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(free_chunks_per_slice_time, sorted_slice_sizes,
                max_colocation_size, preferred_offset, alignment,
                NewPermutationIterator(sorted_slice_sizes.size()));

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(Chunk::FromOffsetSize(10, 3),
                                     Chunk::FromOffsetSize(13, 0)));
}

TEST_F(SlicedAllocationFinderTest, LeftHole) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t2 |xxxxx  xxx                              xxxxx000111222xxxxxx          x
t1 |xxxxx  xxx                              xxxxx000111xxxxxxxxx          x
t0 |xxxxx  xxx                              xxxxx000xxxxxxxxxxxx          x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 7},
          {10, 40},
          {45, 48},
          {60, 70},
      },
      // Slice time 1
      {
          {5, 7},
          {10, 40},
          {45, 51},
          {60, 70},
      },
      // Slice time 2
      {
          {5, 7},
          {10, 40},
          {45, 54},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3, 3, 3};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(free_chunks_per_slice_time, sorted_slice_sizes,
                max_colocation_size, preferred_offset, alignment,
                NewPermutationIterator(sorted_slice_sizes.size()));

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(45, 3), Chunk::FromOffsetSize(48, 3),
                  Chunk::FromOffsetSize(51, 3), Chunk::FromOffsetSize(54, 0)));
}

TEST_F(SlicedAllocationFinderTest, RightHole) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t2 |xxxxx  xxx                              xxxxx000111222xxxxxx          x
t1 |xxxxx  xxx                              xxxxxxxx111222xxxxxx          x
t0 |xxxxx  xxx                              xxxxxxxxxxx222xxxxxx          x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 7},
          {10, 40},
          {51, 54},
          {60, 70},
      },
      // Slice time 1
      {
          {5, 7},
          {10, 40},
          {48, 54},
          {60, 70},
      },
      // Slice time 2
      {
          {5, 7},
          {10, 40},
          {45, 54},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3, 3, 3};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(free_chunks_per_slice_time, sorted_slice_sizes,
                max_colocation_size, preferred_offset, alignment,
                NewPermutationIterator(sorted_slice_sizes.size()));

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(51, 3), Chunk::FromOffsetSize(48, 3),
                  Chunk::FromOffsetSize(45, 3), Chunk::FromOffsetSize(54, 0)));
}

TEST_F(SlicedAllocationFinderTest, MiddleHole) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t2 |xxxxx  xxx                              xxxxx000111222xxxxxx          x
t1 |xxxxx  xxx                              xxxxxxxx111222xxxxxx          x
t0 |xxxxx  xxx                              xxxxxxxx111xxxxxxxxx          x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 7},
          {10, 40},
          {48, 51},
          {60, 70},
      },
      // Slice time 1
      {
          {5, 7},
          {10, 40},
          {48, 54},
          {60, 70},
      },
      // Slice time 2
      {
          {5, 7},
          {10, 40},
          {45, 54},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3, 3, 3};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(free_chunks_per_slice_time, sorted_slice_sizes,
                max_colocation_size, preferred_offset, alignment,
                NewPermutationIterator(sorted_slice_sizes.size()));

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(48, 3), Chunk::FromOffsetSize(51, 3),
                  Chunk::FromOffsetSize(45, 3), Chunk::FromOffsetSize(54, 0)));
}

TEST_F(SlicedAllocationFinderTest, ManyHoles) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t2 |xxxxx                          xxxxx    000111222              xx  xxxxxxx
t1 |xxxxx                          xxxxxxx  000 xx222  xxx     xxx  xxxxxxx
t0 |xxxxx                          xxxxxxxx   xxxx222  xxx     xxx  xxxxxxx
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space

Note, the free chunk @t1 offset 38 is not aligned with the free chunk @t0
offset 39 in a way that would fit any offset of the slices. (A slice can't be
subsliced by MSA.)
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 31},
          {39, 42},
          {46, 51},
          {54, 60},
          {62, 64},
      },
      // Slice time 1
      {
          {5, 31},
          {38, 44},
          {46, 51},
          {54, 59},
          {62, 64},
      },
      // Slice time 2
      {
          {5, 31},
          {36, 59},
          {62, 64},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3, 3, 3};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(free_chunks_per_slice_time, sorted_slice_sizes,
                max_colocation_size, preferred_offset, alignment,
                NewPermutationIterator(sorted_slice_sizes.size()));

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(46, 3), Chunk::FromOffsetSize(40, 3),
                  Chunk::FromOffsetSize(43, 3), Chunk::FromOffsetSize(49, 0)));
}

TEST_F(SlicedAllocationFinderTest, EarlySliceTimesHaveLargeFreeChunks) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t2 |xxxxx  xxx                              xxxxx000111222xxxxxx          x
t1 |xxxxx                    xxx            xxxxxxxx111222xxxxxx          x
t0 |xxxxxx                                          111                 xxx
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {6, 68},
      },
      // Slice time 1
      {
          {5, 25},
          {28, 40},
          {48, 54},
          {60, 70},
      },
      // Slice time 2
      {
          {5, 7},
          {10, 40},
          {45, 54},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3, 3, 3};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(free_chunks_per_slice_time, sorted_slice_sizes,
                max_colocation_size, preferred_offset, alignment,
                NewPermutationIterator(sorted_slice_sizes.size()));

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(48, 3), Chunk::FromOffsetSize(51, 3),
                  Chunk::FromOffsetSize(45, 3), Chunk::FromOffsetSize(54, 0)));
}

TEST_F(SlicedAllocationFinderTest, DifferentSliceSizes1) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t2 |xxxxx  xxx                              xx000001112222xxxxxx          x
t1 |xxxxx  xxx                              xxxxxx 1112222xxxxxx          x
t0 |xxxxx  xxx                              xxxxxx 111 xxxxxxxxx          x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 7},
          {10, 40},
          {46, 51},
          {60, 70},
      },
      // Slice time 1
      {
          {5, 7},
          {10, 40},
          {46, 54},
          {60, 70},
      },
      // Slice time 2
      {
          {5, 7},
          {10, 40},
          {42, 54},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {5, 3, 4};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(free_chunks_per_slice_time, sorted_slice_sizes,
                max_colocation_size, preferred_offset, alignment,
                NewPermutationIterator(sorted_slice_sizes.size()));

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(47, 3), Chunk::FromOffsetSize(50, 4),
                  Chunk::FromOffsetSize(42, 5), Chunk::FromOffsetSize(54, 0)));
}

TEST_F(SlicedAllocationFinderTest, DifferentSliceSizes2) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t2 |xxxxx  xxx000001112222                  xx            xxxxxx          x
t1 |xxxxx  xxx00000111                      xxxxxx        xxxxxx          x
t0 |xxxxx  xxx00000                         xxxxxx   xxxxxxxxxxx          x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 7},
          {10, 40},
          {46, 49},
          {60, 70},
      },
      // Slice time 1
      {
          {5, 7},
          {10, 40},
          {46, 54},
          {60, 70},
      },
      // Slice time 2
      {
          {5, 7},
          {10, 40},
          {42, 54},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {5, 3, 4};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(free_chunks_per_slice_time, sorted_slice_sizes,
                max_colocation_size, preferred_offset, alignment,
                NewPermutationIterator(sorted_slice_sizes.size()));

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(10, 5), Chunk::FromOffsetSize(15, 3),
                  Chunk::FromOffsetSize(18, 4), Chunk::FromOffsetSize(22, 0)));
}

TEST_F(SlicedAllocationFinderTest, ZeroSizeFreeChunk) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t2 |xxxxxxxxxx                              xxxxx         xxxxxx000111222 x
t1 |xxxxxxxxxx                              xxxxx      xxxxxxxxx000111    x
t0 |xxxxxxxxxx                              xxxxxxxxxxxxxxxxxxxx000       x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 5},
          {10, 40},
          {45, 48},
          {60, 70},
      },
      // Slice time 1
      {
          {5, 7},
          {10, 40},
          {45, 51},
          {60, 70},
      },
      // Slice time 2
      {
          {5, 7},
          {10, 40},
          {45, 45},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3, 3, 3};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(free_chunks_per_slice_time, sorted_slice_sizes,
                max_colocation_size, preferred_offset, alignment,
                NewPermutationIterator(sorted_slice_sizes.size()));

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(60, 3), Chunk::FromOffsetSize(63, 3),
                  Chunk::FromOffsetSize(66, 3), Chunk::FromOffsetSize(69, 0)));
}

TEST_F(SlicedAllocationFinderTest, LargerMaxColloc) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t2 |xxxxx  xxx                              xxxxx         xxxxxx000111222 x
t1 |xxxxx  xxx                              xxxxxxxx      xxxxxx000111    x
t0 |xxxxx  xxx                              xxxxxxxx   xxxxxxxxx000       x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space
  */
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 7},
          {10, 40},
          {48, 51},
          {60, 70},
      },
      // Slice time 1
      {
          {5, 7},
          {10, 40},
          {48, 54},
          {60, 70},
      },
      // Slice time 2
      {
          {5, 7},
          {10, 40},
          {45, 54},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3, 3, 3};
  int64_t max_colocation_size = 10;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(free_chunks_per_slice_time, sorted_slice_sizes,
                max_colocation_size, preferred_offset, alignment,
                NewPermutationIterator(sorted_slice_sizes.size()));

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(60, 3), Chunk::FromOffsetSize(63, 3),
                  Chunk::FromOffsetSize(66, 3), Chunk::FromOffsetSize(69, 1)));
}

TEST_F(SlicedAllocationFinderTest, PreferredOffsetFit) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t2 |xxxxx  xxx          000111222           xxxxx         xxxxxx          x
t1 |xxxxx  xxx          000111              xxxxxxxx      xxxxxx          x
t0 |xxxxx  xxx          000                 xxxxxxxx   xxxxxxxxx          x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 7},
          {10, 40},
          {48, 51},
          {60, 70},
      },
      // Slice time 1
      {
          {5, 7},
          {10, 40},
          {48, 54},
          {60, 70},
      },
      // Slice time 2
      {
          {5, 7},
          {10, 40},
          {45, 54},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3, 3, 3};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = 20;
  int64_t alignment = 1;

  Finder finder(free_chunks_per_slice_time, sorted_slice_sizes,
                max_colocation_size, preferred_offset, alignment,
                NewPermutationIterator(sorted_slice_sizes.size()));

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(20, 3), Chunk::FromOffsetSize(23, 3),
                  Chunk::FromOffsetSize(26, 3), Chunk::FromOffsetSize(29, 0)));
}

TEST_F(SlicedAllocationFinderTest, PreferredOffsetNoFit) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t2 |xxxxx  xxx                              xxxxx000111222xxxxxx          x
t1 |xxxxx  xxx                              xxxxxxxx111222xxxxxx          x
t0 |xxxxx  xxx                              xxxxxxxx111xxxxxxxxx          x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space

The sliced allocation does not fit at the preferred offset.
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 7},
          {10, 40},
          {48, 51},
          {60, 70},
      },
      // Slice time 1
      {
          {5, 7},
          {10, 40},
          {48, 54},
          {60, 70},
      },
      // Slice time 2
      {
          {5, 7},
          {10, 40},
          {45, 54},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3, 3, 3};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = 35;
  int64_t alignment = 1;

  Finder finder(free_chunks_per_slice_time, sorted_slice_sizes,
                max_colocation_size, preferred_offset, alignment,
                NewPermutationIterator(sorted_slice_sizes.size()));

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(48, 3), Chunk::FromOffsetSize(51, 3),
                  Chunk::FromOffsetSize(45, 3), Chunk::FromOffsetSize(54, 0)));
}

TEST_F(SlicedAllocationFinderTest, Misaligned) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t2 |xxxxx  xxx                              xxx 000011112222 xxx          x
t1 |xxxxx  xxx                              xxxxxxx 11112222 xxx          x
t0 |xxxxx  xxx                              xxxxxxx 1111 xxxxxxx          x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space

The IsSliceOffsetAllowedFn is set such that we are only allowed to start slices
on spatial boundaries of 2.
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 7},
          {10, 40},
          {47, 53},
          {60, 70},
      },
      // Slice time 1
      {
          {5, 7},
          {10, 40},
          {47, 57},
          {60, 70},
      },
      // Slice time 2
      {
          {5, 7},
          {10, 40},
          {43, 57},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {4, 4, 4};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = -1;
  int64_t alignment = 2;

  Finder finder(free_chunks_per_slice_time, sorted_slice_sizes,
                max_colocation_size, preferred_offset, alignment,
                NewPermutationIterator(sorted_slice_sizes.size()));

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(48, 4), Chunk::FromOffsetSize(52, 4),
                  Chunk::FromOffsetSize(44, 4), Chunk::FromOffsetSize(56, 0)));
}

TEST_F(SlicedAllocationFinderTest, PreferredOffsetMisaligned) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t2 |xxxxx  xxx                              xxx 000011112222 xxx          x
t1 |xxxxx  xxx                              xxxxxxx 11112222 xxx          x
t0 |xxxxx  xxx                              xxxxxxx 1111 xxxxxxx          x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space

The IsSliceOffsetAllowedFn is set such that we are only allowed to start slices
on spatial boundaries of 2.
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 7},
          {10, 40},
          {47, 53},
          {60, 70},
      },
      // Slice time 1
      {
          {5, 7},
          {10, 40},
          {47, 57},
          {60, 70},
      },
      // Slice time 2
      {
          {5, 7},
          {10, 40},
          {43, 57},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {4, 4, 4};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = 21;
  int64_t alignment = 2;

  Finder finder(free_chunks_per_slice_time, sorted_slice_sizes,
                max_colocation_size, preferred_offset, alignment,
                NewPermutationIterator(sorted_slice_sizes.size()));

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(48, 4), Chunk::FromOffsetSize(52, 4),
                  Chunk::FromOffsetSize(44, 4), Chunk::FromOffsetSize(56, 0)));
}

TEST_F(SlicedAllocationFinderTest, CorrectInitialization1) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t1 |xxxxx000111xxxxxxxxxxxxxx      xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
t0 |xxxxx000   xxxx      xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 11},
          {15, 21},
      },
      // Slice time 1
      {
          {5, 11},
          {25, 31},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3, 3};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(free_chunks_per_slice_time, sorted_slice_sizes,
                max_colocation_size, preferred_offset, alignment,
                NewPermutationIterator(sorted_slice_sizes.size()));

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(Chunk::FromOffsetSize(5, 3),
                                     Chunk::FromOffsetSize(8, 3),
                                     Chunk::FromOffsetSize(11, 0)));
}

TEST_F(SlicedAllocationFinderTest, CorrectInitialization2) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t1 |xxxxx000111     xxxxxxxxxx      xxxxxxxxxx   xxxxxxxxxxxxxxxxxxxxxxxxxx
t0 |xxxxx000        xxxx      xxxxxxxxxxxxxx   xxxxxxxxxxxxxxxxxxxxxxxxxxxx
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 16},
          {20, 26},
          {40, 43},
      },
      // Slice time 1
      {
          {5, 16},
          {26, 32},
          {42, 45},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3, 3};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(free_chunks_per_slice_time, sorted_slice_sizes,
                max_colocation_size, preferred_offset, alignment,
                NewPermutationIterator(sorted_slice_sizes.size()));

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(Chunk::FromOffsetSize(5, 3),
                                     Chunk::FromOffsetSize(8, 3),
                                     Chunk::FromOffsetSize(11, 0)));
}

TEST_F(SlicedAllocationFinderTest, LeftHoleNotAllowedToStartAtFirstOffset) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t2 |xxxxx  xxx                              xxxxx 000111222xxxxx          x
t1 |xxxxx  xxx                              xxxxx 000111xxxxxxxx          x
t0 |xxxxx  xxx                              xxxxx 000xxxxxxxxxxx          x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 7},
          {10, 40},
          {45, 49},
          {60, 70},
      },
      // Slice time 1
      {
          {5, 7},
          {10, 40},
          {45, 52},
          {60, 70},
      },
      // Slice time 2
      {
          {5, 7},
          {10, 40},
          {45, 55},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3, 3, 3};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(
      free_chunks_per_slice_time, sorted_slice_sizes, max_colocation_size,
      preferred_offset, alignment,
      NewPermutationIterator(sorted_slice_sizes.size()),
      /*is_offset_allowed=*/[](int64_t offset) { return offset != 45; });

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(46, 3), Chunk::FromOffsetSize(49, 3),
                  Chunk::FromOffsetSize(52, 3), Chunk::FromOffsetSize(55, 0)));
}

TEST_F(SlicedAllocationFinderTest, LeftHoleAllowedToIncludeNoStartOffset) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t2 |xxxxx  xxx                              xxxxx000111222xxxxxx          x
t1 |xxxxx  xxx                              xxxxx000111xxxxxxxxx          x
t0 |xxxxx  xxx                              xxxxx000xxxxxxxxxxxx          x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 7},
          {10, 40},
          {45, 48},
          {60, 70},
      },
      // Slice time 1
      {
          {5, 7},
          {10, 40},
          {45, 51},
          {60, 70},
      },
      // Slice time 2
      {
          {5, 7},
          {10, 40},
          {45, 54},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3, 3, 3};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(
      free_chunks_per_slice_time, sorted_slice_sizes, max_colocation_size,
      preferred_offset, alignment,
      NewPermutationIterator(sorted_slice_sizes.size()),
      // We're not allowed to start at offset 46, but we can include it.
      /*is_offset_allowed=*/[](int64_t offset) { return offset != 46; });

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(45, 3), Chunk::FromOffsetSize(48, 3),
                  Chunk::FromOffsetSize(51, 3), Chunk::FromOffsetSize(54, 0)));
}

TEST_F(SlicedAllocationFinderTest, RightHoleNotAllowedToStartAtFirstOffset) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t2 |xxxxx  xxx                              xxxxx 000111222xxxxx          x
t1 |xxxxx  xxx                              xxxxxxxx 111222xxxxx          x
t0 |xxxxx  xxx                              xxxxxxxxxxx 222xxxxx          x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 7},
          {10, 40},
          {51, 55},
          {60, 70},
      },
      // Slice time 1
      {
          {5, 7},
          {10, 40},
          {48, 55},
          {60, 70},
      },
      // Slice time 2
      {
          {5, 7},
          {10, 40},
          {45, 55},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3, 3, 3};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(
      free_chunks_per_slice_time, sorted_slice_sizes, max_colocation_size,
      preferred_offset, alignment,
      NewPermutationIterator(sorted_slice_sizes.size()),
      /*is_offset_allowed=*/[](int64_t offset) { return offset != 45; });

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(52, 3), Chunk::FromOffsetSize(49, 3),
                  Chunk::FromOffsetSize(46, 3), Chunk::FromOffsetSize(55, 0)));
}

TEST_F(SlicedAllocationFinderTest, RightHoleNotAllowedOffsetsFindsNewHole) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t2 |xxxxx  xxx                              xxxxx         xxxxxx000111222 x
t1 |xxxxx  xxx                              xxxxxxxx      xxxxxx000111    x
t0 |xxxxx  xxx                              xxxxxxxxxxx   xxxxxx000       x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 7},
          {10, 40},
          {51, 54},
          {60, 70},
      },
      // Slice time 1
      {
          {5, 7},
          {10, 40},
          {48, 54},
          {60, 70},
      },
      // Slice time 2
      {
          {5, 7},
          {10, 40},
          {45, 54},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3, 3, 3};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(
      free_chunks_per_slice_time, sorted_slice_sizes, max_colocation_size,
      preferred_offset, alignment,
      NewPermutationIterator(sorted_slice_sizes.size()),
      /*is_offset_allowed=*/[](int64_t offset) { return offset != 45; });

  EXPECT_THAT(finder.Find(),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(60, 3), Chunk::FromOffsetSize(63, 3),
                  Chunk::FromOffsetSize(66, 3), Chunk::FromOffsetSize(69, 0)));
}

TEST_F(SlicedAllocationFinderTest, FindForOffset) {
  /*
Slice time vs allocation space (x = previously allocated, <number> = index of
                                the slice that will be allocated at the
                                specified position and time):
   ^
t2 |xxxxx  xxx                              xxxxx          xxxxx          x
t1 |xxxxx  xxx                              xxxxx       xxxxxxxx          x
t0 |xxxxx  xxx                              xxxxx    xxxxxxxxxxx          x
   +!----|----!----|----!----|----!----|----!----|----!----|----!----|----!>
         space
*/
  std::vector<FreeChunks> free_chunks_per_slice_time = {
      // Slice time 0
      {
          {5, 7},
          {10, 40},
          {45, 49},
          {60, 70},
      },
      // Slice time 1
      {
          {5, 7},
          {10, 40},
          {45, 52},
          {60, 70},
      },
      // Slice time 2
      {
          {5, 7},
          {10, 40},
          {45, 55},
          {60, 70},
      },
  };
  std::vector<int64_t> sorted_slice_sizes = {3, 3, 3};
  int64_t max_colocation_size = -1;
  int64_t preferred_offset = -1;
  int64_t alignment = 1;

  Finder finder(
      free_chunks_per_slice_time, sorted_slice_sizes, max_colocation_size,
      preferred_offset, alignment,
      NewPermutationIterator(sorted_slice_sizes.size()),
      /*is_offset_allowed=*/[](int64_t offset) { return offset != 45; });

  EXPECT_THAT(finder.FindForOffset(10),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(10, 3), Chunk::FromOffsetSize(13, 3),
                  Chunk::FromOffsetSize(16, 3), Chunk::FromOffsetSize(19, 0)));
  EXPECT_THAT(finder.FindForOffset(20),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(20, 3), Chunk::FromOffsetSize(23, 3),
                  Chunk::FromOffsetSize(26, 3), Chunk::FromOffsetSize(29, 0)));
  EXPECT_THAT(finder.FindForOffset(45),
              /* Disallowed */
              ::testing::IsEmpty());
  EXPECT_THAT(finder.FindForOffset(46),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(46, 3), Chunk::FromOffsetSize(49, 3),
                  Chunk::FromOffsetSize(52, 3), Chunk::FromOffsetSize(55, 0)));
  EXPECT_THAT(finder.FindForOffset(59),
              /* No space */
              ::testing::IsEmpty());
  EXPECT_THAT(finder.FindForOffset(61),
              ::testing::ElementsAre(
                  Chunk::FromOffsetSize(61, 3), Chunk::FromOffsetSize(64, 3),
                  Chunk::FromOffsetSize(67, 3), Chunk::FromOffsetSize(70, 0)));
}

class SliceTimePermutationIteratorTest : public ::testing::Test {
 protected:
  struct NewAllocationTestCase {
    void Test() const {
      auto iterator = SliceTimePermutationIterator::CreateForNewAllocation(
          ty, inclusive_start_times);

      // Run the iterator multiple times to make sure it can be reused.
      for (int i = 0; i < 5; ++i) {
        VLOG(2) << "Test case try #" << i << ": NewAllocation, " << name;
        EXPECT_THAT(GetPermutations(iterator.get()),
                    ::testing::ElementsAreArray(expected_permutations))
            << "Failed NewAllocation, " << name;
      }
    }

    std::string name;
    SliceTimePermutationIterator::Ty ty;
    std::vector<int64_t> inclusive_start_times;
    std::vector<std::vector<int64_t>> expected_permutations;
  };

  struct RepackTestCase {
    void Test() const {
      auto iterator = SliceTimePermutationIterator::CreateForRepack(
          ty, (original_slice_data.has_value() ? &(*original_slice_data)
                                               : nullptr));

      // Run the iterator multiple times to make sure it can be reused.
      for (int i = 0; i < 5; ++i) {
        VLOG(2) << "Test case try #" << i << ": Repack, " << name;
        EXPECT_THAT(GetPermutations(iterator.get()),
                    ::testing::ElementsAreArray(expected_permutations))
            << "Failed Repack, " << name;
      }
    }

    std::string name;
    SliceTimePermutationIterator::Ty ty;
    std::optional<SlicedAllocationData> original_slice_data;
    std::vector<std::vector<int64_t>> expected_permutations;
  };

  static std::vector<std::vector<int64_t>> GetPermutations(
      SliceTimePermutationIterator* it) {
    std::vector<std::vector<int64_t>> results;
    for (it->Begin(); !it->Done(); it->Next()) {
      absl::Span<const int64_t> permutation = it->Get();
      results.push_back(
          std::vector<int64_t>(permutation.begin(), permutation.end()));
    }

    return results;
  }
};

TEST_F(SliceTimePermutationIteratorTest, NewAllocations) {
  std::vector<NewAllocationTestCase> test_cases = {
      {
          "0 slices, all permutations",
          SliceTimePermutationIterator::Ty::kAll,
          /*inclusive_start_times=*/{},
          /*expected_permutations=*/{},
      },
      {
          "1 slice, all permutations",
          SliceTimePermutationIterator::Ty::kAll,
          /*inclusive_start_times=*/{0},
          /*expected_permutations=*/{{0}},
      },
      {
          "2 slices, all permutations",
          SliceTimePermutationIterator::Ty::kAll,
          /*inclusive_start_times=*/{10, 20},
          /*expected_permutations=*/{{0, 1}, {1, 0}},
      },
      {
          "many slices, all permutations, unique start times",
          SliceTimePermutationIterator::Ty::kAll,
          /*inclusive_start_times=*/{40, 10, 450},
          /*expected_permutations=*/
          {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}},
      },
      {
          "many slices, all permutations, non-unique start times",
          SliceTimePermutationIterator::Ty::kAll,
          /*inclusive_start_times=*/{40, 10, 450, 10},
          /*expected_permutations=*/
          {
              // The two smallest start times are the same. Thus, when we
              // compare permutations for equivalence, if index i is assigned
              // slice time 0, and index j is assigned slice time 1, its
              // equivalent to i being assigned 1, and j being assigned 0.
              //
              // Note, the order of inclusive start times is irrelevant. The ith
              // earliest slice time is associated with the ith earliest
              // inclusive start time.
              {0, 1, 2, 3},
              {0, 1, 3, 2},
              {0, 2, 1, 3},
              {0, 2, 3, 1},
              {0, 3, 1, 2},
              {0, 3, 2, 1},
              // {1, 0, 2, 3}, equivalent emitted
              // {1, 0, 3, 2}, equivalent emitted
              // {1, 2, 0, 3}, equivalent emitted
              // {1, 2, 3, 0}, equivalent emitted
              // {1, 3, 0, 2}, equivalent emitted
              // {1, 3, 2, 0}, equivalent emitted
              {2, 0, 1, 3},
              {2, 0, 3, 1},
              // {2, 1, 0, 3}, equivalent emitted
              // {2, 1, 3, 0}, equivalent emitted
              {2, 3, 0, 1},
              // {2, 3, 1, 0}, equivalent emitted
              {3, 0, 1, 2},
              {3, 0, 2, 1},
              // {3, 1, 0, 2}, equivalent emitted
              // {3, 1, 2, 0}, equivalent emitted
              {3, 2, 0, 1},
              // {3, 2, 1, 0}, equivalent emitted
          },
      },
      {
          "0 slices, preferred permutations",
          SliceTimePermutationIterator::Ty::kPreferred,
          /*inclusive_start_times=*/{},
          /*expected_permutations=*/{},
      },
      {
          "1 slice, preferred permutations",
          SliceTimePermutationIterator::Ty::kPreferred,
          /*inclusive_start_times=*/{0},
          /*expected_permutations=*/{{0}},
      },
      {
          "2 slices, preferred permutations",
          SliceTimePermutationIterator::Ty::kPreferred,
          /*inclusive_start_times=*/{10, 20},
          /*expected_permutations=*/{{0, 1}, {1, 0}},
      },
      {
          "many slices, preferred permutations, unique start times",
          SliceTimePermutationIterator::Ty::kPreferred,
          /*inclusive_start_times=*/{40, 10, 450, 12, 14},
          /*expected_permutations=*/
          {{0, 1, 2, 3, 4}, {4, 3, 2, 1, 0}, {3, 1, 0, 2, 4}},
      },
      {
          "many slices, preferred permutations, non-unique start times 1",
          SliceTimePermutationIterator::Ty::kPreferred,
          /*inclusive_start_times=*/{40, 10, 450, 10},
          /*expected_permutations=*/
          {// This case is not impacted by non-unique start times.
           {0, 1, 2, 3},
           {3, 2, 1, 0},
           {3, 1, 0, 2}},
      },
      {
          "many slices, preferred permutations, non-unique start times 2",
          SliceTimePermutationIterator::Ty::kPreferred,
          /*inclusive_start_times=*/{40, 40},
          /*expected_permutations=*/
          {
              // The two smallest start times are the same. Thus, we must ignore
              // duplicate permutations, when we ignore the order of slice times
              // 0 and 1.
              {0, 1},
              // This is a duplicate of {0, 1}, when ignoring the order of 0 and
              // 1.
              // {1, 0},
          },
      },
  };

  for (const NewAllocationTestCase& test_case : test_cases) {
    test_case.Test();
  }
}

TEST_F(SliceTimePermutationIteratorTest, Repacks) {
  std::vector<RepackTestCase> test_cases = {
      {
          "no slice data, all permutations",
          SliceTimePermutationIterator::Ty::kAll,
          /*original_slice_data=*/std::nullopt,
          /*expected_permutations=*/{{0}},
      },
      {
          "0 slices, all permutations",
          SliceTimePermutationIterator::Ty::kAll,
          /*original_slice_data=*/SlicedAllocationData{},
          /*expected_permutations=*/{},
      },
      {
          "1 slice, all permutations",
          SliceTimePermutationIterator::Ty::kAll,
          /*original_slice_data=*/
          SlicedAllocationData{/*slices_sorted_by_offset=*/{
              {/*size=*/1, /*offset=*/1, /*inclusive_start_time=*/1},
          }},
          /*expected_permutations=*/{{0}},
      },
      {
          "2 slices, uniform slice size, all permutations",
          SliceTimePermutationIterator::Ty::kAll,
          /*original_slice_data=*/
          SlicedAllocationData{/*slices_sorted_by_offset=*/{
              {/*size=*/1, /*offset=*/1, /*inclusive_start_time=*/1},
              {/*size=*/1, /*offset=*/2, /*inclusive_start_time=*/2},
          }},
          /*expected_permutations=*/{{0, 1}, {1, 0}},
      },
      {
          "many slices, uniform slice size, unique start times, all "
          "permutations",
          SliceTimePermutationIterator::Ty::kAll,
          /*original_slice_data=*/
          SlicedAllocationData{/*slices_sorted_by_offset=*/{
              {/*size=*/1, /*offset=*/1, /*inclusive_start_time=*/1},
              {/*size=*/1, /*offset=*/2, /*inclusive_start_time=*/2},
              {/*size=*/1, /*offset=*/3, /*inclusive_start_time=*/3},
          }},
          /*expected_permutations=*/
          {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}},
      },
      {
          "many slices, non-uniform slice size, unique start times, all "
          "permutations",
          SliceTimePermutationIterator::Ty::kAll,
          /*original_slice_data=*/
          SlicedAllocationData{/*slices_sorted_by_offset=*/{
              {/*size=*/1, /*offset=*/1, /*inclusive_start_time=*/1},
              {/*size=*/2, /*offset=*/2, /*inclusive_start_time=*/3},
              {/*size=*/1, /*offset=*/3, /*inclusive_start_time=*/2},
          }},
          /*expected_permutations=*/
          {
              // The slice at index 0 has a different size than any other slice,
              // so it's invalid to give it any slice time other than its
              // original slice time of 2.
              {0, 2, 1},
              {1, 2, 0},
          },
      },
      {
          "many slices, non-uniform slice size, non-unique start times, all "
          "permutations",
          SliceTimePermutationIterator::Ty::kAll,
          /*original_slice_data=*/
          SlicedAllocationData{/*slices_sorted_by_offset=*/{
              {/*size=*/1, /*offset=*/1, /*inclusive_start_time=*/1},
              {/*size=*/1, /*offset=*/2, /*inclusive_start_time=*/2},
              {/*size=*/2, /*offset=*/3, /*inclusive_start_time=*/1},
              {/*size=*/1, /*offset=*/5, /*inclusive_start_time=*/1},
              {/*size=*/2, /*offset=*/6, /*inclusive_start_time=*/3},
              {/*size=*/3, /*offset=*/8, /*inclusive_start_time=*/4},
          }},
          /*expected_permutations=*/
          {
              // All permutations such that:
              // * The first 3 slice times hold 2 slices with size 1, and 1
              //   slice with size 2.
              // * Slice time 3 holds a slice with size 1.
              // * Slice time 4 holds a slice with size 2.
              // * Slice time 5 holds a slice with size 3, which can only be the
              //   slice at index 5.
              // * We throw away permutations where the first 3 slice times are
              //   given to the same slice offsets.
              {0, 1, 2, 3, 4, 5},
              {0, 1, 4, 3, 2, 5},
              {0, 3, 1, 2, 4, 5},
              {0, 3, 4, 1, 2, 5},
              {3, 0, 1, 2, 4, 5},
              {3, 0, 4, 1, 2, 5},
          },
      },
      {
          "no slice data, preferred permutations",
          SliceTimePermutationIterator::Ty::kPreferred,
          /*original_slice_data=*/std::nullopt,
          /*expected_permutations=*/{{0}},
      },
      {
          "0 slices, preferred permutations",
          SliceTimePermutationIterator::Ty::kPreferred,
          /*original_slice_data=*/SlicedAllocationData{},
          /*expected_permutations=*/{},
      },
      {
          "1 slice, preferred permutations",
          SliceTimePermutationIterator::Ty::kPreferred,
          /*original_slice_data=*/
          SlicedAllocationData{/*slices_sorted_by_offset=*/{
              {/*size=*/1, /*offset=*/1, /*inclusive_start_time=*/1},
          }},
          /*expected_permutations=*/{{0}},
      },
      {
          "2 slices, uniform slice size, preferred permutations",
          SliceTimePermutationIterator::Ty::kPreferred,
          /*original_slice_data=*/
          SlicedAllocationData{/*slices_sorted_by_offset=*/{
              {/*size=*/1, /*offset=*/1, /*inclusive_start_time=*/1},
              {/*size=*/1, /*offset=*/2, /*inclusive_start_time=*/2},
          }},
          /*expected_permutations=*/{{0, 1}, {1, 0}},
      },
      {
          "many slices, uniform slice size, unique start times, preferred "
          "permutations",
          SliceTimePermutationIterator::Ty::kPreferred,
          /*original_slice_data=*/
          SlicedAllocationData{/*slices_sorted_by_offset=*/{
              {/*size=*/1, /*offset=*/1, /*inclusive_start_time=*/1},
              {/*size=*/1, /*offset=*/2, /*inclusive_start_time=*/2},
              {/*size=*/1, /*offset=*/3, /*inclusive_start_time=*/3},
          }},
          /*expected_permutations=*/
          {{0, 1, 2}, {2, 1, 0}, {1, 0, 2}},
      },
      {
          "many slices, non-uniform slice size, unique start times, preferred "
          "permutations",
          SliceTimePermutationIterator::Ty::kPreferred,
          /*original_slice_data=*/
          SlicedAllocationData{/*slices_sorted_by_offset=*/{
              {/*size=*/1, /*offset=*/1, /*inclusive_start_time=*/1},
              {/*size=*/2, /*offset=*/2, /*inclusive_start_time=*/3},
              {/*size=*/1, /*offset=*/3, /*inclusive_start_time=*/2},
          }},
          /*expected_permutations=*/
          {
              // The 2nd slice has a different size than the first, so we must
              // fix it to its original slice time, i.e., slice time 2.
              {0, 2, 1},
              {1, 2, 0},
          },
      },
      {
          "many slices, non-uniform slice size, non-unique start times, "
          "preferred permutations",
          SliceTimePermutationIterator::Ty::kPreferred,
          /*original_slice_data=*/
          SlicedAllocationData{/*slices_sorted_by_offset=*/{
              {/*size=*/1, /*offset=*/1, /*inclusive_start_time=*/1},
              {/*size=*/1, /*offset=*/2, /*inclusive_start_time=*/2},
              {/*size=*/2, /*offset=*/3, /*inclusive_start_time=*/1},
              {/*size=*/1, /*offset=*/5, /*inclusive_start_time=*/1},
              {/*size=*/2, /*offset=*/6, /*inclusive_start_time=*/3},
              {/*size=*/3, /*offset=*/8, /*inclusive_start_time=*/4},
          }},
          /*expected_permutations=*/
          {
              // First we fix the slice times of slices that have different
              // sizes than the first slice, i.e., slices 3, 5, and 6. If we
              // sort the slices by <inclusive_start_time, offset>, the fixed
              // slice time for those slices will be their index in the sorted
              // order. Thus, slice 3 is fixed to slice time 1. Slice 5 is fixed
              // to slice time 4. And, slice 6 is fixed to slice time 5.
              //
              // The remaining slices are given preferred slice times, throwing
              // out any equivalent permutations. Two permutations are
              // equivalent if they are equal, after ignoring permutations of
              // the slice times that map to the same inclusive start time. In
              // our case, slice times 0, 1, and 2 map to inclusive start
              // time 1. Thus, if indices i, j, and k are given slice times 0,
              // 1, and 2, it doesn't matter which of i, j, and k maps to 0, 1,
              // and 2 (for the purposes of equivalence).
              {0, 2, 1, 3, 4, 5},
              {3, 2, 1, 0, 4, 5},
              // The next permutation is the same as the previous, except slice
              // times 0 and 2 are permuted, so we throw it out.
              // {3, 0, 1, 2, 4, 5},
          },
      },
  };

  for (const RepackTestCase& test_case : test_cases) {
    test_case.Test();
  }
}

class BreadthFirstMidpointIteratorTest : public ::testing::Test {
 protected:
  static void RunTest(int start, int end, std::vector<int> expected_order) {
    std::vector<int> actual;
    for (BreadthFirstMidpointIterator iterator(start, end); !iterator.End();
         iterator.Next()) {
      actual.push_back(iterator.value());
    }
    EXPECT_THAT(actual, ElementsAreArray(expected_order));
  }
};

TEST_F(BreadthFirstMidpointIteratorTest, NoValues) { RunTest(1, 0, {}); }

TEST_F(BreadthFirstMidpointIteratorTest, OneValue) { RunTest(1, 1, {1}); }

TEST_F(BreadthFirstMidpointIteratorTest, TwoValues) { RunTest(1, 2, {2, 1}); }

TEST_F(BreadthFirstMidpointIteratorTest, General1) {
  RunTest(1, 5, {3, 2, 5, 1, 4});
}

TEST_F(BreadthFirstMidpointIteratorTest, General2) {
  RunTest(0, 10, {5, 2, 8, 1, 4, 7, 10, 0, 3, 6, 9});
}

TEST_F(BreadthFirstMidpointIteratorTest, LargeValuesStackOverflow) {
  // This test ensures that the iterator can be used with large values without
  // overflowing the stack.
  int start = 0;
  int end = 1 << 12;
  BreadthFirstMidpointIterator iterator(start, end);
  for (; !iterator.End(); iterator.Next()) {
    // No need to check values, just iterate.
  }
}

class GlobalDecreasingSizeBestFitHeapBenchmark : public HeapAlgorithmTestBase {
 public:
  void TestBody() override {}

  void RunBenchmark(::testing::benchmark::State& state) {
    const int n = state.range(0);
    int alignment = state.range(1);
    std::vector<const HloValue*> buffers;
    for (int i = 0; i < n; i++) {
      buffers.push_back(DummyBufferValue());
    }
    for (auto s : state) {
      benchmark::DoNotOptimize(alignment);
      GlobalDecreasingSizeBestFitHeap<HloValue> heap(alignment);
      for (int i = 0; i < n; i++) {
        heap.Alloc(buffers[i], i * 20);
      }
      for (int i = 0; i < n; i++) {
        heap.Free(buffers[i], i * 20);
      }
      ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> result,
                           heap.Finish());
    }
  }
};

static void BM_GlobalDecreasingSizeBestFitHeap(
    ::testing::benchmark::State& state) {
  GlobalDecreasingSizeBestFitHeapBenchmark bm;
  bm.RunBenchmark(state);
}
BENCHMARK(BM_GlobalDecreasingSizeBestFitHeap)
    ->ArgsProduct({{1, 4, 16, 64}, {1, 1024}});

class SizeRecordingHeapAlgorithm : public HeapAlgorithm<HloValue> {
 public:
  SizeRecordingHeapAlgorithm(
      absl::flat_hash_map<const HloValue*, int64_t>* alloc_sizes,
      absl::flat_hash_map<const HloValue*, int64_t>* share_sizes)
      : alloc_sizes_(alloc_sizes), share_sizes_(share_sizes) {}

  void Alloc(const HloValue* buffer, int64_t size) override {
    (*alloc_sizes_)[buffer] = size;
  }
  void Free(const HloValue* buffer, int64_t size) override {}
  void ShareWith(const HloValue* buffer, const HloValue* shared,
                 int64_t size) override {
    (*share_sizes_)[buffer] = size;
  }
  absl::StatusOr<Result> Finish() override { return Result(); }

  absl::flat_hash_map<const HloValue*, int64_t>* alloc_sizes_;
  absl::flat_hash_map<const HloValue*, int64_t>* share_sizes_;
};

TEST_F(HeapSimulatorTest, UnionFindSizeUpdate) {
  // This test validates that the HeapSimulator correctly updates the size of a
  // buffer group when merging buffers. Specifically, when a buffer B shares
  // memory with buffer A, the combined group's size should be max(size(A),
  // size(B)).
  //
  // We construct a chain of negations:
  // p0 (size 10) -> v0 (size 10) -> v1 (size 20) -> v2 (size 30)
  //
  // v0 reuses p0.
  // v1 reuses v0. Group size becomes max(10, 20) = 20.
  // v2 reuses v1. Group size becomes max(20, 30) = 30.
  auto hlo_string = R"(
    HloModule test_module

    ENTRY entry {
      p0 = f32[10] parameter(0)
      v0 = f32[10] negate(p0)
      v1 = f32[10] negate(v0)
      ROOT v2 = f32[10] negate(v1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  HloInstruction* p0 = module->entry_computation()->parameter_instruction(0);
  HloInstruction* v2 = module->entry_computation()->root_instruction();
  HloInstruction* v1 = v2->mutable_operand(0);
  HloInstruction* v0 = v1->mutable_operand(0);

  HloSchedule schedule(module.get());
  schedule.set_sequence(module->entry_computation(), {p0, v0, v1, v2});
  ASSERT_OK(schedule.Verify());

  // Assign increasing sizes to the instructions in the chain.
  BufferValue::SizeFunction size_fn = [&](const BufferValue& buffer) {
    if (buffer.instruction() == p0) {
      return 10;
    }
    if (buffer.instruction() == v0) {
      return 10;
    }
    if (buffer.instruction() == v1) {
      return 20;
    }
    if (buffer.instruction() == v2) {
      return 30;
    }
    return 0;
  };

  absl::flat_hash_map<const HloValue*, int64_t> alloc_sizes;
  absl::flat_hash_map<const HloValue*, int64_t> share_sizes;
  auto algorithm =
      std::make_unique<SizeRecordingHeapAlgorithm>(&alloc_sizes, &share_sizes);

  ASSERT_OK_AND_ASSIGN(auto alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));

  HeapSimulator::Options options;
  ASSERT_OK(HeapSimulator::Run(std::move(algorithm), *module, schedule,
                               *alias_analysis, &alias_info_, &size_fn,
                               options));

  const HloValue& v1_value =
      alias_analysis->dataflow_analysis().GetUniqueValueAt(v1);
  const HloValue& v2_value =
      alias_analysis->dataflow_analysis().GetUniqueValueAt(v2);

  // Check that the shared size reflects the max of the merged buffers *at the
  // time of sharing*. The HeapSimulator processes instructions sequentially.
  //
  // 1. v1 (size 20) is shared with v0 (size 10). The group {p0, v0, v1}
  //    updates its size to max(10, 20) = 20. v2 has not been seen yet.
  EXPECT_EQ(share_sizes[&v1_value], 20);

  // 2. v2 (size 30) is shared with v1 (size 20). The group {p0, v0, v1, v2}
  //    updates its size to max(20, 30) = 30.
  EXPECT_EQ(share_sizes[&v2_value], 30);
}

// Benchmark for the ConstrainedGlobalDecreasingSizeBestFitHeap algorithm to
// evaluate the performance of different packing strategies (e.g., kFastMerge,
// kSpatial) under a simulated workload of random buffer sizes.
class ConstrainedGlobalDecreasingSizeBestFitHeapBenchmark
    : public HeapAlgorithmTestBase {
 public:
  void TestBody() override {}

  // Timing is performed automatically by the Google Benchmark framework
  // (go/benchmark) around the `for (auto s : state)` loop. We explicitly pause
  // and resume timing to exclude setup overhead from the measurement.
  void RunBenchmark(
      ::testing::benchmark::State& state,
      const GlobalDecreasingSizeBestFitHeap<HloValue>::PackingStrategy&
          algorithm_type) {
    // The number of buffers to simulate, parameterized by the benchmark.
    const int n = state.range(0);
    int alignment = 16;

    // Generate a deterministic workload of `n` buffers with random sizes up to
    // 10,000 bytes. We use a fixed seed (47) for reproducibility across runs.
    std::mt19937_64 rng(47);
    std::uniform_int_distribution<int> buffer_size_dist(0, 10'000);
    uint64_t unbounded_heap_size = std::numeric_limits<uint64_t>::max();

    std::vector<std::pair<const HloValue*, int64_t>> buffers_and_sizes;
    buffers_and_sizes.reserve(n);
    for (int i = 0; i < n; i++) {
      buffers_and_sizes.emplace_back(DummyBufferValue(), buffer_size_dist(rng));
    }

    for (auto s : state) {
      // We only want to measure the runtime of `heap.Finish()`, which performs
      // the actual buffer packing. Therefore, we pause timing during the
      // initialization, Alloc(), and Free() operations.
      state.PauseTiming();
      benchmark::DoNotOptimize(alignment);
      ConstrainedGlobalDecreasingSizeBestFitHeap heap(
          unbounded_heap_size, alignment, algorithm_type);

      for (const auto& [buffer, size] : buffers_and_sizes) {
        heap.Alloc(buffer, size);
      }
      for (const auto& [buffer, size] : buffers_and_sizes) {
        heap.Free(buffer, size);
      }

      // Resume timing to accurately measure the execution time of the actual
      // layout and packing algorithms.
      state.ResumeTiming();
      ASSERT_OK_AND_ASSIGN(const HeapSimulator::Result<HloValue> result,
                           heap.Finish());
    }
  }
};

static void BM_GlobalDecreasingSizeBestFitHeap_FastMerge(
    ::testing::benchmark::State& state) {
  ConstrainedGlobalDecreasingSizeBestFitHeapBenchmark bm;
  bm.RunBenchmark(state, GlobalDecreasingSizeBestFitHeap<HloValue>::kFastMerge);
}
static void BM_GlobalDecreasingSizeBestFitHeap_FastSplit(
    ::testing::benchmark::State& state) {
  ConstrainedGlobalDecreasingSizeBestFitHeapBenchmark bm;
  bm.RunBenchmark(state, GlobalDecreasingSizeBestFitHeap<HloValue>::kFastSplit);
}
static void BM_GlobalDecreasingSizeBestFitHeap_Spatial(
    ::testing::benchmark::State& state) {
  ConstrainedGlobalDecreasingSizeBestFitHeapBenchmark bm;
  bm.RunBenchmark(state, GlobalDecreasingSizeBestFitHeap<HloValue>::kSpatial);
}
static void BM_GlobalDecreasingSizeBestFitHeap_Temporal(
    ::testing::benchmark::State& state) {
  ConstrainedGlobalDecreasingSizeBestFitHeapBenchmark bm;
  bm.RunBenchmark(state, GlobalDecreasingSizeBestFitHeap<HloValue>::kTemporal);
}

// BENCHMARK registers the functions to be executed by the Google Benchmark
// framework. ->Range(a, b) specifies multiple runs with a varying parameter
// `n` (simulated buffers), multiplying by 8 each step from `a` to `b` (as 8 is
// the default `kRangeMultiplier` in `testing/base/public/benchmark.h`).
// FastMerge and FastSplit should exhibit O(n log n) time complexity. We measure
// the slower algorithms for comparison with these and future algorithms.
BENCHMARK(BM_GlobalDecreasingSizeBestFitHeap_FastMerge)
    ->Range(1'000, 1'000'000);
BENCHMARK(BM_GlobalDecreasingSizeBestFitHeap_FastSplit)
    ->Range(1'000, 1'000'000);
// The interval tree based algorithms grow quadratically with the number of
// buffers, so keep the number of buffers small.
BENCHMARK(BM_GlobalDecreasingSizeBestFitHeap_Spatial)->Range(1'000, 10'000);
BENCHMARK(BM_GlobalDecreasingSizeBestFitHeap_Temporal)->Range(1'000, 10'000);

}  // namespace
}  // namespace xla
