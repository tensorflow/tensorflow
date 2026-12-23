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

#include "xla/codegen/emitters/kernel_arguments.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/codegen/emitters/computation_fingerprint.h"
#include "xla/codegen/emitters/kernel_arguments.pb.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/buffer_value.h"
#include "xla/service/logical_buffer.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/util/proto/parse_text_proto.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/xla_data.pb.h"

namespace xla::emitters {
namespace {
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::SizeIs;
using ::tsl::proto_testing::EqualsProto;
using ::tsl::proto_testing::ParseTextProtoOrDie;

using KernelArgumentsTest = HloHardwareIndependentTestBase;

int64_t BufferSizeBytes(const BufferValue& buffer) {
  return ShapeUtil::ByteSizeOf(buffer.shape(), sizeof(void*));
}

KernelArguments::BufferAlignment GetDummyBufferAlignment() {
  KernelArguments::BufferAlignment buffer_alignment;
  buffer_alignment.entry_parameter_align_bytes = 1;
  buffer_alignment.xla_allocated_buffer_align_bytes = 1;
  buffer_alignment.constant_buffer_align_bytes = 1;
  return buffer_alignment;
}

TEST_F(KernelArgumentsTest, GetArgumentBufferSlices) {
  constexpr absl::string_view kHloString = R"(
    HloModule module

    ENTRY entry {
      param.0 = f32[1,2,3]{2,1,0} parameter(0)
      param.1 = f32[1,2,3]{2,1,0} parameter(1)
      ROOT add = f32[1,2,3]{2,1,0} add(param.0, param.1)
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloString));
  AliasInfo alias_info;
  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info, [](LogicalBuffer::Color) { return 0; },
          std::move(opts)));

  // Three allocations: one for each parameter, plus one for the output.
  EXPECT_THAT(assignment->Allocations(), SizeIs(3));

  ASSERT_OK_AND_ASSIGN(
      auto kernel_arguments,
      KernelArguments::Create(*assignment, GetDummyBufferAlignment(),
                              module->entry_computation()->root_instruction()));

  // Three arguments, one for each parameter, plus one for the output.
  EXPECT_THAT(kernel_arguments.args(), SizeIs(3));

  // Three slices, one for each parameter, plus one for the output.
  EXPECT_THAT(kernel_arguments.GetArgumentBufferSlices(), SizeIs(3));

  constexpr size_t kExpectedBufferSize = 1 * 2 * 3 * sizeof(float);
  EXPECT_THAT(
      kernel_arguments.GetArgumentBufferSlices(),
      ElementsAre(BufferAllocation::Slice(&assignment->Allocations()[1],
                                          /*offset=*/0, kExpectedBufferSize),
                  BufferAllocation::Slice(&assignment->Allocations()[2],
                                          /*offset=*/0, kExpectedBufferSize),
                  // The output is last in KernelArguments.
                  BufferAllocation::Slice(&assignment->Allocations()[0],
                                          /*offset=*/0, kExpectedBufferSize)));
  EXPECT_THAT(kernel_arguments.GetArgumentOutputFlags(),
              ElementsAre(false, false, true));
}

TEST_F(KernelArgumentsTest, InterleavedOutputIndicesTest) {
  const absl::string_view hlo_string = R"(
HloModule TestModule

ENTRY main {
  param0 = f32[10] parameter(0)
  param1 = f32[20] parameter(1)
  param2 = f32[30] parameter(2)

  ROOT tuple_result = (f32[10], f32[20]) tuple(param0, param1)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  HloInstruction* root = module->entry_computation()->root_instruction();

  AliasInfo alias_info;
  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffer_assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          [](const BufferValue& buffer) {
            return ShapeUtil::ByteSizeOf(buffer.shape(), sizeof(void*));
          },
          &alias_info, [](LogicalBuffer::Color) { return 1; },
          std::move(opts)));

  KernelArguments::BufferAlignment buffer_alignment = GetDummyBufferAlignment();

  // Test 1: Create regular (non-interleaved) arguments for baseline
  ASSERT_OK_AND_ASSIGN(
      KernelArguments regular_args,
      KernelArguments::Create(*buffer_assignment, buffer_alignment, root,
                              absl::Span<const int32_t>{}));

  // Test 2: Create interleaved arguments
  // Expected order: input0, output0, input1, output1
  std::vector<int32_t> interleaved_indices = {1, 3};
  ASSERT_OK_AND_ASSIGN(
      KernelArguments interleaved_args,
      KernelArguments::Create(*buffer_assignment, buffer_alignment, root,
                              interleaved_indices));

  // Get buffer slices for comparison
  auto regular_slices = regular_args.GetArgumentBufferSlices();
  auto interleaved_slices = interleaved_args.GetArgumentBufferSlices();

  // Verify sizes
  ASSERT_EQ(regular_slices.size(), 4);      // 2 inputs + 2 outputs
  ASSERT_EQ(interleaved_slices.size(), 4);  // same total count

  // Verify interleaving worked by comparing buffer slices:
  // Regular order:     [input0, input1, output0, output1]
  // Interleaved order: [input0, output0, input1, output1]
  EXPECT_EQ(interleaved_slices[0],
            regular_slices[0]);  // input0 stays at position 0
  EXPECT_EQ(interleaved_slices[1],
            regular_slices[2]);  // output0 moves to position 1
  EXPECT_EQ(interleaved_slices[2],
            regular_slices[1]);  // input1 moves to position 2
  EXPECT_EQ(interleaved_slices[3],
            regular_slices[3]);  // output1 moves to position 3
}

TEST_F(KernelArgumentsTest, InterleavedOutputIndicesEdgeCases) {
  const absl::string_view hlo_string = R"(
HloModule TestModule

ENTRY main {
  param0 = f32[5] parameter(0)

  ROOT tuple_result = (f32[5]) tuple(param0)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  HloInstruction* root = module->entry_computation()->root_instruction();

  AliasInfo alias_info;
  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffer_assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info, [](LogicalBuffer::Color) { return 1; },
          std::move(opts)));

  KernelArguments::BufferAlignment buffer_alignment = GetDummyBufferAlignment();

  // Test 1: Create regular (non-interleaved) arguments for baseline
  ASSERT_OK_AND_ASSIGN(
      KernelArguments regular_args,
      KernelArguments::Create(*buffer_assignment, buffer_alignment, root,
                              absl::Span<const int32_t>{}));

  // Test 2: Create interleaved arguments - output at beginning (position 0)
  // Expected order: output0, input0 (instead of input0, output0)
  std::vector<int32_t> interleaved_indices = {0};
  ASSERT_OK_AND_ASSIGN(
      KernelArguments interleaved_args,
      KernelArguments::Create(*buffer_assignment, buffer_alignment, root,
                              interleaved_indices));

  // Get buffer slices for comparison
  auto regular_slices = regular_args.GetArgumentBufferSlices();
  auto interleaved_slices = interleaved_args.GetArgumentBufferSlices();

  // Verify sizes
  ASSERT_EQ(regular_slices.size(), 2);      // 1 input + 1 output
  ASSERT_EQ(interleaved_slices.size(), 2);  // same total count

  // Verify interleaving worked by comparing buffer slices:
  // Regular order:     [input0, output0]
  // Interleaved order: [output0, input0]
  EXPECT_EQ(interleaved_slices[0],
            regular_slices[1]);  // output0 moves to position 0
  EXPECT_EQ(interleaved_slices[1],
            regular_slices[0]);  // input0 moves to position 1

  // Also verify by checking shapes
  const auto& interleaved_shapes = interleaved_args.args();

  // Both should be f32[5] but in different order
  EXPECT_EQ(interleaved_shapes[0].shape(),
            ShapeUtil::MakeShape(F32, {5}));  // output0 at position 0
  EXPECT_EQ(interleaved_shapes[1].shape(),
            ShapeUtil::MakeShape(F32, {5}));  // input0 at position 1
}

TEST_F(KernelArgumentsTest, InterleavedOutputIndicesErrorCases) {
  const absl::string_view hlo_string = R"(
HloModule TestModule

ENTRY main {
  param0 = f32[5] parameter(0)

  ROOT result = f32[5] add(param0, param0)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  HloInstruction* root = module->entry_computation()->root_instruction();

  AliasInfo alias_info;
  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffer_assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info, [](LogicalBuffer::Color) { return 1; },
          std::move(opts)));

  KernelArguments::BufferAlignment buffer_alignment = GetDummyBufferAlignment();

  // Test case: Output index out of bounds
  // root->operands() = {param0, param0} (2 operands, but same parameter used
  // twice) outputs = {result} (1 output) Total positions = 3, so index 5 is out
  // of bounds
  std::vector<int32_t> invalid_indices = {5};
  EXPECT_THAT(KernelArguments::Create(*buffer_assignment, buffer_alignment,
                                      root, invalid_indices),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Output index out of bounds")));
}

TEST_F(KernelArgumentsTest, EmptyInterleavedIndicesFallback) {
  const absl::string_view hlo_string = R"(
HloModule TestModule

ENTRY main {
  param0 = f32[5] parameter(0)
  ROOT result = f32[5] add(param0, param0)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  HloInstruction* root = module->entry_computation()->root_instruction();

  AliasInfo alias_info;
  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> buffer_assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info, [](LogicalBuffer::Color) { return 1; },
          std::move(opts)));

  KernelArguments::BufferAlignment buffer_alignment = GetDummyBufferAlignment();

  // Test case: Empty interleaved indices should fall back to regular Create
  std::vector<int32_t> empty_indices = {};

  ASSERT_OK_AND_ASSIGN(
      KernelArguments kernel_args,
      KernelArguments::Create(*buffer_assignment, buffer_alignment, root,
                              empty_indices));

  // Should succeed and create arguments in regular order: inputs first, then
  // outputs
  ASSERT_EQ(kernel_args.args().size(), 3);  // 2 inputs + 1 output
}

TEST_F(KernelArgumentsTest, UnmanagedArguments) {
  constexpr absl::string_view kHloString = R"(
    HloModule module

    ENTRY entry {
      param.0 = f32[1,2,3]{2,1,0} parameter(0)
      param.1 = f32[1,2,3]{2,1,0} parameter(1)
      ROOT add = f32[1,2,3]{2,1,0} add(param.0, param.1)
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloString));
  AliasInfo alias_info;
  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info, [](LogicalBuffer::Color) { return 0; },
          std::move(opts)));
  // Input and output buffers are managed.
  EXPECT_THAT(assignment->Allocations(), SizeIs(3));
  auto unmanaged_arguments = std::vector{
      ShapeUtil::MakeShape(S32, {}), ShapeUtil::MakeShape(U32, {}),
      ShapeUtil::MakeShape(F32, {24}), ShapeUtil::MakeShape(F32, {65536})};

  ASSERT_OK_AND_ASSIGN(
      auto kernel_arguments,
      KernelArguments::Create(*assignment, GetDummyBufferAlignment(),
                              module->entry_computation()->root_instruction(),
                              unmanaged_arguments));
  // 3 managed arguments + 4 unmanaged arguments.
  ASSERT_THAT(kernel_arguments.args(), SizeIs(7));

  constexpr size_t kExpectedBufferSize = 1 * 2 * 3 * sizeof(float);
  EXPECT_THAT(
      kernel_arguments.GetArgumentBufferSlices(),
      ElementsAre(BufferAllocation::Slice(&assignment->Allocations()[1],
                                          /*offset=*/0, kExpectedBufferSize),
                  BufferAllocation::Slice(&assignment->Allocations()[2],
                                          /*offset=*/0, kExpectedBufferSize),
                  // The output is last in KernelArguments.
                  BufferAllocation::Slice(&assignment->Allocations()[0],
                                          /*offset=*/0, kExpectedBufferSize),
                  BufferAllocation::Slice(), BufferAllocation::Slice(),
                  BufferAllocation::Slice(), BufferAllocation::Slice()));
  constexpr auto kManaged = KernelArgument::Kind::kManaged;
  constexpr auto kUnmanaged = KernelArgument::Kind::kUnmanaged;
  EXPECT_THAT(kernel_arguments.GetArgumentKinds(),
              ElementsAre(kManaged, kManaged, kManaged, kUnmanaged, kUnmanaged,
                          kUnmanaged, kUnmanaged));
}

TEST_F(KernelArgumentsTest,
       NoInvariantFrontendAnnotationPropagatesToArguments) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    e {
      a = s4[5] parameter(0)
      b = s4[6] parameter(1)
      c = s4[7] parameter(2)
      t = tuple(c, b, a),
        frontend_attributes={xla.no_invariant_operands="0,2"}
    }
  )"));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info, [](LogicalBuffer::Color) { return 0; },
          BufferAssigner::Options{.allocate_buffers_for_constants = true}));

  ASSERT_OK_AND_ASSIGN(
      auto kernel_arguments,
      KernelArguments::Create(*assignment, GetDummyBufferAlignment(),
                              module->entry_computation()->root_instruction()));

  std::vector<bool> invariant_flags;
  invariant_flags.reserve(kernel_arguments.args().size());
  for (const KernelArgument& arg : kernel_arguments.args()) {
    invariant_flags.push_back(arg.invariant());
  }
  EXPECT_THAT(invariant_flags,
              ElementsAre(false, true, false, true, true, true));
}

TEST_F(KernelArgumentsTest,
       NoInvariantFrontendAnnotationPropagatesToInterleavedArguments) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    e {
      a = s4[5] parameter(0)
      b = s4[6] parameter(1)
      c = s4[7] parameter(2)
      t = tuple(c, b, a),
        frontend_attributes={xla.no_invariant_operands="0,2"}
    }
  )"));
  AliasInfo alias_info;
  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info, [](LogicalBuffer::Color) { return 0; },
          std::move(opts)));

  // Argument order: operand0, result0, operand1, result1, operand2, result2.
  const std::vector<int32_t> interleaved_output_indices = {1, 3, 5};
  ASSERT_OK_AND_ASSIGN(
      KernelArguments kernel_arguments,
      KernelArguments::Create(*assignment, GetDummyBufferAlignment(),
                              module->entry_computation()->root_instruction(),
                              interleaved_output_indices));

  std::vector<bool> invariant_flags;
  invariant_flags.reserve(kernel_arguments.args().size());
  for (const KernelArgument& arg : kernel_arguments.args()) {
    invariant_flags.push_back(arg.invariant());
  }
  // Operands 0 and 2 are annotated as non-invariant, wherever they end up.
  EXPECT_THAT(invariant_flags,
              ElementsAre(false, true, true, true, false, true));
}

TEST_F(KernelArgumentsTest,
       InterleavedOutputIndicesMustCoverAllOutputsInOrder) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    e {
      a = s4[5] parameter(0)
      b = s4[6] parameter(1)
      c = s4[7] parameter(2)
      t = tuple(c, b, a)
    }
  )"));
  AliasInfo alias_info;
  BufferAssigner::Options opts;
  opts.allocate_buffers_for_constants = true;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info, [](LogicalBuffer::Color) { return 0; },
          std::move(opts)));
  const HloInstruction* root = module->entry_computation()->root_instruction();

  const std::vector<int32_t> too_few_indices = {1, 3};
  EXPECT_THAT(
      KernelArguments::Create(*assignment, GetDummyBufferAlignment(), root,
                              too_few_indices),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Expected an interleaving index for each of the 3 "
                         "results")));

  const std::vector<int32_t> unordered_indices = {1, 5, 3};
  EXPECT_THAT(KernelArguments::Create(*assignment, GetDummyBufferAlignment(),
                                      root, unordered_indices),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must be strictly increasing")));
}

TEST_F(KernelArgumentsTest, SliceProviderCanOverrideBufferAssignment) {
  constexpr absl::string_view kHloString = R"(
    HloModule module

    ENTRY entry {
      param.0 = f32[1,2,3]{2,1,0} parameter(0)
      param.1 = f32[1,2,3]{2,1,0} parameter(1)
      ROOT add = f32[1,2,3]{2,1,0} add(param.0, param.1)
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloString));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info, [](LogicalBuffer::Color) { return 0; },
          BufferAssigner::Options{/*allocate_buffers_for_constants=*/true}));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* param0 = root->operand(0);
  ASSERT_OK_AND_ASSIGN(BufferAllocation::Slice param1_slice,
                       assignment->GetUniqueSlice(root->operand(1), {}));

  // Redirect operand 0 onto operand 1's buffer, the way an emitter's
  // allocation overrides do. A `BufferAssignment` alone cannot express this.
  auto slice_provider =
      [&](const HloInstruction& instruction,
          const ShapeIndex& index) -> absl::StatusOr<BufferAllocation::Slice> {
    if (&instruction == param0) {
      return param1_slice;
    }
    return assignment->GetUniqueSlice(&instruction, index);
  };

  ASSERT_OK_AND_ASSIGN(
      KernelArguments kernel_arguments,
      KernelArguments::Create(slice_provider, GetDummyBufferAlignment(), root));

  ASSERT_THAT(kernel_arguments.args(), SizeIs(3));
  EXPECT_EQ(kernel_arguments.args()[0].slice(), param1_slice);
  EXPECT_EQ(kernel_arguments.args()[1].slice(), param1_slice);
}

TEST_F(KernelArgumentsTest, SliceProviderErrorsArePropagated) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    ENTRY entry {
      p = f32[4] parameter(0)
      ROOT add = f32[4] add(p, p)
    }
  )"));

  auto slice_provider =
      [](const HloInstruction& instruction,
         const ShapeIndex& index) -> absl::StatusOr<BufferAllocation::Slice> {
    return absl::NotFoundError("no slice for you");
  };

  EXPECT_THAT(
      KernelArguments::Create(slice_provider, GetDummyBufferAlignment(),
                              module->entry_computation()->root_instruction()),
      StatusIs(absl::StatusCode::kNotFound, HasSubstr("no slice for you")));
}

TEST_F(KernelArgumentsTest, OperandAndResultIndices) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      param0 = f32[10] parameter(0)
      param1 = f32[20] parameter(1)
      ROOT tuple_result = (f32[10], f32[20]) tuple(param0, param1)
    }
  )"));
  HloInstruction* root = module->entry_computation()->root_instruction();

  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info, [](LogicalBuffer::Color) { return 0; },
          BufferAssigner::Options{/*allocate_buffers_for_constants=*/true}));

  ASSERT_OK_AND_ASSIGN(
      KernelArguments kernel_arguments,
      KernelArguments::Create(*assignment, GetDummyBufferAlignment(), root));

  // Operands come first, then the array leaves of the result shape.
  EXPECT_THAT(kernel_arguments.PositionOfOperand(0), IsOkAndHolds(0));
  EXPECT_THAT(kernel_arguments.PositionOfOperand(1), IsOkAndHolds(1));
  EXPECT_THAT(kernel_arguments.PositionOfResult({0}), IsOkAndHolds(2));
  EXPECT_THAT(kernel_arguments.PositionOfResult({1}), IsOkAndHolds(3));

  EXPECT_THAT(kernel_arguments.PositionOfOperand(2),
              StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_THAT(kernel_arguments.PositionOfOperand(-1),
              StatusIs(absl::StatusCode::kOutOfRange));
  // The root is a tuple, so there is no array leaf at the top level.
  EXPECT_THAT(kernel_arguments.PositionOfResult({}),
              StatusIs(absl::StatusCode::kOutOfRange));
}

TEST_F(KernelArgumentsTest, OperandAndResultPositionsFollowInterleaving) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      param0 = f32[10] parameter(0)
      param1 = f32[20] parameter(1)
      ROOT tuple_result = (f32[10], f32[20]) tuple(param0, param1)
    }
  )"));
  HloInstruction* root = module->entry_computation()->root_instruction();

  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info, [](LogicalBuffer::Color) { return 0; },
          BufferAssigner::Options{/*allocate_buffers_for_constants=*/true}));

  // Argument order becomes: input0, output0, input1, output1.
  std::vector<int32_t> interleaved_indices = {1, 3};
  ASSERT_OK_AND_ASSIGN(
      KernelArguments kernel_arguments,
      KernelArguments::Create(*assignment, GetDummyBufferAlignment(), root,
                              interleaved_indices));

  EXPECT_THAT(kernel_arguments.PositionOfOperand(0), IsOkAndHolds(0));
  EXPECT_THAT(kernel_arguments.PositionOfResult({0}), IsOkAndHolds(1));
  EXPECT_THAT(kernel_arguments.PositionOfOperand(1), IsOkAndHolds(2));
  EXPECT_THAT(kernel_arguments.PositionOfResult({1}), IsOkAndHolds(3));
}

TEST_F(KernelArgumentsTest, PositionOfResultOfNonTupleResult) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      param0 = f32[10] parameter(0)
      ROOT result = f32[10] add(param0, param0)
    }
  )"));
  HloInstruction* root = module->entry_computation()->root_instruction();

  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info, [](LogicalBuffer::Color) { return 0; },
          BufferAssigner::Options{/*allocate_buffers_for_constants=*/true}));

  ASSERT_OK_AND_ASSIGN(
      KernelArguments kernel_arguments,
      KernelArguments::Create(*assignment, GetDummyBufferAlignment(), root));

  EXPECT_THAT(kernel_arguments.PositionOfResult({}), IsOkAndHolds(2));
  EXPECT_THAT(kernel_arguments.PositionOfResult({0}),
              StatusIs(absl::StatusCode::kOutOfRange));
}

TEST_F(KernelArgumentsTest, HandBuiltArgumentsHaveNoKnownPositions) {
  KernelArguments kernel_arguments(std::vector<KernelArgument>{KernelArgument(
      ShapeUtil::MakeShape(F32, {4}), BufferAllocation::Slice())});

  EXPECT_THAT(kernel_arguments.PositionOfOperand(0),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(kernel_arguments.PositionOfResult({}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_F(KernelArgumentsTest, NonInvariantOperandChangesFingerprint) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    fused_ro_a {
      p0 = f32[4] parameter(0)
      ROOT r = f32[4] negate(p0)
    }
    fused_ro_b {
      p0 = f32[4] parameter(0)
      ROOT r = f32[4] negate(p0)
    }
    fused_rw_a {
      p0 = f32[4] parameter(0)
      ROOT r = f32[4] negate(p0)
    }
    fused_rw_b {
      p0 = f32[4] parameter(0)
      ROOT r = f32[4] negate(p0)
    }
    ENTRY main {
      a = f32[4] parameter(0)
      b = f32[4] parameter(1)
      f_ro_0 = f32[4] fusion(a), kind=kLoop, calls=fused_ro_a,
        frontend_attributes={xla.no_invariant_operands="0"}
      f_ro_1 = f32[4] fusion(b), kind=kLoop, calls=fused_ro_b
      t0 = f32[4] add(a, a)
      t1 = f32[4] add(b, b)
      f_rw_0 = f32[4] fusion(t0), kind=kLoop, calls=fused_rw_a,
        frontend_attributes={xla.no_invariant_operands="0"}
      f_rw_1 = f32[4] fusion(t1), kind=kLoop, calls=fused_rw_b
      ROOT out = (f32[4], f32[4], f32[4], f32[4])
        tuple(f_ro_0, f_ro_1, f_rw_0, f_rw_1)
    }
  )"));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          &BufferSizeBytes, &alias_info, [](LogicalBuffer::Color) { return 0; },
          BufferAssigner::Options{}));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* f_ro_0 = root->operand(0);
  const HloInstruction* f_ro_1 = root->operand(1);
  ASSERT_OK_AND_ASSIGN(
      KernelArguments ro_args0,
      KernelArguments::Create(*assignment, GetDummyBufferAlignment(), f_ro_0));
  ASSERT_OK_AND_ASSIGN(
      KernelArguments ro_args1,
      KernelArguments::Create(*assignment, GetDummyBufferAlignment(), f_ro_1));
  ASSERT_FALSE(ro_args0.args()[0].written());
  EXPECT_NE(GetComputationFingerprint(f_ro_0->fused_instructions_computation(),
                                      ro_args0.args()),
            GetComputationFingerprint(f_ro_1->fused_instructions_computation(),
                                      ro_args1.args()));

  const HloInstruction* f_rw_0 = root->operand(2);
  const HloInstruction* f_rw_1 = root->operand(3);
  ASSERT_OK_AND_ASSIGN(
      KernelArguments rw_args0,
      KernelArguments::Create(*assignment, GetDummyBufferAlignment(), f_rw_0));
  ASSERT_OK_AND_ASSIGN(
      KernelArguments rw_args1,
      KernelArguments::Create(*assignment, GetDummyBufferAlignment(), f_rw_1));
  ASSERT_TRUE(rw_args0.args()[0].written());
  EXPECT_NE(GetComputationFingerprint(f_rw_0->fused_instructions_computation(),
                                      rw_args0.args()),
            GetComputationFingerprint(f_rw_1->fused_instructions_computation(),
                                      rw_args1.args()));
}

TEST_F(KernelArgumentsTest, PartiallyOverlappingSlicesMarkBothAliased) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = f32[8] parameter(0)
      ROOT s = f32[4] slice(p0), slice={[0:4]}
    }
  )"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* param0 = root->operand(0);
  BufferAllocation alloc(/*index=*/0, /*size=*/32, /*color=*/0);
  auto slice_provider =
      [&](const HloInstruction& instruction,
          const ShapeIndex& index) -> absl::StatusOr<BufferAllocation::Slice> {
    if (&instruction == param0) {
      return BufferAllocation::Slice(&alloc, 0, 32);
    }
    return BufferAllocation::Slice(&alloc, 8, 16);
  };
  ASSERT_OK_AND_ASSIGN(
      KernelArguments args,
      KernelArguments::Create(slice_provider, GetDummyBufferAlignment(), root));
  ASSERT_THAT(args.args(), SizeIs(2));
  EXPECT_FALSE(args.args()[0].written());
  EXPECT_TRUE(args.args()[0].aliased());
  EXPECT_TRUE(args.args()[1].written());
  EXPECT_TRUE(args.args()[1].aliased());
}

TEST_F(KernelArgumentsTest, ProtoRoundTrip) {
  KernelArgumentsProto proto = ParseTextProtoOrDie<KernelArgumentsProto>(
      R"pb(
        args {
          shape { dimensions: 1 element_type: F32 is_dynamic_dimension: false }
          slice { offset: 0 size: 4 buffer_allocation_index: 0 }
          aliased: true
          alignment: 16
          written: true
          invariant: false
          slice_index: 1
        }
        args {
          shape { dimensions: 4 element_type: S32 is_dynamic_dimension: false }
          aliased: false
          alignment: 8
          written: false
          invariant: true
        }
        positions {
          operands: 0
          results {
            shape_index { indexes: 0 }
            position: 1
          }
        }
      )pb");
  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/4, /*color=*/0)};

  ASSERT_OK_AND_ASSIGN(KernelArguments kernel_arguments,
                       KernelArguments::FromProto(proto, buffer_allocations));

  ASSERT_OK_AND_ASSIGN(KernelArgumentsProto round_trip_proto,
                       kernel_arguments.ToProto());
  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

TEST_F(KernelArgumentsTest,
       CreateWithPreconfiguredUnmanagedArgumentsPreservesPositionsAndAttrs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = f32[4] parameter(0)
      ROOT r = f32[4] negate(p0)
    }
  )"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  BufferAllocation alloc(/*index=*/0, /*size=*/32, /*color=*/0);
  auto slice_provider =
      [&](const HloInstruction& instruction,
          const ShapeIndex& index) -> absl::StatusOr<BufferAllocation::Slice> {
    int64_t offset = (&instruction == root) ? 16 : 0;
    return BufferAllocation::Slice(&alloc, offset, 16);
  };
  std::vector<KernelArgument> unmanaged = {
      KernelArgument(
          ShapeUtil::MakeShape(U64, {2}),
          KernelArgument::UnmanagedOptions{/*alignment=*/16, /*written=*/false,
                                           /*aliased=*/false}),
      KernelArgument(
          ShapeUtil::MakeShape(S32, {}),
          KernelArgument::UnmanagedOptions{/*alignment=*/0, /*written=*/false,
                                           /*aliased=*/false}),
  };
  ASSERT_OK_AND_ASSIGN(
      KernelArguments args,
      KernelArguments::Create(slice_provider, GetDummyBufferAlignment(), root,
                              absl::MakeConstSpan(unmanaged)));
  EXPECT_THAT(args.PositionOfOperand(0), IsOkAndHolds(0));
  EXPECT_THAT(args.PositionOfResult({}), IsOkAndHolds(1));
  ASSERT_THAT(args.args(), SizeIs(4));
  EXPECT_EQ(args.args()[0].dereferenceable_bytes(), 16);
  EXPECT_EQ(args.args()[0].slice_index(), 0);
  auto check_unmanaged = [](const KernelArgument& arg, int64_t deref_bytes,
                            int64_t alignment) {
    EXPECT_EQ(arg.kind(), KernelArgument::Kind::kUnmanaged);
    EXPECT_EQ(arg.dereferenceable_bytes(), deref_bytes);
    EXPECT_EQ(arg.alignment(), alignment);
    EXPECT_FALSE(arg.written());
    EXPECT_FALSE(arg.aliased());
    EXPECT_EQ(arg.slice_index(), std::nullopt);
  };
  check_unmanaged(args.args()[2], /*deref_bytes=*/16, /*alignment=*/16);
  check_unmanaged(args.args()[3], /*deref_bytes=*/4, /*alignment=*/0);
  EXPECT_THAT(GetArgumentFingerprint(args.args()), HasSubstr("ux16,ux0"));

  ASSERT_OK_AND_ASSIGN(KernelArgumentsProto proto, args.ToProto());
  ASSERT_OK_AND_ASSIGN(
      KernelArguments round_trip,
      KernelArguments::FromProto(proto, absl::MakeConstSpan(&alloc, 1)));
  ASSERT_THAT(round_trip.args(), SizeIs(4));
  EXPECT_EQ(round_trip.args()[0].dereferenceable_bytes(), 16);
  check_unmanaged(round_trip.args()[2], /*deref_bytes=*/16, /*alignment=*/16);
  check_unmanaged(round_trip.args()[3], /*deref_bytes=*/4, /*alignment=*/0);

  KernelArgument managed(ShapeUtil::MakeShape(F32, {4}),
                         BufferAllocation::Slice(&alloc, 0, 16));
  EXPECT_THAT(KernelArguments::Create(slice_provider, GetDummyBufferAlignment(),
                                      root, absl::MakeConstSpan(&managed, 1)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(BufferAlignmentTest, ForAllocationSelectsAlignmentByAllocationKind) {
  constexpr KernelArguments::BufferAlignment kAlignment{
      /*entry_parameter_align_bytes=*/16,
      /*xla_allocated_buffer_align_bytes=*/256,
      /*constant_buffer_align_bytes=*/64,
  };

  BufferAllocation entry_param(/*index=*/0, /*size=*/16, /*color=*/0);
  entry_param.set_entry_computation_parameter(
      /*parameter_number=*/0, /*param_shape_index=*/{},
      /*parameter_aliased_with_output=*/false);
  EXPECT_EQ(kAlignment.ForAllocation(entry_param), 16);

  BufferAllocation constant(/*index=*/1, /*size=*/16, /*color=*/0);
  constant.set_constant(true);
  EXPECT_EQ(kAlignment.ForAllocation(constant), 64);

  BufferAllocation persistent(/*index=*/2, /*size=*/16, /*color=*/0);
  persistent.set_persistent(true);
  EXPECT_EQ(kAlignment.ForAllocation(persistent), 256);

  BufferAllocation temporary(/*index=*/3, /*size=*/16, /*color=*/0);
  EXPECT_EQ(kAlignment.ForAllocation(temporary), 256);
}

TEST_F(KernelArgumentsTest, RequireReadOnlyForInvariance) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    e {
      readonly_param = f32[4] parameter(0)
      const_val = f32[4] constant({1, 2, 3, 4})
      aliased_param = f32[4] parameter(1)
      temp = f32[4] negate(readonly_param)
      in_place = f32[4] negate(temp)
      ROOT consumer = f32[4] custom-call(
          readonly_param, const_val, aliased_param, temp, in_place),
        custom_call_target="test_consumer"
    }
  )"));
  const HloInstruction* root = module->entry_computation()->root_instruction();

  BufferAllocation readonly_param_alloc(/*index=*/0, /*size=*/16, /*color=*/0);
  readonly_param_alloc.set_entry_computation_parameter(
      /*parameter_number=*/0, /*param_shape_index=*/{},
      /*parameter_aliased_with_output=*/false);
  BufferAllocation constant_alloc(/*index=*/1, /*size=*/16, /*color=*/0);
  constant_alloc.set_constant(true);
  BufferAllocation aliased_param_alloc(/*index=*/2, /*size=*/16, /*color=*/0);
  aliased_param_alloc.set_entry_computation_parameter(
      /*parameter_number=*/1, /*param_shape_index=*/{},
      /*parameter_aliased_with_output=*/true);
  BufferAllocation temp_alloc(/*index=*/3, /*size=*/16, /*color=*/0);
  BufferAllocation in_place_alloc(/*index=*/4, /*size=*/16, /*color=*/0);
  BufferAllocation out_alloc(/*index=*/5, /*size=*/16, /*color=*/0);

  auto slice_provider = [&](const HloInstruction& instr,
                            const ShapeIndex&) -> BufferAllocation::Slice {
    if (instr.name() == "readonly_param") {
      return BufferAllocation::Slice(&readonly_param_alloc, 0, 16);
    }
    if (instr.name() == "const_val") {
      return BufferAllocation::Slice(&constant_alloc, 0, 16);
    }
    if (instr.name() == "aliased_param") {
      return BufferAllocation::Slice(&aliased_param_alloc, 0, 16);
    }
    if (instr.name() == "temp") {
      return BufferAllocation::Slice(&temp_alloc, 0, 16);
    }
    if (instr.name() == "in_place") {
      return BufferAllocation::Slice(&in_place_alloc, 0, 16);
    }
    return BufferAllocation::Slice(&out_alloc, 0, 16);
  };

  constexpr KernelArguments::Options kRequireReadOnly{
      .require_readonly_for_invariance = true};
  ASSERT_OK_AND_ASSIGN(
      KernelArguments args,
      KernelArguments::Create(slice_provider, GetDummyBufferAlignment(), root,
                              kRequireReadOnly));

  std::vector<bool> invariant_flags;
  invariant_flags.reserve(args.args().size());
  for (const KernelArgument& arg : args.args()) {
    invariant_flags.push_back(arg.invariant());
  }
  // Operands 0 (readonly entry param) and 1 (constant) stay invariant;
  // operands 2 (aliased param), 3 (temp), and 4 (in_place temp) become
  // non-invariant; result argument 5 stays invariant so outputs keep `noalias`.
  EXPECT_THAT(invariant_flags,
              ElementsAre(true, true, false, false, false, true));

  // Verify an in-place operand sharing its slice with the output is also
  // cleared when it is an operand.
  auto in_place_provider = [&](const HloInstruction& instr,
                               const ShapeIndex& idx) {
    if (&instr == root) {
      return BufferAllocation::Slice(&in_place_alloc, 0, 16);
    }
    return slice_provider(instr, idx);
  };
  ASSERT_OK_AND_ASSIGN(
      KernelArguments in_place_args,
      KernelArguments::Create(in_place_provider, GetDummyBufferAlignment(),
                              root, kRequireReadOnly));
  ASSERT_THAT(in_place_args.args(), SizeIs(6));
  EXPECT_FALSE(in_place_args.args()[4].invariant());
  EXPECT_TRUE(in_place_args.args()[5].invariant());
}
}  // namespace
}  // namespace xla::emitters
