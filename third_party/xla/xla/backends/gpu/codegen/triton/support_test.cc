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

#include "xla/backends/gpu/codegen/triton/support.h"

#include <array>
#include <cstdint>
#include <iterator>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/backends/gpu/codegen/triton/support_test_base.h"
#include "xla/backends/gpu/codegen/triton/test_utils.h"
#include "xla/backends/gpu/codegen/triton/triton_wrapper_result.h"
#include "xla/backends/gpu/codegen/triton/xtile_compiler.h"
#include "xla/backends/gpu/target_lowering/target_constants.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/protobuf.h"

namespace xla {
namespace gpu {
namespace {

using ::testing::HasSubstr;
using ::testing::Not;
using ::xla::xtile::BlockLevelParameters;

std::vector<xla::PrimitiveType> AllOpSupportedTypes(HloOpcode opcode) {
  std::vector<xla::PrimitiveType> result;
  absl::c_copy_if(AllXlaDataTypes(), std::back_inserter(result),
                  [&](PrimitiveType data_type) {
                    return DoesOpSupportType(opcode, data_type);
                  });
  return result;
}

std::vector<PrecisionConfig::Algorithm> AllPrecisionAlgorithms() {
  std::vector<PrecisionConfig::Algorithm> algorithms;
  const tsl::protobuf::EnumDescriptor* algorithm_descriptor =
      tsl::protobuf::GetEnumDescriptor<PrecisionConfig::Algorithm>();
  for (int enum_ix = 0; enum_ix < algorithm_descriptor->value_count();
       ++enum_ix) {
    algorithms.push_back(static_cast<PrecisionConfig::Algorithm>(
        algorithm_descriptor->value(enum_ix)->number()));
  }
  return algorithms;
}

auto AllDevicesToTest() {
  using cc = se::GpuComputeCapability;
#ifdef TENSORFLOW_USE_ROCM
  se::RocmComputeCapability example_rocm_compute_capability =
      TestGpuDeviceInfo::AMDMI210DeviceInfo().rocm_compute_capability();
  return std::vector<cc>{cc(example_rocm_compute_capability)};
#else  // GOOGLE_CUDA
  return std::vector<cc>{cc(se::CudaComputeCapability::Ampere()),
                         cc(se::CudaComputeCapability::Hopper()),
                         cc(se::CudaComputeCapability::Blackwell())};
#endif
}

stream_executor::GpuComputeCapability DefaultDeviceForTesting() {
  return AllDevicesToTest()[0];
}

// Generates all the possible test combinations for a given opcodes. A test
// combination is a tuple of the form (data_type, opcode, compute_capability).
auto AllTestCombinationsForOpcodes(absl::Span<const HloOpcode> opcodes) {
  std::vector<std::tuple<PrimitiveType, HloOpcode, se::GpuComputeCapability>>
      test_combinations;
  for (PrimitiveType data_type : AllXlaDataTypes()) {
    for (HloOpcode opcode : opcodes) {
      if (DoesOpSupportType(opcode, data_type)) {
        for (se::GpuComputeCapability cc : AllDevicesToTest()) {
          test_combinations.push_back({data_type, opcode, cc});
        }
      }
    }
  }
  return ::testing::ValuesIn(test_combinations);
};

// Expected failure mode of the Triton lowering.
enum class ExpectedFailMode {
  // Denotes a graceful failure, e.g. a verifier failure, or an absl::Status.
  kFail,
  // Denotes a crash. That is typically the case when encountering a bug in
  // the Triton compiler itself.
  kCrash,
  // Use only in cases when the failure mode depends on the compilation mode
  // (i.e. when the failure is caused by a CHECK).
  kFailOrCrash,
};

class SupportTest : public HloHardwareIndependentTestBase,
                    public SupportTestBase {
 public:
  SupportTest()
      : SupportTestBase(
            [this](absl::string_view hlo_text)
                -> absl::StatusOr<std::unique_ptr<VerifiedHloModule>> {
              return ParseAndReturnVerifiedModule(hlo_text);
            }) {}

  DebugOptions GetDebugOptionsForTest() const override {
    auto options = HloHardwareIndependentTestBase::GetDebugOptionsForTest();
    // It's necessary to set this manually, because it's disabled in optimized
    // builds and there are some ASAN builds that run on TAP with -c opt.
    options.set_xla_gpu_llvm_verification_level(1);
    return options;
  }

  // Runs a support test for the given `TestedInstruction` and the given
  // compute capability. The support test verifies that
  // `IsTritonSupportedInstruction` is in sync with the implemented Triton
  // emitter, i.e., given an instruction `instr`, either
  //  -  `IsTritonSupportedInstruction(instr)` =>  Triton lowering is OK
  //  -  `!IsTritonSupportedInstruction(instr)` => Triton lowering is not OK.
  //
  // In order to make sure that the call succeeds in both cases, the user must
  // pass valid output tile sizes for the tested instruction/computation
  // as an additional parameter.
  //
  // In some cases, the Triton lowering is not handled gracefully by the
  // lowering code, and the lowering fails with a crash. In such cases, the
  // user can set `skip_failure_branch_to_avoid_crash` to `true` to skip the
  // lowering test when `IsTritonSupportedInstruction` returns `false`.
  void RunSupportTest(TestedInstruction ti,
                      std::vector<int64_t> output_tile_sizes,
                      se::GpuComputeCapability cc,
                      ExpectedFailMode failure_mode = ExpectedFailMode::kFail) {
    // output_tile_sizes is embedded in a vector of 1 element to share the logic
    // with the multiple output tiles case.
    RunSupportTestMultipleOutputTiles(
        std::move(ti), {std::move(output_tile_sizes)}, cc, failure_mode);
  }

  static int64_t GetExpectedTileRank(const HloInstruction* instr,
                                     const Shape& shape) {
    int64_t rank = shape.dimensions().size();
    // Scans are tiled only along non-scan (parallel) dimensions; the scan
    // dimension is omitted from output_tile_sizes.
    if (instr->opcode() == HloOpcode::kGetTupleElement &&
        instr->operand(0)->opcode() == HloOpcode::kScan) {
      return rank - 1;
    }
    return rank;
  }

  void RunSupportTestMultipleOutputTiles(
      TestedInstruction ti, std::vector<std::vector<int64_t>> output_tile_sizes,
      se::GpuComputeCapability cc,
      ExpectedFailMode failure_mode = ExpectedFailMode::kFail) {
    // Ensure that the caller provided the right number of output tile sizes.
    // If that is not the case, codegen could fail for that reason---which
    // wouldn't give any valuable signal here. The check is only done for array
    // and tuple shapes (only one layer of nesting is supported for tuples).

    const auto& root_instruction = ti.TritonComputation().root_instruction();
    if (root_instruction->shape().IsArray()) {
      ASSERT_EQ(output_tile_sizes.size(), 1);
      ASSERT_EQ(
          output_tile_sizes[0].size(),
          GetExpectedTileRank(root_instruction, root_instruction->shape()));
    } else if (root_instruction->opcode() == HloOpcode::kReduce) {
      // The outputs of a variadic reduce have equal tiles.
      ASSERT_EQ(output_tile_sizes.size(), 1);
      ASSERT_EQ(output_tile_sizes[0].size(),
                root_instruction->shape().tuple_shapes(0).dimensions().size());
    } else if (root_instruction->shape().IsTuple()) {
      ASSERT_EQ(output_tile_sizes.size(),
                root_instruction->shape().tuple_shapes().size());
      for (int64_t i = 0; i < output_tile_sizes.size(); ++i) {
        const auto& shape = root_instruction->shape().tuple_shapes(i);
        if (shape.IsTuple() || shape.IsToken()) {
          continue;  // No validation for nested tuples, as there is no way to
                     // specify output tile sizes for them.
        }
        ASSERT_TRUE(shape.IsArray());
        const HloInstruction* elem_instr =
            root_instruction->opcode() == HloOpcode::kTuple
                ? root_instruction->operand(i)
                : root_instruction;
        ASSERT_EQ(output_tile_sizes[i].size(),
                  GetExpectedTileRank(elem_instr, shape));
      }
    }
    BlockLevelParameters block_level_parameters =
        FromOutputTileSizes(std::move(output_tile_sizes));
    const se::DeviceDescription dev_info =
        cc.IsCuda() ? TestGpuDeviceInfo::RTXA6000DeviceInfo(cc)
                    : TestGpuDeviceInfo::AMDMI210DeviceInfo();
    if (cc.IsCuda()) {
      data_layout_ = nvptx::DataLayout();
      target_triple_ = llvm::Triple(nvptx::TargetTriple());
    } else {
      data_layout_ = amdgpu::DataLayout();
      target_triple_ = llvm::Triple(amdgpu::TargetTriple());
    }
    auto run_triton_codegen = [&]() {
      return TritonWrapper("test_fn", ti.TritonFusion(), cc, dev_info,
                           block_level_parameters, target_triple_, data_layout_,
                           mlir_context_);
    };

    CodegenDecision is_supported =
        IsTritonSupportedInstruction(ti.Instruction(), cc);
    VLOG(1) << "Checking support of " << ti.Instruction().ToString()
            << " support decision: " << is_supported.Explain();
    if (is_supported) {
      absl::StatusOr<TritonWrapperResult> result = run_triton_codegen();
      VLOG(1) << "Codegen result: " << result.status();
      EXPECT_THAT(result, absl_testing::IsOk()) << ti.Module()->ToString();
      return;
    }
    if (failure_mode == ExpectedFailMode::kFail) {
      absl::StatusOr<TritonWrapperResult> result = run_triton_codegen();
      VLOG(1) << "Codegen result: " << result.status();
      EXPECT_THAT(result, Not(absl_testing::IsOk()))
          << "The instruction should not be supported, but it is.\nThe "
             "decision to not support it was:\n\t"
          << is_supported.Explain();
      return;
    }
    EXPECT_DEATH(
        // We need to catch exceptions and abort(), because in OSS there
        // seem to be cases where exceptions are used instead of terminating
        // the program.
        try {
          absl::StatusOr<TritonWrapperResult> result = run_triton_codegen();
          VLOG(1) << "Codegen result: " << result.status();
          if (!result.ok() && failure_mode == ExpectedFailMode::kFailOrCrash) {
            // Force a crash if failure is also acceptable.
            abort();
          }
        } catch (...) { abort(); },
        // It's not possible to find stable matching patterns for all
        // aborting code paths that occur here, so we at least make sure
        // that we don't interpret sanitizer errors as success.
        ::testing::Not(::testing::HasSubstr("Sanitizer:")));
  }
};

TEST_F(SupportTest, IsTritonSupportedComputationSkipsRootTuple) {
  const std::string kHlo = R"(
  HloModule m
  ENTRY main {
    parameter_0 = f32[10] parameter(0)
    abs = f32[10] abs(parameter_0)
    negate = f32[10] negate(abs)
    ROOT res = (f32[10], f32[10]) tuple(abs, negate)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const se::GpuComputeCapability cc = se::CudaComputeCapability::Hopper();
  const CodegenDecision decision =
      IsTritonSupportedComputation(*module->entry_computation(), cc);
  EXPECT_TRUE(decision) << decision.Explain();
  const CodegenDecision fusion_decision =
      IsTritonSupportedFusionComputation(*module->entry_computation(), cc);
  EXPECT_TRUE(fusion_decision) << fusion_decision.Explain();
}

TEST_F(SupportTest, IsTritonSupportedComputationDisallowsNestedRootTuple) {
  constexpr absl::string_view kHlo = R"hlo(
  HloModule m
  add {
    acc_0 = f32[] parameter(0)
    acc_1 = f32[] parameter(1)
    v_0 = f32[] parameter(2)
    v_1 = f32[] parameter(3)
    sum_0 = f32[] add(acc_0, v_0)
    sum_1 = f32[] add(acc_1, v_1)
    ROOT res = (f32[], f32[]) tuple(sum_0, sum_1)
  }
  ENTRY main {
    p0 = f32[8,16] parameter(0)
    p1 = f32[8,16] parameter(1)
    zero = f32[] constant(0)
    reduce = (f32[8], f32[8]) reduce(p0, p1, zero, zero),
      dimensions={1}, to_apply=add
    ROOT res = ((f32[8], f32[8]), f32[8,16]) tuple(reduce, p0)
  })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const se::GpuComputeCapability cc = se::CudaComputeCapability::Hopper();
  const CodegenDecision decision =
      IsTritonSupportedComputation(*module->entry_computation(), cc);
  EXPECT_FALSE(decision);
  EXPECT_THAT(decision.Explain(),
              HasSubstr("Nested tuple or token shape is not supported."));
  const CodegenDecision fusion_decision =
      IsTritonSupportedFusionComputation(*module->entry_computation(), cc);
  EXPECT_FALSE(fusion_decision);
  EXPECT_THAT(fusion_decision.Explain(),
              HasSubstr("Nested tuple or token shape is not supported."));
}

TEST_F(SupportTest, IsTritonSupportedComputationDisallowsEmptyRootTuple) {
  constexpr absl::string_view kHlo = R"hlo(
  HloModule m
  ENTRY main {
    ROOT res = () tuple()
  })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const se::GpuComputeCapability cc = se::CudaComputeCapability::Hopper();
  const CodegenDecision decision =
      IsTritonSupportedComputation(*module->entry_computation(), cc);
  EXPECT_FALSE(decision);
  EXPECT_THAT(decision.Explain(),
              HasSubstr("Empty tuple shape is not supported."));
  const CodegenDecision fusion_decision =
      IsTritonSupportedFusionComputation(*module->entry_computation(), cc);
  EXPECT_FALSE(fusion_decision);
  EXPECT_THAT(fusion_decision.Explain(),
              HasSubstr("Empty tuple shape is not supported."));
}

// TODO(b/593322743): Remove this test along with
// `IsTritonSupportedInstructionForFusion` once PriorityFusion can fuse shift
// ops without severely regressing compile time (verify b/592705587).
TEST_F(SupportTest, IsTritonSupportedInstructionForFusionDisallowsShiftOps) {
  constexpr absl::string_view kHlo = R"(
  HloModule m
  ENTRY main {
    p0 = u32[16] parameter(0)
    p1 = u32[16] parameter(1)
    shl = u32[16] shift-left(p0, p1)
    srl = u32[16] shift-right-logical(p0, p1)
    sra = u32[16] shift-right-arithmetic(p0, p1)
    add = u32[16] add(p0, p1)
    ROOT res = (u32[16], u32[16], u32[16], u32[16]) tuple(shl, srl, sra, add)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const se::GpuComputeCapability cc = se::CudaComputeCapability::Hopper();
  for (absl::string_view name : {"shl", "srl", "sra"}) {
    const HloInstruction* instr = FindInstruction(module.get(), name);
    ASSERT_NE(instr, nullptr);
    EXPECT_TRUE(IsTritonSupportedInstruction(*instr, cc));
    EXPECT_FALSE(IsTritonSupportedInstructionForFusion(*instr, cc));
  }
  const HloInstruction* add = FindInstruction(module.get(), "add");
  ASSERT_NE(add, nullptr);
  EXPECT_TRUE(IsTritonSupportedInstructionForFusion(*add, cc));
  const CodegenDecision general_decision =
      IsTritonSupportedComputation(*module->entry_computation(), cc);
  EXPECT_TRUE(general_decision) << general_decision.Explain();
  const CodegenDecision computation_decision =
      IsTritonSupportedFusionComputation(*module->entry_computation(), cc);
  EXPECT_FALSE(computation_decision);
  EXPECT_THAT(computation_decision.Explain(),
              HasSubstr("Shift ops are temporarily disallowed"));
}

TEST_F(SupportTest,
       IsTritonSupportedInstructionForFusionDisallowsDynamicUpdateSlice) {
  constexpr absl::string_view kHlo = R"(
  HloModule m
  ENTRY main {
    base = f32[16] parameter(0)
    update = f32[4] parameter(1)
    offset = s32[] parameter(2)
    ROOT dus = f32[16] dynamic-update-slice(base, update, offset)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* dus = module->entry_computation()->root_instruction();
  const se::GpuComputeCapability cc = se::CudaComputeCapability::Hopper();
  EXPECT_TRUE(IsTritonSupportedInstruction(*dus, cc));
  EXPECT_FALSE(IsTritonSupportedInstructionForFusion(*dus, cc));
  const CodegenDecision computation_decision =
      IsTritonSupportedFusionComputation(*module->entry_computation(), cc);
  EXPECT_FALSE(computation_decision);
  EXPECT_THAT(computation_decision.Explain(),
              HasSubstr("DynamicUpdateSlice is temporarily disallowed"));
}

TEST_F(SupportTest, IsTritonSupportedComputationAllowsGetTupleElementOfReduce) {
  constexpr absl::string_view kHlo = R"(
  HloModule m
  argmax {
    acc_v = f32[] parameter(0)
    acc_i = s32[] parameter(1)
    v = f32[] parameter(2)
    i = s32[] parameter(3)
    ge = pred[] compare(acc_v, v), direction=GE
    best_v = f32[] select(ge, acc_v, v)
    best_i = s32[] select(ge, acc_i, i)
    ROOT res = (f32[], s32[]) tuple(best_v, best_i)
  }
  ENTRY main {
    p0 = f32[8,16] parameter(0)
    idx = s32[8,16] iota(), iota_dimension=1
    lowest = f32[] constant(-inf)
    zero = s32[] constant(0)
    reduce = (f32[8], s32[8]) reduce(p0, idx, lowest, zero), dimensions={1}, to_apply=argmax
    ROOT index = s32[8] get-tuple-element(reduce), index=1
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const se::GpuComputeCapability cc = se::CudaComputeCapability::Hopper();
  const CodegenDecision decision =
      IsTritonSupportedComputation(*module->entry_computation(), cc);
  EXPECT_TRUE(decision) << decision.Explain();
  const CodegenDecision fusion_decision =
      IsTritonSupportedFusionComputation(*module->entry_computation(), cc);
  EXPECT_TRUE(fusion_decision) << fusion_decision.Explain();
}

TEST_F(SupportTest,
       IsTritonSupportedComputationDisallowsGetTupleElementOfParameter) {
  constexpr absl::string_view kHlo = R"(
  HloModule m
  ENTRY main {
    p0 = (f32[8], s32[8]) parameter(0)
    ROOT gte = f32[8] get-tuple-element(p0), index=0
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  EXPECT_FALSE(IsTritonSupportedComputation(
      *module->entry_computation(), se::CudaComputeCapability::Hopper()));
  EXPECT_FALSE(IsTritonSupportedFusionComputation(
      *module->entry_computation(), se::CudaComputeCapability::Hopper()));
}

constexpr absl::string_view kScanHloTemplate = R"hlo(
  HloModule m
  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    sum = f32[] add(lhs, rhs)
    ROOT res = (f32[], f32[]) tuple(sum, sum)
  }
  ENTRY main {
    p0 = f32[16] parameter(0)
    init = f32[] constant(0)
    scan = (f32[16], f32[]) scan(p0, init), dimensions={0}, to_apply=add,
      num_carries=1, is_associative=true
    ROOT gte = $0 get-tuple-element(scan), index=$1
  })hlo";

TEST_F(SupportTest, IsTritonSupportedComputationAllowsGetTupleElement0OfScan) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(
                           absl::Substitute(kScanHloTemplate, "f32[16]", 0)));
  const se::GpuComputeCapability cc = se::CudaComputeCapability::Hopper();
  const CodegenDecision decision =
      IsTritonSupportedComputation(*module->entry_computation(), cc);
  EXPECT_TRUE(decision) << decision.Explain();
  const CodegenDecision fusion_decision =
      IsTritonSupportedFusionComputation(*module->entry_computation(), cc);
  EXPECT_TRUE(fusion_decision) << fusion_decision.Explain();
}

TEST_F(SupportTest,
       IsTritonSupportedComputationDisallowsGetTupleElement1OfScan) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(
                           absl::Substitute(kScanHloTemplate, "f32[]", 1)));
  const se::GpuComputeCapability cc = se::CudaComputeCapability::Hopper();
  EXPECT_FALSE(IsTritonSupportedComputation(*module->entry_computation(), cc));
  EXPECT_FALSE(
      IsTritonSupportedFusionComputation(*module->entry_computation(), cc));
}

TEST_F(SupportTest, IsTritonSupportedComputationDisallowsInteriorTuple) {
  constexpr absl::string_view kInteriorTupleHlo = R"hlo(
  HloModule m
  ENTRY main {
    p0 = f32[10] parameter(0)
    a = f32[10] abs(p0)
    b = f32[10] negate(a)
    inner = (f32[10], f32[10]) tuple(a, b)
    ROOT outer = ((f32[10], f32[10]), f32[10]) tuple(inner, a)
  })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kInteriorTupleHlo));
  const se::GpuComputeCapability cc = se::CudaComputeCapability::Hopper();
  const CodegenDecision decision =
      IsTritonSupportedComputation(*module->entry_computation(), cc);
  EXPECT_FALSE(decision);
  EXPECT_THAT(decision.Explain(),
              HasSubstr("Unsupported instruction opcode tuple"));
  const CodegenDecision fusion_decision =
      IsTritonSupportedFusionComputation(*module->entry_computation(), cc);
  EXPECT_FALSE(fusion_decision);
  EXPECT_THAT(fusion_decision.Explain(),
              HasSubstr("Unsupported instruction opcode tuple"));
}

class SupportTestWithTypeAndOpcodeAndDeviceParam
    : public SupportTest,
      public ::testing::WithParamInterface<
          std::tuple<PrimitiveType, HloOpcode, se::GpuComputeCapability>> {};

using BitcastOrReshapeTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(BitcastOrReshapeTest, IsTritonSupportedBitcastOrReshape) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  parameter_0 = $0[1,16,4] parameter(0)
  ROOT bitcast_or_reshape = $0[64] $1(parameter_0)
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{16}, cc);
}

TEST_P(BitcastOrReshapeTest, IsTritonSupported0DBitcastOrReshape) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  parameter_0 = $0[1,1,1] parameter(0)
  ROOT bitcast_or_reshape = $0[] $1(parameter_0)
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{}, cc);
}

constexpr std::array kTestedOpsBitcastReshape = {HloOpcode::kBitcast,
                                                 HloOpcode::kReshape};

INSTANTIATE_TEST_SUITE_P(
    BitcastOrReshapeTestSuite, BitcastOrReshapeTest,
    AllTestCombinationsForOpcodes(kTestedOpsBitcastReshape),
    SupportTestTypeAndOpcodeAndDeviceToString);

using PadTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(PadTest, IsTritonSupportedHighPad) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  p0 = $0[4, 4] parameter(0)
  p1 = $0[] parameter(1)
  ROOT pad = $0[32, 16] $1(p0, p1), padding=0_28_0x0_12_0
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{4, 4}, cc);
}

TEST_P(PadTest, IsTritonSupportedInteriorPad) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  p0 = $0[4] parameter(0)
  p1 = $0[] parameter(1)
  ROOT pad = $0[7] $1(p0, p1), padding=0_0_1
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{4}, cc);
}

TEST_P(PadTest, IsTritonSupportedLowPad) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  p0 = $0[4] parameter(0)
  p1 = $0[] parameter(1)
  ROOT pad = $0[8] $1(p0, p1), padding=4_0_0
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{4}, cc);
}

TEST_P(PadTest, IsTritonSupportedLowPadWhenEnabled) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  p0 = $0[4] parameter(0)
  p1 = $0[] parameter(1)
  ROOT pad = $0[8] $1(p0, p1), padding=4_0_0
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  ti.Module()
      ->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_LOW_PADDING);
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{4}, cc);
}

constexpr std::array kTestedOpsPad = {HloOpcode::kPad};

INSTANTIATE_TEST_SUITE_P(PadTestSuite, PadTest,
                         AllTestCombinationsForOpcodes(kTestedOpsPad),
                         SupportTestTypeAndOpcodeAndDeviceToString);

TEST_F(HloHardwareIndependentTestBase, PadOutsideFusionIsAllowed) {
  const std::string kHlo = R"(
HloModule PadOutsideFusion

ENTRY main {
  p0 = f32[4, 4] parameter(0)
  p1 = f32[] parameter(1)
  ROOT pad = f32[32, 16] pad(p0, p1), padding=0_28_0x0_12_0
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* pad = module->entry_computation()->root_instruction();
  auto decision = IsTritonSupportedInstruction(
      *pad, se::GpuComputeCapability(se::CudaComputeCapability::Ampere()));
  EXPECT_TRUE(decision) << decision.Explain();
}

TEST_F(HloHardwareIndependentTestBase, NoOpPadIsForbidden) {
  const std::string kHlo = R"(
HloModule NoOpPad

ENTRY main {
  p0 = f32[4] parameter(0)
  p1 = f32[] parameter(1)
  ROOT pad = f32[4] pad(p0, p1), padding=0_0_0
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* pad = module->entry_computation()->root_instruction();
  CodegenDecision decision = IsTritonSupportedInstruction(
      *pad, se::GpuComputeCapability(se::CudaComputeCapability::Ampere()));
  EXPECT_FALSE(decision);
  EXPECT_THAT(decision.Explain(), HasSubstr("No-op pad ops are not allowed."));
}

TEST_F(HloHardwareIndependentTestBase, LowPadIsAllowedWhenEnabled) {
  const std::string kHlo = R"(
HloModule LowPad

ENTRY main {
  p0 = f32[4] parameter(0)
  p1 = f32[] parameter(1)
  ROOT pad = f32[8] pad(p0, p1), padding=4_0_0
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* pad = module->entry_computation()->root_instruction();
  se::GpuComputeCapability cc(se::CudaComputeCapability::Ampere());

  CodegenDecision disabled_decision = IsTritonSupportedInstruction(*pad, cc);
  EXPECT_FALSE(disabled_decision);
  EXPECT_THAT(disabled_decision.Explain(),
              HasSubstr("xla_experimental_tiling_options=low_padding"));

  module->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_LOW_PADDING);
  CodegenDecision enabled_decision = IsTritonSupportedInstruction(*pad, cc);
  EXPECT_TRUE(enabled_decision) << enabled_decision.Explain();
}

TEST_F(HloHardwareIndependentTestBase, PadInsideGenericTritonFusionIsAllowed) {
  const std::string kHlo = R"(
HloModule PadInsideGenericTritonFusion

triton_computation {
  p0 = f32[4, 4] parameter(0)
  p1 = f32[] parameter(1)
  ROOT pad = f32[32, 16] pad(p0, p1), padding=0_28_0x0_12_0
}

ENTRY main {
  p0 = f32[4, 4] parameter(0)
  p1 = f32[] parameter(1)
  ROOT fusion = f32[32, 16] fusion(p0, p1), kind=kCustom,
      calls=triton_computation,
      backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloComputation* comp =
      module->GetComputationWithName("triton_computation");
  ASSERT_NE(comp, nullptr);
  const HloInstruction* pad = comp->root_instruction();
  auto decision = IsTritonSupportedInstruction(
      *pad, se::GpuComputeCapability(se::CudaComputeCapability::Ampere()));
  EXPECT_TRUE(decision) << decision.Explain();
}

TEST_F(HloHardwareIndependentTestBase, PadInsideGemmFusionIsAllowed) {
  const std::string kHlo = R"(
HloModule PadInsideGemmFusion

gemm_computation {
  p0 = f32[4, 4] parameter(0)
  p1 = f32[] parameter(1)
  ROOT pad = f32[32, 16] pad(p0, p1), padding=0_28_0x0_12_0
}

ENTRY main {
  p0 = f32[4, 4] parameter(0)
  p1 = f32[] parameter(1)
  ROOT fusion = f32[32, 16] fusion(p0, p1), kind=kCustom,
      calls=gemm_computation,
      backend_config={"fusion_backend_config": {"kind":"__triton_gemm"}}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloComputation* comp =
      module->GetComputationWithName("gemm_computation");
  ASSERT_NE(comp, nullptr);
  const HloInstruction* pad = comp->root_instruction();
  auto decision = IsTritonSupportedInstruction(
      *pad, se::GpuComputeCapability(se::CudaComputeCapability::Ampere()));
  EXPECT_TRUE(decision);
}

using UnaryElementwiseTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(UnaryElementwiseTest, IsTritonSupportedUnaryElementwise) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kDefaultHloTemplate = R"(
ENTRY triton_computation {
  parameter_0 = $0[33,68] parameter(0)
  ROOT unary = $0[33,68] $1(parameter_0)
})";

  // Used for elementwise ops that return f64 regardless of the input type (e.g.
  // Imag).
  const std::string kF64OutputTemplate = R"(
ENTRY triton_computation {
  parameter_0 = $0[33,68] parameter(0)
  ROOT unary = f64[33,68] $1(parameter_0)
})";

  // Used for elementwise ops that return pred regardless of the input type
  // (e.g. IsFinite).
  const std::string kPredOutputTemplate = R"(
ENTRY triton_computation {
  parameter_0 = $0[33,68] parameter(0)
  ROOT unary = pred[33,68] $1(parameter_0)
})";

  // Used for the ReducePrecision op, since it requires extra attributes.
  const std::string kReducePrecisionTemplate = R"(
ENTRY triton_computation {
  parameter_0 = $0[33,68] parameter(0)
  ROOT unary = $0[33,68] $1(parameter_0), exponent_bits=2, mantissa_bits=2
})";

  bool f64_output =
      opcode == HloOpcode::kReal || opcode == HloOpcode::kImag ||
      (opcode == HloOpcode::kAbs && primitive_util::IsComplexType(data_type));
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(
          f64_output ? kF64OutputTemplate
                     : (opcode == HloOpcode::kIsFinite
                            ? kPredOutputTemplate
                            : (opcode == HloOpcode::kReducePrecision
                                   ? kReducePrecisionTemplate
                                   : kDefaultHloTemplate)),
          data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 32}, cc);
}

constexpr std::array kTestedOpsUnaryElementwise = {
    // clang-format off
    // go/keep-sorted start
    HloOpcode::kAbs,
    HloOpcode::kAcos,
    HloOpcode::kAcosh,
    HloOpcode::kAsin,
    HloOpcode::kAsinh,
    HloOpcode::kAtanh,
    HloOpcode::kCbrt,
    HloOpcode::kCeil,
    HloOpcode::kClz,
    HloOpcode::kCopy,
    HloOpcode::kCos,
    HloOpcode::kCosh,
    HloOpcode::kErf,
    HloOpcode::kExp,
    HloOpcode::kExpm1,
    HloOpcode::kFloor,
    HloOpcode::kImag,
    HloOpcode::kIsFinite,
    HloOpcode::kLog,
    HloOpcode::kLog1p,
    HloOpcode::kLogistic,
    HloOpcode::kNegate,
    HloOpcode::kNot,
    HloOpcode::kOptimizationBarrier,
    HloOpcode::kPopulationCount,
    HloOpcode::kReal,
    HloOpcode::kReducePrecision,
    HloOpcode::kRoundNearestAfz,
    HloOpcode::kRoundNearestEven,
    HloOpcode::kRsqrt,
    HloOpcode::kSign,
    HloOpcode::kSin,
    HloOpcode::kSinh,
    HloOpcode::kSqrt,
    HloOpcode::kTan,
    HloOpcode::kTanh
    // go/keep-sorted end
    // clang-format on
};

INSTANTIATE_TEST_SUITE_P(
    UnaryElementwiseTestSuite, UnaryElementwiseTest,
    AllTestCombinationsForOpcodes(kTestedOpsUnaryElementwise),
    SupportTestTypeAndOpcodeAndDeviceToString);

class ConvertTest
    : public SupportTest,
      public ::testing::WithParamInterface<
          std::tuple<PrimitiveType, PrimitiveType, se::GpuComputeCapability>> {
};

TEST_P(ConvertTest, Convert) {
  auto [data_type_in, data_type_out, cc] = GetParam();

  const std::string hlo_text = absl::Substitute(
      R"(
ENTRY triton_computation {
  parameter_0 = $0[33,68] parameter(0)
  ROOT convert = $1[33,68] convert(parameter_0)
})",
      primitive_util::LowercasePrimitiveTypeName(data_type_in),
      primitive_util::LowercasePrimitiveTypeName(data_type_out));

  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(
          hlo_text, data_type_in,  // The type provided here is irrelevant.
          HloOpcode::kConvert));

  auto any_is = [=](PrimitiveType compare) {
    return data_type_in == compare || data_type_out == compare;
  };

  bool crashes_on_failure = false;
  if (data_type_in != data_type_out && any_is(PrimitiveType::F8E4M3FN) &&
      cc.IsCuda() && !cc.cuda_compute_capability()->IsAtLeastHopper()) {
    crashes_on_failure |= any_is(F16) || any_is(BF16) || any_is(F32);

    // Crashes due to unsupported/unspecified rounding mode.
    crashes_on_failure |= (data_type_in == PrimitiveType::F8E4M3FN &&
                           data_type_out == PrimitiveType::F64);

    crashes_on_failure |=
        any_is(PrimitiveType::F8E4M3FN) && any_is(PrimitiveType::F8E5M2);
  }

  if (cc.IsCuda()) {
    // Crashes due to unsupported/unspecified rounding mode.
    crashes_on_failure |= (data_type_in == PrimitiveType::F64 &&
                           (data_type_out == PrimitiveType::F8E4M3FN ||
                            data_type_out == PrimitiveType::F8E5M2));

    // Crashes due to unsupported conversion.
    crashes_on_failure |= (data_type_out == PrimitiveType::F64 &&
                           (data_type_in == PrimitiveType::F8E4M3FN ||
                            data_type_in == PrimitiveType::F8E5M2));
  }
  RunSupportTest(
      std::move(ti), /*output_tile_sizes=*/{1, 32}, cc,
      crashes_on_failure ? ExpectedFailMode::kCrash : ExpectedFailMode::kFail);
}

constexpr std::array kTestedOpsConvert = {HloOpcode::kConvert};

INSTANTIATE_TEST_SUITE_P(
    ConvertTestSuite, ConvertTest,
    ::testing::Combine(::testing::ValuesIn(AllXlaDataTypes()),
                       ::testing::ValuesIn(AllXlaDataTypes()),
                       ::testing::ValuesIn(AllDevicesToTest())),
    SupportTestTwoTypesAndDeviceToString);

using BinaryElementwiseTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(BinaryElementwiseTest, IsTritonSupportedBinaryElementwise) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  parameter_0 = $0[11,63] parameter(0)
  parameter_1 = $0[11,63] parameter(1)
  ROOT binary = $0[11,63] $1(parameter_0, parameter_1)
})";

  const std::string kHloCompareTestTemplate = R"(
ENTRY triton_computation {
  parameter_0 = $0[11,63] parameter(0)
  parameter_1 = $0[11,63] parameter(1)
  ROOT compare = pred[11,63] $1(parameter_0, parameter_1), direction=GE
})";

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti, ParseTemplateAndGetInstruction(
                                                 opcode == HloOpcode::kCompare
                                                     ? kHloCompareTestTemplate
                                                     : kHloTestTemplate,
                                                 data_type, opcode));

  ExpectedFailMode fail_mode = ExpectedFailMode::kFail;
  if (cc.IsCuda()) {
    if (opcode == HloOpcode::kDivide &&
        (data_type == PrimitiveType::BF16 || data_type == PrimitiveType::F16 ||
         data_type == PrimitiveType::F8E5M2 ||
         data_type == PrimitiveType::F8E4M3FN)) {
      fail_mode = ExpectedFailMode::kCrash;
    }
  }

  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 32}, cc, fail_mode);
}

TEST_P(BinaryElementwiseTest, IsTritonSupportedBinaryElementwise0D) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  parameter_0 = $0[] parameter(0)
  parameter_1 = $0[] parameter(1)
  ROOT binary = $0[] $1(parameter_0, parameter_1)
})";

  const std::string kHloCompareTestTemplate = R"(
ENTRY triton_computation {
  parameter_0 = $0[] parameter(0)
  parameter_1 = $0[] parameter(1)
  ROOT compare = pred[] $1(parameter_0, parameter_1), direction=GE
})";

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti, ParseTemplateAndGetInstruction(
                                                 opcode == HloOpcode::kCompare
                                                     ? kHloCompareTestTemplate
                                                     : kHloTestTemplate,
                                                 data_type, opcode));

  ExpectedFailMode fail_mode = ExpectedFailMode::kFail;
  if (cc.IsCuda()) {
    if (opcode == HloOpcode::kDivide &&
        (data_type == PrimitiveType::BF16 || data_type == PrimitiveType::F16 ||
         data_type == PrimitiveType::F8E5M2 ||
         data_type == PrimitiveType::F8E4M3FN)) {
      fail_mode = ExpectedFailMode::kCrash;
    }
  }

  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{}, cc, fail_mode);
}

constexpr std::array kTestedOpsBinaryElementwise = {
    // clang-format off
    // go/keep-sorted start
    HloOpcode::kAdd,
    HloOpcode::kAnd,
    HloOpcode::kAtan2,
    HloOpcode::kCompare,
    HloOpcode::kDivide,
    HloOpcode::kMaximum,
    HloOpcode::kMinimum,
    HloOpcode::kMultiply,
    HloOpcode::kOr,
    HloOpcode::kPower,
    HloOpcode::kRemainder,
    HloOpcode::kShiftLeft,
    HloOpcode::kShiftRightArithmetic,
    HloOpcode::kShiftRightLogical,
    HloOpcode::kSubtract,
    HloOpcode::kXor,
    // go/keep-sorted end
    // clang-format on
};

INSTANTIATE_TEST_SUITE_P(
    BinaryElementwiseTestSuite, BinaryElementwiseTest,
    AllTestCombinationsForOpcodes(kTestedOpsBinaryElementwise),
    SupportTestTypeAndOpcodeAndDeviceToString);

using TernaryElementwiseTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(TernaryElementwiseTest, IsTritonSupportedTernaryElementwise) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  parameter_0 = $2[13,63] parameter(0)
  parameter_1 = $0[13,63] parameter(1)
  parameter_2 = $0[13,63] parameter(2)
  ROOT ternary = $0[13,63] $1(parameter_0, parameter_1, parameter_2)
})";

  auto type = primitive_util::LowercasePrimitiveTypeName(data_type);
  const std::string hlo_text =
      absl::Substitute(kHloTestTemplate, type, HloOpcodeString(opcode),
                       opcode == HloOpcode::kSelect ? "pred" : type);

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti, ParseTemplateAndGetInstruction(
                                                 hlo_text, data_type, opcode));

  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 32}, cc);
}

constexpr std::array kTestedOpsTernaryElementwise = {
    HloOpcode::kSelect, HloOpcode::kClamp, HloOpcode::kFma};

INSTANTIATE_TEST_SUITE_P(
    TernaryElementwiseTestSuite, TernaryElementwiseTest,
    AllTestCombinationsForOpcodes(kTestedOpsTernaryElementwise),
    SupportTestTypeAndOpcodeAndDeviceToString);

using ReduceTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

static absl::string_view init_value(PrimitiveType dtype) {
  if (dtype == C64 || dtype == C128) {
    return "(0, 0)";
  }
  if (dtype == F8E8M0FNU) {
    return "1e-40";
  }
  return "0";
}

TEST_P(ReduceTest, IsTritonSupportedReduction) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = absl::Substitute(R"(
add {
  Arg_0 = $$0[] parameter(0)
  Arg_1 = $$0[] parameter(1)
  ROOT add = $$0[] add(Arg_0, Arg_1)
}

ENTRY triton_computation {
  parameter_0 = $$0[125,127] parameter(0)
  constant_0 = $$0[] constant($0)
  ROOT reduce = $$0[125] reduce(parameter_0, constant_0),
    dimensions={1}, to_apply=add
})",
                                                        init_value(data_type));
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1}, cc);
}

TEST_P(ReduceTest, IsTritonSupportedReductionWithMultidimensionalTile) {
  const std::string kHloTestTemplate = R"(
add {
  Arg_0 = $0[] parameter(0)
  Arg_1 = $0[] parameter(1)
  ROOT add = $0[] add(Arg_0, Arg_1)
}

ENTRY triton_computation {
  parameter_0 = $0[3,125,127] parameter(0)
  constant_0 = $0[] constant(0)
  ROOT reduce = $0[3,125] reduce(parameter_0, constant_0),
    dimensions={2}, to_apply=add
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(kHloTestTemplate, F32,
                                                      HloOpcode::kReduce));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{3, 4},
                 DefaultDeviceForTesting());
}

TEST_P(ReduceTest, MultidimensionReductionIsSupported) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = absl::Substitute(R"(
add {
  Arg_0 = $$0[] parameter(0)
  Arg_1 = $$0[] parameter(1)
  ROOT add = $$0[] add(Arg_0, Arg_1)
}

ENTRY triton_computation {
  parameter_0 = $$0[2,3,4,5] parameter(0)
  constant_0 = $$0[] constant($0)
  ROOT reduce = $$0[3] reduce(parameter_0, constant_0),
    dimensions={0,2,3}, to_apply=add
})",
                                                        init_value(data_type));
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  if (!IsTritonSupportedInstruction(ti.Instruction(), cc)) {
    return;
  }
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1}, cc);
}

TEST_P(ReduceTest, IsTritonSupportedReduceWithNonLastReduceDimension) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = absl::Substitute(R"(
add {
  Arg_0 = $$0[] parameter(0)
  Arg_1 = $$0[] parameter(1)
  ROOT add = $$0[] add(Arg_0, Arg_1)
}

ENTRY triton_computation {
  parameter_0 = $$0[125,127] parameter(0)
  constant_0 = $$0[] constant($0)
  ROOT reduce = $$0[127] reduce(parameter_0, constant_0), dimensions={0}, to_apply=add
})",
                                                        init_value(data_type));
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));

  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1}, cc);
}

TEST_P(ReduceTest, IsTritonSupportedVariadicReduce) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = absl::Substitute(R"(
add {
  Arg_0 = $$0[] parameter(0)
  Arg_1 = $$0[] parameter(1)
  Arg_2 = $$0[] parameter(2)
  Arg_3 = $$0[] parameter(3)
  add_0 = $$0[] add(Arg_0, Arg_2)
  add_1 = $$0[] add(Arg_1, Arg_3)
  ROOT pair = ($$0[], $$0[]) tuple(add_0, add_1)
}

ENTRY triton_computation {
  parameter_0 = $$0[125,127] parameter(0)
  constant_0 = $$0[] constant($0)
  ROOT reduce = ($$0[125], $$0[125]) reduce(
    parameter_0, parameter_0, constant_0, constant_0),
      dimensions={1}, to_apply=add
})",
                                                        init_value(data_type));
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1}, cc);
}

TEST_P(ReduceTest, ReduceWithNonConstReduceValueIsSupportedWithTriton) {
  const se::GpuComputeCapability cc = DefaultDeviceForTesting();
  const std::string kHloTestTemplate = R"(
add {
  Arg_0 = $0[] parameter(0)
  Arg_1 = $0[] parameter(1)
  ROOT add = $0[] add(Arg_0, Arg_1)
}

ENTRY triton_computation {
  parameter_0 = $0[125,127] parameter(0)
  init = $0[] parameter(1)
  ROOT reduce = $0[125] reduce(parameter_0, init), dimensions={1}, to_apply=add
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(kHloTestTemplate, F32,
                                                      HloOpcode::kReduce));
  EXPECT_TRUE(IsTritonSupportedInstruction(ti.Instruction(), cc));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{2}, cc);
}

TEST_P(ReduceTest, UnsupportedReductionComputationFailsGracefullyWithTriton) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = absl::Substitute(R"(
custom_call {
  Arg_0 = $$0[] parameter(0)
  Arg_1 = $$0[] parameter(1)
  ROOT custom_call = $$0[] custom-call(Arg_0, Arg_1), custom_call_target="foo"
}

ENTRY triton_computation {
  parameter_0 = $$0[125,127] parameter(0)
  constant_0 = $$0[] constant($0)
  ROOT reduce = $$0[125] reduce(parameter_0, constant_0),
    dimensions={1}, to_apply=custom_call
})",
                                                        init_value(data_type));
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1}, cc);
}

TEST_F(SupportTest, ParameterOnlyReducerFailsGracefullyWithTriton) {
  const std::string kHloTestTemplate = R"(
take_last {
  p0 = f32[] parameter(0)
  ROOT p1 = f32[] parameter(1)
}

ENTRY triton_computation {
  p0 = f32[4, 8] parameter(0)
  p1 = f32[] parameter(1)
  ROOT reduce = f32[4] reduce(p0, p1), dimensions={1}, to_apply=take_last
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(kHloTestTemplate, F32,
                                                      HloOpcode::kReduce));
  const se::GpuComputeCapability cc = DefaultDeviceForTesting();
  CodegenDecision decision = IsTritonSupportedInstruction(ti.Instruction(), cc);
  EXPECT_FALSE(decision);
  EXPECT_THAT(
      decision.Explain(),
      ::testing::HasSubstr("has to depend on an accumulator and an input"));
  // The emitter has to reject the computation as well: a padded tile must not
  // silently reduce to the init value.
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1}, cc);
}

TEST_F(SupportTest, InputOnlyReducerNotSupported) {
  constexpr absl::string_view kHloTestTemplate = R"(
negate_last {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT negate = f32[] negate(p1)
}

ENTRY triton_computation {
  p0 = f32[4, 8] parameter(0)
  p1 = f32[] parameter(1)
  ROOT reduce = f32[4] reduce(p0, p1), dimensions={1}, to_apply=negate_last
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(kHloTestTemplate, F32,
                                                      HloOpcode::kReduce));
  const se::GpuComputeCapability cc = DefaultDeviceForTesting();
  CodegenDecision decision = IsTritonSupportedInstruction(ti.Instruction(), cc);
  EXPECT_FALSE(decision);
  EXPECT_THAT(decision.Explain(),
              HasSubstr("has to depend on an accumulator and an input"));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1}, cc);
}

TEST_F(SupportTest, VariadicParameterOnlyReducerNotSupported) {
  constexpr absl::string_view kHloTestTemplate = R"(
max_and_take_last {
  p0 = f32[] parameter(0)
  p1 = s32[] parameter(1)
  p2 = f32[] parameter(2)
  p3 = s32[] parameter(3)
  max = f32[] maximum(p0, p2)
  ROOT t = (f32[], s32[]) tuple(max, p3)
}

ENTRY triton_computation {
  p0 = f32[4, 8] parameter(0)
  p1 = s32[4, 8] parameter(1)
  init0 = f32[] parameter(2)
  init1 = s32[] parameter(3)
  ROOT reduce = (f32[4], s32[4]) reduce(p0, p1, init0, init1), dimensions={1}, to_apply=max_and_take_last
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(kHloTestTemplate, F32,
                                                      HloOpcode::kReduce));
  const se::GpuComputeCapability cc = DefaultDeviceForTesting();
  CodegenDecision decision = IsTritonSupportedInstruction(ti.Instruction(), cc);
  EXPECT_FALSE(decision);
  EXPECT_THAT(decision.Explain(),
              HasSubstr("has to depend on an accumulator and an input"));
  // The emitter has to reject the computation as well.
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1}, cc);
}

TEST_F(SupportTest, VariadicReduceWithFp8SecondInputNotSupported) {
  constexpr absl::string_view kHloTestTemplate = R"(
add_pair {
  acc0 = f32[] parameter(0)
  acc1 = $0[] parameter(1)
  x0 = f32[] parameter(2)
  x1 = $0[] parameter(3)
  sum0 = f32[] add(acc0, x0)
  sum1 = $0[] add(acc1, x1)
  ROOT t = (f32[], $0[]) tuple(sum0, sum1)
}

ENTRY triton_computation {
  p0 = f32[4,8] parameter(0)
  p1 = $0[4,8] parameter(1)
  c0 = f32[] constant(0)
  c1 = $0[] constant(0)
  ROOT reduce = (f32[4], $0[4]) reduce(p0, p1, c0, c1), dimensions={1}, to_apply=add_pair
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, F8E4M3FN, HloOpcode::kReduce));
  const se::GpuComputeCapability cc = DefaultDeviceForTesting();
  CodegenDecision decision = IsTritonSupportedInstruction(ti.Instruction(), cc);
  EXPECT_FALSE(decision);
  EXPECT_THAT(decision.Explain(), HasSubstr("not supported for reductions"));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1}, cc);
}

constexpr std::array kTestedOpsReduction = {HloOpcode::kReduce};

INSTANTIATE_TEST_SUITE_P(ReduceTestSuite, ReduceTest,
                         AllTestCombinationsForOpcodes(kTestedOpsReduction),
                         SupportTestTypeAndOpcodeAndDeviceToString);

using ReductionComputationTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

// The test below tests what kind of binary element-wise operations are
// supported within a reduction's computation.
//
// Note that there is a difference in what is supported inside the reduction
// computation and in regular HLO. See triton_support.cc for more details.
TEST_P(ReductionComputationTest, DifferentBinaryOps) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = absl::Substitute(
      R"(
reduce_computation {
  Arg_0 = $$0[] parameter(0)
  Arg_1 = $$0[] parameter(1)
  ROOT output = $$0[] $0(Arg_0, Arg_1)
}

ENTRY triton_computation {
  parameter_0 = $$0[125,127] parameter(0)
  constant_0 = $$0[] constant($1)
  ROOT reduce = $$0[125] reduce(parameter_0, constant_0),
    dimensions={1}, to_apply=reduce_computation
})",
      HloOpcodeString(opcode), init_value(data_type));

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kReduce));

  // TODO(b/361526623): Reduce the cases where emitter crashes.
  ExpectedFailMode fail_mode = ExpectedFailMode::kFail;
  if (opcode == HloOpcode::kDivide && (data_type == BF16 || data_type == F16)) {
    fail_mode = ExpectedFailMode::kCrash;
  }
  if (data_type == F8E4M3FN || data_type == F8E5M2 ||
      data_type == PrimitiveType::F8E5M2FNUZ ||
      data_type == PrimitiveType::F8E4M3FNUZ) {
    fail_mode = ExpectedFailMode::kFailOrCrash;
  }

  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1}, cc, fail_mode);
}

std::vector<HloOpcode> ExcludeOps(absl::Span<const HloOpcode> all_ops,
                                  absl::Span<const HloOpcode> ops_to_exclude) {
  std::vector<HloOpcode> ret;
  for (HloOpcode op : all_ops) {
    if (!absl::c_linear_search(ops_to_exclude, op)) {
      ret.push_back(op);
    }
  }
  return ret;
}

INSTANTIATE_TEST_SUITE_P(
    ReductionComputationTestSuite, ReductionComputationTest,
    AllTestCombinationsForOpcodes(ExcludeOps(kTestedOpsBinaryElementwise,
                                             {HloOpcode::kCompare})),
    SupportTestTypeAndOpcodeAndDeviceToString);

using ScanTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(ScanTest, IsTritonSupportedScan) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = absl::Substitute(R"(
add {
  Arg_0 = $$0[125] parameter(0)
  Arg_1 = $$0[125] parameter(1)
  add = $$0[125] add(Arg_0, Arg_1)
  ROOT t = ($$0[125], $$0[125]) tuple(add, add)
}

ENTRY triton_computation {
  parameter_0 = $$0[125,127] parameter(0)
  constant_0 = $$0[125] broadcast($$0[] constant($0)), dimensions={}
  $$1 = ($$0[125,127], $$0[125]) $$1(parameter_0, constant_0),
    dimensions={1}, to_apply=add, num_carries=1, is_associative=true
  ROOT get-tuple-element = $$0[125,127] get-tuple-element($$1), index=0
})",
                                                        init_value(data_type));
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1}, cc);
}

constexpr std::array kTestedOpsScan = {HloOpcode::kScan};

INSTANTIATE_TEST_SUITE_P(ScanTestSuite, ScanTest,
                         AllTestCombinationsForOpcodes(kTestedOpsScan),
                         SupportTestTypeAndOpcodeAndDeviceToString);

// Tests for CanTritonHandleScan.
class ScanSupportTest : public SupportTest {
 public:
  void ExpectScanNotSupported(absl::string_view expected_reason,
                              absl::string_view entry_hlo,
                              absl::string_view combiner_hlo = R"(
  add {
    Arg_0 = f32[] parameter(0)
    Arg_1 = f32[] parameter(1)
    add = f32[] add(Arg_0, Arg_1)
    ROOT t = (f32[], f32[]) tuple(add, add)
  })") {
    ASSERT_OK_AND_ASSIGN(auto module,
                         xla::ParseAndReturnUnverifiedModule(
                             absl::StrCat(combiner_hlo, "\n", entry_hlo)));
    const HloInstruction* root =
        module->entry_computation()->root_instruction();
    const HloInstruction* scan =
        root->opcode() == HloOpcode::kScan ? root : root->operand(0);
    CodegenDecision decision = IsTritonSupportedInstruction(
        *scan, se::CudaComputeCapability::Hopper());
    EXPECT_FALSE(decision);
    EXPECT_THAT(decision.Explain(), HasSubstr(expected_reason));
  }

  // Parses a bf16 scan whose combiner, named `combiner`, is `combiner_hlo`.
  absl::StatusOr<TestedInstruction> ParseScanWithCombiner(
      absl::string_view combiner_hlo) {
    constexpr absl::string_view kEntryHlo = R"(
  ENTRY triton_computation {
    param = bf16[127] parameter(0)
    init = bf16[] constant(0)
    scan = (bf16[127], bf16[]) scan(param, init), dimensions={0},
      to_apply=combiner, num_carries=1, is_associative=true
    ROOT gte = bf16[127] get-tuple-element(scan), index=0
  })";
    return ParseTemplateAndGetInstruction(
        absl::StrCat(combiner_hlo, "\n", kEntryHlo), PRIMITIVE_TYPE_INVALID,
        HloOpcode::kScan);
  }

  // Expects that the scan with `combiner_hlo` is forbidden because it is not
  // additive, and that the emitter rejects it as well.
  void ExpectNonAdditiveScanNotSupported(absl::string_view combiner_hlo) {
    ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                         ParseScanWithCombiner(combiner_hlo));
    CodegenDecision decision = IsTritonSupportedInstruction(
        ti.Instruction(), se::CudaComputeCapability::Ampere());
    EXPECT_FALSE(decision);
    EXPECT_THAT(decision.Explain(),
                HasSubstr("Only additive scans are supported in Triton."));
    RunSupportTest(std::move(ti), /*output_tile_sizes=*/{},
                   se::CudaComputeCapability::Ampere());
  }
};

TEST_F(ScanSupportTest, ScanMustReturnTuple) {
  ExpectScanNotSupported("Scan must return a tuple.", R"(
  ENTRY main {
    param = f32[10] parameter(0)
    init = f32[] constant(0)
    ROOT scan = f32[10] scan(param, init), dimensions={0}, to_apply=add,
      num_carries=1, is_associative=true
  })");
}

TEST_F(ScanSupportTest, ReverseScanSupported) {
  constexpr absl::string_view kHloText = R"(
  add {
    Arg_0 = f32[] parameter(0)
    Arg_1 = f32[] parameter(1)
    add = f32[] add(Arg_0, Arg_1)
    ROOT t = (f32[], f32[]) tuple(add, add)
  }

  ENTRY triton_computation {
    param = f32[10] parameter(0)
    init = f32[] constant(0)
    scan = (f32[10], f32[]) scan(param, init), dimensions={0}, to_apply=add,
      num_carries=1, is_associative=true, is_reverse=true
    ROOT gte = f32[10] get-tuple-element(scan), index=0
  })";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           kHloText, PRIMITIVE_TYPE_INVALID, HloOpcode::kScan));
  EXPECT_TRUE(IsTritonSupportedInstruction(
      ti.Instruction(), se::CudaComputeCapability::Hopper()));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{},
                 se::CudaComputeCapability::Hopper());
}

TEST_F(ScanSupportTest, MultiInputScanNotSupported) {
  ExpectScanNotSupported(
      "Only single-input, single-carry scans are supported in Triton.", R"(
  ENTRY main {
    p0 = f32[10] parameter(0)
    p1 = f32[10] parameter(1)
    init = f32[] constant(0)
    scan = (f32[10], f32[10], f32[]) scan(p0, p1, init), dimensions={0},
      to_apply=add, num_carries=1, is_associative=true
    ROOT gte = f32[10] get-tuple-element(scan), index=0
  })",
      R"(
  add {
    Arg_0 = f32[] parameter(0)
    Arg_1 = f32[] parameter(1)
    Arg_2 = f32[] parameter(2)
    add0 = f32[] add(Arg_0, Arg_2)
    add1 = f32[] add(Arg_1, Arg_2)
    ROOT t = (f32[], f32[], f32[]) tuple(add0, add1, add0)
  })");
}

TEST_F(ScanSupportTest, MultiCarryScanNotSupported) {
  ExpectScanNotSupported(
      "Only single-input, single-carry scans are supported in Triton.", R"(
  ENTRY main {
    p0 = f32[10] parameter(0)
    init0 = f32[] constant(0)
    init1 = f32[] constant(0)
    scan = (f32[10], f32[], f32[]) scan(p0, init0, init1), dimensions={0},
      to_apply=add, num_carries=2, is_associative=true
    ROOT gte = f32[10] get-tuple-element(scan), index=0
  })",
      R"(
  add {
    Arg_0 = f32[] parameter(0)
    Arg_1 = f32[] parameter(1)
    Arg_2 = f32[] parameter(2)
    add0 = f32[] add(Arg_0, Arg_2)
    add1 = f32[] add(Arg_1, Arg_2)
    ROOT t = (f32[], f32[], f32[]) tuple(add0, add1, add0)
  })");
}

TEST_F(ScanSupportTest, NonAssociativeScanNotSupported) {
  ExpectScanNotSupported("Triton requires the scan combiner to be associative.",
                         R"(
  ENTRY main {
    param = f32[10] parameter(0)
    init = f32[] constant(0)
    scan = (f32[10], f32[]) scan(param, init), dimensions={0}, to_apply=add,
      num_carries=1, is_associative=false
    ROOT gte = f32[10] get-tuple-element(scan), index=0
  })");
}

TEST_F(ScanSupportTest, ScanOverNonLastDimensionSupported) {
  constexpr absl::string_view kHloText = R"(
  add {
    Arg_0 = f32[8] parameter(0)
    Arg_1 = f32[8] parameter(1)
    add = f32[8] add(Arg_0, Arg_1)
    ROOT t = (f32[8], f32[8]) tuple(add, add)
  }

  ENTRY triton_computation {
    param = f32[16,8] parameter(0)
    init = f32[8] parameter(1)
    scan = (f32[16,8], f32[8]) scan(param, init), dimensions={0}, to_apply=add,
      num_carries=1, is_associative=true
    ROOT gte = f32[16,8] get-tuple-element(scan), index=0
  })";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           kHloText, PRIMITIVE_TYPE_INVALID, HloOpcode::kScan));
  EXPECT_TRUE(IsTritonSupportedInstruction(
      ti.Instruction(), se::CudaComputeCapability::Hopper()));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{8},
                 se::CudaComputeCapability::Hopper());
}

TEST_F(ScanSupportTest, FloatNormalizedAdditiveScanSupported) {
  // FloatNormalization produces this combiner for bf16 scans on Ampere.
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti, ParseScanWithCombiner(R"(
  combiner {
    Arg_0 = bf16[] parameter(0)
    Arg_1 = bf16[] parameter(1)
    c0 = f32[] convert(Arg_0)
    c1 = f32[] convert(Arg_1)
    add = f32[] add(c0, c1)
    out = bf16[] convert(add)
    ROOT t = (bf16[], bf16[]) tuple(out, out)
  })"));
  EXPECT_TRUE(IsTritonSupportedInstruction(
      ti.Instruction(), se::CudaComputeCapability::Ampere()));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{},
                 se::CudaComputeCapability::Ampere());
}

TEST_F(ScanSupportTest, NonAdditiveScanNotSupported) {
  ExpectNonAdditiveScanNotSupported(R"(
  combiner {
    Arg_0 = bf16[] parameter(0)
    Arg_1 = bf16[] parameter(1)
    max = bf16[] maximum(Arg_0, Arg_1)
    ROOT t = (bf16[], bf16[]) tuple(max, max)
  })");
}

TEST_F(ScanSupportTest, FloatNormalizedNonAdditiveScanNotSupported) {
  ExpectNonAdditiveScanNotSupported(R"(
  combiner {
    Arg_0 = bf16[] parameter(0)
    Arg_1 = bf16[] parameter(1)
    c0 = f32[] convert(Arg_0)
    c1 = f32[] convert(Arg_1)
    max = f32[] maximum(c0, c1)
    out = bf16[] convert(max)
    ROOT t = (bf16[], bf16[]) tuple(out, out)
  })");
}

TEST_F(ScanSupportTest, ScanWithCarryDifferentFromOutputNotSupported) {
  ExpectNonAdditiveScanNotSupported(R"(
  combiner {
    Arg_0 = bf16[] parameter(0)
    Arg_1 = bf16[] parameter(1)
    sum = bf16[] add(Arg_0, Arg_1)
    carry = bf16[] add(sum, Arg_0)
    ROOT t = (bf16[], bf16[]) tuple(sum, carry)
  })");
}

TEST_F(ScanSupportTest, ScanWithNonParameterAddOperandNotSupported) {
  ExpectNonAdditiveScanNotSupported(R"(
  combiner {
    Arg_0 = bf16[] parameter(0)
    Arg_1 = bf16[] parameter(1)
    square = bf16[] multiply(Arg_0, Arg_0)
    add = bf16[] add(square, Arg_1)
    ROOT t = (bf16[], bf16[]) tuple(add, add)
  })");
}

TEST_F(ScanSupportTest, ScanWithMixedParameterTypesNotSupported) {
  // The add operands are converted parameters, so only the type check fails.
  ExpectScanNotSupported("Only additive scans are supported in Triton.", R"(
  ENTRY main {
    param = bf16[10] parameter(0)
    init = f32[] constant(0)
    scan = (f32[10], f32[]) scan(param, init), dimensions={0}, to_apply=add,
      num_carries=1, is_associative=true
    ROOT gte = f32[10] get-tuple-element(scan), index=0
  })",
                         R"(
  add {
    Arg_0 = bf16[] parameter(0)
    Arg_1 = f32[] parameter(1)
    c0 = f32[] convert(Arg_0)
    c1 = f32[] convert(Arg_1)
    add = f32[] add(c0, c1)
    out = f32[] convert(add)
    ROOT t = (f32[], f32[]) tuple(out, out)
  })");
}

TEST_F(ScanSupportTest, ScanWithoutOutputNotSupported) {
  ExpectScanNotSupported("Only additive scans are supported in Triton.", R"(
  ENTRY main {
    param = f32[10] parameter(0)
    init = f32[] constant(0)
    ROOT scan = (f32[]) scan(param, init), dimensions={0}, to_apply=add,
      num_carries=1, is_associative=true
  })",
                         R"(
  add {
    Arg_0 = f32[] parameter(0)
    Arg_1 = f32[] parameter(1)
    add = f32[] add(Arg_0, Arg_1)
    ROOT t = (f32[]) tuple(add)
  })");
}

using TransposeTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(TransposeTest, LoadTranspose3D) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  parameter_0 = $0[125,127,37] parameter(0)
  ROOT transpose = $0[127,37,125] $1(parameter_0), dimensions={1,2,0}
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));

  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 32, 16}, cc);
}

constexpr std::array kTestedOpsTranspose = {HloOpcode::kTranspose};

INSTANTIATE_TEST_SUITE_P(TransposeTestSuite, TransposeTest,
                         AllTestCombinationsForOpcodes(kTestedOpsTranspose),
                         SupportTestTypeAndOpcodeAndDeviceToString);

class SupportTestWithTypeAndDeviceParam
    : public SupportTest,
      public ::testing::WithParamInterface<
          std::tuple<PrimitiveType, se::GpuComputeCapability>> {};

using SliceTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(SliceTest, ContinuousSlice) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = (R"(
ENTRY triton_computation {
  p = $0[128,32] parameter(0)
  ROOT slice = $0[12,5] $1(p), slice={[116:128], [20:25]}
})");
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));

  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{8, 4}, cc);
}

TEST_P(SliceTest, NonContinuousSliceWhereStrideDividesOffsetEvenly) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = (R"(
ENTRY triton_computation {
  p = f32[16,16,32] parameter(0)
  ROOT slice = f32[4,4,8] slice(p), slice={[2:10:2], [2:6], [3:11]}
})");
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));

  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{2, 2, 2}, cc);
}

TEST_P(SliceTest, NonContinuousSliceWhereStrideDoesNotDivideOffsetEvenly) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = (R"(
ENTRY triton_computation {
  p = f32[16,16,32] parameter(0)
  ROOT slice = f32[4,4,8] slice(p), slice={[3:11:2], [2:6], [3:11]}
})");
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));

  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{2, 2, 2}, cc);
}

constexpr std::array kTestedOpsSlice = {HloOpcode::kSlice};

INSTANTIATE_TEST_SUITE_P(SliceTestSuite, SliceTest,
                         AllTestCombinationsForOpcodes(kTestedOpsSlice),
                         SupportTestTypeAndOpcodeAndDeviceToString);

class SupportTestWithDeviceParam
    : public SupportTest,
      public ::testing::WithParamInterface<se::GpuComputeCapability> {};

using ConcatenateDeviceTest = SupportTestWithDeviceParam;

TEST_P(ConcatenateDeviceTest,
       TritonDoesNotSupportConcatenateOfUnnestedParameters) {
  auto cc = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  p0 = $0[18,128,20] parameter(0)
  p1 = $0[18,128,20] parameter(1)
  p2 = $0[18,128,20] parameter(2)
  ROOT concatenate = $0[18,384,20] concatenate(p0, p1, p2), dimensions={1}
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(kHloTestTemplate, F32,
                                                      HloOpcode::kConcatenate));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 64, 1}, cc);
}

TEST_P(ConcatenateDeviceTest, TritonSupportsConcatenateOfOddSizedOperand) {
  auto cc = GetParam();
  // Operand 0 has an odd size (63) along concat dim (1), so only a tile size of
  // 1 along that dimension keeps every tile inside one operand.
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  p0 = $0[18,63,20] parameter(0)
  p1 = $0[18,128,20] parameter(1)
  ROOT concatenate = $0[18,191,20] concatenate(p0, p1), dimensions={1}
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(kHloTestTemplate, F32,
                                                      HloOpcode::kConcatenate));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 1, 1}, cc);
}

TEST_P(ConcatenateDeviceTest, TritonSupportsSub64AlignedConcatenate) {
  auto cc = GetParam();
  // Operand 0 has size 24 along concat dim (1), which is divisible by 8 (though
  // not 64). With a compatible tile size (8 along concat dim), tiling succeeds.
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  p0 = $0[18,24,20] parameter(0)
  p1 = $0[18,128,20] parameter(1)
  ROOT concatenate = $0[18,152,20] concatenate(p0, p1), dimensions={1}
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(kHloTestTemplate, F32,
                                                      HloOpcode::kConcatenate));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 8, 1}, cc);
}

INSTANTIATE_TEST_SUITE_P(ConcatenateTestSuite, ConcatenateDeviceTest,
                         ::testing::ValuesIn(AllDevicesToTest()),
                         SupportTestDeviceToString);

using ConcatenateTest = SupportTestWithTypeAndDeviceParam;

TEST_P(ConcatenateTest, IsTritonSupportedConcatenate) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  p0 = $0[128] parameter(0)
  p1 = $0[128] parameter(1)
  p2 = $0[128] parameter(2)
  ROOT result = $0[384] concatenate(p0, p1, p2), dimensions={0}
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti, ParseTemplateAndGetInstruction(
                                                 kHloTestTemplate, data_type,
                                                 HloOpcode::kConcatenate));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{64}, cc);
}

constexpr std::array kTestedOpsConcatenate = {HloOpcode::kConcatenate};

INSTANTIATE_TEST_SUITE_P(
    ConcatenateTestSuite, ConcatenateTest,
    ::testing::Combine(::testing::ValuesIn(AllXlaDataTypes()),
                       ::testing::ValuesIn(AllDevicesToTest())),
    SupportTestTypeAndDeviceToString);

using DynamicSliceTest = SupportTestWithTypeAndDeviceParam;

TEST_P(DynamicSliceTest, OperandTypes) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  operand = $0[256,256] parameter(0)
  start_1 = s32[] parameter(1)
  start_2 = s32[] constant(0)
  ROOT dynamic_slice_op = $0[32,256] dynamic-slice(operand, start_1, start_2),
                          dynamic_slice_sizes={32,256}
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti, ParseTemplateAndGetInstruction(
                                                 kHloTestTemplate, data_type,
                                                 HloOpcode::kDynamicSlice));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{2, 4}, cc);
}

INSTANTIATE_TEST_SUITE_P(
    DynamicSliceTestSuite, DynamicSliceTest,
    ::testing::Combine(::testing::ValuesIn(AllXlaDataTypes()),
                       ::testing::ValuesIn(AllDevicesToTest())),
    SupportTestTypeAndDeviceToString);

using DynamicSliceOffsetTypesTest = SupportTestWithTypeAndDeviceParam;

TEST_P(DynamicSliceOffsetTypesTest, DynamicSlice2D) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  operand = f32[256,256] parameter(0)
  start_1 = $0[] parameter(1)
  start_2 = $0[] parameter(2)
  ROOT dynamic_slice_op = f32[32,64] dynamic-slice(operand, start_1, start_2),
                          dynamic_slice_sizes={32,64}
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti, ParseTemplateAndGetInstruction(
                                                 kHloTestTemplate, data_type,
                                                 HloOpcode::kDynamicSlice));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{2, 4}, cc);
}

constexpr std::array kTestedOpsDynamicSlice = {HloOpcode::kDynamicSlice};

// Dynamic slices whose offset is computed and shared between several slices.
TEST_F(SupportTest, DynamicSlicesWithSharedComputedOffset) {
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  p0 = s32[64] parameter(0)
  p1 = s32[64] parameter(1)
  p2 = u32[1] parameter(2)
  convert = s32[1] convert(p2)
  c16 = s32[1] constant({16})
  multiply = s32[1] multiply(convert, c16)
  offset = s32[] bitcast(multiply)
  ds0 = s32[16] dynamic-slice(p0, offset), dynamic_slice_sizes={16}
  ds1 = s32[16] dynamic-slice(p1, offset), dynamic_slice_sizes={16}
  ROOT add = s32[16] add(ds0, ds1)
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kDynamicSlice));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{16},
                 DefaultDeviceForTesting());
}

INSTANTIATE_TEST_SUITE_P(
    DynamicSliceOffsetTypesTestSuite, DynamicSliceOffsetTypesTest,
    ::testing::Combine(::testing::Values(S8, S16, S32, S64, U8, U16, U32, U64),
                       ::testing::ValuesIn(AllDevicesToTest())),
    SupportTestTypeAndDeviceToString);

using DynamicUpdateSliceTest = SupportTestWithTypeAndDeviceParam;

TEST_P(DynamicUpdateSliceTest, DynamicUpdateSlice2D) {
  auto [data_type, cc] = GetParam();
  constexpr absl::string_view kHloTestTemplate = R"(
ENTRY triton_computation {
  base = $0[256,256] parameter(0)
  update = $0[32,256] parameter(1)
  start_1 = s32[] parameter(2)
  start_2 = s32[] constant(0)
  ROOT dus_op = $0[256,256] dynamic-update-slice(base, update, start_1, start_2)
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type,
                                     HloOpcode::kDynamicUpdateSlice));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{2, 4}, cc);
}

INSTANTIATE_TEST_SUITE_P(
    DynamicUpdateSliceTestSuite, DynamicUpdateSliceTest,
    ::testing::Combine(::testing::ValuesIn(AllXlaDataTypes()),
                       ::testing::ValuesIn(AllDevicesToTest())),
    SupportTestTypeAndDeviceToString);

using DynamicUpdateSliceOffsetTypesTest = SupportTestWithTypeAndDeviceParam;

TEST_P(DynamicUpdateSliceOffsetTypesTest, DynamicUpdateSlice2D) {
  auto [data_type, cc] = GetParam();
  constexpr absl::string_view kHloTestTemplate = R"(
ENTRY triton_computation {
  base = f32[256,256] parameter(0)
  update = f32[32,64] parameter(1)
  start_1 = $0[] parameter(2)
  start_2 = $0[] parameter(3)
  ROOT dus_op = f32[256,256] dynamic-update-slice(base, update, start_1, start_2)
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type,
                                     HloOpcode::kDynamicUpdateSlice));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{2, 4}, cc);
}

INSTANTIATE_TEST_SUITE_P(
    DynamicUpdateSliceOffsetTypesTestSuite, DynamicUpdateSliceOffsetTypesTest,
    ::testing::Combine(::testing::Values(S8, S16, S32, S64, U8, U16, U32, U64),
                       ::testing::ValuesIn(AllDevicesToTest())),
    SupportTestTypeAndDeviceToString);

constexpr std::array kTestedOpsDynamicUpdateSlice = {
    HloOpcode::kDynamicUpdateSlice};

using CollectiveTest = SupportTestWithTypeAndDeviceParam;

TEST_P(CollectiveTest, IsTritonSupportedAllGather) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  input = $0[128,64] parameter(0)
  ROOT all-gather = $0[128,128] all-gather(input),
    replica_groups={{0,1}}, dimensions={1}
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kAllGather));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{2, 2}, cc);
}

TEST_P(CollectiveTest, IsTritonSupportedAllGatherStartAndDone) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  input = $0[128,32] parameter(0)
  all-gather-start = ($0[128,32], $0[256,32]) all-gather-start(input),
    replica_groups={{0,1}}, dimensions={0}
  ROOT all-gather-done = $0[256,32] all-gather-done(all-gather-start)
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti, ParseTemplateAndGetInstruction(
                                                 kHloTestTemplate, data_type,
                                                 HloOpcode::kAllGatherStart));
  RunSupportTest(std::move(ti),
                 /*output_tile_sizes=*/{2, 2}, cc);
}

TEST_P(CollectiveTest, IsTritonSupportedAllReduce) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
apply_op {
  x = $0[] parameter(0)
  y = $0[] parameter(1)
  ROOT apply_op = $0[] add(x, y)
}

ENTRY triton_computation {
  input = $0[128,32] parameter(0)
  ROOT all-reduce = $0[128,32] all-reduce(input), replica_groups={},
      to_apply=apply_op
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kAllReduce));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{2, 2}, cc);
}

TEST_P(CollectiveTest, IsTritonSupportedAllToAll) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  input = $0[128,64] parameter(0)
  ROOT all-to-all = $0[128,64] all-to-all(input),
    replica_groups={{0,1}}, dimensions={1},
    backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_ONE_SHOT"}}
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kAllToAll));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{2, 2}, cc);
}

TEST_P(CollectiveTest, UnsupportedAllToAllFailsGracefullyWithTriton) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  input = $0[128,32] parameter(0)
  ROOT a2a = ($0[128,32]) all-to-all(input), replica_groups={}
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kAllToAll));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{2, 2}, cc);
}

TEST_P(CollectiveTest, UnsupportedCollectivePermuteFailsGracefullyWithTriton) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  a = $0[128,32] parameter(0)
  ROOT collective-permute = $0[128,32] collective-permute(a),
      source_target_pairs={{1,0}, {0,1}, {2,2}}
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type,
                                     HloOpcode::kCollectivePermute));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{2, 2}, cc);
}

TEST_P(CollectiveTest,
       UnsupportedCollectivePermuteStartAndDoneFailGracefullyWithTriton) {
  auto [data_type, cc] = GetParam();
  // 'collective-permute-start' and 'collective-permute-done' need to be tested
  // together, since the HLO verifier relies on one directly consuming the
  // other.
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  a = $0[128,32] parameter(0)
  start = ($0[128,32], $0[128,32]) collective-permute-start(a),
      source_target_pairs={{1,0}, {0,1}, {2,2}}
  ROOT done = $0[128,32] collective-permute-done(start)
})";

  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti_start,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type,
                                     HloOpcode::kCollectivePermuteStart));
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti_done,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type,
                                     HloOpcode::kCollectivePermuteDone));

  RunSupportTest(std::move(ti_start), /*output_tile_sizes=*/{2, 2}, cc);
  RunSupportTest(std::move(ti_done), /*output_tile_sizes=*/{2, 2}, cc);
}

TEST_P(CollectiveTest, UnsupportedReduceScatterFailsGracefullyWithTriton) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
apply_op {
  lhs = $0[] parameter(0)
  rhs = $0[] parameter(1)
  ROOT apply_op = $0[] add(lhs, rhs)
}

ENTRY triton_computation {
  input = $0[8] parameter(0)
  ROOT result = $0[4] reduce-scatter(input), replica_groups={},
      dimensions={0}, to_apply=apply_op
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti, ParseTemplateAndGetInstruction(
                                                 kHloTestTemplate, data_type,
                                                 HloOpcode::kReduceScatter));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1}, cc);
}

TEST_P(CollectiveTest,
       UnsupportedAsyncStartAndUpdateAndDoneFailGracefullyWithTriton) {
  // 'async-start', 'async-update', and 'async-done' need to be tested together,
  // since the HLO verifier requires 'async-start' and 'async-done' to always
  // appear together within a module.
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
async_computation {
  ROOT p0 = $0[10] parameter(0)
}

ENTRY triton_computation {
  input = $0[10] parameter(0)
  async-start = (($0[10]), $0[10]) async-start(input),
    calls=async_computation
  async-update = (($0[10]), $0[10]) async-update(async-start),
    calls=async_computation
  ROOT async-done = $0[10] async-done(async-update), calls=async_computation
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti_start,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type,
                                     HloOpcode::kAsyncStart));
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti_update,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type,
                                     HloOpcode::kAsyncUpdate));
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti_done,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kAsyncDone));
  RunSupportTest(std::move(ti_start), /*output_tile_sizes=*/{1}, cc);
  RunSupportTest(std::move(ti_update), /*output_tile_sizes=*/{1}, cc);
  RunSupportTest(std::move(ti_done), /*output_tile_sizes=*/{1}, cc);
}

TEST_P(CollectiveTest,
       UnsupportedCollectiveBroadcastFailsGracefullyWithTriton) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  input = $0[128,32] parameter(0)
  ROOT result = $0[128,32] collective-broadcast(input), replica_groups={}
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type,
                                     HloOpcode::kCollectiveBroadcast));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{2, 2}, cc);
}

TEST_P(CollectiveTest, UnsupportedReplicaIdFailsGracefullyWithTriton) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  ROOT replica_id = u32[] replica-id()
})";

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kReplicaId));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{}, cc);
}

TEST_P(CollectiveTest, UnsupportedPartitionIdFailsGracefullyWithTriton) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  ROOT partition_id = u32[] partition-id()
})";

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti, ParseTemplateAndGetInstruction(
                                                 kHloTestTemplate, data_type,
                                                 HloOpcode::kPartitionId));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{}, cc);
}

TEST_P(CollectiveTest, UnsupportedRaggedAllToAllFailsGracefullyWithTriton) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  input = $0[128,32] parameter(0)
  output = $0[128,32] parameter(1)
  input_offsets = s32[1] parameter(2)
  send_sizes = s32[1] parameter(3)
  output_offsets = s32[1] parameter(4)
  recv_sizes = s32[1] parameter(5)
  ROOT root = $0[128,32] ragged-all-to-all(input, output, input_offsets, send_sizes, output_offsets, recv_sizes), replica_groups={}
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti, ParseTemplateAndGetInstruction(
                                                 kHloTestTemplate, data_type,
                                                 HloOpcode::kRaggedAllToAll));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{2, 2}, cc);
}

constexpr std::array kTestedOpsCollectives = {
    // clang-format off
    // go/keep-sorted start
    HloOpcode::kAllGather,
    HloOpcode::kAllGatherDone,
    HloOpcode::kAllGatherStart,
    HloOpcode::kAllReduce,
    HloOpcode::kAllReduceDone,
    HloOpcode::kAllReduceStart,
    HloOpcode::kAllToAll,
    HloOpcode::kAsyncDone,
    HloOpcode::kAsyncStart,
    HloOpcode::kAsyncUpdate,
    HloOpcode::kCollectiveBroadcast,
    HloOpcode::kCollectivePermute,
    HloOpcode::kCollectivePermuteDone,
    HloOpcode::kCollectivePermuteStart,
    HloOpcode::kCollectiveReduce,
    HloOpcode::kPartitionId,
    HloOpcode::kRaggedAllToAll,
    HloOpcode::kReduceScatter,
    HloOpcode::kReplicaId
    // go/keep-sorted end
    // clang-format on
};

INSTANTIATE_TEST_SUITE_P(
    CollectiveTestSuite, CollectiveTest,
    ::testing::Combine(::testing::ValuesIn(AllXlaDataTypes()),
                       ::testing::ValuesIn(AllDevicesToTest())),
    SupportTestTypeAndDeviceToString);

using BroadcastTest = SupportTestWithTypeAndDeviceParam;

TEST_P(BroadcastTest, Broadcast) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  input = $0[35,131] parameter(0)
  ROOT bcast = $0[3,35,131,12] broadcast(input), dimensions={1,2}
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kBroadcast));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{2, 16, 32, 8}, cc);
}

constexpr std::array kTestedOpsBroadcast = {HloOpcode::kBroadcast};

INSTANTIATE_TEST_SUITE_P(
    BroadcastTestSuite, BroadcastTest,
    ::testing::Combine(::testing::ValuesIn(AllXlaDataTypes()),
                       ::testing::ValuesIn(AllDevicesToTest())),
    SupportTestTypeAndDeviceToString);

using ParameterTest = SupportTestWithTypeAndDeviceParam;

TEST_P(ParameterTest, Parameter) {
  auto [data_type, cc] = GetParam();
  std::string hlo_test_template =
      R"(
ENTRY triton_computation {
  ROOT root = $0[35,131] parameter(0)
})";
  if (data_type == S4) {  // S4 is not a valid output, convert it to S8.
    hlo_test_template = R"(
ENTRY triton_computation {
  input = $0[35,131] parameter(0)
  ROOT noop = s8[35,131] convert(input)
})";
  }
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti, ParseTemplateAndGetInstruction(
                                                 hlo_test_template, data_type,
                                                 HloOpcode::kParameter));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{16, 32}, cc);
}

constexpr std::array kTestedOpsParameter = {HloOpcode::kParameter};

INSTANTIATE_TEST_SUITE_P(
    ParameterTestSuite, ParameterTest,
    ::testing::Combine(::testing::ValuesIn(AllXlaDataTypes()),
                       ::testing::ValuesIn(AllDevicesToTest())),
    SupportTestTypeAndDeviceToString);

using ConstantTest = SupportTestWithTypeAndDeviceParam;

TEST_P(ConstantTest, ConstantEffectiveScalar) {
  // The IsTritonSupportedReduction effectively tests the scalar constant
  // support.
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = absl::Substitute(R"(
ENTRY triton_computation {
  ROOT const = $$0[1,1] constant({{$0}})
})",
                                                        init_value(data_type));

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kConstant));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 1}, cc);
}

TEST_P(ConstantTest, Constant2D) {
  // The IsTritonSupportedReduction effectively tests the scalar constant
  // support.
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = absl::Substitute(R"(
ENTRY triton_computation {
  ROOT const = $$0[3,3] constant({{$0,$0,$0},{$0,$0,$0},{$0,$0,$0}})
})",
                                                        init_value(data_type));

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kConstant));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{2, 2}, cc);
}

constexpr std::array kTestedOpsConstant = {HloOpcode::kConstant};

INSTANTIATE_TEST_SUITE_P(
    ConstantTestSuite, ConstantTest,
    ::testing::Combine(::testing::ValuesIn(AllXlaDataTypes()),
                       ::testing::ValuesIn(AllDevicesToTest())),
    SupportTestTypeAndDeviceToString);

using IotaTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(IotaTest, Iota2D) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  ROOT input = $0[35,131] iota(), iota_dimension=0
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{16, 32}, cc);
}

constexpr std::array kTestedOpsIota = {HloOpcode::kIota};

INSTANTIATE_TEST_SUITE_P(IotaTestSuite, IotaTest,
                         AllTestCombinationsForOpcodes(kTestedOpsIota),
                         SupportTestTypeAndOpcodeAndDeviceToString);

using RngTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(RngTest, Rng) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  low = $0[] parameter(0)
  high = $0[] parameter(1)
  ROOT root = $0[33,77] rng(low, high), distribution=rng_uniform
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{16, 32}, cc);
}

constexpr std::array kTestedOpsRng = {HloOpcode::kRng};

INSTANTIATE_TEST_SUITE_P(RngTestSuite, RngTest,
                         AllTestCombinationsForOpcodes(kTestedOpsRng),
                         SupportTestTypeAndOpcodeAndDeviceToString);

using RngBitGeneratorTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(RngBitGeneratorTest, RngBitGenerator) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  state = u64[2] parameter(0)
  ROOT root = (u64[2], $0[33,77]) rng-bit-generator(state), algorithm=rng_three_fry
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTestMultipleOutputTiles(std::move(ti),
                                    /*output_tile_sizes=*/{{1}, {16, 32}}, cc);
}

INSTANTIATE_TEST_SUITE_P(
    RngBitGeneratorTestSuite, RngBitGeneratorTest,
    AllTestCombinationsForOpcodes({HloOpcode::kRngBitGenerator}),
    SupportTestTypeAndOpcodeAndDeviceToString);

using RngGetAndUpdateStateTest = SupportTestWithDeviceParam;

TEST_P(RngGetAndUpdateStateTest, RngGetAndUpdateState) {
  auto cc = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  ROOT root = u64[2]{0} rng-get-and-update-state(), delta=4096
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kRngGetAndUpdateState));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1}, cc);
}

INSTANTIATE_TEST_SUITE_P(RngGetAndUpdateStateTestSuite,
                         RngGetAndUpdateStateTest,
                         ::testing::ValuesIn(AllDevicesToTest()),
                         SupportTestDeviceToString);

using ComplexTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(ComplexTest, Complex) {
  auto [data_type, opcode, cc] = GetParam();

  const std::string kF32HloTestTemplate = R"(
ENTRY triton_computation {
  real = $0[33,77] parameter(0)
  imag = $0[33,77] parameter(1)
  ROOT root = c64[33,77] complex(real, imag)
})";
  const std::string kF64HloTestTemplate = R"(
ENTRY triton_computation {
  real = $0[33,77] parameter(0)
  imag = $0[33,77] parameter(1)
  ROOT root = c128[33,77] complex(real, imag)
})";

  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(
          data_type == F32 ? kF32HloTestTemplate : kF64HloTestTemplate,
          data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{16, 32}, cc);
}

INSTANTIATE_TEST_SUITE_P(ComplexTestSuite, ComplexTest,
                         AllTestCombinationsForOpcodes({HloOpcode::kComplex}),
                         SupportTestTypeAndOpcodeAndDeviceToString);

using ConditionalTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(ConditionalTest, Conditional) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
true_branch {
  p_true = $0[10] parameter(0)
  ROOT add = $0[10] add(p_true, p_true)
}
false_branch {
  p_false = $0[10] parameter(0)
  ROOT mul = $0[10] multiply(p_false, p_false)
}
ENTRY triton_computation {
  cond = pred[] parameter(0)
  operand = $0[10] parameter(1)
  ROOT conditional_op = $0[10] conditional(cond, operand, operand),
                              true_computation=true_branch,
                              false_computation=false_branch
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1}, cc);
}

INSTANTIATE_TEST_SUITE_P(
    ConditionalTestSuite, ConditionalTest,
    AllTestCombinationsForOpcodes({HloOpcode::kConditional}),
    SupportTestTypeAndOpcodeAndDeviceToString);

using WhileTest = SupportTestWithDeviceParam;
// TODO: b/363981282 - Add tests for more data types.
TEST_P(WhileTest, While) {
  auto cc = GetParam();
  const std::string kHloTestTemplate = R"(
body {
  constant = s32[] constant(1)
  prev = s32[] parameter(0)
  ROOT add = s32[] add(constant, prev)
}
condition {
  constant = s32[] constant(5)
  prev = s32[] parameter(0)
  ROOT greater-than = pred[] compare(constant, prev), direction=GT
}
ENTRY triton_computation {
  constant = s32[] constant(0)
  ROOT while = s32[] while(constant), condition=condition, body=body
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kWhile));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{}, cc);
}

INSTANTIATE_TEST_SUITE_P(WhileTestSuite, WhileTest,
                         ::testing::ValuesIn(AllDevicesToTest()),
                         SupportTestDeviceToString);

using CallTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(CallTest, Call) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
called_computation {
  p = $0[10] parameter(0)
  ROOT add = $0[10] add(p, p)
}

ENTRY triton_computation {
  operand = $0[10] parameter(0)
  ROOT call_op = $0[10] call(operand), to_apply=called_computation
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1}, cc);
}

INSTANTIATE_TEST_SUITE_P(CallTestSuite, CallTest,
                         AllTestCombinationsForOpcodes({HloOpcode::kCall}),
                         SupportTestTypeAndOpcodeAndDeviceToString);

using BatchNormInferenceTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(BatchNormInferenceTest, BatchNormInference) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  operand = $0[4,8,16,32] parameter(0)
  scale = $0[32] parameter(1)
  offset = $0[32] parameter(2)
  mean = $0[32] parameter(3)
  variance = $0[32] parameter(4)
  ROOT bn_inf = $0[4,8,16,32] batch-norm-inference(operand, scale, offset, mean, variance),
    epsilon=0.001, feature_index=3
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 1, 4, 8}, cc);
}

INSTANTIATE_TEST_SUITE_P(
    BatchNormInferenceSuite, BatchNormInferenceTest,
    AllTestCombinationsForOpcodes({HloOpcode::kBatchNormInference}),
    SupportTestTypeAndOpcodeAndDeviceToString);

using BatchNormTrainingTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(BatchNormTrainingTest, BatchNormTraining) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  operand = $0[4,8,16,32] parameter(0)
  scale = $0[32] parameter(1)
  offset = $0[32] parameter(2)
  ROOT bn_train = ($0[4,8,16,32], $0[32], $0[32]) batch-norm-training(operand, scale, offset),
    epsilon=0.001, feature_index=3
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTestMultipleOutputTiles(
      std::move(ti), /*output_tile_sizes=*/{{1, 1, 4, 8}, {1}, {1}}, cc);
}

INSTANTIATE_TEST_SUITE_P(
    BatchNormTrainingSuite, BatchNormTrainingTest,
    AllTestCombinationsForOpcodes({HloOpcode::kBatchNormTraining}),
    SupportTestTypeAndOpcodeAndDeviceToString);

using BatchNormGradTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(BatchNormGradTest, BatchNormGrad) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  operand = $0[4,8,16,32] parameter(0)
  scale = $0[32] parameter(1)
  mean = $0[32] parameter(2)
  variance = $0[32] parameter(3)
  grad_output = $0[4,8,16,32] parameter(4)
  ROOT bn_grad = ($0[4,8,16,32], $0[32], $0[32]) batch-norm-grad(operand, scale, mean, variance, grad_output),
    epsilon=0.001, feature_index=3
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTestMultipleOutputTiles(
      std::move(ti), /*output_tile_sizes=*/{{1, 1, 4, 8}, {1}, {1}}, cc);
}

INSTANTIATE_TEST_SUITE_P(
    BatchNormGradSuite, BatchNormGradTest,
    AllTestCombinationsForOpcodes({HloOpcode::kBatchNormGrad}),
    SupportTestTypeAndOpcodeAndDeviceToString);

using GetDimensionSizeTest = SupportTestWithDeviceParam;

TEST_P(GetDimensionSizeTest, GetDimensionSize) {
  const auto cc = GetParam();

  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  operand = s32[16, 32] parameter(0)
  ROOT get_dim_size = s32[] get-dimension-size(operand), dimensions={1}
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kGetDimensionSize));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{}, cc);
}

INSTANTIATE_TEST_SUITE_P(GetDimensionSizeSuite, GetDimensionSizeTest,
                         ::testing::ValuesIn(AllDevicesToTest()),
                         SupportTestDeviceToString);

using ReverseTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(ReverseTest, Reverse) {
  auto [data_type, opcode, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  operand = $0[16,32] parameter(0)
  ROOT reverse_op = $0[16,32] reverse(operand), dimensions={0, 1}
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{4, 8}, cc);
}

INSTANTIATE_TEST_SUITE_P(ReverseSuite, ReverseTest,
                         AllTestCombinationsForOpcodes({HloOpcode::kReverse}),
                         SupportTestTypeAndOpcodeAndDeviceToString);

using DotTestSimple = SupportTest;
using DotTest = SupportTest;

class DotTypesTest
    : public SupportTest,
      public ::testing::WithParamInterface<
          std::tuple<PrimitiveType, PrimitiveType, se::GpuComputeCapability>> {
 public:
  static std::string ParamToString(
      const ::testing::TestParamInfo<DotTypesTest::ParamType>& data) {
    auto [result_type, input_type, cc] = data.param;
    return absl::StrCat(primitive_util::LowercasePrimitiveTypeName(result_type),
                        "_",
                        primitive_util::LowercasePrimitiveTypeName(input_type),
                        "_", ComputeCapabilityToString(cc));
  };
};

TEST_P(DotTypesTest, Dot) {
  // Testing B[] = dot(A[], A[]).
  auto [result_type, input_type, cc] = GetParam();

  ExpectedFailMode fail_mode = ExpectedFailMode::kFail;
  if (input_type == F8E4M3FN || result_type == F8E4M3FN) {
    if (auto* cuda_cc = cc.cuda_compute_capability();
        cuda_cc && !cuda_cc->IsAtLeastHopper()) {
      // Hits llvm::report_fatal_error during Triton compilation.
      fail_mode = ExpectedFailMode::kFailOrCrash;
    }
  }
  if (input_type == F8E5M2FNUZ || result_type == F8E5M2FNUZ ||
      input_type == F8E4M3FNUZ || result_type == F8E4M3FNUZ) {
    if (auto* cuda_cc = cc.cuda_compute_capability()) {
      // Hits llvm::report_fatal_error during Triton compilation.
      fail_mode = ExpectedFailMode::kFailOrCrash;
    }
  }

  std::string hlo_text = R"(
ENTRY triton_computation {
  p0 = $0[128,256] parameter(0)
  p1 = $0[256,512] parameter(1)
  ROOT result = $1[128,512]{1,0} dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    backend_config={sizes:[64]}
}
)";
  hlo_text = absl::Substitute(
      hlo_text, primitive_util::LowercasePrimitiveTypeName(input_type),
      primitive_util::LowercasePrimitiveTypeName(result_type));

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           hlo_text, PRIMITIVE_TYPE_INVALID, HloOpcode::kDot));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{16, 32}, cc, fail_mode);
}

INSTANTIATE_TEST_SUITE_P(
    DotTestSuite, DotTypesTest,
    ::testing::Combine(
        ::testing::ValuesIn(AllOpSupportedTypes(HloOpcode::kDot)),
        ::testing::ValuesIn(AllOpSupportedTypes(HloOpcode::kDot)),
        ::testing::ValuesIn(AllDevicesToTest())),
    DotTypesTest::ParamToString);

class MixedF8DotTest
    : public SupportTest,
      public ::testing::WithParamInterface<
          std::tuple<PrimitiveType, PrimitiveType, se::GpuComputeCapability>> {
 public:
  static std::string ParamToString(
      const ::testing::TestParamInfo<ParamType>& info) {
    auto [lhs_type, rhs_type, cc] = info.param;
    return absl::StrCat(primitive_util::LowercasePrimitiveTypeName(lhs_type),
                        "_",
                        primitive_util::LowercasePrimitiveTypeName(rhs_type),
                        "_", ComputeCapabilityToString(cc));
  }
};

TEST_P(MixedF8DotTest, MixedF8Dot) {
  auto [lhs_type, rhs_type, cc] = GetParam();
  if (lhs_type == rhs_type) {
    GTEST_SKIP() << "Skipping same-type tests, covered by DotTypesTest";
  }

  if (auto* cuda_cc = cc.cuda_compute_capability();
      cuda_cc && !cuda_cc->IsAtLeastHopper()) {
    GTEST_SKIP() << "F8 requires Hopper+ GPUs";
  }

  std::string hlo_text = R"(
triton_computation {
  p0 = $0[128,256] parameter(0)
  p1 = $1[256,512] parameter(1)
  ROOT result = f32[128,512] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    backend_config={sizes:[64]}
}
)";
  hlo_text = absl::Substitute(
      hlo_text, primitive_util::LowercasePrimitiveTypeName(lhs_type),
      primitive_util::LowercasePrimitiveTypeName(rhs_type));

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           hlo_text, PRIMITIVE_TYPE_INVALID, HloOpcode::kDot));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{16, 32}, cc);
}

INSTANTIATE_TEST_SUITE_P(
    MixedF8DotTestSuite, MixedF8DotTest,
    ::testing::Combine(::testing::Values(F8E5M2, F8E4M3FN),
                       ::testing::Values(F8E5M2, F8E4M3FN),
                       ::testing::ValuesIn(AllDevicesToTest())),
    MixedF8DotTest::ParamToString);

TEST_F(DotTestSimple, MixedFnuzF8DotIsSupportedOnRocmAndRejectedOnCuda) {
  const std::string kHloTestTemplate = R"(
triton_computation {
  p0 = f8e4m3fnuz[128,256] parameter(0)
  p1 = f8e5m2fnuz[256,512] parameter(1)
  ROOT result = f32[128,512] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    backend_config={sizes:[64]}
}
)";

  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti_rocm,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kDot));
  RunSupportTest(std::move(ti_rocm), /*output_tile_sizes=*/{16, 32},
                 se::GpuComputeCapability(se::RocmComputeCapability("gfx942")));

  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti_cuda,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kDot));
  RunSupportTest(std::move(ti_cuda), /*output_tile_sizes=*/{16, 32},
                 se::GpuComputeCapability(se::CudaComputeCapability::Hopper()));
}

TEST_F(DotTestSimple, SingleBatchDim) {
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  p0 = $0[16,128,256] parameter(0)
  p1 = $0[16,256,512] parameter(1)
  ROOT result = $0[16,128,512] dot(p0, p1),
    lhs_batch_dims={0}, lhs_contracting_dims={2},
    rhs_batch_dims={0}, rhs_contracting_dims={1},
    backend_config={sizes:[64]}
}
)";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, F32, HloOpcode::kDot));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 16, 32},
                 DefaultDeviceForTesting());
}

TEST_F(DotTestSimple, MultipleNonContractingDimensions) {
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  p0 = $0[16,128,256] parameter(0)
  p1 = $0[16,256,512] parameter(1)
  ROOT result = $0[16,128,16,512] dot(p0, p1),
    lhs_contracting_dims={2}, rhs_contracting_dims={1},
    backend_config={sizes:[64]}
}
)";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, F32, HloOpcode::kDot));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 16, 1, 32},
                 DefaultDeviceForTesting());
}

TEST_F(DotTestSimple, MultipleContractingDimensions) {
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  p0 = $0[128,16,256] parameter(0)
  p1 = $0[16,256,512] parameter(1)
  ROOT result = $0[128,512] dot(p0, p1),
    lhs_contracting_dims={1, 2},
    rhs_contracting_dims={0, 1},
    backend_config={"sizes":["64", "4"]}
}
)";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, F32, HloOpcode::kDot));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{16, 32},
                 DefaultDeviceForTesting());
}

TEST_F(DotTestSimple, NonDefaultDimensionOrder_kmkn) {
  // Multiplying as [k, m] x [k, n] = [m, n].
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  p0 = $0[256,128] parameter(0)
  p1 = $0[256,512] parameter(1)
  ROOT result = $0[128,512] dot(p0, p1),
    lhs_contracting_dims={0},
    rhs_contracting_dims={0},
    backend_config={sizes:[64]}
}
)";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, F32, HloOpcode::kDot));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{16, 32},
                 DefaultDeviceForTesting());
}

TEST_F(DotTestSimple, NonDefaultDimensionOrder_mknk) {
  // Muliplying as [m, k] x [n, k] = [m, n].
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  p0 = $0[128,256] parameter(0)
  p1 = $0[512,256] parameter(1)
  ROOT result = $0[128,512] dot(p0, p1),
    lhs_contracting_dims={1},
    rhs_contracting_dims={1},
    backend_config={sizes:[64]}
}
)";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, F32, HloOpcode::kDot));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{16, 32},
                 DefaultDeviceForTesting());
}

class DotPrecisionTest
    : public DotTest,
      public ::testing::WithParamInterface<
          std::tuple<PrimitiveType, PrecisionConfig::Precision,
                     PrecisionConfig::Precision, se::GpuComputeCapability>> {};

std::string OperandPrecisionTestName(
    const ::testing::TestParamInfo<
        std::tuple<PrimitiveType, PrecisionConfig::Precision,
                   PrecisionConfig::Precision, se::GpuComputeCapability>>&
        data) {
  auto [type, lhs_precision, rhs_precision, cc] = data.param;
  return absl::StrCat(primitive_util::LowercasePrimitiveTypeName(type), "_",
                      PrecisionToString(lhs_precision), "_",
                      PrecisionToString(rhs_precision), "_",
                      ComputeCapabilityToString(cc));
}

TEST_P(DotPrecisionTest, OperandPrecision) {
  auto [data_type, lhs_precision, rhs_precision, cc] = GetParam();
  std::string hlo_text = absl::Substitute(
      R"(
ENTRY triton_computation {
  p0 = $0[128,256] parameter(0)
  p1 = $0[256,512] parameter(1)
  ROOT result = $0[128,512] dot(p0, p1),
    lhs_contracting_dims={1},
    rhs_contracting_dims={0},
    operand_precision={$1, $2},
    backend_config={sizes:[64]}
}
)",
      primitive_util::LowercasePrimitiveTypeName(data_type),
      PrecisionToString(lhs_precision), PrecisionToString(rhs_precision));

  ExpectedFailMode fail_mode = ExpectedFailMode::kFail;
  if (absl::c_linear_search(std::vector{F8E5M2, F8E4M3FN, S8}, data_type)) {
    fail_mode = ExpectedFailMode::kFailOrCrash;
  }
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(
          hlo_text, PrimitiveType::PRIMITIVE_TYPE_INVALID, HloOpcode::kDot));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{16, 32}, cc, fail_mode);
}

constexpr std::array kOperandPrecisions = {
    // All precisions except PACKED_NIBBLE.
    PrecisionConfig::DEFAULT,
    PrecisionConfig::HIGH,
    PrecisionConfig::HIGHEST,
};

INSTANTIATE_TEST_SUITE_P(
    DotPrecisionTestSuite, DotPrecisionTest,
    ::testing::Combine(
        ::testing::ValuesIn(AllOpSupportedTypes(HloOpcode::kDot)),
        ::testing::ValuesIn(kOperandPrecisions),
        ::testing::ValuesIn(kOperandPrecisions),
        ::testing::ValuesIn(AllDevicesToTest())),
    OperandPrecisionTestName);

class DotPrecisionAlgorithmTest
    : public DotTest,
      public ::testing::WithParamInterface<
          std::tuple<PrimitiveType, PrecisionConfig::Algorithm,
                     se::GpuComputeCapability>> {};

std::string DotPrecisionAlgorithmTestName(
    const ::testing::TestParamInfo<std::tuple<
        PrimitiveType, PrecisionConfig::Algorithm, se::GpuComputeCapability>>&
        data) {
  auto [type, algorigthm, cc] = data.param;
  return absl::StrCat(primitive_util::LowercasePrimitiveTypeName(type), "_",
                      AlgorithmToString(algorigthm), "_",
                      ComputeCapabilityToString(cc));
}

TEST_P(DotPrecisionAlgorithmTest, Algorithm) {
  auto [data_type, algorithm, cc] = GetParam();
  std::string hlo_text =
      absl::Substitute(R"(
ENTRY triton_computation {
  p0 = $0[128,256] parameter(0)
  p1 = $0[256,512] parameter(1)
  ROOT result = $0[128,512] dot(p0, p1),
    lhs_contracting_dims={1},
    rhs_contracting_dims={0},
    algorithm=$1,
    backend_config={sizes:[64]}
}
)",
                       primitive_util::LowercasePrimitiveTypeName(data_type),
                       AlgorithmToString(algorithm));
  // TODO(b/433240828): triton fails on this combinations but only in debug
  // mode. Also, maybe update the test to fail gracefully in case of crashes.
  if (algorithm == PrecisionConfig::ALG_DOT_F64_F64_F64 &&
      primitive_util::BitWidth(data_type) < 32) {
    GTEST_SKIP()
        << "b/433240828: Triton fails on this combination in debug mode.";
  }

  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(hlo_text, F32, HloOpcode::kDot));
  ExpectedFailMode fail_mode = ExpectedFailMode::kFail;
  if (absl::c_linear_search(
          std::vector{F8E5M2, F8E4M3FN, F8E4M3, S8, F8E5M2FNUZ, F8E4M3FNUZ},
          data_type)) {
    fail_mode = ExpectedFailMode::kFailOrCrash;
  }
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{16, 32}, cc, fail_mode);
}

INSTANTIATE_TEST_SUITE_P(
    DotPrecisionTestSuite, DotPrecisionAlgorithmTest,
    ::testing::Combine(
        ::testing::ValuesIn(AllOpSupportedTypes(HloOpcode::kDot)),
        ::testing::ValuesIn(AllPrecisionAlgorithms()),
        ::testing::ValuesIn(AllDevicesToTest())),
    DotPrecisionAlgorithmTestName);

class ScaledDotTest : public SupportTest,
                      public ::testing::WithParamInterface<PrimitiveType> {};

TEST_P(ScaledDotTest, ScaledDotOperandTypes) {
  auto type = GetParam();
  const std::string kHloTestTemplate = R"(
HloModule ScaledDotOperandTypes

ENTRY triton_computation {
  lhs = $0[16, 32] parameter(0)
  lhs_scale = f8e8m0fnu[16, 1] parameter(1)
  rhs = $0[32, 16] parameter(2)
  rhs_scale = f8e8m0fnu[1, 16] parameter(3)
  ROOT dot = f32[16, 16] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
      lhs_contracting_dims={1},
      rhs_contracting_dims={0},
      backend_config={sizes:[16]}
}
)";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(kHloTestTemplate, type,
                                                      HloOpcode::kScaledDot));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{16, 16},
                 se::CudaComputeCapability::Hopper());
}

TEST_P(ScaledDotTest, ScaledDotScaleTypes) {
  auto type = GetParam();
  const std::string kHloTestTemplate = R"(
HloModule ScaledDotOperandTypes

ENTRY triton_computation {
  lhs = f8e4m3fn[16, 32] parameter(0)
  lhs_scale = $0[16, 1] parameter(1)
  rhs = f8e4m3fn[32, 16] parameter(2)
  rhs_scale = $0[1, 16] parameter(3)
  ROOT dot = f32[16, 16] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
      lhs_contracting_dims={1},
      rhs_contracting_dims={0},
      backend_config={sizes:[16]}
}
)";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(kHloTestTemplate, type,
                                                      HloOpcode::kScaledDot));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{16, 16},
                 se::CudaComputeCapability::Hopper());
}

std::string ScaledDotTestName(
    const ::testing::TestParamInfo<ScaledDotTest::ParamType>& info) {
  return std::string(primitive_util::LowercasePrimitiveTypeName(info.param));
}

INSTANTIATE_TEST_SUITE_P(
    ScaledDotTest, ScaledDotTest,
    ::testing::ValuesIn(AllOpSupportedTypes(HloOpcode::kScaledDot)),
    ScaledDotTestName);

TEST_F(HloHardwareIndependentTestBase, ScaledDotPreAmpereIsRejected) {
  const std::string kHlo = R"(
HloModule ScaledDotPreAmpere

ENTRY triton_computation {
  lhs = f8e4m3fn[16, 32] parameter(0)
  lhs_scale = f8e8m0fnu[16, 1] parameter(1)
  rhs = f8e4m3fn[32, 16] parameter(2)
  rhs_scale = f8e8m0fnu[1, 16] parameter(3)
  ROOT dot = f32[16, 16] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
      lhs_contracting_dims={1},
      rhs_contracting_dims={0},
      backend_config={sizes:[16]}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* dot = module->entry_computation()->root_instruction();
  EXPECT_FALSE(IsTritonSupportedInstruction(
      *dot, se::GpuComputeCapability(se::CudaComputeCapability::Volta())));
}

TEST_F(HloHardwareIndependentTestBase, ScaledDotBlock16IsRejectedOnBlackwell) {
  struct TestCase {
    absl::string_view lhs;
    absl::string_view rhs;
    absl::string_view lhs_scale;
    absl::string_view rhs_scale;
    bool allowed_on_blackwell;
  };
  constexpr TestCase kCases[] = {
      {"f4e2m1fn[128,256]", "f4e2m1fn[128,256]", "f8e4m3fn[128,16]",
       "f8e4m3fn[128,16]", /*allowed_on_blackwell=*/true},
      {"f4e2m1fn[128,256]", "f4e2m1fn[128,256]", "f8e4m3fn[128,16]",
       "f8e8m0fnu[128,8]", /*allowed_on_blackwell=*/false},
      {"f4e2m1fn[128,256]", "f4e2m1fn[128,256]", "f8e8m0fnu[128,8]",
       "f8e4m3fn[128,16]", /*allowed_on_blackwell=*/false},
      {"f4e2m1fn[128,256]", "f4e2m1fn[128,256]", "f8e8m0fnu[128,16]",
       "f8e8m0fnu[128,16]", /*allowed_on_blackwell=*/false},
      {"f8e4m3fn[128,256]", "f8e4m3fn[128,256]", "f8e8m0fnu[128,16]",
       "f8e8m0fnu[128,8]", /*allowed_on_blackwell=*/false},
      {"f4e2m1fn[128,256]", "f4e2m1fn[128,256]", "f8e8m0fnu[128,8]",
       "f8e8m0fnu[128,8]", /*allowed_on_blackwell=*/true},
  };
  for (const TestCase& tc : kCases) {
    std::string hlo =
        absl::Substitute(R"hlo(
      ENTRY e {
        lhs = $0 parameter(0)
        rhs = $1 parameter(1)
        lhs_scale = $2 parameter(2)
        rhs_scale = $3 parameter(3)
        ROOT dot = bf16[128,128] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
            lhs_contracting_dims={1}, rhs_contracting_dims={1}
      })hlo",
                         tc.lhs, tc.rhs, tc.lhs_scale, tc.rhs_scale);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(hlo));
    const HloInstruction* dot = module->entry_computation()->root_instruction();
    CodegenDecision blackwell = IsTritonSupportedInstruction(
        *dot, se::GpuComputeCapability(se::CudaComputeCapability::Blackwell()));
    EXPECT_EQ(blackwell.IsAllowed(), tc.allowed_on_blackwell) << hlo;
    if (!tc.allowed_on_blackwell) {
      EXPECT_THAT(blackwell.Explain(), HasSubstr("block-16"));
    }
    EXPECT_TRUE(
        IsTritonSupportedInstruction(
            *dot, se::GpuComputeCapability(se::CudaComputeCapability::Hopper()))
            .IsAllowed())
        << hlo;
  }
}

TEST_F(HloHardwareIndependentTestBase,
       ScaledDotRequiresAtLeastOneNonContractingDimension) {
  constexpr absl::string_view kCases[] = {
      R"hlo(
        ENTRY e {
          lhs = f8e4m3fn[3,128] parameter(0)
          rhs = f8e4m3fn[3,128,64] parameter(1)
          lhs_scale = f8e8m0fnu[3,4] parameter(2)
          rhs_scale = f8e8m0fnu[3,4,64] parameter(3)
          ROOT dot = f32[3,64] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
              lhs_batch_dims={0}, rhs_batch_dims={0},
              lhs_contracting_dims={1}, rhs_contracting_dims={1}
        })hlo",
      R"hlo(
        ENTRY e {
          lhs = f8e4m3fn[64,128] parameter(0)
          rhs = f8e4m3fn[128] parameter(1)
          lhs_scale = f8e8m0fnu[64,4] parameter(2)
          rhs_scale = f8e8m0fnu[4] parameter(3)
          ROOT dot = f32[64] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
              lhs_contracting_dims={1}, rhs_contracting_dims={0}
        })hlo",
  };
  se::GpuComputeCapability hopper(se::CudaComputeCapability::Hopper());
  for (absl::string_view hlo : kCases) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(hlo));
    const HloInstruction* dot = module->entry_computation()->root_instruction();
    CodegenDecision decision = IsTritonSupportedInstruction(*dot, hopper);
    EXPECT_TRUE(decision.IsForbidden()) << hlo;
    EXPECT_THAT(decision.Explain(), HasSubstr("non-contracting dimension"));
  }
}

// Triton cannot lower F8E4M3FN conversions before sm89.
class ScaledDotF8E4M3FNTest
    : public SupportTest,
      public ::testing::WithParamInterface<se::GpuComputeCapability> {};

TEST_P(ScaledDotF8E4M3FNTest, MixedWithBF16) {
  const std::string kHloTestTemplate = R"(
HloModule ScaledDotF8E4M3FNMixedWithBF16

ENTRY triton_computation {
  lhs = f8e4m3fn[16, 32] parameter(0)
  lhs_scale = f8e8m0fnu[16, 1] parameter(1)
  rhs = $0[32, 16] parameter(2)
  rhs_scale = f8e8m0fnu[] constant(1)
  rhs_scale_broadcast = f8e8m0fnu[1, 16] broadcast(rhs_scale), dimensions={}
  ROOT dot = f32[16, 16] scaled-dot(lhs, rhs, lhs_scale, rhs_scale_broadcast),
      lhs_contracting_dims={1},
      rhs_contracting_dims={0},
      backend_config={sizes:[16]}
}
)";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(kHloTestTemplate, BF16,
                                                      HloOpcode::kScaledDot));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{16, 16}, GetParam(),
                 ExpectedFailMode::kFailOrCrash);
}

INSTANTIATE_TEST_SUITE_P(
    ScaledDotF8E4M3FNTestSuite, ScaledDotF8E4M3FNTest,
    ::testing::Values(
        se::GpuComputeCapability(se::CudaComputeCapability::Ampere()),
        se::GpuComputeCapability(se::CudaComputeCapability(8, 9)),
        se::GpuComputeCapability(se::CudaComputeCapability::Hopper())));

TEST_F(SupportTest, NestedFusionsAreRejected) {
  // Nested fusions are not supported by xtile emitter.
  absl::string_view hlo_text = R"(
lhs {
  ROOT p0 = bf16[16,32] parameter(0)
}

rhs {
  ROOT p0 = bf16[32,64] parameter(0)
}

triton_computation {
  p0 = bf16[16,32] parameter(0)
  p1 = bf16[32,64] parameter(1)
  lhs = bf16[16,32] fusion(p0), kind=kCustom, calls=lhs
  rhs = bf16[32,64] fusion(p1), kind=kCustom, calls=rhs
  ROOT dot = bf16[16,64] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY entry {
  p0 = bf16[16,32] parameter(0)
  p1 = bf16[32,64] parameter(1)
  ROOT fusion = bf16[16,64] fusion(p0, p1), kind=kCustom, calls=triton_computation
}
)";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(hlo_text, F32, HloOpcode::kFusion));
  se::GpuComputeCapability cc = DefaultDeviceForTesting();
  CodegenDecision decision = IsTritonSupportedInstruction(ti.Instruction(), cc);
  ASSERT_TRUE(decision.IsForbidden());
  EXPECT_THAT(decision.Explain(),
              HasSubstr("Nested fusions are not supported"));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{64, 32}, cc);
}

class BitcastConvertTest
    : public SupportTest,
      public ::testing::WithParamInterface<
          std::tuple<PrimitiveType, PrimitiveType, se::GpuComputeCapability>> {
};

TEST_P(BitcastConvertTest, BitcastConvert) {
  auto [data_type_in, data_type_out, cc] = GetParam();

  if (primitive_util::IsComplexType(data_type_in) !=
      primitive_util::IsComplexType(data_type_out)) {
    GTEST_SKIP()
        << "BitcastConvert does not support complex <-> real conversion.";
  }

  std::string hlo_text;
  std::vector<int64_t> output_tile_sizes = {1, 32};

  const int bit_width_in = primitive_util::StorageBitWidth(data_type_in);
  const int bit_width_out = primitive_util::StorageBitWidth(data_type_out);
  const std::string data_type_in_str =
      primitive_util::LowercasePrimitiveTypeName(data_type_in);
  const std::string data_type_out_str =
      primitive_util::LowercasePrimitiveTypeName(data_type_out);

  if (bit_width_in == bit_width_out) {
    hlo_text = absl::Substitute(
        R"(
ENTRY triton_computation {
  parameter = $0[33,68] parameter(0)
  ROOT bc_convert = $1[33,68] bitcast-convert(parameter)
})",
        data_type_in_str, data_type_out_str);
  } else if (bit_width_in > bit_width_out) {
    hlo_text = absl::Substitute(
        R"(
ENTRY triton_computation {
  parameter = $0[33] parameter(0)
  ROOT bc_convert = $1[33, $2] bitcast-convert(parameter)
})",
        data_type_in_str, data_type_out_str, bit_width_in / bit_width_out);
  } else {  // bit_width_in < bit_width_out
    hlo_text = absl::Substitute(
        R"(
ENTRY triton_computation {
  parameter = $0[33, $1] parameter(0)
  ROOT bc_convert = $2[33] bitcast-convert(parameter)
})",
        data_type_in_str, bit_width_out / bit_width_in, data_type_out_str);
    output_tile_sizes = {1};
  }

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           hlo_text, data_type_in, HloOpcode::kBitcastConvert));

  RunSupportTest(std::move(ti), output_tile_sizes, cc);
}

TEST_P(BitcastConvertTest, BitcastConvertDisguisedAsBitcast) {
  auto [data_type_in, data_type_out, cc] = GetParam();

  if (primitive_util::IsComplexType(data_type_in) !=
      primitive_util::IsComplexType(data_type_out)) {
    GTEST_SKIP()
        << "BitcastConvert does not support complex <-> real conversion.";
  }

  const int bit_width_in = primitive_util::StorageBitWidth(data_type_in);
  const int bit_width_out = primitive_util::StorageBitWidth(data_type_out);
  std::vector<int64_t> output_tile_sizes = {1, 32};
  std::string hlo_text;
  const std::string data_type_in_str =
      primitive_util::LowercasePrimitiveTypeName(data_type_in);
  const std::string data_type_out_str =
      primitive_util::LowercasePrimitiveTypeName(data_type_out);

  if (bit_width_in == bit_width_out) {
    hlo_text = absl::Substitute(
        R"(
ENTRY triton_computation {
  parameter = $0[33,68] parameter(0)
  ROOT bc = $1[33,68] bitcast(parameter)
})",
        data_type_in_str, data_type_out_str);
  } else if (bit_width_in > bit_width_out) {
    hlo_text = absl::Substitute(
        R"(
ENTRY triton_computation {
  parameter = $0[33] parameter(0)
  ROOT bc = $1[33, $2] bitcast(parameter)
})",
        data_type_in_str, data_type_out_str, bit_width_in / bit_width_out);
  } else {  // bit_width_in < bit_width_out
    hlo_text = absl::Substitute(
        R"(
ENTRY triton_computation {
  parameter = $0[33, $1] parameter(0)
  ROOT bc = $2[33] bitcast(parameter)
})",
        data_type_in_str, bit_width_out / bit_width_in, data_type_out_str);
    output_tile_sizes = {1};
  }

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(hlo_text, data_type_in,
                                                      HloOpcode::kBitcast));

  RunSupportTest(std::move(ti), output_tile_sizes, cc);
}

std::string BitcastConvertTestName(
    const ::testing::TestParamInfo<BitcastConvertTest::ParamType>& info) {
  auto [in_type, out_type, cc] = info.param;
  return absl::StrCat(primitive_util::LowercasePrimitiveTypeName(in_type), "_",
                      primitive_util::LowercasePrimitiveTypeName(out_type), "_",
                      ComputeCapabilityToString(cc));
}

INSTANTIATE_TEST_SUITE_P(
    BitcastConvertSuite, BitcastConvertTest,
    ::testing::Combine(::testing::ValuesIn(AllXlaDataTypes()),
                       ::testing::ValuesIn(AllXlaDataTypes()),
                       ::testing::ValuesIn(AllDevicesToTest())),
    BitcastConvertTestName);

using AddDependencyTest = SupportTestWithDeviceParam;

TEST_P(AddDependencyTest, AddDependency) {
  auto cc = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  param = f32[10] parameter(0)
  token0 = token[] after-all()
  ROOT add_dep = f32[10] add-dependency(param, token0)
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kAddDependency));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1}, cc);
}

INSTANTIATE_TEST_SUITE_P(AddDependencySuite, AddDependencyTest,
                         ::testing::ValuesIn(AllDevicesToTest()),
                         SupportTestDeviceToString);

using AfterAllTest = SupportTestWithDeviceParam;

TEST_P(AfterAllTest, AfterAll) {
  auto cc = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  token0 = token[] after-all()
  token1 = token[] after-all()
  ROOT token2 = token[] after-all(token0, token1)
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kAfterAll));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{}, cc);
}

INSTANTIATE_TEST_SUITE_P(AfterAllSuite, AfterAllTest,
                         ::testing::ValuesIn(AllDevicesToTest()),
                         SupportTestDeviceToString);

using TupleTest = SupportTestWithDeviceParam;

TEST_P(TupleTest, Tuple) {
  auto cc = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  p0 = f32[10] parameter(0)
  p1 = s32[5] parameter(1)
  ROOT tuple_op = (f32[10], s32[5]) tuple(p0, p1)
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kTuple));
  RunSupportTestMultipleOutputTiles(std::move(ti),
                                    /*output_tile_sizes=*/{{1}, {1}}, cc);
}

INSTANTIATE_TEST_SUITE_P(TupleSuite, TupleTest,
                         ::testing::ValuesIn(AllDevicesToTest()),
                         SupportTestDeviceToString);

using GetTupleElementTest = SupportTestWithDeviceParam;

TEST_P(GetTupleElementTest, GetTupleElement) {
  auto cc = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  tuple_op = (f32[10], s32[5]) parameter(0)
  ROOT gte = f32[10] get-tuple-element(tuple_op), index=0
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kGetTupleElement));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1}, cc);
}

INSTANTIATE_TEST_SUITE_P(GetTupleElementSuite, GetTupleElementTest,
                         ::testing::ValuesIn(AllDevicesToTest()),
                         SupportTestDeviceToString);

using CustomCallTest = SupportTestWithDeviceParam;

TEST_P(CustomCallTest, CustomCall) {
  auto cc = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  parameter = f32[10] parameter(0)
  ROOT custom_call_op = f32[10] custom-call(parameter), custom_call_target="SomeTarget"
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kCustomCall));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1}, cc);
}

INSTANTIATE_TEST_SUITE_P(CustomCallSuite, CustomCallTest,
                         ::testing::ValuesIn(AllDevicesToTest()),
                         SupportTestDeviceToString);

class CholeskyTest
    : public SupportTest,
      public ::testing::WithParamInterface<
          // The bool parameter is used to parametrize the lower=?.
          std::tuple<PrimitiveType, se::GpuComputeCapability, bool>> {};

TEST_P(CholeskyTest, Cholesky) {
  auto [data_type, cc, lower] = GetParam();

  const std::string kHloTestTemplate = absl::Substitute(
      R"(
ENTRY triton_computation {
  parameter = $0[4,4] parameter(0)
  ROOT cholesky_op = $0[4,4] cholesky(parameter), lower=$1
})",
      primitive_util::LowercasePrimitiveTypeName(data_type), lower);

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kCholesky));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{2, 2}, cc);
}

std::string CholeskyTestName(
    const ::testing::TestParamInfo<
        std::tuple<PrimitiveType, se::GpuComputeCapability, bool>>& data) {
  const auto [data_type, cc, lower] = data.param;
  return absl::StrCat(primitive_util::LowercasePrimitiveTypeName(data_type),
                      "_", ComputeCapabilityToString(cc), "_", lower);
}

INSTANTIATE_TEST_SUITE_P(
    CholeskySuite, CholeskyTest,
    ::testing::Combine(
        ::testing::ValuesIn(AllOpSupportedTypes(HloOpcode::kCholesky)),
        ::testing::ValuesIn(AllDevicesToTest()), ::testing::Bool()),
    CholeskyTestName);

class TriangularSolveParamTest
    : public SupportTest,
      public ::testing::WithParamInterface<
          std::tuple<PrimitiveType, se::GpuComputeCapability, bool /*lower*/,
                     bool /*unit_diagonal*/,
                     TriangularSolveOptions::Transpose /*transpose_a*/>> {
 public:
  static std::string ParamToString(
      const ::testing::TestParamInfo<ParamType>& info) {
    auto [data_type, cc, lower, unit_diagonal, transpose_a] = info.param;
    return absl::StrCat(primitive_util::LowercasePrimitiveTypeName(data_type),
                        "_", ComputeCapabilityToString(cc), "_lower", lower,
                        "_unitdiag", unit_diagonal, "_",
                        TriangularSolveOptions::Transpose_Name(transpose_a));
  }
};

INSTANTIATE_TEST_SUITE_P(
    TriangularSolveSuite, TriangularSolveParamTest,
    ::testing::Combine(
        ::testing::ValuesIn(AllOpSupportedTypes(HloOpcode::kTriangularSolve)),
        ::testing::ValuesIn(AllDevicesToTest()),
        ::testing::Bool(),  // lower
        ::testing::Bool(),  // unit_diagonal
        ::testing::ValuesIn({TriangularSolveOptions::NO_TRANSPOSE,
                             TriangularSolveOptions::TRANSPOSE,
                             TriangularSolveOptions::ADJOINT})),
    TriangularSolveParamTest::ParamToString);

TEST_P(TriangularSolveParamTest, TriangularSolveLeftSideTrue) {
  auto [data_type, cc, lower, unit_diagonal, transpose_a] = GetParam();

  const std::string hlo_text = absl::Substitute(
      R"(
ENTRY triton_computation {
  a = $0[2,4,4] parameter(0)
  b = $0[2,4,2] parameter(1)
  ROOT result = $0[2,4,2] triangular-solve(a, b),
    left_side=true, lower=$1, unit_diagonal=$2, transpose_a=$3
})",
      primitive_util::LowercasePrimitiveTypeName(data_type),
      lower ? "true" : "false", unit_diagonal ? "true" : "false",
      TriangularSolveOptions::Transpose_Name(transpose_a));

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           hlo_text, data_type, HloOpcode::kTriangularSolve));
  RunSupportTest(std::move(ti), {1, 2, 1}, cc);
}

TEST_P(TriangularSolveParamTest, TriangularSolveLeftSideFalse) {
  auto [data_type, cc, lower, unit_diagonal, transpose_a] = GetParam();

  const std::string hlo_text = absl::Substitute(
      R"(
ENTRY triton_computation {
  a = $0[2,4,4] parameter(0)
  b = $0[2,2,4] parameter(1)
  ROOT result = $0[2,2,4] triangular-solve(a, b),
    left_side=false, lower=$1, unit_diagonal=$2, transpose_a=$3
})",
      primitive_util::LowercasePrimitiveTypeName(data_type),
      lower ? "true" : "false", unit_diagonal ? "true" : "false",
      TriangularSolveOptions::Transpose_Name(transpose_a));

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           hlo_text, data_type, HloOpcode::kTriangularSolve));
  RunSupportTest(std::move(ti), {1, 1, 2}, cc);
}

using FftTest = SupportTestWithTypeAndDeviceParam;

TEST_P(FftTest, FFT) {
  auto [data_type, cc] = GetParam();

  const std::string hlo_text = R"(
ENTRY triton_computation {
  parameter = $0[16,16] parameter(0)
  ROOT fft_op = $0[16,16] fft(parameter), fft_type=FFT, fft_length={16}
})";

  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(hlo_text, data_type, HloOpcode::kFft));

  RunSupportTest(std::move(ti), {4, 4}, cc);
}

TEST_P(FftTest, IFFT) {
  auto [data_type, cc] = GetParam();

  const std::string hlo_text = R"(
ENTRY triton_computation {
  parameter = $0[16,16] parameter(0)
  ROOT fft_op = $0[16,16] fft(parameter), fft_type=IFFT, fft_length={16}
})";

  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(hlo_text, data_type, HloOpcode::kFft));

  RunSupportTest(std::move(ti), {4, 4}, cc);
}

TEST_P(FftTest, RFFT) {
  auto [data_type, cc] = GetParam();
  const std::string complex_data_type_str =
      primitive_util::LowercasePrimitiveTypeName(data_type);
  // Real type matching the complex type for real -> complex conversion.
  const std::string real_data_type_str =
      primitive_util::LowercasePrimitiveTypeName(
          primitive_util::ComplexComponentType(data_type));

  const std::string hlo_text = absl::Substitute(
      R"(
ENTRY triton_computation {
  parameter = $0[16,16,32] parameter(0)
  ROOT fft_op = $1[16,16,17] fft(parameter), fft_type=RFFT, fft_length={16,32}
})",
      real_data_type_str, complex_data_type_str);

  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(hlo_text, data_type, HloOpcode::kFft));

  RunSupportTest(std::move(ti), {4, 4, 4}, cc);
}

TEST_P(FftTest, IRFFT) {
  auto [data_type, cc] = GetParam();
  const std::string complex_data_type_str =
      primitive_util::LowercasePrimitiveTypeName(data_type);
  // Real type matching the complex type for complex -> real conversion.
  const std::string real_data_type_str =
      primitive_util::LowercasePrimitiveTypeName(
          primitive_util::ComplexComponentType(data_type));

  const std::string hlo_text = absl::Substitute(
      R"(
ENTRY triton_computation {
  parameter = $0[16,16,32,33] parameter(0)
  ROOT fft_op = $1[16,16,32,64] fft(parameter), fft_type=IRFFT, fft_length={16,32,64}
})",
      complex_data_type_str, real_data_type_str);

  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(hlo_text, data_type, HloOpcode::kFft));

  RunSupportTest(std::move(ti), {4, 4, 4, 4}, cc);
}

INSTANTIATE_TEST_SUITE_P(
    FftTestSuite, FftTest,
    // FFT takes a complex type either as input, output or both. When there is a
    // complex <-> real conversion, the real type can be directly inferred from
    // the complex type (C64 <-> F32, C128 <-> F64).
    ::testing::Combine(::testing::ValuesIn({C64, C128}),
                       ::testing::ValuesIn(AllDevicesToTest())),
    SupportTestTypeAndDeviceToString);

using CopyStartDoneTest = SupportTestWithTypeAndDeviceParam;

TEST_P(CopyStartDoneTest, CopyStartDone) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  parameter = $0[10,10,10] parameter(0)
  cp_start = ($0[10,10,10], $0[10,10,10], u32[]) copy-start(parameter)
  ROOT cp_done = $0[10,10,10] copy-done(cp_start)
})";

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti_start,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kCopyStart));
  RunSupportTest(std::move(ti_start), /*output_tile_sizes=*/{1, 1, 1}, cc);

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti_done,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kCopyDone));
  RunSupportTest(std::move(ti_done), /*output_tile_sizes=*/{1, 1, 1}, cc);
}
constexpr std::array kTestedOpsCopy = {HloOpcode::kCopyStart,
                                       HloOpcode::kCopyDone};

INSTANTIATE_TEST_SUITE_P(
    CopyStartDoneSuite, CopyStartDoneTest,
    ::testing::Combine(::testing::ValuesIn(AllXlaDataTypes()),
                       ::testing::ValuesIn(AllDevicesToTest())),
    SupportTestTypeAndDeviceToString);

using InfeedTest = SupportTestWithTypeAndDeviceParam;

TEST_P(InfeedTest, Infeed) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  token0 = token[] after-all()
  ROOT infeed_op = ($0[10], token[]) infeed(token0)
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kInfeed));
  RunSupportTestMultipleOutputTiles(std::move(ti),
                                    /*output_tile_sizes=*/{{1}, {}}, cc);
}

INSTANTIATE_TEST_SUITE_P(
    InfeedSuite, InfeedTest,
    ::testing::Combine(::testing::ValuesIn(AllXlaDataTypes()),
                       ::testing::ValuesIn(AllDevicesToTest())),
    SupportTestTypeAndDeviceToString);

using OutfeedTest = SupportTestWithTypeAndDeviceParam;

TEST_P(OutfeedTest, Outfeed) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  data = $0[10] parameter(0)
  token0 = token[] after-all()
  ROOT outfeed_op = token[] outfeed(data, token0)
})";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kOutfeed));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{}, cc);
}

using MapTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(MapTest, Map) {
  auto [data_type, opcode, cc] = GetParam();

  // Note: the test is only relevant for datatypes supported by kAdd op.
  const std::string kHloTestTemplate = R"(
map_computation {
  p = $0[] parameter(0)
  ROOT add = $0[] add(p, p)
}

ENTRY triton_computation {
  parameter = $0[10, 20] parameter(0)
  ROOT map_op = $0[10, 20] map(parameter), dimensions={0, 1}, to_apply=map_computation
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{4, 8}, cc);
}

INSTANTIATE_TEST_SUITE_P(MapSuite, MapTest,
                         AllTestCombinationsForOpcodes({HloOpcode::kMap}),
                         SupportTestTypeAndOpcodeAndDeviceToString);

INSTANTIATE_TEST_SUITE_P(
    OutfeedSuite, OutfeedTest,
    ::testing::Combine(::testing::ValuesIn(AllXlaDataTypes()),
                       ::testing::ValuesIn(AllDevicesToTest())),
    SupportTestTypeAndDeviceToString);

using SortTest = SupportTestWithTypeAndOpcodeAndDeviceParam;

TEST_P(SortTest, Sort) {
  auto [data_type, opcode, cc] = GetParam();

  const std::string kHloTestTemplate = R"(
compare {
  p.lhs.0 = $0[] parameter(0)
  p.rhs.0 = $0[] parameter(1)
  ROOT result = pred[] compare(p.lhs.0, p.rhs.0), direction=LT
}

ENTRY triton_computation {
  operand = $0[10,20,30] parameter(0)
  ROOT sort_op = $0[10,20,30] sort(operand), dimensions={2}, is_stable=true, to_apply=compare
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{2, 4, 8}, cc);
}

TEST_P(SortTest, KeyValueSort) {
  auto [data_type, opcode, cc] = GetParam();

  const std::string kHloTestTemplate = R"(
compare {
  p.lhs.0 = $0[] parameter(0)
  p.rhs.0 = $0[] parameter(1)
  p.lhs.1 = s32[] parameter(2)
  p.rhs.1 = s32[] parameter(3)
  ROOT result = pred[] compare(p.lhs.0, p.rhs.0), direction=LT
}

ENTRY triton_computation {
  keys = $0[10,20] parameter(0)
  values = s32[10,20] parameter(1)
  ROOT sort_op = ($0[10,20], s32[10,20]) sort(keys, values), dimensions={1}, is_stable=true, to_apply=compare
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, data_type, opcode));
  RunSupportTestMultipleOutputTiles(std::move(ti),
                                    /*output_tile_sizes=*/{{2, 4}, {2, 4}}, cc);
}

INSTANTIATE_TEST_SUITE_P(SortSuite, SortTest,
                         AllTestCombinationsForOpcodes({HloOpcode::kSort}),
                         SupportTestTypeAndOpcodeAndDeviceToString);

using RecvOpsTest = SupportTestWithTypeAndDeviceParam;

TEST_P(RecvOpsTest, RecvAndRecvDone) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
  ENTRY triton_computation {
    token0 = token[] after-all()
    recv_op = ($0[10,20], u32[], token[]) recv(token0), channel_id=15
    recv_done_op = ($0[10,20], token[]) recv-done(recv_op), channel_id=15
    ROOT result = $0[10,20] get-tuple-element(recv_done_op), index=0
  })";
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti_recv,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kRecv));
  RunSupportTest(std::move(ti_recv), /*output_tile_sizes=*/{1, 1}, cc);

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti_recv_done,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kRecvDone));
  RunSupportTest(std::move(ti_recv_done), /*output_tile_sizes=*/{1, 1}, cc);
}

constexpr std::array kTestedOpsRecv = {HloOpcode::kRecv, HloOpcode::kRecvDone};

INSTANTIATE_TEST_SUITE_P(
    RecvOpsSuite, RecvOpsTest,
    ::testing::Combine(::testing::ValuesIn(AllXlaDataTypes()),
                       ::testing::ValuesIn(AllDevicesToTest())),
    SupportTestTypeAndDeviceToString);

using SendOpsTest = SupportTestWithTypeAndDeviceParam;

TEST_P(SendOpsTest, SendAndSendDone) {
  auto [data_type, cc] = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  data = $0[10] parameter(0)
  token0 = token[] after-all()
  send_op = ($0[10], u32[], token[]) send(data, token0), channel_id=77
  ROOT send_done_op = token[] send-done(send_op), channel_id=77
})";

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti_send,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kSend));
  RunSupportTest(std::move(ti_send), /*output_tile_sizes=*/{}, cc);

  ASSERT_OK_AND_ASSIGN(TestedInstruction ti_send_done,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kSendDone));
  RunSupportTest(std::move(ti_send_done), /*output_tile_sizes=*/{}, cc);
}

constexpr std::array kTestedOpsSend = {HloOpcode::kSend, HloOpcode::kSendDone};

INSTANTIATE_TEST_SUITE_P(
    SendOpsSuite, SendOpsTest,
    ::testing::Combine(::testing::ValuesIn(AllXlaDataTypes()),
                       ::testing::ValuesIn(AllDevicesToTest())),
    SupportTestTypeAndDeviceToString);

class StochasticConvertTest
    : public SupportTest,
      public ::testing::WithParamInterface<
          std::tuple<PrimitiveType, PrimitiveType, se::GpuComputeCapability>> {
};

TEST_P(StochasticConvertTest, StochasticConvert) {
  auto [operand_type, new_element_type, cc] = GetParam();

  PrimitiveType random_type = primitive_util::UnsignedIntegralTypeForBitWidth(
      primitive_util::BitWidth(operand_type));

  ASSERT_NE(random_type, PRIMITIVE_TYPE_INVALID)
      << "Could not determine a valid random_type for operand_type: "
      << PrimitiveType_Name(operand_type);

  const std::string hlo_text = absl::Substitute(
      R"(
ENTRY triton_computation {
  operand = $0[33,68] parameter(0)
  random = $1[33,68] parameter(1)
  ROOT result = $2[33,68] stochastic-convert(operand, random)
})",
      primitive_util::LowercasePrimitiveTypeName(operand_type),
      primitive_util::LowercasePrimitiveTypeName(random_type),
      primitive_util::LowercasePrimitiveTypeName(new_element_type));

  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(hlo_text, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kStochasticConvert));

  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 32}, cc);
}

std::string StochasticConvertTestName(
    const ::testing::TestParamInfo<StochasticConvertTest::ParamType>& info) {
  auto [operand_type, new_element_type, cc] = info.param;
  return absl::StrCat(
      primitive_util::LowercasePrimitiveTypeName(operand_type), "_",
      primitive_util::LowercasePrimitiveTypeName(new_element_type), "_",
      ComputeCapabilityToString(cc));
}

INSTANTIATE_TEST_SUITE_P(
    StochasticConvertTestSuite, StochasticConvertTest,
    ::testing::Combine(
        ::testing::ValuesIn(AllOpSupportedTypes(
            HloOpcode::kStochasticConvert)),     // Operand type.
        ::testing::ValuesIn(AllXlaDataTypes()),  // New element type.
        ::testing::ValuesIn(AllDevicesToTest())),
    StochasticConvertTestName);

class TopKTest
    : public SupportTest,
      public ::testing::WithParamInterface<
          std::tuple<PrimitiveType, se::GpuComputeCapability, bool>> {};

std::string ParamToStringTopK(
    const ::testing::TestParamInfo<TopKTest::ParamType>& info) {
  auto [data_type, cc, largest] = info.param;
  return absl::StrCat(PrimitiveType_Name(data_type), "_",
                      ComputeCapabilityToString(cc), "_",
                      largest ? "largest" : "smallest");
}

TEST_P(TopKTest, TopK) {
  auto [data_type, cc, largest] = GetParam();
  const std::string kHloTestTemplate = absl::Substitute(
      R"(
ENTRY triton_computation {
  operand = $$0[11,33,77] parameter(0)
  ROOT topk_op = ($$0[11,33,10], s32[11,33,10]) topk(operand), k=10, largest=$0
})",
      largest);
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti,
                       ParseTemplateAndGetInstruction(
                           kHloTestTemplate, data_type, HloOpcode::kTopK));
  RunSupportTestMultipleOutputTiles(
      std::move(ti),
      /*output_tile_sizes=*/{{2, 2, 1}, {2, 2, 1}}, cc);
}

INSTANTIATE_TEST_SUITE_P(
    TopKSuite, TopKTest,
    ::testing::Combine(
        ::testing::ValuesIn(AllOpSupportedTypes(HloOpcode::kTopK)),
        ::testing::ValuesIn(AllDevicesToTest()), ::testing::Bool()),
    ParamToStringTopK);

class ConvolutionTestFullParametrization
    : public SupportTest,
      public ::testing::WithParamInterface<
          std::tuple<PrimitiveType, PrecisionConfig::Precision,
                     PrecisionConfig::Precision, se::GpuComputeCapability>> {};

// Test a basic convolution (NHWC layout)
TEST_P(ConvolutionTestFullParametrization, IsTritonSupportedConvNHWC) {
  auto [data_type, input_precision, kernel_precision, cc] = GetParam();
  const std::string kHloTestTemplate = absl::Substitute(
      R"(
ENTRY triton_computation {
  input = $0[1,5,6,2] parameter(0)  // N=1, H=5, W=6, C_in=2
  kernel = $0[3,3,2,3] parameter(1) // H=3, W=3, C_in=2, C_out=3
  ROOT conv = $0[1,5,6,3] convolution(input, kernel),
    window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f,
    operand_precision={$1, $2}
})",
      primitive_util::LowercasePrimitiveTypeName(data_type),
      PrecisionToString(input_precision), PrecisionToString(kernel_precision));
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti, ParseTemplateAndGetInstruction(
                                                 kHloTestTemplate, data_type,
                                                 HloOpcode::kConvolution));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 2, 2, 1}, cc);
}

// Test a convolution with NCHW layout
TEST_P(ConvolutionTestFullParametrization, IsTritonSupportedConvNCHW) {
  auto [data_type, input_precision, kernel_precision, cc] = GetParam();
  const std::string kHloTestTemplate = absl::Substitute(
      R"(
ENTRY triton_computation {
  input = $0[1,2,5,6] parameter(0)  // N=1, C_in=2, H=5, W=6
  kernel = $0[3,2,3,3] parameter(1) // C_out=3, C_in=2, H=3, W=3
  ROOT conv = $0[1,3,5,6] convolution(input, kernel),
    window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01,
    operand_precision={$1, $2}
  })",
      primitive_util::LowercasePrimitiveTypeName(data_type),
      PrecisionToString(input_precision), PrecisionToString(kernel_precision));
  ASSERT_OK_AND_ASSIGN(TestedInstruction ti, ParseTemplateAndGetInstruction(
                                                 kHloTestTemplate, data_type,
                                                 HloOpcode::kConvolution));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 1, 2, 2}, cc);
}

INSTANTIATE_TEST_SUITE_P(
    ConvolutionTestSuiteFull, ConvolutionTestFullParametrization,
    ::testing::Combine(
        ::testing::ValuesIn(AllOpSupportedTypes(HloOpcode::kConvolution)),
        ::testing::ValuesIn(kOperandPrecisions),
        ::testing::ValuesIn(kOperandPrecisions),
        ::testing::ValuesIn(AllDevicesToTest())),
    OperandPrecisionTestName);

using ConvolutionTestCcOnly = SupportTestWithDeviceParam;

// Test a convolution with stride > 1
TEST_P(ConvolutionTestCcOnly, IsTritonSupportedConvStrided) {
  auto cc = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  input = f16[1,5,6,2] parameter(0)  // N=1, H=5, W=6, C_in=2
  kernel = f16[3,3,2,3] parameter(1) // H=3, W=3, C_in=2, C_out=3
  ROOT conv = f16[1,2,2,3] convolution(input, kernel),
    window={size=3x3 stride=2x2}, dim_labels=b01f_01io->b01f
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kConvolution));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 1, 1, 1}, cc);
}

// Test a convolution with kernel dilation > 1
TEST_P(ConvolutionTestCcOnly, IsTritonSupportedConvDilated) {
  auto cc = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  input = f16[1,5,6,2] parameter(0)  // N=1, H=5, W=6, C_in=2
  kernel = f16[3,3,2,3] parameter(1) // H=3, W=3, C_in=2, C_out=3
  ROOT conv = f16[1,1,2,3] convolution(input, kernel),
    window={size=3x3 rhs_dilate=2x2}, dim_labels=b01f_01io->b01f
  })";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kConvolution));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 1, 1, 1}, cc);
}

// Test a depthwise convolution
TEST_P(ConvolutionTestCcOnly, IsTritonSupportedConvDepthwise) {
  auto cc = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  input = f16[1,5,6,2] parameter(0)    // N=1, H=5, W=6, C_in=1
  kernel = f16[3,3,1,2] parameter(1)   // H=3, W=3, C_in=1, C_out=2
  ROOT conv = f16[1,5,6,2] convolution(input, kernel),
    window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f,
    feature_group_count=2
})";

  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kConvolution));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 2, 2, 1}, cc);
}

// Test a convolution with batch_group_count > 1
TEST_P(ConvolutionTestCcOnly, IsTritonSupportedConvBatchGrouped) {
  auto cc = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  input = f16[4,5,6,2] parameter(0)  // N=4, H=5, W=6, C_in=2
  kernel = f16[3,3,2,6] parameter(1) // H=3, W=3, C_in=2, C_out=6
  ROOT conv = f16[2,5,6,6] convolution(input, kernel),
    window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f,
    batch_group_count=2
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kConvolution));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 2, 2, 2}, cc);
}

// Test a convolution with lhs_dilation > 1
TEST_P(ConvolutionTestCcOnly, IsTritonSupportedConvLhsDilation) {
  auto cc = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  input = f16[1,5,6,2] parameter(0)  // N=1, H=5, W=6, C_in=2
  kernel = f16[3,3,2,3] parameter(1) // H=3, W=3, C_in=2, C_out=3
  ROOT conv = f16[1,7,9,3] convolution(input, kernel),
    window={size=3x3 lhs_dilate=2x2}, dim_labels=b01f_01io->b01f
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kConvolution));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 2, 2, 1}, cc);
}

// Test a convolution with asymmetric padding
TEST_P(ConvolutionTestCcOnly, IsTritonSupportedConvAsymmetricPadding) {
  auto cc = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  input = f16[1,5,6,2] parameter(0)  // N=1, H=5, W=6, C_in=2
  kernel = f16[3,3,2,3] parameter(1) // H=3, W=3, C_in=2, C_out=3
  ROOT conv = f16[1,5,7,3] convolution(input, kernel),
    window={size=3x3 pad=1_1x1_2}, dim_labels=b01f_01io->b01f
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kConvolution));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 2, 2, 1}, cc);
}

// Test a general grouped convolution (1 < feature_group_count < Cin)
TEST_P(ConvolutionTestCcOnly, IsTritonSupportedConvGeneralGrouped) {
  auto cc = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  input = f16[1,5,6,4] parameter(0)  // N=1, H=5, W=6, C_in=4
  kernel = f16[3,3,2,6] parameter(1) // H=3, W=3, C_in_per_group=2, C_out_total=6
  ROOT conv = f16[1,5,6,6] convolution(input, kernel),
    window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f,
    feature_group_count=2
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kConvolution));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 2, 2, 2}, cc);
}

// Test a convolution where kernel spatial dims are larger than input spatial
// dims, requiring padding.
TEST_P(ConvolutionTestCcOnly,
       IsTritonSupportedConvKernelLargerThanInputPadded) {
  auto cc = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  input = f16[1,2,2,2] parameter(0)  // N=1, H=2, W=2, C_in=2
  kernel = f16[3,3,2,3] parameter(1) // H=3, W=3, C_in=2, C_out=3
  ROOT conv = f16[1,2,2,3] convolution(input, kernel),
    window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kConvolution));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 1, 1, 1}, cc);
}

TEST_P(ConvolutionTestCcOnly, IsTritonSupportedConvDifferentWindowPadding) {
  auto cc = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  input = f16[1,5,6,2] parameter(0)  // N=1, H=5, W=6, C_in=2
  kernel = f16[3,3,2,3] parameter(1) // H=3, W=3, C_in=2, C_out=3
  ROOT conv = f16[1,5,6,3] convolution(input, kernel),
    window={size=3x3 pad=2_0x0_2}, dim_labels=b01f_01io->b01f
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kConvolution));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 2, 2, 1}, cc);
}

TEST_P(ConvolutionTestCcOnly, IsTritonSupportedConvDifferentWindowSize) {
  auto cc = GetParam();
  const std::string kHloTestTemplate = R"(
ENTRY triton_computation {
  input = f16[1,5,6,2] parameter(0)  // N=1, H=5, W=6, C_in=2
  kernel = f16[2,2,2,3] parameter(1) // H=2, W=2, C_in=2, C_out=3
  ROOT conv = f16[1,5,6,3] convolution(input, kernel),
    window={size=2x2 pad=1_0x0_1}, dim_labels=b01f_01io->b01f
})";
  ASSERT_OK_AND_ASSIGN(
      TestedInstruction ti,
      ParseTemplateAndGetInstruction(kHloTestTemplate, PRIMITIVE_TYPE_INVALID,
                                     HloOpcode::kConvolution));
  RunSupportTest(std::move(ti), /*output_tile_sizes=*/{1, 2, 2, 1}, cc);
}

INSTANTIATE_TEST_SUITE_P(ConvolutionTestSuiteCcOnly, ConvolutionTestCcOnly,
                         ::testing::ValuesIn(AllDevicesToTest()),
                         SupportTestDeviceToString);

// This denotes opcodes that are explicitly not supported by the generic Triton
// emitter, and have also not been tested at all in the support test. If you
// are adding a new opcode that can't be easily added to other parametrized
// tests (e.g. adding tests to unary elementwise ops should be simple enough
// that adding them here is probably not necessary), add it here to ensure that
// the support test invariants are preserved.
constexpr std::array kUnsupportedOps = {
    // clang-format off
    // go/keep-sorted start
    HloOpcode::kDotGeneral,
    HloOpcode::kDynamicReshape,
    HloOpcode::kExp2,
    HloOpcode::kGather,
    HloOpcode::kLog2,
    HloOpcode::kMulhi,
    HloOpcode::kRaggedDot,
    HloOpcode::kReduceWindow,
    HloOpcode::kScatter,
    HloOpcode::kSelectAndScatter,
    HloOpcode::kSetDimensionSize,
    HloOpcode::kShuffle,
    // go/keep-sorted end
    // clang-format on
};

// This function returns the set of opcodes that have explicit corresponding
// tests in this file. *DO NOT* add opcodes here unless you're also adding
// sufficiently exhaustive tests for them.
//
// Also prefer to create `kTestedOps*` constants capturing each opcode group,
// in order to help ascertain that opcodes are not mistakenly added here and
// left untested.
absl::flat_hash_set<HloOpcode> AllTestedOpcodes() {
  absl::flat_hash_set<HloOpcode> ret;
  ret.insert(kTestedOpsBitcastReshape.begin(), kTestedOpsBitcastReshape.end());
  ret.insert(kTestedOpsUnaryElementwise.begin(),
             kTestedOpsUnaryElementwise.end());
  ret.insert(kTestedOpsConvert.begin(), kTestedOpsConvert.end());
  ret.insert(kTestedOpsBinaryElementwise.begin(),
             kTestedOpsBinaryElementwise.end());
  ret.insert(kTestedOpsTernaryElementwise.begin(),
             kTestedOpsTernaryElementwise.end());
  ret.insert(kTestedOpsReduction.begin(), kTestedOpsReduction.end());
  ret.insert(kTestedOpsScan.begin(), kTestedOpsScan.end());
  ret.insert(kTestedOpsSlice.begin(), kTestedOpsSlice.end());
  ret.insert(kTestedOpsConcatenate.begin(), kTestedOpsConcatenate.end());
  ret.insert(kTestedOpsDynamicSlice.begin(), kTestedOpsDynamicSlice.end());
  ret.insert(kTestedOpsDynamicUpdateSlice.begin(),
             kTestedOpsDynamicUpdateSlice.end());
  ret.insert(kTestedOpsTranspose.begin(), kTestedOpsTranspose.end());
  ret.insert(kTestedOpsCollectives.begin(), kTestedOpsCollectives.end());
  ret.insert(kTestedOpsBroadcast.begin(), kTestedOpsBroadcast.end());
  ret.insert(kTestedOpsParameter.begin(), kTestedOpsParameter.end());
  ret.insert(kTestedOpsConstant.begin(), kTestedOpsConstant.end());
  ret.insert(kTestedOpsIota.begin(), kTestedOpsIota.end());
  ret.insert(kTestedOpsPad.begin(), kTestedOpsPad.end());
  ret.insert(kTestedOpsRng.begin(), kTestedOpsRng.end());
  ret.insert(kTestedOpsCopy.begin(), kTestedOpsCopy.end());
  ret.insert(kTestedOpsRecv.begin(), kTestedOpsRecv.end());
  ret.insert(kTestedOpsSend.begin(), kTestedOpsSend.end());

  // go/keep-sorted start
  ret.emplace(HloOpcode::kAddDependency);
  ret.emplace(HloOpcode::kAfterAll);
  ret.emplace(HloOpcode::kBatchNormGrad);
  ret.emplace(HloOpcode::kBatchNormInference);
  ret.emplace(HloOpcode::kBatchNormTraining);
  ret.emplace(HloOpcode::kBitcastConvert);
  ret.emplace(HloOpcode::kCall);
  ret.emplace(HloOpcode::kCholesky);
  ret.emplace(HloOpcode::kComplex);
  ret.emplace(HloOpcode::kConditional);
  ret.emplace(HloOpcode::kConvolution);
  ret.emplace(HloOpcode::kCustomCall);
  ret.emplace(HloOpcode::kDot);
  ret.emplace(HloOpcode::kFft);
  ret.emplace(HloOpcode::kFusion);
  ret.emplace(HloOpcode::kGetDimensionSize);
  ret.emplace(HloOpcode::kGetTupleElement);
  ret.emplace(HloOpcode::kInfeed);
  ret.emplace(HloOpcode::kMap);
  ret.emplace(HloOpcode::kOutfeed);
  ret.emplace(HloOpcode::kReverse);
  ret.emplace(HloOpcode::kRngBitGenerator);
  ret.emplace(HloOpcode::kRngGetAndUpdateState);
  ret.emplace(HloOpcode::kScaledDot);
  ret.emplace(HloOpcode::kSort);
  ret.emplace(HloOpcode::kStochasticConvert);
  ret.emplace(HloOpcode::kTopK);
  ret.emplace(HloOpcode::kTriangularSolve);
  ret.emplace(HloOpcode::kTuple);
  ret.emplace(HloOpcode::kWhile);
  // go/keep-sorted end
  ret.insert(kUnsupportedOps.begin(), kUnsupportedOps.end());

  return ret;
}

TEST(OpCoverage, UnsupportedOpcodes) {
  for (HloOpcode opcode : kUnsupportedOps) {
    EXPECT_TRUE(internal::IsTritonUnsupportedOpcode(opcode))
        << "Opcode `" << HloOpcodeString(opcode)
        << "` is not expected to be supported.";
  }
}

TEST(OpCoverage, AllOpcodesAreTested) {
  absl::flat_hash_set<HloOpcode> tested_opcodes = AllTestedOpcodes();
  for (int opcode_index = 0; opcode_index < HloOpcodeCount(); ++opcode_index) {
    auto opcode = static_cast<HloOpcode>(opcode_index);
    EXPECT_TRUE(tested_opcodes.contains(opcode))
        << "Opcode `" << HloOpcodeString(opcode) << "` is not tested.";
  }
}

}  // namespace
}  // namespace gpu
}  // namespace xla
