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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/array.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/runtime/all_reduce.h"
#include "xla/backends/gpu/tests/collective_ops_e2e_test_base.h"
#include "xla/core/collectives/reduction_kind.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/gpu/all_reduce_kernel.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/testing/temporary_directory.h"
#include "xla/types.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::xla::se::gpu::AllReduceStrategy;

std::string GetAsyncTestName(bool is_async) {
  return is_async ? "async" : "sync";
}

void VerifyAllReduceType(const HloModule* module, PrimitiveType expected_type) {
  bool found = false;
  for (auto* comp : module->computations()) {
    for (auto* instr : comp->instructions()) {
      if (instr->opcode() == HloOpcode::kAllReduce ||
          instr->opcode() == HloOpcode::kAllReduceStart) {
        PrimitiveType actual_type = instr->operand(0)->shape().element_type();
        ASSERT_EQ(actual_type, expected_type)
            << "Expected AllReduce type " << PrimitiveType_Name(expected_type)
            << " but got " << PrimitiveType_Name(actual_type);
        found = true;
      }
    }
  }
  ASSERT_TRUE(found) << "No AllReduce found in module";
}

class AllReduceTestNoParams : public CollectiveOpsWithFlagsBase {
 public:
  explicit AllReduceTestNoParams(bool is_async = false)
      : CollectiveOpsWithFlagsBase(
            /*enable_async=*/is_async,
            /*enable_p2p_memcpy=*/false,
            /*enable_symmetric_buffer=*/false,
            /*memory_size=*/32 * kMB,
            /*collectives_memory_size=*/0) {}

  void SetUp() override {
    CollectiveOpsE2ETestBase::SetUp();
    // Check for Triton support: Ampere+ for CUDA, any supported GPU for ROCm
    if (Capability().IsCuda() && !IsAmpereAndHigher()) {
      GTEST_SKIP() << "Test requires Ampere or newer architecture for CUDA "
                      "since it's using triton.";
    }
  }

  // Receives a required device count and asserts or skips the test if the
  // device count is less than the required device count.
  //
  // Tap presubmits have only 2 GPUs available. This is the minimum required
  // device count below which we fail the test.
  // If the required device count is more than 2 and not enough devices are
  // available, the test is marked as skipped when running on TAP.
  //
  // Returns false if the test should be skipped or has failed. Otherwise,
  // returns true.
  bool CheckDeviceCount(int32_t required_device_count) {
    [&]() -> void {
      const int32_t current_device_count = device_count();
      if (current_device_count < required_device_count) {
        ASSERT_GE(current_device_count, 2)
            << "Test requires at least 2 devices but only "
            << current_device_count << " available";
        if (current_device_count < required_device_count) {
          GTEST_SKIP() << "Test requires at least " << required_device_count
                       << " devices but only " << current_device_count
                       << " available.";
        }
      }
    }();
    return !IsSkipped() && !HasFatalFailure();
  }
};

struct AllReduceTestParams {
  // If true uses the async stream for the collective.
  bool is_async;
  // If true, uses the XLA generated kernel for all-reduce.
  // If false, uses the NCCL kernel.
  bool use_all_reduce_one_shot_kernel;
  // The strategy to use for the all-reduce.
  // The strategy determines the size of the supported inputs.
  se::gpu::AllReduceStrategy strategy;

  // Returns the range of supported element sizes for the given element type and
  // strategy.
  std::pair<int64_t, int64_t> RangeElements(PrimitiveType element_type) const {
    const bool is_two_shot = strategy == AllReduceStrategy::kTwoShot;
    int64_t min_supported_size = is_two_shot
                                     ? gpu::GetMaxSupportedAllReduceSizeBytes(
                                           AllReduceStrategy::kOneShot)
                                     : 0;
    int64_t element_size = ShapeUtil::ByteSizeOfPrimitiveType(element_type);
    const int64_t max_world_size = 8;
    int64_t min_elements = min_supported_size / element_size;
    int64_t max_elements = gpu::GetMaxSupportedAllReduceSizeBytes(strategy) /
                           max_world_size / element_size;
    return {min_elements, max_elements};
  }

  // Returns the shape for the given element type and rank.
  // The size of each dimension is determined by the range of supported element
  // sizes for the given element type and all-reduce strategy.
  // The returned shape is of the given rank.
  std::vector<int64_t> GetShape(PrimitiveType element_type,
                                int32_t rank = 1) const {
    auto [min_elements, max_elements] = RangeElements(element_type);
    // Arbitrary choice of midpoint elements.
    int64_t total = max_elements - (max_elements - min_elements) / 2;
    if (rank <= 1) {
      return {total};
    }
    std::vector<int64_t> dims;
    for (int32_t i = 0; i < rank - 1; ++i) {
      dims.push_back(rank);
      total /= rank;
    }
    dims.push_back(total);
    return dims;
  }

  static std::vector<AllReduceTestParams> Generate() {
    std::vector<AllReduceTestParams> params;
    for (bool is_async : {true, false}) {
      for (bool use_all_reduce_one_shot_kernel : {true, false}) {
        for (auto strategy :
             {AllReduceStrategy::kOneShot, AllReduceStrategy::kTwoShot}) {
          params.push_back(
              {is_async, use_all_reduce_one_shot_kernel, strategy});
        }
      }
    }
    return params;
  }

  // Convert to string for test naming.
  // NB: This method is used by GTest to generate test names.
  // Without this method, it will generate a byte string which is hard to read.
  // Adding [[maybe_unused]] suppresses the clang unused function warning.
  [[maybe_unused]] friend void PrintTo(const AllReduceTestParams& params,
                                       std::ostream* os) {
    *os << "{ .is_async=" << params.is_async
        << ", .use_all_reduce_one_shot_kernel="
        << params.use_all_reduce_one_shot_kernel
        << ", .strategy=" << absl::StrFormat("%v", params.strategy) << " }";
  }
};

/// Constexpr backport of absl::c_linear_search so that it works with array
/// types.
template <typename ContainerT>
constexpr bool LinearSearch(const ContainerT& supported_types,
                            PrimitiveType element_type) {
  for (const PrimitiveType supported_type : supported_types) {
    if (element_type == supported_type) {
      return true;
    }
  }
  return false;
}

constexpr bool IsFloatingPoint(PrimitiveType element_type) {
  return LinearSearch(gpu::kSupportedFloatingPointTypes, element_type);
}

constexpr bool IsIntegral(PrimitiveType element_type) {
  return LinearSearch(gpu::kSupportedIntegralTypes, element_type);
}

constexpr bool IsNumeric(PrimitiveType element_type) {
  return IsFloatingPoint(element_type) || IsIntegral(element_type);
}

constexpr bool IsPredicate(PrimitiveType element_type) {
  return LinearSearch(gpu::kSupportedPredicateTypes, element_type);
}

struct AllReduceTypesTestParams : public AllReduceTestParams {
  // The element type of the all-reduce.
  PrimitiveType element_type;
  // The opcode of the all-reduce.
  HloOpcode hlo_opcode;

  ReductionKind GetReductionKind() const {
    const std::optional<ReductionKind> reduction_kind =
        OpcodeToReductionKind(hlo_opcode, element_type);
    // Shouldn't happen because we only generate supported combinations.
    CHECK(reduction_kind.has_value())
        << "Unsupported reduction kind for element type: "
        << absl::StrFormat(
               "PrimitiveType: %s, HloOpcode: (%s)",
               primitive_util::LowercasePrimitiveTypeName(element_type),
               HloOpcodeString(hlo_opcode));
    return reduction_kind.value();
  }

  static std::vector<AllReduceTypesTestParams> Generate() {
    std::vector<AllReduceTypesTestParams> params;
    for (auto& all_reduce_test_params : AllReduceTestParams::Generate()) {
      for (const PrimitiveType element_type : gpu::SupportedTypes()) {
        for (const HloOpcode hlo_opcode :
             gpu::SupportedReductionOps(element_type)) {
          const std::optional<ReductionKind> reduction_kind =
              OpcodeToReductionKind(hlo_opcode, element_type);
          CHECK(reduction_kind.has_value());
          params.push_back({all_reduce_test_params, element_type, hlo_opcode});
        }
      }
    }
    return params;
  }
};

template <typename T>
std::optional<T> Evaluate(const T a, const T b, HloOpcode hlo_opcode) {
  constexpr PrimitiveType primitive_type =
      primitive_util::NativeToPrimitiveType<T>();
  if constexpr (IsNumeric(primitive_type)) {
    switch (hlo_opcode) {
      case HloOpcode::kAdd:
        return a + b;
      case HloOpcode::kMultiply:
        return a * b;
      case HloOpcode::kMaximum:
        return std::max(a, b);
      case HloOpcode::kMinimum:
        return std::min(a, b);
      default:
        break;
    }
  } else if constexpr (IsPredicate(primitive_type)) {
    switch (hlo_opcode) {
      case HloOpcode::kOr:
        return a | b;
      case HloOpcode::kAnd:
        return a & b;
      default:
        break;
    }
  }
  return std::nullopt;
}

struct InputsOutputs {
  std::vector<Literal> inputs;
  std::vector<Literal> expected_outputs;

  [[nodiscard]] std::vector<std::vector<Literal*>> InputLiteralPtrs() {
    std::vector<std::vector<Literal*>> result;
    for (auto& input : inputs) {
      result.push_back(std::vector<Literal*>{&input});
    }
    return result;
  }
};

template <typename T>
static void FillRandom(Array<T>& array, int64_t seed) {
  constexpr PrimitiveType primitive_type =
      primitive_util::NativeToPrimitiveType<T>();
  if constexpr (IsFloatingPoint(primitive_type)) {
    array.FillRandom(T{1.0}, T{10.0}, seed);
  } else if constexpr (IsPredicate(primitive_type)) {
    array.FillRandomBool(seed);
  } else if constexpr (IsIntegral(primitive_type)) {
    array.FillRandomUniform(0, 100, seed);
  } else {
    GTEST_FAIL() << "Unsupported element type: "
                 << absl::StrFormat("%v",
                                    primitive_util::NativeToPrimitiveType<T>());
  }
}

template <PrimitiveType kElementType>
static absl::StatusOr<InputsOutputs> BuildTestInputsOutputs(
    HloOpcode hlo_opcode, const HloModule& module, int64_t num_replicas,
    int64_t num_iterations) {
  using ElementType = primitive_util::NativeTypeOf<kElementType>;

  std::vector<Array<ElementType>> inputs;
  std::vector<Literal> input_literals;
  const HloInstruction* const hlo_instr =
      HloHardwareIndependentTestBase::FindInstruction(&module,
                                                      HloOpcode::kAllReduce);
  if (hlo_instr == nullptr) {
    return absl::InvalidArgumentError(
        "Instruction 'all-reduce' not found in module.");
  }
  const HloAllReduceInstruction* instr =
      Cast<HloAllReduceInstruction>(hlo_instr);
  const Shape& shape = module.entry_computation()->root_instruction()->shape();
  for (int i = 0; i < num_replicas; ++i) {
    auto& input = inputs.emplace_back(Array<ElementType>(shape.dimensions()));
    FillRandom<ElementType>(input, i);
    input_literals.push_back(
        LiteralUtil::CreateFromArrayWithLayout(input, shape.layout()));
  }
  std::vector<Literal> expected_output_literals;

  const std::vector<ReplicaGroup>& replica_groups =
      instr->device_list()->replica_groups();
  // Map each device to set of replica groups it belongs to.
  std::vector<std::vector<int64_t>> device_to_groups(num_replicas);
  for (const auto& replica_group : replica_groups) {
    const auto& replica_ids = replica_group.replica_ids();
    for (int64_t replica : replica_ids) {
      CHECK_EQ(device_to_groups[replica].size(), 0);
      device_to_groups[replica].assign(replica_ids.begin(), replica_ids.end());
    }
  }
  const ReductionKind reduction_kind =
      OpcodeToReductionKind(hlo_opcode, kElementType).value();
  const ElementType identity =
      GetReductionIdentity(reduction_kind, kElementType)
          .value()
          .Get<ElementType>({});
  std::vector<Array<ElementType>> expected_outputs(
      num_replicas, Array<ElementType>(shape.dimensions(), identity));

  for (int i = 0; i < num_replicas; ++i) {
    expected_outputs[i].Each(
        [&](absl::Span<const int64_t> indices, ElementType* val) {
          constexpr PrimitiveType primitive_type =
              primitive_util::NativeToPrimitiveType<ElementType>();
          for (const int64_t replica : device_to_groups[i]) {
            auto result = Evaluate(*val, inputs[replica](indices), hlo_opcode);
            if (!result.has_value()) {
              GTEST_FAIL() << "Unsupported reduction kind for element type: "
                           << absl::StrFormat("%v : %v", primitive_type,
                                              hlo_opcode);
            }
            *val = result.value();
          }
          if constexpr (IsNumeric(primitive_type)) {
            if (hlo_opcode == HloOpcode::kAdd) {
              // Each iteration after the first,the output is doubled.
              *val *= static_cast<ElementType>(
                  std::pow(device_to_groups[i].size(), num_iterations - 1));
            } else if (num_iterations > 1) {
              GTEST_FAIL()
                  << "Iterations > 1 not supported for non-add reductions.";
            }
          }
        });
  }
  for (auto& expected_output : expected_outputs) {
    expected_output_literals.push_back(LiteralUtil::CreateFromArrayWithLayout(
        expected_output, shape.layout()));
  }
  return InputsOutputs{std::move(input_literals),
                       std::move(expected_output_literals)};
}

absl::StatusOr<InputsOutputs> BuildTestInputsOutputs(PrimitiveType element_type,
                                                     HloOpcode hlo_opcode,
                                                     const HloModule& module,
                                                     int64_t num_replicas,
                                                     int64_t num_iterations) {
  const auto dispatch = [&](auto type) {
    return BuildTestInputsOutputs<type>(hlo_opcode, module, num_replicas,
                                        num_iterations);
  };
  return primitive_util::ArrayTypeSwitch(dispatch, element_type);
}

class AllReduceTest
    : public AllReduceTestNoParams,
      public ::testing::WithParamInterface<AllReduceTestParams> {
 public:
  AllReduceTest() : AllReduceTestNoParams(/*is_async=*/GetParam().is_async) {}

 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions opts = CollectiveOpsWithFlagsBase::GetDebugOptionsForTest();
    opts.clear_xla_gpu_experimental_use_collective_kernels();
    if (GetParam().use_all_reduce_one_shot_kernel) {
      opts.add_xla_gpu_experimental_use_collective_kernels(
          DebugOptions::COLLECTIVE_KERNEL_ALL_REDUCE);
    }
    return opts;
  }
};

class AllReduceTypesTest
    : public AllReduceTestNoParams,
      public ::testing::WithParamInterface<AllReduceTypesTestParams> {
 public:
  AllReduceTypesTest()
      : AllReduceTestNoParams(/*is_async=*/GetParam().is_async) {}

 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions opts = CollectiveOpsWithFlagsBase::GetDebugOptionsForTest();
    opts.clear_xla_gpu_experimental_use_collective_kernels();
    if (GetParam().use_all_reduce_one_shot_kernel) {
      opts.add_xla_gpu_experimental_use_collective_kernels(
          DebugOptions::COLLECTIVE_KERNEL_ALL_REDUCE);
    }
    return opts;
  }
};

struct LayoutAwareTestParams {
  PrimitiveType element_type;
  std::vector<int64_t> shape;
  std::vector<int64_t> layout;
  HloOpcode hlo_opcode;

  static std::vector<LayoutAwareTestParams> Generate() {
    std::vector<LayoutAwareTestParams> params = {
        {S32, {1024, 8}, {0, 1}, HloOpcode::kMaximum},
        {BF16, {16, 24, 1024}, {2, 1, 0}, HloOpcode::kAdd},
        {F32, {1, 16, 1024}, {2, 1, 0}, HloOpcode::kMaximum},
        {F32, {1, 16, 1024}, {2, 0, 1}, HloOpcode::kAdd},
        {F32, {5, 3}, {1, 0}, HloOpcode::kAdd},
        {F32, {5, 3}, {0, 1}, HloOpcode::kAdd},
        {F32, {5, 768, 32, 3}, {3, 0, 2, 1}, HloOpcode::kAdd},
        {S32, {}, {}, HloOpcode::kAdd},          // Wild scalar case.
        {BF16, {131101}, {0}, HloOpcode::kAdd},  // 2shot prime size case
    };
    return params;
  }

  [[maybe_unused]] friend void PrintTo(const LayoutAwareTestParams& params,
                                       std::ostream* os) {
    *os << "{ .element_type=" << absl::StrFormat("%v", params.element_type)
        << ", .shape=" << absl::StrJoin(params.shape, ",")
        << ", .layout=" << absl::StrJoin(params.layout, ",")
        << ", .opcode=" << absl::StrFormat("%v", params.hlo_opcode) << " }";
  }
};

class AllReduceLayoutAwareTest
    : public AllReduceTestNoParams,
      public ::testing::WithParamInterface<LayoutAwareTestParams> {
 public:
  AllReduceLayoutAwareTest() : AllReduceTestNoParams(/*is_async=*/true) {}

 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions opts = CollectiveOpsWithFlagsBase::GetDebugOptionsForTest();
    opts.clear_xla_gpu_experimental_use_collective_kernels();
    opts.add_xla_gpu_experimental_use_collective_kernels(
        DebugOptions::COLLECTIVE_KERNEL_ALL_REDUCE);
    return opts;
  }
};

// Async all-reduce test with XLA's Triton all-reduce kernel enabled.
class AllReduceCollectiveKernelTest : public AllReduceTestNoParams {
 public:
  AllReduceCollectiveKernelTest() : AllReduceTestNoParams(/*is_async=*/true) {}

 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions opts = CollectiveOpsWithFlagsBase::GetDebugOptionsForTest();
    opts.clear_xla_gpu_experimental_use_collective_kernels();
    opts.add_xla_gpu_experimental_use_collective_kernels(
        DebugOptions::COLLECTIVE_KERNEL_ALL_REDUCE);
    return opts;
  }

  // Verifies that every all-reduce in `optimized_module` uses XLA's one-shot
  // all-reduce kernel.
  void VerifyOneShotAllReduce(const HloModule* optimized_module) {
    ASSERT_NE(optimized_module, nullptr);
    bool found_all_reduce = false;
    for (const HloComputation* comp : optimized_module->computations()) {
      for (const HloInstruction* instr : comp->instructions()) {
        if (instr->opcode() != HloOpcode::kAllReduce &&
            instr->opcode() != HloOpcode::kAllReduceStart) {
          continue;
        }
        found_all_reduce = true;
        ASSERT_OK_AND_ASSIGN(gpu::GpuBackendConfig gpu_config,
                             instr->backend_config<gpu::GpuBackendConfig>());
        EXPECT_EQ(gpu_config.collective_backend_config().kernel_strategy(),
                  gpu::CollectiveBackendConfig::KERNEL_STRATEGY_TRITON_ONE_SHOT)
            << "Expected AllReduce instruction " << instr->name()
            << " to use KERNEL_STRATEGY_TRITON_ONE_SHOT, but got: "
            << gpu::CollectiveBackendConfig::CollectiveKernelStrategy_Name(
                   gpu_config.collective_backend_config().kernel_strategy());
      }
    }
    EXPECT_TRUE(found_all_reduce)
        << "Expected to find an AllReduce instruction in optimized HLO.";
  }
};

INSTANTIATE_TEST_SUITE_P(
    AllReduceTest, AllReduceTest,
    ::testing::ValuesIn(AllReduceTestParams::Generate()),
    [](const ::testing::TestParamInfo<AllReduceTestParams>& info) {
      return absl::StrCat(
          GetAsyncTestName(info.param.is_async), "_",
          info.param.use_all_reduce_one_shot_kernel ? "xla" : "nccl", "_",
          info.param.strategy);
    });

INSTANTIATE_TEST_SUITE_P(
    AllReduceTypesTest, AllReduceTypesTest,
    ::testing::ValuesIn(AllReduceTypesTestParams::Generate()),
    [](const ::testing::TestParamInfo<AllReduceTypesTestParams>& info) {
      return absl::StrCat(
          GetAsyncTestName(info.param.is_async) + "_",
          primitive_util::LowercasePrimitiveTypeName(info.param.element_type),
          "_", HloOpcodeString(info.param.hlo_opcode), "_",
          info.param.use_all_reduce_one_shot_kernel ? "xla" : "nccl", "_",
          info.param.strategy);
    });

INSTANTIATE_TEST_SUITE_P(
    AllReduceLayoutAwareTest, AllReduceLayoutAwareTest,
    ::testing::ValuesIn(LayoutAwareTestParams::Generate()),
    [](const ::testing::TestParamInfo<LayoutAwareTestParams>& info) {
      return absl::StrCat(
          primitive_util::LowercasePrimitiveTypeName(info.param.element_type),
          "_", HloOpcodeString(info.param.hlo_opcode), "_",
          absl::StrJoin(info.param.shape, "_"), "_",
          absl::StrJoin(info.param.layout, "_"));
    });

TEST_P(AllReduceTypesTest, SupportedTypes2GPUs) {
  constexpr absl::string_view kModuleStr = R"(
  HloModule test

   apply_op {
     x = %1$s[] parameter(0)
     y = %1$s[] parameter(1)
     ROOT apply_op = %1$s[] %3$s(x, y)
   }

   ENTRY test_computation {
     param_0 = %1$s[%2$s] parameter(0)
     ROOT all-reduce = %1$s[%2$s] all-reduce(param_0), to_apply=apply_op,
     replica_groups={{0,1}}
   }
   )";
  constexpr int64_t kNumReplicas = 2;
  if (!CheckDeviceCount(kNumReplicas)) {
    return;
  }

  const PrimitiveType element_type = GetParam().element_type;
  const ReductionKind reduction_kind = GetParam().GetReductionKind();
  const std::vector<int64_t> shape = GetParam().GetShape(element_type);
  const HloOpcode opcode = ReductionKindToOpcode(reduction_kind, element_type);
  const std::string module_str = absl::StrFormat(
      kModuleStr, primitive_util::LowercasePrimitiveTypeName(element_type),
      absl::StrJoin(shape, ","), HloOpcodeString(opcode));
  SCOPED_TRACE(::testing::Message() << "module_str: " << module_str);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_str, kNumReplicas));
  ASSERT_OK_AND_ASSIGN(
      InputsOutputs test_io,
      (BuildTestInputsOutputs(element_type, opcode, *module, kNumReplicas,
                              /*num_iterations=*/1)));
  ASSERT_OK_AND_ASSIGN(
      ExecutionResult execution_result,
      ExecuteReplicated(std::move(module),
                        /*arguments=*/test_io.InputLiteralPtrs()));
  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  for (int i = 0; i < kNumReplicas; ++i) {
    ASSERT_TRUE(LiteralTestUtil::Equal(test_io.expected_outputs[i], results[i]))
        << "ExpectedOutput != Result at rank " << i;
  }
}

TEST_P(AllReduceLayoutAwareTest, AllReduceLayoutAwareTest) {
  const PrimitiveType element_type = GetParam().element_type;
  const std::vector<int64_t> shape = GetParam().shape;
  const std::vector<int64_t> layout = GetParam().layout;
  const HloOpcode opcode = GetParam().hlo_opcode;
  constexpr absl::string_view kModuleStr = R"(
  HloModule test
   apply_op {
     x = %1$s[] parameter(0)
     y = %1$s[] parameter(1)
     ROOT apply_op = %1$s[] %4$s(x, y)
   }
   ENTRY test_computation {
     param_0 = %1$s[%2$s]%3$s parameter(0)
     ROOT all-reduce = %1$s[%2$s]%3$s all-reduce(param_0), to_apply=apply_op,
         replica_groups={{0, 1}}
   }
  )";
  constexpr int64_t kNumReplicas = 2;
  std::string layout_str =
      layout.empty() ? "" : absl::StrFormat("{%s}", absl::StrJoin(layout, ","));
  const std::string module_str = absl::StrFormat(
      kModuleStr, primitive_util::LowercasePrimitiveTypeName(element_type),
      absl::StrJoin(shape, ","), layout_str, HloOpcodeString(opcode));
  SCOPED_TRACE(::testing::Message() << "module_str: " << module_str);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_str, kNumReplicas));
  ASSERT_OK_AND_ASSIGN(
      InputsOutputs test_io,
      (BuildTestInputsOutputs(element_type, opcode, *module, kNumReplicas,
                              /*num_iterations=*/1)));
  ASSERT_OK_AND_ASSIGN(
      ExecutionResult execution_result,
      ExecuteReplicated(std::move(module),
                        /*arguments=*/test_io.InputLiteralPtrs()));
  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  for (int i = 0; i < kNumReplicas; ++i) {
    ASSERT_TRUE(LiteralTestUtil::Equal(test_io.expected_outputs[i], results[i]))
        << "ExpectedOutput != Result at rank " << i;
  }
}

TEST_P(AllReduceTest, F32_8GPUs_AllReplicasOneGroup) {
  constexpr absl::string_view kModuleStr = R"(
  HloModule test

  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY test_computation {
    param_0 = f32[%1$s] parameter(0)
    ROOT all-reduce = f32[%1$s] all-reduce(param_0), to_apply=apply_op,
      replica_groups={{0,1,2,3,4,5,6,7}}
  }
  )";

  constexpr int64_t kNumReplicas = 8;
  if (!CheckDeviceCount(kNumReplicas)) {
    return;
  }

  const std::vector<int64_t> shape = GetParam().GetShape(PrimitiveType::F32);
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(
                       absl::StrFormat(kModuleStr, absl::StrJoin(shape, ",")),
                       kNumReplicas));
  ASSERT_OK_AND_ASSIGN(
      InputsOutputs test_io,
      (BuildTestInputsOutputs<PrimitiveType::F32>(
          HloOpcode::kAdd, *module, kNumReplicas, /*num_iterations=*/1)));

  ASSERT_OK_AND_ASSIGN(
      ExecutionResult execution_result,
      ExecuteReplicated(std::move(module),
                        /*arguments=*/test_io.InputLiteralPtrs()));
  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  for (int i = 0; i < kNumReplicas; ++i) {
    // NB: nccl accumulation order can be different from expected calculations
    // leading to differences in the results (floating point imprecision).
    ASSERT_TRUE(LiteralTestUtil::Near(test_io.expected_outputs[i], results[i],
                                      ErrorSpec{1e-4}))
        << "ExpectedOutput != Result at index " << i;
  }
}

TEST_P(AllReduceTest, F32_8GPUs_2ReplicasPerGroup) {
  const std::vector<int64_t> shape = GetParam().GetShape(PrimitiveType::F32);
  constexpr int64_t kNumIterations = 3;
  const auto kModuleStr = absl::StrFormat(
      R"(
  HloModule test

  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  while_condition {
    limit = s32[] constant(%1$d)
    params = (s32[], f32[%2$s]{0}) parameter(0)
    loop_counter = get-tuple-element(params), index=0
    ROOT result = pred[] compare(loop_counter, limit), direction=LT
  }

  while_body {
    params = (s32[], f32[%2$s]{0}) parameter(0)
    loop_counter = get-tuple-element(params), index=0
    tensor = get-tuple-element(params), index=1
    out0 = f32[%2$s] all-reduce(tensor), to_apply=apply_op,
      replica_groups={{0,4},{1,5},{2,6},{3,7}}
    new_loop_counter = s32[] add(loop_counter, s32[] constant(1))
    ROOT result = (s32[], f32[%2$s]{0}) tuple(new_loop_counter, out0)
  }

  ENTRY test_computation {
    param_0 = f32[%2$s] parameter(0)
    while_init = (s32[], f32[%2$s]{0}) tuple(s32[] constant(0), param_0)
    while_result = (s32[], f32[%2$s]{0})
      while(while_init), condition=while_condition, body=while_body
    ROOT result = get-tuple-element(while_result), index=1
  }
  )",
      kNumIterations, absl::StrJoin(shape, ","));

  constexpr int64_t kNumReplicas = 8;
  if (!CheckDeviceCount(kNumReplicas)) {
    return;
  }

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(
      InputsOutputs test_io,
      (BuildTestInputsOutputs<PrimitiveType::F32>(
          HloOpcode::kAdd, *module, kNumReplicas, kNumIterations)));

  ASSERT_OK_AND_ASSIGN(
      ExecutionResult execution_result,
      ExecuteReplicated(std::move(module),
                        /*arguments=*/test_io.InputLiteralPtrs()));
  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  for (int i = 0; i < kNumReplicas; ++i) {
    ASSERT_TRUE(LiteralTestUtil::Equal(test_io.expected_outputs[i], results[i]))
        << "ExpectedOutput != Result at index " << i;
  }
}

TEST_P(AllReduceTest, F32TwoD4GPUs) {
  constexpr absl::string_view kModuleStr = R"(
  HloModule test

  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY test_computation {
    param_0 = f32[%1$s] parameter(0)
    ROOT all-reduce = f32[%1$s] all-reduce(param_0), to_apply=apply_op,
      replica_groups={{0,1,2,3}}
  }
  )";

  constexpr int64_t kNumReplicas = 4;
  if (!CheckDeviceCount(kNumReplicas)) {
    return;
  }

  const std::vector<int64_t> shape =
      GetParam().GetShape(PrimitiveType::F32, /*rank=*/2);

  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(
                       absl::StrFormat(kModuleStr, absl::StrJoin(shape, ",")),
                       kNumReplicas));
  ASSERT_OK_AND_ASSIGN(
      InputsOutputs test_io,
      (BuildTestInputsOutputs<PrimitiveType::F32>(
          HloOpcode::kAdd, *module, kNumReplicas, /*num_iterations=*/1)));

  ASSERT_OK_AND_ASSIGN(
      ExecutionResult execution_result,
      ExecuteReplicated(std::move(module),
                        /*arguments=*/test_io.InputLiteralPtrs()));
  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  for (int i = 0; i < kNumReplicas; ++i) {
    ASSERT_TRUE(LiteralTestUtil::Near(test_io.expected_outputs[i], results[i],
                                      ErrorSpec{1e-4}))
        << "ExpectedOutput != Result at index " << i;
  }
}

TEST_P(AllReduceTest, F32_3D_2GPUs) {
  constexpr absl::string_view kModuleStr = R"(
  HloModule test

  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY test_computation {
    param_0 = f32[%1$s] parameter(0)
    ROOT all-reduce = f32[%1$s] all-reduce(param_0), to_apply=apply_op,
      replica_groups={{0,1}}
  }
  )";
  constexpr int64_t kNumReplicas = 2;
  if (!CheckDeviceCount(kNumReplicas)) {
    return;
  }
  const std::vector<int64_t> shape =
      GetParam().GetShape(PrimitiveType::F32, /*rank=*/3);
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(
                       absl::StrFormat(kModuleStr, absl::StrJoin(shape, ",")),
                       kNumReplicas));
  ASSERT_OK_AND_ASSIGN(
      InputsOutputs test_io,
      (BuildTestInputsOutputs<PrimitiveType::F32>(
          HloOpcode::kAdd, *module, kNumReplicas, /*num_iterations=*/1)));

  ASSERT_OK_AND_ASSIGN(
      ExecutionResult execution_result,
      ExecuteReplicated(std::move(module),
                        /*arguments=*/test_io.InputLiteralPtrs()));
  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  for (int i = 0; i < kNumReplicas; ++i) {
    ASSERT_TRUE(LiteralTestUtil::Near(test_io.expected_outputs[i], results[i],
                                      ErrorSpec{1e-4}))
        << "ExpectedOutput != Result at index " << i;
  }
}

// FP8 vs FP16 training step comparison.
TEST_F(AllReduceTestNoParams, AsyncAllReduce_F8E4M3FN_TrainingStep_2GPUs) {
  bool has_fp8_support = false;
  if (Capability().IsCuda()) {
    has_fp8_support = Capability().cuda_compute_capability()->IsAtLeast(9, 0);
  } else if (Capability().IsRocm()) {
    has_fp8_support =
        Capability().rocm_compute_capability()->has_ocp_fp8_support();
  }

  if (!has_fp8_support) {
    GTEST_SKIP() << "FP8 requires GPU with OCP FP8 support (CUDA Hopper+ or "
                    "ROCm MI350/gfx12xx with ROCm 7.0+).";
  }

  // FP16 baseline
  constexpr absl::string_view kF16ModuleStr = R"(
  HloModule f16_training_step
  add_f16 { x = f16[] parameter(0)  y = f16[] parameter(1)  ROOT add = f16[] add(x, y) }
  ENTRY training_step {
    activations = f16[32,64] parameter(0)
    weights = f16[64,128] parameter(1)
    upstream_grad = f16[32,128] parameter(2)
    lr = f16[] parameter(3)
    output = f16[32,128] dot(activations, weights), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    activations_t = f16[64,32] transpose(activations), dimensions={1,0}
    weight_grad = f16[64,128] dot(activations_t, upstream_grad), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    weight_grad_allreduce = f16[64,128] all-reduce(weight_grad), to_apply=add_f16, replica_groups={{0,1}}
    two = f16[] constant(2)
    two_bcast = f16[64,128] broadcast(two), dimensions={}
    weight_grad_avg = f16[64,128] divide(weight_grad_allreduce, two_bcast)
    lr_bcast = f16[64,128] broadcast(lr), dimensions={}
    weight_update = f16[64,128] multiply(lr_bcast, weight_grad_avg)
    new_weights = f16[64,128] subtract(weights, weight_update)
    ROOT result = (f16[32,128], f16[64,128]) tuple(output, new_weights)
  })";

  // FP8 version
  constexpr absl::string_view kF8ModuleStr = R"(
  HloModule fp8_training_step
  add_f8 { x = f8e4m3fn[] parameter(0)  y = f8e4m3fn[] parameter(1)  ROOT add = f8e4m3fn[] add(x, y) }
  ENTRY training_step {
    activations = f16[32,64] parameter(0)
    weights = f16[64,128] parameter(1)
    upstream_grad = f16[32,128] parameter(2)
    lr = f16[] parameter(3)
    output = f16[32,128] dot(activations, weights), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    activations_t = f16[64,32] transpose(activations), dimensions={1,0}
    weight_grad = f16[64,128] dot(activations_t, upstream_grad), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    weight_grad_f8 = f8e4m3fn[64,128] convert(weight_grad)
    weight_grad_allreduce_f8 = f8e4m3fn[64,128] all-reduce(weight_grad_f8), to_apply=add_f8, replica_groups={{0,1}}
    weight_grad_allreduce = f16[64,128] convert(weight_grad_allreduce_f8)
    two = f16[] constant(2)
    two_bcast = f16[64,128] broadcast(two), dimensions={}
    weight_grad_avg = f16[64,128] divide(weight_grad_allreduce, two_bcast)
    lr_bcast = f16[64,128] broadcast(lr), dimensions={}
    weight_update = f16[64,128] multiply(lr_bcast, weight_grad_avg)
    new_weights = f16[64,128] subtract(weights, weight_update)
    ROOT result = (f16[32,128], f16[64,128]) tuple(output, new_weights)
  })";

  constexpr int64_t kNumReplicas = 2;
  if (!CheckDeviceCount(kNumReplicas)) {
    return;
  }

  Array<Eigen::half> activations1({32, 64}), activations2({32, 64});
  activations1.FillRandom(Eigen::half(0.1f), 0.5f, /*seed=*/0);
  activations2.FillRandom(Eigen::half(0.1f), 0.5f, /*seed=*/1);
  Array<Eigen::half> weights({64, 128});
  weights.FillRandom(Eigen::half(0.1f), 0.3f, /*seed=*/42);
  Array<Eigen::half> upstream_grad1({32, 128}), upstream_grad2({32, 128});
  upstream_grad1.FillRandom(Eigen::half(0.01f), 0.1f, /*seed=*/100);
  upstream_grad2.FillRandom(Eigen::half(0.01f), 0.1f, /*seed=*/101);

  Literal lr = LiteralUtil::CreateR0<Eigen::half>(Eigen::half(0.01f));
  Literal activations_lit1 = LiteralUtil::CreateFromArray(activations1);
  Literal activations_lit2 = LiteralUtil::CreateFromArray(activations2);
  Literal weights_lit = LiteralUtil::CreateFromArray(weights);
  Literal upstream_grad_lit1 = LiteralUtil::CreateFromArray(upstream_grad1);
  Literal upstream_grad_lit2 = LiteralUtil::CreateFromArray(upstream_grad2);

  ASSERT_OK_AND_ASSIGN(auto f16_module, ParseAndReturnVerifiedModule(
                                            kF16ModuleStr, kNumReplicas));
  ASSERT_OK_AND_ASSIGN(
      ExecutionResult f16_result,
      ExecuteReplicated(
          std::move(f16_module),
          std::vector<std::vector<Literal*>>{
              {&activations_lit1, &weights_lit, &upstream_grad_lit1, &lr},
              {&activations_lit2, &weights_lit, &upstream_grad_lit2, &lr}}));
  // Verify FP16 all-reduce type in optimized module
  VerifyAllReduceType(f16_result.optimized_module, F16);

  ASSERT_OK_AND_ASSIGN(
      auto f8_module, ParseAndReturnVerifiedModule(kF8ModuleStr, kNumReplicas));
  ASSERT_OK_AND_ASSIGN(
      ExecutionResult f8_result,
      ExecuteReplicated(
          std::move(f8_module),
          std::vector<std::vector<Literal*>>{
              {&activations_lit1, &weights_lit, &upstream_grad_lit1, &lr},
              {&activations_lit2, &weights_lit, &upstream_grad_lit2, &lr}}));
  // Verify FP8 all-reduce type in optimized module
  VerifyAllReduceType(f8_result.optimized_module, F8E4M3FN);

  ASSERT_EQ(f16_result.results.size(), kNumReplicas);
  ASSERT_EQ(f8_result.results.size(), kNumReplicas);

  std::vector<Literal> f16_r0 = f16_result.results[0].DecomposeTuple();
  std::vector<Literal> f8_r0 = f8_result.results[0].DecomposeTuple();
  std::vector<Literal> f8_r1 = f8_result.results[1].DecomposeTuple();

  // Forward outputs should match exactly (no FP8 in forward path)
  EXPECT_TRUE(LiteralTestUtil::Equal(f16_r0[0], f8_r0[0]));

  // FP8 vs FP16 weight comparison: should be close but not identical
  EXPECT_TRUE(
      LiteralTestUtil::Near(f16_r0[1], f8_r0[1], ErrorSpec{1e-2, 1e-2}));

  // Numerical precision check: FP8 should produce measurably different
  // results than FP16. FP8 e4m3 has ~6% relative error (2^-4), FP16 has ~0.1%
  // (2^-10).
  ASSERT_OK_AND_ASSIGN(Literal f16_f32, f16_r0[1].Convert(F32));
  ASSERT_OK_AND_ASSIGN(Literal f8_f32, f8_r0[1].Convert(F32));
  absl::Span<const float> f16_data = f16_f32.data<float>();
  absl::Span<const float> f8_data = f8_f32.data<float>();
  float max_abs_diff = 0.0f;
  for (size_t i = 0; i < f16_data.size(); ++i) {
    max_abs_diff = std::max(max_abs_diff, std::abs(f16_data[i] - f8_data[i]));
  }
  // Expect measurable difference (> FP16 noise floor of ~0.1%)
  EXPECT_GT(max_abs_diff, 1e-3f);
}

// Test that FP8 all-reduce fails on pre-Hopper CUDA GPUs without FP8 support.
// Note: ROCm is skipped because it has a fallback to ncclInt8 for all GPUs.
TEST_F(AllReduceTestNoParams, AsyncAllReduce_F8E4M3FN_FailsOnUnsupportedGPUs) {
  if (Capability().IsRocm()) {
    GTEST_SKIP()
        << "Test is CUDA-only. ROCm has fallback to ncclInt8 for all GPUs.";
  }

  if (!Capability().IsCuda()) {
    GTEST_SKIP() << "Test requires CUDA.";
  }

  if (Capability().cuda_compute_capability()->IsAtLeast(9, 0)) {
    GTEST_SKIP() << "Test requires pre-Hopper GPU (compute capability < 9.0).";
  }

  constexpr absl::string_view kF8ModuleStr = R"(
  HloModule fp8_allreduce_test
  add_f8 { x = f8e4m3fn[] parameter(0)  y = f8e4m3fn[] parameter(1)  ROOT add = f8e4m3fn[] add(x, y) }
  ENTRY test_computation {
    param_0 = f16[64,128] parameter(0)
    param_f8 = f8e4m3fn[64,128] convert(param_0)
    allreduce_f8 = f8e4m3fn[64,128] all-reduce(param_f8), to_apply=add_f8, replica_groups={{0,1}}
    ROOT result = f16[64,128] convert(allreduce_f8)
  })";

  constexpr int64_t kNumReplicas = 2;
  if (!CheckDeviceCount(kNumReplicas)) {
    return;
  }

  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(kF8ModuleStr, kNumReplicas));

  Array<Eigen::half> input1({64, 128}), input2({64, 128});
  input1.FillRandom(Eigen::half(0.1f), 0.5f, /*seed=*/0);
  input2.FillRandom(Eigen::half(0.1f), 0.5f, /*seed=*/1);
  Literal input_literal1 = LiteralUtil::CreateFromArray(input1);
  Literal input_literal2 = LiteralUtil::CreateFromArray(input2);

  auto result = ExecuteReplicated(
      std::move(module),
      std::vector<std::vector<Literal*>>{{&input_literal1}, {&input_literal2}});

  EXPECT_FALSE(result.ok())
      << "FP8 all-reduce should fail on pre-Hopper GPUs, but succeeded.";
  // NCCL returns ncclInvalidArgument for FP8 reductions on pre-sm90 GPUs.
  EXPECT_THAT(result.status().message(),
              ::testing::HasSubstr("FP8 reduction support begins with sm90"));
}

TEST_F(AllReduceTestNoParams, TestGlobalDeviceIdMappingWithAsyncAllReduce) {
  constexpr absl::string_view kModuleStr = R"(
  HloModule test
  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  async_computation {
    param_0 = f32[64,128] parameter(0)
    ROOT all-reduce = f32[64,128] all-reduce(param_0), to_apply=add, use_global_device_ids=true, channel_id=7, replica_groups=[1,2]<=[2]
  }

  ENTRY test_computation {
    param_0 = f32[64,128] parameter(0)
    async_all_reduce = ((f32[64,128]), f32[64,128]) async-start(param_0), calls=async_computation
    ROOT async_done = f32[64,128] async-done(async_all_reduce)
  })";
  static constexpr int64_t kNumReplicas = 2;
  SCOPED_TRACE(::testing::Message() << "module_str: " << kModuleStr);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));
  ASSERT_OK_AND_ASSIGN(auto test_io, BuildTestInputsOutputs<PrimitiveType::F32>(
                                         HloOpcode::kAdd, *module, kNumReplicas,
                                         /*num_iterations=*/1));
  ASSERT_OK_AND_ASSIGN(
      ExecutionResult execution_result,
      ExecuteReplicated(std::move(module),
                        /*arguments=*/test_io.InputLiteralPtrs()));
  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  for (int i = 0; i < kNumReplicas; ++i) {
    ASSERT_TRUE(LiteralTestUtil::Equal(test_io.expected_outputs[i], results[i]))
        << "ExpectedOutput != Result at rank " << i;
  }
}

// Runs 10 consequent all-reduces and verifies that by default all of them use
// XLA's one-shot all-reduce kernel and are placed into command buffers, and
// that excluding COLLECTIVES_KERNEL from --xla_gpu_enable_command_buffer
// disables command buffer capture for them.
TEST_F(AllReduceCollectiveKernelTest, TenConsequentAllReducesWithCudaGraphs) {
  constexpr int64_t kNumReplicas = 2;
  constexpr int kNumAllReduces = 10;
  if (!CheckDeviceCount(kNumReplicas)) {
    return;
  }

  // Adding the per-replica parameter before every all-reduce keeps its input
  // non-replicated, so the all-reduce simplifier can't fold the chain.
  constexpr absl::string_view kModuleStr = R"(
  HloModule test

  add {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT add = f32[] add(x, y)
  }

  ENTRY test_computation {
    p0 = f32[1024] parameter(0)
    ar0 = f32[1024] all-reduce(p0), to_apply=add, replica_groups={{0,1}}
    in1 = f32[1024] add(ar0, p0)
    ar1 = f32[1024] all-reduce(in1), to_apply=add,
        replica_groups={{0,1}}
    in2 = f32[1024] add(ar1, p0)
    ar2 = f32[1024] all-reduce(in2), to_apply=add,
        replica_groups={{0,1}}
    in3 = f32[1024] add(ar2, p0)
    ar3 = f32[1024] all-reduce(in3), to_apply=add,
        replica_groups={{0,1}}
    in4 = f32[1024] add(ar3, p0)
    ar4 = f32[1024] all-reduce(in4), to_apply=add,
        replica_groups={{0,1}}
    in5 = f32[1024] add(ar4, p0)
    ar5 = f32[1024] all-reduce(in5), to_apply=add,
        replica_groups={{0,1}}
    in6 = f32[1024] add(ar5, p0)
    ar6 = f32[1024] all-reduce(in6), to_apply=add,
        replica_groups={{0,1}}
    in7 = f32[1024] add(ar6, p0)
    ar7 = f32[1024] all-reduce(in7), to_apply=add,
        replica_groups={{0,1}}
    in8 = f32[1024] add(ar7, p0)
    ar8 = f32[1024] all-reduce(in8), to_apply=add,
        replica_groups={{0,1}}
    in9 = f32[1024] add(ar8, p0)
    ROOT ar9 = f32[1024] all-reduce(in9), to_apply=add,
        replica_groups={{0,1}}
  }
  )";

  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory dump_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  const std::string default_dump_dir =
      absl::StrCat(dump_dir.path(), "/default");
  const std::string no_graph_dump_dir =
      absl::StrCat(dump_dir.path(), "/no_graphs");

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));

  DebugOptions& debug_options =
      module->mutable_config().mutable_debug_options();
  // The fixture enables COLLECTIVE_KERNEL_ALL_REDUCE, so the 10 all-reduces
  // lower to XLA's Triton one-shot all-reduce kernel (CollectiveKernelThunk)
  // instead of NCCL. COLLECTIVES_KERNEL is enabled in
  // --xla_gpu_enable_command_buffer by default.
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.set_xla_gpu_all_reduce_combine_threshold_bytes(0);
  // Command buffers are formed at the thunk level, so dump the thunk sequence
  // to check which collectives were placed into them.
  debug_options.set_xla_dump_to(default_dump_dir);

  Literal input_r0 =
      LiteralUtil::CreateR1<float>(std::vector<float>(1024, 1.0f));
  Literal input_r1 =
      LiteralUtil::CreateR1<float>(std::vector<float>(1024, 2.0f));
  std::vector<std::vector<Literal*>> args = {{&input_r0}, {&input_r1}};
  ASSERT_OK_AND_ASSIGN(ExecutionResult result,
                       ExecuteReplicated(std::move(module), args));

  // Every all-reduce must use KERNEL_STRATEGY_TRITON_ONE_SHOT (XLA one-shot
  // kernel, not NCCL).
  VerifyOneShotAllReduce(result.optimized_module);

  // By default, all one-shot all-reduces must be recorded into command buffers,
  // and none may fall back to NCCL.
  ASSERT_OK_AND_ASSIGN(
      CommandBufferThunkCounts one_shot,
      CountThunksInDump(default_dump_dir, "kCollectiveKernel"));
  EXPECT_EQ(one_shot.in_command_buffer, kNumAllReduces);
  EXPECT_EQ(one_shot.outside_command_buffer, 0);
  ASSERT_OK_AND_ASSIGN(CommandBufferThunkCounts nccl,
                       CountThunksInDump(default_dump_dir, "kAllReduce"));
  EXPECT_EQ(nccl.in_command_buffer + nccl.outside_command_buffer, 0);

  // The first all-reduce sums 1 + 2 = 3 and each following one computes
  // (a + 1) + (a + 2) = 2a + 3, so both replicas end up with
  // 3 * (2^10 - 1) = 3069.
  ASSERT_EQ(result.results.size(), kNumReplicas);
  Literal expected =
      LiteralUtil::CreateR1<float>(std::vector<float>(1024, 3069.0f));
  for (int i = 0; i < kNumReplicas; ++i) {
    EXPECT_TRUE(LiteralTestUtil::Equal(expected, result.results[i]))
        << "Mismatch at replica " << i;
  }

  // Excluding COLLECTIVES_KERNEL from --xla_gpu_enable_command_buffer must
  // disable command buffer capture for the collective kernels.
  ASSERT_OK_AND_ASSIGN(auto no_graph_module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));
  DebugOptions& no_graph_debug_options =
      no_graph_module->mutable_config().mutable_debug_options();
  auto* enabled_commands =
      no_graph_debug_options.mutable_xla_gpu_enable_command_buffer();
  enabled_commands->erase(
      std::remove(enabled_commands->begin(), enabled_commands->end(),
                  DebugOptions::COLLECTIVES_KERNEL),
      enabled_commands->end());
  no_graph_debug_options.set_xla_gpu_graph_min_graph_size(1);
  no_graph_debug_options.set_xla_gpu_all_reduce_combine_threshold_bytes(0);
  no_graph_debug_options.set_xla_dump_to(no_graph_dump_dir);

  ASSERT_OK_AND_ASSIGN(ExecutionResult no_graph_result,
                       ExecuteReplicated(std::move(no_graph_module), args));
  VerifyOneShotAllReduce(no_graph_result.optimized_module);

  ASSERT_OK_AND_ASSIGN(
      CommandBufferThunkCounts one_shot_no_graph,
      CountThunksInDump(no_graph_dump_dir, "kCollectiveKernel"));
  EXPECT_EQ(one_shot_no_graph.in_command_buffer, 0);
  EXPECT_EQ(one_shot_no_graph.outside_command_buffer, kNumAllReduces);
  ASSERT_OK_AND_ASSIGN(CommandBufferThunkCounts nccl_no_graph,
                       CountThunksInDump(no_graph_dump_dir, "kAllReduce"));
  EXPECT_EQ(
      nccl_no_graph.in_command_buffer + nccl_no_graph.outside_command_buffer,
      0);
  ASSERT_EQ(no_graph_result.results.size(), kNumReplicas);
  for (int i = 0; i < kNumReplicas; ++i) {
    EXPECT_TRUE(LiteralTestUtil::Equal(expected, no_graph_result.results[i]))
        << "Mismatch at replica " << i << " without graphs";
  }
}

// Runs 20 one-shot all-reduces inside a 20-iteration while loop with WHILE
// command buffers enabled, and verifies that the while thunk and all 20
// collective kernels are placed into command buffers and produce the expected
// result across repeated executions (exercising the persistent device-side
// invocation counter).
TEST_F(AllReduceCollectiveKernelTest,
       TwentyAllReducesInWhileLoopWithCudaGraphs) {
  constexpr int64_t kNumReplicas = 2;
  constexpr int kNumAllReduces = 20;
  constexpr int kNumIterations = 20;
  if (!CheckDeviceCount(kNumReplicas)) {
    return;
  }
  // ROCm has no equivalent of CUDA's conditional graph nodes, so
  // CommandBufferConversionPass drops the WHILE command there and the while
  // thunk stays outside of command buffers.
  if (Capability().IsRocm()) {
    GTEST_SKIP() << "Command buffers on ROCm do not support on-device control "
                    "flow (while loops).";
  }

  // Each step k in the loop body computes ar_k = all-reduce(0.5 * prev + p0),
  // where p0 is 1.0 on replica 0 and 2.0 on replica 1. When prev == v on both
  // replicas, (0.5 * v + 1.0) + (0.5 * v + 2.0) = v + 3.0, so every all-reduce
  // adds 3.0 without overflowing f32 across 20 * 20 = 400 collective launches.
  std::string body_ops;
  std::string prev = "acc";
  for (int k = 0; k < kNumAllReduces; ++k) {
    absl::StrAppendFormat(
        &body_ops,
        "    scaled%d = f32[1024] multiply(%s, half)\n"
        "    in%d = f32[1024] add(scaled%d, p0)\n"
        "    ar%d = f32[1024] all-reduce(in%d), to_apply=add, "
        "replica_groups={{0,1}}\n",
        k, prev, k, k, k, k);
    prev = absl::StrCat("ar", k);
  }

  const std::string module_str = absl::StrFormat(
      R"(
  HloModule test

  add {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT sum = f32[] add(x, y)
  }

  cond {
    state = (s32[], f32[1024], f32[1024]) parameter(0)
    i = s32[] get-tuple-element(state), index=0
    limit = s32[] constant(%d)
    ROOT cmp = pred[] compare(i, limit), direction=LT
  }

  body {
    state = (s32[], f32[1024], f32[1024]) parameter(0)
    i = s32[] get-tuple-element(state), index=0
    acc = f32[1024] get-tuple-element(state), index=1
    p0 = f32[1024] get-tuple-element(state), index=2
    one = s32[] constant(1)
    next_i = s32[] add(i, one)
    half_scalar = f32[] constant(0.5)
    half = f32[1024] broadcast(half_scalar), dimensions={}
%s    ROOT next_state = (s32[], f32[1024], f32[1024]) tuple(next_i, %s, p0)
  }

  ENTRY test_computation {
    p0 = f32[1024] parameter(0)
    zero_i = s32[] constant(0)
    zero_f = f32[] constant(0.0)
    init_acc = f32[1024] broadcast(zero_f), dimensions={}
    init = (s32[], f32[1024], f32[1024]) tuple(zero_i, init_acc, p0)
    loop = (s32[], f32[1024], f32[1024]) while(init), condition=cond, body=body
    ROOT out = f32[1024] get-tuple-element(loop), index=1
  }
  )",
      kNumIterations, body_ops, prev);

  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory dump_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_str, kNumReplicas));

  DebugOptions& debug_options =
      module->mutable_config().mutable_debug_options();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::WHILE);
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.set_xla_gpu_all_reduce_combine_threshold_bytes(0);
  debug_options.set_xla_gpu_enable_while_loop_unrolling(
      DebugOptions::WHILE_LOOP_UNROLLING_NO_UNROLL);
  debug_options.set_xla_dump_to(dump_dir.path());

  Literal input_r0 =
      LiteralUtil::CreateR1<float>(std::vector<float>(1024, 1.0f));
  Literal input_r1 =
      LiteralUtil::CreateR1<float>(std::vector<float>(1024, 2.0f));
  std::vector<std::vector<Literal*>> args = {{&input_r0}, {&input_r1}};
  ASSERT_OK_AND_ASSIGN(ExecutionResult result,
                       ExecuteReplicated(std::move(module), args));

  VerifyOneShotAllReduce(result.optimized_module);

  // Both the while thunk and all 20 one-shot all-reduces in its body must be
  // recorded into command buffers, and none may fall back to NCCL.
  // Capturing the while thunk itself requires on-device control flow
  // (conditional graph nodes), which ROCm does not support, so the command
  // buffer conversion pass drops WHILE there and instead captures the loop
  // body into a command buffer nested inside the while thunk. The all-reduce
  // expectations below hold either way.
  if (Capability().IsCuda()) {
    ASSERT_OK_AND_ASSIGN(CommandBufferThunkCounts while_counts,
                         CountThunksInDump(dump_dir.path(), "kWhile"));
    EXPECT_EQ(while_counts.in_command_buffer, 1);
    EXPECT_EQ(while_counts.outside_command_buffer, 0);
  }
  ASSERT_OK_AND_ASSIGN(CommandBufferThunkCounts one_shot,
                       CountThunksInDump(dump_dir.path(), "kCollectiveKernel"));
  EXPECT_EQ(one_shot.in_command_buffer, kNumAllReduces);
  EXPECT_EQ(one_shot.outside_command_buffer, 0);
  ASSERT_OK_AND_ASSIGN(CommandBufferThunkCounts nccl,
                       CountThunksInDump(dump_dir.path(), "kAllReduce"));
  EXPECT_EQ(nccl.in_command_buffer + nccl.outside_command_buffer, 0);

  // 20 iterations * 20 all-reduces * 3.0 per all-reduce = 1200.0.
  const float expected_val = 3.0f * kNumAllReduces * kNumIterations;
  Literal expected =
      LiteralUtil::CreateR1<float>(std::vector<float>(1024, expected_val));
  ASSERT_EQ(result.results.size(), kNumReplicas);
  for (int i = 0; i < kNumReplicas; ++i) {
    EXPECT_TRUE(LiteralTestUtil::Equal(expected, result.results[i]))
        << "Mismatch at replica " << i << " on first execution";
  }

  // Re-run the same executable to verify that the device-side counters persist
  // across executions and the replayed CUDA graph still produces the expected
  // result.
  ASSERT_OK_AND_ASSIGN(std::vector<Literal> second_results,
                       ExecuteReplicated(result.executable.get(), args));
  ASSERT_EQ(second_results.size(), kNumReplicas);
  for (int i = 0; i < kNumReplicas; ++i) {
    EXPECT_TRUE(LiteralTestUtil::Equal(expected, second_results[i]))
        << "Mismatch at replica " << i << " on second execution";
  }
}

TEST_F(AllReduceCollectiveKernelTest,
       TritonOneShotAllReduceFallsBackToNcclWhenVmmDisabled) {
  constexpr int64_t kNumReplicas = 2;
  if (!CheckDeviceCount(kNumReplicas)) {
    return;
  }

  constexpr absl::string_view kHloText = R"(
    HloModule module, replica_count=2

    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    ENTRY entry {
      param = f32[1024] parameter(0)
      ROOT result = f32[1024] all-reduce(param), to_apply=add, replica_groups={{0,1}}
    }
  )";

  Literal input_r0 =
      LiteralUtil::CreateR1<float>(std::vector<float>(1024, 1.0f));
  Literal input_r1 =
      LiteralUtil::CreateR1<float>(std::vector<float>(1024, 2.0f));
  std::vector<std::vector<Literal*>> args = {{&input_r0}, {&input_r1}};
  Literal expected =
      LiteralUtil::CreateR1<float>(std::vector<float>(1024, 3.0f));

  for (bool enable_command_buffer : {false, true}) {
    ASSERT_OK_AND_ASSIGN(
        tsl::testing::TemporaryDirectory dump_dir,
        tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());

    ASSERT_OK_AND_ASSIGN(auto module,
                         ParseAndReturnVerifiedModule(kHloText, kNumReplicas));
    DebugOptions& debug_options =
        module->mutable_config().mutable_debug_options();
    debug_options.set_xla_gpu_experimental_vmm_disabled(true);
    debug_options.set_xla_gpu_all_reduce_combine_threshold_bytes(0);
    debug_options.set_xla_dump_to(dump_dir.path());
    if (!enable_command_buffer) {
      debug_options.clear_xla_gpu_enable_command_buffer();
    } else {
      debug_options.set_xla_gpu_graph_min_graph_size(1);
    }

    ASSERT_OK_AND_ASSIGN(ExecutionResult result,
                         ExecuteReplicated(std::move(module), args));

    // Verify that the HLO instruction was annotated as a Triton one-shot
    // collective kernel (`KERNEL_STRATEGY_TRITON_ONE_SHOT`), while skipping
    // collective fusion so that it lowers to NCCL (`kAllReduceStart`).
    VerifyOneShotAllReduce(result.optimized_module);

    ASSERT_OK_AND_ASSIGN(
        CommandBufferThunkCounts one_shot,
        CountThunksInDump(dump_dir.path(), "kCollectiveKernel"));
    EXPECT_EQ(one_shot.in_command_buffer + one_shot.outside_command_buffer, 0);

    ASSERT_OK_AND_ASSIGN(CommandBufferThunkCounts nccl,
                         CountThunksInDump(dump_dir.path(), "kAllReduce"));
    EXPECT_EQ(nccl.in_command_buffer + nccl.outside_command_buffer, 1);

    ASSERT_EQ(result.results.size(), kNumReplicas);
    for (int i = 0; i < kNumReplicas; ++i) {
      EXPECT_TRUE(LiteralTestUtil::Equal(expected, result.results[i]))
          << "Mismatch at replica " << i
          << " (enable_command_buffer=" << enable_command_buffer << ")";
    }

    ASSERT_OK_AND_ASSIGN(std::vector<Literal> second_results,
                         ExecuteReplicated(result.executable.get(), args));
    ASSERT_EQ(second_results.size(), kNumReplicas);
    for (int i = 0; i < kNumReplicas; ++i) {
      EXPECT_TRUE(LiteralTestUtil::Equal(expected, second_results[i]))
          << "Mismatch at replica " << i << " on second execution"
          << " (enable_command_buffer=" << enable_command_buffer << ")";
    }
  }
}

}  // namespace
}  // namespace xla
