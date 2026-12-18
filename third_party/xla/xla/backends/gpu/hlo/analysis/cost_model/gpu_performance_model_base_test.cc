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

#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h"

#include <cstdint>
#include <memory>
#include <optional>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test_helpers.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::mlir::MLIRContext;

class GpuPerformanceModelBaseTest : public HloHardwareIndependentTestBase {
 public:
  GpuHloCostAnalysis::Options options_;
  // The reference times in the test cases below are measured
  // on A6000 by profiling the execution of the HLOs.
  se::DeviceDescription device_info_{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
  std::unique_ptr<GpuHloCostAnalysis> analysis_;

  GpuPerformanceModelBaseTest() {
    options_.count_multiple_input_accesses = true;
    analysis_ = std::make_unique<GpuHloCostAnalysis>(options_, device_info_);
  }
};

TEST_F(GpuPerformanceModelBaseTest, SharedOperandBytesAccessed_InPlaceDUS) {
  absl::string_view hlo_string = R"(
HloModule m

ENTRY entry_computation {
  param_0 = f32[8,16] parameter(0)
  param_1 = f32[4,4] parameter(1)
  c_0 = s32[] constant(0)
  log = f32[4,4] log(param_1)
  ROOT dynamic-update-slice = f32[8,16] dynamic-update-slice(param_0, log, c_0, c_0)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto computation = module->entry_computation();
  ASSERT_IS_OK(computation->Accept(analysis_.get()));

  auto dus_consumer = computation->root_instruction();
  auto log_producer = dus_consumer->mutable_operand(1);

  auto get_shared_operand_bytes_accessed = [&](const HloInstruction* operand) {
    return GpuPerformanceModelBase::GetSharedOperandBytesAccessed(
        analysis_.get(), log_producer, dus_consumer, operand);
  };

  EXPECT_EQ(get_shared_operand_bytes_accessed(dus_consumer->operand(0)), 0);
  EXPECT_EQ(get_shared_operand_bytes_accessed(log_producer->operand(0)), 64);
}

TEST_F(GpuPerformanceModelBaseTest, SharedOperandBytesAccessed_DUS) {
  absl::string_view hlo_string = R"(
HloModule m

ENTRY entry_computation {
  param_0 = f32[8,16] parameter(0)
  param_1 = f32[4,4] parameter(1)
  c_0 = s32[] constant(0)
  log = f32[8,16] log(param_0)
  ROOT dynamic-update-slice = f32[8,16] dynamic-update-slice(log, param_1, c_0, c_0)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto computation = module->entry_computation();
  ASSERT_IS_OK(computation->Accept(analysis_.get()));

  auto dus_consumer = computation->root_instruction();
  auto log_producer = dus_consumer->mutable_operand(0);

  auto get_shared_operand_bytes_accessed = [&](const HloInstruction* operand) {
    return GpuPerformanceModelBase::GetSharedOperandBytesAccessed(
        analysis_.get(), log_producer, dus_consumer, operand);
  };

  EXPECT_EQ(get_shared_operand_bytes_accessed(dus_consumer->operand(1)), 64);
  EXPECT_EQ(get_shared_operand_bytes_accessed(log_producer->operand(0)), 448);
}

// This test documents current behaviour. See comments below how the correct
// result should look like.
TEST_F(GpuPerformanceModelBaseTest,
       ReduceBroadcastedDim_IncorrectBytesAccessed) {
  absl::string_view hlo_string = R"(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

f1 {
  p0 = f32[128] parameter(0)
  c0 = f32[] constant(0)
  broadcast = f32[128,256] broadcast(p0), dimensions={0}
  ROOT reduce = f32[128] reduce(broadcast, c0), dimensions={1}, to_apply=add
}

ENTRY entry_computation {
  param_0 = f32[128] parameter(0)
  ROOT fusion = f32[128] fusion(param_0), kind=kLoop, calls=f1
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto computation = module->entry_computation();
  ASSERT_IS_OK(computation->Accept(analysis_.get()));

  auto root = computation->root_instruction();

  // Cost Model estimates that input element we be re-read in reduce. Each
  // element of reduce output needs only one input element. Bytes accessed
  // should be 4*128=512.
  EXPECT_EQ(GpuPerformanceModelBase::GetOperandBytesAccessed(
                analysis_.get(), root, root->operand(0)),
            /*4*128*256=*/131072);
}

TEST_F(GpuPerformanceModelBaseTest,
       GetOperandBytesAccessedReturnsZeroForUnusedOperand) {
  absl::string_view hlo_string = R"(
HloModule m

f1 {
  p0 = f32[128] parameter(0)
  ROOT reduce = f32[128] exponential(p0)
}

ENTRY entry_computation {
  p0 = f32[128] parameter(0)
  p1 = f32[128] parameter(1)
  fusion = f32[128] fusion(p0), kind=kLoop, calls=f1
  ROOT add = f32[128] add(p1, fusion)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* computation = module->entry_computation();
  ASSERT_IS_OK(computation->Accept(analysis_.get()));

  HloInstruction* root = computation->root_instruction();
  HloInstruction* p1 = root->mutable_operand(0);
  HloInstruction* fusion = root->mutable_operand(1);

  EXPECT_EQ(GpuPerformanceModelBase::GetOperandBytesAccessed(analysis_.get(),
                                                             fusion, p1),
            0);
}

// This test documents current behaviour. See comments below how the correct
// result should look like.
TEST_F(GpuPerformanceModelBaseTest, ElementwiseBitcast_IncorrectBytesAccessed) {
  absl::string_view hlo_string = R"(
HloModule m

f1 {
  p0 = f32[128] parameter(0)
  bitcast.1 = f32[8,16] bitcast(p0)
  log = f32[128] log(p0)
  bitcast.2 = f32[8,16] bitcast(log)
  ROOT add = f32[8,16] add(bitcast.1, bitcast.2)
}

ENTRY entry_computation {
  param_0 = f32[128] parameter(0)
  ROOT fusion = f32[8,16] fusion(param_0), kind=kLoop, calls=f1
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto computation = module->entry_computation();
  ASSERT_IS_OK(computation->Accept(analysis_.get()));

  auto root = computation->root_instruction();

  // Bitcast breaks the chain of elementwise utilization even if the bitcast
  // doesn't change physical layout. Each element of `param_0` should be read
  // only once, but Cost Model estimates that it will be accessed twice. Bytes
  // accessed should be 4*128=512.
  EXPECT_EQ(GpuPerformanceModelBase::GetOperandBytesAccessed(
                analysis_.get(), root, root->operand(0)),
            /*2*4*128=*/1024);
}

TEST_F(GpuPerformanceModelBaseTest, EstimateFusionLaunchDimensions_LoopFusion) {
  absl::string_view hlo_string = R"(
HloModule m

f1 {
  p0 = f32[8,16,128] parameter(0)
  log = f32[8,16,128] log(p0)
  ROOT add = f32[8,16,128] add(p0, log)
}

ENTRY entry_computation {
  param_0 = f32[8,16,128] parameter(0)
  ROOT fusion = f32[8,16,128] fusion(param_0), kind=kLoop, calls=f1
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  auto fusion_analysis = HloFusionAnalysis::Create(
      *module->entry_computation()->root_instruction(), device_info_);
  auto launch_dimensions =
      GpuPerformanceModelBase::EstimateFusionLaunchDimensions(fusion_analysis);

  EXPECT_EQ(launch_dimensions.num_blocks(), 128);
  EXPECT_EQ(launch_dimensions.num_threads_per_block(), 128);
}

TEST_F(GpuPerformanceModelBaseTest,
       EstimateFusionLaunchDimensions_TritonSoftMaxFusion) {
  absl::string_view hlo_string = R"(
max {
  p1 = f32[] parameter(1)
  p0 = f32[] parameter(0)
  ROOT m = f32[] maximum(p0, p1)
}

triton_softmax_computation {
  p0 = f32[16,970] parameter(0)
  constant = f32[] constant(-inf)
  reduce = f32[16] reduce(p0, constant), dimensions={1}, to_apply=max
  broadcast = f32[16,970] broadcast(reduce), dimensions={0}
  ROOT subtract = f32[16,970] subtract(p0, broadcast)
}

ENTRY e {
  p0 = f32[16,970]{1,0} parameter(0)
  ROOT r = f32[16,970]{1,0} fusion(p0), kind=kCustom,
    calls=triton_softmax_computation,
    backend_config={"fusion_backend_config": {kind: "__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["1","970"]}],"num_warps":"2"}}}
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  auto fusion_analysis = HloFusionAnalysis::Create(
      *module->entry_computation()->root_instruction(), device_info_);
  auto launch_dimensions =
      GpuPerformanceModelBase::EstimateFusionLaunchDimensions(fusion_analysis);

  EXPECT_EQ(launch_dimensions.num_blocks(), 16);
  EXPECT_EQ(launch_dimensions.num_threads_per_block(), 64);
}

TEST_F(GpuPerformanceModelBaseTest,
       EstimateFusionLaunchDimensions_CudnnFusion) {
  absl::string_view hlo_string = R"(
fusion1 {
  p0 = f32[32,96] parameter(0)
  p1 = f32[96,256] parameter(1)
  ROOT r = f32[32,256] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY e {
  p0 = f32[32,96] parameter(0)
  p1 = f32[96,256] parameter(1)
  ROOT _ = f32[32,256] fusion(p0, p1), kind=kCustom, calls=fusion1,
    backend_config={"fusion_backend_config": {kind: "__cudnn$fusion"}}
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  auto fusion_analysis = HloFusionAnalysis::Create(
      *module->entry_computation()->root_instruction(), device_info_);
  auto launch_dimensions =
      GpuPerformanceModelBase::EstimateFusionLaunchDimensions(fusion_analysis);

  // CuNnnFusion doesn't implement KernelLaunchInsterface, so
  // EstimateFusionLaunchDimensions returns a default estimate.
  EXPECT_EQ(launch_dimensions.num_blocks(), 64);
  EXPECT_EQ(launch_dimensions.num_threads_per_block(), 128);
}

TEST_F(GpuPerformanceModelBaseTest,
       CalculateEffectiveFlopsPerNsForFullOccupancyH100) {
  se::DeviceDescription h100_device_info =
      TestGpuDeviceInfo::H100SXMDeviceInfo();
  int64_t flops_per_ns = GpuPerformanceModelBase::CalculateEffectiveFlopsPerNs(
      h100_device_info, /*num_blocks=*/h100_device_info.core_count(),
      /*num_threads_per_block=*/h100_device_info.fpus_per_core());
  // H100 has a peak of 66.9 TFLOPS/s for TF32.
  EXPECT_GT(flops_per_ns, 66000);
  EXPECT_LT(flops_per_ns, 68000);
}

TEST_F(GpuPerformanceModelBaseTest, CalculatePeakBF16OpsPerNsH100) {
  se::DeviceDescription h100_device_info =
      TestGpuDeviceInfo::H100SXMDeviceInfo();
  int64_t flops_per_ns = GpuPerformanceModelBase::CalculatePeakMatrixOpsPerNs(
      h100_device_info, xla::PrimitiveType::BF16);
  // H100 has a peak of 989.4 TFLOPS/s for BF16.
  EXPECT_GT(flops_per_ns, 988000);
  EXPECT_LT(flops_per_ns, 991000);
}

TEST_F(GpuPerformanceModelBaseTest, CalculatePeakF64OpsPerNsH100) {
  se::DeviceDescription h100_device_info =
      TestGpuDeviceInfo::H100SXMDeviceInfo();
  int64_t flops_per_ns = GpuPerformanceModelBase::CalculatePeakMatrixOpsPerNs(
      h100_device_info, xla::PrimitiveType::F64);
  // H100 has a peak of 66.8 TFLOPS/s for FP64.
  EXPECT_GT(flops_per_ns, 66000);
  EXPECT_LT(flops_per_ns, 68000);
}

// MI300X MFMA peaks below are from the CDNA 3 white paper.
TEST_F(GpuPerformanceModelBaseTest, CalculatePeakBF16OpsPerNsMI300X) {
  se::DeviceDescription mi300_device_info =
      TestGpuDeviceInfo::AMDMI300DeviceInfo();
  int64_t flops_per_ns = GpuPerformanceModelBase::CalculatePeakMatrixOpsPerNs(
      mi300_device_info, xla::PrimitiveType::BF16);
  // MI300X has a peak of 1307.4 TFLOPS/s for BF16.
  EXPECT_GT(flops_per_ns, 1300000);
  EXPECT_LT(flops_per_ns, 1315000);
}

TEST_F(GpuPerformanceModelBaseTest, CalculatePeakFP8OpsPerNsMI300X) {
  se::DeviceDescription mi300_device_info =
      TestGpuDeviceInfo::AMDMI300DeviceInfo();
  int64_t flops_per_ns = GpuPerformanceModelBase::CalculatePeakMatrixOpsPerNs(
      mi300_device_info, xla::PrimitiveType::F8E4M3);
  // MI300X has a peak of 2614.9 TFLOPS/s for FP8.
  EXPECT_GT(flops_per_ns, 2600000);
  EXPECT_LT(flops_per_ns, 2620000);
}

// Guards against matrix_unit_description silently going unset, in which case
// CalculatePeakMatrixOpsPerNs degrades to the vector FP32 peak instead of
// failing, and the ratio below collapses to 1.
TEST_F(GpuPerformanceModelBaseTest, MFMAPathExceedsScalarFallbackMI300X) {
  se::DeviceDescription mi300_device_info =
      TestGpuDeviceInfo::AMDMI300DeviceInfo();
  int64_t mfma_bf16 = GpuPerformanceModelBase::CalculatePeakMatrixOpsPerNs(
      mi300_device_info, xla::PrimitiveType::BF16);
  int64_t scalar_fallback =
      GpuPerformanceModelBase::CalculateEffectiveFlopsPerNs(
          mi300_device_info, /*num_blocks=*/mi300_device_info.core_count(),
          /*num_threads_per_block=*/mi300_device_info.fpus_per_core());
  // 1307.4 TF against 163.4 TF, so 5x leaves ample margin.
  EXPECT_GT(mfma_bf16, 5 * scalar_fallback);
}

TEST_F(GpuPerformanceModelBaseTest, RecordEstimatedRunTimeWithName) {
  EstimateRunTimeData data = {/*flops=*/100,
                              /*bytes_read=*/200,
                              /*bytes_written=*/300,
                              /*read_time=*/absl::Microseconds(10),
                              /*write_time=*/absl::Microseconds(5),
                              /*compute_time=*/absl::Microseconds(50),
                              /*exec_time=*/absl::Microseconds(60)};

  ReificationCost cost =
      GpuPerformanceModelBase::MakeReificationCostFromRuntime(
          data, device_info_, "test-model");

  EXPECT_EQ(cost.name(), "test-model");
  EXPECT_DOUBLE_EQ(cost.compute_time_us(), 50.0);
  EXPECT_DOUBLE_EQ(cost.memory_access_time_us(), 15.0);
  EXPECT_DOUBLE_EQ(cost.exec_time_us(), 60.0);
  EXPECT_DOUBLE_EQ(cost.end_to_end_cycles(),
                   absl::ToDoubleNanoseconds(absl::Microseconds(60)) *
                       device_info_.clock_rate_ghz());
}

TEST_F(GpuPerformanceModelBaseTest, RecordEstimatedRunTimeWithoutName) {
  ReificationCost cost =
      GpuPerformanceModelBase::MakeReificationCostFromRuntime(
          EstimateRunTimeData{}, device_info_);

  EXPECT_TRUE(cost.name().empty());
}

TEST_F(GpuPerformanceModelBaseTest,
       CacheContainsConsumersReturnsFalseWhenAllConsumersInvalidated) {
  absl::string_view hlo_string = R"(
HloModule m

ENTRY entry_computation {
  param_0 = f32[8,16] parameter(0)
  log = f32[8,16] log(param_0)
  exp = f32[8,16] exponential(log)
  neg = f32[8,16] negate(log)
  ROOT root = tuple(exp, neg)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* producer = module->entry_computation()->GetInstructionWithName("log");
  auto* consumer_1 = module->entry_computation()->GetInstructionWithName("exp");
  auto* consumer_2 = module->entry_computation()->GetInstructionWithName("neg");

  GpuPerformanceModelCache cache;
  EXPECT_FALSE(cache.ContainsConsumers(*producer));

  cache.Set(*producer, *consumer_1, absl::Microseconds(10));
  cache.Set(*producer, *consumer_2, absl::Microseconds(20));
  EXPECT_TRUE(cache.ContainsConsumers(*producer));
  EXPECT_EQ(cache.GetAllConsumers(*producer).size(), 2);

  // Invalidate first consumer: producer still has consumer_2.
  cache.Invalidate(*consumer_1);
  EXPECT_TRUE(cache.ContainsConsumers(*producer));
  EXPECT_EQ(cache.GetAllConsumers(*producer).size(), 1);

  // Invalidate second (and final) consumer: producer now has no consumers in
  // cache.
  cache.Invalidate(*consumer_2);
  EXPECT_FALSE(cache.ContainsConsumers(*producer));
  EXPECT_TRUE(cache.GetAllConsumers(*producer).empty());

  // Re-populating and invalidating producer itself also resets
  // ContainsConsumers.
  cache.Set(*producer, *consumer_1, absl::Microseconds(10));
  EXPECT_TRUE(cache.ContainsConsumers(*producer));
  cache.Invalidate(*producer);
  EXPECT_FALSE(cache.ContainsConsumers(*producer));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
