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

#include "xla/backends/gpu/runtime/command_buffer_conversion_pass.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/no_destructor.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/hlo/transforms/dynamic_slice_fusion.h"
#include "xla/backends/gpu/libraries/cublas/gemm_config.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/backends/gpu/runtime/all_gather_thunk.h"
#include "xla/backends/gpu/runtime/async_thunk.h"
#include "xla/backends/gpu/runtime/collective_group_thunk.h"
#include "xla/backends/gpu/runtime/collective_thunk.h"
#include "xla/backends/gpu/runtime/command.h"
#include "xla/backends/gpu/runtime/command_buffer_thunk.h"
#include "xla/backends/gpu/runtime/conditional_thunk.h"
#include "xla/backends/gpu/runtime/convolution_thunk.h"
#include "xla/backends/gpu/runtime/cudnn_thunk.h"
#include "xla/backends/gpu/runtime/custom_call_thunk.h"
#include "xla/backends/gpu/runtime/device_to_device_copy_thunk.h"
#include "xla/backends/gpu/runtime/dynamic_slice_fusion_v2_thunk.h"
#include "xla/backends/gpu/runtime/execution_stream_id.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/backends/gpu/runtime/gpu_conv_runner.h"
#include "xla/backends/gpu/runtime/gpublas_lt_matmul_thunk.h"
#include "xla/backends/gpu/runtime/kernel_thunk.h"
#include "xla/backends/gpu/runtime/ragged_all_to_all_thunk.h"
#include "xla/backends/gpu/runtime/replica_id_thunk.h"
#include "xla/backends/gpu/runtime/sequential_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk_id.h"
#include "xla/backends/gpu/runtime/thunk_pass_pipeline.h"
#include "xla/backends/gpu/runtime/while_thunk.h"
#include "xla/debug_options_flags.h"
#include "xla/ffi/ffi.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/runtime/buffer_use.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/platform_util.h"
#include "xla/service/shaped_slice.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/blas.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/gpu_blas_lt.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/status.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::Pointee;

MATCHER_P(ThunkKindIs, kind, "") { return arg.kind() == kind; }

template <typename... Matchers>
auto ThunkKindsAre(Matchers... matchers) {
  return ElementsAre(Pointee(ThunkKindIs(matchers))...);
}

std::string GetPlatformName() {
  return absl::AsciiStrToUpper(
      PlatformUtil::CanonicalPlatformName("gpu").value());
}

se::StreamExecutor* GpuExecutor() {
  stream_executor::Platform* platform =
      se::PlatformManager::PlatformWithName(GetPlatformName()).value();
  return platform->ExecutorForDevice(0).value();
}

se::DeviceDescription CudaDeviceInfoWithVersion(se::SemanticVersion version) {
  se::DeviceDescription device_info = TestGpuDeviceInfo::RTXA6000DeviceInfo();
  device_info.set_runtime_version(version);
  device_info.set_driver_version(version);
  device_info.set_compile_time_toolkit_version(version);
  return device_info;
}

absl::Status LocalityCompatibleFfi() { return absl::OkStatus(); }
absl::Status LocalityIncompatibleFfi() { return absl::OkStatus(); }

XLA_FFI_DEFINE_HANDLER(kLocalityCompatibleFfi, LocalityCompatibleFfi,
                       ffi::Ffi::Bind(), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER(kLocalityIncompatibleFfi, LocalityIncompatibleFfi,
                       ffi::Ffi::Bind());

constexpr absl::string_view kLocalityCompatibleFfiName =
    "__xla_test$$locality_compatible_ffi";
constexpr absl::string_view kLocalityIncompatibleFfiName =
    "__xla_test$$locality_incompatible_ffi";

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), kLocalityCompatibleFfiName,
                         "CUDA", kLocalityCompatibleFfi);
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), kLocalityCompatibleFfiName,
                         "ROCM", kLocalityCompatibleFfi);
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), kLocalityIncompatibleFfiName,
                         "CUDA", kLocalityIncompatibleFfi);
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), kLocalityIncompatibleFfiName,
                         "ROCM", kLocalityIncompatibleFfi);

absl::StatusOr<std::unique_ptr<CustomCallThunk>> CreateFfiCustomCallThunk(
    absl::string_view target_name) {
  se::StreamExecutor* executor = GpuExecutor();
  return CustomCallThunk::Create(
      Thunk::ThunkInfo(), std::string(target_name),
      /*operands=*/{},
      /*results=*/{}, /*attributes=*/{},
      /*called_computation=*/nullptr,
      /*platform_name=*/executor->GetPlatform()->Name(),
      executor->GetDeviceDescription().gpu_compute_capability());
}

std::unique_ptr<AllGatherThunk> CreateAllGatherThunk(
    const BufferAllocation& alloc0, const BufferAllocation& alloc1) {
  auto create_replica_groups =
      [](const std::vector<std::vector<int64_t>>& replica_groups) {
        std::vector<ReplicaGroup> result;
        result.reserve(replica_groups.size());
        for (const auto& replica_group : replica_groups) {
          ReplicaGroup& group = result.emplace_back();
          for (auto id : replica_group) {
            group.add_replica_ids(id);
          }
        }
        return result;
      };

  std::vector<ReplicaGroup> replica_groups =
      create_replica_groups({{0, 1}, {2, 3}});

  HloModule module("test_module", HloModuleConfig());
  auto builder = HloComputation::Builder("test_builder");
  auto param_shape = ShapeUtil::MakeShape(F32, {4, 4});
  HloInstruction* param_0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, param_shape, "p0"));

  HloInstruction* all_gather_start =
      builder.AddInstruction(HloInstruction::CreateAllGatherStart(
          ShapeUtil::MakeTupleShape(
              {ShapeUtil::MakeShape(F32, {8, 4}), param_shape}),
          {param_0}, /*all_gather_dimension=*/0, replica_groups,
          /*constrain_layout=*/false,
          /*channel_id=*/2, /*use_global_device_ids=*/false));

  ThunkSequence thunks;

  BufferAllocation::Slice slice0(&alloc0, 0, 16 * 4);
  BufferAllocation::Slice slice1(&alloc1, 0, 16 * 4);

  CollectiveThunk::Buffer buffer;
  buffer.source_buffer = {slice0, param_shape};
  buffer.destination_buffer = {slice1, param_shape};

  return std::make_unique<AllGatherThunk>(
      Thunk::ThunkInfo(),
      static_cast<const HloAllGatherInstruction*>(all_gather_start),
      std::vector<CollectiveThunk::Buffer>({buffer}));
}

std::unique_ptr<DeviceToDeviceCopyThunk> CreateCopyThunk(
    const BufferAllocation& alloc0) {
  BufferAllocation::Slice slice0(&alloc0, 0, 1024);
  Shape shape = ShapeUtil::MakeShape(S32, {256});
  return std::make_unique<DeviceToDeviceCopyThunk>(
      Thunk::ThunkInfo(), ShapedSlice{slice0, shape},
      ShapedSlice{slice0, shape}, 1024);
}

DynamicSliceConfig CreateDsfConfig(std::optional<int64_t> loop_index,
                                   int64_t byte_offset, int64_t byte_stride) {
  DynamicSliceConfig config;
  if (loop_index.has_value()) {
    config.set_loop_index(*loop_index);
  }
  config.mutable_linear()->set_byte_offset(byte_offset);
  config.mutable_linear()->set_byte_stride(byte_stride);
  return config;
}

std::unique_ptr<DynamicSliceFusionV2Thunk> CreateDynamicSliceFusionV2Thunk(
    const BufferAllocation& src_alloc, const BufferAllocation& dst_alloc,
    DynamicSliceConfig slice_config, bool verify_offsets = false) {
  constexpr int64_t kSrcBytes = sizeof(int32_t) * 16;
  constexpr int64_t kSliceBytes = sizeof(int32_t) * 4;

  std::vector<BufferAllocation> embedded_allocations;
  embedded_allocations.reserve(2);
  embedded_allocations.emplace_back(/*index=*/0, kSliceBytes, /*color=*/0);
  BufferAllocation::Slice embedded_src(&embedded_allocations.back(), 0,
                                       kSliceBytes);
  embedded_allocations.emplace_back(/*index=*/1, kSliceBytes, /*color=*/0);
  BufferAllocation::Slice embedded_dst(&embedded_allocations.back(), 0,
                                       kSliceBytes);

  Shape src_shape = ShapeUtil::MakeShape(S32, {16});
  Shape slice_shape = ShapeUtil::MakeShape(S32, {4});

  ThunkSequence embedded_thunks = ThunkSequence::Of<DeviceToDeviceCopyThunk>(
      Thunk::ThunkInfo(), ShapedSlice{embedded_src, slice_shape},
      ShapedSlice{embedded_dst, slice_shape}, kSliceBytes);

  return std::make_unique<DynamicSliceFusionV2Thunk>(
      Thunk::ThunkInfo(),
      std::vector<DynamicSliceFusion::Parameter>{
          {0, src_shape, slice_shape, std::move(slice_config)}},
      std::vector<DynamicSliceFusion::Result>{
          {std::nullopt, 0, slice_shape, slice_shape}},
      std::vector<BufferAllocation::Slice>{
          BufferAllocation::Slice(&src_alloc, 0, kSrcBytes)},
      std::vector<BufferAllocation::Slice>{
          BufferAllocation::Slice(&dst_alloc, 0, kSliceBytes)},
      std::move(embedded_allocations), std::move(embedded_thunks),
      verify_offsets);
}

std::unique_ptr<CublasLtMatmulThunk> CreateCublasLtMatmulThunk(
    const BufferAllocation& alloc1) {
  se::StreamExecutor* executor = GpuExecutor();
  auto config = GemmConfig::For(
      ShapeUtil::MakeShape(PrimitiveType::F32, {1, 3}), {}, {1},
      ShapeUtil::MakeShape(PrimitiveType::F32, {3, 1}), {}, {0},
      ShapeUtil::MakeShape(PrimitiveType::F32, {1, 1}), 1.0, 0.0, 0.0,
      PrecisionConfig::ALG_UNSET, std::nullopt,
      se::blas::kDefaultComputePrecision, false, false,
      /*scale_mode=*/se::gpu::ScaleMode::kNone,
      executor->GetDeviceDescription().gpu_compute_capability());
  BufferAllocation::Slice slice1(&alloc1, 0, 16 * 4);
  Shape lhs_shape = ShapeUtil::MakeShape(PrimitiveType::F32, {1, 3});
  Shape rhs_shape = ShapeUtil::MakeShape(PrimitiveType::F32, {3, 1});
  Shape output_shape = ShapeUtil::MakeShape(PrimitiveType::F32, {1, 1});
  ShapedSlice a{slice1, lhs_shape};
  ShapedSlice b{slice1, rhs_shape};
  ShapedSlice c{slice1, output_shape};
  ShapedSlice d{slice1, output_shape};
  CHECK_OK(config);
  return std::make_unique<CublasLtMatmulThunk>(
      Thunk::ThunkInfo(), "canonical_hlo", config.value(),
      se::gpu::BlasLt::Epilogue::kDefault, 0, 0, a, b, c, d, std::nullopt,
      std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
      std::nullopt, std::nullopt, std::nullopt);
}

std::unique_ptr<KernelThunk> CreateKernelThunk(const BufferAllocation& alloc) {
  BufferAllocation::Slice slice(&alloc, 0, 1024);
  Shape shape = ShapeUtil::MakeShape(S32, {256});
  std::vector<ShapedSlice> args = {{slice, shape}};
  std::vector<BufferUse::MemoryAccess> args_access = {
      BufferUse::MemoryAccess::kWrite};
  return KernelThunk::MakeKernelThunk("kernel", args, args_access,
                                      LaunchDimensions(), /*shmem_bytes=*/0,
                                      /*devices_per_host=*/1);
}

std::unique_ptr<ConvolutionThunk> CreateConvolutionThunk(
    const BufferAllocation& alloc) {
  std::vector<ShapedSlice> operand_slices, result_slices;
  for (int i = 0, num = 3; i < num; i++) {
    operand_slices.emplace_back(
        ShapedSlice{BufferAllocation::Slice{&alloc, i * 16, 16}, Shape{}});
    result_slices.emplace_back(ShapedSlice{
        BufferAllocation::Slice{&alloc, (i + num) * 16, 16}, Shape{}});
  }

  ConvolutionDimensionNumbers dnums;
  dnums.set_input_batch_dimension(0);
  dnums.set_input_feature_dimension(1);
  dnums.add_input_spatial_dimensions(2);
  dnums.add_input_spatial_dimensions(3);
  dnums.set_kernel_input_feature_dimension(0);
  dnums.set_kernel_output_feature_dimension(1);
  dnums.add_kernel_spatial_dimensions(2);
  dnums.add_kernel_spatial_dimensions(3);
  dnums.set_output_batch_dimension(0);
  dnums.set_output_feature_dimension(1);
  dnums.add_output_spatial_dimensions(2);
  dnums.add_output_spatial_dimensions(3);

  Window window;
  const auto dim0 = window.add_dimensions();
  const auto dim1 = window.add_dimensions();
  dim0->set_size(4);
  dim1->set_size(4);
  dim0->set_base_dilation(1);
  dim1->set_base_dilation(1);
  dim0->set_stride(1);
  dim1->set_stride(1);
  dim0->set_window_dilation(3);
  dim1->set_window_dilation(2);

  GpuConvDescriptor desc{
      .kind = CudnnConvKind::kForward,
      .backend_config = CudnnConvBackendConfig{},
      .operand0_shape = ShapeUtil::MakeShape(F32, {60, 38, 17, 13}),
      .operand1_shape = ShapeUtil::MakeShapeWithDenseLayout(F32, {38, 10, 4, 4},
                                                            {3, 2, 0, 1}),
      .result_shape = ShapeUtil::MakeShapeWithType<float>({64, 64, 64, 13}),
      .scratch_size = 128 * 1024,
      .window = window,
      .dnums = dnums,
      .feature_group_count = 1};
  auto thunk =
      ConvolutionThunk::Create(Thunk::ThunkInfo(), desc, operand_slices,
                               result_slices, result_slices.back().slice,
                               /*devices_per_host=*/1);
  TF_CHECK_OK(thunk.status());
  return std::move(thunk).value();
}

std::unique_ptr<RaggedAllToAllThunk> CreateRaggedAllToAllThunk(
    const BufferAllocation& alloc0, const BufferAllocation& alloc1,
    int64_t num_replicas = 2,
    bool use_multi_gpu_barrier_with_nccl_in_one_shot_kernel = true,
    std::optional<int64_t> fast_interconnect_slice_size_override =
        std::nullopt) {
  ReplicaGroup group;
  for (int64_t i = 0; i < num_replicas; ++i) {
    group.add_replica_ids(i);
  }
  RaggedAllToAllConfig config;
  config.config.operand_element_type = {F32, F32, S32, S32, S32, S32};
  config.config.replica_groups = {group};
  config.config.group_mode =
      CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA;
  config.num_total_updates = 1;
  config.num_input_rows = 4;
  config.num_row_elements = 4;
  config.one_shot_kernel_enabled = true;
  config.use_multi_gpu_barrier_with_nccl_in_one_shot_kernel =
      use_multi_gpu_barrier_with_nccl_in_one_shot_kernel;
  config.fast_interconnect_slice_size_override =
      fast_interconnect_slice_size_override;

  Shape data_shape = ShapeUtil::MakeShape(F32, {4, 4});
  Shape meta_shape = ShapeUtil::MakeShape(S32, {num_replicas});
  BufferAllocation::Slice slice0(&alloc0, 0, 16 * 4);
  BufferAllocation::Slice slice1(&alloc1, 0, 16 * 4);

  std::vector<CollectiveThunk::Buffer> buffers;
  buffers.push_back({16, {slice0, data_shape}, {slice0, data_shape}});
  buffers.push_back({16, {slice1, data_shape}, {slice1, data_shape}});
  for (int i = 0; i < 4; ++i) {
    buffers.push_back(
        {num_replicas, {slice0, meta_shape}, {slice1, meta_shape}});
  }

  return std::make_unique<RaggedAllToAllThunk>(
      Thunk::ThunkInfo(), config, std::move(buffers),
      /*devices_per_host=*/num_replicas);
}

std::unique_ptr<AsyncStartThunk> WrapInAsyncStartThunk(
    std::unique_ptr<Thunk> start_thunk) {
  static std::atomic<uint64_t> next_id{1};
  ThunkSequence sequence;
  sequence.push_back(std::move(start_thunk));
  Thunk::ThunkInfo thunk_info;
  thunk_info.thunk_id = ThunkId(next_id.fetch_add(1));
  return std::make_unique<AsyncStartThunk>(thunk_info, CommunicationStreamId(0),
                                           std::move(sequence),
                                           /*devices_per_host=*/1);
}

std::unique_ptr<AsyncStartThunk> WrapInLocalityDomainAsyncStartThunk(
    std::unique_ptr<Thunk> nested_thunk, uint64_t locality_domain_id) {
  static std::atomic<uint64_t> next_id{1000};
  ThunkSequence sequence;
  sequence.push_back(std::move(nested_thunk));
  Thunk::ThunkInfo thunk_info;
  thunk_info.thunk_id =
      ThunkId(next_id.fetch_add(1, std::memory_order_relaxed));
  return std::make_unique<AsyncStartThunk>(
      thunk_info, LocalityDomainStreamId(locality_domain_id),
      std::move(sequence), /*devices_per_host=*/1);
}

std::unique_ptr<AsyncDoneThunk> CreateAllGatherDoneThunk(Thunk* start_thunk) {
  auto async_execution =
      static_cast<const AsyncStartThunk*>(start_thunk)->async_execution();
  return std::make_unique<AsyncDoneThunk>(Thunk::ThunkInfo(),
                                          std::move(async_execution));
}

std::unique_ptr<WhileThunk> CreateWhileThunk(
    ThunkSequence condition_thunks, ThunkSequence body_thunks,
    const BufferAllocation& alloc,
    std::optional<int64_t> trip_count = std::nullopt) {
  BufferAllocation::Slice slice(&alloc, 0, 1024);

  return std::make_unique<WhileThunk>(
      Thunk::ThunkInfo(), slice, std::move(condition_thunks),
      std::move(body_thunks), trip_count, /*devices_per_host=*/1);
}

std::unique_ptr<ConditionalThunk> CreateConditionalThunk(
    std::vector<ThunkSequence> branch_thunks) {
  BufferAllocation alloc(0, 1024, 0);
  BufferAllocation::Slice slice(&alloc, 0, 1024);
  Shape shape = ShapeUtil::MakeShape(S32, {});

  return std::make_unique<ConditionalThunk>(
      Thunk::ThunkInfo(), ShapedSlice{slice, shape}, std::move(branch_thunks),
      /*devices_per_host=*/1);
}

std::unique_ptr<CuDnnThunk> CreateCuDnnThunk(const BufferAllocation& alloc0) {
  BufferAllocation::Slice slice0(&alloc0, 0, 1024);
  return std::make_unique<CuDnnThunk>(
      /*fingerprint=*/"fingerprint", Thunk::ThunkInfo(),
      /*args=*/
      std::vector<ShapedSlice>{{slice0, ShapeUtil::MakeShape(F32, {256})}},
      /*output_args=*/std::vector<bool>{true});
}

std::unique_ptr<PartitionIdThunk> CreatePartitionIdThunk(
    const BufferAllocation& alloc0) {
  BufferAllocation::Slice slice0(&alloc0, 0, 1024);
  return std::make_unique<PartitionIdThunk>(Thunk::ThunkInfo(), slice0);
}

std::unique_ptr<CustomCallThunk> CreateSelectKThunk(
    const BufferAllocation& alloc_in, const BufferAllocation& alloc_out_val,
    const BufferAllocation& alloc_out_idx,
    const BufferAllocation& alloc_scratch, int64_t batch_size = 1,
    int64_t num_elements = 4096, int64_t k = 32, bool use_pdl = false) {
  BufferAllocation::Slice slice_in(&alloc_in, 0, alloc_in.size());
  BufferAllocation::Slice slice_out_val(&alloc_out_val, 0,
                                        alloc_out_val.size());
  BufferAllocation::Slice slice_out_idx(&alloc_out_idx, 0,
                                        alloc_out_idx.size());
  BufferAllocation::Slice slice_scratch(&alloc_scratch, 0,
                                        alloc_scratch.size());

  std::vector<NullableShapedSlice> operands = {
      ShapedSlice{slice_in,
                  ShapeUtil::MakeShape(F32, {batch_size, num_elements})},
  };
  std::vector<NullableShapedSlice> results = {
      ShapedSlice{slice_out_val, ShapeUtil::MakeShape(F32, {batch_size, k})},
      ShapedSlice{slice_out_idx, ShapeUtil::MakeShape(S32, {batch_size, k})},
      ShapedSlice{slice_scratch,
                  ShapeUtil::MakeShape(U8, {alloc_scratch.size()})},
  };

  auto thunk = CustomCallThunk::Create(
      Thunk::ThunkInfo(), std::string(kTopKCustomCallTarget),
      std::move(operands), std::move(results), /*attributes=*/{},
      /*called_computation=*/nullptr, "CUDA", se::GpuComputeCapability(),
      /*execution_state=*/nullptr,
      /*cpu_target_machine_options=*/std::nullopt, use_pdl);
  CHECK_OK(thunk.status());
  return std::move(*thunk);
}

class FakeErrorAllocator : public ThunkPassBufferAllocator {
 public:
  absl::StatusOr<BufferAllocation*> NewEmptyAllocation(int64_t size) override {
    return absl::InternalError("FakeErrorAllocator: Allocation failed");
  }
};

TEST(CommandBufferConversionPassTest, ConvertsToCommandBufferThunk) {
  ThunkSequence thunks;

  // Create a CopyThunk
  BufferAllocation alloc0(0, 1024, 0);
  thunks.push_back(CreateCopyThunk(alloc0));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);

  se::DeviceDescription device_info =
      CudaDeviceInfoWithVersion(se::SemanticVersion{12, 3, 0});
  FakeErrorAllocator allocator;

  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);

  // CopyThunk should be converted to a CommandBufferThunk, because it is
  // supported in command buffers. The expected transformation is:
  // SequentialThunk(CopyThunk) ->
  // SequentialThunk(CommandBufferThunk(CopyThunk))
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));

  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));
  EXPECT_THAT(thunks[0]->thunk_info().profile_annotation, "command_buffer_0");

  const auto& thunks_in_command_buffer =
      static_cast<const CommandBufferThunk*>(thunks[0].get())
          ->thunks()
          ->thunks();
  EXPECT_THAT(thunks_in_command_buffer, ThunkKindsAre(Thunk::kCopy));
}

TEST(CommandBufferConversionPassTest, ChecksKnownCudaVersions) {
  const struct {
    se::SemanticVersion runtime_version;
    se::SemanticVersion driver_version;
    bool should_convert;
  } test_cases[] = {
      {{0, 0, 0}, {0, 0, 0}, true},    {{0, 0, 0}, {12, 2, 0}, false},
      {{0, 0, 0}, {12, 3, 0}, true},   {{12, 2, 0}, {0, 0, 0}, false},
      {{12, 2, 0}, {12, 2, 0}, false}, {{12, 2, 0}, {12, 3, 0}, false},
      {{12, 3, 0}, {0, 0, 0}, true},   {{12, 3, 0}, {12, 2, 0}, false},
      {{12, 3, 0}, {12, 3, 0}, true},
  };
  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);

  for (const auto& test_case : test_cases) {
    SCOPED_TRACE(testing::Message() << "runtime=" << test_case.runtime_version
                                    << ", driver=" << test_case.driver_version);
    BufferAllocation alloc0(0, 1024, 0);
    ThunkSequence thunks;
    thunks.push_back(CreateCopyThunk(alloc0));
    se::DeviceDescription device_info =
        CudaDeviceInfoWithVersion(test_case.runtime_version);
    device_info.set_driver_version(test_case.driver_version);
    FakeErrorAllocator allocator;
    CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                     /*slice_size=*/0);

    ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                         device_info, allocator),
                IsOkAndHolds(test_case.should_convert));
    EXPECT_THAT(thunks,
                ThunkKindsAre(test_case.should_convert ? Thunk::kCommandBuffer
                                                       : Thunk::kCopy));
  }
}

TEST(CommandBufferConversionPassTest, ForwardsCommandBufferTelemetryFlag) {
  // The pass forwards both flags as is; whether the CUDA versions support
  // telemetry is decided at runtime by
  // `CommandBuffer::SupportsNodeAnnotations`.
  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);

  for (bool telemetry : {false, true}) {
    for (bool during_profiling : {false, true}) {
      SCOPED_TRACE(absl::StrCat("telemetry=", telemetry,
                                ", during_profiling=", during_profiling));
      debug_options.set_xla_gpu_enable_command_buffer_telemetry(telemetry);
      debug_options.set_xla_enable_command_buffers_during_profiling(
          during_profiling);

      BufferAllocation alloc0(0, 1024, 0);
      ThunkSequence thunks;
      thunks.push_back(CreateCopyThunk(alloc0));
      FakeErrorAllocator allocator;
      CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                       /*slice_size=*/0);
      ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                           TestGpuDeviceInfo::RTXA6000DeviceInfo(), allocator),
                  IsOkAndHolds(true));
      ASSERT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));
      const auto& thunk = static_cast<const CommandBufferThunk&>(*thunks[0]);
      EXPECT_EQ(thunk.IsCommandBufferTelemetryEnabled(), telemetry);
      EXPECT_EQ(thunk.IsEnabledDuringProfiling(), during_profiling);
    }
  }
}

TEST(CommandBufferConversionPassTest,
     ConvertsSelectKThunkToCommandBufferThunk) {
  ThunkSequence thunks;

  constexpr int64_t kBatchSize = 1;
  constexpr int64_t kNumElements = 4096;
  constexpr int64_t kTopK = 32;
  constexpr size_t kScratchSize = 32 * 1024 * 1024;

  BufferAllocation alloc_in(0, kBatchSize * kNumElements * sizeof(float), 0);
  BufferAllocation alloc_out_val(1, kBatchSize * kTopK * sizeof(float), 0);
  BufferAllocation alloc_out_idx(2, kBatchSize * kTopK * sizeof(int32_t), 0);
  BufferAllocation alloc_scratch(3, kScratchSize, 0);

  thunks.push_back(CreateSelectKThunk(alloc_in, alloc_out_val, alloc_out_idx,
                                      alloc_scratch, kBatchSize, kNumElements,
                                      kTopK, /*use_pdl=*/true));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::CUSTOM_CALL);

  se::DeviceDescription device_info =
      CudaDeviceInfoWithVersion(se::SemanticVersion{12, 3, 0});
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);

  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));

  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));
  const auto* command_buffer_thunk =
      static_cast<const CommandBufferThunk*>(thunks[0].get());
  const auto& thunks_in_command_buffer =
      command_buffer_thunk->thunks()->thunks();
  EXPECT_THAT(thunks_in_command_buffer, ThunkKindsAre(Thunk::kCustomCall));
  EXPECT_THAT(thunks.ToString(/*indent=*/0),
              ::testing::HasSubstr("kCustomCall, use_pdl=true"));
}

TEST(CommandBufferConversionPassTest,
     DoesNotConvertSelectKThunkWhenCustomCallDisabled) {
  ThunkSequence thunks;

  constexpr int64_t kBatchSize = 1;
  constexpr int64_t kNumElements = 4096;
  constexpr int64_t kTopK = 32;
  constexpr size_t kScratchSize = 32 * 1024 * 1024;

  BufferAllocation alloc_in(0, kBatchSize * kNumElements * sizeof(float), 0);
  BufferAllocation alloc_out_val(1, kBatchSize * kTopK * sizeof(float), 0);
  BufferAllocation alloc_out_idx(2, kBatchSize * kTopK * sizeof(int32_t), 0);
  BufferAllocation alloc_scratch(3, kScratchSize, 0);

  thunks.push_back(CreateSelectKThunk(alloc_in, alloc_out_val, alloc_out_idx,
                                      alloc_scratch, kBatchSize, kNumElements,
                                      kTopK));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  // Only enable FUSION, leaving CUSTOM_CALL disabled.
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);

  se::DeviceDescription device_info =
      CudaDeviceInfoWithVersion(se::SemanticVersion{12, 3, 0});
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);

  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(false));

  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCustomCall));
}

TEST(CommandBufferConversionPassTest,
     ConvertsDynamicSliceFusionV2ThunkToCommandBufferThunk) {
  ThunkSequence thunks;

  BufferAllocation src_alloc(0, sizeof(int32_t) * 16, 0);
  BufferAllocation dst_alloc(1, sizeof(int32_t) * 4, 0);
  thunks.push_back(CreateDynamicSliceFusionV2Thunk(
      src_alloc, dst_alloc,
      CreateDsfConfig(/*loop_index=*/std::nullopt, /*byte_offset=*/0,
                      /*byte_stride=*/0)));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(
      DebugOptions::DYNAMIC_SLICE_FUSION);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);

  se::DeviceDescription device_info =
      CudaDeviceInfoWithVersion(se::SemanticVersion{12, 9, 0});
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);

  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));

  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));
  const auto* command_buffer_thunk =
      static_cast<const CommandBufferThunk*>(thunks[0].get());
  EXPECT_THAT(command_buffer_thunk->thunks()->thunks(),
              ThunkKindsAre(Thunk::kDynamicSliceFusion));
}

TEST(CommandBufferConversionPassTest,
     DoesNotConvertDynamicSliceFusionV2ThunkBeforeCuda129) {
  ThunkSequence thunks;

  BufferAllocation src_alloc(0, sizeof(int32_t) * 16, 0);
  BufferAllocation dst_alloc(1, sizeof(int32_t) * 4, 0);
  thunks.push_back(CreateDynamicSliceFusionV2Thunk(
      src_alloc, dst_alloc,
      CreateDsfConfig(/*loop_index=*/std::nullopt, /*byte_offset=*/0,
                      /*byte_stride=*/0)));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(
      DebugOptions::DYNAMIC_SLICE_FUSION);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);

  se::DeviceDescription device_info =
      CudaDeviceInfoWithVersion(se::SemanticVersion{12, 8, 0});
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);

  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(false));
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kDynamicSliceFusion));
}

TEST(CommandBufferConversionPassTest,
     DoesNotConvertDynamicSliceFusionV2ThunkWithVerifyOffsets) {
  ThunkSequence thunks;

  BufferAllocation src_alloc(0, sizeof(int32_t) * 16, 0);
  BufferAllocation dst_alloc(1, sizeof(int32_t) * 4, 0);
  thunks.push_back(CreateDynamicSliceFusionV2Thunk(
      src_alloc, dst_alloc,
      CreateDsfConfig(/*loop_index=*/std::nullopt, /*byte_offset=*/0,
                      /*byte_stride=*/0),
      /*verify_offsets=*/true));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(
      DebugOptions::DYNAMIC_SLICE_FUSION);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);

  se::DeviceDescription device_info =
      CudaDeviceInfoWithVersion(se::SemanticVersion{12, 9, 0});
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);

  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(false));
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kDynamicSliceFusion));
}

TEST(CommandBufferConversionPassTest, PartiallyConvertsToCommandBufferThunk) {
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);

  ThunkSequence thunks;

  // Create a {CopyThunk, CublasLtMatmulThunk, CopyThunk}
  BufferAllocation alloc0(0, 1024, 0);
  BufferAllocation alloc1(1, 16 * 4, 0);
  thunks.push_back(CreateCopyThunk(alloc0));
  thunks.push_back(CreateCublasLtMatmulThunk(alloc1));
  thunks.push_back(CreateCopyThunk(alloc0));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();

  // Enable only FUSION, which means CublasLtMatmulThunk should not be
  // converted.
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
  se::DeviceDescription device_info =
      CudaDeviceInfoWithVersion(se::SemanticVersion{12, 3, 0});
  FakeErrorAllocator allocator;

  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));

  // Expected transformation: (Copy, CublasLtMatmul, Copy) ->
  // (CommandBuffer(Copy), CublasLtMatmul, CommandBuffer(Copy))
  EXPECT_THAT(thunks,
              ThunkKindsAre(Thunk::kCommandBuffer, Thunk::kCublasLtMatmul,
                            Thunk::kCommandBuffer));

  // Check the content of the first command buffer thunk
  auto* command_buffer_thunk0 =
      dynamic_cast<const CommandBufferThunk*>(thunks[0].get());
  ASSERT_NE(command_buffer_thunk0, nullptr);
  const auto& thunks_in_command_buffer0 =
      command_buffer_thunk0->thunks()->thunks();
  EXPECT_THAT(thunks_in_command_buffer0, ThunkKindsAre(Thunk::kCopy));

  // Check the content of the second command buffer thunk
  auto* command_buffer_thunk1 =
      dynamic_cast<const CommandBufferThunk*>(thunks[2].get());
  ASSERT_NE(command_buffer_thunk1, nullptr);
  const auto& thunks_in_command_buffer1 =
      command_buffer_thunk1->thunks()->thunks();
  EXPECT_THAT(thunks_in_command_buffer1, ThunkKindsAre(Thunk::kCopy));
}

TEST(CommandBufferConversionPassTest, ConvertConvolutionAndGemmThunks) {
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);

  ThunkSequence thunks;

  // Create a {CopyThunk, KernelThunk, CublasLtMatmulThunk, ConvolutionThunk}
  BufferAllocation alloc0(0, 1024, 0);
  BufferAllocation alloc1(1, 2048, 0);
  BufferAllocation alloc2(2, 2048, 0);
  thunks.push_back(CreateCopyThunk(alloc0));
  thunks.push_back(CreateKernelThunk(alloc2));
  thunks.push_back(CreateCublasLtMatmulThunk(alloc1));
  thunks.push_back(CreateConvolutionThunk(alloc0));

  DebugOptions debug_options;

  // Enable FUSION, CONVOLUTION and CUBLASLT.
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::CONVOLUTION);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::CUBLASLT);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;

  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));

  // Expected transformation: Convert all 4 thunks into command buffer
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));

  const auto* command_buffer_thunk =
      static_cast<const CommandBufferThunk*>(thunks[0].get());
  const auto& thunks_in_command_buffer =
      command_buffer_thunk->thunks()->thunks();
  EXPECT_THAT(thunks_in_command_buffer,
              ThunkKindsAre(Thunk::kCopy, Thunk::kKernel,
                            Thunk::kCublasLtMatmul, Thunk::kConvolution));

  static const absl::NoDestructor<absl::flat_hash_map<Thunk::Kind, bool>>
      kExpectedRequiresWarmup({
          {Thunk::kCopy, false},
          {Thunk::kKernel, false},
          {Thunk::kCublasLtMatmul, false},
          {Thunk::kConvolution, true},
      });
  size_t num_commands = 0;
  EXPECT_THAT(command_buffer_thunk->WalkCommands([&](const Command* command) {
    ++num_commands;
    auto it = kExpectedRequiresWarmup->find(command->kind());
    if (it == kExpectedRequiresWarmup->end()) {
      ADD_FAILURE() << "No requires_warmup expectation for "
                    << Thunk::KindToString(command->kind());
    } else {
      EXPECT_EQ(command->requires_warmup(), it->second)
          << Thunk::KindToString(command->kind());
    }
    return absl::OkStatus();
  }),
              IsOk());
  EXPECT_EQ(num_commands, kExpectedRequiresWarmup->size());
}

TEST(CommandBufferConversionPassTest, ConvertsAsyncPairToCommandBuffer) {
  ThunkSequence thunks;
  // Create a start thunk
  BufferAllocation alloc0(1, 16 * 4, 0);
  BufferAllocation alloc1(1, 16 * 4, 0);
  thunks.push_back(WrapInAsyncStartThunk(CreateAllGatherThunk(alloc0, alloc1)));

  // Create a done thunk
  thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));

  // Expected transformation:
  // SequentialThunk(AsyncStartThunk, AsyncDoneThunk) ->
  // SequentialThunk(CommandBufferThunk(AsyncStartThunk,
  // AsyncDoneThunk))
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));

  const auto* command_buffer_thunk =
      static_cast<const CommandBufferThunk*>(thunks[0].get());
  const auto& thunks_in_command_buffer =
      command_buffer_thunk->thunks()->thunks();
  EXPECT_THAT(thunks_in_command_buffer,
              ThunkKindsAre(Thunk::kAsyncStart, Thunk::kAsyncDone));
}

TEST(CommandBufferConversionPassTest,
     CountsCommandBufferSizeInsideAsyncStartForMinGraphSize) {
  ThunkSequence thunks;
  BufferAllocation alloc0(0, 1024, 0);

  ThunkSequence nested_sequence;
  for (int i = 0; i < 4; ++i) {
    nested_sequence.push_back(CreateCopyThunk(alloc0));
  }
  Thunk::ThunkInfo thunk_info;
  thunk_info.thunk_id = ThunkId(999);
  thunks.push_back(std::make_unique<AsyncStartThunk>(
      thunk_info, ComputationStreamId(1), std::move(nested_sequence),
      /*devices_per_host=*/1));
  thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  // Top-level sequence only has 2 thunks (AsyncStart, AsyncDone), but
  // CountCommandBufferSize counts the 4 nested CopyThunks = 4.
  debug_options.set_xla_gpu_graph_min_graph_size(4);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));
}

TEST(CommandBufferConversionPassTest,
     ConvertsCollectiveGroupThunkToCommandBuffer) {
  ThunkSequence thunks;
  BufferAllocation alloc0(1, 16 * 4, 0);
  BufferAllocation alloc1(1, 16 * 4, 0);

  ThunkSequence grouped_thunks;
  grouped_thunks.push_back(CreateAllGatherThunk(alloc0, alloc1));
  grouped_thunks.push_back(CreateAllGatherThunk(alloc0, alloc1));

  auto group_thunk = std::make_unique<CollectiveGroupThunk>(
      Thunk::ThunkInfo(), Thunk::kGroup, std::move(grouped_thunks));
  EXPECT_EQ(group_thunk->buffer_uses().size(), 4);

  Thunk::ThunkInfo start_info;
  start_info.thunk_id = ThunkId(1001);
  ThunkSequence async_seq;
  async_seq.push_back(std::move(group_thunk));
  thunks.push_back(std::make_unique<AsyncStartThunk>(
      start_info, CommunicationStreamId(0), std::move(async_seq),
      /*devices_per_host=*/1));
  thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));
}

TEST(CommandBufferConversionPassTest,
     DontConvertCollectiveGroupThunkIfNestedThunkNotConvertible) {
  ThunkSequence thunks;
  BufferAllocation alloc0(1, 16 * 4, 0);
  BufferAllocation alloc1(1, 16 * 4, 0);
  BufferAllocation alloc2(0, 1024, 0);

  ThunkSequence grouped_thunks;
  grouped_thunks.push_back(CreateAllGatherThunk(alloc0, alloc1));
  grouped_thunks.push_back(CreateCopyThunk(alloc2));

  auto group_thunk = std::make_unique<CollectiveGroupThunk>(
      Thunk::ThunkInfo(), Thunk::kGroup, std::move(grouped_thunks));

  Thunk::ThunkInfo start_info;
  start_info.thunk_id = ThunkId(1001);
  ThunkSequence async_seq;
  async_seq.push_back(std::move(group_thunk));
  thunks.push_back(std::make_unique<AsyncStartThunk>(
      start_info, CommunicationStreamId(0), std::move(async_seq),
      /*devices_per_host=*/1));
  thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(false));
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kAsyncStart, Thunk::kAsyncDone));
}

TEST(CommandBufferConversionPassTest,
     ConvertsLocalityDomainAsyncPairToOneChildGraphCommand) {
  ThunkSequence thunks;
  BufferAllocation allocation(0, 1024, 0);
  thunks.push_back(WrapInLocalityDomainAsyncStartThunk(
      CreateCopyThunk(allocation), /*locality_domain_id=*/1));
  thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(
      static_cast<int64_t>(thunks.size()) + 1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
  // In LHS scheduling the done joins through stream frontiers and adds no
  // command, so the whole region is the single child-graph command.
  debug_options.set_xla_gpu_command_buffer_scheduling_mode(DebugOptions::LHS);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));
  ASSERT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));

  const auto* command_buffer =
      static_cast<const CommandBufferThunk*>(thunks.front().get());
  std::vector<Thunk::Kind> command_kinds;
  std::vector<std::string> commands;
  ASSERT_OK(command_buffer->WalkCommands([&](const Command* command) {
    command_kinds.push_back(command->kind());
    commands.push_back(command->ToString(0));
    return absl::OkStatus();
  }));
  EXPECT_THAT(command_kinds, ElementsAre(Thunk::kAsyncStart, Thunk::kCopy));
  EXPECT_THAT(commands.front(),
              ::testing::StartsWith("stream=locality_domain_stream[1]"));
}

TEST(CommandBufferConversionPassTest,
     ConvertsCompatibleFfiInLocalityDomainBelowMinimumGraphSize) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CustomCallThunk> custom_call,
                       CreateFfiCustomCallThunk(kLocalityCompatibleFfiName));

  ThunkSequence thunks;
  thunks.push_back(WrapInLocalityDomainAsyncStartThunk(
      std::move(custom_call), /*locality_domain_id=*/1));
  thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(100);
  ASSERT_GT(debug_options.xla_gpu_graph_min_graph_size(),
            static_cast<int64_t>(thunks.size()));
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::CUSTOM_CALL);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));
  ASSERT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));

  const auto* command_buffer =
      static_cast<const CommandBufferThunk*>(thunks.front().get());
  EXPECT_THAT(command_buffer->thunks()->thunks(),
              ThunkKindsAre(Thunk::kAsyncStart, Thunk::kAsyncDone));
}

TEST(CommandBufferConversionPassTest,
     LeavesIncompatibleFfiLocalityDomainForOpByOpExecution) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CustomCallThunk> custom_call,
                       CreateFfiCustomCallThunk(kLocalityIncompatibleFfiName));

  ThunkSequence thunks;
  thunks.push_back(WrapInLocalityDomainAsyncStartThunk(
      std::move(custom_call), /*locality_domain_id=*/1));
  thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::CUSTOM_CALL);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  EXPECT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(false));
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kAsyncStart, Thunk::kAsyncDone));
}

TEST(CommandBufferConversionPassTest,
     LeavesLocalityDomainControlFlowForOpByOpExecution) {
  BufferAllocation allocation(0, 1024, 0);
  ThunkSequence condition_thunks;
  condition_thunks.push_back(CreateCopyThunk(allocation));
  ThunkSequence body_thunks;
  body_thunks.push_back(CreateCopyThunk(allocation));

  ThunkSequence thunks;
  thunks.push_back(WrapInLocalityDomainAsyncStartThunk(
      CreateWhileThunk(std::move(condition_thunks), std::move(body_thunks),
                       allocation),
      /*locality_domain_id=*/1));
  thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::WHILE);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  EXPECT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(false));
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kAsyncStart, Thunk::kAsyncDone));
}

TEST(CommandBufferConversionPassTest, RejectsUnpairedLocalityDomainAsyncStart) {
  ThunkSequence thunks;
  BufferAllocation allocation(0, 1024, 0);
  thunks.push_back(WrapInLocalityDomainAsyncStartThunk(
      CreateCopyThunk(allocation), /*locality_domain_id=*/1));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  EXPECT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     ::testing::HasSubstr("Unpaired")));
}

TEST(CommandBufferConversionPassTest,
     RejectsLocalityDomainAsyncDoneBeforeStart) {
  ThunkSequence thunks;
  BufferAllocation allocation(0, 1024, 0);
  auto start = WrapInLocalityDomainAsyncStartThunk(CreateCopyThunk(allocation),
                                                   /*locality_domain_id=*/1);
  auto done = CreateAllGatherDoneThunk(start.get());
  thunks.push_back(std::move(done));
  thunks.push_back(std::move(start));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  EXPECT_THAT(
      pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr, device_info,
               allocator),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             ::testing::HasSubstr("precedes its start")));
}

TEST(CommandBufferConversionPassTest, RejectsNestedLocalityDomainAsyncRegion) {
  BufferAllocation allocation(0, 1024, 0);
  ThunkSequence nested;
  nested.push_back(WrapInLocalityDomainAsyncStartThunk(
      CreateCopyThunk(allocation), /*locality_domain_id=*/1));
  nested.push_back(CreateAllGatherDoneThunk(nested.back().get()));

  Thunk::ThunkInfo outer_info;
  outer_info.thunk_id = ThunkId(2000);
  auto outer = std::make_unique<AsyncStartThunk>(
      outer_info, ComputationStreamId(0), std::move(nested),
      /*devices_per_host=*/1);
  auto outer_done = CreateAllGatherDoneThunk(outer.get());
  ThunkSequence thunks;
  thunks.push_back(std::move(outer));
  thunks.push_back(std::move(outer_done));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  EXPECT_THAT(
      pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr, device_info,
               allocator),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             ::testing::HasSubstr("Nested locality-domain")));
}

TEST(CommandBufferConversionPassTest,
     RejectsNumericAsyncRegionInsideLocalityDomain) {
  BufferAllocation allocation(0, 1024, 0);
  ThunkSequence numeric_body;
  numeric_body.push_back(CreateCopyThunk(allocation));

  Thunk::ThunkInfo numeric_info;
  numeric_info.thunk_id = ThunkId(3000);
  auto numeric_start = std::make_unique<AsyncStartThunk>(
      numeric_info, ComputationStreamId(0), std::move(numeric_body),
      /*devices_per_host=*/1);
  auto numeric_done = CreateAllGatherDoneThunk(numeric_start.get());

  ThunkSequence locality_body;
  locality_body.push_back(std::move(numeric_start));
  locality_body.push_back(std::move(numeric_done));
  Thunk::ThunkInfo locality_info;
  locality_info.thunk_id = ThunkId(3001);
  auto locality_start = std::make_unique<AsyncStartThunk>(
      locality_info, LocalityDomainStreamId(1), std::move(locality_body),
      /*devices_per_host=*/1);
  auto locality_done = CreateAllGatherDoneThunk(locality_start.get());

  ThunkSequence thunks;
  thunks.push_back(std::move(locality_start));
  thunks.push_back(std::move(locality_done));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  EXPECT_THAT(
      pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr, device_info,
               allocator),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          ::testing::AllOf(::testing::HasSubstr("contains nested async start"),
                           ::testing::HasSubstr("computation_stream[0]"))));
}

TEST(CommandBufferConversionPassTest,
     RejectsLocalityDomainAsyncRegionInsideDynamicSliceUnderAsync) {
  constexpr int64_t kSrcBytes = sizeof(int32_t) * 16;
  constexpr int64_t kSliceBytes = sizeof(int32_t) * 4;
  BufferAllocation src_alloc(/*index=*/0, kSrcBytes, /*color=*/0);
  BufferAllocation dst_alloc(/*index=*/1, kSliceBytes, /*color=*/0);

  std::vector<BufferAllocation> embedded_allocations;
  embedded_allocations.reserve(2);
  embedded_allocations.emplace_back(/*index=*/0, kSliceBytes, /*color=*/0);
  BufferAllocation::Slice embedded_src(&embedded_allocations.back(), 0,
                                       kSliceBytes);
  embedded_allocations.emplace_back(/*index=*/1, kSliceBytes, /*color=*/0);
  BufferAllocation::Slice embedded_dst(&embedded_allocations.back(), 0,
                                       kSliceBytes);

  Shape src_shape = ShapeUtil::MakeShape(S32, {16});
  Shape slice_shape = ShapeUtil::MakeShape(S32, {4});
  auto embedded_copy = std::make_unique<DeviceToDeviceCopyThunk>(
      Thunk::ThunkInfo(), ShapedSlice{embedded_src, slice_shape},
      ShapedSlice{embedded_dst, slice_shape}, kSliceBytes);
  ThunkSequence embedded_thunks;
  embedded_thunks.push_back(WrapInLocalityDomainAsyncStartThunk(
      std::move(embedded_copy), /*locality_domain_id=*/1));
  embedded_thunks.push_back(
      CreateAllGatherDoneThunk(embedded_thunks.back().get()));

  auto dynamic_slice = std::make_unique<DynamicSliceFusionV2Thunk>(
      Thunk::ThunkInfo(),
      std::vector<DynamicSliceFusion::Parameter>{
          {0, src_shape, slice_shape,
           CreateDsfConfig(/*loop_index=*/std::nullopt, /*byte_offset=*/0,
                           /*byte_stride=*/0)}},
      std::vector<DynamicSliceFusion::Result>{
          {std::nullopt, 0, slice_shape, slice_shape}},
      std::vector<BufferAllocation::Slice>{
          BufferAllocation::Slice(&src_alloc, 0, kSrcBytes)},
      std::vector<BufferAllocation::Slice>{
          BufferAllocation::Slice(&dst_alloc, 0, kSliceBytes)},
      std::move(embedded_allocations), std::move(embedded_thunks),
      /*verify_offsets=*/false);

  ThunkSequence outer_body;
  outer_body.push_back(std::move(dynamic_slice));
  Thunk::ThunkInfo outer_info;
  outer_info.thunk_id = ThunkId(3002);
  auto outer_start = std::make_unique<AsyncStartThunk>(
      outer_info, ComputationStreamId(0), std::move(outer_body),
      /*devices_per_host=*/1);
  auto outer_done = CreateAllGatherDoneThunk(outer_start.get());

  ThunkSequence thunks;
  thunks.push_back(std::move(outer_start));
  thunks.push_back(std::move(outer_done));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  EXPECT_THAT(
      pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr, device_info,
               allocator),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             ::testing::HasSubstr("Nested locality-domain")));
}

TEST(CommandBufferConversionPassTest,
     DontConvertAsyncsIfNonConvertibleThunkInBetween) {
  ThunkSequence thunks;
  // Create a start thunk
  BufferAllocation alloc0(1, 16 * 4, 0);
  BufferAllocation alloc1(1, 16 * 4, 0);
  thunks.push_back(WrapInAsyncStartThunk(CreateAllGatherThunk(alloc0, alloc1)));

  // Create a non-convertible thunk
  BufferAllocation alloc2(0, 1024, 0);
  thunks.push_back(CreateCopyThunk(alloc2));

  // Create a done thunk
  thunks.push_back(CreateAllGatherDoneThunk(thunks[0].get()));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  // Expected no transformation, because there is a non-convertible thunk in
  // between the asyncs.
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(false));
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kAsyncStart, Thunk::kCopy,
                                    Thunk::kAsyncDone));
}

TEST(CommandBufferConversionPassTest, ConvertCrossedAsyncs) {
  ThunkSequence thunks;
  // Create start thunk A
  BufferAllocation alloc0(1, 16 * 4, 0);
  BufferAllocation alloc1(1, 16 * 4, 0);
  thunks.push_back(WrapInAsyncStartThunk(CreateAllGatherThunk(alloc0, alloc1)));
  // Create start thunk B
  thunks.push_back(WrapInAsyncStartThunk(CreateAllGatherThunk(alloc0, alloc1)));
  // Create a done thunk A
  thunks.push_back(CreateAllGatherDoneThunk(thunks[0].get()));
  // Create a done thunk B
  thunks.push_back(CreateAllGatherDoneThunk(thunks[1].get()));

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES);

  FakeErrorAllocator allocator;
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));

  // Expected transformation: Convert all 4 thunks into command buffer
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));

  const auto* command_buffer_thunk =
      static_cast<const CommandBufferThunk*>(thunks[0].get());
  const auto& thunks_in_command_buffer =
      command_buffer_thunk->thunks()->thunks();
  EXPECT_THAT(thunks_in_command_buffer,
              ThunkKindsAre(Thunk::kAsyncStart, Thunk::kAsyncStart,
                            Thunk::kAsyncDone, Thunk::kAsyncDone));
}

TEST(CommandBufferConversionPassTest, ConvertNestedAsyncs) {
  ThunkSequence thunks;
  // Create start thunk A
  BufferAllocation alloc0(1, 16 * 4, 0);
  BufferAllocation alloc1(1, 16 * 4, 0);
  thunks.push_back(WrapInAsyncStartThunk(CreateAllGatherThunk(alloc0, alloc1)));
  // Create start thunk B
  thunks.push_back(WrapInAsyncStartThunk(CreateAllGatherThunk(alloc0, alloc1)));
  // Create a done thunk B
  thunks.push_back(CreateAllGatherDoneThunk(thunks[0].get()));
  // Create a convertible thunk C
  BufferAllocation alloc2(1, 16 * 4, 0);
  thunks.push_back(CreatePartitionIdThunk(alloc2));
  // Create a done thunk A
  thunks.push_back(CreateAllGatherDoneThunk(thunks[1].get()));

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::CUBLAS);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);

  FakeErrorAllocator allocator;
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));

  // Expected transformation: Convert all 5 thunks into command buffer
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));

  const auto* command_buffer_thunk =
      static_cast<const CommandBufferThunk*>(thunks[0].get());
  const auto& thunks_in_command_buffer =
      command_buffer_thunk->thunks()->thunks();
  EXPECT_THAT(
      thunks_in_command_buffer,
      ThunkKindsAre(Thunk::kAsyncStart, Thunk::kAsyncStart, Thunk::kAsyncDone,
                    Thunk::kPartitionId, Thunk::kAsyncDone));
}

TEST(CommandBufferConversionPassTest, DontConvertAsyncsIfUnpairedStart) {
  ThunkSequence thunks;
  // Convertible CopyThunk in the beginning
  BufferAllocation alloc0(0, 1024, 0);
  thunks.push_back(CreateCopyThunk(alloc0));

  // Start A Thunk
  BufferAllocation alloc1(1, 16 * 4, 0);
  BufferAllocation alloc2(1, 16 * 4, 0);
  thunks.push_back(WrapInAsyncStartThunk(CreateAllGatherThunk(alloc1, alloc2)));

  // Start B Thunk
  thunks.push_back(WrapInAsyncStartThunk(CreateAllGatherThunk(alloc1, alloc2)));

  // Done A Thunk
  thunks.push_back(CreateAllGatherDoneThunk(thunks[1].get()));

  // Another convertible CopyThunk
  thunks.push_back(CreateCopyThunk(alloc0));

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);

  FakeErrorAllocator allocator;
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));

  // Expected transformation: {Copy, AsyncStart0, AsyncStart1,
  // AsyncDone0, Copy} -> {CommandBuffer(Copy), AsyncStart0,
  // AsyncStart1, AsyncDone0, CommandBuffer(Copy)}
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer, Thunk::kAsyncStart,
                                    Thunk::kAsyncStart, Thunk::kAsyncDone,
                                    Thunk::kCommandBuffer));

  const auto* command_buffer_thunk0 =
      static_cast<const CommandBufferThunk*>(thunks[0].get());
  const auto& thunks_in_command_buffer0 =
      command_buffer_thunk0->thunks()->thunks();
  EXPECT_THAT(thunks_in_command_buffer0, ThunkKindsAre(Thunk::kCopy));

  const auto* command_buffer_thunk4 =
      static_cast<const CommandBufferThunk*>(thunks[4].get());
  const auto& thunks_in_command_buffer4 =
      command_buffer_thunk4->thunks()->thunks();
  EXPECT_THAT(thunks_in_command_buffer4, ThunkKindsAre(Thunk::kCopy));
}

TEST(CommandBufferConversionPassTest, ConvertsAsyncPairsMixedWithOtherThunks) {
  ThunkSequence thunks;
  // Create a start thunk
  BufferAllocation alloc0(1, 16 * 4, 0);
  BufferAllocation alloc1(1, 16 * 4, 0);
  thunks.push_back(WrapInAsyncStartThunk(CreateAllGatherThunk(alloc0, alloc1)));

  // Create a done thunk
  thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));

  // Convertible thunk in the middle
  BufferAllocation alloc2(0, 1024, 0);
  thunks.push_back(CreateCopyThunk(alloc2));

  // Create a start thunk
  thunks.push_back(WrapInAsyncStartThunk(CreateAllGatherThunk(alloc0, alloc1)));

  // Create a done thunk
  thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));

  // Expected transformation:
  // SequentialThunk(AsyncStartThunk0, AsyncDoneThunk0, CopyThunk,
  // AsyncStartThunk1, AsyncDoneThunk1) ->
  // SequentialThunk(CommandBufferThunk(/*The same sequence of thunks*/))
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));

  const auto* command_buffer_thunk =
      static_cast<const CommandBufferThunk*>(thunks[0].get());
  const auto& thunks_in_command_buffer =
      command_buffer_thunk->thunks()->thunks();
  EXPECT_THAT(thunks_in_command_buffer,
              ThunkKindsAre(Thunk::kAsyncStart, Thunk::kAsyncDone, Thunk::kCopy,
                            Thunk::kAsyncStart, Thunk::kAsyncDone));
}

TEST(CommandBufferConversionPassTest, DontConvertIfNotMinGraphSize) {
  ThunkSequence thunks;

  BufferAllocation alloc0(0, 1024, 0);
  thunks.push_back(CreateCopyThunk(alloc0));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
  debug_options.set_xla_gpu_graph_min_graph_size(2);

  se::DeviceDescription device_info =
      CudaDeviceInfoWithVersion(se::SemanticVersion{12, 3, 0});
  FakeErrorAllocator allocator;

  ASSERT_EQ(thunks.size(), 1);

  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);

  // The size of the sequence is less than the min graph size, so it should not
  // be converted to a command buffer.
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(false));
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCopy));
}

TEST(CommandBufferConversionPassTest, ConvertWhileThunk) {
  if (GetPlatformName() == "ROCM") {
    GTEST_SKIP() << "Not supported on ROCm";
  }
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);

  ThunkSequence thunks;

  // Create condition and branch sequences
  ThunkSequence condition_thunks;
  BufferAllocation alloc0(0, 1024, 0);
  condition_thunks.push_back(CreateCopyThunk(alloc0));

  ThunkSequence body_thunks;
  BufferAllocation alloc1(1, 16 * 4, 0);
  body_thunks.push_back(CreateCublasLtMatmulThunk(alloc1));

  // Create a while thunk
  BufferAllocation alloc2(0, 1024, 0);
  thunks.push_back(CreateWhileThunk(std::move(condition_thunks),
                                    std::move(body_thunks), alloc2));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();

  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::WHILE);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::CUBLASLT);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  ASSERT_EQ(thunks.size(), 1);

  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));

  // Expected transformation: (While({Copy}, {CublasLtMatmul})) ->
  // (CommandBuffer(While({Copy}, {CublasLtMatmul})))
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));

  // Check the content of the command buffer thunk
  auto* command_buffer_thunk =
      dynamic_cast<const CommandBufferThunk*>(thunks[0].get());
  ASSERT_NE(command_buffer_thunk, nullptr);
  const auto& thunks_in_command_buffer =
      command_buffer_thunk->thunks()->thunks();
  EXPECT_THAT(thunks_in_command_buffer, ThunkKindsAre(Thunk::kWhile));
  auto* while_thunk_transformed =
      dynamic_cast<const WhileThunk*>(thunks_in_command_buffer[0].get());
  ASSERT_NE(while_thunk_transformed, nullptr);
  EXPECT_THAT(while_thunk_transformed->condition_executor().thunks(),
              ThunkKindsAre(Thunk::kCopy));
  EXPECT_THAT(while_thunk_transformed->body_executor().thunks(),
              ThunkKindsAre(Thunk::kCublasLtMatmul));
}

TEST(CommandBufferConversionPassTest,
     ConvertWhileThunkWithLoopDependentDynamicSliceFusionV2WhenUnrolled) {
  if (GetPlatformName() == "ROCM") {
    GTEST_SKIP() << "Not supported on ROCm";
  }

  ThunkSequence thunks;

  ThunkSequence condition_thunks;

  ThunkSequence body_thunks;
  BufferAllocation src_alloc(0, sizeof(int32_t) * 16, 0);
  BufferAllocation dst_alloc(1, sizeof(int32_t) * 4, 0);
  body_thunks.push_back(CreateDynamicSliceFusionV2Thunk(
      src_alloc, dst_alloc,
      CreateDsfConfig(/*loop_index=*/0, /*byte_offset=*/0,
                      /*byte_stride=*/sizeof(int32_t) * 4)));

  BufferAllocation condition_result_alloc(2, 1024, 0);
  thunks.push_back(CreateWhileThunk(std::move(condition_thunks),
                                    std::move(body_thunks),
                                    condition_result_alloc,
                                    /*trip_count=*/2));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.set_xla_gpu_command_buffer_unroll_loops(true);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::WHILE);
  debug_options.add_xla_gpu_enable_command_buffer(
      DebugOptions::DYNAMIC_SLICE_FUSION);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);

  se::DeviceDescription device_info =
      CudaDeviceInfoWithVersion(se::SemanticVersion{12, 9, 0});
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);

  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));

  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));
  const auto* command_buffer_thunk =
      static_cast<const CommandBufferThunk*>(thunks[0].get());
  const auto& thunks_in_command_buffer =
      command_buffer_thunk->thunks()->thunks();
  EXPECT_THAT(thunks_in_command_buffer, ThunkKindsAre(Thunk::kWhile));
  const auto* while_thunk =
      static_cast<const WhileThunk*>(thunks_in_command_buffer[0].get());
  EXPECT_THAT(while_thunk->body_executor().thunks(),
              ThunkKindsAre(Thunk::kDynamicSliceFusion));
}

TEST(CommandBufferConversionPassTest,
     ConvertsBodyOfWhileThunkWithLoopDependentDynSliceFusionV2WhenNotUnrolled) {
  if (GetPlatformName() == "ROCM") {
    GTEST_SKIP() << "Not supported on ROCm";
  }

  ThunkSequence thunks;

  ThunkSequence condition_thunks;

  ThunkSequence body_thunks;
  BufferAllocation src_alloc(0, sizeof(int32_t) * 16, 0);
  BufferAllocation dst_alloc(1, sizeof(int32_t) * 4, 0);
  body_thunks.push_back(CreateDynamicSliceFusionV2Thunk(
      src_alloc, dst_alloc,
      CreateDsfConfig(/*loop_index=*/0, /*byte_offset=*/0,
                      /*byte_stride=*/sizeof(int32_t) * 4)));

  BufferAllocation condition_result_alloc(2, 1024, 0);
  thunks.push_back(CreateWhileThunk(std::move(condition_thunks),
                                    std::move(body_thunks),
                                    condition_result_alloc,
                                    /*trip_count=*/2));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.set_xla_gpu_command_buffer_unroll_loops(false);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::WHILE);
  debug_options.add_xla_gpu_enable_command_buffer(
      DebugOptions::DYNAMIC_SLICE_FUSION);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);

  se::DeviceDescription device_info =
      CudaDeviceInfoWithVersion(se::SemanticVersion{12, 9, 0});
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);

  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));

  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kWhile));
  const auto* while_thunk = static_cast<const WhileThunk*>(thunks[0].get());
  const auto& body_thunks_after_pass = while_thunk->body_executor().thunks();
  EXPECT_THAT(body_thunks_after_pass, ThunkKindsAre(Thunk::kCommandBuffer));
  const auto* command_buffer_thunk =
      static_cast<const CommandBufferThunk*>(body_thunks_after_pass[0].get());
  EXPECT_THAT(command_buffer_thunk->thunks()->thunks(),
              ThunkKindsAre(Thunk::kDynamicSliceFusion));
}

TEST(CommandBufferConversionPassTest,
     DontConvertConditionalThunkWithNonConvertibleBranch) {
  // Check that if a branch of a conditional thunk is not convertible, the
  // conditional thunk is not convertible either, but the branches are attempted
  // to be converted independently.
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);

  ThunkSequence thunks;

  // Create branch sequences
  ThunkSequence branch0_thunks;
  BufferAllocation alloc0(0, 1024, 0);
  branch0_thunks.push_back(CreateCopyThunk(alloc0));

  ThunkSequence branch1_thunks;
  BufferAllocation alloc1(1, 16 * 4, 0);
  BufferAllocation alloc2(1, 16 * 4, 0);
  BufferAllocation alloc3(1, 16 * 4, 0);
  branch1_thunks.push_back(CreateAllGatherThunk(alloc1, alloc2));
  branch1_thunks.push_back(CreateCopyThunk(alloc3));

  // Create a conditional thunk
  std::vector<ThunkSequence> branch_thunks;
  branch_thunks.push_back(std::move(branch0_thunks));
  branch_thunks.push_back(std::move(branch1_thunks));

  thunks.push_back(CreateConditionalThunk(std::move(branch_thunks)));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();

  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::CONDITIONAL);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  ASSERT_EQ(thunks.size(), 1);

  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));

  // Expected transformation is: kConditional({kCopy}, {kAllGather, kCopy})
  // -> kConditional(kCommandBuffer(kCopy), {kAllGather,
  // kCommandBuffer(kCopy)}).
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kConditional));
  auto* conditional_thunk =
      dynamic_cast<const ConditionalThunk*>(thunks[0].get());
  ASSERT_NE(conditional_thunk, nullptr);
  EXPECT_THAT(conditional_thunk->branch_executors()[0].thunks(),
              ThunkKindsAre(Thunk::kCommandBuffer));
  EXPECT_THAT(conditional_thunk->branch_executors()[1].thunks(),
              ThunkKindsAre(Thunk::kAllGather, Thunk::kCommandBuffer));
}

TEST(CommandBufferConversionPassTest, ConvertWhileThunkWithAsyncPair) {
  if (GetPlatformName() == "ROCM") {
    GTEST_SKIP() << "Not supported on ROCm";
  }
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);

  ThunkSequence thunks;

  // Create condition and branch sequences
  ThunkSequence condition_thunks;
  BufferAllocation alloc0(0, 1024, 0);
  condition_thunks.push_back(CreateCopyThunk(alloc0));

  ThunkSequence body_thunks;
  BufferAllocation alloc1(1, 16 * 4, 0);
  BufferAllocation alloc2(1, 16 * 4, 0);
  body_thunks.push_back(
      WrapInAsyncStartThunk(CreateAllGatherThunk(alloc1, alloc2)));
  body_thunks.push_back(CreateCopyThunk(alloc0));
  body_thunks.push_back(CreateAllGatherDoneThunk(body_thunks[0].get()));

  // Create a while thunk
  BufferAllocation alloc3(0, 1024, 0);
  thunks.push_back(CreateWhileThunk(std::move(condition_thunks),
                                    std::move(body_thunks), alloc3));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();

  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::WHILE);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  ASSERT_EQ(thunks.size(), 1);

  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));

  // Expected transformation: (While({Copy}, {AsyncStart, Copy,
  // AsyncDone})) -> (CommandBuffer(While({Copy}, {AsyncStart, Copy,
  // AsyncDone})))
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));

  // Check the content of the command buffer thunk
  auto* command_buffer_thunk =
      dynamic_cast<const CommandBufferThunk*>(thunks[0].get());
  ASSERT_NE(command_buffer_thunk, nullptr);
  const auto& thunks_in_command_buffer =
      command_buffer_thunk->thunks()->thunks();
  EXPECT_THAT(thunks_in_command_buffer, ThunkKindsAre(Thunk::kWhile));
  auto* while_thunk_transformed =
      dynamic_cast<const WhileThunk*>(thunks_in_command_buffer[0].get());
  ASSERT_NE(while_thunk_transformed, nullptr);
  EXPECT_THAT(while_thunk_transformed->condition_executor().thunks(),
              ThunkKindsAre(Thunk::kCopy));
  EXPECT_THAT(
      while_thunk_transformed->body_executor().thunks(),
      ThunkKindsAre(Thunk::kAsyncStart, Thunk::kCopy, Thunk::kAsyncDone));
}

TEST(CommandBufferConversionPassTest, ConvertsCuDnnThunkToCommandBufferThunk) {
  ThunkSequence thunks;

  // Create a CuDnnThunk
  BufferAllocation alloc0(0, 1024, 0);
  thunks.push_back(CreateCuDnnThunk(alloc0));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::CUDNN);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;

  ASSERT_EQ(thunks.size(), 1);

  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);

  // The expected transformation is: SequentialThunk(CuDnnThunk) ->
  // SequentialThunk(CommandBufferThunk(CuDnnThunk))
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));

  const auto* command_buffer_thunk =
      static_cast<const CommandBufferThunk*>(thunks[0].get());

  const auto& thunks_in_command_buffer =
      command_buffer_thunk->thunks()->thunks();
  EXPECT_THAT(thunks_in_command_buffer, ThunkKindsAre(Thunk::kCuDnn));
}

TEST(CommandBufferConversionPassTest, ConvertTheBodyOfWhileThunk) {
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);

  ThunkSequence thunks;

  // Create condition and branch sequences
  ThunkSequence condition_thunks;
  BufferAllocation alloc0(0, 1024, 0);
  condition_thunks.push_back(CreateCopyThunk(alloc0));

  ThunkSequence body_thunks;
  BufferAllocation alloc1(1, 16 * 4, 0);
  BufferAllocation alloc2(1, 16 * 4, 0);
  BufferAllocation alloc3(1, 16 * 4, 0);
  // Add one non-convertible thunk to the body.
  body_thunks.push_back(CreateAllGatherThunk(alloc1, alloc2));
  body_thunks.push_back(CreateCublasLtMatmulThunk(alloc3));

  // Create a while thunk
  BufferAllocation alloc4(0, 1024, 0);
  thunks.push_back(CreateWhileThunk(std::move(condition_thunks),
                                    std::move(body_thunks), alloc4));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();

  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::WHILE);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::CUBLASLT);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  ASSERT_EQ(thunks.size(), 1);

  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));

  // While thunk is not converted itself, because it has a non-convertible thunk
  // in its body, but the body is partially converted. Expected transformation:
  // (While({Copy}, {AllGatherStart,CublasLtMatmul})) ->
  // ((While({Copy}, {AllGatherStart, CommandBuffer(CublasLtMatmul))})))
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kWhile));

  // Check the content of the while thunk
  auto* while_thunk = dynamic_cast<const WhileThunk*>(thunks[0].get());
  ASSERT_NE(while_thunk, nullptr);
  const auto& thunks_in_while_thunk_body =
      while_thunk->body_executor().thunks();
  EXPECT_THAT(thunks_in_while_thunk_body,
              ThunkKindsAre(Thunk::kAllGather, Thunk::kCommandBuffer));
  auto* command_buffer_thunk = dynamic_cast<const CommandBufferThunk*>(
      thunks_in_while_thunk_body[1].get());
  ASSERT_NE(command_buffer_thunk, nullptr);
  const auto& thunks_in_command_buffer =
      command_buffer_thunk->thunks()->thunks();
  EXPECT_THAT(thunks_in_command_buffer, ThunkKindsAre(Thunk::kCublasLtMatmul));
}

TEST(CommandBufferConversionPassTest, ConvertAsyncStartDonePair) {
  ThunkSequence thunks;

  // Create AsyncStartThunk with an empty nested sequence.
  auto start_thunk = std::make_unique<AsyncStartThunk>(
      Thunk::ThunkInfo(), ComputationStreamId(0), ThunkSequence{},
      /*devices_per_host=*/1);
  auto async_execution = start_thunk->async_execution();
  thunks.push_back(std::move(start_thunk));

  // Create AsyncDoneThunk paired with the start thunk.
  thunks.Emplace<AsyncDoneThunk>(Thunk::ThunkInfo(), async_execution);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  DebugOptions debug_options;
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);

  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));
}

TEST(CommandBufferConversionPassTest,
     DontConvertAsyncStartDoneIfNonConvertibleThunkInBetween) {
  ThunkSequence thunks;

  // Create AsyncStartThunk with an empty nested sequence.
  auto start_thunk = std::make_unique<AsyncStartThunk>(
      Thunk::ThunkInfo(), ComputationStreamId(0), ThunkSequence{},
      /*devices_per_host=*/1);
  auto async_execution = start_thunk->async_execution();
  thunks.push_back(std::move(start_thunk));

  // Create a non-convertible thunk in between.
  BufferAllocation alloc0(0, 1024, 0);
  thunks.push_back(CreateCopyThunk(alloc0));

  // Create AsyncDoneThunk paired with the start thunk.
  thunks.Emplace<AsyncDoneThunk>(Thunk::ThunkInfo(), async_execution);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  DebugOptions debug_options;
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES);

  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  // Expected no transformation, because there is a non-convertible thunk in
  // between the async start and done.
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(false));
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kAsyncStart, Thunk::kCopy,
                                    Thunk::kAsyncDone));
}

TEST(CommandBufferConversionPassTest,
     CollectivesFilterAllowsMatchingCollective) {
  ThunkSequence thunks;
  BufferAllocation alloc0(1, 16 * 4, 0);
  BufferAllocation alloc1(1, 16 * 4, 0);
  thunks.push_back(WrapInAsyncStartThunk(CreateAllGatherThunk(alloc0, alloc1)));
  thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES);
  debug_options.clear_xla_gpu_enable_collectives_command_buffer_filter();
  debug_options.add_xla_gpu_enable_collectives_command_buffer_filter(
      DebugOptions::ALLGATHER);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));
}

TEST(CommandBufferConversionPassTest,
     CollectivesFilterBlocksNonMatchingCollective) {
  ThunkSequence thunks;
  BufferAllocation alloc0(1, 16 * 4, 0);
  BufferAllocation alloc1(1, 16 * 4, 0);
  thunks.push_back(WrapInAsyncStartThunk(CreateAllGatherThunk(alloc0, alloc1)));
  thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES);
  debug_options.clear_xla_gpu_enable_collectives_command_buffer_filter();
  // Filter only allows ALLREDUCE, so ALLGATHER should be blocked.
  debug_options.add_xla_gpu_enable_collectives_command_buffer_filter(
      DebugOptions::ALLREDUCE);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(false));
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kAsyncStart, Thunk::kAsyncDone));
}

TEST(CommandBufferConversionPassTest, CollectivesFilterDefaultsToAll) {
  ThunkSequence thunks;
  BufferAllocation alloc0(1, 16 * 4, 0);
  BufferAllocation alloc1(1, 16 * 4, 0);
  thunks.push_back(WrapInAsyncStartThunk(CreateAllGatherThunk(alloc0, alloc1)));
  thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES);
  // Default filter should contain ALLCOLLECTIVES, enabling the conversion.

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/0);
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));
}

TEST(CommandBufferConversionPassTest,
     ConvertsSymmetricRaggedAllToAllThunkWithCollectivesKernel) {
  ThunkSequence thunks;
  BufferAllocation alloc0(1, 16 * 4, 0);
  BufferAllocation alloc1(1, 16 * 4, 0);
  thunks.push_back(WrapInAsyncStartThunk(CreateRaggedAllToAllThunk(
      alloc0, alloc1, /*num_replicas=*/16,
      /*use_multi_gpu_barrier_with_nccl_in_one_shot_kernel=*/true,
      /*fast_interconnect_slice_size_override=*/16)));
  thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(
      DebugOptions::COLLECTIVES_KERNEL);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/4,
                                   /*slice_size=*/0);
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));

  const auto* command_buffer_thunk =
      dynamic_cast<const CommandBufferThunk*>(thunks[0].get());
  ASSERT_NE(command_buffer_thunk, nullptr);
  int num_commands = 0;
  EXPECT_THAT(command_buffer_thunk->WalkCommands([&](const Command* command) {
    ++num_commands;
    EXPECT_FALSE(command->IsTracedCommand());
    EXPECT_FALSE(command->requires_update_on_initialize());
    EXPECT_FALSE(command->requires_warmup());
    return absl::OkStatus();
  }),
              IsOk());
  EXPECT_EQ(num_commands, 1);
}

TEST(CommandBufferConversionPassTest,
     ConvertsNonSymmetricRaggedAllToAllThunkWithCollectives) {
  BufferAllocation alloc0(1, 16 * 4, 0);
  BufferAllocation alloc1(1, 16 * 4, 0);
  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/2,
                                   /*slice_size=*/0);

  // With only COLLECTIVES_KERNEL enabled, non-symmetric RaggedAllToAllThunk
  // is not converted.
  {
    ThunkSequence thunks;
    thunks.push_back(WrapInAsyncStartThunk(CreateRaggedAllToAllThunk(
        alloc0, alloc1, /*num_replicas=*/2,
        /*use_multi_gpu_barrier_with_nccl_in_one_shot_kernel=*/false)));
    thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));

    DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
    debug_options.set_xla_gpu_graph_min_graph_size(1);
    debug_options.clear_xla_gpu_enable_command_buffer();
    debug_options.add_xla_gpu_enable_command_buffer(
        DebugOptions::COLLECTIVES_KERNEL);

    ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                         device_info, allocator),
                IsOkAndHolds(false));
    EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kAsyncStart, Thunk::kAsyncDone));
  }

  // With COLLECTIVES enabled, non-symmetric RaggedAllToAllThunk is converted.
  {
    ThunkSequence thunks;
    thunks.push_back(WrapInAsyncStartThunk(CreateRaggedAllToAllThunk(
        alloc0, alloc1, /*num_replicas=*/2,
        /*use_multi_gpu_barrier_with_nccl_in_one_shot_kernel=*/false)));
    thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));

    DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
    debug_options.set_xla_gpu_graph_min_graph_size(1);
    debug_options.clear_xla_gpu_enable_command_buffer();
    debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES);

    ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                         device_info, allocator),
                IsOkAndHolds(true));
    EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));

    const auto* command_buffer_thunk =
        dynamic_cast<const CommandBufferThunk*>(thunks[0].get());
    ASSERT_NE(command_buffer_thunk, nullptr);
    int num_commands = 0;
    EXPECT_THAT(command_buffer_thunk->WalkCommands([&](const Command* command) {
      ++num_commands;
      EXPECT_TRUE(command->IsTracedCommand());
      EXPECT_TRUE(command->requires_update_on_initialize());
      EXPECT_TRUE(command->requires_warmup());
      return absl::OkStatus();
    }),
                IsOk());
    EXPECT_EQ(num_commands, 1);
  }
}

TEST(CommandBufferConversionPassTest,
     DoesNotConvertCrossSliceRaggedAllToAllThunk) {
  ThunkSequence thunks;
  BufferAllocation alloc0(1, 16 * 4, 0);
  BufferAllocation alloc1(1, 16 * 4, 0);
  thunks.push_back(WrapInAsyncStartThunk(CreateRaggedAllToAllThunk(
      alloc0, alloc1, /*num_replicas=*/16,
      /*use_multi_gpu_barrier_with_nccl_in_one_shot_kernel=*/true,
      /*fast_interconnect_slice_size_override=*/8)));
  thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(
      DebugOptions::COLLECTIVES_KERNEL);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/4,
                                   /*slice_size=*/0);
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(false));
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kAsyncStart, Thunk::kAsyncDone));
}

TEST(CommandBufferConversionPassTest, UsesSliceSizeForRaggedAllToAll) {
  BufferAllocation alloc0(1, 16 * 4, 0);
  BufferAllocation alloc1(1, 16 * 4, 0);
  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(
      DebugOptions::COLLECTIVES_KERNEL);
  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;

  // Without a slice size override the pass uses `slice_size` to decide
  // whether the collective stays within a fast-interconnect domain.
  auto make_thunks = [&] {
    ThunkSequence thunks;
    thunks.push_back(WrapInAsyncStartThunk(CreateRaggedAllToAllThunk(
        alloc0, alloc1, /*num_replicas=*/16,
        /*use_multi_gpu_barrier_with_nccl_in_one_shot_kernel=*/true,
        /*fast_interconnect_slice_size_override=*/std::nullopt)));
    thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));
    return thunks;
  };

  {
    ThunkSequence thunks = make_thunks();
    CommandBufferConversionPass pass("test", /*devices_in_process=*/4,
                                     /*slice_size=*/8);
    ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                         device_info, allocator),
                IsOkAndHolds(false));
    EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kAsyncStart, Thunk::kAsyncDone));
  }

  {
    ThunkSequence thunks = make_thunks();
    CommandBufferConversionPass pass("test", /*devices_in_process=*/4,
                                     /*slice_size=*/16);
    ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                         device_info, allocator),
                IsOkAndHolds(true));
    EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer));
  }
}

TEST(CommandBufferConversionPassTest,
     DoesNotConvertCollectiveKernelsWithExplicitLaunchOrdering) {
  ThunkSequence thunks;
  BufferAllocation alloc0(1, 16 * 4, 0);
  BufferAllocation alloc1(1, 16 * 4, 0);
  thunks.push_back(WrapInAsyncStartThunk(CreateRaggedAllToAllThunk(
      alloc0, alloc1, /*num_replicas=*/16,
      /*use_multi_gpu_barrier_with_nccl_in_one_shot_kernel=*/true,
      /*fast_interconnect_slice_size_override=*/16)));
  thunks.push_back(CreateAllGatherDoneThunk(thunks.back().get()));

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(
      DebugOptions::COLLECTIVES_KERNEL);
  debug_options.set_xla_gpu_experimental_explicit_launch_ordering(true);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/4,
                                   /*slice_size=*/0);
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(false));
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kAsyncStart, Thunk::kAsyncDone));
}

TEST(CommandBufferConversionPassTest, SplitsCommandBuffersByMaxGraphSize) {
  BufferAllocation alloc0(0, 1024, 0);
  ThunkSequence thunks;
  for (int i = 0; i < 5; ++i) {
    thunks.push_back(CreateCopyThunk(alloc0));
  }

  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(2);
  debug_options.set_xla_gpu_graph_max_graph_size(2);
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/1);
  ASSERT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              IsOkAndHolds(true));
  // The last copy stays a thunk because it is below the min graph size.
  EXPECT_THAT(thunks, ThunkKindsAre(Thunk::kCommandBuffer,
                                    Thunk::kCommandBuffer, Thunk::kCopy));
}

TEST(CommandBufferConversionPassTest, RejectsMaxGraphSizeBelowMinGraphSize) {
  ThunkSequence thunks;
  DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  debug_options.set_xla_gpu_graph_min_graph_size(3);
  debug_options.set_xla_gpu_graph_max_graph_size(2);

  se::DeviceDescription device_info = TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  FakeErrorAllocator allocator;
  CommandBufferConversionPass pass("test", /*devices_in_process=*/1,
                                   /*slice_size=*/1);
  EXPECT_THAT(pass.Run(&thunks, debug_options, /*hlo_module=*/nullptr,
                       device_info, allocator),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  ::testing::HasSubstr("xla_gpu_graph_max_graph_size")));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
