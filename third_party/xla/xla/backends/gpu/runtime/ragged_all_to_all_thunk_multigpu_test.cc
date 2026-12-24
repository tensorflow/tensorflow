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

// Multi-GPU integration tests for RaggedAllToAllThunk command-buffer Record().
// Requires two GPUs and CUDA 12.9+ driver/toolkit for CreateChildCommand /
// UpdateChildCommand support.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/collective_clique_requests.h"
#include "xla/backends/gpu/runtime/collective_cliques.h"
#include "xla/backends/gpu/runtime/collective_memory.h"
#include "xla/backends/gpu/runtime/collective_memory_cache.h"
#include "xla/backends/gpu/runtime/collective_memory_requests.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/backends/gpu/runtime/collective_thunk.h"
#include "xla/backends/gpu/runtime/collective_thunk_multigpu_test_utils.h"
#include "xla/backends/gpu/runtime/gpu_executable_run_options.h"
#include "xla/backends/gpu/runtime/ragged_all_to_all_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk_test_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/runtime/device_id.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/device_assignment.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/service_executable_run_options.h"
#include "xla/service/shaped_slice.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/memory_space.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

static constexpr int kNumDevices = 2;

// Symmetric-memory ragged all-to-all synchronizes through the cross-device
// barrier. The barrier kernel reads peer pointers out of an NCCL symmetric
// memory window, which has no RCCL equivalent on ROCm.
static constexpr absl::string_view kNoCrossDeviceBarrierSkipReason =
    "Test requires the NCCL-backed cross-device barrier, which is unavailable "
    "on ROCm";
static constexpr int64_t kNumUpdates = 4;
static constexpr int64_t kNumInputRows = 4;
static constexpr int64_t kNumRowElements = 1;
static constexpr int64_t kNumElements = kNumInputRows * kNumRowElements;
static constexpr int64_t kNumBuffers = 6;

static RaggedAllToAllConfig MakeConfig(bool use_symmetric_memory = false) {
  ReplicaGroup replica_group;
  for (int i = 0; i < kNumDevices; ++i) {
    replica_group.add_replica_ids(i);
  }

  RaggedAllToAllConfig config;
  config.config.operand_element_type = {F32, F32, S64, S64, S64, S64};
  config.config.replica_groups = {replica_group};
  config.config.group_mode = COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA;
  config.num_total_updates = kNumUpdates;
  config.num_input_rows = kNumInputRows;
  config.num_row_elements = kNumRowElements;
  config.one_shot_kernel_enabled = true;
  config.use_multi_gpu_barrier_with_nccl_in_one_shot_kernel =
      use_symmetric_memory;
  config.allow_fallback_to_nccl = false;
  return config;
}

static CollectiveThunk::Buffer MakeBuffer(const BufferAllocation& allocation,
                                          PrimitiveType element_type,
                                          int64_t element_count) {
  Shape shape = ShapeUtil::MakeShape(element_type, {element_count});
  ShapedSlice slice{BufferAllocation::Slice(
                        &allocation, 0, ShapeUtil::ByteSizeOfElements(shape)),
                    shape};
  return CollectiveThunk::Buffer{.element_count = element_count,
                                 .source_buffer = slice,
                                 .destination_buffer = slice,
                                 .source_memory_space = 0,
                                 .destination_memory_space = 0};
}

static std::vector<BufferAllocation> MakeThunkBufferAllocations() {
  std::vector<BufferAllocation> allocations;
  allocations.reserve(kNumBuffers);
  allocations.emplace_back(/*index=*/0, sizeof(float) * kNumElements,
                           /*color=*/0);
  allocations.emplace_back(/*index=*/1, sizeof(float) * kNumElements,
                           /*color=*/0);
  for (int i = 2; i < kNumBuffers; ++i) {
    allocations.emplace_back(i, sizeof(int64_t) * kNumUpdates, /*color=*/0);
  }
  return allocations;
}

static RaggedAllToAllThunk MakeThunk(
    const std::vector<BufferAllocation>& allocations,
    bool use_symmetric_memory = false) {
  std::vector<CollectiveThunk::Buffer> buffers;
  buffers.reserve(kNumBuffers);
  buffers.push_back(MakeBuffer(allocations[0], F32, kNumElements));
  buffers.push_back(MakeBuffer(allocations[1], F32, kNumElements));
  for (int i = 2; i < kNumBuffers; ++i) {
    buffers.push_back(MakeBuffer(allocations[i], S64, kNumUpdates));
  }
  return RaggedAllToAllThunk(Thunk::ThunkInfo(),
                             MakeConfig(use_symmetric_memory),
                             std::move(buffers), kNumDevices);
}

struct DeviceTestSlot : CollectiveThunkMultiGpuTestState {
  ~DeviceTestSlot() { thunk_params.reset(); }

  std::unique_ptr<BufferAllocations> create_allocs;
  std::unique_ptr<BufferAllocations> update_allocs;
  CollectiveMemoryCache memory_cache{kNumDevices};
  std::optional<CollectiveMemory> create_collective_memory;
  std::optional<CollectiveMemory> update_collective_memory;
};

static std::vector<int64_t> DeviceBufferSizes() {
  std::vector<int64_t> buffer_sizes;
  buffer_sizes.reserve(kNumBuffers);
  buffer_sizes.push_back(static_cast<int64_t>(sizeof(float)) * kNumElements);
  buffer_sizes.push_back(static_cast<int64_t>(sizeof(float)) * kNumElements);
  for (int i = 2; i < kNumBuffers; ++i) {
    buffer_sizes.push_back(static_cast<int64_t>(sizeof(int64_t)) * kNumUpdates);
  }
  return buffer_sizes;
}

static std::vector<BufferAllocation::Index> AllAllocationIndices() {
  std::vector<BufferAllocation::Index> indices;
  indices.reserve(kNumBuffers);
  for (int i = 0; i < kNumBuffers; ++i) {
    indices.push_back(i);
  }
  return indices;
}

static std::vector<float> InputValues(int device_ordinal, int phase) {
  std::vector<float> values(kNumElements);
  for (int i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>(phase * 100 + device_ordinal * 10 + i);
  }
  return values;
}

static std::vector<int64_t> OutputOffsets(int device_ordinal) {
  int64_t base = 2 * device_ordinal;
  return {base, base + 1, base, base + 1};
}

static std::vector<float> ExpectedValues(int device_ordinal, int phase) {
  std::vector<float> rank0 = InputValues(/*device_ordinal=*/0, phase);
  std::vector<float> rank1 = InputValues(/*device_ordinal=*/1, phase);
  if (device_ordinal == 0) {
    return {rank0[0], rank0[1], rank1[0], rank1[1]};
  }
  return {rank0[2], rank0[3], rank1[2], rank1[3]};
}

static absl::Status WriteBuffer(se::Stream& stream,
                                se::DeviceAddressBase buffer,
                                const std::vector<int64_t>& data) {
  ABSL_RETURN_IF_ERROR(
      stream.Memcpy(&buffer, data.data(), data.size() * sizeof(int64_t)));
  return absl::OkStatus();
}

static absl::Status PrepareInputs(
    se::Stream& stream, absl::Span<const se::DeviceAddressBase> buffers,
    int device_ordinal, int phase) {
  ABSL_RETURN_IF_ERROR(
      FillDeviceBuffer(stream, buffers[0], InputValues(device_ordinal, phase)));
  ABSL_RETURN_IF_ERROR(FillDeviceBuffer(stream, buffers[1],
                                   std::vector<float>(kNumElements, -1.0f)));
  ABSL_RETURN_IF_ERROR(
      WriteBuffer(stream, buffers[2], std::vector<int64_t>{0, 1, 2, 3}));
  ABSL_RETURN_IF_ERROR(
      WriteBuffer(stream, buffers[3], std::vector<int64_t>{1, 1, 1, 1}));
  ABSL_RETURN_IF_ERROR(
      WriteBuffer(stream, buffers[4], OutputOffsets(device_ordinal)));
  ABSL_RETURN_IF_ERROR(
      WriteBuffer(stream, buffers[5], std::vector<int64_t>{1, 1, 1, 1}));
  return stream.BlockHostUntilDone();
}

static absl::Status VerifyOutput(se::Stream& stream,
                                 se::DeviceAddressBase buffer,
                                 int device_ordinal, int phase) {
  ABSL_ASSIGN_OR_RETURN(std::vector<float> output,
                   ReadDeviceBuffer(stream, buffer, kNumElements));
  std::vector<float> expected = ExpectedValues(device_ordinal, phase);
  for (int i = 0; i < output.size(); ++i) {
    if (output[i] != expected[i]) {
      return absl::InternalError(
          absl::StrFormat("device %d output[%d] = %g, expected %g",
                          device_ordinal, i, output[i], expected[i]));
    }
  }
  return absl::OkStatus();
}

static absl::Status SetupDeviceSlot(int device_ordinal, DeviceTestSlot& slot,
                                    RaggedAllToAllThunk& thunk,
                                    const DeviceAssignment& device_assignment) {
  std::vector<int64_t> buffer_sizes = DeviceBufferSizes();
  slot.device_ordinal = device_ordinal;
  slot.executor = GetGpuExecutor(device_ordinal);
  ABSL_ASSIGN_OR_RETURN(slot.stream, slot.executor->CreateStream());
  slot.allocator =
      std::make_unique<se::StreamExecutorAddressAllocator>(slot.executor);

  slot.create_buffers.clear();
  slot.update_buffers.clear();
  slot.create_buffers.reserve(buffer_sizes.size());
  slot.update_buffers.reserve(buffer_sizes.size());
  for (int64_t size : buffer_sizes) {
    se::DeviceAddressBase create_buffer = slot.executor->Allocate(
        size, static_cast<int64_t>(se::MemorySpace::kCollective));
    if (create_buffer.is_null()) {
      return absl::InternalError(
          absl::StrFormat("failed to allocate %d collective bytes on device %d",
                          size, device_ordinal));
    }
    slot.create_buffers.push_back(create_buffer);

    se::DeviceAddressBase update_buffer = slot.executor->Allocate(
        size, static_cast<int64_t>(se::MemorySpace::kCollective));
    if (update_buffer.is_null()) {
      return absl::InternalError(
          absl::StrFormat("failed to allocate %d collective bytes on device %d",
                          size, device_ordinal));
    }
    slot.update_buffers.push_back(update_buffer);
  }

  GpuExecutableRunOptions::DeviceIdMap id_map;
  for (int i = 0; i < kNumDevices; ++i) {
    id_map[LocalDeviceId(i)] = GlobalDeviceId(i);
  }
  slot.gpu_run_options.set_gpu_global_device_ids(std::move(id_map));
  slot.run_options.mutable_run_options()->set_stream(slot.stream.get());
  slot.run_options.mutable_run_options()->set_device_assignment(
      &device_assignment);
  slot.run_options.mutable_run_options()->set_gpu_executable_run_options(
      &slot.gpu_run_options);
  slot.run_options.mutable_run_options()->set_local_device_count(kNumDevices);

  ABSL_ASSIGN_OR_RETURN(
      CollectiveParams params,
      CollectiveParams::Create(slot.run_options, /*async_streams=*/{},
                               LocalDeviceId(device_ordinal)));
  slot.collective_params = std::move(params);

  slot.create_allocs = std::make_unique<BufferAllocations>(
      MakeBufferAllocations(slot, slot.create_buffers));
  slot.update_allocs = std::make_unique<BufferAllocations>(
      MakeBufferAllocations(slot, slot.update_buffers));

  slot.thunk_params = std::make_unique<TestThunkParams>(
      slot.executor, slot.create_allocs.get(), slot.stream.get());
  slot.thunk_params->WithRunOptions(&slot.run_options)
      .WithCommandBufferTraceStream(slot.stream.get())
      .WithCollectiveParams(&*slot.collective_params);
  ABSL_RETURN_IF_ERROR(thunk.Prepare(slot.thunk_params->PrepareParams()));

  CollectiveMemoryRequests update_memory_requests(*slot.update_allocs);
  TestThunkParams update_thunk_params(slot.executor, slot.update_allocs.get());
  update_thunk_params.WithCollectiveParams(&*slot.collective_params)
      .WithCollectiveMemoryRequests(&update_memory_requests)
      .WithCommandBufferRequests(&slot.thunk_params->command_buffer_requests());
  ABSL_RETURN_IF_ERROR(thunk.Prepare(update_thunk_params.PrepareParams()));

  ABSL_ASSIGN_OR_RETURN(slot.collective_cliques,
                   AcquireCollectiveCliques(
                       *slot.collective_params,
                       slot.thunk_params->collective_clique_requests()));

  slot.thunk_params->WithCollectiveCliques(&slot.collective_cliques);
  ABSL_RETURN_IF_ERROR(thunk.Initialize(slot.thunk_params->InitializeParams()));

  ABSL_ASSIGN_OR_RETURN(
      CollectiveMemory create_collective_memory,
      AcquireCollectiveMemory(*slot.collective_params, slot.collective_cliques,
                              slot.thunk_params->collective_memory_requests(),
                              slot.memory_cache));
  slot.create_collective_memory.emplace(std::move(create_collective_memory));
  ABSL_ASSIGN_OR_RETURN(
      CollectiveMemory update_collective_memory,
      AcquireCollectiveMemory(*slot.collective_params, slot.collective_cliques,
                              update_memory_requests, slot.memory_cache));
  slot.update_collective_memory.emplace(std::move(update_collective_memory));
  return absl::OkStatus();
}

static Thunk::ExecuteParams MakeRaggedExecuteParams(
    DeviceTestSlot& slot, const BufferAllocations& allocations,
    CollectiveMemory* collective_memory) {
  slot.thunk_params->WithCollectiveMemory(collective_memory);
  return Thunk::ExecuteParams::CloneWithNewAllocations(
      slot.thunk_params->ExecuteParams(), allocations);
}

static absl::Status RunExecuteOnStreamPhase(DeviceTestSlot& slot,
                                            RaggedAllToAllThunk& thunk,
                                            BufferAllocations& allocations,
                                            int device_ordinal, int phase) {
  ABSL_RETURN_IF_ERROR(
      PrepareInputs(*slot.stream, slot.create_buffers, device_ordinal, phase));

  Thunk::ExecuteParams execute_params = MakeRaggedExecuteParams(
      slot, allocations, &*slot.create_collective_memory);

  ABSL_RETURN_IF_ERROR(ExecuteOnStreamAndBlock(thunk, execute_params));
  return VerifyOutput(*slot.stream, slot.create_buffers[1], device_ordinal,
                      phase);
}

static absl::Status RunCreatePhase(DeviceTestSlot& slot,
                                   RaggedAllToAllThunk& thunk,
                                   int device_ordinal, int phase,
                                   bool warmup_before_record = false) {
  ABSL_RETURN_IF_ERROR(
      PrepareInputs(*slot.stream, slot.create_buffers, device_ordinal, phase));

  Thunk::ExecuteParams execute_params = MakeRaggedExecuteParams(
      slot, *slot.create_allocs, &*slot.create_collective_memory);

  if (warmup_before_record) {
    ABSL_RETURN_IF_ERROR(ExecuteOnStreamAndBlock(thunk, execute_params));
    ABSL_RETURN_IF_ERROR(PrepareInputs(*slot.stream, slot.create_buffers,
                                  device_ordinal, phase));
  }

  ABSL_RETURN_IF_ERROR(RecordCommandBufferCreate(slot, thunk, execute_params));
  ABSL_RETURN_IF_ERROR(SubmitCommandBuffer(slot));
  return VerifyOutput(*slot.stream, slot.create_buffers[1], device_ordinal,
                      phase);
}

static absl::Status RunUpdatePhase(DeviceTestSlot& slot,
                                   RaggedAllToAllThunk& thunk,
                                   int device_ordinal, int phase) {
  ABSL_RETURN_IF_ERROR(
      PrepareInputs(*slot.stream, slot.update_buffers, device_ordinal, phase));

  Thunk::ExecuteParams execute_params = MakeRaggedExecuteParams(
      slot, *slot.update_allocs, &*slot.update_collective_memory);

  ABSL_RETURN_IF_ERROR(RecordCommandBufferUpdate(slot, thunk, execute_params,
                                            AllAllocationIndices()));
  ABSL_RETURN_IF_ERROR(SubmitCommandBuffer(slot));
  return VerifyOutput(*slot.stream, slot.update_buffers[1], device_ordinal,
                      phase);
}

TEST(RaggedAllToAllThunkMultiGpuTest, ExecuteOnStream) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  std::vector<DeviceTestSlot> slots(kNumDevices);
  RaggedAllToAllThunk thunk =
      MakeThunk(buffer_allocations, /*use_symmetric_memory=*/false);

  ASSERT_OK(
      RunOnDevices(kNumDevices, "ragged_execute", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(SetupDeviceSlot(d, slots[d], thunk, device_assignment));
        return RunExecuteOnStreamPhase(slots[d], thunk, *slots[d].create_allocs,
                                       d, /*phase=*/1);
      }));
}

TEST(RaggedAllToAllThunkMultiGpuTest, RecordCommandBufferCreate) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }
  if (!IsAtLeastCuda12900(GetGpuExecutor(0))) {
    GTEST_SKIP() << "Child command nodes require CUDA 12.9+";
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  std::vector<DeviceTestSlot> slots(kNumDevices);
  RaggedAllToAllThunk thunk =
      MakeThunk(buffer_allocations, /*use_symmetric_memory=*/false);

  ASSERT_OK(
      RunOnDevices(kNumDevices, "ragged_create", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(SetupDeviceSlot(d, slots[d], thunk, device_assignment));
        return RunCreatePhase(slots[d], thunk, d, /*phase=*/1,
                              /*warmup_before_record=*/true);
      }));
}

TEST(RaggedAllToAllThunkMultiGpuTest, RecordCommandBufferUpdate) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }
  if (!IsAtLeastCuda12900(GetGpuExecutor(0))) {
    GTEST_SKIP() << "Child command nodes require CUDA 12.9+";
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  std::vector<DeviceTestSlot> slots(kNumDevices);
  RaggedAllToAllThunk thunk =
      MakeThunk(buffer_allocations, /*use_symmetric_memory=*/false);

  ASSERT_OK(
      RunOnDevices(kNumDevices, "ragged_create", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(SetupDeviceSlot(d, slots[d], thunk, device_assignment));
        return RunCreatePhase(slots[d], thunk, d, /*phase=*/1,
                              /*warmup_before_record=*/true);
      }));

  ASSERT_OK(RunOnDevices(kNumDevices, "ragged_update", [&](int d) {
    return RunUpdatePhase(slots[d], thunk, d, /*phase=*/2);
  }));
}

TEST(RaggedAllToAllThunkMultiGpuTest, ExecuteOnStreamWithSymmetricMemory) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }
  if (IsROCm(GetGpuExecutor(0))) {
    GTEST_SKIP() << kNoCrossDeviceBarrierSkipReason;
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  std::vector<DeviceTestSlot> slots(kNumDevices);
  RaggedAllToAllThunk thunk =
      MakeThunk(buffer_allocations, /*use_symmetric_memory=*/true);

  ASSERT_OK(
      RunOnDevices(kNumDevices, "ragged_execute", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(SetupDeviceSlot(d, slots[d], thunk, device_assignment));
        return RunExecuteOnStreamPhase(slots[d], thunk, *slots[d].create_allocs,
                                       d, /*phase=*/1);
      }));
}

TEST(RaggedAllToAllThunkMultiGpuTest,
     RecordCommandBufferCreateWithSymmetricMemory) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }
  if (IsROCm(GetGpuExecutor(0))) {
    GTEST_SKIP() << kNoCrossDeviceBarrierSkipReason;
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  std::vector<DeviceTestSlot> slots(kNumDevices);
  RaggedAllToAllThunk thunk =
      MakeThunk(buffer_allocations, /*use_symmetric_memory=*/true);

  ASSERT_OK(
      RunOnDevices(kNumDevices, "ragged_create", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(SetupDeviceSlot(d, slots[d], thunk, device_assignment));
        return RunCreatePhase(slots[d], thunk, d, /*phase=*/1);
      }));
}

TEST(RaggedAllToAllThunkMultiGpuTest,
     RecordCommandBufferUpdateWithSymmetricMemory) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }
  if (IsROCm(GetGpuExecutor(0))) {
    GTEST_SKIP() << kNoCrossDeviceBarrierSkipReason;
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  std::vector<DeviceTestSlot> slots(kNumDevices);
  RaggedAllToAllThunk thunk =
      MakeThunk(buffer_allocations, /*use_symmetric_memory=*/true);

  ASSERT_OK(
      RunOnDevices(kNumDevices, "ragged_create", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(SetupDeviceSlot(d, slots[d], thunk, device_assignment));
        return RunCreatePhase(slots[d], thunk, d, /*phase=*/1);
      }));

  ASSERT_OK(RunOnDevices(kNumDevices, "ragged_update", [&](int d) {
    return RunUpdatePhase(slots[d], thunk, d, /*phase=*/2);
  }));
}

absl::Status VerifyPrepareRequests(absl::string_view module_str,
                                   const DebugOptions& debug_options,
                                   absl::string_view run_name,
                                   int64_t expected_num_devices,
                                   bool expected_use_gxl,
                                   bool expect_barrier_and_symmetric_memory) {
  HloModuleConfig config;
  config.set_debug_options(debug_options);
  config.set_replica_count(kNumDevices);

  VerifiedHloModule module("test_module", config,
                           /*verifier_layout_sensitive=*/false,
                           /*allow_mixed_precision_in_hlo_verifier=*/false,
                           ShapeUtil::ByteSizeOfElements);
  ABSL_RETURN_IF_ERROR(module.ParseHloStringAndVerifyModule(module_str));

  const HloInstruction* root = module.entry_computation()->root_instruction();
  if (root->opcode() != HloOpcode::kRaggedAllToAll) {
    return absl::InvalidArgumentError(
        absl::StrFormat("expected kRaggedAllToAll root, got %s",
                        HloOpcodeString(root->opcode())));
  }
  const auto* ra2a_instr =
      absl::down_cast<const HloRaggedAllToAllInstruction*>(root);

  std::vector<BufferAllocation> allocations;
  allocations.reserve(ra2a_instr->operand_count());
  for (int i = 0; i < ra2a_instr->operand_count(); ++i) {
    allocations.emplace_back(
        /*index=*/i, ShapeUtil::ByteSizeOf(ra2a_instr->operand(i)->shape()),
        /*color=*/0);
  }

  std::vector<CollectiveThunk::Buffer> buffers;
  buffers.reserve(ra2a_instr->operand_count());
  for (int i = 0; i < ra2a_instr->operand_count(); ++i) {
    const Shape& shape = ra2a_instr->operand(i)->shape();
    int64_t byte_size = ShapeUtil::ByteSizeOf(shape);
    ShapedSlice slice{BufferAllocation::Slice(&allocations[i], 0, byte_size),
                      shape};
    buffers.push_back(CollectiveThunk::Buffer{
        /*element_count=*/ShapeUtil::ElementsIn(shape),
        /*source_buffer=*/slice,
        /*destination_buffer=*/slice,
        /*source_memory_space=*/0,
        /*destination_memory_space=*/0,
    });
  }

  RaggedAllToAllThunk thunk(Thunk::ThunkInfo(), ra2a_instr, std::move(buffers),
                            /*p2p_memcpy_enabled=*/true,
                            /*devices_per_host=*/kNumDevices);

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  GpuExecutableRunOptions::DeviceIdMap id_map;
  for (int i = 0; i < kNumDevices; ++i) {
    id_map[LocalDeviceId(i)] = GlobalDeviceId(i);
  }

  return RunOnDevices(
      kNumDevices, run_name, [&](int d) -> absl::Status {
        se::StreamExecutor* executor = GetGpuExecutor(d);
        ABSL_ASSIGN_OR_RETURN(std::unique_ptr<se::Stream> stream,
                         executor->CreateStream());
        se::StreamExecutorAddressAllocator allocator(executor);

        GpuExecutableRunOptions gpu_options;
        gpu_options.set_gpu_global_device_ids(id_map);

        ServiceExecutableRunOptions run_options;
        run_options.mutable_run_options()->set_stream(stream.get());
        run_options.mutable_run_options()->set_device_assignment(
            &device_assignment);
        run_options.mutable_run_options()->set_gpu_executable_run_options(
            &gpu_options);
        run_options.mutable_run_options()->set_local_device_count(kNumDevices);

        ABSL_ASSIGN_OR_RETURN(
            CollectiveParams collective_params,
            CollectiveParams::Create(run_options, /*async_streams=*/{},
                                     LocalDeviceId(d)));

        std::vector<se::DeviceAddressBase> allocated_buffers(
            allocations.size());
        BufferAllocations buffer_allocs(allocated_buffers, d, &allocator);
        TestThunkParams thunk_params(executor, &buffer_allocs);
        thunk_params.WithCollectiveParams(&collective_params);

        ABSL_RETURN_IF_ERROR(thunk.Prepare(thunk_params.PrepareParams()));

        std::vector<CollectiveCliqueRequests::CliqueRequest> requested_cliques =
            thunk_params.collective_clique_requests().OrderedRequestedCliques();
        if (requested_cliques.size() != 1) {
          return absl::InternalError(
              absl::StrFormat("device %d requested %d cliques, expected 1", d,
                              requested_cliques.size()));
        }
        const auto& first_clique = requested_cliques[0];
        if (first_clique.key.num_devices() != expected_num_devices) {
          return absl::InternalError(absl::StrFormat(
              "device %d clique num_devices = %d, expected %d", d,
              first_clique.key.num_devices(), expected_num_devices));
        }
        if (first_clique.use_gxl_requested != expected_use_gxl) {
          return absl::InternalError(absl::StrFormat(
              "device %d use_gxl_requested = %v, expected %v", d,
              first_clique.use_gxl_requested, expected_use_gxl));
        }
        if (first_clique.use_cross_device_barrier_requested !=
            expect_barrier_and_symmetric_memory) {
          return absl::InternalError(absl::StrFormat(
              "device %d use_cross_device_barrier_requested = %v, expected %v",
              d, first_clique.use_cross_device_barrier_requested,
              expect_barrier_and_symmetric_memory));
        }
        const size_t expected_symmetric_size =
            expect_barrier_and_symmetric_memory ? 1 : 0;
        if (thunk_params.collective_memory_requests().symmetric_size() !=
            expected_symmetric_size) {
          return absl::InternalError(absl::StrFormat(
              "device %d symmetric_size = %d, expected %d", d,
              thunk_params.collective_memory_requests().symmetric_size(),
              expected_symmetric_size));
        }
        return absl::OkStatus();
      });
}

constexpr absl::string_view kTwoDeviceRaggedAllToAllHlo = R"hlo(
  HloModule module, replica_count=2

  ENTRY entry {
    input = bf16[4,16] parameter(0)
    output = bf16[4,16] parameter(1)
    input_offsets = s64[2] parameter(2)
    send_sizes = s64[2] parameter(3)
    output_offsets = s64[2] parameter(4)
    recv_sizes = s64[2] parameter(5)
    ROOT ra2a = bf16[4,16] ragged-all-to-all(
        input, output, input_offsets, send_sizes, output_offsets, recv_sizes),
        replica_groups={{0,1}}
  }
)hlo";

TEST(RaggedAllToAllThunkMultiGpuTest,
     SingletonRaggedAllToAllDoesNotRequestBarrierOrSymmetricMemory) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }

  constexpr absl::string_view kModuleStr = R"hlo(
    HloModule module, replica_count=2

    ENTRY entry {
      input = bf16[4,16] parameter(0)
      output = bf16[4,16] parameter(1)
      input_offsets = s64[1] parameter(2)
      send_sizes = s64[1] parameter(3)
      output_offsets = s64[1] parameter(4)
      recv_sizes = s64[1] parameter(5)
      ROOT ra2a = bf16[4,16] ragged-all-to-all(
          input, output, input_offsets, send_sizes, output_offsets, recv_sizes),
          replica_groups={{0},{1}}
    }
  )hlo";

  DebugOptions debug_options = HloModuleConfig().debug_options();
  debug_options.set_xla_gpu_unsupported_use_ragged_all_to_all_one_shot_kernel(
      true);
  debug_options
      .set_xla_gpu_experimental_ragged_all_to_all_use_barrier_with_nccl(true);
  ASSERT_OK(VerifyPrepareRequests(
      kModuleStr, debug_options, "singleton_ra2a_prepare",
      /*expected_num_devices=*/1, /*expected_use_gxl=*/false,
      /*expect_barrier_and_symmetric_memory=*/false));
}

TEST(RaggedAllToAllThunkMultiGpuTest,
     GxlRaggedAllToAllDoesNotRequestBarrierOrSymmetricMemory) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }

  DebugOptions debug_options = HloModuleConfig().debug_options();
  debug_options.set_xla_gpu_unsupported_use_ragged_all_to_all_one_shot_kernel(
      true);
  debug_options
      .set_xla_gpu_experimental_ragged_all_to_all_use_barrier_with_nccl(true);
  debug_options.set_xla_gpu_enable_gxl_ragged_all_to_all(true);
  ASSERT_OK(VerifyPrepareRequests(
      kTwoDeviceRaggedAllToAllHlo, debug_options, "gxl_ra2a_prepare",
      /*expected_num_devices=*/2, /*expected_use_gxl=*/true,
      /*expect_barrier_and_symmetric_memory=*/false));
}

TEST(RaggedAllToAllThunkMultiGpuTest,
     SliceSizeOverrideMismatchDoesNotRequestBarrierOrSymmetricMemory) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }

  DebugOptions debug_options = HloModuleConfig().debug_options();
  debug_options.set_xla_gpu_unsupported_use_ragged_all_to_all_one_shot_kernel(
      true);
  debug_options
      .set_xla_gpu_experimental_ragged_all_to_all_use_barrier_with_nccl(true);
  debug_options.set_xla_gpu_unsupported_override_fast_interconnect_slice_size(
      1);
  ASSERT_OK(VerifyPrepareRequests(
      kTwoDeviceRaggedAllToAllHlo, debug_options,
      "slice_size_override_mismatch_ra2a_prepare",
      /*expected_num_devices=*/2, /*expected_use_gxl=*/false,
      /*expect_barrier_and_symmetric_memory=*/false));
}

TEST(RaggedAllToAllThunkMultiGpuTest,
     SliceSizeOverrideMatchRequestsBarrierAndSymmetricMemory) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }

  DebugOptions debug_options = HloModuleConfig().debug_options();
  debug_options.set_xla_gpu_unsupported_use_ragged_all_to_all_one_shot_kernel(
      true);
  debug_options
      .set_xla_gpu_experimental_ragged_all_to_all_use_barrier_with_nccl(true);
  debug_options.set_xla_gpu_unsupported_override_fast_interconnect_slice_size(
      2);
  ASSERT_OK(VerifyPrepareRequests(
      kTwoDeviceRaggedAllToAllHlo, debug_options,
      "slice_size_override_match_ra2a_prepare",
      /*expected_num_devices=*/2, /*expected_use_gxl=*/false,
      /*expect_barrier_and_symmetric_memory=*/true));
}

TEST(RaggedAllToAllThunkMultiGpuTest,
     SliceSizeOverrideSubSliceRequestsBarrierAndSymmetricMemory) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }

  DebugOptions debug_options = HloModuleConfig().debug_options();
  debug_options.set_xla_gpu_unsupported_use_ragged_all_to_all_one_shot_kernel(
      true);
  debug_options
      .set_xla_gpu_experimental_ragged_all_to_all_use_barrier_with_nccl(true);
  debug_options.set_xla_gpu_unsupported_override_fast_interconnect_slice_size(
      8);
  ASSERT_OK(VerifyPrepareRequests(
      kTwoDeviceRaggedAllToAllHlo, debug_options,
      "slice_size_override_sub_slice_ra2a_prepare",
      /*expected_num_devices=*/2, /*expected_use_gxl=*/false,
      /*expect_barrier_and_symmetric_memory=*/true));
}

}  // namespace
}  // namespace xla::gpu
