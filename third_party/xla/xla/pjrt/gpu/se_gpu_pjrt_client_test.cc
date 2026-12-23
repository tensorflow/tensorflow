/* Copyright 2022 The OpenXLA Authors.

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

#include "xla/pjrt/gpu/se_gpu_pjrt_client.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#if defined(__linux__)
#include <sys/types.h>
#include <unistd.h>
#endif

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/base/log_severity.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/globals.h"
#include "absl/log/log.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "google/protobuf/text_format.h"
#include "riegeli/bytes/string_reader.h"
#include "riegeli/bytes/string_writer.h"
#include "xla/backends/gpu/ffi/ffi.h"
#include "xla/backends/gpu/hlo/analysis/gpu_memory_space_assignment.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/backends/gpu/runtime/gpu_executable_run_options.h"
#include "xla/debug_options_flags.h"
#include "xla/ffi/ffi.h"
#include "xla/future.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/test.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/parse_flags_from_env.h"
#include "xla/pjrt/abstract_tracked_device_buffer.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/gpu/allocator_config.h"
#include "xla/pjrt/gpu/se_gpu_topology_description.h"
#include "xla/pjrt/host_memory_allocator.h"
#include "xla/pjrt/host_memory_spaces.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/mlir_to_hlo.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/plugin/xla_gpu/xla_gpu_client_options.h"
#include "xla/pjrt/profiling/device_time_measurement.h"
#include "xla/pjrt/proto/compile_options.pb.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/pjrt/se/local_device_state.h"
#include "xla/pjrt/se/pjrt_stream_executor_client.h"
#include "xla/pjrt/se/stream_executor_executable.h"
#include "xla/pjrt/strided_gather.h"
#include "xla/pjrt/thread_pool_async_work_runner.h"
#include "xla/runtime/device_id.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/gpu_topology.pb.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/platform_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/platform.h"
#include "xla/tsl/platform/env.h"
#if GOOGLE_CUDA
#include "xla/pjrt/gpu/vmm_allocator_gate.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/cuda/cuda_device_address_vmm_allocator.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/locality_domain_memory.h"
#elif TENSORFLOW_USE_ROCM
#include "xla/pjrt/gpu/vmm_allocator_gate.h"
#include "xla/stream_executor/rocm/rocm_device_address_vmm_allocator.h"
#endif  // GOOGLE_CUDA
#include "xla/pjrt/gpu/se_gpu_pjrt_client_test_helper.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/integrations/tf_allocator_adapter.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/framework/allocator.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/testing/temporary_directory.h"
#include "xla/types.h"
#include "xla/util.h"
#include "xla/util/split_proto/split_executable_and_options_writer.h"
#include "xla/util/split_proto/split_proto_reader.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/mem.h"
#include "tsl/platform/numa.h"
#include "tsl/platform/path.h"
#include "tsl/platform/platform.h"
namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::AllOf;
using ::testing::AnyOf;
using ::testing::Contains;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::Field;
using ::testing::FloatEq;
using ::testing::Ge;
using ::testing::Gt;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Le;
using ::testing::Lt;
using ::testing::Pair;
using ::testing::SizeIs;
using ::testing::Truly;
using ::testing::VariantWith;

absl::StatusOr<PjRtDeviceEventPtr::DefinitionStreamInfo>
GetDefinitionStreamInfo(PjRtBuffer* buffer) {
  ABSL_RETURN_IF_ERROR(buffer->GetReadyFuture().Await());

  auto* common_buffer = dynamic_cast<CommonPjRtBuffer*>(buffer);
  TF_RET_CHECK(common_buffer != nullptr);
  auto hold =
      common_buffer->GetBufferWithHold(CommonPjRtBuffer::ScopedHold::kUsage);
  ABSL_RETURN_IF_ERROR(hold.status());

  absl::Span<const PjRtDeviceEventRef> definition_events =
      hold.buffer()->definition_events();
  TF_RET_CHECK(definition_events.size() == 1);
  auto stream_info = definition_events.front().ptr().GetDefinitionStream();
  TF_RET_CHECK(stream_info.has_value());
  return *stream_info;
}

TEST(StreamExecutorGpuClientTest, ResultsHaveIndividualDefinitionEvents) {
  constexpr absl::string_view kProgram = R"(
    HloModule IndividualResultDefinitionEvents

    ENTRY main {
      p = s32[4]{0} parameter(0)
      negate = s32[4]{0} negate(p)
      add = s32[4]{0} add(p, p)
      ROOT tuple = (s32[4]{0}, s32[4]{0}) tuple(negate, add)
    })";

  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
#if !(defined(GOOGLE_CUDA) || defined(TENSORFLOW_USE_ROCM) || \
      defined(TENSORFLOW_USE_SYCL))
  GTEST_SKIP() << "Individual definition events not supported";
#endif
  ASSERT_OK_AND_ASSIGN(auto input, CreateDeviceBufferForTest(client.get()));
  CompileOptions compile_options;
  compile_options.individually_defined_output_indices = {0, 1};
  ASSERT_OK_AND_ASSIGN(
      auto executable,
      CompileExecutable(kProgram, *client, std::move(compile_options)));
  ASSERT_OK_AND_ASSIGN(auto results,
                       executable->Execute({{input.get()}}, ExecuteOptions()));
  ASSERT_EQ(results.size(), 1);
  ASSERT_EQ(results[0].size(), 2);

  ASSERT_OK_AND_ASSIGN(auto first,
                       GetDefinitionStreamInfo(results[0][0].get()));
  ASSERT_OK_AND_ASSIGN(auto second,
                       GetDefinitionStreamInfo(results[0][1].get()));
  EXPECT_EQ(first.stream, second.stream);
  EXPECT_NE(first.sequence_id, second.sequence_id);
}

TEST(StreamExecutorGpuClientTest, AsyncResultDefinitionEventUsesAsyncStream) {
  constexpr absl::string_view kProgram = R"(
    HloModule AsyncResultDefinitionEvent

    async_computation {
      p = s32[4]{0} parameter(0)
      ROOT add = s32[4]{0} add(p, p)
    }

    ENTRY main {
      p = s32[4]{0} parameter(0)
      call-start = ((s32[4]{0}), s32[4]{0}) call-start(p),
        to_apply=async_computation,
        frontend_attributes={_xla_stream_annotation="1"}
      ROOT call-done = s32[4]{0} call-done(call-start),
        frontend_attributes={_xla_stream_annotation="1"}
    })";

  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
#if !(defined(GOOGLE_CUDA) || defined(TENSORFLOW_USE_ROCM) || \
      defined(TENSORFLOW_USE_SYCL))
  GTEST_SKIP() << "Individual definition events not supported";
#endif
  ASSERT_OK_AND_ASSIGN(auto input, CreateDeviceBufferForTest(client.get()));
  CompileOptions compile_options;
  compile_options.individually_defined_output_indices = {0};
  auto* debug_options =
      compile_options.executable_build_options.mutable_debug_options();
  debug_options->set_xla_gpu_experimental_stream_annotation(true);
  debug_options->clear_xla_gpu_enable_command_buffer();
  ASSERT_OK_AND_ASSIGN(
      auto executable,
      CompileExecutable(kProgram, *client, std::move(compile_options)));
  ASSERT_OK_AND_ASSIGN(auto results,
                       executable->Execute({{input.get()}}, ExecuteOptions()));
  ASSERT_EQ(results.size(), 1);
  ASSERT_EQ(results[0].size(), 1);

  ASSERT_OK_AND_ASSIGN(auto definition,
                       GetDefinitionStreamInfo(results[0][0].get()));
  auto raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                        ->raw_client()
                        ->down_cast<PjRtStreamExecutorRawClient>();
  TF_ASSERT_OK_AND_ASSIGN(
      LocalDeviceState * local_device_state,
      raw_client->GetLocalDeviceState(
          client->addressable_devices().front()->local_device_id()));
  intptr_t compute_stream = reinterpret_cast<intptr_t>(
      local_device_state->compute_stream()->platform_specific_handle().stream);
  EXPECT_NE(definition.stream, compute_stream);

  ASSERT_OK_AND_ASSIGN(auto literal, results[0][0]->ToLiteral().Await());
  EXPECT_THAT(literal->data<int32_t>(), ElementsAre(2, 4, 6, 8));
}

TEST(StreamExecutorGpuClientTest,
     IndividualDefinitionEventsWithPredeterminedError) {
  constexpr absl::string_view kProgram = R"(
    HloModule PredeterminedError

    ENTRY main {
      p = f32[4]{0} parameter(0)
      negate = f32[4]{0} negate(p)
      add = f32[4]{0} add(p, p)
      ROOT tuple = (f32[4]{0}, f32[4]{0}) tuple(negate, add)
    })";

  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  absl::Status input_error = absl::InvalidArgumentError("input error");
  ASSERT_OK_AND_ASSIGN(
      auto input,
      client->CreateErrorBuffer(
          input_error, ShapeUtil::MakeShape(F32, {4}),
          *client->addressable_devices()[0]->default_memory_space()));

  CompileOptions compile_options;
  compile_options.individually_defined_output_indices = {0, 1};
  ASSERT_OK_AND_ASSIGN(
      auto executable,
      CompileExecutable(kProgram, *client, std::move(compile_options)));
  ASSERT_OK_AND_ASSIGN(auto results,
                       executable->Execute({{input.get()}}, ExecuteOptions()));
  ASSERT_EQ(results.size(), 1);
  ASSERT_EQ(results[0].size(), 2);

  // With a predetermined error there are no result buffers to define; all
  // outputs must propagate the error via the primary execute event.
  for (const auto& result : results[0]) {
    EXPECT_THAT(result->GetReadyFuture().Await(),
                StatusIs(input_error.code(), HasSubstr(input_error.message())));
  }
}

TEST(StreamExecutorGpuClientTest,
     IndividuallyDefinedOutputIndexOutOfRangeIsAnError) {
  constexpr absl::string_view kProgram = R"(
    HloModule OutOfRangeIndex

    ENTRY main {
      p = s32[4]{0} parameter(0)
      ROOT negate = s32[4]{0} negate(p)
    })";

  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  CompileOptions compile_options;
  compile_options.individually_defined_output_indices = {1};
  EXPECT_THAT(
      CompileExecutable(kProgram, *client, std::move(compile_options)),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("out of range")));
}

TEST(StreamExecutorGpuClientTest, MemorySpace) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_GE(client->devices().size(), 1);

  for (PjRtDevice* device : client->devices()) {
    ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                         device->default_memory_space());
    EXPECT_EQ(memory_space->kind(), StreamExecutorGpuHbmMemorySpace::kKind);
    EXPECT_EQ(memory_space->kind_id(),
              StreamExecutorGpuHbmMemorySpace::kKindId);
    EXPECT_THAT(
        device->memory_space_by_kind(StreamExecutorGpuHbmMemorySpace::kKind),
        absl_testing::IsOkAndHolds(memory_space));
    ASSERT_EQ(device->memory_spaces().size(), 4);
    PjRtMemorySpace* pinned = device->memory_spaces()[1];
    EXPECT_EQ(pinned->kind_id(), PinnedHostMemorySpace::kKindId);
    EXPECT_THAT(device->memory_space_by_kind(PinnedHostMemorySpace::kKind),
                absl_testing::IsOkAndHolds(pinned));
    PjRtMemorySpace* unpinned = device->memory_spaces()[2];
    EXPECT_EQ(unpinned->kind_id(), UnpinnedHostMemorySpace::kKindId);
    EXPECT_THAT(device->memory_space_by_kind(UnpinnedHostMemorySpace::kKind),
                absl_testing::IsOkAndHolds(unpinned));
    PjRtMemorySpace* swap = device->memory_spaces()[3];
    EXPECT_EQ(swap->kind_id(), SwapMemorySpace::kKindId);
    EXPECT_THAT(device->memory_space_by_kind(SwapMemorySpace::kKind),
                absl_testing::IsOkAndHolds(swap));
  }
}

TEST(StreamExecutorGpuClientTest, PlatformVersionIsDerivedAtRuntime) {
  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_GE(client->devices().size(), 1);

  // The version is derived from the runtime device description rather than
  // compile-time macros, so it must be a real value (never "<unknown>") on an
  // actual GPU and must keep the "<kind> <int>" contract that Python callers
  // parse.
  const absl::string_view version = client->platform_version();
  EXPECT_NE(version, "<unknown>");
  EXPECT_TRUE(absl::StartsWith(version, "cuda ") ||
              absl::StartsWith(version, "rocm ") ||
              absl::StartsWith(version, "oneapi"))
      << "unexpected platform version: " << version;

  ASSERT_OK_AND_ASSIGN(const PjRtTopologyDescription* topology,
                       client->GetTopologyDescription());
  EXPECT_EQ(topology->platform_version(), version);
  const auto device_descs = topology->DeviceDescriptions();
  ASSERT_EQ(device_descs.size(), client->devices().size());
  EXPECT_EQ(device_descs[0]->device_kind(),
            client->devices()[0]->device_kind());
}

TEST(StreamExecutorGpuClientTest, MemorySpacesUniqueIds) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_GE(client->devices().size(), 1);

  absl::flat_hash_map<int, std::string> memories;
  for (auto* device : client->devices()) {
    for (auto* memory_space : device->memory_spaces()) {
      std::string debug_string(memory_space->DebugString());
      auto [it, inserted] = memories.insert({memory_space->id(), debug_string});
      EXPECT_TRUE(inserted) << "Duplicate ids for memory spaces '" << it->second
                            << "' and '" << debug_string << "'";
    }
  }
}

TEST(StreamExecutorGpuClientTest, LocalityDomainMemorySpacesUnsupported) {
  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  if (client->platform_id() == CudaId()) {
    GTEST_SKIP() << "Locality-domain memory spaces are supported on CUDA.";
  }
  for (PjRtDevice* device : client->addressable_devices()) {
    EXPECT_FALSE(device->memory_space_by_kind("locality_domain:0").ok());
  }
}

#if GOOGLE_CUDA
PjRtStreamExecutorRawClient* GetSeRawClient(PjRtClient* client) {
  return absl::down_cast<CommonPjRtClient*>(client)
      ->raw_client()
      ->down_cast<PjRtStreamExecutorRawClient>();
}

bool IsUnavailableLocalityIntegrationStatus(const absl::Status& status) {
  return absl::IsFailedPrecondition(status) || absl::IsUnimplemented(status) ||
         absl::IsNotFound(status);
}

TEST(StreamExecutorGpuClientTest, LocalityDomainMemorySpaceRoundTrip) {
  absl::StatusOr<std::unique_ptr<PjRtClient>> client_or =
      GetStreamExecutorGpuClient(GetTestLocalityDomainGpuClientOptions());
  if (!client_or.ok()) {
    if (absl::IsUnimplemented(client_or.status()) ||
        absl::IsFailedPrecondition(client_or.status())) {
      GTEST_SKIP() << "Locality-domain pools are unavailable: "
                   << client_or.status();
    }
    ASSERT_OK(client_or.status());
  }
  std::unique_ptr<PjRtClient> client = std::move(*client_or);
  ASSERT_FALSE(client->addressable_devices().empty());
  PjRtDevice* device = client->addressable_devices()[0];

  const auto count_it = device->Attributes().find("locality_domain_count");
  ASSERT_NE(count_it, device->Attributes().end());
  const int64_t* count = std::get_if<int64_t>(&count_it->second);
  ASSERT_NE(count, nullptr);
  const int64_t locality_domain_count = *count;
  absl::StatusOr<PjRtMemorySpace*> domain0_or =
      device->memory_space_by_kind("locality_domain:0");
  if (!domain0_or.ok()) {
    GTEST_SKIP() << "Device and allocator do not expose usable multiple "
                    "locality domains: "
                 << domain0_or.status();
  }
  EXPECT_GT(locality_domain_count, 1);
  PjRtMemorySpace* domain0 = *domain0_or;
  ASSERT_OK_AND_ASSIGN(int expected_kind_id,
                       se::gpu::LocalityDomainMemoryKindId(0));
  EXPECT_EQ(domain0->kind_id(), expected_kind_id);
  EXPECT_THAT(domain0->devices(), ElementsAre(device));
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * domain1,
                       device->memory_space_by_kind("locality_domain:1"));
  ASSERT_OK_AND_ASSIGN(int domain1_kind_id,
                       se::gpu::LocalityDomainMemoryKindId(1));
  EXPECT_EQ(domain1->kind_id(), domain1_kind_id);
  EXPECT_THAT(domain1->devices(), ElementsAre(device));
  absl::flat_hash_set<int> seen_memory_space_ids;
  for (PjRtDevice* client_device : client->devices()) {
    for (PjRtMemorySpace* memory_space : client_device->memory_spaces()) {
      EXPECT_TRUE(seen_memory_space_ids.insert(memory_space->id()).second)
          << "Duplicate memory space id " << memory_space->id();
    }
  }

  Shape shape = ShapeUtil::MakeShape(S32, {4});
  ASSERT_OK_AND_ASSIGN(const PjRtTopologyDescription* topology,
                       client->GetTopologyDescription());
  ASSERT_OK_AND_ASSIGN(
      Shape canonical,
      topology->MakeCanonicalShapeForMemorySpace(domain0->kind_id(), shape,
                                                 /*layout=*/nullptr));
  ASSERT_OK_AND_ASSIGN(int64_t expected_color,
                       se::gpu::EncodeLocalityDomainMemorySpace(0));
  EXPECT_EQ(canonical.layout().memory_space(), expected_color);

  Literal literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buffer,
                       client->BufferFromHostLiteral(literal, domain0));
  EXPECT_EQ(buffer->memory_space(), domain0);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> received,
                       buffer->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(literal, *received));

  ASSERT_OK_AND_ASSIGN(
      auto transfer_manager,
      client->CreateBuffersForAsyncHostToDevice({shape}, domain0));
  std::unique_ptr<PjRtBuffer> async_buffer =
      transfer_manager->RetrieveBuffer(0);
  ASSERT_OK(transfer_manager->TransferLiteralToBuffer(0, literal, []() {}));
  EXPECT_EQ(async_buffer->memory_space(), domain0);
  ASSERT_OK_AND_ASSIGN(received, async_buffer->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(literal, *received));

  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * default_memory,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> default_buffer,
                       buffer->CopyToMemorySpace(default_memory));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> copied,
                       default_buffer->CopyToMemorySpace(domain0));
  EXPECT_EQ(copied->memory_space(), domain0);
  ASSERT_OK_AND_ASSIGN(received, copied->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(literal, *received));
}

TEST(StreamExecutorGpuClientTest,
     LocalityDomainMemorySpacesAbsentWhenSizeZero) {
  GpuClientOptions options = GetTestGpuClientOptions();
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kBFC;
  options.allocator_config.locality_domain_memory_size = 0;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  for (PjRtDevice* device : client->addressable_devices()) {
    EXPECT_FALSE(device->memory_space_by_kind("locality_domain:0").ok());
  }
}

TEST(StreamExecutorGpuClientTest,
     LocalityDomainMemorySpacesAbsentUnderVmmAndPlatform) {
  for (GpuAllocatorConfig::Kind kind :
       {GpuAllocatorConfig::Kind::kVmm, GpuAllocatorConfig::Kind::kPlatform}) {
    GpuClientOptions options = GetTestGpuClientOptions();
    options.allocator_config.kind = kind;
    absl::StatusOr<std::unique_ptr<PjRtClient>> client_or =
        GetStreamExecutorGpuClient(options);
    if (!client_or.ok() && kind == GpuAllocatorConfig::Kind::kVmm &&
        (absl::IsUnimplemented(client_or.status()) ||
         absl::IsFailedPrecondition(client_or.status()))) {
      continue;
    }
    ASSERT_OK(client_or.status());
    for (PjRtDevice* device : (*client_or)->addressable_devices()) {
      EXPECT_FALSE(device->memory_space_by_kind("locality_domain:0").ok());
    }
  }
}

TEST(StreamExecutorGpuClientTest, LocalityDomainPoolsComeOutOfDefaultBudget) {
  GpuClientOptions options = GetTestLocalityDomainGpuClientOptions();
  // Without preallocation the collective pool is separate from the default
  // pool, so its cap can be checked independently.
  options.allocator_config.preallocate = false;
  absl::StatusOr<std::unique_ptr<PjRtClient>> client =
      GetStreamExecutorGpuClient(options);
  if (!client.ok() && IsUnavailableLocalityIntegrationStatus(client.status())) {
    GTEST_SKIP() << "Locality-domain pools are unavailable: "
                 << client.status();
  }
  ASSERT_OK(client.status());
  PjRtStreamExecutorRawClient* raw_client = GetSeRawClient(client->get());
  const LocalDeviceId local_device_id =
      (*client)->addressable_devices()[0]->local_device_id();
  LocalDeviceState* local_device_state =
      raw_client->device_state(local_device_id);
  ASSERT_NE(local_device_state, nullptr);
  se::StreamExecutor* executor = local_device_state->executor();
  int64_t free_memory = 0;
  int64_t total_memory = 0;
  ASSERT_TRUE(executor->DeviceMemoryUsage(&free_memory, &total_memory));
  constexpr int64_t kGpuMemoryLimitGranularity = 2 * 1024 * 1024;

  const int domain_count =
      executor->GetDeviceDescription().locality_domain_count();
  se::DeviceAddressAllocator* allocator = raw_client->allocator();
  ASSERT_NE(allocator, nullptr);
  for (int domain = 0; domain < domain_count; ++domain) {
    ASSERT_OK_AND_ASSIGN(int64_t memory_space,
                         se::gpu::EncodeLocalityDomainMemorySpace(domain));
    ASSERT_OK_AND_ASSIGN(
        se::ScopedDeviceAddress<uint8_t> allocated,
        allocator->Allocate(executor->device_ordinal(), /*size=*/1024,
                            /*retry_on_failure=*/false, memory_space));
    EXPECT_FALSE(allocated->is_null());
    // An allocation larger than the fixed pool size must fail.
    EXPECT_THAT(allocator->Allocate(executor->device_ordinal(),
                                    kTestLocalityDomainMemorySize + 1024,
                                    /*retry_on_failure=*/false, memory_space),
                StatusIs(absl::StatusCode::kResourceExhausted));
  }

  const double memory_fraction = options.allocator_config.memory_fraction;
  const size_t default_budget = total_memory * memory_fraction;
  const int64_t min_reserved_bytes =
      domain_count * static_cast<int64_t>(kTestLocalityDomainMemorySize);
  ASSERT_OK_AND_ASSIGN(tsl::AllocatorStats default_stats,
                       raw_client->GetAllocatorStats(local_device_id));
  EXPECT_LE(default_stats.bytes_limit,
            RoundUpTo<int64_t>(default_budget - min_reserved_bytes,
                               kGpuMemoryLimitGranularity));
  EXPECT_GT(default_stats.bytes_limit, 0);
}

TEST(StreamExecutorGpuClientTest,
     LocalityDomainReservationsExceedingBudgetFailClientCreation) {
  ASSERT_OK_AND_ASSIGN(se::Platform * platform,
                       PlatformUtil::GetPlatform("CUDA"));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  const int domain_count =
      executor->GetDeviceDescription().locality_domain_count();
  if (domain_count < 2) {
    GTEST_SKIP() << "Requires a GPU with at least two locality domains";
  }
  int64_t free_memory = 0;
  int64_t total_memory = 0;
  ASSERT_TRUE(executor->DeviceMemoryUsage(&free_memory, &total_memory));

  // Reservations that each domain can hold physically, but that are twice the
  // default pool budget.
  GpuClientOptions options = GetTestLocalityDomainGpuClientOptions();
  options.allocator_config.memory_fraction =
      0.5 * domain_count * kTestLocalityDomainMemorySize / total_memory;
  EXPECT_THAT(GetStreamExecutorGpuClient(options),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds the default pool budget")));
}

TEST(StreamExecutorGpuClientTest,
     OversizedLocalityDomainReservationFailsClientCreation) {
  ASSERT_OK_AND_ASSIGN(se::Platform * platform,
                       PlatformUtil::GetPlatform("CUDA"));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  if (executor->GetDeviceDescription().locality_domain_count() < 2) {
    GTEST_SKIP() << "Requires a GPU with at least two locality domains";
  }
  int64_t free_memory = 0;
  int64_t total_memory = 0;
  ASSERT_TRUE(executor->DeviceMemoryUsage(&free_memory, &total_memory));

  // No single domain can hold the whole device's memory.
  GpuClientOptions options = GetTestLocalityDomainGpuClientOptions();
  options.allocator_config.locality_domain_memory_size = total_memory;
  EXPECT_THAT(GetStreamExecutorGpuClient(options),
              StatusIs(absl::StatusCode::kResourceExhausted,
                       HasSubstr("Could not reserve")));
}

TEST(StreamExecutorGpuClientTest,
     LocalityDomainMemorySizeRequiresBfcAllocator) {
  GpuClientOptions options = GetTestLocalityDomainGpuClientOptions();
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kCudaAsync;
  EXPECT_THAT(GetStreamExecutorGpuClient(options),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("only supported by the BFC allocator")));
}

#endif  // GOOGLE_CUDA

TEST(StreamExecutorGpuClientTest, DeviceAddressAlignment) {
  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  EXPECT_THAT(
      absl::down_cast<CommonPjRtClient*>(client.get())
          ->raw_client()
          ->GetDeviceAddressAlignment(),
      IsOkAndHolds(static_cast<size_t>(gpu::kXlaAllocatedBufferAlignBytes)));
}

TEST(StreamExecutorGpuClientTest, NumaNode) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_GE(client->devices().size(), 1);

  for (auto* device : client->devices()) {
    const auto it = device->Attributes().find("numa_node");
    ASSERT_NE(it, device->Attributes().end());

    const int64_t* value = std::get_if<int64_t>(&it->second);
    ASSERT_NE(value, nullptr);
    EXPECT_NE(*value, tsl::port::kNUMANoAffinity);
  }
}

TEST(StreamExecutorGpuClientTest, DmaBufSupportedAttribute) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_GE(client->devices().size(), 1);

  const Shape shape = ShapeUtil::MakeShape(S32, {1024});
  for (PjRtDevice* const device : client->devices()) {
    EXPECT_FALSE(
        device->description().Attributes().contains("dma_buf_supported"));
    const auto it = device->Attributes().find("dma_buf_supported");
    ASSERT_NE(it, device->Attributes().end());
    const bool* const dma_buf_supported = std::get_if<bool>(&it->second);
    ASSERT_NE(dma_buf_supported, nullptr);

    if (device->IsAddressable()) {
      ASSERT_OK_AND_ASSIGN(PjRtMemorySpace* const device_space,
                           device->default_memory_space());
      ASSERT_OK_AND_ASSIGN(
          std::unique_ptr<PjRtBuffer> buffer,
          client->CreateUninitializedBuffer(shape, device_space));
      ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef raw_buffer,
                           PjRtRawBuffer::CreateRawAliasOfBuffer(buffer.get()));
      tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess> access =
          raw_buffer->AcquireExternalDmaAccess();
      tsl::BlockUntilReady(access);
      if (*dma_buf_supported) {
        EXPECT_TRUE(access.IsConcrete()) << access.GetError();
      } else {
        ASSERT_TRUE(access.IsError());
        EXPECT_THAT(access.GetError(),
                    StatusIs(absl::StatusCode::kUnimplemented));
      }
    }
  }
}

#if defined(GOOGLE_CUDA) || defined(TENSORFLOW_USE_ROCM) || \
    defined(TENSORFLOW_USE_SYCL)
TEST(StreamExecutorGpuClientTest, DonateExternalMem) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  auto shape = xla::ShapeUtil::MakeScalarShape(xla::F32);

  std::vector<float> data = {1.0f};

  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer_a,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr,
          client->addressable_devices()[0]->memory_spaces()[0],
          /*device_layout=*/nullptr));

  TF_ASSERT_OK_AND_ASSIGN(auto buffer_ref,
                          buffer_a->AcquireExternalReference());

  auto device_ptr = buffer_ref->OpaqueDeviceMemoryDataPointer();
  auto done = std::make_shared<absl::Notification>();
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer, client->CreateViewOfDeviceBuffer(
                       device_ptr, shape, buffer_a->memory_space(),
                       [buf = std::shared_ptr<PjRtBuffer::ExternalReference>(
                            std::move(buffer_ref)),
                        done]() mutable {
                         buf.reset();
                         done->Notify();
                       }));

  static constexpr char const* kAddProgram =
      R"(
HloModule jit_add_one, input_output_alias={ {}: (0, {}, may-alias) }, entry_computation_layout={(f32[])->f32[]}

ENTRY main.5 {
  x = f32[] parameter(0), sharding={replicated}
  constant = f32[] constant(1)
  ROOT result = f32[] add(x, constant)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          CompileExecutable(kAddProgram, *client));

  TF_ASSERT_OK_AND_ASSIGN(
      auto result, executable->Execute({{buffer.get()}}, /*options=*/{}));

  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0].size(), 1);
  TF_EXPECT_OK(result[0][0]->GetReadyFuture().Await());

  result.clear();
  buffer.reset();
  // Wait for the executable to stop using the buffer.
  ASSERT_TRUE(done->WaitForNotificationWithTimeout(absl::Seconds(60)));
}
#endif  // defined(GOOGLE_CUDA) || defined(TENSORFLOW_USE_ROCM) ||
        // defined(TENSORFLOW_USE_SYCL)

struct HloSnapshotExecutionResult {
  HloSnapshot snapshot;
  bool first_argument_deleted = false;
};

// Executes `executable` with two `f32[3,2]` buffers (`{1..6}` and `{10..60}`),
// reads the single `*.snapshot.*.pb` dumped in `dump_dir`, and returns it
// along with whether the first argument buffer was deleted.
absl::StatusOr<HloSnapshotExecutionResult> ExecuteLoadedAndReadHloSnapshot(
    PjRtClient& client, PjRtLoadedExecutable& executable,
    absl::string_view dump_dir) {
  std::vector<float> arg0_values{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  std::vector<float> arg1_values{10.0, 20.0, 30.0, 40.0, 50.0, 60.0};
  Shape shape = ShapeUtil::MakeShape(F32, {3, 2});
  PjRtMemorySpace* memory_space =
      client.addressable_devices()[0]->memory_spaces()[0];
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<PjRtBuffer> buffer0,
      client.BufferFromHostBuffer(
          arg0_values.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space,
          /*device_layout=*/nullptr));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<PjRtBuffer> buffer1,
      client.BufferFromHostBuffer(
          arg1_values.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space,
          /*device_layout=*/nullptr));

  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> result,
      executable.Execute({{buffer0.get(), buffer1.get()}}, /*options=*/{}));
  bool first_argument_deleted = buffer0->IsDeleted();
  if (result.size() != 1) {
    return absl::InternalError(absl::StrFormat(
        "Expected 1 replica/device result, got %d.", result.size()));
  }
  if (result[0].size() != 1) {
    return absl::InternalError(
        absl::StrFormat("Expected 1 output buffer, got %d.", result[0].size()));
  }
  ABSL_RETURN_IF_ERROR(result[0][0]->GetReadyFuture().Await());

  std::vector<std::string> paths;
  ABSL_RETURN_IF_ERROR(tsl::Env::Default()->GetMatchingPaths(
      tsl::io::JoinPath(dump_dir, "*.snapshot.*.pb"), &paths));
  if (paths.size() != 1) {
    return absl::InternalError(absl::StrFormat(
        "Expected 1 snapshot file in %s, got %d.", dump_dir, paths.size()));
  }

  HloSnapshotExecutionResult output;
  output.first_argument_deleted = first_argument_deleted;
  ABSL_RETURN_IF_ERROR(
      tsl::ReadBinaryProto(tsl::Env::Default(), paths[0], &output.snapshot));
  return output;
}

// Compiles `program` with `--xla_dump_hlo_snapshots`, executes it with two
// `f32[3,2]` buffers (`{1..6}` and `{10..60}`), and returns the dumped
// `HloSnapshot` along with whether the first argument buffer was deleted.
absl::StatusOr<HloSnapshotExecutionResult> ExecuteAndReadHloSnapshot(
    absl::string_view program, CompileOptions options = {}) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<PjRtClient> client,
                   GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ABSL_ASSIGN_OR_RETURN(
      tsl::testing::TemporaryDirectory temp_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  DebugOptions* debug_opts =
      options.executable_build_options.mutable_debug_options();
  debug_opts->set_xla_dump_to(temp_dir.path());
  debug_opts->set_xla_dump_hlo_snapshots(true);
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<PjRtLoadedExecutable> executable,
                   CompileExecutable(program, *client, std::move(options)));
  return ExecuteLoadedAndReadHloSnapshot(*client, *executable, temp_dir.path());
}

TEST(StreamExecutorGpuClientTest, HloSnapshot) {
  constexpr absl::string_view kProgram = R"(
    HloModule add
    ENTRY add {
      x = f32[3,2] parameter(0)
      y = f32[3,2] parameter(1)
      ROOT add = f32[3,2] add(x, y)
    })";

  ASSERT_OK_AND_ASSIGN(HloSnapshotExecutionResult execution,
                       ExecuteAndReadHloSnapshot(kProgram));
  const HloSnapshot& snapshot = execution.snapshot;

  ASSERT_THAT(snapshot.arguments(), SizeIs(2));
  ASSERT_OK_AND_ASSIGN(Literal arg0,
                       Literal::CreateFromProto(snapshot.arguments(0)));
  EXPECT_EQ(arg0,
            LiteralUtil::CreateR2<float>({{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}}));
  ASSERT_OK_AND_ASSIGN(Literal arg1,
                       Literal::CreateFromProto(snapshot.arguments(1)));
  EXPECT_EQ(arg1, LiteralUtil::CreateR2<float>(
                      {{10.0, 20.0}, {30.0, 40.0}, {50.0, 60.0}}));
  ASSERT_OK_AND_ASSIGN(Literal snapshot_result,
                       Literal::CreateFromProto(snapshot.result()));
  EXPECT_EQ(snapshot_result, LiteralUtil::CreateR2<float>(
                                 {{11.0, 22.0}, {33.0, 44.0}, {55.0, 66.0}}));
}

TEST(StreamExecutorGpuClientTest,
     HloSnapshotSingleElementTupleAndDonatedInput) {
  constexpr absl::string_view kProgram = R"(
    HloModule add_tuple_alias, input_output_alias={ {0}: (0, {}, may-alias) }
    ENTRY add_tuple_alias {
      x = f32[3,2] parameter(0)
      y = f32[3,2] parameter(1)
      add = f32[3,2] add(x, y)
      ROOT out = (f32[3,2]) tuple(add)
    })";

  ASSERT_OK_AND_ASSIGN(HloSnapshotExecutionResult execution,
                       ExecuteAndReadHloSnapshot(kProgram));
  EXPECT_TRUE(execution.first_argument_deleted);
  const HloSnapshot& snapshot = execution.snapshot;

  ASSERT_THAT(snapshot.arguments(), SizeIs(2));
  ASSERT_OK_AND_ASSIGN(Literal arg0,
                       Literal::CreateFromProto(snapshot.arguments(0)));
  EXPECT_EQ(arg0,
            LiteralUtil::CreateR2<float>({{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}}));
  ASSERT_OK_AND_ASSIGN(Literal arg1,
                       Literal::CreateFromProto(snapshot.arguments(1)));
  EXPECT_EQ(arg1, LiteralUtil::CreateR2<float>(
                      {{10.0, 20.0}, {30.0, 40.0}, {50.0, 60.0}}));
  ASSERT_OK_AND_ASSIGN(Literal snapshot_result,
                       Literal::CreateFromProto(snapshot.result()));
  EXPECT_EQ(snapshot_result,
            LiteralUtil::MakeTupleOwned(LiteralUtil::CreateR2<float>(
                {{11.0, 22.0}, {33.0, 44.0}, {55.0, 66.0}})));
}

TEST(StreamExecutorGpuClientTest, HloSnapshotTupledArguments) {
  constexpr absl::string_view kProgram = R"(
    HloModule add_tupled_args
    ENTRY add_tupled_args {
      t = (f32[3,2], f32[3,2]) parameter(0)
      x = f32[3,2] get-tuple-element(t), index=0
      y = f32[3,2] get-tuple-element(t), index=1
      ROOT add = f32[3,2] add(x, y)
    })";

  CompileOptions options;
  options.parameter_is_tupled_arguments = true;
  ASSERT_OK_AND_ASSIGN(HloSnapshotExecutionResult execution,
                       ExecuteAndReadHloSnapshot(kProgram, std::move(options)));
  const HloSnapshot& snapshot = execution.snapshot;

  ASSERT_THAT(snapshot.arguments(), SizeIs(1));
  ASSERT_OK_AND_ASSIGN(Literal arg_tuple,
                       Literal::CreateFromProto(snapshot.arguments(0)));
  EXPECT_EQ(
      arg_tuple,
      LiteralUtil::MakeTupleOwned(
          LiteralUtil::CreateR2<float>({{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}}),
          LiteralUtil::CreateR2<float>(
              {{10.0, 20.0}, {30.0, 40.0}, {50.0, 60.0}})));
  ASSERT_OK_AND_ASSIGN(Literal snapshot_result,
                       Literal::CreateFromProto(snapshot.result()));
  EXPECT_EQ(snapshot_result, LiteralUtil::CreateR2<float>(
                                 {{11.0, 22.0}, {33.0, 44.0}, {55.0, 66.0}}));
}

TEST(StreamExecutorGpuClientTest, HloSnapshotDeserializeOverride) {
  constexpr absl::string_view kProgram = R"(
    HloModule add
    ENTRY add {
      x = f32[3,2] parameter(0)
      y = f32[3,2] parameter(1)
      ROOT add = f32[3,2] add(x, y)
    })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));

  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory temp_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  tsl::Env* env = tsl::Env::Default();
  std::string compile_dir = tsl::io::JoinPath(temp_dir.path(), "compile");
  std::string deserialize_dir =
      tsl::io::JoinPath(temp_dir.path(), "deserialize");
  ASSERT_OK(env->CreateDir(compile_dir));
  ASSERT_OK(env->CreateDir(deserialize_dir));

  CompileOptions compile_options;
  DebugOptions* compile_debug_opts =
      compile_options.executable_build_options.mutable_debug_options();
  compile_debug_opts->set_xla_dump_to(compile_dir);
  compile_debug_opts->set_xla_dump_hlo_snapshots(false);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       CompileExecutable(kProgram, *client, compile_options));
  ASSERT_OK_AND_ASSIGN(std::string serialized,
                       executable->SerializeExecutable());

  CompileOptions deserialize_options;
  DebugOptions* deserialize_debug_opts =
      deserialize_options.executable_build_options.mutable_debug_options();
  deserialize_debug_opts->set_xla_dump_to(deserialize_dir);
  deserialize_debug_opts->set_xla_dump_hlo_snapshots(true);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> reloaded_executable,
      client->LoadSerializedExecutable(serialized, deserialize_options,
                                       LoadOptions()));

  ASSERT_OK_AND_ASSIGN(HloSnapshotExecutionResult execution,
                       ExecuteLoadedAndReadHloSnapshot(
                           *client, *reloaded_executable, deserialize_dir));

  std::vector<std::string> compile_paths;
  ASSERT_OK(env->GetMatchingPaths(
      tsl::io::JoinPath(compile_dir, "*.snapshot.*.pb"), &compile_paths));
  EXPECT_THAT(compile_paths, IsEmpty());

  const HloSnapshot& snapshot = execution.snapshot;

  ASSERT_THAT(snapshot.arguments(), SizeIs(2));
  ASSERT_OK_AND_ASSIGN(Literal arg0,
                       Literal::CreateFromProto(snapshot.arguments(0)));
  EXPECT_EQ(arg0,
            LiteralUtil::CreateR2<float>({{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}}));
  ASSERT_OK_AND_ASSIGN(Literal arg1,
                       Literal::CreateFromProto(snapshot.arguments(1)));
  EXPECT_EQ(arg1, LiteralUtil::CreateR2<float>(
                      {{10.0, 20.0}, {30.0, 40.0}, {50.0, 60.0}}));
  ASSERT_OK_AND_ASSIGN(Literal snapshot_result,
                       Literal::CreateFromProto(snapshot.result()));
  EXPECT_EQ(snapshot_result, LiteralUtil::CreateR2<float>(
                                 {{11.0, 22.0}, {33.0, 44.0}, {55.0, 66.0}}));
}

TEST(StreamExecutorGpuClientTest, CreateErrorBuffer) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));

  xla::Shape shape = ShapeUtil::MakeShape(U32, {3, 2});
  for (PjRtMemorySpace* memory_space : client->memory_spaces()) {
    TF_ASSERT_OK_AND_ASSIGN(
        auto buffer,
        client->CreateErrorBuffer(Internal("foobar"), shape, memory_space));
    EXPECT_THAT(
        buffer->ToLiteral().Await(),
        absl_testing::StatusIs(tsl::error::INTERNAL, HasSubstr("foobar")));
    EXPECT_EQ(buffer->memory_space(), memory_space);
  }
}

TEST(StreamExecutorGpuClientTest, CreateErrorBufferToken) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));

  xla::Shape shape = ShapeUtil::MakeTokenShape();
  for (PjRtMemorySpace* memory_space : client->memory_spaces()) {
    TF_ASSERT_OK_AND_ASSIGN(
        auto buffer,
        client->CreateErrorBuffer(Internal("foobar"), shape, memory_space));
    EXPECT_THAT(
        buffer->ToLiteral().Await(),
        absl_testing::StatusIs(tsl::error::INTERNAL, HasSubstr("foobar")));
    EXPECT_EQ(buffer->memory_space(), memory_space);
  }
}

TEST(StreamExecutorGpuClientTest, PropagateError) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));

  auto shape = xla::ShapeUtil::MakeScalarShape(xla::F32);
  absl::Status input_error = absl::InvalidArgumentError("input error");
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->CreateErrorBuffer(
          input_error, shape,
          *client->addressable_devices()[0]->default_memory_space()));

  static constexpr char const* kAddProgram =
      R"(
HloModule Add.6, entry_computation_layout={(f32[], f32[])->(f32[], f32[])}

ENTRY %Add.6 (a.1: f32[], b.2: f32[]) -> (f32[], f32[]) {
  %a.1 = f32[] parameter(0)
  %b.2 = f32[] parameter(1)
  %add.3 = f32[] add(f32[] %a.1, f32[] %b.2)
  %add.4 = f32[] add(f32[] %add.3, f32[] %add.3)
  ROOT %tuple.5 = (f32[], f32[]) tuple(f32[] %add.3, f32[] %add.4)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          CompileExecutable(kAddProgram, *client));

  TF_ASSERT_OK_AND_ASSIGN(
      auto result,
      executable->Execute({{buffer.get(), buffer.get()}}, /*options=*/{}));

  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0].size(), 2);
  for (const auto& b : result[0]) {
    EXPECT_THAT(b->GetReadyFuture().Await(),
                StatusIs(input_error.code(), HasSubstr(input_error.message())));
  }
}

TEST(StreamExecutorGpuClientTest, PropagateAsyncHostToDeviceDelayedError) {
  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));

  Shape shape = xla::ShapeUtil::MakeScalarShape(xla::F32);
  ASSERT_OK_AND_ASSIGN(
      auto* memory_space,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      auto transfer_manager,
      client->CreateBuffersForAsyncHostToDevice({shape}, memory_space));
  std::unique_ptr<PjRtBuffer> buffer = transfer_manager->RetrieveBuffer(0);

  static constexpr char const* kAddProgram =
      R"(
HloModule Add.6, entry_computation_layout={(f32[], f32[])->(f32[], f32[])}

ENTRY %Add.6 (a.1: f32[], b.2: f32[]) -> (f32[], f32[]) {
  %a.1 = f32[] parameter(0)
  %b.2 = f32[] parameter(1)
  %add.3 = f32[] add(f32[] %a.1, f32[] %b.2)
  %add.4 = f32[] add(f32[] %add.3, f32[] %add.3)
  ROOT %tuple.5 = (f32[], f32[]) tuple(f32[] %add.3, f32[] %add.4)
}
)";
  ASSERT_OK_AND_ASSIGN(auto executable,
                       CompileExecutable(kAddProgram, *client));

  absl::Status input_error =
      absl::UnavailableError("ReadHostBuffer connection timeout");
  std::unique_ptr<tsl::Thread> error_thread(tsl::Env::Default()->StartThread(
      tsl::ThreadOptions(), "set_buffer_error", [&]() {
        // Allow Execute() to enter
        // launch_on_device() and block in
        // BufferSequencingEvent::WaitForEventOnStream()
        // before poisoning the transfer.
        absl::SleepFor(absl::Milliseconds(100));
        transfer_manager->SetBufferError(0, input_error);
      }));

  std::optional<std::vector<Future<>>> returned_futures =
      std::vector<Future<>>();
  ASSERT_OK_AND_ASSIGN(auto result,
                       executable->Execute({{buffer.get(), buffer.get()}},
                                           /*options=*/{}, returned_futures));

  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0].size(), 2);
  ASSERT_EQ(returned_futures->size(), 1);
  EXPECT_THAT((*returned_futures)[0].Await(),
              StatusIs(input_error.code(), HasSubstr(input_error.message())));
  for (const auto& b : result[0]) {
    EXPECT_THAT(b->GetReadyFuture().Await(),
                StatusIs(input_error.code(), HasSubstr(input_error.message())));
  }
}

TEST(StreamExecutorGpuClientTest, DonateWithControlDependency) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  Shape shape = xla::ShapeUtil::MakeScalarShape(xla::F32);
  absl::Status input_error = absl::InvalidArgumentError("input error");
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->CreateErrorBuffer(
          input_error, shape,
          *client->addressable_devices()[0]->default_memory_space()));

  static constexpr absl::string_view kAddProgram =
      R"(
HloModule Add.6, entry_computation_layout={(f32[], f32[])->(f32[], f32[])}

ENTRY %Add.6 (a.1: f32[], b.2: f32[]) -> (f32[], f32[]) {
  %a.1 = f32[] parameter(0)
  %b.2 = f32[] parameter(1)
  %add.3 = f32[] add(f32[] %a.1, f32[] %b.2)
  %add.4 = f32[] add(f32[] %add.3, f32[] %add.3)
  ROOT %tuple.5 = (f32[], f32[]) tuple(f32[] %add.3, f32[] %add.4)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          CompileExecutable(kAddProgram, *client));

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> result,
      executable->Execute({{buffer.get(), buffer.get()}}, /*options=*/{}));

  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0].size(), 2);

  TF_ASSERT_OK_AND_ASSIGN(
      auto another_buffer,
      client->CreateErrorBuffer(
          input_error, shape,
          *client->addressable_devices()[0]->default_memory_space()));
  TF_ASSERT_OK_AND_ASSIGN(another_buffer,
                          another_buffer->DonateWithControlDependency(
                              result[0][0]->GetReadyFuture()));
  EXPECT_THAT(another_buffer->GetReadyFuture().Await(),
              StatusIs(input_error.code(), HasSubstr(input_error.message())));
}

TEST(StreamExecutorGpuClientTest, RuntimeDonationDenial) {
  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));

  Shape shape = ShapeUtil::MakeShapeWithType<float>({});
  std::vector<float> p0_data{1.0f};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> param0,
      client->BufferFromHostBuffer(
          p0_data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          client->memory_spaces()[0], /*device_layout=*/nullptr));

  ASSERT_OK_AND_ASSIGN(auto p0_ref, param0->AcquireExternalReference());
  void* p0_device_buffer = p0_ref->OpaqueDeviceMemoryDataPointer();

  // case 1:  i0^       ->   r0^
  XlaBuilder builder("c");
  auto inp_0 = Parameter(&builder, 0, shape, "i0");
  builder.SetUpAlias({}, 0, {});
  ASSERT_OK_AND_ASSIGN(XlaComputation computation, builder.Build(inp_0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       client->CompileAndLoad(computation, CompileOptions()));

  // Insert input index that denotes input 0 is ineligible to be donated.
  ExecuteOptions execute_options;
  execute_options.non_donatable_input_indices.insert(0);
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> results,
      executable->Execute({{param0.get()}}, execute_options));
  ASSERT_EQ(results[0].size(), 1);

  std::vector<float> expected({1.0f});
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> result_literal,
                       results[0][0]->ToLiteral().Await());
  EXPECT_EQ(result_literal->data<float>(), expected);

  // Expect input 0 buffer is not donated (and thus not deleted);
  ASSERT_OK_AND_ASSIGN(auto result_ref,
                       results[0][0]->AcquireExternalReference());
  void* result_device_buffer = result_ref->OpaqueDeviceMemoryDataPointer();
  EXPECT_FALSE(param0->IsDeleted());
  ASSERT_NE(p0_device_buffer, result_device_buffer);
}

TEST(StreamExecutorGpuClientTest, SendRecvChunked) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));

  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          CompileExecutable(kProgram, *client));

  std::array<float, 2> sent_value = {0.0f, 0.0f};

  // Send buffer to host.
  SendCallback send_callback = {
      /*channel_id=*/1, [&](const PjRtTransferMetadata& m, PjRtChunk chunk,
                            int64_t total_size_in_bytes, bool done) {
        float* data = reinterpret_cast<float*>(chunk.data());
        sent_value[0] = data[0];
        sent_value[1] = data[1];
        return absl::OkStatus();
      }};

  // Recv buffer from host.
  RecvCallback recv_callback = {
      /*channel_id=*/2, [&](const PjRtTransferMetadata& m,
                            std::unique_ptr<CopyToDeviceStream> stream) {
        auto chunk0 = PjRtChunk::AllocateDefault(sizeof(float));
        *reinterpret_cast<float*>(chunk0.data()) = 5.0f;
        CHECK_OK(stream->AddChunk(std::move(chunk0)).Await());

        auto chunk1 = PjRtChunk::AllocateDefault(sizeof(float));
        *reinterpret_cast<float*>(chunk1.data()) = 6.0f;
        CHECK_OK(stream->AddChunk(std::move(chunk1)).Await());

        return absl::OkStatus();
      }};

  // Callbacks for point-to-point communication ops.
  std::vector<std::vector<SendCallback>> send_callbacks = {{send_callback}};
  std::vector<std::vector<RecvCallback>> recv_callbacks = {{recv_callback}};

  ExecuteOptions opts;
  opts.send_callbacks = send_callbacks;
  opts.recv_callbacks = recv_callbacks;

  auto result = executable->Execute(/*argument_handles=*/{{}}, opts);

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> result_literal,
                          ExtractSingleResult(result));
  EXPECT_EQ(sent_value[0], 2.0f);
  EXPECT_EQ(sent_value[1], 3.0f);
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<float>({5.0f, 6.0f}),
                                     *result_literal));
}

TEST(StreamExecutorGpuClientTest, SendErrorNoDeadLock) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));

  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          CompileExecutable(kProgram, *client));

  // Always-failing Send handler.
  SendCallback send_callback = {
      /*channel_id=*/1,
      [&](const PjRtTransferMetadata&, PjRtChunk, int64_t, bool) {
        return Internal("Uh-oh, can send chunk to host");
      }};

  // No-op Recv handler.
  RecvCallback recv_callback = {
      /*channel_id=*/2, [&](const PjRtTransferMetadata& m,
                            std::unique_ptr<CopyToDeviceStream> stream) {
        return absl::OkStatus();
      }};

  // Callbacks for point-to-point communication ops.
  std::vector<std::vector<SendCallback>> send_callbacks = {{send_callback}};
  std::vector<std::vector<RecvCallback>> recv_callbacks = {{recv_callback}};

  ExecuteOptions opts;
  opts.send_callbacks = send_callbacks;
  opts.recv_callbacks = recv_callbacks;

  // Check that send error safely rejected and we do not dead lock.
  TF_ASSERT_OK_AND_ASSIGN(auto result,
                          executable->Execute(/*argument_handles=*/{{}}, opts));
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0].size(), 1);
  auto status = result[0][0]->GetReadyFuture().Await();
  EXPECT_TRUE(
      absl::StrContains(status.message(), "Uh-oh, can send chunk to host"));
}

TEST(StreamExecutorGpuClientTest, RecvErrorNoDeadLock) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));

  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          CompileExecutable(kProgram, *client));

  // No-op Send handler.
  SendCallback send_callback = {
      /*channel_id=*/1, [&](const PjRtTransferMetadata&, PjRtChunk, int64_t,
                            bool) { return absl::OkStatus(); }};

  // Invalid Recv handler that tries to add invalid chunk.
  RecvCallback recv_callback = {
      /*channel_id=*/2, [&](const PjRtTransferMetadata& m,
                            std::unique_ptr<CopyToDeviceStream> stream) {
        auto chunk = PjRtChunk::AllocateDefault(10 * sizeof(float));
        stream->AddChunk(std::move(chunk)).Await().IgnoreError();
        // Return ok status to proceed to corresponding recv-done call.
        return absl::OkStatus();
      }};

  // Callbacks for point-to-point communication ops.
  std::vector<std::vector<SendCallback>> send_callbacks = {{send_callback}};
  std::vector<std::vector<RecvCallback>> recv_callbacks = {{recv_callback}};

  ExecuteOptions opts;
  opts.send_callbacks = send_callbacks;
  opts.recv_callbacks = recv_callbacks;

  // Check that invalid chunk safely rejected and we do not dead lock.
  TF_ASSERT_OK_AND_ASSIGN(auto result,
                          executable->Execute(/*argument_handles=*/{{}}, opts));
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0].size(), 1);
  auto status = result[0][0]->GetReadyFuture().Await();
  EXPECT_TRUE(absl::StrContains(status.message(),
                                "Adding chunk of size 40 would overflow buffer "
                                "of size 8 (0 already transferred)"));
}

TEST(StreamExecutorGpuClientTest, SendErrorWaitsForOutstandingSends) {
  // This test confirms a fix to a use-after-free bug. Specifically:
  // 1) send1's callback fails, 2) send-done1 observes the error and aborts
  // before send-done2, 3) send2's callback runs and references the now-deleted
  // send1 buffer, and 4) the program is still blocked.
  static constexpr absl::string_view kTwoSendsProgram = R"(
    HloModule TwoSends

    ENTRY main() -> f32[2] {
      in_chain = token[] after-all()
      data = f32[2] constant({2, 3})
      send1 = (f32[2], u32[], token[]) send(data, in_chain),
        channel_id=1,
        is_host_transfer=true,
        frontend_attributes={
          _xla_host_transfer_handler_name="undef",
          _xla_host_transfer_rendezvous="undef"
        }
      send2 = (f32[2], u32[], token[]) send(data, in_chain),
        channel_id=2,
        is_host_transfer=true,
        frontend_attributes={
          _xla_host_transfer_handler_name="undef",
          _xla_host_transfer_rendezvous="undef"
        }
      send-done1 = token[] send-done(send1),
        channel_id=1, is_host_transfer=true, control-predecessors={send2}
      send-done2 = token[] send-done(send2),
        channel_id=2, is_host_transfer=true, control-predecessors={send-done1}
      ROOT result = f32[2] add(data, data)
    })";

  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(auto executable,
                       CompileExecutable(kTwoSendsProgram, *client));

  absl::Notification send2_started;
  absl::Notification release_send2;

  // Always-failing Send handler.
  SendCallback send_callback1 = {
      /*channel_id=*/1, [](const PjRtTransferMetadata&, PjRtChunk, int64_t,
                           bool) { return Internal("Fake send failure"); }};

  // Send handler that blocks until the test releases it. The wait is bounded,
  // so that an unexpected schedule fails the test instead of deadlocking it.
  SendCallback send_callback2 = {
      /*channel_id=*/2,
      [&](const PjRtTransferMetadata&, PjRtChunk, int64_t, bool) {
        send2_started.Notify();
        release_send2.WaitForNotificationWithTimeout(absl::Seconds(30));
        return absl::OkStatus();
      }};

  std::vector<std::vector<SendCallback>> send_callbacks = {
      {send_callback1, send_callback2}};
  std::vector<std::vector<RecvCallback>> recv_callbacks = {{}};

  ExecuteOptions opts;
  opts.send_callbacks = send_callbacks;
  opts.recv_callbacks = recv_callbacks;
  ASSERT_OK_AND_ASSIGN(auto result,
                       executable->Execute(/*argument_handles=*/{{}}, opts));
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0].size(), 1);
  Future<> ready = result[0][0]->GetReadyFuture();

  // Ensure send2 has started, then wait to allow time for send1 to fail.
  // Test the promise is still not ready since send2 is waiting for release,
  // then release it and assure clean completion with expected error.
  ASSERT_TRUE(send2_started.WaitForNotificationWithTimeout(absl::Seconds(60)));
  absl::SleepFor(absl::Milliseconds(100));
  EXPECT_FALSE(ready.IsReady());
  release_send2.Notify();
  const absl::Status status = ready.Await();
  EXPECT_THAT(status, StatusIs(absl::StatusCode::kInternal,
                               HasSubstr("Fake send failure")));
}

TEST(StreamExecutorGpuClientTest, SendErrorWaitsForPendingSendAfterPruning) {
  // Like SendErrorWaitsForOutstandingSends, but many sends complete while
  // `blocked` is pending, so the outstanding sends are pruned several times.
  constexpr int kNumCompletedSends = 150;
  constexpr absl::string_view kHostTransfer =
      R"(is_host_transfer=true, frontend_attributes={)"
      R"(_xla_host_transfer_handler_name="undef", )"
      R"(_xla_host_transfer_rendezvous="undef"})";
  std::string completed_sends;
  std::string prev = "blocked";
  for (int i = 0; i < kNumCompletedSends; ++i) {
    absl::StrAppendFormat(
        &completed_sends,
        "send%1$d = (f32[2], u32[], token[]) send(data, tok), channel_id=%2$d, "
        "%3$s, control-predecessors={%4$s}\n"
        "send%1$d-done = token[] send-done(send%1$d), channel_id=%2$d, "
        "is_host_transfer=true\n",
        i, /*channel_id=*/3 + i, kHostTransfer, prev);
    prev = absl::StrFormat("send%d-done", i);
  }
  std::string hlo = absl::StrFormat(R"(
    HloModule PruneSends
    ENTRY main() -> f32[2] {
      tok = token[] after-all()
      data = f32[2] constant({2, 3})
      blocked = (f32[2], u32[], token[]) send(data, tok), channel_id=1, %1$s
      %2$s
      failing = (f32[2], u32[], token[]) send(data, tok), channel_id=2, %1$s,
        control-predecessors={%3$s}
      failing-done = token[] send-done(failing),
        channel_id=2, is_host_transfer=true
      blocked-done = token[] send-done(blocked),
        channel_id=1, is_host_transfer=true, control-predecessors={failing-done}
      ROOT result = f32[2] add(data, data)
    })",
                                    kHostTransfer, completed_sends, prev);

  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(auto executable, CompileExecutable(hlo, *client));

  absl::Notification blocked_started;
  absl::Notification release_blocked;
  auto block = [&](const PjRtTransferMetadata&, PjRtChunk, int64_t, bool) {
    blocked_started.Notify();
    release_blocked.WaitForNotificationWithTimeout(absl::Seconds(30));
    return absl::OkStatus();
  };
  auto fail = [](const PjRtTransferMetadata&, PjRtChunk, int64_t, bool) {
    return Internal("Fake send failure");
  };
  auto ok = [](const PjRtTransferMetadata&, PjRtChunk, int64_t, bool) {
    return absl::OkStatus();
  };
  std::vector<SendCallback> callbacks = {{/*channel_id=*/1, block},
                                         {/*channel_id=*/2, fail}};
  for (int i = 0; i < kNumCompletedSends; ++i) {
    callbacks.push_back({/*channel_id=*/3 + i, ok});
  }
  std::vector<std::vector<SendCallback>> send_callbacks = {callbacks};
  std::vector<std::vector<RecvCallback>> recv_callbacks = {{}};
  ExecuteOptions opts;
  opts.send_callbacks = send_callbacks;
  opts.recv_callbacks = recv_callbacks;
  ASSERT_OK_AND_ASSIGN(auto result,
                       executable->Execute(/*argument_handles=*/{{}}, opts));
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0].size(), 1);
  Future<> ready = result[0][0]->GetReadyFuture();

  ASSERT_TRUE(
      blocked_started.WaitForNotificationWithTimeout(absl::Seconds(60)));
  absl::SleepFor(absl::Milliseconds(100));
  EXPECT_FALSE(ready.IsReady());
  release_blocked.Notify();
  EXPECT_THAT(ready.Await(), StatusIs(absl::StatusCode::kInternal,
                                      HasSubstr("Fake send failure")));
}

// User-defined data type to be passed to FFI handler via the execute context
// side channel.

TEST(StreamExecutorGpuClientTest, ForwardUserDataToFfiHandler) {
  static constexpr char const* kProgram = R"(
    HloModule ffi_handler
    ENTRY main {
      ROOT %custom-call = f32[4] custom-call(),
                          custom_call_target="MemsetFromValue",
                          api_version=API_VERSION_TYPED_FFI
    })";

  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          CompileExecutable(kProgram, *client));

  ExecuteContext context;
  TF_ASSERT_OK(context.ffi_context().Emplace<MemsetValue>(42.0f));

  ExecuteOptions opts;
  opts.context = &context;

  auto result = executable->Execute(/*argument_handles=*/{{}}, opts);

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> result_literal,
                          ExtractSingleResult(result));
  EXPECT_TRUE(LiteralTestUtil::Equal(
      LiteralUtil::CreateR1<float>({42.0f, 42.0f, 42.0f, 42.0f}),
      *result_literal));
}

TEST(StreamExecutorGpuClientTest, PassAttrToFfiHandler) {
  static constexpr char const* kProgram = R"(
    HloModule ffi_handler
    ENTRY main {
      ROOT %custom-call = f32[4] custom-call(),
          custom_call_target="MemsetFromAttr",
          api_version=API_VERSION_TYPED_FFI,
          backend_config={"custom_call_backend_config": {"attributes": "{attr = 3.0 : f32}"}}
    })";

  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          CompileExecutable(kProgram, *client));

  ExecuteOptions opts;
  auto result = executable->Execute(/*argument_handles=*/{{}}, opts);
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> result_literal,
                          ExtractSingleResult(result));
  EXPECT_TRUE(LiteralTestUtil::Equal(
      LiteralUtil::CreateR1<float>({3.0f, 3.0f, 3.0f, 3.0f}), *result_literal));
}

// Blocks host execution and then device execution until execution timeout
// handlers unblock them.
struct ExecutionTimeoutState {
  absl::Notification host_timeout;
  absl::Notification device_timeout;
};

static absl::Status BlockUntilTimeout(se::Stream* stream,
                                      ffi::Result<ffi::AnyBuffer>,
                                      ExecutionTimeoutState* state) {
  state->host_timeout.WaitForNotification();
  return stream->DoHostCallback(
      [state] { state->device_timeout.WaitForNotification(); });
}

XLA_FFI_DEFINE_HANDLER(kBlockUntilTimeout, BlockUntilTimeout,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Ret<ffi::AnyBuffer>()
                           .Ctx<ffi::UserData<ExecutionTimeoutState>>());

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "BlockUntilTimeout", "CUDA",
                         kBlockUntilTimeout);
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "BlockUntilTimeout", "ROCM",
                         kBlockUntilTimeout);

TEST(StreamExecutorGpuClientTest, ExecutionTimeoutHandlers) {
  static constexpr char const* kProgram = R"(
    HloModule execution_timeout
    ENTRY main {
      ROOT %custom-call = f32[4] custom-call(),
                          custom_call_target="BlockUntilTimeout",
                          api_version=API_VERSION_TYPED_FFI
    })";

  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(auto executable, CompileExecutable(kProgram, *client));

  ExecuteContext context;
  ASSERT_OK(context.ffi_context().Emplace<ExecutionTimeoutState>());
  ASSERT_OK_AND_ASSIGN(ExecutionTimeoutState * state,
                       context.ffi_context().Lookup<ExecutionTimeoutState>());

  // Execution can complete only if both timeout handlers are called.
  gpu::GpuExecutableRunOptions* run_options =
      absl::down_cast<CommonPjRtClient*>(client.get())
          ->raw_client()
          ->down_cast<PjRtStreamExecutorRawClient>()
          ->mutable_gpu_run_options();
  ASSERT_NE(run_options, nullptr);

  run_options->set_execution_timeout_handlers([state] {
    std::vector<gpu::ExecutionTimeoutHandler> handlers;
    handlers.push_back({gpu::ExecutionTimeoutHandler::Scope::kHost,
                        absl::Milliseconds(100),
                        [state](absl::string_view, absl::Duration) {
                          state->host_timeout.Notify();
                        }});
    handlers.push_back({gpu::ExecutionTimeoutHandler::Scope::kDevice,
                        absl::Milliseconds(100),
                        [state](absl::string_view, absl::Duration) {
                          state->device_timeout.Notify();
                        }});
    return handlers;
  });

  ExecuteOptions opts;
  opts.context = &context;

  auto result = executable->Execute(/*argument_handles=*/{{}}, opts);
  EXPECT_OK(ExtractSingleResult(result));
}

TEST(StreamExecutorGpuClientTest, ToLiteralAsync) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_GE(client->addressable_devices().size(), 1);

  auto* d = client->addressable_devices()[0];
  auto src_literal = LiteralUtil::CreateR1<float>({41.0f, 42.0f, 43.0f, 44.0f});
  TF_ASSERT_OK_AND_ASSIGN(
      auto transfer_manager,
      client->CreateBuffersForAsyncHostToDevice({src_literal.shape()},
                                                *d->default_memory_space()));
  auto buffer = transfer_manager->RetrieveBuffer(0);

  absl::Mutex mu;
  auto literal = std::make_shared<Literal>(
      ShapeUtil::DeviceShapeToHostShape(buffer->on_device_shape()));
  bool got_literal = false;

  TF_ASSERT_OK(
      transfer_manager->TransferLiteralToBuffer(0, src_literal, [&]() {}));

  buffer->ToLiteral(literal.get()).OnReady([&](absl::Status s) {
    absl::MutexLock l(mu);
    TF_ASSERT_OK(s);
    got_literal = true;
  });
  buffer.reset();

  {
    absl::MutexLock l(mu);
    mu.Await(absl::Condition(&got_literal));
  }

  ASSERT_TRUE(ShapeUtil::Compatible(src_literal.shape(), literal->shape()));
  ASSERT_EQ(src_literal.data<float>(),
            literal->Relayout(src_literal.shape().layout()).data<float>());
}

TEST(StreamExecutorGpuClientTest, ToLiteralAsyncWithNonCompactLayout) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_GE(client->addressable_devices().size(), 1);

  xla::Shape transposed_shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::S32, {2, 3}, /*minor_to_major=*/{0, 1});
  xla::Literal src_literal = xla::LiteralUtil::CreateR2WithLayout<int32_t>(
      {{3, 14, 25}, {36, 47, 58}}, transposed_shape.layout());

  PjRtClient::ShapeSpec spec;
  spec.element_type = src_literal.shape().element_type();
  spec.dims = DimensionVector(src_literal.shape().dimensions().begin(),
                              src_literal.shape().dimensions().end());
  std::vector<std::optional<xla::Layout>> device_layouts = {
      std::make_optional(transposed_shape.layout())};
  TF_ASSERT_OK_AND_ASSIGN(
      auto transfer_manager,
      client->CreateBuffersForAsyncHostToDevice(
          {spec}, device_layouts,
          client->addressable_devices()[0]->memory_spaces()[0]));
  auto buffer = transfer_manager->RetrieveBuffer(0);

  absl::Notification n;
  auto literal = std::make_shared<Literal>(
      ShapeUtil::DeviceShapeToHostShape(buffer->on_device_shape()));

  TF_ASSERT_OK(
      transfer_manager->TransferLiteralToBuffer(0, src_literal, [&]() {}));

  buffer->ToLiteral(literal.get()).OnReady([&](absl::Status s) {
    TF_ASSERT_OK(s);
    n.Notify();
  });
  buffer.reset();

  n.WaitForNotification();

  ASSERT_TRUE(ShapeUtil::Compatible(src_literal.shape(), literal->shape()));
  ASSERT_EQ(src_literal.data<int32_t>(),
            literal->Relayout(src_literal.shape().layout()).data<int32_t>());
}

TEST(StreamExecutorGpuClientTest, ToLiteralAsyncWithDifferentMajorToMinor) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_GE(client->addressable_devices().size(), 1);

  xla::Shape shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::S32, {2, 3}, /*minor_to_major=*/{1, 0});
  xla::Literal src_literal = xla::LiteralUtil::CreateR2WithLayout<int32_t>(
      {{3, 14, 25}, {36, 47, 58}}, shape.layout());

  PjRtClient::ShapeSpec spec;
  spec.element_type = src_literal.shape().element_type();
  spec.dims = DimensionVector(src_literal.shape().dimensions().begin(),
                              src_literal.shape().dimensions().end());
  xla::Shape transposed_shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::S32, {2, 3}, /*minor_to_major=*/{0, 1});
  std::vector<std::optional<xla::Layout>> device_layouts = {
      std::make_optional(transposed_shape.layout())};
  TF_ASSERT_OK_AND_ASSIGN(
      auto transfer_manager,
      client->CreateBuffersForAsyncHostToDevice(
          {spec}, device_layouts,
          client->addressable_devices()[0]->memory_spaces()[0]));
  auto buffer = transfer_manager->RetrieveBuffer(0);

  absl::Notification n;
  auto literal = std::make_shared<Literal>(shape);

  TF_ASSERT_OK(
      transfer_manager->TransferLiteralToBuffer(0, src_literal, [&]() {}));

  buffer->ToLiteral(literal.get()).OnReady([&](absl::Status s) {
    TF_ASSERT_OK(s);
    n.Notify();
  });
  buffer.reset();

  n.WaitForNotification();

  ASSERT_TRUE(ShapeUtil::Compatible(src_literal.shape(), literal->shape()));
  ASSERT_EQ(src_literal.data<int32_t>(),
            literal->Relayout(src_literal.shape().layout()).data<int32_t>());
}

TEST(StreamExecutorGpuClientTest, ToLiteralAsyncToken) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_GE(client->addressable_devices().size(), 1);

  xla::Literal literal = xla::LiteralUtil::CreateToken();

  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostLiteral(
          literal, client->addressable_devices()[0]->memory_spaces()[0]));
  TF_ASSERT_OK(buffer->GetReadyFuture().Await());

  absl::Notification n;

  buffer->ToLiteral(&literal).OnReady([&](absl::Status s) {
    TF_ASSERT_OK(s);
    n.Notify();
  });
  buffer.reset();

  n.WaitForNotification();
}

TEST(StreamExecutorGpuClientTest, AsyncTransferToken) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_GE(client->addressable_devices().size(), 1);

  xla::Shape shape = ShapeUtil::MakeTokenShape();
  TF_ASSERT_OK_AND_ASSIGN(
      auto transfer_manager,
      client->CreateBuffersForAsyncHostToDevice(
          {shape}, client->addressable_devices()[0]->memory_spaces()[0]));
  auto buffer = transfer_manager->RetrieveBuffer(0);
  auto ready_future = buffer->GetReadyFuture();
  EXPECT_FALSE(ready_future.IsReady());

  TF_ASSERT_OK(transfer_manager->TransferRawDataToBuffer(0, absl::string_view(),
                                                         []() {}));

  TF_ASSERT_OK_AND_ASSIGN(auto literal, buffer->ToLiteral().Await());
  EXPECT_TRUE(literal->shape().IsToken());
}

TEST(StreamExecutorGpuClientTest, ToLiteralAsyncBeforeBufferReady) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_GE(client->addressable_devices().size(), 1);

  auto* d = client->addressable_devices()[0];
  auto src_literal = LiteralUtil::CreateR1<float>({41.0f, 42.0f, 43.0f, 44.0f});
  TF_ASSERT_OK_AND_ASSIGN(
      auto transfer_manager,
      client->CreateBuffersForAsyncHostToDevice({src_literal.shape()},
                                                *d->default_memory_space()));
  auto buffer = transfer_manager->RetrieveBuffer(0);

  absl::Mutex mu;
  auto literal = std::make_shared<Literal>(
      ShapeUtil::DeviceShapeToHostShape(buffer->on_device_shape()));
  bool got_literal = false;

  buffer->ToLiteral(literal.get()).OnReady([&](absl::Status s) {
    absl::MutexLock l(mu);
    TF_ASSERT_OK(s);
    got_literal = true;
  });

  absl::SleepFor(absl::Milliseconds(10));
  ASSERT_FALSE(got_literal);
  TF_ASSERT_OK(
      transfer_manager->TransferLiteralToBuffer(0, src_literal, [&]() {}));

  buffer.reset();

  {
    absl::MutexLock l(mu);
    mu.Await(absl::Condition(&got_literal));
  }

  ASSERT_TRUE(ShapeUtil::Compatible(src_literal.shape(), literal->shape()));
  ASSERT_EQ(src_literal.data<float>(),
            literal->Relayout(src_literal.shape().layout()).data<float>());
}

TEST(StreamExecutorGpuClientTest, FromHostAsync) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_GE(client->addressable_devices().size(), 1);

  auto* d = client->addressable_devices()[0];
  std::vector<Literal> src_literals;
  std::vector<Shape> src_shapes;
  for (int i = 0; i < 4; ++i) {
    std::vector<float> data(i + 1);
    absl::c_iota(data, static_cast<float>(i + 10));
    src_literals.emplace_back(LiteralUtil::CreateR1<float>(data));
    src_shapes.push_back(src_literals.back().shape());
  }
  TF_ASSERT_OK_AND_ASSIGN(auto transfer_manager,
                          client->CreateBuffersForAsyncHostToDevice(
                              src_shapes, *d->default_memory_space()));
  std::vector<std::unique_ptr<PjRtBuffer>> buffers;
  for (int i = 0; i < src_shapes.size(); ++i) {
    buffers.emplace_back(transfer_manager->RetrieveBuffer(i));
  }

  for (int i = 0; i < src_shapes.size(); ++i) {
    TF_ASSERT_OK(transfer_manager->TransferRawDataToBuffer(
        i,
        absl::string_view(static_cast<char*>(src_literals[i].untyped_data()),
                          src_literals[i].size_bytes()),
        [&]() {}));
  }

  absl::Mutex mu;
  std::vector<std::shared_ptr<Literal>> literals;
  int got_literal_count = 0;
  int got_callback_count = 0;

  for (auto& buffer : buffers) {
    literals.push_back(std::make_shared<Literal>(
        ShapeUtil::DeviceShapeToHostShape(buffer->on_device_shape())));
    buffer->ToLiteral(literals.back().get()).OnReady([&](absl::Status s) {
      absl::MutexLock l(mu);
      TF_ASSERT_OK(s);
      ++got_literal_count;
    });
    buffer->GetReadyFuture().OnReady([&](absl::Status s) {
      absl::MutexLock l(mu);
      TF_ASSERT_OK(s);
      ++got_callback_count;
    });
    buffer.reset();
  }

  {
    auto done = [&]() {
      return got_literal_count == src_literals.size() &&
             got_callback_count == src_literals.size();
    };
    absl::MutexLock l(mu);
    mu.Await(absl::Condition(&done));
  }

  for (int i = 0; i < src_literals.size(); ++i) {
    ASSERT_TRUE(
        ShapeUtil::Compatible(src_literals[i].shape(), literals[i]->shape()));
    ASSERT_EQ(
        src_literals[i].data<float>(),
        literals[i]->Relayout(src_literals[i].shape().layout()).data<float>());
  }
}

TEST(StreamExecutorGpuClientTest, FromHostAsyncPinnedHost) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_GE(client->addressable_devices().size(), 1);
  TF_ASSERT_OK_AND_ASSIGN(
      auto* pinned_memory_space,
      client->addressable_devices()[0]->memory_space_by_kind(
          PinnedHostMemorySpace::kKind));

  std::vector<Literal> src_literals;
  std::vector<Shape> src_shapes;
  for (int i = 0; i < 4; ++i) {
    std::vector<float> data(i + 1);
    absl::c_iota(data, static_cast<float>(i + 10));
    src_literals.emplace_back(LiteralUtil::CreateR1<float>(data));
    src_shapes.push_back(src_literals.back().shape());
  }
  TF_ASSERT_OK_AND_ASSIGN(auto transfer_manager,
                          client->CreateBuffersForAsyncHostToDevice(
                              src_shapes, pinned_memory_space));
  std::vector<std::unique_ptr<PjRtBuffer>> buffers;
  for (int i = 0; i < src_shapes.size(); ++i) {
    buffers.emplace_back(transfer_manager->RetrieveBuffer(i));
  }

  for (int i = 0; i < src_shapes.size(); ++i) {
    TF_ASSERT_OK(transfer_manager->TransferRawDataToBuffer(
        i,
        absl::string_view(static_cast<char*>(src_literals[i].untyped_data()),
                          src_literals[i].size_bytes()),
        [&]() {}));
  }

  absl::Mutex mu;
  std::vector<std::shared_ptr<Literal>> literals;
  int got_literal_count = 0;
  int got_callback_count = 0;

  for (auto& buffer : buffers) {
    literals.push_back(std::make_shared<Literal>(
        ShapeUtil::DeviceShapeToHostShape(buffer->on_device_shape())));
    buffer->ToLiteral(literals.back().get()).OnReady([&](absl::Status s) {
      absl::MutexLock l(mu);
      TF_ASSERT_OK(s);
      ++got_literal_count;
    });
    buffer->GetReadyFuture().OnReady([&](absl::Status s) {
      absl::MutexLock l(mu);
      TF_ASSERT_OK(s);
      ++got_callback_count;
    });
    buffer.reset();
  }

  {
    auto done = [&]() {
      return got_literal_count == src_literals.size() &&
             got_callback_count == src_literals.size();
    };
    absl::MutexLock l(mu);
    mu.Await(absl::Condition(&done));
  }

  for (int i = 0; i < src_literals.size(); ++i) {
    ASSERT_TRUE(
        ShapeUtil::Compatible(src_literals[i].shape(), literals[i]->shape()));
    ASSERT_EQ(
        src_literals[i].data<float>(),
        literals[i]->Relayout(src_literals[i].shape().layout()).data<float>());
  }
}

TEST(StreamExecutorGpuClientTest, FromHostAsyncPinnedHostChunked) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtClient> client,
      GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_THAT(client->addressable_devices(), SizeIs(Gt(0)));
  TF_ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memspace,
      client->addressable_devices()[0]->memory_space_by_kind(
          PinnedHostMemorySpace::kKind));
  std::vector<float> data{1, 3, 5, 7, 11, 13, 17, 19};
  Shape shape = ShapeUtil::MakeShape(F32, {static_cast<int64_t>(data.size())});
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtClient::AsyncHostToDeviceTransferManager> txm,
      client->CreateBuffersForAsyncHostToDevice({shape}, memspace));
  std::unique_ptr<PjRtBuffer> buf = txm->RetrieveBuffer(0);
  ASSERT_THAT(buf->GetReadyFuture().IsReady(), Eq(false));

  absl::string_view raw_view(reinterpret_cast<char*>(data.data()),
                             data.size() * sizeof(data[0]));
  int offset = 0;
  while (true) {
    int end = offset + 3;  // unaligned chunk size
    if (end > raw_view.size()) {
      end = raw_view.size();
    }
    int sz = end - offset;
    bool reaches_end = end == raw_view.size();
    TF_ASSERT_OK(txm->TransferRawDataToSubBuffer(
        /*buffer_index=*/0, raw_view.data() + offset, offset, sz, reaches_end,
        /*on_done=*/[]() {}));
    if (reaches_end) {
      break;
    }
    offset = end;
  }
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> lit,
                          buf->ToLiteral().Await());
  EXPECT_THAT(lit->data<float>(), ElementsAreArray(data));
}

TEST(StreamExecutorGpuClientTest, DeleteBufferThenFulfillBufferNoDeadLock) {
  if (tsl::kIsOpenSource) {
    GTEST_SKIP() << "This test is skipped in OSS CI environments.";
  }

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                          GetStreamExecutorGpuClient(GpuClientOptions()));
  ASSERT_THAT(client->addressable_devices(), SizeIs(Gt(0)));
  TF_ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memspace,
      client->addressable_devices()[0]->memory_space_by_kind(
          PinnedHostMemorySpace::kKind));
  std::vector<float> data{1, 3, 5, 7, 11, 13, 17, 19};
  Shape shape = ShapeUtil::MakeShape(F32, {static_cast<int64_t>(data.size())});
  // On ROCm, 10k buffers can hit vm.max_map_count, causing
  // pthread_create to fail.
  const int num_buffers =
      (client->platform_name() == xla::RocmName()) ? 2000 : 10000;
  std::vector<std::unique_ptr<PjRtClient::AsyncHostToDeviceTransferManager>>
      txms;
  for (int i = 0; i < num_buffers; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtClient::AsyncHostToDeviceTransferManager> txm,
        client->CreateBuffersForAsyncHostToDevice({shape}, memspace));
    std::unique_ptr<PjRtBuffer> buf = txm->RetrieveBuffer(0);
    ASSERT_THAT(buf->GetReadyFuture().IsReady(), Eq(false));
    txms.push_back(std::move(txm));
    // Delete the buffer
  }

  // At this point, we have num_buffers buffers pending deallocation.

  absl::string_view raw_view(reinterpret_cast<char*>(data.data()),
                             data.size() * sizeof(data[0]));
  for (auto& txm : txms) {
    int offset = 0;
    while (true) {
      int end = offset + 3;  // unaligned chunk size
      if (end > raw_view.size()) {
        end = raw_view.size();
      }
      int sz = end - offset;
      bool reaches_end = end == raw_view.size();
      TF_ASSERT_OK(txm->TransferRawDataToSubBuffer(
          /*buffer_index=*/0, raw_view.data() + offset, offset, sz, reaches_end,
          /*on_done=*/[]() {}));
      if (reaches_end) {
        break;
      }
      offset = end;
    }
  }
}

TEST(StreamExecutorGpuClientTest, CopyRawToHostFullBuffer) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  auto literal = xla::LiteralUtil::CreateR1<float>({41.0f, 42.0f});
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(literal, client->memory_spaces()[0]));

  TF_ASSERT_OK_AND_ASSIGN(int64_t size, buffer->GetOnDeviceSizeInBytes());
  void* dst = tsl::port::AlignedMalloc(
      size, static_cast<std::align_val_t>(tsl::Allocator::kAllocatorAlignment));

  auto result = buffer->CopyRawToHost(dst, 0, size);
  TF_EXPECT_OK(result.Await());
  EXPECT_EQ(*(static_cast<float*>(dst)), 41.0f);
  EXPECT_EQ(*(static_cast<float*>(dst) + 1), 42.0f);

  tsl::port::AlignedSizedFree(
      dst, size,
      static_cast<std::align_val_t>(tsl::Allocator::kAllocatorAlignment));
}

TEST(StreamExecutorGpuClientTest, CopyRawToHostSubBuffer) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  auto literal = xla::LiteralUtil::CreateR1<float>({41.0f, 42.0f});

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(literal, client->memory_spaces()[0]));
  TF_ASSERT_OK_AND_ASSIGN(int64_t size, buffer->GetOnDeviceSizeInBytes());
  void* dst = tsl::port::AlignedMalloc(
      size, static_cast<std::align_val_t>(tsl::Allocator::kAllocatorAlignment));

  auto result = buffer->CopyRawToHost(dst, 0, sizeof(float));
  TF_EXPECT_OK(result.Await());
  EXPECT_EQ(*(static_cast<float*>(dst)), 41.0f);

  tsl::port::AlignedSizedFree(
      dst, size,
      static_cast<std::align_val_t>(tsl::Allocator::kAllocatorAlignment));
}

TEST(StreamExecutorGpuClientTest, CopyRawToHostOutOfRange) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  auto literal = xla::LiteralUtil::CreateR1<float>({41.0f, 42.0f});

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(literal, client->memory_spaces()[0]));
  TF_ASSERT_OK_AND_ASSIGN(int64_t size, buffer->GetOnDeviceSizeInBytes());
  void* dst = tsl::port::AlignedMalloc(
      size, static_cast<std::align_val_t>(tsl::Allocator::kAllocatorAlignment));

  auto result = buffer->CopyRawToHost(dst, 1, size);
  EXPECT_THAT(result.Await(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     HasSubstr("invalid offset 1")));
  tsl::port::AlignedSizedFree(
      dst, size,
      static_cast<std::align_val_t>(tsl::Allocator::kAllocatorAlignment));

  // The future returned by buffer->CopyRawToHost() may be resolve to an error
  // before the prior buffer->BufferFromHostLiteral() is done. Make sure
  // `literal` is alive long enough to avoid use-after-free. See the comment in
  // PjRtStreamExecutorBuffer::CopyRawToHost() for details.
  TF_EXPECT_OK(buffer->GetReadyFuture().Await());
}

TEST(StreamExecutorGpuClientTest, CopyRawToHostFuture) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  auto literal = xla::LiteralUtil::CreateR1<float>({41.0f, 42.0f});
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(literal, client->memory_spaces()[0]));

  auto [dst_promise, dst_future] = xla::MakePromise<void*>();

  TF_ASSERT_OK_AND_ASSIGN(int64_t size, buffer->GetOnDeviceSizeInBytes());
  auto ready = buffer->GetReadyFuture();
  auto result = buffer->CopyRawToHostFuture(dst_future, 0, size);

  // Drop the buffer before fulfilling `dst`. The transfer should still keep
  // the buffer alive.
  buffer.reset();
  ready.OnReady([dst_promise = std::move(dst_promise),
                 size](absl::Status status) mutable {
    void* dst = tsl::port::AlignedMalloc(
        size,
        static_cast<std::align_val_t>(tsl::Allocator::kAllocatorAlignment));
    dst_promise.Set(dst);
  });

  TF_EXPECT_OK(result.Await());
  TF_ASSERT_OK_AND_ASSIGN(auto* dst, dst_future.Await());
  EXPECT_EQ(*(static_cast<float*>(dst)), 41.0f);
  EXPECT_EQ(*(static_cast<float*>(dst) + 1), 42.0f);

  tsl::port::AlignedSizedFree(
      dst, size,
      static_cast<std::align_val_t>(tsl::Allocator::kAllocatorAlignment));
}

TEST(StreamExecutorGpuClientTest, CreateMixOfErrorBuffers) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_GE(client->addressable_devices().size(), 1);

  std::vector<Literal> src_literals;
  std::vector<Shape> src_shapes;
  for (int i = 0; i < 4; ++i) {
    std::vector<float> data(i + 1);
    absl::c_iota(data, static_cast<float>(i + 10));
    src_literals.emplace_back(LiteralUtil::CreateR1<float>(data));
    src_shapes.push_back(src_literals.back().shape());
  }
  TF_ASSERT_OK_AND_ASSIGN(
      auto transfer_manager,
      client->CreateBuffersForAsyncHostToDevice(
          src_shapes, client->addressable_devices()[0]->memory_spaces()[0]));
  std::vector<std::unique_ptr<PjRtBuffer>> buffers;
  for (int i = 0; i < src_shapes.size(); ++i) {
    buffers.emplace_back(transfer_manager->RetrieveBuffer(i));
  }

  absl::Mutex mu;
  int got_callback_count = 0;
  for (int i = 0; i < 4; ++i) {
    auto& buffer = buffers[i];
    if (i == 0 || i == 3) {
      TF_ASSERT_OK(transfer_manager->TransferLiteralToBuffer(i, src_literals[i],
                                                             [&]() {}));
      buffer->GetReadyFuture().OnReady([&](absl::Status s) {
        absl::MutexLock l(mu);
        TF_ASSERT_OK(s);
        ++got_callback_count;
      });
    } else {
      absl::Status error = Internal("error %d", i);
      transfer_manager->SetBufferError(i, error);
      buffer->GetReadyFuture().OnReady(
          [error, &mu, &got_callback_count](absl::Status s) {
            absl::MutexLock l(mu);
            ASSERT_EQ(s, error);
            ++got_callback_count;
          });
    }
    buffer.reset();
  }

  {
    auto done = [&]() { return got_callback_count == src_literals.size(); };
    absl::MutexLock l(mu);
    QCHECK(mu.AwaitWithTimeout(absl::Condition(&done), absl::Seconds(60)));
  }
}

TEST(GpuTopology, FromProto) {
  GpuTopologyProto msg;
  ASSERT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
      R"pb(
        platform_version: "platform_version"
        num_partitions: 2
        num_hosts_per_partition: 1
        num_devices_per_host: 3
      )pb",
      &msg));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<const GpuTopology> gpu_topology,
                       GpuTopology::FromProto(msg));
  EXPECT_THAT(gpu_topology->platform_version(), "platform_version");
  EXPECT_THAT(gpu_topology->num_partitions(), 2);
  EXPECT_THAT(gpu_topology->num_hosts_per_partition(), 1);
  EXPECT_THAT(gpu_topology->num_devices_per_host(), 3);
}

TEST(GpuTopology, ToProto) {
  GpuTopology gpu_topology(
      /*platform_version=*/"platform_version",
      /*num_partitions=*/2,
      /*num_hosts_per_partition=*/1,
      /*num_devices_per_host=*/3);
  GpuTopologyProto msg = gpu_topology.ToProto();
  EXPECT_THAT(msg.platform_version(), "platform_version");
  EXPECT_THAT(msg.num_partitions(), 2);
  EXPECT_THAT(msg.num_hosts_per_partition(), 1);
  EXPECT_THAT(msg.num_devices_per_host(), 3);
}

TEST(StreamExecutorGpuClientTest, GpuDeviceDescriptionTest) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  for (int device_index = 0; device_index < client->device_count();
       device_index++) {
    PjRtDevice* device = client->devices()[device_index];
    auto coords = absl::down_cast<const PjRtStreamExecutorDeviceDescription&>(
                      device->description())
                      .coords();
    // All devices are in the same partition & process.
    EXPECT_THAT(coords, ElementsAre(0, 0, device->local_device_id().value()));
  }
}

TEST(StreamExecutorGpuClientTest, GpuDeviceMemoryLimit) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  for (const auto& device : client->devices()) {
    const auto& attributes = device->description().Attributes();
    const auto it = attributes.find("device_memory_bytes_limit");
    ASSERT_NE(it, attributes.end());
    ASSERT_TRUE(std::holds_alternative<int64_t>(it->second));
    EXPECT_GT(std::get<int64_t>(it->second), 1 << 30);
  }
}

TEST(StreamExecutorGpuClientTest, GpuDeviceSharedMemoryInfo) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  for (const auto& device : client->devices()) {
    auto value = device->description()
                     .Attributes()
                     .find("shared_memory_per_block_optin")
                     ->second;
    int64_t shared_memory_per_block_optin = std::get<int64_t>(value);
    EXPECT_GT(shared_memory_per_block_optin, 0);
  }
}

TEST(PjRtCpuClientTest, CopyToMemorySpace) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  xla::Shape shape = xla::ShapeUtil::MakeShape(S32, {128, 256});
  TF_ASSERT_OK_AND_ASSIGN(auto literal, xla::MakeFakeLiteral(shape));
  for (auto* memory_space : client->memory_spaces()) {
    TF_ASSERT_OK_AND_ASSIGN(
        auto buffer, client->BufferFromHostLiteral(literal, memory_space));
    TF_ASSERT_OK_AND_ASSIGN(buffer,
                            buffer->CopyToMemorySpace(buffer->memory_space()));
    TF_ASSERT_OK_AND_ASSIGN(auto received_literal, buffer->ToLiteral().Await());
    EXPECT_EQ(*received_literal, literal);
  }
}

TEST(PjRtCpuClientTest, CopyToMemorySpaceWithCustomLayout) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  xla::Shape shape = xla::ShapeUtil::MakeShape(S32, {128, 256});
  TF_ASSERT_OK_AND_ASSIGN(auto literal, xla::MakeFakeLiteral(shape));
  Layout device_layout = LayoutUtil::MakeAscendingLayout(2);
  for (auto* memory_space : client->memory_spaces()) {
    TF_ASSERT_OK_AND_ASSIGN(
        auto buffer,
        client->BufferFromHostLiteral(literal, memory_space, &device_layout));
    TF_ASSERT_OK_AND_ASSIGN(buffer,
                            buffer->CopyToMemorySpace(buffer->memory_space()));
    EXPECT_EQ(buffer->layout()->xla_layout(), device_layout);
    TF_ASSERT_OK_AND_ASSIGN(auto received_literal, buffer->ToLiteral().Await());
    EXPECT_EQ(*received_literal, literal);
  }
}

TEST(StreamExecutorGpuClientTest, ShouldStageHostToDeviceTransfersSetToTrue) {
  GpuClientOptions options_staging = GetTestGpuClientOptions();
  options_staging.should_stage_host_to_device_transfers = true;
  TF_ASSERT_OK_AND_ASSIGN(auto client_staging,
                          GetStreamExecutorGpuClient(options_staging));

  std::vector<float> data(1024, 1.0f);
  Shape shape = ShapeUtil::MakeShape(F32, {1024});

  auto* staging_client =
      absl::down_cast<CommonPjRtClient*>(client_staging.get())
          ->raw_client()
          ->down_cast<PjRtStreamExecutorRawClient>();

  EXPECT_TRUE(staging_client->ShouldStageHostToDeviceTransfers(
      data.data(), sizeof(float) * data.size()));

  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client_staging->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr,
          client_staging->addressable_devices()[0]->memory_spaces()[0],
          /*device_layout=*/nullptr));

  TF_ASSERT_OK_AND_ASSIGN(auto literal, buffer->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(
      *literal, LiteralUtil::CreateR1<float>(std::vector<float>(1024, 1.0f))));
}

TEST(StreamExecutorGpuClientTest, ShouldStageHostToDeviceTransfersSetToFalse) {
  GpuClientOptions options_no_staging = GetTestGpuClientOptions();
  options_no_staging.should_stage_host_to_device_transfers = false;
  TF_ASSERT_OK_AND_ASSIGN(auto client_no_staging,
                          GetStreamExecutorGpuClient(options_no_staging));

  std::vector<float> data(1024, 1.0f);
  Shape shape = ShapeUtil::MakeShape(F32, {1024});

  auto* no_staging_client =
      absl::down_cast<CommonPjRtClient*>(client_no_staging.get())
          ->raw_client()
          ->down_cast<PjRtStreamExecutorRawClient>();

  EXPECT_FALSE(no_staging_client->ShouldStageHostToDeviceTransfers(
      data.data(), sizeof(float) * data.size()));

  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client_no_staging->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr,
          client_no_staging->addressable_devices()[0]->memory_spaces()[0],
          /*device_layout=*/nullptr));

  TF_ASSERT_OK_AND_ASSIGN(auto literal, buffer->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(
      *literal, LiteralUtil::CreateR1<float>(std::vector<float>(1024, 1.0f))));
}

// A client created with a compute stream priority creates its compute, H2D,
// and D2H streams at that priority and runs executions on that compute stream.
TEST(StreamExecutorGpuClientTest, ComputeStreamPrioritySetsStreamPriority) {
  GpuClientOptions options = GetTestGpuClientOptions();
  options.compute_stream_priority = -1;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  auto* raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                         ->raw_client()
                         ->down_cast<PjRtStreamExecutorRawClient>();
  ASSERT_OK_AND_ASSIGN(
      LocalDeviceState * local_device_state,
      raw_client->GetLocalDeviceState(
          client->addressable_devices()[0]->local_device_id()));
  EXPECT_THAT(local_device_state->compute_stream()->priority(),
              VariantWith<int>(-1));
  EXPECT_THAT(local_device_state->host_to_device_stream()->priority(),
              VariantWith<int>(-1));
  EXPECT_THAT(local_device_state->GetDeviceToHostStream()->priority(),
              VariantWith<int>(-1));

  // A program runs on the compute stream.
  constexpr absl::string_view kProgram = R"(
    HloModule Add

    ENTRY main {
      p = s32[4]{0} parameter(0)
      ROOT add = s32[4]{0} add(p, p)
    })";
  ASSERT_OK_AND_ASSIGN(auto input, CreateDeviceBufferForTest(client.get()));
  ASSERT_OK_AND_ASSIGN(auto executable, CompileExecutable(kProgram, *client));
  ASSERT_OK_AND_ASSIGN(auto results,
                       executable->Execute({{input.get()}}, ExecuteOptions()));
  ASSERT_EQ(results.size(), 1);
  ASSERT_EQ(results[0].size(), 1);
  ASSERT_OK_AND_ASSIGN(auto definition,
                       GetDefinitionStreamInfo(results[0][0].get()));
  EXPECT_EQ(definition.stream,
            reinterpret_cast<intptr_t>(local_device_state->compute_stream()
                                           ->platform_specific_handle()
                                           .stream));
  ASSERT_OK_AND_ASSIGN(auto literal, results[0][0]->ToLiteral().Await());
  EXPECT_THAT(literal->data<int32_t>(), ElementsAre(2, 4, 6, 8));
}

TEST(StreamExecutorGpuClientTest,
     ComputeStreamPriorityUnsetKeepsDefaultPriority) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  auto* raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                         ->raw_client()
                         ->down_cast<PjRtStreamExecutorRawClient>();
  ASSERT_OK_AND_ASSIGN(
      LocalDeviceState * local_device_state,
      raw_client->GetLocalDeviceState(
          client->addressable_devices()[0]->local_device_id()));
  EXPECT_THAT(local_device_state->compute_stream()->priority(),
              VariantWith<se::StreamPriority>(se::StreamPriority::Default));
}

TEST(StreamExecutorGpuClientTest, BufferFromHostBufferPinnedMemory) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  std::vector<int32_t> data{1, 2, 3, 4};
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  TF_ASSERT_OK_AND_ASSIGN(
      auto* pinned_memory_space,
      client->addressable_devices()[0]->memory_space_by_kind(
          PinnedHostMemorySpace::kKind));
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          pinned_memory_space, /*device_layout=*/nullptr));

  EXPECT_EQ(buffer->memory_space()->kind(), "pinned_host");
  EXPECT_TRUE(buffer->IsOnCpu());

  TF_ASSERT_OK_AND_ASSIGN(auto literal, buffer->ToLiteral().Await());
  std::vector<int32_t> expected{1, 2, 3, 4};
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                     *literal));
}

TEST(StreamExecutorGpuClientTest, CopyToPinnedHostMemorySpace) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  std::vector<int32_t> data{1, 2, 3, 4};
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  auto device = client->addressable_devices()[0];
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          *device->default_memory_space(), /*device_layout=*/nullptr));

  EXPECT_EQ(buffer->memory_space()->kind(), "device");

  auto* pinned_memory_space = device->memory_spaces()[1];
  EXPECT_EQ(pinned_memory_space->kind_id(), PinnedHostMemorySpace::kKindId);
  TF_ASSERT_OK_AND_ASSIGN(auto result,
                          buffer->CopyToMemorySpace(pinned_memory_space));

  EXPECT_EQ(result->memory_space()->kind(), "pinned_host");
  EXPECT_TRUE(result->IsOnCpu());

  TF_ASSERT_OK_AND_ASSIGN(auto literal, result->ToLiteral().Await());
  std::vector<int32_t> expected{1, 2, 3, 4};
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                     *literal));
}

TEST(StreamExecutorGpuClientTest,
     CopiesToPinnedHostDoNotAccumulateSourceUsageEvents) {
  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  std::vector<int32_t> data{1, 2, 3, 4};
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  auto device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          *device->default_memory_space(), /*device_layout=*/nullptr));

  auto* common_buffer = dynamic_cast<CommonPjRtBuffer*>(buffer.get());
  ASSERT_NE(common_buffer, nullptr);

  // Each copy adds a usage event to `buffer` before its stream is known.
  auto* pinned_memory_space = device->memory_spaces()[1];
  ASSERT_EQ(pinned_memory_space->kind_id(), PinnedHostMemorySpace::kKindId);
  constexpr int kNumCopies = 100;
  for (int i = 0; i < kNumCopies; ++i) {
    ASSERT_OK_AND_ASSIGN(auto result,
                         buffer->CopyToMemorySpace(pinned_memory_space));
    ASSERT_OK(result->GetReadyFuture().Await());
    // The source usage event is fulfilled after the destination's definition
    // event, so wait for it as well.
    auto hold =
        common_buffer->GetBufferWithHold(CommonPjRtBuffer::ScopedHold::kUsage);
    ASSERT_OK(hold.status());
    ASSERT_OK(
        hold.buffer()->BlockForOperationsToComplete(buffer->memory_space()));
  }

  auto hold =
      common_buffer->GetBufferWithHold(CommonPjRtBuffer::ScopedHold::kUsage);
  ASSERT_OK(hold.status());
  EXPECT_LE(hold.buffer()->usage_events().size(), 8);
}

TEST(StreamExecutorGpuClientTest, CopyFromPinnedHostMemorySpace) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  std::vector<int32_t> data{1, 2, 3, 4};
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  auto device = client->addressable_devices()[0];
  auto* device_memory_space = *device->default_memory_space();
  auto* pinned_memory_space = device->memory_spaces()[1];
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          pinned_memory_space, /*device_layout=*/nullptr));

  EXPECT_EQ(buffer->memory_space()->kind(), "pinned_host");
  EXPECT_TRUE(buffer->IsOnCpu());

  EXPECT_EQ(pinned_memory_space->kind_id(), PinnedHostMemorySpace::kKindId);
  TF_ASSERT_OK_AND_ASSIGN(auto result,
                          buffer->CopyToMemorySpace(device_memory_space));

  EXPECT_EQ(result->memory_space()->kind(), "device");

  TF_ASSERT_OK_AND_ASSIGN(auto literal, result->ToLiteral().Await());
  std::vector<int32_t> expected{1, 2, 3, 4};
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                     *literal));
}

TEST(StreamExecutorGpuClientTest, CopyToUnpinnedHostMemorySpace) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  std::vector<int32_t> data = {1, 2, 3, 4};
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * device_memory_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          device_memory_space, /*device_layout=*/nullptr));

  EXPECT_EQ(buffer->memory_space()->kind(), "device");

  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * unpinned_memory_space,
      device->memory_space_by_kind(UnpinnedHostMemorySpace::kKind));
  EXPECT_EQ(unpinned_memory_space->kind_id(), UnpinnedHostMemorySpace::kKindId);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> result,
                       buffer->CopyToMemorySpace(unpinned_memory_space));

  EXPECT_EQ(result->memory_space()->kind(), "unpinned_host");
  EXPECT_TRUE(result->IsOnCpu());

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> literal,
                       result->ToLiteral().Await());
  std::vector<int32_t> expected = {1, 2, 3, 4};
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                     *literal));
}

TEST(StreamExecutorGpuClientTest, CopyFromUnpinnedHostMemorySpace) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  std::vector<int32_t> data = {1, 2, 3, 4};
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * device_memory_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * unpinned_memory_space,
      device->memory_space_by_kind(UnpinnedHostMemorySpace::kKind));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          unpinned_memory_space, /*device_layout=*/nullptr));

  EXPECT_EQ(buffer->memory_space()->kind(), "unpinned_host");
  EXPECT_TRUE(buffer->IsOnCpu());

  EXPECT_EQ(unpinned_memory_space->kind_id(), UnpinnedHostMemorySpace::kKindId);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> result,
                       buffer->CopyToMemorySpace(device_memory_space));

  EXPECT_EQ(result->memory_space()->kind(), "device");

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> literal,
                       result->ToLiteral().Await());
  std::vector<int32_t> expected = {1, 2, 3, 4};
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                     *literal));
}

TEST(StreamExecutorGpuClientTest, CopyBetweenPinnedAndUnpinnedHostMemorySpace) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  std::vector<int32_t> data = {1, 2, 3, 4};
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_memory_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * unpinned_memory_space,
      device->memory_space_by_kind(UnpinnedHostMemorySpace::kKind));

  // Pinned -> Unpinned
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> pinned_buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          pinned_memory_space, /*device_layout=*/nullptr));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> unpinned_result,
                       pinned_buffer->CopyToMemorySpace(unpinned_memory_space));
  EXPECT_EQ(unpinned_result->memory_space()->kind(), "unpinned_host");
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> literal1,
                       unpinned_result->ToLiteral().Await());
  EXPECT_TRUE(
      LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(data), *literal1));

  // Unpinned -> Pinned
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> pinned_result,
                       unpinned_result->CopyToMemorySpace(pinned_memory_space));
  EXPECT_EQ(pinned_result->memory_space()->kind(), "pinned_host");
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> literal2,
                       pinned_result->ToLiteral().Await());
  EXPECT_TRUE(
      LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(data), *literal2));
}

TEST(StreamExecutorGpuClientTest, MutableZeroCopyUnpinnedHostMemorySpace) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  alignas(64) std::array<int32_t, 4> data = {10, 20, 30, 40};
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * unpinned_space,
      device->memory_space_by_kind(UnpinnedHostMemorySpace::kKind));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kMutableZeroCopy, nullptr,
          unpinned_space, /*device_layout=*/nullptr));

  EXPECT_EQ(buffer->memory_space()->kind(), "unpinned_host");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer::ExternalReference> buffer_ref,
      buffer->AcquireExternalReference());
  EXPECT_EQ(buffer_ref->OpaqueDeviceMemoryDataPointer(), data.data());

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> literal,
                       buffer->ToLiteral().Await());
  EXPECT_TRUE(
      LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(data), *literal));
}

TEST(StreamExecutorGpuClientTest,
     CreateBuffersForAsyncHostToDeviceUnpinnedHost) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * unpinned_space,
      device->memory_space_by_kind(UnpinnedHostMemorySpace::kKind));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtClient::AsyncHostToDeviceTransferManager> manager,
      client->CreateBuffersForAsyncHostToDevice({shape}, unpinned_space));

  std::vector<int32_t> data = {5, 6, 7, 8};
  ASSERT_OK(manager->TransferLiteralToBuffer(
      0, LiteralUtil::CreateR1<int32_t>(data), [] {}));

  std::unique_ptr<PjRtBuffer> buffer = manager->RetrieveBuffer(0);
  ASSERT_NE(buffer, nullptr);
  EXPECT_EQ(buffer->memory_space()->kind(), "unpinned_host");

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> literal,
                       buffer->ToLiteral().Await());
  EXPECT_TRUE(
      LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(data), *literal));

  // Copy to device
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * device_memory_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> device_buffer,
                       buffer->CopyToMemorySpace(device_memory_space));
  EXPECT_EQ(device_buffer->memory_space()->kind(), "device");

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> device_literal,
                       device_buffer->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(data),
                                     *device_literal));
}

TEST(StreamExecutorGpuClientTest, PjRtBufferCopySlicePinnedHostSingleChunk) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtClient> client,
      GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  std::vector<int32_t> data{10, 11, 12, 13, 14, 15, 16, 17};
  Shape shape = ShapeUtil::MakeShape(S32, {8});
  PjRtDevice* device = client->addressable_devices()[0];
  TF_ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          pinned_space, /*device_layout=*/nullptr));

  // Slice 4 elements (16 bytes) starting at element 2 (byte offset 8).
  StridedGather::Spec spec = {
      /*element_size=*/16,
      /*counts=*/{1},
      /*src_byte_offset=*/8,
      /*src_byte_size=*/32,
      /*src_byte_strides=*/{16},
  };
  StridedGather gather(spec);
  ASSERT_EQ(gather.num_chunks(), 1);
  ASSERT_EQ(gather.chunk_size(), 16);

  Shape dst_shape = ShapeUtil::MakeShape(S32, {4});
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> sliced_buffer,
      src_buffer->CopySlice(gather, dst_shape, pinned_space));
  EXPECT_TRUE(
      ShapeUtil::Compatible(sliced_buffer->on_device_shape(), dst_shape));
  EXPECT_EQ(sliced_buffer->memory_space()->kind(), "pinned_host");
  EXPECT_TRUE(sliced_buffer->IsOnCpu());

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> literal,
                          sliced_buffer->ToLiteral().Await());
  std::vector<int32_t> expected{12, 13, 14, 15};
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                     *literal));
}

TEST(StreamExecutorGpuClientTest,
     PjRtBufferCopySlicePinnedHostMultiChunkWithTranspose) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtClient> client,
      GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  std::vector<int32_t> data{10, 11, 12, 20, 21, 22};
  Shape shape = ShapeUtil::MakeShape(S32, {2, 3});
  PjRtDevice* device = client->addressable_devices()[0];
  TF_ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          pinned_space, /*device_layout=*/nullptr));

  // Slice columns 1 and 2 transposed: counts={2, 2}, strides={4, 12},
  // offset=4.
  StridedGather::Spec spec = {
      /*element_size=*/sizeof(int32_t),
      /*counts=*/{2, 2},
      /*src_byte_offset=*/sizeof(int32_t),
      /*src_byte_size=*/6 * sizeof(int32_t),
      /*src_byte_strides=*/{sizeof(int32_t), 3 * sizeof(int32_t)},
  };
  StridedGather gather(spec);
  ASSERT_GT(gather.num_chunks(), 1);

  Shape dst_shape = ShapeUtil::MakeShape(S32, {2, 2});
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> sliced_buffer,
      src_buffer->CopySlice(gather, dst_shape, pinned_space));
  EXPECT_TRUE(
      ShapeUtil::Compatible(sliced_buffer->on_device_shape(), dst_shape));
  EXPECT_EQ(sliced_buffer->memory_space()->kind(), "pinned_host");
  EXPECT_TRUE(sliced_buffer->IsOnCpu());

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> literal,
                          sliced_buffer->ToLiteral().Await());
  EXPECT_TRUE(LiteralTestUtil::Equal(
      LiteralUtil::CreateR2<int32_t>({{11, 21}, {12, 22}}), *literal));
}

TEST(StreamExecutorGpuClientTest, PjRtBufferScheduleCopySliceToPinnedHost) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtClient> client,
      GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  std::vector<int32_t> src_data{10, 11, 12, 13, 14, 15, 16, 17};
  std::vector<int32_t> dst_data{0, 0, 0, 0};
  Shape src_shape = ShapeUtil::MakeShape(S32, {8});
  Shape dst_shape = ShapeUtil::MakeShape(S32, {4});
  PjRtDevice* device = client->addressable_devices()[0];
  TF_ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->BufferFromHostBuffer(
          src_data.data(), src_shape.element_type(), src_shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          pinned_space, /*device_layout=*/nullptr));

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> dst_buffer,
      client->BufferFromHostBuffer(
          dst_data.data(), dst_shape.element_type(), dst_shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          pinned_space, /*device_layout=*/nullptr));

  TF_ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef src_raw,
      PjRtRawBuffer::CreateRawAliasOfBuffer(src_buffer.get()));
  TF_ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef dst_raw,
      PjRtRawBuffer::CreateRawAliasOfBuffer(dst_buffer.get()));
  ASSERT_NE(src_raw, nullptr);
  ASSERT_NE(dst_raw, nullptr);

  StridedGather::Spec spec = {
      /*element_size=*/16,
      /*counts=*/{1},
      /*src_byte_offset=*/8,
      /*src_byte_size=*/32,
      /*src_byte_strides=*/{16},
  };
  StridedGather gather(spec);

  CommonPjRtClient* common_client =
      absl::down_cast<CommonPjRtClient*>(client.get());
  PjRtDeviceEventPromiseRef definition_event_promise;
  PjRtDeviceEventRef definition_event;
  TF_ASSERT_OK_AND_ASSIGN(
      std::tie(definition_event_promise, definition_event),
      common_client->CreateLinkedEventPromise(pinned_space, "definition"));

  PjRtDeviceEventPromiseRef src_usage_event_promise;
  PjRtDeviceEventRef src_usage_event;
  TF_ASSERT_OK_AND_ASSIGN(
      std::tie(src_usage_event_promise, src_usage_event),
      common_client->CreateLinkedEventPromise(pinned_space, "src_usage"));

  src_raw->ScheduleCopySliceTo(
      /*transfer_dependency_events=*/{}, gather, dst_raw,
      std::move(definition_event_promise), std::move(src_usage_event_promise),
      /*allocation_event=*/nullptr);

  tsl::BlockUntilReady(definition_event.async_value());
  EXPECT_EQ(definition_event.GetErrorIfPresent(), std::nullopt);
  tsl::BlockUntilReady(src_usage_event.async_value());
  EXPECT_EQ(src_usage_event.GetErrorIfPresent(), std::nullopt);

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> literal,
                          dst_buffer->ToLiteral().Await());
  std::vector<int32_t> expected{12, 13, 14, 15};
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                     *literal));
}

TEST(StreamExecutorGpuClientTest,
     PjRtBufferCopySliceDeviceMemorySpaceReturnsUnimplemented) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtClient> client,
      GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  std::vector<int32_t> data{1, 2, 3, 4};
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  PjRtDevice* device = client->addressable_devices()[0];
  PjRtMemorySpace* device_memory_space = *device->default_memory_space();
  EXPECT_EQ(device_memory_space->kind(), "device");

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          device_memory_space, /*device_layout=*/nullptr));

  StridedGather::Spec spec = {
      /*element_size=*/4,
      /*counts=*/{1},
      /*src_byte_offset=*/0,
      /*src_byte_size=*/16,
      /*src_byte_strides=*/{4},
  };
  StridedGather gather(spec);
  Shape dst_shape = ShapeUtil::MakeShape(S32, {1});
  EXPECT_THAT(buffer->CopySlice(gather, dst_shape, device_memory_space),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(StreamExecutorGpuClientTest,
     UpdateSliceDeviceMemorySpaceReturnsUnimplemented) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * device_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> target,
                       client->CreateUninitializedBuffer(
                           ShapeUtil::MakeShape(S32, {4}), device_space));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> slice,
                       client->CreateUninitializedBuffer(
                           ShapeUtil::MakeShape(S32, {1}), device_space));
  StridedGather::Spec spec = {
      .element_size = sizeof(int32_t),
      .counts = {1},
      .src_byte_offset = 0,
      .src_byte_size = 4 * sizeof(int32_t),
      .src_byte_strides = {sizeof(int32_t)},
  };

  EXPECT_THAT(target->UpdateSlice(StridedGather(spec), slice.get()),
              StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_FALSE(target->IsDeleted());
}

namespace {

struct CrossMemorySliceParam {
  absl::string_view src_kind;
  absl::string_view dst_kind;
  int64_t expected_dst_layout_memory_space;
};

class StreamExecutorGpuCrossMemorySliceTest
    : public ::testing::TestWithParam<CrossMemorySliceParam> {};

TEST_P(StreamExecutorGpuCrossMemorySliceTest, CopySliceAcrossMemorySpaces) {
  const CrossMemorySliceParam& param = GetParam();
  GpuClientOptions options = GetTestGpuClientOptions();
  options.should_stage_host_to_device_transfers = true;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * src_space,
                       device->memory_space_by_kind(param.src_kind));
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * dst_space,
                       device->memory_space_by_kind(param.dst_kind));
  Literal src_literal =
      LiteralUtil::CreateR2<int32_t>({{10, 11, 12}, {20, 21, 22}});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buffer,
      client->BufferFromHostLiteral(src_literal, src_space,
                                    /*device_layout=*/nullptr));
  StridedGather::Spec spec = {
      .element_size = 2 * sizeof(int32_t),
      .counts = {2},
      .src_byte_offset = sizeof(int32_t),
      .src_byte_size = 6 * sizeof(int32_t),
      .src_byte_strides = {3 * sizeof(int32_t)},
  };
  Shape dst_shape = ShapeUtil::MakeShape(S32, {2, 2});

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> sliced,
      src_buffer->CopySlice(StridedGather(spec), dst_shape, dst_space));

  EXPECT_EQ(sliced->memory_space(), dst_space);
  EXPECT_EQ(sliced->on_device_shape().layout().memory_space(),
            param.expected_dst_layout_memory_space);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> result,
                       sliced->ToLiteral().Await());
  EXPECT_THAT(result->data<int32_t>(), ElementsAre(11, 12, 21, 22));
}

TEST_P(StreamExecutorGpuCrossMemorySliceTest, UpdateSliceAcrossMemorySpaces) {
  const CrossMemorySliceParam& param = GetParam();
  GpuClientOptions options = GetTestGpuClientOptions();
  options.should_stage_host_to_device_transfers = true;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * slice_space,
                       device->memory_space_by_kind(param.src_kind));
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * target_space,
                       device->memory_space_by_kind(param.dst_kind));
  Literal target_literal =
      LiteralUtil::CreateR2<int32_t>({{10, 11, 12}, {20, 21, 22}});
  Literal slice_literal = LiteralUtil::CreateR2<int32_t>({{81, 82}, {91, 92}});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> target_buffer,
      client->BufferFromHostLiteral(target_literal, target_space,
                                    /*device_layout=*/nullptr));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> slice_buffer,
      client->BufferFromHostLiteral(slice_literal, slice_space,
                                    /*device_layout=*/nullptr));
  StridedGather::Spec spec = {
      .element_size = 2 * sizeof(int32_t),
      .counts = {2},
      .src_byte_offset = sizeof(int32_t),
      .src_byte_size = 6 * sizeof(int32_t),
      .src_byte_strides = {3 * sizeof(int32_t)},
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> updated,
      target_buffer->UpdateSlice(StridedGather(spec), slice_buffer.get()));

  EXPECT_TRUE(target_buffer->IsDeleted());
  EXPECT_FALSE(slice_buffer->IsDeleted());
  EXPECT_EQ(updated->memory_space(), target_space);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> result,
                       updated->ToLiteral().Await());
  EXPECT_THAT(result->data<int32_t>(), ElementsAre(10, 81, 82, 20, 91, 92));
}

INSTANTIATE_TEST_SUITE_P(
    HostAndDevicePairs, StreamExecutorGpuCrossMemorySliceTest,
    ::testing::Values(
        CrossMemorySliceParam{
            .src_kind = PinnedHostMemorySpace::kKind,
            .dst_kind = StreamExecutorGpuHbmMemorySpace::kKind,
            .expected_dst_layout_memory_space = Layout::kDefaultMemorySpace},
        CrossMemorySliceParam{
            .src_kind = StreamExecutorGpuHbmMemorySpace::kKind,
            .dst_kind = PinnedHostMemorySpace::kKind,
            .expected_dst_layout_memory_space = Layout::kHostMemorySpace},
        CrossMemorySliceParam{
            .src_kind = SwapMemorySpace::kKind,
            .dst_kind = StreamExecutorGpuHbmMemorySpace::kKind,
            .expected_dst_layout_memory_space = Layout::kDefaultMemorySpace},
        CrossMemorySliceParam{
            .src_kind = StreamExecutorGpuHbmMemorySpace::kKind,
            .dst_kind = SwapMemorySpace::kKind,
            .expected_dst_layout_memory_space = Layout::kHostMemorySpace},
        CrossMemorySliceParam{
            .src_kind = UnpinnedHostMemorySpace::kKind,
            .dst_kind = StreamExecutorGpuHbmMemorySpace::kKind,
            .expected_dst_layout_memory_space = Layout::kDefaultMemorySpace},
        CrossMemorySliceParam{
            .src_kind = StreamExecutorGpuHbmMemorySpace::kKind,
            .dst_kind = UnpinnedHostMemorySpace::kKind,
            .expected_dst_layout_memory_space = Layout::kHostMemorySpace}),
    [](const ::testing::TestParamInfo<CrossMemorySliceParam>& info) {
      return absl::StrFormat("%s_to_%s", info.param.src_kind,
                             info.param.dst_kind);
    });

}  // namespace

TEST(StreamExecutorGpuClientTest, CopySliceAcrossSwapChunkBoundaryToDevice) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * device_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * swap_space,
                       device->memory_space_by_kind(SwapMemorySpace::kKind));

  constexpr int64_t kChunkBoundaryElems = (8 * 1024 * 1024) / sizeof(int32_t);
  constexpr int64_t kTotalElems = kChunkBoundaryElems + 16;
  constexpr int64_t kChunkElems = 4;
  constexpr int64_t kStrideElems = 8;
  // Second gathered chunk starts at kChunkBoundaryElems - 2, straddling the
  // 8 MiB swap chunk boundary at a non-zero destination device offset.
  constexpr int64_t kFirstChunkStart = kChunkBoundaryElems - 10;
  constexpr int64_t kSecondChunkStart = kFirstChunkStart + kStrideElems;
  Literal values_literal =
      LiteralUtil::CreateFromDimensions(S32, {kTotalElems});
  absl::Span<int32_t> values = values_literal.data<int32_t>();
  std::fill(values.begin(), values.end(), 7);
  static constexpr int32_t kFirstChunk[] = {10, 11, 12, 13};
  static constexpr int32_t kSecondChunk[] = {14, 15, 16, 17};
  std::copy_n(kFirstChunk, kChunkElems, values.begin() + kFirstChunkStart);
  std::copy_n(kSecondChunk, kChunkElems, values.begin() + kSecondChunkStart);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> swap_buf,
      client->BufferFromHostLiteral(values_literal, swap_space,
                                    /*device_layout=*/nullptr));
  StridedGather::Spec spec = {
      .element_size = kChunkElems * sizeof(int32_t),
      .counts = {2},
      .src_byte_offset = kFirstChunkStart * sizeof(int32_t),
      .src_byte_size = kTotalElems * sizeof(int32_t),
      .src_byte_strides = {kStrideElems * sizeof(int32_t)},
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> dev_slice,
      swap_buf->CopySlice(StridedGather(spec),
                          ShapeUtil::MakeShape(S32, {2 * kChunkElems}),
                          device_space));

  EXPECT_EQ(dev_slice->memory_space(), device_space);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> copied_literal,
                       dev_slice->ToLiteral().Await());
  EXPECT_THAT(copied_literal->data<int32_t>(),
              ElementsAre(10, 11, 12, 13, 14, 15, 16, 17));
}

TEST(StreamExecutorGpuClientTest,
     CopySliceD2hFromFailedExecutionOutputPropagatesError) {
  GpuClientOptions options = GetTestGpuClientOptions();
  options.use_async_dispatch = true;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * device_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));
  constexpr absl::string_view kProgram = R"(
    HloModule add
    ENTRY main {
      p = s32[4]{0} parameter(0)
      ROOT add = s32[4]{0} add(p, p)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       CompileExecutable(kProgram, *client));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> input,
                       client->CreateUninitializedBuffer(
                           ShapeUtil::MakeShape(S32, {4}), device_space));
  auto [promise, future] = MakePromise();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> blocked_input,
                       input->DonateWithControlDependency(future));
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> results,
      executable->Execute({{blocked_input.get()}}, ExecuteOptions()));
  ASSERT_EQ(results.size(), 1);
  ASSERT_EQ(results[0].size(), 1);
  StridedGather::Spec spec = {
      .element_size = 2 * sizeof(int32_t),
      .counts = {1},
      .src_byte_offset = sizeof(int32_t),
      .src_byte_size = 4 * sizeof(int32_t),
      .src_byte_strides = {2 * sizeof(int32_t)},
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> sliced,
      results[0][0]->CopySlice(StridedGather(spec),
                               ShapeUtil::MakeShape(S32, {2}), pinned_space));
  Future<> ready = sliced->GetReadyFuture();
  EXPECT_FALSE(ready.IsReady());
  promise.Set(absl::InternalError("exec input failed"));
  EXPECT_THAT(ready.Await(), StatusIs(absl::StatusCode::kInternal,
                                      HasSubstr("exec input failed")));
}

TEST(StreamExecutorGpuClientTest,
     CopySliceH2dFromPendingPinnedHostExecutionOutput) {
  GpuClientOptions options = GetTestGpuClientOptions();
  options.use_async_dispatch = true;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * device_space,
                       device->default_memory_space());
  constexpr absl::string_view kProgram = R"(
    HloModule to_pinned_host
    ENTRY main {
      p = s32[4]{0} parameter(0)
      ROOT cc = s32[4] custom-call(p),
          custom_call_target="annotate_device_placement",
          frontend_attributes={_xla_buffer_placement="pinned_host"}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       CompileExecutable(kProgram, *client));
  Literal input_literal = LiteralUtil::CreateR1<int32_t>({10, 20, 30, 40});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> input,
      client->BufferFromHostLiteral(input_literal, device_space,
                                    /*device_layout=*/nullptr));
  auto [promise, future] = MakePromise();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> blocked_input,
                       input->DonateWithControlDependency(future));
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> results,
      executable->Execute({{blocked_input.get()}}, ExecuteOptions()));
  ASSERT_EQ(results.size(), 1);
  ASSERT_EQ(results[0].size(), 1);
  ASSERT_EQ(results[0][0]->memory_space()->kind(),
            PinnedHostMemorySpace::kKind);
  StridedGather::Spec spec = {
      .element_size = 2 * sizeof(int32_t),
      .counts = {1},
      .src_byte_offset = sizeof(int32_t),
      .src_byte_size = 4 * sizeof(int32_t),
      .src_byte_strides = {2 * sizeof(int32_t)},
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> sliced,
      results[0][0]->CopySlice(StridedGather(spec),
                               ShapeUtil::MakeShape(S32, {2}), device_space));
  EXPECT_FALSE(sliced->GetReadyFuture().IsReady());
  promise.Set(absl::OkStatus());
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out,
                       sliced->ToLiteral().Await());
  EXPECT_THAT(out->data<int32_t>(), ElementsAre(20, 30));
}

TEST(StreamExecutorGpuClientTest,
     CopySliceH2dFromFailedPinnedHostExecutionOutputPropagatesError) {
  GpuClientOptions options = GetTestGpuClientOptions();
  options.use_async_dispatch = true;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * device_space,
                       device->default_memory_space());
  constexpr absl::string_view kProgram = R"(
    HloModule to_pinned_host
    ENTRY main {
      p = s32[4]{0} parameter(0)
      ROOT cc = s32[4] custom-call(p),
          custom_call_target="annotate_device_placement",
          frontend_attributes={_xla_buffer_placement="pinned_host"}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       CompileExecutable(kProgram, *client));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> input,
                       client->CreateUninitializedBuffer(
                           ShapeUtil::MakeShape(S32, {4}), device_space));
  auto [promise, future] = MakePromise();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> blocked_input,
                       input->DonateWithControlDependency(future));
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> results,
      executable->Execute({{blocked_input.get()}}, ExecuteOptions()));
  ASSERT_EQ(results.size(), 1);
  ASSERT_EQ(results[0].size(), 1);
  ASSERT_EQ(results[0][0]->memory_space()->kind(),
            PinnedHostMemorySpace::kKind);
  StridedGather::Spec spec = {
      .element_size = 2 * sizeof(int32_t),
      .counts = {1},
      .src_byte_offset = sizeof(int32_t),
      .src_byte_size = 4 * sizeof(int32_t),
      .src_byte_strides = {2 * sizeof(int32_t)},
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> sliced,
      results[0][0]->CopySlice(StridedGather(spec),
                               ShapeUtil::MakeShape(S32, {2}), device_space));
  Future<> ready = sliced->GetReadyFuture();
  EXPECT_FALSE(ready.IsReady());
  promise.Set(absl::InternalError("pinned exec failed"));
  EXPECT_THAT(ready.Await(), StatusIs(absl::StatusCode::kInternal,
                                      HasSubstr("pinned exec failed")));
}

namespace {

class FailingHostMemoryAllocator : public HostMemoryAllocator {
 public:
  OwnedPtr Allocate(size_t size, const AllocateOptions& options) override {
    return nullptr;
  }
};

class RecordingAllocator : public HostMemoryAllocator {
 public:
  using AllocationSet = absl::flat_hash_set<const void*>;

  explicit RecordingAllocator(AllocationSet& allocations, Options options,
                              std::atomic<int>* total_allocations = nullptr)
      : allocations_(allocations),
        options_(std::move(options)),
        total_allocations_(total_allocations) {}

  OwnedPtr Allocate(size_t size, const AllocateOptions& options) override {
    auto* const buffer = static_cast<uint8_t*>(tsl::port::AlignedMalloc(
        size, static_cast<std::align_val_t>(options_.alignment)));
    CHECK_NE(buffer, nullptr);
    CHECK_OK(options_.map_fn(std::nullopt, buffer, size));
    {
      absl::MutexLock lock(allocations_mu_);

      allocations_.insert(buffer);
      allocation_sizes_.push_back(size);
    }
    if (total_allocations_ != nullptr) {
      total_allocations_->fetch_add(1, std::memory_order_relaxed);
    }

    return xla::HostMemoryAllocator::OwnedPtr(
        buffer, xla::HostMemoryAllocator::Deleter{
                    /*deleter=*/
                    [](void* ptr, void* arg) {
                      auto* const allocator =
                          static_cast<RecordingAllocator*>(arg);
                      {
                        absl::MutexLock lock(allocator->allocations_mu_);
                        allocator->allocations_.erase(ptr);
                      }
                      CHECK_OK(allocator->options_.unmap_fn(std::nullopt, ptr));
                      tsl::port::AlignedFree(ptr);
                    },
                    /*arg=*/this});
  }

  std::vector<size_t> GetAllocationSizes() const {
    absl::MutexLock lock(allocations_mu_);
    return allocation_sizes_;
  }

  void ClearAllocationSizes() {
    absl::MutexLock lock(allocations_mu_);
    allocation_sizes_.clear();
  }

 private:
  mutable absl::Mutex allocations_mu_;
  AllocationSet& allocations_ ABSL_GUARDED_BY(allocations_mu_);
  std::vector<size_t> allocation_sizes_ ABSL_GUARDED_BY(allocations_mu_);
  Options options_;
  std::atomic<int>* total_allocations_;
};

}  // namespace

TEST(StreamExecutorGpuClientTest,
     ToLiteralReturnsResourceExhaustedWhenHostStagingPoolIsFull) {
  GpuClientOptions options = GetTestGpuClientOptions();
  options.host_memory_allocator_factory =
      [](HostMemoryAllocator::Options options)
      -> absl::StatusOr<std::unique_ptr<HostMemoryAllocator>> {
    return std::make_unique<FailingHostMemoryAllocator>();
  };

  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
  ASSERT_OK_AND_ASSIGN(
      auto* device_memory_space,
      client->addressable_devices()[0]->default_memory_space());

  constexpr int64_t kTransferBytes = int64_t{1} << 20;
  ASSERT_OK_AND_ASSIGN(
      auto device_buffer,
      client->CreateUninitializedBuffer(
          ShapeUtil::MakeShape(U8, {kTransferBytes}), device_memory_space));

  EXPECT_THAT(device_buffer->ToLiteral().Await(),
              StatusIs(absl::StatusCode::kResourceExhausted,
                       HasSubstr("host staging buffer")));
}

TEST(StreamExecutorGpuClientTest,
     ToLiteralWithLayoutChangeReturnsResourceExhaustedWhenStagingPoolFull) {
  GpuClientOptions options = GetTestGpuClientOptions();
  options.host_memory_allocator_factory =
      [](HostMemoryAllocator::Options options)
      -> absl::StatusOr<std::unique_ptr<HostMemoryAllocator>> {
    return std::make_unique<FailingHostMemoryAllocator>();
  };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * device_memory_space,
      client->addressable_devices()[0]->default_memory_space());

  Shape col_major_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {256, 512}, {0, 1});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> device_buffer,
      client->CreateUninitializedBuffer(col_major_shape, device_memory_space));

  Literal host_literal(ShapeUtil::MakeShape(F32, {256, 512}));
  EXPECT_THAT(device_buffer->ToLiteral(&host_literal).Await(),
              StatusIs(absl::StatusCode::kResourceExhausted,
                       HasSubstr("host staging buffer")));
}

TEST(StreamExecutorGpuClientTest,
     ToLiteralWithLayoutChangeUsesSinglePinnedStagingAllocation) {
  RecordingAllocator::AllocationSet allocations;
  RecordingAllocator* recording_allocator = nullptr;
  GpuClientOptions options = GetTestGpuClientOptions();
  options.host_memory_allocator_factory =
      [&](HostMemoryAllocator::Options allocator_options)
      -> absl::StatusOr<std::unique_ptr<HostMemoryAllocator>> {
    CHECK_EQ(recording_allocator, nullptr);
    auto allocator = std::make_unique<RecordingAllocator>(
        allocations, std::move(allocator_options));
    recording_allocator = allocator.get();
    return allocator;
  };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  ASSERT_NE(recording_allocator, nullptr);
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * device_memory_space,
      client->addressable_devices()[0]->default_memory_space());

  constexpr int64_t kRows = 256;
  constexpr int64_t kCols = 512;
  constexpr size_t kTotalBytes = kRows * kCols * sizeof(float);
  Shape host_shape = ShapeUtil::MakeShape(F32, {kRows, kCols});
  Layout col_layout = LayoutUtil::MakeLayout({0, 1});
  std::vector<float> src_data(kRows * kCols);
  std::iota(src_data.begin(), src_data.end(), 0.0f);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          src_data.data(), host_shape.element_type(), host_shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
          /*on_done_with_host_buffer=*/nullptr, device_memory_space,
          &col_layout));
  ASSERT_OK(buffer->GetReadyFuture().Await());
  recording_allocator->ClearAllocationSizes();

  Literal literal(host_shape);
  ASSERT_OK(buffer->ToLiteral(&literal).Await());
  EXPECT_EQ(literal.data<float>(), absl::MakeConstSpan(src_data));
  EXPECT_THAT(recording_allocator->GetAllocationSizes(),
              ElementsAre(kTotalBytes));
}

TEST(StreamExecutorGpuClientTest,
     ChunkedLayoutChangeToLiteralReturnsResourceExhaustedWhenStagingPoolFull) {
  GpuClientOptions options = GetTestGpuClientOptions();
  options.host_memory_allocator_factory =
      [](HostMemoryAllocator::Options options)
      -> absl::StatusOr<std::unique_ptr<HostMemoryAllocator>> {
    return std::make_unique<FailingHostMemoryAllocator>();
  };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * device_memory_space,
      client->addressable_devices()[0]->default_memory_space());

  Shape col_major_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {2048, 1536}, {0, 1});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> device_buffer,
      client->CreateUninitializedBuffer(col_major_shape, device_memory_space));

  Literal host_literal(ShapeUtil::MakeShape(F32, {2048, 1536}));
  EXPECT_THAT(device_buffer->ToLiteral(&host_literal).Await(),
              StatusIs(absl::StatusCode::kResourceExhausted,
                       HasSubstr("host staging buffer")));
}

constexpr size_t kMaxChunkedStagingBytes =
    4 * (size_t{2} << 20);  // 4 stages * 2 MiB target chunk size

Literal MakeDeterministicLiteral(const Shape& shape) {
  Literal literal(shape);
  if (shape.element_type() == S4) {
    absl::Span<s4> elems = literal.data<s4>();
    for (size_t i = 0; i < elems.size(); ++i) {
      elems[i] = static_cast<s4>((i * 7 + 3) % 15 - 7);
    }
    return literal;
  }
  auto* bytes = static_cast<uint8_t*>(literal.untyped_data());
  for (int64_t i = 0; i < literal.size_bytes(); ++i) {
    bytes[i] = static_cast<uint8_t>((i * 131 + 17) % 120 + 1);
  }
  return literal;
}

struct StridedFloatInputs {
  std::vector<float> strided;
  std::vector<float> expected;
};

StridedFloatInputs MakeStridedFloatInputs(int64_t num_elems) {
  StridedFloatInputs inputs;
  inputs.strided.resize(2 * num_elems);
  inputs.expected.resize(num_elems);
  for (int64_t i = 0; i < num_elems; ++i) {
    const float value = static_cast<float>(i % 1024) + 0.5f;
    inputs.strided[2 * i] = value;
    inputs.strided[2 * i + 1] = -1.0f;
    inputs.expected[i] = value;
  }
  return inputs;
}

TEST(StreamExecutorGpuClientTest,
     ChunkedLayoutChangeH2DBoundsPinnedStagingAllocation) {
  RecordingAllocator::AllocationSet allocations;
  RecordingAllocator* recording_allocator = nullptr;
  GpuClientOptions options = GetTestGpuClientOptions();
  options.host_memory_allocator_factory =
      [&](HostMemoryAllocator::Options allocator_options)
      -> absl::StatusOr<std::unique_ptr<HostMemoryAllocator>> {
    CHECK_EQ(recording_allocator, nullptr);
    auto allocator = std::make_unique<RecordingAllocator>(
        allocations, std::move(allocator_options));
    recording_allocator = allocator.get();
    return allocator;
  };
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  ASSERT_NE(recording_allocator, nullptr);
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * device_memory_space,
      client->addressable_devices()[0]->default_memory_space());
  constexpr int64_t kRows = 2048;
  constexpr int64_t kCols = 1536;
  constexpr size_t kTotalBytes = kRows * kCols * sizeof(float);  // 12 MiB
  Shape host_shape = ShapeUtil::MakeShape(F32, {kRows, kCols});
  Layout col_layout = LayoutUtil::MakeLayout({0, 1});
  Literal src_literal = MakeDeterministicLiteral(host_shape);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          src_literal.untyped_data(), host_shape.element_type(),
          host_shape.dimensions(), /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
          /*on_done_with_host_buffer=*/nullptr, device_memory_space,
          &col_layout));
  ASSERT_OK(buffer->GetReadyFuture().Await());

  EXPECT_THAT(recording_allocator->GetAllocationSizes(),
              ElementsAre(AllOf(Lt(kTotalBytes), Le(kMaxChunkedStagingBytes))));
}

TEST(StreamExecutorGpuClientTest,
     SameLayoutH2DUsesSinglePinnedStagingAllocation) {
  RecordingAllocator::AllocationSet allocations;
  RecordingAllocator* recording_allocator = nullptr;
  GpuClientOptions options = GetTestGpuClientOptions();
  options.host_memory_allocator_factory =
      [&](HostMemoryAllocator::Options allocator_options)
      -> absl::StatusOr<std::unique_ptr<HostMemoryAllocator>> {
    CHECK_EQ(recording_allocator, nullptr);
    auto allocator = std::make_unique<RecordingAllocator>(
        allocations, std::move(allocator_options));
    recording_allocator = allocator.get();
    return allocator;
  };
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  ASSERT_NE(recording_allocator, nullptr);
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * device_memory_space,
      client->addressable_devices()[0]->default_memory_space());
  constexpr int64_t kRows = 2048;
  constexpr int64_t kCols = 1536;
  constexpr size_t kTotalBytes = kRows * kCols * sizeof(float);  // 12 MiB
  Shape host_shape = ShapeUtil::MakeShape(F32, {kRows, kCols});
  Literal src_literal = MakeDeterministicLiteral(host_shape);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          src_literal.untyped_data(), host_shape.element_type(),
          host_shape.dimensions(), /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
          /*on_done_with_host_buffer=*/nullptr, device_memory_space,
          /*device_layout=*/nullptr));
  ASSERT_OK(buffer->GetReadyFuture().Await());

  EXPECT_THAT(recording_allocator->GetAllocationSizes(),
              ElementsAre(kTotalBytes));
}

TEST(StreamExecutorGpuClientTest,
     ChunkedSameLayoutSubByteS4BoundsPinnedStagingAllocation) {
  RecordingAllocator::AllocationSet allocations;
  RecordingAllocator* recording_allocator = nullptr;
  GpuClientOptions options = GetTestGpuClientOptions();
  options.host_memory_allocator_factory =
      [&](HostMemoryAllocator::Options allocator_options)
      -> absl::StatusOr<std::unique_ptr<HostMemoryAllocator>> {
    CHECK_EQ(recording_allocator, nullptr);
    auto allocator = std::make_unique<RecordingAllocator>(
        allocations, std::move(allocator_options));
    recording_allocator = allocator.get();
    return allocator;
  };
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  ASSERT_NE(recording_allocator, nullptr);
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * device_memory_space,
      client->addressable_devices()[0]->default_memory_space());
  constexpr int64_t kRows = 1536;
  constexpr int64_t kCols = 16384;
  constexpr size_t kTotalPackedBytes = (kRows * kCols) / 2;  // 12 MiB
  Shape host_shape = ShapeUtil::MakeShape(S4, {kRows, kCols});
  Literal src_literal = MakeDeterministicLiteral(host_shape);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          src_literal.untyped_data(), host_shape.element_type(),
          host_shape.dimensions(), /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
          /*on_done_with_host_buffer=*/nullptr, device_memory_space,
          /*device_layout=*/nullptr));
  ASSERT_OK(buffer->GetReadyFuture().Await());
  std::vector<size_t> h2d_sizes = recording_allocator->GetAllocationSizes();
  recording_allocator->ClearAllocationSizes();

  Literal dst_literal(host_shape);
  ASSERT_OK(buffer->ToLiteral(&dst_literal).Await());
  std::vector<size_t> d2h_sizes = recording_allocator->GetAllocationSizes();

  EXPECT_TRUE(LiteralTestUtil::Equal(src_literal, dst_literal));
  EXPECT_THAT(h2d_sizes, ElementsAre(AllOf(Lt(kTotalPackedBytes),
                                           Le(kMaxChunkedStagingBytes))));
  EXPECT_THAT(d2h_sizes, ElementsAre(AllOf(Lt(kTotalPackedBytes),
                                           Le(kMaxChunkedStagingBytes))));
}

TEST(StreamExecutorGpuClientTest,
     ChunkedLayoutChangeD2HBoundsPinnedStagingAllocation) {
  RecordingAllocator::AllocationSet allocations;
  RecordingAllocator* recording_allocator = nullptr;
  GpuClientOptions options = GetTestGpuClientOptions();
  options.host_memory_allocator_factory =
      [&](HostMemoryAllocator::Options allocator_options)
      -> absl::StatusOr<std::unique_ptr<HostMemoryAllocator>> {
    CHECK_EQ(recording_allocator, nullptr);
    auto allocator = std::make_unique<RecordingAllocator>(
        allocations, std::move(allocator_options));
    recording_allocator = allocator.get();
    return allocator;
  };
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  ASSERT_NE(recording_allocator, nullptr);
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * device_memory_space,
      client->addressable_devices()[0]->default_memory_space());
  constexpr int64_t kRows = 2048;
  constexpr int64_t kCols = 1536;
  constexpr size_t kTotalBytes = kRows * kCols * sizeof(float);  // 12 MiB
  Shape host_shape = ShapeUtil::MakeShape(F32, {kRows, kCols});
  Layout col_layout = LayoutUtil::MakeLayout({0, 1});
  Literal src_literal = MakeDeterministicLiteral(host_shape);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          src_literal.untyped_data(), host_shape.element_type(),
          host_shape.dimensions(), /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
          /*on_done_with_host_buffer=*/nullptr, device_memory_space,
          &col_layout));
  ASSERT_OK(buffer->GetReadyFuture().Await());
  recording_allocator->ClearAllocationSizes();

  Literal dst_literal(host_shape);
  ASSERT_OK(buffer->ToLiteral(&dst_literal).Await());

  EXPECT_TRUE(LiteralTestUtil::Equal(src_literal, dst_literal));
  EXPECT_THAT(recording_allocator->GetAllocationSizes(),
              ElementsAre(AllOf(Lt(kTotalBytes), Le(kMaxChunkedStagingBytes))));
}

struct ChunkedLayoutRoundTripCase {
  std::string name;
  Shape device_shape;
  PjRtClient::HostBufferSemantics semantics;
};

class StreamExecutorGpuChunkedLayoutTest
    : public ::testing::TestWithParam<ChunkedLayoutRoundTripCase> {};

TEST_P(StreamExecutorGpuChunkedLayoutTest, NonDefaultLayoutRoundTrips) {
  const ChunkedLayoutRoundTripCase& param = GetParam();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * device_memory_space,
      client->addressable_devices()[0]->default_memory_space());
  Shape host_shape = ShapeUtil::MakeShape(param.device_shape.element_type(),
                                          param.device_shape.dimensions());
  Literal src_literal = MakeDeterministicLiteral(host_shape);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          src_literal.untyped_data(), host_shape.element_type(),
          host_shape.dimensions(), /*byte_strides=*/std::nullopt,
          param.semantics, /*on_done_with_host_buffer=*/nullptr,
          device_memory_space, &param.device_shape.layout()));
  ASSERT_OK(buffer->GetReadyFuture().Await());
  Literal dst_literal(host_shape);
  ASSERT_OK(buffer->ToLiteral(&dst_literal).Await());

  EXPECT_TRUE(LiteralTestUtil::Equal(src_literal, dst_literal));
}

INSTANTIATE_TEST_SUITE_P(
    ChunkedLayouts, StreamExecutorGpuChunkedLayoutTest,
    ::testing::Values(
        ChunkedLayoutRoundTripCase{
            "S8_2D_Sync",
            ShapeUtil::MakeShapeWithDenseLayout(S8, {2048, 4100}, {0, 1}),
            PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall},
        ChunkedLayoutRoundTripCase{
            "BF16_4D_Async",
            ShapeUtil::MakeShapeWithDenseLayout(BF16, {4, 16, 129, 256},
                                                {2, 3, 0, 1}),
            PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes},
        ChunkedLayoutRoundTripCase{
            "F32_3D_Async",
            ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 512, 1025}, {1, 2, 0}),
            PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes},
        ChunkedLayoutRoundTripCase{
            "F64_2D_Sync",
            ShapeUtil::MakeShapeWithDenseLayout(F64, {1024, 1025}, {0, 1}),
            PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall},
        ChunkedLayoutRoundTripCase{
            "C128_2D_Async",
            ShapeUtil::MakeShapeWithDenseLayout(C128, {512, 1025}, {0, 1}),
            PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes}),
    [](const ::testing::TestParamInfo<ChunkedLayoutRoundTripCase>& info) {
      return info.param.name;
    });

TEST(StreamExecutorGpuClientTest, Chunked1DStridedHostBufferRoundTrips) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * device_memory_space,
      client->addressable_devices()[0]->default_memory_space());
  constexpr int64_t kElems = 3LL << 20;  // 12 MiB of F32
  StridedFloatInputs inputs = MakeStridedFloatInputs(kElems);
  const std::vector<int64_t> stride2_bytes = {2 * sizeof(float)};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          inputs.strided.data(), F32, {kElems}, stride2_bytes,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, device_memory_space,
          /*device_layout=*/nullptr));
  ASSERT_OK(buffer->GetReadyFuture().Await());
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> dst_literal,
                       buffer->ToLiteral().Await());

  EXPECT_EQ(dst_literal->data<float>(), absl::MakeConstSpan(inputs.expected));
}

TEST(StreamExecutorGpuClientTest, NonDefaultLayoutSubByteS4RoundTrips) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * device_memory_space,
      client->addressable_devices()[0]->default_memory_space());
  Shape host_shape = ShapeUtil::MakeShape(S4, {2048, 8200});
  Layout col_layout = LayoutUtil::MakeLayout({0, 1});
  Literal src_literal = MakeDeterministicLiteral(host_shape);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          src_literal.untyped_data(), host_shape.element_type(),
          host_shape.dimensions(), /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, device_memory_space,
          &col_layout));
  ASSERT_OK(buffer->GetReadyFuture().Await());
  Literal dst_literal(host_shape);
  ASSERT_OK(buffer->ToLiteral(&dst_literal).Await());

  EXPECT_TRUE(LiteralTestUtil::Equal(src_literal, dst_literal));
}

TEST(StreamExecutorGpuClientTest,
     NonDefaultLayoutUnalignedSubByteS4RoundTrips) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * device_memory_space,
      client->addressable_devices()[0]->default_memory_space());
  Shape host_shape = ShapeUtil::MakeShape(S4, {2049, 8200});
  Layout col_layout = LayoutUtil::MakeLayout({0, 1});
  Literal src_literal = MakeDeterministicLiteral(host_shape);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          src_literal.untyped_data(), host_shape.element_type(),
          host_shape.dimensions(), /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, device_memory_space,
          &col_layout));
  ASSERT_OK(buffer->GetReadyFuture().Await());
  Literal dst_literal(host_shape);
  ASSERT_OK(buffer->ToLiteral(&dst_literal).Await());

  EXPECT_TRUE(LiteralTestUtil::Equal(src_literal, dst_literal));
}

TEST(StreamExecutorGpuClientTest, SwapMemorySpaceNonDefaultLayoutRoundTrips) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * swap_memory_space,
                       client->addressable_devices()[0]->memory_space_by_kind(
                           SwapMemorySpace::kKind));
  Shape host_shape = ShapeUtil::MakeShape(F32, {2048, 1025});
  Layout col_layout = LayoutUtil::MakeLayout({0, 1});
  Literal src_literal = MakeDeterministicLiteral(host_shape);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          src_literal.untyped_data(), host_shape.element_type(),
          host_shape.dimensions(), /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
          /*on_done_with_host_buffer=*/nullptr, swap_memory_space,
          &col_layout));
  ASSERT_OK(buffer->GetReadyFuture().Await());
  Literal dst_literal(host_shape);
  ASSERT_OK(buffer->ToLiteral(&dst_literal).Await());

  EXPECT_TRUE(LiteralTestUtil::Equal(src_literal, dst_literal));
}

TEST(StreamExecutorGpuClientTest, SwapMemorySpaceStridedHostBufferRoundTrips) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * swap_memory_space,
                       client->addressable_devices()[0]->memory_space_by_kind(
                           SwapMemorySpace::kKind));
  Shape col_shape =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {2048, 1025}, {0, 1});
  Literal col_src = MakeDeterministicLiteral(col_shape);
  Literal expected_row_major =
      col_src.Relayout(LayoutUtil::MakeDescendingLayout(2));
  const std::vector<int64_t> col_strides = {sizeof(float),
                                            2048 * sizeof(float)};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          col_src.untyped_data(), F32, {2048, 1025}, col_strides,
          PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
          /*on_done_with_host_buffer=*/nullptr, swap_memory_space,
          /*device_layout=*/nullptr));
  ASSERT_OK(buffer->GetReadyFuture().Await());
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> dst_literal,
                       buffer->ToLiteral().Await());

  EXPECT_TRUE(LiteralTestUtil::Equal(expected_row_major, *dst_literal));
}

TEST(StreamExecutorGpuClientTest, CopyToPinnedHostMemorySpaceInt4) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  std::vector<int8_t> data{1, 2, 3, 4};
  Shape shape = ShapeUtil::MakeShape(S4, {4});
  auto device = client->addressable_devices()[0];
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          *device->default_memory_space(), /*device_layout=*/nullptr));

  EXPECT_EQ(buffer->memory_space()->kind(), "device");

  auto* pinned_memory_space = device->memory_spaces()[1];
  EXPECT_EQ(pinned_memory_space->kind_id(), PinnedHostMemorySpace::kKindId);
  TF_ASSERT_OK_AND_ASSIGN(auto result,
                          buffer->CopyToMemorySpace(pinned_memory_space));

  EXPECT_EQ(result->memory_space()->kind(), "pinned_host");
  EXPECT_TRUE(result->IsOnCpu());

  TF_ASSERT_OK_AND_ASSIGN(auto literal, result->ToLiteral().Await());
  std::vector<xla::s4> expected{xla::s4(1), xla::s4(2), xla::s4(3), xla::s4(4)};
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<xla::s4>(expected),
                                     *literal));
}

TEST(StreamExecutorGpuClientTest, PinnedHostWithCustomHostMemoryAllocator) {
  GpuClientOptions options = GetTestGpuClientOptions();

  RecordingAllocator::AllocationSet allocations;
  options.host_memory_allocator_factory =
      [&](HostMemoryAllocator::Options options)
      -> absl::StatusOr<std::unique_ptr<HostMemoryAllocator>> {
    return std::make_unique<RecordingAllocator>(allocations,
                                                std::move(options));
  };

  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
  std::vector<int32_t> data{1, 2, 3, 4};
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  auto device = client->addressable_devices()[0];
  auto* pinned_memory_space = device->memory_spaces()[1];
  ASSERT_EQ(pinned_memory_space->kind_id(), PinnedHostMemorySpace::kKindId);
  ASSERT_OK_AND_ASSIGN(
      auto buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          pinned_memory_space, /*device_layout=*/nullptr));

  EXPECT_EQ(buffer->memory_space()->kind(), "pinned_host");
  EXPECT_TRUE(buffer->IsOnCpu());

  {
    ASSERT_OK_AND_ASSIGN(auto external_ref, buffer->AcquireExternalReference());
    EXPECT_THAT(allocations,
                Contains(external_ref->OpaqueDeviceMemoryDataPointer()));
  }

  ASSERT_OK_AND_ASSIGN(auto literal, buffer->ToLiteral().Await());
  std::vector<int32_t> expected{1, 2, 3, 4};
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(expected),
                                     *literal));
}

TEST(StreamExecutorGpuClientTest,
     PinnedHostRawTransfersDoNotAllocateStagingBuffer) {
  GpuClientOptions options = GetTestGpuClientOptions();
  options.should_stage_host_to_device_transfers = true;

  RecordingAllocator::AllocationSet allocations;
  std::atomic<int> total_allocations = 0;
  options.host_memory_allocator_factory =
      [&](HostMemoryAllocator::Options allocator_options)
      -> absl::StatusOr<std::unique_ptr<HostMemoryAllocator>> {
    return std::make_unique<RecordingAllocator>(
        allocations, std::move(allocator_options), &total_allocations);
  };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  ASSERT_GE(client->addressable_devices().size(), 1);
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * pinned_memory_space,
                       client->addressable_devices()[0]->memory_space_by_kind(
                           PinnedHostMemorySpace::kKind));

  const std::vector<int32_t> data = {10, 20, 30, 40};
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtClient::AsyncHostToDeviceTransferManager>
          transfer_manager,
      client->CreateBuffersForAsyncHostToDevice({shape}, pinned_memory_space));
  std::unique_ptr<PjRtBuffer> buffer = transfer_manager->RetrieveBuffer(0);

  // Transfer raw bytes from unpinned host memory into the pinned_host buffer.
  EXPECT_OK(transfer_manager->TransferRawDataToBuffer(
      0,
      absl::string_view(reinterpret_cast<const char*>(data.data()),
                        data.size() * sizeof(int32_t)),
      []() {}));
  EXPECT_OK(buffer->GetReadyFuture().Await());

  // Only the pinned_host buffer itself should have been allocated; no staging
  // buffer should be allocated for the H2D raw transfer.
  EXPECT_THAT(allocations, SizeIs(1));
  EXPECT_EQ(total_allocations.load(std::memory_order_relaxed), 1);

  // Copy raw bytes out to unpinned host memory (both full buffer and slice).
  std::vector<int32_t> dst(4, 0);
  EXPECT_OK(buffer->CopyRawToHost(dst.data(), 0, dst.size() * sizeof(int32_t))
                .Await());
  EXPECT_EQ(dst, data);

  std::vector<int32_t> slice_dst(2, 0);
  EXPECT_OK(buffer
                ->CopyRawToHostFuture(Future<void*>(slice_dst.data()),
                                      sizeof(int32_t), 2 * sizeof(int32_t))
                .Await());
  EXPECT_EQ(slice_dst, (std::vector<int32_t>{20, 30}));

  // Still only the single pinned_host buffer allocation.
  EXPECT_THAT(allocations, SizeIs(1));
  EXPECT_EQ(total_allocations.load(std::memory_order_relaxed), 1);
}

TEST(StreamExecutorGpuClientTest,
     PinnedHostRawTransferWaitsForComputeSynchronizedReuse) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_GE(client->addressable_devices().size(), 1);
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * pinned_memory_space,
                       client->addressable_devices()[0]->memory_space_by_kind(
                           PinnedHostMemorySpace::kKind));

  constexpr int64_t kNumElems = 1 << 20;
  const Shape shape = ShapeUtil::MakeShape(S32, {kNumElems});
  constexpr absl::string_view kMlirProgram = R"(
    func.func public @main(%arg0: tensor<1048576xi32> {
        mhlo.memory_kind = "pinned_host"
    }) -> (tensor<1048576xi32> {
        mhlo.memory_kind = "device"
    }) {
      %0 = stablehlo.custom_call @annotate_device_placement(%arg0) {
        has_side_effect = true,
        mhlo.frontend_attributes = {_xla_buffer_placement = "device"}
      } : (tensor<1048576xi32>) -> tensor<1048576xi32>
      %1 = stablehlo.constant dense<1> : tensor<1048576xi32>
      %2 = stablehlo.add %0, %1 : tensor<1048576xi32>
      return %2 : tensor<1048576xi32>
    }
  )";
  auto context = std::make_unique<mlir::MLIRContext>();
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                       ParseMlirModuleString(kMlirProgram, *context));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> executable,
      client->CompileAndLoad(
          MaybeOwningMlirModule(std::move(context), std::move(module)), {}));

  std::vector<int32_t> ones(kNumElems, 1);
  std::vector<int32_t> twos(kNumElems, 2);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtClient::AsyncHostToDeviceTransferManager> txm1,
      client->CreateBuffersForAsyncHostToDevice({shape}, pinned_memory_space));
  std::unique_ptr<PjRtBuffer> b1 = txm1->RetrieveBuffer(0);
  EXPECT_OK(txm1->TransferRawDataToBuffer(
      0,
      absl::string_view(reinterpret_cast<const char*>(ones.data()),
                        ones.size() * sizeof(int32_t)),
      []() {}));
  EXPECT_OK(b1->GetReadyFuture().Await());

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> results,
      executable->Execute({{b1.get()}}, ExecuteOptions()));

  // Delete b1 while compute_stream may still be reading it, returning its
  // pinned_host memory to the BFC allocator under kComputeSynchronized.
  b1.reset();

  // Allocate b2 (may reuse b1's memory) and immediately overwrite it via a raw
  // host-to-device transfer; this must wait for the prior compute_stream work.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtClient::AsyncHostToDeviceTransferManager> txm2,
      client->CreateBuffersForAsyncHostToDevice({shape}, pinned_memory_space));
  std::unique_ptr<PjRtBuffer> b2 = txm2->RetrieveBuffer(0);
  EXPECT_OK(txm2->TransferRawDataToBuffer(
      0,
      absl::string_view(reinterpret_cast<const char*>(twos.data()),
                        twos.size() * sizeof(int32_t)),
      []() {}));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> literal,
                       results[0][0]->ToLiteral().Await());
  EXPECT_THAT(literal->data<int32_t>(), Each(2));
  EXPECT_OK(b2->GetReadyFuture().Await());
}

TEST(StreamExecutorGpuClientTest, OpaqueDeviceMemoryDataPointer) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtClient> client,
      GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_THAT(client->addressable_devices(), SizeIs(Gt(0)));
  PjRtDevice* device = client->addressable_devices()[0];
  TF_ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memspace,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));

  // Create a pinned_host buffer
  std::vector<float> float_data{12.0, 34.0, 56.0, 78.0};
  Shape shape = ShapeUtil::MakeShapeWithType<float>({4});
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buf,
      client->BufferFromHostBuffer(
          static_cast<const void*>(float_data.data()), shape.element_type(),
          shape.dimensions(), /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memspace,
          /*device_layout=*/nullptr));
  ASSERT_THAT(buf->IsOnCpu(), true);
  TF_ASSERT_OK_AND_ASSIGN(size_t buf_sz, buf->GetOnDeviceSizeInBytes());
  ASSERT_THAT(buf_sz, Ge(sizeof(float) * 4));

  // Check that OpaqueDeviceMemoryDataPointer() points to actual data
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer::ExternalReference> ref,
                          buf->AcquireExternalReference());
  TF_ASSERT_OK(buf->GetReadyFuture().Await());
  const float* float_ptr =
      reinterpret_cast<const float*>(ref->OpaqueDeviceMemoryDataPointer());
  EXPECT_THAT(*float_ptr, FloatEq(12.0));
  EXPECT_THAT(*(float_ptr + 1), FloatEq(34.0));
  EXPECT_THAT(*(float_ptr + 2), FloatEq(56.0));
  EXPECT_THAT(*(float_ptr + 3), FloatEq(78.0));

  // Copy raw to device using OpaqueDeviceMemoryDataPointer(), and then read
  // back to host; expect to get back the same data
  TF_ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * default_ms,
                          device->default_memory_space());
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtClient::AsyncHostToDeviceTransferManager> txm,
      client->CreateBuffersForAsyncHostToDevice({shape}, default_ms));
  TF_ASSERT_OK(txm->TransferRawDataToBuffer(
      /*buffer_index=*/0,
      absl::string_view(
          static_cast<const char*>(ref->OpaqueDeviceMemoryDataPointer()),
          buf_sz),
      /*on_done=*/[]() {}));
  std::unique_ptr<PjRtBuffer> hbm_buf = txm->RetrieveBuffer(0);
  EXPECT_THAT(hbm_buf->GetOnDeviceSizeInBytes(),
              absl_testing::IsOkAndHolds(buf_sz));
  EXPECT_THAT(hbm_buf->HostShape(), absl_testing::IsOkAndHolds(shape));
  TF_ASSERT_OK(hbm_buf->GetReadyFuture().Await());
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> literal,
                          hbm_buf->ToLiteral().Await());
  EXPECT_THAT(literal->data<float>(), ElementsAreArray(float_data));
}

namespace {

constexpr char const* kD2HProgram = R"(
  HloModule f

  ENTRY main.5 {
    p = s32[4]{0} parameter(0)
    ROOT cc = s32[4] custom-call(p),
        custom_call_target="annotate_device_placement",
        frontend_attributes={_xla_buffer_placement="pinned_host"}
  }
)";

constexpr char const* kD2HProgramTupleOutput = R"(
  HloModule f

  ENTRY main.5 {
    p = s32[4]{0} parameter(0)
    cc = s32[4] custom-call(p),
        custom_call_target="annotate_device_placement",
        frontend_attributes={_xla_buffer_placement="pinned_host"}
    ROOT tuple = (s32[4]{0}, s32[4]{0}) tuple(s32[4]{0} p, s32[4]{0} cc)
  }
)";

constexpr char const* kCollectiveMemorySpaceOutput = R"(

  HloModule jit__psum, entry_computation_layout={(s32[1,4]{1,0})->s32[4]{0}}

  region_0.3 {
    Arg_0.0 = s32[] parameter(0)
    Arg_1.0 = s32[] parameter(1)
    ROOT add.0 = s32[] add(Arg_0.0, Arg_1.0)
  }

  ENTRY main.10_spmd {
    param = s32[1,4]{1,0} parameter(0)
    reshape = s32[4]{0} reshape(param)
    ROOT all-reduce = s32[4]{0} all-reduce(reshape), channel_id=1, to_apply=region_0.3
  }

)";

}  // namespace

TEST(StreamExecutorGpuClientTest, ExecutePinnedHostOutputTest) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  TF_ASSERT_OK_AND_ASSIGN(auto input, CreateDeviceBufferForTest(client.get()));
  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          CompileExecutable(kD2HProgram, *client));
  TF_ASSERT_OK_AND_ASSIGN(
      auto result, executable->Execute({{input.get()}}, ExecuteOptions()));

  std::vector<std::unique_ptr<xla::PjRtBuffer>>& result_buffers = result[0];
  EXPECT_EQ(result_buffers[0]->memory_space()->kind(), "pinned_host");
  TF_ASSERT_OK(result_buffers[0]->GetReadyFuture().Await());

  TF_ASSERT_OK_AND_ASSIGN(
      auto memory_stats, executable->GetExecutable()->GetCompiledMemoryStats());
  EXPECT_EQ(memory_stats.output_size_in_bytes, 0);
  EXPECT_EQ(memory_stats.host_output_size_in_bytes, 16);
  EXPECT_GT(memory_stats.peak_memory_in_bytes, 0);
  EXPECT_GT(memory_stats.total_allocation_bytes, 0);
  EXPECT_GT(memory_stats.indefinite_allocations, 0);
}

TEST(StreamExecutorGpuClientTest, ExecutePinnedHostOutputTupleTest) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  TF_ASSERT_OK_AND_ASSIGN(auto input, CreateDeviceBufferForTest(client.get()));

  // Build the output shape with the correct memory space set.
  Shape host_shape = input->on_device_shape();
  host_shape.mutable_layout()->set_memory_space(Layout::kHostMemorySpace);
  Shape out_shape =
      ShapeUtil::MakeTupleShape({input->on_device_shape(), host_shape});

  // Set the result layout so that the compiler assertions on memory
  // spaces pass.
  xla::CompileOptions options;
  options.executable_build_options.set_result_layout(out_shape);

  TF_ASSERT_OK_AND_ASSIGN(
      auto executable,
      CompileExecutable(kD2HProgramTupleOutput, *client, options));

  // Untuple the result so that we get separate buffers.
  // This is how JAX invokes XLA.
  ExecuteOptions execute_options;
  TF_ASSERT_OK_AND_ASSIGN(
      auto result, executable->Execute({{input.get()}}, execute_options));

  std::vector<std::unique_ptr<xla::PjRtBuffer>>& result_buffers = result[0];
  TF_ASSERT_OK(result_buffers[0]->GetReadyFuture().Await());
  EXPECT_EQ(result_buffers.size(), 2);
  EXPECT_EQ(result_buffers[0]->memory_space()->kind(), "device");
  EXPECT_EQ(result_buffers[1]->memory_space()->kind(), "pinned_host");
}

TEST(StreamExecutorGpuClientTest, ExecutableDeviceParameterMemoryKindTest) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          CompileExecutable(kD2HProgram, *client));

  TF_ASSERT_OK_AND_ASSIGN(
      auto memory_kinds,
      executable->GetExecutable()->GetParameterMemoryKinds());
  EXPECT_EQ(memory_kinds.size(), 1);
  EXPECT_EQ(memory_kinds[0].size(), 1);
  EXPECT_EQ(memory_kinds[0][0], "device");
}

TEST(StreamExecutorGpuClientTest, ExecutablePinnedHostOutputMemoryKindTest) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          CompileExecutable(kD2HProgram, *client));

  TF_ASSERT_OK_AND_ASSIGN(auto memory_kinds,
                          executable->GetExecutable()->GetOutputMemoryKinds());
  EXPECT_EQ(memory_kinds.size(), 1);
  EXPECT_EQ(memory_kinds[0].size(), 1);
  EXPECT_EQ(memory_kinds[0][0], "pinned_host");
}

TEST(StreamExecutorGpuClientTest, GetCompiledMemoryStatsCountTupleTable) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));

  constexpr char const* kManyTuplesHlo = R"(
HloModule test

ENTRY main {
p0 = f32[1]{0} parameter(0)
add0 = f32[1]{0} add(p0, p0)
ROOT t = (f32[1]{0}, f32[1]{0}, f32[1]{0}, f32[1]{0},
         f32[1]{0}, f32[1]{0}, f32[1]{0}, f32[1]{0},
         f32[1]{0}, f32[1]{0}, f32[1]{0}, f32[1]{0},
         f32[1]{0}, f32[1]{0}, f32[1]{0}, f32[1]{0},
         f32[1]{0}, f32[1]{0}, f32[1]{0}, f32[1]{0},
         f32[1]{0}, f32[1]{0}, f32[1]{0}, f32[1]{0},
         f32[1]{0}, f32[1]{0}, f32[1]{0}, f32[1]{0},
         f32[1]{0}, f32[1]{0}, f32[1]{0}, f32[1]{0})
 tuple(p0, add0, p0, add0,
       p0, add0, p0, add0,
       p0, add0, p0, add0,
       p0, add0, p0, add0,
       p0, add0, p0, add0,
       p0, add0, p0, add0,
       p0, add0, p0, add0,
       p0, add0, p0, add0)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          CompileExecutable(kManyTuplesHlo, *client));
  TF_ASSERT_OK_AND_ASSIGN(
      auto memory_stats, executable->GetExecutable()->GetCompiledMemoryStats());

  EXPECT_EQ(memory_stats.output_size_in_bytes, 384);
  EXPECT_EQ(memory_stats.host_output_size_in_bytes, 0);
  EXPECT_EQ(memory_stats.peak_memory_in_bytes, 388);
}

TEST(StreamExecutorGpuClientTest,
     ExecutablePinnedHostTupleOutputMemoryKindTest) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));

  // Build the output shape with the correct memory space set.
  Shape shape = ShapeUtil::MakeShapeWithDenseLayout(S32, {4}, {0});
  Shape host_shape = shape;
  host_shape.mutable_layout()->set_memory_space(Layout::kHostMemorySpace);
  Shape out_shape = ShapeUtil::MakeTupleShape({shape, host_shape});

  // Set the result layout so that the compiler assertions on memory
  // spaces pass.
  xla::CompileOptions options;
  options.executable_build_options.set_result_layout(out_shape);

  TF_ASSERT_OK_AND_ASSIGN(
      auto executable,
      CompileExecutable(kD2HProgramTupleOutput, *client, options));

  TF_ASSERT_OK_AND_ASSIGN(auto memory_kinds,
                          executable->GetExecutable()->GetOutputMemoryKinds());
  EXPECT_EQ(memory_kinds.size(), 1);
  EXPECT_EQ(memory_kinds[0].size(), 2);
  EXPECT_EQ(memory_kinds[0][0], "device");
  EXPECT_EQ(memory_kinds[0][1], "pinned_host");
}

TEST(StreamExecutorGpuClientTest, ProfileExecution) {
  static constexpr char const* kProgram = R"(
    HloModule profiled
      ENTRY main {
      c0 = f32[] constant(20)
      c1 = f32[] constant(21)
      ROOT res = f32[] add(c0, c1)
    })";
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          CompileExecutable(kProgram, *client));
  ExecutionProfile profile;
  ExecuteOptions opts;
  opts.execution_profile = &profile;
  TF_ASSERT_OK_AND_ASSIGN(auto results,
                          executable->Execute(/*argument_handles=*/{{}}, opts));
  TF_ASSERT_OK(results[0][0]->GetReadyFuture().Await());
  EXPECT_GT(profile.compute_time_ns(), 0);
}

TEST(StreamExecutorGpuClientTest, MlirAutoResultLayoutIsSet) {
  constexpr char kMlirWithParameterLayout[] =
      R"(
    func.func public @main(%arg0: tensor<2x4x2xi32> {
            mhlo.layout_mode = "{2, 1, 0}"
        }) -> (tensor<2x2x4xi32> {
            jax.result_info = "",
            mhlo.layout_mode = "auto"}) {
      %0 = stablehlo.transpose %arg0, dims = [0, 2, 1]
          : (tensor<2x4x2xi32>) -> tensor<2x2x4xi32>
      return %0 : tensor<2x2x4xi32>
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));

  auto context = std::make_unique<mlir::MLIRContext>();
  TF_ASSERT_OK_AND_ASSIGN(auto module, xla::ParseMlirModuleString(
                                           kMlirWithParameterLayout, *context));

  TF_ASSERT_OK_AND_ASSIGN(
      auto executable,
      client->CompileAndLoad(
          MaybeOwningMlirModule(std::move(context), std::move(module)), {}));
  TF_ASSERT_OK_AND_ASSIGN(auto modules,
                          executable->GetExecutable()->GetHloModules());

  auto result_layout =
      modules[0]->entry_computation_layout().result_layout().layout();
  EXPECT_EQ(result_layout, Layout({1, 2, 0}));
}

TEST(StreamExecutorGpuClientTest, MlirAutoParameterLayoutIsSet) {
  constexpr char kMlirWithParameterLayout[] =
      R"(
    func.func public @main(%arg0: tensor<2x4x2xi32> {
            mhlo.layout_mode = "auto"
        }) -> (tensor<2x2x4xi32> {
            jax.result_info = "",
            mhlo.layout_mode = "{2, 1, 0}"}) {
      %0 = stablehlo.transpose %arg0, dims = [0, 2, 1]
          : (tensor<2x4x2xi32>) -> tensor<2x2x4xi32>
      return %0 : tensor<2x2x4xi32>
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));

  auto context = std::make_unique<mlir::MLIRContext>();
  TF_ASSERT_OK_AND_ASSIGN(auto module, xla::ParseMlirModuleString(
                                           kMlirWithParameterLayout, *context));

  TF_ASSERT_OK_AND_ASSIGN(
      auto executable,
      client->CompileAndLoad(
          MaybeOwningMlirModule(std::move(context), std::move(module)), {}));
  TF_ASSERT_OK_AND_ASSIGN(auto modules,
                          executable->GetExecutable()->GetHloModules());

  // Check that the executable can be serialized.
  ASSERT_OK(executable->GetExecutable()->SerializeExecutable());

  auto first_param_layout =
      modules[0]->entry_computation_layout().parameter_layout(0).layout();
  EXPECT_EQ(first_param_layout, Layout({1, 2, 0}));
}

TEST(StreamExecutorGpuClientTest, ValidatesClientName) {
  TF_ASSERT_OK_AND_ASSIGN(auto client,
                          GetStreamExecutorGpuClient(GpuClientOptions()));

  static constexpr char const* kAddProgram =
      R"(
HloModule Add.6, entry_computation_layout={(f32[], f32[])->(f32[], f32[])}

ENTRY %Add.6 (a.1: f32[], b.2: f32[]) -> (f32[], f32[]) {
  %a.1 = f32[] parameter(0)
  %b.2 = f32[] parameter(1)
  %add.3 = f32[] add(f32[] %a.1, f32[] %b.2)
  %add.4 = f32[] add(f32[] %add.3, f32[] %add.3)
  ROOT %tuple.5 = (f32[], f32[]) tuple(f32[] %add.3, f32[] %add.4)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          CompileExecutable(kAddProgram, *client));
  ASSERT_OK_AND_ASSIGN(std::string serialized,
                       executable->SerializeExecutable());

  ExecutableAndOptionsProto proto;
  ASSERT_OK(ReadSplitProto(
      std::make_unique<riegeli::StringReader<>>(serialized), proto));
  EXPECT_EQ(proto.pjrt_client_name(), "PjRtStreamExecutorClient");
  proto.set_pjrt_client_name("SomeGpuClient");
  std::string modified_serialized;
  ASSERT_OK(WriteSplitExecutableAndOptions(
      proto, std::make_unique<riegeli::StringWriter<>>(&modified_serialized)));

  EXPECT_THAT(client->DeserializeExecutable(modified_serialized, std::nullopt),
              absl_testing::StatusIs(
                  absl::StatusCode::kInternal,
                  HasSubstr("PjRt client type expected by the serialized "
                            "executable: SomeGpuClient")));
}

TEST(StreamExecutorGpuClientTest,
     SerializeStreamExecutorExecutableSplitProtoAndDeserialize) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GpuClientOptions()));
  static constexpr absl::string_view kAddProgram =
      R"hlo(
      HloModule Add, entry_computation_layout={(f32[], f32[])->(f32[], f32[])}

      ENTRY %Add (a: f32[], b: f32[]) -> (f32[], f32[]) {
        %a = f32[] parameter(0)
        %b = f32[] parameter(1)
        %add = f32[] add(f32[] %a, f32[] %b)
        ROOT %tuple = (f32[], f32[]) tuple(f32[] %add, f32[] %add)
      }
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       CompileExecutable(kAddProgram, *client));
  PjRtExecutable* se_exe = executable->GetExecutable();
  ASSERT_OK_AND_ASSIGN(std::string serialized, se_exe->SerializeExecutable());

  {
    // Check that the executable is a serialized as a split proto, meaning it
    // supports executables larger than 2GB.
    auto reader = std::make_unique<riegeli::StringReader<>>(serialized);
    ASSERT_THAT(IsSplitProto(*reader), IsOkAndHolds(true));
  }

  ASSERT_OK(client->DeserializeExecutable(serialized, std::nullopt));
}

TEST(StreamExecutorGpuClientTest,
     ReadSerializedExecutableAndOptionsFromString) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GpuClientOptions()));
  static constexpr absl::string_view kAddProgram =
      R"hlo(
      HloModule Add, entry_computation_layout={(f32[], f32[])->(f32[], f32[])}

      ENTRY %Add (a: f32[], b: f32[]) -> (f32[], f32[]) {
        %a = f32[] parameter(0)
        %b = f32[] parameter(1)
        %add = f32[] add(f32[] %a, f32[] %b)
        ROOT %tuple = (f32[], f32[]) tuple(f32[] %add, f32[] %add)
      }
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       CompileExecutable(kAddProgram, *client));
  PjRtExecutable* se_exe = executable->GetExecutable();
  ASSERT_OK_AND_ASSIGN(std::string serialized, se_exe->SerializeExecutable());

  ASSERT_OK_AND_ASSIGN(ExecutableAndOptionsProto proto,
                       SerializedGpuExecutableFromString(serialized));
  EXPECT_THAT(proto.serialized_executable(), Not(IsEmpty()));
}

TEST(StreamExecutorGpuClientTest, DeserializeEarlyExitExecutableFails) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GpuClientOptions()));
  static constexpr absl::string_view kAddProgram = R"hlo(
    HloModule Add, entry_computation_layout={(f32[], f32[])->f32[]}

    ENTRY %Add (a: f32[], b: f32[]) -> f32[] {
      %a = f32[] parameter(0)
      %b = f32[] parameter(1)
      ROOT %add = f32[] add(f32[] %a, f32[] %b)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kAddProgram));

  // An early-exit compilation stops after layout assignment and only
  // serializes the compile options, so there is nothing to deserialize.
  CompileOptions compile_options;
  compile_options.executable_build_options.mutable_debug_options()
      ->set_xla_early_exit_with_layouts(true);
  ASSERT_OK_AND_ASSIGN(
      PjRtExecutableRef executable,
      client->Compile(XlaComputation(module->ToProto()), compile_options));
  ASSERT_OK_AND_ASSIGN(std::string serialized,
                       executable->SerializeExecutable());

  EXPECT_THAT(client->DeserializeExecutable(serialized, std::nullopt),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("cannot be deserialized")));
  EXPECT_THAT(
      client->LoadSerializedExecutable(serialized, std::nullopt, LoadOptions()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("cannot be deserialized")));
}

TEST(StreamExecutorGpuClientTest, DeserializeExecutableWithOptionsOverrides) {
  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(GpuClientOptions()));

  static constexpr absl::string_view kAddProgram = R"(
    HloModule Add.6, entry_computation_layout={(f32[], f32[])->(f32[], f32[])}
    ENTRY %add.6 (a.1: f32[], b.2: f32[]) -> (f32[], f32[]) {
      %a.1 = f32[] parameter(0)
      %b.2 = f32[] parameter(1)
      %add.3 = f32[] add(f32[] %a.1, f32[] %b.2)
      %add.4 = f32[] add(f32[] %add.3, f32[] %add.3)
      ROOT %tuple.5 = (f32[], f32[]) tuple(f32[] %add.3, f32[] %add.4)
    }
  )";

  CompileOptions compile_options;
  // Use a debug option override
  compile_options.env_option_overrides.push_back(
      {"xla_gpu_graph_min_graph_size", int64_t{42}});
  ASSERT_OK_AND_ASSIGN(auto executable, CompileExecutable(kAddProgram, *client,
                                                          compile_options));
  ASSERT_OK_AND_ASSIGN(std::string serialized,
                       executable->SerializeExecutable());
  // Reload without passing explicit CompileOptions (so it deserializes from
  // proto)
  ASSERT_OK_AND_ASSIGN(auto reloaded_executable,
                       client->DeserializeExecutable(serialized, std::nullopt));

  // Verify the override has been applied after deserialization
  ASSERT_OK_AND_ASSIGN(CompileOptions reloaded_options,
                       reloaded_executable->GetCompileOptions());
  EXPECT_EQ(reloaded_options.executable_build_options.debug_options()
                .xla_gpu_graph_min_graph_size(),
            42);
}

TEST(StreamExecutorGpuClientTest, MlirParameterLayoutIsSetInHlo) {
  constexpr char kMlirWithParameterLayout[] =
      R"(
    func.func public @main(%arg0: tensor<2x2x2xi32> {
            mhlo.layout_mode = "{0, 2, 1}"
        }) -> (tensor<2x2x2xi32> {
            jax.result_info = "",
            mhlo.layout_mode = "default"}) {
      return %arg0 : tensor<2x2x2xi32>
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));

  auto context = std::make_unique<mlir::MLIRContext>();
  TF_ASSERT_OK_AND_ASSIGN(auto module, xla::ParseMlirModuleString(
                                           kMlirWithParameterLayout, *context));

  TF_ASSERT_OK_AND_ASSIGN(
      auto executable,
      client->CompileAndLoad(
          MaybeOwningMlirModule(std::move(context), std::move(module)), {}));
  TF_ASSERT_OK_AND_ASSIGN(auto modules,
                          executable->GetExecutable()->GetHloModules());

  auto first_param_layout =
      modules[0]->entry_computation_layout().parameter_layout(0).layout();
  EXPECT_EQ(first_param_layout, Layout({0, 2, 1}));
}

TEST(StreamExecutorGpuClientTest, MlirParameterLayoutFromOptionsIsSetInHlo) {
  constexpr char kMlirCopy[] =
      R"(
    func.func public @main(%arg0: tensor<2x2x2xi32> {
            mhlo.layout_mode = "default"
        }) -> (tensor<2x2x2xi32> {
            jax.result_info = "",
            mhlo.layout_mode = "default"}) {
      return %arg0 : tensor<2x2x2xi32>
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));

  auto context = std::make_unique<mlir::MLIRContext>();
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          xla::ParseMlirModuleString(kMlirCopy, *context));

  xla::CompileOptions options;
  options.argument_layouts = {
      {ShapeUtil::MakeShapeWithDenseLayout(S32, {2, 2, 2}, {0, 2, 1})}};
  TF_ASSERT_OK_AND_ASSIGN(
      auto executable, client->Compile(MaybeOwningMlirModule(std::move(context),
                                                             std::move(module)),
                                       options));
  TF_ASSERT_OK_AND_ASSIGN(auto modules, executable->GetHloModules());

  auto first_param_layout =
      modules[0]->entry_computation_layout().parameter_layout(0).layout();
  EXPECT_EQ(first_param_layout, Layout({0, 2, 1}));
}

TEST(StreamExecutorGpuClientTest, GetDefaultLayout) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  auto shape = ShapeUtil::MakeShape(S4, {2, 2});

  TF_ASSERT_OK_AND_ASSIGN(
      auto layout,
      client->GetDefaultLayout(shape.element_type(), shape.dimensions()));
  EXPECT_EQ(layout.element_size_in_bits(), 4);

  TF_ASSERT_OK_AND_ASSIGN(auto* const topology,
                          client->GetTopologyDescription());
  TF_ASSERT_OK_AND_ASSIGN(
      layout,
      topology->GetDefaultLayout(shape.element_type(), shape.dimensions()));
  EXPECT_EQ(layout.element_size_in_bits(), 4);
}

TEST(StreamExecutorGpuClientTest, AutoLayoutIsSupported) {
  const char* hlo_text = R"(
  HloModule DotLayout,
    entry_computation_layout={(f32[2,3,5],f32[3,4,5])->f32[5,2,4]{2,1,0}}

  ENTRY dot {
    p0 = f32[2,3,5]{2,1,0} parameter(0)
    p1 = f32[3,4,5]{2,1,0} parameter(1)
    ROOT dot.1330.10585 = f32[5,2,4]{2,1,0} dot(p0, p1),
      lhs_batch_dims={2}, lhs_contracting_dims={1},
      rhs_batch_dims={2}, rhs_contracting_dims={0}
  })";

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> m,
      ParseAndReturnUnverifiedModule(
          hlo_text, {}, HloParserOptions().set_fill_missing_layouts(false)));

  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  CompileOptions compile_options;
  compile_options.executable_build_options.mutable_debug_options()
      ->set_xla_pjrt_allow_auto_layout_in_hlo(true);
  XlaComputation computation = m->ToProto();
  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          client->CompileAndLoad(computation, compile_options));
  TF_ASSERT_OK_AND_ASSIGN(auto layouts,
                          executable->GetExecutable()->GetParameterLayouts());
  // Check that the assigned layouts are not default.
  EXPECT_NE(layouts[0]->ToString(), "{2,1,0}");
  EXPECT_NE(layouts[1]->ToString(), "{2,1,0}");
}

// Same test as SendRecvChunked, but check non-zero GPU device time measurement.
TEST(StreamExecutorGpuClientTest, NonZeroGPUDeviceTimeMeasurementSingleGPU) {
  if (tsl::kIsOpenSource) {
    GTEST_SKIP()
        << "DeviceTimeMeasurement implementation isn't available in OSS.";
  }
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));

  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          CompileExecutable(kProgram, *client));

  std::array<float, 2> sent_value = {0.0f, 0.0f};

  // Send buffer to host.
  SendCallback send_callback = {
      /*channel_id=*/1, [&](const PjRtTransferMetadata& m, PjRtChunk chunk,
                            int64_t total_size_in_bytes, bool done) {
        float* data = reinterpret_cast<float*>(chunk.data());
        sent_value[0] = data[0];
        sent_value[1] = data[1];
        return absl::OkStatus();
      }};

  // Recv buffer from host.
  RecvCallback recv_callback = {
      /*channel_id=*/2, [&](const PjRtTransferMetadata& m,
                            std::unique_ptr<CopyToDeviceStream> stream) {
        auto chunk0 = PjRtChunk::AllocateDefault(sizeof(float));
        *reinterpret_cast<float*>(chunk0.data()) = 5.0f;
        CHECK_OK(stream->AddChunk(std::move(chunk0)).Await());

        auto chunk1 = PjRtChunk::AllocateDefault(sizeof(float));
        *reinterpret_cast<float*>(chunk1.data()) = 6.0f;
        CHECK_OK(stream->AddChunk(std::move(chunk1)).Await());

        return absl::OkStatus();
      }};

  // Callbacks for point-to-point communication ops.
  std::vector<std::vector<SendCallback>> send_callbacks = {{send_callback}};
  std::vector<std::vector<RecvCallback>> recv_callbacks = {{recv_callback}};

  ExecuteOptions opts;
  opts.send_callbacks = send_callbacks;
  opts.recv_callbacks = recv_callbacks;

  // Test non-zero GPU device time measurement.
  auto measurement0 = CreateDeviceTimeMeasurement();
  auto result = executable->Execute(/*argument_handles=*/{{}}, opts);

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> result_literal,
                          ExtractSingleResult(result));
  EXPECT_EQ(sent_value[0], 2.0f);
  EXPECT_EQ(sent_value[1], 3.0f);
  EXPECT_TRUE(LiteralTestUtil::Equal(LiteralUtil::CreateR1<float>({5.0f, 6.0f}),
                                     *result_literal));

  // Check measurement after execution completes.
  EXPECT_GT(
      measurement0->GetTotalDuration(DeviceTimeMeasurement::DeviceType::kGpu),
      absl::ZeroDuration());
}

TEST(StreamExecutorGpuClientTest, DmaMapUnmap) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto gpu_client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  auto client = absl::down_cast<CommonPjRtClient*>(gpu_client.get())
                    ->raw_client()
                    ->down_cast<PjRtStreamExecutorRawClient>();
  size_t dma_size = 1024;
  size_t alignment = 4096;
  auto host_dma_ptr = tsl::port::AlignedMalloc(
      dma_size, static_cast<std::align_val_t>(alignment));
  auto host_dma_ptr_cleanup =
      absl::Cleanup([host_dma_ptr, dma_size, alignment] {
        tsl::port::AlignedSizedFree(host_dma_ptr, dma_size,
                                    static_cast<std::align_val_t>(alignment));
      });
  TF_EXPECT_OK(client->DmaMap(host_dma_ptr, dma_size));
  EXPECT_TRUE(client->IsHostMemoryPinned(host_dma_ptr, dma_size));
  EXPECT_FALSE(client->IsHostMemoryPinned(
      reinterpret_cast<char*>(host_dma_ptr) + 5, dma_size));
  TF_EXPECT_OK(client->DmaUnmap(host_dma_ptr));
  EXPECT_FALSE(client->IsHostMemoryPinned(host_dma_ptr, dma_size));
}

TEST(StreamExecutorGpuClientTest, RawBuffer) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));

  std::vector<int32_t> data(256);
  absl::c_iota(data, 10);

  Shape shape = ShapeUtil::MakeShape(S32, {256});
  auto buffer =
      client
          ->BufferFromHostBuffer(
              data.data(), shape.element_type(), shape.dimensions(),
              /*byte_strides=*/std::nullopt,
              PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
              nullptr,
              *client->addressable_devices()[0]->default_memory_space(),
              /*device_layout=*/nullptr)
          .value();
  TF_ASSERT_OK(buffer->GetReadyFuture().Await());
  TF_ASSERT_OK_AND_ASSIGN(auto raw_buffer,
                          PjRtRawBuffer::CreateRawAliasOfBuffer(buffer.get()));
  ASSERT_EQ(raw_buffer->memory_space(), buffer->memory_space());
  size_t on_device_size = raw_buffer->GetOnDeviceSizeInBytes();
  ASSERT_EQ(on_device_size, 1024);

  std::vector<int32_t> data2(256);
  absl::c_iota(data2, 47);
  auto* dst1 =
      tsl::port::AlignedMalloc(1024, static_cast<std::align_val_t>(1024));
  auto* dst2 =
      tsl::port::AlignedMalloc(1024, static_cast<std::align_val_t>(1024));
  memcpy(dst1, data2.data(), sizeof(int32_t) * data2.size());
  TF_EXPECT_OK(raw_buffer->CopyRawHostToDevice(dst1, 0, 1024).Await());
  TF_EXPECT_OK(raw_buffer->CopyRawDeviceToHost(dst2, 0, 1024).Await());
  EXPECT_EQ(absl::MakeSpan(reinterpret_cast<int32_t*>(dst2), 256), data2);

  tsl::port::AlignedFree(dst1);
  tsl::port::AlignedFree(dst2);
}

// Returns a 4096x4096 matrix of zeros.
constexpr char kInitMatrixProgram[] =
    R"(
HloModule jit_init_matrix, input_output_alias={}, entry_computation_layout={()->f32[4096,4096]{1,0}}

ENTRY main.5 {
  %a = f32[] constant(0)
  ROOT %b = f32[4096,4096]{1,0} broadcast(%a), dimensions={}
}
)";

// Runs a slow computation on its first argument, and only then reads the
// first element of its second argument.
constexpr char kSlowCheckProgram[] =
    R"(
HloModule jit_slow_verify, input_output_alias={}, entry_computation_layout={(f32[4096,4096]{1,0}, s32[4194304]{0})->(f32[4096,4096]{1,0}, s32[])}

ENTRY main.5 {
  %w.0 = f32[4096,4096]{1,0} parameter(0), sharding={replicated}
  %w.1 = f32[4096,4096]{1,0} dot(%w.0, %w.0), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  %w.2 = f32[4096,4096]{1,0} dot(%w.1, %w.1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  %checks.1 = s32[4194304]{0} parameter(1), sharding={replicated}
  %optimization_barrier.4 = (f32[4096,4096]{1,0}, s32[4194304]{0}) tuple(%w.2, %checks.1)
  %optimization_barrier.5 = (f32[4096,4096]{1,0}, s32[4194304]{0}) opt-barrier(%optimization_barrier.4)
  %optimization_barrier.6 = f32[4096,4096]{1,0} get-tuple-element(%optimization_barrier.5), index=0
  %optimization_barrier.7 = s32[4194304]{0} get-tuple-element(%optimization_barrier.5), index=1
  %slice.1 = s32[1]{0} slice(%optimization_barrier.7), slice={[0:1]}
  %squeeze.1 = s32[] reshape(%slice.1)
  ROOT %tuple.1 = (f32[4096,4096]{1,0}, s32[]) tuple(%optimization_barrier.6, %squeeze.1)
}
)";

TEST(StreamExecutorGpuClientTest, ComputeSynchronizedAllocatorRace) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  PjRtDevice* const device = client->addressable_devices()[0];

  std::unique_ptr<xla::PjRtBuffer> w;
  {
    TF_ASSERT_OK_AND_ASSIGN(auto executable,
                            CompileExecutable(kInitMatrixProgram, *client));
    std::vector<std::vector<PjRtBuffer*>> input_ptrs = {{}};
    TF_ASSERT_OK_AND_ASSIGN(
        auto results,
        executable->Execute(absl::MakeSpan(input_ptrs), ExecuteOptions()));
    w = std::move(results[0][0]);
  }

  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          CompileExecutable(kSlowCheckProgram, *client));

  size_t dma_size = 4 * 1024;
  size_t alignment = 1024;
  auto host_dma_ptr = tsl::port::AlignedMalloc(
      dma_size, static_cast<std::align_val_t>(alignment));
  auto host_dma_ptr_deleter =
      absl::Cleanup([host_dma_ptr, dma_size, alignment] {
        tsl::port::AlignedSizedFree(host_dma_ptr, dma_size,
                                    static_cast<std::align_val_t>(alignment));
      });
  TF_EXPECT_OK(client->DmaMap(host_dma_ptr, dma_size));
  memset(host_dma_ptr, 0, dma_size);
  Shape shape =
      ShapeUtil::MakeShape(S32, {static_cast<int64_t>(dma_size * 1024)});

  void* last_opaque_ptr = nullptr;
  bool clobbered = false;
  std::vector<std::unique_ptr<xla::PjRtBuffer>> res_lst;
  for (int32_t i = 0; i < 10; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(auto transfer_manager,
                            client->CreateBuffersForAsyncHostToDevice(
                                {shape}, device->memory_spaces()[0]));
    auto buffer = transfer_manager->RetrieveBuffer(0);
    TF_ASSERT_OK_AND_ASSIGN(
        auto raw_buffer,
        xla::PjRtRawBuffer::CreateRawAliasOfBuffer(buffer.get()));

    auto* opaque_ptr = raw_buffer->OpaqueDeviceMemoryDataPointer();
    if (opaque_ptr == last_opaque_ptr) {
      clobbered = true;
    }
    last_opaque_ptr = opaque_ptr;

    memcpy(host_dma_ptr, &i, sizeof(int32_t));
    absl::Notification done;
    TF_EXPECT_OK(transfer_manager->TransferRawDataToSubBuffer(
        0, host_dma_ptr, 0, dma_size, true, [&done]() { done.Notify(); }));
    done.WaitForNotification();

    std::vector<std::vector<xla::PjRtBuffer*>> input_ptrs = {
        {w.get(), buffer.get()}};
    TF_ASSERT_OK_AND_ASSIGN(
        auto results,
        executable->Execute(absl::MakeSpan(input_ptrs), ExecuteOptions()));
    w = std::move(results[0][0]);
    res_lst.push_back(std::move(results[0][1]));
    if (i - 1 > 0) {
      TF_EXPECT_OK(res_lst[i - 1]->GetReadyFuture().Await());
    }
  }

  std::vector<int32_t> expected;
  std::vector<int32_t> actual;
  for (int32_t i = 0; i < static_cast<int32_t>(res_lst.size()); ++i) {
    TF_ASSERT_OK_AND_ASSIGN(auto lit, res_lst[i]->ToLiteral().Await());
    expected.push_back(i);
    actual.push_back(lit->data<int32_t>()[0]);
  }

  EXPECT_EQ(expected, actual);

  EXPECT_TRUE(clobbered);

  TF_EXPECT_OK(client->DmaUnmap(host_dma_ptr));
}

TEST(StreamExecutorGpuClientTest, EventCaching) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  auto raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                        ->raw_client()
                        ->down_cast<PjRtStreamExecutorRawClient>();
  auto* async_work_runner = raw_client->async_work_runner();
  const auto& device = client->addressable_devices()[0];
  TF_ASSERT_OK_AND_ASSIGN(
      LocalDeviceState * local_device_state,
      raw_client->GetLocalDeviceState(device->local_device_id()));
  size_t sync_point0 = local_device_state->GetNextComputeStreamSyncPoint();
  TF_ASSERT_OK_AND_ASSIGN(auto event0,
                          local_device_state->GetEventForComputeStreamSyncPoint(
                              sync_point0, async_work_runner));
  TF_ASSERT_OK_AND_ASSIGN(auto event1,
                          local_device_state->GetEventForComputeStreamSyncPoint(
                              sync_point0, async_work_runner));
  size_t sync_point1 = local_device_state->GetNextComputeStreamSyncPoint();
  TF_ASSERT_OK_AND_ASSIGN(auto event2,
                          local_device_state->GetEventForComputeStreamSyncPoint(
                              sync_point1, async_work_runner));
  // Events are getting cached.
  EXPECT_EQ(&*event0, &*event1);
  // New events are getting assigned.
  EXPECT_NE(&*event0, &*event2);
  tsl::BlockUntilReady(event2);
  // Wait for the background cleanup callback to prune the completed event0,
  // which is happening asynchronously.
  // If pruning has occurred, querying with nullptr_if_past = true will return a
  // null event.
  bool pruned = false;
  absl::Time deadline = absl::Now() + absl::Seconds(1);
  while (absl::Now() < deadline) {
    TF_ASSERT_OK_AND_ASSIGN(
        auto event,
        local_device_state->GetEventForComputeStreamSyncPoint(
            sync_point0, async_work_runner, /*nullptr_if_past=*/true));
    if (!event) {
      pruned = true;
      break;
    }
    absl::SleepFor(absl::Milliseconds(10));
  }
  ASSERT_TRUE(pruned) << "Timeout waiting for completed event0 to be pruned.";

  TF_ASSERT_OK_AND_ASSIGN(auto event3,
                          local_device_state->GetEventForComputeStreamSyncPoint(
                              sync_point0, async_work_runner));
  EXPECT_EQ(&*event3, &*event2);
}

TEST(StreamExecutorGpuClientTest, LinkedEventPromise) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto pjrt_client, GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  auto* client = absl::down_cast<CommonPjRtClient*>(pjrt_client.get());
  auto* memory_space = client->memory_spaces()[0];
  auto literal = LiteralUtil::CreateR1<float>({41.0f, 42.0f, 43.0f, 44.0f});
  TF_ASSERT_OK_AND_ASSIGN(
      Shape device_shape,
      client->MakeDefaultShapeForMemorySpace(memory_space, literal.shape(),
                                             /*layout=*/nullptr));
  TF_ASSERT_OK_AND_ASSIGN(
      int64_t on_device_bytes_count,
      client->GetOnDeviceBytesCount(memory_space, device_shape));
  TF_ASSERT_OK_AND_ASSIGN(
      auto raw_buffer,
      client->AllocateRawBuffer(memory_space, on_device_bytes_count,
                                /*retry_on_oom=*/true,
                                /*allocate_after=*/{}));
  PjRtDeviceEventPromiseRef promise;
  PjRtDeviceEventRef event;
  TF_ASSERT_OK_AND_ASSIGN(std::tie(promise, event),
                          client->CreateLinkedEventPromise(memory_space, ""));
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer, client->DefineBuffer(device_shape, memory_space, raw_buffer,
                                        {std::move(event)}));

  TF_ASSERT_OK_AND_ASSIGN(
      auto definition_event,
      client->LinearizeInto(
          literal, device_shape,
          PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
          raw_buffer));
  promise.Set(std::move(definition_event));

  TF_ASSERT_OK_AND_ASSIGN(auto new_literal, buffer->ToLiteral().Await());
  ASSERT_EQ(literal, *new_literal);
}

TEST(StreamExecutorGpuClientTest,
     DeferredTransferMaterializesAllocationEventWhenScheduled) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtClient> pjrt_client,
      GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  auto* client = absl::down_cast<CommonPjRtClient*>(pjrt_client.get());
  auto* raw_client =
      client->raw_client()->down_cast<PjRtStreamExecutorRawClient>();
  PjRtDevice* device = client->addressable_devices()[0];
  TF_ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                          device->default_memory_space());
  TF_ASSERT_OK_AND_ASSIGN(
      LocalDeviceState * local_device_state,
      raw_client->GetLocalDeviceState(device->local_device_id()));
  ASSERT_EQ(local_device_state->allocation_model(),
            LocalDeviceState::kComputeSynchronized);

  constexpr int64_t kSize = 16;
  TF_ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef raw_buffer,
      client->AllocateRawBuffer(memory_space, kSize, /*retry_on_oom=*/true,
                                /*allocate_after=*/{}));
  size_t sync_point = local_device_state->GetNextComputeStreamSyncPoint();

  // Schedule a transfer whose dependency is not ready yet, so the transfer
  // itself (including `WaitForAllocation`) is deferred.
  PjRtDeviceEventPromiseRef promise;
  PjRtDeviceEventRef dependency;
  TF_ASSERT_OK_AND_ASSIGN(std::tie(promise, dependency),
                          client->CreateLinkedEventPromise(memory_space, ""));
  std::vector<char> src(kSize, 1);
  PjRtDeviceEventRefVector dependencies;
  dependencies.push_back(std::move(dependency));
  TF_ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef transfer_event,
      raw_buffer->CopyRawHostToDeviceAndReturnEvent(
          src.data(), /*offset=*/0, kSize, std::move(dependencies)));

  // The allocation event is recorded when the transfer is scheduled, so it is
  // ahead of any work enqueued on the compute stream afterwards.
  EXPECT_EQ(local_device_state->GetNextComputeStreamSyncPoint(),
            sync_point + 1);

  promise.SetReady();
  tsl::BlockUntilReady(transfer_event.async_value());
  EXPECT_EQ(transfer_event.GetErrorIfPresent(), std::nullopt);
}

TEST(StreamExecutorGpuClientTest, GetAbiVersion) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));

  static constexpr char const* kAddProgram =
      R"(
HloModule Add.6, entry_computation_layout={(f32[], f32[])->(f32[], f32[])}

ENTRY %Add.6 (a.1: f32[], b.2: f32[]) -> (f32[], f32[]) {
  %a.1 = f32[] parameter(0)
  %b.2 = f32[] parameter(1)
  %add.3 = f32[] add(f32[] %a.1, f32[] %b.2)
  %add.4 = f32[] add(f32[] %add.3, f32[] %add.3)
  ROOT %tuple.5 = (f32[], f32[]) tuple(f32[] %add.3, f32[] %add.4)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       CompileExecutable(kAddProgram, *client));

  LOG(ERROR) << typeid(*executable).name();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtExecutableAbiVersion> executable_abi_version,
      executable->GetAbiVersion());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtRuntimeAbiVersion> runtime_abi_version,
      client->RuntimeAbiVersion());
  EXPECT_OK(runtime_abi_version->IsCompatibleWith(*executable_abi_version));
}

TEST(StreamExecutorGpuClientTest,
     TopologyDescriptionHasTargetConfigAndHostTargetMachineOptions) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(const PjRtTopologyDescription* topology,
                       client->GetTopologyDescription());
  EXPECT_THAT(topology->Attributes(), Contains(Pair("target_config", _)));
  EXPECT_THAT(topology->Attributes(),
              Contains(Pair("host_target_machine_options", _)));

  auto se_topology =
      dynamic_cast<const StreamExecutorGpuTopologyDescription*>(topology);
  ASSERT_NE(se_topology, nullptr);
  EXPECT_TRUE(se_topology->gpu_topology().has_gpu_target_config());
  EXPECT_TRUE(
      se_topology->gpu_topology().host_target_machine_options().has_value());
}

// The "platform" allocator must return a MultiDeviceAdapter wrapping
// synchronous StreamExecutorMemoryAllocator instances at the PJRT level.
TEST(StreamExecutorGpuClientTest, PlatformAllocatorIsSynchronousPassthrough) {
  GpuClientOptions options;
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kPlatform;
  options.allowed_devices = {0};

  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));

  auto raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                        ->raw_client()
                        ->down_cast<PjRtStreamExecutorRawClient>();
  EXPECT_NE(dynamic_cast<se::MultiDeviceAdapter*>(raw_client->allocator()),
            nullptr);
}

// Creates GPU clients on device 0 whose sub-allocator free visitors record
// every device allocation returned by an allocator.
class FreeVisitorTest : public ::testing::Test {
 protected:
  struct FreedMemory {
    void* ptr;
    int device_ordinal;
    size_t num_bytes;
  };

  // Creates a client with `allocator_config` plus a free visitor that appends
  // to `freed()`. The client must not outlive the fixture.
  absl::StatusOr<std::unique_ptr<PjRtClient>> CreateClient(
      GpuAllocatorConfig allocator_config) {
    allocator_config.sub_allocator_free_visitors.push_back(
        [this](void* ptr, int device_ordinal, size_t num_bytes) {
          absl::MutexLock lock(mu_);
          freed_.push_back({ptr, device_ordinal, num_bytes});
        });
    GpuClientOptions options;
    options.allocator_config = std::move(allocator_config);
    options.allowed_devices = {0};
    return GetStreamExecutorGpuClient(options);
  }

  // Allocates 1 MiB in `memory_space` on device 0 with the client allocator.
  static absl::StatusOr<se::ScopedDeviceAddress<uint8_t>> Allocate(
      PjRtClient& client, gpu::MemorySpaceColor memory_space) {
    auto* raw_client = absl::down_cast<CommonPjRtClient*>(&client)
                           ->raw_client()
                           ->down_cast<PjRtStreamExecutorRawClient>();
    return raw_client->allocator()->Allocate(
        /*device_ordinal=*/0, uint64_t{1} << 20, /*retry_on_failure=*/false,
        static_cast<int>(memory_space));
  }

  std::vector<FreedMemory> freed() {
    absl::MutexLock lock(mu_);
    return freed_;
  }

 private:
  absl::Mutex mu_;
  std::vector<FreedMemory> freed_ ABSL_GUARDED_BY(mu_);
};

// The "platform" allocator runs the sub-allocator free visitors when a
// collective memory buffer is freed (GetStreamExecutorGpuClient appends
// gpu::ReleaseSymmetricMemory to them). Default memory buffers do not run them.
TEST_F(FreeVisitorTest, PlatformAllocatorRunsFreeVisitorsForCollectiveMemory) {
  GpuAllocatorConfig allocator_config;
  allocator_config.kind = GpuAllocatorConfig::Kind::kPlatform;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       CreateClient(std::move(allocator_config)));

  ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> default_memory,
                       Allocate(*client, gpu::MemorySpaceColor::kDefault));
  ASSERT_OK(default_memory.Free());
  EXPECT_THAT(freed(), IsEmpty());

  ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> collective_memory,
                       Allocate(*client, gpu::MemorySpaceColor::kCollective));
  void* collective_ptr = collective_memory->opaque();
  ASSERT_OK(collective_memory.Free());
  EXPECT_THAT(freed(),
              ElementsAre(AllOf(Field(&FreedMemory::ptr, collective_ptr),
                                Field(&FreedMemory::device_ordinal, 0))));
}

// Without preallocation there is no shared spatially partitioned pool, so a
// separate collective BFC allocator is created. It returns its regions to the
// device through the sub-allocator, which runs the free visitors.
TEST_F(FreeVisitorTest, CollectiveBfcAllocatorRunsFreeVisitors) {
  GpuAllocatorConfig allocator_config;
  allocator_config.kind = GpuAllocatorConfig::Kind::kBFC;
  allocator_config.memory_fraction = 0.05;
  allocator_config.preallocate = false;
  allocator_config.collective_memory_size = 64 << 20;
  uintptr_t collective_address = 0;
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                         CreateClient(std::move(allocator_config)));
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> collective,
                         Allocate(*client, gpu::MemorySpaceColor::kCollective));
    collective_address = reinterpret_cast<uintptr_t>(collective->opaque());
  }
  EXPECT_THAT(freed(), Contains(Truly([&](const FreedMemory& m) {
                uintptr_t base = reinterpret_cast<uintptr_t>(m.ptr);
                return base <= collective_address &&
                       collective_address < base + m.num_bytes;
              })));
}

// With a preallocated, spatially partitioned BFC allocator, one shared arena
// serves collective memory from its lower end and default memory from its
// upper end. Anchoring collective memory at the base keeps its offsets
// identical across ranks even if the top of the arena were ever to move.
TEST(StreamExecutorGpuClientTest, SharedPoolAnchorsCollectiveMemoryAtLowerEnd) {
  const DebugOptions debug_options = GetDebugOptionsFromFlags();
  if (!debug_options.xla_gpu_enable_allocator_spatial_partitioning()) {
    GTEST_SKIP() << "Requires xla_gpu_enable_allocator_spatial_partitioning.";
  }
  if (debug_options.xla_gpu_command_buffer_update_mode() !=
      DebugOptions::ALWAYS_UPDATE) {
    GTEST_SKIP() << "xla_gpu_command_buffer_update_mode overrides the "
                    "allocator kind to kVmm.";
  }

  GpuClientOptions options;
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kBFC;
  options.allocator_config.preallocate = true;
  // The layout does not depend on the arena size; keep preallocation small.
  options.allocator_config.memory_fraction = 0.05;
  options.allowed_devices = {0};
  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));

  auto* raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                         ->raw_client()
                         ->down_cast<PjRtStreamExecutorRawClient>();
  se::DeviceAddressAllocator* allocator = raw_client->allocator();
  ASSERT_NE(allocator, nullptr);

  constexpr int kDefault = static_cast<int>(gpu::MemorySpaceColor::kDefault);
  constexpr int kCollective =
      static_cast<int>(gpu::MemorySpaceColor::kCollective);
  constexpr uint64_t kBytes = uint64_t{1} << 20;
  auto address = [](const se::ScopedDeviceAddress<uint8_t>& memory) {
    return reinterpret_cast<uintptr_t>(memory->opaque());
  };

  ASSERT_OK_AND_ASSIGN(
      se::ScopedDeviceAddress<uint8_t> collective0,
      allocator->Allocate(/*device_ordinal=*/0, 8 * kBytes,
                          /*retry_on_failure=*/false, kCollective));
  ASSERT_OK_AND_ASSIGN(
      se::ScopedDeviceAddress<uint8_t> collective1,
      allocator->Allocate(/*device_ordinal=*/0, kBytes,
                          /*retry_on_failure=*/false, kCollective));
  ASSERT_OK_AND_ASSIGN(
      se::ScopedDeviceAddress<uint8_t> default0,
      allocator->Allocate(/*device_ordinal=*/0, kBytes,
                          /*retry_on_failure=*/false, kDefault));
  ASSERT_OK_AND_ASSIGN(
      se::ScopedDeviceAddress<uint8_t> default1,
      allocator->Allocate(/*device_ordinal=*/0, kBytes,
                          /*retry_on_failure=*/false, kDefault));

  // Collective memory grows upward from the arena base ...
  EXPECT_LT(address(collective0), address(collective1));
  // ... default memory grows downward from the arena top ...
  EXPECT_GT(address(default0), address(default1));
  // ... and every collective buffer sits below every default buffer.
  EXPECT_LT(address(collective1), address(default1));

  // Collective hole reuse keeps exact splitting after the direction swap.
  // The live collective1 allocation keeps collective0's hole out of the gap.
  const uintptr_t collective_hole = address(collective0);
  ASSERT_OK(collective0.Free());
  ASSERT_OK_AND_ASSIGN(
      se::ScopedDeviceAddress<uint8_t> collective_reuse,
      allocator->Allocate(/*device_ordinal=*/0, 6 * kBytes,
                          /*retry_on_failure=*/false, kCollective));
  EXPECT_EQ(address(collective_reuse), collective_hole);
  ASSERT_OK_AND_ASSIGN(
      tsl::Allocator * bfc,
      absl::down_cast<se::MultiDeviceAdapter*>(allocator)->GetAllocator(0));
  EXPECT_EQ(bfc->AllocatedSize(collective_reuse->opaque()), 6 * kBytes);

  // Equal-size default holes prefer the high address, leaving the hole next
  // to the central boundary available to coalesce with a later boundary free.
  ASSERT_OK_AND_ASSIGN(
      se::ScopedDeviceAddress<uint8_t> default2,
      allocator->Allocate(/*device_ordinal=*/0, kBytes,
                          /*retry_on_failure=*/false, kDefault));
  ASSERT_OK_AND_ASSIGN(
      se::ScopedDeviceAddress<uint8_t> default3,
      allocator->Allocate(/*device_ordinal=*/0, kBytes,
                          /*retry_on_failure=*/false, kDefault));
  const uintptr_t default_hole = address(default0);
  const uintptr_t default_boundary = address(default3);
  ASSERT_OK(default0.Free());
  ASSERT_OK(default2.Free());
  ASSERT_OK_AND_ASSIGN(
      se::ScopedDeviceAddress<uint8_t> default_reuse,
      allocator->Allocate(/*device_ordinal=*/0, kBytes,
                          /*retry_on_failure=*/false, kDefault));
  EXPECT_EQ(address(default_reuse), default_hole);
  ASSERT_OK(default3.Free());
  ASSERT_OK_AND_ASSIGN(
      se::ScopedDeviceAddress<uint8_t> default_coalesced,
      allocator->Allocate(/*device_ordinal=*/0, 2 * kBytes,
                          /*retry_on_failure=*/false, kDefault));
  EXPECT_EQ(address(default_coalesced), default_boundary);
}

// Parses `flags` as XLA_FLAGS for the lifetime of the object and restores the
// original flag values on destruction. nullptr parses with XLA_FLAGS unset.
class ScopedXlaFlags {
 public:
  explicit ScopedXlaFlags(const char* flags) {
    if (const char* original = std::getenv("XLA_FLAGS")) {
      original_flags_ = original;
    }
    Apply(flags);
  }
  ~ScopedXlaFlags() {
    Apply(original_flags_ ? original_flags_->c_str() : nullptr);
  }

  ScopedXlaFlags(const ScopedXlaFlags&) = delete;
  ScopedXlaFlags& operator=(const ScopedXlaFlags&) = delete;

 private:
  static void Apply(const char* flags) {
    int* pargc;
    std::vector<char*>* pargv;
    ResetFlagsFromEnvForTesting("XLA_FLAGS", &pargc, &pargv);
    if (flags != nullptr) {
      tsl::setenv("XLA_FLAGS", flags, 1);
    } else {
      tsl::unsetenv("XLA_FLAGS");
    }
    ResetFlagValues();
    ParseDebugOptionFlagsFromEnv(/*reset_envvar=*/true);
  }

  std::optional<std::string> original_flags_;
};

TEST(ScopedXlaFlagsTest, RestoresNestedFlags) {
  ScopedXlaFlags outer("--xla_gpu_memory_fraction_policy=0.85");
  {
    ScopedXlaFlags inner("--xla_gpu_memory_fraction_policy=0.5+");
    EXPECT_EQ(GetDebugOptionsFromFlags().xla_gpu_memory_fraction_policy(),
              "0.5+");
  }
  EXPECT_STREQ(std::getenv("XLA_FLAGS"),
               "--xla_gpu_memory_fraction_policy=0.85");
  EXPECT_EQ(GetDebugOptionsFromFlags().xla_gpu_memory_fraction_policy(),
            "0.85");
}

TEST(ScopedXlaFlagsTest, RestoresUnsetAndEmptyFlags) {
  for (const char* original : {static_cast<const char*>(nullptr), ""}) {
    ScopedXlaFlags outer(original);
    {
      ScopedXlaFlags inner("--xla_gpu_memory_fraction_policy=0.5+");
      EXPECT_EQ(GetDebugOptionsFromFlags().xla_gpu_memory_fraction_policy(),
                "0.5+");
    }
    EXPECT_STREQ(std::getenv("XLA_FLAGS"), original);
    EXPECT_TRUE(
        GetDebugOptionsFromFlags().xla_gpu_memory_fraction_policy().empty());
  }
}

TEST(StreamExecutorGpuClientTest, VmmAllocatorIsRejectedInNonOpenSource) {
  if (tsl::kIsOpenSource) {
    GTEST_SKIP() << "The VMM allocator is in an experimental mode.";
  }
  ScopedXlaFlags flags("--xla_gpu_command_buffer_update_mode=ALWAYS_UPDATE");

  GpuClientOptions options;
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kVmm;
  options.allowed_devices = {0};
  EXPECT_THAT(GetStreamExecutorGpuClient(options),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("The VMM allocator is in an experimental "
                                 "mode.")));
}

TEST(StreamExecutorGpuClientTest,
     CommandBufferUpdateModeOverrideToVmmIsRejectedInNonOpenSource) {
  if (tsl::kIsOpenSource) {
    GTEST_SKIP() << "The VMM allocator is in an experimental mode.";
  }
  ScopedXlaFlags flags("--xla_gpu_command_buffer_update_mode=SKIP_TEMP");

  GpuClientOptions options;
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kBFC;
  options.allowed_devices = {0};
  EXPECT_THAT(GetStreamExecutorGpuClient(options),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("The VMM allocator is in an experimental "
                                 "mode.")));
}

// Choose a representable fraction whose byte conversion does not undershoot
// the requested cap. This avoids losing a granule to division/multiplication
// round-off while leaving the allocator's strict downward rounding unchanged.
double MemoryFractionForBytes(int64_t bytes, int64_t total_memory) {
  double fraction = static_cast<double>(bytes) / total_memory;
  while (static_cast<int64_t>(total_memory * fraction) < bytes) {
    fraction = std::nextafter(fraction, 1.0);
  }
  return fraction;
}

TEST(MemoryFractionForBytesTest, PreservesAlignedCapAtRoundOffBoundary) {
  constexpr int64_t kTotal = int64_t{66199} << 20;
  constexpr int64_t kCap = 16 << 20;
  const double fraction = MemoryFractionForBytes(kCap, kTotal);
  EXPECT_EQ(static_cast<int64_t>(kTotal * fraction), kCap);
}

bool SharedSpatialPoolIsDefault(const DebugOptions& debug_options) {
  return debug_options.xla_gpu_enable_allocator_spatial_partitioning() &&
         debug_options.xla_gpu_command_buffer_update_mode() ==
             DebugOptions::ALWAYS_UPDATE;
}

#if GOOGLE_CUDA
TEST(StreamExecutorGpuClientTest, CrossMappingReceiveNotifiesFailure) {
  ScopedXlaFlags flags("--xla_gpu_enable_allocator_spatial_partitioning=true");
  ASSERT_OK_AND_ASSIGN(auto* platform, PlatformUtil::GetDefaultPlatform());
  ASSERT_OK_AND_ASSIGN(auto* executor, platform->ExecutorForDevice(0));
  ASSERT_OK_AND_ASSIGN(auto reservation, executor->CreateMemoryReservation(1));
  const int64_t initial_bytes =
      RoundUpTo<int64_t>(8 << 20, reservation->granularity());
  const int64_t cap_bytes = 2 * initial_bytes;
  reservation.reset();
  int64_t free_memory = 0;
  int64_t total_memory = 0;
  ASSERT_TRUE(executor->DeviceMemoryUsage(&free_memory, &total_memory));

  GpuClientOptions options = GetTestGpuClientOptions(1);
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kBFC;
  options.allocator_config.gpu_system_memory_size = initial_bytes;
  const double cap = MemoryFractionForBytes(cap_bytes, total_memory);
  options.allocator_config.memory_fraction_policy =
      FlexMemFraction{cap / 2, cap};
  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));

  struct ReceiveResult {
    absl::Notification notified;
    absl::Status status;
  };
  auto result = std::make_shared<ReceiveResult>();
  // The nonempty buffer consumes the entire cap, so it must span the initial
  // mapping and its extension. Rejection happens before fabric export and
  // needs only one GPU. The whole batch must fail, including its empty buffer.
  ASSERT_OK_AND_ASSIGN(
      auto buffers, client->MakeCrossHostReceiveBuffers(
                        {ShapeUtil::MakeShape(U8, {0}),
                         ShapeUtil::MakeShape(U8, {cap_bytes})},
                        client->addressable_devices()[0],
                        [result](absl::StatusOr<PjRtCrossHostRecvState> state) {
                          result->status = state.status();
                          result->notified.Notify();
                        }));
  ASSERT_EQ(buffers.size(), 2);
  ASSERT_TRUE(
      result->notified.WaitForNotificationWithTimeout(absl::Seconds(10)))
      << "Receive failed without notifying descriptor consumers";
  EXPECT_THAT(result->status,
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("spanning physical allocations")));
  for (const auto& buffer : buffers) {
    EXPECT_THAT(buffer->GetReadyFuture().Await(),
                StatusIs(absl::StatusCode::kUnimplemented,
                         HasSubstr("spanning physical allocations")));
  }
}
#endif  // GOOGLE_CUDA

TEST(StreamExecutorGpuClientTest,
     MemoryFractionOverrideSizesSeparateCollectivePool) {
  ASSERT_OK_AND_ASSIGN(auto* platform, PlatformUtil::GetDefaultPlatform());
  ASSERT_OK_AND_ASSIGN(auto* executor, platform->ExecutorForDevice(0));
  int64_t free_memory = 0;
  int64_t total_memory = 0;
  ASSERT_TRUE(executor->DeviceMemoryUsage(&free_memory, &total_memory));
  // Leave a small collective budget so testing its boundary needs little GPU
  // memory, even if the override is accidentally ignored.
  constexpr double kFraction = 0.9999;
  constexpr int64_t kGranularity = 2 << 20;
  const int64_t collective_limit = RoundUpTo<int64_t>(
      static_cast<int64_t>(total_memory * (1.0 - kFraction)), kGranularity);
  constexpr int kCollective =
      static_cast<int>(gpu::MemorySpaceColor::kCollective);
  // Both configurations create separate pools: no preallocation, or no
  // spatial partitioning. Explicit collective sizes must still take priority.
  for (bool preallocate : {false, true}) {
    ScopedXlaFlags flags(
        preallocate ? "--xla_gpu_memory_fraction_policy=0.9999 "
                      "--xla_gpu_enable_allocator_spatial_partitioning=false "
                      "--xla_gpu_command_buffer_update_mode=ALWAYS_UPDATE"
                    : "--xla_gpu_memory_fraction_policy=0.9999 "
                      "--xla_gpu_enable_allocator_spatial_partitioning=true "
                      "--xla_gpu_command_buffer_update_mode=ALWAYS_UPDATE");
    for (bool explicit_collective_size : {false, true}) {
      SCOPED_TRACE(preallocate);
      SCOPED_TRACE(explicit_collective_size);
      GpuClientOptions options = GetTestGpuClientOptions(1);
      options.allocator_config.kind = GpuAllocatorConfig::Kind::kBFC;
      options.allocator_config.preallocate = preallocate;
      options.allocator_config.memory_fraction_policy = FixedMemFraction{0.75};
      // Keep the default pool small; only the collective limit is under test.
      options.allocator_config.gpu_system_memory_size = 8 << 20;
      if (explicit_collective_size) {
        options.allocator_config.collective_memory_size =
            collective_limit + (8 << 20);
      }
      ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
      auto* raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                             ->raw_client()
                             ->down_cast<PjRtStreamExecutorRawClient>();
      auto* allocator = raw_client->allocator();
      auto over_fraction_limit =
          allocator->Allocate(0, collective_limit + kGranularity,
                              /*retry_on_failure=*/false, kCollective);
      EXPECT_EQ(over_fraction_limit.ok(), explicit_collective_size)
          << over_fraction_limit.status();
    }
  }
}

TEST(StreamExecutorGpuClientTest, SharedPoolGrowthRequiresOptIn) {
  const DebugOptions debug_options = GetDebugOptionsFromFlags();
  if (!debug_options.xla_gpu_enable_allocator_spatial_partitioning() ||
      debug_options.xla_gpu_command_buffer_update_mode() !=
          DebugOptions::ALWAYS_UPDATE) {
    GTEST_SKIP() << "Requires the shared spatial BFC pool.";
  }
  constexpr int kDefault = static_cast<int>(gpu::MemorySpaceColor::kDefault);
  constexpr int kCollective =
      static_cast<int>(gpu::MemorySpaceColor::kCollective);
  constexpr int64_t kInitialBytes = 8 << 20;
  for (bool enable_growth : {false, true}) {
    SCOPED_TRACE(enable_growth);
    GpuClientOptions options;
    options.allocator_config.kind = GpuAllocatorConfig::Kind::kBFC;
    options.allocator_config.gpu_system_memory_size = kInitialBytes;
    options.allowed_devices = {0};
    if (enable_growth) {
      ASSERT_OK_AND_ASSIGN(options.allocator_config.memory_fraction_policy,
                           ParseMemFraction("0.75+"));
    }
    ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
    auto* raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                           ->raw_client()
                           ->down_cast<PjRtStreamExecutorRawClient>();
    auto* allocator = raw_client->allocator();
    ASSERT_OK_AND_ASSIGN(
        auto collective,
        allocator->Allocate(0, kInitialBytes,
                            /*retry_on_failure=*/false, kCollective));
    // The initial shared region is full. Only an explicitly growable policy
    // extends for ordinary memory; the default fixed pool reports OOM.
    auto ordinary = allocator->Allocate(0, 4 << 20,
                                        /*retry_on_failure=*/false, kDefault);
    EXPECT_EQ(ordinary.ok(), enable_growth) << ordinary.status();
    EXPECT_FALSE(
        allocator->Allocate(0, 2 << 20, /*retry_on_failure=*/false, kCollective)
            .ok());
  }
}

TEST(StreamExecutorGpuClientTest, SharedPoolGrowthDisabledByXlaFlag) {
  ScopedXlaFlags flags("--xla_gpu_memory_fraction_policy=0.75");
  const DebugOptions debug_options = GetDebugOptionsFromFlags();
  ASSERT_EQ(debug_options.xla_gpu_memory_fraction_policy(), "0.75");
  if (!SharedSpatialPoolIsDefault(debug_options)) {
    GTEST_SKIP() << "Requires the shared spatial BFC pool.";
  }
  constexpr int kDefault = static_cast<int>(gpu::MemorySpaceColor::kDefault);
  constexpr int kCollective =
      static_cast<int>(gpu::MemorySpaceColor::kCollective);
  constexpr int64_t kInitialBytes = 8 << 20;
  GpuClientOptions options;
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kBFC;
  options.allocator_config.gpu_system_memory_size = kInitialBytes;
  options.allowed_devices = {0};
  // The client config enables growth; the bare-fraction flag must disable it.
  options.allocator_config.memory_fraction_policy = FlexMemFraction{};
  ASSERT_TRUE(std::holds_alternative<FlexMemFraction>(
      options.allocator_config.GetMemoryFraction()));
  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
  auto* raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                         ->raw_client()
                         ->down_cast<PjRtStreamExecutorRawClient>();
  auto* allocator = raw_client->allocator();
  ASSERT_OK_AND_ASSIGN(
      auto collective,
      allocator->Allocate(0, kInitialBytes,
                          /*retry_on_failure=*/false, kCollective));
  EXPECT_FALSE(
      allocator->Allocate(0, 4 << 20, /*retry_on_failure=*/false, kDefault)
          .ok());
}

TEST(StreamExecutorGpuClientTest,
     SharedPoolGrowthCapRejectsOversizedInitialAllocation) {
  if (!SharedSpatialPoolIsDefault(GetDebugOptionsFromFlags())) {
    GTEST_SKIP() << "Requires the shared spatial BFC pool.";
  }
  GpuClientOptions options;
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kBFC;
  options.allocator_config.gpu_system_memory_size = 8 << 20;
  // A cap far below 8 MiB on any device, so the initial allocation cannot fit.
  options.allocator_config.memory_fraction_policy = FlexMemFraction{1e-7, 1e-6};
  options.allowed_devices = {0};
  EXPECT_THAT(
      GetStreamExecutorGpuClient(options),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("growth cap")));
}

TEST(StreamExecutorGpuClientTest, SharedPoolGrowthCapLimitsExtension) {
  if (!SharedSpatialPoolIsDefault(GetDebugOptionsFromFlags())) {
    GTEST_SKIP() << "Requires the shared spatial BFC pool.";
  }
  ASSERT_OK_AND_ASSIGN(auto* platform, PlatformUtil::GetDefaultPlatform());
  ASSERT_OK_AND_ASSIGN(auto* executor, platform->ExecutorForDevice(0));
  int64_t free_memory = 0;
  int64_t total_memory = 0;
  ASSERT_TRUE(executor->DeviceMemoryUsage(&free_memory, &total_memory));

  constexpr int kDefault = static_cast<int>(gpu::MemorySpaceColor::kDefault);
  constexpr int kCollective =
      static_cast<int>(gpu::MemorySpaceColor::kCollective);
  constexpr int64_t kInitialBytes = 8 << 20;
  constexpr int64_t kCapBytes = 64 << 20;
  GpuClientOptions options;
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kBFC;
  options.allocator_config.gpu_system_memory_size = kInitialBytes;
  const double cap = MemoryFractionForBytes(kCapBytes, total_memory);
  options.allocator_config.memory_fraction_policy =
      FlexMemFraction{cap / 2, cap};
  options.allowed_devices = {0};
  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
  auto* raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                         ->raw_client()
                         ->down_cast<PjRtStreamExecutorRawClient>();
  auto* allocator = raw_client->allocator();
  ASSERT_OK_AND_ASSIGN(
      auto collective,
      allocator->Allocate(0, kInitialBytes,
                          /*retry_on_failure=*/false, kCollective));
  // Growth below the cap still works.
  ASSERT_OK_AND_ASSIGN(
      auto ordinary,
      allocator->Allocate(0, 4 << 20, /*retry_on_failure=*/false, kDefault));
  // A request that would need to grow past the cap is refused.
  EXPECT_FALSE(
      allocator
          ->Allocate(0, 2 * kCapBytes, /*retry_on_failure=*/false, kDefault)
          .ok());
}

// Without preallocation there is no shared partitioned pool: default memory
// comes from a growable BFC allocator that only serves its lower end, and
// collective memory comes from a separate allocator. Both must keep working.
TEST(StreamExecutorGpuClientTest, GrowableBfcServesBothMemorySpaces) {
  if (GetDebugOptionsFromFlags().xla_gpu_command_buffer_update_mode() !=
      DebugOptions::ALWAYS_UPDATE) {
    GTEST_SKIP() << "xla_gpu_command_buffer_update_mode overrides the "
                    "allocator kind to kVmm.";
  }

  GpuClientOptions options;
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kBFC;
  options.allocator_config.preallocate = false;
  options.allowed_devices = {0};
  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));

  auto* raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                         ->raw_client()
                         ->down_cast<PjRtStreamExecutorRawClient>();
  se::DeviceAddressAllocator* allocator = raw_client->allocator();
  ASSERT_NE(allocator, nullptr);

  constexpr int kDefault = static_cast<int>(gpu::MemorySpaceColor::kDefault);
  constexpr int kCollective =
      static_cast<int>(gpu::MemorySpaceColor::kCollective);
  constexpr uint64_t kBytes = uint64_t{1} << 20;

  ASSERT_OK_AND_ASSIGN(
      se::ScopedDeviceAddress<uint8_t> default_memory,
      allocator->Allocate(/*device_ordinal=*/0, kBytes,
                          /*retry_on_failure=*/false, kDefault));
  EXPECT_NE(default_memory->opaque(), nullptr);
  ASSERT_OK_AND_ASSIGN(
      se::ScopedDeviceAddress<uint8_t> collective_memory,
      allocator->Allocate(/*device_ordinal=*/0, kBytes,
                          /*retry_on_failure=*/false, kCollective));
  EXPECT_NE(collective_memory->opaque(), nullptr);
}

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM
class VmmTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ::testing::Test::SetUp();

#if GOOGLE_CUDA
    auto platform_or = xla::PlatformUtil::GetPlatform("CUDA");
    if (!platform_or.ok()) {
      GTEST_SKIP() << "CUDA platform not available.";
    }
    auto* platform = platform_or.value();

    auto executor_or = platform->ExecutorForDevice(0);
    if (!executor_or.ok()) {
      GTEST_SKIP() << "No CUDA device available.";
    }
    auto* executor = executor_or.value();

    const auto& dev_desc = executor->GetDeviceDescription();
    if (!dev_desc.cuda_compute_capability().IsAtLeastHopper()) {
      GTEST_SKIP() << "This test requires at least a Hopper GPU (SM 9.0).";
    }
#elif TENSORFLOW_USE_ROCM
    auto platform_or = xla::PlatformUtil::GetPlatform("ROCM");
    if (!platform_or.ok()) {
      GTEST_SKIP() << "ROCM platform not available.";
    }
    auto* platform = platform_or.value();

    auto executor_or = platform->ExecutorForDevice(0);
    if (!executor_or.ok()) {
      GTEST_SKIP() << "No ROCm device available.";
    }
#endif
  }

 private:
  // The VMM allocator is disabled outside of open source builds; allow it so
  // these tests keep covering it there.
  ScopedAllowVmmAllocatorForTesting allow_vmm_allocator_;
};

TEST_F(VmmTest, VmmAllocatorCanBeSet) {
  GpuClientOptions options;
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kVmm;
  options.allowed_devices = {0};

  TF_ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));

  auto raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                        ->raw_client()
                        ->down_cast<PjRtStreamExecutorRawClient>();
#if GOOGLE_CUDA
  EXPECT_NE(dynamic_cast<se::gpu::CudaDeviceAddressVmmAllocator*>(
                raw_client->allocator()),
            nullptr);
#elif TENSORFLOW_USE_ROCM
  EXPECT_NE(dynamic_cast<se::gpu::RocmDeviceAddressVmmAllocator*>(
                raw_client->allocator()),
            nullptr);
#endif
  // The pinned host allocator keeps this true; otherwise every execution would
  // block the host until the GPU is done.
  EXPECT_TRUE(raw_client->allocator()->AllowsAsynchronousDeallocation());
}

TEST_F(VmmTest, VmmAllocatorE2ETest) {
  GpuClientOptions options;
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kVmm;
  options.allowed_devices = {0};

  TF_ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));

  static constexpr char kAddProgram[] = R"(
HloModule Add, entry_computation_layout={(f32[], f32[])->f32[]}
ENTRY main (a: f32[], b: f32[]) -> f32[] {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add = f32[] add(a, b)
})";

  TF_ASSERT_OK_AND_ASSIGN(auto executable,
                          CompileExecutable(kAddProgram, *client));

  TF_ASSERT_OK_AND_ASSIGN(
      auto* memory_space,
      client->addressable_devices()[0]->default_memory_space());
  Literal literal_a = LiteralUtil::CreateR0<float>(1.0f);
  Literal literal_b = LiteralUtil::CreateR0<float>(2.0f);
  TF_ASSERT_OK_AND_ASSIGN(
      auto a, client->BufferFromHostLiteral(literal_a, memory_space));
  TF_ASSERT_OK_AND_ASSIGN(
      auto b, client->BufferFromHostLiteral(literal_b, memory_space));

  TF_ASSERT_OK_AND_ASSIGN(
      auto results, executable->Execute({{a.get(), b.get()}}, /*options=*/{}));
  ASSERT_EQ(results.size(), 1);
  ASSERT_EQ(results[0].size(), 1);

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> literal,
                          results[0][0]->ToLiteral().Await());
  EXPECT_EQ(literal->Get<float>({}), 3.0f);
}

TEST_F(VmmTest, PinnedHostBufferIsHostAccessible) {
  GpuClientOptions options;
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kVmm;
  options.allowed_devices = {0};

  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_memory_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));

  std::vector<float> data{12.0, 34.0, 56.0, 78.0};
  Shape shape = ShapeUtil::MakeShapeWithType<float>({4});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, pinned_memory_space,
          /*device_layout=*/nullptr));
  ASSERT_OK(buffer->GetReadyFuture().Await());
  ASSERT_TRUE(buffer->IsOnCpu());

  // A pinned_host buffer served from device VMM memory has no CPU mapping, so
  // a regression faults here instead of failing the expectations.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer::ExternalReference> ref,
                       buffer->AcquireExternalReference());
  const float* host_ptr =
      reinterpret_cast<const float*>(ref->OpaqueDeviceMemoryDataPointer());
  EXPECT_THAT(host_ptr[0], FloatEq(12.0));
  EXPECT_THAT(host_ptr[3], FloatEq(78.0));
}

TEST_F(VmmTest, ExecutePinnedHostOutputIsHostAccessible) {
  GpuClientOptions options;
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kVmm;
  options.allowed_devices = {0};

  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
  ASSERT_OK_AND_ASSIGN(auto input, CreateDeviceBufferForTest(client.get()));
  ASSERT_OK_AND_ASSIGN(auto executable,
                       CompileExecutable(kD2HProgram, *client));

  // Outputs are dropped between runs, so later runs may reuse host memory.
  for (int run = 0; run < 3; ++run) {
    ASSERT_OK_AND_ASSIGN(
        auto result, executable->Execute({{input.get()}}, ExecuteOptions()));
    ASSERT_EQ(result[0].size(), 1);
    PjRtBuffer* output = result[0][0].get();
    ASSERT_EQ(output->memory_space()->kind(), "pinned_host");
    ASSERT_TRUE(output->IsOnCpu());
    ASSERT_OK(output->GetReadyFuture().Await());
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer::ExternalReference> ref,
                         output->AcquireExternalReference());
    const int32_t* host_ptr =
        reinterpret_cast<const int32_t*>(ref->OpaqueDeviceMemoryDataPointer());
    EXPECT_THAT(absl::MakeConstSpan(host_ptr, 4), ElementsAre(1, 2, 3, 4))
        << "run " << run;
  }
}

GpuClientOptions VmmClientOptions() {
  GpuClientOptions options;
  options.allowed_devices = {0};
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kVmm;
  return options;
}

CompileOptions SkipTempCommandBufferOptions() {
  CompileOptions options;
  auto* debug_options =
      options.executable_build_options.mutable_debug_options();
  debug_options->set_xla_gpu_command_buffer_update_mode(
      DebugOptions::SKIP_TEMP);
  debug_options->set_xla_gpu_graph_min_graph_size(1);
  debug_options->add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
  debug_options->add_xla_gpu_enable_command_buffer(DebugOptions::CUBLAS);
  debug_options->add_xla_gpu_enable_command_buffer(DebugOptions::CUBLASLT);
  debug_options->set_xla_gpu_gemm_rewrite_size_threshold(0);
  debug_options->set_xla_gpu_enable_triton_gemm(false);
  return options;
}

CompileOptions SkipProfiledCommandBufferOptions() {
  CompileOptions options = SkipTempCommandBufferOptions();
  options.executable_build_options.mutable_debug_options()
      ->set_xla_gpu_command_buffer_update_mode(DebugOptions::SKIP_PROFILED);
  return options;
}

Literal DiagonalMatrix(float diagonal) {
  return LiteralUtil::CreateR2<float>({{diagonal, 0, 0, 0},
                                       {0, diagonal, 0, 0},
                                       {0, 0, diagonal, 0},
                                       {0, 0, 0, diagonal}});
}

void RunTwoGemmCommandBuffer(PjRtClient& client) {
  static constexpr char kHlo[] = R"(
    HloModule skip_temp_command_buffer_test
    ENTRY main {
      lhs = f32[4,4] parameter(0)
      rhs0 = f32[4,4] parameter(1)
      rhs1 = f32[4,4] parameter(2)
      temp = f32[4,4] dot(lhs, rhs0),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ROOT output = f32[4,4] dot(temp, rhs1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    })";

  ASSERT_OK_AND_ASSIGN(
      auto executable,
      CompileExecutable(kHlo, client, SkipTempCommandBufferOptions()));
  ASSERT_OK_AND_ASSIGN(auto* memory_space,
                       client.addressable_devices()[0]->default_memory_space());

  const Literal rhs0 = DiagonalMatrix(2.0f);
  const Literal rhs1 = DiagonalMatrix(3.0f);
  for (int run = 0; run < 3; ++run) {
    float scale = static_cast<float>(run + 1);
    Literal lhs = DiagonalMatrix(scale);
    ASSERT_OK_AND_ASSIGN(auto lhs_buffer,
                         client.BufferFromHostLiteral(lhs, memory_space));
    ASSERT_OK_AND_ASSIGN(auto rhs0_buffer,
                         client.BufferFromHostLiteral(rhs0, memory_space));
    ASSERT_OK_AND_ASSIGN(auto rhs1_buffer,
                         client.BufferFromHostLiteral(rhs1, memory_space));

    auto result = executable->Execute(
        {{lhs_buffer.get(), rhs0_buffer.get(), rhs1_buffer.get()}}, {});
    ASSERT_OK_AND_ASSIGN(auto result_literal, ExtractSingleResult(result));
    EXPECT_TRUE(LiteralTestUtil::Near(DiagonalMatrix(6.0f * scale),
                                      *result_literal, ErrorSpec{1e-5}))
        << "Mismatch on run " << run;
  }
}

// Runs a two-GEMM command buffer in SKIP_PROFILED mode across enough
// executions to cover the profiling phase (3 executions), the
// profile transition, and several remapped executions. Input buffers are
// created once and reused so parameter addresses stay stable and get selected
// for VA remapping; the output buffer is freed after each execution so its
// physical allocation is reused across executions.
void RunTwoGemmCommandBufferProfiled(PjRtClient& client) {
  static constexpr char kHlo[] = R"(
    HloModule skip_profiled_command_buffer_test
    ENTRY main {
      lhs = f32[4,4] parameter(0)
      rhs0 = f32[4,4] parameter(1)
      rhs1 = f32[4,4] parameter(2)
      temp = f32[4,4] dot(lhs, rhs0),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ROOT output = f32[4,4] dot(temp, rhs1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    })";

  ASSERT_OK_AND_ASSIGN(
      auto executable,
      CompileExecutable(kHlo, client, SkipProfiledCommandBufferOptions()));
  ASSERT_OK_AND_ASSIGN(auto* memory_space,
                       client.addressable_devices()[0]->default_memory_space());

  const Literal lhs = DiagonalMatrix(1.0f);
  const Literal rhs0 = DiagonalMatrix(2.0f);
  const Literal rhs1 = DiagonalMatrix(3.0f);
  ASSERT_OK_AND_ASSIGN(auto lhs_buffer,
                       client.BufferFromHostLiteral(lhs, memory_space));
  ASSERT_OK_AND_ASSIGN(auto rhs0_buffer,
                       client.BufferFromHostLiteral(rhs0, memory_space));
  ASSERT_OK_AND_ASSIGN(auto rhs1_buffer,
                       client.BufferFromHostLiteral(rhs1, memory_space));

  for (int run = 0; run < 6; ++run) {
    auto result = executable->Execute(
        {{lhs_buffer.get(), rhs0_buffer.get(), rhs1_buffer.get()}}, {});
    ASSERT_OK_AND_ASSIGN(auto result_literal, ExtractSingleResult(result));
    EXPECT_TRUE(LiteralTestUtil::Near(DiagonalMatrix(6.0f), *result_literal,
                                      ErrorSpec{1e-5}))
        << "Mismatch on run " << run;
  }
}

class ScopedBufferAllocatorVLog {
 public:
  ScopedBufferAllocatorVLog()
      : old_vlog_level_(
            absl::SetVLogLevel("gpu_executable_buffer_allocator", 3)),
        old_va_remap_vlog_level_(
            absl::SetVLogLevel("gpu_executable_va_remap_allocator", 3)) {}

  ~ScopedBufferAllocatorVLog() {
    absl::SetVLogLevel("gpu_executable_va_remap_allocator",
                       old_va_remap_vlog_level_);
    absl::SetVLogLevel("gpu_executable_buffer_allocator", old_vlog_level_);
  }

  ScopedBufferAllocatorVLog(const ScopedBufferAllocatorVLog&) = delete;
  ScopedBufferAllocatorVLog& operator=(const ScopedBufferAllocatorVLog&) =
      delete;

 private:
  int old_vlog_level_;
  int old_va_remap_vlog_level_;
};

TEST_F(VmmTest, CommandBufferSkipTempTwoGemmChain) {
  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(VmmClientOptions()));

  ScopedBufferAllocatorVLog vlog;
  absl::ScopedMockLog mock_log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(
      mock_log,
      Log(absl::LogSeverity::kInfo, ::testing::_,
          ::testing::HasSubstr(
              "reserved range for module skip_temp_command_buffer_test")))
      .Times(1);
  mock_log.StartCapturingLogs();
  RunTwoGemmCommandBuffer(*client);
  mock_log.StopCapturingLogs();
}

TEST_F(VmmTest, CommandBufferSkipTempFallsBackWithoutVmmAllocator) {
  GpuClientOptions options;
  options.allowed_devices = {0};
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kPlatform;
  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));

  ScopedBufferAllocatorVLog vlog;
  absl::ScopedMockLog mock_log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(
      mock_log,
      Log(absl::LogSeverity::kInfo, ::testing::_,
          ::testing::HasSubstr(
              "reserved range for module skip_temp_command_buffer_test")))
      .Times(0);
  mock_log.StartCapturingLogs();
  RunTwoGemmCommandBuffer(*client);
  mock_log.StopCapturingLogs();
}

TEST_F(VmmTest, CommandBufferSkipProfiledTwoGemmChain) {
  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(VmmClientOptions()));

  ScopedBufferAllocatorVLog vlog;
  absl::ScopedMockLog mock_log(absl::MockLogDefault::kIgnoreUnexpected);
  // The profile transition happens exactly once, combining the automatically
  // selected temp buffer with stable parameter buffers, after which the VA
  // reservation is created.
  EXPECT_CALL(mock_log, Log(absl::LogSeverity::kInfo, ::testing::_,
                            ::testing::HasSubstr("profile selected")))
      .Times(1);
  EXPECT_CALL(
      mock_log,
      Log(absl::LogSeverity::kInfo, ::testing::_,
          ::testing::HasSubstr(
              "reserved range for module skip_profiled_command_buffer_test")))
      .Times(1);
  // Output buffers handed to the caller must be allocator-owned addresses,
  // not per-execution reservation addresses, so releasing them never fails.
  EXPECT_CALL(mock_log, Log(absl::LogSeverity::kError, ::testing::_,
                            ::testing::HasSubstr("Buffer deallocation failed")))
      .Times(0);
  mock_log.StartCapturingLogs();
  RunTwoGemmCommandBufferProfiled(*client);
  mock_log.StopCapturingLogs();
}

TEST_F(VmmTest, CommandBufferSkipProfiledFallsBackWithoutVmmAllocator) {
  GpuClientOptions options;
  options.allowed_devices = {0};
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kPlatform;
  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));

  ScopedBufferAllocatorVLog vlog;
  absl::ScopedMockLog mock_log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(
      mock_log,
      Log(absl::LogSeverity::kInfo, ::testing::_,
          ::testing::HasSubstr(
              "reserved range for module skip_profiled_command_buffer_test")))
      .Times(0);
  mock_log.StartCapturingLogs();
  RunTwoGemmCommandBufferProfiled(*client);
  mock_log.StopCapturingLogs();
}

// Records the result address of each invocation so tests can assert stability.
std::vector<void*>& RecordedBufferAddresses() {
  static auto* addresses = new std::vector<void*>();
  return *addresses;
}

absl::Status RecordBufferAddressCustomCall(ffi::AnyBuffer,
                                           ffi::Result<ffi::AnyBuffer> result) {
  RecordedBufferAddresses().push_back(result->untyped_data());
  return absl::OkStatus();
}

XLA_FFI_DEFINE_HANDLER(
    kRecordBufferAddressCustomCall, RecordBufferAddressCustomCall,
    ffi::Ffi::Bind().Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>());

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "RecordBufferAddress", "CUDA",
                         kRecordBufferAddressCustomCall);

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "RecordBufferAddress", "ROCM",
                         kRecordBufferAddressCustomCall);

// s is placed in the collective memory space by the results_memory_spaces
// attribute alone. Run i yields 2*i*i.
constexpr char kAttrPlacedModule[] = R"(
  HloModule attr_placed_stable_buffer
  ENTRY e {
    p0 = f32[512,1024] parameter(0)
    t = f32[512,1024] multiply(p0, p0)
    s = f32[512,1024] custom-call(t), custom_call_target="RecordBufferAddress",
      api_version=API_VERSION_TYPED_FFI,
      output_to_operand_aliasing={{}: (0, {})},
      frontend_attributes={results_memory_spaces="{0:7}"}
    ROOT r = f32[512,1024] add(s, s)
  })";

TEST_F(VmmTest, CollectiveSpacePlacementKeepsAddressStableAcrossExecutions) {
  RecordedBufferAddresses().clear();
  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(VmmClientOptions()));
  // SKIP_TEMP command buffers are enabled but the custom call is not captured
  // so the recorder observes the address the runtime passes on every execution.
  CompileOptions opts;
  auto* dbg = opts.executable_build_options.mutable_debug_options();
  dbg->set_xla_gpu_command_buffer_update_mode(DebugOptions::SKIP_TEMP);
  dbg->set_xla_gpu_graph_min_graph_size(1);
  dbg->add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
  ASSERT_OK_AND_ASSIGN(auto executable,
                       CompileExecutable(kAttrPlacedModule, *client, opts));
  ASSERT_OK_AND_ASSIGN(
      auto* mem, client->addressable_devices()[0]->default_memory_space());
  // The first execution records the command buffer and the second replays it.
  constexpr int kIters = 2;
  for (int i = 1; i <= kIters; ++i) {
    float v = static_cast<float>(i);
    Literal input =
        LiteralUtil::CreateFullWithDescendingLayout<float>({512, 1024}, v);
    ASSERT_OK_AND_ASSIGN(auto in_buf,
                         client->BufferFromHostLiteral(input, mem));
    auto result = executable->Execute({{in_buf.get()}}, {});
    ASSERT_OK_AND_ASSIGN(auto result_lit, ExtractSingleResult(result));
    Literal expected = LiteralUtil::CreateFullWithDescendingLayout<float>(
        {512, 1024}, 2 * v * v);
    EXPECT_TRUE(LiteralTestUtil::Equal(expected, *result_lit))
        << "Mismatch on run " << i;
  }
  ASSERT_EQ(RecordedBufferAddresses().size(), kIters);
  for (int i = 1; i < kIters; ++i) {
    EXPECT_EQ(RecordedBufferAddresses()[i], RecordedBufferAddresses()[0])
        << "Address changed on run " << i + 1;
  }
}

// kTempBuffer has its own pool, so default allocations cannot take a freed
// temp slot.
TEST(StreamExecutorGpuClientTest, TempBufferColorUsesSeparatePool) {
  ScopedXlaFlags flags("--xla_gpu_temp_buffer_use_separate_color=true");
  GpuClientOptions options;
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kBFC;
  options.allocator_config.memory_fraction = 0.05;
  options.allowed_devices = {0};
  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
  auto* raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                         ->raw_client()
                         ->down_cast<PjRtStreamExecutorRawClient>();
  auto* allocator =
      dynamic_cast<se::MultiDeviceAdapter*>(raw_client->allocator());
  ASSERT_NE(allocator, nullptr);
  ASSERT_OK_AND_ASSIGN(tsl::Allocator * default_pool,
                       allocator->GetAllocator(/*device_ordinal=*/0));

  constexpr int kDefault = static_cast<int>(gpu::MemorySpaceColor::kDefault);
  constexpr int kTemp = static_cast<int>(gpu::MemorySpaceColor::kTempBuffer);
  constexpr uint64_t kBytes = uint64_t{1} << 20;
  std::optional<tsl::AllocatorStats> stats = default_pool->GetStats();
  ASSERT_TRUE(stats.has_value());
  const int64_t default_bytes_in_use = stats->bytes_in_use;

  ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> temp,
                       allocator->Allocate(/*device_ordinal=*/0, kBytes,
                                           /*retry_on_failure=*/false, kTemp));
  EXPECT_EQ(default_pool->GetStats()->bytes_in_use, default_bytes_in_use);
  void* const temp_address = temp->opaque();
  ASSERT_OK(temp.Free());

  ASSERT_OK_AND_ASSIGN(
      se::ScopedDeviceAddress<uint8_t> other,
      allocator->Allocate(/*device_ordinal=*/0, kBytes,
                          /*retry_on_failure=*/false, kDefault));
  ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> temp_again,
                       allocator->Allocate(/*device_ordinal=*/0, kBytes,
                                           /*retry_on_failure=*/false, kTemp));
  EXPECT_EQ(temp_again->opaque(), temp_address);
#if TENSORFLOW_USE_ROCM
  EXPECT_THAT(allocator->Allocate(/*device_ordinal=*/0, uint64_t{1} << 50,
                                  /*retry_on_failure=*/false, kTemp),
              StatusIs(absl::StatusCode::kResourceExhausted,
                       HasSubstr("GPU_tempbuffer_0_bfc")));
#endif
}

#if TENSORFLOW_USE_ROCM
// Like the default pool, the temp pool reports the device memory it allocates
// and frees to the allocator config's sub-allocator visitors.
TEST(StreamExecutorGpuClientTest, TempBufferPoolCallsSubAllocatorVisitors) {
  ScopedXlaFlags flags("--xla_gpu_temp_buffer_use_separate_color=true");
  absl::Mutex mu;
  std::vector<se::DeviceAddressBase> allocated;
  std::vector<void*> freed;
  GpuClientOptions options;
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kBFC;
  options.allocator_config.memory_fraction = 0.05;
  options.allocator_config.sub_allocator_alloc_visitors.push_back(
      [&](void* ptr, int, size_t bytes) {
        absl::MutexLock lock(mu);
        allocated.emplace_back(ptr, bytes);
      });
  options.allocator_config.sub_allocator_free_visitors.push_back(
      [&](void* ptr, int, size_t) {
        absl::MutexLock lock(mu);
        freed.push_back(ptr);
      });
  options.allowed_devices = {0};

  void* temp_region = nullptr;
  {
    ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
    auto* raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                           ->raw_client()
                           ->down_cast<PjRtStreamExecutorRawClient>();
    auto* allocator =
        dynamic_cast<se::MultiDeviceAdapter*>(raw_client->allocator());
    ASSERT_NE(allocator, nullptr);
    ASSERT_OK_AND_ASSIGN(
        se::ScopedDeviceAddress<uint8_t> temp,
        allocator->Allocate(
            /*device_ordinal=*/0, uint64_t{1} << 20,
            /*retry_on_failure=*/false,
            static_cast<int>(gpu::MemorySpaceColor::kTempBuffer)));
    const uintptr_t address = reinterpret_cast<uintptr_t>(temp->opaque());
    absl::MutexLock lock(mu);
    auto region =
        absl::c_find_if(allocated, [&](const se::DeviceAddressBase& r) {
          const uintptr_t base = reinterpret_cast<uintptr_t>(r.opaque());
          return base <= address && address < base + r.size();
        });
    ASSERT_NE(region, allocated.end())
        << "The temp buffer's region was not reported to the alloc visitor";
    temp_region = region->opaque();
  }
  // Destroying the client returns the temp pool's region.
  absl::MutexLock lock(mu);
  EXPECT_THAT(freed, Contains(temp_region));
}
#endif

// Records the address of its first (operand-aliased) result. The second result
// makes the custom call tuple-shaped.
absl::Status RecordTempAddressCustomCall(ffi::AnyBuffer,
                                         ffi::Result<ffi::AnyBuffer> aliased,
                                         ffi::Result<ffi::AnyBuffer>) {
  RecordedBufferAddresses().push_back(aliased->untyped_data());
  return absl::OkStatus();
}

XLA_FFI_DEFINE_HANDLER(kRecordTempAddressCustomCall,
                       RecordTempAddressCustomCall,
                       ffi::Ffi::Bind()
                           .Arg<ffi::AnyBuffer>()
                           .Ret<ffi::AnyBuffer>()
                           .Ret<ffi::AnyBuffer>());

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "RecordTempAddress", "CUDA",
                         kRecordTempAddressCustomCall);

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "RecordTempAddress", "ROCM",
                         kRecordTempAddressCustomCall);

// The flag recolours a temp allocation only when a second one is combined into
// it; cc's tuple index table is that second one. Run i returns 512*1024*i*i.
constexpr char kTempBufferModule[] = R"(
  HloModule temp_buffer_color
  add {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT sum = f32[] add(a, b)
  }
  ENTRY e {
    p0 = f32[512,1024] parameter(0)
    t = f32[512,1024] multiply(p0, p0)
    cc = (f32[512,1024], f32[8]) custom-call(t),
      custom_call_target="RecordTempAddress", api_version=API_VERSION_TYPED_FFI,
      output_to_operand_aliasing={{0}: (0, {})}
    s = f32[512,1024] get-tuple-element(cc), index=0
    zero = f32[] constant(0)
    ROOT r = f32[] reduce(s, zero), dimensions={0,1}, to_apply=add
  })";

TEST(StreamExecutorGpuClientTest, TempBufferColorKeepsTempAddressStable) {
  ScopedXlaFlags flags("--xla_gpu_temp_buffer_use_separate_color=true");
  RecordedBufferAddresses().clear();
  GpuClientOptions options;
  options.allocator_config.kind = GpuAllocatorConfig::Kind::kBFC;
  options.allocator_config.memory_fraction = 0.05;
  options.allowed_devices = {0};
  ASSERT_OK_AND_ASSIGN(auto client, GetStreamExecutorGpuClient(options));
  CompileOptions opts;
  opts.executable_build_options.mutable_debug_options()
      ->set_xla_gpu_temp_buffer_use_separate_color(true);
  ASSERT_OK_AND_ASSIGN(auto executable,
                       CompileExecutable(kTempBufferModule, *client, opts));
  ASSERT_OK_AND_ASSIGN(auto memory_stats,
                       executable->GetExecutable()->GetCompiledMemoryStats());
  BufferAssignmentProto buffer_assignment;
  ASSERT_TRUE(buffer_assignment.ParseFromString(
      memory_stats.serialized_buffer_assignment));
  ASSERT_TRUE(absl::c_any_of(buffer_assignment.buffer_allocations(),
                             [](const BufferAllocationProto& allocation) {
                               return allocation.color() ==
                                      static_cast<int64_t>(
                                          gpu::MemorySpaceColor::kTempBuffer);
                             }))
      << "No allocation was placed in memory space kTempBuffer";
  ASSERT_OK_AND_ASSIGN(
      auto* mem, client->addressable_devices()[0]->default_memory_space());
  constexpr int kIters = 3;
  for (int i = 1; i <= kIters; ++i) {
    const float v = static_cast<float>(i);
    Literal input =
        LiteralUtil::CreateFullWithDescendingLayout<float>({512, 1024}, v);
    ASSERT_OK_AND_ASSIGN(auto in_buf,
                         client->BufferFromHostLiteral(input, mem));
    auto result = executable->Execute({{in_buf.get()}}, {});
    ASSERT_OK_AND_ASSIGN(auto result_lit, ExtractSingleResult(result));
    EXPECT_EQ(result_lit->Get<float>({}), 512 * 1024 * v * v)
        << "Mismatch on run " << i;
  }
  ASSERT_EQ(RecordedBufferAddresses().size(), kIters);
  for (int i = 1; i < kIters; ++i) {
    EXPECT_EQ(RecordedBufferAddresses()[i], RecordedBufferAddresses()[0])
        << "Temp address changed on run " << i + 1;
  }
}

#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM

TEST(StreamExecutorGpuClientTest, MemoryRegistrationDisabledByDefault) {
  ScopedXlaFlags flags(nullptr);
  GpuAllocatorConfig config;
  auto registration = CreateAllocatorMemoryRegistration(&config);
  EXPECT_EQ(registration, nullptr);
  EXPECT_TRUE(config.sub_allocator_alloc_visitors.empty());
  EXPECT_TRUE(config.sub_allocator_free_visitors.empty());
  // Without the flag the default policy stays fixed.
  EXPECT_THAT(ResolveBfcMemFraction(config),
              IsOkAndHolds(VariantWith<FixedMemFraction>(_)));
}

TEST(StreamExecutorGpuClientTest, MemoryRegistrationEnabledWithFlag) {
  ScopedXlaFlags flags(
      "--xla_gpu_enable_nccl_user_buffers_in_default_space=true");
  GpuAllocatorConfig config;
  config.memory_fraction_policy = FixedMemFraction{0.5};
  auto registration = CreateAllocatorMemoryRegistration(&config);
  EXPECT_NE(registration, nullptr);
  EXPECT_FALSE(config.sub_allocator_alloc_visitors.empty());
  EXPECT_FALSE(config.sub_allocator_free_visitors.empty());
}

TEST(StreamExecutorGpuClientTest, MemoryRegistrationPinsSpatialGrowth) {
  ScopedXlaFlags flags(
      "--xla_gpu_enable_nccl_user_buffers_in_default_space=true");
  GpuAllocatorConfig config;
  config.memory_fraction_policy = FlexMemFraction{};
  ASSERT_TRUE(
      std::holds_alternative<FlexMemFraction>(config.GetMemoryFraction()));
  // The explicit registration flag wins: registration is created and the
  // pool the allocator is built with is pinned at the start fraction.
  EXPECT_NE(CreateAllocatorMemoryRegistration(&config), nullptr);
  ASSERT_OK_AND_ASSIGN(MemFraction fraction, ResolveBfcMemFraction(config));
  const auto* fixed = std::get_if<FixedMemFraction>(&fraction);
  ASSERT_NE(fixed, nullptr);
  EXPECT_EQ(fixed->fraction, 0.75);
}

TEST(StreamExecutorGpuClientTest, MemoryRegistrationSkipsNonPreallocatedPool) {
  ScopedXlaFlags flags(
      "--xla_gpu_enable_nccl_user_buffers_in_default_space=true");
  GpuAllocatorConfig config;
  config.memory_fraction_policy = FlexMemFraction{};
  config.preallocate = false;
  EXPECT_EQ(CreateAllocatorMemoryRegistration(&config), nullptr);
  EXPECT_TRUE(config.sub_allocator_alloc_visitors.empty());
  // No shared spatial pool, so nothing is pinned.
  EXPECT_THAT(ResolveBfcMemFraction(config),
              IsOkAndHolds(VariantWith<FlexMemFraction>(_)));
}

TEST(StreamExecutorGpuClientTest, NonSpatialPoolKeepsMemoryRegistration) {
  ScopedXlaFlags flags(
      "--xla_gpu_enable_nccl_user_buffers_in_default_space=true "
      "--xla_gpu_enable_allocator_spatial_partitioning=false");
  GpuAllocatorConfig config;
  config.memory_fraction_policy = FlexMemFraction{};
  auto registration = CreateAllocatorMemoryRegistration(&config);
  EXPECT_NE(registration, nullptr);
  EXPECT_FALSE(config.sub_allocator_alloc_visitors.empty());
  EXPECT_FALSE(config.sub_allocator_free_visitors.empty());
  EXPECT_THAT(ResolveBfcMemFraction(config),
              IsOkAndHolds(VariantWith<FlexMemFraction>(_)));
}

TEST(StreamExecutorGpuClientTest, MemoryFractionPolicyFlagOverridesConfig) {
  ScopedXlaFlags flags("--xla_gpu_memory_fraction_policy=0.5-0.9");
  GpuAllocatorConfig config;
  config.memory_fraction_policy = FixedMemFraction{0.3};
  ASSERT_OK_AND_ASSIGN(MemFraction fraction, ResolveBfcMemFraction(config));
  const auto* flex = std::get_if<FlexMemFraction>(&fraction);
  ASSERT_NE(flex, nullptr);
  EXPECT_EQ(flex->start, 0.5);
  EXPECT_EQ(flex->cap, 0.9);
}

TEST(StreamExecutorGpuClientTest, MemoryFractionPolicyFlagEnablesGrowth) {
  ScopedXlaFlags flags("--xla_gpu_memory_fraction_policy=0.5+");
  GpuAllocatorConfig config;
  ASSERT_TRUE(
      std::holds_alternative<FixedMemFraction>(config.GetMemoryFraction()));
  ASSERT_OK_AND_ASSIGN(MemFraction fraction, ResolveBfcMemFraction(config));
  const auto* flex = std::get_if<FlexMemFraction>(&fraction);
  ASSERT_NE(flex, nullptr);
  EXPECT_EQ(flex->start, 0.5);
  EXPECT_EQ(flex->cap, 1.0);
}

TEST(StreamExecutorGpuClientTest, InvalidMemoryFractionPolicyFlagIsReported) {
  ScopedXlaFlags flags("--xla_gpu_memory_fraction_policy=0.9-0.5");
  GpuAllocatorConfig config;
  EXPECT_THAT(ResolveBfcMemFraction(config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("--xla_gpu_memory_fraction_policy")));
}

tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess>
AcquireExternalDmaAccessSync(PjRtRawBufferInterface& raw) {
  tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess> access =
      raw.AcquireExternalDmaAccess();
  tsl::BlockUntilReady(access);
  return access;
}

TEST(StreamExecutorGpuClientTest, AcquireExternalDmaAccessCachesBfcChunkFd) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * device_space,
      client->addressable_devices()[0]->default_memory_space());

  Shape shape = ShapeUtil::MakeShape(S32, {1024});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buf1,
                       client->CreateUninitializedBuffer(shape, device_space));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buf2,
                       client->CreateUninitializedBuffer(shape, device_space));
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef raw1,
                       PjRtRawBuffer::CreateRawAliasOfBuffer(buf1.get()));
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef raw2,
                       PjRtRawBuffer::CreateRawAliasOfBuffer(buf2.get()));

  tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess> access1 =
      AcquireExternalDmaAccessSync(*raw1);
  if (access1.IsError() &&
      access1.GetError().code() == absl::StatusCode::kUnimplemented) {
    GTEST_SKIP() << "dma-buf export is not supported on this GPU.";
  }
  ASSERT_TRUE(access1.IsConcrete()) << access1.GetError();

  tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess> access2 =
      AcquireExternalDmaAccessSync(*raw2);
  ASSERT_TRUE(access2.IsConcrete()) << access2.GetError();

  EXPECT_GE(access1->info().fd, 0);
  EXPECT_EQ(access1->info().fd, access2->info().fd);
  EXPECT_NE(access1->info().region_id, 0);
  EXPECT_EQ(access1->info().region_id, access2->info().region_id);
  EXPECT_NE(access1->info().offset, access2->info().offset);
  EXPECT_EQ(access1->info().size, raw1->GetOnDeviceSizeInBytes());
  EXPECT_EQ(access2->info().size, raw2->GetOnDeviceSizeInBytes());
#if defined(__linux__)
  const off_t dmabuf_size = lseek(access1->info().fd, 0, SEEK_END);
  ASSERT_NE(dmabuf_size, static_cast<off_t>(-1));
  EXPECT_GE(static_cast<uint64_t>(dmabuf_size),
            access1->info().offset + access1->info().size);
  EXPECT_GE(static_cast<uint64_t>(dmabuf_size),
            access2->info().offset + access2->info().size);
#endif
}

TEST(StreamExecutorGpuClientTest, AcquireExternalDmaAccessSlicedBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * device_space,
      client->addressable_devices()[0]->default_memory_space());

  Shape shape = ShapeUtil::MakeShape(S32, {1024});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buf,
                       client->CreateUninitializedBuffer(shape, device_space));
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef raw,
                       PjRtRawBuffer::CreateRawAliasOfBuffer(buf.get()));

  tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess> parent_access =
      AcquireExternalDmaAccessSync(*raw);
  if (parent_access.IsError() &&
      parent_access.GetError().code() == absl::StatusCode::kUnimplemented) {
    GTEST_SKIP() << "dma-buf export is not supported on this GPU.";
  }
  ASSERT_TRUE(parent_access.IsConcrete()) << parent_access.GetError();

  constexpr int64_t kSliceOffset = 256;
  constexpr int64_t kSliceSize = 512;
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef slice,
                       raw->Slice(kSliceOffset, kSliceSize));
  tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess> slice_access =
      AcquireExternalDmaAccessSync(*slice);
  ASSERT_TRUE(slice_access.IsConcrete()) << slice_access.GetError();

  EXPECT_EQ(slice_access->info().fd, parent_access->info().fd);
  EXPECT_EQ(slice_access->info().region_id, parent_access->info().region_id);
  EXPECT_EQ(slice_access->info().offset,
            parent_access->info().offset + kSliceOffset);
  EXPECT_EQ(slice_access->info().size, kSliceSize);
}

TEST(StreamExecutorGpuClientTest,
     AcquireExternalDmaAccessRejectsPinnedHostAndEmptyBuffers) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GpuClientOptions()));
  PjRtDevice* device = client->addressable_devices()[0];

  // Pinned host memory is rejected with InvalidArgument.
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * pinned_host_space,
                       device->memory_space_by_kind("pinned_host"));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> pinned_buf,
                       client->CreateUninitializedBuffer(
                           ShapeUtil::MakeShape(S32, {4}), pinned_host_space));
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef pinned_raw,
                       PjRtRawBuffer::CreateRawAliasOfBuffer(pinned_buf.get()));
  tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess> pinned_access =
      AcquireExternalDmaAccessSync(*pinned_raw);
  ASSERT_TRUE(pinned_access.IsError());
  EXPECT_THAT(pinned_access.GetError(),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Zero-size device buffer returns InvalidArgument (or Unimplemented if the
  // device does not support dma-buf).
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * device_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> empty_buf,
                       client->CreateUninitializedBuffer(
                           ShapeUtil::MakeShape(S32, {0}), device_space));
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef empty_raw,
                       PjRtRawBuffer::CreateRawAliasOfBuffer(empty_buf.get()));
  tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess> empty_access =
      AcquireExternalDmaAccessSync(*empty_raw);
  ASSERT_TRUE(empty_access.IsError());
  EXPECT_THAT(empty_access.GetError().code(),
              AnyOf(absl::StatusCode::kInvalidArgument,
                    absl::StatusCode::kUnimplemented));
}

TEST(StreamExecutorGpuClientTest, AcquireExternalDmaAccessDelayedBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * device_space,
      client->addressable_devices()[0]->default_memory_space());

  Shape shape = ShapeUtil::MakeShape(S32, {256});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> concrete_buf,
                       client->CreateUninitializedBuffer(shape, device_space));
  ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef concrete_raw,
      PjRtRawBuffer::CreateRawAliasOfBuffer(concrete_buf.get()));

  tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess>
      concrete_access = AcquireExternalDmaAccessSync(*concrete_raw);
  if (concrete_access.IsError() &&
      concrete_access.GetError().code() == absl::StatusCode::kUnimplemented) {
    GTEST_SKIP() << "dma-buf export is not supported on this GPU.";
  }
  ASSERT_TRUE(concrete_access.IsConcrete()) << concrete_access.GetError();

  ASSERT_OK_AND_ASSIGN(auto alias_and_cb,
                       client->CreateAliasBuffer(shape, device_space));
  auto& [alias_buf, fulfill_cb] = alias_and_cb;
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef alias_raw,
                       PjRtRawBuffer::CreateRawAliasOfBuffer(alias_buf.get()));

  tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess> delayed_access =
      alias_raw->AcquireExternalDmaAccess();
  EXPECT_FALSE(delayed_access.IsAvailable());

  ASSERT_OK(std::move(fulfill_cb)(concrete_buf.get()));
  tsl::BlockUntilReady(delayed_access);
  ASSERT_TRUE(delayed_access.IsConcrete()) << delayed_access.GetError();
  EXPECT_EQ(delayed_access->info().fd, concrete_access->info().fd);
  EXPECT_EQ(delayed_access->info().offset, concrete_access->info().offset);
  EXPECT_EQ(delayed_access->info().size, concrete_access->info().size);
}

TEST(StreamExecutorGpuClientTest, AcquireExternalDmaAccessDelayedBufferError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GpuClientOptions()));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * device_space,
      client->addressable_devices()[0]->default_memory_space());

  Shape shape = ShapeUtil::MakeShape(S32, {256});
  ASSERT_OK_AND_ASSIGN(auto alias_and_cb,
                       client->CreateAliasBuffer(shape, device_space));
  auto& [alias_buf, fulfill_cb] = alias_and_cb;
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef alias_raw,
                       PjRtRawBuffer::CreateRawAliasOfBuffer(alias_buf.get()));

  tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess> delayed_access =
      alias_raw->AcquireExternalDmaAccess();
  if (delayed_access.IsError() &&
      delayed_access.GetError().code() == absl::StatusCode::kUnimplemented) {
    EXPECT_THAT(std::move(fulfill_cb)(absl::InternalError("alloc failed")),
                StatusIs(absl::StatusCode::kInternal));
    GTEST_SKIP() << "dma-buf export is not supported on this GPU.";
  }
  EXPECT_FALSE(delayed_access.IsAvailable());

  EXPECT_THAT(std::move(fulfill_cb)(absl::InternalError("alloc failed")),
              StatusIs(absl::StatusCode::kInternal));
  tsl::BlockUntilReady(delayed_access);
  ASSERT_TRUE(delayed_access.IsError());
  EXPECT_THAT(delayed_access.GetError(), StatusIs(absl::StatusCode::kInternal));
}

TEST(StreamExecutorGpuClientTest, AcquireExternalDmaAccessKeepsBufferAlive) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GpuClientOptions()));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * device_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(tsl::AllocatorStats baseline_stats,
                       device->GetAllocatorStats());

  Shape shape = ShapeUtil::MakeShape(S32, {1024});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buf,
                       client->CreateUninitializedBuffer(shape, device_space));
  ASSERT_OK(buf->GetReadyFuture().Await());
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef raw,
                       PjRtRawBuffer::CreateRawAliasOfBuffer(buf.get()));

  tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess> access =
      AcquireExternalDmaAccessSync(*raw);
  if (access.IsError() &&
      access.GetError().code() == absl::StatusCode::kUnimplemented) {
    GTEST_SKIP() << "dma-buf export is not supported on this GPU.";
  }
  ASSERT_TRUE(access.IsConcrete()) << access.GetError();

  ASSERT_OK_AND_ASSIGN(tsl::AllocatorStats allocated_stats,
                       device->GetAllocatorStats());
  ASSERT_GT(allocated_stats.bytes_in_use, baseline_stats.bytes_in_use);

  buf->Delete();
  buf.reset();
  raw.reset();

  // The underlying device allocation stays live while `access` is held.
  ASSERT_OK_AND_ASSIGN(tsl::AllocatorStats held_stats,
                       device->GetAllocatorStats());
  EXPECT_EQ(held_stats.bytes_in_use, allocated_stats.bytes_in_use);

  access.reset();
  ASSERT_OK_AND_ASSIGN(tsl::AllocatorStats released_stats,
                       device->GetAllocatorStats());
  EXPECT_EQ(released_stats.bytes_in_use, baseline_stats.bytes_in_use);
}

// Writes into newly allocated buffers from outside PJRT, once the external DMA
// access of each buffer is available. The allocator can return memory that an
// earlier computation is still reading, so the access must not be available
// before that computation has finished. If `use_slice` is true, the access is
// taken on a slice of the buffer.
void WriteThroughExternalDmaAccessAfterEarlierComputation(bool use_slice) {
  ASSERT_OK_AND_ASSIGN(auto client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  PjRtDevice* const device = client->addressable_devices()[0];
  auto* raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                         ->raw_client()
                         ->down_cast<PjRtStreamExecutorRawClient>();
  ASSERT_OK_AND_ASSIGN(
      LocalDeviceState * local_device_state,
      raw_client->GetLocalDeviceState(device->local_device_id()));

  std::unique_ptr<PjRtBuffer> w;
  {
    ASSERT_OK_AND_ASSIGN(auto executable,
                         CompileExecutable(kInitMatrixProgram, *client));
    std::vector<std::vector<PjRtBuffer*>> input_ptrs = {{}};
    ASSERT_OK_AND_ASSIGN(
        auto results,
        executable->Execute(absl::MakeSpan(input_ptrs), ExecuteOptions()));
    w = std::move(results[0][0]);
  }
  ASSERT_OK_AND_ASSIGN(auto executable,
                       CompileExecutable(kSlowCheckProgram, *client));

  constexpr size_t kWriteSize = 4 * 1024;
  std::vector<int32_t> host_data(kWriteSize / sizeof(int32_t), 0);
  Shape shape =
      ShapeUtil::MakeShape(S32, {static_cast<int64_t>(kWriteSize * 1024)});

  void* last_device_ptr = nullptr;
  bool memory_reused = false;
  std::vector<std::unique_ptr<PjRtBuffer>> check_results;
  for (int32_t i = 0; i < 5; ++i) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<PjRtBuffer> buffer,
        client->CreateUninitializedBuffer(shape, device->memory_spaces()[0]));
    ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef raw,
                         PjRtRawBuffer::CreateRawAliasOfBuffer(buffer.get()));
    void* device_ptr = raw->OpaqueDeviceMemoryDataPointer();
    if (device_ptr == last_device_ptr) {
      memory_reused = true;
    }
    last_device_ptr = device_ptr;
    if (use_slice) {
      ASSERT_OK_AND_ASSIGN(raw, raw->Slice(0, kWriteSize));
    }

    tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess> access =
        AcquireExternalDmaAccessSync(*raw);
    if (access.IsError() &&
        access.GetError().code() == absl::StatusCode::kUnimplemented) {
      GTEST_SKIP() << "dma-buf export is not supported on this GPU.";
    }
    ASSERT_TRUE(access.IsConcrete()) << access.GetError();

    // Write to the device memory on a separate stream, like an external engine
    // does. Nothing in PJRT orders this write against earlier device work.
    {
      host_data[0] = i;
      std::unique_ptr<se::Stream> stream =
          local_device_state->BorrowStreamFromPool();
      se::DeviceAddressBase dst(device_ptr, kWriteSize);
      ASSERT_OK(stream->Memcpy(&dst, host_data.data(), kWriteSize));
      ASSERT_OK(stream->BlockHostUntilDone());
      local_device_state->ReturnStreamToPool(std::move(stream));
    }
    access.reset();

    // The slow computation reads `buffer` at its end. `buffer` is freed at the
    // end of this iteration, while the computation is still running, so the
    // next iteration can get the same memory.
    std::vector<std::vector<PjRtBuffer*>> input_ptrs = {
        {w.get(), buffer.get()}};
    ASSERT_OK_AND_ASSIGN(
        auto results,
        executable->Execute(absl::MakeSpan(input_ptrs), ExecuteOptions()));
    w = std::move(results[0][0]);
    check_results.push_back(std::move(results[0][1]));
  }

  std::vector<int32_t> expected;
  std::vector<int32_t> actual;
  for (int32_t i = 0; i < static_cast<int32_t>(check_results.size()); ++i) {
    ASSERT_OK_AND_ASSIGN(auto literal, check_results[i]->ToLiteral().Await());
    expected.push_back(i);
    actual.push_back(literal->data<int32_t>()[0]);
  }
  // Each computation read the value that was written for it.
  EXPECT_EQ(expected, actual);
  // The check above only means something if the memory was reused.
  EXPECT_TRUE(memory_reused);
}

TEST(StreamExecutorGpuClientTest,
     AcquireExternalDmaAccessWaitsForEarlierComputation) {
  WriteThroughExternalDmaAccessAfterEarlierComputation(/*use_slice=*/false);
}

TEST(StreamExecutorGpuClientTest,
     AcquireExternalDmaAccessOnSliceWaitsForEarlierComputation) {
  WriteThroughExternalDmaAccessAfterEarlierComputation(/*use_slice=*/true);
}

TEST(StreamExecutorGpuClientTest,
     SwapMemorySpacePreservesLayoutAndSubBytePackingAcrossDeviceAndPinnedHost) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * device_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * pinned_space,
      device->memory_space_by_kind(PinnedHostMemorySpace::kKind));
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * swap_space,
                       device->memory_space_by_kind(SwapMemorySpace::kKind));

  // Allocate > 16 MiB (2048 x 2300 x 4B = 18,841,600 bytes -> two 8 MiB chunks
  // + one 2,064,384-byte remainder chunk) with a non-default column-major
  // layout.
  const int64_t rows = 2048;
  const int64_t cols = 2300;
  Literal expected = LiteralUtil::CreateFromDimensions(S32, {rows, cols});
  absl::Span<int32_t> expected_span = expected.data<int32_t>();
  std::iota(expected_span.begin(), expected_span.end(), 1);
  Layout col_major = LayoutUtil::MakeLayout({0, 1});

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> dev_buf,
      client->BufferFromHostLiteral(expected, device_space, &col_major));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> swap_buf,
                       dev_buf->CopyToMemorySpace(swap_space));
  EXPECT_TRUE(
      Layout::Equal().IgnoreMemorySpace()(swap_buf->on_device_shape().layout(),
                                          dev_buf->on_device_shape().layout()));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> pinned_buf,
                       swap_buf->CopyToMemorySpace(pinned_space));
  EXPECT_EQ(pinned_buf->on_device_shape(), swap_buf->on_device_shape());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> donated_swap,
                       client->CreateUninitializedBuffer(
                           swap_buf->on_device_shape(), swap_space));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> swap_from_pinned,
                       pinned_buf->CopyToMemorySpace(donated_swap.get()));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> dev_roundtrip,
                       swap_from_pinned->CopyToMemorySpace(device_space));
  EXPECT_EQ(dev_roundtrip->on_device_shape(), dev_buf->on_device_shape());
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> actual,
                       dev_roundtrip->ToLiteral().Await());
  EXPECT_EQ(*actual, expected);

  // Verify sub-byte S4 packing preservation as well.
  Literal s4_expected = LiteralUtil::CreateR2<s4>(
      {{s4(1), s4(-2), s4(3), s4(-4)}, {s4(5), s4(-6), s4(7), s4(-8)}});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> s4_dev,
      client->BufferFromHostLiteral(s4_expected, device_space, &col_major));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> s4_swap,
                       s4_dev->CopyToMemorySpace(swap_space));
  EXPECT_TRUE(Layout::Equal().IgnoreMemorySpace()(
      s4_swap->on_device_shape().layout(), s4_dev->on_device_shape().layout()));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> s4_back,
                       s4_swap->CopyToMemorySpace(device_space));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> s4_actual,
                       s4_back->ToLiteral().Await());
  EXPECT_EQ(*s4_actual, s4_expected);
}

TEST(StreamExecutorGpuClientTest,
     DeferredSwapCopyMaterializesAllocationEventWhenScheduled) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(GetTestGpuClientOptions()));
  auto* raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                         ->raw_client()
                         ->down_cast<PjRtStreamExecutorRawClient>();
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * device_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * swap_space,
                       device->memory_space_by_kind(SwapMemorySpace::kKind));
  ASSERT_OK_AND_ASSIGN(
      LocalDeviceState * local_device_state,
      raw_client->GetLocalDeviceState(device->local_device_id()));
  ASSERT_EQ(local_device_state->allocation_model(),
            LocalDeviceState::kComputeSynchronized);

  Literal expected = LiteralUtil::CreateR1<int32_t>({10, 20, 30, 40});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> base_swap,
                       client->BufferFromHostLiteral(expected, swap_space));
  auto [h2d_gate_promise, h2d_gate_future] = MakePromise();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> pending_swap,
      base_swap->DonateWithControlDependency(std::move(h2d_gate_future)));

  size_t h2d_sync_point = local_device_state->GetNextComputeStreamSyncPoint();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> dev_dst,
                       pending_swap->CopyToMemorySpace(device_space));
  EXPECT_EQ(local_device_state->GetNextComputeStreamSyncPoint(),
            h2d_sync_point + 1);

  h2d_gate_promise.Set();
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> h2d_actual,
                       dev_dst->ToLiteral().Await());
  EXPECT_EQ(*h2d_actual, expected);
}

class CountingAsyncWorkRunner final : public AsyncWorkRunner {
 public:
  CountingAsyncWorkRunner(std::atomic<int>* tasks_executed, bool* destroyed)
      : tasks_executed_(tasks_executed),
        destroyed_(destroyed),
        delegate_(MakeUnboundedAsyncWorkRunner("custom_pjrt_async_work",
                                               {/*stack_size=*/512 * 1024})) {}

  ~CountingAsyncWorkRunner() override {
    delegate_.reset();
    *destroyed_ = true;
  }

  void Execute(Task task) override {
    delegate_->Execute(
        [tasks_executed = tasks_executed_, task = std::move(task)]() mutable {
          tasks_executed->fetch_add(1, std::memory_order_relaxed);
          std::move(task)();
        });
  }

 private:
  std::atomic<int>* tasks_executed_;
  bool* destroyed_;
  std::unique_ptr<UnboundedAsyncWorkRunner> delegate_;
};

TEST(StreamExecutorGpuClientTest, CustomAsyncWorkRunnerFactoryIsUsed) {
  GpuClientOptions options = GetTestGpuClientOptions();
  options.should_stage_host_to_device_transfers = true;
  std::atomic<int> tasks_executed = 0;
  bool runner_destroyed = false;
  AsyncWorkRunner* injected_runner = nullptr;
  options.async_work_runner_factory =
      std::make_shared<GpuClientOptions::AsyncWorkRunnerFactory>(
          [&]() -> absl::StatusOr<std::unique_ptr<AsyncWorkRunner>> {
            auto runner = std::make_unique<CountingAsyncWorkRunner>(
                &tasks_executed, &runner_destroyed);
            injected_runner = runner.get();
            return runner;
          });

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  auto* raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                         ->raw_client()
                         ->down_cast<PjRtStreamExecutorRawClient>();
  EXPECT_EQ(raw_client->async_work_runner(), injected_runner);

  std::vector<int32_t> data = {1, 2, 3, 4};
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  ASSERT_OK_AND_ASSIGN(
      auto* device_space,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, device_space,
          /*device_layout=*/nullptr));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> actual,
                       buffer->ToLiteral().Await());
  EXPECT_TRUE(
      LiteralTestUtil::Equal(LiteralUtil::CreateR1<int32_t>(data), *actual));
  EXPECT_GT(tasks_executed.load(std::memory_order_relaxed), 0);

  buffer.reset();
  client.reset();
  EXPECT_TRUE(runner_destroyed);
}

TEST(StreamExecutorGpuClientTest, CustomAsyncWorkRunnerFactoryErrorPropagates) {
  GpuClientOptions options = GetTestGpuClientOptions();
  options.async_work_runner_factory =
      std::make_shared<GpuClientOptions::AsyncWorkRunnerFactory>(
          []() -> absl::StatusOr<std::unique_ptr<AsyncWorkRunner>> {
            return absl::FailedPreconditionError(
                "injected async work runner failure");
          });

  EXPECT_THAT(GetStreamExecutorGpuClient(options),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("injected async work runner failure")));
}

TEST(StreamExecutorGpuClientTest,
     CustomAsyncWorkRunnerFactoryNullptrFallsBackToDefault) {
  GpuClientOptions options = GetTestGpuClientOptions();
  bool factory_called = false;
  options.async_work_runner_factory =
      std::make_shared<GpuClientOptions::AsyncWorkRunnerFactory>(
          [&]() -> absl::StatusOr<std::unique_ptr<AsyncWorkRunner>> {
            factory_called = true;
            return nullptr;
          });

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  EXPECT_TRUE(factory_called);
  auto* raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                         ->raw_client()
                         ->down_cast<PjRtStreamExecutorRawClient>();
  EXPECT_NE(raw_client->async_work_runner(), nullptr);
}

TEST(StreamExecutorGpuClientTest,
     CustomAsyncWorkRunnerFactoryEmptyCallableFallsBackToDefault) {
  GpuClientOptions options = GetTestGpuClientOptions();
  options.async_work_runner_factory =
      std::make_shared<GpuClientOptions::AsyncWorkRunnerFactory>();

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetStreamExecutorGpuClient(options));
  auto* raw_client = absl::down_cast<CommonPjRtClient*>(client.get())
                         ->raw_client()
                         ->down_cast<PjRtStreamExecutorRawClient>();
  EXPECT_NE(raw_client->async_work_runner(), nullptr);
}

}  // namespace
}  // namespace xla
