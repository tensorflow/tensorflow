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

#include "xla/pjrt/se/pjrt_stream_executor_client.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/nullability.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "riegeli/base/any.h"
#include "riegeli/bytes/reader.h"
#include "riegeli/bytes/string_reader.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/client/client_library.h"
#include "xla/client/executable_build_options.h"
#include "xla/client/local_client.h"
#include "xla/debug_options_flags.h"
#include "xla/future.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/testlib/test.h"
#include "xla/literal.h"
#include "xla/literal_comparison.h"
#include "xla/literal_util.h"
#include "xla/parse_flags_from_env.h"
#include "xla/pjrt/abstract_tracked_device_buffer.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/host_memory_allocator.h"
#include "xla/pjrt/host_memory_spaces.h"
#include "xla/pjrt/linearize_throttler.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_topology.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_topology_description.h"
#include "xla/pjrt/proto/compile_options.pb.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/pjrt/raw_pjrt_client.h"
#include "xla/pjrt/se/local_device_state.h"
#include "xla/pjrt/se/stream_executor_executable.h"
#include "xla/pjrt/se/stream_executor_platform_id_mapping.h"
#include "xla/pjrt/thread_pool_async_work_runner.h"
#include "xla/runtime/device_id.h"
#include "xla/service/device_assignment.h"
#include "xla/service/platform_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/host/host_platform_id.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform/initialize.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/concurrency/async_value.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/casts.h"
#include "tsl/platform/path.h"

namespace xla {

class StreamExecutorCpuCompiler : public PjRtCompiler {
 public:
  absl::StatusOr<PjRtExecutableRef> Compile(
      CompileOptions options, const XlaComputation& computation,
      const PjRtTopologyDescription& topology, PjRtClient* client) override {
    PjRtStreamExecutorRawClient* raw_client = nullptr;
    if (auto* common_client = dynamic_cast<CommonPjRtClient*>(client)) {
      raw_client =
          common_client->raw_client()->down_cast<PjRtStreamExecutorRawClient>();
    }
    if (raw_client == nullptr) {
      return absl::InvalidArgumentError(
          "StreamExecutorCpuCompiler::Compile requires a client");
    }
    ABSL_ASSIGN_OR_RETURN(const PjRtTopologyDescription* local_topology,
                     client->GetTopologyDescription());
    return raw_client->CrossCompile(
        computation, std::move(options), client->process_index(),
        client->key_value_store(), local_topology, topology);
  }

  absl::StatusOr<PjRtExecutableRef> Compile(
      CompileOptions options, MaybeOwningMlirModule module,
      const PjRtTopologyDescription& topology, PjRtClient* client) override {
    PjRtStreamExecutorRawClient* raw_client = nullptr;
    if (auto* common_client = dynamic_cast<CommonPjRtClient*>(client)) {
      raw_client =
          common_client->raw_client()->down_cast<PjRtStreamExecutorRawClient>();
    }
    if (raw_client == nullptr) {
      return absl::InvalidArgumentError(
          "StreamExecutorCpuCompiler::Compile requires a client");
    }
    ABSL_ASSIGN_OR_RETURN(const PjRtTopologyDescription* local_topology,
                     client->GetTopologyDescription());
    return raw_client->CrossCompile(
        std::move(module), std::move(options), client->process_index(),
        client->key_value_store(), local_topology, topology);
  }

  absl::StatusOr<PjRtExecutableRef> DeserializeExecutable(
      const PjRtTopologyDescription& topology,
      riegeli::Any<riegeli::Reader*> reader,
      std::optional<CompileOptions>&& options,
      const DeserializeExecutableOptions& deserialize_options) override {
    return StreamExecutorExecutable::Deserialize(std::move(reader), topology,
                                                 std::move(options));
  }
};

STREAM_EXECUTOR_REGISTER_MODULE_INITIALIZER(
    pjrt_register_se_cpu_platform_id_mapping, {
      CHECK_OK(StreamExecutorPlatformIdMapping::Global().AddMapping(
          stream_executor::host::kHostPlatformId, CpuPlatformId()));
      PjRtRegisterDefaultCompiler(
          "cpu", std::make_unique<StreamExecutorCpuCompiler>());
    });

namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Optional;
using ::tsl::proto_testing::EqualsProto;

std::shared_ptr<const xla::PjRtTopologyDescription>
CreateCpuTopologyDescription(size_t cpu_device_count) {
  std::vector<CpuTopology::CpuDevice> cpu_topology_devices;
  cpu_topology_devices.reserve(cpu_device_count);
  for (int i = 0; i < cpu_device_count; ++i) {
    cpu_topology_devices.push_back(CpuTopology::CpuDevice{0, i});
  }

  return std::make_shared<CpuTopologyDescription>(
      xla::CpuPlatformId(), xla::CpuPlatformName(), xla::CpuPlatformVersion(),
      CpuTopology(cpu_topology_devices,
                  cpu::TargetMachineOptions(GetDebugOptionsFromFlags())));
}

std::unique_ptr<CommonPjRtDevice> MakePjRtStreamExecutorDevice(
    int id, bool is_addressable, int local_device_id, int process_index,
    int process_index_in_partition, int partition_index,
    std::string device_kind, LocalChipId local_hardware_id = LocalChipId(-1)) {
  auto description = std::make_unique<PjRtStreamExecutorDeviceDescription>(
      id, local_device_id, process_index, process_index_in_partition,
      partition_index, device_kind);
  description->SetPlatformName(device_kind);
  return std::make_unique<CommonPjRtDevice>(
      std::move(description), LocalDeviceId(local_device_id),
      local_hardware_id.value() != -1
          ? local_hardware_id
          : (is_addressable ? LocalChipId(local_device_id) : LocalChipId(-1)),
      is_addressable);
}

absl::StatusOr<std::unique_ptr<CommonPjRtClient>>
MakeTestPjRtStreamExecutorClient(
    PjRtPlatformId platform_id, std::string platform_name, LocalClient* client,
    std::vector<std::unique_ptr<CommonPjRtDevice>> devices,
    std::vector<std::unique_ptr<LocalDeviceState>> local_device_states,
    int process_index,
    std::vector<std::unique_ptr<PjRtMemorySpace>> memory_spaces,
    std::shared_ptr<const xla::PjRtTopologyDescription> topology,
    std::unique_ptr<se::DeviceAddressAllocator> allocator,
    std::unique_ptr<HostMemoryAllocator> host_memory_allocator,
    bool should_stage_host_to_device_transfers,
    std::unique_ptr<gpu::GpuExecutableRunOptions> gpu_run_options = nullptr,
    std::shared_ptr<KeyValueStoreInterface> kv_store = nullptr,
    std::optional<LinearizeThrottler::Options> throttler_options = std::nullopt,
    bool include_pinned_host = false) {
  se::StreamExecutor* first_executor = nullptr;
  for (const auto& state : local_device_states) {
    if (state != nullptr && state->compute_stream() != nullptr) {
      first_executor = state->compute_stream()->parent();
      break;
    }
  }
  auto raw_client = std::make_unique<PjRtStreamExecutorRawClient>(
      platform_id, std::move(local_device_states), std::move(allocator), client,
      std::move(host_memory_allocator), should_stage_host_to_device_transfers,
      MakeUnboundedAsyncWorkRunner("pjrt_async_work_runner",
                                   {/*stack_size=*/512 * 1024}),
      first_executor, std::move(gpu_run_options));
  PjRtPluginAttributes attrs;
  attrs.pjrt_c_api_major_version = 0;
  attrs.pjrt_c_api_minor_version = 0;
  attrs.attributes["serialize_with_sdy"] = true;
  attrs.attributes["allows_recursion"] = false;
  attrs.attributes["allows_execute_recursion"] = true;
  attrs.attributes["use_stream_based_compaction"] = true;
  attrs.attributes["dump_on_deserialize"] = true;
  attrs.attributes["should_stage_host_to_device_transfers"] =
      should_stage_host_to_device_transfers;
  auto result = std::make_unique<CommonPjRtClient>(CommonPjRtClientArgs{
      .platform_id = platform_id,
      .platform_name = std::move(platform_name),
      .platform_version = "<unknown>",
      .process_index = process_index,
      .topology = std::move(topology),
      .raw_client = std::move(raw_client),
      .kv_store = std::move(kv_store),
      .plugin_attributes = std::move(attrs),
      .throttler_options = std::move(throttler_options),
  });
  std::vector<std::unique_ptr<PjRtDevice>> devices_copy;
  devices_copy.reserve(devices.size());
  for (auto& device : devices) {
    device->SetClient(result.get());
    if (include_pinned_host && device->IsAddressable()) {
      memory_spaces.emplace_back(std::make_unique<PinnedHostMemorySpace>(
          memory_spaces.size(), device.get()));
      device->AttachMemorySpace(memory_spaces.back().get(),
                                /*is_default=*/false);
    }
    devices_copy.push_back(std::move(device));
  }
  result->AttachDevices(std::move(devices_copy), std::move(memory_spaces));
  return result;
}

absl::StatusOr<std::unique_ptr<CommonPjRtClient>> GetClient(
    PjRtPlatformId platform_id = CpuId(), std::string platform_name = CpuName(),
    bool should_stage_host_to_device_transfers = false,
    std::unique_ptr<HostMemoryAllocator> host_memory_allocator = nullptr,
    std::optional<LinearizeThrottler::Options> throttler_options = std::nullopt,
    bool include_pinned_host = false) {
  LocalClient* local_client = xla::ClientLibrary::LocalClientOrDie();
  ABSL_ASSIGN_OR_RETURN(se::Platform * platform, PlatformUtil::GetPlatform("Host"));
  ABSL_ASSIGN_OR_RETURN(se::StreamExecutor * executor,
                   platform->ExecutorForDevice(0));
  std::vector<std::unique_ptr<LocalDeviceState>> local_device_states;
  local_device_states.emplace_back(std::make_unique<LocalDeviceState>(
      executor, local_client, LocalDeviceState::kSynchronous,
      /*max_inflight_computations=*/32,
      /*allow_event_reuse=*/false, /*use_callback_stream=*/false));
  int local_device_id = local_device_states.back()->local_device_id().value();
  std::vector<std::unique_ptr<CommonPjRtDevice>> devices;
  devices.emplace_back(MakePjRtStreamExecutorDevice(
      0, /*is_addressable=*/true, local_device_id, /*process_index=*/0,
      /*process_index_in_partition=*/0, /*partition_index=*/0, platform_name));
  std::vector<std::unique_ptr<PjRtMemorySpace>> memory_spaces;
  memory_spaces.emplace_back(std::make_unique<PjRtStreamExecutorMemorySpace>(
      0, devices.back().get(), "device", tsl::Fingerprint32("device")));
  devices.back()->AttachMemorySpace(memory_spaces.back().get(),
                                    /*is_default=*/true);
  auto topology = CreateCpuTopologyDescription(devices.size());
  return MakeTestPjRtStreamExecutorClient(
      platform_id, std::move(platform_name), local_client, std::move(devices),
      std::move(local_device_states),
      /*process_index=*/0, std::move(memory_spaces),
      /*topology=*/std::move(topology), /*allocator=*/nullptr,
      std::move(host_memory_allocator), should_stage_host_to_device_transfers,
      /*gpu_run_options=*/nullptr, /*kv_store=*/nullptr,
      std::move(throttler_options), include_pinned_host);
}

absl::StatusOr<std::unique_ptr<CommonPjRtClient>> GetClientWithPinnedHost() {
  return GetClient(CpuId(), CpuName(),
                   /*should_stage_host_to_device_transfers=*/false,
                   /*host_memory_allocator=*/nullptr,
                   /*throttler_options=*/std::nullopt,
                   /*include_pinned_host=*/true);
}

// Variant of GetClient() that creates `num_addressable_devices` Host-platform
// devices and optional `num_non_addressable_devices` non-addressable devices,
// so multi-device and cross-host code paths can be exercised without
// accelerator hardware. The client's allocator is
// `local_client->backend().memory_allocator()`, which only knows the
// device ordinals PlatformUtil enumerated for the LocalClient's Backend —
// on Host that is `xla_force_host_platform_device_count` (set via XLA_FLAGS
// on this test target), not VisibleDeviceCount().
absl::StatusOr<std::unique_ptr<CommonPjRtClient>> GetClientWithDevices(
    int num_addressable_devices, int num_non_addressable_devices = 0) {
  LocalClient* local_client = xla::ClientLibrary::LocalClientOrDie();
  ABSL_ASSIGN_OR_RETURN(se::Platform * platform, PlatformUtil::GetPlatform("Host"));
  if (local_client->device_count() < num_addressable_devices) {
    return absl::FailedPreconditionError(
        absl::StrFormat("LocalClient has %d Host devices, need %d; set "
                        "--xla_force_host_platform_device_count=%d",
                        local_client->device_count(), num_addressable_devices,
                        num_addressable_devices));
  }
  int total_devices = num_addressable_devices + num_non_addressable_devices;
  std::vector<std::unique_ptr<LocalDeviceState>> local_device_states;
  local_device_states.reserve(num_addressable_devices);
  std::vector<std::unique_ptr<CommonPjRtDevice>> devices;
  devices.reserve(total_devices);
  std::vector<std::unique_ptr<PjRtMemorySpace>> memory_spaces;
  memory_spaces.reserve(num_addressable_devices);
  for (int i = 0; i < num_addressable_devices; ++i) {
    ABSL_ASSIGN_OR_RETURN(se::StreamExecutor * executor,
                     platform->ExecutorForDevice(i));
    local_device_states.emplace_back(std::make_unique<LocalDeviceState>(
        executor, local_client, LocalDeviceState::kSynchronous,
        /*max_inflight_computations=*/32,
        /*allow_event_reuse=*/false, /*use_callback_stream=*/false));
    int local_device_id = local_device_states.back()->local_device_id().value();
    devices.emplace_back(MakePjRtStreamExecutorDevice(
        i, /*is_addressable=*/true, local_device_id,
        /*process_index=*/0,
        /*process_index_in_partition=*/0, /*partition_index=*/0, CpuName()));
    memory_spaces.emplace_back(std::make_unique<PjRtStreamExecutorMemorySpace>(
        i, devices.back().get(), "device", tsl::Fingerprint32("device")));
    devices.back()->AttachMemorySpace(memory_spaces.back().get(),
                                      /*is_default=*/true);
  }
  for (int i = num_addressable_devices; i < total_devices; ++i) {
    devices.emplace_back(MakePjRtStreamExecutorDevice(
        i, /*is_addressable=*/false, /*local_device_id=*/-1,
        /*process_index=*/1, /*process_index_in_partition=*/0,
        /*partition_index=*/0, CpuName()));
  }
  auto topology = CreateCpuTopologyDescription(devices.size());
  return MakeTestPjRtStreamExecutorClient(
      CpuId(), CpuName(), local_client, std::move(devices),
      std::move(local_device_states),
      /*process_index=*/0, std::move(memory_spaces),
      /*topology=*/std::move(topology), /*allocator=*/nullptr,
      /*host_memory_allocator=*/nullptr,
      /*should_stage_host_to_device_transfers=*/false,
      /*gpu_run_options=*/nullptr);
}

absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>> ToyExecutable(
    CommonPjRtClient& client, Shape shape,
    absl::AnyInvocable<void(XlaBuilder&)> set_up_aliases,
    CompileOptions compile_options = {}) {
  XlaBuilder builder("Add");
  auto a = Parameter(&builder, 0, shape, "a");
  auto b = Parameter(&builder, 1, shape, "b");
  auto c = Add(a, b);
  auto d = Add(c, c);
  Tuple(&builder, {c, d});
  set_up_aliases(builder);
  ABSL_ASSIGN_OR_RETURN(auto computation,
                   builder.Build(/*remove_dynamic_dimensions=*/true));
  ABSL_ASSIGN_OR_RETURN(auto executable,
                   client.CompileAndLoad(computation, compile_options));
  return executable;
}

absl::Status ExecuteWithSameInputBuffer(
    absl::AnyInvocable<void(XlaBuilder&)> set_up_aliases) {
  auto shape = xla::ShapeUtil::MakeScalarShape(xla::F32);
  ABSL_ASSIGN_OR_RETURN(auto client, GetClient());
  TF_RET_CHECK(!client->addressable_devices().empty());
  auto* device0 = client->addressable_devices().front();
  ABSL_ASSIGN_OR_RETURN(auto buffer, client->CreateUninitializedBuffer(
                                    shape, *device0->default_memory_space()));
  ABSL_ASSIGN_OR_RETURN(auto executable,
                   ToyExecutable(*client, shape, std::move(set_up_aliases)));
  xla::ExecuteOptions options;
  return executable->Execute({{buffer.get(), buffer.get()}}, options).status();
}

TEST(PjRtStreamExecutorClientTest, DonateSameBufferTwice) {
  // f(a, a)
  auto status = ExecuteWithSameInputBuffer([](XlaBuilder& builder) {});
  ASSERT_TRUE(status.ok());

  // f(donate(a), a)
  status = ExecuteWithSameInputBuffer(
      [](XlaBuilder& builder) { builder.SetUpAlias({0}, 0, {}); });
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), ::testing::HasSubstr("f(donate(a), a)"));

  // f(a, donate(a))
  status = ExecuteWithSameInputBuffer(
      [](XlaBuilder& builder) { builder.SetUpAlias({0}, 1, {}); });
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(), ::testing::HasSubstr("f(a, donate(a))"));

  // f(donate(a), donate(a))
  status = ExecuteWithSameInputBuffer([](XlaBuilder& builder) {
    builder.SetUpAlias({0}, 0, {});
    builder.SetUpAlias({1}, 1, {});
  });
  ASSERT_FALSE(status.ok());
  EXPECT_THAT(status.message(),
              ::testing::HasSubstr("f(donate(a), donate(a))"));
}

TEST(PjRtStreamExecutorClientTest, DonateWithControlDependency) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  auto literal = LiteralUtil::CreateR2({{1, 2, 3}, {4, 5, 6}});
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(literal, client->memory_spaces()[0],
                                    /*device_layout=*/nullptr));

  auto [promise, future] = MakePromise<>();
  auto blocked_buffer =
      std::move(*(buffer->DonateWithControlDependency(future)));
  EXPECT_TRUE(buffer->IsDeleted());

  buffer.reset();
  absl::Mutex mu;
  auto result_literal = std::make_shared<Literal>(
      ShapeUtil::DeviceShapeToHostShape(blocked_buffer->on_device_shape()));
  bool got_literal = false;
  blocked_buffer->ToLiteral(result_literal.get()).OnReady([&](absl::Status s) {
    absl::MutexLock l(mu);
    TF_ASSERT_OK(s);
    got_literal = true;
  });
  blocked_buffer.reset();

  EXPECT_FALSE(got_literal);

  promise.Set();
  EXPECT_TRUE(future.IsReady());

  {
    absl::MutexLock l(mu);
    mu.Await(absl::Condition(&got_literal));
  }

  TF_ASSERT_OK(literal_comparison::Equal(literal, *result_literal));
}

TEST(PjRtStreamExecutorClientTest, ExecuteWithInputError) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                          GetClient());
  Shape shape = xla::ShapeUtil::MakeScalarShape(F32);
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> in_buffer,
      client->CreateErrorBuffer(
          absl::InternalError("test error"), shape,
          *client->addressable_devices()[0]->default_memory_space()));

  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> executable,
      ToyExecutable(*client, shape, [](XlaBuilder& builder) {}));

  // Call Execute with the error buffer.
  ExecuteOptions options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> result,
      executable->Execute({{in_buffer.get(), in_buffer.get()}}, options));
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0].size(), 2);

  for (const auto& buf : result[0]) {
    EXPECT_EQ(buf->on_device_shape(), shape);
    EXPECT_THAT(buf->GetReadyFuture().Await(),
                absl_testing::StatusIs(absl::StatusCode::kInternal,
                                       HasSubstr("test error")));
  }
}

TEST(PjRtStreamExecutorClientTest, CopiesDoNotAccumulateSourceUsageEvents) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       GetClientWithDevices(2));
  auto literal = LiteralUtil::CreateR1<float>({1, 2, 3, 4});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src,
      client->BufferFromHostLiteral(literal, client->memory_spaces()[0],
                                    /*device_layout=*/nullptr));

  auto* common_src = dynamic_cast<CommonPjRtBuffer*>(src.get());
  ASSERT_NE(common_src, nullptr);

  // Each copy adds a usage event to `src` before its stream is known.
  constexpr int kNumCopies = 100;
  for (int i = 0; i < kNumCopies; ++i) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> dst,
                         src->CopyToMemorySpace(client->memory_spaces()[1]));
    ASSERT_OK(dst->GetReadyFuture().Await());
    // The source usage event is fulfilled after the destination's definition
    // event, so wait for it as well.
    auto hold =
        common_src->GetBufferWithHold(CommonPjRtBuffer::ScopedHold::kUsage);
    ASSERT_OK(hold.status());
    ASSERT_OK(hold.buffer()->BlockForOperationsToComplete(src->memory_space()));
  }

  auto hold =
      common_src->GetBufferWithHold(CommonPjRtBuffer::ScopedHold::kUsage);
  ASSERT_OK(hold.status());
  EXPECT_LE(hold.buffer()->usage_events().size(), 8);
}

TEST(PjRtStreamExecutorClientTest, DeserializeAndDump) {
  tsl::Env* env = tsl::Env::Default();
  EXPECT_TRUE(env);
  Shape shape = xla::ShapeUtil::MakeScalarShape(F32);
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                          GetClient());
  std::string compile_dump_dir;
  EXPECT_TRUE(env->LocalTempFilename(&compile_dump_dir));
  CompileOptions compile_options;
  compile_options.executable_build_options.mutable_debug_options()
      ->set_xla_dump_to(compile_dump_dir);
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> executable,
      ToyExecutable(
          *client, shape, [](XlaBuilder& builder) {}, compile_options));
  std::string compile_dump_name, compile_dump_contents;
  {
    std::vector<std::string> matches;
    TF_ASSERT_OK(env->GetMatchingPaths(
        tsl::io::JoinPath(compile_dump_dir, "*after_optimizations.txt"),
        &matches));
    EXPECT_THAT(matches, testing::SizeIs(1));
    compile_dump_name = std::move(matches.front());
    TF_ASSERT_OK(
        tsl::ReadFileToString(env, compile_dump_name, &compile_dump_contents));
  }
  TF_ASSERT_OK_AND_ASSIGN(std::string serialized,
                          executable->SerializeExecutable());
  std::string deserialize_dump_dir;
  EXPECT_TRUE(env->LocalTempFilename(&deserialize_dump_dir));
  EXPECT_NE(compile_dump_dir, deserialize_dump_dir);
  CompileOptions deserialize_options;
  deserialize_options.executable_build_options.mutable_debug_options()
      ->set_xla_dump_to(deserialize_dump_dir);
  LoadOptions load_options;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> reloaded_executable,
      client->LoadSerializedExecutable(serialized, deserialize_options,
                                       load_options));
  std::string deserialize_dump_name, deserialize_dump_contents;
  {
    std::vector<std::string> matches;
    TF_ASSERT_OK(env->GetMatchingPaths(
        tsl::io::JoinPath(deserialize_dump_dir, "*after_optimizations.txt"),
        &matches));
    EXPECT_THAT(matches, testing::SizeIs(1));
    deserialize_dump_name = std::move(matches.front());
    TF_ASSERT_OK(tsl::ReadFileToString(env, deserialize_dump_name,
                                       &deserialize_dump_contents));
  }
  EXPECT_EQ(compile_dump_contents, deserialize_dump_contents);
}

// Appends extra flags to any pre-existing `XLA_FLAGS` (such as
// `--xla_force_host_platform_device_count=2`) and restores the previous value
// on scope exit.
class ScopedXlaFlags {
 public:
  explicit ScopedXlaFlags(absl::string_view extra_flags) {
    if (const char* existing = std::getenv("XLA_FLAGS"); existing != nullptr) {
      previous_ = existing;
    }
    std::string combined = absl::StrCat(
        previous_.value_or(""), previous_.has_value() ? " " : "", extra_flags);
    Apply(combined);
  }

  ~ScopedXlaFlags() { Apply(previous_); }

  ScopedXlaFlags(const ScopedXlaFlags&) = delete;
  ScopedXlaFlags& operator=(const ScopedXlaFlags&) = delete;
  ScopedXlaFlags(ScopedXlaFlags&&) = delete;
  ScopedXlaFlags& operator=(ScopedXlaFlags&&) = delete;

 private:
  static void Apply(std::optional<absl::string_view> value) {
    ResetFlagValues();
    if (value.has_value()) {
      tsl::setenv("XLA_FLAGS", std::string(*value).c_str(), /*overwrite=*/1);
    } else {
      tsl::unsetenv("XLA_FLAGS");
    }
    int* pargc = nullptr;
    std::vector<char*>* pargv = nullptr;
    ResetFlagsFromEnvForTesting("XLA_FLAGS", &pargc, &pargv);
    ParseDebugOptionFlagsFromEnv(/*reset_envvar=*/true);
  }

  std::optional<std::string> previous_;
};

TEST(PjRtStreamExecutorClientTest,
     DeserializeAndGetOrLoadExecutableAppliesRuntimeFlags) {
  tsl::Env* env = tsl::Env::Default();
  std::string compile_dump_dir;
  std::string compile_env_dump_dir;
  std::string serve_dump_dir;
  ASSERT_TRUE(env->LocalTempFilename(&compile_dump_dir));
  ASSERT_TRUE(env->LocalTempFilename(&compile_env_dump_dir));
  ASSERT_TRUE(env->LocalTempFilename(&serve_dump_dir));

  Shape shape = xla::ShapeUtil::MakeScalarShape(F32);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client, GetClient());
  ASSERT_OK_AND_ASSIGN(const PjRtTopologyDescription* topology,
                       client->GetTopologyDescription());

  CompileOptions compile_options;
  DebugOptions* build_debug_options =
      compile_options.executable_build_options.mutable_debug_options();
  build_debug_options->set_xla_dump_to(compile_dump_dir);
  build_debug_options->set_xla_gpu_experimental_nccl_window_symmetric(false);
  build_debug_options->set_xla_gpu_experimental_explicit_launch_ordering(false);
  build_debug_options->set_xla_gpu_execution_warn_stuck_timeout("45s");
  build_debug_options->set_xla_gpu_execution_terminate_timeout("123s");
  build_debug_options->set_xla_gpu_device_execution_warn_stuck_timeout("90s");
  build_debug_options->set_xla_gpu_device_execution_terminate_timeout("456s");
  build_debug_options->set_xla_gpu_execution_progress_tracking(7);
  build_debug_options->set_xla_gpu_executable_warn_stuck_timeout_seconds(99);
  build_debug_options->set_xla_gpu_executable_terminate_timeout_seconds(199);
  // Mirror real AOT compilation where `env_option_overrides` remain serialized
  // alongside `debug_options`.
  compile_options.env_option_overrides = {
      {"xla_llvm_enable_alias_scope_metadata", false},
      {"xla_dump_to", compile_env_dump_dir},
      {"xla_gpu_experimental_nccl_window_symmetric", false},
      {"xla_gpu_experimental_explicit_launch_ordering", false},
      {"xla_gpu_execution_warn_stuck_timeout", std::string("65s")},
      {"xla_gpu_execution_terminate_timeout", std::string("789s")},
      {"xla_gpu_device_execution_warn_stuck_timeout", std::string("110s")},
      {"xla_gpu_device_execution_terminate_timeout", std::string("890s")},
      {"xla_gpu_execution_progress_tracking", int64_t{42}},
      {"xla_gpu_executable_warn_stuck_timeout_seconds", int64_t{77}},
      {"xla_gpu_executable_terminate_timeout_seconds", int64_t{177}},
  };
  ASSERT_THAT(compile_options.ApplyAllOptionOverrides(), absl_testing::IsOk());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> executable,
      ToyExecutable(
          *client, shape, [](XlaBuilder& builder) {}, compile_options));
  ASSERT_OK_AND_ASSIGN(std::string serialized,
                       executable->SerializeExecutable());

  // Overlay serving flags, enabling sticky-enable flags and omitting
  // `xla_gpu_device_execution_terminate_timeout` so it takes the serving
  // default (`"inf"`).
  ScopedXlaFlags scoped_flags(
      absl::StrCat("--xla_dump_to=", serve_dump_dir,
                   " --xla_gpu_experimental_nccl_window_symmetric=true"
                   " --xla_gpu_experimental_explicit_launch_ordering=true"
                   " --xla_gpu_execution_warn_stuck_timeout=150s"
                   " --xla_gpu_execution_terminate_timeout=300s"
                   " --xla_gpu_device_execution_warn_stuck_timeout=250s"
                   " --xla_gpu_execution_progress_tracking=5"
                   " --xla_gpu_executable_warn_stuck_timeout=15"
                   " --xla_gpu_executable_terminate_timeout=45"));

  ASSERT_OK_AND_ASSIGN(tsl::RCReference<StreamExecutorExecutable> deserialized,
                       StreamExecutorExecutable::Deserialize(
                           riegeli::StringReader<>(serialized), *topology,
                           /*options=*/std::nullopt));

  // Serialize -> Deserialize(std::nullopt) -> Serialize preserves the
  // serialized compile options and `env_option_overrides` unchanged.
  ASSERT_OK_AND_ASSIGN(std::string reserialized,
                       deserialized->SerializeExecutable());
  ASSERT_OK_AND_ASSIGN(ExecutableAndOptionsProto serialized_proto,
                       SerializedGpuExecutableFromString(serialized));
  ASSERT_OK_AND_ASSIGN(ExecutableAndOptionsProto reserialized_proto,
                       SerializedGpuExecutableFromString(reserialized));
  EXPECT_THAT(reserialized_proto.compile_options(),
              EqualsProto(serialized_proto.compile_options()));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<LocalExecutable> local_executable,
                       deserialized->GetOrLoadExecutable(
                           xla::ClientLibrary::LocalClientOrDie()));
  // Stored `compile_options_` retain the serialized compile-time values.
  EXPECT_EQ(deserialized->compile_options()
                .executable_build_options.debug_options()
                .xla_gpu_execution_terminate_timeout(),
            "789s");

  // Loaded build options apply serving flags while preserving non-runtime
  // compile-time overrides.
  const DebugOptions& load_debug_options =
      local_executable->build_options().debug_options();
  EXPECT_FALSE(load_debug_options.xla_llvm_enable_alias_scope_metadata());
  EXPECT_EQ(load_debug_options.xla_dump_to(), serve_dump_dir);
  EXPECT_TRUE(load_debug_options.xla_gpu_experimental_nccl_window_symmetric());
  EXPECT_TRUE(
      load_debug_options.xla_gpu_experimental_explicit_launch_ordering());
  EXPECT_EQ(load_debug_options.xla_gpu_execution_warn_stuck_timeout(), "150s");
  EXPECT_EQ(load_debug_options.xla_gpu_execution_terminate_timeout(), "300s");
  EXPECT_EQ(load_debug_options.xla_gpu_device_execution_warn_stuck_timeout(),
            "250s");
  EXPECT_EQ(load_debug_options.xla_gpu_device_execution_terminate_timeout(),
            "inf");
  EXPECT_EQ(load_debug_options.xla_gpu_execution_progress_tracking(), 5);
  EXPECT_EQ(load_debug_options.xla_gpu_executable_warn_stuck_timeout_seconds(),
            15);
  EXPECT_EQ(load_debug_options.xla_gpu_executable_terminate_timeout_seconds(),
            45);
}

TEST(PjRtStreamExecutorClientTest,
     DeserializeWithoutBuildDebugOptionsAppliesRuntimeFlags) {
  Shape shape = xla::ShapeUtil::MakeScalarShape(F32);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client, GetClient());
  ASSERT_OK_AND_ASSIGN(const PjRtTopologyDescription* topology,
                       client->GetTopologyDescription());

  // 1) Neither `debug_options` nor `env_option_overrides` serialized: stored
  // `debug_options` stays unset and `LocalClient::Load` reads serving flags.
  CompileOptions empty_options;
  ASSERT_FALSE(empty_options.executable_build_options.has_debug_options());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> empty_exec,
      ToyExecutable(*client, shape, [](XlaBuilder& builder) {}, empty_options));
  ASSERT_OK_AND_ASSIGN(std::string serialized_empty,
                       empty_exec->SerializeExecutable());

  // 2) Only `env_option_overrides` serialized (no `debug_options`): non-runtime
  // overrides stay intact while timeout/progress fields come from serving
  // flags.
  CompileOptions env_only_options;
  env_only_options.env_option_overrides = {
      {"xla_llvm_enable_alias_scope_metadata", false},
      {"xla_gpu_execution_terminate_timeout", std::string("789s")},
      {"xla_gpu_execution_progress_tracking", int64_t{42}},
  };
  ASSERT_FALSE(env_only_options.executable_build_options.has_debug_options());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> env_only_exec,
      ToyExecutable(
          *client, shape, [](XlaBuilder& builder) {}, env_only_options));
  ASSERT_OK_AND_ASSIGN(std::string serialized_env_only,
                       env_only_exec->SerializeExecutable());

  ScopedXlaFlags scoped_flags("--xla_gpu_execution_terminate_timeout=240s");

  ASSERT_OK_AND_ASSIGN(
      tsl::RCReference<StreamExecutorExecutable> deserialized_empty,
      StreamExecutorExecutable::Deserialize(
          riegeli::StringReader<>(serialized_empty), *topology,
          /*options=*/std::nullopt));
  EXPECT_FALSE(deserialized_empty->compile_options()
                   .executable_build_options.has_debug_options());
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<LocalExecutable> loaded_empty,
                       deserialized_empty->GetOrLoadExecutable(
                           xla::ClientLibrary::LocalClientOrDie()));
  EXPECT_FALSE(loaded_empty->build_options().has_debug_options());

  ASSERT_OK_AND_ASSIGN(
      tsl::RCReference<StreamExecutorExecutable> deserialized_env_only,
      StreamExecutorExecutable::Deserialize(
          riegeli::StringReader<>(serialized_env_only), *topology,
          /*options=*/std::nullopt));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<LocalExecutable> loaded_env_only,
                       deserialized_env_only->GetOrLoadExecutable(
                           xla::ClientLibrary::LocalClientOrDie()));
  ASSERT_TRUE(loaded_env_only->build_options().has_debug_options());
  const DebugOptions& loaded_env_debug_options =
      loaded_env_only->build_options().debug_options();
  EXPECT_FALSE(loaded_env_debug_options.xla_llvm_enable_alias_scope_metadata());
  EXPECT_EQ(loaded_env_debug_options.xla_gpu_execution_terminate_timeout(),
            "240s");
  EXPECT_EQ(loaded_env_debug_options.xla_gpu_execution_progress_tracking(), 0);
}

TEST(PjRtStreamExecutorClientTest,
     DeserializeWithExplicitOptionsAppliesRuntimeFlags) {
  Shape shape = xla::ShapeUtil::MakeScalarShape(F32);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client, GetClient());
  ASSERT_OK_AND_ASSIGN(const PjRtTopologyDescription* topology,
                       client->GetTopologyDescription());

  CompileOptions compile_options;
  compile_options.executable_build_options.mutable_debug_options()
      ->set_xla_gpu_execution_terminate_timeout("123s");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> executable,
      ToyExecutable(
          *client, shape, [](XlaBuilder& builder) {}, compile_options));
  ASSERT_OK_AND_ASSIGN(std::string serialized,
                       executable->SerializeExecutable());

  ScopedXlaFlags scoped_flags(
      "--xla_gpu_execution_terminate_timeout=999s "
      "--xla_gpu_execution_progress_tracking=9");

  CompileOptions load_options;
  load_options.env_option_overrides = {
      {"xla_llvm_enable_alias_scope_metadata", false},
      {"xla_gpu_execution_terminate_timeout", std::string("300s")},
      {"xla_gpu_execution_progress_tracking", int64_t{5}},
  };
  ASSERT_OK_AND_ASSIGN(tsl::RCReference<StreamExecutorExecutable> deserialized,
                       StreamExecutorExecutable::Deserialize(
                           riegeli::StringReader<>(serialized), *topology,
                           std::move(load_options)));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<LocalExecutable> local_executable,
                       deserialized->GetOrLoadExecutable(
                           xla::ClientLibrary::LocalClientOrDie()));
  // Stored `compile_options_` retain the passed-in values while loaded build
  // options uniformly overlay runtime flags.
  EXPECT_EQ(deserialized->compile_options()
                .executable_build_options.debug_options()
                .xla_gpu_execution_terminate_timeout(),
            "300s");
  const DebugOptions& load_debug_options =
      local_executable->build_options().debug_options();
  EXPECT_FALSE(load_debug_options.xla_llvm_enable_alias_scope_metadata());
  EXPECT_EQ(load_debug_options.xla_gpu_execution_terminate_timeout(), "999s");
  EXPECT_EQ(load_debug_options.xla_gpu_execution_progress_tracking(), 9);
}

TEST(PjRtStreamExecutorClientTest, ExecutePortableRemoteDevice) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                          GetClient());
  Shape shape = xla::ShapeUtil::MakeScalarShape(F32);
  ASSERT_FALSE(client->addressable_devices().empty());
  auto* device0 = client->addressable_devices().front();
  TF_ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                          device0->default_memory_space());
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->CreateUninitializedBuffer(shape, memory_space));

  CompileOptions compile_options;
  compile_options.compile_portable_executable = true;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> executable,
      ToyExecutable(
          *client, shape, [](XlaBuilder& builder) {}, compile_options));

  auto remote_device = MakePjRtStreamExecutorDevice(
      1, /*is_addressable=*/false, /*local_device_id=*/-1,
      /*process_index=*/1, /*process_index_in_partition=*/1,
      /*partition_index=*/0, "cpu");
  remote_device->SetClient(client.get());

  ExecuteOptions options;
  auto result_or = executable->ExecutePortable({buffer.get(), buffer.get()},
                                               remote_device.get(), options);
  EXPECT_THAT(result_or.status(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     HasSubstr("not addressable")));
}

TEST(PjRtStreamExecutorClientTest, MakeAllocationReadyEventAsync) {
  TF_ASSERT_OK_AND_ASSIGN(auto client, GetClient());
  ASSERT_FALSE(client->addressable_devices().empty());
  auto* device0 = client->addressable_devices().front();
  TF_ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                          device0->default_memory_space());

  std::vector<int32_t> data(1024);
  std::iota(data.begin(), data.end(), 100);
  TF_ASSERT_OK_AND_ASSIGN(
      auto buffer, client->BufferFromHostBuffer(
                       data.data(), S32, {1024}, /*byte_strides=*/std::nullopt,
                       PjRtClient::HostBufferSemantics::kImmutableZeroCopy,
                       []() {}, memory_space, /*device_layout=*/nullptr));
  TF_ASSERT_OK(buffer->GetReadyFuture().Await());
  Shape shape = buffer->on_device_shape();
  TF_ASSERT_OK_AND_ASSIGN(auto result,
                          client->CreateAliasBuffer(shape, memory_space));
  std::unique_ptr<PjRtBuffer> unfulfilled_buffer = std::move(result.first);
  auto fulfill_callback = std::move(result.second);

  auto* common_buffer =
      static_cast<xla::CommonPjRtBuffer*>(unfulfilled_buffer.get());
  auto hold = common_buffer->GetBufferWithHold(
      xla::CommonPjRtBuffer::ScopedHold::kUsage);
  ASSERT_TRUE(hold.ok());
  auto unfulfilled_raw_buffer = hold.buffer()->raw_buffer();

  TF_ASSERT_OK_AND_ASSIGN(
      auto slice, unfulfilled_raw_buffer->Slice(0, 128 * sizeof(int32_t)));
  TF_ASSERT_OK_AND_ASSIGN(auto slice_ready_event,
                          slice->MakeAllocationReadyEvent());

  // Since the parent buffer is not yet fulfilled, the event must NOT be ready
  // yet.
  EXPECT_FALSE(slice_ready_event.async_value()->IsAvailable());

  // Fulfill the buffer.
  TF_ASSERT_OK(std::move(fulfill_callback)(buffer.get()));

  // Await the slice event.
  tsl::BlockUntilReady(slice_ready_event.async_value());
  EXPECT_TRUE(slice_ready_event.async_value()->IsConcrete());
  if (auto* error = slice_ready_event.async_value()->GetErrorIfPresent()) {
    ASSERT_OK(*error);
  }
}

// Regression test for the two-phase launch barrier: when any device's Prepare
// fails, no device may proceed to ExecuteLaunch. Before the fix, a device
// whose Prepare succeeded could observe `failed == 0` (because a failing peer
// had passed the preparing==0 barrier but not yet written `failed`) and enter
// ExecuteLaunch; with a real cross-device collective that device then hangs
// at the rendezvous waiting for a peer that never arrives. The test asserts
// the invariant directly (zero ExecuteLaunch calls) rather than via a hang,
// so it needs no collective. PjRtStreamExecutorClient is the production
// client with supports_two_phase_launch()==true, so Host-backed SE devices
// exercise the real barrier path without accelerator hardware.
TEST(PjRtStreamExecutorClientTest, TwoPhaseExecutePrepareFailureSkipsLaunch) {
  constexpr int kNumDevices = 2;
  // The pre-fix race is schedule-dependent (it fires only when a succeeding
  // device is last to the barrier), so repeat with the failing device
  // alternating. On Host-SE each iteration is microseconds.
  constexpr int kIterations = 50;

  ASSERT_OK_AND_ASSIGN(auto client, GetClientWithDevices(kNumDevices));
  ASSERT_TRUE(client->supports_two_phase_launch());

  Shape shape = ShapeUtil::MakeScalarShape(F32);
  // CheckBufferCompatibilities rejects this on the failing device — different
  // on-device size from the compiled scalar parameter.
  Shape wrong_shape = ShapeUtil::MakeShape(F32, {2});

  CompileOptions compile_options;
  compile_options.executable_build_options.set_num_replicas(kNumDevices);
  DeviceAssignment assignment(kNumDevices, /*computation_count=*/1);
  for (int i = 0; i < kNumDevices; ++i) {
    assignment(i, 0) = i;
  }
  compile_options.executable_build_options.set_device_assignment(assignment);
  ASSERT_OK_AND_ASSIGN(
      auto executable,
      ToyExecutable(*client, shape, [](XlaBuilder&) {}, compile_options));
  ASSERT_EQ(executable->addressable_devices().size(), kNumDevices);

  std::atomic<int> launch_calls{0};
  tensorflow::down_cast<CommonPjRtLoadedExecutable*>(executable.get())
      ->SetExecuteLaunchHookForTesting([&](PjRtDevice*) {
        launch_calls.fetch_add(1, std::memory_order_relaxed);
      });

  std::vector<std::unique_ptr<PjRtBuffer>> ok_bufs(kNumDevices);
  std::vector<std::unique_ptr<PjRtBuffer>> wrong_bufs(kNumDevices);
  for (int d = 0; d < kNumDevices; ++d) {
    ASSERT_OK_AND_ASSIGN(
        PjRtMemorySpace * mem,
        client->addressable_devices()[d]->default_memory_space());
    ASSERT_OK_AND_ASSIGN(ok_bufs[d],
                         client->CreateUninitializedBuffer(shape, mem));
    ASSERT_OK_AND_ASSIGN(wrong_bufs[d],
                         client->CreateUninitializedBuffer(wrong_shape, mem));
  }

  absl::Notification done;
  absl::Status last_result;
  std::unique_ptr<tsl::Thread> t(tsl::Env::Default()->StartThread(
      tsl::ThreadOptions(), "TwoPhaseExecute", [&] {
        for (int i = 0; i < kIterations; ++i) {
          int failing = i % kNumDevices;
          std::vector<std::vector<PjRtBuffer*>> args(kNumDevices);
          for (int d = 0; d < kNumDevices; ++d) {
            PjRtBuffer* b =
                (d == failing) ? wrong_bufs[d].get() : ok_bufs[d].get();
            args[d] = {b, b};
          }
          ExecuteOptions options;
          last_result = executable->Execute(args, options).status();
          if (last_result.ok()) {
            break;
          }
        }
        done.Notify();
      }));
  if (!done.WaitForNotificationWithTimeout(absl::Seconds(60))) {
    // Leak the tsl::Thread rather than block in its join-on-destruct
    // destructor. Use LOG(FATAL) to immediately terminate the process on
    // timeout rather than returning via FAIL(). This prevents returning from
    // the test function and unwinding the stack frame, which would cause a
    // stack use-after-free when the detached background thread accesses local
    // stack variables.
    (void)t.release();
    LOG(FATAL)
        << "Execute() did not return within 60s with one device's Prepare "
           "failing; two-phase barrier exit path is wedged.";
  }
  t.reset();
  EXPECT_FALSE(last_result.ok()) << last_result;
  // The load-bearing assertion: with any Prepare failure, no device reaches
  // phase 2. On a regressed barrier this count is nonzero for some schedule.
  EXPECT_EQ(launch_calls.load(), 0)
      << "ExecuteLaunch was reached on " << launch_calls.load()
      << " device(s) across " << kIterations
      << " iterations despite a peer Prepare failure; the two-phase barrier "
         "let a succeeding device past before the failure was recorded.";
}

TEST(PjRtStreamExecutorClientTest, CrossHostSendBuffersCleanupAfterFailure) {
  ASSERT_OK_AND_ASSIGN(auto client,
                       GetClientWithDevices(/*num_addressable_devices=*/1,
                                            /*num_non_addressable_devices=*/1));

  Shape shape = ShapeUtil::MakeShape(S32, {256});
  std::vector<int32_t> data(256, 1);
  auto* memory_space = client->memory_spaces()[0];

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer0,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          /*memory_space=*/memory_space,
          /*device_layout=*/nullptr));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer1,
      client->BufferFromHostBuffer(
          data.data(), shape.element_type(), shape.dimensions(),
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
          /*memory_space=*/memory_space,
          /*device_layout=*/nullptr));

  TF_ASSERT_OK(buffer0->GetReadyFuture().Await());
  TF_ASSERT_OK(buffer1->GetReadyFuture().Await());

  // Delete buffer1 so that AcquireScopedRawBuffer fails on it mid-loop in
  // CrossHostSendBuffers.
  buffer1->Delete();

  std::vector<PjRtBuffer*> buffers = {buffer0.get(), buffer1.get()};
  std::vector<GlobalDeviceId> dst_device_ids = {GlobalDeviceId(1),
                                                GlobalDeviceId(1)};
  std::vector<CrossHostTransferKey> transfer_keys = {CrossHostTransferKey(0),
                                                     CrossHostTransferKey(1)};

  EXPECT_THAT(
      client->CrossHostSendBuffers(buffers, dst_device_ids, transfer_keys),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  // Verify buffer0 can be deleted cleanly without hanging on unfulfilled usage
  // event promise.
  buffer0->Delete();
  EXPECT_TRUE(buffer0->IsDeleted());
}

TEST(PjRtStreamExecutorClientTest, CrossHostReceiveBuffersCleanupAfterFailure) {
  ASSERT_OK_AND_ASSIGN(auto client,
                       GetClientWithDevices(/*num_addressable_devices=*/1,
                                            /*num_non_addressable_devices=*/1));

  Shape valid_shape = ShapeUtil::MakeShapeWithDescendingLayout(S32, {256});
  Shape invalid_shape = ShapeUtil::MakeTupleShape({});
  std::vector<Shape> shapes = {valid_shape, invalid_shape};
  std::vector<GlobalDeviceId> src_device_ids = {GlobalDeviceId(1),
                                                GlobalDeviceId(1)};
  std::vector<CrossHostTransferKey> transfer_keys = {CrossHostTransferKey(0),
                                                     CrossHostTransferKey(1)};

  // Iteration 0 succeeds in DefineBuffer, iteration 1 fails mid-loop.
  // Buffers created in iteration 0 must be destroyed without deadlocking on
  // unfulfilled definition event.
  EXPECT_THAT(
      client->CrossHostReceiveBuffers(client->addressable_devices()[0], shapes,
                                      src_device_ids, transfer_keys),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(PjRtStreamExecutorClientTest,
     UpdateCompileOptionsUsesLocalDeviceStateExecutorDeviceOrdinal) {
  LocalClient* local_client = xla::ClientLibrary::LocalClientOrDie();
  ASSERT_OK_AND_ASSIGN(se::Platform * platform,
                       PlatformUtil::GetPlatform("Host"));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor0,
                       platform->ExecutorForDevice(0));

  // Create two virtual LocalDeviceStates (logical device IDs 0 and 5) that both
  // share physical executor 0. Logical device ID 5 is greater than or equal to
  // `local_client->backend().stream_executors().size()`.
  constexpr int kVirtualDeviceId = 5;
  ASSERT_GE(kVirtualDeviceId,
            local_client->backend().stream_executors().size());

  std::vector<std::unique_ptr<LocalDeviceState>> local_device_states;
  local_device_states.push_back(std::make_unique<LocalDeviceState>(
      executor0, local_client, LocalDeviceState::kSynchronous,
      /*max_inflight_computations=*/32, /*allow_event_reuse=*/false,
      /*use_callback_stream=*/false, /*device_ordinal=*/0));
  local_device_states.push_back(std::make_unique<LocalDeviceState>(
      executor0, local_client, LocalDeviceState::kSynchronous,
      /*max_inflight_computations=*/32, /*allow_event_reuse=*/false,
      /*use_callback_stream=*/false, /*device_ordinal=*/kVirtualDeviceId));

  PjRtStreamExecutorRawClient raw_client(
      CpuId(), std::move(local_device_states),
      /*allocator=*/nullptr, local_client,
      /*host_memory_allocator=*/nullptr,
      /*should_stage_host_to_device_transfers=*/false,
      MakeUnboundedAsyncWorkRunner("pjrt_async_work_runner",
                                   {/*stack_size=*/512 * 1024}),
      executor0);

  std::shared_ptr<const PjRtTopologyDescription> topology =
      CreateCpuTopologyDescription(kVirtualDeviceId + 1);

  CompileOptions options;
  options.executable_build_options.set_device_ordinal(kVirtualDeviceId);
  DeviceAssignment assignment(/*replica_count=*/1, /*computation_count=*/1);
  assignment(0, 0) = kVirtualDeviceId;
  options.executable_build_options.set_device_assignment(assignment);

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<DeviceAssignment> result_assignment,
                       raw_client.UpdateCompileOptions(
                           /*process_index=*/0, *topology, &options,
                           /*lookup_addressable_devices=*/true));
  ASSERT_NE(result_assignment, nullptr);
  EXPECT_EQ(options.executable_build_options.device_ordinal(),
            executor0->device_ordinal());
}

class FailingHostMemoryAllocator : public HostMemoryAllocator {
 public:
  absl_nullable OwnedPtr Allocate(size_t size,
                                  const AllocateOptions& options) override {
    return nullptr;
  }
};

TEST(PjRtStreamExecutorClientTest,
     ToDeviceLayoutReturnsResourceExhaustedOnAllocatorFailure) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       GetClient(CudaId(), CudaName(),
                                 /*should_stage_host_to_device_transfers=*/true,
                                 std::make_unique<FailingHostMemoryAllocator>(),
                                 LinearizeThrottler::Options{}));

  Shape shape = ShapeUtil::MakeShapeWithDenseLayout(S32, {256}, {0});
  std::vector<int32_t> data(256, 1);
  EXPECT_THAT(client->GetPjRtHostMemoryForDeviceManager()->ToDeviceLayout(
                  data.data(), data.size() * sizeof(int32_t), shape, shape),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST(PjRtStreamExecutorClientTest,
     StagedBufferFromHostBufferSyncReturnsResourceExhaustedOnAllocatorFailure) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       GetClient(CudaId(), CudaName(),
                                 /*should_stage_host_to_device_transfers=*/true,
                                 std::make_unique<FailingHostMemoryAllocator>(),
                                 LinearizeThrottler::Options{}));
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];

  std::vector<int32_t> data(256, 1);
  bool on_done_called = false;
  EXPECT_THAT(client->BufferFromHostBuffer(
                  data.data(), S32, {256}, /*byte_strides=*/std::nullopt,
                  PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
                  [&]() { on_done_called = true; }, memory_space,
                  /*device_layout=*/nullptr),
              StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_FALSE(on_done_called);
}

TEST(
    PjRtStreamExecutorClientTest,
    SmallStagedBufferFromHostBufferReturnsResourceExhaustedOnAllocatorFailure) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       GetClient(CudaId(), CudaName(),
                                 /*should_stage_host_to_device_transfers=*/true,
                                 std::make_unique<FailingHostMemoryAllocator>(),
                                 LinearizeThrottler::Options{}));
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];

  std::vector<int32_t> data(256, 1);
  bool on_done_called = false;
  EXPECT_THAT(
      client->BufferFromHostBuffer(
          data.data(), S32, {256}, /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
          [&]() { on_done_called = true; }, memory_space,
          /*device_layout=*/nullptr),
      StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_FALSE(on_done_called);
}

TEST(PjRtStreamExecutorClientTest,
     AsyncStagedBufferFromHostBufferPropagatesAllocatorFailure) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       GetClient(CudaId(), CudaName(),
                                 /*should_stage_host_to_device_transfers=*/true,
                                 std::make_unique<FailingHostMemoryAllocator>(),
                                 LinearizeThrottler::Options{}));
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];

  // Large staged transfer (> 512 KiB) allocates on the worker thread.
  std::vector<int32_t> large_data(256 * 1024, 2);
  absl::Notification large_done;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> large_buf,
      client->BufferFromHostBuffer(
          large_data.data(), S32, {static_cast<int64_t>(large_data.size())},
          /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
          [&]() { large_done.Notify(); }, memory_space,
          /*device_layout=*/nullptr));
  large_done.WaitForNotification();
  EXPECT_THAT(large_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST(PjRtStreamExecutorClientTest,
     ToLiteralReturnsResourceExhaustedOnAllocatorFailure) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       GetClient(CudaId(), CudaName(),
                                 /*should_stage_host_to_device_transfers=*/true,
                                 std::make_unique<FailingHostMemoryAllocator>(),
                                 LinearizeThrottler::Options{}));
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> device_buf,
                       client->CreateUninitializedBuffer(
                           ShapeUtil::MakeShape(S32, {256}), memory_space));
  EXPECT_THAT(device_buf->ToLiteral().Await(),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST(PjRtStreamExecutorClientTest,
     CrossClientCopyToMemorySpacePropagatesAllocatorFailure) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CommonPjRtClient> src_client,
      GetClient(CudaId(), CudaName(),
                /*should_stage_host_to_device_transfers=*/false));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> dst_client,
                       GetClient(CudaId(), CudaName(),
                                 /*should_stage_host_to_device_transfers=*/true,
                                 std::make_unique<FailingHostMemoryAllocator>(),
                                 LinearizeThrottler::Options{}));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buf,
      src_client->CreateUninitializedBuffer(ShapeUtil::MakeShape(S32, {256}),
                                            src_client->memory_spaces()[0]));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> copied_buf,
      src_buf->CopyToMemorySpace(dst_client->memory_spaces()[0]));
  EXPECT_THAT(copied_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

struct ReadyD2dStreamSplitCase {
  int num_d2d_streams;
  double fraction;
  int expected_ready;
};

class ReadyD2dStreamSplitTest
    : public ::testing::TestWithParam<ReadyD2dStreamSplitCase> {};

TEST_P(ReadyD2dStreamSplitTest, SplitsStreams) {
  const ReadyD2dStreamSplitCase& tc = GetParam();
  SCOPED_TRACE(
      absl::StrFormat("n=%d fraction=%v", tc.num_d2d_streams, tc.fraction));
  LocalClient* local_client = ClientLibrary::LocalClientOrDie();
  ASSERT_OK_AND_ASSIGN(se::Platform * platform,
                       PlatformUtil::GetPlatform("Host"));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  EXPECT_EQ(LocalDeviceState::ComputeNumReadyD2dStreams(tc.num_d2d_streams,
                                                        tc.fraction),
            tc.expected_ready);

  LocalDeviceState::StreamOptions stream_options{
      .priority = std::nullopt,
      .num_device_to_host_streams = 1,
      .num_device_to_device_streams = tc.num_d2d_streams,
      .ready_d2d_stream_fraction = tc.fraction,
  };
  LocalDeviceState state(executor, local_client, LocalDeviceState::kSynchronous,
                         /*max_inflight_computations=*/1,
                         /*allow_event_reuse=*/false,
                         /*use_callback_stream=*/false,
                         /*device_ordinal=*/0, stream_options);

  ASSERT_EQ(state.num_ready_d2d_streams(), tc.expected_ready);
  std::vector<se::Stream*> all_streams = state.GetDeviceToDeviceStreams();
  ASSERT_EQ(all_streams.size(), tc.num_d2d_streams);

  const int num_waiting = tc.num_d2d_streams - tc.expected_ready;
  for (int i = 0; i < 2 * num_waiting; ++i) {
    EXPECT_EQ(state.GetDeviceToDeviceStream(),
              all_streams[tc.expected_ready + (i % num_waiting)]);
  }
  if (tc.expected_ready == 0) {
    EXPECT_THAT(all_streams, ::testing::Contains(state.GetReadyCopyStream()));
  } else {
    for (int i = 0; i < 2 * tc.expected_ready; ++i) {
      EXPECT_EQ(state.GetReadyCopyStream(), all_streams[i % tc.expected_ready]);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Cases, ReadyD2dStreamSplitTest,
    ::testing::Values(
        ReadyD2dStreamSplitCase{4, 0.0, 0}, ReadyD2dStreamSplitCase{4, 0.1, 1},
        ReadyD2dStreamSplitCase{4, 0.25, 1}, ReadyD2dStreamSplitCase{4, 0.5, 2},
        ReadyD2dStreamSplitCase{4, 1.0, 3}, ReadyD2dStreamSplitCase{1, 0.25, 0},
        ReadyD2dStreamSplitCase{1, 1.0, 0}, ReadyD2dStreamSplitCase{4, -0.5, 0},
        ReadyD2dStreamSplitCase{4, std::numeric_limits<double>::quiet_NaN(),
                                0}));

absl::StatusOr<PjRtRawBufferRef> MakeRawBufferWithValues(
    CommonPjRtClient& client, PjRtMemorySpace* memory_space,
    absl::Span<const int32_t> values) {
  const int64_t num_elements = values.size();
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<PjRtBuffer> buffer,
      client.BufferFromHostBuffer(
          values.data(), S32, {num_elements}, /*byte_strides=*/std::nullopt,
          PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space,
          /*device_layout=*/nullptr));
  ABSL_RETURN_IF_ERROR(buffer->GetReadyFuture().Await());
  return PjRtRawBuffer::CreateRawAliasOfBuffer(buffer.get());
}

TEST(PjRtStreamExecutorClientTest,
     SlicedDeviceRawBufferCopyRawDeviceToHostReadsSlice) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client, GetClient());
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];
  ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef raw_buffer,
      MakeRawBufferWithValues(*client, memory_space, {10, 20, 30, 40}));
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef slice,
                       raw_buffer->Slice(sizeof(int32_t), 2 * sizeof(int32_t)));

  std::vector<int32_t> slice_read(2, 0);
  EXPECT_OK(slice
                ->CopyRawDeviceToHost(slice_read.data(), /*offset=*/0,
                                      2 * sizeof(int32_t))
                .Await());

  EXPECT_THAT(slice_read, ElementsAre(20, 30));
}

TEST(PjRtStreamExecutorClientTest,
     SlicedDeviceRawBufferCopyRawHostToDeviceWritesOnlySubslice) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client, GetClient());
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];
  ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef raw_buffer,
      MakeRawBufferWithValues(*client, memory_space, {10, 20, 30, 40}));
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef slice,
                       raw_buffer->Slice(sizeof(int32_t), 2 * sizeof(int32_t)));

  int32_t replacement = 99;
  EXPECT_OK(slice
                ->CopyRawHostToDevice(&replacement, /*offset=*/sizeof(int32_t),
                                      sizeof(int32_t))
                .Await());

  std::vector<int32_t> parent_read(4, 0);
  EXPECT_OK(raw_buffer
                ->CopyRawDeviceToHost(parent_read.data(), /*offset=*/0,
                                      4 * sizeof(int32_t))
                .Await());
  EXPECT_THAT(parent_read, ElementsAre(10, 20, 99, 40));
}

TEST(PjRtStreamExecutorClientTest,
     SlicedDeviceRawBufferCopyRawHostToDeviceRejectsOutOfBounds) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client, GetClient());
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];
  ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef raw_buffer,
      MakeRawBufferWithValues(*client, memory_space, {10, 20, 30, 40}));
  constexpr int64_t kSliceSize = 2 * sizeof(int32_t);
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef slice,
                       raw_buffer->Slice(sizeof(int32_t), kSliceSize));

  std::vector<int32_t> payload = {100, 200, 300};
  EXPECT_THAT(slice->CopyRawHostToDeviceAndReturnEvent(
                  payload.data(), /*offset=*/sizeof(int32_t), kSliceSize),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(slice->CopyRawHostToDeviceAndReturnEvent(
                  payload.data(), /*offset=*/0, 3 * sizeof(int32_t)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(slice->CopyRawHostToDeviceAndReturnEvent(
                  payload.data(), /*offset=*/kSliceSize, sizeof(int32_t)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(slice->CopyRawHostToDeviceAndReturnEvent(
                  payload.data(), /*offset=*/-1, sizeof(int32_t)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(slice->CopyRawHostToDeviceAndReturnEvent(
                  payload.data(), /*offset=*/0, /*transfer_size=*/-1),
              StatusIs(absl::StatusCode::kInvalidArgument));

  std::vector<int32_t> parent_read(4, 0);
  EXPECT_OK(raw_buffer
                ->CopyRawDeviceToHost(parent_read.data(), /*offset=*/0,
                                      4 * sizeof(int32_t))
                .Await());
  EXPECT_THAT(parent_read, ElementsAre(10, 20, 30, 40));
}

TEST(PjRtStreamExecutorClientTest,
     SlicedDeviceRawBufferCopyRawDeviceToHostRejectsOutOfBounds) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client, GetClient());
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];
  ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef raw_buffer,
      client->AllocateRawBuffer(memory_space, 4 * sizeof(int32_t),
                                /*retry_on_oom=*/false, {}));
  constexpr int64_t kSliceSize = 2 * sizeof(int32_t);
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef slice,
                       raw_buffer->Slice(sizeof(int32_t), kSliceSize));

  std::vector<int32_t> dst(3, 0);
  EXPECT_THAT(slice->CopyRawDeviceToHostAndReturnEvent(
                  dst.data(), /*offset=*/sizeof(int32_t), kSliceSize),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(slice->CopyRawDeviceToHostAndReturnEvent(dst.data(), /*offset=*/0,
                                                       3 * sizeof(int32_t)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(slice->CopyRawDeviceToHostAndReturnEvent(
                  dst.data(), /*offset=*/kSliceSize, sizeof(int32_t)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(slice->CopyRawDeviceToHostAndReturnEvent(
                  dst.data(), /*offset=*/-1, sizeof(int32_t)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(slice->CopyRawDeviceToHostAndReturnEvent(dst.data(), /*offset=*/0,
                                                       /*transfer_size=*/-1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(dst, ElementsAre(0, 0, 0));
}

TEST(PjRtStreamExecutorClientTest,
     DelayedSlicedDeviceRawBufferCopyRawDeviceToHostWaitsForFulfillment) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client, GetClient());
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];
  ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef backing_raw,
      MakeRawBufferWithValues(*client, memory_space, {10, 20, 30, 40}));

  PjRtRawBufferRef channel_raw;
  PjRtFulfillAliasRawBufferCallbackRef fulfill_cb;
  ASSERT_OK_AND_ASSIGN(std::tie(channel_raw, fulfill_cb),
                       client->raw_client()->CreateRawBufferChannel(
                           memory_space->ToCApiPtr(), 4 * sizeof(int32_t)));
  ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef slice,
      channel_raw->Slice(sizeof(int32_t), 2 * sizeof(int32_t)));

  std::vector<int32_t> dst(2, 0);
  Future<> read_future =
      slice->CopyRawDeviceToHost(dst.data(), /*offset=*/0, 2 * sizeof(int32_t));
  EXPECT_FALSE(read_future.IsReady());

  ASSERT_OK(PjRtFulfillAliasRawBufferCallbackInterface::FulfillBuffer(
      std::move(fulfill_cb), std::move(backing_raw)));
  EXPECT_OK(read_future.Await());
  EXPECT_THAT(dst, ElementsAre(20, 30));
}

TEST(PjRtStreamExecutorClientTest,
     DelayedSlicedDeviceRawBufferCopyRawHostToDeviceWaitsForFulfillment) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client, GetClient());
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];
  ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef backing_raw,
      MakeRawBufferWithValues(*client, memory_space, {10, 20, 30, 40}));

  PjRtRawBufferRef channel_raw;
  PjRtFulfillAliasRawBufferCallbackRef fulfill_cb;
  ASSERT_OK_AND_ASSIGN(std::tie(channel_raw, fulfill_cb),
                       client->raw_client()->CreateRawBufferChannel(
                           memory_space->ToCApiPtr(), 4 * sizeof(int32_t)));
  ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef slice,
      channel_raw->Slice(sizeof(int32_t), 2 * sizeof(int32_t)));

  std::vector<int32_t> src = {77, 88};
  Future<> write_future =
      slice->CopyRawHostToDevice(src.data(), /*offset=*/0, 2 * sizeof(int32_t));
  EXPECT_FALSE(write_future.IsReady());

  ASSERT_OK(PjRtFulfillAliasRawBufferCallbackInterface::FulfillBuffer(
      std::move(fulfill_cb), backing_raw));
  EXPECT_OK(write_future.Await());

  std::vector<int32_t> parent_read(4, 0);
  EXPECT_OK(backing_raw
                ->CopyRawDeviceToHost(parent_read.data(), /*offset=*/0,
                                      4 * sizeof(int32_t))
                .Await());
  EXPECT_THAT(parent_read, ElementsAre(10, 77, 88, 40));
}

TEST(PjRtStreamExecutorClientTest,
     DelayedSlicedDeviceRawBufferCopyRawPropagatesChannelError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client, GetClient());
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];

  PjRtRawBufferRef channel_raw;
  PjRtFulfillAliasRawBufferCallbackRef fulfill_cb;
  ASSERT_OK_AND_ASSIGN(std::tie(channel_raw, fulfill_cb),
                       client->raw_client()->CreateRawBufferChannel(
                           memory_space->ToCApiPtr(), 4 * sizeof(int32_t)));
  ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef slice,
      channel_raw->Slice(sizeof(int32_t), 2 * sizeof(int32_t)));

  std::vector<int32_t> pending_dst(2, 0);
  Future<> pending_d2h = slice->CopyRawDeviceToHost(
      pending_dst.data(), /*offset=*/0, 2 * sizeof(int32_t));
  std::vector<int32_t> pending_src = {1, 2};
  Future<> pending_h2d = slice->CopyRawHostToDevice(
      pending_src.data(), /*offset=*/0, 2 * sizeof(int32_t));
  EXPECT_FALSE(pending_d2h.IsReady());
  EXPECT_FALSE(pending_h2d.IsReady());

  PjRtFulfillAliasRawBufferCallbackInterface::FulfillError(
      std::move(fulfill_cb), absl::InternalError("channel failed"));

  EXPECT_THAT(pending_d2h.Await(), StatusIs(absl::StatusCode::kInternal,
                                            HasSubstr("channel failed")));
  EXPECT_THAT(pending_h2d.Await(), StatusIs(absl::StatusCode::kInternal,
                                            HasSubstr("channel failed")));
}

TEST(PjRtStreamExecutorClientTest,
     DelayedSlicedDeviceRawBufferCopyRawPropagatesDependencyError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client, GetClient());
  PjRtMemorySpace* memory_space = client->memory_spaces()[0];

  // Leave the channel unfulfilled to mirror a failed execution whose delayed
  // output allocation is never constructed.
  PjRtRawBufferRef channel_raw;
  PjRtFulfillAliasRawBufferCallbackRef fulfill_cb;
  ASSERT_OK_AND_ASSIGN(std::tie(channel_raw, fulfill_cb),
                       client->raw_client()->CreateRawBufferChannel(
                           memory_space->ToCApiPtr(), 4 * sizeof(int32_t)));
  ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef slice,
      channel_raw->Slice(sizeof(int32_t), 2 * sizeof(int32_t)));

  PjRtDeviceEventPromiseRef dep_promise;
  PjRtDeviceEventRef dep_event;
  ASSERT_OK_AND_ASSIGN(
      std::tie(dep_promise, dep_event),
      client->CreateLinkedEventPromise(memory_space, "test_dep"));

  std::vector<int32_t> buf(2, 0);
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef d2h_event,
      slice->CopyRawDeviceToHostAndReturnEvent(
          buf.data(), /*offset=*/0, 2 * sizeof(int32_t), {dep_event}));
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef h2d_event,
      slice->CopyRawHostToDeviceAndReturnEvent(
          buf.data(), /*offset=*/0, 2 * sizeof(int32_t), {dep_event}));

  dep_promise.SetError(absl::InternalError("exec failed"));

  tsl::BlockUntilReady(d2h_event.async_value());
  tsl::BlockUntilReady(h2d_event.async_value());
  EXPECT_THAT(d2h_event.GetErrorIfPresent(),
              Optional(StatusIs(absl::StatusCode::kInternal,
                                HasSubstr("exec failed"))));
  EXPECT_THAT(h2d_event.GetErrorIfPresent(),
              Optional(StatusIs(absl::StatusCode::kInternal,
                                HasSubstr("exec failed"))));

  // Clean up the channel after verifying neither transfer waited on it, since
  // RawSEDeviceMemory::CreateSlice holds a ref to the parent in AndThen.
  PjRtFulfillAliasRawBufferCallbackInterface::FulfillError(
      std::move(fulfill_cb), absl::CancelledError("test teardown"));
}

TEST(PjRtStreamExecutorClientTest,
     DelayedSlicedPinnedHostRawBufferCopyRawPropagatesDependencyError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       GetClientWithPinnedHost());
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * pinned_space,
                       client->addressable_devices()[0]->memory_space_by_kind(
                           PinnedHostMemorySpace::kKind));

  PjRtRawBufferRef channel_raw;
  PjRtFulfillAliasRawBufferCallbackRef fulfill_cb;
  ASSERT_OK_AND_ASSIGN(std::tie(channel_raw, fulfill_cb),
                       client->raw_client()->CreateRawBufferChannel(
                           pinned_space->ToCApiPtr(), 4 * sizeof(int32_t)));
  ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef slice,
      channel_raw->Slice(sizeof(int32_t), 2 * sizeof(int32_t)));

  PjRtDeviceEventPromiseRef dep_promise;
  PjRtDeviceEventRef dep_event;
  ASSERT_OK_AND_ASSIGN(
      std::tie(dep_promise, dep_event),
      client->CreateLinkedEventPromise(pinned_space, "test_dep"));

  std::vector<int32_t> buf(2, 0);
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef d2h_event,
      slice->CopyRawDeviceToHostAndReturnEvent(
          buf.data(), /*offset=*/0, 2 * sizeof(int32_t), {dep_event}));
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef h2d_event,
      slice->CopyRawHostToDeviceAndReturnEvent(
          buf.data(), /*offset=*/0, 2 * sizeof(int32_t), {dep_event}));

  dep_promise.SetError(absl::InternalError("pinned exec failed"));

  tsl::BlockUntilReady(d2h_event.async_value());
  tsl::BlockUntilReady(h2d_event.async_value());
  EXPECT_THAT(d2h_event.GetErrorIfPresent(),
              Optional(StatusIs(absl::StatusCode::kInternal,
                                HasSubstr("pinned exec failed"))));
  EXPECT_THAT(h2d_event.GetErrorIfPresent(),
              Optional(StatusIs(absl::StatusCode::kInternal,
                                HasSubstr("pinned exec failed"))));

  PjRtFulfillAliasRawBufferCallbackInterface::FulfillError(
      std::move(fulfill_cb), absl::CancelledError("test teardown"));
}

TEST(PjRtStreamExecutorClientTest,
     DelayedSlicedPinnedHostRawBufferCopyRawDeviceToHostWaitsForFulfillment) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       GetClientWithPinnedHost());
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * pinned_space,
                       client->addressable_devices()[0]->memory_space_by_kind(
                           PinnedHostMemorySpace::kKind));
  ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef backing_raw,
      MakeRawBufferWithValues(*client, pinned_space, {10, 20, 30, 40}));

  PjRtRawBufferRef channel_raw;
  PjRtFulfillAliasRawBufferCallbackRef fulfill_cb;
  ASSERT_OK_AND_ASSIGN(std::tie(channel_raw, fulfill_cb),
                       client->raw_client()->CreateRawBufferChannel(
                           pinned_space->ToCApiPtr(), 4 * sizeof(int32_t)));
  ASSERT_OK_AND_ASSIGN(
      PjRtRawBufferRef slice,
      channel_raw->Slice(sizeof(int32_t), 2 * sizeof(int32_t)));

  std::vector<int32_t> dst(2, 0);
  Future<> read_future =
      slice->CopyRawDeviceToHost(dst.data(), /*offset=*/0, 2 * sizeof(int32_t));
  EXPECT_FALSE(read_future.IsReady());

  ASSERT_OK(PjRtFulfillAliasRawBufferCallbackInterface::FulfillBuffer(
      std::move(fulfill_cb), std::move(backing_raw)));
  EXPECT_OK(read_future.Await());
  EXPECT_THAT(dst, ElementsAre(20, 30));
}

}  // namespace
}  // namespace xla
