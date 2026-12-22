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

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/runtime/gpu_executable.h"
#include "xla/backends/gpu/runtime/rng_get_and_update_state_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/tests/gpu_pjrt_codegen_test.h"
#include "xla/executable_run_options.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/executable.h"
#include "xla/service/hlo_runner_interface.h"
#include "xla/service/service_executable_run_options.h"
#include "xla/service/shaped_buffer.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

absl::uint128 LiteralToUint128(const Literal& literal) {
  return absl::MakeUint128(literal.Get<uint64_t>({1}),
                           literal.Get<uint64_t>({0}));
}

void ExpectExactCounterSteps(absl::Span<const absl::uint128> observed,
                             absl::uint128 start, uint64_t delta) {
  std::vector<absl::uint128> sorted(observed.begin(), observed.end());
  absl::c_sort(sorted);
  for (size_t i = 0; i < sorted.size(); ++i) {
    EXPECT_EQ(sorted[i], start + i * absl::uint128(delta)) << "step " << i;
  }
}

bool SupportsFusionCommandBuffers(const se::DeviceDescription& device_info) {
  if (device_info.gpu_compute_capability().IsOneAPI()) {
    return false;
  }
  if (device_info.gpu_compute_capability().IsCuda()) {
    const se::SemanticVersion runtime = device_info.runtime_version();
    const se::SemanticVersion driver = device_info.driver_version();
    if ((runtime > se::SemanticVersion{0, 0, 0} &&
         runtime < se::SemanticVersion{12, 3, 0}) ||
        (driver > se::SemanticVersion{0, 0, 0} &&
         driver < se::SemanticVersion{12, 3, 0})) {
      return false;
    }
  }
  return true;
}

int CountThunksOfKind(const GpuExecutable& gpu_exec, Thunk::Kind kind) {
  int count = 0;
  for (const std::unique_ptr<Thunk>& top : gpu_exec.thunk_executor().thunks()) {
    top->Walk([&](const Thunk* thunk) {
      if (thunk->kind() == kind) {
        ++count;
      }
    });
  }
  return count;
}

// Defers synchronous device deallocations until destruction (after callers
// synchronize all streams) so overlapping ExecuteAsyncOnStream calls neither
// reuse nor block on in flight temporary or output buffers.
class AsyncAddressAllocator : public se::StreamExecutorAddressAllocator {
 public:
  using se::StreamExecutorAddressAllocator::StreamExecutorAddressAllocator;

  ~AsyncAddressAllocator() override {
    for (auto& [device_ordinal, mem] : deferred_) {
      se::StreamExecutorAddressAllocator::Deallocate(device_ordinal, mem)
          .IgnoreError();
    }
  }

  absl::Status Deallocate(int device_ordinal,
                          se::DeviceAddressBase mem) override {
    if (!mem.is_null()) {
      absl::MutexLock lock(mu_);
      deferred_.emplace_back(device_ordinal, mem);
    }
    return absl::OkStatus();
  }

  bool AllowsAsynchronousDeallocation() const override { return true; }

 private:
  absl::Mutex mu_;
  std::vector<std::pair<int, se::DeviceAddressBase>> deferred_
      ABSL_GUARDED_BY(mu_);
};

using RngGetAndUpdateStateTest = GpuPjRtCodegenTest;

TEST_F(RngGetAndUpdateStateTest, EmitsSharedThunkWithoutDeviceKernels) {
  constexpr absl::string_view kSingleOpHlo = R"hlo(
    HloModule SingleRngState
    ENTRY main {
      ROOT s = u64[2]{0} rng-get-and-update-state(), delta=131072
    }
  )hlo";

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(kSingleOpHlo));
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> compiled,
                         CompileToExecutable(std::move(module),
                                             /*run_optimization_passes=*/true));
    const auto* gpu_exec = dynamic_cast<const GpuExecutable*>(compiled.get());
    ASSERT_NE(gpu_exec, nullptr);
    ASSERT_EQ(gpu_exec->GetAllocations().size(), 1);
    EXPECT_TRUE(gpu_exec->GetAllocations()[0]->maybe_live_out());
    EXPECT_TRUE(gpu_exec->binary().empty());
    EXPECT_EQ(CountThunksOfKind(*gpu_exec, Thunk::kRngGetAndUpdateState), 1);
    EXPECT_EQ(CountThunksOfKind(*gpu_exec, Thunk::kKernel), 0);
  }

  // Repeated runs advance the executable's counter; a second executable is
  // isolated.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> mod_a,
                       ParseAndReturnVerifiedModule(kSingleOpHlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> mod_b,
                       ParseAndReturnVerifiedModule(kSingleOpHlo));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OpaqueExecutable> exec_a,
      CreateExecutable(std::move(mod_a), /*run_hlo_passes=*/true));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OpaqueExecutable> exec_b,
      CreateExecutable(std::move(mod_b), /*run_hlo_passes=*/true));
  for (uint64_t run = 0; run < 3; ++run) {
    ASSERT_OK_AND_ASSIGN(Literal result,
                         test_runner().ExecuteWithExecutable(
                             exec_a.get(), absl::Span<const Literal>{}));
    EXPECT_EQ(LiteralToUint128(result),
              RngState::kInitialValue + run * 131072ULL);
  }
  ASSERT_OK_AND_ASSIGN(Literal isolated,
                       test_runner().ExecuteWithExecutable(
                           exec_b.get(), absl::Span<const Literal>{}));
  EXPECT_EQ(LiteralToUint128(isolated), RngState::kInitialValue);

  // Multiple ops in one module share one RngState.
  constexpr absl::string_view kMultiOpHlo = R"hlo(
    HloModule MultiRngState
    ENTRY main {
      first = u64[2]{0} rng-get-and-update-state(), delta=131072
      second = u64[2]{0} rng-get-and-update-state(), delta=65536
      ROOT out = (u64[2]{0}, u64[2]{0}) tuple(first, second)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> multi_mod,
                       ParseAndReturnVerifiedModule(kMultiOpHlo));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OpaqueExecutable> multi_exec,
      CreateExecutable(std::move(multi_mod), /*run_hlo_passes=*/true));
  for (uint64_t run = 0; run < 2; ++run) {
    ASSERT_OK_AND_ASSIGN(Literal result,
                         test_runner().ExecuteWithExecutable(
                             multi_exec.get(), absl::Span<const Literal>{}));
    std::vector<Literal> parts = result.DecomposeTuple();
    ASSERT_EQ(parts.size(), 2);
    const absl::uint128 a = LiteralToUint128(parts[0]);
    const absl::uint128 b = LiteralToUint128(parts[1]);
    const absl::uint128 base =
        RngState::kInitialValue + run * (131072ULL + 65536ULL);
    if (a == base) {
      EXPECT_EQ(b, base + 131072ULL);
    } else {
      EXPECT_EQ(b, base);
      EXPECT_EQ(a, base + 65536ULL);
    }
  }
}

TEST_F(RngGetAndUpdateStateTest, WhileLoopCarriesIntoHighWord) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule RngStateCarryLoop
    cond {
      s = (s32[], u64[2]{0}) parameter(0)
      i = s32[] get-tuple-element(s), index=0
      limit = s32[] constant(4)
      ROOT lt = pred[] compare(i, limit), direction=LT
    }
    body {
      s = (s32[], u64[2]{0}) parameter(0)
      i = s32[] get-tuple-element(s), index=0
      curr = u64[2]{0} rng-get-and-update-state(), delta=8070450532247928832
      one = s32[] constant(1)
      next = s32[] add(i, one)
      ROOT out = (s32[], u64[2]{0}) tuple(next, curr)
    }
    ENTRY main {
      zero = s32[] constant(0)
      init = u64[2]{0} constant({0, 0})
      s0 = (s32[], u64[2]{0}) tuple(zero, init)
      res = (s32[], u64[2]{0}) while(s0), condition=cond, body=body
      ROOT last = u64[2]{0} get-tuple-element(res), index=1
    }
  )hlo";
  constexpr uint64_t kDelta = 8070450532247928832ULL;  // 0x7000000000000000

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OpaqueExecutable> exec,
      CreateExecutable(std::move(module), /*run_hlo_passes=*/true));

  for (uint64_t run = 0; run < 2; ++run) {
    ASSERT_OK_AND_ASSIGN(Literal result,
                         test_runner().ExecuteWithExecutable(
                             exec.get(), absl::Span<const Literal>{}));
    const absl::uint128 expected =
        RngState::kInitialValue + (run * 4 + 3) * absl::uint128(kDelta);
    EXPECT_EQ(LiteralToUint128(result), expected);
    EXPECT_GT(absl::Uint128High64(expected), 0ULL);
  }
}

TEST_F(RngGetAndUpdateStateTest,
       ConditionalAdvancesTakenBranchAndSplitsCommandBuffers) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule ConditionalRngState
    true_branch {
      x = f32[16]{0} parameter(0)
      s = u64[2]{0} rng-get-and-update-state(), delta=100
      y = f32[16]{0} add(x, x)
      ROOT out = (u64[2]{0}, f32[16]{0}) tuple(s, y)
    }
    false_branch {
      x = f32[16]{0} parameter(0)
      s = u64[2]{0} rng-get-and-update-state(), delta=10000
      y = f32[16]{0} multiply(x, x)
      ROOT out = (u64[2]{0}, f32[16]{0}) tuple(s, y)
    }
    ENTRY main {
      take = pred[] parameter(0)
      x = f32[16]{0} parameter(1)
      pre = f32[16]{0} add(x, x)
      res = (u64[2]{0}, f32[16]{0}) conditional(take, pre, pre),
        true_computation=true_branch, false_computation=false_branch
      s = u64[2]{0} get-tuple-element(res), index=0
      v = f32[16]{0} get-tuple-element(res), index=1
      post = f32[16]{0} negate(v)
      ROOT out = (u64[2]{0}, f32[16]{0}) tuple(s, post)
    }
  )hlo";

  auto enable_cmd_buffers = [](DebugOptions& opts) {
    opts.set_xla_gpu_graph_min_graph_size(1);
    if (!absl::c_linear_search(opts.xla_gpu_enable_command_buffer(),
                               DebugOptions::CONDITIONAL)) {
      opts.add_xla_gpu_enable_command_buffer(DebugOptions::CONDITIONAL);
    }
  };

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> inspect_mod,
                         ParseAndReturnVerifiedModule(kHlo));
    enable_cmd_buffers(inspect_mod->mutable_config().mutable_debug_options());
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> compiled,
                         CompileToExecutable(std::move(inspect_mod),
                                             /*run_optimization_passes=*/true));
    const auto* gpu_exec = dynamic_cast<const GpuExecutable*>(compiled.get());
    ASSERT_NE(gpu_exec, nullptr);
    EXPECT_EQ(CountThunksOfKind(*gpu_exec, Thunk::kRngGetAndUpdateState), 2);
    EXPECT_EQ(CountThunksOfKind(*gpu_exec, Thunk::kConditional), 1);
    if (SupportsFusionCommandBuffers(device_description())) {
      EXPECT_GE(CountThunksOfKind(*gpu_exec, Thunk::kCommandBuffer), 2);
    }
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  enable_cmd_buffers(module->mutable_config().mutable_debug_options());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OpaqueExecutable> exec,
      CreateExecutable(std::move(module), /*run_hlo_passes=*/true));

  Literal x = LiteralUtil::CreateR1<float>(std::vector<float>(16, 1.5f));
  absl::uint128 expected = RngState::kInitialValue;
  for (bool take_true : {true, false, false, true}) {
    Literal pred = LiteralUtil::CreateR0<bool>(take_true);
    ASSERT_OK_AND_ASSIGN(Literal result, test_runner().ExecuteWithExecutable(
                                             exec.get(), {&pred, &x}));
    std::vector<Literal> parts = result.DecomposeTuple();
    ASSERT_EQ(parts.size(), 2);
    EXPECT_EQ(LiteralToUint128(parts[0]), expected);
    EXPECT_FLOAT_EQ(parts[1].Get<float>({0}), take_true ? -6.0f : -9.0f);
    expected += take_true ? uint64_t{100} : uint64_t{10000};
  }
}

TEST_F(RngGetAndUpdateStateTest,
       RepeatedRngSubcomputationCallsWithFixedSeedProduceDistinctDraws) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule RepeatedRngSubcomputation
    draw {
      low = f32[] constant(0.0)
      high = f32[] constant(1.0)
      ROOT r = f32[64]{0} rng(low, high), distribution=rng_uniform
    }
    ENTRY main {
      d0 = f32[64]{0} call(), to_apply=draw,
        frontend_attributes={inlineable="false"}
      d1 = f32[64]{0} call(), to_apply=draw,
        frontend_attributes={inlineable="false"}
      ROOT out = (f32[64]{0}, f32[64]{0}) tuple(d0, d1)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      CompileToExecutable(std::move(module), /*run_optimization_passes=*/true));
  ASSERT_OK_AND_ASSIGN(
      se::Platform * platform,
      se::PlatformManager::PlatformWithId(stream_executor_platform_id()));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());
  se::StreamExecutorAddressAllocator allocator(executor);

  std::vector<std::array<float, 64>> draws;
  for (int run = 0; run < 2; ++run) {
    ExecutableRunOptions run_options;
    run_options.set_stream(stream.get());
    run_options.set_allocator(&allocator);
    run_options.set_device_ordinal(executor->device_ordinal());
    run_options.set_rng_seed(12345);
    run_options.set_run_id(RunId(run));
    ServiceExecutableRunOptions service_opts(run_options);
    ASSERT_OK_AND_ASSIGN(ExecutionOutput out,
                         executable->ExecuteAsyncOnStream(
                             &service_opts, std::vector<ExecutionInput>{}));
    for (int idx : {0, 1}) {
      std::array<float, 64> values = {};
      ASSERT_OK(stream->Memcpy(values.data(), out.Result().buffer({idx}),
                               sizeof(values)));
      ASSERT_OK(stream->BlockHostUntilDone());
      draws.push_back(values);
    }
  }
  for (size_t i = 0; i < draws.size(); ++i) {
    for (size_t j = i + 1; j < draws.size(); ++j) {
      EXPECT_NE(draws[i], draws[j]);
    }
  }
}

TEST_F(RngGetAndUpdateStateTest, StreamAnnotatedCallsShareCounter) {
  constexpr uint64_t kDelta = 65536ULL;
  constexpr absl::string_view kHlo = R"hlo(
    HloModule StreamAnnotatedRngState
    stream_a {
      s = u64[2]{0} rng-get-and-update-state(), delta=65536
      ROOT r = u64[1,2]{1,0} reshape(s)
    }
    stream_b {
      s = u64[2]{0} rng-get-and-update-state(), delta=65536
      ROOT r = u64[1,2]{1,0} reshape(s)
    }
    ENTRY main {
      a = u64[1,2]{1,0} call(), to_apply=stream_a,
        frontend_attributes={_xla_stream_annotation="1",inlineable="false"}
      b = u64[1,2]{1,0} call(), to_apply=stream_b,
        frontend_attributes={_xla_stream_annotation="2",inlineable="false"}
      c = u64[2]{0} rng-get-and-update-state(), delta=65536
      c2 = u64[1,2]{1,0} reshape(c)
      ROOT out = u64[3,2]{1,0} concatenate(a, b, c2), dimensions={0}
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OpaqueExecutable> exec,
      CreateExecutable(std::move(module), /*run_hlo_passes=*/true));

  std::vector<absl::uint128> observed;
  for (int run = 0; run < 4; ++run) {
    ASSERT_OK_AND_ASSIGN(Literal result,
                         test_runner().ExecuteWithExecutable(
                             exec.get(), absl::Span<const Literal>{}));
    for (int row = 0; row < 3; ++row) {
      observed.push_back(absl::MakeUint128(result.Get<uint64_t>({row, 1}),
                                           result.Get<uint64_t>({row, 0})));
    }
  }
  ExpectExactCounterSteps(observed, RngState::kInitialValue, kDelta);
}

TEST_F(RngGetAndUpdateStateTest,
       ConcurrentCallerStreamsAdvanceWithoutStalling) {
  constexpr uint64_t kDelta = 65536ULL;
  constexpr uint64_t kBias = 7ULL;
  constexpr absl::string_view kHlo = R"hlo(
    HloModule ConcurrentCallerStreamsRng
    ENTRY main {
      s = u64[2]{0} rng-get-and-update-state(), delta=65536
      bias = u64[2]{0} constant({7, 0})
      ROOT out = u64[2]{0} add(s, bias)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(
      se::Platform * platform,
      se::PlatformManager::PlatformWithId(stream_executor_platform_id()));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  constexpr int kNumStreams = 4;
  std::vector<std::unique_ptr<se::Stream>> streams(kNumStreams);
  for (int i = 0; i < kNumStreams; ++i) {
    ASSERT_OK_AND_ASSIGN(streams[i], executor->CreateStream());
  }
  AsyncAddressAllocator allocator(executor);
  auto make_opts = [&](se::Stream* stream, int run_id) {
    ExecutableRunOptions opts;
    opts.set_stream(stream);
    opts.set_allocator(&allocator);
    opts.set_device_ordinal(executor->device_ordinal());
    opts.set_run_id(RunId(run_id));
    return ServiceExecutableRunOptions(opts);
  };
  auto read_output =
      [&](se::Stream* stream,
          const ExecutionOutput& out) -> absl::StatusOr<absl::uint128> {
    std::array<uint64_t, 2> words = {};
    ABSL_RETURN_IF_ERROR(stream->Memcpy(words.data(), out.Result().root_buffer(),
                                   sizeof(words)));
    ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());
    return absl::MakeUint128(words[1], words[0]) - kBias;
  };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      CompileToExecutable(std::move(module), /*run_optimization_passes=*/true));

  // Warm up once so kernel module loading finishes before gating streams[0].
  ServiceExecutableRunOptions warm_opts = make_opts(streams[0].get(), 0);
  ASSERT_OK_AND_ASSIGN(ExecutionOutput warm_out,
                       executable->ExecuteAsyncOnStream(
                           &warm_opts, std::vector<ExecutionInput>{}));
  ASSERT_OK_AND_ASSIGN(absl::uint128 warm_state,
                       read_output(streams[0].get(), warm_out));
  EXPECT_EQ(warm_state, RngState::kInitialValue);

  // streams[1] executes and completes while streams[0] is blocked on a host
  // callback. Declare out0 and out1 before release_guard so streams[0] is
  // unblocked before their buffers are freed on any early return.
  absl::Notification entered;
  absl::Notification release;
  std::optional<ExecutionOutput> out0;
  std::optional<ExecutionOutput> out1;
  absl::Cleanup release_guard = [&]() {
    if (!release.HasBeenNotified()) {
      release.Notify();
    }
    streams[0]->BlockHostUntilDone().IgnoreError();
    streams[1]->BlockHostUntilDone().IgnoreError();
  };
  ASSERT_OK(streams[0]->DoHostCallback([&]() {
    entered.Notify();
    release.WaitForNotification();
  }));
  ServiceExecutableRunOptions opts0 = make_opts(streams[0].get(), 1);
  ASSERT_OK_AND_ASSIGN(out0, executable->ExecuteAsyncOnStream(
                                 &opts0, std::vector<ExecutionInput>{}));
  entered.WaitForNotification();

  ServiceExecutableRunOptions opts1 = make_opts(streams[1].get(), 2);
  ASSERT_OK_AND_ASSIGN(out1, executable->ExecuteAsyncOnStream(
                                 &opts1, std::vector<ExecutionInput>{}));
  ASSERT_OK(streams[1]->BlockHostUntilDone());
  release.Notify();
  ASSERT_OK(streams[0]->BlockHostUntilDone());

  ASSERT_OK_AND_ASSIGN(absl::uint128 state0,
                       read_output(streams[0].get(), *out0));
  ASSERT_OK_AND_ASSIGN(absl::uint128 state1,
                       read_output(streams[1].get(), *out1));
  EXPECT_EQ(state0, RngState::kInitialValue + kDelta);
  EXPECT_EQ(state1, RngState::kInitialValue + 2 * kDelta);

  // Concurrent host threads invoking ExecuteAsyncOnStream on separate streams.
  constexpr int kRunsPerThread = 16;
  std::vector<std::vector<ExecutionOutput>> outputs(kNumStreams);
  absl::Cleanup sync_streams = [&]() {
    for (const std::unique_ptr<se::Stream>& stream : streams) {
      stream->BlockHostUntilDone().IgnoreError();
    }
  };
  std::vector<absl::Status> statuses(kNumStreams, absl::OkStatus());
  absl::BlockingCounter ready(kNumStreams);
  absl::Notification start;
  {
    tsl::thread::ThreadPool pool(tsl::Env::Default(), "rng_caller_threads",
                                 kNumStreams);
    for (int t = 0; t < kNumStreams; ++t) {
      pool.Schedule([&, t]() {
        ready.DecrementCount();
        start.WaitForNotification();
        for (int i = 0; i < kRunsPerThread; ++i) {
          ServiceExecutableRunOptions w_opts =
              make_opts(streams[t].get(), 100 + t * kRunsPerThread + i);
          absl::StatusOr<ExecutionOutput> out =
              executable->ExecuteAsyncOnStream(&w_opts,
                                               std::vector<ExecutionInput>{});
          if (!out.ok()) {
            statuses[t] = out.status();
            return;
          }
          outputs[t].push_back(*std::move(out));
        }
      });
    }
    ready.Wait();
    start.Notify();
  }
  for (int t = 0; t < kNumStreams; ++t) {
    ASSERT_OK(statuses[t]);
    ASSERT_OK(streams[t]->BlockHostUntilDone());
  }

  std::vector<absl::uint128> observed;
  observed.reserve(kNumStreams * kRunsPerThread);
  for (const auto& thread_outs : outputs) {
    for (const ExecutionOutput& out : thread_outs) {
      ASSERT_OK_AND_ASSIGN(absl::uint128 val,
                           read_output(streams[0].get(), out));
      observed.push_back(val);
    }
  }
  ExpectExactCounterSteps(observed, RngState::kInitialValue + 3 * kDelta,
                          kDelta);
}

}  // namespace
}  // namespace xla::gpu
