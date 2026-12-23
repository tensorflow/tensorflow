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

#include "xla/backends/cpu/nanort/nanort_client.h"

#include <stdalign.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/base/config.h"  // IWYU pragma: keep
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/any_span.h"
#include "absl/types/span.h"
#include "xla/array2d.h"
#include "xla/backends/cpu/alignment.h"
#include "xla/backends/cpu/codegen/ir_compiler.h"
#include "xla/backends/cpu/codegen/shared_object_linker.h"
#include "xla/backends/cpu/nanort/nanort_executable.h"
#include "xla/backends/cpu/runtime/parallel_for_runner.h"
#include "xla/backends/cpu/runtime/shared_object_function_library.h"
#include "xla/custom_options.h"
#include "xla/ffi/execution_context.h"
#include "xla/ffi/ffi.h"
#include "xla/ffi/ffi_api.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/pjrt/c_api_client/pjrt_c_api_client.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/plugin/plugin_names.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "xla/runtime/device_id.h"
#include "xla/service/computation_placer.h"
#include "xla/service/cpu/cpu_aot_compilation_result.h"
#include "xla/service/cpu/cpu_executable.h"
#include "xla/service/cpu/executable.pb.h"
#include "xla/service/cpu/function_library_loader.h"
#include "xla/service/cpu/orc_function_library_loader.h"
#include "xla/service/cpu/shared_object_function_library_loader.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape_util.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/casts.h"

#ifdef ABSL_HAVE_MEMORY_SANITIZER
#include <sanitizer/msan_interface.h>
#endif

#define EIGEN_USE_THREADS

#include "Eigen/ThreadPool"
#include "unsupported/Eigen/CXX11/Tensor"

namespace xla::cpu {
namespace {

using Arguments = absl::InlinedVector<NanoRtExecutable::Argument, 8>;
using Results = absl::InlinedVector<NanoRtExecutable::Result, 8>;

enum class ExecutionMode {
  kJit,
  kAotOrc,
  kAotSharedObject,
};

absl::StatusOr<std::unique_ptr<NanoRtExecutable>> ExportAndReload(
    NanoRtClient& client, std::unique_ptr<NanoRtExecutable> executable,
    ExecutionMode mode) {
  if (mode == ExecutionMode::kJit) {
    return executable;
  }
  ABSL_ASSIGN_OR_RETURN(auto exported, client.Export(executable.get()));
  CompilationResultProto proto =
      absl::down_cast<CpuAotCompilationResult*>(exported.get())->proto();
  FunctionLibraryLoader loader = LoadFunctionLibraryWithOrc;
  if (mode == ExecutionMode::kAotSharedObject) {
    ABSL_ASSIGN_OR_RETURN(
        SharedObjectProto shared_object,
        LinkSharedObject(proto.object_files(),
                         absl::AnySpan<const std::string>(
                             proto.compiled_symbols(), &SymbolProto::name),
                         proto.target_machine_options().triple(),
                         /*allow_msan_symbols=*/IrCompiler::HostMsanEnabled()));
    *proto.mutable_shared_object() = std::move(shared_object);
    loader = LoadFunctionLibraryWithSharedObject;
  }
  return NanoRtExecutable::Create(std::move(proto), loader,
                                  executable->program_shape());
}

absl::StatusOr<std::unique_ptr<NanoRtExecutable>> GetExecutable(
    const XlaComputation& computation, ExecutionMode mode) {
  NanoRtClient client([mode](HloModuleConfig& config) {
    if (mode == ExecutionMode::kAotSharedObject) {
      config.mutable_debug_options().set_xla_cpu_aot_emit_shared_object(true);
    }
  });
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<NanoRtExecutable> executable,
                   client.Compile(computation));
  return ExportAndReload(client, std::move(executable), mode);
}

class NanoRtClientTest : public ::testing::TestWithParam<ExecutionMode> {
 protected:
  void SetUp() override {
    if (GetParam() == ExecutionMode::kAotSharedObject &&
        !SharedObjectFunctionLibrary::IsSupported()) {
      GTEST_SKIP()
          << "Shared objects are only supported on Linux x86-64 and aarch64";
    }
  }
};

TEST(NanoRtClientStandaloneTest, ManagedTempAlignment) {
  NanoRtExecutable::ManagedTemp<3> temp0(1);
  NanoRtExecutable::ManagedTemp<3> temp1(2);
  NanoRtExecutable::ManagedTemp<3> temp2(3);
  NanoRtExecutable::ManagedTemp<3> temp3(1024);

  EXPECT_EQ(reinterpret_cast<uintptr_t>(&temp0.data()[0]) % Align(), 0);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(&temp1.data()[0]) % Align(), 0);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(&temp2.data()[0]) % Align(), 0);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(&temp3.data()[0]) % Align(), 0);
}

template <size_t n>
void ExpectManagedTempSizeAndContents() {
  constexpr size_t sizes[] = {0, 1, 3, 7, 8, 63, 64, 65, 127, 128, 129};
  for (size_t size : sizes) {
    SCOPED_TRACE(size);
    NanoRtExecutable::ManagedTemp<n> temp(size);
    absl::Span<std::byte> bytes = temp.data();
    EXPECT_EQ(bytes.size(), size);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(bytes.data()) % Align(), 0);
    for (std::byte& byte : bytes) {
      byte = std::byte{0x42};
    }
    for (std::byte byte : bytes) {
      EXPECT_EQ(byte, std::byte{0x42});
    }
  }
}

TEST(NanoRtClientStandaloneTest, ManagedTempSizeAndContents) {
  ExpectManagedTempSizeAndContents<0>();
  ExpectManagedTempSizeAndContents<3>();
  ExpectManagedTempSizeAndContents<2 * Align()>();
}

TEST(NanoRtClientStandaloneTest, ManagedTempUnpoisonsStorageOnDestruction) {
  using Temp = NanoRtExecutable::ManagedTemp<3>;
  alignas(Temp) std::byte storage[sizeof(Temp)];
  Temp* temp = new (storage) Temp(3);
  temp->~Temp();
  // Writes to the former inline buffer must not encounter stale ASAN poison.
  volatile std::byte* bytes = storage;
  for (size_t i = 0; i < sizeof(storage); ++i) {
    bytes[i] = std::byte{0x42};
    std::byte byte = bytes[i];
    EXPECT_EQ(byte, std::byte{0x42});
  }
}

TEST_P(NanoRtClientTest, CompileAndRunScalarComputation) {
  constexpr absl::string_view hlo = R"(
    HloModule add

    ENTRY e {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT add = f32[] add(p0, p1)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  XlaComputation computation(module->ToProto());

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<NanoRtExecutable> executable,
                          GetExecutable(computation, GetParam()));

  // Storage for executable parameters and results.
  alignas(32) float p0_value = 1.0f;
  alignas(32) float p1_value = 2.0f;
  alignas(32) float r0_value = 0.0f;

  // Prepare executable parameters, results and temp storage.
  Arguments arguments = {{&p0_value, 1}, {&p1_value, 1}};
  Results results = {{&r0_value, 1}};

  auto event = executable->Execute(arguments, results);
  tsl::BlockUntilReady(event);

  ASSERT_TRUE(event.IsConcrete());
  EXPECT_EQ(r0_value, 3.0f);
}

TEST_P(NanoRtClientTest, CompileAndRunTupledComputation) {
  constexpr absl::string_view hlo = R"(
    HloModule add_and_mul

    ENTRY e {
      p = (f32[], f32[]) parameter(0)
      p0 = f32[] get-tuple-element(p), index=0
      p1 = f32[] get-tuple-element(p), index=1
      add = f32[] add(p0, p1)
      mul = f32[] multiply(p0, p1)
      ROOT add_and_mul = (f32[], f32[]) tuple(add, mul)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  XlaComputation computation(module->ToProto());

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<NanoRtExecutable> executable,
                          GetExecutable(computation, GetParam()));

  // Storage for executable parameters and results.
  alignas(32) float p0_value = 2.0f;
  alignas(32) float p1_value = 3.0f;
  alignas(32) float r0_value = 0.0f;
  alignas(32) float r1_value = 0.0f;

  // Prepare executable parameters, results and temp storage.
  Arguments arguments = {{&p0_value, 1}, {&p1_value, 1}};
  Results results = {{&r0_value, 1}, {&r1_value, 1}};
  NanoRtExecutable::ManagedTemp<32> temp(executable->temp_buffer_size());

  auto event = executable->Execute(arguments, results, temp);
  tsl::BlockUntilReady(event);

  ASSERT_TRUE(event.IsConcrete());
  EXPECT_EQ(r0_value, 5.0f);
  EXPECT_EQ(r1_value, 6.0f);
}

TEST_P(NanoRtClientTest, CompileAndRunConstantComputation) {
  absl::string_view hlo = R"(
    HloModule cst

    ENTRY e {
      ROOT cst = f32[] constant(42.0)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  XlaComputation computation(module->ToProto());

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<NanoRtExecutable> executable,
                          GetExecutable(computation, GetParam()));

  // Storage for executable results.
  alignas(32) float r0_value = 0.0f;

  // Prepare executable parameters, results and temp storage.
  Arguments arguments;
  Results results = {{&r0_value, 1}};

  auto event = executable->Execute(arguments, results);
  tsl::BlockUntilReady(event);

  ASSERT_TRUE(event.IsConcrete());
  EXPECT_EQ(r0_value, 42.0f);
}

TEST_P(NanoRtClientTest, CompileAndRunConditionalComputation) {
  absl::string_view hlo = R"(
    HloModule conditional

    %add (x: f32[]) -> f32[] {
      %p = f32[] parameter(0)
      ROOT %add = f32[] add(%p, %p)
    }

    %mul (x: f32[]) -> f32[] {
      %p = f32[] parameter(0)
      ROOT %mul = f32[] multiply(%p, %p)
    }

    ENTRY e {
      p0 = s32[] parameter(0)
      p1 = f32[] parameter(1)
      c0 = f32[] conditional(p0, p1, p1), branch_computations={%add, %mul}
      ROOT add = f32[] add(c0, c0)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  XlaComputation computation(module->ToProto());

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<NanoRtExecutable> executable,
                          GetExecutable(computation, GetParam()));

  // Storage for executable parameters and results.
  alignas(32) int32_t p0_value = 0;
  alignas(32) float p1_value = 2.0f;
  alignas(32) float r0_value = 0.0f;

  // Prepare executable parameters, results and temp storage.
  Arguments arguments = {{&p0_value, 1}, {&p1_value, 1}};
  Results results = {{&r0_value, 1}};
  NanoRtExecutable::ManagedTemp<32> temp(executable->temp_buffer_size());

  auto event = executable->Execute(arguments, results, temp);
  tsl::BlockUntilReady(event);

  ASSERT_TRUE(event.IsConcrete());
  EXPECT_EQ(r0_value, 8.0f);
}

TEST_P(NanoRtClientTest, HoistedWhileLoopReturningTuple) {
  constexpr absl::string_view hlo = R"(
    HloModule tuple_while

    body {
      state = (s32[], f32[4]) parameter(0)
      i = s32[] get-tuple-element(state), index=0
      x = f32[4] get-tuple-element(state), index=1
      next_i = s32[] add(i, s32[] constant(1))
      next_x = f32[4] add(x, x)
      ROOT next = (s32[], f32[4]) tuple(next_i, next_x)
    }

    cond {
      state = (s32[], f32[4]) parameter(0)
      i = s32[] get-tuple-element(state), index=0
      ROOT lt = pred[] compare(i, s32[] constant(3)), direction=LT
    }

    ENTRY e {
      p0 = f32[4] parameter(0)
      ROOT w = (s32[], f32[4]) while((s32[], f32[4]) tuple(
          s32[] constant(0), p0)), condition=cond, body=body
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(hlo));
  XlaComputation computation(module->ToProto());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<NanoRtExecutable> executable,
                       GetExecutable(computation, GetParam()));

  alignas(64) std::array<float, 4> in = {1.0f, 2.0f, 3.0f, 4.0f};
  alignas(64) int32_t out_i = 0;
  alignas(64) std::array<float, 4> out_x = {0.0f, 0.0f, 0.0f, 0.0f};
  Arguments arguments = {{in.data(), 4}};
  Results results = {{&out_i, 1}, {out_x.data(), 4}};
  NanoRtExecutable::ManagedTemp<64> temp(executable->temp_buffer_size());

  auto event = executable->Execute(arguments, results, temp);
  tsl::BlockUntilReady(event);
  ASSERT_TRUE(event.IsConcrete()) << event.GetError();
  EXPECT_EQ(out_i, 3);
  EXPECT_EQ(out_x, (std::array<float, 4>{8.0f, 16.0f, 24.0f, 32.0f}));
}

TEST_P(NanoRtClientTest, CompileAndRunModelWithThreadPool) {
  // Implements matmul(A, C) + matmul(B, C)
  absl::string_view hlo = R"(
    HloModule test_module

ENTRY test_module {
  first = f32[1024,4096] parameter(0)
  second = f32[1024,4096] parameter(1)
  mul_par = f32[4096,4096] parameter(2)
  matmul_1 = f32[1024,4096] dot(first, mul_par), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  matmul_2 = f32[1024,4096] dot(second, mul_par), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT add = f32[1024,4096] add(matmul_1, matmul_2)
})";

  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  XlaComputation computation(module->ToProto());

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<NanoRtExecutable> executable,
                          GetExecutable(computation, GetParam()));

  xla::Literal first_literal =
      LiteralUtil::CreateR2FromArray2D<float>(Array2D<float>(1024, 4096, 1.0f));
  xla::Literal second_literal =
      LiteralUtil::CreateR2FromArray2D<float>(Array2D<float>(1024, 4096, 1.0f));
  xla::Literal mul_literal =
      LiteralUtil::CreateR2FromArray2D<float>(Array2D<float>(4096, 4096, 1.0f));
  xla::Literal result_literal =
      LiteralUtil::CreateR2FromArray2D<float>(Array2D<float>(1024, 4096, 0.0f));

  const float expected_result = 4096 * 2;

  absl::Span<float> first_span = first_literal.data<float>();
  absl::Span<float> second_span = second_literal.data<float>();
  absl::Span<float> mul_span = mul_literal.data<float>();
  absl::Span<float> result_span = result_literal.data<float>();

  // Prepare executable parameters, results and temp storage.
  Arguments arguments = {
      {first_span.data(), static_cast<int64_t>(first_span.size())},
      {second_span.data(), static_cast<int64_t>(second_span.size())},
      {mul_span.data(), static_cast<int64_t>(mul_span.size())}};
  Results results = {
      {result_span.data(), static_cast<int64_t>(result_span.size())}};
  NanoRtExecutable::ManagedTemp<32> temp(executable->temp_buffer_size());

  Eigen::ThreadPool tp(2);
  Eigen::ThreadPoolDevice device(&tp, tp.NumThreads());

  NanoRtExecutable::ExecuteOptions execute_options;
  execute_options.set_intra_op_thread_pool(&device);
  auto event = executable->Execute(arguments, results, temp, execute_options);
  tsl::BlockUntilReady(event);

  EXPECT_TRUE(event.IsConcrete());
  EXPECT_EQ(result_span[0], expected_result);
}

// Eigen thread pool that counts the number of scheduled tasks.
class CountingThreadPool : public Eigen::ThreadPoolInterface {
 public:
  explicit CountingThreadPool(int num_threads) : pool_(num_threads) {}

  void Schedule(std::function<void()> fn) override {
    num_scheduled_.fetch_add(1, std::memory_order_relaxed);
    pool_.Schedule(std::move(fn));
  }

  void ScheduleWithHint(std::function<void()> fn, int start,
                        int limit) override {
    num_scheduled_.fetch_add(1, std::memory_order_relaxed);
    pool_.ScheduleWithHint(std::move(fn), start, limit);
  }

  int NumThreads() const override { return pool_.NumThreads(); }
  int CurrentThreadId() const override { return pool_.CurrentThreadId(); }

  int64_t num_scheduled() const {
    return num_scheduled_.load(std::memory_order_relaxed);
  }

 private:
  Eigen::ThreadPool pool_;
  std::atomic<int64_t> num_scheduled_{0};
};

// Regression test: YNN fusions executed via NanoRtExecutable must use the
// intra-op thread pool instead of running single-threaded in the caller thread.
TEST_P(NanoRtClientTest, YnnFusionUsesIntraOpThreadPool) {
  constexpr absl::string_view hlo = R"(
    HloModule ynn_dot

    ENTRY e {
      p0 = f32[256,512] parameter(0)
      p1 = f32[512,512] parameter(1)
      ROOT dot = f32[256,512] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  XlaComputation computation(module->ToProto());

  const ExecutionMode mode = GetParam();
  NanoRtClient client([mode](HloModuleConfig& config) {
    DebugOptions debug_options = config.debug_options();
    debug_options.clear_xla_cpu_experimental_ynn_fusion_type();
    debug_options.add_xla_cpu_experimental_ynn_fusion_type(
        DebugOptions::LIBRARY_FUSION_TYPE_INDIVIDUAL_DOT);
    if (mode == ExecutionMode::kAotSharedObject) {
      debug_options.set_xla_cpu_aot_emit_shared_object(true);
    }
    config.set_debug_options(debug_options);
  });
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<NanoRtExecutable> executable,
                          client.Compile(computation));

  // Make sure the dot was actually offloaded to YNNPACK, otherwise this test
  // doesn't test anything.
  auto* cpu_executable =
      absl::down_cast<CpuExecutable*>(executable->executable());
  ASSERT_TRUE(cpu_executable->has_ynn_fusions());

  TF_ASSERT_OK_AND_ASSIGN(executable,
                          ExportAndReload(client, std::move(executable), mode));

  Array2D<float> lhs(256, 512, 1.0f);
  Array2D<float> rhs(512, 512, 1.0f);
  Array2D<float> result(256, 512, 0.0f);

  Arguments arguments = {
      {lhs.data(), static_cast<int64_t>(lhs.num_elements())},
      {rhs.data(), static_cast<int64_t>(rhs.num_elements())}};
  Results results = {
      {result.data(), static_cast<int64_t>(result.num_elements())}};
  NanoRtExecutable::ManagedTemp<32> temp(executable->temp_buffer_size());

  CountingThreadPool tp(4);
  Eigen::ThreadPoolDevice device(&tp, tp.NumThreads());

  NanoRtExecutable::ExecuteOptions execute_options;
  execute_options.set_intra_op_thread_pool(&device);
  auto event = executable->Execute(arguments, results, temp, execute_options);
  tsl::BlockUntilReady(event);

  ASSERT_TRUE(event.IsConcrete());
  EXPECT_EQ(result(0, 0), 512.0f);
  EXPECT_EQ(result(255, 511), 512.0f);

  // A single YNN fusion thunk is executed inline in the caller thread by the
  // thunk executor, so all tasks scheduled on the intra-op thread pool come
  // from the YNNPACK runtime parallelizing the dot.
  EXPECT_GT(tp.num_scheduled(), 0);
}

TEST_P(NanoRtClientTest, ExecuteWithParallelForRunner) {
  constexpr absl::string_view hlo = R"(
    HloModule parallel-add
    ENTRY main {
      p0 = f32[524288] parameter(0)
      ROOT out = f32[524288] add(p0, p0)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  XlaComputation computation(module->ToProto());
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<NanoRtExecutable> executable,
                          GetExecutable(computation, GetParam()));

  std::vector<float> input(524288, 3.0f);
  std::vector<float> output(524288, 0.0f);
  Arguments arguments = {{input.data(), static_cast<int64_t>(input.size())}};
  Results results = {{output.data(), static_cast<int64_t>(output.size())}};
  NanoRtExecutable::ManagedTemp<32> temp(executable->temp_buffer_size());

  class CountingParallelForRunner final : public ParallelForRunner {
   public:
    int NumThreads() const override { return 4; }
    void ParallelFor(size_t num_tasks,
                     absl::FunctionRef<void(size_t, size_t)> fn) override {
      ++calls_;
      for (size_t i = 0; i < num_tasks; ++i) {
        fn(i, 0);
      }
    }
    int calls() const { return calls_; }

   private:
    int calls_ = 0;
  } runner;

  NanoRtExecutable::ExecuteOptions execute_options;
  execute_options.set_parallel_for_runner(&runner);
  auto event = executable->Execute(arguments, results, temp, execute_options);
  tsl::BlockUntilReady(event);

  ASSERT_TRUE(event.IsConcrete());
  EXPECT_GT(runner.calls(), 0);
  EXPECT_FLOAT_EQ(output[0], 6.0f);
  EXPECT_FLOAT_EQ(output.back(), 6.0f);
}

TEST_P(NanoRtClientTest, CompileAndRunPartitionAndReplicaIdInstructions) {
  constexpr absl::string_view hlo = R"(
    HloModule replica-and-partition-id

ENTRY ReplicaAndPartitionId {
  replica_id = u32[] replica-id()
  partition_id = u32[] partition-id()
  ROOT result = (u32[], u32[]) tuple(replica_id, partition_id)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  XlaComputation computation(module->ToProto());

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<NanoRtExecutable> executable,
                          GetExecutable(computation, GetParam()));

  ComputationPlacer computation_placer;
  constexpr int kReplicaCount = 2;
  constexpr int kComputationCount = 2;
  TF_ASSERT_OK_AND_ASSIGN(
      auto device_assignment,
      computation_placer.AssignDevices(kReplicaCount, kComputationCount));

  for (int i = 0; i < kReplicaCount; ++i) {
    for (int j = 0; j < kComputationCount; ++j) {
      alignas(32) uint32_t result_replica_id = 0;
      alignas(32) uint32_t result_computation_id = 0;
      Results results = {{&result_replica_id, 1}, {&result_computation_id, 1}};

      auto execute_options = NanoRtExecutable::ExecuteOptions();
      execute_options.set_device_assignment(&device_assignment);

      execute_options.set_global_device_id(
          GlobalDeviceId(device_assignment.DeviceId(i, j)));

      auto event = executable->Execute({}, results, {}, execute_options);
      tsl::BlockUntilReady(event);

      EXPECT_TRUE(event.IsConcrete());
      EXPECT_EQ(result_replica_id, i);
      EXPECT_EQ(result_computation_id, j);
    }
  }
}

//===----------------------------------------------------------------------===//
// Custom call tests below
//===----------------------------------------------------------------------===//

struct StrUserData {
  explicit StrUserData(std::string str) : str(std::move(str)) {}
  std::string str;
};

static absl::Status Add(StrUserData* user_data,
                        ffi::BufferR0<PrimitiveType::S32> a,
                        ffi::BufferR0<PrimitiveType::S32> b,
                        ffi::Result<ffi::BufferR0<PrimitiveType::S32>> sum) {
  EXPECT_EQ(user_data->str, "foo");
  sum->typed_data()[0] = a.typed_data()[0] + b.typed_data()[0];
  return absl::OkStatus();
}

XLA_FFI_DEFINE_HANDLER(kAdd, Add,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::UserData<StrUserData>>()
                           .Arg<ffi::BufferR0<PrimitiveType::S32>>()
                           .Arg<ffi::BufferR0<PrimitiveType::S32>>()
                           .Ret<ffi::BufferR0<PrimitiveType::S32>>());

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "__xla_nanort_test$$add", "Host",
                         kAdd);

TEST_P(NanoRtClientTest, CustomCallTest) {
  const char* kModuleStr = R"(
    HloModule module

    ENTRY custom_call {
      a = s32[] parameter(0)
      b = s32[] parameter(1)
      ROOT custom-call = s32[] custom-call(a, b),
        custom_call_target="__xla_nanort_test$$add",
        api_version=API_VERSION_TYPED_FFI
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnUnverifiedModule(kModuleStr));
  XlaComputation computation(module->ToProto());

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<NanoRtExecutable> executable,
                          GetExecutable(computation, GetParam()));

  int32_t a = 1.0f;
  int32_t b = 2.0f;
  int32_t result = 0.0f;

  std::vector<NanoRtExecutable::Argument> arguments;
  std::vector<NanoRtExecutable::Result> results;
  arguments.push_back({&a, 1});
  arguments.push_back({&b, 1});
  results.push_back({&result, 1});

  ffi::ExecutionContext context;
  TF_ASSERT_OK(context.Emplace<StrUserData>("foo"));

  NanoRtExecutable::ExecuteOptions execute_options;
  execute_options.set_ffi_context(&context);

  auto event = executable->Execute(arguments, results, {}, execute_options);
  tsl::BlockUntilReady(event);

  EXPECT_TRUE(event.IsConcrete());
  EXPECT_EQ(result, 3.0f);
}

static absl::Status ReadCustomOptions(
    ffi::Dictionary custom_options,
    ffi::Result<ffi::BufferR0<PrimitiveType::S64>> out) {
  if (custom_options.empty()) {
    out->typed_data()[0] = -1;
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(int64_t step, custom_options.get<int64_t>("step"));
  ABSL_ASSIGN_OR_RETURN(absl::string_view tag,
                   custom_options.get<absl::string_view>("tag"));
  out->typed_data()[0] = step + static_cast<int64_t>(tag.size());
  return absl::OkStatus();
}

XLA_FFI_DEFINE_HANDLER(kReadCustomOptions, ReadCustomOptions,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::CustomOptions>()
                           .Ret<ffi::BufferR0<PrimitiveType::S64>>());

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_nanort_test$$read_custom_options", "Host",
                         kReadCustomOptions);

TEST_P(NanoRtClientTest, CustomCallCustomOptionsTest) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule module

    ENTRY custom_call {
      c0 = s64[] custom-call(),
        custom_call_target="__xla_nanort_test$$read_custom_options",
        api_version=API_VERSION_TYPED_FFI
      c1 = s64[] custom-call(),
        custom_call_target="__xla_nanort_test$$read_custom_options",
        api_version=API_VERSION_TYPED_FFI
      ROOT sum = s64[] add(c0, c1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kModuleStr));
  XlaComputation computation(module->ToProto());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<NanoRtExecutable> executable,
                       GetExecutable(computation, GetParam()));

  alignas(32) int64_t result = 0;
  Results results = {{&result, 1}};
  NanoRtExecutable::ManagedTemp<64> temp(executable->temp_buffer_size());

  // Unset custom_options passes an empty dictionary to FFI handlers.
  {
    auto event = executable->Execute({}, results, temp);
    tsl::BlockUntilReady(event);
    ASSERT_TRUE(event.IsConcrete());
    EXPECT_EQ(result, -2);
  }

  // Per-execution custom_options are retained across async thunk execution even
  // after the caller drops its own ExecuteOptions / shared_ptr.
  Eigen::ThreadPool tp(2);
  Eigen::ThreadPoolDevice device(&tp, tp.NumThreads());
  tsl::AsyncValueRef<NanoRtExecutable::ExecuteEvent> event;
  {
    NanoRtExecutable::ExecuteOptions execute_options;
    execute_options.set_intra_op_thread_pool(&device);
    execute_options.set_custom_options(
        std::make_shared<CustomOptions>(CustomOptions::Map{
            {"step", int64_t{40}}, {"tag", std::string("vreduce")}}));
    event = executable->Execute({}, results, temp, execute_options);
  }
  tsl::BlockUntilReady(event);
  ASSERT_TRUE(event.IsConcrete());
  EXPECT_EQ(result, 2 * (40 + 7));
}

TEST_P(NanoRtClientTest, ProgramShapeTestInt4) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule int4_function

    ENTRY %main.4 (Arg_0.1: s4[4], Arg_1.2: s4[4]) -> s4[4] {
      %Arg_0.1 = s4[4]{0} parameter(0)
      %Arg_1.2 = s4[4]{0} parameter(1)
      ROOT %add.3 = s4[4]{0} add(%Arg_0.1, %Arg_1.2)
  }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnUnverifiedModule(kModuleStr));
  XlaComputation computation(module->ToProto());

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<NanoRtExecutable> executable,
                          GetExecutable(computation, GetParam()));
  ASSERT_TRUE(executable->program_shape().has_value());

  auto program_shape = executable->program_shape();

  for (size_t i = 0; i < program_shape->parameters_size(); ++i) {
    EXPECT_EQ(program_shape->parameters()[i].layout().element_size_in_bits(),
              4);
  }

  EXPECT_EQ(
      executable->program_shape()->result().layout().element_size_in_bits(), 4);
}

TEST_P(NanoRtClientTest, ProgramShapeKeepsLayout) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule layout_test

    ENTRY %main.4 (Arg_0.1: f32[3,3], Arg_1.2: f32[3,3]) -> f32[3,3] {
      %Arg_0.1 = f32[3,3]{0,1} parameter(0)
      %Arg_1.2 = f32[3,3]{0,1} parameter(1)
      ROOT %add.3 = f32[3,3]{0,1} add(%Arg_0.1, %Arg_1.2)
    }
)";

  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          ParseAndReturnUnverifiedModule(kModuleStr));
  XlaComputation computation(hlo_module->ToProto());

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<NanoRtExecutable> executable,
                          GetExecutable(computation, GetParam()));
  ASSERT_TRUE(executable->program_shape().has_value());

  auto program_shape = executable->program_shape();

  for (size_t i = 0; i < program_shape->parameters_size(); ++i) {
    EXPECT_EQ(program_shape->parameters()[i].layout().minor_to_major(),
              absl::Span<const int64_t>({0, 1}));
  }
  EXPECT_EQ(program_shape->result().layout().minor_to_major(),
            absl::Span<const int64_t>({0, 1}));
}

TEST_P(NanoRtClientTest, SharedRngGetAndUpdateStateAcrossOps) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule shared_rng_state
    ENTRY main {
      first = u64[2]{0} rng-get-and-update-state(), delta=131072
      second = u64[2]{0} rng-get-and-update-state(), delta=65536
      ROOT tuple = (u64[2]{0}, u64[2]{0}) tuple(first, second)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));
  XlaComputation computation(module->ToProto());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<NanoRtExecutable> executable,
                       GetExecutable(computation, GetParam()));

  alignas(32) std::array<uint64_t, 2> out1 = {0, 0};
  alignas(32) std::array<uint64_t, 2> out2 = {0, 0};
  Results results = {{out1.data(), 2}, {out2.data(), 2}};

  // The HLO does not order `first` and `second`; the shared RNG resource only
  // serializes them. Whichever runs first reads the counter, and the other
  // reads it advanced by the first one's delta. Each execution advances the
  // counter by both deltas. Independent counters would make both outputs equal.
  constexpr uint64_t kInit = 0x7012395;
  constexpr uint64_t kFirstDelta = 131072;
  constexpr uint64_t kSecondDelta = 65536;
  std::optional<bool> run0_first_ran_first;
  for (uint64_t run = 0; run < 2; ++run) {
    auto event = executable->Execute({}, results, {});
    tsl::BlockUntilReady(event);
    ASSERT_TRUE(event.IsConcrete());
    EXPECT_EQ(out1[1], 0);
    EXPECT_EQ(out2[1], 0);

    const uint64_t base = kInit + run * (kFirstDelta + kSecondDelta);
    const bool first_ran_first = out1[0] == base;
    if (first_ran_first) {
      EXPECT_EQ(out2[0], base + kFirstDelta) << "run " << run;
    } else {
      EXPECT_EQ(out2[0], base) << "run " << run;
      EXPECT_EQ(out1[0], base + kSecondDelta) << "run " << run;
    }
    // The resource edge follows the fixed thunk sequence order, so every run
    // of one executable uses the same order.
    if (run0_first_ran_first.has_value()) {
      EXPECT_EQ(first_ran_first, *run0_first_ran_first);
    } else {
      run0_first_ran_first = first_ran_first;
    }
  }
}

TEST_P(NanoRtClientTest, MsanTracksPoisonThroughKernel) {
#ifndef ABSL_HAVE_MEMORY_SANITIZER
  GTEST_SKIP() << "This test requires an msan build";
#else
  constexpr absl::string_view kModuleStr = R"(
    HloModule msan_shadow_test

    ENTRY e {
      p0 = f32[4] parameter(0)
      p1 = f32[4] parameter(1)
      ROOT sum = f32[4] add(p0, p1)
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  XlaComputation computation(module->ToProto());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<NanoRtExecutable> executable,
                       GetExecutable(computation, GetParam()));

  alignas(cpu::MinAlign()) float p0[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  // Unlike __msan_poison, __msan_allocated_memory also sets the origin.
  __msan_allocated_memory(&p0[2], 2 * sizeof(float));

  alignas(cpu::MinAlign()) float p1[4] = {10.0f, 20.0f, 30.0f, 40.0f};
  alignas(cpu::MinAlign()) float result[4] = {};
  // Poison without an origin, so the kernel must write every element's shadow.
  __msan_poison(result, sizeof(result));

  Arguments arguments = {{p0, 4}, {p1, 4}};
  Results results = {{result, 4}};

  auto event = executable->Execute(arguments, results, {});
  tsl::BlockUntilReady(event);
  ASSERT_TRUE(event.IsConcrete());

  EXPECT_EQ(__msan_test_shadow(&result[0], 2 * sizeof(float)), -1)
      << "result[0..1] should be initialized";
  EXPECT_EQ(result[0], 11.0f);
  EXPECT_EQ(result[1], 22.0f);

  EXPECT_EQ(__msan_test_shadow(&result[2], sizeof(float)), 0)
      << "result[2] should be poisoned";
  EXPECT_EQ(__msan_test_shadow(&result[3], sizeof(float)), 0)
      << "result[3] should be poisoned";

  if (__msan_get_track_origins() > 0) {
    EXPECT_NE(__msan_get_origin(&result[2]), 0u);
    EXPECT_NE(__msan_get_origin(&result[3]), 0u);
  }
#endif
}

INSTANTIATE_TEST_SUITE_P(
    NanoRtClientTestSuite, NanoRtClientTest,
    ::testing::Values(ExecutionMode::kJit, ExecutionMode::kAotOrc,
                      ExecutionMode::kAotSharedObject),
    [](const ::testing::TestParamInfo<ExecutionMode>& info) {
      switch (info.param) {
        case ExecutionMode::kJit:
          return "NO_EXPORT";
        case ExecutionMode::kAotOrc:
          return "EXPORT_ORC";
        case ExecutionMode::kAotSharedObject:
          return "EXPORT_SHARED_OBJECT";
      }
    });

//===----------------------------------------------------------------------===//
// Performance benchmarks below
//===----------------------------------------------------------------------===//

static absl::StatusOr<XlaComputation> CreateAddScalarsComputation() {
  XlaBuilder b("add");

  auto p0 = Parameter(&b, 0, ShapeUtil::MakeShape(F32, {}), "p0");
  auto p1 = Parameter(&b, 1, ShapeUtil::MakeShape(F32, {}), "p1");
  Add(p0, p1);

  return b.Build();
}

static absl::StatusOr<XlaComputation> CreateFibonacciComputation() {
  XlaBuilder b("fib");

  auto p0 = Parameter(&b, 0, ShapeUtil::MakeShape(F32, {}), "p0");
  auto p1 = Parameter(&b, 1, ShapeUtil::MakeShape(F32, {}), "p1");

  std::vector<XlaOp> vars = {p0, p1};

  static constexpr int kFibonacciNumber = 20;
  for (int i = 2; i < kFibonacciNumber; ++i) {
    vars.push_back(Add(vars[i - 2], vars[i - 1]));
  }

  return b.Build();
}

static void BM_NanoRtAddScalars(benchmark::State& state,
                                std::optional<Eigen::ThreadPool> tp) {
  NanoRtClient client;

  auto computation = CreateAddScalarsComputation();
  auto executable = client.Compile(*computation);

  // Storage for executable arguments and results.
  alignas(32) float p0_value = 1.0f;
  alignas(32) float p1_value = 2.0f;
  alignas(32) float r0_value = 0.0f;

  NanoRtExecutable::ExecuteOptions execute_options;
  if (tp) {
    Eigen::ThreadPoolDevice device(&tp.value(), tp->NumThreads());
    execute_options.set_intra_op_thread_pool(&device);
  }

  for (auto _ : state) {
    Arguments arguments = {{&p0_value, 1}, {&p1_value, 1}};
    Results results = {{&r0_value, 1}};

    auto event =
        (*executable)->Execute(arguments, results, {}, execute_options);
    tsl::BlockUntilReady(event);
  }
}

BENCHMARK_CAPTURE(BM_NanoRtAddScalars, no_thread_pool, std::nullopt);
BENCHMARK_CAPTURE(BM_NanoRtAddScalars, thread_pool,
                  std::make_optional<Eigen::ThreadPool>(2));

static void BM_NanoRtFibonacci(benchmark::State& state,
                               std::optional<Eigen::ThreadPool> tp) {
  NanoRtClient client;

  auto computation = CreateFibonacciComputation();
  auto executable = client.Compile(*computation);

  NanoRtExecutable::ExecuteOptions execute_options;
  if (tp) {
    Eigen::ThreadPoolDevice device(&tp.value(), tp->NumThreads());
    execute_options.set_intra_op_thread_pool(&device);
  }

  // Storage for executable arguments and results.
  alignas(32) float p0_value = 1.0f;
  alignas(32) float p1_value = 2.0f;
  alignas(32) float r0_value = 0.0f;

  for (auto _ : state) {
    Arguments arguments = {{&p0_value, 1}, {&p1_value, 1}};
    Results results = {{&r0_value, 1}};

    auto event =
        (*executable)->Execute(arguments, results, {}, execute_options);
    tsl::BlockUntilReady(event);
  }
}

BENCHMARK_CAPTURE(BM_NanoRtFibonacci, no_thread_pool, std::nullopt);
BENCHMARK_CAPTURE(BM_NanoRtFibonacci, thread_pool,
                  std::make_optional<Eigen::ThreadPool>(2));

static void BM_PjRtAddScalars(benchmark::State& state,
                              bool use_c_api_sandwich) {
  auto client = use_c_api_sandwich
                    ? xla::GetCApiClient(kCpuPjrtName, /*create_options=*/{})
                    : GetXlaPjrtCpuClient(/*options=*/{});
  PjRtDevice* device = (*client)->devices().front();
  PjRtMemorySpace* memory_space = *device->default_memory_space();

  auto computation = CreateAddScalarsComputation();

  CompileOptions compile_options;
  auto executable = (*client)->CompileAndLoad(*computation, compile_options);

  // Storage for executable arguments.
  alignas(32) float p0_value = 1.0f;
  alignas(32) float p1_value = 2.0f;

  ExecuteOptions execute_options;

  for (auto _ : state) {
    auto p0 = (*client)->BufferFromHostBuffer(
        &p0_value, PrimitiveType::F32, {}, std::nullopt,
        PjRtClient::HostBufferSemantics::kImmutableZeroCopy, nullptr,
        memory_space, /*device_layout=*/nullptr);

    auto p1 = (*client)->BufferFromHostBuffer(
        &p1_value, PrimitiveType::F32, {}, std::nullopt,
        PjRtClient::HostBufferSemantics::kImmutableZeroCopy, nullptr,
        memory_space, /*device_layout=*/nullptr);

    absl::InlinedVector<PjRtBuffer*, 2> arguments = {p0->get(), p1->get()};
    CHECK_OK((*executable)->ExecuteSharded(arguments, device, execute_options));
  }
}

BENCHMARK_CAPTURE(BM_PjRtAddScalars, Direct, false);
BENCHMARK_CAPTURE(BM_PjRtAddScalars, CSandwich, true);

static void BM_PjRtFibonacci(benchmark::State& state, bool use_c_api_sandwich) {
  auto client = use_c_api_sandwich
                    ? xla::GetCApiClient(kCpuPjrtName, /*create_options=*/{})
                    : GetXlaPjrtCpuClient(/*options=*/{});
  PjRtDevice* device = (*client)->devices().front();
  PjRtMemorySpace* memory_space = *device->default_memory_space();

  auto computation = CreateFibonacciComputation();

  CompileOptions compile_options;
  auto executable = (*client)->CompileAndLoad(*computation, compile_options);

  // Storage for executable arguments.
  alignas(32) float p0_value = 1.0f;
  alignas(32) float p1_value = 2.0f;

  ExecuteOptions execute_options;

  for (auto _ : state) {
    auto p0 = (*client)->BufferFromHostBuffer(
        &p0_value, PrimitiveType::F32, {}, std::nullopt,
        PjRtClient::HostBufferSemantics::kImmutableZeroCopy, nullptr,
        memory_space, /*device_layout=*/nullptr);

    auto p1 = (*client)->BufferFromHostBuffer(
        &p1_value, PrimitiveType::F32, {}, std::nullopt,
        PjRtClient::HostBufferSemantics::kImmutableZeroCopy, nullptr,
        memory_space, /*device_layout=*/nullptr);

    absl::InlinedVector<PjRtBuffer*, 2> arguments = {p0->get(), p1->get()};
    CHECK_OK((*executable)->ExecuteSharded(arguments, device, execute_options));
  }
}

BENCHMARK_CAPTURE(BM_PjRtFibonacci, Direct, false);
BENCHMARK_CAPTURE(BM_PjRtFibonacci, CSandwich, true);

}  // namespace
}  // namespace xla::cpu
