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

#include "xla/backends/gpu/gpu_compiler.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/base/log_severity.h"
#include "absl/cleanup/cleanup.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "google/protobuf/text_format.h"
#include "xla/autotune_cache.pb.h"
#include "xla/autotune_results.pb.h"
#include "xla/backends/gpu/core/autotuner/autotuner_cache.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/core/metrics.h"
#include "xla/backends/gpu/executable/gpu_executable.pb.h"
#include "xla/backends/gpu/export_hlo.h"
#include "xla/backends/gpu/ffi/ffi.h"
#include "xla/backends/gpu/gpu_aot_compilation_options.h"
#include "xla/backends/gpu/runtime/async_thunk.h"
#include "xla/backends/gpu/runtime/collective_thunk.pb.h"
#include "xla/backends/gpu/runtime/custom_kernel_thunk.h"
#include "xla/backends/gpu/runtime/gpu_executable.h"
#include "xla/backends/gpu/runtime/host_execute_thunk.h"
#include "xla/backends/gpu/runtime/kernel_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/runtime/thunk_executor.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/core/autotuner/backends.pb.h"
#include "xla/core/autotuner/in_memory_store.h"
#include "xla/error_spec.h"
#include "xla/executable_run_options.h"
#include "xla/ffi/api/c_api.h"
#include "xla/ffi/ffi.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/layout.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/compiled_module.h"
#include "xla/service/compiler.h"
#include "xla/service/device_assignment.h"
#include "xla/service/executable.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_proto_util.h"
#include "xla/service/hlo_runner_interface.h"
#include "xla/service/llvm_compiler.h"
#include "xla/service/llvm_ir/llvm_command_line_options.h"
#include "xla/service/maybe_owning_device_address.h"
#include "xla/service/pattern_matcher.h"
#include "xla/service/service_executable_run_options.h"
#include "xla/service/xla_debug_info_manager.h"
#include "xla/service/xla_transform.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/tests/hlo_test_base.h"
#include "xla/tsl/lib/gtl/value_or_die.h"
#include "xla/tsl/lib/strings/proto_serialization.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/regexp.h"

namespace xla {
namespace gpu {
namespace {

namespace m = ::xla::match;

using ::absl_testing::IsOkAndHolds;
using ::testing::AssertionResult;
using ::testing::Contains;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::IsSupersetOf;
using ::testing::Matches;
using ::testing::Not;
using ::testing::Pair;
using ::testing::SizeIs;
using ::testing::TempDir;
using ::testing::TestParamInfo;
using ::testing::Values;
using ::tsl::gtl::ValueOrDie;
using ::tsl::proto_testing::EqualsProto;

class GpuCompilerTest
    : public HloInterpreterReferenceMixin<HloPjRtGpuTestBase> {
 public:
  se::CudaComputeCapability get_cuda_cc() const {
    return device_description().cuda_compute_capability();
  }

  se::RocmComputeCapability get_rocm_cc() const {
    return device_description().rocm_compute_capability();
  }

  // Must match `EnsureTritonSupportsComputeCapability` in
  // backends/gpu/codegen/triton/support.h.
  bool IsBlockLevelDispatchEnabled() const {
    return get_cuda_cc().IsAtLeastAmpere() ||
           device_description().gpu_compute_capability().IsRocm();
  }

  void ExpectTempBufferColor(const HloModuleConfig& config,
                             int num_devices_per_host, int64_t expected_color);
};

absl::StatusOr<std::string> ReadNonEmptyFile(absl::string_view file_path) {
  std::string str;
  tsl::Env* env = tsl::Env::Default();
  ABSL_RETURN_IF_ERROR(tsl::ReadFileToString(env, std::string(file_path), &str));
  if (str.empty()) {
    return absl::InvalidArgumentError(
        absl::StrCat("File is empty: ", file_path));
  }
  return str;
}

TEST_F(GpuCompilerTest, CompiledProgramsCount) {
  const char* hlo_text = R"(
HloModule test

ENTRY main {
  p = f32[10]{0} parameter(0)
  ROOT neg = f32[10]{0} negate(p)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  int64_t before = GetCompiledProgramsCount();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OpaqueExecutable> executable,
      CreateExecutable(std::move(module), /*run_hlo_passes=*/false));
  EXPECT_EQ(GetCompiledProgramsCount(), before + 1);
}

TEST_F(GpuCompilerTest, CatchCollectiveDeadlocksPostScheduling) {
  constexpr absl::string_view kHloText = R"(
HloModule test, is_scheduled=true

ENTRY test_computation {
  c0 = u32[] constant(0)
  c1 = u32[] constant(1)
  replica = u32[] replica-id()
  a = u32[] add(c1, replica)
  send-data = u32[2] broadcast(a), dimensions={}

  after-all.0 = token[] after-all()
  recv.0 = (u32[2], u32[], token[]) recv(after-all.0), channel_id=0,
  frontend_attributes={
      _xla_send_recv_source_target_pairs="{{1,0}}",
      _xla_send_recv_pipeline="1"
    }
  send.0 = (u32[2], u32[], token[]) send(send-data, after-all.0),
    channel_id=0, frontend_attributes={
      _xla_send_recv_source_target_pairs="{{1,0}}",
      _xla_send_recv_pipeline="1"
    }

  after-all.1 = token[] after-all()
  recv.1 = (u32[2], u32[], token[]) recv(after-all.1), channel_id=0,
  frontend_attributes={
      _xla_send_recv_source_target_pairs="{{0,1}, {1,0}}"
    }
  send.1 = (u32[2], u32[], token[]) send(send-data, after-all.1),
    channel_id=0, frontend_attributes={
      _xla_send_recv_source_target_pairs="{{0,1}, {1,0}}"
    }

  recv-done.0 = (u32[2], token[]) recv-done(recv.0), channel_id=0,
  frontend_attributes={
      _xla_send_recv_pipeline="1"
    }
  recv-data.0 = u32[2] get-tuple-element(recv-done.0), index=0
  recv-done.1 = (u32[2], token[]) recv-done(recv.1), channel_id=0,
  frontend_attributes={
      _xla_send_recv_pipeline="0"
    }
  recv-data.1 = u32[2] get-tuple-element(recv-done.1), index=0

  compare0 = pred[] compare(replica, c0), direction=EQ
  compare = pred[2] broadcast(compare0), dimensions={}
  recv-data = u32[2] select(compare, recv-data.0, recv-data.1)

  send-done.0 = token[] send-done(send.0), channel_id=0,
  frontend_attributes={
      _xla_send_recv_pipeline="1"
    }
  send-done.1 = token[] send-done(send.1), channel_id=0,
  frontend_attributes={
      _xla_send_recv_pipeline="0"
    }
  c1b = u32[2] broadcast(c1), dimensions={}
  ROOT result = u32[2] add(c1b, recv-data)
}
)";
  AssertionResult run_result =
      Run(std::move(ValueOrDie(ParseAndReturnVerifiedModule(kHloText))),
          /*run_hlo_passes=*/false);
  EXPECT_THAT(run_result.failure_message(),
              HasSubstr("Expected send and recv instructions to have "
                        "non-cyclical source-target pairs"));
}

TEST_F(GpuCompilerTest, GenerateDebugInfoForNonAutotuningCompilations) {
  const char* hlo_text = R"(
HloModule test

ENTRY main {
  p = f32[10]{0} parameter(0)
  ROOT neg = f32[10]{0} negate(p)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OpaqueExecutable> executable,
      CreateExecutable(std::move(module), /*run_hlo_passes=*/false));
  ASSERT_OK_AND_ASSIGN(const HloModule* optimized_module,
                       test_runner().HloModuleFromWrapped(executable.get()));
  EXPECT_TRUE(
      XlaDebugInfoManager::Get()->TracksModule(optimized_module->unique_id()));
}

TEST_F(GpuCompilerTest, DoesNotGenerateDebugInfoForAutotuningCompilations) {
  const char* hlo_text = R"(
HloModule test

ENTRY main {
  p = f32[10]{0} parameter(0)
  ROOT neg = f32[10]{0} negate(p)
}
)";
  // Compiles a fresh module with the given `embed_hlo_module` option and
  // returns whether the module is tracked by the XlaDebugInfoManager while the
  // executable is alive. We call RunBackend directly because the test runner
  // doesn't take compile options. It also compiles a copy of the module that
  // it recreates from `ToProto()`, so the compiled module has a different
  // unique_id than the one we would check.
  auto is_tracked_after_compilation =
      [&](bool embed_hlo_module) -> absl::StatusOr<bool> {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(hlo_text));
    int module_id = module->unique_id();
    Compiler::CompileOptions compile_options;
    compile_options.gpu_topology = GetSingleDeviceGpuTopology(
        /*platform_version=*/"", gpu_target_config());
    compile_options.embed_hlo_module = embed_hlo_module;
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<Executable> executable,
        compiler()->RunBackend(std::move(module),
                               /*executor=*/nullptr, compile_options));
    EXPECT_EQ(executable->has_module(), embed_hlo_module);
    return XlaDebugInfoManager::Get()->TracksModule(module_id);
  };

  // Regular compilations embed the module and register it, which makes sure
  // that the check below is meaningful.
  EXPECT_THAT(is_tracked_after_compilation(/*embed_hlo_module=*/true),
              absl_testing::IsOkAndHolds(true));
  // Autotuning compilations don't embed the module and don't register it.
  EXPECT_THAT(is_tracked_after_compilation(/*embed_hlo_module=*/false),
              absl_testing::IsOkAndHolds(false));
}

// `buffer_assignment_proto()` only exposes the buffer assignment if the
// compiler embeds debug info and keeps the HloModule.
TEST_F(GpuCompilerTest, ExposesBufferAssignmentProtoOnlyWithDebugInfo) {
  const char* hlo_text = R"(
HloModule test

ENTRY main {
  p = f32[10]{0} parameter(0)
  ROOT neg = f32[10]{0} negate(p)
}
)";
  auto compile = [&](bool embed_debug_info, bool embed_hlo_module)
      -> absl::StatusOr<std::unique_ptr<Executable>> {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(hlo_text));
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_gpu_executable_embed_debug_info(embed_debug_info);
    Compiler::CompileOptions compile_options;
    compile_options.gpu_topology = GetSingleDeviceGpuTopology(
        /*platform_version=*/"", gpu_target_config());
    compile_options.embed_hlo_module = embed_hlo_module;
    return compiler()->RunBackend(std::move(module), /*executor=*/nullptr,
                                  compile_options);
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      compile(/*embed_debug_info=*/true, /*embed_hlo_module=*/true));
  ASSERT_NE(executable->buffer_assignment_proto(), nullptr);
  EXPECT_GT(executable->buffer_assignment_proto()->buffer_allocations_size(),
            0);

  ASSERT_OK_AND_ASSIGN(executable, compile(/*embed_debug_info=*/false,
                                           /*embed_hlo_module=*/true));
  EXPECT_EQ(executable->buffer_assignment_proto(), nullptr);

  ASSERT_OK_AND_ASSIGN(executable, compile(/*embed_debug_info=*/true,
                                           /*embed_hlo_module=*/false));
  EXPECT_EQ(executable->buffer_assignment_proto(), nullptr);
}

// Non-scalar constants are not emitted as initializers in the LLVM IR. Instead
// the executable keeps their content around and copies it to the device on the
// first execution. This test makes sure that the content stays valid when the
// HloModule is not embedded in the executable and therefore gets destroyed at
// the end of the compilation. The content of the f32 constant aliases the
// module's literal, while the content of the s4 constant is already owned
// because it gets packed into a new buffer.
TEST_F(GpuCompilerTest, ConstantsOutliveModuleThatIsNotEmbedded) {
  constexpr int kNumElements = 1024;
  constexpr int64_t kSizeInBytes = kNumElements * sizeof(float);
  constexpr int64_t kS4SizeInBytes = kNumElements / 2;
  std::vector<float> constant_values(kNumElements);
  absl::c_iota(constant_values, 1.0f);
  std::vector<int> s4_constant_values(kNumElements);
  for (int i = 0; i < kNumElements; ++i) {
    s4_constant_values[i] = i % 16 - 8;
  }
  const std::string hlo_text = absl::Substitute(
      R"(
HloModule test

ENTRY main {
  p = f32[$0]{0} parameter(0)
  c = f32[$0]{0} constant({$1})
  c_s4 = s4[$0]{0} constant({$2})
  add = f32[$0]{0} add(p, c)
  convert = f32[$0]{0} convert(c_s4)
  ROOT result = f32[$0]{0} add(add, convert)
})",
      kNumElements, absl::StrJoin(constant_values, ","),
      absl::StrJoin(s4_constant_values, ","));

  ASSERT_OK_AND_ASSIGN(
      se::Platform * platform,
      se::PlatformManager::PlatformWithId(stream_executor_platform_id()));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  Compiler::CompileOptions compile_options;
  compile_options.embed_hlo_module = false;
  std::unique_ptr<Executable> executable;
  {
    // The module is parsed from text (and not cloned from another module), so
    // no other module shares the constant's literal. The module gets destroyed
    // at the end of RunBackend.
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(hlo_text));
    // Constant folding would turn convert(c_s4) into an f32 constant.
    module->mutable_config().mutable_debug_options().add_xla_disable_hlo_passes(
        "constant_folding");
    ASSERT_OK_AND_ASSIGN(
        module,
        compiler()->RunHloPasses(std::move(module), executor, compile_options));
    ASSERT_OK_AND_ASSIGN(
        executable,
        compiler()->RunBackend(std::move(module), executor, compile_options));
  }
  ASSERT_FALSE(executable->has_module());

  const auto* gpu_executable =
      absl::down_cast<const GpuExecutable*>(executable.get());
  ASSERT_THAT(gpu_executable->constants(), SizeIs(2));
  auto find_content = [&](int64_t size_in_bytes) {
    for (const GpuExecutable::ConstantInfo& constant :
         gpu_executable->constants()) {
      if (constant.content.span().size() == size_in_bytes) {
        return constant.content.span();
      }
    }
    return absl::Span<const uint8_t>();
  };

  absl::Span<const uint8_t> content = find_content(kSizeInBytes);
  ASSERT_EQ(content.size(), kSizeInBytes);
  EXPECT_THAT(absl::MakeConstSpan(
                  reinterpret_cast<const float*>(content.data()), kNumElements),
              ElementsAreArray(constant_values));

  // s4 values are packed two per byte, starting with the low nibble.
  absl::Span<const uint8_t> s4_content = find_content(kS4SizeInBytes);
  ASSERT_EQ(s4_content.size(), kS4SizeInBytes);
  std::vector<uint8_t> expected_s4_content(kS4SizeInBytes);
  for (int i = 0; i < kS4SizeInBytes; ++i) {
    expected_s4_content[i] = (s4_constant_values[2 * i] & 0xF) |
                             ((s4_constant_values[2 * i + 1] & 0xF) << 4);
  }
  EXPECT_THAT(s4_content, ElementsAreArray(expected_s4_content));

  se::StreamExecutorAddressAllocator allocator(executor);
  ASSERT_OK_AND_ASSIGN(se::Stream * stream,
                       allocator.GetStream(executor->device_ordinal()));
  std::vector<float> input(kNumElements, 1000.0f);
  ASSERT_OK_AND_ASSIGN(
      se::ScopedDeviceAddress<uint8_t> input_buffer,
      allocator.Allocate(executor->device_ordinal(), kSizeInBytes));
  ASSERT_OK(stream->Memcpy(input_buffer.ptr(), input.data(), kSizeInBytes));

  std::vector<ExecutionInput> arguments;
  arguments.emplace_back(ShapeUtil::MakeShape(F32, {kNumElements}));
  arguments.back().SetUnownedBuffer(
      /*index=*/{}, MaybeOwningDeviceAddress(/*unowned=*/*input_buffer));

  ExecutableRunOptions run_options;
  run_options.set_device_ordinal(executor->device_ordinal());
  run_options.set_stream(stream);
  run_options.set_allocator(&allocator);
  ServiceExecutableRunOptions service_run_options(run_options);
  ASSERT_OK_AND_ASSIGN(ExecutionOutput output,
                       executable->ExecuteAsyncOnStream(&service_run_options,
                                                        std::move(arguments)));

  std::vector<float> result(kNumElements);
  ASSERT_OK(stream->Memcpy(result.data(), output.Result().root_buffer(),
                           kSizeInBytes));
  ASSERT_OK(stream->BlockHostUntilDone());

  std::vector<float> expected(kNumElements);
  for (int i = 0; i < kNumElements; ++i) {
    expected[i] = input[i] + constant_values[i] + s4_constant_values[i];
  }
  EXPECT_THAT(result, ElementsAreArray(expected));
}

class GpuCompilerConstantContentTest
    : public GpuCompilerTest,
      public ::testing::WithParamInterface<bool> {};

// With an embedded module the constants keep aliasing the module's literals, so
// RunBackend doesn't copy them. Without an embedded module the constants own a
// copy of their content. Unlike ConstantsOutliveModuleThatIsNotEmbedded this
// test doesn't need ASAN to detect a regression.
TEST_P(GpuCompilerConstantContentTest,
       ConstantsAliasLiteralsOnlyIfModuleIsEmbedded) {
  const bool embed_hlo_module = GetParam();
  constexpr absl::string_view kHloText = R"(
HloModule test

ENTRY main {
  p = f32[4]{0} parameter(0)
  c = f32[4]{0} constant({1, 2, 3, 4})
  ROOT add = f32[4]{0} add(p, c)
})";

  ASSERT_OK_AND_ASSIGN(
      se::Platform * platform,
      se::PlatformManager::PlatformWithId(stream_executor_platform_id()));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  Compiler::CompileOptions compile_options;
  compile_options.embed_hlo_module = embed_hlo_module;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(
      module,
      compiler()->RunHloPasses(std::move(module), executor, compile_options));
  const HloInstruction* constant =
      FindInstruction(module.get(), HloOpcode::kConstant);
  ASSERT_NE(constant, nullptr);
  const void* literal_data = constant->literal().untyped_data();
  // The clone shares the constant's literal with `module`, so the literal stays
  // alive and its address can't be reused for the constant's content.
  std::unique_ptr<HloModule> clone = module->Clone();

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      compiler()->RunBackend(std::move(module), executor, compile_options));
  EXPECT_EQ(executable->has_module(), embed_hlo_module);

  const auto* gpu_executable =
      absl::down_cast<const GpuExecutable*>(executable.get());
  ASSERT_THAT(gpu_executable->constants(), SizeIs(1));
  const void* content_data =
      gpu_executable->constants().front().content.span().data();
  if (embed_hlo_module) {
    EXPECT_EQ(content_data, literal_data);
  } else {
    EXPECT_NE(content_data, literal_data);
  }
}

INSTANTIATE_TEST_SUITE_P(EmbedHloModule, GpuCompilerConstantContentTest,
                         ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "Embedded" : "NotEmbedded";
                         });

TEST_F(GpuCompilerTest, CopyInsertionFusion) {
  const char* hlo_text = R"(
HloModule cluster

ENTRY main {
  cst = f32[1]{0} constant({0})
  ROOT tuple_out = (f32[1]{0}, f32[1]{0}, f32[1]{0}, f32[1]{0}) tuple(cst, cst, cst, cst)
}
)";
  EXPECT_TRUE(RunAndCompare(hlo_text, ErrorSpec{0, 0}));
}

TEST_F(GpuCompilerTest, CanRunScheduledModules) {
  HloModuleConfig config;
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_disable_all_hlo_passes(true);
  config.set_debug_options(debug_options);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

w {
  p = s8[] parameter(0)
  ROOT n = s8[] negate(p)
}

ENTRY e {
  p = s8[] parameter(0)
  ROOT _ = s8[] fusion(p), kind=kLoop, calls=w
})",
                                                    config));
  EXPECT_TRUE(Run(std::move(module), /*run_hlo_passes=*/true));
}

TEST_F(GpuCompilerTest, NonFusedInstructionsAreWrapped) {
  HloModuleConfig config;
  DebugOptions debug_options = GetDebugOptionsForTest();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p = f32[2,4,4] parameter(0)
  ROOT _ = f32[2,4,4]{2,1,0} transpose(p), dimensions={0,2,1}
})",
                                                    config));

  config.set_debug_options(debug_options);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OpaqueExecutable> executable,
      CreateExecutable(std::move(module), /*run_hlo_passes=*/false));

  ASSERT_OK_AND_ASSIGN(const HloModule* compiled_module,
                       test_runner().HloModuleFromWrapped(executable.get()));
  const HloInstruction* entry_root =
      compiled_module->entry_computation()->root_instruction();
  EXPECT_THAT(entry_root, GmockMatch(m::Fusion()));
}

class PersistedAutotuningTest : public HloTestBase,
                                public ::testing::WithParamInterface<bool> {
 protected:
  void SetUp() override {
    AutotunerCache::ClearAutotuneResults();
    InMemoryStore::Clear();
    xla_gpu_dump_autotune_results_to_ = GetUniqueTempFilePath(".txt");
  }

  void TearDown() override {
    AutotunerCache::ClearAutotuneResults();
    InMemoryStore::Clear();
  }

  bool use_new_format() const { return GetParam(); }

  static constexpr absl::string_view kHloText = R"(
HloModule t

ENTRY e {
  p0 = f16[1,16,17,3] parameter(0)
  p1 = s8[16,17,3] parameter(1)
  cp1 = f16[16,17,3] convert(p1)
  ROOT _ = f16[1,16,16] dot(p0, cp1),
    lhs_contracting_dims={2,3}, rhs_contracting_dims={1,2}
})";

  std::string GetUniqueTempFilePath(absl::string_view suffix) {
    std::string filename = TempDir();
    CHECK(tsl::Env::Default()->CreateUniqueFileName(&filename,
                                                    std::string(suffix)));
    return filename;
  }

  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions options =
        HloHardwareIndependentTestBase::GetDebugOptionsForTest();
    options.set_xla_gpu_dump_autotune_results_to(
        xla_gpu_dump_autotune_results_to_);
    options.set_xla_gpu_load_autotune_results_from(
        xla_gpu_load_autotune_results_from_);
    options.set_xla_gpu_use_new_autotune_cache_format(use_new_format());
    return options;
  }

  void ExpectValidAutotuneResults(absl::string_view autotune_results_str,
                                  bool use_new_format) {
    if (use_new_format) {
      autotuner::AutotuneCache results;
      EXPECT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
          autotune_results_str, &results));
      EXPECT_FALSE(results.entries().empty());
    } else {
      AutotuneResults results;
      EXPECT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
          autotune_results_str, &results));
      EXPECT_FALSE(results.results().empty());
    }
  }

  std::string xla_gpu_dump_autotune_results_to_;
  std::string xla_gpu_load_autotune_results_from_;
};

TEST_P(PersistedAutotuningTest, WriteResultsOnEachCompilation) {
  constexpr absl::string_view kInvalidTextProto = "Invalid!";

  HloModuleConfig config = GetModuleConfigForTest();
  // Check that it writes the results on the first compilation.
  EXPECT_OK(GetOptimizedModuleForExecutable(kHloText, config).status());
  {
    ASSERT_OK_AND_ASSIGN(std::string autotune_results_str,
                         ReadNonEmptyFile(xla_gpu_dump_autotune_results_to_));
    ExpectValidAutotuneResults(autotune_results_str, use_new_format());
  }

  // Overwrite results with an invalid textproto.
  tsl::Env* env = tsl::Env::Default();
  EXPECT_OK(tsl::WriteStringToFile(env, xla_gpu_dump_autotune_results_to_,
                                   kInvalidTextProto));

  // Check that it writes the results on the second compilation.
  EXPECT_OK(GetOptimizedModuleForExecutable(kHloText, config).status());
  {
    ASSERT_OK_AND_ASSIGN(std::string autotune_results_str,
                         ReadNonEmptyFile(xla_gpu_dump_autotune_results_to_));
    ExpectValidAutotuneResults(autotune_results_str, use_new_format());
  }
}

TEST_P(PersistedAutotuningTest, DumpAutotuneCacheToTakesPrecedence) {
  std::string dump_autotune_cache_to = GetUniqueTempFilePath(".txt");
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_dump_autotune_cache_to(
      dump_autotune_cache_to);

  EXPECT_OK(GetOptimizedModuleForExecutable(kHloText, config).status());

  ASSERT_OK_AND_ASSIGN(std::string autotune_results_str,
                       ReadNonEmptyFile(dump_autotune_cache_to));
  ExpectValidAutotuneResults(autotune_results_str, use_new_format());
  // The deprecated xla_gpu_dump_autotune_results_to path is not written to.
  EXPECT_THAT(
      tsl::Env::Default()->FileExists(xla_gpu_dump_autotune_results_to_),
      absl_testing::StatusIs(absl::StatusCode::kNotFound));
}

TEST_P(PersistedAutotuningTest, SingleOperationGetsAutotuned) {
  EXPECT_OK(GetOptimizedModuleForExecutable(R"(
e {
  a = f32[64,128] parameter(0)
  t = f32[128,64] transpose(a), dimensions={1,0}
})",
                                            GetModuleConfigForTest())
                .status());

  ASSERT_OK_AND_ASSIGN(std::string autotune_results_str,
                       ReadNonEmptyFile(xla_gpu_dump_autotune_results_to_));
  ExpectValidAutotuneResults(autotune_results_str, use_new_format());
}

TEST_P(PersistedAutotuningTest, LoadMismatchedFormatResultsFallback) {
  tsl::Env* env = tsl::Env::Default();
  std::string autotune_file = GetUniqueTempFilePath(".txt");

  if (use_new_format()) {
    AutotuneResults legacy_results;
    legacy_results.set_version(3);
    auto* entry = legacy_results.add_results();
    entry->set_device("test_device");
    entry->set_hlo("test_hlo");
    entry->set_version(3);
    entry->mutable_result()->mutable_gemm()->set_algorithm(1);

    std::string serialized;
    ASSERT_TRUE(
        tsl::protobuf::TextFormat::PrintToString(legacy_results, &serialized));
    ASSERT_OK(tsl::WriteStringToFile(env, autotune_file, serialized));
  } else {
    autotuner::AutotuneCache new_cache;
    auto* entry = new_cache.add_entries();
    entry->mutable_key()->mutable_target()->set_device("test_device");
    entry->mutable_key()->mutable_target()->set_hlo_fingerprint("test_hlo");
    entry->mutable_value()->mutable_optimal_config()->set_backend(
        autotuner::CUBLASLT_FISSION);

    std::string serialized;
    ASSERT_TRUE(
        tsl::protobuf::TextFormat::PrintToString(new_cache, &serialized));
    ASSERT_OK(tsl::WriteStringToFile(env, autotune_file, serialized));
  }

  xla_gpu_load_autotune_results_from_ = autotune_file;

  EXPECT_OK(GetOptimizedModuleForExecutable(kHloText, GetModuleConfigForTest())
                .status());
}

INSTANTIATE_TEST_SUITE_P(PersistedAutotuningTestInstantiation,
                         PersistedAutotuningTest, ::testing::Bool());

int64_t CountCopies(const HloComputation& computation) {
  int64_t count = 0;
  for (const auto& instruction : computation.instructions()) {
    if (instruction->opcode() == HloOpcode::kCopy) {
      count++;
    }
  }
  return count;
}

int64_t CountCopies(const HloModule& module) {
  int64_t count = 0;
  for (const auto& computation : module.computations()) {
    count += CountCopies(*computation);
  }
  return count;
}

TEST_F(GpuCompilerTest, CollectivePipeliningModes) {
  // Simple IR with AllReduce subjectible to pipelining.
  absl::string_view kHloString = R"(
     HloModule module
      add {
        lhs = bf16[] parameter(0)
        rhs = bf16[] parameter(1)
        ROOT add = bf16[] add(lhs, rhs)
      }

      while_cond {
        param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
        gte = s32[] get-tuple-element(param), index=0
        constant.1 = s32[] constant(3)
        ROOT cmp = pred[] compare(gte, constant.1), direction=LT
      }

      while_body {
        param = (s32[], bf16[3,8,128], bf16[3,8,128]) parameter(0)
        current-loop-index = s32[] get-tuple-element(param), index=0
        output-buffer = bf16[3,8,128] get-tuple-element(param), index=1
        input-buffer = bf16[3,8,128] get-tuple-element(param), index=2
        constant.1 = s32[] constant(1)
        next-loop-index = s32[] add(current-loop-index, constant.1)
        constant.0 = s32[] constant(0)
        sliced-input-buffer = bf16[1,8,128] dynamic-slice(input-buffer,
          current-loop-index, constant.0, constant.0),
            dynamic_slice_sizes={1,8,128}
        all-reduce = bf16[1,8,128] all-reduce(sliced-input-buffer),
          replica_groups={}, to_apply=add, channel_id=1,
          frontend_attributes={FRONTEND_ATTRIBUTES}
        dynamic-update-slice = bf16[3,8,128] dynamic-update-slice(output-buffer,
          all-reduce, current-loop-index, constant.0, constant.0)
        ROOT tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(
        next-loop-index, dynamic-update-slice, input-buffer)
      }

      ENTRY entry {
        c0 = s32[] constant(1)
        p0 = bf16[3,8,128] parameter(0)
        tuple = (s32[], bf16[3,8,128], bf16[3,8,128]) tuple(c0, p0, p0)
        while = (s32[], bf16[3,8,128], bf16[3,8,128]) while(tuple),
          condition=while_cond, body=while_body
        ROOT gte1 = bf16[3,8,128] get-tuple-element(while), index=1
      }
  )";

  struct TestCase {
    absl::string_view name;
    DebugOptions::CollectivePipeliningMode mode;
    ExecutionOptions::EffortLevel optimization_level;
    absl::string_view frontend_attributes;
    bool expect_pipelined;
  };

  const std::vector<TestCase> test_cases = {
      {"default_at_o0", DebugOptions::COLLECTIVE_PIPELINING_MODE_DEFAULT,
       ExecutionOptions::EFFORT_O0, "", false},
      {"default_at_o1", DebugOptions::COLLECTIVE_PIPELINING_MODE_DEFAULT,
       ExecutionOptions::EFFORT_O1, "", true},
      {"on_at_o0", DebugOptions::COLLECTIVE_PIPELINING_MODE_ON,
       ExecutionOptions::EFFORT_O0, "", true},
      {"explicit_marked_at_o0",
       DebugOptions::COLLECTIVE_PIPELINING_MODE_EXPLICIT,
       ExecutionOptions::EFFORT_O0, R"(is_pipelineable="1")", true},
      {"explicit_unmarked_at_o0",
       DebugOptions::COLLECTIVE_PIPELINING_MODE_EXPLICIT,
       ExecutionOptions::EFFORT_O0, "", false},
      {"explicit_unmarked_at_o1",
       DebugOptions::COLLECTIVE_PIPELINING_MODE_EXPLICIT,
       ExecutionOptions::EFFORT_O1, "", false},
      {"explicit_off_at_o1", DebugOptions::COLLECTIVE_PIPELINING_MODE_OFF,
       ExecutionOptions::EFFORT_O1, R"(is_pipelineable="1")", false},
  };

  for (const TestCase& test_case : test_cases) {
    SCOPED_TRACE(test_case.name);
    std::string hlo_string = absl::StrReplaceAll(
        kHloString, {{"FRONTEND_ATTRIBUTES", test_case.frontend_attributes}});

    HloModuleConfig config = GetModuleConfigForTest();
    config.set_optimization_level(test_case.optimization_level);
    DebugOptions& debug_options = config.mutable_debug_options();
    debug_options.set_xla_gpu_pipeline_all_reduce(test_case.mode);
    debug_options.set_xla_gpu_all_reduce_combine_threshold_bytes(0);

    ASSERT_OK_AND_ASSIGN(auto module_and_executable,
                         GetOptimizedModuleForExecutable(hlo_string, config));
    const HloModule* module = module_and_executable.first;

    HloPrintOptions options;
    options.set_print_operand_shape(false);
    options.set_print_result_shape(false);
    std::string optimized_hlo = module->ToString(options);
    EXPECT_EQ(absl::StrContains(optimized_hlo, "\"is_pipelined\":true"),
              test_case.expect_pipelined)
        << optimized_hlo;
  }
}

TEST_F(GpuCompilerTest, GroupCollectivesByKey) {
  const absl::string_view hlo_string = R"(
    HloModule group_collectives

    add {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT sum = f32[] add(a, b)
    }

    ENTRY main {
      p0 = f32[8,8] parameter(0)
      p1 = f32[32,8] parameter(1)
      ag = f32[32,8] all-gather(p0), dimensions={0},
          replica_groups={{0,1,2,3}},
          frontend_attributes={collective_group_key="g0"}
      rs = f32[8,8] reduce-scatter(p1), dimensions={0},
          replica_groups={{0,1,2,3}}, to_apply=add,
          frontend_attributes={collective_group_key="g0"}
      ROOT result = (f32[32,8], f32[8,8]) tuple(ag, rs)
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest(/*replica_count=*/4);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string, config));

  // Run only the HLO optimization passes (no executable). This avoids
  // requiring `replica_count` physical devices, which a real executable build
  // would demand.
  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology =
      GetSingleDeviceGpuTopology(/*platform_version=*/"", gpu_target_config());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      compiler()->RunHloPasses(std::move(module), /*executor=*/nullptr,
                               compile_options));

  // The all-gather and reduce-scatter must land in one shared group computation
  // (proving they were grouped as a unit, not converted to async individually).
  constexpr absl::string_view kExpected = R"(
    // CHECK: %[[GROUP:collectives_group[a-zA-Z0-9_.-]*]] ({{.*}}) -> {{.*}} {
    // CHECK-DAG: all-gather(
    // CHECK-DAG: reduce-scatter(
    // CHECK: async-start(
    // CHECK-SAME: calls=%[[GROUP]]
    // CHECK-SAME: _collectives_group
  )";

  EXPECT_THAT(RunFileCheck(optimized_module->ToString(), kExpected),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(GpuCompilerTest, RemovesUnnecessaryCopyAfterScheduling) {
  const absl::string_view hlo_string = R"(
HloModule all_gather_overlapping
condition {
  input_tuple = (f32[1,128], f32[2,128], pred[]) parameter(0)
  ROOT cond = pred[] get-tuple-element(input_tuple), index=2
}

body {
  input_tuple = (f32[1,128], f32[2,128], pred[]) parameter(0)
  param_0 = f32[1,128] get-tuple-element(input_tuple), index=0
  param_1 = f32[2,128] get-tuple-element(input_tuple), index=1
  cond = pred[] get-tuple-element(input_tuple), index=2

  c0 = f32[] constant(0)
  splat_c0 = f32[1,128] broadcast(c0), dimensions={}
  add = f32[1,128] add(splat_c0, param_0)

  // Start all-gather communication
  all-gather-start = (f32[1,128], f32[2,128]) all-gather-start(add), channel_id=1337, replica_groups={{0,1}}, dimensions={0}, use_global_device_ids=true

  // Intertwined with the all-gather communication, an operation happens which
  // depends on param_1, but crucially has a different output shape (which
  // excludes reusing param_1's buffer for its output).
  c1_s32 = s32[] constant(1)
  c0_s32 = s32[] constant(0)
  dynamic-slice = f32[1,128] dynamic-slice(param_1, c1_s32, c0_s32), dynamic_slice_sizes={1,128}

  // The all-gather communication finishes
  all-gather-done = f32[2,128] all-gather-done(all-gather-start)

  ROOT output_tuple = (f32[1,128], f32[2,128], pred[]) tuple(dynamic-slice, all-gather-done, cond)
}

ENTRY main {
  param_0 = f32[1,128] parameter(0)
  param_1 = f32[2,128] parameter(1)
  param_2 = pred[] parameter(2)
  tuple = (f32[1,128], f32[2,128], pred[]) tuple(param_0, param_1, param_2)
  ROOT while = (f32[1,128], f32[2,128], pred[]) while(tuple), condition=condition, body=body
}
)";
  HloModuleConfig config = GetModuleConfigForTest();
  auto& debug_options = config.mutable_debug_options();
  debug_options.set_xla_gpu_enable_analytical_sol_latency_estimator(false);
  ASSERT_OK_AND_ASSIGN(auto module_and_executable,
                       GetOptimizedModuleForExecutable(hlo_string, config));
  const HloModule* module = module_and_executable.first;

  EXPECT_EQ(CountCopies(*module), 5);
  // All-gather-done is scheduled as late as possible to overlap with
  // computation, which requires an extra copy to resolve the live range
  // conflict with param_1.
  const HloInstruction* while_op = FindInstruction(module, HloOpcode::kWhile);
  const HloInstruction* operand_1 =
      while_op->while_body()->root_instruction()->operand(1);
  EXPECT_EQ(operand_1->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(operand_1->operand(0)->opcode(), HloOpcode::kAllGatherDone);
}

// A scan-like loop whose state holds `zeros`, a loop-invariant broadcast of a
// constant as JAX produces when it hoists a zero buffer out of a scan body.
// ZEROS_USE computes `next_acc` from `acc` and `zeros`.
constexpr absl::string_view kSinkBroadcastTemplate = R"(
HloModule sink_broadcast

condition {
  state = (s32[], s32[], f32[128,128], f32[128,128]) parameter(0)
  i = s32[] get-tuple-element(state), index=0
  n = s32[] get-tuple-element(state), index=1
  ROOT lt = pred[] compare(i, n), direction=LT
}

body {
  state = (s32[], s32[], f32[128,128], f32[128,128]) parameter(0)
  i = s32[] get-tuple-element(state), index=0
  n = s32[] get-tuple-element(state), index=1
  acc = f32[128,128] get-tuple-element(state), index=2
  zeros = f32[128,128] get-tuple-element(state), index=3
  one = s32[] constant(1)
  next_i = s32[] add(i, one)
  ZEROS_USE
  ROOT out = (s32[], s32[], f32[128,128], f32[128,128]) tuple(next_i, n, next_acc, zeros)
}

ENTRY main {
  n = s32[] parameter(0)
  x = f32[128,128] parameter(1)
  zero_i = s32[] constant(0)
  zero_f = f32[] constant(0)
  zeros = f32[128,128] broadcast(zero_f), dimensions={}
  init = (s32[], s32[], f32[128,128], f32[128,128]) tuple(zero_i, n, x, zeros)
  loop = (s32[], s32[], f32[128,128], f32[128,128]) while(init), condition=condition, body=body
  ROOT result = f32[128,128] get-tuple-element(loop), index=2
}
)";

class GpuCompilerWhileLoopSinkingTest : public GpuCompilerTest {
 protected:
  // Compiles the template with `zeros_use` and returns how many f32[128,128]
  // buffers the while loop carries in its state.
  absl::StatusOr<int64_t> CountCarriedBuffers(
      absl::string_view zeros_use, bool sink_broadcasts,
      bool enable_enzyme_comms_opt = false) {
    HloModuleConfig config = GetModuleConfigForTest();
    config.mutable_debug_options()
        .set_xla_gpu_experimental_while_loop_sink_broadcast_constants(
            sink_broadcasts);
    config.mutable_debug_options().set_xla_enable_enzyme_comms_opt(
        enable_enzyme_comms_opt);
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<HloModule> module,
        GetOptimizedModule(absl::StrReplaceAll(kSinkBroadcastTemplate,
                                               {{"ZEROS_USE", zeros_use}}),
                           config));
    const HloInstruction* while_op =
        FindInstruction(module.get(), HloOpcode::kWhile);
    if (while_op == nullptr) {
      return absl::NotFoundError("no while loop in the optimized module");
    }
    return absl::c_count_if(
        while_op->shape().tuple_shapes(), [](const Shape& element) {
          return ShapeUtil::Compatible(element,
                                       ShapeUtil::MakeShape(F32, {128, 128}));
        });
  }
};

// `zeros` feeds an elementwise op, which can fuse the broadcast.
constexpr absl::string_view kFusibleUse = R"(
  t = f32[128,128] tanh(acc)
  next_acc = f32[128,128] maximum(t, zeros))";

// `zeros` is only the buffer of a dynamic-update-slice, so sinking it would
// add a broadcast kernel to every iteration.
constexpr absl::string_view kInPlaceUse = R"(
  zero = s32[] constant(0)
  row = f32[1,128] slice(acc), slice={[0:1], [0:128]}
  dus = f32[128,128] dynamic-update-slice(zeros, row, i, zero)
  next_acc = f32[128,128] add(acc, dus))";

// As kInPlaceUse, but `zeros` reaches the dynamic-update-slice through a
// transpose, which the hook looks through.
constexpr absl::string_view kTransposedInPlaceUse = R"(
  zero = s32[] constant(0)
  zeros_t = f32[128,128] transpose(zeros), dimensions={1,0}
  row = f32[1,128] slice(acc), slice={[0:1], [0:128]}
  dus = f32[128,128] dynamic-update-slice(zeros_t, row, i, zero)
  next_acc = f32[128,128] add(acc, dus))";

// `zeros` is only read by a custom call, which takes the carried buffer as is.
constexpr absl::string_view kCustomCallUse = R"(
  cc = f32[128,128] custom-call(zeros, acc), custom_call_target="__xla_test_sliced_custom_call", api_version=API_VERSION_TYPED_FFI
  next_acc = f32[128,128] add(acc, cc))";

// `zeros` is only a dot operand. If the dot becomes a library call (cuBLAS or
// hipBLASLt), it reads a materialized buffer, so the broadcast is kept.
constexpr absl::string_view kDotUse = R"(
  next_acc = f32[128,128] dot(acc, zeros), lhs_contracting_dims={1}, rhs_contracting_dims={0})";

// `zeros` is only the input of a convolution, which becomes a library call
// (MIOpen or cuDNN) that reads a materialized buffer, so the broadcast is kept.
constexpr absl::string_view kConvolutionUse = R"(
  input = f32[1,128,128,1] reshape(zeros)
  k = f32[3,3] slice(acc), slice={[0:3], [0:3]}
  kernel = f32[3,3,1,1] reshape(k)
  conv = f32[1,128,128,1] convolution(input, kernel), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
  c = f32[128,128] reshape(conv)
  next_acc = f32[128,128] add(acc, c))";

// `zeros` is updated in place, but an add also reads it and can fuse it.
constexpr absl::string_view kInPlaceAndFusibleUse = R"(
  zero = s32[] constant(0)
  row = f32[1,128] slice(acc), slice={[0:1], [0:128]}
  dus = f32[128,128] dynamic-update-slice(zeros, row, i, zero)
  sum = f32[128,128] add(acc, zeros)
  next_acc = f32[128,128] add(sum, dus))";

TEST_F(GpuCompilerWhileLoopSinkingTest, SinksFusibleBroadcastWithFlag) {
  EXPECT_THAT(CountCarriedBuffers(kFusibleUse, false),
              absl_testing::IsOkAndHolds(2));
  EXPECT_THAT(CountCarriedBuffers(kFusibleUse, true),
              absl_testing::IsOkAndHolds(1));
}

TEST_F(GpuCompilerWhileLoopSinkingTest, KeepsBroadcastNoUseCanFuse) {
  for (absl::string_view use : {kInPlaceUse, kTransposedInPlaceUse,
                                kCustomCallUse, kDotUse, kConvolutionUse}) {
    SCOPED_TRACE(use);
    EXPECT_THAT(CountCarriedBuffers(use, true), absl_testing::IsOkAndHolds(2));
  }
}

TEST_F(GpuCompilerWhileLoopSinkingTest, SinksBroadcastWithOneFusibleUse) {
  EXPECT_THAT(CountCarriedBuffers(kInPlaceAndFusibleUse, true),
              absl_testing::IsOkAndHolds(1));
}

TEST_F(GpuCompilerWhileLoopSinkingTest,
       SinksFusibleAndKeepsNonFusibleWithEnzymeCommsOpt) {
  EXPECT_THAT(CountCarriedBuffers(kFusibleUse, /*sink_broadcasts=*/false,
                                  /*enable_enzyme_comms_opt=*/true),
              absl_testing::IsOkAndHolds(1));
  EXPECT_THAT(CountCarriedBuffers(kDotUse, /*sink_broadcasts=*/false,
                                  /*enable_enzyme_comms_opt=*/true),
              absl_testing::IsOkAndHolds(2));
}

TEST_F(GpuCompilerWhileLoopSinkingTest, MatchesReferenceWithFlag) {
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options()
      .set_xla_gpu_experimental_while_loop_sink_broadcast_constants(true);
  for (absl::string_view use : {kFusibleUse, kInPlaceUse}) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        ParseAndReturnVerifiedModule(
            absl::StrReplaceAll(kSinkBroadcastTemplate, {{"ZEROS_USE", use}}),
            config));
    Literal n = LiteralUtil::CreateR0<int32_t>(3);
    ASSERT_OK_AND_ASSIGN(Literal x, LiteralUtil::CreateRandomLiteral<F32>(
                                        ShapeUtil::MakeShape(F32, {128, 128}),
                                        /*mean=*/0.0f, /*stddev=*/1.0f));
    const std::vector<const Literal*> arguments = {&n, &x};
    EXPECT_TRUE(
        RunAndCompare(std::move(module), arguments, ErrorSpec{1e-4, 1e-4}));
  }
}

TEST_F(GpuCompilerTest,
       CublasF8NumericallySameWithTritonFallbackAndWithoutTriton) {
  if (!get_cuda_cc().IsAtLeastHopper()) {
    GTEST_SKIP()
        << "Autotuning results have only been generated for Hopper GPUs";
  }
  const absl::string_view hlo_string = R"(
HloModule test

ENTRY main {
  p0 = f8e4m3fn[12288,4096]{0,1} parameter(0)
  p1 = f8e4m3fn[4096,16384]{0,1} parameter(1)
  dot = bf16[12288,16384]{1,0} dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  bitcast = bf16[] constant(0.956)
  broadcast = bf16[12288,16384]{1,0} broadcast(bitcast), dimensions={}
  ROOT multiply = bf16[12288,16384]{1,0} multiply(dot, broadcast)
  })";

  HloModuleConfig config;
  // Triton enabled, but forced to fallback to cuBLAS (no Triton backend).
  DebugOptions triton_enabled_debug_options = GetDebugOptionsForTest();
  triton_enabled_debug_options.clear_xla_config_assigner_backends();
  triton_enabled_debug_options.add_xla_config_assigner_backends(
      autotuner::Backend::CUBLASLT_FISSION);
  triton_enabled_debug_options.add_xla_config_assigner_backends(
      autotuner::Backend::NATIVE_EMITTER);
  config.set_debug_options(triton_enabled_debug_options);
  ASSERT_OK_AND_ASSIGN(auto triton_enabled_module_and_executable,
                       GetOptimizedModuleForExecutable(hlo_string, config));
  auto triton_enabled_executable =
      triton_enabled_module_and_executable.second.get();

  // Triton disabled - this will skip the GemmFusion pass and use cuBlasLt.
  DebugOptions triton_disabled_debug_options = GetDebugOptionsForTest();
  triton_disabled_debug_options.set_xla_gpu_enable_triton_gemm(false);
  config.set_debug_options(triton_disabled_debug_options);
  ASSERT_OK_AND_ASSIGN(auto triton_disabled_module_and_executable,
                       GetOptimizedModuleForExecutable(hlo_string, config));
  auto triton_disabled_executable =
      triton_disabled_module_and_executable.second.get();

  EXPECT_TRUE(RunAndCompareTwoExecutables(triton_enabled_executable,
                                          triton_disabled_executable,
                                          ErrorSpec{1e-6, 1e-6}));
}

class CublasPaddingTest : public GpuCompilerTest {
 protected:
  void SetUp() override {
    if (!device_description().gpu_compute_capability().IsCuda() ||
        !get_cuda_cc().IsAtLeastAmpere()) {
      GTEST_SKIP() << "Requires an Ampere or newer CUDA GPU.";
    }
  }

  // Compiles `hlo` with `config`, checks that it is rewritten to a padded
  // cuBLASLt call, and compares the results with the interpreter.
  void ExpectPaddedCublasLtMatmul(absl::string_view hlo,
                                  absl::string_view expected_pad,
                                  HloModuleConfig config) {
    ASSERT_OK_AND_ASSIGN(auto module_and_executable,
                         GetOptimizedModuleForExecutable(hlo, config));
    std::string optimized = module_and_executable.first->ToString();
    EXPECT_THAT(optimized, HasSubstr(expected_pad));
    EXPECT_THAT(optimized,
                HasSubstr(R"(custom_call_target="__cublas$lt$matmul")"));
    ASSERT_OK_AND_ASSIGN(auto module,
                         ParseAndReturnVerifiedModule(hlo, config));
    EXPECT_TRUE(RunAndCompare(std::move(module), ErrorSpec{1e-2, 1e-2}));
  }

  // Leaves cuBLASLt fission as the only option for Triton GEMM fusions.
  HloModuleConfig FissionOnlyConfig() {
    HloModuleConfig config = GetModuleConfigForTest();
    DebugOptions& debug_options = config.mutable_debug_options();
    debug_options.clear_xla_config_assigner_backends();
    debug_options.add_xla_config_assigner_backends(
        autotuner::Backend::CUBLASLT_FISSION);
    debug_options.add_xla_config_assigner_backends(
        autotuner::Backend::NATIVE_EMITTER);
    return config;
  }
};

TEST_F(CublasPaddingTest, FissionPadsUnalignedGemmFusionWithNonDefaultLayouts) {
  ExpectPaddedCublasLtMatmul(R"(
    ENTRY e {
      p0 = f16[63,61]{0,1} parameter(0)
      p1 = f16[61,67]{0,1} parameter(1)
      ROOT dot = f16[63,67]{0,1} dot(p0, p1),
          lhs_contracting_dims={1}, rhs_contracting_dims={0}
    })",
                             "f16[64,64]{0,1} pad(", FissionOnlyConfig());
}

TEST_F(CublasPaddingTest, PadsBf16DotsFromDotAlgorithmRewriter) {
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_enable_triton_gemm(false);
  ExpectPaddedCublasLtMatmul(R"(
    ENTRY e {
      p0 = f32[63,61]{1,0} parameter(0)
      p1 = f32[61,67]{1,0} parameter(1)
      ROOT dot = f32[63,67]{1,0} dot(p0, p1),
          lhs_contracting_dims={1}, rhs_contracting_dims={0},
          algorithm=dot_bf16_bf16_f32
    })",
                             "bf16[64,64]{1,0} pad(", config);
}

TEST_F(GpuCompilerTest, FissionedSiblingGemmsShareOnePrologueFusion) {
  if (device_description().gpu_compute_capability().IsCuda() &&
      !get_cuda_cc().IsAtLeastAmpere()) {
    GTEST_SKIP() << "GemmFusion requires Ampere+ to run.";
  }
  constexpr absl::string_view kHlo = R"(
    ENTRY e {
      p0 = f16[128,256]{1,0} parameter(0)
      scale = f16[256]{0} parameter(1)
      w0 = f16[256,512]{1,0} parameter(2)
      w1 = f16[256,512]{1,0} parameter(3)
      b = f16[128,256]{1,0} broadcast(scale), dimensions={1}
      m = f16[128,256]{1,0} multiply(p0, b)
      d0 = f16[128,512]{1,0} dot(m, w0),
          lhs_contracting_dims={1}, rhs_contracting_dims={0}
      d1 = f16[128,512]{1,0} dot(m, w1),
          lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ROOT t = (f16[128,512]{1,0}, f16[128,512]{1,0}) tuple(d0, d1)
    })";
  HloModuleConfig config = GetModuleConfigForTest();
  DebugOptions& debug_options = config.mutable_debug_options();
  // Keeps the two dots apart, so that each gets its own GEMM fusion with its
  // own copy of the multiply.
  debug_options.set_xla_gpu_dot_merger_threshold_mb(0);
  debug_options.clear_xla_config_assigner_backends();
  debug_options.add_xla_config_assigner_backends(
      device_description().gpu_compute_capability().IsRocm()
          ? autotuner::Backend::HIPBLASLT_FISSION
          : autotuner::Backend::CUBLASLT_FISSION);
  debug_options.add_xla_config_assigner_backends(
      autotuner::Backend::NATIVE_EMITTER);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                       GetOptimizedModule(kHlo, config));
  const HloComputation* entry = optimized_module->entry_computation();
  EXPECT_EQ(absl::c_count_if(entry->instructions(),
                             [](const HloInstruction* instr) {
                               return instr->opcode() == HloOpcode::kCustomCall;
                             }),
            2)
      << optimized_module->ToString();
  EXPECT_EQ(
      absl::c_count_if(entry->instructions(),
                       [](const HloInstruction* instr) {
                         return instr->opcode() == HloOpcode::kFusion &&
                                instr->fused_expression_root()->opcode() ==
                                    HloOpcode::kMultiply;
                       }),
      1)
      << optimized_module->ToString();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo, config));
  EXPECT_TRUE(RunAndCompare(std::move(module), ErrorSpec{1e-2, 1e-2}));
}

class FloatNormalizationTest : public GpuCompilerTest,
                               public ::testing::WithParamInterface<
                                   std::pair<PrimitiveType, PrimitiveType>> {};

INSTANTIATE_TEST_SUITE_P(
    Fp8s, FloatNormalizationTest,
    ::testing::Values(
        std::make_pair(PrimitiveType::F8E4M3FN, PrimitiveType::F8E4M3FN),
        std::make_pair(PrimitiveType::F8E5M2, PrimitiveType::F8E4M3FN),
        std::make_pair(PrimitiveType::F8E4M3FN, PrimitiveType::F8E5M2),
        std::make_pair(PrimitiveType::F8E5M2, PrimitiveType::F8E5M2)),
    [](const ::testing::TestParamInfo<FloatNormalizationTest::ParamType>&
           info) {
      return absl::StrCat(
          primitive_util::LowercasePrimitiveTypeName(info.param.first), "_",
          primitive_util::LowercasePrimitiveTypeName(info.param.second));
    });

TEST_P(FloatNormalizationTest, Fp8Normalization) {
  const PrimitiveType lhs_type = GetParam().first;
  const PrimitiveType rhs_type = GetParam().second;

  se::GpuComputeCapability gpu_cc =
      device_description().gpu_compute_capability();
  se::CudaComputeCapability cuda_cc = get_cuda_cc();
  se::RocmComputeCapability rocm_cc =
      device_description().rocm_compute_capability();

  const std::string lhs_name =
      primitive_util::LowercasePrimitiveTypeName(lhs_type);
  const std::string rhs_name =
      primitive_util::LowercasePrimitiveTypeName(rhs_type);
  const std::string module_str = absl::Substitute(R"(
HloModule sch

ENTRY main {
  parameter = $0[1600,1600]{1,0} parameter(0)
  parameter.1 = $1[1600,1600]{1,0} parameter(1)
  neg = $1[1600,1600]{1,0} negate(parameter.1)
  dot = f16[1600,1600]{1,0} dot(parameter,neg), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  constant = f16[] constant(0)
  broadcast = f16[1600,1600]{1,0} broadcast(constant), dimensions={}
  ROOT maximum = f16[1600,1600]{1,0} maximum(dot,broadcast)
})",
                                                  lhs_name, rhs_name);

  auto optimize_module = [&](bool enable_triton, bool enable_blas,
                             bool enable_blas_fallback) {
    HloModuleConfig config;
    DebugOptions debug_options = GetDebugOptionsForTest();
    debug_options.set_xla_gpu_cublas_fallback(enable_blas_fallback);
    debug_options.set_xla_gpu_enable_triton_gemm(enable_triton);
    debug_options.set_xla_gpu_cudnn_gemm_fusion_level(0);
    if (!enable_blas) {
      debug_options.add_xla_disable_hlo_passes("cublas-gemm-rewriter");
    }
    config.set_debug_options(debug_options);
    config.set_num_partitions(1);

    return GetOptimizedModuleForExecutable(module_str, config);
  };

  const std::string triton_keep_types = absl::Substitute(
      R"(CHECK: fusion($0{{[^)]*}}, $1{{[^)]*}}){{.*}}"kind":"{{__triton_gemm|__triton_nested_gemm_fusion}}")",
      lhs_name, rhs_name);
  const std::string cublaslt_keep_types = absl::Substitute(
      R"(CHECK: custom-call($0{{[^)]*}}, $1{{[^)]*}}){{.*}}custom_call_target="__cublas$$lt$$matmul$$f8")",
      lhs_name, rhs_name);
  const std::string cublas_convert_to_f16 =
      R"(CHECK: custom-call(f16{{.*}}, f16{{.*}}){{.*}}custom_call_target="{{__cublas\$lt\$matmul}}")";
  const std::string fallback_convert_to_f16 =
      R"(CHECK: dot(f16{{[^)]*}}, f16{{[^)]*}}))";

  HloPrintOptions print_options =
      HloPrintOptions().set_print_operand_shape(true);
  {
    // Triton enabled, no fallback.
    ASSERT_OK_AND_ASSIGN(auto optimized_module_no_fallback_and_executable,
                         optimize_module(/*enable_triton=*/true,
                                         /*enable_blas=*/true,
                                         /*enable_blas_fallback=*/false));
    // Triton supports f8e4m3fn on Hopper and f8e5m2 on Ampere.
    const std::string triton_expected_check =
        (cuda_cc.IsAtLeastHopper() ||
         (cuda_cc.IsAtLeastAmpere() && lhs_type == F8E5M2 &&
          rhs_type == F8E5M2) ||
         gpu_cc.IsRocm())
            ? triton_keep_types
            : cublas_convert_to_f16;
    ASSERT_OK_AND_ASSIGN(
        bool filecheck_matched,
        RunFileCheck(
            optimized_module_no_fallback_and_executable.first->ToString(
                print_options),
            triton_expected_check));
    EXPECT_TRUE(filecheck_matched);
  }

  {
    // Triton disabled, BLAS enabled.
    ASSERT_OK_AND_ASSIGN(auto optimized_module_no_triton_and_executable,
                         optimize_module(/*enable_triton=*/false,
                                         /*enable_blas=*/true,
                                         /*enable_blas_fallback=*/true));
    // cuBLASlt is only available on Hopper and it doesn't support
    // f8e5m2×f8e5m2.
    const std::string blas_expected_check =
        ((rocm_cc.has_ocp_fp8_support() || cuda_cc.IsAtLeastHopper()) &&
         !(lhs_type == F8E5M2 && rhs_type == F8E5M2))
            ? cublaslt_keep_types
            : cublas_convert_to_f16;

    ASSERT_OK_AND_ASSIGN(
        bool filecheck_matched,
        RunFileCheck(optimized_module_no_triton_and_executable.first->ToString(
                         print_options),
                     blas_expected_check));
    EXPECT_TRUE(filecheck_matched);
  }

  {
    // Neither Triton nor BLAS enabled, always fall back.
    ASSERT_OK_AND_ASSIGN(auto optimized_module_nothing_and_executable,
                         optimize_module(/*enable_triton=*/false,
                                         /*enable_blas=*/false,
                                         /*enable_blas_fallback=*/false));
    ASSERT_OK_AND_ASSIGN(
        bool filecheck_matched,
        RunFileCheck(optimized_module_nothing_and_executable.first->ToString(
                         print_options),
                     fallback_convert_to_f16));
    EXPECT_TRUE(filecheck_matched);
  }
}

bool HasBlockLevelFusionConfig(const HloInstruction* fusion) {
  return fusion->opcode() == HloOpcode::kFusion &&
         fusion->has_backend_config() &&
         fusion->backend_config<GpuBackendConfig>().ok() &&
         fusion->backend_config<GpuBackendConfig>()
             ->fusion_backend_config()
             .has_block_level_fusion_config();
}

TEST_F(GpuCompilerTest,
       LoopFusionRootedInTransposeIsRewrittenToBlockLevelByDefaultPostAmpere) {
  constexpr absl::string_view transpose_fusion_module = R"(
transpose {
  p0 = f32[1024,1024,1024] parameter(0)
  ROOT transpose = f32[1024,1024,1024] transpose(p0), dimensions={2,1,0}
}

ENTRY main {
  p0 = f32[1024,1024,1024] parameter(0)
  ROOT fusion = f32[1024,1024,1024] fusion(p0), kind=kLoop, calls=transpose
})";

  // Disable autotuning as this test is attempting to test a heuristic, but
  // autotuning tests both cases, and is not guaranteed to be deterministic.
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_autotune_level(0);
  ASSERT_OK_AND_ASSIGN(
      auto optimized_module_and_executable,
      GetOptimizedModuleForExecutable(transpose_fusion_module, config));
  const HloModule* optimized_module = optimized_module_and_executable.first;

  if (IsBlockLevelDispatchEnabled()) {
    EXPECT_TRUE(HasBlockLevelFusionConfig(
        optimized_module->entry_computation()->root_instruction()));
  } else {
    EXPECT_FALSE(HasBlockLevelFusionConfig(
        optimized_module->entry_computation()->root_instruction()));
  }
}

TEST_F(GpuCompilerTest, KLoopTransposeWithBitcastDefaultsToBlockLevel) {
  if (!IsBlockLevelDispatchEnabled()) {
    GTEST_SKIP() << "Block-level dispatch requires Ampere+ or ROCm.";
  }

  // If this test starts failing, then it's likely that this no longer generates
  // a kLoop transpose. That's great---it probably means the rewrite in question
  // is no longer necessary!
  constexpr absl::string_view power_of_two_transpose_string = R"(
ENTRY main {
  p0 = f32[1024,4096]{1,0} parameter(0)
  reshape = f32[1024,1024,4]{2,1,0} reshape(p0)
  ROOT transpose = f32[4,1024,1024]{2,1,0} transpose(reshape), dimensions={2,1,0}
})";
  // Disable autotuning as this test is attempting to test a heuristic, but
  // autotuning tests both cases, and is not guaranteed to be deterministic.
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_autotune_level(0);
  ASSERT_OK_AND_ASSIGN(
      auto power_of_two_transpose_optimized_module_and_executable,
      GetOptimizedModuleForExecutable(power_of_two_transpose_string, config));
  EXPECT_TRUE(HasBlockLevelFusionConfig(
      power_of_two_transpose_optimized_module_and_executable.first
          ->entry_computation()
          ->root_instruction()));

  // Even when the small minor dimension is not a power of two,
  // HoistFusionBoundaryBitcasts hoists the bitcast out of the kLoop transpose
  // fusion so that the pure transpose defaults to block-level emission.
  constexpr absl::string_view non_power_of_two_transpose_string = R"(
ENTRY main {
  p0 = f32[1024,6144]{1,0} parameter(0)
  reshape = f32[1024,1024,6]{2,1,0} reshape(p0)
  ROOT transpose = f32[6,1024,1024]{2,1,0} transpose(reshape), dimensions={2,1,0}
})";

  ASSERT_OK_AND_ASSIGN(auto non_power_of_two_transpose_module_and_executable,
                       GetOptimizedModuleForExecutable(
                           non_power_of_two_transpose_string, config));
  const HloModule* non_power_of_two_transpose_optimized_module =
      non_power_of_two_transpose_module_and_executable.first;
  EXPECT_TRUE(HasBlockLevelFusionConfig(
      non_power_of_two_transpose_optimized_module->entry_computation()
          ->root_instruction()));
}

TEST_F(GpuCompilerTest, NoRaceConditionInParallelCompilation) {
  // This test will fail under TSAN if there is a race condition somewhere.

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "test_pool", 2);

  // Running two compilations on different threads is enough.
  // If there is some unsynchronized memory access, TSAN will report it.
  constexpr int kNumOfParallelCompilations = 2;

  for (int i = 0; i < kNumOfParallelCompilations; ++i) {
    thread_pool.Schedule([&]() {
      HloModuleConfig config;
      DebugOptions debug_options = GetDebugOptionsForTest();
      config.set_debug_options(debug_options);
      // The contents on this module don't matter that much, but it should
      // be something going through the autotuner.
      ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                           ParseAndReturnVerifiedModule(R"(
HloModule module

triton_gemm_dot {
  p0 = s8[10,10] parameter(0)
  p1 = f32[10,10] parameter(1)
  c0 = f32[10,10] convert(p0)
  ROOT dot.0 = f32[10,10] dot(c0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY entry {
  p0 = s8[10,10] parameter(0)
  p1 = f32[10,10] parameter(1)
  s = f32[10,10] sqrt(p1)
  d = f32[10,10] fusion(p0, p1), kind=kCustom, calls=triton_gemm_dot
  ROOT r = f32[10,10] add(d, s)
})",
                                                        config));
      ASSERT_OK_AND_ASSIGN(std::unique_ptr<OpaqueExecutable> executable,
                           CreateExecutable(module->Clone(),
                                            /*run_hlo_passes=*/true));
    });
  }
}

MATCHER_P(ThunkKindIs, kind, "") {
  return ExplainMatchResult(::testing::Eq(kind), arg->kind(), result_listener);
}

TEST_F(GpuCompilerTest, StreamAnnotationThunkTest) {
  const absl::string_view hlo_text = R"(
HloModule composite

async_call {
  p0 = f32[32,32] parameter(0)
  p1 = f32[32,32] parameter(1)
  gemm = (f32[32,32], s8[8192]) custom-call(p0, p1), custom_call_target="__cublas$lt$matmul",
    backend_config={
      "gemm_backend_config":{"alpha_real":1,"alpha_imag":0,"beta":0,
      "dot_dimension_numbers":
        {"lhs_contracting_dimensions":["1"],"rhs_contracting_dimensions":["0"]},
      "precision_config":{"operand_precision":["DEFAULT","DEFAULT"]},
      "lhs_stride":"1024","rhs_stride":"1024"}}
  ROOT get-tuple-element = f32[32,32] get-tuple-element(gemm), index=0
}

ENTRY main {
  p0 = f32[32,32] parameter(0)
  p1 = f32[32,32] parameter(1)
  call-start = ((f32[32,32], f32[32,32]), f32[32,32]) call-start(p0, p1),
    to_apply=async_call,
    frontend_attributes={_xla_stream_annotation="1"}
  ROOT call-done = f32[32,32]{1,0} call-done(call-start),
    frontend_attributes={_xla_stream_annotation="1"}
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));

  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology =
      GetSingleDeviceGpuTopology(/*platform_version=*/"", gpu_target_config());
  compile_options.early_exit_with_layouts = false;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      compiler()->RunBackend(std::move(module), /*executor=*/nullptr,
                             compile_options));
  std::unique_ptr<GpuExecutable> gpu_exec(
      static_cast<GpuExecutable*>(executable.release()));

  EXPECT_THAT(gpu_exec->thunk_executor().thunks(),
              ::testing::ElementsAre(ThunkKindIs(Thunk::kAsyncStart),
                                     ThunkKindIs(Thunk::kAsyncDone)));

  // Within the async start thunk, there should only be a single gemm thunk.
  auto async_start_thunk = static_cast<AsyncStartThunk*>(
      gpu_exec->thunk_executor().thunks()[0].get());
  EXPECT_EQ(async_start_thunk->thunks().size(), 1);
  EXPECT_THAT(async_start_thunk->thunks(),
              ::testing::ElementsAre(ThunkKindIs(Thunk::kCublasLtMatmul)));
}

TEST_F(GpuCompilerTest, SanitizesConstantNamesInParallelExecutionThread) {
  constexpr absl::string_view kHloText = R"(
HloModule m

f {
  ROOT c.1 = f32[] constant(41)
}

ENTRY main {
  ROOT call = f32[] call(),
    to_apply=f,
    frontend_attributes={_xla_stream_annotation="1"}
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));

  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology =
      GetSingleDeviceGpuTopology(/*platform_version=*/"", gpu_target_config());
  compile_options.early_exit_with_layouts = false;

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      compiler()->RunHloPasses(std::move(module), /*executor=*/nullptr,
                               compile_options));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      compiler()->RunBackend(std::move(optimized_module),
                             /*executor=*/nullptr, compile_options));
}

TEST_F(GpuCompilerTest, StreamAnnotationThunkTestFDO) {
  constexpr absl::string_view hlo_text = R"(
HloModule composite

async_call {
  p0 = f32[32,32] parameter(0)
  p1 = f32[32,32] parameter(1)
  gemm = (f32[32,32], s8[8192]) custom-call(p0, p1), custom_call_target="__cublas$lt$matmul",
    backend_config={
      "gemm_backend_config":{"alpha_real":1,"alpha_imag":0,"beta":0,
      "dot_dimension_numbers":
        {"lhs_contracting_dimensions":["1"],"rhs_contracting_dimensions":["0"]},
      "precision_config":{"operand_precision":["DEFAULT","DEFAULT"]},
      "lhs_stride":"1024","rhs_stride":"1024"}}
  ROOT get-tuple-element = f32[32,32] get-tuple-element(gemm), index=0
}, execution_thread="explicit"

ENTRY main {
  p0 = f32[32,32] parameter(0)
  p1 = f32[32,32] parameter(1)
  call-start = ((f32[32,32], f32[32,32]), f32[32,32]) call-start(p0, p1),
    to_apply=async_call,
    frontend_attributes={_xla_stream_annotation="1"}
  ROOT call-done = f32[32,32]{1,0} call-done(call-start),
    frontend_attributes={_xla_stream_annotation="1"}
})";

  const absl::string_view fdo_profile = R"pb(
    costs { name: "cp" cost_us: 100.0 }
  )pb";

  HloModuleConfig config = GetModuleConfigForTest(1, 1);  // Default values.
  config.set_fdo_profile(fdo_profile);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text, config));

  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology =
      GetSingleDeviceGpuTopology(/*platform_version=*/"", gpu_target_config());
  compile_options.early_exit_with_layouts = false;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      compiler()->RunBackend(std::move(module), /*executor=*/nullptr,
                             compile_options));
  std::unique_ptr<GpuExecutable> gpu_exec(
      static_cast<GpuExecutable*>(executable.release()));

  EXPECT_THAT(gpu_exec->thunk_executor().thunks(),
              ::testing::ElementsAre(ThunkKindIs(Thunk::kAsyncStart),
                                     ThunkKindIs(Thunk::kAsyncDone)));

  // Within the async start thunk, there should only be a single gemm thunk.
  auto async_start_thunk = static_cast<AsyncStartThunk*>(
      gpu_exec->thunk_executor().thunks()[0].get());
  EXPECT_EQ(async_start_thunk->thunks().size(), 1);
  EXPECT_THAT(async_start_thunk->thunks(),
              ::testing::ElementsAre(ThunkKindIs(Thunk::kCublasLtMatmul)));
}

using GpuCompilerPassTest = GpuCompilerTest;

TEST_F(GpuCompilerPassTest,
       GpuCompilerRunsTritonGemmRewriterByDefaultFromAmpere) {
  bool is_rocm = device_description().gpu_compute_capability().IsRocm();

  bool expect_triton_gemm_rewriter_has_run =
      get_cuda_cc().IsAtLeastAmpere() || is_rocm;

  constexpr absl::string_view constant_module = R"(
HloModule noop

ENTRY main {
  ROOT constant = f32[] constant(0)
})";

  HloModuleConfig config = GetModuleConfigForTest();
  ASSERT_OK_AND_ASSIGN(
      auto optimized_module_and_executable,
      GetOptimizedModuleForExecutable(constant_module, config));
  const HloModule* optimized_module = optimized_module_and_executable.first;
  const HloModuleMetadataProto& module_metadata =
      optimized_module->metadata().proto();

  bool triton_gemm_rewriter_has_run = false;
  for (const HloPassMetadata& pass_metadata : module_metadata.pass_metadata()) {
    triton_gemm_rewriter_has_run |=
        pass_metadata.pass_name() == "triton-gemm-rewriter";
  }

  EXPECT_EQ(triton_gemm_rewriter_has_run, expect_triton_gemm_rewriter_has_run);
}

class PassOrderTest : public GpuCompilerTest {
 public:
  struct PassRange {
    int first_pass_run_index;
    int second_pass_run_index;
  };
  void SetDebugOptions(const DebugOptions& options) {
    HloModuleConfig config = GetModuleConfigForTest();
    config.set_debug_options(options);
    CompileModule(config);
  }

  bool IsLayoutNormalizationEnabled() {
    return !GetModuleConfigForTest()
                .debug_options()
                .xla_gpu_disable_layout_normalization();
  }

  // Fails if any of the passes matching `other_pass_regex` runs before
  // the first occurrence of the pass matching `first_pass_regex`.
  void VerifyPassRunsAtLeastOnceBefore(absl::string_view first_pass_regex,
                                       absl::string_view other_pass_regex) {
    if (!optimized_module_) {
      CompileModule(GetModuleConfigForTest());
    }
    int first_pass_first_run = std::numeric_limits<int>::max();
    int other_pass_first_run = std::numeric_limits<int>::max();
    int run_index = 0;
    for (const HloPassMetadata& pass_metadata :
         optimized_module_->metadata().proto().pass_metadata()) {
      if (RE2::FullMatch(pass_metadata.pass_name(), first_pass_regex)) {
        VLOG(2) << "Pass " << pass_metadata.pass_name()
                << " matches first_pass_regex." << std::endl;
        first_pass_first_run = std::min(first_pass_first_run, run_index);
      }
      if (RE2::FullMatch(pass_metadata.pass_name(), other_pass_regex)) {
        VLOG(2) << "Pass " << pass_metadata.pass_name()
                << " matches other_pass_regex." << std::endl;
        other_pass_first_run = std::min(other_pass_first_run, run_index);
      }
      ++run_index;
    }

    EXPECT_NE(first_pass_first_run, std::numeric_limits<int>::max())
        << "Did not run a pass matching " << first_pass_regex;
    EXPECT_NE(other_pass_first_run, std::numeric_limits<int>::max())
        << "Did not run a pass matching " << other_pass_regex;
    EXPECT_LE(first_pass_first_run, other_pass_first_run)
        << "A pass matching " << first_pass_regex
        << " did not run before passes matching " << other_pass_regex;
  }

  // Fails if any of the passes with names matching the regular expression
  // `first_pass_regex` run after any of the passes matching `last_pass_regex`
  // or if none of the executed passes matches `first_pass_regex` or
  // `last_pass_regex`. Returns a PassRange with the latest run index of any
  // passes with names matching `first_pass_regex` and the earliest run index of
  // any passes with names matching 'last_pass_regex'. Passes matching both
  // regexes will be counted towards last_pass (i.e., overlap of the two ranges
  // is allowed).
  PassRange VerifyPassOrder(absl::string_view first_pass_regex,
                            absl::string_view last_pass_regex,
                            bool include_pipeline_name = false) {
    if (!optimized_module_) {
      CompileModule(GetModuleConfigForTest());
    }
    int first_pass_latest_run = -1;
    int last_pass_earliest_run = std::numeric_limits<int>::max();
    int run_index = 0;
    for (const HloPassMetadata& pass_metadata :
         optimized_module_->metadata().proto().pass_metadata()) {
      std::string name = pass_metadata.pass_name();
      if (include_pipeline_name) {
        name = absl::StrCat(pass_metadata.pipeline_name(), ".",
                            pass_metadata.pass_name());
      }
      if (RE2::FullMatch(name, last_pass_regex)) {
        VLOG(2) << "Pass " << pass_metadata.pass_name()
                << " matches last_pass_regex." << std::endl;
        last_pass_earliest_run = std::min(last_pass_earliest_run, run_index);
      } else if (RE2::FullMatch(name, first_pass_regex)) {
        VLOG(2) << "Pass " << pass_metadata.pass_name()
                << " matches first_pass_regex." << std::endl;
        first_pass_latest_run = std::max(first_pass_latest_run, run_index);
      }
      ++run_index;
    }

    EXPECT_GT(first_pass_latest_run, -1)
        << "Did not run a pass matching " << first_pass_regex;
    EXPECT_LT(last_pass_earliest_run, std::numeric_limits<int>::max())
        << "Did not run a pass matching " << last_pass_regex;
    EXPECT_LT(first_pass_latest_run, last_pass_earliest_run)
        << "One or more passes matching " << first_pass_regex
        << " ran after passes matching " << last_pass_regex;
    return {first_pass_latest_run, last_pass_earliest_run};
  }

 protected:
  // Compiles a dummy module with the given configuration, running all passes,
  // including the ones in RunBackend. This is important because otherwise, we
  // might miss some passes when verifying pass order.
  void CompileModule(const HloModuleConfig& config) {
    constexpr absl::string_view constant_module = R"(
        ENTRY main {
          ROOT constant = f32[] constant(0)
        })";
    ASSERT_OK_AND_ASSIGN(
        std::tie(optimized_module_, compiled_executable_),
        GetOptimizedModuleForExecutable(constant_module, config));
  }

  // Owns the optimized_module_ below.
  std::unique_ptr<OpaqueExecutable> compiled_executable_ = nullptr;
  const HloModule* optimized_module_ = nullptr;
};

TEST_F(PassOrderTest, PassesAreRunInCorrectOrder) {
  VerifyPassOrder(/*first_pass_regex=*/"layout-assignment",
                  /*last_pass_regex=*/"priority-fusion");
  if (IsLayoutNormalizationEnabled()) {
    VerifyPassOrder(/*first_pass_regex=*/"layout-assignment",
                    /*last_pass_regex=*/"layout_normalization");
  }
}

TEST_F(PassOrderTest, OffloadingPassesAreRunInCorrectOrder) {
  // HostOffloadLegalize must run before LayoutNormalization to prevent
  // the creation of invalid transpose/bitcast operations within
  // host memory offloading segments.
  if (IsLayoutNormalizationEnabled()) {
    VerifyPassRunsAtLeastOnceBefore(
        /*first_pass_regex=*/"host-offload-legalize",
        /*other_pass_regex=*/"layout_normalization");
  }
}

TEST_F(PassOrderTest,
       SortRewriterRunsBeforeStableSortExpanderAndComparisonExpander) {
  VerifyPassOrder(/*first_pass_regex=*/"sort-rewriter",
                  /*last_pass_regex=*/"stable-sort-expander");
  VerifyPassRunsAtLeastOnceBefore(
      /*first_pass_regex=*/"sort-rewriter",
      /*other_pass_regex=*/"comparison-expander");
}

TEST_F(PassOrderTest, EighExpanderRunsBeforeSortRewriterAndComparisonExpander) {
  VerifyPassOrder(/*first_pass_regex=*/"eigh_expander",
                  /*last_pass_regex=*/"sort-rewriter");
  VerifyPassOrder(/*first_pass_regex=*/"eigh_expander",
                  /*last_pass_regex=*/"comparison-expander");
}

TEST_F(PassOrderTest,
       AllGatherDynamicSliceSimplifierRunsAfterAllGatherOptimizer) {
  VerifyPassOrder(
      /*first_pass_regex=*/".*all-gather-optimizer.*",
      /*last_pass_regex=*/".*all-gather-dynamic-slice-simplifier.*");
}

TEST_F(PassOrderTest, StableSortExpanderRunsAfterDynamicPadder) {
  VerifyPassOrder(
      /*first_pass_regex=*/"dynamic_padder",
      /*last_pass_regex=*/"stable-sort-expander");
}

TEST_F(PassOrderTest, ScatterExpandersRunAfterDynamicPadder) {
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options()
      .set_xla_gpu_enable_scatter_determinism_expander(true);
  CompileModule(config);
  for (absl::string_view pass :
       {"select_and_scatter_expander", "scatter_determinism_expander",
        "scatter_expander", "gpu_scatter_expander"}) {
    VerifyPassOrder(/*first_pass_regex=*/"dynamic_padder",
                    /*last_pass_regex=*/pass);
  }
}

MATCHER_P(HasExpectedPasses, expected_pass_names, "") {
  std::vector<absl::string_view> run_pass_names;
  HloModuleMetadataProto metadata = arg->metadata().proto();
  run_pass_names.reserve(metadata.pass_metadata_size());
  for (auto& pass_metadata : metadata.pass_metadata()) {
    run_pass_names.push_back(pass_metadata.pass_name());
  }
  return Matches(IsSupersetOf(expected_pass_names))(run_pass_names);
}

TEST_F(PassOrderTest, OptimizationLevelO2RunsSpecifiedPasses) {
  HloModuleConfig config = GetModuleConfigForTest();
  CompileModule(config);

  // Make sure passes are not enabled by default.
  std::vector<std::string> kExpectedPasses = {
      "loop-double-buffer-transformer",
      "collective-pipeliner-forward",
      "collective-pipeliner-backward",
      "latency-hiding-scheduler",
  };
  EXPECT_THAT(optimized_module_, Not(HasExpectedPasses(kExpectedPasses)));

  // Make sure only after setting the correct optimization effort they are
  // enabled.
  config.set_optimization_level(ExecutionOptions::EFFORT_O2);
  CompileModule(config);
  EXPECT_THAT(optimized_module_, HasExpectedPasses(kExpectedPasses));
}

TEST_F(PassOrderTest, LHSRunsIfProfileDataIsAvailable) {
  HloModuleConfig config = GetModuleConfigForTest();

  // Make sure LHS is off by default.
  std::vector<std::string> kExpectedPasses = {
      "latency-hiding-scheduler",
  };
  CompileModule(config);

  // Make sure we turn the LHS on with we schedule with profile data.
  const absl::string_view kProfile = R"pb(
    costs { name: "cp" cost_us: 100.0 }
  )pb";
  config.set_fdo_profile(kProfile);
  CompileModule(config);

  EXPECT_THAT(optimized_module_, HasExpectedPasses(kExpectedPasses));
}

TEST_F(PassOrderTest, LayoutNormalizationRunsUnlessDisabled) {
  const std::vector<std::string> layout_normalization_passes = {
      "layout_normalization",
  };
  HloModuleConfig config = GetModuleConfigForTest();

  // The default configuration must follow the default value of the flag.
  CompileModule(config);
  if (IsLayoutNormalizationEnabled()) {
    EXPECT_THAT(optimized_module_,
                HasExpectedPasses(layout_normalization_passes));
  } else {
    EXPECT_THAT(optimized_module_,
                Not(HasExpectedPasses(layout_normalization_passes)));
  }

  config.mutable_debug_options().set_xla_gpu_disable_layout_normalization(
      false);
  CompileModule(config);
  EXPECT_THAT(optimized_module_,
              HasExpectedPasses(layout_normalization_passes));

  config.mutable_debug_options().set_xla_gpu_disable_layout_normalization(true);
  CompileModule(config);
  EXPECT_THAT(optimized_module_,
              Not(HasExpectedPasses(layout_normalization_passes)));
}

TEST_F(PassOrderTest, ConfigAssignerRunsAfterGemmFusion) {
  if (!get_cuda_cc().IsAtLeastAmpere()) {
    GTEST_SKIP() << "GemmFusion requires Ampere+ to run.";
  }
  VerifyPassRunsAtLeastOnceBefore("triton-gemm-rewriter", "config-assigner");
}

TEST_F(PassOrderTest, ConvertTritonGemmConfigRunsAfterConfigAssigner) {
  VerifyPassRunsAtLeastOnceBefore("config-assigner",
                                  "convert_triton_gemm_config");
}

TEST_F(PassOrderTest,
       ReducePrecisionIsRemovedAfterAllCallsToSimplifyFPConversions) {
  // Because of an issue with JAX remat and `SimplifyFPConversions` (see PR:
  // https://github.com/jax-ml/jax/pull/22244), we can only eliminate the
  // no-op reduce-precision operations after the last call to
  // `SimplifyFPConversions`. No-op reduce-precisions are removed within
  // algebraic simplifier, if the option to remove them is set. In the compiler
  // pipeline, this is done as a subpipeline, which should be after the last
  // invocation of SimplifyFPConversions.
  VerifyPassOrder("simplify-fp-conversions",
                  "remove-no-op-reduce-precision-algebraic-simplifier");
}

// Tests that passes are converging and pipelines reach a fix point.
class FixPointTest : public HloInterpreterReferenceMixin<HloTestBase> {
 public:
  void ExpectPipelinesReachFixedPoint(absl::string_view module_text) {
    ASSERT_OK_AND_ASSIGN(
        auto optimized_module_and_executable,
        GetOptimizedModuleForExecutable(module_text, GetModuleConfigForTest()));
    const HloModule* optimized_module = optimized_module_and_executable.first;

    std::string last_pipeline_name;
    int count = 0;
    for (const HloPassMetadata& pass_metadata :
         optimized_module->metadata().proto().pass_metadata()) {
      if (pass_metadata.pass_name() != "pipeline-start") {
        continue;
      }
      VLOG(2) << "pipeline: " << pass_metadata.pipeline_name();
      if (pass_metadata.pipeline_name() != last_pipeline_name) {
        count = 0;
        last_pipeline_name = pass_metadata.pipeline_name();
      }
      count++;
      // 25 is a default iteration limit of HloPassFix.
      EXPECT_LT(count, 25) << "Pipeline '" << pass_metadata.pipeline_name()
                           << "' ran " << count
                           << " times. That is likely an indication that the "
                              "pipeline is not reaching a fixed point.";
    }
  }
};

TEST_F(FixPointTest, Constant) {
  ExpectPipelinesReachFixedPoint(R"(ENTRY main {
  ROOT constant = f32[] constant(0)
})");
}

TEST_F(FixPointTest, ReshapeTranspose) {
  ExpectPipelinesReachFixedPoint(R"(ENTRY main {
p0 = f32[1024,4096]{1,0} parameter(0)
reshape = f32[1024,1024,4]{2,1,0} reshape(p0)
ROOT transpose = f32[4,1024,1024]{2,1,0} transpose(reshape), dimensions={2,1,0}
})");
}

TEST_F(FixPointTest, DotWithBatchDims) {
  // Reduced test case for b/383729716.
  ExpectPipelinesReachFixedPoint(R"(ENTRY main {
p0 = f32[8,4,64]{2,1,0} parameter(0)
p1 = f32[4,64,1024] parameter(1)
ROOT dot = f32[4,8,1024]{2,1,0} dot(p0, p1), lhs_batch_dims={1}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={1}
})");
}

TEST_F(FixPointTest, DotWithReshapes) {
  // Reduced test case for b/383729716.
  ExpectPipelinesReachFixedPoint(
      R"(ENTRY main {
tmp_0 = f64[3]{0} parameter(0)
tmp_1 = f64[3,1]{1,0} reshape(tmp_0)
tmp_2 = f64[3]{0} reshape(tmp_1)
tmp_3 = f64[3]{0} transpose(tmp_2), dimensions={0}
tmp_4 = f64[3,1]{1,0} reshape(tmp_3)
tmp_5 = f64[2]{0} parameter(1)
tmp_6 = f64[1,2]{1,0} reshape(tmp_5)
tmp_7 = f64[2]{0} reshape(tmp_6)
tmp_8 = f64[2]{0} transpose(tmp_7), dimensions={0}
tmp_9 = f64[1,2]{1,0} reshape(tmp_8)
tmp_10 = f64[3,2]{1,0} dot(tmp_4, tmp_9), lhs_contracting_dims={1}, rhs_contracting_dims={0}
ROOT tmp_11 = f64[3,2]{1,0} reshape(tmp_10)
})");
}

TEST_F(GpuCompilerTest, CompilingSortsWorksWithoutDevice) {
  constexpr absl::string_view kHlo = R"(
HloModule TestModule

%compare {
  %lhs = f32[] parameter(0)
  %rhs = f32[] parameter(1)
  ROOT %lt = pred[] compare(%lhs, %rhs), direction=LT
}

ENTRY %main {
  %input = f32[1000] parameter(0)
  ROOT %sort = f32[1000] sort(%input), dimensions={0}, to_apply=%compare
})";

  HloModuleConfig config;
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_gpu_enable_cub_radix_sort(true);

  std::string target_file;
  ASSERT_TRUE(tsl::Env::Default()->LocalTempFilename(&target_file));
  ASSERT_OK(tsl::WriteTextProto(tsl::Env::Default(), target_file,
                                gpu_target_config().ToProto()));
  debug_options.set_xla_gpu_target_config_filename(target_file);
  config.set_debug_options(debug_options);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo, config));

  ASSERT_OK(compiler()->RunHloPasses(std::move(module), nullptr, nullptr));
}

TEST_F(GpuCompilerTest, CompilingAndCollectingMetadata) {
  constexpr absl::string_view kHlo = R"(
    HloModule cluster

    ENTRY main {
      cst = f32[1]{0} constant({0})
      ROOT tuple_out = (f32[1]{0}, f32[1]{0}, f32[1]{0}, f32[1]{0}) tuple(cst, cst, cst, cst)
    }
  )";

  HloModuleConfig config;
  DebugOptions debug_options = GetDebugOptionsForTest();

  std::string target_file;
  ASSERT_TRUE(tsl::Env::Default()->LocalTempFilename(&target_file));
  ASSERT_OK(tsl::WriteTextProto(tsl::Env::Default(), target_file,
                                gpu_target_config().ToProto()));
  debug_options.set_xla_gpu_target_config_filename(target_file);
  config.set_debug_options(debug_options);
  ASSERT_OK_AND_ASSIGN(auto exe_module_and_executable,
                       GetOptimizedModuleForExecutable(kHlo, config));
  const HloModule* exe_module = exe_module_and_executable.first;
  const HloModuleMetadataProto& exe_metadata = exe_module->metadata().proto();
  for (int pass = 0; pass < exe_metadata.pass_metadata().size(); pass++) {
    const HloPassMetadata& pass_metadata = exe_metadata.pass_metadata(pass);
    EXPECT_NE(pass_metadata.pass_id(), 0);
    EXPECT_FALSE(pass_metadata.pass_name().empty());
    EXPECT_FALSE(pass_metadata.pipeline_name().empty());
    EXPECT_EQ(pass_metadata.module_id(), exe_module->unique_id());
    EXPECT_GT(pass_metadata.start_timestamp_usec(), 0);
    EXPECT_LE(pass_metadata.start_timestamp_usec(),
              pass_metadata.end_timestamp_usec());
  }
}

TEST_F(GpuCompilerTest, CommandBufferConversionPassRuns) {
  const char* hlo_text = R"(
HloModule test

ENTRY main {
  a = f32[2,2] parameter(0)
  b = f32[2,2] parameter(1)
  ROOT dot = f32[2,2] dot(a, b), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(hlo_text));

  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
  debug_options.set_xla_gpu_graph_min_graph_size(1);

  hlo_module->mutable_config().set_debug_options(debug_options);

  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology =
      GetSingleDeviceGpuTopology(/*platform_version=*/"", gpu_target_config());
  compile_options.early_exit_with_layouts = false;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      compiler()->RunBackend(std::move(hlo_module), /*executor=*/nullptr,
                             compile_options));
  std::unique_ptr<GpuExecutable> gpu_exec(
      static_cast<GpuExecutable*>(executable.release()));
  const ThunkSequence& thunks = gpu_exec->thunk_executor().thunks();
  ASSERT_EQ(thunks.size(), 1);
  EXPECT_EQ(thunks[0]->kind(), Thunk::Kind::kCommandBuffer);
}

// A collective permute with no source-target pairs delivers no data to any
// participant, so every participant's output is zeroed. The emitter must
// produce a memzero rather than a collective thunk, which would pointlessly
// acquire a communicator (and fail outright on builds without collectives
// support).
TEST_F(GpuCompilerTest, CollectivePermuteWithNoSourceTargetPairsEmitsMemzero) {
  const char* hlo_text = R"(
HloModule test

ENTRY main {
  p = u32[2] parameter(0)
  ROOT permute = u32[2] collective-permute(p), source_target_pairs={}
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(hlo_text));

  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology =
      GetSingleDeviceGpuTopology(/*platform_version=*/"", gpu_target_config());
  compile_options.early_exit_with_layouts = false;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      compiler()->RunBackend(std::move(hlo_module), /*executor=*/nullptr,
                             compile_options));
  GpuExecutable* gpu_exec = absl::down_cast<GpuExecutable*>(executable.get());
  ASSERT_NE(gpu_exec, nullptr);

  std::vector<Thunk::Kind> kinds;
  kinds.reserve(gpu_exec->thunk_executor().thunks().size());
  for (const auto& thunk : gpu_exec->thunk_executor().thunks()) {
    kinds.push_back(thunk->kind());
  }
  using ::testing::ElementsAre;
  EXPECT_THAT(kinds, ElementsAre(Thunk::Kind::kMemzero));
}

TEST_F(GpuCompilerTest, CollectiveCommandBuffersKeepCollectivesOutOfOutputs) {
  constexpr absl::string_view kHloText = R"(
HloModule test

add {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

exponential {
  p = f32[1024] parameter(0)
  ROOT e = f32[1024] exponential(p)
}

negate {
  p = f32[1024] parameter(0)
  ROOT n = f32[1024] negate(p)
}

ENTRY main {
  p0 = f32[1024] parameter(0)
  ar = f32[1024] all-reduce(p0), replica_groups={}, to_apply=add
  e = f32[1024] fusion(ar), kind=kLoop, calls=exponential
  ROOT n = f32[1024] fusion(e), kind=kLoop, calls=negate
}
)";

  auto all_reduce_maybe_live_out =
      [&](DebugOptions::CommandBufferUpdateMode update_mode,
          std::optional<bool> keep_collectives_out_of_outputs)
      -> absl::StatusOr<bool> {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAndReturnVerifiedModule(kHloText));
    DebugOptions& debug_options =
        module->mutable_config().mutable_debug_options();
    // Test keep_collectives_out_of_outputs without general temp isolation.
    debug_options.set_xla_gpu_experimental_temp_buffer_mode(
        DebugOptions::TEMPS_MAY_SHARE_OUTPUTS);
    debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES);
    debug_options.set_xla_gpu_command_buffer_update_mode(update_mode);
    if (keep_collectives_out_of_outputs.has_value()) {
      debug_options.set_xla_gpu_command_buffer_keep_collectives_out_of_outputs(
          *keep_collectives_out_of_outputs);
    } else {
      EXPECT_FALSE(
          debug_options
              .has_xla_gpu_command_buffer_keep_collectives_out_of_outputs());
    }

    Compiler::CompileOptions compile_options;
    compile_options.gpu_topology = GetSingleDeviceGpuTopology(
        /*platform_version=*/"", gpu_target_config());
    compile_options.early_exit_with_layouts = false;
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<Executable> executable,
        compiler()->RunBackend(std::move(module), /*executor=*/nullptr,
                               compile_options));
    auto* gpu_executable = absl::down_cast<GpuExecutable*>(executable.get());
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<BufferAssignment> assignment,
        BufferAssignment::FromProto(*gpu_executable->buffer_assignment_proto(),
                                    &gpu_executable->module(),
                                    compiler()->BufferSizeBytesFunction(),
                                    gpu_executable->alias_info()));
    const HloInstruction* ar = FindInstruction(&gpu_executable->module(), "ar");
    if (ar == nullptr) {
      return absl::NotFoundError("all-reduce `ar` not in the compiled module");
    }
    ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice slice,
                     assignment->GetUniqueTopLevelSlice(ar));
    return slice.allocation()->maybe_live_out();
  };

  // Unset: automatic, enabled only with SKIP_TEMP or SKIP_PROFILED.
  EXPECT_THAT(all_reduce_maybe_live_out(DebugOptions::ALWAYS_UPDATE,
                                        /*keep_collectives_out_of_outputs=*/
                                        std::nullopt),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(all_reduce_maybe_live_out(DebugOptions::SKIP_TEMP,
                                        /*keep_collectives_out_of_outputs=*/
                                        std::nullopt),
              absl_testing::IsOkAndHolds(false));
  // An explicit value always takes priority.
  EXPECT_THAT(all_reduce_maybe_live_out(DebugOptions::ALWAYS_UPDATE,
                                        /*keep_collectives_out_of_outputs=*/
                                        true),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(all_reduce_maybe_live_out(DebugOptions::SKIP_TEMP,
                                        /*keep_collectives_out_of_outputs=*/
                                        false),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(all_reduce_maybe_live_out(DebugOptions::SKIP_TEMP,
                                        /*keep_collectives_out_of_outputs=*/
                                        true),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(GpuCompilerTest, NoCudnnVectorizationOnHopperAndBeyond) {
  if (gpu_target_config().device_description.dnn_version() <
          stream_executor::SemanticVersion(9, 12, 0) &&
      absl::StrContains(device_description().name(), "GB200")) {
    GTEST_SKIP()
        << "Skipping test as it requires cuDNN >= 9.12. on GB200. Otherwise, "
           "test will crash.";
  }
  const bool is_hopper_or_beyond_or_oneapi =
      get_cuda_cc().IsAtLeastHopper() ||
      device_description().gpu_compute_capability().IsOneAPI();

  constexpr absl::string_view kHlo = R"(
  HloModule TestModule

  ENTRY TestComputation {
    input = f32[10,20,30,64] parameter(0)
    filter = f32[2,2,64,64] parameter(1)
    ROOT result = f32[10,19,29,64] convolution(input, filter),
                  window={size=2x2}, dim_labels=b01f_01io->b01f
  })";

  ASSERT_OK_AND_ASSIGN(
      auto optimized_module_and_executable,
      GetOptimizedModuleForExecutable(kHlo, GetModuleConfigForTest()));
  const HloModule* optimized_module = optimized_module_and_executable.first;

  constexpr absl::string_view kVectorizationdExpected = R"(
    CHECK: f32[10,64,19,29]{3,2,1,0}{{(, u8\[.*\]\{0\}\) custom-call| convolution)\(}}
  )";
  constexpr absl::string_view kNoVectorizationExpected = R"(
    CHECK: f32[10,19,29,64]{3,2,1,0}{{(, u8\[.*\]\{0\}\) custom-call| convolution)\(}}
  )";
  absl::string_view expected = is_hopper_or_beyond_or_oneapi
                                   ? kNoVectorizationExpected
                                   : kVectorizationdExpected;

  EXPECT_THAT(RunFileCheck(optimized_module->ToString(), expected),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(GpuCompilerTest, BitcastConvertSimplificationToBitcastIsValid) {
  const std::string kHloText = R"(
m {
  a = s4[3,5,2]{2,1,0} parameter(0)
  b = s8[3,5]{1,0} bitcast-convert(a)
  c = s8[3,5]{1,0} copy(b)
})";

  ASSERT_OK_AND_ASSIGN(
      auto optimized_module_and_executable,
      GetOptimizedModuleForExecutable(kHloText, GetModuleConfigForTest()));
  const HloModule* optimized_module = optimized_module_and_executable.first;
  OpaqueExecutable* executable = optimized_module_and_executable.second.get();
  EXPECT_THAT(optimized_module->entry_computation()->root_instruction(),
              GmockMatch(m::Copy(m::Bitcast(m::Parameter()))));

  HloModuleConfig config;
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.add_xla_disable_hlo_passes("algsimp");
  debug_options.add_xla_disable_hlo_passes("gpu-algebraic-simplifier");
  config.set_debug_options(debug_options);
  ASSERT_OK_AND_ASSIGN(auto ref_module_and_ref_executable,
                       GetOptimizedModuleForExecutable(kHloText, config));
  const HloModule* ref_module = ref_module_and_ref_executable.first;
  OpaqueExecutable* ref_executable = ref_module_and_ref_executable.second.get();
  EXPECT_THAT(ref_module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Bitcast(m::Parameter()))));

  EXPECT_TRUE(
      RunAndCompareTwoExecutables(executable, ref_executable, std::nullopt));
}

// Define a test-specific enum for expected TopK implementations.
enum class TopKImpl {
  kCustomKernel,           // Custom GPU kernel
  kSelectK,                // raft::select_k
  kSort,                   // Fallback Sort+Slice
  kSelectKWithU32Adapter,  // pack_to_u32 + raft::select_k(u32) +
                           // unpack_from_u32
  kSelectKWithU64Adapter,  // pack_to_u64 + raft::select_k(u64) +
                           // unpack_from_u64
  kSortWithS32Adapter      // pack_to_s32 + Sort(s32)+Slice + unpack_from_s32
};

struct SelectKTestParam {
  absl::string_view dtype;
  int batch;
  int n;
  int k;
  bool is_stable;
  TopKImpl expected_h100_impl;
  TopKImpl expected_b200_impl;
};

// Test fixture for verifying GPU TopK lowering to SelectK or custom kernel.
class GpuCompilerSelectKTest
    : public GpuCompilerTest,
      public ::testing::WithParamInterface<SelectKTestParam> {
 protected:
  TopKImpl ExpectedTopKImpl(const SelectKTestParam& param) const {
    return get_cuda_cc().IsAtLeastBlackwell() ? param.expected_b200_impl
                                              : param.expected_h100_impl;
  }

  void VerifyTopKThunkSequence(absl::string_view hlo_text,
                               TopKImpl expected_impl) {
    bool is_rocm = device_description().gpu_compute_capability().IsRocm();
    bool is_oneapi = device_description().gpu_compute_capability().IsOneAPI();

    if (is_rocm && (expected_impl == TopKImpl::kSelectK ||
                    expected_impl == TopKImpl::kSelectKWithU32Adapter ||
                    expected_impl == TopKImpl::kSelectKWithU64Adapter)) {
      GTEST_SKIP() << "raft::select_k is not supported in ROCm.";
    }
    // TODO(intel-tf): Remove this check once TopK specialization for
    // SYCL/oneAPI backend is added.
    if (is_oneapi && expected_impl != TopKImpl::kSort) {
      GTEST_SKIP()
          << "oneAPI does not support raft::select_k and custom TopK yet.";
    }

    // Configure module with debug options.
    HloModuleConfig config;
    DebugOptions debug_options = GetDebugOptionsForTest();
    debug_options.set_xla_gpu_experimental_enable_raft_for_stable_topk(true);
    config.set_debug_options(debug_options);

    ASSERT_OK_AND_ASSIGN(auto module,
                         ParseAndReturnVerifiedModule(hlo_text, config));

    Compiler::CompileOptions compile_options;
    compile_options.gpu_topology = GetSingleDeviceGpuTopology(
        /*platform_version=*/"", gpu_target_config());
    compile_options.early_exit_with_layouts = false;
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> compiled_module,
        compiler()->RunHloPasses(module->Clone(), /*executor=*/nullptr,
                                 compile_options));

    std::optional<PrimitiveType> gpu_topk_element_type;
    bool has_s32_sort = false;
    for (const HloInstruction* inst :
         compiled_module->entry_computation()->instructions()) {
      if (inst->opcode() == HloOpcode::kCustomCall &&
          inst->custom_call_target() == "__gpu$TopK") {
        gpu_topk_element_type = inst->shape().tuple_shapes(0).element_type();
      } else if ((inst->opcode() == HloOpcode::kSort ||
                  (inst->opcode() == HloOpcode::kCustomCall &&
                   inst->custom_call_target() ==
                       "xla.gpu.ext.cub_sort_keys")) &&
                 inst->operand_count() == 1 &&
                 inst->operand(0)->shape().element_type() == S32) {
        has_s32_sort = true;
      }
    }

    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Executable> executable,
        compiler()->RunBackend(std::move(compiled_module), /*executor=*/nullptr,
                               compile_options));

    // Downcast to GPU executable
    xla::gpu::GpuExecutable* gpu_executable =
        absl::down_cast<GpuExecutable*>(executable.get());
    ASSERT_NE(gpu_executable, nullptr);

    // Get the thunk sequence and check its size and type
    const ThunkExecutor& seq_thunk = gpu_executable->thunk_executor();
    std::vector<Thunk::Kind> kinds;
    kinds.reserve(seq_thunk.thunks().size());
    for (const auto& thunk : seq_thunk.thunks()) {
      kinds.push_back(thunk->kind());
    }

    using ::testing::AnyOf;
    using ::testing::ElementsAre;

    switch (expected_impl) {
      case TopKImpl::kCustomKernel:
        EXPECT_THAT(kinds, ElementsAre(Thunk::Kind::kCustomKernel));
        break;

      case TopKImpl::kSelectK:
        EXPECT_THAT(kinds, ElementsAre(Thunk::Kind::kCustomCall));
        break;

      case TopKImpl::kSort: {
        if (kinds.size() == 1) {
          // LLVM
          EXPECT_THAT(kinds, ElementsAre(Thunk::Kind::kCommandBuffer));
        } else if (kinds.size() == 4 && kinds[0] == Thunk::Kind::kCopy) {
          // LLVM Bitonic sort (unbundled, with input copy); for batch == 1 the
          // contiguous output slices lower to device-to-device kCopy thunks.
          EXPECT_THAT(
              kinds,
              AnyOf(ElementsAre(Thunk::Kind::kCopy, Thunk::Kind::kCustomKernel,
                                Thunk::Kind::kCustomKernel,
                                Thunk::Kind::kCustomKernel),
                    ElementsAre(Thunk::Kind::kCopy, Thunk::Kind::kCustomKernel,
                                Thunk::Kind::kCopy, Thunk::Kind::kCopy)));
        } else if (kinds.size() == 4) {
          // CUB sort: embedded kCustomKernel on CUDA (single-tile), or FFI
          // kCustomCall on ROCm/SYCL; for batch == 1 the contiguous output
          // slices lower to device-to-device kCopy thunks.
          Thunk::Kind sort_kind =
              device_description().gpu_compute_capability().IsCuda()
                  ? Thunk::Kind::kCustomKernel
                  : Thunk::Kind::kCustomCall;
          EXPECT_THAT(
              kinds,
              AnyOf(ElementsAre(Thunk::Kind::kCustomKernel, sort_kind,
                                Thunk::Kind::kCustomKernel,
                                Thunk::Kind::kCustomKernel),
                    ElementsAre(Thunk::Kind::kCustomKernel, sort_kind,
                                Thunk::Kind::kCopy, Thunk::Kind::kCopy)));
        } else if (device_description().gpu_compute_capability().IsCuda() &&
                   kinds.size() > 4) {
          // Multi-pass CUB sort on CUDA emits multiple embedded kCustomKernel
          // thunks between the setup kernel and the output slices.
          EXPECT_EQ(kinds.front(), Thunk::Kind::kCustomKernel);
          EXPECT_THAT(kinds, Each(AnyOf(Thunk::Kind::kCustomKernel,
                                        Thunk::Kind::kCopy)));
        } else {
          FAIL() << "Unexpected thunk sequence size: " << kinds.size();
        }
        break;
      }

      case TopKImpl::kSelectKWithU32Adapter:
        EXPECT_EQ(gpu_topk_element_type, U32);
        EXPECT_THAT(kinds, ElementsAre(Thunk::Kind::kCustomKernel,
                                       Thunk::Kind::kCustomCall,
                                       Thunk::Kind::kCustomKernel));
        break;

      case TopKImpl::kSelectKWithU64Adapter:
        EXPECT_EQ(gpu_topk_element_type, U64);
        EXPECT_THAT(kinds, ElementsAre(Thunk::Kind::kCustomKernel,
                                       Thunk::Kind::kCustomCall,
                                       Thunk::Kind::kCustomKernel));
        break;

      case TopKImpl::kSortWithS32Adapter: {
        EXPECT_EQ(gpu_topk_element_type, std::nullopt);
        EXPECT_TRUE(has_s32_sort);
        EXPECT_THAT(kinds, AnyOf(ElementsAre(Thunk::Kind::kCommandBuffer),
                                 ElementsAre(Thunk::Kind::kCustomKernel,
                                             Thunk::Kind::kCustomKernel,
                                             Thunk::Kind::kCustomKernel),
                                 ElementsAre(Thunk::Kind::kCustomKernel,
                                             Thunk::Kind::kCustomCall,
                                             Thunk::Kind::kCustomKernel),
                                 ElementsAre(Thunk::Kind::kCustomKernel,
                                             Thunk::Kind::kCustomCall,
                                             Thunk::Kind::kCustomKernel,
                                             Thunk::Kind::kCustomKernel)));
        break;
      }

      default:
        FAIL() << "Unexpected TopKImpl: " << static_cast<int>(expected_impl);
    }
  }
};

// Test lowering of TopK to different GPU implementations
// (CustomKernel, raft::select_k, or Sort+Slice (LLVM/CUBSort)).
TEST_P(GpuCompilerSelectKTest, SelectKOrCustomKernelThunk) {
  const SelectKTestParam& param = GetParam();

  // Generate HLO text with parameters substituted.
  std::string hlo_text = absl::Substitute(
      R"(
HloModule m

ENTRY main {
  p = $0[$1,$2]{1,0} parameter(0)
  ROOT t = ($0[$1,$3]{1,0}, s32[$1,$3]{1,0}) topk(p), k=$3, largest=true, is_stable=$4
}
)",
      param.dtype, param.batch, param.n, param.k, param.is_stable);
  VerifyTopKThunkSequence(hlo_text, ExpectedTopKImpl(param));
}

class GpuCompilerApproxTopKSelectKTest : public GpuCompilerSelectKTest {};

// Test lowering of unoptimized approx_topk (sort + slice with PARTIAL order
// comparator) to different GPU implementations.
TEST_P(GpuCompilerApproxTopKSelectKTest, SelectKOrCustomKernelThunk) {
  const SelectKTestParam& param = GetParam();

  std::string hlo_text = absl::Substitute(
      R"(
HloModule m

%top_k_gt_comparator (lhs_val: $0[], rhs_val: $0[], lhs_idx: s32[], rhs_idx: s32[]) -> pred[] {
  %lhs_idx = s32[] parameter(2)
  %rhs_idx = s32[] parameter(3)
  %lhs_val = $0[] parameter(0)
  %rhs_val = $0[] parameter(1)
  ROOT %cmp = pred[] compare(%lhs_val, %rhs_val), direction=GT
}

ENTRY main {
  p = $0[$1,$2]{1,0} parameter(0)
  iota = s32[$1,$2]{1,0} iota(), iota_dimension=1
  sorted = ($0[$1,$2]{1,0}, s32[$1,$2]{1,0}) sort(p, iota), dimensions={1}, is_stable=$4, to_apply=%top_k_gt_comparator
  vals = $0[$1,$3]{1,0} slice(sorted#0), slice={[0:$1], [0:$3]}
  idxs = s32[$1,$3]{1,0} slice(sorted#1), slice={[0:$1], [0:$3]}
  ROOT t = ($0[$1,$3]{1,0}, s32[$1,$3]{1,0}) tuple(vals, idxs)
}
)",
      param.dtype, param.batch, param.n, param.k, param.is_stable);
  VerifyTopKThunkSequence(hlo_text, ExpectedTopKImpl(param));
}

XLA_FFI_DEFINE_HANDLER(
    kMosaicGpuExecute,
    [](se::Stream* stream, ffi::AnyBuffer, ffi::Result<ffi::AnyBuffer> result) {
      constexpr int32_t kReturnValue = 42;
      se::DeviceAddressBase device_memory = result->device_memory();
      return stream->Memset32(&device_memory, kReturnValue,
                              sizeof(kReturnValue));
    },
    ffi::Ffi::Bind()
        .Ctx<ffi::Stream>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>());

TEST_F(GpuCompilerTest, MosaicMultimemRequiresSymmetricMemoryCopies) {
  if (device_description().gpu_compute_capability().IsRocm() ||
      device_description().gpu_compute_capability().IsOneAPI()) {
    GTEST_SKIP() << "Mosaic GPU is not supported on ROCm and oneAPI.";
  }
  XLA_FFI_Handler_Bundle bundle = {
      /*instantiate=*/nullptr,
      /*prepare=*/nullptr,
      /*initialize=*/nullptr,
      /*execute=*/kMosaicGpuExecute,
  };
  xla::ffi::Ffi::RegisterStaticHandler(ffi::GetXlaFfiApi(), "mosaic_gpu_v2",
                                       "CUDA", bundle);
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      p_multimem = s32[1] parameter(0)
      p_non_coll = s32[1] parameter(1)

      cc_multimem = (s32[1]{0}) custom-call(p_multimem), custom_call_target="mosaic_gpu_v2", frontend_attributes={operands_memory_spaces="{0:7}",results_memory_spaces="{0:7}"}, api_version=API_VERSION_TYPED_FFI
      res_multimem = s32[1] get-tuple-element(cc_multimem), index=0

      cc_non_coll = (s32[1]{0}) custom-call(p_non_coll), custom_call_target="mosaic_gpu_v2", api_version=API_VERSION_TYPED_FFI
      res_non_coll = s32[1] get-tuple-element(cc_non_coll), index=0

      ROOT result = tuple(res_multimem, res_non_coll)
    }
  )";
  HloModuleConfig config = GetModuleConfigForTest();
  std::pair<const HloModule*, std::unique_ptr<OpaqueExecutable>>
      optimized_module_and_executable;
  ASSERT_OK_AND_ASSIGN(optimized_module_and_executable,
                       GetOptimizedModuleForExecutable(kHlo, config));

  const HloModule* optimized_module = optimized_module_and_executable.first;

  constexpr absl::string_view kExpected = R"(
    // CHECK-DAG: [[P_MULTI:%[^ ]+]] = s32[1]{0} parameter(0)
    // CHECK-DAG: [[P_NON:%[^ ]+]] = s32[1]{0} parameter(1)

    // Multimem input parameters are copied to S1
    // CHECK-DAG: [[COPY_MULTI_IN:%copy[^ ]*]] = s32[1]{0:S(7)} copy([[P_MULTI]])

    // CHECK-DAG: [[CC_MULTI:%[^ ]+]] = (s32[1]{0:S(7)}) custom-call([[COPY_MULTI_IN]]){{.*}}results_memory_spaces={0:7}
    // CHECK-DAG: [[CC_NON:%[^ ]+]] = (s32[1]{0}) custom-call([[P_NON]])

    // Extracting from the 1-element tuples returned by custom calls (all index=0)
    // CHECK-DAG: [[GTE_MULTI:%[^ ]+]] = s32[1]{0:S(7)} get-tuple-element([[CC_MULTI]]), index=0
    // CHECK-DAG: [[GTE_NON:%[^ ]+]] = s32[1]{0} get-tuple-element([[CC_NON]]), index=0

    // The S7 -> S0 isolation copies
    // CHECK-DAG: [[COPY_OUT_MULTI:%copy[^ ]*]] = s32[1]{0} copy([[GTE_MULTI]])

    // The final ROOT is pure S0
    // CHECK: ROOT %tuple{{.*}} = (s32[1]{0}, s32[1]{0}) tuple([[COPY_OUT_MULTI]], [[GTE_NON]])
    )";

  EXPECT_THAT(RunFileCheck(
                  optimized_module->ToString(HloPrintOptions{}
                                                 .set_print_operand_shape(false)
                                                 .set_print_metadata(false)),
                  kExpected),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(GpuCompilerTest, MosaicCollectiveMetadataRequiresSymmetricMemoryCopies) {
  if (device_description().gpu_compute_capability().IsRocm() ||
      device_description().gpu_compute_capability().IsOneAPI()) {
    GTEST_SKIP() << "Mosaic GPU is not supported on ROCm and oneAPI.";
  }
  XLA_FFI_Handler_Bundle bundle = {
      /*instantiate=*/nullptr,
      /*prepare=*/nullptr,
      /*initialize=*/nullptr,
      /*execute=*/kMosaicGpuExecute,
  };
  xla::ffi::Ffi::RegisterStaticHandler(ffi::GetXlaFfiApi(), "mosaic_gpu_v2",
                                       "CUDA", bundle);
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      p = s32[1] parameter(0)
      mosaic = (s32[1]{0}) custom-call(p), custom_call_target="mosaic_gpu_v2", api_version=API_VERSION_TYPED_FFI, backend_config={uses_xla_collective_metadata=true}, frontend_attributes={operands_memory_spaces="{0:7}", results_memory_spaces="{0:7}"}
      ROOT res = s32[1]{0} get-tuple-element(mosaic), index=0
    }
  )";
  HloModuleConfig config = GetModuleConfigForTest();
  config.set_num_partitions(16);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo, config));
  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology =
      GpuTopology(/*platform_version=*/"", 100, 1, 1, gpu_target_config());
  ASSERT_OK_AND_ASSIGN(
      auto optimized_module,
      compiler()->RunHloPasses(module->Clone(), nullptr, compile_options));
  ASSERT_OK_AND_ASSIGN(auto executable,
                       compiler()->RunBackend(std::move(optimized_module),
                                              nullptr, compile_options));
  const HloModule& final_module =
      absl::down_cast<GpuExecutable*>(executable.get())->module();

  constexpr absl::string_view kExpected = R"(
    // CHECK: [[P:%[^ ]+]] = s32[1]{0} parameter(0)
    // CHECK: [[COPY_IN:%copy[^ ]*]] = s32[1]{0:S(7)} copy([[P]])
    // CHECK: [[MOSAIC:%[^ ]+]] = (s32[1]{0:S(7)}) custom-call([[COPY_IN]]){{.*}}backend_config={uses_xla_collective_metadata=true}
    // CHECK: [[GTE:%[^ ]+]] = s32[1]{0:S(7)} get-tuple-element([[MOSAIC]]), index=0
    // CHECK: ROOT [[COPY_OUT:%copy[^ ]*]] = s32[1]{0} copy([[GTE]])
  )";
  EXPECT_THAT(
      RunFileCheck(final_module.ToString(HloPrintOptions{}
                                             .set_print_operand_shape(false)
                                             .set_print_metadata(false)),
                   kExpected),
      absl_testing::IsOkAndHolds(true));
}

struct OneShotRaggedAllToAllMemSpaceParams {
  bool use_input_output_alias;
};

class OneShotRaggedAllToAllMemSpaceTest
    : public GpuCompilerTest,
      public ::testing::WithParamInterface<
          OneShotRaggedAllToAllMemSpaceParams> {};

INSTANTIATE_TEST_SUITE_P(
    CollectiveBufferAnalysis, OneShotRaggedAllToAllMemSpaceTest,
    Values(OneShotRaggedAllToAllMemSpaceParams{false},
           OneShotRaggedAllToAllMemSpaceParams{true}),
    [](const TestParamInfo<OneShotRaggedAllToAllMemSpaceTest::ParamType>&
           info) {
      return absl::StrCat(info.param.use_input_output_alias ? "with_alias"
                                                            : "no_alias");
    });

TEST_P(OneShotRaggedAllToAllMemSpaceTest, DirectUsage) {
  constexpr absl::string_view kHloTemplate = R"(
    HloModule test$0

    ENTRY test_computation {
      input = f32[16] parameter(0)
      output = f32[16] parameter(1)
      input_offsets = s64[2] parameter(2)
      send_sizes = s64[2] parameter(3)
      output_offsets = s64[2] parameter(4)
      recv_sizes = s64[2] parameter(5)
      ROOT ra2a = f32[16] ragged-all-to-all(input, output, input_offsets,
      send_sizes, output_offsets, recv_sizes), replica_groups={{0,1}}
    }
  )";
  bool use_input_output_alias = GetParam().use_input_output_alias;
  // Inject the alias layout configuration into the HLO
  std::string hlo_text = absl::StrReplaceAll(
      kHloTemplate,
      {{"$0",
        use_input_output_alias ? ", input_output_alias={ {}: (1, {}) }" : ""}});

  HloModuleConfig config = GetModuleConfigForTest();
  DebugOptions& opts = config.mutable_debug_options();
  opts.set_xla_gpu_experimental_ragged_all_to_all_use_barrier_with_nccl(true);

  // This test will run on a system with 1 GPU, so we need to disable the
  // decomposer pass.
  opts.add_xla_disable_hlo_passes("ragged-all-to-all-multi-host-decomposer");

  std::pair<const HloModule*, std::unique_ptr<OpaqueExecutable>>
      optimized_module_and_executable;
  ASSERT_OK_AND_ASSIGN(optimized_module_and_executable,
                       GetOptimizedModuleForExecutable(hlo_text, config));

  const HloModule* optimized_module = optimized_module_and_executable.first;

  constexpr absl::string_view kS1TwoCopies = R"(
    // CHECK:  %output = f32[16]{0} parameter(1)
    // CHECK:  [[COPY1:%copy[0-9.]*]] = f32[16]{0:S(7)} copy(%output)
    // CHECK:  [[RA2A:%[^ ]+]] = f32[16]{0:S(7)} ragged-all-to-all(%input, [[COPY1]],
    // CHECK:  ROOT %copy.{{[0-9]+}} = f32[16]{0} copy([[RA2A]])
  )";

  const absl::string_view expected_check = [&]() {
    // Collective memory space should be empty after the module execution,
    // otherwise symmetric memory in XLA will not work correctly during the
    // next execution.
    // Regardless of the input_output_alias, Entry output should be S0.
    // Therefore, we need two copies - for Entry param(1) and for Entry result
    return kS1TwoCopies;
  }();

  EXPECT_THAT(RunFileCheck(
                  optimized_module->ToString(HloPrintOptions{}
                                                 .set_print_operand_shape(false)
                                                 .set_print_metadata(false)),
                  expected_check),
              absl_testing::IsOkAndHolds(true));
}

TEST_P(OneShotRaggedAllToAllMemSpaceTest, LoopUsage) {
  constexpr absl::string_view kHloTemplate = R"(
    HloModule test$0

    while_condition {
      params = (s32[], f32[16], f32[16]) parameter(0)
      loop_counter = s32[] get-tuple-element(params), index=0
      limit = s32[] constant(4)
      ROOT result = pred[] compare(loop_counter, limit), direction=LT
    }

    while_body {
      params = (s32[], f32[16], f32[16]) parameter(0)
      loop_counter = s32[] get-tuple-element(params), index=0
      input = f32[16] get-tuple-element(params), index=1
      output = f32[16] get-tuple-element(params), index=2
      input_offsets = u64[2] constant({0, 1})
      send_sizes = u64[2] constant({1, 1})
      output_offsets = u64[2] constant({0, 1})
      recv_sizes = u64[2] constant({1, 1})
      ra2a = f32[16] ragged-all-to-all(input, output, input_offsets, send_sizes, output_offsets, recv_sizes), replica_groups={{0,1}}
      new_loop_counter = s32[] add(loop_counter, s32[] constant(1))
      ROOT result = tuple(new_loop_counter, input, ra2a)
    }

    ENTRY entry_computation {
      init_loop_counter = s32[] constant(0)
      input = f32[16] parameter(0)
      output = f32[16] parameter(1)
      while_init = tuple(init_loop_counter, input, output)
      while = (s32[], f32[16], f32[16]) while(while_init), condition=while_condition, body=while_body
      ROOT result = get-tuple-element(while), index=2
    }
  )";
  bool use_input_output_alias = GetParam().use_input_output_alias;
  // Inject the alias layout configuration into the HLO
  std::string hlo_text = absl::StrReplaceAll(
      kHloTemplate,
      {{"$0",
        use_input_output_alias ? ", input_output_alias={ {}: (1, {}) }" : ""}});

  HloModuleConfig config = GetModuleConfigForTest();
  DebugOptions& opts = config.mutable_debug_options();
  opts.set_xla_gpu_experimental_ragged_all_to_all_use_barrier_with_nccl(true);

  std::pair<const HloModule*, std::unique_ptr<OpaqueExecutable>>
      optimized_module_and_executable;
  ASSERT_OK_AND_ASSIGN(optimized_module_and_executable,
                       GetOptimizedModuleForExecutable(hlo_text, config));

  const HloModule* optimized_module = optimized_module_and_executable.first;

  constexpr absl::string_view kS1TwoCopies = R"(
    // CHECK:  [[OUTPUT1:%output[0-9.]*]] = f32[16]{0} parameter(1)
    // CHECK:  [[COPY1:%copy[0-9.]*]] = f32[16]{0:S(7)} copy([[OUTPUT1]])
    // CHECK:  %tuple = (s32[], f32[16]{0}, f32[16]{0:S(7)}) tuple(%copy{{.*}}, %input{{.*}}, [[COPY1]])
    // CHECK:  %while = (s32[], f32[16]{0}, f32[16]{0:S(7)}) while(%tuple)
    // CHECK:  [[RESULT:%result[0-9.]*]] = f32[16]{0:S(7)} get-tuple-element(%while), index=2
    // CHECK:  ROOT %copy{{.*}} = f32[16]{0} copy([[RESULT]])
  )";

  const absl::string_view expected_check = [&]() {
    // Collective memory space should be empty after the module execution,
    // otherwise symmetric memory in XLA will not work correctly during the
    // next execution.
    // Regardless of the input_output_alias, Entry output should be S0.
    // Therefore, we need two copies - for Entry param(1) and for Entry result
    return kS1TwoCopies;
  }();

  EXPECT_THAT(RunFileCheck(
                  optimized_module->ToString(HloPrintOptions{}
                                                 .set_print_operand_shape(false)
                                                 .set_print_metadata(false)),
                  expected_check),
              absl_testing::IsOkAndHolds(true));
}

struct RequiresCollectiveSymmetricMemorySpaceParams {
  bool is_sym_mem;
  bool use_input_output_alias;
};

class RequiresCollectiveSymmetricMemorySpaceTest
    : public GpuCompilerTest,
      public ::testing::WithParamInterface<
          RequiresCollectiveSymmetricMemorySpaceParams> {};

TEST_P(RequiresCollectiveSymmetricMemorySpaceTest, DirectUsage) {
  constexpr absl::string_view kHloTemplate = R"(
HloModule test$0

ENTRY test_computation {
  p = u32[2] parameter(0)
  ROOT permute = u32[2] collective-permute(p), source_target_pairs={{1,0}, {0,1}}
}
  )";
  bool use_input_output_alias = GetParam().use_input_output_alias;
  // Inject the alias layout configuration into the HLO
  std::string hlo_text = absl::StrReplaceAll(
      kHloTemplate,
      {{"$0",
        use_input_output_alias ? ", input_output_alias={ {}: (0, {}) }" : ""}});

  HloModuleConfig config = GetModuleConfigForTest();
  if (GetParam().is_sym_mem) {
    config.mutable_debug_options().set_xla_gpu_collective_permute_mode(
        DebugOptions::COLLECTIVES_SYMMETRIC_MEMORY);
  }
  std::pair<const HloModule*, std::unique_ptr<OpaqueExecutable>>
      optimized_module_and_executable;
  ASSERT_OK_AND_ASSIGN(optimized_module_and_executable,
                       GetOptimizedModuleForExecutable(hlo_text, config));

  const HloModule* optimized_module = optimized_module_and_executable.first;

  constexpr absl::string_view kS0NoCopy = R"(
    // CHECK:  [[PERMUTE:%[^ ]+]] = u32[2]{0} collective-permute(%p)
  )";

  constexpr absl::string_view kS0OneResultCopy = R"(
    // CHECK:  [[PERMUTE:%[^ ]+]] = u32[2]{0} collective-permute(%p)
    // CHECK:  ROOT %copy{{.*}} = u32[2]{0} copy([[PERMUTE]])
  )";

  constexpr absl::string_view kS1TwoCopies = R"(
    // CHECK:  [[COPY0:%copy[0-9.]*]] = u32[2]{0:S(7)} copy(%p)
    // CHECK:  [[PERMUTE:%[^ ]+]] = u32[2]{0:S(7)} collective-permute([[COPY0]])
    // CHECK:  ROOT %copy{{.*}} = u32[2]{0} copy([[PERMUTE]])
  )";

  const absl::string_view expected_check = [&]() {
    if (GetParam().is_sym_mem) {
      // Collective memory space should be empty after the module execution,
      // otherwise symmetric memory in XLA will not work correctly during the
      // next execution.
      // Regardless of the input_output_alias, Entry output should be S0.
      // Therefore, we need two copies - for Entry param(0) and for Entry result
      return kS1TwoCopies;
    }
    if (use_input_output_alias) {
      // Collective-permute is out-of-place operation. It uses two independent
      // buffers for the input and output. Because input and output are aliased,
      // the output buffer should be copied to the input buffer.
      // Therefore, one copy for the result is needed.
      return kS0OneResultCopy;
    }
    // Param(0) is in S0. Collective-permute is out-of-place operation.
    // Therefore, param(0) HloBuffer size is 1. No copy is needed for the
    // parameter(0). No copy is needed for the result as well.
    return kS0NoCopy;
  }();

  EXPECT_THAT(RunFileCheck(
                  optimized_module->ToString(HloPrintOptions{}
                                                 .set_print_operand_shape(false)
                                                 .set_print_metadata(false)),
                  expected_check),
              absl_testing::IsOkAndHolds(true));
}

TEST_P(RequiresCollectiveSymmetricMemorySpaceTest, LoopUsage) {
  constexpr absl::string_view kHloTemplate = R"(
    HloModule test$0

    while_condition {
      params = (s32[], u32[2]) parameter(0)
      loop_counter = s32[] get-tuple-element(params), index=0
      limit = s32[] constant(3)
      ROOT result = pred[] compare(loop_counter, limit), direction=LT
    }

    while_body {
      params = (s32[], u32[2]) parameter(0)
      loop_counter = s32[] get-tuple-element(params), index=0
      cp_input = u32[2] get-tuple-element(params), index=1
      cp_output = u32[2] collective-permute(cp_input), source_target_pairs={{1,0}, {0,1}}, channel_id=1
      new_loop_counter = s32[] add(loop_counter, s32[] constant(1))
      ROOT result = (s32[], u32[2]) tuple(new_loop_counter, cp_output)
    }

    ENTRY entry_computation {
      init_loop_counter = s32[] constant(0)
      input = u32[2] parameter(0)
      while_init = tuple(init_loop_counter, input)
      while = (s32[], u32[2]) while(while_init), condition=while_condition, body=while_body
      ROOT result = get-tuple-element(while), index=1
    }
  )";
  bool use_input_output_alias = GetParam().use_input_output_alias;
  // Inject the alias layout configuration into the HLO
  std::string hlo_text = absl::StrReplaceAll(
      kHloTemplate,
      {{"$0",
        use_input_output_alias ? ", input_output_alias={ {}: (0, {}) }" : ""}});

  HloModuleConfig config = GetModuleConfigForTest();
  if (GetParam().is_sym_mem) {
    config.mutable_debug_options().set_xla_gpu_collective_permute_mode(
        DebugOptions::COLLECTIVES_SYMMETRIC_MEMORY);
  }
  std::pair<const HloModule*, std::unique_ptr<OpaqueExecutable>>
      optimized_module_and_executable;
  ASSERT_OK_AND_ASSIGN(optimized_module_and_executable,
                       GetOptimizedModuleForExecutable(hlo_text, config));

  const HloModule* optimized_module = optimized_module_and_executable.first;

  constexpr absl::string_view kS0NoCopy = R"(
    // CHECK:ENTRY %entry_computation (input: u32[2]) -> u32[2] {
    // CHECK:  %input = u32[2]{0} parameter(0)
    // CHECK:  %tuple = (s32[], u32[2]{0}) tuple(%copy{{.*}}, %input)
    // CHECK:  %while = (s32[], u32[2]{0}) while(%tuple)
    // CHECK:  ROOT [[RESULT:%result[0-9.]*]] = u32[2]{0} get-tuple-element(%while)
  )";

  constexpr absl::string_view kS0OneParamCopy = R"(
    // CHECK:ENTRY %entry_computation (input: u32[2]) -> u32[2] {
    // CHECK:  %input = u32[2]{0} parameter(0)
    // CHECK:  [[COPY1:%copy[0-9.]*]] = u32[2]{0} copy(%input)
    // CHECK:  %tuple = (s32[], u32[2]{0}) tuple(%copy{{.*}}, [[COPY1]])
    // CHECK:  %while = (s32[], u32[2]{0}) while(%tuple)
    // CHECK:  ROOT [[RESULT:%result[0-9.]*]] = u32[2]{0} get-tuple-element(%while)
  )";

  constexpr absl::string_view kS1TwoCopies = R"(
    // CHECK:ENTRY %entry_computation (input: u32[2]) -> u32[2] {
    // CHECK:  %input = u32[2]{0} parameter(0)
    // CHECK:  [[COPY1:%copy[0-9.]*]] = u32[2]{0:S(7)} copy(%input)
    // CHECK:  %tuple = (s32[], u32[2]{0:S(7)}) tuple(%copy{{.*}}, [[COPY1]])
    // CHECK:  %while = (s32[], u32[2]{0:S(7)}) while(%tuple)
    // CHECK:  [[RESULT:%result[0-9.]*]] = u32[2]{0:S(7)} get-tuple-element(%while)
    // CHECK:  ROOT %copy{{.*}} = u32[2]{0} copy([[RESULT]])
  )";

  const absl::string_view expected_check = [&]() {
    if (GetParam().is_sym_mem) {
      // Collective memory space should be empty after the module execution,
      // otherwise symmetric memory in XLA will not work correctly during the
      // next execution.
      // Regardless of the input_output_alias, Entry output should be S0.
      // Therefore, we need two copies - for Entry param(0) and for Entry result
      return kS1TwoCopies;
    }
    if (use_input_output_alias) {
      // Collective-permute is out-of-place operation. It uses two independent
      // buffers for the input and output. While_body function copies
      // collective-permute output to the input. While() op returns input
      // buffer. Therefore, no copy is needed.
      return kS0NoCopy;
    }
    // Param(0) is in S0 and read-only. while() op mutates input buffer.
    // Therefore, one copy is needed for the param(0) before using it in the
    // while() loop. Output is in S0 and no copy for the output is needed.
    return kS0OneParamCopy;
  }();

  EXPECT_THAT(RunFileCheck(
                  optimized_module->ToString(HloPrintOptions{}
                                                 .set_print_operand_shape(false)
                                                 .set_print_metadata(false)),
                  expected_check),
              absl_testing::IsOkAndHolds(true));
}

INSTANTIATE_TEST_SUITE_P(
    CollectiveBufferAnalysis, RequiresCollectiveSymmetricMemorySpaceTest,
    Values(RequiresCollectiveSymmetricMemorySpaceParams{false, false},
           RequiresCollectiveSymmetricMemorySpaceParams{false, true},
           RequiresCollectiveSymmetricMemorySpaceParams{true, false},
           RequiresCollectiveSymmetricMemorySpaceParams{true, true}),
    [](const TestParamInfo<
        RequiresCollectiveSymmetricMemorySpaceTest::ParamType>& info) {
      return absl::StrCat(
          info.param.is_sym_mem ? "s1_mem" : "s0_mem", "_",
          info.param.use_input_output_alias ? "with_alias" : "no_alias");
    });

struct GpuCompilerParametersCopyCollectiveMemoryTestParams {
  bool xla_gpu_enable_nccl_buffers;
  bool enable_symmetric_buffers;
  bool use_input_output_alias;
};

class GpuCompilerParametersCopyCollectiveMemoryTest
    : public GpuCompilerTest,
      public ::testing::WithParamInterface<
          GpuCompilerParametersCopyCollectiveMemoryTestParams> {};

TEST_P(GpuCompilerParametersCopyCollectiveMemoryTest, DirectUsage) {
  constexpr absl::string_view kHloTemplate = R"(
    HloModule test$0

    add {
      lhs = bf16[] parameter(0)
      rhs = bf16[] parameter(1)
      ROOT add = bf16[] add(lhs, rhs)
    }

    ENTRY main {
      parameter_used_by_collective = s32[1] parameter(0)

      ROOT all-reduce = s32[1] all-reduce(parameter_used_by_collective),
          replica_groups={}, to_apply=add, channel_id=1
    }
  )";
  bool use_input_output_alias = GetParam().use_input_output_alias;
  // Inject the alias layout configuration into the HLO
  std::string hlo_text = absl::StrReplaceAll(
      kHloTemplate,
      {{"$0",
        use_input_output_alias ? ", input_output_alias={ {}: (0, {}) }" : ""}});

  HloModuleConfig config = GetModuleConfigForTest();
  if (GetParam().xla_gpu_enable_nccl_buffers) {
    config.mutable_debug_options().set_xla_gpu_enable_nccl_user_buffers(true);
  }
  if (GetParam().enable_symmetric_buffers) {
    auto* filter = config.mutable_debug_options()
                       .add_xla_enable_nccl_symmetric_buffers_for_collectives();
    filter->set_collective(DebugOptions::ALLREDUCE);
  }
  std::pair<const HloModule*, std::unique_ptr<OpaqueExecutable>>
      optimized_module_and_executable;
  ASSERT_OK_AND_ASSIGN(optimized_module_and_executable,
                       GetOptimizedModuleForExecutable(hlo_text, config));

  const HloModule* optimized_module = optimized_module_and_executable.first;

  bool is_symmetric_buffers = GetParam().xla_gpu_enable_nccl_buffers ||
                              GetParam().enable_symmetric_buffers;

  constexpr absl::string_view kS0NoCopy = R"(
    // CHECK:  [[ALL_REDUCE:%[^ ]+]] = s32[1]{0} all-reduce(%parameter_used_by_collective)
  )";

  constexpr absl::string_view kS0OneCopy = R"(
    // CHECK:  [[COPY:%copy[0-9.]*]] = s32[1]{0} copy(%parameter_used_by_collective)
    // CHECK:  [[ALL_REDUCE:%[^ ]+]] = s32[1]{0} all-reduce([[COPY]])
  )";

  constexpr absl::string_view kS1TwoCopies = R"(
    // CHECK:  [[COPY_IN:%copy[0-9.]*]] = s32[1]{0:S(7)} copy(%parameter_used_by_collective)
    // CHECK:  [[ALL_REDUCE:%[^ ]+]] = s32[1]{0:S(7)} all-reduce([[COPY_IN]])
    // CHECK:  ROOT %copy.{{[0-9]+}} = s32[1]{0} copy([[ALL_REDUCE]])
  )";

  const absl::string_view expected_check = [&]() {
    if (is_symmetric_buffers) {
      // Collective memory space should be empty after the module execution,
      // otherwise symmetric memory in XLA will not work correctly during the
      // next execution.
      // Regardless of the input_output_alias, Entry output should be S0.
      // Therefore, we need two copies - for Entry param(0) and for Entry result
      return kS1TwoCopies;
    }
    if (use_input_output_alias) {
      // Param(0) is in S0, and because of the input_output_alias, it is
      // considered writeable. Therefore, no copy is needed.
      return kS0NoCopy;
    }
    // Param(0) is in S0 and is read-only, so its HloBuffer size is 2.
    // HLO needs one copy to safely mutate param(0).
    // No copy is needed for the result.
    return kS0OneCopy;
  }();

  EXPECT_THAT(RunFileCheck(
                  optimized_module->ToString(HloPrintOptions{}
                                                 .set_print_operand_shape(false)
                                                 .set_print_metadata(false)),
                  expected_check),
              absl_testing::IsOkAndHolds(true));
}

TEST_P(GpuCompilerParametersCopyCollectiveMemoryTest, LoopUsage) {
  constexpr absl::string_view kHloTemplate = R"(
    HloModule test$0

    add_fn {
      lhs = bf16[] parameter(0)
      rhs = bf16[] parameter(1)
      ROOT add = bf16[] add(lhs, rhs)
    }

    while_condition {
      params = (s32[], s32[1]) parameter(0)
      loop_counter = s32[] get-tuple-element(params), index=0
      limit = s32[] constant(4)
      ROOT result = pred[] compare(loop_counter, limit), direction=LT
    }

    while_body {
      params = (s32[], s32[1]) parameter(0)
      loop_counter = s32[] get-tuple-element(params), index=0
      ar_input = s32[1] get-tuple-element(params), index=1
      ar_output = s32[1] all-reduce(ar_input), replica_groups={}, to_apply=add_fn, channel_id=1
      new_loop_counter = s32[] add(loop_counter, s32[] constant(1))
      ROOT result = (s32[], s32[1]) tuple(new_loop_counter, ar_output)
    }

    ENTRY entry_computation {
      init_loop_counter = s32[] constant(0)
      input = s32[1] parameter(0)
      while_init = tuple(init_loop_counter, input)
      while = (s32[], s32[1]) while(while_init), condition=while_condition, body=while_body
      ROOT result = get-tuple-element(while), index=1
    }
  )";
  bool use_input_output_alias = GetParam().use_input_output_alias;
  // Inject the alias layout configuration into the HLO
  std::string hlo_text = absl::StrReplaceAll(
      kHloTemplate,
      {{"$0",
        use_input_output_alias ? ", input_output_alias={ {}: (0, {}) }" : ""}});

  HloModuleConfig config = GetModuleConfigForTest();
  if (GetParam().xla_gpu_enable_nccl_buffers) {
    config.mutable_debug_options().set_xla_gpu_enable_nccl_user_buffers(true);
  }
  if (GetParam().enable_symmetric_buffers) {
    auto* filter = config.mutable_debug_options()
                       .add_xla_enable_nccl_symmetric_buffers_for_collectives();
    filter->set_collective(DebugOptions::ALLREDUCE);
  }
  std::pair<const HloModule*, std::unique_ptr<OpaqueExecutable>>
      optimized_module_and_executable;
  ASSERT_OK_AND_ASSIGN(optimized_module_and_executable,
                       GetOptimizedModuleForExecutable(hlo_text, config));

  const HloModule* optimized_module = optimized_module_and_executable.first;

  bool is_symmetric_buffers = GetParam().xla_gpu_enable_nccl_buffers ||
                              GetParam().enable_symmetric_buffers;

  constexpr absl::string_view kS0NoCopy = R"(
    // CHECK:  %input = s32[1]{0} parameter(0)
    // CHECK:  %tuple = (s32[], s32[1]{0}) tuple({{.*}}, %input)
    // CHECK:  %while = (s32[], s32[1]{0}) while(%tuple)
    // CHECK:  ROOT %result.2.0 = s32[1]{0} get-tuple-element(%while), index=1
  )";

  constexpr absl::string_view kS0OneCopy = R"(
    // CHECK:  %input = s32[1]{0} parameter(0)
    // CHECK:  %copy.{{[0-9]+}} = s32[1]{0} copy(%input)
    // CHECK:  %tuple = (s32[], s32[1]{0}) tuple({{.*}}, %copy.{{[0-9]+}})
    // CHECK:  %while = (s32[], s32[1]{0}) while(%tuple)
    // CHECK:  ROOT %result.2.0 = s32[1]{0} get-tuple-element(%while), index=1
  )";

  constexpr absl::string_view kS1TwoCopies = R"(
    // CHECK:  %input = s32[1]{0} parameter(0)
    // CHECK:  %copy.{{[0-9]+}} = s32[1]{0:S(7)} copy(%input)
    // CHECK:  %tuple = (s32[], s32[1]{0:S(7)}) tuple({{.*}}, %copy.{{[0-9]+}})
    // CHECK:  %while = (s32[], s32[1]{0:S(7)}) while(%tuple)
    // CHECK:  %result.2.0 = s32[1]{0:S(7)} get-tuple-element(%while), index=1
    // CHECK:  ROOT %copy.{{[0-9]+}} = s32[1]{0} copy(%result.2.0)
  )";

  const absl::string_view expected_check = [&]() {
    if (is_symmetric_buffers) {
      // Collective memory space should be empty after the module execution,
      // otherwise symmetric memory in XLA will not work correctly during the
      // next execution.
      // Regardless of the input_output_alias, Entry output should be S0.
      // Therefore, we need two copies - for Entry param(0) and for Entry result
      return kS1TwoCopies;
    }
    if (use_input_output_alias) {
      // Param(0) is in S0, and because of the input_output_alias, it is
      // considered writeable. Therefore, no copy is needed.
      return kS0NoCopy;
    }
    // Param(0) is in S0 and is read-only, so its HloBuffer size is 2.
    // HLO needs one copy to safely mutate param(0).
    // No copy is needed for the result.
    return kS0OneCopy;
  }();

  EXPECT_THAT(RunFileCheck(
                  optimized_module->ToString(HloPrintOptions{}
                                                 .set_print_operand_shape(false)
                                                 .set_print_metadata(false)),
                  expected_check),
              absl_testing::IsOkAndHolds(true));
}

INSTANTIATE_TEST_SUITE_P(
    CollectiveBufferAnalysis, GpuCompilerParametersCopyCollectiveMemoryTest,
    Values(
        GpuCompilerParametersCopyCollectiveMemoryTestParams{false, false,
                                                            false},
        GpuCompilerParametersCopyCollectiveMemoryTestParams{false, false, true},
        GpuCompilerParametersCopyCollectiveMemoryTestParams{true, false, false},
        GpuCompilerParametersCopyCollectiveMemoryTestParams{true, false, true},
        GpuCompilerParametersCopyCollectiveMemoryTestParams{false, true, false},
        GpuCompilerParametersCopyCollectiveMemoryTestParams{false, true, true}),
    [](const TestParamInfo<
        GpuCompilerParametersCopyCollectiveMemoryTest::ParamType>& info) {
      return absl::StrCat(
          info.param.xla_gpu_enable_nccl_buffers ? "enable_nccl_buffers"
                                                 : "disable_nccl_buffers",
          "_",
          info.param.enable_symmetric_buffers ? "enable_symmetric_buffers"
                                              : "disable_symmetric_buffers",
          "_", info.param.use_input_output_alias ? "with_alias" : "no_alias");
    });

std::string SelectKTestParamName(const TestParamInfo<SelectKTestParam>& info) {
  return absl::StrCat(info.param.dtype, "_b", info.param.batch, "_n",
                      info.param.n, "_k", info.param.k,
                      info.param.is_stable ? "_stable" : "_unstable");
}

auto SelectKTestParams() {
  // Depending on dtype, batch, N, K, is_stable, and GPU architecture (H100 vs
  // B200), XLA chooses different TopK implementations: CustomKernel,
  // raft::select_k, select_k_with_u64_adapter, sort_with_s32_adapter, or
  // Sort+Slice. The decision-tree heuristics are described in b/409009349.
  return ::testing::Values(
      // dtype, batch, n, k, is_stable, expected_h100_impl, expected_b200_impl
      // Small n / small k (CustomKernel vs RAFT select_k vs Sort).
      SelectKTestParam{"f32", 8, 1023, 4, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 8, 1023, 4, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 8, 1024, 4, false, TopKImpl::kCustomKernel,
                       TopKImpl::kCustomKernel},
      SelectKTestParam{"f32", 8, 1024, 4, true, TopKImpl::kCustomKernel,
                       TopKImpl::kCustomKernel},
      SelectKTestParam{"f32", 8, 1024, 16, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 8, 1024, 16, true, TopKImpl::kCustomKernel,
                       TopKImpl::kCustomKernel},
      // High k/n ratio (>= 0.85) falls back to Sort.
      SelectKTestParam{"f32", 8, 100, 84, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 8, 100, 85, false, TopKImpl::kSort,
                       TopKImpl::kSort},
      // f32 (n <= 4608): unstable uses select_k for k <= 96; stable U64 uses
      // select_k for k <= 48 and 48 < k <= 96 (batch <= 24 on H100, all batch
      // on B200).
      SelectKTestParam{"f32", 8, 4096, 24, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 8, 4096, 96, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 8, 4096, 96, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 25, 4096, 96, true, TopKImpl::kSort,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 8, 4096, 97, false, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 8, 4096, 97, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 49, 4096, 512, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      // f32 (4608 < n <= 24576): unstable and stable U64 H100 vs B200
      // boundaries across k <= 96, 96 < k <= 192, 192 < k <= 384, and k > 384.
      SelectKTestParam{"f32", 8, 8192, 24, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 8, 8192, 24, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 8, 8192, 192, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 8, 8192, 192, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 49, 8192, 128, false, TopKImpl::kSort,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 49, 8192, 128, true, TopKImpl::kSort,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 49, 8192, 256, false, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 97, 8192, 256, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 8, 8192, 193, false, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 8, 8192, 193, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 48, 8192, 512, false, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 48, 8192, 512, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 49, 8192, 512, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 49, 8192, 512, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      // f32 (n > 24576): batch == 1, 2 <= batch <= 3, 4 <= batch <= 6, and
      // batch > 6 boundaries on H100 vs B200.
      SelectKTestParam{"f32", 1, 65540, 96, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 1, 65540, 96, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 1, 65540, 97, false, TopKImpl::kSort,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 1, 65540, 97, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 1, 262144, 97, false, TopKImpl::kSelectK,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 1, 262144, 97, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 2, 65540, 192, true,
                       TopKImpl::kSelectKWithU64Adapter, TopKImpl::kSort},
      SelectKTestParam{"f32", 2, 65540, 1024, false, TopKImpl::kSelectK,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 2, 65540, 1024, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 2, 131072, 256, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 4, 131072, 192, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 4, 131072, 512, true,
                       TopKImpl::kSelectKWithU64Adapter, TopKImpl::kSort},
      SelectKTestParam{"f32", 4, 196608, 512, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 8, 65540, 1024, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 8, 65540, 1024, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 8, 65540, 1025, false, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 8, 65540, 1025, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      // bf16 and size < 2**16: unified GPU TopK pipeline using built-in
      // CustomKernel, RAFT select_k(bf16) for unstable, RAFT select_k(u32) for
      // stable, or packed sort(s32) fallback.
      SelectKTestParam{"bf16", 8, 1023, 4, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 8, 1023, 4, true,
                       TopKImpl::kSelectKWithU32Adapter,
                       TopKImpl::kSelectKWithU32Adapter},
      SelectKTestParam{"bf16", 8, 1024, 4, false, TopKImpl::kCustomKernel,
                       TopKImpl::kCustomKernel},
      SelectKTestParam{"bf16", 8, 1024, 4, true, TopKImpl::kCustomKernel,
                       TopKImpl::kCustomKernel},
      SelectKTestParam{"bf16", 8, 1024, 16, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 8, 1024, 16, true, TopKImpl::kCustomKernel,
                       TopKImpl::kCustomKernel},
      // Motivating SeerAttention BF16 shapes (b/589023697): [16, 504, 504] and
      // [16, 1008, 1008] flattened to 2D with k = 16.
      SelectKTestParam{"bf16", 8064, 504, 16, true,
                       TopKImpl::kSelectKWithU32Adapter,
                       TopKImpl::kSelectKWithU32Adapter},
      SelectKTestParam{"bf16", 16128, 1008, 16, true,
                       TopKImpl::kSelectKWithU32Adapter,
                       TopKImpl::kSelectKWithU32Adapter},
      // Stable select_k<U32> vs packed sort(s32) boundaries on H100 vs B200.
      SelectKTestParam{"bf16", 8, 4096, 96, true,
                       TopKImpl::kSelectKWithU32Adapter,
                       TopKImpl::kSelectKWithU32Adapter},
      SelectKTestParam{"bf16", 24, 4096, 128, true,
                       TopKImpl::kSortWithS32Adapter,
                       TopKImpl::kSortWithS32Adapter},
      SelectKTestParam{"bf16", 256, 4096, 128, true,
                       TopKImpl::kSortWithS32Adapter,
                       TopKImpl::kSelectKWithU32Adapter},
      SelectKTestParam{"bf16", 512, 4096, 128, true,
                       TopKImpl::kSelectKWithU32Adapter,
                       TopKImpl::kSelectKWithU32Adapter},
      // Mutual exclusion: rejected by U32 on both H100 and B200 (would be
      // accepted by U64 on both), so must fall back to packed sort(s32).
      SelectKTestParam{"bf16", 64, 32768, 256, true,
                       TopKImpl::kSortWithS32Adapter,
                       TopKImpl::kSortWithS32Adapter},
      SelectKTestParam{"bf16", 64, 8192, 512, true,
                       TopKImpl::kSelectKWithU32Adapter,
                       TopKImpl::kSelectKWithU32Adapter},
      // Max 16-bit boundary (n = 65535) and k > 1024 fallback.
      SelectKTestParam{"bf16", 64, 65535, 32, true,
                       TopKImpl::kSelectKWithU32Adapter,
                       TopKImpl::kSelectKWithU32Adapter},
      SelectKTestParam{"bf16", 64, 65535, 1025, true,
                       TopKImpl::kSortWithS32Adapter,
                       TopKImpl::kSortWithS32Adapter},
      // Unstable select_k<BF16> vs packed sort(s32) boundaries on H100 vs B200.
      SelectKTestParam{"bf16", 8, 4096, 96, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 8, 4096, 128, false,
                       TopKImpl::kSortWithS32Adapter,
                       TopKImpl::kSortWithS32Adapter},
      SelectKTestParam{"bf16", 1024, 4096, 128, false, TopKImpl::kSelectK,
                       TopKImpl::kSortWithS32Adapter},
      SelectKTestParam{"bf16", 2048, 1024, 128, false,
                       TopKImpl::kSortWithS32Adapter, TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 32, 32768, 256, false, TopKImpl::kSelectK,
                       TopKImpl::kSortWithS32Adapter},
      SelectKTestParam{"bf16", 64, 65535, 1025, false,
                       TopKImpl::kSortWithS32Adapter,
                       TopKImpl::kSortWithS32Adapter},
      // bf16 and size >= 2**16: H100 vs B200 boundaries across batch and n.
      SelectKTestParam{"bf16", 2, 65540, 64, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 2, 65540, 128, true,
                       TopKImpl::kSelectKWithU64Adapter, TopKImpl::kSort},
      SelectKTestParam{"bf16", 2, 65540, 256, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"bf16", 2, 196608, 256, true,
                       TopKImpl::kSelectKWithU64Adapter, TopKImpl::kSort},
      SelectKTestParam{"bf16", 4, 196608, 256, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 8, 65540, 16, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 8, 65540, 16, true, TopKImpl::kCustomKernel,
                       TopKImpl::kCustomKernel},
      SelectKTestParam{"bf16", 8, 65540, 24, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 8, 65540, 24, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 8, 65540, 512, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 8, 65540, 512, true, TopKImpl::kSort,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 8, 98304, 512, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 16, 65540, 1024, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 16, 65540, 1024, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 16, 65540, 1025, false, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"bf16", 16, 65540, 1025, true, TopKImpl::kSort,
                       TopKImpl::kSort});
}
INSTANTIATE_TEST_SUITE_P(SelectKOrCustomKernel, GpuCompilerSelectKTest,
                         SelectKTestParams(), SelectKTestParamName);

auto ApproxTopKSelectKTestParams() {
  // approx_topk is lowered as sort + slice with a PARTIAL order comparator and
  // rewritten directly into a TopK CustomCall by TopkRewriter for both f32 and
  // bf16 (staying outside the TOTAL-order packed BF16 sort domain).
  return ::testing::Values(
      // dtype, batch, n, k, is_stable, expected_h100_impl, expected_b200_impl
      // Small n / small k (CustomKernel vs RAFT select_k vs Sort).
      SelectKTestParam{"f32", 8, 1023, 4, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 8, 1023, 4, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 8, 1024, 4, false, TopKImpl::kCustomKernel,
                       TopKImpl::kCustomKernel},
      SelectKTestParam{"f32", 8, 1024, 4, true, TopKImpl::kCustomKernel,
                       TopKImpl::kCustomKernel},
      SelectKTestParam{"f32", 8, 1024, 16, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 8, 1024, 16, true, TopKImpl::kCustomKernel,
                       TopKImpl::kCustomKernel},
      // High k/n ratio (>= 0.85) falls back to Sort.
      SelectKTestParam{"f32", 8, 100, 84, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 8, 100, 85, false, TopKImpl::kSort,
                       TopKImpl::kSort},
      // f32 (n <= 4608): unstable uses select_k for k <= 96; stable U64 uses
      // select_k for k <= 48 and 48 < k <= 96 (batch <= 24 on H100, all batch
      // on B200).
      SelectKTestParam{"f32", 8, 4096, 24, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 8, 4096, 96, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 8, 4096, 96, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 25, 4096, 96, true, TopKImpl::kSort,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 8, 4096, 97, false, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 8, 4096, 97, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 49, 4096, 512, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      // f32 (4608 < n <= 24576): unstable and stable U64 H100 vs B200
      // boundaries across k <= 96, 96 < k <= 192, 192 < k <= 384, and k > 384.
      SelectKTestParam{"f32", 8, 8192, 24, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 8, 8192, 24, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 8, 8192, 192, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 8, 8192, 192, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 49, 8192, 128, false, TopKImpl::kSort,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 49, 8192, 128, true, TopKImpl::kSort,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 49, 8192, 256, false, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 97, 8192, 256, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 8, 8192, 193, false, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 8, 8192, 193, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 48, 8192, 512, false, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 48, 8192, 512, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 49, 8192, 512, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 49, 8192, 512, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      // f32 (n > 24576): batch == 1, 2 <= batch <= 3, 4 <= batch <= 6, and
      // batch > 6 boundaries on H100 vs B200.
      SelectKTestParam{"f32", 1, 65540, 96, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 1, 65540, 96, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 1, 65540, 97, false, TopKImpl::kSort,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 1, 65540, 97, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 1, 262144, 97, false, TopKImpl::kSelectK,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 1, 262144, 97, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 2, 65540, 192, true,
                       TopKImpl::kSelectKWithU64Adapter, TopKImpl::kSort},
      SelectKTestParam{"f32", 2, 65540, 1024, false, TopKImpl::kSelectK,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 2, 65540, 1024, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 2, 131072, 256, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 4, 131072, 192, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 4, 131072, 512, true,
                       TopKImpl::kSelectKWithU64Adapter, TopKImpl::kSort},
      SelectKTestParam{"f32", 4, 196608, 512, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 8, 65540, 1024, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"f32", 8, 65540, 1024, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"f32", 8, 65540, 1025, false, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"f32", 8, 65540, 1025, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      // bf16 and size < 2**16.
      SelectKTestParam{"bf16", 8, 1023, 4, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 8, 1023, 4, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 8, 1024, 4, false, TopKImpl::kCustomKernel,
                       TopKImpl::kCustomKernel},
      SelectKTestParam{"bf16", 8, 1024, 4, true, TopKImpl::kCustomKernel,
                       TopKImpl::kCustomKernel},
      SelectKTestParam{"bf16", 8, 1024, 16, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 8, 1024, 16, true, TopKImpl::kCustomKernel,
                       TopKImpl::kCustomKernel},
      // bf16 (n <= 4608): k <= 96 vs k > 96 and stable batch <= 24 on H100.
      SelectKTestParam{"bf16", 8, 4096, 24, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 8, 4096, 96, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 8, 4096, 96, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 25, 4096, 96, true, TopKImpl::kSort,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 8, 4096, 97, false, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"bf16", 8, 4096, 97, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"bf16", 193, 4096, 512, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      // bf16 (4608 < n <= 12288): unstable batch <= 12 / > 96 and stable
      // batch > 96 (H100) / > 192 (B200) with k > 384.
      SelectKTestParam{"bf16", 8, 8192, 24, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 8, 8192, 24, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 8, 8192, 192, false, TopKImpl::kSelectK,
                       TopKImpl::kSort},
      SelectKTestParam{"bf16", 8, 8192, 192, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"bf16", 16, 8192, 192, false, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"bf16", 97, 8192, 192, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 96, 8192, 256, false, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"bf16", 97, 8192, 256, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 193, 8192, 256, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"bf16", 96, 8192, 512, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"bf16", 97, 8192, 512, true,
                       TopKImpl::kSelectKWithU64Adapter, TopKImpl::kSort},
      SelectKTestParam{"bf16", 192, 8192, 512, true,
                       TopKImpl::kSelectKWithU64Adapter, TopKImpl::kSort},
      SelectKTestParam{"bf16", 193, 8192, 512, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      // bf16 (12288 < n <= 24576): unstable k <= 192 vs batch > 48, and
      // stable 48 < k <= 96 on H100 vs B200.
      SelectKTestParam{"bf16", 48, 16384, 96, true, TopKImpl::kSort,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 48, 16384, 192, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 48, 16384, 193, false, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"bf16", 49, 16384, 193, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      // bf16 (24576 < n <= 49152): H100 vs B200 batch and k boundaries.
      SelectKTestParam{"bf16", 8, 32768, 96, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 8, 32768, 192, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 8, 32768, 256, false, TopKImpl::kSelectK,
                       TopKImpl::kSort},
      SelectKTestParam{"bf16", 25, 32768, 256, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 16, 32768, 256, true,
                       TopKImpl::kSelectKWithU64Adapter, TopKImpl::kSort},
      SelectKTestParam{"bf16", 49, 32768, 256, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      // bf16 and size >= 2**16 (n > 49152).
      SelectKTestParam{"bf16", 2, 65540, 64, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 2, 65540, 128, true,
                       TopKImpl::kSelectKWithU64Adapter, TopKImpl::kSort},
      SelectKTestParam{"bf16", 2, 65540, 256, true, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"bf16", 2, 196608, 256, true,
                       TopKImpl::kSelectKWithU64Adapter, TopKImpl::kSort},
      SelectKTestParam{"bf16", 4, 196608, 256, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 8, 65540, 16, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 8, 65540, 16, true, TopKImpl::kCustomKernel,
                       TopKImpl::kCustomKernel},
      SelectKTestParam{"bf16", 8, 65540, 24, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 8, 65540, 24, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 8, 65540, 512, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 8, 65540, 512, true, TopKImpl::kSort,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 8, 98304, 512, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 16, 65540, 1024, false, TopKImpl::kSelectK,
                       TopKImpl::kSelectK},
      SelectKTestParam{"bf16", 16, 65540, 1024, true,
                       TopKImpl::kSelectKWithU64Adapter,
                       TopKImpl::kSelectKWithU64Adapter},
      SelectKTestParam{"bf16", 16, 65540, 1025, false, TopKImpl::kSort,
                       TopKImpl::kSort},
      SelectKTestParam{"bf16", 16, 65540, 1025, true, TopKImpl::kSort,
                       TopKImpl::kSort});
}
INSTANTIATE_TEST_SUITE_P(ApproxTopKSelectKOrCustomKernel,
                         GpuCompilerApproxTopKSelectKTest,
                         ApproxTopKSelectKTestParams(), SelectKTestParamName);
}  // namespace

XLA_FFI_DEFINE_HANDLER(
    kAttemptsToAcquireLockInstantiate,
    []() {
      xla::llvm_ir::LLVMCommandLineOptionsLock lock(
          /*client_options=*/{"--frame-pointer=all"});
      return absl::OkStatus();
    },
    ffi::Ffi::BindInstantiate());
XLA_FFI_DEFINE_HANDLER(
    kAttemptsToAcquireLock,
    [](se::Stream* stream, ffi::AnyBuffer, ffi::Result<ffi::AnyBuffer> result) {
      constexpr int32_t kReturnValue = 42;
      se::DeviceAddressBase device_memory = result->device_memory();
      return stream->Memset32(&device_memory, kReturnValue,
                              sizeof(kReturnValue));
    },
    ffi::Ffi::Bind()
        .Ctx<ffi::Stream>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>());

TEST_F(GpuCompilerTest, GlobalLLVMLockGetsReleasedForCustomCallThunkCreation) {
  XLA_FFI_Handler_Bundle bundle = {
      /*instantiate=*/kAttemptsToAcquireLockInstantiate,
      /*prepare=*/nullptr,
      /*initialize=*/nullptr,
      /*execute=*/kAttemptsToAcquireLock,
  };
  xla::ffi::Ffi::RegisterStaticHandler(ffi::GetXlaFfiApi(),
                                       "xla.gpu.acquire_lock", "CUDA", bundle);
  xla::ffi::Ffi::RegisterStaticHandler(ffi::GetXlaFfiApi(),
                                       "xla.gpu.acquire_lock", "ROCM", bundle);
  xla::ffi::Ffi::RegisterStaticHandler(ffi::GetXlaFfiApi(),
                                       "xla.gpu.acquire_lock", "SYCL", bundle);

  constexpr absl::string_view kModuleStr = R"hlo(
  HloModule test
  ENTRY test_computation {
    p = s32[] parameter(0)
    ROOT v = s32[] custom-call(p), custom_call_target="xla.gpu.acquire_lock", api_version=API_VERSION_TYPED_FFI
  })hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kModuleStr));
  Literal input = LiteralUtil::Zero(S32);
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&input},
                                               /*run_hlo_passes=*/true));
  // Checking the result ensures that the custom call thunk was executed.
  EXPECT_EQ(result.GetLinear<int32_t>(0), 42);
}

// Reproducer for b/509990632.
TEST_F(GpuCompilerTest, WhileLoopUnrollingFlagScalarConstantSinkerNoCrash) {
  const char* const kHloString = R"(
    HloModule test
    fused_computation {
      p0 = s32[] parameter(0)
      p1 = s32[] parameter(1)
      ROOT add = s32[] add(p0, p1)
    }
    ENTRY main {
      p0 = s32[] parameter(0)
      c1 = s32[] constant(1)
      ROOT fusion = s32[] fusion(p0, c1), kind=kLoop, calls=fused_computation
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  auto& debug_options = config.mutable_debug_options();
  debug_options.set_xla_gpu_enable_while_loop_unrolling(
      DebugOptions::WHILE_LOOP_UNROLLING_FULL_UNROLL);

  ASSERT_OK(GetOptimizedModuleForExecutable(kHloString, config).status());
}

static absl::Status MockCustomCallExecuteF32(
    ffi::BufferR1<F32> src, ffi::Result<ffi::BufferR1<F32>> dst) {
  return absl::OkStatus();
}

XLA_FFI_DEFINE_HANDLER(
    kMockCustomCallExecuteF32, MockCustomCallExecuteF32,
    ffi::Ffi::Bind().Arg<ffi::BufferR1<F32>>().Ret<ffi::BufferR1<F32>>());

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "__xla_test_mock_custom_call_f32",
                         "gpu",
                         XLA_FFI_Handler_Bundle{
                             /*instantiate=*/nullptr,
                             /*prepare=*/nullptr,
                             /*initialize=*/nullptr,
                             /*execute=*/kMockCustomCallExecuteF32,
                         });

XLA_FFI_DEFINE_HANDLER(
    kMockSlicedCustomCallExecute,
    [](ffi::AnyBuffer, ffi::AnyBuffer, ffi::Result<ffi::AnyBuffer>) {
      return absl::OkStatus();
    },
    ffi::Ffi::Bind()
        .Arg<ffi::AnyBuffer>()
        .Arg<ffi::AnyBuffer>()
        .Ret<ffi::AnyBuffer>());

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "__xla_test_sliced_custom_call",
                         "gpu", kMockSlicedCustomCallExecute);

class DynamicSliceFusionMemorySpaceTest
    : public GpuCompilerTest,
      public ::testing::WithParamInterface<bool> {
 protected:
  absl::StatusOr<std::unique_ptr<Executable>> CompileWithDynamicSliceFusion(
      absl::string_view hlo) {
    HloModuleConfig config = GetModuleConfigForTest();
    config.mutable_debug_options().set_xla_gpu_enable_dynamic_slice_fusion(
        true);
    ABSL_ASSIGN_OR_RETURN(auto module, ParseAndReturnVerifiedModule(hlo, config));
    Compiler::CompileOptions compile_options;
    compile_options.gpu_topology = GetSingleDeviceGpuTopology(
        /*platform_version=*/"", gpu_target_config());
    ABSL_ASSIGN_OR_RETURN(
        auto optimized_module,
        compiler()->RunHloPasses(std::move(module), /*executor=*/nullptr,
                                 compile_options));
    return compiler()->RunBackend(std::move(optimized_module),
                                  /*executor=*/nullptr, compile_options);
  }
};

TEST_P(DynamicSliceFusionMemorySpaceTest, PreservesSymmetricMemory) {
  constexpr absl::string_view kHloTemplate = R"(
    HloModule test

    ENTRY main {
      input = f32[128]{0} parameter(0)
      weights = f32[256]{0} parameter(1)
      destination = f32[256]{0} parameter(2)
      offset = s32[] constant(128)
      weight_slice = f32[128]{0} slice(weights), slice={[128:256]}
      call = f32[128]{0} custom-call(input, weight_slice),
        custom_call_target="__xla_test_sliced_custom_call",
        api_version=API_VERSION_TYPED_FFI,
        frontend_attributes={operands_memory_spaces="{0:7}", results_memory_spaces="{0:7}"}
      $root
    }
  )";

  const bool update_slice = GetParam();
  std::string hlo = absl::StrReplaceAll(
      kHloTemplate,
      {{"$root", update_slice
                     ? "ROOT result = f32[256]{0} dynamic-update-slice("
                       "destination, call, offset)"
                     : "ROOT result = f32[128]{0} copy(call)"}});
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_enable_dynamic_slice_fusion(true);
  ASSERT_OK_AND_ASSIGN(auto compiled,
                       GetOptimizedModuleForExecutable(hlo, config));
  const HloComputation* entry = compiled.first->entry_computation();
  const HloInstruction* result = entry->root_instruction();
  ASSERT_EQ(result->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(result->shape().layout().memory_space(), 0);

  const HloInstruction* fusion = result->operand(0);
  ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
  ASSERT_OK_AND_ASSIGN(auto backend_config,
                       fusion->backend_config<GpuBackendConfig>());
  EXPECT_EQ(
      backend_config.fusion_backend_config().custom_fusion_config().name(),
      "dynamic_slice_fusion");
  EXPECT_EQ(fusion->shape().layout().memory_space(),
            Layout::kCollectiveMemorySpace);

  // The unsliced symmetric input needs an isolation copy even though the
  // ordinary weight slice is what enables fusion.
  ASSERT_EQ(fusion->operand_count(), update_slice ? 3 : 2);
  const HloInstruction* input = fusion->operand(1);
  ASSERT_EQ(input->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(input->operand(0), entry->parameter_instruction(0));
  EXPECT_EQ(input->shape().layout().memory_space(),
            Layout::kCollectiveMemorySpace);
  EXPECT_EQ(fusion->operand(0), entry->parameter_instruction(1));
  EXPECT_EQ(fusion->operand(0)->shape().layout().memory_space(), 0);

  if (update_slice) {
    const HloInstruction* destination = fusion->operand(2);
    ASSERT_EQ(destination->opcode(), HloOpcode::kCopy);
    EXPECT_EQ(destination->operand(0), entry->parameter_instruction(2));
    EXPECT_EQ(destination->shape().layout().memory_space(),
              Layout::kCollectiveMemorySpace);
  }
}

TEST_P(DynamicSliceFusionMemorySpaceTest, PreservesSymmetricResultAlias) {
  constexpr absl::string_view kMatchingSliceHlo = R"(
    HloModule test

    ENTRY main {
      input = f32[256]{0} parameter(0)
      weights = f32[128]{0} parameter(1)
      offset = s32[] constant(128)
      input_slice = f32[128]{0} dynamic-slice(input, offset),
        dynamic_slice_sizes={128}
      call = f32[128]{0} custom-call(input_slice, weights),
        custom_call_target="__xla_test_sliced_custom_call",
        api_version=API_VERSION_TYPED_FFI,
        output_to_operand_aliasing={{}: (0, {})},
        frontend_attributes={results_memory_spaces="{0:7}"}
      ROOT result = f32[256]{0} dynamic-update-slice(input, call, offset)
    }
  )";
  constexpr absl::string_view kDirectHlo = R"(
    HloModule test

    ENTRY main {
      input = f32[128]{0} parameter(0)
      weights = f32[256]{0} parameter(1)
      weight_slice = f32[128]{0} slice(weights), slice={[128:256]}
      ROOT call = f32[128]{0} custom-call(input, weight_slice),
        custom_call_target="__xla_test_sliced_custom_call",
        api_version=API_VERSION_TYPED_FFI,
        output_to_operand_aliasing={{}: (0, {})},
        frontend_attributes={results_memory_spaces="{0:7}"}
    }
  )";
  const bool update_slice = GetParam();
  ASSERT_OK_AND_ASSIGN(auto executable,
                       CompileWithDynamicSliceFusion(
                           update_slice ? kMatchingSliceHlo : kDirectHlo));
  const auto* gpu_executable =
      absl::down_cast<GpuExecutable*>(executable.get());
  const HloComputation* entry = gpu_executable->module().entry_computation();
  const HloInstruction* result = entry->root_instruction();
  ASSERT_EQ(result->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(result->shape().layout().memory_space(), 0);

  const HloInstruction* fusion = result->operand(0);
  ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
  ASSERT_OK_AND_ASSIGN(auto backend_config,
                       fusion->backend_config<GpuBackendConfig>());
  EXPECT_EQ(
      backend_config.fusion_backend_config().custom_fusion_config().name(),
      "dynamic_slice_fusion");
  EXPECT_EQ(fusion->shape().layout().memory_space(),
            Layout::kCollectiveMemorySpace);

  ASSERT_EQ(fusion->operand_count(), 2);
  const HloInstruction* input = fusion->operand(update_slice ? 0 : 1);
  ASSERT_EQ(input->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(input->operand(0), entry->parameter_instruction(0));
  EXPECT_EQ(input->operand(0)->shape().layout().memory_space(), 0);
  EXPECT_EQ(input->shape().layout().memory_space(),
            Layout::kCollectiveMemorySpace);
  const HloInstruction* weights = fusion->operand(update_slice ? 1 : 0);
  EXPECT_EQ(weights, entry->parameter_instruction(1));
  EXPECT_EQ(weights->shape().layout().memory_space(), 0);

  if (update_slice) {
    const HloInstruction* update = fusion->fused_expression_root();
    ASSERT_EQ(update->opcode(), HloOpcode::kDynamicUpdateSlice);
    const HloInstruction* call = update->operand(1);
    ASSERT_EQ(call->opcode(), HloOpcode::kCustomCall);
    EXPECT_TRUE(call->operand(0)->opcode() == HloOpcode::kSlice ||
                call->operand(0)->opcode() == HloOpcode::kDynamicSlice);
  }

  // The inner custom call's alias must survive even though only its result
  // requests collective memory and the fusion has no explicit alias
  // declaration.
  EXPECT_THAT(fusion->output_operand_aliasing(), IsEmpty());
  ASSERT_OK_AND_ASSIGN(
      auto assignment,
      BufferAssignment::FromProto(
          *gpu_executable->buffer_assignment_proto(), &gpu_executable->module(),
          compiler()->BufferSizeBytesFunction(), gpu_executable->alias_info()));
  ASSERT_OK_AND_ASSIGN(auto result_slice,
                       assignment->GetUniqueSlice(fusion, {}));
  ASSERT_OK_AND_ASSIGN(auto input_slice, assignment->GetUniqueSlice(input, {}));
  EXPECT_EQ(result_slice, input_slice);
  EXPECT_EQ(result_slice.allocation()->color(), Layout::kCollectiveMemorySpace);
}

TEST_P(DynamicSliceFusionMemorySpaceTest,
       PreservesSymmetricAliasWithSeparateBuffers) {
  constexpr absl::string_view kHloTemplate = R"(
    HloModule test

    ENTRY main {
      input = f32[256]{0} parameter(0)
      weights = f32[128]{0} parameter(1)
      destination = f32[256]{0} parameter(2)
      offset = s32[] constant(128)
      input_slice = f32[128]{0} dynamic-slice(input, offset),
        dynamic_slice_sizes={128}
      call = f32[128]{0} custom-call(input_slice, weights),
        custom_call_target="__xla_test_sliced_custom_call",
        api_version=API_VERSION_TYPED_FFI,
        output_to_operand_aliasing={{}: (0, {})},
        frontend_attributes={$attribute="{0:7}"}
      $root
    }
  )";

  const bool update_slice = GetParam();
  for (absl::string_view attribute :
       {"operands_memory_spaces", "results_memory_spaces"}) {
    SCOPED_TRACE(attribute);
    std::string hlo = absl::StrReplaceAll(
        kHloTemplate,
        {{"$attribute", attribute},
         {"$root", update_slice
                       ? "ROOT result = f32[256]{0} dynamic-update-slice("
                         "destination, call, offset)"
                       : "ROOT result = f32[128]{0} copy(call)"}});
    ASSERT_OK_AND_ASSIGN(auto executable, CompileWithDynamicSliceFusion(hlo));
    const auto* gpu_executable =
        absl::down_cast<GpuExecutable*>(executable.get());
    const HloInstruction* result =
        gpu_executable->module().entry_computation()->root_instruction();
    ASSERT_EQ(result->opcode(), HloOpcode::kCopy);
    const HloInstruction* fusion = result->operand(0);
    ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
    ASSERT_OK_AND_ASSIGN(auto backend_config,
                         fusion->backend_config<GpuBackendConfig>());
    EXPECT_EQ(
        backend_config.fusion_backend_config().custom_fusion_config().name(),
        "dynamic_slice_fusion");
    ASSERT_EQ(fusion->operand_count(), update_slice ? 3 : 2);

    ASSERT_OK_AND_ASSIGN(
        auto assignment,
        BufferAssignment::FromProto(*gpu_executable->buffer_assignment_proto(),
                                    &gpu_executable->module(),
                                    compiler()->BufferSizeBytesFunction(),
                                    gpu_executable->alias_info()));
    ASSERT_OK_AND_ASSIGN(auto result_slice,
                         assignment->GetUniqueSlice(fusion, {}));
    ASSERT_OK_AND_ASSIGN(auto input_slice,
                         assignment->GetUniqueSlice(fusion->operand(0), {}));
    // The emitter copies the aliased input into this result allocation and
    // passes the result pointer as both the custom call's input and output.
    EXPECT_NE(result_slice, input_slice);
    EXPECT_EQ(result_slice.allocation()->color(),
              Layout::kCollectiveMemorySpace);
    if (attribute == "operands_memory_spaces") {
      EXPECT_EQ(input_slice.allocation()->color(),
                Layout::kCollectiveMemorySpace);
    }
    if (update_slice) {
      ASSERT_OK_AND_ASSIGN(auto destination_slice,
                           assignment->GetUniqueSlice(fusion->operand(2), {}));
      EXPECT_EQ(result_slice, destination_slice);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(DynamicSliceFusion, DynamicSliceFusionMemorySpaceTest,
                         Values(false, true),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "DynamicUpdateSlice"
                                             : "DirectResult";
                         });

class FrontendAttributesMemorySpaceTest
    : public GpuCompilerTest,
      public ::testing::WithParamInterface<bool> {};

TEST_P(FrontendAttributesMemorySpaceTest, DirectUsage) {
  constexpr absl::string_view kHloTemplate = R"(
    HloModule test$0

    ENTRY test_computation {
      p = f32[16] parameter(0)
      ROOT cc = f32[16] custom-call(p),
        custom_call_target="__xla_test_mock_custom_call_f32",
        api_version=API_VERSION_TYPED_FFI,
        frontend_attributes={
          operands_memory_spaces="{0:7}",
          results_memory_spaces="{0:7}"
        }
    }
  )";

  bool use_input_output_alias = GetParam();
  // Inject the alias layout configuration into the HLO
  std::string hlo_text = absl::StrReplaceAll(
      kHloTemplate,
      {{"$0",
        use_input_output_alias ? ", input_output_alias={ {}: (0, {}) }" : ""}});

  HloModuleConfig config = GetModuleConfigForTest();

  std::pair<const HloModule*, std::unique_ptr<OpaqueExecutable>>
      optimized_module_and_executable;
  ASSERT_OK_AND_ASSIGN(optimized_module_and_executable,
                       GetOptimizedModuleForExecutable(hlo_text, config));

  const HloModule* optimized_module = optimized_module_and_executable.first;

  // Regardless of the input_output_alias it should be two copies
  constexpr absl::string_view expected_check = R"(
    // CHECK: %p = f32[16]{0} parameter(0)
    // CHECK: [[COPY0:%copy[0-9.]*]] = f32[16]{0:S(7)} copy(%p)
    // CHECK: %cc = f32[16]{0:S(7)} custom-call([[COPY0]])
    // CHECK: ROOT %copy{{.*}} = f32[16]{0} copy(%cc)
  )";

  EXPECT_THAT(RunFileCheck(
                  optimized_module->ToString(HloPrintOptions{}
                                                 .set_print_operand_shape(false)
                                                 .set_print_metadata(false)),
                  expected_check),
              absl_testing::IsOkAndHolds(true));
}

TEST_P(FrontendAttributesMemorySpaceTest, LoopUsage) {
  constexpr absl::string_view kHloTemplate = R"(
    HloModule test$0

    while_condition {
      params = (s32[], f32[16]) parameter(0)
      loop_counter = s32[] get-tuple-element(params), index=0
      limit = s32[] constant(3)
      ROOT result = pred[] compare(loop_counter, limit), direction=LT
    }

    while_body {
      params = (s32[], f32[16]) parameter(0)
      loop_counter = s32[] get-tuple-element(params), index=0
      cc_input = f32[16] get-tuple-element(params), index=1
      cc = f32[16] custom-call(cc_input),
        custom_call_target="__xla_test_mock_custom_call_f32",
        api_version=API_VERSION_TYPED_FFI,
        frontend_attributes={
          operands_memory_spaces="{0:7}",
          results_memory_spaces="{0:7}"
        }
      new_loop_counter = s32[] add(loop_counter, s32[] constant(1))
      ROOT result = (s32[], f32[16]) tuple(new_loop_counter, cc)
    }

    ENTRY entry_computation {
      init_loop_counter = s32[] constant(0)
      input = f32[16] parameter(0)
      while_init = tuple(init_loop_counter, input)
      while = (s32[], f32[16]) while(while_init), condition=while_condition, body=while_body
      ROOT result = get-tuple-element(while), index=1
    }
  )";

  bool use_input_output_alias = GetParam();
  // Inject the alias layout configuration into the HLO
  std::string hlo_text = absl::StrReplaceAll(
      kHloTemplate,
      {{"$0",
        use_input_output_alias ? ", input_output_alias={ {}: (0, {}) }" : ""}});

  HloModuleConfig config = GetModuleConfigForTest();

  std::pair<const HloModule*, std::unique_ptr<OpaqueExecutable>>
      optimized_module_and_executable;
  ASSERT_OK_AND_ASSIGN(optimized_module_and_executable,
                       GetOptimizedModuleForExecutable(hlo_text, config));

  const HloModule* optimized_module = optimized_module_and_executable.first;

  // Regardless of the input_output_alias it should be two copies
  constexpr absl::string_view expected_check = R"(
    // CHECK: %input = f32[16]{0} parameter(0)
    // CHECK: [[COPY0:%copy[0-9.]*]] = f32[16]{0:S(7)} copy(%input)
    // CHECK: %tuple = (s32[], f32[16]{0:S(7)}) tuple(%copy{{.*}}, [[COPY0]])
    // CHECK: %while = (s32[], f32[16]{0:S(7)}) while(%tuple)
    // CHECK: [[RESULT:%result[0-9.]*]] = f32[16]{0:S(7)} get-tuple-element(%while), index=1
    // CHECK: ROOT %copy{{.*}} = f32[16]{0} copy([[RESULT]])
  )";

  EXPECT_THAT(RunFileCheck(
                  optimized_module->ToString(HloPrintOptions{}
                                                 .set_print_operand_shape(false)
                                                 .set_print_metadata(false)),
                  expected_check),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(GpuCompilerTest, NonIotaStaticDeviceAssignment) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      p = f32[2] parameter(0)
      ROOT res = f32[2] copy(p)
    }
  )";
  HloModuleConfig config = GetModuleConfigForTest();
  config.set_replica_count(1);
  config.set_num_partitions(2);

  DeviceAssignment device_assignment(/*replica_count=*/1,
                                     /*computation_count=*/2);
  device_assignment(0, 0) = 1;
  device_assignment(0, 1) = 0;
  config.set_static_device_assignment(device_assignment);

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo, config));

  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology =
      GpuTopology(/*platform_version=*/"", 2, 1, 1, gpu_target_config());

  absl::ScopedMockLog mock_log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(
      mock_log,
      Log(absl::LogSeverity::kError, ::testing::_,
          ::testing::HasSubstr("XLA:GPU only supports IOTA device assignment")))
      .Times(1);
  mock_log.StartCapturingLogs();

  auto executable_or_status =
      compiler()->RunBackend(std::move(module), nullptr, compile_options);
  mock_log.StopCapturingLogs();

  EXPECT_OK(executable_or_status);
}

TEST_F(GpuCompilerTest, AllZerosStaticDeviceAssignmentDoesNotLogError) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      p = f32[2] parameter(0)
      ROOT res = f32[2] copy(p)
    }
  )";
  HloModuleConfig config = GetModuleConfigForTest();
  config.set_replica_count(1);
  config.set_num_partitions(2);

  DeviceAssignment device_assignment(/*replica_count=*/1,
                                     /*computation_count=*/2);
  device_assignment(0, 0) = 0;
  device_assignment(0, 1) = 0;
  config.set_static_device_assignment(device_assignment);

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo, config));

  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology =
      GpuTopology(/*platform_version=*/"", 2, 1, 1, gpu_target_config());

  absl::ScopedMockLog mock_log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(
      mock_log,
      Log(absl::LogSeverity::kError, ::testing::_,
          ::testing::HasSubstr("XLA:GPU only supports IOTA device assignment")))
      .Times(0);
  mock_log.StartCapturingLogs();

  auto executable_or_status =
      compiler()->RunBackend(std::move(module), nullptr, compile_options);
  mock_log.StopCapturingLogs();

  EXPECT_OK(executable_or_status);
}

INSTANTIATE_TEST_SUITE_P(FrontendAttributesMemorySpace,
                         FrontendAttributesMemorySpaceTest, ::testing::Bool(),
                         [](const ::testing::TestParamInfo<bool>& info) {
                           return info.param ? "with_alias" : "no_alias";
                         });

TEST_F(GpuCompilerTest, SymmetricBuffersFilter) {
  constexpr absl::string_view kHloText = R"(
    HloModule test

    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    add_s32 {
      lhs = s32[] parameter(0)
      rhs = s32[] parameter(1)
      ROOT add = s32[] add(lhs, rhs)
    }

    ENTRY main {
      p0 = f32[1024] parameter(0)
      p1 = s32[1024] parameter(1)
      p2 = f32[2048] parameter(2)

      ar_f32 = f32[1024] all-reduce(p0), replica_groups={}, to_apply=add, channel_id=1
      ar_s32 = s32[1024] all-reduce(p1), replica_groups={}, to_apply=add_s32, channel_id=2
      ar_f32_large = f32[2048] all-reduce(p2), replica_groups={}, to_apply=add, channel_id=3
      ROOT tuple = (f32[1024], s32[1024], f32[2048]) tuple(ar_f32, ar_s32, ar_f32_large)
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_all_reduce_combine_threshold_bytes(
      0);
  // Enable symmetric buffers only for AllReduce F32 up to 4096 bytes.
  auto* filter = config.mutable_debug_options()
                     .add_xla_enable_nccl_symmetric_buffers_for_collectives();
  filter->set_collective(DebugOptions::ALLREDUCE);
  filter->set_max_size_bytes(4096);
  filter->set_op_type(xla::F32);

  std::pair<const HloModule*, std::unique_ptr<OpaqueExecutable>>
      optimized_module_and_executable;
  ASSERT_OK_AND_ASSIGN(optimized_module_and_executable,
                       GetOptimizedModuleForExecutable(kHloText, config));

  const HloModule* optimized_module = optimized_module_and_executable.first;

  // We use FileCheck to verify that:
  // - channel 1 has S(1) (f32, 4096 bytes)
  // - channel 2 does NOT have S(1) (s32, 4096 bytes - filtered out by type)
  // - channel 3 does NOT have S(1) (f32, 8192 bytes - filtered out by size)

  constexpr absl::string_view expected_check = R"(
    // CHECK-DAG: f32[1024]{0:S(7)}{{.*}}all-reduce{{.*}}channel_id=1
    // CHECK-DAG: s32[1024]{0}{{.*}}all-reduce{{.*}}channel_id=2
    // CHECK-DAG: f32[2048]{0}{{.*}}all-reduce{{.*}}channel_id=3
  )";

  EXPECT_THAT(RunFileCheck(
                  optimized_module->ToString(HloPrintOptions{}
                                                 .set_print_operand_shape(false)
                                                 .set_print_metadata(false)),
                  expected_check),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(GpuCompilerTest, SymmetricBuffersMultipleCollectives) {
  constexpr absl::string_view kHloText = R"(
    HloModule test

    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    ENTRY main {
      p0 = f32[1024] parameter(0)
      p_ag = f32[512] parameter(1)
      p1 = f32[2048] parameter(2)

      ar = f32[1024] all-reduce(p0), replica_groups={}, to_apply=add, channel_id=1
      ag = f32[1024] all-gather(p_ag), replica_groups={{0,1}}, dimensions={0}, use_global_device_ids=true, channel_id=2
      ar_large = f32[2048] all-reduce(p1), replica_groups={}, to_apply=add, channel_id=3

      ROOT tuple = (f32[1024], f32[1024], f32[2048]) tuple(ar, ag, ar_large)
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_all_reduce_combine_threshold_bytes(
      0);
  config.mutable_debug_options().set_xla_gpu_all_gather_combine_threshold_bytes(
      0);

  // Enable symmetric buffers for ALL collectives F32 up to 4096 bytes.
  auto* filter = config.mutable_debug_options()
                     .add_xla_enable_nccl_symmetric_buffers_for_collectives();
  filter->set_collective(DebugOptions::ALLCOLLECTIVES);
  filter->set_max_size_bytes(4096);
  filter->set_op_type(xla::F32);

  std::pair<const HloModule*, std::unique_ptr<OpaqueExecutable>>
      optimized_module_and_executable;
  ASSERT_OK_AND_ASSIGN(optimized_module_and_executable,
                       GetOptimizedModuleForExecutable(kHloText, config));

  const HloModule* optimized_module = optimized_module_and_executable.first;

  constexpr absl::string_view expected_check = R"(
    // CHECK-DAG: f32[1024]{0:S(7)}{{.*}}all-reduce{{.*}}channel_id=1
    // CHECK-DAG: f32[1024]{0:S(7)}{{.*}}all-gather{{.*}}channel_id=2
    // CHECK-DAG: f32[2048]{0}{{.*}}all-reduce{{.*}}channel_id=3
  )";

  EXPECT_THAT(RunFileCheck(
                  optimized_module->ToString(HloPrintOptions{}
                                                 .set_print_operand_shape(false)
                                                 .set_print_metadata(false)),
                  expected_check),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(GpuCompilerTest, SymmetricBuffersSeveralFilters) {
  constexpr absl::string_view kHloText = R"(
    HloModule test

    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    ENTRY main {
      p0 = f32[1024] parameter(0)
      p1 = s32[1024] parameter(1)

      ar = f32[1024] all-reduce(p0), replica_groups={}, to_apply=add, channel_id=1
      ag = s32[2048] all-gather(p1), replica_groups={{0,1}}, dimensions={0}, use_global_device_ids=true, channel_id=2

      ROOT tuple = (f32[1024], s32[2048]) tuple(ar, ag)
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_all_reduce_combine_threshold_bytes(
      0);
  config.mutable_debug_options().set_xla_gpu_all_gather_combine_threshold_bytes(
      0);

  // Filter 1: AllReduce F32
  {
    auto* filter = config.mutable_debug_options()
                       .add_xla_enable_nccl_symmetric_buffers_for_collectives();
    filter->set_collective(DebugOptions::ALLREDUCE);
    filter->set_op_type(xla::F32);
  }
  // Filter 2: AllGather S32
  {
    auto* filter = config.mutable_debug_options()
                       .add_xla_enable_nccl_symmetric_buffers_for_collectives();
    filter->set_collective(DebugOptions::ALLGATHER);
    filter->set_op_type(xla::S32);
  }

  std::pair<const HloModule*, std::unique_ptr<OpaqueExecutable>>
      optimized_module_and_executable;
  ASSERT_OK_AND_ASSIGN(optimized_module_and_executable,
                       GetOptimizedModuleForExecutable(kHloText, config));

  const HloModule* optimized_module = optimized_module_and_executable.first;

  constexpr absl::string_view expected_check = R"(
    // CHECK-DAG: f32[1024]{0:S(7)}{{.*}}all-reduce{{.*}}channel_id=1
    // CHECK-DAG: s32[2048]{0:S(7)}{{.*}}all-gather{{.*}}channel_id=2
  )";

  EXPECT_THAT(RunFileCheck(
                  optimized_module->ToString(HloPrintOptions{}
                                                 .set_print_operand_shape(false)
                                                 .set_print_metadata(false)),
                  expected_check),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(GpuCompilerTest, SymmetricBuffersOverlappingFilters) {
  constexpr absl::string_view kHloText = R"(
    HloModule test

    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    ENTRY main {
      p0 = f32[1024] parameter(0)
      p1 = f32[2048] parameter(1)

      ar_small = f32[1024] all-reduce(p0), replica_groups={}, to_apply=add, channel_id=1
      ar_large = f32[2048] all-reduce(p1), replica_groups={}, to_apply=add, channel_id=2

      ROOT tuple = (f32[1024], f32[2048]) tuple(ar_small, ar_large)
    }
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_all_reduce_combine_threshold_bytes(
      0);

  // Filter 1: AllReduce F32 up to 4096 bytes
  {
    auto* filter = config.mutable_debug_options()
                       .add_xla_enable_nccl_symmetric_buffers_for_collectives();
    filter->set_collective(DebugOptions::ALLREDUCE);
    filter->set_max_size_bytes(4096);
    filter->set_op_type(xla::F32);
  }
  // Filter 2: AllReduce F32 up to 8192 bytes
  {
    auto* filter = config.mutable_debug_options()
                       .add_xla_enable_nccl_symmetric_buffers_for_collectives();
    filter->set_collective(DebugOptions::ALLREDUCE);
    filter->set_max_size_bytes(8192);
    filter->set_op_type(xla::F32);
  }

  std::pair<const HloModule*, std::unique_ptr<OpaqueExecutable>>
      optimized_module_and_executable;
  ASSERT_OK_AND_ASSIGN(optimized_module_and_executable,
                       GetOptimizedModuleForExecutable(kHloText, config));

  const HloModule* optimized_module = optimized_module_and_executable.first;

  constexpr absl::string_view expected_check = R"(
    // CHECK-DAG: f32[1024]{0:S(7)}{{.*}}all-reduce{{.*}}channel_id=1
    // CHECK-DAG: f32[2048]{0:S(7)}{{.*}}all-reduce{{.*}}channel_id=2
  )";

  EXPECT_THAT(RunFileCheck(
                  optimized_module->ToString(HloPrintOptions{}
                                                 .set_print_operand_shape(false)
                                                 .set_print_metadata(false)),
                  expected_check),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(GpuCompilerTest, TritonGemmDisabledDotNormalizationToCublas) {
  const char* hlo_text = R"(
HloModule source_dots

ENTRY source_dots_computation {
  %lhs = bf16[1024,32,128]{2,1,0} parameter(0)
  %rhs_q = bf16[128,128]{1,0} parameter(1)
  %rhs_k = bf16[128,128]{1,0} parameter(2)
  %rhs_v = bf16[128,128]{1,0} parameter(3)

  %dot_q = bf16[1024,32,128]{2,1,0} dot(%lhs, %rhs_q), lhs_contracting_dims={2}, rhs_contracting_dims={0}
  %dot_k = bf16[1024,32,128]{2,1,0} dot(%lhs, %rhs_k), lhs_contracting_dims={2}, rhs_contracting_dims={0}
  %dot_v = bf16[1024,32,128]{2,1,0} dot(%lhs, %rhs_v), lhs_contracting_dims={2}, rhs_contracting_dims={0}

  ROOT %result = (bf16[1024,32,128]{2,1,0}, bf16[1024,32,128]{2,1,0}, bf16[1024,32,128]{2,1,0}) tuple(%dot_q, %dot_k, %dot_v)
}
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_enable_triton_gemm(false);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                       GetOptimizedModule(hlo_text, config));

  constexpr absl::string_view expected_check = R"(
    // CHECK: custom_call_target="__cublas
  )";

  EXPECT_THAT(RunFileCheck(optimized_module->ToString(), expected_check),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(GpuCompilerTest, MixedPrecisionMultiDimDotDoesNotUpcastOperands) {
  if (!device_description().gpu_compute_capability().IsRocm() &&
      !get_cuda_cc().IsAtLeast(se::CudaComputeCapability::kVolta)) {
    GTEST_SKIP() << "Test requires Volta+ or ROCm GPU compute capability.";
  }

  const char* hlo_text = R"(
HloModule multi_dim_mixed_precision_dot

ENTRY main {
  p0 = f16[16,32,8,64]{3,2,1,0} parameter(0)
  p1 = f16[512,8,64]{2,1,0} parameter(1)
  ROOT dot = f32[16,32,512]{2,1,0} dot(p0, p1),
      lhs_contracting_dims={2,3}, rhs_contracting_dims={1,2}
}
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_enable_triton_gemm(false);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                       GetOptimizedModule(hlo_text, config));

  constexpr absl::string_view expected_check = R"(
    // CHECK-NOT: convert(
    // CHECK: custom_call_target="__cublas
  )";

  EXPECT_THAT(RunFileCheck(optimized_module->ToString(), expected_check),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(GpuCompilerTest, PreAmpereTritonGemmEnabledDotNormalizationToCublas) {
  if (device_description().gpu_compute_capability().IsRocm()) {
    GTEST_SKIP() << "ROCm does not have Ampere compute capability concept.";
  }
  if (get_cuda_cc().IsAtLeast(se::CudaComputeCapability::kAmpere)) {
    GTEST_SKIP() << "Test requires pre-Ampere GPU compute capability.";
  }

  const char* hlo_text = R"(
HloModule source_dots

ENTRY source_dots_computation {
  %lhs = bf16[1024,32,128]{2,1,0} parameter(0)
  %rhs_q = bf16[128,128]{1,0} parameter(1)
  %rhs_k = bf16[128,128]{1,0} parameter(2)
  %rhs_v = bf16[128,128]{1,0} parameter(3)

  %dot_q = bf16[1024,32,128]{2,1,0} dot(%lhs, %rhs_q), lhs_contracting_dims={2}, rhs_contracting_dims={0}
  %dot_k = bf16[1024,32,128]{2,1,0} dot(%lhs, %rhs_k), lhs_contracting_dims={2}, rhs_contracting_dims={0}
  %dot_v = bf16[1024,32,128]{2,1,0} dot(%lhs, %rhs_v), lhs_contracting_dims={2}, rhs_contracting_dims={0}

  ROOT %result = (bf16[1024,32,128]{2,1,0}, bf16[1024,32,128]{2,1,0}, bf16[1024,32,128]{2,1,0}) tuple(%dot_q, %dot_k, %dot_v)
}
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_enable_triton_gemm(true);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                       GetOptimizedModule(hlo_text, config));

  constexpr absl::string_view expected_check = R"(
    // CHECK: custom_call_target="__cublas
  )";

  EXPECT_THAT(RunFileCheck(optimized_module->ToString(), expected_check),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(GpuCompilerTest, TritonGemmDisabledSoftmaxStillUsesTriton) {
  if (device_description().gpu_compute_capability().IsRocm()) {
    GTEST_SKIP() << "ROCm does not have Ampere compute capability concept.";
  }
  if (!get_cuda_cc().IsAtLeast(se::CudaComputeCapability::kAmpere)) {
    GTEST_SKIP() << "Test requires Ampere GPU compute capability.";
  }

  const char* hlo_text = R"(
HloModule softmax

max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}

add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}

ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
  )";

  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_enable_triton_gemm(false);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> optimized_module,
                       GetOptimizedModule(hlo_text, config));

  constexpr absl::string_view expected_check = R"(
    // CHECK: kind=kCustom, calls=%triton_softmax_computation
  )";

  EXPECT_THAT(RunFileCheck(optimized_module->ToString(), expected_check),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(GpuCompilerTest, HostExecuteIsHostOffloadSet) {
  const char* hlo_text = R"(
HloModule test

%host_fn (p0: f32[4]) -> f32[4] {
  %p0 = f32[4] parameter(0)
  ROOT %add = f32[4] add(%p0, %p0)
}

ENTRY main {
  %p0 = f32[4]{0} parameter(0)
  %custom-call-start = ((f32[4]{0}), f32[4]{0}, token[]) custom-call-start(%p0),
    custom_call_target="HostExecute",
    called_computations={%host_fn},
    async_execution_thread="host"
  ROOT %custom-call-done = f32[4]{0} custom-call-done(%custom-call-start)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));

  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology =
      GetSingleDeviceGpuTopology(/*platform_version=*/"", gpu_target_config());
  compile_options.early_exit_with_layouts = false;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      compiler()->RunBackend(std::move(module), /*executor=*/nullptr,
                             compile_options));
  std::unique_ptr<GpuExecutable> gpu_exec(
      static_cast<GpuExecutable*>(executable.release()));

  // Find HostExecuteStartThunk
  const HostExecuteStartThunk* host_execute_start_thunk = nullptr;
  for (const auto& thunk : gpu_exec->thunk_executor().thunks()) {
    if (thunk->kind() == Thunk::Kind::kHostExecuteStart) {
      host_execute_start_thunk =
          static_cast<const HostExecuteStartThunk*>(thunk.get());
      break;
    }
  }
  ASSERT_NE(host_execute_start_thunk, nullptr);

  const auto& proto = host_execute_start_thunk->executable_proto();
  ASSERT_TRUE(proto.has_aot_compilation_result());
  const auto& aot_result = proto.aot_compilation_result();
  ASSERT_TRUE(aot_result.has_hlo_module());
  const auto& config = aot_result.hlo_module().config();
  ASSERT_TRUE(config.has_debug_options());
  const auto& debug_options = config.debug_options();

  const auto& extra_options = debug_options.xla_backend_extra_options();
  auto it = extra_options.find("xla_is_host_offload");
  ASSERT_NE(it, extra_options.end());
  EXPECT_EQ(it->second, "true");
}

TEST_F(GpuCompilerTest, EarlyExitAfterConfigAssignment) {
  absl::string_view hlo_text = R"hlo(
    HloModule gemm

    ENTRY main {
      p0 = f32[32,32]{1,0} parameter(0)
      p1 = f32[32,32]{1,0} parameter(1)
      ROOT dot = f32[32,32] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
)hlo";

  AotCompilationOptions aot_options(compiler()->PlatformId());
  aot_options.set_gpu_topology(
      GetSingleDeviceGpuTopology(/*platform_version=*/"", gpu_target_config()));
  aot_options.set_early_exit_point(
      AotCompilationOptions::EarlyExitPoint::kAfterConfigAssignment);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<CompiledModule>> aot_results,
      compiler()->CompileAheadOfTime(std::move(module), aot_options));

  ASSERT_EQ(aot_results.size(), 1);
  const HloModule* optimized_module = aot_results[0]->optimized_module();
  ASSERT_NE(optimized_module, nullptr);

  // Make sure both the pre-autotune and autotuner passes are run.
  EXPECT_THAT(optimized_module, HasExpectedPasses(std::vector<std::string>{
                                    "layout-assignment", "cublas-gemm-rewriter",
                                    "config-assigner"}));
}

TEST_F(GpuCompilerTest, DevicelessCollectiveFusionWithTopologyFlag) {
  if (device_description().gpu_compute_capability().IsRocm()) {
    GTEST_SKIP() << "Test requires CUDA backend.";
  }

  constexpr absl::string_view kHloText = R"hlo(
    HloModule all_reduce_module, num_partitions=1, replica_count=8

    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }

    ENTRY main {
      p0 = f32[1024]{0} parameter(0)
      ROOT ar = f32[1024]{0} all-reduce(p0),
        channel_id=1, replica_groups={{0,1,2,3,4,5,6,7}},
        use_global_device_ids=true, to_apply=add
    }
  )hlo";

  HloModuleConfig config = GetModuleConfigForTest(/*replica_count=*/8);
  config.mutable_debug_options().set_xla_gpu_topology_filename(
      "oberon_b200:1x2x4");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloText, config));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      compiler()->RunHloPasses(std::move(module), /*executor=*/nullptr,
                               Compiler::CompileOptions{}));

  constexpr absl::string_view kExpected = R"(
    // CHECK: %[[FUSION_COMPUTATION:.*]] ({{.*}}: f32[1024]) -> f32[1024] {
    // CHECK:   %[[P0:.*]] = f32[1024]{0} parameter(0)
    // CHECK:   ROOT {{.*}} = f32[1024]{0} all-reduce(%[[P0]])
    // CHECK: }
    // CHECK: %[[ASYNC_COMPUTATION:.*]] ({{.*}}: f32[1024]) -> f32[1024] {
    // CHECK:   %[[ASYNC_P0:.*]] = f32[1024]{0} parameter(0)
    // CHECK:   ROOT {{.*}} = f32[1024]{0} fusion(%[[ASYNC_P0]]), kind=kCustom, calls=%[[FUSION_COMPUTATION]], backend_config={{{.*}}"kind":"__triton_collective"
    // CHECK: }
    // CHECK: ENTRY %main ({{.*}}: f32[1024]) -> f32[1024] {
    // CHECK:   %[[P0_ENTRY:.*]] = f32[1024]{0} parameter(0)
    // CHECK:   %[[ASYNC_START:.*]] = ((f32[1024]{0}), f32[1024]{0}) async-start(%[[P0_ENTRY]]), calls=%[[ASYNC_COMPUTATION]]
    // CHECK:   ROOT {{.*}} = f32[1024]{0} async-done(%[[ASYNC_START]])
    // CHECK: }
  )";
  EXPECT_THAT(RunFileCheck(optimized_module->ToString(), kExpected),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(GpuCompilerTest, InlinesXlaLateCallsOnGpu) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule InlinesXlaLateCallsOnGpu

%callee (x: f32[]) -> f32[] {
  %x = f32[] parameter(0)
  ROOT %mul = f32[] multiply(%x, %x)
}

ENTRY %main (a: f32[]) -> f32[] {
  %a = f32[] parameter(0)
  ROOT %call = f32[] call(%a), to_apply=%callee, frontend_attributes={inlineable="xla_late"}
}
  )hlo";

  HloModuleConfig config = GetModuleConfigForTest();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloText, config));

  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology =
      GetSingleDeviceGpuTopology(/*platform_version=*/"", gpu_target_config());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      compiler()->RunHloPasses(std::move(module), /*executor=*/nullptr,
                               compile_options));

  for (const HloComputation* computation :
       optimized_module->MakeNonfusionComputations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      EXPECT_NE(instruction->opcode(), HloOpcode::kCall);
      EXPECT_FALSE(instruction->has_frontend_attribute("inlineable"));
    }
  }
}

TEST_F(GpuCompilerTest, InlinesSingleShardShardyManualComputationOnGpu) {
  // Boundary shape custom calls are omitted because trivial single-shard manual
  // computations are canonicalized away before HLO, and ShardyXLA(false)
  // rejects unlowered shape custom calls. We keep this synthetic HLO test to
  // ensure EraseXlaLateFrontendAttributes preserves `inlineable="xla_late"` on
  // `xla.sdy.manual_computation_body`, ShardyXLA(false) erases it and renames
  // the callee to `inlineable_callee`, and the post-SPMD CallInliner inlines
  // the call.
  constexpr absl::string_view kHloText = R"hlo(
HloModule InlinesSingleShardShardyManualComputationOnGpu

%xla.sdy.manual_computation_body (x: f32[4]) -> f32[4] {
  %x = f32[4] parameter(0)
  ROOT %mul = f32[4] multiply(%x, %x)
}

ENTRY %main (a: f32[4]) -> f32[4] {
  %a = f32[4] parameter(0)
  ROOT %call = f32[4] call(%a), to_apply=%xla.sdy.manual_computation_body, frontend_attributes={inlineable="xla_late"}
}
  )hlo";

  HloModuleConfig config = GetModuleConfigForTest();
  config.set_use_shardy_partitioner(true);
  config.set_num_partitions(1);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloText, config));

  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology =
      GetSingleDeviceGpuTopology(/*platform_version=*/"", gpu_target_config());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      compiler()->RunHloPasses(std::move(module), /*executor=*/nullptr,
                               compile_options));

  for (const HloComputation* computation :
       optimized_module->MakeNonfusionComputations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      EXPECT_NE(instruction->opcode(), HloOpcode::kCall);
      EXPECT_FALSE(instruction->has_frontend_attribute("inlineable"));
    }
  }
}

TEST_F(GpuCompilerTest, InlinesMultiShardShardyManualComputationOnGpu) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule InlinesMultiShardShardyManualComputationOnGpu, frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["x"=2]>}}

%xla.sdy.manual_computation_body (x: f32[2]) -> f32[2] {
  %x = f32[2] parameter(0)
  ROOT %mul = f32[2] multiply(%x, %x)
}

ENTRY %main (a: f32[4]) -> f32[4] {
  %a = f32[4] parameter(0), frontend_attributes={xla.sdy.sharding="#sdy.sharding<@mesh, [{\"x\"}]>"}
  %global_to_local = f32[2] custom-call(%a), custom_call_target="xla.sdy.GlobalToLocalShape", custom_call_has_side_effect=true, frontend_attributes={xla.sdy.in_shardings="#sdy.sharding_per_value<[<@mesh, [{\"x\"}]>]>", xla.sdy.manual_axes="#sdy<manual_axes{\"x\"}>"}
  %call = f32[2] call(%global_to_local), to_apply=%xla.sdy.manual_computation_body, frontend_attributes={inlineable="xla_late"}
  ROOT %local_to_global = f32[4] custom-call(%call), custom_call_target="xla.sdy.LocalToGlobalShape", custom_call_has_side_effect=true, frontend_attributes={xla.sdy.manual_axes="#sdy<manual_axes{\"x\"}>", xla.sdy.out_shardings="#sdy.sharding_per_value<[<@mesh, [{\"x\"}]>]>"}
}
  )hlo";

  HloModuleConfig config = GetModuleConfigForTest();
  config.set_use_spmd_partitioning(true);
  config.set_use_shardy_partitioner(true);
  config.set_num_partitions(2);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloText, config));

  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology =
      GpuTopology(/*platform_version=*/"", /*num_partitions=*/2,
                  /*num_hosts_per_partition=*/1, /*num_devices_per_host=*/1,
                  gpu_target_config());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      compiler()->RunHloPasses(std::move(module), /*executor=*/nullptr,
                               compile_options));

  for (const HloComputation* computation :
       optimized_module->MakeNonfusionComputations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      EXPECT_NE(instruction->opcode(), HloOpcode::kCall);
      EXPECT_FALSE(instruction->has_frontend_attribute("inlineable"));
    }
  }
}

namespace {

std::string FingerprintProto(const tsl::protobuf::MessageLite& proto) {
  return absl::StrCat(tsl::DeterministicProtoHash64(proto));
}

class RecordingSymbolUploader : public SymbolUploader {
 public:
  std::optional<std::string> MaybeUploadUnoptimizedHloModule(
      HloModule* module,
      const se::GpuTargetConfigProto& gpu_target_config) override {
    std::string fingerprint = FingerprintProto(module->ToProto());
    unoptimized_fingerprints_.push_back(fingerprint);
    return fingerprint;
  }

  std::optional<std::string> MaybeUploadOptimizedHloModule(
      const HloProto& hlo_proto) override {
    std::string fingerprint = FingerprintProto(hlo_proto);
    optimized_protos_.push_back(hlo_proto);
    optimized_fingerprints_.push_back(fingerprint);
    return fingerprint;
  }

  void MaybeUploadSymbolMapping(
      absl::string_view unoptimized_fingerprint,
      absl::string_view optimized_fingerprint) override {
    symbol_mappings_.emplace_back(unoptimized_fingerprint,
                                  optimized_fingerprint);
  }

  void WaitForUploads() override {}

  const std::vector<std::string>& unoptimized_fingerprints() const {
    return unoptimized_fingerprints_;
  }
  const std::vector<HloProto>& optimized_protos() const {
    return optimized_protos_;
  }
  const std::vector<std::string>& optimized_fingerprints() const {
    return optimized_fingerprints_;
  }
  const std::vector<std::pair<std::string, std::string>>& symbol_mappings()
      const {
    return symbol_mappings_;
  }

 private:
  std::vector<std::string> unoptimized_fingerprints_;
  std::vector<HloProto> optimized_protos_;
  std::vector<std::string> optimized_fingerprints_;
  std::vector<std::pair<std::string, std::string>> symbol_mappings_;
};

class ScopedSymbolUploader {
 public:
  explicit ScopedSymbolUploader(std::unique_ptr<SymbolUploader> uploader)
      : previous_(
            GetGlobalSymbolUploaderRegistry().Register(std::move(uploader))) {}

  ~ScopedSymbolUploader() {
    GetGlobalSymbolUploaderRegistry().Register(std::move(previous_));
  }

 private:
  std::unique_ptr<SymbolUploader> previous_;
};

TEST_F(GpuCompilerTest,
       UploadsOptimizedHloWithBufferAssignmentAfterRunBackend) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule test

ENTRY main {
  p = f32[10]{0} parameter(0)
  ROOT neg = f32[10]{0} negate(p)
}
)hlo";

  auto uploader = std::make_unique<RecordingSymbolUploader>();
  const RecordingSymbolUploader* uploader_ptr = uploader.get();
  ScopedSymbolUploader scoped_uploader(std::move(uploader));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology =
      GetSingleDeviceGpuTopology(/*platform_version=*/"", gpu_target_config());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      compiler()->RunHloPasses(std::move(module), /*executor=*/nullptr,
                               compile_options));
  ASSERT_THAT(uploader_ptr->unoptimized_fingerprints(), SizeIs(1));
  EXPECT_EQ(optimized_module->unoptimized_fingerprint(),
            uploader_ptr->unoptimized_fingerprints()[0]);
  EXPECT_THAT(uploader_ptr->optimized_protos(), IsEmpty());
  EXPECT_THAT(uploader_ptr->optimized_fingerprints(), IsEmpty());
  EXPECT_THAT(uploader_ptr->symbol_mappings(), IsEmpty());
  const std::string post_hlo_passes_fingerprint =
      FingerprintProto(MakeHloProto(*optimized_module));

  std::unique_ptr<HloModule> cloned_module = optimized_module->Clone();
  EXPECT_EQ(cloned_module->unoptimized_fingerprint(),
            uploader_ptr->unoptimized_fingerprints()[0]);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      compiler()->RunBackend(std::move(cloned_module), /*executor=*/nullptr,
                             compile_options));
  ASSERT_THAT(uploader_ptr->optimized_protos(), SizeIs(1));
  ASSERT_THAT(uploader_ptr->optimized_fingerprints(), SizeIs(1));
  EXPECT_TRUE(uploader_ptr->optimized_protos()[0].hlo_module().has_schedule());

  const auto* gpu_executable =
      absl::down_cast<const GpuExecutable*>(executable.get());
  EXPECT_THAT(uploader_ptr->optimized_protos()[0].buffer_assignment(),
              EqualsProto(*gpu_executable->buffer_assignment_proto()));
  EXPECT_NE(uploader_ptr->optimized_fingerprints()[0],
            post_hlo_passes_fingerprint);
  EXPECT_THAT(uploader_ptr->symbol_mappings(),
              ElementsAre(Pair(uploader_ptr->unoptimized_fingerprints()[0],
                               uploader_ptr->optimized_fingerprints()[0])));

  XlaDebugInfoManager::Get()->StartTracing();
  std::vector<std::unique_ptr<HloProto>> traced_hlo_protos;
  XlaDebugInfoManager::Get()->StopTracing(&traced_hlo_protos);
  std::vector<std::string> profiled_fingerprints;
  for (const std::unique_ptr<HloProto>& traced_hlo_proto : traced_hlo_protos) {
    profiled_fingerprints.push_back(FingerprintProto(*traced_hlo_proto));
  }
  EXPECT_THAT(profiled_fingerprints,
              Contains(uploader_ptr->optimized_fingerprints()[0]));
}

void GpuCompilerTest::ExpectTempBufferColor(const HloModuleConfig& config,
                                            int num_devices_per_host,
                                            int64_t expected_color) {
  constexpr absl::string_view kHloText = R"hlo(
HloModule m

ENTRY main {
  a = f32[256,64]{1,0} parameter(0)
  b = f32[64,256]{1,0} parameter(1)
  temp = f32[256,256]{1,0} dot(a, b),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT out = f32[256,64]{1,0} dot(temp, a),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloText, config));

  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology = GpuTopology(
      /*platform_version=*/"", /*num_partitions=*/1,
      /*num_hosts_per_partition=*/1,
      /*num_devices_per_host=*/num_devices_per_host, gpu_target_config());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      compiler()->RunHloPasses(std::move(module), /*executor=*/nullptr,
                               compile_options));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      compiler()->RunBackend(std::move(optimized_module), /*executor=*/nullptr,
                             compile_options));

  const auto* gpu_executable =
      absl::down_cast<const GpuExecutable*>(executable.get());
  std::vector<int64_t> temp_colors;
  for (const BufferAllocation* allocation : gpu_executable->GetAllocations()) {
    if (allocation->IsPreallocatedTempBuffer()) {
      temp_colors.push_back(allocation->color());
    }
  }
  EXPECT_THAT(temp_colors, Not(IsEmpty()));
  EXPECT_THAT(temp_colors, Each(expected_color));
}

TEST_F(GpuCompilerTest,
       MultiDeviceTopologyAllocatesTempBufferInCollectiveMemorySpace) {
  HloModuleConfig config = GetModuleConfigForTest(/*replica_count=*/2);
  config.mutable_debug_options().set_xla_gpu_temp_buffer_use_collective_color(
      true);
  ExpectTempBufferColor(config, /*num_devices_per_host=*/2,
                        Layout::kCollectiveMemorySpace);
}

TEST_F(GpuCompilerTest,
       SingleDeviceTopologyAllocatesTempBufferInDefaultMemorySpace) {
  HloModuleConfig config = GetModuleConfigForTest(/*replica_count=*/1);
  config.mutable_debug_options().set_xla_gpu_temp_buffer_use_collective_color(
      true);
  ExpectTempBufferColor(config, /*num_devices_per_host=*/1,
                        Layout::kDefaultMemorySpace);
}

TEST_F(GpuCompilerTest,
       PartiallyShardedModuleAllocatesTempBufferInDefaultMemorySpace) {
  // The module uses 2 of the 4 devices in the topology, so it is not fully
  // sharded and its temp buffer must stay in the default memory space.
  HloModuleConfig config = GetModuleConfigForTest(/*replica_count=*/2);
  config.mutable_debug_options().set_xla_gpu_temp_buffer_use_collective_color(
      true);
  ExpectTempBufferColor(config, /*num_devices_per_host=*/4,
                        Layout::kDefaultMemorySpace);
}

TEST_F(GpuCompilerTest,
       DisabledSpatialPartitioningAllocatesTempBufferInDefaultMemorySpace) {
  HloModuleConfig config = GetModuleConfigForTest(/*replica_count=*/2);
  DebugOptions& debug_options = config.mutable_debug_options();
  debug_options.set_xla_gpu_temp_buffer_use_collective_color(true);
  debug_options.set_xla_gpu_enable_allocator_spatial_partitioning(false);
  ExpectTempBufferColor(config, /*num_devices_per_host=*/2,
                        Layout::kDefaultMemorySpace);
}

TEST_F(
    GpuCompilerTest,
    NonAlwaysUpdateCommandBufferModeAllocatesTempBufferInDefaultMemorySpace) {
  for (DebugOptions::CommandBufferUpdateMode update_mode :
       {DebugOptions::SKIP_TEMP, DebugOptions::SKIP_PROFILED}) {
    SCOPED_TRACE(DebugOptions::CommandBufferUpdateMode_Name(update_mode));
    HloModuleConfig config = GetModuleConfigForTest(/*replica_count=*/2);
    DebugOptions& debug_options = config.mutable_debug_options();
    debug_options.set_xla_gpu_temp_buffer_use_collective_color(true);
    debug_options.set_xla_gpu_command_buffer_update_mode(update_mode);
    ExpectTempBufferColor(config, /*num_devices_per_host=*/2,
                          Layout::kDefaultMemorySpace);
  }
}

TEST_F(GpuCompilerTest,
       DisabledPreallocationAllocatesTempBufferInDefaultMemorySpace) {
  for (const char* preallocate : {"false", "False", "0"}) {
    SCOPED_TRACE(preallocate);
    ASSERT_EQ(tsl::setenv("XLA_PYTHON_CLIENT_PREALLOCATE", preallocate,
                          /*overwrite=*/1),
              0);
    absl::Cleanup unset_env = [] {
      tsl::unsetenv("XLA_PYTHON_CLIENT_PREALLOCATE");
    };
    HloModuleConfig config = GetModuleConfigForTest(/*replica_count=*/2);
    config.mutable_debug_options().set_xla_gpu_temp_buffer_use_collective_color(
        true);
    ExpectTempBufferColor(config, /*num_devices_per_host=*/2,
                          Layout::kDefaultMemorySpace);
  }
}

TEST_F(GpuCompilerTest,
       EnabledPreallocationAllocatesTempBufferInCollectiveMemorySpace) {
  ASSERT_EQ(tsl::setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "true",
                        /*overwrite=*/1),
            0);
  absl::Cleanup unset_env = [] {
    tsl::unsetenv("XLA_PYTHON_CLIENT_PREALLOCATE");
  };
  HloModuleConfig config = GetModuleConfigForTest(/*replica_count=*/2);
  config.mutable_debug_options().set_xla_gpu_temp_buffer_use_collective_color(
      true);
  ExpectTempBufferColor(config, /*num_devices_per_host=*/2,
                        Layout::kCollectiveMemorySpace);
}

constexpr absl::string_view kStreamAnnotatedDusLoopHlo = R"(
HloModule m

cond {
  p = (s32[], s32[8,4]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  n = s32[] constant(8)
  ROOT lt = pred[] compare(i, n), direction=LT
}

body {
  p = (s32[], s32[8,4]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  out = s32[8,4] get-tuple-element(p), index=1
  row = s32[1,4] broadcast(i), dimensions={}
  zero = s32[] constant(0)
  dus = s32[8,4] dynamic-update-slice(out, row, i, zero)
  one = s32[] constant(1)
  next = s32[] add(i, one)
  ROOT r = (s32[], s32[8,4]) tuple(next, dus)
}

f {
  zero = s32[] constant(0)
  init_out = s32[8,4] broadcast(zero), dimensions={}
  init = (s32[], s32[8,4]) tuple(zero, init_out)
  loop = (s32[], s32[8,4]) while(init), condition=cond, body=body
  ROOT res = s32[8,4] get-tuple-element(loop), index=1
}

ENTRY main {
  ROOT call = s32[8,4] call(), to_apply=f,
    frontend_attributes={_xla_stream_annotation="1",inlineable="false"}
}
)";

TEST_F(GpuCompilerTest,
       CopyInsertionOrdersLoopCounterUpdateInParallelExecutionThread) {
  ASSERT_OK_AND_ASSIGN(
      auto module_and_executable,
      GetOptimizedModuleForExecutable(kStreamAnnotatedDusLoopHlo,
                                      GetModuleConfigForTest()));
  const HloComputation* body =
      module_and_executable.first->GetComputationWithName("body");
  ASSERT_NE(body, nullptr);
  EXPECT_EQ(body->execution_thread(), HloInstruction::kParallelExecutionThread);

  // The counter increment (tuple operand 0) updates its buffer in place, so it
  // must be ordered after the dynamic-update-slice that reads the old value.
  const HloInstruction* root = body->root_instruction();
  EXPECT_THAT(root->operand(0)->control_predecessors(),
              Contains(root->operand(1)))
      << body->ToString();
}

TEST_F(GpuCompilerTest, StreamAnnotatedLoopWithDynamicUpdateSliceIsCorrect) {
  EXPECT_TRUE(RunAndCompare(kStreamAnnotatedDusLoopHlo, ErrorSpec{0, 0}));
}

TEST_F(GpuCompilerTest, PostSchedulerTransformRejectsLayoutMismatch) {
  class BreakLayoutTransform : public HloXlaTransform {
   public:
    BreakLayoutTransform() : HloXlaTransform("break_layout") {}
    absl::StatusOr<bool> Transform(HloModule* module) override {
      for (HloComputation* comp : module->computations()) {
        for (HloInstruction* inst : comp->instructions()) {
          if (inst->opcode() == HloOpcode::kAdd) {
            *inst->mutable_shape()->mutable_layout() = Layout({0, 1});
            return true;
          }
        }
      }
      return false;
    }
  };

  constexpr absl::string_view kHloText = R"(
HloModule m
ENTRY main {
  p0 = f32[4,8]{1,0} parameter(0)
  p1 = f32[4,8]{1,0} parameter(1)
  ROOT add = f32[4,8]{1,0} add(p0, p1)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  RegisterHloXlaTransform(HloXlaTransform::PipelineStage::kPostScheduler,
                          std::make_shared<BreakLayoutTransform>());
  absl::Cleanup cleanup = [] { ClearHloXlaTransforms(); };

  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology =
      GetSingleDeviceGpuTopology(/*platform_version=*/"", gpu_target_config());
  EXPECT_THAT(compiler()->RunBackend(std::move(module),
                                     /*executor=*/nullptr, compile_options),
              absl_testing::StatusIs(absl::StatusCode::kInternal,
                                     HasSubstr("Fused computation shape")));
}

TEST_F(GpuCompilerTest, RunBackendConsolidatesSymmetricMemoryOptions) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule test, replica_count=2, is_scheduled=true

    ENTRY main {
      p = u32[2]{0} parameter(0)
      ROOT permute = u32[2]{0} collective-permute(p), source_target_pairs={{0,1},{1,0}}
    }
  )hlo";
  HloModuleConfig config = GetModuleConfigForTest(/*replica_count=*/2);
  config.mutable_debug_options().set_xla_gpu_collective_permute_mode(
      DebugOptions::COLLECTIVES_SYMMETRIC_MEMORY);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo, config));

  Compiler::CompileOptions compile_options;
  compile_options.gpu_topology =
      GetSingleDeviceGpuTopology(/*platform_version=*/"", gpu_target_config());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      compiler()->RunBackend(std::move(module), /*executor=*/nullptr,
                             compile_options));
  auto* gpu_exec = absl::down_cast<GpuExecutable*>(executable.get());
  ASSERT_NE(gpu_exec, nullptr);
  ASSERT_OK_AND_ASSIGN(GpuExecutableProto proto, gpu_exec->ToProto());
  const CollectivePermuteThunkProto* permute_thunk = nullptr;
  for (const ThunkProto& thunk : proto.thunks()) {
    if (thunk.has_collective_permute_thunk()) {
      permute_thunk = &thunk.collective_permute_thunk();
      break;
    }
    if (thunk.has_async_start_thunk()) {
      for (const ThunkProto& nested :
           thunk.async_start_thunk().thunks().thunks()) {
        if (nested.has_collective_permute_thunk()) {
          permute_thunk = &nested.collective_permute_thunk();
          break;
        }
      }
    }
  }
  ASSERT_NE(permute_thunk, nullptr) << proto.ShortDebugString();
  EXPECT_EQ(permute_thunk->collectives_mode(),
            DebugOptions::COLLECTIVES_PRIVATE_MEMORY);
  EXPECT_TRUE(permute_thunk->collective_config().use_symmetric_buffer());
}

std::string ExtractFirstKernelName(const GpuExecutable& gpu_exec) {
  std::string name;
  for (const auto& thunk : gpu_exec.thunk_executor().thunks()) {
    thunk->Walk([&](const Thunk* nested) {
      if (!name.empty()) {
        return;
      }
      if (nested->kind() == Thunk::kCustomKernel) {
        name = std::string(static_cast<const CustomKernelThunk*>(nested)
                               ->custom_kernel_name());
      } else if (nested->kind() == Thunk::kKernel) {
        name = static_cast<const KernelThunk*>(nested)->kernel_name();
      }
    });
    if (!name.empty()) {
      break;
    }
  }
  return name;
}

class GpuKernelCacheTest : public GpuCompilerTest {
 protected:
  struct CompileArgs {
    std::optional<bool> enable_cache = std::nullopt;
    const DebugOptions* debug_options = nullptr;
    const GpuTargetConfig* target_config = nullptr;
  };

  absl::StatusOr<std::string> CompileNegate(absl::string_view op_name,
                                            CompileArgs args) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(absl::Substitute(R"(
HloModule m_$0, is_scheduled=true
fused_comp { p0 = f32[4]{0} parameter(0) ROOT neg = f32[4]{0} negate(p0) }
ENTRY main { p = f32[4]{0} parameter(0) ROOT $0 = f32[4]{0} fusion(p), kind=kLoop, calls=fused_comp }
)",
                                                                   op_name)));
    if (args.debug_options != nullptr) {
      module->mutable_config().set_debug_options(*args.debug_options);
    }
    module->mutable_config()
        .mutable_debug_options()
        .clear_xla_gpu_enable_command_buffer();
    DebugOptions debug_options = module->config().debug_options();
    const GpuTargetConfig& target = args.target_config != nullptr
                                        ? *args.target_config
                                        : gpu_target_config();
    GpuAotCompilationOptions gpu_options(compiler()->PlatformId());
    gpu_options.set_gpu_topology(GetSingleDeviceGpuTopology("", target));
    if (args.enable_cache.has_value()) {
      gpu_options.set_enable_shared_kernel_cache(*args.enable_cache);
    }
    AotCompilationOptions plain_options(compiler()->PlatformId());
    plain_options.set_gpu_topology(GetSingleDeviceGpuTopology("", target));
    const AotCompilationOptions& aot_options =
        args.enable_cache.has_value()
            ? static_cast<const AotCompilationOptions&>(gpu_options)
            : plain_options;
    ABSL_ASSIGN_OR_RETURN(
        std::vector<std::unique_ptr<CompiledModule>> aot_results,
        compiler()->CompileAheadOfTime(std::move(module), aot_options));
    if (aot_results.size() != 1) {
      return absl::InternalError("Expected 1 AOT result");
    }
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<Executable> exec,
        std::move(*aot_results[0])
            .LoadExecutable(compiler()->PlatformId(), target.device_description,
                            debug_options));
    return ExtractFirstKernelName(*absl::down_cast<GpuExecutable*>(exec.get()));
  }
};

TEST_F(GpuKernelCacheTest, ReusesKernelAcrossModulesAndRespectsDebugOptions) {
  EXPECT_THAT(CompileNegate("first_neg", {}),
              IsOkAndHolds(HasSubstr("first_neg")));
  EXPECT_THAT(CompileNegate("second_neg", {}),
              IsOkAndHolds(HasSubstr("second_neg")));

  ASSERT_OK_AND_ASSIGN(std::string cached_kernel,
                       CompileNegate("cached_neg", {.enable_cache = true}));
  EXPECT_THAT(cached_kernel, HasSubstr("cached_neg"));
  EXPECT_THAT(CompileNegate("default_gpu_opts_neg", {.enable_cache = false}),
              IsOkAndHolds(HasSubstr("default_gpu_opts_neg")));
  EXPECT_THAT(CompileNegate("reused_neg", {.enable_cache = true}),
              IsOkAndHolds(cached_kernel));

  DebugOptions unoptimized_opts = GetDebugOptionsForTest();
  unoptimized_opts.set_xla_backend_optimization_level(0);
  ASSERT_OK_AND_ASSIGN(
      std::string isolated_kernel,
      CompileNegate("isolated_neg", {.enable_cache = true,
                                     .debug_options = &unoptimized_opts}));
  EXPECT_NE(isolated_kernel, cached_kernel);

  auto make_target = [&](auto edit) {
    se::GpuTargetConfigProto proto = gpu_target_config().ToProto();
    edit(proto.mutable_gpu_device_info());
    return GpuTargetConfig::FromProto(proto);
  };
  ASSERT_OK_AND_ASSIGN(GpuTargetConfig same_arch,
                       make_target([](se::GpuDeviceInfoProto* info) {
                         info->set_pci_bus_id("0000:99:00.0");
                         info->set_numa_node(7);
                       }));
  EXPECT_THAT(CompileNegate("same_arch_neg", {.enable_cache = true,
                                              .target_config = &same_arch}),
              IsOkAndHolds(cached_kernel));

  ASSERT_OK_AND_ASSIGN(GpuTargetConfig other_arch,
                       make_target([](se::GpuDeviceInfoProto* info) {
                         info->set_core_count(info->core_count() + 1);
                       }));
  EXPECT_THAT(CompileNegate("other_arch_neg", {.enable_cache = true,
                                               .target_config = &other_arch}),
              IsOkAndHolds(HasSubstr("other_arch_neg")));
}

TEST_F(GpuKernelCacheTest, UserHooksBypassSharedCache) {
  ASSERT_OK(CompileNegate("cached_neg", {.enable_cache = true}));

  auto* llvm_compiler = absl::down_cast<LLVMCompiler*>(compiler());
  auto* gpu_compiler = absl::down_cast<GpuCompiler*>(compiler());
  auto check_hook = [&](absl::string_view name, auto install, auto remove,
                        bool require_calls) {
    SCOPED_TRACE(name);
    int calls = 0;
    absl::Cleanup cleanup = remove;
    install([&](const auto&) { ++calls; });
    EXPECT_THAT(CompileNegate(name, {.enable_cache = true}),
                IsOkAndHolds(HasSubstr(name)));
    if (require_calls) {
      EXPECT_GT(calls, 0);
    }
  };
  check_hook(
      "pre_hooked_neg",
      [&](auto fn) { llvm_compiler->SetPreOptimizationHook(fn); },
      [&] { llvm_compiler->RemovePreOptimizationHook(); }, true);
  check_hook(
      "hooked_neg",
      [&](auto fn) { llvm_compiler->SetPostOptimizationHook(fn); },
      [&] { llvm_compiler->RemovePostOptimizationHook(); }, true);
  check_hook(
      "asm_hooked_neg", [&](auto fn) { gpu_compiler->SetAsmHook(fn); },
      [&] { gpu_compiler->RemoveAsmHook(); },
      device_description().gpu_compute_capability().IsCuda());

  DebugOptions dump_opts = GetDebugOptionsForTest();
  dump_opts.set_xla_gpu_dump_llvmir(true);
  dump_opts.set_xla_dump_to(TempDir());
  EXPECT_THAT(CompileNegate("dump_first_neg", {.enable_cache = true,
                                               .debug_options = &dump_opts}),
              IsOkAndHolds(HasSubstr("dump_first_neg")));
  EXPECT_THAT(CompileNegate("dump_second_neg", {.enable_cache = true,
                                                .debug_options = &dump_opts}),
              IsOkAndHolds(HasSubstr("dump_second_neg")));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
