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

#include <memory>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/runtime/custom_kernel_thunk.h"
#include "xla/backends/gpu/runtime/gpu_executable.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/tests/gpu_pjrt_codegen_test.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/dump.h"
#include "xla/service/executable.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/tsl/platform/env.h"
#include "xla/xla.pb.h"
#include "tsl/platform/path.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::StartsWith;

constexpr absl::string_view kAddF32 = R"(
fused_computation {
  p0 = f32[8,16] parameter(0)
  p1 = f32[8,16] parameter(1)
  ROOT add = f32[8,16] add(p0, p1)
}

ENTRY main {
  p0 = f32[8,16] parameter(0)
  p1 = f32[8,16] parameter(1)
  ROOT fusion = f32[8,16] fusion(p0, p1), kind=kCustom, calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__tensorir","tensor_ir_fusion_config":{}}}
})";

constexpr absl::string_view kTwoOutputsF32 = R"(
fused_computation {
  p0 = f32[8,16] parameter(0)
  p1 = f32[8,16] parameter(1)
  add = f32[8,16] add(p0, p1)
  mul = f32[8,16] multiply(p0, p1)
  ROOT tuple = (f32[8,16], f32[8,16]) tuple(add, mul)
}

ENTRY main {
  p0 = f32[8,16] parameter(0)
  p1 = f32[8,16] parameter(1)
  ROOT fusion = (f32[8,16], f32[8,16]) fusion(p0, p1), kind=kCustom, calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__tensorir","tensor_ir_fusion_config":{}}}
})";

// Checks the shape of what the TensorIR emitter hands to the runtime. Unlike
// the numerics tests next door these only compile and never launch, so they
// need a GPU to be visible but not one whose driver can load the kernel.
class TensorIrThunkTest : public GpuPjRtCodegenTest {
 protected:
  // Compiles without the HLO optimization passes, which would otherwise
  // rewrite the hand-written fusion and route it to a different emitter.
  absl::StatusOr<std::unique_ptr<Executable>> Compile(
      absl::string_view hlo_text) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAndReturnVerifiedModule(hlo_text));
    return CompileToExecutable(std::move(module),
                               /*run_optimization_passes=*/false);
  }

  // Compiles `hlo_text` and returns its only thunk.
  absl::StatusOr<const Thunk*> CompileToSingleThunk(
      absl::string_view hlo_text, std::unique_ptr<Executable>* executable) {
    ABSL_ASSIGN_OR_RETURN(*executable, Compile(hlo_text));
    auto* gpu_executable = absl::down_cast<GpuExecutable*>(executable->get());
    const ThunkSequence& thunks = gpu_executable->thunk_executor().thunks();
    if (thunks.size() != 1) {
      return absl::InternalError(
          absl::StrCat("expected exactly one thunk, got ", thunks.size()));
    }
    return thunks.front().get();
  }

  absl::StatusOr<const CustomKernelThunk*> CompileToSingleCustomKernelThunk(
      absl::string_view hlo_text, std::unique_ptr<Executable>* executable) {
    ABSL_ASSIGN_OR_RETURN(const Thunk* thunk,
                     CompileToSingleThunk(hlo_text, executable));
    const auto* custom_kernel_thunk =
        dynamic_cast<const CustomKernelThunk*>(thunk);
    if (custom_kernel_thunk == nullptr) {
      return absl::InternalError(
          absl::StrCat("expected a CustomKernelThunk, got ",
                       Thunk::KindToString(thunk->kind())));
    }
    return custom_kernel_thunk;
  }
};

TEST_F(TensorIrThunkTest, EmitsACustomKernelThunk) {
  std::unique_ptr<Executable> executable;
  ASSERT_OK_AND_ASSIGN(const CustomKernelThunk* thunk,
                       CompileToSingleCustomKernelThunk(kAddF32, &executable));
  EXPECT_EQ(thunk->kind(), Thunk::Kind::kCustomKernel);
}

// CudaTile's launch ABI: the grid comes from the compiler's tiling, every
// block is a single thread, and nothing uses shared memory.
TEST_F(TensorIrThunkTest, UsesTheCudaTileLaunchAbi) {
  std::unique_ptr<Executable> executable;
  ASSERT_OK_AND_ASSIGN(const CustomKernelThunk* thunk,
                       CompileToSingleCustomKernelThunk(kAddF32, &executable));

  LaunchDimensions launch = thunk->launch_dimensions();
  EXPECT_EQ(launch.thread_counts_per_block().x, 1);
  EXPECT_EQ(launch.thread_counts_per_block().y, 1);
  EXPECT_EQ(launch.thread_counts_per_block().z, 1);
  EXPECT_GE(launch.block_counts().x, 1);
  EXPECT_EQ(thunk->shmem_bytes(), 0);
}

// The kernel takes one device pointer per buffer: the two inputs, then the
// output.
TEST_F(TensorIrThunkTest, PassesInputsThenOutput) {
  std::unique_ptr<Executable> executable;
  ASSERT_OK_AND_ASSIGN(const CustomKernelThunk* thunk,
                       CompileToSingleCustomKernelThunk(kAddF32, &executable));

  EXPECT_EQ(thunk->arguments().size(), 3);
  EXPECT_THAT(thunk->written(), ElementsAre(false, false, true));
}

// A fusion with several outputs gets one pointer per output after the inputs.
TEST_F(TensorIrThunkTest, PassesInputsThenAllOutputs) {
  std::unique_ptr<Executable> executable;
  ASSERT_OK_AND_ASSIGN(
      const CustomKernelThunk* thunk,
      CompileToSingleCustomKernelThunk(kTwoOutputsF32, &executable));

  EXPECT_EQ(thunk->arguments().size(), 4);
  EXPECT_THAT(thunk->written(), ElementsAre(false, false, true, true));
}

// The reason for using `CustomKernelThunk` rather than a bespoke thunk: the
// kernel, its device code and its launch dimensions all round-trip through a
// proto, which ahead-of-time compilation requires. A bespoke thunk would have
// to reimplement all of this.
TEST_F(TensorIrThunkTest, RoundTripsThroughAProto) {
  std::unique_ptr<Executable> executable;
  ASSERT_OK_AND_ASSIGN(const CustomKernelThunk* thunk,
                       CompileToSingleCustomKernelThunk(kAddF32, &executable));

  ASSERT_OK_AND_ASSIGN(ThunkProto proto, thunk->ToProto());
  ASSERT_TRUE(proto.has_custom_kernel_thunk());

  auto* gpu_executable = absl::down_cast<GpuExecutable*>(executable.get());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CustomKernelThunk> restored,
                       CustomKernelThunk::FromProto(
                           thunk->thunk_info(), proto.custom_kernel_thunk(),
                           gpu_executable->allocations(),
                           /*devices_in_process=*/1));

  EXPECT_EQ(restored->custom_kernel_name(), thunk->custom_kernel_name());
  EXPECT_EQ(restored->launch_dimensions(), thunk->launch_dimensions());
  EXPECT_EQ(restored->shmem_bytes(), thunk->shmem_bytes());
  EXPECT_EQ(restored->arguments().size(), thunk->arguments().size());
  EXPECT_EQ(restored->written(), thunk->written());
}

// Using `CustomKernelThunk` also makes the kernel eligible for command
// buffers. The bespoke thunk it replaced was not: the conversion pass only
// knows the thunk kinds it enumerates.
class TensorIrCommandBufferTest : public TensorIrThunkTest {
 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = TensorIrThunkTest::GetDebugOptionsForTest();
    debug_options.clear_xla_gpu_enable_command_buffer();
    debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
    // Otherwise a single-kernel graph is below the size threshold.
    debug_options.set_xla_gpu_graph_min_graph_size(1);
    return debug_options;
  }
};

TEST_F(TensorIrCommandBufferTest, RecordsIntoACommandBuffer) {
  std::unique_ptr<Executable> executable;
  ASSERT_OK_AND_ASSIGN(const Thunk* thunk,
                       CompileToSingleThunk(kAddF32, &executable));
  EXPECT_EQ(thunk->kind(), Thunk::Kind::kCommandBuffer);
}

TEST_F(TensorIrThunkTest, DumpsFusionHloIrAndBytecode) {
  std::string dump_dir = ::testing::TempDir();

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kAddF32));
  DebugOptions& debug_options =
      module->mutable_config().mutable_debug_options();
  debug_options.set_xla_dump_to(dump_dir);
  debug_options.set_xla_dump_emitter_re("tensor-ir-fusion");

  auto read_dump =
      [&, id = module->unique_id(), name = module->name()](
          absl::string_view suffix) -> absl::StatusOr<std::string> {
    std::string contents;
    ABSL_RETURN_IF_ERROR(tsl::ReadFileToString(
        tsl::Env::Default(),
        tsl::io::JoinPath(dump_dir, FilenameFor(id, name, "", suffix)),
        &contents));
    return contents;
  };

  ASSERT_THAT(CompileToExecutable(std::move(module),
                                  /*run_optimization_passes=*/false),
              IsOk());

  EXPECT_THAT(read_dump("fusion.hlo"),
              IsOkAndHolds(HasSubstr("fused_computation")));
  EXPECT_THAT(
      read_dump("fusion.tensor_ir.mlir"),
      IsOkAndHolds(AllOf(StartsWith("// kernel-target=sm_"),
                         HasSubstr("nv_tensor_ir.graph @fused_computation"))));
  EXPECT_THAT(read_dump("fusion.cuda_tile.mlir"),
              IsOkAndHolds(AllOf(
                  StartsWith("// cuda-tile-translate --mlir-to-cudatilebc "),
                  HasSubstr("\n// tileiras --gpu-name=sm_"),
                  HasSubstr("cuda_tile.module"))));
  constexpr absl::string_view kTileIrBytecodeMagic("\x7fTileIR\0", 8);
  EXPECT_THAT(read_dump("fusion.tilebc"),
              IsOkAndHolds(StartsWith(kTileIrBytecodeMagic)));
}

TEST_F(TensorIrThunkTest, IncludesMlirDiagnosticsOnCompileFailure) {
  constexpr absl::string_view kInvalidTileHlo = R"(
fused_computation {
  p0 = f32[8,16] parameter(0)
  p1 = f32[8,16] parameter(1)
  ROOT add = f32[8,16] add(p0, p1)
}

ENTRY main {
  p0 = f32[8,16] parameter(0)
  p1 = f32[8,16] parameter(1)
  ROOT fusion = f32[8,16] fusion(p0, p1), kind=kCustom, calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__tensorir","tensor_ir_fusion_config":{"tile_size":[4,4,4]}}}
})";
  EXPECT_THAT(
      Compile(kInvalidTileHlo),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("TensorIrFusion: failed to compile fusion"),
                     HasSubstr("rank mismatch"))));
}

TEST_F(TensorIrThunkTest, CompilesMultipleFusionsInParallel) {
  constexpr absl::string_view kThreeFusionsHlo = R"(
HloModule test, is_scheduled=true

fused_add_0 {
  p0 = f32[8,16] parameter(0)
  p1 = f32[8,16] parameter(1)
  ROOT out = f32[8,16] add(p0, p1)
}

fused_add_1 {
  p0 = f32[8,16] parameter(0)
  p1 = f32[8,16] parameter(1)
  ROOT out = f32[8,16] add(p0, p1)
}

fused_mul {
  p0 = f32[8,16] parameter(0)
  p1 = f32[8,16] parameter(1)
  ROOT out = f32[8,16] multiply(p0, p1)
}

ENTRY main {
  p0 = f32[8,16] parameter(0)
  p1 = f32[8,16] parameter(1)
  f0 = f32[8,16] fusion(p0, p1), kind=kCustom, calls=fused_add_0,
    backend_config={"fusion_backend_config":{"kind":"__tensorir","tensor_ir_fusion_config":{}}}
  f1 = f32[8,16] fusion(p0, p1), kind=kCustom, calls=fused_add_1,
    backend_config={"fusion_backend_config":{"kind":"__tensorir","tensor_ir_fusion_config":{}}}
  f2 = f32[8,16] fusion(p0, p1), kind=kCustom, calls=fused_mul,
    backend_config={"fusion_backend_config":{"kind":"__tensorir","tensor_ir_fusion_config":{}}}
  ROOT out = (f32[8,16], f32[8,16], f32[8,16]) tuple(f0, f1, f2)
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kThreeFusionsHlo));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_force_compilation_parallelism(2);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                       CompileToExecutable(std::move(module),
                                           /*run_optimization_passes=*/false));
  auto* gpu_executable = absl::down_cast<GpuExecutable*>(executable.get());
  const ThunkSequence& thunks = gpu_executable->thunk_executor().thunks();
  ASSERT_EQ(thunks.size(), 3);
  const auto* custom0 = dynamic_cast<const CustomKernelThunk*>(thunks[0].get());
  const auto* custom1 = dynamic_cast<const CustomKernelThunk*>(thunks[1].get());
  const auto* custom2 = dynamic_cast<const CustomKernelThunk*>(thunks[2].get());
  ASSERT_NE(custom0, nullptr);
  ASSERT_NE(custom1, nullptr);
  ASSERT_NE(custom2, nullptr);
  EXPECT_EQ(custom0->arguments().size(), 3);
  EXPECT_EQ(custom1->arguments().size(), 3);
  EXPECT_EQ(custom2->arguments().size(), 3);
  EXPECT_EQ(custom0->custom_kernel_name(), "fused_add_0");
  // `fused_add_1` is identical to `fused_add_0` and reuses its kernel.
  EXPECT_EQ(custom1->custom_kernel_name(), "fused_add_0");
  EXPECT_EQ(custom2->custom_kernel_name(), "fused_mul");
}

}  // namespace
}  // namespace xla::gpu
