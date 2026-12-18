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

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "llvm/IR/Argument.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/CodeGen.h"
#include "xla/backends/cpu/core/cpu_options.h"
#include "xla/backends/cpu/runtime/collective_thunk.h"
#include "xla/backends/cpu/runtime/kernel_thunk.h"
#include "xla/backends/cpu/runtime/thunk.h"
#include "xla/backends/cpu/thunk_emitter/thunk_emitter.h"
#include "xla/comparison_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/cpu/cpu_compiler.h"
#include "xla/service/cpu/cpu_executable.h"
#include "xla/service/executable.h"
#include "xla/service/llvm_compiler.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"

namespace xla {
namespace cpu {
namespace {

class CpuCompilerInternalsTest : public HloHardwareIndependentTestBase {
 protected:
  // Compiles `hlo` and returns the thunks of the entry computation.
  absl::StatusOr<std::vector<const Thunk*>> CompileToThunks(
      CpuCompiler& compiler, absl::string_view hlo) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> hlo_module,
                     ParseAndReturnVerifiedModule(hlo));
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> optimized_module,
                     compiler.RunHloPasses(std::move(hlo_module),
                                           /*stream_exec=*/nullptr,
                                           /*options=*/{}));
    ABSL_ASSIGN_OR_RETURN(executable_,
                     compiler.RunBackend(std::move(optimized_module),
                                         /*stream_exec=*/nullptr,
                                         /*options=*/{}));
    auto* cpu_executable = absl::down_cast<CpuExecutable*>(executable_.get());
    std::vector<const Thunk*> thunks;
    for (const auto& thunk : cpu_executable->thunks().thunk_sequence()) {
      thunks.push_back(thunk.get());
    }
    return thunks;
  }

  std::unique_ptr<Executable> executable_;
};

TEST_F(CpuCompilerInternalsTest, DotRootedLoopFusionRoutesToMlirEmitter) {
  // Dot-rooted loop fusions must not route to the legacy LLVM loop emitter.
  static constexpr absl::string_view kDotFusionHlo = R"(
    fused_computation {
      p0 = f32[1024,256] parameter(0)
      p1 = f32[256] parameter(1)
      e = f32[1024,256] exponential(p0)
      ROOT d = f32[1024] dot(e, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }

    ENTRY main {
      a = f32[1024,256] parameter(0)
      b = f32[256] parameter(1)
      ROOT f = f32[1024] fusion(a, b), kind=kLoop, calls=fused_computation
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kDotFusionHlo));
  const auto* fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());
  EXPECT_TRUE(FusionRoutesToMlirEmitter(fusion));
}

TEST_F(CpuCompilerInternalsTest, LoopFusionRoutesToMlirEmitter) {
  static constexpr absl::string_view kLoopFusionHlo = R"(
    fused_computation {
      p0 = f32[1024] parameter(0)
      ROOT e = f32[1024] exponential(p0)
    }

    ENTRY main {
      a = f32[1024] parameter(0)
      ROOT f = f32[1024] fusion(a), kind=kLoop, calls=fused_computation
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kLoopFusionHlo));
  const auto* fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());
  EXPECT_TRUE(FusionRoutesToMlirEmitter(fusion));
}

std::optional<int64_t> GetMetadataInt(llvm::Metadata* absl_nullable value) {
  if (value == nullptr) {
    return std::nullopt;
  }
  auto* cam = llvm::dyn_cast<llvm::ConstantAsMetadata>(value);
  if (cam == nullptr) {
    return std::nullopt;
  }
  auto* c = llvm::dyn_cast<llvm::ConstantInt>(cam->getValue());
  if (c == nullptr) {
    return std::nullopt;
  }
  return c->getSExtValue();
}

std::optional<int64_t> GetXlaDylibIndex(const llvm::Module& llvm_module) {
  llvm::Metadata* md = llvm_module.getModuleFlag("xla_dylib_index");
  return GetMetadataInt(md);
}

static constexpr absl::string_view kAddExponentialOfScatterHlo = R"(
  add {
    %lhs = f32[] parameter(0)
    %rhs = f32[] parameter(1)
    ROOT %add.2 = f32[] add(%lhs, %rhs)
  }

  ENTRY main {
    %a = f32[50,64,8] parameter(0)
    %b = f32[50,64,8] parameter(1)
    %operand = f32[50,64,8] add(%a, %b)
    %indices = s32[500,1]{1,0} parameter(2)
    %updates = f32[500,1,64,8] parameter(3)
    %scatter = f32[50,64,8] scatter(%operand, %indices, %updates),
      update_window_dims={1,2,3},
      inserted_window_dims={},
      scatter_dims_to_operand_dims={0},
      index_vector_dim=1,
      to_apply=add
    ROOT %exp = f32[50,64,8] exponential(%scatter)
  }
)";

TEST_F(CpuCompilerInternalsTest, DylibWithThunks) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> hlo_module,
      ParseAndReturnVerifiedModule(kAddExponentialOfScatterHlo));

  CpuCompiler compiler;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      compiler.RunHloPasses(std::move(hlo_module), /*stream_exec=*/nullptr,
                            /*options=*/{}));

  int64_t max_seen = -1;
  auto pre_opt_hook = [&](const llvm::Module& llvm_module) {
    std::optional<int64_t> dylib_index = GetXlaDylibIndex(llvm_module);
    if (dylib_index) {
      max_seen = std::max(max_seen, *dylib_index);
    }
  };

  compiler.SetPreOptimizationHook(pre_opt_hook);
  ASSERT_OK(compiler.RunBackend(std::move(optimized_module),
                                /*stream_exec=*/nullptr,
                                /*options=*/{}));
  compiler.RemovePreOptimizationHook();

  EXPECT_GT(max_seen, 1) << "max dylib_index(" << max_seen << ") too low; "
                         << "expected to use more dylibs.";
}

TEST_F(CpuCompilerInternalsTest, JustOneDylibWithThunks) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> hlo_module,
      ParseAndReturnVerifiedModule(kAddExponentialOfScatterHlo));
  DebugOptions& debug_options =
      hlo_module->mutable_config().mutable_debug_options();
  debug_options.set_xla_cpu_parallel_codegen_split_count(1);

  CpuCompiler compiler;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      compiler.RunHloPasses(std::move(hlo_module), /*stream_exec=*/nullptr,
                            /*options=*/{}));

  int64_t max_seen = -1;
  auto pre_opt_hook = [&](const llvm::Module& llvm_module) {
    std::optional<int64_t> dylib_index = GetXlaDylibIndex(llvm_module);
    if (dylib_index) {
      max_seen = std::max(max_seen, *dylib_index);
    }
  };

  compiler.SetPreOptimizationHook(pre_opt_hook);
  ASSERT_OK(compiler.RunBackend(std::move(optimized_module),
                                /*stream_exec=*/nullptr, /*options=*/{}));
  compiler.RemovePreOptimizationHook();

  EXPECT_EQ(max_seen, 0) << "max dylib_index(" << max_seen
                         << ") != 0, but only "
                         << "one dylib is allowed.";
}

TEST_F(CpuCompilerInternalsTest, ZeroParallelCodegenSplitCountReturnsError) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> hlo_module,
      ParseAndReturnVerifiedModule(kAddExponentialOfScatterHlo));
  hlo_module->mutable_config()
      .mutable_debug_options()
      .set_xla_cpu_parallel_codegen_split_count(0);

  CpuCompiler compiler;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      compiler.RunHloPasses(std::move(hlo_module), /*stream_exec=*/nullptr,
                            /*options=*/{}));
  EXPECT_THAT(
      compiler.RunBackend(std::move(optimized_module),
                          /*stream_exec=*/nullptr, /*options=*/{}),
      absl_testing::StatusIs(
          absl::StatusCode::kInternal,
          ::testing::HasSubstr("xla_cpu_parallel_codegen_split_count")));
}

TEST_F(CpuCompilerInternalsTest, IdenticalSmallWhileLoopsShareKernel) {
  static constexpr absl::string_view kHlo = R"(
    body {
      state = (s32[], f32[4]) parameter(0)
      i = s32[] get-tuple-element(state), index=0
      x = f32[4] get-tuple-element(state), index=1
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      c = f32[] constant(2)
      cb = f32[4] broadcast(c), dimensions={}
      sum = f32[4] add(x, cb)
      next_x = f32[4] multiply(sum, cb)
      ROOT next_state = (s32[], f32[4]) tuple(next_i, next_x)
    }

    cond {
      state = (s32[], f32[4]) parameter(0)
      i = s32[] get-tuple-element(state), index=0
      limit = s32[] constant(5)
      ROOT lt = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      p0 = f32[4] parameter(0)
      p1 = f32[4] parameter(1)
      zero = s32[] constant(0)
      init0 = (s32[], f32[4]) tuple(zero, p0)
      init1 = (s32[], f32[4]) tuple(zero, p1)
      while0 = (s32[], f32[4]) while(init0), condition=cond, body=body
      while1 = (s32[], f32[4]) while(init1), condition=cond, body=body
      r0 = f32[4] get-tuple-element(while0), index=1
      r1 = f32[4] get-tuple-element(while1), index=1
      ROOT r = (f32[4], f32[4]) tuple(r0, r1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));

  CpuCompiler compiler;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      compiler.RunHloPasses(std::move(hlo_module), /*stream_exec=*/nullptr,
                            /*options=*/{}));

  std::vector<std::string> kernel_suffixes;
  for (const HloComputation* computation : optimized_module->computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kCall &&
          instruction->get_frontend_attribute("xla_cpu_small_call") == "true") {
        kernel_suffixes.push_back(absl::StrCat(instruction->name(), "_kernel"));
      }
    }
  }
  ASSERT_EQ(kernel_suffixes.size(), 2) << optimized_module->ToString();

  absl::Mutex mu;
  int64_t num_kernels = 0;
  auto pre_opt_hook = [&](const llvm::Module& llvm_module) {
    absl::MutexLock lock(mu);
    for (const llvm::Function& function : llvm_module) {
      if (function.isDeclaration()) {
        continue;
      }
      for (const std::string& suffix : kernel_suffixes) {
        if (absl::EndsWith(function.getName(), suffix)) {
          ++num_kernels;
        }
      }
    }
  };

  compiler.SetPreOptimizationHook(pre_opt_hook);
  ASSERT_OK(compiler.RunBackend(std::move(optimized_module),
                                /*stream_exec=*/nullptr, /*options=*/{}));
  compiler.RemovePreOptimizationHook();

  EXPECT_EQ(num_kernels, 1);
}

// The thunks of a small loop are compiled into a single kernel. The kernels
// they launch are linked into its module and nothing else defines them.
TEST_F(CpuCompilerInternalsTest, SmallWhileLoopIsOneKernel) {
  static constexpr absl::string_view kHlo = R"(
    HloModule SmallWhileLoopIsOneKernel

    body {
      state = (s32[], f32[4]) parameter(0)
      i = s32[] get-tuple-element(state), index=0
      x = f32[4] get-tuple-element(state), index=1
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      next_x = f32[4] exponential(x)
      ROOT next_state = (s32[], f32[4]) tuple(next_i, next_x)
    }

    cond {
      state = (s32[], f32[4]) parameter(0)
      i = s32[] get-tuple-element(state), index=0
      limit = s32[] constant(5)
      ROOT lt = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      p0 = f32[4] parameter(0)
      ROOT while = (s32[], f32[4]) while((s32[], f32[4]) tuple(
          s32[] constant(0), p0)), condition=cond, body=body
    }
  )";

  absl::Mutex mu;
  // Kernel entry points (external, ptr(ptr)) and the internal ones linked in.
  std::vector<std::string> entry_points;
  int64_t num_linked_kernels = 0;
  auto pre_opt_hook = [&](const llvm::Module& llvm_module) {
    absl::MutexLock lock(mu);
    for (const llvm::Function& function : llvm_module) {
      if (function.isDeclaration() || function.arg_size() != 1 ||
          !function.getReturnType()->isPointerTy()) {
        continue;
      }
      if (function.hasInternalLinkage()) {
        ++num_linked_kernels;
      } else {
        entry_points.push_back(function.getName().str());
      }
    }
  };

  CpuCompiler compiler;
  compiler.SetPreOptimizationHook(pre_opt_hook);
  ASSERT_OK_AND_ASSIGN(std::vector<const Thunk*> thunks,
                       CompileToThunks(compiler, kHlo));
  compiler.RemovePreOptimizationHook();

  // The entry computation may copy the parameter in and the tuple out, but the
  // loop is one kernel and nothing else is a while or a call.
  std::vector<std::string> kernel_names;
  for (const Thunk* thunk : thunks) {
    EXPECT_NE(thunk->kind(), Thunk::Kind::kWhile);
    EXPECT_NE(thunk->kind(), Thunk::Kind::kCall);
    if (thunk->kind() == Thunk::Kind::kKernel) {
      kernel_names.push_back(std::string(
          absl::down_cast<const KernelThunkBase*>(thunk)->kernel_name()));
    }
  }
  ASSERT_EQ(kernel_names.size(), 1);
  EXPECT_THAT(entry_points, ::testing::ElementsAre(kernel_names[0]));
  // The two body fusions. The loop has a known trip count, so its condition
  // never runs and is not linked.
  EXPECT_GE(num_linked_kernels, 2);
}

TEST_F(CpuCompilerInternalsTest, SmallWhileLoopBodyIsNoalias) {
  static constexpr absl::string_view kHlo = R"(
    HloModule SmallWhileLoopBodyIsNoalias

    body {
      state = (s32[], f32[4]) parameter(0)
      i = s32[] get-tuple-element(state), index=0
      x = f32[4] get-tuple-element(state), index=1
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      next_x = f32[4] exponential(x)
      ROOT next_state = (s32[], f32[4]) tuple(next_i, next_x)
    }

    cond {
      state = (s32[], f32[4]) parameter(0)
      i = s32[] get-tuple-element(state), index=0
      limit = s32[] constant(5)
      ROOT lt = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      p0 = f32[4] parameter(0)
      ROOT while = (s32[], f32[4]) while((s32[], f32[4]) tuple(
          s32[] constant(0), p0)), condition=cond, body=body
    }
  )";

  absl::Mutex mu;
  int64_t body_functions = 0;
  auto pre_opt_hook = [&](const llvm::Module& llvm_module) {
    absl::MutexLock lock(mu);
    for (const llvm::Function& function : llvm_module) {
      if (!function.isDeclaration() &&
          absl::EndsWith(function.getName(), "_kernel_body")) {
        ++body_functions;
        EXPECT_GT(function.arg_size(), 0);
        for (const llvm::Argument& arg : function.args()) {
          EXPECT_TRUE(arg.hasNoAliasAttr());
        }
      }
    }
  };

  CpuCompiler compiler;
  compiler.SetPreOptimizationHook(pre_opt_hook);
  ASSERT_OK(CompileToThunks(compiler, kHlo));
  compiler.RemovePreOptimizationHook();
  EXPECT_EQ(body_functions, 1);
}

// A sort thunk cannot run inside a small call kernel, so the call falls back to
// a call thunk and its nested kernels stay entry points.
TEST_F(CpuCompilerInternalsTest, SmallCallFallsBackToCallThunk) {
  static constexpr absl::string_view kHlo = R"(
    HloModule SmallCallFallsBackToCallThunk

    compare {
      lhs = s32[] parameter(0)
      rhs = s32[] parameter(1)
      ROOT lt = pred[] compare(lhs, rhs), direction=LT
    }

    f_negate {
      x = s32[4] parameter(0)
      ROOT n = s32[4] negate(x)
    }

    small_fn {
      x = s32[4] parameter(0)
      n = s32[4] fusion(x), kind=kLoop, calls=f_negate
      ROOT s = s32[4] sort(n), dimensions={0}, to_apply=compare
    }

    ENTRY main {
      p = s32[4] parameter(0)
      ROOT call = s32[4] call(p), to_apply=small_fn,
          frontend_attributes={xla_cpu_small_call="true"}
    }
  )";

  absl::Mutex mu;
  absl::flat_hash_set<std::string> entry_points;
  auto pre_opt_hook = [&](const llvm::Module& llvm_module) {
    absl::MutexLock lock(mu);
    for (const llvm::Function& function : llvm_module) {
      if (!function.isDeclaration() && !function.hasLocalLinkage()) {
        entry_points.insert(function.getName().str());
      }
    }
  };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));
  CpuCompiler compiler;
  compiler.SetPreOptimizationHook(pre_opt_hook);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      compiler.RunBackend(std::move(hlo_module), /*stream_exec=*/nullptr,
                          /*options=*/{}));
  compiler.RemovePreOptimizationHook();

  const ThunkSequence& thunks =
      absl::down_cast<CpuExecutable*>(executable.get())
          ->thunks()
          .thunk_sequence();
  ASSERT_EQ(thunks.size(), 1);
  EXPECT_EQ(thunks[0]->kind(), Thunk::Kind::kCall);

  std::vector<std::string> kernel_names;
  thunks.ForEach([&](const Thunk& thunk) {
    if (thunk.kind() == Thunk::Kind::kKernel) {
      kernel_names.push_back(std::string(
          absl::down_cast<const KernelThunkBase&>(thunk).kernel_name()));
    }
  });
  ASSERT_EQ(kernel_names.size(), 1);
  EXPECT_TRUE(entry_points.contains(kernel_names[0]));
}

TEST_F(CpuCompilerInternalsTest, SharedSortComparatorEmittedOnce) {
  static constexpr absl::string_view kHlo = R"(
    shared_compare {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT lt = pred[] compare(lhs, rhs), direction=LT
    }

    ENTRY main {
      p0 = f32[16] parameter(0)
      p1 = f32[16] parameter(1)
      sorted0 = f32[16] sort(p0), dimensions={0}, to_apply=shared_compare
      sorted1 = f32[16] sort(p1), dimensions={0}, to_apply=shared_compare
      ROOT r = (f32[16], f32[16]) tuple(sorted0, sorted1)
    }
  )";
  // Skip RunHloPasses: FlattenCallGraph would give each sort its own clone.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));

  absl::Mutex mu;
  int64_t num_definitions = 0;
  auto pre_opt_hook = [&](const llvm::Module& llvm_module) {
    absl::MutexLock lock(mu);
    for (const llvm::Function& function : llvm_module) {
      if (!function.isDeclaration() && function.getName() == "shared_compare") {
        ++num_definitions;
      }
    }
  };

  CpuCompiler compiler;
  compiler.SetPreOptimizationHook(pre_opt_hook);
  ASSERT_OK(compiler.RunBackend(std::move(hlo_module), /*stream_exec=*/nullptr,
                                /*options=*/{}));
  compiler.RemovePreOptimizationHook();

  EXPECT_EQ(num_definitions, 1);
}

TEST_F(CpuCompilerInternalsTest, DisablePlatformDependentMathUnified) {
  HloModuleConfig config;
  // Test default: platform dependent math should be enabled.
  EXPECT_FALSE(options::DisablePlatformDependentMath(config));

  // Test old flag: disable platform dependent math.
  config.mutable_debug_options().mutable_xla_backend_extra_options()->insert(
      {std::string(options::kDisablePlatformDependentMath), ""});
  EXPECT_TRUE(options::DisablePlatformDependentMath(config));

  // Test new flag: disable platform dependent math.
  config.mutable_debug_options().mutable_xla_backend_extra_options()->clear();
  config.mutable_debug_options().set_xla_cpu_enable_platform_dependent_math(
      false);
  EXPECT_TRUE(options::DisablePlatformDependentMath(config));

  // Test both flags: disable platform dependent math.
  config.mutable_debug_options().mutable_xla_backend_extra_options()->insert(
      {std::string(options::kDisablePlatformDependentMath), ""});
  EXPECT_TRUE(options::DisablePlatformDependentMath(config));

  // Test neither flag: platform dependent math should be enabled.
  config.mutable_debug_options().mutable_xla_backend_extra_options()->clear();
  config.mutable_debug_options().set_xla_cpu_enable_platform_dependent_math(
      true);
  EXPECT_FALSE(options::DisablePlatformDependentMath(config));
}

TEST_F(CpuCompilerInternalsTest, WeakOrderSortComparatorNotExpanded) {
  static constexpr absl::string_view kHlo = R"(
    compare {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      lhs_val = s32[] parameter(2)
      rhs_val = s32[] parameter(3)
      ROOT cmp = pred[] compare(lhs, rhs), direction=LT, order=WEAK
    }

    ENTRY main {
      keys = f32[16] parameter(0)
      vals = s32[16] parameter(1)
      ROOT sorted = (f32[16], s32[16]) sort(keys, vals), dimensions={0}, to_apply=compare
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));

  CpuCompiler compiler;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      compiler.RunHloPasses(std::move(hlo_module), /*stream_exec=*/nullptr,
                            /*options=*/{}));

  const HloInstruction* sort =
      FindInstruction(optimized_module.get(), HloOpcode::kSort);
  ASSERT_NE(sort, nullptr);
  const HloInstruction* root = sort->to_apply()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kCompare);
  EXPECT_EQ(root->comparison_order(), ComparisonOrder::kWeak);
  EXPECT_TRUE(ThunkEmitter::MatchSortDirection(Cast<HloSortInstruction>(sort))
                  .has_value());
}

TEST_F(CpuCompilerInternalsTest,
       WeakOrderSortComparatorExpandedWhenUnsupported) {
  static constexpr absl::string_view kHlo = R"(
    compare {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      lhs_v1 = s32[] parameter(2)
      rhs_v1 = s32[] parameter(3)
      lhs_v2 = s32[] parameter(4)
      rhs_v2 = s32[] parameter(5)
      ROOT cmp = pred[] compare(lhs, rhs), direction=LT, order=WEAK
    }

    ENTRY main {
      keys = f32[16] parameter(0)
      v1 = s32[16] parameter(1)
      v2 = s32[16] parameter(2)
      ROOT sorted = (f32[16], s32[16], s32[16]) sort(keys, v1, v2), dimensions={0}, to_apply=compare
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo));

  CpuCompiler compiler;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      compiler.RunHloPasses(std::move(hlo_module), /*stream_exec=*/nullptr,
                            /*options=*/{}));

  const HloInstruction* sort =
      FindInstruction(optimized_module.get(), HloOpcode::kSort);
  ASSERT_NE(sort, nullptr);
  const HloInstruction* root = sort->to_apply()->root_instruction();
  EXPECT_NE(root->opcode(), HloOpcode::kCompare);
  EXPECT_FALSE(ThunkEmitter::MatchSortDirection(Cast<HloSortInstruction>(sort))
                   .has_value());
}

TEST_F(CpuCompilerInternalsTest, CollectiveThunksUseInstructionUniqueIdAsOpId) {
  static constexpr absl::string_view kHlo = R"(
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }

    while_cond {
      state = (s32[], f32[4]) parameter(0)
      i = s32[] get-tuple-element(state), index=0
      limit = s32[] constant(2)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    while_body {
      state = (s32[], f32[4]) parameter(0)
      i = s32[] get-tuple-element(state), index=0
      x = f32[4] get-tuple-element(state), index=1
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ar = f32[4] all-reduce(x), replica_groups={{0,1}}, to_apply=add
      ROOT next_state = (s32[], f32[4]) tuple(next_i, ar)
    }

    ENTRY main {
      p0 = f32[4] parameter(0)
      zero = s32[] constant(0)
      init = (s32[], f32[4]) tuple(zero, p0)
      loop = (s32[], f32[4]) while(init), condition=while_cond, body=while_body
      loop_x = f32[4] get-tuple-element(loop), index=1
      cp = f32[4] collective-permute(loop_x), source_target_pairs={{0,1},{1,0}}
      ROOT ag = f32[8] all-gather(cp), dimensions={0}, replica_groups={{0,1}}
    }
  )";
  HloModuleConfig config = GetModuleConfigForTest(/*replica_count=*/2);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseAndReturnVerifiedModule(kHlo, config));

  CpuCompiler compiler;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      compiler.RunHloPasses(std::move(hlo_module), /*stream_exec=*/nullptr,
                            /*options=*/{}));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      compiler.RunBackend(std::move(optimized_module), /*stream_exec=*/nullptr,
                          /*options=*/{}));

  auto* cpu_executable = static_cast<CpuExecutable*>(executable.get());
  ASSERT_TRUE(cpu_executable->has_thunks());

  absl::flat_hash_map<std::string, int64_t> hlo_unique_ids;
  for (const HloComputation* computation :
       cpu_executable->module().computations()) {
    for (const HloInstruction* instr : computation->instructions()) {
      hlo_unique_ids[instr->name()] = instr->unique_id();
    }
  }

  absl::flat_hash_set<int64_t> unique_op_ids;
  cpu_executable->thunks().thunk_sequence().ForEach([&](const Thunk& thunk) {
    if (thunk.kind() == Thunk::Kind::kCollective) {
      const auto& collective_thunk = static_cast<const CollectiveThunk&>(thunk);
      int64_t op_id = collective_thunk.op_params().op_id;
      unique_op_ids.insert(op_id);
      auto it = hlo_unique_ids.find(thunk.info().op_name);
      ASSERT_NE(it, hlo_unique_ids.end())
          << "Missing HLO instruction " << thunk.info().op_name;
      EXPECT_EQ(op_id, it->second)
          << "Mismatch for collective " << thunk.info().op_name;
    }
  });

  EXPECT_EQ(unique_op_ids.size(), 3);
}

TEST_F(CpuCompilerInternalsTest, PicLevelSetOnJitModules) {
  using ::testing::Each;
  using ::testing::IsEmpty;
  using ::testing::Not;

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> hlo_module,
      ParseAndReturnVerifiedModule(kAddExponentialOfScatterHlo));
  hlo_module->mutable_config()
      .mutable_debug_options()
      .set_xla_cpu_aot_emit_shared_object(true);

  CpuCompiler compiler;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      compiler.RunHloPasses(std::move(hlo_module), /*stream_exec=*/nullptr,
                            /*options=*/{}));

  absl::Mutex mu;
  std::vector<llvm::PICLevel::Level> pic_levels;
  std::vector<bool> direct_access_external_data;
  compiler.SetPreOptimizationHook([&](const llvm::Module& llvm_module) {
    absl::MutexLock lock(mu);
    pic_levels.push_back(llvm_module.getPICLevel());
    direct_access_external_data.push_back(
        llvm_module.getDirectAccessExternalData());
  });
  ASSERT_OK(compiler.RunBackend(std::move(optimized_module),
                                /*stream_exec=*/nullptr, /*options=*/{}));
  compiler.RemovePreOptimizationHook();

  EXPECT_THAT(pic_levels, Not(IsEmpty()));
  EXPECT_THAT(pic_levels, Each(llvm::PICLevel::SmallPIC));
  EXPECT_THAT(direct_access_external_data, Each(false));
}

TEST_F(CpuCompilerInternalsTest, PicLevelPreservedOnAotLinking) {
  using ::testing::Each;
  using ::testing::IsEmpty;
  using ::testing::Not;

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> hlo_module,
      ParseAndReturnVerifiedModule(kAddExponentialOfScatterHlo));
  hlo_module->mutable_config()
      .mutable_debug_options()
      .set_xla_cpu_aot_emit_shared_object(true);

  CpuCompiler compiler;
  CpuCompiler::CompileOptions compile_options;
  compile_options.is_aot_compile = true;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> optimized_module,
      compiler.RunHloPasses(std::move(hlo_module), /*stream_exec=*/nullptr,
                            compile_options));

  absl::Mutex mu;
  std::vector<llvm::PICLevel::Level> pic_levels;
  std::vector<bool> direct_access_external_data;
  bool saw_extra_options_flag = false;
  compiler.SetPreOptimizationHook([&](const llvm::Module& llvm_module) {
    absl::MutexLock lock(mu);
    pic_levels.push_back(llvm_module.getPICLevel());
    direct_access_external_data.push_back(
        llvm_module.getDirectAccessExternalData());
    if (llvm_module.getModuleFlag("xla_backend_extra_options") != nullptr) {
      saw_extra_options_flag = true;
    }
  });
  ASSERT_OK(compiler.RunBackend(std::move(optimized_module),
                                /*stream_exec=*/nullptr, compile_options));
  compiler.RemovePreOptimizationHook();

  EXPECT_TRUE(saw_extra_options_flag);
  EXPECT_THAT(pic_levels, Not(IsEmpty()));
  EXPECT_THAT(pic_levels, Each(llvm::PICLevel::SmallPIC));
  EXPECT_THAT(direct_access_external_data, Each(false));
}

}  // namespace
}  // namespace cpu
}  // namespace xla
