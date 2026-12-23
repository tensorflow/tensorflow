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

#include "xla/backends/cpu/codegen/ir_compiler.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/call_once.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/backends/cpu/codegen/kernel_api_ir_builder.h"
#include "xla/backends/cpu/codegen/object_buffer_identifier.h"
#include "xla/backends/cpu/core/cpu_options.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/codegen/intrinsic/cpp/cpp_gen_intrinsics.h"
#include "xla/debug_options_flags.h"
#include "xla/service/cpu/test_target_triple_helper.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/status_matchers.h"  // IWYU pragma: keep
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "tsl/platform/cpu_info.h"

namespace xla::cpu {

namespace {

using ::testing::ContainsRegex;
using ::testing::HasSubstr;
using ::testing::Not;

constexpr absl::string_view kUnoptimizedIr = R"(
  define void @sum_vectors(ptr noalias %a, ptr noalias %b, ptr noalias %c, i64 %n) {
  entry:
    br label %loop.header

  loop.header:
    %i = phi i64 [ 0, %entry ], [ %i.next, %loop.body ]
    %cmp = icmp ult i64 %i, %n
    br i1 %cmp, label %loop.body, label %loop.exit

  loop.body:
    %a.ptr = getelementptr inbounds float, ptr %a, i64 %i
    %b.ptr = getelementptr inbounds float, ptr %b, i64 %i
    %c.ptr = getelementptr inbounds float, ptr %c, i64 %i

    %a.val = load float, ptr %a.ptr, align 4
    %b.val = load float, ptr %b.ptr, align 4

    %sum = fadd float %a.val, %b.val

    store float %sum, ptr %c.ptr, align 4

    %i.next = add nuw i64 %i, 1
    br label %loop.header

  loop.exit:
    ret void
  }
)";

// Parses the LLVM IR into a ThreadSafeModule.
static absl::StatusOr<std::unique_ptr<llvm::Module>> ParseModule(
    llvm::LLVMContext& context, absl::string_view ir, absl::string_view name,
    absl::string_view memory_region_name = "ir_compiler_test") {
  llvm::SMDiagnostic diagnostic;
  llvm::MemoryBufferRef ir_buffer(ir, name);

  auto m = llvm::parseAssembly(ir_buffer, diagnostic, context);
  if (m == nullptr) {
    return Internal("Failed to parse LLVM IR: %s",
                    diagnostic.getMessage().str());
  }

  SetModuleMemoryRegionName(*m, memory_region_name);

  return m;
}

namespace {
void InitializeAllLLVMTargets() {
  LLVMInitializeARMTarget();
  LLVMInitializeARMTargetInfo();
  LLVMInitializeARMTargetMC();
  LLVMInitializeARMAsmPrinter();
  LLVMInitializeAArch64Target();
  LLVMInitializeAArch64TargetInfo();
  LLVMInitializeAArch64TargetMC();
  LLVMInitializeAArch64AsmPrinter();
  LLVMInitializeX86Target();
  LLVMInitializeX86TargetInfo();
  LLVMInitializeX86TargetMC();
  LLVMInitializeX86AsmPrinter();
}

absl::once_flag init_once;
}  // namespace

TEST(IrCompilerTest, OverrideIrCompilerCompileOptions) {
  auto context = std::make_unique<llvm::LLVMContext>();
  IrCompiler::CompilationHooks compilation_hooks;

  std::unique_ptr<IrCompiler> ir_compiler = IrCompiler::Create(
      llvm::TargetOptions(),
      IrCompiler::Options{/*opt_level=*/llvm::CodeGenOptLevel::Aggressive,
                          /*optimize_for_size=*/false,
                          TargetMachineOptions(GetDebugOptionsFromFlags())},
      compilation_hooks);

  std::vector<std::unique_ptr<llvm::Module>> modules;

  auto add_module_with_options =
      [&](absl::string_view ir, absl::string_view name,
          absl::string_view extra_options) -> absl::Status {
    ABSL_ASSIGN_OR_RETURN(modules.emplace_back(), ParseModule(*context, ir, name));

    llvm::Module* llvm_module = modules.back().get();
    llvm::MDString* options_mdstring =
        llvm::MDString::get(*context, llvm::StringRef(extra_options));
    llvm_module->addModuleFlag(llvm::Module::Error, "xla_backend_extra_options",
                               options_mdstring);

    return absl::OkStatus();
  };

  constexpr absl::string_view kModuleName = "test_module";
  ASSERT_OK(add_module_with_options(kUnoptimizedIr, kModuleName, ""));
  ASSERT_OK(add_module_with_options(kUnoptimizedIr, kModuleName,
                                    options::kXlaOptimizeForSizeCpuOption));

  ASSERT_EQ(modules.size(), 2);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<llvm::TargetMachine> target_machine,
                       ir_compiler->build_target_machine());

  for (auto& llvm_module : modules) {
    llvm_module->setDataLayout(target_machine->createDataLayout());
    llvm_module->setTargetTriple(target_machine->getTargetTriple());
    cantFail((*ir_compiler)(*llvm_module));
  }

  std::string vectorized_module_ir = llvm_ir::DumpToString(modules[0].get());
  std::string non_vectorized_module_ir =
      llvm_ir::DumpToString(modules[1].get());

  // Check for presence/absence of vectorized instructions to ensure
  // vectorization happened/did not happen.
  EXPECT_THAT(vectorized_module_ir, HasSubstr("wide.load"));
  EXPECT_THAT(non_vectorized_module_ir, Not(HasSubstr("wide.load")))
      << non_vectorized_module_ir;

  EXPECT_THAT(vectorized_module_ir,
              ContainsRegex("fadd contract <[0-9]+ x float>"))
      << vectorized_module_ir;
  EXPECT_THAT(non_vectorized_module_ir,
              Not(ContainsRegex("fadd contract <[0-9]+ x float>")))
      << non_vectorized_module_ir;
}

TEST(IrCompilerTest, TestAdditionalFeatures) {
#if !defined(__x86_64__)
  GTEST_SKIP()
      << "Test only supported on native x86_64 (InitializeNativeTarget).";
#endif

  llvm::InitializeNativeTarget();

  bool has_avx512;
  auto builder =
      [&has_avx512]() -> absl::StatusOr<std::unique_ptr<llvm::TargetMachine>> {
    absl::string_view cpu_name = "skylake";
    absl::string_view features = has_avx512 ? "+avx512f" : "-avx512f";
    absl::string_view triple = "x86_64-unknown-linux-gnu";
    std::string error;
    llvm::Triple target_triple((llvm::StringRef(triple)));
    const llvm::Target* target =
        llvm::TargetRegistry::lookupTarget(target_triple, error);
    if (target == nullptr) {
      return absl::InternalError("Failed to lookup target: " + error);
    }

    TargetMachineOptions target_machine_options(triple, cpu_name, features);

    llvm::TargetOptions target_options;
    return absl::WrapUnique(target->createTargetMachine(
        llvm::Triple(target_machine_options.triple()),
        target_machine_options.cpu(),
        target_machine_options.GetTargetMachineFeatures(), target_options,
        /*RM=*/std::nullopt));
  };

  IrCompiler ir_compiler(
      std::move(builder),
      IrCompiler::Options{/*opt_level=*/llvm::CodeGenOptLevel::None,
                          /*optimize_for_size=*/false,
                          TargetMachineOptions(GetDebugOptionsFromFlags())},
      IrCompiler::CompilationHooks());

  {
    has_avx512 = true;
    TF_ASSERT_OK_AND_ASSIGN(auto target_machine,
                            ir_compiler.build_target_machine());

    absl::string_view features = target_machine->getTargetFeatureString();
    EXPECT_THAT(features, HasSubstr("+prefer-no-scatter"));
    EXPECT_THAT(features, HasSubstr("+prefer-no-gather"));
  }

  {
    has_avx512 = false;
    TF_ASSERT_OK_AND_ASSIGN(auto target_machine,
                            ir_compiler.build_target_machine());

    absl::string_view features = target_machine->getTargetFeatureString();
    EXPECT_THAT(features, Not(HasSubstr("+prefer-no-scatter")));
    EXPECT_THAT(features, Not(HasSubstr("+prefer-no-gather")));
  }
}

TEST(IrCompilerTest, TargetMachineOptionsAreCorrectlySet) {
  auto context = std::make_unique<llvm::LLVMContext>();
  IrCompiler::CompilationHooks compilation_hooks;

  TargetMachineOptions target_machine_options(
      kTargetTripleForHost, kTargetCpuForHost, "+foo-feature,-bar-feature");

  std::unique_ptr<IrCompiler> ir_compiler = IrCompiler::Create(
      llvm::TargetOptions(),
      IrCompiler::Options{/*opt_level=*/llvm::CodeGenOptLevel::Aggressive,
                          /*optimize_for_size=*/false, target_machine_options},
      compilation_hooks);

  TF_ASSERT_OK_AND_ASSIGN(auto target_machine,
                          ir_compiler->build_target_machine());

  EXPECT_EQ(target_machine->getTargetCPU(), kTargetCpuForHost);
  EXPECT_EQ(target_machine->getTargetTriple().getTriple(),
            kTargetTripleForHost);
  EXPECT_EQ(target_machine->getTargetFeatureString(),
            "+foo-feature,-bar-feature");
}

TEST(IrCompilerTest, MemorySanitizerDisablesSve) {
  absl::call_once(init_once, InitializeAllLLVMTargets);
  TargetMachineOptions target_machine_options("aarch64-unknown-linux-gnu",
                                              "neoverse-v2", "+sve2");

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<llvm::TargetMachine> target_machine,
      IrCompiler::InferTargetMachine(
          llvm::TargetOptions(), llvm::CodeGenOptLevel::Default,
          target_machine_options, /*msan_enabled=*/false));
  EXPECT_TRUE(target_machine->getMCSubtargetInfo().checkFeatures("+sve,+sve2"));

  ASSERT_OK_AND_ASSIGN(
      target_machine, IrCompiler::InferTargetMachine(
                          llvm::TargetOptions(), llvm::CodeGenOptLevel::Default,
                          target_machine_options, /*msan_enabled=*/true));
  EXPECT_TRUE(target_machine->getMCSubtargetInfo().checkFeatures("-sve,-sve2"));
}

TEST(IrCompilerTest, MemorySanitizerDisablesAvx2WithoutAvx512bwAndVlx) {
  absl::call_once(init_once, InitializeAllLLVMTargets);
  TargetMachineOptions znver3("x86_64-unknown-linux-gnu", "znver3", "");

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<llvm::TargetMachine> target_machine,
      IrCompiler::InferTargetMachine(llvm::TargetOptions(),
                                     llvm::CodeGenOptLevel::Default, znver3,
                                     /*msan_enabled=*/false));
  EXPECT_TRUE(target_machine->getMCSubtargetInfo().checkFeatures("+avx2"));

  ASSERT_OK_AND_ASSIGN(
      target_machine,
      IrCompiler::InferTargetMachine(llvm::TargetOptions(),
                                     llvm::CodeGenOptLevel::Default, znver3,
                                     /*msan_enabled=*/true));
  EXPECT_TRUE(target_machine->getMCSubtargetInfo().checkFeatures("-avx2"));

  TargetMachineOptions sapphirerapids("x86_64-unknown-linux-gnu",
                                      "sapphirerapids", "");
  ASSERT_OK_AND_ASSIGN(
      target_machine, IrCompiler::InferTargetMachine(
                          llvm::TargetOptions(), llvm::CodeGenOptLevel::Default,
                          sapphirerapids, /*msan_enabled=*/true));
  EXPECT_TRUE(target_machine->getMCSubtargetInfo().checkFeatures("+avx2"));

  // AVX2 is disabled unless both AVX512BW and AVX512VL are available.
  for (absl::string_view features :
       {"+avx512bw,-avx512vl", "-avx512bw,+avx512vl"}) {
    TargetMachineOptions haswell("x86_64-unknown-linux-gnu", "haswell",
                                 features);
    ASSERT_OK_AND_ASSIGN(
        target_machine,
        IrCompiler::InferTargetMachine(llvm::TargetOptions(),
                                       llvm::CodeGenOptLevel::Default, haswell,
                                       /*msan_enabled=*/true));
    EXPECT_TRUE(target_machine->getMCSubtargetInfo().checkFeatures("-avx2"))
        << features;
  }
}

TEST(IrCompilerTest, InferTargetMachineWithEmptyTriple) {
  ASSERT_OK_AND_ASSIGN(
      TargetMachineOptions target_machine_options,
      TargetMachineOptions::FromProto(TargetMachineOptionsProto()));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<llvm::TargetMachine> target_machine,
      IrCompiler::InferTargetMachine(llvm::TargetOptions(),
                                     llvm::CodeGenOptLevel::Default,
                                     target_machine_options));
  EXPECT_EQ(target_machine->getTargetTriple().getTriple(),
            llvm::sys::getProcessTriple());
}

TEST(IrCompilerTest, InferTargetMachinePicWhenRequested) {
  TargetMachineOptions target_machine_options(GetDebugOptionsFromFlags());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<llvm::TargetMachine> default_target_machine,
      IrCompiler::InferTargetMachine(llvm::TargetOptions(),
                                     llvm::CodeGenOptLevel::Default,
                                     target_machine_options));
  EXPECT_FALSE(default_target_machine->isPositionIndependent());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<llvm::TargetMachine> pic_target_machine,
      IrCompiler::InferTargetMachine(
          llvm::TargetOptions(), llvm::CodeGenOptLevel::Default,
          target_machine_options, /*msan_enabled=*/false, llvm::Reloc::PIC_,
          llvm::CodeModel::Small));
  EXPECT_TRUE(pic_target_machine->isPositionIndependent());
  EXPECT_EQ(pic_target_machine->getCodeModel(), llvm::CodeModel::Small);
}

TEST(IrCompilerTest, CreatePicTargetMachineWhenRequested) {
  IrCompiler::Options options{/*opt_level=*/llvm::CodeGenOptLevel::Default,
                              /*optimize_for_size=*/false,
                              TargetMachineOptions(GetDebugOptionsFromFlags())};
  options.reloc_model = llvm::Reloc::PIC_;
  options.code_model = llvm::CodeModel::Small;

  std::unique_ptr<IrCompiler> ir_compiler =
      IrCompiler::Create(llvm::TargetOptions(), std::move(options),
                         IrCompiler::CompilationHooks());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<llvm::TargetMachine> target_machine,
                       ir_compiler->build_target_machine());
  EXPECT_TRUE(target_machine->isPositionIndependent());
  EXPECT_EQ(target_machine->getCodeModel(), llvm::CodeModel::Small);
}

TEST(IrCompilerTest, IntrinsicsUseCpuImpliedFeatures) {
  if (!tsl::port::IsX86CPU()) {
    GTEST_SKIP() << "Test only supported on x86.";
  }
  constexpr absl::string_view kAtanCall = R"(
  declare <8 x float> @xla.atan.v8f32(<8 x float>)
  define <8 x float> @atan_call(<8 x float> %x) {
    %r = call <8 x float> @xla.atan.v8f32(<8 x float> %x)
    ret <8 x float> %r
  }
  )";

  auto context = std::make_unique<llvm::LLVMContext>();
  // AVX is implied by the CPU only, not by the explicit feature string.
  std::unique_ptr<IrCompiler> ir_compiler = IrCompiler::Create(
      llvm::TargetOptions(),
      IrCompiler::Options{
          /*opt_level=*/llvm::CodeGenOptLevel::Aggressive,
          /*optimize_for_size=*/false,
          TargetMachineOptions("x86_64-unknown-linux-gnu", "haswell", "")},
      IrCompiler::CompilationHooks());

  ASSERT_OK_AND_ASSIGN(auto ir_module,
                       ParseModule(*context, kAtanCall, "test_module"));
  ASSERT_OK_AND_ASSIGN(auto target_machine,
                       ir_compiler->build_target_machine());
  ir_module->setDataLayout(target_machine->createDataLayout());
  ir_module->setTargetTriple(target_machine->getTargetTriple());
  cantFail((*ir_compiler)(*ir_module));

  std::string ir = llvm_ir::DumpToString(ir_module.get());
  EXPECT_THAT(ir, ::testing::ContainsRegex("fmul [a-z ]*<8 x float>")) << ir;
  EXPECT_THAT(ir, Not(HasSubstr("<4 x float>"))) << ir;
}

TEST(IrCompilerTest, IntrinsicsRecognizeAmdCpuFromImpliedSse4a) {
  if (!tsl::port::IsX86CPU()) {
    GTEST_SKIP() << "Test only supported on x86.";
  }
  constexpr absl::string_view kAtanCall = R"(
  declare <8 x float> @xla.atan.v8f32(<8 x float>)
  define <8 x float> @atan_call(<8 x float> %x) {
    %r = call <8 x float> @xla.atan.v8f32(<8 x float> %x)
    ret <8 x float> %r
  }
  )";

  auto context = std::make_unique<llvm::LLVMContext>();
  // znver1 implies sse4a and avx2 without explicit feature flags.
  std::unique_ptr<IrCompiler> ir_compiler = IrCompiler::Create(
      llvm::TargetOptions(),
      IrCompiler::Options{
          /*opt_level=*/llvm::CodeGenOptLevel::Aggressive,
          /*optimize_for_size=*/false,
          TargetMachineOptions("x86_64-unknown-linux-gnu", "znver1", "")},
      IrCompiler::CompilationHooks());

  ASSERT_OK_AND_ASSIGN(auto ir_module,
                       ParseModule(*context, kAtanCall, "test_module"));
  ASSERT_OK_AND_ASSIGN(auto target_machine,
                       ir_compiler->build_target_machine());
  ir_module->setDataLayout(target_machine->createDataLayout());
  ir_module->setTargetTriple(target_machine->getTargetTriple());
  cantFail((*ir_compiler)(*ir_module));

  std::string ir = llvm_ir::DumpToString(ir_module.get());
  EXPECT_THAT(ir, ::testing::ContainsRegex("fmul [a-z ]*<8 x float>")) << ir;
  EXPECT_THAT(ir, Not(HasSubstr("<4 x float>"))) << ir;
}
TEST(IrCompilerTest, EmitIntrinsicCall) {
  constexpr absl::string_view kModuleName = "test_module";
  constexpr absl::string_view kMemcpyCall = R"(
  define void @memcpy_call(ptr noalias %a, ptr noalias %b, i64 %n) #0 {
  entry:
    call void @llvm.memcpy.p0.p0.i64(ptr align 8 %a, ptr align 8 %b, i64 %n, i1 false)
    ret void
  }
  declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly captures(none),
                            ptr noalias readonly captures(none), i64, i1 immarg) #1
  )";

  auto context = std::make_unique<llvm::LLVMContext>();
  IrCompiler::CompilationHooks compilation_hooks;

  std::unique_ptr<IrCompiler> ir_compiler = IrCompiler::Create(
      llvm::TargetOptions(),
      IrCompiler::Options{/*opt_level=*/llvm::CodeGenOptLevel::Aggressive,
                          /*optimize_for_size=*/false,
                          TargetMachineOptions(GetDebugOptionsFromFlags())},
      compilation_hooks);

  TF_ASSERT_OK_AND_ASSIGN(auto ir_module,
                          ParseModule(*context, kMemcpyCall, kModuleName));

  TF_ASSERT_OK_AND_ASSIGN(auto target_machine,
                          ir_compiler->build_target_machine());

  ir_module->setDataLayout(target_machine->createDataLayout());
  ir_module->setTargetTriple(target_machine->getTargetTriple());
  cantFail((*ir_compiler)(*ir_module));

  auto ir = llvm_ir::DumpToString(ir_module.get());

  EXPECT_THAT(ir, ::testing::HasSubstr("tail call"));
  EXPECT_THAT(ir, ::testing::Not(::testing::HasSubstr("load i8")));
  EXPECT_THAT(ir, ::testing::Not(::testing::HasSubstr("store i8")));
}

// IR with one of every floating point opcode we care about, and deliberately
// no fast-math flags. Every value feeds the returned one so that nothing is
// folded away or removed as dead.
constexpr absl::string_view kFpArithmeticIr = R"(
  define float @fp_arithmetic(float %a, float %b, double %c) {
  entry:
    %mul = fmul float %a, %b
    %add = fadd float %mul, %b
    %sub = fsub float %add, %a
    %div = fdiv float %sub, %b
    %trunc = fptrunc double %c to float
    %result = fdiv float %div, %trunc
    ret float %result
  }
)";

// XLA:CPU gets all of its FMA contraction from the `contract` fast-math flag
// that IrCompiler stamps onto every fadd/fsub/fmul after running the IR
// pipeline. If the positive half of this test fails, CPU codegen has silently
// stopped forming FMAs; fix the compiler, not the test.
//
// The negative half pins the deliberate restriction to those three opcodes:
// `contract` on fp_round/fp_extend would unlock DAGCombiner folds (double
// fp_round collapse, eliminateFPCastPair) that the old
// `TargetOptions::AllowFPOpFusion` gate never allowed, so widening the opcode
// set is a real behavior change and not a cleanup.
TEST(IrCompilerTest, MarksOnlyFpAddSubMulAsContractable) {
  llvm::LLVMContext context;
  IrCompiler::CompilationHooks compilation_hooks;

  std::unique_ptr<IrCompiler> ir_compiler = IrCompiler::Create(
      llvm::TargetOptions(),
      IrCompiler::Options{/*opt_level=*/llvm::CodeGenOptLevel::Aggressive,
                          /*optimize_for_size=*/false,
                          TargetMachineOptions(GetDebugOptionsFromFlags())},
      compilation_hooks);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<llvm::Module> ir_module,
      ParseModule(context, kFpArithmeticIr, "fp_arithmetic_module"));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<llvm::TargetMachine> target_machine,
                       ir_compiler->build_target_machine());

  ir_module->setDataLayout(target_machine->createDataLayout());
  ir_module->setTargetTriple(target_machine->getTargetTriple());
  cantFail((*ir_compiler)(*ir_module));

  int num_contractable = 0;
  int num_non_contractable = 0;
  for (llvm::Function& function : *ir_module) {
    for (llvm::Instruction& instruction : llvm::instructions(function)) {
      switch (instruction.getOpcode()) {
        case llvm::Instruction::FAdd:
        case llvm::Instruction::FSub:
        case llvm::Instruction::FMul:
          ++num_contractable;
          EXPECT_TRUE(instruction.hasAllowContract())
              << llvm_ir::DumpToString(&instruction);
          break;
        case llvm::Instruction::FDiv:
        case llvm::Instruction::FPTrunc:
        case llvm::Instruction::FPExt:
          ++num_non_contractable;
          EXPECT_FALSE(instruction.hasAllowContract())
              << llvm_ir::DumpToString(&instruction);
          break;
        default:
          break;
      }
    }
  }

  // Guard against the module being optimized down to nothing, which would make
  // both expectations above vacuous.
  EXPECT_EQ(num_contractable, 3) << llvm_ir::DumpToString(ir_module.get());
  EXPECT_GE(num_non_contractable, 1) << llvm_ir::DumpToString(ir_module.get());
}

TEST(IrCompilerTest, DoesNotContractCppGenIntrinsics) {
  if (!codegen::AreYnnpackUnaryIntrinsicsAvailable()) {
    GTEST_SKIP() << "YNNPACK unary CppGen intrinsics are not available.";
  }
  constexpr absl::string_view kIr = R"(
    declare <4 x float> @xla.erf.v4f32(<4 x float>)
    declare <4 x float> @xla.log.v4f32(<4 x float>)

    define <4 x float> @caller_fp(<4 x float> %a, <4 x float> %b, <4 x float> %c) {
      %mul = fmul <4 x float> %a, %b
      %add = fadd <4 x float> %mul, %c
      ret <4 x float> %add
    }

    define <4 x float> @handwritten_intrinsic(<4 x float> %x) {
      %r = call <4 x float> @xla.erf.v4f32(<4 x float> %x)
      ret <4 x float> %r
    }

    define <4 x float> @cppgen_intrinsic(<4 x float> %x) {
      %r = call <4 x float> @xla.log.v4f32(<4 x float> %x)
      ret <4 x float> %r
    }
  )";

  bool post_opt_called = false;
  auto check_fp_contract = [](const llvm::Function& fn, bool expected_contract,
                              int min_ops) {
    int count = 0;
    for (const llvm::Instruction& inst : llvm::instructions(fn)) {
      const unsigned opcode = inst.getOpcode();
      if (opcode == llvm::Instruction::FAdd ||
          opcode == llvm::Instruction::FSub ||
          opcode == llvm::Instruction::FMul) {
        ++count;
        EXPECT_EQ(inst.hasAllowContract(), expected_contract)
            << fn.getName().str() << ": " << llvm_ir::DumpToString(&inst);
      }
    }
    EXPECT_GE(count, min_ops) << llvm_ir::DumpToString(&fn);
  };

  IrCompiler::CompilationHooks hooks;
  hooks.post_optimization = [&](const llvm::Module& module) {
    post_opt_called = true;
    const llvm::Function* caller = module.getFunction("caller_fp");
    const llvm::Function* handwritten =
        module.getFunction("handwritten_intrinsic");
    const llvm::Function* cppgen = module.getFunction("cppgen_intrinsic");
    ASSERT_NE(caller, nullptr);
    ASSERT_NE(handwritten, nullptr);
    ASSERT_NE(cppgen, nullptr);

    check_fp_contract(*caller, /*expected_contract=*/true, /*min_ops=*/2);
    check_fp_contract(*handwritten, /*expected_contract=*/true, /*min_ops=*/1);
    check_fp_contract(*cppgen, /*expected_contract=*/false, /*min_ops=*/1);
    EXPECT_FALSE(cppgen->hasFnAttribute(llvm_ir::kNoFpContractAttr));
  };

  llvm::LLVMContext context;
  std::unique_ptr<IrCompiler> ir_compiler = IrCompiler::Create(
      llvm::TargetOptions(),
      IrCompiler::Options{/*opt_level=*/llvm::CodeGenOptLevel::Aggressive,
                          /*optimize_for_size=*/false,
                          TargetMachineOptions(GetDebugOptionsFromFlags())},
      hooks);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<llvm::Module> ir_module,
                       ParseModule(context, kIr, "cppgen_contract_module"));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<llvm::TargetMachine> target_machine,
                       ir_compiler->build_target_machine());
  ir_module->setDataLayout(target_machine->createDataLayout());
  ir_module->setTargetTriple(target_machine->getTargetTriple());
  cantFail((*ir_compiler)(*ir_module));
  EXPECT_TRUE(post_opt_called);
}

class IrCompilerParameterizedTest
    : public ::testing::TestWithParam<std::string> {};

TEST_P(IrCompilerParameterizedTest, CrossCompileForDifferentTriples) {
  const std::string& triple = GetParam();
  absl::call_once(init_once, InitializeAllLLVMTargets);

  auto context = std::make_unique<llvm::LLVMContext>();
  IrCompiler::CompilationHooks compilation_hooks;

  TargetMachineOptions target_machine_options(triple, /*cpu=*/"",
                                              /*features=*/"");

  std::unique_ptr<IrCompiler> ir_compiler = IrCompiler::Create(
      llvm::TargetOptions(),
      IrCompiler::Options{/*opt_level=*/llvm::CodeGenOptLevel::Aggressive,
                          /*optimize_for_size=*/false, target_machine_options},
      compilation_hooks);

  TF_ASSERT_OK_AND_ASSIGN(auto ir_module,
                          ParseModule(*context, kUnoptimizedIr, "test_module"));

  TF_ASSERT_OK_AND_ASSIGN(auto target_machine,
                          ir_compiler->build_target_machine());

  ir_module->setDataLayout(target_machine->createDataLayout());
  ir_module->setTargetTriple(target_machine->getTargetTriple());
  EXPECT_FALSE(static_cast<bool>((*ir_compiler)(*ir_module).takeError()));
}

TEST_P(IrCompilerParameterizedTest, InferPicTargetMachineForTriple) {
  const std::string& triple = GetParam();
  absl::call_once(init_once, InitializeAllLLVMTargets);

  TargetMachineOptions target_machine_options(triple, /*cpu=*/"",
                                              /*features=*/"");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<llvm::TargetMachine> target_machine,
      IrCompiler::InferTargetMachine(
          llvm::TargetOptions(), llvm::CodeGenOptLevel::Default,
          target_machine_options, /*msan_enabled=*/false, llvm::Reloc::PIC_,
          llvm::CodeModel::Small));
  EXPECT_TRUE(target_machine->isPositionIndependent());
  EXPECT_EQ(target_machine->getCodeModel(), llvm::CodeModel::Small);
}

INSTANTIATE_TEST_SUITE_P(IrCompilerParameterizedTestInstantiation,
                         IrCompilerParameterizedTest,
                         ::testing::Values("x86_64-grtev4-linux-gnu",
                                           "aarch64-unknown-linux-gnu"));

TEST(IrCompilerTest, EmitsBufferIdentifierWithCoarseAndUniqueNames) {
  auto context = std::make_unique<llvm::LLVMContext>();
  std::unique_ptr<IrCompiler> ir_compiler =
      IrCompiler::Create(llvm::TargetOptions(), IrCompiler::Options(),
                         IrCompiler::CompilationHooks());

  ASSERT_OK_AND_ASSIGN(auto ir_module, ParseModule(*context, kUnoptimizedIr,
                                                   "unique_kernel_module_name",
                                                   "coarse_emitter_fusion"));

  ASSERT_OK_AND_ASSIGN(auto target_machine,
                       ir_compiler->build_target_machine());

  ir_module->setDataLayout(target_machine->createDataLayout());
  ir_module->setTargetTriple(target_machine->getTargetTriple());

  auto memory_buffer = cantFail((*ir_compiler)(*ir_module));
  ASSERT_NE(memory_buffer, nullptr);

  absl::string_view buffer_identifier = memory_buffer->getBufferIdentifier();
  EXPECT_EQ(ExtractMemoryRegionName(buffer_identifier),
            "coarse_emitter_fusion");
  EXPECT_EQ(ExtractModuleIdentifier(buffer_identifier),
            "unique_kernel_module_name");
}

TEST(ObjectBufferIdentifierTest, EncodeAndExtract) {
  std::string encoded =
      EncodeBufferIdentifier("my_region", "unique_module_123");
  EXPECT_EQ(ExtractMemoryRegionName(encoded), "my_region");
  EXPECT_EQ(ExtractModuleIdentifier(encoded), "unique_module_123");

  // Backward compatibility with raw / un-delimited identifiers.
  EXPECT_EQ(ExtractMemoryRegionName("legacy_region"), "legacy_region");
  EXPECT_EQ(ExtractModuleIdentifier("legacy_region"), "legacy_region");
  EXPECT_EQ(ExtractMemoryRegionName(""), "");
  EXPECT_EQ(ExtractModuleIdentifier(""), "");
}

// Compiles the given LLVM IR using IrCompiler and returns the modified module.
static absl::StatusOr<std::unique_ptr<llvm::Module>> CompileIr(
    llvm::LLVMContext& context, absl::string_view ir, absl::string_view name,
    IrCompiler::Options options = IrCompiler::Options()) {
  ABSL_ASSIGN_OR_RETURN(auto ir_module, ParseModule(context, ir, name));
  IrCompiler::CompilationHooks hooks;
  std::unique_ptr<IrCompiler> ir_compiler =
      IrCompiler::Create(llvm::TargetOptions(), options, hooks);
  ABSL_ASSIGN_OR_RETURN(auto target_machine, ir_compiler->build_target_machine());
  ir_module->setDataLayout(target_machine->createDataLayout());
  ir_module->setTargetTriple(target_machine->getTargetTriple());
  if (llvm::Error err = (*ir_compiler)(*ir_module).takeError()) {
    return Internal("IrCompiler failed: %s", llvm::toString(std::move(err)));
  }
  return ir_module;
}

TEST(IrCompilerTest, DataFlowSanitizerInstrumentsIntrinsics) {
  if (!codegen::AreYnnpackUnaryIntrinsicsAvailable()) {
    GTEST_SKIP() << "YNNPACK unary CppGen intrinsics are not available.";
  }
  constexpr absl::string_view kExpIr = R"(
  declare float @xla.exp.f32(float)

  define float @test_exp(float %x) {
    %res = call float @xla.exp.f32(float %x)
    ret float %res
  }
  )";

  llvm::LLVMContext context;
  IrCompiler::Options options{
      /*opt_level=*/llvm::CodeGenOptLevel::None,
      /*optimize_for_size=*/false,
      TargetMachineOptions(kTargetTripleForHost, kTargetCpuForHost, ""),
  };
  options.dfsan_enabled = true;

  ASSERT_OK_AND_ASSIGN(auto ir_module,
                       CompileIr(context, kExpIr, "test_exp_module", options));

  auto ir = llvm_ir::DumpToString(ir_module.get());
  EXPECT_THAT(ir, HasSubstr("@test_exp.dfsan"));
  EXPECT_THAT(ir, HasSubstr("fmul float"));
  EXPECT_THAT(ir, Not(HasSubstr("xla.exp")));
  EXPECT_THAT(ir, ContainsRegex("store i8 %[0-9]+, ptr @__dfsan_retval_tls"));
}

TEST(IrCompilerTest, MemorySanitizer) {
  absl::call_once(init_once, InitializeAllLLVMTargets);
  // Use a Linux triple because LLVM's MemorySanitizer doesn't support e.g.
  // macOS or Windows.
  IrCompiler::Options options{
      /*opt_level=*/llvm::CodeGenOptLevel::None,
      /*optimize_for_size=*/false,
      TargetMachineOptions("x86_64-unknown-linux-gnu", /*cpu=*/"",
                           /*features=*/""),
  };

  // Only instrumented functions call __msan_warning*, e.g. to check the
  // pointers they load from.
  auto expect_instrumented = [](const llvm::Module& module) {
    const llvm::Function* function = module.getFunction("sum_vectors");
    ASSERT_NE(function, nullptr);
    EXPECT_TRUE(function->hasFnAttribute(llvm::Attribute::SanitizeMemory));
    EXPECT_THAT(llvm_ir::DumpToString(function),
                HasSubstr("call void @__msan_warning"));
  };

  {
    llvm::LLVMContext context;
    options.msan_enabled = true;
    options.msan_track_origins = 2;
    ASSERT_OK_AND_ASSIGN(auto ir_module, CompileIr(context, kUnoptimizedIr,
                                                   "test_module", options));
    expect_instrumented(*ir_module);
    std::string ir = llvm_ir::DumpToString(ir_module.get());
    EXPECT_THAT(ir,
                HasSubstr("__msan_track_origins = weak_odr constant i32 2"));
    EXPECT_THAT(ir, HasSubstr("__emutls_v.__msan_param_tls"));
    EXPECT_THAT(ir, HasSubstr("@__emutls_get_address"));
    EXPECT_THAT(ir, HasSubstr("@__xla_cpu_runtime_emutls_get_address"));
  }
  {
    llvm::LLVMContext context;
    options.msan_enabled = true;
    options.msan_track_origins = 0;
    ASSERT_OK_AND_ASSIGN(auto ir_module, CompileIr(context, kUnoptimizedIr,
                                                   "test_module", options));
    expect_instrumented(*ir_module);
    std::string ir = llvm_ir::DumpToString(ir_module.get());
    EXPECT_THAT(ir, HasSubstr("__emutls_v.__msan_param_tls"));
    EXPECT_THAT(ir, Not(HasSubstr("__msan_track_origins")));
  }
  {
    llvm::LLVMContext context;
    options.msan_enabled = false;
    ASSERT_OK_AND_ASSIGN(auto ir_module, CompileIr(context, kUnoptimizedIr,
                                                   "test_module", options));
    std::string ir = llvm_ir::DumpToString(ir_module.get());
    EXPECT_THAT(ir, Not(HasSubstr("__msan_")));
    EXPECT_THAT(ir, Not(HasSubstr("emutls")));
  }
  {
    // LLVM's MemorySanitizer doesn't support unknown OSes; the host's (or
    // Linux) is used.
    llvm::LLVMContext context;
    options.target_machine_options = TargetMachineOptions("x86_64", "", "");
    options.msan_enabled = true;
    ASSERT_OK_AND_ASSIGN(auto ir_module, CompileIr(context, kUnoptimizedIr,
                                                   "test_module", options));
    EXPECT_EQ(ir_module->getTargetTriple().getOS(), llvm::Triple::UnknownOS);
    expect_instrumented(*ir_module);
  }
}

}  // namespace

}  // namespace xla::cpu
