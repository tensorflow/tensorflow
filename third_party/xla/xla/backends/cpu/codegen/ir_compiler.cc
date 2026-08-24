/* Copyright 2017 The OpenXLA Authors.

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

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/call_once.h"
#include "absl/base/config.h"  // IWYU pragma: keep
#include "absl/base/nullability.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "llvm-c/Target.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/Analysis/RuntimeLibcallInfo.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/ExecutionEngine/ExecutionEngine.h"
#include "llvm/ExecutionEngine/Orc/Mangling.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/StandardInstrumentations.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/Errc.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SmallVectorMemoryBuffer.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/IPO/AlwaysInliner.h"
#include "llvm/Transforms/Instrumentation/DataFlowSanitizer.h"
#include "llvm/Transforms/Instrumentation/MemorySanitizer.h"
#include "xla/backends/cpu/codegen/kernel_api_ir_builder.h"
#include "xla/backends/cpu/codegen/object_buffer_identifier.h"
#include "xla/backends/cpu/codegen/polynomial_approximations.h"
#include "xla/backends/cpu/runtime/msan_emulated_tls.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/codegen/intrinsic/intrinsic.h"
#include "xla/codegen/intrinsic/intrinsic_compiler_lib.h"
#include "xla/codegen/intrinsic_lib.h"
#include "xla/service/cpu/backend_config.pb.h"
#include "xla/service/cpu/cpu_options.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/tsl/platform/logging.h"
#include "xla/util.h"
#include "xla/xla.pb.h"

#ifdef ABSL_HAVE_MEMORY_SANITIZER
#include <sanitizer/msan_interface.h>
#endif

namespace xla::cpu {

namespace internal {

static absl::once_flag targets_init;
static void InitializeTargets() {
#if XLA_LLVM_AARCH32_AVAILABLE
  LLVMInitializeARMTarget();
  LLVMInitializeARMTargetInfo();
  LLVMInitializeARMTargetMC();
  LLVMInitializeARMAsmPrinter();
#endif
#if XLA_LLVM_AARCH64_AVAILABLE
  LLVMInitializeAArch64Target();
  LLVMInitializeAArch64TargetInfo();
  LLVMInitializeAArch64TargetMC();
  LLVMInitializeAArch64AsmPrinter();
#endif
#if XLA_LLVM_POWERPC_AVAILABLE
  LLVMInitializePowerPCTarget();
  LLVMInitializePowerPCTargetInfo();
  LLVMInitializePowerPCTargetMC();
  LLVMInitializePowerPCAsmPrinter();
#endif
#if XLA_LLVM_S390X_AVAILABLE
  LLVMInitializeSystemZTarget();
  LLVMInitializeSystemZTargetInfo();
  LLVMInitializeSystemZTargetMC();
  LLVMInitializeSystemZAsmPrinter();
#endif
#if XLA_LLVM_X86_AVAILABLE
  LLVMInitializeX86Target();
  LLVMInitializeX86TargetInfo();
  LLVMInitializeX86TargetMC();
  LLVMInitializeX86AsmPrinter();
#endif
}

}  // namespace internal

void SetXlaCpuBackendOptions(llvm::Module& llvm_module,
                             const LlvmKernelOptions& options) {
  std::vector<std::string> llvm_kernel_options;
  if (options.optimize_for_size()) {
    llvm_kernel_options.emplace_back(options::kXlaOptimizeForSizeCpuOption);
  }
  if (options.disable_loop_unrolling()) {
    llvm_kernel_options.emplace_back(options::kDisableLoopUnrolling);
  }
  if (options.slp_vectorizer_disabled()) {
    llvm_kernel_options.emplace_back(options::kDisableSlpVectorizer);
  }
  if (options.disable_platform_dependent_math()) {
    llvm_kernel_options.emplace_back(options::kDisablePlatformDependentMath);
  }

  llvm::MDString* options_mdstring = llvm::MDString::get(
      llvm_module.getContext(), absl::StrJoin(llvm_kernel_options, ","));
  llvm_module.addModuleFlag(llvm::Module::Error, "xla_backend_extra_options",
                            options_mdstring);
}

static llvm::OptimizationLevel GetOptimizationLevel(
    IrCompiler::Options options) {
  switch (options.opt_level) {
    case llvm::CodeGenOptLevel::None:
      return llvm::OptimizationLevel::O0;
    case llvm::CodeGenOptLevel::Less:
      return llvm::OptimizationLevel::O1;
    case llvm::CodeGenOptLevel::Default:
      return llvm::OptimizationLevel::O2;
    case llvm::CodeGenOptLevel::Aggressive:
      return llvm::OptimizationLevel::O3;
  }
}

static std::unique_ptr<HloModuleConfig> ParseXlaBackendExtraOptions(
    absl::string_view config_csv) {
  auto module_config = std::make_unique<HloModuleConfig>();
  DebugOptions& debug_options = module_config->mutable_debug_options();
  auto* map = debug_options.mutable_xla_backend_extra_options();
  std::vector<absl::string_view> vec =
      absl::StrSplit(config_csv, ',', absl::SkipEmpty());
  for (const auto& v : vec) {
    std::vector<absl::string_view> kv = absl::StrSplit(v, '=');
    (*map)[kv[0]] = kv.size() == 1 ? "" : kv[1];
  }
  return module_config;
}

// Returns an HloModuleConfig with its DebugOptions.xla_backend_extra_options
// set by the values embedded in the LLVM module. The rest of the fields
// of the proto should be ignored since they're just the default values.
// We could instead return an unordered_map<str, str>, but we already have
// helpers that expect a DebugOptions, so this ends up being simpler.
static absl_nullable std::unique_ptr<HloModuleConfig> GetXlaBackendExtraOptions(
    const llvm::Module& llvm_module) {
  llvm::Metadata* md = llvm_module.getModuleFlag("xla_backend_extra_options");
  if (md == nullptr) {
    return nullptr;
  }
  auto* md_string = llvm::dyn_cast<llvm::MDString>(md);
  if (md_string == nullptr) {
    return nullptr;
  }
  std::string config_csv = md_string->getString().str();
  return ParseXlaBackendExtraOptions(config_csv);
}

static llvm::PipelineTuningOptions GetPipelineTuningOptions(
    const llvm::Module& module, IrCompiler::Options options,
    const llvm::TargetMachine* target_machine) {
  auto pto_from_options = [&](const IrCompiler::Options opts) {
    llvm::PipelineTuningOptions pto;
    pto.LoopVectorization = !opts.optimize_for_size;
    pto.SLPVectorization =
        !opts.optimize_for_size && !opts.disable_slp_vectorizer;
    pto.LoopUnrolling = !opts.disable_loop_unrolling;

    // TODO(b/411125413): Re-enable SLPVectorization once the LLVM bug is fixed.
    pto.SLPVectorization = false;

    return pto;
  };

  std::unique_ptr<HloModuleConfig> config = GetXlaBackendExtraOptions(module);
  if (config == nullptr) {
    return pto_from_options(options);
  }

  // Apply overrides from the embedded config.
  IrCompiler::Options with_overrides(options);
  if (options::OptimizeForSizeRequested(*config)) {
    with_overrides.optimize_for_size = true;
  }
  if (options::SlpVectorizerDisabled(*config)) {
    with_overrides.disable_slp_vectorizer = true;
  }
  if (options::DisableLoopUnrolling(*config)) {
    with_overrides.disable_loop_unrolling = true;
  }
  return pto_from_options(with_overrides);
}

static bool FunctionHasInternalLinkage(const llvm::Function& function) {
  return function.hasInternalLinkage();
}

static void AddSanitizeMemoryAttribute(llvm::Module& module) {
  for (auto& function : module) {
    if (!function.isDeclaration()) {
      function.addFnAttr(llvm::Attribute::SanitizeMemory);
    }
  }
}

std::unique_ptr<IrCompiler> IrCompiler::Create(
    llvm::TargetOptions target_options, Options options,
    CompilationHooks hooks) {
  TargetMachineBuilder target_machine_builder =
      IrCompiler::InferTargetMachineBuilder(
          std::move(target_options), options.opt_level,
          options.target_machine_options, options.msan_enabled);

  return std::make_unique<IrCompiler>(target_machine_builder,
                                      std::move(options), std::move(hooks));
}

IrCompiler::IrCompiler(TargetMachineBuilder target_machine_builder,
                       Options options, CompilationHooks hooks)
    : IRCompiler(llvm::orc::IRSymbolMapper::ManglingOptions()),
      target_machine_builder_(std::move(target_machine_builder)),
      options_(std::move(options)),
      hooks_(std::move(hooks)) {}

absl::StatusOr<std::unique_ptr<llvm::TargetMachine>>
IrCompiler::InferTargetMachine(
    const llvm::TargetOptions& target_options, llvm::CodeGenOptLevel opt_level,
    const TargetMachineOptions& target_machine_options, bool msan_enabled) {
  auto attrs_vec = target_machine_options.GetTargetMachineFeaturesVector();
  llvm::SmallVector<std::string> attrs(attrs_vec.begin(), attrs_vec.end());

  InitializeTargets();
  llvm::Triple triple(target_machine_options.triple());
  if (msan_enabled) {
    // Like llvm::EngineBuilder::selectTarget, default to the process triple.
    std::vector<std::string> overrides = MsanTargetFeatureOverrides(
        triple.getTriple().empty() ? llvm::Triple(llvm::sys::getProcessTriple())
                                   : triple,
        target_machine_options.cpu(), absl::StrJoin(attrs, ","));
    attrs.append(overrides.begin(), overrides.end());
  }

  // llvm::EngineBuilder always enables emulated TLS, which msan-instrumented
  // code needs (see InjectMsanEmulatedTls).
  std::unique_ptr<llvm::TargetMachine> target_machine(
      llvm::EngineBuilder()
          .setTargetOptions(target_options)
          .setOptLevel(opt_level)
          .selectTarget(
              /*TargetTriple=*/triple,
              /*MArch=*/"",
              /*MCPU=*/target_machine_options.cpu(),
              /*MAttrs=*/attrs));

  if (target_machine == nullptr) {
    return Internal("Failed to create target machine for CPU %s",
                    target_machine_options.ToProto().DebugString());
  }

  return std::move(target_machine);
}

IrCompiler::TargetMachineBuilder IrCompiler::InferTargetMachineBuilder(
    const llvm::TargetOptions& target_options, llvm::CodeGenOptLevel opt_level,
    const TargetMachineOptions& target_machine_options, bool msan_enabled) {
  return [target_options, opt_level, target_machine_options, msan_enabled] {
    return InferTargetMachine(target_options, opt_level, target_machine_options,
                              msan_enabled);
  };
}

void IrCompiler::InitializeTargets() {
  absl::call_once(internal::targets_init, &internal::InitializeTargets);
}

#ifdef ABSL_HAVE_MEMORY_SANITIZER
bool IrCompiler::HostMsanEnabled() { return true; }
int IrCompiler::HostMsanTrackOrigins() { return __msan_get_track_origins(); }
#else
bool IrCompiler::HostMsanEnabled() { return false; }
int IrCompiler::HostMsanTrackOrigins() { return 0; }
#endif

void IrCompiler::AdjustTargetOptionsForMsan(
    llvm::TargetOptions& target_options) {
  // The msan TLS variables are accessed via emulated TLS; see
  // InjectMsanEmulatedTls.
  target_options.EmulatedTLS = true;
}

std::vector<std::string> IrCompiler::MsanTargetFeatureOverrides(
    const llvm::Triple& triple, absl::string_view cpu,
    absl::string_view features) {
  InitializeTargets();
  std::string error;
  const llvm::Target* target =
      llvm::TargetRegistry::lookupTarget(triple, error);
  if (target == nullptr) {
    // Creating the target machine fails too, and reports the error.
    return {};
  }
  std::unique_ptr<llvm::MCSubtargetInfo> subtarget_info(
      target->createMCSubtargetInfo(triple, cpu, features));
  if (subtarget_info == nullptr) {
    return {};
  }

  std::vector<std::string> overrides;
  // TODO(ecg): Stop disabling SVE once LLVM's MemorySanitizer handles
  // scalable vectors (https://github.com/llvm/llvm-project/pull/242090,
  // https://github.com/llvm/llvm-project/pull/242091 and
  // https://github.com/llvm/llvm-project/pull/242092).
  if (triple.isAArch64() && subtarget_info->checkFeatures("+sve")) {
    overrides.push_back("-sve");
  }
  // TODO(ecg): Stop disabling AVX2 once the X86 backend can select bf16
  // broadcasts without AVX512BW+VLX
  // (https://github.com/llvm/llvm-project/pull/241456). Until then, the
  // msan-instrumented code hits "Cannot select" errors on such targets.
  if (triple.isX86() && subtarget_info->checkFeatures("+avx2") &&
      !subtarget_info->checkFeatures("+avx512bw,+avx512vl")) {
    overrides.push_back("-avx2");
  }
  return overrides;
}

llvm::Expected<std::unique_ptr<llvm::MemoryBuffer>> IrCompiler::operator()(
    llvm::Module& module) {
  absl::string_view module_name = module.getName();
  XLA_SCOPED_LOGGING_TIMER_LEVEL(
      absl::StrCat("Compiled LLVM module: ", module_name), 1);

  VLOG(3) << "IR before optimizations";
  XLA_VLOG_LINES(3, llvm_ir::DumpToString(&module));

  // Get a target machine for compilation. If compilations run concurrently on
  // multiple threads, `IrCompiler` user (in most cases `SimpleOrcJIT`)
  // must guarantee that target machine builder will return a unique
  // TargetMachine for each compilation, as it is not thread safe.
  absl::StatusOr<std::unique_ptr<llvm::TargetMachine>> target_machine =
      build_target_machine();

  if (!target_machine.ok()) {
    return llvm::make_error<llvm::StringError>(
        llvm::errc::invalid_argument,
        absl::StrFormat(
            "Failed to create target machine for IR compilation: %s",
            target_machine.status().message()));
  }

  {  // Synchronize access to user-defined hooks.
    absl::MutexLock lock(mutex_);
    if (hooks_.pre_optimization) {
      hooks_.pre_optimization(module);
    }
  }

  if (llvm::Error ir_passes_error =
          RunIrPasses(module, target_machine->get())) {
    return ir_passes_error;
  }

  VLOG(3) << "IR after optimizations";
  XLA_VLOG_LINES(3, llvm_ir::DumpToString(&module));

  {  // Synchronize access to user-defined hooks.
    absl::MutexLock lock(mutex_);
    if (hooks_.post_optimization) {
      hooks_.post_optimization(module);
    }
  }

  std::unique_ptr<llvm::MemoryBuffer> mc_memory_buffer =
      EmitMachineCode(module, target_machine->get());

  {  // Synchronize access to user-defined hooks.
    absl::MutexLock lock(mutex_);
    if (hooks_.post_codegen) {
      llvm::Expected<std::unique_ptr<llvm::object::ObjectFile>> obj_file =
          llvm::object::ObjectFile::createObjectFile(*mc_memory_buffer);
      if (obj_file) {
        hooks_.post_codegen(module, *obj_file.get());
      } else {
        LOG(WARNING) << "Could not convert memory buffer to object file";
      }
    }
  }

  return std::move(mc_memory_buffer);
}

llvm::Error IrCompiler::RunIrPasses(llvm::Module& module,
                                    llvm::TargetMachine* target_machine) const {
  // Some passes check for the msan attribute to avoid certain transformations
  // under msan, so add it before any pass runs.
  if (options_.msan_enabled) {
    AddSanitizeMemoryAttribute(module);
  }

  if (absl::c_any_of(module.getFunctionList(), FunctionHasInternalLinkage)) {
    codegen::intrinsic::RunInlineAndOptPasses(module);
  }

  llvm::PipelineTuningOptions pto =
      GetPipelineTuningOptions(module, options_, target_machine);
  llvm::LoopAnalysisManager lam;
  llvm::FunctionAnalysisManager fam;
  llvm::CGSCCAnalysisManager cgam;
  llvm::ModuleAnalysisManager mam;

  llvm::PassInstrumentationCallbacks pic;
  llvm::StandardInstrumentations si(module.getContext(), false);
  si.registerCallbacks(pic, &mam);

  llvm::PassBuilder pb(module.getContext(), target_machine, pto, {}, &pic);

  // Add the appropriate TargetLibraryInfo.
  llvm::Triple target_triple(target_machine->getTargetTriple());
  auto target_library_info_impl =
      std::make_unique<llvm::TargetLibraryInfoImpl>(target_triple);
  target_library_info_impl->addVectorizableFunctions(
      PolynomialApproximationsVectorization());

  int prefer_vector_width = 0;
  for (const auto& func : module) {
    if (func.hasFnAttribute("prefer-vector-width")) {
      unsigned width = 0;
      if (!func.getFnAttribute("prefer-vector-width")
               .getValueAsString()
               .getAsInteger(10, width)) {
        prefer_vector_width =
            std::max(prefer_vector_width, static_cast<int>(width));
      }
    }
  }

  // The explicit feature string lacks features implied by the target CPU.
  std::string features = absl::StrJoin(
      target_machine->getMCSubtargetInfo().getEnabledProcessorFeatures(), ",",
      [](std::string* out, const llvm::SubtargetFeatureKV* feature) {
        absl::StrAppend(out, "+", feature->key());
      });

  xla::codegen::intrinsics::DeviceType device_type;
  if (target_triple.isX86()) {
    // As a heuristic, we check for SSE4a to determine if we are on AMD.
    // This feature was added in 2007 and is set on all AMD CPUs since then, and
    // no intel cpus. This is a bit of a hack though, as there is no strict link
    // between increased precision and SSE4a; Intel could decide to add it in
    // the future but they are very unlikely to do so as they haven't in the
    // past 18 years.
    if (absl::StrContains(features, "+sse4a")) {
      device_type = xla::codegen::intrinsics::DeviceType::kAmdCpu;
    } else {
      device_type = xla::codegen::intrinsics::DeviceType::kIntelCpu;
    }
  } else if (target_triple.isAArch64() || target_triple.isARM()) {
    device_type = xla::codegen::intrinsics::DeviceType::kArmCpu;
  } else if (target_triple.isSystemZ()) {
    device_type = xla::codegen::intrinsics::DeviceType::kSystemZCpu;
  } else {
    LOG(FATAL) << "Unsupported CPU type: " << target_triple.str();
  }
  codegen::IntrinsicFunctionLib intrinsic_lib(
      {std::move(features), device_type,
       /*disable_platform_dependent_math=*/
       options_.disable_platform_dependent_math, prefer_vector_width});
  target_library_info_impl->addVectorizableFunctions(
      intrinsic_lib.Vectorizations());

  fam.registerPass(
      [&] { return llvm::TargetLibraryAnalysis(*target_library_info_impl); });

  pb.registerModuleAnalyses(mam);
  pb.registerCGSCCAnalyses(cgam);
  pb.registerFunctionAnalyses(fam);
  pb.registerLoopAnalyses(lam);
  pb.crossRegisterProxies(lam, fam, cgam, mam);

  llvm::ModulePassManager pm;

  llvm::OptimizationLevel opt_level = GetOptimizationLevel(options_);
  if (opt_level == llvm::OptimizationLevel::O0) {
    pm.addPass(pb.buildO0DefaultPipeline(opt_level));
  } else {
    pm.addPass(pb.buildPerModuleDefaultPipeline(opt_level));
  }

  {
    std::string error_string;
    llvm::raw_string_ostream error_stream(error_string);
    if (llvm::verifyModule(module, &error_stream)) {
      return llvm::make_error<llvm::StringError>(
          llvm::errc::invalid_argument,
          absl::StrFormat("Invalid LLVM IR before optimizations:\n%s",
                          error_stream.str()));
    }
  }

  pm.run(module, mam);

  {
    std::string error_string;
    llvm::raw_string_ostream error_stream(error_string);
    if (llvm::verifyModule(module, &error_stream)) {
      return llvm::make_error<llvm::StringError>(
          llvm::errc::invalid_argument,
          absl::StrFormat("Invalid LLVM IR after optimizations:\n%s\n",
                          error_stream.str()));
    }
  }

  auto replaced_functions = intrinsic_lib.DefineIntrinsicFunctions(module);
  RewriteToPolynomialApproximations(&module, options_.fast_math_flags);
  if (options_.msan_enabled) {
    // Mark the functions defined above, in case any of them is not inlined.
    AddSanitizeMemoryAttribute(module);
  }

  // Must run after the main optimization pipeline (middle-end passes behave
  // differently on instructions carrying `contract`) and before inlining
  // CppGen bitcode, so that CppGen functions tagged with `kNoFpContractAttr`
  // keep their exact rounding boundaries (e.g. `two_prod`).
  llvm_ir::SetAllowContractOnFpArithmetic(module);

  if (!replaced_functions.empty()) {
    codegen::intrinsic::RemoveFromCompilerUsed(
        module, [&](auto n) { return intrinsic_lib.IsIntrinsicFunction(n); });
    codegen::intrinsic::RunInlineAndOptPasses(module);
  }

  // Must run after post-inline passes and before sanitizer instrumentation, so
  // that neither can split contractable fmul/fadd pairs into separate blocks.
  llvm_ir::SinkContractableFMulToFAddFSub(module);

  // Sanitizer instrumentation must be the last IR transformation.
  if (options_.dfsan_enabled || options_.msan_enabled) {
    // The transformations immediately above are not visible to the analysis
    // manager; clear its cache.
    mam.clear();

    RunSanitizerPasses(module, mam);
  }

  return llvm::Error::success();
}

void IrCompiler::RunSanitizerPasses(llvm::Module& module,
                                    llvm::ModuleAnalysisManager& mam) const {
  llvm::ModulePassManager pm;

  if (options_.dfsan_enabled) {
    pm.addPass(llvm::DataFlowSanitizerPass(options_.dfsan_abi_list_files));
  }

  if (options_.msan_enabled) {
    // Enable eager checks, as Clang does by default
    // (-fsanitize-memory-param-retval). With eager checks, the caller neither
    // passes the shadow of noundef arguments nor reads the shadow of noundef
    // return values. Kernels and comparators mark their arguments noundef, as
    // Clang does for the host side of the calls, so the compiled code doesn't
    // read the arguments' shadow, which the host doesn't write. Comparators
    // also mark their return values noundef, so they check them rather than
    // write their shadow, which the host would ignore. If the host is built
    // without eager checks, things still work: the host writes shadow that the
    // compiled code ignores, and reads return value shadow that it cleared
    // before the call or that the compiled code wrote.
    llvm::MemorySanitizerOptions msan_options(
        options_.msan_track_origins, /*Recover=*/false, /*Kernel=*/false,
        /*EagerChecks=*/true);
    pm.addPass(llvm::MemorySanitizerPass(msan_options));
  }

  // LLVM's MemorySanitizer aborts on an unknown OS (e.g. for a bare "x86_64"
  // triple), since the OS determines the shadow layout. Assume the host's if
  // MemorySanitizer supports it, and Linux otherwise (e.g. on macOS hosts).
  const llvm::Triple target_triple = module.getTargetTriple();
  if (options_.msan_enabled &&
      target_triple.getOS() == llvm::Triple::UnknownOS) {
    const llvm::Triple host_triple(llvm::sys::getProcessTriple());
    llvm::Triple msan_triple = target_triple;
    msan_triple.setOS(host_triple.isOSLinux() || host_triple.isOSFreeBSD() ||
                              host_triple.isOSNetBSD()
                          ? host_triple.getOS()
                          : llvm::Triple::Linux);
    module.setTargetTriple(msan_triple);
  }
  pm.run(module, mam);
  module.setTargetTriple(target_triple);

  if (options_.msan_enabled) {
    InjectMsanEmulatedTls(module);
  }
}

std::unique_ptr<llvm::MemoryBuffer> IrCompiler::EmitMachineCode(
    llvm::Module& module, llvm::TargetMachine* target_machine) const {
  // Buffer for holding machine code prior to constructing the ObjectFile.
  llvm::SmallVector<char, 0> mc_stream_buffer;
  llvm::raw_svector_ostream ostream(mc_stream_buffer);

  // Generate code.
  llvm::MCContext* mc_context;
  llvm::legacy::PassManager codegen_passes;
  codegen_passes.add(new llvm::RuntimeLibraryInfoWrapper(
      target_machine->Options.MCOptions.ABIName,
      target_machine->Options.VecLib));
  target_machine->addPassesToEmitMC(codegen_passes, mc_context, ostream);
  codegen_passes.run(module);

  llvm::NamedMDNode* memory_region_name_md =
      module.getNamedMetadata(std::string(kMemoryRegionNameMetadataName));
  CHECK(memory_region_name_md != nullptr)
      << "Memory region name metadata not found in LLVM module.";
  CHECK_GT(memory_region_name_md->getNumOperands(), 0);
  llvm::MDNode* node = memory_region_name_md->getOperand(0);
  CHECK(node != nullptr);
  CHECK_GT(node->getNumOperands(), 0);
  llvm::MDString* md_str = llvm::dyn_cast<llvm::MDString>(node->getOperand(0));
  CHECK(md_str != nullptr);
  llvm::StringRef mem_region_name_str = md_str->getString();

  // Each module gets assigned two names encoded into the buffer identifier:
  // - Memory region name: human-friendly name shared among related kernels,
  //   so that profilers can aggregate results per kernel.
  // - Buffer identifier: to refer to each module uniquely. Necessary for
  //   sanitizers.
  std::string buffer_identifier = EncodeBufferIdentifier(
      absl::string_view(mem_region_name_str.data(), mem_region_name_str.size()),
      module.getModuleIdentifier());

  return std::make_unique<llvm::SmallVectorMemoryBuffer>(
      std::move(mc_stream_buffer), buffer_identifier);
}

llvm::CodeGenOptLevel IrCompiler::GetCodeGenOptLevel(
    const HloModuleConfig& module_config) {
  switch (module_config.debug_options().xla_backend_optimization_level()) {
    case 1:
      return llvm::CodeGenOptLevel::Less;
    case 2:
      return llvm::CodeGenOptLevel::Default;
    case 3:
      return llvm::CodeGenOptLevel::Aggressive;
    default:
      return llvm::CodeGenOptLevel::None;
  }
}

absl::StatusOr<std::unique_ptr<llvm::TargetMachine>>
IrCompiler::build_target_machine() const {
  return target_machine_builder_();
}

void IrCompiler::InjectMsanEmulatedTls(llvm::Module& module) const {
  llvm::LLVMContext& ctx = module.getContext();
  const llvm::DataLayout& dl = module.getDataLayout();
  llvm::Type* void_ptr_ty = llvm::PointerType::get(ctx, 0);

  auto inject_selector = [&](llvm::StringRef name, MsanTlsSelector selector) {
    new llvm::GlobalVariable(
        module, void_ptr_ty, /*isConstant=*/true,
        llvm::GlobalValue::InternalLinkage,
        llvm::Constant::getIntegerValue(
            void_ptr_ty, llvm::APInt(dl.getPointerSizeInBits(),
                                     static_cast<uintptr_t>(selector))),
        name);
  };

  inject_selector("__emutls_v.__msan_param_tls", MsanTlsSelector::kParamTls);
  inject_selector("__emutls_v.__msan_retval_tls", MsanTlsSelector::kRetvalTls);
  inject_selector("__emutls_v.__msan_va_arg_tls", MsanTlsSelector::kVaArgTls);
  inject_selector("__emutls_v.__msan_va_arg_overflow_size_tls",
                  MsanTlsSelector::kVaArgOverflowSizeTls);
  inject_selector("__emutls_v.__msan_param_origin_tls",
                  MsanTlsSelector::kParamOriginTls);
  inject_selector("__emutls_v.__msan_retval_origin_tls",
                  MsanTlsSelector::kRetvalOriginTls);
  inject_selector("__emutls_v.__msan_va_arg_origin_tls",
                  MsanTlsSelector::kVaArgOriginTls);
  inject_selector("__emutls_v.__msan_origin_tls", MsanTlsSelector::kOriginTls);

  llvm::FunctionType* emutls_get_addr_type =
      llvm::FunctionType::get(void_ptr_ty, void_ptr_ty, /*isVarArg=*/false);
  llvm::Function* emutls_get_addr_fn = llvm::cast<llvm::Function>(
      module.getOrInsertFunction("__emutls_get_address", emutls_get_addr_type)
          .getCallee());
  emutls_get_addr_fn->setLinkage(llvm::GlobalValue::InternalLinkage);

  llvm::FunctionCallee bridge_fn = module.getOrInsertFunction(
      kMsanEmutlsGetAddressBridgeSymbolName, emutls_get_addr_type);

  llvm::BasicBlock* entry =
      llvm::BasicBlock::Create(ctx, "entry", emutls_get_addr_fn);
  llvm::IRBuilder<> builder(entry);
  // LLVM's emutls calls __emutls_get_address with the *address* of the control
  // variable. We need to dereference it to get the selector value.
  auto* control_val =
      builder.CreateLoad(void_ptr_ty, emutls_get_addr_fn->getArg(0));
  auto* call = builder.CreateCall(bridge_fn, {control_val});
  builder.CreateRet(call);
}

}  // namespace xla::cpu
