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

#include "xla/service/cpu/thunk_emitter.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/IR/Module.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/DebugStringHelper.h"
#include "xla/backends/cpu/alignment.h"
#include "xla/backends/cpu/codegen/computation_kernel_arguments.h"
#include "xla/backends/cpu/codegen/emitters/pad_to_static_kernel_emitter.h"
#include "xla/backends/cpu/codegen/emitters/slice_to_dynamic_kernel_emitter.h"
#include "xla/backends/cpu/codegen/fusion_compiler.h"
#include "xla/backends/cpu/codegen/fusion_emitter.h"
#include "xla/backends/cpu/codegen/ir_compiler.h"
#include "xla/backends/cpu/codegen/kernel_api_ir_builder.h"
#include "xla/backends/cpu/codegen/symbol_name_util.h"
#include "xla/backends/cpu/codegen/target_machine_features.h"
#include "xla/backends/cpu/codegen/thunk_sequence_kernel_emitter.h"
#include "xla/backends/cpu/custom_fusion_configs.h"
#include "xla/backends/cpu/runtime/all_gather_thunk.h"
#include "xla/backends/cpu/runtime/all_reduce_thunk.h"
#include "xla/backends/cpu/runtime/all_to_all_thunk.h"
#include "xla/backends/cpu/runtime/call_thunk.h"
#include "xla/backends/cpu/runtime/collective_permute_thunk.h"
#include "xla/backends/cpu/runtime/collective_thunk.h"
#include "xla/backends/cpu/runtime/conditional_thunk.h"
#include "xla/backends/cpu/runtime/convolution_thunk.h"
#include "xla/backends/cpu/runtime/copy_thunk.h"
#include "xla/backends/cpu/runtime/custom_call_thunk.h"
#include "xla/backends/cpu/runtime/dot_thunk.h"
#include "xla/backends/cpu/runtime/fft_thunk.h"
#include "xla/backends/cpu/runtime/infeed_thunk.h"
#include "xla/backends/cpu/runtime/kernel_thunk.h"
#include "xla/backends/cpu/runtime/logical_id_thunk.h"
#include "xla/backends/cpu/runtime/outfeed_thunk.h"
#include "xla/backends/cpu/runtime/reduce_scatter_thunk.h"
#include "xla/backends/cpu/runtime/rng_seed_thunk.h"
#include "xla/backends/cpu/runtime/rng_state_resource.h"
#include "xla/backends/cpu/runtime/rng_state_thunk.h"
#include "xla/backends/cpu/runtime/sort_thunk.h"
#include "xla/backends/cpu/runtime/thunk.h"
#include "xla/backends/cpu/runtime/thunk_executor.h"
#include "xla/backends/cpu/runtime/topk_thunk.h"
#include "xla/backends/cpu/runtime/while_thunk.h"
#include "xla/backends/cpu/runtime/ynnpack/ynn_fusion_thunk.h"
#include "xla/backends/cpu/runtime/ynnpack/ynn_interop.h"
#include "xla/backends/cpu/ynn_emitter.h"
#include "xla/backends/cpu/ynn_support.h"
#include "xla/codegen/emitters/computation_fingerprint.h"
#include "xla/codegen/emitters/kernel_api_builder.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/codegen/kernel_definition.h"
#include "xla/codegen/kernel_spec.h"
#include "xla/codegen/llvm_kernel_source.h"
#include "xla/codegen/mlir_kernel_source.h"
#include "xla/comparison_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/utils/sort_utils.h"
#include "xla/layout_util.h"
#include "xla/primitive_util.h"
#include "xla/runtime/execution_graph.h"
#include "xla/runtime/resource_use.h"
#include "xla/runtime/work_group.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/cpu/backend_config.pb.h"
#include "xla/service/cpu/cpu_options.h"
#include "xla/service/cpu/dot_op_emitter.h"
#include "xla/service/cpu/ir_emission_utils.h"
#include "xla/service/decision.h"
#include "xla/service/dump.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/service/pattern_matcher.h"
#include "xla/service/shaped_slice.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_address.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/cpu_info.h"
#include "tsl/profiler/lib/traceme.h"

#ifdef XLA_ONEDNN
#include "xla/backends/cpu/runtime/onednn/onednn_op_thunk.h"
#endif  // XLA_ONEDNN

#if XLA_ONEDNN_USE_GRAPH_API
#include "xla/backends/cpu/onednn_emitter.h"
#include "xla/backends/cpu/onednn_support.h"
#include "xla/backends/cpu/runtime/onednn/onednn_fusion_thunk.h"
#endif  // XLA_ONEDNN_USE_GRAPH_API

namespace xla::cpu {

namespace {

absl::StatusOr<std::string> GetFusionFingerprint(
    const HloFusionInstruction& fusion,
    const BufferAssignment& buffer_assignment,
    const emitters::KernelArguments::BufferAlignment& buffer_alignment) {
  ABSL_ASSIGN_OR_RETURN(
      auto args, emitters::KernelArguments::Create(buffer_assignment,
                                                   buffer_alignment, &fusion));

  return emitters::GetComputationFingerprint(
      fusion.fused_instructions_computation(), args.args(),
      fusion.raw_backend_config_string());
}

// Minimum buffer bytes touched by each of two independent kernels in a
// concurrent ThunkExecutor before falling back from single kernel lowering to
// preserve inter op concurrency.
constexpr int64_t kConcurrentKernelMinBytes = 256 * 1024;

bool HasMultipleWorkGroups(const NumWorkGroups& num_workgroups) {
  return num_workgroups.x > 0 && num_workgroups.y > 0 && num_workgroups.z > 0 &&
         (num_workgroups.x > 1 || num_workgroups.y > 1 || num_workgroups.z > 1);
}

int64_t KernelTouchedBytes(const KernelThunkBase& kernel) {
  int64_t bytes = 0;
  for (const ShapedSlice& buffer : kernel.arguments_buffers()) {
    bytes += buffer.slice.size();
  }
  for (const ShapedSlice& buffer : kernel.results_buffers()) {
    bytes += buffer.slice.size();
  }
  return bytes;
}

// Returns true if `graph` has a directed path from `src` to `dst`.
// ExecutionGraph nodes are topologically ordered (`u < v` for every edge), so
// any path from `src` to `dst` stays inside `[src, dst]`.
bool IsReachable(const ExecutionGraph& graph, ExecutionGraph::NodeId src,
                 ExecutionGraph::NodeId dst) {
  if (src == dst) {
    return true;
  }
  if (src > dst) {
    return false;
  }
  std::vector<bool> visited(dst - src + 1, false);
  std::vector<ExecutionGraph::NodeId> stack = {src};
  visited[0] = true;
  while (!stack.empty()) {
    const ExecutionGraph::NodeId node = stack.back();
    stack.pop_back();
    for (const ExecutionGraph::NodeEdge& edge : graph.out_edges(node)) {
      if (edge.id == dst) {
        return true;
      }
      if (edge.id > dst) {
        break;
      }
      if (!visited[edge.id - src]) {
        visited[edge.id - src] = true;
        stack.push_back(edge.id);
      }
    }
  }
  return false;
}

// Returns true if `executor` runs concurrently and has at least two independent
// kernels that each touch at least `kConcurrentKernelMinBytes`.
bool HasConcurrentHeavyKernels(const ThunkExecutor& executor) {
  if (executor.is_sequential()) {
    return false;
  }
  const ThunkSequence& thunks = executor.thunk_sequence();
  std::vector<ExecutionGraph::NodeId> heavy_kernels;
  for (ExecutionGraph::NodeId i = 0;
       i < static_cast<ExecutionGraph::NodeId>(thunks.size()); ++i) {
    if (thunks[i]->kind() != Thunk::Kind::kKernel) {
      continue;
    }
    const auto& kernel = absl::down_cast<const KernelThunkBase&>(*thunks[i]);
    if (KernelTouchedBytes(kernel) >= kConcurrentKernelMinBytes) {
      heavy_kernels.push_back(i);
    }
  }
  if (heavy_kernels.size() < 2) {
    return false;
  }
  const ExecutionGraph& graph = executor.execution_graph();
  // In a topologically ordered DAG, a subset of nodes has an independent pair
  // if and only if consecutive sorted nodes do not form a chain.
  for (size_t i = 0; i + 1 < heavy_kernels.size(); ++i) {
    if (!IsReachable(graph, heavy_kernels[i], heavy_kernels[i + 1])) {
      return true;
    }
  }
  return false;
}

// Checks whether lowering `thunks` into a single workgroup kernel would
// serialize multi workgroup kernels, parallel copies, or concurrent heavy
// kernels in nested ThunkExecutors.
Decision CheckSmallCallParallelism(const ThunkSequence& thunks) {
  auto check_executor = [](const ThunkExecutor& executor,
                           absl::string_view label,
                           absl::string_view op_name) -> Decision {
    if (HasConcurrentHeavyKernels(executor)) {
      return Decision::Forbid(absl::StrCat(
          label, " ", op_name, " executes independent kernels concurrently"));
    }
    return CheckSmallCallParallelism(executor.thunk_sequence());
  };

  for (const std::unique_ptr<Thunk>& thunk : thunks) {
    switch (thunk->kind()) {
      case Thunk::Kind::kKernel: {
        const auto& kernel = absl::down_cast<const KernelThunkBase&>(*thunk);
        const NumWorkGroups& wg = kernel.num_workgroups();
        if (HasMultipleWorkGroups(wg)) {
          return Decision::Forbid(absl::StrCat(
              "Nested kernel ", kernel.kernel_name(),
              " uses multiple workgroups (", wg.x, "x", wg.y, "x", wg.z, ")"));
        }
        break;
      }
      case Thunk::Kind::kCopy: {
        const auto& copy = absl::down_cast<const CopyThunk&>(*thunk);
        if (copy.src_buffer() != copy.dst_buffer() && copy.is_parallel()) {
          return Decision::Forbid(absl::StrCat(
              "Nested copy ", copy.info().op_name, " runs in parallel"));
        }
        break;
      }
      case Thunk::Kind::kWhile: {
        const auto& while_thunk = absl::down_cast<const WhileThunk&>(*thunk);
        if (!while_thunk.trip_count().has_value()) {
          if (Decision d =
                  check_executor(while_thunk.cond_executor(), "While condition",
                                 while_thunk.info().op_name);
              d.IsForbidden()) {
            return d;
          }
        }
        if (Decision d =
                check_executor(while_thunk.body_executor(), "While body",
                               while_thunk.info().op_name);
            d.IsForbidden()) {
          return d;
        }
        break;
      }
      case Thunk::Kind::kConditional: {
        const auto& cond_thunk =
            absl::down_cast<const ConditionalThunk&>(*thunk);
        for (const ThunkExecutor& branch : cond_thunk.branch_executors()) {
          if (Decision d = check_executor(branch, "Conditional branch",
                                          cond_thunk.info().op_name);
              d.IsForbidden()) {
            return d;
          }
        }
        break;
      }
      case Thunk::Kind::kCall: {
        const auto& call_thunk = absl::down_cast<const CallThunk&>(*thunk);
        if (Decision d =
                check_executor(call_thunk.called_executor(), "Nested call",
                               call_thunk.info().op_name);
            d.IsForbidden()) {
          return d;
        }
        break;
      }
      default:
        break;
    }
  }
  return Decision::Allow();
}

}  // namespace

static FusionCompiler::Options FusionCompilerOptions(
    const HloModuleConfig& config,
    const TargetMachineFeatures& target_machine_features) {
  const DebugOptions& debug_options = config.debug_options();
  return FusionCompiler::Options{
      debug_options.xla_cpu_prefer_vector_width(),
      debug_options.xla_cpu_emitter_verification_level(),
      debug_options.xla_cpu_enable_fast_min_max(),
      llvm_ir::GetCpuFastMathFlags(config),
      target_machine_features.get_target_feature_string(),
      target_machine_features.device_spec()};
}

static FusionCompiler FusionCompilerFactory(
    mlir::MLIRContext* context, const HloModule& hlo_module,
    const TargetMachineFeatures& target_machine_features) {
  FusionCompiler::Options options =
      FusionCompilerOptions(hlo_module.config(), target_machine_features);
  return FusionCompiler(context, std::move(options), &hlo_module);
}

ThunkEmitter::ThunkEmitter(tsl::thread::ThreadPool& thread_pool,
                           const BufferAssignment& buffer_assignment,
                           const TargetMachineFeatures& target_machine_features,
                           const HloModule& hlo_module, const Options& options)
    : buffer_assignment_(buffer_assignment),
      target_machine_features_(target_machine_features),
      hlo_module_config_(hlo_module.config()),
      options_(options),
      communicator_resource_(
          Resource::Create(Resource::kCollectiveCommunicator)),
      rng_state_(std::make_shared<RngStateResource>()),
      mlir_context_(FusionCompiler::CreateContext()),
      fusion_compiler_(FusionCompilerFactory(mlir_context_.get(), hlo_module,
                                             target_machine_features)),
      parallel_fusion_emitter_(
          thread_pool,
          FusionCompilerOptions(hlo_module_config_, target_machine_features),
          &hlo_module, &buffer_assignment,
          hlo_module_config_.debug_options()
              .xla_cpu_generate_unique_c_style_kernel_entry_points(),
          options::EnableTiledEmitter(hlo_module_config_)) {}

static Thunk::Info ThunkInfo(const HloInstruction* instruction) {
  std::string op_name(instruction->name());
  const HloModule* module = instruction->GetModule();
  std::string module_name(module->name());

  // Use the submodule name if available:
  if (std::optional<std::string> compilation_unit =
          instruction->get_frontend_attribute("compilation_unit")) {
    module_name = *compilation_unit;
    absl::StrAppend(&op_name, " (", *compilation_unit, ")");
  }

  return Thunk::Info{std::move(op_name), std::move(module_name),
                     module->unique_id()};
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitEntryComputation(
    const HloModule& module) {
  if (!module.has_schedule()) {
    return absl::InternalError("HLO module must be scheduled to emit thunks");
  }
  tsl::profiler::TraceMe trace("ThunkEmitter::EmitEntryComputation");
  ABSL_ASSIGN_OR_RETURN(ThunkSequence thunks,
                   EmitHloComputation(module.entry_computation()));
  thunks.ForEach([&](const Thunk& thunk) {
    if (thunk.kind() == Thunk::Kind::kKernel) {
      entry_kernels_.insert(std::string(
          absl::down_cast<const KernelThunkBase&>(thunk).kernel_name()));
    }
  });
  return thunks;
}

void ThunkEmitter::AddKernel(absl::string_view name,
                             llvm::orc::ThreadSafeModule module) {
  linkable_kernels_.insert(std::string(name));
  reserved_kernel_names_.insert(std::string(name));
  kernels_.push_back({name, std::move(module)});
}

absl::Status ThunkEmitter::ReserveKernelNames(const HloModule& module) {
  kernel_names_reserved_ = true;
  KernelApiIrBuilder::Options options =
      KernelApiIrBuilder::Options::FromHloModuleConfig(hlo_module_config_);
  for (const HloComputation* computation : module.computations()) {
    std::string comparator_name(computation->name());
    if (options.generate_unique_c_style_kernel_entry_points) {
      ABSL_ASSIGN_OR_RETURN(comparator_name,
                       ConvertToCName(absl::StrCat(module.name(), "_",
                                                   computation->name())));
    }
    reserved_kernel_names_.insert(std::move(comparator_name));
    for (const HloInstruction* instr : computation->instructions()) {
      ABSL_ASSIGN_OR_RETURN(std::string bare_name,
                       KernelApiIrBuilder::GetKernelName(options, instr, ""));
      reserved_kernel_names_.insert(std::move(bare_name));
      if (instr->opcode() != HloOpcode::kCall) {
        ABSL_ASSIGN_OR_RETURN(
            std::string kernel_name,
            KernelApiIrBuilder::GetKernelName(options, instr, "_kernel"));
        reserved_kernel_names_.insert(std::move(kernel_name));
      }
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<ThunkEmitter::EmittedKernel>>
ThunkEmitter::ConsumeKernels() {
  tsl::profiler::TraceMe trace("ThunkEmitter::ConsumeKernels");
  ABSL_ASSIGN_OR_RETURN(
      std::vector<KernelDefinition<LlvmKernelSource>> fusion_kernels,
      parallel_fusion_emitter_.ConsumeKernels());

  kernels_.reserve(kernels_.size() + fusion_kernels.size());
  for (KernelDefinition<LlvmKernelSource>& kernel : fusion_kernels) {
    std::string name(kernel.spec().name());
    auto source = std::move(kernel).TakeSource();
    kernels_.push_back({name, std::move(source).thread_safe_module()});
  }

  // Link nested kernels into small call kernels. A nested small call comes
  // first, so it is complete when the enclosing call links it.
  absl::flat_hash_map<std::string, const llvm::Module*> modules;
  for (EmittedKernel& kernel : kernels_) {
    TF_RET_CHECK(
        modules.emplace(kernel.kernel_name, kernel.module.getModuleUnlocked())
            .second)
        << "Duplicate kernel " << kernel.kernel_name;
  }
  for (SmallCallKernel& small_call : small_call_kernels_) {
    std::vector<ThunkSequenceKernelEmitter::KernelModule> nested;
    for (const std::string& name : small_call.nested_kernels) {
      auto it = modules.find(name);
      TF_RET_CHECK(it != modules.end()) << "Missing kernel " << name;
      nested.push_back({name, it->second});
    }
    ABSL_RETURN_IF_ERROR(ThunkSequenceKernelEmitter::LinkKernels(
        *small_call.module.getModuleUnlocked(), nested));
    TF_RET_CHECK(
        modules.emplace(small_call.name, small_call.module.getModuleUnlocked())
            .second)
        << "Duplicate kernel " << small_call.name;
  }

  // Only kernels the entry computation launches are entry points. Those used
  // only by small calls are linked into them, and those used by nothing (such
  // as the condition of a loop with a known trip count) are dropped.
  std::vector<EmittedKernel> kernels;
  for (EmittedKernel& kernel : kernels_) {
    if (entry_kernels_.contains(kernel.kernel_name)) {
      kernels.push_back(std::move(kernel));
    }
  }
  for (SmallCallKernel& small_call : small_call_kernels_) {
    if (entry_kernels_.contains(small_call.name)) {
      kernels.push_back({small_call.name, std::move(small_call.module)});
    }
  }
  kernels_.clear();
  small_call_kernels_.clear();
  return kernels;
}

absl::StatusOr<BufferAllocation::Slice> ThunkEmitter::GetAllocationSlice(
    const HloInstruction* instruction, const ShapeIndex& index) {
  return buffer_assignment_.GetUniqueSlice(instruction, index);
}

absl::StatusOr<std::shared_ptr<Resource>> ThunkEmitter::GetTokenResource(
    const HloInstruction* instruction, const ShapeIndex& index) {
  DCHECK(ShapeUtil::GetSubshape(instruction->shape(), index).IsToken());
  ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice slice,
                   GetAllocationSlice(instruction, index));
  if (auto it = token_resources_.find(slice); it != token_resources_.end()) {
    return it->second;
  }
  return token_resources_[slice] = Resource::Create(Resource::kToken);
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitHloComputation(
    const HloComputation* computation) {
  ThunkSequence thunks;

  const HloSchedule& schedule = computation->parent()->schedule();
  if (!schedule.is_computation_scheduled(computation)) {
    return absl::InternalError(
        absl::StrCat("Computation ", computation->name(),
                     " must be scheduled to emit thunks"));
  }

  const HloInstructionSequence& sequence = schedule.sequence(computation);
  for (HloInstruction* instr : sequence.instructions()) {
    ABSL_ASSIGN_OR_RETURN(ThunkSequence instr_thunks, EmitHloInstruction(instr));
    thunks.Append(std::move(instr_thunks));
  }

  return thunks;
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitHloInstruction(
    const HloInstruction* instruction) {
  if (EmitsNoThunks(*instruction)) {
    return ThunkSequence::Empty();
  }

  switch (instruction->opcode()) {
    // Call operations are simply converted to a ThunkSequence emitted from the
    // called computation and embedded into the "main" one.
    case HloOpcode::kCall:
      return EmitCallThunk(instruction);

    // Control flow thunks check predicates on the host and launch nested thunk
    // sequences for branches and loops.
    case HloOpcode::kConditional:
      return EmitConditionThunk(instruction);
    case HloOpcode::kWhile:
      return EmitWhileThunk(instruction);

    // Dimension size operations.
    case HloOpcode::kGetDimensionSize:
      return EmitGetDimensionSizeThunk(instruction);
    case HloOpcode::kSetDimensionSize:
      return EmitSetDimensionSizeThunk(instruction);

    case HloOpcode::kBatchNormGrad:
      return EmitBatchNormGradThunk(instruction);
    case HloOpcode::kBatchNormTraining:
      return EmitBatchNormTrainingThunk(instruction);

    // ReplicaId and PartitionId identify the location of the current device in
    // a logical grid of communicating devices.
    case HloOpcode::kReplicaId:
      return EmitReplicaIdThunk(instruction);
    case HloOpcode::kPartitionId:
      return EmitPartitionIdThunk(instruction);

    case HloOpcode::kAllGather:
      return EmitAllGatherThunk(instruction);
    case HloOpcode::kAllReduce:
      return EmitAllReduceThunk(instruction);
    case HloOpcode::kReduceScatter:
      return EmitReduceScatterThunk(instruction);
    case HloOpcode::kAllToAll:
      return EmitAllToAllThunk(instruction);
    case HloOpcode::kCollectivePermute:
      return EmitCollectivePermuteThunk(instruction);

    case HloOpcode::kFusion:
      if (instruction->fusion_kind() == HloInstruction::FusionKind::kCustom) {
        // Fusion must have backend config with custom fusion config.
        TF_RET_CHECK(instruction->has_backend_config())
            << "Fusion must have backend config";
        ABSL_ASSIGN_OR_RETURN(auto backend_config,
                         instruction->backend_config<BackendConfig>());
        TF_RET_CHECK(backend_config.has_fusion_config())
            << "Backend config must have fusion config";

#if XLA_ONEDNN_USE_GRAPH_API
        if (backend_config.fusion_config().kind() == kOneDnnFusionKind) {
          return EmitOneDnnFusionThunk(instruction);
        }
#endif  // XLA_ONEDNN_USE_GRAPH_API

        if (backend_config.fusion_config().kind() == kYnnFusionKind) {
          return EmitYnnFusionThunk(instruction);
        }

        return Internal("Unsupported custom fusion kind: %s",
                        backend_config.DebugString());
      }
      return EmitFusionKernelThunk(instruction);

    case HloOpcode::kRng:
      return EmitRngThunk(instruction);

    case HloOpcode::kRngBitGenerator:
      return EmitRngBitGeneratorThunk(instruction);

    case HloOpcode::kRngGetAndUpdateState:
      return EmitRngGetAndUpdateStateThunk(instruction);

    case HloOpcode::kStochasticConvert:
      return EmitStochasticConvertThunk(instruction);

    case HloOpcode::kInfeed:
      return Unimplemented("Infeed is not supported by XLA:CPU");

    case HloOpcode::kOutfeed:
      return Unimplemented("Infeed is not supported by XLA:CPU");

    case HloOpcode::kConvolution:
      return EmitConvolutionThunk(instruction);

    case HloOpcode::kCopy:
      return EmitCopyThunk(instruction);

    case HloOpcode::kDot:
      return EmitDotThunk(instruction);

    case HloOpcode::kFft:
      return EmitFftThunk(instruction);

    case HloOpcode::kTopK:
      return Unimplemented("TopK is not yet supported by XLA:CPU ThunkEmitter");

    case HloOpcode::kCustomCall:
      return EmitCustomCallThunk(instruction);

    case HloOpcode::kSort:
      return EmitSortThunk(instruction);

    default:
      return absl::UnimplementedError(absl::StrCat(
          "HLO opcode `", HloOpcodeString(instruction->opcode()),
          "` is not supported by XLA:CPU ThunkEmitter. Standalone elemental "
          "and reduction operations must be wrapped into fusions by "
          "FusionWrapper."));
  }
}

static absl::StatusOr<ReductionKind> MatchReductionKind(
    const HloComputation* computation) {
  if (auto reduction_kind = MatchReductionComputation(computation)) {
    return reduction_kind.value();
  }
  return Unimplemented("Unsupported reduction computation: %s",
                       computation->ToString());
}

template <typename CollectiveInstruction>
static absl::StatusOr<CollectiveThunk::OpParams> GetCollectiveOpParams(
    const CollectiveInstruction* instruction) {
  return CollectiveThunk::OpParams{
      /*op_id=*/instruction->unique_id(),
      /*has_channel_id=*/instruction->channel_id().has_value(),
      /*use_global_device_ids=*/instruction->use_global_device_ids(),
      /*replica_groups=*/instruction->replica_groups(),
  };
}

// TODO(ezhulenev): Figure out why AllToAll instruction does not have
// `use_global_device_ids` field and how to unify it with every other collective
// operation.
static absl::StatusOr<CollectiveThunk::OpParams> GetCollectiveOpParams(
    const HloAllToAllInstruction* instruction) {
  return CollectiveThunk::OpParams{
      /*op_id=*/instruction->unique_id(),
      /*has_channel_id=*/instruction->channel_id().has_value(),
      /*use_global_device_ids=*/std::nullopt,
      /*replica_groups=*/instruction->replica_groups(),
  };
}

// TODO(ezhulenev): Figure out why CollectivePermute instruction does not have
// `use_global_device_ids` field and how to unify it with every other collective
// operation.
static absl::StatusOr<CollectiveThunk::OpParams> GetCollectiveOpParams(
    const HloCollectivePermuteInstruction* instruction) {
  return CollectiveThunk::OpParams{
      /*op_id=*/instruction->unique_id(),
      /*has_channel_id=*/instruction->channel_id().has_value(),
      /*use_global_device_ids=*/std::nullopt,
      /*replica_groups=*/{},  // CollectivePermute does not have replica groups
  };
}

static absl::StatusOr<CollectiveThunk::OpBuffers> GetCollectiveOpBuffers(
    const HloInstruction* instruction,
    const BufferAssignment& buffer_assignment) {
  // Collect buffer slices for all operands.
  std::vector<BufferAllocation::Slice> source_buffers;
  std::vector<Shape> source_shapes;

  for (const HloInstruction* operand : instruction->operands()) {
    ABSL_ASSIGN_OR_RETURN(source_buffers.emplace_back(),
                     buffer_assignment.GetUniqueSlice(operand, {}));
    source_shapes.push_back(operand->shape());
  }

  // Collect buffer slices for all results.
  std::vector<BufferAllocation::Slice> destination_buffers;
  std::vector<Shape> destination_shapes;

  for (auto& indexed : ShapeUtil::GetLeafShapes(instruction->shape())) {
    ABSL_ASSIGN_OR_RETURN(
        destination_buffers.emplace_back(),
        buffer_assignment.GetUniqueSlice(instruction, indexed.index));
    destination_shapes.push_back(indexed.shape);
  }

  return CollectiveThunk::OpBuffers{
      /*source_buffers=*/std::move(source_buffers),
      /*source_shapes=*/std::move(source_shapes),
      /*destination_buffers=*/std::move(destination_buffers),
      /*destination_shapes=*/std::move(destination_shapes),
  };
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitAllGatherThunk(
    const HloInstruction* instruction) {
  auto* all_gather = Cast<HloAllGatherInstruction>(instruction);

  ABSL_ASSIGN_OR_RETURN(AllGatherThunk::OpParams op_params,
                   GetCollectiveOpParams(all_gather));
  ABSL_ASSIGN_OR_RETURN(AllGatherThunk::OpBuffers op_buffers,
                   GetCollectiveOpBuffers(all_gather, buffer_assignment_));
  AllGatherThunk::OpResources op_resources = {communicator_resource_};

  return ThunkSequence::Of<AllGatherThunk>(
      ThunkInfo(all_gather), std::move(op_params), std::move(op_buffers),
      std::move(op_resources));
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitAllReduceThunk(
    const HloInstruction* instruction) {
  auto* all_reduce = Cast<HloAllReduceInstruction>(instruction);

  ABSL_ASSIGN_OR_RETURN(ReductionKind reduction_kind,
                   MatchReductionKind(all_reduce->to_apply()));
  ABSL_ASSIGN_OR_RETURN(AllReduceThunk::OpParams op_params,
                   GetCollectiveOpParams(all_reduce));
  ABSL_ASSIGN_OR_RETURN(AllReduceThunk::OpBuffers op_buffers,
                   GetCollectiveOpBuffers(all_reduce, buffer_assignment_));
  AllReduceThunk::OpResources op_resources = {communicator_resource_};

  bool single_replica = hlo_module_config_.replica_count() == 1 &&
                        hlo_module_config_.num_partitions() == 1;

  return ThunkSequence::Of<AllReduceThunk>(
      ThunkInfo(all_reduce), reduction_kind, std::move(op_params),
      std::move(op_buffers), std::move(op_resources), single_replica);
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitAllToAllThunk(
    const HloInstruction* instruction) {
  auto* all_to_all = Cast<HloAllToAllInstruction>(instruction);

  ABSL_ASSIGN_OR_RETURN(AllToAllThunk::OpParams op_params,
                   GetCollectiveOpParams(all_to_all));
  ABSL_ASSIGN_OR_RETURN(AllToAllThunk::OpBuffers op_buffers,
                   GetCollectiveOpBuffers(all_to_all, buffer_assignment_));
  AllToAllThunk::OpResources op_resources = {communicator_resource_};

  return ThunkSequence::Of<AllToAllThunk>(
      ThunkInfo(all_to_all), std::move(op_params), std::move(op_buffers),
      std::move(op_resources));
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitCollectivePermuteThunk(
    const HloInstruction* instruction) {
  auto* collective_permute = Cast<HloCollectivePermuteInstruction>(instruction);

  ABSL_ASSIGN_OR_RETURN(CollectivePermuteThunk::OpParams op_params,
                   GetCollectiveOpParams(collective_permute));
  ABSL_ASSIGN_OR_RETURN(
      CollectivePermuteThunk::OpBuffers op_buffers,
      GetCollectiveOpBuffers(collective_permute, buffer_assignment_));
  CollectivePermuteThunk::OpResources op_resources = {communicator_resource_};

  return ThunkSequence::Of<CollectivePermuteThunk>(
      ThunkInfo(collective_permute), std::move(op_params),
      std::move(op_buffers), std::move(op_resources),
      collective_permute->source_target_pairs());
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitReduceScatterThunk(
    const HloInstruction* instruction) {
  auto* reduce_scatter = Cast<HloReduceScatterInstruction>(instruction);

  ABSL_ASSIGN_OR_RETURN(ReductionKind reduction_kind,
                   MatchReductionKind(reduce_scatter->to_apply()));
  ABSL_ASSIGN_OR_RETURN(ReduceScatterThunk::OpParams op_params,
                   GetCollectiveOpParams(reduce_scatter));
  ABSL_ASSIGN_OR_RETURN(ReduceScatterThunk::OpBuffers op_buffers,
                   GetCollectiveOpBuffers(reduce_scatter, buffer_assignment_));
  ReduceScatterThunk::OpResources op_resources = {communicator_resource_};

  return ThunkSequence::Of<ReduceScatterThunk>(
      ThunkInfo(reduce_scatter), reduction_kind, std::move(op_params),
      std::move(op_buffers), std::move(op_resources));
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitCallThunk(
    const HloInstruction* instruction) {
  if (instruction->get_frontend_attribute("xla_cpu_small_call") == "true") {
    return EmitSmallCallThunk(instruction);
  }
  ABSL_ASSIGN_OR_RETURN(ThunkSequence called_sequence,
                   EmitHloComputation(instruction->to_apply()));
  return ThunkSequence::Of<CallThunk>(ThunkInfo(instruction),
                                      std::move(called_sequence));
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitSmallCallThunk(
    const HloInstruction* instruction) {
  ABSL_ASSIGN_OR_RETURN(ComputationKernelArguments arguments,
                   ComputationKernelArguments::Create(*instruction->to_apply(),
                                                      buffer_assignment_));

  // Hoisted loops are often clones of each other, so compile each distinct
  // kernel once. The prefix keeps keys apart from fusion fingerprints.
  std::string cache_key = absl::StrCat("small_call:", arguments.fingerprint());
  if (auto it = kernel_spec_cache_.find(cache_key);
      it != kernel_spec_cache_.end()) {
    const KernelSpec& cached_spec = it->second;
    VLOG(1) << "Reusing kernel: " << cached_spec.name()
            << " for call: " << instruction->name();
    // Kernel parameters are positional, matching the order of `arguments`.
    KernelSpec kernel_spec(cached_spec.name(), cached_spec.work_dimensions(),
                           arguments.arguments(), arguments.results(),
                           cached_spec.invariant_arguments());
    return MakeKernelThunkSequence(instruction, kernel_spec,
                                   /*min_alignment=*/MinAlign());
  }

  ABSL_ASSIGN_OR_RETURN(ThunkSequence thunks,
                   EmitHloComputation(instruction->to_apply()));

  if (Decision decision = ThunkSequenceKernelEmitter::CanEmit(
          thunks, linkable_kernels_, arguments.arguments(),
          arguments.results());
      decision.IsForbidden()) {
    VLOG(1) << "Emitting small call " << instruction->name()
            << " as a call thunk: " << decision.Explain();
    return ThunkSequence::Of<CallThunk>(ThunkInfo(instruction),
                                        std::move(thunks));
  }

  const int64_t max_parallelism =
      hlo_module_config_.intra_op_parallelism_threads() > 0
          ? hlo_module_config_.intra_op_parallelism_threads()
          : tsl::port::NumSchedulableCPUs();
  if (!options_.is_aot_compilation && max_parallelism > 1) {
    if (Decision decision = CheckSmallCallParallelism(thunks);
        decision.IsForbidden()) {
      VLOG(1) << "Emitting small call " << instruction->name()
              << " as a call thunk: " << decision.Explain();
      return ThunkSequence::Of<CallThunk>(ThunkInfo(instruction),
                                          std::move(thunks));
    }
  }

  std::vector<std::string> nested_kernels;
  absl::flat_hash_set<std::string> seen;
  thunks.ForEach([&](const Thunk& thunk) {
    if (thunk.kind() == Thunk::Kind::kKernel) {
      std::string name(
          absl::down_cast<const KernelThunkBase&>(thunk).kernel_name());
      if (seen.insert(name).second) {
        nested_kernels.push_back(std::move(name));
      }
    }
  });

  if (!kernel_names_reserved_) {
    ABSL_RETURN_IF_ERROR(ReserveKernelNames(*instruction->GetModule()));
  }
  KernelApiIrBuilder::Options options =
      KernelApiIrBuilder::Options::FromHloModuleConfig(hlo_module_config_);
  ABSL_ASSIGN_OR_RETURN(std::string base_name, KernelApiIrBuilder::GetKernelName(
                                              options, instruction, "_kernel"));
  std::string name = base_name;
  for (int64_t suffix = 1; !reserved_kernel_names_.insert(name).second;
       ++suffix) {
    name = absl::StrCat(base_name, "_", suffix);
  }
  ThunkSequenceKernelEmitter emitter(
      name,
      BuildModuleMemoryRegionName("thunk_sequence_kernel_emitter", instruction),
      arguments.arguments(), arguments.results(), &thunks,
      &target_machine_features_, options);
  ABSL_ASSIGN_OR_RETURN(KernelDefinition kernel_definition,
                   emitter.EmitKernelDefinition());

  KernelSpec kernel_spec = kernel_definition.spec();
  small_call_kernels_.push_back(
      {std::string(kernel_spec.name()),
       std::move(kernel_definition).TakeSource().thread_safe_module(),
       std::move(nested_kernels)});
  linkable_kernels_.insert(std::string(kernel_spec.name()));
  kernel_spec_cache_.insert({std::move(cache_key), kernel_spec});

  return MakeKernelThunkSequence(instruction, kernel_spec,
                                 /*min_alignment=*/MinAlign());
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitGetDimensionSizeThunk(
    const HloInstruction* instruction) {
  return Unimplemented("GetDimensionSize should be rewritten for CPU.");
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitSetDimensionSizeThunk(
    const HloInstruction* instruction) {
  return Unimplemented("SetDimensionSize should be rewritten for CPU.");
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitBatchNormGradThunk(
    const HloInstruction* instruction) {
  return Unimplemented("BatchNormGrad should be rewritten for CPU.");
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitBatchNormTrainingThunk(
    const HloInstruction* instruction) {
  return Unimplemented("BatchNormTraining should be rewritten for CPU.");
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitConvolutionThunk(
    const HloInstruction* instruction) {
  // NOTE: The following code (along with TODOs and comments) partially
  // duplicates IrEmitter::HandleConvolution. This duplication is temporary,
  // as IrEmitter will be removed when we switch to thunks runtime.
  const HloInstruction* input = instruction->operand(0);
  const HloInstruction* kernel = instruction->operand(1);

  ABSL_RETURN_IF_ERROR(ElementTypesSameAndSupported(
      /*instruction=*/*instruction, /*operands=*/{input, kernel},
      /*supported_types=*/
      {PRED, S8, U8, S16, U16, S32, U32, S64, U64, F16, F32, F64, C64, C128}));

  if (CanUseEigenConvolution(*instruction, target_machine_features_)) {
    const Shape& input_shape = input->shape();
    const Shape& kernel_shape = kernel->shape();
    const Shape& output_shape = instruction->shape();

    ABSL_ASSIGN_OR_RETURN(auto input_buffer, GetAllocationSlice(input));

    ABSL_ASSIGN_OR_RETURN(auto kernel_buffer, GetAllocationSlice(kernel));

    ABSL_ASSIGN_OR_RETURN(auto output_buffer, GetAllocationSlice(instruction));

    ConvolutionThunk::Options options;
    return ThunkSequence::Of<ConvolutionThunk>(
        ThunkInfo(instruction), options, input_buffer, input_shape,
        kernel_buffer, kernel_shape, output_buffer, output_shape,
        instruction->convolution_dimension_numbers(), instruction->window(),
        instruction->feature_group_count());
  }

  return Unimplemented("Unoptimized convolution is not supported");
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitCopyThunk(
    const HloInstruction* instruction) {
  const HloInstruction* source = instruction->operand(0);
  ABSL_ASSIGN_OR_RETURN(auto source_buffer, GetAllocationSlice(source));
  ABSL_ASSIGN_OR_RETURN(auto destination_buffer, GetAllocationSlice(instruction));
  return ThunkSequence::Of<CopyThunk>(ThunkInfo(instruction), source_buffer,
                                      source->shape(), destination_buffer,
                                      instruction->shape());
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitFusionKernelThunk(
    const HloInstruction* instruction) {
  auto* fusion = Cast<HloFusionInstruction>(instruction);

  if (FusionRoutesToMlirEmitter(fusion)) {
    ABSL_ASSIGN_OR_RETURN(std::string fingerprint,
                     GetFusionFingerprint(*fusion, buffer_assignment_,
                                          GetDefaultBufferAlignment()));
    if (const auto itr = kernel_spec_cache_.find(fingerprint);
        itr != kernel_spec_cache_.end()) {
      const auto& kernel_spec = itr->second;
      VLOG(1) << "Reusing kernel: " << kernel_spec.name()
              << " for fusion: " << fusion->name();
      VLOG(3) << "Fingerprint: " << fingerprint;
      ABSL_ASSIGN_OR_RETURN(auto new_kernel_spec,
                       emitters::GetKernelSpec(kernel_spec.name(), *fusion,
                                               &buffer_assignment_,
                                               kernel_spec.work_dimensions()));
      return MakeKernelThunkSequence(instruction, new_kernel_spec,
                                     /*min_alignment=*/MinAlign());
    }

    ABSL_ASSIGN_OR_RETURN(KernelSpec kernel_spec,
                     parallel_fusion_emitter_.AddFusion(fusion));

    linkable_kernels_.insert(std::string(kernel_spec.name()));
    kernel_spec_cache_.insert({fingerprint, kernel_spec});

    return MakeKernelThunkSequence(instruction, std::move(kernel_spec),
                                   /*min_alignment=*/MinAlign());
  }

  return Unimplemented("Unsupported fusion instruction: %s",
                       fusion->ToString());
}

bool FusionRoutesToMlirEmitter(const HloFusionInstruction* fusion) {
  if (fusion->fused_expression_root()->opcode() == HloOpcode::kScatter) {
    return true;
  }
  // Output fusions are add(dot, addend) fusions created by
  // CpuInstructionFusion. They are emitted like loop fusions.
  return fusion->fusion_kind() == HloFusionInstruction::FusionKind::kLoop ||
         fusion->fusion_kind() == HloFusionInstruction::FusionKind::kOutput;
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitRngThunk(
    const HloInstruction* instruction) {
  return Unimplemented("Rng should be expanded for CPU.");
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitRngBitGeneratorThunk(
    const HloInstruction* instruction) {
  return Unimplemented("RngBitGenerator should be expanded for CPU.");
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitRngGetAndUpdateStateThunk(
    const HloInstruction* instruction) {
  ABSL_ASSIGN_OR_RETURN(auto state_buffer, GetAllocationSlice(instruction));
  auto* rng_state = Cast<HloRngGetAndUpdateStateInstruction>(instruction);
  return ThunkSequence::Of<RngGetAndUpdateStateThunk>(
      ThunkInfo(instruction), state_buffer, rng_state->delta(), rng_state_);
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitRngSeedThunk(
    const HloInstruction* instruction) {
  ABSL_ASSIGN_OR_RETURN(auto seed_buffer, GetAllocationSlice(instruction));
  return ThunkSequence::Of<RngSeedThunk>(ThunkInfo(instruction), seed_buffer);
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitStochasticConvertThunk(
    const HloInstruction* instruction) {
  return Unimplemented("StochasticConvert should be decomposed for CPU.");
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitInfeedThunk(
    const HloInstruction* instruction) {
  auto* infeed = Cast<HloInfeedInstruction>(instruction);
  const Shape& infeed_shape = infeed->infeed_shape();

  // Collect buffer allocation slices corresponding to data buffers produced
  // by the infeed instruction;
  std::vector<InfeedThunk::InfeedBuffer> infeed_buffers;
  for (auto& infeed_leaf : ShapeUtil::GetLeafShapes(infeed_shape)) {
    infeed_leaf.index.push_front(0);  // prepend infeed tuple index

    ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice infeed_slice,
                     GetAllocationSlice(infeed, infeed_leaf.index));

    infeed_buffers.push_back(InfeedThunk::InfeedBuffer{
        infeed_slice,
        infeed_leaf.shape,
    });
  }

  // Collect resources for consumed and produced tokens.
  InfeedThunk::InfeedResources infeed_resources;
  ABSL_ASSIGN_OR_RETURN(infeed_resources.consume_token,
                   GetTokenResource(infeed->operand(0)));
  ABSL_ASSIGN_OR_RETURN(infeed_resources.produce_token,
                   GetTokenResource(infeed, {1}));

  return ThunkSequence::Of<InfeedThunk>(ThunkInfo(instruction), infeed_buffers,
                                        std::move(infeed_resources));
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitOutfeedThunk(
    const HloInstruction* instruction) {
  auto* outfeed = Cast<HloOutfeedInstruction>(instruction);
  const Shape& outfeed_shape = outfeed->outfeed_shape();

  // Collect buffer allocation slices corresponding to data buffers fed into
  // the outfeed instruction as first operand.
  std::vector<OutfeedThunk::OutfeedBuffer> outfeed_buffers;
  for (auto& outfeed_leaf : ShapeUtil::GetLeafShapes(outfeed_shape)) {
    ABSL_ASSIGN_OR_RETURN(
        BufferAllocation::Slice outfeed_slice,
        GetAllocationSlice(outfeed->operand(0), outfeed_leaf.index));

    outfeed_buffers.push_back(OutfeedThunk::OutfeedBuffer{
        outfeed_slice,
        outfeed_leaf.shape,
    });
  }

  // Collect resources for consumed and produced tokens.
  OutfeedThunk::OutfeedResources outfeed_resources;
  ABSL_ASSIGN_OR_RETURN(outfeed_resources.consume_token,
                   GetTokenResource(outfeed->operand(1)));
  ABSL_ASSIGN_OR_RETURN(outfeed_resources.produce_token, GetTokenResource(outfeed));

  return ThunkSequence::Of<OutfeedThunk>(
      ThunkInfo(instruction), outfeed_buffers, std::move(outfeed_resources));
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitConditionThunk(
    const HloInstruction* instruction) {
  std::vector<ThunkSequence> branches;
  ABSL_ASSIGN_OR_RETURN(auto branch_index_buffer,
                   GetAllocationSlice(instruction->operand(0)));

  for (HloComputation* branch : instruction->branch_computations()) {
    ABSL_ASSIGN_OR_RETURN(branches.emplace_back(), EmitHloComputation(branch));
  }

  return ThunkSequence::Of<ConditionalThunk>(
      ThunkInfo(instruction), branch_index_buffer, std::move(branches));
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitWhileThunk(
    const HloInstruction* instruction) {
  HloInstruction* cond = instruction->while_condition()->root_instruction();
  ABSL_ASSIGN_OR_RETURN(auto cond_buffer, GetAllocationSlice(cond));

  ABSL_ASSIGN_OR_RETURN(ThunkSequence cond_thunk,
                   EmitHloComputation(instruction->while_condition()));
  ABSL_ASSIGN_OR_RETURN(ThunkSequence body_thunk,
                   EmitHloComputation(instruction->while_body()));

  // Check if while loop has a statically known trip count.
  ABSL_ASSIGN_OR_RETURN(auto loop_config,
                   instruction->backend_config<xla::WhileLoopBackendConfig>());

  std::optional<int64_t> trip_count;
  if (loop_config.has_known_trip_count()) {
    trip_count = loop_config.known_trip_count().n();
  }

  return ThunkSequence::Of<WhileThunk>(ThunkInfo(instruction), cond_buffer,
                                       std::move(cond_thunk),
                                       std::move(body_thunk), trip_count);
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitDotThunk(
    const HloInstruction* instruction) {
  const HloInstruction* lhs = instruction->operand(0);
  const HloInstruction* rhs = instruction->operand(1);

  ABSL_RETURN_IF_ERROR(
      ElementTypesSameAndSupported(*instruction, /*operands=*/{lhs, rhs},
                                   /*supported_types=*/
                                   {PRED, S8, U8, S16, U16, S32, U32, S64, U64,
                                    BF16, F16, F32, F64, C64, C128}));

  const DotDimensionNumbers& dnums = instruction->dot_dimension_numbers();
  if (dnums.lhs_contracting_dimensions_size() != 1) {
    return Unimplemented(
        "Dot with multiple contracting dimensions is not implemented.");
  }

  DotImplementationStrategy strategy = GetDotImplementationStrategy(
      hlo_module_config_, *instruction, target_machine_features_,
      /*allow_runtime_calls=*/true);

  switch (strategy) {
    // Code-generated dots must be wrapped into fusions by FusionWrapper.
    case DotImplementationStrategy::kNaiveLlvmIr:
    case DotImplementationStrategy::kTiledLlvmIrGemm:
    case DotImplementationStrategy::kTiledLlvmIrGemv:
      return Internal(
          "Dot %s must be wrapped into a fusion by FusionWrapper to be "
          "emitted by the fusion emitter.",
          instruction->name());

    // Emit DotThunk implementing dot instruction as a library call.
    case DotImplementationStrategy::kEigen: {
      ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice lhs_slice,
                       GetAllocationSlice(lhs));
      ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice rhs_slice,
                       GetAllocationSlice(rhs));
      ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice out_slice,
                       GetAllocationSlice(instruction));

      return ThunkSequence::Of<DotThunk>(
          ThunkInfo(instruction), dnums, lhs_slice, lhs->shape(), rhs_slice,
          rhs->shape(), out_slice, instruction->shape());
    }
  }
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitTopKThunk(
    const HloCustomCallInstruction* custom_call) {
  const auto& result_shape = custom_call->shape();
  const HloInstruction* input = custom_call->operand(0);
  TF_RET_CHECK(input->shape().element_type() == F32)
      << "TopK expects F32 data type for input";
  TF_RET_CHECK(LayoutUtil::IsMonotonicWithDim0Major(
      result_shape.tuple_shapes(0).layout()))
      << custom_call->ToString();
  TF_RET_CHECK(LayoutUtil::IsMonotonicWithDim0Major(
      result_shape.tuple_shapes(1).layout()))
      << custom_call->ToString();
  TF_RET_CHECK(LayoutUtil::IsMonotonicWithDim0Major(input->shape().layout()))
      << custom_call->ToString();

  // Deduce parameters from the result shape and operand shape
  const int64_t input_size = input->shape().dimensions().back();
  const bool has_batch = result_shape.tuple_shapes(0).dimensions().size() == 2;
  const int64_t batch_size =
      has_batch ? result_shape.tuple_shapes(0).dimensions(0) : 1;
  const int64_t k = result_shape.tuple_shapes(0).dimensions().back();

  ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice values_slice,
                   GetAllocationSlice(input));
  ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice indices_slice,
                   GetAllocationSlice(custom_call, {0}));
  ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice output_slice,
                   GetAllocationSlice(custom_call, {1}));
  return ThunkSequence::Of<TopKThunk>(ThunkInfo(custom_call), values_slice,
                                      indices_slice, output_slice, batch_size,
                                      input_size, k);
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitReplicaIdThunk(
    const HloInstruction* instruction) {
  ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice replica_id_buffer,
                   GetAllocationSlice(instruction));
  return ThunkSequence::Of<ReplicaIdThunk>(ThunkInfo(instruction),
                                           replica_id_buffer);
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitPartitionIdThunk(
    const HloInstruction* instruction) {
  ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice partition_id_buffer,
                   GetAllocationSlice(instruction));
  return ThunkSequence::Of<PartitionIdThunk>(ThunkInfo(instruction),
                                             partition_id_buffer);
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitFftThunk(
    const HloInstruction* instruction) {
  ABSL_RETURN_IF_ERROR(ElementTypesSameAndSupported(
      /*instruction=*/*instruction, /*operands=*/{instruction->operands()},
      /*supported_types=*/{F32, F64, C64, C128}));
  ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice arg_slice,
                   GetAllocationSlice(instruction->operand(0)));
  ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice dest_slice,
                   GetAllocationSlice(instruction));
  return ThunkSequence::Of<FftThunk>(
      /*info=*/ThunkInfo(instruction),
      /*is_multi_thread_eigen=*/
      hlo_module_config_.debug_options().xla_cpu_multi_thread_eigen(),
      /*fft_type=*/instruction->fft_type(),
      /*fft_length=*/instruction->fft_length(),
      /*input_buffer=*/arg_slice,
      /*input_shape=*/instruction->operand(0)->shape(),
      /*output_buffer=*/dest_slice,
      /*output_shape=*/instruction->shape());
}

// Generic helper to collect argument/result slices for different OpBuffers
template <typename OpBuffers>
static absl::StatusOr<OpBuffers> GetOpBuffers(
    const HloInstruction* instruction,
    const BufferAssignment& buffer_assignment) {
  // Collect buffer slices for all operands.
  std::vector<BufferAllocation::Slice> arguments_buffers;
  std::vector<Shape> arguments_shapes;
  for (HloInstruction* operand : instruction->operands()) {
    for (auto& indexed : ShapeUtil::GetLeafShapes(operand->shape())) {
      ABSL_ASSIGN_OR_RETURN(
          arguments_buffers.emplace_back(),
          buffer_assignment.GetUniqueSlice(operand, indexed.index));
      arguments_shapes.push_back(indexed.shape);
    }
  }

  // Collect buffer slices for all results.
  std::vector<BufferAllocation::Slice> results_buffers;
  std::vector<Shape> results_shapes;
  for (auto& indexed : ShapeUtil::GetLeafShapes(instruction->shape())) {
    ABSL_ASSIGN_OR_RETURN(
        results_buffers.emplace_back(),
        buffer_assignment.GetUniqueSlice(instruction, indexed.index));
    results_shapes.push_back(indexed.shape);
  }

  return OpBuffers{
      /*arguments_buffers=*/std::move(arguments_buffers),
      /*arguments_shapes=*/std::move(arguments_shapes),
      /*results_buffers=*/std::move(results_buffers),
      /*results_shapes=*/std::move(results_shapes),
      /*is_tuple_result=*/instruction->shape().IsTuple(),
  };
}

#ifdef XLA_ONEDNN
absl::StatusOr<ThunkSequence> ThunkEmitter::EmitOneDnnOpThunk(
    const HloInstruction* instruction) {
  auto custom_call = Cast<HloCustomCallInstruction>(instruction);
  auto custom_call_target = custom_call->custom_call_target();
  auto backend_config = custom_call->backend_config<BackendConfig>();

  OneDnnOpThunk::OneDnnOpConfig config;
  if (custom_call_target == "__onednn$matmul") {
    config = backend_config->onednn_matmul_config();
  } else if (custom_call_target == "__onednn$convolution") {
    config = backend_config->onednn_conv_config();
  } else if (custom_call_target == "__onednn$layernorm") {
    config = backend_config->onednn_layer_norm_config();
  } else if (custom_call_target == "__onednn$softmax") {
    config = backend_config->onednn_softmax_config();
  } else {
    return Unimplemented(
        "Custom call target %s is not supported in thunk runtime",
        custom_call_target);
  }

  ABSL_ASSIGN_OR_RETURN(auto op_buffers, GetOpBuffers<OneDnnOpThunk::OpBuffers>(
                                        instruction, buffer_assignment_));
  return ThunkSequence::Of<OneDnnOpThunk>(
      custom_call_target, ThunkInfo(custom_call), op_buffers, config);
}
#endif  // XLA_ONEDNN

static bool IsValidCustomCallApiVersion(CustomCallApiVersion api_version) {
  switch (api_version) {
    case CustomCallApiVersion::API_VERSION_ORIGINAL:
    case CustomCallApiVersion::API_VERSION_STATUS_RETURNING:
    case CustomCallApiVersion::API_VERSION_STATUS_RETURNING_UNIFIED:
    case CustomCallApiVersion::API_VERSION_TYPED_FFI:
      return true;
    default:
      return false;
  }
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitCustomCallThunk(
    const HloInstruction* instruction) {
  auto custom_call = Cast<HloCustomCallInstruction>(instruction);

  auto custom_call_target = custom_call->custom_call_target();
  if (custom_call_target == kPinCustomCallTarget ||
      custom_call_target == kUnpinCustomCallTarget ||
      custom_call_target == kCreateBufferCustomCallTarget) {
    return ThunkSequence::Empty();
  }
  if (custom_call_target == "PadToStatic") {
    return EmitPadToStaticThunk(instruction);
  }
  if (custom_call_target == "TopK") {
    return EmitTopKThunk(custom_call);
  } else if (custom_call_target == "SliceToDynamic") {
    return EmitSliceToDynamicThunk(instruction);
  } else if (custom_call_target == "GetRngSeed") {
    return EmitRngSeedThunk(instruction);
  } else if (absl::StartsWith(custom_call->custom_call_target(), "__onednn$")) {
#ifdef XLA_ONEDNN
    return EmitOneDnnOpThunk(instruction);
#else
    return Unimplemented("XLA is not built with oneDNN.");
#endif  // XLA_ONEDNN
  }

  // Check the API version.
  auto version = custom_call->api_version();
  if (!IsValidCustomCallApiVersion(version)) {
    return InvalidArgument(
        "Unknown custom-call API version enum value: %d (%s)", version,
        CustomCallApiVersion_Name(version));
  }

  // Get backend config and buffer assignments.
  auto backend_config = custom_call->backend_config<BackendConfig>();
  if (!backend_config.ok()) {
    VLOG(3) << "Unable to parse backend config for custom call: "
            << backend_config.status().message() << "\n"
            << "Fall back to parse the opaque str.";
  }
  auto& backend_config_str =
      !backend_config.ok()
          ? custom_call->opaque()
          : ((version == API_VERSION_TYPED_FFI)
                 ? backend_config->custom_call_config().attributes()
                 : backend_config->custom_call_config().opaque());
  ABSL_ASSIGN_OR_RETURN(auto op_buffers, GetOpBuffers<CustomCallThunk::OpBuffers>(
                                        instruction, buffer_assignment_));

  absl::StatusOr<std::unique_ptr<CustomCallThunk>> custom_call_thunk =
      CustomCallThunk::Create(ThunkInfo(instruction), custom_call_target,
                              op_buffers, backend_config_str, version);

  if (custom_call_thunk.ok()) {
    ThunkSequence thunks;
    thunks.push_back(std::move(*custom_call_thunk));
    return thunks;
  }
  if (hlo_module_config_.debug_options().xla_cpu_mock_custom_calls()) {
    // xla_cpu_mock_custom_calls=true means we won't emit thunks for custom
    // call targets that couldn't be found.
    return ThunkSequence::Empty();
  }
  return custom_call_thunk.status();
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitPadToStaticThunk(
    const HloInstruction* instruction) {
  PadToStaticKernelEmitter emitter(
      *mlir_context_, instruction, &buffer_assignment_,
      hlo_module_config_.debug_options()
          .xla_cpu_generate_unique_c_style_kernel_entry_points());
  ABSL_ASSIGN_OR_RETURN(KernelDefinition<MlirKernelSource> mlir_kernel,
                   emitter.EmitKernelDefinition());
  KernelSpec kernel_spec = mlir_kernel.spec();
  ABSL_ASSIGN_OR_RETURN(
      LlvmKernelSource llvm_source,
      fusion_compiler_.Compile(std::move(mlir_kernel).TakeSource()));
  AddKernel(kernel_spec.name(), std::move(llvm_source).thread_safe_module());
  return MakeKernelThunkSequence(instruction, std::move(kernel_spec),
                                 /*min_alignment=*/MinAlign());
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitSliceToDynamicThunk(
    const HloInstruction* instruction) {
  SliceToDynamicKernelEmitter emitter(
      *mlir_context_, instruction, &buffer_assignment_,
      hlo_module_config_.debug_options()
          .xla_cpu_generate_unique_c_style_kernel_entry_points());
  ABSL_ASSIGN_OR_RETURN(KernelDefinition<MlirKernelSource> mlir_kernel,
                   emitter.EmitKernelDefinition());
  KernelSpec kernel_spec = mlir_kernel.spec();
  ABSL_ASSIGN_OR_RETURN(
      LlvmKernelSource llvm_source,
      fusion_compiler_.Compile(std::move(mlir_kernel).TakeSource()));
  AddKernel(kernel_spec.name(), std::move(llvm_source).thread_safe_module());
  return MakeKernelThunkSequence(instruction, std::move(kernel_spec),
                                 /*min_alignment=*/MinAlign());
}

// Parse the sort instruction and comparator to determine the sort direction if
// it is supported by SortThunk's SortDirection fast path.
std::optional<SortThunk::SortDirection> ThunkEmitter::MatchSortDirection(
    const HloSortInstruction* sort) {
  if (sort->operand_count() != 1 && sort->operand_count() != 2) {
    return std::nullopt;
  }

  PrimitiveType key_type = sort->operand(0)->shape().element_type();
  if (!SortThunk::IsSupportedKeyType(key_type)) {
    return std::nullopt;
  }

  if (sort->operand_count() == 2) {
    PrimitiveType val_type = sort->operand(1)->shape().element_type();
    if (!primitive_util::IsArrayType(val_type)) {
      return std::nullopt;
    }
    int val_bit_width = primitive_util::BitWidth(val_type);
    if (val_bit_width != 8 && val_bit_width != 16 && val_bit_width != 32 &&
        val_bit_width != 64) {
      return std::nullopt;
    }

    const Shape& shape = sort->operand(0)->shape();
    int64_t rank = shape.dimensions().size();
    int64_t sort_dimension = sort->sort_dimension() >= 0
                                 ? sort->sort_dimension()
                                 : rank + sort->sort_dimension();
    if (sort_dimension < 0 || sort_dimension >= rank) {
      return std::nullopt;
    }
    // CpuLayoutAssignment always assigns descending (row-major) layout to sort
    // operands, so logical dimensions match physical dimensions.
    absl::Span<const int64_t> dimensions = shape.dimensions();
    int64_t sort_dim_size = dimensions[sort_dimension];
    bool is_strided_sort =
        absl::c_any_of(dimensions.subspan(sort_dimension + 1),
                       [](int64_t dim) { return dim != 1; });
    if (is_strided_sort && sort_dim_size > SortThunk::kMaxSortDimSize) {
      return std::nullopt;
    }
  }

  const HloComputation* hlo_comparator = sort->to_apply();
  if (hlo_comparator->num_parameters() != sort->operand_count() * 2) {
    return std::nullopt;
  }

  const HloInstruction* root = hlo_comparator->root_instruction();
  const auto* compare = DynCast<HloCompareInstruction>(root);
  if (compare == nullptr ||
      compare->comparison_direction() == ComparisonDirection::kEq ||
      compare->comparison_direction() == ComparisonDirection::kNe) {
    return std::nullopt;
  }

  int64_t index0 = -1;
  int64_t index1 = -1;

  auto [simple_idx0, simple_idx1] = MatchSimpleSortComparator(compare);
  if (simple_idx0 != -1 && simple_idx1 != -1) {
    // For simple parameter comparisons:
    // If the comparison is explicitly TOTALORDER on floating point types, do
    // not map to the inlined NumPy comparator because raw TotalOrder
    // distinguishes -0.0 < +0.0 and sorts -NaN first.
    // Standard float comparisons (kPartial order) are mapped to the NumPy
    // comparator to guarantee strict weak ordering for NaNs.
    if (compare->order() == ComparisonOrder::kTotal &&
        primitive_util::IsFloatingPointType(
            compare->operand(0)->shape().element_type())) {
      return std::nullopt;
    }
    index0 = simple_idx0;
    index1 = simple_idx1;
  } else {
    auto [numpy_idx0, numpy_idx1] = MatchNumpySortComparator(compare);
    if (numpy_idx0 != -1 && numpy_idx1 != -1) {
      index0 = numpy_idx0;
      index1 = numpy_idx1;
    } else {
      return std::nullopt;
    }
  }

  const bool expected_param_order = (index0 == 0 && index1 == 1);
  const bool reverse_param_order = (index0 == 1 && index1 == 0);
  if (!expected_param_order && !reverse_param_order) {
    return std::nullopt;
  }

  switch (compare->comparison_direction()) {
    case ComparisonDirection::kGt:
    case ComparisonDirection::kGe:
      return (expected_param_order) ? SortThunk::SortDirection::kDescending
                                    : SortThunk::SortDirection::kAscending;
    case ComparisonDirection::kLt:
    case ComparisonDirection::kLe:
      return (expected_param_order) ? SortThunk::SortDirection::kAscending
                                    : SortThunk::SortDirection::kDescending;
    default:
      return std::nullopt;
  }
}

absl::StatusOr<std::string> ThunkEmitter::EmitSortComparator(
    const HloComputation* comparator) {
  if (auto it = comparator_names_.find(comparator);
      it != comparator_names_.end()) {
    return it->second;
  }

  std::string comparator_name(comparator->name());
  if (hlo_module_config_.debug_options()
          .xla_cpu_generate_unique_c_style_kernel_entry_points()) {
    ABSL_ASSIGN_OR_RETURN(comparator_name,
                     ConvertToCName(absl::StrCat(comparator->parent()->name(),
                                                 "_", comparator->name())));
  }

  ABSL_ASSIGN_OR_RETURN(
      MlirKernelSource mlir_source,
      cpu::EmitSortComparator(*mlir_context_, *comparator, comparator_name));
  ABSL_ASSIGN_OR_RETURN(LlvmKernelSource llvm_source,
                   fusion_compiler_.Compile(std::move(mlir_source)));

  comparators_.emplace_back(comparator_name,
                            std::move(llvm_source).thread_safe_module());
  comparator_names_.emplace(comparator, comparator_name);
  return comparator_name;
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitSortThunk(
    const HloInstruction* instruction) {
  auto* sort = Cast<HloSortInstruction>(instruction);

  HloComputation* hlocomparator = sort->to_apply();

  const std::optional<SortThunk::SortDirection> direction =
      MatchSortDirection(sort);

  ABSL_ASSIGN_OR_RETURN(std::string comparator_name,
                   EmitSortComparator(hlocomparator));
  std::vector<ShapedSlice> arg_slices;
  std::vector<ShapedSlice> result_slices;
  auto add_buffers = [&](std::vector<ShapedSlice>& buffers,
                         const HloInstruction* instr) -> absl::Status {
    for (const auto& indexed : ShapeUtil::GetLeafShapes(instr->shape())) {
      ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice slice,
                       GetAllocationSlice(instr, indexed.index));
      buffers.push_back({slice, indexed.shape});
    }
    return absl::OkStatus();
  };
  for (HloInstruction* operand : sort->operands()) {
    ABSL_RETURN_IF_ERROR(add_buffers(arg_slices, operand));
  }
  ABSL_RETURN_IF_ERROR(add_buffers(result_slices, sort));

  if (arg_slices.size() != result_slices.size()) {
    return Internal(
        "Sort operation expects the same number of operands and results");
  }

  ThunkSequence thunks;

  std::vector<SortThunk::Input> inputs;
  inputs.reserve(sort->operand_count());

  for (size_t i = 0; i < sort->operand_count(); ++i) {
    const Shape& shape = sort->operand(i)->shape();

    const ShapedSlice& arg = arg_slices[i];
    const ShapedSlice& result = result_slices[i];

    // Copy argument to result if they are not the same buffer.
    if (arg != result) {
      ABSL_ASSIGN_OR_RETURN(thunks.emplace_back(),
                       CopyThunk::Create(ThunkInfo(instruction), arg.slice,
                                         shape, result.slice, shape));
    }

    // Add sort thunk input to sort result buffer inplace.
    inputs.push_back(SortThunk::Input{result.slice, shape});
  }

  ABSL_ASSIGN_OR_RETURN(thunks.emplace_back(),
                   SortThunk::Create(ThunkInfo(instruction), inputs,
                                     sort->sort_dimension(), sort->is_stable(),
                                     std::move(comparator_name), direction));

  return thunks;
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitOneDnnFusionThunk(
    const HloInstruction* instruction) {
#if XLA_ONEDNN_USE_GRAPH_API
  auto* fusion = Cast<HloFusionInstruction>(instruction);

  // Collect oneDNN fusion arguments.
  std::vector<OneDnnFusionThunk::Argument> arguments;
  for (HloInstruction* operand : instruction->operands()) {
    for (auto& indexed : ShapeUtil::GetLeafShapes(operand->shape())) {
      ABSL_ASSIGN_OR_RETURN(
          BufferAllocation::Slice slice,
          buffer_assignment_.GetUniqueSlice(operand, indexed.index));
      arguments.push_back(OneDnnFusionThunk::Argument{slice, indexed.shape});
    }
  }

  // Collect oneDNN fusion results.
  std::vector<OneDnnFusionThunk::Result> results;
  for (auto& indexed : ShapeUtil::GetLeafShapes(instruction->shape())) {
    ABSL_ASSIGN_OR_RETURN(
        BufferAllocation::Slice slice,
        buffer_assignment_.GetUniqueSlice(instruction, indexed.index));
    results.push_back(OneDnnFusionThunk::Result{slice, indexed.shape});
  }

  const HloComputation* computation = fusion->fused_instructions_computation();

  // Construct oneDNN fusion builder from the fusion computation.
  ABSL_ASSIGN_OR_RETURN(auto builder, EmitOneDnnFusionBuilder(computation));

  return ThunkSequence::Of<OneDnnFusionThunk>(
      ThunkInfo(instruction), std::move(arguments), std::move(results),
      [b = std::move(builder)](auto, auto) mutable { return b(); });
#else
  return Unimplemented("oneDNN fusion is not supported");
#endif  // XLA_ONEDNN_USE_GRAPH_API
}

absl::StatusOr<ThunkSequence> ThunkEmitter::EmitYnnFusionThunk(
    const HloInstruction* instruction) {
  // Collect YNNPACK fusion arguments.
  std::vector<YnnFusionThunk::Argument> arguments;
  for (HloInstruction* operand : instruction->operands()) {
    for (auto& indexed : ShapeUtil::GetLeafShapes(operand->shape())) {
      ABSL_ASSIGN_OR_RETURN(
          BufferAllocation::Slice slice,
          buffer_assignment_.GetUniqueSlice(operand, indexed.index));
      arguments.push_back(YnnFusionThunk::Argument{slice, indexed.shape});
    }
  }

  // Collect YNNPACK fusion results.
  std::vector<YnnFusionThunk::Result> results;
  for (auto& indexed : ShapeUtil::GetLeafShapes(instruction->shape())) {
    ABSL_ASSIGN_OR_RETURN(
        BufferAllocation::Slice slice,
        buffer_assignment_.GetUniqueSlice(instruction, indexed.index));
    results.push_back(YnnFusionThunk::Result{slice, indexed.shape});
  }

  absl::AnyInvocable<absl::StatusOr<YnnSubgraph>(
      absl::Span<const se::DeviceAddressBase> arguments_buffers)>
      builder;
  auto* fusion = Cast<HloFusionInstruction>(instruction);
  const HloComputation* computation = fusion->fused_instructions_computation();

  std::vector<int64_t> captured_arguments_ids;
  captured_arguments_ids.reserve(computation->num_parameters());
  for (const HloInstruction* param : computation->parameter_instructions()) {
    const HloInstruction* operand = fusion->operand(param->parameter_number());
    if (IsConstant(operand) || IsConstant(param)) {
      captured_arguments_ids.push_back(param->parameter_number());
    }
  }

  // Construct YNNPACK subgraph builder from the fusion computation.
  ABSL_ASSIGN_OR_RETURN(builder,
                   EmitYnnFusionBuilder(computation, captured_arguments_ids));

  return ThunkSequence::Of<YnnFusionThunk>(
      YnnFusionThunk::Options{}, ThunkInfo(instruction), instruction,
      std::move(arguments), std::move(results),
      [b = std::move(builder)](auto, auto, auto arg_buffers) mutable {
        return b(arg_buffers);
      },
      captured_arguments_ids);
}

absl::Status ThunkEmitter::ElementTypesSameAndSupported(
    const HloInstruction& instruction,
    absl::Span<const HloInstruction* const> operands,
    absl::Span<const PrimitiveType> supported_types) {
  for (auto operand : operands) {
    TF_RET_CHECK(
        ShapeUtil::SameElementType(operands[0]->shape(), operand->shape()));
  }

  TF_RET_CHECK(!operands.empty());
  PrimitiveType primitive_type = operands[0]->shape().element_type();
  if (!absl::c_linear_search(supported_types, primitive_type)) {
    return Unimplemented("unsupported operand type %s in op %s",
                         PrimitiveType_Name(primitive_type),
                         HloOpcodeString(instruction.opcode()));
  }
  return absl::OkStatus();
}

absl::StatusOr<ThunkSequence> ThunkEmitter::MakeKernelThunkSequence(
    const HloInstruction* instruction, const KernelSpec& kernel_spec,
    std::optional<uint64_t> min_alignment) {
  return ThunkSequence::Of<KernelThunk>(ThunkInfo(instruction), kernel_spec,
                                        min_alignment);
}

}  // namespace xla::cpu
