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

#include "xla/backends/cpu/codegen/fusion_emitter.h"

#include <optional>
#include <string>
#include <utility>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "xla/backends/cpu/alignment.h"
#include "xla/backends/cpu/codegen/device_spec.h"
#include "xla/backends/cpu/codegen/emitters/cpu_scatter_emitter.h"
#include "xla/backends/cpu/codegen/kernel_api_ir_builder.h"
#include "xla/backends/cpu/codegen/symbol_name_util.h"
#include "xla/backends/cpu/codegen/tiled/tiled_fusion_emitter.h"
#include "xla/backends/cpu/codegen/work_dimensions_util.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/codegen/emitters/computation_partitioner.h"
#include "xla/codegen/emitters/concatenate_kernel_emitter.h"
#include "xla/codegen/emitters/dynamic_update_slice_kernel_emitter.h"
#include "xla/codegen/emitters/elemental_hlo_to_mlir.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/kernel_api_builder.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/codegen/emitters/loop_kernel_emitter.h"
#include "xla/codegen/emitters/type_util.h"
#include "xla/codegen/hlo_fusion_spec.h"
#include "xla/codegen/kernel_definition.h"
#include "xla/codegen/mlir_kernel_source.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/tiling_from_block_parameters.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/primitive_util.h"
#include "xla/runtime/work_dimensions.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/status_macros.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {

using ::mlir::MLIRContext;
using ::xla::xtile::BlockLevelParameters;

static absl::StatusOr<std::string> GetName(const HloFusionInstruction& fusion,
                                           bool use_unique_c_name) {
  if (!use_unique_c_name) {
    return std::string(fusion.name());
  }

  return ConvertToCName(
      absl::StrCat(fusion.GetModule()->name(), "_", fusion.name()));
}

emitters::KernelArguments::BufferAlignment GetDefaultBufferAlignment() {
  emitters::KernelArguments::BufferAlignment buffer_alignment;
  buffer_alignment.entry_parameter_align_bytes = MinAlign();
  buffer_alignment.xla_allocated_buffer_align_bytes = MinAlign();
  buffer_alignment.constant_buffer_align_bytes = MinAlign();

  return buffer_alignment;
}

static absl::StatusOr<KernelDefinition<MlirKernelSource>> EmitLoopFusionKernel(
    MLIRContext& context, const HloFusionInstruction& fusion,
    const BufferAssignment* buffer_assignment, absl::string_view name) {
  VLOG(2) << "Emitting loop fusion kernel: " << name;
  HloFusionSpec fusion_spec = GetCpuLoopFusionSpec(fusion);
  WorkDimensions work_dimensions =
      GetCpuLoopWorkDimensions(fusion, fusion_spec);

  emitters::LoopFusionKernelEmitter loop_fusion_emitter(
      context, fusion, std::move(fusion_spec), buffer_assignment,
      GetDefaultBufferAlignment(), work_dimensions, name, BackendKind::kCpu);
  ABSL_ASSIGN_OR_RETURN(auto mlir_kernel_definition,
                   loop_fusion_emitter.EmitKernelDefinition());

  mlir::OpBuilder builder(&context);
  mlir_kernel_definition.source().module().getOperation()->setAttr(
      xla::CpuMemoryRegionNameAttr::name,
      builder.getStringAttr(
          BuildModuleMemoryRegionName(loop_fusion_emitter.name(), &fusion)));

  return mlir_kernel_definition;
}

static absl::StatusOr<KernelDefinition<MlirKernelSource>>
EmitConcatenateFusionKernel(MLIRContext& context,
                            const HloFusionInstruction& fusion,
                            const BufferAssignment* buffer_assignment,
                            absl::string_view name) {
  VLOG(2) << "Emitting concatenate fusion kernel: " << name;
  HloFusionSpec fusion_spec = GetCpuLoopFusionSpec(fusion);
  WorkDimensions work_dimensions =
      GetCpuConcatenateWorkDimensions(fusion, fusion_spec);

  emitters::ConcatenateFusionKernelEmitter concatenate_fusion_emitter(
      context, fusion, std::move(fusion_spec), buffer_assignment,
      GetDefaultBufferAlignment(), work_dimensions, name, BackendKind::kCpu);
  ABSL_ASSIGN_OR_RETURN(auto mlir_kernel_definition,
                   concatenate_fusion_emitter.EmitKernelDefinition());

  mlir::OpBuilder builder(&context);
  mlir_kernel_definition.source().module().getOperation()->setAttr(
      xla::CpuMemoryRegionNameAttr::name,
      builder.getStringAttr(BuildModuleMemoryRegionName(
          concatenate_fusion_emitter.name(), &fusion)));

  return mlir_kernel_definition;
}

static absl::StatusOr<KernelDefinition<MlirKernelSource>>
EmitDynamicUpdateSliceFusionKernel(MLIRContext& context,
                                   const HloFusionInstruction& fusion,
                                   const BufferAssignment* buffer_assignment,
                                   absl::string_view name) {
  VLOG(2) << "Emitting dynamic update slice fusion kernel: " << name;
  HloFusionSpec fusion_spec = GetCpuLoopFusionSpec(fusion);
  WorkDimensions work_dimensions =
      GetCpuDynamicUpdateSliceWorkDimensions(fusion, fusion_spec);

  emitters::DynamicUpdateSliceKernelEmitter emitter(
      context, fusion, std::move(fusion_spec), buffer_assignment,
      GetDefaultBufferAlignment(), work_dimensions, name, BackendKind::kCpu);
  ABSL_ASSIGN_OR_RETURN(auto mlir_kernel_definition, emitter.EmitKernelDefinition());

  mlir::OpBuilder builder(&context);
  mlir_kernel_definition.source().module().getOperation()->setAttr(
      xla::CpuMemoryRegionNameAttr::name,
      builder.getStringAttr(
          BuildModuleMemoryRegionName(emitter.name(), &fusion)));

  return mlir_kernel_definition;
}

static absl::Status CheckSupportedCpuFmaOps(const HloComputation& computation) {
  for (const HloInstruction* instr : computation.instructions()) {
    if (instr->opcode() == HloOpcode::kFma) {
      PrimitiveType type = instr->shape().element_type();
      if (type != F32 && type != F64) {
        return absl::UnimplementedError(absl::StrCat(
            "Fma is not supported for element type ",
            primitive_util::LowercasePrimitiveTypeName(type), " on CPU"));
      }
    }
    for (const HloComputation* called : instr->called_computations()) {
      ABSL_RETURN_IF_ERROR(CheckSupportedCpuFmaOps(*called));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<KernelDefinition<MlirKernelSource>> EmitFusionKernel(
    MLIRContext& mlir_context, const HloFusionInstruction& fusion,
    const BufferAssignment* buffer_assignment, bool use_unique_c_name,
    bool enable_tiled_emitter, const DeviceSpec& device_spec) {
  ABSL_RETURN_IF_ERROR(
      CheckSupportedCpuFmaOps(*fusion.fused_instructions_computation()));
  ABSL_ASSIGN_OR_RETURN(std::string name, GetName(fusion, use_unique_c_name));

  std::optional<BlockLevelParameters> block_level_parameters;
  auto gpu_config_or = fusion.backend_config<gpu::GpuBackendConfig>();
  if (gpu_config_or.ok() && gpu_config_or->has_fusion_backend_config() &&
      gpu_config_or->fusion_backend_config().has_block_level_fusion_config()) {
    ABSL_ASSIGN_OR_RETURN(block_level_parameters,
                     xtile::ParseAndVerifyBlockLevelParameters(
                         *fusion.fused_instructions_computation(),
                         gpu_config_or->fusion_backend_config()
                             .block_level_fusion_config()));
  }

  if (enable_tiled_emitter || block_level_parameters.has_value()) {
    TiledEmissionResult result = EmitTiledFusionKernel(
        mlir_context, fusion, buffer_assignment, name,
        GetCpuFusionWorkGroupCount(fusion), block_level_parameters);
    if (result.kernel.ok()) {
      return std::move(*result.kernel);
    }

    if (result.tiling_succeeded ||
        (block_level_parameters.has_value() &&
         block_level_parameters->tiling.has_value())) {
      return result.kernel.status();
    }

    VLOG(2) << "Tiled emitter failed due to tiling failure: "
            << result.kernel.status() << ", falling back to loop emitter.";
  }

  if (fusion.fused_expression_root()->opcode() == HloOpcode::kScatter) {
    TF_RET_CHECK(buffer_assignment != nullptr);
    CpuScatterFusion kernel_emitter(*buffer_assignment, &fusion, &mlir_context,
                                    device_spec);
    return kernel_emitter.EmitKernelDefinition();
  }

  // Output fusions (add(dot, addend)) are emitted like loop fusions if the
  // tiled emitter doesn't support them.
  if (fusion.fusion_kind() == HloFusionInstruction::FusionKind::kLoop ||
      fusion.fusion_kind() == HloFusionInstruction::FusionKind::kOutput) {
    if (FindCpuConcatenateFusionHero(fusion) != nullptr) {
      return EmitConcatenateFusionKernel(mlir_context, fusion,
                                         buffer_assignment, name);
    }
    HloFusionSpec fusion_spec = GetCpuLoopFusionSpec(fusion);
    ABSL_ASSIGN_OR_RETURN(bool can_emit_dus,
                     CanEmitCpuDynamicUpdateSliceFusion(fusion_spec));
    if (can_emit_dus) {
      return EmitDynamicUpdateSliceFusionKernel(mlir_context, fusion,
                                                buffer_assignment, name);
    }
    return EmitLoopFusionKernel(mlir_context, fusion, buffer_assignment, name);
  }
  return absl::UnimplementedError("Fusion kind not supported.");
}

static absl::Status VerifySortComparator(const HloComputation& computation) {
  for (const HloInstruction* instr : computation.instructions()) {
    if (!emitters::IsSupportedElementalOp(instr->opcode())) {
      return Unimplemented("Unsupported instruction in sort comparator: %s",
                           instr->ToString());
    }
    for (const HloComputation* called : instr->called_computations()) {
      ABSL_RETURN_IF_ERROR(VerifySortComparator(*called));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<MlirKernelSource> EmitSortComparator(
    MLIRContext& mlir_context, const HloComputation& comparator,
    absl::string_view comparator_name) {
  ABSL_RETURN_IF_ERROR(VerifySortComparator(comparator));

  mlir::OpBuilder builder(&mlir_context);
  auto loc = mlir::NameLoc::get(builder.getStringAttr(comparator.name()));
  mlir::OwningOpRef<mlir::ModuleOp> module = llvm_ir::CreateMlirModuleOp(
      loc, absl::StrCat(comparator.name(), "_comparator_module"));

  const HloInstruction* root = comparator.root_instruction();
  emitters::SetIndexDataLayout(*module, *root, /*force_64_bit=*/true);

  llvm::SmallVector<mlir::Type> param_types;
  param_types.reserve(comparator.num_parameters());
  for (const HloInstruction* param : comparator.parameter_instructions()) {
    param_types.push_back(
        emitters::TensorShapeToMlirType(param->shape(), builder));
  }

  builder.setInsertionPointToStart(module->getBody());
  auto entry_func = mlir::func::FuncOp::create(
      builder, loc, comparator_name,
      mlir::FunctionType::get(&mlir_context, param_types,
                              {builder.getI1Type()}));
  entry_func->setAttr("xla.cpu.is_comparator", builder.getUnitAttr());
  SetBackendKind(&mlir_context, entry_func, BackendKind::kCpu);

  emitters::PartitionedComputations computations(&comparator, &mlir_context);
  ABSL_ASSIGN_OR_RETURN(
      emitters::CallTargetProvider call_targets,
      emitters::EmitPartitionedComputations(*module, computations));

  mlir::ImplicitLocOpBuilder entry_builder(loc, entry_func);
  entry_builder.setInsertionPointToStart(entry_func.addEntryBlock());

  llvm::SmallVector<mlir::Value> scalar_args;
  scalar_args.reserve(comparator.num_parameters());
  for (mlir::Value arg : entry_func.getArguments()) {
    scalar_args.push_back(mlir::tensor::ExtractOp::create(entry_builder, arg,
                                                          mlir::ValueRange{}));
  }

  mlir::func::FuncOp root_fn = call_targets(root);
  mlir::Value cmp_result =
      PureCallOp::create(entry_builder, root_fn, scalar_args).getResult(0);
  mlir::Value cmp_i1 = mlir::arith::TruncIOp::create(
      entry_builder, entry_builder.getI1Type(), cmp_result);
  mlir::func::ReturnOp::create(entry_builder, cmp_i1);

  module->getOperation()->setAttr(
      xla::CpuMemoryRegionNameAttr::name,
      builder.getStringAttr(
          BuildModuleMemoryRegionName("sort_comparator", root)));

  return MlirKernelSource(std::move(module));
}

}  // namespace xla::cpu
