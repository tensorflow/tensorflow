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

#include "xla/backends/gpu/codegen/triton/test_utils.h"

#include <string>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "google/protobuf/descriptor.h"
#include "xla/backends/gpu/codegen/triton/triton_kernel_source.h"
#include "xla/backends/gpu/codegen/triton/xtile_compiler.h"
#include "xla/backends/gpu/hlo/utils/gpu_float_support.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/transforms/instruction_fusion.h"
#include "xla/hlo/transforms/simplifiers/float_normalization.h"
#include "xla/primitive_util.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

using ::xla::xtile::BlockLevelParameters;

bool DoesOpSupportType(HloOpcode opcode, PrimitiveType type) {
  namespace pu = ::xla::primitive_util;

  switch (opcode) {
    case HloOpcode::kAnd:
    case HloOpcode::kOr:
    case HloOpcode::kXor:
    case HloOpcode::kNot:
      return type == PRED || pu::IsIntegralType(type);
    case HloOpcode::kAtan2:
    case HloOpcode::kCos:
    case HloOpcode::kExp:
    case HloOpcode::kExpm1:
    case HloOpcode::kLog:
    case HloOpcode::kLog1p:
    case HloOpcode::kRsqrt:
    case HloOpcode::kSin:
    case HloOpcode::kSqrt:
    case HloOpcode::kTan:
    case HloOpcode::kTanh:
    case HloOpcode::kReal:
    case HloOpcode::kImag:
    case HloOpcode::kLogistic:
    case HloOpcode::kCholesky:
    case HloOpcode::kTriangularSolve:
      return pu::IsFloatingPointType(type) || pu::IsComplexType(type);
    case HloOpcode::kAcos:
    case HloOpcode::kAcosh:
    case HloOpcode::kAsinh:
    case HloOpcode::kAtanh:
    case HloOpcode::kSinh:
    case HloOpcode::kAsin:
    case HloOpcode::kCbrt:
    case HloOpcode::kCosh:
    case HloOpcode::kErf:
    case HloOpcode::kFloor:
    case HloOpcode::kCeil:
    case HloOpcode::kFma:
    case HloOpcode::kIsFinite:
    case HloOpcode::kRoundNearestAfz:
    case HloOpcode::kRoundNearestEven:
    case HloOpcode::kReducePrecision:
      return pu::IsFloatingPointType(type);
    case HloOpcode::kClz:
    case HloOpcode::kShiftRightArithmetic:
    case HloOpcode::kShiftRightLogical:
    case HloOpcode::kShiftLeft:
    case HloOpcode::kPopulationCount:
      return pu::IsIntegralType(type);
    case HloOpcode::kAbs:
    case HloOpcode::kSign:
      return pu::IsSignedIntegralType(type) || pu::IsFloatingPointType(type) ||
             pu::IsComplexType(type);
    case HloOpcode::kPower:
    case HloOpcode::kDivide:
    case HloOpcode::kRemainder:
    case HloOpcode::kSubtract:
    case HloOpcode::kIota:
      return type != PRED;
    case HloOpcode::kNegate:
      return type != PRED && type != F8E8M0FNU;
    case HloOpcode::kRng:
      return !pu::IsComplexType(type);
    case HloOpcode::kComplex:
      return type == F32 || type == F64;
    case HloOpcode::kDot:
      return type != PRED;
    case HloOpcode::kScaledDot:
      return type == F8E4M3FN || type == F4E2M1FN || type == F8E5M2 ||
             type == BF16 || type == F8E8M0FNU || type == S8;
    case HloOpcode::kBatchNormInference:
    case HloOpcode::kBatchNormTraining:
    case HloOpcode::kBatchNormGrad:
    case HloOpcode::kStochasticConvert:
      return pu::IsFloatingPointType(type);
    default:
      // Returning true by default ensures that newly added ops are not
      // skipped.
      return true;
  }
}

std::vector<xla::PrimitiveType> AllXlaDataTypes() {
  std::vector<xla::PrimitiveType> xla_data_types;
  std::vector<xla::PrimitiveType> to_filter_out = {
      PRIMITIVE_TYPE_INVALID, TUPLE, BUFFER, OPAQUE_TYPE, TOKEN};
  const tsl::protobuf::EnumDescriptor* xla_type_descriptor =
      tsl::protobuf::GetEnumDescriptor<xla::PrimitiveType>();
  for (int enum_ix = 0; enum_ix < xla_type_descriptor->value_count();
       ++enum_ix) {
    xla::PrimitiveType xla_type = static_cast<xla::PrimitiveType>(
        xla_type_descriptor->value(enum_ix)->number());
    if (!absl::c_linear_search(to_filter_out, xla_type)) {
      xla_data_types.push_back(xla_type);
    }
  }
  return xla_data_types;
}

bool SupportsBF16(const stream_executor::GpuComputeCapability& cc) {
  if (cc.IsCuda()) {
    return cc.cuda_compute_capability()->IsAtLeast(
        se::CudaComputeCapability::kAmpere);
  }
  if (cc.IsRocm()) {
    return cc.rocm_compute_capability()->has_bf16_dtype_support();
  }
  CHECK(false);
}

absl::Status CreateTritonIrAndFileCheck(const HloModule* hlo_module,
                                        absl::string_view triton_fusion_name,
                                        absl::string_view filecheck_pattern) {
  auto* comp = hlo_module->GetComputationWithName(triton_fusion_name);
  TF_RET_CHECK(comp != nullptr) << absl::StrCat(
      "Computation '", triton_fusion_name, "' is not found in the module");
  auto fusion_backend_config = comp->FusionInstruction()
                                   ->backend_config<GpuBackendConfig>()
                                   ->fusion_backend_config();
  BlockLevelParameters block_level_parameters =
      BlockLevelParameters::FromBlockLevelFusionConfig(
          fusion_backend_config.block_level_fusion_config());
  return CreateTritonIrAndFileCheck(*comp, block_level_parameters,
                                    filecheck_pattern);
}

absl::Status CreateTritonIrAndFileCheck(
    const HloComputation& computation,
    const BlockLevelParameters& block_level_parameters,
    absl::string_view filecheck_pattern) {
  HloFusionInstruction* fusion =
      Cast<HloFusionInstruction>(computation.FusionInstruction());

  mlir::MLIRContext mlir_context;
  ABSL_ASSIGN_OR_RETURN(TritonKernelSource triton_source,
                   CreateTritonModule("triton_fn", *fusion,
                                      TestGpuDeviceInfo::RTXA6000DeviceInfo(),
                                      block_level_parameters, mlir_context));

  std::string out;
  llvm::raw_string_ostream os(out);
  triton_source.module()->print(os);
  ABSL_ASSIGN_OR_RETURN(bool succeeded, RunFileCheck(out, filecheck_pattern));
  if (!succeeded) {
    return absl::InternalError("FileCheck failed.");
  }
  return absl::OkStatus();
}

absl::Status CreateTritonIrAndFileCheckForDot(
    const HloModule* hlo_module, absl::string_view triton_fusion_name,
    absl::string_view filecheck_pattern) {
  auto* comp = hlo_module->GetComputationWithName(triton_fusion_name);
  TF_RET_CHECK(comp != nullptr);
  return CreateTritonIrAndFileCheckForDot(*comp, filecheck_pattern);
}

absl::Status CreateTritonIrAndFileCheckForDot(
    const HloComputation& computation, absl::string_view filecheck_pattern) {
  BlockLevelParameters block_level_parameters;
  if (auto gpu_config =
          computation.FusionInstruction()->backend_config<GpuBackendConfig>();
      gpu_config.ok() && gpu_config->has_fusion_backend_config() &&
      gpu_config->fusion_backend_config().has_block_level_fusion_config()) {
    block_level_parameters = BlockLevelParameters::FromBlockLevelFusionConfig(
        gpu_config->fusion_backend_config().block_level_fusion_config());
  }
  return CreateTritonIrAndFileCheck(computation, block_level_parameters,
                                    filecheck_pattern);
}

absl::StatusOr<bool> ApplyFloatNormalization(
    HloModule* module, const stream_executor::GpuComputeCapability& cc) {
  const GpuFloatSupport bf16_support(cc, BF16);
  HloPassPipeline pipeline("hlo float normalization");
  pipeline.AddPass<FloatNormalization>(&bf16_support);
  return pipeline.Run(module);
}

}  // namespace xla::gpu
