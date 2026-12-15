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

#include "xla/backends/gpu/hlo/transforms/estimate_cub_sort_scratch_size.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/libraries/cub/cub_sort_planner.h"
#include "xla/backends/gpu/libraries/cub/cub_support_utils.h"
#include "xla/ffi/api/c_api.h"
#include "xla/ffi/call_frame.h"
#include "xla/ffi/execution_state.h"
#include "xla/ffi/ffi.h"
#include "xla/ffi/ffi_registry.h"
#include "xla/ffi/invoke.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/primitive_util.h"
#include "xla/service/hlo.pb.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_address.h"
#include "xla/tsl/platform/logging.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

absl::Status CreateCubSortCustomCall(HloCustomCallInstruction* custom_call,
                                     int64_t scratch_size,
                                     absl::string_view ffi_target,
                                     bool descending, int64_t batch_size) {
  if (scratch_size < 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "CUB sort scratch size must be non-negative, got %d.", scratch_size));
  }
  Shape new_shape = custom_call->shape();
  const int64_t expected_tuple_size = custom_call->operand_count() + 1;
  if (!new_shape.IsTuple() ||
      static_cast<int64_t>(new_shape.tuple_shapes().size()) !=
          expected_tuple_size) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Expected CUB sort custom call output shape to be a tuple of size %d, "
        "got %s.",
        expected_tuple_size, new_shape.ToString()));
  }
  new_shape.mutable_tuple_shapes()->back() =
      ShapeUtil::MakeShape(U8, {scratch_size});
  HloInstruction* new_custom_call =
      custom_call->AddInstruction(HloInstruction::CreateCustomCall(
          new_shape, absl::MakeSpan(custom_call->operands()), ffi_target));
  auto* new_cc = Cast<HloCustomCallInstruction>(new_custom_call);
  new_cc->set_api_version(CustomCallApiVersion::API_VERSION_TYPED_FFI);
  std::string backend_config =
      absl::StrFormat("{descending = %s, batch_size = %d : i64}",
                      descending ? "true" : "false", batch_size);
  new_custom_call->set_raw_backend_config_string(backend_config);
  new_custom_call->SetupDerivedInstruction(custom_call);
  ABSL_RETURN_IF_ERROR(custom_call->parent()->ReplaceInstructionWithDifferentShape(
      custom_call, new_custom_call));
  return absl::OkStatus();
}

// Invokes the FFI instantiate handler to compute the scratch buffer size.
absl::StatusOr<int64_t> InvokeInstantiateHandlerAndGetScratchSize(
    const ffi::HandlerRegistration& registration, ffi::CallFrame call_frame) {
  ffi::ExecutionState state;
  ffi::InvokeContext context{};
  context.state_context = {&state, nullptr, nullptr};
  ABSL_RETURN_IF_ERROR(ffi::Invoke(ffi::GetXlaFfiApi(),
                              registration.bundle.instantiate, call_frame,
                              context, XLA_FFI_ExecutionStage_INSTANTIATE));

  // Read the scratch size from the execution state.
  ABSL_ASSIGN_OR_RETURN(int64_t* scratch_size_ptr, state.Get<int64_t>());
  return *scratch_size_ptr;
}

}  // namespace

absl::Status EstimateCubSortScratchSize::RunOnSortInstruction(
    HloCustomCallInstruction* custom_call) {
  CHECK_EQ(custom_call->custom_call_target(),
           kCubDeviceRadixSortUnassignedScratchSizeTarget);

  if (custom_call->operand_count() != 1 && custom_call->operand_count() != 2) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Expected 1 or 2 operands for %s, got %d.",
                        kCubDeviceRadixSortUnassignedScratchSizeTarget,
                        custom_call->operand_count()));
  }

  const Shape& key_shape = custom_call->operand(0)->shape();
  if (!key_shape.IsArray()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Expected array key operand for %s, got %s.",
        kCubDeviceRadixSortUnassignedScratchSizeTarget, key_shape.ToString()));
  }
  bool is_pairs = custom_call->operand_count() == 2;
  if (is_pairs && !custom_call->operand(1)->shape().IsArray()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Expected array value operand for %s, got %s.",
                        kCubDeviceRadixSortUnassignedScratchSizeTarget,
                        custom_call->operand(1)->shape().ToString()));
  }

  // Read sort direction from SortOptions backend config.
  ABSL_ASSIGN_OR_RETURN(SortOptions sort_options,
                   custom_call->backend_config<SortOptions>());

  absl::string_view execute_target =
      is_pairs ? kCubDeviceRadixSortPairsTarget : kCubDeviceRadixSortKeysTarget;

  int64_t num_items = Product(key_shape.dimensions());
  int64_t batch_size = (num_items == 0 || key_shape.dimensions().empty())
                           ? 1
                           : num_items / key_shape.dimensions().back();

  // On CUDA, compute the exact scratch size purely in C++ from the target
  // compute capability (works identically for live-GPU and deviceless builds).
  if (const stream_executor::CudaComputeCapability* cuda_cc =
          gpu_compute_capability_.cuda_compute_capability()) {
    std::optional<PrimitiveType> value_type;
    if (is_pairs) {
      value_type = custom_call->operand(1)->shape().element_type();
    }
    ABSL_ASSIGN_OR_RETURN(
        int64_t scratch_size,
        ComputeCudaCubSortScratchSize(*cuda_cc, key_shape.element_type(),
                                      value_type, num_items, batch_size));
    return CreateCubSortCustomCall(custom_call, scratch_size, execute_target,
                                   sort_options.descending(), batch_size);
  }

  // Non-CUDA platforms (ROCm, SYCL): invoke the registered FFI instantiate
  // handler to compute the scratch size.
  absl::string_view instantiate_target =
      is_pairs ? kCubDeviceRadixSortPairsUnassignedScratchSizeTarget
               : kCubDeviceRadixSortKeysUnassignedScratchSizeTarget;

  ABSL_ASSIGN_OR_RETURN(ffi::HandlerRegistration registration,
                   ffi::FindHandler(instantiate_target, platform_name_));

  ffi::CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("descending", false);
  attrs.Insert("batch_size", batch_size);

  int num_args = is_pairs ? 2 : 1;  // keys [+ values]
  int num_rets = is_pairs ? 3 : 2;  // keys_out [+ values_out] + scratch
  ffi::CallFrameBuilder builder(num_args, num_rets);

  // Keys input placeholder.
  auto key_bytes =
      primitive_util::ByteWidth(key_shape.element_type()) * num_items;
  se::DeviceAddressBase keys_placeholder(nullptr, key_bytes);
  builder.AddBufferArg(keys_placeholder, key_shape.element_type(),
                       key_shape.dimensions());

  if (is_pairs) {
    // Values input placeholder.
    const Shape& value_shape = custom_call->operand(1)->shape();
    auto value_bytes =
        primitive_util::ByteWidth(value_shape.element_type()) * num_items;
    se::DeviceAddressBase values_placeholder(nullptr, value_bytes);
    builder.AddBufferArg(values_placeholder, value_shape.element_type(),
                         value_shape.dimensions());
  }

  // Keys output placeholder.
  builder.AddBufferRet(keys_placeholder, key_shape.element_type(),
                       key_shape.dimensions());

  if (is_pairs) {
    // Values output placeholder.
    const Shape& value_shape = custom_call->operand(1)->shape();
    auto value_bytes =
        primitive_util::ByteWidth(value_shape.element_type()) * num_items;
    se::DeviceAddressBase values_placeholder(nullptr, value_bytes);
    builder.AddBufferRet(values_placeholder, value_shape.element_type(),
                         value_shape.dimensions());
  }

  // Scratch output placeholder (size 0, we're computing it).
  se::DeviceAddressBase scratch_placeholder(nullptr, 0);
  builder.AddBufferRet(scratch_placeholder, U8, {0});

  // Add attributes matching the MLIR backend config.
  builder.AddAttributes(attrs.Build());

  ABSL_ASSIGN_OR_RETURN(
      int64_t scratch_size,
      InvokeInstantiateHandlerAndGetScratchSize(registration, builder.Build()));

  return CreateCubSortCustomCall(custom_call, scratch_size, execute_target,
                                 sort_options.descending(), batch_size);
}

absl::StatusOr<bool> EstimateCubSortScratchSize::RunOnComputation(
    HloComputation* computation) {
  std::vector<HloCustomCallInstruction*> custom_calls;
  for (auto* inst : computation->instructions()) {
    if (auto custom_call = DynCast<HloCustomCallInstruction>(inst)) {
      if (custom_call->custom_call_target() ==
          kCubDeviceRadixSortUnassignedScratchSizeTarget) {
        custom_calls.push_back(custom_call);
      }
    }
  }
  bool changed = false;
  for (auto* call : custom_calls) {
    ABSL_RETURN_IF_ERROR(RunOnSortInstruction(call));
    changed = true;
  }
  return changed;
}

absl::StatusOr<bool> EstimateCubSortScratchSize::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  XLA_VLOG_LINES(3, "EstimateCubSortScratchSize::RunImpl(), before:\n" +
                        module->ToString());
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    ABSL_ASSIGN_OR_RETURN(bool result, RunOnComputation(computation));
    changed |= result;
  }
  XLA_VLOG_LINES(3, "EstimateCubSortScratchSize::RunImpl(), after:\n" +
                        module->ToString());
  return changed;
}

}  // namespace xla::gpu
