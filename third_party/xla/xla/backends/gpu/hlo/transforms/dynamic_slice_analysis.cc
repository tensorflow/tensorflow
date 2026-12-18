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

#include "xla/backends/gpu/hlo/transforms/dynamic_slice_analysis.h"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <queue>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/hlo/utils/dynamic_slicing_utils.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/overflow_util.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

//===-----------------------------------------------------------------------===/
// DynamicSliceDescriptor
//===-----------------------------------------------------------------------===/

static std::optional<absl::InlinedVector<int64_t, 4>>
ComputeByteStridesForSubByte(const Shape& shape) {
  absl::InlinedVector<int64_t, 4> strides(shape.dimensions().size());
  int64_t stride_in_bits = ShapeUtil::ElementSizeInBits(shape);
  for (int32_t i : shape.layout().minor_to_major()) {
    if (stride_in_bits % CHAR_BIT != 0) {
      strides[i] = -1;
    } else {
      strides[i] = stride_in_bits / CHAR_BIT;
    }
    stride_in_bits *= shape.dimensions(i);
  }
  return strides;
}

static std::optional<absl::InlinedVector<int64_t, 4>> ComputeByteStrides(
    const Shape& shape) {
  auto strides = ShapeUtil::ByteStrides(shape);
  if (strides) {
    return strides;
  }
  return ComputeByteStridesForSubByte(shape);
}

static bool IsZeroOffset(const HloInstruction* slice, int32_t dim) {
  return GetSliceSize(slice, dim) == slice->operand(0)->shape().dimensions(dim);
}

static int64_t ClampDimensionOffset(const HloInstruction* slice, int32_t dim,
                                    int64_t offset) {
  int64_t max_offset =
      slice->operand(0)->shape().dimensions(dim) - GetSliceSize(slice, dim);
  return std::clamp(offset, int64_t{0}, max_offset);
}

int32_t GetFirstOffsetOperandIndex(const HloInstruction* slice) {
  CHECK(slice->opcode() == HloOpcode::kDynamicSlice ||
        slice->opcode() == HloOpcode::kDynamicUpdateSlice);
  return slice->opcode() == HloOpcode::kDynamicSlice ? 1 : 2;
}

int64_t GetSliceSize(const HloInstruction* slice, int32_t dim) {
  if (slice->opcode() == HloOpcode::kDynamicSlice) {
    return slice->dynamic_slice_sizes()[dim];
  }
  CHECK_EQ(slice->opcode(), HloOpcode::kDynamicUpdateSlice);
  return slice->operand(1)->shape().dimensions(dim);
}

using FunctionalDependencies =
    absl::flat_hash_map<const HloInstruction*,
                        InductionVariableFunctionalDependency>;

// Evaluates an offset that is a function of an induction variable across one
// or more call-like computation boundaries. At each boundary, evaluate every
// required caller operand and substitute the resulting literals for the
// corresponding callee parameters.
static absl::StatusOr<Literal> EvaluateFunctionalOffset(
    const HloInstruction* offset,
    const InductionVariableFunctionalDependency& dependency,
    const LiteralBase* induction_var_value, HloEvaluator* evaluator) {
  const HloComputation* current_computation = offset->parent();
  const HloComputation* while_body = dependency.induction_var->parent();

  absl::InlinedVector<const HloInstruction*, 4> call_stack;
  while (current_computation != while_body) {
    auto callers = current_computation->caller_instructions();
    if (callers.size() != 1) {
      return Internal("Expected a unique caller for computation %s.",
                      current_computation->name());
    }
    call_stack.push_back(callers.front());
    current_computation = callers.front()->parent();
  }

  absl::flat_hash_map<const HloInstruction*, const LiteralBase*> substitutions =
      {{dependency.induction_var, induction_var_value}};
  std::vector<std::pair<const HloInstruction*, Literal>> parameter_values;

  for (auto it = call_stack.rbegin(); it != call_stack.rend(); ++it) {
    const HloInstruction* caller = *it;
    if (caller->called_computations().size() != 1) {
      return Internal("Expected caller %s to have one called computation.",
                      caller->name());
    }
    const HloComputation* callee = caller->called_computations().front();
    auto required_it = dependency.required_parameters.find(callee);
    if (required_it == dependency.required_parameters.end()) {
      return Internal("Missing required parameters for computation %s.",
                      callee->name());
    }

    const auto& required_parameters = required_it->second;
    std::vector<std::pair<const HloInstruction*, Literal>>
        next_parameter_values;
    next_parameter_values.reserve(absl::c_count(required_parameters, true));
    for (int64_t i = 0; i < static_cast<int64_t>(required_parameters.size());
         ++i) {
      if (!required_parameters[i]) {
        continue;
      }
      ABSL_ASSIGN_OR_RETURN(
          Literal value,
          evaluator->Evaluate(caller->operand(i), {}, true, substitutions));
      next_parameter_values.emplace_back(callee->parameter_instruction(i),
                                         std::move(value));
    }

    parameter_values = std::move(next_parameter_values);
    substitutions.clear();
    for (auto& [parameter, value] : parameter_values) {
      substitutions[parameter] = &value;
    }
  }

  return evaluator->Evaluate(offset, {}, true, substitutions);
}

namespace {
struct EvaluatedByteOffsets {
  int64_t unclamped;
  int64_t clamped;
};
}  // namespace

// Evaluates the total byte offset for a DS/DUS at a given induction variable
// value by substituting into HloEvaluator. Constant offset operands are always
// clamped per-dimension; for dynamic operands, both the unclamped linear offset
// and the per-dimension clamped HLO offset are returned.
static absl::StatusOr<EvaluatedByteOffsets> EvaluateByteOffsetAtIteration(
    const HloInstruction* instr, absl::Span<const int64_t> byte_strides,
    const HloInstruction* induction_var,
    const FunctionalDependencies& functional_dependencies, int64_t ivar_value) {
  int32_t first_offset_index = GetFirstOffsetOperandIndex(instr);
  int32_t rank = instr->operand(0)->shape().dimensions().size();

  ABSL_ASSIGN_OR_RETURN(Literal ivar_literal, Literal::Make(induction_var->shape()));
  ABSL_RETURN_IF_ERROR(ivar_literal.SetIntegralAsS64({}, ivar_value));

  absl::flat_hash_map<const HloInstruction*, const LiteralBase*> substitutions;
  substitutions[induction_var] = &ivar_literal;

  HloEvaluator evaluator(/*max_loop_iterations=*/0);
  int64_t unclamped_byte_offset = 0;
  int64_t clamped_byte_offset = 0;

  // Iterate over each dimension's offset operand of the DS/DUS.
  for (int32_t i = 0; i < rank; ++i) {
    const HloInstruction* operand = instr->operand(i + first_offset_index);

    if (IsZeroOffset(instr, i)) {
      continue;
    }

    if (byte_strides[i] < 0) {
      return Internal("Non-byte-aligned dimension in slice.");
    }

    if (operand->opcode() == HloOpcode::kConstant) {
      auto value = LiteralUtil::LiteralAsScalarInt64(operand->literal());
      if (!value) {
        return Internal("Failed to read constant offset.");
      }
      int64_t dim_byte_offset =
          ClampDimensionOffset(instr, i, *value) * byte_strides[i];
      unclamped_byte_offset += dim_byte_offset;
      clamped_byte_offset += dim_byte_offset;
      continue;
    }

    Literal offset_literal;
    if (auto it = functional_dependencies.find(operand);
        it != functional_dependencies.end()) {
      ABSL_ASSIGN_OR_RETURN(offset_literal,
                       EvaluateFunctionalOffset(operand, it->second,
                                                &ivar_literal, &evaluator));
    } else {
      ABSL_ASSIGN_OR_RETURN(offset_literal,
                       evaluator.Evaluate(operand, {}, true, substitutions));
    }

    auto offset_value = LiteralUtil::LiteralAsScalarInt64(offset_literal);
    if (!offset_value) {
      return Internal("Failed to evaluate dynamic offset.");
    }

    unclamped_byte_offset += *offset_value * byte_strides[i];
    clamped_byte_offset +=
        ClampDimensionOffset(instr, i, *offset_value) * byte_strides[i];
  }

  return EvaluatedByteOffsets{unclamped_byte_offset, clamped_byte_offset};
}

// Attempts to identify a staggered induction variable created by loop
// pipelining. The pipeliner peels the first iteration and creates a new tuple
// slot that carries the induction variable value from the previous iteration.
// Pattern: body parameter GTE(staggered_index), where the ROOT tuple assigns
// GTE(param, ivar_index) to that slot.
struct StaggeredVariable {
  const HloInstruction* loop;
  const HloInstruction* gte;
  int64_t init_value;
};

struct InitStep {
  int64_t init;
  int64_t step;
};

static const HloInstruction* StripCopies(const HloInstruction* instr) {
  while (instr->opcode() == HloOpcode::kCopy) {
    instr = instr->operand(0);
  }
  return instr;
}

// Returns the affine init/step of `variable`, a GTE of the loop parameter
// (possibly through copies), or nullopt if they are not known.
//
// The induction variable uses `known_init_step`, which is authoritative (the
// HloVerifier rejects a `dynamic_variables` entry that contradicts it). Any
// other loop-carried variable needs both init and step in its
// `dynamic_variables` entry. Such a variable is not equal to the induction
// variable in general (e.g. CollectivePipeliner's prefetch counters, whose init
// is computed by a peeled iteration), so substituting the induction variable's
// init/step would compute offsets for the wrong iteration.
static std::optional<InitStep> GetInitStepForVariable(
    const HloInstruction* variable, const WhileLoopBackendConfig& config) {
  const HloInstruction* gte = StripCopies(variable);
  if (gte->opcode() != HloOpcode::kGetTupleElement) {
    VLOG(5) << "Variable " << variable->name() << " is not a GTE.";
    return std::nullopt;
  }
  int64_t tuple_idx = gte->tuple_index();
  if (config.has_known_induction_variable() && config.has_known_init_step() &&
      config.known_induction_variable().tuple_index() == tuple_idx) {
    return InitStep{config.known_init_step().init(),
                    config.known_init_step().step()};
  }

  const WhileLoopBackendConfig::DynamicVariable* entry = nullptr;
  for (const auto& dynamic_variable : config.dynamic_variables()) {
    if (dynamic_variable.tuple_index() == tuple_idx) {
      entry = &dynamic_variable;
      break;
    }
  }

  if (entry == nullptr || !entry->has_init() || !entry->has_step()) {
    VLOG(5) << "Variable at tuple index " << tuple_idx
            << " has unknown init/step.";
    return std::nullopt;
  }
  return InitStep{entry->init(), entry->step()};
}

static std::optional<StaggeredVariable> TryResolveStaggeredVariable(
    const HloInstruction* operand) {
  namespace m = match;

  // Step 1: The operand must be GTE(parameter), possibly through copies
  // inserted by copy-insertion for scheduling.
  const HloInstruction* gte = StripCopies(operand);
  if (!Match(gte, m::GetTupleElement(m::Parameter()))) {
    return std::nullopt;
  }
  const HloInstruction* param = gte->operand(0);
  int64_t staggered_index = gte->tuple_index();

  // Step 2: The parameter's parent computation must be the body of exactly
  // one while loop.
  const HloComputation* body = param->parent();
  auto maybe_while_loop = body->GetUniqueCaller(HloOpcode::kWhile);
  if (!maybe_while_loop.has_value()) {
    return std::nullopt;
  }
  const HloInstruction* while_loop = *maybe_while_loop;
  if (while_loop->while_body() != body) {
    return std::nullopt;
  }

  // Step 3: The while loop must have annotated induction variable metadata
  // (set by WhileLoopTripCountAnnotator). The operand's tuple index must
  // differ from the primary induction variable — otherwise the standard
  // ResolveFunctionalDependencyOnInductionVariable would have succeeded.
  auto config = while_loop->backend_config<WhileLoopBackendConfig>();
  if (!config.ok() || !config->has_known_induction_variable() ||
      !config->has_known_init_step()) {
    return std::nullopt;
  }
  int64_t ivar_index = config->known_induction_variable().tuple_index();
  if (staggered_index == ivar_index) {
    return std::nullopt;
  }

  // Step 4: Verify the pipelining pattern — the body ROOT tuple's element at
  // staggered_index must be GTE(param, ivar_index), possibly through copies.
  // This means the staggered slot receives the current induction variable
  // value, making it carry the "previous iteration's" value on the next
  // iteration.
  const HloInstruction* root = body->root_instruction();
  if (root->opcode() != HloOpcode::kTuple ||
      staggered_index >= root->operand_count()) {
    return std::nullopt;
  }
  const HloInstruction* staggered_update =
      StripCopies(root->operand(staggered_index));
  if (!Match(staggered_update,
             m::GetTupleElement(m::Op().Is(param), ivar_index))) {
    return std::nullopt;
  }

  // Step 5: Read the staggered slot's initial value from the while loop's
  // init tuple. It must be a constant (possibly through copies) equal to
  // (init - step) of the induction variable, e.g. 0 when init=1, step=1.
  //
  // By Step 4, the slot holds its initial value in iteration 0 and the
  // induction variable of iteration k-1, init + (k-1)*step, in iteration
  // k >= 1. The caller describes the slot as init_value + k*step for every
  // iteration, which matches iterations k >= 1 only when
  // init_value == init - step. Any other initial value would make every
  // offset after the first wrong while still looking linear, so reject it.
  if (!Match(while_loop->operand(0), m::Tuple()) ||
      staggered_index >= while_loop->operand(0)->operand_count()) {
    return std::nullopt;
  }
  const HloInstruction* init_constant =
      StripCopies(while_loop->operand(0)->operand(staggered_index));
  if (init_constant->opcode() != HloOpcode::kConstant) {
    return std::nullopt;
  }
  auto init_value = LiteralUtil::LiteralAsScalarInt64(init_constant->literal());
  if (!init_value) {
    return std::nullopt;
  }
  // Check `init_value + step == init` rather than computing `init - step`: the
  // backend config fields are unvalidated, so the subtraction could overflow.
  std::optional<int64_t> reconstructed_init =
      OverflowSafeAdd(*init_value, config->known_init_step().step());
  if (!reconstructed_init ||
      *reconstructed_init != config->known_init_step().init()) {
    VLOG(5) << "Staggered slot " << staggered_index << " of "
            << while_loop->name() << " starts at " << *init_value
            << " which is not init - step for init="
            << config->known_init_step().init()
            << ", step=" << config->known_init_step().step() << ".";
    return std::nullopt;
  }

  VLOG(3) << "Found staggered induction variable: " << operand->name()
          << " (index=" << staggered_index << ", init=" << *init_value
          << ") in " << while_loop->name();

  return StaggeredVariable{while_loop, operand, *init_value};
}

absl::StatusOr<std::optional<DynamicSliceDescriptor>> AnalyzeDynamicSlice(
    const HloInstruction* instr, bool enable_table_offsets) {
  // Step 1: Only analyze dynamic-slice and dynamic-update-slice instructions.
  if (instr->opcode() != HloOpcode::kDynamicSlice &&
      instr->opcode() != HloOpcode::kDynamicUpdateSlice) {
    return std::nullopt;
  }

  // Step 2: The slice must be contiguous in memory (i.e. it slices along the
  // most-major dimension only, with full extent in all minor dimensions).
  if (!IsContiguousSlice(*instr)) {
    VLOG(5) << "Slice is not contiguous: " << instr->name();
    return std::nullopt;
  }

  // Step 3: Compute byte strides per dimension of the sliced buffer. These
  // convert index offsets to byte offsets (e.g. f32[4,8] has byte strides
  // [32, 4]: moving one position along dim0 skips 8*4=32 bytes).
  const Shape& slice_input_shape = instr->operand(0)->shape();
  std::optional<absl::InlinedVector<int64_t, 4>> strides =
      ComputeByteStrides(slice_input_shape);
  if (!strides) {
    VLOG(5) << "Failed to get byte strides: " << instr->name();
    return std::nullopt;
  }

  // A dimension whose stride is not a whole number of bytes (marked -1 for
  // sub-byte types, e.g. s4[3,15] rows of 60 bits) has no byte offset, so
  // this slice cannot be described. The annotation only enables an
  // optimization, so bail out instead of failing compilation. Dimensions
  // sliced at full extent always have offset 0 and are fine.
  for (int32_t i = 0; i < static_cast<int32_t>(strides->size()); ++i) {
    if ((*strides)[i] < 0 && !IsZeroOffset(instr, i)) {
      VLOG(5) << "Non-byte-aligned dimension " << i
              << " in slice: " << instr->name();
      return std::nullopt;
    }
  }

  // Step 4: For each dynamic offset operand, resolve it to either a primary
  // or staggered induction variable. Collect results into a vector; we
  // validate consistency (same loop, same kind) after the loop.
  int32_t first_offset_index = GetFirstOffsetOperandIndex(instr);
  int32_t rank = slice_input_shape.dimensions().size();

  struct ResolvedOffset {
    const HloInstruction* loop;
    const HloInstruction* ivar;
    const HloInstruction* init_step_variable;
    bool is_staggered;
    int64_t staggered_init;
    int64_t loop_index;
  };

  std::vector<ResolvedOffset> resolved_offsets;
  FunctionalDependencies functional_dependencies;

  // Iterate over each dimension's offset operand of the DS/DUS.
  for (int32_t i = 0; i < rank; ++i) {
    const HloInstruction* operand = instr->operand(i + first_offset_index);

    // Skip dimensions where the slice covers the full extent or the offset is
    // a compile-time constant — these don't depend on the induction variable.
    if (IsZeroOffset(instr, i) || operand->opcode() == HloOpcode::kConstant) {
      continue;
    }

    // Step 4a: Try the standard analysis — traces the operand through the
    // computation graph back to a while loop's primary induction variable.
    auto functional_dependency =
        ResolveFunctionalDependencyOnInductionVariable(operand);
    if (functional_dependency) {
      resolved_offsets.push_back({functional_dependency->loop,
                                  functional_dependency->induction_var,
                                  functional_dependency->induction_var,
                                  /*is_staggered=*/false,
                                  /*staggered_init=*/0, /*loop_index=*/0});
      functional_dependencies.emplace(operand,
                                      std::move(*functional_dependency));
      continue;
    }

    // Step 4b: Standard analysis failed. It only recognizes the primary
    // induction variable (or entries in dynamic_variables), not
    // staggered copies. Try to detect a staggered induction variable — a
    // copy of the primary ivar at a different tuple index, created by
    // CollectivePipeliner when it peels the first iteration.
    auto staggered_var = TryResolveStaggeredVariable(operand);
    if (staggered_var) {
      resolved_offsets.push_back(
          {staggered_var->loop, staggered_var->gte, staggered_var->gte,
           /*is_staggered=*/true, staggered_var->init_value,
           /*loop_index=*/0});
      continue;
    }

    VLOG(5) << "Offset for dimension " << i << " is not statically known.";
    return std::nullopt;
  }

  // Step 5: All offsets are constant — compute the static byte offset directly.
  if (resolved_offsets.empty()) {
    int64_t byte_offset = 0;
    for (int32_t i = 0; i < rank; ++i) {
      if (IsZeroOffset(instr, i)) {
        continue;
      }
      if ((*strides)[i] < 0) {
        return std::nullopt;
      }
      const HloInstruction* operand = instr->operand(i + first_offset_index);
      auto value = LiteralUtil::LiteralAsScalarInt64(operand->literal());
      if (!value.has_value()) {
        return std::nullopt;
      }
      byte_offset += ClampDimensionOffset(instr, i, *value) * (*strides)[i];
    }

    return DynamicSliceDescriptor{
        std::nullopt, std::nullopt,
        DynamicSliceDescriptor::Linear{byte_offset, 0}};
  }

  // Step 5: All resolved offsets must be consistent — same while loop, same
  // kind (all primary or all staggered), and same induction variable GTE.
  const ResolvedOffset& front = resolved_offsets.front();
  bool consistent = absl::c_all_of(resolved_offsets, [&](const auto& r) {
    return r.loop == front.loop && r.is_staggered == front.is_staggered &&
           r.ivar == front.ivar && r.loop_index == front.loop_index;
  });

  if (!consistent) {
    VLOG(3) << "Skipping " << instr->name()
            << ": inconsistent dynamic offsets (different loops, mixed "
               "primary/staggered, or different induction variables).";
    return std::nullopt;
  }

  const HloInstruction* while_loop = front.loop;
  const HloInstruction* induction_var = front.ivar;
  bool all_staggered = front.is_staggered;

  // Step 6: Read the loop's init/step/trip_count from WhileLoopBackendConfig
  // (set by WhileLoopTripCountAnnotator).
  ABSL_ASSIGN_OR_RETURN(auto loop_config,
                   while_loop->backend_config<WhileLoopBackendConfig>());
  if (!loop_config.has_known_init_step() ||
      !loop_config.has_known_trip_count()) {
    VLOG(5) << "Loop does not have known init/step/trip_count.";
    return std::nullopt;
  }

  // Step 7: Determine the init/step of the variable the offsets depend on.
  // A staggered variable receives the induction variable every iteration
  // (verified by TryResolveStaggeredVariable), so it advances by the induction
  // variable's step from its own initial value. E.g. if the primary ivar
  // starts at 1 with step 1, a staggered copy starts at 0.
  std::optional<InitStep> maybe_init_step;
  if (all_staggered) {
    maybe_init_step = InitStep{resolved_offsets.front().staggered_init,
                               loop_config.known_init_step().step()};
  } else {
    maybe_init_step =
        GetInitStepForVariable(front.init_step_variable, loop_config);
  }
  if (!maybe_init_step.has_value()) {
    return std::nullopt;
  }
  InitStep init_step = *maybe_init_step;
  int64_t trip_count = loop_config.known_trip_count().n();

  if (trip_count < 1) {
    return std::nullopt;
  }

  // Step 8: Evaluate the byte offset for every iteration by substituting the
  // induction variable value into HloEvaluator.
  std::vector<EvaluatedByteOffsets> offsets(trip_count);
  for (int64_t iter = 0; iter < trip_count; ++iter) {
    int64_t ivar = init_step.init + iter * init_step.step;
    ABSL_ASSIGN_OR_RETURN(offsets[iter], EvaluateByteOffsetAtIteration(
                                        instr, *strides, induction_var,
                                        functional_dependencies, ivar));
    VLOG(3) << instr->name() << ": iteration " << iter << " (ivar=" << ivar
            << ") -> unclamped_byte_offset=" << offsets[iter].unclamped
            << ", clamped_byte_offset=" << offsets[iter].clamped;
  }

  // Step 9: Use a compact linear representation whenever possible.
  const Shape& slice_shape = (instr->opcode() == HloOpcode::kDynamicSlice)
                                 ? instr->shape()
                                 : instr->operand(1)->shape();
  int64_t buffer_size = ShapeUtil::ByteSizeOf(slice_input_shape);
  int64_t slice_size = ShapeUtil::ByteSizeOf(slice_shape);
  int64_t max_buffer_offset = std::max<int64_t>(0, buffer_size - slice_size);

  auto get_linear_stride = [&](auto get_offset) -> std::optional<int64_t> {
    if (trip_count <= 1) {
      return 0;
    }
    int64_t stride = get_offset(offsets[1]) - get_offset(offsets[0]);
    for (int64_t iter = 2; iter < trip_count; ++iter) {
      if (get_offset(offsets[iter]) - get_offset(offsets[iter - 1]) != stride) {
        return std::nullopt;
      }
    }
    return stride;
  };

  // A zero stride means that the offset is loop-invariant, and the descriptor
  // must not reference the while loop (see `loop_index` in DynamicSliceConfig).
  auto make_linear = [&](int64_t byte_offset, int64_t byte_stride) {
    if (byte_stride == 0) {
      return DynamicSliceDescriptor{
          std::nullopt, std::nullopt,
          DynamicSliceDescriptor::Linear{byte_offset, byte_stride}};
    }
    return DynamicSliceDescriptor{
        while_loop, front.loop_index,
        DynamicSliceDescriptor::Linear{byte_offset, byte_stride}};
  };

  // Prefer a linear progression of the per-dimension clamped offsets.
  if (auto stride = get_linear_stride(
          [](const EvaluatedByteOffsets& o) { return o.clamped; })) {
    return make_linear(offsets[0].clamped, *stride);
  }

  // Otherwise, use the unclamped progression if runtime buffer clamping
  // reproduces the per-dimension clamped offsets on every iteration.
  if (auto stride = get_linear_stride(
          [](const EvaluatedByteOffsets& o) { return o.unclamped; });
      stride.has_value() &&
      absl::c_all_of(offsets, [&](const EvaluatedByteOffsets& o) {
        return std::clamp<int64_t>(o.unclamped, 0, max_buffer_offset) ==
               o.clamped;
      })) {
    return make_linear(offsets[0].unclamped, *stride);
  }

  // Otherwise, store one clamped offset per iteration.
  if (!enable_table_offsets) {
    VLOG(3) << instr->name()
            << ": neither unclamped nor clamped offsets form a valid linear "
               "progression over "
            << trip_count << " iterations, and table offsets are disabled";
    return std::nullopt;
  }

  if (trip_count > DynamicSliceDescriptor::kMaxTableOffsets) {
    VLOG(3) << instr->name() << ": offset table with " << trip_count
            << " entries exceeds the limit of "
            << DynamicSliceDescriptor::kMaxTableOffsets;
    return std::nullopt;
  }

  std::vector<int64_t> byte_offsets;
  byte_offsets.reserve(trip_count);
  for (const auto& offset : offsets) {
    byte_offsets.push_back(offset.clamped);
  }

  return DynamicSliceDescriptor{
      while_loop, front.loop_index,
      DynamicSliceDescriptor::Table{std::move(byte_offsets)}};
}

//===-----------------------------------------------------------------------===/
// DynamicSliceChain
//===-----------------------------------------------------------------------===/

// Walks a DS/DUS buffer operand (operand 0) back through bitcasts and DUS
// chains to find the buffer root: either a GTE of a tuple parameter or a
// non-tuple parameter directly. DUS chains arise when multiple updates write
// to different slices of the same buffer sequentially:
//
//   buf = GTE(param, 1)
//   updated1 = DUS(buf, v1, off1)
//   updated2 = DUS(updated1, v2, off2)
//
// All three (buf, updated1, updated2) share the same buffer root.
static const HloInstruction* TraceBufferSource(const HloInstruction* instr) {
  const HloInstruction* buffer = instr->operand(0);
  while (buffer->opcode() == HloOpcode::kBitcast ||
         buffer->opcode() == HloOpcode::kDynamicUpdateSlice) {
    buffer = buffer->operand(0);
  }
  if (buffer->opcode() == HloOpcode::kGetTupleElement &&
      buffer->operand(0)->opcode() == HloOpcode::kParameter) {
    return buffer;
  }
  if (buffer->opcode() == HloOpcode::kParameter) {
    return buffer;
  }
  return nullptr;
}

absl::StatusOr<DynamicSliceChain> FindDynamicSliceChain(
    const HloInstruction* instr) {
  if (instr->opcode() != HloOpcode::kDynamicSlice &&
      instr->opcode() != HloOpcode::kDynamicUpdateSlice) {
    return Internal("FindDynamicSliceChain: expected DS or DUS, got %s",
                    HloOpcodeString(instr->opcode()));
  }

  const HloComputation* computation = instr->parent();
  auto maybe_caller = computation->GetUniqueCaller(HloOpcode::kWhile);
  if (!maybe_caller.has_value() ||
      (*maybe_caller)->while_body() != computation) {
    return Internal("FindDynamicSliceChain: %s is not inside a while loop body",
                    instr->name());
  }

  const HloInstruction* buffer = TraceBufferSource(instr);
  if (buffer == nullptr) {
    return Internal(
        "FindDynamicSliceChain: buffer operand of %s does not trace back to a "
        "parameter",
        instr->name());
  }

  DynamicSliceChain result;
  result.buffer = buffer;

  for (const HloInstruction* other : computation->instructions()) {
    if (other->opcode() != HloOpcode::kDynamicSlice &&
        other->opcode() != HloOpcode::kDynamicUpdateSlice) {
      continue;
    }
    const HloInstruction* other_buffer = TraceBufferSource(other);
    if (other_buffer != buffer) {
      continue;
    }
    if (auto* ds = DynCast<HloDynamicSliceInstruction>(other)) {
      result.slices.push_back(ds);
    } else if (auto* dus = DynCast<HloDynamicUpdateSliceInstruction>(other)) {
      result.updates.push_back(dus);
    }
  }

  // Find the last DUS in the chain: the one that is not consumed by another
  // DUS in the set (i.e. its result feeds into the ROOT tuple or other non-DUS
  // consumers).
  for (const auto* dus : result.updates) {
    bool is_consumed_by_another_dus = false;
    for (const HloInstruction* user : dus->users()) {
      auto* dus_user = DynCast<HloDynamicUpdateSliceInstruction>(user);
      if (dus_user &&
          absl::c_find(result.updates, dus_user) != result.updates.end()) {
        is_consumed_by_another_dus = true;
        break;
      }
    }
    if (!is_consumed_by_another_dus) {
      result.result = dus;
      break;
    }
  }

  return result;
}

std::optional<bool> IsNonOverlapping(const DynamicSliceChain& chain) {
  struct SliceRange {
    int64_t byte_offset;
    int64_t byte_size;
  };

  auto analyze_instr = [](const HloInstruction* instr)
      -> std::optional<std::pair<DynamicSliceDescriptor, int64_t>> {
    // Descriptors are only used to check for overlaps and never serialized, so
    // it is safe to analyze offsets that require a table.
    auto result = AnalyzeDynamicSlice(instr, /*enable_table_offsets=*/true);
    if (!result.ok() || !result->has_value()) {
      return std::nullopt;
    }
    int64_t slice_byte_size = ShapeUtil::ByteSizeOf(instr->operand(1)->shape());
    return std::make_pair(std::move(**result), slice_byte_size);
  };

  // Only check DUS-vs-DUS overlap. DS reads and DUS writes to the same slice
  // are allowed (the read happens before the write within an iteration).
  std::vector<std::pair<DynamicSliceDescriptor, int64_t>> dus_descriptors;

  for (const auto* dus : chain.updates) {
    auto desc = analyze_instr(dus);
    if (!desc.has_value()) {
      return std::nullopt;
    }
    dus_descriptors.push_back(*std::move(desc));
  }

  if (dus_descriptors.size() <= 1) {
    return true;
  }

  // Loop-invariant updates have no while loop and write to the same byte range
  // on every iteration. All loop-dependent updates must share the same loop.
  std::optional<const HloInstruction*> while_loop;
  for (const auto& [desc, _] : dus_descriptors) {
    if (!desc.while_loop.has_value()) {
      continue;
    }
    if (!while_loop.has_value()) {
      while_loop = desc.while_loop;
    } else if (desc.while_loop != while_loop) {
      return std::nullopt;
    }
  }

  int64_t trip_count = 1;
  if (while_loop.has_value()) {
    auto loop_config = (*while_loop)->backend_config<WhileLoopBackendConfig>();
    if (!loop_config.ok() || !loop_config->has_known_trip_count()) {
      return std::nullopt;
    }
    trip_count = loop_config->known_trip_count().n();
  }
  int64_t buffer_byte_size =
      ShapeUtil::ByteSizeOf(chain.updates.front()->operand(0)->shape());

  for (int64_t iter = 0; iter < trip_count; ++iter) {
    std::vector<SliceRange> ranges;
    ranges.reserve(dus_descriptors.size());
    for (const auto& [desc, byte_size] : dus_descriptors) {
      int64_t max_offset = std::max<int64_t>(0, buffer_byte_size - byte_size);
      int64_t offset =
          std::clamp<int64_t>(desc.ByteOffset(iter), 0, max_offset);
      ranges.push_back({offset, byte_size});
    }

    for (size_t i = 0; i < ranges.size(); ++i) {
      for (size_t j = i + 1; j < ranges.size(); ++j) {
        int64_t start_i = ranges[i].byte_offset;
        int64_t end_i = start_i + ranges[i].byte_size;
        int64_t start_j = ranges[j].byte_offset;
        int64_t end_j = start_j + ranges[j].byte_size;
        if (start_i < end_j && start_j < end_i) {
          return false;
        }
      }
    }
  }

  return true;
}

//===-----------------------------------------------------------------------===/
// InductionVariableFunctionalDependency
//===-----------------------------------------------------------------------===/

namespace {

// Whether the instruction is semantically a call.
bool IsCallLike(const HloInstruction* caller) {
  return caller->opcode() == HloOpcode::kFusion ||
         caller->opcode() == HloOpcode::kAsyncStart ||
         caller->opcode() == HloOpcode::kCall;
}

const HloInstruction* GetUniqueCallerOrNull(const HloComputation* callee) {
  auto callers = callee->caller_instructions();
  return callers.size() == 1 ? callers.front() : nullptr;
}

struct Dependencies {
  absl::InlinedVector<const HloInstruction*, 2> parameters;
  absl::InlinedVector<const HloInstruction*, 1> get_tuple_elements;
};

// Returns the leaf dependencies of `root`, in each frame of the call stack.
// Here, leaves are parameters and GTEs. Returns nullopt if any dependencies
// have side effects.
std::optional<Dependencies> GetLeafDependencies(const HloInstruction* root) {
  absl::flat_hash_set<const HloInstruction*> seen{root};
  std::queue<const HloInstruction*> queue;
  queue.push(root);

  auto enqueue = [&](const HloInstruction* instr) {
    if (seen.insert(instr).second) {
      queue.push(instr);
    }
  };

  Dependencies results;
  while (!queue.empty()) {
    const auto* instruction = queue.front();
    VLOG(5) << "Visiting " << instruction->name() << ".";
    queue.pop();

    if (instruction->opcode() == HloOpcode::kCustomCall ||
        instruction->opcode() == HloOpcode::kPartitionId ||
        instruction->opcode() == HloOpcode::kReplicaId ||
        instruction->HasSideEffect()) {
      VLOG(5) << "Found an unsafe operation.";
      return std::nullopt;
    }

    if (instruction->opcode() == HloOpcode::kParameter) {
      results.parameters.push_back(instruction);
      const HloInstruction* caller =
          GetUniqueCallerOrNull(instruction->parent());
      if (!caller) {
        VLOG(5) << "Failed to determine unique caller, aborting traversal.";
        return std::nullopt;
      }

      // If this is semantically a call, continue the traversal at the call
      // site.
      if (IsCallLike(caller)) {
        int64_t index = instruction->parameter_number();
        enqueue(caller->operand(index));
      }
    }

    if (instruction->opcode() == HloOpcode::kGetTupleElement) {
      results.get_tuple_elements.push_back(instruction);
    }

    for (auto* operand : instruction->operands()) {
      enqueue(operand);
    }
  }
  return results;
}

struct VerifiedLoop {
  const HloInstruction* loop;
  const HloInstruction* parameter;
  int64_t induction_variable_index;
};

// Checks that `loop` is a while loop from which we can derive functional
// dependencies.
std::optional<VerifiedLoop> VerifyFunctionalDependencyLoop(
    const HloInstruction* loop) {
  if (!loop) {
    VLOG(5) << "No loop found";
    return std::nullopt;
  }
  auto config = loop->backend_config<xla::WhileLoopBackendConfig>();
  if (!config.ok() || !config->has_known_induction_variable()) {
    VLOG(5) << "The loop has no known induction variable.";
    return std::nullopt;
  }
  return VerifiedLoop{loop, loop->while_body()->parameter_instruction(0),
                      config->known_induction_variable().tuple_index()};
}

// Returns true if `hlo` is a GTE for a loop carried variable of `loop`.
bool IsLoopCarriedVariable(const HloInstruction* hlo,
                           const VerifiedLoop& loop) {
  return hlo->opcode() == HloOpcode::kGetTupleElement &&
         hlo->operand(0) == loop.parameter;
}

// Returns true if `maybe_variable` is `loop`'s induction variable.
bool IsInductionVariable(const HloInstruction* maybe_variable,
                         const VerifiedLoop& loop) {
  return IsLoopCarriedVariable(maybe_variable, loop) &&
         maybe_variable->tuple_index() == loop.induction_variable_index;
}

// Returns true if `variable` is marked as a dynamic variable.
bool IsDynamicVariable(const HloInstruction* variable,
                       const VerifiedLoop& loop) {
  auto config = loop.loop->backend_config<xla::WhileLoopBackendConfig>();
  if (!config.ok()) {
    return false;
  }

  int64_t tuple_idx = variable->tuple_index();
  for (const auto& dv : config->dynamic_variables()) {
    if (dv.tuple_index() == tuple_idx) {
      return true;
    }
  }
  return false;
}

// Attempts to find the induction variable of `loop` in `dependencies`. If there
// are any dependencies on non-induction variable loop-carried variables,
// returns nullopt.
std::optional<const HloInstruction*> VerifyInductionVariable(
    const Dependencies& dependencies, const VerifiedLoop& loop) {
  const HloInstruction* induction_var = nullptr;
  for (const HloInstruction* gte : dependencies.get_tuple_elements) {
    if (IsLoopCarriedVariable(gte, loop)) {
      if (IsInductionVariable(gte, loop)) {
        if (induction_var) {
          // This should never happen.
          VLOG(5) << "Found non-unique GTEs for the induction variable. Did "
                     "HloCSE run?";
          return std::nullopt;
        }
        induction_var = gte;
      } else if (IsDynamicVariable(gte, loop)) {
        // Dynamic variables are also acceptable because they represent tuple
        // indices used in DS/DUS copy fusions that can be emitted as
        // specialized D2D copy thunk sequences.
        if (induction_var) {
          // This should never happen.
          VLOG(5) << "Found non-unique GTEs for the dynamic variable. Did "
                     "HloCSE run?";
          return std::nullopt;
        }
        induction_var = gte;
      } else {
        // Other dependencies on loop-carried variables are not allowed.
        VLOG(5) << "Found illegal dependency on loop-carried variable.";
        return std::nullopt;
      }
    }
    // Other GTEs are OK, as long as their tuples are ultimately just derived
    // from the loop's induction variable. We already verified that there are no
    // side-effecting dependencies in GetLeafDependencies.
  }
  if (!induction_var) {
    VLOG(5) << "Did not find an induction variable or dynamic variable.";
    return std::nullopt;
  }
  return induction_var;
}

}  // namespace

std::optional<InductionVariableFunctionalDependency>
ResolveFunctionalDependencyOnInductionVariable(const HloInstruction* instr) {
  VLOG(5) << "Looking for defining while loop of " << instr->name();

  auto dependencies = GetLeafDependencies(instr);
  // If there is a side effect in the dependencies, the result will be nullopt.
  if (!dependencies) {
    return std::nullopt;
  }

  // In the dependencies, there should be exactly one parameter of a while loop,
  // and exactly one GTE for that parameter. We already verified that there are
  // no side-effecting dependencies.
  InductionVariableFunctionalDependency result{};
  for (const HloInstruction* param : dependencies->parameters) {
    const HloComputation* callee = param->parent();
    const HloInstruction* caller = GetUniqueCallerOrNull(callee);
    if (caller && IsCallLike(caller)) {
      // Register the parameter as a required intermediate value.
      auto& required = result.required_parameters[callee];
      if (required.empty()) {
        required.resize(callee->num_parameters());
      }
      required[param->parameter_number()] = true;
    } else if (caller && caller->opcode() == HloOpcode::kWhile) {
      if (result.loop) {
        LOG(WARNING) << "While loop not unique. This should never happen.";
        return std::nullopt;
      }
      result.loop = caller;
    } else {
      // We arrived at an unexpected parameter. This likely means we're not in
      // a while loop, or there's an unsupported instruction between the while
      // loop and `instr`.
      VLOG(5) << "Unsupported parameter: " << param->name() << ".";
      return std::nullopt;
    }
  }

  auto verified_loop = VerifyFunctionalDependencyLoop(result.loop);
  if (!verified_loop) {
    return std::nullopt;
  }

  auto induction_var = VerifyInductionVariable(*dependencies, *verified_loop);
  if (induction_var) {
    result.induction_var = *induction_var;
  } else {
    return std::nullopt;
  }

  VLOG(5) << "While loop for " << instr->name() << ": "
          << verified_loop->loop->name();
  return result;
}

}  // namespace xla::gpu
