/* Copyright 2020 The OpenXLA Authors.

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

#include "xla/hlo/transforms/topk_rewriter.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "xla/comparison_util.h"
#include "xla/hlo/builder/lib/comparators.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instruction_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_context.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/hlo/pass/hlo_pass_options.h"
#include "xla/hlo/pass/hlo_pass_registry.h"
#include "xla/hlo/utils/sort_utils.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_creation_utils.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {

// Look for the instructions emitted from: xla/client/lib/sorting.cc
static bool HasIota(HloSortInstruction* sort, HloInstruction* data) {
  namespace m = match;
  const int64_t sort_dim = sort->sort_dimension();
  const HloInstruction* iota = nullptr;
  if (Match(sort->operand(1),
            m::Iota(&iota).WithShape(m::Shape().WithElementType(S32).WithDims(
                data->shape().dimensions())))) {
    return Cast<HloIotaInstruction>(iota)->iota_dimension() == sort_dim;
  }
  if (Match(sort->operand(1),
            m::Broadcast(m::Iota(&iota).WithElementType(S32))
                .WithShape(m::Shape().WithElementType(S32).WithDims(
                    data->shape().dimensions())))) {
    return sort->operand(1)->dimensions(
               Cast<HloIotaInstruction>(iota)->iota_dimension()) == sort_dim;
  }
  return false;
}

// Returns the sort dimension index in `output_shape` when reshaping from
// `input_shape` leaves `sort_dim` unmodified (only regrouping batch dimensions
// or inserting/deleting unit dimensions), or `std::nullopt` otherwise.
static std::optional<int64_t> GetReshapedSortDimension(
    const Shape& input_shape, const Shape& output_shape, int64_t sort_dim) {
  if (input_shape.is_dynamic() || output_shape.is_dynamic()) {
    return std::nullopt;
  }
  std::optional<std::vector<int64_t>> unmodified_dims =
      ShapeUtil::ReshapeLeavesDimensionsUnmodified(input_shape, output_shape,
                                                   {sort_dim});
  if (!unmodified_dims.has_value()) {
    return std::nullopt;
  }
  return (*unmodified_dims)[0];
}

// Checks whether `slice` is a static, unstrided slice along `sort_dim` only
// and returns its slice limit along `sort_dim` (the TopK `k`), or
// `std::nullopt` otherwise.
static std::optional<int64_t> MatchTopKSlice(const HloInstruction* slice,
                                             int64_t sort_dim) {
  if (slice->opcode() != HloOpcode::kSlice || slice->shape().is_dynamic()) {
    return std::nullopt;
  }
  const int64_t rank = slice->slice_starts().size();
  for (int64_t i = 0; i < rank; ++i) {
    if (slice->slice_strides(i) != 1) {
      // Strided slicing isn't supported.
      return std::nullopt;
    }
    if (i != sort_dim &&
        (slice->slice_starts(i) != 0 ||
         slice->slice_limits(i) != slice->operand(0)->shape().dimensions(i))) {
      // Slicing along a non-sort dimension isn't supported.
      return std::nullopt;
    }
  }
  return slice->slice_limits(sort_dim);
}

static std::optional<int64_t> MatchSortInTopK(HloInstruction* inst,
                                              ComparisonOrder* order,
                                              bool* is_stable_expanded,
                                              bool allow_batch_reshape) {
  HloSortInstruction* sort = DynCast<HloSortInstruction>(inst);
  if (sort == nullptr || sort->IsRoot()) {
    return std::nullopt;
  }
  if (sort->operand_count() != 1 && sort->operand_count() != 2) {
    return std::nullopt;
  }
  HloInstruction* data = sort->mutable_operand(0);

  if (sort->operand_count() == 2 && !HasIota(sort, data)) {
    return std::nullopt;
  }
  std::optional<NanSafeGtMatch> matched = MatchNanSafeGt(sort->to_apply());
  if (!matched.has_value()) {
    return std::nullopt;
  }
  if (order != nullptr) {
    *order = matched->order;
  }
  if (is_stable_expanded != nullptr) {
    *is_stable_expanded = matched->is_stable_expanded;
  }
  const int64_t sort_dim = sort->sort_dimension();
  if (data->shape().dimensions(sort_dim) == 0) {
    return std::nullopt;
  }

  std::optional<int64_t> k;
  auto match_slice = [&](const HloInstruction* slice, int64_t slice_sort_dim) {
    std::optional<int64_t> slice_k = MatchTopKSlice(slice, slice_sort_dim);
    if (!slice_k.has_value()) {
      return false;
    }
    if (!k.has_value()) {
      k = slice_k;
      return true;
    }
    // Different k for the different operands or slices isn't supported.
    return *k == *slice_k;
  };
  for (const HloInstruction* user : sort->users()) {
    const HloInstruction* stream_user = user;
    if (sort->operand_count() == 2) {
      if (user->opcode() != HloOpcode::kGetTupleElement ||
          user->user_count() != 1 || user->IsRoot()) {
        return std::nullopt;
      }
      stream_user = user->users()[0];
    }
    if (stream_user->opcode() == HloOpcode::kSlice) {
      if (!match_slice(stream_user, sort_dim)) {
        return std::nullopt;
      }
      continue;
    }
    if (!allow_batch_reshape || stream_user->opcode() != HloOpcode::kReshape ||
        stream_user->IsRoot() || stream_user->user_count() == 0 ||
        stream_user->HasControlDependencies()) {
      return std::nullopt;
    }
    std::optional<int64_t> reshaped_sort_dim = GetReshapedSortDimension(
        stream_user->operand(0)->shape(), stream_user->shape(), sort_dim);
    if (!reshaped_sort_dim.has_value()) {
      return std::nullopt;
    }
    for (const HloInstruction* slice : stream_user->users()) {
      if (!match_slice(slice, *reshaped_sort_dim)) {
        return std::nullopt;
      }
    }
  }
  return k;
}

std::optional<int64_t> TopkRewriter::SortIsInTopK(HloInstruction* inst,
                                                  ComparisonOrder* order,
                                                  bool* is_stable_expanded) {
  return MatchSortInTopK(inst, order, is_stable_expanded,
                         /*allow_batch_reshape=*/false);
}

struct TopKCustomCall {
  HloInstruction* topk;
  HloInstruction* value_gte;
  HloInstruction* index_gte;
};

TopKCustomCall CreateTopKCustomCall(HloSortInstruction* sort, const int64_t k,
                                    ComparisonOrder order) {
  HloInstruction* input = sort->mutable_operand(0);
  Shape data_shape = input->shape();
  PrimitiveType element_type = data_shape.element_type();
  bool has_batch = data_shape.dimensions().size() >= 2;
  int64_t sort_dim = sort->sort_dimension();
  int64_t input_size = data_shape.dimensions(sort_dim);
  int64_t batch_size = 1;
  Shape topk_input_shape;

  if ((data_shape.dimensions().size() > 2 || (has_batch && sort_dim == 0)) &&
      sort->has_sharding() && sort->sharding().IsTiled()) {
    sort->clear_sharding();
  }

  if (has_batch) {
    // The TopK custom call expects either a 1d tensor or a 2d tensor with
    // the last dimension being the sort dimension. An input with rank > 2
    // is reshaped into a 2d tensor by combining non-sort dimensions into a
    // single batch dimension. The original non-sort dimensions are
    // restored for the outputs with another reshape after the custom call.
    batch_size =
        ShapeUtil::ElementsIn(data_shape) / data_shape.dimensions(sort_dim);
    topk_input_shape =
        ShapeUtil::MakeShape(element_type, {batch_size, input_size});

    if (data_shape.dimensions().size() > 2) {
      // Reshape to 2d.
      input = sort->AddInstruction(HloInstruction::CreateReshape(
          sort_dim == 0
              ? ShapeUtil::MakeShape(element_type, {input_size, batch_size})
              : ShapeUtil::MakeShape(element_type, {batch_size, input_size}),
          input));
    }

    if (sort_dim == 0) {
      // Transpose for the custom call when sorting the first dimension.
      input = sort->AddInstruction(
          HloInstruction::CreateTranspose(topk_input_shape, input, {1, 0}));
    }
  } else {
    topk_input_shape = data_shape;
  }

  Shape topk_shape =
      has_batch
          ? ShapeUtil::MakeTupleShape(
                {ShapeUtil::MakeShape(element_type, {batch_size, k}),
                 ShapeUtil::MakeShape(S32, {batch_size, k})})
          : ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(element_type, {k}),
                                       ShapeUtil::MakeShape(S32, {k})});
  HloInstruction* topk = sort->AddInstruction(HloInstruction::CreateCustomCall(
      topk_shape, {input}, sort->to_apply(), "TopK"));
  std::optional<NanSafeGtMatch> matched = MatchNanSafeGt(sort->to_apply());
  const bool is_stable =
      sort->is_stable() || (matched.has_value() && matched->is_stable_expanded);
  topk->set_raw_backend_config_string(absl::StrFormat(
      "{is_stable = %s, order = \"%s\"}", is_stable ? "true" : "false",
      ComparisonOrderToShortString(order)));
  HloInstruction* value_gte =
      sort->AddInstruction(HloInstruction::CreateGetTupleElement(
          topk->shape().tuple_shapes(0), topk, 0));
  HloInstruction* index_gte =
      sort->AddInstruction(HloInstruction::CreateGetTupleElement(
          topk->shape().tuple_shapes(1), topk, 1));

  if (has_batch) {
    if (sort_dim == 0) {
      // Transpose back.
      value_gte = sort->AddInstruction(HloInstruction::CreateTranspose(
          ShapeUtil::MakeShape(element_type, {k, batch_size}), value_gte,
          {1, 0}));
      index_gte = sort->AddInstruction(HloInstruction::CreateTranspose(
          ShapeUtil::MakeShape(S32, {k, batch_size}), index_gte, {1, 0}));
    }
    if (data_shape.dimensions().size() > 2) {
      // Reshape back.
      std::vector<int64_t> shape_dim(data_shape.dimensions().begin(),
                                     data_shape.dimensions().end());
      shape_dim[sort_dim] = k;
      value_gte = sort->AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(element_type, shape_dim), value_gte));
      index_gte = sort->AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(S32, shape_dim), index_gte));
    }
  }
  return {topk, value_gte, index_gte};
}

absl::Status TopkRewriter::ReplaceSliceWithTopKOutput(
    HloInstruction* slice, HloInstruction* topk_output) {
  if (!ShapeUtil::SameDimensions(slice->shape(), topk_output->shape())) {
    return slice->ReplaceOperandWithDifferentShape(0, topk_output);
  }
  if (!slice->has_sharding() || topk_output->has_compatible_sharding(slice)) {
    return slice->ReplaceAllUsesWith(topk_output);
  }
  if (!topk_output->has_sharding()) {
    topk_output->copy_sharding(slice);
    return slice->ReplaceAllUsesWith(topk_output);
  }
  // `AddInstruction` copies `slice`'s sharding and metadata onto the copy.
  HloInstruction* copy = slice->AddInstruction(HloInstruction::CreateUnary(
      slice->shape(), HloOpcode::kCopy, topk_output));
  return slice->ReplaceAllUsesWith(copy);
}

absl::StatusOr<HloInstruction*> TopkRewriter::TransformPatternToCustomCall(
    HloInstruction* inst) {
  // Check if sort is in TopK.
  ComparisonOrder order;
  std::optional<int64_t> k =
      MatchSortInTopK(inst, &order, /*is_stable_expanded=*/nullptr,
                      /*allow_batch_reshape=*/true);
  if (!k) {
    return nullptr;
  }

  HloSortInstruction* sort = DynCast<HloSortInstruction>(inst);
  HloInstruction* data = sort->mutable_operand(0);
  // TopK custom calls do not preserve bounded-dynamic dimensions.
  if (data->shape().is_dynamic() || sort->shape().is_dynamic()) {
    return nullptr;
  }
  const PrimitiveType element_type = data->shape().element_type();

  if (element_type != F32 && element_type != BF16) {
    return nullptr;
  }

  // Sort dimension must be the first or last dimension.
  const int64_t sort_dim = sort->sort_dimension();
  if (sort_dim != 0 && sort_dim != data->shape().dimensions().size() - 1) {
    return nullptr;
  }
  if (*k == 0) {
    return nullptr;
  }

  // Profitability check.
  if (is_profitable_to_convert_ && !is_profitable_to_convert_(sort, *k)) {
    return nullptr;
  }

  TopKCustomCall topkcc = CreateTopKCustomCall(sort, k.value(), order);

  auto replace_stream_user = [&](HloInstruction* stream_user,
                                 HloInstruction* topk_output) -> absl::Status {
    if (stream_user->opcode() == HloOpcode::kSlice) {
      return ReplaceSliceWithTopKOutput(stream_user, topk_output);
    }
    std::optional<int64_t> reshaped_sort_dim = GetReshapedSortDimension(
        stream_user->operand(0)->shape(), stream_user->shape(), sort_dim);
    CHECK(reshaped_sort_dim.has_value())
        << "Expected batch-only reshape in TopkRewriter, got: "
        << stream_user->ToString();
    Shape reshaped_topk_shape = stream_user->shape();
    reshaped_topk_shape.set_dimensions(*reshaped_sort_dim, *k);
    HloInstruction* reshaped_topk = stream_user->AddInstruction(
        HloInstruction::CreateReshape(reshaped_topk_shape, topk_output));
    std::vector<HloInstruction*> reshape_users = stream_user->users();
    for (HloInstruction* slice : reshape_users) {
      ABSL_RETURN_IF_ERROR(ReplaceSliceWithTopKOutput(slice, reshaped_topk));
    }
    return absl::OkStatus();
  };

  std::vector<HloInstruction*> sort_users = sort->users();
  for (HloInstruction* user : sort_users) {
    if (sort->operand_count() == 2) {
      HloInstruction* gte = user;
      std::vector<HloInstruction*> gte_users = gte->users();
      for (HloInstruction* gte_user : gte_users) {
        if (gte->tuple_index() == 0) {
          ABSL_RETURN_IF_ERROR(replace_stream_user(gte_user, topkcc.value_gte));
        } else if (gte->tuple_index() == 1) {
          ABSL_RETURN_IF_ERROR(replace_stream_user(gte_user, topkcc.index_gte));
        } else {
          // The line below should be unreachable. MatchSortInTopK() already
          // checks that sort has either 1 or 2 operands. Reaching this line
          // indicates a programming error (not a bad input), so crashing is OK.
          LOG(FATAL) << "Sort with more than 2 output isn't supported in "
                        "topk rewriter";
        }
      }
    } else {
      ABSL_RETURN_IF_ERROR(replace_stream_user(user, topkcc.value_gte));
    }
  }

  return topkcc.topk;
}

absl::StatusOr<bool> TopkRewriter::TransformToCustomCall(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (HloComputation* comp : module->computations(execution_threads)) {
    for (HloInstruction* inst : comp->MakeInstructionPostOrder()) {
      ABSL_ASSIGN_OR_RETURN(HloInstruction * topkcc,
                       TransformPatternToCustomCall(inst));
      if (topkcc != nullptr) {
        VLOG(2) << "Rewritten Topk: " << topkcc->ToString();
        changed = true;
      }
    }
  }
  return changed;
}

absl::StatusOr<bool> TopkRewriter::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  ABSL_ASSIGN_OR_RETURN(auto transform_to_customcall_changed,
                   TransformToCustomCall(module, execution_threads));
  changed |= transform_to_customcall_changed;
  return changed;
}

namespace {

constexpr int32_t kLow16BitsLimit = int32_t{1} << 16;

bool HasSingleUserReadingOnlyTheValueOutput(const HloInstruction* inst) {
  return inst->user_count() == 1 &&
         inst->users().front()->opcode() == HloOpcode::kGetTupleElement &&
         inst->users().front()->tuple_index() == 0;
}

bool CanUsePackedBf16Sort(const HloCustomCallInstruction* call,
                          const HloComputation* comparator) {
  if (call->operand_count() != 1 || comparator == nullptr) {
    return false;
  }
  // If only values are used and the comparator takes only value parameters,
  // DecomposeTopKFallback emits a 1-operand sort(bf16) without pack/unpack
  // overhead.
  if (HasSingleUserReadingOnlyTheValueOutput(call) &&
      comparator->num_parameters() == 2) {
    return false;
  }
  const Shape& input_shape = call->operand(0)->shape();
  if (!input_shape.IsArray() || input_shape.is_dynamic() ||
      input_shape.dimensions().empty() || input_shape.element_type() != BF16 ||
      input_shape.dimensions().back() >= kLow16BitsLimit) {
    return false;
  }
  if (!call->shape().IsTuple() || call->shape().is_dynamic() ||
      call->shape().tuple_shapes().size() != 2) {
    return false;
  }
  const Shape& values_shape = call->shape().tuple_shapes(0);
  const Shape& indices_shape = call->shape().tuple_shapes(1);
  if (!values_shape.IsArray() || !indices_shape.IsArray() ||
      values_shape.element_type() != BF16 ||
      indices_shape.element_type() != S32 ||
      values_shape.dimensions().size() != input_shape.dimensions().size() ||
      !ShapeUtil::SameDimensions(values_shape, indices_shape)) {
    return false;
  }
  const int64_t last_dim = input_shape.dimensions().size() - 1;
  if (values_shape.dimensions(last_dim) > input_shape.dimensions(last_dim)) {
    return false;
  }
  for (int64_t i = 0; i < last_dim; ++i) {
    if (values_shape.dimensions(i) != input_shape.dimensions(i)) {
      return false;
    }
  }
  if (hlo_instruction_utils::GetTopKOrder(call) != ComparisonOrder::kTotal) {
    return false;
  }
  if (comparator->num_parameters() < 2 ||
      comparator->parameter_instruction(0)->shape().element_type() != BF16 ||
      comparator->parameter_instruction(1)->shape().element_type() != BF16) {
    return false;
  }
  std::optional<NanSafeGtMatch> matched = MatchNanSafeGt(comparator);
  return matched.has_value() && matched->order == ComparisonOrder::kTotal;
}

}  // namespace

class TopkDecomposerVisitor : public DfsHloRewriteVisitor {
 public:
  explicit TopkDecomposerVisitor(const TopkDecomposer::Options& options)
      : options_(options) {}

  absl::Status HandleCustomCall(HloInstruction* inst) override {
    if (options_.should_decompose && !options_.should_decompose(inst)) {
      return absl::OkStatus();
    }
    HloCustomCallInstruction* call = DynCast<HloCustomCallInstruction>(inst);
    if (call == nullptr || call->custom_call_target() != "TopK") {
      return absl::OkStatus();
    }
    HloComputation* comparator = call->to_apply();
    if (options_.enable_packed_bf16_sort &&
        CanUsePackedBf16Sort(call, comparator)) {
      return DecomposeTopKWithSorting(
          call, call->shape().tuple_shapes(0).dimensions().back());
    }
    return DecomposeTopKFallback(call, comparator);
  }

  absl::Status HandleTopK(HloInstruction* inst) override {
    if (options_.should_decompose && !options_.should_decompose(inst)) {
      return absl::OkStatus();
    }
    auto* topk = DynCast<HloTopKInstruction>(inst);

    // Use packed BF16 sort optimization when applicable: BF16 input with
    // largest=true, both values and indices used, and the last dimension size
    // fits in 16 bits so indices can be packed.
    if (options_.enable_packed_bf16_sort && topk->largest() &&
        topk->operand(0)->shape().element_type() == BF16 &&
        topk->operand(0)->shape().dimensions().back() < kLow16BitsLimit) {
      return DecomposeTopKWithSorting(topk, topk->k());
    }

    ABSL_ASSIGN_OR_RETURN(HloComputation * comparator,
                     CreateVariadicComparator(topk));
    return DecomposeTopKFallback(topk, comparator);
  }

 private:
  absl::StatusOr<HloComputation*> CreateVariadicComparator(
      HloInstruction* inst) {
    HloTopKInstruction* topk = DynCast<HloTopKInstruction>(inst);
    XlaBuilder b(absl::StrCat("comparator_", topk->name()));
    std::vector<PrimitiveType> ptypes = {
        topk->operand(0)->shape().element_type()};

    if (!HasSingleUserReadingOnlyTheValueOutput(inst)) {
      ptypes.emplace_back(PrimitiveType::S32);
    }

    XlaComputation comparison = topk->largest()
                                    ? CreateScalarGtComputation(ptypes, &b)
                                    : CreateScalarLtComputation(ptypes, &b);
    ABSL_ASSIGN_OR_RETURN(
        HloComputation * comparator,
        XlaComputationToHloComputation(comparison, topk->parent()->parent()));
    return comparator;
  }

  // Decompose BF16 TopK by packing values and indices into a single S32 value,
  // sorting, then unpacking. This avoids the two-operand sort and uses an
  // unstable single-operand sort on packed S32 values. The BF16 values occupy
  // the high 16 bits (in ones' complement form for correct ordering) and the
  // indices occupy the low 16 bits.
  //
  // This implementation constructs HLO directly rather than going through
  // XlaBuilder to avoid generating SetDimensionSize instructions that are
  // incompatible with while loop bodies on some GPU backends.
  absl::Status DecomposeTopKWithSorting(HloInstruction* call, int64_t k) {
    HloInstruction* input = call->mutable_operand(0);
    const Shape& input_shape = input->shape();
    int64_t rank = input_shape.dimensions().size();
    int64_t last_dim = rank - 1;

    constexpr int32_t kLow16BitsMask = kLow16BitsLimit - 1;
    constexpr int32_t kHigh16BitsMask = ~kLow16BitsMask;
    constexpr int32_t kAllNonSignBits = 0x7fffffff;

    HloComputation* parent_comp = call->parent();
    Shape s32_shape = ShapeUtil::ChangeElementType(input_shape, S32);
    Shape f32_shape = ShapeUtil::ChangeElementType(input_shape, F32);

    // Helper: broadcast an S32 scalar constant to the given shape.
    auto broadcast_s32 = [&](int32_t value, const Shape& shape) {
      return parent_comp->AddInstruction(HloInstruction::CreateBroadcast(
          shape,
          parent_comp->AddInstruction(HloInstruction::CreateConstant(
              LiteralUtil::CreateR0<int32_t>(value))),
          {}));
    };

    // Sign-magnitude to ones' complement conversion: converts IEEE 754 floats
    // (viewed as S32 after bitcast) to a representation where integer
    // comparison preserves float ordering.
    auto sign_mag_to_ones_comp = [&](HloInstruction* s32_input,
                                     const Shape& shape) {
      HloInstruction* non_sign = parent_comp->AddInstruction(
          HloInstruction::CreateBinary(shape, HloOpcode::kAnd, s32_input,
                                       broadcast_s32(kAllNonSignBits, shape)));
      HloInstruction* sign_mask = parent_comp->AddInstruction(
          HloInstruction::CreateBinary(shape, HloOpcode::kShiftRightArithmetic,
                                       s32_input, broadcast_s32(31, shape)));
      return parent_comp->AddInstruction(HloInstruction::CreateBinary(
          shape, HloOpcode::kXor, non_sign, sign_mask));
    };

    // Step 1: Convert BF16 -> F32 -> bitcast to S32.
    HloInstruction* input_f32 = parent_comp->AddInstruction(
        HloInstruction::CreateConvert(f32_shape, input));
    HloInstruction* input_s32 = parent_comp->AddInstruction(
        HloInstruction::CreateBitcastConvert(s32_shape, input_f32));

    // Step 2: Apply sign-magnitude to ones' complement conversion.
    HloInstruction* input_ones_comp =
        sign_mag_to_ones_comp(input_s32, s32_shape);

    // Step 3: OR with kLow16BitsMask to set low 16 bits, reversing the index
    // order for tie-breaking in the sort.
    HloInstruction* input_with_low_bits = parent_comp->AddInstruction(
        HloInstruction::CreateBinary(s32_shape, HloOpcode::kOr, input_ones_comp,
                                     broadcast_s32(kLow16BitsMask, s32_shape)));

    // Step 4: Create iota for indices.
    HloInstruction* iota = parent_comp->AddInstruction(
        HloInstruction::CreateIota(s32_shape, last_dim));

    // Step 5: XOR input with iota to pack values and indices together.
    HloInstruction* packed =
        parent_comp->AddInstruction(HloInstruction::CreateBinary(
            s32_shape, HloOpcode::kXor, input_with_low_bits, iota));

    // Step 6: Sort in descending order (GT comparator on S32, unstable).
    // Note: Even though we set is_stable=false on the HLO sort instruction,
    // the sort is inherently stable. Because the lower 16 bits embed the
    // unique iota index of each element, no two packed S32 keys can ever be
    // equal. Any tie in the upper 16 bits (BF16 values) is deterministically
    // broken by the original index order.
    XlaBuilder b(absl::StrCat("packed_comparator_", call->name()));
    XlaComputation gt_comp = CreateScalarGtComputation({S32}, &b);
    ABSL_ASSIGN_OR_RETURN(
        HloComputation * comparator,
        XlaComputationToHloComputation(gt_comp, parent_comp->parent()));

    HloInstruction* sorted = parent_comp->AddInstruction(
        HloInstruction::CreateSort(s32_shape, last_dim, {packed}, comparator,
                                   /*is_stable=*/false));

    // Step 7: Slice top-k elements.
    std::vector<int64_t> zeroes(rank, 0);
    std::vector<int64_t> ones(rank, 1);
    std::vector<int64_t> limits(input_shape.dimensions().begin(),
                                input_shape.dimensions().end());
    limits[last_dim] = k;
    Shape sliced_s32_shape = call->shape().tuple_shapes(1);  // S32[..., k]

    HloInstruction* sliced =
        parent_comp->AddInstruction(HloInstruction::CreateSlice(
            sliced_s32_shape, sorted, zeroes, limits, ones));

    // Step 8: Extract values. Apply ones' complement conversion back, mask
    // high 16 bits, bitcast to F32, convert to BF16.
    HloInstruction* sliced_ones_comp =
        sign_mag_to_ones_comp(sliced, sliced_s32_shape);
    HloInstruction* high_bits =
        parent_comp->AddInstruction(HloInstruction::CreateBinary(
            sliced_s32_shape, HloOpcode::kAnd, sliced_ones_comp,
            broadcast_s32(kHigh16BitsMask, sliced_s32_shape)));
    Shape sliced_f32_shape =
        ShapeUtil::ChangeElementType(sliced_s32_shape, F32);
    HloInstruction* values_f32 = parent_comp->AddInstruction(
        HloInstruction::CreateBitcastConvert(sliced_f32_shape, high_bits));
    HloInstruction* values =
        parent_comp->AddInstruction(HloInstruction::CreateConvert(
            call->shape().tuple_shapes(0), values_f32));

    // Step 9: Extract indices. XOR with kLow16BitsMask to invert the index
    // bits back, AND with kLow16BitsMask to isolate the index bits.
    HloInstruction* indices_xor =
        parent_comp->AddInstruction(HloInstruction::CreateBinary(
            sliced_s32_shape, HloOpcode::kXor, sliced,
            broadcast_s32(kLow16BitsMask, sliced_s32_shape)));
    HloInstruction* indices =
        parent_comp->AddInstruction(HloInstruction::CreateBinary(
            sliced_s32_shape, HloOpcode::kAnd, indices_xor,
            broadcast_s32(kLow16BitsMask, sliced_s32_shape)));

    // Step 10: Create tuple of (values, indices) and replace.
    ABSL_RETURN_IF_ERROR(ReplaceInstruction(
        call, parent_comp->AddInstruction(
                  HloInstruction::CreateTuple({values, indices}))));
    return absl::OkStatus();
  }

  absl::Status DecomposeTopKFallback(HloInstruction* call,
                                     HloComputation* variadic_comparator) {
    HloInstruction* input = call->mutable_operand(0);
    const Shape& input_shape = input->shape();
    int64_t rank = input_shape.dimensions().size();
    size_t sort_dimension = rank - 1;
    Shape iota_shape = input->shape();
    iota_shape.set_element_type(S32);
    bool is_stable = true;
    if (auto* topk_inst = DynCast<HloTopKInstruction>(call)) {
      is_stable = topk_inst->is_stable();
    } else if (auto* custom_call = DynCast<HloCustomCallInstruction>(call)) {
      is_stable = hlo_instruction_utils::IsTopKStable(custom_call);
    }
    std::vector<int64_t> zeroes(rank, 0);
    std::vector<int64_t> ones(rank, 1);

    // If only the topk values are necessary, skip the iota.
    if (HasSingleUserReadingOnlyTheValueOutput(call) &&
        variadic_comparator->num_parameters() == 2) {
      HloInstruction* sort = call->AddInstruction(
          HloInstruction::CreateSort(input->shape(), sort_dimension, {input},
                                     variadic_comparator, is_stable));
      ABSL_RETURN_IF_ERROR(ReplaceInstruction(
          call->users().front(),
          call->AddInstruction(HloInstruction::CreateSlice(
              call->shape().tuple_shapes(0), sort, zeroes,
              call->shape().tuple_shapes(0).dimensions(), ones))));
    } else {
      HloInstruction* iota = call->AddInstruction(HloInstruction::CreateIota(
          iota_shape, iota_shape.dimensions().size() - 1));
      HloInstruction* sort = call->AddInstruction(HloInstruction::CreateSort(
          ShapeUtil::MakeTupleShape({input->shape(), iota_shape}),
          sort_dimension, {input, iota}, variadic_comparator, is_stable));
      // Apply a slice to a tuple.
      auto slice_tuple = [&](const size_t index) {
        return call->AddInstruction(HloInstruction::CreateSlice(
            call->shape().tuple_shapes(index),
            call->AddInstruction(HloInstruction::CreateGetTupleElement(
                sort->shape().tuple_shapes(index), sort, index)),
            zeroes, call->shape().tuple_shapes(index).dimensions(), ones));
      };
      ABSL_RETURN_IF_ERROR(ReplaceInstruction(
          call, call->AddInstruction(HloInstruction::CreateTuple(
                    {slice_tuple(0), slice_tuple(1)}))));
    }
    return absl::OkStatus();
  }

 private:
  const TopkDecomposer::Options& options_;
};

absl::StatusOr<bool> TopkDecomposer::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  return TopkDecomposerVisitor(options_).RunOnModule(module, execution_threads);
}

namespace {

class TopkDecomposerFactory : public HloPassFactory {
 public:
  absl::string_view name() const override { return "topk-decomposer"; }

  absl::StatusOr<std::unique_ptr<HloPassInterface>> Create(
      const HloPassContext&, const HloPassOptions& options) const override {
    TopkDecomposer::Options decomposer_options;
    if (options.Get<bool>("only_topk_op").value_or(false)) {
      decomposer_options.should_decompose = HloPredicateIsOp<HloOpcode::kTopK>;
    }
    decomposer_options.enable_packed_bf16_sort =
        options.Get<bool>("enable_packed_bf16_sort").value_or(true);
    return std::make_unique<TopkDecomposer>(std::move(decomposer_options));
  }
};

const HloPassFactory* const kTopkDecomposerRegistration =
    RegisterHloPassFactory<TopkDecomposerFactory>();
const HloPassFactory* const kTopkRewriterRegistration =
    RegisterHloPassFactory<DefaultHloPassFactory<TopkRewriter>>(
        "topk-rewriter");

}  // namespace

}  // namespace xla
