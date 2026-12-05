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

#include "xla/hlo/utils/sort_utils.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "xla/comparison_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/primitive_util.h"
#include "xla/service/pattern_matcher.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

namespace m = match;

// Returns whether the given instruction is a floating-point constant literal
// representing NaN.
bool MatchConstNan(const HloInstruction* op) {
  const auto* const_nan = DynCast<HloConstantInstruction>(op);
  if (const_nan == nullptr) {
    return false;
  }
  return const_nan->literal().GetAsString({}) == "nan";
}

// Matches the HLO pattern used to ensure NumPy sort order (canonicalizing
// zeros and NaNs). This is how JAX lowers `lax.sort` to HLO comparators:
//   Select(Compare(param, param, NE), NaN,
//                                     Select(Compare(param, 0, EQ), 0, param))
// Returns the parameter number if matched, or -1 otherwise.
int64_t MatchCanonicalizedZerosAndNans(const HloInstruction* select) {
  const HloInstruction* param_nan1 = nullptr;
  const HloInstruction* param_nan2 = nullptr;
  const HloInstruction* param_zero = nullptr;
  const HloInstruction* param_fallback = nullptr;
  const HloInstruction* maybe_const_nan = nullptr;
  if (!Match(
          select,
          m::Select(
              m::Compare(m::Parameter(&param_nan1), m::Parameter(&param_nan2))
                  .WithComparisonDirection(ComparisonDirection::kNe),
              m::Constant(&maybe_const_nan),
              m::Select(m::Compare(m::Parameter(&param_zero),
                                   m::ConstantEffectiveScalar(0))
                            .WithComparisonDirection(ComparisonDirection::kEq),
                        m::ConstantEffectiveScalar(0),
                        m::Parameter(&param_fallback)))) ||
      param_nan1 != param_nan2 || param_nan1 != param_zero ||
      param_nan1 != param_fallback) {
    return -1;
  }
  if (!MatchConstNan(maybe_const_nan)) {
    return -1;
  }
  return param_nan1->parameter_number();
}

// Matches an operand of a NumPy sort comparator. This handles both:
// 1. Pre-ComparisonExpander: Select(isnan, nan, Select(is_zero, 0, param))
// 2. Post-ComparisonExpander: Select(is_neg, xor/sub,
//                                            bitcast(select_canonical))
// Returns the parameter number if matched, or -1 otherwise.
int64_t MatchNumpySortParameter(const HloInstruction* operand) {
  if (operand == nullptr) {
    return -1;
  }

  // 1. Direct canonicalized select (pre-ComparisonExpander).
  int64_t param_idx = MatchCanonicalizedZerosAndNans(operand);
  if (param_idx != -1) {
    return param_idx;
  }

  // 2. Expanded TotalOrder integer mapping (post-ComparisonExpander):
  // Select(Compare(bitcast, 0, LT), Xor(max_val, bitcast), bitcast)
  if (operand->opcode() != HloOpcode::kSelect) {
    return -1;
  }

  const HloInstruction* bitcast = operand->operand(2);
  if (bitcast->opcode() != HloOpcode::kBitcastConvert) {
    return -1;
  }

  const HloInstruction* cond = operand->operand(0);
  if (cond->opcode() != HloOpcode::kCompare) {
    return -1;
  }
  auto* compare_cond = Cast<HloCompareInstruction>(cond);
  if (compare_cond->comparison_direction() != ComparisonDirection::kLt ||
      compare_cond->operand(0) != bitcast) {
    return -1;
  }

  const HloInstruction* flipped = operand->operand(1);
  if (flipped->opcode() != HloOpcode::kXor &&
      flipped->opcode() != HloOpcode::kSubtract) {
    return -1;
  }
  if (flipped->operand(0) != bitcast && flipped->operand(1) != bitcast) {
    return -1;
  }

  return MatchCanonicalizedZerosAndNans(bitcast->operand(0));
}

}  // namespace

std::pair<int64_t, int64_t> MatchNumpySortComparator(
    const HloCompareInstruction* compare) {
  if (compare == nullptr) {
    return {-1, -1};
  }
  if (compare->order() == ComparisonOrder::kWeak) {
    const auto* param0 = DynCast<HloParameterInstruction>(compare->operand(0));
    const auto* param1 = DynCast<HloParameterInstruction>(compare->operand(1));
    if (param0 && param1) {
      return {param0->parameter_number(), param1->parameter_number()};
    }
    return {-1, -1};
  }
  return {MatchNumpySortParameter(compare->operand(0)),
          MatchNumpySortParameter(compare->operand(1))};
}

std::pair<int64_t, int64_t> MatchSimpleSortComparator(
    const HloCompareInstruction* compare) {
  // WEAK order is handled by MatchNumpySortComparator. TOTAL order is kept
  // here because integer comparisons always use TOTAL order and GPU CUB radix
  // sort natively implements IEEE-754 totalOrder for kDefaultOrder on floats.
  if (compare == nullptr || compare->order() == ComparisonOrder::kWeak) {
    return {-1, -1};
  }
  const auto* param0 = DynCast<HloParameterInstruction>(compare->operand(0));
  const auto* param1 = DynCast<HloParameterInstruction>(compare->operand(1));
  if (param0 && param1) {
    return {param0->parameter_number(), param1->parameter_number()};
  }
  return {-1, -1};
}

std::optional<NanSafeGtMatch> MatchNanSafeGt(const HloComputation* comp) {
  auto scalar_const = [](auto value) {
    return m::AnyOf<HloInstruction>(m::ConstantScalar(value),
                                    m::Broadcast(m::ConstantScalar(value))
                                        .WithShape(m::Shape().WithDims({})));
  };
  auto match_bitcast_f32 = [&](int64_t parameter_number) {
    auto param = m::Parameter(parameter_number)
                     .WithShape(m::Shape().WithElementType(F32));
    auto param_s32 =
        m::BitcastConvert(param).WithShape(m::Shape().WithElementType(S32));
    auto param_u32 =
        m::BitcastConvert(param).WithShape(m::Shape().WithElementType(U32));
    return m::Select(
        m::Lt(param_s32, scalar_const(0)),
        m::BitcastConvert(
            m::Subtract(scalar_const(std::numeric_limits<int32_t>::max()),
                        param_u32))
            .WithShape(m::Shape().WithElementType(S32)),
        param_s32);
  };

  auto match_bitcast_f32_with_convert = [&](int64_t parameter_number) {
    auto param = m::Parameter(parameter_number)
                     .WithShape(m::Shape().WithElementType(F32));
    auto param_s32 =
        m::BitcastConvert(param).WithShape(m::Shape().WithElementType(S32));
    auto param_u32 =
        m::BitcastConvert(param).WithShape(m::Shape().WithElementType(U32));
    auto max_u32 = m::Convert(scalar_const(std::numeric_limits<int32_t>::max()))
                       .WithShape(m::Shape().WithElementType(U32));
    return m::Select(m::Lt(param_s32, scalar_const(0)),
                     m::BitcastConvert(m::Subtract(max_u32, param_u32))
                         .WithShape(m::Shape().WithElementType(S32)),
                     param_s32);
  };

  auto match_bitcast_bf16 = [&](int64_t parameter_number) {
    auto param = m::Convert(m::Parameter(parameter_number)
                                .WithShape(m::Shape().WithElementType(BF16)))
                     .WithShape(m::Shape().WithElementType(F32));
    auto param_s32 =
        m::BitcastConvert(param).WithShape(m::Shape().WithElementType(S32));
    auto param_u32 =
        m::BitcastConvert(param).WithShape(m::Shape().WithElementType(U32));
    return m::Select(
        m::Lt(param_s32, scalar_const(0)),
        m::BitcastConvert(
            m::Subtract(scalar_const(std::numeric_limits<int32_t>::max()),
                        param_u32))
            .WithShape(m::Shape().WithElementType(S32)),
        param_s32);
  };

  auto match_bitcast_bf16_with_convert = [&](int64_t parameter_number) {
    auto param = m::Convert(m::Parameter(parameter_number)
                                .WithShape(m::Shape().WithElementType(BF16)))
                     .WithShape(m::Shape().WithElementType(F32));
    auto param_s32 =
        m::BitcastConvert(param).WithShape(m::Shape().WithElementType(S32));
    auto param_u32 =
        m::BitcastConvert(param).WithShape(m::Shape().WithElementType(U32));
    auto max_u32 = m::Convert(scalar_const(std::numeric_limits<int32_t>::max()))
                       .WithShape(m::Shape().WithElementType(U32));
    return m::Select(m::Lt(param_s32, scalar_const(0)),
                     m::BitcastConvert(m::Subtract(max_u32, param_u32))
                         .WithShape(m::Shape().WithElementType(S32)),
                     param_s32);
  };

  auto match_generic_iec559 = [&](int64_t parameter_number,
                                  PrimitiveType fp_type,
                                  PrimitiveType int_type) {
    auto param = m::Parameter(parameter_number)
                     .WithShape(m::Shape().WithElementType(fp_type));
    auto signed_value = m::BitcastConvert(param).WithShape(
        m::Shape().WithElementType(int_type));
    int64_t bit_width = primitive_util::BitWidth(fp_type);
    auto max_value = scalar_const(LsbMask<uint64_t>(bit_width - 1));
    auto flipped_value = m::XorAnyOrder(max_value, signed_value);
    auto is_negative = m::Lt(signed_value, scalar_const(0));
    return m::Select(is_negative, flipped_value, signed_value);
  };

  auto match_generic_iec559_with_convert =
      [&](int64_t parameter_number, PrimitiveType param_type,
          PrimitiveType fp_type, PrimitiveType int_type) {
        auto param = m::Parameter(parameter_number)
                         .WithShape(m::Shape().WithElementType(param_type));
        auto convert =
            m::Convert(param).WithShape(m::Shape().WithElementType(fp_type));
        auto signed_value = m::BitcastConvert(convert).WithShape(
            m::Shape().WithElementType(int_type));
        int64_t bit_width = primitive_util::BitWidth(fp_type);
        auto max_value = scalar_const(LsbMask<uint64_t>(bit_width - 1));
        auto flipped_value = m::XorAnyOrder(max_value, signed_value);
        auto is_negative = m::Lt(signed_value, scalar_const(0));
        return m::Select(is_negative, flipped_value, signed_value);
      };

  auto match_s32 = [](int64_t parameter_number) {
    auto param = m::Parameter(parameter_number)
                     .WithShape(m::Shape().WithElementType(S32));
    return param;
  };

  auto not_weak_order = [](const HloInstruction* instr) {
    return instr->comparison_order() != ComparisonOrder::kWeak;
  };

  HloInstruction* cmp = nullptr;
  auto match_compare = [&](PrimitiveType type, int64_t lhs_param,
                           int64_t rhs_param) {
    auto param0 =
        m::Parameter(lhs_param).WithShape(m::Shape().WithElementType(type));
    auto param1 =
        m::Parameter(rhs_param).WithShape(m::Shape().WithElementType(type));
    return m::Gt(&cmp, param0, param1).WithPredicate(not_weak_order);
  };

  auto match_default_compare = [&](PrimitiveType type, int64_t lhs_param,
                                   int64_t rhs_param) {
    auto params_with_type = [&](int64_t i, PrimitiveType t) {
      return m::Parameter(i).WithShape(m::Shape().WithElementType(t));
    };
    auto params = std::vector(
        {// Values
         params_with_type(lhs_param, type), params_with_type(rhs_param, type),
         // Indices
         params_with_type(2, S32), params_with_type(3, S32)});
    auto const_true = scalar_const(true);
    auto values_gt =
        m::Gt(&cmp, params[0], params[1]).WithPredicate(not_weak_order);
    return m::Select(const_true, values_gt, const_true);
  };

  auto match_key_compare =
      [&](HloInstruction* key_root, int64_t lhs_param,
          int64_t rhs_param) -> std::optional<ComparisonOrder> {
    if (Match(key_root, m::Gt(match_generic_iec559(lhs_param, F32, S32),
                              match_generic_iec559(rhs_param, F32, S32))) ||
        Match(key_root, m::Gt(match_generic_iec559(lhs_param, BF16, S16),
                              match_generic_iec559(rhs_param, BF16, S16))) ||
        Match(key_root, m::Gt(match_generic_iec559_with_convert(lhs_param, BF16,
                                                                F32, S32),
                              match_generic_iec559_with_convert(rhs_param, BF16,
                                                                F32, S32))) ||
        Match(key_root, m::Gt(match_bitcast_f32(lhs_param),
                              match_bitcast_f32(rhs_param))) ||
        Match(key_root, m::Gt(match_bitcast_bf16(lhs_param),
                              match_bitcast_bf16(rhs_param))) ||
        Match(key_root, m::Gt(match_bitcast_f32_with_convert(lhs_param),
                              match_bitcast_f32_with_convert(rhs_param))) ||
        Match(key_root, m::Gt(match_bitcast_bf16_with_convert(lhs_param),
                              match_bitcast_bf16_with_convert(rhs_param))) ||
        Match(key_root, m::Gt(match_s32(lhs_param), match_s32(rhs_param)))) {
      return ComparisonOrder::kTotal;
    }
    cmp = nullptr;
    for (auto type : {BF16, F32, S32, U32}) {
      if (Match(key_root, match_compare(type, lhs_param, rhs_param)) ||
          Match(key_root, match_default_compare(type, lhs_param, rhs_param))) {
        if (cmp != nullptr) {
          return cmp->comparison_order();
        }
      }
    }
    return std::nullopt;
  };

  HloInstruction* root = comp->root_instruction();
  // If the sort comparator was expanded by StableSortExpander, the root is
  // Select(Eq(old_root, cloned_root), Lt(Parameter(2), Parameter(3)),
  // old_root), where cloned_root computes the same key comparison with swapped
  // parameters (1, 0).
  HloInstruction* eq = nullptr;
  HloInstruction* old_root = nullptr;
  if (Match(root, m::Select(m::Eq(&eq, m::Op(), m::Op()),
                            m::Lt(m::Parameter(2), m::Parameter(3)),
                            m::Op(&old_root))) &&
      (eq->operand(0) == old_root || eq->operand(1) == old_root)) {
    HloInstruction* cloned_root = eq->operand(0) == old_root
                                      ? eq->mutable_operand(1)
                                      : eq->mutable_operand(0);
    std::optional<ComparisonOrder> lhs_order =
        match_key_compare(old_root, 0, 1);
    std::optional<ComparisonOrder> rhs_order =
        match_key_compare(cloned_root, 1, 0);
    if (lhs_order.has_value() && lhs_order == rhs_order) {
      return NanSafeGtMatch{*lhs_order, /*is_stable_expanded=*/true};
    }
    return std::nullopt;
  }

  std::optional<ComparisonOrder> order = match_key_compare(root, 0, 1);
  if (!order.has_value()) {
    return std::nullopt;
  }
  return NanSafeGtMatch{*order, /*is_stable_expanded=*/false};
}

}  // namespace xla
