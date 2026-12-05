/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/service/value_range.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/strings/str_cat.h"
#include "xla/comparison_util.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/primitive_util.h"
#include "xla/service/constant_value.h"
#include "xla/service/hlo_value.h"
#include "xla/xla_data.pb.h"

namespace xla {

std::optional<int64_t> Range::GetSingleSignedValue() const {
  if (!IsSingleValue()) {
    return std::nullopt;
  }
  return min_.GetSignedValue();
}

std::optional<int64_t> Range::GetSingleUnsignedValue() const {
  if (!IsSingleValue()) {
    return std::nullopt;
  }
  return min_.GetUnsignedValue();
}

std::string Range::ToString() const {
  if (IsEmpty()) {
    return std::string("Empty");
  }
  if (IsSingleValue()) {
    return min_.ToString();
  }
  return absl::StrCat(
      "min: ", min_.ToString(),
      " max: ", IsBounded() ? max_.value().ToString() : "Unknown",
      " step: ", IsStepKnown() ? step_.value().ToString() : "Unknown");
}

std::optional<ConstantValue> FindStepForBinaryOp(const Range& lhs,
                                                 const Range& rhs) {
  if (!lhs.IsStepKnown() || !rhs.IsStepKnown()) {
    return std::nullopt;
  }
  if (lhs.IsSingleValue()) {
    return rhs.step();
  }
  if (rhs.IsSingleValue()) {
    return lhs.step();
  }
  if (lhs.step()->eq(rhs.step().value())) {
    return lhs.step();
  }
  return std::nullopt;
}

// Helper function that updates the known_ranges map and returns the range.
Range RecordAndReturnRange(
    const Range& range, const HloInstruction* instr,
    absl::flat_hash_map<const HloInstruction*, Range>& known_ranges) {
  known_ranges[instr] = range;
  VLOG(5) << "Computed range for: " << instr->name() << " -> "
          << range.ToString();
  return range;
}

namespace {
std::optional<ConstantValue> NormalizeToType(const ConstantValue& value,
                                             int32_t bitwidth, bool is_signed) {
  ConstantValue normalized(value.GetUnsignedValue(), bitwidth, is_signed);
  ConstantValue roundtrip(normalized.GetUnsignedValue(), value.GetBitwidth(),
                          value.IsSigned());
  const bool value_neg = value.IsSigned() && value.GetSignedValue() < 0;
  const bool norm_neg = is_signed && normalized.GetSignedValue() < 0;
  if (roundtrip != value || value_neg != norm_neg) {
    return std::nullopt;
  }
  return normalized;
}

ConstantValue TypeMax(PrimitiveType type) {
  const int32_t bitwidth = primitive_util::BitWidth(type);
  const bool is_signed = primitive_util::IsSignedIntegralType(type);
  return ConstantValue(
      is_signed ? (uint64_t{1} << (bitwidth - 1)) - 1 : ~uint64_t{0}, bitwidth,
      is_signed);
}

Range NormalizeRangeToType(const Range& range, PrimitiveType type) {
  if (range.IsEmpty() || !primitive_util::IsIntegralType(type)) {
    return Range{};
  }
  const int32_t bitwidth = primitive_util::BitWidth(type);
  const bool is_signed = primitive_util::IsSignedIntegralType(type);
  std::optional<ConstantValue> min =
      NormalizeToType(range.min(), bitwidth, is_signed);
  if (!min.has_value()) {
    return Range{};
  }
  if (!range.IsBounded()) {
    return Range{*min, std::nullopt, range.step(), range.IsLinear()};
  }
  std::optional<ConstantValue> max =
      NormalizeToType(*range.max(), bitwidth, is_signed);
  if (!max.has_value() || max->lt(*min)) {
    return Range{};
  }
  return Range{*min, *max, range.step(), range.IsLinear()};
}
}  // namespace

// Identify the value ranges of a scalar HLO with a integer type. It returns
// a range of values that the instruction can have.
Range RecursivelyIdentifyRange(
    const HloInstruction* instr,
    absl::flat_hash_map<const HloInstruction*, Range>& known_ranges,
    const HloDataflowAnalysis* dataflow_analysis) {
  // Non scalar or non-integer HLO. Abort.
  if ((!instr->shape().AreAllLeavesIntegers() &&
       instr->shape().element_type() != PRED) ||
      (instr->shape().IsArray() && !instr->shape().dimensions().empty())) {
    return Range{};
  }
  VLOG(5) << "Computing Range for " << instr->ToString();
  auto it = known_ranges.find(instr);
  if (it != known_ranges.end()) {
    VLOG(5) << "Found range: " << it->second.ToString();
    return it->second;
  } else if (dataflow_analysis != nullptr) {
    auto value_set = dataflow_analysis->GetFlattenedValueSet(instr);
    // We could be smarter here by merging the ranges, but it's likely not worth
    // the complexity at this point.
    const std::vector<const HloValue*>& values = value_set.values();
    if (values.size() == 1) {
      for (const HloPosition& position : values.at(0)->positions()) {
        auto it = known_ranges.find(position.instruction);
        if (it != known_ranges.end()) {
          VLOG(5) << "Found range in defining instruction: "
                  << it->second.ToString();
          return it->second;
        }
      }
    }
  }
  switch (instr->opcode()) {
    case HloOpcode::kParameter: {
      // handle a case when we get kParameter inside fusion
      if (instr->parent()->IsFusionComputation()) {
        return RecursivelyIdentifyRange(
            instr->parent()->FusionInstruction()->operand(
                instr->parameter_number()),
            known_ranges, dataflow_analysis);
      }
      // TODO(b/489052441): possibly handle other parameters.
      return Range{};
    }
    case HloOpcode::kGetTupleElement: {
      if (dataflow_analysis != nullptr) {
        auto value_set = dataflow_analysis->GetFlattenedValueSet(instr);
        const std::vector<const HloValue*>& values = value_set.values();
        if (values.size() != 1) {
          VLOG(5) << "Ambiguous value set";
          return Range{};
        }
        HloInstruction* defining_instruction =
            values.at(0)->defining_instruction();
        if (defining_instruction != nullptr) {
          return RecursivelyIdentifyRange(defining_instruction, known_ranges,
                                          dataflow_analysis);
        }
      }
      return Range{};
    }
    case HloOpcode::kCompare: {
      VLOG(5) << "Handling Compare";
      Range lhs = RecursivelyIdentifyRange(instr->operand(0), known_ranges,
                                           dataflow_analysis);
      Range rhs = RecursivelyIdentifyRange(instr->operand(1), known_ranges,
                                           dataflow_analysis);
      VLOG(5) << "Returned Rhs: " << rhs.ToString()
              << " Lhs: " << lhs.ToString();
      // Only kLt supported right now.
      if (instr->comparison_direction() != ComparisonDirection::kLt) {
        return Range{};
      }
      if (lhs.IsEmpty() || rhs.IsEmpty() || !lhs.IsBounded() ||
          !rhs.IsBounded()) {
        return Range{};
      }
      if (lhs.max()->lt(rhs.min())) {
        return RecordAndReturnRange(
            Range{ConstantValue::GetOne(/*bitwidth=*/1, /*is_signed=*/false),
                  ConstantValue::GetOne(/*bitwidth=*/1, /*is_signed=*/false),
                  /*is_linear=*/true},
            instr, known_ranges);
      }
      if (!lhs.min().lt(rhs.max().value())) {
        return RecordAndReturnRange(
            Range{ConstantValue::GetZero(/*bitwidth=*/1, /*is_signed=*/false),
                  ConstantValue::GetZero(/*bitwidth=*/1, /*is_signed=*/false),
                  /*is_linear=*/true},
            instr, known_ranges);
      }
      return Range{};
    }
    case HloOpcode::kConstant: {
      if (instr->shape().element_type() == PRED &&
          instr->shape().dimensions().empty()) {
        if (instr->literal().IsAll(true)) {
          return RecordAndReturnRange(
              Range{ConstantValue::GetOne(/*bitwidth=*/1, /*is_signed=*/false),
                    ConstantValue::GetOne(/*bitwidth=*/1, /*is_signed=*/false),
                    /*is_linear=*/true},
              instr, known_ranges);
        }
        return RecordAndReturnRange(
            Range{ConstantValue::GetZero(/*bitwidth=*/1, /*is_signed=*/false),
                  ConstantValue::GetZero(/*bitwidth=*/1, /*is_signed=*/false),
                  /*is_linear=*/true},
            instr, known_ranges);
      }
      if (!instr->shape().AreAllLeavesIntegers()) {
        return Range{};
      }
      VLOG(5) << "Handling Constant";
      const int64_t bitwidth =
          primitive_util::BitWidth(instr->shape().element_type());
      const bool is_signed =
          primitive_util::IsSignedIntegralType(instr->shape().element_type());
      if (is_signed) {
        const int64_t value = *instr->literal().GetFirstInteger();
        return RecordAndReturnRange(
            Range{ConstantValue::GetSigned(value, bitwidth),
                  ConstantValue::GetSigned(value, bitwidth),
                  ConstantValue::GetOne(/*bitwidth=*/1, /*is_signed=*/false),
                  /*is_linear=*/true},
            instr, known_ranges);
      }
      const uint64_t value = *instr->literal().GetFirstInteger();
      return RecordAndReturnRange(
          Range{ConstantValue::GetUnsigned(value, bitwidth),
                ConstantValue::GetUnsigned(value, bitwidth),
                ConstantValue::GetOne(/*bitwidth=*/1, /*is_signed=*/false),
                /*is_linear=*/true},
          instr, known_ranges);
    }
    case HloOpcode::kAdd: {
      if (!instr->shape().AreAllLeavesIntegers()) {
        return Range{};
      }
      VLOG(5) << "Handling Add";
      Range lhs = NormalizeRangeToType(
          RecursivelyIdentifyRange(instr->operand(0), known_ranges,
                                   dataflow_analysis),
          instr->shape().element_type());
      Range rhs = NormalizeRangeToType(
          RecursivelyIdentifyRange(instr->operand(1), known_ranges,
                                   dataflow_analysis),
          instr->shape().element_type());
      VLOG(5) << "Returned Rhs: " << rhs.ToString()
              << " Lhs: " << lhs.ToString();
      if (lhs.IsEmpty() || rhs.IsEmpty()) {
        return Range{};
      }
      const ConstantValue type_max = TypeMax(instr->shape().element_type());
      std::optional<ConstantValue> min = lhs.min().CheckedAdd(rhs.min());
      std::optional<ConstantValue> max =
          lhs.max().value_or(type_max).CheckedAdd(rhs.max().value_or(type_max));
      if (!min.has_value() || !max.has_value()) {
        VLOG(5) << "Add wrapped";
        return Range{};
      }
      std::optional<ConstantValue> step = FindStepForBinaryOp(lhs, rhs);
      return RecordAndReturnRange(
          Range{*min, (lhs.IsBounded() && rhs.IsBounded()) ? max : std::nullopt,
                step, lhs.IsLinear() && rhs.IsLinear()},
          instr, known_ranges);
    }
    case HloOpcode::kMultiply: {
      if (!instr->shape().AreAllLeavesIntegers()) {
        return Range{};
      }
      VLOG(5) << "Handling Multiply";
      Range lhs = NormalizeRangeToType(
          RecursivelyIdentifyRange(instr->operand(0), known_ranges,
                                   dataflow_analysis),
          instr->shape().element_type());
      Range rhs = NormalizeRangeToType(
          RecursivelyIdentifyRange(instr->operand(1), known_ranges,
                                   dataflow_analysis),
          instr->shape().element_type());
      VLOG(5) << "Returned Rhs: " << rhs.ToString()
              << " Lhs: " << lhs.ToString();
      if (lhs.IsEmpty() || rhs.IsEmpty()) {
        return Range{};
      }
      // We only handle multiplication of a single value with a range.
      if (!lhs.IsSingleValue() && !rhs.IsSingleValue()) {
        return Range{};
      }
      ConstantValue single_value = lhs.IsSingleValue() ? lhs.min() : rhs.min();
      Range operand_range = lhs.IsSingleValue() ? rhs : lhs;
      const bool is_neg =
          single_value.IsSigned() && single_value.GetSignedValue() < 0;
      // Check unbounded upper bound overflow against `type_max` and reject
      // negative multipliers (`Range` requires a finite `min_` and cannot
      // represent a negated unbounded interval; callers such as
      // `TpuIndexedInstructionAnalyzer` and `kCompare` still treat unbounded
      // ranges as potentially wrapping).
      const ConstantValue type_max = TypeMax(instr->shape().element_type());
      std::optional<ConstantValue> min =
          operand_range.min().CheckedMul(single_value);
      std::optional<ConstantValue> max =
          operand_range.max().value_or(type_max).CheckedMul(single_value);
      if (!min.has_value() || !max.has_value() ||
          (!operand_range.IsBounded() && is_neg)) {
        return Range{};
      }
      // When multiplying with a constant, min, max, and step are all
      // multiplied by the single value.
      if (operand_range.IsBounded()) {
        if (is_neg) {
          std::swap(min, max);
        }
        if (!operand_range.IsStepKnown()) {
          return RecordAndReturnRange(
              Range{*min, *max, operand_range.IsLinear()}, instr, known_ranges);
        }
        ConstantValue step = operand_range.step()->mul(
            is_neg ? ConstantValue::GetZero(64, true).sub(single_value)
                   : single_value);
        // Zero or negative step makes it difficult to simulate the range;
        // update it to 1.
        if (step.GetSignedValue() <= 0) {
          step = ConstantValue::GetOne(/*bitwidth=*/64, /*is_signed=*/true);
        }
        return RecordAndReturnRange(
            Range{*min, *max, step, operand_range.IsLinear()}, instr,
            known_ranges);
      }
      if (!operand_range.IsStepKnown()) {
        return RecordAndReturnRange(
            Range{*min, std::nullopt, operand_range.IsLinear()}, instr,
            known_ranges);
      }
      ConstantValue step = operand_range.step()->mul(single_value);
      // Zero step makes it difficult to simulate the range; update it to 1.
      if (step.GetSignedValue() == 0) {
        step = ConstantValue::GetOne(/*bitwidth=*/64, /*is_signed=*/true);
      }
      return RecordAndReturnRange(
          Range{*min, std::nullopt, step, operand_range.IsLinear()}, instr,
          known_ranges);
    }
    case HloOpcode::kSelect: {
      VLOG(5) << "Handling Select: " << instr->ToString();
      const HloInstruction* cmp = instr->operand(0);
      Range cmp_range =
          RecursivelyIdentifyRange(cmp, known_ranges, dataflow_analysis);
      // Support only when the select has a constant value as condition.
      if (cmp_range.IsEmpty() || !cmp_range.IsSingleValue()) {
        VLOG(5) << "Select failed";
        return Range{};
      }
      if (cmp_range.GetSingleSignedValue() == 0) {
        return RecordAndReturnRange(
            RecursivelyIdentifyRange(instr->operand(2), known_ranges,
                                     dataflow_analysis),
            instr, known_ranges);
      }
      return RecordAndReturnRange(
          RecursivelyIdentifyRange(instr->operand(1), known_ranges,
                                   dataflow_analysis),
          instr, known_ranges);
    }
    case HloOpcode::kSubtract: {
      if (!instr->shape().AreAllLeavesIntegers()) {
        return Range{};
      }
      VLOG(5) << "Handling Subtract";
      Range lhs = NormalizeRangeToType(
          RecursivelyIdentifyRange(instr->operand(0), known_ranges,
                                   dataflow_analysis),
          instr->shape().element_type());
      Range rhs = NormalizeRangeToType(
          RecursivelyIdentifyRange(instr->operand(1), known_ranges,
                                   dataflow_analysis),
          instr->shape().element_type());
      VLOG(5) << "Returned Rhs: " << rhs.ToString()
              << " Lhs: " << lhs.ToString();
      if (lhs.IsEmpty() || rhs.IsEmpty()) {
        return Range{};
      }
      if (!rhs.IsBounded()) {
        VLOG(5) << "Subtract unbounded from bounded is not representable with "
                   "a range";
        return Range{};
      }
      const ConstantValue type_max = TypeMax(instr->shape().element_type());
      std::optional<ConstantValue> min = lhs.min().CheckedSub(*rhs.max());
      std::optional<ConstantValue> max =
          lhs.max().value_or(type_max).CheckedSub(rhs.min());
      if (!min.has_value() || !max.has_value()) {
        VLOG(5) << "Subtract wrapped";
        return Range{};
      }
      return RecordAndReturnRange(
          Range{*min, lhs.IsBounded() ? max : std::nullopt,
                FindStepForBinaryOp(lhs, rhs),
                lhs.IsLinear() && rhs.IsLinear()},
          instr, known_ranges);
    }
    case HloOpcode::kNegate: {
      if (!instr->shape().AreAllLeavesIntegers()) {
        return Range{};
      }

      Range operand_range = NormalizeRangeToType(
          RecursivelyIdentifyRange(instr->operand(0), known_ranges,
                                   dataflow_analysis),
          instr->shape().element_type());
      if (operand_range.IsEmpty()) {
        return Range{};
      }

      // We need a zero to perform the mathematical negation (0 - x)
      ConstantValue zero = ConstantValue::GetZero(
          operand_range.min().GetBitwidth(), operand_range.min().IsSigned());

      // If it is a bounded range [min, max], the negated range is [-max, -min]
      if (operand_range.IsBounded()) {
        std::optional<ConstantValue> new_min =
            zero.CheckedSub(*operand_range.max());
        std::optional<ConstantValue> new_max =
            zero.CheckedSub(operand_range.min());
        if (!new_min.has_value() || !new_max.has_value()) {
          return Range{};
        }

        // We drop the step calculation for ranges with multiple values to
        // safely avoid bitwidth mismatches; the linearity flag is enough for
        // the pipeliner.
        std::optional<ConstantValue> step =
            operand_range.IsSingleValue()
                ? std::make_optional(ConstantValue::GetOne(/*bitwidth=*/1,
                                                           /*is_signed=*/false))
                : std::nullopt;
        return RecordAndReturnRange(
            Range{*new_min, *new_max, step, operand_range.IsLinear()}, instr,
            known_ranges);
      }

      // XLA's Range class doesn't represent [-infinity, max] well,
      // so if the range is unbounded, we safely bail out.
      return Range{};
    }
    default:
      break;
  }
  VLOG(5) << "Unsupported instruction: " << instr->ToString();
  return Range{};
}

}  // namespace xla
