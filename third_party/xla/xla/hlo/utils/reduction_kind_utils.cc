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

#include "xla/hlo/utils/reduction_kind_utils.h"

#include <memory>
#include <optional>

#include "absl/base/optimization.h"
#include "xla/core/collectives/reduction_kind.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {

std::optional<ReductionKind> OpcodeToReductionKind(HloOpcode hlo_opcode,
                                                   PrimitiveType type) {
  switch (hlo_opcode) {
    case HloOpcode::kAdd:
      return ReductionKind::SUM;
    case HloOpcode::kMultiply:
      return ReductionKind::PRODUCT;
    case HloOpcode::kMinimum:
      return ReductionKind::MIN;
    case HloOpcode::kMaximum:
      return ReductionKind::MAX;
    case HloOpcode::kAnd:
      return type == PRED ? std::optional<ReductionKind>(ReductionKind::MIN)
                          : std::nullopt;
    case HloOpcode::kOr:
      return type == PRED ? std::optional<ReductionKind>(ReductionKind::MAX)
                          : std::nullopt;
    default:
      return std::nullopt;
  }
}

// Match the instruction to a reduction kind. We can represent and/or of pred as
// min/max. This works because pred is stored as an 8-bit int of value 0 or 1.
std::optional<ReductionKind> MatchReductionInstruction(
    const HloInstruction* hlo) {
  PrimitiveType type = hlo->shape().element_type();
  return OpcodeToReductionKind(hlo->opcode(), type);
}

std::optional<ReductionKind> MatchReductionComputation(
    const HloComputation* computation) {
  namespace m = match;
  const HloInstruction* root = computation->root_instruction();
  auto kind = MatchReductionInstruction(root);
  if (kind && !Match(root, m::Op()
                               .WithBinaryOperandsAnyOrder(m::Parameter(0),
                                                           m::Parameter(1))
                               .WithShape(m::Shape().IsEffectiveScalar()))) {
    kind = std::nullopt;
  }
  return kind;
}

std::unique_ptr<HloComputation> MakeReductionComputation(
    ReductionKind reduction_kind, PrimitiveType element_type) {
  auto builder = HloComputation::Builder("make_reduction_computation");
  auto lhs = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(element_type, {}), "lhs"));
  auto rhs = builder.AddInstruction(HloInstruction::CreateParameter(
      1, ShapeUtil::MakeShape(element_type, {}), "rhs"));
  builder.AddInstruction(HloInstruction::CreateBinary(
      lhs->shape(), ReductionKindToOpcode(reduction_kind, element_type), lhs,
      rhs));
  return builder.Build();
}

HloOpcode ReductionKindToOpcode(ReductionKind reduction_kind,
                                PrimitiveType element_type) {
  switch (reduction_kind) {
    case ReductionKind::SUM:
      return HloOpcode::kAdd;
    case ReductionKind::PRODUCT:
      return HloOpcode::kMultiply;
    case ReductionKind::MIN:
      return element_type == PRED ? HloOpcode::kAnd : HloOpcode::kMinimum;
    case ReductionKind::MAX:
      return element_type == PRED ? HloOpcode::kOr : HloOpcode::kMaximum;
  }
  ABSL_UNREACHABLE();
}

std::optional<Literal> GetReductionIdentity(ReductionKind kind,
                                            PrimitiveType type) {
  switch (kind) {
    case ReductionKind::SUM:
      if (primitive_util::IsFloatingPointType(type) &&
          !primitive_util::HasPositiveZero(type)) {
        return std::nullopt;
      }
      return LiteralUtil::Zero(type);
    case ReductionKind::PRODUCT:
      return LiteralUtil::One(type);
    case ReductionKind::MIN:
      if (primitive_util::IsComplexType(type)) {
        return std::nullopt;
      }
      return LiteralUtil::MaxValue(type);
    case ReductionKind::MAX:
      if (primitive_util::IsComplexType(type)) {
        return std::nullopt;
      }
      return LiteralUtil::MinValue(type);
    default:
      return std::nullopt;
  }
}

}  // namespace xla
