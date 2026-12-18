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

#include "xla/backends/cpu/transforms/onednn_ops_rewriter.h"

#include <cstdint>
#include <optional>

#include "absl/base/casts.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/cpu/core/backend_config.pb.h"
#include "xla/backends/cpu/libraries/onednn/onednn_config.pb.h"
#include "xla/backends/cpu/libraries/onednn/onednn_pattern_utils.h"
#include "xla/backends/cpu/libraries/onednn/onednn_util.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal_comparison.h"
#include "xla/literal_util.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"

namespace xla {
namespace cpu {

namespace {
namespace m = match;
namespace pu = ::xla::cpu::onednn_pattern_utils_internal;

inline auto OneDnnConvertibleInstr(HloInstruction** instr) {
  return m::AnyOf<HloInstruction>(m::CustomCall(instr, {"__onednn$layernorm"}),
                                  m::CustomCall(instr, {"__onednn$softmax"}));
}

HloInstruction* FindLayerNormScale(HloInstruction* instr) {
  HloInstruction* scale = nullptr;
  auto scalePattern = m::Multiply().WithBinaryOperandsAnyOrder(
      m::Broadcast(m::Op(&scale).WithOpcode(HloOpcode::kReshape)),
      m::Broadcast(m::Reshape(m::Broadcast(m::Rsqrt()))).WithOneUser());
  Match(instr, scalePattern);
  return scale;
}

HloInstruction* FindLayerNormShift(HloInstruction* instr) {
  HloInstruction* shift = nullptr;
  Match(instr,
        m::Add().WithBinaryOperandsAnyOrder(
            m::Multiply()
                .WithBinaryOperandsAnyOrder(
                    m::Op(), m::Subtract(m::Op(), m::Broadcast().WithOneUser())
                                 .WithOneUser())
                .WithOneUser(),
            m::Broadcast(m::Op(&shift))));
  return shift;
}

bool IsNegInfConstScalar(const HloInstruction* const_instr) {
  if (const_instr->opcode() != HloOpcode::kConstant) {
    return false;
  }
  if (!ShapeUtil::IsEffectiveScalar(const_instr->shape())) {
    return false;
  }
  auto value = LiteralUtil::GetFirstScalarLiteral(const_instr->literal());
  return literal_comparison::Equal(
             value, LiteralUtil::MinValue(const_instr->shape().element_type()))
      .ok();
}

// Makes sure the reducer computation is strictly a max reducer and root
// instruction (kMaximum) has the same inputs as computation.
bool IsMaxReducerComputation(const HloComputation* comp) {
  if (comp->root_instruction()->opcode() != HloOpcode::kMaximum) {
    return false;
  }
  auto max_instr = comp->root_instruction();
  const HloInstruction* p0 = comp->parameter_instruction(0);
  const HloInstruction* p1 = comp->parameter_instruction(1);
  const HloInstruction* max_p0 = max_instr->operand(0);
  const HloInstruction* max_p1 = max_instr->operand(1);
  return (max_p0 == p0 && max_p1 == p1) || (max_p1 == p0 && max_p0 == p1);
}

// Pattern to match any of Maximum(Reduce_max(...), -inf) or Reduce_max(...).
auto MaxReduce(HloInstruction** instr) {
  auto is_valid_reduce_max = [](const HloInstruction* reduce) {
    HloComputation* reducer = reduce->to_apply();
    return IsMaxReducerComputation(reducer) &&
           (reduce->dimensions().size() == 1) &&
           (reduce->operand(1)->opcode() == HloOpcode::kConstant) &&
           IsNegInfConstScalar(reduce->operand(1));
  };

  return m::AnyOf<HloInstruction>(
      m::Maximum().WithBinaryOperandsAnyOrder(
          m::Reduce(instr).WithPredicate(is_valid_reduce_max).WithOneUse(),
          pu::OptionalBroadcast(
              m::Constant().WithPredicate(IsNegInfConstScalar))),
      m::Reduce(instr).WithPredicate(is_valid_reduce_max).WithOneUse());
}

// Matches the softmax pattern with divide instruction as root node.
// Here we pass 'instr' as root node and return the producer HloInstruction.
// Tha axis on which softmax is applied is stored in 'axis'.
std::optional<HloInstruction*> MatchSoftmax(HloInstruction* instr, int* axis) {
  //
  // producer
  // |   \
  // |  reduce_max or max(reduce_max)
  // |     |
  // |  reshape
  // |     |
  // |  broadcast
  // |     |
  // |  reshape
  // |     |
  // |  broadcast
  // |   /
  // subtract
  // |
  // exponential
  // |   \
  // |   Convert(optional)
  // |     |
  // |  reduce_sum
  // |     |
  // |   Convert(optional)
  // |     |
  // |  reshape
  // |     |
  // |   Convert(optional)
  // |     |
  // |  broadcast
  // |     |
  // |  reshape
  // |     |
  // |  broadcast
  // |   /
  // divide  // (instr parameter)
  //

  // This matcher covers the most common SoftMax patterns we have encountered
  // in real-life models.
  HloInstruction* left_exponential;
  HloInstruction* right_exponential;
  HloInstruction* left_producer;
  HloInstruction* reduce_sum;
  HloInstruction* reduce_max;
  HloInstruction* reduce_instr;

  // Lower diamond
  if (!Match(instr,
             m::Divide(
                 m::Exp(&left_exponential, m::Op()),
                 m::Broadcast(m::Reshape(m::Broadcast(
                     pu::OptionalConvert(m::Reshape(pu::OptionalConvert(
                         m::Reduce(&reduce_sum,
                                   pu::OptionalConvert(
                                       m::Exp(&right_exponential, m::Op())),
                                   m::ConstantScalar(0))
                             .WithPredicate([](const HloInstruction* reduce) {
                               HloComputation* reducer = reduce->to_apply();
                               return (reducer->root_instruction()->opcode() ==
                                           HloOpcode::kAdd &&
                                       reduce->dimensions().size() == 1);
                             })
                             .WithOneUse()))))))))) {
    return std::nullopt;
  }

  if (left_exponential != right_exponential ||
      left_exponential->user_count() != 2) {
    return std::nullopt;
  }

  // Upper diamond
  if (!Match(left_exponential->mutable_operand(0),
             m::Subtract(m::Op(&left_producer),
                         m::Broadcast(m::Reshape(m::Broadcast(
                                          m::Reshape(m::Op(&reduce_instr)))))
                             .WithOneUse())
                 .WithOneUse())) {
    return std::nullopt;
  }

  // Match the reduce max.
  if (!Match(reduce_instr, MaxReduce(&reduce_max))) {
    return std::nullopt;
  }

  if (left_producer != reduce_max->operand(0) ||
      left_producer->user_count() != 2) {
    return std::nullopt;
  }

  if (reduce_sum->dimensions()[0] != reduce_max->dimensions()[0]) {
    return std::nullopt;
  }

  *axis = reduce_sum->dimensions()[0];

  return left_producer;
}

// Matches Mean(input) over the last dimension, i.e. an add reduction with zero
// init over {rank - 1} divided by the size of that dimension. oneDNN layer
// normalization only normalizes over the last dimension. The divisor must be
// constant scalar.
auto MeanPattern(HloInstruction** input) {
  auto sum =
      m::Reduce(m::Convert(m::Op(input)),
                pu::OptionalConvert(m::ConstantScalar(0)))
          .WithPredicate([](const HloInstruction* reduce) {
            HloComputation* reducer = reduce->to_apply();
            return (reducer->root_instruction()->opcode() == HloOpcode::kAdd &&
                    reduce->dimensions().size() == 1 &&
                    reduce->dimensions()[0] ==
                        reduce->shape().dimensions().size());
          });
  return m::Reshape(
      m::Convert(m::Divide(sum, m::Broadcast(m::Convert(m::ConstantScalar())))
                     .WithPredicate([](const HloInstruction* divide) {
                       const Shape& reduce_in_shape =
                           divide->operand(0)->operand(0)->shape();
                       const HloInstruction* divisor =
                           divide->operand(1)->operand(0)->operand(0);
                       return divisor->literal().IsEqualAt(
                           {}, reduce_in_shape.dimensions(
                                   reduce_in_shape.dimensions().size() - 1));
                     })));
}

template <typename Pattern>
auto Square(Pattern pattern) {
  return m::Multiply()
      .WithBinaryOperandsAnyOrder(pattern, pattern)
      .WithPredicate([](const HloInstruction* instr) {
        return instr->unique_operands().size() == 1;
      });
}

// Matches a 1D [C] tensor broadcast along the last dimension, the only
// scale/shift layout oneDNN layer normalization supports.
auto LastDimBroadcast(HloInstruction** operand) {
  return m::Broadcast(m::Op(operand))
      .WithPredicate([](const HloInstruction* broadcast) {
        return broadcast->operand(0)->shape().dimensions().size() == 1 &&
               broadcast->dimensions().size() == 1 &&
               broadcast->dimensions()[0] ==
                   broadcast->shape().dimensions().size() - 1;
      });
}

// Matches the mean-centered input D = X - Mean(X) shared by both variance
// formulations below.
auto CenteredInput(HloInstruction** input, HloInstruction** mean_input) {
  return m::Subtract().WithBinaryOperandsAnyOrder(
      m::Op(input), m::Broadcast(m::Reshape(MeanPattern(mean_input))));
}

std::optional<bool> MatchTFKerasLayerNorm(HloInstruction* instr,
                                          HloInstruction** src,
                                          HloInstruction** scale,
                                          HloInstruction** bias, float* eps) {
  // Z = scale / sqrt(variance + eps)
  // LN(X) = X*Z + Bias - Mean(X)*Z

  HloInstruction *src_a, *src_b, *src_c;
  HloInstruction *bias_node, *scaled_norm_a, *scaled_norm_b, *mean0_a,
      *sqrd_diff_mean, *scale_node, *sqrd_diff;
  HloInstruction* epsilon = nullptr;

  // First Match X*Z + Bias - Mean(X)*Z
  if (!Match(
          instr,
          m::Add().WithBinaryOperandsAnyOrder(
              m::Multiply()
                  .WithBinaryOperandsAnyOrder(
                      m::Op(src),
                      m::Op(&scaled_norm_a).WithOpcode(HloOpcode::kMultiply))
                  .WithOneUser(),
              m::Subtract(
                  m::Op(&bias_node),
                  m::Multiply().WithBinaryOperandsAnyOrder(
                      m::Broadcast(m::Reshape(m::Op(&mean0_a))),
                      m::Op(&scaled_norm_b).WithOpcode(HloOpcode::kMultiply)))
                  .WithOneUser()))) {
    return std::nullopt;
  }

  if (scaled_norm_a != scaled_norm_b) {
    return std::nullopt;
  }

  const Shape& src_shape = (*src)->shape();
  if (!IsSupportedType(src_shape.element_type())) {
    return std::nullopt;
  }

  // OneDNN only supports 2 <= rank <= 5
  if (src_shape.dimensions().size() < 2 || src_shape.dimensions().size() > 5) {
    return std::nullopt;
  }

  // Get bias
  if (!Match(bias_node, LastDimBroadcast(bias))) {
    return std::nullopt;
  }

  // Match Z = scale / sqrt(variance + eps)
  if (!Match(scaled_norm_a,
             m::Multiply().WithBinaryOperandsAnyOrder(
                 m::Op(&scale_node),
                 m::Broadcast(m::Reshape(m::Rsqrt(m::AnyOf<HloInstruction>(
                     m::Add().WithBinaryOperandsAnyOrder(
                         m::Broadcast(m::ConstantScalar(&epsilon)),
                         m::Op(&sqrd_diff_mean)),
                     m::Op(&sqrd_diff_mean)))))))) {
    return std::nullopt;
  }

  // get epsilon
  if (epsilon != nullptr) {
    *eps = static_cast<float>(epsilon->literal().GetAsDouble({}).value());
  }
  // get scale
  if (!Match(scale_node, LastDimBroadcast(scale))) return std::nullopt;

  // Match variance. tf.nn.moments emits one of two forms for variance
  //   (a) variance = Mean(D^2)
  //
  //   (b) variance = Max(Mean(D^2) - Mean(D)^2, 0)
  //   (https://github.com/tensorflow/tensorflow/commit/b14991de0ee209b0cc4546e80fd81f6d71927d00)

  if (Match(sqrd_diff_mean, MeanPattern(&sqrd_diff))) {
    // (a) Mean(D^2).
    if (!Match(sqrd_diff, Square(CenteredInput(&src_a, &src_b)))) {
      return std::nullopt;
    }
  } else {
    // (b) Max(Mean(D^2) - Mean(D)^2, 0)
    HloInstruction *mean_sqrd_diff, *sqrd_mean_diff;
    if (!Match(sqrd_diff_mean, m::Maximum().WithBinaryOperandsAnyOrder(
                                   pu::OptionalBroadcast(m::ConstantScalar(0)),
                                   m::Subtract(m::Op(&mean_sqrd_diff),
                                               m::Op(&sqrd_mean_diff))))) {
      return std::nullopt;
    }
    HloInstruction *diff_a, *diff_b;
    if (!Match(mean_sqrd_diff, MeanPattern(&sqrd_diff)) ||
        !Match(sqrd_diff, Square(m::Op(&diff_a))) ||
        !Match(sqrd_mean_diff, Square(MeanPattern(&diff_b)))) {
      return std::nullopt;
    }
    // Both reductions have to consume the very same mean-centered input,
    // otherwise this is not the two-pass variance of a single LayerNorm.
    if (diff_a != diff_b) return std::nullopt;
    if (!Match(diff_a, CenteredInput(&src_a, &src_b))) return std::nullopt;
  }

  if (src_a != *src || src_b != *src) {
    return std::nullopt;
  }

  // Match mean from Bias - Mean(X)*Z
  if (!Match(mean0_a, MeanPattern(&src_c))) {
    return std::nullopt;
  }

  if (src_c != *src) {
    return std::nullopt;
  }

  return true;
}

bool MatchFlaxLayerNorm(HloInstruction* instr, HloInstruction** src,
                        HloInstruction** scale, HloInstruction** bias,
                        float* eps, bool* is_bf16orfp16_convert,
                        bool* is_producer_bf16orfp16,
                        HloInstruction** convert_instr) {
  HloInstruction *prod_s, *hinge;
  HloInstruction *div0, *div1, *div_red;
  HloInstruction *mul_in0, *mul_in1, *main_pipe_mul_in0;
  HloInstruction* reduce_in0;
  HloInstruction *broadcast0, *broadcast1;
  HloInstruction* epsilon = nullptr;

  bool scaleFound = false;
  bool shiftFound = false;

  auto spine = m::Add().WithBinaryOperandsAnyOrder(
      m::Broadcast(),
      m::Multiply()
          .WithBinaryOperandsAnyOrder(
              m::Op(&hinge).WithOneUser(),
              m::Subtract(
                  pu::OptionalConvert(m::Op(&prod_s)),
                  m::Broadcast(
                      m::Reshape(
                          m::Broadcast(m::Reshape(m::Op(&div_red).WithOpcode(
                                                      HloOpcode::kDivide))
                                           .WithOneUser())
                              .WithOneUser())
                          .WithOneUser())
                      .WithOneUser())
                  .WithOneUser())
          .WithOneUser());

  if (!Match(instr, spine)) {
    return false;
  }

  const Shape& prod_shape = prod_s->shape();
  if (!IsSupportedType(prod_shape.element_type())) {
    return false;
  }

  HloInstruction* shift = FindLayerNormShift(instr);
  shiftFound = (shift != nullptr);

  HloInstruction* scale_gamma = FindLayerNormScale(hinge);
  scaleFound = (scale_gamma != nullptr);

  // Currently patterns without scale and shift are not supported.
  // OneDNN only supports 2 <= rank <= 5
  if (!(prod_shape.dimensions().size() >= 2 &&
        prod_shape.dimensions().size() <= 5) ||
      !shiftFound || !scaleFound) {
    return false;
  }

  // NOLINTBEGIN
  auto main_pipeline = m::Multiply().WithBinaryOperandsAnyOrder(
      m::Op(),
      m::Broadcast(
          m::Reshape(
              m::Broadcast(
                  m::Rsqrt(
                      m::Add()
                          .WithBinaryOperandsAnyOrder(
                              m::Broadcast(m::ConstantScalar(&epsilon)),
                              m::Reshape(
                                  m::Maximum()
                                      .WithBinaryOperandsAnyOrder(
                                          m::Broadcast(),
                                          m::Subtract(
                                              m::Op(&div0).WithOpcode(
                                                  HloOpcode::kDivide),
                                              m::Multiply()
                                                  .WithBinaryOperandsAnyOrder(
                                                      m::Op(&main_pipe_mul_in0),
                                                      m::Op(&div1).WithOpcode(
                                                          HloOpcode::kDivide))
                                                  .WithOneUser())
                                              .WithOneUser())
                                      .WithOneUser())
                                  .WithOneUser())
                          .WithOneUser())
                      .WithOneUser())
                  .WithOneUser())
              .WithOneUser())
          .WithOneUser());
  // NOLINTEND

  if (!Match(hinge, main_pipeline)) {
    return false;
  }

  if ((div_red != div1) || (main_pipe_mul_in0 != div1)) {
    return false;
  }

  auto div_red_mul_src =
      m::Divide()
          .WithOperand(0,
                       m::Reduce(m::Multiply().WithBinaryOperandsAnyOrder(
                                     pu::OptionalConvert(m::Op(&mul_in0)),
                                     pu::OptionalConvert(m::Op(&mul_in1))),
                                 m::Constant())
                           .WithPredicate([](const HloInstruction* reduce) {
                             HloComputation* reducer = reduce->to_apply();
                             return (reducer->root_instruction()->opcode() ==
                                         HloOpcode::kAdd &&
                                     reduce->dimensions().size() == 1 &&
                                     reduce->dimensions()[0] ==
                                         reduce->shape().dimensions().size());
                           }))
          .WithOperand(1, m::Op(&broadcast0).WithOpcode(HloOpcode::kBroadcast))
          .WithOneUser();

  if (!Match(div0, div_red_mul_src)) {
    return false;
  }

  if (mul_in0 != mul_in1) {
    return false;
  }

  auto div_red_subgraph =
      m::Divide()
          .WithOperand(
              0,
              m::Reduce(pu::OptionalConvert(m::Op(&reduce_in0)), m::Constant())
                  .WithPredicate([](const HloInstruction* reduce) {
                    HloComputation* reducer = reduce->to_apply();
                    return (reducer->root_instruction()->opcode() ==
                                HloOpcode::kAdd &&
                            reduce->dimensions().size() == 1 &&
                            reduce->dimensions()[0] ==
                                reduce->shape().dimensions().size());
                  }))
          .WithOperand(1, m::Op(&broadcast1).WithOpcode(HloOpcode::kBroadcast));

  if (!Match(div1, div_red_subgraph)) {
    return false;
  }

  if (broadcast1 != broadcast0 || reduce_in0 != mul_in0 || mul_in0 != prod_s) {
    return false;
  }

  *is_producer_bf16orfp16 =
      (prod_s->shape().element_type() == PrimitiveType::F16) ||
      (prod_s->shape().element_type() == PrimitiveType::BF16);
  if (instr->user_count() == 1 &&
      instr->users().at(0)->opcode() == HloOpcode::kConvert) {
    *convert_instr = instr->users().at(0);
    *is_bf16orfp16_convert =
        ((*convert_instr)->shape().element_type() == PrimitiveType::F16 ||
         (*convert_instr)->shape().element_type() == PrimitiveType::BF16);
  }

  *src = prod_s;
  *scale = scale_gamma;
  *bias = shift;
  // get epsilon
  if (epsilon != nullptr) {
    *eps = static_cast<float>(epsilon->literal().GetAsDouble({}).value());
  }

  return true;
}

}  // namespace

class OneDnnOpsRewriterVisitor : public DfsHloRewriteVisitor {
 public:
  absl::Status HandleAdd(HloInstruction* instr) override {
    HloInstruction *src, *scale, *bias;
    float eps = 1e-5;
    bool is_bf16orfp16_convert = false;
    bool is_producer_bf16orfp16 = false;
    // Only MatchFlaxLayerNorm sets this; keep it well-defined for the read
    // below when the TF/Keras matcher succeeds first.
    HloInstruction* convert_instr = nullptr;

    bool found_ln =
        MatchTFKerasLayerNorm(instr, &src, &scale, &bias, &eps).value_or(false);

    if (!found_ln) {
      found_ln = MatchFlaxLayerNorm(instr, &src, &scale, &bias, &eps,
                                    &is_bf16orfp16_convert,
                                    &is_producer_bf16orfp16, &convert_instr);
    }

    if (!found_ln) {
      return absl::OkStatus();
    }

    const Shape& src_shape = src->shape();
    auto scale_type = scale->shape().element_type();
    auto bias_type = bias->shape().element_type();
    HloInstruction* scale_operand = scale;
    HloInstruction* bias_operand = bias;

    // oneDNN requires scale and shift float32
    if ((scale_type == PrimitiveType::BF16) ||
        (scale_type == PrimitiveType::F16)) {
      scale_operand = instr->AddInstruction(HloInstruction::CreateConvert(
          ShapeUtil::ChangeElementType(scale->shape(), PrimitiveType::F32),
          scale));
    }

    if ((bias_type == PrimitiveType::BF16) ||
        (bias_type == PrimitiveType::F16)) {
      bias_operand = instr->AddInstruction(HloInstruction::CreateConvert(
          ShapeUtil::ChangeElementType(bias->shape(), PrimitiveType::F32),
          bias));
    }

    HloInstruction* ln_call =
        instr->AddInstruction(HloInstruction::CreateCustomCall(
            src_shape, {src, scale_operand, bias_operand},
            "__onednn$layernorm"));
    BackendConfig backend_config;
    OneDnnNormConfig* ln_config =
        backend_config.mutable_onednn_layer_norm_config();
    ln_config->set_rescale(OneDnnNormConfig::SCALE_AND_SHIFT);
    ln_config->set_epsilon_typecast(absl::bit_cast<int32_t>(eps));
    ABSL_RETURN_IF_ERROR(ln_call->set_backend_config(backend_config));

    if (convert_instr != nullptr && is_bf16orfp16_convert &&
        is_producer_bf16orfp16) {
      ABSL_RETURN_IF_ERROR(ReplaceInstruction(convert_instr, ln_call));
    } else {
      ABSL_RETURN_IF_ERROR(ReplaceInstruction(instr, ln_call));
    }

    return absl::OkStatus();
  }

  absl::Status HandleConvert(HloInstruction* instr) override {
    HloInstruction* custom_call;
    HloInstruction* convert_instr;
    auto pattern =
        m::Op(&convert_instr)
            .WithOpcode(HloOpcode::kConvert)
            .WithOperand(0, OneDnnConvertibleInstr(&custom_call)
                                .WithOneUser()
                                .WithElementType(PrimitiveType::F32));

    if (!IsSupportedType(instr->shape().element_type())) {
      return absl::OkStatus();
    }
    if (Match(instr, pattern)) {
      bool is_bf16orfp16_convert =
          (convert_instr->shape().element_type() == PrimitiveType::BF16) ||
          (convert_instr->shape().element_type() == PrimitiveType::F16);
      if (!is_bf16orfp16_convert) {
        return absl::OkStatus();
      }
      HloInstruction* producer = instr->mutable_operand(0)->mutable_operand(0);
      HloInstruction* newinp =
          producer->AddInstruction(HloInstruction::CreateConvert(
              ShapeUtil::ChangeElementType(producer->shape(),
                                           instr->shape().element_type()),
              producer));
      absl::InlinedVector<HloInstruction*, 2> newoperands =
          custom_call->mutable_operands();
      newoperands.at(0) = newinp;
      HloInstruction* updated_call = instr->AddInstruction(
          custom_call->CloneWithNewOperands(instr->shape(), newoperands));
      ABSL_RETURN_IF_ERROR(ReplaceInstruction(instr, updated_call));
    }

    return absl::OkStatus();
  }

  absl::Status HandleDivide(HloInstruction* divide_instr) override {
    if (divide_instr->HasControlDependencies()) return absl::OkStatus();
    if (!IsSupportedType(divide_instr->shape().element_type())) {
      return absl::OkStatus();
    }
    int axis = -1;
    std::optional<HloInstruction*> producer = MatchSoftmax(divide_instr, &axis);
    if (producer == std::nullopt) {
      return absl::OkStatus();
    }

    const Shape& output_shape = divide_instr->shape();
    HloInstruction* softmax_call =
        divide_instr->AddInstruction(HloInstruction::CreateCustomCall(
            output_shape, {producer.value()}, "__onednn$softmax"));
    BackendConfig backend_config;
    OneDnnSoftmaxConfig* softmax_config =
        backend_config.mutable_onednn_softmax_config();
    softmax_config->set_softmax_axis(axis);
    ABSL_RETURN_IF_ERROR(softmax_call->set_backend_config(backend_config));
    xla::Cast<HloCallableInstruction>(softmax_call)
        ->set_output_to_operand_aliasing({{{}, {0, {}}}});
    ABSL_RETURN_IF_ERROR(ReplaceInstruction(divide_instr, softmax_call));

    return absl::OkStatus();
  }
};

absl::StatusOr<bool> OneDnnOpsRewriter::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  XLA_VLOG_LINES(
      3, "OneDnnOpsRewriter::RunImpl(), before:\n" + module->ToString());
  OneDnnOpsRewriterVisitor visitor;
  ABSL_ASSIGN_OR_RETURN(auto result, visitor.RunOnModule(module, execution_threads));
  XLA_VLOG_LINES(3,
                 "OneDnnOpsRewriter::RunImpl(), after:\n" + module->ToString());
  return result;
}

}  // namespace cpu
}  // namespace xla
