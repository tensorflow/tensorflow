/* Copyright 2021 The OpenXLA Authors.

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

#include "xla/service/spmd/custom_call_handler.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/comparison_util.h"
#include "xla/hlo/builder/lib/comparators.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_clone_context.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/parser/hlo_lexer.h"
#include "xla/hlo/utils/hlo_sharding_util.h"
#include "xla/layout_util.h"
#include "xla/literal_util.h"
#include "xla/service/custom_call_sharding_helper.h"
#include "xla/service/dot_as_convolution_util.h"
#include "xla/service/hlo_creation_utils.h"
#include "xla/service/memory_annotations.h"
#include "xla/service/spmd/spmd_partitioner.h"
#include "xla/service/spmd/spmd_partitioner_util.h"
#include "xla/shape.h"
#include "xla/shape_tree.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace spmd {

namespace {

absl::StatusOr<absl::flat_hash_map<std::string, int64_t>>
ParseOpaqueAsAttributes(const HloInstruction* hlo) {
  absl::string_view opaque = Cast<HloCustomCallInstruction>(hlo)->opaque();
  HloLexer lexer(opaque);
  absl::flat_hash_map<std::string, int64_t> result;
  while (lexer.Lex() != TokKind::kEof) {
    if (lexer.GetKind() != TokKind::kAttributeName) {
      return InvalidArgument("Expects attribute name, %s", opaque);
    }
    std::string attr_name = lexer.GetStrVal();
    if (lexer.Lex() != TokKind::kInt) {
      return InvalidArgument("expects integer attribute value");
    }
    result[attr_name] = lexer.GetInt64Val();
    if (lexer.Lex() != TokKind::kComma) {
      break;
    }
  }
  return result;
}

constexpr char kSPMDOpMultiPad[] = "_SPMDInternalOp_MultiPad";
constexpr char kSPMDOpRotateRight[] = "_SPMDInternalOp_RotateRight";

bool IsTopKIndexOutputUsed(const HloInstruction* hlo) {
  if (hlo->IsRoot()) {
    return true;
  }
  for (const HloInstruction* user : hlo->users()) {
    if (user->opcode() == HloOpcode::kGetTupleElement) {
      if (user->tuple_index() > 0 && !user->IsDead()) {
        return true;
      }
    } else {
      // Direct tuple use, assume index could be read.
      return true;
    }
  }
  return false;
}

absl::Status ValidatePassthroughCustomCall(const HloInstruction* hlo,
                                           int64_t num_partitions) {
  const absl::string_view target = hlo->custom_call_target();
  const bool is_start = (target == "compute-on-start");
  const bool is_done = (target == "compute-on-done");
  if (!is_start && !is_done && target != "LayoutConstraint" &&
      target != memory_annotations::kMoveToHostCustomCallTarget &&
      target != memory_annotations::kMoveToDeviceCustomCallTarget &&
      target != memory_annotations::kPinToDeviceCustomCallTarget &&
      target != memory_annotations::kPinToDeviceSramCustomCallTarget) {
    return absl::OkStatus();
  }
  if (!is_start &&
      (hlo->operand_count() == 0 || (!is_done && hlo->operand_count() != 1))) {
    return InvalidArgument("%s custom call has invalid operand count %d: %s",
                           target, hlo->operand_count(), hlo->ToString());
  }
  if (!hlo->has_sharding()) {
    return InvalidArgument("%s custom call must have a sharding: %s", target,
                           hlo->ToString());
  }
  auto validate_sharding = [&](const Shape& shape, const HloSharding& sharding)
      -> absl::StatusOr<ShapeTree<HloSharding>> {
    if ((sharding.IsTuple() && !shape.IsTuple()) ||
        (sharding.IsSingleDevice() && !sharding.UniqueDevice().has_value())) {
      return InvalidArgument("%s invalid tuple/single-device sharding: %s",
                             target, hlo->ToString());
    }
    ABSL_ASSIGN_OR_RETURN(ShapeTree<HloSharding> tree, sharding.AsShapeTree(shape));
    for (const auto& [idx, leaf] : tree.leaves()) {
      const Shape& subshape = ShapeUtil::GetSubshape(shape, idx);
      if (leaf.IsTuple() || leaf.IsUnknownLeaf() ||
          (!subshape.IsArray() && leaf.IsTiled()) ||
          (subshape.IsOpaque() && leaf.IsSingleDeviceLeaf())) {
        return InvalidArgument("%s has invalid leaf sharding: %s", target,
                               hlo->ToString());
      }
    }
    ABSL_RETURN_IF_ERROR(sharding.Validate(shape, num_partitions));
    return tree;
  };
  ABSL_ASSIGN_OR_RETURN(ShapeTree<HloSharding> out_tree,
                   validate_sharding(hlo->shape(), hlo->sharding()));
  if (is_start) {
    return absl::OkStatus();
  }
  for (const HloInstruction* operand : hlo->operands()) {
    if (!operand->has_sharding() ||
        !ShapeUtil::Compatible(operand->shape(), hlo->shape())) {
      return InvalidArgument(
          "%s operand missing sharding or shape mismatch: %s", target,
          hlo->ToString());
    }
    ABSL_ASSIGN_OR_RETURN(ShapeTree<HloSharding> op_tree,
                     validate_sharding(hlo->shape(), operand->sharding()));
    for (const auto& [idx, op_leaf] : op_tree.leaves()) {
      const HloSharding& out_leaf = out_tree.element(idx);
      const bool op_sub = !op_leaf.IsManualLeaf() && op_leaf.IsManualSubgroup();
      const bool out_sub =
          !out_leaf.IsManualLeaf() && out_leaf.IsManualSubgroup();
      if (op_leaf.IsManualLeaf() != out_leaf.IsManualLeaf() ||
          op_sub != out_sub) {
        return InvalidArgument("%s operand/output manual mode mismatch: %s",
                               target, hlo->ToString());
      }
      if (op_sub) {
        auto op_grp = hlo_sharding_util::GetManualSubgroupSharding(op_leaf);
        auto out_grp = hlo_sharding_util::GetManualSubgroupSharding(out_leaf);
        if (op_grp.device_groups.num_groups() !=
                out_grp.device_groups.num_groups() ||
            op_grp.device_groups.num_devices_per_group() !=
                out_grp.device_groups.num_devices_per_group() ||
            !AlignGroupsWithIfCompatible(out_grp, op_grp).has_value()) {
          return InvalidArgument(
              "%s incompatible manual-subgroup shardings: %s", target,
              hlo->ToString());
        }
      }
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateLocalShardForHaloExchange(
    const HloInstruction* local_input, const Shape& pre_wrap_shape,
    const HloSharding& element_sharding, int64_t dim,
    std::optional<int64_t> padded_input_size = std::nullopt) {
  TF_RET_CHECK(local_input != nullptr)
      << "Halo exchange requires a non-null local input.";
  TF_RET_CHECK(pre_wrap_shape.IsArray())
      << "Halo exchange requires an array pre-wrap shape.";
  TF_RET_CHECK(dim >= 0 && dim < pre_wrap_shape.dimensions().size())
      << "Halo exchange dimension " << dim << " out of bounds for rank "
      << pre_wrap_shape.dimensions().size();
  TF_RET_CHECK(!element_sharding.IsTuple() && element_sharding.IsTiled())
      << "Halo Exchange requires sharding along the wrap dimension.";
  TF_RET_CHECK(element_sharding.TiledDataRank() ==
               pre_wrap_shape.dimensions().size())
      << "Halo exchange sharding rank " << element_sharding.TiledDataRank()
      << " does not match shape rank " << pre_wrap_shape.dimensions().size();
  Shape expected_base_shape = pre_wrap_shape;
  if (padded_input_size.has_value()) {
    TF_RET_CHECK(pre_wrap_shape.dimensions(dim) > 0 &&
                 pre_wrap_shape.dimensions(dim) <= *padded_input_size)
        << "Halo exchange logical size " << pre_wrap_shape.dimensions(dim)
        << " must be in (0, " << *padded_input_size << "]";
    expected_base_shape.set_dimensions(dim, *padded_input_size);
  }
  TF_RET_CHECK(ShapeUtil::Compatible(
      local_input->shape(),
      MakePartitionedShape(expected_base_shape, element_sharding)))
      << "Halo exchange local input shape " << local_input->shape().ToString()
      << " does not match partitioned shape for "
      << expected_base_shape.ToString();
  TF_RET_CHECK(local_input->shape().dimensions(dim) > 0)
      << "Halo exchange requires a non-empty shard along dimension " << dim;
  return absl::OkStatus();
}

absl::StatusOr<int64_t> ReadCheckedInt64(const HloLexer& lexer,
                                         absl::string_view opaque) {
  if (lexer.GetKind() != TokKind::kInt) {
    return InvalidArgument("Expects integer attribute value, %s", opaque);
  }
  const int64_t value = lexer.GetInt64Val();
  // Reject unsigned [2^63, 2^64 - 1] literals bit-cast to negative int64_t.
  if (value < 0 && *lexer.GetLoc() != '-') {
    return InvalidArgument("Integer attribute overflows int64_t, %s", opaque);
  }
  return value;
}

template <bool kAllowArrays, typename ValueType>
absl::StatusOr<absl::flat_hash_map<std::string, ValueType>>
ParseSpmdOpAttributesImpl(absl::string_view opaque) {
  HloLexer lexer(opaque);
  absl::flat_hash_map<std::string, ValueType> values;
  if (lexer.Lex() == TokKind::kEof) {
    return values;
  }
  while (true) {
    if (lexer.GetKind() != TokKind::kAttributeName) {
      return InvalidArgument("Expects attribute name, %s", opaque);
    }
    std::string attr_name = lexer.GetStrVal();
    if (values.contains(attr_name)) {
      return InvalidArgument("Duplicate attribute %s in %s", attr_name, opaque);
    }
    lexer.Lex();
    if constexpr (kAllowArrays) {
      if (lexer.GetKind() == TokKind::kLsquare) {
        std::vector<int64_t> elements;
        if (lexer.Lex() != TokKind::kRsquare) {
          while (true) {
            ABSL_ASSIGN_OR_RETURN(int64_t element, ReadCheckedInt64(lexer, opaque));
            elements.push_back(element);
            TokKind element_sep = lexer.Lex();
            if (element_sep == TokKind::kRsquare) {
              break;
            }
            if (element_sep != TokKind::kComma) {
              return InvalidArgument("Expects comma or ']' in array, %s",
                                     opaque);
            }
            lexer.Lex();
          }
        }
        values.emplace(std::move(attr_name), std::move(elements));
      } else {
        ABSL_ASSIGN_OR_RETURN(int64_t value, ReadCheckedInt64(lexer, opaque));
        values.emplace(std::move(attr_name), value);
      }
    } else {
      ABSL_ASSIGN_OR_RETURN(int64_t value, ReadCheckedInt64(lexer, opaque));
      values.emplace(std::move(attr_name), value);
    }
    TokKind sep = lexer.Lex();
    if (sep == TokKind::kEof) {
      break;
    }
    if (sep != TokKind::kComma) {
      return InvalidArgument("Expects comma or EOF, %s", opaque);
    }
    if (lexer.Lex() == TokKind::kEof) {
      return InvalidArgument("Unexpected trailing comma, %s", opaque);
    }
  }
  return values;
}

}  // namespace

absl::StatusOr<absl::flat_hash_map<std::string, int64_t>> ParseSpmdOpAttributes(
    absl::string_view opaque) {
  return ParseSpmdOpAttributesImpl</*kAllowArrays=*/false, int64_t>(opaque);
}

absl::StatusOr<SpmdOpAttributes> ParseSpmdOpAttributesWithArrays(
    absl::string_view opaque) {
  SpmdOpAttributes attrs;
  ABSL_ASSIGN_OR_RETURN(
      attrs.values,
      (ParseSpmdOpAttributesImpl</*kAllowArrays=*/true,
                                 SpmdOpAttributes::Value>(opaque)));
  return attrs;
}

namespace {

absl::StatusOr<SpmdWrapConfig> ParseSpmdWrapConfigImpl(
    const HloInstruction* hlo, bool is_multi_rotate) {
  const absl::string_view op_name =
      is_multi_rotate ? "SPMD multi rotate op" : "SPMD wrap op";
  TF_RET_CHECK(hlo != nullptr && hlo->opcode() == HloOpcode::kCustomCall)
      << op_name << " must be a custom call";
  using AttributeMap = absl::flat_hash_map<std::string, int64_t>;
  ABSL_ASSIGN_OR_RETURN(AttributeMap attrs,
                   ParseSpmdOpAttributes(hlo->raw_backend_config_string()));
  auto require_int = [&](absl::string_view key) -> absl::StatusOr<int64_t> {
    auto it = attrs.find(key);
    TF_RET_CHECK(it != attrs.end())
        << "No " << key << " attribute in " << op_name;
    return it->second;
  };
  SpmdWrapConfig config;
  ABSL_ASSIGN_OR_RETURN(config.dimension, require_int("dimension"));
  ABSL_ASSIGN_OR_RETURN(config.left_amount, require_int("left_amount"));
  ABSL_ASSIGN_OR_RETURN(config.right_amount, require_int("right_amount"));
  if (is_multi_rotate) {
    ABSL_ASSIGN_OR_RETURN(config.bufferize, require_int("bufferize"));
  }
  if (auto it = attrs.find("input_size"); it != attrs.end()) {
    config.input_size = it->second;
  }
  const size_t expected_attrs =
      (is_multi_rotate ? 4 : 3) + (config.input_size.has_value() ? 1 : 0);
  TF_RET_CHECK(attrs.size() == expected_attrs)
      << "Unexpected attribute in " << op_name;
  TF_RET_CHECK(config.left_amount >= 0 && config.right_amount >= 0)
      << (is_multi_rotate ? "Rotate" : "Wrap")
      << " amounts must be non-negative in " << op_name;
  TF_RET_CHECK(hlo->operand_count() == 1)
      << op_name << " requires exactly one operand";
  const Shape& input_shape = hlo->operand(0)->shape();
  TF_RET_CHECK(input_shape.IsArray() && config.dimension >= 0 &&
               config.dimension <
                   static_cast<int64_t>(input_shape.dimensions().size()))
      << op_name << " requires a valid array operand and dimension";
  const int64_t operand_dim = input_shape.dimensions(config.dimension);
  if (config.input_size.has_value()) {
    TF_RET_CHECK(*config.input_size > 0 && *config.input_size <= operand_dim)
        << op_name << " input_size must be in (0, operand_dim]";
  }
  if (is_multi_rotate) {
    TF_RET_CHECK(config.left_amount <=
                 std::numeric_limits<int64_t>::max() - config.right_amount)
        << "Rotate amounts overflow in " << op_name;
    TF_RET_CHECK(hlo->shape().IsTuple() && !hlo->shape().tuple_shapes().empty())
        << op_name << " requires a non-empty tuple output";
    TF_RET_CHECK(
        static_cast<uint64_t>(hlo->shape().tuple_shapes().size() - 1) ==
        static_cast<uint64_t>(config.left_amount + config.right_amount))
        << op_name << " tuple arity must equal left_amount + right_amount + 1";
    for (const Shape& result : hlo->shape().tuple_shapes()) {
      TF_RET_CHECK(ShapeUtil::Compatible(result, input_shape))
          << op_name << " result must match operand shape";
    }
    return config;
  }
  const Shape& output_shape = hlo->shape();
  TF_RET_CHECK(output_shape.IsArray() &&
               config.dimension <
                   static_cast<int64_t>(output_shape.dimensions().size()))
      << op_name << " requires a valid array output and dimension";
  Shape expected_output = input_shape;
  expected_output.set_dimensions(config.dimension,
                                 output_shape.dimensions(config.dimension));
  TF_RET_CHECK(ShapeUtil::Compatible(expected_output, output_shape))
      << op_name << " can only change the wrap dimension";
  const int64_t wrap_growth = output_shape.dimensions(config.dimension) -
                              config.LogicalInputSize(input_shape);
  if (config.input_size.has_value()) {
    TF_RET_CHECK(wrap_growth >= config.left_amount &&
                 wrap_growth - config.left_amount >= config.right_amount)
        << op_name << " result size is smaller than its wrap amounts";
  } else {
    TF_RET_CHECK(wrap_growth >= config.left_amount &&
                 wrap_growth - config.left_amount == config.right_amount)
        << op_name << " result size does not match its wrap amounts";
  }
  return config;
}
}  // namespace

absl::StatusOr<SpmdWrapConfig> ParseSpmdWrapConfig(const HloInstruction* hlo) {
  return ParseSpmdWrapConfigImpl(hlo, /*is_multi_rotate=*/false);
}

absl::StatusOr<SpmdWrapConfig> ParseSpmdMultiRotateConfig(
    const HloInstruction* hlo) {
  return ParseSpmdWrapConfigImpl(hlo, /*is_multi_rotate=*/true);
}

absl::StatusOr<SpmdMultiSliceConfig> ParseSpmdMultiSliceConfig(
    const HloInstruction* hlo) {
  constexpr absl::string_view kOpName = "SPMD multi slice op";
  TF_RET_CHECK(hlo != nullptr && hlo->opcode() == HloOpcode::kCustomCall)
      << kOpName << " must be a custom call";
  ABSL_ASSIGN_OR_RETURN(
      SpmdOpAttributes attrs,
      ParseSpmdOpAttributesWithArrays(hlo->raw_backend_config_string()));
  auto require_int = [&](absl::string_view key) -> absl::StatusOr<int64_t> {
    std::optional<int64_t> value = attrs.FindInt(key);
    TF_RET_CHECK(value.has_value())
        << "No " << key << " attribute in " << kOpName;
    return *value;
  };
  auto require_array =
      [&](absl::string_view key) -> absl::StatusOr<std::vector<int64_t>> {
    std::optional<absl::Span<const int64_t>> value = attrs.FindArray(key);
    TF_RET_CHECK(value.has_value())
        << "No " << key << " attribute in " << kOpName;
    return SpanToVector(*value);
  };
  SpmdMultiSliceConfig config;
  ABSL_ASSIGN_OR_RETURN(config.dimension, require_int("dimension"));
  ABSL_ASSIGN_OR_RETURN(config.amount, require_int("amount"));
  ABSL_ASSIGN_OR_RETURN(config.bufferize, require_int("bufferize"));
  ABSL_ASSIGN_OR_RETURN(config.start_indices, require_array("start_indices"));
  ABSL_ASSIGN_OR_RETURN(config.limit_indices, require_array("limit_indices"));
  ABSL_ASSIGN_OR_RETURN(config.strides, require_array("strides"));
  TF_RET_CHECK(attrs.values.size() == 6)
      << "Unexpected attribute in " << kOpName;
  TF_RET_CHECK(config.amount >= 0)
      << "Amount must be non-negative in " << kOpName;
  TF_RET_CHECK(hlo->operand_count() == 1)
      << kOpName << " requires exactly one operand";
  const Shape& input_shape = hlo->operand(0)->shape();
  TF_RET_CHECK(input_shape.IsArray() && config.dimension >= 0 &&
               config.dimension <
                   static_cast<int64_t>(input_shape.dimensions().size()))
      << kOpName << " requires a valid array operand and dimension";
  const int64_t rank = input_shape.dimensions().size();
  TF_RET_CHECK(static_cast<int64_t>(config.start_indices.size()) == rank &&
               static_cast<int64_t>(config.limit_indices.size()) == rank &&
               static_cast<int64_t>(config.strides.size()) == rank)
      << kOpName << " index/stride arrays must match operand rank";
  TF_RET_CHECK(hlo->shape().IsTuple() && !hlo->shape().tuple_shapes().empty())
      << kOpName << " requires a non-empty tuple output";
  TF_RET_CHECK(static_cast<uint64_t>(hlo->shape().tuple_shapes().size() - 1) ==
               static_cast<uint64_t>(config.amount))
      << kOpName << " tuple arity must equal amount + 1";
  const Shape& output_shape = hlo->shape().tuple_shapes(0);
  TF_RET_CHECK(output_shape.IsArray() &&
               output_shape.dimensions().size() == rank &&
               output_shape.element_type() == input_shape.element_type())
      << kOpName << " result element shape must match operand rank and type";
  for (const Shape& result : hlo->shape().tuple_shapes()) {
    TF_RET_CHECK(ShapeUtil::Compatible(result, output_shape))
        << kOpName << " tuple elements must have compatible shapes";
  }
  const int64_t in_dim = input_shape.dimensions(config.dimension);
  const int64_t out_dim = output_shape.dimensions(config.dimension);
  const int64_t start = config.start_indices[config.dimension];
  const int64_t limit = config.limit_indices[config.dimension];
  TF_RET_CHECK(start >= 0 && start <= in_dim && limit >= start &&
               limit <= in_dim && limit - start == out_dim)
      << kOpName << " start/limit indices are inconsistent with shapes";
  return config;
}

absl::Status SpmdPartitioningVisitor::HandleCustomCallTopK(
    HloInstruction* hlo) {
  // TopkRewriter flattens rank >= 2 inputs to 2D and leaves rank 1 inputs as
  // 1D; this handler assumes a 2D [batch, sort] input.
  if (hlo->operand_count() != 1 || !hlo->operand(0)->has_sharding() ||
      !hlo->operand(0)->shape().IsArray() ||
      hlo->operand(0)->shape().dimensions().size() != 2 ||
      !hlo->shape().IsTuple() || hlo->shape().tuple_shapes().size() != 2 ||
      !hlo->shape().tuple_shapes(0).IsArray() ||
      hlo->shape().tuple_shapes(0).dimensions().size() != 2) {
    return DefaultAction(hlo);
  }

  const HloSharding& sharding = hlo->operand(0)->sharding();
  // No support for partial replicate yet.
  if (sharding.IsReplicatedOrSingleDevice() ||
      sharding.HasPartialReplication()) {
    return DefaultAction(hlo);
  }
  TF_RET_CHECK(sharding.IsTiled());

  const int64_t batch_dim = 0;
  const int64_t sort_dim = 1;

  const int64_t shard_count = sharding.dimension(sort_dim);
  const int64_t batch_dim_partition = sharding.dimension(batch_dim);

  const int64_t input_size = hlo->operand(0)->shape().dimensions(sort_dim);
  const int64_t batch_size = hlo->shape().tuple_shapes(0).dimensions(batch_dim);
  const int64_t k = hlo->shape().tuple_shapes(0).dimensions(sort_dim);
  const int64_t per_partition_size = CeilOfRatio(input_size, shard_count);

  if (k >= per_partition_size) {
    return DefaultAction(hlo);
  }

  auto input = hlo->operand(0);
  const auto element_type = input->shape().element_type();

  auto partitioned_input = GetPartitionedHlo(input).PadWithValue(
      CreateFirstWithType(element_type, &b_));

  const HloSharding replicated_sharding =
      batch_dim_partition > 1
          ? hlo_sharding_util::PartiallyReplicateTiledShardingOnDims(sharding,
                                                                     {sort_dim})
          : HloSharding::Replicate();

  // Each partition needs to do TopK separately, thus the base shape
  // becomes [batch_size, k * shard_count].
  const Shape replicated_shape = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShape(hlo->operand(0)->shape().element_type(),
                            {batch_size, k * shard_count}),
       ShapeUtil::MakeShape(S32, {batch_size, k * shard_count})});
  auto custom_call_sharding =
      sharding.GetTupleSharding(replicated_shape).value();
  auto shard_shape =
      MakePartitionedShape(replicated_shape, custom_call_sharding);
  auto topk = b_.AddInstruction(
      hlo->CloneWithNewOperands(shard_shape, {partitioned_input.hlo()}));
  topk->set_sharding(custom_call_sharding);
  // Partition customcall.
  PartitionedHlo partitioned_topk(topk, replicated_shape,
                                  MakePartitioningState());
  topk = partitioned_topk.hlo();

  // Get value from TopK.
  HloInstruction* value_gte =
      b_.AddInstruction(HloInstruction::CreateGetTupleElement(
          topk->shape().tuple_shapes(0), topk, 0));
  value_gte->set_sharding(sharding);
  // Partition GetTupleElement of value.
  PartitionedHlo value_partitioned_gte(
      value_gte, partitioned_topk.base_shape().tuple_shapes(0),
      MakePartitioningState());
  // Reshard value to be replicated.
  auto replicated_value_gte =
      value_partitioned_gte.Reshard(replicated_sharding).hlo();

  HloInstruction* slice_sort_value = nullptr;
  HloInstruction* slice_index_value = nullptr;

  const int64_t partitioned_batch_size =
      CeilOfRatio(batch_size, batch_dim_partition);
  if (IsTopKIndexOutputUsed(hlo)) {
    const hlo_sharding_util::GroupedSharding sharding_grouped =
        hlo_sharding_util::GroupShardingOnDims(sharding, {batch_dim});
    PartitionedHlo::PartitioningState partition_state =
        CreatePerGroupPartitioningState(partitioned_input.state(),
                                        sharding_grouped.device_groups,
                                        partitioned_input.state().b);
    // Get index from TopK.
    HloInstruction* index_gte =
        b_.AddInstruction(HloInstruction::CreateGetTupleElement(
            topk->shape().tuple_shapes(1), topk, 1));
    auto partition_id_s32 = b_.AddInstruction(HloInstruction::CreateConvert(
        ShapeUtil::MakeShape(S32, partition_id_->shape().dimensions()),
        partition_state.partition_id));
    // Add per partition offset to index, index returned from CustomCall always
    // starts from 0.
    auto index_offset = b_.AddInstruction(HloInstruction::CreateBroadcast(
        index_gte->shape(),
        b_.AddInstruction(HloInstruction::CreateBinary(
            partition_id_s32->shape(), HloOpcode::kMultiply, partition_id_s32,
            b_.AddInstruction(HloInstruction::CreateConstant(
                LiteralUtil::CreateR0<int32_t>(per_partition_size))))),
        {}));
    index_gte = b_.AddInstruction(HloInstruction::CreateBinary(
        index_offset->shape(), HloOpcode::kAdd, index_gte, index_offset));
    index_gte->set_sharding(sharding);
    // Partition GetTupleElement of index.
    PartitionedHlo index_partitioned_gte(
        index_gte, partitioned_topk.base_shape().tuple_shapes(1),
        MakePartitioningState());
    // Reshard index to be replicated.
    auto replicated_index_gte =
        index_partitioned_gte.Reshard(replicated_sharding).hlo();

    // Creates replicated sort to do TopK, the input is value and index pairs
    // from all the partitions. The reason to use Sort instead of CustomCall
    // TopK is CustomCall only takes value as input. There will be an extra
    // Gather to get the correct index if CustomCall is used here.

    // Create comparator for the sort.
    XlaBuilder b("Sort.Compare");
    XlaComputation comparator = CreateScalarComparisonComputation(
        "compare-value-and-index", {input->shape().element_type(), S32},
        {GtTotalOrder, LtTotalOrder}, &b);
    ABSL_ASSIGN_OR_RETURN(HloComputation * compare_computation,
                     XlaComputationToHloComputation(comparator, module_));
    // Each partition needs to do TopK separately, thus the base shape for sort
    // becomes [ceil(batch_size / batch_dim_partition), k * shard_count].
    const Shape sort_shape = ShapeUtil::MakeTupleShape(
        {ShapeUtil::MakeShape(element_type,
                              {partitioned_batch_size, k * shard_count}),
         ShapeUtil::MakeShape(S32, {partitioned_batch_size, k * shard_count})});
    HloInstruction* sort = b_.AddInstruction(HloInstruction::CreateSort(
        sort_shape, sort_dim, {replicated_value_gte, replicated_index_gte},
        compare_computation, /*is_stable=*/false));
    sort->set_sharding(
        replicated_sharding.GetTupleSharding(sort->shape()).value());
    PartitionedHlo replicated_sort(sort, replicated_shape,
                                   MakePartitioningState());

    // Slice value and index from top-k for output.
    HloInstruction* sort_value_gte =
        b_.AddInstruction(HloInstruction::CreateGetTupleElement(
            replicated_sort.hlo()->shape().tuple_shapes(0),
            replicated_sort.hlo(), 0));
    HloInstruction* sort_index_gte =
        b_.AddInstruction(HloInstruction::CreateGetTupleElement(
            replicated_sort.hlo()->shape().tuple_shapes(1),
            replicated_sort.hlo(), 1));
    // Slice value from final sort.
    slice_sort_value = SliceFirstK(sort_value_gte, &b_, sort_dim, k);
    // Slice index from final sort.
    slice_index_value = SliceFirstK(sort_index_gte, &b_, sort_dim, k);
  } else {
    // Sort only the replicated values.
    XlaBuilder b("Sort.Compare");
    XlaComputation comparator = CreateScalarComparisonComputation(
        "compare-value", {input->shape().element_type()}, {GtTotalOrder}, &b);
    ABSL_ASSIGN_OR_RETURN(HloComputation * compare_computation,
                     XlaComputationToHloComputation(comparator, module_));

    const Shape sort_shape = ShapeUtil::MakeShape(
        element_type, {partitioned_batch_size, k * shard_count});
    HloInstruction* sort = b_.AddInstruction(
        HloInstruction::CreateSort(sort_shape, sort_dim, {replicated_value_gte},
                                   compare_computation, /*is_stable=*/false));
    sort->set_sharding(replicated_sharding);

    const Shape sort_replicated_shape =
        ShapeUtil::MakeShape(element_type, {batch_size, k * shard_count});
    PartitionedHlo replicated_sort(sort, sort_replicated_shape,
                                   MakePartitioningState());

    // Slice value from final sort.
    slice_sort_value = SliceFirstK(replicated_sort.hlo(), &b_, sort_dim, k);

    // Create a dummy index tensor (all constant 0) to maintain output tuple
    // shape.
    HloInstruction* dummy_index_constant = b_.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(0)));
    slice_index_value = b_.AddInstruction(HloInstruction::CreateBroadcast(
        ShapeUtil::MakeShape(S32, {partitioned_batch_size, k}),
        dummy_index_constant, {}));
    slice_index_value->set_sharding(replicated_sharding);
  }

  auto create_tuple = b_.AddInstruction(
      HloInstruction::CreateTuple({slice_sort_value, slice_index_value}));
  create_tuple->set_sharding(
      replicated_sharding.GetTupleSharding(create_tuple->shape()).value());
  SetPartitionedHlo(
      hlo, PartitionedHlo(create_tuple, hlo->shape(), MakePartitioningState())
               .Reshard(hlo->sharding()));

  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleCustomCallSPMDInternal_RotateRight(
    HloInstruction* hlo) {
  ABSL_ASSIGN_OR_RETURN(auto attrs, ParseOpaqueAsAttributes(hlo));
  auto dim_it = attrs.find("dimension");
  TF_RET_CHECK(dim_it != attrs.end())
      << "No dimension attribute in SPMD rotate op";
  int64_t dim = dim_it->second;
  auto amount_it = attrs.find("amount");
  TF_RET_CHECK(amount_it != attrs.end())
      << "No amount attribute in SPMD rotate op";

  PartitionedHlo input =
      GetPartitionedHlo(hlo->operand(0)).Reshard(hlo->sharding());
  const int64_t full_size = hlo->shape().dimensions(dim);
  const int64_t shard_size = input.hlo()->shape().dimensions(dim);

  // We exclude shards that are entirely padding.
  const int64_t participating_shards = CeilOfRatio(full_size, shard_size);
  // The last included shard might still have padding on the right.
  const int64_t right_padding = participating_shards * shard_size - full_size;
  int64_t amount = amount_it->second;
  TF_RET_CHECK(amount >= 0)
      << "Rotate amount cannot be negative in SPMD rotate op";

  amount %= full_size;
  if (amount == 0) {
    SetPartitionedHlo(hlo, std::move(input));
    return absl::OkStatus();
  }

  // First step: rotate `amount` on padded data. E.g., before
  //      012|345|678|9__     (_: padding)
  // after:
  //      678|9__|012|345     (amount: 6)
  auto rotate_with_padding = [&](int64_t rotate_amount) {
    int64_t current_size = 0;
    std::vector<HloInstruction*> concat_pieces;
    while (current_size < shard_size) {
      int64_t shard_distance =
          CeilOfRatio(rotate_amount - current_size, shard_size);
      int64_t offset_in_shard =
          shard_distance * shard_size - rotate_amount + current_size;

      int64_t halo_size =
          std::min(shard_size - offset_in_shard, shard_size - current_size);

      current_size += halo_size;
      Shape halo_shape = input.hlo()->shape();
      halo_shape.set_dimensions(dim, halo_size);
      HloInstruction* halo = input.hlo();
      if (halo_size != shard_size) {
        halo_shape.set_dimensions(dim, halo_size);
        std::vector<int64_t> slice_starts(hlo->shape().dimensions().size(), 0);
        slice_starts[dim] = offset_in_shard;
        std::vector<int64_t> slice_limits(
            input.hlo()->shape().dimensions().begin(),
            input.hlo()->shape().dimensions().end());
        slice_limits[dim] = offset_in_shard + halo_size;
        halo = b_.AddInstruction(HloInstruction::CreateSlice(
            halo_shape, halo, slice_starts, slice_limits,
            std::vector<int64_t>(halo_shape.dimensions().size(), 1)));
      }
      if (shard_distance != 0) {
        std::vector<std::pair<int64_t, int64_t>> pairs;
        HloSharding tile_based_sharding =
            hlo->sharding().UseNamedShardingLeaf()
                ? HloSharding::V3ToV2Sharding(hlo->sharding().named_sharding())
                : hlo->sharding();
        tile_based_sharding.EachTile(
            [&](absl::Span<const int64_t> indices, int64_t device) {
              if (indices[dim] >= participating_shards) {
                return;
              }
              std::vector<int64_t> dst_idx(indices.begin(), indices.end());
              dst_idx[dim] += shard_distance;
              dst_idx[dim] %= participating_shards;
              pairs.emplace_back(
                  device, tile_based_sharding.tile_assignment()(dst_idx));
            });
        halo = collective_ops_creator_.create_collective_permute(
            &b_, halo, pairs, NewChannel());
      }
      concat_pieces.push_back(halo);
    }
    if (concat_pieces.size() > 1) {
      return b_.AddInstruction(HloInstruction::CreateConcatenate(
          input.hlo()->shape(), concat_pieces, dim));
    }
    return concat_pieces[0];
  };
  HloInstruction* rotated0 = rotate_with_padding(amount);
  if (right_padding == 0) {
    SetPartitionedHlo(hlo, rotated0);
    return absl::OkStatus();
  }

  // Second step: perform another rotate from input, with `right_padding` added
  // to `amount`. E.g., before
  //      012|345|678|9__     (_: padding)
  // after:
  //      456|789|__0|123     (amount: 6 + 2)
  // combine (select) with first step:
  //      678|9__|012|345
  // now we get:
  //      456|789|012|3__

  HloInstruction* rotated1 = rotate_with_padding(
      (amount + right_padding) % (shard_size * participating_shards));
  PrimitiveType offset_type = (shard_size * hlo->sharding().dimension(dim) >=
                               std::numeric_limits<int32_t>::max())
                                  ? S64
                                  : S32;
  HloInstruction* shard_offset = MakePartitionOffsets(
      hlo->shape(), hlo->sharding(), MakePartitioningState().partition_id, &b_,
      offset_type, {dim})[dim];
  HloInstruction* iota = b_.AddInstruction(HloInstruction::CreateIota(
      ShapeUtil::ChangeElementType(rotated0->shape(), offset_type), dim));
  HloInstruction* selection_boundary =
      b_.AddInstruction(HloInstruction::CreateBroadcast(
          iota->shape(),
          b_.AddInstruction(HloInstruction::CreateBinary(
              shard_offset->shape(), HloOpcode::kSubtract,
              b_.AddInstruction(HloInstruction::CreateConstant(
                  LiteralUtil::CreateR0(offset_type, amount))),
              shard_offset)),
          {}));
  HloInstruction* pred = b_.AddInstruction(HloInstruction::CreateCompare(
      ShapeUtil::ChangeElementType(iota->shape(), PRED), iota,
      selection_boundary, Comparison::Direction::kLt));
  SetPartitionedHlo(hlo, b_.AddInstruction(HloInstruction::CreateTernary(
                             rotated0->shape(), HloOpcode::kSelect, pred,
                             rotated1, rotated0)));
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleCustomCallSPMDInternal_MultiRotate(
    HloInstruction* hlo) {
  ABSL_ASSIGN_OR_RETURN(SpmdWrapConfig config, ParseSpmdMultiRotateConfig(hlo));
  const int64_t dim = config.dimension;
  const int64_t bufferize = *config.bufferize;
  const int64_t left_amount = config.left_amount;
  const int64_t right_amount = config.right_amount;
  const Shape& full_shape = hlo->shape().tuple_shapes(0);

  TF_RET_CHECK(hlo->has_sharding())
      << "SPMD multi rotate op requires result sharding";
  PartitionedHlo input = GetPartitionedHlo(hlo->operand(0));
  if (hlo->sharding().IsTuple()) {
    TF_RET_CHECK(!hlo->sharding().tuple_elements().empty())
        << "MultiRotate op requires non-empty tuple sharding.";
  }
  HloSharding element_sharding = hlo->sharding().IsTuple()
                                     ? hlo->sharding().tuple_elements()[0]
                                     : hlo->sharding();

  TF_RET_CHECK(!element_sharding.IsReplicatedOrSingleDevice())
      << "MultiRotate op requires sharding along the rotate dimension.";

  const int64_t operand_dim = hlo->operand(0)->shape().dimensions(dim);
  const bool has_padded_input = config.input_size.has_value();
  TF_RET_CHECK(input.hlo()->shape().IsArray() &&
               dim < input.hlo()->shape().dimensions().size())
      << "MultiRotate op local input must be an array containing dim.";
  const int64_t shard_size = input.hlo()->shape().dimensions(dim);
  TF_RET_CHECK(shard_size > 0)
      << "MultiRotate op requires a positive local shard size.";

  int64_t max_start_index = left_amount + right_amount;

  // The multi-rotate  operation computes
  //   rotate_left(x, L)
  //   rotate_left(x, L-1)
  //   ...
  //   rotate_right(x, R)
  // where L is left_amount, and R is right_amount from the op definition.
  // We construct a super_shard by performing a halo exchange, which moves some
  // elements from the left and right of the shard to the center.
  // rotate_left(x, L) = concat(x[L:], x[:L]).
  // This means that we need the first L elements from the right via a
  // halo exchange. Similarly, we need the last R elements from the left via a
  // halo exchange.
  TF_RET_CHECK(hlo->operand(0)->has_sharding())
      << "SPMD multi rotate op requires operand sharding";
  const HloSharding& input_sharding = hlo->operand(0)->sharding();
  TF_RET_CHECK(!input_sharding.IsTuple() && input_sharding.IsTiled())
      << "Halo Exchange requires sharding along the wrap dimension.";
  Shape logical_shape = hlo->operand(0)->shape();
  if (has_padded_input) {
    TF_RET_CHECK(hlo->sharding().ExtractSingleSharding() == input_sharding)
        << "SPMD multi rotate op with input_size requires matching tiled "
           "sharding";
    logical_shape.set_dimensions(dim, *config.input_size);
  }
  ABSL_ASSIGN_OR_RETURN(
      auto super_shard_and_offset,
      ConstructHaloExchangeSuperShard(
          input.Reshard(input_sharding).hlo(), logical_shape, input_sharding,
          dim, /*left_amount=*/right_amount, /*right_amount=*/left_amount,
          /*handle_last_shard=*/true, max_start_index,
          /*post_halo_shard_size=*/shard_size, /*pad_value=*/nullptr,
          /*first_shard_uses_pad_value=*/false,
          has_padded_input ? std::optional<int64_t>(operand_dim)
                           : std::nullopt));

  auto [super_shard, shard_offset] = super_shard_and_offset;

  if (bufferize) {
    super_shard = b_.AddInstruction(HloInstruction::CreateUnary(
        super_shard->shape(), HloOpcode::kOptimizationBarrier, super_shard));
  }

  auto create_slice = [&](HloInstruction* val, int64_t start, int64_t limit) {
    Shape slice_shape = val->shape();
    slice_shape.set_dimensions(dim, limit - start);
    std::vector<int64_t> slice_starts(full_shape.dimensions().size(), 0);
    slice_starts[dim] = start;
    std::vector<int64_t> slice_limits(val->shape().dimensions().begin(),
                                      val->shape().dimensions().end());
    slice_limits[dim] = limit;
    return b_.AddInstruction(HloInstruction::CreateSlice(
        slice_shape, val, slice_starts, slice_limits,
        std::vector<int64_t>(full_shape.dimensions().size(), 1)));
  };

  std::vector<HloInstruction*> sliced_results;

  for (int64_t i = 0; i < left_amount + right_amount + 1; ++i) {
    int64_t amount = left_amount - i;
    int64_t slice_start = amount + right_amount;

    HloInstruction* sliced =
        create_slice(super_shard, slice_start, slice_start + shard_size);
    sliced_results.push_back(sliced);
  }

  HloInstruction* result_tuple =
      b_.AddInstruction(HloInstruction::CreateTuple(sliced_results));
  SetPartitionedHlo(hlo, result_tuple);
  return absl::OkStatus();
}

// Constructs a halo exchange which results in a super shard containing
// concat(sharded_data[i-1][-left_amount:],
//        sharded_data[i],
//        sharded_data[i+1][:right_amount]).
// In other words, the `right_amount` refers to the amount of data to be
// transferred from the shard to the right of the current shard, and similarly,
// the `left_amount` refers to the amount of data to be transferred from the
// shard to the left of the current shard (which may not be the very last
// elements of the shard due to padding). If handle_last_shard is false, the
// data exchanged between shards 0 and N-1 need not be handled (as a performance
// optimization). Post_halo_shard_size is -1, the size of the final super_shard.
absl::StatusOr<std::pair<HloInstruction*, HloInstruction*>>
SpmdPartitioningVisitor::ConstructHaloExchangeSuperShard(
    const HloInstruction* input_operand, int64_t dim, int64_t left_amount,
    int64_t right_amount, bool handle_last_shard, int64_t max_start_index,
    int64_t post_halo_shard_size, HloInstruction* pad_value,
    bool first_shard_uses_pad_value) {
  const HloSharding& element_sharding = input_operand->sharding();
  TF_RET_CHECK(!element_sharding.IsTuple() && element_sharding.IsTiled())
      << "Halo Exchange requires sharding along the wrap dimension.";
  return ConstructHaloExchangeSuperShard(
      GetPartitionedHlo(input_operand).Reshard(element_sharding).hlo(),
      input_operand->shape(), element_sharding, dim, left_amount, right_amount,
      handle_last_shard, max_start_index, post_halo_shard_size, pad_value,
      first_shard_uses_pad_value);
}

absl::StatusOr<std::pair<HloInstruction*, HloInstruction*>>
SpmdPartitioningVisitor::ConstructHaloExchangeSuperShard(
    HloInstruction* local_input, const Shape& pre_wrap_shape,
    HloSharding element_sharding, int64_t dim, int64_t left_amount,
    int64_t right_amount, bool handle_last_shard, int64_t max_start_index,
    int64_t post_halo_shard_size, HloInstruction* pad_value,
    bool first_shard_uses_pad_value, std::optional<int64_t> padded_input_size) {
  ABSL_RETURN_IF_ERROR(ValidateLocalShardForHaloExchange(
      local_input, pre_wrap_shape, element_sharding, dim, padded_input_size));
  TF_RET_CHECK(left_amount >= 0 && right_amount >= 0)
      << "Halo amounts must be non-negative";

  const int64_t full_pre_wrap_size = pre_wrap_shape.dimensions(dim);
  const int64_t shard_size = local_input->shape().dimensions(dim);

  const int64_t participating_shards =
      CeilOfRatio(full_pre_wrap_size, shard_size);

  // When padded beyond CeilOfRatio(full_pre_wrap_size, P), the last
  // participating shard is partial unless full_pre_wrap_size is a multiple of
  // shard_size.
  bool last_shard_is_full = full_pre_wrap_size % shard_size == 0;

  if (last_shard_is_full || !handle_last_shard) {
    TF_RET_CHECK(left_amount <= shard_size)
        << "Left amount must be entirely within a shard";
    TF_RET_CHECK(right_amount <= shard_size)
        << "Right amount must be entirely within a shard";
  } else {
    const int64_t final_shard_size =
        full_pre_wrap_size - ((participating_shards - 1) * shard_size);
    TF_RET_CHECK(left_amount <= final_shard_size)
        << "Left amount must be entirely within final shard";
    TF_RET_CHECK(right_amount <= final_shard_size)
        << "Right amount must be entirely within final shard";
  }

  HloInstruction* right_halo = nullptr;
  if (right_amount > 0) {
    std::vector<std::pair<int64_t, int64_t>> pairs;
    if (element_sharding.UseNamedShardingLeaf()) {
      element_sharding =
          HloSharding::V3ToV2Sharding(element_sharding.named_sharding());
    }
    element_sharding.EachTile([&](absl::Span<const int64_t> indices,
                                  int64_t device) {
      if (indices[dim] >= participating_shards) {
        return;
      }
      std::vector<int64_t> dst_idx(indices.begin(), indices.end());
      dst_idx[dim] += participating_shards - 1;
      dst_idx[dim] %= participating_shards;
      if (!handle_last_shard && dst_idx[dim] == participating_shards - 1) {
        return;
      }
      pairs.emplace_back(device, element_sharding.tile_assignment()(dst_idx));
    });
    absl::c_sort(pairs);

    Shape slice_shape = local_input->shape();
    slice_shape.set_dimensions(dim, right_amount);
    std::vector<int64_t> slice_starts(pre_wrap_shape.dimensions().size(), 0);
    std::vector<int64_t> slice_limits(local_input->shape().dimensions().begin(),
                                      local_input->shape().dimensions().end());
    slice_limits[dim] = right_amount;
    HloInstruction* slice_to_send =
        b_.AddInstruction(HloInstruction::CreateSlice(
            slice_shape, local_input, slice_starts, slice_limits,
            std::vector<int64_t>(pre_wrap_shape.dimensions().size(), 1)));

    right_halo = collective_ops_creator_.create_collective_permute(
        &b_, slice_to_send, pairs, NewChannel());
  }

  Shape single_element_per_device_shape = pre_wrap_shape;
  single_element_per_device_shape.set_dimensions(dim, participating_shards);
  HloInstruction* shard_offset = MakePartitionOffsets(
      single_element_per_device_shape, element_sharding,
      MakePartitioningState().partition_id, &b_, S32, {dim})[dim];

  PrimitiveType offset_type =
      (full_pre_wrap_size >= std::numeric_limits<int32_t>::max() ||
       shard_size >= std::numeric_limits<int32_t>::max() ||
       shard_size > std::numeric_limits<int32_t>::max() - left_amount)
          ? S64
          : S32;
  HloInstruction* zero_offset = b_.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0(offset_type, 0)));

  HloInstruction* left_halo = nullptr;
  HloInstruction* participating_shards_minus_one_op =
      b_.AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::CreateR0<int32_t>(participating_shards - 1)));

  HloInstruction* is_last = b_.AddInstruction(HloInstruction::CreateCompare(
      ShapeUtil::ChangeElementType(shard_offset->shape(), PRED), shard_offset,
      participating_shards_minus_one_op, Comparison::Direction::kEq));
  if (left_amount > 0) {
    std::vector<std::pair<int64_t, int64_t>> pairs;
    if (element_sharding.UseNamedShardingLeaf()) {
      element_sharding =
          HloSharding::V3ToV2Sharding(element_sharding.named_sharding());
    }
    element_sharding.EachTile([&](absl::Span<const int64_t> indices,
                                  int64_t device) {
      if (indices[dim] >= participating_shards) {
        return;
      }
      std::vector<int64_t> dst_idx(indices.begin(), indices.end());
      dst_idx[dim] += 1;
      dst_idx[dim] %= participating_shards;
      if (!handle_last_shard && dst_idx[dim] == 0) {
        return;
      }
      pairs.emplace_back(device, element_sharding.tile_assignment()(dst_idx));
    });
    std::sort(pairs.begin(), pairs.end());

    Shape dynamic_slice_shape = local_input->shape();
    dynamic_slice_shape.set_dimensions(dim, left_amount);

    std::vector<int64_t> slice_sizes(local_input->shape().dimensions().begin(),
                                     local_input->shape().dimensions().end());

    HloInstruction* slice_to_send = nullptr;
    if (last_shard_is_full || !handle_last_shard) {
      std::vector<int64_t> start_indices(pre_wrap_shape.dimensions().size(), 0);
      std::vector<int64_t> strides(pre_wrap_shape.dimensions().size(), 1);
      start_indices[dim] = shard_size - left_amount;
      slice_to_send = b_.AddInstruction(
          HloInstruction::CreateSlice(dynamic_slice_shape, local_input,
                                      start_indices, slice_sizes, strides));
    } else {
      HloInstruction* other_offset =
          b_.AddInstruction(HloInstruction::CreateConstant(
              LiteralUtil::CreateR0(offset_type, shard_size - left_amount)));
      HloInstruction* last_offset = b_.AddInstruction(
          HloInstruction::CreateConstant(LiteralUtil::CreateR0(
              offset_type,
              (full_pre_wrap_size - shard_size * (participating_shards - 1)) -
                  left_amount)));
      HloInstruction* start_idx =
          b_.AddInstruction(HloInstruction::CreateTernary(
              ShapeUtil::MakeShape(offset_type, {}), HloOpcode::kSelect,
              is_last, last_offset, other_offset));

      std::vector<HloInstruction*> start_indices(
          pre_wrap_shape.dimensions().size(), zero_offset);
      start_indices[dim] = start_idx;

      slice_sizes[dim] = left_amount;

      slice_to_send = b_.AddInstruction(HloInstruction::CreateDynamicSlice(
          dynamic_slice_shape, local_input, start_indices, slice_sizes));
    }

    left_halo = collective_ops_creator_.create_collective_permute(
        &b_, slice_to_send, pairs, NewChannel());
  }

  HloInstruction* super_shard = local_input;

  int64_t max_end_index = max_start_index + post_halo_shard_size;
  int64_t result_right_padding =
      max_end_index - left_amount - shard_size - right_amount;
  if (result_right_padding < 0) {
    result_right_padding = 0;
  }

  if (last_shard_is_full || !handle_last_shard) {
    std::vector<HloInstruction*> concat_ops;
    if (left_halo) {
      if (first_shard_uses_pad_value) {
        TF_RET_CHECK(pad_value != nullptr);
        HloInstruction* zero_shard_offset = b_.AddInstruction(
            HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(0)));
        HloInstruction* is_first =
            b_.AddInstruction(HloInstruction::CreateCompare(
                ShapeUtil::ChangeElementType(shard_offset->shape(), PRED),
                shard_offset, zero_shard_offset, Comparison::Direction::kEq));
        HloInstruction* broadcasted_pad_value = b_.AddInstruction(
            HloInstruction::CreateBroadcast(left_halo->shape(), pad_value, {}));
        left_halo = b_.AddInstruction(HloInstruction::CreateTernary(
            left_halo->shape(), HloOpcode::kSelect, is_first,
            broadcasted_pad_value, left_halo));
      }
      concat_ops.push_back(left_halo);
    }
    if (first_shard_uses_pad_value) {
      TF_RET_CHECK(pad_value != nullptr);
      int64_t leftover_offset =
          full_pre_wrap_size - (participating_shards - 1) * shard_size;
      PrimitiveType index_type =
          (full_pre_wrap_size >= std::numeric_limits<int32_t>::max() ||
           shard_size >= std::numeric_limits<int32_t>::max())
              ? S64
              : S32;
      Shape index_shape =
          ShapeUtil::ChangeElementType(local_input->shape(), index_type);
      HloInstruction* iota =
          b_.AddInstruction(HloInstruction::CreateIota(index_shape, dim));
      HloInstruction* limit_index =
          b_.AddInstruction(HloInstruction::CreateConstant(
              LiteralUtil::CreateR0(index_type, leftover_offset)));
      HloInstruction* shard_size_const =
          b_.AddInstruction(HloInstruction::CreateConstant(
              LiteralUtil::CreateR0(index_type, shard_size)));
      HloInstruction* true_limit_index =
          b_.AddInstruction(HloInstruction::CreateTernary(
              limit_index->shape(), HloOpcode::kSelect, is_last, limit_index,
              shard_size_const));
      HloInstruction* limit_index_broadcasted = b_.AddInstruction(
          HloInstruction::CreateBroadcast(index_shape, true_limit_index, {}));
      HloInstruction* is_less = b_.AddInstruction(HloInstruction::CreateCompare(
          ShapeUtil::ChangeElementType(index_shape, PRED), iota,
          limit_index_broadcasted, Comparison::Direction::kLt));
      HloInstruction* broadcasted_pad_value = b_.AddInstruction(
          HloInstruction::CreateBroadcast(local_input->shape(), pad_value, {}));
      local_input = b_.AddInstruction(HloInstruction::CreateTernary(
          local_input->shape(), HloOpcode::kSelect, is_less, local_input,
          broadcasted_pad_value));
    }
    concat_ops.push_back(local_input);
    if (right_halo) {
      concat_ops.push_back(right_halo);
    }
    Shape concat_shape = local_input->shape();
    concat_shape.set_dimensions(dim, shard_size + left_amount + right_amount);
    super_shard = b_.AddInstruction(
        HloInstruction::CreateConcatenate(concat_shape, concat_ops, dim));
  } else {
    if (left_halo) {
      Shape concat_shape = local_input->shape();
      concat_shape.set_dimensions(dim, shard_size + left_amount);

      HloInstruction* mid_concat_ops[2] = {left_halo, local_input};
      super_shard = b_.AddInstruction(
          HloInstruction::CreateConcatenate(concat_shape, mid_concat_ops, dim));
    }

    if (right_halo) {
      auto paddingConfig =
          MakeNoPaddingConfig(super_shard->shape().dimensions().size());
      paddingConfig.mutable_dimensions(dim)->set_edge_padding_high(
          right_amount + result_right_padding);
      auto zero = b_.AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::Zero(super_shard->shape().element_type())));
      Shape padded_shape = super_shard->shape();
      padded_shape.set_dimensions(dim, padded_shape.dimensions(dim) +
                                           right_amount + result_right_padding);

      auto padded_super_shard = b_.AddInstruction(HloInstruction::CreatePad(
          padded_shape, super_shard, pad_value ? pad_value : zero,
          paddingConfig));

      std::vector<HloInstruction*> start_indices(
          pre_wrap_shape.dimensions().size(), zero_offset);

      HloInstruction* last_offset = b_.AddInstruction(
          HloInstruction::CreateConstant(LiteralUtil::CreateR0(
              offset_type,
              left_amount + (full_pre_wrap_size -
                             (participating_shards - 1) * shard_size))));
      HloInstruction* other_offset =
          b_.AddInstruction(HloInstruction::CreateConstant(
              LiteralUtil::CreateR0(offset_type, left_amount + shard_size)));

      HloInstruction* start_idx =
          b_.AddInstruction(HloInstruction::CreateTernary(
              ShapeUtil::MakeShape(offset_type, {}), HloOpcode::kSelect,
              is_last, last_offset, other_offset));

      start_indices[dim] = start_idx;

      super_shard = b_.AddInstruction(HloInstruction::CreateDynamicUpdateSlice(
          padded_shape, padded_super_shard, right_halo, start_indices));
      result_right_padding = 0;
    }
  }

  if (result_right_padding > 0) {
    auto paddingConfig =
        MakeNoPaddingConfig(super_shard->shape().dimensions().size());
    paddingConfig.mutable_dimensions(dim)->set_edge_padding_high(
        result_right_padding);
    auto zero = b_.AddInstruction(HloInstruction::CreateConstant(
        LiteralUtil::Zero(super_shard->shape().element_type())));
    Shape padded_shape = super_shard->shape();
    padded_shape.set_dimensions(
        dim, padded_shape.dimensions(dim) + result_right_padding);
    super_shard = b_.AddInstruction(
        HloInstruction::CreatePad(padded_shape, super_shard,
                                  pad_value ? pad_value : zero, paddingConfig));
  }

  return std::make_pair(super_shard, shard_offset);
}

absl::Status SpmdPartitioningVisitor::HandleCustomCallSPMDInternal_MultiSlice(
    HloInstruction* hlo) {
  ABSL_ASSIGN_OR_RETURN(SpmdMultiSliceConfig config, ParseSpmdMultiSliceConfig(hlo));
  const int64_t dim = config.dimension;
  const int64_t bufferize = config.bufferize;
  const int64_t amount = config.amount;
  const int64_t start_index = config.start_indices[dim];
  const int64_t limit_index = config.limit_indices[dim];

  const HloInstruction* input_operand = hlo->operand(0);
  PartitionedHlo input = GetPartitionedHlo(input_operand);
  TF_RET_CHECK(hlo->sharding().IsTuple())
      << "MultiSlice output must be a tuple.";
  const HloSharding& element_sharding = hlo->sharding().tuple_elements()[0];

  // Check that all tuple elements have the same sharding.
  for (size_t i = 0; i < hlo->sharding().tuple_elements().size(); ++i) {
    TF_RET_CHECK(hlo->sharding().tuple_elements()[i] == element_sharding)
        << "All elements of MultiSlice output must have the same sharding.";
  }

  const Shape& output_shape = hlo->shape().tuple_shapes(0);

  const int64_t full_input_size = input_operand->shape().dimensions(dim);
  const int64_t sharded_input_size = input.hlo()->shape().dimensions(dim);

  const int64_t participating_shards =
      CeilOfRatio(full_input_size, sharded_input_size);

  // Here to perform all the slices at once, we construct a super shard, and
  // then perform collective permute to exchange the halo elements, and then
  // slice the results.

  int64_t post_elems_per_shard =
      CeilOfRatio(output_shape.dimensions(dim), participating_shards);

  TF_RET_CHECK(start_index <= sharded_input_size)
      << "Start index must be less than or equal to sharded input size.";

  TF_RET_CHECK(limit_index >= (participating_shards - 1) * sharded_input_size)
      << "Limit index must occur on the last shard.";

  // Consider a tensor with 4 shards, whose data we care about is 0-D
  // [xyz01][23456][789AB][CDuvm]
  // per_partition_before = ceildiv(size, partitions)
  // per_partition_after = ceildiv(limit - start, partitions)
  // Max needed to shift to the right will be on the last index, partition - 1
  //  * total data in that section before partition (negated if none there and
  //  is at end of previous)
  //     = limit - (partitions - 1) * per_partition_before
  //  * total data which needs to be moved
  //     = per_partition_after - min(per_partition_after, (limit + amount -
  //     (partitions - 1) * per_partition_before))
  // Max needed to shift to the left will be on the first index 0
  //  * total data in that partition:
  //     = per_partition_before - start
  //  * total data will be max data in that partition
  //    = per_partition_after + amount- min(per_partition_after + amount,
  //                                        per_partition_before - start)
  // This ensures all the data is available on the local shard, so we can
  // perform all the slices at once.

  int64_t from_right = std::max<int64_t>(
      0, post_elems_per_shard + amount - sharded_input_size + start_index);

  int64_t from_left =
      std::max<int64_t>(0, (participating_shards - 1) *
                                   (sharded_input_size - post_elems_per_shard) -
                               start_index);

  // Semantics of MultiSlice return amount + 1 results (or specifically, the
  // given slice, and amount slices after), the original result is handled by
  // post_elems_per_shard so we need to add amount to it to get the others.
  int64_t post_halo_shard_size = post_elems_per_shard;

  // We now must actually index into our super shard and get the desired data.
  // We want the data starting at start_index + per_partition_after *
  // shard_offset in the overall previous array. We know that our local shard
  // starts at per_partition_before * shard_offset Therefore the supershard
  // start index is:
  //     -from_left + per_partition_before * shard_offset
  // As a result we must index into our super shard at the difference of the two
  // aka:
  //     start_index + per_partition_after * shard_offset - (from_left +
  //     per_partition_before * shard_offset)
  // = (start_index + from_left) + (per_partition_after - per_partition_before)
  // * shard_offset

  int64_t max_start_index =
      (start_index + from_left) +
      (post_halo_shard_size - sharded_input_size) * (participating_shards - 1);

  ABSL_ASSIGN_OR_RETURN(
      auto super_shard_and_offset,
      ConstructHaloExchangeSuperShard(
          input_operand, dim, /*left_amount=*/from_left,
          /*right_amount=*/from_right,
          /*handle_last_shard=*/false, max_start_index, post_halo_shard_size));
  auto&& [super_shard, shard_offset] = super_shard_and_offset;

  HloInstruction* shard_to_slice;
  int64_t additional_offset = 0;
  if (post_elems_per_shard != sharded_input_size) {
    HloInstruction* zero_offset = b_.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(0)));

    Shape slice_shape = super_shard->shape();
    slice_shape.set_dimensions(dim, post_elems_per_shard + amount);

    HloInstruction* shard_size_change = b_.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(
            post_elems_per_shard - sharded_input_size)));

    HloInstruction* start = b_.AddInstruction(HloInstruction::CreateBinary(
        shard_offset->shape(), HloOpcode::kMultiply, shard_offset,
        shard_size_change));

    HloInstruction* constant_offset =
        b_.AddInstruction(HloInstruction::CreateConstant(
            LiteralUtil::CreateR0<int32_t>(start_index + from_left)));

    start = b_.AddInstruction(HloInstruction::CreateBinary(
        start->shape(), HloOpcode::kAdd, start, constant_offset));

    std::vector<HloInstruction*> start_indices(slice_shape.dimensions().size(),
                                               zero_offset);
    start_indices[dim] = start;

    std::vector<int64_t> slice_sizes(super_shard->shape().dimensions().begin(),
                                     super_shard->shape().dimensions().end());
    slice_sizes[dim] = post_elems_per_shard + amount;

    shard_to_slice = b_.AddInstruction(HloInstruction::CreateDynamicSlice(
        slice_shape, super_shard, start_indices, slice_sizes));
  } else {
    shard_to_slice = super_shard;
    additional_offset = start_index + from_left;
  }

  if (bufferize) {
    shard_to_slice = b_.AddInstruction(HloInstruction::CreateUnary(
        shard_to_slice->shape(), HloOpcode::kOptimizationBarrier,
        shard_to_slice));
  }

  std::vector<HloInstruction*> sliced_results;
  sliced_results.reserve(amount + 1);
  for (int64_t i = 0; i <= amount; ++i) {
    Shape final_slice_shape = shard_to_slice->shape();
    final_slice_shape.set_dimensions(dim, post_elems_per_shard);
    std::vector<int64_t> slice_starts(final_slice_shape.dimensions().size(), 0);
    slice_starts[dim] = i + additional_offset;
    std::vector<int64_t> slice_limits(
        shard_to_slice->shape().dimensions().begin(),
        shard_to_slice->shape().dimensions().end());
    slice_limits[dim] = i + post_elems_per_shard + additional_offset;
    sliced_results.push_back(b_.AddInstruction(HloInstruction::CreateSlice(
        final_slice_shape, shard_to_slice, slice_starts, slice_limits,
        std::vector<int64_t>(final_slice_shape.dimensions().size(), 1))));
  }

  HloInstruction* result_tuple =
      b_.AddInstruction(HloInstruction::CreateTuple(sliced_results));
  SetPartitionedHlo(hlo, result_tuple);
  return absl::OkStatus();
}

absl::Status SpmdPartitioningVisitor::HandleCustomCallSPMDInternal_MultiPad(
    HloInstruction* hlo) {
  ABSL_ASSIGN_OR_RETURN(auto int_attrs, ParseOpaqueAsAttributes(hlo));

  auto dim_it = int_attrs.find("dimension");
  TF_RET_CHECK(dim_it != int_attrs.end())
      << "No dimension attribute in SPMD multi pad op";
  int64_t dim = dim_it->second;

  auto bufferize_it = int_attrs.find("bufferize");
  TF_RET_CHECK(bufferize_it != int_attrs.end())
      << "No bufferize attribute in SPMD multi pad op";
  int64_t bufferize = bufferize_it->second;

  auto amount_it = int_attrs.find("amt");
  TF_RET_CHECK(amount_it != int_attrs.end())
      << "No amt attribute in SPMD multi pad op";
  int64_t amount = amount_it->second;

  const HloInstruction* input_operand = hlo->operand(0);
  PartitionedHlo input = GetPartitionedHlo(input_operand);
  TF_RET_CHECK(hlo->sharding().IsTuple()) << "MultiPad output must be a tuple.";
  const HloSharding& element_sharding = hlo->sharding().tuple_elements()[0];

  // Check that all tuple elements have the same sharding.
  for (uint64_t i = 0; i < hlo->sharding().tuple_elements().size(); ++i) {
    TF_RET_CHECK(hlo->sharding().tuple_elements()[i] == element_sharding)
        << "All elements of MultiPad output must have the same sharding.";
  }

  const Shape& output_shape = hlo->shape().tuple_shapes(0);

  const int64_t full_input_size = input_operand->shape().dimensions(dim);
  const int64_t sharded_input_size = input.hlo()->shape().dimensions(dim);

  const int64_t participating_shards =
      CeilOfRatio(full_input_size, sharded_input_size);

  // Here to perform all the slices at once, we construct a super shard, and
  // then perform collective permute to exchange the halo elements, and then
  // slice the results.

  int64_t post_elems_per_shard =
      CeilOfRatio(output_shape.dimensions(dim), participating_shards);

  TF_RET_CHECK(amount <= sharded_input_size)
      << "Amountmust be less than or equal to sharded input size.";

  TF_RET_CHECK(amount <= full_input_size -
                             (participating_shards - 1) * sharded_input_size)
      << "Amount must fit within occur on the last shard.";

  // Consider a tensor with 4 shards, whose data we care about is 1-D
  //
  // Case 1) The amt causes the shard size to increase:
  // [0123][4567][89AB][CDEF]
  // and we want to pad 1 element onto each side.
  // ->
  // [.0123][45678][9ABCD][EF___]
  //
  // Case 2) The amt does not cause the shard size to increase:
  // [0123][4567][89AB][CDE_]
  // and we want to pad 1 element onto each side.
  // ->
  // [.012][3456][789A][BCDE]
  // [0123][4567][89AB][CDE.]
  //
  // To begin with we will consider the second case, as it is easier.
  TF_RET_CHECK(post_elems_per_shard == sharded_input_size)
      << "Post elems per shard must be equal to sharded input size.";

  int64_t from_right = 0;
  int64_t from_left = amount;

  int64_t post_halo_shard_size = post_elems_per_shard;

  int64_t max_start_index = amount;

  HloInstruction* pad_value = GetPartitionedHlo(hlo->operand(1)).hlo();

  ABSL_ASSIGN_OR_RETURN(auto super_shard_and_offset,
                   ConstructHaloExchangeSuperShard(
                       input_operand, dim, /*left_amount=*/from_left,
                       /*right_amount=*/from_right,
                       /*handle_last_shard=*/false, max_start_index,
                       post_halo_shard_size, pad_value,
                       /*first_shard_uses_pad_value=*/true));

  HloInstruction* shard_to_slice = super_shard_and_offset.first;

  if (bufferize) {
    shard_to_slice = b_.AddInstruction(HloInstruction::CreateUnary(
        shard_to_slice->shape(), HloOpcode::kOptimizationBarrier,
        shard_to_slice));
  }

  std::vector<HloInstruction*> sliced_results;
  sliced_results.reserve(amount + 1);
  for (int64_t i = 0; i <= amount; ++i) {
    Shape final_slice_shape = shard_to_slice->shape();
    final_slice_shape.set_dimensions(dim, post_elems_per_shard);
    std::vector<int64_t> slice_starts(final_slice_shape.dimensions().size(), 0);
    slice_starts[dim] = i;
    std::vector<int64_t> slice_limits(
        shard_to_slice->shape().dimensions().begin(),
        shard_to_slice->shape().dimensions().end());
    slice_limits[dim] = i + post_elems_per_shard;
    sliced_results.push_back(b_.AddInstruction(HloInstruction::CreateSlice(
        final_slice_shape, shard_to_slice, slice_starts, slice_limits,
        std::vector<int64_t>(final_slice_shape.dimensions().size(), 1))));
  }

  HloInstruction* result_tuple =
      b_.AddInstruction(HloInstruction::CreateTuple(sliced_results));
  SetPartitionedHlo(hlo, result_tuple);
  return absl::OkStatus();
}

absl::StatusOr<HloInstruction*> SpmdPartitioningVisitor::EmitWrapOnLocalShard(
    HloInstruction* local_input, const Shape& pre_wrap_shape,
    const HloSharding& element_sharding, int64_t dim, int64_t left_amount,
    int64_t right_amount, std::optional<int64_t> padded_input_size,
    std::optional<int64_t> padded_output_size) {
  ABSL_RETURN_IF_ERROR(ValidateLocalShardForHaloExchange(
      local_input, pre_wrap_shape, element_sharding, dim, padded_input_size));
  TF_RET_CHECK(left_amount >= 0 && right_amount >= 0)
      << "Wrap amounts must be non-negative in SPMD wrap op";
  const int64_t full_pre_wrap_size = pre_wrap_shape.dimensions(dim);
  const int64_t shard_size = local_input->shape().dimensions(dim);
  TF_RET_CHECK(left_amount <= full_pre_wrap_size &&
               right_amount <= full_pre_wrap_size)
      << "Wrap amounts must not exceed operand dimension size in SPMD wrap op";
  TF_RET_CHECK(left_amount <=
                   std::numeric_limits<int64_t>::max() - full_pre_wrap_size &&
               right_amount <= std::numeric_limits<int64_t>::max() -
                                   full_pre_wrap_size - left_amount)
      << "Wrap amounts overflow post-wrap size in SPMD wrap op";

  const int64_t participating_shards =
      CeilOfRatio(full_pre_wrap_size, shard_size);

  const int64_t post_wrap_size =
      full_pre_wrap_size + left_amount + right_amount;
  if (padded_output_size.has_value()) {
    TF_RET_CHECK(*padded_output_size >= post_wrap_size)
        << "Padded output size is smaller than post-wrap size in SPMD wrap op";
  }
  Shape post_wrap_shape = pre_wrap_shape;
  post_wrap_shape.set_dimensions(dim,
                                 padded_output_size.value_or(post_wrap_size));
  const int64_t post_wrap_shard_size =
      MakePartitionedShape(post_wrap_shape, element_sharding).dimensions(dim);
  const int64_t active_output_shards =
      CeilOfRatio(post_wrap_size, post_wrap_shard_size);
  int64_t right_halo_amount = right_amount;
  if (post_wrap_shard_size >= shard_size) {
    const int64_t last_active_shard = active_output_shards - 1;
    // Result shards are at least as long as operand shards, so each active
    // result shard starts at or further into its super shard than the previous
    // one. Bound the right halo by the active result shards; trailing
    // all-padding shards are filled by `result_right_padding`.
    if (last_active_shard > 0) {
      right_halo_amount =
          std::max(right_halo_amount,
                   last_active_shard * (post_wrap_shard_size - shard_size) -
                       left_amount);
    }
    if (last_active_shard < participating_shards - 1) {
      right_halo_amount = std::max(
          right_halo_amount,
          post_wrap_size - (last_active_shard + 1) * shard_size - left_amount);
    }
  }
  // The super shard below only reaches the adjacent operand shards, the last of
  // which may be partial, and lays the result out over the shards that hold
  // operand data.
  const int64_t last_shard_size =
      full_pre_wrap_size - (participating_shards - 1) * shard_size;
  const bool fits_super_shard = post_wrap_shard_size >= shard_size &&
                                active_output_shards <= participating_shards &&
                                left_amount <= last_shard_size &&
                                right_halo_amount <= last_shard_size;
  if (!fits_super_shard) {
    // ExchangeHaloCompact stores per-shard slice offsets and padding bounds in
    // int32_t tables.
    TF_RET_CHECK(std::max(shard_size, post_wrap_shard_size) <=
                 std::numeric_limits<int32_t>::max())
        << "Compact wrap requires S32-representable shard sizes";
    HloInstruction* partition_id = MakePartitioningState().partition_id;
    HloInstruction* shard_ordinal =
        MakeTiledPartitionOrdinals(element_sharding, partition_id, &b_)[dim];
    // Returns the result shard of an array that holds the first `size` operand
    // elements from result index `start` on, preceded by the last `wrap_low`
    // and followed by the first `wrap_high` of them. Its other elements are
    // unspecified. Compact halo exchange brings the elements to the result
    // shards from any number of shards away.
    auto place_operand = [&](int64_t start, int64_t size, int64_t wrap_low = 0,
                             int64_t wrap_high = 0) {
      Shape base_shape = pre_wrap_shape;
      base_shape.set_dimensions(dim, size);
      // Result shard i starts at operand index
      // `i * post_wrap_shard_size - start`.
      const int64_t growth = post_wrap_shard_size - shard_size;
      return ExchangeHaloCompact(
          local_input, base_shape,
          OffsetCalculation(
              MultiplyAddDivideOffsetCalculation(-growth, start, 1)),
          OffsetCalculation(
              MultiplyAddDivideOffsetCalculation(growth, growth - start, 1)),
          /*pad_value=*/nullptr, dim, element_sharding, shard_ordinal,
          collective_ops_creator_, next_channel_id_, &b_, wrap_low, wrap_high);
    };
    if (full_pre_wrap_size % shard_size == 0) {
      return place_operand(left_amount, full_pre_wrap_size, left_amount,
                           right_amount);
    }
    // The halo exchange cannot wrap around a partial last shard, so the wrapped
    // array is assembled from three copies of the operand that start at result
    // indices `left_amount - full_pre_wrap_size`, `left_amount` and
    // `left_amount + full_pre_wrap_size`.
    HloInstruction* result = place_operand(left_amount, full_pre_wrap_size);

    // The index along `dim` that the elements of the result shard have in the
    // wrapped array.
    HloInstruction* shard_start = MakePartitionOffsets(
        post_wrap_shape, element_sharding, partition_id, &b_, {dim})[dim];
    const PrimitiveType index_type = shard_start->shape().element_type();
    const Shape index_shape =
        ShapeUtil::ChangeElementType(result->shape(), index_type);
    HloInstruction* result_index =
        b_.AddInstruction(HloInstruction::CreateBinary(
            index_shape, HloOpcode::kAdd,
            b_.AddInstruction(HloInstruction::CreateIota(index_shape, dim)),
            b_.AddInstruction(HloInstruction::CreateBroadcast(
                index_shape, shard_start, {}))));
    // Takes the elements below result index `limit` from `below` and the
    // others from `rest`.
    auto select_below = [&](int64_t limit, HloInstruction* below,
                            HloInstruction* rest) {
      HloInstruction* is_below =
          b_.AddInstruction(HloInstruction::CreateCompare(
              ShapeUtil::ChangeElementType(index_shape, PRED), result_index,
              b_.AddInstruction(HloInstruction::CreateBroadcast(
                  index_shape, CreateR0WithType(index_type, limit, &b_), {})),
              Comparison::Direction::kLt));
      return b_.AddInstruction(HloInstruction::CreateTernary(
          rest->shape(), HloOpcode::kSelect, is_below, below, rest));
    };
    if (left_amount > 0) {
      result = select_below(
          left_amount,
          place_operand(left_amount - full_pre_wrap_size, full_pre_wrap_size),
          result);
    }
    if (right_amount > 0) {
      // Only the first `right_amount` elements of this copy are in the result.
      result = select_below(
          left_amount + full_pre_wrap_size, result,
          place_operand(left_amount + full_pre_wrap_size, right_amount));
    }
    return result;
  }
  const int64_t shard_delta = post_wrap_shard_size - shard_size;
  const int64_t max_start_index = shard_delta * (participating_shards - 1);
  ABSL_ASSIGN_OR_RETURN(
      auto super_shard_and_offset,
      ConstructHaloExchangeSuperShard(
          local_input, pre_wrap_shape, element_sharding, dim, left_amount,
          right_halo_amount, /*handle_last_shard=*/true, max_start_index,
          post_wrap_shard_size, /*pad_value=*/nullptr,
          /*first_shard_uses_pad_value=*/false, padded_input_size));
  auto&& [super_shard, shard_offset] = super_shard_and_offset;
  const PrimitiveType offset_type =
      (max_start_index > std::numeric_limits<int32_t>::max() ||
       shard_delta > std::numeric_limits<int32_t>::max())
          ? S64
          : S32;
  HloInstruction* zero_offset = b_.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0(offset_type, 0)));

  Shape slice_shape = super_shard->shape();
  slice_shape.set_dimensions(dim, post_wrap_shard_size);

  HloInstruction* typed_shard_offset = shard_offset;
  if (typed_shard_offset->shape().element_type() != offset_type) {
    typed_shard_offset = b_.AddInstruction(HloInstruction::CreateConvert(
        ShapeUtil::ChangeElementType(typed_shard_offset->shape(), offset_type),
        typed_shard_offset));
  }
  HloInstruction* shard_size_change =
      b_.AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::CreateR0(offset_type, shard_delta)));

  HloInstruction* start = b_.AddInstruction(HloInstruction::CreateBinary(
      typed_shard_offset->shape(), HloOpcode::kMultiply, typed_shard_offset,
      shard_size_change));

  std::vector<HloInstruction*> start_indices(pre_wrap_shape.dimensions().size(),
                                             zero_offset);
  start_indices[dim] = start;

  std::vector<int64_t> slice_sizes(super_shard->shape().dimensions().begin(),
                                   super_shard->shape().dimensions().end());
  slice_sizes[dim] = post_wrap_shard_size;

  return b_.AddInstruction(HloInstruction::CreateDynamicSlice(
      slice_shape, super_shard, start_indices, slice_sizes));
}

absl::Status SpmdPartitioningVisitor::HandleCustomCallSPMDInternal_Wrap(
    HloInstruction* hlo) {
  ABSL_ASSIGN_OR_RETURN(SpmdWrapConfig config, ParseSpmdWrapConfig(hlo));
  const HloInstruction* input_operand = hlo->operand(0);
  TF_RET_CHECK(hlo->has_sharding() && input_operand->has_sharding() &&
               hlo->sharding() == input_operand->sharding())
      << "SPMD wrap op input and output shardings must match";
  const int64_t dim = config.dimension;
  const int64_t operand_dim = input_operand->shape().dimensions(dim);
  const int64_t output_dim = hlo->shape().dimensions(dim);
  const bool has_padded_input = config.input_size.has_value();
  const HloSharding& element_sharding = input_operand->sharding();
  TF_RET_CHECK(!element_sharding.IsTuple() && element_sharding.IsTiled())
      << "Halo Exchange requires sharding along the wrap dimension.";
  Shape logical_input_shape = input_operand->shape();
  logical_input_shape.set_dimensions(
      dim, config.LogicalInputSize(input_operand->shape()));
  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * result,
      EmitWrapOnLocalShard(
          GetPartitionedHlo(input_operand).Reshard(element_sharding).hlo(),
          logical_input_shape, element_sharding, dim, config.left_amount,
          config.right_amount,
          has_padded_input ? std::optional<int64_t>(operand_dim) : std::nullopt,
          has_padded_input ? std::optional<int64_t>(output_dim)
                           : std::nullopt));

  SetPartitionedHlo(hlo, result);
  return absl::OkStatus();
}

std::unique_ptr<HloInstruction> CreateCustomCallSPMDInternal_RotateRight(
    HloInstruction* input, int64_t dim, int64_t amount) {
  std::string opaque = absl::StrCat("dimension=", dim, ",amount=", amount);
  return HloInstruction::CreateCustomCall(input->shape(), {input},
                                          kSPMDOpRotateRight, opaque);
}

absl::Status SpmdPartitioningVisitor::HandleCustomCall(HloInstruction* hlo) {
  if (auto* partitioner = GetCustomCallPartitioner(hlo->custom_call_target())) {
    return partitioner->Partition(this, hlo);
  }
  if (hlo->custom_call_target() == "SPMDFullToShardShape") {
    // This op switches from auto partitioning to manual partitioning.
    auto input_partitioned = GetPartitionedHlo(hlo->operand(0));
    if (!EvenlyPartitions(hlo->shape(), input_partitioned.sharding())) {
      input_partitioned = input_partitioned.PadWithValue(
          CreateR0WithType(hlo->shape().element_type(), 0, &b_));
    }
    auto input = input_partitioned.hlo();
    TF_RET_CHECK(hlo->sharding().IsManual() ||
                 hlo->sharding().IsManualSubgroup());
    TF_RET_CHECK(ShapeUtil::Compatible(
        input->shape(), MakePartitionedShape(hlo->shape(), hlo->sharding())));
    auto copy = b_.AddInstruction(
        HloInstruction::CreateUnary(input->shape(), HloOpcode::kCopy, input));
    SetPartitionedHlo(hlo, copy);
    return absl::OkStatus();
  }
  if (hlo->custom_call_target() == "SPMDShardToFullShape") {
    // This op switches from manual partitioning to auto partitioning.
    auto input = GetPartitionedHlo(hlo->operand(0)).hlo();
    TF_RET_CHECK(input->sharding().IsManual() ||
                 input->sharding().IsManualSubgroup());
    auto copy = b_.AddInstruction(
        HloInstruction::CreateUnary(input->shape(), HloOpcode::kCopy, input));
    TF_RET_CHECK(ShapeUtil::Compatible(
        copy->shape(), MakePartitionedShape(hlo->shape(), hlo->sharding())));
    SetPartitionedHlo(hlo, copy);
    return absl::OkStatus();
  }

  if (hlo->custom_call_target() == kSPMDOpRotateRight) {
    return HandleCustomCallSPMDInternal_RotateRight(hlo);
  }
  if (hlo->custom_call_target() == kSPMDOpMultiRotate) {
    return HandleCustomCallSPMDInternal_MultiRotate(hlo);
  }
  if (hlo->custom_call_target() == kSPMDOpMultiSlice) {
    return HandleCustomCallSPMDInternal_MultiSlice(hlo);
  }
  if (hlo->custom_call_target() == kSPMDOpMultiPad) {
    return HandleCustomCallSPMDInternal_MultiPad(hlo);
  }
  if (hlo->custom_call_target() == kSPMDOpWrap) {
    return HandleCustomCallSPMDInternal_Wrap(hlo);
  }

  ABSL_RETURN_IF_ERROR(ValidatePassthroughCustomCall(hlo, num_partitions_));

  if (hlo->sharding().IsSingleDevice()) {
    return HandleSingleDevice(hlo);
  }

  if (hlo->sharding().IsManual()) {
    // Handle manual custom calls by just cloning it and apply as sharding what
    // the system expects, which is UniqueDevice(0).
    std::vector<HloInstruction*> new_operands;
    new_operands.reserve(hlo->operands().size());
    for (HloInstruction* operand : hlo->operands()) {
      new_operands.push_back(GetPartitionedHlo(operand).hlo());
    }
    SetPartitionedHlo(hlo, [&] {
      auto* instr = b_.AddInstruction(
          hlo->CloneWithNewOperands(hlo->shape(), new_operands));
      if (hlo->shape().IsTuple()) {
        std::vector<HloSharding> subshardings(
            hlo->sharding().tuple_elements().size(),
            HloSharding::SingleDevice(0));
        instr->set_sharding(HloSharding::Tuple(hlo->shape(), subshardings));
      } else {
        instr->set_sharding(HloSharding::SingleDevice(0));
      }
      return instr;
    });
    return absl::OkStatus();
  }

  if (hlo->custom_call_target() == "compute-on-start") {
    std::vector<HloInstruction*> call_args;
    call_args.reserve(hlo->operand_count());
    for (int64_t i = 0; i < hlo->operand_count(); ++i) {
      call_args.push_back(GetPartitionedHlo(hlo->operand(i)).hlo());
    }
    SetPartitionedHlo(hlo, [&] {
      auto* custom_call = b_.AddInstruction(hlo->CloneWithNewOperands(
          MakePartitionedShape(hlo->shape(), hlo->sharding()), call_args));
      custom_call->set_raw_backend_config_string(
          hlo->raw_backend_config_string());
      custom_call->set_frontend_attributes(hlo->frontend_attributes());
      return custom_call;
    });
    return absl::OkStatus();
  }

  if (hlo->custom_call_target() == "compute-on-done") {
    return HandleElementwise(hlo);
  }

  if (hlo->custom_call_target() == "TopK") {
    return HandleCustomCallTopK(hlo);
  }

  if (hlo->custom_call_target() ==
      memory_annotations::kMoveToHostCustomCallTarget) {
    return HandleElementwise(hlo);
  }

  if (hlo->custom_call_target() == "LayoutConstraint") {
    return HandleElementwise(hlo);
  }

  if (hlo->custom_call_target() ==
          memory_annotations::kMoveToDeviceCustomCallTarget ||
      hlo->custom_call_target() ==
          memory_annotations::kPinToDeviceCustomCallTarget ||
      hlo->custom_call_target() ==
          memory_annotations::kPinToDeviceSramCustomCallTarget) {
    // Use the operand's sharding to shard the move-to-device op. This avoids
    // inserting any resharding before the custom call so that the
    // host-offloader pass can pattern match the offloading sequences correctly.
    const HloSharding& sharding = hlo->operand(0)->sharding();
    HloInstruction* move_to_device = b_.AddInstruction(
        hlo->CloneWithNewOperands(MakePartitionedShape(hlo->shape(), sharding),
                                  {GetPartitionedHlo(hlo->operand(0)).hlo()}));
    move_to_device->set_sharding(sharding);
    SetPartitionedHlo(hlo, PartitionedHlo(move_to_device, hlo->shape(),
                                          MakePartitioningState())
                               .Reshard(hlo->sharding()));
    return absl::OkStatus();
  }

  // Block-scaled dot with MX operands.
  if (hlo->custom_call_target() == "__op$block_scaled_dot") {
    // Evaluate the dimension numbers of the block-scaled dot.
    int dimensions_size = hlo->operand(0)->shape().dimensions().size();
    TF_RET_CHECK(dimensions_size == 2 || dimensions_size == 3);
    DotDimensionNumbers dimension_numbers;
    dimension_numbers.add_lhs_contracting_dimensions(dimensions_size - 1);
    dimension_numbers.add_rhs_contracting_dimensions(dimensions_size - 1);
    if (dimensions_size == 3) {
      dimension_numbers.add_lhs_batch_dimensions(0);
      dimension_numbers.add_rhs_batch_dimensions(0);
    }

    HloCustomCallInstruction* block_scaled_dot =
        Cast<HloCustomCallInstruction>(hlo);
    CreateShardedScaledDotFunctor create_sharded_scaled_dot_functor(
        block_scaled_dot, dimension_numbers);

    // Create a regular dot with equivalent operand and output shape to compute
    // the mapping for HandleDotHelper.
    PrecisionConfig precision_config;
    precision_config.mutable_operand_precision()->Resize(
        2, PrecisionConfig::DEFAULT);
    std::unique_ptr<HloInstruction> dot = HloInstruction::CreateDot(
        hlo->shape(), hlo->mutable_operand(0), hlo->mutable_operand(1),
        dimension_numbers, precision_config);
    dot_as_convolution_util::DotConvolutionDimsInfo mapping =
        dot_as_convolution_util::ParseDotGeneralFromDot(dot.get());

    return HandleDotHelper<CreateShardedScaledDotFunctor>(
        hlo, mapping, create_sharded_scaled_dot_functor);
  }

  return DefaultAction(hlo);
}

namespace {

constexpr absl::string_view kDceSinkCustomCallTarget = "dce_sink";

// Partitions `dce_sink` custom calls by consuming each operand's local shard
// directly without introducing resharding collectives.
class DceSinkCustomCallPartitioner : public CustomCallPartitioner {
 public:
  bool IsCustomCallShardable(const HloInstruction* instruction) const override {
    return ShapeUtil::IsEmptyTuple(instruction->shape());
  }

  bool CanPropagateShardingToOperands(
      const HloInstruction* instruction) const override {
    return false;
  }

  bool CanSideEffectingHaveReplicatedSharding() const override { return true; }

  std::optional<HloSharding> InferShardingFromOperands(
      const HloInstruction* instruction) const override {
    return HloSharding::Single(instruction->shape(), HloSharding::Replicate());
  }

  absl::Status Partition(spmd::SpmdPartitioningVisitor* partitioner,
                         HloInstruction* hlo) const override {
    TF_RET_CHECK(ShapeUtil::IsEmptyTuple(hlo->shape()))
        << "Expected empty-tuple result for dce_sink: " << hlo->ToString();
    auto* custom_call = Cast<HloCustomCallInstruction>(hlo);
    std::vector<HloInstruction*> partitioned_operands;
    partitioned_operands.reserve(hlo->operand_count());
    for (HloInstruction* operand : hlo->operands()) {
      partitioned_operands.push_back(
          partitioner->GetPartitionedHlo(operand).hlo());
    }

    std::unique_ptr<HloInstruction> cloned =
        hlo->CloneWithNewOperands(hlo->shape(), partitioned_operands);
    if (custom_call->layout_constrained()) {
      std::vector<Shape> operand_shapes_with_layout;
      operand_shapes_with_layout.reserve(partitioned_operands.size());
      for (int64_t i = 0; i < partitioned_operands.size(); ++i) {
        Shape operand_shape = partitioned_operands[i]->shape();
        ABSL_RETURN_IF_ERROR(LayoutUtil::CopyLayoutBetweenShapes(
            custom_call->operand_shapes_with_layout()[i], &operand_shape));
        operand_shapes_with_layout.push_back(std::move(operand_shape));
      }
      Cast<HloCustomCallInstruction>(cloned.get())
          ->set_operand_shapes_with_layout(
              std::move(operand_shapes_with_layout));
    }

    HloInstruction* partitioned_hlo =
        partitioner->builder()->AddInstruction(std::move(cloned));
    const HloSharding sharding =
        hlo->has_sharding()
            ? hlo->sharding().NormalizeTupleSharding(hlo->shape())
            : HloSharding::Single(hlo->shape(), HloSharding::Replicate());
    partitioned_hlo->set_sharding(sharding);
    partitioner->SetPartitionedHlo(
        hlo, PartitionedHlo(partitioned_hlo, hlo->shape(),
                            partitioner->MakePartitioningState()));
    return absl::OkStatus();
  }
};

struct DceSinkPartitionerRegisterer {
  DceSinkPartitionerRegisterer() {
    RegisterCustomCallPartitioner(
        kDceSinkCustomCallTarget,
        std::make_unique<DceSinkCustomCallPartitioner>());
  }
};

const DceSinkPartitionerRegisterer kDceSinkPartitionerRegisterer;

}  // namespace

}  // namespace spmd
}  // namespace xla
