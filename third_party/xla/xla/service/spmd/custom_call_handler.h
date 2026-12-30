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

#ifndef XLA_SERVICE_SPMD_CUSTOM_CALL_HANDLER_H_
#define XLA_SERVICE_SPMD_CUSTOM_CALL_HANDLER_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/service/shape_inference.h"
#include "xla/service/spmd/dot_handler.h"
#include "xla/service/spmd/shardy/constants.h"
#include "xla/service/spmd/spmd_partitioner.h"
#include "xla/shape.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace spmd {

// Creators of custom ops defined by the partitioner itself.

// Creates a custom op that rotates data along `dim` with the given amount.
std::unique_ptr<HloInstruction> CreateCustomCallSPMDInternal_RotateRight(
    HloInstruction* input, int64_t dim, int64_t amount);

inline constexpr absl::string_view kSPMDOpMultiRotate =
    "_SPMDInternalOp_MultiRotate";
inline constexpr absl::string_view kSPMDOpMultiSlice =
    "_SPMDInternalOp_MultiSlice";
inline constexpr absl::string_view kSPMDOpWrap = "_SPMDInternalOp_Wrap";

// Parsed integer and integer-array attributes from an SPMD custom call opaque
// string. Storing both kinds in a single map enforces key uniqueness across
// scalar and array attributes by construction.
struct SpmdOpAttributes {
  using Value = std::variant<int64_t, std::vector<int64_t>>;

  absl::flat_hash_map<std::string, Value> values;

  std::optional<int64_t> FindInt(absl::string_view key) const {
    auto it = values.find(key);
    if (it == values.end()) {
      return std::nullopt;
    }
    const int64_t* value = std::get_if<int64_t>(&it->second);
    return value != nullptr ? std::optional<int64_t>(*value) : std::nullopt;
  }

  std::optional<absl::Span<const int64_t>> FindArray(
      absl::string_view key) const {
    auto it = values.find(key);
    if (it == values.end()) {
      return std::nullopt;
    }
    const auto* array = std::get_if<std::vector<int64_t>>(&it->second);
    return array != nullptr ? std::optional<absl::Span<const int64_t>>(*array)
                            : std::nullopt;
  }
};

// Strictly lexes `opaque` as comma-separated `key=int` attributes using
// `HloLexer`, rejecting duplicate keys, `int64_t` overflow, trailing commas,
// and trailing non-EOF tokens.
absl::StatusOr<absl::flat_hash_map<std::string, int64_t>> ParseSpmdOpAttributes(
    absl::string_view opaque);

// Parsed configuration for `_SPMDInternalOp_Wrap` (`bufferize` unset) and
// `_SPMDInternalOp_MultiRotate` (`bufferize` set).
struct SpmdWrapConfig {
  int64_t dimension = 0;
  int64_t left_amount = 0;
  int64_t right_amount = 0;
  std::optional<int64_t> bufferize;
  std::optional<int64_t> input_size;

  int64_t LogicalInputSize(const Shape& input_shape) const {
    return input_size.value_or(input_shape.dimensions(dimension));
  }
};

// Parses and validates the attributes and operand/result shapes of an
// `_SPMDInternalOp_Wrap` custom call.
absl::StatusOr<SpmdWrapConfig> ParseSpmdWrapConfig(const HloInstruction* hlo);

// Parses and validates the attributes and operand/result shapes of an
// `_SPMDInternalOp_MultiRotate` custom call.
absl::StatusOr<SpmdWrapConfig> ParseSpmdMultiRotateConfig(
    const HloInstruction* hlo);

// Parsed configuration for `_SPMDInternalOp_MultiSlice`.
struct SpmdMultiSliceConfig {
  int64_t dimension = 0;
  int64_t amount = 0;
  int64_t bufferize = 0;
  std::vector<int64_t> start_indices;
  std::vector<int64_t> limit_indices;
  std::vector<int64_t> strides;
};

// Parses and validates the attributes and operand/result shapes of an
// `_SPMDInternalOp_MultiSlice` custom call.
absl::StatusOr<SpmdMultiSliceConfig> ParseSpmdMultiSliceConfig(
    const HloInstruction* hlo);

// Strictly lexes `opaque` as comma-separated `key=int` and `key=[int,...]`
// attributes using `HloLexer`, rejecting duplicate keys, `int64_t` overflow,
// leading or trailing commas, and trailing non-EOF tokens.
absl::StatusOr<SpmdOpAttributes> ParseSpmdOpAttributesWithArrays(
    absl::string_view opaque);
// Functor class for creating sharded block-scaled dots with operands of type
// PartitionedHloMX.
class CreateShardedScaledDotFunctor final
    : public CreateShardedFunctorBase<PartitionedHloMX> {
 public:
  CreateShardedScaledDotFunctor(HloCustomCallInstruction* block_scaled_dot,
                                const DotDimensionNumbers& dimension_numbers)
      : block_scaled_dot_(block_scaled_dot),
        dimension_numbers_(dimension_numbers) {}

  // Implements the creation of sharded block-scaled dots.
  absl::StatusOr<HloInstruction*> CreateSharded(const PartitionedHloMX& ll,
                                                const PartitionedHloMX& rr,
                                                SpmdBuilder* b,
                                                const Window&) const override {
    HloInstruction* l = ll.operand().hlo();
    HloInstruction* r = rr.operand().hlo();
    HloInstruction* l_scale = ll.scale().hlo();
    HloInstruction* r_scale = rr.scale().hlo();
    ABSL_ASSIGN_OR_RETURN(Shape sharded_scaled_dot_shape,
                     ShapeInference::InferDotOpShape(
                         l->shape(), r->shape(), dimension_numbers_,
                         /*preferred_element_type=*/
                         block_scaled_dot_->shape().element_type()));

    HloInstruction* sharded_dot =
        b->AddInstruction(HloInstruction::CreateCustomCall(
            sharded_scaled_dot_shape, {l, r, l_scale, r_scale},
            "__op$block_scaled_dot", ""));
    if (block_scaled_dot_->has_frontend_attribute(sdy::kHasUnreducedAxes)) {
      sharded_dot->add_frontend_attribute(sdy::kHasUnreducedAxes, "true");
    }
    return sharded_dot;
  }

 private:
  HloCustomCallInstruction* block_scaled_dot_;
  const DotDimensionNumbers& dimension_numbers_;
};

}  // namespace spmd
}  // namespace xla

#endif  // XLA_SERVICE_SPMD_CUSTOM_CALL_HANDLER_H_
