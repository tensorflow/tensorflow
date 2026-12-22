/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/compiler/mlir/lite/flatbuffer_import.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "flatbuffers/base.h"  // from @flatbuffers
#include "flatbuffers/verifier.h"  // from @flatbuffers
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Analysis/AssumeBundleQueries.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/LogicalResult.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"  // from @llvm-project
#include "mlir/Dialect/Arith/IR/Arith.h"  // from @llvm-project
#include "mlir/Dialect/Func/Extensions/AllExtensions.h"  // from @llvm-project
#include "mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/Dialect/Quant/IR/Quant.h"  // from @llvm-project
#include "mlir/Dialect/Quant/IR/QuantTypes.h"  // from @llvm-project
#include "mlir/IR/Attributes.h"  // from @llvm-project
#include "mlir/IR/Builders.h"  // from @llvm-project
#include "mlir/IR/BuiltinAttributeInterfaces.h"  // from @llvm-project
#include "mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/IR/BuiltinOps.h"  // from @llvm-project
#include "mlir/IR/BuiltinTypeInterfaces.h"  // from @llvm-project
#include "mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/IR/Diagnostics.h"  // from @llvm-project
#include "mlir/IR/IRMapping.h"  // from @llvm-project
#include "mlir/IR/Location.h"  // from @llvm-project
#include "mlir/IR/MLIRContext.h"  // from @llvm-project
#include "mlir/IR/Matchers.h"  // from @llvm-project
#include "mlir/IR/OpDefinition.h"  // from @llvm-project
#include "mlir/IR/Operation.h"  // from @llvm-project
#include "mlir/IR/OperationSupport.h"  // from @llvm-project
#include "mlir/IR/SymbolTable.h"  // from @llvm-project
#include "mlir/IR/Types.h"  // from @llvm-project
#include "mlir/IR/Value.h"  // from @llvm-project
#include "mlir/Pass/PassManager.h"  // from @llvm-project
#include "mlir/Support/LLVM.h"  // from @llvm-project
#include "mlir/Tools/mlir-translate/Translation.h"  // from @llvm-project
#include "stablehlo/dialect/StablehloOps.h"  // from @stablehlo
#include "stablehlo/dialect/VhloOps.h"  // from @stablehlo
#include "tensorflow/compiler/mlir/lite/allocation.h"
#include "tensorflow/compiler/mlir/lite/core/absl_error_model_builder.h"
#include "tensorflow/compiler/mlir/lite/experimental/remat/metadata_util.h"
#include "tensorflow/compiler/mlir/lite/flatbuffer_operator.h"
#include "tensorflow/compiler/mlir/lite/ir/tfl_ops.h"
#include "tensorflow/compiler/mlir/lite/quantization/common/quantization_lib/quantization_traits.h"
#include "tensorflow/compiler/mlir/lite/quantization/ir/QuantOps.h"
#include "tensorflow/compiler/mlir/lite/schema/mutable/debug_metadata_generated.h"
#include "tensorflow/compiler/mlir/lite/schema/mutable/schema_generated.h"
#include "tensorflow/compiler/mlir/lite/schema/schema_generated.h"
#include "tensorflow/compiler/mlir/lite/schema/schema_utils.h"
#include "tensorflow/compiler/mlir/lite/stablehlo/transforms/stablehlo_passes.h"
#include "tensorflow/compiler/mlir/lite/utils/const_tensor_utils.h"
#include "tensorflow/compiler/mlir/lite/utils/control_edges.h"
#include "tensorflow/compiler/mlir/lite/utils/convert_type.h"
#include "tensorflow/compiler/mlir/lite/utils/metadata_utils.h"
#include "tensorflow/compiler/mlir/lite/utils/shape_and_size_utils.h"
#include "tensorflow/compiler/mlir/tensorflow/ir/tf_attributes.h"
#include "tensorflow/compiler/mlir/tensorflow/ir/tf_dialect.h"
#include "tensorflow/compiler/mlir/tensorflow/ir/tf_saved_model.h"
#include "tensorflow/compiler/mlir/tensorflow/ir/tf_types.h"
#include "tensorflow/compiler/mlir/tensorflow/utils/convert_tensor.h"
#include "tensorflow/compiler/mlir/tensorflow/utils/dynamic_shape_utils.h"
#include "tensorflow/compiler/mlir/tensorflow/utils/mangling_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "tensorflow/core/framework/tensor.pb.h"
#include "tensorflow/core/framework/tensor_shape.pb.h"
#include "tensorflow/core/framework/types.pb.h"

using absl::Status;
using absl::StatusOr;
using llvm::ArrayRef;
using mlir::Builder;
using mlir::DenseElementsAttr;
using mlir::Location;
using mlir::MLIRContext;
using mlir::OpBuilder;
using mlir::Operation;
using mlir::OperationState;
using mlir::OwningOpRef;
using mlir::RankedTensorType;
using mlir::Value;
using mlir::func::FuncOp;
using tflite::OperatorT;
using tflite::TensorT;

namespace tfl = mlir::TFL;

namespace {

constexpr char kScatterRegionFuncName[] = "update_computation_func_name";

using ::mlir::tf_saved_model::kTfSavedModelExportedNamesAttr;
using ::mlir::tf_saved_model::kTfSavedModelIndexPathAttr;

// Offsets 0 (unset) and 1 (exporter sentinel) denote inline data; any uint64_t
// offset > 1 references an external slice in the model allocation. Checking in
// uint64_t avoids signed narrowing of values >= 2^63.
bool HasExternalBufferOffset(uint64_t offset) { return offset > 1; }

template <typename IndexT, typename ContainerT>
bool IsValidIndex(IndexT index, const ContainerT& container) {
  if constexpr (std::is_signed_v<IndexT>) {
    if (index < 0) return false;
  }
  return static_cast<uint64_t>(index) < static_cast<uint64_t>(container.size());
}

// Returns the static element count of `type`, or std::nullopt if `type` is
// dynamically shaped or its element count overflows int64_t.
std::optional<int64_t> GetStaticElementCount(mlir::ShapedType type) {
  if (!type.hasStaticShape()) return std::nullopt;
  return type.tryGetNumElements();
}

// Returns a validated slice [offset, offset + size) within the model's
// underlying allocation.
StatusOr<llvm::ArrayRef<uint8_t>> GetExternalBufferSlice(
    const std::unique_ptr<tfl::FlatBufferModelAbslError>& model_ptr,
    uint64_t offset, uint64_t size) {
  if (model_ptr == nullptr || model_ptr->allocation() == nullptr ||
      model_ptr->allocation()->base() == nullptr) {
    return absl::InvalidArgumentError(
        "Missing model allocation for external buffer.");
  }
  const uint64_t total_bytes =
      static_cast<uint64_t>(model_ptr->allocation()->bytes());
  if (offset > total_bytes || size > total_bytes - offset ||
      size > std::numeric_limits<size_t>::max()) {
    return absl::InvalidArgumentError(
        absl::StrCat("External buffer offset ", offset, " and size ", size,
                     " exceed allocation size ", total_bytes));
  }
  if (size == 0) {
    return llvm::ArrayRef<uint8_t>();
  }
  const uint8_t* file_begin_ptr =
      reinterpret_cast<const uint8_t*>(model_ptr->allocation()->base());
  return llvm::ArrayRef<uint8_t>(file_begin_ptr + offset,
                                 static_cast<size_t>(size));
}

// Returns the byte slice for `buffers[buffer_index]`, validating both the
// buffer table index and any external offset/size range.
StatusOr<llvm::ArrayRef<uint8_t>> GetBufferSlice(
    const std::vector<std::unique_ptr<tflite::BufferT>>& buffers,
    uint32_t buffer_index,
    const std::unique_ptr<tfl::FlatBufferModelAbslError>& model_ptr) {
  if (!IsValidIndex(buffer_index, buffers) ||
      buffers[buffer_index] == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid buffer index: ", buffer_index));
  }
  const tflite::BufferT& buffer = *buffers[buffer_index];
  if (HasExternalBufferOffset(buffer.offset)) {
    return GetExternalBufferSlice(model_ptr, buffer.offset, buffer.size);
  }
  return llvm::ArrayRef<uint8_t>(buffer.data);
}

// Validates the TFLite dynamic string tensor buffer layout:
//   [0..3]: int32 num_strings (>= 0)
//   [4..(num_strings+2)*4 - 1]: (num_strings + 1) non-decreasing int32 offsets
//                               within [0, buffer.size()]
Status ValidateStringTensorBuffer(llvm::ArrayRef<uint8_t> buffer) {
  if (buffer.size() < sizeof(int32_t)) {
    return absl::InvalidArgumentError(
        "String tensor buffer is smaller than header size.");
  }
  int32_t num_strings = 0;
  std::memcpy(&num_strings, buffer.data(), sizeof(int32_t));
  if (num_strings < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Negative string count in tensor buffer: ", num_strings));
  }
  if (num_strings == 0) {
    return absl::OkStatus();
  }
  const uint64_t header_bytes =
      (static_cast<uint64_t>(num_strings) + 2) * sizeof(int32_t);
  if (header_bytes > buffer.size()) {
    return absl::InvalidArgumentError(
        "String tensor buffer header exceeds buffer size.");
  }
  int32_t prev_offset = 0;
  for (uint64_t i = 0; i <= static_cast<uint64_t>(num_strings); ++i) {
    int32_t cur_offset = 0;
    std::memcpy(&cur_offset,
                buffer.data() + static_cast<size_t>(i + 1) * sizeof(int32_t),
                sizeof(int32_t));
    if (cur_offset < 0 || static_cast<uint64_t>(cur_offset) > buffer.size() ||
        (i > 0 && cur_offset < prev_offset)) {
      return absl::InvalidArgumentError(
          "Invalid string offset in tensor buffer.");
    }
    prev_offset = cur_offset;
  }
  return absl::OkStatus();
}

struct DebugMetadata {
  // Debug metadata locations.
  std::vector<mlir::Location> debug_metadata_locations;

  // Maps from operator (subgraph_debug_metadata_idx,
  // operator_debug_metadata_idx) to its top-level location index in
  // `debug_metadata_locations`, which is:
  // <<subgraph_debug_metadata_idx, operator_debug_metadata_idx>, location_idx>.
  absl::flat_hash_map<int, absl::flat_hash_map<int, int>> operator_location_map;
};

// Recovers the original operation names from a semicolon-separated string of
// tensor names that were mangled during graph export.
//
// In multi-output operations (e.g., a fused layer or a multi-head attention),
// exporters often append result indices to the base name (e.g., "Layer2"
// becoming "Layer2", "Layer21", "Layer22"). This function groups these
// variations by their common root and selects the shortest variant (the
// presumed original) while maintaining the original sequence of operations.
std::string RecoverOriginalNameFromMangledTensorName(
    absl::string_view mangled_name) {
  struct OpMetadata {
    std::string shortest_name;
    size_t first_seen_index;
  };

  std::vector<absl::string_view> parts = absl::StrSplit(mangled_name, ';');
  absl::flat_hash_map<std::string, OpMetadata> groups;
  std::vector<std::string> order_preserved_roots;

  for (absl::string_view original : parts) {
    if (original.empty()) {
      order_preserved_roots.push_back("");
      continue;
    }

    // Identify the 'root' by stripping trailing digits and common delimiters.
    // This allows "Layer2" and "Layer21" to be recognized as the same
    // operation.
    absl::string_view stem = original;
    while (!stem.empty() && std::isdigit(stem.back())) {
      stem.remove_suffix(1);
    }
    if (!stem.empty() && (stem.back() == '.' || stem.back() == '_')) {
      stem.remove_suffix(1);
    }

    std::string root(stem);
    auto it = groups.find(root);
    if (it == groups.end()) {
      groups[root] = {std::string(original), order_preserved_roots.size()};
      order_preserved_roots.push_back(root);
    } else {
      // Keep the shortest version found in the group as the canonical name.
      if (original.size() < it->second.shortest_name.size()) {
        it->second.shortest_name = std::string(original);
      }
    }
  }

  std::vector<std::string> results;
  results.reserve(order_preserved_roots.size());
  for (const auto& root : order_preserved_roots) {
    results.push_back(groups[root].shortest_name);
  }

  return absl::StrJoin(results, ";");
}

// Create the MLIR NamedLoc location corresponding to a given tensor
Location TensorLoc(const TensorT& tensor, Builder builder, Location base) {
  if (tensor.name.empty()) {
    return base;
  }
  std::string name = RecoverOriginalNameFromMangledTensorName(tensor.name);
  return mlir::NameLoc::get(builder.getStringAttr(name), base);
}

// Build and return the MLIR location.
StatusOr<mlir::Location> BuildLocation(
    Builder builder, const debug_metadata::Location& location,
    const std::vector<mlir::Location>& debug_metadata_locations,
    const absl::flat_hash_map<unsigned int, unsigned int>&
        attribute_location_idx_map) {
  switch (location.location_type()) {
    // FileLineColLoc.
    case debug_metadata::LocationType_FileLineColLoc: {
      auto file_line_col_loc =
          static_cast<const debug_metadata::FileLineColLoc*>(
              location.location());
      if (file_line_col_loc == nullptr ||
          file_line_col_loc->filename() == nullptr) {
        return absl::InternalError(
            "Invalid/corrupt DebugMetadata, missing FileLineColLoc filename");
      }
      return mlir::FileLineColLoc::get(
          builder.getContext(),
          builder.getStringAttr(file_line_col_loc->filename()->string_view()),
          file_line_col_loc->line(), file_line_col_loc->column());
    }
    // CallSiteLoc.
    case debug_metadata::LocationType_CallSiteLoc: {
      auto callsite_loc =
          static_cast<const debug_metadata::CallSiteLoc*>(location.location());
      if (callsite_loc == nullptr ||
          !attribute_location_idx_map.contains(callsite_loc->callee_index()) ||
          !attribute_location_idx_map.contains(callsite_loc->caller_index())) {
        return absl::InternalError(
            "Invalid/corrupt DebugMetadata, expected invariant broken (callee "
            "or caller index of a CallSiteLoc is not valid)");
      }
      return mlir::CallSiteLoc::get(
          debug_metadata_locations[attribute_location_idx_map.at(
              callsite_loc->callee_index())],
          debug_metadata_locations[attribute_location_idx_map.at(
              callsite_loc->caller_index())]);
    }
    // NameLoc.
    case debug_metadata::LocationType_NameLoc: {
      auto name_loc =
          static_cast<const debug_metadata::NameLoc*>(location.location());
      if (name_loc == nullptr || name_loc->name() == nullptr ||
          !attribute_location_idx_map.contains(name_loc->child_index())) {
        return absl::InternalError(
            "Invalid/corrupt DebugMetadata, expected invariant broken (child "
            "index or name of a NameLoc is not valid)");
      }
      return mlir::NameLoc::get(
          builder.getStringAttr(name_loc->name()->string_view()),
          debug_metadata_locations[attribute_location_idx_map.at(
              name_loc->child_index())]);
    }
    // FusedLoc.
    case debug_metadata::LocationType_FusedLoc: {
      auto fused_loc =
          static_cast<const debug_metadata::FusedLoc*>(location.location());
      if (fused_loc == nullptr) {
        return absl::InternalError(
            "Invalid/corrupt DebugMetadata, missing FusedLoc payload");
      }
      auto fused_location_indexes = fused_loc->location_indexes();
      std::vector<mlir::Location> fused_locations;
      if (fused_location_indexes != nullptr) {
        fused_locations.reserve(fused_location_indexes->size());
        for (flatbuffers::uoffset_t fused_loc_idx = 0;
             fused_loc_idx < fused_location_indexes->size(); ++fused_loc_idx) {
          if (!attribute_location_idx_map.contains(
                  fused_location_indexes->Get(fused_loc_idx))) {
            return absl::InternalError(
                "Invalid/corrupt DebugMetadata, expected invariant broken "
                "(location index of a FusedLoc is not valid)");
          }
          fused_locations.push_back(
              debug_metadata_locations[attribute_location_idx_map.at(
                  fused_location_indexes->Get(fused_loc_idx))]);
        }
      }
      return mlir::FusedLoc::get(
          fused_locations, mlir::StringAttr::get(builder.getContext(), ""),
          builder.getContext());
    }
    default: {
      return mlir::UnknownLoc::get(builder.getContext());
    }
  }
}

// Parses all locations in ConversionDebugMetadata, build the mlir::location
// counterparts, and put them inside debug_metadata_. Additionally, maintain a
// map that maps the top location index of each operator.
Status ParseAndBuildLocation(
    Builder builder,
    const debug_metadata::ConversionDebugMetadata* conversion_debug_metadata,
    DebugMetadata& debug_metadata_var) {
  if (conversion_debug_metadata == nullptr) {
    return absl::InternalError(
        "Invalid/corrupt DebugMetadata, missing ConversionDebugMetadata");
  }
  auto attribute_types = conversion_debug_metadata->attributes_type();
  auto attributes = conversion_debug_metadata->attributes();
  if ((attribute_types == nullptr) != (attributes == nullptr) ||
      (attribute_types != nullptr &&
       attribute_types->size() != attributes->size())) {
    return absl::InternalError(
        "Invalid/corrupt DebugMetadata, mismatched attributes vectors");
  }

  auto& debug_metadata_locations = debug_metadata_var.debug_metadata_locations;
  // Map index in the attribute_vector to the index in the data structure we
  // are building: DebugMetadata::debug_metadata_locations.
  absl::flat_hash_map<unsigned int, unsigned int> attribute_location_idx_map;

  if (attribute_types != nullptr) {
    debug_metadata_locations.reserve(attribute_types->size());
    for (flatbuffers::uoffset_t i = 0; i < attribute_types->size(); ++i) {
      if (attribute_types->Get(i) == debug_metadata::Attribute_Location) {
        auto location =
            static_cast<const debug_metadata::Location*>(attributes->Get(i));
        if (location == nullptr) {
          return absl::InternalError(
              "Invalid/corrupt DebugMetadata, null Location attribute");
        }
        TF_ASSIGN_OR_RETURN(
            auto mlir_location,
            BuildLocation(builder, *location, debug_metadata_locations,
                          attribute_location_idx_map));
        debug_metadata_locations.push_back(mlir_location);

        // Create index mapping.
        attribute_location_idx_map[i] = debug_metadata_locations.size() - 1;
      }
    }
  }

  // Collect the top location idx of each operator.
  auto subgraphs_debug_metadata =
      conversion_debug_metadata->subgraphs_debug_metadata();
  if (subgraphs_debug_metadata == nullptr) {
    return absl::OkStatus();
  }
  for (flatbuffers::uoffset_t subgraph_idx = 0;
       subgraph_idx < subgraphs_debug_metadata->size(); ++subgraph_idx) {
    const auto* subgraph_debug_metadata =
        subgraphs_debug_metadata->Get(subgraph_idx);
    if (subgraph_debug_metadata == nullptr) continue;
    auto operators_debug_metadata =
        subgraph_debug_metadata->operators_debug_metadata();
    if (operators_debug_metadata == nullptr) continue;
    for (flatbuffers::uoffset_t operator_idx = 0;
         operator_idx < operators_debug_metadata->size(); ++operator_idx) {
      const auto* operator_debug_metadata =
          operators_debug_metadata->Get(operator_idx);
      if (operator_debug_metadata == nullptr) continue;
      auto attribute_metadata_indexes =
          operator_debug_metadata->attribute_metadata_indexes();
      if (attribute_metadata_indexes == nullptr) continue;
      // Find the location attribute of the operator. Note that there should
      // be at most one idx pointing to location attribute for each operator.
      std::vector<unsigned int> location_attribute_idxs;
      for (flatbuffers::uoffset_t i = 0; i < attribute_metadata_indexes->size();
           ++i) {
        auto attribute_idx = attribute_metadata_indexes->Get(i);
        if (attribute_types == nullptr ||
            attribute_idx >= attribute_types->size()) {
          return absl::InternalError(
              "Invalid/corrupt DebugMetadata, expected invariant broken "
              "(attribute index of an operator is out of range)");
        }
        if (attribute_types->Get(attribute_idx) ==
            debug_metadata::Attribute_Location) {
          location_attribute_idxs.push_back(attribute_idx);
        }
      }
      if (location_attribute_idxs.size() > 1) {
        return absl::InternalError(
            "Invalid/corrupt DebugMetadata, expected invariant broken (more "
            "than one location attribute for an operator)");
      }
      if (location_attribute_idxs.empty()) {
        continue;
      }

      if (!attribute_location_idx_map.contains(location_attribute_idxs[0])) {
        return absl::InternalError(
            "Invalid/corrupt DebugMetadata, expected invariant broken "
            "(location attribute index of an operator is not valid)");
      }
      debug_metadata_var.operator_location_map[subgraph_idx][operator_idx] =
          attribute_location_idx_map[location_attribute_idxs[0]];
    }
  }

  return absl::OkStatus();
}

// Parse the DebugMetadata flatbuffer and store debug metadata in struct
// `debug_metadata`.
Status ParseDebugMetadata(Builder builder, const char* data, size_t size,
                          DebugMetadata& debug_metadata_var) {
  if (data == nullptr || size == 0 || size >= FLATBUFFERS_MAX_BUFFER_SIZE) {
    return absl::InvalidArgumentError(
        "Invalid/corrupt DebugMetadata: empty or oversized buffer");
  }
  flatbuffers::Verifier verifier(reinterpret_cast<const uint8_t*>(data), size);
  if (!debug_metadata::VerifyDebugMetadataBuffer(verifier)) {
    return absl::InvalidArgumentError(
        "Invalid/corrupt DebugMetadata FlatBuffer");
  }

  auto debug_metadata_fb = debug_metadata::GetDebugMetadata(data);
  if (debug_metadata_fb == nullptr) {
    return absl::InvalidArgumentError(
        "Invalid/corrupt DebugMetadata FlatBuffer");
  }

  auto types = debug_metadata_fb->debug_metadata_type();
  auto entries = debug_metadata_fb->debug_metadata();
  if (types == nullptr && entries == nullptr) {
    return absl::OkStatus();
  }
  if (types == nullptr || entries == nullptr ||
      types->size() != entries->size()) {
    return absl::InternalError(
        "Invalid/corrupt DebugMetadata, expected invariant broken (size of "
        "debug_metadata_type and debug_metadata not equal)");
  }

  for (flatbuffers::uoffset_t i = 0; i < types->size(); ++i) {
    if (types->Get(i) ==
        debug_metadata::DebugMetadataType_ConversionDebugMetadata) {
      auto conversion_debug_metadata =
          static_cast<const debug_metadata::ConversionDebugMetadata*>(
              entries->Get(i));
      TF_RETURN_IF_ERROR(ParseAndBuildLocation(
          builder, conversion_debug_metadata, debug_metadata_var));
    } else {
      LOG(WARNING) << "Unsupported DebugMetadataType: " << types->Get(i);
    }
  }

  return absl::OkStatus();
}

std::string GetTfliteOpNameForLoc(const tflite::OperatorCodeT& op_code) {
  auto builtin_code = tflite::GetBuiltinCode(&op_code);
  if (builtin_code == tflite::BuiltinOperator_CUSTOM) {
    if (!op_code.custom_code.empty()) return op_code.custom_code;
    return "CUSTOM";
  }
  return tflite::EnumNameBuiltinOperator(builtin_code);
}

Location AttachTfliteOpLoc(Builder builder, int subgraph_index, int op_index,
                           const tflite::OperatorCodeT& op_code,
                           Location child_loc) {
  std::string op_name = GetTfliteOpNameForLoc(op_code);
  std::string loc_name = absl::StrCat("tflite.subgraph=", subgraph_index,
                                      ".op=", op_index, ":", op_name);
  // Attach as FusedLoc metadata so name extractors (e.g. GetNameFromLoc used
  // by the exporter to derive tensor names) keep resolving names from the
  // original child location.
  return mlir::FusedLoc::get(child_loc.getContext(), {child_loc},
                             builder.getStringAttr(loc_name));
}

Location AttachTfliteTensorLoc(Builder builder, int subgraph_index,
                               int tensor_index, Location child_loc) {
  std::string loc_name = absl::StrCat("tflite.subgraph=", subgraph_index,
                                      ".tensor=", tensor_index, ":CONST");
  return mlir::FusedLoc::get(child_loc.getContext(), {child_loc},
                             builder.getStringAttr(loc_name));
}

Location MaybeAttachFusedActivationLoc(Location loc, Builder builder,
                                       int subgraph_index, int op_index,
                                       const tflite::OperatorCodeT& op_code,
                                       Location child_loc, Operation* mlir_op) {
  auto fused_attr =
      mlir_op->getAttrOfType<mlir::StringAttr>("fused_activation_function");
  if (!fused_attr) return loc;

  llvm::StringRef fused = fused_attr.getValue();
  if (fused.empty() || fused == "NONE") return loc;

  std::string op_name = GetTfliteOpNameForLoc(op_code);
  std::string fused_name = fused.str();
  std::string loc_name =
      absl::StrCat("tflite.subgraph=", subgraph_index, ".op=", op_index, ":",
                   op_name, "_fused_", fused_name);
  return mlir::FusedLoc::get(child_loc.getContext(), {child_loc},
                             builder.getStringAttr(loc_name));
}

// Return MLIR location if it exists in the debug metadata. Otherwise, create a
// MLIR location by fusing its output tensor names.
Location OpLoc(const OperatorT& op, Builder builder,
               DebugMetadata& debug_metadata, const tflite::SubGraphT& subgraph,
               Location base) {
  const int subgraph_debug_metadata_idx = subgraph.debug_metadata_index;

  // Check if we have specific debug metadata for this op.
  if (debug_metadata.operator_location_map.contains(
          subgraph_debug_metadata_idx) &&
      debug_metadata.operator_location_map.at(subgraph_debug_metadata_idx)
          .contains(op.debug_metadata_index)) {
    // SCENARIO 1: Debug metadata exists.
    // Create the marked wrapper to ensure roundtrip consistency.
    int location_idx =
        debug_metadata.operator_location_map[subgraph_debug_metadata_idx]
                                            [op.debug_metadata_index];
    Location child_loc =
        IsValidIndex(location_idx, debug_metadata.debug_metadata_locations)
            ? debug_metadata.debug_metadata_locations[location_idx]
            : base;

    llvm::SmallVector<Location, 4> locations;
    if (!op.outputs.empty()) {
      locations.reserve(op.outputs.size());
      for (auto tensor_index : op.outputs) {
        if (IsValidIndex(tensor_index, subgraph.tensors)) {
          locations.push_back(
              TensorLoc(*subgraph.tensors[tensor_index], builder, child_loc));
        }
      }
    }
    if (locations.empty()) {
      // For ops with no outputs, we can't create a TensorLoc.
      // We'll just wrap the original location directly to carry the marker.
      mlir::Attribute marker =
          builder.getStringAttr(mlir::TFL::kImporterWrapper);
      return mlir::FusedLoc::get(builder.getContext(), child_loc, marker);
    }

    mlir::Attribute marker = builder.getStringAttr(mlir::TFL::kImporterWrapper);
    return mlir::FusedLoc::get(builder.getContext(), locations, marker);

  } else {
    // SCENARIO 2: No debug metadata for this op.
    // This is the "clean import" path. Create the simple location structure
    // without any special wrappers or markers.
    if (op.outputs.empty()) return base;

    llvm::SmallVector<Location, 4> locations;
    locations.reserve(op.outputs.size());
    for (auto tensor_index : op.outputs) {
      if (IsValidIndex(tensor_index, subgraph.tensors)) {
        locations.push_back(
            TensorLoc(*subgraph.tensors[tensor_index], builder, base));
      }
    }
    if (locations.empty()) return base;
    return mlir::FusedLoc::get(builder.getContext(), locations);
  }
}

// Extract the min max information in the tensor and create the quant stats op.
// If the input `tensor` has scale/zero_point, `res` should have quantized type,
// thus none stats op is required and nullptr is returned. If the min max
// information is invalid, nullptr is returned.
mlir::Operation* ConvertMinMaxToStatsOp(const TensorT& tensor, OpBuilder b,
                                        Value res) {
  // If the `tensor` has scale/zero_point, it must have been quantized, then the
  // min/max stats is just for comments, so ignore it.
  if (!tensor.quantization || tfl::IsQuantized(tensor)) return nullptr;
  // If the result isn't float and unquantizable, the min/max is ignored.
  auto shaped_type = llvm::dyn_cast<mlir::ShapedType>(res.getType());
  if (!shaped_type ||
      !llvm::isa<mlir::FloatType>(shaped_type.getElementType())) {
    return nullptr;
  }
  auto mins = tensor.quantization->min;
  auto maxs = tensor.quantization->max;
  if (mins.size() != maxs.size() || mins.empty()) return nullptr;

  llvm::SmallVector<llvm::APFloat, 4> min_maxs;
  min_maxs.reserve(mins.size() * 2);
  for (int i = 0, end = mins.size(); i < end; ++i) {
    llvm::APFloat min(mins[i]);
    llvm::APFloat max(maxs[i]);
    min_maxs.push_back(min);
    min_maxs.push_back(max);
  }
  // The layer stats contain only the first min/max pairs.
  mlir::ElementsAttr layer_stats = mlir::DenseFPElementsAttr::get(
      tensorflow::GetTypeFromTFTensorShape({2}, b.getF32Type()),
      {min_maxs[0], min_maxs[1]});
  mlir::ElementsAttr axis_stats;
  mlir::IntegerAttr axis;
  if (mins.size() > 1) {
    llvm::SmallVector<int64_t, 4> axis_stats_shape{
        static_cast<int64_t>(mins.size()), 2};
    axis_stats = mlir::DenseFPElementsAttr::get(
        tensorflow::GetTypeFromTFTensorShape(axis_stats_shape, b.getF32Type()),
        min_maxs);
    // TODO(fengliuai): this quantization dimension isn't correct.
    axis = b.getI64IntegerAttr(tensor.quantization->quantized_dimension);
  }
  return mlir::quantfork::StatisticsOp::create(b, b.getUnknownLoc(), res,
                                               layer_stats, axis_stats, axis);
}

// Returns true if this is a basic LSTM op.
bool IsBasicLSTMOp(tflite::BuiltinOptionsUnion op_union) {
  if (const auto* op = op_union.AsLSTMOptions()) {
    return op->kernel_type == tflite::LSTMKernelType_BASIC;
  } else {
    return false;
  }
}

// Gets the MLIR op name with the dialect name for the flatbuffer operator.
std::string GetMlirOpName(const tflite::OperatorT& op,
                          const tflite::OperatorCodeT& op_code) {
  if (IsBasicLSTMOp(op.builtin_options)) {
    return std::string("tfl.basic_lstm");
  }
  return mlir::GetMlirOpNameFromOpCode(op_code);
}

// Returns the type of `tensor`, resolving blockwise quantization parameters
// from `subgraph_tensors` when present.
StatusOr<mlir::TensorType> GetTensorTypeInSubgraph(
    const tflite::TensorT& tensor, Builder builder, bool is_constant,
    const std::vector<std::unique_ptr<tflite::TensorT>>& subgraph_tensors,
    tfl::TensorBufferResolver get_tensor_buffer) {
  if (!tfl::HasBlockwiseQuantization(tensor)) {
    return tfl::GetTensorType(tensor, builder, is_constant);
  }
  TF_ASSIGN_OR_RETURN(mlir::TensorType type,
                      tfl::GetTensorType(tensor, builder, is_constant,
                                         /*is_intermediate=*/false,
                                         /*get_storage=*/true));
  auto ranked_type = mlir::dyn_cast<mlir::RankedTensorType>(type);
  if (!ranked_type) {
    return absl::InvalidArgumentError(
        "Blockwise quantized tensor must be ranked.");
  }
  TF_ASSIGN_OR_RETURN(
      mlir::Type element_type,
      tfl::GetBlockwiseQuantizedType(tensor, ranked_type.getShape(), builder,
                                     ranked_type.getElementType(),
                                     subgraph_tensors, get_tensor_buffer));
  return ranked_type.clone(element_type);
}

StatusOr<Operation*> BuildExternalConstOpWithBufferIndex(
    const tflite::TensorT& tensor, int32_t buffer_index, OpBuilder builder,
    Location loc,
    const std::vector<std::unique_ptr<tflite::TensorT>>& subgraph_tensors,
    tfl::TensorBufferResolver get_tensor_buffer) {
  TF_ASSIGN_OR_RETURN(
      mlir::TensorType type,
      GetTensorTypeInSubgraph(tensor, builder, /*is_constant=*/true,
                              subgraph_tensors, get_tensor_buffer));
  auto shaped_type = llvm::dyn_cast<mlir::RankedTensorType>(type);
  if (!shaped_type) {
    return absl::InternalError("Constant doesn't have a shape");
  }
  auto op = tfl::ExternalConstOp::create(
      builder, loc, shaped_type,
      /*buffer_index=*/builder.getI32IntegerAttr(buffer_index),
      /*external_buffer=*/nullptr);
  return op.getOperation();
}

StatusOr<Operation*> BuildExternalConstOpWithExternalBuffer(
    const tflite::ModelT& model, const tflite::TensorT& tensor,
    OpBuilder builder, Location loc,
    const std::vector<std::unique_ptr<tflite::TensorT>>& subgraph_tensors,
    tfl::TensorBufferResolver get_tensor_buffer) {
  TF_ASSIGN_OR_RETURN(
      mlir::TensorType type,
      GetTensorTypeInSubgraph(tensor, builder, /*is_constant=*/true,
                              subgraph_tensors, get_tensor_buffer));
  auto shaped_type = llvm::dyn_cast<mlir::RankedTensorType>(type);
  if (!shaped_type) {
    return absl::InternalError("Constant doesn't have a shape");
  }

  tflite::ExternalBufferT* external_buffer = nullptr;
  for (const auto& extbuf : model.external_buffers) {
    if (extbuf != nullptr && extbuf->id == tensor.external_buffer) {
      external_buffer = extbuf.get();
      break;
    }
  }
  if (external_buffer == nullptr) {
    return absl::InternalError("External buffer not found");
  }
  if (!IsValidIndex(external_buffer->group, model.external_buffer_groups)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid external buffer group index: ", external_buffer->group));
  }

  std::string group_name =
      model.external_buffer_groups[external_buffer->group]->name;
  auto op = tfl::ExternalConstOp::create(
      builder, loc, shaped_type, /*buffer_index=*/nullptr,
      /*external_buffer=*/
      tfl::ExternalBufferAttr::get(
          builder.getContext(),
          /*group_name=*/builder.getStringAttr(group_name),
          /*offset=*/external_buffer->offset,
          /*length=*/external_buffer->length,
          /*packing=*/builder.getStringAttr(external_buffer->packing)));
  return op.getOperation();
}

// TODO(b/172664358): Creates a new op instead of reusing constant op.
// Creates a constant op with "tfl.is_variable" attribute to represent stateful
// variable. The function static variable `stateful_variable_idx` is used as a
// unique value for each constant to avoid CSEed. `tensor` is the data structure
// of flatbuffer. `shaped_type` is the ShapedType for the const op.
StatusOr<Operation*> BuildVariableOp(const tflite::TensorT& tensor,
                                     OpBuilder builder, Location loc) {
  TF_ASSIGN_OR_RETURN(mlir::TensorType type,
                      tfl::GetTensorType(tensor, builder,
                                         /*is_constant=*/true));
  auto shaped_type = llvm::dyn_cast<mlir::RankedTensorType>(type);
  if (!shaped_type) {
    return absl::InternalError("Constant doesn't have a shape");
  }
  if (!GetStaticElementCount(shaped_type).has_value()) {
    return absl::InvalidArgumentError(
        "Variable constant must have a valid static shape.");
  }
  mlir::Type elem_type = shaped_type.getElementType();
  if (!elem_type.isSignlessInteger() &&
      !llvm::isa<mlir::FloatType>(elem_type) &&
      !llvm::isa<mlir::quant::QuantizedType>(elem_type)) {
    return absl::InvalidArgumentError(
        "Unsupported variable constant element type.");
  }

  static int stateful_variable_idx = 0;
  mlir::ElementsAttr value =
      tfl::GetSplat(shaped_type, stateful_variable_idx++, builder);
  if (tfl::IsQuantized(tensor)) {
    auto op = tfl::QConstOp::create(builder, loc,
                                    mlir::TypeAttr::get(shaped_type), value);
    return op.getOperation();
  }
  auto op = tfl::ConstOp::create(builder, loc, value);
  op->setAttr("tfl.is_variable", builder.getUnitAttr());
  if (tensor.quantization && !tensor.quantization->min.empty()) {
    if (auto stats_op =
            ConvertMinMaxToStatsOp(tensor, builder, op.getResult())) {
      return stats_op;
    }
  }
  return op.getOperation();
}

static StatusOr<std::vector<int32_t>> ConvertSparseIndexVector(
    const tflite::SparseIndexVectorUnion& sparse_index_vector) {
  if (sparse_index_vector.type == tflite::SparseIndexVector_Int32Vector) {
    const auto* vec = sparse_index_vector.AsInt32Vector();
    if (vec == nullptr) {
      return absl::InvalidArgumentError("Null Int32Vector in sparse index.");
    }
    return vec->values;
  } else if (sparse_index_vector.type ==
             tflite::SparseIndexVector_Uint16Vector) {
    const auto* vec = sparse_index_vector.AsUint16Vector();
    if (vec == nullptr) {
      return absl::InvalidArgumentError("Null Uint16Vector in sparse index.");
    }
    const auto& inputs = vec->values;
    std::vector<int32_t> outputs(inputs.size());
    absl::c_transform(inputs, outputs.begin(),
                      [](auto x) { return static_cast<int32_t>(x); });
    return outputs;
  } else if (sparse_index_vector.type ==
             tflite::SparseIndexVector_Uint8Vector) {
    const auto* vec = sparse_index_vector.AsUint8Vector();
    if (vec == nullptr) {
      return absl::InvalidArgumentError("Null Uint8Vector in sparse index.");
    }
    const auto& inputs = vec->values;
    std::vector<int32_t> outputs(inputs.size());
    absl::c_transform(inputs, outputs.begin(),
                      [](auto x) { return static_cast<int32_t>(x); });
    return outputs;
  } else {
    return absl::UnimplementedError("Unsupported SparseIndexVector type");
  }
}

static StatusOr<Operation*> BuildSparseConstOp(const tflite::TensorT& tensor,
                                               llvm::ArrayRef<uint8_t> buffer,
                                               OpBuilder& builder,
                                               Location loc) {
  TF_ASSIGN_OR_RETURN(mlir::TensorType type,
                      tfl::GetTensorType(tensor, builder,
                                         /*is_constant=*/true));
  auto shaped_type = llvm::dyn_cast<mlir::RankedTensorType>(type);
  if (!shaped_type) {
    return absl::InternalError("Constant doesn't have a shape");
  }

  TF_ASSIGN_OR_RETURN(type, tfl::GetTensorType(tensor, builder,
                                               /*is_constant=*/true,
                                               /*is_intermediate=*/false,
                                               /*get_storage=*/true));
  auto value_type = mlir::dyn_cast<mlir::RankedTensorType>(type);
  if (!value_type) {
    return absl::InternalError("Constant doesn't have a shape");
  }
  if (!GetStaticElementCount(shaped_type).has_value() ||
      !GetStaticElementCount(value_type).has_value()) {
    return absl::InvalidArgumentError(
        "Sparse constant must have a static shape.");
  }
  if (!value_type.getElementType().isIntOrFloat() ||
      value_type.getElementType().getIntOrFloatBitWidth() < CHAR_BIT) {
    return absl::InvalidArgumentError(
        "Unsupported sparse constant storage element type");
  }
  if (!tfl::IsQuantized(tensor) &&
      (!shaped_type.getElementType().isIntOrFloat() ||
       shaped_type.getElementTypeBitWidth() < CHAR_BIT)) {
    return absl::InvalidArgumentError(
        "Unsupported sparse constant element type");
  }

  tensorflow::TensorProto repr = tfl::ConvertTfliteConstTensor(tensor, buffer);
  repr.clear_tensor_shape();
  if (tfl::IsQuantized(tensor)) {
    repr.mutable_tensor_shape()->add_dim()->set_size(buffer.size());
    repr.set_dtype(tensorflow::DT_INT8);
  } else {
    repr.mutable_tensor_shape()->add_dim()->set_size(
        buffer.size() / (shaped_type.getElementTypeBitWidth() / CHAR_BIT));
  }
  TF_ASSIGN_OR_RETURN(mlir::ElementsAttr compressed_data,
                      tensorflow::ConvertTensorProto(repr, &builder));

  const int dim_metadata_size = tensor.sparsity->dim_metadata.size();
  std::vector<mlir::TFL::DimensionMetadataAttr> dim_metadata(dim_metadata_size);
  for (int i = 0; i < dim_metadata_size; i++) {
    if (tensor.sparsity->dim_metadata[i] == nullptr) {
      return absl::InvalidArgumentError("Null sparsity dimension metadata.");
    }
    if (tensor.sparsity->dim_metadata[i]->format ==
        tflite::DimensionType_DENSE) {
      dim_metadata[i] = tfl::DimensionMetadataAttr::get(
          builder.getContext(),
          mlir::TFL::DimensionTypeAttr::get(builder.getContext(),
                                            tfl::DimensionType::DENSE),
          tensor.sparsity->dim_metadata[i]->dense_size, {}, {});
    } else if (tensor.sparsity->dim_metadata[i]->format ==
               tflite::DimensionType_SPARSE_CSR) {
      TF_ASSIGN_OR_RETURN(
          auto segments, ConvertSparseIndexVector(
                             tensor.sparsity->dim_metadata[i]->array_segments));
      TF_ASSIGN_OR_RETURN(auto indices,
                          ConvertSparseIndexVector(
                              tensor.sparsity->dim_metadata[i]->array_indices));
      dim_metadata[i] = tfl::DimensionMetadataAttr::get(
          builder.getContext(),
          mlir::TFL::DimensionTypeAttr::get(builder.getContext(),
                                            tfl::DimensionType::SPARSE_CSR),
          0, segments, indices);
    } else {
      return absl::UnimplementedError("Unsupported dimension metadata type");
    }
  }
  auto s_param = tfl::SparsityParameterAttr::get(
      builder.getContext(), tensor.sparsity->traversal_order,
      tensor.sparsity->block_map, dim_metadata);

  std::vector<char> dense_buffer(
      value_type.getElementType().getIntOrFloatBitWidth() / CHAR_BIT);
  mlir::TypedAttr dummy_value =
      mlir::DenseIntOrFPElementsAttr::getFromRawBuffer(value_type,
                                                       dense_buffer);

  if (tfl::IsQuantized(tensor)) {
    return tfl::SparseQConstOp::create(builder, loc,
                                       mlir::TypeAttr::get(shaped_type),
                                       dummy_value, s_param, compressed_data)
        .getOperation();
  }
  return tfl::SparseConstOp::create(builder, loc, dummy_value, s_param,
                                    compressed_data)
      .getOperation();
}

// Builds the constant op for `tensor`, whose data is `buffer`.
// `subgraph_tensors` and `get_tensor_buffer` give access to the other tensors
// of the subgraph; they are only needed for tensors whose quantization
// parameters live in other tensors (blockwise quantization).
StatusOr<Operation*> BuildConstOp(
    const tflite::TensorT& tensor, llvm::ArrayRef<uint8_t> buffer,
    bool is_variable, OpBuilder builder, Location loc,
    bool use_stablehlo_constant,
    const std::vector<std::unique_ptr<tflite::TensorT>>* subgraph_tensors =
        nullptr,
    std::optional<tfl::TensorBufferResolver> get_tensor_buffer = std::nullopt) {
  if (tensor.sparsity != nullptr) {
    return BuildSparseConstOp(tensor, buffer, builder, loc);
  }

  if (is_variable) {
    return BuildVariableOp(tensor, builder, loc);
  }

  TF_ASSIGN_OR_RETURN(mlir::TensorType type,
                      tfl::GetTensorType(tensor, builder,
                                         /*is_constant=*/true,
                                         /*is_intermediate=*/false,
                                         /*get_storage=*/true));
  auto shaped_type = mlir::dyn_cast<mlir::RankedTensorType>(type);
  if (!shaped_type) {
    return absl::InternalError("Constant doesn't have a shape");
  }

  mlir::ElementsAttr value;
  if (tfl::HasBlockwiseQuantization(tensor)) {
    if (subgraph_tensors == nullptr || !get_tensor_buffer.has_value()) {
      return absl::InternalError(
          "Blockwise quantized constants need access to the subgraph "
          "tensors");
    }
    if (!shaped_type.hasStaticShape()) {
      return absl::InvalidArgumentError(
          "Blockwise quantized constant must be statically shaped.");
    }
    TF_ASSIGN_OR_RETURN(
        mlir::Type blockwise_type,
        tfl::GetBlockwiseQuantizedType(tensor, shaped_type.getShape(), builder,
                                       shaped_type.getElementType(),
                                       *subgraph_tensors, *get_tensor_buffer));
    TF_ASSIGN_OR_RETURN(size_t expected_bytes,
                        tfl::GetCheckedTensorSizeInBytes(shaped_type));
    if (buffer.size() != expected_bytes) {
      return absl::InvalidArgumentError(
          absl::StrCat("Blockwise quantized constant buffer size (",
                       buffer.size(), " bytes) does not match expected size (",
                       expected_bytes, " bytes)."));
    }
    TF_ASSIGN_OR_RETURN(value, tfl::ConvertIntBuffer(shaped_type, buffer));
    auto op = tfl::QConstOp::create(
        builder, loc, mlir::TypeAttr::get(shaped_type.clone(blockwise_type)),
        value);
    return op.getOperation();
  }

  if (tfl::IsQuantized(tensor)) {
    bool truncate = shaped_type.getElementType().getIntOrFloatBitWidth() == 64;
    TF_ASSIGN_OR_RETURN(value,
                        tfl::ConvertIntBuffer(shaped_type, buffer, truncate));
    TF_ASSIGN_OR_RETURN(
        mlir::quant::QuantizedType type,
        tfl::GetQuantizedType(tensor, builder, /*is_constant=*/true,
                              /*storage_type=*/value.getElementType()));
    shaped_type = shaped_type.clone(type);
    auto op = tfl::QConstOp::create(builder, loc,
                                    mlir::TypeAttr::get(shaped_type), value);
    return op.getOperation();
  }

  auto elem_type = shaped_type.getElementType();
  if (auto float_type = llvm::dyn_cast<mlir::FloatType>(elem_type)) {
    TF_ASSIGN_OR_RETURN(value, tfl::ConvertFloatBuffer(shaped_type, buffer));
  } else if (llvm::isa<mlir::IntegerType>(elem_type)) {
    TF_ASSIGN_OR_RETURN(value, tfl::ConvertIntBuffer(shaped_type, buffer));
  } else if (llvm::isa<mlir::TF::StringType>(elem_type)) {
    TF_RETURN_IF_ERROR(ValidateStringTensorBuffer(buffer));
    tensorflow::TensorProto repr =
        tfl::ConvertTfliteConstTensor(tensor, buffer);
    std::vector<llvm::StringRef> refs;
    refs.reserve(repr.string_val_size());

    for (const auto& ref : repr.string_val())
      refs.push_back({ref.data(), ref.size()});

    std::optional<int64_t> num_elements = GetStaticElementCount(shaped_type);
    if (!num_elements.has_value() ||
        (refs.size() != 1 &&
         static_cast<int64_t>(refs.size()) != *num_elements)) {
      return absl::InvalidArgumentError(
          "String tensor buffer element count does not match tensor shape.");
    }
    value = mlir::DenseStringElementsAttr::get(shaped_type, refs);
  } else if (llvm::isa<mlir::ComplexType, mlir::TF::TensorFlowType>(
                 elem_type)) {
    tensorflow::TensorProto repr =
        tfl::ConvertTfliteConstTensor(tensor, buffer);
    std::string mangled = tensorflow::mangling_util::MangleTensor(repr);

    value = mlir::TF::TensorProtoAttr::get(shaped_type, mangled);
  } else {
    return absl::UnimplementedError("Constant of unsupported type");
  }

  if (use_stablehlo_constant) {
    mlir::StablehloVhloTypeConverter vhlo_type_converter;
    llvm::ArrayRef<char> val_ref(reinterpret_cast<const char*>(buffer.data()),
                                 buffer.size());
    if (!GetStaticElementCount(shaped_type).has_value() ||
        !llvm::isa<mlir::DenseElementType>(shaped_type.getElementType()) ||
        !DenseElementsAttr::isValidRawBuffer(shaped_type, val_ref)) {
      return absl::InvalidArgumentError(
          "Constant buffer or type is not valid for a StableHLO constant.");
    }
    mlir::Type vhlo_type = vhlo_type_converter.convertType(shaped_type);
    if (!vhlo_type) {
      return absl::InvalidArgumentError(
          "Unsupported element type for StableHLO constant.");
    }
    auto vhlo_val = mlir::vhlo::TensorV1Attr::get(
        builder.getContext(), vhlo_type,
        DenseElementsAttr::getFromRawBuffer(shaped_type, val_ref));
    auto op =
        mlir::vhlo::ConstantOpV1::create(builder, loc, shaped_type, vhlo_val);
    return op.getOperation();
  }
  auto op = tfl::ConstOp::create(builder, loc, value);
  return op.getOperation();
}

StatusOr<llvm::SmallVector<mlir::NamedAttribute, 4>>
ConvertSubgraphIdxsToFunctionAttrs(tflite::BuiltinOptionsUnion options,
                                   const std::vector<std::string>& func_names,
                                   Builder builder) {
  if (auto* opts = options.AsCallOnceOptions()) {
    int32_t init_idx = opts->init_subgraph_index;
    if (!IsValidIndex(init_idx, func_names)) {
      return absl::InvalidArgumentError(
          absl::StrCat("subgraph with index not found: ", init_idx));
    }
    auto init_attr = builder.getStringAttr(func_names[init_idx]);

    return llvm::SmallVector<mlir::NamedAttribute, 4>{
        builder.getNamedAttr("session_init_function", init_attr)};
  }
  if (auto* opts = options.AsIfOptions()) {
    int32_t then_idx = opts->then_subgraph_index;
    if (!IsValidIndex(then_idx, func_names)) {
      return absl::InvalidArgumentError(
          absl::StrCat("subgraph with index not found: ", then_idx));
    }
    auto then_attr =
        mlir::SymbolRefAttr::get(builder.getContext(), func_names[then_idx]);
    int32_t else_idx = opts->else_subgraph_index;
    if (!IsValidIndex(else_idx, func_names)) {
      return absl::InvalidArgumentError(
          absl::StrCat("subgraph with index not found: ", else_idx));
    }
    auto else_attr =
        mlir::SymbolRefAttr::get(builder.getContext(), func_names[else_idx]);

    return llvm::SmallVector<mlir::NamedAttribute, 4>{
        builder.getNamedAttr("then_branch", then_attr),
        builder.getNamedAttr("else_branch", else_attr),
        // TODO(b/139667752): Analyze statelessness correctly
        builder.getNamedAttr("is_stateless", builder.getBoolAttr(false))};
  }
  if (auto* opts = options.AsWhileOptions()) {
    int32_t cond_idx = opts->cond_subgraph_index;
    if (!IsValidIndex(cond_idx, func_names)) {
      return absl::InvalidArgumentError(
          absl::StrCat("subgraph with index not found: ", cond_idx));
    }
    auto cond_attr =
        mlir::SymbolRefAttr::get(builder.getContext(), func_names[cond_idx]);
    int32_t body_idx = opts->body_subgraph_index;
    if (!IsValidIndex(body_idx, func_names)) {
      return absl::InvalidArgumentError(
          absl::StrCat("subgraph with index not found: ", body_idx));
    }
    auto body_attr =
        mlir::SymbolRefAttr::get(builder.getContext(), func_names[body_idx]);

    return llvm::SmallVector<mlir::NamedAttribute, 4>{
        builder.getNamedAttr("cond", cond_attr),
        builder.getNamedAttr("body", body_attr)};
  }
  return llvm::SmallVector<mlir::NamedAttribute, 4>{};
}

Status ConvertSubgraphIdxToStablehloRegion(
    const tflite::OperatorT& op, const std::vector<std::string>& func_names,
    Builder builder, OperationState& op_state) {
  if (auto* opts = op.builtin_options_2.AsStablehloReduceOptions()) {
    int32_t body_idx = opts->body_subgraph_index;
    if (!IsValidIndex(body_idx, func_names)) {
      return absl::AbortedError("subgraph with index not found: " +
                                std::to_string(body_idx));
    }
    auto body_attr =
        mlir::SymbolRefAttr::get(builder.getContext(), func_names[body_idx]);

    op_state.addAttribute("body", body_attr);

    return absl::OkStatus();
  }
  if (auto* opts = op.builtin_options_2.AsStablehloReduceWindowOptions()) {
    int32_t body_idx = opts->body_subgraph_index;
    if (!IsValidIndex(body_idx, func_names)) {
      return absl::AbortedError("subgraph with index not found: " +
                                std::to_string(body_idx));
    }
    auto body_attr =
        mlir::SymbolRefAttr::get(builder.getContext(), func_names[body_idx]);

    op_state.addAttribute("body", body_attr);

    return absl::OkStatus();
  }
  if (auto* opts = op.builtin_options_2.AsStablehloSortOptions()) {
    int32_t comparator_idx = opts->comparator_subgraph_index;
    if (!IsValidIndex(comparator_idx, func_names)) {
      return absl::AbortedError("subgraph with index not found: " +
                                std::to_string(comparator_idx));
    }
    auto comparator_attr = mlir::SymbolRefAttr::get(builder.getContext(),
                                                    func_names[comparator_idx]);

    op_state.addAttribute("comparator", comparator_attr);

    return absl::OkStatus();
  }
  if (auto* opts = op.builtin_options_2.AsStablehloWhileOptions()) {
    int32_t body_idx = opts->body_subgraph_index;
    int32_t cond_idx = opts->cond_subgraph_index;
    if (!IsValidIndex(body_idx, func_names)) {
      return absl::AbortedError("subgraph with index not found: " +
                                std::to_string(body_idx));
    }
    if (!IsValidIndex(cond_idx, func_names)) {
      return absl::AbortedError("subgraph with index not found: " +
                                std::to_string(cond_idx));
    }
    auto body_attr =
        mlir::SymbolRefAttr::get(builder.getContext(), func_names[body_idx]);
    auto cond_attr =
        mlir::SymbolRefAttr::get(builder.getContext(), func_names[cond_idx]);

    op_state.addAttribute("body", body_attr);
    op_state.addAttribute("cond", cond_attr);

    return absl::OkStatus();
  }
  if (auto* opts = op.builtin_options_2.AsStablehloScatterOptions()) {
    int32_t subgraph_idx = opts->update_computation_subgraph_index;

    if (!IsValidIndex(subgraph_idx, func_names)) {
      return absl::AbortedError(
          absl::StrCat("subgraph with index not found: ", subgraph_idx));
    }
    mlir::FlatSymbolRefAttr subgraph_attr = mlir::SymbolRefAttr::get(
        builder.getContext(), func_names[subgraph_idx]);

    op_state.addAttribute(kScatterRegionFuncName, subgraph_attr);

    return absl::OkStatus();
  }
  if (auto* opts = op.builtin_options_2.AsStablehloCaseOptions()) {
    llvm::SmallVector<mlir::Attribute, 4> branches;
    for (int32_t branch_idx : opts->branch_subgraph_indices) {
      if (!IsValidIndex(branch_idx, func_names)) {
        return absl::AbortedError("subgraph with index not found: " +
                                  std::to_string(branch_idx));
      }
      branches.push_back(mlir::SymbolRefAttr::get(builder.getContext(),
                                                  func_names[branch_idx]));
    }
    op_state.addAttribute("branches", builder.getArrayAttr(branches));
    return absl::OkStatus();
  }
  // skip if not supported
  return absl::OkStatus();
}

Status AddOpIntermediatesForLstm(
    const tflite::OperatorT& op,
    const std::vector<mlir::TensorType>& intermediate_types,
    OperationState& op_state, Location loc, OpBuilder& builder) {
  if (!op.intermediates.empty()) {
    if (op.intermediates.size() != 5) {
      auto err = absl::InvalidArgumentError(
          "operator has intermediate tensors but the number of them is not "
          "five.");
      return emitError(loc, err.ToString()), err;
    }
    // Create intermediate value

    const llvm::SmallVector<llvm::StringRef, 5> kIntermediateNames = {
        "input_to_input_intermediate", "input_to_forget_intermediate",
        "input_to_cell_intermediate", "input_to_output_intermediate",
        "effective_hidden_scale_intermediate"};
    for (auto type_and_name :
         llvm::zip(intermediate_types, kIntermediateNames)) {
      mlir::TypeAttr type_attr =
          mlir::TypeAttr::get(std::get<0>(type_and_name));
      auto named_attr =
          builder.getNamedAttr(std::get<1>(type_and_name), type_attr);
      op_state.addAttribute(named_attr.getName(), named_attr.getValue());
    }
  }
  return absl::OkStatus();
}

// TODO(krzysd) Handle function calls
StatusOr<Operation*> ConvertOp(
    const tflite::OperatorT& op, const std::vector<Value>& vals_map,
    const std::vector<mlir::TensorType>& intermediate_types,
    Value optional_arg_marker,
    const std::vector<std::unique_ptr<tflite::OperatorCodeT>>& op_codes,
    const std::vector<std::string>& func_names,
    const std::vector<std::unique_ptr<tflite::TensorT>>& tensors, Location loc,
    OpBuilder builder,
    const std::unique_ptr<tfl::FlatBufferModelAbslError>& model_ptr,
    tfl::TensorBufferResolver get_tensor_buffer) {
  llvm::SmallVector<Value, 4> operands;
  llvm::SmallVector<mlir::Type, 2> outputTypes;

  if (!IsValidIndex(op.opcode_index, op_codes)) {
    auto err = absl::InvalidArgumentError(
        absl::StrCat("Invalid opcode index: ", op.opcode_index));
    return emitError(loc, err.ToString()), err;
  }
  const tflite::OperatorCodeT& op_code = *op_codes[op.opcode_index];

  const std::string op_name = GetMlirOpName(op, op_code);

  OperationState op_state(loc, op_name);

  for (auto input_num : op.inputs) {
    if (input_num == -1) {
      if (optional_arg_marker == nullptr) {
        auto err =
            absl::InvalidArgumentError("Missing optional argument marker.");
        return emitError(loc, err.ToString()), err;
      }
      op_state.addOperands({optional_arg_marker});
    } else {
      if (!IsValidIndex(input_num, vals_map) || !vals_map[input_num]) {
        auto err = absl::InvalidArgumentError(
            absl::StrCat("Invalid operator input tensor index: ", input_num));
        return emitError(loc, err.ToString()), err;
      }
      op_state.addOperands({vals_map[input_num]});
    }
  }

  for (auto output_num : op.outputs) {
    if (!IsValidIndex(output_num, tensors)) {
      auto err = absl::InvalidArgumentError(
          absl::StrCat("Invalid operator output tensor index: ", output_num));
      return emitError(loc, err.ToString()), err;
    }
    auto& tensor = *tensors[output_num];
    auto type_or_err = GetTensorTypeInSubgraph(
        tensor, builder, /*is_constant=*/false, tensors, get_tensor_buffer);
    if (!type_or_err.ok()) {
      return emitError(loc, type_or_err.status().ToString()),
             type_or_err.status();
    }
    auto type = std::move(type_or_err).value();

    if (op_name == "tfl.quantize") {
      // Special case for quantize: return type must also be in qtype attribute
      op_state.addAttribute("qtype", mlir::TypeAttr::get(type));
    } else if (op_name == "tfl.reshape" && op_state.operands.size() == 1) {
      // Special case for reshape: the second op is optional in the old
      // converter and kernel, so we create the second operand, which is
      // required by the new converter, from the reshape op's option.
      const auto* reshape_options = op.builtin_options.AsReshapeOptions();
      if (reshape_options == nullptr) {
        auto err = absl::InvalidArgumentError(
            "Missing ReshapeOptions for tfl.reshape with 1 operand.");
        return emitError(loc, err.ToString()), err;
      }
      auto new_shape = reshape_options->new_shape;
      auto shape_type = tensorflow::GetTypeFromTFTensorShape(
          {static_cast<int64_t>(new_shape.size())}, builder.getIntegerType(32));

      mlir::SmallVector<mlir::Attribute, 4> shape;
      for (auto s : new_shape) {
        shape.push_back(
            builder.getI32IntegerAttr(mlir::TFL::ConvertToTfliteSize(s)));
      }
      auto output_shape = DenseElementsAttr::get(shape_type, shape);
      auto shape_op = tfl::ConstOp::create(builder, loc, output_shape);
      op_state.addOperands({shape_op});
    }

    op_state.addTypes({type});
  }

  // While the last several tensors could be optional tensors for a tfl op, the
  // number of input operands could vary. Gets the min/max number of operands
  // from tflite op name.
  // Also, since the above code special-handles the `tfl.reshape` op and add an
  // additional input, we put these function block here.
  llvm::MinMax input_min_max = mlir::OperandNumbersMinMax(op_name);
  int input_max_num = input_min_max.Max;
  int op_input_num = op_state.operands.size();
  if (input_max_num != 0 && input_max_num > op_input_num) {
    // If the number of current inputs is less than the op definition, fill in
    // with `none` value,
    llvm::SmallVector<Value, 4> none_operands(
        input_max_num - op_input_num,
        mlir::TFL::NoValueOp::create(builder, loc, builder.getNoneType(),
                                     builder.getUnitAttr()));
    op_state.addOperands(ArrayRef<Value>(none_operands));
  }

  if (op_name == "tfl.lstm") {
    // TODO(b/147587779): add the right region if region is empty.
    op_state.addRegion();
    TF_RETURN_IF_ERROR(AddOpIntermediatesForLstm(op, intermediate_types,
                                                 op_state, loc, builder));
  }
  if (op_name == "tfl.while") {
    // Adds two empty regions for "tfl.while". We will fill the regions after
    // creating the callee functions because the "tfl.while" input/output types
    // may be different with the callee functions, and the call ops need to sync
    // with callee function types.
    op_state.addRegion();
    op_state.addRegion();
  }
  if (op_name == "tfl.unidirectional_sequence_lstm") {
    TF_RETURN_IF_ERROR(AddOpIntermediatesForLstm(op, intermediate_types,
                                                 op_state, loc, builder));
  }
  if (op_name == "tfl.reshape" && op_state.operands.size() > 1) {
    // Flattens reshape ops when more than one dimension shape operand is given.
    mlir::DenseIntElementsAttr shape_attr;
    if (matchPattern(op_state.operands[1], m_Constant(&shape_attr))) {
      auto shape_ty = llvm::dyn_cast<mlir::RankedTensorType>(
          op_state.operands[1].getType());
      if (shape_ty != nullptr && shape_ty.hasRank() && shape_ty.getRank() > 1) {
        llvm::SmallVector<mlir::Attribute, 4> shape;
        int32_t dim_size = 0;
        for (const auto& dim :
             llvm::enumerate(shape_attr.getValues<llvm::APInt>())) {
          shape.push_back(builder.getI32IntegerAttr(
              mlir::TFL::ConvertToTfliteSize(dim.value().getSExtValue())));
          ++dim_size;
        }
        auto shape_type = tensorflow::GetTypeFromTFTensorShape(
            {static_cast<int32_t>(dim_size)}, builder.getIntegerType(32));
        auto output_shape = mlir::DenseElementsAttr::get(shape_type, shape);
        auto shape_op = tfl::ConstOp::create(builder, loc, output_shape);
        op_state.operands[1] = shape_op;
      }
    }
  }
  if (op_name == "vhlo.reduce_v1" || op_name == "vhlo.reduce_window_v1" ||
      op_name == "vhlo.sort_v1" || op_name == "vhlo.scatter_v1") {
    op_state.addRegion();
  }
  if (op_name == "vhlo.while_v1") {
    op_state.addRegion();
    op_state.addRegion();
  }
  if (op_name == "vhlo.case_v1") {
    if (auto* opts = op.builtin_options_2.AsStablehloCaseOptions()) {
      for (size_t i = 0; i < opts->branch_subgraph_indices.size(); ++i) {
        op_state.addRegion();
      }
    }
  }

  llvm::SmallVector<mlir::NamedAttribute, 2> attrs;
  auto builtin_code = tflite::GetBuiltinCode(&op_code);
  if (builtin_code == tflite::BuiltinOperator_CUSTOM) {
    auto status = absl::OkStatus();

    llvm::ArrayRef<uint8_t> custom_options;

    if (HasExternalBufferOffset(op.large_custom_options_offset)) {
      auto slice_or_err =
          GetExternalBufferSlice(model_ptr, op.large_custom_options_offset,
                                 op.large_custom_options_size);
      if (!slice_or_err.ok()) {
        return emitError(loc, slice_or_err.status().ToString()),
               slice_or_err.status();
      }
      custom_options = *slice_or_err;
    } else {
      custom_options = op.custom_options;
    }

    status = mlir::CustomOptionsToAttributes(
        op_code.custom_code, custom_options, builder, loc, &attrs);
    if (!status.ok()) {
      return emitError(loc, status.ToString()), status;
    }
  } else {
    mlir::BuiltinOptionsToAttributes(op.builtin_options, builder, attrs);
    mlir::BuiltinOptions2ToAttributes(op.builtin_options_2, builder, attrs);
  }

  if (builtin_code == tflite::BuiltinOperator_STABLEHLO_COMPOSITE) {
    auto composite_options = op.builtin_options_2.AsStableHLOCompositeOptions();
    if (composite_options == nullptr) {
      auto err = absl::InvalidArgumentError(
          "Missing StableHLOCompositeOptions for STABLEHLO_COMPOSITE op.");
      return emitError(loc, err.ToString()), err;
    }
    const int32_t decomp_idx = composite_options->decomposition_subgraph_index;
    std::string decomposition = "";
    if (decomp_idx != -1) {
      if (!IsValidIndex(decomp_idx, func_names)) {
        auto err = absl::InvalidArgumentError(
            absl::StrCat("Invalid decomposition subgraph index: ", decomp_idx));
        return emitError(loc, err.ToString()), err;
      }
      decomposition = func_names[decomp_idx];
    }

    attrs.emplace_back(builder.getNamedAttr(
        "decomposition",
        mlir::vhlo::StringV1Attr::get(builder.getContext(), decomposition)));
  }

  op_state.addAttributes(attrs);

  // Handle the conversion from subgraph index to functions for If and While. We
  // will add CallOps in the region to call the functions later for While.
  TF_ASSIGN_OR_RETURN(auto function_ref_attrs,
                      ConvertSubgraphIdxsToFunctionAttrs(op.builtin_options,
                                                         func_names, builder));
  op_state.addAttributes(function_ref_attrs);
  // Handle conversion from subgraph to regions in StableHLO ops.
  auto status =
      ConvertSubgraphIdxToStablehloRegion(op, func_names, builder, op_state);
  if (!status.ok()) {
    return emitError(loc, status.ToString()), status;
  }

  return builder.create(op_state);
}

// Returns indices of the given tensors in the subgraph. Returns error if a
// tensor name cannot be found in the subgraph.
StatusOr<std::vector<int>> GetTensorIndices(
    const tflite::SubGraphT& subgraph,
    const std::vector<std::string>& tensor_names) {
  absl::flat_hash_map<std::string, int> name_to_index;
  for (const auto& index_and_tensor : llvm::enumerate(subgraph.tensors)) {
    if (index_and_tensor.value() != nullptr) {
      name_to_index[index_and_tensor.value()->name] = index_and_tensor.index();
    }
  }

  std::vector<int> indices;
  indices.reserve(tensor_names.size());

  for (const auto& name : tensor_names) {
    auto found = name_to_index.find(name);
    if (found != name_to_index.end()) {
      indices.push_back(found->second);
    } else {
      return absl::InvalidArgumentError(
          absl::StrCat("could not find tensor in subgraph: ", name));
    }
  }

  return indices;
}

// Given a list of tensor indices, returns true if any of the tensors have
// non-empty name strings.
bool HasNonEmptyNames(const tflite::SubGraphT& subgraph,
                      ArrayRef<int32_t> indices) {
  return llvm::any_of(indices, [&](int i) {
    return IsValidIndex(i, subgraph.tensors) &&
           !subgraph.tensors[i]->name.empty();
  });
}

// Given a list of tensor indices, returns a string of concatenated tensor names
// wrapped in a NamedAttribute.
mlir::NamedAttribute BuildTFEntryFunctionAttribute(
    const tflite::SubGraphT& subgraph, Builder* builder,
    const std::string& name, ArrayRef<int32_t> indices) {
  auto tensor_names = llvm::map_range(indices, [&](int i) -> llvm::StringRef {
    if (!IsValidIndex(i, subgraph.tensors)) {
      return "";
    }
    return subgraph.tensors[i]->name;
  });
  return builder->getNamedAttr(
      name, builder->getStringAttr(llvm::join(tensor_names, ",")));
}

// Traverses the subgraph from output_indices to input_indices and returns the
// set of ops that are visited.
StatusOr<absl::flat_hash_set<const tflite::OperatorT*>> PruneSubgraph(
    const tflite::SubGraphT& subgraph, ArrayRef<int32_t> input_indices,
    ArrayRef<int32_t> output_indices) {
  // Create a map from tensor index to defining op.
  absl::flat_hash_map<int32_t, const tflite::OperatorT*> defining_op;
  for (const auto& op : subgraph.operators) {
    if (op == nullptr) continue;
    for (int32_t output : op->outputs) {
      if (!llvm::is_contained(input_indices, output)) {
        defining_op[output] = op.get();
      }
    }
  }

  std::vector<const tflite::OperatorT*> queue;
  for (int32_t output : output_indices) {
    if (auto& op = defining_op[output]) {
      queue.push_back(op);
    }
  }

  // Traverse the graph towards inputs.
  absl::flat_hash_set<const tflite::OperatorT*> visited;
  while (!queue.empty()) {
    const tflite::OperatorT* op = queue.back();
    queue.pop_back();
    if (!visited.insert(op).second) {
      // The node has already been visited.
      continue;
    }

    for (int32_t input : op->inputs) {
      // Input tensor may not have a defining op in case it is a subgraph input
      // or a constant tensor.
      if (auto& op = defining_op[input]) {
        queue.push_back(op);
      }
    }
  }

  return visited;
}

// We want to adjust the func op according to some cross ops information.
static StatusOr<FuncOp> PostProcessFuncOp(FuncOp func) {
  OpBuilder builder(func);
  // When a quantized constant is imported, its quantization parameter is set
  // to be narrow range. Here revert to be the fully range if the user doesn't
  // require narrow range.
  func.walk([&](tfl::QConstOp cst) {
    Value value = cst.getResult();
    Value full_range_const = value;
    auto qtype = mlir::quant::UniformQuantizedType::getQuantizedElementType(
        value.getType());
    // Only the 8-bit constants are imported with narrow range.
    if (!qtype || qtype.getStorageTypeIntegralWidth() != 8 ||
        !(llvm::isa<mlir::quant::UniformQuantizedType>(qtype) ||
          llvm::isa<mlir::quant::UniformQuantizedPerAxisType>(qtype))) {
      return;
    }
    for (auto& use : llvm::make_early_inc_range(value.getUses())) {
      Operation* user = use.getOwner();
      if (user->hasTrait<mlir::OpTrait::IsTerminator>()) continue;

      auto affine_user =
          llvm::dyn_cast<mlir::TFL::AffineQuantizedOpInterface>(user);
      if (affine_user &&
          affine_user.GetAffineOperandIndex() == use.getOperandNumber() &&
          affine_user.RequiredNarrowRangeAffineOperand())
        continue;
      // Create a fully range quantized constant.
      if (full_range_const == value) {
        mlir::quant::QuantizedType new_qtype;
        if (auto per_axis =
                llvm::dyn_cast<mlir::quant::UniformQuantizedPerAxisType>(
                    qtype)) {
          new_qtype = mlir::quant::UniformQuantizedPerAxisType::get(
              per_axis.getFlags(), per_axis.getStorageType(),
              per_axis.getExpressedType(), per_axis.getScales(),
              per_axis.getZeroPoints(), per_axis.getQuantizedDimension(),
              per_axis.getStorageTypeMin() - 1, per_axis.getStorageTypeMax());
        } else if (auto per_tensor =
                       llvm::dyn_cast<mlir::quant::UniformQuantizedType>(
                           qtype)) {
          new_qtype = mlir::quant::UniformQuantizedType::get(
              per_tensor.getFlags(), per_tensor.getStorageType(),
              per_tensor.getExpressedType(), per_tensor.getScale(),
              per_tensor.getZeroPoint(), per_tensor.getStorageTypeMin() - 1,
              per_tensor.getStorageTypeMax());
        } else {
          return;  // Should not reach here, as it's already checked.
        }
        auto new_output_type = new_qtype.castFromExpressedType(
            mlir::quant::UniformQuantizedType::castToExpressedType(
                value.getType()));
        builder.setInsertionPointAfter(cst.getOperation());
        auto new_op = tfl::QConstOp::create(
            builder, cst.getLoc(), new_output_type,
            mlir::TypeAttr::get(new_output_type), cst.getValueAttr());
        full_range_const = new_op.getOutput();
      }
      use.set(full_range_const);
    }
    if (cst.use_empty()) cst.erase();
  });
  return func;
}

// Helper method that returns the index of the tensor with name 'tensor_name'
// in the list of tensor names 'tensors'. It allows excluding some indices.
int GetTensorIndex(const std::string& tensor_name,
                   llvm::SmallVector<llvm::StringRef, 2> tensors,
                   const std::set<int>& exclude_indices = {}) {
  for (const auto& tensor_index_pair : llvm::enumerate(tensors)) {
    if (tensor_index_pair.value() == tensor_name &&
        exclude_indices.find(tensor_index_pair.index()) ==
            exclude_indices.end())
      return tensor_index_pair.index();
  }
  return -1;
}

// Helper method that returns list of all strings in a StringAttr identified
// by 'attr_key' and values are separated by a comma.
llvm::SmallVector<llvm::StringRef, 2> GetStringsFromAttrWithSeparator(
    mlir::DictionaryAttr attr, const std::string& attr_key) {
  llvm::SmallVector<llvm::StringRef, 2> result;
  if (auto str =
          llvm::dyn_cast_if_present<mlir::StringAttr>(attr.get(attr_key))) {
    str.getValue().split(result, ',', /*MaxSplit=*/-1,
                         /*KeepEmpty=*/false);
  }
  return result;
}

// Sets signature attributes on the function.
void SetSignature(
    FuncOp func, const tflite::SignatureDefT* signature,
    const std::vector<std::unique_ptr<tflite::TensorT>>& tensors) {
  auto* context = func->getContext();
  static const char kEntryFunctionAttributes[] = "tf.entry_function";

  auto dict_attr =
      func->getAttrOfType<mlir::DictionaryAttr>(kEntryFunctionAttributes);
  if (!dict_attr) return;

  // Get Input and output tensor names from attribute.
  llvm::SmallVector<llvm::StringRef, 2> input_names =
      GetStringsFromAttrWithSeparator(dict_attr, /*attr_key=*/"inputs");
  llvm::SmallVector<llvm::StringRef, 2> output_names =
      GetStringsFromAttrWithSeparator(dict_attr, /*attr_key=*/"outputs");

  for (const auto& input_pair : llvm::enumerate(signature->inputs)) {
    if (input_pair.value() == nullptr) {
      func->emitWarning("Invalid signature tensors specified.");
      return;
    }
    const int32_t tensor_index = input_pair.value()->tensor_index;
    if (!IsValidIndex(tensor_index, tensors)) {
      func->emitWarning("Invalid signature tensors specified.");
      return;
    }
    const int arg_index =
        GetTensorIndex(tensors[tensor_index]->name, input_names);
    if (arg_index < 0 ||
        static_cast<unsigned>(arg_index) >= func.getNumArguments()) {
      func->emitWarning("Invalid signature tensors specified.");
      return;
    }
    func.setArgAttr(
        arg_index, kTfSavedModelIndexPathAttr,
        mlir::ArrayAttr::get(context, {mlir::StringAttr::get(
                                          context, input_pair.value()->name)}));
  }
  // Multiple signature outputs can refer to the same tensor. Avoid setting
  // signature output attribute at the same index by maintaining a set.
  std::set<int> seen_indices;
  for (const auto& output_pair : llvm::enumerate(signature->outputs)) {
    if (output_pair.value() == nullptr) {
      func->emitWarning("Invalid signature tensors specified.");
      return;
    }
    const int32_t tensor_index = output_pair.value()->tensor_index;
    if (!IsValidIndex(tensor_index, tensors)) {
      func->emitWarning("Invalid signature tensors specified.");
      return;
    }
    const int arg_index =
        GetTensorIndex(tensors[tensor_index]->name, output_names, seen_indices);
    if (arg_index < 0 ||
        static_cast<unsigned>(arg_index) >= func.getNumResults()) {
      func->emitWarning("Invalid signature tensors specified.");
      return;
    }
    func.setResultAttr(arg_index, kTfSavedModelIndexPathAttr,
                       mlir::ArrayAttr::get(
                           context, {mlir::StringAttr::get(
                                        context, output_pair.value()->name)}));
    seen_indices.insert(arg_index);
  }
  func->setAttr(
      kTfSavedModelExportedNamesAttr,
      mlir::ArrayAttr::get(
          context, {mlir::StringAttr::get(context, signature->signature_key)}));
}

// There are control nodes at each end of each control edge. For each of them,
// we store the source vertices of the incoming edges (if any) and the control
// node's output token. To improve testability, we use an ordered set for the
// source vertices.
struct ControlNodeDesc {
  std::set<int> incoming;
  std::optional<mlir::Value> outgoing;
};

using ControlNodes = llvm::DenseMap<int, ControlNodeDesc>;

// Helper function: After op has been emitted as the MLIR representation of
// a subgraph's operators[op_index], check *control_nodes whether it needs to be
// wrapped in a ControlNode because it's at either end of a control edge from
// the metadata. If it is, wrap it in a ControlNode, store the resulting
// ControlType token in *control_nodes, and return the non-ControlType (i.e.,
// tensor) results.  If it isn't, just return the original operator's results.
mlir::ResultRange MaybeWrapInControlNode(mlir::Operation* op,
                                         OpBuilder op_builder, int op_index,
                                         Location op_loc,
                                         ControlNodes* control_nodes) {
  const ControlNodes::iterator maybe_control_node =
      control_nodes->find(op_index);
  if (maybe_control_node == control_nodes->end()) {
    return op->getResults();
  }
  mlir::Region region;
  region.push_back(new mlir::Block);
  auto saved_pos = op_builder.saveInsertionPoint();
  op_builder.setInsertionPointToEnd(&region.front());
  mlir::Operation* cloned_op = op_builder.clone(*op);
  // Add the yield operation.
  mlir::TFL::YieldOp::create(op_builder, op_loc, cloned_op->getResults());
  // Now emit into the function body again.
  op_builder.restoreInsertionPoint(saved_pos);

  // The ControlNodeOp depends on all control tokens emitted by the nodes at the
  // other end of the incoming edges. Since we're proceding in a valid
  // topological order, all lookups of these tokens in
  // (*control_nodes)[incoming] should be valid. However, we might (in theory)
  // have pruned an operator above, so we only emit values that have been
  // populated.
  llvm::SmallVector<Value, 2> control_tokens;
  for (const int incoming : maybe_control_node->second.incoming) {
    auto it = control_nodes->find(incoming);
    if (it != control_nodes->end() && it->second.outgoing) {
      control_tokens.push_back(*it->second.outgoing);
    }
  }

  // Create the ControlNodeOp.
  auto ctrl_op = mlir::TFL::ControlNodeOp::create(
      op_builder, op_loc, cloned_op->getResultTypes(),
      mlir::TFL::ControlType::get(op->getContext()), control_tokens);
  ctrl_op.getBody().takeBody(region);

  // Store the control_token output for use by downstream nodes.
  maybe_control_node->second.outgoing = ctrl_op.getControl();

  // Remove the original op.
  op->replaceAllUsesWith(ctrl_op.getOutputs());
  op->erase();
  return ctrl_op.getOutputs();
}

// Build a FuncOp from a tflite SubGraph
// The buffers are directly taken
// from the deserialized flatbuffer as we do not have the type information to
// interpret them until this point. The base_loc parameter is the location of
// the flatbuffer as a whole (usually a file). If ordered_output_arrays is not
// empty, then the imported mlir function will only return nodes in
// ordered_output_arrays in the same order. If signature is not null, then the
// inputs/outputs in signature will be attached to the FuncOp.
StatusOr<FuncOp> ConvertSubgraph(
    const tflite::ModelT& model, const tflite::SubGraphT& subgraph,
    int subgraph_index, llvm::StringRef name,
    const std::vector<std::unique_ptr<tflite::OperatorCodeT>>& op_codes,
    const std::vector<std::string>& func_names,
    const std::vector<std::unique_ptr<tflite::BufferT>>& buffers,
    Location base_loc, Builder builder, bool is_entry_point,
    bool use_external_constant,
    const std::vector<std::string>& ordered_input_arrays,
    const std::vector<std::string>& ordered_output_arrays,
    bool experimental_prune_unreachable_nodes_unconditionally,
    const tflite::SignatureDefT* signature,
    const tflite::ControlEdges& control_edges,
    const std::unique_ptr<tfl::FlatBufferModelAbslError>& model_ptr,
    bool use_stablehlo_constant, DebugMetadata& debug_metadata) {
  for (const auto& tensor : subgraph.tensors) {
    if (tensor == nullptr) {
      return absl::InvalidArgumentError("Subgraph contains a null tensor.");
    }
  }
  for (const auto& op : subgraph.operators) {
    if (op == nullptr) {
      return absl::InvalidArgumentError("Subgraph contains a null operator.");
    }
  }

  // Returns the data of the constant tensor at `index` in the subgraph.
  auto get_tensor_buffer =
      [&](int32_t index) -> absl::StatusOr<llvm::ArrayRef<uint8_t>> {
    if (!IsValidIndex(index, subgraph.tensors)) {
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid tensor index: ", index));
    }
    const tflite::TensorT& tensor = *subgraph.tensors[index];
    if (tensor.external_buffer != 0) {
      return absl::UnimplementedError(
          "Quantization parameters in external buffers are not supported");
    }
    return GetBufferSlice(buffers, tensor.buffer, model_ptr);
  };

  // Returns the type of the function argument or result `tensor`. Blockwise
  // quantized tensors (e.g. `STABLEHLO_COMPOSITE` decomposition arguments)
  // refer to scales and zero points tensors of the subgraph.
  auto get_io_type = [&](const tflite::TensorT& tensor,
                         bool is_constant) -> StatusOr<mlir::TensorType> {
    return GetTensorTypeInSubgraph(tensor, builder, is_constant,
                                   subgraph.tensors, get_tensor_buffer);
  };

  // Populate from metadata, validating operator indices before DenseMap
  // insertion (DenseMap<int> reserves INT_MAX and INT_MIN as sentinel keys).
  ControlNodes control_nodes;
  for (const auto [from, to] : control_edges) {
    if (!IsValidIndex(from, subgraph.operators) ||
        !IsValidIndex(to, subgraph.operators)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Invalid control edge operator index (", from, " -> ", to,
          ") for subgraph with ", subgraph.operators.size(), " operators."));
    }
    control_nodes.try_emplace(from);
    control_nodes[to].incoming.insert(from);
  }

  llvm::SmallVector<mlir::Type, 2> ret_types;
  llvm::SmallVector<mlir::Type, 4> input_types;

  auto func_loc = mlir::NameLoc::get(builder.getStringAttr(name), base_loc);
  std::vector<int> func_inputs = subgraph.inputs;
  if (is_entry_point && !ordered_input_arrays.empty()) {
    if (!experimental_prune_unreachable_nodes_unconditionally) {
      // TODO(b/149922113): Resolve input-arrays/pruning flags interaction.
      return absl::InvalidArgumentError(
          "input-arrays should be used with experimental pruning flag");
    }
    TF_ASSIGN_OR_RETURN(func_inputs,
                        GetTensorIndices(subgraph, ordered_input_arrays));
  }

  for (int input : func_inputs) {
    if (input == -1) {
      input_types.push_back(builder.getNoneType());
      continue;
    }
    if (!IsValidIndex(input, subgraph.tensors)) {
      auto err = absl::InvalidArgumentError(
          absl::StrCat("Invalid subgraph input tensor index: ", input));
      return emitError(func_loc, err.ToString()), err;
    }
    auto& tensor = *subgraph.tensors[input];
    auto type_or_err = get_io_type(tensor, /*is_constant=*/false);
    if (!type_or_err.ok()) {
      emitError(func_loc, "error reading argument types")
          << type_or_err.status().ToString();
      return type_or_err.status();
    }
    auto type = std::move(type_or_err).value();
    input_types.push_back(type);
  }

  llvm::SmallVector<bool, 16> is_op_output(subgraph.tensors.size(), false);
  for (auto& op : subgraph.operators) {
    for (auto output : op->outputs) {
      if (!IsValidIndex(output, subgraph.tensors)) {
        auto err = absl::InvalidArgumentError(
            absl::StrCat("Invalid operator output tensor index: ", output));
        return emitError(func_loc, err.ToString()), err;
      }
      is_op_output[output] = true;
    }
  }

  std::vector<int> func_outputs = subgraph.outputs;
  if (is_entry_point && !ordered_output_arrays.empty()) {
    TF_ASSIGN_OR_RETURN(func_outputs,
                        GetTensorIndices(subgraph, ordered_output_arrays));
  }

  for (auto output : func_outputs) {
    if (output == -1) {
      ret_types.push_back(builder.getNoneType());
      continue;
    }
    if (!IsValidIndex(output, subgraph.tensors)) {
      auto err = absl::InvalidArgumentError(
          absl::StrCat("Invalid subgraph output tensor index: ", output));
      return emitError(func_loc, err.ToString()), err;
    }
    const bool is_func_input = std::find(func_inputs.begin(), func_inputs.end(),
                                         output) != func_inputs.end();
    bool is_constant = !is_op_output[output] && !is_func_input;

    auto type_or_err = get_io_type(*subgraph.tensors[output], is_constant);
    if (!type_or_err.ok()) {
      emitError(func_loc, "error reading return types")
          << type_or_err.status().ToString();
      return type_or_err.status();
    }
    auto type = std::move(type_or_err).value();
    ret_types.push_back(type);
  }
  auto func_type = builder.getFunctionType(input_types, ret_types);

  // Construct function object. Owned until returned so error paths do not leak.
  OwningOpRef<FuncOp> func_owner(
      FuncOp::create(func_loc, name, func_type, /* attrs= */ {}));
  FuncOp func = func_owner.get();
  func.addEntryBlock();
  auto& body = func.getBody();
  OpBuilder op_builder{body};

  auto build_const_op = [&](int32_t tensor_index) -> StatusOr<Operation*> {
    auto& const_tensor = *subgraph.tensors[tensor_index];
    auto const_loc = TensorLoc(const_tensor, builder, base_loc);
    StatusOr<Operation*> op_or_err;
    // Check if constant tensor is stored outside of the flatbuffers.
    if (const_tensor.external_buffer != 0) {
      op_or_err = BuildExternalConstOpWithExternalBuffer(
          model, const_tensor, op_builder, const_loc, subgraph.tensors,
          get_tensor_buffer);
    } else if (use_external_constant) {
      if (!IsValidIndex(const_tensor.buffer, buffers) ||
          buffers[const_tensor.buffer] == nullptr) {
        auto err = absl::InvalidArgumentError(
            absl::StrCat("Invalid buffer index ", const_tensor.buffer,
                         " for tensor ", tensor_index));
        return emitError(const_loc, err.ToString()), err;
      }
      op_or_err = BuildExternalConstOpWithBufferIndex(
          const_tensor, const_tensor.buffer, op_builder, const_loc,
          subgraph.tensors, get_tensor_buffer);
    } else {
      auto buffer_or_err =
          GetBufferSlice(buffers, const_tensor.buffer, model_ptr);
      if (!buffer_or_err.ok()) {
        return emitError(const_loc, buffer_or_err.status().ToString()),
               buffer_or_err.status();
      }
      op_or_err =
          BuildConstOp(const_tensor, *buffer_or_err, const_tensor.is_variable,
                       op_builder, const_loc, use_stablehlo_constant,
                       &subgraph.tensors, get_tensor_buffer);
    }

    if (!op_or_err.ok()) {
      return emitError(const_loc, op_or_err.status().ToString()),
             op_or_err.status();
    }
    op_or_err.value()->setLoc(AttachTfliteTensorLoc(builder, subgraph_index,
                                                    tensor_index, const_loc));
    return op_or_err.value();
  };

  std::vector<Value> vals_map(subgraph.tensors.size(), nullptr);
  Value maybe_optional_arg_marker = nullptr;

  // Get or construct MLIR values for each input
  for (int i = 0, e = func_inputs.size(); i < e; i++) {
    auto input_tensor = func_inputs[i];
    if (input_tensor == -1) {
      continue;
    }
    const auto& tensor = *subgraph.tensors.at(input_tensor);
    auto loc = TensorLoc(tensor, builder, base_loc);
    if (vals_map[input_tensor]) {
      auto err = absl::FailedPreconditionError("duplicate input arguments");
      return emitError(loc, err.ToString()), err;
    }
    Value input_value = func.getArgument(i);

    // If the `tensor` has min/max and doesn't have scale/zero_point
    // information, a stats op is created to use the input_value, then the
    // `tensor` should be mapped to the result of this new stats op.
    if (auto stats_op =
            ConvertMinMaxToStatsOp(tensor, op_builder, input_value)) {
      vals_map[input_tensor] = stats_op->getResult(0);
    } else {
      vals_map[input_tensor] = input_value;
    }
  }

  // Set tf.entry_function attribute
  if (is_entry_point) {
    llvm::SmallVector<mlir::NamedAttribute, 2> attributes;
    if (HasNonEmptyNames(subgraph, func_inputs)) {
      attributes.push_back(BuildTFEntryFunctionAttribute(
          subgraph, &builder, "inputs", func_inputs));
    }
    if (HasNonEmptyNames(subgraph, func_outputs)) {
      attributes.push_back(BuildTFEntryFunctionAttribute(
          subgraph, &builder, "outputs", func_outputs));
    }
    if (!attributes.empty()) {
      func->setAttr("tf.entry_function", builder.getDictionaryAttr(attributes));
    }
  } else {
    func.setPrivate();
  }

  // Set signature on function.
  if (signature) {
    SetSignature(func, signature, subgraph.tensors);
  }

  absl::flat_hash_set<const tflite::OperatorT*> pruned_subgraph_ops;
  if (experimental_prune_unreachable_nodes_unconditionally) {
    TF_ASSIGN_OR_RETURN(pruned_subgraph_ops,
                        PruneSubgraph(subgraph, func_inputs, func_outputs));
  }

  // Construct MLIR operators from TFLite operators
  for (const auto& it : llvm::enumerate(subgraph.operators)) {
    auto& op = it.value();

    if (experimental_prune_unreachable_nodes_unconditionally &&
        !pruned_subgraph_ops.contains(op)) {
      continue;
    }

    for (auto input_num : op->inputs) {
      // The operators in a graph are topologically sorted
      // and so if no previous operation has produced a tensor
      // it must be a constant.
      if (input_num == -1) {
        if (maybe_optional_arg_marker == nullptr) {
          maybe_optional_arg_marker =
              mlir::TFL::NoValueOp::create(op_builder, base_loc,
                                           builder.getNoneType(),
                                           builder.getUnitAttr())
                  .getResult();
        }
      } else if (!IsValidIndex(input_num, subgraph.tensors)) {
        auto err = absl::InvalidArgumentError(
            absl::StrCat("Invalid operator input tensor index: ", input_num));
        return emitError(func_loc, err.ToString()), err;
      } else if (!vals_map[input_num]) {
        TF_ASSIGN_OR_RETURN(Operation * const_op, build_const_op(input_num));
        vals_map[input_num] = const_op->getResult(0);
      }
    }

    // Intermediate tensors for LSTMs are used to carry quantization range
    // in their types, so we only need and extract their types.
    std::vector<mlir::TensorType> intermediate_types;
    intermediate_types.reserve(5);
    for (auto intermediate : op->intermediates) {
      if (!IsValidIndex(intermediate, subgraph.tensors)) {
        auto err = absl::InvalidArgumentError(
            absl::StrCat("Invalid intermediate tensor index: ", intermediate));
        return emitError(func_loc, err.ToString()), err;
      }
      TF_ASSIGN_OR_RETURN(
          mlir::TensorType type,
          tfl::GetTensorType(*subgraph.tensors[intermediate], builder,
                             /*is_constant=*/false,
                             /*is_intermediate=*/true));
      intermediate_types.emplace_back(type);
    }

    if (!IsValidIndex(op->opcode_index, op_codes)) {
      auto err = absl::InvalidArgumentError(
          absl::StrCat("Invalid opcode index: ", op->opcode_index));
      return emitError(func_loc, err.ToString()), err;
    }
    const tflite::OperatorCodeT& op_code = *op_codes[op->opcode_index];
    auto original_op_loc =
        OpLoc(*op, builder, debug_metadata, subgraph, base_loc);
    auto op_loc = AttachTfliteOpLoc(builder, subgraph_index, it.index(),
                                    op_code, original_op_loc);

    // If there's an optional argument, maybe_optional_arg_marker has been set
    // to a valid Value
    TF_ASSIGN_OR_RETURN(
        auto* mlir_op,
        ConvertOp(*op, vals_map, intermediate_types, maybe_optional_arg_marker,
                  op_codes, func_names, subgraph.tensors, op_loc, op_builder,
                  model_ptr, get_tensor_buffer));
    op_loc = MaybeAttachFusedActivationLoc(op_loc, builder, subgraph_index,
                                           it.index(), op_code, original_op_loc,
                                           mlir_op);
    mlir_op->setLoc(op_loc);

    // Add the results to the value maps. There are two cases: 1. the result
    // tensor does not have min/max values, the original op result is used
    // directly; 2. the result tensor has some min/max values, a stats op is
    // created, then the result of the stats op is used.
    for (const auto& pair : llvm::enumerate(MaybeWrapInControlNode(
             mlir_op, op_builder, it.index(), op_loc, &control_nodes))) {
      if (pair.index() >= op->outputs.size()) {
        auto err = absl::InvalidArgumentError(
            "Operator produced more results than outputs listed in "
            "FlatBuffer.");
        return emitError(op_loc, err.ToString()), err;
      }
      int output_tensor_index = op->outputs[pair.index()];
      auto& tensor = *subgraph.tensors[output_tensor_index];
      if (auto stats_op =
              ConvertMinMaxToStatsOp(tensor, op_builder, pair.value())) {
        vals_map[output_tensor_index] = stats_op->getResult(0);
      } else {
        vals_map[output_tensor_index] = pair.value();
      }
    }
  }

  // Construct return values
  llvm::SmallVector<Value, 4> return_operands;
  for (auto index : func_outputs) {
    if (index == -1) {
      if (maybe_optional_arg_marker == nullptr) {
        maybe_optional_arg_marker =
            mlir::TFL::NoValueOp::create(op_builder, base_loc,
                                         builder.getNoneType(),
                                         builder.getUnitAttr())
                .getResult();
      }
      return_operands.push_back(maybe_optional_arg_marker);
      continue;
    }
    if (!vals_map[index]) {
      TF_ASSIGN_OR_RETURN(Operation * const_op, build_const_op(index));
      vals_map[index] = const_op->getResult(0);
    }
    return_operands.push_back(vals_map[index]);
  }

  mlir::func::ReturnOp::create(op_builder, base_loc, return_operands);

  TF_ASSIGN_OR_RETURN(FuncOp processed_func, PostProcessFuncOp(func));
  (void)func_owner.release();
  return processed_func;
}

// TFLite subgraphs do not necessarily have names, though MLIR functions must
// have them, so we generate a name for subgraphs that are missing one here.
// Note: in TFLite, the first subgraph is the entry point, and in MLIR that
// represents TFLite, this entry point must be called "main"
std::string SubgraphName(bool set_implicit_main_func, unsigned index,
                         const tflite::SubGraphT& subgraph) {
  if (index == 0 && set_implicit_main_func) {
    return "main";
  }
  if (subgraph.name.empty()) {
    return llvm::formatv("fn_{0}", index).str();
  }
  return subgraph.name;
}

// Adds a CallOp in `region` to call the `func` and returns the results of
// CallOp.
void AddCallOpInWhileOpRegion(mlir::Region& region, mlir::func::FuncOp func) {
  OpBuilder op_builder{region};
  region.push_back(new mlir::Block());
  Location loc = region.getLoc();
  auto inputs = func.getFunctionType().getInputs();
  region.addArguments(inputs, mlir::SmallVector<Location>(inputs.size(), loc));
  op_builder.setInsertionPointToStart(&region.front());
  auto call_op = mlir::func::CallOp::create(
      op_builder, loc, func.getFunctionType().getResults(), func.getSymName(),
      region.getArguments());
  mlir::TFL::YieldOp::create(op_builder, loc, call_op.getResults());
}

Status InlineVhloOpRegion(mlir::Region& region, mlir::func::FuncOp func,
                          mlir::IRMapping& mapper) {
  OpBuilder op_builder{region};
  func.getBody().cloneInto(&region, mapper);
  if (region.empty() || region.back().empty()) {
    return absl::InvalidArgumentError(
        "Callee function body is empty when inlining VHLO region.");
  }
  mlir::Operation& return_op = region.back().back();
  mlir::Location loc = return_op.getLoc();
  op_builder.setInsertionPointToEnd(&region.back());
  mlir::vhlo::ReturnOpV1::create(op_builder, loc, return_op.getOperands());
  return_op.erase();
  return absl::OkStatus();
}

Status InlineVhloOpRegion(mlir::Region& region, mlir::func::FuncOp func) {
  mlir::IRMapping mapper;
  return InlineVhloOpRegion(region, func, mapper);
}

StatusOr<mlir::func::FuncOp> LookupRegionCallee(mlir::SymbolTable& symbol_table,
                                                mlir::Operation* op,
                                                llvm::StringRef attr_name) {
  auto sym_attr = op->getAttrOfType<mlir::FlatSymbolRefAttr>(attr_name);
  if (!sym_attr) {
    return absl::InvalidArgumentError(
        absl::StrCat("Missing symbol reference attribute: ",
                     absl::string_view(attr_name.data(), attr_name.size())));
  }
  auto func = symbol_table.lookup<mlir::func::FuncOp>(sym_attr.getValue());
  if (!func) {
    return absl::InvalidArgumentError(
        absl::StrCat("Callee function not found for attribute: ",
                     absl::string_view(attr_name.data(), attr_name.size())));
  }
  return func;
}

// TFL::WhileOp has regions, so we add CallOp to call the FuncOp in the regions
// if we have while ops.
Status AddRegionsForTflWhileOp(mlir::ModuleOp module) {
  mlir::SymbolTable symbol_table(module);
  Status status = absl::OkStatus();
  module.walk([&](mlir::TFL::WhileOp while_op) -> mlir::WalkResult {
    auto cond = LookupRegionCallee(symbol_table, while_op, "cond");
    if (!cond.ok()) {
      status = cond.status();
      return mlir::WalkResult::interrupt();
    }
    AddCallOpInWhileOpRegion(while_op.getCond(), *cond);
    while_op->removeAttr("cond");
    auto body = LookupRegionCallee(symbol_table, while_op, "body");
    if (!body.ok()) {
      status = body.status();
      return mlir::WalkResult::interrupt();
    }
    AddCallOpInWhileOpRegion(while_op.getBody(), *body);
    while_op->removeAttr("body");
    return mlir::WalkResult::advance();
  });
  return status;
}

Status AddRegionsForStableHLOOp(mlir::ModuleOp module) {
  mlir::SymbolTable symbol_table(module);
  llvm::SmallPtrSet<mlir::Operation*, 8> seen_funcs;
  std::vector<mlir::func::FuncOp> to_delete_funcs;
  auto mark_for_deletion = [&](mlir::func::FuncOp func) {
    if (seen_funcs.insert(func.getOperation()).second) {
      to_delete_funcs.push_back(func);
    }
  };
  Status status = absl::OkStatus();
  auto inline_single_region = [&](mlir::Operation* op, mlir::Region& region,
                                  llvm::StringRef attr_name) {
    auto callee = LookupRegionCallee(symbol_table, op, attr_name);
    if (!callee.ok()) {
      status = callee.status();
      return mlir::WalkResult::interrupt();
    }
    if ((*callee)->isAncestor(op)) {
      status = absl::InvalidArgumentError(
          "Region callee function cannot enclose the calling VHLO op.");
      return mlir::WalkResult::interrupt();
    }
    Status inline_status = InlineVhloOpRegion(region, *callee);
    if (!inline_status.ok()) {
      status = inline_status;
      return mlir::WalkResult::interrupt();
    }
    op->removeAttr(attr_name);
    mark_for_deletion(*callee);
    return mlir::WalkResult::advance();
  };

  module.walk([&](mlir::vhlo::ReduceOpV1 reduce_op) {
    return inline_single_region(reduce_op, reduce_op.getBody(), "body");
  });
  if (!status.ok()) return status;

  module.walk([&](mlir::vhlo::ReduceWindowOpV1 reduce_window_op) {
    return inline_single_region(reduce_window_op, reduce_window_op.getBody(),
                                "body");
  });
  if (!status.ok()) return status;

  module.walk([&](mlir::vhlo::ScatterOpV1 scatter_op) {
    return inline_single_region(scatter_op, scatter_op.getUpdateComputation(),
                                kScatterRegionFuncName);
  });
  if (!status.ok()) return status;

  module.walk([&](mlir::vhlo::SortOpV1 sort_op) {
    return inline_single_region(sort_op, sort_op.getComparator(), "comparator");
  });
  if (!status.ok()) return status;

  module.walk([&](mlir::vhlo::CaseOpV1 case_op) -> mlir::WalkResult {
    auto branches = case_op->getAttrOfType<mlir::ArrayAttr>("branches");
    if (!branches || branches.size() != case_op.getNumRegions()) {
      status = absl::InvalidArgumentError(
          "Missing or mismatched branches attribute on vhlo.case_v1.");
      return mlir::WalkResult::interrupt();
    }
    for (size_t i = 0; i < branches.size(); ++i) {
      auto branch_sym = llvm::dyn_cast<mlir::SymbolRefAttr>(branches[i]);
      if (!branch_sym) {
        status = absl::InvalidArgumentError(
            "Invalid branch symbol reference on vhlo.case_v1.");
        return mlir::WalkResult::interrupt();
      }
      auto branch_func = symbol_table.lookup<mlir::func::FuncOp>(
          branch_sym.getLeafReference());
      if (!branch_func) {
        status = absl::InvalidArgumentError(
            "Branch callee function not found on vhlo.case_v1.");
        return mlir::WalkResult::interrupt();
      }
      if (branch_func->isAncestor(case_op)) {
        status = absl::InvalidArgumentError(
            "Branch callee function cannot enclose vhlo.case_v1.");
        return mlir::WalkResult::interrupt();
      }
      if (branch_func.getNumArguments() + 1 > case_op->getNumOperands()) {
        status = absl::InvalidArgumentError(
            "Insufficient operands on vhlo.case_v1 for branch arguments.");
        return mlir::WalkResult::interrupt();
      }

      mlir::IRMapping mapper;
      for (unsigned j = 0; j < branch_func.getNumArguments(); ++j) {
        mapper.map(branch_func.getArgument(j), case_op->getOperand(j + 1));
      }

      Status inline_status =
          InlineVhloOpRegion(case_op.getRegion(i), branch_func, mapper);
      if (!inline_status.ok()) {
        status = inline_status;
        return mlir::WalkResult::interrupt();
      }
      if (!case_op.getRegion(i).empty() &&
          case_op.getRegion(i).front().getNumArguments() > 0) {
        case_op.getRegion(i).front().eraseArguments(
            [](mlir::BlockArgument arg) { return true; });
      }
      mark_for_deletion(branch_func);
    }
    case_op->removeAttr("branches");
    while (case_op->getNumOperands() > 1) {
      case_op->eraseOperand(1);
    }
    return mlir::WalkResult::advance();
  });
  if (!status.ok()) return status;

  module.walk([&](mlir::vhlo::WhileOpV1 while_op) -> mlir::WalkResult {
    if (inline_single_region(while_op, while_op.getCond(), "cond")
            .wasInterrupted()) {
      return mlir::WalkResult::interrupt();
    }
    return inline_single_region(while_op, while_op.getBody(), "body");
  });
  if (!status.ok()) return status;

  for (auto& func : to_delete_funcs) {
    func.erase();
  }
  return absl::OkStatus();
}
}  // namespace

OwningOpRef<mlir::ModuleOp> tflite::FlatBufferToMlir(
    absl::string_view buffer, MLIRContext* context, Location base_loc,
    bool use_external_constant,
    const std::vector<std::string>& ordered_input_arrays,
    const std::vector<std::string>& ordered_output_arrays,
    bool experimental_prune_unreachable_nodes_unconditionally,
    bool disable_vhlo_to_stablehlo) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect,
                  mlir::quant::QuantDialect,
                  mlir::quantfork::QuantizationForkDialect,
                  mlir::TFL::TensorFlowLiteDialect, mlir::TF::TensorFlowDialect,
                  mlir::stablehlo::StablehloDialect, mlir::vhlo::VhloDialect>();
  mlir::func::registerAllExtensions(registry);
  context->appendDialectRegistry(registry);

  context->loadDialect<
      mlir::arith::ArithDialect, mlir::func::FuncDialect,
      mlir::quant::QuantDialect, mlir::quantfork::QuantizationForkDialect,
      mlir::TFL::TensorFlowLiteDialect, mlir::TF::TensorFlowDialect,
      mlir::stablehlo::StablehloDialect, mlir::vhlo::VhloDialect>();

  auto model_ptr = tfl::FlatBufferModelAbslError::VerifyAndBuildFromBuffer(
      buffer.data(), buffer.length());
  if (nullptr == model_ptr) {
    return emitError(base_loc, "couldn't parse flatbuffer"), nullptr;
  }

  std::unique_ptr<ModelT> model(model_ptr->GetModel()->UnPack());
  if (model == nullptr) {
    return emitError(base_loc, "couldn't unpack flatbuffer model"), nullptr;
  }

  auto builder = Builder(context);

  tflite::ModelControlDependencies model_control_dependencies(
      model->subgraphs.size());

  bool use_stablehlo_constant = false;

  llvm::SmallVector<mlir::NamedAttribute> metadata_attrs;
  llvm::StringSet<> seen_attr;
  DebugMetadata debug_metadata;
  for (const auto& metadata : model->metadata) {
    if (metadata == nullptr) {
      return emitError(base_loc, "null metadata entry"), nullptr;
    }
    if (metadata->name == tflite::kModelControlDependenciesMetadataKey) {
      if (!IsValidIndex(metadata->buffer, model->buffers) ||
          model->buffers[metadata->buffer] == nullptr) {
        return emitError(base_loc, "invalid metadata buffer index"), nullptr;
      }
      llvm::ArrayRef<uint8_t> data(model->buffers[metadata->buffer]->data);
      if (!ParseModelControlDependencies(
              reinterpret_cast<const char*>(data.data()), data.size(),
              &model_control_dependencies) ||
          model_control_dependencies.size() != model->subgraphs.size()) {
        return emitError(base_loc,
                         "invalid model_control_dependencies metadata"),
               nullptr;
      }
      continue;
    }

    // Skip already seen attributes. Ideally there should be no duplicates here.
    if (!seen_attr.try_emplace(metadata->name).second) continue;

    // check if the model is serialized using stablehlo constant tensor
    if (metadata->name == tflite::kModelUseStablehloTensorKey) {
      use_stablehlo_constant = true;
      metadata_attrs.emplace_back(builder.getStringAttr(metadata->name),
                                  builder.getStringAttr("true"));
      continue;
    }

    if (!IsValidIndex(metadata->buffer, model->buffers) ||
        model->buffers[metadata->buffer] == nullptr) {
      return emitError(base_loc, "invalid metadata buffer index"), nullptr;
    }

    if (metadata->name == "debug_metadata") {
      llvm::ArrayRef<uint8_t> data(model->buffers[metadata->buffer]->data);
      auto status = ParseDebugMetadata(
          builder, reinterpret_cast<const char*>(data.data()), data.size(),
          debug_metadata);
      if (!status.ok()) {
        return emitError(base_loc, std::string(status.message())), nullptr;
      }
      continue;
    }

    const auto& buffer = model->buffers[metadata->buffer]->data;
    metadata_attrs.emplace_back(
        builder.getStringAttr(metadata->name),
        builder.getStringAttr(llvm::StringRef(
            reinterpret_cast<const char*>(buffer.data()), buffer.size())));
  }

  std::vector<std::string> func_names;
  for (auto& subgraph : model->subgraphs) {
    if (subgraph == nullptr) {
      return emitError(base_loc, "null subgraph in model"), nullptr;
    }
    func_names.push_back(subgraph->name);
  }

  OwningOpRef<mlir::ModuleOp> module = mlir::ModuleOp::create(base_loc);
  // We currently don't use this to make decisions, but we could
  // use it in exports or if there are breaking changes
  (*module)->setAttr("tfl.schema_version",
                     builder.getI32IntegerAttr(model->version));
  if (!model->description.empty()) {
    (*module)->setAttr("tfl.description",
                       builder.getStringAttr(model->description));
  }

  if (!metadata_attrs.empty()) {
    (*module)->setAttr("tfl.metadata",
                       builder.getDictionaryAttr(metadata_attrs));
  }

  if (!model->signature_defs.empty()) {
    (*module)->setAttr("tf_saved_model.semantics",
                       mlir::UnitAttr::get(builder.getContext()));
  }

  absl::flat_hash_map<uint32_t, tflite::SignatureDefT*>
      subgraph_to_signature_map;
  for (size_t i = 0; i < model->signature_defs.size(); i++) {
    auto* signature_def = model->signature_defs[i].get();
    if (signature_def == nullptr) continue;
    const uint32_t subgraph_index = signature_def->subgraph_index;
    subgraph_to_signature_map[subgraph_index] = signature_def;
  }

  const bool set_implicit_main_func = subgraph_to_signature_map.size() <= 1;
  for (const auto& e : llvm::enumerate(model->subgraphs)) {
    auto& subgraph = e.value();
    std::string name =
        SubgraphName(set_implicit_main_func, e.index(), *subgraph);
    uint32_t subgraph_index = static_cast<uint32_t>(e.index());
    auto func_or_error = ConvertSubgraph(
        *model, *subgraph, static_cast<int>(subgraph_index), name,
        model->operator_codes, func_names, model->buffers, base_loc, builder,
        /*is_entry_point=*/
        set_implicit_main_func
            ? e.index() == 0
            : subgraph_to_signature_map.contains(subgraph_index),
        /*use_external_constant=*/use_external_constant, ordered_input_arrays,
        ordered_output_arrays,
        experimental_prune_unreachable_nodes_unconditionally,
        subgraph_to_signature_map.contains(subgraph_index)
            ? subgraph_to_signature_map.at(subgraph_index)
            : nullptr,
        model_control_dependencies[subgraph_index], model_ptr,
        use_stablehlo_constant, debug_metadata);
    if (!func_or_error.ok()) {
      return emitError(base_loc, "could not translate function ")
                 << subgraph->name << ": " << func_or_error.status().message(),
             nullptr;
    }
    module->push_back(std::move(func_or_error).value());
  }
  if (Status status = AddRegionsForTflWhileOp(*module); !status.ok()) {
    return emitError(base_loc, std::string(status.message())), nullptr;
  }
  if (Status status = AddRegionsForStableHLOOp(*module); !status.ok()) {
    return emitError(base_loc, std::string(status.message())), nullptr;
  }
  if (!disable_vhlo_to_stablehlo) {
    mlir::PassManager pass_manager(module->getContext());
    pass_manager.addPass(mlir::odml::createLegalizeVhloToStablehloPass());
    pass_manager.addPass(mlir::createReconcileUnrealizedCastsPass());
    auto result = pass_manager.run(*module);
    if (failed(result)) {
      return nullptr;
    }
  }
  return module;
}
