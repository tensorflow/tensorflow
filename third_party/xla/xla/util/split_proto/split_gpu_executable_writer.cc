/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/util/split_proto/split_gpu_executable_writer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "google/protobuf/message.h"
#include "riegeli/bytes/writer.h"
#include "riegeli/records/record_writer.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_proto_util.h"
#include "xla/sort_json.h"
#include "xla/tsl/platform/errors.h"
#include "xla/util/split_proto/split_proto.pb.h"
#include "xla/util/split_proto/split_proto_riegeli_options.h"
#include "xla/util/split_proto/split_proto_write_record.h"
#include "xla/xla.pb.h"
#include "tsl/platform/protobuf.h"

namespace xla {

namespace {

SplitProtoManifest BuildManifest(int32_t num_of_contants,
                                 int32_t num_thunk_chunks) {
  SplitProtoManifest manifest;
  *manifest.mutable_result_proto_type() =
      gpu::GpuExecutableProto::descriptor()->full_name();

  Record::FieldOverrideRecord* override_asm_text =
      manifest.add_records()->mutable_field_override_record();
  override_asm_text->mutable_field_path()->Add()->set_field_number(3);
  override_asm_text->set_field_type(Record::FieldOverrideRecord::TYPE_STRING);

  Record::FieldOverrideRecord* override_binary =
      manifest.add_records()->mutable_field_override_record();
  override_binary->mutable_field_path()->Add()->set_field_number(4);
  override_binary->set_field_type(Record::FieldOverrideRecord::TYPE_STRING);

  // dnn_compiled_graphs
  manifest.add_records()->mutable_proto_merge_record();
  // constants may be quite big, so put each of them in a separate record
  for (int i = 0; i < num_of_contants; ++i) {
    manifest.add_records()->mutable_proto_merge_record();
  }
  // Large executables with many thunks or large custom-call payloads can exceed
  // protobuf's 2 GiB single-message limit in `thunks`; split `thunks` into
  // bounded merge records when needed.
  for (int i = 0; i < num_thunk_chunks; ++i) {
    manifest.add_records()->mutable_proto_merge_record();
  }
  // The rest of the fields (i.e. the non-offloaded fields)
  manifest.add_records()->mutable_proto_merge_record();

  return manifest;
}

// Returns whether the executable has an embedded HLO module. Note that
// `hlo_module_with_config` can also be present with only the config set.
bool HasHloModule(const gpu::GpuExecutableProto& executable) {
  return executable.has_hlo_module_with_config() &&
         executable.hlo_module_with_config().has_hlo_module();
}

// Normalizes the backend config JSONs by sorting the keys to ensure
// deterministic serialization, since the order of keys in JSON is not
// guaranteed.
//
// For this we need to re-map the de-duped payload IDs since two configs that
// were bit different before may become the same after normalization.
absl::Status NormalizeBackendConfig(gpu::GpuExecutableProto& executable) {
  if (!HasHloModule(executable)) {
    // Don't create an empty `hlo_module` if there is no module.
    return absl::OkStatus();
  }
  HloModuleProto* module =
      executable.mutable_hlo_module_with_config()->mutable_hlo_module();
  std::vector<std::string> new_payloads;

  // Map from normalized string to its new payload ID.
  absl::flat_hash_map<std::string, int> normalized_to_new_id;
  auto get_new_payload_id = [&](const std::string& s) -> int {
    auto [it, inserted] =
        normalized_to_new_id.try_emplace(s, new_payloads.size());
    if (inserted) {
      new_payloads.push_back(s);
    }
    return it->second;
  };

  for (HloComputationProto& computation : *module->mutable_computations()) {
    for (HloInstructionProto& instruction :
         *computation.mutable_instructions()) {
      ABSL_ASSIGN_OR_RETURN(std::string backend_config_str,
                       GetBackendConfigString(instruction, module));

      absl::StatusOr<std::string> normalized_or = SortJson(backend_config_str);
      if (normalized_or.ok()) {
        // The backend config may not be valid JSON, in which case we do not
        // normalize it.
        backend_config_str = std::move(normalized_or).value();
      }

      if (instruction.has_backend_config_payload()) {
        Payload* payload = instruction.mutable_backend_config_payload();
        switch (payload->payload_source_case()) {
          case Payload::kId:
            payload->set_id(get_new_payload_id(backend_config_str));
            break;
          case Payload::kValue:
            payload->set_value(std::move(backend_config_str));
            break;
          default:
            return absl::InvalidArgumentError(
                absl::StrCat("Unknown payload source case: ",
                             payload->payload_source_case()));
        }
      } else if (!instruction.backend_config().empty()) {
        instruction.set_backend_config(std::move(backend_config_str));
      }

      // The payload table is shared with metadata payloads, so they must be
      // re-mapped into the new table as well, otherwise their IDs would dangle.
      if (instruction.has_metadata() &&
          instruction.metadata().has_metadata_payload()) {
        Payload* payload =
            instruction.mutable_metadata()->mutable_metadata_payload();
        if (payload->has_id()) {
          const int64_t id = payload->id();
          if (id < 0 || id >= module->payloads_size()) {
            return absl::InvalidArgumentError(
                absl::StrCat("Invalid metadata payload id ", id,
                             " with payloads size ", module->payloads_size()));
          }
          payload->set_id(get_new_payload_id(module->payloads(id)));
        }
      }
    }
  }
  module->mutable_payloads()->Assign(
      std::make_move_iterator(new_payloads.begin()),
      std::make_move_iterator(new_payloads.end()));

  return absl::OkStatus();
}

// Wire type 2 corresponds to length-delimited fields in the Protocol Buffers
// binary wire format (used for submessage fields such as `thunks`).
constexpr uint32_t kLengthDelimitedWireType = 2;

// Partitions `executable.thunks()` into contiguous `[start, end)` index ranges
// bounded by `max_thunk_chunk_bytes` whenever total wire bytes exceed the
// threshold. Returns an empty vector when all thunks fit in the tail record.
std::vector<std::pair<int, int>> ComputeThunkChunks(
    const gpu::GpuExecutableProto& executable, size_t max_thunk_chunk_bytes) {
  std::vector<size_t> thunk_sizes;
  thunk_sizes.reserve(executable.thunks_size());
  size_t total_thunk_bytes = 0;
  const size_t thunk_tag_bytes =
      tsl::protobuf::io::CodedOutputStream::VarintSize32(
          (gpu::GpuExecutableProto::kThunksFieldNumber << 3) |
          kLengthDelimitedWireType);
  for (const gpu::ThunkProto& thunk : executable.thunks()) {
    const size_t payload_bytes = thunk.ByteSizeLong();
    const size_t framing_bytes =
        thunk_tag_bytes +
        tsl::protobuf::io::CodedOutputStream::VarintSize64(payload_bytes);
    const size_t thunk_bytes =
        payload_bytes +
        std::min(framing_bytes,
                 std::numeric_limits<size_t>::max() - payload_bytes);
    thunk_sizes.push_back(thunk_bytes);
    total_thunk_bytes += std::min(
        thunk_bytes, std::numeric_limits<size_t>::max() - total_thunk_bytes);
  }
  std::vector<std::pair<int, int>> thunk_chunks;
  if (total_thunk_bytes > max_thunk_chunk_bytes) {
    int start = 0;
    size_t chunk_bytes = 0;
    for (int i = 0; i < executable.thunks_size(); ++i) {
      const size_t thunk_bytes = thunk_sizes[i];
      if (i > start && (chunk_bytes >= max_thunk_chunk_bytes ||
                        thunk_bytes > max_thunk_chunk_bytes - chunk_bytes)) {
        thunk_chunks.emplace_back(start, i);
        start = i;
        chunk_bytes = 0;
      }
      chunk_bytes += std::min(thunk_bytes,
                              std::numeric_limits<size_t>::max() - chunk_bytes);
    }
    thunk_chunks.emplace_back(start, executable.thunks_size());
  }
  return thunk_chunks;
}

}  // namespace

absl::Status WriteSplitGpuExecutable(gpu::GpuExecutableProto executable,
                                     std::unique_ptr<riegeli::Writer> writer) {
  return WriteSplitGpuExecutable(std::move(executable), std::move(writer),
                                 kDefaultMaxThunkChunkBytes);
}

absl::Status WriteSplitGpuExecutable(gpu::GpuExecutableProto executable,
                                     std::unique_ptr<riegeli::Writer> writer,
                                     size_t max_thunk_chunk_bytes) {
  if (max_thunk_chunk_bytes == 0) {
    return absl::InvalidArgumentError("max_thunk_chunk_bytes must be positive");
  }
  riegeli::RecordWriter record_writer(std::move(writer),
                                      GetGpuSplitProtoOptions());
  const std::vector<std::pair<int, int>> thunk_chunks =
      ComputeThunkChunks(executable, max_thunk_chunk_bytes);
  SplitProtoManifest manifest = BuildManifest(
      executable.constants_size(), static_cast<int32_t>(thunk_chunks.size()));
  TF_RETURN_WITH_CONTEXT_IF_ERROR(
      WriteRecord(record_writer, manifest),
      "failed to write manifest in GpuExecutableProto split proto");

  TF_RETURN_WITH_CONTEXT_IF_ERROR(
      WriteRecord(record_writer, executable.asm_text()),
      "failed to serialize asm_text in GpuExecutableProto split proto");
  executable.clear_asm_text();
  TF_RETURN_WITH_CONTEXT_IF_ERROR(
      WriteRecord(record_writer, executable.binary()),
      "failed to serialize binary in GpuExecutableProto split proto");
  executable.clear_binary();

  gpu::GpuExecutableProto dnn_graphs_wrapper;
  *dnn_graphs_wrapper.mutable_dnn_compiled_graphs() =
      std::move(executable.dnn_compiled_graphs());
  executable.clear_dnn_compiled_graphs();
  TF_RETURN_WITH_CONTEXT_IF_ERROR(
      WriteRecord(record_writer, dnn_graphs_wrapper),
      "failed to serialize dnn_compiled_graphs in GpuExecutableProto split "
      "proto");

  for (gpu::GpuExecutableProto::ConstantInfoProto& constant :
       *executable.mutable_constants()) {
    gpu::GpuExecutableProto constant_wrapper;
    *constant_wrapper.add_constants() = std::move(constant);
    TF_RETURN_WITH_CONTEXT_IF_ERROR(
        WriteRecord(record_writer, constant_wrapper),
        "failed to serialize constant in GpuExecutableProto split proto");
  }
  executable.clear_constants();

  if (!thunk_chunks.empty()) {
    auto* thunks = executable.mutable_thunks();
    for (const auto& [start, end] : thunk_chunks) {
      gpu::GpuExecutableProto thunks_wrapper;
      thunks_wrapper.mutable_thunks()->Reserve(end - start);
      for (int i = start; i < end; ++i) {
        *thunks_wrapper.add_thunks() = std::move((*thunks)[i]);
      }
      TF_RETURN_WITH_CONTEXT_IF_ERROR(
          WriteRecord(record_writer, thunks_wrapper),
          "failed to serialize thunks chunk in GpuExecutableProto split proto");
    }
    executable.clear_thunks();
  }

  // The rest of the fields (i.e. the non-offloaded fields)

  // Ideally the backend configs would always be normalized when turned into a
  // string, but doing so now breaks many many tests, so we just do it here.
  TF_RETURN_WITH_CONTEXT_IF_ERROR(
      NormalizeBackendConfig(executable),
      "failed to normalize backend config in GpuExecutableProto split proto");
  // Module IDs are created via a static counter when deserializing, and they
  // can cause non-determinism, so we don't preserve them.
  if (HasHloModule(executable)) {
    executable.mutable_hlo_module_with_config()
        ->mutable_hlo_module()
        ->clear_id();
  }
  TF_RETURN_WITH_CONTEXT_IF_ERROR(
      WriteRecord(record_writer, executable),
      thunk_chunks.empty()
          ? "failed to serialize the rest of the fields in GpuExecutableProto "
            "split proto (all fields except asm_text, binary, "
            "dnn_compiled_graphs, and constants)"
          : "failed to serialize the rest of the fields in GpuExecutableProto "
            "split proto (all fields except asm_text, binary, "
            "dnn_compiled_graphs, constants, and thunks)");

  if (!record_writer.Close()) {
    return record_writer.status();
  }
  return absl::OkStatus();
}

}  // namespace xla
