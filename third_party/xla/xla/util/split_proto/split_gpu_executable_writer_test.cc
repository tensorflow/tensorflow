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

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "riegeli/base/maker.h"
#include "riegeli/bytes/string_reader.h"
#include "riegeli/bytes/string_writer.h"
#include "riegeli/records/record_reader.h"
#include "xla/backends/gpu/executable/gpu_executable.pb.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/service/hlo.pb.h"
#include "xla/tsl/util/proto/parse_text_proto.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/util/split_proto/split_proto.pb.h"
#include "xla/util/split_proto/split_proto_reader.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::tsl::proto_testing::EqualsProto;
using ::tsl::proto_testing::ParseTextProtoOrDie;
using ::xla::gpu::GpuExecutableProto;

struct SplitRecords {
  SplitProtoManifest manifest;
  std::vector<GpuExecutableProto> thunk_chunks;
  GpuExecutableProto tail;
};

void ReadSplitThunkChunksAndTail(const std::string& serialized,
                                 int num_constants, SplitRecords& out) {
  riegeli::RecordReader record_reader(
      riegeli::Maker<riegeli::StringReader>(serialized));
  ASSERT_TRUE(record_reader.ReadRecord(out.manifest));
  const int num_prefix_records = 3 + num_constants;
  ASSERT_GE(out.manifest.records_size(), num_prefix_records + 1);
  // Skip asm_text, binary, dnn_compiled_graphs, and constant records.
  std::string skipped;
  for (int i = 0; i < num_prefix_records; ++i) {
    ASSERT_TRUE(record_reader.ReadRecord(skipped));
  }
  const int num_thunk_chunks =
      out.manifest.records_size() - num_prefix_records - 1;
  out.thunk_chunks.resize(num_thunk_chunks);
  for (int i = 0; i < num_thunk_chunks; ++i) {
    ASSERT_TRUE(record_reader.ReadRecord(out.thunk_chunks[i]));
  }
  ASSERT_TRUE(record_reader.ReadRecord(out.tail));
  EXPECT_FALSE(record_reader.ReadRecord(skipped));
  EXPECT_TRUE(record_reader.Close()) << record_reader.status();
}

TEST(SplitGpuExecutableWriterTest, WriteSplitGpuExecutable) {
  auto initialExecutable = ParseTextProtoOrDie<GpuExecutableProto>(R"pb(
    hlo_module_with_config { hlo_module { id: 1 name: "test_module" } }
    buffer_allocations { values { index: 0 size: 2 } }
    asm_text: "asm_text"
    binary: "binary_data"
    dnn_compiled_graphs { key: "key" value: "value" }
    gpu_compute_capability {
      cuda_compute_capability { major: 9 minor: 0 feature_extension: NONE }
    }
    thunks { thunk_info { thunk_id: 1 } }
    module_name: "test_module"
    program_shape { parameter_names: [ "name1", "name2" ] }
    output_info_map {
      shape_index: { indexes: [ 1, 2 ] }
      output_info { allocation_index: 0 passthrough: true }
    }
    constants {
      symbol_name: "constant_1"
      content { data: "constant_data" }
      allocation_index: 0
    }
    constants {
      symbol_name: "constant_2"
      content { data: "constant_data" }
      allocation_index: 1
    }
  )pb");

  std::string serialized;
  auto writer = std::make_unique<riegeli::StringWriter<>>(&serialized);
  ASSERT_OK(WriteSplitGpuExecutable(initialExecutable, std::move(writer)));

  GpuExecutableProto deserializedExecutable;
  auto reader = std::make_unique<riegeli::StringReader<>>(serialized);
  ASSERT_OK(ReadSplitProto(std::move(reader), deserializedExecutable));

  // The module ID shouldn't be serialized.
  initialExecutable.mutable_hlo_module_with_config()
      ->mutable_hlo_module()
      ->clear_id();
  EXPECT_THAT(deserializedExecutable, EqualsProto(initialExecutable));
}

TEST(SplitGpuExecutableWriterTest, WriteSplitGpuExecutableWithoutHloModule) {
  auto initial_executable = ParseTextProtoOrDie<GpuExecutableProto>(R"pb(
    asm_text: "asm_text"
    binary: "binary_data"
    module_name: "test_module"
    constants {
      symbol_name: "constant_1"
      content { data: "constant_data" }
      allocation_index: 0
    }
  )pb");

  std::string serialized;
  ASSERT_OK(WriteSplitGpuExecutable(
      initial_executable,
      std::make_unique<riegeli::StringWriter<>>(&serialized)));

  GpuExecutableProto deserialized_executable;
  ASSERT_OK(
      ReadSplitProto(std::make_unique<riegeli::StringReader<>>(serialized),
                     deserialized_executable));

  // The writer must not add fields that weren't in the input. In particular an
  // empty `hlo_module_with_config.hlo_module` would make readers try to
  // deserialize a module that doesn't exist (and some readers even treat the
  // presence of `hlo_module_with_config` alone as "has an embedded module").
  EXPECT_FALSE(deserialized_executable.has_hlo_module_with_config());
  EXPECT_THAT(deserialized_executable, EqualsProto(initial_executable));
}

TEST(SplitGpuExecutableWriterTest, WriteSplitGpuExecutableWithConfigOnly) {
  auto initial_executable = ParseTextProtoOrDie<GpuExecutableProto>(R"pb(
    hlo_module_with_config { config { replica_count: 2 num_partitions: 4 } }
    asm_text: "asm_text"
    binary: "binary_data"
    module_name: "test_module"
  )pb");

  std::string serialized;
  ASSERT_OK(WriteSplitGpuExecutable(
      initial_executable,
      std::make_unique<riegeli::StringWriter<>>(&serialized)));

  GpuExecutableProto deserialized_executable;
  ASSERT_OK(
      ReadSplitProto(std::make_unique<riegeli::StringReader<>>(serialized),
                     deserialized_executable));

  // The config must be preserved, but the writer must not add an empty
  // `hlo_module` next to it.
  EXPECT_FALSE(
      deserialized_executable.hlo_module_with_config().has_hlo_module());
  EXPECT_THAT(deserialized_executable, EqualsProto(initial_executable));
}

TEST(SplitGpuExecutableWriterTest, JsonBackendConfigIsNormalized) {
  GpuExecutableProto proto1;
  *proto1.mutable_hlo_module_with_config()
       ->mutable_hlo_module()
       ->add_computations()
       ->add_instructions()
       ->mutable_backend_config() = R"json({"a": 1, "b": 2, "c": 3})json";

  GpuExecutableProto proto2;
  *proto2.mutable_hlo_module_with_config()
       ->mutable_hlo_module()
       ->add_computations()
       ->add_instructions()
       ->mutable_backend_config() = R"json({"c": 3, "b": 2, "a": 1})json";

  std::string serialized1;
  ASSERT_OK(WriteSplitGpuExecutable(
      proto1, std::make_unique<riegeli::StringWriter<>>(&serialized1)));

  std::string serialized2;
  ASSERT_OK(WriteSplitGpuExecutable(
      proto2, std::make_unique<riegeli::StringWriter<>>(&serialized2)));

  EXPECT_EQ(serialized1, serialized2);
}

TEST(SplitGpuExecutableWriterTest, NonJsonBackendConfigIsAccepted) {
  GpuExecutableProto proto1;
  *proto1.mutable_hlo_module_with_config()
       ->mutable_hlo_module()
       ->add_computations()
       ->add_instructions()
       ->mutable_backend_config() = "x-json";

  std::string serialized1;
  ASSERT_OK(WriteSplitGpuExecutable(
      proto1, std::make_unique<riegeli::StringWriter<>>(&serialized1)));
}

TEST(SplitGpuExecutableWriterTest, JsonBackendConfigPayloadIsNormalized) {
  GpuExecutableProto proto1;
  proto1.mutable_hlo_module_with_config()
      ->mutable_hlo_module()
      ->add_computations()
      ->add_instructions()
      ->mutable_backend_config_payload()
      ->set_value(R"json({"a": 1, "b": 2, "c": 3})json");

  GpuExecutableProto proto2;
  proto2.mutable_hlo_module_with_config()
      ->mutable_hlo_module()
      ->add_computations()
      ->add_instructions()
      ->mutable_backend_config_payload()
      ->set_value(R"json({"c": 3, "b": 2, "a": 1})json");

  std::string serialized1;
  ASSERT_OK(WriteSplitGpuExecutable(
      proto1, std::make_unique<riegeli::StringWriter<>>(&serialized1)));

  std::string serialized2;
  ASSERT_OK(WriteSplitGpuExecutable(
      proto2, std::make_unique<riegeli::StringWriter<>>(&serialized2)));

  EXPECT_EQ(serialized1, serialized2);
}

TEST(SplitGpuExecutableWriterTest,
     JsonBackendConfigExternalPayloadIsNormalized) {
  GpuExecutableProto proto1;
  auto* module1 = proto1.mutable_hlo_module_with_config()->mutable_hlo_module();
  module1->add_payloads(R"json({"a": 1, "b": 2, "c": 3})json");
  module1->add_computations()
      ->add_instructions()
      ->mutable_backend_config_payload()
      ->set_id(0);

  GpuExecutableProto proto2;
  auto* module2 = proto2.mutable_hlo_module_with_config()->mutable_hlo_module();
  module2->add_payloads(R"json({"c": 3, "b": 2, "a": 1})json");
  module2->add_computations()
      ->add_instructions()
      ->mutable_backend_config_payload()
      ->set_id(0);

  std::string serialized1;
  ASSERT_OK(WriteSplitGpuExecutable(
      proto1, std::make_unique<riegeli::StringWriter<>>(&serialized1)));

  std::string serialized2;
  ASSERT_OK(WriteSplitGpuExecutable(
      proto2, std::make_unique<riegeli::StringWriter<>>(&serialized2)));

  EXPECT_EQ(serialized1, serialized2);
}

TEST(SplitGpuExecutableWriterTest,
     JsonBackendConfigDeduplicationIsDeterministic) {
  GpuExecutableProto proto;
  HloModuleProto* module =
      proto.mutable_hlo_module_with_config()->mutable_hlo_module();

  // Create 3 payloads, but 2 of them become identical after normalization.
  module->add_payloads(R"json({"a": 1, "b": 2})json");  // ID 0
  module->add_payloads(R"json({"x": 10})json");         // ID 1
  module->add_payloads(R"json({"b": 2, "a": 1})json");  // ID 2

  HloComputationProto* comp = module->add_computations();
  comp->add_instructions()->mutable_backend_config_payload()->set_id(0);
  comp->add_instructions()->mutable_backend_config_payload()->set_id(1);
  comp->add_instructions()->mutable_backend_config_payload()->set_id(2);

  std::string serialized;
  ASSERT_OK(WriteSplitGpuExecutable(
      proto, riegeli::Maker<riegeli::StringWriter>(&serialized)));

  GpuExecutableProto deserializedExecutable;
  ASSERT_OK(ReadSplitProto(riegeli::Maker<riegeli::StringReader>(serialized),
                           deserializedExecutable));

  HloModuleProto* read_module =
      deserializedExecutable.mutable_hlo_module_with_config()
          ->mutable_hlo_module();

  // Payloads should be deduplicated (only 2 unique payloads remain).
  EXPECT_EQ(read_module->payloads_size(), 2);

  // Instruction 0 and instruction 2 should now point to the same id.
  const HloComputationProto* read_comp = &read_module->computations(0);
  EXPECT_EQ(read_comp->instructions(0).backend_config_payload().id(),
            read_comp->instructions(2).backend_config_payload().id());

  // Instruction 1 should point to the other ID.
  EXPECT_NE(read_comp->instructions(0).backend_config_payload().id(),
            read_comp->instructions(1).backend_config_payload().id());
}

TEST(SplitGpuExecutableWriterTest, MetadataPayloadsArePreserved) {
  GpuExecutableProto proto;
  HloModuleProto* module =
      proto.mutable_hlo_module_with_config()->mutable_hlo_module();

  module->add_payloads("backend_config");  // ID 0: backend config
  module->add_payloads("metadata_0");      // ID 1: metadata
  module->add_payloads("metadata_1");      // ID 2: metadata

  HloComputationProto* comp = module->add_computations();
  HloInstructionProto* instr0 = comp->add_instructions();
  instr0->mutable_backend_config_payload()->set_id(0);
  instr0->mutable_metadata()->mutable_metadata_payload()->set_id(2);
  HloInstructionProto* instr1 = comp->add_instructions();
  instr1->mutable_metadata()->mutable_metadata_payload()->set_id(1);

  std::string serialized;
  ASSERT_OK(WriteSplitGpuExecutable(
      proto, riegeli::Maker<riegeli::StringWriter>(&serialized)));

  GpuExecutableProto deserialized;
  ASSERT_OK(ReadSplitProto(riegeli::Maker<riegeli::StringReader>(serialized),
                           deserialized));

  const HloModuleProto& read_module =
      deserialized.hlo_module_with_config().hlo_module();
  ASSERT_EQ(read_module.payloads_size(), 3);
  const HloComputationProto& read_comp = read_module.computations(0);
  EXPECT_EQ(read_module.payloads(
                read_comp.instructions(0).backend_config_payload().id()),
            "backend_config");
  EXPECT_EQ(read_module.payloads(
                read_comp.instructions(0).metadata().metadata_payload().id()),
            "metadata_1");
  EXPECT_EQ(read_module.payloads(
                read_comp.instructions(1).metadata().metadata_payload().id()),
            "metadata_0");
}

TEST(SplitGpuExecutableWriterTest, ChunksLargeThunksAndPreservesOrder) {
  GpuExecutableProto initial_executable;
  initial_executable.set_module_name("chunked_thunks_module");
  for (int i = 0; i < 5; ++i) {
    gpu::ThunkProto* thunk = initial_executable.add_thunks();
    thunk->mutable_thunk_info()->set_thunk_id(100 + i);
    thunk->mutable_thunk_info()->set_profile_annotation(
        std::string(40, static_cast<char>('a' + i)));
  }

  // Force multiple thunk chunk records while keeping each chunk small.
  std::string serialized;
  ASSERT_OK(WriteSplitGpuExecutable(
      initial_executable,
      std::make_unique<riegeli::StringWriter<>>(&serialized),
      /*max_thunk_chunk_bytes=*/100));

  // Verify the manifest offloaded the 5 ~48 B framed thunks into 3 bounded
  // chunks (2 + 2 + 1) beyond the 4 baseline records = 7 records total, and
  // cleared thunks from the tail record.
  SplitRecords records;
  ASSERT_NO_FATAL_FAILURE(
      ReadSplitThunkChunksAndTail(serialized, /*num_constants=*/0, records));
  EXPECT_EQ(records.manifest.records_size(), 7);
  ASSERT_EQ(records.thunk_chunks.size(), 3);
  EXPECT_EQ(records.thunk_chunks[0].thunks_size(), 2);
  EXPECT_EQ(records.thunk_chunks[1].thunks_size(), 2);
  EXPECT_EQ(records.thunk_chunks[2].thunks_size(), 1);
  for (const GpuExecutableProto& chunk : records.thunk_chunks) {
    EXPECT_GT(chunk.thunks_size(), 0);
    EXPECT_LE(chunk.ByteSizeLong(), 100);
  }
  EXPECT_EQ(records.tail.thunks_size(), 0);

  GpuExecutableProto deserialized;
  ASSERT_OK(ReadSplitProto(
      std::make_unique<riegeli::StringReader<>>(serialized), deserialized));
  EXPECT_THAT(deserialized, EqualsProto(initial_executable));
}

TEST(SplitGpuExecutableWriterTest, ChunksCustomCallThunksAndPreservesOrder) {
  GpuExecutableProto initial_executable;
  initial_executable.set_module_name("chunked_custom_call_thunks");
  for (int i = 0; i < 4; ++i) {
    gpu::ThunkProto* thunk = initial_executable.add_thunks();
    thunk->mutable_thunk_info()->set_thunk_id(200 + i);
    auto* custom_call = thunk->mutable_custom_call_thunk();
    custom_call->set_target_name("custom_kernel");
    custom_call->set_opaque(std::string(64, static_cast<char>('a' + i)));
  }

  std::string serialized;
  ASSERT_OK(WriteSplitGpuExecutable(
      initial_executable,
      std::make_unique<riegeli::StringWriter<>>(&serialized),
      /*max_thunk_chunk_bytes=*/128));

  // 4 ~90 B custom-call thunks exceed 128 B paired, so 4 single-thunk chunks
  // are emitted beyond the 4 baseline records = 8 records total.
  SplitRecords records;
  ASSERT_NO_FATAL_FAILURE(
      ReadSplitThunkChunksAndTail(serialized, /*num_constants=*/0, records));
  EXPECT_EQ(records.manifest.records_size(), 8);
  ASSERT_EQ(records.thunk_chunks.size(), 4);
  for (const GpuExecutableProto& chunk : records.thunk_chunks) {
    EXPECT_EQ(chunk.thunks_size(), 1);
    EXPECT_LE(chunk.ByteSizeLong(), 128);
  }
  EXPECT_EQ(records.tail.thunks_size(), 0);

  GpuExecutableProto deserialized;
  ASSERT_OK(ReadSplitProto(
      std::make_unique<riegeli::StringReader<>>(serialized), deserialized));
  EXPECT_THAT(deserialized, EqualsProto(initial_executable));
}

TEST(SplitGpuExecutableWriterTest, MixedSmallOversizedSmallThunksChunkCleanly) {
  GpuExecutableProto initial_executable;
  initial_executable.set_module_name("mixed_oversized_thunk");
  auto add_thunk = [&](int id, int annotation_len, char fill) {
    gpu::ThunkProto* thunk = initial_executable.add_thunks();
    thunk->mutable_thunk_info()->set_thunk_id(id);
    thunk->mutable_thunk_info()->set_profile_annotation(
        std::string(annotation_len, fill));
  };
  add_thunk(1, 16, 'a');   // small (< 64 B)
  add_thunk(2, 120, 'b');  // oversized (> 64 B)
  add_thunk(3, 16, 'c');   // small following oversized

  std::string serialized;
  ASSERT_OK(WriteSplitGpuExecutable(
      initial_executable,
      std::make_unique<riegeli::StringWriter<>>(&serialized),
      /*max_thunk_chunk_bytes=*/64));

  // Baseline 4 records + 3 thunk chunks ([small], [oversized], [small]) = 7.
  SplitRecords records;
  ASSERT_NO_FATAL_FAILURE(
      ReadSplitThunkChunksAndTail(serialized, /*num_constants=*/0, records));
  EXPECT_EQ(records.manifest.records_size(), 7);
  ASSERT_EQ(records.thunk_chunks.size(), 3);
  EXPECT_EQ(records.thunk_chunks[0].thunks_size(), 1);
  EXPECT_LE(records.thunk_chunks[0].ByteSizeLong(), 64);
  EXPECT_EQ(records.thunk_chunks[1].thunks_size(), 1);
  EXPECT_GT(records.thunk_chunks[1].ByteSizeLong(), 64);
  EXPECT_EQ(records.thunk_chunks[2].thunks_size(), 1);
  EXPECT_LE(records.thunk_chunks[2].ByteSizeLong(), 64);
  EXPECT_EQ(records.tail.thunks_size(), 0);

  GpuExecutableProto deserialized;
  ASSERT_OK(ReadSplitProto(
      std::make_unique<riegeli::StringReader<>>(serialized), deserialized));
  EXPECT_THAT(deserialized, EqualsProto(initial_executable));
}

TEST(SplitGpuExecutableWriterTest, ThunksWithinThresholdStayInTailRecord) {
  GpuExecutableProto initial_executable;
  initial_executable.set_module_name("within_threshold");
  gpu::ThunkProto* thunk = initial_executable.add_thunks();
  thunk->mutable_thunk_info()->set_thunk_id(7);
  thunk->mutable_thunk_info()->set_profile_annotation(std::string(20, 'z'));
  // Exact serialized size of `thunks` in `initial_executable` is `ByteSizeLong`
  // of a wrapper containing only that thunk.
  GpuExecutableProto thunks_only;
  *thunks_only.add_thunks() = initial_executable.thunks(0);
  const size_t exact_wire_bytes = thunks_only.ByteSizeLong();

  std::string serialized;
  ASSERT_OK(WriteSplitGpuExecutable(
      initial_executable,
      std::make_unique<riegeli::StringWriter<>>(&serialized),
      /*max_thunk_chunk_bytes=*/exact_wire_bytes));

  // At exact threshold, no thunk offload records are emitted (4 baseline).
  SplitRecords records;
  ASSERT_NO_FATAL_FAILURE(
      ReadSplitThunkChunksAndTail(serialized, /*num_constants=*/0, records));
  EXPECT_EQ(records.manifest.records_size(), 4);
  EXPECT_TRUE(records.thunk_chunks.empty());
  EXPECT_EQ(records.tail.thunks_size(), 1);

  GpuExecutableProto deserialized;
  ASSERT_OK(ReadSplitProto(
      std::make_unique<riegeli::StringReader<>>(serialized), deserialized));
  EXPECT_THAT(deserialized, EqualsProto(initial_executable));
}

TEST(SplitGpuExecutableWriterTest, SingleOversizedThunkOffloadsCleanly) {
  GpuExecutableProto initial_executable;
  initial_executable.set_module_name("single_oversized_thunk");
  gpu::ThunkProto* thunk = initial_executable.add_thunks();
  thunk->mutable_thunk_info()->set_thunk_id(42);
  thunk->mutable_thunk_info()->set_profile_annotation(std::string(200, 'x'));

  std::string serialized;
  ASSERT_OK(WriteSplitGpuExecutable(
      initial_executable,
      std::make_unique<riegeli::StringWriter<>>(&serialized),
      /*max_thunk_chunk_bytes=*/64));

  // Baseline 4 records + 1 offloaded thunk record = 5.
  SplitRecords records;
  ASSERT_NO_FATAL_FAILURE(
      ReadSplitThunkChunksAndTail(serialized, /*num_constants=*/0, records));
  EXPECT_EQ(records.manifest.records_size(), 5);
  ASSERT_EQ(records.thunk_chunks.size(), 1);
  EXPECT_EQ(records.thunk_chunks[0].thunks_size(), 1);
  EXPECT_GT(records.thunk_chunks[0].ByteSizeLong(), 64);
  EXPECT_EQ(records.tail.thunks_size(), 0);

  GpuExecutableProto deserialized;
  ASSERT_OK(ReadSplitProto(
      std::make_unique<riegeli::StringReader<>>(serialized), deserialized));
  EXPECT_THAT(deserialized, EqualsProto(initial_executable));
}

TEST(SplitGpuExecutableWriterTest, RejectsZeroMaxThunkChunkBytes) {
  GpuExecutableProto initial_executable;
  std::string serialized;
  EXPECT_THAT(
      WriteSplitGpuExecutable(
          initial_executable,
          std::make_unique<riegeli::StringWriter<>>(&serialized),
          /*max_thunk_chunk_bytes=*/0),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("positive")));
}

}  // namespace
}  // namespace xla
