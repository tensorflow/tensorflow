/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "Eigen/Core"  // from @eigen_archive
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/IR/Attributes.h"  // from @llvm-project
#include "mlir/IR/Builders.h"  // from @llvm-project
#include "mlir/IR/BuiltinAttributeInterfaces.h"  // from @llvm-project
#include "mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/IR/BuiltinOps.h"  // from @llvm-project
#include "mlir/IR/BuiltinTypeInterfaces.h"  // from @llvm-project
#include "mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/IR/Diagnostics.h"  // from @llvm-project
#include "mlir/IR/Location.h"  // from @llvm-project
#include "mlir/IR/MLIRContext.h"  // from @llvm-project
#include "mlir/IR/OwningOpRef.h"  // from @llvm-project
#include "mlir/IR/Types.h"  // from @llvm-project
#include "mlir/IR/Verifier.h"  // from @llvm-project
#include "mlir/Support/LLVM.h"  // from @llvm-project
#include "mlir/Support/LogicalResult.h"  // from @llvm-project
#include "stablehlo/dialect/StablehloOps.h"  // from @stablehlo
#include "stablehlo/dialect/VhloOps.h"  // from @stablehlo
#include "tensorflow/compiler/mlir/lite/experimental/remat/metadata_util.h"
#include "tensorflow/compiler/mlir/lite/flatbuffer_operator.h"
#include "tensorflow/compiler/mlir/lite/ir/tfl_ops.h"
#include "tensorflow/compiler/mlir/lite/schema/mutable/debug_metadata_generated.h"
#include "tensorflow/compiler/mlir/lite/schema/mutable/schema_generated.h"
#include "tensorflow/compiler/mlir/lite/schema/schema_generated.h"
#include "tensorflow/compiler/mlir/lite/utils/control_edges.h"
#include "tensorflow/compiler/mlir/lite/utils/diagnostic_status_handler.h"

namespace tflite {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::FloatNear;
using ::testing::HasSubstr;
using ::testing::Pointwise;

std::string SerializeModel(const ModelT& model) {
  flatbuffers::FlatBufferBuilder fbb;
  auto root = Model::Pack(fbb, &model);
  FinishModelBuffer(fbb, root);
  return std::string(reinterpret_cast<const char*>(fbb.GetBufferPointer()),
                     fbb.GetSize());
}

std::unique_ptr<TensorT> MakeFloatTensor(const std::string& name,
                                         std::vector<int32_t> shape,
                                         uint32_t buffer_idx = 0) {
  auto tensor = std::make_unique<TensorT>();
  tensor->name = name;
  tensor->shape = std::move(shape);
  tensor->type = TensorType_FLOAT32;
  tensor->buffer = buffer_idx;
  return tensor;
}

std::unique_ptr<OperatorCodeT> MakeBuiltinOpCode(BuiltinOperator code) {
  auto op_code = std::make_unique<OperatorCodeT>();
  op_code->builtin_code = code;
  op_code->deprecated_builtin_code = static_cast<int8_t>(
      code < BuiltinOperator_PLACEHOLDER_FOR_GREATER_OP_CODES
          ? code
          : BuiltinOperator_PLACEHOLDER_FOR_GREATER_OP_CODES);
  return op_code;
}

std::unique_ptr<OperatorCodeT> MakeCustomOpCode(const std::string& name) {
  auto op_code = MakeBuiltinOpCode(BuiltinOperator_CUSTOM);
  op_code->custom_code = name;
  return op_code;
}

ModelT MakeBaseModel() {
  ModelT model;
  model.version = 3;
  // Buffer 0 is the empty sentinel buffer.
  model.buffers.push_back(std::make_unique<BufferT>());
  auto subgraph = std::make_unique<SubGraphT>();
  subgraph->name = "main";
  model.subgraphs.push_back(std::move(subgraph));
  return model;
}

mlir::OwningOpRef<mlir::ModuleOp> ImportModel(
    const ModelT& model, mlir::MLIRContext& context,
    bool disable_vhlo_to_stablehlo = true,
    const std::string& trailing_bytes = "",
    std::string* diagnostics = nullptr) {
  std::string serialized = SerializeModel(model);
  serialized.append(trailing_bytes);
  // Suppress expected diagnostic output during negative tests and optionally
  // capture messages so tests can assert the exact rejection reason.
  mlir::ScopedDiagnosticHandler diag_handler(
      &context, [diagnostics](mlir::Diagnostic& diag) {
        if (diagnostics != nullptr) {
          if (!diagnostics->empty()) diagnostics->push_back('\n');
          diagnostics->append(diag.str());
        }
        return mlir::success();
      });
  return FlatBufferToMlir(
      serialized, &context, mlir::UnknownLoc::get(&context),
      /*use_external_constant=*/false, /*ordered_input_arrays=*/{},
      /*ordered_output_arrays=*/{},
      /*experimental_prune_unreachable_nodes_unconditionally=*/false,
      disable_vhlo_to_stablehlo);
}

mlir::Attribute FindAttr(llvm::ArrayRef<mlir::NamedAttribute> attrs,
                         llvm::StringRef name) {
  for (const mlir::NamedAttribute& attr : attrs) {
    if (attr.getName().getValue() == name) {
      return attr.getValue();
    }
  }
  return nullptr;
}

std::vector<uint8_t> MakeStringTensorBuffer(
    const std::vector<std::string>& strings) {
  std::vector<uint8_t> bytes;
  const int32_t count = static_cast<int32_t>(strings.size());
  bytes.resize(sizeof(int32_t));
  std::memcpy(bytes.data(), &count, sizeof(int32_t));
  if (strings.empty()) return bytes;

  const int32_t header_bytes =
      static_cast<int32_t>((strings.size() + 2) * sizeof(int32_t));
  bytes.resize(header_bytes);
  int32_t offset = header_bytes;
  for (size_t i = 0; i < strings.size(); ++i) {
    std::memcpy(bytes.data() + (i + 1) * sizeof(int32_t), &offset,
                sizeof(int32_t));
    offset += static_cast<int32_t>(strings[i].size());
  }
  std::memcpy(bytes.data() + (strings.size() + 1) * sizeof(int32_t), &offset,
              sizeof(int32_t));
  for (const std::string& s : strings) {
    bytes.insert(bytes.end(), s.begin(), s.end());
  }
  return bytes;
}

TEST(FlatBufferImportTest, ImportsValidModelWithInlineBuffer) {
  ModelT model = MakeBaseModel();
  // Buffer 1: 4 bytes of float32 (1.0f) inline.
  auto inline_buf = std::make_unique<BufferT>();
  float one = 1.0f;
  inline_buf->data.resize(sizeof(float));
  std::memcpy(inline_buf->data.data(), &one, sizeof(float));
  model.buffers.push_back(std::move(inline_buf));

  model.operator_codes.push_back(MakeCustomOpCode("my_custom"));
  auto& sg = *model.subgraphs[0];
  sg.tensors.push_back(MakeFloatTensor("const_in", {1}, /*buffer_idx=*/1));
  sg.tensors.push_back(MakeFloatTensor("out", {1}, /*buffer_idx=*/0));
  auto op = std::make_unique<OperatorT>();
  op->opcode_index = 0;
  op->inputs = {0};
  op->outputs = {1};
  sg.operators.push_back(std::move(op));
  sg.outputs = {1};

  mlir::MLIRContext context;
  auto module = ImportModel(model, context);
  EXPECT_NE(module.get(), nullptr);
}

TEST(FlatBufferImportTest, ImportsValidExternalBufferOffsetInBounds) {
  // First serialize once to determine the FlatBuffer byte length, then place
  // a valid 4-byte float payload appended right after the FlatBuffer.
  ModelT model = MakeBaseModel();
  auto ext_buf = std::make_unique<BufferT>();
  ext_buf->offset = 1024;
  ext_buf->size = sizeof(float);
  model.buffers.push_back(std::move(ext_buf));

  model.operator_codes.push_back(MakeCustomOpCode("my_custom"));
  auto& sg = *model.subgraphs[0];
  sg.tensors.push_back(MakeFloatTensor("const_in", {1}, /*buffer_idx=*/1));
  sg.tensors.push_back(MakeFloatTensor("out", {1}, /*buffer_idx=*/0));
  auto op = std::make_unique<OperatorT>();
  op->opcode_index = 0;
  op->inputs = {0};
  op->outputs = {1};
  sg.operators.push_back(std::move(op));
  sg.outputs = {1};

  const std::string base = SerializeModel(model);
  model.buffers[1]->offset = base.size();
  model.buffers[1]->size = sizeof(float);
  std::string payload(sizeof(float), '\0');
  float val = 2.0f;
  std::memcpy(payload.data(), &val, sizeof(float));

  mlir::MLIRContext context;
  auto module =
      ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true, payload);
  EXPECT_NE(module.get(), nullptr);
}

TEST(FlatBufferImportTest, RejectsOutOfRangeAndNegativeOpOutputIndices) {
  for (int32_t bad_output : {20, -1, -5}) {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(MakeBuiltinOpCode(BuiltinOperator_ADD));
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 0;
    op->outputs = {bad_output};
    model.subgraphs[0]->operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr)
        << "bad_output=" << bad_output;
    EXPECT_THAT(diag, HasSubstr("Invalid operator output tensor index"));
  }
}

TEST(FlatBufferImportTest, RejectsOutOfRangeAndNegativeSubgraphIOIndices) {
  for (int32_t bad_idx : {5, -2}) {
    {
      ModelT model = MakeBaseModel();
      model.subgraphs[0]->inputs = {bad_idx};
      mlir::MLIRContext context;
      std::string diag;
      EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                            /*trailing_bytes=*/"", &diag)
                    .get(),
                nullptr)
          << "input bad_idx=" << bad_idx;
      EXPECT_THAT(diag, HasSubstr("Invalid subgraph input tensor index"));
    }
    {
      ModelT model = MakeBaseModel();
      model.subgraphs[0]->outputs = {bad_idx};
      mlir::MLIRContext context;
      std::string diag;
      EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                            /*trailing_bytes=*/"", &diag)
                    .get(),
                nullptr)
          << "output bad_idx=" << bad_idx;
      EXPECT_THAT(diag, HasSubstr("Invalid subgraph output tensor index"));
    }
  }
}

TEST(FlatBufferImportTest, RejectsOutOfRangeAndNegativeOpInputIndices) {
  for (int32_t bad_input : {5, -2}) {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("out", {1}));
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 0;
    op->inputs = {bad_input};
    op->outputs = {0};
    sg.operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr)
        << "bad_input=" << bad_input;
    EXPECT_THAT(diag, HasSubstr("Invalid operator input tensor index"));
  }
}

TEST(FlatBufferImportTest, RejectsOutOfRangeIntermediateAndOpcodeIndices) {
  {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 0;
    op->intermediates = {3};
    model.subgraphs[0]->operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Invalid intermediate tensor index"));
  }
  {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 99;
    model.subgraphs[0]->operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Invalid opcode index"));
  }
}

TEST(FlatBufferImportTest, RejectsOutOfRangeTensorBufferIndices) {
  // Op input constant tensor with invalid buffer index.
  {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("c", {1}, /*buffer_idx=*/99));
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 0;
    op->inputs = {0};
    sg.operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Invalid buffer index"));
  }
  // Subgraph output constant tensor with invalid buffer index.
  {
    ModelT model = MakeBaseModel();
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("c", {1}, /*buffer_idx=*/99));
    sg.outputs = {0};

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Invalid buffer index"));
  }
}

TEST(FlatBufferImportTest, RejectsOutOfBoundsAndOverflowingExternalBuffers) {
  const std::vector<std::pair<uint64_t, uint64_t>> bad_ranges = {
      {0x10000, 4},
      {16, std::numeric_limits<uint64_t>::max() - 8},
      {uint64_t{1} << 63, 4},
      {std::numeric_limits<uint64_t>::max(), 4},
  };
  for (const auto& [offset, size] : bad_ranges) {
    // Op input constant tensor external buffer.
    {
      ModelT model = MakeBaseModel();
      auto buf = std::make_unique<BufferT>();
      buf->offset = offset;
      buf->size = size;
      model.buffers.push_back(std::move(buf));
      model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
      auto& sg = *model.subgraphs[0];
      sg.tensors.push_back(MakeFloatTensor("c", {1}, /*buffer_idx=*/1));
      auto op = std::make_unique<OperatorT>();
      op->opcode_index = 0;
      op->inputs = {0};
      sg.operators.push_back(std::move(op));

      mlir::MLIRContext context;
      std::string diag;
      EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                            /*trailing_bytes=*/"", &diag)
                    .get(),
                nullptr)
          << "input const offset=" << offset << " size=" << size;
      EXPECT_THAT(diag, HasSubstr("exceed allocation size"));
    }
    // Subgraph output constant tensor external buffer.
    {
      ModelT model = MakeBaseModel();
      auto buf = std::make_unique<BufferT>();
      buf->offset = offset;
      buf->size = size;
      model.buffers.push_back(std::move(buf));
      auto& sg = *model.subgraphs[0];
      sg.tensors.push_back(MakeFloatTensor("c", {1}, /*buffer_idx=*/1));
      sg.outputs = {0};

      mlir::MLIRContext context;
      std::string diag;
      EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                            /*trailing_bytes=*/"", &diag)
                    .get(),
                nullptr)
          << "output const offset=" << offset << " size=" << size;
      EXPECT_THAT(diag, HasSubstr("exceed allocation size"));
    }
    // Custom op large_custom_options_offset/size.
    {
      ModelT model = MakeBaseModel();
      model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
      auto op = std::make_unique<OperatorT>();
      op->opcode_index = 0;
      op->large_custom_options_offset = offset;
      op->large_custom_options_size = size;
      model.subgraphs[0]->operators.push_back(std::move(op));

      mlir::MLIRContext context;
      std::string diag;
      EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                            /*trailing_bytes=*/"", &diag)
                    .get(),
                nullptr)
          << "large_custom_options offset=" << offset << " size=" << size;
      EXPECT_THAT(diag, HasSubstr("exceed allocation size"));
    }
  }
}

TEST(FlatBufferImportTest, RejectsOutOfRangeMetadataBufferIndex) {
  ModelT model = MakeBaseModel();
  auto meta = std::make_unique<MetadataT>();
  meta->name = "custom_meta";
  meta->buffer = 99;
  model.metadata.push_back(std::move(meta));

  mlir::MLIRContext context;
  std::string diag;
  EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                        /*trailing_bytes=*/"", &diag)
                .get(),
            nullptr);
  EXPECT_THAT(diag, HasSubstr("invalid metadata buffer index"));
}

TEST(FlatBufferImportTest, RejectsOutOfRangeExternalBufferGroupIndex) {
  ModelT model = MakeBaseModel();
  auto ext = std::make_unique<ExternalBufferT>();
  ext->id = 1;
  ext->group = 42;
  model.external_buffers.push_back(std::move(ext));

  auto& sg = *model.subgraphs[0];
  auto t = MakeFloatTensor("ext_const", {1});
  t->external_buffer = 1;
  sg.tensors.push_back(std::move(t));
  sg.outputs = {0};

  mlir::MLIRContext context;
  std::string diag;
  EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                        /*trailing_bytes=*/"", &diag)
                .get(),
            nullptr);
  EXPECT_THAT(diag, HasSubstr("Invalid external buffer group index"));
}

TEST(FlatBufferImportTest, ImportsValidDebugMetadata) {
  debug_metadata::DebugMetadataT dm;
  auto conv = std::make_unique<debug_metadata::ConversionDebugMetadataT>();

  // Attribute 0: FileLineColLoc("model.py", 12, 4).
  debug_metadata::LocationT file_loc_table;
  debug_metadata::FileLineColLocT file_loc;
  file_loc.filename = "model.py";
  file_loc.line = 12;
  file_loc.column = 4;
  file_loc_table.location.Set(std::move(file_loc));
  debug_metadata::AttributeUnion attr0;
  attr0.Set(std::move(file_loc_table));
  conv->attributes.push_back(std::move(attr0));

  // Attribute 1: NameLoc("my_op", child=0).
  debug_metadata::LocationT name_loc_table;
  debug_metadata::NameLocT name_loc;
  name_loc.name = "my_op";
  name_loc.child_index = 0;
  name_loc_table.location.Set(std::move(name_loc));
  debug_metadata::AttributeUnion attr1;
  attr1.Set(std::move(name_loc_table));
  conv->attributes.push_back(std::move(attr1));

  auto sg_dm = std::make_unique<debug_metadata::SubgraphDebugMetadataT>();
  auto op_dm = std::make_unique<debug_metadata::OperatorDebugMetadataT>();
  op_dm->attribute_metadata_indexes = {1};
  sg_dm->operators_debug_metadata.push_back(std::move(op_dm));
  conv->subgraphs_debug_metadata.push_back(std::move(sg_dm));
  debug_metadata::DebugMetadataTypeUnion entry;
  entry.Set(*conv);
  dm.debug_metadata.push_back(std::move(entry));

  flatbuffers::FlatBufferBuilder fbb;
  auto root = debug_metadata::DebugMetadata::Pack(fbb, &dm);
  debug_metadata::FinishDebugMetadataBuffer(fbb, root);

  ModelT model = MakeBaseModel();
  auto buf = std::make_unique<BufferT>();
  buf->data.assign(fbb.GetBufferPointer(),
                   fbb.GetBufferPointer() + fbb.GetSize());
  model.buffers.push_back(std::move(buf));
  auto meta = std::make_unique<MetadataT>();
  meta->name = "debug_metadata";
  meta->buffer = 1;
  model.metadata.push_back(std::move(meta));

  model.operator_codes.push_back(MakeCustomOpCode("my_custom"));
  auto& sg = *model.subgraphs[0];
  sg.debug_metadata_index = 0;
  sg.tensors.push_back(MakeFloatTensor("in", {1}));
  sg.tensors.push_back(MakeFloatTensor("out", {1}));
  sg.inputs = {0};
  sg.outputs = {1};
  auto op = std::make_unique<OperatorT>();
  op->opcode_index = 0;
  op->inputs = {0};
  op->outputs = {1};
  op->debug_metadata_index = 0;
  sg.operators.push_back(std::move(op));

  mlir::MLIRContext context;
  auto module = ImportModel(model, context);
  EXPECT_NE(module.get(), nullptr);
}

TEST(FlatBufferImportTest, RejectsInvalidDebugMetadataFlatBuffer) {
  // Truncated / malformed debug_metadata buffer bytes.
  {
    ModelT model = MakeBaseModel();
    auto buf = std::make_unique<BufferT>();
    buf->data = {0xff, 0xff, 0xff, 0xff, 0x01};
    model.buffers.push_back(std::move(buf));
    auto meta = std::make_unique<MetadataT>();
    meta->name = "debug_metadata";
    meta->buffer = 1;
    model.metadata.push_back(std::move(meta));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Invalid/corrupt DebugMetadata"));
  }
  // Schema-valid debug_metadata FlatBuffer with out-of-range attribute index.
  {
    debug_metadata::DebugMetadataT dm;
    auto conv = std::make_unique<debug_metadata::ConversionDebugMetadataT>();
    auto sg_dm = std::make_unique<debug_metadata::SubgraphDebugMetadataT>();
    auto op_dm = std::make_unique<debug_metadata::OperatorDebugMetadataT>();
    op_dm->attribute_metadata_indexes = {99};
    sg_dm->operators_debug_metadata.push_back(std::move(op_dm));
    conv->subgraphs_debug_metadata.push_back(std::move(sg_dm));
    debug_metadata::DebugMetadataTypeUnion entry;
    entry.Set(*conv);
    dm.debug_metadata.push_back(std::move(entry));

    flatbuffers::FlatBufferBuilder fbb;
    auto root = debug_metadata::DebugMetadata::Pack(fbb, &dm);
    debug_metadata::FinishDebugMetadataBuffer(fbb, root);

    ModelT model = MakeBaseModel();
    auto buf = std::make_unique<BufferT>();
    buf->data.assign(fbb.GetBufferPointer(),
                     fbb.GetBufferPointer() + fbb.GetSize());
    model.buffers.push_back(std::move(buf));
    auto meta = std::make_unique<MetadataT>();
    meta->name = "debug_metadata";
    meta->buffer = 1;
    model.metadata.push_back(std::move(meta));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag,
                HasSubstr("attribute index of an operator is out of range"));
  }
}

TEST(FlatBufferImportTest, RejectsMismatchedModelControlDependenciesCount) {
  ModelT model = MakeBaseModel();
  // Model has 1 subgraph, but metadata encodes 0 subgraphs.
  ModelControlDependencies empty_deps;
  std::string serialized_deps = SerializeModelControlDependencies(empty_deps);
  auto buf = std::make_unique<BufferT>();
  buf->data.assign(serialized_deps.begin(), serialized_deps.end());
  model.buffers.push_back(std::move(buf));

  auto meta = std::make_unique<MetadataT>();
  meta->name = "model_control_dependencies";
  meta->buffer = 1;
  model.metadata.push_back(std::move(meta));

  mlir::MLIRContext context;
  std::string diag;
  EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                        /*trailing_bytes=*/"", &diag)
                .get(),
            nullptr);
  EXPECT_THAT(diag, HasSubstr("invalid model_control_dependencies metadata"));
}

TEST(FlatBufferImportTest, ImportsValidStringConstantTensors) {
  auto import_strings = [](std::vector<int32_t> shape,
                           const std::vector<std::string>& strings) {
    ModelT model = MakeBaseModel();
    auto buf = std::make_unique<BufferT>();
    buf->data = MakeStringTensorBuffer(strings);
    model.buffers.push_back(std::move(buf));
    auto tensor = std::make_unique<TensorT>();
    tensor->name = "str_const";
    tensor->shape = std::move(shape);
    tensor->type = TensorType_STRING;
    tensor->buffer = 1;
    model.subgraphs[0]->tensors.push_back(std::move(tensor));
    model.subgraphs[0]->outputs = {0};

    mlir::MLIRContext context;
    return ImportModel(model, context).get() != nullptr;
  };

  EXPECT_TRUE(import_strings({2}, {"hello", "world"}));
  EXPECT_TRUE(import_strings({2, 2}, {"splat"}));
  EXPECT_TRUE(import_strings({0}, {}));
}

TEST(FlatBufferImportTest, RejectsInvalidStringTensorBuffers) {
  auto make_string_model = [](std::vector<uint8_t> raw_bytes) {
    ModelT model = MakeBaseModel();
    auto buf = std::make_unique<BufferT>();
    buf->data = std::move(raw_bytes);
    model.buffers.push_back(std::move(buf));
    auto tensor = std::make_unique<TensorT>();
    tensor->name = "str_const";
    tensor->shape = {1};
    tensor->type = TensorType_STRING;
    tensor->buffer = 1;
    model.subgraphs[0]->tensors.push_back(std::move(tensor));
    model.subgraphs[0]->outputs = {0};
    return model;
  };

  // Truncated header (< 4 bytes).
  {
    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(make_string_model({0x01, 0x00}), context,
                          /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("smaller than header size"));
  }
  // Out-of-bounds string count (1000 strings claimed in 8-byte buffer).
  {
    std::vector<uint8_t> bytes(8, 0);
    int32_t count = 1000;
    std::memcpy(bytes.data(), &count, sizeof(count));
    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(make_string_model(std::move(bytes)), context,
                          /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("header exceeds buffer size"));
  }
  // Out-of-bounds offset in string table.
  {
    std::vector<uint8_t> bytes(12, 0);
    int32_t vals[3] = {1, 12, 99999};
    std::memcpy(bytes.data(), vals, sizeof(vals));
    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(make_string_model(std::move(bytes)), context,
                          /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Invalid string offset"));
  }
}

TEST(FlatBufferImportTest, RejectsDynamicShapeSparseAndInvalidStablehloConst) {
  // Dynamic-shape sparse constant must fail cleanly instead of asserting in
  // DenseIntOrFPElementsAttr::getFromRawBuffer.
  {
    ModelT model = MakeBaseModel();
    auto buf = std::make_unique<BufferT>();
    buf->data.resize(sizeof(float), 0);
    model.buffers.push_back(std::move(buf));

    auto tensor = MakeFloatTensor("sparse_dyn", {1, 2}, /*buffer_idx=*/1);
    tensor->shape_signature = {-1, 2};
    tensor->sparsity = std::make_unique<SparsityParametersT>();
    tensor->sparsity->traversal_order = {0, 1};
    auto d0 = std::make_unique<DimensionMetadataT>();
    d0->format = DimensionType_DENSE;
    d0->dense_size = 1;
    auto d1 = std::make_unique<DimensionMetadataT>();
    d1->format = DimensionType_DENSE;
    d1->dense_size = 2;
    tensor->sparsity->dim_metadata.push_back(std::move(d0));
    tensor->sparsity->dim_metadata.push_back(std::move(d1));

    model.subgraphs[0]->tensors.push_back(std::move(tensor));
    model.subgraphs[0]->outputs = {0};

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Sparse constant must have a static shape"));
  }

  // StableHLO constant mode with non-DenseElementType (STRING) must fail
  // cleanly instead of hitting unreachable in getDenseElementBitWidth.
  {
    ModelT model = MakeBaseModel();
    auto buf = std::make_unique<BufferT>();
    buf->data = MakeStringTensorBuffer({"abc"});
    model.buffers.push_back(std::move(buf));

    auto meta = std::make_unique<MetadataT>();
    meta->name = kModelUseStablehloTensorKey;
    meta->buffer = 0;
    model.metadata.push_back(std::move(meta));

    auto tensor = std::make_unique<TensorT>();
    tensor->name = "str_const";
    tensor->shape = {1};
    tensor->type = TensorType_STRING;
    tensor->buffer = 1;
    model.subgraphs[0]->tensors.push_back(std::move(tensor));
    model.subgraphs[0]->outputs = {0};

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("not valid for a StableHLO constant"));
  }
}

TEST(FlatBufferImportTest, RejectsMissingOptionsAndInvalidCompositeSubgraph) {
  // 1-operand RESHAPE without ReshapeOptions.
  {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(MakeBuiltinOpCode(BuiltinOperator_RESHAPE));
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("in", {2, 2}));
    sg.tensors.push_back(MakeFloatTensor("out", {4}));
    sg.inputs = {0};
    sg.outputs = {1};
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 0;
    op->inputs = {0};
    op->outputs = {1};
    sg.operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Missing ReshapeOptions"));
  }
  // STABLEHLO_COMPOSITE without StableHLOCompositeOptions.
  {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(
        MakeBuiltinOpCode(BuiltinOperator_STABLEHLO_COMPOSITE));
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 0;
    model.subgraphs[0]->operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Missing StableHLOCompositeOptions"));
  }
  // STABLEHLO_COMPOSITE with out-of-range and negative decomposition index.
  for (int32_t bad_idx : {5, -2}) {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(
        MakeBuiltinOpCode(BuiltinOperator_STABLEHLO_COMPOSITE));
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 0;
    StableHLOCompositeOptionsT comp_opts;
    comp_opts.name = "comp";
    comp_opts.decomposition_subgraph_index = bad_idx;
    op->builtin_options_2.Set(std::move(comp_opts));
    model.subgraphs[0]->operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr)
        << "bad_idx=" << bad_idx;
    EXPECT_THAT(diag, HasSubstr("Invalid decomposition subgraph index"));
  }
}

TEST(FlatBufferImportTest, RejectsInvalidLstmIntermediatesWithoutAborting) {
  ModelT model = MakeBaseModel();
  model.operator_codes.push_back(MakeBuiltinOpCode(BuiltinOperator_LSTM));
  auto& sg = *model.subgraphs[0];
  sg.tensors.push_back(MakeFloatTensor("inter0", {1}));
  auto op = std::make_unique<OperatorT>();
  op->opcode_index = 0;
  op->intermediates = {0};  // LSTM expects 0 or 5 intermediates.
  sg.operators.push_back(std::move(op));

  mlir::MLIRContext context;
  std::string diag;
  EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                        /*trailing_bytes=*/"", &diag)
                .get(),
            nullptr);
  EXPECT_THAT(diag, HasSubstr("not five"));
}

TEST(FlatBufferImportTest, HandlesInvalidSignatureDefTensorIndicesSafely) {
  ModelT model = MakeBaseModel();
  auto& sg = *model.subgraphs[0];
  sg.tensors.push_back(MakeFloatTensor("in", {1}));
  sg.inputs = {0};
  sg.outputs = {0};

  auto sig = std::make_unique<SignatureDefT>();
  sig->signature_key = "serving_default";
  sig->subgraph_index = 0;
  auto sig_in = std::make_unique<TensorMapT>();
  sig_in->name = "x";
  sig_in->tensor_index = 99;  // Out of bounds.
  sig->inputs.push_back(std::move(sig_in));
  model.signature_defs.push_back(std::move(sig));

  mlir::MLIRContext context;
  // SetSignature warns and returns early without out-of-bounds read.
  EXPECT_NE(ImportModel(model, context).get(), nullptr);
}

TEST(FlatBufferImportTest, HandlesSharedVhloCalleeSubgraphWithoutDoubleErase) {
  ModelT model = MakeBaseModel();
  auto callee = std::make_unique<SubGraphT>();
  callee->name = "shared_body";
  callee->tensors.push_back(MakeFloatTensor("a", {1}));
  callee->inputs = {0};
  callee->outputs = {0};
  model.subgraphs.push_back(std::move(callee));

  model.operator_codes.push_back(
      MakeBuiltinOpCode(BuiltinOperator_STABLEHLO_REDUCE));
  auto& sg = *model.subgraphs[0];
  sg.tensors.push_back(MakeFloatTensor("in", {1}));
  sg.tensors.push_back(MakeFloatTensor("out1", {1}));
  sg.tensors.push_back(MakeFloatTensor("out2", {1}));
  sg.inputs = {0};
  sg.outputs = {1, 2};

  for (int out_idx : {1, 2}) {
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 0;
    op->inputs = {0};
    op->outputs = {out_idx};
    StablehloReduceOptionsT opts;
    opts.body_subgraph_index = 1;
    op->builtin_options_2.Set(std::move(opts));
    sg.operators.push_back(std::move(op));
  }

  mlir::MLIRContext context;
  EXPECT_NE(ImportModel(model, context).get(), nullptr);
}

TEST(FlatBufferOperatorReadersTest, RejectsInvalidFlexBuffersInOptions) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::TFL::TensorFlowLiteDialect,
                      mlir::stablehlo::StablehloDialect,
                      mlir::vhlo::VhloDialect>();
  mlir::Builder builder(&context);

  // Malformed FlexBuffer with out-of-bounds relative offset.
  const std::vector<uint8_t> bad_flexbuf = {0x08, 0x24, 0x01};

  // 1. FullyConnectedOptions.quant_spec with invalid FlexBuffer.
  {
    BuiltinOptionsUnion opts_union;
    FullyConnectedOptionsT fc_opts;
    fc_opts.quant_spec = bad_flexbuf;
    opts_union.Set(std::move(fc_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptionsToAttributes(opts_union, builder, attrs);
    for (const auto& attr : attrs) {
      EXPECT_NE(attr.getName().getValue(), "tfl.quant_spec");
    }
  }

  // 2. FullyConnectedOptions.quant_spec with unsupported value type (Vector).
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() { fbb.Vector("bad_key", [&]() { fbb.Int(1); }); });
    fbb.Finish();

    BuiltinOptionsUnion opts_union;
    FullyConnectedOptionsT fc_opts;
    fc_opts.quant_spec = fbb.GetBuffer();
    opts_union.Set(std::move(fc_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptionsToAttributes(opts_union, builder, attrs);
    for (const auto& attr : attrs) {
      EXPECT_NE(attr.getName().getValue(), "tfl.quant_spec");
    }
  }

  // 3. StablehloCustomCallOptions.custom_attributes with invalid FlexBuffer
  // and out-of-range api_version.
  {
    BuiltinOptions2Union opts_union;
    StablehloCustomCallOptionsT cc_opts;
    cc_opts.call_target_name = "target";
    cc_opts.api_version = 9999;
    cc_opts.custom_attributes = bad_flexbuf;
    opts_union.Set(std::move(cc_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(FindAttr(attrs, "api_version"), nullptr);
    EXPECT_NE(FindAttr(attrs, "call_target_name"), nullptr);
    EXPECT_NE(FindAttr(attrs, "has_side_effect"), nullptr);
  }

  // 4. StableHLOCompositeOptions.composite_attributes with invalid FlexBuffer.
  {
    BuiltinOptions2Union opts_union;
    StableHLOCompositeOptionsT comp_opts;
    comp_opts.name = "comp";
    comp_opts.composite_attributes = bad_flexbuf;
    opts_union.Set(std::move(comp_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    auto dict = mlir::dyn_cast_or_null<mlir::vhlo::DictionaryV1Attr>(
        FindAttr(attrs, "composite_attributes"));
    ASSERT_NE(dict, nullptr);
    EXPECT_TRUE(dict.getValue().empty());
  }

  // 5. StableHLOCompositeOptions with malformed _TENSOR_V1_ shape/data
  // mismatch and unsupported attribute value.
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.Map("_TENSOR_V1_bad", [&]() {
        fbb.Vector("TENSOR_SHAPE", [&]() { fbb.Int(10); });
        fbb.Int("TENSOR_TYPE", TensorType_INT32);
        fbb.Vector("TENSOR_DATA", [&]() {
          fbb.Int(1);
          fbb.Int(2);
        });
      });
      fbb.Null("null_entry");
    });
    fbb.Finish();

    BuiltinOptions2Union opts_union;
    StableHLOCompositeOptionsT comp_opts;
    comp_opts.name = "comp";
    comp_opts.composite_attributes = fbb.GetBuffer();
    opts_union.Set(std::move(comp_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    auto dict = mlir::dyn_cast_or_null<mlir::vhlo::DictionaryV1Attr>(
        FindAttr(attrs, "composite_attributes"));
    ASSERT_NE(dict, nullptr);
    EXPECT_TRUE(dict.getValue().empty());
  }
}

TEST(FlatBufferOperatorReadersTest,
     RejectsDuplicateKeysAndCollidingAttributesInFlexBuffers) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::TFL::TensorFlowLiteDialect,
                      mlir::stablehlo::StablehloDialect,
                      mlir::vhlo::VhloDialect>();
  mlir::Builder builder(&context);

  // 1. Duplicate keys in FullyConnectedOptions.quant_spec are rejected before
  // DictionaryAttr construction.
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.Int("dup", 1);
      fbb.Int("dup", 2);
    });
    fbb.Finish();

    BuiltinOptionsUnion opts_union;
    FullyConnectedOptionsT fc_opts;
    fc_opts.quant_spec = fbb.GetBuffer();
    opts_union.Set(std::move(fc_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptionsToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(FindAttr(attrs, "tfl.quant_spec"), nullptr);
  }

  // 2. StablehloCustomCallOptions.custom_attributes cannot duplicate fixed
  // attributes like call_target_name or inject reserved api_version.
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.String("call_target_name", "override");
      fbb.String("api_version", "bad");
      fbb.Bool("my_flag", true);
    });
    fbb.Finish();

    BuiltinOptions2Union opts_union;
    StablehloCustomCallOptionsT cc_opts;
    cc_opts.call_target_name = "target";
    cc_opts.api_version = 9999;
    cc_opts.custom_attributes = fbb.GetBuffer();
    opts_union.Set(std::move(cc_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);

    int call_target_count = 0;
    for (const mlir::NamedAttribute& attr : attrs) {
      if (attr.getName().getValue() == "call_target_name") {
        ++call_target_count;
        auto val = mlir::dyn_cast<mlir::vhlo::StringV1Attr>(attr.getValue());
        ASSERT_NE(val, nullptr);
        EXPECT_EQ(val.getValue(), "target");
      }
    }
    EXPECT_EQ(call_target_count, 1);
    EXPECT_EQ(FindAttr(attrs, "api_version"), nullptr);
    EXPECT_NE(FindAttr(attrs, "my_flag"), nullptr);
  }

  // 3. StableHLOCompositeOptions deduplicates names that collide after
  // stripping the _TENSOR_V1_ prefix and skips bare `_TENSOR_V1_` keys.
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.Int("foo", 7);
      fbb.Map("_TENSOR_V1_foo", [&]() {
        fbb.Vector("TENSOR_SHAPE", [&]() { fbb.Int(1); });
        fbb.Int("TENSOR_TYPE", TensorType_INT32);
        fbb.Vector("TENSOR_DATA", [&]() { fbb.Int(42); });
      });
      fbb.Map("_TENSOR_V1_", [&]() {
        fbb.Vector("TENSOR_SHAPE", [&]() { fbb.Int(1); });
        fbb.Int("TENSOR_TYPE", TensorType_INT32);
        fbb.Vector("TENSOR_DATA", [&]() { fbb.Int(1); });
      });
    });
    fbb.Finish();

    BuiltinOptions2Union opts_union;
    StableHLOCompositeOptionsT comp_opts;
    comp_opts.name = "comp";
    comp_opts.composite_attributes = fbb.GetBuffer();
    opts_union.Set(std::move(comp_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    auto dict = mlir::dyn_cast_or_null<mlir::vhlo::DictionaryV1Attr>(
        FindAttr(attrs, "composite_attributes"));
    ASSERT_NE(dict, nullptr);
    EXPECT_EQ(dict.getValue().size(), 1);
  }

  // 4. Empty FlexBuffer map keys are rejected before NamedAttribute creation.
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() { fbb.Int("", 1); });
    fbb.Finish();

    BuiltinOptionsUnion opts_union;
    FullyConnectedOptionsT fc_opts;
    fc_opts.quant_spec = fbb.GetBuffer();
    opts_union.Set(std::move(fc_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptionsToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(FindAttr(attrs, "tfl.quant_spec"), nullptr);
  }
}

TEST(FlatBufferOperatorReadersTest, HandlesMismatchedVectorSizesAndBadEnums) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::TFL::TensorFlowLiteDialect,
                      mlir::stablehlo::StablehloDialect,
                      mlir::vhlo::VhloDialect>();
  mlir::Builder builder(&context);

  // StablehloSliceOptions with mismatched vector lengths.
  {
    BuiltinOptions2Union opts_union;
    StablehloSliceOptionsT opts;
    opts.start_indices = {0, 1};
    opts.limit_indices = {1};
    opts.strides = {1, 1, 1};
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(attrs.size(), 3);
  }

  // StablehloPadOptions with mismatched vector lengths.
  {
    BuiltinOptions2Union opts_union;
    StablehloPadOptionsT opts;
    opts.edge_padding_low = {1, 2};
    opts.edge_padding_high = {1};
    opts.interior_padding = {};
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(attrs.size(), 3);
  }

  // StablehloConvolutionOptions with odd padding size and invalid precision
  // entry (must omit precision_config rather than dropping index 0 and shifting
  // HIGHEST to index 0).
  {
    BuiltinOptions2Union opts_union;
    StablehloConvolutionOptionsT opts;
    opts.padding = {1, 2, 3};
    opts.precision_config = {static_cast<StablehloPrecisionConfig>(99),
                             StablehloPrecisionConfig_HIGHEST};
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(FindAttr(attrs, "padding"), nullptr);
    EXPECT_EQ(FindAttr(attrs, "precision_config"), nullptr);
    EXPECT_NE(FindAttr(attrs, "window_strides"), nullptr);
  }

  // StablehloDotGeneralOptions with valid vs invalid precision_config.
  {
    BuiltinOptions2Union opts_union;
    StablehloDotGeneralOptionsT opts;
    opts.precision_config = {static_cast<StablehloPrecisionConfig>(99),
                             StablehloPrecisionConfig_HIGHEST};
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_EQ(FindAttr(attrs, "precision_config"), nullptr);
  }
  {
    BuiltinOptions2Union opts_union;
    StablehloDotGeneralOptionsT opts;
    opts.precision_config = {StablehloPrecisionConfig_DEFAULT,
                             StablehloPrecisionConfig_HIGHEST};
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    auto precision = mlir::dyn_cast_or_null<mlir::vhlo::ArrayV1Attr>(
        FindAttr(attrs, "precision_config"));
    ASSERT_NE(precision, nullptr);
    EXPECT_EQ(precision.getValue().size(), 2);
  }

  // StablehloCompareOptions with invalid enum values.
  {
    BuiltinOptions2Union opts_union;
    StablehloCompareOptionsT opts;
    opts.comparison_direction = static_cast<StablehloComparisonDirection>(99);
    opts.compare_type = static_cast<StablehloComparisonType>(99);
    opts_union.Set(std::move(opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    EXPECT_TRUE(attrs.empty());
  }
}

TEST(FlatBufferOperatorReadersTest, DecodesValidFlexBuffersInOptions) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::TFL::TensorFlowLiteDialect,
                      mlir::stablehlo::StablehloDialect,
                      mlir::vhlo::VhloDialect>();
  mlir::Builder builder(&context);

  // Valid FullyConnectedOptions.quant_spec map.
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.String("spec", "int4_drq");
      fbb.Bool("flag", true);
      fbb.Int("bits", 4);
      fbb.Float("scale", 1.5f);
    });
    fbb.Finish();

    BuiltinOptionsUnion opts_union;
    FullyConnectedOptionsT fc_opts;
    fc_opts.quant_spec = fbb.GetBuffer();
    opts_union.Set(std::move(fc_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptionsToAttributes(opts_union, builder, attrs);
    bool found_quant_spec = false;
    for (const auto& attr : attrs) {
      if (attr.getName().getValue() == "tfl.quant_spec") {
        auto dict = mlir::dyn_cast<mlir::DictionaryAttr>(attr.getValue());
        ASSERT_NE(dict, nullptr);
        EXPECT_EQ(dict.size(), 4);
        found_quant_spec = true;
      }
    }
    EXPECT_TRUE(found_quant_spec);
  }

  // Valid StableHLOCompositeOptions with _TENSOR_V1_ map and scalar attrs.
  {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      fbb.Int("k", 7);
      fbb.Map("_TENSOR_V1_weights", [&]() {
        fbb.Vector("TENSOR_SHAPE", [&]() { fbb.Int(2); });
        fbb.Int("TENSOR_TYPE", TensorType_INT32);
        fbb.Vector("TENSOR_DATA", [&]() {
          fbb.Int(10);
          fbb.Int(20);
        });
      });
    });
    fbb.Finish();

    BuiltinOptions2Union opts_union;
    StableHLOCompositeOptionsT comp_opts;
    comp_opts.name = "comp";
    comp_opts.composite_attributes = fbb.GetBuffer();
    opts_union.Set(std::move(comp_opts));
    llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
    mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);
    bool found_composite_attrs = false;
    for (const auto& attr : attrs) {
      if (attr.getName().getValue() == "composite_attributes") {
        auto dict =
            mlir::dyn_cast<mlir::vhlo::DictionaryV1Attr>(attr.getValue());
        ASSERT_NE(dict, nullptr);
        EXPECT_EQ(dict.getValue().size(), 2);
        bool found_weights_tensor = false;
        for (const auto& [k, v] : dict.getValue()) {
          auto k_str = mlir::dyn_cast<mlir::vhlo::StringV1Attr>(k);
          if (k_str && k_str.getValue() == "weights") {
            EXPECT_TRUE(mlir::isa<mlir::vhlo::TensorV1Attr>(v));
            found_weights_tensor = true;
          }
        }
        EXPECT_TRUE(found_weights_tensor);
        found_composite_attrs = true;
      }
    }
    EXPECT_TRUE(found_composite_attrs);
  }
}

TEST(FlatBufferImportTest, RejectsVhloCaseWithInsufficientOperands) {
  ModelT model = MakeBaseModel();
  auto branch = std::make_unique<SubGraphT>();
  branch->name = "branch0";
  branch->tensors.push_back(MakeFloatTensor("a", {1}));
  branch->tensors.push_back(MakeFloatTensor("b", {1}));
  branch->inputs = {0, 1};
  branch->outputs = {0};
  model.subgraphs.push_back(std::move(branch));

  model.operator_codes.push_back(
      MakeBuiltinOpCode(BuiltinOperator_STABLEHLO_CASE));
  auto& sg = *model.subgraphs[0];
  sg.tensors.push_back(MakeFloatTensor("idx", {1}));
  sg.tensors.push_back(MakeFloatTensor("out", {1}));
  sg.inputs = {0};
  sg.outputs = {1};
  auto op = std::make_unique<OperatorT>();
  op->opcode_index = 0;
  // Only 1 operand, while branch expects 2 extra arguments.
  op->inputs = {0};
  op->outputs = {1};
  StablehloCaseOptionsT opts;
  opts.branch_subgraph_indices = {1};
  op->builtin_options_2.Set(std::move(opts));
  sg.operators.push_back(std::move(op));

  mlir::MLIRContext context;
  std::string diag;
  EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                        /*trailing_bytes=*/"", &diag)
                .get(),
            nullptr);
  EXPECT_THAT(diag, HasSubstr("Insufficient operands on vhlo.case_v1"));
}

TEST(FlatBufferImportTest, ValidatesControlEdgeOperatorIndices) {
  auto make_two_op_model = [](const ControlEdges& edges) {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(MakeCustomOpCode("custom_op"));
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("in", {1}));
    sg.tensors.push_back(MakeFloatTensor("mid", {1}));
    sg.tensors.push_back(MakeFloatTensor("out", {1}));
    sg.inputs = {0};
    sg.outputs = {2};
    auto op0 = std::make_unique<OperatorT>();
    op0->opcode_index = 0;
    op0->inputs = {0};
    op0->outputs = {1};
    sg.operators.push_back(std::move(op0));
    auto op1 = std::make_unique<OperatorT>();
    op1->opcode_index = 0;
    op1->inputs = {1};
    op1->outputs = {2};
    sg.operators.push_back(std::move(op1));

    ModelControlDependencies deps = {edges};
    std::string serialized_deps = SerializeModelControlDependencies(deps);
    auto buf = std::make_unique<BufferT>();
    buf->data.assign(serialized_deps.begin(), serialized_deps.end());
    model.buffers.push_back(std::move(buf));

    auto meta = std::make_unique<MetadataT>();
    meta->name = "model_control_dependencies";
    meta->buffer = 1;
    model.metadata.push_back(std::move(meta));
    return model;
  };

  // Positive control: valid edge (0 -> 1).
  {
    mlir::MLIRContext context;
    EXPECT_NE(ImportModel(make_two_op_model({{0, 1}}), context).get(), nullptr);
  }

  // Invalid edges: DenseMap<int> sentinel keys (INT_MAX, INT_MIN), negative,
  // and out-of-range operator indices.
  const std::vector<std::pair<int32_t, int32_t>> bad_edges = {
      {std::numeric_limits<int32_t>::max(), 0},
      {0, std::numeric_limits<int32_t>::max()},
      {std::numeric_limits<int32_t>::min(), 0},
      {0, std::numeric_limits<int32_t>::min()},
      {-1, 0},
      {0, 2},
      {5, 1},
  };
  for (const auto& [from, to] : bad_edges) {
    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(make_two_op_model({{from, to}}), context,
                          /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr)
        << "edge (" << from << " -> " << to << ")";
    EXPECT_THAT(diag, HasSubstr("Invalid control edge operator index"));
  }
}

TEST(FlatBufferOperatorReadersTest,
     SkipsNestedMapsAndNonNumericTensorElementsInCompositeAttrs) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::TFL::TensorFlowLiteDialect,
                      mlir::stablehlo::StablehloDialect,
                      mlir::vhlo::VhloDialect>();
  mlir::Builder builder(&context);

  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    // Nested map inside a vector must be skipped rather than flattened.
    fbb.Vector("arr", [&]() {
      fbb.Int(5);
      fbb.Map([&]() { fbb.Int("nested", 1); });
    });
    // Non-numeric TENSOR_SHAPE entry ("foo") must be rejected.
    fbb.Map("_TENSOR_V1_bad_shape", [&]() {
      fbb.Vector("TENSOR_SHAPE", [&]() { fbb.String("foo"); });
      fbb.Int("TENSOR_TYPE", TensorType_INT32);
      fbb.Vector("TENSOR_DATA", [&]() {});
    });
    // Out-of-range INT32 TENSOR_DATA entry must be rejected.
    fbb.Map("_TENSOR_V1_bad_i32", [&]() {
      fbb.Vector("TENSOR_SHAPE", [&]() { fbb.Int(1); });
      fbb.Int("TENSOR_TYPE", TensorType_INT32);
      fbb.Vector("TENSOR_DATA", [&]() { fbb.Int(int64_t{1} << 40); });
    });
    // Non-float FLOAT32 TENSOR_DATA entry must be rejected.
    fbb.Map("_TENSOR_V1_bad_f32", [&]() {
      fbb.Vector("TENSOR_SHAPE", [&]() { fbb.Int(1); });
      fbb.Int("TENSOR_TYPE", TensorType_FLOAT32);
      fbb.Vector("TENSOR_DATA", [&]() { fbb.String("not_a_float"); });
    });
  });
  fbb.Finish();

  BuiltinOptions2Union opts_union;
  StableHLOCompositeOptionsT comp_opts;
  comp_opts.name = "comp";
  comp_opts.composite_attributes = fbb.GetBuffer();
  opts_union.Set(std::move(comp_opts));
  llvm::SmallVector<mlir::NamedAttribute, 4> attrs;
  mlir::BuiltinOptions2ToAttributes(opts_union, builder, attrs);

  auto dict = mlir::dyn_cast_or_null<mlir::vhlo::DictionaryV1Attr>(
      FindAttr(attrs, "composite_attributes"));
  ASSERT_NE(dict, nullptr);
  ASSERT_EQ(dict.getValue().size(), 1);
  auto key = mlir::dyn_cast<mlir::vhlo::StringV1Attr>(dict.getValue()[0].first);
  ASSERT_NE(key, nullptr);
  EXPECT_EQ(key.getValue(), "arr");
  auto arr = mlir::dyn_cast<mlir::vhlo::ArrayV1Attr>(dict.getValue()[0].second);
  ASSERT_NE(arr, nullptr);
  EXPECT_EQ(arr.getValue().size(), 1);
}

TEST(FlatBufferImportTest, RejectsInvalidVariableAndOverflowingConstantShapes) {
  // Dynamic-shape variable constant.
  {
    ModelT model = MakeBaseModel();
    auto tensor = MakeFloatTensor("var_dyn", {1, 2});
    tensor->shape_signature = {-1, 2};
    tensor->is_variable = true;
    model.subgraphs[0]->tensors.push_back(std::move(tensor));
    model.subgraphs[0]->outputs = {0};

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag,
                HasSubstr("Variable constant must have a valid static shape"));
  }
  // Overflowing static-shape variable constant (product > INT64_MAX).
  {
    ModelT model = MakeBaseModel();
    auto tensor = MakeFloatTensor("var_ovf", {2147483647, 2147483647, 3});
    tensor->is_variable = true;
    model.subgraphs[0]->tensors.push_back(std::move(tensor));
    model.subgraphs[0]->outputs = {0};

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag,
                HasSubstr("Variable constant must have a valid static shape"));
  }
  // Unsupported variable element type (STRING).
  {
    ModelT model = MakeBaseModel();
    auto tensor = std::make_unique<TensorT>();
    tensor->name = "var_str";
    tensor->shape = {1};
    tensor->type = TensorType_STRING;
    tensor->is_variable = true;
    model.subgraphs[0]->tensors.push_back(std::move(tensor));
    model.subgraphs[0]->outputs = {0};

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("Unsupported variable constant element type"));
  }
  // Overflowing static-shape splat string constant (product > INT64_MAX).
  {
    ModelT model = MakeBaseModel();
    auto buf = std::make_unique<BufferT>();
    buf->data = MakeStringTensorBuffer({"splat"});
    model.buffers.push_back(std::move(buf));
    auto tensor = std::make_unique<TensorT>();
    tensor->name = "str_ovf";
    tensor->shape = {2147483647, 2147483647, 3};
    tensor->type = TensorType_STRING;
    tensor->buffer = 1;
    model.subgraphs[0]->tensors.push_back(std::move(tensor));
    model.subgraphs[0]->outputs = {0};

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("String tensor buffer element count"));
  }
}

TEST(FlatBufferImportTest, RejectsSelfInliningVhloRegionCallee) {
  // vhlo.reduce_v1 in subgraph 0 pointing body_subgraph_index at subgraph 0.
  {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(
        MakeBuiltinOpCode(BuiltinOperator_STABLEHLO_REDUCE));
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("in", {1}));
    sg.tensors.push_back(MakeFloatTensor("out", {1}));
    sg.inputs = {0};
    sg.outputs = {1};
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 0;
    op->inputs = {0};
    op->outputs = {1};
    StablehloReduceOptionsT opts;
    opts.body_subgraph_index = 0;
    op->builtin_options_2.Set(std::move(opts));
    sg.operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("cannot enclose the calling VHLO op"));
  }
  // vhlo.case_v1 in subgraph 0 pointing branch_subgraph_indices at subgraph 0.
  {
    ModelT model = MakeBaseModel();
    model.operator_codes.push_back(
        MakeBuiltinOpCode(BuiltinOperator_STABLEHLO_CASE));
    auto& sg = *model.subgraphs[0];
    sg.tensors.push_back(MakeFloatTensor("idx", {1}));
    sg.tensors.push_back(MakeFloatTensor("arg", {1}));
    sg.tensors.push_back(MakeFloatTensor("out", {1}));
    sg.inputs = {0, 1};
    sg.outputs = {2};
    auto op = std::make_unique<OperatorT>();
    op->opcode_index = 0;
    op->inputs = {0, 1};
    op->outputs = {2};
    StablehloCaseOptionsT opts;
    opts.branch_subgraph_indices = {0};
    op->builtin_options_2.Set(std::move(opts));
    sg.operators.push_back(std::move(op));

    mlir::MLIRContext context;
    std::string diag;
    EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                          /*trailing_bytes=*/"", &diag)
                  .get(),
              nullptr);
    EXPECT_THAT(diag, HasSubstr("cannot enclose vhlo.case_v1"));
  }
}

TEST(FlatBufferImportTest, RejectsNegativeNestedVariantShape) {
  ModelT model = MakeBaseModel();
  auto& sg = *model.subgraphs[0];
  auto tensor = std::make_unique<TensorT>();
  tensor->name = "variant_in";
  tensor->type = TensorType_VARIANT;
  tensor->shape = {1};
  tensor->has_rank = true;
  auto nested = std::make_unique<VariantSubTypeT>();
  nested->type = TensorType_FLOAT32;
  nested->has_rank = true;
  nested->shape = {2, -2};
  tensor->variant_tensors.push_back(std::move(nested));
  sg.tensors.push_back(std::move(tensor));
  sg.inputs = {0};

  mlir::MLIRContext context;
  std::string diag;
  EXPECT_EQ(ImportModel(model, context, /*disable_vhlo_to_stablehlo=*/true,
                        /*trailing_bytes=*/"", &diag)
                .get(),
            nullptr);
  EXPECT_THAT(diag, HasSubstr("must be >= -1"));
}

// Encodes `values` as little-endian IEEE 754 float16 bytes.
std::vector<uint8_t> EncodeFloat16(const std::vector<float>& values) {
  std::vector<uint8_t> bytes;
  bytes.reserve(values.size() * sizeof(uint16_t));
  for (float value : values) {
    const Eigen::half h(value);
    const uint16_t bits = Eigen::numext::bit_cast<uint16_t>(h);
    bytes.push_back(static_cast<uint8_t>(bits & 0xff));
    bytes.push_back(static_cast<uint8_t>((bits >> 8) & 0xff));
  }
  return bytes;
}

// Encodes `values` as little-endian int32 bytes.
std::vector<uint8_t> EncodeInt32(const std::vector<int32_t>& values) {
  std::vector<uint8_t> bytes;
  bytes.reserve(values.size() * sizeof(uint32_t));
  for (int32_t value : values) {
    const uint32_t bits = static_cast<uint32_t>(value);
    for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
      bytes.push_back(static_cast<uint8_t>((bits >> (byte_idx * 8)) & 0xff));
    }
  }
  return bytes;
}

bool HasNonNegativeDims(const std::vector<int32_t>& shape) {
  for (int32_t dim : shape) {
    if (dim < 0) return false;
  }
  return true;
}

int64_t NumElements(const std::vector<int32_t>& shape) {
  int64_t count = 1;
  for (int32_t dim : shape) {
    count *= dim;
  }
  return count;
}

// Allocates a valid packed integer buffer for `type` and `shape`.
std::vector<uint8_t> MakeFilledIntBuffer(TensorType type,
                                         const std::vector<int32_t>& shape) {
  const int64_t elems = NumElements(shape);
  size_t num_bytes = 0;
  switch (type) {
    case TensorType_INT2:
      num_bytes = static_cast<size_t>((elems + 3) / 4);
      break;
    case TensorType_INT4:
    case TensorType_UINT4:
      num_bytes = static_cast<size_t>((elems + 1) / 2);
      break;
    case TensorType_INT8:
      num_bytes = static_cast<size_t>(elems);
      break;
    default:
      LOG(FATAL) << "Unsupported integer tensor type: "
                 << static_cast<int>(type);
  }
  return std::vector<uint8_t>(num_bytes, 0x11);
}

uint32_t AddBuffer(ModelT& model, std::vector<uint8_t> data) {
  const uint32_t idx = static_cast<uint32_t>(model.buffers.size());
  auto buf = std::make_unique<BufferT>();
  buf->data = std::move(data);
  model.buffers.push_back(std::move(buf));
  return idx;
}

struct BufferOffsetOverride {
  uint64_t offset = 0;
  uint64_t size = 0;
};

uint32_t AddOffsetBuffer(ModelT& model, BufferOffsetOverride range) {
  const uint32_t idx = static_cast<uint32_t>(model.buffers.size());
  auto buf = std::make_unique<BufferT>();
  buf->offset = range.offset;
  buf->size = range.size;
  model.buffers.push_back(std::move(buf));
  return idx;
}

std::unique_ptr<OperatorCodeT> MakeOpCode(BuiltinOperator code,
                                          int32_t version = 1,
                                          std::string custom_code = "") {
  auto op_code = std::make_unique<OperatorCodeT>();
  op_code->deprecated_builtin_code = static_cast<int8_t>(code);
  op_code->builtin_code = code;
  op_code->version = version;
  op_code->custom_code = std::move(custom_code);
  return op_code;
}

std::unique_ptr<TensorT> MakeTensor(std::string name, TensorType type,
                                    std::vector<int32_t> shape,
                                    uint32_t buffer = 0, bool has_rank = true) {
  auto tensor = std::make_unique<TensorT>();
  tensor->name = std::move(name);
  tensor->type = type;
  tensor->shape = std::move(shape);
  tensor->buffer = buffer;
  tensor->has_rank = has_rank;
  return tensor;
}

std::unique_ptr<QuantizationParametersT> MakeBlockwiseQuant(
    int32_t scales_idx, int32_t zero_points_idx, int32_t block_size,
    std::vector<int32_t> block_shape = {},
    bool add_stale_affine_params = false) {
  auto quant = std::make_unique<QuantizationParametersT>();
  if (add_stale_affine_params) {
    quant->scale = {0.25f};
    quant->zero_point = {3};
  }
  BlockwiseQuantizationT blockwise;
  blockwise.scales = scales_idx;
  blockwise.zero_points = zero_points_idx;
  blockwise.block_size = block_size;
  blockwise.block_shape = std::move(block_shape);
  quant->details.Set(std::move(blockwise));
  return quant;
}

std::vector<float> ResolveScalesValues(const std::vector<int32_t>& scales_shape,
                                       const std::vector<float>& values) {
  if (!values.empty()) return values;
  return std::vector<float>(static_cast<size_t>(NumElements(scales_shape)),
                            0.5f);
}

struct BlockwiseConstModelSpec {
  std::vector<int32_t> weight_shape;
  std::vector<int32_t> weight_shape_signature;
  TensorType weight_type = TensorType_INT4;
  std::optional<std::vector<uint8_t>> weight_buffer_override;
  std::vector<int32_t> scales_shape;
  std::vector<float> scales_values;
  std::optional<BufferOffsetOverride> scales_buffer_offset;
  std::vector<int32_t> zero_points_shape;
  std::vector<int32_t> zero_points_values;
  int32_t block_size = 64;
  std::vector<int32_t> block_shape;
  bool is_variable = false;
  bool is_sparse = false;
  bool add_stale_affine_params = false;
  bool use_fully_connected = false;
  bool use_external_buffer = false;
  bool direct_subgraph_output = false;
};

// Builds a TFLite model containing a blockwise-quantized constant tensor
// configured by `spec` (either consumed by Dequantize/FullyConnected or
// returned directly as the subgraph output).
std::string BuildBlockwiseConstModel(const BlockwiseConstModelSpec& spec) {
  ModelT model;
  model.version = 3;
  // Buffer 0 is the sentinel empty buffer.
  model.buffers.push_back(std::make_unique<BufferT>());

  auto subgraph = std::make_unique<SubGraphT>();
  subgraph->name = "main";

  const std::vector<int32_t>& effective_weight_shape =
      (!spec.weight_shape_signature.empty() &&
       HasNonNegativeDims(spec.weight_shape_signature))
          ? spec.weight_shape_signature
          : spec.weight_shape;

  int32_t input_tensor_idx = -1;
  if (spec.use_fully_connected) {
    input_tensor_idx = static_cast<int32_t>(subgraph->tensors.size());
    subgraph->tensors.push_back(MakeTensor("input", TensorType_FLOAT32,
                                           {1, effective_weight_shape.back()}));
  }

  const int32_t scales_tensor_idx =
      static_cast<int32_t>(subgraph->tensors.size());
  const uint32_t scales_buffer_idx =
      spec.scales_buffer_offset.has_value()
          ? AddOffsetBuffer(model, *spec.scales_buffer_offset)
          : AddBuffer(model, EncodeFloat16(ResolveScalesValues(
                                 spec.scales_shape, spec.scales_values)));
  subgraph->tensors.push_back(MakeTensor("weight_scales", TensorType_FLOAT16,
                                         spec.scales_shape, scales_buffer_idx));

  int32_t zero_points_tensor_idx = -1;
  if (!spec.zero_points_shape.empty()) {
    zero_points_tensor_idx = static_cast<int32_t>(subgraph->tensors.size());
    subgraph->tensors.push_back(MakeTensor(
        "weight_zero_points", TensorType_INT32, spec.zero_points_shape,
        AddBuffer(model, EncodeInt32(spec.zero_points_values))));
  }

  const int32_t weight_tensor_idx =
      static_cast<int32_t>(subgraph->tensors.size());
  uint32_t weight_buffer_idx = 0;
  if (spec.weight_buffer_override.has_value()) {
    weight_buffer_idx = AddBuffer(model, *spec.weight_buffer_override);
  } else if (!spec.is_variable && !spec.use_external_buffer) {
    weight_buffer_idx = AddBuffer(
        model, MakeFilledIntBuffer(spec.weight_type, effective_weight_shape));
  }
  auto weight = MakeTensor("weight", spec.weight_type, spec.weight_shape,
                           weight_buffer_idx);
  weight->shape_signature = spec.weight_shape_signature;
  weight->is_variable = spec.is_variable;
  if (spec.is_sparse) {
    weight->sparsity = std::make_unique<SparsityParametersT>();
  }
  if (spec.use_external_buffer) {
    auto group = std::make_unique<ExternalBufferGroupT>();
    group->name = "weights.bin";
    model.external_buffer_groups.push_back(std::move(group));

    auto ext_buf = std::make_unique<ExternalBufferT>();
    ext_buf->id = 1;
    ext_buf->group = 0;
    ext_buf->offset = 64;
    ext_buf->length = 128;
    ext_buf->packing = "none";
    model.external_buffers.push_back(std::move(ext_buf));
    weight->external_buffer = 1;
  }
  weight->quantization = MakeBlockwiseQuant(
      scales_tensor_idx, zero_points_tensor_idx, spec.block_size,
      spec.block_shape, spec.add_stale_affine_params);
  subgraph->tensors.push_back(std::move(weight));

  if (spec.direct_subgraph_output) {
    subgraph->outputs = {weight_tensor_idx};
    model.subgraphs.push_back(std::move(subgraph));
    return SerializeModel(model);
  }

  model.operator_codes.push_back(
      spec.use_fully_connected
          ? MakeOpCode(BuiltinOperator_FULLY_CONNECTED, /*version=*/6)
          : MakeOpCode(BuiltinOperator_DEQUANTIZE, /*version=*/1));

  const int32_t output_tensor_idx =
      static_cast<int32_t>(subgraph->tensors.size());
  std::vector<int32_t> output_shape =
      spec.use_fully_connected
          ? std::vector<int32_t>{1, effective_weight_shape.front()}
          : effective_weight_shape;
  subgraph->tensors.push_back(
      MakeTensor("output", TensorType_FLOAT32, std::move(output_shape)));

  auto op = std::make_unique<OperatorT>();
  op->opcode_index = 0;
  if (spec.use_fully_connected) {
    op->inputs = {input_tensor_idx, weight_tensor_idx, -1};
    FullyConnectedOptionsT fc_opts;
    fc_opts.asymmetric_quantize_inputs = true;
    op->builtin_options.Set(std::move(fc_opts));
    subgraph->inputs = {input_tensor_idx};
  } else {
    op->inputs = {weight_tensor_idx};
  }
  op->outputs = {output_tensor_idx};
  subgraph->operators.push_back(std::move(op));
  subgraph->outputs = {output_tensor_idx};

  model.subgraphs.push_back(std::move(subgraph));
  return SerializeModel(model);
}

struct FunctionIoModelSpec {
  std::vector<int32_t> tensor_shape;
  std::vector<int32_t> tensor_shape_signature;
  bool has_rank = true;
  std::vector<int32_t> scales_shape;
  std::vector<float> scales_values;
  int32_t block_size = 64;
  std::vector<int32_t> block_shape;
};

// Builds a model with a single custom pass-through op whose input and output
// tensors share the blockwise quantization settings in `spec`.
std::string BuildBlockwiseFunctionIoModel(const FunctionIoModelSpec& spec) {
  ModelT model;
  model.version = 3;
  model.buffers.push_back(std::make_unique<BufferT>());
  const uint32_t scales_buf_idx =
      AddBuffer(model, EncodeFloat16(ResolveScalesValues(spec.scales_shape,
                                                         spec.scales_values)));
  model.operator_codes.push_back(MakeOpCode(
      BuiltinOperator_CUSTOM, /*version=*/1, "test.blockwise_identity"));

  auto subgraph = std::make_unique<SubGraphT>();
  subgraph->name = "main";
  subgraph->tensors.push_back(MakeTensor("scales", TensorType_FLOAT16,
                                         spec.scales_shape, scales_buf_idx));

  auto make_io_tensor = [&](std::string name) {
    auto tensor = MakeTensor(std::move(name), TensorType_INT4,
                             spec.tensor_shape, /*buffer=*/0, spec.has_rank);
    tensor->shape_signature = spec.tensor_shape_signature;
    tensor->quantization = MakeBlockwiseQuant(
        /*scales_idx=*/0, /*zero_points_idx=*/-1, spec.block_size,
        spec.block_shape);
    return tensor;
  };
  subgraph->tensors.push_back(make_io_tensor("arg0"));
  subgraph->tensors.push_back(make_io_tensor("out0"));

  auto op = std::make_unique<OperatorT>();
  op->opcode_index = 0;
  op->inputs = {1};
  op->outputs = {2};
  subgraph->operators.push_back(std::move(op));
  subgraph->inputs = {1};
  subgraph->outputs = {2};
  model.subgraphs.push_back(std::move(subgraph));
  return SerializeModel(model);
}

struct ImportResult {
  mlir::OwningOpRef<mlir::ModuleOp> module;
  absl::Status status;
};

// Imports `flatbuffer` into MLIR and runs `mlir::verify` on success, returning
// the captured diagnostics status alongside the owning module.
ImportResult ImportBlockwiseModel(const std::string& flatbuffer,
                                  mlir::MLIRContext& context,
                                  bool use_external_constant = false) {
  mlir::TFL::DiagnosticStatusHandler diag_handler(&context);
  mlir::OwningOpRef<mlir::ModuleOp> module =
      FlatBufferToMlir(flatbuffer, &context, mlir::UnknownLoc::get(&context),
                       use_external_constant);
  if (module && mlir::failed(mlir::verify(*module))) {
    return {nullptr, diag_handler.ConsumeStatus()};
  }
  return {std::move(module), diag_handler.ConsumeStatus()};
}

struct BlockwiseTypeParts {
  mlir::RankedTensorType ranked_type = nullptr;
  mlir::TFL::BlockwiseQuantType quant_type = nullptr;
};

BlockwiseTypeParts ExtractBlockwiseType(mlir::Type type) {
  if (!type) return {};
  auto ranked = mlir::dyn_cast<mlir::RankedTensorType>(type);
  if (!ranked) return {};
  return {ranked, mlir::dyn_cast<mlir::TFL::BlockwiseQuantType>(
                      ranked.getElementType())};
}

std::vector<float> ExtractFloatValues(mlir::ElementsAttr attr) {
  std::vector<float> result;
  for (const llvm::APFloat& val : attr.getValues<llvm::APFloat>()) {
    result.push_back(val.convertToFloat());
  }
  return result;
}

std::vector<int64_t> ExtractIntValues(mlir::ElementsAttr attr) {
  std::vector<int64_t> result;
  for (const llvm::APInt& val : attr.getValues<llvm::APInt>()) {
    result.push_back(val.getSExtValue());
  }
  return result;
}

mlir::FunctionType GetMainFunctionType(mlir::ModuleOp module) {
  mlir::func::FuncOp main_fn = module.lookupSymbol<mlir::func::FuncOp>("main");
  return main_fn ? main_fn.getFunctionType() : nullptr;
}

// Finds the sole op of type `OpT` in `@main`, or returns nullptr if zero or
// more than one match exists.
template <typename OpT>
OpT FindSingleOp(mlir::ModuleOp module) {
  mlir::func::FuncOp main_fn = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main_fn) return nullptr;
  OpT found = nullptr;
  int count = 0;
  main_fn.walk([&](OpT op) {
    found = op;
    ++count;
  });
  return count == 1 ? found : nullptr;
}

template <typename OpT>
BlockwiseTypeParts FindSingleOpBlockwiseType(mlir::ModuleOp module) {
  OpT op = FindSingleOp<OpT>(module);
  return op ? ExtractBlockwiseType(op.getResult().getType())
            : BlockwiseTypeParts{};
}

struct BlockwiseShapeCase {
  std::string name;
  BlockwiseConstModelSpec spec;
  std::vector<int64_t> expected_tensor_shape;
  std::vector<int64_t> expected_block_shape;
  std::vector<int64_t> expected_scales_shape;
  bool expected_unsigned = false;
};

class FlatBufferImportBlockwiseShapeTest
    : public ::testing::TestWithParam<BlockwiseShapeCase> {};

TEST_P(FlatBufferImportBlockwiseShapeTest, ImportsExpectedBlockwiseType) {
  const BlockwiseShapeCase& param = GetParam();
  mlir::MLIRContext context;
  ImportResult imported =
      ImportBlockwiseModel(BuildBlockwiseConstModel(param.spec), context);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  BlockwiseTypeParts parts =
      FindSingleOpBlockwiseType<mlir::TFL::QConstOp>(*imported.module);
  ASSERT_NE(parts.quant_type, nullptr);
  if (!param.expected_tensor_shape.empty()) {
    EXPECT_THAT(parts.ranked_type.getShape(),
                ElementsAreArray(param.expected_tensor_shape));
  }
  if (param.expected_unsigned) {
    EXPECT_TRUE(parts.quant_type.getStorageType().isUnsignedInteger(4));
  } else {
    EXPECT_TRUE(parts.quant_type.getStorageType().isSignlessInteger(4));
  }
  EXPECT_THAT(parts.quant_type.getBlockShape(),
              ElementsAreArray(param.expected_block_shape));
  EXPECT_THAT(parts.quant_type.getScales().getShapedType().getShape(),
              ElementsAreArray(param.expected_scales_shape));
}

INSTANTIATE_TEST_SUITE_P(
    BlockwiseShapes, FlatBufferImportBlockwiseShapeTest,
    ::testing::Values(
        BlockwiseShapeCase{
            .name = "Uint4Storage",
            .spec = {.weight_shape = {2, 128},
                     .weight_type = TensorType_UINT4,
                     .scales_shape = {2, 2},
                     .block_size = 64},
            .expected_block_shape = {1, 64},
            .expected_scales_shape = {2, 2},
            .expected_unsigned = true,
        },
        BlockwiseShapeCase{
            .name = "ShapeSignatureAlignedWithScales",
            .spec = {.weight_shape = {2, 128},
                     .weight_shape_signature = {4, 128},
                     .weight_type = TensorType_INT4,
                     .scales_shape = {4, 2},
                     .block_size = 64},
            .expected_tensor_shape = {4, 128},
            .expected_block_shape = {1, 64},
            .expected_scales_shape = {4, 2},
        },
        BlockwiseShapeCase{
            .name = "PrecedenceOverStaleAffineFields",
            .spec = {.weight_shape = {2, 128},
                     .weight_type = TensorType_INT4,
                     .scales_shape = {2, 2},
                     .block_size = 64,
                     .add_stale_affine_params = true},
            .expected_block_shape = {1, 64},
            .expected_scales_shape = {2, 2},
        }),
    [](const ::testing::TestParamInfo<BlockwiseShapeCase>& info) {
      return info.param.name;
    });

TEST(FlatBufferImportBlockwiseTest, ImportsV1BlockwiseInt4Constant) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseConstModel({.weight_shape = {2, 128},
                                .weight_type = TensorType_INT4,
                                .scales_shape = {2, 2},
                                .scales_values = {0.5f, 1.0f, 1.5f, 2.0f},
                                .block_size = 64,
                                .use_fully_connected = true}),
      context);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  BlockwiseTypeParts parts =
      FindSingleOpBlockwiseType<mlir::TFL::QConstOp>(*imported.module);
  ASSERT_NE(parts.quant_type, nullptr);
  EXPECT_THAT(parts.ranked_type.getShape(), ElementsAre(2, 128));
  EXPECT_TRUE(parts.quant_type.getStorageType().isSignlessInteger(4));
  EXPECT_TRUE(parts.quant_type.getExpressedType().isF32());
  EXPECT_THAT(parts.quant_type.getBlockShape(), ElementsAre(1, 64));
  EXPECT_TRUE(parts.quant_type.getScales().getElementType().isF16());
  EXPECT_THAT(parts.quant_type.getScales().getShapedType().getShape(),
              ElementsAre(2, 2));
  EXPECT_THAT(ExtractFloatValues(parts.quant_type.getScales()),
              Pointwise(FloatNear(1e-3f), {0.5f, 1.0f, 1.5f, 2.0f}));
  EXPECT_EQ(parts.quant_type.getZeroPoints(), nullptr);
}

TEST(FlatBufferImportBlockwiseTest,
     ImportsV1BlockwiseInt2ConstantWithZeroPoints) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseConstModel({.weight_shape = {2, 64},
                                .weight_type = TensorType_INT2,
                                .scales_shape = {2, 1},
                                .scales_values = {0.25f, 0.75f},
                                .zero_points_shape = {1, 1},
                                .zero_points_values = {-1},
                                .block_size = 64}),
      context);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  BlockwiseTypeParts parts =
      FindSingleOpBlockwiseType<mlir::TFL::QConstOp>(*imported.module);
  ASSERT_NE(parts.quant_type, nullptr);
  EXPECT_TRUE(parts.quant_type.getStorageType().isSignlessInteger(2));
  EXPECT_THAT(parts.quant_type.getBlockShape(), ElementsAre(1, 64));
  EXPECT_TRUE(parts.quant_type.getScales().getElementType().isF16());
  EXPECT_THAT(ExtractFloatValues(parts.quant_type.getScales()),
              Pointwise(FloatNear(1e-3f), {0.25f, 0.75f}));
  ASSERT_NE(parts.quant_type.getZeroPoints(), nullptr);
  EXPECT_THAT(parts.quant_type.getZeroPoints().getShapedType().getShape(),
              ElementsAre(1, 1));
  EXPECT_THAT(ExtractIntValues(parts.quant_type.getZeroPoints()),
              ElementsAre(-1));
}

TEST(FlatBufferImportBlockwiseTest,
     ImportsV1Flattened1DScalesWithFullZeroPoints) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseConstModel({.weight_shape = {2, 128},
                                .weight_type = TensorType_INT4,
                                .scales_shape = {4},
                                .scales_values = {0.25f, 0.5f, 1.0f, 1.5f},
                                .zero_points_shape = {4},
                                .zero_points_values = {-2, -1, 0, 1},
                                .block_size = 64}),
      context);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  BlockwiseTypeParts parts =
      FindSingleOpBlockwiseType<mlir::TFL::QConstOp>(*imported.module);
  ASSERT_NE(parts.quant_type, nullptr);
  EXPECT_THAT(parts.quant_type.getBlockShape(), ElementsAre(1, 64));
  EXPECT_THAT(parts.quant_type.getScales().getShapedType().getShape(),
              ElementsAre(2, 2));
  EXPECT_THAT(ExtractFloatValues(parts.quant_type.getScales()),
              Pointwise(FloatNear(1e-3f), {0.25f, 0.5f, 1.0f, 1.5f}));
  ASSERT_NE(parts.quant_type.getZeroPoints(), nullptr);
  EXPECT_THAT(parts.quant_type.getZeroPoints().getShapedType().getShape(),
              ElementsAre(2, 2));
  EXPECT_THAT(ExtractIntValues(parts.quant_type.getZeroPoints()),
              ElementsAre(-2, -1, 0, 1));
}

TEST(FlatBufferImportBlockwiseTest, ImportsV1BlockwiseFunctionIoAndOpOutput) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseFunctionIoModel({.tensor_shape = {2, 64},
                                     .scales_shape = {2, 1},
                                     .scales_values = {0.5f, 1.0f},
                                     .block_size = 64}),
      context);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  mlir::FunctionType func_type = GetMainFunctionType(*imported.module);
  ASSERT_NE(func_type, nullptr);
  ASSERT_EQ(func_type.getNumInputs(), 1);
  ASSERT_EQ(func_type.getNumResults(), 1);

  BlockwiseTypeParts in_parts = ExtractBlockwiseType(func_type.getInput(0));
  ASSERT_NE(in_parts.quant_type, nullptr);
  EXPECT_THAT(in_parts.quant_type.getBlockShape(), ElementsAre(1, 64));

  BlockwiseTypeParts out_parts = ExtractBlockwiseType(func_type.getResult(0));
  ASSERT_NE(out_parts.quant_type, nullptr);
  EXPECT_THAT(out_parts.quant_type.getBlockShape(), ElementsAre(1, 64));
}

TEST(FlatBufferImportBlockwiseTest,
     ImportsV1NonConstantFromShapeSignatureWithEmptyShape) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseFunctionIoModel({.tensor_shape = {},
                                     .tensor_shape_signature = {2, 128},
                                     .has_rank = false,
                                     .scales_shape = {2, 2},
                                     .block_size = 64}),
      context);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  mlir::FunctionType func_type = GetMainFunctionType(*imported.module);
  ASSERT_NE(func_type, nullptr);
  ASSERT_EQ(func_type.getNumInputs(), 1);
  BlockwiseTypeParts in_parts = ExtractBlockwiseType(func_type.getInput(0));
  ASSERT_NE(in_parts.quant_type, nullptr);
  EXPECT_THAT(in_parts.ranked_type.getShape(), ElementsAre(2, 128));
  EXPECT_THAT(in_parts.quant_type.getBlockShape(), ElementsAre(1, 64));
}

TEST(FlatBufferImportBlockwiseTest, ImportsV2BlockwiseDynamicFunctionIo) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseFunctionIoModel({.tensor_shape = {1, -1},
                                     .scales_shape = {1, 2},
                                     .block_size = 0,
                                     .block_shape = {1, 64}}),
      context);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  mlir::FunctionType func_type = GetMainFunctionType(*imported.module);
  ASSERT_NE(func_type, nullptr);
  ASSERT_EQ(func_type.getNumInputs(), 1);
  BlockwiseTypeParts in_parts = ExtractBlockwiseType(func_type.getInput(0));
  ASSERT_NE(in_parts.quant_type, nullptr);
  EXPECT_THAT(in_parts.ranked_type.getShape(),
              ElementsAre(1, mlir::ShapedType::kDynamic));
  EXPECT_THAT(in_parts.quant_type.getBlockShape(), ElementsAre(1, 64));
}

TEST(FlatBufferImportBlockwiseTest, ImportsV1BlockwiseExternalConstant) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseConstModel({.weight_shape = {2, 128},
                                .weight_type = TensorType_INT4,
                                .scales_shape = {2, 2},
                                .block_size = 64}),
      context, /*use_external_constant=*/true);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  BlockwiseTypeParts parts =
      FindSingleOpBlockwiseType<mlir::TFL::ExternalConstOp>(*imported.module);
  ASSERT_NE(parts.quant_type, nullptr);
  EXPECT_THAT(parts.quant_type.getBlockShape(), ElementsAre(1, 64));
}

TEST(FlatBufferImportBlockwiseTest, ImportsV1BlockwiseExternalBufferConstant) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseConstModel({.weight_shape = {2, 128},
                                .weight_type = TensorType_INT4,
                                .scales_shape = {2, 2},
                                .scales_values = {0.5f, 1.0f, 1.5f, 2.0f},
                                .block_size = 64,
                                .use_external_buffer = true}),
      context);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  mlir::TFL::ExternalConstOp ext_const =
      FindSingleOp<mlir::TFL::ExternalConstOp>(*imported.module);
  ASSERT_NE(ext_const, nullptr);
  ASSERT_TRUE(ext_const.getExternalBuffer().has_value());
  EXPECT_EQ(ext_const.getExternalBuffer()->getGroupName().getValue(),
            "weights.bin");
  BlockwiseTypeParts parts =
      ExtractBlockwiseType(ext_const.getResult().getType());
  ASSERT_NE(parts.quant_type, nullptr);
  EXPECT_THAT(parts.quant_type.getBlockShape(), ElementsAre(1, 64));
}

TEST(FlatBufferImportBlockwiseTest,
     ImportsV1BlockwiseDirectConstantSubgraphOutput) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseConstModel({.weight_shape = {2, 64},
                                .weight_type = TensorType_INT4,
                                .scales_shape = {2, 1},
                                .scales_values = {0.5f, 1.0f},
                                .block_size = 64,
                                .direct_subgraph_output = true}),
      context);
  ASSERT_NE(imported.module.get(), nullptr) << imported.status;

  BlockwiseTypeParts parts =
      FindSingleOpBlockwiseType<mlir::TFL::QConstOp>(*imported.module);
  ASSERT_NE(parts.quant_type, nullptr);
  EXPECT_THAT(parts.quant_type.getBlockShape(), ElementsAre(1, 64));
}

struct BlockwiseRejectCase {
  std::string name;
  BlockwiseConstModelSpec spec;
  std::string expected_error;
};

class FlatBufferImportBlockwiseRejectTest
    : public ::testing::TestWithParam<BlockwiseRejectCase> {};

TEST_P(FlatBufferImportBlockwiseRejectTest, RejectsInvalidModel) {
  const BlockwiseRejectCase& param = GetParam();
  mlir::MLIRContext context;
  ImportResult imported =
      ImportBlockwiseModel(BuildBlockwiseConstModel(param.spec), context);
  EXPECT_EQ(imported.module.get(), nullptr);
  EXPECT_THAT(imported.status, StatusIs(absl::StatusCode::kUnknown,
                                        HasSubstr(param.expected_error)));
}

INSTANTIATE_TEST_SUITE_P(
    InvalidBlockwiseModels, FlatBufferImportBlockwiseRejectTest,
    ::testing::Values(
        BlockwiseRejectCase{
            .name = "ZeroBlockSize",
            .spec = {.weight_shape = {2, 128},
                     .scales_shape = {2, 2},
                     .block_size = 0},
            .expected_error = "positive block_size",
        },
        BlockwiseRejectCase{
            .name = "BlockwiseVariableTensor",
            .spec = {.weight_shape = {2, 128},
                     .weight_type = TensorType_INT8,
                     .scales_shape = {2, 2},
                     .block_size = 64,
                     .is_variable = true},
            .expected_error = "requires subgraph context",
        },
        BlockwiseRejectCase{
            .name = "SparseV1Constant",
            .spec = {.weight_shape = {2, 128},
                     .weight_type = TensorType_INT8,
                     .scales_shape = {2, 2},
                     .block_size = 64,
                     .is_sparse = true},
            .expected_error = "requires subgraph context",
        },
        BlockwiseRejectCase{
            .name = "ShapeSignatureRankMismatch",
            .spec = {.weight_shape = {2, 128},
                     .weight_shape_signature = {4, 64, 1},
                     .scales_shape = {2, 2},
                     .block_size = 64},
            .expected_error = "scales rank (2) must match tensor rank (3)",
        },
        BlockwiseRejectCase{
            .name = "V1DynamicConstantShapeSignature",
            .spec = {.weight_shape = {1, 128},
                     .weight_shape_signature = {1, -1},
                     .scales_shape = {1, 2},
                     .block_size = 64},
            .expected_error = "must be statically shaped",
        },
        BlockwiseRejectCase{
            .name = "V2DynamicConstantShapeSignature",
            .spec = {.weight_shape = {1, 128},
                     .weight_shape_signature = {1, -1},
                     .scales_shape = {1, 2},
                     .block_size = 0,
                     .block_shape = {1, 64}},
            .expected_error = "must be statically shaped",
        },
        BlockwiseRejectCase{
            .name = "ConstantBufferSizeMismatch",
            .spec = {.weight_shape = {2, 128},
                     .weight_buffer_override = std::vector<uint8_t>(10, 0x11),
                     .scales_shape = {2, 2},
                     .block_size = 64},
            .expected_error =
                "constant buffer size (10 bytes) does not match expected size "
                "(128 bytes)",
        },
        BlockwiseRejectCase{
            .name = "OutOfBoundsScalesBufferOffset",
            .spec = {.weight_shape = {2, 128},
                     .scales_shape = {2, 2},
                     .scales_buffer_offset = BufferOffsetOverride{
                         .offset = 1000000, .size = 8},
                     .block_size = 64},
            .expected_error = "exceed allocation size",
        }),
    [](const ::testing::TestParamInfo<BlockwiseRejectCase>& info) {
      return info.param.name;
    });

TEST(FlatBufferImportBlockwiseTest, RejectsV1DynamicFunctionInput) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseFunctionIoModel({.tensor_shape = {1, 128},
                                     .tensor_shape_signature = {1, -1},
                                     .scales_shape = {1, 2},
                                     .block_size = 64}),
      context);
  EXPECT_EQ(imported.module.get(), nullptr);
  EXPECT_THAT(imported.status,
              StatusIs(absl::StatusCode::kUnknown,
                       HasSubstr("requires positive tensor and scales")));
}

TEST(FlatBufferImportBlockwiseTest, RejectsUnrankedBlockwiseFunctionInput) {
  mlir::MLIRContext context;
  ImportResult imported = ImportBlockwiseModel(
      BuildBlockwiseFunctionIoModel({.tensor_shape = {},
                                     .tensor_shape_signature = {},
                                     .has_rank = false,
                                     .scales_shape = {2, 2},
                                     .block_size = 64}),
      context);
  EXPECT_EQ(imported.module.get(), nullptr);
  EXPECT_THAT(imported.status, StatusIs(absl::StatusCode::kUnknown,
                                        HasSubstr("must be ranked")));
}

}  // namespace
}  // namespace tflite
