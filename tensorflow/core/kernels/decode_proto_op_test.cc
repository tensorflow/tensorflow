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

#include <cstdint>
#include <string>

#include "absl/status/status.h"
#include "tensorflow/core/framework/fake_input.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_testutil.h"
#include "tensorflow/core/kernels/ops_testutil.h"
#include "tensorflow/core/platform/test.h"

namespace tensorflow {
namespace {

class DecodeProtoOpTest : public OpsTestBase {
 protected:
  void Init(const std::string& message_type, const std::string& field,
            DataType dtype, bool sanitize = false) {
    TF_ASSERT_OK(NodeDefBuilder("op", "DecodeProtoV2")
                     .Input(FakeInput(DT_STRING))
                     .Attr("message_type", message_type)
                     .Attr("sanitize", sanitize)
                     .Attr("field_names", {field})
                     .Attr("output_types", {dtype})
                     .Finalize(node_def()));
    TF_ASSERT_OK(InitOp());
  }
};

using std::string_literals::operator""s;

TEST_F(DecodeProtoOpTest, NonRepeatedPackedFieldLastValueWins) {
  // tensorflow.TensorShapeProto has `bool unknown_rank = 3`. Tag 0x18 is that
  // field as a varint, and tag 0x1a is the same field packed.
  const std::string packed_true = "\x1a\x01\x01"s;
  const std::string packed_false = "\x1a\x01\x00"s;
  const std::string packed_empty = "\x1a\x00"s;
  const std::string unpacked_true = "\x18\x01"s;
  const std::string unpacked_false = "\x18\x00"s;
  Init("tensorflow.TensorShapeProto", "unknown_rank", DT_BOOL);
  AddInputFromArray<tstring>(
      TensorShape({5}),
      {packed_true, packed_true + packed_false, unpacked_false + packed_true,
       packed_true + unpacked_false, unpacked_true + packed_empty});
  TF_ASSERT_OK(RunOpKernel());
  test::ExpectTensorEqual<int32_t>(
      *GetOutput(0), test::AsTensor<int32_t>({1, 1, 1, 1, 1}, {5, 1}));
  test::ExpectTensorEqual<bool>(
      *GetOutput(1),
      test::AsTensor<bool>({true, false, true, false, true}, {5, 1}));
}

TEST_F(DecodeProtoOpTest, RepeatedPackedFieldAppends) {
  // tensorflow.Int64List has `repeated int64 value = 1 [packed = true]`.
  Init("tensorflow.Int64List", "value", DT_INT64);
  // Two packed runs, then one unpacked value.
  const std::string serialized = "\x0a\x02\x01\x02\x0a\x01\x03\x08\x04"s;
  AddInputFromArray<tstring>(TensorShape({1}), {serialized});
  TF_ASSERT_OK(RunOpKernel());
  test::ExpectTensorEqual<int32_t>(*GetOutput(0),
                                   test::AsTensor<int32_t>({4}, {1, 1}));
  test::ExpectTensorEqual<int64_t>(
      *GetOutput(1), test::AsTensor<int64_t>({1, 2, 3, 4}, {1, 4}));
}

TEST_F(DecodeProtoOpTest, RepeatedPackedFieldEmptyAtEnd) {
  Init("tensorflow.Int64List", "value", DT_INT64);
  // An empty packed run after the output is already full.
  const std::string serialized = "\x0a\x02\x01\x02\x0a\x00"s;
  AddInputFromArray<tstring>(TensorShape({1}), {serialized});
  TF_ASSERT_OK(RunOpKernel());
  test::ExpectTensorEqual<int32_t>(*GetOutput(0),
                                   test::AsTensor<int32_t>({2}, {1, 1}));
  test::ExpectTensorEqual<int64_t>(*GetOutput(1),
                                   test::AsTensor<int64_t>({1, 2}, {1, 2}));
}

TEST_F(DecodeProtoOpTest, UnterminatedPackedVarintInSecondMessage) {
  Init("tensorflow.Int64List", "value", DT_INT64);
  AddInputFromArray<tstring>({2}, {"\x08\x01"s, "\x0a\x01\x80"s});
  const absl::Status status = RunOpKernel();
  EXPECT_EQ(status.code(), absl::StatusCode::kDataLoss);
  EXPECT_EQ(status.message(), "Corrupt packed varint");
}

TEST_F(DecodeProtoOpTest, PackedLengthExceedsInt32Max) {
  Init("tensorflow.Int64List", "value", DT_INT64);
  // Packed field 1 with a declared length of 2^31 bytes.
  AddInputFromArray<tstring>({1}, {"\x0a\x80\x80\x80\x80\x08"s});
  const absl::Status status = RunOpKernel();
  EXPECT_EQ(status.code(), absl::StatusCode::kDataLoss);
  EXPECT_EQ(status.message(), "CollectField: Failed reading packed size");
}

TEST_F(DecodeProtoOpTest, TruncatedPackedPayload) {
  Init("tensorflow.Int64List", "value", DT_INT64);
  AddInputFromArray<tstring>({1}, {"\x0a\x02\x01"s});
  const absl::Status status = RunOpKernel();
  EXPECT_EQ(status.code(), absl::StatusCode::kDataLoss);
  EXPECT_EQ(status.message(), "ReadPackedValues: Skipping packed field failed");
}

TEST_F(DecodeProtoOpTest, SanitizePropagatesParseError) {
  Init("tensorflow.Int64List", "value", DT_INT64, /*sanitize=*/true);
  AddInputFromArray<tstring>({1}, {"\x0a\x02\x01"s});
  const absl::Status status = RunOpKernel();
  EXPECT_EQ(status.code(), absl::StatusCode::kDataLoss);
  EXPECT_EQ(status.message(), "Unable to parse binary protobuf");
}

TEST_F(DecodeProtoOpTest, EmptyBatch) {
  Init("tensorflow.Int64List", "value", DT_INT64);
  AddInputFromArray<tstring>({0}, {});
  const absl::Status status = RunOpKernel();
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(status.message(), "Bufs argument must contain at least one value");
}

TEST_F(DecodeProtoOpTest, LargeBatchPreservesMessageOrder) {
  constexpr int64_t kMessages = 65537;
  Init("tensorflow.Int64List", "value", DT_INT64);
  AddInput<tstring>({kMessages}, [](int i) {
    return i % 2 ? "\x08\x01"s : "\x08\x02\x08\x03"s;
  });
  TF_ASSERT_OK(RunOpKernel());
  ASSERT_EQ(GetOutput(0)->shape(), TensorShape({kMessages, 1}));
  ASSERT_EQ(GetOutput(1)->shape(), TensorShape({kMessages, 2}));
  auto sizes = GetOutput(0)->flat<int32_t>();
  auto values = GetOutput(1)->matrix<int64_t>();
  for (int64_t i = 0; i < kMessages; ++i) {
    ASSERT_EQ(sizes(i), i % 2 ? 1 : 2);
    ASSERT_EQ(values(i, 0), i % 2 ? 1 : 2);
    ASSERT_EQ(values(i, 1), i % 2 ? 0 : 3);
  }
}

TEST_F(DecodeProtoOpTest, PackedAndNestedFieldsInRequestedOrder) {
  TF_ASSERT_OK(
      NodeDefBuilder("op", "DecodeProtoV2")
          .Input(FakeInput(DT_STRING))
          .Attr("message_type", "tensorflow.TensorProto")
          .Attr("field_names", {"int_val", "tensor_shape", "version_number"})
          .Attr("output_types", {DT_INT32, DT_STRING, DT_INT32})
          .Finalize(node_def()));
  TF_ASSERT_OK(InitOp());
  // TensorShapeProto containing a single dimension of size 2.
  const std::string shape = "\x12\x02\x08\x02"s;
  // Packed [0, 150], then a second message with no shape or version.
  AddInputFromArray<tstring>(
      {1, 2},
      {"\x12\x04"s + shape + "\x18\x01\x3a\x03\x00\x96\x01"s, "\x3a\x01\x07"s});
  TF_ASSERT_OK(RunOpKernel());
  test::ExpectTensorEqual<int32_t>(
      *GetOutput(0), test::AsTensor<int32_t>({2, 1, 1, 1, 0, 0}, {1, 2, 3}));
  test::ExpectTensorEqual<int32_t>(
      *GetOutput(1), test::AsTensor<int32_t>({0, 150, 7, 0}, {1, 2, 2}));
  test::ExpectTensorEqual<tstring>(
      *GetOutput(2), test::AsTensor<tstring>({shape, ""}, {1, 2, 1}));
  test::ExpectTensorEqual<int32_t>(*GetOutput(3),
                                   test::AsTensor<int32_t>({1, 0}, {1, 2, 1}));
}

}  // namespace
}  // namespace tensorflow
