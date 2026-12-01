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

#include "xla/pjrt/strided_gather.h"

#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/hash/hash_testing.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "xla/pjrt/proto/strided_gather.pb.h"
#include "xla/pjrt/transpose.h"
#include "tsl/platform/protobuf.h"

namespace xla {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;

struct StridedGatherTestParam {
  StridedGather::Spec spec;
  StridedGather::Spec expected_spec;
  int64_t expected_num_chunks;
  int64_t expected_chunk_size;
  bool expected_is_identity;
  std::vector<StridedGather::Chunk> expected_chunks;

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const StridedGatherTestParam& param) {
    absl::Format(&sink,
                 "{spec: %v, expected_spec: %v, expected_num_chunks: %d, "
                 "expected_chunk_size: %d, expected_is_identity: %v, "
                 "expected_chunks: [%s]}",
                 param.spec, param.expected_spec, param.expected_num_chunks,
                 param.expected_chunk_size, param.expected_is_identity,
                 absl::StrJoin(param.expected_chunks, ", "));
  }
};

class StridedGatherTest
    : public testing::TestWithParam<StridedGatherTestParam> {};

TEST_P(StridedGatherTest, StridedGather) {
  const StridedGatherTestParam& param = GetParam();
  StridedGather gather(param.spec);

  EXPECT_EQ(gather.spec(), param.expected_spec);
  EXPECT_EQ(gather.num_chunks(), param.expected_num_chunks);
  EXPECT_EQ(gather.chunk_size(), param.expected_chunk_size);
  EXPECT_EQ(gather.IsIdentity(), param.expected_is_identity);
  EXPECT_THAT(gather.chunks(), ElementsAreArray(param.expected_chunks));

  std::vector<uint8_t> src(param.spec.src_byte_size);
  std::iota(src.begin(), src.end(), 0);

  std::vector<uint8_t> chunk_result;
  for (const StridedGather::Chunk& chunk : gather.chunks()) {
    chunk_result.insert(chunk_result.end(), src.data() + chunk.offset,
                        src.data() + chunk.offset + chunk.size);
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TransposePlan> plan,
                       gather.CreateTransposePlan(TransposePlan::Create));
  std::vector<uint8_t> transpose_result(gather.num_chunks() *
                                        gather.chunk_size());
  plan->Execute(src.data() + gather.spec().src_byte_offset,
                transpose_result.data());
  EXPECT_EQ(transpose_result, chunk_result);
}

INSTANTIATE_TEST_SUITE_P(
    StridedGather, StridedGatherTest,
    testing::Values(
        StridedGatherTestParam{
            /*spec=*/
            {
                /*element_size=*/4,
                /*counts=*/{4, 8},
                /*src_byte_offset=*/0,
                /*src_byte_size=*/128,
                /*src_byte_strides=*/{32, 4},
            },
            /*expected_spec=*/
            {
                /*element_size=*/128,
                /*counts=*/{},
                /*src_byte_offset=*/0,
                /*src_byte_size=*/128,
                /*src_byte_strides=*/{},
            },
            /*expected_num_chunks=*/1,
            /*expected_chunk_size=*/128,
            /*expected_is_identity=*/true,
            /*expected_chunks=*/
            {
                StridedGather::Chunk{/*offset=*/0, /*size=*/128},
            },
        },
        StridedGatherTestParam{
            /*spec=*/
            {
                /*element_size=*/4,
                /*counts=*/{1, 2, 2, 3},
                /*src_byte_offset=*/8,
                /*src_byte_size=*/200,
                /*src_byte_strides=*/{200, 40, 12, 4},
            },
            /*expected_spec=*/
            {
                /*element_size=*/24,
                /*counts=*/{2},
                /*src_byte_offset=*/8,
                /*src_byte_size=*/200,
                /*src_byte_strides=*/{40},
            },
            /*expected_num_chunks=*/2,
            /*expected_chunk_size=*/24,
            /*expected_is_identity=*/false,
            /*expected_chunks=*/
            {
                StridedGather::Chunk{/*offset=*/8, /*size=*/24},
                StridedGather::Chunk{/*offset=*/48, /*size=*/24},
            },
        },
        StridedGatherTestParam{
            /*spec=*/
            {
                /*element_size=*/4,
                /*counts=*/{2, 2, 3},
                /*src_byte_offset=*/0,
                /*src_byte_size=*/144,
                /*src_byte_strides=*/{8, 72, 24},
            },
            /*expected_spec=*/
            {
                /*element_size=*/4,
                /*counts=*/{2, 6},
                /*src_byte_offset=*/0,
                /*src_byte_size=*/144,
                /*src_byte_strides=*/{8, 24},
            },
            /*expected_num_chunks=*/12,
            /*expected_chunk_size=*/4,
            /*expected_is_identity=*/false,
            /*expected_chunks=*/
            {
                StridedGather::Chunk{/*offset=*/0, /*size=*/4},
                StridedGather::Chunk{/*offset=*/24, /*size=*/4},
                StridedGather::Chunk{/*offset=*/48, /*size=*/4},
                StridedGather::Chunk{/*offset=*/72, /*size=*/4},
                StridedGather::Chunk{/*offset=*/96, /*size=*/4},
                StridedGather::Chunk{/*offset=*/120, /*size=*/4},
                StridedGather::Chunk{/*offset=*/8, /*size=*/4},
                StridedGather::Chunk{/*offset=*/32, /*size=*/4},
                StridedGather::Chunk{/*offset=*/56, /*size=*/4},
                StridedGather::Chunk{/*offset=*/80, /*size=*/4},
                StridedGather::Chunk{/*offset=*/104, /*size=*/4},
                StridedGather::Chunk{/*offset=*/128, /*size=*/4},
            },
        },
        StridedGatherTestParam{
            /*spec=*/
            {
                /*element_size=*/4,
                /*counts=*/{0, 4},
                /*src_byte_offset=*/0,
                /*src_byte_size=*/0,
                /*src_byte_strides=*/{16, 4},
            },
            /*expected_spec=*/
            {
                /*element_size=*/0,
                /*counts=*/{0},
                /*src_byte_offset=*/0,
                /*src_byte_size=*/0,
                /*src_byte_strides=*/{0},
            },
            /*expected_num_chunks=*/0,
            /*expected_chunk_size=*/0,
            /*expected_is_identity=*/true,
            /*expected_chunks=*/{},
        },
        StridedGatherTestParam{
            /*spec=*/
            {
                /*element_size=*/4,
                /*counts=*/{0, 4},
                /*src_byte_offset=*/16,
                /*src_byte_size=*/64,
                /*src_byte_strides=*/{16, 4},
            },
            /*expected_spec=*/
            {
                /*element_size=*/0,
                /*counts=*/{0},
                /*src_byte_offset=*/0,
                /*src_byte_size=*/-1,
                /*src_byte_strides=*/{0},
            },
            /*expected_num_chunks=*/0,
            /*expected_chunk_size=*/0,
            /*expected_is_identity=*/false,
            /*expected_chunks=*/{},
        },
        StridedGatherTestParam{
            /*spec=*/
            {
                /*element_size=*/0,
                /*counts=*/{4},
                /*src_byte_offset=*/16,
                /*src_byte_size=*/64,
                /*src_byte_strides=*/{0},
            },
            /*expected_spec=*/
            {
                /*element_size=*/0,
                /*counts=*/{0},
                /*src_byte_offset=*/0,
                /*src_byte_size=*/-1,
                /*src_byte_strides=*/{0},
            },
            /*expected_num_chunks=*/0,
            /*expected_chunk_size=*/0,
            /*expected_is_identity=*/false,
            /*expected_chunks=*/{},
        },
        StridedGatherTestParam{
            /*spec=*/
            {
                /*element_size=*/4,
                /*counts=*/{1, 1},
                /*src_byte_offset=*/0,
                /*src_byte_size=*/4,
                /*src_byte_strides=*/{4, 4},
            },
            /*expected_spec=*/
            {
                /*element_size=*/4,
                /*counts=*/{},
                /*src_byte_offset=*/0,
                /*src_byte_size=*/4,
                /*src_byte_strides=*/{},
            },
            /*expected_num_chunks=*/1,
            /*expected_chunk_size=*/4,
            /*expected_is_identity=*/true,
            /*expected_chunks=*/
            {
                StridedGather::Chunk{/*offset=*/0, /*size=*/4},
            },
        }));

TEST(StridedGatherBoundsTest, ValidBounds) {
  StridedGather::Spec spec = {
      /*element_size=*/4,
      /*counts=*/{2, 3},
      /*src_byte_offset=*/8,
      /*src_byte_size=*/-1,
      /*src_byte_strides=*/{24, 8},
  };
  StridedGather gather(spec);
  // Max accessed offset = 8 + 4 + (2 - 1) * 24 + (3 - 1) * 8 = 12 + 24 + 16 =
  // 52.
  EXPECT_OK(gather.ValidateBounds(52));
  EXPECT_OK(gather.ValidateBounds(64));
}

TEST(StridedGatherBoundsTest, ZeroChunksAlwaysOk) {
  StridedGather::Spec spec = {
      /*element_size=*/0,
      /*counts=*/{0},
      /*src_byte_offset=*/0,
      /*src_byte_size=*/-1,
      /*src_byte_strides=*/{0},
  };
  StridedGather gather(spec);
  EXPECT_OK(gather.ValidateBounds(0));
  EXPECT_OK(gather.ValidateBounds(16));
}

TEST(StridedGatherBoundsTest, SrcByteSizeExceedsBufferSize) {
  StridedGather::Spec spec = {
      /*element_size=*/4,
      /*counts=*/{2},
      /*src_byte_offset=*/0,
      /*src_byte_size=*/64,
      /*src_byte_strides=*/{4},
  };
  StridedGather gather(spec);
  EXPECT_THAT(
      gather.ValidateBounds(32),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("src_byte_size")));
}

TEST(StridedGatherBoundsTest, MaxOffsetExceedsBufferSize) {
  StridedGather::Spec spec = {
      /*element_size=*/4,
      /*counts=*/{4},
      /*src_byte_offset=*/8,
      /*src_byte_size=*/32,
      /*src_byte_strides=*/{8},
  };
  StridedGather gather(spec);
  // Max offset = 8 + 4 + 3 * 8 = 36 > 32.
  EXPECT_THAT(gather.ValidateBounds(32),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("max accessed byte offset")));
}

TEST(StridedGatherBoundsTest, NegativeOffset) {
  StridedGather::Spec spec = {
      /*element_size=*/4,
      /*counts=*/{2},
      /*src_byte_offset=*/-4,
      /*src_byte_size=*/16,
      /*src_byte_strides=*/{4},
  };
  StridedGather gather(spec);
  EXPECT_THAT(gather.ValidateBounds(16),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("negative offset")));
}

TEST(StridedGatherBoundsTest, NegativeChunkSize) {
  StridedGather::Spec spec = {
      /*element_size=*/-4,
      /*counts=*/{2},
      /*src_byte_offset=*/0,
      /*src_byte_size=*/16,
      /*src_byte_strides=*/{4},
  };
  StridedGather gather(spec);
  EXPECT_THAT(
      gather.ValidateBounds(16),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("chunk size")));
}

TEST(StridedGatherBoundsTest, NegativeCount) {
  StridedGather::Spec spec = {
      /*element_size=*/4,
      /*counts=*/{-2},
      /*src_byte_offset=*/0,
      /*src_byte_size=*/16,
      /*src_byte_strides=*/{8},
  };
  StridedGather gather(spec);
  EXPECT_THAT(gather.ValidateBounds(16),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("negative count")));
}

TEST(StridedGatherBoundsTest, NegativeStride) {
  StridedGather::Spec spec = {
      /*element_size=*/4,
      /*counts=*/{2},
      /*src_byte_offset=*/0,
      /*src_byte_size=*/16,
      /*src_byte_strides=*/{-8},
  };
  StridedGather gather(spec);
  EXPECT_THAT(
      gather.ValidateBounds(16),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("byte stride")));
}

TEST(StridedGatherEqualityAndHashTest, SupportsEqualityAndAbslHash) {
  // Two raw specs that canonicalize to the same StridedGather.
  const StridedGather::Spec unmerged_spec = {
      /*element_size=*/4,
      /*counts=*/{1, 2, 2, 3},
      /*src_byte_offset=*/8,
      /*src_byte_size=*/200,
      /*src_byte_strides=*/{200, 40, 12, 4},
  };
  const StridedGather::Spec canonical_spec = {
      /*element_size=*/24,
      /*counts=*/{2},
      /*src_byte_offset=*/8,
      /*src_byte_size=*/200,
      /*src_byte_strides=*/{40},
  };
  const StridedGather::Spec different_offset_spec = {
      /*element_size=*/24,
      /*counts=*/{2},
      /*src_byte_offset=*/16,
      /*src_byte_size=*/200,
      /*src_byte_strides=*/{40},
  };
  const StridedGather::Spec empty_spec = {
      /*element_size=*/0,
      /*counts=*/{0},
      /*src_byte_offset=*/0,
      /*src_byte_size=*/-1,
      /*src_byte_strides=*/{0},
  };

  EXPECT_TRUE(absl::VerifyTypeImplementsAbslHashCorrectly({
      unmerged_spec,
      canonical_spec,
      different_offset_spec,
      empty_spec,
  }));
  EXPECT_EQ(StridedGather(unmerged_spec), StridedGather(canonical_spec));
  EXPECT_NE(StridedGather(canonical_spec),
            StridedGather(different_offset_spec));
  EXPECT_TRUE(absl::VerifyTypeImplementsAbslHashCorrectly({
      StridedGather(unmerged_spec),
      StridedGather(canonical_spec),
      StridedGather(different_offset_spec),
      StridedGather(empty_spec),
  }));
}

TEST(StridedGatherProtoTest, ToProtoAndFromProto) {
  // Multi-axis strided gather round-trips cleanly.
  const StridedGather strided(StridedGather::Spec{
      /*element_size=*/24,
      /*counts=*/{2, 3},
      /*src_byte_offset=*/8,
      /*src_byte_size=*/512,
      /*src_byte_strides=*/{128, 32},
  });
  const StridedGatherProto strided_proto = strided.ToProto();
  EXPECT_EQ(strided_proto.element_size(), 24);
  EXPECT_THAT(strided_proto.counts(), ElementsAreArray({2, 3}));
  EXPECT_EQ(strided_proto.src_byte_offset(), 8);
  EXPECT_EQ(strided_proto.src_byte_size(), 512);
  EXPECT_THAT(strided_proto.src_byte_strides(), ElementsAreArray({128, 32}));
  EXPECT_EQ(StridedGather::FromProto(strided_proto), strided);

  // Contiguous gather omits counts and strides.
  const StridedGather contiguous(StridedGather::Spec{
      /*element_size=*/64,
      /*counts=*/{},
      /*src_byte_offset=*/16,
      /*src_byte_size=*/128,
      /*src_byte_strides=*/{},
  });
  const StridedGatherProto contiguous_proto = contiguous.ToProto();
  EXPECT_TRUE(contiguous_proto.counts().empty());
  EXPECT_TRUE(contiguous_proto.src_byte_strides().empty());
  EXPECT_EQ(StridedGather::FromProto(contiguous_proto), contiguous);

  // Empty gather with src_byte_size == 0 leaves wire fields empty.
  const StridedGather empty_zero(StridedGather::Spec{
      /*element_size=*/0,
      /*counts=*/{},
      /*src_byte_offset=*/0,
      /*src_byte_size=*/0,
      /*src_byte_strides=*/{},
  });
  const StridedGatherProto empty_zero_proto = empty_zero.ToProto();
  EXPECT_EQ(empty_zero_proto.ByteSizeLong(), 0);
  EXPECT_EQ(StridedGather::FromProto(empty_zero_proto), empty_zero);

  // Empty gather with non-zero source buffer preserves src_byte_size == -1.
  const StridedGather empty_non_zero(StridedGather::Spec{
      /*element_size=*/0,
      /*counts=*/{},
      /*src_byte_offset=*/0,
      /*src_byte_size=*/64,
      /*src_byte_strides=*/{},
  });
  const StridedGatherProto empty_non_zero_proto = empty_non_zero.ToProto();
  EXPECT_EQ(empty_non_zero_proto.src_byte_size(), -1);
  EXPECT_TRUE(empty_non_zero_proto.counts().empty());
  EXPECT_TRUE(empty_non_zero_proto.src_byte_strides().empty());
  EXPECT_EQ(StridedGather::FromProto(empty_non_zero_proto), empty_non_zero);

  // In-place `ToProto(StridedGatherProto*)` clears pre-existing fields.
  StridedGatherProto reused_proto = strided_proto;
  empty_zero.ToProto(&reused_proto);
  EXPECT_EQ(reused_proto.ByteSizeLong(), 0);
  EXPECT_EQ(StridedGather::FromProto(reused_proto), empty_zero);

  // Uncanonicalized proto fields are canonicalized on FromProto.
  StridedGatherProto uncanonical;
  ASSERT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
      R"pb(
        element_size: 8
        counts: [ 2, 1, 3 ]
        src_byte_offset: 8
        src_byte_size: 200
        src_byte_strides: [ 40, 99, 8 ]
      )pb",
      &uncanonical));
  EXPECT_EQ(StridedGather::FromProto(uncanonical),
            StridedGather(StridedGather::Spec{
                /*element_size=*/24,
                /*counts=*/{2},
                /*src_byte_offset=*/8,
                /*src_byte_size=*/200,
                /*src_byte_strides=*/{40},
            }));
}

}  // namespace
}  // namespace xla
