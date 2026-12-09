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

#include "xla/tsl/platform/lz4.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/types/span.h"

namespace tsl::lz4 {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::Eq;

TEST(Lz4Test, RoundTripEmpty) {
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> compressed, CompressBlock({}));
  EXPECT_FALSE(compressed.empty());

  std::vector<uint8_t> decompressed;
  EXPECT_THAT(DecompressBlock(compressed, absl::MakeSpan(decompressed)),
              IsOkAndHolds(0));
}

TEST(Lz4Test, RoundTripShortLiterals) {
  const std::vector<uint8_t> input = {'h', 'e', 'l', 'l', 'o',
                                      ' ', 'l', 'z', '4'};
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> compressed, CompressBlock(input));

  std::vector<uint8_t> decompressed(input.size());
  EXPECT_THAT(DecompressBlock(compressed, absl::MakeSpan(decompressed)),
              IsOkAndHolds(input.size()));
  EXPECT_THAT(decompressed, Eq(input));
}

TEST(Lz4Test, RoundTripCompressibleData) {
  std::vector<uint8_t> input;
  input.reserve(100000);
  // Mix repetitive runs, periodic patterns, and high-entropy bytes across >64K
  // to exercise matches, RLE runs, and literal sequences.
  for (int i = 0; i < 4096; ++i) {
    input.push_back(static_cast<uint8_t>('A' + (i % 7)));
  }
  input.insert(input.end(), 10000, 0x42);
  for (size_t i = 0; i < 70000; ++i) {
    input.push_back(static_cast<uint8_t>((i * 37 + 13) & 0xff));
  }
  for (int i = 0; i < 2048; ++i) {
    input.push_back(static_cast<uint8_t>('A' + (i % 7)));
  }

  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> compressed, CompressBlock(input));
  EXPECT_LT(compressed.size(), input.size());

  std::vector<uint8_t> decompressed(input.size());
  EXPECT_THAT(DecompressBlock(compressed, absl::MakeSpan(decompressed)),
              IsOkAndHolds(input.size()));
  EXPECT_THAT(decompressed, Eq(input));

  // Decompressing into a larger buffer returns the exact decompressed size.
  std::vector<uint8_t> oversized(input.size() + 64, 0xff);
  EXPECT_THAT(DecompressBlock(compressed, absl::MakeSpan(oversized)),
              IsOkAndHolds(input.size()));
  EXPECT_EQ(absl::MakeConstSpan(oversized).first(input.size()),
            absl::MakeConstSpan(input));
}

TEST(Lz4Test, DecompressEmptyBlock) {
  const std::vector<uint8_t> compressed = {0x00};
  std::vector<uint8_t> empty_output;
  EXPECT_THAT(DecompressBlock(compressed, absl::MakeSpan(empty_output)),
              IsOkAndHolds(0));

  std::vector<uint8_t> non_empty_output(8, 0xaa);
  EXPECT_THAT(DecompressBlock(compressed, absl::MakeSpan(non_empty_output)),
              IsOkAndHolds(0));
}

TEST(Lz4Test, DecompressLiteralsOnly) {
  const std::vector<uint8_t> compressed = {0x50, 'h', 'e', 'l', 'l', 'o'};
  std::vector<uint8_t> output(5);
  EXPECT_THAT(DecompressBlock(compressed, absl::MakeSpan(output)),
              IsOkAndHolds(5));
  EXPECT_THAT(output, ElementsAre('h', 'e', 'l', 'l', 'o'));
}

TEST(Lz4Test, DecompressNonOverlappingMatch) {
  // 5 literals "abcde", match offset 5, match length 4 ("abcd"), then 9
  // trailing literals "123456789" (satisfies LZ4 end-of-block rules:
  // MFLIMIT=12 and LASTLITERALS=5).
  const std::vector<uint8_t> compressed = {0x50, 'a',  'b',  'c', 'd', 'e',
                                           0x05, 0x00, 0x90, '1', '2', '3',
                                           '4',  '5',  '6',  '7', '8', '9'};
  std::vector<uint8_t> output(18);
  EXPECT_THAT(DecompressBlock(compressed, absl::MakeSpan(output)),
              IsOkAndHolds(18));
  EXPECT_THAT(output, ElementsAre('a', 'b', 'c', 'd', 'e', 'a', 'b', 'c', 'd',
                                  '1', '2', '3', '4', '5', '6', '7', '8', '9'));
}

TEST(Lz4Test, DecompressOverlappingMatchRle) {
  // 1 literal 'X', match offset 1, match length 10 (4 + 6), then 5 literals
  // "12345" (satisfies LZ4 end-of-block last-literals convention).
  const std::vector<uint8_t> compressed = {0x16, 'X', 0x01, 0x00, 0x50,
                                           '1',  '2', '3',  '4',  '5'};
  std::vector<uint8_t> output(16);
  EXPECT_THAT(DecompressBlock(compressed, absl::MakeSpan(output)),
              IsOkAndHolds(16));
  std::vector<uint8_t> expected(11, 'X');
  expected.insert(expected.end(), {'1', '2', '3', '4', '5'});
  EXPECT_THAT(output, Eq(expected));
}

TEST(Lz4Test, DecompressMultiByteLengthExtensions) {
  // 270 literals (15 + 255 + 0), match offset 1 with length 274
  // (4 + 15 + 255 + 0), followed by 5 trailing literals "abcde".
  std::vector<uint8_t> compressed = {0xff, 0xff, 0x00};
  compressed.insert(compressed.end(), 270, 'A');
  compressed.insert(compressed.end(), {0x01, 0x00, 0xff, 0x00});
  compressed.insert(compressed.end(), {0x50, 'a', 'b', 'c', 'd', 'e'});

  const size_t expected_size = 270 + 274 + 5;
  std::vector<uint8_t> output(expected_size);
  EXPECT_THAT(DecompressBlock(compressed, absl::MakeSpan(output)),
              IsOkAndHolds(expected_size));
  std::vector<uint8_t> expected(270 + 274, 'A');
  expected.insert(expected.end(), {'a', 'b', 'c', 'd', 'e'});
  EXPECT_THAT(output, Eq(expected));
}

TEST(Lz4Test, DecompressRejectsEmptyInput) {
  std::vector<uint8_t> empty_output;
  EXPECT_THAT(DecompressBlock({}, absl::MakeSpan(empty_output)),
              StatusIs(absl::StatusCode::kInvalidArgument));

  std::vector<uint8_t> output(8);
  EXPECT_THAT(DecompressBlock({}, absl::MakeSpan(output)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Lz4Test, DecompressRejectsMalformedBlocks) {
  std::vector<uint8_t> output(64);

  // Truncated extended literal length.
  EXPECT_THAT(
      DecompressBlock(std::vector<uint8_t>{0xf0}, absl::MakeSpan(output)),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // Truncated literal payload.
  EXPECT_THAT(DecompressBlock(std::vector<uint8_t>{0x40, 'a', 'b'},
                              absl::MakeSpan(output)),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Truncated match offset (only 1 byte instead of 2).
  EXPECT_THAT(DecompressBlock(std::vector<uint8_t>{0x10, 'a', 0x01},
                              absl::MakeSpan(output)),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Match offset beyond already-decoded output.
  EXPECT_THAT(DecompressBlock(std::vector<uint8_t>{0x10, 'a', 0x05, 0x00, 0x50,
                                                   '1', '2', '3', '4', '5'},
                              absl::MakeSpan(output)),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Truncated extended match length.
  EXPECT_THAT(DecompressBlock(std::vector<uint8_t>{0x1f, 'a', 0x01, 0x00},
                              absl::MakeSpan(output)),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Output buffer too small for literals.
  std::vector<uint8_t> small_output(3);
  EXPECT_THAT(
      DecompressBlock(std::vector<uint8_t>{0x50, 'h', 'e', 'l', 'l', 'o'},
                      absl::MakeSpan(small_output)),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // Output buffer too small for match.
  std::vector<uint8_t> match_small_output(4);
  EXPECT_THAT(DecompressBlock(std::vector<uint8_t>{0x10, 'a', 0x01, 0x00},
                              absl::MakeSpan(match_small_output)),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Lz4Test, DecompressRejectsOverlappingBuffers) {
  std::vector<uint8_t> buf = {0x50, 'h', 'e', 'l', 'l', 'o', 0, 0, 0, 0};

  // Identical non-empty spans.
  EXPECT_THAT(
      DecompressBlock(absl::MakeConstSpan(buf).first(6), absl::MakeSpan(buf)),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // Partially overlapping spans (output starts inside compressed).
  EXPECT_THAT(DecompressBlock(absl::MakeConstSpan(buf).first(6),
                              absl::MakeSpan(buf).subspan(5, 5)),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Partially overlapping spans (compressed starts inside output).
  EXPECT_THAT(DecompressBlock(absl::MakeConstSpan(buf).subspan(2, 6),
                              absl::MakeSpan(buf).first(5)),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Adjacent non-overlapping spans inside the same allocation succeed.
  std::vector<uint8_t> adjacent = {0x50, 'h', 'e', 'l', 'l', 'o',
                                   0,    0,   0,   0,   0};
  EXPECT_THAT(DecompressBlock(absl::MakeConstSpan(adjacent).first(6),
                              absl::MakeSpan(adjacent).subspan(6, 5)),
              IsOkAndHolds(5));
  EXPECT_THAT(absl::MakeConstSpan(adjacent).subspan(6, 5),
              ElementsAre('h', 'e', 'l', 'l', 'o'));
}

TEST(Lz4Test, DecompressHandlesAliasingEmptySubspans) {
  // Empty compressed subspan pointing inside non-empty output must return an
  // error cleanly instead of aborting on aliasing checks.
  std::vector<uint8_t> output(8, 0xaa);
  EXPECT_THAT(DecompressBlock(absl::MakeConstSpan(output).subspan(2, 0),
                              absl::MakeSpan(output)),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Empty output subspan pointing inside a valid empty-block compressed span
  // succeeds cleanly.
  std::vector<uint8_t> empty_block = {0x00};
  EXPECT_THAT(
      DecompressBlock(empty_block, absl::MakeSpan(empty_block).first(0)),
      IsOkAndHolds(0));
}

}  // namespace
}  // namespace tsl::lz4
