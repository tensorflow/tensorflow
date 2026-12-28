/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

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

#include "xla/codegen/xtile/block_level_parameters.h"

#include <optional>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/analysis/tiling/tiling_config.pb.h"
#include "xla/tsl/util/proto/parse_text_proto.h"
#include "xla/tsl/util/proto/proto_matchers.h"

namespace xla::xtile {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Optional;
using ::tsl::proto_testing::EqualsProto;
using ::tsl::proto_testing::ParseTextProtoOrDie;
using ::xla::xtile::BlockLevelFusionConfig;

TEST(BlockLevelParametersTest,
     BlockLevelParametersCanBeParsedFromBlockLevelFusionConfig) {
  BlockLevelFusionConfig block_level_fusion_config;
  xtile::Tile tile;
  tile.mutable_sizes()->Add(18);
  tile.mutable_sizes()->Add(19);
  *block_level_fusion_config.add_output_tiles() = tile;
  block_level_fusion_config.add_sequential_tile_sizes(32);
  block_level_fusion_config.add_sequential_tile_sizes(64);
  block_level_fusion_config.set_num_warps(12);
  block_level_fusion_config.set_num_ctas(13);
  block_level_fusion_config.set_num_stages(14);
  block_level_fusion_config.set_is_tma_allowed(true);
  block_level_fusion_config.set_is_warp_specialization_allowed(true);
  block_level_fusion_config.set_num_tiles_per_pid(3);
  block_level_fusion_config.set_group_size(4);
  block_level_fusion_config.set_waves_per_eu(4);
  block_level_fusion_config.set_mfma_size(16);
  block_level_fusion_config.set_kpack(2);

  BlockLevelParameters block_level_parameters =
      BlockLevelParameters::FromBlockLevelFusionConfig(
          block_level_fusion_config);
  EXPECT_EQ(block_level_parameters.output_tile_sizes.size(), 1);
  EXPECT_THAT(block_level_parameters.output_tile_sizes[0], ElementsAre(18, 19));
  EXPECT_THAT(block_level_parameters.sequential_tile_sizes,
              ElementsAre(32, 64));
  EXPECT_THAT(block_level_parameters.num_warps, 12);
  EXPECT_THAT(block_level_parameters.num_ctas, 13);
  EXPECT_THAT(block_level_parameters.num_stages, 14);
  EXPECT_THAT(block_level_parameters.is_tma_allowed, true);
  EXPECT_THAT(block_level_parameters.is_warp_specialization_allowed, true);
  EXPECT_EQ(block_level_parameters.num_tiles_per_pid, 3);
  EXPECT_EQ(block_level_parameters.effective_num_tiles_per_pid(), 3);
  EXPECT_EQ(block_level_parameters.group_size, 4);
  EXPECT_EQ(block_level_parameters.effective_group_size(), 4);
  EXPECT_THAT(block_level_parameters.waves_per_eu, 4);
  EXPECT_THAT(block_level_parameters.mfma_size, 16);
  EXPECT_THAT(block_level_parameters.kpack, 2);
}

TEST(BlockLevelParametersTest,
     BlockLevelParametersCanBeConvertedToBlockLevelFusionConfig) {
  BlockLevelParameters block_level_parameters;
  block_level_parameters.output_tile_sizes = {{18, 19}};
  block_level_parameters.sequential_tile_sizes = {32, 64};
  block_level_parameters.num_warps = 12;
  block_level_parameters.num_ctas = 13;
  block_level_parameters.num_stages = 14;
  block_level_parameters.is_tma_allowed = true;
  block_level_parameters.is_warp_specialization_allowed = true;
  block_level_parameters.num_tiles_per_pid = 3;
  block_level_parameters.group_size = 4;
  block_level_parameters.waves_per_eu = 4;
  block_level_parameters.mfma_size = 16;
  block_level_parameters.kpack = 2;

  BlockLevelFusionConfig block_level_fusion_config =
      block_level_parameters.ToBlockLevelFusionConfig();

  EXPECT_EQ(block_level_fusion_config.output_tiles_size(), 1);
  EXPECT_THAT(block_level_fusion_config.output_tiles(0).sizes(),
              ElementsAre(18, 19));
  EXPECT_THAT(block_level_fusion_config.sequential_tile_sizes(),
              ElementsAre(32, 64));
  EXPECT_THAT(block_level_fusion_config.num_warps(), 12);
  EXPECT_THAT(block_level_fusion_config.num_ctas(), 13);
  EXPECT_THAT(block_level_fusion_config.num_stages(), 14);
  EXPECT_THAT(block_level_fusion_config.is_tma_allowed(), true);
  EXPECT_THAT(block_level_fusion_config.is_warp_specialization_allowed(), true);
  EXPECT_EQ(block_level_fusion_config.num_tiles_per_pid(), 3);
  EXPECT_EQ(block_level_fusion_config.group_size(), 4);
  EXPECT_THAT(block_level_fusion_config.waves_per_eu(), 4);
  EXPECT_THAT(block_level_fusion_config.mfma_size(), 16);
  EXPECT_THAT(block_level_fusion_config.kpack(), 2);
}

TEST(BlockLevelParametersTest,
     EmptySequentialTileSizesAreNotSetInBlockLevelFusionConfig) {
  BlockLevelParameters block_level_parameters;
  block_level_parameters.output_tile_sizes = {{18, 19}};

  BlockLevelFusionConfig block_level_fusion_config =
      block_level_parameters.ToBlockLevelFusionConfig();

  EXPECT_THAT(block_level_fusion_config.sequential_tile_sizes(), IsEmpty());
  EXPECT_THAT(BlockLevelParameters::FromBlockLevelFusionConfig(
                  block_level_fusion_config)
                  .sequential_tile_sizes,
              IsEmpty());
}

TEST(BlockLevelParametersTest, DefaultKpackIsNotSetInBlockLevelFusionConfig) {
  BlockLevelParameters block_level_parameters;
  block_level_parameters.output_tile_sizes = {{18, 19}};
  EXPECT_THAT(block_level_parameters.kpack, 1);

  BlockLevelFusionConfig block_level_fusion_config =
      block_level_parameters.ToBlockLevelFusionConfig();

  EXPECT_THAT(block_level_fusion_config.kpack(), 0);
  EXPECT_THAT(BlockLevelParameters::FromBlockLevelFusionConfig(
                  block_level_fusion_config)
                  .kpack,
              1);
}

TEST(BlockLevelParametersTest,
     DefaultGroupSizeIsNotSetInBlockLevelFusionConfig) {
  BlockLevelParameters block_level_parameters;
  block_level_parameters.output_tile_sizes = {{18, 19}};
  EXPECT_EQ(block_level_parameters.group_size, 1);
  EXPECT_EQ(block_level_parameters.effective_group_size(), 1);

  BlockLevelFusionConfig block_level_fusion_config =
      block_level_parameters.ToBlockLevelFusionConfig();

  EXPECT_EQ(block_level_fusion_config.group_size(), 0);
  BlockLevelParameters round_tripped =
      BlockLevelParameters::FromBlockLevelFusionConfig(
          block_level_fusion_config);
  EXPECT_EQ(round_tripped.group_size, 1);
  EXPECT_EQ(round_tripped.effective_group_size(), 1);
}

TEST(BlockLevelParametersTest, TilingConfigRoundTrip) {
  const BlockLevelFusionConfig proto = ParseTextProtoOrDie(R"pb(
    tiling {
      anchors {
        instruction: "dot"
        output: [ 64, 128 ]
        extra: [ 32 ]
      }
      anchors {
        instruction: "root@0"
        output: [ 64, 128 ]
      }
      num_tiles_per_pid: 2
      group_size: 8
    }
    num_warps: 4
    num_ctas: 2
    num_stages: 3
    is_tma_allowed: true
    is_warp_specialization_allowed: true
    waves_per_eu: 2
    mfma_size: 16
    kpack: 2
  )pb");

  // Verify proto wire serialization round-trip.
  std::string serialized;
  ASSERT_TRUE(proto.SerializeToString(&serialized));
  BlockLevelFusionConfig deserialized;
  ASSERT_TRUE(deserialized.ParseFromString(serialized));

  BlockLevelParameters params =
      BlockLevelParameters::FromBlockLevelFusionConfig(deserialized);
  EXPECT_THAT(params.tiling, Optional(EqualsProto(proto.tiling())));
  EXPECT_EQ(params.num_tiles_per_pid, 2);
  EXPECT_EQ(params.effective_num_tiles_per_pid(), 2);
  EXPECT_EQ(params.group_size, 8);
  EXPECT_EQ(params.effective_group_size(), 8);
  EXPECT_EQ(params.num_warps, 4);
  EXPECT_EQ(params.num_ctas, 2);
  EXPECT_EQ(params.num_stages, 3);

  EXPECT_THAT(params.ToBlockLevelFusionConfig(), EqualsProto(proto));
}

TEST(BlockLevelParametersTest, ToStringUnchangedForLegacyConfig) {
  BlockLevelParameters params;
  params.output_tile_sizes = {{18, 19}};
  params.num_warps = 4;
  params.num_ctas = 1;
  params.num_stages = 2;

  BlockLevelFusionConfig proto = params.ToBlockLevelFusionConfig();
  EXPECT_FALSE(proto.has_tiling());

  BlockLevelParameters parsed =
      BlockLevelParameters::FromBlockLevelFusionConfig(proto);
  EXPECT_EQ(parsed.tiling, std::nullopt);

  std::string str = params.ToString();
  EXPECT_THAT(str, HasSubstr("num_warps: 4"));
  EXPECT_THAT(str, HasSubstr("output_tiles { sizes: 18 sizes: 19 }"));
  EXPECT_THAT(str, HasSubstr("num_ctas: 1"));
  EXPECT_THAT(str, HasSubstr("num_stages: 2"));
  EXPECT_THAT(str, Not(HasSubstr("tiling")));
}

TEST(BlockLevelParametersTest, SerializationPrefersAnchorTiling) {
  BlockLevelParameters params;
  params.output_tile_sizes = {{18, 19}};
  params.sequential_tile_sizes = {32, 64};
  params.num_tiles_per_pid = 4;
  params.group_size = 8;
  params.num_warps = 4;
  params.num_ctas = 2;
  params.num_stages = 3;
  params.kpack = 2;
  params.tiling = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 16 ]
    }
  )pb");

  EXPECT_THAT(params.ToBlockLevelFusionConfig(), EqualsProto(R"pb(
                num_warps: 4
                num_ctas: 2
                num_stages: 3
                kpack: 2
                tiling {
                  anchors {
                    instruction: "root"
                    output: [ 16 ]
                  }
                }
              )pb"));
}

TEST(BlockLevelParametersTest, ParsingPrefersAnchorTiling) {
  const BlockLevelFusionConfig proto = ParseTextProtoOrDie(R"pb(
    output_tiles { sizes: [ 18, 19 ] }
    sequential_tile_sizes: [ 32 ]
    num_tiles_per_pid: 4
    group_size: 8
    num_warps: 4
    num_ctas: 2
    num_stages: 3
    tiling {
      anchors {
        instruction: "root"
        output: [ 16 ]
      }
    }
  )pb");

  BlockLevelParameters parsed =
      BlockLevelParameters::FromBlockLevelFusionConfig(proto);
  EXPECT_THAT(parsed.tiling, Optional(EqualsProto(proto.tiling())));
  EXPECT_THAT(parsed.output_tile_sizes, IsEmpty());
  EXPECT_THAT(parsed.sequential_tile_sizes, IsEmpty());
  EXPECT_EQ(parsed.num_tiles_per_pid, 1);
  EXPECT_EQ(parsed.effective_num_tiles_per_pid(), 1);
  EXPECT_EQ(parsed.group_size, 1);
  EXPECT_EQ(parsed.effective_group_size(), 1);
  EXPECT_EQ(parsed.num_warps, 4);
}

TEST(BlockLevelParametersTest, EffectiveHelpersPreferTilingAndClampToOne) {
  BlockLevelParameters legacy;
  legacy.num_tiles_per_pid = 0;
  legacy.group_size = -2;
  EXPECT_EQ(legacy.effective_num_tiles_per_pid(), 1);
  EXPECT_EQ(legacy.effective_group_size(), 1);

  legacy.num_tiles_per_pid = 3;
  legacy.group_size = 6;
  EXPECT_EQ(legacy.effective_num_tiles_per_pid(), 3);
  EXPECT_EQ(legacy.effective_group_size(), 6);

  // Direct C++ construction of `tiling` takes precedence over legacy fields.
  BlockLevelParameters with_tiling;
  with_tiling.num_tiles_per_pid = 1;
  with_tiling.group_size = 1;
  with_tiling.tiling = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 16 ]
    }
    num_tiles_per_pid: 4
    group_size: 8
  )pb");
  EXPECT_EQ(with_tiling.effective_num_tiles_per_pid(), 4);
  EXPECT_EQ(with_tiling.effective_group_size(), 8);

  // Unset (0) fields in `tiling` clamp to 1 rather than falling back to legacy.
  BlockLevelParameters with_default_tiling;
  with_default_tiling.num_tiles_per_pid = 5;
  with_default_tiling.group_size = 7;
  with_default_tiling.tiling = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 16 ]
    }
  )pb");
  EXPECT_EQ(with_default_tiling.effective_num_tiles_per_pid(), 1);
  EXPECT_EQ(with_default_tiling.effective_group_size(), 1);
}

TEST(BlockLevelParametersTest, ToStringIncludesTiling) {
  BlockLevelParameters params;
  params.tiling = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 16 ]
    }
  )pb");

  std::string str = params.ToString();
  EXPECT_THAT(str, HasSubstr("tiling {"));
  EXPECT_THAT(str, HasSubstr("instruction: \"root\""));
}

}  // namespace
}  // namespace xla::xtile
