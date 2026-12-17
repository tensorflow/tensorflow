/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/service/spmd/shardy/stablehlo_round_trip/stablehlo_import.h"

#include <cstdint>

#include <gtest/gtest.h>
#include "llvm/ADT/DenseMap.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/register.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace mlir::sdy {

namespace {

TEST(StablehloImportTest, FullyReplicatedEmptyMesh) {
  MLIRContext context;
  loadAllRequiredDialects(&context);
  auto mesh = sdy::MeshAttr::get(&context, /*axes=*/{});

  TensorShardingAttr sharding = xla::sdy::convertToSdySharding(
      /*hloSharding=*/xla::HloSharding::Replicate(),
      /*globalMesh=*/mesh,
      /*deviceIdToSingleDeviceMeshName=*/
      llvm::SmallDenseMap<int64_t, mlir::StringRef>(), /*rank=*/2,
      /*openDims=*/true);
  EXPECT_EQ(attributeToString(sharding), "#sdy.sharding<@mesh, [{?}, {?}]>");
}

TEST(StablehloImportTest, FullyReplicatedNonEmptyMesh) {
  MLIRContext context;
  loadAllRequiredDialects(&context);
  SmallVector<sdy::MeshAxisAttr> axes;
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "x", 2));
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "y", 4));
  auto mesh = sdy::MeshAttr::get(&context, axes);

  TensorShardingAttr sharding = xla::sdy::convertToSdySharding(
      /*hloSharding=*/xla::HloSharding::Replicate(),
      /*globalMesh=*/mesh,
      /*deviceIdToSingleDeviceMeshName=*/
      llvm::SmallDenseMap<int64_t, mlir::StringRef>(), /*rank=*/2,
      /*openDims=*/true);
  EXPECT_EQ(attributeToString(sharding), "#sdy.sharding<@mesh, [{?}, {?}]>");
}

TEST(StablehloImportTest, SkipFirstAxisOfSize1) {
  MLIRContext context;
  loadAllRequiredDialects(&context);
  SmallVector<sdy::MeshAxisAttr> axes;
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "x", 1));
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "y", 4));
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "z", 2));
  auto mesh = sdy::MeshAttr::get(&context, axes);

  TensorShardingAttr sharding = xla::sdy::convertToSdySharding(
      /*hloSharding=*/xla::HloSharding::IotaTile({4, 2}),
      /*globalMesh=*/mesh,
      /*deviceIdToSingleDeviceMeshName=*/
      llvm::SmallDenseMap<int64_t, mlir::StringRef>(), /*rank=*/2,
      /*openDims=*/true);
  EXPECT_EQ(attributeToString(sharding),
            "#sdy.sharding<@mesh, [{\"y\", ?}, {\"z\", ?}]>");
}

// As above, but the middle axis is the one with size 1.
TEST(StablehloImportTest, SkipSecondAxisOfSize1) {
  MLIRContext context;
  loadAllRequiredDialects(&context);
  SmallVector<sdy::MeshAxisAttr> axes;
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "y", 4));
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "x", 1));
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "z", 2));
  auto mesh = sdy::MeshAttr::get(&context, axes);

  TensorShardingAttr sharding = xla::sdy::convertToSdySharding(
      /*hloSharding=*/xla::HloSharding::IotaTile({4, 2}),
      /*globalMesh=*/mesh,
      /*deviceIdToSingleDeviceMeshName=*/
      llvm::SmallDenseMap<int64_t, mlir::StringRef>(), /*rank=*/2,
      /*openDims=*/true);
  EXPECT_EQ(attributeToString(sharding),
            "#sdy.sharding<@mesh, [{\"y\", ?}, {\"z\", ?}]>");
}

TEST(StablehloImportTest, TransposedWithReplicatedAxis) {
  MLIRContext context;
  loadAllRequiredDialects(&context);
  SmallVector<sdy::MeshAxisAttr> axes;
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "x", 2));
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "y", 4));
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "z", 2));
  auto mesh = sdy::MeshAttr::get(&context, axes);

  TensorShardingAttr sharding = xla::sdy::convertToSdySharding(
      /*hloSharding=*/xla::HloSharding::PartialTile(
          xla::TileAssignment({2, 2, 4}, {2, 4, 2}, {2, 0, 1})),
      /*globalMesh=*/mesh,
      /*deviceIdToSingleDeviceMeshName=*/
      llvm::SmallDenseMap<int64_t, mlir::StringRef>(), /*rank=*/2,
      /*openDims=*/false);
  EXPECT_EQ(attributeToString(sharding),
            "#sdy.sharding<@mesh, [{\"z\"}, {\"x\"}]>");
}

TEST(StablehloImportTest, IotaTileRequiresSubAxes) {
  MLIRContext context;
  loadAllRequiredDialects(&context);
  SmallVector<sdy::MeshAxisAttr> axes;
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "x", 4));
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "y", 2));
  auto mesh = sdy::MeshAttr::get(&context, axes);

  TensorShardingAttr sharding = xla::sdy::convertToSdySharding(
      /*hloSharding=*/xla::HloSharding::IotaTile({2, 4}),
      /*globalMesh=*/mesh,
      /*deviceIdToSingleDeviceMeshName=*/
      llvm::SmallDenseMap<int64_t, mlir::StringRef>(), /*rank=*/2,
      /*openDims=*/false);
  EXPECT_EQ(attributeToString(sharding),
            "#sdy.sharding<@mesh, [{\"x\":(1)2}, {\"x\":(2)2, \"y\"}]>");
}

TEST(StablehloImportTest, IotaTileRequiresSubAxes2) {
  MLIRContext context;
  loadAllRequiredDialects(&context);
  SmallVector<sdy::MeshAxisAttr> axes;
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "x", 16));
  auto mesh = sdy::MeshAttr::get(&context, axes);

  TensorShardingAttr sharding = xla::sdy::convertToSdySharding(
      /*hloSharding=*/xla::HloSharding::IotaTile({4, 4}),
      /*globalMesh=*/mesh,
      /*deviceIdToSingleDeviceMeshName=*/
      llvm::SmallDenseMap<int64_t, mlir::StringRef>(), /*rank=*/2,
      /*openDims=*/false);
  EXPECT_EQ(attributeToString(sharding),
            "#sdy.sharding<@mesh, [{\"x\":(1)4}, {\"x\":(4)4}]>");
}

TEST(StablehloImportTest, TransposedWithReplicatedRequiresSubAxes) {
  MLIRContext context;
  loadAllRequiredDialects(&context);
  SmallVector<sdy::MeshAxisAttr> axes;
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "x", 2));
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "y", 4));
  auto mesh = sdy::MeshAttr::get(&context, axes);

  TensorShardingAttr sharding = xla::sdy::convertToSdySharding(
      /*hloSharding=*/xla::HloSharding::PartialTile(
          xla::TileAssignment({2, 2, 2}, {2, 2, 2}, {2, 0, 1})),
      /*globalMesh=*/mesh,
      /*deviceIdToSingleDeviceMeshName=*/
      llvm::SmallDenseMap<int64_t, mlir::StringRef>(), /*rank=*/2,
      /*openDims=*/false);
  EXPECT_EQ(attributeToString(sharding),
            "#sdy.sharding<@mesh, [{\"y\":(2)2}, {\"x\"}]>");
}

TEST(StablehloImportTest, ConvertOpShardingReplicated) {
  xla::OpSharding opSharding;
  opSharding.set_type(xla::OpSharding::REPLICATED);
  xla::Shape shape = xla::ShapeUtil::MakeShape(xla::F32, {2, 4});

  EXPECT_EQ(
      xla::sdy::convertToSdySharding(opSharding, shape, /*openDims=*/false,
                                     /*inlineMesh=*/false),
      "#sdy.sharding_per_value<[<@mesh, [{}, {}]>]>");
  EXPECT_EQ(
      xla::sdy::convertToSdySharding(opSharding, shape, /*openDims=*/false,
                                     /*inlineMesh=*/true),
      "#sdy.sharding_per_value<[<mesh<[]>, [{}, {}]>]>");
  EXPECT_EQ(
      xla::sdy::convertToSdySharding(opSharding, shape, /*openDims=*/false,
                                     /*inlineMesh=*/true, /*isSingleArg=*/true),
      "#sdy.sharding<mesh<[]>, [{}, {}]>");
}

TEST(StablehloImportTest, ConvertOpShardingTiled) {
  xla::OpSharding opSharding;
  opSharding.set_type(xla::OpSharding::OTHER);
  opSharding.add_tile_assignment_dimensions(2);
  opSharding.add_tile_assignment_dimensions(4);
  opSharding.add_iota_reshape_dims(8);
  opSharding.add_iota_transpose_perm(0);

  xla::Shape shape = xla::ShapeUtil::MakeShape(xla::F32, {8, 16});

  EXPECT_EQ(
      xla::sdy::convertToSdySharding(opSharding, shape, /*openDims=*/false,
                                     /*inlineMesh=*/true),
      "#sdy.sharding_per_value<[<mesh<[\"_axis_0\"=2, \"_axis_1\"=4]>, "
      "[{\"_axis_0\"}, {\"_axis_1\"}]>]>");
}

TEST(StablehloImportTest, ConvertOpShardingTuple) {
  xla::OpSharding opSharding;
  opSharding.set_type(xla::OpSharding::TUPLE);

  xla::OpSharding* element1 = opSharding.add_tuple_shardings();
  element1->set_type(xla::OpSharding::REPLICATED);

  xla::OpSharding* element2 = opSharding.add_tuple_shardings();
  element2->set_type(xla::OpSharding::OTHER);
  element2->add_tile_assignment_dimensions(2);
  element2->add_iota_reshape_dims(2);
  element2->add_iota_transpose_perm(0);

  xla::Shape shape = xla::ShapeUtil::MakeTupleShape(
      {xla::ShapeUtil::MakeShape(xla::F32, {2, 4}),
       xla::ShapeUtil::MakeShape(xla::S32, {8})});

  EXPECT_EQ(
      xla::sdy::convertToSdySharding(opSharding, shape, /*openDims=*/false,
                                     /*inlineMesh=*/true),
      "#sdy.sharding_per_value<[<mesh<[\"_axis_0\"=2]>, [{}, {}]>, "
      "<mesh<[\"_axis_0\"=2]>, [{\"_axis_0\"}]>]>");
}

TEST(StablehloImportTest, ConvertOpShardingMaximal) {
  xla::OpSharding opSharding;
  opSharding.set_type(xla::OpSharding::MAXIMAL);
  opSharding.add_tile_assignment_devices(42);

  xla::Shape shape = xla::ShapeUtil::MakeShape(xla::F32, {2, 4});

  EXPECT_EQ(
      xla::sdy::convertToSdySharding(opSharding, shape, /*openDims=*/false,
                                     /*inlineMesh=*/true),
      "#sdy.sharding_per_value<[<mesh<[], device_ids=[42]>, []>]>");
}

TEST(StablehloImportTest, NamedShardingEmptyDimShardings) {
  MLIRContext context;
  loadAllRequiredDialects(&context);
  SmallVector<sdy::MeshAxisAttr> axes;
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "x", 2));
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "y", 2));
  auto mesh = sdy::MeshAttr::get(&context, axes);
  llvm::SmallDenseMap<int64_t, mlir::StringRef> emptySingleDeviceMap;

  xla::HloSharding replicated =
      xla::ParseSharding("{mesh[], replicated}").value();
  EXPECT_EQ(attributeToString(xla::sdy::convertToSdySharding(
                replicated, mesh, emptySingleDeviceMap, /*rank=*/2,
                /*openDims=*/false)),
            "#sdy.sharding<@mesh, [{}, {}]>");
  EXPECT_EQ(attributeToString(xla::sdy::convertToSdySharding(
                replicated, mesh, emptySingleDeviceMap, /*rank=*/2,
                /*openDims=*/true)),
            "#sdy.sharding<@mesh, [{?}, {?}]>");

  xla::HloSharding manual =
      xla::ParseSharding("{mesh['x'=2, 'y'=2], manual}").value();
  EXPECT_EQ(attributeToString(xla::sdy::convertToSdySharding(
                manual, mesh, emptySingleDeviceMap, /*rank=*/2,
                /*openDims=*/false)),
            "#sdy.sharding<@mesh, [{}, {}]>");
}

TEST(StablehloImportDeathTest, RejectsUnreducedShardings) {
  MLIRContext context(MLIRContext::Threading::DISABLED);
  loadAllRequiredDialects(&context);
  SmallVector<sdy::MeshAxisAttr> axes;
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "x", 2));
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "y", 2));
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "z", 2));
  auto mesh = sdy::MeshAttr::get(&context, axes);
  llvm::SmallDenseMap<int64_t, mlir::StringRef> emptySingleDeviceMap;

  xla::HloSharding namedUnreduced =
      xla::ParseSharding(
          "{mesh['x'=2, 'y'=2, 'z'=2], [{'x'}, {}], "
          "unreduced={'y'}}")
          .value();
  EXPECT_DEATH(
      xla::sdy::convertToSdySharding(namedUnreduced, mesh, emptySingleDeviceMap,
                                     /*rank=*/2, /*openDims=*/false),
      "Unreduced axes are not supported");

  xla::HloSharding namedFullUnreduced =
      xla::ParseSharding("{mesh['x'=2, 'y'=2, 'z'=2], unreduced}").value();
  EXPECT_DEATH(xla::sdy::convertToSdySharding(namedFullUnreduced, mesh,
                                              emptySingleDeviceMap, /*rank=*/2,
                                              /*openDims=*/false),
               "Unreduced axes are not supported");

  xla::HloSharding fullUnreduced = xla::HloSharding::Unreduced();
  EXPECT_DEATH(
      xla::sdy::convertToSdySharding(fullUnreduced, mesh, emptySingleDeviceMap,
                                     /*rank=*/2, /*openDims=*/false),
      "Unreduced axes are not supported");

  xla::HloSharding subgroupUnreduced =
      xla::ParseSharding(
          "{devices=[2,2,2]<=[8] last_tile_dims={manual, unreduced}}")
          .value();
  EXPECT_DEATH(xla::sdy::convertToSdySharding(subgroupUnreduced, mesh,
                                              emptySingleDeviceMap, /*rank=*/1,
                                              /*openDims=*/false),
               "Unreduced axes are not supported");

  xla::OpSharding opSharding;
  opSharding.set_type(xla::OpSharding::UNREDUCED);
  xla::Shape shape = xla::ShapeUtil::MakeShape(xla::F32, {2, 4});
  EXPECT_DEATH(
      xla::sdy::convertToSdySharding(opSharding, shape, /*openDims=*/false,
                                     /*inlineMesh=*/true),
      "Unreduced axes are not supported");
}

TEST(StablehloImportTest, NamedShardingSingleDevice) {
  MLIRContext context;
  loadAllRequiredDialects(&context);
  auto mesh = sdy::MeshAttr::get(&context, {});
  llvm::SmallDenseMap<int64_t, mlir::StringRef> singleDeviceMap;
  singleDeviceMap[3] = "single_device_3";

  xla::HloSharding singleDevice =
      xla::ParseSharding("{single_device[device_id=3]}").value();
  EXPECT_EQ(attributeToString(xla::sdy::convertToSdySharding(
                singleDevice, mesh, singleDeviceMap, /*rank=*/2,
                /*openDims=*/false, /*inlineMesh=*/false)),
            "#sdy.sharding<@single_device_3, []>");
  EXPECT_EQ(attributeToString(xla::sdy::convertToSdySharding(
                singleDevice, mesh, singleDeviceMap, /*rank=*/2,
                /*openDims=*/false, /*inlineMesh=*/true)),
            "#sdy.sharding<mesh<[], device_ids=[3]>, []>");
}

TEST(StablehloImportTest, NamedShardingInlineMeshPreservesDistinctMesh) {
  MLIRContext context;
  loadAllRequiredDialects(&context);
  SmallVector<sdy::MeshAxisAttr> axes;
  axes.emplace_back(mlir::sdy::MeshAxisAttr::get(&context, "x", 2));
  auto globalMesh = sdy::MeshAttr::get(&context, axes);
  llvm::SmallDenseMap<int64_t, mlir::StringRef> emptySingleDeviceMap;

  xla::HloSharding customSharding =
      xla::ParseSharding(
          "{mesh['a'=2, 'b'=4], device_ids=(7,6,5,4,3,2,1,0), "
          "[{'a'}, {'b':(1)2}]}")
          .value();
  EXPECT_EQ(attributeToString(xla::sdy::convertToSdySharding(
                customSharding, globalMesh, emptySingleDeviceMap, /*rank=*/2,
                /*openDims=*/false, /*inlineMesh=*/true)),
            "#sdy.sharding<mesh<[\"a\"=2, \"b\"=4], device_ids=[7, 6, 5, 4, 3, "
            "2, 1, 0]>, [{\"a\"}, {\"b\":(1)2}]>");
}

TEST(StablehloImportTest, ConvertOpShardingTupleMixedNamedMeshesInline) {
  xla::HloSharding elem0 =
      xla::ParseSharding("{mesh['x'=2], [{'x'}, {}]}").value();
  xla::HloSharding elem1 =
      xla::ParseSharding("{mesh['x'=2], device_ids=(1,0), [{}, {'x'}]}")
          .value();
  xla::Shape leafShape = xla::ShapeUtil::MakeShape(xla::F32, {4, 8});
  xla::Shape tupleShape =
      xla::ShapeUtil::MakeTupleShape({leafShape, leafShape});
  xla::HloSharding tupleSharding =
      xla::HloSharding::Tuple(tupleShape, {elem0, elem1});

  EXPECT_EQ(
      xla::sdy::convertToSdySharding(tupleSharding.ToProto(), tupleShape,
                                     /*openDims=*/false, /*inlineMesh=*/true),
      "#sdy.sharding_per_value<[<mesh<[\"x\"=2]>, [{\"x\"}, {}]>, "
      "<mesh<[\"x\"=2], device_ids=[1, 0]>, [{}, {\"x\"}]>]>");
}

}  // namespace
}  // namespace mlir::sdy
