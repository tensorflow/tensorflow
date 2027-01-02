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

#include "xla/pjrt/common_pjrt_client.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "benchmark/benchmark.h"  // IWYU pragma: keep
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/future.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/pjrt/abstract_tracked_device_buffer.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_raw_client.h"
#include "xla/pjrt/c/pjrt_c_api_status_utils.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/host_memory_allocator.h"
#include "xla/pjrt/host_memory_spaces.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_topology.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_topology_description.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/pjrt/raw_pjrt_client.h"
#include "xla/pjrt/strided_gather.h"
#include "xla/primitive_util.h"
#include "xla/runtime/device_id.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/types.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/profiler/lib/scoped_memory_debug_annotation.h"

namespace xla {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::SizeIs;

TEST(TransferIncarnationsTest, EmptySnapshotReturnsNullopt) {
  ASSERT_OK_AND_ASSIGN(auto transfer_incarnations,
                       TransferIncarnations(/*src_process_index=*/1,
                                            /*dst_process_index=*/2, {}));
  EXPECT_FALSE(transfer_incarnations.has_value());
}

TEST(TransferIncarnationsTest, SnapshotKeepsSourceThenDestination) {
  absl::flat_hash_map<TaskId, IncarnationId> incarnations = {
      {TaskId(2), IncarnationId(20)},
      {TaskId(1), IncarnationId(10)},
  };

  ASSERT_OK_AND_ASSIGN(
      auto forward,
      TransferIncarnations(/*src_process_index=*/2, /*dst_process_index=*/1,
                           incarnations));
  ASSERT_TRUE(forward.has_value());
  EXPECT_THAT(*forward, ElementsAre(IncarnationId(20), IncarnationId(10)));

  ASSERT_OK_AND_ASSIGN(
      auto swapped,
      TransferIncarnations(/*src_process_index=*/1, /*dst_process_index=*/2,
                           incarnations));
  ASSERT_TRUE(swapped.has_value());
  EXPECT_THAT(*swapped, ElementsAre(IncarnationId(10), IncarnationId(20)));
}

TEST(TransferIncarnationsTest, SameTaskKeepsBothIncarnations) {
  absl::flat_hash_map<TaskId, IncarnationId> incarnations = {
      {TaskId(3), IncarnationId(7)},
  };

  ASSERT_OK_AND_ASSIGN(
      auto transfer_incarnations,
      TransferIncarnations(/*src_process_index=*/3, /*dst_process_index=*/3,
                           incarnations));
  ASSERT_TRUE(transfer_incarnations.has_value());
  EXPECT_THAT(*transfer_incarnations,
              ElementsAre(IncarnationId(7), IncarnationId(7)));
}

TEST(TransferIncarnationsTest, MissingTaskFails) {
  absl::flat_hash_map<TaskId, IncarnationId> incarnations = {
      {TaskId(1), IncarnationId(10)},
  };

  EXPECT_THAT(TransferIncarnations(/*src_process_index=*/1,
                                   /*dst_process_index=*/2, incarnations),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

template <typename T>
Literal MakePatternLiteral(const Shape& shape, absl::Span<const T> palette) {
  Literal literal(shape);
  absl::Span<T> data = literal.data<T>();
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = palette[i % palette.size()];
  }
  return literal;
}

std::vector<uint8_t> PackLiteralBytes(const Literal& literal) {
  const PrimitiveType element_type = literal.shape().element_type();
  const int bit_width = primitive_util::BitWidth(element_type);
  const size_t num_elements =
      static_cast<size_t>(ShapeUtil::ElementsIn(literal.shape()));
  const size_t packed_bytes = CeilOfRatio<size_t>(num_elements, 8 / bit_width);
  std::vector<uint8_t> packed(packed_bytes, 0);
  absl::Span<const char> src(static_cast<const char*>(literal.untyped_data()),
                             num_elements);
  absl::Span<char> dst(reinterpret_cast<char*>(packed.data()), packed.size());
  primitive_util::PackIntN(element_type, src, dst);
  return packed;
}

TEST(CommonPjRtClientDelinearizeTest, SubBytePackedMatchingMinorToMajor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  auto* common_client = absl::down_cast<CommonPjRtClient*>(client.get());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());

  const std::vector<s4> s4_palette = {
      s4(-8), s4(-7), s4(-6), s4(-5), s4(-4), s4(-3), s4(-2), s4(-1),
      s4(0),  s4(1),  s4(2),  s4(3),  s4(4),  s4(5),  s4(6),  s4(7)};
  const std::vector<u4> u4_palette = {
      u4(0), u4(1), u4(2),  u4(3),  u4(4),  u4(5),  u4(6),  u4(7),
      u4(8), u4(9), u4(10), u4(11), u4(12), u4(13), u4(14), u4(15)};
  const std::vector<std::vector<int64_t>> dims_cases = {
      {}, {0}, {1}, {3, 5}, {4, 4}};

  for (const std::vector<int64_t>& dims : dims_cases) {
    for (int64_t mem_space :
         {Layout::kDefaultMemorySpace, Layout::kHostMemorySpace}) {
      Shape s4_host_shape = ShapeUtil::MakeShape(S4, dims);
      Literal expected_s4 = MakePatternLiteral<s4>(s4_host_shape, s4_palette);
      std::vector<uint8_t> packed_s4 = PackLiteralBytes(expected_s4);
      Shape s4_device_shape = s4_host_shape;
      s4_device_shape.mutable_layout()->set_element_size_in_bits(4);
      s4_device_shape.mutable_layout()->set_memory_space(mem_space);
      Literal actual_s4(s4_host_shape);
      EXPECT_THAT(common_client->Delinearize(packed_s4, s4_device_shape,
                                             &actual_s4, memory_space),
                  IsOk());
      EXPECT_EQ(actual_s4, expected_s4);

      if (ShapeUtil::ElementsIn(s4_host_shape) % 2 == 1) {
        // Non-zero high-nibble padding in the final packed byte must be masked.
        packed_s4.back() |= 0xF0;
        Literal actual_padded_s4(s4_host_shape);
        EXPECT_THAT(common_client->Delinearize(packed_s4, s4_device_shape,
                                               &actual_padded_s4, memory_space),
                    IsOk());
        EXPECT_EQ(actual_padded_s4, expected_s4);
      }

      Shape u4_host_shape = ShapeUtil::MakeShape(U4, dims);
      Literal expected_u4 = MakePatternLiteral<u4>(u4_host_shape, u4_palette);
      std::vector<uint8_t> packed_u4 = PackLiteralBytes(expected_u4);
      Shape u4_device_shape = u4_host_shape;
      u4_device_shape.mutable_layout()->set_element_size_in_bits(4);
      u4_device_shape.mutable_layout()->set_memory_space(mem_space);
      Literal actual_u4(u4_host_shape);
      EXPECT_THAT(common_client->Delinearize(packed_u4, u4_device_shape,
                                             &actual_u4, memory_space),
                  IsOk());
      EXPECT_EQ(actual_u4, expected_u4);
    }
  }

  const std::vector<s2> s2_palette = {s2(-2), s2(-1), s2(0), s2(1)};
  Shape s2_host_shape = ShapeUtil::MakeShape(S2, {3, 3});
  Literal expected_s2 = MakePatternLiteral<s2>(s2_host_shape, s2_palette);
  std::vector<uint8_t> packed_s2 = PackLiteralBytes(expected_s2);
  Shape s2_device_shape = s2_host_shape;
  s2_device_shape.mutable_layout()->set_element_size_in_bits(2);
  Literal actual_s2(s2_host_shape);
  EXPECT_THAT(common_client->Delinearize(packed_s2, s2_device_shape, &actual_s2,
                                         memory_space),
              IsOk());
  EXPECT_EQ(actual_s2, expected_s2);

  const std::vector<u2> u2_palette = {u2(0), u2(1), u2(2), u2(3)};
  Shape u2_host_shape = ShapeUtil::MakeShape(U2, {3, 3});
  Literal expected_u2 = MakePatternLiteral<u2>(u2_host_shape, u2_palette);
  std::vector<uint8_t> packed_u2 = PackLiteralBytes(expected_u2);
  Shape u2_device_shape = u2_host_shape;
  u2_device_shape.mutable_layout()->set_element_size_in_bits(2);
  Literal actual_u2(u2_host_shape);
  EXPECT_THAT(common_client->Delinearize(packed_u2, u2_device_shape, &actual_u2,
                                         memory_space),
              IsOk());
  EXPECT_EQ(actual_u2, expected_u2);
}

TEST(CommonPjRtClientDelinearizeTest,
     SubBytePackedNonDefaultMatchingMinorToMajor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  auto* common_client = absl::down_cast<CommonPjRtClient*>(client.get());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());

  Shape col_major_shape = ShapeUtil::MakeShapeWithDenseLayout(
      S4, {3, 5}, /*minor_to_major=*/{0, 1});
  const std::vector<s4> palette = {s4(-8), s4(-5), s4(-1), s4(0),
                                   s4(2),  s4(4),  s4(7)};
  Literal expected = MakePatternLiteral<s4>(col_major_shape, palette);
  std::vector<uint8_t> packed = PackLiteralBytes(expected);

  Shape device_shape = col_major_shape;
  device_shape.mutable_layout()->set_element_size_in_bits(4);
  device_shape.mutable_layout()->set_memory_space(Layout::kHostMemorySpace);

  Literal actual(col_major_shape);
  EXPECT_THAT(
      common_client->Delinearize(packed, device_shape, &actual, memory_space),
      IsOk());
  EXPECT_EQ(actual, expected);
}

TEST(CommonPjRtClientDelinearizeTest, SubBytePackedTransposedMinorToMajor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  auto* common_client = absl::down_cast<CommonPjRtClient*>(client.get());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());

  Literal row_major = LiteralUtil::CreateR2<s4>(
      {{s4(-8), s4(-3), s4(1)}, {s4(2), s4(5), s4(7)}});
  std::vector<uint8_t> packed = PackLiteralBytes(row_major);

  Shape device_shape = ShapeUtil::MakeShapeWithDenseLayout(
      S4, {2, 3}, /*minor_to_major=*/{1, 0});
  device_shape.mutable_layout()->set_element_size_in_bits(4);

  Literal actual(ShapeUtil::MakeShapeWithDenseLayout(
      S4, {2, 3}, /*minor_to_major=*/{0, 1}));
  EXPECT_THAT(
      common_client->Delinearize(packed, device_shape, &actual, memory_space),
      IsOk());
  // In {0, 1} layout, dimension 0 is minor: (0,0), (1,0), (0,1), (1,1), ...
  EXPECT_THAT(actual.data<s4>(),
              ElementsAre(s4(-8), s4(2), s4(-3), s4(5), s4(1), s4(7)));
}

TEST(CommonPjRtClientDelinearizeTest, HostMemorySpaceMatchingMinorToMajor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  auto* common_client = absl::down_cast<CommonPjRtClient*>(client.get());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());

  Literal expected =
      LiteralUtil::CreateR2<float>({{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}});
  Shape device_shape = expected.shape();
  device_shape.mutable_layout()->set_memory_space(Layout::kHostMemorySpace);

  absl::Span<const uint8_t> src_bytes(
      static_cast<const uint8_t*>(expected.untyped_data()),
      expected.size_bytes());
  Literal actual(expected.shape());
  EXPECT_THAT(common_client->Delinearize(src_bytes, device_shape, &actual,
                                         memory_space),
              IsOk());
  EXPECT_EQ(actual, expected);

  Shape empty_shape = ShapeUtil::MakeShape(F32, {0});
  Shape empty_device_shape = empty_shape;
  empty_device_shape.mutable_layout()->set_memory_space(
      Layout::kHostMemorySpace);
  Literal actual_empty(empty_shape);
  EXPECT_THAT(common_client->Delinearize(absl::Span<const uint8_t>(),
                                         empty_device_shape, &actual_empty,
                                         memory_space),
              IsOk());
  EXPECT_EQ(actual_empty, Literal(empty_shape));
}

TEST(CommonPjRtClientDelinearizeTest,
     SubByteHostMemoryForDeviceManagerRoundTrip) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtHostMemoryForDeviceManager* manager =
      client->GetPjRtHostMemoryForDeviceManager();
  ASSERT_NE(manager, nullptr);

  const std::vector<s4> palette = {s4(-8), s4(-5), s4(-1), s4(0),
                                   s4(2),  s4(4),  s4(7)};
  Shape host_shape = ShapeUtil::MakeShape(S4, {3, 5});
  Shape device_shape = host_shape;
  device_shape.mutable_layout()->set_element_size_in_bits(4);
  Literal expected = MakePatternLiteral<s4>(host_shape, palette);

  ASSERT_OK_AND_ASSIGN(
      PjRtChunk device_chunk,
      manager->ToDeviceLayout(expected.untyped_data(), expected.size_bytes(),
                              host_shape, device_shape));
  Literal actual(host_shape);
  EXPECT_THAT(manager->ToHostLayout(device_chunk.data(), device_chunk.size(),
                                    device_shape, actual.untyped_data(),
                                    actual.size_bytes(), host_shape),
              IsOk());
  EXPECT_EQ(actual, expected);
}

TEST(CommonPjRtClientDelinearizeTest,
     SubByteBufferFromHostLiteralToLiteralRoundTrip) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient({}));
  const std::vector<s4> palette = {s4(-8), s4(-5), s4(-1), s4(0),
                                   s4(2),  s4(4),  s4(7)};
  Shape host_shape = ShapeUtil::MakeShape(S4, {3, 5});
  Literal expected = MakePatternLiteral<s4>(host_shape, palette);

  for (PjRtMemorySpace* memory_space : client->memory_spaces()) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buffer,
                         client->BufferFromHostLiteral(expected, memory_space));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> actual,
                         buffer->ToLiteral().Await());
    EXPECT_EQ(*actual, expected);

    Layout col_major_device_layout = LayoutUtil::MakeLayout({0, 1});
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> col_major_buffer,
                         client->BufferFromHostLiteral(
                             expected, memory_space, &col_major_device_layout));
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> col_major_to_default,
                         col_major_buffer->ToLiteral().Await());
    EXPECT_EQ(*col_major_to_default, expected);

    Literal col_major_literal(ShapeUtil::MakeShapeWithDenseLayout(
        S4, {3, 5}, /*minor_to_major=*/{0, 1}));
    ASSERT_OK(col_major_buffer->ToLiteral(&col_major_literal).Await());
    EXPECT_EQ(col_major_literal, expected.Relayout(col_major_device_layout));
  }
}

TEST(CommonPjRtClientExecuteTest,
     MultiOutputBatchingPreservesAliasingMemorySpacesAndAnnotations) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * default_space,
                       device->default_memory_space());
  PjRtMemorySpace* pinned_host_space = nullptr;
  for (PjRtMemorySpace* ms : device->memory_spaces()) {
    if (ms->kind() == "pinned_host") {
      pinned_host_space = ms;
      break;
    }
  }
  ASSERT_NE(pinned_host_space, nullptr);

  constexpr absl::string_view kProgram = R"hlo(
    HloModule multi_output_batching, input_output_alias={ {1}: (0, {}, must-alias) }

    ENTRY main {
      p0 = s32[4]{0} parameter(0)
      p1 = s32[2]{0} parameter(1)
      c1 = s32[4]{0} constant({1, 2, 3, 4})
      c10 = s32[2]{0} constant({10, 20})
      out1 = s32[4]{0} add(p0, c1)
      host0 = s32[2]{0:S(5)} copy(p1)
      c10_host = s32[2]{0:S(5)} copy(c10)
      out0 = s32[2]{0:S(5)} add(host0, c10_host)
      out2 = s32[4]{0} multiply(out1, c1)
      out3 = s32[2]{0:S(5)} subtract(out0, c10_host)
      ROOT tuple = (s32[2]{0:S(5)}, s32[4]{0}, s32[4]{0}, s32[2]{0:S(5)})
          tuple(out0, out1, out2, out3)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kProgram, {}));
  XlaComputation computation(hlo_module->ToProto());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtLoadedExecutable> executable,
                       client->CompileAndLoad(computation, CompileOptions{}));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> arg0,
      client->BufferFromHostLiteral(
          LiteralUtil::CreateR1<int32_t>({10, 20, 30, 40}), default_space));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> arg1,
      client->BufferFromHostLiteral(LiteralUtil::CreateR1<int32_t>({5, 6}),
                                    default_space));

  tsl::profiler::ScopedMemoryDebugAnnotation outer_anno(
      "outer_op", /*step_id=*/42, "outer_region", /*data_type=*/7,
      []() { return std::string("outer_shape"); });

  ExecuteOptions execute_options = {};
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<PjRtBuffer>> results,
                       executable->ExecuteSharded({arg0.get(), arg1.get()},
                                                  device, execute_options));

  const tsl::profiler::MemoryDebugAnnotation& restored_anno =
      tsl::profiler::ScopedMemoryDebugAnnotation::CurrentAnnotation();
  EXPECT_EQ(restored_anno.pending_op_name, "outer_op");
  EXPECT_EQ(restored_anno.pending_step_id, 42);
  EXPECT_EQ(restored_anno.pending_region_type, "outer_region");
  EXPECT_EQ(restored_anno.pending_data_type, 7);
  EXPECT_EQ(restored_anno.pending_shape_func(0), "outer_shape");

  ASSERT_EQ(results.size(), 4);
  EXPECT_TRUE(arg0->IsDeleted());
  EXPECT_FALSE(arg1->IsDeleted());
  EXPECT_EQ(results[0]->memory_space(), pinned_host_space);
  EXPECT_EQ(results[1]->memory_space(), default_space);
  EXPECT_EQ(results[2]->memory_space(), default_space);
  EXPECT_EQ(results[3]->memory_space(), pinned_host_space);

  // Deleting individual outputs leaves remaining outputs in both memory spaces
  // intact.
  results[0]->Delete();
  results[1]->Delete();

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out2,
                       results[2]->ToLiteral().Await());
  EXPECT_THAT(out2->data<int32_t>(), ElementsAre(11, 44, 99, 176));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out3,
                       results[3]->ToLiteral().Await());
  EXPECT_THAT(out3->data<int32_t>(), ElementsAre(5, 6));
}

TEST(ExternalBufferAccessTest, CreateBufferFromExternalWriteWaitsForFuture) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());

  constexpr absl::string_view kAddOne = R"hlo(
    HloModule add_one
    ENTRY main {
      p0 = s32[4]{0} parameter(0)
      c = s32[4]{0} constant({1, 2, 3, 4})
      ROOT out = s32[4]{0} add(p0, c)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kAddOne, {}));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> executable,
      client->CompileAndLoad(XlaComputation(hlo_module->ToProto()),
                             CompileOptions{}));

  auto [write_promise, write_future] = MakePromise<>();
  PjRtRawBufferRef captured_raw;
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buffer,
                       client->CreateBufferFromExternalWrite(
                           shape, memory_space,
                           [&, write_future = std::move(write_future)](
                               PjRtRawBufferRef raw) mutable -> Future<> {
                             captured_raw = std::move(raw);
                             return std::move(write_future);
                           }));
  ASSERT_NE(captured_raw, nullptr);
  EXPECT_FALSE(buffer->GetReadyFuture().IsReady());

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<PjRtBuffer>> results,
      executable->ExecuteSharded({buffer.get()}, device, ExecuteOptions{}));
  ASSERT_EQ(results.size(), 1);
  Future<std::shared_ptr<Literal>> out_future = results[0]->ToLiteral();
  EXPECT_FALSE(out_future.IsReady());

  const int32_t kSrc[4] = {10, 20, 30, 40};
  EXPECT_THAT(
      captured_raw->CopyRawHostToDevice(kSrc, /*offset=*/0, sizeof(kSrc))
          .Await(),
      IsOk());
  write_promise.Set();

  EXPECT_THAT(buffer->GetReadyFuture().Await(), IsOk());
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out, out_future.Await());
  EXPECT_THAT(out->data<int32_t>(), ElementsAre(11, 22, 33, 44));
}

TEST(ExternalBufferAccessTest, CreateBufferFromExternalWriteErrorPoisons) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());

  auto [write_promise, write_future] = MakePromise<>();
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->CreateBufferFromExternalWrite(
          shape, memory_space,
          [write_future = std::move(write_future)](PjRtRawBufferRef) mutable {
            return std::move(write_future);
          }));

  Future<> ready = buffer->GetReadyFuture();
  EXPECT_FALSE(ready.IsReady());
  write_promise.Set(absl::UnavailableError("short external write"));
  EXPECT_THAT(ready.Await(), StatusIs(absl::StatusCode::kUnavailable));
}

TEST(ExternalBufferAccessTest,
     CreateBufferFromExternalWriteKeepsMemoryUntilWriteCompletes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());

  auto [write_promise, write_future] = MakePromise<>();
  void* raw_host_ptr = nullptr;
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buffer,
                       client->CreateBufferFromExternalWrite(
                           shape, memory_space,
                           [&, write_future = std::move(write_future)](
                               PjRtRawBufferRef raw) mutable -> Future<> {
                             raw_host_ptr = raw->GetHostPointer();
                             return std::move(write_future);
                           }));
  ASSERT_NE(raw_host_ptr, nullptr);

  // Deleting the PjRtBuffer while the external write is still in flight must
  // not free the underlying allocation until write_future resolves.
  buffer->Delete();
  const int32_t kSrc[4] = {1, 2, 3, 4};
  std::memcpy(raw_host_ptr, kSrc, sizeof(kSrc));
  write_promise.Set();
}

class ExternalWriteReleaseTest
    : public testing::TestWithParam<std::tuple<bool, absl::Status>> {};

TEST_P(ExternalWriteReleaseTest, DeleteInReadyCallbackReleasesAllocation) {
  // Track the one allocation made for the external write.
  class SingleBufferAllocator final : public HostMemoryAllocator {
   public:
    OwnedPtr Allocate(size_t size, const AllocateOptions&) override {
      if (size == 0 || size > sizeof(data_) ||
          in_use_.exchange(true, std::memory_order_acq_rel)) {
        return nullptr;
      }
      auto release = [](void*, void* arg) {
        auto* in_use = static_cast<std::atomic<bool>*>(arg);
        in_use->store(false, std::memory_order_release);
      };
      return OwnedPtr(data_, Deleter{.deleter = release, .arg = &in_use_});
    }

    bool in_use() const { return in_use_.load(std::memory_order_acquire); }

   private:
    std::atomic<bool> in_use_ = false;
    alignas(64) uint8_t data_[64] = {};
  };

  CpuClientOptions options;
  options.host_memory_allocator_factory = [](HostMemoryAllocator::Options) {
    return std::make_unique<SingleBufferAllocator>();
  };
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(std::move(options)));
  auto* allocator =
      absl::down_cast<SingleBufferAllocator*>(client->GetHostMemoryAllocator());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());
  const auto& [donate, write_status] = GetParam();
  const Shape shape = ShapeUtil::MakeShape(S32, {4});
  auto [write_promise, write_future] = MakePromise();
  std::unique_ptr<PjRtBuffer> buffer;
  if (donate) {
    ASSERT_OK_AND_ASSIGN(
        auto src, client->CreateUninitializedBuffer(shape, memory_space));
    ASSERT_OK_AND_ASSIGN(
        buffer, src->DonateToExternalWrite(
                    [&](PjRtRawBufferRef, Future<>) { return write_future; }));
  } else {
    ASSERT_OK_AND_ASSIGN(buffer,
                         client->CreateBufferFromExternalWrite(
                             shape, memory_space,
                             [&](PjRtRawBufferRef) { return write_future; }));
  }
  ASSERT_TRUE(allocator->in_use());

  // A waiter can run inline and need the memory for another allocation.
  auto [checked, done] = MakePromise();
  buffer->GetReadyFuture().OnReady(
      [&, checked = std::move(checked)](absl::Status status) mutable {
        EXPECT_EQ(status, write_status);
        buffer->Delete();
        EXPECT_FALSE(allocator->in_use());
        checked.Set();
      });
  write_promise.Set(write_status);
  EXPECT_OK(done.Await());
}

INSTANTIATE_TEST_SUITE_P(
    FreshOrDonated, ExternalWriteReleaseTest,
    testing::Combine(testing::Bool(),
                     testing::Values(absl::OkStatus(),
                                     absl::CancelledError("cancelled"))));

TEST(ExternalBufferAccessTest,
     RawBufferUsageWaitsForDefinitionAndDelaysDonatingExecute) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());

  constexpr absl::string_view kDonatingAdd = R"hlo(
    HloModule donating_add, input_output_alias={ {}: (0, {}, must-alias) }
    ENTRY main {
      p0 = s32[4]{0} parameter(0)
      c = s32[4]{0} constant({1, 1, 1, 1})
      ROOT out = s32[4]{0} add(p0, c)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kDonatingAdd, {}));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtLoadedExecutable> executable,
      client->CompileAndLoad(XlaComputation(hlo_module->ToProto()),
                             CompileOptions{}));

  auto [def_promise, def_future] = MakePromise<>();
  PjRtRawBufferRef src_raw;
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> src,
                       client->CreateBufferFromExternalWrite(
                           shape, memory_space,
                           [&, def_future = std::move(def_future)](
                               PjRtRawBufferRef raw) mutable {
                             src_raw = std::move(raw);
                             return std::move(def_future);
                           }));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer::RawBufferUsage> usage,
                       src->AcquireRawBufferUsage());
  ASSERT_NE(usage->raw_buffer(), nullptr);
  Future<> defined = usage->defined();
  EXPECT_FALSE(defined.IsReady());

  // Enqueue an in-place donating Execute() while the usage is still active.
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<PjRtBuffer>> donated_out,
      executable->ExecuteSharded({src.get()}, device, ExecuteOptions{}));
  EXPECT_TRUE(src->IsDeleted());
  EXPECT_FALSE(donated_out[0]->GetReadyFuture().IsReady());

  // Complete src's definition: `defined` becomes ready and the reader sees the
  // pre-donation contents, while the donating Execute() still waits for the
  // usage to end.
  const int32_t kInitial[4] = {10, 20, 30, 40};
  ASSERT_THAT(
      src_raw->CopyRawHostToDevice(kInitial, /*offset=*/0, sizeof(kInitial))
          .Await(),
      IsOk());
  def_promise.Set();
  ASSERT_THAT(defined.Await(), IsOk());
  int32_t observed[4] = {0, 0, 0, 0};
  ASSERT_THAT(
      usage->raw_buffer()
          ->CopyRawDeviceToHost(observed, /*offset=*/0, sizeof(observed))
          .Await(),
      IsOk());
  EXPECT_THAT(observed, ElementsAre(10, 20, 30, 40));
  EXPECT_FALSE(donated_out[0]->GetReadyFuture().IsReady());

  // Destroying the usage ends it and unblocks the donating Execute().
  usage.reset();
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> final_out,
                       donated_out[0]->ToLiteral().Await());
  EXPECT_THAT(final_out->data<int32_t>(), ElementsAre(11, 21, 31, 41));
}

TEST(ExternalBufferAccessTest, RawBufferUsageKeepsMemoryAcrossDelete) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(
          LiteralUtil::CreateR1<int32_t>({7, 8, 9, 10}), memory_space));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer::RawBufferUsage> usage,
                       buffer->AcquireRawBufferUsage());
  ASSERT_NE(usage->raw_buffer(), nullptr);
  EXPECT_THAT(usage->defined().Await(), IsOk());
  const void* raw_host_ptr = usage->raw_buffer()->GetHostPointer();
  ASSERT_NE(raw_host_ptr, nullptr);

  // Drop the PjRtBuffer before reading through the raw buffer. The usage keeps
  // the memory alive.
  buffer->Delete();
  int32_t copied[4] = {0, 0, 0, 0};
  std::memcpy(copied, raw_host_ptr, sizeof(copied));
  EXPECT_THAT(copied, ElementsAre(7, 8, 9, 10));
}

TEST(ExternalBufferAccessTest, AcquireRawBufferUsageFailsOnDeletedBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(LiteralUtil::CreateR1<int32_t>({1, 2}),
                                    memory_space));
  buffer->Delete();

  EXPECT_THAT(buffer->AcquireRawBufferUsage(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ExternalBufferAccessTest,
     DonateToExternalWriteWaitsForReadersAndDefinesNewBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(
          LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4}), memory_space));
  ASSERT_OK(buffer->GetReadyFuture().Await());

  // An external reader is still using the buffer.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer::RawBufferUsage> reader,
                       buffer->AcquireRawBufferUsage());

  auto [write_promise, write_future] = MakePromise<>();
  PjRtRawBufferRef raw;
  Future<> writable;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> new_buffer,
      buffer->DonateToExternalWrite(
          [&, write_future = std::move(write_future)](
              PjRtRawBufferRef cb_raw, Future<> cb_writable) mutable {
            raw = std::move(cb_raw);
            writable = std::move(cb_writable);
            return std::move(write_future);
          }));
  EXPECT_TRUE(buffer->IsDeleted());
  ASSERT_NE(raw, nullptr);
  // The reader is still there, so the write may not start yet.
  EXPECT_FALSE(writable.IsReady());
  EXPECT_FALSE(new_buffer->GetReadyFuture().IsReady());

  // The reader finishes. Now the write may start.
  reader.reset();
  ASSERT_THAT(writable.Await(), IsOk());
  EXPECT_FALSE(new_buffer->GetReadyFuture().IsReady());

  const int32_t kNew[4] = {5, 6, 7, 8};
  ASSERT_THAT(
      raw->CopyRawHostToDevice(kNew, /*offset=*/0, sizeof(kNew)).Await(),
      IsOk());
  write_promise.Set();
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> literal,
                       new_buffer->ToLiteral().Await());
  EXPECT_THAT(literal->data<int32_t>(), ElementsAre(5, 6, 7, 8));
}

TEST(ExternalBufferAccessTest, DonateToExternalWriteWaitsForDefinition) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());

  // `buffer` is not defined until `def_promise` is set.
  auto [def_promise, def_future] = MakePromise<>();
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->CreateBufferFromExternalWrite(
          shape, memory_space,
          [def_future = std::move(def_future)](PjRtRawBufferRef) mutable {
            return std::move(def_future);
          }));

  Future<> writable;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> new_buffer,
                       buffer->DonateToExternalWrite(
                           [&](PjRtRawBufferRef, Future<> cb_writable) {
                             writable = std::move(cb_writable);
                             return Future<>(absl::OkStatus());
                           }));
  EXPECT_FALSE(writable.IsReady());
  EXPECT_FALSE(new_buffer->GetReadyFuture().IsReady());

  def_promise.Set();
  EXPECT_THAT(writable.Await(), IsOk());
  EXPECT_THAT(new_buffer->GetReadyFuture().Await(), IsOk());
}

TEST(ExternalBufferAccessTest,
     DonateToExternalWritePrunesCompletedDefinitionEvents) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(LiteralUtil::CreateR1<int32_t>({1, 2}),
                                    memory_space));
  ASSERT_OK(buffer->GetReadyFuture().Await());

  ASSERT_OK_AND_ASSIGN(
      buffer, buffer->DonateToExternalWrite([](PjRtRawBufferRef, Future<>) {
        return Future<>(absl::OkStatus());
      }));
  ASSERT_OK(buffer->GetReadyFuture().Await());
  ASSERT_OK_AND_ASSIGN(
      buffer, buffer->DonateToExternalWrite([](PjRtRawBufferRef, Future<>) {
        return Future<>(absl::OkStatus());
      }));

  CommonPjRtBuffer::ScopedHold hold =
      absl::down_cast<CommonPjRtBuffer*>(buffer.get())
          ->GetBufferWithHold(CommonPjRtBuffer::ScopedHold::kUsage);
  ASSERT_OK(hold.status());
  EXPECT_THAT(hold.buffer()->definition_events(), SizeIs(1));
}

TEST(ExternalBufferAccessTest, DonateToExternalWriteErrorPoisonsNewBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(LiteralUtil::CreateR1<int32_t>({1, 2}),
                                    memory_space));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> new_buffer,
      buffer->DonateToExternalWrite([](PjRtRawBufferRef, Future<>) -> Future<> {
        return absl::UnavailableError("short write");
      }));
  EXPECT_THAT(new_buffer->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kUnavailable));
}

TEST(ExternalBufferAccessTest,
     DonateToExternalWriteOnErrorBufferCarriesItsError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());

  // A buffer with memory whose definition failed.
  Shape shape = ShapeUtil::MakeShape(S32, {4});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buffer,
                       client->CreateBufferFromExternalWrite(
                           shape, memory_space, [](PjRtRawBufferRef) {
                             return Future<>(absl::InternalError("bad write"));
                           }));

  Future<> writable;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> new_buffer,
                       buffer->DonateToExternalWrite(
                           [&](PjRtRawBufferRef, Future<> cb_writable) {
                             writable = std::move(cb_writable);
                             return Future<>(absl::OkStatus());
                           }));
  EXPECT_THAT(writable.Await(),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("bad write")));
  // The new buffer carries the error even though `cb` returned OK.
  EXPECT_THAT(new_buffer->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("bad write")));
}

TEST(ExternalBufferAccessTest, DonateToExternalWriteIgnoresFailedReaderError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(
          LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4}), memory_space));
  ASSERT_OK(buffer->GetReadyFuture().Await());

  // Start a D2H read whose destination future will fail, leaving an error on
  // the buffer's usage event.
  auto [dst_promise, dst_future] = MakePromise<void*>();
  Future<> d2h_future =
      buffer->CopyRawToHostFuture(std::move(dst_future), /*offset=*/0,
                                  /*transfer_size=*/4 * sizeof(int32_t));

  auto [write_promise, write_future] = MakePromise<>();
  PjRtRawBufferRef raw;
  Future<> writable;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> new_buffer,
      buffer->DonateToExternalWrite(
          [&, write_future = std::move(write_future)](
              PjRtRawBufferRef cb_raw, Future<> cb_writable) mutable {
            raw = std::move(cb_raw);
            writable = std::move(cb_writable);
            return std::move(write_future);
          }));
  EXPECT_FALSE(writable.IsReady());

  // Fail the earlier reader. `writable` should still become OK once the reader
  // finishes, and the new buffer should not inherit the reader's error.
  dst_promise.Set(absl::CancelledError("d2h cancelled"));
  EXPECT_THAT(d2h_future.Await(), StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(writable.Await(), IsOk());

  const int32_t kNew[4] = {5, 6, 7, 8};
  ASSERT_THAT(
      raw->CopyRawHostToDevice(kNew, /*offset=*/0, sizeof(kNew)).Await(),
      IsOk());
  write_promise.Set();
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> literal,
                       new_buffer->ToLiteral().Await());
  EXPECT_THAT(literal->data<int32_t>(), ElementsAre(5, 6, 7, 8));
}

TEST(ExternalBufferAccessTest,
     DonateToExternalWriteKeepsMemoryUntilWriteCompletes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(
          LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4}), memory_space));

  auto [write_promise, write_future] = MakePromise<>();
  void* raw_host_ptr = nullptr;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> new_buffer,
      buffer->DonateToExternalWrite(
          [&, write_future = std::move(write_future)](
              PjRtRawBufferRef raw, Future<> writable) mutable -> Future<> {
            EXPECT_THAT(writable.Await(), IsOk());
            raw_host_ptr = raw->GetHostPointer();
            return std::move(write_future);
          }));
  ASSERT_NE(raw_host_ptr, nullptr);

  // Deleting the new buffer while the write is still in flight must not free
  // the memory until write_future resolves.
  new_buffer->Delete();
  const int32_t kNew[4] = {5, 6, 7, 8};
  std::memcpy(raw_host_ptr, kNew, sizeof(kNew));
  write_promise.Set();
}

TEST(ExternalBufferAccessTest, DonateToExternalWriteFailsOnDeletedBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(LiteralUtil::CreateR1<int32_t>({1, 2}),
                                    memory_space));
  buffer->Delete();

  bool called = false;
  EXPECT_THAT(buffer->DonateToExternalWrite(
                  [&](PjRtRawBufferRef, Future<>) -> Future<> {
                    called = true;
                    return absl::OkStatus();
                  }),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_FALSE(called);
}

TEST(ExternalBufferAccessTest,
     DonateToExternalWriteFailsOnBufferWithExternalReference) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->BufferFromHostLiteral(LiteralUtil::CreateR1<int32_t>({1, 2}),
                                    memory_space));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer::ExternalReference> reference,
                       buffer->AcquireExternalReference());

  bool called = false;
  EXPECT_THAT(buffer->DonateToExternalWrite(
                  [&](PjRtRawBufferRef, Future<>) -> Future<> {
                    called = true;
                    return absl::OkStatus();
                  }),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("external reference")));
  EXPECT_FALSE(called);
  // The failed donation leaves the buffer unchanged.
  EXPECT_FALSE(buffer->IsDeleted());
}

TEST(ExternalBufferAccessTest, DonateToExternalWriteFailsOnImmutableBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());
  alignas(64) int32_t backing[4] = {1, 2, 3, 4};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      client->CreateViewOfDeviceBuffer(backing, ShapeUtil::MakeShape(S32, {4}),
                                       memory_space,
                                       /*on_delete_callback=*/nullptr,
                                       /*stream=*/std::nullopt,
                                       /*is_mutable=*/false));

  bool called = false;
  EXPECT_THAT(
      buffer->DonateToExternalWrite(
          [&](PjRtRawBufferRef, Future<>) -> Future<> {
            called = true;
            return absl::OkStatus();
          }),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("immutable")));
  EXPECT_FALSE(called);
  // The failed donation leaves the buffer unchanged.
  EXPECT_FALSE(buffer->IsDeleted());
}

TEST(ExternalBufferAccessTest,
     CreateBufferFromExternalWriteRejectsNonArrayShape) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * memory_space,
                       device->default_memory_space());

  bool called = false;
  EXPECT_THAT(client->CreateBufferFromExternalWrite(
                  ShapeUtil::MakeTokenShape(), memory_space,
                  [&](PjRtRawBufferRef) -> Future<> {
                    called = true;
                    return absl::OkStatus();
                  }),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_FALSE(called);
}

// NOLINTBEGIN(misc-include-cleaner): benchmark/benchmark.h is the public
// umbrella header across internal and OSS Google Benchmark versions.
void BM_DelinearizeInt4(benchmark::State& state) {
  const int64_t num_elements = state.range(0);
  absl::StatusOr<std::unique_ptr<PjRtClient>> client =
      GetXlaPjrtCpuClient(CpuClientOptions{});
  CHECK_OK(client);
  auto* common_client = absl::down_cast<CommonPjRtClient*>(client->get());
  absl::StatusOr<PjRtMemorySpace*> memory_space =
      (*client)->addressable_devices()[0]->default_memory_space();
  CHECK_OK(memory_space);

  Shape host_shape = ShapeUtil::MakeShape(S4, {num_elements});
  Shape device_shape = host_shape;
  device_shape.mutable_layout()->set_element_size_in_bits(4);

  const size_t packed_bytes =
      static_cast<size_t>(CeilOfRatio<int64_t>(num_elements, 2));
  std::vector<uint8_t> packed(packed_bytes, 0x78);
  Literal literal(host_shape);

  for (auto _ : state) {
    CHECK_OK(common_client->Delinearize(packed, device_shape, &literal,
                                        *memory_space));
    benchmark::DoNotOptimize(literal.untyped_data());
    benchmark::ClobberMemory();
  }
  state.SetBytesProcessed(state.iterations() * num_elements);
}

BENCHMARK(BM_DelinearizeInt4)->Arg(4096)->Arg(1 << 20)->Arg(64 << 20);
// NOLINTEND(misc-include-cleaner)

TEST(PjRtOnceCallbackTest, InvokesAndDestroysAcrossCApi) {
  int invoked_count = 0;
  auto token = std::make_shared<int>(42);
  std::weak_ptr<int> weak_token = token;

  PjRtOnceCallbackRef cb =
      MakeOnceCallback([&invoked_count, token = std::move(token)]() {
        EXPECT_EQ(*token, 42);
        ++invoked_count;
      });
  ASSERT_NE(cb, nullptr);

  PJRT_OnceCallback* raw = cb.release();
  EXPECT_EQ(cb, nullptr);
  ASSERT_NE(raw, nullptr);
  EXPECT_FALSE(weak_token.expired());

  PjRtOnceCallbackRef restored(static_cast<PjRtOnceCallbackInterface*>(raw));
  PjRtOnceCallbackInterface::Invoke(std::move(restored));
  EXPECT_EQ(restored, nullptr);
  EXPECT_EQ(invoked_count, 1);
  EXPECT_TRUE(weak_token.expired());
}

TEST(PjRtOnceCallbackTest, DestroysWithoutInvokingWhenDropped) {
  bool invoked = false;
  auto token = std::make_shared<int>(7);
  std::weak_ptr<int> weak_token = token;

  {
    PjRtOnceCallbackRef cb = MakeOnceCallback(
        [&invoked, token = std::move(token)]() { invoked = true; });
    PJRT_OnceCallback* raw = cb.release();
    PjRtOnceCallbackRef restored(static_cast<PjRtOnceCallbackInterface*>(raw));
    EXPECT_FALSE(weak_token.expired());
  }

  EXPECT_FALSE(invoked);
  EXPECT_TRUE(weak_token.expired());
}

TEST(PjRtOnceCallbackTest, EmptyCallablesProduceNullHandle) {
  void (*null_fn)() = nullptr;
  EXPECT_EQ(MakeOnceCallback(nullptr), nullptr);
  EXPECT_EQ(MakeOnceCallback(absl::AnyInvocable<void() &&>{}), nullptr);
  EXPECT_EQ(MakeOnceCallback(null_fn), nullptr);
}

TEST(PjRtFulfillAliasRawBufferCallbackTest,
     FulfillsErrorAndDestroysAcrossCApi) {
  absl::Status received_status;
  auto token = std::make_shared<int>(99);
  std::weak_ptr<int> weak_token = token;

  PjRtFulfillAliasRawBufferCallbackRef cb = MakeFulfillAliasRawBufferCallback(
      [&received_status, token = std::move(token)](
          absl::StatusOr<PjRtRawBufferRef> buf_or) -> absl::Status {
        EXPECT_EQ(*token, 99);
        EXPECT_FALSE(buf_or.ok());
        received_status = buf_or.status();
        return received_status;
      });
  ASSERT_NE(cb, nullptr);

  PJRT_FulfillAliasRawBufferCallback* raw = cb.release();
  ASSERT_NE(raw, nullptr);
  EXPECT_FALSE(weak_token.expired());

  PjRtFulfillAliasRawBufferCallbackRef restored(
      static_cast<PjRtFulfillAliasRawBufferCallbackInterface*>(raw));
  PjRtFulfillAliasRawBufferCallbackInterface::FulfillError(
      std::move(restored), absl::AbortedError("channel cancelled"));
  EXPECT_THAT(received_status,
              StatusIs(absl::StatusCode::kAborted, "channel cancelled"));
  EXPECT_TRUE(weak_token.expired());
}

TEST(PjRtFulfillAliasRawBufferCallbackTest, NullCApiInputsProduceErrors) {
  absl::Status buf_cb_status;
  PjRtFulfillAliasRawBufferCallbackRef buf_cb =
      MakeFulfillAliasRawBufferCallback(
          [&buf_cb_status](
              absl::StatusOr<PjRtRawBufferRef> buf_or) -> absl::Status {
            buf_cb_status = buf_or.status();
            return buf_cb_status;
          });
  PJRT_FulfillAliasRawBufferCallback* raw_buf_cb = buf_cb.release();
  PJRT_Error* c_err =
      raw_buf_cb->vtable->fulfill_buffer(raw_buf_cb, /*buffer=*/nullptr);
  EXPECT_THAT(pjrt::PjrtErrorToStatus(c_err),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(buf_cb_status, StatusIs(absl::StatusCode::kInvalidArgument));

  absl::Status err_cb_status;
  PjRtFulfillAliasRawBufferCallbackRef err_cb =
      MakeFulfillAliasRawBufferCallback(
          [&err_cb_status](
              absl::StatusOr<PjRtRawBufferRef> buf_or) -> absl::Status {
            err_cb_status = buf_or.status();
            return err_cb_status;
          });
  PJRT_FulfillAliasRawBufferCallback* raw_err_cb = err_cb.release();
  raw_err_cb->vtable->fulfill_error(raw_err_cb, /*error=*/nullptr);
  EXPECT_THAT(err_cb_status, StatusIs(absl::StatusCode::kInternal));
}

TEST(PjRtFulfillAliasRawBufferCallbackTest,
     DestroysWithoutFulfillingWhenDropped) {
  bool invoked = false;
  auto token = std::make_shared<int>(11);
  std::weak_ptr<int> weak_token = token;

  {
    PjRtFulfillAliasRawBufferCallbackRef cb = MakeFulfillAliasRawBufferCallback(
        [&invoked, token = std::move(token)](
            absl::StatusOr<PjRtRawBufferRef>) -> absl::Status {
          invoked = true;
          return absl::OkStatus();
        });
    PJRT_FulfillAliasRawBufferCallback* raw = cb.release();
    PjRtFulfillAliasRawBufferCallbackRef restored(
        static_cast<PjRtFulfillAliasRawBufferCallbackInterface*>(raw));
    EXPECT_FALSE(weak_token.expired());
  }

  EXPECT_FALSE(invoked);
  EXPECT_TRUE(weak_token.expired());
}

TEST(PjRtFulfillAliasRawBufferCallbackTest, EmptyCallableProducesNullHandle) {
  EXPECT_EQ(MakeFulfillAliasRawBufferCallback(nullptr), nullptr);
  EXPECT_EQ(MakeFulfillAliasRawBufferCallback(
                absl::AnyInvocable<absl::Status(
                    absl::StatusOr<PjRtRawBufferRef>) &&>{}),
            nullptr);
}

TEST(CommonPjRtClientTest, SwapMemorySpaceRejectsMakeUndonatable) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient({}));
  PjRtDevice* device = client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * swap_space,
                       device->memory_space_by_kind(SwapMemorySpace::kKind));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> swap_buf,
                       client->CreateUninitializedBuffer(
                           ShapeUtil::MakeShape(S32, {4}), swap_space));
  EXPECT_THAT(absl::down_cast<CommonPjRtClient*>(client.get())
                  ->MakeUndonatable(std::move(swap_buf)),
              StatusIs(absl::StatusCode::kUnimplemented));
}

std::unique_ptr<CommonPjRtClient> MakeClientWithHostAllocator(
    PJRT_HostMemoryAllocator* allocator) {
  struct RawClient : PJRT_RawClient {
    PJRT_HostMemoryAllocator* allocator = nullptr;
  };
  static const PJRT_RawClient_FunctionTable kVtable = []() {
    PJRT_RawClient_FunctionTable table = {};
    table.struct_size = PJRT_RawClient_FunctionTable_STRUCT_SIZE;
    table.instance_size = sizeof(RawClient);
    table.destroy =
        +[](PJRT_RawClient* client) { delete static_cast<RawClient*>(client); };
    table.quiesce = +[](PJRT_RawClient*) {};
    table.get_async_work_runner =
        +[](const PJRT_RawClient*) -> PJRT_AsyncWorkRunner* { return nullptr; };
    table.get_host_memory_allocator =
        +[](const PJRT_RawClient* client) -> PJRT_HostMemoryAllocator* {
      return static_cast<const RawClient*>(client)->allocator;
    };
    return table;
  }();
  auto raw_client = std::make_unique<RawClient>();
  raw_client->vtable = &kVtable;
  raw_client->allocator = allocator;
  PJRT_RawClient* c_raw_client = raw_client.release();
  return std::make_unique<CommonPjRtClient>(CommonPjRtClientArgs{
      .platform_id = 0,
      .platform_name = "test",
      .platform_version = "0",
      .process_index = 0,
      .topology = std::make_shared<CpuTopologyDescription>(
          /*platform_id=*/0, /*platform_name=*/"test",
          /*platform_version=*/"0",
          CpuTopology(/*cpu_devices=*/{}, cpu::TargetMachineOptions())),
      .raw_client =
          PjRtRawClientRef(static_cast<PjRtRawClientInterface*>(c_raw_client)),
      .kv_store = nullptr,
  });
}

TEST(CommonPjRtClientTest,
     GetHostMemoryAllocatorReturnsUnderlyingInProcessAllocator) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient({}));
  auto* common_client = absl::down_cast<CommonPjRtClient*>(client.get());
  PjRtHostMemoryAllocatorInterface* raw_allocator =
      common_client->raw_client()->GetHostMemoryAllocator();
  ASSERT_NE(raw_allocator, nullptr);
  HostMemoryAllocator* underlying = raw_allocator->AsHostMemoryAllocator();
  ASSERT_NE(underlying, nullptr);
  EXPECT_EQ(client->GetHostMemoryAllocator(), underlying);
}

TEST(CommonPjRtClientTest, GetHostMemoryAllocatorWrapsForeignCApiAllocator) {
  struct ForeignAllocator : PJRT_HostMemoryAllocator {
    size_t allocated_size = 0;
    int delete_count = 0;
  };
  static constexpr PJRT_HostMemoryAllocator_FunctionTable kAllocVtable = {
      /*struct_size=*/PJRT_HostMemoryAllocator_FunctionTable_STRUCT_SIZE,
      /*instance_size=*/sizeof(ForeignAllocator),
      /*extension_start=*/nullptr,
      /*destroy=*/+[](PJRT_HostMemoryAllocator*) {},
      /*allocate=*/
      +[](PJRT_HostMemoryAllocator* alloc, size_t size,
          const PJRT_HostMemoryAllocateOptions*,
          void (** out_deleter)(void* ptr, void* arg),
          void** out_deleter_arg) -> void* {
        auto* self = static_cast<ForeignAllocator*>(alloc);
        self->allocated_size = size;
        *out_deleter = +[](void* ptr, void* arg) {
          ++static_cast<ForeignAllocator*>(arg)->delete_count;
          delete[] static_cast<uint8_t*>(ptr);
        };
        *out_deleter_arg = self;
        return new uint8_t[size];
      },
  };
  ForeignAllocator foreign_alloc;
  foreign_alloc.vtable = &kAllocVtable;

  std::unique_ptr<CommonPjRtClient> client =
      MakeClientWithHostAllocator(&foreign_alloc);
  HostMemoryAllocator* allocator = client->GetHostMemoryAllocator();
  ASSERT_NE(allocator, nullptr);
  {
    HostMemoryAllocator::OwnedPtr ptr = allocator->Allocate(16);
    ASSERT_NE(ptr, nullptr);
    EXPECT_EQ(foreign_alloc.allocated_size, 16);
  }
  EXPECT_EQ(foreign_alloc.delete_count, 1);
}

TEST(CommonPjRtClientTest, GetHostMemoryAllocatorReturnsNullWhenAbsent) {
  std::unique_ptr<CommonPjRtClient> client =
      MakeClientWithHostAllocator(/*allocator=*/nullptr);
  EXPECT_EQ(client->GetHostMemoryAllocator(), nullptr);
}

absl::StatusOr<std::unique_ptr<CommonPjRtClient>> MakeMultiDeviceCpuClient(
    int num_devices) {
  CpuClientOptions options;
  options.cpu_device_count = num_devices;
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<PjRtClient> client,
                   GetXlaPjrtCpuClient(options));
  return absl::WrapUnique(absl::down_cast<CommonPjRtClient*>(client.release()));
}

absl::StatusOr<CommonPjRtClient::CopySource> CreateCopySource(PjRtBuffer& buf) {
  return absl::down_cast<CommonPjRtBufferImpl*>(&buf)->CreateCopySource();
}

TEST(PjRtTwoPhaseCopyTest, FanOutAndEarlySourceDeletion) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(3));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem1,
      client->addressable_devices()[1]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem2,
      client->addressable_devices()[2]->default_memory_space());

  const Literal literal =
      LiteralUtil::CreateR2<int32_t>({{1, 2, 3}, {4, 5, 6}});
  const Layout ascending = LayoutUtil::MakeLayout({0, 1});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buf,
      client->BufferFromHostLiteral(literal, mem0, &ascending));

  // Destination 1 is created before acquiring its source handle. Destination 2
  // is created after deleting `src_buf`.
  ASSERT_OK_AND_ASSIGN(
      (auto [dst_buf1, dst1]),
      client->CreateCopyDestination(literal.shape(), mem1, &ascending));
  EXPECT_FALSE(dst_buf1->GetReadyFuture().IsReady());

  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource src1,
                       CreateCopySource(*src_buf));
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource src2,
                       CreateCopySource(*src_buf));
  src_buf.reset();

  ASSERT_OK_AND_ASSIGN(
      (auto [dst_buf2, dst2]),
      client->CreateCopyDestination(literal.shape(), mem2, &ascending));
  std::move(src1).CopyTo(std::move(dst1));
  std::move(src2).CopyTo(std::move(dst2));

  for (const std::unique_ptr<PjRtBuffer>* dst_buf : {&dst_buf1, &dst_buf2}) {
    EXPECT_EQ((*dst_buf)->on_device_shape().layout(), ascending);
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out,
                         (*dst_buf)->ToLiteral().Await());
    EXPECT_EQ(*out, literal);
  }
}

TEST(PjRtTwoPhaseCopyTest, DroppedSourceAllowsDonation) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(1));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  const Literal src_lit = LiteralUtil::CreateR1<int32_t>({10, 20});
  const Literal overwrite_lit = LiteralUtil::CreateR1<int32_t>({30, 40});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> src_buf,
                       client->BufferFromHostLiteral(src_lit, mem0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> overwrite_buf,
                       client->BufferFromHostLiteral(overwrite_lit, mem0));
  {
    ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource unused_src,
                         CreateCopySource(*src_buf));
  }

  // Move-assigning over a live `CopySource` releases its hold on `src_buf` too.
  std::optional<CommonPjRtClient::CopySource> src_slot;
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource replaced_src,
                       CreateCopySource(*src_buf));
  src_slot = std::move(replaced_src);
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource replacement_src,
                       CreateCopySource(*overwrite_buf));
  src_slot = std::move(replacement_src);

  ASSERT_OK_AND_ASSIGN((auto [reused, donated_dst]),
                       client->CreateCopyDestination(src_buf.get()));
  std::move(*src_slot).CopyTo(std::move(donated_dst));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out,
                       reused->ToLiteral().Await());
  EXPECT_EQ(*out, overwrite_lit);

  EXPECT_THAT(CreateCopySource(*src_buf),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(PjRtTwoPhaseCopyTest, DestinationSetErrorAndDrop) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(1));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  const Literal literal = LiteralUtil::CreateR2<int32_t>({{1, 2}, {3, 4}});
  const Shape& shape = literal.shape();

  ASSERT_OK_AND_ASSIGN(
      (auto [failed_buf, failed_dst]),
      client->CreateCopyDestination(shape, mem0, /*layout=*/nullptr));
  std::move(failed_dst).SetError(absl::AbortedError("copy cancelled"));
  EXPECT_THAT(
      failed_buf->GetReadyFuture().Await(),
      StatusIs(absl::StatusCode::kAborted, HasSubstr("copy cancelled")));

  std::unique_ptr<PjRtBuffer> dropped_buf;
  {
    ASSERT_OK_AND_ASSIGN(
        (auto [buf, dst]),
        client->CreateCopyDestination(shape, mem0, /*layout=*/nullptr));
    dropped_buf = std::move(buf);
  }
  EXPECT_THAT(dropped_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kCancelled,
                       HasSubstr("destroyed before fulfillment")));

  // Move-assigning over a live `CopyDestination` cancels its buffer and
  // transfers ownership of the new destination.
  std::optional<CommonPjRtClient::CopyDestination> dst_slot;
  ASSERT_OK_AND_ASSIGN(
      (auto [overwritten_buf, overwritten_dst]),
      client->CreateCopyDestination(shape, mem0, /*layout=*/nullptr));
  dst_slot = std::move(overwritten_dst);
  ASSERT_OK_AND_ASSIGN(
      (auto [assigned_buf, assigned_dst]),
      client->CreateCopyDestination(shape, mem0, /*layout=*/nullptr));
  dst_slot = std::move(assigned_dst);
  EXPECT_THAT(overwritten_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kCancelled,
                       HasSubstr("destroyed before fulfillment")));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> src_buf,
                       client->BufferFromHostLiteral(literal, mem0));
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource src,
                       CreateCopySource(*src_buf));
  std::move(src).CopyTo(*std::move(dst_slot));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out,
                       assigned_buf->ToLiteral().Await());
  EXPECT_EQ(*out, literal);
}

TEST(PjRtTwoPhaseCopyTest, DonatedDestination) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(2));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem1,
      client->addressable_devices()[1]->default_memory_space());

  const Layout ascending = LayoutUtil::MakeLayout({0, 1});
  const Shape ascending_shape = ShapeUtil::MakeShapeWithDenseLayout(
      S32, {2, 2}, ascending.minor_to_major());

  // Donated destination reuses the backing storage and preserves its layout.
  alignas(64) int32_t backing[4] = {10, 20, 30, 40};
  std::atomic<bool> backing_deleted = false;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> donated_buf,
      client->CreateViewOfDeviceBuffer(
          backing, ascending_shape, mem1,
          [&] { backing_deleted.store(true, std::memory_order_release); },
          /*stream=*/std::nullopt, /*is_mutable=*/true));
  const Literal new_lit = LiteralUtil::CreateR2<int32_t>({{1, 2}, {3, 4}});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> src_buf,
      client->BufferFromHostLiteral(new_lit, mem0, &ascending));
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource src,
                       CreateCopySource(*src_buf));
  ASSERT_OK_AND_ASSIGN((auto [dst_buf, dst]),
                       client->CreateCopyDestination(donated_buf.get()));
  EXPECT_TRUE(donated_buf->IsDeleted());
  std::move(src).CopyTo(std::move(dst));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> dst_out,
                       dst_buf->ToLiteral().Await());
  EXPECT_EQ(*dst_out, new_lit);
  EXPECT_EQ(dst_buf->on_device_shape().layout(), ascending);
  // `{0, 1}` column-major layout stores `{{1, 2}, {3, 4}}` as `{1, 3, 2, 4}`.
  EXPECT_THAT(backing, ElementsAre(1, 3, 2, 4));

  // Two-phase self-donation does not deadlock on its own usage event and reuses
  // the same backing memory.
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource self_src,
                       CreateCopySource(*dst_buf));
  ASSERT_OK_AND_ASSIGN((auto [self_dst_buf, self_dst]),
                       client->CreateCopyDestination(dst_buf.get()));
  std::move(self_src).CopyTo(std::move(self_dst));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> self_out,
                       self_dst_buf->ToLiteral().Await());
  EXPECT_EQ(*self_out, new_lit);
  EXPECT_FALSE(backing_deleted.load(std::memory_order_acquire));

  // `SetError` fails immediately while deferring raw-buffer release until the
  // donated buffer's pending dependency completes.
  auto [dep_promise, dep_future] = MakePromise<>();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> dep_buf,
      self_dst_buf->DonateWithControlDependency(std::move(dep_future)));
  ASSERT_OK_AND_ASSIGN((auto [cancelled_buf, cancelled_dst]),
                       client->CreateCopyDestination(dep_buf.get()));
  std::move(cancelled_dst).SetError(absl::AbortedError("cancel donated"));
  EXPECT_THAT(cancelled_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kAborted));
  cancelled_buf.reset();
  dep_buf.reset();
  self_dst_buf.reset();
  dst_buf.reset();
  donated_buf.reset();
  EXPECT_FALSE(backing_deleted.load(std::memory_order_acquire));
  dep_promise.Set();
  EXPECT_TRUE(backing_deleted.load(std::memory_order_acquire));

  // An error on a donated destination propagates asynchronously (both with a
  // backing raw buffer and for predetermined-error buffers with a null raw
  // buffer) without failing reads of the source buffer.
  auto make_null_raw_error_buffer =
      [&](absl::Status error) -> absl::StatusOr<std::unique_ptr<PjRtBuffer>> {
    ABSL_ASSIGN_OR_RETURN(
        PjRtDeviceEventRef err_event,
        client->CreateDeviceEvent(mem1, Future<>(std::move(error))));
    return client->DefineBuffer(ascending_shape, mem1, /*raw_buffer=*/{},
                                {std::move(err_event)});
  };
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> null_raw_err,
      make_null_raw_error_buffer(absl::DataLossError("predetermined dst")));
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource null_raw_src,
                       CreateCopySource(*src_buf));
  ASSERT_OK_AND_ASSIGN((auto [null_raw_out_buf, null_raw_out_dst]),
                       client->CreateCopyDestination(null_raw_err.get()));
  EXPECT_TRUE(null_raw_err->IsDeleted());
  std::move(null_raw_src).CopyTo(std::move(null_raw_out_dst));
  EXPECT_THAT(
      null_raw_out_buf->GetReadyFuture().Await(),
      StatusIs(absl::StatusCode::kDataLoss, HasSubstr("predetermined dst")));

  // One-phase `CopyToMemorySpace(donated_dst)` and `SetError` on a
  // null-raw-buffer donated destination.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> null_raw_err_direct,
      make_null_raw_error_buffer(absl::DataLossError("predetermined direct")));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> null_raw_direct_out,
                       src_buf->CopyToMemorySpace(null_raw_err_direct.get()));
  EXPECT_TRUE(null_raw_err_direct->IsDeleted());
  EXPECT_THAT(
      null_raw_direct_out->GetReadyFuture().Await(),
      StatusIs(absl::StatusCode::kDataLoss, HasSubstr("predetermined direct")));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> null_raw_err_cancel,
      make_null_raw_error_buffer(absl::DataLossError("predetermined cancel")));
  ASSERT_OK_AND_ASSIGN(
      (auto [null_raw_cancel_buf, null_raw_cancel_dst]),
      client->CreateCopyDestination(null_raw_err_cancel.get()));
  std::move(null_raw_cancel_dst)
      .SetError(absl::AbortedError("cancel null raw"));
  EXPECT_THAT(null_raw_cancel_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kAborted));

  // Donating a null-raw-buffer destination with no error events fails the
  // output with `InternalError`.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> no_raw_buf,
      client->DefineBuffer(ascending_shape, mem1, /*raw_buffer=*/{},
                           /*definition_device_events=*/{}));
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource no_raw_src,
                       CreateCopySource(*src_buf));
  ASSERT_OK_AND_ASSIGN((auto [no_raw_out_buf, no_raw_out_dst]),
                       client->CreateCopyDestination(no_raw_buf.get()));
  EXPECT_TRUE(no_raw_buf->IsDeleted());
  std::move(no_raw_src).CopyTo(std::move(no_raw_out_dst));
  EXPECT_THAT(no_raw_out_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kInternal));

  // Raw-buffer-backed error buffer (CPU sets `supports_predetermined_error` to
  // false in `CreateErrorBuffer`), including with default layout mismatching
  // `src_buf`'s layout.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> err_donated,
      client->CreateErrorBuffer(absl::DataLossError("bad donated"),
                                ShapeUtil::MakeShape(S32, {2, 2}), mem1));
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource err_dst_src,
                       CreateCopySource(*src_buf));
  ASSERT_OK_AND_ASSIGN((auto [err_out_buf, err_out_dst]),
                       client->CreateCopyDestination(err_donated.get()));
  std::move(err_dst_src).CopyTo(std::move(err_out_dst));
  EXPECT_THAT(err_out_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kDataLoss, HasSubstr("bad donated")));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> src_still_ok,
                       src_buf->ToLiteral().Await());
  EXPECT_EQ(*src_still_ok, new_lit);

  // `src_buf` stays donatable after failed donated-destination copies.
  const Literal overwrite_lit =
      LiteralUtil::CreateR2<int32_t>({{5, 6}, {7, 8}});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> overwrite_buf,
      client->BufferFromHostLiteral(overwrite_lit, mem1, &ascending));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> reused_src_buf,
      overwrite_buf->CopyToMemorySpace(/*donated_dst=*/src_buf.get()));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> reused_src_out,
                       reused_src_buf->ToLiteral().Await());
  EXPECT_EQ(*reused_src_out, overwrite_lit);

  // Copying from a deleted source fails without consuming `donated_dst`.
  EXPECT_THAT(src_buf->CopyToMemorySpace(/*donated_dst=*/reused_src_buf.get()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_FALSE(reused_src_buf->IsDeleted());

  // Invalid donations fail without consuming eligible buffers.
  EXPECT_THAT(client->CreateCopyDestination(/*donated_dst=*/nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));
  alignas(64) int32_t immutable_backing[4] = {5, 6, 7, 8};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> immutable_buf,
      client->CreateViewOfDeviceBuffer(immutable_backing, ascending_shape, mem1,
                                       /*on_delete_callback=*/nullptr,
                                       /*stream=*/std::nullopt,
                                       /*is_mutable=*/false));
  EXPECT_THAT(
      client->CreateCopyDestination(immutable_buf.get()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("immutable")));
  EXPECT_FALSE(immutable_buf->IsDeleted());
}

TEST(PjRtTwoPhaseCopyTest, DonatedDestinationSetErrorWaitsForPendingReader) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(1));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  const Shape shape = ShapeUtil::MakeShape(S32, {4});
  alignas(64) int32_t backing[4] = {1, 2, 3, 4};
  std::atomic<bool> backing_deleted = false;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> donated_buf,
      client->CreateViewOfDeviceBuffer(
          backing, shape, mem0,
          [&] { backing_deleted.store(true, std::memory_order_release); },
          /*stream=*/std::nullopt, /*is_mutable=*/true));

  // Attach a usage event without retaining an extra raw-buffer ref so only
  // CopyDestination::SetError keeps `backing` alive.
  PjRtDeviceEventPromiseRef usage_promise;
  PjRtDeviceEventRef usage_event;
  ASSERT_OK_AND_ASSIGN(std::tie(usage_promise, usage_event),
                       client->CreateLinkedEventPromise(mem0, "reader"));
  auto* common_buf = absl::down_cast<CommonPjRtBuffer*>(donated_buf.get());
  CommonPjRtBuffer::ScopedHold usage_hold =
      common_buf->GetBufferWithHold(CommonPjRtBuffer::ScopedHold::kUsage);
  ASSERT_TRUE(usage_hold.ok());
  usage_hold.ConvertUsageHold(std::move(usage_event));

  ASSERT_OK_AND_ASSIGN((auto [cancelled_buf, cancelled_dst]),
                       client->CreateCopyDestination(donated_buf.get()));
  std::move(cancelled_dst).SetError(absl::AbortedError("cancel donated"));
  EXPECT_THAT(cancelled_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kAborted));
  cancelled_buf.reset();
  donated_buf.reset();
  EXPECT_FALSE(backing_deleted.load(std::memory_order_acquire));

  usage_promise.SetError(absl::CancelledError("reader cancelled"));
  EXPECT_TRUE(backing_deleted.load(std::memory_order_acquire));
}

TEST(PjRtTwoPhaseCopyTest, SelfDonationIgnoresPendingFailedReader) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(1));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  const Literal literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buf,
                       client->BufferFromHostLiteral(literal, mem0));
  ASSERT_OK(buf->GetReadyFuture().Await());

  auto [dst_promise, dst_future] = MakePromise<void*>();
  Future<> d2h_future = buf->CopyRawToHostFuture(
      std::move(dst_future), /*offset=*/0, /*transfer_size=*/sizeof(int32_t));

  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource self_src,
                       CreateCopySource(*buf));
  ASSERT_OK_AND_ASSIGN((auto [self_dst_buf, self_dst]),
                       client->CreateCopyDestination(buf.get()));
  std::move(self_src).CopyTo(std::move(self_dst));
  EXPECT_FALSE(self_dst_buf->GetReadyFuture().IsReady());

  dst_promise.Set(absl::CancelledError("d2h cancelled"));
  EXPECT_THAT(d2h_future.Await(), StatusIs(absl::StatusCode::kCancelled));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out,
                       self_dst_buf->ToLiteral().Await());
  EXPECT_EQ(*out, literal);
}

TEST(PjRtTwoPhaseCopyTest,
     DirectSelfDonationPreservesPendingReaderAndIgnoresError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(1));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  const Literal initial_literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  const Literal src_literal = LiteralUtil::CreateR1<int32_t>({5, 6, 7, 8});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buf,
                       client->BufferFromHostLiteral(initial_literal, mem0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> src,
                       client->BufferFromHostLiteral(src_literal, mem0));
  ASSERT_OK(buf->GetReadyFuture().Await());
  ASSERT_OK(src->GetReadyFuture().Await());

  auto [dst_promise, dst_future] = MakePromise<void*>();
  Future<> d2h_future = buf->CopyRawToHostFuture(
      std::move(dst_future), /*offset=*/0, /*transfer_size=*/sizeof(int32_t));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> self_copied,
                       buf->CopyToMemorySpace(buf.get()));
  EXPECT_TRUE(buf->IsDeleted());
  // The pending reader stays a usage event rather than blocking readiness.
  EXPECT_TRUE(self_copied->GetReadyFuture().IsReady());
  EXPECT_OK(self_copied->GetReadyFuture().Await());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> overwritten,
                       src->CopyToMemorySpace(self_copied.get()));
  EXPECT_FALSE(overwritten->GetReadyFuture().IsReady());

  dst_promise.Set(absl::CancelledError("d2h cancelled"));
  EXPECT_THAT(d2h_future.Await(), StatusIs(absl::StatusCode::kCancelled));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out,
                       overwritten->ToLiteral().Await());
  EXPECT_EQ(*out, src_literal);
}

TEST(PjRtTwoPhaseCopyTest, NullRawSourceWaitsForAndIgnoresFailedDstReader) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(1));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  const Shape shape = ShapeUtil::MakeShape(S32, {4});
  // Leave source definition events empty so an erroneously checked reader
  // error would surface as CANCELLED instead of the INTERNAL fallback.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> null_raw_src_buf,
      client->DefineBuffer(shape, mem0, /*raw_buffer=*/{}, {}));
  const Literal initial_literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> donated_buf,
                       client->BufferFromHostLiteral(initial_literal, mem0));
  ASSERT_OK(donated_buf->GetReadyFuture().Await());

  auto [dst_promise, dst_future] = MakePromise<void*>();
  Future<> d2h_future = donated_buf->CopyRawToHostFuture(
      std::move(dst_future), /*offset=*/0, /*transfer_size=*/sizeof(int32_t));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> out_buf,
                       null_raw_src_buf->CopyToMemorySpace(donated_buf.get()));
  EXPECT_FALSE(out_buf->GetReadyFuture().IsReady());

  dst_promise.Set(absl::CancelledError("d2h cancelled"));
  EXPECT_THAT(d2h_future.Await(), StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(out_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("raw_buffer is nullptr")));
}

TEST(PjRtTwoPhaseCopyTest, CopyFromCpuDonatedDstIgnoresPendingFailedReader) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(1));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  const Literal src_literal = LiteralUtil::CreateR1<int32_t>({5, 6, 7, 8});
  const Literal initial_literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> src_buf,
                       client->BufferFromHostLiteral(src_literal, mem0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> donated_buf,
                       client->BufferFromHostLiteral(initial_literal, mem0));
  ASSERT_OK(src_buf->GetReadyFuture().Await());
  ASSERT_OK(donated_buf->GetReadyFuture().Await());

  auto [dst_promise, dst_future] = MakePromise<void*>();
  Future<> d2h_future = donated_buf->CopyRawToHostFuture(
      std::move(dst_future), /*offset=*/0, /*transfer_size=*/sizeof(int32_t));

  auto* common_src = absl::down_cast<CommonPjRtBufferImpl*>(src_buf.get());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> out_buf,
      common_src->CopyFromCpuToMemorySpace(donated_buf->on_device_shape(), mem0,
                                           donated_buf.get()));
  EXPECT_FALSE(out_buf->GetReadyFuture().IsReady());

  dst_promise.Set(absl::CancelledError("d2h cancelled"));
  EXPECT_THAT(d2h_future.Await(), StatusIs(absl::StatusCode::kCancelled));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> out,
                       out_buf->ToLiteral().Await());
  EXPECT_EQ(*out, src_literal);
}

TEST(PjRtTwoPhaseCopyTest, SourceErrorPropagationIntoMismatchedLayout) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(2));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem1,
      client->addressable_devices()[1]->default_memory_space());
  const Shape shape = ShapeUtil::MakeShape(S32, {2, 2});
  const Layout ascending = LayoutUtil::MakeLayout({0, 1});

  // Default-layout `CreateErrorBuffer` (no backing raw buffer).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> error_src,
                       client->CreateErrorBuffer(
                           absl::DataLossError("bad source"), shape, mem0));
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource src,
                       CreateCopySource(*error_src));
  ASSERT_OK_AND_ASSIGN((auto [dst_buf, dst]),
                       client->CreateCopyDestination(shape, mem1, &ascending));
  std::move(src).CopyTo(std::move(dst));
  EXPECT_THAT(dst_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kDataLoss, HasSubstr("bad source")));

  // Default-layout failed buffer with a backing raw buffer.
  const PjRtClient::ShapeSpec shape_spec{S32, DimensionVector{2, 2}};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtClient::AsyncHostToDeviceTransferManager> h2d,
      client->CreateBuffersForAsyncHostToDevice(
          {shape_spec}, /*device_layouts=*/std::nullopt, mem0));
  std::unique_ptr<PjRtBuffer> h2d_src_buf = h2d->RetrieveBuffer(0);
  h2d->SetBufferError(0, absl::DataLossError("failed h2d"));
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource h2d_src,
                       CreateCopySource(*h2d_src_buf));
  ASSERT_OK_AND_ASSIGN((auto [h2d_dst_buf, h2d_dst]),
                       client->CreateCopyDestination(shape, mem1, &ascending));
  std::move(h2d_src).CopyTo(std::move(h2d_dst));
  EXPECT_THAT(h2d_dst_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kDataLoss, HasSubstr("failed h2d")));
}

TEST(PjRtTwoPhaseCopyTest, IncompatibleDestination) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client0,
                       MakeMultiDeviceCpuClient(2));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client1,
                       MakeMultiDeviceCpuClient(1));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const c0_mem0,
      client0->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const c0_mem1,
      client0->addressable_devices()[1]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const c1_mem0,
      client1->addressable_devices()[0]->default_memory_space());

  const Literal literal = LiteralUtil::CreateR2<int32_t>({{1, 2}, {3, 4}});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> src_buf,
                       client0->BufferFromHostLiteral(literal, c0_mem0));

  const Layout ascending = LayoutUtil::MakeLayout({0, 1});
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource layout_mismatch_src,
                       CreateCopySource(*src_buf));
  ASSERT_OK_AND_ASSIGN(
      (auto [layout_mismatch_buf, layout_mismatch_dst]),
      client0->CreateCopyDestination(literal.shape(), c0_mem1, &ascending));
  std::move(layout_mismatch_src).CopyTo(std::move(layout_mismatch_dst));
  EXPECT_THAT(layout_mismatch_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("matching on-device shapes")));

  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource cross_client_src,
                       CreateCopySource(*src_buf));
  ASSERT_OK_AND_ASSIGN((auto [cross_client_buf, cross_client_dst]),
                       client1->CreateCopyDestination(literal.shape(), c1_mem0,
                                                      /*layout=*/nullptr));
  std::move(cross_client_src).CopyTo(std::move(cross_client_dst));
  EXPECT_THAT(cross_client_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("same CommonPjRtClient")));
  EXPECT_THAT(client1->CreateCopyDestination(src_buf.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("not attached to this client")));
  EXPECT_FALSE(src_buf->IsDeleted());

  EXPECT_THAT(absl::down_cast<CommonPjRtBufferImpl*>(src_buf.get())
                  ->DirectCopyToMemorySpace(c1_mem0),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("same CommonPjRtClient")));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> c1_buf,
                       client1->BufferFromHostLiteral(literal, c1_mem0));
  EXPECT_THAT(absl::down_cast<CommonPjRtBufferImpl*>(src_buf.get())
                  ->DirectCopyToMemorySpace(c1_buf.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("same CommonPjRtClient")));
  EXPECT_FALSE(c1_buf->IsDeleted());

  ASSERT_OK_AND_ASSIGN((auto [self_buf, self_dst]),
                       client0->CreateCopyDestination(literal.shape(), c0_mem0,
                                                      /*layout=*/nullptr));
  ASSERT_OK_AND_ASSIGN(CommonPjRtClient::CopySource self_src,
                       CreateCopySource(*self_buf));
  std::move(self_src).CopyTo(std::move(self_dst));
  EXPECT_THAT(self_buf->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("depends on destination")));

  // `src_buf` remains donatable after rejected copies.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> overwrite,
                       client0->BufferFromHostLiteral(literal, c0_mem0));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> reused,
      overwrite->CopyToMemorySpace(/*donated_dst=*/src_buf.get()));
  EXPECT_THAT(reused->GetReadyFuture().Await(), IsOk());
}

class FakeExecutableA : public PjRtExecutable {
 public:
  explicit FakeExecutableA(int* destroy_count)
      : destroy_count_(destroy_count) {}
  ~FakeExecutableA() override { ++(*destroy_count_); }
  int num_replicas() const override { return 1; }
  int num_partitions() const override { return 1; }
  int64_t SizeOfGeneratedCodeInBytes() const override { return 0; }
  absl::string_view name() const override { return "fake_a"; }
  absl::StatusOr<std::vector<std::vector<absl::string_view>>>
  GetParameterMemoryKinds() const override {
    return std::vector<std::vector<absl::string_view>>{};
  }
  absl::StatusOr<std::vector<std::vector<absl::string_view>>>
  GetOutputMemoryKinds() const override {
    return std::vector<std::vector<absl::string_view>>{};
  }

 private:
  int* destroy_count_;
};

class FakeExecutableB : public PjRtExecutable {
 public:
  int num_replicas() const override { return 1; }
  int num_partitions() const override { return 1; }
  int64_t SizeOfGeneratedCodeInBytes() const override { return 0; }
  absl::string_view name() const override { return "fake_b"; }
  absl::StatusOr<std::vector<std::vector<absl::string_view>>>
  GetParameterMemoryKinds() const override {
    return std::vector<std::vector<absl::string_view>>{};
  }
  absl::StatusOr<std::vector<std::vector<absl::string_view>>>
  GetOutputMemoryKinds() const override {
    return std::vector<std::vector<absl::string_view>>{};
  }
};

TEST(ToAsyncExecutableForTypeTest, NullReturnsInvalidArgument) {
  tsl::AsyncValueRef<PjRtExecutable> av =
      PjRtRawClient::ToAsyncExecutableForType<FakeExecutableA>(
          PjRtExecutableRef(), "FakeExecutableA");
  ASSERT_TRUE(av.IsError());
  EXPECT_EQ(av.GetError().code(), absl::StatusCode::kInvalidArgument);
}

TEST(ToAsyncExecutableForTypeTest, MismatchReturnsErrorAndDropsRef) {
  int destroy_count = 0;
  PjRtExecutableRef ref = tsl::MakeRef<FakeExecutableA>(&destroy_count);
  tsl::AsyncValueRef<PjRtExecutable> av =
      PjRtRawClient::ToAsyncExecutableForType<FakeExecutableB>(
          std::move(ref), "FakeExecutableB");
  ASSERT_TRUE(av.IsError());
  EXPECT_EQ(av.GetError().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(destroy_count, 1);
}

TEST(ToAsyncExecutableForTypeTest, MatchTransfersOwnership) {
  int destroy_count = 0;
  {
    PjRtExecutableRef ref = tsl::MakeRef<FakeExecutableA>(&destroy_count);
    tsl::AsyncValueRef<PjRtExecutable> av =
        PjRtRawClient::ToAsyncExecutableForType<FakeExecutableA>(
            std::move(ref), "FakeExecutableA");
    ASSERT_TRUE(av.IsConcrete());
    EXPECT_EQ(destroy_count, 0);
    tsl::AsyncValueRef<PjRtExecutable> av_copy = av.CopyRef();
    av.reset();
    EXPECT_EQ(destroy_count, 0);
  }
  EXPECT_EQ(destroy_count, 1);

  destroy_count = 0;
  {
    PjRtExecutableRef ref = tsl::MakeRef<FakeExecutableA>(&destroy_count);
    PjRtExecutableRef ref_copy = ref;
    tsl::AsyncValueRef<PjRtExecutable> av =
        PjRtRawClient::ToAsyncExecutableForType<FakeExecutableA>(
            std::move(ref), "FakeExecutableA");
    ASSERT_TRUE(av.IsConcrete());
    av.reset();
    EXPECT_EQ(destroy_count, 0);
    ref_copy.reset();
    EXPECT_EQ(destroy_count, 1);
  }
}

TEST(CommonPjRtClientTest, CreateAliasBufferFulfillRejectsDeletedBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());
  Literal literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buffer,
                       client->BufferFromHostLiteral(literal, memory_space));
  ASSERT_OK_AND_ASSIGN(
      (auto [alias, fulfill]),
      client->CreateAliasBuffer(buffer->on_device_shape(), memory_space));
  buffer->Delete();

  EXPECT_THAT(std::move(fulfill)(buffer.get()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(alias->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CommonPjRtClientTest,
     CreateAliasBufferFulfillRejectsBufferWithExternalReference) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());
  Literal literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buffer,
                       client->BufferFromHostLiteral(literal, memory_space));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer::ExternalReference> ext_ref,
                       buffer->AcquireExternalReference());
  ASSERT_OK_AND_ASSIGN(
      (auto [alias, fulfill]),
      client->CreateAliasBuffer(buffer->on_device_shape(), memory_space));

  EXPECT_THAT(std::move(fulfill)(buffer.get()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(alias->GetReadyFuture().Await(),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_FALSE(buffer->IsDeleted());
}

TEST(CommonPjRtClientTest,
     ExternalReferenceWaitUntilBufferReadyOnStreamAfterDelete) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());
  Literal literal = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> buffer,
                       client->BufferFromHostLiteral(literal, memory_space));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer::ExternalReference> ext_ref,
                       buffer->AcquireExternalReference());
  buffer->Delete();

  // CPU returns UNIMPLEMENTED from WaitOnStream once the snapshotted definition
  // event is reached, without dereferencing the deleted tracked buffer.
  EXPECT_THAT(ext_ref->WaitUntilBufferReadyOnStream(/*stream=*/0),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(CommonPjRtClientTest,
     ExternalReferenceWaitUntilBufferReadyOnStreamSkipsEmptyEvent) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  auto* common_client = absl::down_cast<CommonPjRtClient*>(client.get());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      common_client->DefineBuffer(
          std::make_shared<const Shape>(ShapeUtil::MakeShape(S32, {4})),
          memory_space, /*raw_buffer=*/{}, {PjRtDeviceEventRef()}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer::ExternalReference> ext_ref,
                       buffer->AcquireExternalReference());

  EXPECT_OK(ext_ref->WaitUntilBufferReadyOnStream(/*stream=*/0));
}

TEST(CommonPjRtClientTest,
     ExternalReferenceWaitUntilBufferReadyOnStreamWithoutRawBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  auto* common_client = absl::down_cast<CommonPjRtClient*>(client.get());
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace * memory_space,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(PjRtDeviceEventRef event,
                       common_client->CreateDeviceEvent(
                           memory_space, Future<>(absl::OkStatus())));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> buffer,
      common_client->DefineBuffer(
          std::make_shared<const Shape>(ShapeUtil::MakeShape(S32, {4})),
          memory_space, /*raw_buffer=*/{}, {std::move(event)}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer::ExternalReference> ext_ref,
                       buffer->AcquireExternalReference());

  EXPECT_EQ(ext_ref->OpaqueDeviceMemoryDataPointer(), nullptr);
  EXPECT_THAT(ext_ref->WaitUntilBufferReadyOnStream(/*stream=*/0),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(CommonPjRtClientTest,
     UpdateSlicePredeterminedErrorTargetPropagatesWithoutAllocating) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(1));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  const Shape target_shape = ShapeUtil::MakeShape(S32, {4});
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef err_event,
      client->CreateDeviceEvent(
          mem0, Future<>(absl::DataLossError("predetermined dst"))));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> target,
      client->DefineBuffer(target_shape, mem0, /*raw_buffer=*/{},
                           {std::move(err_event)}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> slice,
                       client->BufferFromHostLiteral(
                           LiteralUtil::CreateR1<int32_t>({99}), mem0));

  StridedGather::Spec spec = {
      .element_size = sizeof(int32_t),
      .counts = {1},
      .src_byte_offset = sizeof(int32_t),
      .src_byte_size = 4 * sizeof(int32_t),
      .src_byte_strides = {sizeof(int32_t)},
  };
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> updated,
                       target->UpdateSlice(StridedGather(spec), slice.get()));
  EXPECT_TRUE(target->IsDeleted());
  EXPECT_THAT(
      updated->GetReadyFuture().Await(),
      StatusIs(absl::StatusCode::kDataLoss, HasSubstr("predetermined dst")));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer::ExternalReference> ext_ref,
                       updated->AcquireExternalReference());
  EXPECT_EQ(ext_ref->OpaqueDeviceMemoryDataPointer(), nullptr);

  // `slice`'s usage event must be released so it remains donatable.
  const Literal overwrite_lit = LiteralUtil::CreateR1<int32_t>({7});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> overwrite_buf,
                       client->BufferFromHostLiteral(overwrite_lit, mem0));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> reused_slice,
      overwrite_buf->CopyToMemorySpace(/*donated_dst=*/slice.get()));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> reused_out,
                       reused_slice->ToLiteral().Await());
  EXPECT_EQ(*reused_out, overwrite_lit);
}

TEST(CommonPjRtClientTest, UpdateSlicePredeterminedErrorSlicePropagatesError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(1));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> target,
                       client->BufferFromHostLiteral(
                           LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4}), mem0));
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef err_event,
      client->CreateDeviceEvent(
          mem0, Future<>(absl::DataLossError("predetermined src"))));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> slice,
      client->DefineBuffer(ShapeUtil::MakeShape(S32, {1}), mem0,
                           /*raw_buffer=*/{}, {std::move(err_event)}));

  StridedGather::Spec spec = {
      .element_size = sizeof(int32_t),
      .counts = {1},
      .src_byte_offset = sizeof(int32_t),
      .src_byte_size = 4 * sizeof(int32_t),
      .src_byte_strides = {sizeof(int32_t)},
  };
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> updated,
                       target->UpdateSlice(StridedGather(spec), slice.get()));
  EXPECT_TRUE(target->IsDeleted());
  EXPECT_FALSE(slice->IsDeleted());
  EXPECT_THAT(
      updated->GetReadyFuture().Await(),
      StatusIs(absl::StatusCode::kDataLoss, HasSubstr("predetermined src")));
}

TEST(CommonPjRtClientTest, UpdateSliceImmutableTargetReturnsInvalidArgument) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommonPjRtClient> client,
                       MakeMultiDeviceCpuClient(1));
  ASSERT_OK_AND_ASSIGN(
      PjRtMemorySpace* const mem0,
      client->addressable_devices()[0]->default_memory_space());
  const Shape target_shape = ShapeUtil::MakeShape(S32, {4});
  alignas(64) int32_t backing[4] = {1, 2, 3, 4};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> immutable_target,
      client->CreateViewOfDeviceBuffer(backing, target_shape, mem0,
                                       /*on_delete_callback=*/nullptr,
                                       /*stream=*/std::nullopt,
                                       /*is_mutable=*/false));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> slice,
                       client->BufferFromHostLiteral(
                           LiteralUtil::CreateR1<int32_t>({99}), mem0));

  StridedGather::Spec spec = {
      .element_size = sizeof(int32_t),
      .counts = {1},
      .src_byte_offset = sizeof(int32_t),
      .src_byte_size = 4 * sizeof(int32_t),
      .src_byte_strides = {sizeof(int32_t)},
  };
  EXPECT_THAT(
      immutable_target->UpdateSlice(StridedGather(spec), slice.get()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("immutable")));
  EXPECT_FALSE(immutable_target->IsDeleted());
  EXPECT_THAT(backing, ElementsAre(1, 2, 3, 4));

  // `slice`'s usage event must be released on early error so it remains
  // donatable.
  const Literal overwrite_lit = LiteralUtil::CreateR1<int32_t>({7});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtBuffer> overwrite_buf,
                       client->BufferFromHostLiteral(overwrite_lit, mem0));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<PjRtBuffer> reused_slice,
      overwrite_buf->CopyToMemorySpace(/*donated_dst=*/slice.get()));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> reused_out,
                       reused_slice->ToLiteral().Await());
  EXPECT_EQ(*reused_out, overwrite_lit);
}

}  // namespace
}  // namespace xla
