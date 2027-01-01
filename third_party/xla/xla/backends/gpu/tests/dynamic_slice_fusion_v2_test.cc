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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/ffi/ffi.h"
#include "xla/backends/gpu/runtime/while_loop.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/ffi/ffi.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_runner_interface.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/stream.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

static constexpr char kPlatform[] = "gpu";

// Variadic memset hero used by all dynamic-slice-fusion tests. Ignores its
// inputs and fills result j with `loop_iteration * scales[j]`. The number of
// results is arbitrary (RemainingRets) and the per-result scale is passed as a
// float array attribute.
static absl::Status ScaledMemset(se::Stream* stream, ffi::RemainingArgs inputs,
                                 ffi::RemainingRets outputs,
                                 absl::Span<const float> scales) {
  const WhileLoopState* state = IsInsideWhileLoop();
  if (state == nullptr) {
    return absl::InternalError("ScaledMemset: not inside a while loop");
  }

  if (scales.size() != outputs.size()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("ScaledMemset: expected %d scales for %d outputs",
                        outputs.size(), outputs.size()));
  }

  float iter = static_cast<float>(state->loop_iteration);
  for (size_t j = 0; j < outputs.size(); ++j) {
    ABSL_ASSIGN_OR_RETURN(auto out, outputs.get<ffi::AnyBuffer>(j));
    se::DeviceAddressBase dst = out->device_memory();
    ABSL_RETURN_IF_ERROR(stream->Memset32(
        &dst, absl::bit_cast<uint32_t>(iter * scales[j]), dst.size()));
  }

  return absl::OkStatus();
}

XLA_FFI_DEFINE_HANDLER(kScaledMemset, ScaledMemset,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .RemainingArgs()
                           .RemainingRets()
                           .Attr<absl::Span<const float>>("scales"));

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "__xla_test$$scaled_memset",
                         kPlatform, kScaledMemset);

static absl::Status MemsetConst(se::Stream* stream, ffi::AnyBuffer input,
                                ffi::Result<ffi::BufferR1<F32>> result,
                                float value) {
  se::DeviceAddressBase dst = result->device_memory();
  return stream->Memset32(&dst, absl::bit_cast<uint32_t>(value), dst.size());
}

XLA_FFI_DEFINE_HANDLER(kMemsetConst, MemsetConst,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Arg<ffi::AnyBuffer>()
                           .Ret<ffi::BufferR1<F32>>()
                           .Attr<float>("value"));

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "__xla_test$$memset_const",
                         kPlatform, kMemsetConst);

static absl::Status InPlaceAddValue(se::Stream* stream,
                                    ffi::BufferR1<F32> input,
                                    ffi::Result<ffi::BufferR1<F32>> result,
                                    float value) {
  se::DeviceAddressBase src = input.device_memory();
  se::DeviceAddressBase dst = result->device_memory();
  if (!(src == dst)) {
    return absl::InvalidArgumentError(
        "InPlaceAddValue: expected input and result buffers to alias");
  }
  size_t num_elements = input.element_count();
  std::vector<float> host_buf(num_elements);
  ABSL_RETURN_IF_ERROR(stream->Memcpy(host_buf.data(), src, src.size()));
  ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());
  for (float& elem : host_buf) {
    elem += value;
  }
  return stream->Memcpy(&dst, host_buf.data(), dst.size());
}

XLA_FFI_DEFINE_HANDLER(kInPlaceAddValue, InPlaceAddValue,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Arg<ffi::BufferR1<F32>>()
                           .Ret<ffi::BufferR1<F32>>()
                           .Attr<float>("value"));

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "__xla_test$$inplace_add_value",
                         kPlatform, kInPlaceAddValue);

class DynamicSliceFusionV2Test : public HloPjRtGpuTestBase {
 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = HloPjRtGpuTestBase::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_experimental_dynamic_slice_fusion_verify_offsets(
        true);
    return debug_options;
  }
};

TEST_F(DynamicSliceFusionV2Test, SingleOutputOneDUS) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p0 = f32[4,4] parameter(0)
      %p1 = s32[] parameter(1)
      %p2 = s32[] parameter(2)
      %fill = f32[4] custom-call(%p0),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 1.0>}"
      %fill_2d = f32[1,4] bitcast(%fill)
      ROOT %dus = f32[4,4]
        dynamic-update-slice(%p0, %fill_2d, %p1, %p2),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
    }

    body {
      param = (s32[], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      buf = f32[4,4] get-tuple-element(param), index=1
      zero = s32[] constant(0)
      updated = f32[4,4] fusion(buf, i, zero),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,4]) tuple(next_i, updated)
    }

    cond {
      param = (s32[], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      init_buf = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      init = (s32[], f32[4,4]) tuple(zero, init_buf)
      while = (s32[], f32[4,4])
        while(init), condition=cond, body=body
      ROOT result = f32[4,4] get-tuple-element(while), index=1
    }
  )";

  Literal expected = LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                                   {1.0f, 1.0f, 1.0f, 1.0f},
                                                   {2.0f, 2.0f, 2.0f, 2.0f},
                                                   {3.0f, 3.0f, 3.0f, 3.0f}});

  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(*ParseAndReturnVerifiedModule(hlo)), {},
                              /*run_hlo_passes=*/false));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, result));
}

TEST_F(DynamicSliceFusionV2Test, SingleOutputOneDUSWithOffsetExpression) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p0 = f32[4,4] parameter(0)
      %p1 = s32[] parameter(1)
      %p2 = s32[] parameter(2)
      %fill = f32[4] custom-call(%p0),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 1.0>}"
      %fill_2d = f32[1,4] bitcast(%fill)
      %one = s32[] constant(1)
      %offset = s32[] add(%p1, %one)
      ROOT %dus = f32[4,4]
        dynamic-update-slice(%p0, %fill_2d, %offset, %p2),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":16,"byte_stride":16}}}
    }

    body {
      param = (s32[], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      buf = f32[4,4] get-tuple-element(param), index=1
      zero = s32[] constant(0)
      updated = f32[4,4] fusion(buf, i, zero),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,4]) tuple(next_i, updated)
    }

    cond {
      param = (s32[], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(3)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      init_buf = f32[4,4] broadcast(f32[] constant(-1)), dimensions={}
      init = (s32[], f32[4,4]) tuple(zero, init_buf)
      while = (s32[], f32[4,4])
        while(init), condition=cond, body=body
      ROOT result = f32[4,4] get-tuple-element(while), index=1
    }
  )";

  Literal expected = LiteralUtil::CreateR2<float>({{-1.0f, -1.0f, -1.0f, -1.0f},
                                                   {0.0f, 0.0f, 0.0f, 0.0f},
                                                   {1.0f, 1.0f, 1.0f, 1.0f},
                                                   {2.0f, 2.0f, 2.0f, 2.0f}});

  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(*ParseAndReturnVerifiedModule(hlo)), {},
                              /*run_hlo_passes=*/false));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, result));
}

TEST_F(DynamicSliceFusionV2Test, SingleOutputOneDUSWithOffsetTable) {
  // The row index saturates before the column index, so the byte offsets cannot
  // be represented by a linear progression with whole-buffer clamping.
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p0 = f32[3,5] parameter(0)
      %p1 = s32[] parameter(1)
      %fill = f32[1] custom-call(%p0),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 1.0>}"
      %fill_2d = f32[1,1] bitcast(%fill)
      ROOT %dus = f32[3,5]
        dynamic-update-slice(%p0, %fill_2d, %p1, %p1),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"table":{"offsets":[0,24,48,52,56,56]}}}
    }

    body {
      param = (s32[], f32[3,5]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      buf = f32[3,5] get-tuple-element(param), index=1
      updated = f32[3,5] fusion(buf, i),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[3,5]) tuple(next_i, updated)
    }

    cond {
      param = (s32[], f32[3,5]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(6)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      init_buf = f32[3,5] broadcast(f32[] constant(-1)), dimensions={}
      init = (s32[], f32[3,5]) tuple(zero, init_buf)
      while = (s32[], f32[3,5])
        while(init), condition=cond, body=body
      ROOT result = f32[3,5] get-tuple-element(while), index=1
    }
  )";

  Literal expected = LiteralUtil::CreateR2<float>(
      {{0, -1, -1, -1, -1}, {-1, 1, -1, -1, -1}, {-1, -1, 2, 3, 5}});

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(module), {}, /*run_hlo_passes=*/false));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, result));
}

TEST_F(DynamicSliceFusionV2Test, CublasLtMatmulWithBitcastSlicedOperand) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p0 = f32[4,4] parameter(0)
      %p1 = f32[1,4] parameter(1)
      %p2 = s32[] parameter(2)
      %zero = s32[] constant(0)
      %ds = f32[1,4] dynamic-slice(%p0, %p2, %zero),
        dynamic_slice_sizes={1,4},
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      %lhs = f32[4,1] bitcast(%ds)
      ROOT %gemm = f32[4,4] custom-call(%lhs, %p1),
        custom_call_target="__cublas$lt$matmul",
        backend_config={"gemm_backend_config":{"alpha_real":1,"alpha_imag":0,
          "beta":0,"dot_dimension_numbers":{"lhs_contracting_dimensions":["1"],
          "rhs_contracting_dimensions":["0"],"lhs_batch_dimensions":[],
          "rhs_batch_dimensions":[]},"precision_config":{"operand_precision":["DEFAULT",
          "DEFAULT"],"algorithm":"ALG_UNSET"},"epilogue":"DEFAULT","grad_x":false,
          "grad_y":false,"damax_output":false}}
    }

    body {
      param = (s32[], f32[4,4], f32[1,4], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      input = f32[4,4] get-tuple-element(param), index=1
      rhs = f32[1,4] get-tuple-element(param), index=2
      output = f32[4,4] get-tuple-element(param), index=3
      updated = f32[4,4] fusion(input, rhs, i),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,4], f32[1,4], f32[4,4])
        tuple(next_i, input, rhs, updated)
    }

    cond {
      param = (s32[], f32[4,4], f32[1,4], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      input = f32[4,4] broadcast(f32[] constant(1)), dimensions={}
      rhs = f32[1,4] broadcast(f32[] constant(1)), dimensions={}
      init_output = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      init = (s32[], f32[4,4], f32[1,4], f32[4,4])
        tuple(zero, input, rhs, init_output)
      while = (s32[], f32[4,4], f32[1,4], f32[4,4])
        while(init), condition=cond, body=body
      ROOT result = f32[4,4] get-tuple-element(while), index=3
    }
  )";

  Literal expected = LiteralUtil::CreateR2<float>({{1.0f, 1.0f, 1.0f, 1.0f},
                                                   {1.0f, 1.0f, 1.0f, 1.0f},
                                                   {1.0f, 1.0f, 1.0f, 1.0f},
                                                   {1.0f, 1.0f, 1.0f, 1.0f}});

  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(*ParseAndReturnVerifiedModule(hlo)), {},
                              /*run_hlo_passes=*/false));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, result));
}

TEST_F(DynamicSliceFusionV2Test, TupleOutputTwoDUS) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p0 = f32[4,4] parameter(0)
      %p1 = f32[4,4] parameter(1)
      %p2 = s32[] parameter(2)
      %p3 = s32[] parameter(3)
      %call = (f32[4], f32[4]) custom-call(%p0),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 1.0, 2.0>}"
      %gte0 = f32[4] get-tuple-element(%call), index=0
      %gte1 = f32[4] get-tuple-element(%call), index=1
      %bc0 = f32[1,4] bitcast(%gte0)
      %bc1 = f32[1,4] bitcast(%gte1)
      %dus0 = f32[4,4]
        dynamic-update-slice(%p0, %bc0, %p2, %p3),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      %dus1 = f32[4,4]
        dynamic-update-slice(%p1, %bc1, %p2, %p3),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      ROOT %tuple = (f32[4,4], f32[4,4]) tuple(%dus0, %dus1)
    }

    body {
      param = (s32[], f32[4,4], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      buf0 = f32[4,4] get-tuple-element(param), index=1
      buf1 = f32[4,4] get-tuple-element(param), index=2
      zero = s32[] constant(0)
      fused = (f32[4,4], f32[4,4]) fusion(buf0, buf1, i, zero),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
      updated0 = f32[4,4] get-tuple-element(fused), index=0
      updated1 = f32[4,4] get-tuple-element(fused), index=1
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,4], f32[4,4])
        tuple(next_i, updated0, updated1)
    }

    cond {
      param = (s32[], f32[4,4], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      init0 = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      init1 = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      init = (s32[], f32[4,4], f32[4,4]) tuple(zero, init0, init1)
      while = (s32[], f32[4,4], f32[4,4])
        while(init), condition=cond, body=body
      r0 = f32[4,4] get-tuple-element(while), index=1
      r1 = f32[4,4] get-tuple-element(while), index=2
      ROOT result = (f32[4,4], f32[4,4]) tuple(r0, r1)
    }
  )";

  Literal expected0 = LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                                    {1.0f, 1.0f, 1.0f, 1.0f},
                                                    {2.0f, 2.0f, 2.0f, 2.0f},
                                                    {3.0f, 3.0f, 3.0f, 3.0f}});
  Literal expected1 = LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                                    {2.0f, 2.0f, 2.0f, 2.0f},
                                                    {4.0f, 4.0f, 4.0f, 4.0f},
                                                    {6.0f, 6.0f, 6.0f, 6.0f}});

  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(*ParseAndReturnVerifiedModule(hlo)), {},
                              /*run_hlo_passes=*/false));

  EXPECT_TRUE(LiteralTestUtil::Equal(expected0, LiteralSlice(result, {0})));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected1, LiteralSlice(result, {1})));
}

TEST_F(DynamicSliceFusionV2Test, SingleOutputNoDUS) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p0 = f32[4,4] parameter(0)
      ROOT %fill = f32[4] custom-call(%p0),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 1.0>}"
    }

    body {
      param = (s32[], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      buf = f32[4,4] get-tuple-element(param), index=1
      fill = f32[4] fusion(buf),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
      fill_2d = f32[1,4] bitcast(fill)
      zero = s32[] constant(0)
      updated = f32[4,4] dynamic-update-slice(buf, fill_2d, i, zero)
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,4]) tuple(next_i, updated)
    }

    cond {
      param = (s32[], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      init_buf = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      init = (s32[], f32[4,4]) tuple(zero, init_buf)
      while = (s32[], f32[4,4])
        while(init), condition=cond, body=body
      ROOT result = f32[4,4] get-tuple-element(while), index=1
    }
  )";

  Literal expected = LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                                   {1.0f, 1.0f, 1.0f, 1.0f},
                                                   {2.0f, 2.0f, 2.0f, 2.0f},
                                                   {3.0f, 3.0f, 3.0f, 3.0f}});

  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(*ParseAndReturnVerifiedModule(hlo)), {},
                              /*run_hlo_passes=*/false));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, result));
}

TEST_F(DynamicSliceFusionV2Test, AsyncSingleOutputOneDUS) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p0 = f32[4,4] parameter(0)
      %p1 = s32[] parameter(1)
      %p2 = s32[] parameter(2)
      %fill = f32[4] custom-call(%p0),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 1.0>}"
      %fill_2d = f32[1,4] bitcast(%fill)
      ROOT %dus = f32[4,4]
        dynamic-update-slice(%p0, %fill_2d, %p1, %p2),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
    }

    %async_computation {
      %p0 = f32[4,4] parameter(0)
      %p1 = s32[] parameter(1)
      %p2 = s32[] parameter(2)
      ROOT %fusion = f32[4,4] fusion(%p0, %p1, %p2),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
    }

    body {
      param = (s32[], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      buf = f32[4,4] get-tuple-element(param), index=1
      zero = s32[] constant(0)
      start = ((f32[4,4], s32[], s32[]), f32[4,4], u32[])
        async-start(buf, i, zero), calls=%async_computation
      updated = f32[4,4] async-done(start)
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,4]) tuple(next_i, updated)
    }

    cond {
      param = (s32[], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      init_buf = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      init = (s32[], f32[4,4]) tuple(zero, init_buf)
      while = (s32[], f32[4,4])
        while(init), condition=cond, body=body
      ROOT result = f32[4,4] get-tuple-element(while), index=1
    }
  )";

  Literal expected = LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                                   {1.0f, 1.0f, 1.0f, 1.0f},
                                                   {2.0f, 2.0f, 2.0f, 2.0f},
                                                   {3.0f, 3.0f, 3.0f, 3.0f}});

  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(*ParseAndReturnVerifiedModule(hlo)), {},
                              /*run_hlo_passes=*/false));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, result));
}

TEST_F(DynamicSliceFusionV2Test,
       AsyncSingleOutputOneDUSWithCallerOffsetExpression) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p_input = f32[4,8,8] parameter(0)
      %p_index = s32[] parameter(1)
      %p_zero = s32[] parameter(2)
      %fill = f32[8,8] custom-call(%p_input),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 1.0>}"
      %fill_3d = f32[1,8,8] bitcast(%fill)
      ROOT %dus = f32[4,8,8] dynamic-update-slice(
        %p_input, %fill_3d, %p_index, %p_zero, %p_zero),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":768,"byte_stride":-256}}}
    }

    %async_computation {
      %p_input = f32[4,8,8] parameter(0)
      %p_index = s32[] parameter(1)
      %p_zero = s32[] parameter(2)
      ROOT %fusion = f32[4,8,8] fusion(%p_input, %p_index, %p_zero),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
    }

    body {
      param = (s32[], f32[4,8,8]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      buf = f32[4,8,8] get-tuple-element(param), index=1
      zero = s32[] constant(0)
      three = s32[] constant(3)
      reversed = s32[] subtract(three, i)
      start = ((f32[4,8,8], s32[], s32[]), f32[4,8,8], u32[])
        async-start(buf, reversed, zero), calls=%async_computation
      updated = f32[4,8,8] async-done(start)
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,8,8]) tuple(next_i, updated)
    }

    cond {
      param = (s32[], f32[4,8,8]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      init_buf = f32[4,8,8] broadcast(f32[] constant(-1)), dimensions={}
      init = (s32[], f32[4,8,8]) tuple(zero, init_buf)
      while = (s32[], f32[4,8,8])
        while(init), condition=cond, body=body
      ROOT result = f32[4,8,8] get-tuple-element(while), index=1
    }
  )";

  ASSERT_OK_AND_ASSIGN(
      Literal expected,
      LiteralUtil::CreateR1<float>({3.0f, 2.0f, 1.0f, 0.0f})
          .Broadcast(ShapeUtil::MakeShape(F32, {4, 8, 8}), {0}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));
  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(module), {}, /*run_hlo_passes=*/false));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, result));
}

TEST_F(DynamicSliceFusionV2Test, AsyncTupleOutputTwoDUS) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p0 = f32[4,4] parameter(0)
      %p1 = f32[4,4] parameter(1)
      %p2 = s32[] parameter(2)
      %p3 = s32[] parameter(3)
      %call = (f32[4], f32[4]) custom-call(%p0),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 1.0, 2.0>}"
      %gte0 = f32[4] get-tuple-element(%call), index=0
      %gte1 = f32[4] get-tuple-element(%call), index=1
      %bc0 = f32[1,4] bitcast(%gte0)
      %bc1 = f32[1,4] bitcast(%gte1)
      %dus0 = f32[4,4]
        dynamic-update-slice(%p0, %bc0, %p2, %p3),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      %dus1 = f32[4,4]
        dynamic-update-slice(%p1, %bc1, %p2, %p3),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      ROOT %tuple = (f32[4,4], f32[4,4]) tuple(%dus0, %dus1)
    }

    %async_computation {
      %p0 = f32[4,4] parameter(0)
      %p1 = f32[4,4] parameter(1)
      %p2 = s32[] parameter(2)
      %p3 = s32[] parameter(3)
      ROOT %fusion = (f32[4,4], f32[4,4]) fusion(%p0, %p1, %p2, %p3),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
    }

    body {
      param = (s32[], f32[4,4], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      buf0 = f32[4,4] get-tuple-element(param), index=1
      buf1 = f32[4,4] get-tuple-element(param), index=2
      zero = s32[] constant(0)
      start = ((f32[4,4], f32[4,4], s32[], s32[]), (f32[4,4], f32[4,4]), u32[])
        async-start(buf0, buf1, i, zero), calls=%async_computation
      fused = (f32[4,4], f32[4,4]) async-done(start)
      updated0 = f32[4,4] get-tuple-element(fused), index=0
      updated1 = f32[4,4] get-tuple-element(fused), index=1
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,4], f32[4,4])
        tuple(next_i, updated0, updated1)
    }

    cond {
      param = (s32[], f32[4,4], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      init0 = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      init1 = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      init = (s32[], f32[4,4], f32[4,4]) tuple(zero, init0, init1)
      while = (s32[], f32[4,4], f32[4,4])
        while(init), condition=cond, body=body
      r0 = f32[4,4] get-tuple-element(while), index=1
      r1 = f32[4,4] get-tuple-element(while), index=2
      ROOT result = (f32[4,4], f32[4,4]) tuple(r0, r1)
    }
  )";

  Literal expected0 = LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                                    {1.0f, 1.0f, 1.0f, 1.0f},
                                                    {2.0f, 2.0f, 2.0f, 2.0f},
                                                    {3.0f, 3.0f, 3.0f, 3.0f}});
  Literal expected1 = LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                                    {2.0f, 2.0f, 2.0f, 2.0f},
                                                    {4.0f, 4.0f, 4.0f, 4.0f},
                                                    {6.0f, 6.0f, 6.0f, 6.0f}});

  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(*ParseAndReturnVerifiedModule(hlo)), {},
                              /*run_hlo_passes=*/false));

  EXPECT_TRUE(LiteralTestUtil::Equal(expected0, LiteralSlice(result, {0})));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected1, LiteralSlice(result, {1})));
}

TEST_F(DynamicSliceFusionV2Test, TupleOutputOneDUS) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p0 = f32[4,4] parameter(0)
      %p1 = s32[] parameter(1)
      %p2 = s32[] parameter(2)
      %call = (f32[4], f32[4]) custom-call(%p0),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 1.0, 2.0>}"
      %gte0 = f32[4] get-tuple-element(%call), index=0
      %bc0 = f32[1,4] bitcast(%gte0)
      %dus0 = f32[4,4]
        dynamic-update-slice(%p0, %bc0, %p1, %p2),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      %gte1 = f32[4] get-tuple-element(%call), index=1
      ROOT %tuple = (f32[4,4], f32[4]) tuple(%dus0, %gte1)
    }

    body {
      param = (s32[], f32[4,4], f32[4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      buf = f32[4,4] get-tuple-element(param), index=1
      prev = f32[4] get-tuple-element(param), index=2
      zero = s32[] constant(0)
      fused = (f32[4,4], f32[4]) fusion(buf, i, zero),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
      updated = f32[4,4] get-tuple-element(fused), index=0
      cur = f32[4] get-tuple-element(fused), index=1
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,4], f32[4]) tuple(next_i, updated, cur)
    }

    cond {
      param = (s32[], f32[4,4], f32[4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      init_buf = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      init_prev = f32[4] broadcast(f32[] constant(0)), dimensions={}
      init = (s32[], f32[4,4], f32[4]) tuple(zero, init_buf, init_prev)
      while = (s32[], f32[4,4], f32[4])
        while(init), condition=cond, body=body
      r0 = f32[4,4] get-tuple-element(while), index=1
      r1 = f32[4] get-tuple-element(while), index=2
      ROOT result = (f32[4,4], f32[4]) tuple(r0, r1)
    }
  )";

  Literal expected0 = LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                                    {1.0f, 1.0f, 1.0f, 1.0f},
                                                    {2.0f, 2.0f, 2.0f, 2.0f},
                                                    {3.0f, 3.0f, 3.0f, 3.0f}});
  Literal expected1 = LiteralUtil::CreateR1<float>({6.0f, 6.0f, 6.0f, 6.0f});

  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(*ParseAndReturnVerifiedModule(hlo)), {},
                              /*run_hlo_passes=*/false));

  EXPECT_TRUE(LiteralTestUtil::Equal(expected0, LiteralSlice(result, {0})));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected1, LiteralSlice(result, {1})));
}

// Hero accepts a zero-sized (f32[0]) parameter in addition to a real one.
// Exercises buffer indexing when a fusion operand is a zero-element array.
TEST_F(DynamicSliceFusionV2Test, ZeroSizedParameter) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %empty = f32[0] parameter(0)
      %p0 = f32[4,4] parameter(1)
      %p1 = s32[] parameter(2)
      %p2 = s32[] parameter(3)
      %fill = f32[4] custom-call(%empty),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 1.0>}"
      %fill_2d = f32[1,4] bitcast(%fill)
      ROOT %dus = f32[4,4]
        dynamic-update-slice(%p0, %fill_2d, %p1, %p2),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
    }

    body {
      param = (s32[], f32[0], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      empty = f32[0] get-tuple-element(param), index=1
      buf = f32[4,4] get-tuple-element(param), index=2
      zero = s32[] constant(0)
      updated = f32[4,4] fusion(empty, buf, i, zero),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[0], f32[4,4]) tuple(next_i, empty, updated)
    }

    cond {
      param = (s32[], f32[0], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      empty_arg = f32[0] parameter(0)
      zero = s32[] constant(0)
      init_buf = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      init = (s32[], f32[0], f32[4,4]) tuple(zero, empty_arg, init_buf)
      while = (s32[], f32[0], f32[4,4])
        while(init), condition=cond, body=body
      ROOT result = f32[4,4] get-tuple-element(while), index=2
    }
  )";

  Literal expected = LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                                   {1.0f, 1.0f, 1.0f, 1.0f},
                                                   {2.0f, 2.0f, 2.0f, 2.0f},
                                                   {3.0f, 3.0f, 3.0f, 3.0f}});

  Literal empty_arg = LiteralUtil::CreateR1<float>({});
  ASSERT_OK_AND_ASSIGN(Literal result,
                       Execute(std::move(*ParseAndReturnVerifiedModule(hlo)),
                               {&empty_arg}, /*run_hlo_passes=*/false));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, result));
}

TEST_F(DynamicSliceFusionV2Test, TupleOutputNoDUS) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p0 = f32[4] parameter(0)
      %call = (f32[4], f32[4]) custom-call(%p0),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 1.0, 2.0>}"
      %gte0 = f32[4] get-tuple-element(%call), index=0
      %gte1 = f32[4] get-tuple-element(%call), index=1
      ROOT %tuple = (f32[4], f32[4]) tuple(%gte0, %gte1)
    }

    body {
      param = (s32[], f32[4], f32[4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      prev0 = f32[4] get-tuple-element(param), index=1
      prev1 = f32[4] get-tuple-element(param), index=2
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      fused = (f32[4], f32[4]) fusion(prev0),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
      cur0 = f32[4] get-tuple-element(fused), index=0
      cur1 = f32[4] get-tuple-element(fused), index=1
      ROOT tuple = (s32[], f32[4], f32[4]) tuple(next_i, cur0, cur1)
    }

    cond {
      param = (s32[], f32[4], f32[4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      init0 = f32[4] broadcast(f32[] constant(0)), dimensions={}
      init1 = f32[4] broadcast(f32[] constant(0)), dimensions={}
      init = (s32[], f32[4], f32[4]) tuple(zero, init0, init1)
      while = (s32[], f32[4], f32[4])
        while(init), condition=cond, body=body
      r0 = f32[4] get-tuple-element(while), index=1
      r1 = f32[4] get-tuple-element(while), index=2
      ROOT result = (f32[4], f32[4]) tuple(r0, r1)
    }
  )";

  Literal expected0 = LiteralUtil::CreateR1<float>({3.0f, 3.0f, 3.0f, 3.0f});
  Literal expected1 = LiteralUtil::CreateR1<float>({6.0f, 6.0f, 6.0f, 6.0f});

  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(*ParseAndReturnVerifiedModule(hlo)), {},
                              /*run_hlo_passes=*/false));

  EXPECT_TRUE(LiteralTestUtil::Equal(expected0, LiteralSlice(result, {0})));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected1, LiteralSlice(result, {1})));
}

TEST_F(DynamicSliceFusionV2Test, AsyncTupleOutputOneDUS) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p0 = f32[4,4] parameter(0)
      %p1 = s32[] parameter(1)
      %p2 = s32[] parameter(2)
      %call = (f32[4], f32[4]) custom-call(%p0),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 1.0, 2.0>}"
      %gte0 = f32[4] get-tuple-element(%call), index=0
      %bc0 = f32[1,4] bitcast(%gte0)
      %dus0 = f32[4,4]
        dynamic-update-slice(%p0, %bc0, %p1, %p2),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      %gte1 = f32[4] get-tuple-element(%call), index=1
      ROOT %tuple = (f32[4,4], f32[4]) tuple(%dus0, %gte1)
    }

    %async_computation {
      %p0 = f32[4,4] parameter(0)
      %p1 = s32[] parameter(1)
      %p2 = s32[] parameter(2)
      ROOT %fusion = (f32[4,4], f32[4]) fusion(%p0, %p1, %p2),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
    }

    body {
      param = (s32[], f32[4,4], f32[4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      buf = f32[4,4] get-tuple-element(param), index=1
      prev = f32[4] get-tuple-element(param), index=2
      zero = s32[] constant(0)
      start = ((f32[4,4], s32[], s32[]), (f32[4,4], f32[4]), u32[])
        async-start(buf, i, zero), calls=%async_computation
      fused = (f32[4,4], f32[4]) async-done(start)
      updated = f32[4,4] get-tuple-element(fused), index=0
      cur = f32[4] get-tuple-element(fused), index=1
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,4], f32[4]) tuple(next_i, updated, cur)
    }

    cond {
      param = (s32[], f32[4,4], f32[4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      init_buf = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      init_prev = f32[4] broadcast(f32[] constant(0)), dimensions={}
      init = (s32[], f32[4,4], f32[4]) tuple(zero, init_buf, init_prev)
      while = (s32[], f32[4,4], f32[4])
        while(init), condition=cond, body=body
      r0 = f32[4,4] get-tuple-element(while), index=1
      r1 = f32[4] get-tuple-element(while), index=2
      ROOT result = (f32[4,4], f32[4]) tuple(r0, r1)
    }
  )";

  Literal expected0 = LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                                    {1.0f, 1.0f, 1.0f, 1.0f},
                                                    {2.0f, 2.0f, 2.0f, 2.0f},
                                                    {3.0f, 3.0f, 3.0f, 3.0f}});
  Literal expected1 = LiteralUtil::CreateR1<float>({6.0f, 6.0f, 6.0f, 6.0f});

  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(*ParseAndReturnVerifiedModule(hlo)), {},
                              /*run_hlo_passes=*/false));

  EXPECT_TRUE(LiteralTestUtil::Equal(expected0, LiteralSlice(result, {0})));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected1, LiteralSlice(result, {1})));
}

TEST_F(DynamicSliceFusionV2Test, OffsetCheckWrongStride) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p0 = f32[4,4] parameter(0)
      %p1 = s32[] parameter(1)
      %p2 = s32[] parameter(2)
      %fill = f32[4] custom-call(%p0),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 1.0>}"
      %fill_2d = f32[1,4] bitcast(%fill)
      ROOT %dus = f32[4,4]
        dynamic-update-slice(%p0, %fill_2d, %p1, %p2),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":32}}}
    }

    body {
      param = (s32[], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      buf = f32[4,4] get-tuple-element(param), index=1
      zero = s32[] constant(0)
      updated = f32[4,4] fusion(buf, i, zero),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,4]) tuple(next_i, updated)
    }

    cond {
      param = (s32[], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      init_buf = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      init = (s32[], f32[4,4]) tuple(zero, init_buf)
      while = (s32[], f32[4,4])
        while(init), condition=cond, body=body
      ROOT result = f32[4,4] get-tuple-element(while), index=1
    }
  )";

  auto result = Execute(std::move(*ParseAndReturnVerifiedModule(hlo)), {},
                        /*run_hlo_passes=*/false);
  EXPECT_FALSE(result.ok());
  EXPECT_THAT(result.status().message(),
              ::testing::HasSubstr("offset mismatch"));
}

TEST_F(DynamicSliceFusionV2Test, NestedTupleOutputTwoDUS) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p0 = f32[4,4] parameter(0)
      %p1 = f32[4,4] parameter(1)
      %p2 = s32[] parameter(2)
      %p3 = s32[] parameter(3)
      %call = (f32[4], f32[4]) custom-call(%p0),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 1.0, 2.0>}"
      %gte0 = f32[4] get-tuple-element(%call), index=0
      %gte1 = f32[4] get-tuple-element(%call), index=1
      %bc0 = f32[1,4] bitcast(%gte0)
      %bc1 = f32[1,4] bitcast(%gte1)
      %dus0 = f32[4,4]
        dynamic-update-slice(%p0, %bc0, %p2, %p3),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      %dus1 = f32[4,4]
        dynamic-update-slice(%p1, %bc1, %p2, %p3),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      ROOT %outer = ((f32[4,4]), f32[4,4]) tuple(
        (f32[4,4]) tuple(%dus0), %dus1)
    }

    body {
      param = (s32[], f32[4,4], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      buf0 = f32[4,4] get-tuple-element(param), index=1
      buf1 = f32[4,4] get-tuple-element(param), index=2
      zero = s32[] constant(0)
      fused = ((f32[4,4]), f32[4,4]) fusion(buf0, buf1, i, zero),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
      inner = (f32[4,4]) get-tuple-element(fused), index=0
      updated0 = f32[4,4] get-tuple-element(inner), index=0
      updated1 = f32[4,4] get-tuple-element(fused), index=1
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,4], f32[4,4])
        tuple(next_i, updated0, updated1)
    }

    cond {
      param = (s32[], f32[4,4], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      init0 = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      init1 = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      init = (s32[], f32[4,4], f32[4,4]) tuple(zero, init0, init1)
      while = (s32[], f32[4,4], f32[4,4])
        while(init), condition=cond, body=body
      r0 = f32[4,4] get-tuple-element(while), index=1
      r1 = f32[4,4] get-tuple-element(while), index=2
      ROOT result = (f32[4,4], f32[4,4]) tuple(r0, r1)
    }
  )";

  Literal expected0 = LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                                    {1.0f, 1.0f, 1.0f, 1.0f},
                                                    {2.0f, 2.0f, 2.0f, 2.0f},
                                                    {3.0f, 3.0f, 3.0f, 3.0f}});
  Literal expected1 = LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                                    {2.0f, 2.0f, 2.0f, 2.0f},
                                                    {4.0f, 4.0f, 4.0f, 4.0f},
                                                    {6.0f, 6.0f, 6.0f, 6.0f}});

  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(*ParseAndReturnVerifiedModule(hlo)), {},
                              /*run_hlo_passes=*/false));

  EXPECT_TRUE(LiteralTestUtil::Equal(expected0, LiteralSlice(result, {0})));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected1, LiteralSlice(result, {1})));
}

TEST_F(DynamicSliceFusionV2Test, SingleOutputOneDSOneDUS) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p0 = f32[4,4] parameter(0)
      %p1 = f32[4,4] parameter(1)
      %p2 = s32[] parameter(2)
      %zero = s32[] constant(0)
      %ds = f32[1,4] dynamic-slice(%p0, %p2, %zero),
        dynamic_slice_sizes={1,4},
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      %ds_flat = f32[4] bitcast(%ds)
      %hero = f32[4] custom-call(%ds_flat),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 3.0>}"
      %hero_2d = f32[1,4] bitcast(%hero)
      ROOT %dus = f32[4,4]
        dynamic-update-slice(%p1, %hero_2d, %p2, %zero),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
    }

    body {
      param = (s32[], f32[4,4], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      input = f32[4,4] get-tuple-element(param), index=1
      output = f32[4,4] get-tuple-element(param), index=2
      updated = f32[4,4] fusion(input, output, i),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,4], f32[4,4]) tuple(next_i, input, updated)
    }

    cond {
      param = (s32[], f32[4,4], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      input = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      output = f32[4,4] broadcast(f32[] constant(-1)), dimensions={}
      init = (s32[], f32[4,4], f32[4,4]) tuple(zero, input, output)
      while = (s32[], f32[4,4], f32[4,4])
        while(init), condition=cond, body=body
      ROOT result = f32[4,4] get-tuple-element(while), index=2
    }
  )";

  Literal expected = LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                                   {3.0f, 3.0f, 3.0f, 3.0f},
                                                   {6.0f, 6.0f, 6.0f, 6.0f},
                                                   {9.0f, 9.0f, 9.0f, 9.0f}});

  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(*ParseAndReturnVerifiedModule(hlo)), {},
                              /*run_hlo_passes=*/false));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, result));
}

TEST_F(DynamicSliceFusionV2Test, CombinedDSInputTupleOutputTwoDUS) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p_input = f32[4,4] parameter(0)
      %p_buf0 = f32[4,4] parameter(1)
      %p_buf1 = f32[4,4] parameter(2)
      %p_i = s32[] parameter(3)
      %zero = s32[] constant(0)
      %ds = f32[1,4] dynamic-slice(%p_input, %p_i, %zero),
        dynamic_slice_sizes={1,4},
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      %ds_flat = f32[4] bitcast(%ds)
      %call = (f32[4], f32[4]) custom-call(%ds_flat),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 3.0, 5.0>}"
      %gte0 = f32[4] get-tuple-element(%call), index=0
      %gte1 = f32[4] get-tuple-element(%call), index=1
      %bc0 = f32[1,4] bitcast(%gte0)
      %bc1 = f32[1,4] bitcast(%gte1)
      %dus0 = f32[4,4]
        dynamic-update-slice(%p_buf0, %bc0, %p_i, %zero),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      %dus1 = f32[4,4]
        dynamic-update-slice(%p_buf1, %bc1, %p_i, %zero),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      ROOT %tuple = (f32[4,4], f32[4,4]) tuple(%dus0, %dus1)
    }

    body {
      param = (s32[], f32[4,4], f32[4,4], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      input = f32[4,4] get-tuple-element(param), index=1
      buf0 = f32[4,4] get-tuple-element(param), index=2
      buf1 = f32[4,4] get-tuple-element(param), index=3
      fused = (f32[4,4], f32[4,4]) fusion(input, buf0, buf1, i),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
      updated0 = f32[4,4] get-tuple-element(fused), index=0
      updated1 = f32[4,4] get-tuple-element(fused), index=1
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,4], f32[4,4], f32[4,4])
        tuple(next_i, input, updated0, updated1)
    }

    cond {
      param = (s32[], f32[4,4], f32[4,4], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      input = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      buf0 = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      buf1 = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      init = (s32[], f32[4,4], f32[4,4], f32[4,4])
        tuple(zero, input, buf0, buf1)
      while = (s32[], f32[4,4], f32[4,4], f32[4,4])
        while(init), condition=cond, body=body
      r0 = f32[4,4] get-tuple-element(while), index=2
      r1 = f32[4,4] get-tuple-element(while), index=3
      ROOT result = (f32[4,4], f32[4,4]) tuple(r0, r1)
    }
  )";

  Literal expected0 = LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                                    {3.0f, 3.0f, 3.0f, 3.0f},
                                                    {6.0f, 6.0f, 6.0f, 6.0f},
                                                    {9.0f, 9.0f, 9.0f, 9.0f}});
  Literal expected1 =
      LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                    {5.0f, 5.0f, 5.0f, 5.0f},
                                    {10.0f, 10.0f, 10.0f, 10.0f},
                                    {15.0f, 15.0f, 15.0f, 15.0f}});

  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(*ParseAndReturnVerifiedModule(hlo)), {},
                              /*run_hlo_passes=*/false));

  EXPECT_TRUE(LiteralTestUtil::Equal(expected0, LiteralSlice(result, {0})));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected1, LiteralSlice(result, {1})));
}

TEST_F(DynamicSliceFusionV2Test, SingleOutputOneDSNoDUS) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p0 = f32[4,4] parameter(0)
      %p1 = s32[] parameter(1)
      %zero = s32[] constant(0)
      %ds = f32[1,4] dynamic-slice(%p0, %p1, %zero),
        dynamic_slice_sizes={1,4},
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      %ds_flat = f32[4] bitcast(%ds)
      ROOT %hero = f32[4] custom-call(%ds_flat),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 1.0>}"
    }

    body {
      param = (s32[], f32[4,4], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      input = f32[4,4] get-tuple-element(param), index=1
      output = f32[4,4] get-tuple-element(param), index=2
      zero = s32[] constant(0)
      hero_out = f32[4] fusion(input, i),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
      hero_2d = f32[1,4] bitcast(hero_out)
      updated = f32[4,4] dynamic-update-slice(output, hero_2d, i, zero)
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,4], f32[4,4]) tuple(next_i, input, updated)
    }

    cond {
      param = (s32[], f32[4,4], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      input = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      output = f32[4,4] broadcast(f32[] constant(-1)), dimensions={}
      init = (s32[], f32[4,4], f32[4,4]) tuple(zero, input, output)
      while = (s32[], f32[4,4], f32[4,4])
        while(init), condition=cond, body=body
      ROOT result = f32[4,4] get-tuple-element(while), index=2
    }
  )";

  Literal expected = LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                                   {1.0f, 1.0f, 1.0f, 1.0f},
                                                   {2.0f, 2.0f, 2.0f, 2.0f},
                                                   {3.0f, 3.0f, 3.0f, 3.0f}});

  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(*ParseAndReturnVerifiedModule(hlo)), {},
                              /*run_hlo_passes=*/false));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, result));
}

TEST_F(DynamicSliceFusionV2Test, NestedTupleDSInputTwoDUS) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p_input = f32[4,4] parameter(0)
      %p_buf0 = f32[4,4] parameter(1)
      %p_buf1 = f32[4,4] parameter(2)
      %p_i = s32[] parameter(3)
      %zero = s32[] constant(0)
      %ds = f32[1,4] dynamic-slice(%p_input, %p_i, %zero),
        dynamic_slice_sizes={1,4},
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      %ds_flat = f32[4] bitcast(%ds)
      %call = (f32[4], f32[4]) custom-call(%ds_flat),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 3.0, 5.0>}"
      %gte0 = f32[4] get-tuple-element(%call), index=0
      %gte1 = f32[4] get-tuple-element(%call), index=1
      %bc0 = f32[1,4] bitcast(%gte0)
      %bc1 = f32[1,4] bitcast(%gte1)
      %dus0 = f32[4,4]
        dynamic-update-slice(%p_buf0, %bc0, %p_i, %zero),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      %dus1 = f32[4,4]
        dynamic-update-slice(%p_buf1, %bc1, %p_i, %zero),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      ROOT %outer = ((f32[4,4]), f32[4,4]) tuple(
        (f32[4,4]) tuple(%dus0), %dus1)
    }

    body {
      param = (s32[], f32[4,4], f32[4,4], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      input = f32[4,4] get-tuple-element(param), index=1
      buf0 = f32[4,4] get-tuple-element(param), index=2
      buf1 = f32[4,4] get-tuple-element(param), index=3
      fused = ((f32[4,4]), f32[4,4]) fusion(input, buf0, buf1, i),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
      inner = (f32[4,4]) get-tuple-element(fused), index=0
      updated0 = f32[4,4] get-tuple-element(inner), index=0
      updated1 = f32[4,4] get-tuple-element(fused), index=1
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,4], f32[4,4], f32[4,4])
        tuple(next_i, input, updated0, updated1)
    }

    cond {
      param = (s32[], f32[4,4], f32[4,4], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      input = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      buf0 = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      buf1 = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      init = (s32[], f32[4,4], f32[4,4], f32[4,4])
        tuple(zero, input, buf0, buf1)
      while = (s32[], f32[4,4], f32[4,4], f32[4,4])
        while(init), condition=cond, body=body
      r0 = f32[4,4] get-tuple-element(while), index=2
      r1 = f32[4,4] get-tuple-element(while), index=3
      ROOT result = (f32[4,4], f32[4,4]) tuple(r0, r1)
    }
  )";

  Literal expected0 = LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                                    {3.0f, 3.0f, 3.0f, 3.0f},
                                                    {6.0f, 6.0f, 6.0f, 6.0f},
                                                    {9.0f, 9.0f, 9.0f, 9.0f}});
  Literal expected1 =
      LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                    {5.0f, 5.0f, 5.0f, 5.0f},
                                    {10.0f, 10.0f, 10.0f, 10.0f},
                                    {15.0f, 15.0f, 15.0f, 15.0f}});

  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(*ParseAndReturnVerifiedModule(hlo)), {},
                              /*run_hlo_passes=*/false));

  EXPECT_TRUE(LiteralTestUtil::Equal(expected0, LiteralSlice(result, {0})));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected1, LiteralSlice(result, {1})));
}

TEST_F(DynamicSliceFusionV2Test, ConstantOffsetDUSNoLoop) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p0 = f32[4,4] parameter(0)
      %fill = f32[4] custom-call(%p0),
        custom_call_target="__xla_test$$memset_const",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{value = 42.0 : f32}"
      %fill_2d = f32[1,4] bitcast(%fill)
      %two = s32[] constant(2)
      %zero = s32[] constant(0)
      ROOT %dus = f32[4,4]
        dynamic-update-slice(%p0, %fill_2d, %two, %zero),
        backend_config={"dynamic_slice_config":
          {"linear":{"byte_offset":32,"byte_stride":0}}}
    }

    ENTRY main {
      buf = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      ROOT result = f32[4,4] fusion(buf),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
    }
  )";

  Literal expected = LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                                   {0.0f, 0.0f, 0.0f, 0.0f},
                                                   {42.0f, 42.0f, 42.0f, 42.0f},
                                                   {0.0f, 0.0f, 0.0f, 0.0f}});

  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(*ParseAndReturnVerifiedModule(hlo)), {},
                              /*run_hlo_passes=*/false));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, result));
}

TEST_F(DynamicSliceFusionV2Test, OobClampingAccumulatesInLastSlice) {
  // 16 iterations into a buffer with leading dimension 4. Iterations 4-15
  // clamp to the last row, so the final value there is iter=15.
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p0 = f32[4,4] parameter(0)
      %p1 = s32[] parameter(1)
      %p2 = s32[] parameter(2)
      %fill = f32[4] custom-call(%p0),
        custom_call_target="__xla_test$$scaled_memset",
        api_version=API_VERSION_TYPED_FFI,
        backend_config="{scales = array<f32: 1.0>}"
      %fill_2d = f32[1,4] bitcast(%fill)
      ROOT %dus = f32[4,4]
        dynamic-update-slice(%p0, %fill_2d, %p1, %p2),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
    }

    body {
      param = (s32[], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      buf = f32[4,4] get-tuple-element(param), index=1
      zero = s32[] constant(0)
      updated = f32[4,4] fusion(buf, i, zero),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,4]) tuple(next_i, updated)
    }

    cond {
      param = (s32[], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(16)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      zero = s32[] constant(0)
      init_buf = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      init = (s32[], f32[4,4]) tuple(zero, init_buf)
      while = (s32[], f32[4,4])
        while(init), condition=cond, body=body
      ROOT result = f32[4,4] get-tuple-element(while), index=1
    }
  )";

  // Rows 0-2 written once at iterations 0,1,2. Row 3 last written at iter 15.
  Literal expected =
      LiteralUtil::CreateR2<float>({{0.0f, 0.0f, 0.0f, 0.0f},
                                    {1.0f, 1.0f, 1.0f, 1.0f},
                                    {2.0f, 2.0f, 2.0f, 2.0f},
                                    {15.0f, 15.0f, 15.0f, 15.0f}});

  ASSERT_OK_AND_ASSIGN(
      Literal result, Execute(std::move(*ParseAndReturnVerifiedModule(hlo)), {},
                              /*run_hlo_passes=*/false));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, result));
}

TEST_F(DynamicSliceFusionV2Test, OutputToOperandAliasingScanDisjointBuffers) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p_in = f32[4,4] parameter(0)
      %p_out = f32[4,4] parameter(1)
      %p_i = s32[] parameter(2)
      %zero = s32[] constant(0)
      %ds = f32[1,4] dynamic-slice(%p_in, %p_i, %zero),
        dynamic_slice_sizes={1,4},
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      %ds_1d = f32[4] bitcast(%ds)
      %call = f32[4] custom-call(%ds_1d),
        custom_call_target="__xla_test$$inplace_add_value",
        api_version=API_VERSION_TYPED_FFI,
        output_to_operand_aliasing={{}: (0, {})},
        backend_config="{value = 10.0 : f32}"
      %call_2d = f32[1,4] bitcast(%call)
      ROOT %dus = f32[4,4]
        dynamic-update-slice(%p_out, %call_2d, %p_i, %zero),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
    }

    body {
      param = (s32[], f32[4,4], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      in_buf = f32[4,4] get-tuple-element(param), index=1
      out_buf = f32[4,4] get-tuple-element(param), index=2
      updated = f32[4,4] fusion(in_buf, out_buf, i),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,4], f32[4,4]) tuple(next_i, in_buf, updated)
    }

    cond {
      param = (s32[], f32[4,4], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      in_buf = f32[4,4] parameter(0)
      zero = s32[] constant(0)
      init_out = f32[4,4] broadcast(f32[] constant(0)), dimensions={}
      init = (s32[], f32[4,4], f32[4,4]) tuple(zero, in_buf, init_out)
      while = (s32[], f32[4,4], f32[4,4])
        while(init), condition=cond, body=body
      ROOT result = f32[4,4] get-tuple-element(while), index=2
    }
  )";

  Literal input = LiteralUtil::CreateR2<float>({{1.0f, 2.0f, 3.0f, 4.0f},
                                                {5.0f, 6.0f, 7.0f, 8.0f},
                                                {9.0f, 10.0f, 11.0f, 12.0f},
                                                {13.0f, 14.0f, 15.0f, 16.0f}});
  Literal expected =
      LiteralUtil::CreateR2<float>({{11.0f, 12.0f, 13.0f, 14.0f},
                                    {15.0f, 16.0f, 17.0f, 18.0f},
                                    {19.0f, 20.0f, 21.0f, 22.0f},
                                    {23.0f, 24.0f, 25.0f, 26.0f}});

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&input},
                                               /*run_hlo_passes=*/false));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, result));
}

TEST_F(DynamicSliceFusionV2Test, OutputToOperandAliasingInPlaceSameBuffer) {
  const char* hlo = R"(
    HloModule test, is_scheduled=true

    %dsf_computation {
      %p_buf = f32[4,4] parameter(0)
      %p_i = s32[] parameter(1)
      %zero = s32[] constant(0)
      %ds = f32[1,4] dynamic-slice(%p_buf, %p_i, %zero),
        dynamic_slice_sizes={1,4},
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
      %ds_1d = f32[4] bitcast(%ds)
      %call = f32[4] custom-call(%ds_1d),
        custom_call_target="__xla_test$$inplace_add_value",
        api_version=API_VERSION_TYPED_FFI,
        output_to_operand_aliasing={{}: (0, {})},
        backend_config="{value = 10.0 : f32}"
      %call_2d = f32[1,4] bitcast(%call)
      ROOT %dus = f32[4,4]
        dynamic-update-slice(%p_buf, %call_2d, %p_i, %zero),
        backend_config={"dynamic_slice_config":
          {"loop_index":0,"linear":{"byte_offset":0,"byte_stride":16}}}
    }

    body {
      param = (s32[], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      buf = f32[4,4] get-tuple-element(param), index=1
      updated = f32[4,4] fusion(buf, i),
        kind=kCustom, calls=%dsf_computation,
        backend_config={"fusion_backend_config":{
          "kind":"__custom_fusion",
          "custom_fusion_config":
            {"name":"dynamic_slice_fusion"}}}
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[4,4]) tuple(next_i, updated)
    }

    cond {
      param = (s32[], f32[4,4]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      buf = f32[4,4] parameter(0)
      zero = s32[] constant(0)
      init = (s32[], f32[4,4]) tuple(zero, buf)
      while = (s32[], f32[4,4])
        while(init), condition=cond, body=body
      ROOT result = f32[4,4] get-tuple-element(while), index=1
    }
  )";

  Literal input = LiteralUtil::CreateR2<float>({{1.0f, 2.0f, 3.0f, 4.0f},
                                                {5.0f, 6.0f, 7.0f, 8.0f},
                                                {9.0f, 10.0f, 11.0f, 12.0f},
                                                {13.0f, 14.0f, 15.0f, 16.0f}});
  Literal expected =
      LiteralUtil::CreateR2<float>({{11.0f, 12.0f, 13.0f, 14.0f},
                                    {15.0f, 16.0f, 17.0f, 18.0f},
                                    {19.0f, 20.0f, 21.0f, 22.0f},
                                    {23.0f, 24.0f, 25.0f, 26.0f}});

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&input},
                                               /*run_hlo_passes=*/false));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, result));
}

bool HasDynamicSliceFusionWithTopK(const HloModule& module) {
  for (const HloComputation* computation : module.MakeNonfusionComputations()) {
    for (const HloInstruction* instr : computation->instructions()) {
      if (instr->opcode() != HloOpcode::kFusion) {
        continue;
      }
      absl::StatusOr<GpuBackendConfig> backend_config =
          instr->backend_config<GpuBackendConfig>();
      if (!backend_config.ok() || backend_config->fusion_backend_config()
                                          .custom_fusion_config()
                                          .name() != "dynamic_slice_fusion") {
        continue;
      }
      for (const HloInstruction* fused :
           instr->fused_instructions_computation()->instructions()) {
        if (fused->opcode() == HloOpcode::kCustomCall &&
            fused->custom_call_target() == "__gpu$TopK") {
          return true;
        }
      }
    }
  }
  return false;
}

using CompiledExecutable =
    std::pair<const HloModule*, std::unique_ptr<OpaqueExecutable>>;

struct TopKWhileLoopTestData {
  Literal input;
  Literal expected_vals;
  Literal expected_idxs;
};

TopKWhileLoopTestData MakeTopKWhileLoopTestData() {
  Literal input =
      LiteralUtil::CreateFullWithDescendingLayout<float>({2, 1024}, 0.0f);
  static constexpr int32_t kRow0Idxs[] = {500, 100, 900, 200,
                                          800, 300, 700, 400};
  static constexpr int32_t kRow1Idxs[] = {601, 201, 951, 301,
                                          851, 401, 751, 501};
  for (int j = 0; j < 8; ++j) {
    input.Set<float>({0, kRow0Idxs[j]}, 10.0f * (j + 1));
    input.Set<float>({1, kRow1Idxs[j]}, 10.0f * (j + 1) + 5.0f);
  }

  Literal expected_vals = LiteralUtil::CreateR2<float>(
      {{80.0f, 70.0f, 60.0f, 50.0f, 40.0f, 30.0f, 20.0f, 10.0f},
       {85.0f, 75.0f, 65.0f, 55.0f, 45.0f, 35.0f, 25.0f, 15.0f}});
  Literal expected_idxs = LiteralUtil::CreateR2<int32_t>(
      {{400, 700, 300, 800, 200, 900, 100, 500},
       {501, 751, 401, 851, 301, 951, 201, 601}});
  return {std::move(input), std::move(expected_vals), std::move(expected_idxs)};
}

TEST_F(DynamicSliceFusionV2Test, TopKInWhileLoop) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule test

    body {
      param = (s32[], f32[2,1024], f32[2,8], s32[2,8]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      in_buf = f32[2,1024] get-tuple-element(param), index=1
      out_vals = f32[2,8] get-tuple-element(param), index=2
      out_idxs = s32[2,8] get-tuple-element(param), index=3
      zero = s32[] constant(0)
      ds = f32[1,1024] dynamic-slice(in_buf, i, zero),
        dynamic_slice_sizes={1,1024}
      row = f32[1024] reshape(ds)
      topk = (f32[8], s32[8]) topk(row), k=8, largest=true, is_stable=true
      vals = f32[8] get-tuple-element(topk), index=0
      idxs = s32[8] get-tuple-element(topk), index=1
      vals_2d = f32[1,8] reshape(vals)
      idxs_2d = s32[1,8] reshape(idxs)
      next_vals = f32[2,8] dynamic-update-slice(out_vals, vals_2d, i, zero)
      next_idxs = s32[2,8] dynamic-update-slice(out_idxs, idxs_2d, i, zero)
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[2,1024], f32[2,8], s32[2,8])
        tuple(next_i, in_buf, next_vals, next_idxs)
    }

    cond {
      param = (s32[], f32[2,1024], f32[2,8], s32[2,8]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(2)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      in_buf = f32[2,1024] parameter(0)
      zero = s32[] constant(0)
      init_vals = f32[2,8] broadcast(f32[] constant(0)), dimensions={}
      init_idxs = s32[2,8] broadcast(s32[] constant(0)), dimensions={}
      init = (s32[], f32[2,1024], f32[2,8], s32[2,8])
        tuple(zero, in_buf, init_vals, init_idxs)
      while = (s32[], f32[2,1024], f32[2,8], s32[2,8])
        while(init), condition=cond, body=body
      r_vals = f32[2,8] get-tuple-element(while), index=2
      r_idxs = s32[2,8] get-tuple-element(while), index=3
      ROOT result = (f32[2,8], s32[2,8]) tuple(r_vals, r_idxs)
    }
  )hlo";

  TopKWhileLoopTestData data = MakeTopKWhileLoopTestData();
  ASSERT_OK_AND_ASSIGN(
      CompiledExecutable compiled,
      GetOptimizedModuleForExecutable(kHlo, GetModuleConfigForTest()));
  if (!device_description().gpu_compute_capability().IsOneAPI()) {
    EXPECT_TRUE(HasDynamicSliceFusionWithTopK(*compiled.first));
  }
  ASSERT_OK_AND_ASSIGN(
      Literal result, test_runner().ExecuteWithExecutable(compiled.second.get(),
                                                          {&data.input}));
  EXPECT_TRUE(
      LiteralTestUtil::Equal(data.expected_vals, LiteralSlice(result, {0})));
  EXPECT_TRUE(
      LiteralTestUtil::Equal(data.expected_idxs, LiteralSlice(result, {1})));
}

TEST_F(DynamicSliceFusionV2Test, BatchedTopKInWhileLoopWithFusedDUS) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule test

    body {
      param = (s32[], f32[2,32,1024], f32[2,32,8], s32[2,32,8]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      in_buf = f32[2,32,1024] get-tuple-element(param), index=1
      out_vals = f32[2,32,8] get-tuple-element(param), index=2
      out_idxs = s32[2,32,8] get-tuple-element(param), index=3
      zero = s32[] constant(0)
      ds = f32[1,32,1024] dynamic-slice(in_buf, i, zero, zero),
        dynamic_slice_sizes={1,32,1024}
      batch = f32[32,1024] reshape(ds)
      topk = (f32[32,8], s32[32,8]) topk(batch), k=8, largest=true,
        is_stable=true
      vals = f32[32,8] get-tuple-element(topk), index=0
      idxs = s32[32,8] get-tuple-element(topk), index=1
      vals_3d = f32[1,32,8] reshape(vals)
      idxs_3d = s32[1,32,8] reshape(idxs)
      next_vals = f32[2,32,8] dynamic-update-slice(
        out_vals, vals_3d, i, zero, zero)
      next_idxs = s32[2,32,8] dynamic-update-slice(
        out_idxs, idxs_3d, i, zero, zero)
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[2,32,1024], f32[2,32,8], s32[2,32,8])
        tuple(next_i, in_buf, next_vals, next_idxs)
    }

    cond {
      param = (s32[], f32[2,32,1024], f32[2,32,8], s32[2,32,8]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(2)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      in_buf = f32[2,32,1024] parameter(0)
      zero = s32[] constant(0)
      init_vals = f32[2,32,8] broadcast(f32[] constant(0)), dimensions={}
      init_idxs = s32[2,32,8] broadcast(s32[] constant(0)), dimensions={}
      init = (s32[], f32[2,32,1024], f32[2,32,8], s32[2,32,8])
        tuple(zero, in_buf, init_vals, init_idxs)
      while = (s32[], f32[2,32,1024], f32[2,32,8], s32[2,32,8])
        while(init), condition=cond, body=body
      r_vals = f32[2,32,8] get-tuple-element(while), index=2
      r_idxs = s32[2,32,8] get-tuple-element(while), index=3
      ROOT result = (f32[2,32,8], s32[2,32,8]) tuple(r_vals, r_idxs)
    }
  )hlo";

  Literal input =
      LiteralUtil::CreateFullWithDescendingLayout<float>({2, 32, 1024}, 0.0f);
  Literal expected_vals =
      LiteralUtil::CreateFullWithDescendingLayout<float>({2, 32, 8}, 0.0f);
  Literal expected_idxs =
      LiteralUtil::CreateFullWithDescendingLayout<int32_t>({2, 32, 8}, 0);
  for (int64_t s = 0; s < 2; ++s) {
    for (int64_t b = 0; b < 32; ++b) {
      for (int64_t j = 0; j < 8; ++j) {
        int32_t idx =
            static_cast<int32_t>((100 + b * 23 + s * 37 + j * 97) % 1024);
        float val = static_cast<float>((s + 1) * 1000 + b * 10 + (j + 1));
        input.Set<float>({s, b, idx}, val);
        expected_vals.Set<float>({s, b, 7 - j}, val);
        expected_idxs.Set<int32_t>({s, b, 7 - j}, idx);
      }
    }
  }

  HloModuleConfig config = GetModuleConfigForTest();
  // Disable verify_offsets so command-buffer recording of the embedded
  // CustomKernelThunk is also exercised when supported.
  config.mutable_debug_options()
      .set_xla_gpu_experimental_dynamic_slice_fusion_verify_offsets(false);
  ASSERT_OK_AND_ASSIGN(CompiledExecutable compiled,
                       GetOptimizedModuleForExecutable(kHlo, config));
  if (!device_description().gpu_compute_capability().IsOneAPI()) {
    EXPECT_TRUE(HasDynamicSliceFusionWithTopK(*compiled.first));
  }
  ASSERT_OK_AND_ASSIGN(Literal result, test_runner().ExecuteWithExecutable(
                                           compiled.second.get(), {&input}));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected_vals, LiteralSlice(result, {0})));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected_idxs, LiteralSlice(result, {1})));
}

TEST_F(DynamicSliceFusionV2Test, UnstableTopKInWhileLoopUsesCustomKernel) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule test

    body {
      param = (s32[], f32[2,1024], f32[2,8], s32[2,8]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      in_buf = f32[2,1024] get-tuple-element(param), index=1
      out_vals = f32[2,8] get-tuple-element(param), index=2
      out_idxs = s32[2,8] get-tuple-element(param), index=3
      zero = s32[] constant(0)
      ds = f32[1,1024] dynamic-slice(in_buf, i, zero),
        dynamic_slice_sizes={1,1024}
      row = f32[1024] reshape(ds)
      topk = (f32[8], s32[8]) topk(row), k=8, largest=true, is_stable=false
      vals = f32[8] get-tuple-element(topk), index=0
      idxs = s32[8] get-tuple-element(topk), index=1
      vals_2d = f32[1,8] reshape(vals)
      idxs_2d = s32[1,8] reshape(idxs)
      next_vals = f32[2,8] dynamic-update-slice(out_vals, vals_2d, i, zero)
      next_idxs = s32[2,8] dynamic-update-slice(out_idxs, idxs_2d, i, zero)
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[2,1024], f32[2,8], s32[2,8])
        tuple(next_i, in_buf, next_vals, next_idxs)
    }

    cond {
      param = (s32[], f32[2,1024], f32[2,8], s32[2,8]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(2)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      in_buf = f32[2,1024] parameter(0)
      zero = s32[] constant(0)
      init_vals = f32[2,8] broadcast(f32[] constant(0)), dimensions={}
      init_idxs = s32[2,8] broadcast(s32[] constant(0)), dimensions={}
      init = (s32[], f32[2,1024], f32[2,8], s32[2,8])
        tuple(zero, in_buf, init_vals, init_idxs)
      while = (s32[], f32[2,1024], f32[2,8], s32[2,8])
        while(init), condition=cond, body=body
      r_vals = f32[2,8] get-tuple-element(while), index=2
      r_idxs = s32[2,8] get-tuple-element(while), index=3
      ROOT result = (f32[2,8], s32[2,8]) tuple(r_vals, r_idxs)
    }
  )hlo";

  TopKWhileLoopTestData data = MakeTopKWhileLoopTestData();
  ASSERT_OK_AND_ASSIGN(
      CompiledExecutable compiled,
      GetOptimizedModuleForExecutable(kHlo, GetModuleConfigForTest()));
  if (!device_description().gpu_compute_capability().IsOneAPI()) {
    EXPECT_TRUE(HasDynamicSliceFusionWithTopK(*compiled.first));
  }
  ASSERT_OK_AND_ASSIGN(
      Literal result, test_runner().ExecuteWithExecutable(compiled.second.get(),
                                                          {&data.input}));
  EXPECT_TRUE(
      LiteralTestUtil::Equal(data.expected_vals, LiteralSlice(result, {0})));
  EXPECT_TRUE(
      LiteralTestUtil::Equal(data.expected_idxs, LiteralSlice(result, {1})));
}

}  // namespace
}  // namespace xla::gpu
