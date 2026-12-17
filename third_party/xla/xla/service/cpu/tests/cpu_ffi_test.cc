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

#include <cstdint>
#include <memory>
#include <utility>

#include <gmock/gmock.h>
#include "absl/status/status.h"
#include "xla/debug_options_flags.h"
#include "xla/ffi/ffi.h"
#include "xla/ffi/ffi_api.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/literal.h"
#include "xla/service/hlo.pb.h"
#include "xla/shape_util.h"
#include "xla/tests/hlo_pjrt_test_base.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

absl::Status HostIOCallback(ffi::Token, ffi::Result<ffi::Token>,
                            ffi::Result<ffi::AnyBuffer>) {
  return absl::OkStatus();
}

XLA_FFI_DEFINE_HANDLER(
    kIOCallback, HostIOCallback,
    ffi::Ffi::Bind().Arg<ffi::Token>().Ret<ffi::Token>().Ret<ffi::AnyBuffer>());

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "__xla_test$$io_callback", "Host",
                         kIOCallback);

class CpuFFITest : public HloTestBase {
 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = GetDebugOptionsFromFlags();
    return debug_options;
  }
};

TEST_F(CpuFFITest, PinUnpinRoundTrip) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    HloModule pin_unpin
    ENTRY main {
      value = s32[] constant(17)
      pinned = b(s32[]) custom-call(value), custom_call_target="Pin",
        output_to_operand_aliasing={{}: (0, {})}
      ROOT result = s32[] custom-call(pinned), custom_call_target="Unpin",
        output_to_operand_aliasing={{}: (0, {})}
    })"));
  ASSERT_OK_AND_ASSIGN(auto result, Execute(std::move(module), {}));
  EXPECT_EQ(result.GetFirstElement<int32_t>(), 17);
}

absl::Status FillBuffer(ffi::BufferR0<S32> buffer,
                        ffi::Result<ffi::BufferR0<S32>> result) {
  if (buffer.typed_data() != result->typed_data()) {
    return absl::InternalError("Expected an aliased output buffer");
  }
  *result->typed_data() = 42;
  return absl::OkStatus();
}

XLA_FFI_DEFINE_HANDLER(
    kFillBuffer, FillBuffer,
    ffi::Ffi::Bind().Arg<ffi::BufferR0<S32>>().Ret<ffi::BufferR0<S32>>());
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "__xla_test$$fill_buffer", "Host",
                         kFillBuffer);

TEST_F(CpuFFITest, CreateBufferAndWriteInPlace) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    HloModule create_buffer
    ENTRY main {
      buffer = b(s32[]) custom-call(), custom_call_target="CreateBuffer"
      filled = b(s32[]) custom-call(buffer),
        custom_call_target="__xla_test$$fill_buffer",
        output_to_operand_aliasing={{}: (0, {})}, api_version=API_VERSION_TYPED_FFI
      ROOT result = s32[] custom-call(filled), custom_call_target="Unpin",
        output_to_operand_aliasing={{}: (0, {})}
    })"));
  ASSERT_OK_AND_ASSIGN(auto result, Execute(std::move(module), {}));
  EXPECT_EQ(result.GetFirstElement<int32_t>(), 42);
}

TEST_F(CpuFFITest, EmulateImpureCallbackWithTokens) {
  std::unique_ptr<HloModule> module = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());

  HloInstruction* p0 = builder.AddInstruction(HloInstruction::CreateToken());
  auto instr = Cast<HloCustomCallInstruction>(
      builder.AddInstruction(HloInstruction::CreateCustomCall(
          ShapeUtil::MakeTupleShape(
              {ShapeUtil::MakeTokenShape(), ShapeUtil::MakeShape(S32, {})}),
          {p0}, "__xla_test$$io_callback", "",
          CustomCallApiVersion::API_VERSION_TYPED_FFI)));

  instr->set_custom_call_has_side_effect(true);
  module->AddEntryComputation(builder.Build());

  EXPECT_OK(Execute(std::move(module), {}));
}

}  // namespace
}  // namespace xla
