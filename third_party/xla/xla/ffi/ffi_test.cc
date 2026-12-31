/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/ffi/ffi.h"

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/cpu/ffi.h"
#include "xla/backends/gpu/ffi/ffi.h"
#include "xla/custom_options.h"
#include "xla/executable_run_options.h"
#include "xla/ffi/api/api.h"
#include "xla/ffi/api/c_api.h"
#include "xla/ffi/attribute_map.h"
#include "xla/ffi/call_frame.h"
#include "xla/ffi/execution_context.h"
#include "xla/ffi/execution_state.h"
#include "xla/ffi/ffi_interop.h"
#include "xla/ffi/ffi_registry.h"
#include "xla/ffi/invoke.h"
#include "xla/ffi/type_registry.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/stream.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/chain.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/xla_data.pb.h"

#define EIGEN_USE_THREADS
#include "unsupported/Eigen/CXX11/Tensor"

namespace xla::ffi {

static const XLA_FFI_Api* Api() { return GetXlaFfiApi(); }

template <typename T>
static XLA_FFI_Buffer MakeBuffer(PrimitiveType dtype, absl::Span<T> storage,
                                 absl::Span<int64_t> dims) {
  return {XLA_FFI_Buffer_STRUCT_SIZE,           nullptr,
          static_cast<XLA_FFI_DataType>(dtype), storage.data(),
          static_cast<int64_t>(dims.size()),    dims.data()};
}

struct PairOfI32AndF32 {
  int32_t i32;
  float f32;
};

struct TupleOfI32 {
  int32_t i32_0;
  int32_t i32_1;
  int32_t i32_2;
  int32_t i32_3;
};

}  // namespace xla::ffi

XLA_FFI_REGISTER_STRUCT_ATTR_DECODING(::xla::ffi::PairOfI32AndF32,
                                      ::xla::ffi::StructMember<int32_t>("i32"),
                                      ::xla::ffi::StructMember<float>("f32"));
XLA_FFI_REGISTER_STRUCT_ATTR_DECODING(
    ::xla::ffi::TupleOfI32, ::xla::ffi::StructMember<int32_t>("i32_0"),
    ::xla::ffi::StructMember<int32_t>("i32_1"),
    ::xla::ffi::StructMember<int32_t>("i32_2"),
    ::xla::ffi::StructMember<int32_t>("i32_3"));

namespace xla::ffi {

using ::testing::_;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::IsSupersetOf;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;

TEST(FfiTest, StaticHandlerRegistration) {
  static constexpr auto* noop = +[] { return absl::OkStatus(); };

  // Use explicit binding specification.
  XLA_FFI_DEFINE_HANDLER(NoOp0, noop, Ffi::Bind(),
                         {Traits::kCmdBufferCompatible});

  // Automatically infer binding specification from function signature.
  XLA_FFI_DEFINE_HANDLER(NoOp1, noop);

  XLA_FFI_REGISTER_HANDLER(GetXlaFfiApi(), "no-op-0", "Host", NoOp0);
  XLA_FFI_REGISTER_HANDLER(GetXlaFfiApi(), "no-op-1", "Host", NoOp1);

  auto handler0 = FindHandler("no-op-0", "Host");
  auto handler1 = FindHandler("no-op-1", "Host");

  TF_ASSERT_OK(handler0.status());
  TF_ASSERT_OK(handler1.status());

  ASSERT_EQ(handler0->metadata.traits,
            XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE);
  ASSERT_EQ(handler1->metadata.traits, 0);

  // Check that platform name was canonicalized an we can find handlers
  // registered for "Host" platform as "Cpu" handlers.
  TF_ASSERT_OK_AND_ASSIGN(auto handlers, StaticRegisteredHandlers("Cpu"));
  EXPECT_THAT(handlers, IsSupersetOf({Pair("no-op-0", _), Pair("no-op-1", _)}));
}

TEST(FfiTest, RegistrationTraitsBackwardsCompatibility) {
  static constexpr auto* noop = +[] { return absl::OkStatus(); };
  XLA_FFI_DEFINE_HANDLER(NoOp, noop, Ffi::Bind());
  XLA_FFI_REGISTER_HANDLER(GetXlaFfiApi(), "traits-bwd-compat", "Host", NoOp,
                           XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE);
  auto handler = FindHandler("traits-bwd-compat", "Host");
  TF_ASSERT_OK(handler.status());
  ASSERT_EQ(handler->metadata.traits,
            XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE);
}

// Declare XLA FFI handler as a function (extern "C" declaration).
XLA_FFI_DECLARE_HANDLER_SYMBOL(NoOpHandler);

// Define XLA FFI handler as a function forwarded to `NoOp` implementation.
static absl::Status NoOp() { return absl::OkStatus(); }
XLA_FFI_DEFINE_HANDLER_SYMBOL(NoOpHandler, NoOp, Ffi::Bind());

TEST(FfiTest, StaticHandlerSymbolRegistration) {
  XLA_FFI_REGISTER_HANDLER(GetXlaFfiApi(), "no-op-sym-0", "Host", NoOpHandler);

  // Use "Cpu" platform to check that platform name was canonicalized.
  auto handler0 = FindHandler("no-op-sym-0", "Cpu");

  TF_ASSERT_OK(handler0.status());
  ASSERT_EQ(handler0->metadata.traits, 0);
}

TEST(FfiTest, ForwardError) {
  auto call_frame = CallFrameBuilder(/*num_args=*/0, /*num_rets=*/0).Build();
  auto handler = Ffi::Bind().To([] { return absl::AbortedError("Ooops!"); });
  auto status = Invoke(Api(), *handler, call_frame);
  ASSERT_EQ(status.message(), "Ooops!");
}

TEST(FfiTest, CatchException) {
  auto call_frame = CallFrameBuilder(/*num_args=*/0, /*num_rets=*/0).Build();
  XLA_FFI_DEFINE_HANDLER(
      handler,
      []() {
        throw std::runtime_error("Ooops!");
        return absl::OkStatus();
      },
      Ffi::Bind());
  auto status = Invoke(Api(), *handler, call_frame);
  ASSERT_EQ(status.message(), "XLA FFI call failed: Ooops!");
}

TEST(FfiTest, CatchExceptionExplicit) {
  auto call_frame = CallFrameBuilder(/*num_args=*/0, /*num_rets=*/0).Build();
  auto handler = Ffi::Bind().To([]() {
    throw std::runtime_error("Ooops!");
    return absl::OkStatus();
  });
  auto status = Invoke(Api(), *handler, call_frame);
  ASSERT_EQ(status.message(), "XLA FFI call failed: Ooops!");
}

TEST(FfiTest, WrongNumArgs) {
  CallFrameBuilder builder(/*num_args=*/1, /*num_rets=*/0);
  builder.AddBufferArg(se::DeviceAddressBase(nullptr), PrimitiveType::F32, {});
  auto call_frame = builder.Build();

  auto handler = Ffi::Bind().Arg<AnyBuffer>().Arg<AnyBuffer>().To(
      [](AnyBuffer, AnyBuffer) { return absl::OkStatus(); });

  auto status = Invoke(Api(), *handler, call_frame);

  EXPECT_THAT(
      status,
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr(
              "[execute] Wrong number of arguments: expected 2 but got 1")));
}

TEST(FfiTest, WrongNumAttrs) {
  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("i32", 42);
  attrs.Insert("f32", 42.0f);

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto handler = Ffi::Bind().Attr<int32_t>("i32").To(
      [](int32_t) { return absl::OkStatus(); });

  auto status = Invoke(Api(), *handler, call_frame);

  EXPECT_THAT(
      status,
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr(
              "[execute] Wrong number of attributes: expected 1 but got 2")));
}

TEST(FfiTest, IgnoreAttrs) {
  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("i32", 42);
  attrs.Insert("f32", 42.0f);

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  // If signature doesn't have attributes, then we can safely ignore them.
  auto handler = Ffi::Bind().To([]() { return absl::OkStatus(); });

  auto status = Invoke(Api(), *handler, call_frame);
  TF_ASSERT_OK(status);
}

TEST(FfiTest, RunId) {
  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  auto call_frame = builder.Build();

  auto handler = Ffi::Bind().Ctx<RunId>().Ctx().To(
      [&](RunId run_id, Context context) -> absl::Status {
        EXPECT_EQ(run_id.ToInt(), 42);
        ABSL_ASSIGN_OR_RETURN(RunId run_id_from_context, context.get<RunId>());
        EXPECT_EQ(run_id_from_context.ToInt(), 42);
        return absl::OkStatus();
      });

  InvokeContext context;
  context.run_id = RunId{42};

  auto status = Invoke(Api(), *handler, call_frame, context);
  TF_ASSERT_OK(status);
}

struct MyCExtension {
  XLA_FFI_Extension extension_base;
  int32_t my_data;
};

// Context is a wrapper around the C API extension.
struct MyContext {
  const MyCExtension* ext;
};

struct MyExtension {
  using Type = MyContext;
  using CExtension = MyCExtension;

  static constexpr auto kName = "MyExtension";
  static constexpr int64_t kExtensionType = 1234;
  static constexpr int32_t kMajorVersion = 1;
  static constexpr int32_t kMinorVersion = 2;

  static bool Support(int32_t major_version, int32_t minor_version) {
    return major_version == kMajorVersion && minor_version <= kMinorVersion;
  }

  static Type Create(const XLA_FFI_Api*, const CExtension* ext) {
    return Type{ext};
  }
};

struct AnotherExtension : public MyExtension {
  static constexpr auto kName = "AnotherExtension";
  static constexpr int64_t kExtensionType = 1236;
  static constexpr int32_t kMajorVersion = 3;
  static constexpr int32_t kMinorVersion = 2;
};

TEST(FfiTest, DecodeExtension) {
  MyCExtension test_ext;
  test_ext.extension_base = MakeExtensionHeader<MyExtension>();
  test_ext.my_data = 42;

  bool handler_called = false;

  auto handler = Ffi::Bind().Ctx<Extension<MyExtension>>().To(
      [&](const MyExtension::Type ctx) -> absl::Status {
        EXPECT_NE(ctx.ext, nullptr);
        EXPECT_EQ(ctx.ext->my_data, 42);
        EXPECT_EQ(ctx.ext->extension_base.id.major_version,
                  MyExtension::kMajorVersion);
        EXPECT_EQ(ctx.ext->extension_base.id.minor_version,
                  MyExtension::kMinorVersion);
        handler_called = true;
        return absl::OkStatus();
      });

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  auto call_frame = builder.Build();

  InvokeContext context;
  context.extension_start = reinterpret_cast<XLA_FFI_Extension*>(&test_ext);

  auto status = Invoke(Api(), *handler, call_frame, context);
  EXPECT_TRUE(handler_called);
  ASSERT_OK(status);

  // Check that version mismatch causes an error.
  test_ext.extension_base.id.major_version = 5;
  test_ext.extension_base.id.minor_version = 0;
  status = Invoke(Api(), *handler, call_frame, context);
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Extension version mismatch"));
}

TEST(FfiTest, DecodeExtensionNotFound) {
  MyCExtension test_ext;
  test_ext.extension_base = MakeExtensionHeader<MyExtension>();
  test_ext.my_data = 42;
  bool handler_called = false;

  auto handler = Ffi::Bind().Ctx<Extension<AnotherExtension>>().To(
      [&](const AnotherExtension::Type ext) -> absl::Status {
        handler_called = true;
        return absl::OkStatus();
      });

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  auto call_frame = builder.Build();

  InvokeContext context;
  context.extension_start = reinterpret_cast<XLA_FFI_Extension*>(&test_ext);

  auto status = Invoke(Api(), *handler, call_frame, context);
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.message(), HasSubstr("Extension not found in context"));
  EXPECT_FALSE(handler_called);
}

TEST(FfiTest, BuiltinAttributes) {
  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("pred", true);
  attrs.Insert("i8", static_cast<int8_t>(42));
  attrs.Insert("i16", static_cast<int16_t>(42));
  attrs.Insert("i32", static_cast<int32_t>(42));
  attrs.Insert("i64", static_cast<int64_t>(42));
  attrs.Insert("f32", 42.0f);
  attrs.Insert("f64", 42.0);
  attrs.Insert("str", "foo");

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto fn = [&](bool pred, int8_t i8, int16_t i16, int32_t i32, int64_t i64,
                float f32, double f64, absl::string_view str) {
    EXPECT_EQ(pred, true);
    EXPECT_EQ(i8, 42);
    EXPECT_EQ(i16, 42);
    EXPECT_EQ(i32, 42);
    EXPECT_EQ(i64, 42);
    EXPECT_EQ(f32, 42.0f);
    EXPECT_EQ(f64, 42.0);
    EXPECT_EQ(str, "foo");
    return absl::OkStatus();
  };

  auto handler = Ffi::Bind()
                     .Attr<bool>("pred")
                     .Attr<int8_t>("i8")
                     .Attr<int16_t>("i16")
                     .Attr<int32_t>("i32")
                     .Attr<int64_t>("i64")
                     .Attr<float>("f32")
                     .Attr<double>("f64")
                     .Attr<absl::string_view>("str")
                     .To(fn);

  auto status = Invoke(Api(), *handler, call_frame);

  TF_ASSERT_OK(status);
}

TEST(FfiTest, BuiltinAttributesAutoBinding) {
  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("i32", 42);
  attrs.Insert("f32", 42.0f);
  attrs.Insert("str", "foo");

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  static constexpr char kI32[] = "i32";
  static constexpr char kF32[] = "f32";
  static constexpr char kStr[] = "str";

  auto fn = [&](Attr<int32_t, kI32> i32, Attr<float, kF32> f32,
                Attr<absl::string_view, kStr> str) {
    EXPECT_EQ(*i32, 42);
    EXPECT_EQ(*f32, 42.0f);
    EXPECT_EQ(*str, "foo");
    return absl::OkStatus();
  };

  auto handler = Ffi::BindTo(fn);
  auto status = Invoke(Api(), *handler, call_frame);
  TF_ASSERT_OK(status);
}

TEST(FfiTest, ArrayAttr) {
  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("arr0", std::vector<int8_t>({1, 2, 3, 4}));
  attrs.Insert("arr1", std::vector<int16_t>({1, 2, 3, 4}));
  attrs.Insert("arr2", std::vector<int32_t>({1, 2, 3, 4}));
  attrs.Insert("arr3", std::vector<int64_t>({1, 2, 3, 4}));
  attrs.Insert("arr4", std::vector<float>({1, 2, 3, 4}));
  attrs.Insert("arr5", std::vector<double>({1, 2, 3, 4}));

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto fn = [&](auto arr0, auto arr1, auto arr2, auto arr3, auto arr4,
                auto arr5) {
    EXPECT_EQ(arr0, absl::Span<const int8_t>({1, 2, 3, 4}));
    EXPECT_EQ(arr1, absl::Span<const int16_t>({1, 2, 3, 4}));
    EXPECT_EQ(arr2, absl::Span<const int32_t>({1, 2, 3, 4}));
    EXPECT_EQ(arr3, absl::Span<const int64_t>({1, 2, 3, 4}));
    EXPECT_EQ(arr4, absl::Span<const float>({1, 2, 3, 4}));
    EXPECT_EQ(arr5, absl::Span<const double>({1, 2, 3, 4}));
    return absl::OkStatus();
  };

  auto handler = Ffi::Bind()
                     .Attr<absl::Span<const int8_t>>("arr0")
                     .Attr<absl::Span<const int16_t>>("arr1")
                     .Attr<absl::Span<const int32_t>>("arr2")
                     .Attr<absl::Span<const int64_t>>("arr3")
                     .Attr<absl::Span<const float>>("arr4")
                     .Attr<absl::Span<const double>>("arr5")
                     .To(fn);
  auto status = Invoke(Api(), *handler, call_frame);

  TF_ASSERT_OK(status);
}

TEST(FfiTest, PointerAttr) {
  std::string foo = "foo";

  // Test for convenience attr binding that casts i64 attribute to user-type
  // pointers. It's up to the user to guarantee that pointer is valid.
  auto ptr = reinterpret_cast<uintptr_t>(&foo);
  static_assert(sizeof(ptr) == sizeof(int64_t));

  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("ptr", static_cast<int64_t>(ptr));

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto fn = [&](const std::string* str) {
    EXPECT_EQ(*str, "foo");
    return absl::OkStatus();
  };

  auto handler = Ffi::Bind().Attr<Pointer<std::string>>("ptr").To(fn);
  auto status = Invoke(Api(), *handler, call_frame);

  TF_ASSERT_OK(status);
}

TEST(FfiTest, AttrsAsDictionary) {
  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("i32", 42);
  attrs.Insert("f32", 42.0f);
  attrs.Insert("str", "foo");

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto fn = [&](Dictionary dict) {
    EXPECT_EQ(dict.size(), 3);

    EXPECT_TRUE(dict.contains("i32"));
    EXPECT_TRUE(dict.contains("f32"));
    EXPECT_TRUE(dict.contains("str"));

    absl::StatusOr<int32_t> i32 = dict.get<int32_t>("i32");
    absl::StatusOr<float> f32 = dict.get<float>("f32");
    absl::StatusOr<absl::string_view> str = dict.get<absl::string_view>("str");

    EXPECT_TRUE(i32.ok());
    EXPECT_TRUE(f32.ok());
    EXPECT_TRUE(str.ok());

    if (i32.ok()) {
      EXPECT_EQ(*i32, 42);
    }
    if (f32.ok()) {
      EXPECT_EQ(*f32, 42.0f);
    }
    if (str.ok()) {
      EXPECT_EQ(*str, "foo");
    }

    EXPECT_FALSE(dict.contains("i64"));
    EXPECT_FALSE(dict.get<int64_t>("i32").ok());
    EXPECT_FALSE(dict.get<int64_t>("i64").ok());

    return absl::OkStatus();
  };

  auto handler = Ffi::Bind().Attrs().To(fn);
  auto status = Invoke(Api(), *handler, call_frame);

  TF_ASSERT_OK(status);
}

TEST(FfiTest, CustomOptionsAsDictionary) {
  xla::CustomOptions options(
      {{"i64", int64_t{42}}, {"str", std::string("value")}});
  auto call_frame = CallFrameBuilder(0, 0).Build();
  auto handler = Ffi::Bind().Ctx<CustomOptions>().To([](Dictionary options) {
    EXPECT_THAT(options.get<int64_t>("i64"), absl_testing::IsOkAndHolds(42));
    EXPECT_THAT(options.get<absl::string_view>("str"),
                absl_testing::IsOkAndHolds("value"));
    return absl::OkStatus();
  });
  InvokeContext context;
  context.custom_options = &options;
  EXPECT_OK(Invoke(Api(), *handler, call_frame, context));
}

TEST(FfiTest, DictionaryAttr) {
  AttributesMap dict0;
  dict0.try_emplace("i32", 42);

  AttributesMap dict1;
  dict1.try_emplace("f32", 42.0f);

  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("dict0", dict0);
  attrs.Insert("dict1", dict1);

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto fn = [&](Dictionary dict0, Dictionary dict1) {
    EXPECT_EQ(dict0.size(), 1);
    EXPECT_EQ(dict1.size(), 1);

    EXPECT_TRUE(dict0.contains("i32"));
    EXPECT_TRUE(dict1.contains("f32"));

    absl::StatusOr<int32_t> i32 = dict0.get<int32_t>("i32");
    absl::StatusOr<float> f32 = dict1.get<float>("f32");

    EXPECT_TRUE(i32.ok());
    EXPECT_TRUE(f32.ok());

    if (i32.ok()) {
      EXPECT_EQ(*i32, 42);
    }
    if (f32.ok()) {
      EXPECT_EQ(*f32, 42.0f);
    }

    return absl::OkStatus();
  };

  auto handler =
      Ffi::Bind().Attr<Dictionary>("dict0").Attr<Dictionary>("dict1").To(fn);

  auto status = Invoke(Api(), *handler, call_frame);

  TF_ASSERT_OK(status);
}

TEST(FfiTest, StructAttr) {
  AttributesMap dict;
  dict.try_emplace("i32", 42);
  dict.try_emplace("f32", 42.0f);

  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("str", "foo");
  attrs.Insert("i32_and_f32", dict);

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto fn = [&](absl::string_view str, PairOfI32AndF32 i32_and_f32) {
    EXPECT_EQ(str, "foo");
    EXPECT_EQ(i32_and_f32.i32, 42);
    EXPECT_EQ(i32_and_f32.f32, 42.0f);
    return absl::OkStatus();
  };

  auto handler = Ffi::Bind()
                     .Attr<absl::string_view>("str")
                     .Attr<PairOfI32AndF32>("i32_and_f32")
                     .To(fn);

  auto status = Invoke(Api(), *handler, call_frame);

  TF_ASSERT_OK(status);
}

TEST(FfiTest, AttrsAsStruct) {
  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("i32", 42);
  attrs.Insert("f32", 42.0f);

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto fn = [&](PairOfI32AndF32 i32_and_f32) {
    EXPECT_EQ(i32_and_f32.i32, 42);
    EXPECT_EQ(i32_and_f32.f32, 42.0f);
    return absl::OkStatus();
  };

  auto handler = Ffi::Bind().Attrs<PairOfI32AndF32>().To(fn);
  auto status = Invoke(Api(), *handler, call_frame);

  TF_ASSERT_OK(status);
}

TEST(FfiTest, DecodingErrors) {
  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("i32", 42);
  attrs.Insert("i64", 42);
  attrs.Insert("f32", 42.0f);
  attrs.Insert("str", "foo");

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto fn = [](int32_t, int64_t, float, absl::string_view) {
    return absl::OkStatus();
  };

  auto handler = Ffi::Bind()
                     .Attr<int32_t>("not_i32_should_fail")
                     .Attr<int64_t>("not_i64_should_fail")
                     .Attr<float>("f32")
                     .Attr<absl::string_view>("not_str_should_fail")
                     .To(fn);

  auto status = Invoke(Api(), *handler, call_frame);

  EXPECT_TRUE(absl::StrContains(
      status.message(),
      "Failed to decode all FFI handler operands (bad operands at: 0, 1, 3)"))
      << "status.message():\n"
      << status.message() << "\n";

  EXPECT_TRUE(absl::StrContains(
      status.message(), "Attribute name mismatch: i32 vs not_i32_should_fail"))
      << "status.message():\n"
      << status.message() << "\n";

  EXPECT_TRUE(absl::StrContains(
      status.message(), "Attribute name mismatch: i64 vs not_i64_should_fail"))
      << "status.message():\n"
      << status.message() << "\n";

  EXPECT_TRUE(absl::StrContains(
      status.message(), "Attribute name mismatch: str vs not_str_should_fail"))
      << "status.message():\n"
      << status.message() << "\n";
}

TEST(FfiTest, AnyBufferArgument) {
  std::vector<float> storage(4, 0.0f);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(float));

  CallFrameBuilder builder(/*num_args=*/1, /*num_rets=*/0);
  builder.AddBufferArg(memory, PrimitiveType::F32, /*dims=*/{2, 2});
  auto call_frame = builder.Build();

  auto fn = [&](AnyBuffer buffer) {
    EXPECT_EQ(buffer.element_type(), PrimitiveType::F32);
    EXPECT_EQ(buffer.untyped_data(), storage.data());
    EXPECT_EQ(buffer.typed_data<float>(),
              reinterpret_cast<float*>(storage.data()));
    EXPECT_EQ(buffer.reinterpret_data<int32_t>(),
              reinterpret_cast<int32_t*>(storage.data()));
    AnyBuffer::Dimensions dimensions = buffer.dimensions();
    EXPECT_EQ(dimensions.size(), 2);
    EXPECT_EQ(dimensions[0], 2);
    EXPECT_EQ(dimensions[1], 2);
    return absl::OkStatus();
  };

  {  // Test explicit binding signature declaration.
    auto handler = Ffi::Bind().Arg<AnyBuffer>().To(fn);
    auto status = Invoke(Api(), *handler, call_frame);
    TF_ASSERT_OK(status);
  }

  {  // Test inferring binding signature from a handler type.
    auto handler = Ffi::BindTo(fn);
    auto status = Invoke(Api(), *handler, call_frame);
    TF_ASSERT_OK(status);
  }
}

TEST(FfiTest, TypedAndRankedBufferArgument) {
  std::vector<float> storage(4, 0.0f);
  se::DeviceAddressBase memory(storage.data(), storage.size() * sizeof(float));

  CallFrameBuilder builder(/*num_args=*/1, /*num_rets=*/0);
  builder.AddBufferArg(memory, PrimitiveType::F32, /*dims=*/{2, 2});
  auto call_frame = builder.Build();

  auto fn = [&](BufferR2<PrimitiveType::F32> buffer) {
    EXPECT_EQ(buffer.untyped_data(), storage.data());
    EXPECT_EQ(buffer.element_count(), storage.size());
    EXPECT_EQ(buffer.dimensions().size(), 2);
    return absl::OkStatus();
  };

  {  // Test explicit binding signature declaration.
    auto handler = Ffi::Bind().Arg<BufferR2<PrimitiveType::F32>>().To(fn);
    auto status = Invoke(Api(), *handler, call_frame);
    TF_ASSERT_OK(status);
  }

  {  // Test inferring binding signature from a handler type.
    auto handler = Ffi::BindTo(fn);
    auto status = Invoke(Api(), *handler, call_frame);
    TF_ASSERT_OK(status);
  }
}

TEST(FfiTest, BufferSizeBytes) {
  std::vector<uint8_t> storage(16);
  se::DeviceAddressBase memory(storage.data(), storage.size());

  CallFrameBuilder builder(/*num_args=*/4, /*num_rets=*/0);
  builder.AddBufferArg(memory, PrimitiveType::F32, /*dims=*/{3});
  builder.AddBufferArg(memory, PrimitiveType::PRED, /*dims=*/{3});
  builder.AddBufferArg(memory, PrimitiveType::S4, /*dims=*/{3});
  builder.AddBufferArg(memory, PrimitiveType::U2, /*dims=*/{5});
  auto call_frame = builder.Build();

  auto fn = [](AnyBuffer f32, AnyBuffer pred, AnyBuffer s4,
               Buffer<PrimitiveType::U2> u2) {
    EXPECT_EQ(f32.size_bytes(), 12);
    EXPECT_EQ(pred.size_bytes(), 3);
    EXPECT_EQ(s4.size_bytes(), 2);
    EXPECT_EQ(s4.device_memory().size(), 2);
    EXPECT_EQ(u2.size_bytes(), 2);
    return absl::OkStatus();
  };

  auto handler = Ffi::BindTo(fn);
  TF_ASSERT_OK(Invoke(Api(), *handler, call_frame));
}

TEST(FfiTest, BufferMatchingComposesPatterns) {
  namespace m = ::xla::ffi::match;

  std::vector<float> input_storage(4, 0.0f);
  int64_t input_dims[] = {2, 2};
  XLA_FFI_Buffer input_buffer = MakeBuffer(F32, absl::MakeSpan(input_storage),
                                           absl::MakeSpan(input_dims));

  AnyBuffer rank_two(&input_buffer);
  ASSERT_OK(Verify("rank_two", rank_two, m::Buffer().WithRank<2>()));
  EXPECT_EQ(rank_two.dimensions().size(), 2);

  int64_t rows = -1;
  ASSERT_OK_AND_ASSIGN(BufferR2<F32> input,
                       Match("input", AnyBuffer(&input_buffer),
                             m::Buffer<F32>().WithDims(&rows, 2)));
  EXPECT_EQ(rows, 2);
  EXPECT_EQ(input.typed_data(), input_storage.data());

  std::vector<float> output_storage(4, 0.0f);
  int64_t output_dims[] = {1, 2, 2};
  XLA_FFI_Buffer output_buffer = MakeBuffer(F32, absl::MakeSpan(output_storage),
                                            absl::MakeSpan(output_dims));
  Result<AnyBuffer> output_result{AnyBuffer(&output_buffer)};

  ASSERT_OK_AND_ASSIGN(
      Result<BufferR3<F32>> output,
      Match("output", output_result,
            m::Buffer().WithDType<F32>().WithDims(1, rows, 2)));
  EXPECT_EQ(output->typed_data(), output_storage.data());

  ASSERT_OK(
      Verify("typed_input", input, m::Buffer<F32, 2>().WithDims(rows, 2)));
  EXPECT_THAT(
      Verify("typed_input", input, m::Buffer<S32, 2>()),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             HasSubstr("expected dtype s32 but got f32")));
}

TEST(FfiTest, BufferMatchingUnifiesDimensionCaptures) {
  namespace m = ::xla::ffi::match;

  std::vector<float> storage(6, 0.0f);
  int64_t square_dims[] = {2, 2};
  XLA_FFI_Buffer square_buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(square_dims));

  int64_t n = -1;
  auto square_pattern = m::Buffer<F32>().WithDims(&n, &n);

  ASSERT_OK_AND_ASSIGN(
      BufferR2<F32> square,
      Match("square", AnyBuffer(&square_buffer), square_pattern));
  EXPECT_EQ(n, 2);
  EXPECT_EQ(square.typed_data(), storage.data());

  n = 7;
  int64_t nonsquare_dims[] = {2, 3};
  XLA_FFI_Buffer nonsquare_buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(nonsquare_dims));
  absl::StatusOr<BufferR2<F32>> nonsquare =
      Match("nonsquare", AnyBuffer(&nonsquare_buffer), square_pattern);

  EXPECT_THAT(nonsquare.status(),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  HasSubstr("expected dimension 1 to be 2 but got 3")));
  EXPECT_EQ(n, 7);
}

TEST(FfiTest, BufferMatchingVerifiesDTypeSet) {
  namespace m = ::xla::ffi::match;

  std::vector<int64_t> storage(4, 0);
  int64_t dims[] = {4};
  XLA_FFI_Buffer s32_buffer =
      MakeBuffer(S32, absl::MakeSpan(storage), absl::MakeSpan(dims));

  auto index_pattern = m::Buffer().WithDType<S32, S64>().WithRank<1>();

  ASSERT_OK(Verify("indices", AnyBuffer(&s32_buffer), index_pattern));

  XLA_FFI_Buffer s64_buffer =
      MakeBuffer(S64, absl::MakeSpan(storage), absl::MakeSpan(dims));
  ASSERT_OK(Verify("indices", AnyBuffer(&s64_buffer), index_pattern));

  XLA_FFI_Buffer f32_buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(dims));
  EXPECT_THAT(Verify("indices", AnyBuffer(&f32_buffer), index_pattern),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  HasSubstr("expected dtype to be one of [s32, s64]")));
}

TEST(FfiTest, BufferMatchingVerifiesRankSet) {
  namespace m = ::xla::ffi::match;

  std::vector<float> storage(4, 0.0f);
  int64_t dims[] = {2, 2};
  XLA_FFI_Buffer rank2_buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(dims));

  auto rank_pattern = m::Buffer<F32>().WithRank<1, 2>();

  ASSERT_OK(Verify("input", AnyBuffer(&rank2_buffer), rank_pattern));
  ASSERT_OK(Verify("input", AnyBuffer(&rank2_buffer),
                   rank_pattern.WithDim<1>(m::Dim())));

  int64_t rank3_dims[] = {1, 2, 2};
  XLA_FFI_Buffer rank3_buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(rank3_dims));

  EXPECT_THAT(
      Verify("input", AnyBuffer(&rank3_buffer), rank_pattern),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             HasSubstr("expected rank to be one of [1, 2]")));
}

TEST(FfiTest, BufferMatchingMatchesShapeAndDTypeOfBuffer) {
  namespace m = ::xla::ffi::match;

  std::vector<float> reference_storage(6, 0.0f);
  int64_t reference_dims[] = {2, 3};
  XLA_FFI_Buffer reference_buffer = MakeBuffer(
      F32, absl::MakeSpan(reference_storage), absl::MakeSpan(reference_dims));
  AnyBuffer reference(&reference_buffer);

  std::vector<float> matching_storage(6, 0.0f);
  int64_t matching_dims[] = {2, 3};
  XLA_FFI_Buffer matching_buffer = MakeBuffer(
      F32, absl::MakeSpan(matching_storage), absl::MakeSpan(matching_dims));

  auto like_reference = m::Buffer<S32, 1>().Like(reference).WithRank<2>();
  ASSERT_OK(Verify("matching", AnyBuffer(&matching_buffer), like_reference));

  ASSERT_OK(Verify("static_rank_replaced", AnyBuffer(&matching_buffer),
                   m::Buffer<F32, 1>().WithShapeOf(reference)));

  std::vector<int32_t> s32_storage(6, 0);
  XLA_FFI_Buffer s32_buffer = MakeBuffer(S32, absl::MakeSpan(s32_storage),
                                         absl::MakeSpan(matching_dims));
  ASSERT_OK(Verify("same_shape", AnyBuffer(&s32_buffer),
                   m::Buffer().WithShapeOf(reference)));

  ASSERT_OK(Verify("runtime_dtype_replaced", AnyBuffer(&s32_buffer),
                   m::Buffer().Like(reference).WithDType<S32>()));

  int64_t rank_one_dims[] = {2};
  XLA_FFI_Buffer rank_one_buffer = MakeBuffer(
      F32, absl::MakeSpan(matching_storage), absl::MakeSpan(rank_one_dims));
  ASSERT_OK(Verify(
      "runtime_rank_replaced", AnyBuffer(&matching_buffer),
      m::Buffer().WithShapeOf(AnyBuffer(&rank_one_buffer)).WithRank<2>()));

  EXPECT_THAT(
      Verify("wrong_dtype", AnyBuffer(&s32_buffer), like_reference),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             HasSubstr("expected dtype f32 but got s32")));

  int64_t wrong_rank_dims[] = {6};
  XLA_FFI_Buffer wrong_rank_buffer = MakeBuffer(
      F32, absl::MakeSpan(matching_storage), absl::MakeSpan(wrong_rank_dims));
  ASSERT_OK(Verify("runtime_rank_replaced_by_dims",
                   AnyBuffer(&wrong_rank_buffer),
                   m::Buffer().WithShapeOf(reference).WithDims(6)));

  EXPECT_THAT(
      Verify("wrong_rank", AnyBuffer(&wrong_rank_buffer), like_reference),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             HasSubstr("expected rank 2 but got 1")));

  int64_t wrong_shape_dims[] = {3, 2};
  XLA_FFI_Buffer wrong_shape_buffer = MakeBuffer(
      F32, absl::MakeSpan(matching_storage), absl::MakeSpan(wrong_shape_dims));
  EXPECT_THAT(
      Verify("wrong_shape", AnyBuffer(&wrong_shape_buffer), like_reference),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("expected dimension 0 to be 2 but got 3")));
}

TEST(FfiTest, BufferMatchingCompositionIsOrderIndependent) {
  namespace m = ::xla::ffi::match;

  std::vector<float> storage(7, 0.0f);
  int64_t dims[] = {1, 1, 1, 7};
  XLA_FFI_Buffer buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(dims));

  auto dim_then_rank = m::Buffer<F32, 2>().WithDim<3>(7).WithRank<4>();
  auto rank_then_dim = m::Buffer<F32, 2>().WithRank<4>().WithDim<3>(7);

  ASSERT_OK(Verify("input", AnyBuffer(&buffer), dim_then_rank));
  ASSERT_OK(Verify("input", AnyBuffer(&buffer), rank_then_dim));
}

TEST(FfiTest, BufferMatchingReturnsError) {
  namespace m = ::xla::ffi::match;

  std::vector<float> storage(4, 0.0f);
  int64_t dims[] = {2, 2};
  XLA_FFI_Buffer buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(dims));

  absl::StatusOr<BufferR2<F32>> matched =
      Match("input", AnyBuffer(&buffer),
            m::Buffer().WithDType<F32>().WithRank<2>().WithDim<1>(3));
  EXPECT_THAT(matched.status(),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  AllOf(HasSubstr("Buffer 'input' failed to match"),
                        HasSubstr("expected dimension 1 to be 3 but got 2"))));

  XLA_FFI_Buffer s32_buffer =
      MakeBuffer(S32, absl::MakeSpan(storage), absl::MakeSpan(dims));
  absl::StatusOr<BufferR2<F32>> wrong_dtype =
      Match("input", AnyBuffer(&s32_buffer),
            m::Buffer().WithDType<F32>().WithRank<2>());
  EXPECT_THAT(
      wrong_dtype.status(),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             HasSubstr("expected dtype f32 but got s32")));
}

TEST(FfiTest, BufferMatchingRejectsInvalidDimensions) {
  namespace m = ::xla::ffi::match;

  std::vector<float> storage(4, 0.0f);
  int64_t rank2_dims[] = {2, 2};
  XLA_FFI_Buffer rank2_buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(rank2_dims));

  auto pattern = m::Buffer<F32, 2>().WithDims(m::Dim(), m::Dim(), m::Dim());

  absl::StatusOr<BufferR3<F32>> rank2 =
      Match("input", AnyBuffer(&rank2_buffer), pattern);
  EXPECT_THAT(rank2.status(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     HasSubstr("expected rank 3 but got 2")));

  EXPECT_THAT(Verify("input", AnyBuffer(&rank2_buffer),
                     m::Buffer<F32, 2>().WithDim<3>(m::Dim())),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  HasSubstr("expected dimension 3 but buffer rank is 2")));

  EXPECT_THAT(Verify("input", AnyBuffer(&rank2_buffer),
                     m::Buffer<F32>().WithDim<1>(3).WithDim<0>(2)),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  HasSubstr("expected dimension 1 to be 3 but got 2")));
}

TEST(FfiTest, ComplexBufferArgument) {
  std::vector<std::complex<float>> storage(4, 0.0f);
  se::DeviceAddressBase memory(storage.data(),
                               storage.size() * sizeof(std::complex<float>));

  CallFrameBuilder builder(/*num_args=*/1, /*num_rets=*/0);
  builder.AddBufferArg(memory, PrimitiveType::C64, /*dims=*/{2, 2});
  auto call_frame = builder.Build();

  auto fn = [&](BufferR2<PrimitiveType::C64> buffer) {
    EXPECT_EQ(buffer.untyped_data(), storage.data());
    EXPECT_EQ(buffer.dimensions().size(), 2);
    return absl::OkStatus();
  };

  auto handler = Ffi::Bind().Arg<BufferR2<PrimitiveType::C64>>().To(fn);
  auto status = Invoke(Api(), *handler, call_frame);
  TF_ASSERT_OK(status);
}

TEST(FfiTest, TokenArgument) {
  CallFrameBuilder builder(/*num_args=*/1, /*num_rets=*/0);
  builder.AddBufferArg(se::DeviceAddressBase(), PrimitiveType::TOKEN,
                       /*dims=*/{});
  auto call_frame = builder.Build();

  auto fn = [&](Token tok) {
    EXPECT_EQ(tok.untyped_data(), nullptr);
    EXPECT_EQ(tok.dimensions().size(), 0);
    return absl::OkStatus();
  };

  auto handler = Ffi::Bind().Arg<Token>().To(fn);
  auto status = Invoke(Api(), *handler, call_frame);
  TF_ASSERT_OK(status);
}

TEST(FfiTest, WrongRankBufferArgument) {
  std::vector<int32_t> storage(4, 0.0);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(int32_t));

  CallFrameBuilder builder(/*num_args=*/1, /*num_rets=*/0);
  builder.AddBufferArg(memory, PrimitiveType::F32, /*dims=*/{2, 2});
  auto call_frame = builder.Build();

  auto handler = Ffi::Bind().Arg<BufferR1<PrimitiveType::F32>>().To(
      [](auto) { return absl::OkStatus(); });
  auto status = Invoke(Api(), *handler, call_frame);

  EXPECT_THAT(status,
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  HasSubstr("Wrong buffer rank: expected 1 but got 2")));
}

TEST(FfiTest, WrongTypeBufferArgument) {
  std::vector<int32_t> storage(4, 0.0);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(int32_t));

  CallFrameBuilder builder(/*num_args=*/1, /*num_rets=*/0);
  builder.AddBufferArg(memory, PrimitiveType::S32, /*dims=*/{2, 2});
  auto call_frame = builder.Build();

  auto handler = Ffi::Bind().Arg<BufferR2<PrimitiveType::F32>>().To(
      [](auto) { return absl::OkStatus(); });
  auto status = Invoke(Api(), *handler, call_frame);

  EXPECT_THAT(status,
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  HasSubstr("Wrong buffer dtype: expected f32 but got s32")));
}

TEST(FfiTest, VariantBufferArgument) {
  using TokenBuffer =
      std::variant<BufferR2<PrimitiveType::F32>, BufferR2<PrimitiveType::BF16>>;

  std::vector<float> storage(4, 0.0f);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(float));

  CallFrameBuilder f32_builder(/*num_args=*/1, /*num_rets=*/0);
  f32_builder.AddBufferArg(memory, PrimitiveType::F32, /*dims=*/{2, 2});
  auto f32_call_frame = f32_builder.Build();

  CallFrameBuilder bf16_builder(/*num_args=*/1, /*num_rets=*/0);
  bf16_builder.AddBufferArg(memory, PrimitiveType::BF16, /*dims=*/{2, 4});
  auto bf16_call_frame = bf16_builder.Build();

  size_t index = std::variant_npos;
  auto fn = [&](TokenBuffer buffer) {
    index = buffer.index();
    std::visit([&](auto b) { EXPECT_EQ(b.untyped_data(), storage.data()); },
               buffer);
    return absl::OkStatus();
  };

  {  // Test explicit binding signature declaration.
    auto handler = Ffi::Bind().Arg<TokenBuffer>().To(fn);

    ASSERT_OK(Invoke(Api(), *handler, f32_call_frame));
    EXPECT_EQ(index, 0);

    ASSERT_OK(Invoke(Api(), *handler, bf16_call_frame));
    EXPECT_EQ(index, 1);
  }

  {  // Test inferring binding signature from a handler type.
    auto handler = Ffi::BindTo(fn);

    ASSERT_OK(Invoke(Api(), *handler, f32_call_frame));
    EXPECT_EQ(index, 0);

    ASSERT_OK(Invoke(Api(), *handler, bf16_call_frame));
    EXPECT_EQ(index, 1);
  }
}

TEST(FfiTest, VariantBufferArgumentFallback) {
  using TokenBuffer = std::variant<BufferR2<PrimitiveType::F32>,
                                   BufferR2<PrimitiveType::BF16>, AnyBuffer>;

  std::vector<float> storage(4, 0.0f);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(float));

  CallFrameBuilder f32_builder(/*num_args=*/1, /*num_rets=*/0);
  f32_builder.AddBufferArg(memory, PrimitiveType::F32, /*dims=*/{2, 2});
  auto f32_call_frame = f32_builder.Build();

  // Buffers that do not match typed alternatives fall back to `AnyBuffer`.
  CallFrameBuilder s32_builder(/*num_args=*/1, /*num_rets=*/0);
  s32_builder.AddBufferArg(memory, PrimitiveType::S32, /*dims=*/{2, 2});
  auto s32_call_frame = s32_builder.Build();

  CallFrameBuilder f32_r1_builder(/*num_args=*/1, /*num_rets=*/0);
  f32_r1_builder.AddBufferArg(memory, PrimitiveType::F32, /*dims=*/{4});
  auto f32_r1_call_frame = f32_r1_builder.Build();

  size_t index = std::variant_npos;
  auto handler = Ffi::Bind().Arg<TokenBuffer>().To([&](TokenBuffer buffer) {
    index = buffer.index();
    return absl::OkStatus();
  });

  ASSERT_OK(Invoke(Api(), *handler, f32_call_frame));
  EXPECT_EQ(index, 0);

  ASSERT_OK(Invoke(Api(), *handler, s32_call_frame));
  EXPECT_EQ(index, 2);

  ASSERT_OK(Invoke(Api(), *handler, f32_r1_call_frame));
  EXPECT_EQ(index, 2);
}

TEST(FfiTest, WrongVariantBufferArgument) {
  using TokenBuffer =
      std::variant<BufferR2<PrimitiveType::F32>, BufferR2<PrimitiveType::BF16>>;

  std::vector<float> storage(4, 0.0f);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(float));

  CallFrameBuilder s32_builder(/*num_args=*/1, /*num_rets=*/0);
  s32_builder.AddBufferArg(memory, PrimitiveType::S32, /*dims=*/{2, 2});
  auto s32_call_frame = s32_builder.Build();

  CallFrameBuilder f32_r1_builder(/*num_args=*/1, /*num_rets=*/0);
  f32_r1_builder.AddBufferArg(memory, PrimitiveType::F32, /*dims=*/{4});
  auto f32_r1_call_frame = f32_r1_builder.Build();

  auto handler =
      Ffi::Bind().Arg<TokenBuffer>().To([](auto) { return absl::OkStatus(); });

  auto no_match = absl_testing::StatusIs(
      absl::StatusCode::kInvalidArgument,
      HasSubstr(
          "Wrong argument type: it doesn't match any of the variant types"));
  EXPECT_THAT(Invoke(Api(), *handler, s32_call_frame), no_match);
  EXPECT_THAT(Invoke(Api(), *handler, f32_r1_call_frame), no_match);
}

TEST(FfiTest, VariantBufferResult) {
  using OutputBuffer =
      std::variant<BufferR2<PrimitiveType::F32>, BufferR2<PrimitiveType::BF16>>;

  std::vector<float> storage(4, 0.0f);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(float));

  CallFrameBuilder bf16_builder(/*num_args=*/0, /*num_rets=*/1);
  bf16_builder.AddBufferRet(memory, PrimitiveType::BF16, /*dims=*/{2, 4});
  auto bf16_call_frame = bf16_builder.Build();

  CallFrameBuilder s32_builder(/*num_args=*/0, /*num_rets=*/1);
  s32_builder.AddBufferRet(memory, PrimitiveType::S32, /*dims=*/{2, 2});
  auto s32_call_frame = s32_builder.Build();

  size_t index = std::variant_npos;
  auto fn = [&](Result<OutputBuffer> buffer) {
    index = buffer->index();
    std::visit([&](auto b) { EXPECT_EQ(b.untyped_data(), storage.data()); },
               *buffer);
    return absl::OkStatus();
  };

  {  // Test explicit binding signature declaration.
    auto handler = Ffi::Bind().Ret<OutputBuffer>().To(fn);

    ASSERT_OK(Invoke(Api(), *handler, bf16_call_frame));
    EXPECT_EQ(index, 1);

    EXPECT_THAT(Invoke(Api(), *handler, s32_call_frame),
                absl_testing::StatusIs(
                    absl::StatusCode::kInvalidArgument,
                    HasSubstr("Wrong result type: it doesn't match any of the "
                              "variant types")));
  }

  {  // Test inferring binding signature from a handler type.
    auto handler = Ffi::BindTo(fn);

    ASSERT_OK(Invoke(Api(), *handler, bf16_call_frame));
    EXPECT_EQ(index, 1);
  }
}

TEST(FfiTest, RemainingArgs) {
  std::vector<float> storage(4, 0.0f);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(float));

  CallFrameBuilder builder(/*num_args=*/1, /*num_rets=*/0);
  builder.AddBufferArg(memory, PrimitiveType::F32, /*dims=*/{2, 2});
  auto call_frame = builder.Build();

  auto fn = [&](RemainingArgs args) {
    EXPECT_EQ(args.size(), 1);

    absl::StatusOr<AnyBuffer> arg0 = args.get<AnyBuffer>(0);
    absl::StatusOr<AnyBuffer> arg1 = args.get<AnyBuffer>(1);

    EXPECT_TRUE(arg0.ok());
    EXPECT_THAT(arg1.status(),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                       HasSubstr("Index out of range")));

    return absl::OkStatus();
  };

  auto handler = Ffi::Bind().RemainingArgs().To(fn);
  auto status = Invoke(Api(), *handler, call_frame);

  TF_ASSERT_OK(status);
}

TEST(FfiTest, RemainingRets) {
  std::vector<float> storage(4, 0.0f);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(float));

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/2);
  builder.AddBufferRet(memory, PrimitiveType::F32, /*dims=*/{2, 2});
  builder.AddBufferRet(memory, PrimitiveType::F32, /*dims=*/{2, 2});
  auto call_frame = builder.Build();

  auto fn = [&](Result<AnyBuffer> ret, RemainingRets rets) {
    EXPECT_EQ(rets.size(), 1);

    absl::StatusOr<Result<AnyBuffer>> ret0 = rets.get<AnyBuffer>(0);
    absl::StatusOr<Result<AnyBuffer>> ret1 = rets.get<AnyBuffer>(1);

    EXPECT_TRUE(ret0.ok());
    EXPECT_THAT(ret1.status(),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                       HasSubstr("Index out of range")));

    return absl::OkStatus();
  };

  auto handler = Ffi::Bind().Ret<AnyBuffer>().RemainingRets().To(fn);
  auto status = Invoke(Api(), *handler, call_frame);

  TF_ASSERT_OK(status);
}

TEST(FfiTest, OptionalArgs) {
  std::vector<float> storage(4, 0.0f);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(float));

  CallFrameBuilder builder(/*num_args=*/1, /*num_rets=*/0);
  builder.AddBufferArg(memory, PrimitiveType::F32, /*dims=*/{2, 2});
  auto call_frame = builder.Build();

  {  // Single optional argument.
    auto fn = [&](std::optional<AnyBuffer> arg0) {
      EXPECT_TRUE(arg0.has_value());
      return absl::OkStatus();
    };

    auto handler = Ffi::Bind().OptionalArg<AnyBuffer>().To(fn);
    auto status = Invoke(Api(), *handler, call_frame);

    TF_ASSERT_OK(status);
  }

  {  // Two optional arguments.
    auto fn = [&](std::optional<AnyBuffer> arg0,
                  std::optional<AnyBuffer> arg1) {
      EXPECT_TRUE(arg0.has_value());
      EXPECT_FALSE(arg1.has_value());
      return absl::OkStatus();
    };

    auto handler =
        Ffi::Bind().OptionalArg<AnyBuffer>().OptionalArg<AnyBuffer>().To(fn);
    auto status = Invoke(Api(), *handler, call_frame);

    TF_ASSERT_OK(status);
  }

  {  // Optional argument after a regular one.
    auto fn = [&](AnyBuffer arg0, std::optional<AnyBuffer> arg1) {
      EXPECT_FALSE(arg1.has_value());
      return absl::OkStatus();
    };

    auto handler = Ffi::Bind().Arg<AnyBuffer>().OptionalArg<AnyBuffer>().To(fn);
    auto status = Invoke(Api(), *handler, call_frame);

    TF_ASSERT_OK(status);
  }

  {  // Remaining arguments after optional one.
    auto fn = [&](std::optional<AnyBuffer> arg0, RemainingArgs args) {
      EXPECT_TRUE(arg0.has_value());
      EXPECT_EQ(args.size(), 0);
      return absl::OkStatus();
    };

    auto handler = Ffi::Bind().OptionalArg<AnyBuffer>().RemainingArgs().To(fn);
    auto status = Invoke(Api(), *handler, call_frame);

    TF_ASSERT_OK(status);
  }
}

TEST(FfiTest, OptionalRets) {
  std::vector<float> storage(4, 0.0f);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(float));

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/1);
  builder.AddBufferRet(memory, PrimitiveType::F32, /*dims=*/{2, 2});
  auto call_frame = builder.Build();

  {  // Single optional result.
    auto fn = [&](std::optional<Result<AnyBuffer>> ret0) {
      EXPECT_TRUE(ret0.has_value());
      return absl::OkStatus();
    };

    auto handler = Ffi::Bind().OptionalRet<AnyBuffer>().To(fn);
    auto status = Invoke(Api(), *handler, call_frame);

    TF_ASSERT_OK(status);
  }

  {  // Two optional results.
    auto fn = [&](std::optional<Result<AnyBuffer>> ret0,
                  std::optional<Result<AnyBuffer>> ret1) {
      EXPECT_TRUE(ret0.has_value());
      EXPECT_FALSE(ret1.has_value());
      return absl::OkStatus();
    };

    auto handler =
        Ffi::Bind().OptionalRet<AnyBuffer>().OptionalRet<AnyBuffer>().To(fn);
    auto status = Invoke(Api(), *handler, call_frame);

    TF_ASSERT_OK(status);
  }

  {  // Optional result after a regular one.
    auto fn = [&](Result<AnyBuffer> ret0,
                  std::optional<Result<AnyBuffer>> ret1) {
      EXPECT_FALSE(ret1.has_value());
      return absl::OkStatus();
    };

    auto handler = Ffi::Bind().Ret<AnyBuffer>().OptionalRet<AnyBuffer>().To(fn);
    auto status = Invoke(Api(), *handler, call_frame);

    TF_ASSERT_OK(status);
  }

  {  // Remaining results after optional one.
    auto fn = [&](std::optional<Result<AnyBuffer>> ret0, RemainingRets rets) {
      EXPECT_TRUE(ret0.has_value());
      EXPECT_EQ(rets.size(), 0);
      return absl::OkStatus();
    };

    auto handler = Ffi::Bind().OptionalRet<AnyBuffer>().RemainingRets().To(fn);
    auto status = Invoke(Api(), *handler, call_frame);

    TF_ASSERT_OK(status);
  }
}

TEST(FfiTest, RunOptionsCtx) {
  auto call_frame = CallFrameBuilder(/*num_args=*/0, /*num_rets=*/0).Build();
  auto* expected = reinterpret_cast<se::Stream*>(0x01234567);

  auto fn = [&](const se::Stream* run_options) {
    EXPECT_EQ(run_options, expected);
    return absl::OkStatus();
  };

  InvokeContext context;
  context.backend_context = InvokeContext::GpuContext{expected};

  auto handler = Ffi::Bind().Ctx<Stream>().To(fn);
  auto status = Invoke(Api(), *handler, call_frame, context);

  TF_ASSERT_OK(status);
}

struct StrUserData {
  explicit StrUserData(std::string str) : str(std::move(str)) {}
  std::string str;
};

TEST(FfiTest, UserData) {
  ExecutionContext execution_context;
  TF_ASSERT_OK(execution_context.Emplace<StrUserData>("foo"));

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  auto call_frame = builder.Build();

  auto fn = [&](StrUserData* data) {
    EXPECT_EQ(data->str, "foo");
    return absl::OkStatus();
  };

  InvokeContext context;
  context.execution_context = &execution_context;

  auto handler = Ffi::Bind().Ctx<UserData<StrUserData>>().To(fn);
  auto status = Invoke(Api(), *handler, call_frame, context);

  TF_ASSERT_OK(status);
}

struct StrState {
  explicit StrState(std::string str) : str(std::move(str)) {}
  std::string str;
};

TEST(FfiTest, StatefulHandler) {
  std::array<ExecutionState, 3> state;

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  auto call_frame = builder.Build();

  InvokeContext context;
  context.state_context = {&state[0], &state[1], &state[2]};

  auto instantiate = Ffi::BindInstantiate().To(
      []() -> absl::StatusOr<std::unique_ptr<StrState>> {
        return std::make_unique<StrState>("instantiate");
      });

  auto prepare =
      Ffi::BindPrepare().To([]() -> absl::StatusOr<std::unique_ptr<StrState>> {
        return std::make_unique<StrState>("prepare");
      });

  auto initialize = Ffi::BindInitialize().To(
      []() -> absl::StatusOr<std::unique_ptr<StrState>> {
        return std::make_unique<StrState>("initialize");
      });

  // FFI execute handler that uses state created by all the handlers.
  auto execute = Ffi::BindExecute()
                     .Ctx<State<StrState>>()
                     .Ctx<Prepared<StrState>>()
                     .Ctx<Initialized<StrState>>()
                     .To([](StrState* s0, StrState* s1, StrState* s2) {
                       EXPECT_EQ(s0->str, "instantiate");
                       EXPECT_EQ(s1->str, "prepare");
                       EXPECT_EQ(s2->str, "initialize");
                       return absl::OkStatus();
                     });

  // Create `State` and store it in the execution state.
  TF_ASSERT_OK(Invoke(Api(), *instantiate, call_frame, context,
                      ExecutionStage::kInstantiate));
  TF_ASSERT_OK(
      Invoke(Api(), *prepare, call_frame, context, ExecutionStage::kPrepare));
  TF_ASSERT_OK(Invoke(Api(), *initialize, call_frame, context,
                      ExecutionStage::kInitialize));

  // Check that state was created and forwarded to the execute handler.
  TF_ASSERT_OK(Invoke(Api(), *execute, call_frame, context));
}

TEST(FfiTest, UpdateBufferArgumentsAndResults) {
  std::vector<float> storage0(4, 0.0f);
  std::vector<float> storage1(4, 0.0f);

  se::DeviceAddressBase memory0(storage0.data(), 4 * sizeof(float));
  se::DeviceAddressBase memory1(storage1.data(), 4 * sizeof(float));

  std::vector<int64_t> dims = {2, 2};

  auto bind = Ffi::Bind()
                  .Arg<BufferR2<PrimitiveType::F32>>()
                  .Ret<BufferR2<PrimitiveType::F32>>()
                  .Attr<int32_t>("n");

  // `fn0` expects argument to be `memory0` and result to be `memory1`.
  auto fn0 = [&](BufferR2<PrimitiveType::F32> arg,
                 Result<BufferR2<PrimitiveType::F32>> ret, int32_t n) {
    EXPECT_EQ(arg.untyped_data(), storage0.data());
    EXPECT_EQ(ret->untyped_data(), storage1.data());
    EXPECT_EQ(arg.dimensions(), dims);
    EXPECT_EQ(ret->dimensions(), dims);
    EXPECT_EQ(n, 42);
    return absl::OkStatus();
  };

  // `fn1` expects argument to be `memory1` and result to be `memory0`.
  auto fn1 = [&](BufferR2<PrimitiveType::F32> arg,
                 Result<BufferR2<PrimitiveType::F32>> ret, int32_t n) {
    EXPECT_EQ(arg.untyped_data(), storage1.data());
    EXPECT_EQ(ret->untyped_data(), storage0.data());
    EXPECT_EQ(arg.dimensions(), dims);
    EXPECT_EQ(ret->dimensions(), dims);
    EXPECT_EQ(n, 42);
    return absl::OkStatus();
  };

  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("n", 42);

  CallFrameBuilder builder(/*num_args=*/1, /*num_rets=*/1);
  builder.AddBufferArg(memory0, PrimitiveType::F32, dims);
  builder.AddBufferRet(memory1, PrimitiveType::F32, dims);
  builder.AddAttributes(attrs.Build());

  // Keep call frame wrapped in optional to be able to destroy it and test that
  // updated call frame does not reference any destroyed memory.
  std::optional<CallFrame> call_frame(builder.Build());

  {  // Call `fn0` with an original call frame.
    auto handler = bind.To(fn0);
    auto status = Invoke(Api(), *handler, *call_frame);
    TF_ASSERT_OK(status);
  }

  {  // Call `fn1` with swapped buffers for argument and result.
    auto handler = bind.To(fn1);
    TF_ASSERT_OK_AND_ASSIGN(
        CallFrame updated_call_frame,
        std::move(call_frame)->CopyWithBuffers({memory1}, {memory0}));
    auto status = Invoke(Api(), *handler, updated_call_frame);
    TF_ASSERT_OK(status);
  }
}

TEST(FfiTest, DuplicateHandlerTraits) {
  static constexpr auto* noop = +[] { return absl::OkStatus(); };
  XLA_FFI_DEFINE_HANDLER(NoOp1, noop, Ffi::Bind());
  XLA_FFI_DEFINE_HANDLER(NoOp2, noop, Ffi::Bind(),
                         {Traits::kCmdBufferCompatible});
  XLA_FFI_REGISTER_HANDLER(GetXlaFfiApi(), "duplicate-traits", "Host", NoOp1);
  auto status = TakeError(Ffi::RegisterStaticHandler(
      GetXlaFfiApi(), "duplicate-traits", "Host", NoOp2));
  EXPECT_TRUE(
      absl::StrContains(status.message(), "Duplicate FFI handler registration"))
      << "status.message():\n"
      << status.message() << "\n";
}

TEST(FfiTest, RegisterRecordHandlerImpliesCmdBufferCompatible) {
  static constexpr auto* noop = +[] { return absl::OkStatus(); };
  XLA_FFI_DEFINE_HANDLER(ExecuteNoOp, noop, Ffi::BindExecute());
  XLA_FFI_DEFINE_HANDLER(RecordNoOp, noop, Ffi::BindRecord());

  XLA_FFI_REGISTER_HANDLER(GetXlaFfiApi(), "record-implies-cmd-buffer", "Host",
                           XLA_FFI_Handler_Bundle{nullptr, nullptr, nullptr,
                                                  ExecuteNoOp, RecordNoOp});

  ASSERT_OK_AND_ASSIGN(auto registration,
                       FindHandler("record-implies-cmd-buffer", "Host"));
  EXPECT_EQ(registration.bundle.execute, ExecuteNoOp);
  EXPECT_EQ(registration.bundle.record, RecordNoOp);
  EXPECT_TRUE(IsCommandBufferCompatible(registration.metadata));
}

class FfiStageRegistrationTest
    : public ::testing::TestWithParam<ExecutionStage> {
 protected:
  static constexpr auto* kNoOp1 = +[] { return absl::OkStatus(); };
  static constexpr auto* kNoOp2 = +[] { return absl::OkStatus(); };

  static XLA_FFI_Handler_Bundle MakeBundle(ExecutionStage stage,
                                           XLA_FFI_Handler* handler,
                                           XLA_FFI_Handler* default_execute) {
    return stage == ExecutionStage::kExecute
               ? XLA_FFI_Handler_Bundle{nullptr, nullptr, nullptr, handler,
                                        nullptr}
               : XLA_FFI_Handler_Bundle{nullptr, nullptr, nullptr,
                                        default_execute, handler};
  }
};

TEST_P(FfiStageRegistrationTest, DuplicateAddressAndEquality) {
  ExecutionStage stage = GetParam();
  XLA_FFI_DEFINE_HANDLER(DefaultExecute, kNoOp1, Ffi::BindExecute());
  XLA_FFI_DEFINE_HANDLER(Handler1, kNoOp1, Ffi::Bind());
  XLA_FFI_DEFINE_HANDLER(Handler2, kNoOp2, Ffi::Bind());

  std::string name = absl::StrCat("dup-addr-", static_cast<int>(stage));
  XLA_FFI_Handler_Bundle b1 = MakeBundle(stage, Handler1, DefaultExecute);
  XLA_FFI_Handler_Bundle b2 = MakeBundle(stage, Handler2, DefaultExecute);

  ASSERT_OK(
      TakeError(Ffi::RegisterStaticHandler(GetXlaFfiApi(), name, "Host", b1)));
  EXPECT_OK(
      TakeError(Ffi::RegisterStaticHandler(GetXlaFfiApi(), name, "Host", b1)));
  EXPECT_THAT(
      TakeError(Ffi::RegisterStaticHandler(GetXlaFfiApi(), name, "Host", b2)),
      ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                               HasSubstr("with different bundle addresses")));
}

TEST_P(FfiStageRegistrationTest, IncompatibleApiVersion) {
  ExecutionStage stage = GetParam();
  XLA_FFI_DEFINE_HANDLER(DefaultExecute, kNoOp1, Ffi::BindExecute());

  static constexpr XLA_FFI_Handler* kBadVersion =
      +[](XLA_FFI_CallFrame* call_frame) -> XLA_FFI_Error* {
    auto* ext = reinterpret_cast<XLA_FFI_Metadata_Extension*>(
        call_frame->extension_start);
    ext->metadata->api_version = XLA_FFI_Api_Version{
        XLA_FFI_Api_Version_STRUCT_SIZE, nullptr, /*major=*/99, /*minor=*/0};
    return nullptr;
  };

  std::string name = absl::StrCat("bad-ver-", static_cast<int>(stage));
  XLA_FFI_Handler_Bundle bundle =
      MakeBundle(stage, kBadVersion, DefaultExecute);

  EXPECT_THAT(TakeError(Ffi::RegisterStaticHandler(GetXlaFfiApi(), name, "Host",
                                                   bundle)),
              ::absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  HasSubstr("handler's API version (99.0) is incompatible")));
}

INSTANTIATE_TEST_SUITE_P(Stages, FfiStageRegistrationTest,
                         ::testing::Values(ExecutionStage::kExecute,
                                           ExecutionStage::kRecord));

TEST(FfiTest, AsyncHandler) {
  tsl::thread::ThreadPool pool(tsl::Env::Default(), "ffi-test", 2);
  Eigen::ThreadPoolDevice device(pool.AsEigenThreadPool(), pool.NumThreads());

  int32_t value = 0;

  // Handler completes execution asynchronously on a given thread pool.
  auto fn = [&](const Eigen::ThreadPoolDevice* device) {
    auto async_value = tsl::MakeConstructedAsyncValueRef<tsl::Chain>();

    device->enqueueNoNotification([&value, async_value]() {
      value = 42;
      async_value.SetStateConcrete();
    });

    return async_value;
  };

  auto handler = Ffi::Bind().Ctx<IntraOpThreadPool>().To(fn);
  CallFrame call_frame =
      CallFrameBuilder(/*num_args=*/0, /*num_rets=*/0).Build();

  InvokeContext context;
  context.backend_context = InvokeContext::CpuContext{&device};

  {  // Synchronous call.
    absl::Status status = Invoke(Api(), *handler, call_frame, context);
    TF_ASSERT_OK(status);
    EXPECT_EQ(value, 42);
  }

  value = 0;  // reset value between calls

  {  // Asynchronous call.
    tsl::AsyncValueRef<tsl::Chain> async_value =
        InvokeAsync(Api(), *handler, call_frame, context);
    tsl::BlockUntilReady(async_value);
    ASSERT_TRUE(async_value.IsConcrete());
    EXPECT_EQ(value, 42);
  }
}

TEST(FfiTest, Metadata) {
  static constexpr auto* instantiate =
      +[]() -> absl::StatusOr<std::unique_ptr<StrState>> {
    return std::make_unique<StrState>("");
  };
  XLA_FFI_DEFINE_HANDLER(handler, instantiate, Ffi::BindInstantiate());

  absl::StatusOr<XLA_FFI_Metadata> maybe_metadata =
      GetMetadata(GetXlaFfiApi(), handler);
  EXPECT_TRUE(maybe_metadata.ok());

  XLA_FFI_Metadata metadata = maybe_metadata.value();
  EXPECT_EQ(metadata.traits, 0);
  EXPECT_EQ(metadata.api_version.major_version, XLA_FFI_API_MAJOR);
  EXPECT_EQ(metadata.api_version.minor_version, XLA_FFI_API_MINOR);

  TF_ASSERT_OK_AND_ASSIGN(TypeRegistry::TypeId type_id,
                          TypeRegistry::GetOrAssignTypeId<StrState>(
                              internal::StaticTypeRegistrationMap()));
  EXPECT_EQ(metadata.state_type_id.type_id, type_id);
}

TEST(FfiTest, MetadataTraits) {
  static constexpr auto* noop = +[] { return absl::OkStatus(); };
  XLA_FFI_DEFINE_HANDLER(handler, noop, Ffi::Bind(),
                         {Traits::kCmdBufferCompatible});

  absl::StatusOr<XLA_FFI_Metadata> maybe_metadata =
      GetMetadata(GetXlaFfiApi(), handler);
  EXPECT_TRUE(maybe_metadata.ok());

  XLA_FFI_Metadata metadata = maybe_metadata.value();
  EXPECT_EQ(metadata.traits, XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE);
  EXPECT_EQ(metadata.api_version.major_version, XLA_FFI_API_MAJOR);
  EXPECT_EQ(metadata.api_version.minor_version, XLA_FFI_API_MINOR);
  EXPECT_EQ(metadata.state_type_id.type_id, XLA_FFI_UNKNOWN_TYPE_ID.type_id);
}

// Use opaque struct to define a platform stream type just like platform
// stream for GPU backend (e.g. `CUstream_st`  and `cudaStream_t`).
struct TestStreamSt;
using TestStream = TestStreamSt*;

template <>
struct CtxBinding<TestStream> {
  using Ctx = PlatformStream<TestStream>;
};

TEST(FfiTest, PlatformStream) {
  // We only check that it compiles.
  (void)Ffi::BindTo(+[](TestStream stream) { return absl::OkStatus(); });
}

//===----------------------------------------------------------------------===//
// Performance benchmarks are below.
//===----------------------------------------------------------------------===//

static CallFrameBuilder WithBufferArgs(size_t num_args, size_t rank = 4) {
  se::DeviceAddressBase memory;
  std::vector<int64_t> dims(4, 1);

  CallFrameBuilder builder(/*num_args=*/num_args, /*num_rets=*/0);
  for (size_t i = 0; i < num_args; ++i) {
    builder.AddBufferArg(memory, PrimitiveType::F32, dims);
  }
  return builder;
}

//===----------------------------------------------------------------------===//
// BM_AnyBufferArgX1
//===----------------------------------------------------------------------===//

void BM_AnyBufferArgX1(benchmark::State& state) {
  auto call_frame = WithBufferArgs(1).Build();

  auto handler = Ffi::Bind().Arg<AnyBuffer>().To([](auto buffer) {
    benchmark::DoNotOptimize(buffer);
    return absl::OkStatus();
  });

  for (auto _ : state) {
    CHECK_OK(Invoke(Api(), *handler, call_frame));
  }
}

BENCHMARK(BM_AnyBufferArgX1);

//===----------------------------------------------------------------------===//
// BM_AnyBufferArgX4
//===----------------------------------------------------------------------===//

void BM_AnyBufferArgX4(benchmark::State& state) {
  auto call_frame = WithBufferArgs(4).Build();

  auto handler = Ffi::Bind()
                     .Arg<AnyBuffer>()
                     .Arg<AnyBuffer>()
                     .Arg<AnyBuffer>()
                     .Arg<AnyBuffer>()
                     .To([](auto b0, auto b1, auto b2, auto b3) {
                       benchmark::DoNotOptimize(b0);
                       benchmark::DoNotOptimize(b1);
                       benchmark::DoNotOptimize(b2);
                       benchmark::DoNotOptimize(b3);
                       return absl::OkStatus();
                     });

  for (auto _ : state) {
    CHECK_OK(Invoke(Api(), *handler, call_frame));
  }
}

BENCHMARK(BM_AnyBufferArgX4);

//===----------------------------------------------------------------------===//
// BM_AnyBufferArgX8
//===----------------------------------------------------------------------===//

void BM_AnyBufferArgX8(benchmark::State& state) {
  auto call_frame = WithBufferArgs(8).Build();

  auto handler = Ffi::Bind()
                     .Arg<AnyBuffer>()
                     .Arg<AnyBuffer>()
                     .Arg<AnyBuffer>()
                     .Arg<AnyBuffer>()
                     .Arg<AnyBuffer>()
                     .Arg<AnyBuffer>()
                     .Arg<AnyBuffer>()
                     .Arg<AnyBuffer>()
                     .To([](auto b0, auto b1, auto b2, auto b3, auto b4,
                            auto b5, auto b6, auto b7) {
                       benchmark::DoNotOptimize(b0);
                       benchmark::DoNotOptimize(b1);
                       benchmark::DoNotOptimize(b2);
                       benchmark::DoNotOptimize(b3);
                       benchmark::DoNotOptimize(b4);
                       benchmark::DoNotOptimize(b5);
                       benchmark::DoNotOptimize(b6);
                       benchmark::DoNotOptimize(b7);
                       return absl::OkStatus();
                     });

  for (auto _ : state) {
    CHECK_OK(Invoke(Api(), *handler, call_frame));
  }
}

BENCHMARK(BM_AnyBufferArgX8);

//===----------------------------------------------------------------------===//
// BM_AsyncAnyBufferArgX1
//===----------------------------------------------------------------------===//

void BM_AsyncAnyBufferArgX1(benchmark::State& state) {
  auto call_frame = WithBufferArgs(1).Build();

  static tsl::AsyncValueOwningRef<tsl::Chain>* done = [] {
    auto* storage = new tsl::internal::AsyncValueStorage<tsl::Chain>();
    return new tsl::AsyncValueOwningRef<tsl::Chain>(
        tsl::MakeAvailableAsyncValueRef<tsl::Chain>(*storage));
  }();

  auto handler = Ffi::Bind().Arg<AnyBuffer>().To([&](auto buffer) {
    benchmark::DoNotOptimize(buffer);
    return done->AsRef();
  });

  for (auto _ : state) {
    CHECK_OK(Invoke(Api(), *handler, call_frame));
  }
}

BENCHMARK(BM_AsyncAnyBufferArgX1);

//===----------------------------------------------------------------------===//
// BM_BufferArgX1
//===----------------------------------------------------------------------===//

void BM_BufferArgX1(benchmark::State& state) {
  auto call_frame = WithBufferArgs(1).Build();

  auto handler = Ffi::Bind().Arg<BufferR4<F32>>().To([](auto buffer) {
    benchmark::DoNotOptimize(buffer);
    return absl::OkStatus();
  });

  for (auto _ : state) {
    CHECK_OK(Invoke(Api(), *handler, call_frame));
  }
}

BENCHMARK(BM_BufferArgX1);

//===----------------------------------------------------------------------===//
// BM_BufferArgX4
//===----------------------------------------------------------------------===//

void BM_BufferArgX4(benchmark::State& state) {
  auto call_frame = WithBufferArgs(4).Build();

  auto handler = Ffi::Bind()
                     .Arg<BufferR4<F32>>()
                     .Arg<BufferR4<F32>>()
                     .Arg<BufferR4<F32>>()
                     .Arg<BufferR4<F32>>()
                     .To([](auto b0, auto b1, auto b2, auto b3) {
                       benchmark::DoNotOptimize(b0);
                       benchmark::DoNotOptimize(b1);
                       benchmark::DoNotOptimize(b2);
                       benchmark::DoNotOptimize(b3);
                       return absl::OkStatus();
                     });

  for (auto _ : state) {
    CHECK_OK(Invoke(Api(), *handler, call_frame));
  }
}

BENCHMARK(BM_BufferArgX4);

//===----------------------------------------------------------------------===//
// BM_BufferArgX8
//===----------------------------------------------------------------------===//

void BM_BufferArgX8(benchmark::State& state) {
  auto call_frame = WithBufferArgs(8).Build();

  auto handler = Ffi::Bind()
                     .Arg<BufferR4<F32>>()
                     .Arg<BufferR4<F32>>()
                     .Arg<BufferR4<F32>>()
                     .Arg<BufferR4<F32>>()
                     .Arg<BufferR4<F32>>()
                     .Arg<BufferR4<F32>>()
                     .Arg<BufferR4<F32>>()
                     .Arg<BufferR4<F32>>()
                     .To([](auto b0, auto b1, auto b2, auto b3, auto b4,
                            auto b5, auto b6, auto b7) {
                       benchmark::DoNotOptimize(b0);
                       benchmark::DoNotOptimize(b1);
                       benchmark::DoNotOptimize(b2);
                       benchmark::DoNotOptimize(b3);
                       benchmark::DoNotOptimize(b4);
                       benchmark::DoNotOptimize(b5);
                       benchmark::DoNotOptimize(b6);
                       benchmark::DoNotOptimize(b7);
                       return absl::OkStatus();
                     });

  for (auto _ : state) {
    CHECK_OK(Invoke(Api(), *handler, call_frame));
  }
}

BENCHMARK(BM_BufferArgX8);

//===----------------------------------------------------------------------===//
// BM_VariantBufferArgX1
//===----------------------------------------------------------------------===//

void BM_VariantBufferArgX1(benchmark::State& state) {
  auto call_frame = WithBufferArgs(1).Build();

  // F32 buffer matches the last variant type, so all types are checked.
  using Variant =
      std::variant<BufferR4<PrimitiveType::BF16>, BufferR4<PrimitiveType::F32>>;

  auto handler = Ffi::Bind().Arg<Variant>().To([](auto buffer) {
    benchmark::DoNotOptimize(buffer);
    return absl::OkStatus();
  });

  for (auto _ : state) {
    CHECK_OK(Invoke(Api(), *handler, call_frame));
  }
}

BENCHMARK(BM_VariantBufferArgX1);

//===----------------------------------------------------------------------===//
// BM_TupleOfI32Attrs
//===----------------------------------------------------------------------===//

void BM_TupleOfI32Attrs(benchmark::State& state) {
  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("i32_0", 1);
  attrs.Insert("i32_1", 2);
  attrs.Insert("i32_2", 3);
  attrs.Insert("i32_3", 4);

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto handler = Ffi::Bind().Attrs<TupleOfI32>().To([](auto tuple) {
    benchmark::DoNotOptimize(tuple);
    return absl::OkStatus();
  });

  for (auto _ : state) {
    CHECK_OK(Invoke(Api(), *handler, call_frame));
  }
}

BENCHMARK(BM_TupleOfI32Attrs);

//===----------------------------------------------------------------------===//
// BM_MatchPrebuiltAnyBuffer
//===----------------------------------------------------------------------===//

void BM_MatchPrebuiltAnyBuffer(benchmark::State& state) {
  namespace m = ::xla::ffi::match;

  std::vector<float> storage(1, 0.0f);
  int64_t dims[] = {1, 1, 1, 1};
  XLA_FFI_Buffer c_buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(dims));
  AnyBuffer buffer(&c_buffer);
  auto pattern = m::Buffer<F32>().WithDims(1, 1, 1, 1);

  CHECK_OK(Match("buffer", buffer, pattern).status());
  for (auto _ : state) {
    absl::StatusOr<BufferR4<F32>> matched = Match("buffer", buffer, pattern);
    benchmark::DoNotOptimize(matched);
  }
}

BENCHMARK(BM_MatchPrebuiltAnyBuffer);

//===----------------------------------------------------------------------===//
// BM_VerifyLikeAnyBuffer
//===----------------------------------------------------------------------===//

void BM_VerifyLikeAnyBuffer(benchmark::State& state) {
  namespace m = ::xla::ffi::match;

  std::vector<float> storage(1, 0.0f);
  int64_t dims[] = {1, 1, 1, 1};
  XLA_FFI_Buffer c_buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(dims));
  AnyBuffer buffer(&c_buffer);

  CHECK_OK(Verify("buffer", buffer, m::Buffer().Like(buffer)));
  for (auto _ : state) {
    auto pattern = m::Buffer().Like(buffer);
    benchmark::DoNotOptimize(pattern);
    absl::Status status = Verify("buffer", buffer, pattern);
    benchmark::DoNotOptimize(status);
  }
}

BENCHMARK(BM_VerifyLikeAnyBuffer);

//===----------------------------------------------------------------------===//
// BM_MatchAnyBuffer
//===----------------------------------------------------------------------===//

void BM_MatchAnyBuffer(benchmark::State& state) {
  namespace m = ::xla::ffi::match;

  std::vector<float> storage(1, 0.0f);
  int64_t dims[] = {1, 1, 1, 1};
  XLA_FFI_Buffer c_buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(dims));
  AnyBuffer buffer(&c_buffer);

  CHECK_OK(
      Match("buffer", buffer, m::Buffer<F32>().WithDims(1, 1, 1, 1)).status());
  for (auto _ : state) {
    auto pattern = m::Buffer<F32>().WithDims(1, 1, 1, 1);
    benchmark::DoNotOptimize(pattern);
    absl::StatusOr<BufferR4<F32>> matched = Match("buffer", buffer, pattern);
    benchmark::DoNotOptimize(matched);
  }
}

BENCHMARK(BM_MatchAnyBuffer);

}  // namespace xla::ffi
