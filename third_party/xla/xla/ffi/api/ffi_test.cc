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

#include "xla/ffi/api/ffi.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/functional/overload.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/types/span.h"
#include "xla/custom_options.h"
#include "xla/executable_run_options.h"
#include "xla/ffi/api/c_api.h"
#include "xla/ffi/attribute_map.h"
#include "xla/ffi/call_frame.h"
#include "xla/ffi/execution_context.h"
#include "xla/ffi/execution_state.h"
#include "xla/ffi/invoke.h"
#include "xla/ffi/type_registry.h"
#include "xla/primitive_util.h"
#include "xla/runtime/device_id.h"
#include "xla/runtime/logical_device_id.h"
#include "xla/service/device_assignment.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/chain.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/xla_data.pb.h"

#define EIGEN_USE_THREADS
#include "unsupported/Eigen/CXX11/Tensor"

namespace xla::ffi {

using xla::ffi::internal::ArgTag;
using xla::ffi::internal::NumTagged;
using xla::ffi::internal::RetTag;

static const XLA_FFI_Api* Api() { return GetXlaFfiApi(); }

template <typename T>
static XLA_FFI_Buffer MakeBuffer(DataType dtype, absl::Span<T> storage,
                                 absl::Span<int64_t> dims) {
  return {XLA_FFI_Buffer_STRUCT_SIZE,           nullptr,
          static_cast<XLA_FFI_DataType>(dtype), storage.data(),
          static_cast<int64_t>(dims.size()),    dims.data()};
}

// Compile-time test for the template metaprograming for counting tags.
static_assert(NumTagged<ArgTag, RetTag<int32_t>>::value == 0);
static_assert(NumTagged<ArgTag, ArgTag<int32_t>>::value == 1);
static_assert(NumTagged<ArgTag, ArgTag<int32_t>, RetTag<int32_t>>::value == 1);

enum class Int32BasedEnum : int32_t {
  kOne = 1,
  kTwo = 2,
};

static constexpr int64_t kI32MaxValue = std::numeric_limits<int32_t>::max();

enum class Int64BasedEnum : int64_t {
  kOne = kI32MaxValue + 1,
  kTwo = kI32MaxValue + 2,
};

// Enums for performance benchmark defined below.
enum class Enum0 : int32_t { kA = 0, kB = 1, kC = 2, kD = 3 };
enum class Enum1 : int32_t { kA = 0, kB = 1, kC = 2, kD = 3 };
enum class Enum2 : int32_t { kA = 0, kB = 1, kC = 2, kD = 3 };
enum class Enum3 : int32_t { kA = 0, kB = 1, kC = 2, kD = 3 };
enum class Enum4 : int32_t { kA = 0, kB = 1, kC = 2, kD = 3 };

}  // namespace xla::ffi

XLA_FFI_REGISTER_ENUM_ATTR_DECODING(::xla::ffi::Int32BasedEnum);
XLA_FFI_REGISTER_ENUM_ATTR_DECODING(::xla::ffi::Int64BasedEnum);

XLA_FFI_REGISTER_ENUM_ATTR_DECODING(::xla::ffi::Enum0);
XLA_FFI_REGISTER_ENUM_ATTR_DECODING(::xla::ffi::Enum1);
XLA_FFI_REGISTER_ENUM_ATTR_DECODING(::xla::ffi::Enum2);
XLA_FFI_REGISTER_ENUM_ATTR_DECODING(::xla::ffi::Enum3);
XLA_FFI_REGISTER_ENUM_ATTR_DECODING(::xla::ffi::Enum4);

namespace xla::ffi {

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

using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;

TEST(FfiTest, DataTypeEnumValue) {
  // Verify that xla::PrimitiveType and xla::ffi::DataType use the same
  // integer value for encoding data types.
  auto encoded = [](auto value) { return static_cast<uint8_t>(value); };

  EXPECT_EQ(encoded(PrimitiveType::PRED), encoded(DataType::PRED));

  EXPECT_EQ(encoded(PrimitiveType::S1), encoded(DataType::S1));
  EXPECT_EQ(encoded(PrimitiveType::S2), encoded(DataType::S2));
  EXPECT_EQ(encoded(PrimitiveType::S4), encoded(DataType::S4));
  EXPECT_EQ(encoded(PrimitiveType::S8), encoded(DataType::S8));
  EXPECT_EQ(encoded(PrimitiveType::S16), encoded(DataType::S16));
  EXPECT_EQ(encoded(PrimitiveType::S32), encoded(DataType::S32));
  EXPECT_EQ(encoded(PrimitiveType::S64), encoded(DataType::S64));

  EXPECT_EQ(encoded(PrimitiveType::U8), encoded(DataType::U8));
  EXPECT_EQ(encoded(PrimitiveType::U16), encoded(DataType::U16));
  EXPECT_EQ(encoded(PrimitiveType::U32), encoded(DataType::U32));
  EXPECT_EQ(encoded(PrimitiveType::U64), encoded(DataType::U64));

  EXPECT_EQ(encoded(PrimitiveType::F16), encoded(DataType::F16));
  EXPECT_EQ(encoded(PrimitiveType::F32), encoded(DataType::F32));
  EXPECT_EQ(encoded(PrimitiveType::F64), encoded(DataType::F64));

  EXPECT_EQ(encoded(PrimitiveType::BF16), encoded(DataType::BF16));

  EXPECT_EQ(encoded(PrimitiveType::C64), encoded(DataType::C64));
  EXPECT_EQ(encoded(PrimitiveType::C128), encoded(DataType::C128));

  EXPECT_EQ(encoded(PrimitiveType::TOKEN), encoded(DataType::TOKEN));

  EXPECT_EQ(encoded(PrimitiveType::F4E2M1FN), encoded(DataType::F4E2M1FN));
  EXPECT_EQ(encoded(PrimitiveType::F8E5M2), encoded(DataType::F8E5M2));
  EXPECT_EQ(encoded(PrimitiveType::F8E4M3), encoded(DataType::F8E4M3));
  EXPECT_EQ(encoded(PrimitiveType::F8E4M3FN), encoded(DataType::F8E4M3FN));
  EXPECT_EQ(encoded(PrimitiveType::F8E4M3B11FNUZ),
            encoded(DataType::F8E4M3B11FNUZ));
  EXPECT_EQ(encoded(PrimitiveType::F8E5M2FNUZ), encoded(DataType::F8E5M2FNUZ));
  EXPECT_EQ(encoded(PrimitiveType::F8E4M3FNUZ), encoded(DataType::F8E4M3FNUZ));
  EXPECT_EQ(encoded(PrimitiveType::F8E3M4), encoded(DataType::F8E3M4));
  EXPECT_EQ(encoded(PrimitiveType::F8E8M0FNU), encoded(DataType::F8E8M0FNU));
  EXPECT_EQ(encoded(PrimitiveType::F8E5M3FNU), encoded(DataType::F8E5M3FNU));
}

TEST(FfiTest, DataTypeByteWidth) {
  EXPECT_EQ(0, ByteWidth(DataType::TOKEN));
  EXPECT_EQ(0, ByteWidth(DataType::INVALID));

  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::PRED),
            ByteWidth(DataType::PRED));

  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::S1),
            ByteWidth(DataType::S1));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::S2),
            ByteWidth(DataType::S2));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::S4),
            ByteWidth(DataType::S4));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::S8),
            ByteWidth(DataType::S8));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::S16),
            ByteWidth(DataType::S16));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::S32),
            ByteWidth(DataType::S32));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::S64),
            ByteWidth(DataType::S64));

  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::U1),
            ByteWidth(DataType::U1));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::U2),
            ByteWidth(DataType::U2));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::U4),
            ByteWidth(DataType::U4));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::U8),
            ByteWidth(DataType::U8));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::U16),
            ByteWidth(DataType::U16));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::U32),
            ByteWidth(DataType::U32));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::U64),
            ByteWidth(DataType::U64));

  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::F16),
            ByteWidth(DataType::F16));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::F32),
            ByteWidth(DataType::F32));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::F64),
            ByteWidth(DataType::F64));

  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::BF16),
            ByteWidth(DataType::BF16));

  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::C64),
            ByteWidth(DataType::C64));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::C128),
            ByteWidth(DataType::C128));

  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::F4E2M1FN),
            ByteWidth(DataType::F4E2M1FN));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::F8E5M2),
            ByteWidth(DataType::F8E5M2));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::F8E4M3),
            ByteWidth(DataType::F8E4M3));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::F8E4M3FN),
            ByteWidth(DataType::F8E4M3FN));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::F8E4M3B11FNUZ),
            ByteWidth(DataType::F8E4M3B11FNUZ));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::F8E5M2FNUZ),
            ByteWidth(DataType::F8E5M2FNUZ));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::F8E4M3FNUZ),
            ByteWidth(DataType::F8E4M3FNUZ));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::F8E3M4),
            ByteWidth(DataType::F8E3M4));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::F8E8M0FNU),
            ByteWidth(DataType::F8E8M0FNU));
  EXPECT_EQ(primitive_util::ByteWidth(PrimitiveType::F8E5M3FNU),
            ByteWidth(DataType::F8E5M3FNU));
}

TEST(FfiTest, DataTypeStorageBitWidth) {
  EXPECT_EQ(0, StorageBitWidth(DataType::TOKEN));
  EXPECT_EQ(0, StorageBitWidth(DataType::INVALID));

  std::pair<PrimitiveType, DataType> types[] = {
      {PrimitiveType::PRED, DataType::PRED},
      {PrimitiveType::S1, DataType::S1},
      {PrimitiveType::S2, DataType::S2},
      {PrimitiveType::S4, DataType::S4},
      {PrimitiveType::S8, DataType::S8},
      {PrimitiveType::S16, DataType::S16},
      {PrimitiveType::S32, DataType::S32},
      {PrimitiveType::S64, DataType::S64},
      {PrimitiveType::U1, DataType::U1},
      {PrimitiveType::U2, DataType::U2},
      {PrimitiveType::U4, DataType::U4},
      {PrimitiveType::U8, DataType::U8},
      {PrimitiveType::U16, DataType::U16},
      {PrimitiveType::U32, DataType::U32},
      {PrimitiveType::U64, DataType::U64},
      {PrimitiveType::F16, DataType::F16},
      {PrimitiveType::F32, DataType::F32},
      {PrimitiveType::F64, DataType::F64},
      {PrimitiveType::BF16, DataType::BF16},
      {PrimitiveType::C64, DataType::C64},
      {PrimitiveType::C128, DataType::C128},
      {PrimitiveType::F4E2M1FN, DataType::F4E2M1FN},
      {PrimitiveType::F8E5M2, DataType::F8E5M2},
      {PrimitiveType::F8E4M3, DataType::F8E4M3},
      {PrimitiveType::F8E4M3FN, DataType::F8E4M3FN},
      {PrimitiveType::F8E4M3B11FNUZ, DataType::F8E4M3B11FNUZ},
      {PrimitiveType::F8E5M2FNUZ, DataType::F8E5M2FNUZ},
      {PrimitiveType::F8E4M3FNUZ, DataType::F8E4M3FNUZ},
      {PrimitiveType::F8E3M4, DataType::F8E3M4},
      {PrimitiveType::F8E8M0FNU, DataType::F8E8M0FNU},
      {PrimitiveType::F8E5M3FNU, DataType::F8E5M3FNU},
  };
  for (auto [primitive_type, data_type] : types) {
    EXPECT_EQ(primitive_util::StorageBitWidth(primitive_type),
              StorageBitWidth(data_type))
        << primitive_util::LowercasePrimitiveTypeName(primitive_type);
  }
}

TEST(FfiTest, BufferSizeBytes) {
  std::vector<uint8_t> storage(16);
  std::vector<int64_t> dims = {3};
  auto size_bytes = [&](DataType dtype) {
    XLA_FFI_Buffer buffer =
        MakeBuffer(dtype, absl::MakeSpan(storage), absl::MakeSpan(dims));
    return AnyBuffer(&buffer).size_bytes();
  };

  EXPECT_EQ(size_bytes(DataType::F32), 12);
  EXPECT_EQ(size_bytes(DataType::PRED), 3);
  EXPECT_EQ(size_bytes(DataType::S4), 2);
  EXPECT_EQ(size_bytes(DataType::U2), 1);
  EXPECT_EQ(size_bytes(DataType::TOKEN), 0);

  // The header-only API has no native types for sub-byte dtypes, so typed
  // buffers can only be checked for byte-sized dtypes.
  XLA_FFI_Buffer pred =
      MakeBuffer(DataType::PRED, absl::MakeSpan(storage), absl::MakeSpan(dims));
  EXPECT_EQ(Buffer<DataType::PRED>(&pred).size_bytes(), 3);
}

TEST(FfiTest, ErrorEnumValue) {
  // Verify that absl::StatusCode and xla::ffi::ErrorCode use the same
  // integer value for encoding error (status) codes.
  auto encoded = [](auto value) { return static_cast<uint8_t>(value); };

  EXPECT_EQ(encoded(absl::StatusCode::kOk), encoded(ErrorCode::kOk));
  EXPECT_EQ(encoded(absl::StatusCode::kCancelled),
            encoded(ErrorCode::kCancelled));
  EXPECT_EQ(encoded(absl::StatusCode::kUnknown), encoded(ErrorCode::kUnknown));
  EXPECT_EQ(encoded(absl::StatusCode::kInvalidArgument),
            encoded(ErrorCode::kInvalidArgument));
  EXPECT_EQ(encoded(absl::StatusCode::kNotFound),
            encoded(ErrorCode::kNotFound));
  EXPECT_EQ(encoded(absl::StatusCode::kAlreadyExists),
            encoded(ErrorCode::kAlreadyExists));
  EXPECT_EQ(encoded(absl::StatusCode::kPermissionDenied),
            encoded(ErrorCode::kPermissionDenied));
  EXPECT_EQ(encoded(absl::StatusCode::kResourceExhausted),
            encoded(ErrorCode::kResourceExhausted));
  EXPECT_EQ(encoded(absl::StatusCode::kFailedPrecondition),
            encoded(ErrorCode::kFailedPrecondition));
  EXPECT_EQ(encoded(absl::StatusCode::kAborted), encoded(ErrorCode::kAborted));
  EXPECT_EQ(encoded(absl::StatusCode::kOutOfRange),
            encoded(ErrorCode::kOutOfRange));
  EXPECT_EQ(encoded(absl::StatusCode::kUnimplemented),
            encoded(ErrorCode::kUnimplemented));
  EXPECT_EQ(encoded(absl::StatusCode::kInternal),
            encoded(ErrorCode::kInternal));
  EXPECT_EQ(encoded(absl::StatusCode::kUnavailable),
            encoded(ErrorCode::kUnavailable));
  EXPECT_EQ(encoded(absl::StatusCode::kDataLoss),
            encoded(ErrorCode::kDataLoss));
  EXPECT_EQ(encoded(absl::StatusCode::kUnauthenticated),
            encoded(ErrorCode::kUnauthenticated));
}

TEST(FfiTest, Expected) {
  ErrorOr<int32_t> value(42);
  EXPECT_TRUE(value.has_value());
  EXPECT_FALSE(value.has_error());
  EXPECT_EQ(*value, 42);

  ErrorOr<int32_t> error(Error(ErrorCode::kInternal, "Test error"));
  EXPECT_FALSE(error.has_value());
  EXPECT_TRUE(error.has_error());
  EXPECT_THAT(error.error().message(), HasSubstr("Test error"));
}

TEST(FfiTest, FutureSetAvailable) {
  Promise promise;
  Future future(promise);

  promise.SetAvailable();
  future.OnReady([](const std::optional<Error>& error) {
    EXPECT_FALSE(error.has_value());
  });
}

TEST(FfiTest, FutureSetError) {
  Promise promise;
  Future future(promise);

  promise.SetError(Error(ErrorCode::kInternal, "Test error"));
  future.OnReady([](const std::optional<Error>& error) {
    EXPECT_TRUE(error.has_value());
    EXPECT_THAT(error->message(), HasSubstr("Test error"));
  });
}

TEST(FfiTest, FutureSetAvailableFromThreadPool) {
  tsl::thread::ThreadPool pool(tsl::Env::Default(), "ffi-test", 2);

  Promise promise;
  Future future(promise);

  // We write and read to and from the shared variable to check that `OnReady`
  // callback is correctly synchronized with memory writes done in a thread
  // that completes the promise.
  int32_t value = 0;

  absl::BlockingCounter counter(1);

  future.OnReady([&](const std::optional<Error>& error) {
    EXPECT_FALSE(error.has_value());
    EXPECT_EQ(value, 42);
    counter.DecrementCount();
  });

  pool.Schedule([&]() {
    value = 42;
    promise.SetAvailable();
  });

  counter.Wait();
}

TEST(FfiTest, FutureSetErrorFromThreadPool) {
  tsl::thread::ThreadPool pool(tsl::Env::Default(), "ffi-test", 2);

  Promise promise;
  Future future(promise);

  // We write and read to and from the shared variable to check that `OnReady`
  // callback is correctly synchronized with memory writes done in a thread
  // that completes the promise.
  int32_t value = 0;

  absl::BlockingCounter counter(1);

  future.OnReady([&](const std::optional<Error>& error) {
    EXPECT_TRUE(error.has_value());
    EXPECT_THAT(error->message(), HasSubstr("Test error"));
    EXPECT_EQ(value, 42);
    counter.DecrementCount();
  });

  pool.Schedule([&]() {
    value = 42;
    promise.SetError(Error(ErrorCode::kInternal, "Test error"));
  });

  counter.Wait();
}

TEST(FfiTest, FutureRace) {
  tsl::thread::ThreadPool pool(tsl::Env::Default(), "ffi-test", 2);

  // Schedule `SetAvailable` and `OnReady` on a thread pool to detect
  // potential data races. Do this in a loop to make sure that we have
  // a good chance of triggering a data race if there is one.
  for (int32_t i = 0; i < 1000; ++i) {
    Promise promise;
    Future future(promise);

    absl::BlockingCounter counter(1);

    pool.Schedule([&]() { promise.SetAvailable(); });
    pool.Schedule([&]() {
      future.OnReady([&](const std::optional<Error>& error) {
        EXPECT_FALSE(error.has_value());
        counter.DecrementCount();
      });
    });

    counter.Wait();
  }
}

TEST(FfiTest, CountDownSuccess) {
  CountDownPromise counter(2);
  Future future(counter);
  EXPECT_FALSE(counter.CountDown());
  EXPECT_TRUE(counter.CountDown());
  future.OnReady([](const std::optional<Error>& error) {
    EXPECT_FALSE(error.has_value());
  });
}

TEST(FfiTest, CountDownError) {
  CountDownPromise counter(3);
  Future future(counter);
  EXPECT_FALSE(counter.CountDown());
  EXPECT_FALSE(counter.CountDown(Error(ErrorCode::kInternal, "Test error")));
  EXPECT_TRUE(counter.CountDown());
  future.OnReady([](const std::optional<Error>& error) {
    EXPECT_TRUE(error.has_value());
    EXPECT_THAT(error->message(), HasSubstr("Test error"));
  });
}

TEST(FfiTest, CountDownSuccessFromThreadPool) {
  tsl::thread::ThreadPool pool(tsl::Env::Default(), "ffi-test", 2);

  CountDownPromise counter(2);
  Future future(counter);

  future.OnReady([](const std::optional<Error>& error) {
    EXPECT_FALSE(error.has_value());
  });

  for (int64_t i = 0; i < 2; ++i) {
    pool.Schedule([counter]() mutable { counter.CountDown(); });
  }
}

TEST(FfiTest, CountDownErrorFromThreadPool) {
  tsl::thread::ThreadPool pool(tsl::Env::Default(), "ffi-test", 2);

  CountDownPromise counter(3);
  Future future(counter);

  future.OnReady([](const std::optional<Error>& error) {
    EXPECT_TRUE(error.has_value());
    EXPECT_THAT(error->message(), HasSubstr("Test error"));
  });

  pool.Schedule([counter]() mutable { counter.CountDown(); });
  pool.Schedule([counter]() mutable {
    counter.CountDown(Error(ErrorCode::kInternal, "Test error"));
  });
  pool.Schedule([counter]() mutable { counter.CountDown(); });
}

TEST(FfiTest, ReturnError) {
  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  auto call_frame = builder.Build();

  auto handler = Ffi::Bind().To(
      []() { return Error(ErrorCode::kInternal, "Test error"); });

  auto status = Invoke(Api(), *handler, call_frame);
  EXPECT_EQ(status, absl::InternalError("Test error"));
}

TEST(FfiTest, RunId) {
  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  auto call_frame = builder.Build();

  auto handler = Ffi::Bind().Ctx<RunId>().To([&](RunId run_id) {
    EXPECT_EQ(run_id.run_id, 42);
    return Error::Success();
  });

  InvokeContext context;
  context.run_id = RunId{42};

  auto status = Invoke(Api(), *handler, call_frame, context);

  TF_ASSERT_OK(status);
}

TEST(FfiTest, RunIdViaContext) {
  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  auto call_frame = builder.Build();

  auto handler = Ffi::Bind().Ctx().To([&](Context ctx) {
    ErrorOr<RunId> run_id = ctx.get<RunId>();
    EXPECT_TRUE(run_id.has_value());
    EXPECT_EQ(run_id->run_id, 42);
    return Error::Success();
  });

  InvokeContext context;
  context.run_id = RunId{42};

  auto status = Invoke(Api(), *handler, call_frame, context);

  TF_ASSERT_OK(status);
}

TEST(FfiTest, DeviceOrdinal) {
  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  auto call_frame = builder.Build();

  auto handler = Ffi::Bind().Ctx<DeviceOrdinal>().Ctx().To(
      [&](int32_t device_ordinal, Context ctx) {
        // Get device ordinal from the argument.
        EXPECT_EQ(device_ordinal, 42);

        // Get device ordinal from the context.
        ErrorOr<int32_t> device_ordinal_or_error = ctx.get<DeviceOrdinal>();
        EXPECT_TRUE(device_ordinal_or_error.has_value());
        EXPECT_EQ(*device_ordinal_or_error, 42);

        return Error::Success();
      });

  InvokeContext context;
  context.device_ordinal = 42;

  auto status = Invoke(Api(), *handler, call_frame, context);

  TF_ASSERT_OK(status);
}

namespace {

static_assert(!internal::IsStageCompatibleCtx<
              LogicalDeviceInfo, ExecutionStage::kInstantiate>::value);
static_assert(internal::IsStageCompatibleCtx<LogicalDeviceInfo,
                                             ExecutionStage::kPrepare>::value);
static_assert(internal::IsStageCompatibleCtx<
              LogicalDeviceInfo, ExecutionStage::kInitialize>::value);
static_assert(internal::IsStageCompatibleCtx<LogicalDeviceInfo,
                                             ExecutionStage::kExecute>::value);
static_assert(internal::IsStageCompatibleCtx<LogicalDeviceInfo,
                                             ExecutionStage::kRecord>::value);

TEST(FfiTest, LogicalDeviceInfo) {
  auto call_frame = CallFrameBuilder(/*num_args=*/0, /*num_rets=*/0).Build();
  int handler_calls = 0;
  auto handler = Ffi::Bind().Ctx<LogicalDeviceInfo>().Ctx().To(
      [&](LogicalDeviceInfo info, Context ctx) {
        ++handler_calls;
        EXPECT_EQ(info.replica_id, 1);
        EXPECT_EQ(info.partition_id, 2);
        EXPECT_EQ(info.replica_count, 2);
        EXPECT_EQ(info.partition_count, 3);
        auto from_context = ctx.get<LogicalDeviceInfo>();
        EXPECT_TRUE(from_context.has_value());
        if (from_context.has_value()) {
          EXPECT_EQ(from_context->replica_id, info.replica_id);
          EXPECT_EQ(from_context->partition_id, info.partition_id);
          EXPECT_EQ(from_context->replica_count, info.replica_count);
          EXPECT_EQ(from_context->partition_count, info.partition_count);
        }
        return Error::Success();
      });

  DeviceAssignment assignment(/*replica_count=*/2, /*computation_count=*/3);
  assignment(1, 2) = 7;
  const DevicePlacement placement(assignment, GlobalDeviceId(7),
                                  LogicalDeviceId{1, 2});
  InvokeContext context;
  context.device_placement = &placement;
  ASSERT_OK(Invoke(Api(), *handler, call_frame, context));
  EXPECT_EQ(handler_calls, 1);
}

TEST(FfiTest, LogicalDeviceInfoUnavailableAtInstantiate) {
  auto call_frame = CallFrameBuilder(/*num_args=*/0, /*num_rets=*/0).Build();
  auto handler = Ffi::BindInstantiate().Ctx().To([](Context ctx) {
    auto info = ctx.get<LogicalDeviceInfo>();
    return info.has_value() ? Error::Success() : info.error();
  });
  EXPECT_THAT(
      Invoke(Api(), *handler, call_frame, {}, ExecutionStage::kInstantiate),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("requires an execution device assignment")));
}

TEST(FfiTest, LogicalDeviceInfoNullContext) {
  XLA_FFI_LogicalDeviceInfo_Get_Args args = {};
  args.struct_size = XLA_FFI_LogicalDeviceInfo_Get_Args_STRUCT_SIZE;
  XLA_FFI_Error* error = Api()->XLA_FFI_LogicalDeviceInfo_Get(&args);
  ASSERT_NE(error, nullptr);
  Error status = internal::ErrorPolicy::TakeError(Api(), error);
  EXPECT_EQ(status.errc(), ErrorCode::kInvalidArgument);
  EXPECT_THAT(status.message(), HasSubstr("invocation context is null"));
}

XLA_FFI_Error* ExpectLogicalDeviceInfoError(
    XLA_FFI_CallFrame* frame, XLA_FFI_LogicalDeviceInfo_Get_Args* args,
    XLA_FFI_Error_Code expected) {
  args->ctx = frame->ctx;
  XLA_FFI_Error* error = frame->api->XLA_FFI_LogicalDeviceInfo_Get(args);
  EXPECT_NE(error, nullptr);
  if (error != nullptr) {
    XLA_FFI_Error_GetDetails_Args details = {};
    details.struct_size = XLA_FFI_Error_GetDetails_Args_STRUCT_SIZE;
    details.error = error;
    frame->api->XLA_FFI_Error_GetDetails(&details);
    EXPECT_EQ(details.errc, expected);
  }
  return error;
}

TEST(FfiTest, LogicalDeviceInfoMissingAssignment) {
  auto call_frame = CallFrameBuilder(/*num_args=*/0, /*num_rets=*/0).Build();
  auto handler = [](XLA_FFI_CallFrame* frame) {
    XLA_FFI_LogicalDeviceInfo_Get_Args args = {};
    args.struct_size = XLA_FFI_LogicalDeviceInfo_Get_Args_STRUCT_SIZE;
    return ExpectLogicalDeviceInfoError(frame, &args,
                                        XLA_FFI_Error_Code_FAILED_PRECONDITION);
  };
  EXPECT_THAT(Invoke(Api(), handler, call_frame),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("requires an execution device assignment")));
}

TEST(FfiTest, LogicalDeviceInfoReportsAssignmentErrors) {
  auto call_frame = CallFrameBuilder(/*num_args=*/0, /*num_rets=*/0).Build();
  auto handler = [](XLA_FFI_CallFrame* frame) {
    XLA_FFI_LogicalDeviceInfo_Get_Args args = {};
    args.struct_size = XLA_FFI_LogicalDeviceInfo_Get_Args_STRUCT_SIZE;
    return ExpectLogicalDeviceInfoError(frame, &args,
                                        XLA_FFI_Error_Code_INTERNAL);
  };
  DeviceAssignment assignment(/*replica_count=*/2, /*computation_count=*/1);
  assignment.Fill(4);
  const DevicePlacement missing(assignment, GlobalDeviceId(7), std::nullopt);
  const DevicePlacement duplicate(assignment, GlobalDeviceId(4), std::nullopt);
  auto query = [&](const DevicePlacement& placement) {
    InvokeContext context;
    context.device_placement = &placement;
    return Invoke(Api(), handler, call_frame, context);
  };
  absl::Status missing_status = query(missing);
  absl::Status duplicate_status = query(duplicate);
  EXPECT_THAT(missing_status, StatusIs(absl::StatusCode::kInternal,
                                       HasSubstr("Device 7 doesn't appear")));
  EXPECT_THAT(duplicate_status, StatusIs(absl::StatusCode::kInternal,
                                         HasSubstr("Device 4 not unique")));

  // A fresh lookup would now succeed for both devices.
  assignment(0, 0) = 7;
  EXPECT_EQ(query(missing), missing_status);
  EXPECT_EQ(query(duplicate), duplicate_status);
}

TEST(FfiTest, LogicalDeviceInfoRejectsUndersizedArgs) {
  auto call_frame = CallFrameBuilder(/*num_args=*/0, /*num_rets=*/0).Build();
  auto handler = [](XLA_FFI_CallFrame* frame) {
    XLA_FFI_LogicalDeviceInfo_Get_Args args = {};
    args.struct_size =
        XLA_FFI_STRUCT_SIZE(XLA_FFI_LogicalDeviceInfo_Get_Args, replica_count);
    args.partition_count = -1;  // First field outside the advertised size.
    XLA_FFI_Error* error = ExpectLogicalDeviceInfoError(
        frame, &args, XLA_FFI_Error_Code_INVALID_ARGUMENT);
    EXPECT_EQ(args.partition_count, -1);
    return error;
  };
  DeviceAssignment assignment(/*replica_count=*/1, /*computation_count=*/1);
  assignment(0, 0) = 0;
  const DevicePlacement placement(assignment, GlobalDeviceId(0),
                                  LogicalDeviceId{0, 0});
  InvokeContext context;
  context.device_placement = &placement;
  EXPECT_THAT(Invoke(Api(), handler, call_frame, context),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(FfiTest, LogicalDeviceInfoUnsupportedApi) {
  auto call_frame = CallFrameBuilder(/*num_args=*/0, /*num_rets=*/0).Build();
  auto handler = Ffi::Bind().Ctx<LogicalDeviceInfo>().To(
      [](LogicalDeviceInfo) { return Error::Success(); });
  for (bool truncated : {false, true}) {
    SCOPED_TRACE(truncated);
    XLA_FFI_Api api = *Api();
    if (truncated) {
      api.struct_size =
          XLA_FFI_STRUCT_SIZE(XLA_FFI_Api, XLA_FFI_CustomOptions_Get);
    } else {
      api.XLA_FFI_LogicalDeviceInfo_Get = nullptr;
    }
    EXPECT_THAT(Invoke(&api, *handler, call_frame),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("not supported by this FFI API")));
  }
}

}  // namespace

TEST(FfiTest, AnyBufferArgument) {
  std::vector<float> storage(4, 0.0f);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(float));

  CallFrameBuilder builder(/*num_args=*/1, /*num_rets=*/0);
  builder.AddBufferArg(memory, PrimitiveType::F32, /*dims=*/{2, 2});
  auto call_frame = builder.Build();

  auto handler = Ffi::Bind().Arg<AnyBuffer>().To([&](auto buffer) {
    EXPECT_EQ(buffer.untyped_data(), storage.data());
    EXPECT_EQ(buffer.template typed_data<float>(),
              reinterpret_cast<float*>(storage.data()));
    EXPECT_EQ(buffer.template reinterpret_data<int32_t>(),
              reinterpret_cast<int32_t*>(storage.data()));
    EXPECT_EQ(buffer.dimensions().size(), 2);
    return Error::Success();
  });
  auto status = Invoke(Api(), *handler, call_frame);

  TF_ASSERT_OK(status);
}

TEST(FfiTest, BufferArgument) {
  std::vector<float> storage(4, 0.0f);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(float));

  CallFrameBuilder builder(/*num_args=*/1, /*num_rets=*/0);
  builder.AddBufferArg(memory, PrimitiveType::F32, /*dims=*/{2, 2});
  auto call_frame = builder.Build();

  auto handler = Ffi::Bind().Arg<BufferR2<F32>>().To([&](auto buffer) {
    EXPECT_EQ(buffer.typed_data(), storage.data());
    EXPECT_EQ(buffer.dimensions().size(), 2);
    return Error::Success();
  });
  auto status = Invoke(Api(), *handler, call_frame);

  TF_ASSERT_OK(status);
}

TEST(FfiTest, AnyBufferResult) {
  std::vector<float> storage(4, 0.0f);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(float));

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/1);
  builder.AddBufferRet(memory, PrimitiveType::F32, /*dims=*/{2, 2});
  auto call_frame = builder.Build();

  auto handler = Ffi::Bind().Ret<AnyBuffer>().To([&](Result<AnyBuffer> buffer) {
    EXPECT_EQ(buffer->untyped_data(), storage.data());
    EXPECT_EQ(buffer->template typed_data<float>(),
              reinterpret_cast<float*>(storage.data()));
    EXPECT_EQ(buffer->dimensions().size(), 2);
    return Error::Success();
  });
  auto status = Invoke(Api(), *handler, call_frame);

  TF_ASSERT_OK(status);
}

TEST(FfiTest, BufferMatchingComposesPatterns) {
  namespace m = ::xla::ffi::match;

  std::vector<float> input_storage(4, 0.0f);
  int64_t input_dims[] = {2, 2};
  XLA_FFI_Buffer input_buffer = MakeBuffer(F32, absl::MakeSpan(input_storage),
                                           absl::MakeSpan(input_dims));

  AnyBuffer rank_two(&input_buffer);
  Error rank_verified = Verify("rank_two", rank_two, m::Buffer().WithRank<2>());
  EXPECT_TRUE(rank_verified.success());
  EXPECT_EQ(rank_two.dimensions().size(), 2);

  int64_t rows = -1;
  ErrorOr<BufferR2<F32>> input = Match("input", AnyBuffer(&input_buffer),
                                       m::Buffer<F32>().WithDims(&rows, 2));
  ASSERT_TRUE(input.has_value());
  EXPECT_EQ(rows, 2);
  EXPECT_EQ(input->typed_data(), input_storage.data());

  std::vector<float> output_storage(4, 0.0f);
  int64_t output_dims[] = {1, 2, 2};
  XLA_FFI_Buffer output_buffer = MakeBuffer(F32, absl::MakeSpan(output_storage),
                                            absl::MakeSpan(output_dims));
  Result<AnyBuffer> output_result{AnyBuffer(&output_buffer)};

  ErrorOr<Result<BufferR3<F32>>> output =
      Match("output", output_result,
            m::Buffer().WithDType<F32>().WithDims(1, rows, 2));
  ASSERT_TRUE(output.has_value());
  EXPECT_EQ((*output)->typed_data(), output_storage.data());

  Error verified =
      Verify("typed_input", *input, m::Buffer<F32, 2>().WithDims(rows, 2));
  EXPECT_TRUE(verified.success());

  Error rejected = Verify("typed_input", *input, m::Buffer<S32, 2>());
  ASSERT_TRUE(rejected.failure());
  EXPECT_THAT(rejected.message(), HasSubstr("expected dtype S32 but got F32"));
}

TEST(FfiTest, BufferMatchingUnifiesDimensionCaptures) {
  namespace m = ::xla::ffi::match;

  std::vector<float> storage(6, 0.0f);
  int64_t square_dims[] = {2, 2};
  XLA_FFI_Buffer square_buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(square_dims));

  int64_t n = -1;
  auto square_pattern = m::Buffer<F32>().WithDims(&n, &n);

  ErrorOr<BufferR2<F32>> square =
      Match("square", AnyBuffer(&square_buffer), square_pattern);
  ASSERT_TRUE(square.has_value());
  EXPECT_EQ(n, 2);
  EXPECT_EQ(square->typed_data(), storage.data());

  n = 7;
  int64_t nonsquare_dims[] = {2, 3};
  XLA_FFI_Buffer nonsquare_buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(nonsquare_dims));
  ErrorOr<BufferR2<F32>> nonsquare =
      Match("nonsquare", AnyBuffer(&nonsquare_buffer), square_pattern);

  ASSERT_TRUE(nonsquare.has_error());
  EXPECT_EQ(nonsquare.error().errc(), ErrorCode::kInvalidArgument);
  EXPECT_THAT(nonsquare.error().message(),
              HasSubstr("expected dimension 1 to be 2 but got 3"));
  EXPECT_EQ(n, 7);
}

TEST(FfiTest, BufferMatchingVerifiesDTypeSet) {
  namespace m = ::xla::ffi::match;

  std::vector<int64_t> storage(4, 0);
  int64_t dims[] = {4};
  XLA_FFI_Buffer s32_buffer =
      MakeBuffer(S32, absl::MakeSpan(storage), absl::MakeSpan(dims));

  auto index_pattern = m::Buffer().WithDType<S32, S64>().WithRank<1>();

  Error s32_verified = Verify("indices", AnyBuffer(&s32_buffer), index_pattern);
  EXPECT_TRUE(s32_verified.success());

  XLA_FFI_Buffer s64_buffer =
      MakeBuffer(S64, absl::MakeSpan(storage), absl::MakeSpan(dims));
  Error s64_verified = Verify("indices", AnyBuffer(&s64_buffer), index_pattern);
  EXPECT_TRUE(s64_verified.success());

  XLA_FFI_Buffer f32_buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(dims));
  Error rejected = Verify("indices", AnyBuffer(&f32_buffer), index_pattern);
  ASSERT_TRUE(rejected.failure());
  EXPECT_THAT(rejected.message(),
              HasSubstr("expected dtype to be one of [S32, S64]"));
}

TEST(FfiTest, BufferMatchingVerifiesRankSet) {
  namespace m = ::xla::ffi::match;

  std::vector<float> storage(4, 0.0f);
  int64_t dims[] = {2, 2};
  XLA_FFI_Buffer rank2_buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(dims));

  auto rank_pattern = m::Buffer<F32>().WithRank<1, 2>();

  Error verified = Verify("input", AnyBuffer(&rank2_buffer), rank_pattern);
  EXPECT_TRUE(verified.success());

  Error dimension_verified = Verify("input", AnyBuffer(&rank2_buffer),
                                    rank_pattern.WithDim<1>(m::Dim()));
  EXPECT_TRUE(dimension_verified.success());

  int64_t rank3_dims[] = {1, 2, 2};
  XLA_FFI_Buffer rank3_buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(rank3_dims));
  Error rejected = Verify("input", AnyBuffer(&rank3_buffer), rank_pattern);
  ASSERT_TRUE(rejected.failure());
  EXPECT_THAT(rejected.message(),
              HasSubstr("expected rank to be one of [1, 2]"));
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
  Error matching =
      Verify("matching", AnyBuffer(&matching_buffer), like_reference);
  EXPECT_TRUE(matching.success());

  Error static_rank_replaced =
      Verify("static_rank_replaced", AnyBuffer(&matching_buffer),
             m::Buffer<F32, 1>().WithShapeOf(reference));
  EXPECT_TRUE(static_rank_replaced.success());

  std::vector<int32_t> s32_storage(6, 0);
  XLA_FFI_Buffer s32_buffer = MakeBuffer(S32, absl::MakeSpan(s32_storage),
                                         absl::MakeSpan(matching_dims));
  Error same_shape = Verify("same_shape", AnyBuffer(&s32_buffer),
                            m::Buffer().WithShapeOf(reference));
  EXPECT_TRUE(same_shape.success());

  Error runtime_dtype_replaced =
      Verify("runtime_dtype_replaced", AnyBuffer(&s32_buffer),
             m::Buffer().Like(reference).WithDType<S32>());
  EXPECT_TRUE(runtime_dtype_replaced.success());

  int64_t rank_one_dims[] = {2};
  XLA_FFI_Buffer rank_one_buffer = MakeBuffer(
      F32, absl::MakeSpan(matching_storage), absl::MakeSpan(rank_one_dims));
  Error runtime_rank_replaced = Verify(
      "runtime_rank_replaced", AnyBuffer(&matching_buffer),
      m::Buffer().WithShapeOf(AnyBuffer(&rank_one_buffer)).WithRank<2>());
  EXPECT_TRUE(runtime_rank_replaced.success());

  Error wrong_dtype =
      Verify("wrong_dtype", AnyBuffer(&s32_buffer), like_reference);
  ASSERT_TRUE(wrong_dtype.failure());
  EXPECT_THAT(wrong_dtype.message(),
              HasSubstr("expected dtype F32 but got S32"));

  int64_t wrong_rank_dims[] = {6};
  XLA_FFI_Buffer wrong_rank_buffer = MakeBuffer(
      F32, absl::MakeSpan(matching_storage), absl::MakeSpan(wrong_rank_dims));
  Error runtime_rank_replaced_by_dims =
      Verify("runtime_rank_replaced_by_dims", AnyBuffer(&wrong_rank_buffer),
             m::Buffer().WithShapeOf(reference).WithDims(6));
  EXPECT_TRUE(runtime_rank_replaced_by_dims.success());

  Error wrong_rank =
      Verify("wrong_rank", AnyBuffer(&wrong_rank_buffer), like_reference);
  ASSERT_TRUE(wrong_rank.failure());
  EXPECT_THAT(wrong_rank.message(), HasSubstr("expected rank 2 but got 1"));

  int64_t wrong_shape_dims[] = {3, 2};
  XLA_FFI_Buffer wrong_shape_buffer = MakeBuffer(
      F32, absl::MakeSpan(matching_storage), absl::MakeSpan(wrong_shape_dims));
  Error wrong_shape =
      Verify("wrong_shape", AnyBuffer(&wrong_shape_buffer), like_reference);
  ASSERT_TRUE(wrong_shape.failure());
  EXPECT_THAT(wrong_shape.message(),
              HasSubstr("expected dimension 0 to be 2 but got 3"));
}

TEST(FfiTest, BufferMatchingCompositionIsOrderIndependent) {
  namespace m = ::xla::ffi::match;

  std::vector<float> storage(7, 0.0f);
  int64_t dims[] = {1, 1, 1, 7};
  XLA_FFI_Buffer buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(dims));

  auto dim_then_rank = m::Buffer<F32, 2>().WithDim<3>(7).WithRank<4>();
  auto rank_then_dim = m::Buffer<F32, 2>().WithRank<4>().WithDim<3>(7);

  Error dim_then_rank_verified =
      Verify("input", AnyBuffer(&buffer), dim_then_rank);
  EXPECT_TRUE(dim_then_rank_verified.success());

  Error rank_then_dim_verified =
      Verify("input", AnyBuffer(&buffer), rank_then_dim);
  EXPECT_TRUE(rank_then_dim_verified.success());
}

TEST(FfiTest, BufferMatchingReturnsError) {
  namespace m = ::xla::ffi::match;

  std::vector<float> storage(4, 0.0f);
  int64_t dims[] = {2, 2};
  XLA_FFI_Buffer buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(dims));

  ErrorOr<BufferR2<F32>> matched =
      Match("input", AnyBuffer(&buffer),
            m::Buffer().WithDType<F32>().WithRank<2>().WithDim<1>(3));
  ASSERT_TRUE(matched.has_error());
  EXPECT_EQ(matched.error().errc(), ErrorCode::kInvalidArgument);
  EXPECT_THAT(matched.error().message(),
              AllOf(HasSubstr("Buffer 'input' failed to match"),
                    HasSubstr("expected dimension 1 to be 3 but got 2")));

  XLA_FFI_Buffer s32_buffer =
      MakeBuffer(S32, absl::MakeSpan(storage), absl::MakeSpan(dims));
  ErrorOr<BufferR2<F32>> wrong_dtype =
      Match("input", AnyBuffer(&s32_buffer),
            m::Buffer().WithDType<F32>().WithRank<2>());
  ASSERT_TRUE(wrong_dtype.has_error());
  EXPECT_EQ(wrong_dtype.error().errc(), ErrorCode::kInvalidArgument);
  EXPECT_THAT(wrong_dtype.error().message(),
              HasSubstr("expected dtype F32 but got S32"));
}

TEST(FfiTest, BufferMatchingRejectsInvalidDimensions) {
  namespace m = ::xla::ffi::match;

  std::vector<float> storage(4, 0.0f);
  int64_t rank2_dims[] = {2, 2};
  XLA_FFI_Buffer rank2_buffer =
      MakeBuffer(F32, absl::MakeSpan(storage), absl::MakeSpan(rank2_dims));

  auto pattern = m::Buffer<F32, 2>().WithDims(m::Dim(), m::Dim(), m::Dim());

  ErrorOr<BufferR3<F32>> rank2 =
      Match("input", AnyBuffer(&rank2_buffer), pattern);
  ASSERT_TRUE(rank2.has_error());
  EXPECT_THAT(rank2.error().message(), HasSubstr("expected rank 3 but got 2"));

  Error out_of_bounds = Verify("input", AnyBuffer(&rank2_buffer),
                               m::Buffer<F32, 2>().WithDim<3>(m::Dim()));
  ASSERT_TRUE(out_of_bounds.failure());
  EXPECT_THAT(out_of_bounds.message(),
              HasSubstr("expected dimension 3 but buffer rank is 2"));

  Error out_of_order = Verify("input", AnyBuffer(&rank2_buffer),
                              m::Buffer<F32>().WithDim<1>(3).WithDim<0>(2));
  ASSERT_TRUE(out_of_order.failure());
  EXPECT_THAT(out_of_order.message(),
              HasSubstr("expected dimension 1 to be 3 but got 2"));
}

TEST(FfiTest, MissingBufferArgument) {
  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  auto call_frame = builder.Build();

  auto handler = Ffi::Bind().Arg<BufferR1<F32>>().To(
      [](auto) { return Error::Success(); });
  auto status = Invoke(Api(), *handler, call_frame);

  EXPECT_THAT(status, StatusIs(absl::StatusCode::kInvalidArgument,
                               HasSubstr("Wrong number of arguments")));
}

TEST(FfiTest, WrongRankBufferArgument) {
  std::vector<int32_t> storage(4, 0.0);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(int32_t));

  CallFrameBuilder builder(/*num_args=*/1, /*num_rets=*/0);
  builder.AddBufferArg(memory, PrimitiveType::F32, /*dims=*/{2, 2});
  auto call_frame = builder.Build();

  auto handler = Ffi::Bind().Arg<BufferR1<F32>>().To(
      [](auto) { return Error::Success(); });
  auto status = Invoke(Api(), *handler, call_frame);

  EXPECT_THAT(status,
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Wrong buffer rank: expected 1 but got 2")));
}

TEST(FfiTest, WrongTypeBufferArgument) {
  std::vector<int32_t> storage(4, 0.0);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(int32_t));

  CallFrameBuilder builder(/*num_args=*/1, /*num_rets=*/0);
  builder.AddBufferArg(memory, PrimitiveType::S32, /*dims=*/{2, 2});
  auto call_frame = builder.Build();

  auto handler = Ffi::Bind().Arg<BufferR2<F32>>().To(
      [](auto) { return Error::Success(); });
  auto status = Invoke(Api(), *handler, call_frame);

  EXPECT_THAT(
      status,
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Wrong buffer dtype: expected F32 but got S32")));
}

TEST(FfiTest, WrongNumberOfArguments) {
  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("foo", 42);
  attrs.Insert("bar", 43);

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto handler =
      Ffi::Bind().Attr<int>("foo").To([](int foo) { return Error::Success(); });
  auto status = Invoke(Api(), *handler, call_frame);

  EXPECT_THAT(status, StatusIs(absl::StatusCode::kInvalidArgument,
                               HasSubstr("Wrong number of attributes")));
  EXPECT_THAT(status.message(), HasSubstr("foo"));
  EXPECT_THAT(status.message(), HasSubstr("bar"));
}

TEST(FfiTest, TokenArgument) {
  CallFrameBuilder builder(/*num_args=*/1, /*num_rets=*/0);
  builder.AddBufferArg(se::DeviceAddressBase(), PrimitiveType::TOKEN,
                       /*dims=*/{});
  auto call_frame = builder.Build();

  auto fn = [&](Token tok) {
    EXPECT_EQ(tok.typed_data(), nullptr);
    EXPECT_EQ(tok.dimensions().size(), 0);
    return Error::Success();
  };

  auto handler = Ffi::Bind().Arg<Token>().To(fn);
  auto status = Invoke(Api(), *handler, call_frame);
  TF_ASSERT_OK(status);
}

TEST(FfiTest, VariantBufferArgument) {
  using TokenBuffer = std::variant<BufferR2<F32>, BufferR2<BF16>>;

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
    return Error::Success();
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
  using TokenBuffer = std::variant<BufferR2<F32>, BufferR2<BF16>, AnyBuffer>;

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
    return Error::Success();
  });

  ASSERT_OK(Invoke(Api(), *handler, f32_call_frame));
  EXPECT_EQ(index, 0);

  ASSERT_OK(Invoke(Api(), *handler, s32_call_frame));
  EXPECT_EQ(index, 2);

  ASSERT_OK(Invoke(Api(), *handler, f32_r1_call_frame));
  EXPECT_EQ(index, 2);
}

TEST(FfiTest, WrongVariantBufferArgument) {
  using TokenBuffer = std::variant<BufferR2<F32>, BufferR2<BF16>>;

  std::vector<float> storage(4, 0.0f);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(float));

  CallFrameBuilder s32_builder(/*num_args=*/1, /*num_rets=*/0);
  s32_builder.AddBufferArg(memory, PrimitiveType::S32, /*dims=*/{2, 2});
  auto s32_call_frame = s32_builder.Build();

  CallFrameBuilder f32_r1_builder(/*num_args=*/1, /*num_rets=*/0);
  f32_r1_builder.AddBufferArg(memory, PrimitiveType::F32, /*dims=*/{4});
  auto f32_r1_call_frame = f32_r1_builder.Build();

  auto handler =
      Ffi::Bind().Arg<TokenBuffer>().To([](auto) { return Error::Success(); });

  auto no_match = StatusIs(
      absl::StatusCode::kInvalidArgument,
      HasSubstr(
          "Wrong argument type: it doesn't match any of the variant types"));
  EXPECT_THAT(Invoke(Api(), *handler, s32_call_frame), no_match);
  EXPECT_THAT(Invoke(Api(), *handler, f32_r1_call_frame), no_match);
}

TEST(FfiTest, VariantBufferResult) {
  using OutputBuffer = std::variant<BufferR2<F32>, BufferR2<BF16>>;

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
    return Error::Success();
  };

  {  // Test explicit binding signature declaration.
    auto handler = Ffi::Bind().Ret<OutputBuffer>().To(fn);

    ASSERT_OK(Invoke(Api(), *handler, bf16_call_frame));
    EXPECT_EQ(index, 1);

    EXPECT_THAT(
        Invoke(Api(), *handler, s32_call_frame),
        StatusIs(absl::StatusCode::kInvalidArgument,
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

    EXPECT_TRUE(args.isa<AnyBuffer>(0));
    EXPECT_FALSE(args.isa<BufferR2<F64>>(0));

    ErrorOr<AnyBuffer> arg0 = args.get<AnyBuffer>(0);
    ErrorOr<AnyBuffer> arg1 = args.get<AnyBuffer>(1);

    EXPECT_TRUE(arg0.has_value());
    EXPECT_FALSE(arg1.has_value());

    return Error::Success();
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

    EXPECT_TRUE(rets.isa<AnyBuffer>(0));
    EXPECT_FALSE(rets.isa<BufferR2<F64>>(0));

    ErrorOr<Result<AnyBuffer>> ret0 = rets.get<AnyBuffer>(0);
    ErrorOr<Result<AnyBuffer>> ret1 = rets.get<AnyBuffer>(1);

    EXPECT_TRUE(ret0.has_value());
    EXPECT_FALSE(ret1.has_value());

    return Error::Success();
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
      return Error::Success();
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
      return Error::Success();
    };

    auto handler =
        Ffi::Bind().OptionalArg<AnyBuffer>().OptionalArg<AnyBuffer>().To(fn);
    auto status = Invoke(Api(), *handler, call_frame);

    TF_ASSERT_OK(status);
  }

  {  // Optional argument after a regular one.
    auto fn = [&](AnyBuffer arg0, std::optional<AnyBuffer> arg1) {
      EXPECT_FALSE(arg1.has_value());
      return Error::Success();
    };

    auto handler = Ffi::Bind().Arg<AnyBuffer>().OptionalArg<AnyBuffer>().To(fn);
    auto status = Invoke(Api(), *handler, call_frame);

    TF_ASSERT_OK(status);
  }

  {  // Remaining arguments after optional one.
    auto fn = [&](std::optional<AnyBuffer> arg0, RemainingArgs args) {
      EXPECT_TRUE(arg0.has_value());
      EXPECT_EQ(args.size(), 0);
      return Error::Success();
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
      return Error::Success();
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
      return Error::Success();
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
      return Error::Success();
    };

    auto handler = Ffi::Bind().Ret<AnyBuffer>().OptionalRet<AnyBuffer>().To(fn);
    auto status = Invoke(Api(), *handler, call_frame);

    TF_ASSERT_OK(status);
  }

  {  // Remaining results after optional one.
    auto fn = [&](std::optional<Result<AnyBuffer>> ret0, RemainingRets rets) {
      EXPECT_TRUE(ret0.has_value());
      EXPECT_EQ(rets.size(), 0);
      return Error::Success();
    };

    auto handler = Ffi::Bind().OptionalRet<AnyBuffer>().RemainingRets().To(fn);
    auto status = Invoke(Api(), *handler, call_frame);

    TF_ASSERT_OK(status);
  }
}

TEST(FfiTest, AutoBinding) {
  static constexpr char kI32[] = "i32";

  auto handler = Ffi::BindTo(+[](AnyBuffer buffer, Attr<int32_t, kI32> foo) {
    EXPECT_EQ(*foo, 42);
    return Error::Success();
  });

  std::vector<float> storage(4, 0.0f);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(float));

  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert(kI32, 42);

  CallFrameBuilder builder(/*num_args=*/1, /*num_rets=*/0);
  builder.AddBufferArg(memory, PrimitiveType::F32, /*dims=*/{2, 2});
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto status = Invoke(Api(), *handler, call_frame);
  TF_ASSERT_OK(status);
}

TEST(FfiTest, AutoBindingResult) {
  auto handler =
      Ffi::BindTo(+[](Result<AnyBuffer> buffer) { return Error::Success(); });

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/1);
  builder.AddBufferRet(se::DeviceAddressBase(), PrimitiveType::F32,
                       /*dims=*/{});
  auto call_frame = builder.Build();

  auto status = Invoke(Api(), *handler, call_frame);
  TF_ASSERT_OK(status);
}

TEST(FfiTest, AutoBindingStructs) {
  auto handler = Ffi::BindTo(+[](PairOfI32AndF32 attrs) {
    EXPECT_EQ(attrs.i32, 42);
    EXPECT_EQ(attrs.f32, 42.0f);
    return Error::Success();
  });

  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("i32", 42);
  attrs.Insert("f32", 42.0f);

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto status = Invoke(Api(), *handler, call_frame);
  TF_ASSERT_OK(status);
}

TEST(FfiTest, AutoBindingDictionary) {
  auto handler = Ffi::BindTo(+[](Dictionary attrs) {
    EXPECT_TRUE(attrs.contains("i32"));
    EXPECT_TRUE(attrs.contains("f32"));

    EXPECT_TRUE(attrs.contains<int32_t>("i32"));
    EXPECT_TRUE(attrs.contains<float>("f32"));
    EXPECT_FALSE(attrs.contains<int64_t>("i32"));
    EXPECT_FALSE(attrs.contains<int64_t>("f32"));

    EXPECT_EQ(*attrs.get<int32_t>("i32"), 42);
    EXPECT_EQ(*attrs.get<float>("f32"), 42.0f);

    auto it = attrs.begin();
    EXPECT_EQ(*it, "f32");
    EXPECT_TRUE(attrs.isa<float>(it));
    EXPECT_EQ(*attrs.get<float>(it), 42.0f);

    EXPECT_EQ(*++it, "i32");
    EXPECT_TRUE(attrs.isa<int32_t>(it));
    EXPECT_EQ(*attrs.get<int32_t>(it), 42);

    EXPECT_EQ(++it, attrs.end());

    return Error::Success();
  });

  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("i32", 42);
  attrs.Insert("f32", 42.0f);

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto status = Invoke(Api(), *handler, call_frame);
  TF_ASSERT_OK(status);
}

TEST(FfiTest, VariantAttrDecoding) {
  using Integral = std::variant<int8_t, int16_t, int32_t, int64_t>;

  auto to_string = absl::Overload{
      [](int8_t i) { return absl::StrCat("i8: ", i); },
      [](int16_t i) { return absl::StrCat("i16: ", i); },
      [](int32_t i) { return absl::StrCat("i32: ", i); },
      [](int64_t i) { return absl::StrCat("i64: ", i); },
  };

  auto handler = Ffi::BindTo([&](Dictionary attrs) {
    EXPECT_TRUE(attrs.contains<Integral>("i32"));
    EXPECT_TRUE(attrs.contains<Integral>("i64"));

    Integral i32 = *attrs.get<Integral>("i32");
    EXPECT_EQ(i32.index(), 2);

    Integral i64 = *attrs.get<Integral>("i64");
    EXPECT_EQ(i64.index(), 3);

    EXPECT_EQ(std::visit(to_string, i32), "i32: 42");
    EXPECT_EQ(std::visit(to_string, i64), "i64: 42");

    return Error::Success();
  });

  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("i32", int32_t{42});
  attrs.Insert("i64", int64_t{42});

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto status = Invoke(Api(), *handler, call_frame);
  TF_ASSERT_OK(status);
}

// Use opaque struct to define a platform stream type just like platform
// stream for GPU backend (e.g. `CUstream_st`  and `cudaStream_t`).
struct TestStreamSt;
using TestStream = TestStreamSt*;

template <>
struct CtxBinding<TestStream> {
  using Ctx = PlatformStream<TestStream>;
};

TEST(FfiTest, BindingPlatformStreamInference) {
  // We only check that it compiles.
  (void)Ffi::BindTo(+[](TestStream stream) { return Error::Success(); });
}

TEST(FfiTest, ArrayAttr) {
  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("arr0", std::vector<int8_t>({1, 2, 3, 4}));
  attrs.Insert("arr1", std::vector<int16_t>({1, 2, 3, 4}));
  attrs.Insert("arr2", std::vector<int32_t>({1, 2, 3, 4}));
  attrs.Insert("arr3", std::vector<int64_t>({1, 2, 3, 4}));
  attrs.Insert("arr4", std::vector<uint8_t>({1, 2, 3, 4}));
  attrs.Insert("arr5", std::vector<uint16_t>({1, 2, 3, 4}));
  attrs.Insert("arr6", std::vector<uint32_t>({1, 2, 3, 4}));
  attrs.Insert("arr7", std::vector<uint64_t>({1, 2, 3, 4}));
  attrs.Insert("arr8", std::vector<float>({1, 2, 3, 4}));
  attrs.Insert("arr9", std::vector<double>({1, 2, 3, 4}));

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto fn = [&](auto arr0, auto arr1, auto arr2, auto arr3, auto arr4,
                auto arr5, auto arr6, auto arr7, auto arr8, auto arr9) {
    EXPECT_EQ(arr0, Span<const int8_t>({1, 2, 3, 4}));
    EXPECT_EQ(arr1, Span<const int16_t>({1, 2, 3, 4}));
    EXPECT_EQ(arr2, Span<const int32_t>({1, 2, 3, 4}));
    EXPECT_EQ(arr3, Span<const int64_t>({1, 2, 3, 4}));
    EXPECT_EQ(arr4, Span<const uint8_t>({1, 2, 3, 4}));
    EXPECT_EQ(arr5, Span<const uint16_t>({1, 2, 3, 4}));
    EXPECT_EQ(arr6, Span<const uint32_t>({1, 2, 3, 4}));
    EXPECT_EQ(arr7, Span<const uint64_t>({1, 2, 3, 4}));
    EXPECT_EQ(arr8, Span<const float>({1, 2, 3, 4}));
    EXPECT_EQ(arr9, Span<const double>({1, 2, 3, 4}));
    return Error::Success();
  };

  auto handler = Ffi::Bind()
                     .Attr<Span<const int8_t>>("arr0")
                     .Attr<Span<const int16_t>>("arr1")
                     .Attr<Span<const int32_t>>("arr2")
                     .Attr<Span<const int64_t>>("arr3")
                     .Attr<Span<const uint8_t>>("arr4")
                     .Attr<Span<const uint16_t>>("arr5")
                     .Attr<Span<const uint32_t>>("arr6")
                     .Attr<Span<const uint64_t>>("arr7")
                     .Attr<Span<const float>>("arr8")
                     .Attr<Span<const double>>("arr9")
                     .To(fn);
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

    ErrorOr<int32_t> i32 = dict.get<int32_t>("i32");
    ErrorOr<float> f32 = dict.get<float>("f32");
    ErrorOr<std::string_view> str = dict.get<std::string_view>("str");

    EXPECT_TRUE(i32.has_value());
    EXPECT_TRUE(f32.has_value());
    EXPECT_TRUE(str.has_value());

    if (i32.has_value()) {
      EXPECT_EQ(*i32, 42);
    }

    if (f32.has_value()) {
      EXPECT_EQ(*f32, 42.0f);
    }

    if (str.has_value()) {
      EXPECT_EQ(*str, "foo");
    }

    EXPECT_FALSE(dict.contains("i64"));
    EXPECT_FALSE(dict.get<int64_t>("i32").has_value());
    EXPECT_FALSE(dict.get<int64_t>("i64").has_value());

    return Error::Success();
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
    EXPECT_EQ(*options.get<int64_t>("i64"), 42);
    EXPECT_EQ(*options.get<std::string_view>("str"), "value");
    return Error::Success();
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

    ErrorOr<int32_t> i32 = dict0.get<int32_t>("i32");
    ErrorOr<float> f32 = dict1.get<float>("f32");

    EXPECT_TRUE(i32.has_value());
    EXPECT_TRUE(f32.has_value());

    if (i32.has_value()) {
      EXPECT_EQ(*i32, 42);
    }

    if (f32.has_value()) {
      EXPECT_EQ(*f32, 42.0f);
    }

    return Error::Success();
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

  auto fn = [&](std::string_view str, PairOfI32AndF32 i32_and_f32) {
    EXPECT_EQ(str, "foo");
    EXPECT_EQ(i32_and_f32.i32, 42);
    EXPECT_EQ(i32_and_f32.f32, 42.0f);
    return Error::Success();
  };

  auto handler = Ffi::Bind()
                     .Attr<std::string_view>("str")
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
    return Error::Success();
  };

  auto handler = Ffi::Bind().Attrs<PairOfI32AndF32>().To(fn);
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
    return Error::Success();
  };

  auto handler = Ffi::Bind().Attr<Pointer<std::string>>("ptr").To(fn);
  auto status = Invoke(Api(), *handler, call_frame);

  TF_ASSERT_OK(status);
}

TEST(FfiTest, EnumAttr) {
  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("i32_one", static_cast<std::underlying_type_t<Int32BasedEnum>>(
                              Int32BasedEnum::kOne));
  attrs.Insert("i32_two", static_cast<std::underlying_type_t<Int32BasedEnum>>(
                              Int32BasedEnum::kTwo));
  attrs.Insert("i64_one", static_cast<std::underlying_type_t<Int64BasedEnum>>(
                              Int64BasedEnum::kOne));
  attrs.Insert("i64_two", static_cast<std::underlying_type_t<Int64BasedEnum>>(
                              Int64BasedEnum::kTwo));

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto fn = [&](Int32BasedEnum i32_one, Int32BasedEnum i32_two,
                Int64BasedEnum i64_one, Int64BasedEnum i64_two) {
    EXPECT_EQ(i32_one, Int32BasedEnum::kOne);
    EXPECT_EQ(i32_two, Int32BasedEnum::kTwo);
    EXPECT_EQ(i64_one, Int64BasedEnum::kOne);
    EXPECT_EQ(i64_two, Int64BasedEnum::kTwo);
    return Error::Success();
  };

  auto handler = Ffi::Bind()
                     .Attr<Int32BasedEnum>("i32_one")
                     .Attr<Int32BasedEnum>("i32_two")
                     .Attr<Int64BasedEnum>("i64_one")
                     .Attr<Int64BasedEnum>("i64_two")
                     .To(fn);

  auto status = Invoke(Api(), *handler, call_frame);

  TF_ASSERT_OK(status);
}

TEST(FfiTest, WrongEnumAttrType) {
  AttributesMap dict;
  dict.try_emplace("i32", 42);

  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("i32_enum1", dict);
  attrs.Insert("i32_enum0", 42u);

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto fn = [](Int32BasedEnum, Int32BasedEnum) { return Error::Success(); };

  auto handler = Ffi::Bind()
                     .Attr<Int32BasedEnum>("i32_enum0")
                     .Attr<Int32BasedEnum>("i32_enum1")
                     .To(fn);

  auto status = Invoke(Api(), *handler, call_frame);

  EXPECT_TRUE(absl::StrContains(
      status.message(),
      "Failed to decode all FFI handler operands (bad operands at: 0, 1)"))
      << "status.message():\n"
      << status.message() << "\n";

  EXPECT_TRUE(absl::StrContains(status.message(),
                                "Wrong scalar data type: expected S32 but got"))
      << "status.message():\n"
      << status.message() << "\n";

  EXPECT_TRUE(absl::StrContains(
      status.message(),
      "Wrong attribute type: expected scalar but got dictionary"))
      << "status.message():\n"
      << status.message() << "\n";
}

struct MyDataWithAutoTypeId {
  static TypeId id;
  std::string value;
};

struct MyDataWithExplicitTypeId {
  static TypeId id;
  int64_t value;
};

// Rely on XLA to assign unique type id for the type.
TypeId MyDataWithAutoTypeId::id = XLA_FFI_UNKNOWN_TYPE_ID;
static constexpr auto kMyDataWithAutoTypeIdTypeInfo =
    MakeTypeInfo<MyDataWithAutoTypeId>();

// Test that XLA FFI macro works.
XLA_FFI_DECLARE_TYPE_ID_SYMBOL(my_data_type_id);
XLA_FFI_DECLARE_TYPE_INFO_SYMBOL(my_data_type_info);

extern "C" XLA_FFI_TypeId* my_data_type_id() {
  return &MyDataWithAutoTypeId::id;
}

extern "C" const XLA_FFI_TypeInfo* my_data_type_info() {
  return &kMyDataWithAutoTypeIdTypeInfo;
}

XLA_FFI_REGISTER_TYPE(GetXlaFfiApi(), "my_data_auto", my_data_type_id(),
                      my_data_type_info());

// Provide explicit type id and rely on XLA to check that it's unique.
TypeId MyDataWithExplicitTypeId::id = {42};
static constexpr auto kMyDataWithExplicitTypeIdTypeInfo =
    MakeTypeInfo<MyDataWithExplicitTypeId>();

XLA_FFI_REGISTER_TYPE(GetXlaFfiApi(), "my_data_explicit",
                      &MyDataWithExplicitTypeId::id,
                      &kMyDataWithExplicitTypeIdTypeInfo);

TEST(FfiTest, UserData) {
  MyDataWithAutoTypeId data0{"foo"};
  MyDataWithExplicitTypeId data1{42};

  EXPECT_GE(MyDataWithAutoTypeId::id.type_id, 0);
  EXPECT_EQ(MyDataWithExplicitTypeId::id.type_id, 42);

  ExecutionContext execution_context;
  TF_ASSERT_OK(execution_context.Insert(
      TypeRegistry::TypeId(MyDataWithAutoTypeId::id.type_id), &data0));
  TF_ASSERT_OK(execution_context.Insert(
      TypeRegistry::TypeId(MyDataWithExplicitTypeId::id.type_id), &data1));

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  auto call_frame = builder.Build();

  auto fn = [&](MyDataWithAutoTypeId* data0, MyDataWithExplicitTypeId* data1) {
    EXPECT_EQ(data0->value, "foo");
    EXPECT_EQ(data1->value, 42);
    return Error::Success();
  };

  auto handler = Ffi::Bind()
                     .Ctx<UserData<MyDataWithAutoTypeId>>()
                     .Ctx<UserData<MyDataWithExplicitTypeId>>()
                     .To(fn);

  InvokeContext context;
  context.execution_context = &execution_context;

  auto status = Invoke(Api(), *handler, call_frame, context);

  TF_ASSERT_OK(status);
}

struct MyState {
  static TypeId id;
  static TypeInfo info;

  explicit MyState(int32_t value) : value(value) {}
  int32_t value;
};

TypeId MyState::id = {};  // zero-initialize type id
TypeInfo MyState::info = MakeTypeInfo<MyState>();

XLA_FFI_REGISTER_TYPE(GetXlaFfiApi(), "state", &MyState::id, &MyState::info);

TEST(FfiTest, StatefulHandler) {
  std::array<ExecutionState, 3> state;

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  auto call_frame = builder.Build();

  InvokeContext context;
  context.state_context = {&state[0], &state[1], &state[2]};

  auto instantiate =
      Ffi::BindInstantiate().To([]() -> ErrorOr<std::unique_ptr<MyState>> {
        return std::make_unique<MyState>(42);
      });

  auto prepare =
      Ffi::BindPrepare().To([]() -> ErrorOr<std::unique_ptr<MyState>> {
        return std::make_unique<MyState>(43);
      });

  auto initialize =
      Ffi::BindInitialize().To([]() -> ErrorOr<std::unique_ptr<MyState>> {
        return std::make_unique<MyState>(44);
      });

  // FFI execute handler that uses state created by all the handlers.
  auto execute = Ffi::Bind()
                     .Ctx<State<MyState>>()
                     .Ctx<Prepared<MyState>>()
                     .Ctx<Initialized<MyState>>()
                     .To([](MyState* s0, MyState* s1, MyState* s2) {
                       EXPECT_EQ(s0->value, 42);
                       EXPECT_EQ(s1->value, 43);
                       EXPECT_EQ(s2->value, 44);
                       return Error::Success();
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

TEST(FfiTest, ScratchAllocator) {
  static void* kAddr = reinterpret_cast<void*>(0xDEADBEEF);

  // A test only memory allocator that returns a fixed memory address.
  struct TestDeviceMemoryAllocator final : public se::DeviceAddressAllocator {
    size_t count;

    TestDeviceMemoryAllocator()
        : se::DeviceAddressAllocator(nullptr), count(0) {}

    absl::StatusOr<se::ScopedDeviceAddress<uint8_t>> Allocate(int,
                                                              uint64_t size,
                                                              bool,
                                                              int64_t) final {
      count++;
      return se::ScopedDeviceAddress<uint8_t>(
          se::DeviceAddressBase(kAddr, size), 0, this);
    }

    absl::Status Deallocate(int, se::DeviceAddressBase mem) final {
      count--;
      EXPECT_EQ(mem.opaque(), kAddr);
      return absl::OkStatus();
    }

    absl::StatusOr<se::Stream*> GetStream(int) final {
      return absl::UnimplementedError("Not implemented");
    }
  };

  auto fn = [&](ScratchAllocator scratch_allocator) {
    auto mem = scratch_allocator.Allocate(1024);
    EXPECT_EQ(*mem, kAddr);
    return Error::Success();
  };

  TestDeviceMemoryAllocator allocator;

  auto handler = Ffi::Bind().Ctx<ScratchAllocator>().To(fn);

  CallFrame call_frame =
      CallFrameBuilder(/*num_args=*/0, /*num_rets=*/0).Build();

  InvokeContext context;
  context.backend_context = InvokeContext::GpuContext{nullptr, &allocator};

  auto status = Invoke(Api(), *handler, call_frame, context);

  TF_ASSERT_OK(status);
  EXPECT_EQ(allocator.count, 0);
}

TEST(FfiTest, ScratchAllocatorUnimplemented) {
  auto fn = [&](ScratchAllocator scratch_allocator) {
    auto mem = scratch_allocator.Allocate(1024);
    EXPECT_FALSE(mem.has_value());
    return Error::Success();
  };
  auto handler = Ffi::Bind().Ctx<ScratchAllocator>().To(fn);
  CallFrame call_frame =
      CallFrameBuilder(/*num_args=*/0, /*num_rets=*/0).Build();
  auto status = Invoke(Api(), *handler, call_frame);
  TF_ASSERT_OK(status);
}

TEST(FfiTest, ThreadPool) {
  tsl::thread::ThreadPool pool(tsl::Env::Default(), "ffi-test", 2);
  Eigen::ThreadPoolDevice device(pool.AsEigenThreadPool(), pool.NumThreads());

  auto fn = [&](ThreadPool thread_pool) {
    // Check that we can get the size of the underlying thread pool.
    if (thread_pool.num_threads() != 2) {
      return Error::Internal("Wrong number of threads");
    }

    // Use a pair of blocking counters to check that scheduled task was executed
    // on a thread pool (it would deadlock if executed inline).
    absl::BlockingCounter prepare(1);
    absl::BlockingCounter execute(1);

    thread_pool.Schedule([&] {
      prepare.Wait();
      execute.DecrementCount();
    });

    prepare.DecrementCount();
    execute.Wait();

    return Error::Success();
  };

  auto handler = Ffi::Bind().Ctx<ThreadPool>().To(fn);
  CallFrame call_frame =
      CallFrameBuilder(/*num_args=*/0, /*num_rets=*/0).Build();

  InvokeContext context;
  context.backend_context = InvokeContext::CpuContext{&device};

  auto status = Invoke(Api(), *handler, call_frame, context);
  TF_ASSERT_OK(status);
}

TEST(FfiTest, AsyncHandler) {
  tsl::thread::ThreadPool pool(tsl::Env::Default(), "ffi-test", 2);
  Eigen::ThreadPoolDevice device(pool.AsEigenThreadPool(), pool.NumThreads());

  int32_t value = 0;

  // Handler completes execution asynchronously on a given thread pool.
  auto fn = [&](ThreadPool thread_pool) -> Future {
    Promise promise;
    Future future(promise);

    thread_pool.Schedule([&, promise = std::move(promise)]() mutable {
      value = 42;
      promise.SetAvailable();
    });

    return future;
  };

  auto handler = Ffi::Bind().Ctx<ThreadPool>().To(fn);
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
  auto handler =
      Ffi::BindInstantiate().To([]() -> ErrorOr<std::unique_ptr<MyState>> {
        return std::make_unique<MyState>(42);
      });

  absl::StatusOr<XLA_FFI_Metadata> maybe_metadata =
      GetMetadata(GetXlaFfiApi(), *handler);
  EXPECT_TRUE(maybe_metadata.ok());

  XLA_FFI_Metadata metadata = maybe_metadata.value();
  EXPECT_EQ(metadata.api_version.major_version, XLA_FFI_API_MAJOR);
  EXPECT_EQ(metadata.api_version.minor_version, XLA_FFI_API_MINOR);
  EXPECT_EQ(metadata.traits, 0);
  EXPECT_EQ(metadata.state_type_id.type_id, MyState::id.type_id);
}

TEST(FfiTest, MetadataTraits) {
  auto handler = Ffi::BindTo([]() { return Error::Success(); },
                             {Traits::kCmdBufferCompatible});

  absl::StatusOr<XLA_FFI_Metadata> maybe_metadata =
      GetMetadata(GetXlaFfiApi(), *handler);
  EXPECT_TRUE(maybe_metadata.ok());

  XLA_FFI_Metadata metadata = maybe_metadata.value();
  EXPECT_EQ(metadata.api_version.major_version, XLA_FFI_API_MAJOR);
  EXPECT_EQ(metadata.api_version.minor_version, XLA_FFI_API_MINOR);
  EXPECT_EQ(metadata.traits, XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE);
  EXPECT_EQ(metadata.state_type_id.type_id, XLA_FFI_UNKNOWN_TYPE_ID.type_id);
}

// Test that we can automatically generate FFI handler type signature from a C++
// function declaration.
static Error BufferR2F32Function(BufferR2<F32> buffer) {
  EXPECT_EQ(buffer.dimensions().size(), 2);
  return Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(BufferR2F32Handler, BufferR2F32Function);

TEST(FfiTest, DefineAutoSymbol) {
  std::vector<float> storage(4, 0.0f);
  se::DeviceAddressBase memory(storage.data(), 4 * sizeof(float));

  CallFrameBuilder builder(/*num_args=*/1, /*num_rets=*/0);
  builder.AddBufferArg(memory, PrimitiveType::F32, /*dims=*/{2, 2});
  auto call_frame = builder.Build();

  auto status = Invoke(Api(), BufferR2F32Handler, call_frame);

  TF_ASSERT_OK(status);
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
    return Error::Success();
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
                       return Error::Success();
                     });

  for (auto _ : state) {
    CHECK_OK(Invoke(Api(), *handler, call_frame));
  }
}

BENCHMARK(BM_AnyBufferArgX4);

//===----------------------------------------------------------------------===//
// BM_AsyncAnyBufferArgX1
//===----------------------------------------------------------------------===//

void BM_AsyncAnyBufferArgX1(benchmark::State& state) {
  auto call_frame = WithBufferArgs(1).Build();

  auto handler = Ffi::Bind().Arg<AnyBuffer>().To([](auto buffer) {
    benchmark::DoNotOptimize(buffer);
    Promise promise;
    promise.SetAvailable();
    return Future(promise);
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
    return Error::Success();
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
                       return Error::Success();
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
                       return Error::Success();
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
  using Variant = std::variant<BufferR4<BF16>, BufferR4<F32>>;

  auto handler = Ffi::Bind().Arg<Variant>().To([](auto buffer) {
    benchmark::DoNotOptimize(buffer);
    return Error::Success();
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
    return Error::Success();
  });

  for (auto _ : state) {
    CHECK_OK(Invoke(Api(), *handler, call_frame));
  }
}

BENCHMARK(BM_TupleOfI32Attrs);

//===----------------------------------------------------------------------===//
// BM_EnumAttrs
//===----------------------------------------------------------------------===//

static Error EnumAttrsFunction(Enum0 e0, Enum1 e1, Enum2 e2, Enum3 e3,
                               Enum4 e4) {
  benchmark::DoNotOptimize(e0);
  benchmark::DoNotOptimize(e1);
  benchmark::DoNotOptimize(e2);
  benchmark::DoNotOptimize(e3);
  benchmark::DoNotOptimize(e4);
  return Error::Success();
}

template <typename F>
void BM_EnumAttrsImpl(benchmark::State& state, F&& f) {
  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("e0", int32_t{0});
  attrs.Insert("e1", int32_t{0});
  attrs.Insert("e2", int32_t{0});
  attrs.Insert("e3", int32_t{0});
  attrs.Insert("e4", int32_t{0});

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto handler = Ffi::Bind()
                     .Attr<Enum0>("e0")
                     .Attr<Enum1>("e1")
                     .Attr<Enum2>("e2")
                     .Attr<Enum3>("e3")
                     .Attr<Enum4>("e4")
                     .To(std::forward<F>(f));

  for (auto _ : state) {
    CHECK_OK(Invoke(Api(), *handler, call_frame));
  }
}

static void BM_EnumAttrs(benchmark::State& state) {
  BM_EnumAttrsImpl(state, [](Enum0 e0, Enum1 e1, Enum2 e2, Enum3 e3, Enum4 e4) {
    return EnumAttrsFunction(e0, e1, e2, e3, e4);
  });
}

static void BM_EnumAttrsFunction(benchmark::State& state) {
  BM_EnumAttrsImpl(state, EnumAttrsFunction);
}

static void BM_EnumAttrsFunctionWrapper(benchmark::State& state) {
  BM_EnumAttrsImpl(state, Ffi::Wrapper<EnumAttrsFunction>());
}

BENCHMARK(BM_EnumAttrs);
BENCHMARK(BM_EnumAttrsFunction);
BENCHMARK(BM_EnumAttrsFunctionWrapper);

//===----------------------------------------------------------------------===//
// BM_VariantAttr
//===----------------------------------------------------------------------===//

void BM_VariantAttr(benchmark::State& state) {
  using Integral = std::variant<int8_t, int16_t, int32_t, int64_t>;

  CallFrameBuilder::AttributesBuilder attrs;
  attrs.Insert("i32", int32_t{0});
  attrs.Insert("i64", int64_t{0});

  CallFrameBuilder builder(/*num_args=*/0, /*num_rets=*/0);
  builder.AddAttributes(attrs.Build());
  auto call_frame = builder.Build();

  auto handler = Ffi::Bind().Attr<Integral>("i32").Attr<Integral>("i64").To(
      [](Integral i32, Integral i64) {
        benchmark::DoNotOptimize(i32);
        benchmark::DoNotOptimize(i64);
        return Error::Success();
      });

  for (auto _ : state) {
    CHECK_OK(Invoke(Api(), *handler, call_frame));
  }
}

BENCHMARK(BM_VariantAttr);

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

  CHECK(Match("buffer", buffer, pattern).has_value());
  for (auto _ : state) {
    ErrorOr<BufferR4<F32>> matched = Match("buffer", buffer, pattern);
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

  CHECK(Verify("buffer", buffer, m::Buffer().Like(buffer)).success());
  for (auto _ : state) {
    auto pattern = m::Buffer().Like(buffer);
    benchmark::DoNotOptimize(pattern);
    Error error = Verify("buffer", buffer, pattern);
    benchmark::DoNotOptimize(error);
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

  CHECK(Match("buffer", buffer, m::Buffer<F32>().WithDims(1, 1, 1, 1))
            .has_value());
  for (auto _ : state) {
    auto pattern = m::Buffer<F32>().WithDims(1, 1, 1, 1);
    benchmark::DoNotOptimize(pattern);
    ErrorOr<BufferR4<F32>> matched = Match("buffer", buffer, pattern);
    benchmark::DoNotOptimize(matched);
  }
}

BENCHMARK(BM_MatchAnyBuffer);

}  // namespace xla::ffi
