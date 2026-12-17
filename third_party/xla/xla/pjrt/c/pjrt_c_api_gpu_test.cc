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

#include "xla/pjrt/c/pjrt_c_api_gpu.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/client/client_library.h"
#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/ffi.h"
#include "xla/ffi/execution_context.h"
#include "xla/ffi/ffi_api.h"
#include "xla/ffi/type_registry.h"
#include "xla/future.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_ffi_extension.h"
#include "xla/pjrt/c/pjrt_c_api_gpu_extension.h"
#include "xla/pjrt/c/pjrt_c_api_gpu_internal.h"
#include "xla/pjrt/c/pjrt_c_api_helpers.h"
#include "xla/pjrt/c/pjrt_c_api_layouts_extension.h"
#include "xla/pjrt/c/pjrt_c_api_raw_buffer_extension.h"
#include "xla/pjrt/c/pjrt_c_api_raw_buffer_external.h"
#include "xla/pjrt/c/pjrt_c_api_status_utils.h"
#include "xla/pjrt/c/pjrt_c_api_test.h"
#include "xla/pjrt/c/pjrt_c_api_test_base.h"
#include "xla/pjrt/c/pjrt_c_api_wrapper_impl.h"
#include "xla/pjrt/distributed/in_memory_key_value_store.h"
#include "xla/pjrt/gpu/se_gpu_pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/se/pjrt_stream_executor_client.h"
#include "xla/service/custom_call_target_registry.h"
#include "xla/service/device_assignment.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/gpu/gpu_init.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/statusor.h"
#include "tsl/platform/mem.h"

namespace pjrt {
namespace {

std::string GetErrorMessage(PJRT_Error* error, const PJRT_Api* api) {
  if (error == nullptr) {
    return "";
  }
  PJRT_Error_Message_Args message_args;
  message_args.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
  message_args.extension_start = nullptr;
  message_args.error = error;
  api->PJRT_Error_Message(&message_args);
  return std::string(message_args.message, message_args.message_size);
}

using ::testing::Contains;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;
using ::testing::IsNull;
using ::testing::Pair;
using ::testing::VariantWith;

#ifdef TENSORFLOW_USE_ROCM
const bool kUnused = (RegisterPjRtCApiTestFactory([]() { return GetPjrtApi(); },
                                                  /*platform_name=*/"rocm"),
                      true);
#elif defined(TENSORFLOW_USE_SYCL)
const bool kUnused = (RegisterPjRtCApiTestFactory([]() { return GetPjrtApi(); },
                                                  /*platform_name=*/"oneapi"),
                      true);
#else   // TENSORFLOW_USE_ROCM
const bool kUnused = (RegisterPjRtCApiTestFactory([]() { return GetPjrtApi(); },
                                                  /*platform_name=*/"cuda"),
                      true);
#endif  // TENSORFLOW_USE_ROCM

class PjrtCApiGpuTest : public PjrtCApiTestBase {
 public:
  PjrtCApiGpuTest() : PjrtCApiTestBase(GetPjrtApi()) {}
};

TEST_F(PjrtCApiGpuTest, CreateViewOfDeviceBuffer) {
  // Prepares a device memory ptr on GPU.
  auto [buffer, buffer_future] = create_iota_buffer();
  CHECK_OK(buffer_future.Await());
  PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args device_buffer_ptr_args;
  device_buffer_ptr_args.struct_size =
      PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args_STRUCT_SIZE;
  device_buffer_ptr_args.extension_start = nullptr;
  device_buffer_ptr_args.buffer = buffer.get();
  PJRT_Error* device_buffer_ptr_error =
      api_->PJRT_Buffer_OpaqueDeviceMemoryDataPointer(&device_buffer_ptr_args);
  ASSERT_EQ(device_buffer_ptr_error, nullptr);
  // Looks up a device.
  PJRT_Buffer_Device_Args device_args = PJRT_Buffer_Device_Args{
      /*struct_size=*/PJRT_Buffer_Device_Args_STRUCT_SIZE,
      /*extension_start=*/nullptr,
      /*buffer=*/buffer.get(),
  };
  PJRT_Error* device_error = api_->PJRT_Buffer_Device(&device_args);
  ASSERT_EQ(device_error, nullptr);

  // Prepares PJRT_Client_CreateViewOfDeviceBuffer_Args.
  PJRT_Client_CreateViewOfDeviceBuffer_Args create_view_args;
  create_view_args.struct_size =
      PJRT_Client_CreateViewOfDeviceBuffer_Args_STRUCT_SIZE;
  create_view_args.extension_start = nullptr;
  create_view_args.client = client_;
  create_view_args.device_buffer_ptr = device_buffer_ptr_args.device_memory_ptr;
  xla::Shape shape = xla::ShapeUtil::MakeShape(xla::S32, {4});
  create_view_args.dims = shape.dimensions().data();
  create_view_args.num_dims = shape.dimensions().size();
  create_view_args.element_type =
      pjrt::ConvertToPjRtBufferType(shape.element_type());
  pjrt::BufferMemoryLayoutData c_layout_data;
  TF_ASSERT_OK_AND_ASSIGN(
      c_layout_data, pjrt::ConvertToBufferMemoryLayoutData(shape.layout()));
  create_view_args.layout = &(c_layout_data.c_layout);
  create_view_args.device = device_args.device;
  create_view_args.memory = nullptr;
  create_view_args.is_mutable = false;
  std::function<void()> on_delete_callback = []() mutable {};
  create_view_args.on_delete_callback_arg =
      new std::function(on_delete_callback);
  create_view_args.on_delete_callback = [](void* device_buffer_ptr,
                                           void* user_arg) {
    auto c_func = reinterpret_cast<std::function<void()>*>(user_arg);
    (*c_func)();
    delete c_func;
  };
  create_view_args.stream = reinterpret_cast<intptr_t>(nullptr);

  PJRT_Error* error =
      api_->PJRT_Client_CreateViewOfDeviceBuffer(&create_view_args);

  ASSERT_EQ(error, nullptr);
  std::unique_ptr<PJRT_Buffer, ::pjrt::PJRT_BufferDeleter> view_buffer(
      create_view_args.buffer, ::pjrt::MakeBufferDeleter(api_));

  // Transfers view_buffer to host to verify.
  PJRT_Buffer_ToHostBuffer_Args to_host_args;
  to_host_args.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
  to_host_args.extension_start = nullptr;
  to_host_args.src = view_buffer.get();
  xla::Shape host_shape = xla::ShapeUtil::MakeShape(xla::F32, {4});
  auto literal = std::make_shared<xla::Literal>(host_shape);
  to_host_args.host_layout = nullptr;
  to_host_args.dst = literal->untyped_data();
  to_host_args.dst_size = xla::ShapeUtil::ByteSizeOfElements(host_shape);
  to_host_args.event = nullptr;

  PJRT_Error* to_host_error = api_->PJRT_Buffer_ToHostBuffer(&to_host_args);

  ASSERT_EQ(to_host_error, nullptr);
  xla::Future<> transfer_to_host =
      ::pjrt::ConvertCEventToCppFuture(to_host_args.event, api_);
  CHECK_OK(transfer_to_host.Await());
  ASSERT_EQ(literal->data<float>().size(), 4);
  std::vector<float> float_data(4);
  absl::c_iota(float_data, 41.0f);
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<float>(float_data), *literal));
}

TEST_F(PjrtCApiGpuTest, DeviceGetAttributesIncludesDmaBufSupported) {
  ASSERT_GE(client_->addressable_devices.size(), 1);
  PJRT_Device_GetAttributes_Args args;
  args.struct_size = PJRT_Device_GetAttributes_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.device = client_->addressable_devices[0];
  PJRT_Error* const error = api_->PJRT_Device_GetAttributes(&args);
  ASSERT_THAT(error, IsNull()) << GetErrorMessage(error, api_);
  absl::Cleanup delete_attrs = [&] {
    args.attributes_deleter(args.device_attributes);
  };

  absl::flat_hash_map<std::string, xla::PjRtValueType> attributes =
      ConvertFromPjRtNamedValueList(args.attributes, args.num_attributes);
  const auto it = attributes.find("dma_buf_supported");
  ASSERT_NE(it, attributes.end());
  EXPECT_NE(std::get_if<bool>(&it->second), nullptr);
}

class PjrtCApiGpuTransferManagerTest : public PjrtCApiGpuTest {
 public:
  ~PjrtCApiGpuTransferManagerTest() override {
    transfer_manager_.reset(nullptr);
  }
  void CreateTransferManager(const xla::Shape& host_shape) {
    transfer_manager_ = create_transfer_manager(host_shape);
  }

  std::unique_ptr<PJRT_AsyncHostToDeviceTransferManager,
                  PJRT_AsyncHostToDeviceTransferManagerDeleter>
      transfer_manager_;
};

class PjrtCApiGpuBufferTest : public PjrtCApiGpuTest {
 public:
  PjrtCApiGpuBufferTest() : PjrtCApiGpuTest() { buffer_ = create_buffer(); }

  ~PjrtCApiGpuBufferTest() override {
    // buffer_ must be destroyed before the client is destroyed or else the
    // unique_ptr for buffer_ will go out of scope causing heap-use-after-free
    // error.
    buffer_.reset(nullptr);
  }

  std::unique_ptr<PJRT_Buffer, PJRT_BufferDeleter> buffer_;
};

TEST_F(PjrtCApiGpuBufferTest, CopyRawToHost) {
  auto [buffer, buffer_future] = create_iota_buffer();
  CHECK_OK(buffer_future.Await());

  size_t size = buffer_->buffer->GetOnDeviceSizeInBytes().value();
  PJRT_Buffer_CopyRawToHost_Args args;
  args.struct_size = PJRT_Buffer_CopyRawToHost_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.buffer = buffer.get();
  args.dst = tsl::port::AlignedMalloc(
      size, static_cast<std::align_val_t>(tsl::Allocator::kAllocatorAlignment));
  args.offset = 0;
  args.transfer_size = size;
  PJRT_Error* error = api_->PJRT_Buffer_CopyRawToHost(&args);
  ASSERT_THAT(error, IsNull());
  xla::Future<> copy_to_host_event = ConvertCEventToCppFuture(args.event, api_);
  TF_EXPECT_OK(copy_to_host_event.Await());
  EXPECT_EQ(*(static_cast<float*>(args.dst)), 41);
  tsl::port::AlignedSizedFree(
      args.dst, size,
      static_cast<std::align_val_t>(tsl::Allocator::kAllocatorAlignment));
}

TEST_F(PjrtCApiGpuBufferTest, CopyRawToHostWithInvalidOffset) {
  size_t size = buffer_->buffer->GetOnDeviceSizeInBytes().value();
  PJRT_Buffer_CopyRawToHost_Args args;
  args.struct_size = PJRT_Buffer_CopyRawToHost_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.buffer = buffer_.get();
  args.dst = tsl::port::AlignedMalloc(
      size, static_cast<std::align_val_t>(tsl::Allocator::kAllocatorAlignment));
  args.offset = size + 1;  // offset is invalid
  args.transfer_size = size;
  PJRT_Error* error = api_->PJRT_Buffer_CopyRawToHost(&args);
  ASSERT_EQ(error, nullptr);
  xla::Future<> copy_to_host_event = ConvertCEventToCppFuture(args.event, api_);
  absl::Status status = copy_to_host_event.Await();
  std::string expected_message = absl::StrFormat(
      "Copy raw buffer called on buffer size %lld with "
      "invalid offset %lld, transfer size %lld",
      size, args.offset, args.transfer_size);
  EXPECT_THAT(status, absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                             HasSubstr(expected_message)));
  free(args.dst);
}

// TODO(b/399495406): Add tests for other GPU Executable behaviors.
class PjrtCApiGpuExecutableTest : public PjrtCApiGpuTest {
 protected:
  std::unique_ptr<PJRT_LoadedExecutable, PJRT_LoadedExecutableDeleter>
      executable_;

  PjrtCApiGpuExecutableTest() {
    executable_ = create_executable(api_, client_);
  }

  ~PjrtCApiGpuExecutableTest() override { executable_.reset(); }
};

class PjrtCApiGpuRawBufferTest : public PjrtCApiGpuTest {
 protected:
  void SetUp() override {
    extension_ = pjrt::FindExtension<PJRT_RawBuffer_Extension>(
        api_, PJRT_Extension_Type::PJRT_Extension_Type_RawBuffer);
    ASSERT_NE(extension_, nullptr);
  }

  ~PjrtCApiGpuRawBufferTest() override {
    for (PJRT_RawBuffer* raw_buffer : raw_buffers_) {
      PjRtCApiRawBuffer_Destroy(api_, extension_, raw_buffer);
    }
  }

  // Returns a raw alias of `buffer`. The fixture destroys the alias.
  absl::StatusOr<PJRT_RawBuffer*> CreateRawAlias(PJRT_Buffer* buffer) {
    absl::StatusOr<PJRT_RawBuffer*> raw_buffer =
        PjRtCApiBuffer_CreateRawAliasOfBuffer(api_, extension_, buffer);
    if (raw_buffer.ok()) {
      raw_buffers_.push_back(*raw_buffer);
    }
    return raw_buffer;
  }

  PJRT_RawBuffer_Extension* extension_ = nullptr;
  std::vector<PJRT_RawBuffer*> raw_buffers_;
};

TEST_F(PjrtCApiGpuRawBufferTest, GetOnDeviceSizeInBytes) {
  std::vector<float> float_data(256);
  absl::c_iota(float_data, 41.0f);
  xla::Shape shape = xla::ShapeUtil::MakeShape(xla::F32, {256});
  auto [buffer, buffer_future] = create_buffer_from_data(float_data, shape);
  ASSERT_OK(buffer_future.Await());
  ASSERT_OK_AND_ASSIGN(PJRT_RawBuffer * raw_buffer,
                       CreateRawAlias(buffer.get()));

  EXPECT_EQ(
      PjRtCApiRawBuffer_GetOnDeviceSizeInBytes(api_, extension_, raw_buffer),
      float_data.size() * sizeof(float));
}

TEST_F(PjrtCApiGpuRawBufferTest, GetMemorySpace) {
  auto [buffer, buffer_future] = create_iota_buffer();
  ASSERT_OK(buffer_future.Await());
  ASSERT_OK_AND_ASSIGN(PJRT_RawBuffer * raw_buffer,
                       CreateRawAlias(buffer.get()));

  EXPECT_NE(PjRtCApiRawBuffer_GetMemorySpace(api_, extension_, raw_buffer),
            nullptr);
}

TEST_F(PjrtCApiGpuRawBufferTest, CopyToAndFromDevice) {
  std::vector<float> float_data(1024);
  absl::c_iota(float_data, 41.0f);
  xla::Shape shape = xla::ShapeUtil::MakeShape(xla::F32, {1024});
  auto [buffer, buffer_future] = create_buffer_from_data(float_data, shape);
  ASSERT_OK(buffer_future.Await());
  ASSERT_OK_AND_ASSIGN(PJRT_RawBuffer * raw_buffer,
                       CreateRawAlias(buffer.get()));

  // Overwrites elements [256, 512) and reads back two ranges.
  constexpr int64_t kChunkElements = 256;
  constexpr int64_t kChunkBytes = kChunkElements * sizeof(float);
  std::vector<float> src(kChunkElements);
  absl::c_iota(src, 2000.0f);
  std::vector<float> overwritten(kChunkElements);
  std::vector<float> untouched(kChunkElements);
  EXPECT_OK(PjRtCApiRawBuffer_CopyRawHostToDevice(
                api_, extension_, raw_buffer, src.data(),
                /*offset=*/kChunkBytes, kChunkBytes)
                .Await());
  EXPECT_OK(PjRtCApiRawBuffer_CopyRawDeviceToHost(
                api_, extension_, raw_buffer, overwritten.data(),
                /*offset=*/kChunkBytes, kChunkBytes)
                .Await());
  EXPECT_OK(PjRtCApiRawBuffer_CopyRawDeviceToHost(
                api_, extension_, raw_buffer, untouched.data(),
                /*offset=*/3 * kChunkBytes, kChunkBytes)
                .Await());

  EXPECT_EQ(overwritten, src);
  EXPECT_THAT(untouched,
              ElementsAreArray(float_data.begin() + 3 * kChunkElements,
                               float_data.end()));
}

// A view of device memory that the client did not allocate is how a caller
// hands another framework's GPU tensor to PJRT.
TEST_F(PjrtCApiGpuRawBufferTest, CopyFromViewOfDeviceBuffer) {
  auto [buffer, buffer_future] = create_iota_buffer();
  ASSERT_OK(buffer_future.Await());
  PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args device_buffer_ptr_args;
  device_buffer_ptr_args.struct_size =
      PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args_STRUCT_SIZE;
  device_buffer_ptr_args.extension_start = nullptr;
  device_buffer_ptr_args.buffer = buffer.get();
  ASSERT_THAT(
      api_->PJRT_Buffer_OpaqueDeviceMemoryDataPointer(&device_buffer_ptr_args),
      IsNull());
  PJRT_Buffer_Device_Args device_args;
  device_args.struct_size = PJRT_Buffer_Device_Args_STRUCT_SIZE;
  device_args.extension_start = nullptr;
  device_args.buffer = buffer.get();
  ASSERT_THAT(api_->PJRT_Buffer_Device(&device_args), IsNull());

  xla::Shape shape = xla::ShapeUtil::MakeShape(xla::F32, {4});
  pjrt::BufferMemoryLayoutData c_layout_data;
  ASSERT_OK_AND_ASSIGN(c_layout_data,
                       pjrt::ConvertToBufferMemoryLayoutData(shape.layout()));
  PJRT_Client_CreateViewOfDeviceBuffer_Args create_view_args;
  create_view_args.struct_size =
      PJRT_Client_CreateViewOfDeviceBuffer_Args_STRUCT_SIZE;
  create_view_args.extension_start = nullptr;
  create_view_args.client = client_;
  create_view_args.device_buffer_ptr = device_buffer_ptr_args.device_memory_ptr;
  create_view_args.dims = shape.dimensions().data();
  create_view_args.num_dims = shape.dimensions().size();
  create_view_args.element_type =
      pjrt::ConvertToPjRtBufferType(shape.element_type());
  create_view_args.layout = &(c_layout_data.c_layout);
  create_view_args.device = device_args.device;
  create_view_args.memory = nullptr;
  create_view_args.is_mutable = false;
  create_view_args.on_delete_callback = nullptr;
  create_view_args.on_delete_callback_arg = nullptr;
  create_view_args.stream = reinterpret_cast<intptr_t>(nullptr);
  ASSERT_THAT(api_->PJRT_Client_CreateViewOfDeviceBuffer(&create_view_args),
              IsNull());
  std::unique_ptr<PJRT_Buffer, ::pjrt::PJRT_BufferDeleter> view_buffer(
      create_view_args.buffer, ::pjrt::MakeBufferDeleter(api_));
  ASSERT_OK_AND_ASSIGN(PJRT_RawBuffer * raw_buffer,
                       CreateRawAlias(view_buffer.get()));

  std::vector<float> dst(4);
  EXPECT_OK(PjRtCApiRawBuffer_CopyRawDeviceToHost(api_, extension_, raw_buffer,
                                                  dst.data(), /*offset=*/0,
                                                  dst.size() * sizeof(float))
                .Await());

  // create_iota_buffer() holds {41, 42, 43, 44}.
  std::vector<float> expected(4);
  absl::c_iota(expected, 41.0f);
  EXPECT_EQ(dst, expected);
}

TEST_F(PjrtCApiGpuExecutableTest, GetCompiledMemoryStats) {
  auto executable = PjrtCApiTestBase::GetExecutable(executable_.get(), api_);
  TF_ASSERT_OK_AND_ASSIGN(auto stats,
                          pjrt::GetCompiledMemoryStats(api_, executable.get()));
  TF_ASSERT_OK_AND_ASSIGN(auto ref_stats,
                          xla::PjRtExecutableInterface::FromC(executable.get())
                              ->GetCompiledMemoryStats());
  EXPECT_EQ(ref_stats.generated_code_size_in_bytes,
            stats.generated_code_size_in_bytes);
  EXPECT_EQ(ref_stats.argument_size_in_bytes, stats.argument_size_in_bytes);
  EXPECT_EQ(ref_stats.output_size_in_bytes, stats.output_size_in_bytes);
  EXPECT_EQ(ref_stats.alias_size_in_bytes, stats.alias_size_in_bytes);
  EXPECT_EQ(ref_stats.temp_size_in_bytes, stats.temp_size_in_bytes);
  EXPECT_EQ(ref_stats.host_generated_code_size_in_bytes,
            stats.host_generated_code_size_in_bytes);
  EXPECT_EQ(ref_stats.host_argument_size_in_bytes,
            stats.host_argument_size_in_bytes);
  EXPECT_EQ(ref_stats.host_output_size_in_bytes,
            stats.host_output_size_in_bytes);
  EXPECT_EQ(ref_stats.host_alias_size_in_bytes, stats.host_alias_size_in_bytes);
  EXPECT_EQ(ref_stats.host_temp_size_in_bytes, stats.host_temp_size_in_bytes);
}

TEST_F(PjrtCApiGpuExecutableTest, GetNumOutputs) {
  auto executable = PjrtCApiTestBase::GetExecutable(executable_.get(), api_);
  PJRT_Executable_NumOutputs_Args num_outputs_args;
  num_outputs_args.struct_size = PJRT_Executable_NumOutputs_Args_STRUCT_SIZE;
  num_outputs_args.extension_start = nullptr;
  num_outputs_args.executable = executable.get();
  LogFatalIfPjrtError(api_->PJRT_Executable_NumOutputs(&num_outputs_args),
                      api_);

  TF_ASSERT_OK_AND_ASSIGN(
      auto ref_output_shapes,
      xla::PjRtExecutableInterface::FromC(executable.get())->GetOutputShapes());
  EXPECT_EQ(num_outputs_args.num_outputs, ref_output_shapes.size());
}

TEST_F(PjrtCApiGpuExecutableTest, GetDeviceAssignment) {
  PJRT_LoadedExecutable_GetDeviceAssignment_Args args;
  args.struct_size = PJRT_LoadedExecutable_GetDeviceAssignment_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.executable = executable_.get();

  PJRT_Error* error = api_->PJRT_LoadedExecutable_GetDeviceAssignment(&args);
  ASSERT_EQ(error, nullptr);

  absl::Cleanup cleanup = [&args] {
    args.serialized_device_assignment_deleter(
        args.serialized_device_assignment);
  };

  // Deserialize
  xla::DeviceAssignmentProto proto;
  std::string serialized_proto(args.serialized_bytes,
                               args.serialized_bytes_size);
  ASSERT_TRUE(proto.ParseFromString(serialized_proto));
  TF_ASSERT_OK_AND_ASSIGN(auto device_assignment,
                          xla::DeviceAssignment::Deserialize(proto));

  // Use the PJRT C++ API to create a reference device assignment.
  const xla::DeviceAssignment& ref_device_assignment =
      executable_->get()->device_assignment();

  // Compare with reference to ensure the C++ and C APIs are equivalent.
  EXPECT_EQ(device_assignment->replica_count(),
            ref_device_assignment.replica_count());
  EXPECT_EQ(device_assignment->computation_count(),
            ref_device_assignment.computation_count());
  for (int i = 0; i < device_assignment->replica_count(); ++i) {
    for (int j = 0; j < device_assignment->computation_count(); ++j) {
      EXPECT_EQ((*device_assignment)(i, j), ref_device_assignment(i, j));
    }
  }
}

TEST_F(PjrtCApiGpuTest, CreateAndDestroyExecuteContext) {
  PJRT_ExecuteContext_Create_Args create_arg;
  create_arg.struct_size = PJRT_ExecuteContext_Create_Args_STRUCT_SIZE;
  create_arg.extension_start = nullptr;
  create_arg.context = nullptr;

  EXPECT_EQ(api_->PJRT_ExecuteContext_Create(&create_arg), nullptr);
  EXPECT_NE(create_arg.context, nullptr);

  const PJRT_FFI_Extension* ffi_extension =
      pjrt::FindExtension<PJRT_FFI_Extension>(
          api_, PJRT_Extension_Type::PJRT_Extension_Type_FFI);
  ASSERT_NE(ffi_extension, nullptr);

  std::string string_data = "string_data";

  PJRT_FFI_UserData_Add_Args add_args;
  add_args.struct_size = PJRT_FFI_UserData_Add_Args_STRUCT_SIZE;
  add_args.extension_start = nullptr;
  add_args.user_data.type_id = 42;
  add_args.user_data.data = &string_data;
  add_args.context = create_arg.context;
  EXPECT_EQ(ffi_extension->user_data_add(&add_args), nullptr);

  TF_ASSERT_OK_AND_ASSIGN(
      auto lookup_user_data,
      create_arg.context->execute_context->ffi_context().Lookup(
          xla::ffi::TypeRegistry::TypeId(42)));
  EXPECT_EQ(lookup_user_data, &string_data);

  PJRT_ExecuteContext_Destroy_Args destroy_args;
  destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
  destroy_args.extension_start = nullptr;
  destroy_args.context = create_arg.context;

  EXPECT_EQ(api_->PJRT_ExecuteContext_Destroy(&destroy_args), nullptr);
}

TEST_F(PjrtCApiGpuTest, DmaMapAndUnmap) {
  size_t dma_size = 1024 * 1024;
  size_t alignment = 1024 * 1024;
  void* host_dma_ptr = tsl::port::AlignedMalloc(
      dma_size, static_cast<std::align_val_t>(alignment));
  auto host_dma_ptr_deleter =
      absl::Cleanup([host_dma_ptr, dma_size, alignment] {
        tsl::port::AlignedSizedFree(host_dma_ptr, dma_size,
                                    static_cast<std::align_val_t>(alignment));
      });

  PJRT_Client_DmaMap_Args dma_args;
  dma_args.struct_size = PJRT_Client_DmaMap_Args_STRUCT_SIZE;
  dma_args.extension_start = nullptr;
  dma_args.client = client_;
  dma_args.data = host_dma_ptr;
  dma_args.size = dma_size;
  PJRT_Error* dma_error = api_->PJRT_Client_DmaMap(&dma_args);
  ASSERT_EQ(dma_error, nullptr);
  MakeErrorDeleter(api_)(dma_error);

  PJRT_Client_DmaUnmap_Args unmap_args;
  unmap_args.struct_size = PJRT_Client_DmaUnmap_Args_STRUCT_SIZE;
  unmap_args.extension_start = nullptr;
  unmap_args.client = client_;
  unmap_args.data = host_dma_ptr;
  PJRT_Error* unmap_error = api_->PJRT_Client_DmaUnmap(&unmap_args);
  ASSERT_EQ(unmap_error, nullptr);
  MakeErrorDeleter(api_)(unmap_error);
}

TEST_F(PjrtCApiGpuTest, CreateAndSetEvent) {
  // Create an event.
  PJRT_Event_Create_Args event_create_args;
  event_create_args.struct_size = PJRT_Event_Create_Args_STRUCT_SIZE;
  event_create_args.extension_start = nullptr;
  PJRT_Error* error = api_->PJRT_Event_Create(&event_create_args);
  EXPECT_EQ(error, nullptr);

  // Check that the event is not ready prior to setting it.
  PJRT_Event_IsReady_Args event_is_ready_args;
  event_is_ready_args.struct_size = PJRT_Event_IsReady_Args_STRUCT_SIZE;
  event_is_ready_args.extension_start = nullptr;
  event_is_ready_args.event = event_create_args.event;
  PJRT_Error* event_is_ready_error =
      api_->PJRT_Event_IsReady(&event_is_ready_args);
  EXPECT_EQ(event_is_ready_error, nullptr);
  EXPECT_EQ(event_is_ready_args.is_ready, 0);

  // Set the event to ready.
  PJRT_Event_Set_Args event_set_args;
  event_set_args.struct_size = PJRT_Event_Set_Args_STRUCT_SIZE;
  event_set_args.extension_start = nullptr;
  event_set_args.event = event_create_args.event;
  event_set_args.error_code = PJRT_Error_Code_OK;
  event_set_args.error_message = nullptr;
  event_set_args.error_message_size = 0;
  PJRT_Error* promise_set_error = api_->PJRT_Event_Set(&event_set_args);
  EXPECT_EQ(promise_set_error, nullptr);

  // Check that the event is ready.
  event_is_ready_error = api_->PJRT_Event_IsReady(&event_is_ready_args);
  EXPECT_EQ(event_is_ready_error, nullptr);
  EXPECT_EQ(event_is_ready_args.is_ready, 1);

  // Destroy the event.
  PJRT_Event_Destroy_Args event_destroy_args;
  event_destroy_args.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
  event_destroy_args.extension_start = nullptr;
  event_destroy_args.event = event_create_args.event;
  PJRT_Error* event_destroy_error =
      api_->PJRT_Event_Destroy(&event_destroy_args);
  EXPECT_EQ(event_destroy_error, nullptr);
}

TEST_F(PjrtCApiGpuTransferManagerTest, SetBufferError) {
  xla::Shape host_shape =
      xla::ShapeUtil::MakeShape(xla::F32, /*dimensions=*/{8});
  std::vector<float> float_data = {1, 2, 3, 4, 5, 6, 7, 8};

  CreateTransferManager(host_shape);

  PJRT_AsyncHostToDeviceTransferManager_AddMetadata_Args add_metadata_args;
  add_metadata_args.struct_size =
      PJRT_AsyncHostToDeviceTransferManager_AddMetadata_Args_STRUCT_SIZE;
  add_metadata_args.extension_start = nullptr;
  add_metadata_args.transfer_manager = transfer_manager_.get();
  std::vector<PJRT_NamedValue> transfer_metadata;
  transfer_metadata.reserve(1);
  std::string test_key = "test_key";
  std::string test_value = "test_value";
  PJRT_NamedValue test_named_value;
  test_named_value.name = test_key.c_str();
  test_named_value.name_size = test_key.size();
  test_named_value.type = PJRT_NamedValue_Type::PJRT_NamedValue_kString;
  test_named_value.string_value = test_value.c_str();
  test_named_value.value_size = test_value.size();
  transfer_metadata.push_back(test_named_value);
  add_metadata_args.transfer_metadata = transfer_metadata.data();
  add_metadata_args.num_metadata = transfer_metadata.size();
  PJRT_Error* add_metadata_error =
      PJRT_AsyncHostToDeviceTransferManager_AddMetadata(&add_metadata_args);
  ASSERT_EQ(add_metadata_error, nullptr);

  PJRT_AsyncHostToDeviceTransferManager_BufferCount_Args buffer_count_args;
  buffer_count_args.struct_size =
      PJRT_AsyncHostToDeviceTransferManager_BufferCount_Args_STRUCT_SIZE;
  buffer_count_args.extension_start = nullptr;
  buffer_count_args.transfer_manager = transfer_manager_.get();
  PJRT_Error* buffer_count_error =
      PJRT_AsyncHostToDeviceTransferManager_BufferCount(&buffer_count_args);
  ASSERT_EQ(buffer_count_error, nullptr);
  EXPECT_EQ(buffer_count_args.buffer_count, 1);

  PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args retrieve_args;
  retrieve_args.struct_size =
      PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args_STRUCT_SIZE;
  retrieve_args.extension_start = nullptr;
  retrieve_args.transfer_manager = transfer_manager_.get();
  retrieve_args.buffer_index = 0;
  PJRT_Error* retrieve_error =
      PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer(&retrieve_args);
  ASSERT_EQ(retrieve_error, nullptr);
  PJRT_Buffer* buffer_out = retrieve_args.buffer_out;

  PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args
      set_buffer_error_args;
  set_buffer_error_args.struct_size =
      PJRT_AsyncHostToDeviceTransferManager_SetBufferError_Args_STRUCT_SIZE;
  set_buffer_error_args.extension_start = nullptr;
  set_buffer_error_args.transfer_manager = transfer_manager_.get();
  set_buffer_error_args.buffer_index = 0;
  set_buffer_error_args.error_code = PJRT_Error_Code_INTERNAL;
  std::string error_message = "test error";
  set_buffer_error_args.error_message = error_message.data();
  set_buffer_error_args.error_message_size = error_message.size();
  PJRT_Error* set_buffer_error_error =
      PJRT_AsyncHostToDeviceTransferManager_SetBufferError(
          &set_buffer_error_args);
  ASSERT_EQ(set_buffer_error_error, nullptr);

  EXPECT_THAT(buffer_out->buffer->ToLiteral().Await(),
              absl_testing::StatusIs(absl::StatusCode::kInternal,
                                     HasSubstr(error_message)));

  PJRT_BufferDeleter buffer_deleter = MakeBufferDeleter(api_);
  buffer_deleter(buffer_out);
}

TEST_F(PjrtCApiGpuTransferManagerTest, TransferRawDataToBufferIsSuccessful) {
  xla::Shape host_shape =
      xla::ShapeUtil::MakeShape(xla::U32, /*dimensions=*/{8});
  std::vector<uint32_t> data = {1, 2, 3, 4, 5, 6, 7, 8};
  absl::Span<const char> raw_data_view = GetRawView(data);
  CreateTransferManager(host_shape);

  PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args retrieve_args;
  retrieve_args.struct_size =
      PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer_Args_STRUCT_SIZE;
  retrieve_args.extension_start = nullptr;
  retrieve_args.transfer_manager = transfer_manager_.get();
  retrieve_args.buffer_index = 0;
  PJRT_Error* retrieve_error =
      PJRT_AsyncHostToDeviceTransferManager_RetrieveBuffer(&retrieve_args);
  ASSERT_EQ(retrieve_error, nullptr);
  PJRT_Buffer* buffer_out = retrieve_args.buffer_out;
  EXPECT_FALSE(buffer_out->buffer->GetReadyFuture().IsReady());

  TF_ASSERT_OK_AND_ASSIGN(xla::Shape result_shape,
                          buffer_out->buffer->HostShape());
  EXPECT_EQ(result_shape, host_shape);

  PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args buffer_size_args;
  buffer_size_args.struct_size =
      PJRT_AsyncHostToDeviceTransferManager_BufferSize_Args_STRUCT_SIZE;
  buffer_size_args.extension_start = nullptr;
  buffer_size_args.transfer_manager = transfer_manager_.get();
  buffer_size_args.buffer_index = 0;
  PJRT_Error* buffer_size_error =
      PJRT_AsyncHostToDeviceTransferManager_BufferSize(&buffer_size_args);
  ASSERT_EQ(buffer_size_error, nullptr);
  EXPECT_EQ(buffer_size_args.buffer_size,
            buffer_out->buffer->GetOnDeviceSizeInBytes().value());

  PJRT_AsyncHostToDeviceTransferManager_Device_Args device_args;
  device_args.struct_size =
      PJRT_AsyncHostToDeviceTransferManager_Device_Args_STRUCT_SIZE;
  device_args.extension_start = nullptr;
  device_args.transfer_manager = transfer_manager_.get();
  PJRT_Error* device_error =
      PJRT_AsyncHostToDeviceTransferManager_Device(&device_args);
  ASSERT_EQ(device_error, nullptr);
  EXPECT_EQ(device_args.device_out, GetClientDevices()[0]);

  PJRT_AsyncHostToDeviceTransferManager_TransferData_Args transfer_args;
  transfer_args.struct_size =
      PJRT_AsyncHostToDeviceTransferManager_TransferData_Args_STRUCT_SIZE;
  transfer_args.extension_start = nullptr;
  transfer_args.transfer_manager = transfer_manager_.get();
  transfer_args.buffer_index = 0;
  transfer_args.data = raw_data_view.data();
  transfer_args.offset = 0;
  transfer_args.transfer_size = raw_data_view.size();
  transfer_args.is_last_transfer = true;
  PJRT_Error* transfer_error =
      PJRT_AsyncHostToDeviceTransferManager_TransferData(&transfer_args);
  ASSERT_EQ(transfer_error, nullptr);
  std::unique_ptr<PJRT_Event, PJRT_EventDeleter> done_with_h2d_transfer_event(
      transfer_args.done_with_h2d_transfer, MakeEventDeleter(api_));

  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> literal,
                          buffer_out->buffer->ToLiteral().Await());
  EXPECT_EQ(literal->element_count(), 8);
  EXPECT_THAT(literal->data<uint32_t>(), ElementsAreArray(data));

  PJRT_BufferDeleter buffer_deleter = MakeBufferDeleter(api_);
  buffer_deleter(buffer_out);
}

absl::StatusOr<PJRT_Client_Create_Args> BuildCreateArg(
    ::pjrt::PJRT_KeyValueCallbackData* kv_callback_data,
    std::vector<PJRT_NamedValue>& c_options) {
  PJRT_Client_Create_Args args;
  args.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.create_options = c_options.data();
  args.num_options = c_options.size();
  args.kv_get_callback = kv_callback_data->c_kv_get;
  args.kv_get_user_arg = &kv_callback_data->kv_get_c_func;
  args.kv_put_callback = kv_callback_data->c_kv_put;
  args.kv_put_user_arg = &kv_callback_data->kv_put_c_func;
  args.kv_try_get_user_arg = &kv_callback_data->kv_try_get_c_func;
  args.kv_try_get_callback = kv_callback_data->c_kv_try_get;
  args.client = nullptr;
  return args;
}

TEST(PjrtCApiGpuKVStoreTest, CreateClientWithKVCallback) {
  auto api = GetPjrtApi();
  auto kv_store = std::make_shared<xla::InMemoryKeyValueStore>();
  std::shared_ptr<::pjrt::PJRT_KeyValueCallbackData> kv_callback_data =
      ::pjrt::ConvertToCKeyValueCallbacks(kv_store);
  xla::ClientLibrary::DestroyLocalInstances();

  int num_nodes = 2;
  std::vector<std::thread> threads;
  // `num_nodes` clients will be created on the same GPU.
  for (int i = 0; i < num_nodes; i++) {
    threads.emplace_back([api, i, num_nodes,
                          kv_callback_data = kv_callback_data,
                          kv_store = kv_store] {
      absl::flat_hash_map<std::string, xla::PjRtValueType> options = {
          {"num_nodes", static_cast<int64_t>(num_nodes)},
          {"node_id", static_cast<int64_t>(i)},
          {"visible_devices", std::vector<int64_t>({0})}};
      TF_ASSERT_OK_AND_ASSIGN(std::vector<PJRT_NamedValue> c_options,
                              ::pjrt::ConvertToPjRtNamedValueList(options));
      TF_ASSERT_OK_AND_ASSIGN(
          PJRT_Client_Create_Args create_arg,
          BuildCreateArg(kv_callback_data.get(), c_options));
      PJRT_Error* error = api->PJRT_Client_Create(&create_arg);
      EXPECT_EQ(error, nullptr) << GetErrorMessage(error, api);

      PJRT_Client_Devices_Args device_args;
      device_args.struct_size = PJRT_Client_Devices_Args_STRUCT_SIZE;
      device_args.extension_start = nullptr;
      device_args.client = create_arg.client;

      PJRT_Error* device_error = api->PJRT_Client_Devices(&device_args);
      EXPECT_EQ(device_error, nullptr);
      EXPECT_EQ(device_args.num_devices, 2);

      PJRT_Client_AddressableDevices_Args addressable_device_args;
      addressable_device_args.struct_size =
          PJRT_Client_AddressableDevices_Args_STRUCT_SIZE;
      addressable_device_args.extension_start = nullptr;
      addressable_device_args.client = create_arg.client;

      PJRT_Error* addressable_device_error =
          api->PJRT_Client_AddressableDevices(&addressable_device_args);
      EXPECT_EQ(addressable_device_error, nullptr);
      EXPECT_EQ(addressable_device_args.num_addressable_devices, 1);

      PJRT_Client_Destroy_Args destroy_args;
      destroy_args.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
      destroy_args.extension_start = nullptr;
      destroy_args.client = create_arg.client;

      PJRT_Error* destroy_error = api->PJRT_Client_Destroy(&destroy_args);
      CHECK_EQ(destroy_error, nullptr);
    });
  }
  for (auto& t : threads) {
    t.join();
  }
}

TEST(PjrtCApiGpuAllocatorTest, ValidOptionsParsing) {
  auto api = GetPjrtApi();
  std::vector<std::string> allocator_options = {"default", "platform", "bfc",
                                                "cuda_async"};
  for (const std::string& allocator_option : allocator_options) {
#if defined(TENSORFLOW_USE_ROCM) || defined(TENSORFLOW_USE_SYCL)
    if (allocator_option == "cuda_async") {
      VLOG(1) << "cuda_async allocator not available on ROCm! or SYCL!";
      continue;
    }
#endif
    absl::flat_hash_map<std::string, xla::PjRtValueType> options = {
        {"allocator", allocator_option},
        {"visible_devices", xla::PjRtValueType(std::vector<int64_t>{0, 1})},
    };
    if (allocator_option == "bfc" || allocator_option == "cuda_async") {
      options["memory_fraction"] = 0.5f;
    }
    if (allocator_option == "bfc") {
      options["memory_fraction_policy"] = static_cast<std::string>("0.5-0.9");
    }
    if (allocator_option == "cuda_async") {
      options["preallocate"] = true;
    }
    TF_ASSERT_OK_AND_ASSIGN(std::vector<PJRT_NamedValue> c_options,
                            ::pjrt::ConvertToPjRtNamedValueList(options));
    PJRT_Client_Create_Args create_arg;
    create_arg.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
    create_arg.extension_start = nullptr;
    create_arg.client = nullptr;
    create_arg.create_options = c_options.data();
    create_arg.num_options = c_options.size();
    create_arg.kv_get_callback = nullptr;
    create_arg.kv_get_user_arg = nullptr;
    create_arg.kv_try_get_callback = nullptr;
    create_arg.kv_try_get_user_arg = nullptr;
    create_arg.kv_put_callback = nullptr;
    create_arg.kv_put_user_arg = nullptr;
    PJRT_Error* error = api->PJRT_Client_Create(&create_arg);
    EXPECT_EQ(error, nullptr) << GetErrorMessage(error, api);

    PJRT_Client_Destroy_Args destroy_args;
    destroy_args.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
    destroy_args.extension_start = nullptr;
    destroy_args.client = create_arg.client;

    PJRT_Error* destroy_error = api->PJRT_Client_Destroy(&destroy_args);
    CHECK_EQ(destroy_error, nullptr);

    PJRT_Error_Destroy_Args error_destroy_args;
    error_destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    error_destroy_args.extension_start = nullptr;
    error_destroy_args.error = error;
    api->PJRT_Error_Destroy(&error_destroy_args);
  }
}

TEST(PjrtCApiGpuAllocatorTest, InvalidAllocatorOptionsParsing) {
  auto api = GetPjrtApi();
  absl::flat_hash_map<std::string, xla::PjRtValueType> options = {
      {"allocator", static_cast<std::string>("invalid_allocator")},
      {"memory_fraction", 0.5f},
      {"preallocate", true},
  };
  TF_ASSERT_OK_AND_ASSIGN(std::vector<PJRT_NamedValue> c_options,
                          ::pjrt::ConvertToPjRtNamedValueList(options));
  PJRT_Client_Create_Args create_arg;
  create_arg.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  create_arg.extension_start = nullptr;
  create_arg.client = nullptr;
  create_arg.create_options = c_options.data();
  create_arg.num_options = c_options.size();
  create_arg.kv_get_callback = nullptr;
  create_arg.kv_get_user_arg = nullptr;
  create_arg.kv_try_get_callback = nullptr;
  create_arg.kv_try_get_user_arg = nullptr;
  create_arg.kv_put_callback = nullptr;
  create_arg.kv_put_user_arg = nullptr;
  PJRT_Error* error = api->PJRT_Client_Create(&create_arg);
  EXPECT_NE(error, nullptr);
  EXPECT_THAT(::pjrt::PjrtErrorToStatus(error, api),
              absl_testing::StatusIs(
                  absl::StatusCode::kUnimplemented,
                  "Allocator invalid_allocator not supported for PJRT GPU "
                  "plugin. Supported allocator options are: 'default', "
                  "'platform', 'bfc', 'cuda_async', 'vmm' and 'address'."));

  PJRT_Error_Destroy_Args error_destroy_args;
  error_destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
  error_destroy_args.extension_start = nullptr;
  error_destroy_args.error = error;

  api->PJRT_Error_Destroy(&error_destroy_args);
}

TEST(PjrtCApiGpuAllocatorTest, MemoryFractionPolicies) {
  const PJRT_Api* api = GetPjrtApi();
  for (const char* policy : {"0.01", "0.01+", "0.01-0.02", "0.01-0.01"}) {
    SCOPED_TRACE(policy);
    absl::flat_hash_map<std::string, xla::PjRtValueType> options = {
        {"allocator", std::string("bfc")},
        {"visible_devices", std::vector<int64_t>{0}},
        {"memory_fraction_policy", std::string(policy)},
    };
    ASSERT_OK_AND_ASSIGN(std::vector<PJRT_NamedValue> c_options,
                         ConvertToPjRtNamedValueList(options));
    PJRT_Client_Create_Args create_args = {};
    create_args.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
    create_args.create_options = c_options.data();
    create_args.num_options = c_options.size();
    std::unique_ptr<PJRT_Error, PJRT_ErrorDeleter> error(
        api->PJRT_Client_Create(&create_args), MakeErrorDeleter(api));
    std::unique_ptr<PJRT_Client, PJRT_ClientDeleter> client(
        create_args.client, MakeClientDeleter(api));
    ASSERT_EQ(error, nullptr) << GetErrorMessage(error.get(), api);
    ASSERT_NE(client, nullptr);
  }
}

TEST(PjrtCApiGpuAllocatorTest, InvalidMemoryFractionPolicyRejected) {
  auto api = GetPjrtApi();
  absl::flat_hash_map<std::string, xla::PjRtValueType> options = {
      {"allocator", static_cast<std::string>("bfc")},
      {"memory_fraction_policy", static_cast<std::string>("0.9-0.5")},
  };
  ASSERT_OK_AND_ASSIGN(std::vector<PJRT_NamedValue> c_options,
                       ::pjrt::ConvertToPjRtNamedValueList(options));
  PJRT_Client_Create_Args create_arg;
  create_arg.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  create_arg.extension_start = nullptr;
  create_arg.client = nullptr;
  create_arg.create_options = c_options.data();
  create_arg.num_options = c_options.size();
  create_arg.kv_get_callback = nullptr;
  create_arg.kv_get_user_arg = nullptr;
  create_arg.kv_try_get_callback = nullptr;
  create_arg.kv_try_get_user_arg = nullptr;
  create_arg.kv_put_callback = nullptr;
  create_arg.kv_put_user_arg = nullptr;
  PJRT_Error* error = api->PJRT_Client_Create(&create_arg);
  EXPECT_NE(error, nullptr);
  EXPECT_THAT(::pjrt::PjrtErrorToStatus(error, api),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  HasSubstr("memory_fraction_policy: Invalid memory fraction "
                            "\"0.9-0.5\"")));

  PJRT_Error_Destroy_Args error_destroy_args;
  error_destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
  error_destroy_args.extension_start = nullptr;
  error_destroy_args.error = error;

  api->PJRT_Error_Destroy(&error_destroy_args);
}

TEST(PjrtCApiGpuMaxInflightComputationsTest, ValidOptionsParsing) {
  auto api = GetPjrtApi();
  absl::flat_hash_map<std::string, xla::PjRtValueType> options = {
      {"max_inflight_computations", static_cast<int64_t>(64)},
      {"visible_devices", xla::PjRtValueType(std::vector<int64_t>{0})},
  };
  ASSERT_OK_AND_ASSIGN(std::vector<PJRT_NamedValue> c_options,
                       ::pjrt::ConvertToPjRtNamedValueList(options));
  PJRT_Client_Create_Args create_arg;
  create_arg.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  create_arg.extension_start = nullptr;
  create_arg.client = nullptr;
  create_arg.create_options = c_options.data();
  create_arg.num_options = c_options.size();
  create_arg.kv_get_callback = nullptr;
  create_arg.kv_get_user_arg = nullptr;
  create_arg.kv_try_get_callback = nullptr;
  create_arg.kv_try_get_user_arg = nullptr;
  create_arg.kv_put_callback = nullptr;
  create_arg.kv_put_user_arg = nullptr;
  PJRT_Error* error = api->PJRT_Client_Create(&create_arg);
  EXPECT_EQ(error, nullptr) << GetErrorMessage(error, api);

  PJRT_Client_Destroy_Args destroy_args;
  destroy_args.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
  destroy_args.extension_start = nullptr;
  destroy_args.client = create_arg.client;

  PJRT_Error* destroy_error = api->PJRT_Client_Destroy(&destroy_args);
  CHECK_EQ(destroy_error, nullptr);
}

TEST(PjrtCApiGpuMaxInflightComputationsTest, InvalidOptionsParsing) {
  auto api = GetPjrtApi();
  std::vector<int64_t> invalid_values = {0, -1,
                                         static_cast<int64_t>(INT32_MAX) + 1};
  for (int64_t invalid_value : invalid_values) {
    absl::flat_hash_map<std::string, xla::PjRtValueType> options = {
        {"max_inflight_computations", invalid_value},
    };
    ASSERT_OK_AND_ASSIGN(std::vector<PJRT_NamedValue> c_options,
                         ::pjrt::ConvertToPjRtNamedValueList(options));
    PJRT_Client_Create_Args create_arg;
    create_arg.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
    create_arg.extension_start = nullptr;
    create_arg.client = nullptr;
    create_arg.create_options = c_options.data();
    create_arg.num_options = c_options.size();
    create_arg.kv_get_callback = nullptr;
    create_arg.kv_get_user_arg = nullptr;
    create_arg.kv_try_get_callback = nullptr;
    create_arg.kv_try_get_user_arg = nullptr;
    create_arg.kv_put_callback = nullptr;
    create_arg.kv_put_user_arg = nullptr;
    PJRT_Error* error = api->PJRT_Client_Create(&create_arg);
    EXPECT_NE(error, nullptr);
    EXPECT_THAT(
        ::pjrt::PjrtErrorToStatus(error, api),
        absl_testing::StatusIs(
            absl::StatusCode::kInvalidArgument,
            HasSubstr("max_inflight_computations must be in (0, INT32_MAX]")));

    PJRT_Error_Destroy_Args error_destroy_args;
    error_destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    error_destroy_args.extension_start = nullptr;
    error_destroy_args.error = error;

    api->PJRT_Error_Destroy(&error_destroy_args);
  }
}

TEST(PjrtCApiPlatformNameTest, AvailablePlatformName) {
  auto api = GetPjrtApi();
  std::string expected_platform_name_for_cuda = "cuda";
  std::string expected_platform_name_for_rocm = "rocm";
  std::string expected_platform_name_for_oneapi = "oneapi";
  absl::flat_hash_map<std::string, xla::PjRtValueType> options = {
      {"platform_name", static_cast<std::string>("gpu")},
      {"allocator", static_cast<std::string>("default")},
      {"visible_devices", xla::PjRtValueType(std::vector<int64_t>{0, 1})},
  };
  TF_ASSERT_OK_AND_ASSIGN(std::vector<PJRT_NamedValue> c_options,
                          ::pjrt::ConvertToPjRtNamedValueList(options));
  PJRT_Client_Create_Args create_arg;
  create_arg.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  create_arg.extension_start = nullptr;
  create_arg.client = nullptr;
  create_arg.create_options = c_options.data();
  create_arg.num_options = c_options.size();
  create_arg.kv_get_callback = nullptr;
  create_arg.kv_get_user_arg = nullptr;
  create_arg.kv_try_get_callback = nullptr;
  create_arg.kv_try_get_user_arg = nullptr;
  create_arg.kv_put_callback = nullptr;
  create_arg.kv_put_user_arg = nullptr;
  PJRT_Error* error = api->PJRT_Client_Create(&create_arg);
  EXPECT_EQ(error, nullptr) << GetErrorMessage(error, api);

  PJRT_Client_PlatformName_Args platform_name_args;
  platform_name_args.struct_size = PJRT_Client_PlatformName_Args_STRUCT_SIZE;
  platform_name_args.extension_start = nullptr;
  platform_name_args.client = create_arg.client;

  PJRT_Error* platform_name_error =
      api->PJRT_Client_PlatformName(&platform_name_args);
  EXPECT_EQ(platform_name_error, nullptr);
  EXPECT_THAT(platform_name_args.platform_name,
              testing::AnyOf(expected_platform_name_for_cuda,
                             expected_platform_name_for_rocm,
                             expected_platform_name_for_oneapi));

  PJRT_Client_Destroy_Args destroy_args;
  destroy_args.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
  destroy_args.extension_start = nullptr;
  destroy_args.client = create_arg.client;

  PJRT_Error* destroy_error = api->PJRT_Client_Destroy(&destroy_args);
  CHECK_EQ(destroy_error, nullptr);
}

TEST(PjrtCApiPlatformNameTest, UnavailablePlatformName) {
  auto api = GetPjrtApi();
  absl::flat_hash_map<std::string, xla::PjRtValueType> options = {
      {"platform_name", static_cast<std::string>("invalid_platform_name")},
      {"allocator", static_cast<std::string>("default")},
      {"visible_devices", xla::PjRtValueType(std::vector<int64_t>{0, 1})},
  };
  TF_ASSERT_OK_AND_ASSIGN(std::vector<PJRT_NamedValue> c_options,
                          ::pjrt::ConvertToPjRtNamedValueList(options));
  PJRT_Client_Create_Args create_arg;
  create_arg.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  create_arg.extension_start = nullptr;
  create_arg.client = nullptr;
  create_arg.create_options = c_options.data();
  create_arg.num_options = c_options.size();
  create_arg.kv_get_callback = nullptr;
  create_arg.kv_get_user_arg = nullptr;
  create_arg.kv_try_get_callback = nullptr;
  create_arg.kv_try_get_user_arg = nullptr;
  create_arg.kv_put_callback = nullptr;
  create_arg.kv_put_user_arg = nullptr;
  PJRT_Error* error = api->PJRT_Client_Create(&create_arg);
  EXPECT_NE(error, nullptr);
  EXPECT_THAT(::pjrt::PjrtErrorToStatus(error, api),
              absl_testing::StatusIs(
                  absl::StatusCode::kNotFound,
                  testing::StartsWith("Could not find registered platform with "
                                      "name: \"invalid_platform_name\". "
                                      "Available platform names are:")));

  PJRT_Error_Destroy_Args error_destroy_args;
  error_destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
  error_destroy_args.extension_start = nullptr;
  error_destroy_args.error = error;

  api->PJRT_Error_Destroy(&error_destroy_args);
}

TEST(PjrtCApiGpuExtensionTest,
     ShouldStageHostToDeviceTransferWithOptionSetToTrue) {
  auto api = GetPjrtApi();

  absl::flat_hash_map<std::string, xla::PjRtValueType> options = {
      {"should_stage_host_to_device_transfers", true},
      {"visible_devices", xla::PjRtValueType(std::vector<int64_t>{0})},
  };
  TF_ASSERT_OK_AND_ASSIGN(std::vector<PJRT_NamedValue> c_options,
                          ::pjrt::ConvertToPjRtNamedValueList(options));
  PJRT_Client_Create_Args create_arg;
  create_arg.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  create_arg.extension_start = nullptr;
  create_arg.client = nullptr;
  create_arg.create_options = c_options.data();
  create_arg.num_options = c_options.size();
  create_arg.kv_get_callback = nullptr;
  create_arg.kv_get_user_arg = nullptr;
  create_arg.kv_try_get_callback = nullptr;
  create_arg.kv_try_get_user_arg = nullptr;
  create_arg.kv_put_callback = nullptr;
  create_arg.kv_put_user_arg = nullptr;
  PJRT_Error* error = api->PJRT_Client_Create(&create_arg);
  EXPECT_EQ(error, nullptr) << GetErrorMessage(error, api);

  auto* gpu_client =
      absl::down_cast<xla::CommonPjRtClient*>(create_arg.client->client.get())
          ->raw_client()
          ->down_cast<xla::PjRtStreamExecutorRawClient>();
  std::vector<float> data(4, 0.0f);
  EXPECT_TRUE(gpu_client->ShouldStageHostToDeviceTransfers(
      data.data(), sizeof(float) * data.size()));

  PJRT_Client_Destroy_Args destroy_args;
  destroy_args.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
  destroy_args.extension_start = nullptr;
  destroy_args.client = create_arg.client;
  PJRT_Error* destroy_error = api->PJRT_Client_Destroy(&destroy_args);
  CHECK_EQ(destroy_error, nullptr);
}

TEST(PjrtCApiGpuExtensionTest,
     ShouldStageHostToDeviceTransferWithOptionSetToFalse) {
  auto api = GetPjrtApi();

  absl::flat_hash_map<std::string, xla::PjRtValueType> options = {
      {"should_stage_host_to_device_transfers", false},
      {"visible_devices", xla::PjRtValueType(std::vector<int64_t>{0})},
  };
  TF_ASSERT_OK_AND_ASSIGN(std::vector<PJRT_NamedValue> c_options,
                          ::pjrt::ConvertToPjRtNamedValueList(options));
  PJRT_Client_Create_Args create_arg;
  create_arg.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  create_arg.extension_start = nullptr;
  create_arg.client = nullptr;
  create_arg.create_options = c_options.data();
  create_arg.num_options = c_options.size();
  create_arg.kv_get_callback = nullptr;
  create_arg.kv_get_user_arg = nullptr;
  create_arg.kv_try_get_callback = nullptr;
  create_arg.kv_try_get_user_arg = nullptr;
  create_arg.kv_put_callback = nullptr;
  create_arg.kv_put_user_arg = nullptr;

  PJRT_Error* error = api->PJRT_Client_Create(&create_arg);
  EXPECT_EQ(error, nullptr) << GetErrorMessage(error, api);

  auto* gpu_client =
      absl::down_cast<xla::CommonPjRtClient*>(create_arg.client->client.get())
          ->raw_client()
          ->down_cast<xla::PjRtStreamExecutorRawClient>();
  std::vector<float> data(4, 0.0f);
  EXPECT_FALSE(gpu_client->ShouldStageHostToDeviceTransfers(
      data.data(), sizeof(float) * data.size()));

  PJRT_Client_Destroy_Args destroy_args;
  destroy_args.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
  destroy_args.extension_start = nullptr;
  destroy_args.client = create_arg.client;
  PJRT_Error* destroy_error = api->PJRT_Client_Destroy(&destroy_args);
  CHECK_EQ(destroy_error, nullptr);
}

TEST(PJRTGpuDeviceTopologyTest, CreateGpuTopology) {
  auto pjrt_api = gpu_plugin::GetGpuPjrtApi();

  PJRT_TopologyDescription_Create_Args args;
  args.struct_size = PJRT_TopologyDescription_Create_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.topology = nullptr;
  args.num_options = 0;
  args.create_options = nullptr;

  PJRT_Error* error = pjrt_api->PJRT_TopologyDescription_Create(&args);
  EXPECT_EQ(error, nullptr) << GetErrorMessage(error, pjrt_api);

  auto pjrt_topology =
      reinterpret_cast<const PJRT_TopologyDescription*>(args.topology);
  ASSERT_NE(pjrt_topology, nullptr);

  EXPECT_TRUE((pjrt_topology->topology->platform_id() == xla::CudaId() &&
               pjrt_topology->topology->platform_name() == xla::CudaName()) ||
              (pjrt_topology->topology->platform_id() == xla::RocmId() &&
               pjrt_topology->topology->platform_name() == xla::RocmName()) ||
              (pjrt_topology->topology->platform_id() == xla::OneapiId() &&
               pjrt_topology->topology->platform_name() == xla::OneapiName()));

  PJRT_TopologyDescription_Destroy_Args destroy_args;
  destroy_args.struct_size = PJRT_TopologyDescription_Destroy_Args_STRUCT_SIZE;
  destroy_args.extension_start = nullptr;
  destroy_args.topology = const_cast<PJRT_TopologyDescription*>(pjrt_topology);
  PJRT_Error* destroy_error =
      pjrt_api->PJRT_TopologyDescription_Destroy(&destroy_args);
  EXPECT_EQ(destroy_error, nullptr) << GetErrorMessage(destroy_error, pjrt_api);
}

TEST(PJRTGpuDeviceTopologyTest, CreateGpuTopologyWithVisibleDevices) {
  const PJRT_Api* pjrt_api = gpu_plugin::GetGpuPjrtApi();

  absl::flat_hash_map<std::string, xla::PjRtValueType> options = {
      {"visible_devices", std::vector<int64_t>{0}},
  };
  ASSERT_OK_AND_ASSIGN(std::vector<PJRT_NamedValue> c_options,
                       ::pjrt::ConvertToPjRtNamedValueList(options));

  PJRT_TopologyDescription_Create_Args args;
  args.struct_size = PJRT_TopologyDescription_Create_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.topology = nullptr;
  args.num_options = c_options.size();
  args.create_options = c_options.data();

  PJRT_Error* error = pjrt_api->PJRT_TopologyDescription_Create(&args);
  ASSERT_EQ(error, nullptr) << GetErrorMessage(error, pjrt_api);

  ASSERT_NE(args.topology, nullptr);
  EXPECT_EQ(args.topology->topology->DeviceDescriptions().size(), 1);

  PJRT_TopologyDescription_Destroy_Args destroy_args;
  destroy_args.struct_size = PJRT_TopologyDescription_Destroy_Args_STRUCT_SIZE;
  destroy_args.extension_start = nullptr;
  destroy_args.topology = args.topology;
  PJRT_Error* destroy_error =
      pjrt_api->PJRT_TopologyDescription_Destroy(&destroy_args);
  EXPECT_EQ(destroy_error, nullptr) << GetErrorMessage(destroy_error, pjrt_api);
}

constexpr char const* kTargetConfigString = R"(gpu_device_info {
  threads_per_block_limit: 1024
  threads_per_warp: 32
  shared_memory_per_block: 49152
  shared_memory_per_core: 167936
  threads_per_core_limit: 2048
  core_count: 108
  fpus_per_core: 64
  block_dim_limit_x: 2147483647
  block_dim_limit_y: 65535
  block_dim_limit_z: 65535
  memory_bandwidth: 2039040000000
  l2_cache_size: 41943040
  clock_rate_ghz: 1.41
  device_memory_size: 85100068864
  shared_memory_per_block_optin: 166912
  cuda_compute_capability {
    major: 8
  }
  registers_per_core_limit: 65536
  registers_per_block_limit: 65536
  dnn_version: "9.3.0"
}
platform_name: "CUDA"
device_description_str: "NVIDIA A100-SXM4-80GB"
runtime_version { major: 13 minor: 4 patch: 0 }
)";

constexpr char const* kHostTargetMachineOptionsString =
    "triple: \"x86_64-unknown-linux-gnu\"\n";

TEST(PJRTGpuDeviceTopologyTest, CreateExplicitGpuTopologyAndTargetConfig) {
  auto pjrt_api = gpu_plugin::GetGpuPjrtApi();

  absl::flat_hash_map<std::string, xla::PjRtValueType> options = {
      {"topology", static_cast<std::string>("16 x 2 x 4")},
      {"target_config", static_cast<std::string>(kTargetConfigString)},
      {"host_target_machine_options",
       static_cast<std::string>(kHostTargetMachineOptionsString)},
  };
  ASSERT_OK_AND_ASSIGN(std::vector<PJRT_NamedValue> c_options,
                       ::pjrt::ConvertToPjRtNamedValueList(options));

  PJRT_TopologyDescription_Create_Args args;
  args.struct_size = PJRT_TopologyDescription_Create_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.topology = nullptr;
  args.num_options = c_options.size();
  args.create_options = c_options.data();

  PJRT_Error* error = pjrt_api->PJRT_TopologyDescription_Create(&args);
  EXPECT_EQ(error, nullptr) << GetErrorMessage(error, pjrt_api);

  auto pjrt_topology =
      reinterpret_cast<const PJRT_TopologyDescription*>(args.topology);
  ASSERT_NE(pjrt_topology, nullptr);

  EXPECT_TRUE((pjrt_topology->topology->platform_id() == xla::CudaId() &&
               pjrt_topology->topology->platform_name() == xla::CudaName()) ||
              (pjrt_topology->topology->platform_id() == xla::RocmId() &&
               pjrt_topology->topology->platform_name() == xla::RocmName()) ||
              (pjrt_topology->topology->platform_id() == xla::OneapiId() &&
               pjrt_topology->topology->platform_name() == xla::OneapiName()));

  EXPECT_EQ(pjrt_topology->topology->platform_version(), "cuda 13040");
  EXPECT_EQ(pjrt_topology->topology->ProcessCount().value(), 16 * 2);
  EXPECT_EQ(pjrt_topology->topology->DeviceDescriptions().size(), 16 * 2 * 4);
  EXPECT_EQ(pjrt_topology->topology->DeviceDescriptions()[0]->device_kind(),
            "NVIDIA A100-SXM4-80GB");
  for (int i = 0; i < pjrt_topology->topology->DeviceDescriptions().size() - 1;
       ++i) {
    EXPECT_EQ(pjrt_topology->topology->DeviceDescriptions()[i]->id(), i);
  }

  EXPECT_THAT(pjrt_topology->topology->Attributes(),
              Contains(Pair(
                  "host_target_machine_options",
                  VariantWith<std::string>(kHostTargetMachineOptionsString))));

  PJRT_TopologyDescription_Destroy_Args destroy_args;
  destroy_args.struct_size = PJRT_TopologyDescription_Destroy_Args_STRUCT_SIZE;
  destroy_args.extension_start = nullptr;
  destroy_args.topology = const_cast<PJRT_TopologyDescription*>(pjrt_topology);
  PJRT_Error* destroy_error =
      pjrt_api->PJRT_TopologyDescription_Destroy(&destroy_args);
  EXPECT_EQ(destroy_error, nullptr) << GetErrorMessage(destroy_error, pjrt_api);
}

TEST(PJRTGpuDeviceTopologyTest, CreateExplicitGpuTopology) {
  auto pjrt_api = gpu_plugin::GetGpuPjrtApi();

  absl::flat_hash_map<std::string, xla::PjRtValueType> options = {
      {"topology", static_cast<std::string>("16 x 2 x 4")}};
  TF_ASSERT_OK_AND_ASSIGN(std::vector<PJRT_NamedValue> c_options,
                          ::pjrt::ConvertToPjRtNamedValueList(options));

  PJRT_TopologyDescription_Create_Args args;
  args.struct_size = PJRT_TopologyDescription_Create_Args_STRUCT_SIZE;
  args.extension_start = nullptr;
  args.topology = nullptr;
  args.num_options = c_options.size();
  args.create_options = c_options.data();

  PJRT_Error* error = pjrt_api->PJRT_TopologyDescription_Create(&args);
  EXPECT_EQ(error, nullptr) << GetErrorMessage(error, pjrt_api);

  auto pjrt_topology =
      reinterpret_cast<const PJRT_TopologyDescription*>(args.topology);
  ASSERT_NE(pjrt_topology, nullptr);

  EXPECT_EQ(pjrt_topology->topology->ProcessCount().value(), 16 * 2);
  EXPECT_EQ(pjrt_topology->topology->DeviceDescriptions().size(), 16 * 2 * 4);

  PJRT_TopologyDescription_Destroy_Args destroy_args;
  destroy_args.struct_size = PJRT_TopologyDescription_Destroy_Args_STRUCT_SIZE;
  destroy_args.extension_start = nullptr;
  destroy_args.topology = const_cast<PJRT_TopologyDescription*>(pjrt_topology);
  PJRT_Error* destroy_error =
      pjrt_api->PJRT_TopologyDescription_Destroy(&destroy_args);
  EXPECT_EQ(destroy_error, nullptr) << GetErrorMessage(destroy_error, pjrt_api);
}

TEST(PJRTGpuDeviceTopologyTest, GetDefaultLayout) {
  auto pjrt_api = gpu_plugin::GetGpuPjrtApi();

  PJRT_TopologyDescription_Create_Args create_args;
  create_args.struct_size = PJRT_TopologyDescription_Create_Args_STRUCT_SIZE;
  create_args.extension_start = nullptr;
  create_args.topology = nullptr;
  create_args.num_options = 0;
  create_args.create_options = nullptr;

  PJRT_Error* error = pjrt_api->PJRT_TopologyDescription_Create(&create_args);
  EXPECT_EQ(error, nullptr) << GetErrorMessage(error, pjrt_api);
  auto* pjrt_topology =
      reinterpret_cast<PJRT_TopologyDescription*>(create_args.topology);
  ASSERT_NE(pjrt_topology, nullptr);

  const PJRT_Layouts_Extension* layouts_extension =
      pjrt::FindExtension<PJRT_Layouts_Extension>(
          pjrt_api, PJRT_Extension_Type::PJRT_Extension_Type_Layouts);
  ASSERT_NE(layouts_extension, nullptr);
  ASSERT_NE(layouts_extension->PJRT_Layouts_PJRT_Topology_GetDefaultLayout,
            nullptr);

  PJRT_Layouts_PJRT_Topology_GetDefaultLayout_Args layout_args;
  layout_args.struct_size =
      PJRT_Layouts_PJRT_Topology_GetDefaultLayout_Args_STRUCT_SIZE;
  layout_args.extension_start = nullptr;
  layout_args.topology_description = pjrt_topology;
  layout_args.type = PJRT_Buffer_Type::PJRT_Buffer_Type_F32;
  int64_t dims[] = {2, 3};
  layout_args.dims = dims;
  layout_args.num_dims = 2;
  layout_args.layout = nullptr;

  error = layouts_extension->PJRT_Layouts_PJRT_Topology_GetDefaultLayout(
      &layout_args);
  EXPECT_EQ(error, nullptr);
  ASSERT_NE(layout_args.layout, nullptr);

  PJRT_Layouts_MemoryLayout_Serialize_Args serialize_args;
  serialize_args.extension_start = nullptr;
  serialize_args.struct_size =
      PJRT_Layouts_MemoryLayout_Serialize_Args_STRUCT_SIZE;
  serialize_args.layout = layout_args.layout;
  error = PJRT_Layouts_MemoryLayout_Serialize(&serialize_args);
  EXPECT_EQ(error, nullptr);
  std::string serialized(serialize_args.serialized_bytes,
                         serialize_args.serialized_bytes_size);
  EXPECT_EQ(serialized, "{1,0}");

  if (serialize_args.serialized_layout_deleter) {
    serialize_args.serialized_layout_deleter(serialize_args.serialized_layout);
  }

  PJRT_Layouts_MemoryLayout_Destroy_Args destroy_layout_args;
  destroy_layout_args.struct_size =
      PJRT_Layouts_MemoryLayout_Destroy_Args_STRUCT_SIZE;
  destroy_layout_args.extension_start = nullptr;
  destroy_layout_args.layout = layout_args.layout;
  error = layouts_extension->PJRT_Layouts_MemoryLayout_Destroy(
      &destroy_layout_args);
  EXPECT_EQ(error, nullptr);

  PJRT_TopologyDescription_Destroy_Args destroy_args;
  destroy_args.struct_size = PJRT_TopologyDescription_Destroy_Args_STRUCT_SIZE;
  destroy_args.extension_start = nullptr;
  destroy_args.topology = pjrt_topology;
  PJRT_Error* destroy_error =
      pjrt_api->PJRT_TopologyDescription_Destroy(&destroy_args);
  EXPECT_EQ(destroy_error, nullptr) << GetErrorMessage(destroy_error, pjrt_api);
}

void TestCustomCallV2() {}

TEST(PjrtCApiGpuExtensionTest, CustomCallUntyped) {
  PJRT_Gpu_Register_Custom_Call_Args args{};
  args.struct_size = PJRT_Gpu_Register_Custom_Call_Args_STRUCT_SIZE;
  std::string function_name = "untyped_function_name";
  args.function_name = function_name.c_str();
  args.function_name_size = function_name.size();
  args.api_version = 0;
  args.handler_instantiate = nullptr;
  args.handler_prepare = nullptr;
  args.handler_initialize = nullptr;
  args.handler_execute = reinterpret_cast<void*>(&TestCustomCallV2);
  args.traits = 0;
  auto api = GetPjrtApi();
  const PJRT_Extension_Base* next = api->extension_start;
  while (next != nullptr &&
         next->type !=
             PJRT_Extension_Type::PJRT_Extension_Type_Gpu_Custom_Call) {
    next = next->next;
  }
  ASSERT_NE(next, nullptr);

  PJRT_Error* error =
      reinterpret_cast<const PJRT_Gpu_Custom_Call*>(next)->custom_call(&args);

  CHECK_EQ(error, nullptr);
  void* custom_call = xla::CustomCallTargetRegistry::Global()->Lookup(
      function_name, stream_executor::GpuPlatformName());
  EXPECT_EQ(custom_call, reinterpret_cast<void*>(&TestCustomCallV2));
}

TEST(PjrtCApiGpuExtensionTest, CustomCallTyped) {
  static constexpr auto* noop = +[] { return xla::ffi::Error::Success(); };
  XLA_FFI_DEFINE_HANDLER(kNoop, noop, xla::ffi::Ffi::Bind());

  PJRT_Gpu_Register_Custom_Call_Args args{};
  args.struct_size = PJRT_Gpu_Register_Custom_Call_Args_STRUCT_SIZE;
  std::string function_name = "typed_function_name";
  args.function_name = function_name.c_str();
  args.function_name_size = function_name.size();
  args.api_version = 1;
  args.handler_instantiate = nullptr;
  args.handler_prepare = nullptr;
  args.handler_initialize = nullptr;
  args.handler_execute = reinterpret_cast<void*>(kNoop);
  args.traits = 0;
  auto api = GetPjrtApi();
  const PJRT_Extension_Base* next = api->extension_start;
  while (next != nullptr &&
         next->type !=
             PJRT_Extension_Type::PJRT_Extension_Type_Gpu_Custom_Call) {
    next = next->next;
  }
  ASSERT_NE(next, nullptr);

  PJRT_Error* error =
      reinterpret_cast<const PJRT_Gpu_Custom_Call*>(next)->custom_call(&args);

  CHECK_EQ(error, nullptr);
  auto registration =
      xla::ffi::FindHandler(function_name, stream_executor::GpuPlatformName())
          .value();
  EXPECT_EQ(reinterpret_cast<void*>(registration.bundle.execute), kNoop);
}

const PJRT_Gpu_Custom_Call* FindGpuCustomCallExtension(const PJRT_Api* api) {
  const PJRT_Extension_Base* next = api->extension_start;
  while (next != nullptr &&
         next->type !=
             PJRT_Extension_Type::PJRT_Extension_Type_Gpu_Custom_Call) {
    next = next->next;
  }
  return reinterpret_cast<const PJRT_Gpu_Custom_Call*>(next);
}

TEST(PjrtCApiGpuExtensionTest, CustomCallTypedWithTraits) {
  static constexpr auto* noop = +[] { return xla::ffi::Error::Success(); };
  XLA_FFI_DEFINE_HANDLER(kNoop, noop, xla::ffi::Ffi::Bind());

  PJRT_Gpu_Register_Custom_Call_Args args{};
  args.struct_size = PJRT_Gpu_Register_Custom_Call_Args_STRUCT_SIZE;
  std::string function_name = "typed_function_name_with_traits";
  args.function_name = function_name.c_str();
  args.function_name_size = function_name.size();
  args.api_version = 1;
  args.handler_instantiate = nullptr;
  args.handler_prepare = nullptr;
  args.handler_initialize = nullptr;
  args.handler_execute = reinterpret_cast<void*>(kNoop);
  args.traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;
  const PJRT_Gpu_Custom_Call* ext = FindGpuCustomCallExtension(GetPjrtApi());
  ASSERT_NE(ext, nullptr);
  ASSERT_GE(ext->base.struct_size,
            PJRT_STRUCT_SIZE(PJRT_Gpu_Custom_Call, custom_call_handles_traits));
  ASSERT_TRUE(ext->custom_call_handles_traits);

  PJRT_Error* error = ext->custom_call(&args);

  CHECK_EQ(error, nullptr);
  auto registration =
      xla::ffi::FindHandler(function_name, stream_executor::GpuPlatformName())
          .value();
  EXPECT_EQ(reinterpret_cast<void*>(registration.bundle.execute), kNoop);
  EXPECT_EQ(registration.metadata.traits &
                XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE,
            XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE);
}

TEST(PjrtCApiGpuExtensionTest, CustomCallPreV3StructSizeIgnoresTraits) {
  static constexpr auto* noop = +[] { return xla::ffi::Error::Success(); };
  XLA_FFI_DEFINE_HANDLER(kNoop, noop, xla::ffi::Ffi::Bind());

  PJRT_Gpu_Register_Custom_Call_Args args{};
  // Pre-v3 args struct size: `traits` is not part of the struct the caller
  // passed, so custom_call must not read it (treats it as 0) even though the
  // field happens to be set in memory below.
  args.struct_size =
      PJRT_STRUCT_SIZE(PJRT_Gpu_Register_Custom_Call_Args, handler_execute);
  std::string function_name = "typed_function_name_pre_v3_traits";
  args.function_name = function_name.c_str();
  args.function_name_size = function_name.size();
  args.api_version = 1;
  args.handler_instantiate = nullptr;
  args.handler_prepare = nullptr;
  args.handler_initialize = nullptr;
  args.handler_execute = reinterpret_cast<void*>(kNoop);
  args.traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;
  const PJRT_Gpu_Custom_Call* ext = FindGpuCustomCallExtension(GetPjrtApi());
  ASSERT_NE(ext, nullptr);

  PJRT_Error* error = ext->custom_call(&args);

  CHECK_EQ(error, nullptr);
  auto registration =
      xla::ffi::FindHandler(function_name, stream_executor::GpuPlatformName())
          .value();
  EXPECT_EQ(reinterpret_cast<void*>(registration.bundle.execute), kNoop);
  EXPECT_EQ(registration.metadata.traits &
                XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE,
            0);
}

TEST(PjrtCApiGpuExtensionTest, CustomCallTypedWithRecord) {
  static constexpr auto* noop = +[] { return xla::ffi::Error::Success(); };
  XLA_FFI_DEFINE_HANDLER(kExecute, noop, xla::ffi::Ffi::Bind());
  XLA_FFI_DEFINE_HANDLER(kRecord, noop, xla::ffi::Ffi::BindRecord());

  PJRT_Gpu_Register_Custom_Call_Args args{};
  args.struct_size = PJRT_Gpu_Register_Custom_Call_Args_STRUCT_SIZE;
  std::string function_name = "typed_function_name_with_record";
  args.function_name = function_name.c_str();
  args.function_name_size = function_name.size();
  args.api_version = 1;
  args.handler_execute = reinterpret_cast<void*>(kExecute);
  args.handler_record = reinterpret_cast<void*>(kRecord);
  args.traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;

  const PJRT_Api* api = GetPjrtApi();
  const PJRT_Gpu_Custom_Call* ext = FindGpuCustomCallExtension(api);
  ASSERT_NE(ext, nullptr);
  ASSERT_GE(ext->base.struct_size,
            PJRT_STRUCT_SIZE(PJRT_Gpu_Custom_Call, custom_call_handles_record));
  ASSERT_TRUE(ext->custom_call_handles_record);
  PJRT_Error* error = ext->custom_call(&args);
  ASSERT_EQ(error, nullptr) << GetErrorMessage(error, api);

  ASSERT_OK_AND_ASSIGN(
      auto registration,
      xla::ffi::FindHandler(function_name, stream_executor::GpuPlatformName()));
  EXPECT_EQ(registration.bundle.execute, kExecute);
  EXPECT_EQ(registration.bundle.record, kRecord);
  EXPECT_EQ(registration.metadata.traits &
                XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE,
            XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE);
}

TEST(PjrtCApiGpuExtensionTest, CustomCallPreV4StructSizeIgnoresRecord) {
  static constexpr auto* noop = +[] { return xla::ffi::Error::Success(); };
  XLA_FFI_DEFINE_HANDLER(kExecute, noop, xla::ffi::Ffi::Bind());
  XLA_FFI_DEFINE_HANDLER(kRecord, noop, xla::ffi::Ffi::BindRecord());

  PJRT_Gpu_Register_Custom_Call_Args args{};
  args.struct_size =
      PJRT_STRUCT_SIZE(PJRT_Gpu_Register_Custom_Call_Args, traits);
  std::string function_name = "typed_function_name_pre_v4_record";
  args.function_name = function_name.c_str();
  args.function_name_size = function_name.size();
  args.api_version = 1;
  args.handler_execute = reinterpret_cast<void*>(kExecute);
  // This field is outside the caller's declared struct size and must be
  // ignored.
  args.handler_record = reinterpret_cast<void*>(kRecord);
  args.traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;

  const PJRT_Api* api = GetPjrtApi();
  const PJRT_Gpu_Custom_Call* ext = FindGpuCustomCallExtension(api);
  ASSERT_NE(ext, nullptr);
  PJRT_Error* error = ext->custom_call(&args);
  ASSERT_EQ(error, nullptr) << GetErrorMessage(error, api);

  ASSERT_OK_AND_ASSIGN(
      auto registration,
      xla::ffi::FindHandler(function_name, stream_executor::GpuPlatformName()));
  EXPECT_EQ(registration.bundle.execute, kExecute);
  EXPECT_EQ(registration.bundle.record, nullptr);
  EXPECT_EQ(registration.metadata.traits &
                XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE,
            XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE);
}

// The legacy (api_version 0) registry cannot carry traits, so a non-zero
// traits value is ignored rather than rejected -- real callers (e.g. the JAX
// CUDA plugin) register untyped handlers with traits set, and erroring would
// break their plugin initialization.
TEST(PjrtCApiGpuExtensionTest, CustomCallUntypedIgnoresTraits) {
  PJRT_Gpu_Register_Custom_Call_Args args{};
  args.struct_size = PJRT_Gpu_Register_Custom_Call_Args_STRUCT_SIZE;
  std::string function_name = "untyped_function_name_with_traits";
  args.function_name = function_name.c_str();
  args.function_name_size = function_name.size();
  args.api_version = 0;
  args.handler_instantiate = nullptr;
  args.handler_prepare = nullptr;
  args.handler_initialize = nullptr;
  args.handler_execute = reinterpret_cast<void*>(&TestCustomCallV2);
  args.traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;
  auto api = GetPjrtApi();
  const PJRT_Gpu_Custom_Call* ext = FindGpuCustomCallExtension(api);
  ASSERT_NE(ext, nullptr);

  PJRT_Error* error = ext->custom_call(&args);

  CHECK_EQ(error, nullptr);
  void* custom_call = xla::CustomCallTargetRegistry::Global()->Lookup(
      function_name, stream_executor::GpuPlatformName());
  EXPECT_EQ(custom_call, reinterpret_cast<void*>(&TestCustomCallV2));
}

TEST(PjrtCApiGpuExtensionTest,
     CustomCallDuplicateRegistrationWithDifferentTraitsReturnsError) {
  static constexpr auto* noop = +[] { return xla::ffi::Error::Success(); };
  XLA_FFI_DEFINE_HANDLER(kNoop, noop, xla::ffi::Ffi::Bind());

  PJRT_Gpu_Register_Custom_Call_Args args{};
  args.struct_size = PJRT_Gpu_Register_Custom_Call_Args_STRUCT_SIZE;
  std::string function_name = "duplicate_fn_with_conflicting_traits";
  args.function_name = function_name.c_str();
  args.function_name_size = function_name.size();
  args.api_version = 1;
  args.handler_instantiate = nullptr;
  args.handler_prepare = nullptr;
  args.handler_initialize = nullptr;
  args.handler_execute = reinterpret_cast<void*>(kNoop);
  args.traits = 0;
  const PJRT_Gpu_Custom_Call* ext = FindGpuCustomCallExtension(GetPjrtApi());
  ASSERT_NE(ext, nullptr);

  PJRT_Error* error = ext->custom_call(&args);
  ASSERT_EQ(error, nullptr);

  // Register again with different traits; must return a non-null error.
  args.traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;
  PJRT_Error* duplicate_error = ext->custom_call(&args);
  EXPECT_NE(duplicate_error, nullptr);

  PJRT_Error_Destroy_Args error_destroy_args;
  error_destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
  error_destroy_args.extension_start = nullptr;
  error_destroy_args.error = duplicate_error;
  GetPjrtApi()->PJRT_Error_Destroy(&error_destroy_args);
}

}  // namespace
}  // namespace pjrt
