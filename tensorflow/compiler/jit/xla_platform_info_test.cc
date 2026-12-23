/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/compiler/jit/xla_platform_info.h"

#include <memory>

#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/synchronization/barrier.h"
#include "tensorflow/compiler/jit/device_compilation_profiler.h"
#include "tensorflow/compiler/jit/device_compiler.h"
#include "tensorflow/compiler/jit/flags.h"
#include "tensorflow/compiler/jit/test_util.h"
#include "tensorflow/compiler/tf2xla/xla_op_registry.h"
#include "xla/client/local_client.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/statusor.h"
#include "tensorflow/core/framework/device_base.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/platform/refcount.h"
#include "tensorflow/core/protobuf/error_codes.pb.h"
#include "tensorflow/core/tfrt/common/create_pjrt_client_util.h"
#include "tensorflow/core/tfrt/common/pjrt_util.h"
#include "tensorflow/core/tpu/tpu_defs.h"

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM
#include <atomic>
#include <string>

#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "tensorflow/core/util/device_name_utils.h"
#endif

namespace tensorflow {
namespace {
using XlaDeviceCompiler =
    DeviceCompiler<xla::LocalExecutable, xla::LocalClient>;
using PjRtDeviceCompiler =
    DeviceCompiler<xla::PjRtLoadedExecutable, xla::PjRtClient>;

class XlaPlatformInfoTest : public ::testing::Test {
 protected:
  void SetUp() override {
    tensorflow::GetXlaDeviceFlags()->tf_xla_enable_xla_devices = true;
    tensorflow::GetMarkForCompilationPassFlags()
        ->tf_xla_persistent_cache_directory = "";
    tensorflow::GetMarkForCompilationPassFlags()
        ->tf_xla_persistent_cache_device_types = "";
  }

  DeviceSetup device_setup_;
};

class StubDevice : public DeviceBase {
 public:
  StubDevice() : DeviceBase(nullptr) {}
};

// Verifies that `a` and `b` can execute concurrently without blocking each
// other (deadlocks on the barrier if both acquire the same mutex).
void RunConcurrently(const XlaPlatformInfo& a, const XlaPlatformInfo& b,
                     bool should_lock_b = true) {
  absl::Barrier barrier(2);
  std::unique_ptr<tsl::Thread> t1(tsl::Env::Default()->StartThread(
      tsl::ThreadOptions(), "lock_worker", [&] {
        a.RunWithGpuComputeStreamLock(/*should_lock=*/true,
                                      [&] { barrier.Block(); });
      }));
  b.RunWithGpuComputeStreamLock(should_lock_b, [&] { barrier.Block(); });
}

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM
class FakeGpuDevice : public DeviceBase {
 public:
  FakeGpuDevice(const DeviceBase::AcceleratorDeviceInfo* dev_info,
                const std::string& name)
      : DeviceBase(nullptr) {
    CHECK(DeviceNameUtils::ParseFullName(name, &parsed_name_));
    set_tensorflow_accelerator_device_info(
        const_cast<DeviceBase::AcceleratorDeviceInfo*>(dev_info));
  }
  const std::string& device_type() const override { return device_type_; }
  const DeviceNameUtils::ParsedName& parsed_name() const override {
    return parsed_name_;
  }

 private:
  std::string device_type_ = DEVICE_GPU;
  DeviceNameUtils::ParsedName parsed_name_;
};

TEST_F(XlaPlatformInfoTest, BuildXlaDeviceCompilerXlaDeviceMetadata) {
  device_setup_.AddDevicesAndSetUp({DEVICE_XLA_GPU});

  Device* device = device_setup_.GetDevice(DEVICE_XLA_GPU);
  const XlaDevice::Metadata* metadata = nullptr;
  CHECK_OK(XlaDevice::GetMetadataFromDevice(device, &metadata));
  XlaPlatformInfo platform_info = XlaPlatformInfoFromDevice(device);

  TF_ASSERT_OK_AND_ASSIGN(
      DeviceType compilation_device_type,
      GetCompilationDeviceType(platform_info.device_type()));

  XlaDeviceCompiler* xla_device_compiler = nullptr;
  TF_EXPECT_OK(BuildXlaDeviceCompiler(device, device_setup_.flr(),
                                      platform_info, compilation_device_type,
                                      &xla_device_compiler));
  core::ScopedUnref xla_device_compiler_ref(xla_device_compiler);

  EXPECT_EQ(xla_device_compiler->device_type(), metadata->jit_device_type());
  EXPECT_EQ(xla_device_compiler->client(), metadata->client());
}

TEST_F(XlaPlatformInfoTest, BuildXlaDeviceCompilerXlaDeviceCacheEnabled) {
  tensorflow::GetMarkForCompilationPassFlags()
      ->tf_xla_persistent_cache_directory = "/tmp/xla_cache";
  tensorflow::GetMarkForCompilationPassFlags()
      ->tf_xla_persistent_cache_device_types = DEVICE_XLA_GPU;
  device_setup_.AddDevicesAndSetUp({DEVICE_XLA_GPU});

  Device* device = device_setup_.GetDevice(DEVICE_XLA_GPU);
  const XlaDevice::Metadata* metadata = nullptr;
  CHECK_OK(XlaDevice::GetMetadataFromDevice(device, &metadata));
  XlaPlatformInfo platform_info = XlaPlatformInfoFromDevice(device);

  TF_ASSERT_OK_AND_ASSIGN(
      DeviceType compilation_device_type,
      GetCompilationDeviceType(platform_info.device_type()));

  XlaDeviceCompiler* xla_device_compiler = nullptr;
  TF_EXPECT_OK(BuildXlaDeviceCompiler(device, device_setup_.flr(),
                                      platform_info, compilation_device_type,
                                      &xla_device_compiler));
  core::ScopedUnref xla_device_compiler_ref(xla_device_compiler);

  EXPECT_EQ(xla_device_compiler->device_type(), metadata->jit_device_type());
  EXPECT_EQ(xla_device_compiler->client(), metadata->client());
  EXPECT_EQ(xla_device_compiler->persistor()->persistent_cache_directory(),
            "/tmp/xla_cache");
}

TEST_F(XlaPlatformInfoTest, BuildXlaDeviceCompilerNonXlaDevice) {
  device_setup_.AddDevicesAndSetUp({DEVICE_GPU});
  Device* device = device_setup_.GetDevice(DEVICE_GPU);

  XlaPlatformInfo platform_info = XlaPlatformInfoFromDevice(device);
  TF_ASSERT_OK_AND_ASSIGN(
      DeviceType compilation_device_type,
      GetCompilationDeviceType(platform_info.device_type()));
  XlaDeviceCompiler* xla_device_compiler = nullptr;
  TF_EXPECT_OK(BuildXlaDeviceCompiler(device, device_setup_.flr(),
                                      platform_info, compilation_device_type,
                                      &xla_device_compiler));
  core::ScopedUnref xla_device_compiler_ref(xla_device_compiler);

  EXPECT_EQ(xla_device_compiler->device_type(), DeviceType(DEVICE_GPU_XLA_JIT));
  EXPECT_TRUE(xla_device_compiler->client() != nullptr);
}

TEST_F(XlaPlatformInfoTest, GetOrCreatePjRtDeviceCompilerAndProfilerXlaDevice) {
  DeviceType device_type = DeviceType(DEVICE_XLA_GPU);
  device_setup_.AddDevicesAndSetUp({device_type.type()});

  Device* device = device_setup_.GetDevice(device_type.type());
  const XlaDevice::Metadata* metadata = nullptr;
  CHECK_OK(XlaDevice::GetMetadataFromDevice(device, &metadata));
  XlaPlatformInfo platform_info = XlaPlatformInfoFromDevice(device);

  ResourceMgr resource_mgr("");
  OpKernelContext::Params params;
  params.resource_manager = &resource_mgr;
  params.device = device;
  OpKernelContext ctx(&params, 0);

  PjRtDeviceCompiler* pjrt_device_compiler = nullptr;
  DeviceCompilationProfiler* profiler = nullptr;
  TF_EXPECT_OK(GetOrCreatePjRtDeviceCompilerAndProfiler(
      ctx, platform_info, device_setup_.flr(), &pjrt_device_compiler,
      &profiler));
  core::ScopedUnref pjrt_device_compiler_ref(pjrt_device_compiler);
  core::ScopedUnref profiler_ref(profiler);

  TF_ASSERT_OK_AND_ASSIGN(auto pjrt_client, GetOrCreatePjRtClient(device_type));
  EXPECT_EQ(pjrt_device_compiler->device_type(), metadata->jit_device_type());
  EXPECT_EQ(pjrt_device_compiler->client(), pjrt_client);
}

TEST_F(XlaPlatformInfoTest,
       GetOrCreatePjRtDeviceCompilerAndProfilerGpuDeviceCacheEnabled) {
  tensorflow::GetMarkForCompilationPassFlags()
      ->tf_xla_persistent_cache_directory = "/tmp/xla_cache";
  tensorflow::GetMarkForCompilationPassFlags()
      ->tf_xla_persistent_cache_device_types = DEVICE_GPU_XLA_JIT;
  device_setup_.AddDevicesAndSetUp({DEVICE_GPU});
  Device* device = device_setup_.GetDevice(DEVICE_GPU);
  XlaPlatformInfo platform_info = XlaPlatformInfoFromDevice(device);

  ResourceMgr resource_mgr("");
  OpKernelContext::Params params;
  params.resource_manager = &resource_mgr;
  params.device = device;
  OpKernelContext ctx(&params, 0);

  PjRtDeviceCompiler* pjrt_device_compiler = nullptr;
  DeviceCompilationProfiler* profiler = nullptr;
  TF_EXPECT_OK(GetOrCreatePjRtDeviceCompilerAndProfiler(
      ctx, platform_info, device_setup_.flr(), &pjrt_device_compiler,
      &profiler));
  EXPECT_EQ(pjrt_device_compiler->persistor()->persistent_cache_directory(),
            "/tmp/xla_cache");
  core::ScopedUnref pjrt_device_compiler_ref(pjrt_device_compiler);
  core::ScopedUnref profiler_ref(profiler);
}

TEST_F(XlaPlatformInfoTest, RunWithGpuComputeStreamLockSameDeviceExcludes) {
  device_setup_.AddDevicesAndSetUp({DEVICE_GPU});
  Device* gpu = device_setup_.GetDevice(DEVICE_GPU);
  ASSERT_NE(gpu->tensorflow_accelerator_device_info(), nullptr);
  EXPECT_EQ(
      gpu->tensorflow_accelerator_device_info()->compute_stream_enqueue_mu,
      GetGpuComputeStreamEnqueueMutex(DEVICE_GPU, 0));
  XlaPlatformInfo info_a = XlaPlatformInfoFromDevice(gpu);
  XlaPlatformInfo info_b = XlaPlatformInfoFromDevice(gpu);
  EXPECT_TRUE(info_a.has_gpu_compute_stream_lock());

  absl::Notification t1_entered;
  std::atomic<bool> t1_exited{false};
  std::unique_ptr<tsl::Thread> t1(tsl::Env::Default()->StartThread(
      tsl::ThreadOptions(), "same_device_lock_worker", [&] {
        info_a.RunWithGpuComputeStreamLock(/*should_lock=*/true, [&] {
          t1_entered.Notify();
          absl::SleepFor(absl::Milliseconds(20));
          t1_exited.store(true);
        });
      }));
  t1_entered.WaitForNotification();
  info_b.RunWithGpuComputeStreamLock(
      /*should_lock=*/true, [&] { EXPECT_TRUE(t1_exited.load()); });
}

TEST_F(XlaPlatformInfoTest,
       RunWithGpuComputeStreamLockDifferentDevicesDoNotBlock) {
  device_setup_.AddDevicesAndSetUp({DEVICE_GPU, DEVICE_XLA_GPU});
  Device* gpu = device_setup_.GetDevice(DEVICE_GPU);
  Device* xla_gpu = device_setup_.GetDevice(DEVICE_XLA_GPU);

  XlaPlatformInfo gpu_info = XlaPlatformInfoFromDevice(gpu);
  XlaPlatformInfo xla_gpu_info = XlaPlatformInfoFromDevice(xla_gpu);
  EXPECT_TRUE(xla_gpu_info.has_gpu_compute_stream_lock());
  RunConcurrently(gpu_info, xla_gpu_info);

  FakeGpuDevice vgpu0(gpu->tensorflow_accelerator_device_info(),
                      "/job:localhost/replica:0/task:0/device:GPU:0");
  FakeGpuDevice vgpu1(gpu->tensorflow_accelerator_device_info(),
                      "/job:localhost/replica:0/task:0/device:GPU:1");
  XlaPlatformInfo info0 = XlaPlatformInfoFromDevice(&vgpu0);
  XlaPlatformInfo info1 = XlaPlatformInfoFromDevice(&vgpu1);
  EXPECT_TRUE(info0.has_gpu_compute_stream_lock());
  EXPECT_TRUE(info1.has_gpu_compute_stream_lock());
  RunConcurrently(info0, info1);
}

TEST_F(XlaPlatformInfoTest,
       RunWithGpuComputeStreamLockShouldLockFalseDoesNotBlock) {
  device_setup_.AddDevicesAndSetUp({DEVICE_GPU});
  XlaPlatformInfo info =
      XlaPlatformInfoFromDevice(device_setup_.GetDevice(DEVICE_GPU));
  RunConcurrently(info, info, /*should_lock_b=*/false);
}
#endif

TEST_F(XlaPlatformInfoTest,
       RunWithGpuComputeStreamLockNonGpuDevicesDoNotBlock) {
  device_setup_.AddDevicesAndSetUp({DEVICE_CPU});
  XlaPlatformInfo cpu_info =
      XlaPlatformInfoFromDevice(device_setup_.GetDevice(DEVICE_CPU));
  EXPECT_FALSE(cpu_info.has_gpu_compute_stream_lock());
  RunConcurrently(cpu_info, cpu_info);
}

TEST_F(XlaPlatformInfoTest, BuildXlaDeviceCompilerTpuDevice) {
  DeviceType compilation_device_type = DeviceType(DEVICE_TPU_XLA_JIT);

  // Instead of creating/initializing a TPU device, create a dummy platform_info
  // and use a nullptr for Device for testing purposes. Only
  // XlaPlatformInfo::device_type() is needed to build the appropriate
  // XlaDeviceCompiler.
  Device* device = nullptr;
  XlaPlatformInfo platform_info(DeviceType(DEVICE_TPU), /*platform_id=*/nullptr,
                                /*xla_device_metadata=*/nullptr,
                                /*pjrt_device_metadata=*/nullptr,
                                /*device_allocator=*/nullptr);

  XlaDeviceCompiler* xla_device_compiler = nullptr;
  TF_EXPECT_OK(BuildXlaDeviceCompiler(device, nullptr, platform_info,
                                      compilation_device_type,
                                      &xla_device_compiler));
  core::ScopedUnref xla_device_compiler_ref(xla_device_compiler);

  EXPECT_EQ(xla_device_compiler->device_type(), compilation_device_type);
  // TFRT-TPU is used if device type is `DEVICE_TPU` and `platform_info` does
  // not have `xla_device_metadata`. XlaDeviceCompiler/xla::LocalClient is not
  // used in this case.
  EXPECT_EQ(xla_device_compiler->client(), nullptr);
}

TEST_F(XlaPlatformInfoTest, BuildXlaDeviceCompilerNoCompilationCache) {
  DeviceType compilation_device_type = DeviceType(DEVICE_TPU_XLA_JIT);
  tensorflow::GetMarkForCompilationPassFlags()
      ->tf_xla_persistent_cache_directory = "/tmp/xla_cache";
  tensorflow::GetMarkForCompilationPassFlags()
      ->tf_xla_persistent_cache_device_types = DEVICE_XLA_GPU;

  // Instead of creating/initializing a TPU device, create a dummy platform_info
  // and use a nullptr for Device for testing purposes. Only
  // XlaPlatformInfo::device_type() is needed to build the appropriate
  // XlaDeviceCompiler.
  Device* device = nullptr;
  XlaPlatformInfo platform_info(DeviceType(DEVICE_TPU), /*platform_id=*/nullptr,
                                /*xla_device_metadata=*/nullptr,
                                /*pjrt_device_metadata=*/nullptr,
                                /*device_allocator=*/nullptr);

  XlaDeviceCompiler* xla_device_compiler = nullptr;
  TF_EXPECT_OK(BuildXlaDeviceCompiler(device, nullptr, platform_info,
                                      compilation_device_type,
                                      &xla_device_compiler));
  core::ScopedUnref xla_device_compiler_ref(xla_device_compiler);

  EXPECT_EQ(xla_device_compiler->device_type(), compilation_device_type);
  // Check to make sure compilation cache path is empty.
  EXPECT_TRUE(
      xla_device_compiler->persistor()->persistent_cache_directory().empty());
}

// TODO(b/255826209): Look into using an actual TPU device for the unit test,
// and move this out of OSS.
TEST_F(XlaPlatformInfoTest,
       GetOrCreatePjRtDeviceCompilerAndProfilerTpuDeviceNoCompilationCache) {
  tensorflow::GetMarkForCompilationPassFlags()
      ->tf_xla_persistent_cache_directory = "/tmp/xla_cache";
  tensorflow::GetMarkForCompilationPassFlags()
      ->tf_xla_persistent_cache_device_types = DEVICE_GPU_XLA_JIT;
  DeviceType device_type = DeviceType(DEVICE_TPU);
  DeviceType compilation_device_type = DeviceType(DEVICE_TPU_XLA_JIT);
  // Use a CPU PjRtClient instead of a TPU one just for testing whether
  // GetOrCreatePjRtClient() is being called with the correct arguments.
  xla::CpuClientOptions options;
  options.asynchronous = true;
  options.cpu_device_count = 1;
  CHECK_OK(SetPjRtClientInTFGlobalResourceManager(
      device_type, xla::GetXlaPjrtCpuClient(options).value()));
  TF_ASSERT_OK_AND_ASSIGN(auto pjrt_client, GetOrCreatePjRtClient(device_type));

  // Instead of creating/initializing a TPU device, create a dummy platform_info
  // for testing purposes. Only XlaPlatformInfo::device_type() is needed to
  // build the appropriate PjRtDeviceCompiler.
  XlaPlatformInfo platform_info(device_type, /*platform_id=*/nullptr,
                                /*xla_device_metadata=*/nullptr,
                                /*pjrt_device_metadata=*/nullptr,
                                /*device_allocator=*/nullptr);

  OpKernelContext::Params params;
  StubDevice stub_device;
  params.device = &stub_device;
  OpKernelContext ctx(&params, 0);

  PjRtDeviceCompiler* pjrt_device_compiler = nullptr;
  DeviceCompilationProfiler* profiler = nullptr;
  TF_EXPECT_OK(GetOrCreatePjRtDeviceCompilerAndProfiler(
      ctx, platform_info, nullptr, &pjrt_device_compiler, &profiler));
  core::ScopedUnref pjrt_device_compiler_ref(pjrt_device_compiler);
  core::ScopedUnref profiler_ref(profiler);

  EXPECT_EQ(pjrt_device_compiler->device_type(), compilation_device_type);
  EXPECT_EQ(pjrt_device_compiler->client(), pjrt_client);
  EXPECT_TRUE(
      pjrt_device_compiler->persistor()->persistent_cache_directory().empty());
}

TEST_F(XlaPlatformInfoTest, GetPersistentCacheDirectoryMultiple) {
  tensorflow::GetMarkForCompilationPassFlags()
      ->tf_xla_persistent_cache_directory = "/tmp/xla_cache";
  tensorflow::GetMarkForCompilationPassFlags()
      ->tf_xla_persistent_cache_device_types = "GPU,CPU";
  DeviceType device_gpu = DeviceType(DEVICE_GPU);
  EXPECT_EQ(GetPersistentCacheDirectory(device_gpu), "/tmp/xla_cache");
  DeviceType device_cpu = DeviceType(DEVICE_CPU);
  EXPECT_EQ(GetPersistentCacheDirectory(device_cpu), "/tmp/xla_cache");
  DeviceType device_tpu = DeviceType(DEVICE_TPU);
  EXPECT_TRUE(GetPersistentCacheDirectory(device_tpu).empty());
}

TEST_F(XlaPlatformInfoTest, GetPersistentCacheDirectoryNoDeviceTypes) {
  tensorflow::GetMarkForCompilationPassFlags()
      ->tf_xla_persistent_cache_directory = "/tmp/xla_cache";
  tensorflow::GetMarkForCompilationPassFlags()
      ->tf_xla_persistent_cache_device_types = "";
  DeviceType device_gpu = DeviceType(DEVICE_GPU);
  EXPECT_EQ(GetPersistentCacheDirectory(device_gpu), "/tmp/xla_cache");
  DeviceType device_cpu = DeviceType(DEVICE_CPU);
  EXPECT_EQ(GetPersistentCacheDirectory(device_cpu), "/tmp/xla_cache");
  DeviceType device_tpu = DeviceType(DEVICE_TPU);
  EXPECT_EQ(GetPersistentCacheDirectory(device_tpu), "/tmp/xla_cache");
}

}  // namespace
}  // namespace tensorflow
