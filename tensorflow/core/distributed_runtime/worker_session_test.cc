/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/core/distributed_runtime/worker_session.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "tensorflow/core/common_runtime/device_mgr.h"
#include "tensorflow/core/framework/allocator.h"
#include "tensorflow/core/framework/device.h"
#include "tensorflow/core/framework/device_attributes.pb.h"
#include "tensorflow/core/framework/resource_base.h"
#include "tensorflow/core/framework/resource_mgr.h"
#include "tensorflow/core/platform/test.h"

namespace tensorflow {
namespace {

class FakeDevice : public Device {
 public:
  explicit FakeDevice(const DeviceAttributes& attr) : Device(nullptr, attr) {}
  absl::Status Sync() override { return absl::OkStatus(); }
  Allocator* GetAllocator(AllocatorAttributes) override { return nullptr; }
};

class DummyResource : public ResourceBase {
 public:
  explicit DummyResource(bool* destroyed) : destroyed_(destroyed) {}
  ~DummyResource() override { *destroyed_ = true; }
  std::string DebugString() const override { return "DummyResource"; }

 private:
  bool* destroyed_;
};

std::unique_ptr<StaticDeviceMgr> CreateSingleCpuDeviceMgr() {
  DeviceAttributes attr;
  attr.set_name("/job:worker/replica:0/task:0/device:CPU:0");
  attr.set_device_type("CPU");
  std::vector<std::unique_ptr<Device>> devices;
  devices.push_back(std::make_unique<FakeDevice>(attr));
  return std::make_unique<StaticDeviceMgr>(std::move(devices));
}

TEST(WorkerSessionTest, BorrowedDeviceMgrKeepsResourcesWhenNotIsolated) {
  bool destroyed = false;
  std::unique_ptr<StaticDeviceMgr> device_mgr = CreateSingleCpuDeviceMgr();
  Device* device = device_mgr->HostCPU();
  ASSERT_NE(device, nullptr);
  ASSERT_TRUE(device->resource_manager()
                  ->Create("c0", "r0", new DummyResource(&destroyed))
                  .ok());

  {
    std::shared_ptr<WorkerSession> session =
        WorkerSession::CreateWithBorrowedDeviceMgr(
            "session", "/job:worker/replica:0/task:0",
            /*worker_cache=*/nullptr, device_mgr.get(), /*graph_mgr=*/nullptr,
            /*remote_device_mgr=*/nullptr,
            [](WorkerSession*, bool, DeviceMgr*) { return nullptr; },
            /*isolate_session_state=*/false);
    EXPECT_EQ(session->device_mgr(), device_mgr.get());
  }

  EXPECT_FALSE(destroyed);
  EXPECT_EQ(device_mgr->ListDevices().size(), 1);
}

TEST(WorkerSessionTest, BorrowedDeviceMgrClearsResourcesWhenIsolated) {
  bool destroyed = false;
  std::unique_ptr<StaticDeviceMgr> device_mgr = CreateSingleCpuDeviceMgr();
  Device* device = device_mgr->HostCPU();
  ASSERT_NE(device, nullptr);
  ASSERT_TRUE(device->resource_manager()
                  ->Create("c0", "r0", new DummyResource(&destroyed))
                  .ok());

  {
    std::shared_ptr<WorkerSession> session =
        WorkerSession::CreateWithBorrowedDeviceMgr(
            "session", "/job:worker/replica:0/task:0",
            /*worker_cache=*/nullptr, device_mgr.get(), /*graph_mgr=*/nullptr,
            /*remote_device_mgr=*/nullptr,
            [](WorkerSession*, bool, DeviceMgr*) { return nullptr; },
            /*isolate_session_state=*/true);
    EXPECT_EQ(session->device_mgr(), device_mgr.get());
    EXPECT_FALSE(destroyed);
  }

  EXPECT_TRUE(destroyed);
  EXPECT_EQ(device_mgr->ListDevices().size(), 1);
}

}  // namespace
}  // namespace tensorflow
