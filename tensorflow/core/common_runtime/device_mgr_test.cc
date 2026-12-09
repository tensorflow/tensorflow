/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/core/common_runtime/device_mgr.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/memory/memory.h"
#include "tensorflow/core/framework/device.h"
#include "tensorflow/core/framework/resource_base.h"
#include "tensorflow/core/framework/resource_mgr.h"
#include "tensorflow/core/lib/core/status.h"
#include "tensorflow/core/platform/test.h"

namespace tensorflow {
namespace {

// Return a fake device with the specified type and name.
static Device* CreateDevice(const char* type, const char* name) {
  class FakeDevice : public Device {
   public:
    explicit FakeDevice(const DeviceAttributes& attr) : Device(nullptr, attr) {}
    absl::Status Sync() override { return absl::OkStatus(); }
    Allocator* GetAllocator(AllocatorAttributes) override { return nullptr; }
  };
  DeviceAttributes attr;
  attr.set_name(name);
  attr.set_device_type(type);
  return new FakeDevice(attr);
}

TEST(StaticDeviceMgr, NoCPUDevice) {
  std::unique_ptr<Device> d0(CreateDevice("GPU", "/device:GPU:0"));
  std::unique_ptr<Device> d1(CreateDevice("GPU", "/device:GPU:1"));
  std::vector<std::unique_ptr<Device>> devices;
  devices.emplace_back(std::move(d0));
  devices.emplace_back(std::move(d1));
  StaticDeviceMgr lm(std::move(devices));
  EXPECT_EQ(lm.HostCPU(), nullptr);
}

TEST(StaticDeviceMgr, SomeCPUDevice) {
  std::unique_ptr<Device> d0(CreateDevice("GPU", "/device:GPU:0"));
  std::unique_ptr<Device> d1(CreateDevice("GPU", "/device:GPU:1"));
  std::unique_ptr<Device> d2(CreateDevice("CPU", "/device:CPU:0"));
  Device* d2_ptr = d2.get();
  std::vector<std::unique_ptr<Device>> devices;
  devices.emplace_back(std::move(d0));
  devices.emplace_back(std::move(d1));
  devices.emplace_back(std::move(d2));
  StaticDeviceMgr lm(std::move(devices));
  EXPECT_EQ(lm.HostCPU(), d2_ptr);
}

TEST(StaticDeviceMgr, ClearResourceMgrs) {
  class DummyResource : public ResourceBase {
   public:
    explicit DummyResource(bool* destroyed) : destroyed_(destroyed) {}
    ~DummyResource() override { *destroyed_ = true; }
    std::string DebugString() const override { return "DummyResource"; }

   private:
    bool* destroyed_;
  };

  bool d0_destroyed = false;
  bool d1_destroyed = false;
  std::unique_ptr<Device> d0(CreateDevice("CPU", "/device:CPU:0"));
  std::unique_ptr<Device> d1(CreateDevice("GPU", "/device:GPU:0"));
  Device* d0_ptr = d0.get();
  Device* d1_ptr = d1.get();
  std::vector<std::unique_ptr<Device>> devices;
  devices.emplace_back(std::move(d0));
  devices.emplace_back(std::move(d1));
  StaticDeviceMgr dm(std::move(devices));

  ASSERT_TRUE(d0_ptr->resource_manager()
                  ->Create("c0", "r0", new DummyResource(&d0_destroyed))
                  .ok());
  ASSERT_TRUE(d1_ptr->resource_manager()
                  ->Create("c1", "r1", new DummyResource(&d1_destroyed))
                  .ok());
  EXPECT_FALSE(d0_destroyed);
  EXPECT_FALSE(d1_destroyed);

  dm.ClearResourceMgrs();
  EXPECT_TRUE(d0_destroyed);
  EXPECT_TRUE(d1_destroyed);
}

}  // namespace
}  // namespace tensorflow
