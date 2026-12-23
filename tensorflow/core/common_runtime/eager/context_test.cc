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

#include "tensorflow/core/common_runtime/eager/context.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include "absl/base/thread_annotations.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "tensorflow/c/eager/abstract_tensor_handle.h"
#include "tensorflow/c/eager/immediate_execution_context.h"
#include "tensorflow/c/eager/immediate_execution_operation.h"
#include "tensorflow/c/eager/immediate_execution_tensor_handle.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/status.h"
#include "tensorflow/core/common_runtime/composite_device.h"
#include "tensorflow/core/common_runtime/device_mgr.h"
#include "tensorflow/core/common_runtime/eager/context_distributed_manager.h"
#include "tensorflow/core/distributed_runtime/eager/eager_client.h"
#include "tensorflow/core/framework/allocator.h"
#include "tensorflow/core/framework/function.h"
#include "tensorflow/core/framework/function.pb.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_testutil.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/platform/env.h"
#include "tensorflow/core/platform/refcount.h"
#include "tensorflow/core/platform/status.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/platform/types.h"
#include "tensorflow/core/protobuf/config.pb.h"
#include "tensorflow/core/protobuf/eager_service.pb.h"
#include "tensorflow/core/public/session_options.h"
#include "tsl/platform/refcount.h"

#if !defined(IS_MOBILE_PLATFORM)
#include "absl/cleanup/cleanup.h"
#include "tensorflow/core/distributed_runtime/call_options.h"
#include "tensorflow/core/distributed_runtime/master_env.h"
#include "tensorflow/core/distributed_runtime/server_lib.h"
#include "tensorflow/core/distributed_runtime/session_mgr.h"
#include "tensorflow/core/distributed_runtime/test_utils.h"
#include "tensorflow/core/distributed_runtime/worker_cache.h"
#include "tensorflow/core/distributed_runtime/worker_env.h"
#include "tensorflow/core/distributed_runtime/worker_interface.h"
#endif  // !IS_MOBILE_PLATFORM

namespace tensorflow {
namespace {

using ::testing::HasSubstr;

typedef FunctionDefHelper FDH;

// Return a fake device.
static Device* CreateDevice(const std::string& type, int n) {
  class FakeDevice : public Device {
   public:
    explicit FakeDevice(const DeviceAttributes& attr) : Device(nullptr, attr) {}
    absl::Status Sync() override { return absl::OkStatus(); }
    Allocator* GetAllocator(AllocatorAttributes) override { return nullptr; }
  };
  DeviceAttributes attr;
  attr.set_name("/job:localhost/replica:0/task:0/device:" + type + ":" +
                std::to_string(n));
  attr.set_device_type(type);
  return new FakeDevice(attr);
}

class EagerContextTest : public ::testing::Test {
 public:
  EagerContext* context() { return context_.get(); }

  void InitContext(const SessionOptions& opts,
                   ContextDevicePlacementPolicy policy, bool async = false,
                   tsl::core::RefCountPtr<Rendezvous> rendezvous = nullptr) {
    ASSERT_EQ(context_, nullptr);
    if (!device_manager_) {
      InitDeviceManager();
    }
    context_ = core::RefCountPtr<EagerContext>(new EagerContext(
        opts, policy, async, device_manager_.get(),
        /*device_mgr_owned=*/false, std::move(rendezvous),
        /*cluster_flr=*/nullptr, /*collective_executor_mgr=*/nullptr,
        /*run_eager_op_as_function=*/true));
  }

 protected:
  void InitDeviceManager() {
    ASSERT_EQ(device_manager_, nullptr);
    device_manager_ = std::make_unique<DynamicDeviceMgr>();
    std::vector<std::unique_ptr<Device>> added_devices;
    added_devices.emplace_back(CreateDevice(DEVICE_CPU, 0));
    added_devices.emplace_back(CreateDevice(DEVICE_CPU, 1));
    added_devices.emplace_back(CreateDevice(DEVICE_GPU, 0));
    added_devices.emplace_back(CreateDevice(DEVICE_GPU, 1));
    added_devices.emplace_back(CreateDevice(DEVICE_TPU, 0));

    TF_CHECK_OK(device_manager_->AddDevices(std::move(added_devices)));
  }

  std::unique_ptr<DynamicDeviceMgr> device_manager_;
  core::RefCountPtr<EagerContext> context_;
};

TEST_F(EagerContextTest, CompositeDevice) {
  InitContext(SessionOptions(), DEVICE_PLACEMENT_EXPLICIT);
  std::vector<std::string> underlying_devices = {
      "/job:worker/replica:0/task:0/device:CPU:0",
      "/job:worker/replica:0/task:0/device:CPU:1"};
  CompositeDevice* composite_device_0 = nullptr;
  TF_ASSERT_OK(context()->FindOrCreateCompositeDevice(underlying_devices,
                                                      /*device_name=*/"",
                                                      &composite_device_0));
  EXPECT_EQ(composite_device_0->name(),
            "/job:localhost/replica:0/task:0/device:COMPOSITE:0");
  CompositeDevice* device = nullptr;
  TF_EXPECT_OK(context()->FindCompositeDeviceFromName(
      "/job:localhost/replica:0/task:0/device:COMPOSITE:0", &device));
  EXPECT_EQ(device, composite_device_0);
  CompositeDevice* composite_device_1 = nullptr;
  TF_ASSERT_OK(context()->FindOrCreateCompositeDevice(underlying_devices,
                                                      /*device_name=*/"",
                                                      &composite_device_1));
  EXPECT_EQ(composite_device_1, composite_device_0);
  underlying_devices.push_back("/job:worker/replica:0/task:0/device:CPU:2");
  CompositeDevice* composite_device_2 = nullptr;
  TF_ASSERT_OK(context()->FindOrCreateCompositeDevice(underlying_devices,
                                                      /*device_name=*/"",
                                                      &composite_device_2));
  EXPECT_EQ(composite_device_2->name(),
            "/job:localhost/replica:0/task:0/device:COMPOSITE:1");
  TF_EXPECT_OK(context()->FindCompositeDeviceFromName(
      "/job:localhost/replica:0/task:0/device:COMPOSITE:1", &device));
  EXPECT_EQ(device, composite_device_2);

  EXPECT_TRUE(absl::IsNotFound(context()->FindCompositeDeviceFromName(
      "/job:localhost/replica:0/task:0/device:COMPOSITE:2", &device)));
}

TEST_F(EagerContextTest, CompositeDeviceWithGivenName) {
  InitContext(SessionOptions(), DEVICE_PLACEMENT_EXPLICIT);
  const std::vector<std::string> underlying_devices_0 = {
      "/job:worker/replica:0/task:0/device:CPU:0",
      "/job:worker/replica:0/task:0/device:CPU:1"};
  const std::string composite_device_name =
      "/job:worker1/replica:0/task:0/device:COMPOSITE:5";
  // Create a CompositeDevice with the given name.
  CompositeDevice* composite_device_0 = nullptr;
  TF_ASSERT_OK(context()->FindOrCreateCompositeDevice(
      underlying_devices_0, composite_device_name, &composite_device_0));
  EXPECT_EQ(composite_device_0->name(), composite_device_name);

  CompositeDevice* device = nullptr;
  TF_EXPECT_OK(
      context()->FindCompositeDeviceFromName(composite_device_name, &device));
  EXPECT_EQ(device, composite_device_0);

  std::vector<std::string> underlying_devices_1 = {
      "/job:worker/replica:0/task:0/device:CPU:1",
      "/job:worker/replica:0/task:0/device:CPU:2"};
  // Find a CompositeDevice with the given name.
  CompositeDevice* composite_device_1 = nullptr;
  TF_ASSERT_OK(context()->FindOrCreateCompositeDevice(
      underlying_devices_1, composite_device_0->name(), &composite_device_1));
  EXPECT_EQ(composite_device_1, composite_device_0);
}

TEST_F(EagerContextTest, AddFunctionDef) {
  InitContext(SessionOptions(), DEVICE_PLACEMENT_EXPLICIT);
  const Tensor kTwo = test::AsScalar<int64_t>(2);
  const FunctionDef x_times_two = FDH::Define(
      // Name
      "XTimesTwo",
      // Args
      {"x: T"},
      // Return values
      {"y: T"},
      // Attr def
      {"T: {float, double, int32, int64}"},
      // Nodes
      {
          {{"two"}, "Const", {}, {{"value", kTwo}, {"dtype", DT_INT64}}},
          {{"scale"}, "Cast", {"two"}, {{"SrcT", DT_INT64}, {"DstT", "$T"}}},
          {{"y"}, "Mul", {"x", "scale"}, {{"T", "$T"}}},
      });
  TF_EXPECT_OK(context()->AddFunctionDef(x_times_two));
}

TEST_F(EagerContextTest, AddFunctionDefRepeatSame) {
  InitContext(SessionOptions(), DEVICE_PLACEMENT_EXPLICIT);
  const Tensor kTwo = test::AsScalar<int64_t>(2);
  const FunctionDef x_times_two = FDH::Define(
      // Name
      "XTimesTwo",
      // Args
      {"x: T"},
      // Return values
      {"y: T"},
      // Attr def
      {"T: {float, double, int32, int64}"},
      // Nodes
      {
          {{"two"}, "Const", {}, {{"value", kTwo}, {"dtype", DT_INT64}}},
          {{"scale"}, "Cast", {"two"}, {{"SrcT", DT_INT64}, {"DstT", "$T"}}},
          {{"y"}, "Mul", {"x", "scale"}, {{"T", "$T"}}},
      });
  TF_EXPECT_OK(context()->AddFunctionDef(x_times_two));
  const FunctionDef x_times_two_copy = FDH::Define(
      // Name
      "XTimesTwo",
      // Args
      {"x: T"},
      // Return values
      {"y: T"},
      // Attr def
      {"T: {float, double, int32, int64}"},
      // Nodes
      {
          {{"two"}, "Const", {}, {{"value", kTwo}, {"dtype", DT_INT64}}},
          {{"scale"}, "Cast", {"two"}, {{"SrcT", DT_INT64}, {"DstT", "$T"}}},
          {{"y"}, "Mul", {"x", "scale"}, {{"T", "$T"}}},
      });
  TF_EXPECT_OK(context()->AddFunctionDef(x_times_two_copy));
}

TEST_F(EagerContextTest, AddFunctionDefRepeatDifferent) {
  InitContext(SessionOptions(), DEVICE_PLACEMENT_EXPLICIT);
  const Tensor kTwo = test::AsScalar<int64_t>(2);
  const FunctionDef x_times_two = FDH::Define(
      // Name
      "XTimesTwo",
      // Args
      {"x: T"},
      // Return values
      {"y: T"},
      // Attr def
      {"T: {float, double, int32, int64}"},
      // Nodes
      {
          {{"two"}, "Const", {}, {{"value", kTwo}, {"dtype", DT_INT64}}},
          {{"scale"}, "Cast", {"two"}, {{"SrcT", DT_INT64}, {"DstT", "$T"}}},
          {{"y"}, "Mul", {"x", "scale"}, {{"T", "$T"}}},
      });
  TF_EXPECT_OK(context()->AddFunctionDef(x_times_two));
  const Tensor kThree = test::AsScalar<int64_t>(3);
  // Same function name but body is different. This should error out.
  const FunctionDef x_times_two_copy = FDH::Define(
      // Name
      "XTimesTwo",
      // Args
      {"x: T"},
      // Return values
      {"y: T"},
      // Attr def
      {"T: {float, double, int32, int64}"},
      // Nodes
      {
          {{"two"}, "Const", {}, {{"value", kThree}, {"dtype", DT_INT64}}},
          {{"scale"}, "Cast", {"two"}, {{"SrcT", DT_INT64}, {"DstT", "$T"}}},
          {{"y"}, "Mul", {"x", "scale"}, {{"T", "$T"}}},
      });
  absl::Status s = context()->AddFunctionDef(x_times_two_copy);
  EXPECT_FALSE(s.ok());
}

TEST_F(EagerContextTest, FunctionErrorRecovery) {
  InitContext(SessionOptions(), DEVICE_PLACEMENT_EXPLICIT, /*async=*/true);
  const FunctionDef assert_and_identity = FDH::Define(
      // Name
      "AssertAndIdentity",
      // Args
      {"x: float", "condition: bool"},
      // Return values
      {"y: float"},
      // Attr def
      {},
      // Nodes
      {
          {{"assert"},
           "Assert",
           {"condition", "x"},
           {{"T", std::vector<DataType>{DT_FLOAT}}}},
          {{"y"},
           "Identity",
           {"x"},
           {{"T", DT_FLOAT}},
           /*dep=*/{"assert"}},
      });
  absl::Status s = context()->AddFunctionDef(assert_and_identity);
  auto fail_op = ImmediateOpPtr(context()->CreateOperation());
  TF_ASSERT_OK(fail_op->Reset("AssertAndIdentity",
                              "/job:localhost/replica:0/task:0/device:CPU:0"));
  Tensor float_tensor = test::AsScalar<float>(3.0);
  auto input_float = core::RefCountPtr<ImmediateExecutionTensorHandle>(
      context()->CreateLocalHandleFromTFTensor(
          float_tensor, context()->HostCPUName().c_str()));
  Tensor bool_tensor_false = test::AsScalar<bool>(false);
  auto input_bool_false = core::RefCountPtr<ImmediateExecutionTensorHandle>(
      context()->CreateLocalHandleFromTFTensor(
          bool_tensor_false, context()->HostCPUName().c_str()));
  TF_ASSERT_OK(fail_op->AddInput(input_float.get()));
  TF_ASSERT_OK(fail_op->AddInput(input_bool_false.get()));
  std::vector<AbstractTensorHandle*> retvals(1);
  int num_retvals = retvals.size();
  StatusGroup op_and_sync_status;
  op_and_sync_status.Update(
      fail_op->Execute(absl::MakeSpan(retvals), &num_retvals));
  op_and_sync_status.Update(context()->SyncExecutors());
  ASSERT_THAT(op_and_sync_status.as_summary_status().message(),
              HasSubstr("assertion failed"));
  if (retvals[0] != nullptr) {
    retvals[0]->Unref();
    retvals[0] = nullptr;
  }

  Tensor bool_tensor_true = test::AsScalar<bool>(true);
  auto input_bool_true = core::RefCountPtr<ImmediateExecutionTensorHandle>(
      context()->CreateLocalHandleFromTFTensor(
          bool_tensor_true, context()->HostCPUName().c_str()));
  auto success_op = ImmediateOpPtr(context()->CreateOperation());
  TF_ASSERT_OK(success_op->Reset(
      "AssertAndIdentity", "/job:localhost/replica:0/task:0/device:CPU:0"));
  TF_ASSERT_OK(success_op->AddInput(input_float.get()));
  TF_ASSERT_OK(success_op->AddInput(input_bool_true.get()));
  // A second run of the function should work, despite the previous failure.
  TF_ASSERT_OK(success_op->Execute(absl::MakeSpan(retvals), &num_retvals));
  TF_ASSERT_OK(context()->SyncExecutors());
  retvals[0]->Unref();
  retvals[0] = nullptr;
}

TEST_F(EagerContextTest, XlaCompileDeviceType) {
  InitContext(SessionOptions(), DEVICE_PLACEMENT_EXPLICIT, /*async=*/true);
  const Tensor kTwo = test::AsScalar<int64_t>(2);
  const FunctionDef x_times_two = FDH::Define(
      // Name
      "XTimesTwo",
      // Args
      {"x: int64"},
      // Return values
      {"y: int64"}, {},
      // Nodes
      {
          {{"two"}, "Const", {}, {{"value", kTwo}, {"dtype", DT_INT64}}},
          {{"y"}, "Mul", {"x", "two"}, {{"T", DT_INT64}}},
      });

  absl::Status s = context()->AddFunctionDef(x_times_two);
  context()->SetJitCompileRewrite(true);
  auto op = ImmediateOpPtr(context()->CreateOperation());
  TF_ASSERT_OK(
      op->Reset("XTimesTwo", "/job:localhost/replica:0/task:0/device:CPU:0"));
  Tensor int_tensor = test::AsScalar<int64_t>(3);
  auto input_int = core::RefCountPtr<ImmediateExecutionTensorHandle>(
      context()->CreateLocalHandleFromTFTensor(
          int_tensor, context()->HostCPUName().c_str()));
  TF_ASSERT_OK(op->AddInput(input_int.get()));
  std::vector<AbstractTensorHandle*> retvals(1);
  int num_retvals = retvals.size();
  TF_ASSERT_OK(op->Execute(absl::MakeSpan(retvals), &num_retvals));
  retvals[0]->Unref();
  retvals[0] = nullptr;
}

TEST_F(EagerContextTest, LocalRendezvousCreation) {
  InitContext(SessionOptions(), DEVICE_PLACEMENT_EXPLICIT);
  auto rendezvous_creator = context()->RendezvousFactory();

  // Create a new rendezvous instance.
  // Initially its ref-count is 2:
  // one added upon rendezvous creation, the other one added by EagerContext.
  tsl::core::RefCountPtr<Rendezvous> rendezvous_1;
  TF_ASSERT_OK(rendezvous_creator(1, nullptr, &rendezvous_1));
  EXPECT_EQ(rendezvous_1->RefCount(), 1);

  // Create another rendezvous instance with the same step-id.
  // This would add one more ref-count to the existing rendezvous insteance
  // insted of creating a new instance.
  tsl::core::RefCountPtr<Rendezvous> rendezvous_2;
  TF_ASSERT_OK(rendezvous_creator(1, nullptr, &rendezvous_2));
  EXPECT_EQ(rendezvous_2->RefCount(), 2);

  // Caller releases rendezvous-1.
  rendezvous_1.reset();
  EXPECT_EQ(rendezvous_2->RefCount(), 1);

  // Caller releases rendezvous-2.
  tsl::core::WeakPtr<Rendezvous> weak2{rendezvous_2.get()};
  rendezvous_2.reset();
  EXPECT_EQ(weak2.GetNewRef(), nullptr);
}

void TestGlobalRendezvous(EagerContext* context, bool reuse_global_rendezvous) {
  auto rendezvous_creator = context->RendezvousFactory(reuse_global_rendezvous);
  tsl::core::RefCountPtr<Rendezvous> rendezvous_1;
  TF_ASSERT_OK(rendezvous_creator(-1, nullptr, &rendezvous_1));
  EXPECT_EQ(rendezvous_1->RefCount(), 2);
  tsl::core::RefCountPtr<Rendezvous> rendezvous_2;
  TF_ASSERT_OK(rendezvous_creator(-1, nullptr, &rendezvous_2));
  EXPECT_EQ(rendezvous_2->RefCount(), 3);

  // Global rendezvous's ref-count should be back to 1 after resetting.
  context->ResetGlobalRendezvousForFunction();

  tsl::core::RefCountPtr<Rendezvous> rendezvous_3;
  TF_ASSERT_OK(rendezvous_creator(-1, nullptr, &rendezvous_3));
  EXPECT_EQ(rendezvous_3->RefCount(), 2);
}

TEST_F(EagerContextTest, GlobalRendezvousCreation) {
  InitContext(SessionOptions(), DEVICE_PLACEMENT_EXPLICIT);

  TestGlobalRendezvous(context(), false);
}

TEST_F(EagerContextTest, ReuseGlobalRendezvous) {
  InitContext(SessionOptions(), DEVICE_PLACEMENT_EXPLICIT);

  TestGlobalRendezvous(context(), true);
}

TEST_F(EagerContextTest, IsTensorFlowExecutorThreadTest) {
  {
    std::unique_ptr<Thread> t(tsl::Env::Default()->StartThread(
        ThreadOptions(), "tf_test",
        []() { EXPECT_TRUE(internal::IsTensorFlowExecutorThread()); }));
  }
  {
    std::unique_ptr<Thread> t(tsl::Env::Default()->StartThread(
        ThreadOptions(), "other_name",
        []() { EXPECT_FALSE(internal::IsTensorFlowExecutorThread()); }));
  }
}

class NotificationRendezvous : public Rendezvous {
 public:
  explicit NotificationRendezvous(absl::Notification* n, int64_t* thread_id)
      : n_(n), destructor_thread_id_(thread_id) {}
  ~NotificationRendezvous() override {
    if (destructor_thread_id_) {
      *destructor_thread_id_ = tsl::Env::Default()->GetCurrentThreadId();
    }
    n_->Notify();
  }

  absl::Status Send(const ParsedKey& key, const Args& args, const Tensor& val,
                    const bool is_dead) override {
    return absl::OkStatus();
  }
  void RecvAsync(const ParsedKey& key, const Args& args,
                 DoneCallback done) override {}
  void StartAbort(const absl::Status& status) override {}

 private:
  absl::Notification* n_;
  int64_t* destructor_thread_id_ = nullptr;
};

TEST_F(EagerContextTest, ReleaseOnTfThread) {
  absl::Notification n;
  int64_t rendezvous_destructor_thread_id = 0;
  int64_t tf_thread_id = 0;
  auto rendezvous = core::RefCountPtr<Rendezvous>(
      new NotificationRendezvous(&n, &rendezvous_destructor_thread_id));
  InitDeviceManager();
  InitContext(SessionOptions(), DEVICE_PLACEMENT_EXPLICIT, false,
              std::move(rendezvous));

  {
    std::unique_ptr<Thread> t(
        tsl::Env::Default()->StartThread(ThreadOptions(), "tf_test", [&]() {
          tf_thread_id = tsl::Env::Default()->GetCurrentThreadId();
          // Drop the last reference to context_. Because the thread is named
          // "tf_test", EagerContext::Release() will detach a thread to execute
          // Unref().
          context_.release()->Release();
        }));
  }

  // Wait deterministically for the detached thread to finish the deletion
  // by waiting for the EagerContext's rendezvous member to be destroyed.
  n.WaitForNotification();

  EXPECT_NE(rendezvous_destructor_thread_id, tf_thread_id);
}

#if !defined(IS_MOBILE_PLATFORM)
class AliveTestWorker : public TestWorkerInterface {
 public:
  explicit AliveTestWorker(absl::Status status) : status_(std::move(status)) {}
  void GetStatusAsync(CallOptions* opts, const GetStatusRequest* request,
                      GetStatusResponse* response, bool fail_fast,
                      StatusCallback done) override {
    done(status_);
  }

 private:
  absl::Status status_;
};

class ReleaseCountingWorkerCache : public TestWorkerCache {
 public:
  void ReleaseWorker(const std::string& target,
                     WorkerInterface* worker) override {
    ++release_count_;
    last_released_target_ = target;
    last_released_worker_ = worker;
  }

  int release_count() const { return release_count_; }
  const std::string& last_released_target() const {
    return last_released_target_;
  }
  WorkerInterface* last_released_worker() const {
    return last_released_worker_;
  }

 private:
  int release_count_ = 0;
  std::string last_released_target_;
  WorkerInterface* last_released_worker_ = nullptr;
};

class FakeServer : public ServerInterface {
 public:
  explicit FakeServer(WorkerCacheInterface* worker_cache,
                      DeviceMgr* local_device_mgr) {
    master_env_.worker_cache = worker_cache;
    worker_env_.device_mgr = local_device_mgr;
  }

  void InstallSessionMgr(std::unique_ptr<SessionMgr> session_mgr) {
    session_mgr_ = std::move(session_mgr);
    worker_env_.session_mgr = session_mgr_.get();
  }

  absl::Status Start() override { return absl::OkStatus(); }
  absl::Status Stop() override { return absl::OkStatus(); }
  absl::Status Join() override { return absl::OkStatus(); }
  const std::string target() const override { return "grpc://localhost:0"; }
  WorkerEnv* worker_env() override { return &worker_env_; }
  MasterEnv* master_env() override { return &master_env_; }
  absl::Status UpdateServerDef(const ServerDef& server_def) override {
    return absl::OkStatus();
  }
  absl::Status AddMasterEagerContextToEagerService(
      uint64_t context_id, EagerContext* context) override {
    return absl::OkStatus();
  }
  absl::Status SetCoordinationServiceAgentInstance(
      tsl::CoordinationServiceAgent* agent) override {
    return absl::OkStatus();
  }
  absl::Status StopCoordinationService() override { return absl::OkStatus(); }

 private:
  WorkerEnv worker_env_;
  MasterEnv master_env_;
  std::unique_ptr<SessionMgr> session_mgr_;  // Destroyed first.
};

TEST_F(EagerContextTest, CheckRemoteAliveWithoutServer) {
  InitContext(SessionOptions(), DEVICE_PLACEMENT_EXPLICIT);
  EagerContextDistributedManager distributed_mgr(context());
  bool is_alive = true;
  absl::Status s = distributed_mgr.CheckRemoteAlive(
      "/job:worker/replica:0/task:0", &is_alive);
  EXPECT_EQ(s.code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_FALSE(is_alive);
}

TEST_F(EagerContextTest, CheckRemoteAliveUsesSessionMgrCache) {
  InitContext(SessionOptions(), DEVICE_PLACEMENT_EXPLICIT);
  const std::string task = "/job:worker/replica:0/task:0";
  AliveTestWorker alive_worker(absl::OkStatus());
  TestWorkerCache stale_cache;  // Has no workers; must not be used.
  auto server = std::make_unique<FakeServer>(/*worker_cache=*/nullptr,
                                             context()->local_device_mgr());
  FakeServer* raw_server = server.get();
  TF_ASSERT_OK(context()->StoreCollectiveOpsServer(
      std::move(server), context()->local_device_mgr(),
      /*rpc_collective_executor_mgr=*/nullptr));
  auto teardown = absl::MakeCleanup([this, raw_server] {
    context_.reset();
    delete raw_server;
  });
  EagerContextDistributedManager distributed_mgr(context());

  bool is_alive = true;
  EXPECT_EQ(distributed_mgr.CheckRemoteAlive(task, &is_alive).code(),
            absl::StatusCode::kFailedPrecondition);
  EXPECT_FALSE(is_alive);

  auto* updated = new ReleaseCountingWorkerCache;
  updated->AddWorker(task, &alive_worker);
  auto session_mgr = std::make_unique<SessionMgr>(
      raw_server->worker_env(), "/job:localhost/replica:0/task:0",
      std::make_unique<ReleaseCountingWorkerCache>(),
      /*worker_cache_factory=*/nullptr,
      /*coordination_handler=*/nullptr);
  session_mgr->ResetDefaultWorkerCache(updated);
  raw_server->InstallSessionMgr(std::move(session_mgr));
  raw_server->master_env()->worker_cache = &stale_cache;

  TF_ASSERT_OK(distributed_mgr.CheckRemoteAlive(task, &is_alive));
  EXPECT_TRUE(is_alive);
  EXPECT_EQ(updated->release_count(), 1);
  EXPECT_EQ(updated->last_released_worker(), &alive_worker);
}

TEST_F(EagerContextTest, CheckRemoteAliveReleasesWorker) {
  InitContext(SessionOptions(), DEVICE_PLACEMENT_EXPLICIT);
  ReleaseCountingWorkerCache worker_cache;
  AliveTestWorker alive_worker(absl::OkStatus());
  AliveTestWorker dead_worker(absl::UnavailableError("worker down"));
  const std::string alive_task = "/job:worker/replica:0/task:0";
  const std::string dead_task = "/job:worker/replica:0/task:1";
  worker_cache.AddWorker(alive_task, &alive_worker);
  worker_cache.AddWorker(dead_task, &dead_worker);

  auto server = std::make_unique<FakeServer>(&worker_cache,
                                             context()->local_device_mgr());
  FakeServer* raw_server = server.get();
  TF_ASSERT_OK(context()->StoreCollectiveOpsServer(
      std::move(server), context()->local_device_mgr(),
      /*rpc_collective_executor_mgr=*/nullptr));
  // EagerContext::~EagerContext releases server_ without deleting it because
  // GrpcServer does not support clean shutdown; destroy context_ first and then
  // delete FakeServer on all exit paths so leak checks stay clean.
  auto teardown = absl::MakeCleanup([this, raw_server] {
    context_.reset();
    delete raw_server;
  });

  EagerContextDistributedManager distributed_mgr(context());
  bool is_alive = false;
  TF_ASSERT_OK(distributed_mgr.CheckRemoteAlive(alive_task, &is_alive));
  EXPECT_TRUE(is_alive);
  EXPECT_EQ(worker_cache.release_count(), 1);
  EXPECT_EQ(worker_cache.last_released_target(), alive_task);
  EXPECT_EQ(worker_cache.last_released_worker(), &alive_worker);

  TF_ASSERT_OK(distributed_mgr.CheckRemoteAlive(dead_task, &is_alive));
  EXPECT_FALSE(is_alive);
  EXPECT_EQ(worker_cache.release_count(), 2);
  EXPECT_EQ(worker_cache.last_released_target(), dead_task);
  EXPECT_EQ(worker_cache.last_released_worker(), &dead_worker);

  is_alive = true;
  absl::Status unknown = distributed_mgr.CheckRemoteAlive(
      "/job:worker/replica:0/task:9", &is_alive);
  EXPECT_EQ(unknown.code(), absl::StatusCode::kInvalidArgument);
  EXPECT_FALSE(is_alive);
  EXPECT_EQ(worker_cache.release_count(), 2);
}
#endif  // !IS_MOBILE_PLATFORM

#if !defined(IS_MOBILE_PLATFORM)

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : name_(name) {
    const char* old = std::getenv(name);
    if (old != nullptr) {
      had_old_ = true;
      old_value_ = old;
    }
    tsl::setenv(name, value, /*overwrite=*/1);
  }
  ~ScopedEnvVar() {
    if (had_old_) {
      tsl::setenv(name_.c_str(), old_value_.c_str(), /*overwrite=*/1);
    } else {
      tsl::unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  bool had_old_ = false;
  std::string old_value_;
};

class FakeSerializedEnqueueRequest final
    : public eager::SerializedEnqueueRequest {
 public:
  explicit FakeSerializedEnqueueRequest(const eager::EnqueueRequest& request)
      : context_id_(request.context_id()),
        bytes_(request.SerializeAsString()) {}

  uint64_t context_id() const override { return context_id_; }
  size_t serialized_byte_size() const override { return bytes_.size(); }
  const void* TypeTag() const override {
    static const char kTag = 0;
    return &kTag;
  }
  const std::string& bytes() const { return bytes_; }

 private:
  uint64_t context_id_;
  std::string bytes_;
};

struct BroadcastTracker {
  bool supports_preserialization = true;
  bool allow_streaming = false;
  bool hold_streaming_callbacks = false;
  absl::Status serialize_status = absl::OkStatus();
  std::string fail_get_client_target;
  std::map<std::string, absl::Status> rpc_error_by_target;

  // Optional custom gate called inside StartAsyncRpc for a target. When set,
  // `dispatch_hook(target, complete)` owns calling `complete()`.
  std::function<void(const std::string& target, std::function<void()> complete)>
      dispatch_hook;

  mutable absl::Mutex mu;
  int serialize_calls ABSL_GUARDED_BY(mu) = 0;
  int serialized_unary_calls ABSL_GUARDED_BY(mu) = 0;
  int raw_unary_calls ABSL_GUARDED_BY(mu) = 0;
  int serialized_streaming_calls ABSL_GUARDED_BY(mu) = 0;
  int raw_streaming_calls ABSL_GUARDED_BY(mu) = 0;
  int in_flight ABSL_GUARDED_BY(mu) = 0;
  int peak_in_flight ABSL_GUARDED_BY(mu) = 0;
  int completed_calls ABSL_GUARDED_BY(mu) = 0;
  std::map<std::string, std::vector<std::string>> registered_fns
      ABSL_GUARDED_BY(mu);
  std::map<std::string, std::vector<std::string>> removed_fns
      ABSL_GUARDED_BY(mu);
  std::vector<std::function<void()>> deferred_streaming_callbacks
      ABSL_GUARDED_BY(mu);

  void RecordPayloadLocked(const std::string& target,
                           const eager::EnqueueRequest& req)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu) {
    for (const auto& item : req.queue()) {
      if (item.has_register_function()) {
        registered_fns[target].push_back(
            item.register_function().function_def().signature().name());
      } else if (item.has_remove_function()) {
        removed_fns[target].push_back(item.remove_function().function_name());
      }
    }
  }

  absl::Status StatusForTarget(const std::string& target) const {
    auto it = rpc_error_by_target.find(target);
    if (it != rpc_error_by_target.end()) {
      return it->second;
    }
    return absl::OkStatus();
  }
};

class RecordingEagerClient final : public eager::EagerClient {
 public:
  RecordingEagerClient(std::string target,
                       std::shared_ptr<BroadcastTracker> tracker)
      : target_(std::move(target)), tracker_(std::move(tracker)) {}

  void CreateContextAsync(const eager::CreateContextRequest* request,
                          eager::CreateContextResponse* response,
                          StatusCallback done) override {
    done(absl::OkStatus());
  }
  void CreateContextAsync(const eager::CreateContextRequest* request,
                          eager::CreateContextResponse* response,
                          StatusCallback done, int64_t init_timeout_in_ms,
                          int retries) override {
    done(absl::OkStatus());
  }
  void UpdateContextAsync(const eager::UpdateContextRequest* request,
                          eager::UpdateContextResponse* response,
                          StatusCallback done) override {
    done(absl::OkStatus());
  }
  void WaitQueueDoneAsync(const eager::WaitQueueDoneRequest* request,
                          eager::WaitQueueDoneResponse* response,
                          StatusCallback done) override {
    done(absl::OkStatus());
  }
  void KeepAliveAsync(const eager::KeepAliveRequest* request,
                      eager::KeepAliveResponse* response,
                      StatusCallback done) override {
    done(absl::OkStatus());
  }
  void CloseContextAsync(const eager::CloseContextRequest* request,
                         eager::CloseContextResponse* response,
                         StatusCallback done) override {
    done(absl::OkStatus());
  }
  void RunComponentFunctionAsync(
      CallOptions* call_opts, const eager::RunComponentFunctionRequest* request,
      eager::RunComponentFunctionResponse* response,
      StatusCallback done) override {
    done(absl::OkStatus());
  }

  void EnqueueAsync(CallOptions* call_opts, const eager::EnqueueRequest* req,
                    eager::EnqueueResponse* response,
                    StatusCallback done) override {
    eager::EnqueueRequest copy = *req;
    DispatchUnary(/*is_serialized=*/false, std::move(copy), std::move(done));
  }

  void StreamingEnqueueAsync(bool enable_streaming_enqueue,
                             CallOptions* call_opts,
                             const eager::EnqueueRequest* req,
                             eager::EnqueueResponse* response,
                             StatusCallback done) override {
    eager::EnqueueRequest copy = *req;
    if (enable_streaming_enqueue && allow_multiple_pending_requests()) {
      DispatchStreaming(/*is_serialized=*/false, std::move(copy),
                        std::move(done));
    } else {
      absl::Notification n;
      absl::Status status;
      DispatchUnary(/*is_serialized=*/false, std::move(copy),
                    [&](const absl::Status& s) {
                      status = s;
                      n.Notify();
                    });
      n.WaitForNotification();
      done(status);
    }
  }

  absl::StatusOr<std::shared_ptr<const eager::SerializedEnqueueRequest>>
  SerializeEnqueueRequest(const eager::EnqueueRequest& request) const override {
    if (!tracker_->supports_preserialization) {
      return nullptr;
    }
    {
      absl::MutexLock lock(tracker_->mu);
      ++tracker_->serialize_calls;
    }
    if (!tracker_->serialize_status.ok()) {
      return tracker_->serialize_status;
    }
    return std::make_shared<FakeSerializedEnqueueRequest>(request);
  }

  void EnqueueSerializedAsync(CallOptions* call_opts,
                              const eager::SerializedEnqueueRequest& request,
                              eager::EnqueueResponse* response,
                              StatusCallback done) override {
    const auto& fake =
        static_cast<const FakeSerializedEnqueueRequest&>(request);
    eager::EnqueueRequest parsed;
    CHECK(parsed.ParseFromString(fake.bytes()));
    DispatchUnary(/*is_serialized=*/true, std::move(parsed), std::move(done));
  }

  bool allow_multiple_pending_requests() const override {
    return tracker_->allow_streaming;
  }

 private:
  void DispatchUnary(bool is_serialized, eager::EnqueueRequest parsed,
                     StatusCallback done) {
    {
      absl::MutexLock lock(tracker_->mu);
      if (is_serialized) {
        ++tracker_->serialized_unary_calls;
      } else {
        ++tracker_->raw_unary_calls;
      }
      ++tracker_->in_flight;
      if (tracker_->in_flight > tracker_->peak_in_flight) {
        tracker_->peak_in_flight = tracker_->in_flight;
      }
      tracker_->RecordPayloadLocked(target_, parsed);
    }

    auto status = tracker_->StatusForTarget(target_);
    auto complete = [tracker = tracker_, done = std::move(done), status]() {
      {
        absl::MutexLock lock(tracker->mu);
        --tracker->in_flight;
        ++tracker->completed_calls;
      }
      done(status);
    };

    if (tracker_->dispatch_hook) {
      tracker_->dispatch_hook(target_, std::move(complete));
    } else {
      complete();
    }
  }

  void DispatchStreaming(bool is_serialized, eager::EnqueueRequest parsed,
                         StatusCallback done) {
    auto status = tracker_->StatusForTarget(target_);
    bool defer = tracker_->hold_streaming_callbacks;
    {
      absl::MutexLock lock(tracker_->mu);
      if (is_serialized) {
        ++tracker_->serialized_streaming_calls;
      } else {
        ++tracker_->raw_streaming_calls;
      }
      tracker_->RecordPayloadLocked(target_, parsed);
      if (defer) {
        tracker_->deferred_streaming_callbacks.push_back(
            [done = std::move(done), status]() { done(status); });
        return;
      }
    }
    done(status);
  }

  std::string target_;
  std::shared_ptr<BroadcastTracker> tracker_;
};

class RecordingEagerClientCache final : public eager::EagerClientCache {
 public:
  explicit RecordingEagerClientCache(std::shared_ptr<BroadcastTracker> tracker)
      : tracker_(std::move(tracker)) {}

  absl::Status GetClient(
      const std::string& target,
      core::RefCountPtr<eager::EagerClient>* client) override {
    {
      absl::MutexLock lock(tracker_->mu);
      if (!tracker_->fail_get_client_target.empty() &&
          target == tracker_->fail_get_client_target) {
        return absl::NotFoundError(absl::StrCat("Unknown target: ", target));
      }
    }
    absl::MutexLock lock(mu_);
    auto& entry = clients_[target];
    if (entry == nullptr) {
      entry = core::RefCountPtr<eager::EagerClient>(
          new RecordingEagerClient(target, tracker_));
    }
    client->reset(entry.get());
    entry->Ref();
    return absl::OkStatus();
  }

 private:
  std::shared_ptr<BroadcastTracker> tracker_;
  absl::Mutex mu_;
  std::map<std::string, core::RefCountPtr<eager::EagerClient>> clients_
      ABSL_GUARDED_BY(mu_);
};

std::vector<std::string> MakeWorkerTargets(int count, int start_index = 0) {
  std::vector<std::string> targets;
  targets.reserve(count);
  for (int i = 0; i < count; ++i) {
    targets.push_back(
        absl::StrCat("/job:worker/replica:0/task:", start_index + i));
  }
  return targets;
}

FunctionDef MakeSimpleFunction(const std::string& name, int extra_nodes = 0) {
  FunctionDef fdef =
      FDH::Define(name, {"x: float"}, {"y: float"}, {},
                  {{{"y"}, "Identity", {"x"}, {{"T", DT_FLOAT}}}});
  for (int i = 0; i < extra_nodes; ++i) {
    NodeDef* node = fdef.add_node_def();
    node->set_name(absl::StrCat("pad_", i));
    node->set_op("Identity");
    node->add_input("x");
    (*node->mutable_attr())["T"].set_type(DT_FLOAT);
  }
  return fdef;
}

SessionOptions MakeSessionOptions(bool disable_streaming_enqueue) {
  SessionOptions opts;
  opts.config.mutable_experimental()
      ->set_disable_eager_executor_streaming_enqueue(disable_streaming_enqueue);
  return opts;
}

TEST_F(EagerContextTest, RemoteRegisterSerializesOnceWithBoundedSlidingWindow) {
  ScopedEnvVar max_conc("TF_EAGER_REMOTE_FUNCTION_MAX_CONCURRENCY", "4");
  constexpr int kNumWorkers = 16;
  const std::vector<std::string> targets = MakeWorkerTargets(kNumWorkers);

  auto tracker = std::make_shared<BroadcastTracker>();
  absl::Notification slow_worker_started;
  absl::Notification first_wave_full;
  absl::Mutex fast_mu;
  int fast_completed = 0;
  absl::Mutex wave_mu;
  std::function<void()> slow_complete;
  int started_count = 0;
  bool wave_notified = false;
  auto notify_wave_full = [&]() {
    bool should_notify = false;
    {
      absl::MutexLock lock(wave_mu);
      if (!wave_notified) {
        wave_notified = true;
        should_notify = true;
      }
    }
    if (should_notify) {
      first_wave_full.Notify();
    }
  };

  // Hold worker 0 until manually released. Hold workers 1..3 behind a gate
  // until all 4 slots in the concurrency window are simultaneously active, then
  // unblock them deterministically so peak_in_flight == 4 without timing flakes
  // while verifying workers 4..15 all complete despite worker 0 staying
  // stalled.
  tracker->dispatch_hook = [&](const std::string& target,
                               std::function<void()> complete) {
    bool is_full = false;
    if (target == targets[0]) {
      {
        absl::MutexLock lock(wave_mu);
        ++started_count;
        is_full = (started_count == 4);
        slow_complete = std::move(complete);
      }
      if (is_full) {
        notify_wave_full();
      }
      slow_worker_started.Notify();
      return;
    }
    {
      absl::MutexLock lock(wave_mu);
      ++started_count;
      is_full = (started_count == 4);
    }
    if (is_full) {
      notify_wave_full();
    }
    tsl::Env::Default()->SchedClosure([&, complete = std::move(complete)]() {
      first_wave_full.WaitForNotification();
      complete();
      absl::MutexLock lock(fast_mu);
      ++fast_completed;
    });
  };

  InitContext(MakeSessionOptions(/*disable_streaming_enqueue=*/true),
              DEVICE_PLACEMENT_EXPLICIT);
  TF_ASSERT_OK(context()->InitializeRemoteMaster(
      /*server=*/nullptr, /*worker_env=*/nullptr, /*worker_session=*/nullptr,
      std::make_unique<RecordingEagerClientCache>(tracker),
      std::make_unique<DynamicDeviceMgr>(), targets, /*context_id=*/42,
      /*r=*/nullptr, device_manager_.get(), /*keep_alive_secs=*/60,
      /*cluster_flr=*/nullptr, /*remote_mgr=*/nullptr));

  absl::Notification register_done;
  absl::Status register_status;
  std::unique_ptr<Thread> caller(
      tsl::Env::Default()->StartThread(ThreadOptions(), "register_fn", [&]() {
        register_status = context()->AddFunctionDef(
            MakeSimpleFunction("save_fn_large", /*extra_nodes=*/256));
        register_done.Notify();
      }));

  // Declared AFTER `caller` so stack unwinding on an early ASSERT_* failure
  // unblocks both gates before `caller`'s destructor joins `"register_fn"`.
  struct UnblockGuard {
    std::function<void()> notify_wave;
    absl::Mutex& mu;
    std::function<void()>& slow_cb;
    ~UnblockGuard() {
      notify_wave();
      std::function<void()> cb;
      {
        absl::MutexLock lock(mu);
        cb = std::move(slow_cb);
      }
      if (cb) {
        tsl::Env::Default()->SchedClosure(std::move(cb));
      }
    }
  } unblock_guard{notify_wave_full, wave_mu, slow_complete};

  // Wait for slow worker 0 to start, AND verify all 15 other workers finish
  // while worker 0 is STILL blocked (true sliding window, not barrier).
  slow_worker_started.WaitForNotification();
  {
    absl::MutexLock lock(fast_mu);
    auto all_fast_done = [&]() { return fast_completed == kNumWorkers - 1; };
    ASSERT_TRUE(fast_mu.AwaitWithTimeout(absl::Condition(&all_fast_done),
                                         absl::Seconds(10)));
  }
  // Caller MUST still wait for slow worker 0 before returning.
  EXPECT_FALSE(register_done.HasBeenNotified());

  // Release slow worker 0; registration completes cleanly.
  {
    std::function<void()> cb;
    {
      absl::MutexLock lock(wave_mu);
      ASSERT_TRUE(slow_complete != nullptr);
      cb = std::move(slow_complete);
    }
    tsl::Env::Default()->SchedClosure(std::move(cb));
  }
  register_done.WaitForNotification();
  caller.reset();

  TF_EXPECT_OK(register_status);
  {
    absl::MutexLock lock(tracker->mu);
    EXPECT_EQ(tracker->serialize_calls, 1);
    EXPECT_EQ(tracker->serialized_unary_calls, kNumWorkers);
    EXPECT_EQ(tracker->raw_unary_calls, 0);
    EXPECT_EQ(tracker->completed_calls, kNumWorkers);
    EXPECT_EQ(tracker->in_flight, 0);
    EXPECT_EQ(tracker->peak_in_flight, 4);
    for (const std::string& target : targets) {
      ASSERT_EQ(tracker->registered_fns[target].size(), 1);
      EXPECT_EQ(tracker->registered_fns[target][0], "save_fn_large");
    }
  }
  context()->WaitForAndCloseRemoteContexts();
}

TEST_F(EagerContextTest, RemoteRegisterSerialFallbackWhenMaxConcurrencyOne) {
  ScopedEnvVar max_conc("TF_EAGER_REMOTE_FUNCTION_MAX_CONCURRENCY", "1");
  constexpr int kNumWorkers = 6;
  const std::vector<std::string> targets = MakeWorkerTargets(kNumWorkers);

  auto tracker = std::make_shared<BroadcastTracker>();
  tracker->dispatch_hook = [&](const std::string&,
                               std::function<void()> complete) {
    tsl::Env::Default()->SchedClosure(std::move(complete));
  };

  InitContext(MakeSessionOptions(/*disable_streaming_enqueue=*/true),
              DEVICE_PLACEMENT_EXPLICIT);
  TF_ASSERT_OK(context()->InitializeRemoteMaster(
      nullptr, nullptr, nullptr,
      std::make_unique<RecordingEagerClientCache>(tracker),
      std::make_unique<DynamicDeviceMgr>(), targets, /*context_id=*/43, nullptr,
      device_manager_.get(), /*keep_alive_secs=*/60, nullptr, nullptr));

  TF_ASSERT_OK(context()->AddFunctionDef(MakeSimpleFunction("serial_fn")));
  {
    absl::MutexLock lock(tracker->mu);
    EXPECT_EQ(tracker->serialize_calls, 1);
    EXPECT_EQ(tracker->serialized_unary_calls, kNumWorkers);
    EXPECT_EQ(tracker->peak_in_flight, 1);
  }
  context()->WaitForAndCloseRemoteContexts();
}

TEST_F(EagerContextTest, RemoteRegisterClampsInvalidMaxConcurrency) {
  const std::vector<std::string> targets = MakeWorkerTargets(4);
  auto tracker = std::make_shared<BroadcastTracker>();
  tracker->dispatch_hook = [&](const std::string&,
                               std::function<void()> complete) {
    tsl::Env::Default()->SchedClosure(std::move(complete));
  };

  InitContext(MakeSessionOptions(/*disable_streaming_enqueue=*/true),
              DEVICE_PLACEMENT_EXPLICIT);
  TF_ASSERT_OK(context()->InitializeRemoteMaster(
      nullptr, nullptr, nullptr,
      std::make_unique<RecordingEagerClientCache>(tracker),
      std::make_unique<DynamicDeviceMgr>(), targets, /*context_id=*/44, nullptr,
      device_manager_.get(), /*keep_alive_secs=*/60, nullptr, nullptr));

  {
    ScopedEnvVar zero_conc("TF_EAGER_REMOTE_FUNCTION_MAX_CONCURRENCY", "0");
    TF_ASSERT_OK(context()->AddFunctionDef(MakeSimpleFunction("clamped_zero")));
    absl::MutexLock lock(tracker->mu);
    EXPECT_EQ(tracker->peak_in_flight, 1);
    EXPECT_EQ(tracker->serialized_unary_calls, 4);
  }
  {
    ScopedEnvVar neg_conc("TF_EAGER_REMOTE_FUNCTION_MAX_CONCURRENCY", "-5");
    TF_ASSERT_OK(context()->AddFunctionDef(MakeSimpleFunction("clamped_neg")));
    absl::MutexLock lock(tracker->mu);
    EXPECT_EQ(tracker->peak_in_flight, 1);
    EXPECT_EQ(tracker->serialized_unary_calls, 8);
  }
  {
    // Non-numeric values warn and fall back to the default window (32), so all
    // 4 workers can enter in flight concurrently.
    absl::Mutex gate_mu;
    int started = 0;
    absl::Notification all_four_started;
    tracker->dispatch_hook = [&](const std::string&,
                                 std::function<void()> complete) {
      bool notify = false;
      {
        absl::MutexLock lock(gate_mu);
        ++started;
        notify = (started == 4);
      }
      if (notify) {
        all_four_started.Notify();
      }
      tsl::Env::Default()->SchedClosure(
          [&all_four_started, complete = std::move(complete)]() {
            all_four_started.WaitForNotification();
            complete();
          });
    };
    ScopedEnvVar bad_conc("TF_EAGER_REMOTE_FUNCTION_MAX_CONCURRENCY",
                          "not_a_number");
    TF_ASSERT_OK(context()->AddFunctionDef(MakeSimpleFunction("bad_env_fn")));
    absl::MutexLock lock(tracker->mu);
    EXPECT_EQ(tracker->serialized_unary_calls, 12);
    EXPECT_EQ(tracker->peak_in_flight, 4);
  }
  context()->WaitForAndCloseRemoteContexts();
}

TEST_F(EagerContextTest, RemoteRegisterFallbackWithoutPreSerialization) {
  ScopedEnvVar max_conc("TF_EAGER_REMOTE_FUNCTION_MAX_CONCURRENCY", "3");
  constexpr int kNumWorkers = 8;
  const std::vector<std::string> targets = MakeWorkerTargets(kNumWorkers);

  auto tracker = std::make_shared<BroadcastTracker>();
  tracker->supports_preserialization = false;
  absl::Mutex gate_mu;
  int started = 0;
  absl::Notification wave_full;
  tracker->dispatch_hook = [&](const std::string&,
                               std::function<void()> complete) {
    bool notify = false;
    {
      absl::MutexLock lock(gate_mu);
      ++started;
      notify = (started == 3);
    }
    if (notify) {
      wave_full.Notify();
    }
    tsl::Env::Default()->SchedClosure(
        [&wave_full, complete = std::move(complete)]() {
          wave_full.WaitForNotification();
          complete();
        });
  };

  InitContext(MakeSessionOptions(/*disable_streaming_enqueue=*/true),
              DEVICE_PLACEMENT_EXPLICIT);
  TF_ASSERT_OK(context()->InitializeRemoteMaster(
      nullptr, nullptr, nullptr,
      std::make_unique<RecordingEagerClientCache>(tracker),
      std::make_unique<DynamicDeviceMgr>(), targets, /*context_id=*/45, nullptr,
      device_manager_.get(), /*keep_alive_secs=*/60, nullptr, nullptr));

  TF_ASSERT_OK(context()->AddFunctionDef(MakeSimpleFunction("raw_fn")));
  {
    absl::MutexLock lock(tracker->mu);
    EXPECT_EQ(tracker->serialize_calls, 0);
    EXPECT_EQ(tracker->serialized_unary_calls, 0);
    EXPECT_EQ(tracker->raw_unary_calls, kNumWorkers);
    EXPECT_EQ(tracker->peak_in_flight, 3);
    EXPECT_EQ(tracker->completed_calls, kNumWorkers);
  }
  context()->WaitForAndCloseRemoteContexts();
}

TEST_F(EagerContextTest, RemoteRegisterStreamingRemainsFireAndForget) {
  constexpr int kNumWorkers = 6;
  const std::vector<std::string> targets = MakeWorkerTargets(kNumWorkers);

  auto tracker = std::make_shared<BroadcastTracker>();
  tracker->allow_streaming = true;
  tracker->hold_streaming_callbacks = true;

  InitContext(MakeSessionOptions(/*disable_streaming_enqueue=*/false),
              DEVICE_PLACEMENT_EXPLICIT);
  TF_ASSERT_OK(context()->InitializeRemoteMaster(
      nullptr, nullptr, nullptr,
      std::make_unique<RecordingEagerClientCache>(tracker),
      std::make_unique<DynamicDeviceMgr>(), targets, /*context_id=*/46, nullptr,
      device_manager_.get(), /*keep_alive_secs=*/60, nullptr, nullptr));

  // Must return immediately without waiting for deferred streaming callbacks.
  TF_ASSERT_OK(context()->AddFunctionDef(MakeSimpleFunction("streamed_fn")));

  std::vector<std::function<void()>> pending;
  {
    absl::MutexLock lock(tracker->mu);
    EXPECT_EQ(tracker->serialize_calls, 0);
    EXPECT_EQ(tracker->raw_streaming_calls, kNumWorkers);
    EXPECT_EQ(tracker->serialized_unary_calls, 0);
    ASSERT_EQ(tracker->deferred_streaming_callbacks.size(), kNumWorkers);
    pending.swap(tracker->deferred_streaming_callbacks);
  }
  // Fire deferred callbacks after AddFunctionDef has returned to prove no UAF.
  for (auto& cb : pending) {
    cb();
  }
  context()->WaitForAndCloseRemoteContexts();
}

TEST_F(EagerContextTest, RemoteRegisterHandlesWorkerErrorsWithoutHanging) {
  ScopedEnvVar max_conc("TF_EAGER_REMOTE_FUNCTION_MAX_CONCURRENCY", "4");
  constexpr int kNumWorkers = 10;
  const std::vector<std::string> targets = MakeWorkerTargets(kNumWorkers);

  auto tracker = std::make_shared<BroadcastTracker>();
  for (int i = 0; i < kNumWorkers; i += 2) {
    tracker->rpc_error_by_target[targets[i]] =
        absl::UnavailableError(absl::StrCat("worker ", i, " disconnected"));
  }
  tracker->dispatch_hook = [&](const std::string&,
                               std::function<void()> complete) {
    tsl::Env::Default()->SchedClosure(std::move(complete));
  };

  InitContext(MakeSessionOptions(/*disable_streaming_enqueue=*/true),
              DEVICE_PLACEMENT_EXPLICIT);
  TF_ASSERT_OK(context()->InitializeRemoteMaster(
      nullptr, nullptr, nullptr,
      std::make_unique<RecordingEagerClientCache>(tracker),
      std::make_unique<DynamicDeviceMgr>(), targets, /*context_id=*/47, nullptr,
      device_manager_.get(), /*keep_alive_secs=*/60, nullptr, nullptr));

  // Legacy behavior: per-worker RPC failures are logged and swallowed.
  TF_EXPECT_OK(context()->AddFunctionDef(MakeSimpleFunction("err_fn")));
  {
    absl::MutexLock lock(tracker->mu);
    EXPECT_EQ(tracker->serialize_calls, 1);
    EXPECT_EQ(tracker->completed_calls, kNumWorkers);
    EXPECT_EQ(tracker->in_flight, 0);
  }
  context()->WaitForAndCloseRemoteContexts();
}

TEST_F(EagerContextTest, RemoteRegisterAbortsBeforeRpcOnGetClientFailure) {
  const std::vector<std::string> targets = MakeWorkerTargets(8);
  auto tracker = std::make_shared<BroadcastTracker>();
  tracker->fail_get_client_target = targets[4];

  InitContext(MakeSessionOptions(/*disable_streaming_enqueue=*/true),
              DEVICE_PLACEMENT_EXPLICIT);
  TF_ASSERT_OK(context()->InitializeRemoteMaster(
      nullptr, nullptr, nullptr,
      std::make_unique<RecordingEagerClientCache>(tracker),
      std::make_unique<DynamicDeviceMgr>(), targets, /*context_id=*/48, nullptr,
      device_manager_.get(), /*keep_alive_secs=*/60, nullptr, nullptr));

  absl::Status s = context()->AddFunctionDef(MakeSimpleFunction("bad_client"));
  EXPECT_EQ(s.code(), absl::StatusCode::kNotFound);
  {
    absl::MutexLock lock(tracker->mu);
    EXPECT_EQ(tracker->serialize_calls, 0);
    EXPECT_EQ(tracker->serialized_unary_calls, 0);
    EXPECT_EQ(tracker->raw_unary_calls, 0);
    EXPECT_EQ(tracker->in_flight, 0);
  }
  {
    absl::MutexLock lock(tracker->mu);
    tracker->fail_get_client_target.clear();
  }
  context()->WaitForAndCloseRemoteContexts();
}

TEST_F(EagerContextTest, RemoteRegisterSerializationErrorSkipsBroadcast) {
  const std::vector<std::string> targets = MakeWorkerTargets(4);
  auto tracker = std::make_shared<BroadcastTracker>();
  tracker->serialize_status =
      absl::InternalError("synthetic message > 2 GiB serialization failure");

  InitContext(MakeSessionOptions(/*disable_streaming_enqueue=*/true),
              DEVICE_PLACEMENT_EXPLICIT);
  TF_ASSERT_OK(context()->InitializeRemoteMaster(
      nullptr, nullptr, nullptr,
      std::make_unique<RecordingEagerClientCache>(tracker),
      std::make_unique<DynamicDeviceMgr>(), targets, /*context_id=*/49, nullptr,
      device_manager_.get(), /*keep_alive_secs=*/60, nullptr, nullptr));

  TF_EXPECT_OK(context()->AddFunctionDef(MakeSimpleFunction("too_big_fn")));
  {
    absl::MutexLock lock(tracker->mu);
    EXPECT_EQ(tracker->serialize_calls, 1);
    EXPECT_EQ(tracker->serialized_unary_calls, 0);
    EXPECT_EQ(tracker->raw_unary_calls, 0);
  }
  context()->WaitForAndCloseRemoteContexts();
}

TEST_F(EagerContextTest,
       UpdateRemoteMasterAndRemoveFunctionSerializeOncePerFunction) {
  ScopedEnvVar max_conc("TF_EAGER_REMOTE_FUNCTION_MAX_CONCURRENCY", "2");
  auto tracker = std::make_shared<BroadcastTracker>();
  tracker->dispatch_hook = [&](const std::string&,
                               std::function<void()> complete) {
    tsl::Env::Default()->SchedClosure(std::move(complete));
  };

  InitContext(MakeSessionOptions(/*disable_streaming_enqueue=*/true),
              DEVICE_PLACEMENT_EXPLICIT);
  // Start with no remote contexts; adding local functions issues 0 RPCs.
  TF_ASSERT_OK(context()->InitializeRemoteMaster(
      nullptr, nullptr, nullptr,
      std::make_unique<RecordingEagerClientCache>(tracker),
      std::make_unique<DynamicDeviceMgr>(), /*remote_contexts=*/{},
      /*context_id=*/50, nullptr, device_manager_.get(),
      /*keep_alive_secs=*/60, nullptr, nullptr));
  TF_ASSERT_OK(context()->AddFunctionDef(MakeSimpleFunction("fn_a")));
  TF_ASSERT_OK(context()->AddFunctionDef(MakeSimpleFunction("fn_b")));
  {
    absl::MutexLock lock(tracker->mu);
    EXPECT_EQ(tracker->serialize_calls, 0);
    EXPECT_EQ(tracker->serialized_unary_calls, 0);
  }

  // Add 6 new workers via UpdateRemoteMaster -> triggers
  // RegisterExistingFunctionsOnRemoteWorkers; each function is serialized ONCE.
  const std::vector<std::string> added = MakeWorkerTargets(6);
  TF_ASSERT_OK(context()->UpdateRemoteMaster(
      /*context_id=*/50, std::make_unique<RecordingEagerClientCache>(tracker),
      added, /*remove_remote_contexts=*/{}));
  {
    absl::MutexLock lock(tracker->mu);
    EXPECT_EQ(tracker->serialize_calls, 2);
    EXPECT_EQ(tracker->serialized_unary_calls, 12);
    EXPECT_LE(tracker->peak_in_flight, 2);
    for (const std::string& target : added) {
      std::set<std::string> got(tracker->registered_fns[target].begin(),
                                tracker->registered_fns[target].end());
      EXPECT_EQ(got, (std::set<std::string>{"fn_a", "fn_b"}));
    }
  }

  // Remove one function -> serialized ONCE and broadcast to all 6 workers.
  TF_ASSERT_OK(context()->RemoveFunction("fn_a"));
  {
    absl::MutexLock lock(tracker->mu);
    EXPECT_EQ(tracker->serialize_calls, 3);
    EXPECT_EQ(tracker->serialized_unary_calls, 18);
    for (const std::string& target : added) {
      ASSERT_EQ(tracker->removed_fns[target].size(), 1);
      EXPECT_EQ(tracker->removed_fns[target][0], "fn_a");
    }
  }
  context()->WaitForAndCloseRemoteContexts();
}

#endif  // !IS_MOBILE_PLATFORM

}  // namespace
}  // namespace tensorflow
