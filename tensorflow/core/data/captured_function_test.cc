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

#include "tensorflow/core/data/captured_function.h"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/tsl/platform/errors.h"
#include "tensorflow/core/common_runtime/device_mgr.h"
#include "tensorflow/core/common_runtime/process_function_library_runtime.h"
#include "tensorflow/core/framework/allocator.h"
#include "tensorflow/core/framework/attr_value.pb.h"
#include "tensorflow/core/framework/device.h"
#include "tensorflow/core/framework/device_attributes.pb.h"
#include "tensorflow/core/framework/device_factory.h"
#include "tensorflow/core/framework/function.h"
#include "tensorflow/core/framework/function.pb.h"
#include "tensorflow/core/framework/node_def_util.h"
#include "tensorflow/core/framework/node_properties.h"
#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/platform/env.h"
#include "tensorflow/core/platform/refcount.h"
#include "tensorflow/core/protobuf/config.pb.h"
#include "tensorflow/core/public/session_options.h"
#include "tensorflow/core/public/version.h"

namespace tensorflow {
namespace data {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

constexpr char kCpu0Name[] = "/job:localhost/replica:0/task:0/device:CPU:0";
constexpr char kFakeAccelDeviceType[] = "FAKE_ACCEL";
constexpr char kFakeAccel0Name[] =
    "/job:localhost/replica:0/task:0/device:FAKE_ACCEL:0";
constexpr char kInvalidDevice[] = "invalid_device_name";

class PassThroughOp : public OpKernel {
 public:
  explicit PassThroughOp(OpKernelConstruction* ctx) : OpKernel(ctx) {}
  void Compute(OpKernelContext* ctx) override {
    ctx->set_output(0, ctx->input(0));
  }
};

REGISTER_OP("CapturedFunctionTestPassThrough")
    .Input("x: int32")
    .Output("y: int32");
REGISTER_KERNEL_BUILDER(
    Name("CapturedFunctionTestPassThrough").Device(DEVICE_CPU), PassThroughOp);
REGISTER_KERNEL_BUILDER(
    Name("CapturedFunctionTestPassThrough").Device(kFakeAccelDeviceType),
    PassThroughOp);

REGISTER_OP("CapturedFunctionTestCpuOnly").Input("x: int32").Output("y: int32");
REGISTER_KERNEL_BUILDER(Name("CapturedFunctionTestCpuOnly").Device(DEVICE_CPU),
                        PassThroughOp);

// Dummy op referencing a nested function via a `func` attribute so
// `ReachableDefinitions` includes the callee in `FunctionMetadata::lib_def_`
// without `Placer` placing the callee's body during `Instantiate()`.
REGISTER_OP("CapturedFunctionTestFuncRef")
    .Input("x: int32")
    .Output("y: int32")
    .Attr("f: func");
REGISTER_KERNEL_BUILDER(Name("CapturedFunctionTestFuncRef").Device(DEVICE_CPU),
                        PassThroughOp);
REGISTER_KERNEL_BUILDER(
    Name("CapturedFunctionTestFuncRef").Device(kFakeAccelDeviceType),
    PassThroughOp);

class FakeAccelDevice : public Device {
 public:
  explicit FakeAccelDevice(const DeviceAttributes& attrs)
      : Device(Env::Default(), attrs) {}
  absl::Status Sync() override { return absl::OkStatus(); }
  Allocator* GetAllocator(AllocatorAttributes) override {
    return cpu_allocator();
  }
};

// Wraps a real `FunctionLibraryRuntime` to record `opts.create_rendezvous`
// passed by `InstantiatedCapturedFunction::RunInstantiated()`.
class SpyFunctionLibraryRuntime : public FunctionLibraryRuntime {
 public:
  explicit SpyFunctionLibraryRuntime(FunctionLibraryRuntime* base)
      : base_(base) {}

  std::optional<bool> last_create_rendezvous() const {
    return last_create_rendezvous_;
  }

  absl::Status Instantiate(const std::string& function_name, AttrSlice attrs,
                           const InstantiateOptions& options,
                           Handle* handle) override {
    return base_->Instantiate(function_name, attrs, options, handle);
  }
  absl::Status ReleaseHandle(Handle handle) override {
    return base_->ReleaseHandle(handle);
  }
  const FunctionBody* GetFunctionBody(Handle h) override {
    return base_->GetFunctionBody(h);
  }
  absl::Status GetRetTypes(Handle h, DataTypeVector* ret_types) override {
    return base_->GetRetTypes(h, ret_types);
  }
  void Run(const Options& opts, Handle handle, absl::Span<const Tensor> args,
           std::vector<Tensor>* rets, DoneCallback done) override {
    last_create_rendezvous_ = opts.create_rendezvous;
    base_->Run(opts, handle, args, rets, std::move(done));
  }
  void Run(const Options& opts, Handle handle, CallFrameInterface* call_frame,
           DoneCallback done) override {
    last_create_rendezvous_ = opts.create_rendezvous;
    base_->Run(opts, handle, call_frame, std::move(done));
  }
  absl::Status RunSync(Options opts, Handle handle,
                       absl::Span<const Tensor> args,
                       std::vector<Tensor>* rets) override {
    last_create_rendezvous_ = opts.create_rendezvous;
    return base_->RunSync(std::move(opts), handle, args, rets);
  }
  absl::Status RunSync(Options opts, Handle handle,
                       CallFrameInterface* call_frame) override {
    last_create_rendezvous_ = opts.create_rendezvous;
    return call_frame->SetRetval(0, Tensor(DT_INT32, TensorShape({})));
  }
  absl::Status CreateKernel(const std::shared_ptr<const NodeProperties>& props,
                            OpKernel** kernel) override {
    return base_->CreateKernel(props, kernel);
  }
  bool IsStateful(const std::string& function_name) const override {
    return base_->IsStateful(function_name);
  }
  Device* device() override { return base_->device(); }
  const Device* device() const override { return base_->device(); }
  std::function<void(std::function<void()>)>* runner() override {
    return base_->runner();
  }
  const DeviceMgr* device_mgr() const override { return base_->device_mgr(); }
  const FunctionLibraryDefinition* GetFunctionLibraryDefinition()
      const override {
    return base_->GetFunctionLibraryDefinition();
  }
  Env* env() override { return base_->env(); }
  const ConfigProto* const config_proto() override {
    return base_->config_proto();
  }
  std::string DebugString(Handle handle) override {
    return base_->DebugString(handle);
  }
  int graph_def_version() const override { return base_->graph_def_version(); }
  absl::Status Clone(std::unique_ptr<FunctionLibraryDefinition>* out_lib_def,
                     std::unique_ptr<ProcessFunctionLibraryRuntime>* out_pflr,
                     FunctionLibraryRuntime** out_flr,
                     bool skip_flib_def) override {
    return base_->Clone(out_lib_def, out_pflr, out_flr, skip_flib_def);
  }

 private:
  FunctionLibraryRuntime* const base_;
  std::optional<bool> last_create_rendezvous_;
};

FunctionDef MakeUnaryFunction(const std::string& fn_name,
                              const std::string& op_name,
                              const std::string& node_device = "") {
  return FunctionDefHelper::Create(
      /*function_name=*/fn_name,
      /*in_def=*/{"x: int32"},
      /*out_def=*/{"y: int32"},
      /*attr_def=*/{},
      /*node_def=*/
      {{{"op"}, op_name, {"x"}, {}, /*dep=*/{}, /*device=*/node_device}},
      /*ret_def=*/{{"y", "op:y:0"}});
}

FunctionDef MakeOuterFunctionWithNestedRef(const std::string& fn_name,
                                           const std::string& callee_name) {
  return FunctionDefHelper::Create(
      /*function_name=*/fn_name,
      /*in_def=*/{"x: int32"},
      /*out_def=*/{"y: int32"},
      /*attr_def=*/{},
      /*node_def=*/
      {{{"op"},
        "CapturedFunctionTestFuncRef",
        {"x"},
        {{"f", FunctionDefHelper::FunctionRef(callee_name)}}}},
      /*ret_def=*/{{"y", "op:y:0"}});
}

class CapturedFunctionTest : public ::testing::Test {
 protected:
  absl::Status InitRuntime(const std::vector<FunctionDef>& funcs) {
    SessionOptions options;
    options.config.mutable_device_count()->insert({"CPU", 1});
    std::vector<std::unique_ptr<Device>> devices;
    TF_RETURN_IF_ERROR(DeviceFactory::AddDevices(
        options, "/job:localhost/replica:0/task:0", &devices));

    DeviceAttributes accel_attrs;
    accel_attrs.set_name(kFakeAccel0Name);
    accel_attrs.set_device_type(kFakeAccelDeviceType);
    devices.push_back(std::make_unique<FakeAccelDevice>(accel_attrs));

    device_mgr_ = std::make_unique<StaticDeviceMgr>(std::move(devices));

    FunctionDefLibrary proto;
    for (const FunctionDef& fdef : funcs) {
      *proto.add_function() = fdef;
    }
    lib_def_ = std::make_unique<FunctionLibraryDefinition>(OpRegistry::Global(),
                                                           proto);
    OptimizerOptions opts;
    pflr_ = std::make_unique<ProcessFunctionLibraryRuntime>(
        device_mgr_.get(), Env::Default(), /*config=*/nullptr,
        TF_GRAPH_DEF_VERSION, lib_def_.get(), opts);
    cpu_flr_ = pflr_->GetFLR(kCpu0Name);
    accel_flr_ = pflr_->GetFLR(kFakeAccel0Name);
    runner_ = [](const std::function<void()>& fn) { fn(); };
    return absl::OkStatus();
  }

  absl::StatusOr<std::unique_ptr<CapturedFunction>> CreateCapturedFunction(
      const std::string& fn_name, FunctionLibraryRuntime* flr) {
    absl::Status ctor_status;
    OpKernelConstruction construction(
        DeviceType(flr->device()->device_type()), flr->device(),
        /*allocator=*/nullptr, flr, /*resource_mgr=*/nullptr,
        /*props=*/nullptr, MemoryTypeSlice(), MemoryTypeSlice(),
        TF_GRAPH_DEF_VERSION, &ctor_status);
    NameAttrList func;
    func.set_name(fn_name);
    std::shared_ptr<FunctionMetadata> metadata;
    TF_RETURN_IF_ERROR(FunctionMetadata::Create(
        &construction, std::move(func), FunctionMetadata::Params{}, &metadata));
    std::unique_ptr<CapturedFunction> captured_func;
    TF_RETURN_IF_ERROR(CapturedFunction::Create(
        /*ctx=*/nullptr, std::move(metadata), std::vector<Tensor>(),
        &captured_func));
    return captured_func;
  }

  absl::StatusOr<std::unique_ptr<InstantiatedCapturedFunction>> Instantiate(
      CapturedFunction& captured_func, FunctionLibraryRuntime* flr) {
    OpKernelContext::Params op_params;
    op_params.function_library = flr;
    op_params.device = flr->device();
    op_params.runner = &runner_;
    OpKernelContext op_ctx(&op_params, /*num_outputs=*/0);
    InstantiateCapturedFunctionParams params(&op_ctx);
    std::unique_ptr<InstantiatedCapturedFunction> inst_func;
    TF_RETURN_IF_ERROR(captured_func.Instantiate(params, &inst_func));
    return inst_func;
  }

  std::unique_ptr<DeviceMgr> device_mgr_;
  std::unique_ptr<FunctionLibraryDefinition> lib_def_;
  std::unique_ptr<ProcessFunctionLibraryRuntime> pflr_;
  FunctionLibraryRuntime* cpu_flr_ = nullptr;
  FunctionLibraryRuntime* accel_flr_ = nullptr;
  std::function<void(std::function<void()>)> runner_;
};

TEST_F(CapturedFunctionTest, CpuSkipsIsMultiDeviceAndDisablesRendezvous) {
  ASSERT_THAT(InitRuntime({MakeOuterFunctionWithNestedRef("Outer", "NestedBad"),
                           MakeUnaryFunction("NestedBad",
                                             "CapturedFunctionTestPassThrough",
                                             /*node_device=*/kInvalidDevice)}),
              IsOk());

  absl::StatusOr<std::unique_ptr<CapturedFunction>> func =
      CreateCapturedFunction("Outer", cpu_flr_);
  ASSERT_THAT(func, IsOk());

  // On CPU, Instantiate skips IsMultiDevice (so the unparseable device in the
  // nested function is not scanned) and RunInstantiated does not create a
  // rendezvous.
  core::RefCountPtr<SpyFunctionLibraryRuntime> spy_flr(
      new SpyFunctionLibraryRuntime(cpu_flr_));
  absl::StatusOr<std::unique_ptr<InstantiatedCapturedFunction>> inst =
      Instantiate(**func, spy_flr.get());
  ASSERT_THAT(inst, IsOk());

  std::vector<Tensor> rets;
  ASSERT_THAT(
      (*inst)->RunInstantiated({Tensor(DT_INT32, TensorShape({}))}, &rets),
      IsOk());
  EXPECT_EQ(spy_flr->last_create_rendezvous(), false);
}

TEST_F(CapturedFunctionTest, NonCpuSingleDeviceEnablesRendezvous) {
  ASSERT_THAT(InitRuntime({MakeUnaryFunction(
                  "AccelSingle", "CapturedFunctionTestPassThrough")}),
              IsOk());

  absl::StatusOr<std::unique_ptr<CapturedFunction>> func =
      CreateCapturedFunction("AccelSingle", accel_flr_);
  ASSERT_THAT(func, IsOk());

  core::RefCountPtr<SpyFunctionLibraryRuntime> spy_flr(
      new SpyFunctionLibraryRuntime(accel_flr_));
  absl::StatusOr<std::unique_ptr<InstantiatedCapturedFunction>> inst =
      Instantiate(**func, spy_flr.get());
  ASSERT_THAT(inst, IsOk());

  std::vector<Tensor> rets;
  ASSERT_THAT(
      (*inst)->RunInstantiated({Tensor(DT_INT32, TensorShape({}))}, &rets),
      IsOk());
  EXPECT_EQ(spy_flr->last_create_rendezvous(), true);
}

TEST_F(CapturedFunctionTest, NonCpuMultiDeviceDisablesRendezvous) {
  ASSERT_THAT(InitRuntime({MakeUnaryFunction("AccelNeedsCpu",
                                             "CapturedFunctionTestCpuOnly")}),
              IsOk());

  absl::StatusOr<std::unique_ptr<CapturedFunction>> func =
      CreateCapturedFunction("AccelNeedsCpu", accel_flr_);
  ASSERT_THAT(func, IsOk());

  core::RefCountPtr<SpyFunctionLibraryRuntime> spy_flr(
      new SpyFunctionLibraryRuntime(accel_flr_));
  absl::StatusOr<std::unique_ptr<InstantiatedCapturedFunction>> inst =
      Instantiate(**func, spy_flr.get());
  ASSERT_THAT(inst, IsOk());

  std::vector<Tensor> rets;
  ASSERT_THAT(
      (*inst)->RunInstantiated({Tensor(DT_INT32, TensorShape({}))}, &rets),
      IsOk());
  EXPECT_EQ(spy_flr->last_create_rendezvous(), false);
}

TEST_F(CapturedFunctionTest, NonCpuRunsIsMultiDeviceAndPropagatesErrors) {
  ASSERT_THAT(InitRuntime({MakeOuterFunctionWithNestedRef("Outer", "NestedBad"),
                           MakeUnaryFunction("NestedBad",
                                             "CapturedFunctionTestPassThrough",
                                             /*node_device=*/kInvalidDevice)}),
              IsOk());

  absl::StatusOr<std::unique_ptr<CapturedFunction>> func =
      CreateCapturedFunction("Outer", accel_flr_);
  ASSERT_THAT(func, IsOk());

  core::RefCountPtr<SpyFunctionLibraryRuntime> spy_flr(
      new SpyFunctionLibraryRuntime(accel_flr_));
  EXPECT_THAT(Instantiate(**func, spy_flr.get()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Failed to parse device name:")));
}

}  // namespace
}  // namespace data
}  // namespace tensorflow
