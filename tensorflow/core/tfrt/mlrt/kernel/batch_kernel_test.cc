/* Copyright 2025 The TensorFlow Authors. All Rights Reserved.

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
#include "tensorflow/core/tfrt/mlrt/kernel/batch_kernel.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/criticality.h"
#include "xla/tsl/profiler/utils/group_events.h"
#include "xla/tsl/profiler/utils/preprocess_xplane.h"
#include "xla/tsl/profiler/utils/tf_xplane_visitor.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "tensorflow/core/framework/allocator.h"
#include "tensorflow/core/framework/tensor_testutil.h"
#include "tensorflow/core/protobuf/config.pb.h"
#include "tensorflow/core/runtime_fallback/kernel/kernel_fallback_compat_request_state.h"
#include "tensorflow/core/tfrt/fallback/device_with_custom_allocator.h"
#include "tensorflow/core/tfrt/fallback/fallback_state.h"
#include "tensorflow/core/tfrt/mlrt/bytecode/bytecode.h"
#include "tensorflow/core/tfrt/mlrt/bytecode/executable.h"
#include "tensorflow/core/tfrt/mlrt/bytecode/function.h"
#include "tensorflow/core/tfrt/mlrt/interpreter/context.h"
#include "tensorflow/core/tfrt/mlrt/interpreter/execute.h"
#include "tensorflow/core/tfrt/mlrt/interpreter/interpreter_testutil.h"
#include "tensorflow/core/tfrt/mlrt/kernel/context.h"
#include "tensorflow/core/tfrt/mlrt/kernel/kernel.h"
#include "tensorflow/core/tfrt/utils/fallback_tensor.h"
#include "tsl/platform/platform.h"
#include "tsl/profiler/lib/profiler_session.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "tfrt/host_context/concurrent_work_queue.h"  // from @tf_runtime
#include "tfrt/host_context/execution_context.h"  // from @tf_runtime

namespace tensorflow {
namespace tf_mlrt {
namespace {
using tensorflow::test::ExpectEqual;

void PopulateBatchTestAttributesHelper(
    mlrt::testing::AttributeTable& attributes) {
  attributes.Add("node_def_str",
                 R"pb(name: "AddV2"
                      op: "AddV2"
                      input: "dummy_arg"
                      input: "dummy_arg"
                      device: "/job:localhost/replica:0/task:0/device:CPU:0"
                      attr {
                        key: "T"
                        value { type: DT_INT32 }
                      })pb");

  attributes.Add("op_key", 0);

  attributes.Add("func_idx", 1);

  // attributes[3] is NodeDef for batch function.
  attributes.Add("batch_node_def_str",
                 R"pb(name: "BatchFunction"
                      op: "MlrtBatchFunction"
                      input: "dummy_arg"
                      input: "dummy_arg"
                      device: "/job:localhost/replica:0/task:0/device:CPU:0"
                      attr {
                        key: "num_batch_threads"
                        value: { i: 16 }
                      }
                      attr {
                        key: "max_batch_size"
                        value { i: 1 }
                      }
                      attr {
                        key: "allowed_batch_sizes"
                        value { list { i: 1 } }
                      }
                      attr {
                        key: "batch_timeout_micros"
                        value { i: 0 }
                      }
                      attr {
                        key: "low_priority_max_batch_size"
                        value { i: 1 }
                      }
                      attr {
                        key: "low_priority_batch_timeout_micros"
                        value { i: 0 }
                      }
                      attr {
                        key: "low_priority_allowed_batch_sizes"
                        value { list { i: 1 } }
                      }
                      attr {
                        key: "low_priority_max_enqueued_batches"
                        value { i: 1 }
                      }
                      attr {
                        key: "mixed_priority_policy"
                        value { s: "low_priority_padding_with_max_batch_size" }
                      }
                      attr {
                        key: "batch_padding_policy"
                        value { s: "PAD_UP" }
                      }
                      attr {
                        key: "container"
                        value { s: "container" }
                      }
                      attr {
                        key: "shared_name"
                        value { s: "shared_name" }
                      }
                      attr {
                        key: "batching_queue"
                        value { s: "batching_queue" }
                      }
                      attr {
                        key: "enable_large_batch_splitting"
                        value { b: false }
                      }
                      attr {
                        key: "num_warmup_batch_threads"
                        value { i: 0 }
                      }
                      attr {
                        key: "Tin"
                        value { list { type: DT_INT32 type: DT_INT32 } }
                      }
                      attr {
                        key: "Tcaptured"
                        value { list {} }
                      }
                      attr {
                        key: "Tout"
                        value { list { type: DT_INT32 } }
                      })pb");

  attributes.Add("device", "/device:CPU:0");
}

// If `batch_node_def_str` is not empty, it replaces the default NodeDef of the
// batch function.
mlrt::bc::Buffer CreateExecutableForBatchFunctionOp(
    absl::string_view batch_node_def_str = "") {
  mlrt::bc::Buffer buffer;
  mlrt::bc::Allocator allocator(&buffer);

  auto executable_ctor = mlrt::bc::New<mlrt::bc::Executable>(&allocator);

  mlrt::testing::SymbolTable kernels;

  std::vector<std::string> kernel_names = {
      "tf_mlrt.createop", "tf_mlrt.executeop", "tf_mlrt.batch_function",
      "tf_mlrt.await", "return"};

  executable_ctor.construct_kernel_names(kernel_names.size())
      .Assign(kernel_names);
  kernels.Def(kernel_names);
  mlrt::testing::AttributeTable attributes(
      executable_ctor.construct_attributes(batch_node_def_str.empty() ? 5 : 6));
  PopulateBatchTestAttributesHelper(attributes);
  if (!batch_node_def_str.empty()) {
    attributes.Add("batch_node_def_str", batch_node_def_str);
  }

  auto functions_ctor = executable_ctor.construct_functions(2);

  {
    auto function_ctor = functions_ctor.ConstructAt(0);
    function_ctor.construct_name("main");

    mlrt::testing::SymbolTable regs;

    function_ctor.construct_input_regs(1).Assign({regs.Def("input")});

    auto kernels_ctor = function_ctor.construct_kernels(4);

    {
      auto kernel_ctor = kernels_ctor.ConstructAt(0);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.createop"));
      kernel_ctor.construct_attributes(2).Assign(
          {attributes.GetHandle("node_def_str"),
           attributes.GetHandle("op_key")});
    }

    {
      auto kernel_ctor = kernels_ctor.ConstructAt(1);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.batch_function"));
      kernel_ctor.construct_arguments(2).Assign(regs.Use({"input", "input"}));
      kernel_ctor.construct_results(1).Assign({regs.Def("result_future")});
      kernel_ctor.construct_attributes(3).Assign(
          {attributes.GetHandle("device"), attributes.GetHandle("func_idx"),
           attributes.GetHandle("batch_node_def_str")});
      kernel_ctor.construct_last_uses(2).Assign({0, 0});
    }

    {
      auto kernel_ctor = kernels_ctor.ConstructAt(2);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.await"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("result_future")});
      kernel_ctor.construct_last_uses(1).Assign({true});
      kernel_ctor.construct_results(1).Assign({regs.Def("result")});
    }

    {
      auto kernel_ctor = kernels_ctor.ConstructAt(3);
      kernel_ctor.set_code(kernels.Use("return"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("result")});
    }

    function_ctor.set_num_regs(regs.size());
    function_ctor.construct_output_regs(1).Assign({regs.Use("result")});
  }

  {
    auto function_ctor = functions_ctor.ConstructAt(1);
    function_ctor.construct_name("batch_function");

    mlrt::testing::SymbolTable regs;

    function_ctor.construct_input_regs(2).Assign(
        regs.Def(absl::Span<const std::string>{"input_0", "input_1"}));

    auto kernels_ctor = function_ctor.construct_kernels(2);

    {
      auto kernel_ctor = kernels_ctor.ConstructAt(0);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.executeop"));
      kernel_ctor.construct_arguments(2).Assign(
          regs.Use({"input_0", "input_1"}));
      kernel_ctor.construct_attributes(2).Assign(
          {attributes.GetHandle("node_def_str"),
           attributes.GetHandle("op_key")});
      kernel_ctor.construct_results(1).Assign({regs.Def("result")});
      kernel_ctor.construct_last_uses(2).Assign({0, 0});
    }

    {
      auto kernel_ctor = kernels_ctor.ConstructAt(1);
      kernel_ctor.set_code(kernels.Use("return"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("result")});
    }

    function_ctor.set_num_regs(regs.size());
    function_ctor.construct_output_regs(1).Assign({regs.Use("result")});
  }

  return buffer;
}

TEST(KernelTest, BatchFunctionOp) {
  auto buffer = CreateExecutableForBatchFunctionOp();

  mlrt::bc::Executable executable(buffer.data());

  mlrt::KernelRegistry registry;
  RegisterTfMlrtKernels(registry);
  RegisterTfMlrtBatchKernels(registry);
  mlrt::LoadedExecutable loaded_executable(executable, registry);

  auto work_queue = tfrt::CreateMultiThreadedWorkQueue(
      /*num_threads=*/4, /*num_blocking_threads=*/4);
  mlrt::ExecutionContext execution_context(&loaded_executable);
  execution_context.set_work_queue(work_queue.get());

  tensorflow::SessionOptions session_options;
  tensorflow::FunctionDefLibrary fdef_lib;
  TF_ASSERT_OK_AND_ASSIGN(auto fallback_state, tfrt_stub::FallbackState::Create(
                                                   session_options, fdef_lib));

  std::function<void(std::function<void()>)> runner =
      [](const std::function<void()>& f) { f(); };
  tfrt_stub::OpKernelRunnerTable runner_table;
  tfd::FallbackResourceArray resource_array;
  tfd::KernelFallbackCompatRequestState fallback_request_state(
      &runner, &fallback_state->device_manager(), /*step_id=*/0, &runner_table,
      &resource_array, /*user_intra_op_threadpool=*/nullptr,
      /*model_metadata=*/std::nullopt,
      &fallback_state->process_function_library_runtime());

  tfrt::ResourceContext resource_context;

  auto tf_context =
      std::make_unique<Context>(&fallback_request_state, &resource_context);
  execution_context.AddUserContext(std::move(tf_context));

  tensorflow::Tensor input_tensor(tensorflow::DT_INT32, {1});
  input_tensor.flat<int32_t>()(0) = 100;
  mlrt::Value arg(tfrt_stub::FallbackTensor(std::move(input_tensor)));
  mlrt::Value result;

  absl::Notification notification;
  execution_context.set_exit_handler(
      [&notification]() { notification.Notify(); });

  std::vector<uint8_t> last_uses = {true};
  execution_context.Call(executable.functions()[0], last_uses,
                         absl::MakeSpan(&arg, 1), absl::MakeSpan(&result, 1));
  mlrt::Execute(execution_context);

  notification.WaitForNotification();

  TF_ASSERT_OK(execution_context.status());

  tensorflow::Tensor expected(tensorflow::DT_INT32, {1});
  expected.flat<int32_t>()(0) = 200;

  ExpectEqual(result.Get<tfrt_stub::FallbackTensor>().tensor(), expected);
}

mlrt::bc::Buffer CreateExecutableWithTwoBatchCallsToSameFunction() {
  mlrt::bc::Buffer buffer;
  mlrt::bc::Allocator allocator(&buffer);

  auto executable_ctor = mlrt::bc::New<mlrt::bc::Executable>(&allocator);
  mlrt::testing::SymbolTable kernels;
  std::vector<std::string> kernel_names = {"tf_mlrt.batch_function",
                                           "tf_mlrt.await", "return"};
  executable_ctor.construct_kernel_names(kernel_names.size())
      .Assign(kernel_names);
  kernels.Def(kernel_names);

  mlrt::testing::AttributeTable attributes(
      executable_ctor.construct_attributes(5));
  PopulateBatchTestAttributesHelper(attributes);

  auto functions_ctor = executable_ctor.construct_functions(2);

  {
    auto function_ctor = functions_ctor.ConstructAt(0);
    function_ctor.construct_name("main");

    mlrt::testing::SymbolTable regs;
    function_ctor.construct_input_regs(1).Assign({regs.Def("input")});

    auto kernels_ctor = function_ctor.construct_kernels(5);
    // First call passes 2 args; caches OpKernelRunner with num_inputs = 2 under
    // `loc.data = frame.f()`.
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(0);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.batch_function"));
      kernel_ctor.construct_arguments(2).Assign(regs.Use({"input", "input"}));
      kernel_ctor.construct_results(1).Assign({regs.Def("future_0")});
      kernel_ctor.construct_attributes(3).Assign(
          {attributes.GetHandle("device"), attributes.GetHandle("func_idx"),
           attributes.GetHandle("batch_node_def_str")});
      kernel_ctor.construct_last_uses(2).Assign({0, 0});
    }
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(1);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.await"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("future_0")});
      kernel_ctor.construct_last_uses(1).Assign({true});
      kernel_ctor.construct_results(1).Assign({regs.Def("result_0")});
    }
    // Second call targets the same `func_idx` with only 1 arg; must miss the
    // cached 2-input runner from the first call site and fail cleanly with
    // `InvalidArgument` rather than aborting inside `OpKernelContext::input`.
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(2);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.batch_function"));
      kernel_ctor.construct_arguments(1).Assign(regs.Use({"input"}));
      kernel_ctor.construct_results(1).Assign({regs.Def("future_1")});
      kernel_ctor.construct_attributes(3).Assign(
          {attributes.GetHandle("device"), attributes.GetHandle("func_idx"),
           attributes.GetHandle("batch_node_def_str")});
      kernel_ctor.construct_last_uses(1).Assign({0});
    }
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(3);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.await"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("future_1")});
      kernel_ctor.construct_last_uses(1).Assign({true});
      kernel_ctor.construct_results(1).Assign({regs.Def("result_1")});
    }
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(4);
      kernel_ctor.set_code(kernels.Use("return"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("result_0")});
    }

    function_ctor.set_num_regs(regs.size());
    function_ctor.construct_output_regs(1).Assign({regs.Use("result_0")});
  }

  {
    auto function_ctor = functions_ctor.ConstructAt(1);
    function_ctor.construct_name("batch_function");

    mlrt::testing::SymbolTable regs;
    function_ctor.construct_input_regs(2).Assign(
        regs.Def(absl::Span<const std::string>{"input_0", "input_1"}));

    auto kernels_ctor = function_ctor.construct_kernels(1);
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(0);
      kernel_ctor.set_code(kernels.Use("return"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("input_0")});
    }

    function_ctor.set_num_regs(regs.size());
    function_ctor.construct_output_regs(1).Assign({regs.Use("input_0")});
  }

  return buffer;
}

TEST(KernelTest, BatchFunctionSameCalleeWithFewerArgsReturnsError) {
  auto buffer = CreateExecutableWithTwoBatchCallsToSameFunction();
  mlrt::bc::Executable executable(buffer.data());

  mlrt::KernelRegistry registry;
  RegisterTfMlrtKernels(registry);
  RegisterTfMlrtBatchKernels(registry);
  mlrt::LoadedExecutable loaded_executable(executable, registry);

  auto work_queue = tfrt::CreateMultiThreadedWorkQueue(
      /*num_threads=*/2, /*num_blocking_threads=*/2);

  tensorflow::SessionOptions session_options;
  tensorflow::FunctionDefLibrary fdef_lib;
  TF_ASSERT_OK_AND_ASSIGN(auto fallback_state, tfrt_stub::FallbackState::Create(
                                                   session_options, fdef_lib));

  std::function<void(std::function<void()>)> runner =
      [](const std::function<void()>& f) { f(); };
  tfrt_stub::OpKernelRunnerTable runner_table;
  tfd::FallbackResourceArray resource_array;
  tfd::KernelFallbackCompatRequestState fallback_request_state(
      &runner, &fallback_state->device_manager(), /*step_id=*/0, &runner_table,
      &resource_array, /*user_intra_op_threadpool=*/nullptr,
      /*model_metadata=*/std::nullopt,
      &fallback_state->process_function_library_runtime());

  tfrt::ResourceContext resource_context;
  mlrt::ExecutionContext execution_context(&loaded_executable);
  execution_context.set_work_queue(work_queue.get());
  execution_context.AddUserContext(
      std::make_unique<Context>(&fallback_request_state, &resource_context));

  tensorflow::Tensor input_tensor(tensorflow::DT_INT32, {1});
  input_tensor.flat<int32_t>()(0) = 100;
  mlrt::Value arg(tfrt_stub::FallbackTensor(std::move(input_tensor)));
  mlrt::Value result;

  absl::Notification notification;
  execution_context.set_exit_handler(
      [&notification]() { notification.Notify(); });

  std::vector<uint8_t> last_uses = {true};
  execution_context.Call(executable.functions()[0], last_uses,
                         absl::MakeSpan(&arg, 1), absl::MakeSpan(&result, 1));
  mlrt::Execute(execution_context);
  notification.WaitForNotification();

  EXPECT_EQ(execution_context.status().code(),
            absl::StatusCode::kInvalidArgument);
}

mlrt::bc::Buffer CreateExecutableWithSharedCalleeDifferentCapturedCounts() {
  mlrt::bc::Buffer buffer;
  mlrt::bc::Allocator allocator(&buffer);

  auto executable_ctor = mlrt::bc::New<mlrt::bc::Executable>(&allocator);
  mlrt::testing::SymbolTable kernels;
  std::vector<std::string> kernel_names = {
      "tf_mlrt.createop", "tf_mlrt.executeop", "tf_mlrt.batch_function",
      "tf_mlrt.await", "return"};
  executable_ctor.construct_kernel_names(kernel_names.size())
      .Assign(kernel_names);
  kernels.Def(kernel_names);

  mlrt::testing::AttributeTable attributes(
      executable_ctor.construct_attributes(6));
  attributes.Add("node_def_str",
                 R"pb(name: "AddV2"
                      op: "AddV2"
                      input: "dummy_arg"
                      input: "dummy_arg"
                      device: "/job:localhost/replica:0/task:0/device:CPU:0"
                      attr {
                        key: "T"
                        value { type: DT_INT32 }
                      })pb");
  attributes.Add("op_key", 0);
  attributes.Add("func_idx", 1);
  attributes.Add("device", "/device:CPU:0");

  constexpr char kBatchNodeDefTemplate[] = R"pb(
    name: "$NAME$"
    op: "MlrtBatchFunction"
    input: "dummy_arg"
    input: "dummy_arg"
    device: "/job:localhost/replica:0/task:0/device:CPU:0"
    attr {
      key: "num_batch_threads"
      value: { i: 4 }
    }
    attr {
      key: "max_batch_size"
      value: { i: 1 }
    }
    attr {
      key: "allowed_batch_sizes"
      value: { list { i: 1 } }
    }
    attr {
      key: "batch_timeout_micros"
      value: { i: 0 }
    }
    attr {
      key: "container"
      value: { s: "container" }
    }
    attr {
      key: "shared_name"
      value: { s: "$SHARED$" }
    }
    attr {
      key: "batching_queue"
      value: { s: "batching_queue" }
    }
    attr {
      key: "Tin"
      value: { list { $TIN$ } }
    }
    attr {
      key: "Tcaptured"
      value: { list { $TCAPTURED$ } }
    }
    attr {
      key: "Tout"
      value: { list { type: DT_INT32 } }
    })pb";

  attributes.Add(
      "batch_all_in",
      absl::StrReplaceAll(kBatchNodeDefTemplate,
                          {{"$NAME$", "BatchFunctionAllIn"},
                           {"$SHARED$", "shared_all_in"},
                           {"$TIN$", "type: DT_INT32 type: DT_INT32"},
                           {"$TCAPTURED$", ""}}));
  attributes.Add("batch_with_captured",
                 absl::StrReplaceAll(kBatchNodeDefTemplate,
                                     {{"$NAME$", "BatchFunctionWithCaptured"},
                                      {"$SHARED$", "shared_with_captured"},
                                      {"$TIN$", "type: DT_INT32"},
                                      {"$TCAPTURED$", "type: DT_INT32"}}));

  auto functions_ctor = executable_ctor.construct_functions(2);
  {
    auto function_ctor = functions_ctor.ConstructAt(0);
    function_ctor.construct_name("main");

    mlrt::testing::SymbolTable regs;
    function_ctor.construct_input_regs(3).Assign(
        regs.Def(absl::Span<const std::string>{"batched_0", "batched_1",
                                               "captured_scalar"}));

    auto kernels_ctor = function_ctor.construct_kernels(6);
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(0);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.createop"));
      kernel_ctor.construct_attributes(2).Assign(
          {attributes.GetHandle("node_def_str"),
           attributes.GetHandle("op_key")});
    }
    // Call 0: Tin = [int32, int32], Tcaptured = [].
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(1);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.batch_function"));
      kernel_ctor.construct_arguments(2).Assign(
          regs.Use({"batched_0", "batched_1"}));
      kernel_ctor.construct_results(1).Assign({regs.Def("future_0")});
      kernel_ctor.construct_attributes(3).Assign(
          {attributes.GetHandle("device"), attributes.GetHandle("func_idx"),
           attributes.GetHandle("batch_all_in")});
      kernel_ctor.construct_last_uses(2).Assign({0, 0});
    }
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(2);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.await"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("future_0")});
      kernel_ctor.construct_last_uses(1).Assign({true});
      kernel_ctor.construct_results(1).Assign({regs.Def("res_0")});
    }
    // Call 1: same callee `func_idx = 1`, Tin = [int32], Tcaptured = [int32].
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(3);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.batch_function"));
      kernel_ctor.construct_arguments(2).Assign(
          regs.Use({"batched_0", "captured_scalar"}));
      kernel_ctor.construct_results(1).Assign({regs.Def("future_1")});
      kernel_ctor.construct_attributes(3).Assign(
          {attributes.GetHandle("device"), attributes.GetHandle("func_idx"),
           attributes.GetHandle("batch_with_captured")});
      kernel_ctor.construct_last_uses(2).Assign({0, 0});
    }
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(4);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.await"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("future_1")});
      kernel_ctor.construct_last_uses(1).Assign({true});
      kernel_ctor.construct_results(1).Assign({regs.Def("res_1")});
    }
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(5);
      kernel_ctor.set_code(kernels.Use("return"));
      kernel_ctor.construct_arguments(2).Assign(regs.Use({"res_0", "res_1"}));
    }

    function_ctor.set_num_regs(regs.size());
    function_ctor.construct_output_regs(2).Assign(regs.Use({"res_0", "res_1"}));
  }
  {
    auto function_ctor = functions_ctor.ConstructAt(1);
    function_ctor.construct_name("batch_function");

    mlrt::testing::SymbolTable regs;
    function_ctor.construct_input_regs(2).Assign(
        regs.Def(absl::Span<const std::string>{"input_0", "input_1"}));

    auto kernels_ctor = function_ctor.construct_kernels(2);
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(0);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.executeop"));
      kernel_ctor.construct_arguments(2).Assign(
          regs.Use({"input_0", "input_1"}));
      kernel_ctor.construct_attributes(2).Assign(
          {attributes.GetHandle("node_def_str"),
           attributes.GetHandle("op_key")});
      kernel_ctor.construct_results(1).Assign({regs.Def("result")});
      kernel_ctor.construct_last_uses(2).Assign({0, 0});
    }
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(1);
      kernel_ctor.set_code(kernels.Use("return"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("result")});
    }

    function_ctor.set_num_regs(regs.size());
    function_ctor.construct_output_regs(1).Assign({regs.Use("result")});
  }

  return buffer;
}

TEST(KernelTest, BatchFunctionSameCalleeWithDifferentCapturedCounts) {
  auto buffer = CreateExecutableWithSharedCalleeDifferentCapturedCounts();
  mlrt::bc::Executable executable(buffer.data());

  mlrt::KernelRegistry registry;
  RegisterTfMlrtKernels(registry);
  RegisterTfMlrtBatchKernels(registry);
  mlrt::LoadedExecutable loaded_executable(executable, registry);

  auto work_queue = tfrt::CreateMultiThreadedWorkQueue(
      /*num_threads=*/2, /*num_blocking_threads=*/2);

  tensorflow::SessionOptions session_options;
  tensorflow::FunctionDefLibrary fdef_lib;
  TF_ASSERT_OK_AND_ASSIGN(auto fallback_state, tfrt_stub::FallbackState::Create(
                                                   session_options, fdef_lib));

  std::function<void(std::function<void()>)> runner =
      [](const std::function<void()>& f) { f(); };
  tfrt_stub::OpKernelRunnerTable runner_table;
  tfd::FallbackResourceArray resource_array;
  tfd::KernelFallbackCompatRequestState fallback_request_state(
      &runner, &fallback_state->device_manager(), /*step_id=*/0, &runner_table,
      &resource_array, /*user_intra_op_threadpool=*/nullptr,
      /*model_metadata=*/std::nullopt,
      &fallback_state->process_function_library_runtime());

  tfrt::ResourceContext resource_context;
  tfrt::ResourceContext client_graph_resource_context;
  fallback_request_state.set_client_graph_resource_context(
      &client_graph_resource_context);

  mlrt::ExecutionContext execution_context(&loaded_executable);
  execution_context.set_work_queue(work_queue.get());
  execution_context.AddUserContext(
      std::make_unique<Context>(&fallback_request_state, &resource_context));

  tensorflow::Tensor batched_0(tensorflow::DT_INT32, {1});
  batched_0.flat<int32_t>()(0) = 10;
  tensorflow::Tensor batched_1(tensorflow::DT_INT32, {1});
  batched_1.flat<int32_t>()(0) = 20;
  // Rank-0 scalar captured input: fails validation if misclassified as a
  // batched `in_tensor`.
  tensorflow::Tensor captured_scalar(tensorflow::DT_INT32, {});
  captured_scalar.scalar<int32_t>()() = 5;

  std::vector<mlrt::Value> args;
  args.emplace_back(tfrt_stub::FallbackTensor(std::move(batched_0)));
  args.emplace_back(tfrt_stub::FallbackTensor(std::move(batched_1)));
  args.emplace_back(tfrt_stub::FallbackTensor(std::move(captured_scalar)));
  std::vector<mlrt::Value> results(2);

  absl::Notification notification;
  execution_context.set_exit_handler(
      [&notification]() { notification.Notify(); });

  std::vector<uint8_t> last_uses = {true, true, true};
  execution_context.Call(executable.functions()[0], last_uses,
                         absl::MakeSpan(args), absl::MakeSpan(results));
  mlrt::Execute(execution_context);
  notification.WaitForNotification();

  TF_ASSERT_OK(execution_context.status());

  tensorflow::Tensor expected_0(tensorflow::DT_INT32, {1});
  expected_0.flat<int32_t>()(0) = 30;
  tensorflow::Tensor expected_1(tensorflow::DT_INT32, {1});
  expected_1.flat<int32_t>()(0) = 15;
  ExpectEqual(results[0].Get<tfrt_stub::FallbackTensor>().tensor(), expected_0);
  ExpectEqual(results[1].Get<tfrt_stub::FallbackTensor>().tensor(), expected_1);
}

mlrt::bc::Buffer CreateSimpleBatchExecutable(int num_args,
                                             absl::string_view shared_name) {
  mlrt::bc::Buffer buffer;
  mlrt::bc::Allocator allocator(&buffer);

  auto executable_ctor = mlrt::bc::New<mlrt::bc::Executable>(&allocator);
  mlrt::testing::SymbolTable kernels;
  std::vector<std::string> kernel_names = {"tf_mlrt.batch_function",
                                           "tf_mlrt.await", "return"};
  executable_ctor.construct_kernel_names(kernel_names.size())
      .Assign(kernel_names);
  kernels.Def(kernel_names);

  const std::string tin =
      num_args == 2 ? "type: DT_INT32 type: DT_INT32" : "type: DT_INT32";
  std::string inputs;
  for (int i = 0; i < num_args; ++i) {
    inputs += "input: \"dummy_arg\"\n";
  }

  std::string batch_node_def_str = absl::StrReplaceAll(
      R"pb(
        name: "BatchFunction"
        op: "MlrtBatchFunction" $INPUTS$
        device: "/job:localhost/replica:0/task:0/device:CPU:0"
        attr {
          key: "num_batch_threads"
          value: { i: 4 }
        }
        attr {
          key: "max_batch_size"
          value: { i: 1 }
        }
        attr {
          key: "allowed_batch_sizes"
          value: { list { i: 1 } }
        }
        attr {
          key: "batch_timeout_micros"
          value: { i: 0 }
        }
        attr {
          key: "container"
          value: { s: "container" }
        }
        attr {
          key: "shared_name"
          value: { s: "$SHARED$" }
        }
        attr {
          key: "batching_queue"
          value: { s: "batching_queue" }
        }
        attr {
          key: "Tin"
          value: { list { $TIN$ } }
        }
        attr {
          key: "Tcaptured"
          value: { list {} }
        }
        attr {
          key: "Tout"
          value: { list { type: DT_INT32 } }
        })pb",
      {{"$INPUTS$", inputs}, {"$SHARED$", shared_name}, {"$TIN$", tin}});
  // Pad to a fixed size so `functions()[1]` lands at the exact same bytecode
  // offset regardless of `num_args`.
  constexpr size_t kPaddedNodeDefSize = 2048;
  EXPECT_LE(batch_node_def_str.size(), kPaddedNodeDefSize);
  batch_node_def_str.resize(kPaddedNodeDefSize, ' ');

  mlrt::testing::AttributeTable attributes(
      executable_ctor.construct_attributes(3));
  attributes.Add("device", "/device:CPU:0");
  attributes.Add("func_idx", 1);
  attributes.Add("batch_node_def_str", batch_node_def_str);

  auto functions_ctor = executable_ctor.construct_functions(2);
  {
    auto function_ctor = functions_ctor.ConstructAt(0);
    function_ctor.construct_name("main");

    mlrt::testing::SymbolTable regs;
    function_ctor.construct_input_regs(1).Assign({regs.Def("input")});

    auto kernels_ctor = function_ctor.construct_kernels(3);
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(0);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.batch_function"));
      if (num_args == 2) {
        kernel_ctor.construct_arguments(2).Assign(regs.Use({"input", "input"}));
        kernel_ctor.construct_last_uses(2).Assign({0, 0});
      } else {
        kernel_ctor.construct_arguments(1).Assign(regs.Use({"input"}));
        kernel_ctor.construct_last_uses(1).Assign({0});
      }
      kernel_ctor.construct_results(1).Assign({regs.Def("future")});
      kernel_ctor.construct_attributes(3).Assign(
          {attributes.GetHandle("device"), attributes.GetHandle("func_idx"),
           attributes.GetHandle("batch_node_def_str")});
    }
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(1);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.await"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("future")});
      kernel_ctor.construct_last_uses(1).Assign({true});
      kernel_ctor.construct_results(1).Assign({regs.Def("result")});
    }
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(2);
      kernel_ctor.set_code(kernels.Use("return"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("result")});
    }
    function_ctor.set_num_regs(regs.size());
    function_ctor.construct_output_regs(1).Assign({regs.Use("result")});
  }
  {
    auto function_ctor = functions_ctor.ConstructAt(1);
    function_ctor.construct_name("batch_function");

    mlrt::testing::SymbolTable regs;
    if (num_args == 2) {
      function_ctor.construct_input_regs(2).Assign(
          regs.Def(absl::Span<const std::string>{"input_0", "input_1"}));
    } else {
      function_ctor.construct_input_regs(1).Assign({regs.Def("input_0")});
    }

    auto kernels_ctor = function_ctor.construct_kernels(1);
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(0);
      kernel_ctor.set_code(kernels.Use("return"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("input_0")});
    }
    function_ctor.set_num_regs(regs.size());
    function_ctor.construct_output_regs(1).Assign({regs.Use("input_0")});
  }

  return buffer;
}

TEST(KernelTest, BatchFunctionReusedBytecodeAddressDoesNotCollide) {
  auto buf_2_args = CreateSimpleBatchExecutable(/*num_args=*/2, "shared_a");
  auto buf_1_arg = CreateSimpleBatchExecutable(/*num_args=*/1, "shared_b");

  // Reuse the exact same aligned backing buffer so the second executable's
  // `bc::Function` shares virtual-address offsets with the first.
  const size_t max_size = std::max(buf_2_args.size(), buf_1_arg.size());
  std::vector<std::max_align_t> storage(
      (max_size + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t));
  char* raw_storage = reinterpret_cast<char*>(storage.data());

  mlrt::KernelRegistry registry;
  RegisterTfMlrtKernels(registry);
  RegisterTfMlrtBatchKernels(registry);

  auto work_queue = tfrt::CreateMultiThreadedWorkQueue(
      /*num_threads=*/2, /*num_blocking_threads=*/2);

  tensorflow::SessionOptions session_options;
  tensorflow::FunctionDefLibrary fdef_lib;
  TF_ASSERT_OK_AND_ASSIGN(auto fallback_state, tfrt_stub::FallbackState::Create(
                                                   session_options, fdef_lib));
  std::function<void(std::function<void()>)> runner =
      [](const std::function<void()>& f) { f(); };

  // Deliberately share one ResourceContext with null
  // `client_graph_resource_context` to verify monotonic `executable_id`
  // isolation even on the fallback path.
  tfrt::ResourceContext shared_resource_context;

  auto run_in_reused_buffer = [&](const mlrt::bc::Buffer& src, int32_t value,
                                  const char** out_batch_fn_ptr) {
    std::memset(raw_storage, 0, max_size);
    std::memcpy(raw_storage, src.data(), src.size());
    mlrt::bc::Executable executable(raw_storage);
    *out_batch_fn_ptr = executable.functions()[1].data();
    mlrt::LoadedExecutable loaded_executable(executable, registry);

    tfrt_stub::OpKernelRunnerTable runner_table;
    tfd::FallbackResourceArray resource_array;
    tfd::KernelFallbackCompatRequestState fallback_request_state(
        &runner, &fallback_state->device_manager(), /*step_id=*/0,
        &runner_table, &resource_array, /*user_intra_op_threadpool=*/nullptr,
        /*model_metadata=*/std::nullopt,
        &fallback_state->process_function_library_runtime());

    mlrt::ExecutionContext execution_context(&loaded_executable);
    execution_context.set_work_queue(work_queue.get());
    execution_context.AddUserContext(std::make_unique<Context>(
        &fallback_request_state, &shared_resource_context));

    tensorflow::Tensor input_tensor(tensorflow::DT_INT32, {1});
    input_tensor.flat<int32_t>()(0) = value;
    mlrt::Value arg(tfrt_stub::FallbackTensor(std::move(input_tensor)));
    mlrt::Value result;

    absl::Notification notification;
    execution_context.set_exit_handler(
        [&notification]() { notification.Notify(); });

    std::vector<uint8_t> last_uses = {true};
    execution_context.Call(executable.functions()[0], last_uses,
                           absl::MakeSpan(&arg, 1), absl::MakeSpan(&result, 1));
    mlrt::Execute(execution_context);
    notification.WaitForNotification();
    TF_ASSERT_OK(execution_context.status());

    tensorflow::Tensor expected(tensorflow::DT_INT32, {1});
    expected.flat<int32_t>()(0) = value;
    ExpectEqual(result.Get<tfrt_stub::FallbackTensor>().tensor(), expected);
  };

  const char* first_batch_fn_ptr = nullptr;
  const char* second_batch_fn_ptr = nullptr;
  run_in_reused_buffer(buf_2_args, 100, &first_batch_fn_ptr);
  // Drop the prior batch resource from the reused buffer before overwriting it
  // so no worker thread can read freed bytecode during teardown.
  shared_resource_context.DeleteResource("shared_a");
  run_in_reused_buffer(buf_1_arg, 42, &second_batch_fn_ptr);
  EXPECT_EQ(first_batch_fn_ptr, second_batch_fn_ptr);
  shared_resource_context.DeleteResource("shared_b");
}

mlrt::bc::Buffer CreateExecutableForBatchFunctionWithDeviceOp() {
  mlrt::bc::Buffer buffer;
  mlrt::bc::Allocator allocator(&buffer);

  auto executable_ctor = mlrt::bc::New<mlrt::bc::Executable>(&allocator);

  mlrt::testing::SymbolTable kernels;

  std::vector<std::string> kernel_names = {
      "tf_mlrt.createop", "tf_mlrt.executeop", "tf_mlrt.batch_function.device",
      "tf_mlrt.await", "return"};

  executable_ctor.construct_kernel_names(kernel_names.size())
      .Assign(kernel_names);
  kernels.Def(kernel_names);
  mlrt::testing::AttributeTable attributes(
      executable_ctor.construct_attributes(5));
  PopulateBatchTestAttributesHelper(attributes);

  auto functions_ctor = executable_ctor.construct_functions(2);

  {
    auto function_ctor = functions_ctor.ConstructAt(0);
    function_ctor.construct_name("main");

    mlrt::testing::SymbolTable regs;

    function_ctor.construct_input_regs(2).Assign(
        {regs.Def("custom_device"), regs.Def("input")});

    auto kernels_ctor = function_ctor.construct_kernels(4);

    {
      auto kernel_ctor = kernels_ctor.ConstructAt(0);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.createop"));
      kernel_ctor.construct_attributes(2).Assign(
          {attributes.GetHandle("node_def_str"),
           attributes.GetHandle("op_key")});
    }

    {
      auto kernel_ctor = kernels_ctor.ConstructAt(1);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.batch_function.device"));
      kernel_ctor.construct_arguments(3).Assign(
          regs.Use({"custom_device", "input", "input"}));
      kernel_ctor.construct_results(1).Assign({regs.Def("result_future")});
      kernel_ctor.construct_attributes(3).Assign(
          {attributes.GetHandle("device"), attributes.GetHandle("func_idx"),
           attributes.GetHandle("batch_node_def_str")});
      kernel_ctor.construct_last_uses(3).Assign({0, 0, 0});
    }

    {
      auto kernel_ctor = kernels_ctor.ConstructAt(2);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.await"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("result_future")});
      kernel_ctor.construct_last_uses(1).Assign({true});
      kernel_ctor.construct_results(1).Assign({regs.Def("result")});
    }

    {
      auto kernel_ctor = kernels_ctor.ConstructAt(3);
      kernel_ctor.set_code(kernels.Use("return"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("result")});
    }

    function_ctor.set_num_regs(regs.size());
    function_ctor.construct_output_regs(1).Assign({regs.Use("result")});
  }

  {
    auto function_ctor = functions_ctor.ConstructAt(1);
    function_ctor.construct_name("batch_function");

    mlrt::testing::SymbolTable regs;

    function_ctor.construct_input_regs(2).Assign(
        regs.Def(absl::Span<const std::string>{"input_0", "input_1"}));

    auto kernels_ctor = function_ctor.construct_kernels(2);

    {
      auto kernel_ctor = kernels_ctor.ConstructAt(0);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.executeop"));
      kernel_ctor.construct_arguments(2).Assign(
          regs.Use({"input_0", "input_1"}));
      kernel_ctor.construct_attributes(2).Assign(
          {attributes.GetHandle("node_def_str"),
           attributes.GetHandle("op_key")});
      kernel_ctor.construct_results(1).Assign({regs.Def("result")});
      kernel_ctor.construct_last_uses(2).Assign({0, 0});
    }

    {
      auto kernel_ctor = kernels_ctor.ConstructAt(1);
      kernel_ctor.set_code(kernels.Use("return"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("result")});
    }

    function_ctor.set_num_regs(regs.size());
    function_ctor.construct_output_regs(1).Assign({regs.Use("result")});
  }

  return buffer;
}

TEST(KernelTest, BatchFunctionWithDeviceOp) {
  auto buffer = CreateExecutableForBatchFunctionWithDeviceOp();

  mlrt::bc::Executable executable(buffer.data());

  mlrt::KernelRegistry registry;
  RegisterTfMlrtKernels(registry);
  RegisterTfMlrtBatchKernels(registry);
  mlrt::LoadedExecutable loaded_executable(executable, registry);

  auto work_queue = tfrt::CreateMultiThreadedWorkQueue(
      /*num_threads=*/4, /*num_blocking_threads=*/4);
  mlrt::ExecutionContext execution_context(&loaded_executable);
  execution_context.set_work_queue(work_queue.get());

  tensorflow::SessionOptions session_options;
  tensorflow::FunctionDefLibrary fdef_lib;
  TF_ASSERT_OK_AND_ASSIGN(auto fallback_state, tfrt_stub::FallbackState::Create(
                                                   session_options, fdef_lib));

  std::function<void(std::function<void()>)> runner =
      [](const std::function<void()>& f) { f(); };
  tfrt_stub::OpKernelRunnerTable runner_table;
  tfd::FallbackResourceArray resource_array;
  tfd::KernelFallbackCompatRequestState fallback_request_state(
      &runner, &fallback_state->device_manager(), /*step_id=*/0, &runner_table,
      &resource_array, /*user_intra_op_threadpool=*/nullptr,
      /*model_metadata=*/std::nullopt,
      &fallback_state->process_function_library_runtime());

  tfrt::ResourceContext resource_context;

  auto tf_context =
      std::make_unique<Context>(&fallback_request_state, &resource_context);
  execution_context.AddUserContext(std::move(tf_context));

  class TestDevice : public tfrt_stub::DeviceWithCustomAllocator {
   public:
    using Base = tfrt_stub::DeviceWithCustomAllocator;
    using DeviceWithCustomAllocator::DeviceWithCustomAllocator;
    Allocator* GetAllocator(AllocatorAttributes attr) override {
      allocator_uses_++;
      return Base::GetAllocator(attr);
    }

    int allocator_uses() const { return allocator_uses_; }

   private:
    std::atomic<int> allocator_uses_ = 0;
  };

  std::vector<mlrt::Value> args;
  auto test_device = std::make_shared<TestDevice>(
      fallback_request_state.cpu_device(),
      fallback_request_state.cpu_device()->GetAllocator({}));
  args.push_back(mlrt::Value(std::shared_ptr<Device>(test_device)));

  tensorflow::Tensor input_tensor(tensorflow::DT_INT32, {1});
  input_tensor.flat<int32_t>()(0) = 100;
  args.push_back(
      mlrt::Value(tfrt_stub::FallbackTensor(std::move(input_tensor))));
  mlrt::Value result;

  absl::Notification notification;
  execution_context.set_exit_handler(
      [&notification]() { notification.Notify(); });

  std::vector<uint8_t> last_uses = {true, true};
  execution_context.Call(executable.functions()[0], last_uses,
                         absl::MakeSpan(args), absl::MakeSpan(&result, 1));
  mlrt::Execute(execution_context);

  notification.WaitForNotification();

  TF_ASSERT_OK(execution_context.status());

  tensorflow::Tensor expected(tensorflow::DT_INT32, {1});
  expected.flat<int32_t>()(0) = 200;

  ExpectEqual(result.Get<tfrt_stub::FallbackTensor>().tensor(), expected);
  // Two input tensors; hence two allocator uses.
  EXPECT_EQ(test_device->allocator_uses(), 2);
}

// Verifies that two batches sharing the same step_id (as in split-batch
// execution) get separate XProf event groups:
//   1. Run 2 batches (max_batch_size=1) with the same step_id under
//      ProfilerSession.
//   2. Run XProf's PreprocessXSpace + GroupTfEvents on the captured XSpace.
//   3. Check kGroupId on the 2 "RunMlrtFunction::Execute" worker events:
//      - With step_id as context_id: both get group_id=0 ([0, 0] -> FAILS).
//      - With NewActivityId(): they get distinct group_ids ([0, 1] -> PASSES).
TEST(KernelTest, SplitBatchesProduceDisjointXProfEventGroups) {
  auto buffer = CreateExecutableForBatchFunctionOp();

  mlrt::bc::Executable executable(buffer.data());

  mlrt::KernelRegistry registry;
  RegisterTfMlrtKernels(registry);
  RegisterTfMlrtBatchKernels(registry);
  mlrt::LoadedExecutable loaded_executable(executable, registry);

  auto work_queue = tfrt::CreateMultiThreadedWorkQueue(
      /*num_threads=*/4, /*num_blocking_threads=*/4);

  tensorflow::SessionOptions session_options;
  tensorflow::FunctionDefLibrary fdef_lib;
  TF_ASSERT_OK_AND_ASSIGN(auto fallback_state, tfrt_stub::FallbackState::Create(
                                                   session_options, fdef_lib));

  std::function<void(std::function<void()>)> runner =
      [](const std::function<void()>& f) { f(); };

  // Both calls share this ResourceContext (and batching queue). With
  // max_batch_size=1, each call forms a separate batch.
  tfrt::ResourceContext resource_context;

  auto run_one_batch = [&]() {
    tfrt_stub::OpKernelRunnerTable runner_table;
    tfd::FallbackResourceArray resource_array;
    tfd::KernelFallbackCompatRequestState fallback_request_state(
        &runner, &fallback_state->device_manager(), /*step_id=*/0,
        &runner_table, &resource_array, /*user_intra_op_threadpool=*/nullptr,
        /*model_metadata=*/std::nullopt,
        &fallback_state->process_function_library_runtime());

    mlrt::ExecutionContext execution_context(&loaded_executable);
    execution_context.set_work_queue(work_queue.get());
    execution_context.AddUserContext(
        std::make_unique<Context>(&fallback_request_state, &resource_context));

    tensorflow::Tensor input_tensor(tensorflow::DT_INT32, {1});
    input_tensor.flat<int32_t>()(0) = 100;
    mlrt::Value arg(tfrt_stub::FallbackTensor(std::move(input_tensor)));
    mlrt::Value result;

    absl::Notification notification;
    execution_context.set_exit_handler(
        [&notification]() { notification.Notify(); });

    std::vector<uint8_t> last_uses = {true};
    execution_context.Call(executable.functions()[0], last_uses,
                           absl::MakeSpan(&arg, 1), absl::MakeSpan(&result, 1));
    mlrt::Execute(execution_context);

    notification.WaitForNotification();
    TF_ASSERT_OK(execution_context.status());
  };

  std::unique_ptr<tsl::ProfilerSession> profiler =
      tsl::ProfilerSession::Create(tsl::ProfilerSession::DefaultOptions());

  run_one_batch();
  run_one_batch();

  tensorflow::profiler::XSpace space;
  TF_ASSERT_OK(profiler->CollectData(&space));

  tsl::profiler::PreprocessXSpace(&space);
  tsl::profiler::GroupTfEvents(&space);

  int num_process_batch_events = 0;
  std::vector<int64_t> execute_group_ids;
  for (const tensorflow::profiler::XPlane& plane : space.planes()) {
    if (plane.name() != tsl::profiler::kHostThreadsPlaneName) continue;
    tsl::profiler::XPlaneVisitor plane_visitor =
        tsl::profiler::CreateTfXPlaneVisitor(&plane);
    plane_visitor.ForEachLine([&](const tsl::profiler::XLineVisitor& line) {
      line.ForEachEvent([&](const tsl::profiler::XEventVisitor& event) {
        if (event.Name() == "ProcessBatch") ++num_process_batch_events;
        if (event.Name() != "RunMlrtFunction::Execute") return;
        std::optional<tsl::profiler::XStatVisitor> group_id =
            event.GetStat(tsl::profiler::StatType::kGroupId);
        if (group_id.has_value()) {
          execute_group_ids.push_back(group_id->IntValue());
        }
      });
    });
  }

  ASSERT_EQ(num_process_batch_events, 2);
  ASSERT_EQ(execute_group_ids.size(), 2);
  EXPECT_NE(execute_group_ids[0], execute_group_ids[1]);
}

// A batch function with a priority aware queue that has room for a single
// batch of 10 inputs, which is only processed once it is full.
constexpr char kPriorityAwareBatchNodeDefStr[] =
    R"pb(name: "BatchFunction"
         op: "MlrtBatchFunction"
         input: "dummy_arg"
         input: "dummy_arg"
         device: "/job:localhost/replica:0/task:0/device:CPU:0"
         attr {
           key: "num_batch_threads"
           value { i: 1 }
         }
         attr {
           key: "max_batch_size"
           value { i: 10 }
         }
         attr {
           key: "batch_timeout_micros"
           value { i: 100000000 }
         }
         attr {
           key: "max_enqueued_batches"
           value { i: 1 }
         }
         attr {
           key: "enable_priority_aware_batch_scheduler"
           value { b: true }
         }
         attr {
           key: "Tin"
           value { list { type: DT_INT32 type: DT_INT32 } }
         }
         attr {
           key: "Tcaptured"
           value { list {} }
         }
         attr {
           key: "Tout"
           value { list { type: DT_INT32 } }
         })pb";

TEST(KernelTest, BatchFunctionOpUsesLatencyPriorityAndAdmissionOrder) {
  auto buffer =
      CreateExecutableForBatchFunctionOp(kPriorityAwareBatchNodeDefStr);

  mlrt::bc::Executable executable(buffer.data());

  mlrt::KernelRegistry registry;
  RegisterTfMlrtKernels(registry);
  RegisterTfMlrtBatchKernels(registry);
  mlrt::LoadedExecutable loaded_executable(executable, registry);

  auto work_queue = tfrt::CreateMultiThreadedWorkQueue(
      /*num_threads=*/4, /*num_blocking_threads=*/4);

  tensorflow::SessionOptions session_options;
  tensorflow::FunctionDefLibrary fdef_lib;
  TF_ASSERT_OK_AND_ASSIGN(auto fallback_state, tfrt_stub::FallbackState::Create(
                                                   session_options, fdef_lib));

  std::function<void(std::function<void()>)> runner =
      [](const std::function<void()>& f) { f(); };

  // All the calls share this ResourceContext (and batching queue).
  tfrt::ResourceContext resource_context;

  // A call of the batch function, which completes when its batch is processed
  // or when it is evicted from the batching queue.
  struct Call {
    tfrt_stub::OpKernelRunnerTable runner_table;
    tfd::FallbackResourceArray resource_array;
    std::optional<tfd::KernelFallbackCompatRequestState> request_state;
    // Declared before `execution_context`, which refers to them.
    mlrt::Value result;
    absl::Notification done;
    std::optional<mlrt::ExecutionContext> execution_context;
  };
  auto start_call = [&](int num_inputs, int32_t latency_priority,
                        std::optional<int64_t> admission_order) {
    auto call = std::make_unique<Call>();
    call->request_state.emplace(
        &runner, &fallback_state->device_manager(), /*step_id=*/0,
        &call->runner_table, &call->resource_array,
        /*user_intra_op_threadpool=*/nullptr, /*model_metadata=*/std::nullopt,
        &fallback_state->process_function_library_runtime());
    call->request_state->set_latency_priority(latency_priority);
    call->request_state->set_admission_order(admission_order);

    call->execution_context.emplace(&loaded_executable);
    call->execution_context->set_work_queue(work_queue.get());
    call->execution_context->AddUserContext(
        std::make_unique<Context>(&*call->request_state, &resource_context));
    call->execution_context->set_exit_handler(
        [done = &call->done]() { done->Notify(); });

    tensorflow::Tensor input_tensor(tensorflow::DT_INT32, {num_inputs});
    input_tensor.flat<int32_t>().setConstant(100);
    mlrt::Value arg(tfrt_stub::FallbackTensor(std::move(input_tensor)));
    std::vector<uint8_t> last_uses = {true};
    call->execution_context->Call(executable.functions()[0], last_uses,
                                  absl::MakeSpan(&arg, 1),
                                  absl::MakeSpan(&call->result, 1));
    mlrt::Execute(*call->execution_context);
    return call;
  };

  // The queue does not have room for the inputs of the third call, which has
  // a higher latency priority than the first two: it evicts the one with the
  // higher admission order, although that one was scheduled first.
  auto higher_admission_order_call = start_call(
      /*num_inputs=*/3, /*latency_priority=*/0, /*admission_order=*/2);
  auto lower_admission_order_call = start_call(
      /*num_inputs=*/3, /*latency_priority=*/0, /*admission_order=*/1);
  auto higher_latency_priority_call = start_call(
      /*num_inputs=*/6, /*latency_priority=*/1,
      /*admission_order=*/std::nullopt);
  higher_admission_order_call->done.WaitForNotification();
  EXPECT_EQ(higher_admission_order_call->execution_context->status().code(),
            absl::StatusCode::kUnavailable);

  // This call fills the batch, which is then processed.
  auto last_call = start_call(/*num_inputs=*/1, /*latency_priority=*/0,
                              /*admission_order=*/std::nullopt);
  lower_admission_order_call->done.WaitForNotification();
  TF_EXPECT_OK(lower_admission_order_call->execution_context->status());
  higher_latency_priority_call->done.WaitForNotification();
  TF_EXPECT_OK(higher_latency_priority_call->execution_context->status());
  last_call->done.WaitForNotification();
  TF_EXPECT_OK(last_call->execution_context->status());
}

class TestBatchHook : public mlrt::UserContext<TestBatchHook> {
 public:
  explicit TestBatchHook(std::function<void(int32_t)>* fn = nullptr)
      : fn_(fn) {}

  // Called by `test.batch_hook`, which runs in the batch function.
  void Run(int32_t val) const {
    if (fn_ != nullptr && *fn_ != nullptr) {
      (*fn_)(val);
    }
  }

 private:
  std::function<void(int32_t)>* fn_ = nullptr;
};

void RegisterTestBatchHookKernel(mlrt::KernelRegistry& registry) {
  registry.Register(
      "test.batch_hook", +[](mlrt::KernelFrame frame) {
        const auto& tensor =
            frame.arguments()[0].Get<tfrt_stub::FallbackTensor>().tensor();
        const int32_t val = tensor.flat<int32_t>()(0);
        frame.execution_context().GetUserContext<TestBatchHook>().Run(val);
        frame.results()[0] = frame.arguments()[0];
      });
}

class ExecutionOrderRecorder {
 public:
  void Record(int32_t val) {
    absl::MutexLock lock(mu_);
    order_.push_back(val);
  }

  std::vector<int32_t> Snapshot() {
    absl::MutexLock lock(mu_);
    return order_;
  }

 private:
  absl::Mutex mu_;
  std::vector<int32_t> order_ ABSL_GUARDED_BY(mu_);
};

mlrt::bc::Buffer CreateExecutableForPriorityAwareBatchFunctionOp(
    absl::string_view mixed_priority_policy =
        "low_priority_padding_with_max_batch_size",
    int num_batch_threads = 1,
    bool enable_priority_aware_batch_scheduler = false,
    bool enable_priority_task_queue = true) {
  mlrt::bc::Buffer buffer;
  mlrt::bc::Allocator allocator(&buffer);

  auto executable_ctor = mlrt::bc::New<mlrt::bc::Executable>(&allocator);

  mlrt::testing::SymbolTable kernels;
  std::vector<std::string> kernel_names = {
      "tf_mlrt.batch_function", "tf_mlrt.await", "test.batch_hook", "return"};
  executable_ctor.construct_kernel_names(kernel_names.size())
      .Assign(kernel_names);
  kernels.Def(kernel_names);

  mlrt::testing::AttributeTable attributes(
      executable_ctor.construct_attributes(3));
  attributes.Add("device", "/device:CPU:0");
  attributes.Add("func_idx", 1);
  attributes.Add("batch_node_def_str",
                 absl::Substitute(
                     R"pb(name: "BatchFunction"
                          op: "MlrtBatchFunction"
                          input: "dummy_arg"
                          device: "/job:localhost/replica:0/task:0/device:CPU:0"
                          attr {
                            key: "num_batch_threads"
                            value { i: $1 }
                          }
                          attr {
                            key: "max_batch_size"
                            value { i: 1 }
                          }
                          attr {
                            key: "allowed_batch_sizes"
                            value { list { i: 1 } }
                          }
                          attr {
                            key: "batch_timeout_micros"
                            value { i: 0 }
                          }
                          attr {
                            key: "max_enqueued_batches"
                            value { i: 10 }
                          }
                          attr {
                            key: "mixed_priority_policy"
                            value { s: "$0" }
                          }
                          attr {
                            key: "batch_padding_policy"
                            value { s: "PAD_UP" }
                          }
                          attr {
                            key: "container"
                            value { s: "container" }
                          }
                          attr {
                            key: "shared_name"
                            value { s: "shared_name" }
                          }
                          attr {
                            key: "batching_queue"
                            value { s: "batching_queue" }
                          }
                          attr {
                            key: "enable_large_batch_splitting"
                            value { b: false }
                          }
                          attr {
                            key: "enable_priority_aware_batch_scheduler"
                            value { b: $2 }
                          }
                          attr {
                            key: "enable_priority_task_queue"
                            value { b: $3 }
                          }
                          attr {
                            key: "num_warmup_batch_threads"
                            value { i: 0 }
                          }
                          attr {
                            key: "Tin"
                            value { list { type: DT_INT32 } }
                          }
                          attr {
                            key: "Tcaptured"
                            value { list {} }
                          }
                          attr {
                            key: "Tout"
                            value { list { type: DT_INT32 } }
                          })pb",
                     mixed_priority_policy, num_batch_threads,
                     enable_priority_aware_batch_scheduler ? "true" : "false",
                     enable_priority_task_queue ? "true" : "false"));

  auto functions_ctor = executable_ctor.construct_functions(2);
  {
    auto function_ctor = functions_ctor.ConstructAt(0);
    function_ctor.construct_name("main");

    mlrt::testing::SymbolTable regs;
    function_ctor.construct_input_regs(1).Assign({regs.Def("input")});

    auto kernels_ctor = function_ctor.construct_kernels(3);
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(0);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.batch_function"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("input")});
      kernel_ctor.construct_results(1).Assign({regs.Def("result_future")});
      kernel_ctor.construct_attributes(3).Assign(
          {attributes.GetHandle("device"), attributes.GetHandle("func_idx"),
           attributes.GetHandle("batch_node_def_str")});
      kernel_ctor.construct_last_uses(1).Assign({0});
    }
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(1);
      kernel_ctor.set_code(kernels.Use("tf_mlrt.await"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("result_future")});
      kernel_ctor.construct_last_uses(1).Assign({true});
      kernel_ctor.construct_results(1).Assign({regs.Def("result")});
    }
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(2);
      kernel_ctor.set_code(kernels.Use("return"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("result")});
    }

    function_ctor.set_num_regs(regs.size());
    function_ctor.construct_output_regs(1).Assign({regs.Use("result")});
  }
  {
    auto function_ctor = functions_ctor.ConstructAt(1);
    function_ctor.construct_name("batch_function");

    mlrt::testing::SymbolTable regs;
    function_ctor.construct_input_regs(1).Assign({regs.Def("input_0")});

    auto kernels_ctor = function_ctor.construct_kernels(2);
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(0);
      kernel_ctor.set_code(kernels.Use("test.batch_hook"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("input_0")});
      kernel_ctor.construct_results(1).Assign({regs.Def("result")});
      kernel_ctor.construct_last_uses(1).Assign({0});
    }
    {
      auto kernel_ctor = kernels_ctor.ConstructAt(1);
      kernel_ctor.set_code(kernels.Use("return"));
      kernel_ctor.construct_arguments(1).Assign({regs.Use("result")});
    }

    function_ctor.set_num_regs(regs.size());
    function_ctor.construct_output_regs(1).Assign({regs.Use("result")});
  }

  return buffer;
}

struct AsyncPriorityAwareBatchCall {
  // mlrt::ExecutionContext sizes its user-context vector to the highest
  // UserContext::id() seen at construction time, so register every UserContext
  // type used by these tests before constructing `execution_context`.
  struct RegisterUserContexts {
    RegisterUserContexts() {
      (void)Context::id();
      (void)TestBatchHook::id();
    }
  };

  AsyncPriorityAwareBatchCall(const mlrt::LoadedExecutable& loaded_executable,
                              tfrt::ConcurrentWorkQueue* work_queue,
                              tfrt_stub::FallbackState& fallback_state,
                              tfrt::ResourceContext* resource_context,
                              const std::string& model_name,
                              int64_t model_version, int32_t input_value,
                              std::function<void(int32_t)> hook)
      : hook_fn(std::move(hook)),
        runner([](const std::function<void()>& f) { f(); }),
        model_metadata([&] {
          tensorflow::SessionMetadata metadata;
          metadata.set_name(model_name);
          metadata.set_version(model_version);
          return metadata;
        }()),
        fallback_request_state(
            &runner, &fallback_state.device_manager(),
            /*step_id=*/0, &runner_table, &resource_array,
            /*user_intra_op_threadpool=*/nullptr, model_metadata,
            &fallback_state.process_function_library_runtime()),
        execution_context(&loaded_executable) {
    execution_context.set_work_queue(work_queue);
    execution_context.AddUserContext(
        std::make_unique<Context>(&fallback_request_state, resource_context));
    execution_context.AddUserContext(std::make_unique<TestBatchHook>(&hook_fn));

    tensorflow::Tensor input_tensor(tensorflow::DT_INT32, {1});
    input_tensor.flat<int32_t>()(0) = input_value;
    arg = mlrt::Value(tfrt_stub::FallbackTensor(std::move(input_tensor)));
    execution_context.set_exit_handler([this]() { done.Notify(); });
  }

  AsyncPriorityAwareBatchCall(const AsyncPriorityAwareBatchCall&) = delete;
  AsyncPriorityAwareBatchCall& operator=(const AsyncPriorityAwareBatchCall&) =
      delete;

  void Start(mlrt::bc::Function entry_function) {
    started = true;
    execution_context.Call(entry_function, last_uses, absl::MakeSpan(&arg, 1),
                           absl::MakeSpan(&result, 1));
    mlrt::Execute(execution_context);
  }

  void WaitIfStarted() {
    if (started) {
      EXPECT_TRUE(done.WaitForNotificationWithTimeout(absl::Seconds(10)));
    }
  }

  RegisterUserContexts register_user_contexts;
  std::function<void(int32_t)> hook_fn;
  std::function<void(std::function<void()>)> runner;
  tfrt_stub::OpKernelRunnerTable runner_table;
  tfd::FallbackResourceArray resource_array;
  tensorflow::SessionMetadata model_metadata;
  tfd::KernelFallbackCompatRequestState fallback_request_state;
  // Declared before `execution_context`, which refers to them.
  std::vector<uint8_t> last_uses = {true};
  mlrt::Value arg;
  mlrt::Value result;
  absl::Notification done;
  mlrt::ExecutionContext execution_context;
  bool started = false;
};

// Verifies that three distinct batch ops (represented by separate
// ResourceContexts) share a single 1-thread ranked scheduler and run queued
// batches in priority order.
void VerifySharedSchedulerAndQueueRanking(
    absl::string_view mixed_priority_policy,
    const std::array<std::string, 3>& model_names,
    bool enable_priority_aware_batch_scheduler,
    bool enable_priority_task_queue) {
  auto buffer = CreateExecutableForPriorityAwareBatchFunctionOp(
      mixed_priority_policy, /*num_batch_threads=*/1,
      enable_priority_aware_batch_scheduler, enable_priority_task_queue);
  mlrt::bc::Executable executable(buffer.data());

  mlrt::KernelRegistry registry;
  RegisterTfMlrtKernels(registry);
  RegisterTfMlrtBatchKernels(registry);
  RegisterTestBatchHookKernel(registry);
  mlrt::LoadedExecutable loaded_executable(executable, registry);

  tensorflow::SessionOptions session_options;
  tensorflow::FunctionDefLibrary fdef_lib;
  TF_ASSERT_OK_AND_ASSIGN(auto fallback_state, tfrt_stub::FallbackState::Create(
                                                   session_options, fdef_lib));
  auto work_queue = tfrt::CreateMultiThreadedWorkQueue(
      /*num_threads=*/8, /*num_blocking_threads=*/8);

  tfrt::ResourceContext resource_context_1;
  tfrt::ResourceContext resource_context_2;
#if defined(PLATFORM_GOOGLE)
  tfrt::ResourceContext resource_context_3;
#endif

  absl::Notification batch_1_started;
  absl::Notification unblock_batch_1;
  std::atomic<bool> secondary_batch_notified = false;
  absl::Notification secondary_batch_started;
  ExecutionOrderRecorder recorder;

  auto record_and_signal = [&](int32_t val) {
    recorder.Record(val);
    if (!secondary_batch_notified.exchange(true, std::memory_order_relaxed)) {
      secondary_batch_started.Notify();
    }
  };

  AsyncPriorityAwareBatchCall call_1(loaded_executable, work_queue.get(),
                                     *fallback_state, &resource_context_1,
                                     model_names[0], /*model_version=*/1,
                                     /*input_value=*/10, [&](int32_t val) {
                                       recorder.Record(val);
                                       batch_1_started.Notify();
                                       unblock_batch_1.WaitForNotification();
                                     });
  AsyncPriorityAwareBatchCall call_2(loaded_executable, work_queue.get(),
                                     *fallback_state, &resource_context_2,
                                     model_names[1], /*model_version=*/1,
                                     /*input_value=*/20, record_and_signal);
#if defined(PLATFORM_GOOGLE)
  AsyncPriorityAwareBatchCall call_3(loaded_executable, work_queue.get(),
                                     *fallback_state, &resource_context_3,
                                     model_names[2], /*model_version=*/1,
                                     /*input_value=*/30, record_and_signal);
#endif

  absl::Cleanup cleanup = [&] {
    if (!unblock_batch_1.HasBeenNotified()) {
      unblock_batch_1.Notify();
    }
    call_1.WaitIfStarted();
    call_2.WaitIfStarted();
#if defined(PLATFORM_GOOGLE)
    call_3.WaitIfStarted();
#endif
  };

  call_1.Start(executable.functions()[0]);
  ASSERT_TRUE(
      batch_1_started.WaitForNotificationWithTimeout(absl::Seconds(10)));

#if defined(PLATFORM_GOOGLE)
  {
    tsl::criticality::ScopedCriticality scoped_criticality(
        tsl::criticality::Criticality::kCritical);
    call_2.Start(executable.functions()[0]);
  }
  {
    tsl::criticality::ScopedCriticality scoped_criticality(
        tsl::criticality::Criticality::kCriticalPlus);
    call_3.Start(executable.functions()[0]);
  }
#else
  call_2.Start(executable.functions()[0]);
#endif

  // All ops share the single 1-thread scheduler, so secondary batches must wait
  // while call_1 holds the thread.
  EXPECT_FALSE(secondary_batch_started.WaitForNotificationWithTimeout(
      absl::Milliseconds(200)));

  unblock_batch_1.Notify();
  call_1.WaitIfStarted();
  call_2.WaitIfStarted();
  TF_ASSERT_OK(call_1.execution_context.status());
  TF_ASSERT_OK(call_2.execution_context.status());
#if defined(PLATFORM_GOOGLE)
  call_3.WaitIfStarted();
  TF_ASSERT_OK(call_3.execution_context.status());
  EXPECT_THAT(recorder.Snapshot(), ::testing::ElementsAre(10, 30, 20));
#else
  EXPECT_THAT(recorder.Snapshot(), ::testing::ElementsAre(10, 20));
#endif
}

TEST(KernelTest, PriorityTaskQueueIsolatesOps) {
  auto buffer = CreateExecutableForPriorityAwareBatchFunctionOp(
      /*mixed_priority_policy=*/"low_priority_padding_with_max_batch_size",
      /*num_batch_threads=*/1,
      /*enable_priority_aware_batch_scheduler=*/false,
      /*enable_priority_task_queue=*/true);
  mlrt::bc::Executable executable(buffer.data());

  mlrt::KernelRegistry registry;
  RegisterTfMlrtKernels(registry);
  RegisterTfMlrtBatchKernels(registry);
  RegisterTestBatchHookKernel(registry);
  mlrt::LoadedExecutable loaded_executable(executable, registry);

  tensorflow::SessionOptions session_options;
  tensorflow::FunctionDefLibrary fdef_lib;
  TF_ASSERT_OK_AND_ASSIGN(auto fallback_state, tfrt_stub::FallbackState::Create(
                                                   session_options, fdef_lib));
  auto work_queue = tfrt::CreateMultiThreadedWorkQueue(
      /*num_threads=*/8, /*num_blocking_threads=*/8);

  tfrt::ResourceContext resource_context_op1;
  tfrt::ResourceContext resource_context_op2;
  tfrt::ResourceContext resource_context_model_b;

  absl::Notification batch_op1_started;
  absl::Notification unblock_batch_op1;
  absl::Notification batch_op2_started;
  absl::Notification batch_model_b_started;

  AsyncPriorityAwareBatchCall call_op1(
      loaded_executable, work_queue.get(), *fallback_state,
      &resource_context_op1, "model_a", /*model_version=*/1,
      /*input_value=*/11, [&](int32_t) {
        batch_op1_started.Notify();
        unblock_batch_op1.WaitForNotification();
      });
  AsyncPriorityAwareBatchCall call_op2(
      loaded_executable, work_queue.get(), *fallback_state,
      &resource_context_op2, "model_a", /*model_version=*/1,
      /*input_value=*/22, [&](int32_t) { batch_op2_started.Notify(); });
  AsyncPriorityAwareBatchCall call_model_b(
      loaded_executable, work_queue.get(), *fallback_state,
      &resource_context_model_b, "model_b", /*model_version=*/1,
      /*input_value=*/33, [&](int32_t) { batch_model_b_started.Notify(); });

  absl::Cleanup cleanup = [&] {
    if (!unblock_batch_op1.HasBeenNotified()) {
      unblock_batch_op1.Notify();
    }
    call_op1.WaitIfStarted();
    call_op2.WaitIfStarted();
    call_model_b.WaitIfStarted();
  };

  // Hold op1's single batch thread inside test.batch_hook.
  call_op1.Start(executable.functions()[0]);
  ASSERT_TRUE(
      batch_op1_started.WaitForNotificationWithTimeout(absl::Seconds(10)));

  // Another priority-task-queue op in the same model version and an op in a
  // different model each get their own scheduler and run without waiting.
  call_op2.Start(executable.functions()[0]);
  call_model_b.Start(executable.functions()[0]);
  ASSERT_TRUE(
      batch_op2_started.WaitForNotificationWithTimeout(absl::Seconds(5)));
  ASSERT_TRUE(
      batch_model_b_started.WaitForNotificationWithTimeout(absl::Seconds(5)));
  call_op2.WaitIfStarted();
  call_model_b.WaitIfStarted();
  TF_ASSERT_OK(call_op2.execution_context.status());
  TF_ASSERT_OK(call_model_b.execution_context.status());

  unblock_batch_op1.Notify();
  call_op1.WaitIfStarted();
  TF_ASSERT_OK(call_op1.execution_context.status());

  tensorflow::Tensor expected_op1(tensorflow::DT_INT32, {1});
  expected_op1.flat<int32_t>()(0) = 11;
  ExpectEqual(call_op1.result.Get<tfrt_stub::FallbackTensor>().tensor(),
              expected_op1);

  tensorflow::Tensor expected_op2(tensorflow::DT_INT32, {1});
  expected_op2.flat<int32_t>()(0) = 22;
  ExpectEqual(call_op2.result.Get<tfrt_stub::FallbackTensor>().tensor(),
              expected_op2);

  tensorflow::Tensor expected_model_b(tensorflow::DT_INT32, {1});
  expected_model_b.flat<int32_t>()(0) = 33;
  ExpectEqual(call_model_b.result.Get<tfrt_stub::FallbackTensor>().tensor(),
              expected_model_b);
}

#if defined(PLATFORM_GOOGLE)
// Tests that `enable_priority_task_queue` alone gives a batch op a priority
// task queue. While the single batch thread of the op is held, a critical-plus
// request that arrives after a critical request runs before it. Without a
// priority task queue, the op would run them in arrival order.
TEST(KernelTest, PriorityTaskQueueRunsHigherCriticalityRequestFirst) {
  auto buffer = CreateExecutableForPriorityAwareBatchFunctionOp(
      /*mixed_priority_policy=*/"low_priority_padding_with_max_batch_size",
      /*num_batch_threads=*/1,
      /*enable_priority_aware_batch_scheduler=*/false,
      /*enable_priority_task_queue=*/true);
  mlrt::bc::Executable executable(buffer.data());

  mlrt::KernelRegistry registry;
  RegisterTfMlrtKernels(registry);
  RegisterTfMlrtBatchKernels(registry);
  RegisterTestBatchHookKernel(registry);
  mlrt::LoadedExecutable loaded_executable(executable, registry);

  tensorflow::SessionOptions session_options;
  tensorflow::FunctionDefLibrary fdef_lib;
  TF_ASSERT_OK_AND_ASSIGN(auto fallback_state, tfrt_stub::FallbackState::Create(
                                                   session_options, fdef_lib));
  auto work_queue = tfrt::CreateMultiThreadedWorkQueue(
      /*num_threads=*/8, /*num_blocking_threads=*/8);

  // The calls share this ResourceContext, so they are requests to one batch
  // op and its batching queue.
  tfrt::ResourceContext resource_context;

  absl::Notification batch_1_started;
  absl::Notification unblock_batch_1;
  ExecutionOrderRecorder recorder;

  AsyncPriorityAwareBatchCall call_1(loaded_executable, work_queue.get(),
                                     *fallback_state, &resource_context,
                                     "ordering_model", /*model_version=*/1,
                                     /*input_value=*/10, [&](int32_t val) {
                                       recorder.Record(val);
                                       batch_1_started.Notify();
                                       unblock_batch_1.WaitForNotification();
                                     });
  AsyncPriorityAwareBatchCall call_2(
      loaded_executable, work_queue.get(), *fallback_state, &resource_context,
      "ordering_model", /*model_version=*/1, /*input_value=*/20,
      [&](int32_t val) { recorder.Record(val); });
  AsyncPriorityAwareBatchCall call_3(
      loaded_executable, work_queue.get(), *fallback_state, &resource_context,
      "ordering_model", /*model_version=*/1, /*input_value=*/30,
      [&](int32_t val) { recorder.Record(val); });

  absl::Cleanup cleanup = [&] {
    if (!unblock_batch_1.HasBeenNotified()) {
      unblock_batch_1.Notify();
    }
    call_1.WaitIfStarted();
    call_2.WaitIfStarted();
    call_3.WaitIfStarted();
  };

  // Hold the single batch thread of the op inside test.batch_hook.
  call_1.Start(executable.functions()[0]);
  ASSERT_TRUE(
      batch_1_started.WaitForNotificationWithTimeout(absl::Seconds(10)));

  // Both requests wait in the queue of the op, the critical one first.
  {
    tsl::criticality::ScopedCriticality scoped_criticality(
        tsl::criticality::Criticality::kCritical);
    call_2.Start(executable.functions()[0]);
  }
  {
    tsl::criticality::ScopedCriticality scoped_criticality(
        tsl::criticality::Criticality::kCriticalPlus);
    call_3.Start(executable.functions()[0]);
  }

  unblock_batch_1.Notify();
  call_1.WaitIfStarted();
  call_2.WaitIfStarted();
  call_3.WaitIfStarted();
  TF_ASSERT_OK(call_1.execution_context.status());
  TF_ASSERT_OK(call_2.execution_context.status());
  TF_ASSERT_OK(call_3.execution_context.status());
  EXPECT_THAT(recorder.Snapshot(), ::testing::ElementsAre(10, 30, 20));
}
#endif

// Note: exercises the process-wide `SharedBatchScheduler<BatchTask>` singleton
// and assumes no earlier test in this binary created it with
// `num_batch_threads > 1`.
TEST(KernelTest,
     PriorityAwareBatchFunctionSharesGlobalSchedulerAndRanksQueues) {
  VerifySharedSchedulerAndQueueRanking(
      /*mixed_priority_policy=*/"low_priority_padding_with_max_batch_size",
      {"model_a", "model_b", "model_c"},
      /*enable_priority_aware_batch_scheduler=*/true,
      /*enable_priority_task_queue=*/false);
}

// Note: exercises the process-wide `SharedBatchScheduler<BatchTask>` singleton
// and assumes no earlier test in this binary created it with
// `num_batch_threads > 1`.
TEST(KernelTest, PriorityMergeStaysOnGlobalSchedulerWithPriorityTaskQueue) {
  VerifySharedSchedulerAndQueueRanking(
      /*mixed_priority_policy=*/"priority_merge",
      {"merge_model_a", "merge_model_b", "merge_model_c"},
      /*enable_priority_aware_batch_scheduler=*/false,
      /*enable_priority_task_queue=*/true);
}

}  // namespace
}  // namespace tf_mlrt
}  // namespace tensorflow
