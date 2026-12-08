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

#include "tensorflow/core/tfrt/ifrt/ifrt_serving_executable.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/globals.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/IR/BuiltinOps.h"  // from @llvm-project
#include "mlir/IR/DialectRegistry.h"  // from @llvm-project
#include "mlir/IR/MLIRContext.h"  // from @llvm-project
#include "mlir/IR/OwningOpRef.h"  // from @llvm-project
#include "mlir/InitAllDialects.h"  // from @llvm-project
#include "mlir/Parser/Parser.h"  // from @llvm-project
#include "mlir/Support/LLVM.h"  // from @llvm-project
#include "tensorflow/compiler/mlir/tensorflow/dialect_registration.h"
#include "tensorflow/compiler/mlir/tfrt/transforms/ifrt/ifrt_types.h"
#include "tensorflow/compiler/mlir/tfrt/transforms/ifrt/tf2hlo.h"
#include "tensorflow/compiler/tf2xla/xla_helpers.h"
#include "xla/pjrt/mlir_to_hlo.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/python/ifrt/array.h"
#include "xla/python/ifrt/client.h"
#include "xla/python/ifrt/compiler.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/executable.h"
#include "xla/python/ifrt/hlo/hlo_program.h"
#include "xla/python/ifrt/host_callback.h"
#include "xla/python/ifrt/program.h"
#include "xla/python/ifrt/test_util.h"
#include "xla/python/pjrt_ifrt/xla_compiler.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/framework/serving_device_selector.h"
#include "xla/tsl/framework/test_util/mock_serving_device_selector.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/lib/monitoring/cell_reader.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/xla_data.pb.h"
#include "tensorflow/core/common_runtime/device_mgr.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_matcher.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_testutil.h"
#include "tensorflow/core/framework/tensor_util.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/tfrt/ifrt/ifrt_persistent_compilation_cache.h"
#include "tensorflow/core/tfrt/ifrt/ifrt_program.h"
#include "tensorflow/core/tfrt/ifrt/ifrt_restore_tensor_registry.h"
#include "tensorflow/core/tfrt/ifrt/ifrt_serving_executable_test_util.h"
#include "tensorflow/core/tfrt/ifrt/sharding_utils.h"
#include "tensorflow/core/tfrt/ifrt/tf_host_callback.h"
#include "tsl/platform/tstring.h"

namespace tensorflow {
namespace ifrt_serving {
namespace {
using tensorflow::ifrt_serving::test_utils::GetMlirModulePath;
using ::tensorflow::test::AsTensor;
using ::tensorflow::test::TensorEq;
using ::testing::_;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::NiceMock;
using ::testing::Not;
using ::testing::Return;
using ::tsl::monitoring::testing::CellReader;

// Helper to set up a mock expectation for `ReserveDevice`.
// It returns device reservations in a round-robin fashion, cycling through
// available cores.
void SetUpMockDeviceReservation(
    tsl::test_util::MockServingDeviceSelector& selector, int64_t program_id,
    int num_cores) {
  auto device_index = std::make_shared<int>(0);
  int num_cores_const = std::max(1, num_cores);
  EXPECT_CALL(selector, ReserveDevice(absl::StrCat(program_id)))
      .WillRepeatedly([device_index, num_cores_const](::testing::Unused) {
        return tsl::DeviceReservation((*device_index)++ % num_cores_const,
                                      /*selector=*/nullptr);
      });
}

// Mock class for TpuH2DTransferExecutor.
// By default, `ScheduledH2DTransfers` pads input tensors to their static shapes
// based on `ifrt_shape` before calling the base class method.
class MockH2DTransferExecutor : public H2DTransferExecutor {
 public:
  explicit MockH2DTransferExecutor(xla::ifrt::Client& client)
      : H2DTransferExecutor(client) {
    ON_CALL(*this, ScheduledH2DTransfers(_, _))
        .WillByDefault([this](absl::Span<const InputHandle> handles,
                              tsl::thread::ThreadPool& thread_pool)
                           -> absl::StatusOr<
                               tsl::Future<std::vector<xla::ifrt::ArrayRef>>> {
          std::vector<InputHandle> new_handles;
          new_handles.reserve(handles.size());
          for (const auto& handle : handles) {
            new_handles.push_back(handle);
            tensorflow::TensorShape static_shape;
            if (handle.input_xla_shape != nullptr) {
              static_shape =
                  tensorflow::TensorShape(handle.input_xla_shape->dimensions());
            } else if (handle.ifrt_shape != nullptr) {
              static_shape = tensorflow::TensorShape(handle.ifrt_shape->dims());
            } else {
              static_shape = handle.tensor.shape();
            }
            if (handle.tensor.shape() != static_shape) {
              tensorflow::Tensor padded_tensor(handle.tensor.dtype(),
                                               static_shape);
              tensorflow::tensor::DeepCopy(handle.tensor, &padded_tensor);
              new_handles.back().tensor = padded_tensor;
            }
          }
          return H2DTransferExecutor::ScheduledH2DTransfers(new_handles,
                                                            thread_pool);
        });
    ON_CALL(*this, RunH2DTransfers()).WillByDefault(Return(absl::OkStatus()));
  }

  MOCK_METHOD(absl::StatusOr<tsl::Future<std::vector<xla::ifrt::ArrayRef>>>,
              ScheduledH2DTransfers,
              (absl::Span<const InputHandle> handles,
               tsl::thread::ThreadPool& thread_pool),
              (override));
  MOCK_METHOD(absl::Status, RunH2DTransfers, (), (override));
};

class MockH2DTransferExecutorFactory : public H2DTransferExecutorFactory {
 public:
  MockH2DTransferExecutorFactory() {
    ON_CALL(*this, CreateH2DTransferExecutor(_))
        .WillByDefault([&](xla::ifrt::Client& client) {
          return std::make_unique<MockH2DTransferExecutor>(client);
        });
  }

  MOCK_METHOD(absl::StatusOr<std::unique_ptr<H2DTransferExecutor>>,
              CreateH2DTransferExecutor, (xla::ifrt::Client & ifrt_client),
              (override));
};

struct VariableInputTestParam {
  std::vector<tensorflow::Tensor> in_tensors;
  std::vector<bool>
      is_variable;  // if is_variable[i] = true, then in_tensor[i] is a variable
                    // and can be preloaded as an ifrt array.
  std::vector<tensorflow::Tensor> expected_out_tensors;
};

using VariableInputTest =
    ::testing::TestWithParam<std::tuple<VariableInputTestParam, bool>>;

class IfrtServingExecutableTest : public ::testing::TestWithParam<bool> {
 protected:
  explicit IfrtServingExecutableTest() {
    helper_ = std::make_unique<test_utils::IfrtServingExecutableTestHelper>(
        &selector_);
    ifrt_execution_count_reader_ =
        std::make_unique<tsl::monitoring::testing::CellReader<int64_t>>(
            "/tensorflow/tfrt/ifrt/execution_count");
  }

  absl::StatusOr<std::vector<tensorflow::Tensor>> Execute(
      IfrtServingExecutable* executable,
      absl::Span<const tensorflow::Tensor> inputs,
      absl::Span<const int> variable_arg_indices = {}) {
    if (GetParam()) {
      TF_ASSIGN_OR_RETURN(
          auto future, executable->ExecuteAsync(inputs, variable_arg_indices));
      return future.Await();
    } else {
      return executable->Execute(inputs, variable_arg_indices);
    }
  }

  tsl::test_util::MockServingDeviceSelector selector_;
  std::unique_ptr<test_utils::IfrtServingExecutableTestHelper> helper_;
  std::unique_ptr<tsl::monitoring::testing::CellReader<int64_t>>
      ifrt_execution_count_reader_;
};

INSTANTIATE_TEST_SUITE_P(IfrtServingExecutableTests, IfrtServingExecutableTest,
                         ::testing::Bool());

TEST_P(IfrtServingExecutableTest, Basic) {
  int64_t program_id = 123456;
  SetUpMockDeviceReservation(selector_, program_id, helper_->num_cores());
  auto executable =
      helper_->MakeExecutable(program_id, GetMlirModulePath("executable.mlir"));

  auto x = AsTensor<int32_t>({1, 2, 3}, tensorflow::TensorShape({1, 3}));
  auto y = AsTensor<int32_t>({1, 2, 3}, tensorflow::TensorShape({3, 1}));
  std::vector<tensorflow::Tensor> inputs{x, y};

  // Iterate over all cores first for warmup execution.
  for (int i = 0; i < helper_->num_cores(); i++) {
    TF_ASSERT_OK_AND_ASSIGN(
        auto result, Execute(executable.get(), absl::MakeSpan(inputs), {}));
  }
  TF_ASSERT_OK_AND_ASSIGN(
      auto result, Execute(executable.get(), absl::MakeSpan(inputs), {}));
  const auto expected_out =
      AsTensor<int32_t>({14}, tensorflow::TensorShape({1, 1}));

  EXPECT_THAT(result, ElementsAre(TensorEq(expected_out)));

  EXPECT_EQ(ifrt_execution_count_reader_->Delta("test"),
            helper_->num_cores() + 1);
}

TEST_P(IfrtServingExecutableTest, MultipleShapes) {
  int64_t program_id = 123456;
  SetUpMockDeviceReservation(selector_, program_id, helper_->num_cores());
  auto executable =
      helper_->MakeExecutable(program_id, GetMlirModulePath("executable.mlir"));

  auto x1 = AsTensor<int32_t>({1, 2, 3}, tensorflow::TensorShape({1, 3}));
  auto y1 = AsTensor<int32_t>({1, 2, 3}, tensorflow::TensorShape({3, 1}));
  const auto expected_out1 =
      AsTensor<int32_t>({14}, tensorflow::TensorShape({1, 1}));
  std::vector<tensorflow::Tensor> inputs1{x1, y1};

  auto x2 = AsTensor<int32_t>({1, 2, 3, 4}, tensorflow::TensorShape({1, 4}));
  auto y2 = AsTensor<int32_t>({1, 2, 3, 4}, tensorflow::TensorShape({4, 1}));
  const auto expected_out2 =
      AsTensor<int32_t>({30}, tensorflow::TensorShape({1, 1}));

  std::vector<tensorflow::Tensor> inputs2{x2, y2};

  std::vector<tensorflow::Tensor> outputs1, outputs2;
  // Iterate over all cores first for warmup execution.
  for (int i = 0; i < helper_->num_cores(); i++) {
    TF_ASSERT_OK_AND_ASSIGN(
        auto result, Execute(executable.get(), absl::MakeSpan(inputs1), {}));
  }
  for (int i = 0; i < 3; i++) {
    TF_ASSERT_OK_AND_ASSIGN(
        outputs1, Execute(executable.get(), absl::MakeSpan(inputs1), {}));
    TF_ASSERT_OK_AND_ASSIGN(
        outputs2, Execute(executable.get(), absl::MakeSpan(inputs2), {}));
  }

  ASSERT_EQ(executable->num_executables(), 2);

  EXPECT_THAT(outputs1, ElementsAre(TensorEq(expected_out1)));

  EXPECT_THAT(outputs2, ElementsAre(TensorEq(expected_out2)));

  EXPECT_EQ(ifrt_execution_count_reader_->Delta("test"),
            helper_->num_cores() + 6);
}

TEST_P(IfrtServingExecutableTest, ReturnFailOnUncompiledShapeAfterFrozen) {
  int64_t program_id = 123456;
  SetUpMockDeviceReservation(selector_, program_id, helper_->num_cores());
  auto executable =
      helper_->MakeExecutable(program_id, GetMlirModulePath("executable.mlir"));

  auto x1 = AsTensor<int32_t>({1, 2, 3}, tensorflow::TensorShape({1, 3}));
  auto y1 = AsTensor<int32_t>({1, 2, 3}, tensorflow::TensorShape({3, 1}));
  const auto expected_out1 =
      AsTensor<int32_t>({14}, tensorflow::TensorShape({1, 1}));
  std::vector<tensorflow::Tensor> inputs1{x1, y1};
  std::vector<tensorflow::Tensor> outputs1;
  for (int i = 0; i < helper_->num_cores(); i++) {
    TF_ASSERT_OK_AND_ASSIGN(
        auto result, Execute(executable.get(), absl::MakeSpan(inputs1), {}));
  }
  TF_ASSERT_OK_AND_ASSIGN(
      outputs1, Execute(executable.get(), absl::MakeSpan(inputs1), {}));

  // Freeze the model
  executable->Freeze();

  // After the freeze(), already compiled shape works ok, but uncompiled shape
  // shall return failure.
  outputs1.clear();
  TF_ASSERT_OK_AND_ASSIGN(
      outputs1, Execute(executable.get(), absl::MakeSpan(inputs1), {}));
  EXPECT_THAT(outputs1, ElementsAre(TensorEq(expected_out1)));

  auto x2 = AsTensor<int32_t>({1, 2, 3, 4}, tensorflow::TensorShape({1, 4}));
  auto y2 = AsTensor<int32_t>({1, 2, 3, 4}, tensorflow::TensorShape({4, 1}));
  std::vector<tensorflow::Tensor> inputs2{x2, y2};

  std::vector<tensorflow::Tensor> outputs2;
  auto status = Execute(executable.get(), absl::MakeSpan(inputs2), {});

  EXPECT_THAT(status,
              absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));

  EXPECT_EQ(ifrt_execution_count_reader_->Delta("test"),
            helper_->num_cores() + 3);
}

TEST_P(IfrtServingExecutableTest,
       FrozenErrorMessageContainsRequestedAndCachedShapes) {
  int64_t program_id = 123456;
  SetUpMockDeviceReservation(selector_, program_id, helper_->num_cores());
  auto executable =
      helper_->MakeExecutable(program_id, GetMlirModulePath("executable.mlir"));

  // Warm up with shape {1, 3} x {3, 1}.
  auto x1 = AsTensor<int32_t>({1, 2, 3}, tensorflow::TensorShape({1, 3}));
  auto y1 = AsTensor<int32_t>({1, 2, 3}, tensorflow::TensorShape({3, 1}));
  std::vector<tensorflow::Tensor> inputs1{x1, y1};
  for (int i = 0; i < helper_->num_cores(); i++) {
    TF_ASSERT_OK_AND_ASSIGN(
        auto result, Execute(executable.get(), absl::MakeSpan(inputs1), {}));
  }

  // Freeze the model.
  executable->Freeze();

  // Try to execute with a new, uncompiled shape {1, 4} x {4, 1}.
  auto x2 = AsTensor<int32_t>({1, 2, 3, 4}, tensorflow::TensorShape({1, 4}));
  auto y2 = AsTensor<int32_t>({1, 2, 3, 4}, tensorflow::TensorShape({4, 1}));
  std::vector<tensorflow::Tensor> inputs2{x2, y2};

  auto status = Execute(executable.get(), absl::MakeSpan(inputs2), {});

  ASSERT_THAT(status,
              absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));

  // Verify the error message contains the requested (offending) input shapes.
  std::string error_message(status.status().message());
  EXPECT_THAT(error_message, HasSubstr("Requested input shapes:"));
  EXPECT_THAT(error_message, HasSubstr("[1,4]"));
  EXPECT_THAT(error_message, HasSubstr("[4,1]"));

  // Verify the error message contains the count of cached shape sets.
  EXPECT_THAT(error_message,
              HasSubstr("Number of already compiled shape sets: 1"));

  // Verify the error message contains the already compiled shapes.
  EXPECT_THAT(error_message, HasSubstr("Already compiled:"));
  EXPECT_THAT(error_message, HasSubstr("[1,3]"));
  EXPECT_THAT(error_message, HasSubstr("[3,1]"));

  // A frozen executable with compilation enabled is not a
  // "compilation-disabled" cache miss.
  EXPECT_THAT(error_message,
              Not(HasSubstr(kXlaCompilationDisabledErrorMarker)));

  EXPECT_EQ(ifrt_execution_count_reader_->Delta("test"),
            helper_->num_cores() + 1);
}

TEST_P(IfrtServingExecutableTest,
       CompilationDisabledErrorContainsMarkerAndIsNotCached) {
  int64_t program_id = 123456;
  SetUpMockDeviceReservation(selector_, program_id, helper_->num_cores());
  auto executable =
      helper_->MakeExecutable(program_id, GetMlirModulePath("executable.mlir"));

  // Warm up with shape {1, 3} x {3, 1}.
  auto x1 = AsTensor<int32_t>({1, 2, 3}, tensorflow::TensorShape({1, 3}));
  auto y1 = AsTensor<int32_t>({1, 2, 3}, tensorflow::TensorShape({3, 1}));
  const auto expected_out1 =
      AsTensor<int32_t>({14}, tensorflow::TensorShape({1, 1}));
  std::vector<tensorflow::Tensor> inputs1{x1, y1};
  for (int i = 0; i < helper_->num_cores(); i++) {
    TF_ASSERT_OK_AND_ASSIGN(
        auto result, Execute(executable.get(), absl::MakeSpan(inputs1), {}));
  }

  // Simulate `ScopedTpuCompileDisabler` being active.
  helper_->SetXlaCompilationDisabled(true);

  // Already compiled shapes still work.
  TF_ASSERT_OK_AND_ASSIGN(
      auto outputs1, Execute(executable.get(), absl::MakeSpan(inputs1), {}));
  EXPECT_THAT(outputs1, ElementsAre(TensorEq(expected_out1)));

  // A new, uncompiled shape {1, 4} x {4, 1} fails with the marker that model
  // servers use to identify compilation-disabled cache misses.
  auto x2 = AsTensor<int32_t>({1, 2, 3, 4}, tensorflow::TensorShape({1, 4}));
  auto y2 = AsTensor<int32_t>({1, 2, 3, 4}, tensorflow::TensorShape({4, 1}));
  const auto expected_out2 =
      AsTensor<int32_t>({30}, tensorflow::TensorShape({1, 1}));
  std::vector<tensorflow::Tensor> inputs2{x2, y2};
  EXPECT_THAT(Execute(executable.get(), absl::MakeSpan(inputs2), {}),
              absl_testing::StatusIs(
                  absl::StatusCode::kFailedPrecondition,
                  AllOf(HasSubstr(kXlaCompilationDisabledErrorMarker),
                        HasSubstr("already frozen: 0"),
                        HasSubstr("XLA compilation disabled by "
                                  "ScopedTpuCompileDisabler: 1"))));
  EXPECT_EQ(executable->num_executables(), 1);

  // Re-enabling compilation (e.g. the dry-run retry in the model server) can
  // still compile the new shape, i.e. the failure above was not cached.
  helper_->SetXlaCompilationDisabled(false);
  TF_ASSERT_OK_AND_ASSIGN(
      auto outputs2, Execute(executable.get(), absl::MakeSpan(inputs2), {}));
  EXPECT_THAT(outputs2, ElementsAre(TensorEq(expected_out2)));
  EXPECT_EQ(executable->num_executables(), 2);

  EXPECT_EQ(ifrt_execution_count_reader_->Delta("test"),
            helper_->num_cores() + 3);
}

TEST_P(IfrtServingExecutableTest, Spmd) {
  int64_t program_id = 111111;
  EXPECT_CALL(selector_, ReserveDevice(absl::StrCat(program_id))).Times(0);
  auto executable = helper_->MakeExecutable(
      program_id, GetMlirModulePath("spmd_executable.mlir"));

  auto x = AsTensor<int32_t>({1, 2, 3, 4, 5, 6, 7, 8},
                             tensorflow::TensorShape({4, 2}));
  auto y = AsTensor<int32_t>({11, 12, 13, 14, 15, 16, 17, 18},
                             tensorflow::TensorShape({4, 2}));

  auto z = AsTensor<int32_t>({21, 22, 23, 24, 25, 26, 27, 28},
                             tensorflow::TensorShape({4, 2}));

  const auto expected_out = AsTensor<int32_t>({33, 36, 39, 42, 45, 48, 51, 54},
                                              tensorflow::TensorShape({4, 2}));

  std::vector<tensorflow::Tensor> inputs{x, y, z};
  TF_ASSERT_OK_AND_ASSIGN(
      auto result, Execute(executable.get(), absl::MakeSpan(inputs), {}));

  EXPECT_THAT(result, ElementsAre(TensorEq(expected_out)));

  EXPECT_EQ(ifrt_execution_count_reader_->Delta("test"), 1);
}

TEST_P(IfrtServingExecutableTest, SpmdTwoReturns) {
  int64_t program_id = 111111;
  EXPECT_CALL(selector_, ReserveDevice(absl::StrCat(program_id))).Times(0);
  auto executable = helper_->MakeExecutable(
      program_id, GetMlirModulePath("spmd_executable_two_returns.mlir"));

  auto x = AsTensor<int32_t>({1, 2, 3, 4, 5, 6, 7, 8},
                             tensorflow::TensorShape({4, 2}));
  auto y = AsTensor<int32_t>({11, 12, 13, 14, 15, 16, 17, 18},
                             tensorflow::TensorShape({4, 2}));

  auto z = AsTensor<int32_t>({21, 22, 23, 24, 25, 26, 27, 28},
                             tensorflow::TensorShape({4, 2}));

  const auto expected_out0 = AsTensor<int32_t>({33, 36, 39, 42, 45, 48, 51, 54},
                                               tensorflow::TensorShape({4, 2}));
  const auto expected_out1 = AsTensor<int32_t>({20, 20, 20, 20, 20, 20, 20, 20},
                                               tensorflow::TensorShape({4, 2}));

  std::vector<tensorflow::Tensor> inputs{x, y, z};

  TF_ASSERT_OK_AND_ASSIGN(
      auto result, Execute(executable.get(), absl::MakeSpan(inputs), {}));

  EXPECT_THAT(result,
              ElementsAre(TensorEq(expected_out0), TensorEq(expected_out1)));

  EXPECT_EQ(ifrt_execution_count_reader_->Delta("test"), 1);
}

TEST_P(IfrtServingExecutableTest, SpmdXlaCallModuleShardy) {
  int64_t program_id = 111111;
  EXPECT_CALL(selector_, ReserveDevice(absl::StrCat(program_id))).Times(0);
  auto executable = helper_->MakeExecutable(
      program_id,
      GetMlirModulePath("spmd_executable_xla_call_module_shardy.mlir"));

  auto x = AsTensor<int32_t>({11, 12, 13, 14, 15, 16, 17, 18},
                             tensorflow::TensorShape({4, 2}));
  auto y = AsTensor<int32_t>({8, 7, 6, 5, 4, 3, 2, 1},
                             tensorflow::TensorShape({4, 2}));

  const auto expected_out0 = AsTensor<int32_t>({3, 5, 7, 9, 11, 13, 15, 17},
                                               tensorflow::TensorShape({4, 2}));
  const auto expected_out1 = AsTensor<int32_t>({19, 19, 19, 19, 19, 19, 19, 19},
                                               tensorflow::TensorShape({4, 2}));

  std::vector<tensorflow::Tensor> inputs{x, y};

  TF_ASSERT_OK_AND_ASSIGN(
      auto result, Execute(executable.get(), absl::MakeSpan(inputs), {}));

  EXPECT_THAT(result,
              ElementsAre(TensorEq(expected_out0), TensorEq(expected_out1)));

  EXPECT_EQ(ifrt_execution_count_reader_->Delta("test"), 1);
}

TEST_P(IfrtServingExecutableTest, AssignedDeviceIdsPortableExecution) {
  ASSERT_GE(helper_->num_cores(), 1);
  int64_t program_id = 654321;
  const int pinned_device_id =
      helper_->client()->addressable_devices()[0]->Id().value();
  EXPECT_CALL(selector_, ReserveDevice(absl::StrCat(program_id),
                                       ElementsAre(pinned_device_id)))
      .WillOnce([pinned_device_id](::testing::Unused, absl::Span<const int>) {
        return tsl::DeviceReservation(pinned_device_id, /*selector=*/nullptr);
      });

  ASSERT_OK_AND_ASSIGN(
      auto executable,
      helper_->MakeExecutable(program_id, GetMlirModulePath("executable.mlir"),
                              {pinned_device_id}));

  auto x = AsTensor<int32_t>({1, 2, 3}, tensorflow::TensorShape({1, 3}));
  auto y = AsTensor<int32_t>({1, 2, 3}, tensorflow::TensorShape({3, 1}));
  std::vector<tensorflow::Tensor> inputs{x, y};

  // Warmup only runs on the single assigned device ID, then the second call
  // delegates to `selector_.ReserveDevice`.
  TF_ASSERT_OK_AND_ASSIGN(
      auto warmup_result,
      Execute(executable.get(), absl::MakeSpan(inputs), {}));
  TF_ASSERT_OK_AND_ASSIGN(
      auto result, Execute(executable.get(), absl::MakeSpan(inputs), {}));
  const auto expected_out =
      AsTensor<int32_t>({14}, tensorflow::TensorShape({1, 1}));
  EXPECT_THAT(warmup_result, ElementsAre(TensorEq(expected_out)));
  EXPECT_THAT(result, ElementsAre(TensorEq(expected_out)));
}

TEST_F(IfrtServingExecutableTest, AssignedDeviceIdsSpmdCountMismatchFails) {
  ASSERT_GE(helper_->num_cores(), 1);
  int64_t program_id = 654323;
  const int dev0 = helper_->client()->addressable_devices()[0]->Id().value();
  // `spmd_executable.mlir` has num_replicas=1, num_cores_per_replica=2;
  // passing a single assigned device ID must fail validation.
  EXPECT_THAT(
      helper_->MakeExecutable(
          program_id, GetMlirModulePath("spmd_executable.mlir"), {dev0}),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             HasSubstr("expected 2")));
}

TEST_F(IfrtServingExecutableTest, EncodeLayout) {
  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  mlir::RegisterAllTensorFlowDialects(registry);
  mlir::MLIRContext context(registry);
  context.loadAllAvailableDialects();

  const char* const kMlirModuleStr = R"(
    module {
      func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>) -> tensor<2x2xf32> {
        %0 = "tf.Add"(%arg0, %arg1) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
        return %0 : tensor<2x2xf32>
      }
    }
  )";

  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(kMlirModuleStr, &context);
  ASSERT_TRUE(module);

  // Create shapes with layout
  xla::Shape shape0 = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::PrimitiveType::F32, {2, 2}, {1, 0});
  xla::Shape shape1 = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::PrimitiveType::F32, {2, 2}, {0, 1});  // Different layout
  std::vector<xla::Shape> input_shapes = {shape0, shape1};

  TF_ASSERT_OK(EncodeLayout(absl::MakeSpan(input_shapes), *module));

  auto func = module->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_TRUE(func);

  auto attr0 = func.getArgAttr(0, "mhlo.layout_mode");
  ASSERT_TRUE(attr0);
  EXPECT_EQ(mlir::cast<mlir::StringAttr>(attr0).getValue(), "{1,0}");

  auto attr1 = func.getArgAttr(1, "mhlo.layout_mode");
  ASSERT_TRUE(attr1);
  EXPECT_EQ(mlir::cast<mlir::StringAttr>(attr1).getValue(), "{0,1}");
}

TEST_P(IfrtServingExecutableTest, NoReturn) {
  int64_t program_id = 111111;
  SetUpMockDeviceReservation(selector_, program_id, helper_->num_cores());
  auto executable = helper_->MakeExecutable(
      program_id, GetMlirModulePath("executable_no_return.mlir"));

  auto x = AsTensor<int32_t>({1, 2, 3}, tensorflow::TensorShape({1, 3}));
  auto y = AsTensor<int32_t>({1, 2, 3}, tensorflow::TensorShape({3, 1}));
  std::vector<tensorflow::Tensor> inputs{x, y};
  // Iterate over all cores first for warmup execution.
  for (int i = 0; i < helper_->num_cores(); i++) {
    TF_ASSERT_OK_AND_ASSIGN(
        auto result, Execute(executable.get(), absl::MakeSpan(inputs), {}));
  }

  TF_ASSERT_OK_AND_ASSIGN(
      auto result, Execute(executable.get(), absl::MakeSpan(inputs), {}));

  ASSERT_EQ(result.size(), 0);

  EXPECT_EQ(ifrt_execution_count_reader_->Delta("test"),
            helper_->num_cores() + 1);
}

TEST_P(IfrtServingExecutableTest, CompilationFailureFulfillsPromise) {
  int64_t program_id = 999999;
  SetUpMockDeviceReservation(selector_, program_id, helper_->num_cores());
  auto executable =
      helper_->MakeExecutable(program_id, GetMlirModulePath("executable.mlir"));

  EXPECT_EQ(executable->num_executables(), 0);

  // Pass FLOAT tensors to an MLIR module expecting INT32 (executable.mlir has
  // %arg0: tensor<*xi32>, %arg1: tensor<*xi32>), causing compilation
  // (UpdateCompileMetadata inside LookUpOrCreateExecutable) to fail cleanly.
  auto x = AsTensor<float>({1.0f, 2.0f, 3.0f}, tensorflow::TensorShape({1, 3}));
  auto y = AsTensor<float>({1.0f, 2.0f, 3.0f}, tensorflow::TensorShape({3, 1}));
  std::vector<tensorflow::Tensor> inputs{x, y};

  auto result = Execute(executable.get(), absl::MakeSpan(inputs), {});

  // 1. Verify that the compilation error status is returned cleanly (and NOT
  // "Promise destroyed without being set").
  EXPECT_THAT(result, absl_testing::StatusIs(
                          absl::StatusCode::kInvalidArgument,
                          ::testing::HasSubstr("Dtype mismatched!")));

  // 2. Verify that the failed compilation future remains cached.
  EXPECT_EQ(executable->num_executables(), 1);

  // 3. Verify that subsequent execution attempts immediately return the cleanly
  // cached error status (and NOT "Promise destroyed without being set").
  auto second_result = Execute(executable.get(), absl::MakeSpan(inputs), {});
  EXPECT_THAT(second_result, absl_testing::StatusIs(
                                 absl::StatusCode::kInvalidArgument,
                                 ::testing::HasSubstr("Dtype mismatched!")));
  EXPECT_EQ(executable->num_executables(), 1);

  EXPECT_EQ(ifrt_execution_count_reader_->Delta("test"), 2);
}

TEST_P(IfrtServingExecutableTest, StaticShape) {
  absl::SetVLogLevel("tpu_h2d_transfer_executor", 2);
  int64_t program_id = 789012;
  SetUpMockDeviceReservation(selector_, program_id, helper_->num_cores());

  auto mock_h2d_factory =
      std::make_unique<NiceMock<MockH2DTransferExecutorFactory>>();
  helper_->SetH2DTransferExecutorFactory(std::move(mock_h2d_factory));

  auto executable = helper_->MakeExecutable(
      program_id, GetMlirModulePath("executable_static_shape.mlir"));

  // The MLIR module defines a MatMul operation where `%arg0` and `%arg1`
  // use `%arg2` as the static shape argument, as indicated by the
  // `tf._static_shape_arg_idx = 2` attribute.

  // Test case 1: Dynamic shapes are within the static shape bounds.
  // `input_x1` has a dynamic shape of {2, 3}.
  // `input_y1` has a dynamic shape of {2, 3}.
  auto input_x1 =
      AsTensor<int32_t>({1, 2, 3, 4, 5, 6}, tensorflow::TensorShape({2, 3}));
  auto input_y1 =
      AsTensor<int32_t>({1, 2, 3, 4, 5, 6}, tensorflow::TensorShape({2, 3}));
  // `shape_tensor` provides the static shape {4, 3}.
  auto shape_tensor = AsTensor<int64_t>({4, 3}, tensorflow::TensorShape({2}));
  std::vector<tensorflow::Tensor> inputs1{input_x1, input_y1, shape_tensor};

  // Iterate over all cores first for warmup execution. This ensures the
  // executable is compiled and cached.
  for (int i = 0; i < helper_->num_cores(); i++) {
    TF_ASSERT_OK_AND_ASSIGN(
        auto result, Execute(executable.get(), absl::MakeSpan(inputs1), {}));
  }

  TF_ASSERT_OK_AND_ASSIGN(
      auto result1, Execute(executable.get(), absl::MakeSpan(inputs1), {}));

  // The computation is effectively `input_x1` * `input_y1`^T.
  // With dynamic shapes {2, 3} and {2, 3}, this results in a {2, 2} matrix
  // before padding.
  // Calculation:
  // input_x1 (2x3) * input_y1^T (3x2) -> 2x2
  //   1 2 3    *    1 4
  //   4 5 6         2 5
  //                 3 6
  // (1*1 + 2*2 + 3*3) = 1 + 4 + 9 = 14
  // (1*4 + 2*5 + 3*6) = 4 + 10 + 18 = 32
  // (4*1 + 5*2 + 6*3) = 4 + 10 + 18 = 32
  // (4*4 + 5*5 + 6*6) = 16 + 25 + 36 = 77
  // The resulting 2x2 matrix is:
  // [[14, 32],
  //  [32, 77]]
  // Since the executable was compiled with a static shape, the output is padded
  // to the static output shape of {4, 4}.
  ASSERT_EQ(result1.size(), 1);
  const auto& out_tensor1 = result1[0];
  EXPECT_EQ(out_tensor1.shape(), tensorflow::TensorShape({4, 4}));
  auto out_matrix1 = out_tensor1.matrix<int32_t>();
  EXPECT_EQ(out_matrix1(0, 0), 14);
  EXPECT_EQ(out_matrix1(0, 1), 32);
  EXPECT_EQ(out_matrix1(1, 0), 32);
  EXPECT_EQ(out_matrix1(1, 1), 77);

  executable->Freeze();

  // Test case 2: Different dynamic shape inputs, but the same static bounds
  // as provided by `shape_tensor`. This should result in a cache hit.
  // `input_x2`: 1x3. `input_y2`: 1x3.
  auto input_x2 = AsTensor<int32_t>({1, 2, 3}, tensorflow::TensorShape({1, 3}));
  auto input_y2 = AsTensor<int32_t>({1, 2, 3}, tensorflow::TensorShape({1, 3}));
  std::vector<tensorflow::Tensor> inputs2{input_x2, input_y2, shape_tensor};

  TF_ASSERT_OK_AND_ASSIGN(
      auto result2, Execute(executable.get(), absl::MakeSpan(inputs2), {}));

  // Calculation: `input_x2` (1x3) * `input_y2`^T (3x1) -> 1x1.
  //   1 2 3  *  1
  //             2
  //             3
  // Result: (1*1 + 2*2 + 3*3) = 14.
  // The output is padded to the static output shape of {4, 4}.
  ASSERT_EQ(result2.size(), 1);
  const auto& out_tensor2 = result2[0];
  EXPECT_EQ(out_tensor2.shape(), tensorflow::TensorShape({4, 4}));
  auto out_matrix2 = out_tensor2.matrix<int32_t>();
  EXPECT_EQ(out_matrix2(0, 0), 14);

  // Verify that only one executable was created, since both test cases use
  // the same `shape_tensor` for static shape.
  EXPECT_EQ(executable->num_executables(), 1);

  EXPECT_EQ(ifrt_execution_count_reader_->Delta("test"),
            helper_->num_cores() + 2);
}

TEST_P(VariableInputTest, InterleaveVariable) {
  const auto& param = std::get<0>(GetParam());
  bool use_async = std::get<1>(GetParam());

  tsl::test_util::MockServingDeviceSelector device_selector;
  test_utils::IfrtServingExecutableTestHelper helper(&device_selector);
  int64_t program_id = 111111;
  SetUpMockDeviceReservation(device_selector, program_id, helper.num_cores());
  auto executable = helper.MakeExecutable(
      program_id, GetMlirModulePath("executable_long_inputs.mlir"));
  IfrtRestoreTensorRegistry* ifrt_restore_tensor_registry =
      helper.ifrt_restore_tensor_registry();

  std::vector<tensorflow::Tensor> inputs;
  std::vector<int> loaded_variable_indices;
  for (int i = 0; i < param.in_tensors.size(); i++) {
    if (param.is_variable[i]) {
      auto [input_tensor_promise, input_tensor_future] =
          tsl::MakePromise<tensorflow::Tensor>();
      IfrtRestoreTensorRegistry::RestoredTensorInfo restore_tensor_info = {
          .dtype_and_shape = tsl::Future<DtypeAndShape>(
              DtypeAndShape{.dtype = param.in_tensors[i].dtype(),
                            .shape = param.in_tensors[i].shape()}),
          .tensor_future = input_tensor_future};
      std::string variable_name = absl::StrCat("variable_", i);
      ASSERT_OK(ifrt_restore_tensor_registry->TryRegister(variable_name,
                                                          restore_tensor_info));
      loaded_variable_indices.push_back(i);
      input_tensor_promise.Set(param.in_tensors[i]);
      // Use string tensor containing the key (name) in place of variable
      // tensor.
      tensorflow::Tensor key_tensor(tensorflow::DT_STRING, {});
      key_tensor.scalar<tsl::tstring>()() = variable_name;
      inputs.push_back(key_tensor);
    } else {
      inputs.push_back(param.in_tensors[i]);
    }
  }

  ASSERT_EQ(inputs.size(), param.is_variable.size());

  auto execute_fn = [&](absl::Span<const tensorflow::Tensor> inputs,
                        absl::Span<const int> variable_arg_indices)
      -> absl::StatusOr<std::vector<tensorflow::Tensor>> {
    if (use_async) {
      TF_ASSIGN_OR_RETURN(
          auto future, executable->ExecuteAsync(inputs, variable_arg_indices));
      return future.Await();
    } else {
      return executable->Execute(inputs, variable_arg_indices);
    }
  };

  // Iterate over all cores first for warmup execution.
  for (int i = 0; i < helper.num_cores(); i++) {
    TF_ASSERT_OK_AND_ASSIGN(
        auto result, execute_fn(absl::MakeSpan(inputs),
                                absl::MakeSpan(loaded_variable_indices)));
  }

  TF_ASSERT_OK_AND_ASSIGN(auto result,
                          execute_fn(absl::MakeSpan(inputs),
                                     absl::MakeSpan(loaded_variable_indices)));

  EXPECT_THAT(result, ElementsAre(TensorEq(param.expected_out_tensors[0]),
                                  TensorEq(param.expected_out_tensors[1]),
                                  TensorEq(param.expected_out_tensors[2])));
}

INSTANTIATE_TEST_SUITE_P(
    VariableInputTests, VariableInputTest,
    ::testing::Combine(
        ::testing::ValuesIn<VariableInputTestParam>(
            {
                // Basic case: all variables or all non-variables.
                {
                    .in_tensors =
                        {
                            AsTensor<int32_t>({2, 2}, TensorShape({1, 2})),
                            AsTensor<int32_t>({3, 3}, TensorShape({2, 1})),
                            AsTensor<int32_t>({4, 4}, TensorShape({1, 2})),
                            AsTensor<int32_t>({5, 5}, TensorShape({2, 1})),
                            AsTensor<int32_t>({10, 10}, TensorShape({1, 2})),
                        },
                    .is_variable = {true, true, true, true, true},
                    .expected_out_tensors =
                        {
                            AsTensor<int32_t>({12}, TensorShape({1, 1})),
                            AsTensor<int32_t>({40}, TensorShape({1, 1})),
                            AsTensor<int32_t>({100}, TensorShape({1, 1})),
                        },
                },
                {
                    .in_tensors =
                        {
                            AsTensor<int32_t>({2, 2}, TensorShape({1, 2})),
                            AsTensor<int32_t>({3, 3}, TensorShape({2, 1})),
                            AsTensor<int32_t>({4, 4}, TensorShape({1, 2})),
                            AsTensor<int32_t>({5, 5}, TensorShape({2, 1})),
                            AsTensor<int32_t>({10, 10}, TensorShape({1, 2})),
                        },
                    .is_variable = {false, false, false, false, false},
                    .expected_out_tensors =
                        {
                            AsTensor<int32_t>({12}, TensorShape({1, 1})),
                            AsTensor<int32_t>({40}, TensorShape({1, 1})),
                            AsTensor<int32_t>({100}, TensorShape({1, 1})),
                        },
                },
                // Variable and non-variables are non-interleaved
                {
                    .in_tensors =
                        {
                            AsTensor<int32_t>({2, 2}, TensorShape({1, 2})),
                            AsTensor<int32_t>({3, 3}, TensorShape({2, 1})),
                            AsTensor<int32_t>({4, 4}, TensorShape({1, 2})),
                            AsTensor<int32_t>({5, 5}, TensorShape({2, 1})),
                            AsTensor<int32_t>({10, 10}, TensorShape({1, 2})),
                        },
                    .is_variable = {false, false, false, true, true},
                    .expected_out_tensors =
                        {
                            AsTensor<int32_t>({12}, TensorShape({1, 1})),
                            AsTensor<int32_t>({40}, TensorShape({1, 1})),
                            AsTensor<int32_t>({100}, TensorShape({1, 1})),
                        },
                },
                {
                    .in_tensors =
                        {
                            AsTensor<int32_t>({2, 2}, TensorShape({1, 2})),
                            AsTensor<int32_t>({3, 3}, TensorShape({2, 1})),
                            AsTensor<int32_t>({4, 4}, TensorShape({1, 2})),
                            AsTensor<int32_t>({5, 5}, TensorShape({2, 1})),
                            AsTensor<int32_t>({10, 10}, TensorShape({1, 2})),
                        },
                    .is_variable = {true, true, false, false, false},
                    .expected_out_tensors =
                        {
                            AsTensor<int32_t>({12}, TensorShape({1, 1})),
                            AsTensor<int32_t>({40}, TensorShape({1, 1})),
                            AsTensor<int32_t>({100}, TensorShape({1, 1})),
                        },
                },
                // Variable and non-variables are interleaved
                {
                    .in_tensors =
                        {
                            AsTensor<int32_t>({2, 2}, TensorShape({1, 2})),
                            AsTensor<int32_t>({3, 3}, TensorShape({2, 1})),
                            AsTensor<int32_t>({4, 4}, TensorShape({1, 2})),
                            AsTensor<int32_t>({5, 5}, TensorShape({2, 1})),
                            AsTensor<int32_t>({10, 10}, TensorShape({1, 2})),
                        },
                    .is_variable = {true, false, false, true, false},
                    .expected_out_tensors =
                        {
                            AsTensor<int32_t>({12}, TensorShape({1, 1})),
                            AsTensor<int32_t>({40}, TensorShape({1, 1})),
                            AsTensor<int32_t>({100}, TensorShape({1, 1})),
                        },
                },
                {
                    .in_tensors =
                        {
                            AsTensor<int32_t>({2, 2}, TensorShape({1, 2})),
                            AsTensor<int32_t>({3, 3}, TensorShape({2, 1})),
                            AsTensor<int32_t>({4, 4}, TensorShape({1, 2})),
                            AsTensor<int32_t>({5, 5}, TensorShape({2, 1})),
                            AsTensor<int32_t>({10, 10}, TensorShape({1, 2})),
                        },
                    .is_variable = {false, true, true, false, true},
                    .expected_out_tensors =
                        {
                            AsTensor<int32_t>({12}, TensorShape({1, 1})),
                            AsTensor<int32_t>({40}, TensorShape({1, 1})),
                            AsTensor<int32_t>({100}, TensorShape({1, 1})),
                        },
                },
            }),
        ::testing::Bool()));

// Registers `value` as a restored variable named `name`, and returns the key
// tensor that a call site passes in place of the variable.
absl::StatusOr<tensorflow::Tensor> RegisterVariable(
    IfrtRestoreTensorRegistry& registry, absl::string_view name,
    const tensorflow::Tensor& value) {
  IfrtRestoreTensorRegistry::RestoredTensorInfo restore_tensor_info = {
      .dtype_and_shape = tsl::Future<DtypeAndShape>(
          DtypeAndShape{.dtype = value.dtype(), .shape = value.shape()}),
      .tensor_future = tsl::Future<tensorflow::Tensor>(value)};
  if (absl::Status status = registry.TryRegister(name, restore_tensor_info);
      !status.ok()) {
    return status;
  }
  tensorflow::Tensor key_tensor(tensorflow::DT_STRING, {});
  key_tensor.scalar<tsl::tstring>()() = std::string(name);
  return key_tensor;
}

// Executables over one shared program (e.g. structurally identical TPU
// clusters of different signatures) compile the program once, but each
// executes with the variables of its own call site.
TEST_P(IfrtServingExecutableTest, SharedProgramKeepsVariablesOfEachExecutable) {
  constexpr int64_t kProgramIdA = 111111;
  constexpr int64_t kProgramIdB = 222222;
  constexpr int64_t kProgramIdC = 333333;
  for (int64_t program_id : {kProgramIdA, kProgramIdB, kProgramIdC}) {
    SetUpMockDeviceReservation(selector_, program_id, helper_->num_cores());
  }
  auto executable_a = helper_->MakeExecutable(
      kProgramIdA, GetMlirModulePath("executable.mlir"));
  auto executable_b =
      helper_->MakeExecutable(kProgramIdB, executable_a->program());

  // Same shapes, different weights.
  IfrtRestoreTensorRegistry& registry =
      *helper_->ifrt_restore_tensor_registry();
  TF_ASSERT_OK_AND_ASSIGN(
      tensorflow::Tensor key_a,
      RegisterVariable(registry, "w_a",
                       AsTensor<int32_t>({1, 2, 3}, TensorShape({3, 1}))));
  TF_ASSERT_OK_AND_ASSIGN(
      tensorflow::Tensor key_b,
      RegisterVariable(registry, "w_b",
                       AsTensor<int32_t>({4, 5, 6}, TensorShape({3, 1}))));
  auto x = AsTensor<int32_t>({1, 2, 3}, TensorShape({1, 3}));
  std::vector<tensorflow::Tensor> inputs_a{x, key_a};
  std::vector<tensorflow::Tensor> inputs_b{x, key_b};
  const std::vector<int> variable_arg_indices = {1};
  // 1*1 + 2*2 + 3*3 = 14 and 1*4 + 2*5 + 3*6 = 32.
  const auto expected_a = AsTensor<int32_t>({14}, TensorShape({1, 1}));
  const auto expected_b = AsTensor<int32_t>({32}, TensorShape({1, 1}));

  // Iterate over all cores, interleaving the two executables.
  for (int i = 0; i < helper_->num_cores() + 1; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(
        auto result_a, Execute(executable_a.get(), absl::MakeSpan(inputs_a),
                               variable_arg_indices));
    EXPECT_THAT(result_a, ElementsAre(TensorEq(expected_a)));
    TF_ASSERT_OK_AND_ASSIGN(
        auto result_b, Execute(executable_b.get(), absl::MakeSpan(inputs_b),
                               variable_arg_indices));
    EXPECT_THAT(result_b, ElementsAre(TensorEq(expected_b)));
  }

  // The program is compiled once for both executables.
  EXPECT_EQ(executable_a->program()->num_compiled(), 1);

  executable_a->Freeze();

  // An executable created after freeze serves the shapes compiled during
  // warmup without compiling.
  auto executable_c =
      helper_->MakeExecutable(kProgramIdC, executable_a->program());
  TF_ASSERT_OK_AND_ASSIGN(auto result_c,
                          Execute(executable_c.get(), absl::MakeSpan(inputs_b),
                                  variable_arg_indices));
  EXPECT_THAT(result_c, ElementsAre(TensorEq(expected_b)));
  EXPECT_EQ(executable_a->program()->num_compiled(), 1);

  // But it cannot compile for new shapes.
  TF_ASSERT_OK_AND_ASSIGN(
      tensorflow::Tensor key_c,
      RegisterVariable(registry, "w_c",
                       AsTensor<int32_t>({1, 2, 3, 4}, TensorShape({4, 1}))));
  auto x2 = AsTensor<int32_t>({1, 2, 3, 4}, TensorShape({1, 4}));
  std::vector<tensorflow::Tensor> inputs_c{x2, key_c};
  EXPECT_THAT(Execute(executable_c.get(), absl::MakeSpan(inputs_c),
                      variable_arg_indices),
              absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_EQ(executable_a->program()->num_compiled(), 1);
}

TEST_P(IfrtServingExecutableTest,
       SharedProgramSelectsCoreAmongAssignedDeviceIdsForEachExecutable) {
  ASSERT_GE(helper_->num_cores(), 1);
  constexpr int64_t kProgramIdA = 444444;
  constexpr int64_t kProgramIdB = 555555;
  // Pin to the last core, so that selecting a core among all cores (which
  // starts warmup from core 0) does not pass by accident.
  const int pinned_device_id =
      helper_->client()->addressable_devices().back()->Id().value();
  // After its warmup run, each executable must ask the selector for a core
  // among the assigned device IDs of the program it shares.
  EXPECT_CALL(selector_, ReserveDevice(absl::StrCat(kProgramIdA),
                                       ElementsAre(pinned_device_id)))
      .WillOnce([pinned_device_id](::testing::Unused, absl::Span<const int>) {
        return tsl::DeviceReservation(pinned_device_id, /*selector=*/nullptr);
      });
  EXPECT_CALL(selector_, ReserveDevice(absl::StrCat(kProgramIdB),
                                       ElementsAre(pinned_device_id)))
      .WillOnce([pinned_device_id](::testing::Unused, absl::Span<const int>) {
        return tsl::DeviceReservation(pinned_device_id, /*selector=*/nullptr);
      });

  ASSERT_OK_AND_ASSIGN(
      auto executable_a,
      helper_->MakeExecutable(kProgramIdA, GetMlirModulePath("executable.mlir"),
                              {pinned_device_id}));
  auto executable_b =
      helper_->MakeExecutable(kProgramIdB, executable_a->program());

  // Same shapes, different weights.
  IfrtRestoreTensorRegistry& registry =
      *helper_->ifrt_restore_tensor_registry();
  TF_ASSERT_OK_AND_ASSIGN(
      tensorflow::Tensor key_a,
      RegisterVariable(registry, "pinned_w_a",
                       AsTensor<int32_t>({1, 2, 3}, TensorShape({3, 1}))));
  TF_ASSERT_OK_AND_ASSIGN(
      tensorflow::Tensor key_b,
      RegisterVariable(registry, "pinned_w_b",
                       AsTensor<int32_t>({4, 5, 6}, TensorShape({3, 1}))));
  auto x = AsTensor<int32_t>({1, 2, 3}, TensorShape({1, 3}));
  std::vector<tensorflow::Tensor> inputs_a{x, key_a};
  std::vector<tensorflow::Tensor> inputs_b{x, key_b};
  const std::vector<int> variable_arg_indices = {1};
  // 1*1 + 2*2 + 3*3 = 14 and 1*4 + 2*5 + 3*6 = 32.
  const auto expected_a = AsTensor<int32_t>({14}, TensorShape({1, 1}));
  const auto expected_b = AsTensor<int32_t>({32}, TensorShape({1, 1}));

  // The first run of each executable warms up on the only assigned device;
  // the second run goes through `selector_`.
  TF_ASSERT_OK_AND_ASSIGN(auto warmup_result_a,
                          Execute(executable_a.get(), absl::MakeSpan(inputs_a),
                                  variable_arg_indices));
  TF_ASSERT_OK_AND_ASSIGN(auto warmup_result_b,
                          Execute(executable_b.get(), absl::MakeSpan(inputs_b),
                                  variable_arg_indices));
  TF_ASSERT_OK_AND_ASSIGN(auto result_a,
                          Execute(executable_a.get(), absl::MakeSpan(inputs_a),
                                  variable_arg_indices));
  TF_ASSERT_OK_AND_ASSIGN(auto result_b,
                          Execute(executable_b.get(), absl::MakeSpan(inputs_b),
                                  variable_arg_indices));

  EXPECT_THAT(warmup_result_a, ElementsAre(TensorEq(expected_a)));
  EXPECT_THAT(warmup_result_b, ElementsAre(TensorEq(expected_b)));
  EXPECT_THAT(result_a, ElementsAre(TensorEq(expected_a)));
  EXPECT_THAT(result_b, ElementsAre(TensorEq(expected_b)));
  // The program is compiled once for both executables.
  EXPECT_EQ(executable_a->program()->num_compiled(), 1);
}

constexpr absl::string_view kAliasedInputModule = R"(
module {
  func.func @main(%arg0: tensor<2x2xf32> {tf.aliasing_output = 0 : i32},
                  %arg1: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %0 = mhlo.add %arg0, %arg1 : tensor<2x2xf32>
    return %0 : tensor<2x2xf32>
  }
})";

absl::StatusOr<xla::ifrt::LoadedExecutableRef> CompileModuleText(
    xla::ifrt::Client& client, absl::string_view module_text) {
  mlir::MLIRContext context;
  TF_ASSIGN_OR_RETURN(mlir::OwningOpRef<mlir::ModuleOp> module,
                      xla::ParseMlirModuleString(module_text, context));
  auto program = std::make_unique<xla::ifrt::HloProgram>(module.get());
  TF_ASSIGN_OR_RETURN(
      auto device_list,
      client.MakeDeviceList({client.addressable_devices().front()}));
  auto options = std::make_unique<xla::ifrt::XlaCompileOptions>(
      xla::CompileOptions(), std::move(device_list));
  return client.GetDefaultCompiler()
      ->CompileAndLoad(std::move(program), std::move(options))
      .Await();
}

TEST(GetInputDonationMaskTest, AliasedInputIsDonatable) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::ifrt::Client> client,
                       xla::ifrt::test_util::GetClient());
  ASSERT_OK_AND_ASSIGN(auto loaded_executable,
                       CompileModuleText(*client, kAliasedInputModule));

  ASSERT_OK_AND_ASSIGN(
      std::vector<bool> mask,
      GetInputDonationMask(*loaded_executable, /*num_inputs=*/2));
  EXPECT_THAT(mask, ::testing::ElementsAre(true, false));
}

TEST(GetInputDonationMaskTest, OutOfRangeDonatedParameterFails) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::ifrt::Client> client,
                       xla::ifrt::test_util::GetClient());
  ASSERT_OK_AND_ASSIGN(auto loaded_executable,
                       CompileModuleText(*client, kAliasedInputModule));

  // Parameter 0 is aliased but num_inputs claims 0 inputs: the numbering
  // mismatch must fail detection rather than produce a wrong mask.
  EXPECT_EQ(GetInputDonationMask(*loaded_executable, /*num_inputs=*/0)
                .status()
                .code(),
            absl::StatusCode::kInternal);
}

class ThreadSafetyCheckingCache : public IfrtPersistentCompilationCache {
 public:
  absl::StatusOr<xla::ifrt::LoadedExecutableRef> LookupLoadedExecutableOrCreate(
      std::unique_ptr<xla::ifrt::HloProgram> hlo_program,
      xla::ifrt::DeviceListRef device_list,
      const xla::CompileOptions& xla_compile_options,
      const std::vector<tsl::RCReference<xla::ifrt::LoadedHostCallback>>&
          loaded_host_callbacks,
      xla::ifrt::Client* client,
      absl::AnyInvocable<absl::StatusOr<xla::ifrt::LoadedExecutableRef>(
          std::unique_ptr<xla::ifrt::Program> program,
          std::unique_ptr<xla::ifrt::CompileOptions> options)>
          value_fn) override {
    seen_hlo_context_thread_safe_ =
        hlo_program->mlir_module()->getContext()->isThreadSafeLockingEnabled();
    return IfrtPersistentCompilationCache::LookupLoadedExecutableOrCreate(
        std::move(hlo_program), std::move(device_list), xla_compile_options,
        loaded_host_callbacks, client, std::move(value_fn));
  }

  bool seen_hlo_context_thread_safe() const {
    return seen_hlo_context_thread_safe_;
  }

 private:
  bool seen_hlo_context_thread_safe_ = false;
};

TEST(IfrtProgramTest, EnablesThreadSafeLockingAndPreloadsDialects) {
  TF_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::ifrt::Client> client,
                          xla::ifrt::test_util::GetClient());
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<tensorflow::DynamicDeviceMgr> device_mgr,
      CreateTfDynamicDeviceMgr());

  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  mlir::RegisterAllTensorFlowDialects(registry);
  // `Threading::DISABLED` starts with uniquer locking off (unlike default
  // `MLIRContext`), making `enableThreadSafeLocking()` observable.
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  ASSERT_FALSE(context.isThreadSafeLockingEnabled());

  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceFile<mlir::ModuleOp>(
          GetMlirModulePath("executable.mlir"), &context);
  ASSERT_TRUE(module);
  ASSERT_LT(context.getLoadedDialects().size(),
            context.getAvailableDialects().size());

  TfToHloCompiler tf_to_hlo_compiler;
  ThreadSafetyCheckingCache cache;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<IfrtProgram> program,
      IfrtProgram::Create("test", "main", std::move(module), client,
                          device_mgr.get(),
                          tensorflow::IdentityShapeRepresentationFn(),
                          /*ifrt_serving_core_selector=*/nullptr,
                          /*compilation_env_or_overrides=*/nullptr,
                          &tf_to_hlo_compiler, &cache));

  EXPECT_TRUE(context.isThreadSafeLockingEnabled());
  EXPECT_EQ(context.getLoadedDialects().size(),
            context.getAvailableDialects().size());

  std::vector<DtypeAndShape> dtypes_and_shapes = {
      {.dtype = tensorflow::DT_INT32, .shape = tensorflow::TensorShape({1, 3})},
      {.dtype = tensorflow::DT_INT32, .shape = tensorflow::TensorShape({3, 1})},
  };
  using ::absl_testing::IsOkAndHolds;
  using ::testing::NotNull;
  EXPECT_THAT(
      program->GetOrCompile(dtypes_and_shapes, /*variable_arg_indices=*/{}),
      IsOkAndHolds(NotNull()));
  EXPECT_TRUE(cache.seen_hlo_context_thread_safe());
}

// A persistent compilation cache whose first `LookupTf2HloResultOrCreate` call
// fails with the given status. Later calls compile normally.
class FailingOnceCache : public IfrtPersistentCompilationCache {
 public:
  explicit FailingOnceCache(absl::Status status) : status_(std::move(status)) {}

  absl::StatusOr<Tf2HloResult> LookupTf2HloResultOrCreate(
      Tf2HloArg tf2hlo_arg, TfToHloCompiler* tf_to_hlo_compiler) override {
    if (!failed_.exchange(true)) {
      return status_;
    }
    return IfrtPersistentCompilationCache::LookupTf2HloResultOrCreate(
        std::move(tf2hlo_arg), tf_to_hlo_compiler);
  }

 private:
  const absl::Status status_;
  std::atomic<bool> failed_ = false;
};

// Owns an `IfrtProgram` for "executable.mlir" whose first compilation fails
// with the given status, and everything the program borrows.
class ProgramFailingFirstCompilation {
 public:
  explicit ProgramFailingFirstCompilation(absl::Status status)
      : cache_(std::move(status)) {
    mlir::registerAllDialects(registry_);
    mlir::RegisterAllTensorFlowDialects(registry_);
    context_ = std::make_unique<mlir::MLIRContext>(registry_);
  }

  absl::Status Init() {
    TF_ASSIGN_OR_RETURN(client_, xla::ifrt::test_util::GetClient());
    TF_ASSIGN_OR_RETURN(device_mgr_, CreateTfDynamicDeviceMgr());
    mlir::OwningOpRef<mlir::ModuleOp> module =
        mlir::parseSourceFile<mlir::ModuleOp>(
            GetMlirModulePath("executable.mlir"), context_.get());
    if (!module) {
      return absl::InternalError("Failed to parse executable.mlir");
    }
    TF_ASSIGN_OR_RETURN(
        program_,
        IfrtProgram::Create("test", "main", std::move(module), client_,
                            device_mgr_.get(),
                            tensorflow::IdentityShapeRepresentationFn(),
                            /*ifrt_serving_core_selector=*/nullptr,
                            /*compilation_env_or_overrides=*/nullptr,
                            &tf_to_hlo_compiler_, &cache_));
    return absl::OkStatus();
  }

  absl::StatusOr<std::shared_ptr<const IfrtProgram::CompiledExecutable>>
  GetOrCompile() {
    const std::vector<DtypeAndShape> dtypes_and_shapes = {
        {.dtype = tensorflow::DT_INT32,
         .shape = tensorflow::TensorShape({1, 3})},
        {.dtype = tensorflow::DT_INT32,
         .shape = tensorflow::TensorShape({3, 1})},
    };
    return program_->GetOrCompile(dtypes_and_shapes,
                                  /*variable_arg_indices=*/{});
  }

  int num_compiled() const { return program_->num_compiled(); }

 private:
  mlir::DialectRegistry registry_;
  std::unique_ptr<mlir::MLIRContext> context_;
  std::shared_ptr<xla::ifrt::Client> client_;
  std::unique_ptr<tensorflow::DynamicDeviceMgr> device_mgr_;
  TfToHloCompiler tf_to_hlo_compiler_;
  FailingOnceCache cache_;
  std::unique_ptr<IfrtProgram> program_;
};

class IfrtProgramTransientFailureTest
    : public ::testing::TestWithParam<absl::StatusCode> {};

TEST_P(IfrtProgramTransientFailureTest, FailureIsNotCached) {
  using ::absl_testing::IsOkAndHolds;
  using ::absl_testing::StatusIs;
  using ::testing::NotNull;
  ProgramFailingFirstCompilation program(
      absl::Status(GetParam(), "transient failure"));
  TF_ASSERT_OK(program.Init());

  EXPECT_THAT(program.GetOrCompile(), StatusIs(GetParam()));
  EXPECT_EQ(program.num_compiled(), 0);

  // A later call compiles again instead of getting the earlier failure.
  EXPECT_THAT(program.GetOrCompile(), IsOkAndHolds(NotNull()));
  EXPECT_EQ(program.num_compiled(), 1);
}

INSTANTIATE_TEST_SUITE_P(TransientCodes, IfrtProgramTransientFailureTest,
                         ::testing::Values(absl::StatusCode::kCancelled,
                                           absl::StatusCode::kDeadlineExceeded,
                                           absl::StatusCode::kUnavailable));

TEST(IfrtProgramTest, NonTransientCompilationFailureIsCached) {
  using ::absl_testing::StatusIs;
  ProgramFailingFirstCompilation program(
      absl::InternalError("permanent failure"));
  TF_ASSERT_OK(program.Init());

  EXPECT_THAT(program.GetOrCompile(), StatusIs(absl::StatusCode::kInternal));
  EXPECT_EQ(program.num_compiled(), 1);

  // A later call gets the cached failure without compiling again.
  EXPECT_THAT(program.GetOrCompile(),
              StatusIs(absl::StatusCode::kInternal,
                       ::testing::HasSubstr("permanent failure")));
  EXPECT_EQ(program.num_compiled(), 1);
}

TEST_P(IfrtServingExecutableTest, ConcurrentCompilationAcrossDistinctShapes) {
  constexpr int kNumShapes = 8;
  constexpr int64_t kProgramId = 234567;
  std::atomic<int> next_device = 0;
  const int num_cores = std::max(1, helper_->num_cores());
  EXPECT_CALL(selector_, ReserveDevice(absl::StrCat(kProgramId)))
      .WillRepeatedly([&next_device, num_cores](::testing::Unused) {
        return tsl::DeviceReservation(
            next_device.fetch_add(1, std::memory_order_relaxed) % num_cores,
            /*selector=*/nullptr);
      });

  std::unique_ptr<IfrtServingExecutable> executable =
      helper_->MakeExecutable(kProgramId, GetMlirModulePath("executable.mlir"));

  absl::BlockingCounter ready(kNumShapes);
  absl::Notification go;
  std::vector<absl::StatusOr<std::vector<tensorflow::Tensor>>> results(
      kNumShapes);
  {
    tsl::thread::ThreadPool pool(tsl::Env::Default(), tsl::ThreadOptions(),
                                 "ConcurrentCompile", kNumShapes);
    for (int t = 0; t < kNumShapes; ++t) {
      pool.Schedule([&, t]() {
        std::vector<int32_t> values(t + 1, 1);
        std::vector<tensorflow::Tensor> inputs{
            AsTensor<int32_t>(values, tensorflow::TensorShape({1, t + 1})),
            AsTensor<int32_t>(values, tensorflow::TensorShape({t + 1, 1})),
        };
        ready.DecrementCount();
        go.WaitForNotification();
        results[t] = Execute(executable.get(), absl::MakeSpan(inputs), {});
      });
    }
    ready.Wait();
    go.Notify();
  }

  for (int t = 0; t < kNumShapes; ++t) {
    ASSERT_OK_AND_ASSIGN(std::vector<tensorflow::Tensor> outputs,
                         std::move(results[t]));
    EXPECT_THAT(outputs, ElementsAre(TensorEq(AsTensor<int32_t>(
                             {t + 1}, tensorflow::TensorShape({1, 1})))));
  }
  EXPECT_EQ(executable->num_executables(), kNumShapes);
}

}  // namespace
}  // namespace ifrt_serving
}  // namespace tensorflow
