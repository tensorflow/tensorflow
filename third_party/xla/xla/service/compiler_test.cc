/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/service/compiler.h"

#include "xla/tests/xla_test_backend_predicates.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "google/protobuf/text_format.h"
#include "xla/autotune_results.pb.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/gpu/gpu_init.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.pb.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/target_gpu_compute_capability.h"

namespace xla {
namespace {

TEST(TargetConfigTest, ExecutorConstructorFillsAllFields) {
  if (test::DeviceIs(test::kCpu)) {
    GTEST_SKIP();
  }
  ASSERT_OK(stream_executor::ValidateGPUMachineManager());
  ASSERT_OK_AND_ASSIGN(
      stream_executor::StreamExecutor * executor,
      stream_executor::GPUMachineManager()->ExecutorForDevice(0));
  Compiler::GpuTargetConfig config(executor);
  stream_executor::GpuTargetConfigProto target = config.ToProto();

  // We don't attempt to validate values because doing so would require talking
  // to the driver directly.
  EXPECT_NE(target.gpu_device_info().dnn_version(), "") << target.DebugString();
  EXPECT_GT(target.runtime_version().major(), 0) << target.DebugString();
  EXPECT_GT(target.gpu_device_info().threads_per_block_limit(), 0)
      << target.DebugString();
  EXPECT_NE(target.device_description_str(), "") << target.DebugString();
  EXPECT_NE(target.platform_name(), "") << target.DebugString();
  EXPECT_EQ(target.autotune_results().version(), 0);
  EXPECT_TRUE(target.has_target_compute_capability()) << target.DebugString();
  EXPECT_EQ(config.target_compute_capability,
            stream_executor::TargetGpuComputeCapability::DefaultForDevice(
                config.device_description.gpu_compute_capability()));
  EXPECT_NE(config.target_compute_capability,
            stream_executor::TargetGpuComputeCapability());

  EXPECT_EQ(6,
            stream_executor::GpuTargetConfigProto::descriptor()->field_count())
      << "Make sure all the fields in GpuTargetConfigProto are set and "
         "validated!";
}

TEST(TargetConfigTest, ProtoConstructorFillsAllFields) {
  stream_executor::GpuTargetConfigProto config_proto;
  config_proto.set_platform_name("platform");
  config_proto.mutable_gpu_device_info()->set_dnn_version("2.0.0");
  config_proto.mutable_runtime_version()->set_major(12);
  config_proto.mutable_gpu_device_info()->set_threads_per_block_limit(5);
  config_proto.set_device_description_str("foo");
  config_proto.mutable_gpu_device_info()
      ->mutable_rocm_compute_capability()
      ->set_gcn_arch_name("gfx90a");
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(
      R"pb(rocm_compute_capability { gcn_arch_name: "gfx90a" })pb",
      config_proto.mutable_target_compute_capability()));

  ASSERT_OK_AND_ASSIGN(auto config,
                       Compiler::GpuTargetConfig::FromProto(config_proto));
  stream_executor::GpuTargetConfigProto target = config.ToProto();

  EXPECT_EQ(target.gpu_device_info().dnn_version(),
            config_proto.gpu_device_info().dnn_version())
      << target.DebugString();
  EXPECT_EQ(target.runtime_version().major(),
            config_proto.runtime_version().major())
      << target.DebugString();
  EXPECT_EQ(target.gpu_device_info().threads_per_block_limit(), 5)
      << target.DebugString();
  EXPECT_EQ(target.device_description_str(), "foo") << target.DebugString();
  EXPECT_EQ(target.platform_name(), "platform") << target.DebugString();
  EXPECT_EQ(target.autotune_results().version(), 0);
  EXPECT_TRUE(target.target_compute_capability().has_rocm_compute_capability())
      << target.DebugString();

  EXPECT_EQ(6,
            stream_executor::GpuTargetConfigProto::descriptor()->field_count())
      << "Make sure all the fields in GpuTargetConfigProto are set and "
         "validated!";
}

}  // namespace
}  // namespace xla
