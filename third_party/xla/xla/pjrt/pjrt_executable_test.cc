/* Copyright 2022 The OpenXLA Authors.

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
#include "xla/pjrt/pjrt_executable.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/client/executable_build_options.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/proto/compile_options.pb.h"
#include "xla/pjrt/proto/executable_metadata.pb.h"
#include "xla/pjrt/proto/execute_options.pb.h"
#include "xla/service/device_assignment.h"
#include "xla/shape_util.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

TEST(CompileOptionsTest, Serialization) {
  CompileOptions src;
  src.compile_portable_executable = true;
  src.parameter_is_tupled_arguments = true;
  src.profile_version = 1;
  src.individually_defined_output_indices = {4, 0};
  src.argument_layouts = {ShapeUtil::MakeShape(S32, {1})};
  src.matrix_unit_operand_precision = PrecisionConfig::HIGHEST;
  src.allow_in_place_mlir_modification = true;
  ExecutableBuildOptions build_option;
  build_option.set_device_assignment(DeviceAssignment(1, 1));
  src.executable_build_options = build_option;

  TF_ASSERT_OK_AND_ASSIGN(CompileOptionsProto proto, src.ToProto());
  TF_ASSERT_OK_AND_ASSIGN(CompileOptions output,
                          CompileOptions::FromProto(proto));
  ASSERT_OK_AND_ASSIGN(CompileOptionsProto output_proto, output.ToProto());

  EXPECT_THAT(proto.individually_defined_output_indices(),
              ::testing::ElementsAre(0, 4));
  EXPECT_EQ(proto.SerializeAsString(), output_proto.SerializeAsString());
  EXPECT_EQ(src.individually_defined_output_indices,
            output.individually_defined_output_indices);
}

TEST(CompileOptionsTest, MemoryBusWidthPresenceSurvivesSerialization) {
  for (std::optional<int64_t> width :
       {std::optional<int64_t>(), std::optional<int64_t>(0),
        std::optional<int64_t>(5120)}) {
    SCOPED_TRACE(width.has_value() ? std::to_string(*width) : "absent");
    ASSERT_OK_AND_ASSIGN(CompileOptionsProto proto, CompileOptions().ToProto());
    auto* device = proto.mutable_target_config()->mutable_gpu_device_info();
    device->mutable_cuda_compute_capability()->set_major(9);
    device->set_dnn_version("9.0.0");
    if (width.has_value()) {
      device->set_memory_bus_width(*width);
    }

    // An absent field represents metadata written before width was recorded.
    CompileOptionsProto parsed;
    ASSERT_TRUE(parsed.ParseFromString(proto.SerializeAsString()));
    ASSERT_OK_AND_ASSIGN(CompileOptions options,
                         CompileOptions::FromProto(parsed));
    ASSERT_TRUE(options.gpu_target_config.has_value());
    EXPECT_EQ(options.gpu_target_config->device_description.memory_bus_width(),
              width);
    ASSERT_OK_AND_ASSIGN(CompileOptionsProto output, options.ToProto());
    ASSERT_TRUE(output.has_target_config());
    const auto& output_device = output.target_config().gpu_device_info();
    EXPECT_EQ(output_device.has_memory_bus_width(), width.has_value());
    if (width.has_value()) {
      EXPECT_EQ(output_device.memory_bus_width(), *width);
    }
  }
}

TEST(CompileOptionsTest, DeserializeSerializedMultiSliceConfig) {
  CompileOptionsProto proto;
  std::string serialized_config = "multi_size_config";
  *proto.mutable_serialized_multi_slice_config() = serialized_config;

  TF_ASSERT_OK_AND_ASSIGN(CompileOptions option,
                          CompileOptions::FromProto(proto));

  EXPECT_EQ(option.multi_slice_config, nullptr);
  EXPECT_EQ(option.serialized_multi_slice_config, serialized_config);
}

TEST(CompileOptionsTest, Defaults) {
  CompileOptions src;
  EXPECT_EQ(src.compile_portable_executable, false);
  EXPECT_EQ(src.parameter_is_tupled_arguments, false);
  EXPECT_EQ(src.allow_in_place_mlir_modification, false);
  EXPECT_EQ(src.matrix_unit_operand_precision, PrecisionConfig::DEFAULT);
  EXPECT_EQ(src.multi_slice_config, nullptr);
  EXPECT_EQ(src.get_multi_slice_config(), nullptr);
}

class FakeMultiSliceConfig : public MultiSliceConfig {
 public:
  FakeMultiSliceConfig(std::string serialized, bool* destroyed)
      : serialized_(std::move(serialized)), destroyed_(destroyed) {}

  ~FakeMultiSliceConfig() override {
    if (destroyed_ != nullptr) {
      *destroyed_ = true;
    }
  }

  int32_t NumSlices() const override { return 2; }
  int32_t SliceId() const override { return 0; }
  absl::flat_hash_map<int32_t, int32_t> NumDevicesPerSlice() const override {
    return {{0, 4}, {1, 4}};
  }
  std::string Serialize() const override { return serialized_; }

 private:
  std::string serialized_;
  bool* destroyed_;
};

TEST(CompileOptionsTest, MultiSliceConfigRCReferenceOwnershipAndAccessors) {
  bool destroyed = false;
  CompileOptions copy;
  {
    CompileOptions original;
    original.set_multi_slice_config(
        tsl::MakeRef<FakeMultiSliceConfig>("test_topology", &destroyed));
    ASSERT_NE(original.get_multi_slice_config(), nullptr);
    EXPECT_EQ(original.multi_slice_config.get(),
              original.get_multi_slice_config());
    EXPECT_TRUE(original.get_multi_slice_config()->IsUnique());

    copy = original;
    EXPECT_FALSE(original.get_multi_slice_config()->IsUnique());
  }

  EXPECT_FALSE(destroyed);
  ASSERT_NE(copy.get_multi_slice_config(), nullptr);
  EXPECT_EQ(copy.multi_slice_config.get(), copy.get_multi_slice_config());
  EXPECT_TRUE(copy.get_multi_slice_config()->IsUnique());
  EXPECT_EQ(copy.get_multi_slice_config()->NumSlices(), 2);
  EXPECT_EQ(copy.get_multi_slice_config()->Serialize(), "test_topology");

  MultiSliceConfigRef extra_ref = tsl::FormRef(copy.get_multi_slice_config());
  EXPECT_FALSE(copy.get_multi_slice_config()->IsUnique());

  ASSERT_OK_AND_ASSIGN(CompileOptionsProto proto, copy.ToProto());
  EXPECT_EQ(proto.serialized_multi_slice_config(), "test_topology");

  copy.set_multi_slice_config({});
  EXPECT_EQ(copy.get_multi_slice_config(), nullptr);
  EXPECT_EQ(copy.multi_slice_config, nullptr);
  EXPECT_FALSE(destroyed);

  extra_ref.reset();
  EXPECT_TRUE(destroyed);
}

TEST(MultiSliceConfigInterfaceTest, CApiRefCountingAndDownCast) {
  bool destroyed = false;
  auto config = tsl::MakeRef<FakeMultiSliceConfig>("test_topology", &destroyed);
  const PJRT_MultiSlice_Config* c_config = config.release()->ToCApiPtr();
  const MultiSliceConfigInterface* iface =
      MultiSliceConfigInterface::FromC(c_config);
  EXPECT_EQ(iface->ToCApiPtr(), c_config);
  EXPECT_NE(iface->down_cast<FakeMultiSliceConfig>(), nullptr);
  EXPECT_NE(iface->down_cast<MultiSliceConfig>(), nullptr);
  EXPECT_EQ(iface->NumSlices(), 2);
  EXPECT_EQ(iface->SliceId(), 0);
  EXPECT_EQ(iface->NumDevicesPerSlice().size(), 2);
  EXPECT_EQ(iface->Serialize(), "test_topology");
  EXPECT_THAT(iface->GetSliceLocalDeviceId(0),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented));

  EXPECT_TRUE(iface->IsUnique());
  iface->AddRef();
  EXPECT_FALSE(iface->IsUnique());
  iface->DropRef();
  EXPECT_TRUE(iface->IsUnique());
  EXPECT_FALSE(destroyed);
  iface->DropRef();
  EXPECT_TRUE(destroyed);
}

TEST(MultiSliceConfigInterfaceTest, ForeignVtableDownCastReturnsNull) {
  static const PJRT_MultiSlice_Config_FunctionTable kForeignVtable = {
      /*struct_size=*/PJRT_STRUCT_SIZE(PJRT_MultiSlice_Config_FunctionTable,
                                       dec_ref),
      /*extension_start=*/nullptr,
      /*instance_struct_size=*/PJRT_MultiSlice_Config_STRUCT_SIZE,
      /*inc_ref=*/+[](const PJRT_MultiSlice_Config*) {},
      /*dec_ref=*/+[](const PJRT_MultiSlice_Config*) {},
  };
  PJRT_MultiSlice_Config foreign{&kForeignVtable};
  const MultiSliceConfigInterface* iface =
      MultiSliceConfigInterface::FromC(&foreign);
  EXPECT_EQ(iface->down_cast<MultiSliceConfig>(), nullptr);
  EXPECT_FALSE(iface->IsUnique());
  EXPECT_THAT(iface->GetSliceLocalDeviceId(0),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(ExecuteOptionsTest, Serialization) {
  ExecuteOptions src;
  src.launch_id = 1234;
  src.strict_shape_checking = true;
  src.execution_mode = ExecuteOptions::ExecutionMode::kAsynchronous;
  src.non_donatable_input_indices = {2, 3};
  src.call_location = "foo:1";
  src.seed = 1234;

  TF_ASSERT_OK_AND_ASSIGN(ExecuteOptionsProto proto, src.ToProto());
  TF_ASSERT_OK_AND_ASSIGN(ExecuteOptions output,
                          ExecuteOptions::FromProto(proto));
  TF_ASSERT_OK_AND_ASSIGN(ExecuteOptionsProto output_proto, src.ToProto());

  EXPECT_EQ(proto.SerializeAsString(), output_proto.SerializeAsString());
}

TEST(ExecuteOptionsTest, SendRecvNotSupported) {
  ExecuteOptions options;
  std::vector<std::vector<SendCallback>> send_callbacks(1);
  options.send_callbacks = send_callbacks;
  std::vector<std::vector<RecvCallback>> recv_callbacks(1);
  options.recv_callbacks = recv_callbacks;

  EXPECT_THAT(
      options.ToProto(),
      absl_testing::StatusIs(
          absl::StatusCode::kUnimplemented,
          "ExecuteOptions with send/recv calbacks is not serializable"));
}

TEST(ExecuteOptionsTest, ApplyOptionsCanParseStringsAndEnums) {
  CompileOptions src;
  src.env_option_overrides = {
      {"xla_gpu_use_runtime_fusion", std::string("True")},
      {"xla_gpu_graph_min_graph_size", std::string("2")},
      {"xla_gpu_auto_spmd_partitioning_memory_budget_ratio", 0.9},
      {"xla_gpu_pgle_profile_file_or_directory_path", std::string("abc")},
      // Repeated fields.
      {"xla_gpu_disable_async_collectives", std::string("2,REDUCESCATTER")},
      {"xla_disable_hlo_passes",
       std::string("rematerialization,something else")},
      // Repeated fields provided twice. The last one wins.
      {"xla_enable_hlo_passes_only", std::string("one, two, three")},
      {"xla_enable_hlo_passes_only", std::string(",,second, , third,")},
      {"xla_gpu_enable_command_buffer", std::string("CUSTOM_CALL,COLLECTIVES")},
      {"xla_gpu_enable_command_buffer",
       static_cast<int64_t>(DebugOptions::CUSTOM_CALL)}};
  TF_EXPECT_OK(src.ApplyAllOptionOverrides());
  auto& debug_options = src.executable_build_options.debug_options();
  EXPECT_EQ(debug_options.xla_gpu_use_runtime_fusion(), true);
  EXPECT_EQ(debug_options.xla_gpu_graph_min_graph_size(), 2);
  EXPECT_FLOAT_EQ(
      debug_options.xla_gpu_auto_spmd_partitioning_memory_budget_ratio(), 0.9);
  EXPECT_EQ(debug_options.xla_gpu_pgle_profile_file_or_directory_path(), "abc");
  EXPECT_THAT(debug_options.xla_gpu_disable_async_collectives(),
              testing::ElementsAre(xla::DebugOptions::ALLGATHER,
                                   xla::DebugOptions::REDUCESCATTER));
  EXPECT_THAT(debug_options.xla_disable_hlo_passes(),
              testing::ElementsAre("rematerialization", "something else"));
  EXPECT_THAT(debug_options.xla_enable_hlo_passes_only(),
              testing::ElementsAre("", "", "second", " ", " third", ""));
  EXPECT_THAT(debug_options.xla_gpu_enable_command_buffer(),
              testing::ElementsAre(DebugOptions::CUSTOM_CALL));

  // Test that repeated fields are cleared when empty string is provided.
  src.env_option_overrides = {
      {"xla_gpu_enable_command_buffer", std::string("")}};
  TF_EXPECT_OK(src.ApplyAllOptionOverrides());
  EXPECT_TRUE(debug_options.xla_gpu_enable_command_buffer().empty());
}

TEST(CompiledMemoryStatsTest, Serialization) {
  CompiledMemoryStats stats;
  stats.generated_code_size_in_bytes = 2;
  stats.argument_size_in_bytes = 3;
  stats.output_size_in_bytes = 5;
  stats.alias_size_in_bytes = 7;
  stats.temp_size_in_bytes = 11;
  stats.host_generated_code_size_in_bytes = 13;
  stats.host_argument_size_in_bytes = 17;
  stats.host_output_size_in_bytes = 19;
  stats.host_alias_size_in_bytes = 23;
  stats.host_temp_size_in_bytes = 29;
  stats.peak_memory_in_bytes = 31;
  stats.total_size_in_bytes = 37;
  stats.total_allocation_bytes = 39;
  stats.indefinite_allocations = 41;

  CompiledMemoryStatsProto serialized = stats.ToProto();
  CompiledMemoryStats deserialized = CompiledMemoryStats::FromProto(serialized);
  EXPECT_EQ(serialized.SerializeAsString(),
            deserialized.ToProto().SerializeAsString());
}

TEST(IsEarlyExitCompilationTest, DefaultsToFalse) {
  CompileOptions options;
  EXPECT_FALSE(IsEarlyExitCompilation(options));
}

TEST(IsEarlyExitCompilationTest, DebugOptionsExitWithLayouts) {
  CompileOptions options;
  options.executable_build_options.mutable_debug_options()
      ->set_xla_early_exit_with_layouts(true);
  EXPECT_TRUE(IsEarlyExitCompilation(options));
}

TEST(IsEarlyExitCompilationTest,
     DebugOptionsExperimentalExitAfterConfigAssignment) {
  CompileOptions options;
  options.executable_build_options.mutable_debug_options()
      ->set_xla_gpu_experimental_early_exit(
          DebugOptions::EARLY_EXIT_POINT_AFTER_CONFIG_ASSIGNMENT);
  EXPECT_TRUE(IsEarlyExitCompilation(options));
}

TEST(IsEarlyExitCompilationTest, EnvOptionOverridesExitWithLayouts) {
  CompileOptions options;
  options.env_option_overrides = {{"xla_early_exit_with_layouts", true}};
  EXPECT_TRUE(IsEarlyExitCompilation(options));
}

TEST(IsEarlyExitCompilationTest,
     EnvOptionOverridesExperimentalExitAfterConfigAssignment) {
  CompileOptions options;
  options.env_option_overrides = {
      {"xla_gpu_experimental_early_exit",
       std::string("EARLY_EXIT_POINT_AFTER_CONFIG_ASSIGNMENT")}};
  EXPECT_TRUE(IsEarlyExitCompilation(options));
}

TEST(IsEarlyExitCompilationTest,
     EnvOptionOverridesDebugOptionsExitWithLayouts) {
  CompileOptions options;
  options.executable_build_options.mutable_debug_options()
      ->set_xla_early_exit_with_layouts(true);
  options.env_option_overrides = {{"xla_early_exit_with_layouts", false}};
  EXPECT_FALSE(IsEarlyExitCompilation(options));
}

TEST(IsEarlyExitCompilationTest,
     EnvOptionOverridesDebugOptionsExperimentalExit) {
  CompileOptions options;
  options.executable_build_options.mutable_debug_options()
      ->set_xla_gpu_experimental_early_exit(
          DebugOptions::EARLY_EXIT_POINT_AFTER_CONFIG_ASSIGNMENT);
  options.env_option_overrides = {{"xla_gpu_experimental_early_exit",
                                   std::string("EARLY_EXIT_POINT_UNSET")}};
  EXPECT_FALSE(IsEarlyExitCompilation(options));
}

TEST(IsEarlyExitCompilationTest, CombinedEnvOptionOverrides) {
  CompileOptions options;
  options.env_option_overrides = {
      {"xla_gpu_experimental_early_exit",
       std::string("EARLY_EXIT_POINT_AFTER_CONFIG_ASSIGNMENT")},
      {"xla_early_exit_with_layouts", false}};
  EXPECT_TRUE(IsEarlyExitCompilation(options));
}

class FakeExecutableA : public PjRtExecutable {
 public:
  explicit FakeExecutableA(int* destroy_count = nullptr)
      : destroy_count_(destroy_count) {}
  ~FakeExecutableA() override {
    if (destroy_count_ != nullptr) {
      ++(*destroy_count_);
    }
  }
  int num_replicas() const override { return 2; }
  int num_partitions() const override { return 3; }
  int64_t SizeOfGeneratedCodeInBytes() const override { return 42; }
  absl::string_view name() const override { return "fake_a"; }
  absl::StatusOr<std::vector<std::vector<absl::string_view>>>
  GetParameterMemoryKinds() const override {
    return std::vector<std::vector<absl::string_view>>{};
  }
  absl::StatusOr<std::vector<std::vector<absl::string_view>>>
  GetOutputMemoryKinds() const override {
    return std::vector<std::vector<absl::string_view>>{};
  }

 private:
  int* destroy_count_;
};

class FakeExecutableB : public PjRtExecutable {
 public:
  int num_replicas() const override { return 1; }
  int num_partitions() const override { return 1; }
  int64_t SizeOfGeneratedCodeInBytes() const override { return 0; }
  absl::string_view name() const override { return "fake_b"; }
  absl::StatusOr<std::vector<std::vector<absl::string_view>>>
  GetParameterMemoryKinds() const override {
    return std::vector<std::vector<absl::string_view>>{};
  }
  absl::StatusOr<std::vector<std::vector<absl::string_view>>>
  GetOutputMemoryKinds() const override {
    return std::vector<std::vector<absl::string_view>>{};
  }
};

TEST(PjRtExecutableInterfaceTest, CApiRoundTripRefCountAndDownCast) {
  int destroy_count = 0;
  PjRtExecutableRef ref = tsl::MakeRef<FakeExecutableA>(&destroy_count);
  PJRT_Executable* c_exec = ref->ToCApiPtr();
  PjRtExecutableInterface* iface = PjRtExecutableInterface::FromC(c_exec);
  EXPECT_EQ(iface, ref.get());
  EXPECT_EQ(iface->num_replicas(), 2);
  EXPECT_EQ(iface->num_partitions(), 3);
  EXPECT_EQ(iface->SizeOfGeneratedCodeInBytes(), 42);
  EXPECT_EQ(iface->name(), "fake_a");
  EXPECT_NE(iface->down_cast<FakeExecutableA>(), nullptr);
  EXPECT_EQ(iface->down_cast<FakeExecutableB>(), nullptr);

  iface->AddRef();
  ref.reset();
  EXPECT_EQ(destroy_count, 0);
  iface->DropRef();
  EXPECT_EQ(destroy_count, 1);
}

TEST(PjRtExecutableInterfaceTest, ForeignAndNullVtableFallbacks) {
  PJRT_Executable_FunctionTable foreign_vtable = {};
  PJRT_Executable foreign_exec = {&foreign_vtable};
  PjRtExecutableInterface* iface =
      PjRtExecutableInterface::FromC(&foreign_exec);
  EXPECT_EQ(iface->down_cast<PjRtExecutable>(), nullptr);
  EXPECT_EQ(iface->GetHloModule().status().code(),
            absl::StatusCode::kUnimplemented);
  EXPECT_EQ(iface->GetOutputShapes().status().code(),
            absl::StatusCode::kUnimplemented);
  EXPECT_EQ(iface->GetCompiledMemoryStats().status().code(),
            absl::StatusCode::kUnimplemented);
  EXPECT_EQ(iface->SerializeExecutable().status().code(),
            absl::StatusCode::kUnimplemented);
  EXPECT_EQ(iface->FingerprintExecutable().status().code(),
            absl::StatusCode::kUnimplemented);
  EXPECT_EQ(iface->GetCompileOptions().status().code(),
            absl::StatusCode::kUnimplemented);
  EXPECT_EQ(iface->GetUnoptimizedHloModule(), std::nullopt);
  EXPECT_EQ(iface->GetParameterShardings(), std::nullopt);
  EXPECT_EQ(iface->GetOutputShardings(), std::nullopt);

  PJRT_Executable null_vtable_exec = {nullptr};
  EXPECT_EQ(PjRtExecutableInterface::FromC(&null_vtable_exec)
                ->down_cast<PjRtExecutable>(),
            nullptr);
}

TEST(PjRtExecutableInterfaceTest, GetOrCreateUserData) {
  static int dtor_count = 0;
  dtor_count = 0;
  const char key1 = 0;
  const char key2 = 0;
  auto dtor = +[](void* data) {
    ++dtor_count;
    delete static_cast<int*>(data);
  };

  {
    PjRtExecutableRef ref = tsl::MakeRef<FakeExecutableA>();
    PJRT_Executable* c_exec = ref->ToCApiPtr();

    // Null create performs lookup only.
    EXPECT_EQ(
        c_exec->vtable->get_or_create_user_data(c_exec, &key1, nullptr, dtor),
        nullptr);
    // create returning nullptr does not poison the key.
    EXPECT_EQ(c_exec->vtable->get_or_create_user_data(
                  c_exec, &key1,
                  +[](PJRT_Executable*) -> void* { return nullptr; }, dtor),
              nullptr);

    void* v1 = c_exec->vtable->get_or_create_user_data(
        c_exec, &key1, +[](PJRT_Executable*) -> void* { return new int(10); },
        dtor);
    ASSERT_NE(v1, nullptr);
    EXPECT_EQ(*static_cast<int*>(v1), 10);
    // Reuses existing entry without invoking create.
    EXPECT_EQ(
        c_exec->vtable->get_or_create_user_data(c_exec, &key1, nullptr, dtor),
        v1);

    // Distinct key is isolated.
    void* v2 = c_exec->vtable->get_or_create_user_data(
        c_exec, &key2, +[](PJRT_Executable*) -> void* { return new int(20); },
        dtor);
    ASSERT_NE(v2, nullptr);
    EXPECT_NE(v1, v2);
    EXPECT_EQ(*static_cast<int*>(v2), 20);
    EXPECT_EQ(dtor_count, 0);
  }
  EXPECT_EQ(dtor_count, 2);
}

}  // namespace
}  // namespace xla
