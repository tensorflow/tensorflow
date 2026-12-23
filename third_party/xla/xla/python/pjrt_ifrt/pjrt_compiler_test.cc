/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/python/pjrt_ifrt/pjrt_compiler.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/no_destructor.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/layout.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/pjrt/pjrt_relocatable.h"
#include "xla/python/ifrt/attribute_map.h"
#include "xla/python/ifrt/compiler.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/hlo/hlo_program.h"
#include "xla/python/ifrt/mock.h"
#include "xla/python/ifrt/program.h"
#include "xla/python/ifrt/rtti.h"
#include "xla/python/ifrt/topology.h"
#include "xla/python/pjrt_ifrt/pjrt_topology.h"
#include "xla/python/pjrt_ifrt/xla_compiler.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace ifrt {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

class FakeCompileOptions
    : public RTTIExtends<FakeCompileOptions, CompileOptions> {
 public:
  static char ID;  // NOLINT
};
char FakeCompileOptions::ID = 0;

class FakeProgram : public RTTIExtends<FakeProgram, Program> {
 public:
  static char ID;  // NOLINT
};
char FakeProgram::ID = 0;

class FakePjRtCompiler final : public xla::PjRtCompiler {
 public:
  absl::StatusOr<PjRtExecutableRef> Compile(
      xla::CompileOptions options, const XlaComputation& computation,
      const xla::PjRtTopologyDescription& topology,
      xla::PjRtClient* client) override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<PjRtExecutableRef> Compile(
      xla::CompileOptions options, MaybeOwningMlirModule module,
      const xla::PjRtTopologyDescription& topology,
      xla::PjRtClient* client) override {
    return absl::UnimplementedError("unused");
  }
};

class FakePjRtTopologyDescription final : public xla::PjRtTopologyDescription {
 public:
  explicit FakePjRtTopologyDescription(
      std::string platform_name = "fake_platform",
      std::unique_ptr<xla::PjRtCompiler> compiler = nullptr)
      : platform_name_(std::move(platform_name)),
        compiler_(std::move(compiler)) {}

  PjRtPlatformId platform_id() const override { return 0; }
  absl::string_view platform_name() const override { return platform_name_; }
  absl::string_view platform_version() const override { return "0"; }
  std::optional<xla::PjRtCompiler*> compiler() const override {
    if (compiler_ == nullptr) {
      return std::nullopt;
    }
    return compiler_.get();
  }
  std::vector<std::unique_ptr<const PjRtDeviceDescription>> DeviceDescriptions()
      const override {
    return {};
  }
  absl::StatusOr<uint64_t> Fingerprint() const override { return 0; }
  const absl::flat_hash_map<std::string, PjRtDeviceAttribute>& Attributes()
      const override {
    static const absl::NoDestructor<
        absl::flat_hash_map<std::string, PjRtDeviceAttribute>>
        kEmpty;
    return *kEmpty;
  }
  absl::StatusOr<xla::Layout> GetDefaultLayout(
      PrimitiveType element_type,
      absl::Span<const int64_t> dims) const override {
    return absl::UnimplementedError("unused");
  }

 private:
  std::string platform_name_;
  std::unique_ptr<xla::PjRtCompiler> compiler_;
};

class FakeTopology : public RTTIExtends<FakeTopology, Topology> {
 public:
  absl::string_view platform_name() const override { return "fake"; }
  absl::string_view platform_version() const override { return "0"; }
  PjRtPlatformId platform_id() const override { return 0; }
  const std::shared_ptr<const xla::PjRtTopologyDescription>& description()
      const override {
    static const absl::NoDestructor<
        std::shared_ptr<const xla::PjRtTopologyDescription>>
        kNull;
    return *kNull;
  }
  std::vector<std::unique_ptr<const PjRtDeviceDescription>> DeviceDescriptions()
      const override {
    return {};
  }
  absl::StatusOr<xla::Layout> GetDefaultLayout(
      PrimitiveType element_type,
      absl::Span<const int64_t> dims) const override {
    return absl::UnimplementedError("unused");
  }
  absl::StatusOr<uint64_t> Fingerprint() const override { return 0; }
  const AttributeMap& Attributes() const override {
    static const absl::NoDestructor<AttributeMap> kEmpty(AttributeMap::Map{});
    return *kEmpty;
  }

  static char ID;  // NOLINT
};
char FakeTopology::ID = 0;

class FakePjRtRelocatable final : public xla::PjRtRelocatable {
 public:
  absl::string_view name() const override { return "fake_relocatable"; }
  absl::string_view build_id() const override { return "0"; }
  absl::string_view call_backend_config() const override { return ""; }
  bool has_side_effects() const override { return false; }
  absl::StatusOr<std::string> Serialize() const override { return ""; }
  absl::StatusOr<std::vector<PrimitiveType>> GetParameterElementTypes()
      const override {
    return std::vector<PrimitiveType>{};
  }
  absl::StatusOr<std::vector<PrimitiveType>> GetOutputElementTypes()
      const override {
    return std::vector<PrimitiveType>{};
  }
  absl::StatusOr<std::vector<DimensionVector>> GetParameterDimensions()
      const override {
    return std::vector<DimensionVector>{};
  }
  absl::StatusOr<std::vector<DimensionVector>> GetOutputDimensions()
      const override {
    return std::vector<DimensionVector>{};
  }
  absl::StatusOr<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
  GetParameterLayouts() const override {
    return std::vector<std::shared_ptr<const xla::PjRtLayout>>{};
  }
  absl::StatusOr<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
  GetOutputLayouts() const override {
    return std::vector<std::shared_ptr<const xla::PjRtLayout>>{};
  }
  absl::StatusOr<std::vector<std::pair<int64_t, int64_t>>>
  GetParameterOutputAliases() const override {
    return std::vector<std::pair<int64_t, int64_t>>{};
  }
  absl::StatusOr<std::unique_ptr<xla::PjRtExecutableAbiVersion>> GetAbiVersion()
      const override {
    return absl::UnimplementedError("GetAbiVersion is not implemented.");
  }
};

class PjRtCompilerTest : public ::testing::Test {
 protected:
  PjRtCompilerTest()
      : compiler_(/*client=*/nullptr),
        pjrt_topology_(std::make_shared<FakePjRtTopologyDescription>()) {}

  static std::unique_ptr<XlaCompileOptions> MakeOptions() {
    return std::make_unique<XlaCompileOptions>(xla::CompileOptions{},
                                               DeviceListRef{});
  }

  PjRtCompiler compiler_;
  PjRtTopology pjrt_topology_;
};

TEST_F(PjRtCompilerTest, CompileToRelocatableRejectsInvalidCompileOptions) {
  EXPECT_THAT(compiler_.CompileToRelocatable(
                  std::make_unique<HloProgram>(), pjrt_topology_,
                  std::make_unique<FakeCompileOptions>(), "reloc",
                  /*is_entrypoint=*/false),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(PjRtCompilerTest, CompileToRelocatableRejectsLoadedHostCallbacks) {
  auto options = MakeOptions();
  options->loaded_host_callbacks.push_back(
      tsl::MakeRef<MockLoadedHostCallback>());
  EXPECT_THAT(compiler_.CompileToRelocatable(std::make_unique<HloProgram>(),
                                             pjrt_topology_, std::move(options),
                                             "reloc", /*is_entrypoint=*/false),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("loaded_host_callbacks")));
}

TEST_F(PjRtCompilerTest, CompileToRelocatableRejectsNonPjRtTopology) {
  FakeTopology non_pjrt_topology;
  EXPECT_THAT(
      compiler_.CompileToRelocatable(std::make_unique<HloProgram>(),
                                     non_pjrt_topology, MakeOptions(), "reloc",
                                     /*is_entrypoint=*/false),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("PjRtTopology")));
}

TEST_F(PjRtCompilerTest, CompileToRelocatableRejectsRelocatables) {
  auto options_with_entrypoint = MakeOptions();
  options_with_entrypoint->entrypoint_relocatable =
      std::make_shared<FakePjRtRelocatable>();
  EXPECT_THAT(
      compiler_.CompileToRelocatable(
          std::make_unique<HloProgram>(), pjrt_topology_,
          std::move(options_with_entrypoint), "reloc",
          /*is_entrypoint=*/false),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("relocatables")));

  auto options_with_dep = MakeOptions();
  options_with_dep->dependent_relocatables.push_back(
      std::make_shared<FakePjRtRelocatable>());
  EXPECT_THAT(
      compiler_.CompileToRelocatable(std::make_unique<HloProgram>(),
                                     pjrt_topology_,
                                     std::move(options_with_dep), "reloc",
                                     /*is_entrypoint=*/false),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("relocatables")));
}

TEST_F(PjRtCompilerTest, CompileToRelocatableRejectsOutputsBundleSliceSizes) {
  auto options = MakeOptions();
  options->outputs_bundle_slice_sizes = std::vector<int>{1};
  EXPECT_THAT(compiler_.CompileToRelocatable(std::make_unique<HloProgram>(),
                                             pjrt_topology_, std::move(options),
                                             "reloc", /*is_entrypoint=*/false),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("outputs_bundle_slice_sizes")));
}

TEST_F(PjRtCompilerTest, CompileToRelocatableRejectsNonHloProgram) {
  EXPECT_THAT(
      compiler_.CompileToRelocatable(
          /*program=*/nullptr, pjrt_topology_, MakeOptions(), "reloc",
          /*is_entrypoint=*/false),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("HloProgram")));
  EXPECT_THAT(
      compiler_.CompileToRelocatable(std::make_unique<FakeProgram>(),
                                     pjrt_topology_, MakeOptions(), "reloc",
                                     /*is_entrypoint=*/false),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("HloProgram")));
}

TEST_F(PjRtCompilerTest,
       CompileToRelocatableReturnsUnimplementedWhenCompilerNotFound) {
  PjRtTopology unregistered_topology(
      std::make_shared<FakePjRtTopologyDescription>(
          "unregistered_test_platform"));
  EXPECT_THAT(compiler_.CompileToRelocatable(
                  std::make_unique<HloProgram>(), unregistered_topology,
                  MakeOptions(), "reloc", /*is_entrypoint=*/false),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("failed to get PjRtCompiler")));
}

TEST_F(PjRtCompilerTest,
       CompileToRelocatableReturnsUnimplementedWhenPhaseCompilerUnsupported) {
  PjRtTopology no_phase_compiler_topology(
      std::make_shared<FakePjRtTopologyDescription>(
          "fake_platform", std::make_unique<FakePjRtCompiler>()));
  EXPECT_THAT(compiler_.CompileToRelocatable(
                  std::make_unique<HloProgram>(), no_phase_compiler_topology,
                  MakeOptions(), "reloc", /*is_entrypoint=*/false),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("does not implement PjRtPhaseCompiler")));
}

}  // namespace
}  // namespace ifrt
}  // namespace xla
