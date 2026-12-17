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

#ifndef XLA_PYTHON_PJRT_IFRT_PJRT_EXECUTABLE_H_
#define XLA_PYTHON_PJRT_IFRT_PJRT_EXECUTABLE_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/cord.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/pjrt/pjrt_relocatable.h"
#include "xla/python/ifrt/array.h"
#include "xla/python/ifrt/attribute_map.h"
#include "xla/python/ifrt/bundle.h"
#include "xla/python/ifrt/device.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/dtype.h"
#include "xla/python/ifrt/executable.h"
#include "xla/python/ifrt/host_callback.h"
#include "xla/python/ifrt/memory.h"
#include "xla/python/ifrt/rtti.h"
#include "xla/python/ifrt/shape.h"
#include "xla/python/ifrt/sharding.h"
#include "xla/python/ifrt/user_context.h"
#include "xla/python/pjrt_ifrt/pjrt_attribute_map_util.h"
#include "xla/python/pjrt_ifrt/pjrt_client.h"
#include "xla/python/pjrt_ifrt/pjrt_custom_options.h"
#include "xla/python/pjrt_ifrt/pjrt_host_callback.h"
#include "xla/python/pjrt_ifrt/xla_compiler.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace ifrt {

// PjRt-compatible `Executable` interface.
class PjRtCompatibleExecutable
    : public RTTIExtends<PjRtCompatibleExecutable, Executable> {
 public:
  // APIs that allow direct access to `xla::PjRtExecutable` for PjRt-only
  // operations.
  virtual xla::PjRtExecutable* pjrt_executable() = 0;
  virtual xla::PjRtExecutableRef shared_ptr_pjrt_executable() = 0;

  static char ID;  // NOLINT
};

// PjRt-compatible `LoadedExecutable` interface.
class PjRtCompatibleLoadedExecutable
    : public RTTIExtends<PjRtCompatibleLoadedExecutable, LoadedExecutable> {
 public:
  // Key for the call location attribute in the custom_options attribute map.
  static constexpr absl::string_view kCallLocation =
      kPjRtCustomOptionCallLocation;

  // Key for the use_output_arena attribute in the custom_options attribute map.
  static constexpr absl::string_view kUseOutputArena =
      kPjRtCustomOptionUseOutputArena;

  // APIs that allow direct access to `xla::PjRtLoadedExecutable` for PjRt-only
  // operations.
  virtual xla::PjRtLoadedExecutable* pjrt_loaded_executable() = 0;
  virtual std::shared_ptr<xla::PjRtLoadedExecutable>
  shared_ptr_pjrt_loaded_executable() = 0;

  static char ID;  // NOLINT
};

// `Executable` implementation that wraps a `xla::PjRtExecutable`.
class PjRtExecutable final
    : public RTTIExtends<PjRtExecutable, PjRtCompatibleExecutable> {
 public:
  // Creates PjRtExecutable from an MLIR module. Internally, it compiles the
  // provided MLIR module into an `xla::PjRtExecutable`. When `compile_client`
  // is non-null, it is passed to `xla::PjRtCompile` to request
  // cross-compilation.
  static absl::StatusOr<ExecutableRef> Create(
      xla::MaybeOwningMlirModule module, xla::CompileOptions compile_options,
      const xla::PjRtTopologyDescription& topology,
      xla::PjRtClient* compile_client,
      std::optional<std::vector<int>> outputs_bundle_slice_sizes);

  // Creates PjRtExecutable by linking an entrypoint PjRtRelocatable and its
  // dependent relocatables via `phase_compiler->LinkRelocatables`.
  static absl::StatusOr<ExecutableRef> Create(
      xla::PjRtPhaseCompiler* phase_compiler,
      std::shared_ptr<const xla::PjRtRelocatable> entrypoint,
      std::vector<std::shared_ptr<const xla::PjRtRelocatable>> dependencies,
      xla::CompileOptions compile_options,
      const xla::PjRtTopologyDescription& topology,
      std::optional<std::vector<int>> outputs_bundle_slice_sizes);

  // PjRtCompatibleExecutable implementation.

  xla::PjRtExecutable* pjrt_executable() override {
    return pjrt_executable_ != nullptr
               ? pjrt_executable_->down_cast<xla::PjRtExecutable>()
               : nullptr;
  }
  xla::PjRtExecutableRef shared_ptr_pjrt_executable() override {
    return pjrt_executable_;
  }

  // Executable implementation.

  ~PjRtExecutable() override = default;

  absl::string_view name() const override {
    return pjrt_executable_->name();
  }

  std::optional<std::vector<OpSharding>> GetParameterShardings()
      const override {
    return pjrt_executable_->GetParameterShardings();
  }

  std::optional<std::vector<OpSharding>> GetOutputShardings() const override {
    return pjrt_executable_->GetOutputShardings();
  }

  absl::StatusOr<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
  GetParameterLayouts() const override {
    return pjrt_executable_->GetParameterLayouts();
  }

  absl::StatusOr<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
  GetOutputLayouts() const override {
    // TODO(hyeontaek): Return `output_layouts_` instead, which can distinguish
    // between default and custom layouts, once the users of
    // `GetOutputLayouts()` understand `nullptr` elements.
    return pjrt_executable_->GetOutputLayouts();
  }

  absl::StatusOr<std::optional<std::string>> Fingerprint() const override;

  absl::StatusOr<std::string> Serialize() const override;

  int num_devices() const override {
    return pjrt_executable_->num_replicas() *
           pjrt_executable_->num_partitions();
  }
  int64_t SizeOfGeneratedCodeInBytes() const override {
    return pjrt_executable_->SizeOfGeneratedCodeInBytes();
  }
  absl::StatusOr<CompiledMemoryStats> GetCompiledMemoryStats() const override {
    return pjrt_executable_->GetCompiledMemoryStats();
  }

  absl::StatusOr<std::vector<std::shared_ptr<HloModule>>> GetHloModules()
      const override {
    return pjrt_executable_->GetHloModules();
  }

  absl::StatusOr<xla::ifrt::AttributeMap> GetCostAnalysis() const override {
    ABSL_ASSIGN_OR_RETURN(auto result, pjrt_executable_->GetCostAnalysis());
    return xla::ifrt::FromPjRtAttributeMap(std::move(result));
  }

  absl::StatusOr<std::vector<std::vector<absl::string_view>>>
  GetOutputMemoryKinds() const override {
    return pjrt_output_memory_kinds_;
  }

  static char ID;  // NOLINT

  // Common executable metadata that is shared by `PjRtExecutable` and
  // `PjRtLoadedExecutable`.
  struct CommonMetadata {
    bool is_portable;
    std::vector<int> donatable_input_indices;

    // Parameter array specs. `std::nullopt` if unknown (e.g., deserialized from
    // an older payload without parameter dtype/shape metadata).
    std::optional<std::vector<DType>> parameter_dtypes;
    std::optional<std::vector<Shape>> parameter_shapes;

    // Output array specs.
    std::vector<DType> output_dtypes;
    std::vector<Shape> output_shapes;
    std::optional<std::vector<xla::HloSharding>> output_hlo_shardings;
    std::vector<MemoryKind> output_memory_kinds;
    std::optional<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
        output_layouts;

    // Output bundle slice sizes.
    std::optional<std::vector<int>> outputs_bundle_slice_sizes;

    // Serializes the common metadata and a `PjRtExecutable`.
    absl::StatusOr<std::string> Serialize(
        xla::PjRtExecutableInterface* pjrt_executable) const;

    // Deserializes the common metadata and finds the span of the serialized
    // executable string in the `serialized_executable`, which can be
    // deserialized into either a `PjRtExecutable` or `PjRtLoadedExecutable` by
    // the caller.
    static absl::StatusOr<std::pair<CommonMetadata, absl::Cord>> Deserialize(
        const absl::Cord& serialized_executable,
        absl::FunctionRef<
            absl::Status(const ExecutableVersion& executable_version,
                         const DeviceListRef& devices)>
            is_executable_version_compatible,
        const XlaDeserializeExecutableOptions&
            xla_deserialize_executable_options);
  };

  const CommonMetadata& common_metadata() const {
    return common_metadata_;
  }

 protected:
  PjRtExecutable(xla::PjRtExecutableRef pjrt_executable,
                 CommonMetadata common_metadata);

  xla::PjRtExecutableRef pjrt_executable_;
  CommonMetadata common_metadata_;
  // PjRt-style memory kinds. Used only for `GetOutputMemoryKinds()`.
  std::vector<std::vector<absl::string_view>> pjrt_output_memory_kinds_;
};

// `LoadedExecutable` implementation that wraps a `xla::PjRtLoadedExecutable`.
class PjRtLoadedExecutable final
    : public RTTIExtends<PjRtLoadedExecutable, PjRtCompatibleLoadedExecutable> {
 public:
  using LoadedExecutable::ExecuteOptions;
  using LoadedExecutable::ExecuteResult;

  // Creates `PjRtLoadedExecutable` from `xla::PjRtLoadedExecutable`. We expect
  // that `xla::PjRtLoadedExecutable` has fixed output dtypes/shapes/shardings
  // that is already known (from deserialization).
  static absl::StatusOr<LoadedExecutableRef> Create(
      PjRtClient* client,
      std::shared_ptr<xla::PjRtLoadedExecutable> pjrt_loaded_executable,
      std::vector<tsl::RCReference<LoadedHostCallback>> loaded_host_callbacks,
      DeviceListRef executable_devices,
      PjRtExecutable::CommonMetadata common_metadata);

  // Creates `PjRtLoadedExecutable` from a StableHLO MLIR module. We expect
  // that `xla::PjRtLoadedExecutable` has fixed output dtypes/shapes/shardings;
  // these properties will be computed in `Create()`.
  static absl::StatusOr<LoadedExecutableRef> Create(
      PjRtClient* client, xla::MaybeOwningMlirModule module,
      xla::CompileOptions compile_options,
      std::vector<tsl::RCReference<LoadedHostCallback>> loaded_host_callbacks,
      std::optional<std::vector<int>> outputs_bundle_slice_sizes,
      DeviceListRef executable_devices);

  // PjRtCompatibleLoadedExecutable implementation.

  xla::PjRtLoadedExecutable* pjrt_loaded_executable() override {
    return pjrt_loaded_executable_.get();
  }
  std::shared_ptr<xla::PjRtLoadedExecutable> shared_ptr_pjrt_loaded_executable()
      override {
    return pjrt_loaded_executable_;
  }

  // LoadedExecutable implementation.

  ~PjRtLoadedExecutable() override;

  absl::string_view name() const override {
    return pjrt_loaded_executable_->name();
  }

  absl::StatusOr<absl::Span<const int>> GetDonatableInputIndices()
      const override {
    return common_metadata_.donatable_input_indices;
  }

  UserContextRef user_context() const override { return user_context_; }

  std::optional<std::vector<OpSharding>> GetParameterShardings()
      const override {
    return pjrt_loaded_executable_->GetParameterShardings();
  }

  std::optional<std::vector<OpSharding>> GetOutputShardings() const override {
    return pjrt_loaded_executable_->GetOutputShardings();
  }

  absl::StatusOr<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
  GetParameterLayouts() const override {
    return pjrt_loaded_executable_->GetParameterLayouts();
  }

  absl::StatusOr<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
  GetOutputLayouts() const override {
    return pjrt_loaded_executable_->GetOutputLayouts();
  }

  absl::StatusOr<std::optional<std::string>> Fingerprint() const override;

  absl::StatusOr<std::shared_ptr<const ExecutableVersion>> executable_version()
      const override;

  absl::StatusOr<std::string> Serialize() const override;

  absl::StatusOr<std::string> GetHumanReadableProgramText() const override {
    ABSL_ASSIGN_OR_RETURN(auto hlo_modules,
                     pjrt_loaded_executable_->GetHloModules());
    return absl::StrJoin(
        hlo_modules, "\n\n", [](std::string* out, const auto& hlo_module) {
          HloPrintOptions print_options = HloPrintOptions::Default();
          print_options.set_sort_backend_config(true);
          absl::StrAppend(out, hlo_module->ToString(print_options));
        });
  }

  int64_t SizeOfGeneratedCodeInBytes() const override {
    return pjrt_loaded_executable_->SizeOfGeneratedCodeInBytes();
  }
  absl::StatusOr<CompiledMemoryStats> GetCompiledMemoryStats() const override {
    return pjrt_loaded_executable_->GetCompiledMemoryStats();
  }

  absl::StatusOr<std::vector<std::shared_ptr<HloModule>>> GetHloModules()
      const override {
    return pjrt_loaded_executable_->GetHloModules();
  }

  absl::StatusOr<std::vector<std::vector<absl::string_view>>>
  GetOutputMemoryKinds() const override {
    return pjrt_output_memory_kinds_;
  }

  PjRtClient* client() const override {
    return client_;
  }
  absl::StatusOr<ExecuteResult> Execute(
      absl::Span<ArrayRef> args, const ExecuteOptions& options,
      std::optional<DeviceListRef> devices) override;

  absl::StatusOr<ExecuteBundleResult> ExecuteBundle(
      absl::Span<BundleRef> args, const ExecuteOptions& options) override;

  std::optional<DeviceListRef> devices() const override {
    if (devices_ == nullptr) {
      return std::nullopt;
    }
    return devices_;
  }

  absl::StatusOr<xla::ifrt::AttributeMap> GetCostAnalysis() const override {
    ABSL_ASSIGN_OR_RETURN(auto result, pjrt_loaded_executable_->GetCostAnalysis());
    return xla::ifrt::FromPjRtAttributeMap(std::move(result));
  }

  void SetDeleteOptions(const DeleteOptions& options) override {}

  static char ID;  // NOLINT

 private:
  PjRtLoadedExecutable(
      PjRtClient* client,
      std::shared_ptr<xla::PjRtLoadedExecutable> pjrt_loaded_executable,
      DeviceListRef devices,
      std::vector<tsl::RCReference<LoadedHostCallback>>
          all_loaded_host_callbacks,
      PjRtExecutable::CommonMetadata common_metadata);

  PjRtClient* client_;
  std::shared_ptr<xla::PjRtLoadedExecutable> pjrt_loaded_executable_;
  // Devices that `pjrt_loaded_executable_` runs on. `nullptr` if the
  // executable is portable and not bound to a device at load time.
  DeviceListRef devices_;
  // Addressable devices. The underlying device list is owned by
  // `devices_->AddressableDeviceList()`. Empty if `devices_` is `nullptr`.
  absl::Span<Device* const> addressable_devices_;
  std::shared_ptr<std::vector<tsl::RCReference<LoadedHostCallback>>>
      all_loaded_host_callbacks_;
  std::vector<PjRtHostSendAndRecvLoadedHostCallback*> host_send_recv_callbacks_;
  std::vector<PjRtHloOutputLoadedHostCallback*> host_hlo_output_callbacks_;

  PjRtExecutable::CommonMetadata common_metadata_;
  // Output shardings. Empty if `devices_` is `nullptr`; unbound portable
  // execution constructs `SingleDeviceSharding` on the fly at execution time.
  std::vector<ShardingRef> output_shardings_;
  // PjRt-style memory kinds. Used only for `GetOutputMemoryKinds()`.
  std::vector<std::vector<absl::string_view>> pjrt_output_memory_kinds_;

  const xla::ifrt::UserContextRef user_context_;
};

}  // namespace ifrt
}  // namespace xla

#endif  // XLA_PYTHON_PJRT_IFRT_PJRT_EXECUTABLE_H_
