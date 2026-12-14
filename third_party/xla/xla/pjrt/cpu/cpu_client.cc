/* Copyright 2021 The OpenXLA Authors.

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

#include "xla/pjrt/cpu/cpu_client.h"

#include <algorithm>
#include <cfenv>  // NOLINT
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/base/dynamic_annotations.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "riegeli/base/any.h"
#include "riegeli/bytes/reader.h"
#include "riegeli/messages/parse_message.h"
#include "xla/array.h"
#include "xla/backends/cpu/alignment.h"
#include "xla/backends/cpu/collectives/cpu_collectives.h"
#include "xla/backends/cpu/constant_allocation.h"
#include "xla/backends/cpu/runtime/buffer_allocations.h"
#include "xla/backends/cpu/runtime/thread_pool_task_runner.h"
#include "xla/backends/cpu/runtime/thunk.h"
#include "xla/backends/cpu/runtime/thunk_executor.h"
#include "xla/backends/cpu/runtime/xfeed_manager.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/client/executable_build_options.h"
#include "xla/debug_options_flags.h"
#include "xla/executable_run_options.h"
#include "xla/future.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/mlir_hlo/mhlo/transforms/passes.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/compiled_memory_stats.h"
#include "xla/pjrt/cpu/abstract_cpu_buffer.h"
#include "xla/pjrt/cpu/cpu_async_execution_tracker.h"
#include "xla/pjrt/cpu/cpu_device_memory.h"
#include "xla/pjrt/cpu/execution_stream_event_map.h"
#include "xla/pjrt/cpu/raw_buffer.h"
#include "xla/pjrt/cpu_event.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/device_event_utils.h"
#include "xla/pjrt/dump/dump.h"
#include "xla/pjrt/dynamic_shapes.h"
#include "xla/pjrt/host_callback.h"
#include "xla/pjrt/host_memory_allocator.h"
#include "xla/pjrt/host_memory_spaces.h"
#include "xla/pjrt/infer_dispatch_info.h"
#include "xla/pjrt/layout_mode.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/mlir_to_hlo.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_device_description.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_execute_options.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_memory.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_topology.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_topology_description.h"
#include "xla/pjrt/proto/compile_options.pb.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/pjrt/raw_pjrt_client.h"
#include "xla/pjrt/semaphore.h"
#include "xla/pjrt/swap_raw_buffer.h"
#include "xla/pjrt/thread_pool_async_work_runner.h"
#include "xla/pjrt/utils.h"
#include "xla/runtime/chip_id.h"
#include "xla/runtime/device_id.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/compiled_module.h"
#include "xla/service/compiler.h"
#include "xla/service/computation_layout.h"
#include "xla/service/cpu/cpu_compiler.h"
#include "xla/service/cpu/cpu_executable.h"
#include "xla/service/cpu/cpu_executable_run_options.h"
#include "xla/service/cpu/cpu_xfeed.h"
#include "xla/service/device_assignment.h"
#include "xla/service/dump.h"
#include "xla/service/executable.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_module_util.h"
#include "xla/service/hlo_value.h"
#include "xla/service/llvm_ir/llvm_command_line_options.h"
#include "xla/service/maybe_owning_device_address.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_address.h"
#include "xla/tsl/concurrency/async_value.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/lib/strings/proto_serialization.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "tsl/platform/denormal.h"
#include "tsl/platform/setround.h"
#include "tsl/profiler/lib/traceme.h"

#define EIGEN_USE_THREADS
#include "absl/status/status_macros.h"
#include "unsupported/Eigen/CXX11/Tensor"

namespace xla {

static int CpuDeviceCount() {
  // By default we fix the number of devices to one.  However we do let the user
  // override this behavior to help run tests on the host that run models in
  // parallel across multiple devices, e.g. pmap.
  return GetDebugOptionsFromFlags().xla_force_host_platform_device_count();
}

namespace {

// Wraps an Eigen::ThreadPoolInterface so that every scheduled task executes
// with denormal flushing disabled (ScopedDontFlushDenormal).
class DontFlushDenormalThreadPool final : public Eigen::ThreadPoolInterface {
 public:
  explicit DontFlushDenormalThreadPool(Eigen::ThreadPoolInterface* pool)
      : pool_(pool) {}

  void Schedule(std::function<void()> fn) override {
    pool_->Schedule([fn = std::move(fn)]() {
      tsl::port::ScopedDontFlushDenormal dont_flush;
      fn();
    });
  }

  void ScheduleWithHint(std::function<void()> fn, int start, int end) override {
    pool_->ScheduleWithHint(
        [fn = std::move(fn)]() {
          tsl::port::ScopedDontFlushDenormal dont_flush;
          fn();
        },
        start, end);
  }

  void Cancel() override { pool_->Cancel(); }

  int NumThreads() const override { return pool_->NumThreads(); }

  int CurrentThreadId() const override { return pool_->CurrentThreadId(); }

 private:
  Eigen::ThreadPoolInterface* pool_;
};

std::optional<int32_t> GetCpuDeviceOrdinal(
    const DeviceAssignment& device_assignment, int process_index) {
  for (int replica = 0; replica < device_assignment.replica_count();
       ++replica) {
    for (int computation = 0;
         computation < device_assignment.computation_count(); ++computation) {
      GlobalDeviceId id(device_assignment(replica, computation));
      if (UnpackCpuProcessIndex(id) == process_index) {
        return UnpackCpuLocalDeviceId(id);
      }
    }
  }
  return std::nullopt;
}

// A custom memory allocator function passed via the CPU client options.
using CustomAllocatorFn =
    std::function<absl::StatusOr<std::unique_ptr<CpuMemory>>(size_t size_bytes,
                                                             size_t alignment)>;

// A custom raw memory that wraps a CpuMemory allocated by the user.
class CustomMemory final : public CpuDeviceMemory::RawMemory {
 public:
  explicit CustomMemory(std::unique_ptr<CpuMemory> mem)
      : mem_(std::move(mem)) {}

  void* base() const final { return mem_->base(); }
  size_t size_bytes() const final { return mem_->size_bytes(); }

 private:
  std::unique_ptr<CpuMemory> mem_;
};

// A custom raw memory allocator that wraps an allocation function passed via
// the client options.
class CustomAllocator final : public CpuDeviceMemory::Allocator {
 public:
  explicit CustomAllocator(CustomAllocatorFn allocator_fn)
      : allocator_fn_(std::move(allocator_fn)) {}

  absl::StatusOr<std::unique_ptr<CpuDeviceMemory::RawMemory>> Allocate(
      size_t size_bytes, size_t alignment) const final {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<CpuMemory> mem,
                     allocator_fn_(size_bytes, alignment));
    return std::make_unique<CustomMemory>(std::move(mem));
  }

 private:
  CustomAllocatorFn allocator_fn_;
};

void UpdateResultLayoutMemorySpaces(
    absl::Span<const MemorySpaceColor> out_memory_spaces,
    const XlaComputation& computation, CompileOptions& options) {
  Shape result_layout;
  if (options.executable_build_options.result_layout()) {
    result_layout = *options.executable_build_options.result_layout();
  } else {
    auto program_shape_or = computation.GetProgramShape();
    if (!program_shape_or.ok()) {
      return;
    }
    result_layout =
        LayoutUtil::GetWithDefaultLayout(program_shape_or->result());
  }

  int idx = 0;
  auto set_memory_space = [&](Shape* subshape, const ShapeIndex&) {
    if (subshape->IsArray() && idx < out_memory_spaces.size()) {
      if (out_memory_spaces[idx] != Layout::kDefaultMemorySpace) {
        subshape->mutable_layout()->set_memory_space(out_memory_spaces[idx]);
      }
      ++idx;
    }
  };
  ShapeUtil::ForEachMutableSubshape(&result_layout, set_memory_space);
  options.executable_build_options.set_result_layout(result_layout);
}

struct MlirCompilationSetup {
  XlaComputation computation;
  bool delegate_to_xla_compile = false;
  std::vector<Shape> argument_layouts;
  std::vector<const Shape*> argument_layout_pointers;
  LayoutCanonicalizationCallback layout_callback;
};

absl::Status ResolveXlaComputationLayouts(
    const XlaComputation& computation, CompileOptions& options,
    std::vector<const Shape*>& argument_layout_pointers) {
  const ExecutableBuildOptions& build_options =
      options.executable_build_options;
  const bool allow_auto_layout =
      build_options.has_debug_options() &&
      build_options.debug_options().xla_pjrt_allow_auto_layout_in_hlo();

  ABSL_RETURN_IF_ERROR(DetermineArgumentLayoutsFromCompileOptions(
      computation,
      [allow_auto_layout](Shape shape) -> absl::StatusOr<Shape> {
        if (allow_auto_layout && !shape.has_layout()) {
          return shape;
        }
        return LayoutUtil::GetWithDefaultLayout(shape);
      },
      options.argument_layouts, &options.executable_build_options,
      &argument_layout_pointers));

  ABSL_ASSIGN_OR_RETURN(std::vector<MemorySpaceColor> out_memory_spaces,
                   GetOutputMemoryKinds(computation));
  bool has_non_default_output_memory_space = false;
  for (MemorySpaceColor color : out_memory_spaces) {
    if (color != Layout::kDefaultMemorySpace) {
      has_non_default_output_memory_space = true;
      break;
    }
  }

  if (has_non_default_output_memory_space) {
    UpdateResultLayoutMemorySpaces(out_memory_spaces, computation, options);
  }
  return absl::OkStatus();
}

absl::StatusOr<MlirCompilationSetup> SetupMlirCompilation(
    MaybeOwningMlirModule& module, CompileOptions& options,
    const CpuTopologyDescription& topology) {
  MlirCompilationSetup setup;
  int module_id = HloModule::GetNextUniqueModuleId();
  ABSL_RETURN_IF_ERROR(pjrt::MaybeDumpCompileInputs(options, module.mlir_module(),
                                               topology, module_id));
  XlaComputation xla_computation;
  ExecutableBuildOptions& exec_build_options = options.executable_build_options;
  ABSL_RETURN_IF_ERROR(MlirToXlaComputation(
      module.mlir_module(), xla_computation,
      /*use_tuple_args=*/options.parameter_is_tupled_arguments,
      /*return_tuple=*/false, &exec_build_options,
      mlir::mhlo::getCpuChloToHighLevelMhloOptions()));
  xla_computation.mutable_proto()->set_pjrt_id(module_id);
  setup.computation = std::move(xla_computation);

  ABSL_ASSIGN_OR_RETURN(std::vector<MemorySpaceColor> arg_memory_spaces,
                   GetArgMemoryKinds(module.mlir_module()));
  ABSL_ASSIGN_OR_RETURN(std::vector<MemorySpaceColor> out_memory_spaces,
                   GetOutputMemoryKinds(module.mlir_module()));

  if (options.argument_layouts) {
    setup.delegate_to_xla_compile = true;
    return setup;
  }

  ABSL_ASSIGN_OR_RETURN(std::vector<LayoutMode> arg_layout_modes,
                   GetArgLayoutModes(module.mlir_module()));
  ABSL_ASSIGN_OR_RETURN(std::vector<LayoutMode> out_layout_modes,
                   GetOutputLayoutModes(module.mlir_module()));

  module = MaybeOwningMlirModule();

  ABSL_ASSIGN_OR_RETURN(
      auto arg_layouts_and_pointers,
      LayoutModesToXla(setup.computation, arg_layout_modes, out_layout_modes,
                       arg_memory_spaces, out_memory_spaces,
                       &LayoutUtil::GetWithDefaultLayout,
                       options.executable_build_options));
  setup.argument_layouts = std::move(arg_layouts_and_pointers.first);
  setup.argument_layout_pointers = std::move(arg_layouts_and_pointers.second);

  setup.layout_callback = [arg_layout_modes = std::move(arg_layout_modes),
                           out_layout_modes = std::move(out_layout_modes),
                           arg_memory_spaces = std::move(arg_memory_spaces),
                           out_memory_spaces = std::move(out_memory_spaces)](
                              const HloModule& hlo_module)
      -> absl::StatusOr<std::pair<std::vector<Shape>, Shape>> {
    XlaComputation temp_computation(XlaComputation(hlo_module.ToProto()));
    return LayoutModesToXlaShapes(
        temp_computation, arg_layout_modes, out_layout_modes, arg_memory_spaces,
        out_memory_spaces, &LayoutUtil::GetWithDefaultLayout);
  };

  return setup;
}

}  // namespace

absl::StatusOr<std::unique_ptr<PjRtClient>> GetPjRtCpuClient(
    CpuClientOptions options) {
  // Need at least CpuDeviceCount threads to launch one collective.
  int cpu_device_count = options.cpu_device_count.value_or(CpuDeviceCount());
  size_t num_threads = std::max(DefaultThreadPoolSize(), cpu_device_count);

  std::unique_ptr<CpuDeviceMemory::Allocator> allocator =
      options.allocator ? std::make_unique<CustomAllocator>(options.allocator)
                        : CpuDeviceMemory::MakeDefaultAllocator();

  std::unique_ptr<CpuTopologyDescription> topology = nullptr;
  if (!options.topology) {
    std::vector<CpuTopology::CpuDevice> cpu_topology_devices;
    cpu_topology_devices.reserve(cpu_device_count);
    for (int i = 0; i < cpu_device_count; ++i) {
      cpu_topology_devices.push_back(
          CpuTopology::CpuDevice{options.process_id, i});
    }

    topology = std::make_unique<CpuTopologyDescription>(
        xla::CpuPlatformId(), xla::CpuPlatformName(), xla::CpuPlatformVersion(),
        CpuTopology(cpu_topology_devices,
                    cpu::TargetMachineOptions(GetDebugOptionsFromFlags())),
        options.enable_swap_memory_space);
  } else {
    topology = std::make_unique<CpuTopologyDescription>(*options.topology);
    if (topology->cpu_topology().number_of_devices() != cpu_device_count) {
      return InvalidArgument(
          "Number of devices in topology (%d) does not match "
          "cpu_device_count (%d)",
          topology->cpu_topology().number_of_devices(), cpu_device_count);
    }
    if (topology->enable_swap_memory_space() !=
        options.enable_swap_memory_space) {
      return InvalidArgument(
          "enable_swap_memory_space in topology (%d) does not match "
          "CpuClientOptions (%d)",
          topology->enable_swap_memory_space(),
          options.enable_swap_memory_space);
    }
  }

  auto raw_client = std::make_unique<PjRtCpuRawClient>(
      std::move(allocator), std::move(options.collectives), num_threads,
      options.asynchronous, options.max_transpose_threads,
      std::move(options.customize_hlo_module_config), cpu_device_count,
      options.max_inflight_computations_per_device, options.intra_op_device);

  return CreatePjRtCpuClient(std::move(raw_client), std::move(topology),
                             options.process_id);
}

// An upper bound on the number of threads to use for intra-op parallelism. It
// is nearly impossible to utilize efficiently more than 256 threads for compute
// intensive operations that are supposed to run inside the intra-op threadpool.
static const size_t kMaxIntraOpThreads = 256;

static tsl::ThreadOptions GetThreadOptions() {
  tsl::ThreadOptions thread_options;
  // On Mac OS the default stack size is 512KiB, which is too small for some
  // BLAS and LAPACK functions (https://github.com/google/jax/issues/20428).
  // On Linux we also observed that 2MB wasn't enough to run some OpenBLAS
  // functions.
  thread_options.stack_size = 8 * 1024 * 1024;
  return thread_options;
}

absl::StatusOr<bool> PjRtCpuRawClient::PoisonExecution(
    LocalDeviceId local_device_id, int32_t launch_id, absl::Status error) {
  if (!(local_device_id >= 0 &&
        local_device_id < local_device_states_.size())) {
    return absl::InvalidArgumentError(absl::StrCat(
        "PjRtCpuRawClient: ", local_device_id, " is out of range: [0, ",
        local_device_states_.size(), ") for local devices"));
  }
  return local_device_states_[local_device_id.value()]
      ->async_execution_tracker()
      ->SetError(launch_id, std::move(error));
}

absl::Status PjRtCpuRawClient::TransferToInfeed(LocalDeviceId local_device_id,
                                                const LiteralSlice& literal) {
  return TransferLiteralToInfeedOnCpu(local_device_id.value(), literal);
}

absl::Status PjRtCpuRawClient::TransferFromOutfeed(
    LocalDeviceId local_device_id, MutableBorrowingLiteral literal) {
  return TransferLiteralFromOutfeedOnCpu(local_device_id.value(), literal);
}

PjRtCpuRawClient::LocalDeviceState* PjRtCpuRawClient::GetLocalDeviceState(
    LocalDeviceId local_device_id) {
  CHECK((local_device_id.value() < local_device_states_.size()) &&
        (local_device_id.value() >= 0))
      << "Local device id " << local_device_id << " not in range: [0, "
      << local_device_states_.size() << ")";
  return local_device_states_[local_device_id.value()].get();
}

static std::vector<std::unique_ptr<PjRtCpuRawClient::LocalDeviceState>>
MakeLocalDeviceStates(int cpu_device_count, int max_inflight_computations) {
  std::vector<std::unique_ptr<PjRtCpuRawClient::LocalDeviceState>> results;
  results.reserve(cpu_device_count);
  for (size_t i = 0; i < cpu_device_count; ++i) {
    results.push_back(std::make_unique<PjRtCpuRawClient::LocalDeviceState>(
        max_inflight_computations));
  }
  return results;
}

namespace {

class CpuHostMemoryAllocator final : public HostMemoryAllocator {
 public:
  explicit CpuHostMemoryAllocator(
      std::shared_ptr<CpuDeviceMemory::Allocator> allocator)
      : allocator_(std::move(allocator)) {}

  OwnedPtr Allocate(size_t size, const AllocateOptions& options) override {
    if (size == 0) {
      return nullptr;
    }
    absl::StatusOr<std::unique_ptr<CpuDeviceMemory::RawMemory>> raw =
        allocator_->Allocate(size, cpu::MinAlign());
    if (!raw.ok() || *raw == nullptr) {
      return nullptr;
    }
    CpuDeviceMemory::RawMemory* released = raw->release();
    uint8_t* ptr = static_cast<uint8_t*>(released->base());
    return OwnedPtr(ptr,
                    Deleter{
                        [](void*, void* arg) {
                          delete static_cast<CpuDeviceMemory::RawMemory*>(arg);
                        },
                        released,
                    });
  }

 private:
  // Underlying CPU memory allocator.
  std::shared_ptr<CpuDeviceMemory::Allocator> allocator_;
};

}  // namespace

PjRtCpuRawClient::PjRtCpuRawClient(
    std::shared_ptr<CpuDeviceMemory::Allocator> allocator,
    std::shared_ptr<cpu::CpuCollectives> collectives, size_t num_threads,
    bool asynchronous, int max_transpose_threads,
    std::function<void(HloModuleConfig&)> customize_hlo_module_config,
    int cpu_device_count, int max_inflight_computations,
    const Eigen::ThreadPoolDevice* intra_op_device)
    : local_device_states_(
          MakeLocalDeviceStates(cpu_device_count, max_inflight_computations)),
      allocator_(std::move(allocator)),
      host_memory_allocator_(
          std::make_unique<CpuHostMemoryAllocator>(allocator_)),
      c_host_memory_allocator_(
          WrapHostMemoryAllocator(host_memory_allocator_.get())),
      collectives_(std::move(collectives)),
      asynchronous_(asynchronous),
      max_transpose_threads_(max_transpose_threads),
      last_collective_launch_event_(
          tsl::MakeAvailableAsyncValueRef<CpuEvent>()),
      customize_hlo_module_config_(std::move(customize_hlo_module_config)),
      intraop_device_(intra_op_device),
      compile_thread_pool_(std::make_unique<tsl::thread::ThreadPool>(
          tsl::Env::Default(), GetThreadOptions(), "XLACompile", num_threads)),
      execute_work_runner_(std::make_unique<ThreadPoolAsyncWorkRunner>(
          tsl::Env::Default(), "XLAExecute", num_threads, GetThreadOptions())),
      async_work_runner_(std::make_unique<ThreadPoolAsyncWorkRunner>(
          tsl::Env::Default(), "XLAPjRtCpuClient", num_threads,
          GetThreadOptions())) {
  c_async_work_runner_ = WrapAsyncWorkRunner(async_work_runner_.get());
  if (intraop_device_ == nullptr) {
    eigen_intraop_pool_ = std::make_unique<tsl::thread::ThreadPool>(
        tsl::Env::Default(), GetThreadOptions(), "XLAEigen",
        std::min(num_threads, kMaxIntraOpThreads));
    eigen_intraop_device_ = std::make_unique<Eigen::ThreadPoolDevice>(
        eigen_intraop_pool_->AsEigenThreadPool(),
        eigen_intraop_pool_->NumThreads());
    intraop_device_ = eigen_intraop_device_.get();
  }
  CHECK(intraop_device_ != nullptr);
  if (intraop_device_->getPool() != nullptr) {
    dont_flush_eigen_intraop_pool_ =
        std::make_unique<DontFlushDenormalThreadPool>(
            intraop_device_->getPool());
    dont_flush_eigen_intraop_device_ =
        std::make_unique<Eigen::ThreadPoolDevice>(
            dont_flush_eigen_intraop_pool_.get(),
            intraop_device_->numThreads());
  }
}

PjRtCpuRawClient::~PjRtCpuRawClient() = default;

PjRtPluginAttributes GetDefaultCpuPluginAttributes() {
  PjRtPluginAttributes attrs;
  attrs.pjrt_c_api_major_version = 0;
  attrs.pjrt_c_api_minor_version = 0;
  attrs.attributes["serialize_with_sdy"] = true;
  attrs.attributes["allow_fallback_for_donation"] = true;
  // This is needed because CPU currently doesn't have per-device dispatching
  // threads for Execute() so two-phase launch can run into thread starvation.
  attrs.attributes["supports_two_phase_launch"] = false;
  // TODO(parkers): implement proper predetermined error support.
  attrs.attributes["supports_predetermined_error"] = false;
  return attrs;
}

std::unique_ptr<CommonPjRtClient> CreatePjRtCpuClient(
    std::unique_ptr<PjRtCpuRawClient> raw_client,
    std::shared_ptr<const CpuTopologyDescription> topology, int process_id) {
  auto client = std::make_unique<CommonPjRtClient>(
      xla::CpuPlatformId(), std::string(xla::CpuPlatformName()),
      std::string(xla::CpuPlatformVersion()), process_id, topology,
      std::move(raw_client), /*kv_store=*/nullptr,
      GetDefaultCpuPluginAttributes());

  std::vector<std::unique_ptr<PjRtDevice>> generic_devices;
  generic_devices.reserve(topology->cpu_topology().number_of_devices());
  std::vector<std::unique_ptr<PjRtMemorySpace>> memory_spaces;
  const bool enable_swap_memory_space = topology->enable_swap_memory_space();
  const int num_memory_spaces = enable_swap_memory_space ? 4 : 3;

  for (const auto& topology_device : topology->cpu_topology().devices()) {
    auto description = std::make_unique<CpuDeviceDescription>(
        topology_device.process_id, topology_device.local_device_id);
    auto device = std::make_unique<CommonPjRtDevice>(
        std::move(description), LocalDeviceId(topology_device.local_device_id),
        LocalChipId(topology_device.local_device_id),
        topology_device.process_id == process_id, client.get());
    if (device->IsAddressable()) {
      const int id = device->global_device_id().value();

      // The first attached memory space is returned as the default by
      // CommonPjRtDevice, so attach the device memory space first.
      auto cpu_device_memory_space = std::make_unique<CpuDeviceMemorySpace>(
          id * num_memory_spaces + 0, device.get());
      device->AttachMemorySpace(cpu_device_memory_space.get(),
                                /*is_default=*/true);
      memory_spaces.push_back(std::move(cpu_device_memory_space));

      auto pinned_memory_space = std::make_unique<PinnedHostMemorySpace>(
          id * num_memory_spaces + 1, device.get());
      device->AttachMemorySpace(pinned_memory_space.get());
      memory_spaces.push_back(std::move(pinned_memory_space));

      auto unpinned_memory_space = std::make_unique<UnpinnedHostMemorySpace>(
          id * num_memory_spaces + 2, device.get());
      device->AttachMemorySpace(unpinned_memory_space.get());
      memory_spaces.push_back(std::move(unpinned_memory_space));

      if (enable_swap_memory_space) {
        auto swap_memory_space = std::make_unique<SwapMemorySpace>(
            id * num_memory_spaces + 3, device.get());
        device->AttachMemorySpace(swap_memory_space.get());
        memory_spaces.push_back(std::move(swap_memory_space));
      }
    }
    generic_devices.push_back(std::move(device));
  }

  client->AttachDevices(std::move(generic_devices), std::move(memory_spaces));
  VLOG(1) << "CommonPjRtClient for CPU created.";
  return client;
}

// Find the root instruction of the entry computation.
static const InstructionValueSet& GetRootValueSet(
    const BufferAssignment& assignment, const HloModule& module) {
  return assignment.dataflow_analysis().GetInstructionValueSet(
      module.entry_computation()->root_instruction());
}

// Buffer table is indexed by buffer allocation indices. The output buffer is
// made up of a subset of those buffer allocations (for tuple, it includes tuple
// index table). This helper finds the buffer allocation indices in buffer
// assignment that make up for the output buffer. It is used by
// CreateResultShapedBuffer to reconstruct the output buffer from the buffer
// table allocated by MemoryForAllocation.
static absl::StatusOr<absl::InlinedVector<BufferAllocation::Index, 4>>
FindResultBufferAllocationIndex(const BufferAssignment& assignment,
                                const HloModule& module) {
  absl::InlinedVector<BufferAllocation::Index, 4> buffer_indices;
  const InstructionValueSet& root_value_set =
      GetRootValueSet(assignment, module);
  const Shape& result_shape = module.result_shape();
  if (!result_shape.IsTuple()) {
    // Find the buffer allocation that corresponds to the output buffer.
    const HloValueSet& sources = root_value_set.element({});
    // The points to set is unambiguous so the set should be a singleton.
    CHECK_EQ(1, sources.values().size());
    const HloValue* value_source = sources.values()[0];
    HloInstruction* src = value_source->instruction();
    ABSL_ASSIGN_OR_RETURN(const BufferAllocation::Slice slice,
                     assignment.GetUniqueSlice(src, value_source->index()));
    const BufferAllocation::Index buffer_index = slice.index();
    buffer_indices.push_back(buffer_index);
    return {std::move(buffer_indices)};
  }
  buffer_indices.reserve(result_shape.tuple_shapes().size());
  for (int i = 0; i < result_shape.tuple_shapes().size(); ++i) {
    // Find the buffer allocations that corresponds to the output tuple,
    // including the tuple index table.
    const HloValueSet& sources = root_value_set.element({i});
    // The points to set is unambiguous so the set should be a singleton.
    CHECK_EQ(1, sources.values().size());
    const HloValue* value_source = sources.values()[0];
    HloInstruction* src = value_source->instruction();
    ABSL_ASSIGN_OR_RETURN(const BufferAllocation::Slice slice,
                     assignment.GetUniqueSlice(src, value_source->index()));
    const BufferAllocation::Index buffer_index = slice.index();
    buffer_indices.push_back(buffer_index);
  }
  return {std::move(buffer_indices)};
}

absl::StatusOr<std::string> PjRtCpuExecutable::SerializeExecutable() const {
  cpu::CpuCompiler compiler;
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<CompiledModule> aot_result,
                   compiler.Export(cpu_executable_.get()));

  ABSL_ASSIGN_OR_RETURN(std::string serialized, aot_result->SerializeAsString());
  if (serialized.empty()) {
    return Internal(
        "PjRtCpuClient::SerializeExecutable proto serialization failed");
  }
  ExecutableAndOptionsProto proto;
  *proto.mutable_serialized_executable() = std::move(serialized);
  ABSL_ASSIGN_OR_RETURN(*proto.mutable_compile_options(),
                   compile_options_.ToProto());
  std::string serialized_proto;
  if (!tsl::SerializeToStringDeterministic(proto, &serialized_proto)) {
    return Internal(
        "PjRtCpuClient::SerializeExecutable proto serialization failed");
  }
  return serialized_proto;
}

absl::StatusOr<std::vector<std::vector<absl::string_view>>>
PjRtCpuExecutable::GetParameterMemoryKinds() const {
  std::vector<std::vector<absl::string_view>> out;
  std::vector<absl::string_view>& memory_kinds = out.emplace_back();
  memory_kinds.reserve(parameter_device_shapes_.size());
  for (const xla::Shape& s : parameter_device_shapes_) {
    ABSL_ASSIGN_OR_RETURN(int kind_id, topology_->GetMemorySpaceKindForShape(s));
    ABSL_ASSIGN_OR_RETURN(absl::string_view kind, topology_->KindIdToKind(kind_id));
    memory_kinds.push_back(kind);
  }
  return out;
}

absl::StatusOr<std::vector<std::vector<absl::string_view>>>
PjRtCpuExecutable::GetOutputMemoryKinds() const {
  std::vector<std::vector<absl::string_view>> out;
  std::vector<absl::string_view>& leaf_kinds = out.emplace_back();
  leaf_kinds.reserve(output_memory_space_kind_ids_.size());
  for (int kind_id : output_memory_space_kind_ids_) {
    ABSL_ASSIGN_OR_RETURN(absl::string_view kind, topology_->KindIdToKind(kind_id));
    leaf_kinds.push_back(kind);
  }
  return out;
}

/*static*/ absl::StatusOr<tsl::RCReference<PjRtCpuExecutable>>
PjRtCpuExecutable::Deserialize(riegeli::Any<riegeli::Reader*> reader,
                               const xla::CpuTopologyDescription& topology,
                               std::optional<CompileOptions>&& options) {
  ExecutableAndOptionsProto proto;
  ABSL_RETURN_IF_ERROR(riegeli::ParseMessage(reader.get(), proto));
  CompileOptions compile_options;
  if (options.has_value()) {
    compile_options = *std::move(options);
  } else {
    ABSL_ASSIGN_OR_RETURN(compile_options,
                     CompileOptions::FromProto(proto.compile_options()));
  }
  auto input_options = compile_options;
  // Load a CpuExecutable
  cpu::CpuCompiler compiler;
  std::string str = std::move(*proto.mutable_serialized_executable());
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<CompiledModule> aot_result,
                   compiler.LoadAotCompilationResult(str));
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Executable> executable,
                   std::move(*aot_result).LoadExecutable());

  // Set up other arguments for PjRtCpuLoadedExecutable
  // TODO(b/232263665): Remove duplicated code in DeserializeExecutable and
  // Compile.
  int num_replicas;
  int num_partitions;
  std::shared_ptr<DeviceAssignment> device_assignment;
  ABSL_RETURN_IF_ERROR(ParseDeviceAssignmentCompileOptions(
      compile_options.compile_portable_executable,
      &compile_options.executable_build_options,
      [&topology](int num_replicas, int num_partitions) {
        return topology.GetDefaultDeviceAssignment(
            0, num_replicas, std::nullopt, num_partitions, nullptr);
      },
      &num_replicas, &num_partitions, &device_assignment));

  auto cpu_executable_ptr =
      absl::down_cast<cpu::CpuExecutable*>(executable.get());

  // `result_buffer_indices` has the buffer allocation indices that make up the
  // output buffer (could be tuple).
  ABSL_ASSIGN_OR_RETURN(
      auto result_buffer_indices,
      FindResultBufferAllocationIndex(cpu_executable_ptr->buffer_assignment(),
                                      executable->module()));

  // Propagate env_option_overrides-> debug_options
  ABSL_RETURN_IF_ERROR(compile_options.ApplyAllOptionOverrides());
  // Override the debug_options() embedded in the module with those
  // explicitly passed in when deserializing. This allows options such as
  // --xla_dump_to to be changed.
  if (executable->has_module()) {
    ExecutableBuildOptions& build_options =
        compile_options.executable_build_options;
    DumpHloModuleIfEnabled(executable->module(), kAfterOptimizationsDumpName,
                           build_options.has_debug_options()
                               ? &build_options.debug_options()
                               : nullptr);
  }

  auto cpu_executable = tsl::MakeRef<PjRtCpuExecutable>(
      num_replicas, num_partitions, std::move(input_options),
      std::move(executable), std::move(result_buffer_indices), nullptr,
      topology);
  return cpu_executable;
}

tsl::AsyncValueRef<PjRtExecutable> PjRtCpuRawClient::ToAsyncExecutable(
    PjRtExecutableRef executable) const {
  return ToAsyncExecutableForType<PjRtCpuExecutable>(std::move(executable),
                                                     "PjRtCpuExecutable");
}

std::pair<tsl::AsyncValueRef<PjRtExecutable>,
          PjRtRawClient::PjRtFulfillAsyncExecutableCallback>
PjRtCpuRawClient::CreateLinkedExecutablePromise() const {
  return CreateLinkedExecutablePromiseForType<PjRtCpuExecutable>();
}

static absl::StatusOr<std::unique_ptr<xla::Executable>> JitCompile(
    std::unique_ptr<HloModule> hlo_module,
    const ExecutableBuildOptions& build_options,
    const ExecutionOptions& execution_options,
    const xla::Compiler::CompileOptions& compile_options) {
  VLOG(3) << "Unoptimized HLO module: " << hlo_module->ToString();
  static constexpr char kBeforeOptimizationsDumpName[] = "before_optimizations";
  DumpHloModuleIfEnabled(*hlo_module, kBeforeOptimizationsDumpName);

  // RunHloPasses and RunBackend both look at the LLVM command line options.
  auto llvm_options = llvm_ir::ExtractXlaBackendExtraOptions(
      hlo_module->config().debug_options().xla_backend_extra_options());
  llvm_ir::LLVMCommandLineOptionsLock llvm_lock(llvm_options);

  // Run Hlo Passes
  cpu::CpuCompiler compiler;
  if (!build_options.run_backend_only()) {
    ABSL_ASSIGN_OR_RETURN(hlo_module, compiler.RunHloPasses(std::move(hlo_module),
                                                       /*stream_exec=*/nullptr,
                                                       compile_options));
  }

  // Run backend.
  return compiler.RunBackend(std::move(hlo_module), /*stream_exec=*/nullptr,
                             compile_options);
}

static absl::StatusOr<std::unique_ptr<xla::Executable>> CompileAheadOfTime(
    std::unique_ptr<HloModule> hlo_module,
    const ExecutableBuildOptions& build_options,
    const ExecutionOptions& execution_options,
    const xla::AotCompilationOptions& compile_options) {
  cpu::CpuCompiler compiler;
  // TODO (basioli): honor build_options.run_backend_only() for AOT.
  // Compile AOT.
  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::unique_ptr<CompiledModule>> aot_results,
      compiler.CompileAheadOfTime(std::move(hlo_module), compile_options));

  if (aot_results.size() != 1) {
    return Internal("Expected 1 AOT compilation result, got %d.",
                    aot_results.size());
  }

  // Technically not needed, but it makes sense so that we know serialization
  // and deserialization works.
  ABSL_ASSIGN_OR_RETURN(std::string serialized_aot_result,
                   aot_results[0]->SerializeAsString());
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<CompiledModule> aot_result,
                   compiler.LoadAotCompilationResult(serialized_aot_result));

  return std::move(*aot_result).LoadExecutable();
}

absl::StatusOr<tsl::RCReference<PjRtCpuExecutable>> PjRtCpuRawClient::Compile(
    MaybeOwningMlirModule module, const CpuTopologyDescription& topology,
    int process_index, CompileOptions&& options) {
  if (!dynamic_cast<const CpuTopologyDescription*>(&topology)) {
    return absl::InvalidArgumentError(
        "Provided topology must be a CpuTopologyDescription");
  }
  ABSL_ASSIGN_OR_RETURN(
      MlirCompilationSetup setup,
      SetupMlirCompilation(
          module, options,
          absl::down_cast<const CpuTopologyDescription&>(topology)));
  if (setup.delegate_to_xla_compile) {
    return Compile(setup.computation, topology, process_index,
                   std::move(options));
  }
  return CompileInternal(setup.computation, setup.argument_layout_pointers,
                         setup.layout_callback, std::move(options), topology,
                         process_index,
                         /*aot_options=*/nullptr);
}

absl::StatusOr<tsl::RCReference<PjRtCpuExecutable>> PjRtCpuRawClient::Compile(
    const XlaComputation& computation, const CpuTopologyDescription& topology,
    int process_index, CompileOptions&& options) {
  std::vector<const Shape*> argument_layout_pointers;
  ABSL_RETURN_IF_ERROR(ResolveXlaComputationLayouts(computation, options,
                                               argument_layout_pointers));
  return CompileInternal(computation, argument_layout_pointers,
                         /*layout_canonicalization_callback=*/nullptr,
                         std::move(options), topology, process_index);
}

absl::StatusOr<PjRtExecutableRef> PjRtCpuRawClient::CompileAheadOfTime(
    const XlaComputation& computation, CompileOptions options,
    const CpuTopologyDescription& topology, int process_index,
    const AotCompilationOptions& aot_options) {
  std::vector<const Shape*> argument_layout_pointers;
  ABSL_RETURN_IF_ERROR(ResolveXlaComputationLayouts(computation, options,
                                               argument_layout_pointers));
  return CompileInternal(computation, argument_layout_pointers,
                         /*layout_canonicalization_callback=*/nullptr,
                         std::move(options), topology, process_index,
                         &aot_options);
}

struct CpuCompilationParams {
  LayoutCanonicalizationCallback layout_canonicalization_callback = nullptr;
  std::optional<int> num_threads = std::nullopt;
  tsl::thread::ThreadPool* compile_thread_pool = nullptr;
  const AotCompilationOptions* absl_nullable aot_options = nullptr;
  int process_index = 0;
  bool collectives_exists = false;
  std::function<void(HloModuleConfig&)> customize_hlo_module_config = nullptr;
};

absl::StatusOr<tsl::RCReference<PjRtCpuExecutable>>
CompileCpuExecutableInternal(
    const XlaComputation& computation,
    const std::vector<const Shape*>& argument_layout_pointers,
    const CpuTopologyDescription& topology, CompileOptions&& options,
    CpuCompilationParams params) {
  tsl::profiler::TraceMe traceme("CompileCpuExecutable");
  ABSL_RETURN_IF_ERROR(options.ApplyAllOptionOverrides());

  if (params.layout_canonicalization_callback) {
    options.executable_build_options.set_layout_canonicalization_callback(
        params.layout_canonicalization_callback);
  }

  int num_replicas;
  int num_partitions;
  std::shared_ptr<DeviceAssignment> device_assignment;
  ABSL_RETURN_IF_ERROR(ParseDeviceAssignmentCompileOptions(
      options.compile_portable_executable, &options.executable_build_options,
      [&topology](int num_replicas, int num_partitions) {
        return topology.GetDefaultDeviceAssignment(
            0, num_replicas, std::nullopt, num_partitions, nullptr);
      },
      &num_replicas, &num_partitions, &device_assignment));

  if (!params.collectives_exists && device_assignment) {
    for (int replica = 0; replica < device_assignment->replica_count();
         ++replica) {
      for (int computation = 0;
           computation < device_assignment->computation_count();
           ++computation) {
        GlobalDeviceId id((*device_assignment)(replica, computation));
        if (UnpackCpuProcessIndex(id) != params.process_index) {
          return absl::InvalidArgumentError(
              "Multiprocess computations aren't implemented on the CPU "
              "backend.");
        }
      }
    }
  }

  ExecutableBuildOptions& build_options = options.executable_build_options;
  if (device_assignment != nullptr && build_options.device_ordinal() < 0) {
    if (auto ordinal =
            GetCpuDeviceOrdinal(*device_assignment, params.process_index)) {
      build_options.set_device_ordinal(*ordinal);
    }
  }

  ABSL_ASSIGN_OR_RETURN(ProgramShape program_shape, computation.GetProgramShape());
  std::unique_ptr<Executable> cpu_executable;
  ExecutionOptions execution_options =
      CreateExecutionOptions(build_options, &program_shape);
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<HloModuleConfig> hlo_module_config,
      CreateModuleConfig(program_shape, argument_layout_pointers,
                         &execution_options, execution_options.num_replicas(),
                         params.num_threads, params.aot_options));

  if (params.customize_hlo_module_config) {
    params.customize_hlo_module_config(*hlo_module_config);
  }

  const xla::HloModuleProto& hlo_module_proto = computation.proto();
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<HloModule> hlo_module,
      xla::HloModule::CreateFromProto(hlo_module_proto, *hlo_module_config));

  if (params.aot_options) {
    ABSL_ASSIGN_OR_RETURN(
        cpu_executable,
        CompileAheadOfTime(std::move(hlo_module), build_options,
                           execution_options, *params.aot_options));
  } else {
    // Prioritize user-specified compile thread pool over the default parameter
    tsl::thread::ThreadPool* thread_pool = build_options.compile_thread_pool();
    if (!thread_pool) {
      thread_pool = params.compile_thread_pool;
    }
    xla::Compiler::CompileOptions compile_options{
        build_options.device_allocator(), thread_pool,
        build_options.layout_canonicalization_callback()};
    const cpu::TargetMachineOptions& target_machine_options =
        topology.cpu_topology().target_machine_options();
    compile_options.cpu_target_config.emplace(target_machine_options);

    ABSL_ASSIGN_OR_RETURN(cpu_executable,
                     JitCompile(std::move(hlo_module), build_options,
                                execution_options, compile_options));
  }

  auto cpu_executable_ptr =
      absl::down_cast<cpu::CpuExecutable*>(cpu_executable.get());
  ABSL_ASSIGN_OR_RETURN(
      auto result_buffer_indices,
      FindResultBufferAllocationIndex(cpu_executable_ptr->buffer_assignment(),
                                      cpu_executable->module()));

  std::unique_ptr<HloModule> unoptimized_hlo_module = nullptr;
  const bool xla_dump_hlo_unoptimized_snapshots =
      options.executable_build_options.has_debug_options() &&
      options.executable_build_options.debug_options()
          .xla_dump_hlo_unoptimized_snapshots();
  if (xla_dump_hlo_unoptimized_snapshots) {
    ABSL_ASSIGN_OR_RETURN(
        unoptimized_hlo_module,
        HloModule::CreateFromProto(computation.proto(),
                                   cpu_executable->module().config()));
  }

  options.executable_build_options.set_layout_canonicalization_callback(
      nullptr);
  auto executable = tsl::MakeRef<PjRtCpuExecutable>(
      num_replicas, num_partitions, std::move(options),
      std::move(cpu_executable), std::move(result_buffer_indices),
      std::move(unoptimized_hlo_module), topology);

  return executable;
}

static absl::StatusOr<tsl::RCReference<PjRtCpuExecutable>>
CompileCpuExecutableWithParams(
    const XlaComputation& computation,
    const std::vector<const Shape*>& argument_layout_pointers,
    CompileOptions&& options, const CpuTopologyDescription& topology,
    std::function<void(HloModuleConfig&)> customize_hlo_module_config,
    LayoutCanonicalizationCallback layout_canonicalization_callback) {
  CpuCompilationParams params;
  params.layout_canonicalization_callback =
      std::move(layout_canonicalization_callback);
  params.collectives_exists = true;
  params.customize_hlo_module_config = std::move(customize_hlo_module_config);

  return CompileCpuExecutableInternal(computation, argument_layout_pointers,
                                      topology, std::move(options),
                                      std::move(params));
}

absl::StatusOr<tsl::RCReference<PjRtCpuExecutable>> CompileCpuExecutable(
    const XlaComputation& computation, CompileOptions&& options,
    const CpuTopologyDescription& topology,
    std::function<void(HloModuleConfig&)> customize_hlo_module_config) {
  std::vector<const Shape*> argument_layout_pointers;
  ABSL_RETURN_IF_ERROR(ResolveXlaComputationLayouts(computation, options,
                                               argument_layout_pointers));
  return CompileCpuExecutableWithParams(
      computation, argument_layout_pointers, std::move(options), topology,
      std::move(customize_hlo_module_config),
      /*layout_canonicalization_callback=*/nullptr);
}

absl::StatusOr<tsl::RCReference<PjRtCpuExecutable>> CompileCpuExecutable(
    MaybeOwningMlirModule module, CompileOptions&& options,
    const CpuTopologyDescription& topology,
    std::function<void(HloModuleConfig&)> customize_hlo_module_config) {
  ABSL_ASSIGN_OR_RETURN(MlirCompilationSetup setup,
                   SetupMlirCompilation(module, options, topology));
  if (setup.delegate_to_xla_compile) {
    return CompileCpuExecutable(std::move(setup.computation),
                                std::move(options), topology,
                                std::move(customize_hlo_module_config));
  }
  return CompileCpuExecutableWithParams(
      std::move(setup.computation), std::move(setup.argument_layout_pointers),
      std::move(options), topology, std::move(customize_hlo_module_config),
      std::move(setup.layout_callback));
}

absl::StatusOr<tsl::RCReference<PjRtCpuExecutable>>
PjRtCpuRawClient::CompileInternal(
    const XlaComputation& computation,
    const std::vector<const Shape*>& argument_layout_pointers,
    LayoutCanonicalizationCallback layout_canonicalization_callback,
    CompileOptions&& options, const CpuTopologyDescription& topology,
    int process_index, const AotCompilationOptions* absl_nullable aot_options) {
  std::optional<int> num_threads = std::nullopt;
  if (eigen_intraop_device() != nullptr) {
    num_threads = eigen_intraop_device()->numThreads();
  }
  CpuCompilationParams params;
  params.layout_canonicalization_callback =
      std::move(layout_canonicalization_callback);
  params.num_threads = num_threads;
  params.compile_thread_pool = compile_thread_pool_.get();
  params.aot_options = aot_options;
  params.process_index = process_index;
  params.collectives_exists = (collectives() != nullptr);
  params.customize_hlo_module_config = customize_hlo_module_config();

  return CompileCpuExecutableInternal(computation, argument_layout_pointers,
                                      topology, std::move(options),
                                      std::move(params));
}

absl::StatusOr<PjRtDeviceEventRef> PjRtCpuRawClient::CreateDeviceEvent(
    LocalDeviceId local_device_id, int memory_kind_id,
    Future<void> dependency) {
  return ToCpuEvent(std::move(dependency));
}

absl::StatusOr<CompiledMemoryStats> PjRtCpuExecutable::GetCompiledMemoryStats()
    const {
  const auto& buffer_assignment = cpu_executable_->buffer_assignment();
  auto proto = buffer_assignment.ToProto();

  CompiledMemoryStats memory_stats = CompiledMemoryStats();
  memory_stats.generated_code_size_in_bytes = SizeOfGeneratedCodeInBytes();
  memory_stats.serialized_buffer_assignment = proto.SerializeAsString();
  memory_stats.PopulateBufferStatsFromAllocations(
      cpu_executable_->GetAllocations(), &buffer_assignment);
  HloModuleProto hlo_module_proto = cpu_executable_->module().ToProto();
  ABSL_ASSIGN_OR_RETURN(auto peak_memories,
                   ComputePeakMemorySizes(proto, hlo_module_proto));
  memory_stats.peak_memory_in_bytes = peak_memories.padded;
  memory_stats.peak_unpadded_heap_bytes = peak_memories.unpadded;
  memory_stats.total_allocation_bytes =
      ComputeTotalAllocationBytes(proto, /*memory_color=*/0);
  memory_stats.indefinite_allocations =
      ComputeIndefiniteAllocationsInBytes(proto, /*memory_color=*/0);
  return memory_stats;
}

absl::StatusOr<std::pair<PjRtDeviceEventPromiseRef, PjRtDeviceEventRef>>
PjRtCpuRawClient::CreateLinkedEventPromise(LocalDeviceId local_device_id,
                                           int memory_kind_id,
                                           absl::string_view debug_info) {
  auto definition_event_promise = tsl::MakeIndirectAsyncValue();
  auto definition_event = PjRtDeviceEventRef(
      tsl::AsyncValueRef<CpuEvent>(definition_event_promise));
  auto promise = tsl::MakeRef<CpuTrackedDeviceEventPromise>(
      std::move(definition_event_promise));
  return std::pair<PjRtDeviceEventPromiseRef, PjRtDeviceEventRef>(
      PjRtDeviceEventPromiseRef(std::move(promise)),
      std::move(definition_event));
}

namespace {

absl::Status ValidateCpuSwapMemorySpace(const PJRT_Memory* memory_space,
                                        size_t num_local_devices) {
  if (memory_space->local_device_id < 0 ||
      memory_space->local_device_id >= num_local_devices) {
    return InvalidArgument("Invalid local_device_id %d for swap memory space.",
                           memory_space->local_device_id);
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<PjRtRawBufferRef> PjRtCpuRawClient::ImportForeignMemory(
    PJRT_Memory* memory_space, void* device_ptr, size_t size,
    PjRtOnceCallbackRef on_delete_callback, bool is_mutable) {
  if (memory_space->memory_kind_id == SwapMemorySpace::kKindId) {
    return absl::UnimplementedError(
        "ImportForeignMemory is not supported for swap memory space.");
  }
  return CpuRawBuffer::ImportForeignMemory(
      device_ptr, ToAnyInvocable(std::move(on_delete_callback)), size,
      memory_space, is_mutable, async_work_runner());
}

absl::StatusOr<PjRtRawBufferRef> PjRtCpuRawClient::AllocateRawBuffer(
    PJRT_Memory* memory_space, size_t on_device_bytes_count, bool retry_on_oom,
    PjRtDeviceEventRef allocate_after) {
  CHECK(!allocate_after)
      << "allocate_after is not supported for PjRtCpuRawClient.";
  if (memory_space->memory_kind_id == SwapMemorySpace::kKindId) {
    ABSL_RETURN_IF_ERROR(
        ValidateCpuSwapMemorySpace(memory_space, local_device_states_.size()));
    return SwapRawBuffer::Allocate(this, memory_space, on_device_bytes_count);
  }
  return xla::CpuRawBuffer::Allocate(memory_space, on_device_bytes_count,
                                     async_work_runner(), *allocator_);
}

absl::StatusOr<PjRtRawBufferRef> PjRtCpuRawClient::AllocateRawBufferForExecute(
    PJRT_Memory* memory_space, size_t on_device_bytes_count,
    bool retry_on_oom) {
  if (memory_space->memory_kind_id == SwapMemorySpace::kKindId) {
    return InvalidArgument(
        "Cannot allocate swap memory space buffer for execution.");
  }
  return tsl::MakeRef<CpuRawBuffer>(memory_space,
                                    CpuDeviceMemory::CreateDelayedMemory(),
                                    on_device_bytes_count,
                                    /*is_mutable=*/true, async_work_runner());
}

absl::StatusOr<
    std::pair<PjRtRawBufferRef, PjRtFulfillAliasRawBufferCallbackRef>>
PjRtCpuRawClient::CreateRawBufferChannel(PJRT_Memory* memory_space,
                                         size_t on_device_bytes_count) {
  if (memory_space->memory_kind_id == SwapMemorySpace::kKindId) {
    return absl::InvalidArgumentError(
        "CreateRawBufferChannel is not supported for swap memory space.");
  }
  auto buffer_promise = tsl::MakeIndirectAsyncValue();
  auto raw_buffer = tsl::MakeRef<CpuRawBuffer>(
      memory_space, tsl::AsyncValueRef<CpuDeviceMemory>(buffer_promise),
      on_device_bytes_count, /*is_mutable=*/true, async_work_runner());

  auto buffer_promise_cb =
      [buffer_promise = std::move(buffer_promise), memory_space](
          absl::StatusOr<PjRtRawBufferRef> raw_buffer) -> absl::Status {
    if (!raw_buffer.ok()) {
      buffer_promise->SetError(raw_buffer.status());
      return raw_buffer.status();
    }
    if (memory_space != (*raw_buffer)->c_memory_space()) {
      auto status = absl::InvalidArgumentError(absl::StrFormat(
          "Memory space mismatch when forwarding raw buffers: %p vs %p",
          memory_space, (*raw_buffer)->c_memory_space()));
      buffer_promise->SetError(status);
      return status;
    }
    auto* cpp_buf = raw_buffer->get()->down_cast<CpuRawBuffer>();
    if (cpp_buf == nullptr) {
      auto status = absl::InvalidArgumentError("Not a CPU raw buffer");
      buffer_promise->SetError(status);
      return status;
    }
    buffer_promise->ForwardTo(cpp_buf->buffer().CopyRCRef());
    return absl::OkStatus();
  };

  return std::make_pair(
      std::move(raw_buffer),
      MakeFulfillAliasRawBufferCallback(std::move(buffer_promise_cb)));
}

PjRtCpuExecutable::PjRtCpuExecutable(
    int num_replicas, int num_partitions, CompileOptions compile_options,
    std::unique_ptr<Executable> cpu_executable,
    absl::InlinedVector<BufferAllocation::Index, 4> result_buffer_indices,
    std::unique_ptr<HloModule> unoptimized_hlo_module,
    const CpuTopologyDescription& topology)
    : num_replicas_(num_replicas),
      num_partitions_(num_partitions),
      compile_options_(std::move(compile_options)),
      cpu_executable_(
          absl::down_cast<cpu::CpuExecutable*>(cpu_executable.release())),
      parameter_device_shapes_(GetParameterShapes(
          cpu_executable_->module().entry_computation_layout())),
      result_buffer_indices_(std::move(result_buffer_indices)),
      unoptimized_hlo_module_(std::move(unoptimized_hlo_module)),
      topology_(&topology) {
  auto hlo_cost_analysis =
      std::make_unique<HloCostAnalysis>(cpu::CpuExecutable::ShapeSizeBytes);
  CHECK_OK(cpu_executable_->module().entry_computation()->Accept(
      hlo_cost_analysis.get()));
  // Cache to avoid std::map lookup in flop_count() on critical path. The magic
  // constant 1000 is determined by correlating computation with flop estimate.
  // It is a crude heuristic to find computation less than the thread context
  // switch time (~5us).
  cheap_computation_ = hlo_cost_analysis->flop_count() < 1000;

  output_memory_space_kind_ids_.reserve(result_buffer_indices_.size());

  auto result_shape = cpu_executable_->result_shape();
  absl::Span<const xla::Shape> shapes =
      result_shape.IsTuple()
          ? absl::Span<const xla::Shape>(result_shape.tuple_shapes())
          : absl::Span<const xla::Shape>(&result_shape, 1);
  for (const xla::Shape& s : shapes) {
    auto kind_id_or = topology_->GetMemorySpaceKindForShape(s);
    if (kind_id_or.ok()) {
      output_memory_space_kind_ids_.push_back(*kind_id_or);
    } else {
      output_memory_space_kind_ids_.push_back(CpuDeviceMemorySpace::kKindId);
    }
  }
  output_indices_.resize(
      cpu_executable_->buffer_assignment().Allocations().size(), -1);
  for (int i = 0; i < result_buffer_indices_.size(); ++i) {
    CHECK_LT(result_buffer_indices_[i], output_indices_.size());
    CHECK_EQ(output_indices_[result_buffer_indices_[i]], -1)
        << "Unexpected duplicate.";
    output_indices_[result_buffer_indices_[i]] = i;
  }

  // Ensure output_memory_space_kind_ids_ is at least as large as the number of
  // output leaves. Must be done before the early return for parameterless
  // computations (e.g. iota).
  int expected_outputs =
      ShapeUtil::GetLeafCount(cpu_executable_->result_shape());
  if (output_memory_space_kind_ids_.size() < expected_outputs) {
    output_memory_space_kind_ids_.resize(expected_outputs,
                                         CpuDeviceMemorySpace::kKindId);
  }

  fingerprint_ = cpu_executable_->module().GetFingerprint128();

  const auto& computation_layout =
      cpu_executable_->module().entry_computation_layout();
  if (computation_layout.parameter_count() == 0) {
    return;
  }
  // Assume compiled program expects either many non-tupled arguments or a
  // singled tupled argument. Nested tuple is not yet supported.
  if (computation_layout.parameter_count() > 1 ||
      !computation_layout.parameter_shape(0).IsTuple()) {
    input_buffer_sizes_in_bytes_.reserve(computation_layout.parameter_count());
    for (int i = 0; i < computation_layout.parameter_count(); ++i) {
      input_buffer_sizes_in_bytes_.push_back(
          PjRtShapeAndMetadataTransferRequirements::Get(
              computation_layout.parameter_shape(i),
              PjRtDynamicShapeKind::kSuffix)
              .size);
    }
  } else {
    input_buffer_sizes_in_bytes_.reserve(
        computation_layout.parameter_shape(0).tuple_shapes().size());
    for (int i = 0;
         i < computation_layout.parameter_shape(0).tuple_shapes().size(); ++i) {
      input_buffer_sizes_in_bytes_.push_back(
          PjRtShapeAndMetadataTransferRequirements::Get(
              computation_layout.parameter_shape(0).tuple_shapes(i),
              PjRtDynamicShapeKind::kSuffix)
              .size);
    }
  }
}

namespace {

// Some helper structs to support delayed memory allocation.

struct BufferAlloc {
  // All data members should have the same size.
  absl::InlinedVector<tsl::AsyncValueRef<CpuDeviceMemory>, 4> buffers;
  absl::InlinedVector<size_t, 4> allocation_sizes;

  void Allocate(const CpuDeviceMemory::Allocator& allocator) {
    for (int i = 0; i < buffers.size(); ++i) {
      auto status = CpuDeviceMemory::AllocateInto(
          allocation_sizes[i], buffers[i].AsPtr(), allocator);
      if (!status.ok()) {
        buffers[i].SetError(status);
        return;
      }
      ABSL_ANNOTATE_MEMORY_IS_INITIALIZED(buffers[i]->untyped_data(),
                                          allocation_sizes[i]);
    }
  }
};

struct BufferAllocAndCopy {
  // All data members should have the same size.
  absl::InlinedVector<tsl::AsyncValueRef<CpuDeviceMemory>, 4> src_buffers;
  absl::InlinedVector<tsl::AsyncValueRef<CpuDeviceMemory>, 4> dst_buffers;
  absl::InlinedVector<size_t, 4> allocation_sizes;

  void AllocateAndCopy(const CpuDeviceMemory::Allocator& allocator) {
    for (int i = 0; i < src_buffers.size(); ++i) {
      auto status = CpuDeviceMemory::AllocateInto(
          allocation_sizes[i], dst_buffers[i].AsPtr(), allocator);
      if (!status.ok()) {
        dst_buffers[i].SetError(status);
        return;
      }
      CHECK(src_buffers[i].IsConcrete());
      std::memcpy(dst_buffers[i]->untyped_data(),
                  src_buffers[i]->untyped_data(), allocation_sizes[i]);
    }
  }
};

}  // namespace

// The following few helpers are adapted from XLA:CPU to create a buffer table
// and assemble the buffer pointers in order to call into CpuExecutable.
static absl::StatusOr<tsl::AsyncValueRef<CpuDeviceMemory>> MemoryForAllocation(
    const BufferAllocation& allocation,
    absl::Span<const cpu::ConstantAllocation> constants,
    absl::Span<const PjRtRawBufferRef> input_buffers, BufferAlloc& buffer_alloc,
    BufferAllocAndCopy& buffer_alloc_and_copy,
    const tsl::AsyncValueRef<CpuDeviceMemory>& tuple_index_table,
    const PjRtRawBufferRef& allocated_output) {
  auto buffer_or_default = [&]() -> tsl::AsyncValueRef<CpuDeviceMemory> {
    if (allocated_output) {
      return allocated_output->down_cast<CpuRawBuffer>()->buffer();
    }
    return CpuDeviceMemory::CreateDelayedMemory();
  };
  if (allocation.is_entry_computation_parameter()) {
    CpuRawBuffer* arg = nullptr;
    if (tuple_index_table) {
      if (allocation.param_shape_index().empty()) {
        return tuple_index_table;
      }
      if (allocation.param_shape_index().size() == 1) {
        arg = input_buffers[allocation.param_shape_index()[0]]
                  ->down_cast<CpuRawBuffer>();
      } else {
        return absl::InvalidArgumentError(absl::StrCat(
            "Nested tuples are not supported for argument: ",
            allocation.parameter_number(),
            " at shape index:", allocation.param_shape_index().ToString()));
      }
    } else if (!allocation.param_shape_index().empty()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Nested tuples are not supported for argument: ",
          allocation.parameter_number(),
          " at shape index:", allocation.param_shape_index().ToString()));
    } else {
      arg = input_buffers[allocation.parameter_number()]
                ->down_cast<CpuRawBuffer>();
    }
    if (allocated_output) {
      if (arg != allocated_output->down_cast<CpuRawBuffer>()) {
        auto copy = allocated_output->down_cast<CpuRawBuffer>()->buffer();
        buffer_alloc_and_copy.src_buffers.push_back(arg->buffer());
        buffer_alloc_and_copy.dst_buffers.push_back(copy);
        buffer_alloc_and_copy.allocation_sizes.push_back(allocation.size());
        return copy;
      }
      return allocated_output->down_cast<CpuRawBuffer>()->buffer();
    }
    return arg->buffer();
  }
  if (allocation.is_constant() && allocation.index() < constants.size()) {
    se::DeviceAddressBase constant =
        constants[allocation.index()].AsDeviceAddress();
    return CpuDeviceMemory::CreateConstantMemory(constant.opaque(),
                                                 constant.size());
  }
  if (allocation.is_constant() || allocation.is_thread_local()) {
    return CpuDeviceMemory::CreateConstantMemory(nullptr, 0);
  }

  // Output and temporary buffer.
  auto out = buffer_or_default();

  buffer_alloc.buffers.push_back(out);
  buffer_alloc.allocation_sizes.push_back(allocation.size());

  return out;
}

static absl::StatusOr<std::vector<tsl::AsyncValueRef<CpuDeviceMemory>>>
CreateBufferTable(const BufferAssignment& assignment,
                  absl::Span<const cpu::ConstantAllocation> constants,
                  absl::Span<const PjRtRawBufferRef> input_buffers,
                  BufferAlloc& buffer_alloc,
                  BufferAllocAndCopy& buffer_alloc_and_copy,
                  const tsl::AsyncValueRef<CpuDeviceMemory>& tuple_index_table,
                  const absl::Span<const PjRtRawBufferRef> output_buffers,
                  absl::Span<const int64_t> output_indices) {
  std::vector<tsl::AsyncValueRef<CpuDeviceMemory>> buffer_table(
      assignment.Allocations().size());
  PjRtRawBufferRef null_output;
  for (BufferAllocation::Index i = 0; i < buffer_table.size(); ++i) {
    const BufferAllocation& allocation = assignment.GetAllocation(i);
    int64_t out_index = output_indices[i];
    ABSL_ASSIGN_OR_RETURN(
        buffer_table[i],
        MemoryForAllocation(
            allocation, constants, input_buffers, buffer_alloc,
            buffer_alloc_and_copy, tuple_index_table,
            out_index != -1 ? output_buffers[out_index] : null_output));
  }

  return std::move(buffer_table);
}

absl::StatusOr<PjRtExecutableLoadStateRef> PjRtCpuRawClient::MakeLoadState(
    const LoadOptions& load_options) {
  return tsl::MakeRef<CpuExecutableLoadState>(this);
}

absl::StatusOr<std::shared_ptr<const DeviceAssignment>>
CpuExecutableLoadState::GetDeviceAssignment(PjRtExecutable* pjrt_executable,
                                            int process_index) {
  absl::MutexLock lock(mu_);
  if (device_assignment_.has_value()) {
    return *device_assignment_;
  }
  auto* executable = pjrt_executable->down_cast<PjRtCpuExecutable>();
  CompileOptions compile_options = executable->compile_options();
  ABSL_RETURN_IF_ERROR(compile_options.ApplyAllOptionOverrides());

  int num_replicas;
  int num_partitions;
  std::shared_ptr<DeviceAssignment> device_assignment;
  ABSL_RETURN_IF_ERROR(ParseDeviceAssignmentCompileOptions(
      compile_options.compile_portable_executable,
      &compile_options.executable_build_options,
      [executable, process_index](int num_replicas, int num_partitions) {
        return executable->topology_->GetDefaultDeviceAssignment(
            process_index, num_replicas, std::nullopt, num_partitions, nullptr);
      },
      &num_replicas, &num_partitions, &device_assignment));
  device_assignment_ = std::move(device_assignment);
  return *device_assignment_;
}

absl::StatusOr<std::unique_ptr<PjRtRawLoadedExecutable>>
CpuExecutableLoadState::LoadRawExecutable(
    tsl::AsyncValueRef<PjRtExecutable> executable,
    const ExecuteOptions& options, size_t host_callback_idx, xla::RunId run_id,
    DeviceAndAssignment device_and_assign, int attempt) {
  auto result = std::make_unique<CpuPjRtRawLoadedExecutable>(run_id);
  result->executable_ = executable.get().down_cast<PjRtCpuExecutable>();
  result->raw_client_ = raw_client_;
  result->logical_device_id_ = {device_and_assign.replica,
                                device_and_assign.partition};
  ABSL_ASSIGN_OR_RETURN(
      std::shared_ptr<const DeviceAssignment> device_assignment,
      GetDeviceAssignment(&executable.get(), device_and_assign.process_index));
  if (device_assignment == nullptr) {
    auto single_device_assignment = std::make_shared<DeviceAssignment>(1, 1);
    (*single_device_assignment)(0, 0) =
        device_and_assign.global_device_id.value();
    device_assignment = std::move(single_device_assignment);
    result->logical_device_id_ = {0, 0};
  }
  int num_addressable_devices = 0;
  for (int r = 0; r < device_assignment->replica_count(); ++r) {
    for (int p = 0; p < device_assignment->computation_count(); ++p) {
      GlobalDeviceId device_id((*device_assignment)(r, p));
      if (UnpackCpuProcessIndex(device_id) == device_and_assign.process_index) {
        ++num_addressable_devices;
      }
    }
  }
  result->num_addressable_devices_ = num_addressable_devices;
  result->device_assignment_ = std::move(device_assignment);
  result->local_device_id_ = device_and_assign.local_device_id;
  result->global_device_id_ = device_and_assign.global_device_id;
  return result;
}

tsl::AsyncValueRef<CpuEvent> PjRtCpuRawClient::GetCollectiveLaunchEvent(
    RunId run_id, uint64_t executable_id, size_t num_addressable_devices,
    tsl::AsyncValueRef<CpuEvent> execute_event) {
  mu_.lock();
  auto key = std::make_pair(run_id, executable_id);
  auto it = launch_events_.find(key);
  if (it == launch_events_.end()) {
    tsl::CountDownAsyncValueRef<CpuEvent> count_down(num_addressable_devices);
    it = launch_events_
             .emplace(key,
                      CollectiveLaunchEventState{
                          std::move(last_collective_launch_event_), count_down,
                          num_addressable_devices})
             .first;
    last_collective_launch_event_ = count_down.AsRef();
  }
  auto result = it->second.previous_event;
  auto countdown = it->second.countdown_event;
  --it->second.num_left_in_barrier;
  if (it->second.num_left_in_barrier == 0) {
    launch_events_.erase(it);
  }
  mu_.unlock();
  execute_event.AndThen([count_down = std::move(countdown)]() mutable {
    count_down.CountDown();
  });
  return result;
}

PjRtRawLoadedExecutable::RawExecuteResult CpuPjRtRawLoadedExecutable::Execute(
    const ExecuteOptions& options,
    absl::Span<const PjRtRawBufferRef> input_buffers,
    absl::Span<const PjRtRawBufferRef> output_leaf_buffers,
    PjRtDeviceEventRefVector extra_deps, PjRtDeviceEventRefVector control_deps,
    bool is_predetermined_error, bool fill_future) && {
  auto* local_device_state = raw_client_->GetLocalDeviceState(local_device_id_);
  PjRtRawLoadedExecutable::RawExecuteResult result;
  // `returned_future_can_be_set_event` indicates when `returned_future` can be
  // set using `execute_event`. This is necessary to delay setting the
  // `returned_future` until all (async) execution activities are complete even
  // if `execute_event` itself may be set early due to execution poisoning. This
  // lets the user rely on `returned_future` when there is no more in-flight
  // executions and destroy any external resources such as loaded callbacks and
  // execute contexts.
  auto returned_future_can_be_set_event =
      tsl::MakeConstructedAsyncValueRef<CpuEvent>();

  PjRtDeviceEventRefVector input_deps = std::move(control_deps);
  size_t num_control_deps = input_deps.size();
  ConsumeEvents(std::move(extra_deps), [&](PjRtDeviceEventRef&& event) {
    if (event) {
      input_deps.push_back(std::move(event));
    }
  });
  auto execute_event = tsl::MakeConstructedAsyncValueRef<CpuEvent>();
  MarkEventReadyOnExit ready_on_exit(execute_event);
  result.primary_execute_event = PjRtDeviceEventRef(execute_event);

  std::shared_ptr<cpu::CpuExecutable> cpu_executable =
      executable_->cpu_executable_;
  auto raw_client = raw_client_;

  // Tuplize the inputs if compiler expects a single tuple argument but runtime
  // gets many inputs that are not yet tupled.
  tsl::AsyncValueRef<CpuDeviceMemory> tuple_index_table;
  if (executable_->compile_options_.parameter_is_tupled_arguments) {
    absl::InlinedVector<tsl::AsyncValueRef<CpuDeviceMemory>, 4> leaf_buffers;
    leaf_buffers.reserve(input_buffers.size());
    for (const auto& buffer : input_buffers) {
      auto* cpp_buf = buffer->down_cast<CpuRawBuffer>();
      CHECK(cpp_buf != nullptr) << "Not a CPU raw buffer";
      leaf_buffers.push_back(cpp_buf->buffer());
    }
    tuple_index_table = CpuDeviceMemory::CreateDelayedMemory();
    tsl::RunWhenReady(
        absl::MakeConstSpan(leaf_buffers),
        [buffers = leaf_buffers, tuple_index_table,
         allocator = raw_client->allocator()]() mutable {
          for (int i = 0; i < buffers.size(); ++i) {
            if (buffers[i].IsError()) {
              tuple_index_table.SetError(buffers[i].GetError());
              return;
            }
          }
          size_t index_table_byte_size = buffers.size() * sizeof(void*);
          // We assume tuple table allocations will not fail.
          CHECK_OK(CpuDeviceMemory::AllocateInto(
              index_table_byte_size, tuple_index_table.AsPtr(), *allocator));
          uintptr_t* index_table =
              reinterpret_cast<uintptr_t*>(tuple_index_table->untyped_data());
          for (int i = 0; i < buffers.size(); ++i) {
            index_table[i] =
                absl::bit_cast<uintptr_t>(buffers[i]->untyped_data());
          }
        });
  }

  // `buffer_alloc` and `buffer_alloc_and_copy` are used to do real memory
  // allocation and copy work.
  BufferAlloc buffer_alloc;
  BufferAllocAndCopy buffer_alloc_and_copy;

  absl::StatusOr<std::vector<tsl::AsyncValueRef<CpuDeviceMemory>>>
      buffer_table = CreateBufferTable(
          cpu_executable->buffer_assignment(), cpu_executable->constants(),
          input_buffers, buffer_alloc, buffer_alloc_and_copy, tuple_index_table,
          output_leaf_buffers, executable_->output_indices_);

  ExecutableRunOptions run_options;
  run_options.set_run_id(run_id_);
  run_options.set_rng_seed(options.seed);

  auto cpu_run_options = std::make_unique<cpu::CpuExecutableRunOptions>();
  run_options.set_cpu_executable_run_options(cpu_run_options.get());

  const CpuExecuteContext* cpu_execute_context =
      options.context == nullptr
          ? nullptr
          : dynamic_cast<const CpuExecuteContext*>(options.context);

  bool ftz = !cpu_executable->has_module() ||
             cpu_executable->module().config().debug_options().xla_cpu_ftz();

  const Eigen::ThreadPoolDevice* override_intra_op_device =
      cpu_execute_context != nullptr
          ? cpu_execute_context->intra_op_thread_pool()
          : nullptr;
  std::unique_ptr<DontFlushDenormalThreadPool> wrapped_override_pool;
  std::unique_ptr<Eigen::ThreadPoolDevice> wrapped_override_device;
  const Eigen::ThreadPoolDevice* intra_op_device = nullptr;
  if (override_intra_op_device != nullptr) {
    if (!ftz && override_intra_op_device->getPool() != nullptr) {
      wrapped_override_pool = std::make_unique<DontFlushDenormalThreadPool>(
          override_intra_op_device->getPool());
      wrapped_override_device = std::make_unique<Eigen::ThreadPoolDevice>(
          wrapped_override_pool.get(), override_intra_op_device->numThreads());
      intra_op_device = wrapped_override_device.get();
    } else {
      intra_op_device = override_intra_op_device;
    }
  } else {
    intra_op_device = ftz ? raw_client->eigen_intraop_device()
                          : raw_client->dont_flush_eigen_intraop_device();
  }
  if (intra_op_device != nullptr && intra_op_device->getPool() != nullptr) {
    run_options.set_intra_op_thread_pool(intra_op_device);
  }

  if (cpu_execute_context != nullptr &&
      cpu_execute_context->process_index().has_value()) {
    run_options.set_device_ordinal(
        PackCpuDeviceId(*cpu_execute_context->process_index(),
                        UnpackCpuLocalDeviceId(global_device_id_))
            .value());
  } else {
    run_options.set_device_ordinal(global_device_id_.value());
  }
  if (run_options.device_ordinal() != global_device_id_.value() &&
      executable_->compile_options().compile_portable_executable) {
    // A portable executable's singleton assignment follows the execution's
    // process-index override.
    auto assignment = std::make_shared<DeviceAssignment>(1, 1);
    (*assignment)(0, 0) = run_options.device_ordinal();
    device_assignment_ = std::move(assignment);
  }
  run_options.set_device_assignment(device_assignment_.get(),
                                    logical_device_id_);
  if (cpu_execute_context != nullptr &&
      cpu_execute_context->collectives() != nullptr) {
    cpu_run_options->set_collectives(cpu_execute_context->collectives());
  } else {
    cpu_run_options->set_collectives(raw_client->collectives());
  }

  // Schedule only one collective at a time.
  // Add additional dependency conditioned on whether this is a collective
  // launch or not.
  bool is_a_collective_launch = num_addressable_devices_ > 1;
  if (is_a_collective_launch) {
    // We only created enough threads for one collective to complete.
    // The next collective launch will not be scheduled onto threadpool until
    // this one completes.
    input_deps.push_back(
        PjRtDeviceEventRef(raw_client_->GetCollectiveLaunchEvent(
            run_id_, reinterpret_cast<uint64_t>(executable_),
            num_addressable_devices_, execute_event)));
  } else {
    // This is a non-parallel computation. Add the last enqueue event as a
    // dependency with any error cleared.
    auto last_enqueue_event =
        local_device_state->stream_event_map()->GetLastEnqueueEvent(
            options.execution_stream_id);
    if (!last_enqueue_event.IsAvailable()) {
      auto last_enqueue_done_event =
          tsl::MakeUnconstructedAsyncValueRef<CpuEvent>();
      last_enqueue_event.AndThen(
          [last_enqueue_done_event = last_enqueue_done_event.CopyRef()]() {
            last_enqueue_done_event.emplace();
          });
      input_deps.push_back(
          PjRtDeviceEventRef(std::move(last_enqueue_done_event)));
    }
  }
  if (options.context != nullptr) {
    run_options.set_ffi_execution_context(&options.context->ffi_context());
  }
  run_options.set_custom_options(options.custom_options);

  bool execute_inline = executable_->cheap_computation_ ||
                        !raw_client->asynchronous() ||
                        ThisThreadIsInsideHostCallback();

  // Overwrite `execute_inline` if it is specified in the ExecuteOptions.
  if (options.execution_mode == ExecuteOptions::ExecutionMode::kAsynchronous) {
    execute_inline = false;
  } else if (options.execution_mode ==
             ExecuteOptions::ExecutionMode::kSynchronous) {
    execute_inline = true;
    // A synchronous execution waits for its inputs on the calling thread
    // instead of running asynchronously. Programs with host callbacks run this
    // way, so nothing can be queued behind one while its callbacks run. Multi
    // device launches still dispatch asynchronously: they run on the async
    // work runner, which may have to run the copies they wait for, and
    // CommonPjRtLoadedExecutable::Execute waits for them instead. A dispatch
    // from inside a host callback does not wait either: its inputs may come
    // from computations queued behind the program running the callback.
    if (!is_a_collective_launch && !ThisThreadIsInsideHostCallback()) {
      bool inputs_ok = true;
      for (size_t i = 0; i < input_deps.size(); ++i) {
        BlockUntilReady(input_deps[i]);
        inputs_ok &= i < num_control_deps || !input_deps[i].GetErrorIfPresent();
      }
      if (inputs_ok) {
        input_deps.Clear();
      }
    }
  }

  auto execute_thunks =
      [cpu_executable, buffer_table = std::move(buffer_table),
       wrapped_override_pool = std::move(wrapped_override_pool),
       wrapped_override_device = std::move(wrapped_override_device),
       run_options = std::move(run_options), ftz]() mutable
      -> absl::StatusOr<tsl::AsyncValueRef<cpu::Thunk::ExecuteEvent>> {
    // Set denormal and rounding behavior to match the default TF
    // ThreadPool behavior, unless xla_cpu_ftz is disabled.
    std::optional<tsl::port::ScopedFlushDenormal> flush;
    std::optional<tsl::port::ScopedDontFlushDenormal> dont_flush;
    if (ftz) {
      flush.emplace();
    } else {
      dont_flush.emplace();
    }
    tsl::port::ScopedSetRound round(FE_TONEAREST);

    ABSL_RETURN_IF_ERROR(buffer_table.status());

    // Immediately allocate memory and prepare for computation.
    for (const auto& buffer : *buffer_table) {
      CHECK(buffer.IsAvailable());
      if (buffer.IsError()) {
        return buffer.GetError();
      }
    }

    if (!cpu_executable->has_thunks()) {
      return Internal("CpuExecutable has no thunks.");
    }
    // Call interpreted thunk sequence implementing XLA executable.
    absl::InlinedVector<MaybeOwningDeviceAddress, 8> buffer_device_mem;
    buffer_device_mem.reserve(buffer_table->size());
    for (const auto& buffer : *buffer_table) {
      buffer_device_mem.emplace_back(
          se::DeviceAddressBase(buffer->untyped_data(), buffer->size_bytes()));
    }

    cpu::BufferAllocations allocations(buffer_device_mem);

    const Eigen::ThreadPoolDevice* intra_op_thread_pool =
        run_options.intra_op_thread_pool();

    ABSL_ASSIGN_OR_RETURN(cpu::Thunk::CollectiveExecuteParams collective_params,
                     cpu::Thunk::CollectiveExecuteParams::Create(&run_options));

    ABSL_ASSIGN_OR_RETURN(
        cpu::Thunk::CustomCallExecuteParams custom_call_execute_params,
        cpu::Thunk::CustomCallExecuteParams::Create(&run_options));

    cpu::ThreadPoolTaskRunner task_runner(intra_op_thread_pool != nullptr
                                              ? intra_op_thread_pool->getPool()
                                              : nullptr);

    cpu::Thunk::ExecuteParams execute_params = {
        cpu_executable->function_library(),
        &allocations,
        cpu::GetXfeedManager(run_options.device_ordinal()),
        intra_op_thread_pool,
        &task_runner,
        &collective_params,
        &custom_call_execute_params,
        run_options.run_id().ToInt(),
        run_options.device_ordinal(),
        cpu::Thunk::ExecuteSession(cpu::Thunk::ExecuteSession::kMaxWorkers,
                                   cpu::Thunk::ExecuteSession::kSplitThreshold),
        static_cast<uint64_t>(static_cast<uint32_t>(run_options.rng_seed())),
        run_options.custom_options(),
    };

    auto thunks_execute_event =
        cpu_executable->thunks().Execute(execute_params);

    tsl::profiler::TraceMe trace([&] {
      return tsl::profiler::TraceMeEncode(
          "ThunkExecutor::Execute (wait for completion)",
          {{"run_id", run_options.run_id().ToInt()},
           {"device_ordinal", run_options.device_ordinal()}});
    });
    tsl::BlockUntilReady(thunks_execute_event);
    return thunks_execute_event;
  };

  if (input_deps.empty() && execute_inline) {
    // Synchronously call generated function or thunk sequence.
    buffer_alloc.Allocate(*raw_client->allocator());
    buffer_alloc_and_copy.AllocateAndCopy(*raw_client->allocator());

    auto thunks_execute_event = execute_thunks();

    if (!thunks_execute_event.ok()) {
      result.inline_status = thunks_execute_event.status();
      std::move(ready_on_exit)
          .Release()
          .SetError(thunks_execute_event.status());
    } else if (thunks_execute_event->IsError()) {
      result.inline_status = thunks_execute_event->GetError();
      std::move(ready_on_exit)
          .Release()
          .SetError(thunks_execute_event->GetError());
    }
    returned_future_can_be_set_event.SetStateConcrete();
  } else {
    // Asynchronously call generated function.
    // Only asynchronous executions are paced, to avoid problems such as memory
    // fragmentation and running ahead too far; correctness does not depend on
    // it. Synchronous multi device launches get here too and take no units. A
    // dispatch from inside a host callback takes none either: the computations
    // holding them may be queued behind the computation that runs the
    // callback, so waiting for a unit can deadlock.
    const bool paced =
        options.execution_mode != ExecuteOptions::ExecutionMode::kSynchronous &&
        !ThisThreadIsInsideHostCallback();
    auto compute_reservation = std::make_unique<Semaphore::ScopedReservation>(
        local_device_state->max_inflight_computations_semaphore().ScopedAcquire(
            paced ? 1 : 0));
    if (!is_a_collective_launch) {
      // This is a non-parallel computation. Set the execute event as the new
      // last enqueue event.
      auto* stream_event_map = local_device_state->stream_event_map();
      stream_event_map->SetLastEnqueueEvent(options.execution_stream_id,
                                            execute_event.CopyRef());
      execute_event.AndThen([stream_event_map,
                             execution_stream_id = options.execution_stream_id,
                             self = execute_event.AsPtr()]() {
        stream_event_map->Clear(execution_stream_id, self);
      });
    }
    CpuScopedAsyncExecution scoped_async_execution =
        local_device_state->async_execution_tracker()->NewAsyncExecution(
            run_id_.ToInt(), std::move(ready_on_exit).Release());
    PjRtDeviceEventSpan events_ref(input_deps);
    xla::ExecuteWhenReady(
        events_ref, raw_client->execute_work_runner(),
        [cpu_executable, buffer_alloc = std::move(buffer_alloc),
         buffer_alloc_and_copy = std::move(buffer_alloc_and_copy),
         execute_thunks = std::move(execute_thunks),
         device_assignment = std::move(device_assignment_),
         cpu_run_options = std::move(cpu_run_options),
         compute_reservation = std::move(compute_reservation),
         tuple_index_table = std::move(tuple_index_table),
         scoped_async_execution = std::move(scoped_async_execution),
         input_deps_avs = std::move(input_deps), num_control_deps,
         allocator = raw_client->allocator(),
         returned_future_can_be_set_event =
             returned_future_can_be_set_event.CopyRef()]() mutable {
          // Because `input_deps` contains the definition events of all inputs,
          // when it is ready, all input buffers must have been allocated. So,
          // we are safe to allocate and copy memory here. Since `execute_event`
          // may error out, we need to do it early.
          buffer_alloc.Allocate(*allocator);
          buffer_alloc_and_copy.AllocateAndCopy(*allocator);

          for (size_t i = 0; i < input_deps_avs.size(); ++i) {
            const auto& event = input_deps_avs[i];
            if (i >= num_control_deps) {
              if (auto error = event.GetErrorIfPresent()) {
                scoped_async_execution.SetError(Internal(
                    "Error dispatching computation: %s", error->message()));
                returned_future_can_be_set_event.SetStateConcrete();
                return;
              }
            }
          }
          auto status = [&]() -> absl::Status {
            ABSL_ASSIGN_OR_RETURN(auto thunks_execute_event, execute_thunks());
            if (thunks_execute_event.IsError()) {
              return thunks_execute_event.GetError();
            }
            return absl::OkStatus();
          }();

          if (!status.ok()) {
            // CPU computation fails with an error.
            scoped_async_execution.SetError(std::move(status));
            returned_future_can_be_set_event.SetStateConcrete();
            return;
          }

          // CPU computation completes.
          scoped_async_execution.SetStateConcrete();
          returned_future_can_be_set_event.SetStateConcrete();
        });
  }

  if (fill_future) {
    auto [promise, future] = MakePromise<>();
    returned_future_can_be_set_event.AndThen(
        [execute_event = std::move(execute_event),
         promise = std::move(promise)]() mutable {
          execute_event.AndThen([execute_event = execute_event.CopyRef(),
                                 promise = std::move(promise)]() mutable {
            if (auto* error = execute_event.GetErrorIfPresent()) {
              promise.Set(*error);
            } else {
              promise.Set();
            }
          });
        });
    result.future = std::move(future);
  }
  return result;
}

}  // namespace xla
