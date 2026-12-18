/* Copyright 2020 The OpenXLA Authors.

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

#include "xla/backends/profiler/gpu/cupti_collector.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/fixed_array.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "third_party/gpus/cuda/extras/CUPTI/include/cupti.h"
#include "third_party/gpus/cuda/extras/CUPTI/include/cupti_activity.h"
#include "third_party/gpus/cuda/include/cuda.h"
#include "third_party/gpus/cuda/include/cuda_occupancy.h"
#include "xla/backends/profiler/gpu/cupti_buffer_events.h"
#include "xla/backends/profiler/gpu/cupti_pm_sampler_utils.h"
#include "xla/stream_executor/cuda/cuda_graph_annotation_registry.h"
#include "xla/tsl/profiler/utils/math_utils.h"
#include "xla/tsl/profiler/utils/parse_annotation.h"
#include "xla/tsl/profiler/utils/timespan.h"
#include "xla/tsl/profiler/utils/trace_utils.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "tsl/platform/abi.h"
#include "tsl/platform/host_info.h"
#include "tsl/platform/thread_annotations.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace xla {
namespace profiler {

namespace {

using tensorflow::profiler::XEventMetadata;
using tensorflow::profiler::XSpace;
using tensorflow::profiler::XStatMetadata;
using tsl::profiler::Annotation;
using tsl::profiler::FindOrAddMutablePlaneWithName;
using tsl::profiler::GpuPlaneName;
using tsl::profiler::kCuptiActivityNvtxPlaneName;
using tsl::profiler::kCuptiDriverApiPlaneName;
using tsl::profiler::kDeviceVendorNvidia;
using tsl::profiler::kScopeRangeIdTreePlaneName;
using tsl::profiler::kThreadIdOverhead;
using tsl::profiler::ParseAnnotationStack;
using tsl::profiler::StatType;
using tsl::profiler::XEventBuilder;
using tsl::profiler::XLineBuilder;
using tsl::profiler::XPlaneBuilder;

bool IsNvtxActivityEvent(const CuptiTracerEvent& event) {
  return event.source == CuptiTracerEventSource::Activity &&
         event.type == CuptiTracerEventType::ThreadMarkerRange;
}

bool IsCudaGraphLaunchCallback(const CuptiTracerEvent& event) {
  return event.source == CuptiTracerEventSource::DriverCallback &&
         event.type == CuptiTracerEventType::CudaGraph &&
         event.stream_id != CuptiTracerEvent::kInvalidStreamId &&
         event.correlation_id != CuptiTracerEvent::kInvalidCorrelationId;
}

// Returns true if the event originates from the host or false if it originates
// from the device. Sets line_id to thread_id for host events and stream_id
// for device events.
// NOTE: This function is not called for Environment events, which are handled
// separately as counters in PerDeviceCollector::Flush.
bool IsHostEvent(const CuptiTracerEvent& event, int64_t* line_id) {
  // DriverCallback(i.e. kernel launching) events are host events.
  if (event.source == CuptiTracerEventSource::DriverCallback) {
    *line_id = event.thread_id;
    return true;
  }
  // nvtx marker events from activity source are host events. Just put those
  // events on the original host thread line.
  if (IsNvtxActivityEvent(event)) {
    *line_id = event.thread_id;
    return true;
  }
  // Other non-overhead activity events are device events.
  if (event.type != CuptiTracerEventType::Overhead) {
    *line_id = event.stream_id;
    return false;
  }
  // Overhead events can be associated with a thread or a stream, etc.
  // If a valid thread id is specified, we consider it as a host event.
  //
  if (event.stream_id != CuptiTracerEvent::kInvalidStreamId) {
    *line_id = event.stream_id;
    return false;
  } else if (event.thread_id != CuptiTracerEvent::kInvalidThreadId &&
             event.thread_id != 0) {
    *line_id = event.thread_id;
    return true;
  } else {
    *line_id = kThreadIdOverhead;
    return false;
  }
}

int64_t GetNextAvailableLineId(absl::flat_hash_set<int64_t>& occupied_line_ids,
                               int64_t next_line_id) {
  while (occupied_line_ids.contains(next_line_id)) ++next_line_id;
  occupied_line_ids.insert(next_line_id);
  return next_line_id;
}

struct DeviceOccupancyParams {
  cudaOccFuncAttributes attributes = {};
  int block_size = 0;
  size_t dynamic_smem_size = 0;

  friend bool operator==(const DeviceOccupancyParams& lhs,
                         const DeviceOccupancyParams& rhs) {
    return 0 == memcmp(&lhs, &rhs, sizeof(lhs));
  }

  template <typename H>
  friend H AbslHashValue(H hash_state, const DeviceOccupancyParams& params) {
    return H::combine(
        std::move(hash_state), params.attributes.maxThreadsPerBlock,
        params.attributes.numRegs, params.attributes.sharedSizeBytes,
        static_cast<uint32_t>(params.attributes.partitionedGCConfig),
        static_cast<uint32_t>(params.attributes.shmemLimitConfig),
        params.attributes.maxDynamicSharedSizeBytes, params.block_size,
        params.dynamic_smem_size);
  }
};

struct OccupancyStats {
  double occupancy_pct = 0.0;
  int min_grid_size = 0;
  int suggested_block_size = 0;
};

class PerDeviceCollector {
 private:
  OccupancyStats GetOccupancy(const DeviceOccupancyParams& params) const {
    OccupancyStats stats;
    if (device_properties_.computeMajor == 0) {
      return {};
    }

    const cudaOccDeviceState state = {};
    cudaOccResult occ_result;
    cudaOccError status = cudaOccMaxActiveBlocksPerMultiprocessor(
        &occ_result, &device_properties_, &params.attributes, &state,
        params.block_size, params.dynamic_smem_size);
    if (status != CUDA_OCC_SUCCESS) {
      return {};
    }

    stats.occupancy_pct =
        occ_result.activeBlocksPerMultiprocessor * params.block_size * 100;
    stats.occupancy_pct /= device_properties_.maxThreadsPerMultiprocessor;

    status = cudaOccMaxPotentialOccupancyBlockSize(
        &stats.min_grid_size, &stats.suggested_block_size, &device_properties_,
        &params.attributes, &state, nullptr, params.dynamic_smem_size);
    if (status != CUDA_OCC_SUCCESS) {
      return {};
    }

    return stats;
  }

  void CreateXEvent(CuptiTracerEvent& event, XPlaneBuilder* plane,
                    uint64_t end_gpu_ns, XLineBuilder* line,
                    int64_t num_occurrences, bool aggregated_tracing) {
    if (event.start_time_ns > event.end_time_ns) {
      VLOG(2) << "events have abnormal timestamps, the start time is after the "
                 "end time."
              << event.name << " start time(ns): " << event.start_time_ns
              << " end time(ns): " << event.end_time_ns;
      return;
    }
    // Aggregated tracing mode does not need to check the start and end GPU
    // timestamps. Otherwise it could drop entire aggregated event.
    if (!aggregated_tracing) {
      if (event.start_time_ns < start_gpu_ns_ ||
          event.end_time_ns > end_gpu_ns) {
        VLOG(2) << "ignore abnormal event with the start or end timestamps out "
                   "of range."
                << event.name << " start time(ns): " << event.start_time_ns
                << " end time(ns): " << event.end_time_ns
                << " where the range is [" << start_gpu_ns_ << ", "
                << end_gpu_ns << "]";
        return;
      }
    }
    std::string kernel_name = tsl::port::MaybeAbiDemangle(event.name.c_str());
    if (kernel_name.empty()) {
      kernel_name = GetTraceEventTypeName(event.type);
    }
    // For CPU events like cuGraphLaunch(), add the graph id to the name.
    if (event.graph_id != 0 && event.type == CuptiTracerEventType::CudaGraph &&
        event.source == CuptiTracerEventSource::DriverCallback) {
      absl::StrAppend(&kernel_name, " (CudaGraph:", event.graph_id, ")");
    } else if (event.type == CuptiTracerEventType::ThreadMarkerRange) {
      kernel_name =
          event.nvtx_range.empty()
              ? absl::StrCat("NVTX:", kernel_name)
              : absl::StrCat("NVTX:", event.nvtx_range, ":", kernel_name);
      event.nvtx_range = "";
    }
    XEventMetadata* event_metadata =
        plane->GetOrCreateEventMetadata(std::move(kernel_name));
    XEventBuilder xevent = line->AddEvent(*event_metadata);
    VLOG(7) << "Adding event to line=" << line->Id();
    xevent.SetTimestampNs(event.start_time_ns);
    xevent.SetEndTimestampNs(event.end_time_ns);
    if (aggregated_tracing) {
      xevent.SetNumOccurrences(num_occurrences);
    }
    if (event.source == CuptiTracerEventSource::DriverCallback) {
      xevent.AddStatValue(
          *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kDeviceId)),
          event.device_id);
      // Matches the id of the device stream line.
      if (event.stream_id != CuptiTracerEvent::kInvalidStreamId) {
        xevent.AddStatValue(
            *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kStream)),
            event.stream_id);
      }
    }
    if (event.correlation_id != CuptiTracerEvent::kInvalidCorrelationId) {
      xevent.AddStatValue(*plane->GetOrCreateStatMetadata(
                              GetStatTypeStr(StatType::kCorrelationId)),
                          event.correlation_id);
    }
    if (event.scope_range_id) {
      xevent.AddStatValue(*plane->GetOrCreateStatMetadata(
                              GetStatTypeStr(StatType::kScopeRangeId)),
                          event.scope_range_id);
    }
    if (!event.nvtx_range.empty()) {
      xevent.AddStatValue(
          *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kNVTXRange)),
          *plane->GetOrCreateStatMetadata(event.nvtx_range));
    }
    if (event.context_id != CuptiTracerEvent::kInvalidContextId) {
      xevent.AddStatValue(
          *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kContextId)),
          absl::StrCat("$$", static_cast<uint64_t>(event.context_id)));
    }
    if (event.graph_id != 0) {
      xevent.AddStatValue(*plane->GetOrCreateStatMetadata(
                              GetStatTypeStr(StatType::kCudaGraphId)),
                          event.graph_id);
    }
    if (event.graph_node_id != 0) {
      xevent.AddStatValue(*plane->GetOrCreateStatMetadata(
                              GetStatTypeStr(StatType::kCudaGraphNodeId)),
                          event.graph_node_id);
    }
    if (event.type == CuptiTracerEventType::Kernel &&
        event.source == CuptiTracerEventSource::Activity) {
      DeviceOccupancyParams params{};
      params.attributes.maxThreadsPerBlock = INT_MAX;
      params.attributes.numRegs =
          static_cast<int>(event.kernel_info.registers_per_thread);
      params.attributes.sharedSizeBytes =
          event.kernel_info.static_shared_memory_usage;
      params.attributes.partitionedGCConfig = PARTITIONED_GC_OFF;
      params.attributes.maxDynamicSharedSizeBytes = 0;
      params.block_size = static_cast<int>(event.kernel_info.block_x *
                                           event.kernel_info.block_y *
                                           event.kernel_info.block_z);

      params.dynamic_smem_size = event.kernel_info.dynamic_shared_memory_usage;
      // For GPUs with compute capability 7.0+, kernel functions can use dynamic
      // shared memory sizes larger than the default shared memory per block
      // (48KB). FUNC_SHMEM_LIMIT_OPTIN should be enabled to reflect this
      // extended configuration. See NVIDIA bug
      // https://partners.nvidia.com/Bug/ViewBug/5400719.
      params.attributes.shmemLimitConfig =
          params.dynamic_smem_size > device_properties_.sharedMemPerBlock
              ? FUNC_SHMEM_LIMIT_OPTIN
              : FUNC_SHMEM_LIMIT_DEFAULT;
      if (params.attributes.shmemLimitConfig != FUNC_SHMEM_LIMIT_DEFAULT) {
        params.attributes.maxDynamicSharedSizeBytes =
            device_properties_.sharedMemPerBlockOptin;
      }

      OccupancyStats& occ_stats = occupancy_cache_[params];
      if (occ_stats.occupancy_pct == 0.0) {
        occ_stats = GetOccupancy(params);
      }
      xevent.AddStatValue(*plane->GetOrCreateStatMetadata(GetStatTypeStr(
                              StatType::kTheoreticalOccupancyPct)),
                          occ_stats.occupancy_pct);
      xevent.AddStatValue(*plane->GetOrCreateStatMetadata(
                              GetStatTypeStr(StatType::kOccupancyMinGridSize)),
                          static_cast<int32_t>(occ_stats.min_grid_size));
      xevent.AddStatValue(*plane->GetOrCreateStatMetadata(GetStatTypeStr(
                              StatType::kOccupancySuggestedBlockSize)),
                          static_cast<int32_t>(occ_stats.suggested_block_size));
      xevent.AddStatValue(*plane->GetOrCreateStatMetadata(
                              GetStatTypeStr(StatType::kKernelDetails)),
                          *plane->GetOrCreateStatMetadata(ToXStat(
                              event.kernel_info, occ_stats.occupancy_pct)));
    } else if (event.type == CuptiTracerEventType::MemcpyH2D ||
               event.type == CuptiTracerEventType::MemcpyD2H ||
               event.type == CuptiTracerEventType::MemcpyD2D ||
               event.type == CuptiTracerEventType::MemcpyP2P ||
               event.type == CuptiTracerEventType::MemcpyOther) {
      const auto& memcpy_info = event.memcpy_info;
      std::string value = absl::StrCat(
          "kind_src:", GetMemoryKindName(event.memcpy_info.src_mem_kind),
          " kind_dst:", GetMemoryKindName(event.memcpy_info.dst_mem_kind),
          " size:", memcpy_info.num_bytes, " dest:", memcpy_info.destination,
          " async:", memcpy_info.async);
      VLOG(7) << "Add Memcpy stat. " << value;
      xevent.AddStatValue(*plane->GetOrCreateStatMetadata(
                              GetStatTypeStr(StatType::kMemcpyDetails)),
                          *plane->GetOrCreateStatMetadata(std::move(value)));
    } else if (event.type == CuptiTracerEventType::MemoryAlloc) {
      std::string value =
          absl::StrCat("kind:", GetMemoryKindName(event.memalloc_info.mem_kind),
                       " num_bytes:", event.memalloc_info.num_bytes);
      VLOG(7) << "Add MemAlloc stat. " << value;
      xevent.AddStatValue(*plane->GetOrCreateStatMetadata(
                              GetStatTypeStr(StatType::kMemallocDetails)),
                          *plane->GetOrCreateStatMetadata(std::move(value)));
    } else if (event.type == CuptiTracerEventType::MemoryFree) {
      std::string value =
          absl::StrCat("kind:", GetMemoryKindName(event.memfree_info.mem_kind),
                       " num_bytes:", event.memfree_info.num_bytes);
      VLOG(7) << "Add MemFree stat. " << value;
      xevent.AddStatValue(*plane->GetOrCreateStatMetadata(
                              GetStatTypeStr(StatType::kMemFreeDetails)),
                          *plane->GetOrCreateStatMetadata(std::move(value)));
    } else if (event.type == CuptiTracerEventType::Memset) {
      std::string value =
          absl::StrCat("kind:", GetMemoryKindName(event.memset_info.mem_kind),
                       " num_bytes:", event.memset_info.num_bytes,
                       " async:", event.memset_info.async);
      VLOG(7) << "Add Memset stat. " << value;
      xevent.AddStatValue(*plane->GetOrCreateStatMetadata(
                              GetStatTypeStr(StatType::kMemsetDetails)),
                          *plane->GetOrCreateStatMetadata(std::move(value)));
    } else if (event.type == CuptiTracerEventType::MemoryResidency) {
      std::string value = absl::StrCat(
          "kind:", GetMemoryKindName(event.memory_residency_info.mem_kind),
          " num_bytes:", event.memory_residency_info.num_bytes, " addr:0x",
          absl::Hex(event.memory_residency_info.address, absl::kZeroPad16));
      VLOG(7) << "Add MemoryResidency stat. " << value;
      xevent.AddStatValue(*plane->GetOrCreateStatMetadata(GetStatTypeStr(
                              StatType::kMemoryResidencyDetails)),
                          *plane->GetOrCreateStatMetadata(std::move(value)));
    } else if (event.type == CuptiTracerEventType::CudaGraph) {
      if (event.source == CuptiTracerEventSource::Activity) {
        xevent.AddStatValue(*plane->GetOrCreateStatMetadata(
                                GetStatTypeStr(StatType::kCudaGraphExecId)),
                            event.graph_id);
      } else {
        if (event.cuda_graph_info.orig_graph_id) {
          xevent.AddStatValue(*plane->GetOrCreateStatMetadata(
                                  GetStatTypeStr(StatType::kCudaGraphOrigId)),
                              event.cuda_graph_info.orig_graph_id);
        }
      }
    } else if (event.type == CuptiTracerEventType::ThreadMarkerRange) {
      if (!event.marker_data_info.marker_string.empty()) {
        xevent.AddStatValue(*plane->GetOrCreateStatMetadata(
                                GetStatTypeStr(StatType::kMarkerPayloadString)),
                            event.marker_data_info.marker_string);
      }
    }

    std::vector<Annotation> annotation_stack =
        ParseAnnotationStack(event.annotation);
    if (!annotation_stack.empty()) {
      xevent.AddStatValue(
          *plane->GetOrCreateStatMetadata(GetStatTypeStr(StatType::kTfOp)),
          *plane->GetOrCreateStatMetadata(annotation_stack.begin()->name));
    }
    // If multiple metadata have the same key name, show the values from the top
    // of the stack (innermost annotation). Concatenate the values from
    // "hlo_op".
    absl::flat_hash_set<absl::string_view> key_set;

    for (auto annotation = annotation_stack.rbegin();
         annotation != annotation_stack.rend(); ++annotation) {
      for (const Annotation::Metadata& metadata : annotation->metadata) {
        if (key_set.insert(metadata.key).second) {
          xevent.ParseAndAddStatValue(
              *plane->GetOrCreateStatMetadata(metadata.key), metadata.value);
        }
      }
    }
  }

  std::optional<int> GetDeviceAttribute(CUdevice device,
                                        CUdevice_attribute attrib) {
    int ret_val;
    CUresult err = cuDeviceGetAttribute(&ret_val, attrib, device);
    if (err != CUDA_SUCCESS) return std::nullopt;
    return ret_val;
  }

  std::optional<std::string> GetDeviceName(CUdevice device) {
    char device_name[512];
    if (cuDeviceGetName(device_name, sizeof(device_name), device) !=
        CUDA_SUCCESS) {
      return std::nullopt;
    }
    return std::string(device_name);
  }

  std::string GetDeviceXLineName(
      int64_t stream_id,
      absl::flat_hash_set<CuptiTracerEventType>& event_types) {
    std::string line_name = absl::StrCat("Stream #", stream_id);
    event_types.erase(CuptiTracerEventType::Unsupported);
    if (event_types.empty()) return line_name;
    if (event_types.contains(CuptiTracerEventType::Overhead)) {
      return "CUPTI overhead";
    }
    std::vector<const char*> type_names;
    for (const auto event_type : event_types) {
      type_names.emplace_back(GetTraceEventTypeName(event_type));
    }
    return absl::StrCat(line_name, "(", absl::StrJoin(type_names, ","), ")");
  }

 public:
  PerDeviceCollector() = default;

  void set_start_gpu_ns(uint64_t start_gpu_ns) { start_gpu_ns_ = start_gpu_ns; }

  void RecordGraphLaunchStream(uint32_t correlation_id, int64_t stream_id) {
    if (correlation_id == CuptiTracerEvent::kInvalidCorrelationId ||
        stream_id == CuptiTracerEvent::kInvalidStreamId) {
      return;
    }
    absl::MutexLock l(m_);
    graph_launch_streams_[correlation_id] = stream_id;
  }

  void AddDeviceEvent(CuptiTracerEvent&& event, bool aggregated_tracing) {
    absl::MutexLock l(m_);
    if (IsCudaGraphLaunchCallback(event)) {
      graph_launch_streams_[event.correlation_id] = event.stream_id;
    }
    if (aggregated_tracing && event.type != CuptiTracerEventType::Environment) {
      if (event.start_time_ns < start_gpu_ns_) {
        return;
      }
      if (event.annotation.empty()) {
        event.name = "Non-XLA Event";
        event.type = CuptiTracerEventType::Overhead;
      }
      std::string key = absl::StrCat(static_cast<int>(event.type), ":",
                                     static_cast<int>(event.source), ":",
                                     event.name, ":", event.annotation);
      auto it = aggregated_event_index_map_.find(key);
      if (it == aggregated_event_index_map_.end()) {
        VLOG(9) << "AddDeviceEvent: new aggregated event with key " << key;
        aggregated_event_index_map_.emplace(key, events_.size());
        events_.emplace_back(std::move(event));
        aggregated_event_occurrence_count_.emplace_back(1);
        return;
      }
      int index = it->second;
      VLOG(9) << "AddDeviceEvent: found existing aggregated event with key: "
              << key << " index: " << index
              << " count: " << aggregated_event_occurrence_count_[index];
      events_[index].end_time_ns += event.end_time_ns - event.start_time_ns;
      aggregated_event_occurrence_count_[index]++;
    } else {
      VLOG(9) << "AddDeviceEvent: non-aggregated event: " << event.name;
      events_.emplace_back(std::move(event));
      if (aggregated_tracing) {
        aggregated_event_occurrence_count_.emplace_back(1);
      }
    }
  }

  size_t Flush(uint64_t end_gpu_ns, XPlaneBuilder* device_plane,
               XPlaneBuilder* host_plane, XPlaneBuilder* nvtx_plane,
               bool aggregated_tracing) {
    absl::MutexLock l(m_);
    // When a CUDA graph forks into parallel branches, CUPTI reports a new
    // internal stream ID for each instantiated graph's forked branch (e.g.,
    // graph 1's fork uses stream 100, graph 2's fork uses stream 200). To avoid
    // creating hundreds of stream rows in XProf, we number the internal streams
    // within each graph launch (0, 1, ...) and reuse the first launch's stream
    // IDs for later launches on the same launch stream.
    // Example:
    //   Launch 1 (on stream 50): internal stream 100 -> index 0 -> keeps 100.
    //   Launch 2 (on stream 50): internal stream 200 -> index 0 -> remaps to
    //   100.
    absl::flat_hash_map<uint32_t, std::vector<int64_t>>
        correlation_id_to_fork_streams;
    std::vector<size_t> deferred_fork_event_indices;
    // Tracking event types per line.
    absl::flat_hash_map<int64_t, absl::flat_hash_set<CuptiTracerEventType>>
        events_types_per_line;
    auto emit_event = [&](CuptiTracerEvent& event, int64_t line_id,
                          XPlaneBuilder* plane, int64_t num_occurrences) {
      XLineBuilder line = plane->GetOrCreateLine(line_id);
      line.SetTimestampNs(start_gpu_ns_);
      CreateXEvent(event, plane, end_gpu_ns, &line, num_occurrences,
                   aggregated_tracing);
      events_types_per_line[line_id].emplace(event.type);
    };
    for (xla::profiler::CuptiTracerEvent& event : events_) {
      size_t index = &event - &events_[0];
      int64_t num_occurrences =
          aggregated_tracing ? aggregated_event_occurrence_count_[index] : 1;
      // Environment events are counter-like metrics and handled separately on
      // counter lines. All other events are processed as trace events on
      // regular host/device lines.
      if (event.type == CuptiTracerEventType::Environment) {
        continue;
      }
      if (event.source == CuptiTracerEventSource::Activity &&
          event.graph_id != 0 &&
          event.stream_id != CuptiTracerEvent::kInvalidStreamId &&
          event.type != CuptiTracerEventType::Overhead &&
          !IsNvtxActivityEvent(event)) {
        auto launch_it = graph_launch_streams_.find(event.correlation_id);
        if (launch_it != graph_launch_streams_.end() &&
            event.stream_id != launch_it->second) {
          auto& streams = correlation_id_to_fork_streams[event.correlation_id];
          if (auto it = absl::c_lower_bound(streams, event.stream_id);
              it == streams.end() || *it != event.stream_id) {
            streams.insert(it, event.stream_id);
          }
          deferred_fork_event_indices.push_back(index);
          continue;
        }
      }
      int64_t line_id = CuptiTracerEvent::kInvalidThreadId;
      bool is_host_event = IsHostEvent(event, &line_id);
      if (line_id == CuptiTracerEvent::kInvalidThreadId ||
          line_id == CuptiTracerEvent::kInvalidStreamId) {
        VLOG(9) << "Ignoring event, type=" << static_cast<int>(event.type);
        continue;
      }
      auto* plane = is_host_event ? ((nvtx_plane && IsNvtxActivityEvent(event))
                                         ? nvtx_plane
                                         : host_plane)
                                  : device_plane;
      VLOG(9) << "Event" << " type=" << static_cast<int>(event.type)
              << " line_id=" << line_id
              << (is_host_event ? " host plane=" : " device plane=")
              << plane->Name();
      emit_event(event, line_id, plane, num_occurrences);
    }

    absl::flat_hash_map<std::pair<int64_t, size_t>, int64_t>
        launch_stream_and_index_to_stream_id;
    for (size_t index : deferred_fork_event_indices) {
      CuptiTracerEvent& event = events_[index];
      const int64_t launch_stream_id =
          graph_launch_streams_.at(event.correlation_id);
      const auto& streams =
          correlation_id_to_fork_streams.at(event.correlation_id);
      const size_t stream_index =
          absl::c_lower_bound(streams, event.stream_id) - streams.begin();
      event.stream_id =
          launch_stream_and_index_to_stream_id
              .try_emplace({launch_stream_id, stream_index}, event.stream_id)
              .first->second;
      int64_t num_occurrences =
          aggregated_tracing ? aggregated_event_occurrence_count_[index] : 1;
      emit_event(event, event.stream_id, device_plane, num_occurrences);
    }

    // Handle Environment events separately to create counter lines.
    auto first_env_event = std::partition(
        events_.begin(), events_.end(), [](const CuptiTracerEvent& event) {
          return event.type != CuptiTracerEventType::Environment;
        });

    if (first_env_event != events_.end()) {
      VLOG(1) << "Processing " << events_.end() - first_env_event
              << " environment events";
      std::optional<XLineBuilder> counter_line;
      for (auto it = first_env_event; it != events_.end(); ++it) {
        const auto& event = *it;
        if (event.start_time_ns < start_gpu_ns_ ||
            event.start_time_ns > end_gpu_ns) {
          VLOG(2) << "Ignoring environment event with timestamp out of range: "
                  << event.name << " start_time_ns=" << event.start_time_ns
                  << " range=[" << start_gpu_ns_ << ", " << end_gpu_ns << "]";
          continue;
        }
        VLOG(3) << "Environment event: " << event.name << " "
                << event.start_time_ns << " "
                << event.environment_info.metric_value;
        if (!counter_line.has_value()) {
          counter_line.emplace(device_plane->GetOrCreateCounterLine());
        }
        // Create a metadata for each metric (e.g., "power_mw", "gpu_temp_c").
        XEventMetadata* event_metadata =
            device_plane->GetOrCreateEventMetadata(event.name);

        // Create an event on the counter line.
        XEventBuilder xevent = counter_line->AddEvent(
            tsl::profiler::Timespan(
                tsl::profiler::NanoToPico(event.start_time_ns - start_gpu_ns_),
                0),
            *event_metadata);
        xevent.AddStatValue(
            *device_plane->GetOrCreateStatMetadata(event.name),
            static_cast<double>(event.environment_info.metric_value));
      }
    }

    device_plane->ForEachLine([&](XLineBuilder line) {
      // If the line name is already set, we should not override it.
      line.SetNameIfEmpty(
          GetDeviceXLineName(line.Id(), events_types_per_line[line.Id()]));
    });
    host_plane->ForEachLine([&](XLineBuilder line) {
      line.SetName(absl::StrCat("Host Threads/", line.Id()));
    });
    if (nvtx_plane) {
      nvtx_plane->ForEachLine([&](XLineBuilder line) {
        line.SetName(absl::StrCat("Host Threads/", line.Id(), "/NVTX"));
      });
    }
    size_t num_events = events_.size();
    VLOG(4) << "Flush: num_events: " << num_events;
    events_.clear();
    graph_launch_streams_.clear();
    aggregated_event_index_map_.clear();
    aggregated_event_occurrence_count_.clear();
    return num_events;
  }

  void GetDeviceCapabilities(int32_t device_ordinal,
                             XPlaneBuilder* device_plane) {
    device_plane->AddStatValue(*device_plane->GetOrCreateStatMetadata(
                                   GetStatTypeStr(StatType::kDevVendor)),
                               kDeviceVendorNvidia);

    CUdevice device;
    if (cuDeviceGet(&device, device_ordinal) != CUDA_SUCCESS) return;

    std::optional<std::string> device_name = GetDeviceName(device);
    if (device_name.has_value()) {
      device_plane->AddStatValue(*device_plane->GetOrCreateStatMetadata(
                                     GetStatTypeStr(StatType::kGpuDeviceName)),
                                 *device_name);
    }

    auto clock_rate_in_khz =
        GetDeviceAttribute(device, CU_DEVICE_ATTRIBUTE_CLOCK_RATE);
    if (clock_rate_in_khz) {
      device_plane->AddStatValue(
          *device_plane->GetOrCreateStatMetadata(
              GetStatTypeStr(StatType::kDevCapClockRateKHz)),
          *clock_rate_in_khz);
    }

    auto core_count =
        GetDeviceAttribute(device, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
    if (core_count) {
      device_plane->AddStatValue(
          *device_plane->GetOrCreateStatMetadata(
              GetStatTypeStr(StatType::kDevCapCoreCount)),
          *core_count);
    }

    auto mem_clock_khz =
        GetDeviceAttribute(device, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE);
    auto mem_bus_width_bits =
        GetDeviceAttribute(device, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH);
    if (mem_clock_khz && mem_bus_width_bits) {
      // Times 2 because HBM is DDR memory; it gets two data bits per each
      // data lane.
      auto memory_bandwidth =
          uint64_t{2} * (*mem_clock_khz) * 1000 * (*mem_bus_width_bits) / 8;
      device_plane->AddStatValue(
          *device_plane->GetOrCreateStatMetadata(
              GetStatTypeStr(StatType::kDevCapMemoryBandwidth)),
          memory_bandwidth);
    }

    size_t total_memory = 0;
    if (cuDeviceTotalMem(&total_memory, device) == CUDA_SUCCESS) {
      device_plane->AddStatValue(
          *device_plane->GetOrCreateStatMetadata(
              GetStatTypeStr(StatType::kDevCapMemorySize)),
          static_cast<uint64_t>(total_memory));
    }

    auto compute_capability_major = GetDeviceAttribute(
        device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
    if (compute_capability_major) {
      device_plane->AddStatValue(
          *device_plane->GetOrCreateStatMetadata(
              GetStatTypeStr(StatType::kDevCapComputeCapMajor)),
          *compute_capability_major);
    }
    auto compute_capability_minor = GetDeviceAttribute(
        device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
    if (compute_capability_minor) {
      device_plane->AddStatValue(
          *device_plane->GetOrCreateStatMetadata(
              GetStatTypeStr(StatType::kDevCapComputeCapMinor)),
          *compute_capability_minor);
    }

    auto max_threads_per_block =
        GetDeviceAttribute(device, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK);
    auto max_threads_per_sm = GetDeviceAttribute(
        device, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR);
    auto regs_per_block =
        GetDeviceAttribute(device, CU_DEVICE_ATTRIBUTE_REGISTERS_PER_BLOCK);
    auto regs_per_sm = GetDeviceAttribute(
        device, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR);
    auto warp_size = GetDeviceAttribute(device, CU_DEVICE_ATTRIBUTE_WARP_SIZE);
    auto shared_mem_per_block = GetDeviceAttribute(
        device, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK);
    auto shared_mem_per_sm = GetDeviceAttribute(
        device, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR);
    auto shared_mem_per_block_optin = GetDeviceAttribute(
        device, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN);

    // Precondition for calculating GPU occupancy is to have all of these
    // inputs. Otherwise, GPU occupancy will be left unset as 0%.
    if (core_count && compute_capability_major && compute_capability_minor &&
        max_threads_per_block && max_threads_per_sm && regs_per_block &&
        regs_per_sm && warp_size && shared_mem_per_block && shared_mem_per_sm &&
        shared_mem_per_block_optin) {
      device_properties_.computeMajor = *compute_capability_major;
      device_properties_.computeMinor = *compute_capability_minor;
      device_properties_.numSms = *core_count;
      device_properties_.maxThreadsPerBlock = *max_threads_per_block;
      device_properties_.maxThreadsPerMultiprocessor = *max_threads_per_sm;
      device_properties_.regsPerBlock = *regs_per_block;
      device_properties_.regsPerMultiprocessor = *regs_per_sm;
      device_properties_.warpSize = *warp_size;
      device_properties_.sharedMemPerBlock = *shared_mem_per_block;
      device_properties_.sharedMemPerMultiprocessor = *shared_mem_per_sm;
      device_properties_.sharedMemPerBlockOptin = *shared_mem_per_block_optin;
    }
  }

 private:
  uint64_t start_gpu_ns_ = 0;
  absl::Mutex m_;
  std::vector<CuptiTracerEvent> events_ TF_GUARDED_BY(m_);
  absl::flat_hash_map<uint32_t, int64_t> graph_launch_streams_
      TF_GUARDED_BY(m_);
  // Maps event name to the index of the event in the events_ vector.
  // It is in use when aggregating events into a single event was requested.
  absl::flat_hash_map<std::string, size_t> aggregated_event_index_map_
      TF_GUARDED_BY(m_);
  std::vector<int64_t> aggregated_event_occurrence_count_ TF_GUARDED_BY(m_);

  cudaOccDeviceProp device_properties_;
  absl::flat_hash_map<DeviceOccupancyParams, OccupancyStats> occupancy_cache_;
};

// Using two iterator of the CuptiTracerEvent queue to mark the current and
// last event in the queue. It will be used in multi-way merge sort by
// event's end time as the original per-thread queue is already sort by
// that.
class EventInQueue {
  using Iterator = CallbackAnnotationsAndEvents::EventQueue::Iterator;

 public:
  explicit EventInQueue(CallbackAnnotationsAndEvents::EventQueue& queue)
      : curr_(queue.begin()), last_(queue.end()) {}

  bool IsLast() const { return curr_ == last_; }

  EventInQueue& operator++() {
    ++curr_;
    return *this;
  }

  CuptiTracerEvent& Event() const {
    // Directly use *curr_ after base Iterator operator*() with const
    // modifier in seperate CL.
    auto it = curr_;
    return *it;
  }

  bool operator<(const EventInQueue& other) const {
    // Require this and other all not ends, i.e. curr_ != last_
    // for using in min heap
    return Event().end_time_ns > other.Event().end_time_ns;
  }

 private:
  CallbackAnnotationsAndEvents::EventQueue::Iterator curr_;
  CallbackAnnotationsAndEvents::EventQueue::Iterator last_;
};

using CudaGraphKeySpace =
    stream_executor::gpu::CudaGraphAnnotationRegistry::KeySpace;

// A key of CudaGraphAnnotationRegistry.
struct CommandBufferRegistryKey {
  uint32_t graph_id;
  uint64_t node_id;
  CudaGraphKeySpace space;
};

// Returns the registry key for a CUPTI record of a CUDA graph node: the
// template IDs on CUDA 13.4+, otherwise the executable graph IDs (CUDA
// 13.2-13.3, or a newer build on an older driver/CUPTI). nullopt if none.
std::optional<CommandBufferRegistryKey> GetCommandBufferRegistryKey(
    const CuptiTracerEvent& event) {
  if (event.source_graph_id != 0 && event.source_graph_node_id != 0) {
    return CommandBufferRegistryKey{event.source_graph_id,
                                    event.source_graph_node_id,
                                    CudaGraphKeySpace::kTemplateGraph};
  }
  // TODO(b/483450622): Delete once CUDA < 13.4 support is retired.
  if (event.graph_id != 0 && event.graph_node_id != 0) {
    return CommandBufferRegistryKey{event.graph_id, event.graph_node_id,
                                    CudaGraphKeySpace::kPre134ExecGraph};
  }
  return std::nullopt;
}

}  // namespace

void PmSamples::PopulateCounterLine(XPlaneBuilder* plane,
                                    uint64_t start_gpu_time_ns) {
  absl::flat_hash_map<std::string, int> skipped_nan_count_per_metric;
  XLineBuilder line = plane->GetOrCreateCounterLine();
  std::vector<std::pair<XEventMetadata*, XStatMetadata*>> counter_metadata;
  counter_metadata.reserve(metrics_.size());
  for (const auto& metric : metrics_) {
    std::string display_name = GetGpuProfileMetricName(metric);
    counter_metadata.emplace_back(plane->GetOrCreateEventMetadata(display_name),
                                  plane->GetOrCreateStatMetadata(metric));
  }
  for (auto& sampler_range : sampler_ranges_) {
    DCHECK_EQ(metrics_.size(), sampler_range.metric_values.size());
    for (int i = 0; i < sampler_range.metric_values.size(); ++i) {
      if (std::isnan(sampler_range.metric_values[i])) {
        ++skipped_nan_count_per_metric[counter_metadata[i].first->name()];
        continue;
      }
      XEventBuilder event = line.AddEvent(
          tsl::profiler::Timespan(
              tsl::profiler::NanoToPico(sampler_range.start_timestamp_ns -
                                        start_gpu_time_ns),
              0),
          *counter_metadata[i].first);
      event.AddStatValue(*counter_metadata[i].second,
                         sampler_range.metric_values[i]);
    }
  }
  for (const auto& [metric, count] : skipped_nan_count_per_metric) {
    plane->AddStatValue(
        *plane->GetOrCreateStatMetadata(tsl::profiler::GetStatTypeStr(
            tsl::profiler::StatType::kNanCounterEvents)),
        absl::StrFormat("Skipped %d NaN counter events for %s: ", count,
                        metric));
  }
}

size_t PmSamples::GetNumSamples() const { return sampler_ranges_.size(); }

const std::vector<std::string>& PmSamples::GetMetrics() const {
  return metrics_;
}

const std::vector<SamplerRange>& PmSamples::GetSamplerRanges() const {
  return sampler_ranges_;
}

int64_t PmSamples::GetDeviceId() const { return device_id_; }

void CuptiTraceCollector::OnTracerCollectedCallbackData(
    std::vector<CallbackAnnotationsAndEvents> callback_annotations_and_events,
    bool need_callback_events) {
  // Merge per-thread scope range id tree.
  for (auto& annotations_and_events : callback_annotations_and_events) {
    auto& per_thread_scope_range_id_tree =
        annotations_and_events.scope_range_id_tree();
    for (const auto [child_id, parent_id] : per_thread_scope_range_id_tree) {
      scope_range_id_tree_.insert({child_id, parent_id});
    }
    // Free resources earlier although it will be freed later if not here.
    per_thread_scope_range_id_tree.clear();
  }

  // Build merged annotation.
  std::priority_queue<EventInQueue> min_heap;
  for (auto& annotations_and_events : callback_annotations_and_events) {
    EventInQueue event_in_queue(annotations_and_events.event_queue());
    if (!event_in_queue.IsLast()) {
      min_heap.emplace(std::move(event_in_queue));
    }
  }
  while (!min_heap.empty()) {
    auto event_in_queue = min_heap.top();
    min_heap.pop();
    auto& event = event_in_queue.Event();
    absl::string_view deduped_annotation{};
    if (event.type == CuptiTracerEventType::Generic &&
        event.generic_info.cbid ==
            CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernelMultiDevice) {
      for (uint32_t device = 0; device < options_.num_gpus; ++device) {
        deduped_annotation =
            annotation_map_.Add(device, event.correlation_id, event.annotation,
                                event.nvtx_range, event.scope_range_id);
      }
    } else {
      deduped_annotation = annotation_map_.Add(
          event.device_id, event.correlation_id, event.annotation,
          event.nvtx_range, event.scope_range_id);
    }
    if (event.type == CuptiTracerEventType::CudaGraph && event.graph_id != 0 &&
        event.graph_node_id != 0) {
      if (!deduped_annotation.empty()) {
        graph_node_annotations_.insert(
            {{event.graph_id, event.graph_node_id}, deduped_annotation});
      }
    }
    if (IsCudaGraphLaunchCallback(event)) {
      RecordGraphLaunchStream(event.device_id, event.correlation_id,
                              event.stream_id);
    }
    // Clear the annotation and nvtx_range of the Callback API events, as they
    // are now in the combined AnnotationMap which will be used by the
    // Activity API events. Also those real string they referenced now will
    // soon be released in the below by annotations_and_events.Clear().
    event.annotation = "";
    event.nvtx_range = "";

    ++event_in_queue;
    if (!event_in_queue.IsLast()) {
      min_heap.emplace(std::move(event_in_queue));
    }
  }

  // If we are not collecting CPU events from Callback API, we can return now.
  if (!need_callback_events) {
    return;
  }

  size_t total_dropped_callback_event_count = 0;
  for (auto& annotations_and_events : callback_annotations_and_events) {
    for (auto& event : annotations_and_events.event_queue()) {
      AddEvent(std::move(event));
    }
    total_dropped_callback_event_count +=
        annotations_and_events.NumDroppedEvents();
    annotations_and_events.Clear();
  }
  if (total_dropped_callback_event_count > 0) {
    OnEventsDropped("total driver(callback) events reaches max",
                    total_dropped_callback_event_count);
  }
}

void CuptiTraceCollector::OnTracerCachedActivityBuffers(
    CuptiActivityBufferManager::CachedActivityBufferBatch activity_buffers) {
  size_t dropped_activity_event_count = 0;
  CuptiEventCollectorDelegate collector(
      *annotation_map(),
      [this](CuptiTracerEvent&& ev) { this->AddEvent(std::move(ev)); });
  AddActivityBufferListEventsTo(collector, activity_buffers,
                                options_.max_activity_api_events,
                                dropped_activity_event_count);
  if (dropped_activity_event_count > 0) {
    OnEventsDropped("total device(activity) events reaches max",
                    dropped_activity_event_count);
  }
}

// CuptiTraceCollectorImpl store the CuptiTracerEvents from CuptiTracer and
// eventually convert and filter them to XSpace.
// It also add support to handle cupti activity events for nvtx thread markers.
class CuptiTraceCollectorImpl : public CuptiTraceCollector {
 public:
  CuptiTraceCollectorImpl(const CuptiTracerCollectorOptions& option,
                          uint64_t start_walltime_ns, uint64_t start_gpu_ns)
      : CuptiTraceCollector(option),
        num_callback_events_(0),
        num_activity_events_(0),
        start_walltime_ns_(start_walltime_ns),
        start_gpu_ns_(start_gpu_ns),
        num_gpus_(option.num_gpus),
        per_device_collector_(num_gpus_) {
    for (auto& collector : per_device_collector_) {
      collector.set_start_gpu_ns(start_gpu_ns_);
    }
  }

  void RecordGraphLaunchStream(uint32_t device_id, uint32_t correlation_id,
                               int64_t stream_id) override {
    if (device_id >= num_gpus_) {
      return;
    }
    per_device_collector_[device_id].RecordGraphLaunchStream(correlation_id,
                                                             stream_id);
  }

  void AddEvent(CuptiTracerEvent&& event) override {
    if (event.device_id >= num_gpus_) {
      return;
    }
    if (event.source == CuptiTracerEventSource::DriverCallback) {
      num_callback_events_++;
    } else {
      num_activity_events_++;
    }
    if (event.type == CuptiTracerEventType::ThreadMarkerStart ||
        event.type == CuptiTracerEventType::ThreadMarkerEnd ||
        event.type == CuptiTracerEventType::MarkerData) {
      // Process the nvtx marker, merge thread range start/end if appropriate.
      // If merged, the event will contains the merged content, and be used for
      // followed AddEvent() processing.
      if (!AddNvtxMarker(event)) return;
    }

    // If this is a CudaGraphNodeMap event, we need to record the mapping from
    // graph_id/graph_node_id to orig_graph_id/orig_graph_node_id.
    if (event.type == CuptiTracerEventType::CudaGraphNodeMap) {
      cuda_graph_id_map_[event.graph_id] = event.cuda_graph_info.orig_graph_id;
      cuda_graph_node_id_map_[event.graph_id][event.graph_node_id] =
          event.cuda_graph_info.orig_graph_node_id;
      return;
    }

    // Resolve the per-node annotation recorded in CudaGraphAnnotationRegistry
    // (see GetCommandBufferRegistryKey), else fall back to the callback-based
    // map. It replaces the launch annotation but keeps its scope_range_id.
    if (event.source == CuptiTracerEventSource::Activity) {
      bool resolved_from_registry = false;
      auto& registry =
          stream_executor::gpu::CudaGraphAnnotationRegistry::Default();
      // `empty()` takes no lock, so sessions without command buffer telemetry
      // skip the lookup.
      if (!registry.empty()) {
        registry_was_non_empty_ = true;
        if (std::optional<CommandBufferRegistryKey> key =
                GetCommandBufferRegistryKey(event)) {
          // The string is only valid under the registry's reader lock, so copy
          // it into collector-owned storage.
          resolved_from_registry = registry.VisitNodeAnnotation(
              key->graph_id, key->node_id,
              [&](absl::string_view annotation) {
                event.annotation = string_deduper_.Dedup(annotation);
              },
              key->space);
          ++(resolved_from_registry ? num_records_resolved_
                                    : num_records_missed_with_graph_ids_);
        }
      }
      if (!resolved_from_registry &&
          (event.graph_id != 0 && event.graph_node_id != 0)) {
        // Rewrite the annotation of this inner node event in the cuda graph
        // device plane using callback-collected graph node annotations.
        auto orig_graph_id_it = cuda_graph_id_map_.find(event.graph_id);
        if (orig_graph_id_it != cuda_graph_id_map_.end()) {
          uint32_t orig_graph_id = orig_graph_id_it->second;
          const auto& node_id_2_orig = cuda_graph_node_id_map_[event.graph_id];
          auto orig_node_id_it = node_id_2_orig.find(event.graph_node_id);
          if (orig_node_id_it != node_id_2_orig.end()) {
            uint64_t orig_node_id = orig_node_id_it->second;
            auto annotation_it =
                graph_node_annotations_.find({orig_graph_id, orig_node_id});
            if (annotation_it != graph_node_annotations_.end()) {
              event.annotation = annotation_it->second;
            }
          }
        }
      }
    }
    per_device_collector_[event.device_id].AddDeviceEvent(
        std::move(event), options_.aggregated_tracing);
  }
  void OnEventsDropped(const std::string& reason,
                       uint32_t num_events) override {
    dropped_events_[reason] += num_events;
  }

  void Flush() override {}
  void ExportScopeRangeIdTree(XSpace* space) {
    if (scope_range_id_tree_.empty()) {
      return;
    }
    XPlaneBuilder plane(
        FindOrAddMutablePlaneWithName(space, kScopeRangeIdTreePlaneName));
    // No metadata is used for this plane, we just use the XStat to
    // transfer the map without break any existing proto.
    tensorflow::profiler::XStatMetadata metadata;
    int64_t last_id = 0;
    for (const auto& [child_id, parent_id] : scope_range_id_tree_) {
      metadata.set_id(child_id);
      plane.AddStatValue(metadata, parent_id);
      last_id = std::max({last_id, child_id, parent_id});
    }
    // Create a metadata entry with the last ID to avoid ID overlap if someone
    // adds a new ID to the plane.
    plane.GetOrCreateStatMetadata(last_id);
  }
  // Returns true if some GPU events are captured.
  bool Export(XSpace* space, uint64_t end_gpu_ns) override {
    LOG(INFO) << " GpuTracer has collected " << num_callback_events_
              << " callback api events and " << num_activity_events_
              << " activity events. " << ReportDroppedEvents();
    LOG(INFO) << " GpuTracer max callback_events: "
              << options_.max_callback_api_events
              << ", max activity events: " << options_.max_activity_api_events;
    if (std::string num_events_dropped_message = ReportNumEventsIfDropped();
        !num_events_dropped_message.empty()) {
      space->add_warnings(num_events_dropped_message);
    }
    ReportCommandBufferAnnotationResolution(space);
    ExportScopeRangeIdTree(space);
    size_t num_events = 0;
    XPlaneBuilder host_plane(
        FindOrAddMutablePlaneWithName(space, kCuptiDriverApiPlaneName));
    XPlaneBuilder nvtx_plane(
        FindOrAddMutablePlaneWithName(space, kCuptiActivityNvtxPlaneName));
    for (int device_ordinal = 0; device_ordinal < num_gpus_; ++device_ordinal) {
      std::string name = GpuPlaneName(device_ordinal);
      XPlaneBuilder device_plane(FindOrAddMutablePlaneWithName(space, name));
      device_plane.SetId(device_ordinal);
      VLOG(4) << "Creating plane for" << " name=" << name
              << " ordinal=" << device_ordinal;

      // Calculate device capabilities before flushing, so that device
      // properties are available to the occupancy calculator in Flush().
      per_device_collector_[device_ordinal].GetDeviceCapabilities(
          device_ordinal, &device_plane);
      num_events += per_device_collector_[device_ordinal].Flush(
          end_gpu_ns, &device_plane, &host_plane, &nvtx_plane,
          options_.aggregated_tracing);
      NormalizeTimeStamps(&device_plane, start_walltime_ns_);
    }
    NormalizeTimeStamps(&host_plane, start_walltime_ns_);
    return num_events > 0;
  }

  // Logs how many CUDA graph node records of the session resolved to a command
  // buffer node annotation. If the registry had annotations but none
  // resolved, a version mismatch (e.g. between the CUDA driver, runtime and
  // CUPTI) or a registry the writer doesn't share is likely, so it also warns
  // and adds the warning to `space`.
  void ReportCommandBufferAnnotationResolution(XSpace* space) {
    VLOG(1) << "Command buffer node annotations: resolved="
            << num_records_resolved_
            << " missed_with_graph_ids=" << num_records_missed_with_graph_ids_;
    if (!registry_was_non_empty_ || num_records_resolved_ > 0 ||
        num_records_missed_with_graph_ids_ == 0) {
      return;
    }
    std::string message = absl::StrCat(
        "None of the ", num_records_missed_with_graph_ids_,
        " CUDA graph node records with graph IDs resolved to a command "
        "buffer node annotation recorded by "
        "--xla_gpu_enable_command_buffer_telemetry, so they keep the command "
        "buffer launch annotation.");
    LOG(WARNING) << message;
    space->add_warnings(std::move(message));
  }

  std::string ReportDroppedEvents() {
    std::string result;
    for (const auto& dropped : dropped_events_) {
      absl::StrAppend(&result, " ", dropped.second, " events dropped because ",
                      dropped.first, ";");
    }
    if (!result.empty()) result.back() = '.';
    return result;
  }
  std::string ReportNumEventsIfDropped() override {
    std::string events_dropped = ReportDroppedEvents();
    if (events_dropped.empty()) return "";
    return absl::StrCat("Detected GPU events dropped on ",
                        tsl::port::Hostname(), ": Profiler has collected ",
                        num_callback_events_, " driver events and ",
                        num_activity_events_, " device events.",
                        events_dropped);
  }
  uint64_t GetProfileStartTimeNs() const override { return start_gpu_ns_; }

 private:
  size_t num_callback_events_ = 0;
  size_t num_activity_events_ = 0;
  absl::flat_hash_map<std::string, uint64_t> dropped_events_;
  uint64_t start_walltime_ns_;
  uint64_t start_gpu_ns_;
  int num_gpus_;
  uint32_t num_duplicate_nvtx_marker_start_ = 0;
  uint32_t num_unmatched_nvtx_marker_end_ = 0;
  // Map from graph_id to a map from graph_node_id to orig_graph_node_id
  absl::flat_hash_map<uint32_t, absl::flat_hash_map<uint64_t, uint64_t>>
      cuda_graph_node_id_map_;
  // Map from graph_id to original graph_id
  absl::flat_hash_map<uint32_t, uint32_t> cuda_graph_id_map_;
  // Owns marker data strings and the command buffer node annotations copied
  // out of `CudaGraphAnnotationRegistry`, which events keep views into.
  StringDeduper string_deduper_;
  // Command buffer node annotation lookups of the session, for
  // ReportCommandBufferAnnotationResolution().
  bool registry_was_non_empty_ = false;
  uint64_t num_records_resolved_ = 0;
  uint64_t num_records_missed_with_graph_ids_ = 0;

  // process the nvtx marker, a)cache range start event, or b)merge range end
  // with its corresponding start event. If merged, the event be updated with
  // the merged content and return true. If not merged, return false.
  bool AddNvtxMarker(CuptiTracerEvent& event) {
    const uint32_t marker_id = event.graph_id;
    auto it = nvtx_markers_.find(marker_id);
    if (event.type == CuptiTracerEventType::ThreadMarkerStart) {
      if (it == nvtx_markers_.end()) {
        // clear the marker data string.
        event.marker_data_info.marker_string = "";
        nvtx_markers_[marker_id] =
            std::make_unique<CuptiTracerEvent>(std::move(event));
      } else {
        LOG_IF(ERROR, ++num_duplicate_nvtx_marker_start_ < 100)
            << "Duplicate nvtx thread range start marker id: " << marker_id;
      }
    } else if (event.type == CuptiTracerEventType::ThreadMarkerEnd) {
      if (it != nvtx_markers_.end()) {
        it->second->type = CuptiTracerEventType::ThreadMarkerRange;
        it->second->end_time_ns = event.end_time_ns;
        it->second->graph_id = 0;
        event = std::move(*it->second);
        event.marker_data_info.marker_string =
            it->second->marker_data_info.marker_string;
        nvtx_markers_.erase(it);
        return true;  // The event is merged for further processing.
      } else {
        LOG_IF(ERROR, ++num_unmatched_nvtx_marker_end_ < 100)
            << "Unmatched nvtx thread range end marker id: " << marker_id;
      }
    } else if (event.type == CuptiTracerEventType::MarkerData) {
      if (it == nvtx_markers_.end()) {
        LOG_IF(ERROR, ++num_unmatched_nvtx_marker_end_ < 100)
            << "Unmatched marker data for marker id: " << marker_id;
      } else {
        if (!event.name.empty()) {
          it->second->marker_data_info.marker_string =
              string_deduper_.Dedup(event.name);
        }
      }
    }
    // No merged event is generated, return false.
    return false;
  }

  // Set the all XLines of specified XPlane to starting walltime.
  // Events time in both host and device planes are CUTPI timestamps.
  // We set initial CUPTI timestamp as start time for all lines to reflect
  // this fact. Eventually we change line start time to corresponding
  // start_walltime_ns to normalize with CPU wall time.
  static void NormalizeTimeStamps(XPlaneBuilder* plane,
                                  uint64_t start_walltime_ns) {
    plane->ForEachLine(
        [&](XLineBuilder line) { line.SetTimestampNs(start_walltime_ns); });
  }

  absl::FixedArray<PerDeviceCollector> per_device_collector_;
  absl::flat_hash_map<uint32_t, std::unique_ptr<CuptiTracerEvent>>
      nvtx_markers_;

  CuptiTraceCollectorImpl(const CuptiTraceCollectorImpl&) = delete;
  void operator=(const CuptiTraceCollectorImpl&) = delete;
};

std::unique_ptr<CuptiTraceCollector> CreateCuptiCollector(
    const CuptiTracerCollectorOptions& options, uint64_t start_walltime_ns,
    uint64_t start_gputime_ns) {
  return std::make_unique<CuptiTraceCollectorImpl>(options, start_walltime_ns,
                                                   start_gputime_ns);
}

}  // namespace profiler
}  // namespace xla
