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

#include "xla/stream_executor/gpu_device_info_for_tests.h"

#include <utility>

#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/core_info.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

stream_executor::DeviceDescription TestGpuDeviceInfo::RTXA6000DeviceInfo(
    stream_executor::GpuComputeCapability cc) {
  stream_executor::DeviceDescription b;
  b.set_gpu_compute_capability(cc);
  b.set_threads_per_block_limit(1024);
  b.set_threads_per_warp(32);
  b.set_shared_memory_per_block(48 * 1024);
  b.set_shared_memory_per_block_optin(99 * 1024);
  b.set_shared_memory_per_core(100 * 1024);
  b.set_threads_per_core_limit(1536);
  b.set_core_count(84);
  b.set_fpus_per_core(128);
  b.set_block_dim_limit_x(2'147'483'647);
  b.set_block_dim_limit_y(65535);
  b.set_block_dim_limit_z(65535);
  b.set_memory_bandwidth(768'096'000'000);
  b.set_l2_cache_size(6 * 1024 * 1024);
  b.set_clock_rate_ghz(1.410);
  b.set_device_memory_size(51'050'250'240);
  b.set_registers_per_core_limit(65536);
  b.set_registers_per_block_limit(65536);
  b.set_runtime_version(stream_executor::SemanticVersion{12, 4, 0});
  b.set_driver_version(stream_executor::SemanticVersion{12, 4, 0});
  return b;
}

stream_executor::DeviceDescription TestGpuDeviceInfo::A100SXMDeviceInfo(
    stream_executor::GpuComputeCapability cc) {
  stream_executor::DeviceDescription b;
  b.set_name("NVIDIA A100-SXM4-80GB");
  b.set_gpu_compute_capability(cc);
  b.set_threads_per_block_limit(1024);
  b.set_threads_per_warp(32);
  b.set_shared_memory_per_block(48 * 1024);
  b.set_shared_memory_per_block_optin(163 * 1024);
  b.set_shared_memory_per_core(164 * 1024);
  b.set_threads_per_core_limit(2048);
  b.set_core_count(108);
  b.set_block_dim_limit_x(2'147'483'647);
  b.set_block_dim_limit_y(65535);
  b.set_block_dim_limit_z(65535);
  b.set_memory_bandwidth(2'039'040'000'000);
  b.set_l2_cache_size(40 * 1024 * 1024);
  b.set_clock_rate_ghz(1.41);
  b.set_device_memory_size(85'100'068'864);
  b.set_registers_per_core_limit(65536);
  b.set_registers_per_block_limit(65536);
  b.set_runtime_version(stream_executor::SemanticVersion{12, 8, 0});
  b.set_driver_version(stream_executor::SemanticVersion{12, 8, 0});

  b.set_fpus_per_core(stream_executor::gpu::GetFpusPerCore(cc));
  stream_executor::DeviceInterconnectInfo interconnect_info;
  interconnect_info.active_links = 12;
  b.set_device_interconnect_info(std::move(interconnect_info));
  stream_executor::gpu::FillExecutionUnitDesc(cc, b.clock_rate_ghz(), b);
  return b;
}

stream_executor::DeviceDescription TestGpuDeviceInfo::H100SXMDeviceInfo(
    stream_executor::GpuComputeCapability cc) {
  stream_executor::DeviceDescription b;
  b.set_gpu_compute_capability(cc);
  b.set_threads_per_block_limit(1024);
  b.set_threads_per_warp(32);
  b.set_shared_memory_per_block(48 * 1024);
  b.set_shared_memory_per_block_optin(227 * 1024);
  b.set_shared_memory_per_core(228 * 1024);
  b.set_threads_per_core_limit(2048);
  b.set_core_count(132);
  b.set_block_dim_limit_x(2'147'483'647);
  b.set_block_dim_limit_y(65535);
  b.set_block_dim_limit_z(65535);
  b.set_memory_bandwidth(3'352'320'000'000);
  b.set_l2_cache_size(50 * 1024 * 1024);
  b.set_clock_rate_ghz(1.98);
  b.set_device_memory_size(84'978'434'048);
  b.set_registers_per_core_limit(65536);
  b.set_registers_per_block_limit(65536);
  b.set_runtime_version(stream_executor::SemanticVersion{12, 8, 0});
  b.set_driver_version(stream_executor::SemanticVersion{12, 8, 0});

  b.set_fpus_per_core(stream_executor::gpu::GetFpusPerCore(cc));
  stream_executor::DeviceInterconnectInfo interconnect_info;
  interconnect_info.active_links = 18;
  b.set_device_interconnect_info(std::move(interconnect_info));
  stream_executor::gpu::FillExecutionUnitDesc(cc, b.clock_rate_ghz(), b);
  return b;
}

stream_executor::DeviceDescription TestGpuDeviceInfo::B200SXMDeviceInfo(
    stream_executor::GpuComputeCapability cc) {
  stream_executor::DeviceDescription b;
  b.set_name("NVIDIA B200");
  b.set_gpu_compute_capability(cc);
  b.set_threads_per_block_limit(1024);
  b.set_threads_per_warp(32);
  b.set_shared_memory_per_block(128 * 1024);
  b.set_shared_memory_per_block_optin(227 * 1024);
  b.set_shared_memory_per_core(228 * 1024);
  b.set_threads_per_core_limit(2048);
  b.set_core_count(148);
  b.set_block_dim_limit_x(2'147'483'647);
  b.set_block_dim_limit_y(65535);
  b.set_block_dim_limit_z(65535);
  b.set_memory_bandwidth(8'796'093'022'208);
  b.set_l2_cache_size(126 * 1024 * 1024);
  b.set_clock_rate_ghz(1.965);
  b.set_device_memory_size(193'273'528'320);
  b.set_registers_per_core_limit(65536);
  b.set_registers_per_block_limit(65536);
  b.set_runtime_version(stream_executor::SemanticVersion{13, 2, 0});
  b.set_driver_version(stream_executor::SemanticVersion{13, 2, 0});

  b.set_fpus_per_core(stream_executor::gpu::GetFpusPerCore(cc));
  stream_executor::DeviceInterconnectInfo interconnect_info;
  interconnect_info.active_links = 18;
  b.set_device_interconnect_info(std::move(interconnect_info));
  stream_executor::gpu::FillExecutionUnitDesc(cc, b.clock_rate_ghz(), b);
  return b;
}

stream_executor::DeviceDescription TestGpuDeviceInfo::VRNVL72DeviceInfo(
    stream_executor::GpuComputeCapability cc) {
  stream_executor::DeviceDescription b;
  b.set_name("NVIDIA VR NVL72");
  b.set_gpu_compute_capability(cc);
  b.set_threads_per_block_limit(1024);
  b.set_threads_per_warp(32);
  b.set_shared_memory_per_block(48 * 1024);
  b.set_shared_memory_per_block_optin(227 * 1024);
  b.set_oversized_shared_memory_per_block(327 * 1024);
  b.set_shared_memory_per_core(228 * 1024);
  b.set_threads_per_core_limit(1024);
  b.set_core_count(212);
  b.set_block_dim_limit_x(2'147'483'647);
  b.set_block_dim_limit_y(65535);
  b.set_block_dim_limit_z(65535);
  b.set_memory_bandwidth(19'160'064'000'000);
  b.set_l2_cache_size(126 * 1024 * 1024);
  b.set_clock_rate_ghz(2.424);
  b.set_device_memory_size(299'103'551'488);
  b.set_registers_per_core_limit(65536);
  b.set_registers_per_block_limit(65536);
  b.set_runtime_version(stream_executor::SemanticVersion{13, 4, 0});
  b.set_driver_version(stream_executor::SemanticVersion{13, 4, 0});

  b.set_fpus_per_core(
      stream_executor::gpu::GetFpusPerCore(*cc.cuda_compute_capability()));
  stream_executor::gpu::FillExecutionUnitDesc(*cc.cuda_compute_capability(),
                                              b.clock_rate_ghz(), b);
  return b;
}

stream_executor::DeviceDescription TestGpuDeviceInfo::AMDMI210DeviceInfo() {
  const stream_executor::GpuComputeCapability cc(
      stream_executor::RocmComputeCapability("gfx90a"));
  stream_executor::DeviceDescription b;
  b.set_gpu_compute_capability(cc);
  b.set_threads_per_block_limit(1024);
  b.set_threads_per_warp(64);
  b.set_shared_memory_per_block(64 * 1024);
  b.set_shared_memory_per_block_optin(64 * 1024);
  b.set_shared_memory_per_core(64 * 1024);
  b.set_threads_per_core_limit(2048);
  b.set_core_count(104);
  b.set_block_dim_limit_x(2'147'483'647);
  b.set_block_dim_limit_y(65536);
  b.set_block_dim_limit_z(65536);
  b.set_memory_bandwidth(1'638'400'000'000);
  b.set_l2_cache_size(8 * 1024 * 1024);
  b.set_clock_rate_ghz(1.7);
  b.set_device_memory_size(67'628'957'696);
  b.set_registers_per_core_limit(131072);
  b.set_registers_per_block_limit(131072);
  b.set_runtime_version(stream_executor::SemanticVersion{7, 1, 0});
  b.set_driver_version(stream_executor::SemanticVersion{7, 1, 0});

  b.set_fpus_per_core(stream_executor::gpu::GetFpusPerCore(cc));
  stream_executor::gpu::FillExecutionUnitDesc(cc, b.clock_rate_ghz(), b);
  return b;
}

stream_executor::DeviceDescription TestGpuDeviceInfo::AMDMI300DeviceInfo() {
  const stream_executor::GpuComputeCapability cc(
      stream_executor::RocmComputeCapability("gfx942"));
  stream_executor::DeviceDescription b;
  b.set_gpu_compute_capability(cc);
  b.set_threads_per_block_limit(1024);
  b.set_threads_per_warp(64);
  b.set_shared_memory_per_block(64 * 1024);
  b.set_shared_memory_per_block_optin(64 * 1024);
  b.set_shared_memory_per_core(64 * 1024);
  b.set_threads_per_core_limit(2048);
  b.set_core_count(304);
  b.set_block_dim_limit_x(2'147'483'647);
  b.set_block_dim_limit_y(65536);
  b.set_block_dim_limit_z(65536);
  b.set_memory_bandwidth(5'300'000'000'000);
  b.set_l2_cache_size(4 * 1024 * 1024);
  b.set_clock_rate_ghz(2.1);
  b.set_device_memory_size(int64_t{192} * 1024 * 1024 * 1024);
  b.set_registers_per_core_limit(131072);
  b.set_registers_per_block_limit(131072);
  b.set_runtime_version(stream_executor::SemanticVersion{7, 1, 0});
  b.set_driver_version(stream_executor::SemanticVersion{7, 1, 0});

  b.set_fpus_per_core(stream_executor::gpu::GetFpusPerCore(cc));
  stream_executor::gpu::FillExecutionUnitDesc(cc, b.clock_rate_ghz(), b);
  return b;
}

stream_executor::DeviceDescription TestGpuDeviceInfo::AMDMI350DeviceInfo() {
  const stream_executor::GpuComputeCapability cc(
      stream_executor::RocmComputeCapability("gfx950"));
  stream_executor::DeviceDescription b;
  b.set_gpu_compute_capability(cc);
  b.set_threads_per_block_limit(1024);
  b.set_threads_per_warp(64);
  b.set_shared_memory_per_block(160 * 1024);
  b.set_shared_memory_per_block_optin(160 * 1024);
  b.set_shared_memory_per_core(160 * 1024);
  b.set_threads_per_core_limit(2048);
  b.set_core_count(256);
  b.set_block_dim_limit_x(2'147'483'647);
  b.set_block_dim_limit_y(65536);
  b.set_block_dim_limit_z(65536);
  // Keep in sync with GetRocmMemoryBandwidth in rocm_memory_bandwidth.cc.
  b.set_memory_bandwidth(7'782'000'000'000);
  b.set_l2_cache_size(4 * 1024 * 1024);
  b.set_clock_rate_ghz(2.2);
  b.set_device_memory_size(270'566'162'432);
  b.set_registers_per_core_limit(131072);
  b.set_registers_per_block_limit(131072);
  b.set_runtime_version(stream_executor::SemanticVersion{7, 1, 0});
  b.set_driver_version(stream_executor::SemanticVersion{7, 1, 0});

  b.set_fpus_per_core(stream_executor::gpu::GetFpusPerCore(cc));
  stream_executor::gpu::FillExecutionUnitDesc(cc, b.clock_rate_ghz(), b);
  return b;
}

stream_executor::DeviceDescription TestGpuDeviceInfo::AMDRX7900DeviceInfo() {
  const stream_executor::GpuComputeCapability cc(
      stream_executor::RocmComputeCapability("gfx1100"));
  stream_executor::DeviceDescription b;
  b.set_gpu_compute_capability(cc);
  b.set_threads_per_block_limit(1024);
  b.set_threads_per_warp(32);
  b.set_shared_memory_per_block(64 * 1024);
  b.set_shared_memory_per_block_optin(64 * 1024);
  b.set_shared_memory_per_core(64 * 1024);
  b.set_threads_per_core_limit(2048);
  b.set_core_count(96);
  b.set_block_dim_limit_x(2'147'483'647);
  b.set_block_dim_limit_y(2'147'483'647);
  b.set_block_dim_limit_z(2'147'483'647);
  b.set_memory_bandwidth(960'000'000'000);
  b.set_l2_cache_size(6 * 1024 * 1024);
  b.set_clock_rate_ghz(2.5);
  b.set_device_memory_size(24'000'000'000);
  b.set_registers_per_block_limit(196608);
  b.set_runtime_version(stream_executor::SemanticVersion{7, 1, 0});
  b.set_driver_version(stream_executor::SemanticVersion{7, 1, 0});

  // RDNA3 is not in the ROCm table, so picks up 128 through the fallback.
  // Routing it through the lookup anyway keeps every device here on one path.
  b.set_fpus_per_core(stream_executor::gpu::GetFpusPerCore(cc));
  stream_executor::gpu::FillExecutionUnitDesc(cc, b.clock_rate_ghz(), b);
  return b;
}

stream_executor::DeviceDescription TestGpuDeviceInfo::CudaOrRocmDeviceInfo() {
#if defined(TENSORFLOW_USE_ROCM)
  return AMDMI210DeviceInfo();
#else
  return RTXA6000DeviceInfo();
#endif  // GOOGLE_CUDA
}

}  // namespace gpu
}  // namespace xla
