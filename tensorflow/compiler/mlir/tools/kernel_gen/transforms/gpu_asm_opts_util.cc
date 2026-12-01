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

#include "tensorflow/compiler/mlir/tools/kernel_gen/transforms/gpu_asm_opts_util.h"

#include <string>
#include <utility>
#include <vector>

#include "xla/stream_executor/gpu/gpu_asm_opts.h"
#include "xla/xla.pb.h"

namespace mlir {
namespace kernel_gen {
namespace transforms {

stream_executor::GpuAsmOpts PtxOptsFromDebugOptions(
    const xla::DebugOptions& debug_options) {
  std::vector<std::string> extra_flags;
  if (debug_options.xla_gpu_generate_line_info()) {
    extra_flags.emplace_back("--generate-line-info");
  }
  if (debug_options.xla_gpu_generate_debug_info()) {
    extra_flags.emplace_back("--device-debug");
  }
  extra_flags.insert(extra_flags.end(),
                     debug_options.xla_gpu_ptx_compiler_extra_flags().begin(),
                     debug_options.xla_gpu_ptx_compiler_extra_flags().end());
  return stream_executor::GpuAsmOpts(
      debug_options.xla_gpu_disable_gpuasm_optimizations(),
      debug_options.xla_gpu_cuda_data_dir(), std::move(extra_flags));
}

}  // namespace transforms
}  // namespace kernel_gen
}  // namespace mlir
