/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_CUDNN_CUSTOM_CALL_COMPILER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_CUDNN_CUSTOM_CALL_COMPILER_H_

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/stream_executor.h"

namespace xla {
namespace gpu {

// Compile cuDNN custom calls to binaries and serialize them.
// Also adjust them in HLO to have correct workspace size.
class CuDnnCustomCallCompiler : public HloModulePass {
 public:
  explicit CuDnnCustomCallCompiler(
      se::StreamExecutor* absl_nullable stream_exec,
      const se::DeviceDescription& gpu_device_info,
      BinaryMap& compilation_results)
      : stream_exec_(stream_exec),
        gpu_device_info_(gpu_device_info),
        compilation_results_(compilation_results) {}

  absl::string_view name() const override {
    return "cudnn-custom-call-compiler";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  se::StreamExecutor* absl_nullable stream_exec_;
  const se::DeviceDescription& gpu_device_info_;
  BinaryMap& compilation_results_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_CUDNN_CUSTOM_CALL_COMPILER_H_
