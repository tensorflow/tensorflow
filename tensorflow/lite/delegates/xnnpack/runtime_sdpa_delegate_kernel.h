/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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
#ifndef TENSORFLOW_LITE_DELEGATES_XNNPACK_RUNTIME_SDPA_DELEGATE_KERNEL_H_
#define TENSORFLOW_LITE_DELEGATES_XNNPACK_RUNTIME_SDPA_DELEGATE_KERNEL_H_

#include <cstdint>
#include <memory>
#include <mutex>  // NOLINT: We don't have `absl::Mutex`.
#include <unordered_map>
#include <vector>

#include "xnnpack.h"  // from @XNNPACK
#include "pthreadpool.h"  // from @pthreadpool
#include "tensorflow/lite/core/c/common.h"

// NOLINTBEGIN(*-runtime-unneeded-pointer-stability-check): We use
// `std::unordered_map` and friends since we don't want to add a dependency on
// `absl`.

namespace tflite {
class Profiler;

namespace xnnpack {

// Returns true if `node` is an `odml.scaled_dot_product_attention` or
// `odml.sdpa_transposed` op (StableHLO composite or custom op).
bool IsOdmlSdpaNode(const TfLiteRegistration* registration,
                    const TfLiteNode* node);

// Validates (when `subgraph == nullptr`) or delegates (when
// `subgraph != nullptr`) static (no runtime active-token `param` input)
// `odml.scaled_dot_product_attention` and `odml.sdpa_transposed` ops inside
// the main XNNPACK subgraph.
TfLiteStatus VisitStaticSdpaNode(
    xnn_subgraph_t subgraph, TfLiteContext* context, int node_index,
    const TfLiteNode* node, const TfLiteRegistration* registration,
    const std::unordered_map<int, uint32_t>& input_output_tensors);

// Singleton delegate kernel for dynamic-length
// `odml.scaled_dot_product_attention` and `odml.sdpa_transposed` ops with a
// runtime active-sequence-length `param` input (4-input unmasked or 5-input
// masked, supporting both FP32 and BOOL masks). Wraps a private
// `xnn_runtime_t` sharing the delegate's workspace and threadpool so
// per-invocation reshaping along S stays local to the SDPA node without forcing
// full-model memory re-planning.
class RuntimeSdpaDelegateKernel {
 public:
  // Reusable scratch buffers shared across all dynamic SDPA kernels belonging
  // to the same Delegate (guarded by `Options::workspace_mutex`).
  struct Scratch {
    std::vector<float> k_scratch;
    std::vector<float> v_scratch;
    std::vector<float> mask_scratch;
  };

  struct Options {
    xnn_workspace_t workspace = nullptr;
    pthreadpool_t threadpool = nullptr;
    uint32_t runtime_flags = 0;
    bool consistent_arithmetic = false;
    std::shared_ptr<std::mutex>  // NOLINT: We don't have `absl::Mutex`.
        workspace_mutex;
    std::shared_ptr<Scratch> scratch;
    TfLiteStatus (*add_events_to_profiler)(Profiler*, xnn_runtime_t) = nullptr;
  };

  ~RuntimeSdpaDelegateKernel();

  // Returns true if `node` is a dynamic-length ODML SDPA op with a runtime
  // active-token parameter tensor.
  static bool IsRuntimeSdpaNode(const TfLiteContext* context,
                                const TfLiteRegistration* registration,
                                const TfLiteNode* node);

  // Checks the attributes, tensor types, and shapes of a dynamic SDPA node.
  static TfLiteStatus IsSupported(TfLiteContext* context,
                                  const TfLiteNode* node,
                                  const TfLiteRegistration* registration,
                                  int node_index);

  // Returns nullptr unless `params` describes a singleton supported dynamic
  // SDPA node.
  static std::unique_ptr<RuntimeSdpaDelegateKernel> Create(
      TfLiteContext* context, const TfLiteDelegateParams* params,
      Options options);

  TfLiteStatus Prepare(TfLiteContext* context);
  TfLiteStatus Invoke(TfLiteContext* context);

 private:
  class Impl;

  explicit RuntimeSdpaDelegateKernel(std::unique_ptr<Impl> impl);

  std::unique_ptr<Impl> impl_;
};

}  // namespace xnnpack
}  // namespace tflite

// NOLINTEND(*-runtime-unneeded-pointer-stability-check)

#endif  // TENSORFLOW_LITE_DELEGATES_XNNPACK_RUNTIME_SDPA_DELEGATE_KERNEL_H_
