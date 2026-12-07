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

#ifndef TENSORFLOW_LITE_DELEGATES_YNNPACK_GATED_DELTA_H_
#define TENSORFLOW_LITE_DELEGATES_YNNPACK_GATED_DELTA_H_

#include <memory>

#include "ynnpack/include/ynnpack.h"  // from @XNNPACK
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/delegates/ynnpack/utils.h"
#include "tensorflow/lite/delegates/ynnpack/ynnpack_delegate.h"

namespace slinky {
class thread_pool;
}  // namespace slinky

namespace tflite {
namespace ynnpack {

// Lowering for Gated DeltaNet ops (`odml.gated_delta_block` and
// `gated_delta_update`). Decode (`T == 1`) uses a direct recurrent step;
// prefill (`T > 1`) uses Chunked WY (`C in {16, 32, 64}`) with
// divide-and-conquer block lower-triangular inversion. Isolated singleton
// partitions run via `GatedDeltaDelegateKernel`, which host-loops long
// sequences (`T > window_seq_len`) over a fixed `O(1)`-node window subgraph.
//
// Numerical contracts:
// - Standalone `gated_delta_update` assumes contractive `beta * ||k||_2^2 <= 2`
//   (guaranteed in `odml.gated_delta_block`).
// - Masked/padded tokens must contain finite values (`Inf`/`NaN` in masked
//   slots is not cleared by multiply-masking).

// Returns `kGatedDeltaBlock` / `kGatedDeltaUpdate` for gated-delta composite
// or custom ops, or `kNone` otherwise.
CompositeOpType ClassifyGatedDeltaOp(const TfLiteRegistration* registration,
                                     const TfLiteNode* node);

// Returns true if a gated delta node has `T > 1` or a dynamic sequence
// (`dims_signature[seq_axis] == -1`) and should be isolated into a singleton
// `GatedDeltaDelegateKernel` partition.
bool ShouldIsolateGatedDeltaPartition(const TfLiteRegistration* registration,
                                      const TfLiteNode* node,
                                      TfLiteContext* context);

TfLiteStatus IsGatedDeltaSupported(const TfLiteRegistration* registration,
                                   const TfLiteNode* node,
                                   TfLiteContext* context);

// Lowers a grouped (non-isolated, typically `T == 1` decode) gated-delta node
// into a shared YNNPACK subgraph.
TfLiteStatus DefineGatedDeltaNode(TfLiteContext* context,
                                  ynn_subgraph_t subgraph,
                                  TensorToValueIdMap& tensor_to_value_id,
                                  const NodeInfo& node);

// Dedicated delegate kernel for isolated singleton gated-delta partitions
// (supporting async compilation and host-looped windowed prefill).
class GatedDeltaDelegateKernel {
 public:
  virtual ~GatedDeltaDelegateKernel() = default;
  virtual TfLiteStatus Init(TfLiteContext* context,
                            const TfLiteDelegateParams* params) = 0;
  virtual TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) = 0;
  virtual TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) = 0;
};

std::unique_ptr<GatedDeltaDelegateKernel> CreateGatedDeltaDelegateKernel(
    const TfLiteYNNPackDelegateOptions& options,
    slinky::thread_pool* thread_pool);

}  // namespace ynnpack
}  // namespace tflite

#endif  // TENSORFLOW_LITE_DELEGATES_YNNPACK_GATED_DELTA_H_
