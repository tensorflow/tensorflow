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

#include "tensorflow/lite/delegates/ynnpack/gated_delta.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ynnpack/include/ynnpack.h"  // from @XNNPACK
#include "absl/algorithm/container.h"
#include "absl/types/span.h"
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "slinky/base/ref_count.h"  // from @slinky
#include "slinky/base/thread_pool.h"  // from @slinky
#include "tensorflow/lite/builtin_ops.h"
#include "tensorflow/lite/core/c/builtin_op_data.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/delegates/ynnpack/utils.h"
#include "tensorflow/lite/delegates/ynnpack/ynnpack_delegate.h"
#include "tensorflow/lite/kernels/kernel_util.h"

// Lowers `gated_delta_update` (core recurrence) and `odml.gated_delta_block`
// (pre-norm/gates + core recurrence + gated RMSNorm).
//
// 1. Gated Delta Rule Recurrence (batch b, value head h, key head
//    hk = h / (H_v / H_k), step t = 0..T-1; computed in FP32):
//      g_t     = clamp(g_raw[b, h, t], -104, 0)  // exp(-104) == 0 in FP32
//      beta_t  = max(beta_raw[b, h, t], 0)
//      S_dec   = exp(g_t) * S_{t-1}              // [D_k, D_v]
//      delta_t = beta_t * (v_t - k_t^T S_dec)    // [D_v]
//      S_t     = S_dec + k_t delta_t^T           // [D_k, D_v]
//      o_t     = q_t^T S_t                       // [D_v]
//    `odml.gated_delta_block` wraps this with `conv_out -> (q, k, v)` + scaled
//    L2-norm, `zba -> (z, b, a)` + `beta = sigmoid(b)` /
//    `g = -exp(a_log) * softplus(a + dt_bias)`, and gated RMSNorm on `o`.
//
// 2. Padding Invariance:
//    Multiplying `q_t, k_t, v_t, beta_t, g_t` by `mask_t in {0, 1}` makes
//    masked steps an exact state identity with `o_t = 0` for finite inputs.
//
// 3. Decode (`T == 1`): direct 2-dot + elementwise step.
//
// 4. Prefill Chunked WY Form (`T > 1`, `C in {16, 32, 64}`):
//    Zero-pads T to `N * C` when `T % C != 0`. Per chunk c (i, j in 0..C-1):
//      gamma[i]   = sum_{m <= i} g[m]                 // via `g_row @ U_ones`
//      D[i, j]    = exp(min(gamma[i] - gamma[j], 0))
//      L[i, j]    = (beta[i] * k[i] . k[j]) * D[i, j] * 1_{j < i}
//      A          = (I + L)^{-1}                      // unit lower-triangular
//      v_local    = A @ (beta * v)                    // [C, D_v]
//      k_cumdecay = A @ (beta * exp(gamma) * k)       // [C, D_k]
//      attn_intra = (Q @ K^T) * D * 1_{j <= i}        // [C, C]
//      k_scaled^T = K^T * D[C-1, :],  exp_g_last = exp(gamma)[C-1]
//    Inter-chunk transition (3 batched GEMMs per chunk):
//      [attn_inter; v_prime] = concat([Q * exp(gamma); k_cumdecay]) @ S_c
//      v_new                 = v_local - v_prime
//      o_c                   = attn_intra @ v_new + attn_inter
//      S_{c+1}               = k_scaled^T @ v_new + exp_g_last * S_c
//
// 5. Divide-and-Conquer Block Lower-Triangular Inversion (`A = (I + L)^{-1}`):
//    Nilpotent Neumann doubling overflows FP32 at C = 32/64 on correlated keys
//    (`binom(62, 31) ~ 4.65e17`). Instead, recursively invert `16 -> 32 -> 64`
//    via `A_21 = -U_22^{-1} L_21 U_11^{-1}` with 3 masked doubling steps for
//    the 16x16 base (`A_2 = I - L*M(1)`, `A_{2s} = A_s - (A_s@(L*M(s)))@A_s`).
//
// 6. Host-Looped Windowed Prefill (`GatedDeltaDelegateKernel`):
//    Isolated singleton partitions run in a dedicated delegate kernel. When
//    `T > T_win = W * 64` and both `output` and `new_state` are partition
//    outputs, it compiles an `O(1)`-node window subgraph and loops
//    `ceil(T / T_win)` windows in `Eval` (otherwise it uses the unrolled
//    lowering, where YNNPACK DCEs an unused output):
//    - `gated_delta_update` (`W = 1`, `T_win = 64`): native 4D layout with
//      zero `make_reshape` barriers, binding full windows zero-copy via
//      `ynn_set_external_value_data_v2` for any `B >= 1`.
//    - `odml.gated_delta_block` (`W = 4`, `T_win = 256`): zero-copy for full
//      `B == 1` windows, dense scratch for `B > 1` or partial tails (with a
//      synthetic `[1, T_win]` `tail_mask` when no user `valid_mask` exists).
//    - Skips fully-masked windows on the host and ping-pongs state without
//      aliasing (handling in-place `state_in == state_out` buffers).

namespace tflite {
namespace ynnpack {
namespace {

struct GatedDeltaDims {
  size_t batch = 0;
  size_t num_k_heads = 0;
  size_t num_v_heads = 0;
  size_t seq_len = 0;
  size_t head_k_dim = 0;
  size_t head_v_dim = 0;
  int optional_input_index = kTfLiteOptionalTensor;
};

// NOTE: This is NOT the maximum supported prefill length. Isolated prefill
// partitions (`T > T_win`) run through `GatedDeltaDelegateKernel`'s
// host-looped window runtime, which has a fixed `O(1)` node count and supports
// arbitrary `T`. `kMaxUnrolledSeqLen` only caps the rare unrolled fallback
// (isolated nodes whose `output` / `new_state` is unused, or whose cross-role
// input aliasing declines chunking), where the graph grows linearly with
// `T / 64` chunks; it bounds Slinky AST depth and compile time (8192 / 64 =
// 128 chunks).
constexpr int kMaxUnrolledSeqLen = 8192;

constexpr size_t kChunkSize = 64;
constexpr size_t kUpdateChunksPerWindow = 1;
constexpr size_t kBlockChunksPerWindow = 4;
static_assert(kUpdateChunksPerWindow == 1,
              "Update chunked dispatch assumes W = 1 strided 4D I/O.");

// Lower bound on log-decay `g`. In IEEE FP32, `exp(-104.0f) == 0.0f`
// bit-identically (and YNNPACK `exp_fp32` underflows below `-88.03f`), so
// clamping `g` to `[-104, 0]` preserves all single-step decays exactly while
// bounding `gamma` prefix sums to `[-104*C, 0]` (preventing FP32 cancellation
// on mixed large/small `g` and eliminating `(-Inf) - (-Inf) = NaN`).
constexpr float kMinDecayLog = -104.0f;

constexpr size_t kTriangularInvBase = 16;

size_t SelectGatedDeltaChunkSize(size_t seq_len) {
  if (seq_len <= 16) return 16;
  if (seq_len <= 32) return 32;
  return kChunkSize;
}

enum BlockInput {
  kBlockConvOut = 0,
  kBlockZba = 1,
  kBlockALog = 2,
  kBlockDtBias = 3,
  kBlockNormWeight = 4,
  kBlockState = 5,
  kBlockRequiredInputs = 6,  // Optional `valid_mask` is input 6.
  kBlockMaxInputs = 7,
};

enum UpdateInput {
  kUpdateQ = 0,
  kUpdateK = 1,
  kUpdateV = 2,
  kUpdateBeta = 3,
  kUpdateG = 4,
  kUpdateState = 5,
  kUpdateRequiredInputs = 6,  // Optional `valid_len` is input 6.
  kUpdateMaxInputs = 7,
};

static_assert(
    static_cast<int>(kBlockState) == static_cast<int>(kUpdateState) &&
        static_cast<int>(kBlockRequiredInputs) ==
            static_cast<int>(kUpdateRequiredInputs) &&
        static_cast<int>(kBlockMaxInputs) == static_cast<int>(kUpdateMaxInputs),
    "Block and Update must share required/max input and state slots.");

enum GatedDeltaOutput {
  kOutputData = 0,
  kOutputState = 1,
  kNumOutputs = 2,
};

struct GatedDeltaBlockAttributes {
  float eps = 1e-6f;
  float norm_eps = 1e-6f;
  bool use_sigmoid_gate = false;
};

// -----------------------------------------------------------------------------
// Validation & Op-Matching Helpers
// -----------------------------------------------------------------------------

bool IsFloatType(TfLiteType type) {
  return type == kTfLiteFloat32 || type == kTfLiteFloat16 ||
         type == kTfLiteBFloat16;
}

const char* GetCustomOrCompositeName(const TfLiteRegistration* registration,
                                     const TfLiteNode* node) {
  if (registration == nullptr || node == nullptr) {
    return nullptr;
  }
  if (registration->builtin_code == kTfLiteBuiltinCustom) {
    return registration->custom_name;
  }
  if (registration->builtin_code == kTfLiteBuiltinStablehloComposite &&
      node->builtin_data != nullptr) {
    return static_cast<const TfLiteStablehloCompositeParams*>(
               node->builtin_data)
        ->name;
  }
  return nullptr;
}

}  // namespace

CompositeOpType ClassifyGatedDeltaOp(const TfLiteRegistration* registration,
                                     const TfLiteNode* node) {
  const char* name = GetCustomOrCompositeName(registration, node);
  if (name == nullptr) {
    return CompositeOpType::kNone;
  }
  if (std::strcmp(name, "odml.gated_delta_block") == 0) {
    return CompositeOpType::kGatedDeltaBlock;
  }
  if (std::strcmp(name, "gated_delta_update") == 0 ||
      std::strcmp(name, "custom_call.gated_delta_update") == 0 ||
      std::strcmp(name, "odml.gated_delta_update") == 0) {
    return CompositeOpType::kGatedDeltaUpdate;
  }
  return CompositeOpType::kNone;
}

namespace {

bool ValidateFloatTensor(const TfLiteTensor& tensor) {
  return IsFloatType(tensor.type) && IsTensorSupported(tensor) &&
         tensor.dims != nullptr;
}

bool HasValidInputAllocation(const TfLiteTensor& tensor) {
  if (tensor.allocation_type == kTfLiteMemNone) {
    return false;
  }
  if (IsConstant(tensor) && tensor.data.raw == nullptr) {
    return false;
  }
  return true;
}

bool HasDims(const TfLiteTensor& tensor,
             std::initializer_list<int64_t> expected) {
  if (tensor.dims == nullptr ||
      tensor.dims->size != static_cast<int>(expected.size())) {
    return false;
  }
  int d = 0;
  for (int64_t dim : expected) {
    if (static_cast<int64_t>(tensor.dims->data[d++]) != dim) {
      return false;
    }
  }
  return true;
}

bool ValidateTensorNumElements(const TfLiteTensor& tensor,
                               int64_t expected_elements) {
  if (tensor.dims == nullptr || tensor.dims->size < 0 ||
      tensor.dims->size > YNN_MAX_TENSOR_RANK) {
    return false;
  }
  int64_t count = 1;
  for (int d = 0; d < tensor.dims->size; ++d) {
    const int dim = tensor.dims->data[d];
    if (dim <= 0 || count > expected_elements / dim) {
      return false;
    }
    count *= dim;
  }
  return count == expected_elements;
}

bool ValidateStateDtype(const flexbuffers::Map& flexbuffer_map) {
  const flexbuffers::Reference ref = flexbuffer_map["state_dtype"];
  if (ref.IsNull()) {
    return true;
  }
  return ref.IsString() && ref.AsString().str() == "float32";
}

bool ParsePositiveFiniteFloat(const flexbuffers::Reference& ref, float* out) {
  if (ref.IsNull()) {
    return true;
  }
  if (!ref.IsNumeric()) {
    return false;
  }
  const double v = ref.AsDouble();
  if (!std::isfinite(v) || !(v > 0.0) ||
      v > static_cast<double>(std::numeric_limits<float>::max())) {
    return false;
  }
  const float vf = static_cast<float>(v);
  if (!(vf > 0.0f)) {
    return false;
  }
  *out = vf;
  return true;
}

std::optional<GatedDeltaBlockAttributes> ParseBlockAttributes(
    const flexbuffers::Map& flexbuffer_map) {
  if (!ValidateStateDtype(flexbuffer_map)) {
    return std::nullopt;
  }
  GatedDeltaBlockAttributes attrs;
  if (!ParsePositiveFiniteFloat(flexbuffer_map["eps"], &attrs.eps) ||
      !ParsePositiveFiniteFloat(flexbuffer_map["norm_eps"], &attrs.norm_eps)) {
    return std::nullopt;
  }
  std::string gate_type = "silu";
  const flexbuffers::Reference output_gate_ref =
      flexbuffer_map["output_gate_type"];
  const flexbuffers::Reference gate_act_ref = flexbuffer_map["gate_activation"];
  if (!output_gate_ref.IsNull()) {
    if (!output_gate_ref.IsString()) {
      return std::nullopt;
    }
    gate_type = output_gate_ref.AsString().str();
  } else if (!gate_act_ref.IsNull()) {
    if (!gate_act_ref.IsString()) {
      return std::nullopt;
    }
    gate_type = gate_act_ref.AsString().str();
  }
  if (gate_type == "sigmoid") {
    attrs.use_sigmoid_gate = true;
  } else if (gate_type == "silu" || gate_type == "swish") {
    attrs.use_sigmoid_gate = false;
  } else {
    return std::nullopt;
  }
  return attrs;
}

// Validates index bounds, output aliasing, dtypes, and state/new_state checks
// shared by `odml.gated_delta_block` and `gated_delta_update`.
TfLiteStatus ValidateCommonGatedDeltaTensors(TfLiteContext* context,
                                             absl::Span<const int> inputs,
                                             absl::Span<const int> outputs,
                                             bool validate_output_shapes,
                                             int* optional_input_index) {
  if (context == nullptr) {
    return kTfLiteError;
  }
  TF_LITE_ENSURE(context, inputs.size() == kBlockRequiredInputs ||
                              inputs.size() == kBlockMaxInputs);
  TF_LITE_ENSURE_EQ(context, outputs.size(), static_cast<size_t>(kNumOutputs));

  for (size_t i = 0; i < kBlockRequiredInputs; ++i) {
    TF_LITE_ENSURE(context,
                   inputs[i] >= 0 && inputs[i] < context->tensors_size);
  }
  *optional_input_index = kTfLiteOptionalTensor;
  if (inputs.size() == kBlockMaxInputs &&
      inputs[kBlockRequiredInputs] != kTfLiteOptionalTensor) {
    const int idx = inputs[kBlockRequiredInputs];
    TF_LITE_ENSURE(context, idx >= 0 && idx < context->tensors_size);
    *optional_input_index = idx;
  }
  for (int out_idx : outputs) {
    TF_LITE_ENSURE(context, out_idx >= 0 && out_idx < context->tensors_size);
  }
  // Reject output-to-output and output-to-input tensor aliasing.
  TF_LITE_ENSURE(context, outputs[kOutputData] != outputs[kOutputState]);
  for (int out_idx : outputs) {
    for (size_t i = 0; i < kBlockRequiredInputs; ++i) {
      TF_LITE_ENSURE(context, out_idx != inputs[i]);
    }
    if (*optional_input_index != kTfLiteOptionalTensor) {
      TF_LITE_ENSURE(context, out_idx != *optional_input_index);
    }
  }

  for (size_t i = 0; i < kBlockRequiredInputs; ++i) {
    const TfLiteTensor& t = context->tensors[inputs[i]];
    TF_LITE_ENSURE(context,
                   ValidateFloatTensor(t) && HasValidInputAllocation(t));
  }
  const TfLiteTensor& state = context->tensors[inputs[kBlockState]];
  const TfLiteTensor& output = context->tensors[outputs[kOutputData]];
  const TfLiteTensor& new_state = context->tensors[outputs[kOutputState]];
  TF_LITE_ENSURE(context, ValidateFloatTensor(output));
  TF_LITE_ENSURE(context, ValidateFloatTensor(new_state));
  TF_LITE_ENSURE_EQ(context, output.type, context->tensors[inputs[0]].type);
  TF_LITE_ENSURE_EQ(context, state.type, kTfLiteFloat32);
  TF_LITE_ENSURE_EQ(context, new_state.type, kTfLiteFloat32);
  TF_LITE_ENSURE_EQ(context, state.dims->size, 4);

  if (validate_output_shapes) {
    TF_LITE_ENSURE(
        context,
        HasDims(new_state, {state.dims->data[0], state.dims->data[1],
                            state.dims->data[2], state.dims->data[3]}));
  }
  return kTfLiteOk;
}

// Validates inputs/outputs and extracts dimensions for
// `odml.gated_delta_block`. `validate_output_shapes` should be true during
// delegation support checks and false during `Prepare()` rebuilds (when TFLite
// output tensors still hold their pre-resize shapes until `ynn_reshape_runtime`
// runs).
TfLiteStatus ExtractAndValidateBlockDims(TfLiteContext* context,
                                         absl::Span<const int> inputs,
                                         absl::Span<const int> outputs,
                                         bool validate_output_shapes,
                                         GatedDeltaDims* dims_out) {
  int optional_idx = kTfLiteOptionalTensor;
  TF_LITE_ENSURE_STATUS(ValidateCommonGatedDeltaTensors(
      context, inputs, outputs, validate_output_shapes, &optional_idx));

  const TfLiteTensor& conv_out = context->tensors[inputs[kBlockConvOut]];
  const TfLiteTensor& zba = context->tensors[inputs[kBlockZba]];
  const TfLiteTensor& a_log = context->tensors[inputs[kBlockALog]];
  const TfLiteTensor& dt_bias = context->tensors[inputs[kBlockDtBias]];
  const TfLiteTensor& norm_weight = context->tensors[inputs[kBlockNormWeight]];
  const TfLiteTensor& state = context->tensors[inputs[kBlockState]];
  const TfLiteTensor& output = context->tensors[outputs[kOutputData]];

  TF_LITE_ENSURE_EQ(context, zba.type, conv_out.type);
  TF_LITE_ENSURE_EQ(context, conv_out.dims->size, 3);

  const int64_t batch = conv_out.dims->data[0];
  const int64_t seq_len = conv_out.dims->data[1];
  const int64_t conv_dim = conv_out.dims->data[2];
  const int64_t num_v_heads = state.dims->data[1];
  const int64_t head_k_dim = state.dims->data[2];
  const int64_t head_v_dim = state.dims->data[3];

  TF_LITE_ENSURE(context, batch > 0 && seq_len > 0 && num_v_heads > 0 &&
                              head_k_dim > 0 && head_v_dim > 0);
  TF_LITE_ENSURE_EQ(context, static_cast<int64_t>(state.dims->data[0]), batch);

  const int64_t value_dim = num_v_heads * head_v_dim;
  TF_LITE_ENSURE(context,
                 conv_dim > value_dim && (conv_dim - value_dim) % 2 == 0);
  const int64_t key_dim = (conv_dim - value_dim) / 2;
  TF_LITE_ENSURE(context, key_dim > 0 && key_dim % head_k_dim == 0);
  const int64_t num_k_heads = key_dim / head_k_dim;
  TF_LITE_ENSURE(context, num_k_heads > 0 && num_v_heads % num_k_heads == 0);

  TF_LITE_ENSURE(context,
                 HasDims(zba, {batch, seq_len, value_dim + 2 * num_v_heads}));
  TF_LITE_ENSURE(context, ValidateTensorNumElements(a_log, num_v_heads));
  TF_LITE_ENSURE(context, ValidateTensorNumElements(dt_bias, num_v_heads));
  TF_LITE_ENSURE(context, ValidateTensorNumElements(norm_weight, head_v_dim));

  if (validate_output_shapes) {
    TF_LITE_ENSURE(context, HasDims(output, {batch, seq_len, value_dim}));
  }

  if (optional_idx != kTfLiteOptionalTensor) {
    const TfLiteTensor& valid_mask = context->tensors[optional_idx];
    TF_LITE_ENSURE(context, valid_mask.dims != nullptr &&
                                HasValidInputAllocation(valid_mask));
    TF_LITE_ENSURE(context, valid_mask.type == kTfLiteBool ||
                                ValidateFloatTensor(valid_mask));
    TF_LITE_ENSURE(context, HasDims(valid_mask, {batch, seq_len}) ||
                                (batch == 1 && HasDims(valid_mask, {seq_len})));
  }

  *dims_out = {static_cast<size_t>(batch),
               static_cast<size_t>(num_k_heads),
               static_cast<size_t>(num_v_heads),
               static_cast<size_t>(seq_len),
               static_cast<size_t>(head_k_dim),
               static_cast<size_t>(head_v_dim),
               optional_idx};
  return kTfLiteOk;
}

TfLiteStatus ExtractAndValidateUpdateDims(TfLiteContext* context,
                                          absl::Span<const int> inputs,
                                          absl::Span<const int> outputs,
                                          bool validate_output_shapes,
                                          GatedDeltaDims* dims_out) {
  int optional_idx = kTfLiteOptionalTensor;
  TF_LITE_ENSURE_STATUS(ValidateCommonGatedDeltaTensors(
      context, inputs, outputs, validate_output_shapes, &optional_idx));

  const TfLiteTensor& q = context->tensors[inputs[kUpdateQ]];
  const TfLiteTensor& k = context->tensors[inputs[kUpdateK]];
  const TfLiteTensor& v = context->tensors[inputs[kUpdateV]];
  const TfLiteTensor& beta = context->tensors[inputs[kUpdateBeta]];
  const TfLiteTensor& g = context->tensors[inputs[kUpdateG]];
  const TfLiteTensor& state = context->tensors[inputs[kUpdateState]];
  const TfLiteTensor& core_out = context->tensors[outputs[kOutputData]];

  TF_LITE_ENSURE_EQ(context, q.dims->size, 4);
  TF_LITE_ENSURE_EQ(context, v.dims->size, 4);

  const int64_t batch = v.dims->data[0];
  const int64_t num_v_heads = v.dims->data[1];
  const int64_t seq_len = v.dims->data[2];
  const int64_t head_v_dim = v.dims->data[3];
  const int64_t num_k_heads = q.dims->data[1];
  const int64_t head_k_dim = q.dims->data[3];

  TF_LITE_ENSURE(context, batch > 0 && seq_len > 0 && head_k_dim > 0 &&
                              head_v_dim > 0 && num_k_heads > 0 &&
                              num_v_heads >= num_k_heads &&
                              num_v_heads % num_k_heads == 0);
  TF_LITE_ENSURE(context,
                 HasDims(q, {batch, num_k_heads, seq_len, head_k_dim}));
  TF_LITE_ENSURE(context,
                 HasDims(k, {batch, num_k_heads, seq_len, head_k_dim}));
  TF_LITE_ENSURE(context,
                 HasDims(state, {batch, num_v_heads, head_k_dim, head_v_dim}));

  if (validate_output_shapes) {
    TF_LITE_ENSURE(
        context, HasDims(core_out, {batch, num_v_heads, seq_len, head_v_dim}));
  }

  auto check_gate_shape = [&](const TfLiteTensor& gate) {
    return HasDims(gate, {batch, num_v_heads, seq_len}) ||
           HasDims(gate, {batch, num_v_heads, seq_len, 1});
  };
  TF_LITE_ENSURE(context, check_gate_shape(beta));
  TF_LITE_ENSURE(context, check_gate_shape(g));

  if (optional_idx != kTfLiteOptionalTensor) {
    const TfLiteTensor& valid_len = context->tensors[optional_idx];
    TF_LITE_ENSURE(context, IsTensorSupported(valid_len) &&
                                !IsQuantized(valid_len) &&
                                valid_len.type == kTfLiteInt32 &&
                                valid_len.dims != nullptr &&
                                HasValidInputAllocation(valid_len));
    TF_LITE_ENSURE(context, HasDims(valid_len, {batch}) ||
                                (batch == 1 && HasDims(valid_len, {})));
  }

  *dims_out = {static_cast<size_t>(batch),
               static_cast<size_t>(num_k_heads),
               static_cast<size_t>(num_v_heads),
               static_cast<size_t>(seq_len),
               static_cast<size_t>(head_k_dim),
               static_cast<size_t>(head_v_dim),
               optional_idx};
  return kTfLiteOk;
}

// -----------------------------------------------------------------------------
// Sticky-Status Subgraph Builder
// -----------------------------------------------------------------------------

// Thin wrapper over `ynn_subgraph_t` for writing the lowering as math.
//
// YNNPACK's C API makes every op take a pre-declared `uint32_t` output value
// ID by pointer and return a `ynn_status` that must be checked. Written
// directly, the ~150+ node Chunked WY lowering would be dominated by
// `uint32_t x = YNN_INVALID_VALUE_ID;` declarations and per-op status checks.
// `SubgraphBuilder` instead:
// - returns each op's output value ID, so expressions compose
//   (`b.Mul(b.Exp(g), state)`);
// - keeps a sticky `TfLiteStatus`: after the first failure every op is a
//   no-op returning `YNN_INVALID_VALUE_ID`, and the caller checks `status()`
//   once at the end;
// - gives every op the same optional trailing `out` parameter: by default it
//   defines a new internal value, and passing an existing (e.g. external
//   output) value ID writes the result there.
class SubgraphBuilder {
 public:
  SubgraphBuilder(TfLiteContext* context, ynn_subgraph_t subgraph)
      : context_(context), subgraph_(subgraph) {}

  TfLiteStatus status() const { return status_; }
  bool ok() const { return status_ == kTfLiteOk; }

  void Ensure(bool condition) {
    if (ok() && !condition) {
      status_ = kTfLiteError;
    }
  }

  uint32_t LoadTensor(TensorToValueIdMap& tensor_to_value_id, int tensor_index,
                      bool to_fp32 = false, uint32_t* raw_id_out = nullptr) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    const uint32_t id = GetOrCreateValueId(context_, subgraph_,
                                           tensor_to_value_id, tensor_index);
    if (id == YNN_INVALID_VALUE_ID) {
      status_ = kTfLiteError;
      return YNN_INVALID_VALUE_ID;
    }
    if (raw_id_out != nullptr) {
      *raw_id_out = id;
    }
    if (to_fp32 && context_->tensors[tensor_index].type != kTfLiteFloat32) {
      return Convert(id, ynn_type_fp32);
    }
    return id;
  }

  uint32_t ScalarFp32(double value) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    uint32_t out = YNN_INVALID_VALUE_ID;
    RecordStatus(
        DefineScalarConstant(context_, subgraph_, ynn_type_fp32, value, &out));
    return out;
  }

  uint32_t ConstantFp32(absl::Span<const size_t> dims, const float* data) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    uint32_t out = YNN_INVALID_VALUE_ID;
    RecordYnn(ynn_define_tensor(subgraph_, ynn_type_fp32, dims.size(),
                                dims.data(), data, YNN_VALUE_FLAG_COPY_DATA,
                                &out));
    return out;
  }

  uint32_t DefineExternalInput(ynn_type type, absl::Span<const size_t> dims,
                               uint32_t external_id) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    RecordYnn(ynn_define_tensor(subgraph_, type, dims.size(), dims.data(),
                                /*data=*/nullptr, YNN_VALUE_FLAG_EXTERNAL_INPUT,
                                &external_id));
    return external_id;
  }

  uint32_t Unary(ynn_unary_operator op, uint32_t a,
                 uint32_t out = YNN_INVALID_VALUE_ID) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    RecordYnn(ynn_define_unary(subgraph_, op, a, &out, /*flags=*/0));
    return out;
  }

  uint32_t Binary(ynn_binary_operator op, uint32_t a, uint32_t b,
                  uint32_t out = YNN_INVALID_VALUE_ID) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    RecordYnn(ynn_define_binary(subgraph_, op, a, b, &out, /*flags=*/0));
    return out;
  }

  uint32_t Add(uint32_t a, uint32_t b, uint32_t out = YNN_INVALID_VALUE_ID) {
    return Binary(ynn_binary_add, a, b, out);
  }
  uint32_t Sub(uint32_t a, uint32_t b, uint32_t out = YNN_INVALID_VALUE_ID) {
    return Binary(ynn_binary_subtract, a, b, out);
  }
  uint32_t Mul(uint32_t a, uint32_t b, uint32_t out = YNN_INVALID_VALUE_ID) {
    return Binary(ynn_binary_multiply, a, b, out);
  }
  uint32_t Min(uint32_t a, uint32_t b, uint32_t out = YNN_INVALID_VALUE_ID) {
    return Binary(ynn_binary_min, a, b, out);
  }
  uint32_t Max(uint32_t a, uint32_t b, uint32_t out = YNN_INVALID_VALUE_ID) {
    return Binary(ynn_binary_max, a, b, out);
  }
  // Emits `min(max(x, lo), hi)`, which YNNPACK fuses into `ternary::clamp`.
  uint32_t Clamp(uint32_t x, float lo, float hi,
                 uint32_t out = YNN_INVALID_VALUE_ID) {
    return Min(Max(x, ScalarFp32(lo)), ScalarFp32(hi), out);
  }

  uint32_t Exp(uint32_t a, uint32_t out = YNN_INVALID_VALUE_ID) {
    return Unary(ynn_unary_exp, a, out);
  }
  uint32_t Neg(uint32_t a, uint32_t out = YNN_INVALID_VALUE_ID) {
    return Unary(ynn_unary_negate, a, out);
  }
  uint32_t Sigmoid(uint32_t a, uint32_t out = YNN_INVALID_VALUE_ID) {
    return Unary(ynn_unary_sigmoid, a, out);
  }
  uint32_t Abs(uint32_t a, uint32_t out = YNN_INVALID_VALUE_ID) {
    return Unary(ynn_unary_abs, a, out);
  }
  uint32_t Log1p(uint32_t a, uint32_t out = YNN_INVALID_VALUE_ID) {
    return Unary(ynn_unary_log1p, a, out);
  }
  uint32_t Rsqrt(uint32_t a, uint32_t out = YNN_INVALID_VALUE_ID) {
    return Unary(ynn_unary_rsqrt, a, out);
  }

  uint32_t Convert(uint32_t a, ynn_type dst_type,
                   uint32_t out = YNN_INVALID_VALUE_ID) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    RecordYnn(ynn_define_convert(subgraph_, a, dst_type, &out, /*flags=*/0));
    return out;
  }

  uint32_t Dot(uint32_t a, uint32_t b, uint32_t c = YNN_INVALID_VALUE_ID,
               uint32_t out = YNN_INVALID_VALUE_ID) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    RecordYnn(ynn_define_dot(subgraph_, /*num_k_dims=*/1, a, b, c, &out,
                             /*flags=*/0));
    return out;
  }

  uint32_t ReduceSumSquaredKeepDims(uint32_t a, int32_t axis,
                                    uint32_t out = YNN_INVALID_VALUE_ID) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    RecordYnn(ynn_define_reduce(subgraph_, ynn_reduce_sum_squared,
                                /*num_axes=*/1, &axis, a, YNN_INVALID_VALUE_ID,
                                &out, YNN_NODE_FLAG_KEEP_DIMS));
    return out;
  }

  uint32_t Reshape(uint32_t a, absl::Span<const size_t> dims,
                   uint32_t out = YNN_INVALID_VALUE_ID) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    RecordYnn(ynn_define_static_reshape(subgraph_, dims.size(), dims.data(), a,
                                        &out, /*flags=*/0));
    return out;
  }

  uint32_t SplitDim(uint32_t a, int32_t axis, absl::Span<const size_t> splits,
                    uint32_t out = YNN_INVALID_VALUE_ID) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    RecordYnn(ynn_define_split_dim(subgraph_, axis, splits.size(),
                                   splits.data(), a, &out, /*flags=*/0));
    return out;
  }

  uint32_t FuseDim(uint32_t a, int32_t axis, size_t axes_count,
                   uint32_t out = YNN_INVALID_VALUE_ID) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    RecordYnn(
        ynn_define_fuse_dim(subgraph_, axis, axes_count, a, &out, /*flags=*/0));
    return out;
  }

  uint32_t ExpandDims(uint32_t a, int32_t axis,
                      uint32_t out = YNN_INVALID_VALUE_ID) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    RecordYnn(ynn_define_static_expand_dims(subgraph_, /*num_new_axes=*/1,
                                            &axis, a, &out, /*flags=*/0));
    return out;
  }

  uint32_t Broadcast(uint32_t a, absl::Span<const size_t> dims,
                     uint32_t out = YNN_INVALID_VALUE_ID) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    RecordYnn(ynn_define_static_broadcast(subgraph_, dims.size(), dims.data(),
                                          a, &out, /*flags=*/0));
    return out;
  }

  // Marks extent-1 `axis` as a broadcast dimension (a zero-copy alias), adding
  // a reshape-time `extent == 1` check when the extent is dynamic.
  uint32_t BroadcastAxis(uint32_t a, int32_t axis,
                         uint32_t out = YNN_INVALID_VALUE_ID) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    RecordYnn(ynn_define_broadcast(subgraph_, /*num_axes=*/1, &axis, a, &out,
                                   /*flags=*/0));
    return out;
  }

  uint32_t Transpose(uint32_t a, absl::Span<const int32_t> perm,
                     uint32_t flags = 0, uint32_t out = YNN_INVALID_VALUE_ID) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    RecordYnn(ynn_define_static_transpose(subgraph_, perm.size(), perm.data(),
                                          a, &out, flags));
    return out;
  }

  uint32_t SliceAxis(uint32_t a, int32_t axis, int64_t begin, int64_t end,
                     uint32_t out = YNN_INVALID_VALUE_ID) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    const int64_t stride = 1;
    RecordYnn(ynn_define_static_slice(subgraph_, /*num_axes=*/1, &axis, &begin,
                                      &end, &stride, a, &out, /*flags=*/0));
    return out;
  }

  uint32_t SliceDropAxis(uint32_t a, int32_t axis, int64_t index,
                         uint32_t out = YNN_INVALID_VALUE_ID) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    RecordYnn(ynn_define_static_slice(subgraph_, /*num_axes=*/1, &axis, &index,
                                      /*ends=*/nullptr, /*strides=*/nullptr, a,
                                      &out, YNN_NODE_FLAG_SLICE_DIMS));
    return out;
  }

  uint32_t Slice2DBlock(uint32_t a, int64_t row_begin, int64_t row_end,
                        int64_t col_begin, int64_t col_end,
                        uint32_t out = YNN_INVALID_VALUE_ID) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    const int32_t axes[2] = {-2, -1};
    const int64_t begins[2] = {row_begin, col_begin};
    const int64_t ends[2] = {row_end, col_end};
    const int64_t strides[2] = {1, 1};
    RecordYnn(ynn_define_static_slice(subgraph_, /*num_axes=*/2, axes, begins,
                                      ends, strides, a, &out, /*flags=*/0));
    return out;
  }

  uint32_t PadAxis(uint32_t a, int32_t axis, int64_t pre_pad, int64_t post_pad,
                   uint32_t padding_id = YNN_INVALID_VALUE_ID,
                   uint32_t out = YNN_INVALID_VALUE_ID) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    RecordYnn(ynn_define_static_pad(subgraph_, /*num_axes=*/1, &axis, &pre_pad,
                                    &post_pad, a, padding_id, &out,
                                    /*flags=*/0));
    return out;
  }

  uint32_t Concat(int32_t axis, absl::Span<const uint32_t> inputs,
                  uint32_t out = YNN_INVALID_VALUE_ID) {
    if (!ok()) return YNN_INVALID_VALUE_ID;
    RecordYnn(ynn_define_concatenate(subgraph_, axis, inputs.size(),
                                     inputs.data(), &out, /*flags=*/0));
    return out;
  }

 private:
  void RecordYnn(ynn_status s) {
    if (s != ynn_status_success) {
      TF_LITE_MAYBE_KERNEL_LOG(context_, "YNNPACK op failed with status %d", s);
      status_ = kTfLiteError;
    }
  }

  void RecordStatus(TfLiteStatus s) {
    if (s != kTfLiteOk) {
      status_ = s;
    }
  }

  TfLiteContext* context_;
  ynn_subgraph_t subgraph_;
  TfLiteStatus status_ = kTfLiteOk;
};

// Swaps axes 1 and 2 (`[B, T, H, ...]` <-> `[B, H, T, ...]`) for rank 3 or 4.
// `YNN_NODE_FLAG_KEEP_DIMS` aliases zero-copy when `T` is a broadcast dim.
uint32_t SwapSeqAndHeadAxes(SubgraphBuilder& b, uint32_t input_id) {
  return b.Transpose(input_id, {2, 1}, YNN_NODE_FLAG_KEEP_DIMS);
}

// Repeats `head_axis` (`H_k`) by `heads_per_kv = H_v / H_k` for GQA
// (`repeat_interleave`).
uint32_t RepeatHeadsInterleave(SubgraphBuilder& b, int32_t head_axis,
                               size_t rank, size_t heads_per_kv,
                               uint32_t input_id) {
  if (heads_per_kv == 1) {
    return input_id;
  }
  const int32_t expand_axis = head_axis + 1;
  const uint32_t expanded = b.ExpandDims(input_id, expand_axis);
  std::array<size_t, YNN_MAX_TENSOR_RANK> bcast_dims{};
  bcast_dims[expand_axis] = heads_per_kv;
  const uint32_t broadcasted =
      b.Broadcast(expanded, absl::MakeConstSpan(bcast_dims.data(), rank + 1));
  return b.FuseDim(broadcasted, head_axis, /*axes_count=*/2);
}

// Computes `x * rsqrt(sum(x^2, axis=-1) * sum_scale + eps) * post_scale`.
// Shared by scaled L2-norm (`sum_scale = 1`) and RMSNorm (`sum_scale = 1/D_v`).
uint32_t DefineNormLastDim(SubgraphBuilder& b, uint32_t input_id,
                           double sum_scale, float eps,
                           uint32_t post_scale_id = YNN_INVALID_VALUE_ID) {
  uint32_t stat = b.ReduceSumSquaredKeepDims(input_id, /*axis=*/-1);
  if (sum_scale != 1.0) {
    stat = b.Mul(stat, b.ScalarFp32(sum_scale));
  }
  uint32_t inv_norm = b.Rsqrt(b.Add(stat, b.ScalarFp32(eps)));
  if (post_scale_id != YNN_INVALID_VALUE_ID) {
    inv_norm = b.Mul(inv_norm, post_scale_id);
  }
  return b.Mul(input_id, inv_norm);
}

// -----------------------------------------------------------------------------
// Divide-and-Conquer Unit Lower-Triangular Matrix Inversion: A = (I + L)^{-1}
// -----------------------------------------------------------------------------

// Base case (`16x16`, Section 5): 3 masked block-doubling steps (s in {2,4,8}).
uint32_t InvertUnitLowerTriangular16(SubgraphBuilder& b, uint32_t l_id) {
  constexpr size_t kBase = kTriangularInvBase;
  const size_t mask_dims[2] = {kBase, kBase};

  auto off_block_mask = [&](size_t step) {
    std::array<float, kBase * kBase> mask{};
    const size_t block = 2 * step;
    for (size_t i = 0; i < kBase; ++i) {
      for (size_t j = 0; j < i; ++j) {
        if ((i / block) == (j / block) && (i % block) >= step &&
            (j % block) < step) {
          mask[i * kBase + j] = 1.0f;
        }
      }
    }
    return b.ConstantFp32(mask_dims, mask.data());
  };

  std::array<float, kBase * kBase> eye{};
  for (size_t i = 0; i < kBase; ++i) {
    eye[i * kBase + i] = 1.0f;
  }
  const uint32_t eye_id = b.ConstantFp32(mask_dims, eye.data());

  // Step 1: exact 2x2 diagonal inverses `A_2 = I - L * M_off(1)`.
  uint32_t cur_a = b.Sub(eye_id, b.Mul(l_id, off_block_mask(1)));

  // Steps 2, 4, 8: `A_{2s} = A_s - (A_s @ (L * M_off(s))) @ A_s`.
  for (size_t step : {size_t{2}, size_t{4}, size_t{8}}) {
    const uint32_t l_off = b.Mul(l_id, off_block_mask(step));
    const uint32_t corr = b.Dot(b.Dot(cur_a, l_off), cur_a);
    cur_a = b.Sub(cur_a, corr);
  }
  return cur_a;
}

// Computes lower-left off-diagonal inverse `-(u_bot_inv @ (l_bot_left @
// u_top_inv))`.
uint32_t MergeLowerTriangularOffDiag(SubgraphBuilder& b, uint32_t u_bot_inv_id,
                                     uint32_t l_bot_left_id,
                                     uint32_t u_top_inv_id) {
  return b.Neg(b.Dot(u_bot_inv_id, b.Dot(l_bot_left_id, u_top_inv_id)));
}

// Assembles `[[u00, 0], [a10, u11]]` (`[..., 2S, 2S]`) from `[..., S, S]`
// blocks (works for both 3D `[M, S, S]` and 4D `[B, H_v, S, S]`).
uint32_t AssembleLowerTriangularBlock(SubgraphBuilder& b, int64_t half_size,
                                      uint32_t u00_id, uint32_t a10_id,
                                      uint32_t u11_id) {
  const uint32_t top_row =
      b.PadAxis(u00_id, /*axis=*/-1, /*pre_pad=*/0, /*post_pad=*/half_size);
  const uint32_t bot_row = b.Concat(/*axis=*/-1, {a10_id, u11_id});
  return b.Concat(/*axis=*/-2, {top_row, bot_row});
}

// Computes `(I + L)^{-1}` for strictly lower-triangular `l_id` (`[..., C, C]`,
// power-of-2 `C >= 16`) via batched 16x16 base inversion and bottom-up block
// merges (`16 -> 32 -> 64 -> ...`, Section 5). `batch0_extent` is axis 0's
// extent (`M` in 3D or `B` in 4D).
uint32_t InvertUnitLowerTriangular(SubgraphBuilder& b, size_t batch0_extent,
                                   size_t chunk_size, uint32_t l_id) {
  constexpr size_t kBase = kTriangularInvBase;
  b.Ensure(chunk_size >= kBase && (chunk_size & (chunk_size - 1)) == 0);
  if (!b.ok()) return YNN_INVALID_VALUE_ID;
  if (chunk_size == kBase) {
    return InvertUnitLowerTriangular16(b, l_id);
  }

  const int64_t m = static_cast<int64_t>(batch0_extent);
  const size_t num_base_blocks = chunk_size / kBase;
  auto slice_axis0 = [&](uint32_t src, size_t idx) {
    const int64_t i = static_cast<int64_t>(idx);
    return (m == 1) ? b.ExpandDims(b.SliceDropAxis(src, /*axis=*/0, i),
                                   /*axis=*/0)
                    : b.SliceAxis(src, /*axis=*/0, i * m, (i + 1) * m);
  };

  // 1. Batch all `C / 16` diagonal 16x16 blocks along axis 0 and invert them
  //    together.
  constexpr int64_t kBaseI64 = static_cast<int64_t>(kBase);
  std::vector<uint32_t> diag16_inputs(num_base_blocks);
  for (size_t blk = 0; blk < num_base_blocks; ++blk) {
    const int64_t off = static_cast<int64_t>(blk * kBase);
    diag16_inputs[blk] =
        b.Slice2DBlock(l_id, off, off + kBaseI64, off, off + kBaseI64);
  }
  const uint32_t diag16_inv =
      InvertUnitLowerTriangular16(b, b.Concat(/*axis=*/0, diag16_inputs));

  std::vector<uint32_t> blocks(num_base_blocks);
  for (size_t blk = 0; blk < num_base_blocks; ++blk) {
    blocks[blk] = slice_axis0(diag16_inv, blk);
  }

  auto batch_axis0 = [&](absl::Span<const uint32_t> xs) {
    return (xs.size() == 1) ? xs[0] : b.Concat(/*axis=*/0, xs);
  };

  // 2. Bottom-up hierarchical merge: double block size `16 -> 32 -> 64 ...`
  //    via `A_bot_left = -U_bot^{-1} @ (L_bot_left @ U_top^{-1})`.
  for (size_t blk_size = kBase; blk_size < chunk_size; blk_size *= 2) {
    b.Ensure(blocks.size() % 2 == 0);
    if (!b.ok()) return YNN_INVALID_VALUE_ID;
    const size_t num_pairs = blocks.size() / 2;
    const int64_t size_i64 = static_cast<int64_t>(blk_size);

    std::vector<uint32_t> l_off_blocks(num_pairs);
    std::vector<uint32_t> u_top_blocks(num_pairs);
    std::vector<uint32_t> u_bot_blocks(num_pairs);
    for (size_t p = 0; p < num_pairs; ++p) {
      const int64_t top_off = static_cast<int64_t>(2 * p * blk_size);
      const int64_t bot_off = top_off + size_i64;
      l_off_blocks[p] = b.Slice2DBlock(l_id, bot_off, bot_off + size_i64,
                                       top_off, top_off + size_i64);
      u_top_blocks[p] = blocks[2 * p];
      u_bot_blocks[p] = blocks[2 * p + 1];
    }

    const uint32_t off_batched = MergeLowerTriangularOffDiag(
        b, batch_axis0(u_bot_blocks), batch_axis0(l_off_blocks),
        batch_axis0(u_top_blocks));

    std::vector<uint32_t> next_blocks(num_pairs);
    for (size_t p = 0; p < num_pairs; ++p) {
      const uint32_t a_off =
          (num_pairs == 1) ? off_batched : slice_axis0(off_batched, p);
      next_blocks[p] = AssembleLowerTriangularBlock(
          b, size_i64, u_top_blocks[p], a_off, u_bot_blocks[p]);
    }
    blocks = std::move(next_blocks);
  }

  b.Ensure(blocks.size() == 1);
  return b.ok() ? blocks[0] : YNN_INVALID_VALUE_ID;
}

// -----------------------------------------------------------------------------
// Core Gated Delta Rule Lowering (Decode T == 1 & Chunked WY Prefill T > 1)
// -----------------------------------------------------------------------------

struct GatedDeltaCoreInputs {
  GatedDeltaDims dims;

  // All tensors are FP32:
  //   q, k:             [B, H_k, T, D_k]
  //   v:                [B, H_v, T, D_v]
  //   beta, g:          [B, H_v, T]
  //   state:            [B, H_v, D_k, D_v]
  //   valid_mask_b1t:   optional [B, 1, T] in {0.0f, 1.0f} (or
  //                     YNN_INVALID_VALUE_ID if unmasked).
  uint32_t q_id = YNN_INVALID_VALUE_ID;
  uint32_t k_id = YNN_INVALID_VALUE_ID;
  uint32_t v_id = YNN_INVALID_VALUE_ID;
  uint32_t beta_id = YNN_INVALID_VALUE_ID;
  uint32_t g_id = YNN_INVALID_VALUE_ID;
  uint32_t state_id = YNN_INVALID_VALUE_ID;
  uint32_t valid_mask_b1t_id = YNN_INVALID_VALUE_ID;
  bool qk_already_masked = false;
};

struct ChunkedWyFactors {
  uint32_t qk_inter = YNN_INVALID_VALUE_ID;
  uint32_t v_local = YNN_INVALID_VALUE_ID;
  uint32_t attn_intra = YNN_INVALID_VALUE_ID;
  uint32_t k_scaled_t = YNN_INVALID_VALUE_ID;
  uint32_t exp_g_last = YNN_INVALID_VALUE_ID;

  template <typename Fn>
  ChunkedWyFactors Map(Fn&& fn) const {
    return {fn(qk_inter), fn(v_local), fn(attn_intra), fn(k_scaled_t),
            fn(exp_g_last)};
  }
};

// Decode fast path (`T == 1`, Section 3): 2-dot + elementwise, zero loops.
// Shape-polymorphic in `B`. `BroadcastAxis` marks the sequence axis of every
// input as a broadcast dimension (as static `T == 1` shapes already are),
// which the outer product needs in dynamic-shape partitions, and fails
// `ynn_reshape_runtime` if `T != 1` (rather than silently broadcasting when
// `T` happens to equal `D_k`).
uint32_t DefineGatedDeltaDecodeStep(SubgraphBuilder& b, uint32_t q_id,
                                    uint32_t k_id, uint32_t v_id,
                                    uint32_t beta_id, uint32_t g_id,
                                    uint32_t state_id, uint32_t core_out_id,
                                    uint32_t state_out_id) {
  auto seq1 = [&](uint32_t id) { return b.BroadcastAxis(id, /*axis=*/2); };
  q_id = seq1(q_id);
  k_id = seq1(k_id);
  v_id = seq1(v_id);
  // `[B, H_v, 1] -> [B, H_v, 1, 1]`.
  const uint32_t decay = b.Exp(b.ExpandDims(seq1(g_id), /*axis=*/3));
  const uint32_t beta_4d = b.ExpandDims(seq1(beta_id), /*axis=*/3);
  const uint32_t s_decayed = b.Mul(state_id, decay);
  const uint32_t kv_mem = b.Dot(k_id, s_decayed);
  const uint32_t delta = b.Mul(b.Sub(v_id, kv_mem), beta_4d);
  // Outer product `k^T [B, H_v, D_k, 1] * delta [B, H_v, 1, D_v]`.
  const uint32_t k_col = b.Transpose(k_id, {-1, -2}, YNN_NODE_FLAG_KEEP_DIMS);
  const uint32_t next_state =
      b.Add(s_decayed, b.Mul(k_col, delta), state_out_id);
  return b.Dot(q_id, next_state, YNN_INVALID_VALUE_ID, core_out_id);
}

// Stage A core: computes intra-chunk WY factors on `[..., C, ...]` tensors
// (works identically for 4D `[B, H_v, C, ...]` when `N == 1` — avoiding
// `make_reshape` on external I/O — and 3D `[M, C, ...]` when `N > 1`).
ChunkedWyFactors ComputeChunkedWyFactors(SubgraphBuilder& b,
                                         size_t batch0_extent, size_t C,
                                         uint32_t q_id, uint32_t k_id,
                                         uint32_t v_id, uint32_t beta_col_id,
                                         uint32_t g_row_id, uint32_t zero_id) {
  // Constant C x C triangular matrices:
  //   U_ones[j, i]      = 1_{j <= i}  (`g_row @ U_ones` computes cumsum(g))
  //   strict_tril[i, j] = 1_{j < i}
  //   causal_tril[i, j] = 1_{j <= i}
  std::vector<float> u_ones(C * C, 0.0f);
  std::vector<float> strict_tril(C * C, 0.0f);
  std::vector<float> causal_tril(C * C, 0.0f);
  for (size_t i = 0; i < C; ++i) {
    for (size_t j = 0; j <= i; ++j) {
      u_ones[j * C + i] = 1.0f;
      causal_tril[i * C + j] = 1.0f;
      if (j < i) {
        strict_tril[i * C + j] = 1.0f;
      }
    }
  }
  const uint32_t u_ones_id = b.ConstantFp32({C, C}, u_ones.data());
  const uint32_t strict_tril_id = b.ConstantFp32({C, C}, strict_tril.data());
  const uint32_t causal_tril_id = b.ConstantFp32({C, C}, causal_tril.data());

  // Inclusive prefix sum `gamma[..., i] = sum_{j <= i} g[..., j]` via matmul.
  const uint32_t g_cumsum_row = b.Dot(g_row_id, u_ones_id);
  const uint32_t g_cumsum_col =
      b.Transpose(g_cumsum_row, {-1, -2}, YNN_NODE_FLAG_KEEP_DIMS);

  // Pairwise decay `exp(min(gamma[i] - gamma[j], 0))`. Clamping <= 0 before
  // `exp` ensures strictly upper-triangular entries (where gamma[i] > gamma[j]
  // since g <= 0) never overflow to `+Inf` (which would yield `+Inf * 0 = NaN`
  // when multiplied by `strict_tril`/`causal_tril`).
  const uint32_t exp_g_diff =
      b.Exp(b.Min(b.Sub(g_cumsum_col, g_cumsum_row), zero_id));

  // Strictly lower-triangular `L = ((k * beta) @ k^T) * exp_g_diff * strict`
  // and its exact WY inverse `A = (I + L)^{-1}`.
  const uint32_t k_beta = b.Mul(k_id, beta_col_id);
  const uint32_t v_beta = b.Mul(v_id, beta_col_id);
  const uint32_t k_t = b.Transpose(k_id, {-1, -2}, YNN_NODE_FLAG_KEEP_DIMS);
  const uint32_t l_mat =
      b.Mul(b.Dot(k_beta, k_t), b.Mul(exp_g_diff, strict_tril_id));
  const uint32_t a_mat = InvertUnitLowerTriangular(b, batch0_extent, C, l_mat);

  // WY factors: concatenate `[q * exp(gamma); A @ (k * beta * exp(gamma))]`
  // (`[..., 2*C, D_k]`) so Stage B reads state `S_c` once per chunk.
  const uint32_t exp_g = b.Exp(g_cumsum_col);
  const uint32_t v_local = b.Dot(a_mat, v_beta);
  const uint32_t k_cumdecay = b.Dot(a_mat, b.Mul(k_beta, exp_g));
  const uint32_t q_exp = b.Mul(q_id, exp_g);
  const uint32_t qk_inter = b.Concat(/*axis=*/-2, {q_exp, k_cumdecay});

  // Intra-chunk causal attention weights `(q @ k^T) * exp_g_diff * causal`.
  const uint32_t attn_intra =
      b.Mul(b.Dot(q_id, k_t), b.Mul(exp_g_diff, causal_tril_id));

  // Slice end-of-chunk decay `exp(gamma[C-1])` (`[..., 1, 1]`) from `exp_g`
  // and row `C-1` of `exp_g_diff` (`[..., 1, C]`) directly onto `k_t`
  // (`[..., D_k, C]`) to form `k_scaled^T` without extra `exp` or transpose
  // nodes. Use `SliceDropAxis` + `ExpandDims` rather than an extent-1
  // `SliceAxis` so axis -2 is a true stride-0 broadcast dim (avoiding
  // `static_slice` aliasing a non-zero source stride onto a broadcast dim).
  const int64_t last_idx = static_cast<int64_t>(C - 1);
  const uint32_t exp_g_last =
      b.ExpandDims(b.SliceDropAxis(exp_g, /*axis=*/-2, last_idx), /*axis=*/-2);
  const uint32_t exp_last_minus_g_row = b.ExpandDims(
      b.SliceDropAxis(exp_g_diff, /*axis=*/-2, last_idx), /*axis=*/-2);
  const uint32_t k_scaled_t = b.Mul(k_t, exp_last_minus_g_row);

  return {qk_inter, v_local, attn_intra, k_scaled_t, exp_g_last};
}

struct ChunkTransitionResult {
  uint32_t out = YNN_INVALID_VALUE_ID;
  uint32_t next_state = YNN_INVALID_VALUE_ID;
};

// Single chunk inter-chunk transition (Section 4), rank-agnostic on
// `[..., C, ...]` (works for both 4D `[B, H_v, C, ...]` and 3D `[BH, C, ...]`).
ChunkTransitionResult ApplyChunkTransition(
    SubgraphBuilder& b, size_t C, const ChunkedWyFactors& f, uint32_t cur_state,
    uint32_t out_id = YNN_INVALID_VALUE_ID,
    uint32_t next_state_id = YNN_INVALID_VALUE_ID) {
  // 1. Single GEMM `[..., 2C, D_k] @ [..., D_k, D_v]` ->
  //    `[attn_inter; v_prime]`.
  const uint32_t inter_both = b.Dot(f.qk_inter, cur_state);
  const uint32_t attn_inter =
      b.SliceAxis(inter_both, /*axis=*/-2, 0, static_cast<int64_t>(C));
  const uint32_t v_prime =
      b.SliceAxis(inter_both, /*axis=*/-2, static_cast<int64_t>(C),
                  static_cast<int64_t>(2 * C));
  const uint32_t v_new = b.Sub(f.v_local, v_prime);

  // 2. Chunk output `o_c = attn_intra @ v_new + attn_inter`.
  const uint32_t out = b.Dot(f.attn_intra, v_new, attn_inter, out_id);

  // 3. State update `S_{c+1} = k_scaled^T @ v_new + exp(gamma[C-1]) * S_c`.
  const uint32_t state_decayed = b.Mul(cur_state, f.exp_g_last);
  const uint32_t next_state =
      b.Dot(f.k_scaled_t, v_new, state_decayed, next_state_id);
  return {out, next_state};
}

// Stage A: Hoisted 3D `[M, C, ...]` intra-chunk WY preparation for `N > 1`
// chunks (inputs already padded along axis 2 to `N * C`, Section 4).
ChunkedWyFactors PrepareChunkedWyFactors(SubgraphBuilder& b,
                                         const GatedDeltaDims& dims, size_t C,
                                         size_t N, uint32_t q_id, uint32_t k_id,
                                         uint32_t v_id, uint32_t beta_id,
                                         uint32_t g_id, uint32_t zero_id) {
  const size_t D_k = dims.head_k_dim;
  const size_t D_v = dims.head_v_dim;
  const size_t M = dims.batch * dims.num_v_heads * N;

  const uint32_t q_3d = b.Reshape(q_id, {M, C, D_k});
  const uint32_t k_3d = b.Reshape(k_id, {M, C, D_k});
  const uint32_t v_3d = b.Reshape(v_id, {M, C, D_v});
  const uint32_t beta_3d = b.Reshape(beta_id, {M, C, 1});
  const uint32_t g_row = b.Reshape(g_id, {M, 1, C});

  return ComputeChunkedWyFactors(b, M, C, q_3d, k_3d, v_3d, beta_3d, g_row,
                                 zero_id);
}

// Stage B: Inter-chunk state transitions in 3D `[BH, ...]` for `N > 1` chunks
// (Section 4).
uint32_t RunInterChunkRecurrence(SubgraphBuilder& b, const GatedDeltaDims& dims,
                                 size_t C, size_t N, size_t pad,
                                 const ChunkedWyFactors& factors,
                                 uint32_t state_in_id, uint32_t core_out_id,
                                 uint32_t state_out_id) {
  const size_t B = dims.batch;
  const size_t H_v = dims.num_v_heads;
  const size_t T = dims.seq_len;
  const size_t D_k = dims.head_k_dim;
  const size_t D_v = dims.head_v_dim;
  const size_t bh = B * H_v;

  const ChunkedWyFactors chunked = (bh > 1) ? factors.Map([&](uint32_t id) {
    return b.SplitDim(id, /*axis=*/0, {bh, N});
  })
                                            : factors;

  uint32_t cur_state = b.Reshape(state_in_id, {bh, D_k, D_v});
  std::vector<uint32_t> chunk_outputs;
  chunk_outputs.reserve(N);

  for (size_t c = 0; c < N; ++c) {
    const int64_t ci = static_cast<int64_t>(c);
    const ChunkedWyFactors f = chunked.Map([&](uint32_t id) {
      return (bh == 1) ? b.SliceAxis(id, /*axis=*/0, ci, ci + 1)
                       : b.SliceDropAxis(id, /*axis=*/1, ci);
    });
    const ChunkTransitionResult step = ApplyChunkTransition(b, C, f, cur_state);
    chunk_outputs.push_back(step.out);
    cur_state = step.next_state;
  }

  b.Reshape(cur_state, {B, H_v, D_k, D_v}, state_out_id);

  uint32_t out_3d = b.Concat(/*axis=*/1, chunk_outputs);
  if (pad > 0) {
    out_3d = b.SliceAxis(out_3d, /*axis=*/1, 0, static_cast<int64_t>(T));
  }
  return b.Reshape(out_3d, {B, H_v, T, D_v}, core_out_id);
}

// Lowers the FP32 Gated Delta Rule recurrence (Section 1), writing
// `core_out_id` (`[B, H_v, T, D_v]`) and `state_out_id` (`[B, H_v, D_k, D_v]`).
uint32_t DefineGatedDeltaUpdateCore(SubgraphBuilder& b,
                                    const GatedDeltaCoreInputs& in,
                                    uint32_t core_out_id,
                                    uint32_t state_out_id) {
  const GatedDeltaDims& dims = in.dims;
  b.Ensure(dims.batch > 0 && dims.seq_len > 0 && dims.num_k_heads > 0 &&
           dims.num_v_heads > 0 && dims.num_v_heads % dims.num_k_heads == 0 &&
           dims.head_k_dim > 0 && dims.head_v_dim > 0);
  if (!b.ok()) return YNN_INVALID_VALUE_ID;

  const size_t heads_per_kv = dims.num_v_heads / dims.num_k_heads;
  const uint32_t zero_id = b.ScalarFp32(0.0);

  // Clamp `g in [-104, 0]` and `beta >= 0` (preserves sentinel contract while
  // bounding `gamma` prefix sums and preventing `g = -Inf` NaN poisoning).
  uint32_t g_clamped = b.Clamp(in.g_id, kMinDecayLog, 0.0f);
  uint32_t beta_clamped = b.Max(in.beta_id, zero_id);

  // Optional padding mask: zero `q, k, v, beta, g` (state-invariant by
  // Section 2; masking `k, v` prevents large finite padded inputs from
  // overflowing dot products into `Inf * 0 = NaN`).
  uint32_t q_id = in.q_id;
  uint32_t k_id = in.k_id;
  uint32_t v_id = in.v_id;
  if (in.valid_mask_b1t_id != YNN_INVALID_VALUE_ID) {
    beta_clamped = b.Mul(beta_clamped, in.valid_mask_b1t_id);
    g_clamped = b.Mul(g_clamped, in.valid_mask_b1t_id);
    const uint32_t mask_b1t1 = b.ExpandDims(in.valid_mask_b1t_id, /*axis=*/3);
    if (!in.qk_already_masked) {
      q_id = b.Mul(q_id, mask_b1t1);
      k_id = b.Mul(k_id, mask_b1t1);
    }
    v_id = b.Mul(v_id, mask_b1t1);
  }

  // Expand GQA key/query heads from `H_k` to `H_v` via `repeat_interleave`.
  q_id =
      RepeatHeadsInterleave(b, /*head_axis=*/1, /*rank=*/4, heads_per_kv, q_id);
  k_id =
      RepeatHeadsInterleave(b, /*head_axis=*/1, /*rank=*/4, heads_per_kv, k_id);

  if (dims.seq_len == 1) {
    return DefineGatedDeltaDecodeStep(b, q_id, k_id, v_id, beta_clamped,
                                      g_clamped, in.state_id, core_out_id,
                                      state_out_id);
  }

  const size_t C = SelectGatedDeltaChunkSize(dims.seq_len);
  const size_t N = (dims.seq_len + C - 1) / C;
  const size_t pad = N * C - dims.seq_len;

  // Zero-pad sequence axis (axis 2) to a multiple of `C` when `T % C != 0`.
  // Zero-padded `q = k = v = beta = g = 0` tokens leave state invariant.
  if (pad > 0) {
    const int64_t post_pad = static_cast<int64_t>(pad);
    auto pad_seq = [&](uint32_t id) {
      return b.PadAxis(id, /*axis=*/2, /*pre_pad=*/0, post_pad);
    };
    q_id = pad_seq(q_id);
    k_id = pad_seq(k_id);
    v_id = pad_seq(v_id);
    beta_clamped = pad_seq(beta_clamped);
    g_clamped = pad_seq(g_clamped);
  }

  if (N == 1) {
    // Single-chunk path in native 4D `[B, H_v, C, ...]`: avoids all
    // `make_reshape` (`require_dense`) nodes so `gated_delta_update` can bind
    // strided external window views directly via
    // `ynn_set_external_value_data_v2` (and eliminates 3D reshapes for short
    // `2 <= T <= 64` sequences).
    const uint32_t beta_4d = b.ExpandDims(beta_clamped, /*axis=*/3);
    const uint32_t g_row = b.ExpandDims(g_clamped, /*axis=*/2);
    const ChunkedWyFactors f = ComputeChunkedWyFactors(
        b, dims.batch, C, q_id, k_id, v_id, beta_4d, g_row, zero_id);
    const ChunkTransitionResult step = ApplyChunkTransition(
        b, C, f, in.state_id, (pad == 0) ? core_out_id : YNN_INVALID_VALUE_ID,
        state_out_id);
    if (pad > 0) {
      return b.SliceAxis(step.out, /*axis=*/2, 0,
                         static_cast<int64_t>(dims.seq_len), core_out_id);
    }
    return step.out;
  }
  const ChunkedWyFactors factors = PrepareChunkedWyFactors(
      b, dims, C, N, q_id, k_id, v_id, beta_clamped, g_clamped, zero_id);
  return RunInterChunkRecurrence(b, dims, C, N, pad, factors, in.state_id,
                                 core_out_id, state_out_id);
}

// -----------------------------------------------------------------------------
// Block Pre/Post Helpers & Valid-Len Mask Builder
// -----------------------------------------------------------------------------

struct GatedDeltaGates {
  uint32_t beta_bth = YNN_INVALID_VALUE_ID;
  uint32_t g_bth = YNN_INVALID_VALUE_ID;
};

// Computes `beta = sigmoid(b)` and
// `g = -exp(a_log) * (max(a + dt_bias, 0) + log1p(exp(-|a + dt_bias|)))`.
GatedDeltaGates DefineGatedDeltaGates(SubgraphBuilder& b, size_t num_v_heads,
                                      uint32_t b_raw_id, uint32_t a_raw_id,
                                      uint32_t a_log_id, uint32_t dt_bias_id) {
  const uint32_t beta_bth = b.Sigmoid(b_raw_id);
  const uint32_t a_val =
      b.Add(a_raw_id, b.Reshape(dt_bias_id, {1, 1, num_v_heads}));
  const uint32_t softplus = b.Add(b.Max(a_val, b.ScalarFp32(0.0)),
                                  b.Log1p(b.Exp(b.Neg(b.Abs(a_val)))));
  const uint32_t g_bth =
      b.Mul(b.Neg(b.Exp(b.Reshape(a_log_id, {1, 1, num_v_heads}))), softplus);
  return {beta_bth, g_bth};
}

// Computes gated RMSNorm output `(RMSNorm(y) * norm_weight) * gate(z)` with
// optional `[B, T, 1, 1]` padding mask.
uint32_t DefineGatedRmsNormOutput(SubgraphBuilder& b, size_t head_v_dim,
                                  float norm_eps, bool use_sigmoid_gate,
                                  uint32_t core_out_bthd_id, uint32_t z_bthd_id,
                                  uint32_t norm_weight_id,
                                  uint32_t mask_bt11_id) {
  const uint32_t norm_weight_4d =
      b.Reshape(norm_weight_id, {1, 1, 1, head_v_dim});
  const uint32_t normed = DefineNormLastDim(
      b, core_out_bthd_id, /*sum_scale=*/1.0 / static_cast<double>(head_v_dim),
      norm_eps, norm_weight_4d);
  const uint32_t sig_z = b.Sigmoid(z_bthd_id);
  const uint32_t gate = use_sigmoid_gate ? sig_z : b.Mul(z_bthd_id, sig_z);
  uint32_t gated_out = b.Mul(normed, gate);
  if (mask_bt11_id != YNN_INVALID_VALUE_ID) {
    gated_out = b.Mul(gated_out, mask_bt11_id);
  }
  return gated_out;
}

// Converts `valid_len: INT32[B]` (or scalar when `B == 1`) into a `{0, 1}` FP32
// mask `[B, 1, T]`: `clamp(float(valid_len[b]) - float(t), 0, 1)` (exact for
// integers `t < 2^24`). Shape-polymorphic in `B`.
uint32_t DefineValidLenMask(SubgraphBuilder& b, uint32_t valid_len_id,
                            int valid_len_rank, size_t seq_len) {
  uint32_t valid_len_fp32 = b.Convert(valid_len_id, ynn_type_fp32);
  if (valid_len_rank == 0) {
    valid_len_fp32 = b.ExpandDims(valid_len_fp32, /*axis=*/0);
  }
  const uint32_t valid_len_3d =
      b.ExpandDims(b.ExpandDims(valid_len_fp32, /*axis=*/1), /*axis=*/2);
  std::vector<float> positions(seq_len);
  for (size_t t = 0; t < seq_len; ++t) {
    positions[t] = static_cast<float>(t);
  }
  const uint32_t pos = b.ConstantFp32({1, 1, seq_len}, positions.data());
  return b.Clamp(b.Sub(valid_len_3d, pos), 0.0f, 1.0f);
}

// -----------------------------------------------------------------------------
// Host-Looped Window Helpers
// -----------------------------------------------------------------------------

bool IsBlockMaskWindowActive(const TfLiteTensor& mask, size_t batch,
                             size_t full_t, size_t t0, size_t rem) {
  const uint8_t* raw = reinterpret_cast<const uint8_t*>(mask.data.raw);
  for (size_t b = 0; b < batch; ++b) {
    const size_t base = b * full_t + t0;
    if (mask.type == kTfLiteBool) {
      for (size_t i = 0; i < rem; ++i) {
        if (raw[base + i] != 0) return true;
      }
    } else if (mask.type == kTfLiteFloat32) {
      const float* f = reinterpret_cast<const float*>(raw) + base;
      for (size_t i = 0; i < rem; ++i) {
        if (f[i] != 0.0f) return true;
      }
    } else {
      // IEEE FP16 / BF16: magnitude bits (all except bit 15 sign) are zero iff
      // value is +/-0.0.
      const uint16_t* u16 = reinterpret_cast<const uint16_t*>(raw) + base;
      for (size_t i = 0; i < rem; ++i) {
        if ((u16[i] & 0x7FFFu) != 0) return true;
      }
    }
  }
  return false;
}

// -----------------------------------------------------------------------------
// Host-Looped Chunked Window State
// -----------------------------------------------------------------------------

// Host-side binding of a tensor sliced into `T_win` windows along `seq_axis`.
struct SeqTensorBinding {
  int tensor_index = kTfLiteOptionalTensor;
  uint32_t val_id = YNN_INVALID_VALUE_ID;
  int seq_axis = 0;
  size_t rank = 0;
  size_t outer = 0;        // Product of dims before `seq_axis`.
  size_t inner_bytes = 0;  // Product of dims after `seq_axis` * elem_bytes.
  size_t strided_strides[4] = {};
  size_t dense_strides[4] = {};
  std::vector<uint8_t> scratch;

  void CopyToScratch(const uint8_t* src, size_t full_t, size_t win_t, size_t t0,
                     size_t rem) {
    const size_t copy_bytes = rem * inner_bytes;
    const size_t pad_bytes = (win_t - rem) * inner_bytes;
    const size_t src_stride = full_t * inner_bytes;
    const size_t dst_stride = win_t * inner_bytes;
    uint8_t* dst = scratch.data();
    for (size_t o = 0; o < outer; ++o) {
      uint8_t* dst_row = dst + o * dst_stride;
      std::memcpy(dst_row, src + o * src_stride + t0 * inner_bytes, copy_bytes);
      if (pad_bytes > 0) {
        std::memset(dst_row + copy_bytes, 0, pad_bytes);
      }
    }
  }

  void CopyFromScratch(size_t full_t, size_t win_t, size_t t0, size_t rem,
                       uint8_t* dst) const {
    const size_t copy_bytes = rem * inner_bytes;
    const size_t src_stride = win_t * inner_bytes;
    const size_t dst_stride = full_t * inner_bytes;
    const uint8_t* src = scratch.data();
    for (size_t o = 0; o < outer; ++o) {
      std::memcpy(dst + o * dst_stride + t0 * inner_bytes, src + o * src_stride,
                  copy_bytes);
    }
  }

  void ZeroWindow(uint8_t* dst, size_t full_t, size_t t0, size_t rem) const {
    const size_t zero_bytes = rem * inner_bytes;
    const size_t dst_stride = full_t * inner_bytes;
    for (size_t o = 0; o < outer; ++o) {
      std::memset(dst + o * dst_stride + t0 * inner_bytes, 0, zero_bytes);
    }
  }

  ynn_status Bind(ynn_runtime_t runtime, void* ptr, bool zero_copy,
                  bool use_strided) const {
    if (!use_strided) {
      return ynn_set_external_value_data(runtime, val_id, ptr);
    }
    return ynn_set_external_value_data_v2(
        runtime, val_id, ptr, rank,
        zero_copy ? strided_strides : dense_strides);
  }
};

// Plan and host buffers for a host-looped windowed prefill partition. Only
// planned when both `output` and `new_state` are partition outputs; otherwise
// the node uses the unrolled lowering and YNNPACK DCEs the unused output.
struct ChunkedState {
  bool is_block = false;
  bool has_partial_tail = false;
  size_t window_seq_len = 0;
  GatedDeltaDims dims;

  int state_in_tensor_index = kTfLiteOptionalTensor;
  int state_out_tensor_index = kTfLiteOptionalTensor;

  uint32_t state_in_val_id = YNN_INVALID_VALUE_ID;
  uint32_t state_out_val_id = YNN_INVALID_VALUE_ID;
  uint32_t valid_len_val_id = YNN_INVALID_VALUE_ID;
  uint32_t tail_mask_val_id = YNN_INVALID_VALUE_ID;

  // Sequence-sliced tensors:
  // - Block:  `conv_out`, `zba`, and optional `valid_mask` (up to 3).
  // - Update: `q`, `k`, `v`, `beta`, `g` (5).
  std::vector<SeqTensorBinding> seq_inputs;
  SeqTensorBinding output;

  // Reusable host buffers allocated in `Prepare`. `state_scratch` is the
  // ping-pong partner of the external `new_state` buffer.
  std::vector<float> state_scratch;
  std::vector<float> tail_mask_ones;
  std::vector<float> tail_mask_partial;
  std::vector<int32_t> valid_len_window;
  std::vector<uint8_t> window_active;

  bool NeedsTailMask() const {
    return is_block && has_partial_tail &&
           dims.optional_input_index == kTfLiteOptionalTensor;
  }

  const SeqTensorBinding* FindSeqInput(int tensor_index) const {
    for (const SeqTensorBinding& b : seq_inputs) {
      if (tensor_index == b.tensor_index) return &b;
    }
    return nullptr;
  }

  // Inputs rebound per window (never folded as constants).
  bool IsWindowInput(int tensor_index) const {
    if (tensor_index == kTfLiteOptionalTensor) return false;
    return tensor_index == state_in_tensor_index ||
           tensor_index == dims.optional_input_index ||
           FindSeqInput(tensor_index) != nullptr;
  }

  // Copies `tensor`'s shape into `dims_out`, replacing the sequence axis of
  // windowed tensors with `window_seq_len`.
  void GetWindowShape(int tensor_index, const TfLiteTensor& tensor,
                      size_t* dims_out) const {
    const int rank = tensor.dims->size;
    std::copy_n(tensor.dims->data, rank, dims_out);
    const SeqTensorBinding* b = (tensor_index == output.tensor_index)
                                    ? &output
                                    : FindSeqInput(tensor_index);
    if (b != nullptr && b->seq_axis < rank) {
      dims_out[b->seq_axis] = window_seq_len;
    }
  }
};

TfLiteStatus InitSeqBinding(TfLiteContext* context, SeqTensorBinding& binding,
                            absl::Span<const size_t> full_dims, size_t win_t,
                            TfLiteType type, bool need_scratch,
                            bool precompute_strides) {
  const int es_int = TfLiteTypeGetSize(type);
  TF_LITE_ENSURE(context, es_int > 0);
  const size_t es = static_cast<size_t>(es_int);
  binding.rank = full_dims.size();
  TF_LITE_ENSURE(
      context, binding.rank > 0 && binding.rank <= 4 && binding.seq_axis >= 0 &&
                   static_cast<size_t>(binding.seq_axis) < binding.rank);

  size_t outer = 1;
  for (int d = 0; d < binding.seq_axis; ++d) {
    outer *= full_dims[d];
  }
  size_t inner = 1;
  for (size_t d = static_cast<size_t>(binding.seq_axis + 1); d < binding.rank;
       ++d) {
    inner *= full_dims[d];
  }
  binding.outer = outer;
  binding.inner_bytes = inner * es;

  if (precompute_strides) {
    size_t s_strided = es;
    size_t s_dense = es;
    for (size_t d = binding.rank; d-- > 0;) {
      binding.strided_strides[d] = s_strided;
      binding.dense_strides[d] = s_dense;
      s_strided *= full_dims[d];
      s_dense *=
          (static_cast<int>(d) == binding.seq_axis) ? win_t : full_dims[d];
    }
  }

  if (need_scratch) {
    binding.scratch.resize(binding.outer * win_t * binding.inner_bytes);
  } else {
    binding.scratch.clear();
  }
  return kTfLiteOk;
}

TfLiteStatus ComputeActiveWindows(TfLiteContext* context, ChunkedState& c,
                                  size_t num_windows, size_t* num_active_out,
                                  const int32_t** valid_len_in_out) {
  TF_LITE_ENSURE_EQ(context, c.window_active.size(), num_windows);
  std::fill(c.window_active.begin(), c.window_active.end(), uint8_t{1});
  *num_active_out = num_windows;
  *valid_len_in_out = nullptr;
  if (c.dims.optional_input_index == kTfLiteOptionalTensor) {
    return kTfLiteOk;
  }

  const TfLiteTensor& opt_tensor =
      context->tensors[c.dims.optional_input_index];
  TF_LITE_ENSURE(context, opt_tensor.data.raw != nullptr);
  const size_t B = c.dims.batch;
  const size_t T = c.dims.seq_len;
  const size_t T_win = c.window_seq_len;
  size_t num_active = 0;
  if (c.is_block) {
    for (size_t w = 0; w < num_windows; ++w) {
      const size_t t0 = w * T_win;
      const size_t rem = std::min(T_win, T - t0);
      const bool active = IsBlockMaskWindowActive(opt_tensor, B, T, t0, rem);
      c.window_active[w] = active ? 1 : 0;
      if (active) ++num_active;
    }
  } else {
    const int32_t* valid_len = opt_tensor.data.i32;
    *valid_len_in_out = valid_len;
    int64_t max_valid_len = 0;
    for (size_t b = 0; b < B; ++b) {
      max_valid_len =
          std::max<int64_t>(max_valid_len, static_cast<int64_t>(valid_len[b]));
    }
    for (size_t w = 0; w < num_windows; ++w) {
      const bool active = static_cast<int64_t>(w * T_win) < max_valid_len;
      c.window_active[w] = active ? 1 : 0;
      if (active) ++num_active;
    }
  }
  *num_active_out = num_active;
  return kTfLiteOk;
}

// Plans host-looped windowed prefill for a singleton partition. Returns
// `std::nullopt` (unrolled lowering) when `T <= T_win`, when `output` or
// `new_state` is not a partition output, or on cross-role input aliasing.
std::optional<ChunkedState> PlanChunkedState(
    TfLiteContext* context, const NodeInfo& node,
    absl::Span<const int> partition_outputs) {
  const bool is_block =
      node.composite_op_type == CompositeOpType::kGatedDeltaBlock;
  const bool is_update =
      node.composite_op_type == CompositeOpType::kGatedDeltaUpdate;
  if (context == nullptr || (!is_block && !is_update)) {
    return std::nullopt;
  }

  GatedDeltaDims dims;
  const TfLiteStatus status =
      is_block
          ? ExtractAndValidateBlockDims(context, node.inputs, node.outputs,
                                        /*validate_output_shapes=*/false, &dims)
          : ExtractAndValidateUpdateDims(context, node.inputs, node.outputs,
                                         /*validate_output_shapes=*/false,
                                         &dims);
  const size_t window_seq_len =
      (is_block ? kBlockChunksPerWindow : kUpdateChunksPerWindow) * kChunkSize;
  if (status != kTfLiteOk || dims.seq_len <= window_seq_len ||
      !absl::c_linear_search(partition_outputs, node.outputs[kOutputData]) ||
      !absl::c_linear_search(partition_outputs, node.outputs[kOutputState])) {
    return std::nullopt;
  }

  ChunkedState c;
  auto add_seq_input = [&](int tensor_index, int seq_axis) {
    SeqTensorBinding& binding = c.seq_inputs.emplace_back();
    binding.tensor_index = tensor_index;
    binding.seq_axis = seq_axis;
  };
  if (is_block) {
    c.seq_inputs.reserve(3);
    add_seq_input(node.inputs[kBlockConvOut], /*seq_axis=*/1);
    add_seq_input(node.inputs[kBlockZba], /*seq_axis=*/1);
    if (dims.optional_input_index != kTfLiteOptionalTensor) {
      const int mask_rank =
          context->tensors[dims.optional_input_index].dims->size;
      add_seq_input(dims.optional_input_index,
                    /*seq_axis=*/(mask_rank == 1) ? 0 : 1);
    }
  } else {
    c.seq_inputs.reserve(5);
    for (int slot : {kUpdateQ, kUpdateK, kUpdateV, kUpdateBeta, kUpdateG}) {
      add_seq_input(node.inputs[slot], /*seq_axis=*/2);
    }
  }

  // Decline chunking on cross-role input aliasing (e.g., `state` aliasing a
  // sequence input or static weight, or `valid_mask` aliasing a static weight)
  // so shrinking/rebinding a shared `val_id` per window cannot corrupt another
  // role. Same-role aliasing (`q == k`, `beta == g`, `conv_out == zba`) is
  // safe.
  auto seq_overlaps = [&](absl::Span<const int> indices) {
    for (const SeqTensorBinding& b : c.seq_inputs) {
      if (absl::c_linear_search(indices, b.tensor_index)) return true;
    }
    return false;
  };
  const int state_idx = node.inputs[kBlockState];
  if (is_block) {
    const int static_idx[] = {node.inputs[kBlockALog],
                              node.inputs[kBlockDtBias],
                              node.inputs[kBlockNormWeight]};
    if (seq_overlaps(static_idx) || seq_overlaps({&state_idx, 1}) ||
        absl::c_linear_search(static_idx, state_idx)) {
      return std::nullopt;
    }
  } else {
    const int non_seq_idx[] = {state_idx, dims.optional_input_index};
    if (seq_overlaps(non_seq_idx) || state_idx == dims.optional_input_index) {
      return std::nullopt;
    }
  }

  c.is_block = is_block;
  c.window_seq_len = window_seq_len;
  c.has_partial_tail = (dims.seq_len % window_seq_len) != 0;
  c.dims = dims;
  c.state_in_tensor_index = state_idx;
  c.state_out_tensor_index = node.outputs[kOutputState];
  c.output.tensor_index = node.outputs[kOutputData];
  c.output.seq_axis = is_block ? 1 : 2;
  c.output.rank = is_block ? 3 : 4;
  return c;
}

// -----------------------------------------------------------------------------
// Composite Lowering
// -----------------------------------------------------------------------------

struct GatedDeltaLowerArgs {
  TfLiteContext* context;
  SubgraphBuilder& b;
  TensorToValueIdMap& tensor_to_value_id;
  uint32_t* next_external_id;  // Non-null iff `chunked != nullptr`.
  ChunkedState* chunked;
  const NodeInfo& node;
  const GatedDeltaDims& dims;
  uint32_t state_in_id;
  uint32_t state_out_val_id;
  uint32_t direct_out_id;

  uint32_t LoadSeq(int seq_slot, int tensor_index, bool to_fp32 = true) const {
    uint32_t* raw_id =
        chunked != nullptr ? &chunked->seq_inputs[seq_slot].val_id : nullptr;
    return b.LoadTensor(tensor_to_value_id, tensor_index, to_fp32, raw_id);
  }
};

uint32_t DefineGatedDeltaBlockBody(const GatedDeltaLowerArgs& args,
                                   const GatedDeltaBlockAttributes& attrs) {
  SubgraphBuilder& b = args.b;
  const GatedDeltaDims& dims = args.dims;
  const NodeInfo& node = args.node;
  const size_t H_k = dims.num_k_heads;
  const size_t H_v = dims.num_v_heads;
  const size_t D_k = dims.head_k_dim;
  const size_t D_v = dims.head_v_dim;
  const int64_t kd = static_cast<int64_t>(H_k * D_k);
  const int64_t vd = static_cast<int64_t>(H_v * D_v);
  const int64_t hv = static_cast<int64_t>(H_v);

  // Decode (`T == 1`): mark the sequence axis as a broadcast dim so layout
  // swaps stay zero-copy aliases in dynamic-shape partitions.
  auto seq1 = [&](uint32_t id) {
    return (dims.seq_len == 1) ? b.BroadcastAxis(id, /*axis=*/1) : id;
  };
  const uint32_t conv_out_id =
      seq1(args.LoadSeq(0, node.inputs[kBlockConvOut]));
  const uint32_t zba_id = seq1(args.LoadSeq(1, node.inputs[kBlockZba]));
  const uint32_t a_log_id =
      b.LoadTensor(args.tensor_to_value_id, node.inputs[kBlockALog],
                   /*to_fp32=*/true);
  const uint32_t dt_bias_id =
      b.LoadTensor(args.tensor_to_value_id, node.inputs[kBlockDtBias],
                   /*to_fp32=*/true);

  // 1. Slice `conv_out` into (q, k, v) and `zba` into (z, b, a). `SplitDim` /
  //    `FuseDim` keep `B` and `T` shape-polymorphic.
  uint32_t q_bthd = b.SplitDim(b.SliceAxis(conv_out_id, /*axis=*/2, 0, kd),
                               /*axis=*/2, {H_k, D_k});
  uint32_t k_bthd = b.SplitDim(b.SliceAxis(conv_out_id, /*axis=*/2, kd, 2 * kd),
                               /*axis=*/2, {H_k, D_k});
  const uint32_t v_bthd =
      b.SplitDim(b.SliceAxis(conv_out_id, /*axis=*/2, 2 * kd, 2 * kd + vd),
                 /*axis=*/2, {H_v, D_v});
  const uint32_t b_raw = b.SliceAxis(zba_id, /*axis=*/2, vd, vd + hv);
  const uint32_t a_raw = b.SliceAxis(zba_id, /*axis=*/2, vd + hv, vd + 2 * hv);

  // 2. Gates `beta` and `g`.
  const GatedDeltaGates gates =
      DefineGatedDeltaGates(b, H_v, b_raw, a_raw, a_log_id, dt_bias_id);

  // 3. Optional `valid_mask` (`[B, T]` or `[T]` when `B == 1`), or a synthetic
  //    `[1, T_win]` FP32 `tail_mask` when chunking a partial tail without a
  //    user mask (since zero-padding `zba` alone gives `sigmoid(0) = 0.5`).
  uint32_t mask_b1t_id = YNN_INVALID_VALUE_ID;
  uint32_t mask_bt11_id = YNN_INVALID_VALUE_ID;
  if (dims.optional_input_index != kTfLiteOptionalTensor) {
    const TfLiteTensor& mask = args.context->tensors[dims.optional_input_index];
    uint32_t mask_fp32 = args.LoadSeq(2, dims.optional_input_index);
    if (mask.type == kTfLiteBool) {
      // Clamp `kTfLiteBool` masks (`uint8 -> fp32`) to `<= 1.0f` so
      // non-canonical truthy bytes (e.g. `0xFF`) produce `1.0f`.
      mask_fp32 = b.Min(mask_fp32, b.ScalarFp32(1.0));
    }
    const uint32_t mask_bt =
        seq1((mask.dims->size == 1) ? b.ExpandDims(mask_fp32, /*axis=*/0)
                                    : mask_fp32);
    mask_b1t_id = b.ExpandDims(mask_bt, /*axis=*/1);
    mask_bt11_id = b.ExpandDims(b.ExpandDims(mask_bt, /*axis=*/2), /*axis=*/3);
  } else if (args.chunked != nullptr && args.chunked->NeedsTailMask()) {
    const uint32_t tail_mask_id = b.DefineExternalInput(
        ynn_type_fp32, {1, dims.seq_len}, (*args.next_external_id)++);
    args.chunked->tail_mask_val_id = tail_mask_id;
    mask_b1t_id = b.ExpandDims(tail_mask_id, /*axis=*/1);
    mask_bt11_id =
        b.ExpandDims(b.ExpandDims(tail_mask_id, /*axis=*/2), /*axis=*/3);
  }
  if (mask_bt11_id != YNN_INVALID_VALUE_ID) {
    // Mask `q` and `k` before L2-norm (defensive parity with
    // `gated_delta_rule.py`; `L2Norm(0) == 0` for `eps > 0`).
    q_bthd = b.Mul(q_bthd, mask_bt11_id);
    k_bthd = b.Mul(k_bthd, mask_bt11_id);
  }

  // 4. Scaled L2-norm on `q` (`1 / sqrt(D_k)`) and `k` (`1.0`).
  const uint32_t q_scale =
      b.ScalarFp32(1.0 / std::sqrt(static_cast<double>(D_k)));
  const uint32_t q_norm =
      DefineNormLastDim(b, q_bthd, /*sum_scale=*/1.0, attrs.eps, q_scale);
  const uint32_t k_norm =
      DefineNormLastDim(b, k_bthd, /*sum_scale=*/1.0, attrs.eps);

  // 5. Layout `[B, T, H, ...]` -> `[B, H, T, ...]` and core recurrence.
  GatedDeltaCoreInputs core_in;
  core_in.dims = dims;
  core_in.q_id = SwapSeqAndHeadAxes(b, q_norm);
  core_in.k_id = SwapSeqAndHeadAxes(b, k_norm);
  core_in.v_id = SwapSeqAndHeadAxes(b, v_bthd);
  core_in.beta_id = SwapSeqAndHeadAxes(b, gates.beta_bth);
  core_in.g_id = SwapSeqAndHeadAxes(b, gates.g_bth);
  core_in.state_id = args.state_in_id;
  core_in.valid_mask_b1t_id = mask_b1t_id;
  core_in.qk_already_masked = (mask_bt11_id != YNN_INVALID_VALUE_ID);

  const uint32_t core_out_bhtd = DefineGatedDeltaUpdateCore(
      b, core_in, YNN_INVALID_VALUE_ID, args.state_out_val_id);

  // 6. Layout `[B, H_v, T, D_v]` -> `[B, T, H_v, D_v]` and gated RMSNorm.
  const uint32_t norm_weight_id =
      b.LoadTensor(args.tensor_to_value_id, node.inputs[kBlockNormWeight],
                   /*to_fp32=*/true);
  const uint32_t z_bthd = b.SplitDim(b.SliceAxis(zba_id, /*axis=*/2, 0, vd),
                                     /*axis=*/2, {H_v, D_v});
  const uint32_t gated_out =
      DefineGatedRmsNormOutput(b, D_v, attrs.norm_eps, attrs.use_sigmoid_gate,
                               SwapSeqAndHeadAxes(b, core_out_bhtd), z_bthd,
                               norm_weight_id, mask_bt11_id);
  return b.FuseDim(gated_out, /*axis=*/2, /*axes_count=*/2, args.direct_out_id);
}

uint32_t DefineGatedDeltaUpdateBody(const GatedDeltaLowerArgs& args) {
  SubgraphBuilder& b = args.b;
  const NodeInfo& node = args.node;
  const GatedDeltaDims& dims = args.dims;

  const uint32_t q_id = args.LoadSeq(0, node.inputs[kUpdateQ]);
  const uint32_t k_id = args.LoadSeq(1, node.inputs[kUpdateK]);
  const uint32_t v_id = args.LoadSeq(2, node.inputs[kUpdateV]);
  uint32_t beta_id = args.LoadSeq(3, node.inputs[kUpdateBeta]);
  uint32_t g_id = args.LoadSeq(4, node.inputs[kUpdateG]);

  // Drop trailing unit axis via `SliceDropAxis` (not `Reshape`) to avoid
  // imposing `require_dense` on strided external `beta`/`g` windows.
  if (args.context->tensors[node.inputs[kUpdateBeta]].dims->size == 4) {
    beta_id = b.SliceDropAxis(beta_id, /*axis=*/3, 0);
  }
  if (args.context->tensors[node.inputs[kUpdateG]].dims->size == 4) {
    g_id = b.SliceDropAxis(g_id, /*axis=*/3, 0);
  }

  uint32_t valid_mask_b1t_id = YNN_INVALID_VALUE_ID;
  if (dims.optional_input_index != kTfLiteOptionalTensor) {
    const uint32_t valid_len_id = b.LoadTensor(
        args.tensor_to_value_id, dims.optional_input_index, /*to_fp32=*/false,
        args.chunked != nullptr ? &args.chunked->valid_len_val_id : nullptr);
    valid_mask_b1t_id = DefineValidLenMask(
        b, valid_len_id,
        args.context->tensors[dims.optional_input_index].dims->size,
        dims.seq_len);
  }

  GatedDeltaCoreInputs core_in;
  core_in.dims = dims;
  core_in.q_id = q_id;
  core_in.k_id = k_id;
  core_in.v_id = v_id;
  core_in.beta_id = beta_id;
  core_in.g_id = g_id;
  core_in.state_id = args.state_in_id;
  core_in.valid_mask_b1t_id = valid_mask_b1t_id;
  return DefineGatedDeltaUpdateCore(b, core_in, args.direct_out_id,
                                    args.state_out_val_id);
}

// Lowers a gated-delta node. With `chunked != nullptr`, lowers a single
// `T_win` window and records the external value ids rebound per window.
TfLiteStatus DefineGatedDeltaNodeImpl(TfLiteContext* context,
                                      ynn_subgraph_t subgraph,
                                      TensorToValueIdMap& tensor_to_value_id,
                                      uint32_t* next_external_id,
                                      ChunkedState* chunked,
                                      const NodeInfo& node) {
  const bool is_block =
      node.composite_op_type == CompositeOpType::kGatedDeltaBlock;
  const bool is_update =
      node.composite_op_type == CompositeOpType::kGatedDeltaUpdate;
  TF_LITE_ENSURE(context, is_block || is_update);
  TF_LITE_ENSURE(context,
                 chunked == nullptr || (chunked->is_block == is_block &&
                                        next_external_id != nullptr));

  const std::optional<flexbuffers::Map> attrs_map = GetFlexBufferMap(node);
  TF_LITE_ENSURE(context, attrs_map.has_value());
  std::optional<GatedDeltaBlockAttributes> attrs;
  GatedDeltaDims dims;
  if (is_block) {
    attrs = ParseBlockAttributes(*attrs_map);
    TF_LITE_ENSURE(context, attrs.has_value());
    TF_LITE_ENSURE_STATUS(
        ExtractAndValidateBlockDims(context, node.inputs, node.outputs,
                                    /*validate_output_shapes=*/false, &dims));
  } else {
    TF_LITE_ENSURE(context, ValidateStateDtype(*attrs_map));
    TF_LITE_ENSURE_STATUS(
        ExtractAndValidateUpdateDims(context, node.inputs, node.outputs,
                                     /*validate_output_shapes=*/false, &dims));
  }
  if (chunked != nullptr) {
    dims.seq_len = chunked->window_seq_len;
  } else {
    TF_LITE_ENSURE(context, dims.seq_len <= kMaxUnrolledSeqLen);
  }

  SubgraphBuilder b(context, subgraph);
  const uint32_t state_in_id = b.LoadTensor(
      tensor_to_value_id, node.inputs[kBlockState],
      /*to_fp32=*/false, chunked ? &chunked->state_in_val_id : nullptr);
  const uint32_t out_val_id = b.LoadTensor(
      tensor_to_value_id, node.outputs[kOutputData],
      /*to_fp32=*/false, chunked ? &chunked->output.val_id : nullptr);
  const uint32_t state_out_val_id = b.LoadTensor(
      tensor_to_value_id, node.outputs[kOutputState],
      /*to_fp32=*/false, chunked ? &chunked->state_out_val_id : nullptr);

  const TfLiteTensor& output = context->tensors[node.outputs[kOutputData]];
  const bool out_is_fp32 = output.type == kTfLiteFloat32;
  const GatedDeltaLowerArgs args{
      context,
      b,
      tensor_to_value_id,
      next_external_id,
      chunked,
      node,
      dims,
      state_in_id,
      state_out_val_id,
      out_is_fp32 ? out_val_id : YNN_INVALID_VALUE_ID,
  };
  const uint32_t out_fp32 = is_block ? DefineGatedDeltaBlockBody(args, *attrs)
                                     : DefineGatedDeltaUpdateBody(args);
  if (!out_is_fp32) {
    b.Convert(out_fp32, GetYnnType(output.type), out_val_id);
  }
  return b.status();
}

// -----------------------------------------------------------------------------
// Dedicated Singleton-Partition Delegate Kernel
// -----------------------------------------------------------------------------

class GatedDeltaDelegateKernelImpl final : public GatedDeltaDelegateKernel {
 public:
  GatedDeltaDelegateKernelImpl(const TfLiteYNNPackDelegateOptions& options,
                               slinky::thread_pool* thread_pool)
      : options_(options), thread_pool_(thread_pool) {}

  GatedDeltaDelegateKernelImpl(const GatedDeltaDelegateKernelImpl&) = delete;
  GatedDeltaDelegateKernelImpl& operator=(const GatedDeltaDelegateKernelImpl&) =
      delete;

  ~GatedDeltaDelegateKernelImpl() override {
    WaitForInit();
    if (runtime_) ynn_delete_runtime(runtime_);
    if (subgraph_) ynn_delete_subgraph(subgraph_);
  }

  TfLiteStatus Init(TfLiteContext* context,
                    const TfLiteDelegateParams* params) override {
    if (context == nullptr) {
      return kTfLiteError;
    }
    TF_LITE_ENSURE(context, params != nullptr &&
                                params->nodes_to_replace != nullptr &&
                                params->nodes_to_replace->size == 1 &&
                                params->input_tensors != nullptr &&
                                params->output_tensors != nullptr);
    input_tensor_indices_.assign(
        params->input_tensors->data,
        params->input_tensors->data + params->input_tensors->size);
    output_tensor_indices_.assign(
        params->output_tensors->data,
        params->output_tensors->data + params->output_tensors->size);

    const int node_index = params->nodes_to_replace->data[0];
    TfLiteNode* node = nullptr;
    TfLiteRegistration* reg = nullptr;
    TF_LITE_ENSURE_STATUS(
        context->GetNodeAndRegistration(context, node_index, &node, &reg));
    TF_LITE_ENSURE(context, node != nullptr && reg != nullptr &&
                                node->inputs != nullptr &&
                                node->outputs != nullptr);
    node_info_ = NodeInfo{};
    node_info_.node_index = node_index;
    node_info_.builtin_code = reg->builtin_code;
    node_info_.inputs.assign(node->inputs->data,
                             node->inputs->data + node->inputs->size);
    node_info_.outputs.assign(node->outputs->data,
                              node->outputs->data + node->outputs->size);
    node_info_.composite_op_type = ClassifyGatedDeltaOp(reg, node);
    node_info_.builtin_data = node->builtin_data;
    node_info_.custom_initial_data = node->custom_initial_data;
    node_info_.custom_initial_data_size = node->custom_initial_data_size;
    TF_LITE_ENSURE(context,
                   node_info_.composite_op_type != CompositeOpType::kNone);
    return BuildSubgraphAndRuntime(context);
  }

  TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) override {
    // Lowering pins concrete extents and chunk counts, so rebuild on any input
    // shape change (and retry after a previously failed rebuild). Check
    // `!init_task_` before reading `runtime_` because the background init task
    // writes `runtime_` concurrently.
    bool rebuild_required =
        (!init_task_ && runtime_ == nullptr) ||
        input_shapes_.size() != input_tensor_indices_.size();
    for (size_t i = 0; !rebuild_required && i < input_tensor_indices_.size();
         ++i) {
      const TfLiteTensor& tensor = context->tensors[input_tensor_indices_[i]];
      TF_LITE_ENSURE(context, tensor.dims != nullptr);
      rebuild_required =
          !std::equal(tensor.dims->data, tensor.dims->data + tensor.dims->size,
                      input_shapes_[i].begin(), input_shapes_[i].end());
    }
    if (rebuild_required) {
      TF_LITE_ENSURE_STATUS(BuildSubgraphAndRuntime(context));
    }
    if (init_task_) {
      WaitForInit();
      TF_LITE_ENSURE_YNN_STATUS(init_status_);
    }
    TF_LITE_ENSURE(context, runtime_ != nullptr);

    for (const TensorMap& input : inputs_) {
      const TfLiteTensor& tensor = context->tensors[input.tensor_index];
      size_t dims[YNN_MAX_TENSOR_RANK] = {0};
      GetTensorShape(input.tensor_index, tensor, dims);
      TF_LITE_ENSURE_YNN_STATUS(ynn_set_external_value_shape(
          runtime_, input.val_id, tensor.dims->size, dims));
    }
    if (chunked_.has_value()) {
      TF_LITE_ENSURE_STATUS(PrepareChunked(context));
    }
    TF_LITE_ENSURE_YNN_STATUS(ynn_reshape_runtime(runtime_));

    for (const TensorMap& output : outputs_) {
      TfLiteTensor& tensor = context->tensors[output.tensor_index];
      size_t rank = YNN_MAX_TENSOR_RANK;
      size_t dims[YNN_MAX_TENSOR_RANK] = {0};
      TF_LITE_ENSURE_YNN_STATUS(
          ynn_get_external_value_shape(runtime_, output.val_id, &rank, dims));
      if (chunked_.has_value() &&
          output.tensor_index == chunked_->output.tensor_index &&
          rank == chunked_->output.rank) {
        dims[chunked_->output.seq_axis] = chunked_->dims.seq_len;
      }
      std::unique_ptr<TfLiteIntArray, decltype(&TfLiteIntArrayFree)>
          output_shape(TfLiteIntArrayCreate(rank), TfLiteIntArrayFree);
      TF_LITE_ENSURE(context, output_shape != nullptr);
      for (size_t d = 0; d < rank; ++d) {
        TF_LITE_ENSURE(context, dims[d] < static_cast<size_t>(
                                              std::numeric_limits<int>::max()));
        output_shape->data[d] = static_cast<int>(dims[d]);
      }
      TF_LITE_ENSURE_STATUS(
          context->ResizeTensor(context, &tensor, output_shape.release()));
    }
    return kTfLiteOk;
  }

  TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) override {
    // Also binds non-window runtime inputs (e.g. dynamic block weights) before
    // `EvalChunked` rebinds window views.
    for (const TensorMap& input : inputs_) {
      TF_LITE_ENSURE_YNN_STATUS(ynn_set_external_value_data(
          runtime_, input.val_id,
          context->tensors[input.tensor_index].data.raw));
    }
    if (chunked_.has_value()) {
      return EvalChunked(context);
    }
    for (const TensorMap& output : outputs_) {
      TF_LITE_ENSURE_YNN_STATUS(ynn_set_external_value_data(
          runtime_, output.val_id,
          context->tensors[output.tensor_index].data.raw));
    }
    TF_LITE_ENSURE_YNN_STATUS(ynn_invoke_runtime(runtime_));
    return kTfLiteOk;
  }

 private:
  struct TensorMap {
    int tensor_index;
    uint32_t val_id;
  };

  void WaitForInit() {
    if (init_task_) {
      thread_pool_->wait_for(&*init_task_);
      init_task_ = nullptr;
    }
  }

  void GetTensorShape(int tensor_index, const TfLiteTensor& tensor,
                      size_t* dims_out) const {
    if (chunked_.has_value()) {
      chunked_->GetWindowShape(tensor_index, tensor, dims_out);
    } else {
      std::copy_n(tensor.dims->data, tensor.dims->size, dims_out);
    }
  }

  TfLiteStatus BuildSubgraphAndRuntime(TfLiteContext* context) {
    WaitForInit();
    // Keep the previous runtime alive until the new subgraph is optimized so
    // its folded constants (e.g. packed weights) can be reused.
    std::unique_ptr<ynn_runtime, decltype(&ynn_delete_runtime)> old_runtime(
        runtime_, ynn_delete_runtime);
    runtime_ = nullptr;
    if (subgraph_) {
      ynn_delete_subgraph(subgraph_);
      subgraph_ = nullptr;
    }
    tensor_to_value_id_.clear();
    inputs_.clear();
    outputs_.clear();
    input_shapes_.clear();
    chunked_ = PlanChunkedState(context, node_info_, output_tensor_indices_);

    const size_t external_value_ids =
        input_tensor_indices_.size() + output_tensor_indices_.size() +
        ((chunked_.has_value() && chunked_->NeedsTailMask()) ? 1 : 0);
    uint32_t subgraph_flags = 0;
    if (options_.fast_math) {
      subgraph_flags |= YNN_FLAG_FAST_MATH;
    }
    if (options_.consistent_arithmetic) {
      subgraph_flags |= YNN_FLAG_CONSISTENT_ARITHMETIC;
    }
    if (options_.no_excess_precision) {
      subgraph_flags |= YNN_FLAG_NO_EXCESS_PRECISION;
    }
    TF_LITE_ENSURE_YNN_STATUS(
        ynn_create_subgraph(external_value_ids, subgraph_flags, &subgraph_));

    uint32_t next_external_id = 0;
    input_shapes_.resize(input_tensor_indices_.size());
    for (size_t i = 0; i < input_tensor_indices_.size(); ++i) {
      const int tensor_index = input_tensor_indices_[i];
      const TfLiteTensor& tensor = context->tensors[tensor_index];
      uint32_t val_id = next_external_id++;
      TF_LITE_ENSURE(context, tensor.dims != nullptr &&
                                  tensor.dims->size <= YNN_MAX_TENSOR_RANK);
      input_shapes_[i].assign(tensor.dims->data,
                              tensor.dims->data + tensor.dims->size);
      const ynn_type type = GetYnnType(tensor.type);
      if (type == ynn_type_invalid) {
        continue;
      }
      size_t dims[YNN_MAX_TENSOR_RANK] = {0};
      GetTensorShape(tensor_index, tensor, dims);
      const bool is_window_input =
          chunked_.has_value() && chunked_->IsWindowInput(tensor_index);
      if (IsConstant(tensor, options_.static_shape) && !is_window_input) {
        TF_LITE_ENSURE_YNN_STATUS(
            ynn_define_tensor(subgraph_, type, tensor.dims->size, dims,
                              tensor.data.raw, /*flags=*/0, &val_id));
      } else {
        TF_LITE_ENSURE_YNN_STATUS(
            ynn_define_tensor(subgraph_, type, tensor.dims->size, dims, nullptr,
                              YNN_VALUE_FLAG_EXTERNAL_INPUT, &val_id));
        inputs_.push_back({tensor_index, val_id});
      }
      tensor_to_value_id_[tensor_index] = val_id;
    }

    outputs_.reserve(output_tensor_indices_.size());
    for (int tensor_index : output_tensor_indices_) {
      const TfLiteTensor& tensor = context->tensors[tensor_index];
      uint32_t val_id = next_external_id++;
      const ynn_type type = GetYnnType(tensor.type);
      TF_LITE_ENSURE(context, type != ynn_type_invalid &&
                                  tensor.dims != nullptr &&
                                  tensor.dims->size <= YNN_MAX_TENSOR_RANK);
      size_t dims[YNN_MAX_TENSOR_RANK] = {0};
      GetTensorShape(tensor_index, tensor, dims);
      TF_LITE_ENSURE_YNN_STATUS(
          ynn_define_tensor(subgraph_, type, tensor.dims->size, dims, nullptr,
                            YNN_VALUE_FLAG_EXTERNAL_OUTPUT, &val_id));
      outputs_.push_back({tensor_index, val_id});
      tensor_to_value_id_[tensor_index] = val_id;
    }

    TF_LITE_ENSURE_STATUS(DefineGatedDeltaNodeImpl(
        context, subgraph_, tensor_to_value_id_, &next_external_id,
        chunked_.has_value() ? &*chunked_ : nullptr, node_info_));

    const uint32_t runtime_flags =
        chunked_.has_value() ? YNN_RUNTIME_FLAG_RETAIN_MEMORY : 0;
    auto init_subgraph = [this, old_runtime = old_runtime.release(),
                          runtime_flags]() {
      ynn_threadpool_t ynn_tp =
          reinterpret_cast<ynn_threadpool_t>(thread_pool_);
      init_status_ = ynn_optimize_subgraph(subgraph_, ynn_tp, 0);
      ynn_delete_runtime(old_runtime);
      if (init_status_ == ynn_status_success) {
        init_status_ =
            ynn_create_runtime(subgraph_, ynn_tp, runtime_flags, &runtime_);
      }
      ynn_delete_subgraph(subgraph_);
      subgraph_ = nullptr;
    };
    if (thread_pool_) {
      init_task_ = thread_pool_->enqueue(init_subgraph);
    } else {
      init_subgraph();
      TF_LITE_ENSURE_YNN_STATUS(init_status_);
    }
    return kTfLiteOk;
  }

  TfLiteStatus PrepareChunked(TfLiteContext* context) {
    ChunkedState& c = *chunked_;
    const GatedDeltaDims& dims = c.dims;
    const size_t T_win = c.window_seq_len;
    const size_t num_windows = (dims.seq_len + T_win - 1) / T_win;
    c.window_active.resize(num_windows);
    c.state_scratch.resize(dims.batch * dims.num_v_heads * dims.head_k_dim *
                           dims.head_v_dim);

    if (c.tail_mask_val_id != YNN_INVALID_VALUE_ID) {
      const size_t mask_dims[2] = {1, T_win};
      TF_LITE_ENSURE_YNN_STATUS(ynn_set_external_value_shape(
          runtime_, c.tail_mask_val_id, /*rank=*/2, mask_dims));
      c.tail_mask_ones.assign(T_win, 1.0f);
      c.tail_mask_partial.assign(T_win, 0.0f);
      std::fill_n(c.tail_mask_partial.begin(), dims.seq_len % T_win, 1.0f);
    }

    if (!c.is_block && dims.optional_input_index != kTfLiteOptionalTensor) {
      c.valid_len_window.resize(dims.batch);
    }

    const bool need_scratch = c.is_block
                                  ? ((dims.batch > 1) || c.has_partial_tail)
                                  : c.has_partial_tail;
    const bool precompute_strides = !c.is_block;
    for (SeqTensorBinding& b : c.seq_inputs) {
      const TfLiteTensor& t = context->tensors[b.tensor_index];
      TF_LITE_ENSURE(context, t.dims != nullptr && t.dims->size <= 4);
      size_t full_dims[4] = {};
      std::copy_n(t.dims->data, t.dims->size, full_dims);
      TF_LITE_ENSURE_STATUS(InitSeqBinding(
          context, b, absl::MakeConstSpan(full_dims, t.dims->size), T_win,
          t.type, need_scratch, precompute_strides));
    }

    // Compute output layout from `dims` rather than `out_tensor.dims`, which
    // still holds its pre-resize shape until `ResizeTensor` runs after
    // `ynn_reshape_runtime`.
    const TfLiteTensor& out_tensor = context->tensors[c.output.tensor_index];
    const size_t block_dims[3] = {dims.batch, dims.seq_len,
                                  dims.num_v_heads * dims.head_v_dim};
    const size_t update_dims[4] = {dims.batch, dims.num_v_heads, dims.seq_len,
                                   dims.head_v_dim};
    const absl::Span<const size_t> out_dims =
        c.is_block ? absl::MakeConstSpan(block_dims, 3)
                   : absl::MakeConstSpan(update_dims, 4);
    return InitSeqBinding(context, c.output, out_dims, T_win, out_tensor.type,
                          need_scratch, precompute_strides);
  }

  TfLiteStatus EvalChunked(TfLiteContext* context) {
    ChunkedState& c = *chunked_;
    const GatedDeltaDims& dims = c.dims;
    const size_t B = dims.batch;
    const size_t T = dims.seq_len;
    const size_t T_win = c.window_seq_len;
    const size_t num_windows = (T + T_win - 1) / T_win;

    const TfLiteTensor& state_in_tensor =
        context->tensors[c.state_in_tensor_index];
    TfLiteTensor& state_out_tensor = context->tensors[c.state_out_tensor_index];
    TfLiteTensor& output_tensor = context->tensors[c.output.tensor_index];
    TF_LITE_ENSURE(context, state_in_tensor.data.raw != nullptr &&
                                state_out_tensor.data.raw != nullptr &&
                                output_tensor.data.raw != nullptr);
    uint8_t* out_base = reinterpret_cast<uint8_t*>(output_tensor.data.raw);

    size_t num_active = 0;
    const int32_t* valid_len_in = nullptr;
    TF_LITE_ENSURE_STATUS(ComputeActiveWindows(context, c, num_windows,
                                               &num_active, &valid_len_in));

    const size_t state_bytes = c.state_scratch.size() * sizeof(float);
    void* const s_ping = state_out_tensor.data.raw;
    void* const s_pong = c.state_scratch.data();
    if (num_active == 0) {
      std::memset(out_base, 0, c.output.outer * T * c.output.inner_bytes);
      if (s_ping != state_in_tensor.data.raw) {
        std::memcpy(s_ping, state_in_tensor.data.raw, state_bytes);
      }
      return kTfLiteOk;
    }

    struct PoolGuard {
      ynn_runtime_t runtime;
      ~PoolGuard() { ynn_release_runtime_memory(runtime); }
    } pool_guard{runtime_};
    const void* cur_state = state_in_tensor.data.raw;
    const bool state_aliased = (cur_state == s_ping);
    const bool use_strided = !c.is_block;
    size_t active_idx = 0;

    for (size_t w = 0; w < num_windows; ++w) {
      const size_t t0 = w * T_win;
      const size_t rem = std::min(T_win, T - t0);
      if (!c.window_active[w]) {
        c.output.ZeroWindow(out_base, T, t0, rem);
        continue;
      }

      // Never alias `state_in` and `state_out` in `ynn_invoke_runtime`: when
      // the caller aliases both tensors in-place, start by writing into
      // `s_pong`; otherwise pick the parity that ends in `s_ping`.
      void* next_state = nullptr;
      if (state_aliased) {
        next_state = (cur_state == s_ping) ? s_pong : s_ping;
      } else {
        const size_t remaining_after = (num_active - 1) - active_idx;
        next_state = (remaining_after % 2 == 0) ? s_ping : s_pong;
      }
      TF_LITE_ENSURE_YNN_STATUS(ynn_set_external_value_data(
          runtime_, c.state_in_val_id, const_cast<void*>(cur_state)));
      TF_LITE_ENSURE_YNN_STATUS(ynn_set_external_value_data(
          runtime_, c.state_out_val_id, next_state));

      const bool is_full = (rem == T_win);
      if (c.tail_mask_val_id != YNN_INVALID_VALUE_ID) {
        void* mask_ptr =
            is_full ? c.tail_mask_ones.data() : c.tail_mask_partial.data();
        TF_LITE_ENSURE_YNN_STATUS(ynn_set_external_value_data(
            runtime_, c.tail_mask_val_id, mask_ptr));
      }
      if (!c.is_block && c.valid_len_val_id != YNN_INVALID_VALUE_ID) {
        for (size_t b = 0; b < B; ++b) {
          const int64_t remaining =
              static_cast<int64_t>(valid_len_in[b]) - static_cast<int64_t>(t0);
          c.valid_len_window[b] = static_cast<int32_t>(
              std::clamp<int64_t>(remaining, 0, static_cast<int64_t>(rem)));
        }
        TF_LITE_ENSURE_YNN_STATUS(ynn_set_external_value_data(
            runtime_, c.valid_len_val_id, c.valid_len_window.data()));
      }

      const bool zero_copy = c.is_block ? ((B == 1) && is_full) : is_full;
      for (SeqTensorBinding& b : c.seq_inputs) {
        const TfLiteTensor& t = context->tensors[b.tensor_index];
        TF_LITE_ENSURE(context, t.data.raw != nullptr);
        const uint8_t* src = reinterpret_cast<const uint8_t*>(t.data.raw);
        void* ptr = nullptr;
        if (zero_copy) {
          ptr = const_cast<uint8_t*>(src + t0 * b.inner_bytes);
        } else {
          b.CopyToScratch(src, T, T_win, t0, rem);
          ptr = b.scratch.data();
        }
        TF_LITE_ENSURE_YNN_STATUS(
            b.Bind(runtime_, ptr, zero_copy, use_strided));
      }

      void* out_ptr = zero_copy ? (out_base + t0 * c.output.inner_bytes)
                                : c.output.scratch.data();
      TF_LITE_ENSURE_YNN_STATUS(
          c.output.Bind(runtime_, out_ptr, zero_copy, use_strided));

      TF_LITE_ENSURE_YNN_STATUS(ynn_invoke_runtime(runtime_));

      if (!zero_copy) {
        c.output.CopyFromScratch(T, T_win, t0, rem, out_base);
      }
      cur_state = next_state;
      ++active_idx;
    }

    if (cur_state != s_ping) {
      std::memcpy(s_ping, cur_state, state_bytes);
    }
    return kTfLiteOk;
  }

  const TfLiteYNNPackDelegateOptions options_;
  slinky::thread_pool* thread_pool_ = nullptr;
  slinky::ref_count<slinky::thread_pool::task> init_task_;
  ynn_status init_status_ = ynn_status_success;
  ynn_subgraph_t subgraph_ = nullptr;
  ynn_runtime_t runtime_ = nullptr;

  NodeInfo node_info_{};
  std::vector<int> input_tensor_indices_;
  std::vector<int> output_tensor_indices_;
  std::vector<std::vector<size_t>> input_shapes_;
  TensorToValueIdMap tensor_to_value_id_;
  std::vector<TensorMap> inputs_;
  std::vector<TensorMap> outputs_;
  std::optional<ChunkedState> chunked_;
};

}  // namespace

// -----------------------------------------------------------------------------
// Public Recognition, Partitioning & Validation API
// -----------------------------------------------------------------------------

bool ShouldIsolateGatedDeltaPartition(const TfLiteRegistration* registration,
                                      const TfLiteNode* node,
                                      TfLiteContext* context) {
  if (node == nullptr || node->inputs == nullptr || context == nullptr) {
    return false;
  }
  const CompositeOpType op = ClassifyGatedDeltaOp(registration, node);
  if (op == CompositeOpType::kNone) {
    return false;
  }
  const bool is_block = (op == CompositeOpType::kGatedDeltaBlock);
  const int input_slot = is_block ? kBlockConvOut : kUpdateV;
  const int expected_rank = is_block ? 3 : 4;
  const int seq_axis = is_block ? 1 : 2;
  if (node->inputs->size <= input_slot) {
    return false;
  }
  const int idx = node->inputs->data[input_slot];
  if (idx < 0 || idx >= context->tensors_size) {
    return false;
  }
  const TfLiteTensor& tensor = context->tensors[idx];
  if (tensor.dims == nullptr || tensor.dims->size != expected_rank) {
    return false;
  }
  if (tensor.dims->data[seq_axis] > 1) {
    return true;
  }
  return tensor.dims_signature != nullptr &&
         tensor.dims_signature->size > seq_axis &&
         tensor.dims_signature->data[seq_axis] == -1;
}

TfLiteStatus IsGatedDeltaSupported(const TfLiteRegistration* registration,
                                   const TfLiteNode* node,
                                   TfLiteContext* context) {
  const CompositeOpType op = ClassifyGatedDeltaOp(registration, node);
  TF_LITE_ENSURE(context, op != CompositeOpType::kNone);
  TF_LITE_ENSURE(context, node->inputs != nullptr && node->outputs != nullptr &&
                              node->inputs->size >= 0 &&
                              node->outputs->size >= 0);

  const absl::Span<const int> inputs(node->inputs->data, node->inputs->size);
  const absl::Span<const int> outputs(node->outputs->data, node->outputs->size);
  const std::optional<flexbuffers::Map> attrs_map =
      GetFlexBufferMap(registration, node);
  TF_LITE_ENSURE(context, attrs_map.has_value());
  GatedDeltaDims dims;
  if (op == CompositeOpType::kGatedDeltaBlock) {
    TF_LITE_ENSURE(context, ParseBlockAttributes(*attrs_map).has_value());
    return ExtractAndValidateBlockDims(context, inputs, outputs,
                                       /*validate_output_shapes=*/true, &dims);
  }
  TF_LITE_ENSURE(context, ValidateStateDtype(*attrs_map));
  return ExtractAndValidateUpdateDims(context, inputs, outputs,
                                      /*validate_output_shapes=*/true, &dims);
}

// -----------------------------------------------------------------------------
// Composite Lowering & Delegate Kernel Entry Points
// -----------------------------------------------------------------------------

TfLiteStatus DefineGatedDeltaNode(TfLiteContext* context,
                                  ynn_subgraph_t subgraph,
                                  TensorToValueIdMap& tensor_to_value_id,
                                  const NodeInfo& node) {
  return DefineGatedDeltaNodeImpl(context, subgraph, tensor_to_value_id,
                                  /*next_external_id=*/nullptr,
                                  /*chunked=*/nullptr, node);
}

std::unique_ptr<GatedDeltaDelegateKernel> CreateGatedDeltaDelegateKernel(
    const TfLiteYNNPackDelegateOptions& options,
    slinky::thread_pool* thread_pool) {
  return std::make_unique<GatedDeltaDelegateKernelImpl>(options, thread_pool);
}

}  // namespace ynnpack
}  // namespace tflite
