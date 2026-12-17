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
#include "tensorflow/lite/delegates/xnnpack/qsa_delegate_kernel.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "fp16.h"  // from @FP16
#include "xnnpack.h"  // from @XNNPACK
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "pthreadpool.h"  // from @pthreadpool
#include "tensorflow/lite/builtin_ops.h"
#include "tensorflow/lite/core/c/builtin_op_data.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"

namespace tflite {
namespace xnnpack {

class QsaDelegateKernel::Impl {
 public:
  virtual ~Impl() = default;
  virtual TfLiteStatus Prepare(TfLiteContext* context) = 0;
  virtual TfLiteStatus Invoke(TfLiteContext* context) = 0;
};

namespace {

constexpr char kSparseSdpaName[] = "odml.sparse_sdpa_transposed";
constexpr char kIndexerUpdateName[] = "odml.qsa_indexer_update";
constexpr char kCacheUpdateName[] = "odml.cache_update";

// Number of KV tokens processed together by the attention inner loop.
constexpr int kTokenTile = 16;
// Minimum number of kept KV tokens per work item when one query row is split
// across threads (flash-decoding style).
constexpr int kMinTokensPerChunk = 64;
// Minimum number of complete blocks scored per work item when one indexer row
// is split across threads.
constexpr int kMinBlocksPerChunk = 128;

// ---------------------------------------------------------------------------
// fp16 <-> fp32 conversion. fp16 tensors are stored as IEEE binary16 bits.
// ---------------------------------------------------------------------------

inline float ToFloat(float v) { return v; }
inline float ToFloat(uint16_t v) { return fp16_ieee_to_fp32_value(v); }
inline float ToFloat(int8_t v) { return static_cast<float>(v); }

template <typename T>
inline T FromFloat(float v);
template <>
inline float FromFloat<float>(float v) {
  return v;
}
template <>
inline uint16_t FromFloat<uint16_t>(float v) {
  return fp16_ieee_from_fp32_value(v);
}

// Per-thread reusable XNNPACK fp16 -> fp32 unary convert operator. Reusing a
// pre-created `xnn_operator_t` per worker avoids both per-call operator setup
// overhead and global mutex contention inside `xnn_run_unary_elementwise_nc`'s
// `XNN_INIT_ONCE` guards when pthreadpool workers convert concurrently.
class Fp16Converter {
 public:
  Fp16Converter() : op_(nullptr, &xnn_delete_operator) {}

  // Call on the main thread before parallel execution so `XNN_INIT_ONCE`
  // initialization runs once outside worker tasks.
  void Init() {
    if (init_attempted_) {
      return;
    }
    init_attempted_ = true;
    xnn_operator_t raw_op = nullptr;
    if (xnn_create_unary_elementwise_nc(
            xnn_unary_convert, xnn_datatype_fp16, xnn_datatype_fp32,
            /*params=*/nullptr, /*lut=*/nullptr,
            /*input_quantization=*/nullptr, /*output_quantization=*/nullptr,
            /*flags=*/0, &raw_op) == xnn_status_success) {
      op_.reset(raw_op);
    }
  }

  void Convert(const float* src, float* dst, int n) {
    if (n > 0) {
      std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
    }
  }

  void Convert(const int8_t* src, float* dst, int n) {
    for (int i = 0; i < n; ++i) {
      dst[i] = static_cast<float>(src[i]);
    }
  }

  void Convert(const uint16_t* src, float* dst, int n) {
    if (n <= 0) {
      return;
    }
    // Pass a null threadpool because callers already run inside pthreadpool
    // tasks; keep the scalar loop for tiny slices and as a fallback.
    // XNNPACK f16->f32 microkernels can read up to XNN_EXTRA_BYTES past the
    // dispatched slice, so only dispatch a safe prefix and convert the tail
    // with the scalar loop to avoid OOB reads on unpadded buffers.
    constexpr int kMinXnnConvertElements = 64;
    constexpr int kExtraElements =
        static_cast<int>(XNN_EXTRA_BYTES / sizeof(uint16_t));
    int converted = 0;
    if (op_ != nullptr && n >= kMinXnnConvertElements + kExtraElements) {
      const int bulk = (n - kExtraElements) & ~7;
      bool ready = (bulk == last_n_);
      if (!ready) {
        ready = xnn_reshape_unary_elementwise_nc(
                    op_.get(), /*batch_size=*/1,
                    /*channels=*/static_cast<size_t>(bulk),
                    /*input_stride=*/static_cast<size_t>(bulk),
                    /*output_stride=*/static_cast<size_t>(bulk),
                    /*threadpool=*/nullptr) == xnn_status_success;
        last_n_ = ready ? bulk : 0;
      }
      if (ready &&
          xnn_setup_unary_elementwise_nc(op_.get(), src, dst) ==
              xnn_status_success &&
          xnn_run_operator(op_.get(), /*threadpool=*/nullptr) ==
              xnn_status_success) {
        converted = bulk;
      } else {
        last_n_ = 0;
      }
    }
    for (int i = converted; i < n; ++i) {
      dst[i] = fp16_ieee_to_fp32_value(src[i]);
    }
  }

  void CopyTensorSlice(const TfLiteTensor& t, size_t offset, int count,
                       float* dst) {
    if (t.type == kTfLiteFloat16) {
      Convert(GetTensorData<uint16_t>(&t) + offset, dst, count);
    } else {
      Convert(GetTensorData<float>(&t) + offset, dst, count);
    }
  }

 private:
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> op_;
  int last_n_ = 0;
  bool init_attempted_ = false;
};

// Dot product with independent per-lane partial sums so that the compiler can
// vectorize it without reassociating floating-point additions.
inline float Dot(const float* a, const float* b, int n) {
  constexpr int kLanes = 16;
  float lanes[kLanes] = {};
  int i = 0;
  for (; i + kLanes <= n; i += kLanes) {
    for (int l = 0; l < kLanes; ++l) {
      lanes[l] += a[i + l] * b[i + l];
    }
  }
  float sum = 0.0f;
  for (; i < n; ++i) {
    sum += a[i] * b[i];
  }
  for (int l = 0; l < kLanes; ++l) {
    sum += lanes[l];
  }
  return sum;
}

inline bool IsFloatType(TfLiteType type) {
  return type == kTfLiteFloat32 || type == kTfLiteFloat16;
}

// Extracts the scale of a symmetric per-tensor INT8 tensor (`scale > 0`,
// `zero_point == 0`). Returns false if `t` is not symmetrically quantized
// per-tensor.
bool GetSymmetricPerTensorInt8Scale(const TfLiteTensor& t, float* out_scale) {
  if (t.type != kTfLiteInt8 ||
      t.quantization.type != kTfLiteAffineQuantization ||
      t.quantization.params == nullptr) {
    return false;
  }
  const auto* qp =
      static_cast<const TfLiteAffineQuantization*>(t.quantization.params);
  if (qp->scale == nullptr || qp->scale->size != 1) {
    return false;
  }
  const float scale = qp->scale->data[0];
  if (!std::isfinite(scale) || scale <= 0.0f) {
    return false;
  }
  if (qp->zero_point != nullptr && qp->zero_point->size > 0) {
    if (qp->zero_point->size != 1 || qp->zero_point->data[0] != 0) {
      return false;
    }
  }
  if (out_scale != nullptr) {
    *out_scale = scale;
  }
  return true;
}

inline bool IsMaskType(TfLiteType type) {
  return type == kTfLiteBool || IsFloatType(type);
}

inline bool IsOutputIdInRange(const TfLiteContext* context, int id) {
  return id >= 0 && id < static_cast<int>(context->tensors_size);
}

// Returns true if `id` refers to a dense tensor with positive dimensions and
// fewer than 2^31 elements, so that int arithmetic on its sizes cannot
// overflow.
bool IsValidTensor(const TfLiteContext* context, int id) {
  if (!IsOutputIdInRange(context, id)) {
    return false;
  }
  const TfLiteTensor& t = context->tensors[id];
  if (t.dims == nullptr || t.sparsity != nullptr) {
    return false;
  }
  int64_t n = 1;
  for (int i = 0; i < NumDimensions(&t); ++i) {
    const int d = SizeOfDimension(&t, i);
    if (d <= 0) {
      return false;
    }
    n *= d;
    if (n > std::numeric_limits<int32_t>::max()) {
      return false;
    }
  }
  return true;
}

TfLiteStatus ResizeIfNeeded(TfLiteContext* context, int tensor_id,
                            TfLiteIntArray* shape) {
  TfLiteTensor& t = context->tensors[tensor_id];
  if (t.dims != nullptr && TfLiteIntArrayEqual(t.dims, shape)) {
    TfLiteIntArrayFree(shape);
    return kTfLiteOk;
  }
  return context->ResizeTensor(context, &t, shape);
}

// Runs `fn(thread_index, item)` for `item` in `[0, count)`.
template <typename Fn>
void ParallelForWithThread(pthreadpool_t threadpool, size_t count, Fn&& fn) {
  if (count == 0) {
    return;
  }
  if (threadpool == nullptr || count == 1) {
    for (size_t i = 0; i < count; ++i) {
      fn(0, i);
    }
    return;
  }
  using FnType = std::decay_t<Fn>;
  pthreadpool_parallelize_1d_with_thread(
      threadpool,
      [](void* ctx, size_t thread, size_t item) {
        (*static_cast<FnType*>(ctx))(thread, item);
      },
      &fn, count, /*flags=*/0);
}

size_t NumThreads(pthreadpool_t threadpool) {
  return threadpool == nullptr
             ? 1
             : std::max<size_t>(1, pthreadpool_get_threads_count(threadpool));
}

// ---------------------------------------------------------------------------
// Attributes.
// ---------------------------------------------------------------------------

const TfLiteStablehloCompositeParams* GetCompositeParams(
    const TfLiteRegistration* registration, const TfLiteNode* node) {
  if (registration == nullptr || node == nullptr ||
      registration->builtin_code != kTfLiteBuiltinStablehloComposite ||
      node->builtin_data == nullptr) {
    return nullptr;
  }
  const auto* params =
      static_cast<const TfLiteStablehloCompositeParams*>(node->builtin_data);
  if (params->name == nullptr) {
    return nullptr;
  }
  return params;
}

struct QsaAttributes {
  int compress_ratio = 0;
  int block_topk = 0;
  float scale = 0.0f;
  bool has_scale = false;
  float rms_norm_eps = 1e-6f;
  int k_ts_idx = 2;
  int v_ts_idx = 3;
};

bool ReadAttributes(TfLiteContext* context,
                    const TfLiteStablehloCompositeParams* params,
                    int node_index, QsaAttributes* attr) {
  if (params->attributes == nullptr || params->attributes_size == 0) {
    TF_LITE_KERNEL_LOG(context, "%s node #%d has no attributes", params->name,
                       node_index);
    return false;
  }
  if (!flexbuffers::VerifyBuffer(params->attributes, params->attributes_size)) {
    TF_LITE_KERNEL_LOG(context, "%s node #%d has malformed attributes",
                       params->name, node_index);
    return false;
  }
  const flexbuffers::Reference root =
      flexbuffers::GetRoot(params->attributes, params->attributes_size);
  if (!root.IsMap()) {
    TF_LITE_KERNEL_LOG(context, "%s node #%d attributes are not a map",
                       params->name, node_index);
    return false;
  }
  const flexbuffers::Map map = root.AsMap();
  // Reads an integer attribute in [lo, hi]; missing keys keep `*value`.
  auto read_int = [&](const char* key, int64_t lo, int64_t hi, bool required,
                      int* value) {
    const flexbuffers::Reference ref = map[key];
    if (ref.IsNull()) {
      return !required;
    }
    if (!ref.IsIntOrUint()) {
      return false;
    }
    const int64_t v = ref.AsInt64();
    if (v < lo || v > hi) {
      return false;
    }
    *value = static_cast<int>(v);
    return true;
  };
  // Reads a finite float attribute in [lo, +inf); missing keys keep `*value`.
  auto read_float = [&](const char* key, float lo, float* value) {
    const flexbuffers::Reference ref = map[key];
    if (ref.IsNull()) {
      return true;
    }
    if (!ref.IsNumeric()) {
      return false;
    }
    const double v = ref.AsDouble();
    if (!std::isfinite(v) || v < lo || v > std::numeric_limits<float>::max()) {
      return false;
    }
    *value = static_cast<float>(v);
    return true;
  };
  constexpr int64_t kMaxInt = std::numeric_limits<int32_t>::max();
  attr->has_scale = !map["scale"].IsNull();
  if (!read_int("compress_ratio", 1, kMaxInt, /*required=*/true,
                &attr->compress_ratio) ||
      !read_int("block_topk", 1, kMaxInt, /*required=*/true,
                &attr->block_topk) ||
      !read_int("k_ts_idx", 2, 3, /*required=*/false, &attr->k_ts_idx) ||
      !read_int("v_ts_idx", 2, 3, /*required=*/false, &attr->v_ts_idx) ||
      !read_float("scale", -std::numeric_limits<float>::max(), &attr->scale) ||
      !read_float("rms_norm_eps", 0.0f, &attr->rms_norm_eps)) {
    TF_LITE_KERNEL_LOG(context, "%s node #%d has missing or invalid attributes",
                       params->name, node_index);
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Attention mask access.
// ---------------------------------------------------------------------------

// `attention_mask` is `[B_m, 1, S_m, T]`, where B_m / S_m may be 1
// (broadcast). A FLOAT mask entry is visible iff it is > -1.
class MaskView {
 public:
  explicit MaskView(const TfLiteTensor& mask)
      : mask_(mask),
        batch_(SizeOfDimension(&mask, 0)),
        heads_(SizeOfDimension(&mask, 1)),
        rows_(SizeOfDimension(&mask, 2)),
        cols_(SizeOfDimension(&mask, 3)) {}

  static bool IsCompatible(const TfLiteTensor& mask, int batch, int rows,
                           int cols) {
    return IsMaskType(mask.type) && NumDimensions(&mask) == 4 &&
           (SizeOfDimension(&mask, 0) == batch ||
            SizeOfDimension(&mask, 0) == 1) &&
           SizeOfDimension(&mask, 1) == 1 &&
           (SizeOfDimension(&mask, 2) == rows ||
            SizeOfDimension(&mask, 2) == 1) &&
           SizeOfDimension(&mask, 3) == cols;
  }

  // Returns a pointer to `cols` visibility bytes for query row (b, s). For
  // non-BOOL masks the row is materialized into `scratch`.
  const uint8_t* Row(int b, int s, std::vector<uint8_t>* scratch,
                     Fp16Converter& cvt) const {
    const size_t bm = batch_ == 1 ? 0 : b;
    const size_t sm = rows_ == 1 ? 0 : s;
    const size_t offset = ((bm * heads_) * rows_ + sm) * cols_;
    if (mask_.type == kTfLiteBool) {
      return GetTensorData<uint8_t>(&mask_) + offset;
    }
    scratch->resize(cols_);
    uint8_t* out = scratch->data();
    if (mask_.type == kTfLiteFloat32) {
      const float* row = GetTensorData<float>(&mask_) + offset;
      for (int t = 0; t < cols_; ++t) {
        out[t] = row[t] > -1.0f ? 1 : 0;
      }
    } else {
      const uint16_t* row = GetTensorData<uint16_t>(&mask_) + offset;
      constexpr int kMaskTile = 1024;
      float buf[kMaskTile];
      for (int t0 = 0; t0 < cols_; t0 += kMaskTile) {
        const int n = std::min(kMaskTile, cols_ - t0);
        cvt.Convert(row + t0, buf, n);
        for (int i = 0; i < n; ++i) {
          out[t0 + i] = buf[i] > -1.0f ? 1 : 0;
        }
      }
    }
    return out;
  }

  // Visibility of a single entry.
  bool At(int b, int s, int t) const {
    const size_t bm = batch_ == 1 ? 0 : b;
    const size_t sm = rows_ == 1 ? 0 : s;
    const size_t i = ((bm * heads_) * rows_ + sm) * cols_ + t;
    switch (mask_.type) {
      case kTfLiteBool:
        return GetTensorData<uint8_t>(&mask_)[i] != 0;
      case kTfLiteFloat32:
        return GetTensorData<float>(&mask_)[i] > -1.0f;
      default:
        return fp16_ieee_to_fp32_value(GetTensorData<uint16_t>(&mask_)[i]) >
               -1.0f;
    }
  }

 private:
  const TfLiteTensor& mask_;
  int batch_;
  int heads_;
  int rows_;
  int cols_;
};

// Returns true if all `ratio` tokens of the block starting at `base` are
// visible; `*any` is set if at least one token is visible.
inline bool BlockVisibility(const uint8_t* vis, int base, int ratio,
                            bool* any) {
  bool all = true;
  bool some = false;
  for (int r = 0; r < ratio; ++r) {
    const bool v = vis[base + r] != 0;
    all = all && v;
    some = some || v;
  }
  *any = some;
  return all;
}

// Scans `max_blocks` blocks of `ratio` visibility bytes in `vis`, invoking
// `on_complete_range(begin_block, end_block)` for contiguous runs of complete
// blocks (every byte non-zero) and `on_partial_block(block)` for blocks with a
// mix of zero and non-zero bytes. Skips all-zero 64-byte (`8 x uint64_t`) runs
// and handles non-canonical truthy bytes (e.g. `0xFF`, `0x02`, `0x80`)
// identically to `0x01`.
template <typename CompleteFn, typename PartialFn>
void ScanVisibilityBlocks(const uint8_t* vis, int max_blocks, int ratio,
                          CompleteFn&& on_complete_range,
                          PartialFn&& on_partial_block) {
  auto check_block = [&](int j) {
    bool any = false;
    if (BlockVisibility(vis, j * ratio, ratio, &any)) {
      on_complete_range(j, j + 1);
    } else if (any) {
      on_partial_block(j);
    }
  };

  int j = 0;
  if (ratio <= 64) {
    constexpr uint64_t kOnes64 = 0x0101010101010101ULL;
    const int blocks_per_chunk = 64 / ratio;
    const size_t total_bytes = static_cast<size_t>(max_blocks) * ratio;
    for (; j < max_blocks; j += blocks_per_chunk) {
      const size_t byte_off = static_cast<size_t>(j) * ratio;
      if (total_bytes - byte_off < 64) {
        break;
      }
      uint64_t w[8];
      std::memcpy(w, vis + byte_off, sizeof(w));
      const uint64_t or_all =
          (w[0] | w[1]) | (w[2] | w[3]) | (w[4] | w[5]) | (w[6] | w[7]);
      if (or_all == 0) {
        // Only skip blocks wholly within [byte_off, byte_off + 64); any
        // straddling block is handled on the next iteration.
        continue;
      }
      const uint64_t and_all =
          (w[0] & w[1]) & (w[2] & w[3]) & (w[4] & w[5]) & (w[6] & w[7]);
      if ((and_all & kOnes64) == kOnes64) {
        on_complete_range(j, j + blocks_per_chunk);
        continue;
      }
      for (int b = 0; b < blocks_per_chunk; ++b) {
        check_block(j + b);
      }
    }
  }
  for (; j < max_blocks; ++j) {
    check_block(j);
  }
}

// ---------------------------------------------------------------------------
// odml.sparse_sdpa_transposed
// ---------------------------------------------------------------------------

struct Segment {
  int32_t begin;
  int32_t end;
};

inline void AppendSegment(std::vector<Segment>* segments, int32_t begin,
                          int32_t end) {
  if (!segments->empty() && segments->back().end == begin) {
    segments->back().end = end;
  } else {
    segments->push_back({begin, end});
  }
}

// Online-softmax accumulator state for `G` query heads.
struct SoftmaxState {
  float* m;    // [G] running max.
  float* l;    // [G] running sum.
  float* acc;  // [G, D] running weighted sum of values.
};

struct SdpaScratch {
  Fp16Converter cvt;
  std::vector<uint8_t> vis;
  std::vector<uint8_t> selected;
  std::vector<Segment> segments;
  std::vector<float> q;          // [G, D], pre-scaled.
  std::vector<float> k;          // [kTokenTile, D].
  std::vector<float> v;          // [D].
  std::vector<float> logits;     // [G, num_tokens] softmax numerators.
  std::vector<uint8_t> v_raw;    // Gathered value row (raw KV type).
  std::vector<float> v_row;      // Gathered value row in fp32.
  std::vector<float> max_logit;  // [G].
  std::vector<float> state;      // m [G], l [G], acc [G, D].
};

class SparseSdpaKernel : public QsaDelegateKernel::Impl {
 public:
  static TfLiteStatus IsSupported(TfLiteContext* context,
                                  const TfLiteNode* node,
                                  const TfLiteStablehloCompositeParams* params,
                                  int node_index,
                                  QsaAttributes* out_attr = nullptr) {
    QsaAttributes attr;
    if (!ReadAttributes(context, params, node_index, &attr)) {
      return kTfLiteError;
    }
    if (NumInputs(node) != 5 || NumOutputs(node) != 1) {
      TF_LITE_KERNEL_LOG(context, "%s node #%d expects 5 inputs and 1 output",
                         kSparseSdpaName, node_index);
      return kTfLiteError;
    }
    if (!ValidShapes(context, attr, node->inputs->data,
                     node->outputs->data[0])) {
      TF_LITE_KERNEL_LOG(context,
                         "%s node #%d: unsupported tensor types or shapes",
                         kSparseSdpaName, node_index);
      return kTfLiteError;
    }
    if (out_attr != nullptr) {
      *out_attr = attr;
    }
    return kTfLiteOk;
  }

  // Checks the types and shapes that Invoke() relies on. Called at delegation
  // time and again from Prepare() in case inputs were resized.
  static bool ValidShapes(TfLiteContext* context, const QsaAttributes& attr,
                          const int* inputs, int output_id) {
    if (!IsOutputIdInRange(context, output_id)) {
      return false;
    }
    for (int i = 0; i < 5; ++i) {
      if (!IsValidTensor(context, inputs[i])) {
        return false;
      }
    }
    const TfLiteTensor& q = context->tensors[inputs[0]];
    const TfLiteTensor& k = context->tensors[inputs[1]];
    const TfLiteTensor& v = context->tensors[inputs[2]];
    const TfLiteTensor& topk = context->tensors[inputs[3]];
    const TfLiteTensor& mask = context->tensors[inputs[4]];
    const TfLiteTensor& out = context->tensors[output_id];
    if (NumDimensions(&q) != 4 || NumDimensions(&k) != 4 ||
        NumDimensions(&v) != 4 || NumDimensions(&topk) != 3 ||
        NumDimensions(&mask) != 4) {
      return false;
    }
    const bool kv_is_float = IsFloatType(k.type) && k.type == v.type;
    const bool kv_is_int8 = GetSymmetricPerTensorInt8Scale(k, nullptr) &&
                            GetSymmetricPerTensorInt8Scale(v, nullptr);
    if (!IsFloatType(q.type) || !IsFloatType(out.type) ||
        (!kv_is_float && !kv_is_int8) || topk.type != kTfLiteInt32) {
      return false;
    }
    const int batch = SizeOfDimension(&q, 0);
    const int num_q_heads = SizeOfDimension(&q, 1);
    const int seq_len = SizeOfDimension(&q, 2);
    const int head_dim = SizeOfDimension(&q, 3);
    const int num_kv_heads = SizeOfDimension(&k, 1);
    const int kv_len = SizeOfDimension(&k, attr.k_ts_idx);
    const int k_dim = SizeOfDimension(&k, attr.k_ts_idx == 2 ? 3 : 2);
    const int v_len = SizeOfDimension(&v, attr.v_ts_idx);
    const int v_dim = SizeOfDimension(&v, attr.v_ts_idx == 2 ? 3 : 2);
    return SizeOfDimension(&k, 0) == batch && SizeOfDimension(&v, 0) == batch &&
           SizeOfDimension(&v, 1) == num_kv_heads &&
           num_q_heads % num_kv_heads == 0 && k_dim == head_dim &&
           v_dim == head_dim && v_len == kv_len &&
           kv_len >= attr.compress_ratio &&
           SizeOfDimension(&topk, 0) == batch &&
           SizeOfDimension(&topk, 1) == seq_len &&
           MaskView::IsCompatible(mask, batch, seq_len, kv_len);
  }

  static std::unique_ptr<SparseSdpaKernel> Create(
      TfLiteContext* context, const TfLiteNode* node,
      const TfLiteStablehloCompositeParams* params, int node_index,
      pthreadpool_t threadpool) {
    QsaAttributes attr;
    if (IsSupported(context, node, params, node_index, &attr) != kTfLiteOk) {
      return nullptr;
    }
    return std::unique_ptr<SparseSdpaKernel>(
        new SparseSdpaKernel(attr, node, threadpool));
  }

  TfLiteStatus Prepare(TfLiteContext* context) override {
    const int inputs[] = {query_id_, key_id_, value_id_, topk_id_, mask_id_};
    if (!ValidShapes(context, attr_, inputs, output_id_)) {
      TF_LITE_KERNEL_LOG(context, "%s: unsupported tensor shapes",
                         kSparseSdpaName);
      return kTfLiteError;
    }
    const TfLiteTensor& q = context->tensors[query_id_];
    if (!attr_.has_scale) {
      attr_.scale =
          1.0f / std::sqrt(static_cast<float>(SizeOfDimension(&q, 3)));
    }
    TfLiteIntArray* shape = TfLiteIntArrayCreate(4);
    shape->data[0] = SizeOfDimension(&q, 0);
    shape->data[1] = SizeOfDimension(&q, 2);
    shape->data[2] = SizeOfDimension(&q, 1);
    shape->data[3] = SizeOfDimension(&q, 3);
    return ResizeIfNeeded(context, output_id_, shape);
  }

  TfLiteStatus Invoke(TfLiteContext* context) override {
    const TfLiteTensor& k = context->tensors[key_id_];
    const TfLiteTensor& v = context->tensors[value_id_];
    // The scheduling in InvokeImpl() is shared by the three KV element types;
    // only the attention kernel differs.
    float k_scale = 1.0f;
    float v_scale = 1.0f;
    size_t kv_elem_size = sizeof(float);
    AttendFn attend = &SparseSdpaKernel::AttendErased<float>;
    if (k.type == kTfLiteInt8) {
      if (!GetSymmetricPerTensorInt8Scale(k, &k_scale) ||
          !GetSymmetricPerTensorInt8Scale(v, &v_scale)) {
        TF_LITE_KERNEL_LOG(context, "%s invalid int8 KV quantization",
                           kSparseSdpaName);
        return kTfLiteError;
      }
      kv_elem_size = sizeof(int8_t);
      attend = &SparseSdpaKernel::AttendErased<int8_t>;
    } else if (k.type == kTfLiteFloat16) {
      kv_elem_size = sizeof(uint16_t);
      attend = &SparseSdpaKernel::AttendErased<uint16_t>;
    }
    return InvokeImpl(context, k_scale, v_scale, kv_elem_size, attend);
  }

 private:
  SparseSdpaKernel(const QsaAttributes& attr, const TfLiteNode* node,
                   pthreadpool_t threadpool)
      : attr_(attr),
        query_id_(node->inputs->data[0]),
        key_id_(node->inputs->data[1]),
        value_id_(node->inputs->data[2]),
        topk_id_(node->inputs->data[3]),
        mask_id_(node->inputs->data[4]),
        output_id_(node->outputs->data[0]),
        threadpool_(threadpool) {}

  struct Geometry {
    int batch;
    int num_q_heads;
    int num_kv_heads;
    int groups;
    int seq_len;
    int head_dim;
    int kv_len;
    int ratio;
    int max_blocks;
    int block_tokens;
    int topk;
  };

  void InitScratch(const Geometry& g, SdpaScratch* s) const {
    s->cvt.Init();
    s->q.resize(static_cast<size_t>(g.groups) * g.head_dim);
    s->k.resize(static_cast<size_t>(kTokenTile) * g.head_dim);
    s->v.resize(g.head_dim);
    s->max_logit.resize(g.groups);
    s->state.resize(static_cast<size_t>(g.groups) * (g.head_dim + 2));
  }

  // Builds the kept & visible KV token ranges of query row (b, s).
  void BuildSegments(const Geometry& g, const MaskView& mask,
                     const int32_t* topk, int b, int s,
                     SdpaScratch* scratch) const {
    const uint8_t* vis = mask.Row(b, s, &scratch->vis, scratch->cvt);
    // `selected` stays all-zero between calls (every marked slot is cleared on
    // exit below), so only zero-fill newly grown capacity.
    if (scratch->selected.size() < static_cast<size_t>(g.max_blocks)) {
      scratch->selected.resize(static_cast<size_t>(g.max_blocks), 0);
    }
    uint8_t* selected = scratch->selected.data();
    const int32_t* row_topk =
        topk + (static_cast<size_t>(b) * g.seq_len + s) * g.topk;
    for (int i = 0; i < g.topk; ++i) {
      const int32_t idx = row_topk[i];
      if (idx >= 0 && idx < g.max_blocks) {
        selected[idx] = 1;
      }
    }
    std::vector<Segment>& segments = scratch->segments;
    segments.clear();
    const int ratio = g.ratio;
    ScanVisibilityBlocks(
        vis, g.max_blocks, ratio,
        [&](int begin_blk, int end_blk) {
          for (int j = begin_blk; j < end_blk; ++j) {
            if (selected[j]) {
              AppendSegment(&segments, j * ratio, (j + 1) * ratio);
            }
          }
        },
        [&](int j) {
          // Incomplete blocks are always kept, restricted to visible tokens.
          const int base = j * ratio;
          for (int r = 0; r < ratio; ++r) {
            if (vis[base + r] != 0) {
              AppendSegment(&segments, base + r, base + r + 1);
            }
          }
        });
    for (int t = g.block_tokens; t < g.kv_len; ++t) {
      if (vis[t]) {
        AppendSegment(&segments, t, t + 1);
      }
    }
    for (int i = 0; i < g.topk; ++i) {
      const int32_t idx = row_topk[i];
      if (idx >= 0 && idx < g.max_blocks) {
        selected[idx] = 0;
      }
    }
  }

  // Loads the [G, D] query block of (b, s, kv_head) into `scratch->q`,
  // pre-multiplied by `query_scale` (attention scale * k_scale).
  void LoadQuery(const Geometry& g, const TfLiteTensor& q, int b, int s,
                 int kv_head, float query_scale, SdpaScratch* scratch) const {
    float* dst = scratch->q.data();
    if (g.seq_len == 1) {
      const size_t offset =
          (static_cast<size_t>(b) * g.num_q_heads + kv_head * g.groups) *
          g.head_dim;
      scratch->cvt.CopyTensorSlice(q, offset, g.groups * g.head_dim, dst);
    } else {
      for (int gi = 0; gi < g.groups; ++gi) {
        const int h = kv_head * g.groups + gi;
        const size_t offset =
            ((static_cast<size_t>(b) * g.num_q_heads + h) * g.seq_len + s) *
            g.head_dim;
        scratch->cvt.CopyTensorSlice(q, offset, g.head_dim,
                                     dst + gi * g.head_dim);
      }
    }
    for (int i = 0; i < g.groups * g.head_dim; ++i) {
      dst[i] *= query_scale;
    }
  }

  static void ResetState(const Geometry& g, SoftmaxState* st) {
    std::fill(st->m, st->m + g.groups, -std::numeric_limits<float>::infinity());
    std::fill(st->l, st->l + g.groups, 0.0f);
    std::fill(st->acc, st->acc + static_cast<size_t>(g.groups) * g.head_dim,
              0.0f);
  }

  // Accumulates attention over `segments` into `st`. Logits of all tokens are
  // computed first; when the value cache is `[D, T]` (`v_ts_idx == 3`) values
  // are then gathered row by row, which keeps the strided reads TLB-friendly
  // and turns the weighted sum into `G` dot products per row.
  template <typename KV>
  void Attend(const Geometry& g, const KV* k_head, const KV* v_head,
              const Segment* segments, size_t num_segments,
              SdpaScratch* scratch, SoftmaxState* st) const {
    const int dim = g.head_dim;
    const int groups = g.groups;
    const size_t kv_len = g.kv_len;
    size_t num_tokens = 0;
    for (size_t si = 0; si < num_segments; ++si) {
      num_tokens += segments[si].end - segments[si].begin;
    }
    if (num_tokens == 0) {
      return;
    }
    // Softmax numerators, [G, num_tokens].
    scratch->logits.resize(num_tokens * groups);
    float* probs = scratch->logits.data();
    const float* q = scratch->q.data();
    float* kbuf = scratch->k.data();

    // 1. Logits; K is read in tiles of up to kTokenTile tokens.
    float* max_logit = scratch->max_logit.data();
    std::fill(max_logit, max_logit + groups,
              -std::numeric_limits<float>::infinity());
    size_t idx = 0;
    for (size_t si = 0; si < num_segments; ++si) {
      for (int t0 = segments[si].begin; t0 < segments[si].end;
           t0 += kTokenTile) {
        const int n = std::min(kTokenTile, segments[si].end - t0);
        if (attr_.k_ts_idx == 2) {
          scratch->cvt.Convert(k_head + static_cast<size_t>(t0) * dim, kbuf,
                               n * dim);
        } else {
          for (int d = 0; d < dim; ++d) {
            const KV* src = k_head + d * kv_len + t0;
            for (int j = 0; j < n; ++j) {
              kbuf[j * dim + d] = ToFloat(src[j]);
            }
          }
        }
        for (int gi = 0; gi < groups; ++gi) {
          float* pg = probs + gi * num_tokens + idx;
          for (int j = 0; j < n; ++j) {
            pg[j] = Dot(q + gi * dim, kbuf + j * dim, dim);
            max_logit[gi] = std::max(max_logit[gi], pg[j]);
          }
        }
        idx += n;
      }
    }

    // 2. Online-softmax update.
    for (int gi = 0; gi < groups; ++gi) {
      if (max_logit[gi] > st->m[gi]) {
        if (st->l[gi] != 0.0f) {
          const float corr = std::exp(st->m[gi] - max_logit[gi]);
          st->l[gi] *= corr;
          float* acc = st->acc + gi * dim;
          for (int d = 0; d < dim; ++d) {
            acc[d] *= corr;
          }
        }
        st->m[gi] = max_logit[gi];
      }
      float* pg = probs + gi * num_tokens;
      const float m = st->m[gi];
      float sum = 0.0f;
      for (size_t i = 0; i < num_tokens; ++i) {
        pg[i] = std::exp(pg[i] - m);
        sum += pg[i];
      }
      st->l[gi] += sum;
    }

    // 3. Weighted sum of values.
    if (attr_.v_ts_idx == 3) {
      scratch->v_raw.resize(num_tokens * sizeof(KV));
      scratch->v_row.resize(num_tokens);
      KV* raw = reinterpret_cast<KV*>(scratch->v_raw.data());
      float* vrow = scratch->v_row.data();
      for (int d = 0; d < dim; ++d) {
        const KV* row = v_head + d * kv_len;
        size_t i = 0;
        for (size_t si = 0; si < num_segments; ++si) {
          const int len = segments[si].end - segments[si].begin;
          std::memcpy(raw + i, row + segments[si].begin, len * sizeof(KV));
          i += len;
        }
        scratch->cvt.Convert(raw, vrow, static_cast<int>(num_tokens));
        for (int gi = 0; gi < groups; ++gi) {
          st->acc[gi * dim + d] +=
              Dot(probs + gi * num_tokens, vrow, static_cast<int>(num_tokens));
        }
      }
    } else {
      float* vbuf = scratch->v.data();
      size_t i = 0;
      for (size_t si = 0; si < num_segments; ++si) {
        for (int t = segments[si].begin; t < segments[si].end; ++t, ++i) {
          scratch->cvt.Convert(v_head + static_cast<size_t>(t) * dim, vbuf,
                               dim);
          for (int gi = 0; gi < groups; ++gi) {
            const float p = probs[gi * num_tokens + i];
            float* acc = st->acc + gi * dim;
            for (int d = 0; d < dim; ++d) {
              acc[d] += p * vbuf[d];
            }
          }
        }
      }
    }
  }

  void WriteOutput(const Geometry& g, TfLiteTensor& out, int b, int s,
                   int kv_head, float v_scale, const SoftmaxState& st) const {
    for (int gi = 0; gi < g.groups; ++gi) {
      const int h = kv_head * g.groups + gi;
      const size_t offset =
          ((static_cast<size_t>(b) * g.seq_len + s) * g.num_q_heads + h) *
          g.head_dim;
      const float out_scale = st.l[gi] > 0.0f ? v_scale / st.l[gi] : 0.0f;
      const float* acc = st.acc + gi * g.head_dim;
      if (out.type == kTfLiteFloat16) {
        uint16_t* dst = GetTensorData<uint16_t>(&out) + offset;
        for (int d = 0; d < g.head_dim; ++d) {
          dst[d] = fp16_ieee_from_fp32_value(acc[d] * out_scale);
        }
      } else {
        float* dst = GetTensorData<float>(&out) + offset;
        for (int d = 0; d < g.head_dim; ++d) {
          dst[d] = acc[d] * out_scale;
        }
      }
    }
  }

  SoftmaxState StateView(const Geometry& g, float* base) const {
    return SoftmaxState{base, base + g.groups, base + 2 * g.groups};
  }

  // Attend<KV>() behind a signature that does not depend on the KV element
  // type, so that the scheduling in InvokeImpl() is compiled once.
  using AttendFn = void (*)(const SparseSdpaKernel*, const Geometry&,
                            const void*, const void*, const Segment*, size_t,
                            SdpaScratch*, SoftmaxState*);

  template <typename KV>
  static void AttendErased(const SparseSdpaKernel* kernel, const Geometry& g,
                           const void* k_head, const void* v_head,
                           const Segment* segments, size_t num_segments,
                           SdpaScratch* scratch, SoftmaxState* st) {
    kernel->Attend(g, static_cast<const KV*>(k_head),
                   static_cast<const KV*>(v_head), segments, num_segments,
                   scratch, st);
  }

  // `kv_elem_size` is the size of one K/V element and `attend` the kernel for
  // that element type.
  TfLiteStatus InvokeImpl(TfLiteContext* context, float k_scale, float v_scale,
                          size_t kv_elem_size, AttendFn attend) {
    const TfLiteTensor& q = context->tensors[query_id_];
    const TfLiteTensor& k = context->tensors[key_id_];
    const TfLiteTensor& v = context->tensors[value_id_];
    const TfLiteTensor& topk_tensor = context->tensors[topk_id_];
    const TfLiteTensor& mask_tensor = context->tensors[mask_id_];
    TfLiteTensor& out = context->tensors[output_id_];
    const uint8_t* k_data = GetTensorData<uint8_t>(&k);
    const uint8_t* v_data = GetTensorData<uint8_t>(&v);
    const int32_t* topk = GetTensorData<int32_t>(&topk_tensor);
    if (q.data.raw_const == nullptr || k_data == nullptr || v_data == nullptr ||
        topk == nullptr || mask_tensor.data.raw_const == nullptr ||
        out.data.raw == nullptr) {
      TF_LITE_KERNEL_LOG(context, "%s received a null tensor data pointer",
                         kSparseSdpaName);
      return kTfLiteError;
    }

    Geometry g;
    g.batch = SizeOfDimension(&q, 0);
    g.num_q_heads = SizeOfDimension(&q, 1);
    g.seq_len = SizeOfDimension(&q, 2);
    g.head_dim = SizeOfDimension(&q, 3);
    g.num_kv_heads = SizeOfDimension(&k, 1);
    g.groups = g.num_q_heads / g.num_kv_heads;
    g.kv_len = SizeOfDimension(&k, attr_.k_ts_idx);
    g.ratio = attr_.compress_ratio;
    g.max_blocks = g.kv_len / g.ratio;
    g.block_tokens = g.max_blocks * g.ratio;
    g.topk = SizeOfDimension(&topk_tensor, 2);
    if (NumElements(&out) != NumElements(&q)) {
      TF_LITE_KERNEL_LOG(context, "%s output size mismatch", kSparseSdpaName);
      return kTfLiteError;
    }

    const MaskView mask(mask_tensor);
    const size_t head_stride =
        static_cast<size_t>(g.kv_len) * g.head_dim * kv_elem_size;
    auto head_ptr = [&](const uint8_t* base, int b, int h) {
      return base + (static_cast<size_t>(b) * g.num_kv_heads + h) * head_stride;
    };

    const float query_scale = attr_.scale * k_scale;
    const size_t num_threads = NumThreads(threadpool_);
    const size_t num_rows = static_cast<size_t>(g.batch) * g.seq_len;
    // Scratch buffers persist across Invoke() calls and only grow.
    if (scratch_.size() < num_threads) {
      scratch_.resize(num_threads);
    }
    std::vector<SdpaScratch>& scratch = scratch_;
    for (size_t t = 0; t < num_threads; ++t) {
      InitScratch(g, &scratch[t]);
    }

    if (num_rows >= 2 * num_threads) {
      // Row mode: one work item per query row; all KV heads of the row reuse
      // the same token ranges.
      ParallelForWithThread(
          threadpool_, num_rows, [&](size_t thread, size_t row) {
            SdpaScratch& s = scratch[thread];
            const int b = static_cast<int>(row / g.seq_len);
            const int sq = static_cast<int>(row % g.seq_len);
            BuildSegments(g, mask, topk, b, sq, &s);
            SoftmaxState st = StateView(g, s.state.data());
            for (int h = 0; h < g.num_kv_heads; ++h) {
              LoadQuery(g, q, b, sq, h, query_scale, &s);
              ResetState(g, &st);
              attend(this, g, head_ptr(k_data, b, h), head_ptr(v_data, b, h),
                     s.segments.data(), s.segments.size(), &s, &st);
              WriteOutput(g, out, b, sq, h, v_scale, st);
            }
          });
      return kTfLiteOk;
    }

    // Split mode (decode): split the kept tokens of each row into chunks that
    // are processed in parallel and merged afterwards.
    const size_t state_size = static_cast<size_t>(g.groups) * (g.head_dim + 2);
    std::vector<Segment>& chunk_segments = chunk_segments_;
    std::vector<size_t>& chunk_offsets = chunk_offsets_;
    std::vector<float>& partials = partials_;
    for (size_t row = 0; row < num_rows; ++row) {
      const int b = static_cast<int>(row / g.seq_len);
      const int sq = static_cast<int>(row % g.seq_len);
      BuildSegments(g, mask, topk, b, sq, &scratch[0]);
      const std::vector<Segment>& segments = scratch[0].segments;
      size_t total = 0;
      for (const Segment& seg : segments) {
        total += seg.end - seg.begin;
      }
      const size_t wanted =
          (2 * num_threads + g.num_kv_heads - 1) / g.num_kv_heads;
      const size_t num_chunks =
          std::max<size_t>(1, std::min(wanted, total / kMinTokensPerChunk));
      const size_t chunk_tokens = (total + num_chunks - 1) / num_chunks;
      chunk_segments.clear();
      chunk_offsets.assign(1, 0);
      size_t in_chunk = 0;
      for (const Segment& seg : segments) {
        int32_t begin = seg.begin;
        while (begin < seg.end) {
          const int32_t end = static_cast<int32_t>(
              std::min<size_t>(seg.end, begin + (chunk_tokens - in_chunk)));
          chunk_segments.push_back({begin, end});
          in_chunk += end - begin;
          begin = end;
          if (in_chunk == chunk_tokens) {
            chunk_offsets.push_back(chunk_segments.size());
            in_chunk = 0;
          }
        }
      }
      if (chunk_offsets.back() != chunk_segments.size()) {
        chunk_offsets.push_back(chunk_segments.size());
      }
      const size_t chunks = std::max<size_t>(1, chunk_offsets.size() - 1);
      if (chunk_offsets.size() == 1) {
        chunk_offsets.push_back(0);
      }
      partials.resize(chunks * g.num_kv_heads * state_size);
      ParallelForWithThread(
          threadpool_, chunks * g.num_kv_heads,
          [&](size_t thread, size_t item) {
            SdpaScratch& s = scratch[thread];
            const int h = static_cast<int>(item / chunks);
            const size_t c = item % chunks;
            LoadQuery(g, q, b, sq, h, query_scale, &s);
            SoftmaxState st = StateView(g, partials.data() + item * state_size);
            ResetState(g, &st);
            const size_t seg_count = chunk_offsets[c + 1] - chunk_offsets[c];
            attend(this, g, head_ptr(k_data, b, h), head_ptr(v_data, b, h),
                   seg_count == 0 ? nullptr
                                  : chunk_segments.data() + chunk_offsets[c],
                   seg_count, &s, &st);
          });
      // Merge the partial softmax states of each KV head.
      SoftmaxState merged = StateView(g, scratch[0].state.data());
      for (int h = 0; h < g.num_kv_heads; ++h) {
        ResetState(g, &merged);
        for (size_t c = 0; c < chunks; ++c) {
          const SoftmaxState part =
              StateView(g, partials.data() + (h * chunks + c) * state_size);
          for (int gi = 0; gi < g.groups; ++gi) {
            if (part.l[gi] == 0.0f) {
              continue;
            }
            const float m = std::max(merged.m[gi], part.m[gi]);
            const float a =
                merged.l[gi] == 0.0f ? 0.0f : std::exp(merged.m[gi] - m);
            const float p = std::exp(part.m[gi] - m);
            float* acc = merged.acc + gi * g.head_dim;
            const float* pacc = part.acc + gi * g.head_dim;
            for (int d = 0; d < g.head_dim; ++d) {
              acc[d] = acc[d] * a + pacc[d] * p;
            }
            merged.l[gi] = merged.l[gi] * a + part.l[gi] * p;
            merged.m[gi] = m;
          }
        }
        WriteOutput(g, out, b, sq, h, v_scale, merged);
      }
    }
    return kTfLiteOk;
  }

  QsaAttributes attr_;
  int query_id_;
  int key_id_;
  int value_id_;
  int topk_id_;
  int mask_id_;
  int output_id_;
  pthreadpool_t threadpool_;
  // Per-thread and split-mode scratch, reused across Invoke() calls.
  std::vector<SdpaScratch> scratch_;
  std::vector<Segment> chunk_segments_;
  std::vector<size_t> chunk_offsets_;
  std::vector<float> partials_;
};

// ---------------------------------------------------------------------------
// odml.qsa_indexer_update
// ---------------------------------------------------------------------------

struct IndexerScratch {
  Fp16Converter cvt;
  std::vector<uint8_t> vis;
  std::vector<float> q;     // [H, D].
  std::vector<float> pool;  // [run, D].
  std::vector<std::pair<float, int32_t>> candidates;
};

class IndexerUpdateKernel : public QsaDelegateKernel::Impl {
 public:
  enum Input {
    kQIdx = 0,
    kKIdxNew,
    kRingK,
    kBlockKPool,
    kKNormWeight,
    kBlockCos,
    kBlockSin,
    kStartPos,
    kAttentionMask,
    kNumInputs,
  };
  enum Output {
    kTopk = 0,
    kNewRingK,
    kNewBlockKPool,
    kNumOutputs,
  };

  static TfLiteStatus IsSupported(TfLiteContext* context,
                                  const TfLiteNode* node,
                                  const TfLiteStablehloCompositeParams* params,
                                  int node_index,
                                  QsaAttributes* out_attr = nullptr) {
    QsaAttributes attr;
    if (!ReadAttributes(context, params, node_index, &attr)) {
      return kTfLiteError;
    }
    if (NumInputs(node) != kNumInputs || NumOutputs(node) != kNumOutputs) {
      TF_LITE_KERNEL_LOG(context, "%s node #%d expects %d inputs, %d outputs",
                         kIndexerUpdateName, node_index, kNumInputs,
                         kNumOutputs);
      return kTfLiteError;
    }
    if (!ValidShapes(context, attr, node->inputs->data, node->outputs->data)) {
      TF_LITE_KERNEL_LOG(context,
                         "%s node #%d: unsupported tensor types or shapes",
                         kIndexerUpdateName, node_index);
      return kTfLiteError;
    }
    if (out_attr != nullptr) {
      *out_attr = attr;
    }
    return kTfLiteOk;
  }

  // Checks the types and shapes that Invoke() relies on. Called at delegation
  // time and again from Prepare() in case inputs were resized.
  static bool ValidShapes(TfLiteContext* context, const QsaAttributes& attr,
                          const int* inputs, const int* outputs) {
    for (int i = 0; i < kNumOutputs; ++i) {
      if (!IsOutputIdInRange(context, outputs[i])) {
        return false;
      }
    }
    for (int i = 0; i < kNumInputs; ++i) {
      if (!IsValidTensor(context, inputs[i])) {
        return false;
      }
    }
    auto in = [&](int i) -> const TfLiteTensor& {
      return context->tensors[inputs[i]];
    };
    auto out = [&](int i) -> const TfLiteTensor& {
      return context->tensors[outputs[i]];
    };
    const TfLiteTensor& q = in(kQIdx);
    const TfLiteTensor& k_new = in(kKIdxNew);
    const TfLiteTensor& ring = in(kRingK);
    const TfLiteTensor& pool = in(kBlockKPool);
    const TfLiteTensor& weight = in(kKNormWeight);
    const TfLiteTensor& cos = in(kBlockCos);
    const TfLiteTensor& sin = in(kBlockSin);
    const TfLiteTensor& start_pos = in(kStartPos);
    const TfLiteTensor& mask = in(kAttentionMask);
    if (NumDimensions(&q) != 4 || NumDimensions(&k_new) != 3 ||
        NumDimensions(&ring) != 3 || NumDimensions(&pool) != 3 ||
        NumDimensions(&weight) < 1 || NumDimensions(&cos) != 3 ||
        NumDimensions(&sin) != 3 || NumDimensions(&mask) != 4) {
      return false;
    }
    if (!IsFloatType(q.type) || !IsFloatType(ring.type) ||
        k_new.type != ring.type || pool.type != ring.type ||
        !IsFloatType(weight.type) || !IsFloatType(cos.type) ||
        sin.type != cos.type || start_pos.type != kTfLiteInt32 ||
        out(kTopk).type != kTfLiteInt32 || out(kNewRingK).type != ring.type ||
        out(kNewBlockKPool).type != pool.type) {
      return false;
    }
    const int batch = SizeOfDimension(&q, 0);
    const int seq_len = SizeOfDimension(&q, 1);
    const int dim = SizeOfDimension(&q, 3);
    const int max_blocks = SizeOfDimension(&pool, 1);
    const int rotary_dim = SizeOfDimension(&cos, 2);
    const int kv_len = SizeOfDimension(&mask, 3);
    return SizeOfDimension(&k_new, 0) == batch &&
           SizeOfDimension(&k_new, 1) == seq_len &&
           SizeOfDimension(&k_new, 2) == dim &&
           SizeOfDimension(&ring, 0) == batch &&
           SizeOfDimension(&ring, 1) == attr.compress_ratio &&
           SizeOfDimension(&ring, 2) == dim &&
           SizeOfDimension(&pool, 0) == batch &&
           SizeOfDimension(&pool, 2) == dim && NumElements(&weight) == dim &&
           SizeOfDimension(&cos, 0) == 1 &&
           SizeOfDimension(&cos, 1) == max_blocks && rotary_dim <= dim &&
           rotary_dim % 2 == 0 && TfLiteIntArrayEqual(cos.dims, sin.dims) &&
           NumElements(&start_pos) == 1 &&
           static_cast<int64_t>(max_blocks) * attr.compress_ratio <= kv_len &&
           MaskView::IsCompatible(mask, batch, seq_len, kv_len);
  }

  static std::unique_ptr<IndexerUpdateKernel> Create(
      TfLiteContext* context, const TfLiteNode* node,
      const TfLiteStablehloCompositeParams* params, int node_index,
      pthreadpool_t threadpool) {
    QsaAttributes attr;
    if (IsSupported(context, node, params, node_index, &attr) != kTfLiteOk) {
      return nullptr;
    }
    return std::unique_ptr<IndexerUpdateKernel>(
        new IndexerUpdateKernel(attr, node, threadpool));
  }

  TfLiteStatus Prepare(TfLiteContext* context) override {
    if (!ValidShapes(context, attr_, inputs_, outputs_)) {
      TF_LITE_KERNEL_LOG(context, "%s: unsupported tensor shapes",
                         kIndexerUpdateName);
      return kTfLiteError;
    }
    const TfLiteTensor& q = context->tensors[inputs_[kQIdx]];
    scale_ = attr_.has_scale
                 ? attr_.scale
                 : 1.0f / std::sqrt(static_cast<float>(SizeOfDimension(&q, 3)));
    TfLiteIntArray* topk_shape = TfLiteIntArrayCreate(3);
    topk_shape->data[0] = SizeOfDimension(&q, 0);
    topk_shape->data[1] = SizeOfDimension(&q, 1);
    topk_shape->data[2] = attr_.block_topk;
    TF_LITE_ENSURE_STATUS(ResizeIfNeeded(context, outputs_[kTopk], topk_shape));
    TF_LITE_ENSURE_STATUS(ResizeIfNeeded(
        context, outputs_[kNewRingK],
        TfLiteIntArrayCopy(context->tensors[inputs_[kRingK]].dims)));
    return ResizeIfNeeded(
        context, outputs_[kNewBlockKPool],
        TfLiteIntArrayCopy(context->tensors[inputs_[kBlockKPool]].dims));
  }

  TfLiteStatus Invoke(TfLiteContext* context) override {
    for (int i = 0; i < kNumInputs; ++i) {
      if (context->tensors[inputs_[i]].data.raw_const == nullptr) {
        TF_LITE_KERNEL_LOG(context, "%s input #%d has no data",
                           kIndexerUpdateName, i);
        return kTfLiteError;
      }
    }
    for (int i = 0; i < kNumOutputs; ++i) {
      if (context->tensors[outputs_[i]].data.raw == nullptr) {
        TF_LITE_KERNEL_LOG(context, "%s output #%d has no data",
                           kIndexerUpdateName, i);
        return kTfLiteError;
      }
    }
    if (context->tensors[inputs_[kRingK]].type == kTfLiteFloat16) {
      return InvokeTyped<uint16_t>(context);
    }
    return InvokeTyped<float>(context);
  }

 private:
  IndexerUpdateKernel(const QsaAttributes& attr, const TfLiteNode* node,
                      pthreadpool_t threadpool)
      : attr_(attr), threadpool_(threadpool) {
    for (int i = 0; i < kNumInputs; ++i) {
      inputs_[i] = node->inputs->data[i];
    }
    for (int i = 0; i < kNumOutputs; ++i) {
      outputs_[i] = node->outputs->data[i];
    }
  }

  // Quantizes an intermediate fp32 scalar to `type` (identity for fp32) to
  // match the explicit `.to(act_dtype)` casts in the reference decomposition
  // (`mean -> cast -> rms_norm -> cast -> weight mul -> cast -> rope -> cast`).
  static float QuantizeToActivationPrecision(TfLiteType type, float v) {
    return type == kTfLiteFloat16
               ? fp16_ieee_to_fp32_value(fp16_ieee_from_fp32_value(v))
               : v;
  }

  // Mean-pools `ratio` raw keys, applies RMSNorm and partial RoPE, rounding to
  // the activation type exactly where the reference decomposition does.
  // `raw` is [ratio, D] in fp32 (exactly representable in `act_type`).
  void PoolBlock(const float* raw, const float* weight, const TfLiteTensor& cos,
                 const TfLiteTensor& sin, int block, TfLiteType act_type,
                 int dim, float* cos_buf, float* sin_buf, Fp16Converter& cvt,
                 float* out) const {
    const int ratio = attr_.compress_ratio;
    float sum_sq = 0.0f;
    for (int d = 0; d < dim; ++d) {
      float sum = 0.0f;
      for (int r = 0; r < ratio; ++r) {
        sum += raw[r * dim + d];
      }
      out[d] = QuantizeToActivationPrecision(act_type,
                                             sum / static_cast<float>(ratio));
      sum_sq += out[d] * out[d];
    }
    const float inv_rms =
        1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + attr_.rms_norm_eps);
    for (int d = 0; d < dim; ++d) {
      const float normed =
          QuantizeToActivationPrecision(act_type, out[d] * inv_rms);
      out[d] = QuantizeToActivationPrecision(
          act_type,
          normed * QuantizeToActivationPrecision(act_type, weight[d]));
    }
    const int rotary_dim = SizeOfDimension(&cos, 2);
    const int half = rotary_dim / 2;
    const size_t base = static_cast<size_t>(block) * rotary_dim;
    cvt.CopyTensorSlice(cos, base, rotary_dim, cos_buf);
    cvt.CopyTensorSlice(sin, base, rotary_dim, sin_buf);
    for (int i = 0; i < half; ++i) {
      const float x1 = out[i];
      const float x2 = out[i + half];
      const float r0 = x1 * cos_buf[i] - x2 * sin_buf[i];
      const float r1 = x2 * cos_buf[i + half] + x1 * sin_buf[i + half];
      out[i] = QuantizeToActivationPrecision(act_type, r0);
      out[i + half] = QuantizeToActivationPrecision(act_type, r1);
    }
  }

  // Scores the pre-scanned complete block runs of one query row and writes the
  // sorted top-k block indices (padded with -1).
  void ScoreRow(const TfLiteTensor& q, const float* pool,
                const std::vector<Segment>& runs, int b, int s, int seq_len,
                int num_heads, int dim, int max_blocks, int32_t* out_row,
                IndexerScratch* scratch) const {
    std::vector<std::pair<float, int32_t>>& cand = scratch->candidates;
    cand.clear();
    for (const Segment& seg : runs) {
      for (int32_t j = seg.begin; j < seg.end; ++j) {
        cand.push_back({0.0f, j});
      }
    }
    if (!cand.empty()) {
      LoadQuery(q, b, s, seq_len, num_heads, dim, scratch);
      ScoreCandidates(pool, num_heads, dim, cand.data(), cand.size(), scratch);
    }
    SelectTopk(&cand, max_blocks, out_row);
  }

  void LoadQuery(const TfLiteTensor& q, int b, int s, int seq_len,
                 int num_heads, int dim, IndexerScratch* scratch) const {
    const int n = num_heads * dim;
    scratch->q.resize(static_cast<size_t>(n));
    const size_t offset = (static_cast<size_t>(b) * seq_len + s) * n;
    scratch->cvt.CopyTensorSlice(q, offset, n, scratch->q.data());
  }

  static const float* GetPoolRun(const float* src, int /*n*/,
                                 IndexerScratch* /*scratch*/) {
    return src;
  }

  static const float* GetPoolRun(const uint16_t* src, int n,
                                 IndexerScratch* scratch) {
    scratch->pool.resize(static_cast<size_t>(n));
    scratch->cvt.Convert(src, scratch->pool.data(), n);
    return scratch->pool.data();
  }

  template <typename PoolT>
  void ScoreCandidates(const PoolT* pool, int num_heads, int dim,
                       std::pair<float, int32_t>* cand, size_t count,
                       IndexerScratch* scratch) const {
    const float* q = scratch->q.data();
    size_t c = 0;
    while (c < count) {
      size_t run = 1;
      while (c + run < count &&
             cand[c + run].second ==
                 cand[c].second + static_cast<int32_t>(run)) {
        ++run;
      }
      const float* p_run =
          GetPoolRun(pool + static_cast<size_t>(cand[c].second) * dim,
                     static_cast<int>(run * dim), scratch);
      for (size_t k = 0; k < run; ++k) {
        const float* p = p_run + k * dim;
        float score = 0.0f;
        for (int h = 0; h < num_heads; ++h) {
          score += std::max(Dot(q + h * dim, p, dim), 0.0f);
        }
        // NaN scores would break the strict weak ordering used by top-k.
        const float scaled = score * scale_;
        cand[c + k].first = std::isnan(scaled)
                                ? -std::numeric_limits<float>::infinity()
                                : scaled;
      }
      c += run;
    }
  }

  void SelectTopk(std::vector<std::pair<float, int32_t>>* cand, int max_blocks,
                  int32_t* out_row) const {
    // Highest score first; ties prefer the lower block index.
    auto better = [](const std::pair<float, int32_t>& a,
                     const std::pair<float, int32_t>& b) {
      return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    const size_t k_blocks =
        std::min<size_t>(attr_.block_topk, static_cast<size_t>(max_blocks));
    const size_t keep = std::min(k_blocks, cand->size());
    if (keep < cand->size()) {
      std::nth_element(cand->begin(), cand->begin() + keep, cand->end(),
                       better);
    }
    std::sort(cand->begin(), cand->begin() + keep, better);
    for (size_t i = 0; i < keep; ++i) {
      out_row[i] = (*cand)[i].second;
    }
    std::fill(out_row + keep, out_row + attr_.block_topk, -1);
  }

  template <typename T>
  TfLiteStatus InvokeTyped(TfLiteContext* context) {
    const TfLiteTensor& q = context->tensors[inputs_[kQIdx]];
    const TfLiteTensor& k_new_tensor = context->tensors[inputs_[kKIdxNew]];
    const TfLiteTensor& ring_tensor = context->tensors[inputs_[kRingK]];
    const TfLiteTensor& pool_tensor = context->tensors[inputs_[kBlockKPool]];
    const TfLiteTensor& weight = context->tensors[inputs_[kKNormWeight]];
    const TfLiteTensor& cos = context->tensors[inputs_[kBlockCos]];
    const TfLiteTensor& sin = context->tensors[inputs_[kBlockSin]];
    const TfLiteTensor& start_pos = context->tensors[inputs_[kStartPos]];
    const TfLiteTensor& mask_tensor = context->tensors[inputs_[kAttentionMask]];
    TfLiteTensor& topk_tensor = context->tensors[outputs_[kTopk]];
    TfLiteTensor& new_ring_tensor = context->tensors[outputs_[kNewRingK]];
    TfLiteTensor& new_pool_tensor = context->tensors[outputs_[kNewBlockKPool]];

    const int batch = SizeOfDimension(&q, 0);
    const int seq_len = SizeOfDimension(&q, 1);
    const int num_heads = SizeOfDimension(&q, 2);
    const int dim = SizeOfDimension(&q, 3);
    const int ratio = attr_.compress_ratio;
    const int max_blocks = SizeOfDimension(&pool_tensor, 1);
    const int rotary_dim = SizeOfDimension(&cos, 2);
    const int kv_len = SizeOfDimension(&mask_tensor, 3);
    const TfLiteType act_type = ring_tensor.type;
    const int32_t pos0 = GetTensorData<int32_t>(&start_pos)[0];
    const MaskView mask(mask_tensor);

    const T* k_new = GetTensorData<T>(&k_new_tensor);
    const T* ring = GetTensorData<T>(&ring_tensor);
    const T* pool = GetTensorData<T>(&pool_tensor);
    T* new_ring = GetTensorData<T>(&new_ring_tensor);
    T* new_pool = GetTensorData<T>(&new_pool_tensor);
    const size_t ring_size = static_cast<size_t>(ratio) * dim;
    const size_t pool_size = static_cast<size_t>(max_blocks) * dim;

    auto floor_div = [](int64_t a, int64_t b) {
      return a >= 0 ? a / b : -((-a + b - 1) / b);
    };
    // The reference decomposition reads the diagonal of batch entry 0.
    auto token_visible = [&](int row, int64_t t) {
      return t >= 0 && t < kv_len && mask.At(0, row, static_cast<int>(t));
    };

    // 1. Compute the new ring buffer and the blocks completed by this step
    //    from the inputs only (outputs may alias the inputs).
    main_cvt_.Init();
    std::vector<float>& raw = raw_;
    std::vector<float>& ring_out = ring_out_;
    std::vector<int32_t>& written_blocks = written_blocks_;
    std::vector<float>& written_values = written_values_;
    raw.resize(ring_size);
    ring_out.resize(ring_size);
    weight_f32_.resize(dim);
    main_cvt_.CopyTensorSlice(weight, 0, dim, weight_f32_.data());
    cos_row_.resize(rotary_dim);
    sin_row_.resize(rotary_dim);
    written_blocks.clear();
    written_values.clear();
    for (int b = 0; b < batch; ++b) {
      const T* ring_b = ring + b * ring_size;
      const T* k_new_b = k_new + static_cast<size_t>(b) * seq_len * dim;
      float* ring_out_b = ring_out.data();
      if (seq_len == 1) {
        const bool tok_vis = token_visible(0, pos0);
        const int slot =
            static_cast<int>(pos0 - floor_div(pos0, ratio) * ratio);
        for (int r = 0; r < ratio; ++r) {
          const bool take_new = tok_vis && r == slot;
          for (int d = 0; d < dim; ++d) {
            ring_out_b[r * dim + d] =
                take_new ? ToFloat(k_new_b[d]) : ToFloat(ring_b[r * dim + d]);
          }
        }
        const int64_t block = floor_div(pos0, ratio);
        const bool block_end =
            tok_vis &&
            floor_div(static_cast<int64_t>(pos0) + 1, ratio) * ratio ==
                static_cast<int64_t>(pos0) + 1;
        if (block_end && block >= 0 && block < max_blocks) {
          written_blocks.push_back(static_cast<int32_t>(block));
          written_values.resize(written_blocks.size() * dim);
          PoolBlock(ring_out_b, weight_f32_.data(), cos, sin,
                    static_cast<int>(block), act_type, dim, cos_row_.data(),
                    sin_row_.data(), main_cvt_,
                    written_values.data() + (written_blocks.size() - 1) * dim);
        }
      } else {
        // Prefill: the valid length is derived from the causal diagonal.
        int valid_len = 0;
        std::vector<uint8_t>& tok_valid = tok_valid_;
        tok_valid.assign(seq_len, 0);
        for (int i = 0; i < seq_len; ++i) {
          tok_valid[i] = token_visible(i, static_cast<int64_t>(pos0) + i);
          if (tok_valid[i]) {
            valid_len = i + 1;
          }
        }
        const int64_t start_block = floor_div(pos0, ratio);
        const int64_t start_slot = pos0 - start_block * ratio;
        auto raw_slot = [&](int64_t t, int d) -> float {
          const int64_t i = t - pos0;
          if (i >= 0 && i < seq_len && tok_valid[i]) {
            return ToFloat(k_new_b[i * dim + d]);
          }
          if (floor_div(t, ratio) == start_block) {
            const int64_t r = t - start_block * ratio;
            if (r < start_slot) {
              return ToFloat(ring_b[r * dim + d]);
            }
          }
          return 0.0f;
        };
        const int64_t end_pos = static_cast<int64_t>(pos0) + valid_len;
        const int64_t num_complete = floor_div(end_pos, ratio);
        for (int64_t blk = std::max<int64_t>(start_block, 0);
             blk < std::min<int64_t>(num_complete, max_blocks); ++blk) {
          for (int r = 0; r < ratio; ++r) {
            for (int d = 0; d < dim; ++d) {
              raw[r * dim + d] = raw_slot(blk * ratio + r, d);
            }
          }
          written_blocks.push_back(static_cast<int32_t>(blk));
          written_values.resize(written_blocks.size() * dim);
          PoolBlock(raw.data(), weight_f32_.data(), cos, sin,
                    static_cast<int>(blk), act_type, dim, cos_row_.data(),
                    sin_row_.data(), main_cvt_,
                    written_values.data() + (written_blocks.size() - 1) * dim);
        }
        const int64_t tail_block = floor_div(end_pos, ratio);
        for (int r = 0; r < ratio; ++r) {
          for (int d = 0; d < dim; ++d) {
            ring_out_b[r * dim + d] = tail_block >= 0 && tail_block < max_blocks
                                          ? raw_slot(tail_block * ratio + r, d)
                                          : 0.0f;
          }
        }
      }
      // 2. Write the outputs for this batch entry.
      T* new_ring_b = new_ring + b * ring_size;
      for (size_t i = 0; i < ring_size; ++i) {
        new_ring_b[i] = FromFloat<T>(ring_out_b[i]);
      }
      T* new_pool_b = new_pool + b * pool_size;
      if (new_pool_b != pool + b * pool_size) {
        std::memcpy(new_pool_b, pool + b * pool_size, pool_size * sizeof(T));
      }
      for (size_t w = 0; w < written_blocks.size(); ++w) {
        T* dst = new_pool_b + static_cast<size_t>(written_blocks[w]) * dim;
        for (int d = 0; d < dim; ++d) {
          dst[d] = FromFloat<T>(written_values[w * dim + d]);
        }
      }
      written_blocks.clear();
      written_values.clear();
    }

    // 3. Score complete blocks against the updated pool and select top-k.
    const size_t num_threads = NumThreads(threadpool_);
    const size_t num_rows = static_cast<size_t>(batch) * seq_len;
    if (scratch_.size() < num_threads) {
      scratch_.resize(num_threads);
    }
    std::vector<IndexerScratch>& scratch = scratch_;
    for (size_t t = 0; t < num_threads; ++t) {
      scratch[t].cvt.Init();
    }
    int32_t* topk = GetTensorData<int32_t>(&topk_tensor);
    if (num_rows > 1) {
      // Scan each row's mask once into compact complete-block runs so we get
      // the exact `active_blocks` upper bound without scanning twice.
      row_runs_.resize(num_rows);
      ParallelForWithThread(
          threadpool_, num_rows, [&](size_t thread, size_t row) {
            IndexerScratch& s = scratch[thread];
            const int b = static_cast<int>(row / seq_len);
            const int sq = static_cast<int>(row % seq_len);
            const uint8_t* vis = mask.Row(b, sq, &s.vis, s.cvt);
            std::vector<Segment>& runs = row_runs_[row];
            runs.clear();
            ScanVisibilityBlocks(
                vis, max_blocks, ratio,
                [&runs](int begin_blk, int end_blk) {
                  AppendSegment(&runs, begin_blk, end_blk);
                },
                [](int /*blk*/) {});
          });
      int32_t active_blocks = 0;
      for (const std::vector<Segment>& runs : row_runs_) {
        if (!runs.empty()) {
          active_blocks = std::max(active_blocks, runs.back().end);
        }
      }
      if (active_blocks == 0) {
        std::fill(topk, topk + num_rows * attr_.block_topk, -1);
        return kTfLiteOk;
      }
      std::vector<float> pool_f32;
      size_t pool_batch_stride = pool_size;
      const float* pool_all = nullptr;
      if constexpr (std::is_same_v<T, float>) {
        pool_all = new_pool;
      } else {
        // Convert only `[0, active_blocks)` per batch entry into a transient
        // buffer so large filled caches are not retained across layers/decode.
        pool_batch_stride = static_cast<size_t>(active_blocks) * dim;
        pool_f32.resize(static_cast<size_t>(batch) * pool_batch_stride);
        for (int b = 0; b < batch; ++b) {
          main_cvt_.Convert(
              new_pool + static_cast<size_t>(b) * pool_size,
              pool_f32.data() + static_cast<size_t>(b) * pool_batch_stride,
              static_cast<int>(pool_batch_stride));
        }
        pool_all = pool_f32.data();
      }
      ParallelForWithThread(
          threadpool_, num_rows, [&](size_t thread, size_t row) {
            IndexerScratch& s = scratch[thread];
            const int b = static_cast<int>(row / seq_len);
            const int sq = static_cast<int>(row % seq_len);
            ScoreRow(q, pool_all + static_cast<size_t>(b) * pool_batch_stride,
                     row_runs_[row], b, sq, seq_len, num_heads, dim, max_blocks,
                     topk + row * attr_.block_topk, &s);
          });
      return kTfLiteOk;
    }

    // Single row (decode): score the complete blocks in parallel chunks.
    IndexerScratch& s0 = scratch[0];
    const uint8_t* vis = mask.Row(0, 0, &s0.vis, s0.cvt);
    std::vector<std::pair<float, int32_t>>& cand = candidates_;
    cand.clear();
    ScanVisibilityBlocks(
        vis, max_blocks, ratio,
        [&cand](int begin_blk, int end_blk) {
          for (int j = begin_blk; j < end_blk; ++j) {
            cand.push_back({0.0f, j});
          }
        },
        [](int /*blk*/) {});
    const size_t num_chunks = std::max<size_t>(
        1, std::min(2 * num_threads, cand.size() / kMinBlocksPerChunk));
    const size_t per_chunk = (cand.size() + num_chunks - 1) / num_chunks;
    ParallelForWithThread(
        threadpool_, num_chunks, [&](size_t thread, size_t c) {
          IndexerScratch& s = scratch[thread];
          const size_t begin = c * per_chunk;
          const size_t end = std::min(cand.size(), begin + per_chunk);
          if (begin >= end) {
            return;
          }
          LoadQuery(q, 0, 0, seq_len, num_heads, dim, &s);
          ScoreCandidates(new_pool, num_heads, dim, cand.data() + begin,
                          end - begin, &s);
        });
    SelectTopk(&cand, max_blocks, topk);
    return kTfLiteOk;
  }

  QsaAttributes attr_;
  float scale_ = 1.0f;
  int inputs_[kNumInputs];
  int outputs_[kNumOutputs];
  pthreadpool_t threadpool_;
  // Scratch buffers reused across Invoke() calls.
  Fp16Converter main_cvt_;
  std::vector<IndexerScratch> scratch_;
  std::vector<float> raw_;
  std::vector<float> ring_out_;
  std::vector<float> weight_f32_;
  std::vector<float> cos_row_;
  std::vector<float> sin_row_;
  std::vector<int32_t> written_blocks_;
  std::vector<float> written_values_;
  std::vector<uint8_t> tok_valid_;
  std::vector<std::vector<Segment>> row_runs_;
  std::vector<std::pair<float, int32_t>> candidates_;
};

// ---------------------------------------------------------------------------
// odml.cache_update (symmetric per-tensor INT8 KV cache)
// ---------------------------------------------------------------------------

// Extracts the scale of a symmetric per-tensor INT8 tensor (`scale > 0`,
// `zero_point == 0`). Returns false otherwise.
bool GetCacheInt8Scale(const TfLiteTensor& t, float* out_scale) {
  if (t.type != kTfLiteInt8 ||
      t.quantization.type != kTfLiteAffineQuantization ||
      t.quantization.params == nullptr) {
    return false;
  }
  const auto* qp =
      static_cast<const TfLiteAffineQuantization*>(t.quantization.params);
  if (qp->scale == nullptr || qp->scale->size != 1) {
    return false;
  }
  const float scale = qp->scale->data[0];
  if (!std::isfinite(scale) || scale <= 0.0f || !std::isfinite(1.0f / scale)) {
    return false;
  }
  if (qp->zero_point != nullptr && qp->zero_point->size > 0) {
    if (qp->zero_point->size != 1 || qp->zero_point->data[0] != 0) {
      return false;
    }
  }
  if (out_scale != nullptr) {
    *out_scale = scale;
  }
  return true;
}

struct CacheUpdateAttributes {
  bool is_ring_buffer = false;
  int k_cache_ts_idx = 2;
  int v_cache_ts_idx = 3;
  int k_update_ts_idx = 2;
  int v_update_ts_idx = 2;
  int token_index_offset_param_idx = 0;
  bool has_scale_k = false;
  float scale_k = 0.0f;
  bool has_scale_v = false;
  float scale_v = 0.0f;
};

bool ReadCacheUpdateAttributes(TfLiteContext* context,
                               const TfLiteStablehloCompositeParams* params,
                               int node_index, CacheUpdateAttributes* attr) {
  if (params->attributes == nullptr || params->attributes_size == 0) {
    return true;
  }
  if (!flexbuffers::VerifyBuffer(params->attributes, params->attributes_size)) {
    TF_LITE_KERNEL_LOG(context, "%s node #%d has malformed attributes",
                       params->name, node_index);
    return false;
  }
  const flexbuffers::Reference root =
      flexbuffers::GetRoot(params->attributes, params->attributes_size);
  if (!root.IsMap()) {
    TF_LITE_KERNEL_LOG(context, "%s node #%d attributes are not a map",
                       params->name, node_index);
    return false;
  }
  const flexbuffers::Map map = root.AsMap();
  auto read_ts_idx = [&](const char* key, int* value) {
    const flexbuffers::Reference ref = map[key];
    if (ref.IsNull()) {
      return true;
    }
    if (!ref.IsIntOrUint()) {
      return false;
    }
    const int64_t v = ref.AsInt64();
    if (v != 2 && v != 3) {
      return false;
    }
    *value = static_cast<int>(v);
    return true;
  };
  auto read_nonneg_int = [&](const char* key, int* value) {
    const flexbuffers::Reference ref = map[key];
    if (ref.IsNull()) {
      return true;
    }
    if (!ref.IsIntOrUint()) {
      return false;
    }
    const int64_t v = ref.AsInt64();
    if (v < 0 || v > 1024) {
      return false;
    }
    *value = static_cast<int>(v);
    return true;
  };
  auto read_optional_scale = [&](const char* key, bool* has_val, float* val) {
    const flexbuffers::Reference ref = map[key];
    if (ref.IsNull()) {
      return true;
    }
    if (!ref.IsNumeric()) {
      return false;
    }
    const float v = ref.AsFloat();
    if (!std::isfinite(v) || v <= 0.0f || !std::isfinite(1.0f / v)) {
      return false;
    }
    *has_val = true;
    *val = v;
    return true;
  };
  const flexbuffers::Reference ring_ref = map["is_ring_buffer"];
  if (!ring_ref.IsNull()) {
    if (ring_ref.IsBool()) {
      attr->is_ring_buffer = ring_ref.AsBool();
    } else if (ring_ref.IsIntOrUint()) {
      attr->is_ring_buffer = ring_ref.AsInt64() != 0;
    } else {
      return false;
    }
  }
  return read_ts_idx("k_cache_ts_idx", &attr->k_cache_ts_idx) &&
         read_ts_idx("v_cache_ts_idx", &attr->v_cache_ts_idx) &&
         read_ts_idx("k_update_ts_idx", &attr->k_update_ts_idx) &&
         read_ts_idx("v_update_ts_idx", &attr->v_update_ts_idx) &&
         read_nonneg_int("token_index_offset_param_idx",
                         &attr->token_index_offset_param_idx) &&
         read_optional_scale("scale_k", &attr->has_scale_k, &attr->scale_k) &&
         read_optional_scale("scale_v", &attr->has_scale_v, &attr->scale_v);
}

inline int8_t QuantizeSymmetricInt8(float value, float scale) {
  if (!std::isfinite(value)) {
    if (std::isnan(value)) {
      return 0;
    }
    return value > 0.0f ? int8_t{127} : int8_t{-128};
  }
  // Divide (rather than multiply by the reciprocal) to match the TFLite
  // `QUANTIZE` kernel and the composite's decomposition bit for bit.
  const float scaled = std::clamp(value / scale, -128.0f, 127.0f);
  return static_cast<int8_t>(std::roundf(scaled));
}

// Writes `update_tokens` quantized tokens into the cache.
//
// Ring-buffer mode writes token `t < update_length` into slot
// `(token_offset + t) % cache_size`. Linear mode writes every update token `t`
// into slot `token_offset + t` that is inside the cache, like the composite's
// `DYNAMIC_UPDATE_SLICE` decomposition (including padded tokens past the valid
// end position, which attention masks out). Unlike `DYNAMIC_UPDATE_SLICE`, the
// start is never clamped, so a chunk running past the end of the cache cannot
// shift onto (and overwrite) earlier valid slots, as in the GPU kernel.
template <typename SrcT>
void WriteQuantizedCacheSlice(const SrcT* src, int8_t* dst, int num_cache_heads,
                              int num_src_heads, int cache_size, int head_dim,
                              int update_tokens, int cache_ts_idx,
                              int update_ts_idx, bool is_ring_buffer,
                              int token_offset, int update_length,
                              float scale) {
  const int effective_tokens =
      is_ring_buffer ? std::min(update_tokens, std::max(0, update_length))
                     : update_tokens;
  const size_t cache_head_stride =
      static_cast<size_t>(cache_size) * static_cast<size_t>(head_dim);
  const size_t src_head_stride =
      static_cast<size_t>(update_tokens) * static_cast<size_t>(head_dim);
  for (int h = 0; h < num_cache_heads; ++h) {
    const int src_h = h % num_src_heads;
    const SrcT* src_head = src + static_cast<size_t>(src_h) * src_head_stride;
    int8_t* dst_head = dst + static_cast<size_t>(h) * cache_head_stride;
    for (int t = 0; t < effective_tokens; ++t) {
      int64_t dst_t = static_cast<int64_t>(token_offset) + t;
      if (is_ring_buffer) {
        dst_t %= cache_size;
        if (dst_t < 0) {
          dst_t += cache_size;
        }
      } else if (dst_t < 0 || dst_t >= cache_size) {
        continue;
      }
      if (cache_ts_idx == 2 && update_ts_idx == 2) {
        const SrcT* s = src_head + static_cast<size_t>(t) * head_dim;
        int8_t* d = dst_head + static_cast<size_t>(dst_t) * head_dim;
        for (int i = 0; i < head_dim; ++i) {
          d[i] = QuantizeSymmetricInt8(ToFloat(s[i]), scale);
        }
      } else if (cache_ts_idx == 3 && update_ts_idx == 2) {
        const SrcT* s = src_head + static_cast<size_t>(t) * head_dim;
        for (int i = 0; i < head_dim; ++i) {
          dst_head[static_cast<size_t>(i) * cache_size + dst_t] =
              QuantizeSymmetricInt8(ToFloat(s[i]), scale);
        }
      } else if (cache_ts_idx == 2 && update_ts_idx == 3) {
        int8_t* d = dst_head + static_cast<size_t>(dst_t) * head_dim;
        for (int i = 0; i < head_dim; ++i) {
          d[i] = QuantizeSymmetricInt8(
              ToFloat(src_head[static_cast<size_t>(i) * update_tokens + t]),
              scale);
        }
      } else {
        for (int i = 0; i < head_dim; ++i) {
          dst_head[static_cast<size_t>(i) * cache_size + dst_t] =
              QuantizeSymmetricInt8(
                  ToFloat(src_head[static_cast<size_t>(i) * update_tokens + t]),
                  scale);
        }
      }
    }
  }
}

class CacheUpdateKernel : public QsaDelegateKernel::Impl {
 public:
  static constexpr int kMinInputs = 5;
  static constexpr int kNumOutputs = 2;

  static bool ValidateShapesAndTypes(const TfLiteContext* context,
                                     const int* inputs, int num_inputs,
                                     const int* outputs, int num_outputs,
                                     const CacheUpdateAttributes& attr) {
    if (inputs == nullptr || outputs == nullptr || num_inputs < kMinInputs ||
        num_outputs != kNumOutputs) {
      return false;
    }
    for (int i = 0; i < kMinInputs; ++i) {
      if (!IsValidTensor(context, inputs[i])) {
        return false;
      }
    }
    for (int i = 0; i < kNumOutputs; ++i) {
      if (!IsOutputIdInRange(context, outputs[i])) {
        return false;
      }
    }
    const TfLiteTensor& src_k = context->tensors[inputs[0]];
    const TfLiteTensor& src_v = context->tensors[inputs[1]];
    const TfLiteTensor& params = context->tensors[inputs[2]];
    const TfLiteTensor& cache_k = context->tensors[inputs[3]];
    const TfLiteTensor& cache_v = context->tensors[inputs[4]];
    const TfLiteTensor& out_k = context->tensors[outputs[0]];
    const TfLiteTensor& out_v = context->tensors[outputs[1]];

    if (!IsFloatType(src_k.type) || !IsFloatType(src_v.type)) {
      return false;
    }
    if (params.type != kTfLiteInt32) {
      return false;
    }
    const int min_params = std::max(attr.is_ring_buffer ? 4 : 0,
                                    attr.token_index_offset_param_idx + 1);
    if (NumElements(&params) < min_params) {
      return false;
    }
    // Only delegate symmetric per-tensor INT8 KV caches; leave float
    // `odml.cache_update` to the existing decomposition path.
    float cache_k_scale = 0.0f;
    float cache_v_scale = 0.0f;
    float out_k_scale = 0.0f;
    float out_v_scale = 0.0f;
    if (!GetCacheInt8Scale(cache_k, &cache_k_scale) ||
        !GetCacheInt8Scale(cache_v, &cache_v_scale) ||
        !GetCacheInt8Scale(out_k, &out_k_scale) ||
        !GetCacheInt8Scale(out_v, &out_v_scale)) {
      return false;
    }
    if (cache_k_scale != out_k_scale || cache_v_scale != out_v_scale) {
      return false;
    }
    if ((attr.has_scale_k && attr.scale_k != cache_k_scale) ||
        (attr.has_scale_v && attr.scale_v != cache_v_scale)) {
      return false;
    }
    if (NumDimensions(&src_k) != 4 || NumDimensions(&src_v) != 4 ||
        NumDimensions(&cache_k) != 4 || NumDimensions(&cache_v) != 4) {
      return false;
    }
    const int k_cache_heads =
        SizeOfDimension(&cache_k, 0) * SizeOfDimension(&cache_k, 1);
    const int v_cache_heads =
        SizeOfDimension(&cache_v, 0) * SizeOfDimension(&cache_v, 1);
    const int k_src_heads =
        SizeOfDimension(&src_k, 0) * SizeOfDimension(&src_k, 1);
    const int v_src_heads =
        SizeOfDimension(&src_v, 0) * SizeOfDimension(&src_v, 1);
    if ((k_src_heads != 1 && k_src_heads != k_cache_heads) ||
        (v_src_heads != 1 && v_src_heads != v_cache_heads)) {
      return false;
    }
    const int k_cache_head_dim =
        SizeOfDimension(&cache_k, 5 - attr.k_cache_ts_idx);
    const int v_cache_head_dim =
        SizeOfDimension(&cache_v, 5 - attr.v_cache_ts_idx);
    const int k_src_head_dim =
        SizeOfDimension(&src_k, 5 - attr.k_update_ts_idx);
    const int v_src_head_dim =
        SizeOfDimension(&src_v, 5 - attr.v_update_ts_idx);
    if (k_src_head_dim != k_cache_head_dim ||
        v_src_head_dim != v_cache_head_dim) {
      return false;
    }
    return true;
  }

  static TfLiteStatus IsSupported(TfLiteContext* context,
                                  const TfLiteNode* node,
                                  const TfLiteStablehloCompositeParams* params,
                                  int node_index) {
    CacheUpdateAttributes attr;
    if (!ReadCacheUpdateAttributes(context, params, node_index, &attr)) {
      return kTfLiteError;
    }
    return ValidateShapesAndTypes(context, node->inputs->data,
                                  node->inputs->size, node->outputs->data,
                                  node->outputs->size, attr)
               ? kTfLiteOk
               : kTfLiteError;
  }

  static std::unique_ptr<Impl> Create(
      TfLiteContext* context, const TfLiteNode* node,
      const TfLiteStablehloCompositeParams* params, int node_index) {
    CacheUpdateAttributes attr;
    if (!ReadCacheUpdateAttributes(context, params, node_index, &attr) ||
        !ValidateShapesAndTypes(context, node->inputs->data, node->inputs->size,
                                node->outputs->data, node->outputs->size,
                                attr)) {
      return nullptr;
    }
    return std::unique_ptr<Impl>(new CacheUpdateKernel(node, attr));
  }

  TfLiteStatus Prepare(TfLiteContext* context) override {
    if (!ValidateShapesAndTypes(context, inputs_, kMinInputs, outputs_,
                                kNumOutputs, attr_)) {
      return kTfLiteError;
    }
    const TfLiteTensor& cache_k = context->tensors[inputs_[3]];
    const TfLiteTensor& cache_v = context->tensors[inputs_[4]];
    if (ResizeIfNeeded(context, outputs_[0],
                       TfLiteIntArrayCopy(cache_k.dims)) != kTfLiteOk) {
      return kTfLiteError;
    }
    return ResizeIfNeeded(context, outputs_[1],
                          TfLiteIntArrayCopy(cache_v.dims));
  }

  TfLiteStatus Invoke(TfLiteContext* context) override {
    const TfLiteTensor& src_k = context->tensors[inputs_[0]];
    const TfLiteTensor& src_v = context->tensors[inputs_[1]];
    const TfLiteTensor& params = context->tensors[inputs_[2]];
    const TfLiteTensor& cache_k = context->tensors[inputs_[3]];
    const TfLiteTensor& cache_v = context->tensors[inputs_[4]];
    TfLiteTensor& out_k = context->tensors[outputs_[0]];
    TfLiteTensor& out_v = context->tensors[outputs_[1]];

    if (src_k.data.raw_const == nullptr || src_v.data.raw_const == nullptr ||
        params.data.raw_const == nullptr || cache_k.data.raw_const == nullptr ||
        cache_v.data.raw_const == nullptr || out_k.data.raw == nullptr ||
        out_v.data.raw == nullptr) {
      return kTfLiteError;
    }
    if (out_k.bytes != cache_k.bytes || out_v.bytes != cache_v.bytes) {
      return kTfLiteError;
    }

    float k_scale = 1.0f;
    float v_scale = 1.0f;
    if (!GetCacheInt8Scale(out_k, &k_scale) ||
        !GetCacheInt8Scale(out_v, &v_scale)) {
      return kTfLiteError;
    }

    if (out_k.data.raw != cache_k.data.raw && cache_k.bytes > 0) {
      std::memcpy(out_k.data.raw, cache_k.data.raw, cache_k.bytes);
    }
    if (out_v.data.raw != cache_v.data.raw && cache_v.bytes > 0) {
      std::memcpy(out_v.data.raw, cache_v.data.raw, cache_v.bytes);
    }

    const int32_t* param_data = GetTensorData<int32_t>(&params);
    const int token_offset = param_data[attr_.token_index_offset_param_idx];
    const int update_length = attr_.is_ring_buffer ? param_data[3] : 0;

    auto dispatch = [&](const TfLiteTensor& src, const TfLiteTensor& cache,
                        TfLiteTensor& out, int cache_ts_idx, int update_ts_idx,
                        float scale) {
      const int cache_heads =
          SizeOfDimension(&cache, 0) * SizeOfDimension(&cache, 1);
      const int src_heads = SizeOfDimension(&src, 0) * SizeOfDimension(&src, 1);
      const int cache_size = SizeOfDimension(&cache, cache_ts_idx);
      const int head_dim = SizeOfDimension(&cache, 5 - cache_ts_idx);
      const int update_tokens = SizeOfDimension(&src, update_ts_idx);
      int8_t* dst = GetTensorData<int8_t>(&out);
      if (src.type == kTfLiteFloat32) {
        WriteQuantizedCacheSlice(
            GetTensorData<float>(&src), dst, cache_heads, src_heads, cache_size,
            head_dim, update_tokens, cache_ts_idx, update_ts_idx,
            attr_.is_ring_buffer, token_offset, update_length, scale);
      } else {
        WriteQuantizedCacheSlice(
            GetTensorData<uint16_t>(&src), dst, cache_heads, src_heads,
            cache_size, head_dim, update_tokens, cache_ts_idx, update_ts_idx,
            attr_.is_ring_buffer, token_offset, update_length, scale);
      }
    };

    dispatch(src_k, cache_k, out_k, attr_.k_cache_ts_idx, attr_.k_update_ts_idx,
             k_scale);
    dispatch(src_v, cache_v, out_v, attr_.v_cache_ts_idx, attr_.v_update_ts_idx,
             v_scale);
    return kTfLiteOk;
  }

 private:
  CacheUpdateKernel(const TfLiteNode* node, const CacheUpdateAttributes& attr)
      : attr_(attr) {
    for (int i = 0; i < kMinInputs; ++i) {
      inputs_[i] = node->inputs->data[i];
    }
    for (int i = 0; i < kNumOutputs; ++i) {
      outputs_[i] = node->outputs->data[i];
    }
  }

  CacheUpdateAttributes attr_;
  int inputs_[kMinInputs];
  int outputs_[kNumOutputs];
};

}  // namespace

QsaDelegateKernel::QsaDelegateKernel(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

QsaDelegateKernel::~QsaDelegateKernel() = default;

bool QsaDelegateKernel::IsQsaNode(const TfLiteRegistration* registration,
                                  const TfLiteNode* node) {
  const TfLiteStablehloCompositeParams* params =
      GetCompositeParams(registration, node);
  return params != nullptr &&
         (std::strcmp(params->name, kSparseSdpaName) == 0 ||
          std::strcmp(params->name, kIndexerUpdateName) == 0 ||
          std::strcmp(params->name, kCacheUpdateName) == 0);
}

TfLiteStatus QsaDelegateKernel::IsSupported(
    TfLiteContext* context, const TfLiteNode* node,
    const TfLiteRegistration* registration, int node_index) {
  if (context == nullptr || node == nullptr || registration == nullptr) {
    return kTfLiteError;
  }
  const TfLiteStablehloCompositeParams* params =
      GetCompositeParams(registration, node);
  if (params == nullptr || node->inputs == nullptr ||
      node->outputs == nullptr) {
    return kTfLiteError;
  }
  if (std::strcmp(params->name, kSparseSdpaName) == 0) {
    return SparseSdpaKernel::IsSupported(context, node, params, node_index);
  }
  if (std::strcmp(params->name, kIndexerUpdateName) == 0) {
    return IndexerUpdateKernel::IsSupported(context, node, params, node_index);
  }
  if (std::strcmp(params->name, kCacheUpdateName) == 0) {
    return CacheUpdateKernel::IsSupported(context, node, params, node_index);
  }
  return kTfLiteError;
}

std::unique_ptr<QsaDelegateKernel> QsaDelegateKernel::Create(
    TfLiteContext* context, const TfLiteDelegateParams* params,
    pthreadpool_t threadpool) {
  if (context == nullptr || params == nullptr ||
      params->nodes_to_replace == nullptr ||
      params->nodes_to_replace->size != 1) {
    return nullptr;
  }
  if (xnn_initialize(/*allocator=*/nullptr) != xnn_status_success) {
    return nullptr;
  }
  const int node_index = params->nodes_to_replace->data[0];
  TfLiteNode* node = nullptr;
  TfLiteRegistration* registration = nullptr;
  if (context->GetNodeAndRegistration(context, node_index, &node,
                                      &registration) != kTfLiteOk ||
      node == nullptr || registration == nullptr) {
    return nullptr;
  }
  const TfLiteStablehloCompositeParams* composite_params =
      GetCompositeParams(registration, node);
  if (composite_params == nullptr || node->inputs == nullptr ||
      node->outputs == nullptr) {
    return nullptr;
  }
  std::unique_ptr<Impl> impl;
  if (std::strcmp(composite_params->name, kSparseSdpaName) == 0) {
    impl = SparseSdpaKernel::Create(context, node, composite_params, node_index,
                                    threadpool);
  } else if (std::strcmp(composite_params->name, kIndexerUpdateName) == 0) {
    impl = IndexerUpdateKernel::Create(context, node, composite_params,
                                       node_index, threadpool);
  } else if (std::strcmp(composite_params->name, kCacheUpdateName) == 0) {
    impl =
        CacheUpdateKernel::Create(context, node, composite_params, node_index);
  }
  if (impl == nullptr) {
    return nullptr;
  }
  return std::unique_ptr<QsaDelegateKernel>(
      new QsaDelegateKernel(std::move(impl)));
}

TfLiteStatus QsaDelegateKernel::Prepare(TfLiteContext* context) {
  return impl_->Prepare(context);
}

TfLiteStatus QsaDelegateKernel::Invoke(TfLiteContext* context) {
  return impl_->Invoke(context);
}

}  // namespace xnnpack
}  // namespace tflite
