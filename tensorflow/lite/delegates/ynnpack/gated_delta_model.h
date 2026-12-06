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

#ifndef TENSORFLOW_LITE_DELEGATES_YNNPACK_GATED_DELTA_MODEL_H_
#define TENSORFLOW_LITE_DELEGATES_YNNPACK_GATED_DELTA_MODEL_H_

// TEST/BENCHMARK-ONLY: TFLite model builders, reference data generators, and
// helpers for Gated DeltaNet ops, used only by `gated_delta_test` and
// `gated_delta_bench`. This library is `testonly = True` and is not used by or
// linked into `ynnpack_delegate`.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "tensorflow/lite/c/c_api_types.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/test_util.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace tflite {
namespace ynnpack {

// Custom-op `prepare` that resizes `(core_out, new_state)` to `(v, state)`.
TfLiteStatus GatedDeltaUpdatePrepare(TfLiteContext* context, TfLiteNode* node);

// Custom-op registration whose `invoke` always returns `kTfLiteError`, ensuring
// unit tests fail loudly if the node is not delegated to YNNPACK.
TfLiteRegistration* Register_FailingGatedDeltaUpdate();

// Problem dimensions shared by `gated_delta_update` and
// `odml.gated_delta_block`.
struct GatedDeltaShape {
  int b = 1;
  int h_k = 1;
  int h_v = 1;
  int t = 1;
  int d_k = 1;
  int d_v = 1;

  int key_dim() const { return h_k * d_k; }
  int value_dim() const { return h_v * d_v; }
  int conv_dim() const { return 2 * key_dim() + value_dim(); }
  int zba_dim() const { return value_dim() + 2 * h_v; }
  size_t state_size() const { return static_cast<size_t>(b) * h_v * d_k * d_v; }
};

// Common delegate/graph options shared by Update and Block test models.
struct GatedDeltaModelOptions {
  bool use_delegate = true;
  bool static_shape = false;
  bool dynamic_batch = false;
  bool dynamic_seq = false;
  bool add_trailing_identity_op = false;
  bool expose_output = true;
  bool expose_new_state = true;
  int num_threads = 1;
  TensorType io_type = TensorType_FLOAT32;
  std::optional<std::vector<uint8_t>> raw_attributes_override = std::nullopt;
};

// Options for constructing `GatedDeltaUpdateModel`.
struct GatedDeltaUpdateModelOptions : GatedDeltaModelOptions {
  bool with_valid_len = false;
  bool scalar_valid_len = false;
  std::string state_dtype = "float32";
  bool gate_rank4 = false;
  TfLiteRegistration* (*register_op)() = Register_FailingGatedDeltaUpdate;
};

// Options for constructing `GatedDeltaBlockModel`.
struct GatedDeltaBlockModelOptions : GatedDeltaModelOptions {
  double eps = 1e-6;
  double norm_eps = 1e-6;
  bool double_eps = false;
  std::optional<std::string> output_gate_type = "silu";
  std::string output_gate_key = "output_gate_type";
  std::optional<std::string> state_dtype = "float32";
  std::optional<std::string> mode = std::nullopt;
  std::vector<int> a_log_shape = {};
  bool const_weights = true;
  bool with_valid_mask = false;
  bool bool_valid_mask = false;
  bool valid_mask_1d = false;
  std::vector<float> const_valid_mask = {};
};

// Runtime input tensors for `gated_delta_update`.
struct GatedDeltaUpdateInputs {
  std::vector<float> q;
  std::vector<float> k;
  std::vector<float> v;
  std::vector<float> beta;
  std::vector<float> g;
  std::vector<float> state;
};

// Constant + runtime input tensors for `odml.gated_delta_block`.
struct GatedDeltaBlockInputs {
  std::vector<float> conv_out;
  std::vector<float> zba;
  std::vector<float> a_log;
  std::vector<float> dt_bias;
  std::vector<float> norm_weight;
  std::vector<float> state;
};

// Deterministic test/benchmark data generators.
std::vector<float> RandomNormal(size_t n, uint32_t seed, float stddev = 1.0f);
std::vector<float> RandomUniform(size_t n, uint32_t seed, float lo, float hi);
void L2NormalizeLastDim(float* data, int outer, int D, float scale = 1.0f);
void L2NormalizeLastDim(std::vector<float>& x, int outer, int D,
                        float scale = 1.0f);
std::vector<float> RoundToTensorType(const std::vector<float>& values,
                                     TensorType type);

GatedDeltaUpdateInputs MakeRandomUpdateInputs(const GatedDeltaShape& shape,
                                              uint32_t seed);
GatedDeltaBlockInputs MakeRandomBlockInputs(const GatedDeltaShape& shape,
                                            uint32_t seed);

// Shared TFLite model wrapper helpers for gated-delta test/benchmark models.
class GatedDeltaModelBase : public MultiOpModel {
 public:
  bool IsDelegated() const;
  size_t NumExecutionPlanNodes() const;
  TfLiteStatus AllocateTensors();
  TfLiteStatus SetCustomAllocationForTensor(
      int id, const TfLiteCustomAllocation& allocation);
  const void* TensorRawData(int id) const;

  void PopulateFloatTensor(int id, const std::vector<float>& data);
  std::vector<float> ExtractFloatVector(int id) const;

  int state() const { return state_id_; }
  int out() const { return out_id_; }
  int new_state() const { return new_state_id_; }

 protected:
  TfLiteStatus ResizeAndAllocate(
      std::initializer_list<std::pair<int, std::vector<int>>> specs);
  void FinalizeOutputsAndBuild(
      const TensorData& out_td, const TensorData& state_out_td,
      const std::vector<std::vector<int>>& input_shapes,
      const GatedDeltaModelOptions& options,
      const std::function<void(int op_out_id)>& add_op);

  int state_id_ = -1;
  int out_id_ = -1;
  int new_state_id_ = -1;
};

// TFLite model wrapper around `CUSTOM: gated_delta_update` (6- or 7-input).
class GatedDeltaUpdateModel : public GatedDeltaModelBase {
 public:
  explicit GatedDeltaUpdateModel(
      const GatedDeltaShape& shape,
      const GatedDeltaUpdateModelOptions& options = {});

  // Resizes all runtime inputs to `shape` and reallocates tensors.
  TfLiteStatus Resize(const GatedDeltaShape& shape);
  void PopulateInputs(const GatedDeltaUpdateInputs& inputs,
                      const std::vector<int32_t>* valid_len = nullptr);

 private:
  int q_id_ = -1;
  int k_id_ = -1;
  int v_id_ = -1;
  int beta_id_ = -1;
  int g_id_ = -1;
  int valid_len_id_ = -1;
  bool gate_rank4_ = false;
  bool scalar_valid_len_ = false;
};

// TFLite model wrapper around `STABLEHLO_COMPOSITE: odml.gated_delta_block`.
class GatedDeltaBlockModel : public GatedDeltaModelBase {
 public:
  explicit GatedDeltaBlockModel(
      const GatedDeltaShape& shape, const GatedDeltaBlockInputs& weights = {},
      const GatedDeltaBlockModelOptions& options = {});

  // Resizes all runtime inputs to `shape` and reallocates tensors.
  TfLiteStatus Resize(const GatedDeltaShape& shape);
  void PopulateRawBytes(int id, const std::vector<uint8_t>& bytes);
  void PopulateInputs(const GatedDeltaBlockInputs& inputs,
                      const std::vector<float>* valid_mask = nullptr);

  int valid_mask() const { return valid_mask_id_; }

 private:
  int conv_out_id_ = -1;
  int zba_id_ = -1;
  int a_log_id_ = -1;
  int dt_bias_id_ = -1;
  int norm_weight_id_ = -1;
  int valid_mask_id_ = -1;
  bool valid_mask_1d_ = false;
};

}  // namespace ynnpack
}  // namespace tflite

#endif  // TENSORFLOW_LITE_DELEGATES_YNNPACK_GATED_DELTA_MODEL_H_
