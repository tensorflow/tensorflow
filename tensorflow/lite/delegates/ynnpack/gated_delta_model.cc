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

#include "tensorflow/lite/delegates/ynnpack/gated_delta_model.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "Eigen/Core"  // from @eigen_archive
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "tensorflow/lite/c/c_api_types.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/delegates/ynnpack/ynnpack_delegate.h"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/kernels/test_util.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/types/half.h"

namespace tflite {
namespace ynnpack {
namespace {

TfLiteStatus FailingGduEval(TfLiteContext* context, TfLiteNode* node) {
  return kTfLiteError;
}

template <typename DstT, typename SrcT>
std::vector<DstT> CastVector(const std::vector<SrcT>& src) {
  std::vector<DstT> dst(src.size());
  for (size_t i = 0; i < src.size(); ++i) dst[i] = static_cast<DstT>(src[i]);
  return dst;
}

std::vector<uint8_t> FloatMaskToBoolBytes(const std::vector<float>& mask) {
  std::vector<uint8_t> bytes(mask.size());
  for (size_t i = 0; i < mask.size(); ++i) bytes[i] = mask[i] != 0.0f ? 1 : 0;
  return bytes;
}

int AddConstFloatInput(SingleOpModel& model, TensorType type,
                       const std::vector<int>& shape,
                       const std::vector<float>& data) {
  if (type == TensorType_FLOAT16) {
    return model.AddConstInput(TensorData{TensorType_FLOAT16, shape},
                               CastVector<half>(data));
  }
  if (type == TensorType_BFLOAT16) {
    return model.AddConstInput(TensorData{TensorType_BFLOAT16, shape},
                               CastVector<Eigen::bfloat16>(data));
  }
  return model.AddConstInput(TensorData{TensorType_FLOAT32, shape}, data);
}

TensorData MakeTensorData(TensorType type, std::vector<int> shape,
                          bool dynamic_batch = false,
                          int dynamic_seq_axis = -1) {
  TensorData td(type, shape);
  const bool has_dyn_batch = dynamic_batch && !shape.empty();
  const bool has_dyn_seq = dynamic_seq_axis >= 0 &&
                           dynamic_seq_axis < static_cast<int>(shape.size());
  if (has_dyn_batch || has_dyn_seq) {
    td.shape_signature = shape;
    if (has_dyn_batch) td.shape_signature[0] = -1;
    if (has_dyn_seq) td.shape_signature[dynamic_seq_axis] = -1;
  }
  return td;
}

}  // namespace

TfLiteStatus GatedDeltaUpdatePrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE(context, node->inputs->size == 6 || node->inputs->size == 7);
  TF_LITE_ENSURE_EQ(context, node->outputs->size, 2);
  const TfLiteTensor* v = &context->tensors[node->inputs->data[2]];
  const TfLiteTensor* state = &context->tensors[node->inputs->data[5]];
  TfLiteTensor* core_out = &context->tensors[node->outputs->data[0]];
  TfLiteTensor* new_state = &context->tensors[node->outputs->data[1]];
  TF_LITE_ENSURE_STATUS(
      context->ResizeTensor(context, core_out, TfLiteIntArrayCopy(v->dims)));
  return context->ResizeTensor(context, new_state,
                               TfLiteIntArrayCopy(state->dims));
}

TfLiteRegistration* Register_FailingGatedDeltaUpdate() {
  static TfLiteRegistration reg = {
      /*.init=*/nullptr,
      /*.free=*/nullptr,
      /*.prepare=*/GatedDeltaUpdatePrepare,
      /*.invoke=*/FailingGduEval,
      /*.profiling_string=*/nullptr,
      /*.builtin_code=*/tflite::BuiltinOperator_CUSTOM,
      /*.custom_name=*/"gated_delta_update",
      /*.version=*/1,
  };
  return &reg;
}

std::vector<float> RandomNormal(size_t n, uint32_t seed, float stddev) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, stddev);
  std::vector<float> v(n);
  for (float& x : v) x = dist(rng);
  return v;
}

std::vector<float> RandomUniform(size_t n, uint32_t seed, float lo, float hi) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (float& x : v) x = dist(rng);
  return v;
}

void L2NormalizeLastDim(float* data, int outer, int D, float scale) {
  for (int i = 0; i < outer; ++i) {
    double sum_sq = 0.0;
    float* row = data + static_cast<size_t>(i) * D;
    for (int d = 0; d < D; ++d) {
      const double v = row[d];
      sum_sq += v * v;
    }
    const double inv = scale / std::sqrt(sum_sq + 1e-6);
    for (int d = 0; d < D; ++d) row[d] = static_cast<float>(row[d] * inv);
  }
}

void L2NormalizeLastDim(std::vector<float>& x, int outer, int D, float scale) {
  L2NormalizeLastDim(x.data(), outer, D, scale);
}

std::vector<float> RoundToTensorType(const std::vector<float>& values,
                                     TensorType type) {
  if (type == TensorType_FLOAT16) {
    return CastVector<float>(CastVector<half>(values));
  }
  if (type == TensorType_BFLOAT16) {
    return CastVector<float>(CastVector<Eigen::bfloat16>(values));
  }
  return values;
}

GatedDeltaUpdateInputs MakeRandomUpdateInputs(const GatedDeltaShape& shape,
                                              uint32_t seed) {
  GatedDeltaUpdateInputs inputs;
  const size_t qk_size =
      static_cast<size_t>(shape.b) * shape.h_k * shape.t * shape.d_k;
  const size_t v_size =
      static_cast<size_t>(shape.b) * shape.h_v * shape.t * shape.d_v;
  const size_t gate_size = static_cast<size_t>(shape.b) * shape.h_v * shape.t;

  inputs.q = RandomNormal(qk_size, seed + 1);
  inputs.k = RandomNormal(qk_size, seed + 2);
  L2NormalizeLastDim(inputs.q, shape.b * shape.h_k * shape.t, shape.d_k,
                     1.0f / std::sqrt(static_cast<float>(shape.d_k)));
  L2NormalizeLastDim(inputs.k, shape.b * shape.h_k * shape.t, shape.d_k, 1.0f);
  inputs.v = RandomNormal(v_size, seed + 3, 0.5f);
  inputs.beta = RandomUniform(gate_size, seed + 4, 0.05f, 0.95f);
  inputs.g = RandomUniform(gate_size, seed + 5, -0.5f, -0.01f);
  inputs.state = RandomNormal(shape.state_size(), seed + 6, 0.2f);
  return inputs;
}

GatedDeltaBlockInputs MakeRandomBlockInputs(const GatedDeltaShape& shape,
                                            uint32_t seed) {
  GatedDeltaBlockInputs inputs;
  inputs.conv_out =
      RandomNormal(static_cast<size_t>(shape.b) * shape.t * shape.conv_dim(),
                   seed + 1, 0.7f);
  inputs.zba = RandomNormal(
      static_cast<size_t>(shape.b) * shape.t * shape.zba_dim(), seed + 2, 0.7f);
  inputs.a_log = RandomUniform(shape.h_v, seed + 3, -2.0f, 0.5f);
  inputs.dt_bias = RandomUniform(shape.h_v, seed + 4, -1.0f, 1.0f);
  inputs.norm_weight = RandomUniform(shape.d_v, seed + 5, 0.5f, 1.5f);
  inputs.state = RandomNormal(shape.state_size(), seed + 6, 0.2f);
  return inputs;
}

bool GatedDeltaModelBase::IsDelegated() const {
  const auto& plan = interpreter_->execution_plan();
  if (plan.empty()) return false;
  for (int node_idx : plan) {
    const auto* nr = interpreter_->node_and_registration(node_idx);
    if (nr == nullptr || nr->second.custom_name == nullptr ||
        std::strcmp(nr->second.custom_name, "YNNPackDelegate") != 0) {
      return false;
    }
  }
  return true;
}

size_t GatedDeltaModelBase::NumExecutionPlanNodes() const {
  return interpreter_->execution_plan().size();
}

TfLiteStatus GatedDeltaModelBase::AllocateTensors() {
  return interpreter_->AllocateTensors();
}

TfLiteStatus GatedDeltaModelBase::SetCustomAllocationForTensor(
    int id, const TfLiteCustomAllocation& allocation) {
  return interpreter_->SetCustomAllocationForTensor(id, allocation);
}

const void* GatedDeltaModelBase::TensorRawData(int id) const {
  const TfLiteTensor* tensor = interpreter_->tensor(id);
  return tensor != nullptr ? tensor->data.raw : nullptr;
}

void GatedDeltaModelBase::PopulateFloatTensor(int id,
                                              const std::vector<float>& data) {
  const TfLiteTensor* tensor = interpreter_->tensor(id);
  if (tensor != nullptr && tensor->type == kTfLiteFloat16) {
    PopulateTensor<half>(id, CastVector<half>(data));
  } else if (tensor != nullptr && tensor->type == kTfLiteBFloat16) {
    PopulateTensor<Eigen::bfloat16>(id, CastVector<Eigen::bfloat16>(data));
  } else {
    PopulateTensor<float>(id, data);
  }
}

std::vector<float> GatedDeltaModelBase::ExtractFloatVector(int id) const {
  const TfLiteTensor* tensor = interpreter_->tensor(id);
  if (tensor != nullptr && tensor->type == kTfLiteFloat16) {
    return CastVector<float>(ExtractVector<half>(id));
  }
  if (tensor != nullptr && tensor->type == kTfLiteBFloat16) {
    return CastVector<float>(ExtractVector<Eigen::bfloat16>(id));
  }
  return ExtractVector<float>(id);
}

TfLiteStatus GatedDeltaModelBase::ResizeAndAllocate(
    std::initializer_list<std::pair<int, std::vector<int>>> specs) {
  for (const auto& [id, dims] : specs) {
    if (id < 0) continue;
    TF_LITE_ENSURE_STATUS(interpreter_->ResizeInputTensor(id, dims));
  }
  return interpreter_->AllocateTensors();
}

void GatedDeltaModelBase::FinalizeOutputsAndBuild(
    const TensorData& out_td, const TensorData& state_out_td,
    const std::vector<std::vector<int>>& input_shapes,
    const GatedDeltaModelOptions& options,
    const std::function<void(int op_out_id)>& add_op) {
  out_id_ =
      options.expose_output ? AddOutput(out_td) : AddInnerTensor<float>(out_td);
  new_state_id_ = options.expose_new_state
                      ? AddOutput(state_out_td)
                      : AddInnerTensor<float>(state_out_td);

  int op_out_id = out_id_;
  int zero_id = -1;
  if (options.add_trailing_identity_op) {
    op_out_id = AddInnerTensor<float>(out_td);
    zero_id = AddConstFloatInput(*this, out_td.type, {1}, {0.0f});
  }
  add_op(op_out_id);
  if (options.add_trailing_identity_op) {
    AddBuiltinOp(BuiltinOperator_ADD, BuiltinOptions_AddOptions,
                 CreateAddOptions(builder_).Union(), {op_out_id, zero_id},
                 {out_id_});
  }

  BuildInterpreter(input_shapes, /*num_threads=*/-1,
                   /*allow_fp32_relax_to_fp16=*/false,
                   /*apply_delegate=*/false,
                   /*allocate_and_delegate=*/false);

  if (options.use_delegate) {
    TfLiteYNNPackDelegateOptions opts = TfLiteYNNPackDelegateOptionsDefault();
    opts.num_threads = options.num_threads;
    opts.static_shape = options.static_shape;
    SetDelegate(TfLiteYNNPackDelegateCreateUnique(&opts));
    if (ApplyDelegate() != kTfLiteOk) {
      fprintf(stderr, "Failed to apply delegate\n");
    }
  }
  if (interpreter_->AllocateTensors() != kTfLiteOk) {
    fprintf(stderr, "Failed to allocate tensors\n");
  }
}

GatedDeltaUpdateModel::GatedDeltaUpdateModel(
    const GatedDeltaShape& shape, const GatedDeltaUpdateModelOptions& options)
    : gate_rank4_(options.gate_rank4),
      scalar_valid_len_(options.scalar_valid_len) {
  const std::vector<int> qk_shape = {shape.b, shape.h_k, shape.t, shape.d_k};
  const std::vector<int> v_shape = {shape.b, shape.h_v, shape.t, shape.d_v};
  const std::vector<int> gate_shape =
      options.gate_rank4 ? std::vector<int>{shape.b, shape.h_v, shape.t, 1}
                         : std::vector<int>{shape.b, shape.h_v, shape.t};
  const std::vector<int> state_shape = {shape.b, shape.h_v, shape.d_k,
                                        shape.d_v};
  const int dyn_seq = options.dynamic_seq ? 2 : -1;

  std::vector<int> op_inputs;
  std::vector<std::vector<int>> input_shapes;
  auto add_input = [&](TensorType type, const std::vector<int>& dims,
                       bool dyn_batch, int dyn_s) {
    const int id = AddInput(MakeTensorData(type, dims, dyn_batch, dyn_s));
    op_inputs.push_back(id);
    input_shapes.push_back(dims);
    return id;
  };

  q_id_ = add_input(options.io_type, qk_shape, options.dynamic_batch, dyn_seq);
  k_id_ = add_input(options.io_type, qk_shape, options.dynamic_batch, dyn_seq);
  v_id_ = add_input(options.io_type, v_shape, options.dynamic_batch, dyn_seq);
  beta_id_ =
      add_input(options.io_type, gate_shape, options.dynamic_batch, dyn_seq);
  g_id_ =
      add_input(options.io_type, gate_shape, options.dynamic_batch, dyn_seq);
  state_id_ = add_input(TensorType_FLOAT32, state_shape, options.dynamic_batch,
                        /*dyn_s=*/-1);
  if (options.with_valid_len) {
    const std::vector<int> valid_len_shape = options.scalar_valid_len
                                                 ? std::vector<int>{}
                                                 : std::vector<int>{shape.b};
    valid_len_id_ =
        add_input(TensorType_INT32, valid_len_shape,
                  options.dynamic_batch && !options.scalar_valid_len,
                  /*dyn_s=*/-1);
  }

  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    if (!options.state_dtype.empty()) {
      fbb.String("state_dtype", options.state_dtype);
    }
  });
  fbb.Finish();
  const std::vector<uint8_t>& custom_options =
      options.raw_attributes_override.has_value()
          ? *options.raw_attributes_override
          : fbb.GetBuffer();

  FinalizeOutputsAndBuild(
      MakeTensorData(options.io_type, v_shape, options.dynamic_batch, dyn_seq),
      MakeTensorData(TensorType_FLOAT32, state_shape, options.dynamic_batch),
      input_shapes, options, [&](int op_out_id) {
        AddCustomOp("gated_delta_update", custom_options, options.register_op,
                    op_inputs, {op_out_id, new_state_id_});
      });
}

TfLiteStatus GatedDeltaUpdateModel::Resize(const GatedDeltaShape& shape) {
  const std::vector<int> qk = {shape.b, shape.h_k, shape.t, shape.d_k};
  const std::vector<int> v = {shape.b, shape.h_v, shape.t, shape.d_v};
  const std::vector<int> gate =
      gate_rank4_ ? std::vector<int>{shape.b, shape.h_v, shape.t, 1}
                  : std::vector<int>{shape.b, shape.h_v, shape.t};
  return ResizeAndAllocate(
      {{q_id_, qk},
       {k_id_, qk},
       {v_id_, v},
       {beta_id_, gate},
       {g_id_, gate},
       {state_id_, {shape.b, shape.h_v, shape.d_k, shape.d_v}},
       {scalar_valid_len_ ? -1 : valid_len_id_, {shape.b}}});
}

void GatedDeltaUpdateModel::PopulateInputs(
    const GatedDeltaUpdateInputs& inputs,
    const std::vector<int32_t>* valid_len) {
  PopulateFloatTensor(q_id_, inputs.q);
  PopulateFloatTensor(k_id_, inputs.k);
  PopulateFloatTensor(v_id_, inputs.v);
  PopulateFloatTensor(beta_id_, inputs.beta);
  PopulateFloatTensor(g_id_, inputs.g);
  PopulateFloatTensor(state_id_, inputs.state);
  if (valid_len != nullptr && valid_len_id_ >= 0) {
    PopulateTensor(valid_len_id_, *valid_len);
  }
}

GatedDeltaBlockModel::GatedDeltaBlockModel(
    const GatedDeltaShape& shape, const GatedDeltaBlockInputs& weights,
    const GatedDeltaBlockModelOptions& options)
    : valid_mask_1d_(options.valid_mask_1d) {
  const std::vector<int> conv_shape = {shape.b, shape.t, shape.conv_dim()};
  const std::vector<int> zba_shape = {shape.b, shape.t, shape.zba_dim()};
  const std::vector<int> state_shape = {shape.b, shape.h_v, shape.d_k,
                                        shape.d_v};
  const std::vector<int> out_shape = {shape.b, shape.t, shape.value_dim()};
  const std::vector<int> a_log_shape = options.a_log_shape.empty()
                                           ? std::vector<int>{shape.h_v}
                                           : options.a_log_shape;
  const int dyn_seq = options.dynamic_seq ? 1 : -1;

  std::vector<int32_t> block_inputs;
  std::vector<std::vector<int>> input_shapes;
  auto add_input = [&](TensorType type, const std::vector<int>& dims,
                       bool dyn_batch, int dyn_s) {
    const int id = AddInput(MakeTensorData(type, dims, dyn_batch, dyn_s));
    block_inputs.push_back(id);
    input_shapes.push_back(dims);
    return id;
  };
  auto add_weight = [&](const std::vector<int>& dims,
                        const std::vector<float>& data) {
    if (options.const_weights) {
      block_inputs.push_back(
          AddConstFloatInput(*this, options.io_type, dims, data));
      input_shapes.push_back({});
      return -1;
    }
    return add_input(options.io_type, dims, /*dyn_batch=*/false, /*dyn_s=*/-1);
  };

  conv_out_id_ =
      add_input(options.io_type, conv_shape, options.dynamic_batch, dyn_seq);
  zba_id_ =
      add_input(options.io_type, zba_shape, options.dynamic_batch, dyn_seq);
  a_log_id_ = add_weight(a_log_shape, weights.a_log);
  dt_bias_id_ = add_weight({shape.h_v}, weights.dt_bias);
  norm_weight_id_ = add_weight({shape.d_v}, weights.norm_weight);
  state_id_ = add_input(TensorType_FLOAT32, state_shape, options.dynamic_batch,
                        /*dyn_s=*/-1);

  if (options.with_valid_mask || !options.const_valid_mask.empty()) {
    const std::vector<int> mask_shape =
        options.valid_mask_1d ? std::vector<int>{shape.t}
                              : std::vector<int>{shape.b, shape.t};
    if (!options.const_valid_mask.empty()) {
      int const_mask_id = -1;
      if (options.bool_valid_mask) {
        const std::vector<uint8_t> bool_bytes =
            FloatMaskToBoolBytes(options.const_valid_mask);
        const_mask_id = AddConstInput(TensorData{TensorType_BOOL, mask_shape},
                                      bool_bytes.data(), bool_bytes.size());
      } else {
        const_mask_id = AddConstFloatInput(*this, options.io_type, mask_shape,
                                           options.const_valid_mask);
      }
      block_inputs.push_back(const_mask_id);
      input_shapes.push_back({});
    } else {
      const int mask_dyn_seq =
          options.dynamic_seq ? (options.valid_mask_1d ? 0 : 1) : -1;
      valid_mask_id_ =
          add_input(options.bool_valid_mask ? TensorType_BOOL : options.io_type,
                    mask_shape, options.dynamic_batch && !options.valid_mask_1d,
                    mask_dyn_seq);
    }
  }

  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    if (options.double_eps) {
      fbb.Double("eps", options.eps);
      fbb.Double("norm_eps", options.norm_eps);
    } else {
      fbb.Float("eps", static_cast<float>(options.eps));
      fbb.Float("norm_eps", static_cast<float>(options.norm_eps));
    }
    if (options.output_gate_type.has_value()) {
      fbb.String(options.output_gate_key.c_str(), *options.output_gate_type);
    }
    if (options.state_dtype.has_value()) {
      fbb.String("state_dtype", *options.state_dtype);
    }
    if (options.mode.has_value()) {
      fbb.String("mode", *options.mode);
    }
  });
  fbb.Finish();

  const std::vector<uint8_t>& attributes =
      options.raw_attributes_override.has_value()
          ? *options.raw_attributes_override
          : fbb.GetBuffer();
  flatbuffers::Offset<StableHLOCompositeOptions> composite_options =
      CreateStableHLOCompositeOptionsDirect(builder_, "odml.gated_delta_block",
                                            /*decomposition_subgraph_index=*/1,
                                            &attributes);

  FinalizeOutputsAndBuild(
      MakeTensorData(options.io_type, out_shape, options.dynamic_batch,
                     dyn_seq),
      MakeTensorData(TensorType_FLOAT32, state_shape, options.dynamic_batch),
      input_shapes, options, [&](int op_out_id) {
        const uint32_t opcode = static_cast<uint32_t>(opcodes_.size());
        opcodes_.push_back(CreateOperatorCode(
            builder_,
            static_cast<int8_t>(
                BuiltinOperator_PLACEHOLDER_FOR_GREATER_OP_CODES),
            /*custom_code=*/0, /*version=*/1,
            BuiltinOperator_STABLEHLO_COMPOSITE));
        const std::vector<int32_t> block_outputs = {op_out_id, new_state_id_};
        operators_.push_back(CreateOperator(
            builder_, opcode, builder_.CreateVector<int32_t>(block_inputs),
            builder_.CreateVector<int32_t>(block_outputs),
            tflite::BuiltinOptions_NONE, /*builtin_options=*/0,
            /*custom_options=*/0, CustomOptionsFormat_FLEXBUFFERS,
            /*mutating_variable_inputs=*/0, /*intermediates=*/0,
            /*large_custom_options_offset=*/0, /*large_custom_options_size=*/0,
            BuiltinOptions2_StableHLOCompositeOptions,
            composite_options.Union()));
      });
}

TfLiteStatus GatedDeltaBlockModel::Resize(const GatedDeltaShape& shape) {
  const std::vector<int> mask_shape = valid_mask_1d_
                                          ? std::vector<int>{shape.t}
                                          : std::vector<int>{shape.b, shape.t};
  return ResizeAndAllocate(
      {{conv_out_id_, {shape.b, shape.t, shape.conv_dim()}},
       {zba_id_, {shape.b, shape.t, shape.zba_dim()}},
       {state_id_, {shape.b, shape.h_v, shape.d_k, shape.d_v}},
       {valid_mask_id_, mask_shape}});
}

void GatedDeltaBlockModel::PopulateRawBytes(int id,
                                            const std::vector<uint8_t>& bytes) {
  TfLiteTensor* tensor = interpreter_->tensor(id);
  if (tensor == nullptr || tensor->data.raw == nullptr ||
      bytes.size() > tensor->bytes) {
    fprintf(stderr, "Failed to populate raw bytes for tensor %d\n", id);
    return;
  }
  std::memcpy(tensor->data.raw, bytes.data(), bytes.size());
}

void GatedDeltaBlockModel::PopulateInputs(
    const GatedDeltaBlockInputs& inputs, const std::vector<float>* valid_mask) {
  PopulateFloatTensor(conv_out_id_, inputs.conv_out);
  PopulateFloatTensor(zba_id_, inputs.zba);
  if (a_log_id_ >= 0) PopulateFloatTensor(a_log_id_, inputs.a_log);
  if (dt_bias_id_ >= 0) PopulateFloatTensor(dt_bias_id_, inputs.dt_bias);
  if (norm_weight_id_ >= 0) {
    PopulateFloatTensor(norm_weight_id_, inputs.norm_weight);
  }
  PopulateFloatTensor(state_id_, inputs.state);
  if (valid_mask_id_ >= 0 && valid_mask != nullptr) {
    const TfLiteTensor* mask_t = interpreter_->tensor(valid_mask_id_);
    if (mask_t != nullptr && mask_t->type == kTfLiteBool) {
      PopulateRawBytes(valid_mask_id_, FloatMaskToBoolBytes(*valid_mask));
    } else {
      PopulateFloatTensor(valid_mask_id_, *valid_mask);
    }
  }
}

}  // namespace ynnpack
}  // namespace tflite
