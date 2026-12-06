/* Copyright 2017 The TensorFlow Authors. All Rights Reserved.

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
/// \file
///
/// Provides functionality to construct an interpreter for a model.
///
/// WARNING: Users of TensorFlow Lite should not include this file directly,
/// but should instead include
/// "third_party/tensorflow/lite/interpreter_builder.h".
/// Only the TensorFlow Lite implementation itself should include this
/// file directly.
#ifndef TENSORFLOW_LITE_CORE_INTERPRETER_BUILDER_H_
#define TENSORFLOW_LITE_CORE_INTERPRETER_BUILDER_H_

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "flatbuffers/flatbuffers.h"
#include "tensorflow/lite/allocation.h"
#include "tensorflow/lite/core/api/error_reporter.h"
#include "tensorflow/lite/core/api/op_resolver.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/core/interpreter.h"
#include "tensorflow/lite/core/model_builder.h"
#include "tensorflow/lite/core/subgraph.h"
#include "tensorflow/lite/mutable_op_resolver.h"
#include "tensorflow/lite/profiling/telemetry/c/telemetry_setting_internal.h"
#include "tensorflow/lite/profiling/telemetry/profiler.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/stderr_reporter.h"

namespace tflite {

/// Build an interpreter capable of interpreting `model`.
///
/// * `model`: A model whose lifetime must be at least as long as any
///   interpreter(s) created by the builder. In principle multiple interpreters
///   can be made from a single model.
/// * `op_resolver`: An instance that implements the `OpResolver` interface,
///   which maps custom op names and builtin op codes to op registrations. The
///   lifetime of the provided `op_resolver` object must be at least as long as
///   the `InterpreterBuilder`; unlike `model` and `error_reporter`, the
///   `op_resolver` does not need to exist for the duration of any created
///   `Interpreter` objects.
/// * `error_reporter`: a functor that is called to report errors that handles
///   printf var arg semantics. The lifetime of the `error_reporter` object must
///   be greater than or equal to the `Interpreter` created by `operator()`.
/// * `options_experimental`: Options that can change behavior of interpreter.
///   WARNING: this parameter is an experimental API and is subject to change.
///
/// Returns a kTfLiteOk when successful and sets interpreter to a valid
/// Interpreter. Note: The user must ensure the lifetime of the model (and error
/// reporter, if provided) is at least as long as interpreter's lifetime, and
/// a single model instance may safely be used with multiple interpreters.
using InterpreterBuilder = impl::InterpreterBuilder;

namespace impl {

class InterpreterBuilder {
 public:
  /// For this constructor, the ErrorReporter will be extracted from the
  /// FlatBufferModel.
  /// `options` object is copied during construction. So caller can release it
  /// after calling the constructor.
  InterpreterBuilder(const FlatBufferModel& model,
                     const OpResolver& op_resolver,
                     const InterpreterOptions* options_experimental = nullptr);
  /// Builds an interpreter given only the raw flatbuffer Model object (instead
  /// of a FlatBufferModel). Mostly used for testing.
  /// If `error_reporter` is null, then DefaultErrorReporter() is used.
  /// `options` object is copied during construction. So caller can release it
  /// after calling the constructor.
  InterpreterBuilder(const ::tflite::Model* model,
                     const OpResolver& op_resolver,
                     ErrorReporter* error_reporter = DefaultErrorReporter(),
                     const InterpreterOptions* options_experimental = nullptr,
                     const Allocation* allocation = nullptr);
  ~InterpreterBuilder();
  InterpreterBuilder(const InterpreterBuilder&) = delete;
  InterpreterBuilder& operator=(const InterpreterBuilder&) = delete;

  /// Builds an interpreter and stores it in `*interpreter`.
  /// On success, returns kTfLiteOk and sets `*interpreter` to a valid
  /// Interpreter.
  /// On failure, returns an error status and sets `*interpreter` to nullptr.
  TfLiteStatus operator()(std::unique_ptr<Interpreter>* interpreter);

  /// Same as above, but also sets the number of CPU threads to use
  /// (overriding any previous call to SetNumThreads).
  /// Deprecated: use the SetNumThreads method instead.
  TfLiteStatus operator()(std::unique_ptr<Interpreter>* interpreter,
                          int num_threads);

  /// Sets the number of CPU threads to use for the interpreter.
  /// Returns kTfLiteOk on success, kTfLiteError on error.
  TfLiteStatus SetNumThreads(int num_threads);

  /// Any delegates added with AddDelegate will be applied to the Interpreter
  /// generated by operator(), in the order that they were added.  (The delegate
  /// parameter passed to AddDelegate should be non-null, otherwise an error
  /// will be reported, and the call to AddDelegate will have no other effect.)
  /// The lifetime of the delegate must be at least as long as the lifetime of
  /// any Interpreter generated by this InterpreterBuilder.
  void AddDelegate(TfLiteDelegate* delegate);
  void AddDelegate(TfLiteOpaqueDelegateStruct* opaque_delegate);

  // Registers a telemetry profiler.
  // Transfers the ownership to the InterpreterOptions.
  // WARNING: This is an experimental API and subject to change.
  void SetTelemetryProfiler(
      std::unique_ptr<telemetry::TelemetryProfiler> profiler) {
    telemetry_profiler_ = std::move(profiler);
  }

  /// Describes a static-shape variant of a model subgraph to be created while
  /// building the interpreter. This lets accelerators that cannot resize
  /// tensors (e.g. GPU delegates) run a graph authored with dynamic or
  /// differently sized inputs without re-exporting the model.
  ///
  /// If `signature_key` is non-empty (Add): the flatbuffer subgraph
  /// `source_subgraph_index` is instantiated a second time as a new subgraph
  /// appended after the model's own subgraphs, its inputs are resized to
  /// `input_dims`, and a SignatureDef with key `signature_key` is registered
  /// for it. The new SignatureDef reuses the input/output names of
  /// `source_signature_key` (or of the first SignatureDef that points at the
  /// source subgraph when empty; tensor names when the model has no
  /// SignatureDefs). The source subgraph and its signatures are untouched, so
  /// several specializations may share one source. Weight tensors keep
  /// pointing at the model's buffers; nothing is copied.
  ///
  /// If `signature_key` is empty (Replace): the inputs of the source subgraph
  /// itself are resized in place before the interpreter is returned.
  ///
  /// Resizing happens before `AllocateTensors`, so the subgraph behaves
  /// exactly as if `Interpreter::ResizeInputTensor` had been called by the
  /// user, and shape propagation during `Prepare` makes the subgraph fully
  /// static when the input dims are.
  ///
  /// WARNING: This is an experimental API and subject to change.
  struct SubgraphSpecialization {
    /// Index of the flatbuffer subgraph to specialize.
    int source_subgraph_index = 0;
    /// Add mode: key of the new SignatureDef. Empty selects Replace mode.
    std::string signature_key;
    /// Add mode: SignatureDef whose input/output names the new SignatureDef
    /// should mirror. Optional; see above.
    std::string source_signature_key;
    /// Pairs of (position in the subgraph's `inputs()` list, new dims).
    /// Inputs that are not listed keep their shape.
    std::vector<std::pair<int, std::vector<int>>> input_dims;
    /// Pairs of (tensor index within the subgraph, new dims) for tensors other
    /// than the inputs above, typically every intermediate and output tensor
    /// whose shape follows from the new input shapes. Optional: without it the
    /// shapes are propagated by the kernels' `Prepare`. That pass does not run
    /// for a delegate that sets
    /// `kTfLiteDelegateFlagsHintFullyDelegatedToSingleDelegate`, which then
    /// sees the shapes stored in the model; listing them here makes the
    /// subgraph static for such a delegate too. A constant tensor may only be
    /// listed together with an entry in `constant_overrides`.
    std::vector<std::pair<int, std::vector<int>>> tensor_dims;
    /// Pairs of (tensor index within the subgraph, new contents) for dense
    /// constant tensors whose value depends on the specialized shape (e.g. the
    /// shape operand of a RESHAPE). The bytes are copied into a buffer owned by
    /// the subgraph; the tensor stays read-only and constant for delegates, and
    /// other subgraphs that share the model buffer are unaffected. The contents
    /// must cover the tensor's dims (those in `tensor_dims` if listed there).
    std::vector<std::pair<int, std::vector<uint8_t>>> constant_overrides;
  };

  /// Registers subgraph specializations to apply in `operator()`. Replaces
  /// any previously registered list. An empty list leaves the builder's
  /// behavior unchanged.
  /// WARNING: This is an experimental API and subject to change.
  void SetSubgraphSpecializations(
      std::vector<SubgraphSpecialization> specializations);

 private:
  TfLiteStatus BuildLocalIndexToRegistrationMapping();
  TfLiteStatus ParseNodes(
      const flatbuffers::Vector<flatbuffers::Offset<Operator>>* operators,
      Subgraph* subgraph);
  TfLiteStatus ParseTensors(
      const flatbuffers::Vector<flatbuffers::Offset<Buffer>>* buffers,
      const flatbuffers::Vector<flatbuffers::Offset<Tensor>>* tensors,
      Subgraph* subgraph, TfLiteTelemetrySubgraphInfo* subgraph_info);
  TfLiteStatus ApplyDelegates(Interpreter* interpreter);
  TfLiteStatus ParseQuantization(const QuantizationParameters* src_quantization,
                                 TfLiteQuantization* quantization,
                                 const std::vector<int>& dims,
                                 size_t num_tensors);
  TfLiteStatus ParseSparsity(const SparsityParameters* src_sparsity,
                             TfLiteSparsity** sparsity);
  TfLiteStatus ParseSignatureDefs(
      const flatbuffers::Vector<flatbuffers::Offset<SignatureDef>>*
          signature_def_list,
      Interpreter* interpreter);
  void ParseConversionMetadata(TfLiteTelemetryInterpreterSettings* settings);
  // Parses the flatbuffer `subgraph` into `modified_subgraph` (tensors,
  // inputs/outputs, nodes, variables, name).
  TfLiteStatus BuildSubgraph(
      const ::tflite::SubGraph* subgraph,
      const flatbuffers::Vector<flatbuffers::Offset<Buffer>>* buffers,
      Subgraph* modified_subgraph, TfLiteTelemetrySubgraphInfo* subgraph_info,
      int subgraph_index);
  class SubgraphSpecializer {
   public:
    virtual ~SubgraphSpecializer() = default;
    virtual int CountAddSubgraphs() const = 0;
    virtual TfLiteStatus Apply(InterpreterBuilder* builder,
                               Interpreter* interpreter,
                               int num_model_subgraphs) const = 0;
  };
  class SubgraphSpecializerImpl;
  // Applies `specializations` to `interpreter`, whose first
  // `num_model_subgraphs` subgraphs are already built. Add-mode clones are
  // written to the subgraphs following those.
  TfLiteStatus ApplySubgraphSpecializations(
      Interpreter* interpreter, int num_model_subgraphs,
      const std::vector<SubgraphSpecialization>& specializations);

  const ::tflite::Model* model_;
  const OpResolver& op_resolver_;
  ErrorReporter* error_reporter_;
  std::vector<TfLiteDelegate*> delegates_;
  // Model metadata stored as mapping of name (key) to buffer (value).
  // Data is mapped from the Metadata in TFLite flatbuffer model.
  // TODO(b/188185962): Consider mapping to std::pair<const char*, size_t> if
  // this increases runtime memory usage for large metadata.
  std::map<std::string, std::string> metadata_;

  std::vector<const TfLiteRegistration*> flatbuffer_op_index_to_registration_;
  std::vector<TfLiteRegistration> unresolved_custom_ops_;
  std::vector<BuiltinOperator> flatbuffer_op_index_to_registration_types_;
  const Allocation* allocation_ = nullptr;

  bool has_flex_op_ = false;
  int num_fp32_tensors_ = 0;
  int num_threads_ = -1;
  InterpreterOptions options_;

  std::unique_ptr<telemetry::TelemetryProfiler> telemetry_profiler_;
  std::unique_ptr<SubgraphSpecializer> subgraph_specializer_;
};

}  // namespace impl

}  // namespace tflite

#endif  // TENSORFLOW_LITE_CORE_INTERPRETER_BUILDER_H_
