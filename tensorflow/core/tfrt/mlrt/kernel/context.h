/* Copyright 2021 The TensorFlow Authors. All Rights Reserved.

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
#ifndef TENSORFLOW_CORE_TFRT_MLRT_KERNEL_CONTEXT_H_
#define TENSORFLOW_CORE_TFRT_MLRT_KERNEL_CONTEXT_H_

#include "tensorflow/core/runtime_fallback/kernel/kernel_fallback_compat_request_state.h"
#include "tensorflow/core/tfrt/fallback/op_kernel_runner.h"
#include "tensorflow/core/tfrt/mlrt/interpreter/context.h"
#include "tfrt/host_context/execution_context.h"  // from @tf_runtime
#include "tfrt/host_context/resource_context.h"  // from @tf_runtime

namespace tensorflow {
namespace tf_mlrt {

// The context for tensorflow::OpKernel.
class Context : public mlrt::UserContext<Context> {
 public:
  explicit Context(
      const tfd::KernelFallbackCompatRequestState* fallback_request_state,
      tfrt::ResourceContext* resource_context,
      const tfrt::CancellationContext* cancellation_context = nullptr)
      : fallback_request_state_(fallback_request_state),
        op_kernel_context_(fallback_request_state_),
        resource_context_(resource_context),
        cancellation_context_(cancellation_context) {
    DCHECK(resource_context_);
  }

  Context(const Context& other)
      : fallback_request_state_(other.fallback_request_state_),
        op_kernel_context_(fallback_request_state_),
        resource_context_(other.resource_context_),
        cancellation_context_(other.cancellation_context_) {}

  Context& operator=(const Context& other) {
    if (this == &other) return *this;
    fallback_request_state_ = other.fallback_request_state_;
    op_kernel_context_.Reset(fallback_request_state_);
    resource_context_ = other.resource_context_;
    cancellation_context_ = other.cancellation_context_;
    return *this;
  }

  const tfd::KernelFallbackCompatRequestState& fallback_request_state() const {
    return *fallback_request_state_;
  }
  void set_fallback_request_state(
      const tfd::KernelFallbackCompatRequestState* fallback_request_state) {
    DCHECK(fallback_request_state);
    fallback_request_state_ = fallback_request_state;
    op_kernel_context_.Reset(fallback_request_state_);
  }

  OpKernelContext::Params& params() { return op_kernel_context_.params; }
  OpKernelContext& op_kernel_context() {
    return op_kernel_context_.op_kernel_context;
  }

  tfrt::ResourceContext& resource_context() const { return *resource_context_; }

  const tfrt::CancellationContext* cancellation_context() const {
    return cancellation_context_;
  }

  tfrt_stub::OpKernelRunState& run_state() {
    // Keep states needed by kernel execution in a thread local storage to avoid
    // repeated reallocation and destruction of them.
    thread_local tfrt_stub::OpKernelRunState run_state;
    return run_state;
  }

  // Return true if there is a cancellation request.
  bool IsCancelled() {
    return cancellation_context_ != nullptr &&
           cancellation_context_->IsCancelled();
  }

 private:
  const tfd::KernelFallbackCompatRequestState* fallback_request_state_ =
      nullptr;

  struct ResettableOpKernelContext {
    OpKernelContext::Params params;
    OpKernelContext op_kernel_context;

    void InitParams(
        const tfd::KernelFallbackCompatRequestState* fallback_request_state) {
      DCHECK(fallback_request_state);
      params = OpKernelContext::Params();
      params.step_id = fallback_request_state->step_id();
      auto* device = fallback_request_state->cpu_device();
      params.device = device;
      // Still use original device's resource_manager.
      params.resource_manager = device->resource_manager();
      params.step_container = fallback_request_state->step_container();
      // Following two parameters are used to support executing
      // tf.data via fallback.
      params.function_library =
          fallback_request_state->cpu_function_library_runtime();
      params.runner = fallback_request_state->runner();
      params.collective_executor =
          fallback_request_state->collective_executor();
      params.rendezvous = fallback_request_state->rendezvous();
      params.session_metadata = &fallback_request_state->session_metadata();
      params.cancellation_manager =
          fallback_request_state->cancellation_manager();
    }

    void Reset(
        const tfd::KernelFallbackCompatRequestState* fallback_request_state) {
      op_kernel_context.ResetOutputs();
      InitParams(fallback_request_state);
    }

    explicit ResettableOpKernelContext(
        const tfd::KernelFallbackCompatRequestState* fallback_request_state)
        : params(),
          op_kernel_context(
              [this, fallback_request_state]() {
                InitParams(fallback_request_state);
                return &params;
              }(),
              0) {}
    ResettableOpKernelContext(const ResettableOpKernelContext&) = delete;
    ResettableOpKernelContext& operator=(const ResettableOpKernelContext&) =
        delete;
    ~ResettableOpKernelContext() { op_kernel_context.ResetOutputs(); }
  };
  ResettableOpKernelContext op_kernel_context_;

  tfrt::ResourceContext* resource_context_ = nullptr;
  const tfrt::CancellationContext* cancellation_context_;
};

}  // namespace tf_mlrt
}  // namespace tensorflow

#endif  // TENSORFLOW_CORE_TFRT_MLRT_KERNEL_CONTEXT_H_
