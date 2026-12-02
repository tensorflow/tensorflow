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
#include "tensorflow/core/tfrt/mlrt/interpreter/context.h"

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "absl/log/check.h"
#include "absl/strings/string_view.h"
#include "tensorflow/core/tfrt/mlrt/bytecode/bytecode.h"
#include "tensorflow/core/tfrt/mlrt/bytecode/executable.h"
#include "tensorflow/core/tfrt/mlrt/bytecode/function.h"
#include "tensorflow/core/tfrt/mlrt/bytecode/kernel.h"

namespace mlrt {
namespace {

uint64_t NextLoadedExecutableId() {
  static std::atomic<uint64_t> next_id{1};
  return next_id.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

namespace context_internal {

UserContextBase::~UserContextBase() = default;

}

void KernelRegistry::Register(absl::string_view name,
                              KernelImplementation kernel) {
  map_.emplace(name, kernel);
}

KernelImplementation KernelRegistry::Get(absl::string_view name) const {
  DCHECK(map_.contains(name)) << "Missing kernel in registry: " << name;
  return map_.at(name);
}

void KernelRegistry::Merge(const KernelRegistry& other) {
  map_.insert(other.map_.begin(), other.map_.end());
}

LoadedExecutable::LoadedExecutable(bc::Executable executable,
                                   const KernelRegistry& kernel_registry)
    : id_(NextLoadedExecutableId()), executable_(executable) {
  kernels_.reserve(executable_.kernel_names().size());
  for (auto kernel_name : executable_.kernel_names()) {
    kernels_.push_back(kernel_registry.Get(kernel_name));
  }

  functions_.reserve(executable_.functions().size());
  for (auto function : executable_.functions()) {
    functions_[function.name().Get()] = function;
  }
}

KernelLocation KernelFrame::location() const {
  const LoadedExecutable& loaded_executable =
      execution_context().loaded_executable();
  const auto functions = loaded_executable.executable().functions();
  const bc::Function& caller_fn =
      execution_context().function_context().function_object();
  const auto caller_idx =
      bc::ReadIterator<bc::Function>(caller_fn.data()) - functions.begin();
  DCHECK_GE(caller_idx, 0);
  DCHECK_LT(static_cast<size_t>(caller_idx), functions.size());

  const auto kernels = caller_fn.kernels();
  const auto kernel_idx =
      bc::ReadIterator<bc::Kernel>(kernel().data()) - kernels.begin();
  DCHECK_GE(kernel_idx, 0);
  DCHECK_LT(static_cast<size_t>(kernel_idx), kernels.size());

  return KernelLocation{loaded_executable.id(),
                        static_cast<uint32_t>(caller_idx),
                        static_cast<uint32_t>(kernel_idx)};
}

}  // namespace mlrt
