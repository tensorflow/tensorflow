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
#include "tensorflow/lite/delegates/utils/experimental/stable_delegate/opaque_delegate_plugin_invoker.h"

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/synchronization/mutex.h"
#include "tensorflow/lite/core/acceleration/configuration/c/delegate_plugin.h"
#include "tensorflow/lite/core/acceleration/configuration/c/stable_delegate.h"
#include "tensorflow/lite/core/c/c_api_types.h"

#ifndef TFLITE_USE_OPAQUE_DELEGATE
#error "opaque_delegate_plugin_invoker.cc requires TFLITE_USE_OPAQUE_DELEGATE."
#endif

namespace tflite {
namespace delegates {
namespace utils {
namespace internal {
namespace {

struct DestroyRegistry {
  absl::Mutex mu;
  absl::flat_hash_map<const void*, TfLiteOpaqueDelegatePluginDestroyFunc*>
      destroy_fns ABSL_GUARDED_BY(mu);
};

DestroyRegistry* GetDestroyRegistry() {
  static auto* const registry = new DestroyRegistry();
  return registry;
}

const TfLiteOpaqueDelegatePlugin* GetOpaquePlugin(const void* stable_delegate) {
  const auto* handle =
      static_cast<const TfLiteStableDelegate*>(stable_delegate);
  return handle != nullptr ? handle->delegate_plugin : nullptr;
}

}  // namespace

void* CreateOpaqueDelegate(const void* stable_delegate,
                           const void* tflite_settings) {
  const TfLiteOpaqueDelegatePlugin* plugin = GetOpaquePlugin(stable_delegate);
  if (plugin == nullptr || plugin->create == nullptr) {
    return nullptr;
  }
  return plugin->create(tflite_settings);
}

void DestroyOpaqueDelegate(const void* stable_delegate, void* delegate) {
  const TfLiteOpaqueDelegatePlugin* plugin = GetOpaquePlugin(stable_delegate);
  if (delegate == nullptr || plugin == nullptr || plugin->destroy == nullptr) {
    return;
  }
  plugin->destroy(static_cast<TfLiteOpaqueDelegateStruct*>(delegate));
}

int GetOpaqueDelegateErrno(const void* stable_delegate, void* delegate) {
  const TfLiteOpaqueDelegatePlugin* plugin = GetOpaquePlugin(stable_delegate);
  if (plugin == nullptr || plugin->get_delegate_errno == nullptr) {
    return 0;
  }
  return plugin->get_delegate_errno(
      static_cast<TfLiteOpaqueDelegateStruct*>(delegate));
}

void* CreateTrackedOpaqueDelegate(const void* stable_delegate,
                                  const void* tflite_settings) {
  const TfLiteOpaqueDelegatePlugin* plugin = GetOpaquePlugin(stable_delegate);
  if (plugin == nullptr || plugin->create == nullptr ||
      plugin->destroy == nullptr) {
    return nullptr;
  }
  TfLiteOpaqueDelegateStruct* delegate = plugin->create(tflite_settings);
  if (delegate != nullptr) {
    DestroyRegistry* registry = GetDestroyRegistry();
    absl::MutexLock lock(registry->mu);
    registry->destroy_fns[delegate] = plugin->destroy;
  }
  return delegate;
}

void DestroyTrackedOpaqueDelegate(void* delegate) {
  if (delegate == nullptr) {
    return;
  }
  TfLiteOpaqueDelegatePluginDestroyFunc* destroy = nullptr;
  {
    DestroyRegistry* registry = GetDestroyRegistry();
    absl::MutexLock lock(registry->mu);
    auto it = registry->destroy_fns.find(delegate);
    if (it != registry->destroy_fns.end()) {
      destroy = it->second;
      registry->destroy_fns.erase(it);
    }
  }
  if (destroy != nullptr) {
    destroy(static_cast<TfLiteOpaqueDelegateStruct*>(delegate));
  }
}

}  // namespace internal
}  // namespace utils
}  // namespace delegates
}  // namespace tflite
