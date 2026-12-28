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
#ifndef TENSORFLOW_LITE_DELEGATES_UTILS_EXPERIMENTAL_STABLE_DELEGATE_OPAQUE_DELEGATE_PLUGIN_INVOKER_H_
#define TENSORFLOW_LITE_DELEGATES_UTILS_EXPERIMENTAL_STABLE_DELEGATE_OPAQUE_DELEGATE_PLUGIN_INVOKER_H_

namespace tflite {
namespace delegates {
namespace utils {
namespace internal {

// Invokes `stable_delegate->delegate_plugin->create(tflite_settings)` using
// the opaque-delegate ABI (`TfLiteOpaqueDelegateStruct*`). Returns nullptr if
// `stable_delegate`, its plugin, or its create hook is null.
void* CreateOpaqueDelegate(const void* stable_delegate,
                           const void* tflite_settings);

// Invokes `stable_delegate->delegate_plugin->destroy(delegate)` using the
// opaque-delegate ABI. No-op if any argument or hook is null.
void DestroyOpaqueDelegate(const void* stable_delegate, void* delegate);

// Invokes `stable_delegate->delegate_plugin->get_delegate_errno(delegate)`
// using the opaque-delegate ABI, returning 0 if the handle, plugin, or hook
// is null.
int GetOpaqueDelegateErrno(const void* stable_delegate, void* delegate);

// Invokes `stable_delegate->delegate_plugin->create(tflite_settings)` using
// the opaque-delegate ABI and records the matching destroy hook for
// DestroyTrackedOpaqueDelegate(). Returns nullptr if `stable_delegate`, its
// plugin, or either its create or destroy hook is null.
void* CreateTrackedOpaqueDelegate(const void* stable_delegate,
                                  const void* tflite_settings);

// Invokes the destroy hook recorded for `delegate` by
// CreateTrackedOpaqueDelegate() using the opaque-delegate ABI and removes its
// registration. No-op if `delegate` is null or unknown.
void DestroyTrackedOpaqueDelegate(void* delegate);

}  // namespace internal
}  // namespace utils
}  // namespace delegates
}  // namespace tflite

#endif  // TENSORFLOW_LITE_DELEGATES_UTILS_EXPERIMENTAL_STABLE_DELEGATE_OPAQUE_DELEGATE_PLUGIN_INVOKER_H_
