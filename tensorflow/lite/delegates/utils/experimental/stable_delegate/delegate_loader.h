/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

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
#ifndef TENSORFLOW_LITE_DELEGATES_UTILS_EXPERIMENTAL_STABLE_DELEGATE_DELEGATE_LOADER_H_
#define TENSORFLOW_LITE_DELEGATES_UTILS_EXPERIMENTAL_STABLE_DELEGATE_DELEGATE_LOADER_H_

#include <string>

#include "tensorflow/lite/acceleration/configuration/c/stable_delegate.h"
#include "tensorflow/lite/delegates/utils/experimental/stable_delegate/opaque_delegate_plugin_invoker.h"

namespace tflite {
namespace delegates {
namespace utils {

constexpr char kTfLiteStableDelegateSymbol[] = "TFL_TheStableDelegate";
constexpr char kTfLiteLibraryPathEnvironmentVariable[] =
    "TFLITE_STABLE_DELEGATE_LIBRARY_PATH";

// Loads the TFLite delegate shared library and returns the pointer to
// TfLiteStableDelegate (defined in
// tensorflow/lite/acceleration/configuration/c/stable_delegate.h).
// The returned pointer could be null if the delegate shared library cannot be
// opened or the delegate symbol cannot be found.
const TfLiteStableDelegate* LoadDelegateFromSharedLibrary(
    const std::string& delegate_path);

// Loads `delegate_symbol` from the delegate shared library and returns a
// pointer to void. It is caller's responsibility to check and cast the pointer
// to other types. The returned pointer could be null if the delegate shared
// library cannot be opened or the delegate symbol cannot be found.
void* LoadSymbolFromSharedLibrary(const std::string& delegate_path,
                                  const std::string& delegate_symbol);

// Invokes `stable_delegate->delegate_plugin->create(tflite_settings)` using
// the opaque stable-delegate ABI (`TfLiteOpaqueDelegateStruct*`).
inline TfLiteOpaqueDelegate* CreateStableDelegate(
    const TfLiteStableDelegate* stable_delegate, const void* tflite_settings) {
  return reinterpret_cast<TfLiteOpaqueDelegate*>(
      internal::CreateOpaqueDelegate(stable_delegate, tflite_settings));
}

// Invokes `stable_delegate->delegate_plugin->destroy(delegate)` using the
// opaque stable-delegate ABI.
inline void DestroyStableDelegate(const TfLiteStableDelegate* stable_delegate,
                                  TfLiteOpaqueDelegate* delegate) {
  internal::DestroyOpaqueDelegate(stable_delegate, delegate);
}

// Invokes `stable_delegate->delegate_plugin->get_delegate_errno(delegate)`
// using the opaque stable-delegate ABI.
inline int GetStableDelegateErrno(const TfLiteStableDelegate* stable_delegate,
                                  TfLiteOpaqueDelegate* delegate) {
  return internal::GetOpaqueDelegateErrno(stable_delegate, delegate);
}

// Variant of CreateStableDelegate() for callers whose smart-pointer deleter
// must be a plain function pointer (e.g. `void (*)(TfLiteOpaqueDelegate*)`).
// Returns nullptr if `stable_delegate`, its plugin, or either its create or
// destroy hook is null. Every non-null delegate returned here must be freed
// with DestroyTrackedStableDelegate() in the same shared object, not by
// invoking `plugin->destroy` or DestroyStableDelegate() directly.
inline TfLiteOpaqueDelegate* CreateTrackedStableDelegate(
    const TfLiteStableDelegate* stable_delegate, const void* tflite_settings) {
  return reinterpret_cast<TfLiteOpaqueDelegate*>(
      internal::CreateTrackedOpaqueDelegate(stable_delegate, tflite_settings));
}

// Destroys a delegate created by CreateTrackedStableDelegate() using its
// recorded destroy hook via the opaque stable-delegate ABI. Must be called
// from the same shared object that called CreateTrackedStableDelegate().
inline void DestroyTrackedStableDelegate(TfLiteOpaqueDelegate* delegate) {
  internal::DestroyTrackedOpaqueDelegate(delegate);
}

// TODO(b/239825926): Add ABI version check when loading TfLiteStableDelegate.

}  // namespace utils
}  // namespace delegates
}  // namespace tflite

#endif  // TENSORFLOW_LITE_DELEGATES_UTILS_EXPERIMENTAL_STABLE_DELEGATE_DELEGATE_LOADER_H_
