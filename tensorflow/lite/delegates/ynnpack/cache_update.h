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

#ifndef TENSORFLOW_LITE_DELEGATES_YNNPACK_CACHE_UPDATE_H_
#define TENSORFLOW_LITE_DELEGATES_YNNPACK_CACHE_UPDATE_H_

#include "tensorflow/lite/core/c/common.h"

namespace tflite {
namespace ynnpack {

// Returns true if `node` is a `STABLEHLO_COMPOSITE` op named
// `odml.cache_update`.
bool IsCacheUpdate(const TfLiteRegistration* registration,
                   const TfLiteNode* node);

// Returns `kTfLiteOk` if the `odml.cache_update` composite node is supported
// by the YNNPACK delegate's host KV-cache update kernel.
TfLiteStatus IsCacheUpdateSupported(const TfLiteRegistration* registration,
                                    const TfLiteNode* node,
                                    TfLiteContext* context);

// Returns the `TfLiteRegistration` for a singleton delegated
// `odml.cache_update` node.
TfLiteRegistration GetCacheUpdateKernelRegistration();

}  // namespace ynnpack
}  // namespace tflite

#endif  // TENSORFLOW_LITE_DELEGATES_YNNPACK_CACHE_UPDATE_H_
