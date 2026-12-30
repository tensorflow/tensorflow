/* Copyright 2024 The OpenXLA Authors.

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

#ifndef XLA_MOSAIC_DIALECT_TPU_TRANSFORMS_SERDE_VERSION_H_
#define XLA_MOSAIC_DIALECT_TPU_TRANSFORMS_SERDE_VERSION_H_

namespace mlir::tpu {

// When this is bumped, we should file a TODO to update the forward-compatible
// version in tpu_custom_call.py in a month!
// TODO(b/592728900): Migrate from this time-based scheme to using the Mosaic
// version from the PJRT build stamp.
inline constexpr int kMosaicSerdeVersion = 24;

}  // namespace mlir::tpu

#endif  // XLA_MOSAIC_DIALECT_TPU_TRANSFORMS_SERDE_VERSION_H_
