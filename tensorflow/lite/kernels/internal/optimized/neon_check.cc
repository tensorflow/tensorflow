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
#include "tensorflow/lite/kernels/internal/optimized/neon_check.h"

#if !defined(__ARM_FEATURE_DOTPROD) &&                              \
    (defined(__arm__) || defined(_M_ARM) || defined(__aarch64__) || \
     defined(_M_ARM64))

#if defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#endif

#if defined(TFLITE_HAVE_CPUINFO)
#include "include/cpuinfo.h"
#endif

namespace tflite {

bool HasArmNeonDotprod() {
#if defined(TFLITE_HAVE_CPUINFO)
  // CPUInfo already guards against double init.
  if (cpuinfo_initialize()) {
    return cpuinfo_has_arm_neon_dot();
  }
#endif
#if defined(__linux__) && defined(__aarch64__)
  // This is the value of HWCAP_ASIMDDP in sufficiently recent Linux headers,
  // however we need to support building against older headers for the time
  // being.
  // NOLINTNEXTLINE(runtime/int): getauxval() returns unsigned long.
  constexpr unsigned long kLocalHwcapAsimddp = 1UL << 20;
  return (getauxval(AT_HWCAP) & kLocalHwcapAsimddp) != 0;
#else
  return false;
#endif
}

}  // namespace tflite

#endif
