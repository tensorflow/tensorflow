/* Copyright 2026 The OpenXLA Authors.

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

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "xla/backends/profiler/gpu/cuda_version_variants.h"

namespace xla {
namespace profiler {
namespace cuda_versions {
namespace test {

namespace {

TEST(CudaVersionVariantsTest, GetExtraCallbackIdCategories12030) {
  const int cuda_versions[] = {0, 12020, 12030, 12070, 12080, 13000};
  for (int cuda_version : cuda_versions) {
    SCOPED_TRACE(cuda_version);
    EXPECT_THAT(GetExtraCallbackIdCategories12030(cuda_version),
                testing::IsEmpty());
  }
}

TEST(CudaVersionVariantsTest, GetGraphNodeUpdateCallbackIds12030) {
  const int cuda_versions[] = {0, 12020, 12030, 13000};
  for (int cuda_version : cuda_versions) {
    SCOPED_TRACE(cuda_version);
    EXPECT_THAT(GetGraphNodeUpdateCallbackIds12030(cuda_version),
                testing::IsEmpty());
  }
}

}  // namespace

}  // namespace test
}  // namespace cuda_versions
}  // namespace profiler
}  // namespace xla
