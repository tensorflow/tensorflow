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

#include <cstdint>
#include <memory>

#include <gtest/gtest.h>
#include "xla/backends/gpu/collectives/mock_gpu_communicator.h"

namespace xla::gpu {
namespace {

TEST(GpuCommunicatorTest, UniqueMonotonicIds) {
  auto comm0 = std::make_unique<MockGpuCommunicator>();
  auto comm1 = std::make_unique<MockGpuCommunicator>();
  uint64_t id0 = comm0->id();
  uint64_t id1 = comm1->id();

  EXPECT_GT(id0, 0);
  EXPECT_LT(id0, id1);

  comm0.reset();
  auto comm2 = std::make_unique<MockGpuCommunicator>();
  EXPECT_GT(comm2->id(), id1);
}

}  // namespace
}  // namespace xla::gpu
