/* Copyright 2015 The TensorFlow Authors. All Rights Reserved.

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

#include "tsl/platform/random.h"

#include <cstdint>
#include <memory>
#include <set>
#include <vector>

#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/types.h"

namespace tsl {
namespace random {
namespace {

TEST(New64Test, SanityCheck) {
  std::set<uint64_t> values;
  for (int i = 0; i < 1000000; i++) {
    uint64_t x = New64();
    EXPECT_TRUE(values.insert(x).second) << "duplicate " << x;
  }
}

TEST(ThreadLocalNew64Test, DistinctValuesAcrossThreads) {
  constexpr int kNumThreads = 64;
  constexpr int kNumValuesPerThread = 1000;

  std::vector<std::vector<uint64_t>> thread_values(kNumThreads);
  {
    std::vector<std::unique_ptr<Thread>> threads;
    threads.reserve(kNumThreads);
    for (int i = 0; i < kNumThreads; ++i) {
      threads.emplace_back(Env::Default()->StartThread(
          ThreadOptions(), "thread_local_new64_test", [&thread_values, i]() {
            thread_values[i].reserve(kNumValuesPerThread);
            for (int j = 0; j < kNumValuesPerThread; ++j) {
              thread_values[i].push_back(ThreadLocalNew64());
            }
          }));
    }
  }

  std::set<uint64_t> values;
  for (const std::vector<uint64_t>& per_thread : thread_values) {
    for (uint64_t x : per_thread) {
      EXPECT_TRUE(values.insert(x).second) << "duplicate " << x;
    }
  }
  EXPECT_EQ(values.size(), kNumThreads * kNumValuesPerThread);
}

}  // namespace
}  // namespace random
}  // namespace tsl
