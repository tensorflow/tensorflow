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

#include <array>
#include <cstdint>
#include <memory>
#include <random>

#include "absl/base/attributes.h"
#include "absl/base/const_init.h"
#include "absl/synchronization/mutex.h"
#include "xla/tsl/platform/types.h"

namespace tsl {
namespace random {

namespace {
std::mt19937_64* InitRngWithRandomSeed() {
  std::random_device device("/dev/urandom");
  std::array<uint32_t, 8> seed_data;
  for (uint32_t& word : seed_data) {
    word = device();
  }
  std::seed_seq seq(seed_data.begin(), seed_data.end());
  return new std::mt19937_64(seq);
}
std::mt19937_64 InitRngWithDefaultSeed() { return std::mt19937_64(); }

}  // anonymous namespace

uint64_t New64() {
  static std::mt19937_64* rng = InitRngWithRandomSeed();
  ABSL_CONST_INIT static absl::Mutex mu(absl::kConstInit);
  absl::MutexLock l(mu);
  return (*rng)();
}

uint64_t ThreadLocalNew64() {
  static thread_local std::unique_ptr<std::mt19937_64> rng =
      std::unique_ptr<std::mt19937_64>(InitRngWithRandomSeed());
  return (*rng)();
}

uint64_t New64DefaultSeed() {
  static std::mt19937_64 rng = InitRngWithDefaultSeed();
  ABSL_CONST_INIT static absl::Mutex mu(absl::kConstInit);
  absl::MutexLock l(mu);
  return rng();
}

}  // namespace random
}  // namespace tsl
