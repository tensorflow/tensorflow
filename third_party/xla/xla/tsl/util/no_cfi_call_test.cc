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

#include "xla/tsl/util/no_cfi_call.h"

#include <memory>
#include <utility>

#include <gtest/gtest.h>

namespace tsl {
namespace {

int ConstantFortyTwo() { return 42; }

int Add(int a, int b) { return a + b; }

void Increment(int* value) { ++(*value); }

int ConsumeUniquePtr(std::unique_ptr<int> ptr) { return *ptr; }

TEST(NoCfiCallTest, ZeroArgFunction) {
  EXPECT_EQ(NoCfiCall(&ConstantFortyTwo), 42);
}

TEST(NoCfiCallTest, ValueReturnAndArgs) {
  EXPECT_EQ(NoCfiCall(&Add, 17, 25), 42);
}

TEST(NoCfiCallTest, VoidReturnWithPointerMutation) {
  int value = 10;
  NoCfiCall(&Increment, &value);
  EXPECT_EQ(value, 11);
}

TEST(NoCfiCallTest, ForwardsMoveOnlyArguments) {
  auto ptr = std::make_unique<int>(99);
  EXPECT_EQ(NoCfiCall(&ConsumeUniquePtr, std::move(ptr)), 99);
}

}  // namespace
}  // namespace tsl
