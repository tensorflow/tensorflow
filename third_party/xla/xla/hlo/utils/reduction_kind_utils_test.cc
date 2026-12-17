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

#include "xla/hlo/utils/reduction_kind_utils.h"

#include <optional>

#include <gtest/gtest.h>
#include "xla/core/collectives/reduction_kind.h"
#include "xla/literal.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

TEST(GetReductionIdentity, NoCrashForComplexType) {
  std::optional<Literal> identity =
      GetReductionIdentity(ReductionKind::MIN, C64);
  EXPECT_FALSE(identity.has_value());
  identity = GetReductionIdentity(ReductionKind::MAX, C128);
  EXPECT_FALSE(identity.has_value());
}

TEST(GetReductionIdentity, SumReturnsNulloptForZerolessFloat) {
  EXPECT_FALSE(GetReductionIdentity(ReductionKind::SUM, F8E8M0FNU).has_value());
  EXPECT_TRUE(
      GetReductionIdentity(ReductionKind::PRODUCT, F8E8M0FNU).has_value());
  EXPECT_TRUE(GetReductionIdentity(ReductionKind::MIN, F8E8M0FNU).has_value());
  EXPECT_TRUE(GetReductionIdentity(ReductionKind::MAX, F8E8M0FNU).has_value());
}

TEST(GetReductionIdentity, SumPreservesTypesWithZero) {
  for (PrimitiveType type :
       {F32, BF16, F16, F8E4M3FN, F8E5M2, F4E2M1FN, S32, U32, C64, C128}) {
    EXPECT_TRUE(GetReductionIdentity(ReductionKind::SUM, type).has_value())
        << PrimitiveType_Name(type);
  }
}

}  // namespace
}  // namespace xla
