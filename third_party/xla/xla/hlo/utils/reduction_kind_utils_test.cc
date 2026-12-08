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

}  // namespace
}  // namespace xla
