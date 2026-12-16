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

#include "xla/backends/profiler/gpu/rocm_tracer_utils.h"

#include <cstdint>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"

namespace xla {
namespace profiler {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

// rocm_tracer_utils has no ROCm dependency, so these tests run without a GPU.

TEST(AnnotationMapTest, HonoursConfiguredSize) {
  AnnotationMap map;
  map.Reset(2);
  map.Add(1, "first");
  map.Add(2, "second");
  map.Add(3, "third");

  EXPECT_EQ(map.LookUp(1), "first");
  EXPECT_EQ(map.LookUp(2), "second");
  // Over capacity: silently not retained. Add() is on the callback hot path
  // and deliberately does not log per-drop.
  EXPECT_TRUE(map.LookUp(3).empty());
}

TEST(AnnotationMapTest, FullStringSetAlsoStopsCorrelatingKnownStrings) {
  // Once the string set is full, later events are not correlated even when
  // their annotation is already stored. CUPTI's AnnotationMap does the same.
  AnnotationMap map;
  map.Reset(1);
  for (uint32_t i = 0; i < 100; ++i) {
    map.Add(i, "same_annotation");
  }
  EXPECT_EQ(map.LookUp(0), "same_annotation");
  EXPECT_TRUE(map.LookUp(99).empty());
}

TEST(AnnotationMapTest, ResetRaisesTheCap) {
  AnnotationMap map;
  map.Reset(1);
  map.Add(1, "first");
  map.Add(2, "second");
  ASSERT_TRUE(map.LookUp(2).empty()) << "precondition: cap of 1 is in force";

  map.Reset(3);
  map.Add(1, "first");
  map.Add(2, "second");
  map.Add(3, "third");

  EXPECT_EQ(map.LookUp(1), "first");
  EXPECT_EQ(map.LookUp(2), "second");
  EXPECT_EQ(map.LookUp(3), "third");
}

TEST(AnnotationMapTest, ResetToZeroRetainsNothing) {
  // 0 means "retain no annotation strings", not "unlimited".
  AnnotationMap map;
  map.Reset(8);
  map.Reset(0);
  map.Add(1, "first");

  EXPECT_TRUE(map.LookUp(1).empty());
}

TEST(AnnotationMapTest, ResetClearsEntriesAndLowersTheCap) {
  // What RocmTracer::Enable does at the start of each session: entries from
  // the old session are dropped and the new, here lower, cap applies.
  AnnotationMap map;
  map.Reset(8);
  map.Add(1, "old_entry");
  ASSERT_EQ(map.LookUp(1), "old_entry");

  map.Reset(2);
  EXPECT_TRUE(map.LookUp(1).empty()) << "Reset must clear old entries";

  map.Add(2, "new_a");
  map.Add(3, "new_b");
  map.Add(4, "past_cap");  // cap=2, so this is dropped
  EXPECT_EQ(map.LookUp(2), "new_a");
  EXPECT_EQ(map.LookUp(3), "new_b");
  EXPECT_TRUE(map.LookUp(4).empty());
}

TEST(AnnotationMapTest, ScopeRangeIdsStopAtCap) {
  AnnotationMap map;
  map.Reset(2);
  const int64_t ids[] = {10, 11};
  map.Add(1, "a", {}, ids);
  map.Add(2, "b", {}, ids);  // fills the string set
  map.Add(3, "c", {}, ids);  // string set full: nothing recorded
  EXPECT_EQ(map.LookUpScopeRangeId(1), 11);
  EXPECT_EQ(map.LookUpScopeRangeId(2), 11)
      << "the event that fills the last slot lost its scope range id";
  EXPECT_EQ(map.LookUpScopeRangeId(3), 0);

  map.Reset(2);
  EXPECT_EQ(map.LookUpScopeRangeId(1), 0);
  EXPECT_TRUE(map.TakeScopeRangeIdTree().empty());
}

// The cap is checked once per event, so an event's annotation, ROCTX range and
// scope range id are stored together or not at all.
TEST(AnnotationMapTest, EventIsStoredWholeOrNotAtAll) {
  AnnotationMap map;
  map.Reset(3);
  const int64_t ids[] = {10, 11};
  map.Add(1, "a", "r1", ids);  // takes 2 of 3 slots
  map.Add(2, "b", "r2", ids);  // needs 2 slots, 1 left: dropped whole
  map.Add(3, "c", {}, ids);    // needs 1 slot: stored whole

  EXPECT_TRUE(map.LookUp(2).empty());
  EXPECT_TRUE(map.LookUpRoctxRange(2).empty());
  EXPECT_EQ(map.LookUpScopeRangeId(2), 0);

  EXPECT_EQ(map.LookUp(3), "c");
  EXPECT_EQ(map.LookUpScopeRangeId(3), 11);
}

TEST(AnnotationMapTest, EmptyAnnotationIsIgnored) {
  // Empty annotations must not consume capacity; the ROCTX path can produce
  // them and they would otherwise crowd out real ones.
  AnnotationMap map;
  map.Reset(1);
  map.Add(1, "");
  map.Add(2, "real");

  EXPECT_TRUE(map.LookUp(1).empty());
  EXPECT_EQ(map.LookUp(2), "real");
}

TEST(AnnotationMapTest, StoresRoctxRange) {
  AnnotationMap map;
  map.Reset(1024);
  map.Add(99, "my_annotation", "my_roctx_label", {});
  EXPECT_EQ(map.LookUp(99), "my_annotation");
  EXPECT_EQ(map.LookUpRoctxRange(99), "my_roctx_label");

  EXPECT_EQ(map.LookUpRoctxRange(100), "");

  map.Reset(1024);
  EXPECT_EQ(map.LookUpRoctxRange(99), "");
}

TEST(AnnotationMapTest, RoctxRangeEmptyWhenNotProvided) {
  AnnotationMap map;
  map.Reset(1024);
  map.Add(42, "some_op", {}, {});
  EXPECT_EQ(map.LookUp(42), "some_op");
  EXPECT_EQ(map.LookUpRoctxRange(42), "");
}

// Add() stores the roctx_range even when the annotation is empty, so that
// standalone ROCTX annotations (no XLA AnnotationStack text) still produce
// kNVTXRange on kernel events.
TEST(AnnotationMapTest, StoresRoctxRangeWhenAnnotationEmpty) {
  AnnotationMap map;
  map.Reset(1024);
  map.Add(77, /*annotation=*/"", "roctx_only_label", {});
  EXPECT_EQ(map.LookUp(77), "")
      << "correlation_map should not have an entry when annotation is empty";
  EXPECT_EQ(map.LookUpRoctxRange(77), "roctx_only_label")
      << "roctx_range_map must store the label even with no annotation";
}

// PCI buses of the 8 GPUs of an MI355X machine, in SDK order.
constexpr uint32_t kGpuBus[] = {0x05, 0x15, 0x65, 0x75, 0x85, 0x95, 0xe5, 0xf5};

PciAddress Bus(uint32_t bus) { return {0, bus, 0, 0}; }

// The fields of rocprofiler_agent_v0_t that MatchAgentsToHipDevices reads.
struct FakeAgent {
  uint32_t domain = 0;
  uint32_t location_id = 0;

  bool operator==(const FakeAgent&) const = default;
};

std::vector<FakeAgent> AgentsAt(absl::Span<const uint32_t> buses) {
  std::vector<FakeAgent> agents;
  for (uint32_t bus : buses) {
    agents.push_back({0, bus << 8});
  }
  return agents;
}

std::vector<PciAddress> HipAt(absl::Span<const uint32_t> buses) {
  std::vector<PciAddress> hip;
  for (uint32_t bus : buses) {
    hip.push_back(Bus(bus));
  }
  return hip;
}

TEST(ParsePciBusIdTest, ParsesHipFormat) {
  EXPECT_THAT(ParsePciBusId("0000:05:00.0"), IsOkAndHolds(Bus(0x05)));
  EXPECT_THAT(ParsePciBusId("0000:E5:1F.7"),
              IsOkAndHolds(PciAddress{0, 0xe5, 0x1f, 7}));
  EXPECT_THAT(ParsePciBusId("10000:01:00.0"),
              IsOkAndHolds(PciAddress{0x10000, 0x01, 0, 0}));
}

TEST(ParsePciBusIdTest, RejectsMalformedStrings) {
  static constexpr absl::string_view kMalformed[] = {
      absl::string_view(), "",
      "0000:05:00",        "0000:05.00.0",
      "0000:05:00.0.0",    "0000:05:00:0",
      "0000:05:00.0:0",    "0000:05:zz.0",
      "0000::00.0",        "0x0:05:00.0",
      " 0000:05:00.0",     "+000:05:00.0",
      "0000:05:00:00.0"};
  for (absl::string_view bus_id : kMalformed) {
    EXPECT_THAT(ParsePciBusId(bus_id),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("not a PCI bus id")))
        << bus_id;
  }
}

TEST(PciAddressOfLocationTest, DecodesBusDeviceFunction) {
  // Every field at its widest, so no bit of any field is dropped.
  EXPECT_EQ(PciAddressOfLocation(1, 0xe5 << 8 | 0x1f << 3 | 0x7),
            (PciAddress{1, 0xe5, 0x1f, 0x7}));
}

TEST(PciAddressOfLocationTest, IgnoresBitsAboveTheBus) {
  // rocm_smi documents a partition number in bits [31:28]. HIP and the SDK
  // drop it, so the agent must too or it never matches.
  EXPECT_EQ(PciAddressOfLocation(0, 3u << 28 | 0x65 << 8), Bus(0x65));
}

TEST(MatchAgentsToHipDevicesTest, KeepsSdkOrderWithoutMasks) {
  EXPECT_THAT(MatchAgentsToHipDevices(AgentsAt(kGpuBus), HipAt(kGpuBus)),
              IsOkAndHolds(AgentsAt(kGpuBus)));
}

TEST(MatchAgentsToHipDevicesTest, FollowsHipOrderUnderVisibilityMasks) {
  // HIP_VISIBLE_DEVICES=2,0 or ROCR_VISIBLE_DEVICES=2,0: HIP numbers its two
  // devices in mask order, and the agents of the hidden GPUs are left out.
  EXPECT_THAT(MatchAgentsToHipDevices(AgentsAt(kGpuBus),
                                      HipAt({kGpuBus[2], kGpuBus[0]})),
              IsOkAndHolds(AgentsAt({kGpuBus[2], kGpuBus[0]})));
}

TEST(MatchAgentsToHipDevicesTest, NoHipDevicesMatchNoAgents) {
  EXPECT_THAT(MatchAgentsToHipDevices(AgentsAt(kGpuBus), {}),
              IsOkAndHolds(IsEmpty()));
}

TEST(MatchAgentsToHipDevicesTest, FailsForHipDeviceWithoutAgent) {
  // Skipping device 1 would put device 2's rows on GPU:1.
  EXPECT_THAT(
      MatchAgentsToHipDevices(AgentsAt({kGpuBus[0], kGpuBus[1], kGpuBus[2]}),
                              HipAt({kGpuBus[0], 0x42, kGpuBus[1]})),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("HIP device 1 at PCI address 0000:42:00.0")));
}

TEST(MatchAgentsToHipDevicesTest, NeverMatchesAcrossPciDomains) {
  EXPECT_THAT(
      MatchAgentsToHipDevices(AgentsAt({0x05}), {PciAddress{1, 0x05, 0, 0}}),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("HIP device 0 at PCI address 0001:05:00.0")));
}

TEST(MatchAgentsToHipDevicesTest, FailsForTwoAgentsAtOneAddress) {
  // Partitions of one GPU share its address on older kernels. Nothing tells
  // the two agents at bus 0x05 apart.
  EXPECT_THAT(
      MatchAgentsToHipDevices(AgentsAt({0x05, 0x05}), HipAt({0x05, 0x15})),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("HIP device 0")));
}

TEST(MatchAgentsToHipDevicesTest, FailsForTwoHipDevicesAtOneAddress) {
  // Both would take the one agent, so device 1's rows would land on GPU:0.
  EXPECT_THAT(
      MatchAgentsToHipDevices(AgentsAt({0x05, 0x15}), HipAt({0x05, 0x05})),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("HIP device 0")));
}

}  // namespace
}  // namespace profiler
}  // namespace xla
