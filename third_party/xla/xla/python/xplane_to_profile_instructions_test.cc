/* Copyright 2020 The OpenXLA Authors.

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

#include "xla/python/xplane_to_profile_instructions.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/profiler/gpu/gpu_kernel_launch.pb.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_profiling_utils.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/profiler/convert/xla_op_utils.h"
#include "xla/tsl/profiler/rpc/client/save_profile.h"
#include "xla/tsl/profiler/utils/file_system_utils.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "tsl/profiler/protobuf/profiled_instructions.pb.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace xla {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using tensorflow::profiler::XSpace;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::Property;
using ::testing::UnorderedElementsAre;
using InstructionCost =
    tensorflow::profiler::ProfiledInstructionsProto::InstructionCost;
using tsl::profiler::GetStatTypeStr;
using tsl::profiler::GpuPlaneName;
using tsl::profiler::kHostThreadsPlaneName;
using tsl::profiler::kMetadataPlaneName;
using tsl::profiler::StatType;
using tsl::profiler::XEventBuilder;
using tsl::profiler::XLineBuilder;
using tsl::profiler::XPlaneBuilder;
using ::xla::profiler::GpuInstructionKernelsProto;

std::atomic<int64_t> next_unique_id;
int64_t GetUniqueId() { return next_unique_id.fetch_add(1); }

void CreateXSpace(XSpace* space, int first_device_latency,
                  int second_device_latency) {
  XPlaneBuilder host_plane(space->add_planes());
  host_plane.SetName(kHostThreadsPlaneName);
  XLineBuilder thread1 = host_plane.GetOrCreateLine(10);
  thread1.SetName("thread1");
  XEventBuilder event1 =
      thread1.AddEvent(*host_plane.GetOrCreateEventMetadata("event1"));
  event1.SetTimestampNs(150000);
  event1.SetDurationNs(10000);
  event1.AddStatValue(*host_plane.GetOrCreateStatMetadata("tf_op"),
                      *host_plane.GetOrCreateStatMetadata("Relu"));
  XLineBuilder thread2 = host_plane.GetOrCreateLine(20);
  thread2.SetName("thread2");
  XEventBuilder event2 =
      thread2.AddEvent(*host_plane.GetOrCreateEventMetadata("event2"));
  event2.SetTimestampNs(160000);
  event2.SetDurationNs(10000);
  event2.AddStatValue(*host_plane.GetOrCreateStatMetadata("tf_op"),
                      *host_plane.GetOrCreateStatMetadata("Conv2D"));

  int64_t program_id = 1;
  XPlaneBuilder device_plane(space->add_planes());
  device_plane.SetName(GpuPlaneName(0));
  device_plane.SetId(0);
  XLineBuilder stream1 = device_plane.GetOrCreateLine(30);
  stream1.SetName("gpu stream 1");
  XEventBuilder event3 =
      stream1.AddEvent(*device_plane.GetOrCreateEventMetadata("kernel1"));
  event3.SetTimestampNs(180000);
  event3.SetDurationNs(first_device_latency);
  event3.AddStatValue(
      *device_plane.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kHloOp)),
      *device_plane.GetOrCreateStatMetadata("custom-call"));
  event3.AddStatValue(*device_plane.GetOrCreateStatMetadata(
                          GetStatTypeStr(StatType::kHloModule)),
                      *device_plane.GetOrCreateStatMetadata("test_module"));
  event3.AddStatValue(*device_plane.GetOrCreateStatMetadata(
                          GetStatTypeStr(StatType::kProgramId)),
                      program_id);
  event3.AddStatValue(*device_plane.GetOrCreateStatMetadata(
                          GetStatTypeStr(StatType::kScopeRangeId)),
                      GetUniqueId());
  XPlaneBuilder device_plane_2(space->add_planes());
  device_plane_2.SetName(GpuPlaneName(1));
  device_plane_2.SetId(0);
  XLineBuilder stream2 = device_plane.GetOrCreateLine(30);
  stream2.SetName("gpu stream 1");
  // model second_device_latency as being made up of two kernels back to back
  int64_t scope_range_id = GetUniqueId();
  const int kNumKernels = 2;
  for (int i = 0; i < kNumKernels; ++i) {
    XEventBuilder event5 =
        stream1.AddEvent(*device_plane.GetOrCreateEventMetadata("kernel1"));
    event5.SetTimestampNs(180000 + i * second_device_latency / kNumKernels);
    event5.SetDurationNs(second_device_latency / kNumKernels);
    event5.AddStatValue(
        *device_plane.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kHloOp)),
        *device_plane.GetOrCreateStatMetadata("custom-call"));
    event5.AddStatValue(*device_plane.GetOrCreateStatMetadata(
                            GetStatTypeStr(StatType::kHloModule)),
                        *device_plane.GetOrCreateStatMetadata("test_module"));
    event5.AddStatValue(*device_plane.GetOrCreateStatMetadata(
                            GetStatTypeStr(StatType::kProgramId)),
                        program_id);
    event5.AddStatValue(*device_plane.GetOrCreateStatMetadata(
                            GetStatTypeStr(StatType::kScopeRangeId)),
                        scope_range_id);
  }
}

// Adds the module `hlo_text` to the metadata plane as the module of
// `program_id`, tagged with its fingerprint as the GPU compiler tags modules
// before scheduling them. Returns that fingerprint.
absl::StatusOr<std::string> AddModuleWithFingerprint(
    XPlaneBuilder& metadata_plane, absl::string_view hlo_text,
    int64_t program_id) {
  xla::HloModuleConfig config;
  auto module = std::make_unique<VerifiedHloModule>(
      "test_module", config, /*verifier_layout_sensitive=*/false,
      /*allow_mixed_precision_in_hlo_verifier=*/true,
      ShapeUtil::ByteSizeOfElements);
  ABSL_RETURN_IF_ERROR(module->ParseHloStringAndVerifyModule(hlo_text));
  std::string fingerprint = TagWithFingerprint(
      module.get(), HloModuleFingerprintStage::kBeforeScheduling);
  xla::HloModuleProto hlo_module_proto = module->ToProto();
  hlo_module_proto.set_id(program_id);
  xla::HloProto hlo_proto;
  *hlo_proto.mutable_hlo_module() = hlo_module_proto;
  tsl::profiler::XEventMetadata* event_metadata =
      metadata_plane.GetOrCreateEventMetadata(program_id);
  event_metadata->set_name(tsl::profiler::HloModuleNameWithProgramId(
      hlo_proto.hlo_module().name(), program_id));
  tsl::profiler::XStatsBuilder<tsl::profiler::XEventMetadata> event_stats(
      event_metadata, &metadata_plane);
  auto* hlo_proto_stat = metadata_plane.GetOrCreateStatMetadata(
      GetStatTypeStr(tsl::profiler::StatType::kHloProto));
  event_stats.AddStatValue(*hlo_proto_stat, hlo_proto);
  return fingerprint;
}

// Adds a module tagged with its fingerprint and returns that fingerprint.
absl::StatusOr<std::string> CreateXSpaceWithFingerprint(
    XSpace* space, int first_device_latency, int second_device_latency) {
  XPlaneBuilder metadata_plane(space->add_planes());
  metadata_plane.SetName(kMetadataPlaneName);
  constexpr absl::string_view kHloText = R"(
  HloModule test_module
  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY ar {
    p0 = f32[32] parameter(0)
    p1 = f32[32, 32] parameter(1)
    p2 = f32[32, 32] parameter(2)
    p3 = f32[32] parameter(3)

    dot0 = f32[32,32]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm"
    dot1 = f32[32,32]{1,0} custom-call(dot0, p2), custom_call_target="__cublas$gemm"
    dot2 = f32[32,32]{1,0} custom-call(dot1, p2), custom_call_target="__cublas$gemm"
    dot3 = f32[32,32]{1,0} custom-call(dot2, p2), custom_call_target="__cublas$gemm"
    dot4 = f32[32,32]{1,0} custom-call(dot3, p2), custom_call_target="__cublas$gemm"
    dot5 = f32[32,32]{1,0} custom-call(dot4, p2), custom_call_target="__cublas$gemm"
    dot6 = f32[32,32]{1,0} custom-call(dot5, p2), custom_call_target="__cublas$gemm"

    ar-start = f32[32] all-reduce-start(p0), to_apply=apply_op
    ar-done = f32[32] all-reduce-done(ar-start)

    %ag-start = (f32[32], f32[64]) all-gather-start(p3), dimensions={0}
    %ag-done = f32[64] all-gather-done(%ag-start)

    add0 = f32[32,32] add(dot0, dot1)
    add1 = f32[32,32] add(add0, dot2)
    add2 = f32[32,32] add(add1, dot3)
    add3 = f32[32,32] add(add2, dot4)
    add4 = f32[32,32] add(add3, dot5)
    add5 = f32[32,32] add(add4, dot6)

    ROOT t = (f32[32], f32[64], f32[32,32]) tuple(ar-done, %ag-done, add5)
  })";

  ABSL_ASSIGN_OR_RETURN(
      std::string fingerprint,
      AddModuleWithFingerprint(metadata_plane, kHloText, /*program_id=*/1));
  CreateXSpace(space, first_device_latency, second_device_latency);
  return fingerprint;
}

TEST(XplaneToProfiledInstructionsProtoTest,
     ConvertXplaneUnderLogdirToProfiledInstructionsProto) {
  tensorflow::profiler::ProfiledInstructionsProto profile_proto;
  std::string logdir = testing::TempDir() + "/logdir";
  std::string run = tsl::profiler::GetCurrentTimeStampAsString();
  const std::string path = tsl::profiler::ProfilerJoinPath(logdir, run);

  XSpace xspace_first_host;
  CreateXSpace(&xspace_first_host, 10000, 10000);
  auto status =
      tsl::profiler::SaveXSpace(logdir, run, "host_0", xspace_first_host);
  EXPECT_TRUE(status.ok());

  XSpace xspace_2nd_host;
  CreateXSpace(&xspace_2nd_host, 15000, 5000);
  status = tsl::profiler::SaveXSpace(logdir, run, "host_1", xspace_2nd_host);
  EXPECT_TRUE(status.ok());

  EXPECT_TRUE(
      ConvertXplaneUnderLogdirToProfiledInstructionsProto(path, &profile_proto)
          .ok());
  EXPECT_EQ(profile_proto.costs_size(), 1);
  EXPECT_EQ(profile_proto.costs(0).cost_us(), 10);
  EXPECT_EQ(profile_proto.costs(0).name(), "custom-call");
}

TEST(XplaneToProfiledInstructionsProtoTest,
     ConvertXplaneUnderLogdirToProfiledInstructionsProtoWithFingerprint) {
  tensorflow::profiler::ProfiledInstructionsProto profile_proto;
  std::string logdir = testing::TempDir() + "/logdir";
  std::string run = tsl::profiler::GetCurrentTimeStampAsString();
  const std::string path = tsl::profiler::ProfilerJoinPath(logdir, run);

  XSpace xspace_first_host;
  ASSERT_OK_AND_ASSIGN(
      std::string fingerprint,
      CreateXSpaceWithFingerprint(&xspace_first_host, 10000, 10000));
  auto status =
      tsl::profiler::SaveXSpace(logdir, run, "host_0", xspace_first_host);
  EXPECT_TRUE(status.ok());

  XSpace xspace_2nd_host;
  ASSERT_OK(CreateXSpaceWithFingerprint(&xspace_2nd_host, 15000, 5000));
  status = tsl::profiler::SaveXSpace(logdir, run, "host_1", xspace_2nd_host);
  EXPECT_TRUE(status.ok());

  EXPECT_TRUE(
      ConvertXplaneUnderLogdirToProfiledInstructionsProto(path, &profile_proto)
          .ok());
  EXPECT_EQ(profile_proto.costs_size(), 1);
  EXPECT_EQ(profile_proto.costs(0).cost_us(), 10);
  EXPECT_EQ(profile_proto.costs(0).name(),
            FingerprintedCostName(fingerprint, "custom-call"));
}

TEST(XplaneToProfiledInstructionsProtoTest,
     ConvertXplaneToProfiledInstructionsProto) {
  tensorflow::profiler::ProfiledInstructionsProto profile_proto;

  XSpace xspace_a;
  CreateXSpace(&xspace_a, 10000, 10000);

  XSpace xspace_b;
  CreateXSpace(&xspace_b, 15000, 5000);

  EXPECT_TRUE(ConvertXplaneToProfiledInstructionsProto({xspace_a, xspace_b},
                                                       &profile_proto)
                  .ok());
  EXPECT_EQ(profile_proto.costs_size(), 1);
  EXPECT_EQ(profile_proto.costs(0).cost_us(), 10);
  EXPECT_EQ(profile_proto.costs(0).name(), "custom-call");
}

TEST(XplaneToProfiledInstructionsProtoTest,
     ConvertXplaneToProfiledInstructionsProtoWithFingerprint) {
  tensorflow::profiler::ProfiledInstructionsProto profile_proto;

  XSpace xspace_a;
  ASSERT_OK_AND_ASSIGN(std::string fingerprint,
                       CreateXSpaceWithFingerprint(&xspace_a, 10000, 10000));

  XSpace xspace_b;
  ASSERT_OK(CreateXSpaceWithFingerprint(&xspace_b, 15000, 5000));

  EXPECT_TRUE(ConvertXplaneToProfiledInstructionsProto({xspace_a, xspace_b},
                                                       &profile_proto)
                  .ok());
  EXPECT_EQ(profile_proto.costs_size(), 1);
  EXPECT_EQ(profile_proto.costs(0).cost_us(), 10);
  EXPECT_EQ(profile_proto.costs(0).name(),
            FingerprintedCostName(fingerprint, "custom-call"));
}

TEST(XplaneToProfiledInstructionsProtoTest,
     RequireFingerprintsFailsForModuleWithoutFingerprint) {
  tensorflow::profiler::ProfiledInstructionsProto profile_proto;
  XSpace xspace;
  CreateXSpace(&xspace, 10000, 10000);
  EXPECT_THAT(ConvertXplaneToProfiledInstructionsProto(
                  {xspace}, &profile_proto, /*require_fingerprints=*/true),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("test_module(1)")));
}

TEST(XplaneToProfiledInstructionsProtoTest,
     RequireFingerprintsSucceedsForModuleWithFingerprint) {
  tensorflow::profiler::ProfiledInstructionsProto profile_proto;
  XSpace xspace;
  ASSERT_OK_AND_ASSIGN(std::string fingerprint,
                       CreateXSpaceWithFingerprint(&xspace, 10000, 10000));
  EXPECT_THAT(ConvertXplaneToProfiledInstructionsProto(
                  {xspace}, &profile_proto, /*require_fingerprints=*/true),
              IsOk());
  EXPECT_EQ(profile_proto.costs_size(), 1);
  EXPECT_EQ(profile_proto.costs(0).name(),
            FingerprintedCostName(fingerprint, "custom-call"));
}

TEST(XplaneToProfiledInstructionsProtoTest,
     ConvertXplaneToProfiledInstructionsProtoKeepsModulesApart) {
  // Two modules with the same name and instruction names, as when a function
  // is compiled for two input shapes, whose instructions take different times.
  XSpace xspace;
  XPlaneBuilder metadata_plane(xspace.add_planes());
  metadata_plane.SetName(kMetadataPlaneName);
  ASSERT_OK_AND_ASSIGN(std::string fingerprint_a,
                       AddModuleWithFingerprint(metadata_plane, R"(
  HloModule test_module
  ENTRY e {
    p0 = f32[32,32] parameter(0)
    ROOT dot0 = f32[32,32]{1,0} custom-call(p0, p0), custom_call_target="__cublas$gemm"
  })",
                                                /*program_id=*/1));
  ASSERT_OK_AND_ASSIGN(std::string fingerprint_b,
                       AddModuleWithFingerprint(metadata_plane, R"(
  HloModule test_module
  ENTRY e {
    p0 = f32[64,64] parameter(0)
    ROOT dot0 = f32[64,64]{1,0} custom-call(p0, p0), custom_call_target="__cublas$gemm"
  })",
                                                /*program_id=*/2));
  ASSERT_NE(fingerprint_a, fingerprint_b);

  XPlaneBuilder device_plane(xspace.add_planes());
  device_plane.SetName(GpuPlaneName(0));
  device_plane.SetId(0);
  XLineBuilder stream = device_plane.GetOrCreateLine(30);
  stream.SetName("gpu stream 1");
  int64_t timestamp_ns = 100000;
  for (auto [program_id, latency_ns] :
       {std::pair<int64_t, int64_t>{1, 10000},
        std::pair<int64_t, int64_t>{2, 30000}}) {
    XEventBuilder event =
        stream.AddEvent(*device_plane.GetOrCreateEventMetadata("kernel1"));
    event.SetTimestampNs(timestamp_ns);
    event.SetDurationNs(latency_ns);
    timestamp_ns += latency_ns;
    event.AddStatValue(
        *device_plane.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kHloOp)),
        *device_plane.GetOrCreateStatMetadata("custom-call"));
    event.AddStatValue(*device_plane.GetOrCreateStatMetadata(
                           GetStatTypeStr(StatType::kHloModule)),
                       *device_plane.GetOrCreateStatMetadata("test_module"));
    event.AddStatValue(*device_plane.GetOrCreateStatMetadata(
                           GetStatTypeStr(StatType::kProgramId)),
                       program_id);
    event.AddStatValue(*device_plane.GetOrCreateStatMetadata(
                           GetStatTypeStr(StatType::kScopeRangeId)),
                       GetUniqueId());
  }

  tensorflow::profiler::ProfiledInstructionsProto profile_proto;
  ASSERT_TRUE(
      ConvertXplaneToProfiledInstructionsProto({xspace}, &profile_proto).ok());
  auto cost = [](absl::string_view name, double cost_us) {
    return AllOf(Property(&InstructionCost::name, name),
                 Property(&InstructionCost::cost_us, cost_us));
  };
  EXPECT_THAT(
      profile_proto.costs(),
      UnorderedElementsAre(
          cost(FingerprintedCostName(fingerprint_a, "custom-call"), 10),
          cost(FingerprintedCostName(fingerprint_b, "custom-call"), 30)));
}

TEST(XplaneToProfiledInstructionsProtoTest, UsesSchedulingNames) {
  // The profiled instruction was created after scheduling from one that the
  // scheduler saw under another name, e.g. a synchronous collective converted
  // from an asynchronous one, and its metadata carries that name.
  XSpace xspace;
  XPlaneBuilder metadata_plane(xspace.add_planes());
  metadata_plane.SetName(kMetadataPlaneName);
  xla::HloProto hlo_proto;
  xla::HloModuleProto* module = hlo_proto.mutable_hlo_module();
  module->set_name("test_module");
  module->set_id(1);
  xla::HloInstructionProto* instruction =
      module->add_computations()->add_instructions();
  instruction->set_name("custom-call");
  instruction->mutable_metadata()->set_scheduling_name("custom-call-start");
  const int64_t program_id = 1;
  tsl::profiler::XEventMetadata* event_metadata =
      metadata_plane.GetOrCreateEventMetadata(program_id);
  event_metadata->set_name(
      tsl::profiler::HloModuleNameWithProgramId(module->name(), program_id));
  tsl::profiler::XStatsBuilder<tsl::profiler::XEventMetadata> event_stats(
      event_metadata, &metadata_plane);
  event_stats.AddStatValue(
      *metadata_plane.GetOrCreateStatMetadata(
          GetStatTypeStr(tsl::profiler::StatType::kHloProto)),
      hlo_proto);
  CreateXSpace(&xspace, 10000, 10000);

  tensorflow::profiler::ProfiledInstructionsProto profile_proto;
  EXPECT_TRUE(
      ConvertXplaneToProfiledInstructionsProto({xspace}, &profile_proto).ok());
  ASSERT_EQ(profile_proto.costs_size(), 1);
  EXPECT_EQ(profile_proto.costs(0).name(), "custom-call-start");
  EXPECT_EQ(profile_proto.costs(0).cost_us(), 10);
}

// Adds a device event of `hlo_op` running `kernel`, with a `kernel_details`
// stat if given, as the GPU tracers attach it to kernel events.
void AddDeviceEvent(XPlaneBuilder& plane, XLineBuilder& line,
                    absl::string_view hlo_op, absl::string_view kernel,
                    int64_t scope_range_id, int64_t timestamp_ns,
                    int64_t duration_ns,
                    std::optional<absl::string_view> kernel_details) {
  XEventBuilder event = line.AddEvent(*plane.GetOrCreateEventMetadata(kernel));
  event.SetTimestampNs(timestamp_ns);
  event.SetDurationNs(duration_ns);
  event.AddStatValue(
      *plane.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kHloOp)),
      *plane.GetOrCreateStatMetadata(hlo_op));
  event.AddStatValue(
      *plane.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kHloModule)),
      *plane.GetOrCreateStatMetadata("test_module"));
  event.AddStatValue(
      *plane.GetOrCreateStatMetadata(GetStatTypeStr(StatType::kScopeRangeId)),
      scope_range_id);
  if (kernel_details.has_value()) {
    event.AddStatValue(*plane.GetOrCreateStatMetadata(
                           GetStatTypeStr(StatType::kKernelDetails)),
                       *plane.GetOrCreateStatMetadata(*kernel_details));
  }
}

absl::flat_hash_map<std::string, InstructionCost> CostsByName(
    const tensorflow::profiler::ProfiledInstructionsProto& profile) {
  absl::flat_hash_map<std::string, InstructionCost> costs;
  for (const InstructionCost& cost : profile.costs()) {
    costs[cost.name()] = cost;
  }
  return costs;
}

// Returns the GPU kernels packed into `cost`, if any.
std::optional<GpuInstructionKernelsProto> KernelsOf(
    const InstructionCost& cost) {
  GpuInstructionKernelsProto kernels;
  if (!cost.has_platform_specific_info() ||
      !cost.platform_specific_info().UnpackTo(&kernels)) {
    return std::nullopt;
  }
  return kernels;
}

TEST(XplaneToProfiledInstructionsProtoTest, RecordsKernelLaunches) {
  XSpace xspace;
  XPlaneBuilder device_plane(xspace.add_planes());
  device_plane.SetName(GpuPlaneName(0));
  XLineBuilder stream = device_plane.GetOrCreateLine(30);
  stream.SetName("gpu stream 1");
  XLineBuilder other_stream = device_plane.GetOrCreateLine(31);
  other_stream.SetName("gpu stream 2");

  // A GEMM that runs twice, for 10 and 30 us.
  constexpr absl::string_view kGemmDetails =
      "regs:255 static_shared:0 dynamic_shared:213240 grid:128,1,1 "
      "block:256,1,1 occ_pct:12.5";
  AddDeviceEvent(device_plane, stream, "gemm", "nvjet", GetUniqueId(), 100000,
                 10000, kGemmDetails);
  AddDeviceEvent(device_plane, stream, "gemm", "nvjet", GetUniqueId(), 150000,
                 30000, kGemmDetails);
  // An instruction that launches a wide kernel and then, on a stream that is
  // visited earlier, a reduction kernel twice.
  int64_t fusion_scope = GetUniqueId();
  constexpr absl::string_view kReduceDetails =
      "regs:32 static_shared:16 dynamic_shared:0 grid:1,1,1 block:128,1,1 "
      "occ_pct:100";
  AddDeviceEvent(device_plane, other_stream, "fusion", "wide", fusion_scope,
                 196000, 3000,
                 "regs:45 static_shared:0 dynamic_shared:0 grid:64,32,2 "
                 "block:128,1,1 occ_pct:62.5");
  AddDeviceEvent(device_plane, stream, "fusion", "reduce", fusion_scope, 200000,
                 1000, kReduceDetails);
  AddDeviceEvent(device_plane, stream, "fusion", "reduce", fusion_scope, 206000,
                 2000, kReduceDetails);
  // A memcpy launches no kernel.
  AddDeviceEvent(device_plane, stream, "copy", "MemcpyD2D", GetUniqueId(),
                 300000, 1000, std::nullopt);
  // Unparseable details are ignored rather than recorded as zeros.
  AddDeviceEvent(device_plane, stream, "broken", "k", GetUniqueId(), 400000,
                 1000, "regs:16 grid:abc block:1,1,1");
  // So are the parsed kernels of an instruction that also launched one with
  // unparseable details, since the list would be incomplete.
  int64_t partial_scope = GetUniqueId();
  AddDeviceEvent(device_plane, stream, "partial", "nvjet", partial_scope,
                 500000, 1000, kGemmDetails);
  AddDeviceEvent(device_plane, stream, "partial", "k", partial_scope, 502000,
                 1000, "regs:16 grid:0,1,1 block:1,1,1");

  tensorflow::profiler::ProfiledInstructionsProto profile_proto;
  ASSERT_THAT(
      ConvertXplaneToProfiledInstructionsProto({xspace}, &profile_proto),
      IsOk());
  absl::flat_hash_map<std::string, InstructionCost> costs =
      CostsByName(profile_proto);
  ASSERT_EQ(costs.size(), 5);

  std::optional<GpuInstructionKernelsProto> gemm = KernelsOf(costs["gemm"]);
  ASSERT_TRUE(gemm.has_value());
  ASSERT_EQ(gemm->kernels_size(), 1);
  EXPECT_EQ(gemm->kernels(0).kernel_name(), "nvjet");
  EXPECT_EQ(gemm->kernels(0).duration_us(), 20);
  EXPECT_EQ(gemm->kernels(0).num_blocks(), 128);
  EXPECT_EQ(gemm->kernels(0).registers_per_thread(), 255);

  std::optional<GpuInstructionKernelsProto> fusion = KernelsOf(costs["fusion"]);
  ASSERT_TRUE(fusion.has_value());
  ASSERT_EQ(fusion->kernels_size(), 2);
  EXPECT_EQ(fusion->kernels(0).kernel_name(), "wide");
  EXPECT_EQ(fusion->kernels(0).duration_us(), 3);
  EXPECT_EQ(fusion->kernels(0).num_blocks(), 64 * 32 * 2);
  EXPECT_EQ(fusion->kernels(0).registers_per_thread(), 45);
  // Both launches of the reduction, summed.
  EXPECT_EQ(fusion->kernels(1).kernel_name(), "reduce");
  EXPECT_EQ(fusion->kernels(1).duration_us(), 3);
  EXPECT_EQ(fusion->kernels(1).num_blocks(), 1);

  // The profile records kernel details, so an instruction without kernels
  // launched none.
  std::optional<GpuInstructionKernelsProto> copy = KernelsOf(costs["copy"]);
  ASSERT_TRUE(copy.has_value());
  EXPECT_EQ(copy->kernels_size(), 0);
  // Unknown rather than none or incomplete.
  EXPECT_FALSE(costs["broken"].has_platform_specific_info());
  EXPECT_FALSE(costs["partial"].has_platform_specific_info());
}

TEST(XplaneToProfiledInstructionsProtoTest,
     RecordsNoKernelsWithoutKernelDetails) {
  XSpace xspace;
  XPlaneBuilder device_plane(xspace.add_planes());
  device_plane.SetName(GpuPlaneName(0));
  XLineBuilder stream = device_plane.GetOrCreateLine(30);
  stream.SetName("gpu stream 1");
  // A profile made before kernel details were recorded.
  AddDeviceEvent(device_plane, stream, "gemm", "nvjet", GetUniqueId(), 100000,
                 10000, std::nullopt);
  AddDeviceEvent(device_plane, stream, "copy", "MemcpyD2D", GetUniqueId(),
                 200000, 1000, std::nullopt);

  tensorflow::profiler::ProfiledInstructionsProto profile_proto;
  ASSERT_THAT(
      ConvertXplaneToProfiledInstructionsProto({xspace}, &profile_proto),
      IsOk());
  ASSERT_EQ(profile_proto.costs_size(), 2);
  for (const InstructionCost& cost : profile_proto.costs()) {
    EXPECT_FALSE(cost.has_platform_specific_info()) << cost.name();
  }
}

TEST(XplaneToProfiledInstructionsProtoTest,
     RecordsNoKernelsIfAHostLacksKernelDetails) {
  constexpr absl::string_view kDetails =
      "regs:32 static_shared:0 dynamic_shared:0 grid:1,1,1 block:128,1,1 "
      "occ_pct:100";
  // Returns a host's profile in which "gemm" runs `kernel` for 10 us, and
  // "copy" launches no kernel.
  auto host = [&](std::optional<absl::string_view> details) {
    XSpace xspace;
    XPlaneBuilder device_plane(xspace.add_planes());
    device_plane.SetName(GpuPlaneName(0));
    XLineBuilder stream = device_plane.GetOrCreateLine(30);
    stream.SetName("gpu stream 1");
    AddDeviceEvent(device_plane, stream, "gemm", "nvjet", GetUniqueId(), 100000,
                   10000, details);
    AddDeviceEvent(device_plane, stream, "copy", "MemcpyD2D", GetUniqueId(),
                   200000, 1000, std::nullopt);
    return xspace;
  };

  // With a host that does not record kernel details, the kernels of its
  // executions are unknown rather than none.
  tensorflow::profiler::ProfiledInstructionsProto mixed;
  ASSERT_THAT(ConvertXplaneToProfiledInstructionsProto(
                  {host(kDetails), host(std::nullopt)}, &mixed),
              IsOk());
  ASSERT_EQ(mixed.costs_size(), 2);
  for (const InstructionCost& cost : mixed.costs()) {
    EXPECT_FALSE(cost.has_platform_specific_info()) << cost.name();
  }

  // With all hosts recording them, they are kept.
  tensorflow::profiler::ProfiledInstructionsProto recorded;
  ASSERT_THAT(ConvertXplaneToProfiledInstructionsProto(
                  {host(kDetails), host(kDetails)}, &recorded),
              IsOk());
  absl::flat_hash_map<std::string, InstructionCost> costs =
      CostsByName(recorded);
  std::optional<GpuInstructionKernelsProto> gemm = KernelsOf(costs["gemm"]);
  ASSERT_TRUE(gemm.has_value());
  ASSERT_EQ(gemm->kernels_size(), 1);
  EXPECT_EQ(gemm->kernels(0).duration_us(), 10);
  std::optional<GpuInstructionKernelsProto> copy = KernelsOf(costs["copy"]);
  ASSERT_TRUE(copy.has_value());
  EXPECT_EQ(copy->kernels_size(), 0);
}

TEST(XplaneToProfiledInstructionsProtoTest,
     KeepsKernelLaunchOrderAcrossOverlappingExecutions) {
  XSpace xspace;
  XPlaneBuilder device_plane(xspace.add_planes());
  device_plane.SetName(GpuPlaneName(0));
  XLineBuilder stream = device_plane.GetOrCreateLine(30);
  stream.SetName("gpu stream 1");
  XLineBuilder other_stream = device_plane.GetOrCreateLine(31);
  other_stream.SetName("gpu stream 2");

  constexpr absl::string_view kDetails =
      "regs:32 static_shared:0 dynamic_shared:0 grid:1,1,1 block:128,1,1 "
      "occ_pct:100";
  // One execution launches "a" and "c", and an overlapping one launches "b"
  // in between.
  int64_t first_scope = GetUniqueId();
  AddDeviceEvent(device_plane, stream, "fusion", "a", first_scope, 100000, 1000,
                 kDetails);
  AddDeviceEvent(device_plane, stream, "fusion", "c", first_scope, 300000, 1000,
                 kDetails);
  AddDeviceEvent(device_plane, other_stream, "fusion", "b", GetUniqueId(),
                 200000, 1000, kDetails);

  tensorflow::profiler::ProfiledInstructionsProto profile_proto;
  ASSERT_THAT(
      ConvertXplaneToProfiledInstructionsProto({xspace}, &profile_proto),
      IsOk());
  ASSERT_EQ(profile_proto.costs_size(), 1);
  std::optional<GpuInstructionKernelsProto> fusion =
      KernelsOf(profile_proto.costs(0));
  ASSERT_TRUE(fusion.has_value());
  ASSERT_EQ(fusion->kernels_size(), 3);
  EXPECT_EQ(fusion->kernels(0).kernel_name(), "a");
  EXPECT_EQ(fusion->kernels(1).kernel_name(), "b");
  EXPECT_EQ(fusion->kernels(2).kernel_name(), "c");
}

TEST(XplaneToProfiledInstructionsProtoTest,
     KeepsKernelLaunchOrderAcrossExecutions) {
  XSpace xspace;
  XPlaneBuilder device_plane(xspace.add_planes());
  device_plane.SetName(GpuPlaneName(0));
  XLineBuilder stream = device_plane.GetOrCreateLine(30);
  stream.SetName("gpu stream 1");

  constexpr absl::string_view kDetails =
      "regs:32 static_shared:0 dynamic_shared:0 grid:1,1,1 block:128,1,1 "
      "occ_pct:100";
  // The first execution launches "wide" and then "reduce"; later executions
  // launch only "reduce". With many later executions, visiting them in hash
  // map order would almost always record "reduce" first.
  int64_t first_scope = GetUniqueId();
  AddDeviceEvent(device_plane, stream, "fusion", "wide", first_scope, 100000,
                 1000, kDetails);
  AddDeviceEvent(device_plane, stream, "fusion", "reduce", first_scope, 102000,
                 1000, kDetails);
  for (int i = 1; i <= 16; ++i) {
    AddDeviceEvent(device_plane, stream, "fusion", "reduce", GetUniqueId(),
                   100000 + i * 10000, 1000, kDetails);
  }

  tensorflow::profiler::ProfiledInstructionsProto profile_proto;
  ASSERT_THAT(
      ConvertXplaneToProfiledInstructionsProto({xspace}, &profile_proto),
      IsOk());
  ASSERT_EQ(profile_proto.costs_size(), 1);
  std::optional<GpuInstructionKernelsProto> fusion =
      KernelsOf(profile_proto.costs(0));
  ASSERT_TRUE(fusion.has_value());
  ASSERT_EQ(fusion->kernels_size(), 2);
  EXPECT_EQ(fusion->kernels(0).kernel_name(), "wide");
  EXPECT_DOUBLE_EQ(fusion->kernels(0).duration_us(), 1.0 / 17);
  EXPECT_EQ(fusion->kernels(1).kernel_name(), "reduce");
  EXPECT_DOUBLE_EQ(fusion->kernels(1).duration_us(), 1);
}

}  // namespace
}  // namespace xla
