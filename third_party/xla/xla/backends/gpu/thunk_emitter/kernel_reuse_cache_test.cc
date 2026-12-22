/* Copyright 2024 The OpenXLA Authors.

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
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.pb.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/util/proto/parse_text_proto.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;

using KernelReuseTest = ::testing::Test;

TEST_F(KernelReuseTest, ExportAndLoadWork) {
  KernelReuseCache cache;
  EXPECT_TRUE(cache.IsEmpty());

  const std::string fingerprint = "fingerprint1";

  auto [promise, returned] = tsl::MakePromise<KernelReuseCache::Entry>();
  auto [future, was_cached] =
      cache.GetWithStatus(fingerprint, emitters::KernelArguments{{}},
                          [returned = &returned]() { return *returned; });
  EXPECT_FALSE(was_cached);

  const std::string kernel_name = "kernel_name1";
  EXPECT_FALSE(future.IsReady());
  promise.Set(KernelReuseCache::Entry{kernel_name});

  ASSERT_OK_AND_ASSIGN(const KernelReuseCache::Kernel& result, future.Await());
  EXPECT_EQ(result.spec.name(), kernel_name);
  EXPECT_FALSE(cache.IsEmpty());

  const CompilationCacheProto proto = cache.Export();
  cache.Clear();

  EXPECT_TRUE(cache.IsEmpty());

  EXPECT_THAT(proto, tsl::proto_testing::EquivToProto(R"pb(
                entries {
                  key: "kernel_name1"
                  value {
                    fingerprint: "fingerprint1"
                    launch_dimensions {
                      block_counts { coordinates { x: 1 y: 1 z: 1 } }
                      thread_counts_per_block { coordinates { x: 1 y: 1 z: 1 } }
                    }
                  }
                }
                compatibility_version: 4
              )pb"));

  EXPECT_OK(cache.Load(proto));
  EXPECT_FALSE(cache.IsEmpty());

  {
    auto [future, was_cached] = cache.GetWithStatus(
        fingerprint, emitters::KernelArguments{{}},
        []() { return absl::UnimplementedError("Should be cached"); });
    EXPECT_TRUE(was_cached);
    ASSERT_OK_AND_ASSIGN(const KernelReuseCache::Kernel& result,
                         future.Await());
    EXPECT_EQ(result.spec.name(), kernel_name);
  }
}

TEST_F(KernelReuseTest, ExportAndLoadPreserves3DLaunchAndClusterDims) {
  KernelReuseCache cache;
  const std::string fingerprint = "clustered_fp";
  const std::string kernel_name = "clustered_kernel";

  auto [future, was_cached] =
      cache.GetWithStatus(fingerprint, emitters::KernelArguments{{}}, [&]() {
        return KernelReuseCache::Entry{
            kernel_name,
            LaunchDimensions{se::BlockDim(8, 4, 2), se::ThreadDim(128, 2, 1),
                             se::ClusterDim(2, 2, 1)},
            /*shmem_bytes=*/64};
      });
  EXPECT_FALSE(was_cached);
  ASSERT_OK_AND_ASSIGN(const KernelReuseCache::Kernel& result, future.Await());
  EXPECT_EQ(result.spec.launch_dimensions().cluster_dims(),
            se::ClusterDim(2, 2, 1));

  const CompilationCacheProto proto = cache.Export();
  EXPECT_THAT(
      proto, tsl::proto_testing::EquivToProto(R"pb(
        entries {
          key: "clustered_kernel"
          value {
            fingerprint: "clustered_fp"
            launch_dimensions {
              block_counts { coordinates { x: 8 y: 4 z: 2 } }
              thread_counts_per_block { coordinates { x: 128 y: 2 z: 1 } }
              cluster_dims { coordinates { x: 2 y: 2 z: 1 } }
            }
            shmem_bytes: 64
          }
        }
        compatibility_version: 4
      )pb"));

  cache.Clear();
  EXPECT_OK(cache.Load(proto));

  auto [reloaded_future, reloaded_cached] = cache.GetWithStatus(
      fingerprint, emitters::KernelArguments{{}},
      []() { return absl::UnimplementedError("Should be cached"); });
  EXPECT_TRUE(reloaded_cached);
  ASSERT_OK_AND_ASSIGN(const KernelReuseCache::Kernel& reloaded,
                       reloaded_future.Await());
  EXPECT_EQ(reloaded.spec.launch_dimensions(),
            LaunchDimensions(se::BlockDim(8, 4, 2), se::ThreadDim(128, 2, 1),
                             se::ClusterDim(2, 2, 1)));
}

TEST_F(KernelReuseTest, UpdatingDiskKernelCacheWorks) {
  std::string cache_file_path;
  CHECK(tsl::Env::Default()->LocalTempFilename(&cache_file_path));
  {
    const CompilationCacheProto proto = [](std::string kernel_name) {
      KernelReuseCache cache;
      auto [result, was_cached] = cache.GetWithStatus(
          "fingerprint", emitters::KernelArguments{{}}, [&]() {
            KernelReuseCache::Entry entry;
            entry.kernel_name = kernel_name;
            entry.binary = std::make_shared<const std::vector<uint8_t>>(
                std::vector<uint8_t>{5, 6});
            return entry;
          });
      return cache.Export();
    }("k1");
    EXPECT_OK(
        UpdateDiskKernelCache(cache_file_path, /*do_append=*/false, proto));
  }
  {
    const CompilationCacheProto proto = [](std::string kernel_name) {
      KernelReuseCache cache;
      auto [result, was_cached] = cache.GetWithStatus(
          "fingerprint1", emitters::KernelArguments{{}}, [&]() {
            KernelReuseCache::Entry entry;
            entry.kernel_name = kernel_name;
            entry.binary = std::make_shared<const std::vector<uint8_t>>(
                std::vector<uint8_t>{7, 8});
            return entry;
          });
      return cache.Export();
    }("k2");
    EXPECT_OK(
        UpdateDiskKernelCache(cache_file_path, /*do_append=*/true, proto));
  }
  std::string serialized;
  EXPECT_OK(
      tsl::ReadFileToString(tsl::Env::Default(), cache_file_path, &serialized));
  CompilationCacheProto proto;
  EXPECT_TRUE(proto.ParseFromString(serialized));
  EXPECT_EQ(proto.entries_size(), 2);
}

TEST_F(KernelReuseTest, EntryRemainsValidAfterCacheClearAndDestruction) {
  auto [promise, returned] = tsl::MakePromise<KernelReuseCache::Entry>();
  tsl::Future<KernelReuseCache::Kernel> future;
  tsl::Future<KernelReuseCache::Kernel> cached_future;
  {
    KernelReuseCache cache;
    bool was_cached = false;
    std::tie(future, was_cached) =
        cache.GetWithStatus("fingerprint1", emitters::KernelArguments{{}},
                            [returned = std::move(returned)]() mutable {
                              return std::move(returned);
                            });
    EXPECT_FALSE(was_cached);

    std::tie(cached_future, was_cached) = cache.GetWithStatus(
        "fingerprint1", emitters::KernelArguments{{}},
        []() { return absl::UnimplementedError("Should be cached"); });
    EXPECT_TRUE(was_cached);

    cache.Clear();
  }
  {
    auto p = std::move(promise);
    KernelReuseCache::Entry expected;
    expected.kernel_name = "kernel_after_clear";
    expected.binary = std::make_shared<const std::vector<uint8_t>>(
        std::vector<uint8_t>{1, 2, 3});
    p.Set(std::move(expected));
  }

  ASSERT_OK_AND_ASSIGN(const KernelReuseCache::Kernel& result, future.Await());
  EXPECT_EQ(result.spec.name(), "kernel_after_clear");
  ASSERT_NE(result.binary, nullptr);
  EXPECT_THAT(*result.binary, testing::ElementsAre(1, 2, 3));

  ASSERT_OK_AND_ASSIGN(const KernelReuseCache::Kernel& cached_result,
                       cached_future.Await());
  EXPECT_EQ(cached_result.binary.get(), result.binary.get());
}

TEST_F(KernelReuseTest, DefaultConstructedEntryHasNonNullEmptyBinary) {
  KernelReuseCache::Entry entry{"empty_kernel"};
  ASSERT_NE(entry.binary, nullptr);
  EXPECT_TRUE(entry.binary->empty());
}

TEST_F(KernelReuseTest, MovingFromReturnedEntryDoesNotMutateCachedEntry) {
  KernelReuseCache cache;
  auto [first_future, first_cached] = cache.GetWithStatus(
      "fp", emitters::KernelArguments{{}},
      []() -> tsl::Future<KernelReuseCache::Entry> {
        KernelReuseCache::Entry entry;
        entry.kernel_name = "shared_kernel";
        entry.binary = std::make_shared<const std::vector<uint8_t>>(
            std::vector<uint8_t>{10, 20, 30});
        return entry;
      });
  EXPECT_FALSE(first_cached);

  // Simulate a consumer (like TritonFusion::Emit) copying Entry into a result
  // struct and then std::move'ing kernel_name and binary out of its copy.
  auto moved_future = first_future.Map([](KernelReuseCache::Kernel entry_copy) {
    std::string moved_name(entry_copy.spec.name());
    std::shared_ptr<const std::vector<uint8_t>> moved_binary =
        std::move(entry_copy.binary);
    return std::make_pair(std::move(moved_name), std::move(moved_binary));
  });
  ASSERT_OK_AND_ASSIGN(auto first_moved, moved_future.Await());
  EXPECT_EQ(first_moved.first, "shared_kernel");
  ASSERT_NE(first_moved.second, nullptr);

  // A subsequent cache hit must still see the intact kernel_name and share the
  // exact same underlying binary buffer.
  auto [second_future, second_cached] = cache.GetWithStatus(
      "fp", emitters::KernelArguments{{}},
      []() { return absl::UnimplementedError("Should be cached"); });
  EXPECT_TRUE(second_cached);
  ASSERT_OK_AND_ASSIGN(const KernelReuseCache::Kernel& second_result,
                       second_future.Await());
  EXPECT_EQ(second_result.spec.name(), "shared_kernel");
  EXPECT_EQ(second_result.binary.get(), first_moved.second.get());
}

MATCHER_P(HasKernelName, name, "") { return arg.spec.name() == name; }

KernelReuseCache::Entry MakeEntry(std::string name) {
  return KernelReuseCache::Entry{
      .kernel_name = std::move(name),
      .binary = std::make_shared<const std::vector<uint8_t>>(
          std::vector<uint8_t>{1, 2}),
  };
}

template <typename Cache, typename Gen>
std::pair<tsl::Future<KernelReuseCache::Kernel>, bool> GetKernel(Cache& cache,
                                                                 std::string fp,
                                                                 Gen&& gen) {
  return cache.GetWithStatus(std::move(fp), emitters::KernelArguments{{}},
                             std::forward<Gen>(gen));
}

tsl::Future<KernelReuseCache::Entry> UnexpectedCompile() {
  return absl::UnimplementedError("Unexpected compilation");
}

// Looks up `fp`; on a miss builds a kernel named `name`. Returns the name of
// the kernel used, so a cache hit returns the earlier compile's name.
absl::StatusOr<std::string> Compile(KernelCacheView view, std::string fp,
                                    std::string name) {
  return GetKernel(view, std::move(fp),
                   [&]() { return MakeEntry(std::move(name)); })
      .first
      .Map([](const KernelReuseCache::Kernel& k) {
        return std::string(k.spec.name());
      })
      .Await();
}

stream_executor::DeviceDescription MakeTestDevice(int core_count) {
  stream_executor::DeviceDescription device;
  device.set_core_count(core_count);
  return device;
}

std::optional<KernelCacheView> MakeTestView(
    SharedKernelCache& cache, absl::string_view options,
    const stream_executor::DeviceDescription& device) {
  HloModuleConfig config;
  config.set_debug_options(
      tsl::proto_testing::ParseTextProtoOrDie<DebugOptions>(options));
  return cache.MakeView(HloModule("test", config), device);
}

TEST_F(KernelReuseTest, SharedKernelCacheReusesAndIsolatesEntries) {
  stream_executor::DeviceDescription gpu = MakeTestDevice(/*core_count=*/80);
  stream_executor::DeviceDescription other_slot =
      MakeTestDevice(/*core_count=*/80);
  other_slot.set_pci_bus_id("0000:99:00.0");
  other_slot.set_numa_node(7);
  other_slot.set_device_interconnect_info(
      {/*active_links=*/8, "cluster-a", "clique-a"});
  stream_executor::DeviceDescription other_gpu =
      MakeTestDevice(/*core_count=*/132);

  SharedKernelCache shared_cache(/*max_entries=*/16);
  std::optional<KernelCacheView> first_view =
      MakeTestView(shared_cache, "", gpu);
  std::optional<KernelCacheView> second_view =
      MakeTestView(shared_cache, "", other_slot);
  std::optional<KernelCacheView> other_gpu_view =
      MakeTestView(shared_cache, "", other_gpu);
  std::optional<KernelCacheView> unopt_view =
      MakeTestView(shared_cache, "xla_backend_optimization_level: 0", gpu);
  ASSERT_TRUE(first_view.has_value());
  ASSERT_TRUE(second_view.has_value());
  ASSERT_TRUE(other_gpu_view.has_value());
  ASSERT_TRUE(unopt_view.has_value());

  const void* cached_binary = nullptr;
  for (int i = 0; i < 2; ++i) {
    BufferAllocation alloc(i, /*size=*/16, /*color=*/0);
    BufferAllocation::Slice slice(&alloc, /*offset=*/0, /*size=*/16, F32);
    emitters::KernelArguments args(
        {emitters::KernelArgument(ShapeUtil::MakeShape(F32, {4}), slice)});
    KernelCacheView& view = i == 0 ? *first_view : *second_view;
    auto [f, cached] =
        view.GetWithStatus("c", args, []() { return MakeEntry("k1"); });
    EXPECT_EQ(cached, i == 1);
    ASSERT_OK_AND_ASSIGN(KernelReuseCache::Kernel k, f.Await());
    ASSERT_EQ(k.spec.kernel_arguments().args().size(), 1);
    EXPECT_EQ(k.spec.kernel_arguments().args()[0].slice(), slice);
    if (i == 0) {
      cached_binary = k.binary.get();
    } else {
      EXPECT_EQ(k.binary.get(), cached_binary);
    }
  }

  EXPECT_THAT(Compile(*other_gpu_view, "c", "k_other_gpu"),
              IsOkAndHolds("k_other_gpu"));
  EXPECT_THAT(Compile(*unopt_view, "c", "k_unopt"), IsOkAndHolds("k_unopt"));
}

TEST_F(KernelReuseTest, SharedKernelCacheMakeViewDisablesWhenFlagsSet) {
  SharedKernelCache shared_cache(/*max_entries=*/16);
  stream_executor::DeviceDescription gpu = MakeTestDevice(/*core_count=*/80);
  for (absl::string_view options :
       {R"pb(xla_gpu_kernel_cache_file: "/tmp/cache.pb")pb",
        R"pb(xla_gpu_ptx_file: "/tmp/override.ptx")pb",
        R"pb(xla_gpu_llvm_ir_file: "/tmp/override.ll")pb",
        R"pb(xla_dump_to: "/tmp/dumps")pb",
        R"pb(xla_gpu_dump_llvmir: true)pb"}) {
    EXPECT_FALSE(MakeTestView(shared_cache, options, gpu).has_value())
        << options;
  }
}

TEST_F(KernelReuseTest, KernelCacheViewForwardsToLocalKernelReuseCache) {
  KernelReuseCache local;
  KernelCacheView view(&local);

  EXPECT_THAT(Compile(view, "fp", "k1"), IsOkAndHolds("k1"));
  auto [hit, cached] = GetKernel(view, "fp", UnexpectedCompile);
  EXPECT_TRUE(cached);
  EXPECT_THAT(hit.Await(), IsOkAndHolds(HasKernelName("k1")));
  EXPECT_EQ(local.Export().entries_size(), 1);
}

TEST_F(KernelReuseTest,
       SharedKernelCacheJoinsInFlightCompileWithoutHoldingLock) {
  auto [promise, gen_future] = tsl::MakePromise<KernelReuseCache::Entry>();
  std::pair<tsl::Future<KernelReuseCache::Kernel>, bool> first;
  std::pair<tsl::Future<KernelReuseCache::Kernel>, bool> second;
  {
    SharedKernelCache shared_cache(/*max_entries=*/16);
    std::optional<KernelCacheView> view =
        MakeTestView(shared_cache, "", MakeTestDevice(/*core_count=*/80));
    ASSERT_TRUE(view.has_value());

    // Calling GetWithStatus inside the generator would deadlock if the cache
    // held its lock across generator().
    first = GetKernel(*view, "fp", [&, gen_future = gen_future]() mutable {
      second = GetKernel(*view, "fp", UnexpectedCompile);
      return gen_future;
    });
    EXPECT_FALSE(first.second);
    EXPECT_TRUE(second.second);
  }

  promise.Set(MakeEntry("k1"));
  ASSERT_OK_AND_ASSIGN(KernelReuseCache::Kernel k1, first.first.Await());
  ASSERT_OK_AND_ASSIGN(KernelReuseCache::Kernel k2, second.first.Await());
  EXPECT_EQ(k2.binary.get(), k1.binary.get());
}

TEST_F(KernelReuseTest, SharedKernelCacheDoesNotCacheErrors) {
  SharedKernelCache shared_cache(/*max_entries=*/2);
  std::optional<KernelCacheView> view =
      MakeTestView(shared_cache, "", MakeTestDevice(/*core_count=*/80));
  ASSERT_TRUE(view.has_value());

  EXPECT_THAT(Compile(*view, "fp_ok", "k_ok"), IsOkAndHolds("k_ok"));

  auto [promise, gen_future] = tsl::MakePromise<KernelReuseCache::Entry>();
  std::pair<tsl::Future<KernelReuseCache::Kernel>, bool> second;
  auto first =
      GetKernel(*view, "fp_err", [&, gen_future = gen_future]() mutable {
        second = GetKernel(*view, "fp_err", UnexpectedCompile);
        return gen_future;
      });
  EXPECT_FALSE(first.second);
  EXPECT_TRUE(second.second);
  promise.Set(absl::InternalError("ptxas failed"));

  EXPECT_THAT(first.first.Await(),
              StatusIs(absl::StatusCode::kInternal,
                       ::testing::HasSubstr("ptxas failed")));
  EXPECT_THAT(second.first.Await(),
              StatusIs(absl::StatusCode::kInternal,
                       ::testing::HasSubstr("ptxas failed")));

  EXPECT_THAT(Compile(*view, "fp_err", "recovered"), IsOkAndHolds("recovered"));
  auto [ok_hit, ok_cached] = GetKernel(*view, "fp_ok", UnexpectedCompile);
  EXPECT_TRUE(ok_cached);
  EXPECT_THAT(ok_hit.Await(), IsOkAndHolds(HasKernelName("k_ok")));
}

TEST_F(KernelReuseTest, SharedKernelCacheEvictsWhenFull) {
  SharedKernelCache shared_cache(/*max_entries=*/1);
  std::optional<KernelCacheView> view =
      MakeTestView(shared_cache, "", MakeTestDevice(/*core_count=*/80));
  ASSERT_TRUE(view.has_value());

  auto [p1, f1_gen] = tsl::MakePromise<KernelReuseCache::Entry>();
  tsl::Future<KernelReuseCache::Kernel> in_flight =
      GetKernel(*view, "fp1", [f1_gen = std::move(f1_gen)]() mutable {
        return std::move(f1_gen);
      }).first;

  // Inserting fp2 clears the full 1-entry cache, evicting in-flight fp1.
  EXPECT_THAT(Compile(*view, "fp2", "k2"), IsOkAndHolds("k2"));
  EXPECT_THAT(Compile(*view, "fp1", "new_gen"), IsOkAndHolds("new_gen"));

  // Resolving the evicted compile must not replace "new_gen".
  p1.Set(MakeEntry("old_gen"));
  auto [hit, cached] = GetKernel(*view, "fp1", UnexpectedCompile);
  EXPECT_TRUE(cached);
  EXPECT_THAT(hit.Await(), IsOkAndHolds(HasKernelName("new_gen")));
  EXPECT_THAT(in_flight.Await(), IsOkAndHolds(HasKernelName("old_gen")));
}

}  // namespace
}  // namespace xla::gpu
