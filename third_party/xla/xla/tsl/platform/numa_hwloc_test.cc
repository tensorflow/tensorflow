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

#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "hwloc.h"
#include "hwloc/bitmap.h"
#include "xla/tsl/platform/test.h"
#include "tsl/platform/numa.h"

namespace tsl {
namespace port {

bool ConfigureHWLocTopology(hwloc_topology_t topology);
hwloc_topology_t GetHWLocTopology();

namespace {

struct HWLocTopologyDeleter {
  void operator()(hwloc_topology_t topology) const {
    hwloc_topology_destroy(topology);
  }
};
using UniqueTopology = std::unique_ptr<std::remove_pointer_t<hwloc_topology_t>,
                                       HWLocTopologyDeleter>;

struct HWLocBitmapDeleter {
  void operator()(hwloc_bitmap_t bitmap) const { hwloc_bitmap_free(bitmap); }
};
using UniqueBitmap =
    std::unique_ptr<std::remove_pointer_t<hwloc_bitmap_t>, HWLocBitmapDeleter>;

TEST(NumaHwlocTest, TopologyFiltersOutNonNumaObjects) {
  hwloc_topology_t topology = GetHWLocTopology();
  ASSERT_NE(topology, nullptr);
  EXPECT_GE(hwloc_get_nbobjs_by_type(topology, HWLOC_OBJ_NUMANODE), 1);
  EXPECT_EQ(hwloc_get_nbobjs_by_type(topology, HWLOC_OBJ_L1CACHE), 0);
  EXPECT_EQ(hwloc_get_nbobjs_by_type(topology, HWLOC_OBJ_L2CACHE), 0);
  EXPECT_EQ(hwloc_get_nbobjs_by_type(topology, HWLOC_OBJ_L3CACHE), 0);
  EXPECT_EQ(hwloc_get_nbobjs_by_type(topology, HWLOC_OBJ_PCI_DEVICE), 0);
  EXPECT_EQ(hwloc_get_nbobjs_by_type(topology, HWLOC_OBJ_OS_DEVICE), 0);
}

absl::Status CheckDisjointNodeCpusets(const char* synthetic_desc,
                                      int expected_nodes,
                                      int expected_cpus_per_node) {
  hwloc_topology_t raw_topology = nullptr;
  if (hwloc_topology_init(&raw_topology) != 0) {
    return absl::InternalError(
        absl::StrCat("hwloc_topology_init failed for ", synthetic_desc));
  }
  UniqueTopology topology(raw_topology);
  if (!ConfigureHWLocTopology(topology.get())) {
    return absl::InternalError(
        absl::StrCat("ConfigureHWLocTopology failed for ", synthetic_desc));
  }
  if (hwloc_topology_set_synthetic(topology.get(), synthetic_desc) != 0) {
    return absl::InternalError(absl::StrCat(
        "hwloc_topology_set_synthetic failed for ", synthetic_desc));
  }
  if (hwloc_topology_load(topology.get()) != 0) {
    return absl::InternalError(
        absl::StrCat("hwloc_topology_load failed for ", synthetic_desc));
  }

  const int actual_nodes =
      hwloc_get_nbobjs_by_type(topology.get(), HWLOC_OBJ_NUMANODE);
  if (actual_nodes != expected_nodes) {
    return absl::FailedPreconditionError(
        absl::StrCat("Expected ", expected_nodes, " NUMA nodes for ",
                     synthetic_desc, ", got ", actual_nodes));
  }
  if (hwloc_get_nbobjs_by_type(topology.get(), HWLOC_OBJ_L1CACHE) != 0 ||
      hwloc_get_nbobjs_by_type(topology.get(), HWLOC_OBJ_L3CACHE) != 0) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Expected caches to be filtered out for ", synthetic_desc));
  }

  std::vector<hwloc_obj_t> nodes;
  hwloc_obj_t obj = nullptr;
  while ((obj = hwloc_get_next_obj_by_type(topology.get(), HWLOC_OBJ_NUMANODE,
                                           obj)) != nullptr) {
    const int weight = hwloc_bitmap_weight(obj->cpuset);
    if (weight != expected_cpus_per_node) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Expected ", expected_cpus_per_node, " CPUs on NUMA node ",
          obj->os_index, " for ", synthetic_desc, ", got ", weight));
    }
    for (hwloc_obj_t prev : nodes) {
      if (hwloc_bitmap_intersects(prev->cpuset, obj->cpuset)) {
        return absl::FailedPreconditionError(
            absl::StrCat("NUMA nodes ", prev->os_index, " and ", obj->os_index,
                         " have overlapping cpusets for ", synthetic_desc));
      }
    }
    nodes.push_back(obj);
  }
  return absl::OkStatus();
}

TEST(NumaHwlocTest, PreservesDisjointNumaNodeCpusets) {
  EXPECT_THAT(CheckDisjointNodeCpusets("node:2 pu:4", /*expected_nodes=*/2,
                                       /*expected_cpus_per_node=*/4),
              absl_testing::IsOk());
  EXPECT_THAT(CheckDisjointNodeCpusets("package:2 node:2 l3:1 core:2 l1:1 pu:2",
                                       /*expected_nodes=*/4,
                                       /*expected_cpus_per_node=*/4),
              absl_testing::IsOk());
}

TEST(NumaHwlocTest, LiveTopologyMatchesReferenceNumaNodeCpusets) {
  hwloc_topology_t topology = GetHWLocTopology();
  ASSERT_NE(topology, nullptr);

  hwloc_topology_t raw_ref = nullptr;
  ASSERT_EQ(hwloc_topology_init(&raw_ref), 0);
  UniqueTopology ref_topology(raw_ref);
  ASSERT_EQ(hwloc_topology_set_flags(ref_topology.get(),
                                     HWLOC_TOPOLOGY_FLAG_DONT_CHANGE_BINDING),
            0);
  ASSERT_EQ(hwloc_topology_load(ref_topology.get()), 0);

  ASSERT_EQ(hwloc_get_nbobjs_by_type(topology, HWLOC_OBJ_NUMANODE),
            hwloc_get_nbobjs_by_type(ref_topology.get(), HWLOC_OBJ_NUMANODE));

  hwloc_obj_t obj = nullptr;
  while ((obj = hwloc_get_next_obj_by_type(topology, HWLOC_OBJ_NUMANODE,
                                           obj)) != nullptr) {
    hwloc_obj_t ref_obj = nullptr;
    while ((ref_obj = hwloc_get_next_obj_by_type(
                ref_topology.get(), HWLOC_OBJ_NUMANODE, ref_obj)) != nullptr) {
      if (ref_obj->os_index == obj->os_index) {
        break;
      }
    }
    ASSERT_NE(ref_obj, nullptr) << "os_index=" << obj->os_index;
    EXPECT_TRUE(hwloc_bitmap_isequal(obj->cpuset, ref_obj->cpuset))
        << "os_index=" << obj->os_index;
  }
}

#ifdef __linux__
TEST(NumaHwlocTest, GetMemAffinityUnfaultedReturnsNoAffinity) {
  hwloc_topology_t topology = GetHWLocTopology();
  ASSERT_NE(topology, nullptr);

  const int64_t page_size = sysconf(_SC_PAGESIZE);
  ASSERT_GT(page_size, 0);
  const size_t len = static_cast<size_t>(page_size);
  void* ptr = mmap(nullptr, len, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(ptr, MAP_FAILED);
  struct MunmapGuard {
    void* addr;
    size_t size;
    ~MunmapGuard() { EXPECT_EQ(munmap(addr, size), 0); }
  } unmap_guard{ptr, len};

  EXPECT_EQ(NUMAGetMemAffinity(ptr), kNUMANoAffinity);

  *static_cast<volatile int*>(ptr) = 42;
  UniqueBitmap nodeset(hwloc_bitmap_alloc());
  ASSERT_NE(nodeset, nullptr);
  errno = 0;
  if (hwloc_get_area_memlocation(topology, ptr, 4, nodeset.get(),
                                 HWLOC_MEMBIND_BYNODESET) != 0 &&
      (errno == EPERM || errno == ENOSYS)) {
    GTEST_SKIP() << "move_pages is unavailable in this environment (errno="
                 << errno << ")";
  }

  const int node = NUMAGetMemAffinity(ptr);
  bool found_node = false;
  hwloc_obj_t obj = nullptr;
  while ((obj = hwloc_get_next_obj_by_type(topology, HWLOC_OBJ_NUMANODE,
                                           obj)) != nullptr) {
    if (static_cast<int>(obj->os_index) == node) {
      found_node = true;
      break;
    }
  }
  EXPECT_TRUE(found_node) << "unexpected NUMA node " << node;
}
#endif

}  // namespace
}  // namespace port
}  // namespace tsl
