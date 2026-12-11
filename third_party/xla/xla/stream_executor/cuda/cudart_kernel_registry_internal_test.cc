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

#include "xla/stream_executor/cuda/cudart_kernel_registry_internal.h"

#include <elf.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/cuda/cuda_fatbin.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "zstd.h"

namespace stream_executor::cuda::internal {
namespace {

using ::absl_testing::StatusIs;

std::vector<uint8_t> CreateMinimalCubin(uint8_t abi_version, uint32_t flags,
                                        size_t total_size = 128,
                                        uint8_t marker = 0) {
  std::vector<uint8_t> cubin(total_size, marker);
  Elf64_Ehdr header{};
  header.e_ident[EI_MAG0] = 0x7f;
  header.e_ident[EI_MAG1] = 'E';
  header.e_ident[EI_MAG2] = 'L';
  header.e_ident[EI_MAG3] = 'F';
  header.e_ident[EI_CLASS] = ELFCLASS64;
  header.e_ident[EI_DATA] = ELFDATA2LSB;
  header.e_ident[EI_VERSION] = EV_CURRENT;
  header.e_ident[EI_ABIVERSION] = abi_version;
  header.e_type = ET_EXEC;
  header.e_machine = kElfMachineCuda;
  header.e_version = EV_CURRENT;
  header.e_flags = flags;
  header.e_ehsize = sizeof(Elf64_Ehdr);
  header.e_shoff = total_size - sizeof(Elf64_Shdr);
  header.e_shnum = 1;
  header.e_shentsize = sizeof(Elf64_Shdr);
  std::memcpy(cubin.data(), &header, sizeof(header));
  return cubin;
}

std::vector<uint8_t> CompressZstd(absl::Span<const uint8_t> input) {
  std::vector<uint8_t> out(ZSTD_compressBound(input.size()));
  const size_t compressed_size =
      ZSTD_compress(out.data(), out.size(), input.data(), input.size(),
                    /*compressionLevel=*/1);
  CHECK(!ZSTD_isError(compressed_size)) << ZSTD_getErrorName(compressed_size);
  out.resize(compressed_size);
  return out;
}

struct SyntheticFatbinEntry {
  uint32_t arch = 0;
  bool compressed = false;
  std::vector<uint8_t> cubin;
};

std::vector<uint8_t> CreateSyntheticFatbin(
    const std::vector<SyntheticFatbinEntry>& entries) {
  std::vector<uint8_t> body;
  for (const auto& entry : entries) {
    FatEntryHeader ehdr{};
    ehdr.kind = kFatbinKindElf;
    ehdr.unknown = 0x0101;
    ehdr.header_size = sizeof(FatEntryHeader);
    ehdr.arch = entry.arch;
    ehdr.flags = kFatbinFlag64Bit;

    std::vector<uint8_t> payload;
    if (entry.compressed) {
      payload = CompressZstd(entry.cubin);
      ehdr.compressed_size = static_cast<uint32_t>(payload.size());
      ehdr.decompressed_size = entry.cubin.size();
      ehdr.flags |= kFatbinFlagCompressedZstd;
      while (payload.size() % 8 != 0) {
        payload.push_back(0);
      }
    } else {
      payload = entry.cubin;
    }
    ehdr.size = payload.size();

    const size_t offset = body.size();
    body.resize(offset + sizeof(ehdr) + payload.size());
    std::memcpy(body.data() + offset, &ehdr, sizeof(ehdr));
    std::memcpy(body.data() + offset + sizeof(ehdr), payload.data(),
                payload.size());
  }

  FatHeader fhdr{};
  fhdr.magic = kFatbinMagicCompressed;
  fhdr.version = 1;
  fhdr.header_size = sizeof(FatHeader);
  fhdr.fat_size = body.size();

  std::vector<uint8_t> fatbin(sizeof(fhdr) + body.size());
  std::memcpy(fatbin.data(), &fhdr, sizeof(fhdr));
  std::memcpy(fatbin.data() + sizeof(fhdr), body.data(), body.size());
  return fatbin;
}

TEST(KernelRegistryTest, CachesCompressedCubinAcrossKernelsAndArches) {
  KernelRegistry registry;
  const std::vector<uint8_t> cubin_sm80 =
      CreateMinimalCubin(/*abi_version=*/7, /*flags=*/0x50, 128, /*marker=*/1);
  const std::vector<uint8_t> cubin_sm90 =
      CreateMinimalCubin(/*abi_version=*/7, /*flags=*/0x5a, 136, /*marker=*/2);
  const std::vector<uint8_t> fatbin =
      CreateSyntheticFatbin({{/*arch=*/80, /*compressed=*/true, cubin_sm80},
                             {/*arch=*/90, /*compressed=*/true, cubin_sm90}});

  FatbinWrapper wrapper{/*magic=*/kFatbinMagicRelocatable, /*version=*/1,
                        /*data=*/fatbin.data(),
                        /*filename_or_fatbins=*/nullptr};
  void** handle = reinterpret_cast<void**>(&wrapper);
  int host_fun_a = 0;
  int host_fun_b = 0;
  registry.RegisterFatBinary(handle, &wrapper);
  registry.RegisterCudaRuntimeKernel(handle, &host_fun_a, "kernel_a");
  registry.RegisterCudaRuntimeKernel(handle, &host_fun_b, "kernel_b");

  ASSERT_OK_AND_ASSIGN(
      ResolvedKernel k_a_80,
      registry.FindCudaRuntimeKernel(&host_fun_a, CudaComputeCapability(8, 0)));
  ASSERT_OK_AND_ASSIGN(
      ResolvedKernel k_b_80,
      registry.FindCudaRuntimeKernel(&host_fun_b, CudaComputeCapability(8, 0)));
  EXPECT_EQ(k_a_80.name, "kernel_a");
  EXPECT_EQ(k_b_80.name, "kernel_b");
  // Two kernels sharing the same fatbin handle share one cached buffer.
  EXPECT_EQ(k_a_80.cubin.data(), k_b_80.cubin.data());
  EXPECT_EQ(k_a_80.cubin, absl::MakeConstSpan(cubin_sm80));

  // A different compute capability caches under its own key without disturbing
  // previously returned spans.
  ASSERT_OK_AND_ASSIGN(
      ResolvedKernel k_a_90,
      registry.FindCudaRuntimeKernel(&host_fun_a, CudaComputeCapability(9, 0)));
  EXPECT_NE(k_a_90.cubin.data(), k_a_80.cubin.data());
  EXPECT_EQ(k_a_90.cubin, absl::MakeConstSpan(cubin_sm90));
  EXPECT_EQ(k_a_80.cubin, absl::MakeConstSpan(cubin_sm80));
}

TEST(KernelRegistryTest, UncompressedFatbinBypassesCacheZeroCopy) {
  KernelRegistry registry;
  const std::vector<uint8_t> cubin_sm80 =
      CreateMinimalCubin(/*abi_version=*/7, /*flags=*/0x50, 128, /*marker=*/3);
  const std::vector<uint8_t> fatbin =
      CreateSyntheticFatbin({{/*arch=*/80, /*compressed=*/false, cubin_sm80}});

  FatbinWrapper wrapper{/*magic=*/kFatbinMagicRelocatable, /*version=*/1,
                        /*data=*/fatbin.data(),
                        /*filename_or_fatbins=*/nullptr};
  void** handle = reinterpret_cast<void**>(&wrapper);
  int host_fun = 0;
  registry.RegisterFatBinary(handle, &wrapper);
  registry.RegisterCudaRuntimeKernel(handle, &host_fun, "uncompressed_kernel");

  ASSERT_OK_AND_ASSIGN(
      ResolvedKernel first,
      registry.FindCudaRuntimeKernel(&host_fun, CudaComputeCapability(8, 0)));
  ASSERT_OK_AND_ASSIGN(
      ResolvedKernel second,
      registry.FindCudaRuntimeKernel(&host_fun, CudaComputeCapability(8, 0)));
  EXPECT_EQ(first.cubin, absl::MakeConstSpan(cubin_sm80));
  EXPECT_EQ(first.cubin.data(), second.cubin.data());
  // The returned span points directly into the registered fatbin buffer.
  EXPECT_GE(first.cubin.data(), fatbin.data());
  EXPECT_LE(first.cubin.data() + first.cubin.size(),
            fatbin.data() + fatbin.size());
}

TEST(KernelRegistryTest, SpanRemainsStableAcrossCacheRehashes) {
  KernelRegistry registry;
  constexpr int kNumFatbins = 64;
  std::vector<std::vector<uint8_t>> cubins;
  std::vector<std::vector<uint8_t>> fatbins;
  std::vector<FatbinWrapper> wrappers;
  std::vector<int> host_funs(kNumFatbins, 0);
  cubins.reserve(kNumFatbins);
  fatbins.reserve(kNumFatbins);
  wrappers.reserve(kNumFatbins);

  for (int i = 0; i < kNumFatbins; ++i) {
    cubins.push_back(CreateMinimalCubin(/*abi_version=*/7, /*flags=*/0x50, 128,
                                        static_cast<uint8_t>(i + 1)));
    fatbins.push_back(CreateSyntheticFatbin(
        {{/*arch=*/80, /*compressed=*/true, cubins.back()}}));
    wrappers.push_back(FatbinWrapper{/*magic=*/kFatbinMagicRelocatable,
                                     /*version=*/1,
                                     /*data=*/fatbins.back().data(),
                                     /*filename_or_fatbins=*/nullptr});
  }
  registry.RegisterFatBinary(reinterpret_cast<void**>(&wrappers[0]),
                             &wrappers[0]);
  registry.RegisterCudaRuntimeKernel(reinterpret_cast<void**>(&wrappers[0]),
                                     &host_funs[0], "kernel_0");

  ASSERT_OK_AND_ASSIGN(ResolvedKernel first,
                       registry.FindCudaRuntimeKernel(
                           &host_funs[0], CudaComputeCapability(8, 0)));
  const uint8_t* first_ptr = first.cubin.data();

  // Trigger multiple rehashes in kernel_map_ and decompressed_cubin_cache_, and
  // verify duplicate registration does not overwrite an existing entry's name.
  for (int i = 1; i < kNumFatbins; ++i) {
    void** handle = reinterpret_cast<void**>(&wrappers[i]);
    registry.RegisterFatBinary(handle, &wrappers[i]);
    registry.RegisterCudaRuntimeKernel(handle, &host_funs[i],
                                       "kernel_" + std::to_string(i));
  }
  registry.RegisterCudaRuntimeKernel(reinterpret_cast<void**>(&wrappers[0]),
                                     &host_funs[0], "overwritten_kernel_0");

  for (int i = 1; i < kNumFatbins; ++i) {
    ASSERT_OK_AND_ASSIGN(ResolvedKernel resolved,
                         registry.FindCudaRuntimeKernel(
                             &host_funs[i], CudaComputeCapability(8, 0)));
    EXPECT_EQ(resolved.cubin, absl::MakeConstSpan(cubins[i]));
    EXPECT_EQ(resolved.name, "kernel_" + std::to_string(i));
  }

  // Earlier span and SSO kernel name must remain valid and retain their backing
  // storage across rehashes and duplicate registration.
  EXPECT_EQ(first.name, "kernel_0");
  EXPECT_EQ(first.cubin, absl::MakeConstSpan(cubins[0]));
  ASSERT_OK_AND_ASSIGN(ResolvedKernel lookup_again,
                       registry.FindCudaRuntimeKernel(
                           &host_funs[0], CudaComputeCapability(8, 0)));
  EXPECT_EQ(lookup_again.cubin.data(), first_ptr);
  EXPECT_EQ(lookup_again.name.data(), first.name.data());
}

TEST(KernelRegistryTest, ConcurrentFirstTimeLookupSharesSingleCachedBuffer) {
  KernelRegistry registry;
  const std::vector<uint8_t> cubin_sm80 =
      CreateMinimalCubin(/*abi_version=*/7, /*flags=*/0x50, 256, /*marker=*/7);
  const std::vector<uint8_t> fatbin =
      CreateSyntheticFatbin({{/*arch=*/80, /*compressed=*/true, cubin_sm80}});

  FatbinWrapper wrapper{/*magic=*/kFatbinMagicRelocatable, /*version=*/1,
                        /*data=*/fatbin.data(),
                        /*filename_or_fatbins=*/nullptr};
  void** handle = reinterpret_cast<void**>(&wrapper);
  int host_fun = 0;
  registry.RegisterFatBinary(handle, &wrapper);
  registry.RegisterCudaRuntimeKernel(handle, &host_fun, "concurrent_kernel");

  constexpr int kNumThreads = 8;
  std::vector<absl::StatusOr<ResolvedKernel>> results(kNumThreads);
  absl::BlockingCounter ready(kNumThreads);
  absl::Notification start;
  {
    tsl::thread::ThreadPool pool(tsl::Env::Default(), "kernel_registry_test",
                                 kNumThreads);
    for (int i = 0; i < kNumThreads; ++i) {
      pool.Schedule([&, i] {
        ready.DecrementCount();
        start.WaitForNotification();
        results[i] = registry.FindCudaRuntimeKernel(
            &host_fun, CudaComputeCapability(8, 0));
      });
    }
    ready.Wait();
    start.Notify();
  }

  ASSERT_OK_AND_ASSIGN(ResolvedKernel first, results[0]);
  const uint8_t* expected_ptr = first.cubin.data();
  for (int i = 0; i < kNumThreads; ++i) {
    ASSERT_OK_AND_ASSIGN(ResolvedKernel resolved, results[i]);
    EXPECT_EQ(resolved.cubin.data(), expected_ptr);
    EXPECT_EQ(resolved.cubin, absl::MakeConstSpan(cubin_sm80));
    EXPECT_EQ(resolved.name, "concurrent_kernel");
  }
}

TEST(KernelRegistryTest, ReregisteringFatbinHandleDoesNotServeStaleCubin) {
  KernelRegistry registry;
  const std::vector<uint8_t> cubin_a =
      CreateMinimalCubin(/*abi_version=*/7, /*flags=*/0x50, 128, /*marker=*/11);
  const std::vector<uint8_t> cubin_b =
      CreateMinimalCubin(/*abi_version=*/7, /*flags=*/0x50, 128, /*marker=*/22);
  const std::vector<uint8_t> fatbin_a =
      CreateSyntheticFatbin({{/*arch=*/80, /*compressed=*/true, cubin_a}});
  const std::vector<uint8_t> fatbin_b =
      CreateSyntheticFatbin({{/*arch=*/80, /*compressed=*/true, cubin_b}});

  FatbinWrapper wrapper_a{/*magic=*/kFatbinMagicRelocatable, /*version=*/1,
                          /*data=*/fatbin_a.data(),
                          /*filename_or_fatbins=*/nullptr};
  FatbinWrapper wrapper_b{/*magic=*/kFatbinMagicRelocatable, /*version=*/1,
                          /*data=*/fatbin_b.data(),
                          /*filename_or_fatbins=*/nullptr};
  int handle_storage = 0;
  void** handle = reinterpret_cast<void**>(&handle_storage);
  int host_fun = 0;

  registry.RegisterFatBinary(handle, &wrapper_a);
  registry.RegisterCudaRuntimeKernel(handle, &host_fun, "reregistered_kernel");
  ASSERT_OK_AND_ASSIGN(
      ResolvedKernel first,
      registry.FindCudaRuntimeKernel(&host_fun, CudaComputeCapability(8, 0)));
  EXPECT_EQ(first.cubin, absl::MakeConstSpan(cubin_a));

  registry.RegisterFatBinary(handle, &wrapper_b);
  ASSERT_OK_AND_ASSIGN(
      ResolvedKernel second,
      registry.FindCudaRuntimeKernel(&host_fun, CudaComputeCapability(8, 0)));
  EXPECT_EQ(second.cubin, absl::MakeConstSpan(cubin_b));
  EXPECT_NE(second.cubin.data(), first.cubin.data());
  EXPECT_EQ(first.cubin, absl::MakeConstSpan(cubin_a));
}

TEST(KernelRegistryTest, LookupErrors) {
  KernelRegistry registry;
  EXPECT_THAT(
      registry.FindCudaRuntimeKernel(nullptr, CudaComputeCapability(8, 0)),
      StatusIs(absl::StatusCode::kInvalidArgument));

  int unknown_fun = 0;
  EXPECT_THAT(
      registry.FindCudaRuntimeKernel(&unknown_fun, CudaComputeCapability(8, 0)),
      StatusIs(absl::StatusCode::kNotFound));

  int orphan_fun = 0;
  int dummy_handle = 0;
  registry.RegisterCudaRuntimeKernel(reinterpret_cast<void**>(&dummy_handle),
                                     &orphan_fun, "orphan");
  EXPECT_THAT(
      registry.FindCudaRuntimeKernel(&orphan_fun, CudaComputeCapability(8, 0)),
      StatusIs(absl::StatusCode::kNotFound));
}

}  // namespace
}  // namespace stream_executor::cuda::internal
