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

#include "xla/backends/cpu/collectives/gloo_collectives.h"

#include <unistd.h>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/backends/cpu/collectives/cpu_clique_key.h"
#include "xla/backends/cpu/collectives/cpu_collectives.h"
#include "xla/backends/cpu/collectives/gloo_communicator.h"
#include "xla/backends/cpu/collectives/gloo_kv_store.h"
#include "xla/backends/cpu/collectives/gloo_reduce_scatter.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/core/collectives/reduction_kind.h"
#include "xla/executable_run_options.h"
#include "xla/future.h"
#include "xla/pjrt/distributed/in_memory_key_value_store.h"
#include "xla/pjrt/distributed/key_value_store_interface.h"
#include "xla/runtime/device_id.h"
#include "xla/service/collective_rendezvous.h"
#include "xla/stream_executor/device_address.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/types.h"
#include "xla/xla_data.pb.h"

#if defined(__linux__)
#include "gloo/transport/tcp/attr.h"
#include "gloo/transport/tcp/device.h"
#elif defined(__APPLE__)
#include "gloo/transport/uv/device.h"
#endif  // defined(__linux__)

namespace xla::cpu {

namespace {
using ::absl_testing::StatusIs;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::Eq;

constexpr int kNumParticipants = 2;
constexpr size_t kBufferSize = 256;
constexpr absl::Duration kTimeout = absl::Seconds(5);

absl::StatusOr<std::unique_ptr<Communicator>> GetCommunicator(
    absl::Span<GlobalDeviceId const> global_devices,
    const std::shared_ptr<xla::KeyValueStoreInterface>& kv_store, int rank) {
  auto collectives = std::make_shared<cpu::GlooCollectives>(
      std::make_unique<cpu::GlooKeyValueStore>(kv_store),
#if defined(__linux__)
      gloo::transport::tcp::CreateDevice(gloo::transport::tcp::attr()));
#elif defined(__APPLE__)
      gloo::transport::uv::CreateDevice(gloo::transport::uv::attr()));
#endif  // defined(__linux__)

  CpuCliqueKey clique_key(global_devices);
  CpuCollectives::DeviceRank device_rank(nullptr, RankId(rank));

  ABSL_ASSIGN_OR_RETURN(
      auto communicators,
      collectives->CreateCommunicators(clique_key, std::nullopt, {device_rank},
                                       CpuCollectives::Config()));

  return std::move(communicators[0]);
}

RendezvousKey MakeRendezvousKey(std::vector<GlobalDeviceId> global_devices) {
  return RendezvousKey(RunId(0), global_devices, global_devices.size(),
                       RendezvousKey::CollectiveOpKind::kCrossModule,
                       /*op_id=*/0);
}

// TODO(cobley) - add tests for other collectives.

template <typename T>
static se::DeviceAddressBase AsDeviceMemory(const std::vector<T>& data) {
  return se::DeviceAddressBase(const_cast<T*>(data.data()),
                               data.size() * sizeof(T));
}

absl::StatusOr<std::vector<uint8_t>> AllReduce(
    const std::shared_ptr<xla::KeyValueStoreInterface>& kv_store,
    const std::vector<uint8_t>& input_buffer,
    std::vector<GlobalDeviceId> global_devices, int rank) {
  std::vector<uint8_t> output_buffer(kBufferSize);
  RendezvousKey rendezvous_key = MakeRendezvousKey(global_devices);
  ABSL_ASSIGN_OR_RETURN(auto communicator,
                   GetCommunicator(global_devices, kv_store, rank));

  CpuCollectives::Executor executor(rendezvous_key, kTimeout);
  auto event = communicator->AllReduce(
      AsDeviceMemory(input_buffer), AsDeviceMemory(output_buffer),
      xla::PrimitiveType::U8, kBufferSize, xla::ReductionKind::SUM, executor);

  ABSL_RETURN_IF_ERROR(event.Await());

  return output_buffer;
}

TEST(GlooCollectives, AllReduce) {
  std::vector<GlobalDeviceId> global_devices;
  global_devices.reserve(kNumParticipants);
  for (int rank = 0; rank < kNumParticipants; ++rank) {
    global_devices.push_back(GlobalDeviceId(rank));
  }

  auto kv_store = std::make_shared<xla::InMemoryKeyValueStore>();

  // Create a vector of output buffers with one buffer per participant.
  std::vector<absl::StatusOr<std::vector<uint8_t>>> output_buffers(
      kNumParticipants);

  {
    // Perform the collective with each participant in a separate thread.
    tsl::thread::ThreadPool thread_pool(
        tsl::Env::Default(), "AllReduceParticipants", kNumParticipants);
    for (int rank = 0; rank < kNumParticipants; ++rank) {
      thread_pool.Schedule(
          [rank, &output_buffers, &kv_store, &global_devices]() {
            std::vector<uint8_t> input_buffer(kBufferSize, rank + 1);
            output_buffers[rank] =
                AllReduce(kv_store, input_buffer, global_devices, rank);
          });
    }
  }
  // thread_pool is now out of scope, so all threads have joined.

  // Verify that all participants successfully executed the collective.
  for (int rank = 0; rank < kNumParticipants; ++rank) {
    TF_ASSERT_OK(output_buffers[rank].status());
  }
  // Verify that all participants received the expected result.
  for (int rank = 0; rank < kNumParticipants; ++rank) {
    ASSERT_TRUE(output_buffers[rank].ok()) << output_buffers[rank].status();
    EXPECT_THAT(output_buffers[rank].value(),
                Each(Eq(kNumParticipants * (kNumParticipants + 1) / 2)));
  }
}

// Exercise packing independently of the transport, and count actual reductions.
class CountingGlooCommunicator final : public GlooCommunicator {
 public:
  explicit CountingGlooCommunicator(absl::Status status = absl::OkStatus())
      : GlooCommunicator(/*context=*/nullptr, /*rank=*/0, /*num_ranks=*/1),
        status_(std::move(status)) {}

  Future<> AllReduce(se::DeviceAddressBase send_buffer,
                     se::DeviceAddressBase recv_buffer, PrimitiveType dtype,
                     size_t count, ReductionKind reduction_kind,
                     const Executor& executor) override {
    ++calls_;
    if (!status_.ok()) {
      return status_;
    }
    if (count != 0) {
      if (send_buffer.opaque() == recv_buffer.opaque()) {
        ++in_place_calls_;
      } else {
        std::memcpy(recv_buffer.opaque(), send_buffer.opaque(),
                    send_buffer.size());
      }
    }
    return absl::OkStatus();
  }

  int calls() const { return calls_; }
  int in_place_calls() const { return in_place_calls_; }

 private:
  int calls_ = 0;
  int in_place_calls_ = 0;
  absl::Status status_;
};

class CountingGatherCommunicator final : public GlooCommunicator {
 public:
  explicit CountingGatherCommunicator(bool fail = false)
      : GlooCommunicator(/*context=*/nullptr, /*rank=*/0, /*num_ranks=*/2),
        fail_(fail) {}

  Future<> AllGather(se::DeviceAddressBase send, se::DeviceAddressBase receive,
                     PrimitiveType dtype, size_t count,
                     const Executor&) override {
    ++calls_;
    if (count_only_) {
      return absl::OkStatus();
    }
    EXPECT_EQ(dtype, U8);
    EXPECT_EQ(count, send.size());
    EXPECT_EQ(receive.size(), 2 * send.size());
    if (fail_) {
      return absl::UnavailableError("injected all-gather failure");
    }
    auto* output = static_cast<char*>(receive.opaque());
    std::memcpy(output, send.opaque(), send.size());
    std::memset(output + send.size(), 0, send.size());
    return absl::OkStatus();
  }

  int calls() const { return calls_; }
  void set_count_only(bool count_only) { count_only_ = count_only; }

 private:
  int calls_ = 0;
  bool count_only_ = false;
  bool fail_;
};

TEST(GlooCollectives, AllGatherManyPacksMixedTypesAndRestoresRankOrder) {
  CountingGatherCommunicator communicator;
  Communicator::Executor executor;
  std::vector<int32_t> a = {10, 20}, out_a(4);
  std::vector<uint8_t> b = {3, 4, 5}, out_b(6);
  const std::vector<Communicator::AllGatherBuffer> buffers = {
      {AsDeviceMemory(a), AsDeviceMemory(out_a), S32, a.size()},
      {AsDeviceMemory(b), AsDeviceMemory(out_b), U8, b.size()},
      {se::DeviceAddressBase(), se::DeviceAddressBase(), F32, 0}};
  ASSERT_OK(communicator.AllGatherMany(buffers, executor).Await());
  EXPECT_EQ(communicator.calls(), 1);
  EXPECT_THAT(out_a, ElementsAre(10, 20, 0, 0));
  EXPECT_THAT(out_b, ElementsAre(3, 4, 5, 0, 0, 0));
}

TEST(GlooCollectives, AllGatherManyFallbackCallsEachBuffer) {
  CountingGatherCommunicator communicator;
  communicator.set_count_only(true);
  Communicator::Executor executor;
  std::vector<uint8_t> input(3 * 1024 * 1024), output(2 * input.size());
  const Communicator::AllGatherBuffer large = {
      AsDeviceMemory(input), AsDeviceMemory(output), U8, input.size()};
  const Communicator::AllGatherBuffer small = {AsDeviceMemory(input),
                                               AsDeviceMemory(output), U8, 1};
  const Communicator::AllGatherBuffer subbyte = {AsDeviceMemory(input),
                                                 AsDeviceMemory(output), S4, 1};
  const Communicator::AllGatherBuffer empty = {se::DeviceAddressBase(),
                                               se::DeviceAddressBase(), U8, 0};
  ASSERT_OK(communicator.AllGatherMany({&large, 1}, executor).Await());
  EXPECT_EQ(communicator.calls(), 1);
  ASSERT_OK(communicator.AllGatherMany({small, subbyte}, executor).Await());
  EXPECT_EQ(communicator.calls(), 3);
  ASSERT_OK(communicator.AllGatherMany({large, large}, executor).Await());
  EXPECT_EQ(communicator.calls(), 5);
  ASSERT_OK(communicator.Communicator::AllGatherMany({large, empty}, executor)
                .Await());
  EXPECT_EQ(communicator.calls(), 7);
}

TEST(GlooCollectives, AllGatherManyAcceptsAnEmptyBatch) {
  GlooCommunicator communicator(/*context=*/nullptr, /*rank=*/0,
                                /*num_ranks=*/2);
  const Communicator::AllGatherBuffer empty = {se::DeviceAddressBase(),
                                               se::DeviceAddressBase(), U8, 0};
  CpuCollectives::Executor executor(
      MakeRendezvousKey({GlobalDeviceId(0), GlobalDeviceId(1)}), kTimeout);
  ASSERT_OK(communicator.AllGatherMany({empty, empty}, executor).Await());
}

TEST(GlooCollectives, AllGatherManyOverTransport) {
  const std::vector<GlobalDeviceId> devices = {GlobalDeviceId(0),
                                               GlobalDeviceId(1)};
  auto kv_store = std::make_shared<xla::InMemoryKeyValueStore>();

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "BatchedAllGather",
                                      2);
  for (int rank = 0; rank < 2; ++rank) {
    thread_pool.Schedule([&, rank] {
      ASSERT_OK_AND_ASSIGN(auto communicator,
                           GetCommunicator(devices, kv_store, rank));
      CpuCollectives::Executor executor(MakeRendezvousKey(devices), kTimeout);
      const Communicator::AllGatherBuffer empty = {
          se::DeviceAddressBase(), se::DeviceAddressBase(), U8, 0};
      for (int round = 0; round < 3; ++round) {
        ASSERT_OK(
            communicator->AllGatherMany({empty, empty}, executor).Await());
        const std::vector<int32_t> ints = {100 * round + rank};
        const std::vector<uint8_t> bytes = {static_cast<uint8_t>(rank + 10),
                                            static_cast<uint8_t>(rank + 20)};
        std::vector<int32_t> int_output(2);
        std::vector<uint8_t> byte_output(4);
        const Communicator::AllGatherBuffer int_buffer = {
            AsDeviceMemory(ints), AsDeviceMemory(int_output), S32, ints.size()};
        const Communicator::AllGatherBuffer byte_buffer = {
            AsDeviceMemory(bytes), AsDeviceMemory(byte_output), U8,
            bytes.size()};
        ASSERT_OK(
            communicator
                ->AllGatherMany({int_buffer, empty, byte_buffer}, executor)
                .Await());
        EXPECT_THAT(int_output, ElementsAre(100 * round, 100 * round + 1));
        EXPECT_THAT(byte_output, ElementsAre(10, 20, 11, 21));
      }
    });
  }
}

TEST(GlooCollectives, AllGatherManyRejectsInvalidBuffers) {
  CountingGatherCommunicator communicator;
  Communicator::Executor executor;
  std::vector<uint8_t> input(1), output(2);
  const Communicator::AllGatherBuffer valid = {AsDeviceMemory(input),
                                               AsDeviceMemory(output), U8, 1};
  auto invalid = valid;
  invalid.count = 2;
  EXPECT_THAT(communicator.AllGatherMany({valid, invalid}, executor).Await(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  invalid = valid;
  invalid.send_buffer = se::DeviceAddressBase(nullptr, 1);
  EXPECT_THAT(communicator.AllGatherMany({valid, invalid}, executor).Await(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  const Communicator::AllGatherBuffer subbyte = {AsDeviceMemory(input),
                                                 AsDeviceMemory(output), S4, 1};
  EXPECT_THAT(communicator.AllGatherMany({subbyte, invalid}, executor).Await(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  const Communicator::AllGatherBuffer undersized_subbyte = {
      AsDeviceMemory(input), AsDeviceMemory(output), S4, 2};
  EXPECT_THAT(
      communicator.AllGatherMany({valid, undersized_subbyte}, executor).Await(),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(communicator.calls(), 0);
}

TEST(GlooCollectives, AllGatherManyLeavesOutputsOnTransportFailure) {
  CountingGatherCommunicator communicator(/*fail=*/true);
  Communicator::Executor executor;
  std::vector<uint8_t> input = {4}, first = {5, 6}, second = {7, 8};
  const std::vector<Communicator::AllGatherBuffer> buffers = {
      {AsDeviceMemory(input), AsDeviceMemory(first), U8, input.size()},
      {AsDeviceMemory(input), AsDeviceMemory(second), U8, input.size()}};
  EXPECT_THAT(communicator.AllGatherMany(buffers, executor).Await(),
              absl_testing::StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_THAT(first, ElementsAre(5, 6));
  EXPECT_THAT(second, ElementsAre(7, 8));
}

TEST(GlooCollectives, AllReduceManyCoalescesBuffers) {
  CountingGlooCommunicator communicator;
  Communicator::Executor executor;
  std::vector<float> a = {1, 2}, b = {3, 4, 5}, out_a(2), out_b(3);
  std::vector<Communicator::AllReduceBuffer> buffers = {
      {AsDeviceMemory(a), AsDeviceMemory(out_a), a.size()},
      {AsDeviceMemory(b), AsDeviceMemory(out_b), b.size()},
      {se::DeviceAddressBase(), se::DeviceAddressBase(), 0}};
  ASSERT_OK(
      communicator.AllReduceMany(buffers, F32, ReductionKind::SUM, executor)
          .Await());
  EXPECT_EQ(communicator.calls(), 1);
  EXPECT_EQ(communicator.in_place_calls(), 1);
  EXPECT_EQ(out_a, a);
  EXPECT_EQ(out_b, b);
}

TEST(GlooCollectives, BaseCommunicatorAllReduceManyCallsPerBuffer) {
  CountingGlooCommunicator communicator;
  Communicator::Executor executor;
  std::vector<float> a = {1, 2}, b = {3, 4, 5}, out_a(2), out_b(3);
  std::vector<Communicator::AllReduceBuffer> buffers = {
      {AsDeviceMemory(a), AsDeviceMemory(out_a), a.size()},
      {AsDeviceMemory(b), AsDeviceMemory(out_b), b.size()},
      {se::DeviceAddressBase(), se::DeviceAddressBase(), 0}};
  ASSERT_OK(communicator
                .Communicator::AllReduceMany(buffers, F32, ReductionKind::SUM,
                                             executor)
                .Await());
  EXPECT_EQ(communicator.calls(), buffers.size());
  EXPECT_EQ(communicator.in_place_calls(), 0);
  EXPECT_EQ(out_a, a);
  EXPECT_EQ(out_b, b);
}

TEST(GlooCollectives, AllReduceManyEmptyBuffers) {
  CountingGlooCommunicator communicator;
  Communicator::Executor executor;
  ASSERT_OK(communicator.AllReduceMany({}, F32, ReductionKind::SUM, executor)
                .Await());
  std::vector<Communicator::AllReduceBuffer> empty(2);
  ASSERT_OK(communicator.AllReduceMany(empty, F32, ReductionKind::SUM, executor)
                .Await());
  EXPECT_EQ(communicator.calls(), 0);
}

TEST(GlooCollectives, AllReduceManySingleBuffer) {
  CountingGlooCommunicator communicator;
  Communicator::Executor executor;
  std::vector<float> input = {1, 2}, output(2);
  ASSERT_OK(communicator
                .AllReduceMany({{AsDeviceMemory(input), AsDeviceMemory(output),
                                 input.size()}},
                               F32, ReductionKind::SUM, executor)
                .Await());
  EXPECT_EQ(communicator.calls(), 1);
  EXPECT_EQ(communicator.in_place_calls(), 0);
  EXPECT_EQ(output, input);
}

TEST(GlooCollectives, AllReduceManyPropagatesFailureWithoutUnpacking) {
  CountingGlooCommunicator communicator(
      absl::UnknownError("collective failed"));
  Communicator::Executor executor;
  std::vector<float> input = {1, 2}, output(2, -1);
  std::vector<Communicator::AllReduceBuffer> buffers(
      2, {AsDeviceMemory(input), AsDeviceMemory(output), input.size()});
  EXPECT_THAT(
      communicator.AllReduceMany(buffers, F32, ReductionKind::SUM, executor)
          .Await(),
      StatusIs(absl::StatusCode::kUnknown));
  EXPECT_EQ(communicator.calls(), 1);
  EXPECT_THAT(output, Each(-1));
}

TEST(GlooCollectives, AllReduceManyRejectsOverflowCount) {
  CountingGlooCommunicator communicator;
  Communicator::Executor executor;
  std::vector<float> input = {1, 2}, output(2, -1);
  std::vector<Communicator::AllReduceBuffer> buffers(
      2, {AsDeviceMemory(input), AsDeviceMemory(output), input.size()});
  buffers[0].count = std::numeric_limits<size_t>::max();
  EXPECT_THAT(
      communicator.AllReduceMany(buffers, F32, ReductionKind::SUM, executor)
          .Await(),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(communicator.calls(), 0);
}

TEST(GlooCollectives, AllGatherManyAcrossFourRanks) {
  constexpr int ranks = 4;
  auto kv_store = std::make_shared<InMemoryKeyValueStore>();
  std::vector<GlobalDeviceId> devices;
  for (int rank = 0; rank < ranks; ++rank) {
    devices.emplace_back(rank);
  }
  tsl::thread::ThreadPool pool(tsl::Env::Default(), "AllGatherMany", ranks);
  for (int rank = 0; rank < ranks; ++rank) {
    pool.Schedule([&, rank] {
      ASSERT_OK_AND_ASSIGN(auto communicator,
                           GetCommunicator(devices, kv_store, rank));
      const RendezvousKey key = MakeRendezvousKey(devices);
      CpuCollectives::Executor executor(key, kTimeout);
      std::vector<int32_t> ids{rank};
      std::vector<int32_t> gathered_ids(ranks);
      std::vector<std::vector<uint8_t>> input(32), output(32);
      std::vector<Communicator::AllGatherBuffer> buffers;
      buffers.push_back(
          {AsDeviceMemory(ids), AsDeviceMemory(gathered_ids), S32, ids.size()});
      for (size_t i = 0; i < input.size(); ++i) {
        input[i].assign(i, static_cast<uint8_t>(rank * 32 + i));
        output[i].resize(i * ranks);
        buffers.push_back({AsDeviceMemory(input[i]), AsDeviceMemory(output[i]),
                           U8, input[i].size()});
      }
      ASSERT_OK(communicator->AllGatherMany(buffers, executor).Await());
      for (int peer = 0; peer < ranks; ++peer) {
        EXPECT_EQ(gathered_ids[peer], peer);
        for (size_t i = 0; i < output.size(); ++i) {
          for (size_t j = 0; j < i; ++j) {
            EXPECT_EQ(output[i][peer * i + j],
                      static_cast<uint8_t>(peer * 32 + i));
          }
        }
      }
    });
  }
}

TEST(GlooCollectives, AllReduceManyAcrossRanks) {
  for (ReductionKind kind : {ReductionKind::SUM, ReductionKind::PRODUCT,
                             ReductionKind::MIN, ReductionKind::MAX}) {
    for (bool in_place : {false, true}) {
      auto kv_store = std::make_shared<InMemoryKeyValueStore>();
      std::vector<GlobalDeviceId> devices = {GlobalDeviceId(0),
                                             GlobalDeviceId(1)};
      tsl::thread::ThreadPool pool(tsl::Env::Default(), "AllReduceMany", 2);
      for (int rank = 0; rank < 2; ++rank) {
        pool.Schedule([&, rank] {
          ASSERT_OK_AND_ASSIGN(auto communicator,
                               GetCommunicator(devices, kv_store, rank));
          RendezvousKey key = MakeRendezvousKey(devices);
          CpuCollectives::Executor executor(key, kTimeout);
          std::vector<std::vector<float>> inputs(64), outputs(64);
          std::vector<int32_t> integers = {rank + 1, rank + 2};
          std::vector<int32_t> integer_output(2);
          std::vector<Communicator::AllReduceBuffer> buffers;
          std::vector<Communicator::AllReduceBuffer> integer_buffers;
          for (size_t i = 0; i < inputs.size(); ++i) {
            inputs[i].assign(i, rank + 1 + i);
            outputs[i].resize(i);
            buffers.push_back(
                {AsDeviceMemory(inputs[i]),
                 AsDeviceMemory(in_place ? inputs[i] : outputs[i]), i});
            if (i < integers.size()) {
              int32_t* destination =
                  in_place ? integers.data() : integer_output.data();
              integer_buffers.push_back(
                  {se::DeviceAddressBase(&integers[i], sizeof(int32_t)),
                   se::DeviceAddressBase(&destination[i], sizeof(int32_t)), 1});
            }
          }
          ASSERT_OK(communicator->AllReduceMany(buffers, F32, kind, executor)
                        .Await());
          ASSERT_OK(
              communicator->AllReduceMany(integer_buffers, S32, kind, executor)
                  .Await());
          auto expected = [kind](int i) {
            switch (kind) {
              case ReductionKind::SUM:
                return 2 * i + 3;
              case ReductionKind::PRODUCT:
                return (i + 1) * (i + 2);
              case ReductionKind::MIN:
                return i + 1;
              case ReductionKind::MAX:
                return i + 2;
            }
            return 0;
          };
          for (int i = 0; i < inputs.size(); ++i) {
            EXPECT_THAT(in_place ? inputs[i] : outputs[i], Each(expected(i)));
          }
          for (int i = 0; i < integers.size(); ++i) {
            EXPECT_EQ(in_place ? integers[i] : integer_output[i], expected(i));
          }
        });
      }
    }
  }
}

template <typename T>
absl::StatusOr<std::vector<T>> RunReduceScatter(
    const std::shared_ptr<xla::KeyValueStoreInterface>& kv_store,
    const std::vector<T>& input_buffer,
    std::vector<GlobalDeviceId> global_devices, int rank, PrimitiveType dtype,
    size_t chunk_count, ReductionKind reduction_kind,
    std::unique_ptr<Communicator>& communicator) {
  std::vector<T> output_buffer(chunk_count);
  RendezvousKey rendezvous_key = MakeRendezvousKey(global_devices);
  ABSL_ASSIGN_OR_RETURN(communicator,
                   GetCommunicator(global_devices, kv_store, rank));

  CpuCollectives::Executor executor(rendezvous_key, kTimeout);
  auto event = communicator->ReduceScatter(
      AsDeviceMemory(input_buffer), AsDeviceMemory(output_buffer), dtype,
      chunk_count, reduction_kind, executor);

  ABSL_RETURN_IF_ERROR(event.Await());

  return output_buffer;
}

template <typename T>
void TestReduceScatter(int num_participants, size_t chunk_count,
                       PrimitiveType dtype,
                       ReductionKind reduction_kind = ReductionKind::SUM,
                       int num_iterations = 1) {
  std::vector<GlobalDeviceId> global_devices;
  global_devices.reserve(num_participants);
  for (int rank = 0; rank < num_participants; ++rank) {
    global_devices.push_back(GlobalDeviceId(rank));
  }

  auto kv_store = std::make_shared<xla::InMemoryKeyValueStore>();
  const size_t total_count = chunk_count * num_participants;
  std::vector<absl::Status> statuses(num_participants, absl::OkStatus());

  auto elem_value = [](int r, int iter, size_t idx) -> T {
    return static_cast<T>(static_cast<int>((r + 1) + ((iter + idx) % 5)));
  };

  {
    tsl::thread::ThreadPool thread_pool(
        tsl::Env::Default(), "ReduceScatterParticipants", num_participants);
    for (int rank = 0; rank < num_participants; ++rank) {
      thread_pool.Schedule([rank, num_participants, chunk_count, total_count,
                            reduction_kind, num_iterations, elem_value,
                            &statuses, &kv_store, &global_devices, dtype]() {
        auto comm_or = GetCommunicator(global_devices, kv_store, rank);
        if (!comm_or.ok()) {
          statuses[rank] = comm_or.status();
          return;
        }
        std::vector<T> input_buffer(total_count);
        std::vector<T> output_buffer(chunk_count);

        for (int iter = 0; iter < num_iterations; ++iter) {
          for (size_t i = 0; i < total_count; ++i) {
            input_buffer[i] = elem_value(rank, iter, i);
          }
          RendezvousKey rendezvous_key = MakeRendezvousKey(global_devices);
          CpuCollectives::Executor executor(rendezvous_key, kTimeout);
          auto event = (*comm_or)->ReduceScatter(
              AsDeviceMemory(input_buffer), AsDeviceMemory(output_buffer),
              dtype, chunk_count, reduction_kind, executor);
          statuses[rank] = event.Await();
          if (!statuses[rank].ok()) {
            return;
          }
          for (size_t i = 0; i < chunk_count; ++i) {
            const size_t global_idx = rank * chunk_count + i;
            T expected = elem_value(0, iter, global_idx);
            for (int r = 1; r < num_participants; ++r) {
              const T v = elem_value(r, iter, global_idx);
              switch (reduction_kind) {
                case ReductionKind::SUM:
                  expected = expected + v;
                  break;
                case ReductionKind::PRODUCT:
                  expected = expected * v;
                  break;
                case ReductionKind::MIN:
                  if constexpr (!is_complex_v<T>) {
                    expected = std::min(expected, v);
                  }
                  break;
                case ReductionKind::MAX:
                  if constexpr (!is_complex_v<T>) {
                    expected = std::max(expected, v);
                  }
                  break;
              }
            }
            if (output_buffer[i] != expected) {
              statuses[rank] = absl::InternalError("Output mismatch");
              return;
            }
          }
        }
      });
    }
  }

  for (int rank = 0; rank < num_participants; ++rank) {
    TF_ASSERT_OK(statuses[rank])
        << "num_participants=" << num_participants << " rank=" << rank;
  }
}

class ReduceScatterSweepTest
    : public ::testing::TestWithParam<std::tuple<int, size_t>> {};

TEST_P(ReduceScatterSweepTest, PowerOfTwoAndNonPowerOfTwo) {
  auto [num_participants, chunk_count] = GetParam();
  TestReduceScatter<int32_t>(num_participants, chunk_count,
                             xla::PrimitiveType::S32);
}

INSTANTIATE_TEST_SUITE_P(
    GlooCollectives, ReduceScatterSweepTest,
    ::testing::Combine(::testing::Range(1, 17),
                       ::testing::Values(size_t{1}, size_t{3}, size_t{5},
                                         size_t{7}, size_t{13}, size_t{31},
                                         size_t{64}, size_t{127}, size_t{256},
                                         size_t{1000}, size_t{4096})));

TEST(GlooCollectives, ReduceScatterAliasedBuffer) {
  constexpr int kParticipants = 3;
  constexpr size_t kChunkCount = 7;
  constexpr size_t kTotalCount = kParticipants * kChunkCount;

  std::vector<GlobalDeviceId> global_devices;
  for (int rank = 0; rank < kParticipants; ++rank) {
    global_devices.push_back(GlobalDeviceId(rank));
  }

  for (bool partial_overlap : {false, true}) {
    auto kv_store = std::make_shared<xla::InMemoryKeyValueStore>();
    std::vector<absl::Status> statuses(kParticipants);
    std::vector<std::vector<int32_t>> buffers(kParticipants);

    {
      tsl::thread::ThreadPool thread_pool(
          tsl::Env::Default(), "ReduceScatterAliased", kParticipants);
      for (int rank = 0; rank < kParticipants; ++rank) {
        thread_pool.Schedule([rank, partial_overlap, &statuses, &buffers,
                              &kv_store, &global_devices]() {
          buffers[rank].resize(kTotalCount);
          for (size_t i = 0; i < kTotalCount; ++i) {
            buffers[rank][i] = (rank + 1) * 1000 + static_cast<int32_t>(i);
          }
          auto comm_or = GetCommunicator(global_devices, kv_store, rank);
          if (!comm_or.ok()) {
            statuses[rank] = comm_or.status();
            return;
          }
          se::DeviceAddressBase send_mem(buffers[rank].data(),
                                         kTotalCount * sizeof(int32_t));
          const size_t recv_elem_offset =
              partial_overlap ? rank * kChunkCount : 0;
          se::DeviceAddressBase recv_mem(
              buffers[rank].data() + recv_elem_offset,
              kChunkCount * sizeof(int32_t));
          RendezvousKey rendezvous_key = MakeRendezvousKey(global_devices);
          CpuCollectives::Executor executor(rendezvous_key, kTimeout);
          auto event = (*comm_or)->ReduceScatter(
              send_mem, recv_mem, xla::PrimitiveType::S32, kChunkCount,
              xla::ReductionKind::SUM, executor);
          statuses[rank] = event.Await();
        });
      }
    }

    const int32_t rank_sum = kParticipants * (kParticipants + 1) / 2;
    for (int rank = 0; rank < kParticipants; ++rank) {
      TF_ASSERT_OK(statuses[rank]);
      const size_t recv_elem_offset = partial_overlap ? rank * kChunkCount : 0;
      for (size_t i = 0; i < kChunkCount; ++i) {
        const size_t global_idx = rank * kChunkCount + i;
        const int32_t expected =
            rank_sum * 1000 + static_cast<int32_t>(kParticipants * global_idx);
        EXPECT_EQ(buffers[rank][recv_elem_offset + i], expected);
      }
    }
  }
}

TEST(GlooCollectives, ReduceScatterLargeBuffer) {
  constexpr size_t kChunkCount = 1 << 20;  // 4 MiB per rank
  for (int num_participants : {4, 6}) {
    TestReduceScatter<uint32_t>(num_participants, kChunkCount,
                                xla::PrimitiveType::U32, ReductionKind::SUM,
                                /*num_iterations=*/3);
  }
}

TEST(GlooCollectives, ReduceScatterTypesAndReductionKinds) {
  constexpr int kParticipants = 3;
  constexpr size_t kChunkCount = 7;

  for (ReductionKind kind : {ReductionKind::SUM, ReductionKind::PRODUCT,
                             ReductionKind::MIN, ReductionKind::MAX}) {
    TestReduceScatter<int32_t>(kParticipants, kChunkCount,
                               xla::PrimitiveType::S32, kind);
    TestReduceScatter<float>(kParticipants, kChunkCount,
                             xla::PrimitiveType::F32, kind);
    TestReduceScatter<double>(kParticipants, kChunkCount,
                              xla::PrimitiveType::F64, kind);
    TestReduceScatter<xla::half>(kParticipants, kChunkCount,
                                 xla::PrimitiveType::F16, kind);
    TestReduceScatter<xla::bfloat16>(kParticipants, kChunkCount,
                                     xla::PrimitiveType::BF16, kind);
  }

  for (ReductionKind kind : {ReductionKind::SUM, ReductionKind::PRODUCT}) {
    TestReduceScatter<std::complex<float>>(kParticipants, kChunkCount,
                                           xla::PrimitiveType::C64, kind);
    TestReduceScatter<std::complex<double>>(kParticipants, kChunkCount,
                                            xla::PrimitiveType::C128, kind);
  }
}

TEST(GlooCollectives, ReduceScatterMinMaxOnComplexFails) {
  std::vector<GlobalDeviceId> global_devices = {GlobalDeviceId(0),
                                                GlobalDeviceId(1)};
  constexpr size_t kChunkCount = 4;

  for (PrimitiveType dtype :
       {xla::PrimitiveType::C64, xla::PrimitiveType::C128}) {
    for (ReductionKind kind : {ReductionKind::MIN, ReductionKind::MAX}) {
      auto kv_store = std::make_shared<xla::InMemoryKeyValueStore>();
      std::vector<std::unique_ptr<Communicator>> communicators(2);
      std::vector<absl::StatusOr<std::vector<std::complex<double>>>> results(2);
      {
        tsl::thread::ThreadPool thread_pool(tsl::Env::Default(),
                                            "ComplexMinMax", 2);
        for (int rank = 0; rank < 2; ++rank) {
          thread_pool.Schedule([rank, &communicators, &results, &kv_store,
                                &global_devices, dtype, kind]() {
            std::vector<std::complex<double>> input(2 * kChunkCount,
                                                    {1.0, 2.0});
            results[rank] = RunReduceScatter<std::complex<double>>(
                kv_store, input, global_devices, rank, dtype, kChunkCount, kind,
                communicators[rank]);
          });
        }
      }
      for (int rank = 0; rank < 2; ++rank) {
        EXPECT_EQ(results[rank].status().code(),
                  absl::StatusCode::kInvalidArgument);
      }
    }
  }
}

TEST(GlooCollectives, ReverseLastNBits) {
  EXPECT_EQ(internal::ReverseLastNBits(0, 0), 0u);
  EXPECT_EQ(internal::ReverseLastNBits(0xffffffffu, 0), 0u);

  // n = 1: only lowest bit is kept; high bits are ignored.
  EXPECT_EQ(internal::ReverseLastNBits(0xa5a5a5a0u | 0b0u, 1), 0b0u);
  EXPECT_EQ(internal::ReverseLastNBits(0x5a5a5a50u | 0b1u, 1), 0b1u);

  // n = 2: 00 -> 00, 01 -> 10, 10 -> 01, 11 -> 11; high bits are ignored.
  EXPECT_EQ(internal::ReverseLastNBits(0xdeadbee0u | 0b00u, 2), 0b00u);
  EXPECT_EQ(internal::ReverseLastNBits(0xfeedfac0u | 0b01u, 2), 0b10u);
  EXPECT_EQ(internal::ReverseLastNBits(0x12345670u | 0b10u, 2), 0b01u);
  EXPECT_EQ(internal::ReverseLastNBits(0xabcdef00u | 0b11u, 2), 0b11u);

  // n = 3: 0..7 bit-reversed in 3 bits; high bits are ignored.
  EXPECT_EQ(internal::ReverseLastNBits(0x76543210u | 0b001u, 3), 0b100u);
  EXPECT_EQ(internal::ReverseLastNBits(0xf0e1d2c0u | 0b010u, 3), 0b010u);
  EXPECT_EQ(internal::ReverseLastNBits(0x89abcde0u | 0b011u, 3), 0b110u);
  EXPECT_EQ(internal::ReverseLastNBits(0x31415920u | 0b100u, 3), 0b001u);
  EXPECT_EQ(internal::ReverseLastNBits(0x27182818u | 0b001u, 3), 0b100u);

  // Reversing the lowest n bits twice recovers the original lowest n bits
  // (with upper bits cleared), and single bit b maps to bit n - 1 - b.
  for (uint32_t n = 1; n <= 32; ++n) {
    const uint32_t mask = n == 32 ? 0xffffffffu : ((uint32_t{1} << n) - 1);
    const uint32_t high_garbage = 0xa5c3f19eu & ~mask;
    for (uint32_t b = 0; b < n; ++b) {
      EXPECT_EQ(
          internal::ReverseLastNBits(high_garbage | (uint32_t{1} << b), n),
          uint32_t{1} << (n - 1 - b));
    }
    const uint32_t sample = 0x12345678u;
    EXPECT_EQ(internal::ReverseLastNBits(
                  high_garbage | internal::ReverseLastNBits(sample, n), n),
              sample & mask);
  }
}

TEST(GlooCollectives, RepeatedCollectivesAndRunIds) {
  std::vector<GlobalDeviceId> global_devices = {GlobalDeviceId(0),
                                                GlobalDeviceId(1)};
  auto kv_store = std::make_shared<xla::InMemoryKeyValueStore>();
  std::vector<absl::Status> statuses(2, absl::OkStatus());

  {
    tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "RepeatedTags", 2);
    for (int rank = 0; rank < 2; ++rank) {
      thread_pool.Schedule([rank, &statuses, &kv_store, &global_devices]() {
        auto comm_or = GetCommunicator(global_devices, kv_store, rank);
        if (!comm_or.ok()) {
          statuses[rank] = comm_or.status();
          return;
        }
        Communicator* comm = comm_or->get();

        auto run_all_reduce = [&](RunId run_id, int64_t op_id,
                                  int32_t value) -> absl::StatusOr<int32_t> {
          std::vector<int32_t> in = {value};
          std::vector<int32_t> out = {0};
          RendezvousKey key(run_id, global_devices, global_devices.size(),
                            RendezvousKey::kCrossReplica, op_id);
          CpuCollectives::Executor executor(key, kTimeout);
          ABSL_RETURN_IF_ERROR(comm->AllReduce(AsDeviceMemory(in),
                                          AsDeviceMemory(out), S32, 1,
                                          ReductionKind::SUM, executor)
                              .Await());
          return out[0];
        };

        for (int iter = 0; iter < 3; ++iter) {
          for (int64_t op_id : {int64_t{10}, int64_t{20}}) {
            int32_t input =
                (rank + 1) * 100 + iter * 10 + static_cast<int32_t>(op_id);
            int32_t expected = 300 + 2 * iter * 10 + 2 * op_id;
            auto out_or = run_all_reduce(RunId(1), op_id, input);
            if (!out_or.ok()) {
              statuses[rank] = out_or.status();
              return;
            }
            if (*out_or != expected) {
              statuses[rank] = absl::InternalError("AllReduce mismatch");
              return;
            }
          }
        }

        // Interleaving another RunId preserves per-op loop counters for each
        // active RunId rather than resetting mid-run.
        for (int iter = 0; iter < 2; ++iter) {
          for (RunId run_id : {RunId(2), RunId(3)}) {
            auto out_or =
                run_all_reduce(run_id, /*op_id=*/10, (rank + 1) * 7 + iter);
            if (!out_or.ok()) {
              statuses[rank] = out_or.status();
              return;
            }
            if (*out_or != 21 + 2 * iter) {
              statuses[rank] = absl::InternalError(
                  "AllReduce mismatch on interleaved RunId");
              return;
            }
          }
        }
      });
    }
  }

  for (int rank = 0; rank < 2; ++rank) {
    TF_ASSERT_OK(statuses[rank]);
  }
}

// Checks that two ranks calling different collectives (different op_id) do not
// match each other's messages and instead time out.
TEST(GlooCollectives, MismatchedOpIdTimesOut) {
  std::vector<GlobalDeviceId> global_devices = {GlobalDeviceId(0),
                                                GlobalDeviceId(1)};
  auto kv_store = std::make_shared<xla::InMemoryKeyValueStore>();
  std::vector<absl::Status> statuses(2, absl::OkStatus());

  {
    tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "MismatchedOpId",
                                        2);
    for (int rank = 0; rank < 2; ++rank) {
      thread_pool.Schedule([rank, &statuses, &kv_store, &global_devices]() {
        auto comm_or = GetCommunicator(global_devices, kv_store, rank);
        if (!comm_or.ok()) {
          statuses[rank] = comm_or.status();
          return;
        }
        std::vector<int32_t> in = {rank + 1};
        std::vector<int32_t> out = {0};
        const int64_t op_id = (rank == 0) ? 100 : 200;
        RendezvousKey key(RunId(1), global_devices, global_devices.size(),
                          RendezvousKey::kCrossReplica, op_id);
        CpuCollectives::Executor executor(key, absl::Milliseconds(200));
        const RankId peer(1 - rank);
        std::vector<RankId> targets = {peer};
        statuses[rank] =
            comm_or.value()
                ->CollectivePermute(AsDeviceMemory(in), AsDeviceMemory(out),
                                    S32, 1, peer, targets, executor)
                .Await();
      });
    }
  }

  EXPECT_FALSE(statuses[0].ok());
  EXPECT_FALSE(statuses[1].ok());
}

// Checks that two ranks in different program runs (different RunId) do not
// match each other's messages and instead time out.
TEST(GlooCollectives, MismatchedRunIdTimesOut) {
  std::vector<GlobalDeviceId> global_devices = {GlobalDeviceId(0),
                                                GlobalDeviceId(1)};
  auto kv_store = std::make_shared<xla::InMemoryKeyValueStore>();
  std::vector<absl::Status> statuses(2, absl::OkStatus());

  {
    tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "MismatchedRunId",
                                        2);
    for (int rank = 0; rank < 2; ++rank) {
      thread_pool.Schedule([rank, &statuses, &kv_store, &global_devices]() {
        auto comm_or = GetCommunicator(global_devices, kv_store, rank);
        if (!comm_or.ok()) {
          statuses[rank] = comm_or.status();
          return;
        }
        std::vector<int32_t> in = {rank + 1};
        std::vector<int32_t> out = {0};
        const RunId run_id(rank == 0 ? 1 : 2);
        RendezvousKey key(run_id, global_devices, global_devices.size(),
                          RendezvousKey::kCrossReplica, /*op_id=*/100);
        CpuCollectives::Executor executor(key, absl::Milliseconds(200));
        const RankId peer(1 - rank);
        std::vector<RankId> targets = {peer};
        statuses[rank] =
            comm_or.value()
                ->CollectivePermute(AsDeviceMemory(in), AsDeviceMemory(out),
                                    S32, 1, peer, targets, executor)
                .Await();
      });
    }
  }

  EXPECT_FALSE(statuses[0].ok());
  EXPECT_FALSE(statuses[1].ok());
}

// Checks that two ranks on different calls of the same collective (different
// loop_counter, with the same RunId and op_id) do not match each other's
// messages and instead time out.
TEST(GlooCollectives, MismatchedLoopCounterTimesOut) {
  std::vector<GlobalDeviceId> global_devices = {GlobalDeviceId(0),
                                                GlobalDeviceId(1)};
  auto kv_store = std::make_shared<xla::InMemoryKeyValueStore>();
  std::vector<absl::Status> statuses(2, absl::OkStatus());

  {
    tsl::thread::ThreadPool thread_pool(tsl::Env::Default(),
                                        "MismatchedLoopCounter", 2);
    for (int rank = 0; rank < 2; ++rank) {
      thread_pool.Schedule([rank, &statuses, &kv_store, &global_devices]() {
        auto comm_or = GetCommunicator(global_devices, kv_store, rank);
        if (!comm_or.ok()) {
          statuses[rank] = comm_or.status();
          return;
        }
        std::vector<int32_t> in = {rank + 1};
        std::vector<int32_t> out = {0};
        RendezvousKey key(RunId(1), global_devices, global_devices.size(),
                          RendezvousKey::kCrossReplica, /*op_id=*/100);
        CpuCollectives::Executor executor(key, absl::Milliseconds(200));

        // Advance rank 0's loop counter for (RunId(1), op_id=100) by running a
        // local-only CollectivePermute first.
        if (rank == 0) {
          std::vector<RankId> empty_targets;
          absl::Status advance =
              comm_or.value()
                  ->CollectivePermute(AsDeviceMemory(in), AsDeviceMemory(out),
                                      S32, 1, /*source_rank=*/std::nullopt,
                                      empty_targets, executor)
                  .Await();
          if (!advance.ok()) {
            statuses[rank] = advance;
            return;
          }
        }

        const RankId peer(1 - rank);
        std::vector<RankId> targets = {peer};
        statuses[rank] =
            comm_or.value()
                ->CollectivePermute(AsDeviceMemory(in), AsDeviceMemory(out),
                                    S32, 1, peer, targets, executor)
                .Await();
      });
    }
  }

  EXPECT_FALSE(statuses[0].ok());
  EXPECT_FALSE(statuses[1].ok());
}

}  // namespace
}  // namespace xla::cpu
