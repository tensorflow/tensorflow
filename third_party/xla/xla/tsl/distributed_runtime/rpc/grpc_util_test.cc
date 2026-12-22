/* Copyright 2017 The TensorFlow Authors. All Rights Reserved.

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

#include "xla/tsl/distributed_runtime/rpc/grpc_util.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "grpc/grpc_security_constants.h"
#include "grpcpp/generic/generic_stub.h"
#include "grpcpp/grpcpp.h"
#include "grpcpp/security/credentials.h"
#include "xla/tsl/distributed_runtime/rpc/grpc_state.h"
#include "xla/tsl/distributed_runtime/rpc/test_request.pb.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/tsl/util/proto/proto_matchers.h"

namespace tsl {
namespace {

using tsl::proto_testing::EqualsProto;
using tsl::test::TestRequest;

std::string ToString(const grpc::ByteBuffer& buf) {
  std::vector<grpc::Slice> slices;
  CHECK(buf.Dump(&slices).ok());
  std::string result;
  for (const grpc::Slice& s : slices) {
    result.append(reinterpret_cast<const char*>(s.begin()), s.size());
  }
  return result;
}

// Return a ByteBuffer that contains str split up into num_slices slices.
grpc::ByteBuffer MakeBuffer(const std::string& str, int num_slices) {
  // Convert to a ByteBuffer.
  std::vector<::grpc::Slice> slices;
  const size_t per_slice = (str.size() + num_slices - 1) / num_slices;
  for (size_t pos = 0; pos < str.size();) {
    const size_t n = std::min(str.size() - pos, per_slice);
    slices.emplace_back(&str[pos], n);
    pos += n;
  }
  if (slices.empty()) {
    slices.emplace_back();
  }
  return ::grpc::ByteBuffer(&slices[0], slices.size());
}

// Make a proto with approximately the specified length.
TestRequest MakeProto(int size) {
  int approx_size = 0;
  TestRequest proto;
  int index = 0;
  while (approx_size < size) {
    int item_size = std::min(size - approx_size, 1024);
    proto.add_data(std::string(item_size, 'a' + static_cast<char>(index % 26)));
    approx_size += item_size + 3;  // +3 for encoding overhead.
    index++;
  }
  return proto;
}

TEST(PayloadSerialization, PayloadsAreTransmitted) {
  absl::Status status = absl::InvalidArgumentError("invalid arg message");
  status.SetPayload("a", absl::Cord("\\xFF\\x02\\x03"));
  absl::Status status_recovered = FromGrpcStatus(ToGrpcStatus(status));

  ASSERT_TRUE(status_recovered.GetPayload("a").has_value());
  EXPECT_EQ(status_recovered.GetPayload("a").value(), "\\xFF\\x02\\x03");
}

TEST(PayloadSerialization, PayloadsCorrupted) {
  ::grpc::Status status(
      ::grpc::StatusCode::INVALID_ARGUMENT, "invalid arg message",
      "string that can not be serialized to the GrpcPayloadContainer proto");

  absl::Status converted = FromGrpcStatus(status);
  EXPECT_TRUE(converted.GetPayload(kGrpcPayloadsLost).has_value());
}

TEST(GrpcProto, Unparse) {
  TestRequest proto;
  proto.add_data("hello");
  proto.add_data("world");
  grpc::ByteBuffer buf;
  ASSERT_TRUE(GrpcMaybeUnparseProto(proto, &buf).ok());
  TestRequest parsed;
  ASSERT_TRUE(parsed.ParseFromString(ToString(buf)));
  ASSERT_THAT(parsed, EqualsProto(proto));
}

TEST(GrpcProto, UnparseToString) {
  TestRequest proto;
  proto.add_data("hello");
  proto.add_data("world");
  std::string str;
  CHECK(proto.SerializeToString(&str));
  grpc::ByteBuffer buf;
  ASSERT_TRUE(GrpcMaybeUnparseProto(str, &buf).ok());
  TestRequest parsed;
  ASSERT_TRUE(parsed.ParseFromString(ToString(buf)));
  ASSERT_THAT(parsed, EqualsProto(proto));
}

TEST(GrpcProto, UnparseByteBufferRejectsUninitialized) {
  ::grpc::ByteBuffer empty;
  ::grpc::ByteBuffer dst;
  EXPECT_FALSE(empty.Valid());
  ::grpc::Status status = GrpcMaybeUnparseProto(empty, &dst);
  EXPECT_EQ(status.error_code(), ::grpc::StatusCode::INTERNAL);
}

TEST(GrpcProto, UnparseByteBufferEmptySerializedProto) {
  // A default/empty proto serializes to a valid zero-length ByteBuffer
  // (distinct from an uninitialized ByteBuffer where Valid() is false).
  TestRequest empty_proto;
  ::grpc::ByteBuffer src;
  ASSERT_TRUE(GrpcMaybeUnparseProto(empty_proto, &src).ok());
  ASSERT_TRUE(src.Valid());
  EXPECT_EQ(src.Length(), 0);

  ::grpc::ByteBuffer dst;
  ASSERT_TRUE(GrpcMaybeUnparseProto(src, &dst).ok());
  ASSERT_TRUE(dst.Valid());
  EXPECT_EQ(dst.Length(), 0);

  TestRequest parsed;
  ASSERT_TRUE(GrpcMaybeParseProto(&dst, &parsed));
  EXPECT_THAT(parsed, EqualsProto(empty_proto));
}

TEST(GrpcProto, UnparseByteBufferZeroCopyAndRoundTrip) {
  // Use a multi-MiB proto so gRPC allocates heap-backed ref-counted slices
  // (larger than GRPC_SLICE_INLINED_SIZE) instead of inlining payload bytes.
  const TestRequest proto = MakeProto(4 << 20);
  ::grpc::ByteBuffer src;
  ASSERT_TRUE(GrpcMaybeUnparseProto(proto, &src).ok());
  ASSERT_TRUE(src.Valid());

  std::vector<::grpc::Slice> src_slices;
  ASSERT_TRUE(src.Dump(&src_slices).ok());
  ASSERT_FALSE(src_slices.empty());
  std::vector<const uint8_t*> src_ptrs;
  src_ptrs.reserve(src_slices.size());
  for (const auto& slice : src_slices) {
    src_ptrs.push_back(slice.begin());
  }

  // Shallow-copy concurrently from multiple threads to verify thread-safe
  // slice ref-counting (including under TSAN) and zero payload byte copying.
  constexpr int kNumCopies = 8;
  std::vector<::grpc::ByteBuffer> copies(kNumCopies);
  std::vector<std::unique_ptr<Thread>> threads;
  threads.reserve(kNumCopies);
  for (int i = 0; i < kNumCopies; ++i) {
    threads.emplace_back(Env::Default()->StartThread(
        ThreadOptions{}, "copy_byte_buffer", [&src, &dst = copies[i]]() {
          ::grpc::Status s = GrpcMaybeUnparseProto(src, &dst);
          EXPECT_TRUE(s.ok()) << s.error_message();
        }));
  }
  threads.clear();

  for (int i = 0; i < kNumCopies; ++i) {
    ASSERT_TRUE(copies[i].Valid());
    EXPECT_EQ(copies[i].Length(), src.Length());
    std::vector<::grpc::Slice> dst_slices;
    ASSERT_TRUE(copies[i].Dump(&dst_slices).ok());
    ASSERT_EQ(dst_slices.size(), src_slices.size());
    int heap_slices = 0;
    for (size_t s = 0; s < dst_slices.size(); ++s) {
      EXPECT_EQ(dst_slices[s].size(), src_slices[s].size());
      // Heap-backed slices share identical backing addresses (zero copy).
      if (dst_slices[s].size() > 64) {
        ++heap_slices;
        EXPECT_EQ(dst_slices[s].begin(), src_ptrs[s]);
      }
    }
    EXPECT_GT(heap_slices, 0);
  }

  // Self-assignment must succeed without leaking or corrupting the buffer.
  ASSERT_TRUE(GrpcMaybeUnparseProto(copies[0], &copies[0]).ok());
  ASSERT_TRUE(copies[0].Valid());

  // Destroying the original ByteBuffer leaves all shallow copies valid because
  // gRPC ref-counts each underlying slice.
  src_slices.clear();
  src.Clear();
  EXPECT_FALSE(src.Valid());

  TestRequest parsed;
  ASSERT_TRUE(GrpcMaybeParseProto(&copies[0], &parsed));
  ASSERT_EQ(parsed.data_size(), proto.data_size());
  EXPECT_EQ(parsed.ByteSizeLong(), proto.ByteSizeLong());
  EXPECT_EQ(parsed.data(0), proto.data(0));
  EXPECT_EQ(parsed.data(parsed.data_size() - 1),
            proto.data(proto.data_size() - 1));
}

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : name_(name) {
    const char* old = std::getenv(name);
    if (old != nullptr) {
      had_old_ = true;
      old_value_ = old;
    }
    tsl::setenv(name, value, /*overwrite=*/1);
  }
  ~ScopedEnvVar() {
    if (had_old_) {
      tsl::setenv(name_.c_str(), old_value_.c_str(), /*overwrite=*/1);
    } else {
      tsl::unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  bool had_old_ = false;
  std::string old_value_;
};

TEST(RPCStateTest, InvalidFailFastInvokesDoneOnceWithoutStartingCall) {
  ScopedEnvVar invalid_fail_fast("GRPC_FAIL_FAST", "invalid_value");
  auto channel = ::grpc::CreateChannel(
      "127.0.0.1:1", ::grpc::experimental::LocalCredentials(LOCAL_TCP));
  ::grpc::GenericStub stub(channel);
  ::grpc::CompletionQueue cq;

  // Verify both the protobuf::Message and pre-serialized ByteBuffer ctors.
  {
    TestRequest req;
    req.add_data("hello");
    auto resp = std::make_unique<TestRequest>();
    absl::Status got_status;
    std::atomic<int> calls{0};
    new RPCState<TestRequest>(
        &stub, &cq, "/test.Service/Call", req, resp.get(),
        [&](const absl::Status& s) {
          // Free response inside done so ASAN catches any write after callback.
          resp.reset();
          got_status = s;
          calls.fetch_add(1, std::memory_order_relaxed);
        },
        /*call_opts=*/nullptr, /*threadpool=*/nullptr);
    EXPECT_EQ(calls.load(std::memory_order_relaxed), 1);
    EXPECT_EQ(got_status.code(), absl::StatusCode::kInvalidArgument);
  }
  {
    TestRequest req;
    req.add_data("hello");
    ::grpc::ByteBuffer req_buf;
    ASSERT_TRUE(GrpcMaybeUnparseProto(req, &req_buf).ok());
    auto resp = std::make_unique<TestRequest>();
    absl::Status got_status;
    std::atomic<int> calls{0};
    new RPCState<TestRequest>(
        &stub, &cq, "/test.Service/Call", req_buf, resp.get(),
        [&](const absl::Status& s) {
          resp.reset();
          got_status = s;
          calls.fetch_add(1, std::memory_order_relaxed);
        },
        /*call_opts=*/nullptr, /*threadpool=*/nullptr);
    EXPECT_EQ(calls.load(std::memory_order_relaxed), 1);
    EXPECT_EQ(got_status.code(), absl::StatusCode::kInvalidArgument);
  }

  // Confirm no RPC tag was ever started on the completion queue.
  cq.Shutdown();
  void* tag = nullptr;
  bool ok = false;
  EXPECT_FALSE(cq.Next(&tag, &ok));
}

TEST(RPCStateTest, UninitializedByteBufferInvokesDoneOnceWithInternalError) {
  auto channel = ::grpc::CreateChannel(
      "127.0.0.1:1", ::grpc::experimental::LocalCredentials(LOCAL_TCP));
  ::grpc::GenericStub stub(channel);
  ::grpc::CompletionQueue cq;

  ::grpc::ByteBuffer uninitialized;
  ASSERT_FALSE(uninitialized.Valid());
  auto resp = std::make_unique<TestRequest>();
  absl::Status got_status;
  std::atomic<int> calls{0};
  new RPCState<TestRequest>(
      &stub, &cq, "/test.Service/Call", uninitialized, resp.get(),
      [&](const absl::Status& s) {
        resp.reset();
        got_status = s;
        calls.fetch_add(1, std::memory_order_relaxed);
      },
      /*call_opts=*/nullptr, /*threadpool=*/nullptr);
  EXPECT_EQ(calls.load(std::memory_order_relaxed), 1);
  EXPECT_EQ(got_status.code(), absl::StatusCode::kInternal);

  cq.Shutdown();
  void* tag = nullptr;
  bool ok = false;
  EXPECT_FALSE(cq.Next(&tag, &ok));
}

TEST(GrpcProto, Parse) {
  // Test with serialization broken up into a bunch of slices.
  struct Case {
    int length;
    int slices;
  };
  for (Case c : std::vector<Case>{
           {0, 1},
           {20, 1},
           {100, 1},
           {1 << 20, 1},
           {100, 5},
           {10000, 50},
       }) {
    TestRequest proto = MakeProto(c.length);
    ::grpc::ByteBuffer src = MakeBuffer(proto.SerializeAsString(), c.slices);
    TestRequest parsed;
    ASSERT_TRUE(GrpcMaybeParseProto(&src, &parsed))
        << c.length << " " << c.slices;
    ASSERT_THAT(parsed, EqualsProto(proto));
  }
}

TEST(GrpcProto, ParseFromString) {
  // Test with serialization broken up into a bunch of slices.
  struct Case {
    int length;
    int slices;
  };
  for (Case c : std::vector<Case>{
           {0, 1},
           {20, 1},
           {100, 1},
           {1 << 20, 1},
           {100, 5},
           {10000, 50},
       }) {
    TestRequest proto = MakeProto(c.length);
    ::grpc::ByteBuffer src = MakeBuffer(proto.SerializeAsString(), c.slices);
    std::string parsed_str;
    TestRequest parsed;
    ASSERT_TRUE(GrpcMaybeParseProto(&src, &parsed_str))
        << c.length << " " << c.slices;
    ASSERT_TRUE(parsed.ParseFromString(parsed_str));
    ASSERT_THAT(parsed, EqualsProto(proto));
  }
}

static void BM_UnparseGrpc(::testing::benchmark::State& state) {
  const int size = state.range(0);

  auto proto = MakeProto(size);
  for (auto s : state) {
    grpc::ByteBuffer buf;
    CHECK(GrpcMaybeUnparseProto(proto, &buf).ok());
  }
}
BENCHMARK(BM_UnparseGrpc)->Arg(1)->Arg(1 << 10)->Arg(1 << 20);

static void BM_UnparseString(::testing::benchmark::State& state) {
  const int size = state.range(0);

  auto proto = MakeProto(size);

  for (auto s : state) {
    std::string buf;
    proto.SerializeToString(&buf);
  }
}
BENCHMARK(BM_UnparseString)->Arg(1)->Arg(1 << 10)->Arg(1 << 20);

static void BM_ParseGrpc(::testing::benchmark::State& state) {
  const int size = state.range(0);
  const int num_slices = state.range(1);

  TestRequest proto = MakeProto(size);
  auto buf = MakeBuffer(proto.SerializeAsString(), num_slices);

  for (auto s : state) {
    CHECK(GrpcMaybeParseProto(&buf, &proto));
  }
}
BENCHMARK(BM_ParseGrpc)
    ->ArgPair(1, 1)
    ->ArgPair(1 << 10, 1)
    ->ArgPair(1 << 10, 4)
    ->ArgPair(1 << 20, 1)
    ->ArgPair(1 << 20, 4);

static void BM_ParseString(::testing::benchmark::State& state) {
  const int size = state.range(0);

  TestRequest proto = MakeProto(size);
  std::string serial = proto.SerializeAsString();

  for (auto s : state) {
    CHECK(proto.ParseFromString(serial));
  }
}
BENCHMARK(BM_ParseString)->Arg(1)->Arg(1 << 10)->Arg(1 << 20);
}  // namespace
}  // namespace tsl
