/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_format.h"
#include "tensorflow/core/framework/allocator.h"
#include "tensorflow/core/framework/control_flow.h"
#include "tensorflow/core/framework/device.h"
#include "tensorflow/core/framework/device_factory.h"
#include "tensorflow/core/framework/fake_input.h"
#include "tensorflow/core/framework/node_def.pb.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/kernels/ops_testutil.h"
#include "tensorflow/core/platform/bfloat16.h"
#include "tensorflow/core/platform/byte_order.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/platform/test_benchmark.h"  // IWYU pragma: keep
#include "tensorflow/core/platform/tstring.h"
#include "tensorflow/core/public/session_options.h"
#include "tensorflow/core/public/version.h"

namespace tensorflow {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

// Generates deterministic pseudo-random bytes of length `num_bytes`.
tstring MakePatternString(size_t num_bytes, uint32_t seed) {
  tstring out;
  out.resize_uninitialized(num_bytes);
  char* data = out.mdata();
  uint32_t state = seed == 0 ? 0x12345678u : seed;
  for (size_t i = 0; i < num_bytes; ++i) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    // Avoid zero bytes so missing zero-padding bugs are always caught.
    data[i] = static_cast<char>((state & 0xFEu) | 0x01u);
  }
  return out;
}

// Byte-by-byte reference oracle matching DecodePaddedRaw semantics:
// truncate or zero-extend each input string to `fixed_length`, then when
// `swap_endian && elem_size > 1`, reverse bytes within each `elem_size`-byte
// element independently.
std::vector<char> ReferenceDecodePaddedRaw(const std::vector<tstring>& inputs,
                                           int32_t fixed_length,
                                           size_t elem_size, bool swap_endian) {
  const size_t fixed_len = static_cast<size_t>(fixed_length);
  std::vector<char> out(inputs.size() * fixed_len, 0);
  std::vector<char> padded(fixed_len, 0);
  for (size_t row = 0; row < inputs.size(); ++row) {
    const tstring& in = inputs[row];
    const size_t to_copy = std::min(in.size(), fixed_len);
    char* dst = out.data() + row * fixed_len;
    if (!swap_endian || elem_size == 1) {
      std::copy_n(in.data(), to_copy, dst);
    } else {
      std::fill(padded.begin(), padded.end(), 0);
      std::copy_n(in.data(), to_copy, padded.begin());
      for (size_t off = 0; off < fixed_len; off += elem_size) {
        for (size_t b = 0; b < elem_size; ++b) {
          dst[off + b] = padded[off + (elem_size - 1 - b)];
        }
      }
    }
  }
  return out;
}

// Computes a power-of-two ring buffer size such that the total working set is
// strictly greater than 64 MiB (exceeding L3 cache), clamped to [1, 65536].
size_t ComputePoolSize(size_t bytes_per_tensor) {
  constexpr size_t kTargetWorkingSetBytes = 64ULL << 20;  // 64 MiB
  constexpr size_t kMaxPoolSize = 65536;
  const size_t effective_bytes = std::max<size_t>(bytes_per_tensor, 64);
  const size_t min_tensors =
      std::min(kMaxPoolSize, (kTargetWorkingSetBytes / effective_bytes) + 1);
  size_t pool_size = 1;
  while (pool_size < min_tensors) {
    pool_size <<= 1;
  }
  return pool_size;
}

class DecodePaddedRawOpTest : public OpsTestBase {
 protected:
  template <typename T>
  absl::Status RunDecode(const TensorShape& input_shape,
                         const std::vector<tstring>& inputs,
                         int32_t fixed_length, bool little_endian) {
    return RunDecodeWithLengthTensor<T>(input_shape, inputs, TensorShape({}),
                                        {fixed_length}, little_endian);
  }

  template <typename T>
  absl::Status RunDecodeWithLengthTensor(
      const TensorShape& input_shape, const std::vector<tstring>& inputs,
      const TensorShape& length_shape, const std::vector<int32_t>& length_vals,
      bool little_endian) {
    node_def()->Clear();
    if (absl::Status s = NodeDefBuilder("decode_padded_raw", "DecodePaddedRaw")
                             .Input(FakeInput(DT_STRING))
                             .Input(FakeInput(DT_INT32))
                             .Attr("out_type", DataTypeToEnum<T>::v())
                             .Attr("little_endian", little_endian)
                             .Finalize(node_def());
        !s.ok()) {
      return s;
    }
    if (absl::Status s = InitOp(); !s.ok()) {
      return s;
    }
    inputs_.clear();
    for (Tensor* tensor : tensors_) {
      delete tensor;
    }
    tensors_.clear();
    AddInputFromArray<tstring>(input_shape, inputs);
    AddInputFromArray<int32_t>(length_shape, length_vals);
    return RunOpKernel();
  }

  template <typename T>
  void VerifyAgainstOracle(const TensorShape& input_shape,
                           const std::vector<tstring>& inputs,
                           int32_t fixed_length, bool little_endian) {
    ASSERT_TRUE(
        RunDecode<T>(input_shape, inputs, fixed_length, little_endian).ok());
    const Tensor* output = GetOutput(0);
    ASSERT_NE(output, nullptr);

    TensorShape expected_shape = input_shape;
    ASSERT_TRUE(expected_shape.AddDimWithStatus(fixed_length / sizeof(T)).ok());
    EXPECT_EQ(output->shape(), expected_shape);

    const bool swap_endian = little_endian != port::kLittleEndian;
    const std::vector<char> expected =
        ReferenceDecodePaddedRaw(inputs, fixed_length, sizeof(T), swap_endian);
    const auto out_bytes = output->tensor_data();
    ASSERT_EQ(out_bytes.size(), expected.size());
    if (!expected.empty()) {
      EXPECT_EQ(std::memcmp(out_bytes.data(), expected.data(), expected.size()),
                0)
          << "Mismatch for out_type=" << DataTypeString(DataTypeToEnum<T>::v())
          << ", fixed_length=" << fixed_length
          << ", little_endian=" << little_endian;
    }
  }

  template <typename T>
  void TestAllRemaindersForType() {
    constexpr int32_t kElemSize = static_cast<int32_t>(sizeof(T));
    constexpr int32_t kFixedLength = 4 * kElemSize;
    std::vector<tstring> inputs;
    // Empty input.
    inputs.push_back("");
    // Every partial length and remainder across multiple elements.
    for (int32_t full_elems = 0; full_elems <= 3; ++full_elems) {
      for (int32_t rem = 0; rem < kElemSize; ++rem) {
        const size_t len = static_cast<size_t>(full_elems * kElemSize + rem);
        inputs.push_back(
            MakePatternString(len, 0xA1B2C3D4u + static_cast<uint32_t>(len)));
      }
    }
    // Exact fit and over-length truncation.
    inputs.push_back(MakePatternString(kFixedLength, 0x11223344u));
    inputs.push_back(MakePatternString(kFixedLength + 1, 0x55667788u));
    inputs.push_back(MakePatternString(kFixedLength + kElemSize + 3, 0x99AAu));

    const TensorShape shape({static_cast<int64_t>(inputs.size())});
    // Host endianness and swapped endianness.
    VerifyAgainstOracle<T>(shape, inputs, kFixedLength, port::kLittleEndian);
    VerifyAgainstOracle<T>(shape, inputs, kFixedLength, !port::kLittleEndian);

    // Single-element fixed_length with every partial remainder.
    std::vector<tstring> single_elem_inputs;
    for (int32_t rem = 0; rem <= kElemSize + 1; ++rem) {
      single_elem_inputs.push_back(
          MakePatternString(static_cast<size_t>(rem), 0xDEAD0001u + rem));
    }
    const TensorShape single_shape(
        {static_cast<int64_t>(single_elem_inputs.size())});
    VerifyAgainstOracle<T>(single_shape, single_elem_inputs, kElemSize,
                           port::kLittleEndian);
    VerifyAgainstOracle<T>(single_shape, single_elem_inputs, kElemSize,
                           !port::kLittleEndian);
  }
};

TEST_F(DecodePaddedRawOpTest, BasicExactPartialTruncateAndEmpty) {
  const std::vector<tstring> inputs = {
      "",
      MakePatternString(1, 0x01u),
      MakePatternString(4, 0x02u),
      MakePatternString(7, 0x03u),
      MakePatternString(16, 0x04u),
      MakePatternString(23, 0x05u),
      "",
  };
  VerifyAgainstOracle<int32_t>(TensorShape({7}), inputs, /*fixed_length=*/16,
                               port::kLittleEndian);
  VerifyAgainstOracle<int32_t>(TensorShape({7}), inputs, /*fixed_length=*/16,
                               !port::kLittleEndian);
}

TEST_F(DecodePaddedRawOpTest, ZeroElementInputTensor) {
  VerifyAgainstOracle<int32_t>(TensorShape({0}), {}, /*fixed_length=*/16,
                               port::kLittleEndian);
  VerifyAgainstOracle<int32_t>(TensorShape({0}), {}, /*fixed_length=*/16,
                               !port::kLittleEndian);
  VerifyAgainstOracle<int64_t>(TensorShape({2, 0}), {}, /*fixed_length=*/16,
                               !port::kLittleEndian);
}

TEST_F(DecodePaddedRawOpTest, MultiDimensionalInput) {
  const std::vector<tstring> inputs = {
      MakePatternString(16, 1), MakePatternString(5, 2),
      MakePatternString(0, 3),  MakePatternString(20, 4),
      MakePatternString(11, 5), MakePatternString(12, 6),
  };
  VerifyAgainstOracle<int32_t>(TensorShape({2, 3}), inputs, /*fixed_length=*/16,
                               port::kLittleEndian);
  VerifyAgainstOracle<int32_t>(TensorShape({2, 3}), inputs, /*fixed_length=*/16,
                               !port::kLittleEndian);
}

TEST_F(DecodePaddedRawOpTest, ValidationErrors) {
  const std::vector<tstring> inputs = {MakePatternString(8, 1)};

  EXPECT_THAT(RunDecode<int32_t>(TensorShape({1}), inputs, /*fixed_length=*/0,
                                 port::kLittleEndian),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must be greater than zero")));
  EXPECT_THAT(RunDecode<int32_t>(TensorShape({1}), inputs, /*fixed_length=*/-4,
                                 port::kLittleEndian),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must be greater than zero")));
  EXPECT_THAT(RunDecode<int32_t>(TensorShape({1}), inputs, /*fixed_length=*/6,
                                 port::kLittleEndian),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must be a multiple of the size")));
  EXPECT_THAT(
      RunDecodeWithLengthTensor<int32_t>(
          TensorShape({1}), inputs, TensorShape({1}), {8}, port::kLittleEndian),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("k must be scalar")));
  EXPECT_THAT(RunDecodeWithLengthTensor<int32_t>(TensorShape({1}), inputs,
                                                 TensorShape({2}), {8, 8},
                                                 port::kLittleEndian),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("k must be scalar")));
}

TEST_F(DecodePaddedRawOpTest, GoldenPartialElementEndianSwap) {
  // Matches parsing_ops_test.py: "\x01\x23" zero-extends to 4 bytes before
  // endian conversion, yielding 0x00002301 (LE) and 0x01230000 (BE), with
  // any remaining element slot zeroed.
  const std::vector<tstring> inputs = {tstring("\x01\x23", 2)};

  ASSERT_TRUE(RunDecode<int32_t>(TensorShape({1}), inputs, /*fixed_length=*/8,
                                 /*little_endian=*/true)
                  .ok());
  ASSERT_EQ(GetOutput(0)->shape(), TensorShape({1, 2}));
  EXPECT_EQ(GetOutput(0)->flat_inner_dims<int32_t>()(0, 0), 0x00002301);
  EXPECT_EQ(GetOutput(0)->flat_inner_dims<int32_t>()(0, 1), 0);

  ASSERT_TRUE(RunDecode<int32_t>(TensorShape({1}), inputs, /*fixed_length=*/8,
                                 /*little_endian=*/false)
                  .ok());
  ASSERT_EQ(GetOutput(0)->shape(), TensorShape({1, 2}));
  EXPECT_EQ(GetOutput(0)->flat_inner_dims<int32_t>()(0, 0), 0x01230000);
  EXPECT_EQ(GetOutput(0)->flat_inner_dims<int32_t>()(0, 1), 0);
}

TEST_F(DecodePaddedRawOpTest, AllRemaindersByWidth) {
  TestAllRemaindersForType<uint8_t>();
  TestAllRemaindersForType<uint16_t>();
  TestAllRemaindersForType<int32_t>();
  TestAllRemaindersForType<int64_t>();
  TestAllRemaindersForType<bfloat16>();
  TestAllRemaindersForType<float>();
}

// `test_benchmark.h` provides `BENCHMARK` and `::benchmark::State` without
// re-exporting the internal headers that define them (`registration.h`,
// `state.h`), which do not exist in the benchmark release that open-source
// TensorFlow builds with.
// NOLINTBEGIN(misc-include-cleaner)
template <typename T>
void RunDecodePaddedRawBenchmark(::benchmark::State& state, bool swap_endian) {
  const int64_t batch = state.range(0);
  const int64_t fixed_length = state.range(1);
  const int64_t fill_pct = state.range(2);
  CHECK_GT(batch, 0);
  CHECK_GT(fixed_length, 0);
  CHECK_EQ(fixed_length % static_cast<int64_t>(sizeof(T)), 0);
  CHECK_GE(fill_pct, 0);
  CHECK_LE(fill_pct, 100);

  const size_t row_bytes = static_cast<size_t>((fixed_length * fill_pct) / 100);
  const tstring sample = MakePatternString(row_bytes, 0x31415926u);

  const size_t bytes_per_tensor =
      static_cast<size_t>(batch) * (row_bytes + sizeof(tstring));
  const size_t pool_size = ComputePoolSize(bytes_per_tensor);
  const size_t pool_mask = pool_size - 1;

  std::vector<Tensor> input_pool;
  input_pool.reserve(pool_size);
  for (size_t pool_idx = 0; pool_idx < pool_size; ++pool_idx) {
    Tensor input_tensor(DT_STRING, TensorShape({batch}));
    auto flat = input_tensor.flat<tstring>();
    for (int64_t i = 0; i < batch; ++i) {
      flat(i).assign(sample.data(), sample.size());
      if (row_bytes > 0) {
        flat(i).mdata()[0] = static_cast<char>((pool_idx + i) & 0xFF);
      }
    }
    input_pool.push_back(std::move(input_tensor));
  }

  Tensor fixed_length_tensor(DT_INT32, TensorShape({}));
  fixed_length_tensor.scalar<int32_t>()() = static_cast<int32_t>(fixed_length);

  std::unique_ptr<Device> device(
      DeviceFactory::NewDevice("CPU", {}, "/job:a/replica:0/task:0"));

  const bool little_endian =
      swap_endian ? !port::kLittleEndian : port::kLittleEndian;
  NodeDef node_def;
  CHECK_OK(NodeDefBuilder("decode_padded_raw", "DecodePaddedRaw")
               .Input(FakeInput(DT_STRING))
               .Input(FakeInput(DT_INT32))
               .Attr("out_type", DataTypeToEnum<T>::v())
               .Attr("little_endian", little_endian)
               .Finalize(&node_def));
  absl::Status status;
  std::unique_ptr<OpKernel> op(CreateOpKernel(DEVICE_CPU, device.get(),
                                              cpu_allocator(), node_def,
                                              TF_GRAPH_DEF_VERSION, &status));
  CHECK_OK(status);

  absl::InlinedVector<TensorValue, 4> inputs = {
      {nullptr, &input_pool[0]},
      {nullptr, &fixed_length_tensor},
  };
  OpKernelContext::Params params;
  params.device = device.get();
  params.frame_iter = FrameAndIter(0, 0);
  params.inputs = inputs;
  params.op_kernel = op.get();
  std::vector<AllocatorAttributes> attrs;
  test::SetOutputAttrs(&params, &attrs);

  OpKernelContext ctx(&params);
  // Warmup and sanity check outside timed loop.
  op->Compute(&ctx);
  CHECK_OK(ctx.status());
  Tensor* warmup_out = ctx.release_output(0).tensor;
  CHECK_EQ(warmup_out->tensor_data().size(),
           static_cast<size_t>(batch * fixed_length));
  delete warmup_out;

  size_t iter = 0;
  for (auto _ : state) {
    inputs[0].tensor = &input_pool[iter++ & pool_mask];
    op->Compute(&ctx);
    DCHECK_OK(ctx.status());
    Tensor* out = ctx.release_output(0).tensor;
    const T* out_data = out->flat_inner_dims<T>().data();
    tensorflow::testing::DoNotOptimize(out_data);
    delete out;
  }

  const int64_t total_iters = static_cast<int64_t>(state.iterations());
  state.SetItemsProcessed(batch * total_iters);
  state.SetBytesProcessed(batch * fixed_length * total_iters);
  state.SetLabel(absl::StrFormat("batch:%d,fixed:%d,fill:%d%%,pool:%zu", batch,
                                 fixed_length, fill_pct, pool_size));
}

void BM_DecodePaddedRaw_Native(::benchmark::State& state) {
  RunDecodePaddedRawBenchmark<int32_t>(state, /*swap_endian=*/false);
}
BENCHMARK(BM_DecodePaddedRaw_Native)
    ->Args({1, 4096, 100})
    ->Args({64, 4096, 100})
    ->Args({64, 4096, 50})
    ->Args({64, 4096, 10})
    ->Args({64, 4096, 0})
    ->Args({16, 65536, 100})
    ->Args({16, 65536, 50})
    ->Args({4, 524288, 100})
    ->Args({4, 524288, 50});

void BM_DecodePaddedRaw_Swap_Int32(::benchmark::State& state) {
  RunDecodePaddedRawBenchmark<int32_t>(state, /*swap_endian=*/true);
}
BENCHMARK(BM_DecodePaddedRaw_Swap_Int32)
    ->Args({64, 4096, 100})
    ->Args({64, 4096, 50})
    ->Args({16, 65536, 100})
    ->Args({16, 65536, 50});

void BM_DecodePaddedRaw_Swap_Int64(::benchmark::State& state) {
  RunDecodePaddedRawBenchmark<int64_t>(state, /*swap_endian=*/true);
}
BENCHMARK(BM_DecodePaddedRaw_Swap_Int64)
    ->Args({64, 4096, 100})
    ->Args({64, 4096, 50})
    ->Args({16, 65536, 100})
    ->Args({16, 65536, 50});
// NOLINTEND(misc-include-cleaner)

}  // namespace
}  // namespace tensorflow
