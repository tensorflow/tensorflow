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
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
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
#include "tensorflow/core/lib/io/zlib_compression_options.h"
#include "tensorflow/core/lib/io/zlib_outputbuffer.h"
#include "tensorflow/core/platform/env.h"
#include "tensorflow/core/platform/file_system.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/platform/test_benchmark.h"  // IWYU pragma: keep
#include "tensorflow/core/platform/tstring.h"
#include "tensorflow/core/public/session_options.h"
#include "tensorflow/core/public/version.h"
// NOTE: The way zstd is packaged in TF, we cannot include it as <zstd.h>.
#include "zstd.h"  // NOLINT(build/include)

namespace tensorflow {
namespace {

using ::absl_testing::IsOk;

class WritableStringFile : public WritableFile {
 public:
  explicit WritableStringFile(std::string* data) : data_(data) {}
  ~WritableStringFile() override = default;

  absl::Status Append(absl::string_view data) override {
    data_->append(data.data(), data.size());
    return absl::OkStatus();
  }

  absl::Status Close() override { return absl::OkStatus(); }
  absl::Status Flush() override { return absl::OkStatus(); }
  absl::Status Sync() override { return absl::OkStatus(); }

  absl::Status Tell(int64_t* position) override {
    *position = data_->size();
    return absl::OkStatus();
  }

 private:
  std::string* data_;
};

// Generates deterministic compressible (~1.85x) or incompressible (~1.0x)
// test data of `num_bytes` bytes.
std::string GeneratePayload(size_t num_bytes, bool compressible) {
  std::string payload(num_bytes, '\0');
  uint32_t state = 0x12345678u;
  if (compressible) {
    // Semi-compressible payload (~1.85x compression ratio): mixes a 32-byte
    // structured template with 32 bytes of deterministic pseudo-random data per
    // 64-byte block so 512 KB uncompressed still exceeds 256 KB after
    // compression.
    constexpr absl::string_view kPattern = "tensorflow_decode_compressed_op_";
    static_assert(kPattern.size() == 32);
    for (size_t i = 0; i < num_bytes; ++i) {
      if ((i & 63) < kPattern.size()) {
        payload[i] = kPattern[i & 63];
      } else {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        payload[i] = static_cast<char>((state & 0xFF) ^ (i >> 6));
      }
    }
  } else {
    // High-entropy pseudo-random payload (~1.0x compression ratio): ensures
    // compressed size >= uncompressed size with minimal LZ77 back-reference
    // work.
    for (size_t i = 0; i < num_bytes; ++i) {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      payload[i] = static_cast<char>(state & 0xFF);
    }
  }
  return payload;
}

// Compresses `raw` using `"ZLIB"` or `"GZIP"` framing.
std::string CompressZlibOrGzip(absl::string_view raw,
                               absl::string_view compression_type) {
  std::string compressed;
  WritableStringFile file(&compressed);
  io::ZlibCompressionOptions opts = compression_type == "ZLIB"
                                        ? io::ZlibCompressionOptions::DEFAULT()
                                        : io::ZlibCompressionOptions::GZIP();
  io::ZlibOutputBuffer buffer(&file, opts.input_buffer_size,
                              opts.output_buffer_size, opts);
  CHECK_OK(buffer.Init());
  CHECK_OK(buffer.Append(raw));
  CHECK_OK(buffer.Close());
  return compressed;
}

// Compresses `raw` into a single zstd frame whose header records
// `Frame_Content_Size`, which `DecodeCompressed` requires.
std::string CompressZstd(absl::string_view raw) {
  const size_t bound = ZSTD_compressBound(raw.size());
  std::string compressed(bound, '\0');
  const size_t compressed_size = ZSTD_compress(
      compressed.data(), bound, raw.data(), raw.size(), ZSTD_CLEVEL_DEFAULT);
  CHECK(!ZSTD_isError(compressed_size))
      << "ZSTD_compress failed: " << ZSTD_getErrorName(compressed_size);
  compressed.resize(compressed_size);
  return compressed;
}

// Compresses `raw` with `compression_type` (`"ZLIB"`, `"GZIP"`, or `"ZSTD"`).
std::string CompressPayload(absl::string_view raw,
                            absl::string_view compression_type) {
  if (compression_type == "ZSTD") {
    return CompressZstd(raw);
  }
  CHECK(compression_type == "ZLIB" || compression_type == "GZIP")
      << "Unsupported compression_type: " << compression_type;
  return CompressZlibOrGzip(raw, compression_type);
}

// Computes a power-of-two ring buffer size such that the total working set is
// at least 64 MB (exceeding L3 cache), clamped to [1, 4096].
size_t ComputePoolSize(size_t bytes_per_tensor) {
  constexpr size_t kTargetWorkingSetBytes = 64ULL << 20;  // 64 MB
  constexpr size_t kMaxPoolSize = 4096;
  const size_t effective_bytes = std::max<size_t>(bytes_per_tensor, 64);
  const size_t min_tensors =
      std::min(kMaxPoolSize,
               std::max<size_t>(1, kTargetWorkingSetBytes / effective_bytes));
  size_t pool_size = 1;
  while (pool_size < min_tensors) {
    pool_size <<= 1;
  }
  return pool_size;
}

class DecodeCompressedOpTest : public OpsTestBase {
 protected:
  // Configures `DecodeCompressed` for `compression_type` and runs it on a 1-D
  // string tensor populated from `input_values`.
  absl::Status RunDecode(absl::string_view compression_type,
                         const std::vector<tstring>& input_values) {
    node_def()->Clear();
    if (absl::Status s = NodeDefBuilder("decode", "DecodeCompressed")
                             .Input(FakeInput(DT_STRING))
                             .Attr("compression_type", compression_type)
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
    AddInputFromArray<tstring>(
        TensorShape({static_cast<int64_t>(input_values.size())}), input_values);
    return RunOpKernel();
  }

  static std::unique_ptr<OpKernel> MakeKernel(
      Device* device, absl::string_view compression_type) {
    NodeDef node_def;
    CHECK_OK(NodeDefBuilder("decode_compressed", "DecodeCompressed")
                 .Input(FakeInput(DT_STRING))
                 .Attr("compression_type", compression_type)
                 .Finalize(&node_def));
    absl::Status status;
    std::unique_ptr<OpKernel> op(CreateOpKernel(DEVICE_CPU, device,
                                                cpu_allocator(), node_def,
                                                TF_GRAPH_DEF_VERSION, &status));
    CHECK_OK(status);
    return op;
  }

  static absl::Status RunScalarKernel(OpKernel* op, Device* device,
                                      const tstring& input, tstring* output) {
    Tensor input_tensor(DT_STRING, TensorShape({1}));
    input_tensor.flat<tstring>()(0) = input;
    absl::InlinedVector<TensorValue, 4> inputs(1, {nullptr, &input_tensor});
    OpKernelContext::Params params;
    params.device = device;
    params.frame_iter = FrameAndIter(0, 0);
    params.inputs = inputs;
    params.op_kernel = op;
    std::vector<AllocatorAttributes> attrs;
    test::SetOutputAttrs(&params, &attrs);
    OpKernelContext ctx(&params);
    op->Compute(&ctx);
    const absl::Status s = ctx.status();
    Tensor* out = ctx.release_output(0).tensor;
    if (out != nullptr) {
      if (s.ok()) {
        *output = out->flat<tstring>()(0);
      }
      delete out;
    }
    return s;
  }
};

TEST_F(DecodeCompressedOpTest, UncompressedForwardsInputBuffer) {
  ASSERT_TRUE(NodeDefBuilder("decode_none", "DecodeCompressed")
                  .Input(FakeInput(DT_STRING))
                  .Attr("compression_type", "")
                  .Finalize(node_def())
                  .ok());
  ASSERT_TRUE(InitOp().ok());
  const std::string payload = GeneratePayload(1024, /*compressible=*/false);
  AddInputFromArray<tstring>(TensorShape({2}),
                             {tstring(payload), tstring(payload)});
  // Hold an extra reference so !RefCountIsOne(), verifying read-only set_output
  // forwarding rather than mutable-only forward_input_or_allocate_output.
  Tensor shared_ref = *inputs_[0].tensor;
  ASSERT_FALSE(inputs_[0].tensor->RefCountIsOne());
  ASSERT_TRUE(RunOpKernel().ok());
  Tensor* output = GetOutput(0);
  ASSERT_EQ(output->NumElements(), 2);
  EXPECT_EQ(output->flat<tstring>()(0), payload);
  EXPECT_EQ(output->flat<tstring>()(1), payload);
  EXPECT_EQ(output->flat<tstring>().data(),
            inputs_[0].tensor->flat<tstring>().data());
}

TEST_F(DecodeCompressedOpTest, MultiChunkZlibAndGzipRoundTrip) {
  for (bool compressible : {false, true}) {
    const std::string payload = GeneratePayload(512 << 10, compressible);
    for (absl::string_view comp_type : {"ZLIB", "GZIP"}) {
      const std::string compressed = CompressZlibOrGzip(payload, comp_type);
      ASSERT_GT(compressed.size(), 256 << 10);
      ASSERT_THAT(RunDecode(comp_type, {tstring(compressed)}), IsOk());
      EXPECT_EQ(GetOutput(0)->scalar<tstring>()(), payload);
    }
  }
}

TEST_F(DecodeCompressedOpTest, EmptyTensorAndSingleEmptyStringZlibAndGzip) {
  for (absl::string_view comp_type : {"ZLIB", "GZIP"}) {
    // 0-element tensor: `ZlibInflateStream` is constructed and destroyed
    // without `Decode()` ever being called.
    ASSERT_THAT(RunDecode(comp_type, {}), IsOk());
    EXPECT_EQ(GetOutput(0)->shape(), TensorShape({0}));
    EXPECT_EQ(GetOutput(0)->NumElements(), 0);

    // Single empty-string element: `Decode()` hits its empty-input early
    // return and destroys `ZlibInflateStream` without initializing `z_stream`.
    ASSERT_THAT(RunDecode(comp_type, {tstring("")}), IsOk());
    const auto out = GetOutput(0)->flat<tstring>();
    ASSERT_EQ(out.size(), 1);
    EXPECT_EQ(out(0), "");
  }
}

TEST_F(DecodeCompressedOpTest, EmptyAndBatchZlibAndGzip) {
  const std::string small = "hello decode_compressed";
  // High-ratio payload (~850x) exercises repeated 2x output buffer growth and
  // 32 KiB sliding-window updates across multiple `inflate(..., Z_FINISH)`
  // iterations; placing `medium` and `small` after it exercises `inflateReset`
  // both with and without subsequent LZ77 back-references on an allocated
  // window.
  const std::string high_ratio(128 << 10, 'a');
  const std::string medium = GeneratePayload(128 << 10, /*compressible=*/true);
  const std::string incomp = GeneratePayload(64 << 10, /*compressible=*/false);
  for (absl::string_view comp_type : {"ZLIB", "GZIP"}) {
    ASSERT_THAT(
        RunDecode(comp_type,
                  {tstring(""), tstring(CompressZlibOrGzip("", comp_type)),
                   tstring(CompressZlibOrGzip(high_ratio, comp_type)),
                   tstring(""), tstring(CompressZlibOrGzip(medium, comp_type)),
                   tstring(CompressZlibOrGzip(small, comp_type)),
                   tstring(CompressZlibOrGzip(incomp, comp_type))}),
        IsOk());
    const auto out = GetOutput(0)->flat<tstring>();
    ASSERT_EQ(out.size(), 7);
    EXPECT_EQ(out(0), "");
    EXPECT_EQ(out(1), "");
    EXPECT_EQ(out(2), high_ratio);
    EXPECT_EQ(out(3), "");
    EXPECT_EQ(out(4), medium);
    EXPECT_EQ(out(5), small);
    EXPECT_EQ(out(6), incomp);
  }
}

TEST_F(DecodeCompressedOpTest, ConcatenatedGzipMembersAndTrailingBytes) {
  const std::string part1 = GeneratePayload(64 << 10, /*compressible=*/true);
  const std::string part2 = "second_gzip_member";
  const std::string concatenated = CompressZlibOrGzip(part1, "GZIP") +
                                   CompressZlibOrGzip(part2, "GZIP") +
                                   CompressZlibOrGzip("", "GZIP");
  ASSERT_THAT(RunDecode("GZIP", {tstring(concatenated)}), IsOk());
  EXPECT_EQ(GetOutput(0)->flat<tstring>()(0), part1 + part2);

  // Corrupt trailing bytes after a valid GZIP member must fail when reset for
  // the next member, whereas ZLIB stops at the first `Z_STREAM_END` (matching
  // `ZlibInputStream`).
  EXPECT_TRUE(absl::IsDataLoss(RunDecode(
      "GZIP", {tstring(CompressZlibOrGzip(part2, "GZIP") + "corrupt_tail")})));
  ASSERT_THAT(RunDecode("ZLIB", {tstring(CompressZlibOrGzip(part2, "ZLIB") +
                                         "ignored_tail")}),
              IsOk());
  EXPECT_EQ(GetOutput(0)->flat<tstring>()(0), part2);
}

TEST_F(DecodeCompressedOpTest,
       FlushedStreamWithoutTrailerPreservesZlibInputStreamParity) {
  const std::string payload = "flushed_without_close_trailer";
  const std::string next_payload = "subsequent_complete_element";
  for (absl::string_view comp_type : {"ZLIB", "GZIP"}) {
    std::string flushed;
    {
      std::string full_buf;
      WritableStringFile file(&full_buf);
      io::ZlibCompressionOptions opts =
          comp_type == "ZLIB" ? io::ZlibCompressionOptions::DEFAULT()
                              : io::ZlibCompressionOptions::GZIP();
      io::ZlibOutputBuffer buffer(&file, opts.input_buffer_size,
                                  opts.output_buffer_size, opts);
      CHECK_OK(buffer.Init());
      CHECK_OK(buffer.Append(payload));
      CHECK_OK(buffer.Flush());
      flushed = full_buf;
      // Close cleanly so ZlibOutputBuffer calls deflateEnd() without leaking.
      CHECK_OK(buffer.Close());
    }
    ASSERT_THAT(
        RunDecode(comp_type, {tstring(flushed), tstring(CompressZlibOrGzip(
                                                    next_payload, comp_type))}),
        IsOk());
    const auto out = GetOutput(0)->flat<tstring>();
    ASSERT_EQ(out.size(), 2);
    EXPECT_EQ(out(0), payload);
    EXPECT_EQ(out(1), next_payload);
  }
}

TEST_F(DecodeCompressedOpTest, CorruptedZlibAndGzipReturnDataLoss) {
  for (absl::string_view comp_type : {"ZLIB", "GZIP"}) {
    EXPECT_TRUE(
        absl::IsDataLoss(RunDecode(comp_type, {tstring("not compressed")})));
    EXPECT_TRUE(absl::IsDataLoss(RunDecode(
        comp_type, {tstring(CompressZlibOrGzip("valid_first", comp_type)),
                    tstring("corrupt_second")})));
  }
}

TEST_F(DecodeCompressedOpTest, EmptyTensorZstd) {
  ASSERT_THAT(RunDecode("ZSTD", {}), IsOk());
  EXPECT_EQ(GetOutput(0)->shape(), TensorShape({0}));
  EXPECT_EQ(GetOutput(0)->NumElements(), 0);
}

TEST_F(DecodeCompressedOpTest, BatchZstdRoundTrip) {
  const std::string small = "hello decode_compressed";
  const std::string high_ratio(128 << 10, 'a');
  const std::string medium = GeneratePayload(128 << 10, /*compressible=*/true);
  const std::string incomp = GeneratePayload(64 << 10, /*compressible=*/false);
  // A leading frame with empty content (valid, unlike an empty input string)
  // exercises a zero `Frame_Content_Size`. Repeating `medium` after the other
  // payloads decodes an entropy-coded frame on the reused `ZSTD_DCtx` to check
  // that no decoder state carries over between elements.
  ASSERT_THAT(
      RunDecode(
          "ZSTD",
          {tstring(CompressZstd("")), tstring(CompressZstd(small)),
           tstring(CompressZstd(high_ratio)), tstring(CompressZstd(medium)),
           tstring(CompressZstd(incomp)), tstring(CompressZstd(medium))}),
      IsOk());
  const auto out = GetOutput(0)->flat<tstring>();
  ASSERT_EQ(out.size(), 6);
  EXPECT_EQ(out(0), "");
  EXPECT_EQ(out(1), small);
  EXPECT_EQ(out(2), high_ratio);
  EXPECT_EQ(out(3), medium);
  EXPECT_EQ(out(4), incomp);
  EXPECT_EQ(out(5), medium);
}

TEST_F(DecodeCompressedOpTest, InvalidAndCorruptedZstdReturnInvalidArgument) {
  EXPECT_TRUE(absl::IsInvalidArgument(RunDecode("ZSTD", {tstring("")})));
  EXPECT_TRUE(
      absl::IsInvalidArgument(RunDecode("ZSTD", {tstring("not compressed")})));
  // Place a valid element first so the batch allocates `ZSTD_DCtx` before
  // failing on a later element.
  EXPECT_TRUE(absl::IsInvalidArgument(
      RunDecode("ZSTD", {tstring(CompressZstd("valid_first")), tstring("")})));

  // A 256 KiB payload spans two 128 KiB zstd blocks; truncating near the end
  // keeps a valid frame header and lets `ZSTD_decompressDCtx()` write the
  // first block before failing on the second, verifying that the failed output
  // element is cleared rather than left with partial or uninitialized data.
  constexpr size_t kTwoBlockSize = 256 << 10;
  std::string truncated =
      CompressZstd(GeneratePayload(kTwoBlockSize, /*compressible=*/true));
  ASSERT_GT(truncated.size(), 64);
  truncated.resize(truncated.size() - 16);
  ASSERT_EQ(ZSTD_getFrameContentSize(truncated.data(), truncated.size()),
            kTwoBlockSize);
  EXPECT_TRUE(absl::IsInvalidArgument(RunDecode(
      "ZSTD", {tstring(CompressZstd("valid_first")), tstring(truncated)})));
  ASSERT_NE(GetOutput(0), nullptr);
  ASSERT_EQ(GetOutput(0)->NumElements(), 2);
  EXPECT_EQ(GetOutput(0)->flat<tstring>()(1), "");
}

TEST_F(DecodeCompressedOpTest, ZstdThreadLocalReuseAcrossThreads) {
  constexpr int kNumThreads = 4;
  constexpr int kItersPerThread = 4;
  std::unique_ptr<Device> device(
      DeviceFactory::NewDevice("CPU", {}, "/job:a/replica:0/task:0"));
  std::unique_ptr<OpKernel> op = MakeKernel(device.get(), "ZSTD");
  const std::string small = "hello zstd reuse";
  const std::string small_zstd = CompressZstd(small);
  const std::string medium = GeneratePayload(64 << 10, /*compressible=*/true);
  const std::string medium_zstd = CompressZstd(medium);
  // 2-block (256 KiB) frame truncated near the end so the header is valid
  // but `ZSTD_decompressDCtx()` fails mid-stream.
  std::string truncated_zstd =
      CompressZstd(GeneratePayload(256 << 10, /*compressible=*/true));
  ASSERT_GT(truncated_zstd.size(), 64);
  truncated_zstd.resize(truncated_zstd.size() - 16);

  // Each worker thread starts with an uninitialized `thread_local
  // ZstdDecompressor` (`dctx_ == nullptr`), hits an error before init,
  // decodes, recovers from a mid-stream error across calls, and frees
  // `dctx_` when the thread exits.
  std::vector<std::unique_ptr<Thread>> threads;
  threads.reserve(kNumThreads);
  for (int t = 0; t < kNumThreads; ++t) {
    threads.emplace_back(Env::Default()->StartThread(
        ThreadOptions(), absl::StrFormat("zstd_reuse_%d", t), [&]() {
          tstring out;
          for (int i = 0; i < kItersPerThread; ++i) {
            EXPECT_TRUE(absl::IsInvalidArgument(
                RunScalarKernel(op.get(), device.get(), tstring(""), &out)));
            ASSERT_THAT(RunScalarKernel(op.get(), device.get(),
                                        tstring(small_zstd), &out),
                        IsOk());
            EXPECT_EQ(out, small);
            EXPECT_TRUE(absl::IsInvalidArgument(RunScalarKernel(
                op.get(), device.get(), tstring(truncated_zstd), &out)));
            ASSERT_THAT(RunScalarKernel(op.get(), device.get(),
                                        tstring(medium_zstd), &out),
                        IsOk());
            EXPECT_EQ(out, medium);
          }
        }));
  }
  threads.clear();
}

// `test_benchmark.h` provides `BENCHMARK` and `::benchmark::State` without
// re-exporting the internal headers that define them (`registration.h`,
// `state.h`), which do not exist in the benchmark release that open-source
// TensorFlow builds with.
// NOLINTBEGIN(misc-include-cleaner)
void BM_DecodeCompressed_None(::benchmark::State& state) {
  const int64_t num_elements = state.range(0);
  const int64_t string_bytes = state.range(1);

  std::unique_ptr<Device> device(
      DeviceFactory::NewDevice("CPU", {}, "/job:a/replica:0/task:0"));

  const std::string sample = GeneratePayload(static_cast<size_t>(string_bytes),
                                             /*compressible=*/false);
  const size_t bytes_per_tensor =
      static_cast<size_t>(num_elements) *
      (static_cast<size_t>(string_bytes) + sizeof(tstring));
  const size_t pool_size = ComputePoolSize(bytes_per_tensor);
  const size_t pool_mask = pool_size - 1;

  std::vector<Tensor> input_pool;
  input_pool.reserve(pool_size);
  for (size_t pool_idx = 0; pool_idx < pool_size; ++pool_idx) {
    Tensor input_tensor(DT_STRING, TensorShape({num_elements}));
    auto flat = input_tensor.flat<tstring>();
    for (int64_t i = 0; i < num_elements; ++i) {
      flat(i).assign(sample.data(), sample.size());
      flat(i).mdata()[0] = static_cast<char>((pool_idx + i) & 0xFF);
    }
    input_pool.push_back(std::move(input_tensor));
  }

  NodeDef node_def;
  CHECK_OK(NodeDefBuilder("decode_compressed", "DecodeCompressed")
               .Input(FakeInput(DT_STRING))
               .Attr("compression_type", "")
               .Finalize(&node_def));
  absl::Status status;
  std::unique_ptr<OpKernel> op(CreateOpKernel(DEVICE_CPU, device.get(),
                                              cpu_allocator(), node_def,
                                              TF_GRAPH_DEF_VERSION, &status));
  CHECK_OK(status);

  absl::InlinedVector<TensorValue, 4> inputs(1, {nullptr, &input_pool[0]});
  OpKernelContext::Params params;
  params.device = device.get();
  params.frame_iter = FrameAndIter(0, 0);
  params.inputs = inputs;
  params.op_kernel = op.get();
  std::vector<AllocatorAttributes> attrs;
  test::SetOutputAttrs(&params, &attrs);

  OpKernelContext ctx(&params);
  // Warmup iteration outside timed loop.
  op->Compute(&ctx);
  CHECK_OK(ctx.status());
  delete ctx.release_output(0).tensor;

  size_t iter = 0;
  for (auto _ : state) {
    inputs[0].tensor = &input_pool[iter++ & pool_mask];
    op->Compute(&ctx);
    DCHECK_OK(ctx.status());
    Tensor* out = ctx.release_output(0).tensor;
    const char* out_data = out->flat<tstring>()(0).c_str();
    tensorflow::testing::DoNotOptimize(out_data);
    delete out;
  }

  const int64_t total_iters = static_cast<int64_t>(state.iterations());
  state.SetItemsProcessed(num_elements * total_iters);
  state.SetBytesProcessed(num_elements * string_bytes * total_iters);
  state.SetLabel(absl::StrFormat("elems:%d,str_bytes:%d,pool:%zu", num_elements,
                                 string_bytes, pool_size));
}

// Measures `DecodeCompressed` throughput on a ring buffer of tensors with
// `num_elements` compressed strings each.
void RunCompressedBenchmark(::benchmark::State& state,
                            absl::string_view compression_type,
                            int64_t num_elements = 1) {
  const int64_t uncompressed_bytes = state.range(0);
  const bool compressible = state.range(1) != 0;

  std::unique_ptr<Device> device(
      DeviceFactory::NewDevice("CPU", {}, "/job:a/replica:0/task:0"));

  const std::string raw =
      GeneratePayload(static_cast<size_t>(uncompressed_bytes), compressible);
  const std::string compressed = CompressPayload(raw, compression_type);

  const size_t bytes_per_tensor =
      static_cast<size_t>(num_elements) * (compressed.size() + sizeof(tstring));
  const size_t pool_size = ComputePoolSize(bytes_per_tensor);
  const size_t pool_mask = pool_size - 1;

  std::vector<Tensor> input_pool;
  input_pool.reserve(pool_size);
  for (size_t pool_idx = 0; pool_idx < pool_size; ++pool_idx) {
    Tensor input_tensor(DT_STRING, TensorShape({num_elements}));
    auto flat = input_tensor.flat<tstring>();
    for (int64_t i = 0; i < num_elements; ++i) {
      flat(i).assign(compressed.data(), compressed.size());
    }
    input_pool.push_back(std::move(input_tensor));
  }

  NodeDef node_def;
  CHECK_OK(NodeDefBuilder("decode_compressed", "DecodeCompressed")
               .Input(FakeInput(DT_STRING))
               .Attr("compression_type", compression_type)
               .Finalize(&node_def));
  absl::Status status;
  std::unique_ptr<OpKernel> op(CreateOpKernel(DEVICE_CPU, device.get(),
                                              cpu_allocator(), node_def,
                                              TF_GRAPH_DEF_VERSION, &status));
  CHECK_OK(status);

  absl::InlinedVector<TensorValue, 4> inputs(1, {nullptr, &input_pool[0]});
  OpKernelContext::Params params;
  params.device = device.get();
  params.frame_iter = FrameAndIter(0, 0);
  params.inputs = inputs;
  params.op_kernel = op.get();
  std::vector<AllocatorAttributes> attrs;
  test::SetOutputAttrs(&params, &attrs);

  OpKernelContext ctx(&params);
  // Warmup and correctness check outside timed loop.
  op->Compute(&ctx);
  CHECK_OK(ctx.status());
  Tensor* warmup_out = ctx.release_output(0).tensor;
  const auto warmup_flat = warmup_out->flat<tstring>();
  CHECK_EQ(warmup_flat.size(), num_elements);
  for (int64_t i = 0; i < num_elements; ++i) {
    CHECK_EQ(warmup_flat(i).size(), raw.size());
  }
  delete warmup_out;

  size_t iter = 0;
  for (auto _ : state) {
    inputs[0].tensor = &input_pool[iter++ & pool_mask];
    op->Compute(&ctx);
    DCHECK_OK(ctx.status());
    Tensor* out = ctx.release_output(0).tensor;
    const char* out_data = out->flat<tstring>()(0).c_str();
    tensorflow::testing::DoNotOptimize(out_data);
    delete out;
  }

  const int64_t total_iters = static_cast<int64_t>(state.iterations());
  state.SetItemsProcessed(num_elements * total_iters);
  state.SetBytesProcessed(num_elements * uncompressed_bytes * total_iters);
  state.SetLabel(absl::StrFormat("comp:%s,elems:%d,comp_bytes:%zu,pool:%zu",
                                 compressible ? "semi" : "incomp", num_elements,
                                 compressed.size(), pool_size));
}

BENCHMARK(BM_DecodeCompressed_None)
    ->ArgPair(1, 16)
    ->ArgPair(1, 1024)
    ->ArgPair(1, 65536)
    ->ArgPair(64, 4096)
    ->ArgPair(1024, 256)
    ->ArgPair(256, 65536);

void BM_DecodeCompressed_Zlib(::benchmark::State& state) {
  RunCompressedBenchmark(state, "ZLIB");
}
BENCHMARK(BM_DecodeCompressed_Zlib)
    ->ArgPair(4 << 10, 1)
    ->ArgPair(64 << 10, 1)
    ->ArgPair(256 << 10, 0)
    ->ArgPair(512 << 10, 1)
    ->ArgPair(512 << 10, 0)
    ->ArgPair(4 << 20, 1)
    ->ArgPair(4 << 20, 0);

void BM_DecodeCompressed_Gzip(::benchmark::State& state) {
  RunCompressedBenchmark(state, "GZIP");
}
BENCHMARK(BM_DecodeCompressed_Gzip)
    ->ArgPair(4 << 10, 1)
    ->ArgPair(64 << 10, 1)
    ->ArgPair(256 << 10, 0)
    ->ArgPair(512 << 10, 1)
    ->ArgPair(512 << 10, 0)
    ->ArgPair(4 << 20, 1)
    ->ArgPair(4 << 20, 0);

void BM_DecodeCompressed_Zlib_Batch(::benchmark::State& state) {
  RunCompressedBenchmark(state, "ZLIB", /*num_elements=*/state.range(2));
}
BENCHMARK(BM_DecodeCompressed_Zlib_Batch)
    ->Args({1 << 10, 1, 64})
    ->Args({4 << 10, 1, 64})
    ->Args({64 << 10, 1, 16});

void BM_DecodeCompressed_Gzip_Batch(::benchmark::State& state) {
  RunCompressedBenchmark(state, "GZIP", /*num_elements=*/state.range(2));
}
BENCHMARK(BM_DecodeCompressed_Gzip_Batch)
    ->Args({1 << 10, 1, 64})
    ->Args({4 << 10, 1, 64})
    ->Args({64 << 10, 1, 16});

void BM_DecodeCompressed_Zstd(::benchmark::State& state) {
  RunCompressedBenchmark(state, "ZSTD");
}
BENCHMARK(BM_DecodeCompressed_Zstd)
    ->ArgPair(4 << 10, 1)
    ->ArgPair(64 << 10, 1)
    ->ArgPair(256 << 10, 0)
    ->ArgPair(512 << 10, 1)
    ->ArgPair(512 << 10, 0)
    ->ArgPair(4 << 20, 1)
    ->ArgPair(4 << 20, 0);

void BM_DecodeCompressed_Zstd_Batch(::benchmark::State& state) {
  RunCompressedBenchmark(state, "ZSTD", /*num_elements=*/state.range(2));
}
BENCHMARK(BM_DecodeCompressed_Zstd_Batch)
    ->Args({256, 1, 64})
    ->Args({1 << 10, 1, 64})
    ->Args({4 << 10, 1, 64})
    ->Args({4 << 10, 0, 64})
    ->Args({64 << 10, 1, 16})
    ->Args({256 << 10, 1, 8});
// NOLINTEND(misc-include-cleaner)

}  // namespace
}  // namespace tensorflow
