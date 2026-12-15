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

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/cpu/benchmarks/hlo_benchmark_runner.h"
#include "xla/backends/cpu/benchmarks/multi_benchmark_config.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {

static void BM_AddF32(benchmark::State& state, HloBenchmarkOptions options) {
  int64_t d0 = state.range(0);

  absl::string_view hlo = R"(
    HloModule add_f32_$d0

    ENTRY e {
      p0 = f32[1,2,1,$d0,256] parameter(0)
      p1 = f32[1,2,1,$d0,256] parameter(1)
      ROOT add = f32[1,2,1,$d0,256] add(p0, p1)
    }
  )";

  std::minstd_rand0 engine;

  auto shape = ShapeUtil::MakeShape(F32, {1, 2, 1, d0, 256});
  ASSERT_OK_AND_ASSIGN(Literal p0, LiteralUtil::CreateRandomLiteral<F32>(
                                       shape, &engine, 1.0f, 0.1f));
  ASSERT_OK_AND_ASSIGN(Literal p1, LiteralUtil::CreateRandomLiteral<F32>(
                                       shape, &engine, 1.0f, 0.1f));

  std::vector<const Literal*> args = {&p0, &p1};
  CHECK_OK(
      RunHloBenchmark(state, hlo, args, {{"$d0", absl::StrCat(d0)}}, options));
}

static void BM_AddBF16(benchmark::State& state, HloBenchmarkOptions options) {
  int64_t d0 = state.range(0);

  absl::string_view hlo = R"(
    HloModule add_bf16_$d0

    ENTRY e {
      p0 = bf16[1,2,1,$d0,256] parameter(0)
      p1 = bf16[1,2,1,$d0,256] parameter(1)
      ROOT add = bf16[1,2,1,$d0,256] add(p0, p1)
    }
  )";

  std::minstd_rand0 engine;

  auto shape = ShapeUtil::MakeShape(BF16, {1, 2, 1, d0, 256});
  ASSERT_OK_AND_ASSIGN(Literal p0, LiteralUtil::CreateRandomLiteral<BF16>(
                                       shape, &engine, 1.0f, 0.1f));
  ASSERT_OK_AND_ASSIGN(Literal p1, LiteralUtil::CreateRandomLiteral<BF16>(
                                       shape, &engine, 1.0f, 0.1f));

  std::vector<const Literal*> args = {&p0, &p1};
  CHECK_OK(
      RunHloBenchmark(state, hlo, args, {{"$d0", absl::StrCat(d0)}}, options));
}

static void BM_AddU32(benchmark::State& state, HloBenchmarkOptions options) {
  int64_t d0 = state.range(0);

  absl::string_view hlo = R"(
    HloModule add_u32_$d0

    ENTRY e {
      p0 = u32[1,2,1,$d0,256] parameter(0)
      p1 = u32[1,2,1,$d0,256] parameter(1)
      ROOT add = u32[1,2,1,$d0,256] add(p0, p1)
    }
  )";

  std::minstd_rand0 engine;

  auto shape = ShapeUtil::MakeShape(U32, {1, 2, 1, d0, 256});
  ASSERT_OK_AND_ASSIGN(Literal p0, LiteralUtil::CreateRandomLiteral<U32>(
                                       shape, &engine, 100, 1));
  ASSERT_OK_AND_ASSIGN(Literal p1, LiteralUtil::CreateRandomLiteral<U32>(
                                       shape, &engine, 100, 1));

  std::vector<const Literal*> args = {&p0, &p1};
  CHECK_OK(
      RunHloBenchmark(state, hlo, args, {{"$d0", absl::StrCat(d0)}}, options));
}

static void BM_AddU64(benchmark::State& state, HloBenchmarkOptions options) {
  int64_t d0 = state.range(0);

  absl::string_view hlo = R"(
    HloModule add_u64_$d0

    ENTRY e {
      p0 = u64[1,2,1,$d0,256] parameter(0)
      p1 = u64[1,2,1,$d0,256] parameter(1)
      ROOT add = u64[1,2,1,$d0,256] add(p0, p1)
    }
  )";

  std::minstd_rand0 engine;

  auto shape = ShapeUtil::MakeShape(U64, {1, 2, 1, d0, 256});
  ASSERT_OK_AND_ASSIGN(Literal p0, LiteralUtil::CreateRandomLiteral<U64>(
                                       shape, &engine, 100, 1));
  ASSERT_OK_AND_ASSIGN(Literal p1, LiteralUtil::CreateRandomLiteral<U64>(
                                       shape, &engine, 100, 1));

  std::vector<const Literal*> args = {&p0, &p1};
  CHECK_OK(
      RunHloBenchmark(state, hlo, args, {{"$d0", absl::StrCat(d0)}}, options));
}

static void BM_UnaryOp(benchmark::State& state,
                       const HloBenchmarkOptions& options, PrimitiveType type,
                       HloOpcode op) {
  int64_t d0 = state.range(0);
  std::string type_name = absl::AsciiStrToLower(PrimitiveType_Name(type));
  absl::string_view op_name = xla::HloOpcodeString(op);

  absl::string_view hlo = R"(
    HloModule $op_$type_$d0

    ENTRY e {
      p0 = $type[1,2,1,$d0,256] parameter(0)
      ROOT root = $type[1,2,1,$d0,256] $op(p0)
    }
  )";

  std::minstd_rand0 engine;

  auto shape = ShapeUtil::MakeShape(type, {1, 2, 1, d0, 256});

  auto p0_status = [&]() -> absl::StatusOr<Literal> {
    switch (type) {
      case F32:
        return LiteralUtil::CreateRandomLiteral<F32>(shape, &engine, 1.0f,
                                                     0.1f);
      case BF16:
        return LiteralUtil::CreateRandomLiteral<BF16>(shape, &engine, 1.0f,
                                                      0.1f);
      case F64:
        return LiteralUtil::CreateRandomLiteral<F64>(shape, &engine, 1.0, 0.1);
      default:
        return absl::InvalidArgumentError(
            absl::StrCat("Unsupported type: ", PrimitiveType_Name(type)));
    }
  }();

  ASSERT_OK(p0_status.status());
  Literal p0 = std::move(p0_status).value();

  std::vector<const Literal*> args = {&p0};
  CHECK_OK(RunHloBenchmark(
      state, hlo, args,
      {{"$d0", absl::StrCat(d0)}, {"$type", type_name}, {"$op", op_name}},
      options));
}

template <PrimitiveType From, PrimitiveType To>
static void BM_Convert(benchmark::State& state, HloBenchmarkOptions options) {
  int64_t d0 = state.range(0);
  std::string from_name = absl::AsciiStrToLower(PrimitiveType_Name(From));
  std::string to_name = absl::AsciiStrToLower(PrimitiveType_Name(To));

  absl::string_view hlo = R"(
    HloModule convert_$from_to_$to_$d0

    ENTRY e {
      p0 = $from[1,2,1,$d0,256] parameter(0)
      ROOT convert = $to[1,2,1,$d0,256] convert(p0)
    }
  )";

  std::minstd_rand0 engine;

  auto shape = ShapeUtil::MakeShape(From, {1, 2, 1, d0, 256});
  ASSERT_OK_AND_ASSIGN(Literal p0, LiteralUtil::CreateRandomLiteral<From>(
                                       shape, &engine, 1.0f, 0.1f));

  std::vector<const Literal*> args = {&p0};
  CHECK_OK(RunHloBenchmark(
      state, hlo, args,
      {{"$d0", absl::StrCat(d0)}, {"$from", from_name}, {"$to", to_name}},
      options));
}

static void BM_Atan(benchmark::State& state, const HloBenchmarkOptions& options,
                    PrimitiveType type) {
  int64_t d0 = state.range(0);
  std::string type_name = absl::AsciiStrToLower(PrimitiveType_Name(type));

  absl::string_view hlo = R"(
    HloModule atan_$type_$d0

    ENTRY e {
      p0 = $type[1,2,1,$d0,256] parameter(0)
      c1 = $type[] constant(1.0)
      b1 = $type[1,2,1,$d0,256] broadcast(c1), dimensions={}
      ROOT root = $type[1,2,1,$d0,256] atan2(p0, b1)
    }
  )";

  std::minstd_rand0 engine;
  auto shape = ShapeUtil::MakeShape(type, {1, 2, 1, d0, 256});

  auto p0_status = [&]() -> absl::StatusOr<Literal> {
    switch (type) {
      case F32:
        return LiteralUtil::CreateRandomLiteral<F32>(shape, &engine, 1.0f,
                                                     0.1f);
      case BF16:
        return LiteralUtil::CreateRandomLiteral<BF16>(shape, &engine, 1.0f,
                                                      0.1f);
      case F64:
        return LiteralUtil::CreateRandomLiteral<F64>(shape, &engine, 1.0, 0.1);
      default:
        return absl::InvalidArgumentError(
            absl::StrCat("Unsupported type: ", PrimitiveType_Name(type)));
    }
  }();

  ASSERT_OK(p0_status.status());
  Literal p0 = std::move(p0_status).value();

  std::vector<const Literal*> args = {&p0};
  CHECK_OK(RunHloBenchmark(state, hlo, args,
                           {{"$d0", absl::StrCat(d0)}, {"$type", type_name}},
                           options));
}

static void BM_Pow(benchmark::State& state, const HloBenchmarkOptions& options,
                   PrimitiveType type) {
  int64_t d0 = state.range(0);
  std::string type_name = absl::AsciiStrToLower(PrimitiveType_Name(type));

  absl::string_view hlo = R"(
    HloModule pow_$type_$d0

    ENTRY e {
      p0 = $type[1,2,1,$d0,256] parameter(0)
      p1 = $type[1,2,1,$d0,256] parameter(1)
      ROOT root = $type[1,2,1,$d0,256] power(p0, p1)
    }
  )";

  std::minstd_rand0 engine;
  auto shape = ShapeUtil::MakeShape(type, {1, 2, 1, d0, 256});

  auto make_random = [&](double mean,
                         double stddev) -> absl::StatusOr<Literal> {
    switch (type) {
      case F32:
        return LiteralUtil::CreateRandomLiteral<F32>(
            shape, &engine, static_cast<float>(mean),
            static_cast<float>(stddev));
      case BF16:
        return LiteralUtil::CreateRandomLiteral<BF16>(
            shape, &engine, static_cast<float>(mean),
            static_cast<float>(stddev));
      case F64:
        return LiteralUtil::CreateRandomLiteral<F64>(shape, &engine, mean,
                                                     stddev);
      default:
        return absl::InvalidArgumentError(
            absl::StrCat("Unsupported type: ", PrimitiveType_Name(type)));
    }
  };

  ASSERT_OK_AND_ASSIGN(Literal p0, make_random(2.0, 0.25));
  ASSERT_OK_AND_ASSIGN(Literal p1, make_random(1.5, 0.5));

  std::vector<const Literal*> args = {&p0, &p1};
  CHECK_OK(RunHloBenchmark(state, hlo, args,
                           {{"$d0", absl::StrCat(d0)}, {"$type", type_name}},
                           options));
}

// Registers `fn` in JIT and AOT modes for all benchmarked sizes.
template <typename Func, typename... Args>
static void RegisterWithSizes(absl::string_view name, Func&& fn,
                              Args&&... args) {
  // The returned config is a non-owning wrapper around the registered
  // benchmarks (which the benchmark library owns), so free it once configured.
  std::unique_ptr<MultiBenchmarkConfig> config(RegisterJitAndAotBenchmarks(
      name, std::forward<Func>(fn), std::forward<Args>(args)...));
  config->MeasureProcessCPUTime()
      ->Arg(128)
      ->Arg(256)
      ->Arg(512)
      ->Arg(1024)
      ->Arg(8192)
      ->Arg(16384)
      ->Arg(32768);
}

static void RegisterAddBenchmarks() {
  RegisterWithSizes("BM_AddF32", BM_AddF32);
  RegisterWithSizes("BM_AddBF16", BM_AddBF16);
  RegisterWithSizes("BM_AddU32", BM_AddU32);
  RegisterWithSizes("BM_AddU64", BM_AddU64);
}

static void RegisterConvertBenchmarks() {
  RegisterWithSizes("BM_ConvertF32ToBF16", BM_Convert<F32, BF16>);
  RegisterWithSizes("BM_ConvertF32ToF8E4M3FN", BM_Convert<F32, F8E4M3FN>);
  RegisterWithSizes("BM_ConvertF8E4M3FNToF32", BM_Convert<F8E4M3FN, F32>);
  RegisterWithSizes("BM_ConvertF32ToF8E5M2", BM_Convert<F32, F8E5M2>);
  RegisterWithSizes("BM_ConvertF8E5M2ToF32", BM_Convert<F8E5M2, F32>);
}

static void RegisterUnaryOpBenchmarks(PrimitiveType type) {
  struct UnaryOp {
    absl::string_view name;
    HloOpcode opcode;
  };
  static constexpr UnaryOp kUnaryOps[] = {
      {"Cbrt", HloOpcode::kCbrt},   {"Cos", HloOpcode::kCos},
      {"Erf", HloOpcode::kErf},     {"Exp", HloOpcode::kExp},
      {"Expm1", HloOpcode::kExpm1}, {"Log", HloOpcode::kLog},
      {"Log1p", HloOpcode::kLog1p}, {"Logistic", HloOpcode::kLogistic},
      {"Rsqrt", HloOpcode::kRsqrt}, {"Sin", HloOpcode::kSin},
      {"Sqrt", HloOpcode::kSqrt},   {"Tan", HloOpcode::kTan},
      {"Tanh", HloOpcode::kTanh},
  };

  std::string type_name = PrimitiveType_Name(type);
  for (const UnaryOp& op : kUnaryOps) {
    RegisterWithSizes(absl::StrCat("BM_", op.name, type_name), BM_UnaryOp, type,
                      op.opcode);
  }
  RegisterWithSizes(absl::StrCat("BM_Atan", type_name), BM_Atan, type);
  RegisterWithSizes(absl::StrCat("BM_Pow", type_name), BM_Pow, type);
}

// This file is built into several targets (see BUILD), each registering the
// group of benchmarks selected by XLA_CPU_ELEMENTWISE_BENCHMARK_GROUP.
namespace {
enum class BenchmarkGroup { kAdd, kConvert, kUnaryBF16, kUnaryF32, kUnaryF64 };
}  // namespace

static int registration = [] {
  switch (BenchmarkGroup::XLA_CPU_ELEMENTWISE_BENCHMARK_GROUP) {
    case BenchmarkGroup::kAdd:
      RegisterAddBenchmarks();
      break;
    case BenchmarkGroup::kConvert:
      RegisterConvertBenchmarks();
      break;
    case BenchmarkGroup::kUnaryBF16:
      RegisterUnaryOpBenchmarks(BF16);
      break;
    case BenchmarkGroup::kUnaryF32:
      RegisterUnaryOpBenchmarks(F32);
      break;
    case BenchmarkGroup::kUnaryF64:
      RegisterUnaryOpBenchmarks(F64);
      break;
  }
  return 0;
}();

}  // namespace xla::cpu
