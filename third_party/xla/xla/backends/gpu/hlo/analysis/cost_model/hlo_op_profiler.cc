/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/analysis/cost_model/hlo_op_profiler.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/die_if_null.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/hlo_op_profile.pb.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/primitive_util.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_runner.h"
#include "xla/service/hlo_runner_interface.h"
#include "xla/service/hlo_verifier.h"
#include "xla/shape.h"
#include "xla/shape_layout.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tests/test_utils.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

static constexpr absl::Duration kCompileBudget = absl::Seconds(10);
// Long chains of inlined ocml calls, e.g. 256 log1p, compile slowly.
static constexpr absl::Duration kRocmCompileBudget = absl::Seconds(30);

static constexpr std::array<PrimitiveType, 13> dtypes = {
    S8, S16, S32, S64, U8, U16, U32, U64, F16, F32, F64, C64, C128,
};

static constexpr std::array<HloOpcode, 74> ops = {
    // Unary
    // go/keep-sorted start
    HloOpcode::kAbs,
    HloOpcode::kBitcast,
    HloOpcode::kBitcastConvert,
    HloOpcode::kBroadcast,
    HloOpcode::kCbrt,
    HloOpcode::kCeil,
    HloOpcode::kCholesky,
    HloOpcode::kClz,
    HloOpcode::kCollectivePermuteDone,
    HloOpcode::kConvert,
    HloOpcode::kCopy,
    HloOpcode::kCos,
    HloOpcode::kErf,
    HloOpcode::kExp,
    HloOpcode::kExpm1,
    HloOpcode::kFft,
    HloOpcode::kFloor,
    HloOpcode::kGetDimensionSize,
    HloOpcode::kGetTupleElement,
    HloOpcode::kImag,
    HloOpcode::kIsFinite,
    HloOpcode::kLog,
    HloOpcode::kLog1p,
    HloOpcode::kLogistic,
    HloOpcode::kNegate,
    HloOpcode::kNot,
    HloOpcode::kPopulationCount,
    HloOpcode::kReal,
    HloOpcode::kReducePrecision,
    HloOpcode::kReshape,
    HloOpcode::kReverse,
    HloOpcode::kRngBitGenerator,
    HloOpcode::kRoundNearestAfz,
    HloOpcode::kRoundNearestEven,
    HloOpcode::kRsqrt,
    HloOpcode::kSign,
    HloOpcode::kSin,
    HloOpcode::kSlice,
    HloOpcode::kSqrt,
    HloOpcode::kTan,
    HloOpcode::kTanh,
    HloOpcode::kTopK,
    HloOpcode::kTranspose,
    // go/keep-sorted end
    // Binary
    // go/keep-sorted start
    HloOpcode::kAdd,
    HloOpcode::kAddDependency,
    HloOpcode::kAnd,
    HloOpcode::kAtan2,
    HloOpcode::kCompare,
    HloOpcode::kConvolution,
    HloOpcode::kDivide,
    HloOpcode::kDot,
    HloOpcode::kGather,
    HloOpcode::kMaximum,
    HloOpcode::kMinimum,
    HloOpcode::kMultiply,
    HloOpcode::kOr,
    HloOpcode::kOutfeed,
    HloOpcode::kPad,
    HloOpcode::kPower,
    HloOpcode::kRemainder,
    HloOpcode::kSetDimensionSize,
    HloOpcode::kShiftLeft,
    HloOpcode::kShiftRightArithmetic,
    HloOpcode::kShiftRightLogical,
    HloOpcode::kStochasticConvert,
    HloOpcode::kSubtract,
    HloOpcode::kTriangularSolve,
    HloOpcode::kXor,
    // go/keep-sorted end
    // TODO(b/443800190): HloOpcode::kComplex
};

static const absl::flat_hash_set<HloOpcode>& TooFastToMeasureOps() {
  static const absl::NoDestructor<absl::flat_hash_set<HloOpcode>> kOps({
      // go/keep-sorted start
      HloOpcode::kAbs,
      HloOpcode::kAnd,
      HloOpcode::kBitcast,
      HloOpcode::kBitcastConvert,
      HloOpcode::kCeil,
      HloOpcode::kClz,
      HloOpcode::kCopy,
      HloOpcode::kFloor,
      HloOpcode::kImag,
      HloOpcode::kIsFinite,
      HloOpcode::kMaximum,
      HloOpcode::kMinimum,
      HloOpcode::kNegate,
      HloOpcode::kNot,
      HloOpcode::kOr,
      HloOpcode::kReal,
      HloOpcode::kRoundNearestAfz,
      HloOpcode::kRoundNearestEven,
      HloOpcode::kSign,
      HloOpcode::kXor
      // go/keep-sorted end
  });
  return *kOps;
}

static const absl::flat_hash_set<HloOpcode>& UnsupportedOps() {
  static const absl::NoDestructor<absl::flat_hash_set<HloOpcode>> kOps({
      // These Opcodes need custom APIs to create instructions that can be
      // used for profiling. They are not created by HloInstruction::CreateUnary
      // or HloInstruction::CreateBinary functions.

      // TODO(444503555): Add support for these Opcodes by using custom APIs.
      // Unary
      // go/keep-sorted start
      HloOpcode::kBitcastConvert,
      HloOpcode::kBroadcast,
      HloOpcode::kCholesky,
      HloOpcode::kCollectivePermuteDone,
      HloOpcode::kConvert,
      HloOpcode::kFft,
      HloOpcode::kGetDimensionSize,
      HloOpcode::kGetTupleElement,
      HloOpcode::kOutfeed,
      HloOpcode::kPad,
      HloOpcode::kReducePrecision,
      HloOpcode::kRemainder,
      HloOpcode::kReshape,
      HloOpcode::kReverse,
      HloOpcode::kRngBitGenerator,
      HloOpcode::kSetDimensionSize,
      HloOpcode::kShiftLeft,
      HloOpcode::kShiftRightArithmetic,
      HloOpcode::kShiftRightLogical,
      HloOpcode::kSlice,
      HloOpcode::kStochasticConvert,
      HloOpcode::kTopK,
      HloOpcode::kTranspose,
      // go/keep-sorted end
      // Binary
      // go/keep-sorted start
      HloOpcode::kAddDependency,
      HloOpcode::kCompare,
      HloOpcode::kConvolution,
      HloOpcode::kDot,
      HloOpcode::kGather,
      HloOpcode::kOutfeed,
      HloOpcode::kPad,
      HloOpcode::kSetDimensionSize,
      HloOpcode::kTriangularSolve,
      // go/keep-sorted end
  });
  return *kOps;
}

// Returns whether LLVM folds a chain of `op` above O0, e.g. a chain of integer
// adds becomes a single multiply, repeated rounding becomes a single rounding
// and a chain of popcnt settles at 0 or 1.
static bool ChainFoldsAboveO0(HloOpcode op, PrimitiveType data_type) {
  switch (op) {
    case HloOpcode::kAdd:
    case HloOpcode::kMultiply:
    case HloOpcode::kSubtract:
      return primitive_util::IsIntegralType(data_type);
    case HloOpcode::kPopulationCount:
    case HloOpcode::kRoundNearestAfz:
    case HloOpcode::kRoundNearestEven:
      return true;
    default:
      return false;
  }
}

absl::Span<const PrimitiveType> HloOpProfiler::AllSupportedDtypes() {
  return absl::MakeConstSpan(dtypes);
}

absl::Span<const HloOpcode> HloOpProfiler::AllSupportedOps() {
  return absl::MakeConstSpan(ops);
}

const absl::flat_hash_set<HloOpcode>& HloOpProfiler::Unsupported() {
  return UnsupportedOps();
}

const absl::flat_hash_set<HloOpcode>& HloOpProfiler::TooFastToMeasure() {
  return TooFastToMeasureOps();
}

/*static*/ std::unique_ptr<HloModule> HloOpProfiler::MakeModuleForMeasurements(
    HloOpcode op, PrimitiveType data_type, int chain_length,
    int64_t num_elements) {
  const Shape shape = ShapeUtil::MakeShape(data_type, {num_elements});
  HloModuleConfig config;
  config.set_debug_options(GetDebugOptionsFromFlags());
  auto module = std::make_unique<HloModule>("module", config);

  HloComputation::Builder entry_builder("entry");
  HloComputation::Builder fusion_builder("fusion");

  HloInstruction* pf = fusion_builder.AddInstruction(
      HloInstruction::CreateParameter(0, shape, "pf"));
  HloInstruction* last = pf;
  // TODO(appujee): This only works when the op takes `Shape` as input; i.e.,
  // fails for kComplex for example.
  for (int i = 0; i < chain_length; ++i) {
    switch (HloOpcodeArity(op).value_or(0)) {
      case 1:
        last = fusion_builder.AddInstruction(
            HloInstruction::CreateUnary(shape, op, last));
        break;
      case 2:
        last = fusion_builder.AddInstruction(
            HloInstruction::CreateBinary(shape, op, last, pf));
        break;
      default:
        LOG(FATAL) << "Unsupported opcode: " << HloOpcodeString(op);
    }
  }
  HloComputation* subcomp =
      module->AddEmbeddedComputation(fusion_builder.Build());
  HloInstruction* p0 = entry_builder.AddInstruction(
      HloInstruction::CreateParameter(0, shape, "p0"));
  entry_builder.AddInstruction(HloInstruction::CreateFusion(
      shape, HloInstruction::FusionKind::kLoop, {p0}, subcomp));
  module->AddEntryComputation(entry_builder.Build());
  VLOG(9) << module->ToString();
  return module;
}

// Returns the median GPU time of `executable` from GPU events around each run.
// Inputs stay on the device, so a run queues no transfers on other streams.
static absl::StatusOr<absl::Duration> MeasureWithExecutionProfile(
    HloRunner& runner, OpaqueExecutable* executable,
    absl::Span<const Literal> args_small,
    absl::Span<const Literal> args_large) {
  ABSL_ASSIGN_OR_RETURN(const HloModule* module,
                   runner.HloModuleFromWrapped(executable));
  const std::vector<ShapeLayout>& layouts =
      module->entry_computation_layout().parameter_layouts();
  auto to_device = [&](absl::Span<const Literal> args)
      -> absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>> {
    std::vector<const Literal*> arg_ptrs;
    arg_ptrs.reserve(args.size());
    for (const Literal& arg : args) {
      arg_ptrs.push_back(&arg);
    }
    ABSL_ASSIGN_OR_RETURN(std::vector<std::unique_ptr<PjRtBuffer>> buffers,
                     runner.TransferLiteralsToDefaultDevice(layouts, arg_ptrs));
    absl::Status status;
    for (const std::unique_ptr<PjRtBuffer>& buffer : buffers) {
      status.Update(buffer->GetReadyFuture().Await());
    }
    ABSL_RETURN_IF_ERROR(status);
    return buffers;
  };
  ABSL_ASSIGN_OR_RETURN(std::vector<std::unique_ptr<PjRtBuffer>> small,
                   to_device(args_small));
  ABSL_ASSIGN_OR_RETURN(std::vector<std::unique_ptr<PjRtBuffer>> large,
                   to_device(args_large));

  // Warmup. Loads the kernel, so the timed runs below can use the delay kernel.
  ABSL_RETURN_IF_ERROR(runner.ExecuteWithDeviceBuffers(executable, small).status());

  std::vector<int64_t> times_ns;
  for (int i = 0; i < 10; ++i) {  // Run a few times to reduce noise.
    for (const std::vector<std::unique_ptr<PjRtBuffer>>* args :
         {&small, &large}) {
      ExecutionProfile profile;
      profile.set_warmup_run_executed(true);
      ExecuteOptions options;
      options.execution_profile = &profile;
      ABSL_RETURN_IF_ERROR(
          runner.ExecuteWithDeviceBuffers(executable, *args, &options)
              .status());
      times_ns.push_back(profile.compute_time_ns());
    }
  }
  absl::c_sort(times_ns);
  const size_t mid = times_ns.size() / 2;
  return absl::Nanoseconds((times_ns[mid - 1] + times_ns[mid] + 1) / 2);
}

absl::StatusOr<absl::Duration> HloOpProfiler::MeasureOpChainDuration(
    HloOpcode op, PrimitiveType data_type, int chain_length) {
  const bool is_rocm = dev_info_.gpu_compute_capability().IsRocm();
  // On ROCm, give each thread of one wave its own element. With a single
  // element the value is uniform, and LLVM moves integer work to the scalar
  // unit, which real kernels do not use for per-element math.
  std::unique_ptr<HloModule> module = MakeModuleForMeasurements(
      op, data_type, chain_length,
      /*num_elements=*/is_rocm ? dev_info_.threads_per_warp() : 1);
  // On ROCm, override --xla_backend_optimization_level. At O0, which
  // hlo_op_profiler_run passes, ocml calls stay out of line and spill on every
  // call, inflating ops like sine more than 10x.
  if (is_rocm) {
    int level =
        DefaultDebugOptionsIgnoringFlags().xla_backend_optimization_level();
    if (ChainFoldsAboveO0(op, data_type)) {
      level = 0;
    }
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_backend_optimization_level(level);
  }
  HloVerifier verifier(/*layout_sensitive=*/true,
                       /*allow_mixed_precision=*/false);
  ABSL_RETURN_IF_ERROR(verifier.Run(&*module).status());

  std::minstd_rand0 engine;
  // Some operations have dynamic duration that depends on the input values.
  // Measure each operation with small and large inputs and average.
  FakeArgumentsOptions small_options;
  small_options.engine = &engine;
  small_options.use_large_range = false;
  ABSL_ASSIGN_OR_RETURN(std::vector<Literal> args_small,
                   MakeFakeArguments(module.get(), small_options));

  FakeArgumentsOptions large_options;
  large_options.engine = &engine;
  large_options.use_large_range = true;
  ABSL_ASSIGN_OR_RETURN(std::vector<Literal> args_large,
                   MakeFakeArguments(module.get(), large_options));
  const absl::Time t_compile_start = absl::Now();
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<OpaqueExecutable> ex,
                   runner_.CreateExecutable(std::move(module),
                                            /*run_hlo_passes=*/false));
  const absl::Duration compile_budget =
      is_rocm ? kRocmCompileBudget : kCompileBudget;
  if (absl::Now() - t_compile_start > compile_budget) {
    return ResourceExhausted("Too slow compilation");
  }

  // On ROCm, the rocprofiler-sdk kernel tracer can deadlock when a code object
  // is unloaded.
  if (is_rocm) {
    if (auto* hlo_runner = dynamic_cast<HloRunner*>(&runner_)) {
      return MeasureWithExecutionProfile(*hlo_runner, ex.get(), args_small,
                                         args_large);
    }
  }

  // Warmup.
  ABSL_RETURN_IF_ERROR(runner_.ExecuteWithExecutable(ex.get(), args_small).status());

  std::unique_ptr<KernelTracer> kernel_tracer = GetKernelTracer();
  if (!kernel_tracer) {
    return FailedPrecondition("Not built with --config=cuda or --config=rocm");
  }
  for (int i = 0; i < 10; ++i) {  // Run a few times to reduce noise.
    ABSL_RETURN_IF_ERROR(
        runner_.ExecuteWithExecutable(ex.get(), args_small).status());
    ABSL_RETURN_IF_ERROR(
        runner_.ExecuteWithExecutable(ex.get(), args_large).status());
  }

  return absl::Nanoseconds(std::move(*kernel_tracer).getMedianKernelTimeNs());
}

HloOpProfiler::HloOpProfiler(HloRunnerInterface* const absl_nonnull runner,
                             const stream_executor::DeviceDescription* const
                             absl_nonnull device_description)
    : runner_(*ABSL_DIE_IF_NULL(runner)),
      dev_info_(*ABSL_DIE_IF_NULL(device_description)),
      // Twice the runtime of a copy (chain_length = 0) kernel.
      min_duration_(2 * MeasureOpChainDuration(HloOpcode::kNegate, F32, 0)
                            .value_or(absl::ZeroDuration())) {
  VLOG(3) << "Minimum kernel duration: " << min_duration_;
  CHECK_GT(min_duration_, absl::ZeroDuration())
      << "Failed to measure kernel runtime";
}

absl::StatusOr<HloInstructionProfile> HloOpProfiler::MeasureClockCyclesPerOp(
    HloOpcode op, PrimitiveType data_type) {
  VLOG(2) << "Measuring " << HloOpcodeString(op) << " "
          << primitive_util::LowercasePrimitiveTypeName(data_type);

  // Longer chains are too slow to compile.
  constexpr int kMinOpChainLength = 16;
  // If you get "too fast to measure" errors on faster GPUs, try increasing
  // kMaxOpChainLength.
  constexpr int kMaxOpChainLength = 16 * 1024;

  absl::Duration duration = absl::ZeroDuration();
  int chain_length = kMinOpChainLength;
  // Double the length of the operation chain until it becomes measurable
  // compared to the overhead.
  do {
    if (chain_length * 2 > kMaxOpChainLength) {
      return FailedPrecondition("%s is too fast to measure",
                                HloOpcodeString(op));
    }
    ABSL_ASSIGN_OR_RETURN(duration,
                     MeasureOpChainDuration(op, data_type, chain_length));
    VLOG(3) << chain_length << "\t" << duration;
    chain_length *= 2;
  } while (duration < min_duration_);

  ABSL_ASSIGN_OR_RETURN(absl::Duration double_duration,
                   MeasureOpChainDuration(op, data_type, chain_length));
  VLOG(3) << chain_length << "\t" << double_duration;

  // The difference between t_double and t corresponds to half of chain_length.
  const absl::Duration time_per_op =
      (double_duration - duration) * 2.0 / chain_length;

  const float clocks_per_nanosecond =
      dev_info_.clock_rate_ghz() * 2;  // 2 for FMA
  const int64_t n_clocks =
      absl::ToInt64Nanoseconds(time_per_op) * clocks_per_nanosecond;
  VLOG(3) << time_per_op << " = " << n_clocks << " clock cycles";
  HloInstructionProfile profile;
  profile.mutable_instruction()->mutable_opcode()->assign(HloOpcodeString(op));
  profile.mutable_instruction()->mutable_shape()->set_element_type(data_type);
  profile.set_clock_cycles(n_clocks);
  return profile;
}

}  // namespace gpu
}  // namespace xla
