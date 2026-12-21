/* Copyright 2022 The OpenXLA Authors. All Rights Reserved.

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

#include "xla/mlir/tools/mlir_interpreter/dialects/scf.h"

#include <cassert>   // NOLINT
#include <cstdint>   // NOLINT
#include <iterator>  // NOLINT
#include <limits>
#include <memory>    // NOLINT
#include <utility>   // NOLINT

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/DebugStringHelper.h"
#include "mlir/Support/LLVM.h"
#include "xla/mlir/tools/mlir_interpreter/dialects/util.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter_value.h"
#include "xla/mlir/tools/mlir_interpreter/framework/registration.h"
#include "xla/mlir/tools/mlir_interpreter/framework/tensor_or_memref.h"

namespace mlir {
namespace interpreter {
namespace {

class ParallelSideChannel : public InterpreterSideChannel {
 public:
  explicit ParallelSideChannel(llvm::SmallVector<InterpreterValue>& results)
      : results_(results) {}

  InterpreterValue& result(int index) const { return results_[index]; }

 private:
  SmallVector<InterpreterValue>& results_;
};

// Takes bounds as raw InterpreterValues (supporting both `index` and signless
// integer IVs per SCF spec) to validate `iv_type` before reading operands and
// avoid premature `int64_t` conversion.
llvm::SmallVector<InterpreterValue> For(InterpreterState& state, scf::ForOp op,
                                        const InterpreterValue& lb_val,
                                        const InterpreterValue& ub_val,
                                        const InterpreterValue& step_val,
                                        ArrayRef<InterpreterValue> inits) {
  mlir::Type iv_type = op.getLowerBound().getType();
  unsigned bitwidth = 0;
  if (iv_type.isIndex()) {
    bitwidth = static_cast<unsigned>(state.GetOptions().index_bitwidth);
  } else if (unsigned width = mlir::cast<IntegerType>(iv_type).getWidth();
             width == 1 || width == 8 || width == 16 || width == 32 ||
             width == 64) {
    bitwidth = width;
  }
  if (bitwidth == 0) {
    state.AddFailure(absl::UnimplementedError(
        absl::StrCat("unsupported scf.for induction variable type: ",
                     mlir::debugString(iv_type))));
    return {};
  }

  const bool is_unsigned = op.getUnsignedCmp();
  const llvm::APInt lb(bitwidth, lb_val.AsUInt());
  const llvm::APInt ub(bitwidth, ub_val.AsUInt());
  const llvm::APInt step(bitwidth, step_val.AsUInt());

  if (is_unsigned ? step.isZero() : step.isNonPositive()) {
    state.AddFailure(absl::FailedPreconditionError(
        "scf.for step must be strictly positive"));
    return {};
  }

  auto is_less = [is_unsigned](const llvm::APInt& lhs, const llvm::APInt& rhs) {
    return is_unsigned ? lhs.ult(rhs) : lhs.slt(rhs);
  };
  if (is_less(lb, ub)) {
    // Per MLIR scf.for semantics, the exit value `lb + n * step` must be
    // representable in the IV type. Because `lb < ub <= max_val` and
    // `step > 0`, `(ub - lb - 1)` and `(max_val - lb)` are exact unsigned
    // distances in two's complement, and the exit value overflows iff
    // `floor((ub - lb - 1) / step) >= floor((max_val - lb) / step)`.
    const llvm::APInt max_val = is_unsigned
                                    ? llvm::APInt::getMaxValue(bitwidth)
                                    : llvm::APInt::getSignedMaxValue(bitwidth);
    if ((ub - lb - 1).udiv(step).uge((max_val - lb).udiv(step))) {
      state.AddFailure(absl::FailedPreconditionError(
          "scf.for induction variable overflows"));
      return {};
    }
  }

  llvm::SmallVector<InterpreterValue> results;
  results.reserve(inits.size());
  for (int64_t i = 0; i < inits.size(); ++i) {
    results.push_back(GetInitOperand(op.getInitArgs(), i, inits));
  }

  auto& region = op->getRegion(0);
  for (llvm::APInt iv = lb; is_less(iv, ub); iv += step) {
    SmallVector<InterpreterValue> inputs;
    inputs.reserve(1 + results.size());
    state.DispatchScalarType(iv_type, [&](auto dummy) {
      inputs.push_back(
          InterpreterValue{static_cast<decltype(dummy)>(iv.getZExtValue())});
    });
    llvm::copy(results, std::back_inserter(inputs));
    results = Interpret(state, region, inputs);
    if (state.HasFailure()) {
      return {};
    }
  }
  return results;
}

llvm::SmallVector<InterpreterValue> ForAll(
    InterpreterState& state, scf::ForallOp op,
    ArrayRef<InterpreterValue> dynamic_lower_bounds,
    ArrayRef<InterpreterValue> dynamic_upper_bounds,
    ArrayRef<InterpreterValue> dynamic_steps,
    ArrayRef<InterpreterValue> inits) {
  bool is_bufferized = op.getNumResults() == 0;

  // Clone any tensors that are passed in `shared_outs`.
  SmallVector<InterpreterValue> outs = llvm::to_vector(inits);
  for (auto [type, out] : llvm::zip(op.getOutputs().getTypes(), outs)) {
    if (isa<TensorType>(type)) {
      out = out.Clone();
    }
  }

  auto lbs = ReplaceDynamicVals(op.getStaticLowerBound(), dynamic_lower_bounds);
  auto ubs = ReplaceDynamicVals(op.getStaticUpperBound(), dynamic_upper_bounds);
  auto steps = ReplaceDynamicVals(op.getStaticStep(), dynamic_steps);
  // Static bounds/steps come from 64-bit MLIR attributes and must be narrowed
  // to 32-bit index semantics before computing `iter_sizes`.
  if (state.GetOptions().index_bitwidth == IndexBitWidth::k32) {
    auto narrow = [](SmallVector<int64_t>& vals) {
      for (int64_t& val : vals) {
        val = static_cast<int32_t>(val);
      }
    };
    narrow(lbs);
    narrow(ubs);
    narrow(steps);
  }

  SmallVector<int64_t> iter_sizes;
  for (auto [lb, ub, step] : llvm::zip(lbs, ubs, steps)) {
    if (step <= 0) {
      state.AddFailure("invalid step");
      return {};
    }
    if (ub <= lb) {
      iter_sizes.push_back(0);
      continue;
    }
    const uint64_t count =
        (static_cast<uint64_t>(ub) - static_cast<uint64_t>(lb) - 1) /
            static_cast<uint64_t>(step) +
        1;
    if (count > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      state.AddFailure("scf.forall trip count overflows int64_t");
      return {};
    }
    iter_sizes.push_back(static_cast<int64_t>(count));
  }

  // Make a fake buffer view to abuse its index iterator.
  BufferView view{0, std::move(iter_sizes), {}};
  for (const auto& indices : view.Indices()) {
    SmallVector<InterpreterValue> args;
    for (auto [i, lb, step] : llvm::zip(indices, lbs, steps)) {
      const int64_t iv = static_cast<int64_t>(static_cast<uint64_t>(lb) +
                                              static_cast<uint64_t>(i) *
                                                  static_cast<uint64_t>(step));
      args.push_back(state.MakeIndex(iv));
    }
    llvm::copy(outs, std::back_inserter(args));

    auto yielded = Interpret(state, op->getRegion(0), args);
    if (state.HasFailure()) {
      break;
    }
    assert(yielded.empty() && "forall loop shouldn't have yielded anything");
  }

  if (is_bufferized) {
    return {};
  }
  return outs;
}

void InParallel(InterpreterState& state, scf::InParallelOp op) {
  Interpret(state, op.getRegion(), {});
}

llvm::SmallVector<InterpreterValue> If(InterpreterState& state, scf::IfOp op,
                                       bool condition) {
  if (condition) {
    return Interpret(state, op.getThenRegion(), {});
  }
  if (op.getElseRegion().hasOneBlock()) {
    return Interpret(state, op.getElseRegion(), {});
  }
  return {};
}

llvm::SmallVector<InterpreterValue> Parallel(InterpreterState& state,
                                             scf::ParallelOp parallel,
                                             ArrayRef<int64_t> lbs,
                                             ArrayRef<int64_t> ubs,
                                             ArrayRef<int64_t> steps,
                                             ArrayRef<InterpreterValue> inits) {
  llvm::SmallVector<InterpreterValue> results;
  for (int64_t i = 0; i < parallel.getNumReductions(); ++i) {
    results.push_back(GetInitOperand(parallel.getInitVals(), i, inits));
  }

  BufferView iter;
  for (auto [lb, ub, step] : llvm::zip(lbs, ubs, steps)) {
    iter.sizes.push_back((ub - lb + (step - 1)) / step);
  }

  // Make the results available to reduce ops.
  state.GetTopScope()->SetSideChannel(
      std::make_shared<ParallelSideChannel>(results));
  for (const auto& indices : iter.Indices()) {
    SmallVector<InterpreterValue> iter_args;
    for (auto [i, lb, step] : llvm::zip(indices, lbs, steps)) {
      iter_args.push_back(state.MakeIndex(i * step + lb));
    }

    // Execute the region. It has no results.
    Interpret(state, parallel.getRegion(), iter_args);
  }

  return results;
}

void Reduce(InterpreterState& state, scf::ReduceOp reduce,
            ArrayRef<InterpreterValue> operands) {
  if (operands.size() != reduce.getNumRegions()) {
    state.AddFailure("reduce op has wrong number of operands");
    return;
  }
  for (int i = 0; i < reduce.getNumRegions(); ++i) {
    auto& accumulator =
        state.GetTopScope()->GetSideChannel<ParallelSideChannel>()->result(i);
    auto results =
        Interpret(state, reduce.getRegion(i), {accumulator, operands[i]});
    if (state.HasFailure()) {
      return;
    }
    accumulator = results.front();
  }
}

llvm::SmallVector<InterpreterValue> While(
    InterpreterState& state, scf::WhileOp op,
    MutableArrayRef<InterpreterValue> inits) {
  auto loop_vars = Interpret(state, op.getBefore(), inits);
  while (!state.HasFailure() && std::get<bool>(loop_vars.front().storage)) {
    loop_vars = Interpret(state, op.getAfter(),
                          ArrayRef<InterpreterValue>(loop_vars).drop_front());
    if (state.HasFailure()) {
      break;
    }
    loop_vars = Interpret(state, op.getBefore(), loop_vars);
  }
  if (state.HasFailure()) {
    return {};
  }
  loop_vars.erase(loop_vars.begin());
  return loop_vars;
}

}  // namespace

void RegisterScfOps(OpRegistry& registry) {
  registry.Register("scf.condition", NoOpTerminator);
  registry.Register("scf.reduce.return", NoOpTerminator);
  registry.Register("scf.yield", NoOpTerminator);
  registry.Register(ForAll);
  registry.Register(InParallel);
  registry.Register(Parallel);
  registry.Register(Reduce);
  registry.Register(For);
  registry.Register(If);
  registry.Register(While);
}

}  // namespace interpreter
}  // namespace mlir
