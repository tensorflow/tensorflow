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
#include <memory>

#include "mlir/Dialect/Arith/IR/Arith.h"  // IWYU pragma: keep
#include "mlir/Dialect/Complex/IR/Complex.h"  // IWYU pragma: keep
#include "mlir/Dialect/Func/IR/FuncOps.h"  // IWYU pragma: keep
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"  // IWYU pragma: keep
#include "mlir/Dialect/SCF/IR/SCF.h"  // IWYU pragma: keep
#include "mlir/Dialect/Tensor/IR/Tensor.h"  // IWYU pragma: keep
#include "mlir/Dialect/Vector/IR/VectorOps.h"  // IWYU pragma: keep
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LogicalResult.h"
#include "xla/backends/cpu/codegen/emitters/transforms/passes.h"
#include "xla/codegen/device_spec.h"
#include "xla/codegen/emitters/ir/xla_dialect.h"  // IWYU pragma: keep
#include "xla/codegen/emitters/transforms/lower_tensors_common.h"

namespace xla::cpu {

#define GEN_PASS_DEF_LOWERTENSORSPASS
#include "xla/backends/cpu/codegen/emitters/transforms/passes.h.inc"

namespace {

class LowerTensorsPass : public impl::LowerTensorsPassBase<LowerTensorsPass> {
 public:
  using LowerTensorsPassBase::LowerTensorsPassBase;

  void runOnOperation() override {
    emitters::LowerTensorsConfig config;
    config.allow_mixed_tensor_results = true;
    config.atomic_sub_byte_inserts = false;
    config.min_atomic_bit_width = 8;
    // LLVM's LoopIdiomRecognizePass rewrites contiguous loops with unordered
    // atomic loads or stores into @llvm.memcpy.element.unordered.atomic,
    // emitting unresolved __llvm_memcpy_element_unordered_atomic_* calls in the
    // XLA:CPU JIT; monotonic loads and stores block that rewrite with identical
    // codegen.
    config.atomic_load_store_ordering = mlir::LLVM::AtomicOrdering::monotonic;
    config.max_cas_bit_width = max_atomic_rmw_bit_width_;
    config.max_direct_atomic_store_bit_width = max_atomic_store_bit_width_;
    config.max_direct_atomic_rmw_bit_width = max_atomic_rmw_bit_width_;
    if (mlir::failed(emitters::LowerTensors(getOperation(), config))) {
      signalPassFailure();
    }
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createLowerTensorsPass(
    const CpuDeviceSpec& cpu_device_spec) {
  LowerTensorsPassOptions options;
  options.max_atomic_store_bit_width_ =
      cpu_device_spec.max_atomic_store_bit_width;
  options.max_atomic_rmw_bit_width_ = cpu_device_spec.max_atomic_rmw_bit_width;
  return createLowerTensorsPass(options);
}

}  // namespace xla::cpu
