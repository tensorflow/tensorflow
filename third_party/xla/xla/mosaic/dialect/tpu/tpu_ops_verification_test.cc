/* Copyright 2025 The OpenXLA Authors.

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

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/IR/ArithDialect.h"
#include "mlir/Dialect/Func/IR/FuncDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/IR/MemRefDialect.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/LLVM.h"
#include "xla/layout.h"
#include "xla/mlir/utils/error_util.h"
#include "xla/mosaic/dialect/tpu/tpu_dialect.h"

namespace mlir::tpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::HasSubstr;

class TpuOpsVerificationTest : public ::testing::Test {
 protected:
  TpuOpsVerificationTest()
      : context_([]() {
          DialectRegistry registry;
          registry.insert<arith::ArithDialect, func::FuncDialect,
                          memref::MemRefDialect, TPUDialect>();
          return registry;
        }()),
        builder_(UnknownLoc::get(&context_), &context_) {
    context_.loadAllAvailableDialects();
    context_.printOpOnDiagnostic(true);
  }
  ~TpuOpsVerificationTest() override {
    for (int i = ops_.size() - 1; i >= 0; --i) {
      ops_[i]->erase();
    }
  }

  template <typename OpTy, typename... Args>
  OpTy Create(Args&&... args) {
    OpTy op = OpTy::create(builder_, std::forward<Args>(args)...);
    ops_.push_back(op.getOperation());
    return op;
  }

  template <typename OpTy>
  absl::Status VerifyOp(OpTy op) {
    BaseScopedDiagnosticHandler diag(&context_);
    if (succeeded(verify(op))) {
      return absl::OkStatus();
    }
    return diag.ConsumeStatus();
  }

  Type i32() { return builder_.getI32Type(); }

  MemRefType GetMemRefType(
      ArrayRef<int64_t> shape, Type element_type,
      std::optional<MemorySpace> memory_space = std::nullopt) {
    return MemRefType::get(
        shape, element_type, nullptr,
        memory_space.has_value()
            ? MemorySpaceAttr::get(builder_.getContext(), *memory_space)
            : Attribute());
  }

  Value AllocaI32(ArrayRef<int64_t> shape,
                  std::optional<MemorySpace> memory_space = std::nullopt) {
    return Create<memref::AllocaOp>(GetMemRefType(shape, i32(), memory_space))
        .getMemref();
  }

  Value AllocaSemaphore() {
    return Create<tpu::AllocaSemaphoreOp>(
               GetMemRefType({}, SemaphoreType::get(builder_.getContext()),
                             MemorySpace::kSemaphoreMem))
        .getResult();
  }

  Value AllocaDMASemaphore() {
    return Create<tpu::AllocaSemaphoreOp>(
               GetMemRefType({}, DMASemaphoreType::get(builder_.getContext()),
                             MemorySpace::kSemaphoreMem))
        .getResult();
  }

  Value ConstantI1Vector(ArrayRef<int64_t> shape, ArrayRef<bool> values) {
    return Create<arith::ConstantOp>(
               /*result=*/VectorType::get(shape, builder().getI1Type()),
               /*value=*/builder().getBoolVectorAttr(values))
        .getResult();
  }

  Value ConstantI8Vector(ArrayRef<int64_t> shape, ArrayRef<int8_t> values) {
    return Create<arith::ConstantOp>(
               /*result=*/VectorType::get(shape, builder().getI8Type()),
               /*value=*/dyn_cast<TypedAttr>(
                   builder().getDenseI8ArrayAttr(values)))
        .getResult();
  }

  Value ConstantIndexVector(ArrayRef<int64_t> shape, ArrayRef<int64_t> values) {
    return Create<arith::ConstantOp>(
               /*result=*/VectorType::get(shape, builder().getIndexType()),
               /*value=*/builder().getIndexVectorAttr(values))
        .getResult();
  }

  Value ConstantI32Vector(ArrayRef<int64_t> shape, ArrayRef<int32_t> values) {
    return Create<arith::ConstantOp>(
               /*result=*/VectorType::get(shape, i32()),
               /*value=*/builder().getI32VectorAttr(values))
        .getResult();
  }

  Value ConstantBF16Vector(ArrayRef<int64_t> shape, float value) {
    VectorType bf16_vector_type =
        VectorType::get(shape, builder().getBF16Type());
    return Create<arith::ConstantOp>(
               /*result=*/bf16_vector_type,
               /*value=*/SplatElementsAttr::get(
                   bf16_vector_type,
                   builder().getFloatAttr(builder().getBF16Type(), value)))
        .getResult();
  }

  Value ConstantF32Vector(ArrayRef<int64_t> shape, ArrayRef<float> values) {
    auto ty = VectorType::get(shape, builder().getF32Type());
    return Create<arith::ConstantOp>(
               /*result=*/ty,
               /*value=*/DenseElementsAttr::get(ty, values))
        .getResult();
  }

  ImplicitLocOpBuilder& builder() { return builder_; }

 private:
  MLIRContext context_;
  ImplicitLocOpBuilder builder_;
  std::vector<Operation*> ops_;
};

class TpuOpsVectorSubcoreVerificationTest : public TpuOpsVerificationTest {
 protected:
  TpuOpsVectorSubcoreVerificationTest() {
    auto func_op = Create<func::FuncOp>("vector_kernel",
                                        builder().getFunctionType({}, {}));
    func_op->setAttr(
        TPUDialect::GetCoreTypeKey(),
        CoreTypeAttr::get(builder().getContext(), CoreType::kScVectorSubcore));
    builder().setInsertionPointToStart(func_op.addEntryBlock());
  }
};

TEST_F(TpuOpsVerificationTest, VectorLoadVerificationWorks) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  auto vl = Create<VectorLoadOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0},
      /*strides=*/builder().getDenseI32ArrayAttr({}),
      /*mask=*/nullptr);

  ASSERT_OK(VerifyOp(vl));
}

TEST_F(TpuOpsVerificationTest,
       VectorLoadRankOfStridesDoesNotMatchBaseMemrefRank) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  auto vl = Create<VectorLoadOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0},
      /*strides=*/builder().getDenseI32ArrayAttr({1, 1, 1, 1}),
      /*mask=*/nullptr);
  ASSERT_THAT(VerifyOp(vl), StatusIs(_, HasSubstr("Expected 1 strides.")));
}

TEST_F(TpuOpsVerificationTest, VectorLoadStridesFeatureNotImplemented) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  auto vl = Create<VectorLoadOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0},
      /*strides=*/builder().getDenseI32ArrayAttr({1}),
      /*mask=*/nullptr);
  ASSERT_THAT(
      VerifyOp(vl),
      StatusIs(
          _, HasSubstr("Not implemented: general vector load with strides.")));
}

TEST_F(TpuOpsVerificationTest, VectorLoadBaseAndResultTypesDoNotMatch) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  auto vl = Create<VectorLoadOp>(
      /*result=*/VectorType::get({8}, builder().getF32Type()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0},
      /*strides=*/builder().getDenseI32ArrayAttr({}),
      /*mask=*/nullptr);

  ASSERT_THAT(
      VerifyOp(vl),
      StatusIs(_,
               HasSubstr("Expected base and result element type to match.")));
}

TEST_F(TpuOpsVerificationTest,
       VectorLoadRankOfIndicesDoesNotMatchBaseMemrefRank) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  auto vl = Create<VectorLoadOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0, c0},
      /*strides=*/builder().getDenseI32ArrayAttr({}),
      /*mask=*/nullptr);

  ASSERT_THAT(VerifyOp(vl), StatusIs(_, HasSubstr("Expected 1 indices.")));
}

TEST_F(TpuOpsVerificationTest, VectorLoadValidMaskSucceeds) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({8, 128}, MemorySpace::kVmem);
  Value mask = ConstantI32Vector(/*shape=*/{8, 1},
                                 /*values=*/{1, 1, 1, 1, 1, 1, 1, 1});
  auto vl = Create<VectorLoadOp>(
      /*result=*/VectorType::get({8, 128}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*strides=*/builder().getDenseI32ArrayAttr({}),
      /*mask=*/mask);

  ASSERT_OK(VerifyOp(vl));
}

TEST_F(TpuOpsVerificationTest, VectorLoadMaskInvalidResultBitWidth) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  auto memref = Create<memref::AllocaOp>(
      GetMemRefType({8, 128}, builder().getI64Type(), MemorySpace::kVmem));
  Value mask = ConstantI32Vector(/*shape=*/{8, 1},
                                 /*values=*/{1, 1, 1, 1, 1, 1, 1, 1});
  auto vl = Create<VectorLoadOp>(
      /*result=*/VectorType::get({8, 128}, builder().getI64Type()),
      /*base=*/memref.getMemref(),
      /*indices=*/ValueRange{c0, c0},
      /*strides=*/builder().getDenseI32ArrayAttr({}),
      /*mask=*/mask);

  ASSERT_THAT(
      VerifyOp(vl),
      StatusIs(
          _, HasSubstr(
                 "Not implemented: masked load with non-32-bit element type")));
}

TEST_F(TpuOpsVerificationTest,
       VectorLoadMaskNotBroadcastableToResultShapeInvalidMinor) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({8, 128}, MemorySpace::kVmem);
  Value mask = ConstantI32Vector(/*shape=*/{8, 2},
                                 /*values=*/{1});
  auto vl = Create<VectorLoadOp>(
      /*result=*/VectorType::get({8, 128}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*strides=*/builder().getDenseI32ArrayAttr({}),
      /*mask=*/mask);

  ASSERT_THAT(
      VerifyOp(vl),
      StatusIs(
          _, HasSubstr(
                 "Expected mask shape to be broadcastable to result shape.")));
}

TEST_F(TpuOpsVerificationTest,
       VectorLoadMaskNotBroadcastableToResultShapeInvalidMajor) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({8, 128}, MemorySpace::kVmem);
  Value mask = ConstantI32Vector(/*shape=*/{5, 1},
                                 /*values=*/{1});
  auto vl = Create<VectorLoadOp>(
      /*result=*/VectorType::get({8, 128}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*strides=*/builder().getDenseI32ArrayAttr({}),
      /*mask=*/mask);

  ASSERT_THAT(
      VerifyOp(vl),
      StatusIs(
          _, HasSubstr(
                 "Expected mask shape to be broadcastable to result shape.")));
}

TEST_F(TpuOpsVerificationTest, VectorLoadInvalidMemorySpace) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({8}, MemorySpace::kHbm);
  auto vl = Create<VectorLoadOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0},
      /*strides=*/builder().getDenseI32ArrayAttr({}),
      /*mask=*/nullptr);

  ASSERT_THAT(VerifyOp(vl),
              StatusIs(_, HasSubstr("Expected base memref to be in VMEM.")));
}

TEST_F(TpuOpsVerificationTest, VectorStoreInvalidMemorySpace) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({8}, MemorySpace::kHbm);
  Value vector_to_store = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  auto vs = Create<VectorStoreOp>(
      /*valueToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{c0},
      /*strides=*/builder().getDenseI32ArrayAttr({}),
      /*mask=*/nullptr);

  ASSERT_THAT(VerifyOp(vs),
              StatusIs(_, HasSubstr("Expected base memref to be in VMEM.")));
}

TEST_F(TpuOpsVerificationTest, CompressStoreVregValid) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value vector_to_store = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Value mask = ConstantI1Vector(
      /*shape=*/{8},
      /*values=*/{true, false, true, false, true, false, true, false});
  auto cs = Create<CompressStoreVregOp>(
      /*valueToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{c0},
      /*mask=*/mask,
      /*add=*/builder().getBoolAttr(false));

  ASSERT_OK(VerifyOp(cs));
}

TEST_F(TpuOpsVerificationTest, CompressStoreVregValid2D) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({8, 2}, MemorySpace::kVmem);
  Value vector_to_store = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Value mask = ConstantI1Vector(
      /*shape=*/{8},
      /*values=*/{true, false, true, false, true, false, true, false});
  auto cs = Create<CompressStoreVregOp>(
      /*valueToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*add=*/builder().getBoolAttr(false));

  ASSERT_OK(VerifyOp(cs));
}

// Packed types use a (lane_count, packing) vreg with a lane mask, so only
// dimension 0 has to match the mask.
TEST_F(TpuOpsVerificationTest, CompressStoreVregValidPacked) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref =
      Create<memref::AllocaOp>(
          GetMemRefType({16}, builder().getBF16Type(), MemorySpace::kVmem))
          .getMemref();
  Value vector_to_store = ConstantBF16Vector(/*shape=*/{8, 2}, /*value=*/1.0f);
  Value mask = ConstantI1Vector(
      /*shape=*/{8},
      /*values=*/{true, false, true, false, true, false, true, false});
  auto cs = Create<CompressStoreVregOp>(
      /*valueToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{c0},
      /*mask=*/mask,
      /*add=*/builder().getBoolAttr(false));

  ASSERT_OK(VerifyOp(cs));
}

TEST_F(TpuOpsVerificationTest, CompressStoreVregInvalidMemorySpace) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({8}, MemorySpace::kHbm);
  Value vector_to_store = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Value mask = ConstantI1Vector(
      /*shape=*/{8},
      /*values=*/{true, false, true, false, true, false, true, false});
  auto cs = Create<CompressStoreVregOp>(
      /*valueToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{c0},
      /*mask=*/mask,
      /*add=*/builder().getBoolAttr(false));

  ASSERT_THAT(VerifyOp(cs),
              StatusIs(_, HasSubstr("Expected base memref to be in VMEM.")));
}

TEST_F(TpuOpsVerificationTest, CompressStoreVregMismatchedMaskShape) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value vector_to_store = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Value mask = ConstantI1Vector(/*shape=*/{4},
                                /*values=*/{true, true, true, true});
  auto cs = Create<CompressStoreVregOp>(
      /*valueToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{c0},
      /*mask=*/mask,
      /*add=*/builder().getBoolAttr(false));

  ASSERT_THAT(
      VerifyOp(cs),
      StatusIs(
          _,
          HasSubstr(
              "Expected valueToStore dimension 0 to match mask dimension 0")));
}

TEST_F(TpuOpsVerificationTest, ExpandLoadVregValid) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value mask = ConstantI1Vector(
      /*shape=*/{8},
      /*values=*/{true, false, true, false, true, false, true, false});
  auto el = Create<ExpandLoadVregOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0},
      /*mask=*/mask);

  ASSERT_OK(VerifyOp(el));
}

// Packed types use a (lane_count, packing) vreg with a lane mask, so only
// dimension 0 has to match the mask.
TEST_F(TpuOpsVerificationTest, ExpandLoadVregValidPacked) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref =
      Create<memref::AllocaOp>(
          GetMemRefType({16}, builder().getBF16Type(), MemorySpace::kVmem))
          .getMemref();
  Value mask = ConstantI1Vector(
      /*shape=*/{8},
      /*values=*/{true, false, true, false, true, false, true, false});
  auto el = Create<ExpandLoadVregOp>(
      /*result=*/VectorType::get({8, 2}, builder().getBF16Type()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0},
      /*mask=*/mask);

  ASSERT_OK(VerifyOp(el));
}

TEST_F(TpuOpsVerificationTest, ExpandLoadVregInvalidMemorySpace) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({8}, MemorySpace::kHbm);
  Value mask = ConstantI1Vector(
      /*shape=*/{8},
      /*values=*/{true, false, true, false, true, false, true, false});
  auto el = Create<ExpandLoadVregOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0},
      /*mask=*/mask);

  ASSERT_THAT(VerifyOp(el),
              StatusIs(_, HasSubstr("Expected base memref to be in VMEM.")));
}

TEST_F(TpuOpsVerificationTest, ExpandLoadVregMismatchedMaskShape) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value mask = ConstantI1Vector(/*shape=*/{4},
                                /*values=*/{true, true, true, true});
  auto el = Create<ExpandLoadVregOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0},
      /*mask=*/mask);

  ASSERT_THAT(
      VerifyOp(el),
      StatusIs(_,
               HasSubstr("Expected result dimension 0 to match mask dimension "
                         "0")));
}

TEST_F(TpuOpsVerificationTest, ExpandLoadVregMismatchedIndicesCount) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value mask = ConstantI1Vector(
      /*shape=*/{8},
      /*values=*/{true, false, true, false, true, false, true, false});
  auto el = Create<ExpandLoadVregOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask);

  ASSERT_THAT(VerifyOp(el), StatusIs(_, HasSubstr("Expected 1 indices.")));
}

TEST_F(TpuOpsVerificationTest, VectorCompressStoreValid) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({4, 16}, MemorySpace::kVmem);
  Value vector_to_store = ConstantI32Vector(/*shape=*/{2, 8}, /*values=*/{1});
  Value mask = ConstantI1Vector(/*shape=*/{2, 8},
                                /*values=*/SmallVector<bool>(16, true));
  auto cs = Create<VectorCompressStoreOp>(
      /*valueToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*compress_dim=*/builder().getI32IntegerAttr(1),
      /*add=*/builder().getBoolAttr(false));

  ASSERT_OK(VerifyOp(cs));
}

// Packed (sub-32-bit) types pass verification with a mask of the same shape as
// valueToStore: they are rejected later, in the vector layout passes, until
// packed compressed stores are supported.
TEST_F(TpuOpsVerificationTest, VectorCompressStoreValidPacked) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref =
      Create<memref::AllocaOp>(
          GetMemRefType({4, 16}, builder().getBF16Type(), MemorySpace::kVmem))
          .getMemref();
  Value vector_to_store = ConstantBF16Vector(/*shape=*/{2, 8}, /*value=*/1.0f);
  Value mask = ConstantI1Vector(/*shape=*/{2, 8},
                                /*values=*/SmallVector<bool>(16, true));
  auto cs = Create<VectorCompressStoreOp>(
      /*valueToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*compress_dim=*/builder().getI32IntegerAttr(1),
      /*add=*/builder().getBoolAttr(false));
  ASSERT_OK(VerifyOp(cs));
}

TEST_F(TpuOpsVerificationTest, VectorCompressStorePackedMismatchedMaskShape) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref =
      Create<memref::AllocaOp>(
          GetMemRefType({4, 16}, builder().getBF16Type(), MemorySpace::kVmem))
          .getMemref();
  Value vector_to_store = ConstantBF16Vector(/*shape=*/{2, 8}, /*value=*/1.0f);
  Value mask = ConstantI1Vector(/*shape=*/{2, 4},
                                /*values=*/SmallVector<bool>(8, true));
  auto cs = Create<VectorCompressStoreOp>(
      /*valueToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*compress_dim=*/builder().getI32IntegerAttr(1),
      /*add=*/builder().getBoolAttr(false));
  ASSERT_THAT(
      VerifyOp(cs),
      StatusIs(_, HasSubstr("Expected mask shape to match value shape: (2, 8). "
                            "Got: (2, 4).")));
}

TEST_F(TpuOpsVerificationTest, VectorCompressStoreInvalidMemorySpace) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({4, 16}, MemorySpace::kHbm);
  Value vector_to_store = ConstantI32Vector(/*shape=*/{2, 8}, /*values=*/{1});
  Value mask = ConstantI1Vector(/*shape=*/{2, 8},
                                /*values=*/SmallVector<bool>(16, true));
  auto cs = Create<VectorCompressStoreOp>(
      /*valueToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*compress_dim=*/builder().getI32IntegerAttr(1),
      /*add=*/builder().getBoolAttr(false));

  ASSERT_THAT(VerifyOp(cs),
              StatusIs(_, HasSubstr("Expected base memref to be in VMEM.")));
}

TEST_F(TpuOpsVerificationTest, VectorCompressStoreMismatchedRank) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({4, 16}, MemorySpace::kVmem);
  Value vector_to_store = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Value mask = ConstantI1Vector(/*shape=*/{8},
                                /*values=*/SmallVector<bool>(8, true));
  auto cs = Create<VectorCompressStoreOp>(
      /*valueToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*compress_dim=*/builder().getI32IntegerAttr(1),
      /*add=*/builder().getBoolAttr(false));

  ASSERT_THAT(VerifyOp(cs),
              StatusIs(_, HasSubstr("Expected valueToStore to have the same "
                                    "rank as base (2). Got: 1.")));
}

TEST_F(TpuOpsVerificationTest, VectorCompressStoreMismatchedIndicesCount) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({4, 16}, MemorySpace::kVmem);
  Value vector_to_store = ConstantI32Vector(/*shape=*/{2, 8}, /*values=*/{1});
  Value mask = ConstantI1Vector(/*shape=*/{2, 8},
                                /*values=*/SmallVector<bool>(16, true));
  auto cs = Create<VectorCompressStoreOp>(
      /*valueToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{c0},
      /*mask=*/mask,
      /*compress_dim=*/builder().getI32IntegerAttr(1),
      /*add=*/builder().getBoolAttr(false));

  ASSERT_THAT(VerifyOp(cs), StatusIs(_, HasSubstr("Expected 2 indices.")));
}

TEST_F(TpuOpsVerificationTest, VectorCompressStoreCompressDimOutOfRange) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({4, 16}, MemorySpace::kVmem);
  Value vector_to_store = ConstantI32Vector(/*shape=*/{2, 8}, /*values=*/{1});
  Value mask = ConstantI1Vector(/*shape=*/{2, 8},
                                /*values=*/SmallVector<bool>(16, true));
  auto cs = Create<VectorCompressStoreOp>(
      /*valueToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*compress_dim=*/builder().getI32IntegerAttr(2),
      /*add=*/builder().getBoolAttr(false));

  ASSERT_THAT(
      VerifyOp(cs),
      StatusIs(_, HasSubstr("Expected compress_dim to be in [0, 2). Got: 2.")));
}

TEST_F(TpuOpsVerificationTest, VectorCompressStoreNonMinormostCompressDim) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({4, 16}, MemorySpace::kVmem);
  Value vector_to_store = ConstantI32Vector(/*shape=*/{2, 8}, /*values=*/{1});
  Value mask = ConstantI1Vector(/*shape=*/{2, 8},
                                /*values=*/SmallVector<bool>(16, true));
  auto cs = Create<VectorCompressStoreOp>(
      /*valueToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*compress_dim=*/builder().getI32IntegerAttr(0),
      /*add=*/builder().getBoolAttr(false));

  ASSERT_OK(VerifyOp(cs));
}

TEST_F(TpuOpsVerificationTest, VectorCompressStoreMismatchedMaskShape) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({4, 16}, MemorySpace::kVmem);
  Value vector_to_store = ConstantI32Vector(/*shape=*/{2, 8}, /*values=*/{1});
  Value mask = ConstantI1Vector(/*shape=*/{2, 4},
                                /*values=*/SmallVector<bool>(8, true));
  auto cs = Create<VectorCompressStoreOp>(
      /*valueToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*compress_dim=*/builder().getI32IntegerAttr(1),
      /*add=*/builder().getBoolAttr(false));

  ASSERT_THAT(
      VerifyOp(cs),
      StatusIs(_, HasSubstr("Expected mask shape to match value shape: (2, 8). "
                            "Got: (2, 4).")));
}

TEST_F(TpuOpsVerificationTest, VectorCompressStoreNonCompressedDimOutOfBounds) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({2, 16}, MemorySpace::kVmem);
  Value vector_to_store = ConstantI32Vector(/*shape=*/{4, 8}, /*values=*/{1});
  Value mask = ConstantI1Vector(/*shape=*/{4, 8},
                                /*values=*/SmallVector<bool>(32, true));
  auto cs = Create<VectorCompressStoreOp>(
      /*valueToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*compress_dim=*/builder().getI32IntegerAttr(1),
      /*add=*/builder().getBoolAttr(false));

  ASSERT_THAT(
      VerifyOp(cs),
      StatusIs(_, HasSubstr("Non-compressed dimension 0 of valueToStore goes "
                            "out of bounds of base")));
}

TEST_F(TpuOpsVerificationTest, VectorCompressStoreDynamicIndicesAllowed) {
  // Non-compressed dimension fits (2 <= 4), but constant index offset plus size
  // exceeds base dimension (3 + 2 = 5 > 4). All indices are treated as dynamic,
  // so verification passes.
  auto c0 = Create<arith::ConstantIndexOp>(0);
  auto c3 = Create<arith::ConstantIndexOp>(3);
  Value memref = AllocaI32({4, 16}, MemorySpace::kVmem);
  Value vector_to_store = ConstantI32Vector(/*shape=*/{2, 8}, /*values=*/{1});
  Value mask = ConstantI1Vector(/*shape=*/{2, 8},
                                /*values=*/SmallVector<bool>(16, true));
  auto cs = Create<VectorCompressStoreOp>(
      /*valueToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{c3, c0},
      /*mask=*/mask,
      /*compress_dim=*/builder().getI32IntegerAttr(1),
      /*add=*/builder().getBoolAttr(false));

  ASSERT_OK(VerifyOp(cs));
}

TEST_F(TpuOpsVerificationTest, VectorCompressStoreDynamicBaseDimAllowed) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({ShapedType::kDynamic, 16}, MemorySpace::kVmem);
  Value vector_to_store = ConstantI32Vector(/*shape=*/{8, 8}, /*values=*/{1});
  Value mask = ConstantI1Vector(/*shape=*/{8, 8},
                                /*values=*/SmallVector<bool>(64, true));
  auto cs = Create<VectorCompressStoreOp>(
      /*valueToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*compress_dim=*/builder().getI32IntegerAttr(1),
      /*add=*/builder().getBoolAttr(false));

  ASSERT_OK(VerifyOp(cs));
}

TEST_F(TpuOpsVerificationTest, VectorExpandLoadValid) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({4, 16}, MemorySpace::kVmem);
  Value mask = ConstantI1Vector(/*shape=*/{2, 8},
                                /*values=*/SmallVector<bool>(16, true));
  auto el = Create<VectorExpandLoadOp>(
      /*result=*/VectorType::get({2, 8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*expand_dim=*/builder().getI32IntegerAttr(1));

  ASSERT_OK(VerifyOp(el));
}

// Packed (sub-32-bit) types must pass verification.
TEST_F(TpuOpsVerificationTest, VectorExpandLoadValidPacked) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref =
      Create<memref::AllocaOp>(
          GetMemRefType({4, 16}, builder().getBF16Type(), MemorySpace::kVmem))
          .getMemref();
  Value mask = ConstantI1Vector(/*shape=*/{2, 8},
                                /*values=*/SmallVector<bool>(16, true));
  auto el = Create<VectorExpandLoadOp>(
      /*result=*/VectorType::get({2, 8}, builder().getBF16Type()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*expand_dim=*/builder().getI32IntegerAttr(1));

  ASSERT_OK(VerifyOp(el));
}

TEST_F(TpuOpsVerificationTest, VectorExpandLoadInvalidMemorySpace) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({4, 16}, MemorySpace::kHbm);
  Value mask = ConstantI1Vector(/*shape=*/{2, 8},
                                /*values=*/SmallVector<bool>(16, true));
  auto el = Create<VectorExpandLoadOp>(
      /*result=*/VectorType::get({2, 8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*expand_dim=*/builder().getI32IntegerAttr(1));

  ASSERT_THAT(VerifyOp(el),
              StatusIs(_, HasSubstr("Expected base memref to be in VMEM.")));
}

TEST_F(TpuOpsVerificationTest, VectorExpandLoadMismatchedRank) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({4, 16}, MemorySpace::kVmem);
  Value mask = ConstantI1Vector(/*shape=*/{8},
                                /*values=*/SmallVector<bool>(8, true));
  auto el = Create<VectorExpandLoadOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*expand_dim=*/builder().getI32IntegerAttr(1));

  ASSERT_THAT(VerifyOp(el),
              StatusIs(_, HasSubstr("Expected result to have the same rank as "
                                    "base (2). Got: 1.")));
}

TEST_F(TpuOpsVerificationTest, VectorExpandLoadMismatchedIndicesCount) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({4, 16}, MemorySpace::kVmem);
  Value mask = ConstantI1Vector(/*shape=*/{2, 8},
                                /*values=*/SmallVector<bool>(16, true));
  auto el = Create<VectorExpandLoadOp>(
      /*result=*/VectorType::get({2, 8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0},
      /*mask=*/mask,
      /*expand_dim=*/builder().getI32IntegerAttr(1));

  ASSERT_THAT(VerifyOp(el), StatusIs(_, HasSubstr("Expected 2 indices.")));
}

TEST_F(TpuOpsVerificationTest, VectorExpandLoadExpandDimOutOfRange) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({4, 16}, MemorySpace::kVmem);
  Value mask = ConstantI1Vector(/*shape=*/{2, 8},
                                /*values=*/SmallVector<bool>(16, true));
  auto el = Create<VectorExpandLoadOp>(
      /*result=*/VectorType::get({2, 8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*expand_dim=*/builder().getI32IntegerAttr(2));

  ASSERT_THAT(
      VerifyOp(el),
      StatusIs(_, HasSubstr("Expected expand_dim to be in [0, 2). Got: 2.")));
}

TEST_F(TpuOpsVerificationTest, VectorExpandLoadNonMinormostExpandDim) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({4, 16}, MemorySpace::kVmem);
  Value mask = ConstantI1Vector(/*shape=*/{2, 8},
                                /*values=*/SmallVector<bool>(16, true));
  auto el = Create<VectorExpandLoadOp>(
      /*result=*/VectorType::get({2, 8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*expand_dim=*/builder().getI32IntegerAttr(0));

  ASSERT_OK(VerifyOp(el));
}

TEST_F(TpuOpsVerificationTest, VectorExpandLoadMismatchedMaskShape) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({4, 16}, MemorySpace::kVmem);
  Value mask = ConstantI1Vector(/*shape=*/{2, 4},
                                /*values=*/SmallVector<bool>(8, true));
  auto el = Create<VectorExpandLoadOp>(
      /*result=*/VectorType::get({2, 8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*expand_dim=*/builder().getI32IntegerAttr(1));

  ASSERT_THAT(
      VerifyOp(el),
      StatusIs(_, HasSubstr("Expected mask shape to match result shape")));
}

TEST_F(TpuOpsVerificationTest, VectorExpandLoadNonExpandedDimOutOfBounds) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({2, 16}, MemorySpace::kVmem);
  Value mask = ConstantI1Vector(/*shape=*/{4, 8},
                                /*values=*/SmallVector<bool>(32, true));
  auto el = Create<VectorExpandLoadOp>(
      /*result=*/VectorType::get({4, 8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*expand_dim=*/builder().getI32IntegerAttr(1));

  ASSERT_THAT(VerifyOp(el),
              StatusIs(_, HasSubstr("Non-expanded dimension 0 of result goes "
                                    "out of bounds of base")));
}

TEST_F(TpuOpsVerificationTest, VectorExpandLoadDynamicIndicesAllowed) {
  // Non-expanded dimension fits (2 <= 4), but constant index offset plus size
  // exceeds base dimension (3 + 2 = 5 > 4). All indices are treated as dynamic,
  // so verification passes.
  auto c0 = Create<arith::ConstantIndexOp>(0);
  auto c3 = Create<arith::ConstantIndexOp>(3);
  Value memref = AllocaI32({4, 16}, MemorySpace::kVmem);
  Value mask = ConstantI1Vector(/*shape=*/{2, 8},
                                /*values=*/SmallVector<bool>(16, true));
  auto el = Create<VectorExpandLoadOp>(
      /*result=*/VectorType::get({2, 8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c3, c0},
      /*mask=*/mask,
      /*expand_dim=*/builder().getI32IntegerAttr(1));

  ASSERT_OK(VerifyOp(el));
}

TEST_F(TpuOpsVerificationTest, VectorExpandLoadDynamicBaseDimAllowed) {
  auto c0 = Create<arith::ConstantIndexOp>(0);
  Value memref = AllocaI32({ShapedType::kDynamic, 16}, MemorySpace::kVmem);
  Value mask = ConstantI1Vector(/*shape=*/{8, 8},
                                /*values=*/SmallVector<bool>(64, true));
  auto el = Create<VectorExpandLoadOp>(
      /*result=*/VectorType::get({8, 8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{c0, c0},
      /*mask=*/mask,
      /*expand_dim=*/builder().getI32IntegerAttr(1));

  ASSERT_OK(VerifyOp(el));
}

TEST_F(TpuOpsVerificationTest, UnpackSubelementsValidIndex) {
  Value source = ConstantI8Vector(/*shape=*/{4, 8}, /*values=*/{1});
  auto unpack = Create<UnpackSubelementsOp>(
      /*output=*/VectorType::get({16}, builder().getI16Type()), source,
      /*index=*/builder().getI32IntegerAttr(1),
      /*pack_format=*/
      PackFormatAttr::get(builder().getContext(), PackFormat::kInterleaved));
  ASSERT_OK(VerifyOp(unpack));
}

TEST_F(TpuOpsVerificationTest, UnpackSubelementsInvalidIndex) {
  Value source = ConstantI8Vector(/*shape=*/{4, 8}, /*values=*/{1});
  auto unpack = Create<UnpackSubelementsOp>(
      /*output=*/VectorType::get({16}, builder().getI16Type()), source,
      /*index=*/builder().getI32IntegerAttr(4),
      /*pack_format=*/
      PackFormatAttr::get(builder().getContext(), PackFormat::kInterleaved));
  ASSERT_THAT(
      VerifyOp(unpack),
      StatusIs(
          _, HasSubstr("Index must be between 0 and the packing factor (2)")));
}

TEST_F(TpuOpsVerificationTest, UnpackSubelementsContiguousPairing) {
  Float8E4M3FNType f8_ty = Float8E4M3FNType::get(builder().getContext());
  VectorType v64i4_ty = VectorType::get({64}, builder().getI4Type());
  VectorType v32f8_ty = VectorType::get({32}, f8_ty);
  VectorType v16i16_ty = VectorType::get({16}, builder().getI16Type());
  VectorType v16bf16_ty = VectorType::get({16}, builder().getBF16Type());
  VectorType v8i32_ty = VectorType::get({8}, i32());
  Value src_i4 = Create<arith::ConstantOp>(
      v64i4_ty,
      DenseElementsAttr::get(
          v64i4_ty, builder().getIntegerAttr(builder().getI4Type(), 0)));
  Value src_i8 = ConstantI8Vector({32}, {0});
  Value src_f8 = Create<arith::ConstantOp>(
      v32f8_ty,
      DenseElementsAttr::get(v32f8_ty, builder().getFloatAttr(f8_ty, 0.0)));

  auto verify_contiguous = [&](Value src, VectorType result_ty,
                               PackFormat format, bool integer_extended) {
    return VerifyOp(
        Create<UnpackSubelementsOp>(result_ty, src, 0, format, integer_extended,
                                    false, SubelementPairing::kContiguous));
  };

  EXPECT_THAT(
      verify_contiguous(src_i8, v16i16_ty, PackFormat::kInterleaved, true),
      absl_testing::IsOk());
  EXPECT_THAT(
      verify_contiguous(src_f8, v16bf16_ty, PackFormat::kInterleaved, true),
      absl_testing::IsOk());
  EXPECT_THAT(
      verify_contiguous(src_i8, v16i16_ty, PackFormat::kCompressed, true),
      StatusIs(_,
               HasSubstr("contiguous subelement_pairing is only supported")));
  EXPECT_THAT(
      verify_contiguous(src_i8, v8i32_ty, PackFormat::kInterleaved, true),
      StatusIs(_,
               HasSubstr("contiguous subelement_pairing is only supported")));
  EXPECT_THAT(
      verify_contiguous(src_i4, v16i16_ty, PackFormat::kInterleaved, true),
      StatusIs(_,
               HasSubstr("contiguous subelement_pairing is only supported")));
  EXPECT_THAT(
      verify_contiguous(src_i8, v16i16_ty, PackFormat::kInterleaved, false),
      StatusIs(_,
               HasSubstr("contiguous subelement_pairing is only supported")));
}

TEST_F(TpuOpsVerificationTest, VectorLoadIdxVerificationWorks) {
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value indices = ConstantI32Vector(/*shape=*/{8},
                                    /*values=*/{0, 1, 2, 3, 4, 5, 6, 7});
  auto vl = Create<VectorLoadIdxOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{indices},
      /*mask=*/nullptr);

  ASSERT_OK(VerifyOp(vl));
}

TEST_F(TpuOpsVerificationTest, VectorLoadIdxInvalidMemorySpace) {
  Value memref = AllocaI32({8}, MemorySpace::kHbm);
  Value indices = ConstantI32Vector(/*shape=*/{8},
                                    /*values=*/{0, 1, 2, 3, 4, 5, 6, 7});
  auto vl = Create<VectorLoadIdxOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{indices},
      /*mask=*/nullptr);

  ASSERT_THAT(VerifyOp(vl),
              StatusIs(_, HasSubstr("Expected base memref to be in VMEM.")));
}

TEST_F(TpuOpsVerificationTest, VectorLoadIdxInvalidElementType) {
  Value memref =
      Create<memref::AllocaOp>(
          GetMemRefType({8}, builder().getF32Type(), MemorySpace::kVmem))
          .getMemref();
  Value indices = ConstantI32Vector(/*shape=*/{8},
                                    /*values=*/{0});
  auto vl = Create<VectorLoadIdxOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{indices},
      /*mask=*/nullptr);

  ASSERT_THAT(
      VerifyOp(vl),
      StatusIs(_,
               HasSubstr("Expected base and result element type to match.")));
}

TEST_F(TpuOpsVerificationTest, VectorLoadIdxInvalidIndicesDimension) {
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value indices = ConstantI32Vector(/*shape=*/{4, 1},
                                    /*values=*/{0});
  auto vl = Create<VectorLoadIdxOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{indices, indices},
      /*mask=*/nullptr);

  ASSERT_THAT(
      VerifyOp(vl),
      StatusIs(_, HasSubstr("Expected one index vector for each dimension of "
                            "the base memref with dimension: 1. Got: 2.")));
}

TEST_F(TpuOpsVerificationTest, VectorLoadIdxValidMask) {
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value indices = ConstantI32Vector(/*shape=*/{8},
                                    /*values=*/{0});
  Value mask = ConstantI1Vector(/*shape=*/{8},
                                /*values=*/{true});
  auto vl = Create<VectorLoadIdxOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{indices},
      /*mask=*/mask);

  ASSERT_OK(VerifyOp(vl));
}

TEST_F(TpuOpsVerificationTest, VectorLoadIdxInvalidMaskShape) {
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value indices = ConstantI32Vector(/*shape=*/{8},
                                    /*values=*/{0});
  Value mask = ConstantI1Vector(/*shape=*/{4, 2},
                                /*values=*/{true});
  auto vl = Create<VectorLoadIdxOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*base=*/memref,
      /*indices=*/ValueRange{indices},
      /*mask=*/mask);

  ASSERT_THAT(
      VerifyOp(vl),
      StatusIs(
          _, HasSubstr(
                 "Expected mask shape to be broadcastable to result shape.")));
}

TEST_F(TpuOpsVerificationTest, VectorStoreIdxVerificationWorks) {
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value vector_to_store =
      ConstantI32Vector(/*shape=*/{8},
                        /*values=*/{1, 1, 1, 1, 1, 1, 1, 1});
  Value indices = ConstantI32Vector(/*shape=*/{8},
                                    /*values=*/{0, 1, 2, 3, 4, 5, 6, 7});
  auto vl = Create<VectorStoreIdxOp>(
      /*vectorToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{indices},
      /*mask=*/nullptr,
      /*add=*/builder().getBoolAttr(true));

  ASSERT_OK(VerifyOp(vl));
}

TEST_F(TpuOpsVerificationTest, VectorStoreIdxInvalidMemorySpace) {
  Value memref = AllocaI32({8}, MemorySpace::kHbm);
  Value vector_to_store =
      ConstantI32Vector(/*shape=*/{8},
                        /*values=*/{1, 1, 1, 1, 1, 1, 1, 1});
  Value indices = ConstantI32Vector(/*shape=*/{8},
                                    /*values=*/{0, 1, 2, 3, 4, 5, 6, 7});
  auto vl = Create<VectorStoreIdxOp>(
      /*vectorToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{indices},
      /*mask=*/nullptr,
      /*add=*/nullptr);

  ASSERT_THAT(VerifyOp(vl),
              StatusIs(_, HasSubstr("Expected base memref to be in VMEM.")));
}

TEST_F(TpuOpsVerificationTest, VectorStoreIdxInvalidElementType) {
  Value memref =
      Create<memref::AllocaOp>(
          GetMemRefType({8}, builder().getF32Type(), MemorySpace::kVmem))
          .getMemref();
  Value vector_to_store = ConstantI32Vector(/*shape=*/{8},
                                            /*values=*/{1});
  Value indices = ConstantI32Vector(/*shape=*/{8},
                                    /*values=*/{0});
  auto vl = Create<VectorStoreIdxOp>(
      /*vectorToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{indices},
      /*mask=*/nullptr,
      /*add=*/nullptr);

  ASSERT_THAT(
      VerifyOp(vl),
      StatusIs(_, HasSubstr(
                      "Expected base and valueToStore element type to match")));
}

TEST_F(TpuOpsVerificationTest, VectorStoreIdxInvalidIndicesDimension) {
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value vector_to_store = ConstantI32Vector(/*shape=*/{8},
                                            /*values=*/{1});
  Value indices = ConstantI32Vector(/*shape=*/{4, 1},
                                    /*values=*/{0});
  auto vl = Create<VectorStoreIdxOp>(
      /*vectorToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{indices, indices},
      /*mask=*/nullptr,
      /*add=*/nullptr);

  ASSERT_THAT(
      VerifyOp(vl),
      StatusIs(_, HasSubstr("Expected one index vector for each dimension of "
                            "the base memref with dimension: 1. Got: 2.")));
}

TEST_F(TpuOpsVerificationTest, VectorStoreIdxValidMask) {
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value vector_to_store = ConstantI32Vector(/*shape=*/{8},
                                            /*values=*/{1});
  Value indices = ConstantI32Vector(/*shape=*/{8},
                                    /*values=*/{0});
  Value mask = ConstantI1Vector(/*shape=*/{8},
                                /*values=*/{true});
  auto vl = Create<VectorStoreIdxOp>(
      /*vectorToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{indices},
      /*mask=*/mask,
      /*add=*/nullptr);

  ASSERT_OK(VerifyOp(vl));
}

TEST_F(TpuOpsVerificationTest, VectorStoreIdxInvalidMaskShape) {
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value vector_to_store = ConstantI32Vector(/*shape=*/{8},
                                            /*values=*/{1});
  Value indices = ConstantI32Vector(/*shape=*/{8},
                                    /*values=*/{0});
  Value mask = ConstantI1Vector(/*shape=*/{4, 2},
                                /*values=*/{true});
  auto vl = Create<VectorStoreIdxOp>(
      /*vectorToStore=*/vector_to_store,
      /*base=*/memref,
      /*indices=*/ValueRange{indices},
      /*mask=*/mask,
      /*add=*/nullptr);

  ASSERT_THAT(
      VerifyOp(vl),
      StatusIs(
          _,
          HasSubstr(
              "Expected mask shape to match result shape: (8). Got: (4, 2).")));
}

TEST_F(TpuOpsVerificationTest, VectorLoadStoreIdxAddVerificationWorks) {
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value value_to_add = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Value indices = ConstantI32Vector(/*shape=*/{8},
                                    /*values=*/{0, 1, 2, 3, 4, 5, 6, 7});
  auto op = Create<VectorLoadStoreIdxAddOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*valueToAdd=*/value_to_add,
      /*base=*/memref,
      /*indices=*/ValueRange{indices},
      /*mask=*/nullptr);

  ASSERT_OK(VerifyOp(op));
}

TEST_F(TpuOpsVerificationTest, VectorLoadStoreIdxAddValidMask) {
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value value_to_add = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Value indices = ConstantI32Vector(/*shape=*/{8}, /*values=*/{0});
  Value mask = ConstantI1Vector(/*shape=*/{8}, /*values=*/{true});
  auto op = Create<VectorLoadStoreIdxAddOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*valueToAdd=*/value_to_add,
      /*base=*/memref,
      /*indices=*/ValueRange{indices},
      /*mask=*/mask);

  ASSERT_OK(VerifyOp(op));
}

TEST_F(TpuOpsVerificationTest, VectorLoadStoreIdxAddF32VerificationWorks) {
  Value memref =
      Create<memref::AllocaOp>(
          GetMemRefType({8}, builder().getF32Type(), MemorySpace::kVmem))
          .getMemref();
  Value value_to_add = ConstantF32Vector(/*shape=*/{8}, /*values=*/{1.0f});
  Value indices = ConstantI32Vector(/*shape=*/{8}, /*values=*/{0});
  Value mask = ConstantI1Vector(/*shape=*/{8}, /*values=*/{true});
  auto op = Create<VectorLoadStoreIdxAddOp>(
      /*result=*/VectorType::get({8}, builder().getF32Type()),
      /*valueToAdd=*/value_to_add,
      /*base=*/memref,
      /*indices=*/ValueRange{indices},
      /*mask=*/mask);

  ASSERT_OK(VerifyOp(op));
}

TEST_F(TpuOpsVerificationTest, VectorLoadStoreIdxAddMismatchedResultType) {
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value value_to_add = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Value indices = ConstantI32Vector(/*shape=*/{8}, /*values=*/{0});
  auto op = Create<VectorLoadStoreIdxAddOp>(
      /*result=*/VectorType::get({16}, i32()),
      /*valueToAdd=*/value_to_add,
      /*base=*/memref,
      /*indices=*/ValueRange{indices},
      /*mask=*/nullptr);

  ASSERT_THAT(
      VerifyOp(op),
      StatusIs(
          _, HasSubstr(
                 "failed to verify that all of {valueToAdd, result} have same "
                 "type")));
}

TEST_F(TpuOpsVerificationTest, VectorLoadStoreIdxAddInvalidMemorySpace) {
  Value memref = AllocaI32({8}, MemorySpace::kHbm);
  Value value_to_add = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Value indices = ConstantI32Vector(/*shape=*/{8}, /*values=*/{0});
  auto op = Create<VectorLoadStoreIdxAddOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*valueToAdd=*/value_to_add,
      /*base=*/memref,
      /*indices=*/ValueRange{indices},
      /*mask=*/nullptr);

  ASSERT_THAT(VerifyOp(op),
              StatusIs(_, HasSubstr("Expected base memref to be in VMEM.")));
}

TEST_F(TpuOpsVerificationTest, VectorLoadStoreIdxAddInvalidElementType) {
  Value memref =
      Create<memref::AllocaOp>(
          GetMemRefType({8}, builder().getF32Type(), MemorySpace::kVmem))
          .getMemref();
  Value value_to_add = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Value indices = ConstantI32Vector(/*shape=*/{8}, /*values=*/{0});
  auto op = Create<VectorLoadStoreIdxAddOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*valueToAdd=*/value_to_add,
      /*base=*/memref,
      /*indices=*/ValueRange{indices},
      /*mask=*/nullptr);

  ASSERT_THAT(
      VerifyOp(op),
      StatusIs(_,
               HasSubstr("Expected base and result element type to match.")));
}

TEST_F(TpuOpsVerificationTest, VectorLoadStoreIdxAddInvalidIndicesDimension) {
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value value_to_add = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Value indices = ConstantI32Vector(/*shape=*/{8}, /*values=*/{0});
  auto op = Create<VectorLoadStoreIdxAddOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*valueToAdd=*/value_to_add,
      /*base=*/memref,
      /*indices=*/ValueRange{indices, indices},
      /*mask=*/nullptr);

  ASSERT_THAT(
      VerifyOp(op),
      StatusIs(_, HasSubstr("Expected one index vector for each dimension of "
                            "the base memref with dimension: 1. Got: 2.")));
}

TEST_F(TpuOpsVerificationTest, VectorLoadStoreIdxAddInvalidIndicesShape) {
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value value_to_add = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Value indices = ConstantI32Vector(/*shape=*/{4, 2}, /*values=*/{0});
  auto op = Create<VectorLoadStoreIdxAddOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*valueToAdd=*/value_to_add,
      /*base=*/memref,
      /*indices=*/ValueRange{indices},
      /*mask=*/nullptr);

  ASSERT_THAT(
      VerifyOp(op),
      StatusIs(_, HasSubstr("Expected 8 elements in indices. Got 4, 2 in "
                            "index #0.")));
}

TEST_F(TpuOpsVerificationTest, VectorLoadStoreIdxAddBroadcastMaskRejected) {
  Value memref = AllocaI32({8}, MemorySpace::kVmem);
  Value value_to_add = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Value indices = ConstantI32Vector(/*shape=*/{8}, /*values=*/{0});
  Value mask = ConstantI1Vector(/*shape=*/{1}, /*values=*/{true});
  auto op = Create<VectorLoadStoreIdxAddOp>(
      /*result=*/VectorType::get({8}, i32()),
      /*valueToAdd=*/value_to_add,
      /*base=*/memref,
      /*indices=*/ValueRange{indices},
      /*mask=*/mask);

  ASSERT_THAT(
      VerifyOp(op),
      StatusIs(
          _, HasSubstr(
                 "Expected mask shape to match result shape: (8). Got: (1).")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, ScanVerificationWorksI32) {
  Value src = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Type dst = VectorType::get(/*shape=*/{8}, /*type=*/builder().getI32Type());
  Value mask = ConstantI1Vector(/*shape=*/{8}, /*values=*/{true});

  ASSERT_OK(
      VerifyOp(Create<ScanOp>(dst, src, tpu::ReductionKind::kSum, mask, 0)));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, ScanVerificationWorksBF16) {
  Value src = ConstantBF16Vector(/*shape=*/{2, 8}, /*value=*/1);
  Type dst =
      VectorType::get(/*shape=*/{2, 8}, /*type=*/builder().getBF16Type());
  Value mask = ConstantI1Vector(/*shape=*/{8}, /*values=*/{true});

  ASSERT_OK(
      VerifyOp(Create<ScanOp>(dst, src, tpu::ReductionKind::kSum, mask, 1)));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, ScanVerificationWorksI1) {
  Value src = ConstantI1Vector(/*shape=*/{8}, /*values=*/{true});
  Type dst = VectorType::get(/*shape=*/{8}, /*type=*/builder().getI32Type());

  ASSERT_OK(VerifyOp(
      Create<ScanOp>(dst, src, tpu::ReductionKind::kSum, /*mask=*/nullptr, 0)));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       ScanVerificationInvalidOutputTypeWithI1Input) {
  Value src = ConstantI1Vector(/*shape=*/{8}, /*values=*/{true});
  Type dst = VectorType::get(/*shape=*/{8}, /*type=*/builder().getF32Type());
  Value mask = ConstantI1Vector(/*shape=*/{8}, /*values=*/{true});

  ASSERT_THAT(
      VerifyOp(Create<ScanOp>(dst, src, tpu::ReductionKind::kMinUI, mask, 0)),
      StatusIs(
          _,
          HasSubstr(
              "Output element type must be i32 vector for i1 vector inputs.")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       ScanVerificationMismatchElementType) {
  Value src = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Type dst = VectorType::get(/*shape=*/{8}, /*type=*/builder().getF32Type());
  Value mask = ConstantI1Vector(/*shape=*/{8}, /*values=*/{true});

  ASSERT_THAT(
      VerifyOp(Create<ScanOp>(dst, src, tpu::ReductionKind::kSum, mask, 0)),
      StatusIs(_, HasSubstr("Input and output element type mismatch.")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, ScanVerificationMismatchShape) {
  Value src = ConstantI32Vector(/*shape=*/{16}, /*values=*/{1});
  Type dst = VectorType::get(/*shape=*/{8}, /*type=*/builder().getI32Type());
  Value mask = ConstantI1Vector(/*shape=*/{16}, /*values=*/{true});

  ASSERT_THAT(
      VerifyOp(Create<ScanOp>(dst, src, tpu::ReductionKind::kSum, mask, 0)),
      StatusIs(_, HasSubstr("Input and output shape mismatch. Input "
                            "shape: (16). Output shape: (8).")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       ScanVerificationInvalidReductionKind) {
  Value src = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Type dst = VectorType::get(/*shape=*/{8}, /*type=*/builder().getI32Type());
  Value mask = ConstantI1Vector(/*shape=*/{8}, /*values=*/{true});

  ASSERT_THAT(
      VerifyOp(Create<ScanOp>(dst, src, tpu::ReductionKind::kArgMax, mask, 0)),
      StatusIs(_,
               HasSubstr("Only sum, max and min reductions are supported.")));
  ASSERT_THAT(
      VerifyOp(Create<ScanOp>(dst, src, tpu::ReductionKind::kMaxF, mask, 0)),
      StatusIs(
          _, HasSubstr("maxf and minf reductions require float element type")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       ScanVerificationInvalidReductionKindWithI1Input) {
  Value src = ConstantI1Vector(/*shape=*/{8}, /*values=*/{true});
  Type dst = VectorType::get(/*shape=*/{8}, /*type=*/builder().getI32Type());
  Value mask = ConstantI1Vector(/*shape=*/{8}, /*values=*/{true});

  ASSERT_THAT(
      VerifyOp(Create<ScanOp>(dst, src, tpu::ReductionKind::kMinUI, mask, 0)),
      StatusIs(
          _,
          HasSubstr("Only sum reduction is supported for i1 vector inputs.")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       ScanVerificationInvalidMaskWithI1Input) {
  Value src = ConstantI1Vector(/*shape=*/{8}, /*values=*/{true});
  Type dst = VectorType::get(/*shape=*/{8}, /*type=*/builder().getI32Type());
  Value mask = ConstantI1Vector(/*shape=*/{8}, /*values=*/{true});

  ASSERT_THAT(
      VerifyOp(Create<ScanOp>(dst, src, tpu::ReductionKind::kSum, mask, 0)),
      StatusIs(_, HasSubstr("Mask is not supported for i1 vector inputs.")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, ScanVerificationInvalidMaskRank) {
  Value src = ConstantI32Vector(/*shape=*/{1, 8}, /*values=*/{1});
  Type dst = VectorType::get(/*shape=*/{1, 8}, /*type=*/builder().getI32Type());
  Value mask = ConstantI1Vector(/*shape=*/{1, 8}, /*values=*/{true});

  ASSERT_THAT(
      VerifyOp(Create<ScanOp>(dst, src, tpu::ReductionKind::kMaxUI, mask, 0)),
      StatusIs(
          _,
          HasSubstr(
              "must be vector of 1-bit signless integer values of ranks 1")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, ScanVerificationInvalidMaskShape) {
  Value src = ConstantI32Vector(/*shape=*/{1, 8}, /*values=*/{1});
  Type dst = VectorType::get(/*shape=*/{1, 8}, /*type=*/builder().getI32Type());
  Value mask = ConstantI1Vector(/*shape=*/{16}, /*values=*/{true});

  ASSERT_THAT(
      VerifyOp(Create<ScanOp>(dst, src, tpu::ReductionKind::kMaxUI, mask, 1)),
      StatusIs(_, HasSubstr("Mask and input mismatch. Expected mask of "
                            "length: 8, but got 16.")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, ScanVerificationInvalidDimension) {
  Value src = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Type dst = VectorType::get(/*shape=*/{8}, /*type=*/builder().getI32Type());
  Value mask = ConstantI1Vector(/*shape=*/{8}, /*values=*/{true});

  ASSERT_THAT(
      VerifyOp(Create<ScanOp>(dst, src, tpu::ReductionKind::kMaxUI, mask, -1)),
      StatusIs(_, HasSubstr("Dimension must be in [0, rank).")));
  ASSERT_THAT(
      VerifyOp(Create<ScanOp>(dst, src, tpu::ReductionKind::kMaxUI, mask, 1)),
      StatusIs(_, HasSubstr("Dimension must be in [0, rank).")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, DmaElementTypeMismatch) {
  auto src = AllocaI32({1024, 256, 128}, MemorySpace::kHbm);
  auto dst = Create<memref::AllocaOp>(GetMemRefType({1024, 256, 128},
                                                    builder().getI64Type(),
                                                    MemorySpace::kHbm))
                 .getMemref();
  auto sem = AllocaSemaphore();

  ASSERT_THAT(
      VerifyOp(Create<EnqueueDMAOp>(src, sem, dst, sem, nullptr, nullptr)),
      StatusIs(_, HasSubstr("DMA source and target element type mismatch")));

  ASSERT_THAT(
      VerifyOp(Create<WaitDMAOp>(src, nullptr, dst, sem, nullptr, nullptr,
                                 nullptr, 0, false, /*wait_target=*/true)),
      StatusIs(_, HasSubstr("DMA source and target element type mismatch")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, DmaShapeMismatch) {
  auto src = AllocaI32({ShapedType::kDynamic, 256, 128}, MemorySpace::kHbm);
  auto dst = AllocaI32({ShapedType::kDynamic, ShapedType::kDynamic, 128},
                       MemorySpace::kHbm);
  auto sem = AllocaSemaphore();

  ASSERT_THAT(
      VerifyOp(Create<EnqueueDMAOp>(src, sem, dst, sem, nullptr, nullptr)),
      StatusIs(_, HasSubstr("DMA source and target shape mismatch.")));

  ASSERT_THAT(
      VerifyOp(Create<WaitDMAOp>(src, nullptr, dst, sem, nullptr, nullptr,
                                 nullptr, 0, false, /*wait_target=*/true)),
      StatusIs(_, HasSubstr("DMA source and target shape mismatch.")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, DmaStrictOrderingSupported) {
  auto dma = Create<EnqueueDMAOp>(
      /*source=*/AllocaI32({1024, 256, 128}, MemorySpace::kHbm),
      /*source_semaphore=*/nullptr,
      /*target=*/AllocaI32({1024, 256, 128}, MemorySpace::kVmem),
      /*target_semaphore=*/AllocaSemaphore(),
      /*device_id=*/nullptr,
      /*core_id=*/nullptr,
      /*priority=*/0,
      /*strict_ordering=*/true);

  ASSERT_OK(VerifyOp(dma));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, DmaVectorSubcoreValidStreams) {
  auto vmem = AllocaI32({1024, 256, 128}, MemorySpace::kVmem);
  auto hbm = AllocaI32({1024, 256, 128}, MemorySpace::kHbm);
  auto sem = AllocaSemaphore();

  // Push stream (VMEM -> HBM): supports target sem, source sem, or no sem.
  ASSERT_OK(VerifyOp(
      Create<EnqueueDMAOp>(vmem, nullptr, hbm, sem, nullptr, nullptr)));
  ASSERT_OK(VerifyOp(
      Create<EnqueueDMAOp>(vmem, sem, hbm, nullptr, nullptr, nullptr)));
  ASSERT_OK(VerifyOp(
      Create<EnqueueDMAOp>(vmem, nullptr, hbm, nullptr, nullptr, nullptr)));
  ASSERT_OK(VerifyOp(Create<WaitDMAOp>(vmem, nullptr, hbm, sem, nullptr,
                                       nullptr, nullptr, 0, false,
                                       /*wait_target=*/true)));
  ASSERT_OK(VerifyOp(Create<WaitDMAOp>(vmem, sem, hbm, nullptr, nullptr,
                                       nullptr, nullptr, 0, false,
                                       /*wait_target=*/false)));

  // Pull stream (HBM -> VMEM): supports no sem.
  ASSERT_OK(VerifyOp(
      Create<EnqueueDMAOp>(hbm, nullptr, vmem, nullptr, nullptr, nullptr)));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       DmaPullStreamSourceSemaphoreNotSupported) {
  auto vmem = AllocaI32({1024, 256, 128}, MemorySpace::kVmem);
  auto hbm = AllocaI32({1024, 256, 128}, MemorySpace::kHbm);
  auto smem = AllocaI32({1024, 256, 128}, MemorySpace::kSmem);
  auto sem = AllocaSemaphore();

  const char* err_msg =
      "Source semaphores are unsupported for transfers from a "
      "non-local memory to local memory on SparseCore";

  // HBM -> VMEM pull stream with source semaphore.
  ASSERT_THAT(
      VerifyOp(Create<EnqueueDMAOp>(hbm, sem, vmem, nullptr, nullptr, nullptr)),
      StatusIs(_, HasSubstr(err_msg)));

  // SMEM -> VMEM pull stream with source semaphore.
  ASSERT_THAT(VerifyOp(Create<EnqueueDMAOp>(smem, sem, vmem, nullptr, nullptr,
                                            nullptr)),
              StatusIs(_, HasSubstr(err_msg)));

  // Awaiting source on pull stream without semaphore.
  ASSERT_THAT(
      VerifyOp(Create<WaitDMAOp>(hbm, nullptr, vmem, nullptr, nullptr, nullptr,
                                 nullptr, 0, false, /*wait_target=*/false)),
      StatusIs(_, HasSubstr("Awaiting source read completion is unsupported")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, DmaMissingMemorySpaceOnSparseCore) {
  auto vmem = AllocaI32({1024, 256, 128}, MemorySpace::kVmem);
  auto unannotated = AllocaI32({1024, 256, 128}, std::nullopt);
  auto sem = AllocaSemaphore();

  const char* src_err_msg =
      "Source memory space must be provided for SparseCore DMA";
  const char* tgt_err_msg =
      "Target memory space must be provided for SparseCore DMA";

  ASSERT_THAT(VerifyOp(Create<EnqueueDMAOp>(unannotated, nullptr, vmem, sem,
                                            nullptr, nullptr)),
              StatusIs(_, HasSubstr(src_err_msg)));

  ASSERT_THAT(VerifyOp(Create<EnqueueDMAOp>(vmem, sem, unannotated, nullptr,
                                            nullptr, nullptr)),
              StatusIs(_, HasSubstr(tgt_err_msg)));

  ASSERT_THAT(VerifyOp(Create<WaitDMAOp>(unannotated, nullptr, vmem, sem,
                                         nullptr, nullptr, nullptr, 0, false,
                                         /*wait_target=*/true)),
              StatusIs(_, HasSubstr(src_err_msg)));
}

TEST_F(TpuOpsVerificationTest, DmaStrictOrderingNotSupportedOnTc) {
  auto func_op =
      Create<func::FuncOp>("tc_kernel", builder().getFunctionType({}, {}));
  func_op->setAttr(TPUDialect::GetCoreTypeKey(),
                   CoreTypeAttr::get(builder().getContext(), CoreType::kTc));
  builder().setInsertionPointToStart(func_op.addEntryBlock());

  auto dma = Create<EnqueueDMAOp>(
      /*source=*/AllocaI32({1024, 256, 128}, MemorySpace::kHbm),
      /*source_semaphore=*/nullptr,
      /*target=*/AllocaI32({1024, 256, 128}, MemorySpace::kVmem),
      /*target_semaphore=*/AllocaSemaphore(),
      /*device_id=*/nullptr,
      /*core_id=*/nullptr,
      /*priority=*/0,
      /*strict_ordering=*/true);

  ASSERT_THAT(VerifyOp(dma),
              StatusIs(_, HasSubstr("Strict ordering is only supported on the "
                                    "SC scalar and vector subcores")));

  auto wait = Create<WaitDMAOp>(
      /*source=*/AllocaI32({1024, 256, 128}, MemorySpace::kHbm),
      /*source_semaphore=*/nullptr,
      /*target=*/AllocaI32({1024, 256, 128}, MemorySpace::kVmem),
      /*target_semaphore=*/AllocaSemaphore(),
      /*device_id=*/nullptr,
      /*core_id=*/nullptr,
      /*subcore_id=*/nullptr,
      /*priority=*/0,
      /*strict_ordering=*/true,
      /*wait_target=*/true);

  ASSERT_THAT(VerifyOp(wait),
              StatusIs(_, HasSubstr("Strict ordering is only supported on the "
                                    "SC scalar and vector subcores")));
}

TEST_F(TpuOpsVerificationTest, DmaTargetSemaphoreRequiredOnTc) {
  auto func_op =
      Create<func::FuncOp>("tc_kernel", builder().getFunctionType({}, {}));
  func_op->setAttr(TPUDialect::GetCoreTypeKey(),
                   CoreTypeAttr::get(builder().getContext(), CoreType::kTc));
  builder().setInsertionPointToStart(func_op.addEntryBlock());

  auto src = AllocaI32({1024, 256, 128}, MemorySpace::kHbm);
  auto dst = AllocaI32({1024, 256, 128}, MemorySpace::kVmem);

  auto dma = Create<EnqueueDMAOp>(src, /*source_semaphore=*/nullptr, dst,
                                  /*target_semaphore=*/nullptr,
                                  /*device_id=*/nullptr, /*core_id=*/nullptr);
  ASSERT_THAT(VerifyOp(dma),
              StatusIs(_, HasSubstr("DMA target semaphore must be specified")));

  auto wait = Create<WaitDMAOp>(
      src, /*source_semaphore=*/nullptr, dst, /*target_semaphore=*/nullptr,
      /*device_id=*/nullptr, /*core_id=*/nullptr, /*subcore_id=*/nullptr,
      /*priority=*/0, /*strict_ordering=*/false, /*wait_target=*/true);
  ASSERT_THAT(VerifyOp(wait),
              StatusIs(_, HasSubstr("DMA target semaphore must be specified")));
}

TEST_F(TpuOpsVerificationTest, DmaLocalSourceSemaphoreRejectedOnTc) {
  auto func_op =
      Create<func::FuncOp>("tc_kernel", builder().getFunctionType({}, {}));
  func_op->setAttr(TPUDialect::GetCoreTypeKey(),
                   CoreTypeAttr::get(builder().getContext(), CoreType::kTc));
  builder().setInsertionPointToStart(func_op.addEntryBlock());

  auto src = AllocaI32({1024, 256, 128}, MemorySpace::kHbm);
  auto dst = AllocaI32({1024, 256, 128}, MemorySpace::kVmem);
  auto sem = AllocaSemaphore();

  auto dma = Create<EnqueueDMAOp>(src, /*source_semaphore=*/sem, dst,
                                  /*target_semaphore=*/sem,
                                  /*device_id=*/nullptr, /*core_id=*/nullptr);
  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(_, HasSubstr("DMA destination device_id or core_id must be "
                            "specified when source semaphore is specified")));

  auto wait = Create<WaitDMAOp>(
      src, /*source_semaphore=*/sem, dst, /*target_semaphore=*/sem,
      /*device_id=*/nullptr, /*core_id=*/nullptr, /*subcore_id=*/nullptr,
      /*priority=*/0, /*strict_ordering=*/false, /*wait_target=*/true);
  ASSERT_THAT(
      VerifyOp(wait),
      StatusIs(_, HasSubstr("DMA destination device_id or core_id must be "
                            "specified when source semaphore is specified")));
}

TEST_F(TpuOpsVerificationTest, DmaRemoteTargetWaitAllowsNullSourceSemaphore) {
  auto src = AllocaI32({1024, 256, 128}, MemorySpace::kHbm);
  auto dst = AllocaI32({1024, 256, 128}, MemorySpace::kVmem);
  auto sem = AllocaSemaphore();
  auto device_id = Create<arith::ConstantIntOp>(0, 32).getResult();
  auto core_id = Create<arith::ConstantIntOp>(0, 32).getResult();

  auto wait = Create<WaitDMAOp>(
      src, /*source_semaphore=*/nullptr, dst, /*target_semaphore=*/sem,
      /*device_id=*/device_id, /*core_id=*/core_id, /*subcore_id=*/nullptr,
      /*priority=*/0, /*strict_ordering=*/false, /*wait_target=*/true);
  ASSERT_OK(VerifyOp(wait));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaHbmChunkGatherVerificationWorks) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 256, 128}, MemorySpace::kHbm),
      /*target=*/AllocaI32({64, 256, 128}, MemorySpace::kVmem),
      /*offsets=*/AllocaI32({64}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_OK(VerifyOp(dma));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaVmemSharedChunkGatherVerificationWorks) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 256, 128}, MemorySpace::kVmemShared),
      /*target=*/AllocaI32({64, 256, 128}, MemorySpace::kVmem),
      /*offsets=*/AllocaI32({64}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_OK(VerifyOp(dma));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaSublaneGatherVerificationWorks) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 128}, MemorySpace::kHbm),
      /*target=*/AllocaI32({64, 128}, MemorySpace::kVmem),
      /*offsets=*/AllocaI32({64}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_OK(VerifyOp(dma));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaElementGatherVerificationWorks) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024}, MemorySpace::kHbm),
      /*target=*/AllocaI32({128}, MemorySpace::kVmem),
      /*offsets=*/AllocaI32({128}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_OK(VerifyOp(dma));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaFilteredGatherVerificationWorks) {
  Value offset_filter =
      Create<arith::ConstantOp>(builder().getIntegerAttr(i32(), -1))
          .getResult();
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 128}, MemorySpace::kHbm),
      /*target=*/AllocaI32({64, 128}, MemorySpace::kVmem),
      /*offsets=*/AllocaI32({64}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/offset_filter,
      /*add=*/false);

  ASSERT_OK(VerifyOp(dma));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaVectorGatherVerificationWorks) {
  Value vector_of_offsets =
      ConstantI32Vector(/*shape=*/{8},
                        /*values=*/{0, 1, 2, 3, 4, 5, 6, 7});
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 32, 128}, MemorySpace::kHbm),
      /*target=*/AllocaI32({8, 32, 128}, MemorySpace::kVmem),
      /*offsets=*/vector_of_offsets,
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_OK(VerifyOp(dma));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaHbmScatterVerificationWorks) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({64, 128}, MemorySpace::kVmem),
      /*target=*/AllocaI32({1024, 128}, MemorySpace::kHbm),
      /*offsets=*/AllocaI32({64}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_OK(VerifyOp(dma));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaVmemSharedScatterVerificationWorks) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({64, 128}, MemorySpace::kVmem),
      /*target=*/AllocaI32({1024, 128}, MemorySpace::kVmemShared),
      /*offsets=*/AllocaI32({64}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_OK(VerifyOp(dma));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDma2dOffsetsScatterVerificationWorks) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1, 128}, MemorySpace::kVmem),
      /*target=*/AllocaI32({1, 1024}, MemorySpace::kHbm),
      /*offsets=*/AllocaI32({1, 128}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_OK(VerifyOp(dma));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaVectorScatterVerificationWorks) {
  Value vector_of_offsets = ConstantI32Vector(
      /*shape=*/{16},
      /*values=*/{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({16, 32, 128}, MemorySpace::kVmem),
      /*target=*/AllocaI32({1024, 32, 128}, MemorySpace::kHbm),
      /*offsets=*/vector_of_offsets,
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_OK(VerifyOp(dma));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaPrefixVectorGatherVerificationWorks) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 128}, MemorySpace::kHbm),
      /*target=*/AllocaI32({5, 128}, MemorySpace::kVmem),
      /*offsets=*/
      ConstantI32Vector(/*shape=*/{8}, /*values=*/{0, 1, 2, 3, 4, 5, 6, 7}),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_OK(VerifyOp(dma));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaPrefixVectorScatterVerificationWorks) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({3, 128}, MemorySpace::kVmem),
      /*target=*/AllocaI32({1024, 128}, MemorySpace::kHbm),
      /*offsets=*/
      ConstantI32Vector(/*shape=*/{8}, /*values=*/{0, 1, 2, 3, 4, 5, 6, 7}),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_OK(VerifyOp(dma));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaVectorGatherTargetRowsExceedOffsetsFailsVerification) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 128}, MemorySpace::kHbm),
      /*target=*/AllocaI32({9, 128}, MemorySpace::kVmem),
      /*offsets=*/
      ConstantI32Vector(/*shape=*/{8}, /*values=*/{0, 1, 2, 3, 4, 5, 6, 7}),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(_,
               HasSubstr("Leading dimension of the target (gather result) "
                         "must be static and in [1, 8], got 'memref<9x128")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaVectorScatterSourceRowsExceedOffsetsFailsVerification) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({9, 128}, MemorySpace::kVmem),
      /*target=*/AllocaI32({1024, 128}, MemorySpace::kHbm),
      /*offsets=*/
      ConstantI32Vector(/*shape=*/{8}, /*values=*/{0, 1, 2, 3, 4, 5, 6, 7}),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(_,
               HasSubstr("Leading dimension of the source (scatter updates) "
                         "must be static and in [1, 8], got 'memref<9x128")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaVectorGatherZeroRowsFailsVerification) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 128}, MemorySpace::kHbm),
      /*target=*/AllocaI32({0, 128}, MemorySpace::kVmem),
      /*offsets=*/
      ConstantI32Vector(/*shape=*/{8}, /*values=*/{0, 1, 2, 3, 4, 5, 6, 7}),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(_,
               HasSubstr("Leading dimension of the target (gather result) "
                         "must be static and in [1, 8], got 'memref<0x128")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaVectorGatherDynamicTargetLeadingDimFailsVerification) {
  Value dyn_dim = Create<arith::ConstantIndexOp>(8).getResult();
  Value dynamic_target =
      Create<memref::AllocaOp>(
          GetMemRefType({ShapedType::kDynamic, 128}, i32(), MemorySpace::kVmem),
          ValueRange{dyn_dim})
          .getMemref();
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 128}, MemorySpace::kHbm),
      /*target=*/dynamic_target,
      /*offsets=*/
      ConstantI32Vector(/*shape=*/{8}, /*values=*/{0, 1, 2, 3, 4, 5, 6, 7}),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(_,
               HasSubstr("Leading dimension of the target (gather result) "
                         "must be static and in [1, 8], got 'memref<?x128")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaVectorScatterDynamicSourceLeadingDimFailsVerification) {
  Value dyn_dim = Create<arith::ConstantIndexOp>(8).getResult();
  Value dynamic_source =
      Create<memref::AllocaOp>(
          GetMemRefType({ShapedType::kDynamic, 128}, i32(), MemorySpace::kVmem),
          ValueRange{dyn_dim})
          .getMemref();
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/dynamic_source,
      /*target=*/AllocaI32({1024, 128}, MemorySpace::kHbm),
      /*offsets=*/
      ConstantI32Vector(/*shape=*/{8}, /*values=*/{0, 1, 2, 3, 4, 5, 6, 7}),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(_,
               HasSubstr("Leading dimension of the source (scatter updates) "
                         "must be static and in [1, 8], got 'memref<?x128")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaVectorGatherZeroRankTargetFailsVerification) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024}, MemorySpace::kHbm),
      /*target=*/AllocaI32({}, MemorySpace::kVmem),
      /*offsets=*/
      ConstantI32Vector(/*shape=*/{8}, /*values=*/{0, 1, 2, 3, 4, 5, 6, 7}),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(_, HasSubstr("Leading dimension of the target (gather result) "
                            "must be static and in [1, 8], got 'memref<i32")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaVectorScatterZeroRankSourceFailsVerification) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({}, MemorySpace::kVmem),
      /*target=*/AllocaI32({1024}, MemorySpace::kHbm),
      /*offsets=*/
      ConstantI32Vector(/*shape=*/{8}, /*values=*/{0, 1, 2, 3, 4, 5, 6, 7}),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(_, HasSubstr("Leading dimension of the source (scatter updates) "
                            "must be static and in [1, 8], got 'memref<i32")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaMemrefGatherZeroRankTargetFailsVerification) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024}, MemorySpace::kHbm),
      /*target=*/AllocaI32({}, MemorySpace::kVmem),
      /*offsets=*/AllocaI32({8}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(_, HasSubstr("Target (gather result) rank must be >= offsets "
                            "rank, got target rank: 0, offsets rank: 1")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaMemrefScatterZeroRankSourceFailsVerification) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({}, MemorySpace::kVmem),
      /*target=*/AllocaI32({1024}, MemorySpace::kHbm),
      /*offsets=*/AllocaI32({8}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(_, HasSubstr("Source (scatter updates) rank must be >= offsets "
                            "rank, got source rank: 0, offsets rank: 1")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaScatterAddVerificationWorks) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({64, 128}, MemorySpace::kVmem),
      /*target=*/AllocaI32({1024, 128}, MemorySpace::kVmemShared),
      /*offsets=*/AllocaI32({64}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/true);

  ASSERT_OK(VerifyOp(dma));
}

TEST_F(TpuOpsVerificationTest, IndirectDmaOnUnsupportedCore) {
  std::vector<CoreType> unsupported_cores = {CoreType::kScScalarSubcore,
                                             CoreType::kTc};
  for (CoreType unsupported_core : unsupported_cores) {
    auto func_op = Create<func::FuncOp>("scalar_kernel",
                                        builder().getFunctionType({}, {}));
    func_op->setAttr(
        TPUDialect::GetCoreTypeKey(),
        CoreTypeAttr::get(builder().getContext(), unsupported_core));
    builder().setInsertionPointToStart(func_op.addEntryBlock());
    auto dma = Create<EnqueueIndirectDMAOp>(
        /*source=*/AllocaI32({1024, 256, 128}, MemorySpace::kHbm),
        /*target=*/AllocaI32({64, 32, 128}, MemorySpace::kVmem),
        /*offsets=*/AllocaI32({64, 32}, MemorySpace::kVmem),
        /*semaphore=*/AllocaDMASemaphore(),
        /*offset_filter=*/nullptr,
        /*add=*/false);

    ASSERT_THAT(
        VerifyOp(dma),
        StatusIs(_, HasSubstr("Enqueue indirect DMA is supported only on "
                              "the SC vector subcore")));
  }
}

TEST_F(TpuOpsVerificationTest, IndirectDmaOnUnsupportedTc) {
  auto func_op =
      Create<func::FuncOp>("tc_kernel", builder().getFunctionType({}, {}));
  func_op->setAttr(TPUDialect::GetCoreTypeKey(),
                   CoreTypeAttr::get(builder().getContext(), CoreType::kTc));
  builder().setInsertionPointToStart(func_op.addEntryBlock());
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 256, 128}, MemorySpace::kHbm),
      /*target=*/AllocaI32({64, 32, 128}, MemorySpace::kVmem),
      /*offsets=*/AllocaI32({64, 32}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(VerifyOp(dma),
              StatusIs(_, HasSubstr("Enqueue indirect DMA is supported only on "
                                    "the SC vector subcore")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaGatherSourceAndTargetTypeMismatch) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 256, 128}, MemorySpace::kHbm),
      /*target=*/
      Create<memref::AllocaOp>(GetMemRefType({64, 32, 128},
                                             builder().getI64Type(),
                                             MemorySpace::kVmem))
          .getMemref(),
      /*offsets=*/AllocaI32({64, 32}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(_, HasSubstr("Source and target element type mismatch")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, IndirectDmaWithoutLocalMem) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 256, 128}, MemorySpace::kHbm),
      /*target=*/AllocaI32({64, 32, 128}, MemorySpace::kHbm),
      /*offsets=*/AllocaI32({64, 32}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(_, HasSubstr("The transfer must be between HBM and VMEM, "
                            "VMEM_SHARED and VMEM, or TC VMEM and VMEM")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, IndirectDmaOffsetsNotInVmem) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 256, 128}, MemorySpace::kHbm),
      /*target=*/AllocaI32({64, 32, 128}, MemorySpace::kVmem),
      /*offsets=*/AllocaI32({64, 32}, MemorySpace::kHbm),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(VerifyOp(dma),
              StatusIs(_, HasSubstr("Offsets memref must be in VMEM")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, IndirectDma1DSemaphore) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 256, 128}, MemorySpace::kHbm),
      /*target=*/AllocaI32({64, 32, 128}, MemorySpace::kVmem),
      /*offsets=*/AllocaI32({64, 32}, MemorySpace::kVmem),
      /*semaphore=*/
      Create<tpu::AllocaSemaphoreOp>(
          GetMemRefType({1}, DMASemaphoreType::get(builder().getContext()),
                        MemorySpace::kSemaphoreMem))
          .getResult(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(VerifyOp(dma),
              StatusIs(_, HasSubstr("Semaphore must be rank 0")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaGatherZeroRankOffsetsInvalid) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 128}, MemorySpace::kHbm),
      /*target=*/AllocaI32({16, 128}, MemorySpace::kVmem),
      /*offsets=*/AllocaI32({}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(_, HasSubstr("Offsets shape must be 1D or (1, N), got ()")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaGatherHighRankOffsetsInvalid) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 128}, MemorySpace::kHbm),
      /*target=*/AllocaI32({1, 64, 32, 128}, MemorySpace::kVmem),
      /*offsets=*/AllocaI32({1, 64, 32}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(
          _, HasSubstr("Offsets shape must be 1D or (1, N), got (1, 64, 32)")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaGatherOffsetsShapeInvalid) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 128}, MemorySpace::kHbm),
      /*target=*/AllocaI32({64, 32, 128}, MemorySpace::kVmem),
      /*offsets=*/AllocaI32({64, 32}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(_,
               HasSubstr("Offsets shape must be 1D or (1, N), got (64, 32)")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaGatherOffsetsAndSourceSampleRankMismatch) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({64, 128}, MemorySpace::kHbm),
      /*target=*/AllocaI32({1, 32, 128}, MemorySpace::kVmem),
      /*offsets=*/AllocaI32({1, 32}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(_, HasSubstr("Source (gather operand) sample rank must match "
                            "offsets rank, got 1 vs 2")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaGatherTargetShapeInvalid) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 128}, MemorySpace::kHbm),
      /*target=*/AllocaI32({512, 128}, MemorySpace::kVmem),
      /*offsets=*/AllocaI32({64}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(
          _, HasSubstr("Offsets shape (64) must match the majormost dimensions "
                       "of the target (gather result) shape (512, 128)")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaVectorGatherTargetShapeInvalid) {
  Value vector_of_offsets =
      ConstantI32Vector(/*shape=*/{8},
                        /*values=*/{0, 1, 2, 3, 4, 5, 6, 7});
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 32, 128}, MemorySpace::kHbm),
      /*target=*/AllocaI32({512, 32, 128}, MemorySpace::kVmem),
      /*offsets=*/vector_of_offsets,
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(_, HasSubstr("Leading dimension of the target (gather result) "
                            "must be static and in [1, 8], got 'memref<512")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaGatherOperandShapeInvalid) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({1024, 512}, MemorySpace::kHbm),
      /*target=*/AllocaI32({64, 128}, MemorySpace::kVmem),
      /*offsets=*/AllocaI32({64}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(_,
               HasSubstr(
                   "1 minormost dimension of the source (gather operand) shape "
                   "(1024, 512) must match the minormost dimension of "
                   "the target (gather result) shape (64, 128)")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaScatterUpdatesShapeInvalid) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({512, 128}, MemorySpace::kVmem),
      /*target=*/AllocaI32({1024, 128}, MemorySpace::kHbm),
      /*offsets=*/AllocaI32({64}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(
          _, HasSubstr("Offsets shape (64) must match the majormost dimensions "
                       "of the source (scatter updates) shape (512, 128)")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaScatterOperandShapeInvalid) {
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({64, 128}, MemorySpace::kVmem),
      /*target=*/AllocaI32({1024, 512}, MemorySpace::kHbm),
      /*offsets=*/AllocaI32({64}, MemorySpace::kVmem),
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(
          _, HasSubstr(
                 "1 minormost dimension of the source (scatter updates) shape "
                 "(64, 128) must match the minormost dimension of the "
                 "target (scatter operand) shape (1024, 512)")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaVectorScatterOperandShapeInvalid) {
  Value vector_of_offsets =
      ConstantI32Vector(/*shape=*/{8},
                        /*values=*/{0, 1, 2, 3, 4, 5, 6, 7});
  auto dma = Create<EnqueueIndirectDMAOp>(
      /*source=*/AllocaI32({8, 32, 128}, MemorySpace::kVmem),
      /*target=*/AllocaI32({1024, 96, 512}, MemorySpace::kHbm),
      /*offsets=*/vector_of_offsets,
      /*semaphore=*/AllocaDMASemaphore(),
      /*offset_filter=*/nullptr,
      /*add=*/false);

  ASSERT_THAT(
      VerifyOp(dma),
      StatusIs(
          _, HasSubstr(
                 "2 minormost dimensions of the source (scatter updates) shape "
                 "(8, 32, 128) must match the minormost dimensions of the "
                 "target (scatter operand) shape (1024, 96, 512)")));
}

TEST_F(TpuOpsVerificationTest, IndirectDmaWaitOnUnsupportedCoreInvalid) {
  static constexpr std::array<CoreType, 2> unsupported_cores = {
      CoreType::kScScalarSubcore, CoreType::kTc};
  for (CoreType unsupported_core : unsupported_cores) {
    SCOPED_TRACE(testing::Message()
                 << "Testing unsupported core type: "
                 << stringifyCoreType(unsupported_core).str());
    auto func_op = Create<func::FuncOp>("scalar_kernel",
                                        builder().getFunctionType({}, {}));
    func_op->setAttr(
        TPUDialect::GetCoreTypeKey(),
        CoreTypeAttr::get(builder().getContext(), unsupported_core));
    builder().setInsertionPointToStart(func_op.addEntryBlock());
    auto wait = Create<WaitIndirectDMAOp>(
        /*semaphore=*/AllocaDMASemaphore(),
        /*src=*/AllocaI32({1024, 256, 128}, MemorySpace::kHbm),
        /*dst=*/AllocaI32({64, 256, 128}, MemorySpace::kVmem));

    ASSERT_THAT(VerifyOp(wait),
                StatusIs(_, HasSubstr("Wait indirect DMA is supported only on "
                                      "the SC vector subcore")));
  }
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaWaitGatherVerificationWorks) {
  auto wait = Create<WaitIndirectDMAOp>(
      /*semaphore=*/AllocaDMASemaphore(),
      /*src=*/AllocaI32({1024, 256, 128}, MemorySpace::kHbm),
      /*dst=*/AllocaI32({64, 256, 128}, MemorySpace::kVmem));

  ASSERT_OK(VerifyOp(wait));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, SortVerificationWorks) {
  Value keys = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Value values = ConstantI32Vector(/*shape=*/{8}, /*values=*/{2});
  Type mask_ty = VectorType::get({8}, builder().getI1Type());
  Type keys_ty = keys.getType();
  Type values_ty = values.getType();
  auto sort =
      Create<SortOp>(/*result_types=*/TypeRange{mask_ty, keys_ty, values_ty},
                     /*keys=*/keys, /*values=*/values,
                     /*mask=*/nullptr,
                     /*descending=*/builder().getBoolAttr(false));
  ASSERT_OK(VerifyOp(sort));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, SortF32KeysVerificationWorks) {
  Value keys = ConstantF32Vector(/*shape=*/{8}, /*values=*/{1.0f});
  Value values = ConstantI32Vector(/*shape=*/{8}, /*values=*/{2});
  Type mask_ty = VectorType::get({8}, builder().getI1Type());
  Type keys_ty = keys.getType();
  Type values_ty = values.getType();
  auto sort =
      Create<SortOp>(/*result_types=*/TypeRange{mask_ty, keys_ty, values_ty},
                     /*keys=*/keys, /*values=*/values,
                     /*mask=*/nullptr,
                     /*descending=*/builder().getBoolAttr(false));
  ASSERT_OK(VerifyOp(sort));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, SortKeyValShapeMismatch) {
  Value keys = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Value values = ConstantI32Vector(/*shape=*/{16}, /*values=*/{2});
  Type mask_ty = VectorType::get({8}, builder().getI1Type());
  Type keys_ty = keys.getType();
  Type values_ty = values.getType();
  auto sort =
      Create<SortOp>(/*result_types=*/TypeRange{mask_ty, keys_ty, values_ty},
                     /*keys=*/keys, /*values=*/values,
                     /*mask=*/nullptr,
                     /*descending=*/builder().getBoolAttr(false));
  ASSERT_THAT(VerifyOp(sort),
              StatusIs(_, HasSubstr("Key and value shapes must match")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, SortResultTypeMismatch) {
  Value keys = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Value values = ConstantI32Vector(/*shape=*/{8}, /*values=*/{2});
  Type mask_ty = VectorType::get({8}, builder().getI1Type());
  Type keys_ty = keys.getType();
  Type f32_ty = VectorType::get({8}, builder().getF32Type());
  auto sort =
      Create<SortOp>(/*result_types=*/TypeRange{mask_ty, keys_ty, f32_ty},
                     /*keys=*/keys, /*values=*/values,
                     /*mask=*/nullptr,
                     /*descending=*/builder().getBoolAttr(false));
  ASSERT_THAT(
      VerifyOp(sort),
      StatusIs(_, HasSubstr("Value and sorted_value types must match")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaWaitScatterVerificationWorks) {
  auto wait = Create<WaitIndirectDMAOp>(
      /*semaphore=*/AllocaDMASemaphore(),
      /*source=*/AllocaI32({64, 32, 128}, MemorySpace::kVmem),
      /*target=*/AllocaI32({1024, 256, 128}, MemorySpace::kVmemShared));

  ASSERT_OK(VerifyOp(wait));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaWaitWithoutLocalMemInvalid) {
  auto wait = Create<WaitIndirectDMAOp>(
      /*semaphore=*/AllocaDMASemaphore(),
      /*src=*/AllocaI32({1024, 256, 128}, MemorySpace::kHbm),
      /*dst=*/AllocaI32({64, 256, 128}, MemorySpace::kHbm));

  ASSERT_THAT(
      VerifyOp(wait),
      StatusIs(_, HasSubstr("The transfer must be between HBM and VMEM, "
                            "VMEM_SHARED and VMEM, or TC VMEM and VMEM")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       IndirectDmaWaitInvalidSemaphoreRank) {
  auto wait = Create<WaitIndirectDMAOp>(
      /*semaphore=*/Create<tpu::AllocaSemaphoreOp>(
          GetMemRefType({8}, DMASemaphoreType::get(builder().getContext()),
                        MemorySpace::kSemaphoreMem))
          .getResult(),
      /*source=*/AllocaI32({64, 32, 128}, MemorySpace::kVmem),
      /*target=*/AllocaI32({1024, 256, 128}, MemorySpace::kVmemShared));

  ASSERT_THAT(
      VerifyOp(wait),
      StatusIs(_, HasSubstr("Indirect DMA wait semaphore must be rank 0")));
}
TEST_F(TpuOpsVerificationTest, ReduceOpVerificationWorks) {
  Value input = ConstantF32Vector(/*shape=*/{100, 200}, /*values=*/{1.0f});
  auto reduce = Create<ReduceOp>(
      /*output=*/VectorType::get({1, 200}, builder().getF32Type()),
      /*input=*/input,
      /*dimensions=*/builder().getDenseI64ArrayAttr({0}),
      /*kind=*/
      ReductionKindAttr::get(builder().getContext(), ReductionKind::kSum));
  ASSERT_OK(VerifyOp(reduce));
}

TEST_F(TpuOpsVerificationTest, ReduceIndexOpVerificationWorks) {
  Value input = ConstantF32Vector(/*shape=*/{100, 200}, /*values=*/{1.0f});
  auto reduce_index = Create<ReduceIndexOp>(
      /*output=*/VectorType::get({1, 200}, builder().getI32Type()),
      /*input=*/input,
      /*axis=*/builder().getI32IntegerAttr(0),
      /*kind=*/
      ReductionKindAttr::get(builder().getContext(), ReductionKind::kArgMax));
  ASSERT_OK(VerifyOp(reduce_index));
}

TEST_F(TpuOpsVerificationTest, ReduceIndexOp1DVerificationWorks) {
  Value input = ConstantF32Vector(/*shape=*/{200}, /*values=*/{1.0f});
  auto reduce_index = Create<ReduceIndexOp>(
      /*output=*/VectorType::get({1}, builder().getI32Type()),
      /*input=*/input,
      /*axis=*/builder().getI32IntegerAttr(0),
      /*kind=*/
      ReductionKindAttr::get(builder().getContext(), ReductionKind::kArgMax));
  ASSERT_OK(VerifyOp(reduce_index));
}

TEST_F(TpuOpsVerificationTest, ReduceIndexOpReducedDimNotOne) {
  Value input = ConstantF32Vector(/*shape=*/{100, 200}, /*values=*/{1.0f});
  auto reduce_index = Create<ReduceIndexOp>(
      /*output=*/VectorType::get({10, 200}, builder().getI32Type()),
      /*input=*/input,
      /*axis=*/builder().getI32IntegerAttr(0),
      /*kind=*/
      ReductionKindAttr::get(builder().getContext(), ReductionKind::kArgMax));
  ASSERT_THAT(VerifyOp(reduce_index),
              StatusIs(_, HasSubstr("Expected output dimension 0 to have size "
                                    "1, but got 10")));
}

TEST_F(TpuOpsVerificationTest, ReduceIndexOpNonReducedDimMismatch) {
  Value input = ConstantF32Vector(/*shape=*/{100, 200}, /*values=*/{1.0f});
  auto reduce_index = Create<ReduceIndexOp>(
      /*output=*/VectorType::get({1, 300}, builder().getI32Type()),
      /*input=*/input,
      /*axis=*/builder().getI32IntegerAttr(0),
      /*kind=*/
      ReductionKindAttr::get(builder().getContext(), ReductionKind::kArgMax));
  ASSERT_THAT(VerifyOp(reduce_index),
              StatusIs(_, HasSubstr("Expected output dimension 1 to have "
                                    "size 200, but got 300")));
}

TEST_F(TpuOpsVerificationTest, TopKOpVerificationWorks) {
  Value input = ConstantF32Vector(/*shape=*/{16, 300}, /*values=*/{1.0f});
  auto top_k = Create<TopKOp>(
      /*values=*/VectorType::get({16, 8}, builder().getF32Type()),
      /*indices=*/VectorType::get({16, 8}, builder().getI32Type()),
      /*input=*/input,
      /*axis=*/builder().getI32IntegerAttr(1),
      /*largest=*/builder().getBoolAttr(true),
      /*is_stable=*/builder().getBoolAttr(false));
  ASSERT_OK(VerifyOp(top_k));

  Value input_1d = ConstantF32Vector(/*shape=*/{200}, /*values=*/{1.0f});
  auto top_k_1d = Create<TopKOp>(
      /*values=*/VectorType::get({8}, builder().getF32Type()),
      /*indices=*/VectorType::get({8}, builder().getI32Type()),
      /*input=*/input_1d,
      /*axis=*/builder().getI32IntegerAttr(0),
      /*largest=*/builder().getBoolAttr(false),
      /*is_stable=*/builder().getBoolAttr(true));
  ASSERT_OK(VerifyOp(top_k_1d));

  Value input_bf16 = ConstantBF16Vector(/*shape=*/{16, 300}, /*value=*/1.0f);
  auto top_k_bf16 = Create<TopKOp>(
      /*values=*/VectorType::get({16, 8}, builder().getBF16Type()),
      /*indices=*/VectorType::get({16, 8}, builder().getI32Type()),
      /*input=*/input_bf16,
      /*axis=*/builder().getI32IntegerAttr(1),
      /*largest=*/builder().getBoolAttr(true),
      /*is_stable=*/builder().getBoolAttr(false));
  ASSERT_OK(VerifyOp(top_k_bf16));

  Value input_i32 = ConstantI32Vector(/*shape=*/{16, 300}, /*values=*/{1});
  auto top_k_i32 = Create<TopKOp>(
      /*values=*/VectorType::get({16, 8}, builder().getI32Type()),
      /*indices=*/VectorType::get({16, 8}, builder().getI32Type()),
      /*input=*/input_i32,
      /*axis=*/builder().getI32IntegerAttr(1),
      /*largest=*/builder().getBoolAttr(true),
      /*is_stable=*/builder().getBoolAttr(false));
  ASSERT_OK(VerifyOp(top_k_i32));
}

TEST_F(TpuOpsVerificationTest, TopKOpInvalidCases) {
  Value input = ConstantF32Vector(/*shape=*/{16, 300}, /*values=*/{1.0f});
  EXPECT_THAT(VerifyOp(Create<TopKOp>(
                  VectorType::get({16, 8}, builder().getBF16Type()),
                  VectorType::get({16, 8}, builder().getI32Type()), input,
                  builder().getI32IntegerAttr(1), builder().getBoolAttr(true),
                  builder().getBoolAttr(false))),
              StatusIs(_, HasSubstr("Values result element type must match")));
  EXPECT_THAT(VerifyOp(Create<TopKOp>(
                  VectorType::get({16, 8}, builder().getF32Type()),
                  VectorType::get({16, 8}, builder().getI32Type()), input,
                  builder().getI32IntegerAttr(-1), builder().getBoolAttr(true),
                  builder().getBoolAttr(false))),
              StatusIs(_, HasSubstr("Axis must be in [0, 2)")));
  EXPECT_THAT(VerifyOp(Create<TopKOp>(
                  VectorType::get({16, 8}, builder().getF32Type()),
                  VectorType::get({16, 8}, builder().getI32Type()), input,
                  builder().getI32IntegerAttr(2), builder().getBoolAttr(true),
                  builder().getBoolAttr(false))),
              StatusIs(_, HasSubstr("Axis must be in [0, 2)")));
  EXPECT_THAT(
      VerifyOp(Create<TopKOp>(VectorType::get({16, 8}, builder().getF32Type()),
                              VectorType::get({16, 4}, builder().getI32Type()),
                              input, builder().getI32IntegerAttr(1),
                              builder().getBoolAttr(true),
                              builder().getBoolAttr(false))),
      StatusIs(_, HasSubstr("Values and indices result shapes must match")));
  EXPECT_THAT(VerifyOp(Create<TopKOp>(
                  VectorType::get({16, 301}, builder().getF32Type()),
                  VectorType::get({16, 301}, builder().getI32Type()), input,
                  builder().getI32IntegerAttr(1), builder().getBoolAttr(true),
                  builder().getBoolAttr(false))),
              StatusIs(_, HasSubstr("Top-k size must be in [1, 300]")));
  EXPECT_THAT(
      VerifyOp(Create<TopKOp>(VectorType::get({8, 8}, builder().getF32Type()),
                              VectorType::get({8, 8}, builder().getI32Type()),
                              input, builder().getI32IntegerAttr(1),
                              builder().getBoolAttr(true),
                              builder().getBoolAttr(false))),
      StatusIs(_, HasSubstr("Expected output dimension 0 to have size 16")));

  Value big_bf16 = ConstantBF16Vector(/*shape=*/{16, 65537}, /*value=*/1.0f);
  EXPECT_THAT(
      VerifyOp(Create<TopKOp>(VectorType::get({16, 8}, builder().getBF16Type()),
                              VectorType::get({16, 8}, builder().getI16Type()),
                              big_bf16, builder().getI32IntegerAttr(1),
                              builder().getBoolAttr(true),
                              builder().getBoolAttr(false))),
      StatusIs(_, HasSubstr("is too large for 16-bit unsigned indices")));
}

TEST_F(TpuOpsVerificationTest, ReduceOpInvalidDim) {
  Value input = ConstantF32Vector(/*shape=*/{100, 200}, /*values=*/{1.0f});
  auto reduce = Create<ReduceOp>(
      /*output=*/VectorType::get({1, 200}, builder().getF32Type()),
      /*input=*/input,
      /*dimensions=*/builder().getDenseI64ArrayAttr({2}),
      /*kind=*/
      ReductionKindAttr::get(builder().getContext(), ReductionKind::kSum));
  ASSERT_THAT(
      VerifyOp(reduce),
      StatusIs(_, HasSubstr("Reduced dimension 2 is out of bounds [0, 2)")));
}

TEST_F(TpuOpsVerificationTest, ReduceOpReducedDimNotOne) {
  Value input = ConstantF32Vector(/*shape=*/{100, 200}, /*values=*/{1.0f});
  auto reduce = Create<ReduceOp>(
      /*output=*/VectorType::get({10, 200}, builder().getF32Type()),
      /*input=*/input,
      /*dimensions=*/builder().getDenseI64ArrayAttr({0}),
      /*kind=*/
      ReductionKindAttr::get(builder().getContext(), ReductionKind::kSum));
  ASSERT_THAT(VerifyOp(reduce),
              StatusIs(_, HasSubstr("Expected output dimension 0 to have size "
                                    "1, but got 10")));
}

TEST_F(TpuOpsVerificationTest, ReduceOpNonReducedDimMismatch) {
  Value input = ConstantF32Vector(/*shape=*/{100, 200}, /*values=*/{1.0f});
  auto reduce = Create<ReduceOp>(
      /*output=*/VectorType::get({1, 300}, builder().getF32Type()),
      /*input=*/input,
      /*dimensions=*/builder().getDenseI64ArrayAttr({0}),
      /*kind=*/
      ReductionKindAttr::get(builder().getContext(), ReductionKind::kSum));
  ASSERT_THAT(VerifyOp(reduce),
              StatusIs(_, HasSubstr("Expected output dimension 1 to have "
                                    "size 200, but got 300")));
}

TEST_F(TpuOpsVerificationTest, ReduceOpArgMaxUnsupported) {
  Value input = ConstantF32Vector(/*shape=*/{100, 200}, /*values=*/{1.0f});
  auto reduce = Create<ReduceOp>(
      /*output=*/VectorType::get({1, 200}, builder().getI32Type()),
      /*input=*/input,
      /*dimensions=*/builder().getDenseI64ArrayAttr({0}),
      /*kind=*/
      ReductionKindAttr::get(builder().getContext(), ReductionKind::kArgMax));
  ASSERT_THAT(
      VerifyOp(reduce),
      StatusIs(
          _,
          HasSubstr(
              "arg_max/arg_min not supported - use tpu.reduce_index instead")));
}

TEST_F(TpuOpsVerificationTest, ReduceOpDuplicateDims) {
  Value input = ConstantF32Vector(/*shape=*/{100, 200}, /*values=*/{1.0f});
  auto reduce = Create<ReduceOp>(
      /*output=*/VectorType::get({1, 200}, builder().getF32Type()),
      /*input=*/input,
      /*dimensions=*/builder().getDenseI64ArrayAttr({0, 0}),
      /*kind=*/
      ReductionKindAttr::get(builder().getContext(), ReductionKind::kSum));
  ASSERT_THAT(
      VerifyOp(reduce),
      StatusIs(_, HasSubstr("Reduced dimension 0 is present more than once")));
}

TEST_F(TpuOpsVerificationTest, ReduceOpReductionKindElementType) {
  Value f32_input = ConstantF32Vector(/*shape=*/{100, 200}, /*values=*/{1.0f});
  Value i32_input = ConstantI32Vector(/*shape=*/{100, 200}, /*values=*/{1});
  Type f32_out_ty = VectorType::get({1, 200}, builder().getF32Type());
  Type i32_out_ty = VectorType::get({1, 200}, builder().getI32Type());
  auto dims = builder().getDenseI64ArrayAttr({0});

  ASSERT_OK(VerifyOp(Create<ReduceOp>(
      f32_out_ty, f32_input, dims,
      ReductionKindAttr::get(builder().getContext(), ReductionKind::kMaxF))));
  ASSERT_OK(VerifyOp(Create<ReduceOp>(
      i32_out_ty, i32_input, dims,
      ReductionKindAttr::get(builder().getContext(), ReductionKind::kMaxSI))));
  ASSERT_OK(VerifyOp(Create<ReduceOp>(
      i32_out_ty, i32_input, dims,
      ReductionKindAttr::get(builder().getContext(), ReductionKind::kMaxUI))));

  ASSERT_THAT(
      VerifyOp(Create<ReduceOp>(f32_out_ty, f32_input, dims,
                                ReductionKindAttr::get(builder().getContext(),
                                                       ReductionKind::kMaxSI))),
      StatusIs(_, HasSubstr("maxsi, minsi, maxui and minui reductions require "
                            "integer element type")));
  ASSERT_THAT(
      VerifyOp(Create<ReduceOp>(i32_out_ty, i32_input, dims,
                                ReductionKindAttr::get(builder().getContext(),
                                                       ReductionKind::kMaxF))),
      StatusIs(_, HasSubstr("maxf and minf reductions require float element "
                            "type")));
}

TEST_F(TpuOpsVerificationTest, ReduceFindFirstSetVerificationWorks) {
  Value src = ConstantI1Vector(/*shape=*/{4, 8}, /*values=*/{true});
  Type dst = VectorType::get(/*shape=*/{4, 1}, /*type=*/i32());

  ASSERT_OK(VerifyOp(Create<ReduceIndexOp>(
      dst, src, builder().getI32IntegerAttr(1),
      ReductionKindAttr::get(builder().getContext(),
                             ReductionKind::kFindFirstSet))));
}

TEST_F(TpuOpsVerificationTest, ReduceFindFirstSetDimensionOverflowsIndices) {
  // The not found result equals the dimension size, which must fit in the
  // output bitwidth as an unsigned integer.
  const int64_t max_size = std::numeric_limits<uint32_t>::max();
  Value src_valid =
      ConstantI1Vector(/*shape=*/{2, max_size}, /*values=*/{true});
  Type dst = VectorType::get(/*shape=*/{2, 1}, /*type=*/i32());

  ASSERT_OK(VerifyOp(Create<ReduceIndexOp>(
      dst, src_valid, builder().getI32IntegerAttr(1),
      ReductionKindAttr::get(builder().getContext(),
                             ReductionKind::kFindFirstSet))));

  Value src_overflow =
      ConstantI1Vector(/*shape=*/{2, max_size + 1}, /*values=*/{true});
  ASSERT_THAT(
      VerifyOp(Create<ReduceIndexOp>(
          dst, src_overflow, builder().getI32IntegerAttr(1),
          ReductionKindAttr::get(builder().getContext(),
                                 ReductionKind::kFindFirstSet))),
      StatusIs(_, HasSubstr("Reduction dimension size 4294967296 is too large "
                            "for find_first_set: the largest result "
                            "4294967296 does not fit in 32-bit unsigned "
                            "indices")));
}

TEST_F(TpuOpsVerificationTest, ReduceIndexOpArgMaxDimensionOverflowsIndices) {
  // The largest result is the last index, which must fit in the output
  // bitwidth as an unsigned integer.
  const int64_t max_size = int64_t{1} << 16;
  Value src_valid = ConstantBF16Vector(/*shape=*/{2, max_size}, /*value=*/1.0f);
  Type dst = VectorType::get(/*shape=*/{2, 1}, /*type=*/builder().getI16Type());

  ASSERT_OK(VerifyOp(Create<ReduceIndexOp>(
      dst, src_valid, builder().getI32IntegerAttr(1),
      ReductionKindAttr::get(builder().getContext(), ReductionKind::kArgMax))));

  Value src_overflow =
      ConstantBF16Vector(/*shape=*/{2, max_size + 1}, /*value=*/1.0f);
  ASSERT_THAT(
      VerifyOp(Create<ReduceIndexOp>(
          dst, src_overflow, builder().getI32IntegerAttr(1),
          ReductionKindAttr::get(builder().getContext(),
                                 ReductionKind::kArgMax))),
      StatusIs(_, HasSubstr("Reduction dimension size 65537 is too large for "
                            "arg_max: the largest result 65536 does not fit "
                            "in 16-bit unsigned indices")));
}

TEST_F(TpuOpsVerificationTest, ReduceFindFirstSetInvalidInputType) {
  Value src = ConstantI32Vector(/*shape=*/{8}, /*values=*/{1});
  Type dst = VectorType::get(/*shape=*/{1}, /*type=*/i32());

  ASSERT_THAT(VerifyOp(Create<ReduceIndexOp>(
                  dst, src, builder().getI32IntegerAttr(0),
                  ReductionKindAttr::get(builder().getContext(),
                                         ReductionKind::kFindFirstSet))),
              StatusIs(_, HasSubstr("find_first_set requires i1 input and i32 "
                                    "output element types")));
}

TEST_F(TpuOpsVerificationTest, ReduceFindFirstSetInvalidOutputType) {
  Value src = ConstantI1Vector(/*shape=*/{8}, /*values=*/{true});
  Type dst = VectorType::get(/*shape=*/{1}, /*type=*/builder().getI16Type());

  ASSERT_THAT(VerifyOp(Create<ReduceIndexOp>(
                  dst, src, builder().getI32IntegerAttr(0),
                  ReductionKindAttr::get(builder().getContext(),
                                         ReductionKind::kFindFirstSet))),
              StatusIs(_, HasSubstr("find_first_set requires i1 input and i32 "
                                    "output element types")));
}

TEST_F(TpuOpsVerificationTest, ConvOpVerificationWorks) {
  Value lhs = ConstantF32Vector({1, 8, 128}, {1.0f});
  Value rhs = ConstantF32Vector({3, 128, 128}, {1.0f});
  Value acc = ConstantF32Vector({1, 6, 128}, {1.0f});
  auto dnums = ConvDimensionNumbersAttr::get(
      builder().getContext(),
      /*input_batch_dimension=*/0, /*input_feature_dimension=*/2,
      /*input_spatial_dimensions=*/{1},
      /*kernel_input_feature_dimension=*/1,
      /*kernel_output_feature_dimension=*/2,
      /*kernel_spatial_dimensions=*/{0},
      /*output_batch_dimension=*/0, /*output_feature_dimension=*/2,
      /*output_spatial_dimensions=*/{1});
  auto conv = Create<ConvOp>(
      /*result=*/VectorType::get({1, 6, 128}, builder().getF32Type()),
      /*lhs=*/lhs, /*rhs=*/rhs, /*acc=*/acc,
      /*dimension_numbers=*/dnums,
      /*window_strides=*/builder().getDenseI64ArrayAttr({1}),
      /*padding=*/builder().getDenseI64ArrayAttr({0, 0}),
      /*lhs_dilation=*/builder().getDenseI64ArrayAttr({1}),
      /*rhs_dilation=*/builder().getDenseI64ArrayAttr({1}),
      /*window_reversal=*/builder().getDenseBoolArrayAttr({false}),
      /*feature_group_count=*/builder().getI64IntegerAttr(1),
      /*batch_group_count=*/builder().getI64IntegerAttr(1),
      /*precision=*/nullptr);
  ASSERT_OK(VerifyOp(conv));
}

TEST_F(TpuOpsVerificationTest, ConvOpRankMismatch) {
  Value lhs = ConstantF32Vector({1, 8, 128}, {1.0f});
  Value rhs = ConstantF32Vector({3, 128}, {1.0f});
  Value acc = ConstantF32Vector({1, 6, 128}, {1.0f});
  auto dnums = ConvDimensionNumbersAttr::get(
      builder().getContext(),
      /*input_batch_dimension=*/0, /*input_feature_dimension=*/2,
      /*input_spatial_dimensions=*/{1},
      /*kernel_input_feature_dimension=*/1,
      /*kernel_output_feature_dimension=*/2,
      /*kernel_spatial_dimensions=*/{0},
      /*output_batch_dimension=*/0, /*output_feature_dimension=*/2,
      /*output_spatial_dimensions=*/{1});
  auto conv = Create<ConvOp>(
      /*result=*/VectorType::get({1, 6, 128}, builder().getF32Type()),
      /*lhs=*/lhs, /*rhs=*/rhs, /*acc=*/acc,
      /*dimension_numbers=*/dnums,
      /*window_strides=*/builder().getDenseI64ArrayAttr({1}),
      /*padding=*/builder().getDenseI64ArrayAttr({0, 0}),
      /*lhs_dilation=*/builder().getDenseI64ArrayAttr({1}),
      /*rhs_dilation=*/builder().getDenseI64ArrayAttr({1}),
      /*window_reversal=*/builder().getDenseBoolArrayAttr({false}),
      /*feature_group_count=*/builder().getI64IntegerAttr(1),
      /*batch_group_count=*/builder().getI64IntegerAttr(1),
      /*precision=*/nullptr);
  ASSERT_THAT(VerifyOp(conv),
              StatusIs(_, HasSubstr("Expected rhs rank to be 3")));
}

TEST_F(TpuOpsVerificationTest, ConvOpFeatureSizeMismatch) {
  Value lhs = ConstantF32Vector({1, 8, 64}, {1.0f});
  Value rhs = ConstantF32Vector({3, 128, 128}, {1.0f});
  Value acc = ConstantF32Vector({1, 6, 128}, {1.0f});
  auto dnums = ConvDimensionNumbersAttr::get(
      builder().getContext(),
      /*input_batch_dimension=*/0, /*input_feature_dimension=*/2,
      /*input_spatial_dimensions=*/{1},
      /*kernel_input_feature_dimension=*/1,
      /*kernel_output_feature_dimension=*/2,
      /*kernel_spatial_dimensions=*/{0},
      /*output_batch_dimension=*/0, /*output_feature_dimension=*/2,
      /*output_spatial_dimensions=*/{1});
  auto conv = Create<ConvOp>(
      /*result=*/VectorType::get({1, 6, 128}, builder().getF32Type()),
      /*lhs=*/lhs, /*rhs=*/rhs, /*acc=*/acc,
      /*dimension_numbers=*/dnums,
      /*window_strides=*/builder().getDenseI64ArrayAttr({1}),
      /*padding=*/builder().getDenseI64ArrayAttr({0, 0}),
      /*lhs_dilation=*/builder().getDenseI64ArrayAttr({1}),
      /*rhs_dilation=*/builder().getDenseI64ArrayAttr({1}),
      /*window_reversal=*/builder().getDenseBoolArrayAttr({false}),
      /*feature_group_count=*/builder().getI64IntegerAttr(1),
      /*batch_group_count=*/builder().getI64IntegerAttr(1),
      /*precision=*/nullptr);
  ASSERT_THAT(
      VerifyOp(conv),
      StatusIs(
          _,
          HasSubstr("LHS feature dimension size divided by feature_group_count "
                    "(64 / 1 = 64) must match kernel input feature dimension "
                    "size (128)")));
}

TEST_F(TpuOpsVerificationTest, ConvOpSpatialOutputMismatch) {
  Value lhs = ConstantF32Vector({1, 8, 128}, {1.0f});
  Value rhs = ConstantF32Vector({3, 128, 128}, {1.0f});
  Value acc = ConstantF32Vector({1, 5, 128}, {1.0f});
  auto dnums = ConvDimensionNumbersAttr::get(
      builder().getContext(),
      /*input_batch_dimension=*/0, /*input_feature_dimension=*/2,
      /*input_spatial_dimensions=*/{1},
      /*kernel_input_feature_dimension=*/1,
      /*kernel_output_feature_dimension=*/2,
      /*kernel_spatial_dimensions=*/{0},
      /*output_batch_dimension=*/0, /*output_feature_dimension=*/2,
      /*output_spatial_dimensions=*/{1});
  auto conv = Create<ConvOp>(
      /*result=*/VectorType::get({1, 5, 128}, builder().getF32Type()),
      /*lhs=*/lhs, /*rhs=*/rhs, /*acc=*/acc,
      /*dimension_numbers=*/dnums,
      /*window_strides=*/builder().getDenseI64ArrayAttr({1}),
      /*padding=*/builder().getDenseI64ArrayAttr({0, 0}),
      /*lhs_dilation=*/builder().getDenseI64ArrayAttr({1}),
      /*rhs_dilation=*/builder().getDenseI64ArrayAttr({1}),
      /*window_reversal=*/builder().getDenseBoolArrayAttr({false}),
      /*feature_group_count=*/builder().getI64IntegerAttr(1),
      /*batch_group_count=*/builder().getI64IntegerAttr(1),
      /*precision=*/nullptr);
  ASSERT_THAT(VerifyOp(conv),
              StatusIs(_, HasSubstr("Output spatial dimension 1 size mismatch: "
                                    "expected 6, got 5")));
}

TEST_F(TpuOpsVerificationTest, ConvOpSpatialExtentOverflow) {
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  Value lhs = ConstantF32Vector({1, 3, 128}, {1.0f});
  Value rhs = ConstantF32Vector({3, 128, 128}, {1.0f});
  Value acc = ConstantF32Vector({1, 1, 128}, {1.0f});
  auto dnums = ConvDimensionNumbersAttr::get(
      builder().getContext(),
      /*input_batch_dimension=*/0, /*input_feature_dimension=*/2,
      /*input_spatial_dimensions=*/{1},
      /*kernel_input_feature_dimension=*/1,
      /*kernel_output_feature_dimension=*/2,
      /*kernel_spatial_dimensions=*/{0},
      /*output_batch_dimension=*/0, /*output_feature_dimension=*/2,
      /*output_spatial_dimensions=*/{1});
  auto make_conv = [&](int64_t pad_low, int64_t pad_high, int64_t lhs_dil,
                       int64_t rhs_dil) {
    return Create<ConvOp>(acc.getType(), lhs, rhs, acc, dnums,
                          /*window_strides=*/ArrayRef<int64_t>{1},
                          /*padding=*/ArrayRef<int64_t>{pad_low, pad_high},
                          /*lhs_dilation=*/ArrayRef<int64_t>{lhs_dil},
                          /*rhs_dilation=*/ArrayRef<int64_t>{rhs_dil},
                          /*window_reversal=*/ArrayRef<bool>{false},
                          /*feature_group_count=*/1, /*batch_group_count=*/1,
                          /*precision=*/nullptr);
  };
  EXPECT_THAT(
      VerifyOp(make_conv(0, 0, kMax, 1)),
      StatusIs(_, HasSubstr("Output spatial dimension 1 size mismatch")));
  EXPECT_THAT(VerifyOp(make_conv(0, 0, 1, kMax)),
              StatusIs(_, HasSubstr("Padded input spatial size")));
  EXPECT_THAT(
      VerifyOp(make_conv(kMax, 0, 1, 1)),
      StatusIs(_, HasSubstr("Output spatial dimension 1 size mismatch")));
  EXPECT_THAT(VerifyOp(make_conv(kMin, kMin, 1, 1)),
              StatusIs(_, HasSubstr("Padded input spatial size")));
  EXPECT_OK(VerifyOp(make_conv(kMax, -kMax, 1, 1)));
}

TEST_F(TpuOpsVerificationTest, ConvOpRejectsZerolessLhsElementType) {
  auto e8m0_ty = builder().getType<Float8E8M0FNUType>();
  auto e8m0_lhs_ty = VectorType::get({1, 3, 128}, e8m0_ty);
  Value e8m0_lhs = Create<arith::ConstantOp>(
      e8m0_lhs_ty, SplatElementsAttr::get(
                       e8m0_lhs_ty, builder().getFloatAttr(e8m0_ty, 1.0)));
  Value rhs = ConstantF32Vector({2, 128, 128}, {1.0f});
  Value acc = ConstantF32Vector({1, 2, 128}, {1.0f});
  auto dnums = ConvDimensionNumbersAttr::get(
      builder().getContext(),
      /*input_batch_dimension=*/0, /*input_feature_dimension=*/2,
      /*input_spatial_dimensions=*/{1},
      /*kernel_input_feature_dimension=*/1,
      /*kernel_output_feature_dimension=*/2,
      /*kernel_spatial_dimensions=*/{0},
      /*output_batch_dimension=*/0, /*output_feature_dimension=*/2,
      /*output_spatial_dimensions=*/{1});
  auto make_conv = [&](Value lhs) {
    return Create<ConvOp>(acc.getType(), lhs, rhs, acc, dnums,
                          /*window_strides=*/ArrayRef<int64_t>{1},
                          /*padding=*/ArrayRef<int64_t>{0, 0},
                          /*lhs_dilation=*/ArrayRef<int64_t>{1},
                          /*rhs_dilation=*/ArrayRef<int64_t>{1},
                          /*window_reversal=*/ArrayRef<bool>{false},
                          /*feature_group_count=*/1, /*batch_group_count=*/1,
                          /*precision=*/nullptr);
  };
  EXPECT_THAT(
      VerifyOp(make_conv(e8m0_lhs)),
      StatusIs(
          _,
          HasSubstr(
              "Expected lhs element type to support zero, got 'f8E8M0FNU'")));

  auto fp6_exmy_ty = Float8EXMYType::get(builder().getContext(),
                                         builder().getType<Float6E3M2FNType>());
  Value fp6_lhs = Create<BitcastOp>(VectorType::get({1, 3, 128}, fp6_exmy_ty),
                                    ConstantI8Vector({1, 3, 128}, {0}));
  EXPECT_OK(VerifyOp(make_conv(fp6_lhs)));
}

TEST_F(TpuOpsVerificationTest, AnnotateOpVerification) {
  Value vmem_ref = AllocaI32({8, 128}, MemorySpace::kVmem);
  Value smem_ref = AllocaI32({8, 128}, MemorySpace::kSmem);
  Value hbm_ref = AllocaI32({8, 128}, MemorySpace::kHbm);
  Value unsp_ref = AllocaI32({8, 128});

  // Valid combinations on VMEM
  EXPECT_OK(VerifyOp(Create<AnnotateOp>(vmem_ref.getType(), vmem_ref,
                                        /*no_store=*/false,
                                        /*no_bank_conflict=*/false,
                                        /*no_hazard=*/true,
                                        /*no_hazard_no_deps=*/false)));
  EXPECT_OK(VerifyOp(Create<AnnotateOp>(vmem_ref.getType(), vmem_ref,
                                        /*no_store=*/false,
                                        /*no_bank_conflict=*/false,
                                        /*no_hazard=*/false,
                                        /*no_hazard_no_deps=*/true)));
  EXPECT_OK(VerifyOp(Create<AnnotateOp>(vmem_ref.getType(), vmem_ref,
                                        /*no_store=*/true,
                                        /*no_bank_conflict=*/true,
                                        /*no_hazard=*/false,
                                        /*no_hazard_no_deps=*/false)));

  // Valid cases on SMEM/HBM/unspecified memory space (without hazard overrides)
  EXPECT_OK(VerifyOp(Create<AnnotateOp>(smem_ref.getType(), smem_ref,
                                        /*no_store=*/true,
                                        /*no_bank_conflict=*/true,
                                        /*no_hazard=*/false,
                                        /*no_hazard_no_deps=*/false)));
  EXPECT_OK(VerifyOp(Create<AnnotateOp>(hbm_ref.getType(), hbm_ref,
                                        /*no_store=*/true,
                                        /*no_bank_conflict=*/true,
                                        /*no_hazard=*/false,
                                        /*no_hazard_no_deps=*/false)));
  EXPECT_OK(VerifyOp(Create<AnnotateOp>(unsp_ref.getType(), unsp_ref,
                                        /*no_store=*/true,
                                        /*no_bank_conflict=*/true,
                                        /*no_hazard=*/false,
                                        /*no_hazard_no_deps=*/false)));

  // Mutual exclusivity: at most one of no_store, no_hazard, or
  // no_hazard_no_deps
  EXPECT_THAT(VerifyOp(Create<AnnotateOp>(vmem_ref.getType(), vmem_ref,
                                          /*no_store=*/true,
                                          /*no_bank_conflict=*/false,
                                          /*no_hazard=*/true,
                                          /*no_hazard_no_deps=*/false)),
              StatusIs(_, HasSubstr("At most one of no_store, no_hazard, or "
                                    "no_hazard_no_deps can be set")));
  EXPECT_THAT(VerifyOp(Create<AnnotateOp>(vmem_ref.getType(), vmem_ref,
                                          /*no_store=*/true,
                                          /*no_bank_conflict=*/false,
                                          /*no_hazard=*/false,
                                          /*no_hazard_no_deps=*/true)),
              StatusIs(_, HasSubstr("At most one of no_store, no_hazard, or "
                                    "no_hazard_no_deps can be set")));
  EXPECT_THAT(VerifyOp(Create<AnnotateOp>(vmem_ref.getType(), vmem_ref,
                                          /*no_store=*/false,
                                          /*no_bank_conflict=*/false,
                                          /*no_hazard=*/true,
                                          /*no_hazard_no_deps=*/true)),
              StatusIs(_, HasSubstr("At most one of no_store, no_hazard, or "
                                    "no_hazard_no_deps can be set")));

  // Invalid cases: hazard overrides on non-VMEM memory spaces
  EXPECT_THAT(
      VerifyOp(Create<AnnotateOp>(smem_ref.getType(), smem_ref,
                                  /*no_store=*/false,
                                  /*no_bank_conflict=*/false,
                                  /*no_hazard=*/true,
                                  /*no_hazard_no_deps=*/false)),
      StatusIs(_, HasSubstr(
                      "Hazard overrides are only valid for VMEM allocations")));
  EXPECT_THAT(
      VerifyOp(Create<AnnotateOp>(hbm_ref.getType(), hbm_ref,
                                  /*no_store=*/false,
                                  /*no_bank_conflict=*/false,
                                  /*no_hazard=*/true,
                                  /*no_hazard_no_deps=*/false)),
      StatusIs(_, HasSubstr(
                      "Hazard overrides are only valid for VMEM allocations")));
  EXPECT_THAT(
      VerifyOp(Create<AnnotateOp>(unsp_ref.getType(), unsp_ref,
                                  /*no_store=*/false,
                                  /*no_bank_conflict=*/false,
                                  /*no_hazard=*/true,
                                  /*no_hazard_no_deps=*/false)),
      StatusIs(_, HasSubstr(
                      "Hazard overrides are only valid for VMEM allocations")));
  EXPECT_THAT(
      VerifyOp(Create<AnnotateOp>(smem_ref.getType(), smem_ref,
                                  /*no_store=*/false,
                                  /*no_bank_conflict=*/false,
                                  /*no_hazard=*/false,
                                  /*no_hazard_no_deps=*/true)),
      StatusIs(_, HasSubstr(
                      "Hazard overrides are only valid for VMEM allocations")));
  EXPECT_THAT(
      VerifyOp(Create<AnnotateOp>(hbm_ref.getType(), hbm_ref,
                                  /*no_store=*/false,
                                  /*no_bank_conflict=*/false,
                                  /*no_hazard=*/false,
                                  /*no_hazard_no_deps=*/true)),
      StatusIs(_, HasSubstr(
                      "Hazard overrides are only valid for VMEM allocations")));
  EXPECT_THAT(
      VerifyOp(Create<AnnotateOp>(unsp_ref.getType(), unsp_ref,
                                  /*no_store=*/false,
                                  /*no_bank_conflict=*/false,
                                  /*no_hazard=*/false,
                                  /*no_hazard_no_deps=*/true)),
      StatusIs(_, HasSubstr(
                      "Hazard overrides are only valid for VMEM allocations")));
}

TEST_F(TpuOpsVerificationTest, ConvOpInvalidGroupCounts) {
  Value lhs = ConstantF32Vector({1, 8, 128}, {1.0f});
  Value rhs = ConstantF32Vector({3, 128, 128}, {1.0f});
  Value acc = ConstantF32Vector({1, 6, 128}, {1.0f});
  auto dnums = ConvDimensionNumbersAttr::get(
      builder().getContext(),
      /*input_batch_dimension=*/0, /*input_feature_dimension=*/2,
      /*input_spatial_dimensions=*/{1},
      /*kernel_input_feature_dimension=*/1,
      /*kernel_output_feature_dimension=*/2,
      /*kernel_spatial_dimensions=*/{0},
      /*output_batch_dimension=*/0, /*output_feature_dimension=*/2,
      /*output_spatial_dimensions=*/{1});

  auto conv_invalid_fg = Create<ConvOp>(
      /*result=*/VectorType::get({1, 6, 128}, builder().getF32Type()),
      /*lhs=*/lhs, /*rhs=*/rhs, /*acc=*/acc,
      /*dimension_numbers=*/dnums,
      /*window_strides=*/builder().getDenseI64ArrayAttr({1}),
      /*padding=*/builder().getDenseI64ArrayAttr({0, 0}),
      /*lhs_dilation=*/builder().getDenseI64ArrayAttr({1}),
      /*rhs_dilation=*/builder().getDenseI64ArrayAttr({1}),
      /*window_reversal=*/builder().getDenseBoolArrayAttr({false}),
      /*feature_group_count=*/builder().getI64IntegerAttr(0),
      /*batch_group_count=*/builder().getI64IntegerAttr(1),
      /*precision=*/nullptr);
  ASSERT_THAT(
      VerifyOp(conv_invalid_fg),
      StatusIs(_, HasSubstr("Expected feature_group_count to be positive")));

  auto conv_invalid_both = Create<ConvOp>(
      /*result=*/VectorType::get({1, 6, 128}, builder().getF32Type()),
      /*lhs=*/lhs, /*rhs=*/rhs, /*acc=*/acc,
      /*dimension_numbers=*/dnums,
      /*window_strides=*/builder().getDenseI64ArrayAttr({1}),
      /*padding=*/builder().getDenseI64ArrayAttr({0, 0}),
      /*lhs_dilation=*/builder().getDenseI64ArrayAttr({1}),
      /*rhs_dilation=*/builder().getDenseI64ArrayAttr({1}),
      /*window_reversal=*/builder().getDenseBoolArrayAttr({false}),
      /*feature_group_count=*/builder().getI64IntegerAttr(2),
      /*batch_group_count=*/builder().getI64IntegerAttr(2),
      /*precision=*/nullptr);
  ASSERT_THAT(VerifyOp(conv_invalid_both),
              StatusIs(_, HasSubstr("At most one of batch_group_count and "
                                    "feature_group_count may be > 1")));
}

TEST_F(TpuOpsVerificationTest, ConvOpFeatureGroupCountValid) {
  Value lhs = ConstantF32Vector({1, 8, 128}, {1.0f});
  Value rhs = ConstantF32Vector({3, 64, 128}, {1.0f});
  Value acc = ConstantF32Vector({1, 6, 128}, {1.0f});
  auto dnums = ConvDimensionNumbersAttr::get(
      builder().getContext(),
      /*input_batch_dimension=*/0, /*input_feature_dimension=*/2,
      /*input_spatial_dimensions=*/{1},
      /*kernel_input_feature_dimension=*/1,
      /*kernel_output_feature_dimension=*/2,
      /*kernel_spatial_dimensions=*/{0},
      /*output_batch_dimension=*/0, /*output_feature_dimension=*/2,
      /*output_spatial_dimensions=*/{1});
  auto conv = Create<ConvOp>(
      /*result=*/VectorType::get({1, 6, 128}, builder().getF32Type()),
      /*lhs=*/lhs, /*rhs=*/rhs, /*acc=*/acc,
      /*dimension_numbers=*/dnums,
      /*window_strides=*/builder().getDenseI64ArrayAttr({1}),
      /*padding=*/builder().getDenseI64ArrayAttr({0, 0}),
      /*lhs_dilation=*/builder().getDenseI64ArrayAttr({1}),
      /*rhs_dilation=*/builder().getDenseI64ArrayAttr({1}),
      /*window_reversal=*/builder().getDenseBoolArrayAttr({false}),
      /*feature_group_count=*/builder().getI64IntegerAttr(2),
      /*batch_group_count=*/builder().getI64IntegerAttr(1),
      /*precision=*/nullptr);
  ASSERT_OK(VerifyOp(conv));
}

TEST_F(TpuOpsVerificationTest, ConvOpBatchGroupCountValid) {
  Value lhs = ConstantF32Vector({4, 8, 128}, {1.0f});
  Value rhs = ConstantF32Vector({3, 128, 64}, {1.0f});
  Value acc = ConstantF32Vector({2, 6, 64}, {1.0f});
  auto dnums = ConvDimensionNumbersAttr::get(
      builder().getContext(),
      /*input_batch_dimension=*/0, /*input_feature_dimension=*/2,
      /*input_spatial_dimensions=*/{1},
      /*kernel_input_feature_dimension=*/1,
      /*kernel_output_feature_dimension=*/2,
      /*kernel_spatial_dimensions=*/{0},
      /*output_batch_dimension=*/0, /*output_feature_dimension=*/2,
      /*output_spatial_dimensions=*/{1});
  auto conv = Create<ConvOp>(
      /*result=*/VectorType::get({2, 6, 64}, builder().getF32Type()),
      /*lhs=*/lhs, /*rhs=*/rhs, /*acc=*/acc,
      /*dimension_numbers=*/dnums,
      /*window_strides=*/builder().getDenseI64ArrayAttr({1}),
      /*padding=*/builder().getDenseI64ArrayAttr({0, 0}),
      /*lhs_dilation=*/builder().getDenseI64ArrayAttr({1}),
      /*rhs_dilation=*/builder().getDenseI64ArrayAttr({1}),
      /*window_reversal=*/builder().getDenseBoolArrayAttr({false}),
      /*feature_group_count=*/builder().getI64IntegerAttr(1),
      /*batch_group_count=*/builder().getI64IntegerAttr(2),
      /*precision=*/nullptr);
  ASSERT_OK(VerifyOp(conv));
}

TEST_F(TpuOpsVerificationTest, TileSizeOpValid) {
  Value memref = AllocaI32(/*shape=*/{16, 256});
  auto tile_size_op = Create<TileSizeOp>(
      /*result=*/builder().getI32Type(),
      /*source=*/memref,
      /*index=*/builder().getI32IntegerAttr(0));
  EXPECT_OK(VerifyOp(tile_size_op));
}

TEST_F(TpuOpsVerificationTest, TileSizeOpIndexOutOfBoundsNegative) {
  Value memref = AllocaI32(/*shape=*/{16, 256});
  auto tile_size_op = Create<TileSizeOp>(
      /*result=*/builder().getI32Type(),
      /*source=*/memref,
      /*index=*/builder().getI32IntegerAttr(-1));
  EXPECT_THAT(VerifyOp(tile_size_op),
              StatusIs(_, HasSubstr("Index out of bounds")));
}

TEST_F(TpuOpsVerificationTest, TileSizeOpIndexOutOfBoundsTooLarge) {
  Value memref = AllocaI32(/*shape=*/{16, 256});
  auto tile_size_op = Create<TileSizeOp>(
      /*result=*/builder().getI32Type(),
      /*source=*/memref,
      /*index=*/builder().getI32IntegerAttr(2));
  EXPECT_THAT(VerifyOp(tile_size_op),
              StatusIs(_, HasSubstr("Index out of bounds")));
}

TEST_F(TpuOpsVerificationTest, SharedMemRefSliceOpNotSupportedOnTc) {
  auto func_op =
      Create<func::FuncOp>("tc_kernel", builder().getFunctionType({}, {}));
  func_op->setAttr(TPUDialect::GetCoreTypeKey(),
                   CoreTypeAttr::get(builder().getContext(), CoreType::kTc));
  builder().setInsertionPointToStart(func_op.addEntryBlock());

  Value source = AllocaI32({8, 128}, MemorySpace::kVmemShared);
  auto slice = Create<SharedMemRefSliceOp>(
      GetMemRefType({8, 8}, i32(), MemorySpace::kVmem), source);
  EXPECT_THAT(VerifyOp(slice),
              StatusIs(_, HasSubstr("Unsupported core type: tc")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, SharedMemRefSliceOpValid) {
  Value source = AllocaI32({8, 128}, MemorySpace::kVmemShared);
  auto slice = Create<SharedMemRefSliceOp>(
      GetMemRefType({8, 8}, i32(), MemorySpace::kVmem), source);
  EXPECT_THAT(VerifyOp(slice), absl_testing::IsOk());
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       SharedMemRefSliceOpInvalidSourceMemorySpace) {
  Value source = AllocaI32({8, 128}, MemorySpace::kVmem);
  auto slice = Create<SharedMemRefSliceOp>(
      GetMemRefType({8, 8}, i32(), MemorySpace::kVmem), source);
  EXPECT_THAT(VerifyOp(slice),
              StatusIs(_, HasSubstr("Source memref must have memory space "
                                    "#tpu.memory_space<vmem_shared>")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       SharedMemRefSliceOpNullSourceMemorySpace) {
  Value source = AllocaI32({8, 128});
  auto slice = Create<SharedMemRefSliceOp>(
      GetMemRefType({8, 8}, i32(), MemorySpace::kVmem), source);
  EXPECT_THAT(VerifyOp(slice),
              StatusIs(_, HasSubstr("Source memref must have memory space "
                                    "#tpu.memory_space<vmem_shared>")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       SharedMemRefSliceOpInvalidTargetMemorySpace) {
  Value source = AllocaI32({8, 128}, MemorySpace::kVmemShared);
  auto slice = Create<SharedMemRefSliceOp>(
      GetMemRefType({8, 8}, i32(), MemorySpace::kVmemShared), source);
  EXPECT_THAT(
      VerifyOp(slice),
      StatusIs(_, HasSubstr("Target memref must have memory space "
                            "#tpu.memory_space<vmem, sc_vector_subcore>")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       SharedMemRefSliceOpNullTargetMemorySpace) {
  Value source = AllocaI32({8, 128}, MemorySpace::kVmemShared);
  auto slice =
      Create<SharedMemRefSliceOp>(GetMemRefType({8, 8}, i32()), source);
  EXPECT_THAT(
      VerifyOp(slice),
      StatusIs(_, HasSubstr("Target memref must have memory space "
                            "#tpu.memory_space<vmem, sc_vector_subcore>")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       SharedMemRefSliceOpElementTypeMismatch) {
  Value source = AllocaI32({8, 128}, MemorySpace::kVmemShared);
  auto slice = Create<SharedMemRefSliceOp>(
      GetMemRefType({8, 8}, builder().getF32Type(), MemorySpace::kVmem),
      source);
  EXPECT_THAT(
      VerifyOp(slice),
      StatusIs(_, HasSubstr("Source and target element types must match")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest, SharedMemRefSliceOpShapeMismatch) {
  Value source = AllocaI32({8, 128}, MemorySpace::kVmemShared);
  auto slice = Create<SharedMemRefSliceOp>(
      GetMemRefType({4, 8}, i32(), MemorySpace::kVmem), source);
  EXPECT_THAT(VerifyOp(slice),
              StatusIs(_, HasSubstr("Target shape must match source shape")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       SharedMemRefSliceOpStripeAlignmentMismatch) {
  Value source = AllocaI32({8, 80}, MemorySpace::kVmemShared);
  auto slice = Create<SharedMemRefSliceOp>(
      GetMemRefType({8, 7}, i32(), MemorySpace::kVmem), source);
  EXPECT_THAT(
      VerifyOp(slice),
      StatusIs(_, HasSubstr("must be divisible by target shape's minormost")));
}

TEST_F(TpuOpsVectorSubcoreVerificationTest,
       SharedMemRefSliceOpDynamicTrailingDimension) {
  Value source = AllocaI32({8, ShapedType::kDynamic}, MemorySpace::kVmemShared);
  auto slice = Create<SharedMemRefSliceOp>(
      GetMemRefType({8, ShapedType::kDynamic}, i32(), MemorySpace::kVmem),
      source);
  EXPECT_THAT(
      VerifyOp(slice),
      StatusIs(_, HasSubstr("Source and target minormost dimension cannot be "
                            "dynamic")));
}

TEST_F(TpuOpsVerificationTest, MemRefPadOpValid) {
  Value untiled = AllocaI32({12, 128}, MemorySpace::kVmem);
  EXPECT_THAT(
      VerifyOp(Create<MemRefPadOp>(
          GetMemRefType({16, 128}, i32(), MemorySpace::kVmem), untiled)),
      absl_testing::IsOk());

  auto layout =
      TiledLayoutAttr::get(builder().getContext(), {xla::Tile({8, 128})},
                           /*tile_strides=*/{2, 1, 1});
  auto vmem = MemorySpaceAttr::get(builder().getContext(), MemorySpace::kVmem);
  Value tiled = Create<memref::AllocaOp>(
                    MemRefType::get({3, 10, 100}, i32(), layout, vmem))
                    .getMemref();
  // Dim 0 is untiled (3 -> 3), dim 1 is partially padded (10 -> 12 <= 16),
  // dim 2 is padded to tile boundary (100 -> 128).
  EXPECT_THAT(VerifyOp(Create<MemRefPadOp>(
                  MemRefType::get({3, 12, 128}, i32(), layout, vmem), tiled)),
              absl_testing::IsOk());
}

TEST_F(TpuOpsVerificationTest, MemRefPadOpInvalidBounds) {
  auto layout =
      TiledLayoutAttr::get(builder().getContext(), {xla::Tile({8, 128})},
                           /*tile_strides=*/{1, 1});
  auto vmem = MemorySpaceAttr::get(builder().getContext(), MemorySpace::kVmem);
  Value source =
      Create<memref::AllocaOp>(MemRefType::get({12, 128}, i32(), layout, vmem))
          .getMemref();

  EXPECT_THAT(
      VerifyOp(Create<MemRefPadOp>(
          MemRefType::get({8, 128}, i32(), layout, vmem), source)),
      StatusIs(
          _,
          HasSubstr("must be greater than or equal to input dimension (12)")));
  EXPECT_THAT(
      VerifyOp(Create<MemRefPadOp>(
          MemRefType::get({24, 128}, i32(), layout, vmem), source)),
      StatusIs(_, HasSubstr("must not exceed the tile-aligned bound (16)")));
}

TEST_F(TpuOpsVerificationTest, ConcatenateOpValid) {
  Value lhs = ConstantF32Vector(/*shape=*/{4, 128}, /*values=*/{1.0f});
  Value rhs = ConstantF32Vector(/*shape=*/{8, 128}, /*values=*/{2.0f});
  auto concat = Create<ConcatenateOp>(
      /*output=*/VectorType::get({12, 128}, builder().getF32Type()),
      /*sources=*/ValueRange{lhs, rhs},
      /*dimension=*/0);
  EXPECT_THAT(VerifyOp(concat), absl_testing::IsOk());
}

TEST_F(TpuOpsVerificationTest, ConcatenateOpRankMismatch) {
  Value vec_2d = ConstantF32Vector(/*shape=*/{4, 128}, /*values=*/{1.0f});
  Value vec_1d = ConstantF32Vector(/*shape=*/{4}, /*values=*/{2.0f});

  // rank(operand_1) < rank(operand_0)
  auto lower_rank = Create<ConcatenateOp>(
      /*output=*/VectorType::get({8, 128}, builder().getF32Type()),
      /*sources=*/ValueRange{vec_2d, vec_1d},
      /*dimension=*/0);
  EXPECT_THAT(
      VerifyOp(lower_rank),
      StatusIs(_, HasSubstr("Expected all operands to have the same rank.")));

  // rank(operand_1) > rank(operand_0)
  auto higher_rank = Create<ConcatenateOp>(
      /*output=*/VectorType::get({8}, builder().getF32Type()),
      /*sources=*/ValueRange{vec_1d, vec_2d},
      /*dimension=*/0);
  EXPECT_THAT(
      VerifyOp(higher_rank),
      StatusIs(_, HasSubstr("Expected all operands to have the same rank.")));

  // rank(operand_2) < rank(operand_0) with concat dimension >= rank(operand_2)
  auto lower_rank_dim1 = Create<ConcatenateOp>(
      /*output=*/VectorType::get({4, 256}, builder().getF32Type()),
      /*sources=*/ValueRange{vec_2d, vec_2d, vec_1d},
      /*dimension=*/1);
  EXPECT_THAT(
      VerifyOp(lower_rank_dim1),
      StatusIs(_, HasSubstr("Expected all operands to have the same rank.")));

  // inferReturnTypes also rejects empty and mixed-rank operands.
  SmallVector<Type> inferred;
  EXPECT_TRUE(failed(ConcatenateOp::inferReturnTypes(
      builder().getContext(), std::nullopt, ValueRange{}, DictionaryAttr(),
      lower_rank->getPropertiesStorage(), RegionRange{}, inferred)));
  EXPECT_TRUE(failed(ConcatenateOp::inferReturnTypes(
      builder().getContext(), std::nullopt, ValueRange{vec_2d, vec_1d},
      DictionaryAttr(), lower_rank->getPropertiesStorage(), RegionRange{},
      inferred)));
  EXPECT_TRUE(failed(ConcatenateOp::inferReturnTypes(
      builder().getContext(), std::nullopt, ValueRange{vec_2d, vec_2d, vec_1d},
      DictionaryAttr(), lower_rank_dim1->getPropertiesStorage(), RegionRange{},
      inferred)));
  EXPECT_TRUE(failed(ConcatenateOp::inferReturnTypes(
      builder().getContext(), std::nullopt, ValueRange{vec_1d, vec_2d},
      DictionaryAttr(), higher_rank->getPropertiesStorage(), RegionRange{},
      inferred)));
}

TEST_F(TpuOpsVerificationTest, MatmulOpValid) {
  Value lhs_2d = ConstantBF16Vector(/*shape=*/{8, 128}, /*value=*/1.0f);
  Value rhs_2d = ConstantBF16Vector(/*shape=*/{128, 64}, /*value=*/1.0f);
  Value rhs_2d_t = ConstantBF16Vector(/*shape=*/{64, 128}, /*value=*/1.0f);
  Value acc_2d = ConstantF32Vector(/*shape=*/{8, 64}, /*values=*/{0.0f});

  // Explicit dimension_numbers (2D).
  auto dnums_2d = DotDimensionNumbersAttr::get(
      builder().getContext(),
      /*lhs_contracting_dims=*/{1}, /*rhs_contracting_dims=*/{0},
      /*lhs_non_contracting_dims=*/{0}, /*rhs_non_contracting_dims=*/{1},
      /*output_dim_order=*/{0, 0, 1, 1},
      /*lhs_batch_dims=*/{}, /*rhs_batch_dims=*/{});
  EXPECT_THAT(
      VerifyOp(Create<MatmulOp>(acc_2d.getType(), lhs_2d, rhs_2d, acc_2d,
                                /*transpose_lhs=*/false,
                                /*transpose_rhs=*/false,
                                /*precision=*/ContractPrecisionAttr(), dnums_2d,
                                /*transpose_lhs_hint=*/false)),
      absl_testing::IsOk());

  // Explicit dimension_numbers (batched 3D with transposed LHS and RHS).
  Value lhs_3d_t = ConstantBF16Vector(/*shape=*/{4, 128, 8}, /*value=*/1.0f);
  Value rhs_3d_t = ConstantBF16Vector(/*shape=*/{4, 64, 128}, /*value=*/1.0f);
  Value acc_3d = ConstantF32Vector(/*shape=*/{4, 8, 64}, /*values=*/{0.0f});
  auto dnums_3d = DotDimensionNumbersAttr::get(
      builder().getContext(),
      /*lhs_contracting_dims=*/{1}, /*rhs_contracting_dims=*/{2},
      /*lhs_non_contracting_dims=*/{2}, /*rhs_non_contracting_dims=*/{1},
      /*output_dim_order=*/{0, 0, 0, 2, 1, 1},
      /*lhs_batch_dims=*/{0}, /*rhs_batch_dims=*/{0});
  EXPECT_THAT(VerifyOp(Create<MatmulOp>(
                  acc_3d.getType(), lhs_3d_t, rhs_3d_t, acc_3d,
                  /*transpose_lhs=*/false, /*transpose_rhs=*/false,
                  /*precision=*/ContractPrecisionAttr(), dnums_3d,
                  /*transpose_lhs_hint=*/false)),
              absl_testing::IsOk());

  // Legacy path without dimension_numbers (with and without transpose_rhs).
  EXPECT_THAT(VerifyOp(Create<MatmulOp>(
                  acc_2d.getType(), lhs_2d, rhs_2d, acc_2d,
                  /*transpose_lhs=*/false, /*transpose_rhs=*/false,
                  /*precision=*/ContractPrecisionAttr(),
                  /*dimension_numbers=*/DotDimensionNumbersAttr(),
                  /*transpose_lhs_hint=*/false)),
              absl_testing::IsOk());
  EXPECT_THAT(
      VerifyOp(Create<MatmulOp>(acc_2d.getType(), lhs_2d, rhs_2d_t, acc_2d,
                                /*transpose_lhs=*/false, /*transpose_rhs=*/true,
                                /*precision=*/ContractPrecisionAttr(),
                                /*dimension_numbers=*/DotDimensionNumbersAttr(),
                                /*transpose_lhs_hint=*/false)),
      absl_testing::IsOk());
}

TEST_F(TpuOpsVerificationTest, MatmulOpResultShapeMismatch) {
  Value lhs = ConstantBF16Vector(/*shape=*/{256, 256}, /*value=*/1.0f);
  Value rhs = ConstantBF16Vector(/*shape=*/{256, 256}, /*value=*/1.0f);
  Value bad_acc = ConstantF32Vector(/*shape=*/{7, 13}, /*values=*/{0.0f});
  auto dnums_2d = DotDimensionNumbersAttr::get(
      builder().getContext(),
      /*lhs_contracting_dims=*/{1}, /*rhs_contracting_dims=*/{0},
      /*lhs_non_contracting_dims=*/{0}, /*rhs_non_contracting_dims=*/{1},
      /*output_dim_order=*/{0, 0, 1, 1},
      /*lhs_batch_dims=*/{}, /*rhs_batch_dims=*/{});

  // Explicit dimension_numbers: wrong 2D shape.
  EXPECT_THAT(
      VerifyOp(Create<MatmulOp>(bad_acc.getType(), lhs, rhs, bad_acc,
                                /*transpose_lhs=*/false,
                                /*transpose_rhs=*/false,
                                /*precision=*/ContractPrecisionAttr(), dnums_2d,
                                /*transpose_lhs_hint=*/false)),
      StatusIs(_, HasSubstr("matmul result shape [7, 13] does not match "
                            "expected shape [256, 256]")));

  // Explicit dimension_numbers: wrong rank.
  Value bad_rank_acc =
      ConstantF32Vector(/*shape=*/{1, 256, 256}, /*values=*/{0.0f});
  EXPECT_THAT(
      VerifyOp(Create<MatmulOp>(bad_rank_acc.getType(), lhs, rhs, bad_rank_acc,
                                /*transpose_lhs=*/false,
                                /*transpose_rhs=*/false,
                                /*precision=*/ContractPrecisionAttr(), dnums_2d,
                                /*transpose_lhs_hint=*/false)),
      StatusIs(_, HasSubstr("matmul result shape [1, 256, 256] does not match "
                            "expected shape [256, 256]")));

  // Batched dimension_numbers: wrong batch/output shape.
  Value lhs_3d = ConstantBF16Vector(/*shape=*/{4, 8, 128}, /*value=*/1.0f);
  Value rhs_3d = ConstantBF16Vector(/*shape=*/{4, 128, 64}, /*value=*/1.0f);
  Value bad_batch_acc =
      ConstantF32Vector(/*shape=*/{2, 8, 64}, /*values=*/{0.0f});
  auto dnums_3d = DotDimensionNumbersAttr::get(
      builder().getContext(),
      /*lhs_contracting_dims=*/{2}, /*rhs_contracting_dims=*/{1},
      /*lhs_non_contracting_dims=*/{1}, /*rhs_non_contracting_dims=*/{2},
      /*output_dim_order=*/{0, 0, 0, 1, 1, 2},
      /*lhs_batch_dims=*/{0}, /*rhs_batch_dims=*/{0});
  EXPECT_THAT(
      VerifyOp(Create<MatmulOp>(bad_batch_acc.getType(), lhs_3d, rhs_3d,
                                bad_batch_acc, /*transpose_lhs=*/false,
                                /*transpose_rhs=*/false,
                                /*precision=*/ContractPrecisionAttr(), dnums_3d,
                                /*transpose_lhs_hint=*/false)),
      StatusIs(_, HasSubstr("matmul result shape [2, 8, 64] does not match "
                            "expected shape [4, 8, 64]")));

  // Duplicate RHS dimension in dimension_numbers.
  Value acc_256 = ConstantF32Vector(/*shape=*/{256, 256}, /*values=*/{0.0f});
  auto dnums_dup_rhs = DotDimensionNumbersAttr::get(
      builder().getContext(),
      /*lhs_contracting_dims=*/{1}, /*rhs_contracting_dims=*/{0},
      /*lhs_non_contracting_dims=*/{0}, /*rhs_non_contracting_dims=*/{0},
      /*output_dim_order=*/{0, 0, 1, 0},
      /*lhs_batch_dims=*/{}, /*rhs_batch_dims=*/{});
  EXPECT_THAT(
      VerifyOp(Create<MatmulOp>(acc_256.getType(), lhs, rhs, acc_256,
                                /*transpose_lhs=*/false,
                                /*transpose_rhs=*/false,
                                /*precision=*/ContractPrecisionAttr(),
                                dnums_dup_rhs, /*transpose_lhs_hint=*/false)),
      StatusIs(_, HasSubstr("Dim 0 repeats in dimension numbers of rhs")));
}

TEST_F(TpuOpsVerificationTest, AllocaUnionOpVerification) {
  MemRefType vmem_f32 =
      GetMemRefType({16, 128}, builder().getF32Type(), MemorySpace::kVmem);
  MemRefType vmem_bf16 =
      GetMemRefType({8, 128}, builder().getBF16Type(), MemorySpace::kVmem);
  MemRefType vmem_1d = GetMemRefType({256}, i32(), MemorySpace::kVmem);
  MemRefType smem_i32 = GetMemRefType({4}, i32(), MemorySpace::kSmem);

  auto smem_space =
      MemorySpaceAttr::get(builder().getContext(), MemorySpace::kSmem);
  EXPECT_THAT(
      VerifyOp(Create<AllocaUnionOp>(TypeRange{vmem_f32, vmem_bf16, vmem_1d},
                                     ArrayRef<int32_t>{1, 2})),
      absl_testing::IsOk());
  EXPECT_THAT(
      VerifyOp(Create<AllocaUnionOp>(
          TypeRange{smem_i32,
                    MemRefType::get({4}, i32(),
                                    TiledLayoutAttr::get(builder().getContext(),
                                                         {xla::Tile({1})}, {1}),
                                    smem_space)},
          ArrayRef<int32_t>{1, 1})),
      absl_testing::IsOk());

  EXPECT_THAT(VerifyOp(Create<AllocaUnionOp>(TypeRange{vmem_f32},
                                             ArrayRef<int32_t>{0, 1})),
              StatusIs(_, HasSubstr("size must be positive")));
  EXPECT_THAT(VerifyOp(Create<AllocaUnionOp>(TypeRange{vmem_f32, vmem_bf16},
                                             ArrayRef<int32_t>{3})),
              StatusIs(_, HasSubstr("sum of group_sizes")));
  EXPECT_THAT(VerifyOp(Create<AllocaUnionOp>(
                  TypeRange{GetMemRefType({ShapedType::kDynamic, 128}, i32(),
                                          MemorySpace::kVmem)},
                  ArrayRef<int32_t>{1})),
              StatusIs(_, HasSubstr("must have a static shape")));
  EXPECT_THAT(VerifyOp(Create<AllocaUnionOp>(
                  TypeRange{GetMemRefType(
                      {}, SemaphoreType::get(builder().getContext()),
                      MemorySpace::kVmem)},
                  ArrayRef<int32_t>{1})),
              StatusIs(_, HasSubstr("must have int or float element type")));
  EXPECT_THAT(
      VerifyOp(Create<AllocaUnionOp>(
          TypeRange{MemRefType::get({4}, i32(),
                                    TiledLayoutAttr::get(builder().getContext(),
                                                         {xla::Tile({1})}, {4}),
                                    smem_space)},
          ArrayRef<int32_t>{1})),
      StatusIs(_, HasSubstr("must have contiguous tile strides")));
  EXPECT_THAT(
      VerifyOp(Create<AllocaUnionOp>(
          TypeRange{MemRefType::get(
              {4}, i32(),
              StridedLayoutAttr::get(builder().getContext(), 0, {2}),
              smem_space)},
          ArrayRef<int32_t>{1})),
      StatusIs(_,
               HasSubstr("must have an identity or contiguous tiled layout")));
  EXPECT_THAT(VerifyOp(Create<AllocaUnionOp>(
                  TypeRange{GetMemRefType({8, 128}, i32(), MemorySpace::kHbm)},
                  ArrayRef<int32_t>{1})),
              StatusIs(_, HasSubstr("results must be in vmem or smem")));
  EXPECT_THAT(
      VerifyOp(Create<AllocaUnionOp>(TypeRange{vmem_f32, smem_i32},
                                     ArrayRef<int32_t>{1, 1})),
      StatusIs(_, HasSubstr("all results must share the same memory space")));
}

}  // namespace
}  // namespace mlir::tpu
