/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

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
#include <type_traits>
#include <utility>
#include <variant>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter_value.h"
#include "xla/mlir/tools/mlir_interpreter/framework/tensor_or_memref.h"

namespace mlir {
namespace interpreter {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::HasSubstr;

llvm::SmallVector<InterpreterValue> ReturnOp(
    llvm::MutableArrayRef<InterpreterValue> args, mlir::Operation*,
    InterpreterState&) {
  return {args.begin(), args.end()};
}

class BeforeOpSpy : public InterpreterListener {
 public:
  void BeforeOp(llvm::ArrayRef<InterpreterValue>, mlir::Operation*) override {
    called_ = true;
  }
  bool called() const { return called_; }

 private:
  bool called_ = false;
};

InterpreterValue MakeTupleValue(llvm::ArrayRef<InterpreterValue> elements) {
  Tuple tuple;
  tuple.values.reserve(elements.size());
  for (const InterpreterValue& elem : elements) {
    tuple.values.push_back(std::make_shared<InterpreterValue>(elem));
  }
  return InterpreterValue{std::move(tuple)};
}

class IndexBitWidthTest : public ::testing::Test {
 protected:
  IndexBitWidthTest() : context_(MLIRContext::Threading::DISABLED) {
    context_.loadDialect<func::FuncDialect>();
  }

  static InterpreterOptions MakeOptions(
      IndexBitWidth width,
      llvm::SmallVector<InterpreterValue> call_results = {},
      int* error_count = nullptr) {
    InterpreterOptions options;
    options.index_bitwidth = width;
    options.error_handler = [error_count](llvm::StringRef) {
      if (error_count != nullptr) {
        ++(*error_count);
      }
    };
    options.op_lookup = [call_results = std::move(call_results)](
                            llvm::StringRef name) -> InterpreterFunction {
      if (name == "func.return") {
        return ReturnOp;
      }
      if (name == "func.call" && !call_results.empty()) {
        return [call_results](llvm::MutableArrayRef<InterpreterValue>,
                              mlir::Operation*,
                              InterpreterState&) { return call_results; };
      }
      return nullptr;
    };
    return options;
  }

  absl::StatusOr<llvm::SmallVector<InterpreterValue>> Run(
      llvm::StringRef mlir_source, llvm::ArrayRef<InterpreterValue> args,
      InterpreterOptions options) {
    OwningOpRef<ModuleOp> module =
        parseSourceString<ModuleOp>(mlir_source, &context_);
    if (!module) {
      return absl::InternalError("failed to parse test MLIR");
    }
    auto entry = module->lookupSymbol<func::FuncOp>("main");
    if (!entry) {
      return absl::InternalError("missing @main");
    }
    SymbolTable symbols(*module);
    return RunInterpreter(symbols, entry, args, std::move(options));
  }

  MLIRContext context_;
};

TEST_F(IndexBitWidthTest, StateHelpersRespectIndexBitWidth) {
  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>("", &context_);
  ASSERT_TRUE(module);
  SymbolTable symbols(*module);
  IndexType index_ty = IndexType::get(&context_);

  InterpreterOptions opts32;
  opts32.index_bitwidth = IndexBitWidth::k32;
  const InterpreterState state32(symbols, std::move(opts32));
  EXPECT_EQ(state32.GetOptions().index_bitwidth, IndexBitWidth::k32);
  EXPECT_EQ(state32.MakeIndex((int64_t{1} << 32) + 7),
            InterpreterValue{int32_t{7}});
  EXPECT_TRUE(state32.DispatchScalarType(index_ty, [](auto dummy) {
    return std::is_same_v<decltype(dummy), int32_t>;
  }));
  EXPECT_TRUE(std::holds_alternative<TensorOrMemref<int32_t>>(
      state32.MakeTensor(index_ty, {3}).storage));

  const InterpreterState state64(symbols, InterpreterOptions{});
  EXPECT_EQ(state64.GetOptions().index_bitwidth, IndexBitWidth::k64);
  EXPECT_EQ(state64.MakeIndex((int64_t{1} << 32) + 7),
            InterpreterValue{(int64_t{1} << 32) + 7});
  EXPECT_TRUE(state64.DispatchScalarType(index_ty, [](auto dummy) {
    return std::is_same_v<decltype(dummy), int64_t>;
  }));
  EXPECT_TRUE(std::holds_alternative<TensorOrMemref<int64_t>>(
      state64.MakeTensor(index_ty, {3}).storage));
}

TEST_F(IndexBitWidthTest, BlockArgMismatchSkipsOpsAndReportsWidthAndOrigin) {
  constexpr llvm::StringRef kIndexIdMlir = R"mlir(
    func.func @main(%arg0: index) -> index {
      func.return %arg0 : index
    }
  )mlir";

  BeforeOpSpy spy;
  InterpreterOptions opts32 = MakeOptions(IndexBitWidth::k32);
  opts32.listener = &spy;
  EXPECT_THAT(
      Run(kIndexIdMlir, {InterpreterValue{int64_t{5}}}, std::move(opts32)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("block argument"), HasSubstr("32-bit scalar"))));
  EXPECT_FALSE(spy.called());

  EXPECT_THAT(
      Run(kIndexIdMlir, {InterpreterValue{int32_t{5}}},
          MakeOptions(IndexBitWidth::k64)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("block argument"), HasSubstr("64-bit scalar"))));
}

TEST_F(IndexBitWidthTest, ScalarOpResultMismatchReportsOpNameAndWidth) {
  constexpr llvm::StringRef kProduceIndexMlir = R"mlir(
    func.func private @produce() -> index
    func.func @main() -> index {
      %0 = func.call @produce() : () -> index
      func.return %0 : index
    }
  )mlir";

  EXPECT_THAT(
      Run(kProduceIndexMlir, {},
          MakeOptions(IndexBitWidth::k32, {InterpreterValue{int64_t{9}}})),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("func.call"), HasSubstr("32-bit scalar"))));

  EXPECT_THAT(
      Run(kProduceIndexMlir, {},
          MakeOptions(IndexBitWidth::k64, {InterpreterValue{int32_t{9}}})),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("func.call"), HasSubstr("64-bit scalar"))));

  EXPECT_THAT(
      Run(kProduceIndexMlir, {},
          MakeOptions(IndexBitWidth::k32, {InterpreterValue{uint32_t{9}}})),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("func.call"), HasSubstr("32-bit scalar"))));

  EXPECT_THAT(
      Run(kProduceIndexMlir, {},
          MakeOptions(IndexBitWidth::k64, {InterpreterValue{uint64_t{9}}})),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("func.call"), HasSubstr("64-bit scalar"))));
  // A Tuple containing a null element passed for a scalar `index` reports an
  // error cleanly without dereferencing nullptr in `ToString()`.
  Tuple null_elem_tuple;
  null_elem_tuple.values.push_back(nullptr);
  null_elem_tuple.values.push_back(
      std::make_shared<InterpreterValue>(int32_t{1}));
  EXPECT_THAT(Run(kProduceIndexMlir, {},
                  MakeOptions(IndexBitWidth::k32,
                              {InterpreterValue{std::move(null_elem_tuple)}})),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("func.call"), HasSubstr("32-bit scalar"),
                             HasSubstr("(<null>, i32: 1)"))));
}

TEST_F(IndexBitWidthTest, ShapedIndexEnforcesWidthUnderK32AndK64) {
  constexpr llvm::StringRef kProduceTensorIndexMlir = R"mlir(
    func.func private @produce() -> tensor<2xindex>
    func.func @main() -> tensor<2xindex> {
      %0 = func.call @produce() : () -> tensor<2xindex>
      func.return %0 : tensor<2xindex>
    }
  )mlir";

  const InterpreterValue tensor64{TensorOrMemref<int64_t>::Empty({2})};
  const InterpreterValue tensor32{TensorOrMemref<int32_t>::Empty({2})};

  EXPECT_THAT(Run(kProduceTensorIndexMlir, {},
                  MakeOptions(IndexBitWidth::k32, {tensor64})),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("func.call"),
                             HasSubstr("32-bit tensor/memref"))));
  EXPECT_THAT(Run(kProduceTensorIndexMlir, {},
                  MakeOptions(IndexBitWidth::k32, {tensor32})),
              IsOkAndHolds(ElementsAre(Eq(tensor32))));

  EXPECT_THAT(Run(kProduceTensorIndexMlir, {},
                  MakeOptions(IndexBitWidth::k64, {tensor32})),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("func.call"),
                             HasSubstr("64-bit tensor/memref"))));
  EXPECT_THAT(Run(kProduceTensorIndexMlir, {},
                  MakeOptions(IndexBitWidth::k64, {tensor64})),
              IsOkAndHolds(ElementsAre(Eq(tensor64))));
}

TEST_F(IndexBitWidthTest, NestedShapedIndexEnforcesStorageWidth) {
  constexpr llvm::StringRef kNestedMemrefMlir = R"mlir(
    func.func @main(%m: memref<2xvector<4xindex>>) -> memref<2xvector<4xindex>> {
      func.return %m : memref<2xvector<4xindex>>
    }
  )mlir";
  const InterpreterValue memref32{TensorOrMemref<int32_t>::Empty({2, 4})};
  const InterpreterValue memref64{TensorOrMemref<int64_t>::Empty({2, 4})};

  EXPECT_THAT(
      Run(kNestedMemrefMlir, {memref64}, MakeOptions(IndexBitWidth::k32)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("block argument"),
                     HasSubstr("32-bit tensor/memref"))));
  EXPECT_THAT(
      Run(kNestedMemrefMlir, {memref32}, MakeOptions(IndexBitWidth::k32)),
      IsOkAndHolds(ElementsAre(Eq(memref32))));

  EXPECT_THAT(
      Run(kNestedMemrefMlir, {memref32}, MakeOptions(IndexBitWidth::k64)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("block argument"),
                     HasSubstr("64-bit tensor/memref"))));
  EXPECT_THAT(
      Run(kNestedMemrefMlir, {memref64}, MakeOptions(IndexBitWidth::k64)),
      IsOkAndHolds(ElementsAre(Eq(memref64))));
}

TEST_F(IndexBitWidthTest, TupleContainingIndexEnforcesStorageWidth) {
  constexpr llvm::StringRef kTupleMlir = R"mlir(
    func.func private @produce() -> tuple<i32, index, tensor<2xindex>>
    func.func @main() -> tuple<i32, index, tensor<2xindex>> {
      %0 = func.call @produce() : () -> tuple<i32, index, tensor<2xindex>>
      func.return %0 : tuple<i32, index, tensor<2xindex>>
    }
  )mlir";

  const InterpreterValue tensor32{TensorOrMemref<int32_t>::Empty({2})};
  const InterpreterValue tensor64{TensorOrMemref<int64_t>::Empty({2})};

  const InterpreterValue valid_k32 = MakeTupleValue(
      {InterpreterValue{int32_t{1}}, InterpreterValue{int32_t{2}}, tensor32});
  const InterpreterValue bad_scalar_k32 = MakeTupleValue(
      {InterpreterValue{int32_t{1}}, InterpreterValue{int64_t{2}}, tensor32});
  const InterpreterValue bad_shaped_k32 = MakeTupleValue(
      {InterpreterValue{int32_t{1}}, InterpreterValue{int32_t{2}}, tensor64});
  const InterpreterValue valid_k64 = MakeTupleValue(
      {InterpreterValue{int32_t{1}}, InterpreterValue{int64_t{2}}, tensor64});

  EXPECT_THAT(Run(kTupleMlir, {}, MakeOptions(IndexBitWidth::k32, {valid_k32})),
              IsOkAndHolds(ElementsAre(Eq(valid_k32))));

  EXPECT_THAT(
      Run(kTupleMlir, {}, MakeOptions(IndexBitWidth::k32, {bad_scalar_k32})),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("func.call"), HasSubstr("32-bit scalar"))));

  EXPECT_THAT(
      Run(kTupleMlir, {}, MakeOptions(IndexBitWidth::k32, {bad_shaped_k32})),
      StatusIs(
          absl::StatusCode::kInternal,
          AllOf(HasSubstr("func.call"), HasSubstr("32-bit tensor/memref"))));

  EXPECT_THAT(Run(kTupleMlir, {}, MakeOptions(IndexBitWidth::k64, {valid_k64})),
              IsOkAndHolds(ElementsAre(Eq(valid_k64))));
  EXPECT_THAT(
      Run(kTupleMlir, {}, MakeOptions(IndexBitWidth::k64, {valid_k32})),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("func.call"), HasSubstr("64-bit scalar"))));
}

TEST_F(IndexBitWidthTest, TupleContainingIndexRejectsMalformedTuples) {
  constexpr llvm::StringRef kIndexTupleMlir = R"mlir(
    func.func private @produce() -> tuple<i32, index>
    func.func @main() -> tuple<i32, index> {
      %0 = func.call @produce() : () -> tuple<i32, index>
      func.return %0 : tuple<i32, index>
    }
  )mlir";
  constexpr llvm::StringRef kNestedIndexTupleMlir = R"mlir(
    func.func @main(%arg0: tuple<tuple<index>>) -> tuple<tuple<index>> {
      func.return %arg0 : tuple<tuple<index>>
    }
  )mlir";
  constexpr llvm::StringRef kNonIndexTupleMlir = R"mlir(
    func.func private @produce() -> tuple<i32, i32>
    func.func @main() -> tuple<i32, i32> {
      %0 = func.call @produce() : () -> tuple<i32, i32>
      func.return %0 : tuple<i32, i32>
    }
  )mlir";

  // Non-tuple storage for a tuple containing `index` is rejected.
  EXPECT_THAT(
      Run(kIndexTupleMlir, {},
          MakeOptions(IndexBitWidth::k32, {InterpreterValue{int32_t{7}}})),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("func.call"),
                     HasSubstr("expected tuple of size 2"))));

  // Wrong-arity / empty tuple for a used tuple containing `index` is rejected.
  EXPECT_THAT(Run(kIndexTupleMlir, {},
                  MakeOptions(IndexBitWidth::k32, {InterpreterValue{}})),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("func.call"),
                             HasSubstr("expected tuple of size 2"),
                             HasSubstr("got tuple of size 0"))));

  // Nested tuple containing `index` rejects empty tuple placeholder when used.
  EXPECT_THAT(Run(kNestedIndexTupleMlir, {InterpreterValue{}},
                  MakeOptions(IndexBitWidth::k32)),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("block argument"),
                             HasSubstr("expected tuple of size 1"),
                             HasSubstr("got tuple of size 0"))));

  // Null element in an `index` tuple slot is rejected.
  Tuple null_index_slot;
  null_index_slot.values.push_back(
      std::make_shared<InterpreterValue>(int32_t{1}));
  null_index_slot.values.push_back(nullptr);
  EXPECT_THAT(Run(kIndexTupleMlir, {},
                  MakeOptions(IndexBitWidth::k32,
                              {InterpreterValue{std::move(null_index_slot)}})),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("func.call"),
                             HasSubstr("expected non-null tuple element"))));

  // Null element in a non-`index` slot is ignored while the `index` slot is
  // still validated.
  Tuple null_non_index_slot_ok;
  null_non_index_slot_ok.values.push_back(nullptr);
  null_non_index_slot_ok.values.push_back(
      std::make_shared<InterpreterValue>(int32_t{2}));
  EXPECT_THAT(Run(kIndexTupleMlir, {},
                  MakeOptions(IndexBitWidth::k32,
                              {InterpreterValue{null_non_index_slot_ok}})),
              IsOk());

  Tuple null_non_index_slot_bad;
  null_non_index_slot_bad.values.push_back(nullptr);
  null_non_index_slot_bad.values.push_back(
      std::make_shared<InterpreterValue>(int64_t{2}));
  EXPECT_THAT(
      Run(kIndexTupleMlir, {},
          MakeOptions(IndexBitWidth::k32,
                      {InterpreterValue{null_non_index_slot_bad}})),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("func.call"), HasSubstr("32-bit scalar"))));

  // Tuples that do not contain `index` skip validation on non-tuple, wrong
  // arity, and null elements.
  EXPECT_THAT(
      Run(kNonIndexTupleMlir, {},
          MakeOptions(IndexBitWidth::k32, {InterpreterValue{int32_t{7}}})),
      IsOkAndHolds(ElementsAre(Eq(InterpreterValue{int32_t{7}}))));
  EXPECT_THAT(Run(kNonIndexTupleMlir, {},
                  MakeOptions(IndexBitWidth::k32, {InterpreterValue{}})),
              IsOkAndHolds(ElementsAre(Eq(InterpreterValue{}))));
  Tuple null_non_index_tuple;
  null_non_index_tuple.values.push_back(nullptr);
  null_non_index_tuple.values.push_back(nullptr);
  EXPECT_THAT(Run(kNonIndexTupleMlir, {},
                  MakeOptions(IndexBitWidth::k32,
                              {InterpreterValue{null_non_index_tuple}})),
              IsOk());
}

TEST_F(IndexBitWidthTest, ExemptsOpaqueHandleAndUnusedEmptyTupleBlockArgsOnly) {
  constexpr llvm::StringRef kExemptMlir = R"mlir(
    func.func @main(%m: memref<2xindex>, %um: memref<*xindex>, %unused: index,
                    %unused_tuple: tuple<index>) -> memref<2xindex> {
      func.return %m : memref<2xindex>
    }
  )mlir";
  constexpr llvm::StringRef kUsedIndexMlir = R"mlir(
    func.func @main(%used: index) -> index {
      func.return %used : index
    }
  )mlir";
  constexpr llvm::StringRef kTensorIndexMlir = R"mlir(
    func.func @main(%t: tensor<2xindex>) -> tensor<2xindex> {
      func.return %t : tensor<2xindex>
    }
  )mlir";
  constexpr llvm::StringRef kTupleIndexMlir = R"mlir(
    func.func @main(%t: tuple<index>) -> tuple<index> {
      func.return %t : tuple<index>
    }
  )mlir";
  constexpr llvm::StringRef kUnusedOpResultMlir = R"mlir(
    func.func private @produce() -> index
    func.func @main() {
      %unused = func.call @produce() : () -> index
      func.return
    }
  )mlir";

  EXPECT_THAT(
      Run(kExemptMlir,
          {InterpreterValue{OpaqueHandle{1}}, InterpreterValue{OpaqueHandle{2}},
           InterpreterValue{}, InterpreterValue{}},
          MakeOptions(IndexBitWidth::k32)),
      IsOkAndHolds(ElementsAre(Eq(InterpreterValue{OpaqueHandle{1}}))));

  // A wrong-width value is still rejected for an unused index block argument.
  EXPECT_THAT(
      Run(kExemptMlir,
          {InterpreterValue{OpaqueHandle{1}}, InterpreterValue{OpaqueHandle{2}},
           InterpreterValue{int64_t{5}}, InterpreterValue{}},
          MakeOptions(IndexBitWidth::k32)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("block argument"), HasSubstr("32-bit scalar"))));

  // OpaqueHandle is rejected for non-memref index types.
  EXPECT_THAT(
      Run(kUsedIndexMlir, {InterpreterValue{OpaqueHandle{1}}},
          MakeOptions(IndexBitWidth::k32)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("block argument"), HasSubstr("32-bit scalar"))));
  EXPECT_THAT(Run(kTensorIndexMlir, {InterpreterValue{OpaqueHandle{1}}},
                  MakeOptions(IndexBitWidth::k32)),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("block argument"),
                             HasSubstr("32-bit tensor/memref"))));
  EXPECT_THAT(Run(kTupleIndexMlir, {InterpreterValue{OpaqueHandle{1}}},
                  MakeOptions(IndexBitWidth::k32)),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("block argument"),
                             HasSubstr("expected tuple of size 1"))));

  // An empty Tuple placeholder is rejected when the index block arg has uses.
  EXPECT_THAT(
      Run(kUsedIndexMlir, {InterpreterValue{}},
          MakeOptions(IndexBitWidth::k32)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("block argument"), HasSubstr("32-bit scalar"))));

  // An empty Tuple placeholder is rejected for op results even when unused.
  EXPECT_THAT(
      Run(kUnusedOpResultMlir, {},
          MakeOptions(IndexBitWidth::k32, {InterpreterValue{}})),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("func.call"), HasSubstr("32-bit scalar"))));
}

TEST_F(IndexBitWidthTest, StopsOnFirstMismatchAndInvokesErrorHandlerOnce) {
  constexpr llvm::StringRef kTwoArgsMlir = R"mlir(
    func.func @main(%a: index, %b: index) -> (index, index) {
      func.return %a, %b : index, index
    }
  )mlir";
  constexpr llvm::StringRef kTwoResultsMlir = R"mlir(
    func.func private @produce() -> (index, index)
    func.func @main() -> (index, index) {
      %0, %1 = func.call @produce() : () -> (index, index)
      func.return %0, %1 : index, index
    }
  )mlir";

  int block_arg_errors = 0;
  EXPECT_THAT(
      Run(kTwoArgsMlir,
          {InterpreterValue{int64_t{1}}, InterpreterValue{int64_t{2}}},
          MakeOptions(IndexBitWidth::k32, /*call_results=*/{},
                      &block_arg_errors)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("block argument"), HasSubstr("32-bit scalar"))));
  EXPECT_EQ(block_arg_errors, 1);

  int op_result_errors = 0;
  EXPECT_THAT(
      Run(kTwoResultsMlir, {},
          MakeOptions(
              IndexBitWidth::k32,
              {InterpreterValue{int64_t{1}}, InterpreterValue{int64_t{2}}},
              &op_result_errors)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("func.call"), HasSubstr("32-bit scalar"))));
  EXPECT_EQ(op_result_errors, 1);
}

}  // namespace
}  // namespace interpreter
}  // namespace mlir
