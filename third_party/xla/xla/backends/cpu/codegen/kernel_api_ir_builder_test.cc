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

#include "xla/backends/cpu/codegen/kernel_api_ir_builder.h"

#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Casting.h"
#include "xla/backends/cpu/alignment.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::UnorderedElementsAre;

class KernelApiIrBuilderTest : public ::testing::Test {
 public:
  KernelApiIrBuilderTest()
      : module_("KernelApiIrBuilderTest", context_),
        kernel_api_ir_builder_(context_, KernelApiIrBuilder::Options{256}) {}

  absl::StatusOr<KernelApiIrBuilder::KernelPrototype> EmitKernelPrototype(
      absl::string_view name,
      absl::Span<const KernelApiIrBuilder::KernelParameter> arguments,
      absl::Span<const KernelApiIrBuilder::KernelParameter> results,
      absl::string_view module_memory_region_name = "dummy_emitter") {
    return kernel_api_ir_builder_.EmitKernelPrototype(
        module_, name, arguments, results, module_memory_region_name);
  }

  std::string DumpToString() { return llvm_ir::DumpToString(&module_); }

  llvm::Module& module() { return module_; }

 private:
  llvm::LLVMContext context_;
  llvm::Module module_;
  KernelApiIrBuilder kernel_api_ir_builder_;
};

TEST_F(KernelApiIrBuilderTest, BuildKernelPrototype) {
  Shape shape = ShapeUtil::MakeShape(PrimitiveType::F32, {4, 2});

  BufferAllocation alloc(/*index=*/0, /*size=*/1024, /*color=*/0);
  BufferAllocation::Slice arg0(&alloc, /*offset=*/0, /*size=*/256);
  BufferAllocation::Slice arg1(&alloc, /*offset=*/256, /*size=*/256);
  BufferAllocation::Slice res0(&alloc, /*offset=*/512, /*size=*/256);
  BufferAllocation::Slice res1(&alloc, /*offset=*/768, /*size=*/256);

  std::vector<KernelApiIrBuilder::KernelParameter> arguments = {{shape, arg0},
                                                                {shape, arg1}};
  std::vector<KernelApiIrBuilder::KernelParameter> results = {{shape, res0},
                                                              {shape, res1}};

  ASSERT_OK_AND_ASSIGN(KernelApiIrBuilder::KernelPrototype prototype,
                       EmitKernelPrototype("test", arguments, results));
  ASSERT_EQ(prototype.arguments.size(), 2);
  ASSERT_EQ(prototype.results.size(), 2);

  // clang-format off
  ASSERT_TRUE(*RunFileCheck(DumpToString(),
                            absl::StrCat(R"(
    CHECK: define ptr @test(ptr noundef nonnull %[[CALL_FRAME:.+]]) #0 {

    CHECK-NEXT: getelementptr inbounds nuw i8, ptr %[[CALL_FRAME]], i64 24
    CHECK:      load ptr
    CHECK:      getelementptr i8, ptr %{{.+}}, i64 0
    CHECK:      %[[ARG0:.+]] = load ptr, {{.*}}, !dereferenceable ![[DEREF_BYTES:.+]], !align ![[ALIGNMENT:.+]]

    CHECK-NEXT: getelementptr inbounds nuw i8, ptr %[[CALL_FRAME]], i64 24
    CHECK:      load ptr
    CHECK:      getelementptr i8, ptr %{{.+}}, i64 16
    CHECK:      %[[ARG1:.+]] = load ptr, {{.*}}, !dereferenceable ![[DEREF_BYTES]], !align ![[ALIGNMENT]]

    CHECK-NEXT: getelementptr inbounds nuw i8, ptr %[[CALL_FRAME]], i64 24
    CHECK:      load ptr
    CHECK:      getelementptr i8, ptr %{{.+}}, i64 32
    CHECK:      %[[ARG2:.+]] = load ptr, {{.*}}, !dereferenceable ![[DEREF_BYTES]], !align ![[ALIGNMENT]]

    CHECK-NEXT: getelementptr inbounds nuw i8, ptr %[[CALL_FRAME]], i64 24
    CHECK:      load ptr
    CHECK:      getelementptr i8, ptr %{{.+}}, i64 48
    CHECK:      %[[ARG3:.+]] = load ptr, {{.*}}, !dereferenceable ![[DEREF_BYTES]], !align ![[ALIGNMENT]]

    CHECK:      ret ptr null
    CHECK: }

    CHECK: attributes #0 = { uwtable "frame-pointer"="all" "prefer-vector-width"="256" }
    CHECK-DAG: ![[ALIGNMENT]] = !{i64 )", MinAlign(), R"(}
  )")));
  // clang-format on

  // Arguments stay unchanged only while the kernel runs, so nothing may claim
  // they are invariant over the whole program.
  EXPECT_THAT(DumpToString(), Not(HasSubstr("!invariant.load")));

  // Match for dereferenceable metadata in separate check, because depending on
  // the alignment value, it may be the same scope as align, and may be a
  // separate one. It's impossible to match both these cases in one FileCheck.
  ASSERT_TRUE(*RunFileCheck(DumpToString(), R"(
    CHECK:      {{.+}} = load ptr, {{.*}}, !dereferenceable ![[DEREF_BYTES:.+]],
    CHECK: ![[DEREF_BYTES]] = !{i64 32}
  )"));
}

TEST_F(KernelApiIrBuilderTest, AllInvariantBuffers) {
  Shape shape = ShapeUtil::MakeShape(PrimitiveType::F32, {2, 2});

  BufferAllocation alloc(/*index=*/0, /*size=*/64, /*color=*/0);
  BufferAllocation::Slice arg0(&alloc, /*offset=*/0, /*size=*/16);
  BufferAllocation::Slice arg1(&alloc, /*offset=*/16, /*size=*/16);
  BufferAllocation::Slice res0(&alloc, /*offset=*/32, /*size=*/16);

  ASSERT_OK_AND_ASSIGN(
      KernelApiIrBuilder::KernelPrototype prototype,
      EmitKernelPrototype("test", {{shape, arg0}, {shape, arg1}},
                          {{shape, res0}}));

  EXPECT_THAT(prototype.invariant_arguments, UnorderedElementsAre(0, 1));
}

TEST_F(KernelApiIrBuilderTest, InvariantBufferPassedTwice) {
  Shape shape = ShapeUtil::MakeShape(PrimitiveType::F32, {2, 2});

  BufferAllocation alloc(/*index=*/0, /*size=*/64, /*color=*/0);
  BufferAllocation::Slice arg0(&alloc, /*offset=*/0, /*size=*/16);
  BufferAllocation::Slice res0(&alloc, /*offset=*/16, /*size=*/16);

  ASSERT_OK_AND_ASSIGN(
      KernelApiIrBuilder::KernelPrototype prototype,
      EmitKernelPrototype("test", {{shape, arg0}, {shape, arg0}},
                          {{shape, res0}}));

  // Invariant buffers contains indices of both arguments, even though it is the
  // same buffer slice.
  EXPECT_THAT(prototype.invariant_arguments, UnorderedElementsAre(0, 1));
}

TEST_F(KernelApiIrBuilderTest, NoInvariantBuffers) {
  Shape shape = ShapeUtil::MakeShape(PrimitiveType::F32, {2, 2});

  BufferAllocation alloc(/*index=*/0, /*size=*/64, /*color=*/0);
  BufferAllocation::Slice slice(&alloc, /*offset=*/0, /*size=*/16);

  ASSERT_OK_AND_ASSIGN(
      KernelApiIrBuilder::KernelPrototype prototype,
      EmitKernelPrototype("test", {{shape, slice}, {shape, slice}},
                          {{shape, slice}}));

  EXPECT_THAT(prototype.invariant_arguments, IsEmpty());
}

TEST_F(KernelApiIrBuilderTest, MixedBuffers) {
  Shape shape = ShapeUtil::MakeShape(PrimitiveType::F32, {2, 2});

  BufferAllocation alloc(/*index=*/0, /*size=*/64, /*color=*/0);
  BufferAllocation::Slice arg0(&alloc, /*offset=*/0, /*size=*/16);
  BufferAllocation::Slice aliased(&alloc, /*offset=*/16, /*size=*/16);

  ASSERT_OK_AND_ASSIGN(
      KernelApiIrBuilder::KernelPrototype prototype,
      EmitKernelPrototype("test", {{shape, arg0}, {shape, aliased}},
                          {{shape, aliased}}));

  // The first argument is invariant, the second is not because it's aliased to
  // the output.
  EXPECT_THAT(prototype.invariant_arguments, UnorderedElementsAre(0));
}

TEST_F(KernelApiIrBuilderTest, RejectsOverlappingBuffers) {
  Shape shape = ShapeUtil::MakeShape(PrimitiveType::F32, {4, 2});

  BufferAllocation alloc(/*index=*/0, /*size=*/1024, /*color=*/0);
  BufferAllocation::Slice s0(&alloc, /*offset=*/0, /*size=*/256);
  BufferAllocation::Slice s1(&alloc, /*offset=*/128, /*size=*/256);
  BufferAllocation::Slice s2(&alloc, /*offset=*/512, /*size=*/256);

  EXPECT_THAT(EmitKernelPrototype("overlapping_args",
                                  {{shape, s0}, {shape, s1}}, {{shape, s2}}),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Kernel arguments must not overlap")));

  EXPECT_THAT(EmitKernelPrototype("overlapping_results", {{shape, s2}},
                                  {{shape, s0}, {shape, s1}}),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Kernel results must not overlap")));

  EXPECT_THAT(
      EmitKernelPrototype("partial_overlap_arg_result", {{shape, s0}},
                          {{shape, s1}}),
      StatusIs(
          absl::StatusCode::kInternal,
          HasSubstr(
              "Kernel results must not partially overlap with arguments")));
}

TEST_F(KernelApiIrBuilderTest, SetsKernelFunctionAttributes) {
  ASSERT_OK_AND_ASSIGN(KernelApiIrBuilder::KernelPrototype prototype,
                       EmitKernelPrototype("foo", {}, {}));
  llvm::Function* function = prototype.function;
  EXPECT_TRUE(function->hasParamAttribute(0, llvm::Attribute::NoUndef));
  EXPECT_TRUE(function->hasParamAttribute(0, llvm::Attribute::NonNull));
  EXPECT_TRUE(function->hasUWTable());
  EXPECT_EQ(function->getFnAttribute("prefer-vector-width").getValueAsString(),
            "256");
  EXPECT_EQ(function->getFnAttribute("frame-pointer").getValueAsString(),
            "all");
}

TEST_F(KernelApiIrBuilderTest, SetModuleMemoryRegionName) {
  const std::string memory_region_name = "kernel_api_ir_builder_test";
  ASSERT_OK(EmitKernelPrototype("test", {}, {}, memory_region_name));

  llvm::NamedMDNode* memory_region_name_md =
      module().getNamedMetadata(std::string(kMemoryRegionNameMetadataName));
  ASSERT_NE(memory_region_name_md, nullptr);
  ASSERT_GT(memory_region_name_md->getNumOperands(), 0);
  llvm::MDNode* node = memory_region_name_md->getOperand(0);
  ASSERT_NE(node, nullptr);
  ASSERT_GT(node->getNumOperands(), 0);
  llvm::MDString* md_str = llvm::dyn_cast<llvm::MDString>(node->getOperand(0));
  ASSERT_NE(md_str, nullptr);
  llvm::StringRef mem_region_name_str = md_str->getString();

  EXPECT_EQ(mem_region_name_str.str(), memory_region_name);
}

}  // namespace
}  // namespace xla::cpu
