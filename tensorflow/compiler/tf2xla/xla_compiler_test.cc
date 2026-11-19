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

#include "tensorflow/compiler/tf2xla/xla_compiler.h"

#include <cmath>
#include <complex>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "mlir/IR/MLIRContext.h"  // from @llvm-project
#include "tensorflow/cc/framework/ops.h"
#include "tensorflow/cc/framework/scope.h"
#include "tensorflow/cc/ops/array_ops.h"
#include "tensorflow/cc/ops/const_op.h"
#include "tensorflow/cc/ops/data_flow_ops.h"
#include "tensorflow/cc/ops/function_ops.h"
#include "tensorflow/cc/ops/functional_ops.h"
#include "tensorflow/cc/ops/list_ops.h"
#include "tensorflow/cc/ops/math_ops.h"
#include "tensorflow/cc/ops/resource_variable_ops.h"
#include "tensorflow/cc/ops/standard_ops.h"
#include "tensorflow/compiler/jit/defs.h"
#include "tensorflow/compiler/tf2xla/kernels/xla_call_module_loader.h"
#include "tensorflow/compiler/tf2xla/layout_util.h"
#include "tensorflow/compiler/tf2xla/literal_util.h"
#include "tensorflow/compiler/tf2xla/shape_util.h"
#include "tensorflow/compiler/tf2xla/side_effect_util.h"
#include "tensorflow/compiler/tf2xla/type_util.h"
#include "tensorflow/compiler/tf2xla/xla_helpers.h"
#include "tensorflow/compiler/tf2xla/xla_op_kernel.h"
#include "tensorflow/compiler/tf2xla/xla_op_registry.h"
#include "tensorflow/compiler/tf2xla/xla_resource.h"
#include "xla/array.h"
#include "xla/client/client.h"
#include "xla/client/client_library.h"
#include "xla/client/local_client.h"
#include "xla/debug_options_flags.h"
#include "xla/error_spec.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_util.h"
#include "xla/service/hlo_proto_util.h"
#include "xla/service/service.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"
#include "tensorflow/core/common_runtime/function.h"
#include "tensorflow/core/common_runtime/graph_constructor.h"
#include "tensorflow/core/framework/common_shape_fns.h"
#include "tensorflow/core/framework/fake_input.h"
#include "tensorflow/core/framework/function.h"
#include "tensorflow/core/framework/function.pb.h"
#include "tensorflow/core/framework/function_testlib.h"
#include "tensorflow/core/framework/graph_to_functiondef.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/framework/node_def_util.h"
#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/op_requires.h"
#include "tensorflow/core/framework/resource_base.h"
#include "tensorflow/core/framework/resource_mgr.h"
#include "tensorflow/core/framework/rng_alg.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_testutil.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/graph/algorithm.h"
#include "tensorflow/core/graph/graph.h"
#include "tensorflow/core/graph/node_builder.h"
#include "tensorflow/core/kernels/ops_testutil.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/bfloat16.h"
#include "tensorflow/core/platform/errors.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/platform/types.h"
#include "tensorflow/core/public/version.h"
#include "tensorflow/core/tpu/tpu_defs.h"

namespace tensorflow {

class XlaCompilerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    client_ = xla::ClientLibrary::LocalClientOrDie();

    XlaOpRegistry::RegisterCompilationKernels();

    FunctionDefLibrary flib;
    flib_def_.reset(new FunctionLibraryDefinition(OpRegistry::Global(), flib));
  }

  XlaCompiler::Options DefaultOptions() {
    XlaCompiler::Options options;
    options.device_type = DeviceType(DEVICE_CPU_XLA_JIT);
    options.client = client_;
    options.flib_def = flib_def_.get();
    return options;
  }

  FunctionLibraryDefinition* LocalFlibDef(XlaCompiler* compiler) {
    return compiler->local_flib_def_.get();
  }

  xla::Client* client_;
  std::unique_ptr<FunctionLibraryDefinition> flib_def_;
};

namespace {

// Helper class to test the ability to pass resources through to XLA
// compiled kernels.
class DummyResourceForTest : public ResourceBase {
 public:
  std::string DebugString() const override { return "dummy"; }
  void Increment() { ++value_; }
  int Get() { return value_; }

 private:
  int value_ = 0;
};

class DummyReadResourceOp : public XlaOpKernel {
 public:
  explicit DummyReadResourceOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {}
  void Compile(XlaOpKernelContext* ctx) override {
    ResourceMgr* rm = ctx->op_kernel_context()->resource_manager();
    OP_REQUIRES(ctx, rm, absl::InternalError("No resource manager."));
    DummyResourceForTest* dummy;
    OP_REQUIRES_OK(ctx, rm->Lookup<DummyResourceForTest>(
                            rm->default_container(), "dummy", &dummy));
    dummy->Increment();
    dummy->Unref();

    ctx->SetOutput(0, ctx->Input(0));
    ctx->SetOutput(1, ctx->Input(0));
  }
};

class DummyReadResourceCC {
 public:
  DummyReadResourceCC(const Scope& scope, const Input& value) {
    if (!scope.ok()) return;
    auto _value = ops::AsNodeOut(scope, value);
    if (!scope.ok()) return;
    Node* ret;
    const auto unique_name = scope.GetUniqueNameForOp("DummyReadResource");
    auto builder = NodeBuilder(unique_name, "DummyReadResource").Input(_value);
    scope.UpdateBuilder(&builder);
    scope.UpdateStatus(builder.Finalize(scope.graph(), &ret));
    if (!scope.ok()) return;
    scope.UpdateStatus(scope.DoShapeInference(ret));
    if (!scope.ok()) return;
    this->output1_ = Output(ret, 0);
    this->output2_ = Output(ret, 1);
  }

  Output output1_;
  Output output2_;
};

REGISTER_OP("DummyReadResource")
    .Input("input: int32")
    .Output("output1: int32")
    .Output("output2: int32")
    .SetShapeFn(shape_inference::UnknownShape)
    .Doc(R"doc(
A dummy Op.

input: dummy input.
output1: dummy output.
output2: dummy output.
)doc");

REGISTER_XLA_OP(Name("DummyReadResource"), DummyReadResourceOp);

// DummyDuplicateOp is present purely to test multiple REGISTER_XLA_OP calls
// on the same Op name below.
class DummyDuplicateOp : public XlaOpKernel {
 public:
  explicit DummyDuplicateOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {}
  void Compile(XlaOpKernelContext* ctx) override {
    ctx->SetOutput(0, ctx->Input(0));
  }
};

REGISTER_OP("DummyDuplicateOp")
    .Input("input: int32")
    .Output("output: int32")
    .Doc(R"doc(
A dummy Op.

input: dummy input.
output: dummy output.
)doc");

REGISTER_XLA_OP(Name("DummyDuplicateOp").Device(DEVICE_CPU_XLA_JIT),
                DummyDuplicateOp);
REGISTER_XLA_OP(Name("DummyDuplicateOp").Device(DEVICE_GPU_XLA_JIT),
                DummyDuplicateOp);

// Tests compilation and execution of an empty graph.
TEST_F(XlaCompilerTest, EmptyReturnValues) {
  XlaCompiler compiler(DefaultOptions());

  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "add",
                                     std::move(graph),
                                     /*args=*/{}, &result));

  TF_ASSERT_OK(client_->Execute(*result.computation, {}).status());
}

// Tests compilation and execution of a graph that adds two tensors.
TEST_F(XlaCompilerTest, Simple) {
  // Builds a graph that adds two Tensors.
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto a = ops::_Arg(scope.WithOpName("A"), DT_INT32, 0);
  auto b = ops::_Arg(scope.WithOpName("B"), DT_INT32, 1);
  auto c = ops::Add(scope.WithOpName("C"), a, b);
  auto d = ops::_Retval(scope.WithOpName("D"), c, 0);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(2);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2});
  args[1].kind = XlaCompiler::Argument::kParameter;
  args[1].type = DT_INT32;
  args[1].shape = TensorShape({2});

  // Compiles the graph.
  XlaCompiler compiler(DefaultOptions());

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "add",
                                     std::move(graph), args, &result));

  // Tests that the generated computation works.
  xla::Literal param0_literal = xla::LiteralUtil::CreateR1<int32_t>({7, 42});
  xla::Literal param1_literal = xla::LiteralUtil::CreateR1<int32_t>({-3, 101});
  std::unique_ptr<xla::GlobalData> param0_data =
      client_->TransferToServer(param0_literal).value();
  std::unique_ptr<xla::GlobalData> param1_data =
      client_->TransferToServer(param1_literal).value();

  std::unique_ptr<xla::GlobalData> actual =
      client_
          ->Execute(*result.computation, {param0_data.get(), param1_data.get()})
          .value();
  xla::Literal actual_literal = client_->Transfer(*actual).value();

  xla::Literal expected0 = xla::LiteralUtil::CreateR1<int32_t>({4, 143});
  xla::Literal expected_literal = xla::LiteralUtil::MakeTuple({&expected0});
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(expected_literal, actual_literal));
}

absl::StatusOr<std::unique_ptr<xla::HloModule>> LoadModuleFromHloProto(
    const xla::HloModuleProto& module_proto) {
  TF_ASSIGN_OR_RETURN(auto module_config,
                      xla::HloModule::CreateModuleConfigFromProto(
                          module_proto, xla::GetDebugOptionsFromFlags()));
  return xla::CreateModuleFromProto(module_proto, module_config);
}

// Tests compilation and execution of a graph that adds two tensors with dynamic
// shape parameters.
TEST_F(XlaCompilerTest, SimpleDynamicShapeParameter) {
  // Builds a graph that adds two Tensors.
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto a = ops::_Arg(scope.WithOpName("A"), DT_INT32, 0);
  auto b = ops::_Arg(scope.WithOpName("B"), DT_INT32, 1);
  auto c = ops::Add(scope.WithOpName("C"), a, b);
  auto d = ops::_Retval(scope.WithOpName("D"), c, 0);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(2);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape =
      xla::ShapeUtil::MakeShape(/*element_type=*/xla::S32, /*dimensions=*/{2},
                                /*dynamic_dimensions=*/{true});
  args[1].kind = XlaCompiler::Argument::kParameter;
  args[1].type = DT_INT32;
  args[1].shape = TensorShape(/*dim_sizes=*/{2});

  // Compiles the graph.
  XlaCompiler compiler(DefaultOptions());

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "add",
                                     std::move(graph), args, &result));

  auto hlo = result.computation->proto();
  TF_ASSERT_OK_AND_ASSIGN(auto module, LoadModuleFromHloProto(hlo));
  EXPECT_EQ(module->computation_count(), 1);
  EXPECT_TRUE((*module->computations().begin())
                  ->parameter_instruction(0)
                  ->shape()
                  .is_dynamic());
}

// Tests compilation of a graph where the _Retval node is not necessarily last
// amongst the graph nodes in construction order, and always_return_tuple is
// false. Regression test for bug where the wrong value was returned.
TEST_F(XlaCompilerTest, OutOfOrderGraph) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto a = ops::_Arg(scope.WithOpName("A"), DT_INT32, 0);
  auto b = ops::_Arg(scope.WithOpName("B"), DT_INT32, 1);
  // The _Retval node is not last in construction order.
  auto d = ops::_Retval(scope.WithOpName("D"), a, 0);
  auto c = ops::Add(scope.WithOpName("C"), a, b);

  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(2);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2});
  args[1].kind = XlaCompiler::Argument::kParameter;
  args[1].type = DT_INT32;
  args[1].shape = TensorShape({2});

  // Compiles the graph.
  XlaCompiler compiler(DefaultOptions());

  XlaCompiler::CompileOptions compile_options;
  compile_options.always_return_tuple = false;
  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(compile_options, "add", std::move(graph),
                                     args, &result));

  // Tests that the generated computation works.
  xla::Literal param0_literal = xla::LiteralUtil::CreateR1<int32_t>({7, 42});
  xla::Literal param1_literal = xla::LiteralUtil::CreateR1<int32_t>({-3, 101});
  std::unique_ptr<xla::GlobalData> param0_data =
      client_->TransferToServer(param0_literal).value();
  std::unique_ptr<xla::GlobalData> param1_data =
      client_->TransferToServer(param1_literal).value();

  std::unique_ptr<xla::GlobalData> actual =
      client_
          ->Execute(*result.computation, {param0_data.get(), param1_data.get()})
          .value();
  xla::Literal actual_literal = client_->Transfer(*actual).value();

  EXPECT_TRUE(xla::LiteralTestUtil::Equal(param0_literal, actual_literal));
}

// Tests that the compiler can correctly propagate the layout assigned by
// shape_representation_fn_ to resource returns that have not been written to.
TEST_F(XlaCompilerTest, HonorShapeRepresentationFnForUnwrittenResource) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto var = ops::_Arg(scope.WithOpName("V"), DT_RESOURCE, 0);
  auto d = ops::_Retval(scope.WithOpName("D"), var, 0);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kResource;
  args[0].resource_kind = XlaResource::kVariable;
  args[0].initialized = true;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2, 3});

  auto options = DefaultOptions();
  XlaShapeLayoutHelpers::ShapeDeterminationFns shape_determination_fns;
  shape_determination_fns.shape_representation_fn =
      [](const TensorShape& shape, DataType dt, bool use_fast_memory,
         XlaLayoutPreference layout_preference) -> absl::StatusOr<xla::Shape> {
    xla::Shape xla_shape;
    TF_RETURN_IF_ERROR(TensorShapeToXLAShape(dt, shape, &xla_shape));
    *xla_shape.mutable_layout() = xla::LayoutUtil::MakeLayout({0, 1});
    return xla_shape;
  };
  options.shape_determination_fns = shape_determination_fns;
  // Compiles the graph.
  XlaCompiler compiler(options);

  XlaCompiler::CompilationResult result;
  XlaCompiler::CompileOptions compile_options;
  compile_options.return_updated_values_for_all_resources = true;
  TF_ASSERT_OK(compiler.CompileGraph(compile_options, "add", std::move(graph),
                                     args, &result));
  xla::Shape transposed =
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::S32, {2, 3}, {0, 1});
  // Check that the return shapes are correctly tranposed.
  EXPECT_EQ(result.xla_output_shape,
            xla::ShapeUtil::MakeTupleShape({transposed}));
}

// Tests that the compiler can correctly propagate fast mem attribute for input
// resource variable.
TEST_F(XlaCompilerTest, HonorShapeRepresentationFnForFastMemVar) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto var = ops::_Arg(scope.WithOpName("V"), DT_RESOURCE, 0);
  auto d = ops::_Retval(scope.WithOpName("D"), var, 0);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kResource;
  args[0].resource_kind = XlaResource::kVariable;
  args[0].initialized = true;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2, 3});
  args[0].fast_mem = true;

  auto options = DefaultOptions();
  int fast_mem_arg_count = 0;
  XlaShapeLayoutHelpers::ShapeDeterminationFns shape_determination_fns;
  shape_determination_fns.shape_representation_fn =
      [&fast_mem_arg_count](
          const TensorShape& shape, DataType dt, bool use_fast_memory,
          XlaLayoutPreference layout_preference) -> absl::StatusOr<xla::Shape> {
    xla::Shape xla_shape;
    TF_RETURN_IF_ERROR(TensorShapeToXLAShape(dt, shape, &xla_shape));
    *xla_shape.mutable_layout() = xla::LayoutUtil::MakeLayout({0, 1});
    if (use_fast_memory) {
      fast_mem_arg_count++;
    }
    return xla_shape;
  };
  options.shape_determination_fns = shape_determination_fns;
  // Compiles the graph.
  XlaCompiler compiler(options);

  XlaCompiler::CompilationResult result;
  XlaCompiler::CompileOptions compile_options;
  compile_options.return_updated_values_for_all_resources = true;
  TF_ASSERT_OK(compiler.CompileGraph(compile_options, "add", std::move(graph),
                                     args, &result));
  // Count 2: one for argument, one for the return value.
  EXPECT_EQ(fast_mem_arg_count, 2);
}

// Tests that the compiler can correctly propagate the layout assigned by
// shape_representation_fn_ to return types.
TEST_F(XlaCompilerTest, HonorShapeRepresentationFnForRetVal) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto a = ops::_Arg(scope.WithOpName("A"), DT_INT32, 0);
  auto var = ops::_Arg(scope.WithOpName("V"), DT_RESOURCE, 1);
  // Adds an identity op around the resource to make sure identity ops propagate
  // resources correctly.
  auto identity = ops::Identity(scope.WithOpName("VIdentity"), var);
  auto write = ops::AssignAddVariableOp(scope, identity, a);
  auto read = ops::ReadVariableOp(
      scope.WithControlDependencies(std::vector<Operation>{write}), var,
      DT_INT32);
  auto read_plus_one = ops::Add(scope, read, ops::Const<int32_t>(scope, 1));
  auto d = ops::_Retval(scope.WithOpName("D"), read_plus_one, 0);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(2);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2, 3});
  args[1].kind = XlaCompiler::Argument::kResource;
  args[1].resource_kind = XlaResource::kVariable;
  args[1].initialized = true;
  args[1].type = DT_INT32;
  args[1].shape = TensorShape({2, 3});

  auto options = DefaultOptions();
  XlaShapeLayoutHelpers::ShapeDeterminationFns shape_determination_fns;
  shape_determination_fns.shape_representation_fn =
      [](const TensorShape& shape, DataType dt, bool use_fast_memory,
         XlaLayoutPreference layout_preference) -> absl::StatusOr<xla::Shape> {
    xla::Shape xla_shape;
    TF_RETURN_IF_ERROR(TensorShapeToXLAShape(dt, shape, &xla_shape));
    *xla_shape.mutable_layout() = xla::LayoutUtil::MakeLayout({0, 1});
    return xla_shape;
  };
  options.shape_determination_fns = shape_determination_fns;
  // Compiles the graph.
  XlaCompiler compiler(options);

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "add",
                                     std::move(graph), args, &result));
  xla::Shape transposed =
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::S32, {2, 3}, {0, 1});
  // Check that the return shapes are correctly tranposed.
  EXPECT_EQ(result.xla_output_shape,
            xla::ShapeUtil::MakeTupleShape({transposed, transposed}));
  EXPECT_EQ(result.computation->GetProgramShape().value().result(),
            xla::ShapeUtil::MakeTupleShape({transposed, transposed}));
}

// The layout of resource variable shouldn't change after transpose
TEST_F(XlaCompilerTest, TransposeVariables) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto a = ops::_Arg(scope.WithOpName("A"), DT_INT32, 0);
  auto var = ops::_Arg(scope.WithOpName("V"), DT_RESOURCE, 1);
  // Adds an identity op around the resource to make sure identity ops propagate
  // resources correctly.
  auto identity = ops::Identity(scope.WithOpName("VIdentity"), var);
  auto write = ops::AssignAddVariableOp(scope, identity, a);
  auto read = ops::ReadVariableOp(
      scope.WithControlDependencies(std::vector<Operation>{write}), var,
      DT_INT32);
  auto transposed_read = ops::Transpose(scope, read, {1, 0});
  auto reshape = ops::Reshape(scope, transposed_read, {2, 3});
  auto d = ops::_Retval(scope.WithOpName("D"), reshape, 0);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(2);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2, 3});
  args[1].kind = XlaCompiler::Argument::kResource;
  args[1].resource_kind = XlaResource::kVariable;
  args[1].initialized = true;
  args[1].type = DT_INT32;
  args[1].shape = TensorShape({2, 3});
  // Compiles the graph.
  XlaCompiler compiler(DefaultOptions());

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "transpose",
                                     std::move(graph), args, &result));
  xla::Shape transposed =
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::S32, {2, 3}, {1, 0});
  // Check that the return shapes are correctly tranposed.
  EXPECT_EQ(result.xla_output_shape,
            xla::ShapeUtil::MakeTupleShape({transposed, transposed}));
}

// Unranked fake param returns a 0 shaped tensor.
TEST_F(XlaCompilerTest, UnrankedFakeParam) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  PartialTensorShape shape;
  auto a = ops::FakeParam(scope, DT_INT32, shape);
  auto ret = ops::_Retval(scope.WithOpName("D"), a, 0);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Compiles the graph.
  XlaCompiler compiler(DefaultOptions());

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "compile",
                                     std::move(graph), {}, &result));
  // Check that the return shapes are correctly tranposed.
  EXPECT_EQ(result.xla_output_shape,
            xla::ShapeUtil::MakeTupleShape(
                {xla::ShapeUtil::MakeShape(xla::S32, {0})}));
}

// Tests that the compiler doesn't reorder the parameters.
TEST_F(XlaCompilerTest, MixedOrderArguments) {
  for (bool swap_order : {false, true}) {
    Scope scope = Scope::NewRootScope().ExitOnError();
    auto var =
        ops::_Arg(scope.WithOpName("V"), DT_RESOURCE, swap_order ? 0 : 1);
    auto a = ops::_Arg(scope.WithOpName("A"), DT_INT32, swap_order ? 1 : 0);
    // Adds an identity op around the resource to make sure identity ops
    // propagate resources correctly.
    auto identity = ops::Identity(scope.WithOpName("VIdentity"), var);
    auto write = ops::AssignAddVariableOp(scope, identity, a);
    auto read = ops::ReadVariableOp(
        scope.WithControlDependencies(std::vector<Operation>{write}), var,
        DT_INT32);
    auto read_plus_one = ops::Add(scope, read, ops::Const<int32_t>(scope, 1));
    auto d = ops::_Retval(scope.WithOpName("D"), read_plus_one, 0);
    std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
    TF_ASSERT_OK(scope.ToGraph(graph.get()));

    // Builds a description of the arguments.
    std::vector<XlaCompiler::Argument> args(2);
    args[0].kind = XlaCompiler::Argument::kParameter;
    args[0].type = DT_INT32;
    args[0].shape = TensorShape({2});
    args[1].kind = XlaCompiler::Argument::kResource;
    args[1].resource_kind = XlaResource::kVariable;
    args[1].initialized = true;
    args[1].type = DT_INT32;
    args[1].shape = TensorShape({2});

    if (swap_order) {
      // Even after swapping arguments, the compiler should maintain the new
      // ordering of parameters.
      std::swap(args[0], args[1]);
    }
    // Compiles the graph.
    XlaCompiler compiler(DefaultOptions());

    XlaCompiler::CompileOptions compile_options;
    compile_options.always_return_tuple = false;
    XlaCompiler::CompilationResult result;
    TF_ASSERT_OK(compiler.CompileGraph(compile_options, "add", std::move(graph),
                                       args, &result));

    EXPECT_THAT(result.input_mapping, ::testing::ElementsAre(0, 1));
  }
}

TEST_F(XlaCompilerTest, HasSaneErrorOnNonCompileTimeConstantInputToReshape) {
  // Builds a graph that adds reshapes a tensor, but with the shape not
  // statically known.
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto a = ops::_Arg(scope.WithOpName("A"), DT_INT32, 0);
  auto b = ops::_Arg(scope.WithOpName("B"), DT_INT32, 1);
  auto c = ops::Reshape(scope.WithOpName("C"), a, b);
  auto d = ops::_Retval(scope.WithOpName("D"), c, 0);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(2);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2});
  args[1].kind = XlaCompiler::Argument::kParameter;
  args[1].type = DT_INT32;
  args[1].shape = TensorShape({2});

  // Compiles the graph.
  XlaCompiler compiler(DefaultOptions());

  XlaCompiler::CompilationResult result;
  absl::Status status =
      compiler.CompileGraph(XlaCompiler::CompileOptions(), "reshape",
                            std::move(graph), args, &result);
  EXPECT_FALSE(status.ok());
  EXPECT_TRUE(absl::StrContains(status.message(), "depends on a parameter"))
      << status.message();
  EXPECT_TRUE(absl::StrContains(status.message(), "{{node C}}"))
      << status.message();
  EXPECT_TRUE(
      absl::StrContains(status.message(), "must be a compile-time constant"))
      << status.message();
}

// Tests handling of compile-time constant outputs.
TEST_F(XlaCompilerTest, ConstantOutputs) {
  // Builds a graph with one compile-time constant output and one data-dependent
  // output, i.e.,
  // func(a) { b=7; c=-a; return b, c; }
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto a = ops::_Arg(scope.WithOpName("A"), DT_INT32, 0);
  auto b = ops::Const<int32_t>(scope.WithOpName("B"), 7);
  auto c = ops::Neg(scope.WithOpName("C"), a);
  auto d = ops::_Retval(scope.WithOpName("D"), b, 0);
  auto e = ops::_Retval(scope.WithOpName("E"), c, 1);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2});

  XlaCompiler::Options options = DefaultOptions();
  XlaCompiler compiler(options);

  {
    std::unique_ptr<Graph> graph_copy(new Graph(OpRegistry::Global()));
    CopyGraph(*graph, graph_copy.get());

    XlaCompiler::CompileOptions compile_options;
    XlaCompiler::CompilationResult result;
    TF_ASSERT_OK(compiler.CompileGraph(compile_options, "constants",
                                       std::move(graph_copy), args, &result));

    ASSERT_EQ(2, result.outputs.size());
    EXPECT_FALSE(result.outputs[0].is_constant);
    EXPECT_FALSE(result.outputs[1].is_constant);

    // Tests that the generated computation works.
    xla::Literal param0_literal = xla::LiteralUtil::CreateR1<int32_t>({7, 42});
    std::unique_ptr<xla::GlobalData> param0_data =
        client_->TransferToServer(param0_literal).value();

    std::unique_ptr<xla::GlobalData> actual =
        client_->Execute(*result.computation, {param0_data.get()}).value();
    xla::Literal actual_literal = client_->Transfer(*actual).value();

    xla::Literal expected0 = xla::LiteralUtil::CreateR0<int32_t>(7);
    xla::Literal expected1 = xla::LiteralUtil::CreateR1<int32_t>({-7, -42});
    xla::Literal expected =
        xla::LiteralUtil::MakeTuple({&expected0, &expected1});
    EXPECT_TRUE(xla::LiteralTestUtil::Equal(expected, actual_literal));
  }
}

TEST_F(XlaCompilerTest, ConstantOutputsOfFunctionalNode) {
  // Define a function with one compile-time constant output and one
  // data-dependent output.
  // @function.Defun(noinline=True)
  // foo(a) {b=7; return b, a; }
  const Tensor seven = test::AsScalar<int>(7);
  FunctionDef fdef = FunctionDefHelper::Create(
      "foo", {"a_0:int32"}, {"const:int32", "a:int32"}, {},
      {
          {{"Const"}, "Const", {}, {{"dtype", DT_INT32}, {"value", seven}}},
      },
      {{"a", "a_0"}, {"const", "Const:output:0"}});
  (*fdef.mutable_attr())["_noinline"].set_b(true);
  FunctionDefLibrary fdef_lib;
  *(fdef_lib.add_function()) = fdef;
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  {
    Scope scope = Scope::NewRootScope().ExitOnError();
    TF_EXPECT_OK(scope.graph()->AddFunctionLibrary(fdef_lib));
    auto arg = ops::_Arg(scope.WithOpName("input_arg"), DT_INT32, 0);
    NodeDef foo;
    foo.set_name("foo");
    foo.set_op("foo");
    *foo.add_input() = "input_arg";
    absl::Status status;
    scope.graph()->AddNode(foo, &status);
    TF_ASSERT_OK(status);
    NodeDef retval_1;
    retval_1.set_name("retval_0");
    retval_1.set_op(FunctionLibraryDefinition::kRetOp);
    *retval_1.add_input() = "foo";
    (*retval_1.mutable_attr())["T"].set_type(DT_INT32);
    (*retval_1.mutable_attr())["index"].set_i(0);
    scope.graph()->AddNode(retval_1, &status);
    TF_ASSERT_OK(status);
    NodeDef retval_2;
    retval_2.set_name("retval_1");
    retval_2.set_op(FunctionLibraryDefinition::kRetOp);
    *retval_2.add_input() = "foo:1";
    (*retval_2.mutable_attr())["T"].set_type(DT_INT32);
    (*retval_2.mutable_attr())["index"].set_i(1);
    scope.graph()->AddNode(retval_2, &status);
    TF_ASSERT_OK(status);
    TF_ASSERT_OK(scope.ToGraph(graph.get()));
  }

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({1});

  XlaCompiler::Options options = DefaultOptions();
  FunctionLibraryDefinition flib_def(OpRegistry::Global(), fdef_lib);
  options.flib_def = &flib_def;
  XlaCompiler compiler(options);

  XlaCompiler::CompileOptions compile_options;
  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(compile_options, "constants",
                                     std::move(graph), args, &result));

  ASSERT_EQ(2, result.outputs.size());
  EXPECT_FALSE(result.outputs[1].is_constant);
}

// Tests compilation and execution of a graph that adds two tensors.
TEST_F(XlaCompilerTest, ResourceManager) {
  // Builds a graph that calls the dummy resource Op.
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto a = ops::_Arg(scope.WithOpName("A"), DT_INT32, 0);
  auto b = DummyReadResourceCC(scope.WithOpName("B"), a);
  auto c = ops::Add(scope.WithOpName("C"), b.output2_, b.output1_);
  auto d = ops::_Retval(scope.WithOpName("D"), c, 0);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the argument.
  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2});

  DummyResourceForTest* resource = new DummyResourceForTest();

  // Compiles the graph.
  auto options = DefaultOptions();
  std::function<absl::Status(ResourceMgr*)> populate_function =
      [resource](ResourceMgr* rm) {
        resource->Ref();
        return rm->Create(rm->default_container(), "dummy", resource);
      };
  options.populate_resource_manager = &populate_function;
  XlaCompiler compiler(options);

  EXPECT_EQ(0, resource->Get());

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "dummy",
                                     std::move(graph), args, &result));

  EXPECT_EQ(1, resource->Get());

  resource->Unref();
}

// Tests compilation and execution of a graph that adds two tensors.
TEST_F(XlaCompilerTest, DeterministicCompilation) {
  // Builds a graph that contains a node with two output edges. The compiler
  // should always traverse them in the same order.
  const int64_t test_count = 2;

  std::vector<XlaCompiler::CompilationResult> results(test_count);

  for (int64_t i = 0; i < test_count; ++i) {
    Scope scope = Scope::NewRootScope().ExitOnError();
    auto a = ops::_Arg(scope.WithOpName("A"), DT_INT32, 0);
    auto b = ops::Neg(scope.WithOpName("B"), a);
    auto c = ops::Neg(scope.WithOpName("C"), a);
    auto d = ops::Add(scope.WithOpName("D"), b, c);
    auto e = ops::_Retval(scope.WithOpName("E"), d, 0);
    std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
    TF_ASSERT_OK(scope.ToGraph(graph.get()));

    // Builds a description of the argument.
    std::vector<XlaCompiler::Argument> args(1);
    args[0].kind = XlaCompiler::Argument::kParameter;
    args[0].type = DT_INT32;
    args[0].shape = TensorShape({2});

    // Compiles the graph.
    auto options = DefaultOptions();
    XlaCompiler compiler(options);

    TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "dummy",
                                       std::move(graph), args, &results[i]));
  }

  for (int64_t i = 1; i < test_count; ++i) {
    const auto& m1 = results[i - 1].computation->proto();
    const auto& m2 = results[i].computation->proto();
    ASSERT_EQ(m1.computations_size(), m2.computations_size());
    // Check if every hlo computation is the same.
    for (int k = 0; k < m1.computations_size(); k++) {
      const auto& c1 = m1.computations(k);
      const auto& c2 = m2.computations(k);
      ASSERT_EQ(c1.instructions_size(), c2.instructions_size());
      for (int j = 0; j < c1.instructions_size(); j++) {
        auto instr1 = c1.instructions(j);
        auto instr2 = c2.instructions(j);
        instr1.clear_name();
        instr1.clear_id();
        instr1.clear_operand_ids();
        instr2.clear_name();
        instr2.clear_id();
        instr2.clear_operand_ids();
        // The names of instructions were uniquified by the XlaBuilder and the
        // unique ids may be different, the rest of the fields should be
        // identical.
        std::string str1, str2;
        LOG(INFO) << "instr1 = " << instr1.DebugString();
        LOG(INFO) << "instr2 = " << instr2.DebugString();
        instr1.AppendPartialToString(&str1);
        instr2.AppendPartialToString(&str2);
        EXPECT_EQ(str1, str2);
      }
    }
  }
}

// Tests a computation that receives a TensorArray resource as input and
// updates it.
TEST_F(XlaCompilerTest, CanPassTensorArraysToAndFromComputation) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto arg = ops::_Arg(scope.WithOpName("arg"), DT_RESOURCE, 0);
  auto flow = ops::Const<float>(scope, {});
  auto grad1 = ops::TensorArrayGrad(scope, arg, flow, "grad1");
  auto grad2 = ops::TensorArrayGrad(scope, arg, grad1.flow_out, "grad2");
  auto index = ops::Const<int32_t>(scope, 1);
  auto write = ops::TensorArrayWrite(scope, grad1.grad_handle, index, index,
                                     grad2.flow_out);
  auto read = ops::TensorArrayRead(scope, arg, index, write.flow_out, DT_INT32);
  auto retval = ops::_Retval(scope.WithOpName("retval"), read, 0);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kResource;
  args[0].resource_kind = XlaResource::kTensorArray;
  args[0].initialized = true;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({});
  args[0].max_array_size = 2;
  args[0].tensor_array_gradients = {"grad2"};

  // Compiles the graph.
  XlaCompiler compiler(DefaultOptions());

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "add",
                                     std::move(graph), args, &result));

  ASSERT_EQ(1, result.resource_updates.size());
  const XlaCompiler::ResourceUpdate& update = result.resource_updates[0];
  EXPECT_EQ(0, update.input_index);
  EXPECT_EQ(DT_INT32, update.type);
  EXPECT_EQ((std::set<std::string>{"grad1", "grad2"}),
            update.tensor_array_gradients_accessed);

  // Tests that the generated computation works.
  xla::Literal input_base = xla::LiteralUtil::CreateR1<int32_t>({7, 42});
  xla::Literal input_grad2 = xla::LiteralUtil::CreateR1<int32_t>({-3, 101});
  xla::Literal input = xla::LiteralUtil::MakeTuple({&input_base, &input_grad2});
  std::unique_ptr<xla::GlobalData> param0_data =
      client_->TransferToServer(input).value();

  std::unique_ptr<xla::GlobalData> actual =
      client_->Execute(*result.computation, {param0_data.get()}).value();
  xla::Literal actual_literal = client_->Transfer(*actual).value();

  xla::Literal output_read = xla::LiteralUtil::CreateR0<int32_t>(42);
  xla::Literal output_base = xla::LiteralUtil::CreateR1<int32_t>({7, 42});
  xla::Literal output_grad1 = xla::LiteralUtil::CreateR1<int32_t>({0, 1});
  xla::Literal output_grad2 = xla::LiteralUtil::CreateR1<int32_t>({-3, 101});
  xla::Literal output_resource =
      xla::LiteralUtil::MakeTuple({&output_base, &output_grad1, &output_grad2});
  xla::Literal expected_literal =
      xla::LiteralUtil::MakeTuple({&output_read, &output_resource});
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(expected_literal, actual_literal));
}

// Tests compilation and execution of a graph that adds two tensors.
TEST_F(XlaCompilerTest, UnwrittenTensorArrayGradientsAreNotComputationOutputs) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto arg = ops::_Arg(scope.WithOpName("arg"), DT_RESOURCE, 0);
  auto flow = ops::Const<float>(scope, {});
  auto grad1 = ops::TensorArrayGrad(scope, arg, flow, "grad1");
  auto index = ops::Const<int32_t>(scope, 1);
  auto read = ops::TensorArrayRead(scope, arg, index, grad1.flow_out, DT_INT32);
  auto retval = ops::_Retval(scope.WithOpName("retval"), read, 0);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kResource;
  args[0].resource_kind = XlaResource::kTensorArray;
  args[0].initialized = true;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({});
  args[0].max_array_size = 2;
  args[0].tensor_array_gradients = {"grad1"};

  // Compiles the graph.
  XlaCompiler compiler(DefaultOptions());

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "add",
                                     std::move(graph), args, &result));

  EXPECT_EQ(0, result.resource_updates.size());
}

// Tests compilation and execution of a graph that adds two tensors.
TEST_F(XlaCompilerTest, NewTensorArrayGradientsAreComputationOutputs) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto arg = ops::_Arg(scope.WithOpName("arg"), DT_RESOURCE, 0);
  auto flow = ops::Const<float>(scope, {});
  auto grad1 = ops::TensorArrayGrad(scope, arg, flow, "grad2");
  auto index = ops::Const<int32_t>(scope, 1);
  auto read = ops::TensorArrayRead(scope, arg, index, grad1.flow_out, DT_INT32);
  auto retval = ops::_Retval(scope.WithOpName("retval"), read, 0);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kResource;
  args[0].resource_kind = XlaResource::kTensorArray;
  args[0].initialized = true;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({});
  args[0].max_array_size = 2;
  args[0].tensor_array_gradients = {"grad1"};

  // Compiles the graph.
  XlaCompiler compiler(DefaultOptions());

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "add",
                                     std::move(graph), args, &result));

  EXPECT_EQ(1, result.resource_updates.size());
}

// Tests CompileFunction with undefined function fails.
TEST_F(XlaCompilerTest, UndefinedFunctionFails) {
  XlaCompiler compiler(DefaultOptions());

  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  XlaCompiler::CompilationResult result;
  NameAttrList name_attr;
  name_attr.set_name("Function_NotDefined_");
  absl::Status status =
      compiler.CompileFunction(XlaCompiler::CompileOptions(), name_attr,
                               /*args=*/{}, &result);
  EXPECT_FALSE(status.ok());
  EXPECT_TRUE(absl::StrContains(status.message(), "is not defined."))
      << status.message();
}

FunctionDef FillFn() {
  return FunctionDefHelper::Define(
      // Name
      "FillFn",
      // Args
      {"x: T", "dims: int32"},
      // Return values
      {"y: T"},
      // Attr def
      {"T: {float, double, int32, int64}"},
      // Nodes
      {{{"y"}, "Fill", {"dims", "x"}, {{"T", "$T"}}}});
}

TEST_F(XlaCompilerTest, FunctionCallWithConstants) {
  // Certain operations in a function, "Fill" for example, requires the
  // operator's argument to be a compile-time constant instead of a parameter.
  // This testcase tests if XlaCompiler can handle such operators inside
  // function calls.
  XlaCompiler compiler(DefaultOptions());

  FunctionDefLibrary flib;
  *flib.add_function() = FillFn();

  TF_ASSERT_OK(flib_def_->AddFunctionDef(FillFn()));

  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));

  Scope scope = Scope::NewRootScope().ExitOnError();
  auto value = ops::Const<int32_t>(scope.WithOpName("value"), 1, {});
  auto shape = ops::Const<int32_t>(scope.WithOpName("shape"), {5}, {1});
  TF_EXPECT_OK(scope.graph()->AddFunctionLibrary(flib));

  NodeDef def;
  TF_ASSERT_OK(NodeDefBuilder("fill", "FillFn", flib_def_.get())
                   .Input(value.name(), 0, DT_INT32)
                   .Input(shape.name(), 1, DT_INT32)
                   .Finalize(&def));
  absl::Status status;
  Node* fill = scope.graph()->AddNode(def, &status);
  TF_ASSERT_OK(status);
  TF_ASSERT_OK(scope.DoShapeInference(fill));
  scope.graph()->AddEdge(value.node(), 0, fill, 0);
  scope.graph()->AddEdge(shape.node(), 0, fill, 1);

  auto retval = ops::_Retval(scope.WithOpName("retval"), Output(fill), 0);

  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the argument.
  std::vector<XlaCompiler::Argument> args;

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "fill",
                                     std::move(graph), args, &result));
}

// Tests CompileFunction with a local function lookup failing, fails with
// informative error about both lookups.
TEST_F(XlaCompilerTest, LocalFunctionWithWrongArgumentsFail) {
  XlaCompiler compiler(DefaultOptions());

  auto local_flib_def = LocalFlibDef(&compiler);
  TF_ASSERT_OK(local_flib_def->AddFunctionDef(test::function::XTimesTwo()));

  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  XlaCompiler::CompilationResult result;
  NameAttrList name_attr;
  name_attr.set_name("XTimesTwo");
  absl::Status status =
      compiler.CompileFunction(XlaCompiler::CompileOptions(), name_attr,
                               /*args=*/{}, &result);

  ASSERT_FALSE(status.ok());
  // Flib lookup failure.
  EXPECT_TRUE(absl::StrContains(status.message(), "is not defined."))
      << status.message();
  // Local flib lookup failure.
  EXPECT_TRUE(absl::StrContains(status.message(), "Attr T is not found"))
      << status.message();
}

FunctionDef SliceFn() {
  return FunctionDefHelper::Define(
      // Name
      "SliceFn",
      // Args
      {"x: T", "begin: Index", "size: Index"},
      // Return values
      {"y: T"},
      // Attr def
      {"T: {float, double, int32, int64}", "Index: {int32,int64}"},
      // Nodes
      {{{"y"},
        "Slice",
        {"x", "begin", "size"},
        {{"T", "$T"}, {"Index", "$Index"}}}});
}

TEST_F(XlaCompilerTest, SliceWithDynamicBegins) {
  // Certain operations in a function, "Slice" for example, support both dynamic
  // inputs and static inputs. This test checks that dynamic inputs can also
  // be supported in a function call.
  XlaCompiler compiler(DefaultOptions());

  FunctionDefLibrary flib;
  *flib.add_function() = SliceFn();

  TF_ASSERT_OK(flib_def_->AddFunctionDef(SliceFn()));

  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));

  Scope scope = Scope::NewRootScope().ExitOnError();
  auto value = ops::Const<int32_t>(scope.WithOpName("shape"), {5}, {1});
  auto begin = ops::_Arg(scope.WithOpName("arg"), DT_INT32, 0);
  auto size = ops::Const<int32_t>(scope.WithOpName("value"), {1}, {1});

  TF_EXPECT_OK(scope.graph()->AddFunctionLibrary(flib));

  NodeDef def;
  TF_ASSERT_OK(NodeDefBuilder("slice", "SliceFn", flib_def_.get())
                   .Input(value.name(), 0, DT_INT32)
                   .Input(begin.node()->name(), 1, DT_INT32)
                   .Input(size.name(), 2, DT_INT32)
                   .Finalize(&def));
  absl::Status status;
  Node* slice = scope.graph()->AddNode(def, &status);
  TF_ASSERT_OK(status);
  TF_ASSERT_OK(scope.DoShapeInference(slice));
  scope.graph()->AddEdge(value.node(), 0, slice, 0);
  scope.graph()->AddEdge(begin.node(), 0, slice, 1);
  scope.graph()->AddEdge(size.node(), 0, slice, 2);

  auto retval = ops::_Retval(scope.WithOpName("retval"), Output(slice), 0);

  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the argument.
  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({1});

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "slice",
                                     std::move(graph), args, &result));
}

void RunAndCheckVariablesComputation(
    xla::Client* client, const XlaCompiler::CompilationResult& result) {
  xla::Literal param0_literal = xla::LiteralUtil::CreateR1<int32_t>({7, 42});
  xla::Literal param1_literal = xla::LiteralUtil::CreateR1<int32_t>({-3, 101});
  std::unique_ptr<xla::GlobalData> param0_data =
      client->TransferToServer(param0_literal).value();
  std::unique_ptr<xla::GlobalData> param1_data =
      client->TransferToServer(param1_literal).value();

  std::unique_ptr<xla::GlobalData> actual =
      client
          ->Execute(*result.computation, {param0_data.get(), param1_data.get()})
          .value();
  xla::Literal actual_literal = client->Transfer(*actual).value();

  xla::Literal expected0 = xla::LiteralUtil::CreateR1<int32_t>({5, 144});
  xla::Literal expected1 = xla::LiteralUtil::CreateR1<int32_t>({4, 143});
  xla::Literal expected_literal =
      xla::LiteralUtil::MakeTuple({&expected0, &expected1});
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(expected_literal, actual_literal));
}

// Tests a simple graph that reads and writes a variable.
TEST_F(XlaCompilerTest, Variables) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto a = ops::_Arg(scope.WithOpName("A"), DT_INT32, 0);
  auto var = ops::_Arg(scope.WithOpName("V"), DT_RESOURCE, 1);
  // Adds an identity op around the resource to make sure identity ops propagate
  // resources correctly.
  auto identity = ops::Identity(scope.WithOpName("VIdentity"), var);
  auto write = ops::AssignAddVariableOp(scope, identity, a);
  auto read = ops::ReadVariableOp(
      scope.WithControlDependencies(std::vector<Operation>{write}), var,
      DT_INT32);
  auto read_plus_one = ops::Add(scope, read, ops::Const<int32_t>(scope, 1));
  auto d = ops::_Retval(scope.WithOpName("D"), read_plus_one, 0);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(2);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2});
  args[1].kind = XlaCompiler::Argument::kResource;
  args[1].resource_kind = XlaResource::kVariable;
  args[1].initialized = true;
  args[1].type = DT_INT32;
  args[1].shape = TensorShape({2});

  // Compiles the graph.
  XlaCompiler compiler(DefaultOptions());

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "add",
                                     std::move(graph), args, &result));
  RunAndCheckVariablesComputation(client_, result);
}

TEST_F(XlaCompilerTest, ResultLayoutSingle) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto a = ops::_Arg(scope.WithOpName("A"), DT_INT32, 0);
  auto b = ops::_Retval(scope.WithOpName("RET"), a, 0);

  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2, 3});

  auto options = DefaultOptions();
  // Sets the representation function to return a non-default layout.
  XlaShapeLayoutHelpers::ShapeDeterminationFns shape_determination_fns;
  shape_determination_fns.shape_representation_fn =
      [](const TensorShape& shape, DataType type, bool use_fast_memory,
         XlaLayoutPreference layout_preference) -> absl::StatusOr<xla::Shape> {
    xla::Shape xla_shape;
    TF_RETURN_IF_ERROR(TensorShapeToXLAShape(type, shape, &xla_shape));
    *xla_shape.mutable_layout() = xla::LayoutUtil::MakeLayout({0, 1});
    return xla_shape;
  };
  options.shape_determination_fns = shape_determination_fns;

  // Compiles the graph.
  XlaCompiler compiler(options);

  XlaCompiler::CompilationResult result;
  auto compile_options = XlaCompiler::CompileOptions();
  compile_options.always_return_tuple = false;
  TF_ASSERT_OK(compiler.CompileGraph(compile_options, "id", std::move(graph),
                                     args, &result));
  EXPECT_TRUE(xla::ShapeUtil::Equal(
      result.xla_output_shape,
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::S32, {2, 3}, {0, 1})));
  EXPECT_EQ(result.computation->GetProgramShape().value().result(),
            result.xla_output_shape);
}

TEST_F(XlaCompilerTest, ResultLayoutMultiple) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto a = ops::_Arg(scope.WithOpName("A"), DT_INT32, 0);
  auto b = ops::_Retval(scope.WithOpName("RET1"), a, 0);
  auto c = ops::_Retval(scope.WithOpName("RET2"), a, 1);

  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2, 3});

  auto options = DefaultOptions();
  // Sets the representation function to return a non-default layout.
  XlaShapeLayoutHelpers::ShapeDeterminationFns shape_determination_fns;
  shape_determination_fns.shape_representation_fn =
      [](const TensorShape& shape, DataType type, bool use_fast_memory,
         XlaLayoutPreference layout_preference) -> absl::StatusOr<xla::Shape> {
    xla::Shape xla_shape;
    TF_RETURN_IF_ERROR(TensorShapeToXLAShape(type, shape, &xla_shape));
    *xla_shape.mutable_layout() = xla::LayoutUtil::MakeLayout({0, 1});
    return xla_shape;
  };
  shape_determination_fns.layout_preference_fn = UseNoPreferenceLayoutFn();
  options.shape_determination_fns = shape_determination_fns;

  // Compiles the graph.
  XlaCompiler compiler(options);

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "id",
                                     std::move(graph), args, &result));
  xla::Shape result_shape =
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::S32, {2, 3}, {0, 1});

  EXPECT_TRUE(xla::ShapeUtil::Equal(
      result.xla_output_shape,
      xla::ShapeUtil::MakeTupleShape({result_shape, result_shape})));
  EXPECT_EQ(result.computation->GetProgramShape().value().result(),
            result.xla_output_shape);
}

// Tests a simple graph that reads and writes a variable.
TEST_F(XlaCompilerTest, ReturnResourceHandleOnly) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto var = ops::_Arg(scope.WithOpName("V"), DT_RESOURCE, 0);
  auto d = ops::_Retval(scope.WithOpName("D"), var, 0);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kResource;
  args[0].resource_kind = XlaResource::kVariable;
  args[0].initialized = true;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2});

  // Compiles the graph.
  XlaCompiler compiler(DefaultOptions());

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "add",
                                     std::move(graph), args, &result));

  // Tests that the generated computation works.
  xla::Literal param1_literal = xla::LiteralUtil::CreateR1<int32_t>({-3, 101});
  std::unique_ptr<xla::GlobalData> param1_data =
      client_->TransferToServer(param1_literal).value();

  std::unique_ptr<xla::GlobalData> actual =
      client_->Execute(*result.computation, {param1_data.get()}).value();
  xla::Literal actual_literal = client_->Transfer(*actual).value();

  xla::Literal expected_literal = xla::LiteralUtil::MakeTuple({});
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(expected_literal, actual_literal));
}

TEST_F(XlaCompilerTest, ReturnResourceHandle) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto a = ops::_Arg(scope.WithOpName("A"), DT_INT32, 0);
  auto var = ops::_Arg(scope.WithOpName("V"), DT_RESOURCE, 1);
  // Adds an identity op around the resource to make sure identity ops propagate
  // resources correctly.
  auto identity = ops::Identity(scope.WithOpName("VIdentity"), var);
  auto write = ops::AssignAddVariableOp(scope, identity, a);
  auto read = ops::ReadVariableOp(
      scope.WithControlDependencies(std::vector<Operation>{write}), var,
      DT_INT32);
  auto read_plus_one = ops::Add(scope, read, ops::Const<int32_t>(scope, 1));
  auto r = ops::_Retval(scope.WithOpName("R"), var, 0);
  auto d = ops::_Retval(scope.WithOpName("D"), read_plus_one, 1);

  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(2);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2});
  args[1].kind = XlaCompiler::Argument::kResource;
  args[1].resource_kind = XlaResource::kVariable;
  args[1].initialized = true;
  args[1].type = DT_INT32;
  args[1].shape = TensorShape({2});

  // Compiles the graph.
  XlaCompiler compiler(DefaultOptions());

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "add",
                                     std::move(graph), args, &result));
  RunAndCheckVariablesComputation(client_, result);
}

absl::StatusOr<std::unique_ptr<Graph>> BuildTestGraph() {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto a = ops::_Arg(scope.WithOpName("A"), DT_INT32, 0);
  auto var = ops::_Arg(scope.WithOpName("V"), DT_RESOURCE, 1);
  auto write = ops::AssignAddVariableOp(scope, var, a);
  auto read = ops::ReadVariableOp(
      scope.WithControlDependencies(std::vector<Operation>{write}), var,
      DT_INT32);
  auto read_plus_one = ops::Add(scope, read, ops::Const<int32_t>(scope, 1));
  auto d = ops::_Retval(scope.WithOpName("D"), read_plus_one, 0);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_RETURN_IF_ERROR(scope.ToGraph(graph.get()));
  return std::move(graph);
}

// Tests a simple graph that reads and writes a variable, with a
// shape_representation_fn passed to the compiler that flattens all
// variable tensors to vectors.
TEST_F(XlaCompilerTest, VariableRepresentationShapeFunction) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Graph> graph, BuildTestGraph());

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(2);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2, 2});
  args[1].kind = XlaCompiler::Argument::kResource;
  args[1].resource_kind = XlaResource::kVariable;
  args[1].initialized = true;
  args[1].type = DT_INT32;
  args[1].shape = TensorShape({2, 2});

  // Compiles the graph.
  XlaCompiler::Options options = DefaultOptions();
  XlaShapeLayoutHelpers::ShapeDeterminationFns shape_determination_fns;
  shape_determination_fns.shape_representation_fn =
      [](const TensorShape& shape, DataType type, bool use_fast_memory,
         XlaLayoutPreference layout_preference) -> absl::StatusOr<xla::Shape> {
    xla::PrimitiveType ptype;
    TF_RETURN_IF_ERROR(DataTypeToPrimitiveType(type, &ptype));
    return xla::ShapeUtil::MakeShape(ptype, {shape.num_elements()});
  };
  options.shape_determination_fns = shape_determination_fns;
  XlaCompiler compiler(options);

  XlaCompiler::CompileOptions compile_options;
  compile_options.is_entry_computation = false;  // Only reshape variables.

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(compile_options, "add", std::move(graph),
                                     args, &result));

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::ProgramShape> program_shape,
                          client_->GetComputationShape(*result.computation));

  ASSERT_EQ(program_shape->parameters_size(), 2);
  EXPECT_TRUE(
      xla::ShapeUtil::Compatible(program_shape->parameters(0),
                                 xla::ShapeUtil::MakeShape(xla::S32, {2, 2})));
  EXPECT_TRUE(xla::ShapeUtil::Compatible(
      program_shape->parameters(1), xla::ShapeUtil::MakeShape(xla::S32, {4})));
  EXPECT_TRUE(xla::ShapeUtil::Compatible(
      program_shape->result(),
      xla::ShapeUtil::MakeTupleShape(
          {xla::ShapeUtil::MakeShape(xla::S32, {2, 2}),
           xla::ShapeUtil::MakeShape(xla::S32, {4})})));

  // Tests that the generated computation works.
  xla::Literal param0_literal =
      xla::LiteralUtil::CreateR2<int32_t>({{4, 55}, {1, -3}});
  xla::Literal param1_literal =
      xla::LiteralUtil::CreateR1<int32_t>({22, 11, 33, 404});
  std::unique_ptr<xla::GlobalData> param0_data =
      client_->TransferToServer(param0_literal).value();
  std::unique_ptr<xla::GlobalData> param1_data =
      client_->TransferToServer(param1_literal).value();

  std::unique_ptr<xla::GlobalData> actual =
      client_
          ->Execute(*result.computation, {param0_data.get(), param1_data.get()})
          .value();
  xla::Literal actual_literal = client_->Transfer(*actual).value();

  xla::Literal expected0 =
      xla::LiteralUtil::CreateR2<int32_t>({{27, 67}, {35, 402}});
  xla::Literal expected1 =
      xla::LiteralUtil::CreateR1<int32_t>({26, 66, 34, 401});
  xla::Literal expected_literal =
      xla::LiteralUtil::MakeTuple({&expected0, &expected1});
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(expected_literal, actual_literal));
}

TEST_F(XlaCompilerTest, ArgRetvalShapeRepresentationFunction) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Graph> graph, BuildTestGraph());

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(2);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2, 2});
  args[1].kind = XlaCompiler::Argument::kResource;
  args[1].resource_kind = XlaResource::kVariable;
  args[1].initialized = true;
  args[1].type = DT_INT32;
  args[1].shape = TensorShape({2, 2});

  // Compiles the graph.
  XlaCompiler::Options options = DefaultOptions();
  XlaShapeLayoutHelpers::ShapeDeterminationFns shape_determination_fns;
  shape_determination_fns.shape_representation_fn =
      [](const TensorShape& shape, DataType type, bool use_fast_memory,
         XlaLayoutPreference layout_preference) -> absl::StatusOr<xla::Shape> {
    xla::PrimitiveType ptype;
    TF_RETURN_IF_ERROR(DataTypeToPrimitiveType(type, &ptype));
    return xla::ShapeUtil::MakeShape(ptype, {shape.num_elements()});
  };
  options.shape_determination_fns = shape_determination_fns;
  XlaCompiler compiler(options);

  XlaCompiler::CompileOptions compile_options;
  compile_options.is_entry_computation = true;  // Reshape args and retvals.

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(compile_options, "add", std::move(graph),
                                     args, &result));

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::ProgramShape> program_shape,
                          client_->GetComputationShape(*result.computation));

  ASSERT_EQ(program_shape->parameters_size(), 2);
  EXPECT_TRUE(xla::ShapeUtil::Compatible(
      program_shape->parameters(0), xla::ShapeUtil::MakeShape(xla::S32, {4})));
  EXPECT_TRUE(xla::ShapeUtil::Compatible(
      program_shape->parameters(1), xla::ShapeUtil::MakeShape(xla::S32, {4})));
  EXPECT_TRUE(xla::ShapeUtil::Compatible(
      program_shape->result(),
      xla::ShapeUtil::MakeTupleShape(
          {xla::ShapeUtil::MakeShape(xla::S32, {4}),
           xla::ShapeUtil::MakeShape(xla::S32, {4})})));

  // Tests that the generated computation works.
  xla::Literal param0_literal =
      xla::LiteralUtil::CreateR1<int32_t>({4, 55, 1, -3});
  xla::Literal param1_literal =
      xla::LiteralUtil::CreateR1<int32_t>({22, 11, 33, 404});
  std::unique_ptr<xla::GlobalData> param0_data =
      client_->TransferToServer(param0_literal).value();
  std::unique_ptr<xla::GlobalData> param1_data =
      client_->TransferToServer(param1_literal).value();

  std::unique_ptr<xla::GlobalData> actual =
      client_
          ->Execute(*result.computation, {param0_data.get(), param1_data.get()})
          .value();
  xla::Literal actual_literal = client_->Transfer(*actual).value();

  xla::Literal expected0 =
      xla::LiteralUtil::CreateR1<int32_t>({27, 67, 35, 402});
  xla::Literal expected1 =
      xla::LiteralUtil::CreateR1<int32_t>({26, 66, 34, 401});
  xla::Literal expected_literal =
      xla::LiteralUtil::MakeTuple({&expected0, &expected1});
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(expected_literal, actual_literal));
}

// Tests a graph which has a function with an invalid op.
TEST_F(XlaCompilerTest, FunctionWithInvalidOp) {
  XlaCompiler compiler(DefaultOptions());

  FunctionDefLibrary flib;
  FunctionDef fn = FillFn();
  NodeDef* node = fn.add_node_def();
  node->set_name("Invalid");
  node->set_op("InvalidOp"); /* unsupported op */
  node = fn.add_node_def();
  node->set_name("Switch");
  node->set_op("Switch"); /* control flow node */
  *flib.add_function() = fn;

  TF_ASSERT_OK(flib_def_->AddFunctionDef(fn));

  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));

  Scope scope = Scope::NewRootScope().ExitOnError();
  auto value = ops::Const<int32_t>(scope.WithOpName("value"), 1, {});
  auto shape = ops::Const<int32_t>(scope.WithOpName("shape"), {5}, {1});
  TF_ASSERT_OK(scope.graph()->AddFunctionLibrary(flib));

  NodeDef def;
  TF_ASSERT_OK(NodeDefBuilder("fill_fn", "FillFn", flib_def_.get())
                   .Input(value.name(), 0, DT_INT32)
                   .Input(shape.name(), 1, DT_INT32)
                   .Finalize(&def));
  absl::Status status;
  Node* fill = scope.graph()->AddNode(def, &status);
  TF_ASSERT_OK(status);
  TF_ASSERT_OK(scope.DoShapeInference(fill));
  scope.graph()->AddEdge(value.node(), 0, fill, 0);
  scope.graph()->AddEdge(shape.node(), 0, fill, 1);

  auto retval = ops::_Retval(scope.WithOpName("retval"), Output(fill), 0);

  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  std::vector<XlaCompiler::Argument> args;
  XlaCompiler::CompilationResult result;
  status = compiler.CompileGraph(XlaCompiler::CompileOptions(), "fill",
                                 std::move(graph), args, &result);
  ASSERT_FALSE(status.ok());
  EXPECT_TRUE(absl::StrContains(status.message(), "InvalidOp"))
      << status.message();
  EXPECT_TRUE(absl::StrContains(status.message(), "{{node fill_fn}}"))
      << status.message();
}

// Tests a graph which has a node with invalid data type.
TEST_F(XlaCompilerTest, NodeWithInvalidDataType) {
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  NodeDef shape;
  shape.set_name("Shape");
  shape.set_op("Shape");
  (*shape.mutable_attr())["T"].set_type(DT_INT32);
  (*shape.mutable_attr())["out_type"].set_type(DT_BOOL); /* invalid type */
  absl::Status status;
  Node* shape_node = graph->AddNode(shape, &status);
  TF_ASSERT_OK(status);
  graph->AddControlEdge(graph->source_node(), shape_node);

  std::vector<XlaCompiler::Argument> args;
  XlaCompiler::CompilationResult result;
  XlaCompiler compiler(DefaultOptions());
  status = compiler.CompileGraph(XlaCompiler::CompileOptions(), "invalid_type",
                                 std::move(graph), args, &result);
  ASSERT_FALSE(status.ok());
  EXPECT_TRUE(absl::StrContains(status.message(),
                                "is not in the list of allowed values"))
      << status.message();
  EXPECT_TRUE(absl::StrContains(status.message(), "{{node Shape}}"))
      << status.message();
}

TEST_F(XlaCompilerTest, SingleOpWithoutInputs) {
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  NodeDef no_op;
  no_op.set_name("NoOp");
  no_op.set_op("NoOp");
  absl::Status status;
  graph->AddNode(no_op, &status);
  TF_ASSERT_OK(status);

  std::vector<XlaCompiler::Argument> args;
  XlaCompiler compiler(DefaultOptions());
  // No control edge linking NoOp with source/sink.
  {
    std::unique_ptr<Graph> graph_copy(new Graph(OpRegistry::Global()));
    CopyGraph(*graph, graph_copy.get());
    XlaCompiler::CompilationResult result;
    TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "NoOp",
                                       std::move(graph_copy), args, &result));
  }
}

class DummySideEffectingOp : public XlaOpKernel {
 public:
  explicit DummySideEffectingOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {}
  void Compile(XlaOpKernelContext* ctx) override {
    OP_REQUIRES_OK(ctx, ctx->compiler()->SetNodeToken(
                            name(), xla::CreateToken(ctx->builder())));
  }
};

REGISTER_OP("DummySideEffectingOp");

REGISTER_XLA_OP(Name("DummySideEffectingOp"), DummySideEffectingOp);

TEST_F(XlaCompilerTest, TokenInputAndOutput) {
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  NodeDef side_effecting_op;
  side_effecting_op.set_name("DummySideEffectingOp");
  side_effecting_op.set_op("DummySideEffectingOp");
  AddNodeAttr(kXlaTokenInputNodesAttrName,
              std::vector<std::string>{kXlaTokenArgNodeName},
              &side_effecting_op);
  AddNodeAttr(kXlaOriginalOutsideCompilationNodeName, side_effecting_op.name(),
              &side_effecting_op);
  absl::Status status;
  graph->AddNode(side_effecting_op, &status);
  TF_ASSERT_OK(status);
  EXPECT_TRUE(FixupSourceAndSinkEdges(graph.get()));

  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kResource;
  args[0].resource_kind = XlaResource::kVariable;
  args[0].initialized = true;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2, 2});

  {
    // The case for entry computation: we don't add token input/output. Instead,
    // we use CreateToken HLO to create the entry token.
    XlaCompiler::CompileOptions options;
    options.is_entry_computation = true;
    options.add_token_input_output = false;
    options.return_updated_values_for_all_resources = true;
    XlaCompiler compiler(DefaultOptions());

    std::unique_ptr<Graph> graph_copy(new Graph(OpRegistry::Global()));
    CopyGraph(*graph, graph_copy.get());
    XlaCompiler::CompilationResult result;
    TF_ASSERT_OK(compiler.CompileGraph(options, "NoOp", std::move(graph_copy),
                                       args, &result));
    EXPECT_EQ(result.xla_input_shapes.size(), 1);
    EXPECT_TRUE(result.xla_output_shape.IsTuple());
    EXPECT_EQ(xla::ShapeUtil::TupleElementCount(result.xla_output_shape), 1);
  }
  {
    // The case for non-entry computation (e.g. while loop body). We add token
    // input/output.
    XlaCompiler::CompileOptions options;
    options.is_entry_computation = false;
    options.add_token_input_output = true;
    options.return_updated_values_for_all_resources = true;
    XlaCompiler compiler(DefaultOptions());

    std::unique_ptr<Graph> graph_copy(new Graph(OpRegistry::Global()));
    CopyGraph(*graph, graph_copy.get());
    XlaCompiler::CompilationResult result;
    TF_ASSERT_OK(compiler.CompileGraph(options, "NoOp", std::move(graph_copy),
                                       args, &result));
    EXPECT_EQ(result.xla_input_shapes.size(), 2);
    EXPECT_TRUE(result.xla_input_shapes[1].IsToken());
    EXPECT_TRUE(result.xla_output_shape.IsTuple());
    EXPECT_EQ(xla::ShapeUtil::TupleElementCount(result.xla_output_shape), 2);
    EXPECT_TRUE(xla::ShapeUtil::GetTupleElementShape(result.xla_output_shape, 1)
                    .IsToken());
  }
}

TEST_F(XlaCompilerTest, OpsWithTensorListInput) {
  FunctionDefLibrary fdef_lib;
  FunctionLibraryDefinition flib_def(OpRegistry::Global(), fdef_lib);
  // Build cond fn for While.
  {
    Scope scope = Scope::NewRootScope().ExitOnError();
    std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
    ops::_Arg(scope.WithOpName("arg"), DT_VARIANT, 0);
    auto result = ops::Const<bool>(scope, {true}, {});
    ops::_Retval(scope.WithOpName("ret"), result, 0);
    TF_ASSERT_OK(scope.ToGraph(graph.get()));
    FunctionDef fdef;
    TF_ASSERT_OK(GraphToFunctionDef(*graph, "cond", &fdef));
    TF_ASSERT_OK(flib_def.AddFunctionDef(fdef));
  }
  // Build body fn for While.
  {
    Scope scope = Scope::NewRootScope().ExitOnError();
    std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
    auto arg = ops::_Arg(scope.WithOpName("arg"), DT_VARIANT, 0);
    ops::_Retval(scope.WithOpName("ret"), arg, 0);
    TF_ASSERT_OK(scope.ToGraph(graph.get()));
    FunctionDef fdef;
    TF_ASSERT_OK(GraphToFunctionDef(*graph, "body", &fdef));
    TF_ASSERT_OK(flib_def.AddFunctionDef(fdef));
  }

  Scope scope = Scope::NewRootScope().ExitOnError();
  auto element_shape = ops::Const<int32_t>(scope, {1}, {1});
  auto max_elements = ops::Const<int32_t>(scope, {10}, {});
  auto arg = ops::_Arg(scope.WithOpName("arg"), DT_VARIANT, 0);
  std::initializer_list<Output> out = {arg, arg};
  auto add_n = ops::AddN(scope, out);
  NameAttrList cond_fn, body_fn;
  cond_fn.set_name("cond");
  body_fn.set_name("body");
  auto while_op =
      ops::While(scope, std::initializer_list<Input>{arg}, cond_fn, body_fn);
  auto ret0 = ops::_Retval(scope.WithOpName("ret0"), add_n, 0);
  auto ret1 = ops::_Retval(scope.WithOpName("ret1"), while_op.output[0], 1);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kTensorList;
  xla::Shape tensor_list_element_shape;
  TF_ASSERT_OK(TensorShapeToXLAShape(DT_INT32, TensorShape{1},
                                     &tensor_list_element_shape));
  xla::Shape index_shape;
  TF_ASSERT_OK(TensorShapeToXLAShape(DT_INT32, TensorShape{}, &index_shape));
  std::vector<xla::Shape> shapes{tensor_list_element_shape, index_shape};
  xla::Shape arg_shape = xla::ShapeUtil::MakeTupleShape(shapes);
  args[0].shape = arg_shape;

  // Compiles the graph.
  XlaCompiler::Options options = DefaultOptions();
  options.flib_def = &flib_def;
  XlaCompiler compiler(options);

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "add",
                                     std::move(graph), args, &result));
  ASSERT_EQ(result.outputs.size(), 2);
  const XlaCompiler::OutputDescription& output0 = result.outputs[0];
  ASSERT_TRUE(output0.is_tensor_list);
  const XlaCompiler::OutputDescription& output1 = result.outputs[1];
  ASSERT_TRUE(output1.is_tensor_list);
}

// Test the compiler supports WhileOp with a loop body where DT_RESOURCE
// variables are both inputs and outputs.
TEST_F(XlaCompilerTest, WhileWithResources) {
  FunctionDefLibrary fdef_lib;
  FunctionLibraryDefinition flib_def(OpRegistry::Global(), fdef_lib);
  // Build cond fn for While.
  {
    Scope scope = Scope::NewRootScope().ExitOnError();
    std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
    auto arg0 = ops::_Arg(scope.WithOpName("arg0"), DT_INT32, 0);
    auto arg1 = ops::_Arg(scope.WithOpName("arg1"), DT_RESOURCE, 1);
    auto arg2 = ops::_Arg(scope.WithOpName("arg2"), DT_RESOURCE, 2);
    auto less = ops::Less(scope, arg0, ops::Const<int32_t>(scope, 10));
    (void)ops::_Retval(scope.WithOpName("ret"), less, 0);
    TF_ASSERT_OK(scope.ToGraph(graph.get()));
    FunctionDef fdef;
    TF_ASSERT_OK(GraphToFunctionDef(*graph, "cond", &fdef));
    TF_ASSERT_OK(flib_def.AddFunctionDef(fdef));
  }
  // Build body fn for While.
  {
    Scope scope = Scope::NewRootScope().ExitOnError();
    std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
    auto arg0 = ops::_Arg(scope.WithOpName("arg0"), DT_INT32, 0);
    auto arg1 = ops::_Arg(scope.WithOpName("arg1"), DT_RESOURCE, 1);
    auto arg2 = ops::_Arg(scope.WithOpName("arg2"), DT_RESOURCE, 2);
    auto read1 = ops::ReadVariableOp(scope.WithOpName("read1"), arg1, DT_INT32);
    auto plus_read1 = ops::Add(scope, arg0, read1);
    auto read2 = ops::ReadVariableOp(scope.WithOpName("read2"), arg2, DT_INT32);
    auto minus_read2 = ops::Sub(scope, plus_read1, read2);
    (void)ops::_Retval(scope.WithOpName("ret0"), minus_read2, 0);
    (void)ops::_Retval(scope.WithOpName("ret1"), arg1, 1);
    (void)ops::_Retval(scope.WithOpName("ret2"), arg2, 2);
    TF_ASSERT_OK(scope.ToGraph(graph.get()));
    FunctionDef fdef;
    TF_ASSERT_OK(GraphToFunctionDef(*graph, "body", &fdef));
    TF_ASSERT_OK(flib_def.AddFunctionDef(fdef));
  }

  Scope scope = Scope::NewRootScope().ExitOnError();
  auto arg0 = ops::_Arg(scope.WithOpName("arg0"), DT_INT32, 0);
  auto arg1 = ops::_Arg(scope.WithOpName("arg1"), DT_RESOURCE, 1);
  auto arg2 = ops::_Arg(scope.WithOpName("arg2"), DT_RESOURCE, 2);

  NameAttrList cond_fn, body_fn;
  cond_fn.set_name("cond");
  body_fn.set_name("body");
  auto while_op = ops::While(
      scope, std::initializer_list<Input>{arg0, arg1, arg2}, cond_fn, body_fn);

  (void)ops::_Retval(scope.WithOpName("ret0"), while_op.output[0], 0);
  (void)ops::_Retval(scope.WithOpName("ret1"), while_op.output[1], 1);
  (void)ops::_Retval(scope.WithOpName("ret2"), while_op.output[2], 2);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(3);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({});
  args[1].kind = XlaCompiler::Argument::kResource;
  args[1].resource_kind = XlaResource::kVariable;
  args[1].initialized = true;
  args[1].type = DT_INT32;
  args[1].shape = TensorShape({});
  args[2].kind = XlaCompiler::Argument::kResource;
  args[2].resource_kind = XlaResource::kVariable;
  args[2].initialized = true;
  args[2].type = DT_INT32;
  args[2].shape = TensorShape({});

  // Compiles the graph.
  XlaCompiler::Options options = DefaultOptions();
  options.flib_def = &flib_def;
  XlaCompiler compiler(options);

  XlaCompiler::CompileOptions compile_options = XlaCompiler::CompileOptions();
  compile_options.return_updated_values_for_all_resources = true;
  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(compile_options, "tested_while_with_vars",
                                     std::move(graph), args, &result));
  ASSERT_EQ(result.outputs.size(), 3);
  const XlaCompiler::OutputDescription& output1 = result.outputs[1];
  ASSERT_EQ(output1.input_index, 1);
  const XlaCompiler::OutputDescription& output2 = result.outputs[2];
  ASSERT_EQ(output2.input_index, 2);

  // Tests that the generated computation works.
  xla::Literal literal0 = xla::LiteralUtil::CreateR0<int32_t>(0);
  xla::Literal literal1 = xla::LiteralUtil::CreateR0<int32_t>(2);
  xla::Literal literal2 = xla::LiteralUtil::CreateR0<int32_t>(1);
  std::unique_ptr<xla::GlobalData> data0 =
      client_->TransferToServer(literal0).value();
  std::unique_ptr<xla::GlobalData> data1 =
      client_->TransferToServer(literal1).value();
  std::unique_ptr<xla::GlobalData> data2 =
      client_->TransferToServer(literal2).value();

  std::unique_ptr<xla::GlobalData> actual =
      client_
          ->Execute(*result.computation,
                    {data0.get(), data1.get(), data2.get()})
          .value();
  xla::Literal actual_literal = client_->Transfer(*actual).value();

  xla::Literal expected0 = xla::LiteralUtil::CreateR0<int32_t>(10);
  xla::Literal expected1 = xla::LiteralUtil::CreateR0<int32_t>(2);
  xla::Literal expected2 = xla::LiteralUtil::CreateR0<int32_t>(1);
  xla::Literal expected_literal =
      xla::LiteralUtil::MakeTuple({&expected0, &expected1, &expected2});
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(expected_literal, actual_literal));
}

TEST_F(XlaCompilerTest, SetShardingForReturnedTuple) {
  // Builds a graph that returns its only argument.
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto a = ops::_Arg(scope.WithOpName("A"), DT_INT32, 0);
  auto b = ops::_Retval(scope.WithOpName("B"), a, 0);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Sets _XlaSharding attribute for the _Retval node.
  auto node_name_index = graph->BuildNodeNameIndex();
  Node* ret_node = node_name_index["B"];
  ASSERT_NE(ret_node, nullptr);
  xla::Array<int64_t> tile_assignment({2});
  tile_assignment.FillIota(0);
  xla::HloSharding sharding = xla::HloSharding::Tile(tile_assignment);
  ret_node->AddAttr("_XlaSharding", sharding.ToProto().SerializeAsString());

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2});

  // Compiles the graph.
  XlaCompiler compiler(DefaultOptions());

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "test",
                                     std::move(graph), args, &result));

  // Tests that we set sharding on the root TUPLE instruction.
  const auto& hlo_module_proto = result.computation->proto();
  ASSERT_EQ(hlo_module_proto.computations_size(), 1);
  const auto& hlo_computation_proto = hlo_module_proto.computations(0);
  std::optional<xla::HloInstructionProto> root_instruction_proto;
  for (const auto& inst : hlo_computation_proto.instructions()) {
    if (xla::HloInstruction::CalculateLocalId(inst.id()) ==
        xla::HloInstruction::CalculateLocalId(
            hlo_computation_proto.root_id())) {
      root_instruction_proto = inst;
      break;
    }
  }
  ASSERT_TRUE(root_instruction_proto);
  xla::Shape tuple_shape = xla::ShapeUtil::MakeTupleShape(
      {xla::ShapeUtil::MakeShape(xla::S32, {2})});
  xla::HloSharding tuple_sharding = xla::HloSharding::Tuple(
      tuple_shape, std::vector<xla::HloSharding>{sharding});
  EXPECT_EQ(root_instruction_proto->sharding().SerializeAsString(),
            tuple_sharding.ToProto().SerializeAsString());
}

TEST_F(XlaCompilerTest, AliasResourceUpdates) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto a = ops::Const<int32_t>(scope.WithOpName("A"), {1, 2});
  auto var = ops::_Arg(scope.WithOpName("V"), DT_RESOURCE, 1);
  auto write = ops::AssignAddVariableOp(scope, var, a);
  auto read = ops::ReadVariableOp(
      scope.WithControlDependencies(std::vector<Operation>{write}), var,
      DT_INT32);
  auto d = ops::_Retval(scope.WithOpName("D"), read, 0);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  // Builds a description of the arguments.
  std::vector<XlaCompiler::Argument> args(2);
  args[0].kind = XlaCompiler::Argument::kConstant;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2});
  args[0].constant_value = Tensor(DT_INT32, {1, 1});
  args[0].initialized = true;

  args[1].kind = XlaCompiler::Argument::kResource;
  args[1].resource_kind = XlaResource::kVariable;
  args[1].initialized = true;
  args[1].type = DT_INT32;
  args[1].shape = TensorShape({2});

  XlaCompiler compiler(DefaultOptions());

  XlaCompiler::CompileOptions compile_options;
  compile_options.alias_resource_update = true;

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(compile_options, "add", std::move(graph),
                                     args, &result));

  const xla::HloInputOutputAliasProto& alias =
      result.computation->proto().input_output_alias();
  EXPECT_EQ(alias.entries_size(), 1);
  EXPECT_EQ(alias.entries(0).parameter_number(), 0);
}

// Tests that passing in an exact duplicate input to SetDeviceToHostMetadata
// is not an error.
TEST_F(XlaCompilerTest, SetDeviceToHostMetadataExactDuplicate) {
  XlaCompiler compiler(DefaultOptions());

  const std::string& key = "comm_key";
  std::vector<DataType> types{DT_INT32};
  std::vector<TensorShape> shapes{TensorShape({2})};

  TF_ASSERT_OK(compiler.SetDeviceToHostMetadata(key, types, shapes));
  TF_ASSERT_OK(compiler.SetDeviceToHostMetadata(key, types, shapes));
}

// Tests that passing in a mismatched duplicate input to
// SetDeviceToHostMeatadata is not an error.
TEST_F(XlaCompilerTest, SetDeviceToHostMetadataMismatchedDuplicate) {
  XlaCompiler compiler(DefaultOptions());

  const std::string& key = "comm_key";
  std::vector<DataType> types{DT_INT32};
  std::vector<TensorShape> shapes{TensorShape({2})};
  std::vector<DataType> types2{DT_FLOAT};
  std::vector<TensorShape> shapes2{TensorShape({1})};

  TF_ASSERT_OK(compiler.SetDeviceToHostMetadata(key, types, shapes));
  absl::Status status = compiler.SetDeviceToHostMetadata(key, types2, shapes2);
  EXPECT_EQ(status.code(), error::Code::INVALID_ARGUMENT);
}

// Tests that passing in an exact duplicate input to SetHostToDeviceMetadata
// is not an error.
TEST_F(XlaCompilerTest, SetHostToDeviceMetadataExactDuplicate) {
  XlaCompiler compiler(DefaultOptions());

  const std::string& key = "comm_key";
  std::vector<DataType> types{DT_INT32};
  std::vector<TensorShape> shapes{TensorShape({2})};

  TF_ASSERT_OK(compiler.SetHostToDeviceMetadata(key, types, shapes));
  TF_ASSERT_OK(compiler.SetHostToDeviceMetadata(key, types, shapes));
}

// Tests that passing in a mismatched duplicate input to
// SetHostToDeviceMeatadata is not an error.
TEST_F(XlaCompilerTest, SetHostToDeviceMetadataMismatchedDuplicate) {
  XlaCompiler compiler(DefaultOptions());

  const std::string& key = "comm_key";
  std::vector<DataType> types{DT_INT32};
  std::vector<TensorShape> shapes{TensorShape({2})};
  std::vector<DataType> types2{DT_FLOAT};
  std::vector<TensorShape> shapes2{TensorShape({1})};

  TF_ASSERT_OK(compiler.SetHostToDeviceMetadata(key, types, shapes));
  absl::Status status = compiler.SetHostToDeviceMetadata(key, types2, shapes2);
  EXPECT_EQ(status.code(), error::Code::INVALID_ARGUMENT);
}

TEST_F(XlaCompilerTest, GetChannelHandleIndependently) {
  XlaCompiler compiler1(DefaultOptions());
  XlaCompiler compiler2(DefaultOptions());
  int num_channels = 3;
  std::vector<int> channel_ids1, channel_ids2;
  for (int j = 0; j < num_channels; ++j) {
    xla::ChannelHandle channel_handle;
    TF_ASSERT_OK(
        compiler1.GetChannelHandle(/*key=*/absl::StrCat(j), &channel_handle));
    channel_ids1.push_back(channel_handle.handle());
  }
  for (int j = 0; j < num_channels; ++j) {
    xla::ChannelHandle channel_handle;
    TF_ASSERT_OK(
        compiler2.GetChannelHandle(/*key=*/absl::StrCat(j), &channel_handle));
    channel_ids2.push_back(channel_handle.handle());
  }
  EXPECT_THAT(channel_ids1, ::testing::UnorderedElementsAreArray({1, 2, 3}));
  EXPECT_THAT(channel_ids2, ::testing::UnorderedElementsAreArray({1, 2, 3}));
}

TEST_F(OpsTestBase, BuildSingleOpCompileArgument) {
  TF_EXPECT_OK(NodeDefBuilder("identity_op", "Identity")
                   .Input(FakeInput(DT_FLOAT))
                   .Attr("T", DT_FLOAT)
                   .Finalize(node_def()));
  TF_EXPECT_OK(InitOp());
  AddInputFromArray<float>(TensorShape({1, 2}), {0, 1});
  TF_EXPECT_OK(RunOpKernel());

  XlaCompiler::SingleOpCompileArgument arg(*context_);

  EXPECT_THAT(arg.output_dtypes, ::testing::ElementsAreArray({DT_FLOAT}));
  EXPECT_EQ(arg.node_def.SerializeAsString(),
            context_->op_kernel().def().SerializeAsString());
  EXPECT_EQ(arg.config_proto.ByteSizeLong(), 0);
}

TEST_F(OpsTestBase, CompileSingleOp) {
  TF_EXPECT_OK(NodeDefBuilder("identity_op", "Identity")
                   .Input(FakeInput(DT_FLOAT))
                   .Attr("T", DT_FLOAT)
                   .Finalize(node_def()));
  TF_EXPECT_OK(InitOp());
  AddInputFromArray<float>(TensorShape({1, 2}), {6.9, 4.2});
  TF_EXPECT_OK(RunOpKernel());

  XlaCompiler::SingleOpCompileArgument single_op_arg(*context_);

  xla::Client* client = xla::ClientLibrary::LocalClientOrDie();
  XlaOpRegistry::RegisterCompilationKernels();
  FunctionDefLibrary flib;
  std::unique_ptr<FunctionLibraryDefinition> flib_def(
      new FunctionLibraryDefinition(OpRegistry::Global(), flib));

  XlaCompiler::Options options;
  options.device_type = DeviceType(DEVICE_CPU_XLA_JIT);
  options.client = client;
  options.flib_def = flib_def.get();

  XlaCompiler compiler(options);

  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kConstant;
  args[0].type = DT_FLOAT;
  args[0].shape = TensorShape({1, 2});
  args[0].constant_value = GetInput(0);
  args[0].initialized = true;

  XlaCompiler::CompilationResult result;
  TF_EXPECT_OK(compiler.CompileSingleOp(XlaCompiler::CompileOptions(),
                                        single_op_arg, args, &result));

  // Tests that the generated computation works.
  std::unique_ptr<xla::GlobalData> actual =
      client->Execute(*result.computation, {}).value();
  xla::Literal actual_literal = client->Transfer(*actual).value();

  xla::Literal expected0 = xla::LiteralUtil::CreateR2<float>({{6.9, 4.2}});
  xla::Literal expected_literal = xla::LiteralUtil::MakeTuple({&expected0});
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(expected_literal, actual_literal));
}

TEST_F(XlaCompilerTest, SetShardingForParametersAndReturnValues) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto a = ops::_Arg(scope.WithOpName("A"), DT_INT32, 0);
  auto b = ops::_Retval(scope.WithOpName("B"), a, 0);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  auto node_name_index = graph->BuildNodeNameIndex();
  Node* arg_node = node_name_index["A"];
  ASSERT_NE(arg_node, nullptr);
  Node* ret_node = node_name_index["B"];
  ASSERT_NE(ret_node, nullptr);

  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2, 2});

  xla::OpSharding sharding;
  sharding.set_type(xla::OpSharding::OTHER);
  int rank = 2;
  int shard_dim = 1;
  int num_shards = 2;
  for (int i = 0; i < rank; i++) {
    sharding.add_tile_assignment_dimensions(i == shard_dim ? num_shards : 1);
  }
  xla::OpSharding sharding_v2(sharding);
  for (int i = 0; i < num_shards; ++i) {
    sharding.add_tile_assignment_devices(i);
  }
  sharding_v2.add_iota_reshape_dims(num_shards);
  sharding_v2.add_iota_transpose_perm(0);

  arg_node->AddAttr("_XlaSharding", sharding.SerializeAsString());
  arg_node->AddAttr("_XlaShardingV2", sharding_v2.SerializeAsString());
  ret_node->AddAttr("_XlaSharding", sharding.SerializeAsString());
  ret_node->AddAttr("_XlaShardingV2", sharding_v2.SerializeAsString());

  // Expected HLO module with Shardy attributes
  const char* const expected = R"(
    // CHECK:                HloModule test.1, entry_computation_layout={{.*}}, frontend_attributes=
    // CHECK-SAME:             {xla.sdy.tuple_results_shardings="#sdy.sharding_per_value<[<mesh<[\"_axis_0\"=2]>, [{}, {\"_axis_0\"}]>]>"}
    //
    // CHECK:                ENTRY %test.1 (arg0.1: s32[2,2]) -> (s32[2,2]) {
    // CHECK-NEXT:             %arg0.1 = s32[2,2]{1,0} parameter(0), parameter_replication={false}, sharding={devices=[1,2]<=[2]}, frontend_attributes={xla.sdy.sharding="#sdy.sharding<mesh<[\"_axis_0\"=2]>, [{}, {\"_axis_0\"}]>"}, metadata={op_name="XLA_Args"}
    // CHECK-NEXT:             %reshape.1 = s32[2,2]{1,0} reshape(%arg0.1)
    // CHECK-NEXT:             %XLA_Retvals.3 = s32[2,2]{1,0} reshape(%reshape.1), metadata={op_name="XLA_Retvals"}
    // CHECK-NEXT:             %XLA_Retvals.4 = s32[2,2]{1,0} copy(%XLA_Retvals.3), sharding={devices=[1,2]<=[2]}, frontend_attributes={xla.sdy.sharding="#sdy.sharding_per_value<[<mesh<[\"_axis_0\"=2]>, [{}, {\"_axis_0\"}]>]>"}, metadata={op_name="XLA_Retvals"}
    // CHECK-NEXT{LITERAL}:    ROOT %XLA_Retvals.5 = (s32[2,2]{1,0}) tuple(%XLA_Retvals.4), sharding={{devices=[1,2]<=[2]}}, metadata={op_name="XLA_Retvals"}
  })";
  XlaCompiler::Options compiler_options = DefaultOptions();
  compiler_options.use_shardy_partitioner = true;
  XlaCompiler compiler(compiler_options);

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "test",
                                     std::move(graph), args, &result));
  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          LoadModuleFromHloProto(result.computation->proto()));
  EXPECT_TRUE(*xla::RunFileCheck(hlo_module->ToString(xla::HloPrintOptions{}),
                                 expected));
}

TEST_F(XlaCompilerTest, SetShardingForTupleArguments) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto a = ops::_Arg(scope.WithOpName("A"), DT_INT32, 0);
  auto b = ops::_Arg(scope.WithOpName("B"), DT_INT32, 1);
  auto c = ops::_Retval(scope.WithOpName("C"), a, 0);
  auto d = ops::_Retval(scope.WithOpName("D"), b, 1);
  std::unique_ptr<Graph> graph(new Graph(OpRegistry::Global()));
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  auto node_name_index = graph->BuildNodeNameIndex();
  Node* arg_node_a = node_name_index["A"];
  ASSERT_NE(arg_node_a, nullptr);
  Node* arg_node_b = node_name_index["B"];
  ASSERT_NE(arg_node_b, nullptr);
  Node* ret_node_c = node_name_index["C"];
  ASSERT_NE(ret_node_c, nullptr);
  Node* ret_node_d = node_name_index["D"];
  ASSERT_NE(ret_node_d, nullptr);

  std::vector<XlaCompiler::Argument> args(2);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_INT32;
  args[0].shape = TensorShape({2, 2});
  args[1].kind = XlaCompiler::Argument::kParameter;
  args[1].type = DT_INT32;
  args[1].shape = TensorShape({2, 2});

  xla::OpSharding sharding;
  sharding.set_type(xla::OpSharding::OTHER);
  int rank = 2;
  int shard_dim = 1;
  int num_shards = 2;
  for (int i = 0; i < rank; i++) {
    sharding.add_tile_assignment_dimensions(i == shard_dim ? num_shards : 1);
  }
  xla::OpSharding sharding_v2(sharding);
  for (int i = 0; i < num_shards; ++i) {
    sharding.add_tile_assignment_devices(i);
  }

  sharding_v2.add_iota_reshape_dims(num_shards);
  sharding_v2.add_iota_transpose_perm(0);

  arg_node_a->AddAttr("_XlaSharding", sharding.SerializeAsString());
  arg_node_a->AddAttr("_XlaShardingV2", sharding_v2.SerializeAsString());
  arg_node_b->AddAttr("_XlaSharding", sharding.SerializeAsString());
  arg_node_b->AddAttr("_XlaShardingV2", sharding_v2.SerializeAsString());
  ret_node_c->AddAttr("_XlaSharding", sharding.SerializeAsString());
  ret_node_c->AddAttr("_XlaShardingV2", sharding_v2.SerializeAsString());
  ret_node_d->AddAttr("_XlaSharding", sharding.SerializeAsString());
  ret_node_d->AddAttr("_XlaShardingV2", sharding_v2.SerializeAsString());

  // Expected HLO module with Shardy attributes
  const char* const expected = R"(
    // CHECK:                HloModule test.1, entry_computation_layout={{.*}}, frontend_attributes={
    // CHECK-SAME:             xla.sdy.tuple_args_shardings="#sdy.sharding_per_value<[<mesh<[\"_axis_0\"=2]>, [{}, {\"_axis_0\"}]>, <mesh<[\"_axis_0\"=2]>, [{}, {\"_axis_0\"}]>]>",
    // CHECK-SAME:             xla.sdy.tuple_results_shardings="#sdy.sharding_per_value<[<mesh<[\"_axis_0\"=2]>, [{}, {\"_axis_0\"}]>, <mesh<[\"_axis_0\"=2]>, [{}, {\"_axis_0\"}]>]>",
    // CHECK-SAME:             xla.sdy.use_tuple_args="True"}
    //
    // CHECK:                ENTRY %test.1 (arg_tuple.1: (s32[2,2], s32[2,2])) -> (s32[2,2], s32[2,2]) {
    // CHECK-NEXT{LITERAL}:    %arg_tuple.1 = (s32[2,2]{1,0}, s32[2,2]{1,0}) parameter(0), parameter_replication={false,false}, sharding={{devices=[1,2]<=[2]}, {devices=[1,2]<=[2]}}, metadata={op_name="XLA_Args"}
    // CHECK-NEXT:             %get-tuple-element.2 = s32[2,2]{1,0} get-tuple-element(%arg_tuple.1), index=0, sharding={devices=[1,2]<=[2]}, frontend_attributes={xla.sdy.sharding="#sdy.sharding_per_value<[<mesh<[\"_axis_0\"=2]>, [{}, {\"_axis_0\"}]>]>"}
    // CHECK-NEXT:             %reshape.2 = s32[2,2]{1,0} reshape(%get-tuple-element.2)
    // CHECK-NEXT:             %XLA_Retvals.5 = s32[2,2]{1,0} reshape(%reshape.2), metadata={op_name="XLA_Retvals"}
    // CHECK-NEXT:             %XLA_Retvals.6 = s32[2,2]{1,0} copy(%XLA_Retvals.5), sharding={devices=[1,2]<=[2]}, frontend_attributes={xla.sdy.sharding="#sdy.sharding_per_value<[<mesh<[\"_axis_0\"=2]>, [{}, {\"_axis_0\"}]>]>"}, metadata={op_name="XLA_Retvals"}
    // CHECK-NEXT:             %get-tuple-element.3 = s32[2,2]{1,0} get-tuple-element(%arg_tuple.1), index=1, sharding={devices=[1,2]<=[2]}, frontend_attributes={xla.sdy.sharding="#sdy.sharding_per_value<[<mesh<[\"_axis_0\"=2]>, [{}, {\"_axis_0\"}]>]>"}
    // CHECK-NEXT:             %reshape.3 = s32[2,2]{1,0} reshape(%get-tuple-element.3)
    // CHECK-NEXT:             %XLA_Retvals.7 = s32[2,2]{1,0} reshape(%reshape.3), metadata={op_name="XLA_Retvals"}
    // CHECK-NEXT:             %XLA_Retvals.8 = s32[2,2]{1,0} copy(%XLA_Retvals.7), sharding={devices=[1,2]<=[2]}, frontend_attributes={xla.sdy.sharding="#sdy.sharding_per_value<[<mesh<[\"_axis_0\"=2]>, [{}, {\"_axis_0\"}]>]>"}, metadata={op_name="XLA_Retvals"}
    // CHECK-NEXT{LITERAL}:    ROOT %XLA_Retvals.9 = (s32[2,2]{1,0}, s32[2,2]{1,0}) tuple(%XLA_Retvals.6, %XLA_Retvals.8), sharding={{devices=[1,2]<=[2]}, {devices=[1,2]<=[2]}}, metadata={op_name="XLA_Retvals"}
  })";

  XlaCompiler::Options compiler_options = DefaultOptions();
  compiler_options.use_shardy_partitioner = true;
  XlaCompiler compiler(compiler_options);

  XlaCompiler::CompileOptions compile_options;
  compile_options.use_tuple_arg = true;
  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(compile_options, "test", std::move(graph),
                                     args, &result));
  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          LoadModuleFromHloProto(result.computation->proto()));
  EXPECT_TRUE(*xla::RunFileCheck(hlo_module->ToString(xla::HloPrintOptions{}),
                                 expected));
}

TEST_F(XlaCompilerTest, DeadNodePruning) {
  // Test that dead/unreachable nodes inside function bodies are correctly
  // pruned and do not trigger XLA compilation errors.
  XlaCompiler compiler(DefaultOptions());

  FunctionDef dead_slice_fn = FunctionDefHelper::Define(
      "DeadSliceFn",
      /*arg_def=*/{"x: float"},
      /*ret_def=*/{"y: float"},
      /*attr_def=*/{},
      /*node_def=*/
      {// Valid path: y = x + x
       {{"y"}, "Add", {"x", "x"}, {{"T", DT_FLOAT}}},
       // Dead path inputs
       {{"slice_begin"},
        "Const",
        {},
        {{"dtype", DT_INT32}, {"value", test::AsScalar<int32_t>(0)}}},
       {{"slice_size"},
        "Const",
        {},
        {{"dtype", DT_INT32}, {"value", test::AsScalar<int32_t>(5)}}},
       // Dead path: Slice x from 0 to 5.
       // x has shape [1], so a slice size of 5 triggers an OOB constraint
       // check if compiled. Since this path is dead, it must be pruned.
       {{"dead_slice"},
        "Slice",
        {"x", "slice_begin", "slice_size"},
        {{"Index", DT_INT32}, {"T", DT_FLOAT}}}});

  TF_ASSERT_OK(flib_def_->AddFunctionDef(dead_slice_fn));

  NameAttrList name_attr;
  name_attr.set_name("DeadSliceFn");

  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_FLOAT;
  args[0].shape = TensorShape({1});

  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileFunction(XlaCompiler::CompileOptions(),
                                        name_attr, args, &result));
}

TEST_F(XlaCompilerTest, CompileFunctionXlaDeterministicFrontendAttribute) {
  XlaCompiler compiler(DefaultOptions());

  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_FLOAT;
  args[0].shape = TensorShape({2});

  // 1. Default FunctionDef without _XlaDeterministic does not set the frontend
  // attribute.
  {
    FunctionDef default_fn = FunctionDefHelper::Define(
        "DefaultAddFn", /*arg_def=*/{"x: float"}, /*ret_def=*/{"y: float"},
        /*attr_def=*/{},
        /*node_def=*/{{{"y"}, "Add", {"x", "x"}, {{"T", DT_FLOAT}}}});
    TF_ASSERT_OK(flib_def_->AddFunctionDef(default_fn));

    NameAttrList name_attr;
    name_attr.set_name("DefaultAddFn");

    XlaCompiler::CompilationResult result;
    TF_ASSERT_OK(compiler.CompileFunction(XlaCompiler::CompileOptions(),
                                          name_attr, args, &result));
    ASSERT_NE(result.computation, nullptr);
    const auto& frontend_attrs =
        result.computation->proto().frontend_attributes().map();
    EXPECT_EQ(frontend_attrs.find(kXlaDeterministicAttr), frontend_attrs.end());
  }

  // 2. FunctionDef with _XlaDeterministic=true sets the frontend attribute.
  {
    FunctionDef det_fn = FunctionDefHelper::Define(
        "DeterministicAddFn", /*arg_def=*/{"x: float"},
        /*ret_def=*/{"y: float"},
        /*attr_def=*/{},
        /*node_def=*/{{{"y"}, "Add", {"x", "x"}, {{"T", DT_FLOAT}}}});
    (*det_fn.mutable_attr())[kXlaDeterministicAttr].set_b(true);
    TF_ASSERT_OK(flib_def_->AddFunctionDef(det_fn));

    NameAttrList name_attr;
    name_attr.set_name("DeterministicAddFn");

    XlaCompiler::CompilationResult result;
    TF_ASSERT_OK(compiler.CompileFunction(XlaCompiler::CompileOptions(),
                                          name_attr, args, &result));
    ASSERT_NE(result.computation, nullptr);
    const auto& frontend_attrs =
        result.computation->proto().frontend_attributes().map();
    auto it = frontend_attrs.find(kXlaDeterministicAttr);
    ASSERT_NE(it, frontend_attrs.end());
    EXPECT_EQ(it->second, "true");
  }

  // 3. NameAttrList with _XlaDeterministic=true also sets the frontend
  // attribute even when FunctionDef does not have the attribute.
  {
    NameAttrList name_attr;
    name_attr.set_name("DefaultAddFn");
    (*name_attr.mutable_attr())[kXlaDeterministicAttr].set_b(true);

    XlaCompiler::CompilationResult result;
    TF_ASSERT_OK(compiler.CompileFunction(XlaCompiler::CompileOptions(),
                                          name_attr, args, &result));
    ASSERT_NE(result.computation, nullptr);
    const auto& frontend_attrs =
        result.computation->proto().frontend_attributes().map();
    auto it = frontend_attrs.find(kXlaDeterministicAttr);
    ASSERT_NE(it, frontend_attrs.end());
    EXPECT_EQ(it->second, "true");
  }
}

TEST_F(XlaCompilerTest, CheckNumerics) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto a = ops::_Arg(scope.WithOpName("A"), DT_FLOAT, 0);
  auto check = ops::CheckNumerics(scope.WithOpName("Check"), a, "check");
  auto ret = ops::_Retval(scope.WithOpName("Ret"), check, 0);
  auto graph = std::make_unique<Graph>(OpRegistry::Global());
  TF_ASSERT_OK(scope.ToGraph(graph.get()));

  std::vector<XlaCompiler::Argument> args(1);
  args[0].kind = XlaCompiler::Argument::kParameter;
  args[0].type = DT_FLOAT;
  args[0].shape = TensorShape({2});

  XlaCompiler compiler(DefaultOptions());
  XlaCompiler::CompilationResult result;
  TF_ASSERT_OK(compiler.CompileGraph(XlaCompiler::CompileOptions(), "test",
                                     std::move(graph), args, &result));
  ASSERT_EQ(result.outputs.size(), 1);
  EXPECT_EQ(result.outputs[0].type, DT_FLOAT);
  EXPECT_EQ(result.outputs[0].shape, TensorShape({2}));
}

TEST_F(XlaCompilerTest,
       XlaCallModuleLoaderPrepareStablehloForLoweringWithoutCompilerShardy) {
  constexpr absl::string_view kMlirModuleStr = R"mlir(
    module @jit_shard_map {
      sdy.mesh @mesh = <["x"=2]>
      func.func public @main(
          %platform_index: tensor<i32>,
          %arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}
      ) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
        %0 = sdy.manual_computation(%platform_index, %arg0)
            in_shardings=[<@mesh, []>, <@mesh, [{"x"}]>]
            out_shardings=[<@mesh, [{"x"}]>]
            manual_axes={"x"} (%inner_platform: tensor<i32>, %arg1: tensor<2xf32>) {
          %1 = "stablehlo.case"(%inner_platform) ({
            %cpu = stablehlo.subtract %arg1, %arg1 : tensor<2xf32>
            stablehlo.return %cpu : tensor<2xf32>
          }, {
            %tpu = stablehlo.add %arg1, %arg1 : tensor<2xf32>
            stablehlo.return %tpu : tensor<2xf32>
          }) : (tensor<i32>) -> tensor<2xf32>
          sdy.return %1 : tensor<2xf32>
        } : (tensor<i32>, tensor<4xf32>) -> tensor<4xf32>
        %2 = stablehlo.tanh %0 : tensor<4xf32>
        return %2 : tensor<4xf32>
      }
    }
  )mlir";

  mlir::MLIRContext context;
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XlaCallModuleLoader> loader,
      XlaCallModuleLoader::Create(&context, /*version=*/10, kMlirModuleStr,
                                  /*disabled_checks=*/{},
                                  /*platforms=*/{"CPU", "TPU"},
                                  /*num_invocation_args=*/1,
                                  /*main_has_token_input_output=*/false,
                                  /*use_shardy_partitioner=*/true));
  TF_ASSERT_OK(loader->SetPlatformIndex("TPU"));
  TF_ASSERT_OK(loader->PrepareStablehloForLowering(
      /*compiler_use_shardy_partitioner=*/false));
  TF_ASSERT_OK_AND_ASSIGN(xla::XlaComputation computation,
                          loader->ToXlaComputation());
  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          LoadModuleFromHloProto(computation.proto()));
  const std::string hlo_text = hlo_module->ToString(xla::HloPrintOptions{});
  EXPECT_FALSE(absl::StrContains(hlo_text, "conditional"));
  EXPECT_FALSE(absl::StrContains(hlo_text, "subtract"));
  EXPECT_FALSE(absl::StrContains(hlo_text, "xla.sdy.GlobalToLocalShape"));
  EXPECT_FALSE(absl::StrContains(hlo_text, "xla.sdy.LocalToGlobalShape"));
  EXPECT_TRUE(absl::StrContains(hlo_text, "SPMDFullToShardShape"));
  EXPECT_TRUE(absl::StrContains(hlo_text, "SPMDShardToFullShape"));

  const xla::HloInstruction* root =
      hlo_module->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), xla::HloOpcode::kGetTupleElement);
  const xla::HloInstruction* tanh = root->operand(0)->operand(0);
  EXPECT_EQ(tanh->opcode(), xla::HloOpcode::kTanh);
  // Propagation is left to the outer GSPMD compilation.
  EXPECT_FALSE(tanh->has_sharding());
}

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

struct SingleOpSpec {
  NodeDef node_def;
  std::vector<XlaCompiler::Argument> args;
  std::vector<DataType> output_dtypes;
};

XlaCompiler::Argument MakeParameterArg(DataType type,
                                       const TensorShape& shape) {
  XlaCompiler::Argument arg;
  arg.kind = XlaCompiler::Argument::kParameter;
  arg.type = type;
  arg.shape = shape;
  return arg;
}

absl::Status CompileSingleOpSpec(XlaCompiler* compiler,
                                 const SingleOpSpec& spec,
                                 XlaCompiler::CompilationResult* result) {
  XlaCompiler::SingleOpCompileArgument single_op_arg;
  single_op_arg.node_def = spec.node_def;
  single_op_arg.output_dtypes = spec.output_dtypes;
  XlaCompiler::CompileOptions compile_options;
  compile_options.always_return_tuple = false;
  return compiler->CompileSingleOp(compile_options, single_op_arg, spec.args,
                                   result);
}

absl::StatusOr<xla::Literal> CompileAndExecuteSingleOp(
    XlaCompiler* compiler, xla::Client* client, const SingleOpSpec& spec,
    absl::Span<const xla::Literal* const> inputs) {
  XlaCompiler::CompilationResult result;
  TF_RETURN_IF_ERROR(CompileSingleOpSpec(compiler, spec, &result));
  std::vector<std::unique_ptr<xla::GlobalData>> owned_data;
  std::vector<xla::GlobalData*> raw_data;
  owned_data.reserve(inputs.size());
  raw_data.reserve(inputs.size());
  for (const xla::Literal* input : inputs) {
    TF_ASSIGN_OR_RETURN(std::unique_ptr<xla::GlobalData> buffer,
                        client->TransferToServer(*input));
    raw_data.push_back(buffer.get());
    owned_data.push_back(std::move(buffer));
  }
  TF_ASSIGN_OR_RETURN(std::unique_ptr<xla::GlobalData> output,
                      client->Execute(*result.computation, raw_data));
  return client->Transfer(*output);
}

SingleOpSpec MakeValidComplexPartSpec(absl::string_view op_name) {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("complex_part", op_name)
               .Input(FakeInput(DT_COMPLEX128))
               .Attr("T", DT_COMPLEX128)
               .Attr("Tout", DT_FLOAT)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_COMPLEX128, TensorShape({2}))};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidReluGradSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("relu_grad", "ReluGrad")
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_FLOAT))
               .Attr("T", DT_FLOAT)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({2, 2})),
               MakeParameterArg(DT_FLOAT, TensorShape({2, 2}))};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidUnarySpec(absl::string_view op_name, DataType dtype,
                                const TensorShape& shape) {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("unary_op", op_name)
               .Input(FakeInput(dtype))
               .Attr("T", dtype)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(dtype, shape)};
  spec.output_dtypes = {dtype};
  return spec;
}

SingleOpSpec MakeValidGatherSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("gather", "Gather")
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Attr("Tparams", DT_FLOAT)
               .Attr("Tindices", DT_INT32)
               .Attr("validate_indices", true)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({3, 2})),
               MakeParameterArg(DT_INT32, TensorShape({2}))};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidMaxPool3DGradSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("max_pool3d_grad", "MaxPool3DGrad")
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_FLOAT))
               .Attr("ksize", std::vector<int32_t>{1, 1, 1, 2, 1})
               .Attr("strides", std::vector<int32_t>{1, 1, 1, 2, 1})
               .Attr("padding", "VALID")
               .Attr("data_format", "NDHWC")
               .Attr("TInput", DT_FLOAT)
               .Attr("T", DT_FLOAT)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({1, 1, 1, 2, 1})),
               MakeParameterArg(DT_FLOAT, TensorShape({1, 1, 1, 1, 1})),
               MakeParameterArg(DT_FLOAT, TensorShape({1, 1, 1, 1, 1}))};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidXlaDotSpec() {
  xla::DotDimensionNumbers dnums;
  dnums.add_lhs_contracting_dimensions(1);
  dnums.add_rhs_contracting_dimensions(0);
  xla::PrecisionConfig precision_config;

  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("xla_dot", "XlaDot")
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_FLOAT))
               .Attr("T", DT_FLOAT)
               .Attr("dimension_numbers", dnums.SerializeAsString())
               .Attr("precision_config", precision_config.SerializeAsString())
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({1, 2})),
               MakeParameterArg(DT_FLOAT, TensorShape({2, 1}))};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidOptimizationBarrierSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("optimization_barrier", "XlaOptimizationBarrier")
               .Input(FakeInput({DT_FLOAT, DT_INT32}))
               .Attr("T", DataTypeVector{DT_FLOAT, DT_INT32})
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({2})),
               MakeParameterArg(DT_INT32, TensorShape({2}))};
  spec.output_dtypes = {DT_FLOAT, DT_INT32};
  return spec;
}

SingleOpSpec MakeValidReducePrecisionSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("reduce_precision", "XlaReducePrecision")
               .Input(FakeInput(DT_FLOAT))
               .Attr("T", DT_FLOAT)
               .Attr("exponent_bits", int64_t{8})
               .Attr("mantissa_bits", int64_t{2})
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({2}))};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidEinsumSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("einsum", "Einsum")
               .Input(FakeInput(2, DT_FLOAT))
               .Attr("equation", "ij,jk->ik")
               .Attr("N", 2)
               .Attr("T", DT_FLOAT)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({1, 2})),
               MakeParameterArg(DT_FLOAT, TensorShape({2, 1}))};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidUnaryEinsumSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("unary_einsum", "Einsum")
               .Input(FakeInput(1, DT_FLOAT))
               .Attr("equation", "ij->ji")
               .Attr("N", 1)
               .Attr("T", DT_FLOAT)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({2, 3}))};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidXlaEinsumSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("xla_einsum", "XlaEinsum")
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_FLOAT))
               .Attr("equation", "ij,jk->ik")
               .Attr("T", DT_FLOAT)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({1, 2})),
               MakeParameterArg(DT_FLOAT, TensorShape({2, 1}))};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

template <typename T>
XlaCompiler::Argument MakeConstantScalarArg(DataType type, T value) {
  XlaCompiler::Argument arg;
  arg.kind = XlaCompiler::Argument::kConstant;
  arg.type = type;
  arg.shape = TensorShape({});
  arg.constant_value = Tensor(type, TensorShape({}));
  arg.constant_value.scalar<T>()() = value;
  arg.initialized = true;
  return arg;
}

SingleOpSpec MakeValidFusedBatchNormV3Spec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("fused_bn_v3", "FusedBatchNormV3")
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_FLOAT))
               .Attr("T", DT_FLOAT)
               .Attr("U", DT_FLOAT)
               .Attr("epsilon", 0.001f)
               .Attr("exponential_avg_factor", 1.0f)
               .Attr("data_format", "NHWC")
               .Attr("is_training", true)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({1, 1, 2, 2})),
               MakeParameterArg(DT_FLOAT, TensorShape({2})),
               MakeParameterArg(DT_FLOAT, TensorShape({2})),
               MakeParameterArg(DT_FLOAT, TensorShape({2})),
               MakeParameterArg(DT_FLOAT, TensorShape({2}))};
  spec.output_dtypes = {DT_FLOAT, DT_FLOAT, DT_FLOAT,
                        DT_FLOAT, DT_FLOAT, DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidFusedBatchNormGradV3Spec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("fused_bn_grad_v3", "FusedBatchNormGradV3")
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_FLOAT))
               .Attr("T", DT_FLOAT)
               .Attr("U", DT_FLOAT)
               .Attr("epsilon", 0.001f)
               .Attr("data_format", "NHWC")
               .Attr("is_training", true)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({1, 1, 2, 2})),
               MakeParameterArg(DT_FLOAT, TensorShape({1, 1, 2, 2})),
               MakeParameterArg(DT_FLOAT, TensorShape({2})),
               MakeParameterArg(DT_FLOAT, TensorShape({2})),
               MakeParameterArg(DT_FLOAT, TensorShape({2})),
               MakeParameterArg(DT_FLOAT, TensorShape({0}))};
  spec.output_dtypes = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidFakeQuantArgsSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("fake_quant_args", "FakeQuantWithMinMaxArgs")
               .Input(FakeInput(DT_FLOAT))
               .Attr("min", 0.0f)
               .Attr("max", 6.0f)
               .Attr("num_bits", 8)
               .Attr("narrow_range", false)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({4}))};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidMatrixDiagPartV3Spec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("matrix_diag_part_v3", "MatrixDiagPartV3")
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Input(FakeInput(DT_FLOAT))
               .Attr("T", DT_FLOAT)
               .Attr("align", "RIGHT_LEFT")
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({2, 3})),
               MakeConstantScalarArg<int32_t>(DT_INT32, 1),
               MakeConstantScalarArg<float>(DT_FLOAT, -1.0f)};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidDiagPartSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("diag_part", "DiagPart")
               .Input(FakeInput(DT_FLOAT))
               .Attr("T", DT_FLOAT)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({2, 2}))};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidMatrixBandPartSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("matrix_band_part", "MatrixBandPart")
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Input(FakeInput(DT_INT32))
               .Attr("T", DT_FLOAT)
               .Attr("Tindex", DT_INT32)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({2, 2})),
               MakeParameterArg(DT_INT32, TensorShape({})),
               MakeParameterArg(DT_INT32, TensorShape({}))};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidBiasAddGradSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("bias_add_grad", "BiasAddGrad")
               .Input(FakeInput(DT_FLOAT))
               .Attr("T", DT_FLOAT)
               .Attr("data_format", "NHWC")
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({2, 2, 1, 2}))};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidSoftmaxSpec(absl::string_view op_name) {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("softmax", op_name)
               .Input(FakeInput(DT_FLOAT))
               .Attr("T", DT_FLOAT)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({1, 2}))};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

XlaCompiler::Argument MakeConstantInt32VectorArg(
    absl::Span<const int32_t> values) {
  XlaCompiler::Argument arg;
  arg.kind = XlaCompiler::Argument::kConstant;
  arg.type = DT_INT32;
  const TensorShape tensor_shape({static_cast<int64_t>(values.size())});
  arg.shape = tensor_shape;
  arg.constant_value = Tensor(DT_INT32, tensor_shape);
  auto flat = arg.constant_value.flat<int32_t>();
  for (int i = 0; i < values.size(); ++i) {
    flat(i) = values[i];
  }
  arg.initialized = true;
  return arg;
}

XlaCompiler::Argument MakeConstantInt32MatrixArg(
    int rows, int cols, absl::Span<const int32_t> values) {
  XlaCompiler::Argument arg;
  arg.kind = XlaCompiler::Argument::kConstant;
  arg.type = DT_INT32;
  const TensorShape tensor_shape({rows, cols});
  arg.shape = tensor_shape;
  arg.constant_value = Tensor(DT_INT32, tensor_shape);
  auto flat = arg.constant_value.flat<int32_t>();
  for (int i = 0; i < values.size(); ++i) {
    flat(i) = values[i];
  }
  arg.initialized = true;
  return arg;
}

absl::Status RegisterBinaryFloatFunc(FunctionLibraryDefinition* flib_def,
                                     absl::string_view name,
                                     absl::string_view op_kind,
                                     DataType out_dtype) {
  Scope scope = Scope::NewRootScope().ExitOnError();
  auto x = ops::_Arg(scope.WithOpName("x"), DT_FLOAT, 0);
  auto y = ops::_Arg(scope.WithOpName("y"), DT_FLOAT, 1);
  Output out;
  if (op_kind == "Add") {
    out = ops::Add(scope.WithOpName("out"), x, y);
  } else if (op_kind == "Greater") {
    out = ops::Greater(scope.WithOpName("out"), x, y);
  } else {
    out = ops::Less(scope.WithOpName("out"), x, y);
  }
  ops::_Retval(scope.WithOpName("ret"), out, 0);
  auto graph = std::make_unique<Graph>(OpRegistry::Global());
  TF_RETURN_IF_ERROR(scope.ToGraph(graph.get()));
  FunctionDef fdef;
  TF_RETURN_IF_ERROR(GraphToFunctionDef(*graph, std::string(name), &fdef));
  return flib_def->AddFunctionDef(fdef);
}

SingleOpSpec MakeValidXlaConvSpec() {
  xla::ConvolutionDimensionNumbers dnums;
  dnums.set_input_batch_dimension(0);
  dnums.set_input_feature_dimension(1);
  dnums.add_input_spatial_dimensions(2);
  dnums.set_output_batch_dimension(0);
  dnums.set_output_feature_dimension(1);
  dnums.add_output_spatial_dimensions(2);
  dnums.set_kernel_output_feature_dimension(0);
  dnums.set_kernel_input_feature_dimension(1);
  dnums.add_kernel_spatial_dimensions(2);
  xla::PrecisionConfig precision_config;

  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("xla_conv", "XlaConv")
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Input(FakeInput(DT_INT32))
               .Input(FakeInput(DT_INT32))
               .Input(FakeInput(DT_INT32))
               .Input(FakeInput(DT_INT32))
               .Attr("T", DT_FLOAT)
               .Attr("Tindices", DT_INT32)
               .Attr("dimension_numbers", dnums.SerializeAsString())
               .Attr("precision_config", precision_config.SerializeAsString())
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({1, 1, 4})),
               MakeParameterArg(DT_FLOAT, TensorShape({1, 1, 2})),
               MakeConstantInt32VectorArg({1}),
               MakeConstantInt32MatrixArg(1, 2, {2, 1}),
               MakeConstantInt32VectorArg({1}),
               MakeConstantInt32VectorArg({2}),
               MakeConstantScalarArg<int32_t>(DT_INT32, 1)};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidXlaDynamicSliceSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("xla_dynamic_slice", "XlaDynamicSlice")
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Input(FakeInput(DT_INT32))
               .Attr("T", DT_FLOAT)
               .Attr("Tindices", DT_INT32)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({4})),
               MakeParameterArg(DT_INT32, TensorShape({1})),
               MakeConstantInt32VectorArg({2})};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidXlaRngBitGeneratorSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("xla_rng", "XlaRngBitGenerator")
               .Input(FakeInput(DT_INT32))
               .Input(FakeInput(DT_UINT64))
               .Input(FakeInput(DT_INT32))
               .Attr("dtype", DT_UINT32)
               .Attr("Tshape", DT_INT32)
               .Finalize(&spec.node_def));
  spec.args = {MakeConstantScalarArg<int32_t>(DT_INT32, RNG_ALG_PHILOX),
               MakeParameterArg(DT_UINT64, TensorShape({3})),
               MakeConstantInt32VectorArg({4})};
  spec.output_dtypes = {DT_UINT64, DT_UINT32};
  return spec;
}

SingleOpSpec MakeValidXlaAllReduceSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("xla_all_reduce", "XlaAllReduce")
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Attr("T", DT_FLOAT)
               .Attr("reduce_op", "Mean")
               .Attr("mode", "CrossReplica")
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({2})),
               MakeConstantInt32MatrixArg(1, 2, {0, 1})};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidXlaReduceScatterSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("xla_reduce_scatter", "XlaReduceScatter")
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Input(FakeInput(DT_INT32))
               .Attr("T", DT_FLOAT)
               .Attr("reduce_op", "Add")
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({2, 2})),
               MakeConstantInt32MatrixArg(1, 2, {0, 1}),
               MakeConstantScalarArg<int32_t>(DT_INT32, 0)};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

TEST_F(XlaCompilerTest, RealAndImagConvertToRequestedOutputType) {
  XlaCompiler compiler(DefaultOptions());
  const SingleOpSpec real_to_float = MakeValidComplexPartSpec("Real");
  xla::Literal input = xla::LiteralUtil::CreateR1<std::complex<double>>(
      {std::complex<double>(1.5, -2.5), std::complex<double>(-3.25, 4.75)});

  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal real_f32,
      CompileAndExecuteSingleOp(&compiler, client_, real_to_float, {&input}));
  EXPECT_EQ(real_f32.shape().element_type(), xla::F32);
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<float>({1.5f, -3.25f}), real_f32));

  const SingleOpSpec imag_to_float = MakeValidComplexPartSpec("Imag");
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal imag_f32,
      CompileAndExecuteSingleOp(&compiler, client_, imag_to_float, {&input}));
  EXPECT_EQ(imag_f32.shape().element_type(), xla::F32);
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<float>({-2.5f, 4.75f}), imag_f32));

  // Mutate only Tout and output_dtypes to DT_DOUBLE to verify full-precision
  // output is preserved when requested.
  SingleOpSpec real_to_double = real_to_float;
  (*real_to_double.node_def.mutable_attr())["Tout"].set_type(DT_DOUBLE);
  real_to_double.output_dtypes = {DT_DOUBLE};
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal real_f64,
      CompileAndExecuteSingleOp(&compiler, client_, real_to_double, {&input}));
  EXPECT_EQ(real_f64.shape().element_type(), xla::F64);
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<double>({1.5, -3.25}), real_f64));
}

TEST_F(XlaCompilerTest, ReluAndReluGradKernelsExecuteAndValidate) {
  XlaCompiler compiler(DefaultOptions());

  const SingleOpSpec relu_spec =
      MakeValidUnarySpec("Relu", DT_FLOAT, TensorShape({3}));
  xla::Literal activations_in =
      xla::LiteralUtil::CreateR1<float>({-2.0f, 0.0f, 8.0f});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal relu_out,
      CompileAndExecuteSingleOp(&compiler, client_, relu_spec,
                                {&activations_in}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<float>({0.0f, 0.0f, 8.0f}), relu_out));

  SingleOpSpec relu6_spec = relu_spec;
  relu6_spec.node_def.set_op("Relu6");
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal relu6_out,
      CompileAndExecuteSingleOp(&compiler, client_, relu6_spec,
                                {&activations_in}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<float>({0.0f, 0.0f, 6.0f}), relu6_out));

  const SingleOpSpec grad_baseline = MakeValidReluGradSpec();
  xla::Literal gradients =
      xla::LiteralUtil::CreateR2<float>({{1.0f, 2.0f}, {3.0f, 4.0f}});
  xla::Literal features =
      xla::LiteralUtil::CreateR2<float>({{-1.0f, 0.0f}, {0.5f, 2.0f}});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal actual,
      CompileAndExecuteSingleOp(&compiler, client_, grad_baseline,
                                {&gradients, &features}));
  xla::Literal expected =
      xla::LiteralUtil::CreateR2<float>({{0.0f, 0.0f}, {3.0f, 4.0f}});
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(expected, actual));

  SingleOpSpec mismatched_features = grad_baseline;
  mismatched_features.args[1].shape = TensorShape({4});
  XlaCompiler::CompilationResult result;
  EXPECT_THAT(
      CompileSingleOpSpec(&compiler, mismatched_features, &result),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Inputs to ReluGrad must have the same size")));
}

TEST_F(XlaCompilerTest, SelectPreventGradientAndIfftExecute) {
  XlaCompiler compiler(DefaultOptions());

  SingleOpSpec select_spec;
  TF_ASSERT_OK(NodeDefBuilder("select", "Select")
                   .Input(FakeInput(DT_BOOL))
                   .Input(FakeInput(DT_FLOAT))
                   .Input(FakeInput(DT_FLOAT))
                   .Attr("T", DT_FLOAT)
                   .Finalize(&select_spec.node_def));
  select_spec.args = {MakeParameterArg(DT_BOOL, TensorShape({2})),
                      MakeParameterArg(DT_FLOAT, TensorShape({2, 2})),
                      MakeParameterArg(DT_FLOAT, TensorShape({2, 2}))};
  select_spec.output_dtypes = {DT_FLOAT};

  xla::Literal cond = xla::LiteralUtil::CreateR1<bool>({true, false});
  xla::Literal then_val =
      xla::LiteralUtil::CreateR2<float>({{1.0f, 2.0f}, {3.0f, 4.0f}});
  xla::Literal else_val =
      xla::LiteralUtil::CreateR2<float>({{10.0f, 20.0f}, {30.0f, 40.0f}});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal selected,
      CompileAndExecuteSingleOp(&compiler, client_, select_spec,
                                {&cond, &then_val, &else_val}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR2<float>({{1.0f, 2.0f}, {30.0f, 40.0f}}),
      selected));

  SingleOpSpec prevent_grad =
      MakeValidUnarySpec("PreventGradient", DT_FLOAT, TensorShape({2}));
  xla::Literal vec = xla::LiteralUtil::CreateR1<float>({3.5f, -7.0f});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal forwarded,
      CompileAndExecuteSingleOp(&compiler, client_, prevent_grad, {&vec}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(vec, forwarded));

  SingleOpSpec ifft_spec;
  TF_ASSERT_OK(NodeDefBuilder("ifft", "IFFT")
                   .Input(FakeInput(DT_COMPLEX64))
                   .Attr("Tcomplex", DT_COMPLEX64)
                   .Finalize(&ifft_spec.node_def));
  ifft_spec.args = {MakeParameterArg(DT_COMPLEX64, TensorShape({2}))};
  ifft_spec.output_dtypes = {DT_COMPLEX64};
  xla::Literal freq = xla::LiteralUtil::CreateR1<std::complex<float>>(
      {std::complex<float>(3.0f, 0.0f), std::complex<float>(-1.0f, 0.0f)});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal time_signal,
      CompileAndExecuteSingleOp(&compiler, client_, ifft_spec, {&freq}));
  EXPECT_TRUE(xla::LiteralTestUtil::Near(
      xla::LiteralUtil::CreateR1<std::complex<float>>(
          {std::complex<float>(1.0f, 0.0f), std::complex<float>(2.0f, 0.0f)}),
      time_signal, xla::ErrorSpec(1e-5f)));
}

TEST_F(XlaCompilerTest, UnaryMathKernelsExecute) {
  XlaCompiler compiler(DefaultOptions());

  const SingleOpSpec reciprocal_spec =
      MakeValidUnarySpec("Reciprocal", DT_FLOAT, TensorShape({2}));
  xla::Literal recip_in = xla::LiteralUtil::CreateR1<float>({2.0f, -4.0f});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal recip_out,
      CompileAndExecuteSingleOp(&compiler, client_, reciprocal_spec,
                                {&recip_in}));
  EXPECT_TRUE(xla::LiteralTestUtil::Near(
      xla::LiteralUtil::CreateR1<float>({0.5f, -0.25f}), recip_out,
      xla::ErrorSpec(1e-5f)));

  XlaCompiler::Options tpu_options = DefaultOptions();
  tpu_options.device_type = DeviceType(DEVICE_TPU_XLA_JIT);
  XlaCompiler tpu_compiler(tpu_options);
  const SingleOpSpec int_reciprocal_spec =
      MakeValidUnarySpec("Reciprocal", DT_INT64, TensorShape({3}));
  xla::Literal int_recip_in = xla::LiteralUtil::CreateR1<int64_t>({1, -1, 2});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal int_recip_out,
      CompileAndExecuteSingleOp(&tpu_compiler, client_, int_reciprocal_spec,
                                {&int_recip_in}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<int64_t>({1, -1, 0}), int_recip_out));

  SingleOpSpec sigmoid_spec = reciprocal_spec;
  sigmoid_spec.node_def.set_op("Sigmoid");
  xla::Literal zero_and_inf = xla::LiteralUtil::CreateR1<float>(
      {0.0f, std::numeric_limits<float>::infinity()});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal sigmoid_out,
      CompileAndExecuteSingleOp(&compiler, client_, sigmoid_spec,
                                {&zero_and_inf}));
  EXPECT_TRUE(xla::LiteralTestUtil::Near(
      xla::LiteralUtil::CreateR1<float>({0.5f, 1.0f}), sigmoid_out,
      xla::ErrorSpec(1e-5f)));

  const SingleOpSpec acosh_spec =
      MakeValidUnarySpec("Acosh", DT_COMPLEX64, TensorShape({2}));
  xla::Literal acosh_in = xla::LiteralUtil::CreateR1<std::complex<float>>(
      {std::complex<float>(0.0f, 0.2f), std::complex<float>(0.4f, 0.5f)});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal acosh_out,
      CompileAndExecuteSingleOp(&compiler, client_, acosh_spec, {&acosh_in}));
  EXPECT_TRUE(xla::LiteralTestUtil::Near(
      xla::LiteralUtil::CreateR1<std::complex<float>>(
          {std::acosh(std::complex<float>(0.0f, 0.2f)),
           std::acosh(std::complex<float>(0.4f, 0.5f))}),
      acosh_out, xla::ErrorSpec(1e-4f)));
}

TEST_F(XlaCompilerTest, GatherValidatesParamsRank) {
  XlaCompiler compiler(DefaultOptions());
  const SingleOpSpec baseline = MakeValidGatherSpec();

  xla::Literal params = xla::LiteralUtil::CreateR2<float>(
      {{10.0f, 20.0f}, {30.0f, 40.0f}, {50.0f, 60.0f}});
  xla::Literal indices = xla::LiteralUtil::CreateR1<int32_t>({2, 0});
  TF_ASSERT_OK_AND_ASSIGN(xla::Literal actual, CompileAndExecuteSingleOp(
                                                   &compiler, client_, baseline,
                                                   {&params, &indices}));
  xla::Literal expected =
      xla::LiteralUtil::CreateR2<float>({{50.0f, 60.0f}, {10.0f, 20.0f}});
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(expected, actual));

  // Mutate only params to rank 0 to verify two-input Gather rejects scalar
  // params cleanly instead of indexing into an empty dimension list.
  SingleOpSpec scalar_params = baseline;
  scalar_params.args[0].shape = TensorShape({});
  XlaCompiler::CompilationResult result;
  EXPECT_THAT(
      CompileSingleOpSpec(&compiler, scalar_params, &result),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Shape must be at least rank 1 but is rank 0")));
}

TEST_F(XlaCompilerTest, MaxPool3DGradSupportsMixedInputAndGradientTypes) {
  XlaCompiler compiler(DefaultOptions());
  const SingleOpSpec baseline = MakeValidMaxPool3DGradSpec();

  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal orig_input_f32,
      xla::LiteralUtil::CreateR1<float>({1.0f, 5.0f}).Reshape({1, 1, 1, 2, 1}));
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal orig_output_f32,
      xla::LiteralUtil::CreateR1<float>({5.0f}).Reshape({1, 1, 1, 1, 1}));
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal grad_f32,
      xla::LiteralUtil::CreateR1<float>({7.0f}).Reshape({1, 1, 1, 1, 1}));
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal expected,
      xla::LiteralUtil::CreateR1<float>({0.0f, 7.0f}).Reshape({1, 1, 1, 2, 1}));

  TF_ASSERT_OK_AND_ASSIGN(xla::Literal actual_f32,
                          CompileAndExecuteSingleOp(
                              &compiler, client_, baseline,
                              {&orig_input_f32, &orig_output_f32, &grad_f32}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(expected, actual_f32));

  // Mutate TInput to DT_BFLOAT16 while keeping T as DT_FLOAT on grad and
  // output.
  SingleOpSpec mixed_types = baseline;
  (*mixed_types.node_def.mutable_attr())["TInput"].set_type(DT_BFLOAT16);
  mixed_types.args[0].type = DT_BFLOAT16;
  mixed_types.args[1].type = DT_BFLOAT16;
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal orig_input_bf16,
      xla::LiteralUtil::CreateR1<bfloat16>({bfloat16(1.0f), bfloat16(5.0f)})
          .Reshape({1, 1, 1, 2, 1}));
  TF_ASSERT_OK_AND_ASSIGN(xla::Literal orig_output_bf16,
                          xla::LiteralUtil::CreateR1<bfloat16>({bfloat16(5.0f)})
                              .Reshape({1, 1, 1, 1, 1}));
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal actual_mixed,
      CompileAndExecuteSingleOp(
          &compiler, client_, mixed_types,
          {&orig_input_bf16, &orig_output_bf16, &grad_f32}));
  EXPECT_EQ(actual_mixed.shape().element_type(), xla::F32);
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(expected, actual_mixed));
}

TEST_F(XlaCompilerTest, AvgPool3DExecutes) {
  XlaCompiler compiler(DefaultOptions());

  SingleOpSpec avg_pool3d;
  TF_ASSERT_OK(NodeDefBuilder("avg_pool3d", "AvgPool3D")
                   .Input(FakeInput(DT_FLOAT))
                   .Attr("ksize", std::vector<int32_t>{1, 1, 1, 2, 1})
                   .Attr("strides", std::vector<int32_t>{1, 1, 1, 2, 1})
                   .Attr("padding", "VALID")
                   .Attr("data_format", "NDHWC")
                   .Attr("T", DT_FLOAT)
                   .Finalize(&avg_pool3d.node_def));
  avg_pool3d.args = {MakeParameterArg(DT_FLOAT, TensorShape({1, 1, 1, 2, 1}))};
  avg_pool3d.output_dtypes = {DT_FLOAT};
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal pool_in,
      xla::LiteralUtil::CreateR1<float>({2.0f, 6.0f}).Reshape({1, 1, 1, 2, 1}));
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal pool_expected,
      xla::LiteralUtil::CreateR1<float>({4.0f}).Reshape({1, 1, 1, 1, 1}));
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal pool_out,
      CompileAndExecuteSingleOp(&compiler, client_, avg_pool3d, {&pool_in}));
  EXPECT_TRUE(xla::LiteralTestUtil::Near(pool_expected, pool_out,
                                         xla::ErrorSpec(1e-5f)));
}

TEST_F(XlaCompilerTest, XlaDotExecutes) {
  XlaCompiler compiler(DefaultOptions());
  const SingleOpSpec dot_baseline = MakeValidXlaDotSpec();

  xla::Literal lhs_f32 = xla::LiteralUtil::CreateR2<float>({{2.0f, 3.0f}});
  xla::Literal rhs_f32 = xla::LiteralUtil::CreateR2<float>({{4.0f}, {5.0f}});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal dot_out,
      CompileAndExecuteSingleOp(&compiler, client_, dot_baseline,
                                {&lhs_f32, &rhs_f32}));
  EXPECT_TRUE(
      xla::LiteralTestUtil::Near(xla::LiteralUtil::CreateR2<float>({{23.0f}}),
                                 dot_out, xla::ErrorSpec(1e-5f)));

  // Mutate baseline XlaDot into XlaDotV2 accumulating bfloat16 inputs into
  // float output.
  SingleOpSpec dot_v2 = dot_baseline;
  dot_v2.node_def.set_op("XlaDotV2");
  (*dot_v2.node_def.mutable_attr()).erase("T");
  (*dot_v2.node_def.mutable_attr())["LhsT"].set_type(DT_BFLOAT16);
  (*dot_v2.node_def.mutable_attr())["RhsT"].set_type(DT_BFLOAT16);
  (*dot_v2.node_def.mutable_attr())["preferred_element_type"].set_type(
      DT_FLOAT);
  dot_v2.args[0].type = DT_BFLOAT16;
  dot_v2.args[1].type = DT_BFLOAT16;
  xla::Literal lhs_bf16 =
      xla::LiteralUtil::CreateR2<bfloat16>({{bfloat16(2.0f), bfloat16(3.0f)}});
  xla::Literal rhs_bf16 = xla::LiteralUtil::CreateR2<bfloat16>(
      {{bfloat16(4.0f)}, {bfloat16(5.0f)}});
  TF_ASSERT_OK_AND_ASSIGN(xla::Literal dot_v2_out,
                          CompileAndExecuteSingleOp(&compiler, client_, dot_v2,
                                                    {&lhs_bf16, &rhs_bf16}));
  EXPECT_EQ(dot_v2_out.shape().element_type(), xla::F32);
  EXPECT_TRUE(
      xla::LiteralTestUtil::Near(xla::LiteralUtil::CreateR2<float>({{23.0f}}),
                                 dot_v2_out, xla::ErrorSpec(1e-5f)));
}

TEST_F(XlaCompilerTest, ReplicaIdAndOptimizationBarrierExecute) {
  XlaCompiler compiler(DefaultOptions());

  SingleOpSpec replica_id_spec;
  TF_ASSERT_OK(NodeDefBuilder("replica_id", "XlaReplicaId")
                   .Finalize(&replica_id_spec.node_def));
  replica_id_spec.output_dtypes = {DT_INT32};
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal replica_id,
      CompileAndExecuteSingleOp(&compiler, client_, replica_id_spec, {}));
  EXPECT_EQ(replica_id.shape().element_type(), xla::S32);
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR0<int32_t>(0), replica_id));

  const SingleOpSpec barrier_spec = MakeValidOptimizationBarrierSpec();
  XlaCompiler::CompilationResult barrier_compiled;
  TF_ASSERT_OK(CompileSingleOpSpec(&compiler, barrier_spec, &barrier_compiled));
  TF_ASSERT_OK_AND_ASSIGN(
      auto hlo_module,
      LoadModuleFromHloProto(barrier_compiled.computation->proto()));
  EXPECT_TRUE(absl::StrContains(hlo_module->ToString(xla::HloPrintOptions{}),
                                "opt-barrier"));

  xla::Literal in_f32 = xla::LiteralUtil::CreateR1<float>({1.5f, -2.5f});
  xla::Literal in_s32 = xla::LiteralUtil::CreateR1<int32_t>({7, -9});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal barrier_out,
      CompileAndExecuteSingleOp(&compiler, client_, barrier_spec,
                                {&in_f32, &in_s32}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::MakeTuple({&in_f32, &in_s32}), barrier_out));
}

TEST_F(XlaCompilerTest, XlaReducePrecisionQuantizesAndClampsLargeBitWidths) {
  XlaCompiler compiler(DefaultOptions());
  const SingleOpSpec baseline = MakeValidReducePrecisionSpec();

  xla::Literal input = xla::LiteralUtil::CreateR1<float>({1.3125f, -1.6875f});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal quantized,
      CompileAndExecuteSingleOp(&compiler, client_, baseline, {&input}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<float>({1.25f, -1.75f}), quantized));

  // Mutate bit-width attributes beyond 32-bit int range to verify they saturate
  // to INT_MAX rather than truncating modulo 2^32.
  SingleOpSpec clamped = baseline;
  constexpr int64_t kLargeBits = int64_t{1} << 40;
  (*clamped.node_def.mutable_attr())["exponent_bits"].set_i(kLargeBits);
  (*clamped.node_def.mutable_attr())["mantissa_bits"].set_i(kLargeBits);
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal unquantized,
      CompileAndExecuteSingleOp(&compiler, client_, clamped, {&input}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(input, unquantized));
}

TEST_F(XlaCompilerTest, EinsumAndXlaEinsumValidateAndExecute) {
  XlaCompiler compiler(DefaultOptions());

  xla::Literal lhs = xla::LiteralUtil::CreateR2<float>({{2.0f, 3.0f}});
  xla::Literal rhs = xla::LiteralUtil::CreateR2<float>({{4.0f}, {5.0f}});
  const SingleOpSpec binary_einsum = MakeValidEinsumSpec();
  TF_ASSERT_OK_AND_ASSIGN(xla::Literal binary_out,
                          CompileAndExecuteSingleOp(
                              &compiler, client_, binary_einsum, {&lhs, &rhs}));
  EXPECT_TRUE(
      xla::LiteralTestUtil::Near(xla::LiteralUtil::CreateR2<float>({{23.0f}}),
                                 binary_out, xla::ErrorSpec(1e-5f)));

  const SingleOpSpec xla_einsum = MakeValidXlaEinsumSpec();
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal xla_einsum_out,
      CompileAndExecuteSingleOp(&compiler, client_, xla_einsum, {&lhs, &rhs}));
  EXPECT_TRUE(
      xla::LiteralTestUtil::Near(xla::LiteralUtil::CreateR2<float>({{23.0f}}),
                                 xla_einsum_out, xla::ErrorSpec(1e-5f)));

  const SingleOpSpec unary_einsum = MakeValidUnaryEinsumSpec();
  xla::Literal matrix = xla::LiteralUtil::CreateR2<float>(
      {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal transposed,
      CompileAndExecuteSingleOp(&compiler, client_, unary_einsum, {&matrix}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR2<float>(
          {{1.0f, 4.0f}, {2.0f, 5.0f}, {3.0f, 6.0f}}),
      transposed));

  // Mutate only the unary equation to include a comma and verify compilation
  // rejects two-operand notation when given a single input.
  SingleOpSpec unary_with_comma = unary_einsum;
  (*unary_with_comma.node_def.mutable_attr())["equation"].set_s("ij,jk->ik");
  XlaCompiler::CompilationResult result;
  EXPECT_THAT(CompileSingleOpSpec(&compiler, unary_with_comma, &result),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected equation without ','")));

  SingleOpSpec three_input_einsum;
  TF_ASSERT_OK(NodeDefBuilder("three_input_einsum", "Einsum")
                   .Input(FakeInput(3, DT_FLOAT))
                   .Attr("equation", "ij,jk,kl->il")
                   .Attr("N", 3)
                   .Attr("T", DT_FLOAT)
                   .Finalize(&three_input_einsum.node_def));
  three_input_einsum.args = {MakeParameterArg(DT_FLOAT, TensorShape({2, 2})),
                             MakeParameterArg(DT_FLOAT, TensorShape({2, 2})),
                             MakeParameterArg(DT_FLOAT, TensorShape({2, 2}))};
  three_input_einsum.output_dtypes = {DT_FLOAT};
  EXPECT_THAT(CompileSingleOpSpec(&compiler, three_input_einsum, &result),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected either 1 or 2 inputs")));
}

TEST_F(XlaCompilerTest, FusedBatchNormV3AndGradV3EmitExpectedReserveSpaces) {
  XlaCompiler compiler(DefaultOptions());

  const SingleOpSpec bn_v3 = MakeValidFusedBatchNormV3Spec();
  XlaCompiler::CompilationResult bn_result;
  TF_ASSERT_OK(CompileSingleOpSpec(&compiler, bn_v3, &bn_result));
  ASSERT_EQ(bn_result.outputs.size(), 6);
  EXPECT_EQ(bn_result.outputs[5].type, DT_FLOAT);
  EXPECT_EQ(bn_result.outputs[5].shape, TensorShape({0}));
  EXPECT_TRUE(xla::ShapeUtil::Equal(
      xla::ShapeUtil::MakeShape(xla::F32, {0}),
      xla::ShapeUtil::GetTupleElementShape(bn_result.xla_output_shape, 5)));

  TF_ASSERT_OK_AND_ASSIGN(xla::Literal x_in, xla::LiteralUtil::CreateR1<float>(
                                                 {1.0f, 2.0f, 3.0f, 4.0f})
                                                 .Reshape({1, 1, 2, 2}));
  xla::Literal scale = xla::LiteralUtil::CreateR1<float>({1.0f, 1.0f});
  xla::Literal offset = xla::LiteralUtil::CreateR1<float>({0.0f, 0.0f});
  xla::Literal mean = xla::LiteralUtil::CreateR1<float>({0.0f, 0.0f});
  xla::Literal variance = xla::LiteralUtil::CreateR1<float>({1.0f, 1.0f});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal bn_out,
      CompileAndExecuteSingleOp(&compiler, client_, bn_v3,
                                {&x_in, &scale, &offset, &mean, &variance}));
  EXPECT_TRUE(xla::ShapeUtil::Equal(xla::ShapeUtil::MakeShape(xla::F32, {0}),
                                    bn_out.shape().tuple_shapes(5)));

  // Mutate reserve-space dtype U to DT_BFLOAT16 to confirm reserve_space_3
  // honors expected_output_dtype(5) instead of defaulting to float.
  SingleOpSpec bn_v3_bf16 = bn_v3;
  (*bn_v3_bf16.node_def.mutable_attr())["U"].set_type(DT_BFLOAT16);
  bn_v3_bf16.args[1].type = DT_BFLOAT16;
  bn_v3_bf16.args[2].type = DT_BFLOAT16;
  bn_v3_bf16.args[3].type = DT_BFLOAT16;
  bn_v3_bf16.args[4].type = DT_BFLOAT16;
  bn_v3_bf16.output_dtypes = {DT_FLOAT,    DT_BFLOAT16, DT_BFLOAT16,
                              DT_BFLOAT16, DT_BFLOAT16, DT_BFLOAT16};
  XlaCompiler::CompilationResult bf16_result;
  TF_ASSERT_OK(CompileSingleOpSpec(&compiler, bn_v3_bf16, &bf16_result));
  ASSERT_EQ(bf16_result.outputs.size(), 6);
  EXPECT_EQ(bf16_result.outputs[5].type, DT_BFLOAT16);
  EXPECT_EQ(bf16_result.outputs[5].shape, TensorShape({0}));
  EXPECT_TRUE(xla::ShapeUtil::Equal(
      xla::ShapeUtil::MakeShape(xla::BF16, {0}),
      xla::ShapeUtil::GetTupleElementShape(bf16_result.xla_output_shape, 5)));

  const SingleOpSpec bn_grad_v3 = MakeValidFusedBatchNormGradV3Spec();
  XlaCompiler::CompilationResult grad_result;
  TF_ASSERT_OK(CompileSingleOpSpec(&compiler, bn_grad_v3, &grad_result));
  ASSERT_EQ(grad_result.outputs.size(), 5);
  EXPECT_EQ(grad_result.outputs[3].type, DT_FLOAT);
  EXPECT_EQ(grad_result.outputs[3].shape, TensorShape({0}));
  EXPECT_EQ(grad_result.outputs[4].type, DT_FLOAT);
  EXPECT_EQ(grad_result.outputs[4].shape, TensorShape({0}));
}

TEST_F(XlaCompilerTest, FakeQuantWithMinMaxArgsExecutesAndValidatesNumBits) {
  XlaCompiler compiler(DefaultOptions());
  const SingleOpSpec baseline = MakeValidFakeQuantArgsSpec();

  xla::Literal input =
      xla::LiteralUtil::CreateR1<float>({-1.0f, 0.0f, 3.0f, 7.0f});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal actual,
      CompileAndExecuteSingleOp(&compiler, client_, baseline, {&input}));
  EXPECT_TRUE(xla::LiteralTestUtil::Near(
      xla::LiteralUtil::CreateR1<float>({0.0f, 0.0f, 3.0f, 6.0f}), actual,
      xla::ErrorSpec(0.05f)));

  SingleOpSpec bad_bits = baseline;
  (*bad_bits.node_def.mutable_attr())["num_bits"].set_i(1);
  XlaCompiler::CompilationResult result;
  EXPECT_THAT(CompileSingleOpSpec(&compiler, bad_bits, &result),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("num_bits is out of range")));
}

TEST_F(XlaCompilerTest, MatrixDiagPartV3AndDiagPartExecuteAndValidate) {
  XlaCompiler compiler(DefaultOptions());

  const SingleOpSpec diag_v3 = MakeValidMatrixDiagPartV3Spec();
  xla::Literal matrix = xla::LiteralUtil::CreateR2<float>(
      {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal diag_v3_out,
      CompileAndExecuteSingleOp(&compiler, client_, diag_v3, {&matrix}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<float>({2.0f, 6.0f}), diag_v3_out));

  const SingleOpSpec diag_part_baseline = MakeValidDiagPartSpec();
  xla::Literal sq =
      xla::LiteralUtil::CreateR2<float>({{1.0f, 2.0f}, {3.0f, 4.0f}});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal diag_out,
      CompileAndExecuteSingleOp(&compiler, client_, diag_part_baseline, {&sq}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<float>({1.0f, 4.0f}), diag_out));

  SingleOpSpec odd_rank = diag_part_baseline;
  odd_rank.args[0].shape = TensorShape({2, 2, 2});
  XlaCompiler::CompilationResult result;
  EXPECT_THAT(CompileSingleOpSpec(&compiler, odd_rank, &result),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected non-zero even rank >= 2")));
}

TEST_F(XlaCompilerTest, MatrixBandPartExecutesAndSupportsNegativeBounds) {
  XlaCompiler compiler(DefaultOptions());
  const SingleOpSpec baseline = MakeValidMatrixBandPartSpec();

  xla::Literal matrix =
      xla::LiteralUtil::CreateR2<float>({{1.0f, 2.0f}, {3.0f, 4.0f}});
  xla::Literal one = xla::LiteralUtil::CreateR0<int32_t>(1);
  xla::Literal zero = xla::LiteralUtil::CreateR0<int32_t>(0);
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal lower_tri,
      CompileAndExecuteSingleOp(&compiler, client_, baseline,
                                {&matrix, &one, &zero}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR2<float>({{1.0f, 0.0f}, {3.0f, 4.0f}}),
      lower_tri));

  xla::Literal neg_one = xla::LiteralUtil::CreateR0<int32_t>(-1);
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal all_lower,
      CompileAndExecuteSingleOp(&compiler, client_, baseline,
                                {&matrix, &neg_one, &zero}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR2<float>({{1.0f, 0.0f}, {3.0f, 4.0f}}),
      all_lower));

  SingleOpSpec rank1 = baseline;
  rank1.args[0].shape = TensorShape({4});
  XlaCompiler::CompilationResult result;
  EXPECT_THAT(CompileSingleOpSpec(&compiler, rank1, &result),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("input must be at least 2-dim")));
}

TEST_F(XlaCompilerTest, BiasAddGradSupportsNhwcAndNchw) {
  XlaCompiler compiler(DefaultOptions());
  const SingleOpSpec nhwc = MakeValidBiasAddGradSpec();

  TF_ASSERT_OK_AND_ASSIGN(xla::Literal backprop,
                          xla::LiteralUtil::CreateR1<float>(
                              {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f})
                              .Reshape({2, 2, 1, 2}));
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal nhwc_out,
      CompileAndExecuteSingleOp(&compiler, client_, nhwc, {&backprop}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<float>({16.0f, 20.0f}), nhwc_out));

  SingleOpSpec nchw = nhwc;
  (*nchw.node_def.mutable_attr())["data_format"].set_s("NCHW");
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal nchw_out,
      CompileAndExecuteSingleOp(&compiler, client_, nchw, {&backprop}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<float>({14.0f, 22.0f}), nchw_out));
}

TEST_F(XlaCompilerTest, SoftmaxAndLogSoftmaxExecuteAndValidateRank) {
  XlaCompiler compiler(DefaultOptions());
  const SingleOpSpec softmax_spec = MakeValidSoftmaxSpec("Softmax");

  xla::Literal logits = xla::LiteralUtil::CreateR2<float>({{0.0f, 0.0f}});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal probs,
      CompileAndExecuteSingleOp(&compiler, client_, softmax_spec, {&logits}));
  EXPECT_TRUE(xla::LiteralTestUtil::Near(
      xla::LiteralUtil::CreateR2<float>({{0.5f, 0.5f}}), probs,
      xla::ErrorSpec(1e-5f)));

  const SingleOpSpec log_softmax_spec = MakeValidSoftmaxSpec("LogSoftmax");
  TF_ASSERT_OK_AND_ASSIGN(xla::Literal log_probs,
                          CompileAndExecuteSingleOp(
                              &compiler, client_, log_softmax_spec, {&logits}));
  const float expected_log = -std::log(2.0f);
  EXPECT_TRUE(xla::LiteralTestUtil::Near(
      xla::LiteralUtil::CreateR2<float>({{expected_log, expected_log}}),
      log_probs, xla::ErrorSpec(1e-5f)));

  SingleOpSpec scalar_logits = softmax_spec;
  scalar_logits.args[0].shape = TensorShape({});
  XlaCompiler::CompilationResult result;
  EXPECT_THAT(CompileSingleOpSpec(&compiler, scalar_logits, &result),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("logits must have >= 1 dimension")));
}

TEST_F(XlaCompilerTest, XlaConvAndXlaConvV2Execute) {
  XlaCompiler compiler(DefaultOptions());
  const SingleOpSpec conv_baseline = MakeValidXlaConvSpec();

  xla::Literal lhs_f32 =
      xla::LiteralUtil::CreateR3<float>({{{3.0f, 4.0f, 5.0f, 6.0f}}});
  xla::Literal rhs_f32 = xla::LiteralUtil::CreateR3<float>({{{-2.0f, -3.0f}}});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal conv_out,
      CompileAndExecuteSingleOp(&compiler, client_, conv_baseline,
                                {&lhs_f32, &rhs_f32}));
  EXPECT_TRUE(xla::LiteralTestUtil::Near(
      xla::LiteralUtil::CreateR3<float>(
          {{{-9.0f, -12.0f, -21.0f, -26.0f, -10.0f}}}),
      conv_out, xla::ErrorSpec(1e-4f)));

  SingleOpSpec conv_v2 = conv_baseline;
  conv_v2.node_def.set_op("XlaConvV2");
  (*conv_v2.node_def.mutable_attr()).erase("T");
  (*conv_v2.node_def.mutable_attr())["LhsT"].set_type(DT_BFLOAT16);
  (*conv_v2.node_def.mutable_attr())["RhsT"].set_type(DT_BFLOAT16);
  (*conv_v2.node_def.mutable_attr())["preferred_element_type"].set_type(
      DT_FLOAT);
  (*conv_v2.node_def.mutable_attr())["batch_group_count"].set_i(1);
  conv_v2.args[0].type = DT_BFLOAT16;
  conv_v2.args[1].type = DT_BFLOAT16;
  xla::Literal lhs_bf16 = xla::LiteralUtil::CreateR3<bfloat16>(
      {{{bfloat16(3.0f), bfloat16(4.0f), bfloat16(5.0f), bfloat16(6.0f)}}});
  xla::Literal rhs_bf16 = xla::LiteralUtil::CreateR3<bfloat16>(
      {{{bfloat16(-2.0f), bfloat16(-3.0f)}}});
  TF_ASSERT_OK_AND_ASSIGN(xla::Literal conv_v2_out,
                          CompileAndExecuteSingleOp(&compiler, client_, conv_v2,
                                                    {&lhs_bf16, &rhs_bf16}));
  EXPECT_EQ(conv_v2_out.shape().element_type(), xla::F32);
  EXPECT_TRUE(xla::LiteralTestUtil::Near(
      xla::LiteralUtil::CreateR3<float>(
          {{{-9.0f, -12.0f, -21.0f, -26.0f, -10.0f}}}),
      conv_v2_out, xla::ErrorSpec(1e-2f)));
}

TEST_F(XlaCompilerTest, XlaDynamicSliceNormalizesMinusOneAndValidatesShapes) {
  XlaCompiler compiler(DefaultOptions());
  const SingleOpSpec baseline = MakeValidXlaDynamicSliceSpec();

  xla::Literal input =
      xla::LiteralUtil::CreateR1<float>({10.0f, 20.0f, 30.0f, 40.0f});
  xla::Literal start = xla::LiteralUtil::CreateR1<int32_t>({1});
  TF_ASSERT_OK_AND_ASSIGN(xla::Literal sliced,
                          CompileAndExecuteSingleOp(
                              &compiler, client_, baseline, {&input, &start}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<float>({20.0f, 30.0f}), sliced));

  SingleOpSpec full_tail = baseline;
  full_tail.args[1] = MakeConstantInt32VectorArg({1});
  full_tail.args[2] = MakeConstantInt32VectorArg({-1});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal tail_out,
      CompileAndExecuteSingleOp(&compiler, client_, full_tail, {&input}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<float>({20.0f, 30.0f, 40.0f}), tail_out));

  SingleOpSpec mismatched = baseline;
  mismatched.args[1] = MakeParameterArg(DT_INT32, TensorShape({2}));
  XlaCompiler::CompilationResult result;
  EXPECT_THAT(CompileSingleOpSpec(&compiler, mismatched, &result),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has mismatched number of slice sizes (1) and "
                                 "number of start indices (2)")));
}

TEST_F(XlaCompilerTest, XlaRngBitGeneratorAndRandomShuffleExecute) {
  XlaCompiler compiler(DefaultOptions());
  const SingleOpSpec rng_baseline = MakeValidXlaRngBitGeneratorSpec();

  xla::Literal state = xla::LiteralUtil::CreateR1<uint64_t>({1, 2, 3});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal rng_out,
      CompileAndExecuteSingleOp(&compiler, client_, rng_baseline, {&state}));
  EXPECT_TRUE(xla::ShapeUtil::Equal(xla::ShapeUtil::MakeShape(xla::U64, {3}),
                                    rng_out.shape().tuple_shapes(0)));
  EXPECT_TRUE(xla::ShapeUtil::Equal(xla::ShapeUtil::MakeShape(xla::U32, {4}),
                                    rng_out.shape().tuple_shapes(1)));

  SingleOpSpec bad_alg = rng_baseline;
  bad_alg.args[0] = MakeConstantScalarArg<int32_t>(DT_INT32, 999);
  XlaCompiler::CompilationResult result;
  EXPECT_THAT(CompileSingleOpSpec(&compiler, bad_alg, &result),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unknown random algorithm")));

  const SingleOpSpec scalar_shuffle =
      MakeValidUnarySpec("RandomShuffle", DT_FLOAT, TensorShape({}));
  xla::Literal scalar_in = xla::LiteralUtil::CreateR0<float>(42.0f);
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal scalar_out,
      CompileAndExecuteSingleOp(&compiler, client_, scalar_shuffle,
                                {&scalar_in}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(scalar_in, scalar_out));

  const SingleOpSpec matrix_shuffle =
      MakeValidUnarySpec("RandomShuffle", DT_FLOAT, TensorShape({3, 2}));
  xla::Literal matrix_in = xla::LiteralUtil::CreateR2<float>(
      {{1.0f, 10.0f}, {2.0f, 20.0f}, {3.0f, 30.0f}});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal matrix_out,
      CompileAndExecuteSingleOp(&compiler, client_, matrix_shuffle,
                                {&matrix_in}));
  EXPECT_TRUE(xla::ShapeUtil::Equal(matrix_in.shape(), matrix_out.shape()));
}

TEST_F(XlaCompilerTest, CollectivesEmitExpectedHloAndGroupAssignment) {
  XlaCompiler compiler(DefaultOptions());

  SingleOpSpec assign_spec;
  TF_ASSERT_OK(NodeDefBuilder("assign_group", "CollectiveAssignGroupV2")
                   .Input(FakeInput(DT_INT32))
                   .Input(FakeInput(DT_INT32))
                   .Input(FakeInput(DT_INT32))
                   .Finalize(&assign_spec.node_def));
  assign_spec.args = {MakeConstantInt32MatrixArg(2, 2, {0, 1, 2, 3}),
                      MakeParameterArg(DT_INT32, TensorShape({})),
                      MakeParameterArg(DT_INT32, TensorShape({}))};
  assign_spec.output_dtypes = {DT_INT32, DT_INT32};
  xla::Literal dev_idx = xla::LiteralUtil::CreateR0<int32_t>(0);
  xla::Literal base_key = xla::LiteralUtil::CreateR0<int32_t>(1);
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal assign_out,
      CompileAndExecuteSingleOp(&compiler, client_, assign_spec,
                                {&dev_idx, &base_key}));
  xla::Literal four = xla::LiteralUtil::CreateR0<int32_t>(4);
  xla::Literal zero = xla::LiteralUtil::CreateR0<int32_t>(0);
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::MakeTuple({&four, &zero}), assign_out));

  const SingleOpSpec all_reduce_baseline = MakeValidXlaAllReduceSpec();
  XlaCompiler::CompilationResult ar_result;
  TF_ASSERT_OK(CompileSingleOpSpec(&compiler, all_reduce_baseline, &ar_result));
  TF_ASSERT_OK_AND_ASSIGN(
      auto ar_module, LoadModuleFromHloProto(ar_result.computation->proto()));
  const std::string ar_hlo = ar_module->ToString(xla::HloPrintOptions{});
  EXPECT_TRUE(absl::StrContains(ar_hlo, "all-reduce"));
  EXPECT_TRUE(absl::StrContains(ar_hlo, "divide"));

  SingleOpSpec invalid_reduce_op = all_reduce_baseline;
  (*invalid_reduce_op.node_def.mutable_attr())["reduce_op"].set_s("InvalidOp");
  EXPECT_THAT(CompileSingleOpSpec(&compiler, invalid_reduce_op, &ar_result),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("not in the list of allowed values")));

  SingleOpSpec bad_group_rank = all_reduce_baseline;
  bad_group_rank.args[1] = MakeConstantInt32VectorArg({0, 1});
  EXPECT_THAT(CompileSingleOpSpec(&compiler, bad_group_rank, &ar_result),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("group_assignment must have rank 2")));

  const SingleOpSpec rs_spec = MakeValidXlaReduceScatterSpec();
  XlaCompiler::CompilationResult rs_result;
  TF_ASSERT_OK(CompileSingleOpSpec(&compiler, rs_spec, &rs_result));
  ASSERT_EQ(rs_result.outputs.size(), 1);
  EXPECT_EQ(rs_result.outputs[0].shape, TensorShape({1, 2}));
  TF_ASSERT_OK_AND_ASSIGN(
      auto rs_module, LoadModuleFromHloProto(rs_result.computation->proto()));
  EXPECT_TRUE(absl::StrContains(rs_module->ToString(xla::HloPrintOptions{}),
                                "reduce-scatter"));
}

TEST_F(XlaCompilerTest, XlaReduceWindowSelectScatterAndVariadicSortExecute) {
  FunctionLibraryDefinition flib_def(OpRegistry::Global(),
                                     FunctionDefLibrary{});
  TF_ASSERT_OK(RegisterBinaryFloatFunc(&flib_def, "add_f32", "Add", DT_FLOAT));
  TF_ASSERT_OK(
      RegisterBinaryFloatFunc(&flib_def, "gt_f32", "Greater", DT_BOOL));
  TF_ASSERT_OK(RegisterBinaryFloatFunc(&flib_def, "lt_f32", "Less", DT_BOOL));

  XlaCompiler::Options options = DefaultOptions();
  options.flib_def = &flib_def;
  XlaCompiler compiler(options);

  NameAttrList add_attr;
  add_attr.set_name("add_f32");
  NameAttrList gt_attr;
  gt_attr.set_name("gt_f32");
  NameAttrList lt_attr;
  lt_attr.set_name("lt_f32");

  SingleOpSpec reduce_spec;
  TF_ASSERT_OK(NodeDefBuilder("xla_reduce", "XlaReduce")
                   .Input(FakeInput(DT_FLOAT))
                   .Input(FakeInput(DT_FLOAT))
                   .Attr("T", DT_FLOAT)
                   .Attr("dimensions_to_reduce", std::vector<int64_t>{1})
                   .Attr("reducer", add_attr)
                   .Finalize(&reduce_spec.node_def));
  reduce_spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({2, 2})),
                      MakeParameterArg(DT_FLOAT, TensorShape({}))};
  reduce_spec.output_dtypes = {DT_FLOAT};
  xla::Literal mat =
      xla::LiteralUtil::CreateR2<float>({{1.0f, 2.0f}, {3.0f, 4.0f}});
  xla::Literal zero_f = xla::LiteralUtil::CreateR0<float>(0.0f);
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal reduced,
      CompileAndExecuteSingleOp(&compiler, client_, reduce_spec,
                                {&mat, &zero_f}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<float>({3.0f, 7.0f}), reduced));

  SingleOpSpec variadic_reduce_spec;
  TF_ASSERT_OK(NodeDefBuilder("xla_var_reduce_v2", "XlaVariadicReduceV2")
                   .Input(FakeInput(1, DT_FLOAT))
                   .Input(FakeInput(1, DT_FLOAT))
                   .Attr("T", DataTypeVector{DT_FLOAT})
                   .Attr("dimensions_to_reduce", std::vector<int64_t>{0})
                   .Attr("reducer", add_attr)
                   .Finalize(&variadic_reduce_spec.node_def));
  variadic_reduce_spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({2})),
                               MakeParameterArg(DT_FLOAT, TensorShape({}))};
  variadic_reduce_spec.output_dtypes = {DT_FLOAT};
  xla::Literal vec2 = xla::LiteralUtil::CreateR1<float>({1.0f, 5.0f});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal var_reduced,
      CompileAndExecuteSingleOp(&compiler, client_, variadic_reduce_spec,
                                {&vec2, &zero_f}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR0<float>(6.0f), var_reduced));

  SingleOpSpec rw_spec;
  TF_ASSERT_OK(NodeDefBuilder("xla_rw", "XlaReduceWindow")
                   .Input(FakeInput(DT_FLOAT))
                   .Input(FakeInput(DT_FLOAT))
                   .Input(FakeInput(DT_INT32))
                   .Input(FakeInput(DT_INT32))
                   .Input(FakeInput(DT_INT32))
                   .Input(FakeInput(DT_INT32))
                   .Input(FakeInput(DT_INT32))
                   .Attr("T", DT_FLOAT)
                   .Attr("Tindices", DT_INT32)
                   .Attr("computation", add_attr)
                   .Finalize(&rw_spec.node_def));
  rw_spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({4})),
                  MakeParameterArg(DT_FLOAT, TensorShape({})),
                  MakeConstantInt32VectorArg({2}),
                  MakeConstantInt32VectorArg({2}),
                  MakeConstantInt32VectorArg({1}),
                  MakeConstantInt32VectorArg({1}),
                  MakeConstantInt32MatrixArg(1, 2, {0, 0})};
  rw_spec.output_dtypes = {DT_FLOAT};
  xla::Literal vec4 =
      xla::LiteralUtil::CreateR1<float>({1.0f, 2.0f, 5.0f, 6.0f});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal rw_out,
      CompileAndExecuteSingleOp(&compiler, client_, rw_spec, {&vec4, &zero_f}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<float>({3.0f, 11.0f}), rw_out));

  SingleOpSpec ss_spec;
  TF_ASSERT_OK(NodeDefBuilder("xla_ss", "XlaSelectAndScatter")
                   .Input(FakeInput(DT_FLOAT))
                   .Input(FakeInput(DT_INT32))
                   .Input(FakeInput(DT_INT32))
                   .Input(FakeInput(DT_INT32))
                   .Input(FakeInput(DT_FLOAT))
                   .Input(FakeInput(DT_FLOAT))
                   .Attr("T", DT_FLOAT)
                   .Attr("Tindices", DT_INT32)
                   .Attr("select", gt_attr)
                   .Attr("scatter", add_attr)
                   .Finalize(&ss_spec.node_def));
  ss_spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({4})),
                  MakeConstantInt32VectorArg({2}),
                  MakeConstantInt32VectorArg({2}),
                  MakeConstantInt32MatrixArg(1, 2, {0, 0}),
                  MakeParameterArg(DT_FLOAT, TensorShape({2})),
                  MakeParameterArg(DT_FLOAT, TensorShape({}))};
  ss_spec.output_dtypes = {DT_FLOAT};
  xla::Literal src = xla::LiteralUtil::CreateR1<float>({10.0f, 20.0f});
  TF_ASSERT_OK_AND_ASSIGN(xla::Literal ss_out,
                          CompileAndExecuteSingleOp(&compiler, client_, ss_spec,
                                                    {&vec4, &src, &zero_f}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<float>({0.0f, 10.0f, 0.0f, 20.0f}), ss_out));

  SingleOpSpec sort_spec;
  TF_ASSERT_OK(NodeDefBuilder("xla_sort", "XlaSort")
                   .Input(FakeInput(DT_FLOAT))
                   .Attr("T", DT_FLOAT)
                   .Finalize(&sort_spec.node_def));
  sort_spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({3}))};
  sort_spec.output_dtypes = {DT_FLOAT};
  xla::Literal unsorted = xla::LiteralUtil::CreateR1<float>({3.0f, 1.0f, 2.0f});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal sorted,
      CompileAndExecuteSingleOp(&compiler, client_, sort_spec, {&unsorted}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<float>({1.0f, 2.0f, 3.0f}), sorted));

  SingleOpSpec vsort_spec;
  TF_ASSERT_OK(NodeDefBuilder("xla_vsort", "XlaVariadicSort")
                   .Input(FakeInput(1, DT_FLOAT))
                   .Input(FakeInput(DT_INT32))
                   .Attr("T", DataTypeVector{DT_FLOAT})
                   .Attr("comparator", lt_attr)
                   .Attr("is_stable", true)
                   .Finalize(&vsort_spec.node_def));
  vsort_spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({3})),
                     MakeConstantScalarArg<int32_t>(DT_INT32, 0)};
  vsort_spec.output_dtypes = {DT_FLOAT};
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal vsorted,
      CompileAndExecuteSingleOp(&compiler, client_, vsort_spec, {&unsorted}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<float>({1.0f, 2.0f, 3.0f}), vsorted));
}

XlaCompiler::Argument MakeConstantFloatVectorArg(
    absl::Span<const float> values) {
  XlaCompiler::Argument arg;
  arg.kind = XlaCompiler::Argument::kConstant;
  arg.type = DT_FLOAT;
  const TensorShape tensor_shape({static_cast<int64_t>(values.size())});
  arg.shape = tensor_shape;
  arg.constant_value = Tensor(DT_FLOAT, tensor_shape);
  auto flat = arg.constant_value.flat<float>();
  for (int i = 0; i < values.size(); ++i) {
    flat(i) = values[i];
  }
  arg.initialized = true;
  return arg;
}

SingleOpSpec MakeValidUniformQuantizeSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("uquantize", "UniformQuantize")
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Attr("Tin", DT_FLOAT)
               .Attr("Tout", DT_QINT8)
               .Attr("quantization_axis", -1)
               .Attr("quantization_min_val", -128)
               .Attr("quantization_max_val", 127)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_FLOAT, TensorShape({4})),
               MakeConstantScalarArg<float>(DT_FLOAT, 0.5f),
               MakeConstantScalarArg<int32_t>(DT_INT32, 10)};
  spec.output_dtypes = {DT_QINT8};
  return spec;
}

SingleOpSpec MakeValidUniformDequantizeSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("udequantize", "UniformDequantize")
               .Input(FakeInput(DT_QINT8))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Attr("Tin", DT_QINT8)
               .Attr("Tout", DT_FLOAT)
               .Attr("quantization_axis", -1)
               .Attr("quantization_min_val", -128)
               .Attr("quantization_max_val", 127)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_QINT8, TensorShape({2})),
               MakeConstantScalarArg<float>(DT_FLOAT, 0.5f),
               MakeConstantScalarArg<int32_t>(DT_INT32, 10)};
  spec.output_dtypes = {DT_FLOAT};
  return spec;
}

SingleOpSpec MakeValidUniformRequantizeSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("urequantize", "UniformRequantize")
               .Input(FakeInput(DT_QINT32))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Attr("Tin", DT_QINT32)
               .Attr("Tout", DT_QINT8)
               .Attr("input_quantization_axis", -1)
               .Attr("input_quantization_min_val", -2147483648)
               .Attr("input_quantization_max_val", 2147483647)
               .Attr("output_quantization_axis", -1)
               .Attr("output_quantization_min_val", -128)
               .Attr("output_quantization_max_val", 127)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_QINT32, TensorShape({2})),
               MakeConstantScalarArg<float>(DT_FLOAT, 0.25f),
               MakeConstantScalarArg<int32_t>(DT_INT32, 0),
               MakeConstantScalarArg<float>(DT_FLOAT, 0.5f),
               MakeConstantScalarArg<int32_t>(DT_INT32, 10)};
  spec.output_dtypes = {DT_QINT8};
  return spec;
}

SingleOpSpec MakeValidUniformQuantizedAddSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("uadd", "UniformQuantizedAdd")
               .Input(FakeInput(DT_QINT32))
               .Input(FakeInput(DT_QINT32))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Attr("T", DT_QINT32)
               .Attr("lhs_quantization_axis", -1)
               .Attr("lhs_quantization_min_val", -2147483648)
               .Attr("lhs_quantization_max_val", 2147483647)
               .Attr("rhs_quantization_axis", -1)
               .Attr("rhs_quantization_min_val", -2147483648)
               .Attr("rhs_quantization_max_val", 2147483647)
               .Attr("output_quantization_axis", -1)
               .Attr("output_quantization_min_val", -2147483648)
               .Attr("output_quantization_max_val", 2147483647)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_QINT32, TensorShape({2, 2})),
               MakeParameterArg(DT_QINT32, TensorShape({2})),
               MakeConstantScalarArg<float>(DT_FLOAT, 0.5f),
               MakeConstantScalarArg<int32_t>(DT_INT32, 2),
               MakeConstantScalarArg<float>(DT_FLOAT, 1.0f),
               MakeConstantScalarArg<int32_t>(DT_INT32, 0),
               MakeConstantScalarArg<float>(DT_FLOAT, 0.5f),
               MakeConstantScalarArg<int32_t>(DT_INT32, 4)};
  spec.output_dtypes = {DT_QINT32};
  return spec;
}

SingleOpSpec MakeValidUniformQuantizedClipByValueSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("uclip", "UniformQuantizedClipByValue")
               .Input(FakeInput(DT_QINT32))
               .Input(FakeInput(DT_QINT32))
               .Input(FakeInput(DT_QINT32))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Attr("T", DT_QINT32)
               .Attr("quantization_axis", -1)
               .Attr("quantization_min_val", -2147483648)
               .Attr("quantization_max_val", 2147483647)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_QINT32, TensorShape({3})),
               MakeParameterArg(DT_QINT32, TensorShape({})),
               MakeParameterArg(DT_QINT32, TensorShape({})),
               MakeConstantScalarArg<float>(DT_FLOAT, 1.0f),
               MakeConstantScalarArg<int32_t>(DT_INT32, 0)};
  spec.output_dtypes = {DT_QINT32};
  return spec;
}

SingleOpSpec MakeValidUniformQuantizedDotSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("udot", "UniformQuantizedDot")
               .Input(FakeInput(DT_QINT8))
               .Input(FakeInput(DT_QINT8))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Attr("Tin", DT_QINT8)
               .Attr("Tout", DT_QINT32)
               .Attr("lhs_quantization_axis", -1)
               .Attr("lhs_quantization_min_val", -128)
               .Attr("lhs_quantization_max_val", 127)
               .Attr("rhs_quantization_axis", 1)
               .Attr("rhs_quantization_min_val", -128)
               .Attr("rhs_quantization_max_val", 127)
               .Attr("output_quantization_axis", -1)
               .Attr("output_quantization_min_val", -2147483648)
               .Attr("output_quantization_max_val", 2147483647)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_QINT8, TensorShape({2, 2})),
               MakeParameterArg(DT_QINT8, TensorShape({2, 2})),
               MakeConstantScalarArg<float>(DT_FLOAT, 1.0f),
               MakeConstantScalarArg<int32_t>(DT_INT32, 1),
               MakeConstantFloatVectorArg({0.5f, 1.0f}),
               MakeConstantInt32VectorArg({0, 2}),
               MakeConstantScalarArg<float>(DT_FLOAT, 1.0f),
               MakeConstantScalarArg<int32_t>(DT_INT32, 5)};
  spec.output_dtypes = {DT_QINT32};
  return spec;
}

SingleOpSpec MakeValidUniformQuantizedConvSpec() {
  SingleOpSpec spec;
  CHECK_OK(NodeDefBuilder("uconv", "UniformQuantizedConvolution")
               .Input(FakeInput(DT_QINT8))
               .Input(FakeInput(DT_QINT8))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Input(FakeInput(DT_FLOAT))
               .Input(FakeInput(DT_INT32))
               .Attr("Tin", DT_QINT8)
               .Attr("Tout", DT_QINT32)
               .Attr("window_strides", std::vector<int>{1, 1})
               .Attr("padding", "SAME")
               .Attr("lhs_dilation", std::vector<int>{1, 1})
               .Attr("rhs_dilation", std::vector<int>{1, 1})
               .Attr("batch_group_count", 1)
               .Attr("feature_group_count", 1)
               .Attr("dimension_numbers", "")
               .Attr("lhs_quantization_axis", -1)
               .Attr("lhs_quantization_min_val", -128)
               .Attr("lhs_quantization_max_val", 127)
               .Attr("rhs_quantization_axis", -1)
               .Attr("rhs_quantization_min_val", -128)
               .Attr("rhs_quantization_max_val", 127)
               .Attr("output_quantization_axis", -1)
               .Attr("output_quantization_min_val", -2147483648)
               .Attr("output_quantization_max_val", 2147483647)
               .Finalize(&spec.node_def));
  spec.args = {MakeParameterArg(DT_QINT8, TensorShape({1, 1, 3, 3})),
               MakeParameterArg(DT_QINT8, TensorShape({1, 1, 2, 2})),
               MakeConstantScalarArg<float>(DT_FLOAT, 1.0f),
               MakeConstantScalarArg<int32_t>(DT_INT32, 1),
               MakeConstantScalarArg<float>(DT_FLOAT, 1.0f),
               MakeConstantScalarArg<int32_t>(DT_INT32, 0),
               MakeConstantScalarArg<float>(DT_FLOAT, 1.0f),
               MakeConstantScalarArg<int32_t>(DT_INT32, 0)};
  spec.output_dtypes = {DT_QINT32};
  return spec;
}

TEST_F(XlaCompilerTest, UniformQuantizeDequantizeAndRequantizeExecute) {
  XlaCompiler compiler(DefaultOptions());
  const SingleOpSpec q_baseline = MakeValidUniformQuantizeSpec();

  xla::Literal q_in =
      xla::LiteralUtil::CreateR1<float>({-100.0f, -1.0f, 1.25f, 100.0f});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal q_out,
      CompileAndExecuteSingleOp(&compiler, client_, q_baseline, {&q_in}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<int8_t>({-128, 8, 12, 127}), q_out));

  SingleOpSpec q_per_axis = q_baseline;
  (*q_per_axis.node_def.mutable_attr())["quantization_axis"].set_i(1);
  q_per_axis.args[0] = MakeParameterArg(DT_FLOAT, TensorShape({2, 2}));
  q_per_axis.args[1] = MakeConstantFloatVectorArg({0.5f, 2.0f});
  q_per_axis.args[2] = MakeConstantInt32VectorArg({0, 1});
  xla::Literal q_axis_in =
      xla::LiteralUtil::CreateR2<float>({{1.0f, 4.0f}, {-2.0f, -6.0f}});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal q_axis_out,
      CompileAndExecuteSingleOp(&compiler, client_, q_per_axis, {&q_axis_in}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR2<int8_t>({{2, 3}, {-4, -2}}), q_axis_out));

  SingleOpSpec bad_axis_size = q_per_axis;
  bad_axis_size.args[1] = MakeConstantFloatVectorArg({0.5f, 2.0f, 1.0f});
  bad_axis_size.args[2] = MakeConstantInt32VectorArg({0, 1, 2});
  XlaCompiler::CompilationResult result;
  EXPECT_THAT(CompileSingleOpSpec(&compiler, bad_axis_size, &result),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must match dimension")));

  const SingleOpSpec dq_spec = MakeValidUniformDequantizeSpec();
  xla::Literal dq_in = xla::LiteralUtil::CreateR1<int8_t>({8, 12});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal dq_out,
      CompileAndExecuteSingleOp(&compiler, client_, dq_spec, {&dq_in}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<float>({-1.0f, 1.0f}), dq_out));

  const SingleOpSpec rq_spec = MakeValidUniformRequantizeSpec();
  xla::Literal rq_in = xla::LiteralUtil::CreateR1<int32_t>({4, -2});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal rq_out,
      CompileAndExecuteSingleOp(&compiler, client_, rq_spec, {&rq_in}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<int8_t>({12, 9}), rq_out));
}

TEST_F(XlaCompilerTest, UniformQuantizedAddAndClipByValueExecute) {
  XlaCompiler compiler(DefaultOptions());
  const SingleOpSpec add_spec = MakeValidUniformQuantizedAddSpec();

  xla::Literal add_lhs = xla::LiteralUtil::CreateR2<int32_t>({{10, 8}, {4, 2}});
  xla::Literal add_rhs = xla::LiteralUtil::CreateR1<int32_t>({3, 1});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal add_out,
      CompileAndExecuteSingleOp(&compiler, client_, add_spec,
                                {&add_lhs, &add_rhs}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR2<int32_t>({{18, 12}, {12, 6}}), add_out));

  const SingleOpSpec clip_baseline = MakeValidUniformQuantizedClipByValueSpec();
  xla::Literal clip_in = xla::LiteralUtil::CreateR1<int32_t>({-10, 5, 30});
  xla::Literal clip_min = xla::LiteralUtil::CreateR0<int32_t>(0);
  xla::Literal clip_max = xla::LiteralUtil::CreateR0<int32_t>(20);
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal clip_out,
      CompileAndExecuteSingleOp(&compiler, client_, clip_baseline,
                                {&clip_in, &clip_min, &clip_max}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR1<int32_t>({0, 5, 20}), clip_out));

  SingleOpSpec bad_clip = clip_baseline;
  (*bad_clip.node_def.mutable_attr())["quantization_axis"].set_i(1);
  bad_clip.args[0] = MakeParameterArg(DT_QINT32, TensorShape({2, 2}));
  bad_clip.args[3] = MakeConstantFloatVectorArg({1.0f, 1.0f});
  bad_clip.args[4] = MakeConstantInt32VectorArg({0, 0});
  XlaCompiler::CompilationResult result;
  EXPECT_THAT(CompileSingleOpSpec(&compiler, bad_clip, &result),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("min shape must match")));
}

TEST_F(XlaCompilerTest, UniformQuantizedDotAndConvolutionExecute) {
  XlaCompiler compiler(DefaultOptions());
  const SingleOpSpec dot_spec = MakeValidUniformQuantizedDotSpec();

  xla::Literal dot_lhs = xla::LiteralUtil::CreateR2<int8_t>({{2, 3}, {1, 4}});
  xla::Literal dot_rhs = xla::LiteralUtil::CreateR2<int8_t>({{2, 4}, {1, 3}});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal dot_out,
      CompileAndExecuteSingleOp(&compiler, client_, dot_spec,
                                {&dot_lhs, &dot_rhs}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR2<int32_t>({{7, 9}, {7, 8}}), dot_out));

  const SingleOpSpec conv_spec = MakeValidUniformQuantizedConvSpec();
  xla::Literal conv_lhs =
      xla::LiteralUtil::CreateR4<int8_t>({{{{2, 2, 2}, {2, 2, 2}, {2, 2, 2}}}});
  xla::Literal conv_rhs =
      xla::LiteralUtil::CreateR4<int8_t>({{{{3, 3}, {3, 3}}}});
  TF_ASSERT_OK_AND_ASSIGN(
      xla::Literal conv_out,
      CompileAndExecuteSingleOp(&compiler, client_, conv_spec,
                                {&conv_lhs, &conv_rhs}));
  EXPECT_TRUE(xla::LiteralTestUtil::Equal(
      xla::LiteralUtil::CreateR4<int32_t>(
          {{{{12, 12, 6}, {12, 12, 6}, {6, 6, 3}}}}),
      conv_out));
}

}  // namespace
}  // namespace tensorflow
