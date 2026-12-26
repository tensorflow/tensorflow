/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/compiler/mlir/tf2xla/internal/clustering_bridge_passes.h"

#include <memory>
#include <optional>

#include <gtest/gtest.h>
#include "llvm/ADT/StringRef.h"
#include "mlir/IR/BuiltinOps.h"  // from @llvm-project
#include "mlir/IR/DialectRegistry.h"  // from @llvm-project
#include "mlir/IR/MLIRContext.h"  // from @llvm-project
#include "mlir/IR/Operation.h"  // from @llvm-project
#include "mlir/IR/OperationSupport.h"  // from @llvm-project
#include "mlir/IR/OwningOpRef.h"  // from @llvm-project
#include "mlir/Parser/Parser.h"  // from @llvm-project
#include "mlir/Pass/Pass.h"  // from @llvm-project
#include "mlir/Pass/PassInstrumentation.h"  // from @llvm-project
#include "mlir/Pass/PassManager.h"  // from @llvm-project
#include "mlir/Support/LogicalResult.h"  // from @llvm-project
#include "tensorflow/compiler/mlir/register_common_dialects.h"

namespace tensorflow {
namespace tf2xla {
namespace internal {
namespace {

using ::mlir::OpPassManager;
using ::testing::TestParamInfo;
using ::testing::TestWithParam;
using ::testing::Values;

// Callbacks are serialized by PassInstrumentor, and threading is disabled.
struct InlinerPassStats {
  int inliner_runs = 0;
  int nested_pipelines = 0;
  int canonicalizer_runs = 0;
};

// Tracks inliner, canonicalizer, and inliner-launched nested pipeline runs.
// InlinerPass leaves its default-pipeline option string unchanged when given a
// builder callback, so printAsTextualPipeline cannot distinguish nullptr from
// the default canonicalizer or an empty callback.
class InlinerPassTracker : public mlir::PassInstrumentation {
 public:
  explicit InlinerPassTracker(InlinerPassStats& stats) : stats_(stats) {}

  void runBeforePipeline(std::optional<mlir::OperationName> name,
                         const PipelineParentInfo& parent_info) override {
    if (parent_info.parentPass != nullptr &&
        parent_info.parentPass->getArgument() == "inline") {
      ++stats_.nested_pipelines;
    }
  }

  void runBeforePass(mlir::Pass* pass, mlir::Operation* op) override {
    if (pass->getArgument() == "inline") {
      ++stats_.inliner_runs;
    } else if (pass->getArgument() == "canonicalize") {
      ++stats_.canonicalizer_runs;
    }
  }

 private:
  InlinerPassStats& stats_;
};

TEST(ClusteringBridgePassesTest, AddsBridgePasses) {
  OpPassManager pass_manager;
  AddReplicatedBridgeClusteringPipelinePasses(pass_manager);

  EXPECT_EQ(pass_manager.size(), 45);
}

TEST(ClusteringBridgePassesTest, AddsNonTPUBridgePasses) {
  OpPassManager pass_manager;
  AddNonReplicatedBridgeClusteringPipelinePasses(pass_manager);

  EXPECT_EQ(pass_manager.size(), 15);
}

enum class BridgeKind { kReplicated, kNonReplicated };

using ClusteringBridgeInlinerTest = TestWithParam<BridgeKind>;

TEST_P(ClusteringBridgeInlinerTest, InlinerSkipsNestedPipeline) {
  constexpr llvm::StringLiteral kModule = R"mlir(
    module attributes {tf.versions = {bad_consumers = [], min_consumer = 0 : i32, producer = 1654 : i32}} {
      func.func @main(%arg0: tensor<i32>) -> tensor<i32> {
        %0 = tf_executor.graph {
          %out, %ctl = tf_executor.island wraps "tf.PartitionedCall"(%arg0) {
            config = "", config_proto = "", executor_type = "", f = @callee
          } : (tensor<i32>) -> tensor<i32>
          tf_executor.fetch %out : tensor<i32>
        }
        func.return %0 : tensor<i32>
      }
      func.func private @callee(%arg0: tensor<i32>) -> tensor<i32> {
        %0 = tf_executor.graph {
          %out, %ctl = tf_executor.island wraps "tf.AddV2"(%arg0, %arg0) : (tensor<i32>, tensor<i32>) -> tensor<i32>
          tf_executor.fetch %out : tensor<i32>
        }
        func.return %0 : tensor<i32>
      }
    }
  )mlir";

  mlir::DialectRegistry registry;
  mlir::RegisterCommonToolingDialects(registry);
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(kModule, &context);
  ASSERT_TRUE(module);

  InlinerPassStats stats;
  mlir::PassManager pass_manager(&context);
  pass_manager.addInstrumentation(std::make_unique<InlinerPassTracker>(stats));
  if (GetParam() == BridgeKind::kReplicated) {
    AddReplicatedBridgeClusteringPipelinePasses(pass_manager);
  } else {
    AddNonReplicatedBridgeClusteringPipelinePasses(pass_manager);
  }

  EXPECT_TRUE(mlir::succeeded(pass_manager.run(*module)));
  EXPECT_EQ(stats.inliner_runs, 1);
  EXPECT_EQ(stats.nested_pipelines, 0);
  EXPECT_GT(stats.canonicalizer_runs, 0);
  EXPECT_EQ(module->lookupSymbol("callee"), nullptr);
}

INSTANTIATE_TEST_SUITE_P(BridgeKinds, ClusteringBridgeInlinerTest,
                         Values(BridgeKind::kReplicated,
                                BridgeKind::kNonReplicated),
                         [](const TestParamInfo<BridgeKind>& info) {
                           return info.param == BridgeKind::kReplicated
                                      ? "Replicated"
                                      : "NonReplicated";
                         });

}  // namespace
}  // namespace internal
}  // namespace tf2xla
}  // namespace tensorflow
