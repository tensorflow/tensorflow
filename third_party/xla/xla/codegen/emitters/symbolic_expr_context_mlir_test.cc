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

#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"

#include <cstdint>
#include <memory>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/synchronization/notification.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/indexing/symbolic_expr.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"

namespace xla {
namespace {

using ::testing::Each;
using ::testing::Eq;

struct RegisterContextTask {
  absl::Notification* start;
  mlir::MLIRContext* mlir_ctx;
  SymbolicExprContext** out;

  void operator()() const {
    start->WaitForNotification();
    RegisterSymbolicExprStorage(mlir_ctx);
    *out = GetSymbolicExprContext(mlir_ctx);
  }
};

struct PopulateConcurrentExprsTask {
  absl::Notification* start;
  SymbolicExprContext* context;
  int count;
  std::vector<SymbolicExpr>* out;

  void operator()() const {
    start->WaitForNotification();
    out->reserve(count);
    for (int i = 0; i < count; ++i) {
      out->push_back(CreateSymbolicConstant(i * 1000, context));
    }
  }
};

struct LookupAndCreateTask {
  absl::Notification* start;
  mlir::MLIRContext* mlir_ctx;
  int64_t value;
  SymbolicExpr* out;

  void operator()() const {
    start->WaitForNotification();
    *out = CreateSymbolicConstant(value, GetSymbolicExprContext(mlir_ctx));
  }
};

TEST(SymbolicExprContextMlirTest, LifetimeAndReuse) {
  // Repeatedly create, populate, and destroy MLIRContexts to exercise
  // thread-local cache invalidation across potential address reuse.
  for (int i = 0; i < 64; ++i) {
    auto mlir_ctx = std::make_unique<mlir::MLIRContext>(
        mlir::MLIRContext::Threading::DISABLED);
    RegisterSymbolicExprStorage(mlir_ctx.get());
    SymbolicExprContext* sym_ctx = GetSymbolicExprContext(mlir_ctx.get());
    ASSERT_NE(sym_ctx, nullptr);
    EXPECT_FALSE(sym_ctx->is_thread_safe_locking_enabled());

    SymbolicExpr expr = CreateSymbolicConstant(i * 1000, sym_ctx);
    EXPECT_EQ(expr.GetSymbolicExprContext(), sym_ctx);
  }
}

TEST(SymbolicExprContextMlirTest, MultipleLiveMlirContextsRemainIsolated) {
  mlir::MLIRContext ctx_a(mlir::MLIRContext::Threading::DISABLED);
  auto ctx_b = std::make_unique<mlir::MLIRContext>(
      mlir::MLIRContext::Threading::DISABLED);
  RegisterSymbolicExprStorage(&ctx_a);
  RegisterSymbolicExprStorage(ctx_b.get());

  SymbolicExprContext* sym_a = GetSymbolicExprContext(&ctx_a);
  SymbolicExprContext* sym_b = GetSymbolicExprContext(ctx_b.get());
  ASSERT_NE(sym_a, nullptr);
  ASSERT_NE(sym_b, nullptr);
  EXPECT_NE(sym_a, sym_b);

  SymbolicExpr c_b = CreateSymbolicConstant(42, sym_b);
  SymbolicExpr c_a = CreateSymbolicConstant(42, sym_a);
  EXPECT_NE(c_a, c_b);

  // Keep `ctx_a` in the TLS cache, then destroy `ctx_b` to bump the epoch.
  ASSERT_EQ(GetSymbolicExprContext(&ctx_a), sym_a);
  ctx_b.reset();
  EXPECT_EQ(GetSymbolicExprContext(&ctx_a), sym_a);
  EXPECT_EQ(CreateSymbolicConstant(42, sym_a), c_a);
}

TEST(SymbolicExprContextMlirTest, RegisterSymbolicExprStorageIsIdempotent) {
  mlir::MLIRContext ctx_a(mlir::MLIRContext::Threading::DISABLED);
  RegisterSymbolicExprStorage(&ctx_a);
  SymbolicExprContext* sym_a = GetSymbolicExprContext(&ctx_a);
  SymbolicExpr c_a = CreateSymbolicConstant(42, sym_a);

  // TLS cache-hit early return.
  RegisterSymbolicExprStorage(&ctx_a);
  EXPECT_EQ(GetSymbolicExprContext(&ctx_a), sym_a);

  // Evict `ctx_a` from the TLS cache to cover the already-initialized path.
  mlir::MLIRContext ctx_b(mlir::MLIRContext::Threading::DISABLED);
  RegisterSymbolicExprStorage(&ctx_b);
  RegisterSymbolicExprStorage(&ctx_a);
  EXPECT_EQ(GetSymbolicExprContext(&ctx_a), sym_a);
  EXPECT_EQ(CreateSymbolicConstant(42, sym_a), c_a);
}

TEST(SymbolicExprContextMlirTest, ConcurrentRegistration) {
  mlir::MLIRContext mlir_ctx(mlir::MLIRContext::Threading::DISABLED);
  mlir_ctx.enableThreadSafeLocking();
  constexpr int kNumThreads = 8;
  std::vector<SymbolicExprContext*> contexts(kNumThreads, nullptr);
  {
    absl::Notification start;
    tsl::thread::ThreadPool pool(
        tsl::Env::Default(), "symbolic_expr_context_mlir_test", kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      pool.Schedule(RegisterContextTask{&start, &mlir_ctx, &contexts[t]});
    }
    start.Notify();
  }
  ASSERT_NE(contexts[0], nullptr);
  EXPECT_THAT(contexts, Each(Eq(contexts[0])));
}

TEST(SymbolicExprContextMlirTest, TracksMlirContextLockingChanges) {
  mlir::MLIRContext mlir_ctx(mlir::MLIRContext::Threading::DISABLED);
  RegisterSymbolicExprStorage(&mlir_ctx);
  SymbolicExprContext* sym_ctx = GetSymbolicExprContext(&mlir_ctx);
  ASSERT_NE(sym_ctx, nullptr);
  EXPECT_FALSE(sym_ctx->is_thread_safe_locking_enabled());

  mlir_ctx.enableThreadSafeLocking();
  EXPECT_TRUE(sym_ctx->is_thread_safe_locking_enabled());
  constexpr int kNumThreads = 8;
  constexpr int kCount = 200;
  std::vector<std::vector<SymbolicExpr>> results(kNumThreads);
  {
    absl::Notification start;
    tsl::thread::ThreadPool pool(
        tsl::Env::Default(), "symbolic_expr_context_mlir_test", kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      pool.Schedule(
          PopulateConcurrentExprsTask{&start, sym_ctx, kCount, &results[t]});
    }
    start.Notify();
  }
  EXPECT_THAT(results, Each(Eq(results[0])));

  constexpr int64_t kOverflowConstant = 1000;
  std::vector<SymbolicExpr> worker_exprs(kNumThreads);
  {
    absl::Notification start;
    tsl::thread::ThreadPool pool(
        tsl::Env::Default(), "symbolic_expr_context_mlir_test", kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      pool.Schedule(LookupAndCreateTask{&start, &mlir_ctx, kOverflowConstant,
                                        &worker_exprs[t]});
    }
    start.Notify();
  }
  EXPECT_THAT(worker_exprs,
              Each(Eq(CreateSymbolicConstant(kOverflowConstant, sym_ctx))));

  mlir_ctx.disableMultithreading();
  EXPECT_FALSE(sym_ctx->is_thread_safe_locking_enabled());
}

TEST(SymbolicExprContextMlirTest, UniquingCoexistsWithAffineExpr) {
  mlir::MLIRContext mlir_ctx;
  RegisterSymbolicExprStorage(&mlir_ctx);
  SymbolicExprContext* sym_ctx = GetSymbolicExprContext(&mlir_ctx);
  mlir::AffineExpr affine_expr = mlir::getAffineDimExpr(0, &mlir_ctx);
  SymbolicExpr c1 = CreateSymbolicConstant(42, sym_ctx);
  EXPECT_EQ(affine_expr, mlir::getAffineDimExpr(0, &mlir_ctx));
  EXPECT_EQ(c1, CreateSymbolicConstant(42, sym_ctx));
}

TEST(SymbolicExprContextMlirDeathTest, UnregisteredMlirContextDies) {
  mlir::MLIRContext mlir_ctx(mlir::MLIRContext::Threading::DISABLED);
  EXPECT_DEATH(GetSymbolicExprContext(&mlir_ctx),
               "RegisterSymbolicExprStorage must be called");
}

}  // namespace
}  // namespace xla
