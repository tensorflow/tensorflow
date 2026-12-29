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

#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"
#include "absl/synchronization/notification.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/indexing/symbolic_expr.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"

namespace xla {
namespace {

using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::Eq;

TEST(SymbolicExprContextTest, StandaloneContextWithoutMlir) {
  SymbolicExprContext context;
  EXPECT_FALSE(context.is_thread_safe_locking_enabled());

  SymbolicExpr v0 = CreateSymbolicVariable(0, &context);
  SymbolicExpr v1 = CreateSymbolicVariable(1, &context);
  SymbolicExpr c0 = CreateSymbolicConstant(0, &context);
  SymbolicExpr expr = (v0 * 2 + v1 - v0 + c0).Canonicalize();

  EXPECT_EQ(expr.GetSymbolicExprContext(), &context);
  EXPECT_EQ(expr.GetContext(), nullptr);
  EXPECT_EQ(expr, (v0 + v1).Canonicalize());
  EXPECT_EQ(expr.Evaluate({3, 5}), 8);
  EXPECT_EQ(
      expr.Replace(v0, CreateSymbolicConstant(10, &context)).Evaluate({0, 5}),
      15);
}

TEST(SymbolicExprContextTest, AccessorsReturnDefaultsForMismatchedNodeKind) {
  SymbolicExprContext context;
  SymbolicExpr v0 = CreateSymbolicVariable(0, &context);
  SymbolicExpr v1 = CreateSymbolicVariable(1, &context);
  SymbolicExpr c0 = CreateSymbolicConstant(0, &context);
  SymbolicExpr expr = (v0 + v1).Canonicalize();

  EXPECT_EQ(expr.GetValue(), 0);
  EXPECT_EQ(c0.GetLHS(), SymbolicExpr());
  EXPECT_EQ(c0.GetRHS(), SymbolicExpr());
}

TEST(SymbolicExprContextTest, CreateSymbolicConstantExprs) {
  SymbolicExprContext context;
  llvm::SmallVector<SymbolicExpr> constants =
      CreateSymbolicConstantExprs({0, 1, 512, 513}, &context);
  EXPECT_THAT(constants, ElementsAre(CreateSymbolicConstant(0, &context),
                                     CreateSymbolicConstant(1, &context),
                                     CreateSymbolicConstant(512, &context),
                                     CreateSymbolicConstant(513, &context)));
}

TEST(SymbolicExprContextTest, LeafCacheBoundariesAndHigh64BitConstants) {
  SymbolicExprContext context;
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  constexpr int64_t kHighBit = int64_t{1} << 40;
  const std::vector<int64_t> values = {kMin,
                                       -1000,
                                       -17,
                                       -16,
                                       -1,
                                       0,
                                       1,
                                       255,
                                       256,
                                       257,
                                       511,
                                       512,
                                       513,
                                       int64_t{1} << 62,
                                       (int64_t{1} << 62) + 1,
                                       42,
                                       kHighBit + 42,
                                       (2 * kHighBit) + 42,
                                       kMax};

  absl::flat_hash_set<SymbolicExpr> unique_constants;
  unique_constants.reserve(values.size());
  for (int64_t v : values) {
    SymbolicExpr c = CreateSymbolicConstant(v, &context);
    EXPECT_EQ(c.GetType(), SymbolicExprType::kConstant);
    EXPECT_EQ(c.GetValue(), v);
    EXPECT_EQ(c, CreateSymbolicConstant(v, &context));
    unique_constants.insert(c);
  }
  EXPECT_EQ(unique_constants.size(), values.size());

  const std::vector<int64_t> var_ids = {-1, 0, 1, 63, 64, 65, 1000};
  absl::flat_hash_set<SymbolicExpr> unique_vars;
  for (int64_t id : var_ids) {
    SymbolicExpr var = CreateSymbolicVariable(id, &context);
    EXPECT_EQ(var.GetType(), SymbolicExprType::kVariable);
    EXPECT_EQ(var.GetValue(), id);
    EXPECT_EQ(var, CreateSymbolicVariable(id, &context));
    unique_vars.insert(var);
  }
  EXPECT_EQ(unique_vars.size(), var_ids.size());
}

void PopulateConcurrentExprs(SymbolicExprContext* context, int count,
                             std::vector<SymbolicExpr>* out) {
  out->reserve(count);
  for (int i = -20; i < count - 20; ++i) {
    SymbolicExpr c = CreateSymbolicConstant(i, context);
    SymbolicExpr p = CreateSymbolicConstant(int64_t{1} << (i & 30), context);
    SymbolicExpr v = CreateSymbolicVariable(i + 20, context);
    out->push_back((v * c + p).Canonicalize());
  }
}

struct PopulateConcurrentExprsTask {
  absl::Notification* start;
  SymbolicExprContext* context;
  int count;
  std::vector<SymbolicExpr>* out;

  void operator()() const {
    start->WaitForNotification();
    PopulateConcurrentExprs(context, count, out);
  }
};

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

struct CreateFromMlirContextTask {
  absl::Notification* start;
  mlir::MLIRContext* mlir_ctx;
  int64_t value;
  SymbolicExpr* out;

  void operator()() const {
    start->WaitForNotification();
    *out = CreateSymbolicConstant(value, mlir_ctx);
  }
};

std::vector<std::vector<SymbolicExpr>> RunConcurrentCreation(
    SymbolicExprContext* context) {
  constexpr int kNumThreads = 8;
  constexpr int kCount = 200;
  std::vector<std::vector<SymbolicExpr>> results(kNumThreads);
  {
    absl::Notification start;
    tsl::thread::ThreadPool pool(tsl::Env::Default(),
                                 "symbolic_expr_context_test", kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      pool.Schedule(
          PopulateConcurrentExprsTask{&start, context, kCount, &results[t]});
    }
    start.Notify();
  }  // The pool destructor waits for all scheduled tasks to finish.
  return results;
}

TEST(SymbolicExprContextTest, ThreadSafeConcurrentCreation) {
  SymbolicExprContext context(SymbolicExprContext::Threading::kEnabled);
  EXPECT_TRUE(context.is_thread_safe_locking_enabled());
  const std::vector<std::vector<SymbolicExpr>> results =
      RunConcurrentCreation(&context);
  ASSERT_FALSE(results.empty());
  EXPECT_THAT(results, Each(Eq(results[0])));
}

TEST(SymbolicExprContextTest, MlirContextBridgeLifetimeAndReuse) {
  // Repeatedly create, populate, and destroy MLIRContexts to exercise
  // thread-local cache invalidation across potential address reuse.
  for (int i = 0; i < 64; ++i) {
    auto mlir_ctx = std::make_unique<mlir::MLIRContext>(
        mlir::MLIRContext::Threading::DISABLED);
    RegisterSymbolicExprStorage(mlir_ctx.get());
    SymbolicExprContext* sym_ctx = GetSymbolicExprContext(mlir_ctx.get());
    ASSERT_NE(sym_ctx, nullptr);
    EXPECT_FALSE(sym_ctx->is_thread_safe_locking_enabled());

    SymbolicExpr from_mlir = CreateSymbolicConstant(i * 1000, mlir_ctx.get());
    SymbolicExpr from_sym = CreateSymbolicConstant(i * 1000, sym_ctx);
    EXPECT_EQ(from_mlir, from_sym);
    EXPECT_EQ(from_mlir.GetContext(), mlir_ctx.get());
    EXPECT_EQ(from_sym.GetContext(), mlir_ctx.get());
    EXPECT_EQ(from_mlir.GetSymbolicExprContext(), sym_ctx);
  }
}

TEST(SymbolicExprContextTest, MultipleLiveMlirContextsRemainIsolated) {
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

  SymbolicExpr c_b = CreateSymbolicConstant(42, ctx_b.get());
  SymbolicExpr c_a = CreateSymbolicConstant(42, &ctx_a);
  EXPECT_NE(c_a, c_b);
  EXPECT_EQ(c_a.GetContext(), &ctx_a);
  EXPECT_EQ(c_b.GetContext(), ctx_b.get());
  EXPECT_EQ(GetSymbolicExprContext(&ctx_a), sym_a);
  EXPECT_EQ(GetSymbolicExprContext(ctx_b.get()), sym_b);

  // Keep `ctx_a` in the TLS cache, then destroy `ctx_b` to bump the epoch.
  ASSERT_EQ(GetSymbolicExprContext(&ctx_a), sym_a);
  ctx_b.reset();
  EXPECT_EQ(GetSymbolicExprContext(&ctx_a), sym_a);
  EXPECT_EQ(CreateSymbolicConstant(42, &ctx_a), c_a);
}

TEST(SymbolicExprContextTest, RegisterSymbolicExprStorageIsIdempotent) {
  mlir::MLIRContext ctx_a(mlir::MLIRContext::Threading::DISABLED);
  RegisterSymbolicExprStorage(&ctx_a);
  SymbolicExprContext* sym_a = GetSymbolicExprContext(&ctx_a);
  SymbolicExpr c_a = CreateSymbolicConstant(42, &ctx_a);

  // TLS cache-hit early return.
  RegisterSymbolicExprStorage(&ctx_a);
  EXPECT_EQ(GetSymbolicExprContext(&ctx_a), sym_a);

  // Evict `ctx_a` from the TLS cache to cover the already-initialized path.
  mlir::MLIRContext ctx_b(mlir::MLIRContext::Threading::DISABLED);
  RegisterSymbolicExprStorage(&ctx_b);
  RegisterSymbolicExprStorage(&ctx_a);
  EXPECT_EQ(GetSymbolicExprContext(&ctx_a), sym_a);
  EXPECT_EQ(CreateSymbolicConstant(42, &ctx_a), c_a);
}

TEST(SymbolicExprContextTest, ConcurrentMlirContextRegistration) {
  mlir::MLIRContext mlir_ctx(mlir::MLIRContext::Threading::DISABLED);
  mlir_ctx.enableThreadSafeLocking();
  constexpr int kNumThreads = 8;
  std::vector<SymbolicExprContext*> contexts(kNumThreads, nullptr);
  {
    absl::Notification start;
    tsl::thread::ThreadPool pool(tsl::Env::Default(),
                                 "symbolic_expr_context_test", kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      pool.Schedule(RegisterContextTask{&start, &mlir_ctx, &contexts[t]});
    }
    start.Notify();
  }
  ASSERT_NE(contexts[0], nullptr);
  EXPECT_THAT(contexts, Each(Eq(contexts[0])));
}

TEST(SymbolicExprContextTest, TracksMlirContextLockingChanges) {
  mlir::MLIRContext mlir_ctx(mlir::MLIRContext::Threading::DISABLED);
  RegisterSymbolicExprStorage(&mlir_ctx);
  SymbolicExprContext* sym_ctx = GetSymbolicExprContext(&mlir_ctx);
  ASSERT_NE(sym_ctx, nullptr);
  EXPECT_FALSE(sym_ctx->is_thread_safe_locking_enabled());

  // Enabling locking on MLIRContext must take effect without re-registering.
  mlir_ctx.enableThreadSafeLocking();
  EXPECT_TRUE(sym_ctx->is_thread_safe_locking_enabled());
  const std::vector<std::vector<SymbolicExpr>> results =
      RunConcurrentCreation(sym_ctx);
  ASSERT_FALSE(results.empty());
  EXPECT_THAT(results, Each(Eq(results[0])));

  // Also exercise concurrent cold-TLS lookups via the MLIRContext* overload.
  constexpr int kNumThreads = 8;
  constexpr int64_t kOverflowConstant = 1000;
  std::vector<SymbolicExpr> worker_exprs(kNumThreads);
  {
    absl::Notification start;
    tsl::thread::ThreadPool pool(tsl::Env::Default(),
                                 "symbolic_expr_context_test", kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      pool.Schedule(CreateFromMlirContextTask{
          &start, &mlir_ctx, kOverflowConstant, &worker_exprs[t]});
    }
    start.Notify();
  }
  EXPECT_THAT(worker_exprs,
              Each(Eq(CreateSymbolicConstant(kOverflowConstant, sym_ctx))));

  mlir_ctx.disableMultithreading();
  EXPECT_FALSE(sym_ctx->is_thread_safe_locking_enabled());
}

TEST(SymbolicExprContextDeathTest, UnregisteredMlirContextDies) {
  mlir::MLIRContext mlir_ctx(mlir::MLIRContext::Threading::DISABLED);
  EXPECT_DEATH(CreateSymbolicConstant(0, &mlir_ctx),
               "RegisterSymbolicExprStorage must be called");
}

TEST(SymbolicExprContextDeathTest, BinaryOpMismatchedContextDiesInDebug) {
  SymbolicExprContext ctx_a;
  SymbolicExprContext ctx_b;
  // Exercises the `x + 0` simplification path before `GetOrCreateBinaryOp`.
  EXPECT_DEBUG_DEATH(
      CreateSymbolicBinaryOp(SymbolicExprType::kAdd,
                             CreateSymbolicVariable(0, &ctx_a),
                             CreateSymbolicConstant(0, &ctx_b), &ctx_b),
      "different SymbolicExprContext");
}

TEST(SymbolicExprContextPoolTest, StartsEmpty) {
  SymbolicExprContextPool pool = CreateSymbolicExprContextPool();
  EXPECT_EQ(pool.num_created(), 0);
  EXPECT_EQ(pool.num_available(), 0);
}

TEST(SymbolicExprContextPoolTest, CreatesSingleThreadedContextAndReusesIt) {
  SymbolicExprContextPool pool = CreateSymbolicExprContextPool();
  SymbolicExprContext* first_ptr = nullptr;
  {
    ASSERT_OK_AND_ASSIGN(SymbolicExprContextPool::BorrowedObject context,
                         pool.GetOrCreate());
    ASSERT_NE(context->get(), nullptr);
    EXPECT_FALSE((*context)->is_thread_safe_locking_enabled());
    first_ptr = context->get();
    EXPECT_EQ(pool.num_created(), 1);
    EXPECT_EQ(pool.num_available(), 0);
  }
  EXPECT_EQ(pool.num_created(), 1);
  EXPECT_EQ(pool.num_available(), 1);

  ASSERT_OK_AND_ASSIGN(SymbolicExprContextPool::BorrowedObject reused,
                       pool.GetOrCreate());
  EXPECT_EQ(reused->get(), first_ptr);
  EXPECT_EQ(pool.num_created(), 1);
}

TEST(SymbolicExprContextPoolTest, CreatesDistinctContextsWhileBorrowed) {
  SymbolicExprContextPool pool = CreateSymbolicExprContextPool();
  {
    ASSERT_OK_AND_ASSIGN(SymbolicExprContextPool::BorrowedObject first,
                         pool.GetOrCreate());
    ASSERT_OK_AND_ASSIGN(SymbolicExprContextPool::BorrowedObject second,
                         pool.GetOrCreate());
    EXPECT_NE(first->get(), second->get());
    EXPECT_EQ(pool.num_created(), 2);
    EXPECT_EQ(pool.num_available(), 0);
  }
  EXPECT_EQ(pool.num_created(), 2);
  EXPECT_EQ(pool.num_available(), 2);
}

}  // namespace
}  // namespace xla
