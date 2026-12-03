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

#include "xla/tsl/concurrency/future.h"

#include <any>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/tsl/concurrency/executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/tsl/platform/threadpool.h"

namespace tsl {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Not;
using ::testing::Pointee;

// Check that we correctly detect move-only types.
static_assert(internal::IsMoveOnly<std::unique_ptr<int32_t>>::value);
static_assert(
    internal::IsMoveOnly<std::vector<std::unique_ptr<int32_t>>>::value);

// IsMappable for Future types: only void can be produced from Future<void>.
static_assert(internal::IsMappable<void, Future<>>::value);
static_assert(!internal::IsMappable<int32_t, Future<>>::value);
static_assert(internal::IsMappable<int32_t, Future<int32_t>>::value);
static_assert(!internal::IsMappable<int32_t, Future<std::string>>::value);

// Inline executor that counts the number of tasks executed.
struct CountingExecutor : public Executor {
  void Execute(Task task) final {
    ++num_tasks;
    std::move(task)();
  }

  int32_t num_tasks = 0;
};

TEST(FutureTest, StatusConstructedFuture) {
  Future<> future = Future<>(absl::OkStatus());
  EXPECT_TRUE(future.IsReady());
  EXPECT_EQ(future.Await(), absl::OkStatus());
}

TEST(FutureTest, FutureBoolCopyAndMoveDoesNotConvertViaOperatorBool) {
  auto [promise, future] = MakePromise<bool>();
  EXPECT_FALSE(future.IsReady());

  // Copying a non-const Future<bool> lvalue must copy the future (sharing the
  // pending async value), not invoke operator bool() via Future(U&&).
  Future<bool> copied_from_non_const = future;
  EXPECT_FALSE(copied_from_non_const.IsReady());

  // Moving a const Future<bool> rvalue (e.g. when moving a lambda that captured
  // Future<bool> by value) must copy the future, not invoke operator bool().
  const Future<bool> const_future = future;
  Future<bool> moved_from_const = std::move(const_future);
  EXPECT_FALSE(moved_from_const.IsReady());

  promise.Set(false);
  EXPECT_TRUE(copied_from_non_const.IsReady());
  EXPECT_THAT(copied_from_non_const.Await(), IsOkAndHolds(false));
  EXPECT_TRUE(moved_from_const.IsReady());
  EXPECT_THAT(moved_from_const.Await(), IsOkAndHolds(false));
}

TEST(FutureTest, ValueConstructedFuture) {
  Future<int32_t> future = Future<int32_t>(42);
  EXPECT_TRUE(future.IsReady());
  EXPECT_EQ(future.Await(), absl::StatusOr<int32_t>(42));
}

TEST(FutureTest, StatelessFuture) {
  auto [promise, future] = MakePromise();

  EXPECT_FALSE(future.IsReady());
  promise.Set();
  EXPECT_TRUE(future.IsReady());

  EXPECT_EQ(future.Await(), absl::OkStatus());

  future.OnReady(
      [](absl::Status status) { EXPECT_EQ(status, absl::OkStatus()); });
}

TEST(FutureTest, CreateFutureFromPromise) {
  auto [promise, _] = MakePromise<int32_t>();
  Future<int32_t> future = promise.future();

  EXPECT_FALSE(future.IsReady());
  promise.Set(42);
  EXPECT_EQ(*future.Await(), 42);
}

TEST(FutureTest, StatefulFutureToStateless) {
  auto [promise, future] = MakePromise<int32_t>();
  Future<> ready_future = future.GetReadyFuture();

  EXPECT_FALSE(ready_future.IsReady());
  promise.Set(42);
  EXPECT_EQ(ready_future.Await(), absl::OkStatus());
}

TEST(FutureTest, StatefulFutureToStatelessError) {
  auto [promise, future] = MakePromise<int32_t>();
  Future<> ready_future = future.GetReadyFuture();

  EXPECT_FALSE(ready_future.IsReady());
  promise.Set(absl::InternalError("test"));
  EXPECT_EQ(ready_future.Await(), absl::InternalError("test"));
}

TEST(FutureTest, MoveOnlyFutureToStateless) {
  auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();
  Future<> ready_future = future.GetReadyFuture();

  EXPECT_FALSE(future.IsReady());
  EXPECT_FALSE(ready_future.IsReady());

  promise.Set(std::make_unique<int32_t>(42));
  EXPECT_EQ(ready_future.Await(), absl::OkStatus());
}

TEST(FutureTest, MoveOnlyFutureToStatelessError) {
  auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();
  Future<> ready_future = future.GetReadyFuture();

  EXPECT_FALSE(future.IsReady());
  EXPECT_FALSE(ready_future.IsReady());

  promise.Set(absl::InternalError("test"));
  EXPECT_EQ(ready_future.Await(), absl::InternalError("test"));
}

TEST(FutureTest, CopyableFuture) {
  auto [promise, future] = MakePromise<int32_t>();

  Future<int32_t> copy_constructed(future);
  Future<int32_t> copy_assigned = future;

  EXPECT_FALSE(copy_constructed.IsReady());
  EXPECT_FALSE(copy_assigned.IsReady());
  promise.Set(42);
  EXPECT_TRUE(copy_constructed.IsReady());
  EXPECT_TRUE(copy_assigned.IsReady());
}

// `std::any` is constructible from any copy-constructible type, so checking
// whether Future<std::any> is copy-constructible must not ask whether
// `std::any` is constructible from the future itself (a recursive constraint).
TEST(FutureTest, CopyableFutureOfAny) {
  struct Holder {
    Future<std::any> future;
  };

  auto [promise, future] = MakePromise<std::any>();
  Holder holder{future};

  Future<std::any> copy_constructed(future);
  Future<std::any> copy_assigned = future;
  auto captured = [holder] { return holder.future.IsReady(); };

  EXPECT_FALSE(copy_constructed.IsReady());
  EXPECT_FALSE(copy_assigned.IsReady());
  EXPECT_FALSE(captured());
  promise.Set(std::any(42));
  EXPECT_TRUE(copy_constructed.IsReady());
  EXPECT_TRUE(copy_assigned.IsReady());
  EXPECT_TRUE(captured());
  ASSERT_OK(copy_constructed.Await());
  EXPECT_EQ(std::any_cast<int>(*copy_constructed.Await()), 42);
}

TEST(FutureTest, MoveConstructedFuture) {
  auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();

  Future<std::unique_ptr<int32_t>> move_constructed(std::move(future));

  EXPECT_FALSE(move_constructed.IsReady());
  promise.Set(std::make_unique<int32_t>(42));
  EXPECT_TRUE(move_constructed.IsReady());
}

TEST(FutureTest, MoveAssignedFuture) {
  auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();

  Future<std::unique_ptr<int32_t>> move_assigned = std::move(future);

  EXPECT_FALSE(move_assigned.IsReady());
  promise.Set(std::make_unique<int32_t>(42));
  EXPECT_TRUE(move_assigned.IsReady());
}

TEST(FutureTest, StatusImplicitConversion) {
  Future<> future = absl::OkStatus();
  EXPECT_OK(future.Await());

  future = absl::InternalError("test");
  EXPECT_THAT(future.Await(), StatusIs(absl::StatusCode::kInternal, "test"));
}

TEST(FutureTest, ValueImplicitConversion) {
  Future<int> future = 42;
  EXPECT_THAT(future.Await(), IsOkAndHolds(42));

  future = absl::InternalError("test");
  EXPECT_THAT(future.Await(), StatusIs(absl::StatusCode::kInternal, "test"));
}

TEST(FutureTest, StatusMacro) {
  auto f = [&](absl::StatusOr<int> value) -> tsl::Future<int> {
    ABSL_ASSIGN_OR_RETURN(const int x, value);
    return x;
  };

  EXPECT_THAT(f(42).Await(), IsOkAndHolds(42));
  EXPECT_THAT(f(absl::InternalError("test")).Await(),
              StatusIs(absl::StatusCode::kInternal, "test"));
}

TEST(FutureTest, AwaitMoveOnlyFuture) {
  auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();

  promise.Set(std::make_unique<int32_t>(42));

  EXPECT_EQ(**future.Await(), 42);
  EXPECT_EQ(**std::move(future).Await(), 42);
}

TEST(FutureTest, OnReadyRvalueFuture) {
  auto [promise, future] = MakePromise<int32_t>();

  promise.Set(42);

  future.OnReady([](const absl::StatusOr<int32_t>& value) {
    EXPECT_THAT(value, IsOkAndHolds(42));
  });

  std::move(future).OnReady([](absl::StatusOr<int32_t> value) {
    EXPECT_THAT(value, IsOkAndHolds(42));
  });
}

TEST(FutureTest, OnReadyMoveOnlyFuture) {
  auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();

  promise.Set(std::make_unique<int32_t>(42));

  future.OnReady([](const absl::StatusOr<std::unique_ptr<int32_t>>& value) {
    EXPECT_THAT(value, IsOkAndHolds(Pointee(42)));
  });

  std::move(future).OnReady([](absl::StatusOr<std::unique_ptr<int32_t>> value) {
    EXPECT_THAT(value, IsOkAndHolds(Pointee(42)));
  });
}

TEST(FutureTest, PromiseNotSet) {
  Future<> future;
  {
    Promise<> promise;
    std::tie(promise, future) = MakePromise();
  }
  ASSERT_TRUE(future.IsReady());
  EXPECT_THAT(future.Await(), Not(IsOk()));
}

TEST(FutureTest, PromiseSetTwice) {
  auto [promise, future] = MakePromise();
  promise.Set();
  EXPECT_DEATH(promise.Set(), "Promise must not be fulfilled more than once");
}

TEST(FutureTest, UnlinkedPromiseIsUnique) {
  auto [promise, future] = MakePromise();
  EXPECT_FALSE(promise.IsUniqueReference());
  future = {};
  EXPECT_TRUE(promise.IsUniqueReference());
}

TEST(FutureTest, PromiseIsUnique) {
  auto [promise, future] = MakePromise();

  // Future is linked to the promise object.
  EXPECT_FALSE(promise.IsUniqueReference());

  // Future is destroyed, but we added a callback to underlying value.
  future.OnReady([](const absl::Status&) {});
  future = {};
  EXPECT_FALSE(promise.IsUniqueReference());

  // Once promise is fulfilled, the callback is executed, and because we
  // destroyed the future, the underlying value is not referenced by anyone
  // else, and the promise becomes unique.
  promise.Set();
  EXPECT_TRUE(promise.IsUniqueReference());
}

TEST(FutureTest, MapCopyableFuture) {
  auto [promise, future] = MakePromise<int32_t>();
  Future<float> mapped = future.Map([](int32_t v) { return v * 2.0f; });

  EXPECT_FALSE(future.IsReady());
  EXPECT_FALSE(mapped.IsReady());

  promise.Set(42);
  EXPECT_TRUE(future.IsReady());
  EXPECT_TRUE(mapped.IsReady());

  EXPECT_EQ(*future.Await(), 42);
  EXPECT_EQ(*mapped.Await(), 84.0f);

  Future<int32_t> mapped_again =
      std::move(mapped).Map([](float v) -> int32_t { return v; });
  EXPECT_EQ(*mapped_again.Await(), 84);
}

TEST(FutureTest, MapCopyableFutureError) {
  auto [promise, future] = MakePromise<int32_t>();
  Future<float> mapped = future.Map([](int32_t v) { return v * 2.0f; });

  promise.Set(absl::InternalError("test"));
  EXPECT_TRUE(mapped.IsReady());
  EXPECT_EQ(mapped.Await().status(), absl::InternalError("test"));
}

TEST(FutureTest, MapMoveOnlyFuture) {
  auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();

  Future<std::unique_ptr<float>> mapped =
      std::move(future).Map([](std::unique_ptr<int32_t> v) {
        return std::make_unique<float>(*v * 2.0f);
      });

  EXPECT_FALSE(mapped.IsReady());

  promise.Set(std::make_unique<int32_t>(42));

  EXPECT_TRUE(mapped.IsReady());
  EXPECT_EQ(**mapped.Await(), 84.0f);
}

TEST(FutureTest, MapMoveOnlyFutureError) {
  auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();
  Future<std::unique_ptr<float>> mapped =
      std::move(future).Map([](std::unique_ptr<int32_t> v) {
        return std::make_unique<float>(*v * 2.0f);
      });

  promise.Set(absl::InternalError("test"));
  EXPECT_TRUE(mapped.IsReady());
  EXPECT_EQ(mapped.Await().status(), absl::InternalError("test"));
}

TEST(FutureTest, MapCopyableWithInplaceConstructor) {
  struct Struct {
    Struct(int32_t v) : v(v) {}  // NOLINT
    int32_t v;
  };

  auto [promise, future] = MakePromise<int32_t>();
  Future<Struct> mapped = future.Map<Struct>([](int32_t v) { return v; });

  promise.Set(42);
  EXPECT_TRUE(mapped.IsReady());
  EXPECT_EQ(mapped.Await()->v, 42);
}

TEST(FutureTest, MapMoveOnlyWithInplaceConstructor) {
  struct Struct {
    Struct(int32_t v) : v(v) {}  // NOLINT
    int32_t v;
  };

  auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();
  Future<Struct> mapped = std::move(future).Map<Struct>(
      [](std::unique_ptr<int32_t> v) { return *v; });

  promise.Set(std::make_unique<int32_t>(42));
  EXPECT_TRUE(mapped.IsReady());
  EXPECT_EQ(mapped.Await()->v, 42);
}

TEST(FutureTest, MapStatelessUnusedResult) {
  auto [promise, future] = MakePromise();

  bool called = false;
  // We intentionally drop returned future to test that promise will not
  // execute map functor.
  (void)future.Map([&]() { called = true; });
  promise.Set(absl::OkStatus());
  EXPECT_FALSE(called);
}

TEST(FutureTest, MapStatelessOnExecutorUnusedResult) {
  auto [promise, future] = MakePromise();

  CountingExecutor executor;
  bool called = false;
  // We intentionally drop returned future to test that promise will not
  // execute map functor.
  (void)future.Map(executor, [&]() { called = true; });
  promise.Set(absl::OkStatus());
  EXPECT_FALSE(called);
  EXPECT_EQ(executor.num_tasks, 0);
}

TEST(FutureTest, MapStatefulUnusedResult) {
  auto [promise, future] = MakePromise<int32_t>();

  bool called = false;
  // We intentionally drop returned future to test that promise will not
  // execute map functor.
  (void)future.Map([&](int) { called = true; });
  promise.Set(1);
  EXPECT_FALSE(called);
}

TEST(FutureTest, MapStatefulOnExecutorUnusedResult) {
  auto [promise, future] = MakePromise<int32_t>();

  CountingExecutor executor;
  bool called = false;
  // We intentionally drop returned future to test that promise will not
  // execute map functor.
  (void)future.Map(executor, [&](int32_t) { called = true; });
  promise.Set(1);
  EXPECT_FALSE(called);
  EXPECT_EQ(executor.num_tasks, 0);
}

TEST(FutureTest, MapStatefulRvalueOnExecutorUnusedResult) {
  auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();

  CountingExecutor executor;
  bool called = false;
  // We intentionally drop returned future to test that promise will not
  // execute map functor.
  (void)std::move(future).Map(executor, [&](auto) { called = true; });
  promise.Set(std::make_unique<int32_t>(1));
  EXPECT_FALSE(called);
  EXPECT_EQ(executor.num_tasks, 0);
}

TEST(FutureTest, TryMapCopyableFutureToStateless) {
  auto [promise, future] = MakePromise<int32_t>();
  promise.Set(42);

  {
    Future<> mapped = future.Map([](int32_t) { return absl::OkStatus(); });
    EXPECT_EQ(mapped.Await(), absl::OkStatus());
  }

  {
    Future<> mapped =
        future.Map([](int32_t) { return absl::InternalError("test"); });
    EXPECT_EQ(mapped.Await(), absl::InternalError("test"));
  }
}

TEST(FutureTest, TryMapCopyableFuture) {
  auto [promise, future] = MakePromise<int32_t>();
  Future<float> mapped =
      future.Map([](int32_t v) -> absl::StatusOr<float> { return v * 2.0f; });

  EXPECT_FALSE(future.IsReady());
  EXPECT_FALSE(mapped.IsReady());

  promise.Set(42);
  EXPECT_TRUE(future.IsReady());
  EXPECT_TRUE(mapped.IsReady());

  EXPECT_EQ(*future.Await(), 42);
  EXPECT_EQ(*mapped.Await(), 84.0f);

  Future<int32_t> mapped_again = std::move(mapped).Map(
      [](float v) -> absl::StatusOr<int32_t> { return v; });
  EXPECT_EQ(*mapped_again.Await(), 84);
}

TEST(FutureTest, TryMapCopyableFutureForwardError) {
  auto [promise, future] = MakePromise<int32_t>();
  Future<float> mapped =
      future.Map([](int32_t v) -> absl::StatusOr<float> { return v * 2.0f; });

  promise.Set(absl::InternalError("test"));
  EXPECT_TRUE(mapped.IsReady());
  EXPECT_EQ(mapped.Await().status(), absl::InternalError("test"));
}

TEST(FutureTest, TryMapCopyableFutureCreateError) {
  auto [promise, future] = MakePromise<int32_t>();
  Future<float> mapped = future.Map([](int32_t v) -> absl::StatusOr<float> {
    return absl::InternalError("test");
  });

  promise.Set(42);
  EXPECT_TRUE(mapped.IsReady());
  EXPECT_EQ(mapped.Await().status(), absl::InternalError("test"));
}

TEST(FutureTest, TryMapMoveOnlyFutureToStateless) {
  auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();
  promise.Set(std::make_unique<int32_t>(42));

  Future<> mapped = std::move(future).Map(
      [](std::unique_ptr<int32_t>) { return absl::OkStatus(); });
  EXPECT_EQ(mapped.Await(), absl::OkStatus());
}

TEST(FutureTest, TryMapMoveOnlyFuture) {
  auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();

  Future<std::unique_ptr<float>> mapped = std::move(future).Map(
      [](std::unique_ptr<int32_t> v) -> absl::StatusOr<std::unique_ptr<float>> {
        return std::make_unique<float>(*v * 2.0f);
      });

  EXPECT_FALSE(mapped.IsReady());

  promise.Set(std::make_unique<int32_t>(42));

  EXPECT_TRUE(mapped.IsReady());
  EXPECT_EQ(**mapped.Await(), 84.0f);
}

TEST(FutureTest, TryMapMoveOnlyFutureForwardError) {
  auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();

  Future<std::unique_ptr<float>> mapped = std::move(future).Map(
      [](std::unique_ptr<int32_t> v) -> absl::StatusOr<std::unique_ptr<float>> {
        return std::make_unique<float>(*v * 2.0f);
      });

  EXPECT_FALSE(mapped.IsReady());

  promise.Set(absl::InternalError("test"));

  EXPECT_TRUE(mapped.IsReady());
  EXPECT_EQ(mapped.Await().status(), absl::InternalError("test"));
}

TEST(FutureTest, MapFutureCopies) {
  auto [promise, future] = MakePromise<std::shared_ptr<int32_t>>();
  promise.Set(std::make_shared<int32_t>(42));

  Future<std::shared_ptr<int32_t>> future0 = future;
  Future<std::shared_ptr<int32_t>> future1 = future;

  Future<> future2 = std::move(future0).Map(
      [](std::shared_ptr<int32_t>) { return absl::OkStatus(); });
  Future<> future3 = std::move(future1).Map(
      [](std::shared_ptr<int32_t>) { return absl::OkStatus(); });

  EXPECT_EQ(future2.Await(), absl::OkStatus());
  EXPECT_EQ(future3.Await(), absl::OkStatus());

  // Check that future holds a valid shared pointer, and it was not actually
  // moved to any of the functors.
  EXPECT_EQ(**future.Await(), 42);
}

TEST(FutureTest, TryMapMoveOnlyFutureCreateError) {
  auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();

  Future<std::unique_ptr<float>> mapped = std::move(future).Map(
      [](std::unique_ptr<int32_t> v) -> absl::StatusOr<std::unique_ptr<float>> {
        return absl::InternalError("test");
      });

  EXPECT_FALSE(mapped.IsReady());

  promise.Set(std::make_unique<int32_t>(42));

  EXPECT_TRUE(mapped.IsReady());
  EXPECT_EQ(mapped.Await().status(), absl::InternalError("test"));
}

TEST(FutureTest, MapWithVoidFunctor) {
  {
    auto [promise, future] = MakePromise();
    promise.Set(absl::OkStatus());

    Future<> mapped = future.Map([] {});
    EXPECT_EQ(mapped.Await(), absl::OkStatus());
  }

  {
    auto [promise, future] = MakePromise<int32_t>();
    promise.Set(42);

    Future<> mapped = future.Map([](int32_t value) { EXPECT_EQ(value, 42); });
    EXPECT_EQ(mapped.Await(), absl::OkStatus());
  }

  {
    auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();
    promise.Set(std::make_unique<int32_t>(42));

    Future<> mapped = std::move(future).Map(
        [](std::unique_ptr<int32_t> value) { EXPECT_EQ(*value, 42); });
    EXPECT_EQ(mapped.Await(), absl::OkStatus());
  }
}

TEST(FutureTest, MapDoesNotCopy) {
  static int32_t counter = 0;

  // A trivial class that counts how many times the copy constructor is called.
  struct Data {
    Data() = default;

    Data(const Data& other) { ++counter; }
    Data(Data&& other) {}

    Data& operator=(Data& other) = delete;
    Data& operator=(Data&& other) = delete;
  };

  auto [promise, future] = MakePromise<Data>();

  Future<> m0 = future.Map([](const Data& data) {});
  Future<> m1 = future.Map([](Data data) {});
  Future<> m2 = std::move(future).Map([](const Data& data) {});

  promise.Set(Data{});

  EXPECT_EQ(m0.Await(), absl::OkStatus());
  EXPECT_EQ(m1.Await(), absl::OkStatus());
  EXPECT_EQ(m2.Await(), absl::OkStatus());

  EXPECT_EQ(counter, 1);
};

TEST(FutureTest, DetachDoesnNotCopy) {
  CountingExecutor executor;
  static int32_t counter = 0;

  // A trivial class that counts how many times the copy constructor is called.
  struct Data {
    Data() = default;

    Data(const Data& other) { ++counter; }
    Data(Data&& other) {}

    Data& operator=(Data& other) = delete;
    Data& operator=(Data&& other) = delete;
  };

  auto [promise, future] = MakePromise<Data>();
  auto detached = future.Detach(executor);

  Future<> m0 = future.Map([](const Data& data) {});
  Future<> m1 = detached.Map([](const Data& data) {});

  promise.Set(Data{});

  EXPECT_EQ(m0.Await(), absl::OkStatus());
  EXPECT_EQ(m1.Await(), absl::OkStatus());

  EXPECT_EQ(counter, 0);
  EXPECT_EQ(executor.num_tasks, 1);
};

TEST(FutureTest, DetachAndMap) {
  CountingExecutor executor;

  auto [promise, future] = MakePromise();

  Future<> mapped = future.Detach(executor).Map([] {});
  promise.Set(absl::OkStatus());

  EXPECT_EQ(mapped.Await(), absl::OkStatus());
  EXPECT_EQ(executor.num_tasks, 1);
};

TEST(FutureTest, MakeDetachedFuture) {
  CountingExecutor executor;

  {  // Stateless future.
    auto [promise, future] = MakePromise(executor);
    Future<> mapped = future.Map([] {});
    promise.Set(absl::OkStatus());

    EXPECT_EQ(mapped.Await(), absl::OkStatus());
    EXPECT_EQ(executor.num_tasks, 1);
  }

  {  // Stateful future.
    auto [promise, future] = MakePromise<int32_t>(executor);
    Future<> mapped = future.Map([](int32_t value) { EXPECT_EQ(value, 42); });
    promise.Set(42);

    EXPECT_EQ(mapped.Await(), absl::OkStatus());
    EXPECT_EQ(executor.num_tasks, 2);
  }
};

TEST(FutureTest, DetachMoveOnly) {
  CountingExecutor executor;
  static int32_t counter = 0;

  auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();
  auto detached = std::move(future).Detach(executor);

  Future<> m0 = std::move(detached).Map([](std::unique_ptr<int32_t> value) {
    EXPECT_TRUE(value);
    EXPECT_EQ(*value, 42);
  });

  promise.Set(std::make_unique<int32_t>(42));
  EXPECT_EQ(m0.Await(), absl::OkStatus());

  EXPECT_EQ(counter, 0);
  EXPECT_EQ(executor.num_tasks, 1);
};

TEST(FutureTest, DetachOnThreadPool) {
  // We use static thread local counter to make sure that all callbacks are
  // executed on a thread inside the thread pool.
  static thread_local int32_t counter = 0;

  thread::ThreadPool thread_pool(Env::Default(), "test", 4);
  Executor* executor = thread_pool.AsExecutor();

  {  // Test both lvalue and rvalue stateless detached futures.
    auto [promise, future] = MakePromise();
    Future<> detached = future.Detach(*executor);
    detached.OnReady([](auto) { counter++; });
    future.Detach(*executor).OnReady([](auto) { counter++; });
    promise.Set(absl::OkStatus());
  }

  {  // Test both lvalue and rvalue stateful detached futures.
    auto [promise, future] = MakePromise<int32_t>();
    Future<int32_t> detached = future.Detach(*executor);
    detached.OnReady([](auto) { counter++; });
    future.Detach(*executor).OnReady([](auto) { counter++; });
    promise.Set(42);
  }

  {  // Test detached future with move-only payload.
    auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();
    std::move(future).Detach(*executor).OnReady([](auto) { counter++; });
    promise.Set(std::make_unique<int32_t>(42));
  }

  // Check that no callbacks were executed on the thread that sets the promise.
  EXPECT_EQ(counter, 0);
}

TEST(FutureTest, NoOpDetachDoesNotExecute) {
  auto [promise, future] = MakePromise();

  CountingExecutor executor;
  (void)future.Detach(executor);
  promise.Set(absl::OkStatus());
  EXPECT_EQ(executor.num_tasks, 0);
}

TEST(FutureTest, NoOpMoveOnlyDetachDoesNotExecute) {
  auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();

  CountingExecutor executor;
  (void)std::move(future).Detach(executor);
  promise.Set(std::make_unique<int32_t>(42));
  EXPECT_EQ(executor.num_tasks, 0);
}

TEST(FutureTest, MapOnExecutorDoesNotCopy) {
  thread::ThreadPool thread_pool(Env::Default(), "test", 4);
  Executor* executor = thread_pool.AsExecutor();

  static int32_t counter = 0;

  // A trivial class that counts how many times the copy constructor is called.
  struct Data {
    Data() = default;

    Data(const Data& other) { ++counter; }
    Data(Data&& other) {}

    Data& operator=(Data& other) = delete;
    Data& operator=(Data&& other) = delete;
  };

  auto [promise, future] = MakePromise<Data>();

  Future<> m0 = future.Map(*executor, [](const Data& data) {});
  Future<> m1 = future.Map(*executor, [](Data data) {});
  Future<> m2 = std::move(future).Map(*executor, [](const Data& data) {});

  promise.Set(Data{});

  EXPECT_EQ(m0.Await(), absl::OkStatus());
  EXPECT_EQ(m1.Await(), absl::OkStatus());
  EXPECT_EQ(m2.Await(), absl::OkStatus());

  EXPECT_EQ(counter, 1);
};

TEST(FutureTest, StatelessError) {
  auto [promise, future] = MakePromise();

  EXPECT_FALSE(future.IsReady());
  promise.Set(absl::InternalError("test"));
  EXPECT_TRUE(future.IsReady());

  absl::Status status = future.Await();
  EXPECT_EQ(status, absl::InternalError("test"));

  future.OnReady([](absl::Status status) {
    EXPECT_EQ(status, absl::InternalError("test"));
  });
}

TEST(FutureTest, StatelessImmediate) {
  Future<> ok_future(absl::OkStatus());
  Future<> error_future(absl::InternalError("test"));

  EXPECT_TRUE(ok_future.IsReady());
  EXPECT_TRUE(error_future.IsReady());

  EXPECT_EQ(ok_future.Await(), absl::OkStatus());
  EXPECT_EQ(error_future.Await(), absl::InternalError("test"));

  ok_future.OnReady(
      [](absl::Status status) { EXPECT_EQ(status, absl::OkStatus()); });

  error_future.OnReady([](absl::Status status) {
    EXPECT_EQ(status, absl::InternalError("test"));
  });
}

TEST(FutureTest, MapStatelessFuture) {
  auto [promise, future] = MakePromise();
  Future<float> mapped = future.Map([]() { return 42.0f; });

  EXPECT_FALSE(future.IsReady());
  EXPECT_FALSE(mapped.IsReady());

  promise.Set(absl::OkStatus());
  EXPECT_TRUE(future.IsReady());
  EXPECT_TRUE(mapped.IsReady());

  EXPECT_EQ(future.Await(), absl::OkStatus());
  EXPECT_EQ(*mapped.Await(), 42.0f);
}

TEST(FutureTest, MapStatelessToStatus) {
  auto [promise, future] = MakePromise();
  promise.Set(absl::OkStatus());

  {
    Future<> mapped = future.Map([] { return absl::OkStatus(); });
    EXPECT_TRUE(mapped.IsReady());
    EXPECT_EQ(mapped.Await(), absl::OkStatus());
  }

  {
    Future<> mapped = future.Map([] { return absl::InternalError("test"); });
    EXPECT_TRUE(mapped.IsReady());
    EXPECT_EQ(mapped.Await(), absl::InternalError("test"));
  }
}

TEST(FutureTest, MapStatelessErrorToStatus) {
  auto [promise, future] = MakePromise();
  promise.Set(absl::InternalError("test"));

  Future<> mapped = future.Map([] { return absl::OkStatus(); });
  EXPECT_TRUE(mapped.IsReady());
  EXPECT_EQ(mapped.Await(), absl::InternalError("test"));
}

TEST(FutureTest, MapStatelessFutureError) {
  auto [promise, future] = MakePromise();
  Future<float> mapped = future.Map([]() { return 42.0f; });

  EXPECT_FALSE(future.IsReady());
  EXPECT_FALSE(mapped.IsReady());

  promise.Set(absl::InternalError("test"));
  EXPECT_TRUE(future.IsReady());
  EXPECT_TRUE(mapped.IsReady());

  EXPECT_EQ(future.Await(), absl::InternalError("test"));
  EXPECT_EQ(mapped.Await().status(), absl::InternalError("test"));
}

TEST(FutureTest, MapStatelessFutureToStatusOr) {
  auto [promise, future] = MakePromise();
  Future<float> mapped =
      future.Map([]() -> absl::StatusOr<float> { return 42.0f; });

  EXPECT_FALSE(future.IsReady());
  EXPECT_FALSE(mapped.IsReady());

  promise.Set(absl::OkStatus());
  EXPECT_TRUE(future.IsReady());
  EXPECT_TRUE(mapped.IsReady());

  EXPECT_EQ(future.Await(), absl::OkStatus());
  EXPECT_EQ(*mapped.Await(), 42.0f);
}

TEST(FutureTest, MapStatelessFutureForwardError) {
  auto [promise, future] = MakePromise();
  Future<float> mapped =
      future.Map([]() -> absl::StatusOr<float> { return 42.0f; });

  promise.Set(absl::InternalError("test"));
  EXPECT_TRUE(mapped.IsReady());
  EXPECT_EQ(mapped.Await().status(), absl::InternalError("test"));
}

TEST(FutureTest, MapStatelessFutureCreateError) {
  auto [promise, future] = MakePromise();
  Future<float> mapped = future.Map(
      []() -> absl::StatusOr<float> { return absl::InternalError("test"); });

  promise.Set(absl::OkStatus());
  EXPECT_TRUE(mapped.IsReady());
  EXPECT_EQ(mapped.Await().status(), absl::InternalError("test"));
}

TEST(FutureTest, MapToStatelessFuture) {
  auto [promise, future] = MakePromise();
  Future<float> mapped = future.MapTo(42.0f);

  EXPECT_FALSE(future.IsReady());
  EXPECT_FALSE(mapped.IsReady());

  promise.Set(absl::OkStatus());
  EXPECT_TRUE(future.IsReady());
  EXPECT_TRUE(mapped.IsReady());

  EXPECT_EQ(future.Await(), absl::OkStatus());
  EXPECT_EQ(*mapped.Await(), 42.0f);
}

TEST(FutureTest, StatefulFuture) {
  auto [promise, future] = MakePromise<int32_t>();

  EXPECT_FALSE(future.IsReady());
  promise.Set(42);
  EXPECT_TRUE(future.IsReady());

  future.OnReady([](absl::StatusOr<int32_t> value) { EXPECT_EQ(*value, 42); });
}

TEST(FutureTest, StatusFuture) {
  auto [promise, future] = MakePromise();

  EXPECT_FALSE(future.IsReady());
  promise.Set(absl::OkStatus());
  EXPECT_TRUE(future.IsReady());

  future.OnReady(
      [](absl::Status status) { EXPECT_EQ(status, absl::OkStatus()); });
}

TEST(FutureTest, StatusOrFuture) {
  auto [promise, future] = MakePromise<int32_t>();

  EXPECT_FALSE(future.IsReady());
  promise.Set(42);
  EXPECT_TRUE(future.IsReady());

  future.OnReady([](absl::StatusOr<int32_t> value) { EXPECT_EQ(*value, 42); });
}

TEST(FutureTest, JoinFutures) {
  auto empty_join = JoinFutures({});
  EXPECT_TRUE(empty_join.IsReady());
  EXPECT_EQ(empty_join.Await(), absl::OkStatus());

  auto [promise0, future0] = MakePromise();
  auto [promise1, future1] = MakePromise();

  std::vector<Future<>> futures0 = {future0};
  std::vector<Future<>> futures1 = {future0, future1};

  auto join_one = JoinFutures(futures0);
  EXPECT_FALSE(join_one.IsReady());

  auto join_two = JoinFutures(futures1);
  EXPECT_FALSE(join_two.IsReady());

  promise0.Set();
  EXPECT_TRUE(join_one.IsReady());
  EXPECT_FALSE(join_two.IsReady());
  EXPECT_EQ(join_one.Await(), absl::OkStatus());

  promise1.Set();
  EXPECT_TRUE(join_two.IsReady());
  EXPECT_EQ(join_two.Await(), absl::OkStatus());
}

TEST(FutureTest, JoinErrors) {
  auto empty_join = JoinFutures({});
  EXPECT_TRUE(empty_join.IsReady());
  EXPECT_EQ(empty_join.Await(), absl::OkStatus());

  auto [promise0, future0] = MakePromise();
  auto [promise1, future1] = MakePromise();

  std::vector<Future<>> futures0 = {future0};
  std::vector<Future<>> futures1 = {future0, future1};

  auto join_one = JoinFutures(futures0);
  EXPECT_FALSE(join_one.IsReady());

  auto join_two = JoinFutures(futures1);
  EXPECT_FALSE(join_two.IsReady());

  promise0.Set(absl::InternalError("error #0"));
  EXPECT_TRUE(join_one.IsReady());
  EXPECT_FALSE(join_two.IsReady());
  EXPECT_EQ(join_one.Await(), absl::InternalError("error #0"));

  promise1.Set(absl::InternalError("error #1"));
  EXPECT_TRUE(join_two.IsReady());
  EXPECT_EQ(join_two.Await(), absl::InternalError("error #0"));
}

TEST(FutureTest, JoinInvalid) {
  auto [promise0, future0] = MakePromise();
  auto [promise1, future1] = MakePromise();

  std::vector<Future<>> futures0 = {future0, {}};
  std::vector<Future<>> futures1 = {future0, {}, future1};

  auto join_one = JoinFutures(futures0);
  EXPECT_FALSE(join_one.IsValid());

  auto join_two = JoinFutures(futures1);
  EXPECT_FALSE(join_two.IsValid());

  promise0.Set();
  promise1.Set();
}

TEST(FutureTest, JoinCopyableFutures) {
  auto [promise0, future0] = MakePromise<int32_t>();
  auto [promise1, future1] = MakePromise<int32_t>();

  std::vector<Future<int32_t>> futures0 = {future0};
  std::vector<Future<int32_t>> futures1 = {future0, future1};

  Future<std::vector<int32_t>> join_one = JoinFutures<int32_t>(futures0);
  EXPECT_FALSE(join_one.IsReady());

  Future<std::vector<int32_t>> join_two = JoinFutures<int32_t>(futures1);
  EXPECT_FALSE(join_two.IsReady());

  // Set futures in reverse order to check that joined vector accumulates
  // results in the same order as futures.
  promise1.Set(2);
  promise0.Set(1);

  EXPECT_TRUE(join_one.IsReady());
  EXPECT_TRUE(join_two.IsReady());

  ASSERT_OK_AND_ASSIGN(std::vector<int32_t> v0, join_one.Await());
  ASSERT_OK_AND_ASSIGN(std::vector<int32_t> v1, join_two.Await());

  EXPECT_EQ(v0, std::vector<int32_t>({1}));
  EXPECT_EQ(v1, std::vector<int32_t>({1, 2}));
}

TEST(FutureTest, JoinCopyableFuturesError) {
  auto [promise0, future0] = MakePromise<int32_t>();
  auto [promise1, future1] = MakePromise<int32_t>();

  std::vector<Future<int32_t>> futures = {future0, future1};
  Future<std::vector<int32_t>> join_two = JoinFutures<int32_t>(futures);
  EXPECT_FALSE(join_two.IsReady());

  promise0.Set(absl::InternalError("error0"));
  promise1.Set(absl::InternalError("error1"));

  EXPECT_TRUE(join_two.IsReady());
  EXPECT_EQ(join_two.Await().status(), absl::InternalError("error0"));
}

TEST(FutureTest, JoinEmptyCopyableFutures) {
  std::vector<Future<int32_t>> futures;
  Future<std::vector<int32_t>> join = JoinFutures<int32_t>(futures);
  ASSERT_TRUE(join.IsValid());
  EXPECT_TRUE(join.IsReady());
  ASSERT_OK_AND_ASSIGN(std::vector<int32_t> v, join.Await());
  EXPECT_TRUE(v.empty());
}

TEST(FutureTest, JoinEmptyMoveOnlyFutures) {
  std::vector<Future<std::unique_ptr<int32_t>>> futures;
  Future<std::vector<std::unique_ptr<int32_t>>> join =
      JoinFutures<std::unique_ptr<int32_t>>(absl::MakeSpan(futures));
  ASSERT_TRUE(join.IsValid());
  EXPECT_TRUE(join.IsReady());
  ASSERT_OK_AND_ASSIGN(auto v, std::move(join).Await());
  EXPECT_TRUE(v.empty());
}

TEST(FutureTest, JoinMoveOnlyFuture) {
  auto [promise0, future0] = MakePromise<std::unique_ptr<int32_t>>();
  auto [promise1, future1] = MakePromise<std::unique_ptr<int32_t>>();

  std::vector<Future<std::unique_ptr<int32_t>>> futures;
  futures.push_back(std::move(future0));
  futures.push_back(std::move(future1));

  Future<std::vector<std::unique_ptr<int32_t>>> join_two =
      JoinFutures<std::unique_ptr<int32_t>>(absl::MakeSpan(futures));
  EXPECT_FALSE(join_two.IsReady());

  promise0.Set(std::make_unique<int32_t>(1));
  promise1.Set(std::make_unique<int32_t>(2));
  EXPECT_TRUE(join_two.IsReady());

  ASSERT_OK_AND_ASSIGN(auto vec, std::move(join_two).Await());
  ASSERT_EQ(vec.size(), 2);
  EXPECT_EQ(*vec[0], 1);
  EXPECT_EQ(*vec[1], 2);
}

TEST(FutureTest, JoinMoveOnlyFuturesError) {
  auto [promise0, future0] = MakePromise<std::unique_ptr<int32_t>>();
  auto [promise1, future1] = MakePromise<std::unique_ptr<int32_t>>();

  std::vector<Future<std::unique_ptr<int32_t>>> futures;
  futures.push_back(std::move(future0));
  futures.push_back(std::move(future1));

  Future<std::vector<std::unique_ptr<int32_t>>> join_two =
      JoinFutures<std::unique_ptr<int32_t>>(absl::MakeSpan(futures));
  EXPECT_FALSE(join_two.IsReady());

  promise0.Set(absl::InternalError("error0"));
  promise1.Set(absl::InternalError("error1"));

  EXPECT_TRUE(join_two.IsReady());
  EXPECT_EQ(join_two.Await().status(), absl::InternalError("error0"));
}

TEST(FutureTest, JoinStatically) {
  {
    Future<> joined = JoinFutures();
    EXPECT_TRUE(joined.IsReady());
  }

  {
    auto [promise, future] = MakePromise<int32_t>();
    Future<std::tuple<int32_t>> joined = JoinFutures(future);

    promise.Set(1);
    EXPECT_EQ(*joined.Await(), std::make_tuple(1));
  }

  {
    auto [promise0, future0] = MakePromise<>();
    auto [promise1, future1] = MakePromise<>();

    Future<> joined = JoinFutures(future0, future1);
    promise0.Set();
    promise1.Set();
    EXPECT_EQ(joined.Await(), absl::OkStatus());
  }

  {
    auto [promise0, future0] = MakePromise<>();
    auto [promise1, future1] = MakePromise<int32_t>();

    Future<std::tuple<int32_t>> joined = JoinFutures(future0, future1);
    promise0.Set();
    promise1.Set(1);
    EXPECT_EQ(*joined.Await(), std::make_tuple(1));
  }

  {
    auto [promise0, future0] = MakePromise<int32_t>();
    auto [promise1, future1] = MakePromise<int32_t>();

    Future<std::tuple<int32_t, int32_t>> joined = JoinFutures(future0, future1);
    promise0.Set(1);
    promise1.Set(2);
    EXPECT_EQ(*joined.Await(), std::make_tuple(1, 2));
  }

  {
    auto [promise0, future0] = MakePromise<int32_t>();
    auto [promise1, future1] = MakePromise<std::unique_ptr<int32_t>>();

    Future<std::tuple<int32_t, std::unique_ptr<int32_t>>> joined =
        JoinFutures(future0, std::move(future1));
    promise0.Set(1);
    promise1.Set(std::make_unique<int32_t>(2));
    EXPECT_EQ(std::get<0>(*joined.Await()), 1);
    EXPECT_EQ(*std::get<1>(*joined.Await()), 2);
  }
}

TEST(FutureTest, JoinStaticallyError) {
  auto [promise0, future0] = MakePromise<int32_t>();
  auto [promise1, future1] = MakePromise<int32_t>();

  Future<std::tuple<int32_t, int32_t>> joined = JoinFutures(future0, future1);
  promise0.Set(absl::InternalError("error0"));
  promise1.Set(absl::InternalError("error1"));
  EXPECT_EQ(joined.Await().status(), absl::InternalError("error0"));
}

TEST(FutureTest, JoinStaticallyInvalid) {
  auto [promise, future] = MakePromise<int32_t>();

  Future<std::tuple<int32_t, int32_t>> joined =
      JoinFutures(future, tsl::Future<int32_t>());
  EXPECT_FALSE(joined.IsValid());

  promise.Set(absl::InternalError("error0"));
}

TEST(FutureTest, JoinStaticallyToCustomType) {
  struct TwoInts {
    TwoInts(int32_t a, int32_t b) : a(a), b(b) {}
    int32_t a;
    int32_t b;
  };

  auto [promise0, future0] = MakePromise<int32_t>();
  auto [promise1, future1] = MakePromise<int32_t>();

  Future<TwoInts> joined = JoinFutures<TwoInts>(future0, future1);

  promise0.Set(1);
  promise1.Set(2);

  EXPECT_EQ(joined.Await()->a, 1);
  EXPECT_EQ(joined.Await()->b, 2);
}

TEST(FutureTest, JoinStaticallyMoveOnlyToCustomType) {
  struct TwoInts {
    TwoInts(int32_t a, std::unique_ptr<int32_t> b) : a(a), b(std::move(b)) {}
    int32_t a;
    std::unique_ptr<int32_t> b;
  };

  auto [promise0, future0] = MakePromise<int32_t>();
  auto [promise1, future1] = MakePromise<std::unique_ptr<int32_t>>();

  Future<TwoInts> joined = JoinFutures<TwoInts>(future0, std::move(future1));

  promise0.Set(1);
  promise1.Set(std::make_unique<int32_t>(2));

  EXPECT_EQ(joined.Await()->a, 1);
  EXPECT_EQ(*joined.Await()->b, 2);
}

TEST(FutureTest, FlattenCopyable) {
  thread::ThreadPool thread_pool(Env::Default(), "test", 4);

  auto [promise, future] = MakePromise<int32_t>();

  Future<Future<int32_t>> mapped =
      future.Map<Future<int32_t>>([&](int32_t value) {
        return MakeFutureOn(*thread_pool.AsExecutor(),
                            [value] { return value + 1; });
      });

  Future<int32_t> flatten = mapped.Flatten();
  EXPECT_FALSE(mapped.IsReady());
  EXPECT_FALSE(flatten.IsReady());

  promise.Set(42);
  EXPECT_TRUE(mapped.IsReady());

  ASSERT_OK_AND_ASSIGN(int32_t result, flatten.Await());
  EXPECT_EQ(result, 43);
}

TEST(FutureTest, FlattenCopyableRvalue) {
  thread::ThreadPool thread_pool(Env::Default(), "test", 4);

  auto [promise, future] = MakePromise<int32_t>();

  Future<Future<int32_t>> mapped =
      future.Map<Future<int32_t>>([&](int32_t value) {
        return MakeFutureOn(*thread_pool.AsExecutor(),
                            [value] { return value + 1; });
      });

  Future<int32_t> flatten = std::move(mapped).Flatten();
  EXPECT_FALSE(flatten.IsReady());

  promise.Set(42);

  ASSERT_OK_AND_ASSIGN(int32_t result, flatten.Await());
  EXPECT_EQ(result, 43);
}

TEST(FutureTest, FlattenMoveOnly) {
  thread::ThreadPool thread_pool(Env::Default(), "test", 4);

  auto [promise, future] = MakePromise<int32_t>();

  Future<Future<std::unique_ptr<int32_t>>> mapped =
      future.Map<Future<std::unique_ptr<int32_t>>>([&](int32_t value) {
        return MakeFutureOn(*thread_pool.AsExecutor(), [value] {
          return std::make_unique<int32_t>(value + 1);
        });
      });

  Future<std::unique_ptr<int32_t>> flatten = std::move(mapped).Flatten();
  EXPECT_FALSE(flatten.IsReady());

  promise.Set(42);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<int32_t> result,
                       std::move(flatten).Await());
  EXPECT_EQ(*result, 43);
}

TEST(FutureTest, MapAutoFlattenCopyable) {
  thread::ThreadPool thread_pool(Env::Default(), "test", 4);

  auto [promise, future] = MakePromise<int32_t>();

  Future<int32_t> mapped = future.Map([&](int32_t value) {
    return MakeFutureOn(*thread_pool.AsExecutor(),
                        [value] { return value + 1; });
  });

  EXPECT_FALSE(mapped.IsReady());

  promise.Set(42);

  ASSERT_OK_AND_ASSIGN(int32_t result, mapped.Await());
  EXPECT_EQ(result, 43);
}

TEST(FutureTest, MapAutoFlattenCopyableRvalue) {
  thread::ThreadPool thread_pool(Env::Default(), "test", 4);

  auto [promise, future] = MakePromise<int32_t>();

  Future<int32_t> mapped = std::move(future).Map([&](int32_t value) {
    return MakeFutureOn(*thread_pool.AsExecutor(),
                        [value] { return value + 1; });
  });

  EXPECT_FALSE(mapped.IsReady());

  promise.Set(42);

  ASSERT_OK_AND_ASSIGN(int32_t result, mapped.Await());
  EXPECT_EQ(result, 43);
}

TEST(FutureTest, MapAutoFlattenMoveOnly) {
  thread::ThreadPool thread_pool(Env::Default(), "test", 4);

  auto [promise, future] = MakePromise<int32_t>();

  Future<std::unique_ptr<int32_t>> mapped =
      std::move(future).Map([&](int32_t value) {
        return MakeFutureOn(*thread_pool.AsExecutor(), [value] {
          return std::make_unique<int32_t>(value + 1);
        });
      });

  EXPECT_FALSE(mapped.IsReady());

  promise.Set(42);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<int32_t> result,
                       std::move(mapped).Await());
  EXPECT_EQ(*result, 43);
}

TEST(FutureTest, MapAutoFlattenStateless) {
  thread::ThreadPool thread_pool(Env::Default(), "test", 4);

  auto [promise, future] = MakePromise<>();

  Future<int32_t> mapped = future.Map([&]() {
    return MakeFutureOn(*thread_pool.AsExecutor(), [] { return 42; });
  });

  EXPECT_FALSE(mapped.IsReady());

  promise.Set();

  ASSERT_OK_AND_ASSIGN(int32_t result, mapped.Await());
  EXPECT_EQ(result, 42);
}

TEST(FutureTest, MapAutoFlattenStatelessToStateless) {
  thread::ThreadPool thread_pool(Env::Default(), "test", 4);

  auto [promise, future] = MakePromise<>();

  Future<> mapped = future.Map([&]() -> Future<> {
    return MakeFutureOn<void>(*thread_pool.AsExecutor(),
                              [] { return absl::OkStatus(); });
  });

  EXPECT_FALSE(mapped.IsReady());

  promise.Set();

  EXPECT_THAT(mapped.Await(), IsOk());
}

TEST(FutureTest, MapAutoFlattenToStateless) {
  thread::ThreadPool thread_pool(Env::Default(), "test", 4);

  auto [promise, future] = MakePromise<int32_t>();

  Future<> mapped = future.Map([&](int32_t value) -> Future<> {
    return MakeFutureOn<void>(*thread_pool.AsExecutor(),
                              [] { return absl::OkStatus(); });
  });

  EXPECT_FALSE(mapped.IsReady());

  promise.Set(42);

  EXPECT_THAT(mapped.Await(), IsOk());
}

TEST(FutureTest, MapAutoFlattenToStatelessError) {
  auto [promise, future] = MakePromise<int32_t>();

  Future<> mapped = future.Map([&](int32_t value) -> Future<> {
    return Future<>(absl::InternalError("inner"));
  });

  promise.Set(42);

  EXPECT_TRUE(mapped.IsReady());
  EXPECT_THAT(mapped.Await(), StatusIs(absl::StatusCode::kInternal));
}

TEST(FutureTest, MapAutoFlattenAlreadyReady) {
  Future<int32_t> future(42);

  Future<int32_t> mapped =
      future.Map([](int32_t value) { return Future<int32_t>(value + 1); });

  EXPECT_TRUE(mapped.IsReady());
  ASSERT_OK_AND_ASSIGN(int32_t result, mapped.Await());
  EXPECT_EQ(result, 43);
}

TEST(FutureTest, MapAutoFlattenError) {
  auto [promise, future] = MakePromise<int32_t>();

  bool called = false;
  Future<int32_t> mapped = future.Map([&](int32_t value) {
    called = true;
    return Future<int32_t>(value + 1);
  });

  promise.Set(absl::InternalError("test"));

  EXPECT_TRUE(mapped.IsReady());
  EXPECT_FALSE(called);
  EXPECT_EQ(mapped.Await().status().code(), absl::StatusCode::kInternal);
}

TEST(FutureTest, MapExplicitFlattenCopyable) {
  thread::ThreadPool thread_pool(Env::Default(), "test", 4);

  auto [promise, future] = MakePromise<int32_t>();

  Future<int32_t> mapped = future.Map<int32_t>([&](int32_t value) {
    return MakeFutureOn(*thread_pool.AsExecutor(),
                        [value] { return value + 1; });
  });

  EXPECT_FALSE(mapped.IsReady());

  promise.Set(42);

  ASSERT_OK_AND_ASSIGN(int32_t result, mapped.Await());
  EXPECT_EQ(result, 43);
}

TEST(FutureTest, MapExplicitFlattenMoveOnly) {
  thread::ThreadPool thread_pool(Env::Default(), "test", 4);

  auto [promise, future] = MakePromise<int32_t>();

  Future<std::unique_ptr<int32_t>> mapped =
      std::move(future).Map<std::unique_ptr<int32_t>>([&](int32_t value) {
        return MakeFutureOn(*thread_pool.AsExecutor(), [value] {
          return std::make_unique<int32_t>(value + 1);
        });
      });

  EXPECT_FALSE(mapped.IsReady());

  promise.Set(42);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<int32_t> result,
                       std::move(mapped).Await());
  EXPECT_EQ(*result, 43);
}

TEST(FutureTest, MapExplicitFlattenStateless) {
  thread::ThreadPool thread_pool(Env::Default(), "test", 4);

  auto [promise, future] = MakePromise<>();

  Future<int32_t> mapped = future.Map<int32_t>([&]() {
    return MakeFutureOn(*thread_pool.AsExecutor(), [] { return 42; });
  });

  EXPECT_FALSE(mapped.IsReady());

  promise.Set();

  ASSERT_OK_AND_ASSIGN(int32_t result, mapped.Await());
  EXPECT_EQ(result, 42);
}

TEST(FutureTest, WithProfiling) {
  auto [promise, future] =
      MakePromise<int32_t>([&] { return FutureHelpers::ProfilingKeys{}; },
                           [&](FutureHelpers::ProfilingKeys) {});

  auto update_profiling = FutureHelpers::WithProfiling(
      std::move(future), [&] { return FutureHelpers::ProfilingKeys{}; },
      [&](FutureHelpers::ProfilingKeys) {});

  EXPECT_FALSE(update_profiling.IsReady());

  promise.Set(42);

  EXPECT_TRUE(update_profiling.IsReady());
  EXPECT_EQ(*update_profiling.Await(), 42);
}

TEST(FutureTest, MakeSharedPromise) {
  {  // Stateless future.
    auto [promise, future] = MakePromise();

    auto shared_promise = std::move(promise).ToShared();
    shared_promise->Set();

    // NOLINTNEXTLINE(bugprone-use-after-move)
    EXPECT_FALSE(static_cast<bool>(promise));

    EXPECT_TRUE(future.IsReady());
    EXPECT_EQ(future.Await(), absl::OkStatus());
  }

  {  // Stateful future.
    auto [promise, future] = MakePromise<int32_t>();

    auto shared_promise = std::move(promise).ToShared();
    shared_promise->Set(42);

    // NOLINTNEXTLINE(bugprone-use-after-move)
    EXPECT_FALSE(static_cast<bool>(promise));

    EXPECT_TRUE(future.IsReady());
    EXPECT_EQ(*future.Await(), 42);
  }
}

TEST(FutureTest, MakeOnStateless) {
  InlineExecutor e;

  {
    auto future = MakeFutureOn<void>(e, [] { return absl::OkStatus(); });
    EXPECT_TRUE(future.IsReady());
    EXPECT_EQ(future.Await(), absl::OkStatus());
  }

  {
    auto future =
        MakeFutureOn<void>(e, [] { return absl::InternalError("test"); });
    EXPECT_TRUE(future.IsReady());
    EXPECT_EQ(future.Await(), absl::InternalError("test"));
  }
}

TEST(FutureTest, MakeOnStateful) {
  InlineExecutor executor;

  struct Foo {
    Foo(int32_t value) : value(value) {}  // NOLINT
    int32_t value;
  };

  {
    auto future = MakeFutureOn<int32_t>(executor, [] { return 42; });
    EXPECT_TRUE(future.IsReady());
    EXPECT_EQ(*future.Await(), 42);
  }

  {
    auto future = MakeFutureOn<Foo>(executor, [] { return 42; });
    EXPECT_TRUE(future.IsReady());
    EXPECT_EQ(future.Await()->value, 42);
  }

  {
    auto future = MakeFutureOn<std::unique_ptr<int32_t>>(
        executor, [] { return std::make_unique<int32_t>(42); });
    EXPECT_TRUE(future.IsReady());
    EXPECT_EQ(**future.Await(), 42);
  }

  {
    auto future = MakeFutureOn<int32_t>(
        executor, [] { return absl::InternalError("test"); });
    EXPECT_TRUE(future.IsReady());
    EXPECT_EQ(future.Await().status(), absl::InternalError("test"));
  }
}

TEST(FutureTest, MakeOnTypeInference) {
  InlineExecutor e;

  {
    Future<> future = MakeFutureOn(e, [] { return absl::OkStatus(); });
    EXPECT_EQ(future.Await(), absl::OkStatus());
  }

  {
    Future<> future =
        MakeFutureOn(e, [] { return absl::InternalError("test"); });
    EXPECT_EQ(future.Await(), absl::InternalError("test"));
  }

  {
    Future<int32_t> future = MakeFutureOn(e, [] { return 42; });
    EXPECT_EQ(*future.Await(), 42);
  }

  {
    Future<int32_t> future =
        MakeFutureOn(e, []() -> absl::StatusOr<int32_t> { return 42; });
    EXPECT_EQ(*future.Await(), 42);
  }

  {
    Future<std::unique_ptr<int32_t>> future =
        MakeFutureOn(e, [] { return std::make_unique<int32_t>(42); });
    EXPECT_EQ(**std::move(future).Await(), 42);
  }
}

TEST(FutureTest, OnReadyOnExecutor) {
  Future<> future0(absl::OkStatus());
  future0.OnReady(InlineExecutor::Instance(), [](absl::Status status) {
    ASSERT_EQ(status, absl::OkStatus());
  });

  Future<int32_t> future1(42);
  future1.OnReady(InlineExecutor::Instance(),
                  [](absl::StatusOr<int32_t> x) { ASSERT_EQ(*x, 42); });

  Future<std::unique_ptr<int32_t>> future2(std::make_unique<int32_t>(42));
  std::move(future2).OnReady(
      InlineExecutor::Instance(),
      [](absl::StatusOr<std::unique_ptr<int32_t>> x) { ASSERT_EQ(**x, 42); });
}

TEST(FutureTest, MapOnExecutor) {
  Future<> future0(absl::OkStatus());
  Future<int32_t> mapped0 =
      future0.Map(InlineExecutor::Instance(), [] { return 42; });
  EXPECT_EQ(*mapped0.Await(), 42);

  Future<int32_t> future1(42);
  Future<int32_t> mapped1 =
      future1.Map(InlineExecutor::Instance(), [](int32_t x) { return x + 1; });
  EXPECT_EQ(*mapped1.Await(), 43);

  Future<std::unique_ptr<int32_t>> future2(std::make_unique<int32_t>(42));
  Future<int32_t> mapped2 =
      std::move(future2).Map(InlineExecutor::Instance(),
                             [](std::unique_ptr<int32_t> x) { return *x + 1; });
  EXPECT_EQ(*mapped2.Await(), 43);
}

TEST(FutureTest, MapStatelessOnThreadPoolExecutor) {
  thread::ThreadPool thread_pool(Env::Default(), "test", 4);

  std::vector<Future<>> mapped;
  std::atomic<int32_t> counter = 0;

  {  // Create mapped future in a nested scope to make sure that `promise` and
    // `future` are destroyed before the end of the test.
    auto [promise, future] = MakePromise();
    for (size_t i = 0; i < 100; ++i) {
      mapped.push_back(
          future.Map(*thread_pool.AsExecutor(), [&] { ++counter; }));
    }
    promise.Set();
  }

  EXPECT_EQ(JoinFutures(mapped).Await(), absl::OkStatus());
  EXPECT_EQ(counter, 100);
}

TEST(FutureTest, MapStatefulOnThreadPoolExecutor) {
  thread::ThreadPool thread_pool(Env::Default(), "test", 4);

  std::vector<Future<>> mapped;
  std::atomic<int32_t> counter = 0;

  {  // Create mapped future in a nested scope to make sure that `promise` and
    // `future` are destroyed before the end of the test.
    auto [promise, future] = MakePromise<int32_t>();
    for (size_t i = 0; i < 100; ++i) {
      mapped.push_back(future.Map(*thread_pool.AsExecutor(),
                                  [&](int32_t value) { counter += value; }));
    }
    promise.Set(1);
  }

  EXPECT_EQ(JoinFutures(mapped).Await(), absl::OkStatus());
  EXPECT_EQ(counter, 100);
}

TEST(FutureTest, MapMoveOnlyOnThreadPoolExecutor) {
  thread::ThreadPool thread_pool(Env::Default(), "test", 4);

  std::vector<Future<>> mapped;
  std::atomic<int32_t> counter = 0;

  {  // Create mapped future in a nested scope to make sure that `promise` and
    // `future` are destroyed before the end of the test.
    auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();
    for (size_t i = 0; i < 100; ++i) {
      mapped.push_back(future.Map(
          *thread_pool.AsExecutor(),
          [&](const std::unique_ptr<int32_t>& value) { counter += *value; }));
    }
    promise.Set(std::make_unique<int32_t>(1));
  }

  EXPECT_EQ(JoinFutures(mapped).Await(), absl::OkStatus());
  EXPECT_EQ(counter, 100);
}

TEST(FutureTest, MapMoveOnlyRvalueOnThreadPoolExecutor) {
  thread::ThreadPool thread_pool(Env::Default(), "test", 4);

  std::vector<Future<>> mapped;
  std::atomic<int32_t> counter = 0;

  {  // Create mapped future in a nested scope to make sure that `promise` and
    // `future` are destroyed before the end of the test.
    for (size_t i = 0; i < 100; ++i) {
      auto [promise, future] = MakePromise<std::unique_ptr<int32_t>>();
      mapped.push_back(std::move(future).Map(
          *thread_pool.AsExecutor(),
          [&](std::unique_ptr<int32_t> value) { counter += *value; }));
      promise.Set(std::make_unique<int32_t>(1));
    }
  }

  EXPECT_EQ(JoinFutures(mapped).Await(), absl::OkStatus());
  EXPECT_EQ(counter, 100);
}

TEST(FutureTest, DetachStatefulOnThreadPoolExecutor) {
  thread::ThreadPool thread_pool(Env::Default(), "test", 4);
  Executor* executor = thread_pool.AsExecutor();

  std::vector<Future<>> mapped;
  std::atomic<int32_t> counter = 0;

  {  // Create mapped future in a nested scope to make sure that `promise` and
    // `future` are destroyed before the end of the test.
    auto [promise, future] = MakePromise<int32_t>();
    for (size_t i = 0; i < 100; ++i) {
      mapped.push_back(future.Detach(*executor).Map(
          [&](int32_t value) { counter += value; }));
    }
    promise.Set(1);
  }

  EXPECT_EQ(JoinFutures(mapped).Await(), absl::OkStatus());
  EXPECT_EQ(counter, 100);
}

TEST(PromiseOnceTest, SetMultipleTimes) {
  auto [promise, future] = MakePromiseOnce();

  EXPECT_TRUE(promise.Set(absl::OkStatus()));
  EXPECT_FALSE(promise.Set());
  EXPECT_FALSE(promise.Set(absl::InternalError("error")));

  EXPECT_OK(future.Await());
  EXPECT_OK(promise.future().Await());
}

TEST(PromiseOnceTest, MoveOnly) {
  auto [promise, future] = MakePromiseOnce<std::unique_ptr<int32_t>>();

  EXPECT_TRUE(promise.Set(std::make_unique<int32_t>(42)));
  EXPECT_FALSE(promise.Set(std::make_unique<int32_t>(43)));

  EXPECT_THAT(future.Await(), IsOkAndHolds(Pointee(42)));
}

TEST(PromiseOnceTest, Copyable) {
  auto [promise, future] = MakePromiseOnce<int32_t>();

  EXPECT_TRUE(promise.Set(42));
  EXPECT_FALSE(promise.Set(43));

  EXPECT_THAT(future.Await(), IsOkAndHolds(42));
  EXPECT_THAT(promise.future().Await(), IsOkAndHolds(42));
}

//===----------------------------------------------------------------------===//
// Performance benchmarks.
//===----------------------------------------------------------------------===//

static void BM_CreateOkFuture(benchmark::State& state) {
  for (auto _ : state) {
    Future<> future(absl::OkStatus());
    benchmark::DoNotOptimize(future);
  }
}

static void BM_CopyFuture(benchmark::State& state) {
  Future<> future(absl::OkStatus());

  for (auto _ : state) {
    Future<> copy = future;
    benchmark::DoNotOptimize(copy);
  }
}

static void BM_MapStatelessFuture(benchmark::State& state) {
  Future<> future(absl::OkStatus());

  for (auto _ : state) {
    Future<int32_t> mapped = future.Map([] { return 42; });
    benchmark::DoNotOptimize(mapped);
  }
}

static void BM_TryMapStatelessFuture(benchmark::State& state) {
  Future<> future(absl::OkStatus());

  for (auto _ : state) {
    Future<int32_t> mapped =
        future.Map([]() -> absl::StatusOr<int32_t> { return 42; });
    benchmark::DoNotOptimize(mapped);
  }
}

static void BM_MapToFromStatelessFuture(benchmark::State& state) {
  Future<> future(absl::OkStatus());

  for (auto _ : state) {
    Future<int32_t> mapped = future.MapTo(42);
    benchmark::DoNotOptimize(mapped);
  }
}

static void BM_MapStatefulFuture(benchmark::State& state) {
  Future<int32_t> future(42);

  for (auto _ : state) {
    Future<int32_t> mapped = future.Map([](int32_t x) { return x + 1; });
    benchmark::DoNotOptimize(mapped);
  }
}

static void BM_TryMapStatefulFuture(benchmark::State& state) {
  Future<int32_t> future(42);

  for (auto _ : state) {
    Future<int32_t> mapped =
        future.Map([](int32_t x) -> absl::StatusOr<int32_t> { return x + 1; });
    benchmark::DoNotOptimize(mapped);
  }
}

static void BM_CreateAndMapStatelessFuture(benchmark::State& state) {
  Future<> future(absl::OkStatus());

  for (auto _ : state) {
    auto [promise, future] = MakePromise();
    Future<int32_t> mapped = future.Map([] { return 42; });
    promise.Set(absl::OkStatus());
    benchmark::DoNotOptimize(mapped);
  }
}

BENCHMARK(BM_CreateOkFuture);
BENCHMARK(BM_CopyFuture);
BENCHMARK(BM_MapStatelessFuture);
BENCHMARK(BM_TryMapStatelessFuture);
BENCHMARK(BM_MapToFromStatelessFuture);
BENCHMARK(BM_MapStatefulFuture);
BENCHMARK(BM_TryMapStatefulFuture);
BENCHMARK(BM_CreateAndMapStatelessFuture);

}  // namespace tsl
