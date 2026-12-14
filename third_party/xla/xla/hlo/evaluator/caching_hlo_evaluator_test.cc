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

#include "xla/hlo/evaluator/caching_hlo_evaluator.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/evaluator/hlo_evaluator_interface.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/dynamic_dimension_inference.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
#include "xla/types.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/path.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::Eq;
using ::testing::Return;

class MockHloEvaluator : public HloEvaluatorInterface {
 public:
  MOCK_METHOD(absl::StatusOr<Literal>, Evaluate,
              (const HloComputation&, absl::Span<const Literal* const>),
              (override));

  MOCK_METHOD(void, ResetVisitStates, (), (override));

  MOCK_METHOD(void, set_dynamic_dimension_inference,
              (DynamicDimensionInference*), (override));

  MOCK_METHOD(void, set_use_fast_path, (bool), (override));

  MOCK_METHOD(void, set_custom_call_handler, (CustomCallHandler), (override));

  std::optional<std::string> EvaluationCacheKey() const override {
    return cache_key_;
  }

  void set_cache_key(std::optional<std::string> key) {
    cache_key_ = std::move(key);
  }

 private:
  std::optional<std::string> cache_key_ = "mock";
};

class CachingHloEvaluatorTest : public ::testing::Test {
 public:
  void SetUp() override {
    TF_ASSERT_OK(tsl::Env::Default()->CreateDir(cache_dir_));
  }
  void TearDown() override {
    int64_t num_files_deleted = 0;
    int64_t num_dirs_deleted = 0;
    TF_ASSERT_OK(tsl::Env::Default()->DeleteRecursively(
        cache_dir_, &num_files_deleted, &num_dirs_deleted));
  }

  std::unique_ptr<CachingHloEvaluator> CreateEvaluator(
      CachingHloEvaluator::Mode mode, MockHloEvaluator*& wrapped) {
    auto mock = std::make_unique<::testing::StrictMock<MockHloEvaluator>>();
    wrapped = mock.get();
    return std::make_unique<CachingHloEvaluator>(std::move(mock), cache_dir_,
                                                 mode);
  }

  // Builds a fake HloComputation that produces a single zero F32 constant val.
  static std::unique_ptr<HloComputation> CreateFakeComputation() {
    HloComputation::Builder builder("test");
    HloInstruction* root = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0(0.0f)));
    return builder.Build(root);
  }

  absl::StatusOr<int64_t> ChildCount() const {
    std::vector<std::string> children;
    ABSL_RETURN_IF_ERROR(tsl::Env::Default()->GetChildren(cache_dir_, &children));
    return children.size();
  }

  absl::string_view cache_dir() const { return cache_dir_; }

 private:
  const std::string cache_dir_ =
      tsl::io::JoinPath(::testing::TempDir(), "cache_dir");
};

TEST_F(CachingHloEvaluatorTest, WriteToCacheRepeatedly) {
  MockHloEvaluator* wrapped = nullptr;
  std::unique_ptr<CachingHloEvaluator> evaluator =
      CreateEvaluator(CachingHloEvaluator::kWrite, wrapped);
  EXPECT_CALL(*wrapped, Evaluate(_, _))
      .WillRepeatedly([]() -> absl::StatusOr<Literal> {
        return LiteralUtil::CreateR1<float>({1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
      });

  const std::unique_ptr<HloComputation> computation = CreateFakeComputation();
  const Literal arg0 =
      LiteralUtil::CreateR0<bfloat16>(static_cast<bfloat16>(100.0f));
  const Literal arg1 =
      LiteralUtil::CreateR2<float>({{1.0f, 2.0f}, {3.0f, 4.0f}});

  // For each unique invocation, we expect a new file to be written.
  ASSERT_THAT(ChildCount(), IsOkAndHolds(0));
  TF_ASSERT_OK(evaluator->Evaluate(*computation, {}));
  ASSERT_THAT(ChildCount(), IsOkAndHolds(1));
  TF_ASSERT_OK(evaluator->Evaluate(*computation, {&arg0}));
  ASSERT_THAT(ChildCount(), IsOkAndHolds(2));
  TF_ASSERT_OK(evaluator->Evaluate(*computation, {&arg1}));
  ASSERT_THAT(ChildCount(), IsOkAndHolds(3));
  TF_ASSERT_OK(evaluator->Evaluate(*computation, {&arg0, &arg1}));
  ASSERT_THAT(ChildCount(), IsOkAndHolds(4));

  // Repeated invocations do not affect the cache.
  TF_ASSERT_OK(evaluator->Evaluate(*computation, {&arg1}));
  ASSERT_THAT(ChildCount(), IsOkAndHolds(4));
}

TEST_F(CachingHloEvaluatorTest, ReadFromCache) {
  const std::unique_ptr<HloComputation> computation = CreateFakeComputation();
  const Literal arg =
      LiteralUtil::CreateR1<float>({1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
  const Literal result = LiteralUtil::CreateR0(1337.0f);
  MockHloEvaluator* wrapped = nullptr;

  // Write to the cache first so we can read from it.
  std::unique_ptr<CachingHloEvaluator> write_evaluator =
      CreateEvaluator(CachingHloEvaluator::kWrite, wrapped);
  EXPECT_CALL(*wrapped, Evaluate(_, _))
      .WillOnce(Return(LiteralUtil::CreateR0(1337.0f)));
  ASSERT_THAT(write_evaluator->Evaluate(*computation, {&arg}),
              IsOkAndHolds(Eq(std::ref(result))));

  // Read from the cache.
  std::unique_ptr<CachingHloEvaluator> read_evaluator =
      CreateEvaluator(CachingHloEvaluator::kRead, wrapped);
  // The wrapped evaluator should never be called.
  EXPECT_CALL(*wrapped, Evaluate(_, _)).Times(0);
  ASSERT_THAT(read_evaluator->Evaluate(*computation, {&arg}),
              IsOkAndHolds(Eq(std::ref(result))));

  // Cache miss.
  ASSERT_THAT(read_evaluator->Evaluate(*computation, {}),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST_F(CachingHloEvaluatorTest, ReadAndEvaluateIfCacheMiss) {
  MockHloEvaluator* wrapped = nullptr;
  std::unique_ptr<CachingHloEvaluator> evaluator = CreateEvaluator(
      CachingHloEvaluator::kReadAndEvaluateIfCacheMiss, wrapped);
  const Literal result = LiteralUtil::CreateR0(1337.0f);

  // Cache miss, but still returns the correct result because of the fallback.
  const std::unique_ptr<HloComputation> computation = CreateFakeComputation();
  EXPECT_CALL(*wrapped, Evaluate(_, _))
      .WillOnce(Return(LiteralUtil::CreateR0(1337.0f)));
  ASSERT_THAT(evaluator->Evaluate(*computation, {}),
              IsOkAndHolds(Eq(std::ref(result))));
}

class AlternateMockHloEvaluator : public MockHloEvaluator {};

// Subclass of HloEvaluatorInterface that leaves EvaluationCacheKey() at its
// default (std::nullopt) to verify unopted implementations bypass the cache.
class DefaultInterfaceEvaluator : public HloEvaluatorInterface {
 public:
  explicit DefaultInterfaceEvaluator(int* eval_calls)
      : eval_calls_(eval_calls) {}

  absl::StatusOr<Literal> Evaluate(const HloComputation&,
                                   absl::Span<const Literal* const>) override {
    ++(*eval_calls_);
    return LiteralUtil::CreateR0<float>(1.0f);
  }
  void ResetVisitStates() override {}
  void set_dynamic_dimension_inference(DynamicDimensionInference*) override {}
  void set_use_fast_path(bool) override {}
  void set_custom_call_handler(CustomCallHandler) override {}

 private:
  int* eval_calls_;
};

// Subclass of HloEvaluator that does not override EvaluationCacheKey() to
// verify subclasses are not silently opted into caching.
class UnoptedHloEvaluatorSubclass : public HloEvaluator {
 public:
  explicit UnoptedHloEvaluatorSubclass(int* eval_calls)
      : eval_calls_(eval_calls) {}

  absl::StatusOr<Literal> Evaluate(
      const HloComputation& computation,
      absl::Span<const Literal* const> args) override {
    ++(*eval_calls_);
    return HloEvaluator::Evaluate(computation, args);
  }

 private:
  int* eval_calls_;
};

class CountingHloEvaluator : public HloEvaluator {
 public:
  explicit CountingHloEvaluator(int* eval_calls,
                                int64_t max_loop_iterations = -1)
      : HloEvaluator(max_loop_iterations), eval_calls_(eval_calls) {}

  absl::StatusOr<Literal> Evaluate(
      const HloComputation& computation,
      absl::Span<const Literal* const> args) override {
    ++(*eval_calls_);
    return HloEvaluator::Evaluate(computation, args);
  }

  std::optional<std::string> EvaluationCacheKey() const override {
    return BaseEvaluationCacheKey();
  }

 private:
  int* eval_calls_;
};

TEST(InMemoryCachingHloEvaluatorTest, CacheHitAndKeyDistinctions) {
  InMemoryHloEvaluatorCache cache;

  // Build two computations that differ only in operand order: sub(p0, p1) vs
  // sub(p1, p0), verifying canonical printing preserves operand order.
  HloModule module("cache_key_test", HloModuleConfig());
  auto make_sub = [&](bool swap_operands, absl::string_view name) {
    HloComputation::Builder b(name);
    HloInstruction* p0 = b.AddInstruction(
        HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {}), "a"));
    HloInstruction* p1 = b.AddInstruction(
        HloInstruction::CreateParameter(1, ShapeUtil::MakeShape(F32, {}), "b"));
    HloInstruction* root = b.AddInstruction(HloInstruction::CreateBinary(
        ShapeUtil::MakeShape(F32, {}), HloOpcode::kSubtract,
        swap_operands ? p1 : p0, swap_operands ? p0 : p1));
    return b.Build(root);
  };
  HloComputation* sub_ab =
      module.AddEntryComputation(make_sub(/*swap_operands=*/false, "sub_1"));
  HloComputation* sub_ab_renamed =
      module.AddEmbeddedComputation(make_sub(/*swap_operands=*/false, "sub_2"));
  HloComputation* sub_ba =
      module.AddEmbeddedComputation(make_sub(/*swap_operands=*/true, "sub_3"));

  auto mock = std::make_unique<::testing::StrictMock<MockHloEvaluator>>();
  MockHloEvaluator* raw_mock = mock.get();
  InMemoryCachingHloEvaluator evaluator(std::move(mock), &cache);

  const Literal a = LiteralUtil::CreateR0<float>(10.0f);
  const Literal b = LiteralUtil::CreateR0<float>(3.0f);
  const Literal expected_ab = LiteralUtil::CreateR0<float>(7.0f);
  const Literal expected_ba = LiteralUtil::CreateR0<float>(-7.0f);

  EXPECT_CALL(*raw_mock, Evaluate(_, _))
      .WillOnce(Return(LiteralUtil::CreateR0<float>(7.0f)))
      .WillOnce(Return(LiteralUtil::CreateR0<float>(-7.0f)))
      .WillOnce(Return(LiteralUtil::CreateR0<float>(17.0f)));

  // First call misses; renamed equivalent computation hits cache.
  ASSERT_THAT(evaluator.Evaluate(*sub_ab, {&a, &b}),
              IsOkAndHolds(Eq(std::ref(expected_ab))));
  ASSERT_THAT(evaluator.Evaluate(*sub_ab_renamed, {&a, &b}),
              IsOkAndHolds(Eq(std::ref(expected_ab))));
  // Swapped operands must miss.
  ASSERT_THAT(evaluator.Evaluate(*sub_ba, {&a, &b}),
              IsOkAndHolds(Eq(std::ref(expected_ba))));
  // Different evaluator cache key on the same concrete type must miss.
  raw_mock->set_cache_key("mock_v2");
  const Literal expected_v2 = LiteralUtil::CreateR0<float>(17.0f);
  ASSERT_THAT(evaluator.Evaluate(*sub_ab, {&a, &b}),
              IsOkAndHolds(Eq(std::ref(expected_v2))));

  // Different evaluator concrete subclass must miss even with identical key.
  auto alt_mock =
      std::make_unique<::testing::StrictMock<AlternateMockHloEvaluator>>();
  AlternateMockHloEvaluator* raw_alt = alt_mock.get();
  InMemoryCachingHloEvaluator alt_evaluator(std::move(alt_mock), &cache);
  EXPECT_CALL(*raw_alt, Evaluate(_, _))
      .WillOnce(Return(LiteralUtil::CreateR0<float>(99.0f)));
  const Literal expected_alt = LiteralUtil::CreateR0<float>(99.0f);
  ASSERT_THAT(alt_evaluator.Evaluate(*sub_ab, {&a, &b}),
              IsOkAndHolds(Eq(std::ref(expected_alt))));

  // Base HloEvaluator itself opts into caching.
  InMemoryHloEvaluatorCache base_cache;
  InMemoryCachingHloEvaluator base_eval(std::make_unique<HloEvaluator>(),
                                        &base_cache);
  ASSERT_THAT(base_eval.Evaluate(*sub_ab, {&a, &b}),
              IsOkAndHolds(Eq(std::ref(expected_ab))));
  EXPECT_EQ(base_cache.size(), 1);

  // Real HloEvaluator configuration (use_fast_path, max_loop_iterations) must
  // distinguish cache keys, and identical settings must hit.
  int eval_calls = 0;
  InMemoryCachingHloEvaluator real_eval(
      std::make_unique<CountingHloEvaluator>(&eval_calls,
                                             /*max_loop_iterations=*/5),
      &cache);
  ASSERT_THAT(real_eval.Evaluate(*sub_ab, {&a, &b}),
              IsOkAndHolds(Eq(std::ref(expected_ab))));
  EXPECT_EQ(eval_calls, 1);
  ASSERT_THAT(real_eval.Evaluate(*sub_ab, {&a, &b}),
              IsOkAndHolds(Eq(std::ref(expected_ab))));
  EXPECT_EQ(eval_calls, 1);

  real_eval.ResetVisitStates();
  real_eval.set_use_fast_path(true);
  ASSERT_THAT(real_eval.Evaluate(*sub_ab, {&a, &b}),
              IsOkAndHolds(Eq(std::ref(expected_ab))));
  EXPECT_EQ(eval_calls, 2);

  InMemoryCachingHloEvaluator other_loop_limit_eval(
      std::make_unique<CountingHloEvaluator>(&eval_calls,
                                             /*max_loop_iterations=*/10),
      &cache);
  ASSERT_THAT(other_loop_limit_eval.Evaluate(*sub_ab, {&a, &b}),
              IsOkAndHolds(Eq(std::ref(expected_ab))));
  EXPECT_EQ(eval_calls, 3);
}

TEST(InMemoryCachingHloEvaluatorTest, LargeConstantsAndBackendConfigDiffer) {
  InMemoryHloEvaluatorCache cache;
  auto mock = std::make_unique<::testing::StrictMock<MockHloEvaluator>>();
  MockHloEvaluator* raw_mock = mock.get();
  InMemoryCachingHloEvaluator evaluator(std::move(mock), &cache);

  // Large constants (>10 elements) differing only in element 15 must miss.
  HloModule large_mod("large_const_mod", HloModuleConfig());
  auto make_large_const = [&](float last_val, absl::string_view backend_cfg) {
    std::vector<float> values(16, 1.0f);
    values[15] = last_val;
    HloComputation::Builder b("large_const");
    HloInstruction* c = b.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR1<float>(values)));
    c->set_raw_backend_config_string(std::string(backend_cfg));
    return large_mod.AddEmbeddedComputation(b.Build(c));
  };
  HloComputation* comp_a = make_large_const(2.0f, "cfg_a");
  HloComputation* comp_b = make_large_const(3.0f, "cfg_a");
  HloComputation* comp_c = make_large_const(2.0f, "cfg_b");

  const Literal out_a = LiteralUtil::CreateR0<float>(1.0f);
  const Literal out_b = LiteralUtil::CreateR0<float>(2.0f);
  const Literal out_c = LiteralUtil::CreateR0<float>(3.0f);
  EXPECT_CALL(*raw_mock, Evaluate(_, _))
      .WillOnce(Return(out_a.Clone()))
      .WillOnce(Return(out_b.Clone()))
      .WillOnce(Return(out_c.Clone()));

  EXPECT_THAT(evaluator.Evaluate(*comp_a, {}),
              IsOkAndHolds(Eq(std::ref(out_a))));
  EXPECT_THAT(evaluator.Evaluate(*comp_b, {}),
              IsOkAndHolds(Eq(std::ref(out_b))));
  EXPECT_THAT(evaluator.Evaluate(*comp_c, {}),
              IsOkAndHolds(Eq(std::ref(out_c))));
  // Repeat of comp_a hits cache (0 extra wrapped calls).
  EXPECT_THAT(evaluator.Evaluate(*comp_a, {}),
              IsOkAndHolds(Eq(std::ref(out_a))));
}

TEST(InMemoryCachingHloEvaluatorTest, BypassesImpureOpsObserversAndSubclasses) {
  InMemoryHloEvaluatorCache cache;
  auto mock = std::make_unique<::testing::StrictMock<MockHloEvaluator>>();
  MockHloEvaluator* raw_mock = mock.get();
  InMemoryCachingHloEvaluator evaluator(std::move(mock), &cache);

  // CustomCall and side-effecting ops (such as kRng) inside called computations
  // must bypass cache via transitive walk.
  HloModule nested_module("nested_impure", HloModuleConfig());
  HloComputation* cc_comp = nested_module.AddEmbeddedComputation([&]() {
    HloComputation::Builder cc_builder("custom_call");
    HloInstruction* cc =
        cc_builder.AddInstruction(HloInstruction::CreateCustomCall(
            ShapeUtil::MakeShape(F32, {}), {}, "SomeTarget"));
    return cc_builder.Build(cc);
  }());
  HloComputation* nested_rng_callee =
      nested_module.AddEmbeddedComputation([&]() {
        HloComputation::Builder b("nested_rng_callee");
        HloInstruction* lo = b.AddInstruction(
            HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
        HloInstruction* hi = b.AddInstruction(
            HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0f)));
        HloInstruction* r = b.AddInstruction(HloInstruction::CreateRng(
            ShapeUtil::MakeShape(F32, {4}), RandomDistribution::RNG_UNIFORM,
            {lo, hi}));
        return b.Build(r);
      }());
  HloComputation* nested_rng_entry = nested_module.AddEntryComputation([&]() {
    HloComputation::Builder b("nested_rng_entry");
    HloInstruction* call = b.AddInstruction(HloInstruction::CreateCall(
        nested_rng_callee->root_instruction()->shape(), {}, nested_rng_callee));
    return b.Build(call);
  }());

  HloComputation* nested_cc_callee =
      nested_module.AddEmbeddedComputation([&]() {
        HloComputation::Builder b("nested_cc_callee");
        HloInstruction* c = b.AddInstruction(HloInstruction::CreateCustomCall(
            ShapeUtil::MakeShape(F32, {}), {}, "SomeTarget"));
        return b.Build(c);
      }());
  HloComputation* nested_cc_entry = nested_module.AddEmbeddedComputation([&]() {
    HloComputation::Builder b("nested_cc_entry");
    HloInstruction* call = b.AddInstruction(HloInstruction::CreateCall(
        ShapeUtil::MakeShape(F32, {}), {}, nested_cc_callee));
    return b.Build(call);
  }());

  EXPECT_CALL(*raw_mock, Evaluate(_, _))
      .Times(6)
      .WillRepeatedly([]() -> absl::StatusOr<Literal> {
        return LiteralUtil::CreateR0<float>(42.0f);
      });

  ASSERT_OK(evaluator.Evaluate(*cc_comp, {}));
  ASSERT_OK(evaluator.Evaluate(*cc_comp, {}));
  ASSERT_OK(evaluator.Evaluate(*nested_rng_entry, {}));
  ASSERT_OK(evaluator.Evaluate(*nested_rng_entry, {}));
  ASSERT_OK(evaluator.Evaluate(*nested_cc_entry, {}));
  ASSERT_OK(evaluator.Evaluate(*nested_cc_entry, {}));

  // Pure constant computation, bypassed when observers or unopted subclasses
  // are active.
  HloModule pure_module("pure_module", HloModuleConfig());
  HloComputation* pure_comp = pure_module.AddEntryComputation([&]() {
    HloComputation::Builder pure_builder("pure");
    HloInstruction* c = pure_builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0f)));
    return pure_builder.Build(c);
  }());

  int handler_eval_calls = 0;
  auto counting_eval =
      std::make_unique<CountingHloEvaluator>(&handler_eval_calls);
  CountingHloEvaluator* raw_counting = counting_eval.get();
  InMemoryCachingHloEvaluator real_eval(std::move(counting_eval), &cache);
  real_eval.set_eval_literal_handler(
      [](const HloInstruction*, const LiteralSlice&) {});
  ASSERT_OK(real_eval.Evaluate(*pure_comp, {}));
  real_eval.ResetVisitStates();
  ASSERT_OK(real_eval.Evaluate(*pure_comp, {}));
  EXPECT_EQ(handler_eval_calls, 2);

  raw_counting->set_eval_literal_handler(nullptr);
  raw_counting->set_trace_mac_handler([](int64_t, int64_t, int64_t) {});
  real_eval.ResetVisitStates();
  ASSERT_OK(real_eval.Evaluate(*pure_comp, {}));
  real_eval.ResetVisitStates();
  ASSERT_OK(real_eval.Evaluate(*pure_comp, {}));
  EXPECT_EQ(handler_eval_calls, 4);

  raw_counting->set_trace_mac_handler(nullptr);
  raw_counting->set_reduce_use_fast_path(false);
  real_eval.ResetVisitStates();
  ASSERT_OK(real_eval.Evaluate(*pure_comp, {}));
  real_eval.ResetVisitStates();
  ASSERT_OK(real_eval.Evaluate(*pure_comp, {}));
  EXPECT_EQ(handler_eval_calls, 6);

  int default_interface_calls = 0;
  InMemoryCachingHloEvaluator default_iface_eval(
      std::make_unique<DefaultInterfaceEvaluator>(&default_interface_calls),
      &cache);
  ASSERT_OK(default_iface_eval.Evaluate(*pure_comp, {}));
  ASSERT_OK(default_iface_eval.Evaluate(*pure_comp, {}));
  EXPECT_EQ(default_interface_calls, 2);

  int unopted_subclass_calls = 0;
  InMemoryCachingHloEvaluator unopted_subclass_eval(
      std::make_unique<UnoptedHloEvaluatorSubclass>(&unopted_subclass_calls),
      &cache);
  ASSERT_OK(unopted_subclass_eval.Evaluate(*pure_comp, {}));
  unopted_subclass_eval.ResetVisitStates();
  ASSERT_OK(unopted_subclass_eval.Evaluate(*pure_comp, {}));
  EXPECT_EQ(unopted_subclass_calls, 2);
  EXPECT_EQ(cache.size(), 0);
}

TEST(InMemoryCachingHloEvaluatorTest, EnforcesByteBudgetLruEviction) {
  // Budget fits at most 2 literals of 1024 bytes (+ sizeof(Literal) overhead).
  const size_t entry_size = sizeof(Literal) + 1024;
  InMemoryHloEvaluatorCache cache(/*max_bytes=*/2 * entry_size,
                                  /*max_entry_bytes=*/entry_size);
  auto mock = std::make_unique<::testing::StrictMock<MockHloEvaluator>>();
  MockHloEvaluator* raw_mock = mock.get();
  InMemoryCachingHloEvaluator evaluator(std::move(mock), &cache);

  HloModule lru_mod("lru_mod", HloModuleConfig());
  HloComputation* comp = lru_mod.AddEntryComputation([&]() {
    HloComputation::Builder b("id");
    HloInstruction* p = b.AddInstruction(
        HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(S32, {}), "p"));
    return b.Build(p);
  }());

  const Literal k0 = LiteralUtil::CreateR0<int32_t>(0);
  const Literal k1 = LiteralUtil::CreateR0<int32_t>(1);
  const Literal k2 = LiteralUtil::CreateR0<int32_t>(2);
  const Literal k3 = LiteralUtil::CreateR0<int32_t>(3);
  auto make_1k = [](uint32_t fill) {
    return LiteralUtil::CreateR1<uint32_t>(std::vector<uint32_t>(256, fill));
  };
  const Literal v0 = make_1k(1);
  const Literal v1 = make_1k(2);
  const Literal v2 = make_1k(3);
  const Literal v1_reload = make_1k(4);
  const Literal v3_big =
      LiteralUtil::CreateR1<uint32_t>(std::vector<uint32_t>(512, 9));

  EXPECT_CALL(*raw_mock, Evaluate(_, _))
      .WillOnce(Return(v0.Clone()))         // k0 miss -> cached
      .WillOnce(Return(v1.Clone()))         // k1 miss -> cached
      .WillOnce(Return(v2.Clone()))         // k2 miss -> evicts k1
      .WillOnce(Return(v1_reload.Clone()))  // k1 miss (was evicted!)
      .WillOnce(Return(v3_big.Clone()));    // k3 oversized -> not cached

  EXPECT_THAT(evaluator.Evaluate(*comp, {&k0}), IsOkAndHolds(Eq(std::ref(v0))));
  EXPECT_THAT(evaluator.Evaluate(*comp, {&k1}), IsOkAndHolds(Eq(std::ref(v1))));
  // Touch k0 so k1 becomes LRU.
  EXPECT_THAT(evaluator.Evaluate(*comp, {&k0}), IsOkAndHolds(Eq(std::ref(v0))));
  // Insert k2 -> evicts k1, keeps k0 and k2.
  EXPECT_THAT(evaluator.Evaluate(*comp, {&k2}), IsOkAndHolds(Eq(std::ref(v2))));
  EXPECT_LE(cache.current_bytes(), 2 * entry_size);
  // k0 is still cached (0 calls).
  EXPECT_THAT(evaluator.Evaluate(*comp, {&k0}), IsOkAndHolds(Eq(std::ref(v0))));
  // k1 was evicted -> triggers wrapped Evaluate.
  EXPECT_THAT(evaluator.Evaluate(*comp, {&k1}),
              IsOkAndHolds(Eq(std::ref(v1_reload))));
  // k3 returns 2048B > max_entry_bytes -> skipped without evicting.
  EXPECT_THAT(evaluator.Evaluate(*comp, {&k3}),
              IsOkAndHolds(Eq(std::ref(v3_big))));
  EXPECT_EQ(cache.size(), 2);
}

TEST(InMemoryCachingHloEvaluatorTest,
     BypassesGetDimensionSizeDynamicShapesAndErrors) {
  InMemoryHloEvaluatorCache cache;

  // kGetDimensionSize depends on DynamicDimensionInference even on static
  // shapes; it must bypass cache so an evaluator with inference cannot pollute
  // an evaluator without it.
  HloModule gds_module("gds", HloModuleConfig());
  HloComputation* gds_entry = gds_module.AddEntryComputation([&]() {
    HloComputation::Builder b("entry");
    HloInstruction* p = b.AddInstruction(HloInstruction::CreateParameter(
        0, ShapeUtil::MakeShape(F32, {4}), "p"));
    HloInstruction* gds = b.AddInstruction(
        HloInstruction::CreateGetDimensionSize(ShapeUtil::MakeShape(S32, {}), p,
                                               /*dimension=*/0));
    return b.Build(gds);
  }());
  const Literal f32_arg = LiteralUtil::CreateR1<float>({1, 2, 3, 4});
  ASSERT_OK_AND_ASSIGN(DynamicDimensionInference ddi,
                       DynamicDimensionInference::Run(&gds_module));
  auto eval_with_ddi = std::make_unique<HloEvaluator>();
  eval_with_ddi->set_dynamic_dimension_inference(&ddi);
  InMemoryCachingHloEvaluator cached_with_ddi(std::move(eval_with_ddi), &cache);
  const Literal expected_dim = LiteralUtil::CreateR0<int32_t>(4);
  EXPECT_THAT(cached_with_ddi.Evaluate(*gds_entry, {&f32_arg}),
              IsOkAndHolds(Eq(std::ref(expected_dim))));
  EXPECT_EQ(cache.size(), 0);

  InMemoryCachingHloEvaluator cached_no_ddi(std::make_unique<HloEvaluator>(),
                                            &cache);
  EXPECT_THAT(cached_no_ddi.Evaluate(*gds_entry, {&f32_arg}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Dynamic instruction shapes (SetDimensionSize producing s32[<=4]) must
  // bypass cache even on static args.
  auto mock = std::make_unique<::testing::StrictMock<MockHloEvaluator>>();
  MockHloEvaluator* raw_mock = mock.get();
  InMemoryCachingHloEvaluator mock_eval(std::move(mock), &cache);
  HloModule dyn_mod("dyn_mod", HloModuleConfig());
  HloComputation* dyn_comp = dyn_mod.AddEntryComputation([&]() {
    HloComputation::Builder dyn_b("dyn");
    HloInstruction* p0 = dyn_b.AddInstruction(HloInstruction::CreateParameter(
        0, ShapeUtil::MakeShape(S32, {4}), "p0"));
    HloInstruction* p1 = dyn_b.AddInstruction(HloInstruction::CreateParameter(
        1, ShapeUtil::MakeShape(S32, {}), "p1"));
    HloInstruction* sds =
        dyn_b.AddInstruction(HloInstruction::CreateSetDimensionSize(
            ShapeUtil::MakeShape(S32, {4}, /*dynamic_dimensions=*/{true}), p0,
            p1, /*dimension=*/0));
    return dyn_b.Build(sds);
  }());
  const Literal s32_vec = LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4});
  const Literal s32_sz = LiteralUtil::CreateR0<int32_t>(2);
  EXPECT_CALL(*raw_mock, Evaluate(_, _))
      .WillOnce(Return(s32_vec.Clone()))
      .WillOnce(Return(s32_vec.Clone()))
      .WillOnce(Return(absl::InternalError("transient")))
      .WillOnce(Return(s32_sz.Clone()))
      .WillOnce(Return(s32_sz.Clone()))
      .WillOnce(Return(s32_sz.Clone()));
  EXPECT_THAT(mock_eval.Evaluate(*dyn_comp, {&s32_vec, &s32_sz}),
              IsOkAndHolds(Eq(std::ref(s32_vec))));
  EXPECT_THAT(mock_eval.Evaluate(*dyn_comp, {&s32_vec, &s32_sz}),
              IsOkAndHolds(Eq(std::ref(s32_vec))));

  // Error statuses must not be cached.
  HloComputation* err_comp = dyn_mod.AddEmbeddedComputation([&]() {
    HloComputation::Builder err_b("err");
    HloInstruction* ep = err_b.AddInstruction(
        HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(S32, {}), "p"));
    return err_b.Build(ep);
  }());
  EXPECT_THAT(mock_eval.Evaluate(*err_comp, {&s32_sz}),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(mock_eval.Evaluate(*err_comp, {&s32_sz}),
              IsOkAndHolds(Eq(std::ref(s32_sz))));

  // Detached computations without a parent HloModule must bypass cache safely.
  HloComputation::Builder detached_b("detached");
  HloInstruction* dp = detached_b.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(S32, {}), "p"));
  auto detached_comp = detached_b.Build(dp);
  EXPECT_THAT(mock_eval.Evaluate(*detached_comp, {&s32_sz}),
              IsOkAndHolds(Eq(std::ref(s32_sz))));
  EXPECT_THAT(mock_eval.Evaluate(*detached_comp, {&s32_sz}),
              IsOkAndHolds(Eq(std::ref(s32_sz))));
}

TEST(InMemoryCachingHloEvaluatorTest,
     DistinguishesArgShapeLayoutsAndSubcomputationBodies) {
  InMemoryHloEvaluatorCache cache;
  auto mock = std::make_unique<::testing::StrictMock<MockHloEvaluator>>();
  MockHloEvaluator* raw_mock = mock.get();
  InMemoryCachingHloEvaluator evaluator(std::move(mock), &cache);

  // Identical raw bytes with distinct layouts ({1,0} vs {0,1}) or rank ([2,3]
  // vs [6]) must miss cache.
  HloModule id_mod("id_mod", HloModuleConfig());
  HloComputation* id_comp = id_mod.AddEntryComputation([&]() {
    HloComputation::Builder id_b("id");
    HloInstruction* p = id_b.AddInstruction(HloInstruction::CreateParameter(
        0, ShapeUtil::MakeShape(F32, {2, 3}), "p"));
    return id_b.Build(p);
  }());
  const Literal row_major =
      LiteralUtil::CreateR2<float>({{1, 2, 3}, {4, 5, 6}});
  const Literal col_major = LiteralUtil::CreateR2WithLayout<float>(
      {{1, 3, 5}, {2, 4, 6}}, LayoutUtil::MakeLayout({0, 1}));
  ASSERT_EQ(
      absl::string_view(static_cast<const char*>(row_major.untyped_data()),
                        row_major.size_bytes()),
      absl::string_view(static_cast<const char*>(col_major.untyped_data()),
                        col_major.size_bytes()));
  const Literal flat = LiteralUtil::CreateR1<float>({1, 2, 3, 4, 5, 6});
  const Literal out_rm = LiteralUtil::CreateR0<int32_t>(10);
  const Literal out_cm = LiteralUtil::CreateR0<int32_t>(20);
  const Literal out_flat = LiteralUtil::CreateR0<int32_t>(30);
  EXPECT_CALL(*raw_mock, Evaluate(_, _))
      .WillOnce(Return(out_rm.Clone()))
      .WillOnce(Return(out_cm.Clone()))
      .WillOnce(Return(out_flat.Clone()));
  EXPECT_THAT(evaluator.Evaluate(*id_comp, {&row_major}),
              IsOkAndHolds(Eq(std::ref(out_rm))));
  EXPECT_THAT(evaluator.Evaluate(*id_comp, {&col_major}),
              IsOkAndHolds(Eq(std::ref(out_cm))));
  EXPECT_THAT(evaluator.Evaluate(*id_comp, {&flat}),
              IsOkAndHolds(Eq(std::ref(out_flat))));

  // Two pure kCall modules with identical callee name/signature but different
  // callee bodies (add vs mul) must not collide.
  auto make_call_module = [](HloOpcode op) {
    auto module = std::make_unique<HloModule>("call_mod", HloModuleConfig());
    HloComputation* callee = module->AddEmbeddedComputation([&]() {
      HloComputation::Builder cb("callee");
      HloInstruction* a = cb.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(S32, {}), "a"));
      HloInstruction* b = cb.AddInstruction(HloInstruction::CreateParameter(
          1, ShapeUtil::MakeShape(S32, {}), "b"));
      return cb.Build(cb.AddInstruction(HloInstruction::CreateBinary(
          ShapeUtil::MakeShape(S32, {}), op, a, b)));
    }());
    module->AddEntryComputation([&]() {
      HloComputation::Builder eb("entry");
      HloInstruction* x = eb.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(S32, {}), "x"));
      HloInstruction* y = eb.AddInstruction(HloInstruction::CreateParameter(
          1, ShapeUtil::MakeShape(S32, {}), "y"));
      return eb.Build(eb.AddInstruction(HloInstruction::CreateCall(
          ShapeUtil::MakeShape(S32, {}), {x, y}, callee)));
    }());
    return module;
  };
  auto add_mod = make_call_module(HloOpcode::kAdd);
  auto mul_mod = make_call_module(HloOpcode::kMultiply);
  InMemoryCachingHloEvaluator real_eval(std::make_unique<HloEvaluator>(),
                                        &cache);
  const Literal three = LiteralUtil::CreateR0<int32_t>(3);
  const Literal four = LiteralUtil::CreateR0<int32_t>(4);
  const Literal seven = LiteralUtil::CreateR0<int32_t>(7);
  const Literal twelve = LiteralUtil::CreateR0<int32_t>(12);
  EXPECT_THAT(
      real_eval.Evaluate(*add_mod->entry_computation(), {&three, &four}),
      IsOkAndHolds(Eq(std::ref(seven))));
  real_eval.ResetVisitStates();
  EXPECT_THAT(
      real_eval.Evaluate(*mul_mod->entry_computation(), {&three, &four}),
      IsOkAndHolds(Eq(std::ref(twelve))));

  // Repeated callees containing >10 element constants must preserve call-site
  // multiplicity (A+A+B vs A+B+B), and literal-less kConstant must bypass cache
  // without dereferencing null.
  auto make_multiplicity_module = [](bool repeat_first) {
    auto module = std::make_unique<HloModule>("mult_mod", HloModuleConfig());
    const Shape vec_shape = ShapeUtil::MakeShape(S32, {16});
    auto add_const_callee = [&](absl::string_view name, int32_t fill) {
      HloComputation::Builder cb(name);
      return module->AddEmbeddedComputation(cb.Build(cb.AddInstruction(
          HloInstruction::CreateConstant(LiteralUtil::CreateR1<int32_t>(
              std::vector<int32_t>(16, fill))))));
    };
    HloComputation* f1 = add_const_callee("f", 1);
    HloComputation* f2 = add_const_callee("f", 2);
    module->AddEntryComputation([&]() {
      HloComputation::Builder eb("entry");
      HloInstruction* c1 =
          eb.AddInstruction(HloInstruction::CreateCall(vec_shape, {}, f1));
      HloInstruction* c2 = eb.AddInstruction(
          HloInstruction::CreateCall(vec_shape, {}, repeat_first ? f1 : f2));
      HloInstruction* c3 =
          eb.AddInstruction(HloInstruction::CreateCall(vec_shape, {}, f2));
      HloInstruction* s1 = eb.AddInstruction(
          HloInstruction::CreateBinary(vec_shape, HloOpcode::kAdd, c1, c2));
      return eb.Build(eb.AddInstruction(
          HloInstruction::CreateBinary(vec_shape, HloOpcode::kAdd, s1, c3)));
    }());
    return module;
  };
  auto aab_mod = make_multiplicity_module(/*repeat_first=*/true);
  auto abb_mod = make_multiplicity_module(/*repeat_first=*/false);
  const Literal fours =
      LiteralUtil::CreateR1<int32_t>(std::vector<int32_t>(16, 4));
  const Literal fives =
      LiteralUtil::CreateR1<int32_t>(std::vector<int32_t>(16, 5));
  real_eval.ResetVisitStates();
  EXPECT_THAT(real_eval.Evaluate(*aab_mod->entry_computation(), {}),
              IsOkAndHolds(Eq(std::ref(fours))));
  real_eval.ResetVisitStates();
  EXPECT_THAT(real_eval.Evaluate(*abb_mod->entry_computation(), {}),
              IsOkAndHolds(Eq(std::ref(fives))));

  // Stripped kConstant without a literal must bypass cache safely.
  HloComputation* stripped_comp = id_mod.AddEmbeddedComputation([&]() {
    HloComputation::Builder stripped_b("stripped");
    HloInstruction* stripped_const = stripped_b.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(1)));
    Cast<HloConstantInstruction>(stripped_const)->DropLiteral();
    return stripped_b.Build(stripped_const);
  }());
  EXPECT_CALL(*raw_mock, Evaluate(_, _))
      .WillOnce(Return(out_rm.Clone()))
      .WillOnce(Return(out_rm.Clone()));
  EXPECT_THAT(evaluator.Evaluate(*stripped_comp, {}),
              IsOkAndHolds(Eq(std::ref(out_rm))));
  EXPECT_THAT(evaluator.Evaluate(*stripped_comp, {}),
              IsOkAndHolds(Eq(std::ref(out_rm))));

  // InMemoryCachingHloEvaluator inherits std::nullopt from EvaluationCacheKey()
  // so nesting decorators cannot erase the inner evaluator's concrete typeid.
  EXPECT_EQ(real_eval.EvaluationCacheKey(), std::nullopt);
}

TEST(InMemoryCachingHloEvaluatorTest, ConcurrentLookupInsertAndEviction) {
  InMemoryHloEvaluatorCache cache(/*max_bytes=*/4096, /*max_entry_bytes=*/2048);
  HloModule mod("id", HloModuleConfig());
  HloComputation* comp = mod.AddEntryComputation([&]() {
    HloComputation::Builder b("id");
    HloInstruction* p = b.AddInstruction(
        HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(S32, {}), "p"));
    return b.Build(p);
  }());

  {
    std::vector<std::unique_ptr<tsl::Thread>> threads;
    threads.reserve(4);
    for (int t = 0; t < 4; ++t) {
      threads.emplace_back(tsl::Env::Default()->StartThread(
          tsl::ThreadOptions(), "cache_worker", [&, t]() {
            InMemoryCachingHloEvaluator eval(std::make_unique<HloEvaluator>(),
                                             &cache);
            for (int i = 0; i < 40; ++i) {
              const int32_t val = (t * 7 + i) % 12;
              const Literal arg = LiteralUtil::CreateR0<int32_t>(val);
              eval.ResetVisitStates();
              EXPECT_THAT(eval.Evaluate(*comp, {&arg}),
                          IsOkAndHolds(Eq(std::ref(arg))));
            }
          }));
    }
  }
  EXPECT_LE(cache.current_bytes(), 4096);
}

}  // namespace
}  // namespace xla
