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

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>

#include "absl/base/const_init.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_set.h"
#include "absl/hash/hash.h"
#include "absl/log/check.h"
#include "absl/memory/memory.h"
#include "absl/numeric/bits.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "llvm/Support/Allocator.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/StorageUniquer.h"
#include "mlir/Support/TypeID.h"
#include "xla/hlo/analysis/indexing/symbolic_expr.h"

namespace xla {
namespace {

absl::StatusOr<std::unique_ptr<SymbolicExprContext>>
CreateSingleThreadedSymbolicExprContext() {
  return std::make_unique<SymbolicExprContext>(
      SymbolicExprContext::Threading::kDisabled);
}

// Disjoint from `[kMinCachedConstant, kMaxCachedConstant]`, since 2^8 = 256.
constexpr int kMinCachedPow2Exponent = 9;
constexpr int kMaxCachedPow2Exponent = 62;
constexpr size_t kNumCachedPow2Constants =
    static_cast<size_t>(kMaxCachedPow2Exponent - kMinCachedPow2Exponent + 1);
constexpr int64_t kNumCachedVariables = 64;

struct BinaryExprKey {
  SymbolicExprType type;
  const SymbolicExprStorage* lhs;
  const SymbolicExprStorage* rhs;
};

struct LeafExprHash {
  using is_transparent = void;
  size_t operator()(int64_t value) const { return absl::HashOf(value); }
  size_t operator()(const SymbolicExprStorage* storage) const {
    return absl::HashOf(storage->value());
  }
};

struct LeafExprEq {
  using is_transparent = void;
  // Pointer equality is safe only because every caller probes by value first
  // and inserts a freshly allocated node exclusively on a miss; do not call
  // `contains(storage)` or `insert(storage)` directly without probing.
  bool operator()(const SymbolicExprStorage* lhs,
                  const SymbolicExprStorage* rhs) const {
    return lhs == rhs;
  }
  bool operator()(const SymbolicExprStorage* storage, int64_t value) const {
    return storage->value() == value;
  }
  bool operator()(int64_t value, const SymbolicExprStorage* storage) const {
    return storage->value() == value;
  }
};

struct BinaryExprHash {
  using is_transparent = void;
  size_t operator()(const BinaryExprKey& key) const {
    return absl::HashOf(static_cast<uint8_t>(key.type), key.lhs, key.rhs);
  }
  size_t operator()(const SymbolicExprStorage* storage) const {
    return absl::HashOf(static_cast<uint8_t>(storage->type()), storage->lhs(),
                        storage->rhs());
  }
};

struct BinaryExprEq {
  using is_transparent = void;
  // See LeafExprEq: callers always probe by `BinaryExprKey` before inserting a
  // newly allocated node on a miss.
  bool operator()(const SymbolicExprStorage* lhs,
                  const SymbolicExprStorage* rhs) const {
    return lhs == rhs;
  }
  bool operator()(const SymbolicExprStorage* storage,
                  const BinaryExprKey& key) const {
    return storage->type() == key.type && storage->lhs() == key.lhs &&
           storage->rhs() == key.rhs;
  }
  bool operator()(const BinaryExprKey& key,
                  const SymbolicExprStorage* storage) const {
    return (*this)(storage, key);
  }
};

using LeafExprSet =
    absl::flat_hash_set<const SymbolicExprStorage*, LeafExprHash, LeafExprEq>;
using BinaryExprSet = absl::flat_hash_set<const SymbolicExprStorage*,
                                          BinaryExprHash, BinaryExprEq>;

const SymbolicExprStorage* AllocateLeaf(llvm::BumpPtrAllocator& allocator,
                                        SymbolicExprContext* context,
                                        SymbolicExprType type, int64_t value) {
  return new (allocator.Allocate<SymbolicExprStorage>())
      SymbolicExprStorage(context, type, value);
}

const SymbolicExprStorage* AllocateBinary(llvm::BumpPtrAllocator& allocator,
                                          SymbolicExprContext* context,
                                          SymbolicExprType type,
                                          SymbolicExpr lhs, SymbolicExpr rhs) {
  return new (allocator.Allocate<SymbolicExprStorage>())
      SymbolicExprStorage(context, type, lhs.GetImpl(), rhs.GetImpl());
}

std::atomic<uint64_t>& MlirContextDestroyEpoch() {
  static std::atomic<uint64_t> epoch{0};
  return epoch;
}

absl::Mutex& GetSymbolicExprStorageMutex() {
  static absl::Mutex m(absl::kConstInit);
  return m;
}

struct CachedMlirContext {
  mlir::MLIRContext* mlir_context = nullptr;
  SymbolicExprContext* symbolic_context = nullptr;
  uint64_t epoch = 0;
};

CachedMlirContext& GetThreadLocalContextCache() {
  static thread_local CachedMlirContext cache;
  return cache;
}

SymbolicExprContext* LookupCachedContext(mlir::MLIRContext* mlir_context) {
  const CachedMlirContext& cache = GetThreadLocalContextCache();
  if (cache.mlir_context == mlir_context &&
      cache.epoch ==
          MlirContextDestroyEpoch().load(std::memory_order_acquire)) {
    return cache.symbolic_context;
  }
  return nullptr;
}

void StoreCachedContext(mlir::MLIRContext* mlir_context,
                        SymbolicExprContext* symbolic_context) {
  CachedMlirContext& cache = GetThreadLocalContextCache();
  cache.mlir_context = mlir_context;
  cache.symbolic_context = symbolic_context;
  cache.epoch = MlirContextDestroyEpoch().load(std::memory_order_acquire);
}

SymbolicExpr GetOrCreateCachedLeaf(
    SymbolicExprContext* context, llvm::BumpPtrAllocator& allocator,
    absl::Mutex& mutex, std::atomic<const SymbolicExprStorage*>& slot,
    SymbolicExprType type, int64_t value) {
  if (const SymbolicExprStorage* cached =
          slot.load(std::memory_order_acquire)) {
    return SymbolicExpr(cached);
  }
  absl::MutexLockMaybe lock(
      context->is_thread_safe_locking_enabled() ? &mutex : nullptr);
  if (const SymbolicExprStorage* cached =
          slot.load(std::memory_order_relaxed)) {
    return SymbolicExpr(cached);
  }
  const SymbolicExprStorage* storage =
      AllocateLeaf(allocator, context, type, value);
  slot.store(storage, std::memory_order_release);
  return SymbolicExpr(storage);
}

struct LeafAllocator {
  llvm::BumpPtrAllocator* allocator;
  SymbolicExprContext* context;
  SymbolicExprType type;
  int64_t value;

  const SymbolicExprStorage* operator()() const {
    return AllocateLeaf(*allocator, context, type, value);
  }
};

struct BinaryAllocator {
  llvm::BumpPtrAllocator* allocator;
  SymbolicExprContext* context;
  SymbolicExprType type;
  SymbolicExpr lhs;
  SymbolicExpr rhs;

  const SymbolicExprStorage* operator()() const {
    return AllocateBinary(*allocator, context, type, lhs, rhs);
  }
};

// Uses a single exclusive lock (when enabled) rather than a reader/writer lock
// because the critical section is a single hash-set lookup/insert.
template <typename Set, typename Key, typename AllocateFn>
SymbolicExpr GetOrCreateInSet(bool thread_safe, absl::Mutex& mutex, Set& set,
                              const Key& key, AllocateFn allocate) {
  absl::MutexLockMaybe lock(thread_safe ? &mutex : nullptr);
  if (auto it = set.find(key); it != set.end()) {
    return SymbolicExpr(*it);
  }
  const SymbolicExprStorage* storage = allocate();
  set.insert(storage);
  return SymbolicExpr(storage);
}

}  // namespace

struct SymbolicExprContext::Impl {
  Impl(bool thread_safe, mlir::MLIRContext* absl_nullable mlir_context)
      : thread_safe(thread_safe), mlir_context(mlir_context) {}

  std::array<std::atomic<const SymbolicExprStorage*>, kNumCachedConstants>
      small_constants{};
  std::array<std::atomic<const SymbolicExprStorage*>, kNumCachedPow2Constants>
      pow2_constants{};
  std::array<std::atomic<const SymbolicExprStorage*>, kNumCachedVariables>
      small_variables{};

  // Guarded by `mutex` when locking is enabled.
  llvm::BumpPtrAllocator allocator;
  LeafExprSet overflow_constants;
  LeafExprSet overflow_variables;
  BinaryExprSet binary_ops;
  absl::Mutex mutex;

  // Used only for standalone contexts (`mlir_context == nullptr`); otherwise
  // locking tracks `mlir_context->isThreadSafeLockingEnabled()`.
  const bool thread_safe = false;
  mlir::MLIRContext* absl_nullable mlir_context = nullptr;
};

// Registered as a parametric storage type (rather than a singleton) on
// `MLIRContext::getAffineUniquer()` because `StorageUniquer` only invokes
// destructors for parametric storage instances.
struct SymbolicExprContext::Holder : public mlir::StorageUniquer::BaseStorage {
  using KeyTy = mlir::MLIRContext*;

  std::unique_ptr<SymbolicExprContext> context;

  ~Holder() {
    context.reset();
    MlirContextDestroyEpoch().fetch_add(1, std::memory_order_acq_rel);
  }

  static unsigned hashKey(const KeyTy& /*key*/) { return 0; }
  bool operator==(const KeyTy& /*key*/) const { return true; }

  static Holder* construct(mlir::StorageUniquer::StorageAllocator& allocator,
                           const KeyTy& key) {
    auto* holder = new (allocator.allocate<Holder>()) Holder();
    // Using `new` to access a non-public constructor.
    holder->context =
        absl::WrapUnique(new SymbolicExprContext(Threading::kDisabled, key));
    return holder;
  }
};

SymbolicExprContext::SymbolicExprContext(Threading threading)
    : SymbolicExprContext(threading, /*mlir_context=*/nullptr) {}

SymbolicExprContext::SymbolicExprContext(
    Threading threading, mlir::MLIRContext* absl_nullable mlir_context)
    : impl_(std::make_unique<Impl>(threading == Threading::kEnabled,
                                   mlir_context)),
      small_constants_(impl_->small_constants.data()) {}

SymbolicExprContext::~SymbolicExprContext() = default;

bool SymbolicExprContext::is_thread_safe_locking_enabled() const {
  return impl_->mlir_context != nullptr
             ? impl_->mlir_context->isThreadSafeLockingEnabled()
             : impl_->thread_safe;
}

mlir::MLIRContext* absl_nullable SymbolicExprContext::mlir_context() const {
  return impl_->mlir_context;
}

SymbolicExpr SymbolicExprContext::GetOrCreateConstantSlow(int64_t value) {
  if (value >= kMinCachedConstant && value <= kMaxCachedConstant) {
    const size_t index = static_cast<size_t>(value - kMinCachedConstant);
    return GetOrCreateCachedLeaf(this, impl_->allocator, impl_->mutex,
                                 impl_->small_constants[index],
                                 SymbolicExprType::kConstant, value);
  }
  if (value > kMaxCachedConstant &&
      absl::has_single_bit(static_cast<uint64_t>(value))) {
    const int exponent = absl::countr_zero(static_cast<uint64_t>(value));
    const size_t index = static_cast<size_t>(exponent - kMinCachedPow2Exponent);
    return GetOrCreateCachedLeaf(this, impl_->allocator, impl_->mutex,
                                 impl_->pow2_constants[index],
                                 SymbolicExprType::kConstant, value);
  }
  return GetOrCreateInSet(is_thread_safe_locking_enabled(), impl_->mutex,
                          impl_->overflow_constants, value,
                          LeafAllocator{&impl_->allocator, this,
                                        SymbolicExprType::kConstant, value});
}

SymbolicExpr SymbolicExprContext::GetOrCreateVariable(int64_t var_id) {
  if (var_id >= 0 && var_id < kNumCachedVariables) {
    return GetOrCreateCachedLeaf(
        this, impl_->allocator, impl_->mutex,
        impl_->small_variables[static_cast<size_t>(var_id)],
        SymbolicExprType::kVariable, var_id);
  }
  return GetOrCreateInSet(is_thread_safe_locking_enabled(), impl_->mutex,
                          impl_->overflow_variables, var_id,
                          LeafAllocator{&impl_->allocator, this,
                                        SymbolicExprType::kVariable, var_id});
}

SymbolicExpr SymbolicExprContext::GetOrCreateBinaryOp(SymbolicExprType type,
                                                      SymbolicExpr lhs,
                                                      SymbolicExpr rhs) {
  const BinaryExprKey key{type, lhs.GetImpl(), rhs.GetImpl()};
  return GetOrCreateInSet(
      is_thread_safe_locking_enabled(), impl_->mutex, impl_->binary_ops, key,
      BinaryAllocator{&impl_->allocator, this, type, lhs, rhs});
}

void RegisterSymbolicExprStorage(mlir::MLIRContext* mlir_context) {
  CHECK(mlir_context != nullptr);
  if (LookupCachedContext(mlir_context) != nullptr) {
    return;
  }
  const bool thread_safe = mlir_context->isThreadSafeLockingEnabled();
  mlir::StorageUniquer& uniquer = mlir_context->getAffineUniquer();
  const mlir::TypeID id = mlir::TypeID::get<SymbolicExprContext::Holder>();
  SymbolicExprContext* symbolic_context = nullptr;
  {
    absl::MutexLockMaybe lock(thread_safe ? &GetSymbolicExprStorageMutex()
                                          : nullptr);
    if (!uniquer.isParametricStorageInitialized(id)) {
      uniquer.registerParametricStorageType<SymbolicExprContext::Holder>();
    }
    auto* holder = uniquer.get<SymbolicExprContext::Holder>(
        /*initFn=*/nullptr, id, mlir_context);
    symbolic_context = holder->context.get();
  }
  StoreCachedContext(mlir_context, symbolic_context);
}

SymbolicExprContext* GetSymbolicExprContext(mlir::MLIRContext* mlir_context) {
  CHECK(mlir_context != nullptr);
  if (SymbolicExprContext* cached = LookupCachedContext(mlir_context)) {
    return cached;
  }
  mlir::StorageUniquer& uniquer = mlir_context->getAffineUniquer();
  const mlir::TypeID id = mlir::TypeID::get<SymbolicExprContext::Holder>();
  CHECK(uniquer.isParametricStorageInitialized(id))
      << "RegisterSymbolicExprStorage must be called before creating "
         "SymbolicExpr instances for an MLIRContext.";
  auto* holder = uniquer.get<SymbolicExprContext::Holder>(
      /*initFn=*/nullptr, id, mlir_context);
  SymbolicExprContext* symbolic_context = holder->context.get();
  StoreCachedContext(mlir_context, symbolic_context);
  return symbolic_context;
}

SymbolicExprContextPool CreateSymbolicExprContextPool() {
  return SymbolicExprContextPool(&CreateSingleThreadedSymbolicExprContext);
}

}  // namespace xla
