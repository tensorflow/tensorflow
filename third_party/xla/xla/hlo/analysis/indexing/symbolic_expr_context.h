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

#ifndef XLA_HLO_ANALYSIS_INDEXING_SYMBOLIC_EXPR_CONTEXT_H_
#define XLA_HLO_ANALYSIS_INDEXING_SYMBOLIC_EXPR_CONTEXT_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>

#include "absl/base/nullability.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/runtime/object_pool.h"

namespace xla {

class SymbolicExpr;
class SymbolicExprContext;
class SymbolicMap;
class TilingSpace;
enum class SymbolicExprType;

// Internal node representation allocated and owned by `SymbolicExprContext`.
class SymbolicExprStorage {
 public:
  SymbolicExprStorage(SymbolicExprContext* context, SymbolicExprType type,
                      int64_t value)
      : type_(type),
        is_binary_(false),
        is_canonical_(true),
        context_(context),
        value_(value) {}
  SymbolicExprStorage(SymbolicExprContext* context, SymbolicExprType type,
                      const SymbolicExprStorage* lhs,
                      const SymbolicExprStorage* rhs)
      : type_(type),
        is_binary_(true),
        is_canonical_(false),
        context_(context),
        binary_{lhs, rhs} {}

  SymbolicExprStorage(const SymbolicExprStorage&) = delete;
  SymbolicExprStorage& operator=(const SymbolicExprStorage&) = delete;

  SymbolicExprContext* context() const { return context_; }
  SymbolicExprType type() const { return type_; }
  bool IsBinaryOp() const { return is_binary_; }
  int64_t value() const { return value_; }
  const SymbolicExprStorage* lhs() const { return binary_.lhs; }
  const SymbolicExprStorage* rhs() const { return binary_.rhs; }

  bool IsCanonical() const {
    return is_canonical_.load(std::memory_order_relaxed);
  }
  void MarkCanonical() const {
    is_canonical_.store(true, std::memory_order_relaxed);
  }

 private:
  struct BinaryOperands {
    const SymbolicExprStorage* lhs;
    const SymbolicExprStorage* rhs;
  };

  SymbolicExprType type_;
  bool is_binary_;
  // Packed into alignment padding after `type_`; safe across concurrent readers
  // because canonicalization is deterministic and storage is immutable.
  mutable std::atomic<bool> is_canonical_{false};
  SymbolicExprContext* context_ = nullptr;
  union {
    int64_t value_;
    BinaryOperands binary_;
  };
};

static_assert(sizeof(SymbolicExprStorage) <= 32);
static_assert(std::is_trivially_destructible_v<SymbolicExprStorage>);
static_assert(std::atomic<const SymbolicExprStorage*>::is_always_lock_free);

// Owns and uniques SymbolicExpr nodes for its lifetime. All SymbolicExpr
// handles created from a context remain pointer-stable until the context is
// destroyed. Operands passed to CreateSymbolicBinaryOp must belong to the same
// SymbolicExprContext.
//
// Thread-safe locking is disabled by default; when disabled, callers must not
// create or look up expressions concurrently on the same context.
class SymbolicExprContext {
 public:
  enum class Threading { kDisabled, kEnabled };

  explicit SymbolicExprContext(Threading threading = Threading::kDisabled);
  ~SymbolicExprContext();

  SymbolicExprContext(const SymbolicExprContext&) = delete;
  SymbolicExprContext& operator=(const SymbolicExprContext&) = delete;

  // Returns whether internal locking is enabled. For contexts owned by an
  // MLIRContext, this reflects `mlir_context->isThreadSafeLockingEnabled()`.
  bool is_thread_safe_locking_enabled() const;

 private:
  struct Holder;
  struct Impl;
  static constexpr int64_t kMinCachedConstant = -16;
  static constexpr int64_t kMaxCachedConstant = 256;
  static constexpr size_t kNumCachedConstants =
      static_cast<size_t>(kMaxCachedConstant - kMinCachedConstant + 1);

  friend class SymbolicExpr;
  friend class SymbolicMap;
  friend class TilingSpace;
  friend void RegisterSymbolicExprStorage(mlir::MLIRContext* mlir_context);
  friend SymbolicExprContext* GetSymbolicExprContext(
      mlir::MLIRContext* mlir_context);
  friend SymbolicExpr CreateSymbolicConstant(int64_t value,
                                             SymbolicExprContext* context);
  friend SymbolicExpr CreateSymbolicVariable(int64_t var_id,
                                             SymbolicExprContext* context);
  friend SymbolicExpr CreateSymbolicBinaryOp(SymbolicExprType type,
                                             SymbolicExpr lhs, SymbolicExpr rhs,
                                             SymbolicExprContext* context);

  SymbolicExprContext(Threading threading,
                      mlir::MLIRContext* absl_nullable mlir_context);

  mlir::MLIRContext* absl_nullable mlir_context() const;
  const SymbolicExprStorage* LookupCachedConstant(int64_t value) const {
    if (value >= kMinCachedConstant && value <= kMaxCachedConstant) {
      const size_t index = static_cast<size_t>(value - kMinCachedConstant);
      return small_constants_[index].load(std::memory_order_acquire);
    }
    return nullptr;
  }
  SymbolicExpr GetOrCreateConstantSlow(int64_t value);
  SymbolicExpr GetOrCreateVariable(int64_t var_id);
  SymbolicExpr GetOrCreateBinaryOp(SymbolicExprType type, SymbolicExpr lhs,
                                   SymbolicExpr rhs);

  std::unique_ptr<Impl> impl_;
  // Points into `impl_->small_constants` to avoid chasing `impl_` or touching
  // cold `Impl` cache lines on the inlined small-constant fast path.
  const std::atomic<const SymbolicExprStorage*>* const small_constants_;
};

// A pool of `SymbolicExprContext` instances. Each borrowed context is owned by
// one caller at a time, allowing it to run with internal locking disabled.
using SymbolicExprContextPool =
    ObjectPool<std::unique_ptr<SymbolicExprContext>>;

// Creates an empty pool that lazily allocates single-threaded
// `SymbolicExprContext` instances on demand.
SymbolicExprContextPool CreateSymbolicExprContextPool();

// Registers a SymbolicExprContext owned 1:1 by `mlir_context` (if not already
// registered). Its locking mode dynamically tracks
// `mlir_context->isThreadSafeLockingEnabled()`. Must be called before any
// SymbolicExprs are created via the MLIRContext* overloads.
//
// Note: When mlir_context->isThreadSafeLockingEnabled() is false,
// SymbolicExpr uniquing is lock-free and NOT thread-safe. Callers must ensure
// that such an MLIRContext is not accessed concurrently across multiple threads
// (e.g., by borrowing a per-thread MLIRContext from an ObjectPool).
void RegisterSymbolicExprStorage(mlir::MLIRContext* mlir_context);

// Returns the SymbolicExprContext owned by `mlir_context`.
// RegisterSymbolicExprStorage(mlir_context) must have been called first.
SymbolicExprContext* GetSymbolicExprContext(mlir::MLIRContext* mlir_context);

}  // namespace xla

#endif  // XLA_HLO_ANALYSIS_INDEXING_SYMBOLIC_EXPR_CONTEXT_H_
