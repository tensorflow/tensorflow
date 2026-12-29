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

#include <atomic>
#include <cstdint>
#include <memory>

#include "absl/base/const_init.h"
#include "absl/log/check.h"
#include "absl/synchronization/mutex.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/StorageUniquer.h"
#include "mlir/Support/TypeID.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"

namespace xla {
namespace {

bool IsMlirContextThreadSafe(void* mlir_context) {
  return static_cast<mlir::MLIRContext*>(mlir_context)
      ->isThreadSafeLockingEnabled();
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

// Registered as a parametric storage type (rather than a singleton) on
// `MLIRContext::getAffineUniquer()` because `StorageUniquer` only invokes
// destructors for parametric storage instances.
struct SymbolicExprContextHolder : public mlir::StorageUniquer::BaseStorage {
  using KeyTy = mlir::MLIRContext*;
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SymbolicExprContextHolder)

  std::unique_ptr<SymbolicExprContext> context;

  ~SymbolicExprContextHolder() {
    context.reset();
    MlirContextDestroyEpoch().fetch_add(1, std::memory_order_acq_rel);
  }

  static unsigned hashKey(const KeyTy& /*key*/) { return 0; }
  bool operator==(const KeyTy& /*key*/) const { return true; }

  static SymbolicExprContextHolder* construct(
      mlir::StorageUniquer::StorageAllocator& allocator, const KeyTy& key) {
    auto* holder = new (allocator.allocate<SymbolicExprContextHolder>())
        SymbolicExprContextHolder();
    holder->context =
        std::make_unique<SymbolicExprContext>(&IsMlirContextThreadSafe, key);
    return holder;
  }
};

}  // namespace

void RegisterSymbolicExprStorage(mlir::MLIRContext* mlir_context) {
  CHECK(mlir_context != nullptr);
  if (LookupCachedContext(mlir_context) != nullptr) {
    return;
  }
  const bool thread_safe = mlir_context->isThreadSafeLockingEnabled();
  mlir::StorageUniquer& uniquer = mlir_context->getAffineUniquer();
  const mlir::TypeID id = mlir::TypeID::get<SymbolicExprContextHolder>();
  SymbolicExprContext* symbolic_context = nullptr;
  {
    absl::MutexLockMaybe lock(thread_safe ? &GetSymbolicExprStorageMutex()
                                          : nullptr);
    if (!uniquer.isParametricStorageInitialized(id)) {
      uniquer.registerParametricStorageType<SymbolicExprContextHolder>();
    }
    auto* holder = uniquer.get<SymbolicExprContextHolder>(/*initFn=*/nullptr,
                                                          id, mlir_context);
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
  const mlir::TypeID id = mlir::TypeID::get<SymbolicExprContextHolder>();
  CHECK(uniquer.isParametricStorageInitialized(id))
      << "RegisterSymbolicExprStorage must be called before creating "
         "SymbolicExpr instances for an MLIRContext.";
  auto* holder = uniquer.get<SymbolicExprContextHolder>(/*initFn=*/nullptr, id,
                                                        mlir_context);
  SymbolicExprContext* symbolic_context = holder->context.get();
  StoreCachedContext(mlir_context, symbolic_context);
  return symbolic_context;
}

}  // namespace xla
