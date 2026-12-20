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

#include "xla/pjrt/transpose_plan.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "xla/permutation_util.h"
#include "xla/pjrt/transpose_kernels.h"
#include "xla/pjrt/transpose_ops.h"
#include "xla/tsl/platform/logging.h"
#include "xla/util.h"

namespace xla {
namespace transpose_internal {

namespace {

int64_t ToBytes(int64_t bits) {
  CHECK_EQ(bits % 8, 0);
  return bits / 8;
}

// Tree representation of a chunk's execution plan used during plan building
// before flattening into `std::vector<TransposeOp>`.
//
// A chunk's `Plan` goes through three stages:
//   1. `BuildChunkPlan` emits nested `Loop`, `Offset`, and `Seq` nodes around
//      single-element leaves (`Copy1D`, `PackSubbyte`, `UnpackSubbyte`,
//      `ConvertEf57`, plus `Fill1D` for partial-tile padding). `MakeLoop`
//      hoists `Offset`s out of `Loop`s and collapses contiguous 1D runs (for
//      example `Loop(n, da=8*w, db=8*w, Copy1D(w)) -> Copy1D(n * w)`).
//   2. `OptimizePlan` replaces innermost two-loop transposes with vectorized
//      `Transpose2D`, `Interleave`, `Deinterleave`, or scratch-buffered `Pipe`
//      kernels, and resolves remaining sub-byte / ef57 1D loops so all
//      surviving offsets, strides, and fills are whole bytes.
//   3. `FlattenPlan` lowers the tree into a flat `std::vector<TransposeOp>`.
//
// Each node describes an action relative to the current input pointer `a` and
// output pointer `b`.
struct Plan {
  // Does nothing. Removed by `Make*` everywhere except at the root of an empty
  // chunk.
  struct Noop {};

  // Runs each child plan in `parts` in order on the same `(a, b)` pointers.
  struct Seq {
    std::vector<Plan> parts;
  };

  // Adds `da_bits` bits to `a` and `db_bits` bits to `b`, then executes `body`.
  // Bit units let sub-byte pack/unpack plans share the same nodes before
  // `OptimizePlan`; all offsets surviving to `FlattenPlan` are byte-aligned.
  struct Offset {
    int64_t da_bits;
    int64_t db_bits;
    std::unique_ptr<Plan> body;
  };

  // Executes `body` `count` times (`count >= 1`); iteration `i` runs with `a`
  // shifted by `i * da_bits` bits and `b` shifted by `i * db_bits` bits.
  //
  // Inside a partial tile (e.g. 3 valid rows of an 8-row tile, or 1 valid row
  // of a 2-row tile), `padded_count` holds the full tile trip count (8 or 2;
  // otherwise `padded_count == count`), indicating that iterations
  // `[count, padded_count)` are tile padding slots that an `Interleave` or
  // `Deinterleave` kernel may pad or discard (at most one of input and output
  // is tiled, so `padded_count` belongs unambiguously to that side). After
  // `OptimizePlan`, every loop has `count == padded_count >= 2` and
  // byte-aligned strides.
  struct Loop {
    int64_t count;
    int64_t padded_count;
    int64_t da_bits;
    int64_t db_bits;
    std::unique_ptr<Plan> body;
  };

  // Pipes `step1` into `step2` through a `bytes`-byte temporary buffer carved
  // from scratch memory: runs `step1` from `a` into that buffer, then runs
  // `step2` from that buffer into `b`. When non-zero, `padded_b_bits` records
  // that `b` in `[0, padded_b_bits)` was written with all unused tile-padding
  // slots already filled with the plan's `tile_padding` byte (set by
  // `TryEmitInterleave` and consumed by `DropRedundantFills`).
  struct Pipe {
    int64_t bytes;
    int64_t padded_b_bits = 0;
    std::unique_ptr<Plan> step1;
    std::unique_ptr<Plan> step2;
  };

  // Transposes a `[b_elems, a_elems]` tile of `elem_size`-byte elements in `a`
  // (row stride `lda` bytes, contiguous along `a_elems`) into `[a_elems,
  // b_elems]` in `b` (row stride `ldb` bytes, contiguous along `b_elems`).
  // `inner_block_elems` is the SIMD microkernel block size (1 for scalar).
  struct Transpose2D {
    int elem_size;
    int inner_block_elems;
    int a_elems;
    int b_elems;
    int64_t lda;
    int64_t ldb;
  };

  // Merges `k` rows of `a_elems` elements of width `elem_bits` bits
  // (`elem_bits` in {1, 2, 4, 8, 16, 32, 64, 128}) in `a` (`lda` bytes apart)
  // element by element into one contiguous run of `k * a_elems` elements in
  // `b`, i.e., `b[k * i + j] = a[j][i]`.
  struct Interleave {
    int elem_bits;
    int k;
    int a_elems;
    int64_t lda;
  };

  // Splits one contiguous run of `k * b_elems` elements of width `elem_bits`
  // bits (`elem_bits` in {1, 2, 4, 8, 16, 32, 64, 128}) in `a` into `k` rows
  // of `b_elems` elements in `b` (`ldb` bytes apart), i.e.,
  // `b[j][i] = a[k * i + j]`.
  struct Deinterleave {
    int elem_bits;
    int k;
    int b_elems;
    int64_t ldb;
  };

  // Copies `bytes` contiguous bytes from `a` to `b`.
  struct Copy1D {
    int64_t bytes;
  };

  // Fills `bits` contiguous bits (byte-aligned after `OptimizePlan`) at `b`
  // with byte `value`.
  struct Fill1D {
    int64_t bits;
    uint8_t value;
  };

  // Packs `elems` 1-byte elements from `a` into `bits_per_element`-bit packed
  // values at `b`.
  struct PackSubbyte {
    int bits_per_element;
    int64_t elems;
  };

  // Unpacks `elems` `bits_per_element`-bit packed values from `a` into `elems`
  // zero-extended 1-byte elements at `b`.
  struct UnpackSubbyte {
    int bits_per_element;
    int64_t elems;
  };

  // Converts between `floats / 2` contiguous `double` values and `floats`
  // contiguous TPU ef57 `float` values (`double -> ef57` when `!to_f64`,
  // `ef57 -> double` when `to_f64`). `BuildChunkPlan` emits `floats = 1`
  // (one half of a float pair, mirroring `PackSubbyte` / `UnpackSubbyte`);
  // `OptimizePlan` pairs iterations so `floats` is even before `FlattenPlan`.
  struct ConvertEf57 {
    int64_t floats;
    bool to_f64;
  };

  std::variant<Noop, Seq, Offset, Loop, Pipe, Transpose2D, Interleave,
               Deinterleave, Copy1D, Fill1D, PackSubbyte, UnpackSubbyte,
               ConvertEf57>
      node;

  bool IsNoop() const { return std::holds_alternative<Noop>(node); }

  // Appends a human-readable indented tree representation of `*this` to `*out`.
  void Format(int indent, std::string* out) const;

  static Plan MakeNoop();
  static Plan MakeSeq(std::vector<Plan> parts);
  static Plan MakeSeq(Plan first, Plan second);
  static Plan MakeOffset(int64_t da_bits, int64_t db_bits, Plan body);
  static Plan MakeLoop(int64_t count, int64_t da_bits, int64_t db_bits,
                       Plan body,
                       std::optional<int64_t> padded_count = std::nullopt);
  static Plan MakePipe(int64_t bytes, Plan step1, Plan step2,
                       int64_t padded_b_bits = 0);
  // Decomposes tiles into full power-of-two SIMD blocks (halving
  // `inner_block_elems` down to 16-byte rows and `bs >= 4` for smaller or
  // remainder tiles) plus scalar remainder strips so every `Transpose2D` leaf
  // carries its resolved block size and maps 1-to-1 to a single `TransposeOp`.
  static Plan MakeTranspose2D(int elem_size, int inner_block_elems, int a_elems,
                              int b_elems, int64_t lda, int64_t ldb);
  static Plan MakeInterleave(int elem_bits, int k, int a_elems, int64_t lda);
  static Plan MakeDeinterleave(int elem_bits, int k, int b_elems, int64_t ldb);
  static Plan MakeCopy1D(int64_t bytes);
  static Plan MakeFill1D(int64_t bits, uint8_t value);
  static Plan MakePackSubbyte(int bits_per_element, int64_t elems);
  static Plan MakeUnpackSubbyte(int bits_per_element, int64_t elems);
  static Plan MakeConvertEf57(int64_t floats, bool to_f64);
};

Plan Plan::MakeNoop() {
  return Plan{Noop{}};
}

Plan Plan::MakeSeq(std::vector<Plan> parts) {
  std::vector<Plan> non_empty;
  non_empty.reserve(parts.size());
  for (Plan& p : parts) {
    if (p.IsNoop()) {
      continue;
    }
    if (auto* sub = std::get_if<Seq>(&p.node)) {
      for (Plan& sp : sub->parts) {
        non_empty.push_back(std::move(sp));
      }
    } else {
      non_empty.push_back(std::move(p));
    }
  }
  if (non_empty.empty()) {
    return MakeNoop();
  }
  if (non_empty.size() == 1) {
    return std::move(non_empty[0]);
  }
  return Plan{Seq{std::move(non_empty)}};
}

Plan Plan::MakeSeq(Plan first, Plan second) {
  std::vector<Plan> parts;
  parts.reserve(2);
  parts.push_back(std::move(first));
  parts.push_back(std::move(second));
  return MakeSeq(std::move(parts));
}

Plan Plan::MakeOffset(int64_t da_bits, int64_t db_bits, Plan body) {
  if (body.IsNoop()) {
    return body;
  }
  if (auto* inner = std::get_if<Offset>(&body.node)) {
    da_bits += inner->da_bits;
    db_bits += inner->db_bits;
    std::unique_ptr<Plan> inner_body = std::move(inner->body);
    body = std::move(*inner_body);
  }
  if (da_bits == 0 && db_bits == 0) {
    return body;
  }
  return Plan{
      Offset{da_bits, db_bits, std::make_unique<Plan>(std::move(body))}};
}

Plan Plan::MakeLoop(int64_t count, int64_t da_bits, int64_t db_bits, Plan body,
                    std::optional<int64_t> padded_count) {
  if (count <= 0 || body.IsNoop()) {
    return MakeNoop();
  }
  int64_t padded = padded_count.value_or(count);
  DCHECK_GE(padded, count);
  if (count == 1 && padded == 1) {
    return body;
  }
  // Simplify `Loop(n, Offset(o, p))` -> `Offset(o, Loop(n, p))` so a constant
  // pointer shift runs once outside the loop and never blocks loop fusion.
  if (auto* off = std::get_if<Offset>(&body.node)) {
    const int64_t oda = off->da_bits;
    const int64_t odb = off->db_bits;
    std::unique_ptr<Plan> off_body = std::move(off->body);
    return MakeOffset(
        oda, odb,
        MakeLoop(count, da_bits, db_bits, std::move(*off_body), padded));
  }
  // Simplify `Loop(n, m*da, m*db, Loop(m, da, db, p))` -> `Loop(n*m, da, db,
  // p)`.
  if (auto* inner = std::get_if<Loop>(&body.node);
      inner != nullptr && count == padded &&
      inner->count == inner->padded_count &&
      da_bits == inner->count * inner->da_bits &&
      db_bits == inner->count * inner->db_bits) {
    count *= inner->count;
    padded = count;
    da_bits = inner->da_bits;
    db_bits = inner->db_bits;
    std::unique_ptr<Plan> inner_body = std::move(inner->body);
    body = std::move(*inner_body);
  }
  // Fold a loop whose input and output strides match a 1D leaf's width into a
  // single `count`-times-wider leaf (coalescing contiguous copy, fill,
  // pack/unpack, and ef57 rows).
  if (const auto* f = std::get_if<Fill1D>(&body.node)) {
    da_bits = 0;
    if (count > 1 && db_bits == f->bits) {
      return MakeFill1D(count * f->bits, f->value);
    }
  } else if (count > 1) {
    if (const auto* c = std::get_if<Copy1D>(&body.node);
        c != nullptr && da_bits == c->bytes * 8 && db_bits == c->bytes * 8) {
      return MakeCopy1D(count * c->bytes);
    }
    if (const auto* p = std::get_if<PackSubbyte>(&body.node);
        p != nullptr && da_bits == p->elems * 8 &&
        db_bits == p->elems * p->bits_per_element) {
      return MakePackSubbyte(p->bits_per_element, count * p->elems);
    }
    if (const auto* u = std::get_if<UnpackSubbyte>(&body.node);
        u != nullptr && da_bits == u->elems * u->bits_per_element &&
        db_bits == u->elems * 8) {
      return MakeUnpackSubbyte(u->bits_per_element, count * u->elems);
    }
    if (const auto* e = std::get_if<ConvertEf57>(&body.node);
        e != nullptr && da_bits == e->floats * 32 &&
        db_bits == e->floats * 32 && (count * e->floats) % 2 == 0) {
      return MakeConvertEf57(count * e->floats, e->to_f64);
    }
  }
  return Plan{Loop{count, padded, da_bits, db_bits,
                   std::make_unique<Plan>(std::move(body))}};
}

Plan Plan::MakePipe(int64_t bytes, Plan step1, Plan step2,
                    int64_t padded_b_bits) {
  if (bytes <= 0 || step1.IsNoop() || step2.IsNoop()) {
    DCHECK_EQ(step1.IsNoop(), step2.IsNoop());
    return MakeNoop();
  }
  return Plan{Pipe{bytes, padded_b_bits,
                   std::make_unique<Plan>(std::move(step1)),
                   std::make_unique<Plan>(std::move(step2))}};
}

// Returns true if a tile or remainder strip may use a `bs x bs` SIMD kernel
// given a plan's primary `inner_block_elems` and `elem_size`.
// Secondary (halved) remainder blocks require at least 4 elements and 16 byte
// rows so the extra kernel pass beats a single scalar loop.
constexpr bool IsSupportedSimdBlockSize(int bs, int inner_block_elems,
                                        int elem_size) {
  return bs > 1 &&
         (bs == inner_block_elems || (bs >= 4 && bs * elem_size >= 16));
}

Plan Plan::MakeTranspose2D(int elem_size, int inner_block_elems, int a_elems,
                           int b_elems, int64_t lda, int64_t ldb) {
  if (a_elems <= 0 || b_elems <= 0) {
    return MakeNoop();
  }
  if (inner_block_elems > 1) {
    int bs = inner_block_elems;
    while (bs > 1 && (a_elems < bs || b_elems < bs)) {
      bs /= 2;
    }
    if (IsSupportedSimdBlockSize(bs, inner_block_elems, elem_size)) {
      if (a_elems % bs != 0 || b_elems % bs != 0) {
        const int done_a = (a_elems / bs) * bs;
        const int done_b = (b_elems / bs) * bs;
        std::vector<Plan> pieces;
        pieces.reserve(3);
        pieces.push_back(
            Plan{Transpose2D{elem_size, bs, done_a, done_b, lda, ldb}});
        pieces.push_back(
            MakeOffset(done_b * lda * 8, int64_t{done_b} * elem_size * 8,
                       MakeTranspose2D(elem_size, inner_block_elems, done_a,
                                       b_elems - done_b, lda, ldb)));
        pieces.push_back(
            MakeOffset(int64_t{done_a} * elem_size * 8, done_a * ldb * 8,
                       MakeTranspose2D(elem_size, inner_block_elems,
                                       a_elems - done_a, b_elems, lda, ldb)));
        return MakeSeq(std::move(pieces));
      }
      return Plan{Transpose2D{elem_size, bs, a_elems, b_elems, lda, ldb}};
    }
  }
  return Plan{Transpose2D{elem_size, /*inner_block_elems=*/1, a_elems, b_elems,
                          lda, ldb}};
}

Plan Plan::MakeInterleave(int elem_bits, int k, int a_elems, int64_t lda) {
  if (a_elems <= 0 || k <= 0) {
    return MakeNoop();
  }
  return Plan{Interleave{elem_bits, k, a_elems, lda}};
}

Plan Plan::MakeDeinterleave(int elem_bits, int k, int b_elems, int64_t ldb) {
  if (b_elems <= 0 || k <= 0) {
    return MakeNoop();
  }
  return Plan{Deinterleave{elem_bits, k, b_elems, ldb}};
}

Plan Plan::MakeCopy1D(int64_t bytes) {
  if (bytes <= 0) {
    return MakeNoop();
  }
  return Plan{Copy1D{bytes}};
}

Plan Plan::MakeFill1D(int64_t bits, uint8_t value) {
  if (bits <= 0) {
    return MakeNoop();
  }
  return Plan{Fill1D{bits, value}};
}

Plan Plan::MakePackSubbyte(int bits_per_element, int64_t elems) {
  if (elems <= 0) {
    return MakeNoop();
  }
  return Plan{PackSubbyte{bits_per_element, elems}};
}

Plan Plan::MakeUnpackSubbyte(int bits_per_element, int64_t elems) {
  if (elems <= 0) {
    return MakeNoop();
  }
  return Plan{UnpackSubbyte{bits_per_element, elems}};
}

Plan Plan::MakeConvertEf57(int64_t floats, bool to_f64) {
  if (floats <= 0) {
    return MakeNoop();
  }
  return Plan{ConvertEf57{floats, to_f64}};
}

void Plan::Format(int indent, std::string* out) const {
  auto pad = [&](int n) { out->append(n, ' '); };
  std::visit(
      [&]<typename NodeT>(const NodeT& node) {
        if constexpr (std::is_same_v<NodeT, Plan::Noop>) {
          pad(indent);
          absl::StrAppend(out, "Noop");
        } else if constexpr (std::is_same_v<NodeT, Plan::Seq>) {
          pad(indent);
          absl::StrAppend(out, "Seq(\n");
          for (size_t i = 0; i < node.parts.size(); ++i) {
            if (i > 0) {
              absl::StrAppend(out, ",\n");
            }
            node.parts[i].Format(indent + 2, out);
          }
          absl::StrAppend(out, ")");
        } else if constexpr (std::is_same_v<NodeT, Plan::Offset>) {
          pad(indent);
          absl::StrAppendFormat(out, "Offset(da=%db, db=%db,\n", node.da_bits,
                                node.db_bits);
          node.body->Format(indent + 2, out);
          absl::StrAppend(out, ")");
        } else if constexpr (std::is_same_v<NodeT, Plan::Loop>) {
          pad(indent);
          if (node.padded_count != node.count) {
            absl::StrAppendFormat(
                out, "Loop(count=%d, padded=%d, da=%db, db=%db,\n", node.count,
                node.padded_count, node.da_bits, node.db_bits);
          } else {
            absl::StrAppendFormat(out, "Loop(count=%d, da=%db, db=%db,\n",
                                  node.count, node.da_bits, node.db_bits);
          }
          node.body->Format(indent + 2, out);
          absl::StrAppend(out, ")");
        } else if constexpr (std::is_same_v<NodeT, Plan::Pipe>) {
          pad(indent);
          if (node.padded_b_bits > 0) {
            absl::StrAppendFormat(out, "Pipe(bytes=%d, padded_b=%db,\n",
                                  node.bytes, node.padded_b_bits);
          } else {
            absl::StrAppendFormat(out, "Pipe(bytes=%d,\n", node.bytes);
          }
          node.step1->Format(indent + 2, out);
          absl::StrAppend(out, ",\n");
          node.step2->Format(indent + 2, out);
          absl::StrAppend(out, ")");
        } else if constexpr (std::is_same_v<NodeT, Plan::Copy1D>) {
          pad(indent);
          absl::StrAppendFormat(out, "Copy1D(bytes=%d)", node.bytes);
        } else if constexpr (std::is_same_v<NodeT, Plan::Fill1D>) {
          pad(indent);
          absl::StrAppendFormat(out, "Fill1D(bits=%d, value=0x%02x)", node.bits,
                                node.value);
        } else if constexpr (std::is_same_v<NodeT, Plan::PackSubbyte>) {
          pad(indent);
          absl::StrAppendFormat(out, "PackSubbyte<%d>(elems=%d)",
                                node.bits_per_element, node.elems);
        } else if constexpr (std::is_same_v<NodeT, Plan::UnpackSubbyte>) {
          pad(indent);
          absl::StrAppendFormat(out, "UnpackSubbyte<%d>(elems=%d)",
                                node.bits_per_element, node.elems);
        } else if constexpr (std::is_same_v<NodeT, Plan::ConvertEf57>) {
          pad(indent);
          absl::StrAppendFormat(
              out, "%s(floats=%d)",
              node.to_f64 ? "ConvertEf57ToF64" : "ConvertF64ToEf57",
              node.floats);
        } else if constexpr (std::is_same_v<NodeT, Plan::Interleave>) {
          pad(indent);
          absl::StrAppendFormat(
              out, "Interleave<elem_bits=%d,K=%d>(a_elems=%d, lda=%d)",
              node.elem_bits, node.k, node.a_elems, node.lda);
        } else if constexpr (std::is_same_v<NodeT, Plan::Deinterleave>) {
          pad(indent);
          absl::StrAppendFormat(
              out, "Deinterleave<elem_bits=%d,K=%d>(b_elems=%d, ldb=%d)",
              node.elem_bits, node.k, node.b_elems, node.ldb);
        } else {
          static_assert(std::is_same_v<NodeT, Plan::Transpose2D>);
          pad(indent);
          absl::StrAppendFormat(
              out,
              "Transpose2D<elem_size=%d,bs=%d>(a_elems=%d, b_elems=%d, lda=%d, "
              "ldb=%d)",
              node.elem_size, node.inner_block_elems, node.a_elems,
              node.b_elems, node.lda, node.ldb);
        }
      },
      node);
}

// Picks the execution function for a `Plan::Transpose2D` leaf whose
// `inner_block_elems` has already been resolved by `Plan::MakeTranspose2D`
// (`1` for scalar, or the SIMD microkernel block size dividing both `a_elems`
// and `b_elems`).
TransposeOp::Fn SelectTranspose2DOp(int elem_size, int inner_block_elems,
                                    int a_elems, int b_elems) {
  if (inner_block_elems <= 1) {
    return GetScalarTranspose2DOp(elem_size);
  }
  DCHECK_EQ(a_elems % inner_block_elems, 0);
  DCHECK_EQ(b_elems % inner_block_elems, 0);
  TransposeOp::Fn fn = GetTransposeMacroKernelOp(elem_size, inner_block_elems);
  CHECK(fn != nullptr) << "Invalid block size " << inner_block_elems
                       << " for elem_size=" << elem_size;
  return fn;
}

// Returns the `OpPackSubbyteHwy` specialization for `bits_per_element` (1, 2,
// or 4 bits per element).
TransposeOp::Fn SelectPackSubbyteOp(int bits_per_element) {
  switch (bits_per_element) {
    case 1:
      return GetPackSubbyteOp<1>();
    case 2:
      return GetPackSubbyteOp<2>();
    case 4:
      return GetPackSubbyteOp<4>();
    default:
      LOG(FATAL) << "Invalid bits_per_element: " << bits_per_element;
  }
}

// Returns the `OpUnpackSubbyteHwy` specialization for `bits_per_element` (1, 2,
// or 4 bits per element).
TransposeOp::Fn SelectUnpackSubbyteOp(int bits_per_element) {
  switch (bits_per_element) {
    case 1:
      return GetUnpackSubbyteOp<1>();
    case 2:
      return GetUnpackSubbyteOp<2>();
    case 4:
      return GetUnpackSubbyteOp<4>();
    default:
      LOG(FATAL) << "Invalid bits_per_element: " << bits_per_element;
  }
}

struct CopyRowMatch {
  int64_t count = 0;
  int64_t da = 0;
  int64_t db = 0;
  int64_t bytes = 0;
  int64_t tail_bytes = 0;
};

// Matches a 2-part `Seq` representing a row copy with a trailing partial chunk:
//  - `Seq(Loop(n1, da1, db1, Copy1D(bytes)),
//         Offset(n1 * da1, n1 * db1, Copy1D(tail_bytes)))`, or
//  - `Seq(Copy1D(bytes), Offset(da1, db1, Copy1D(tail_bytes)))` (`n1 = 1`).
std::optional<CopyRowMatch> MatchCopySeqRow(const Plan::Seq& seq) {
  if (seq.parts.size() != 2) {
    return std::nullopt;
  }
  const auto* off = std::get_if<Plan::Offset>(&seq.parts[1].node);
  if (off == nullptr) {
    return std::nullopt;
  }
  const auto* tail = std::get_if<Plan::Copy1D>(&off->body->node);
  if (tail == nullptr) {
    return std::nullopt;
  }
  if (const auto* loop = std::get_if<Plan::Loop>(&seq.parts[0].node)) {
    const auto* copy = std::get_if<Plan::Copy1D>(&loop->body->node);
    if (copy != nullptr && off->da_bits == loop->count * loop->da_bits &&
        off->db_bits == loop->count * loop->db_bits) {
      return CopyRowMatch{loop->count, ToBytes(loop->da_bits),
                          ToBytes(loop->db_bits), copy->bytes, tail->bytes};
    }
    return std::nullopt;
  }
  if (const auto* copy = std::get_if<Plan::Copy1D>(&seq.parts[0].node)) {
    return CopyRowMatch{/*count=*/1, ToBytes(off->da_bits),
                        ToBytes(off->db_bits), copy->bytes, tail->bytes};
  }
  return std::nullopt;
}

struct PlanFlattener {
  std::vector<TransposeOp>& ops;

  void EmitPendingLoop(int64_t count, int64_t da, int64_t db) {
    if (count > 1) {
      TransposeOp op;
      op.fn = &OpLoop;
      op.count = count;
      op.da = da;
      op.db = db;
      ops.push_back(op);
    }
  }

  void EmitCopy2D(int64_t count0, int64_t da0, int64_t db0,
                  const CopyRowMatch& inner) {
    TransposeOp outer_op;
    outer_op.fn = &OpCopy2D;
    outer_op.count = count0;
    outer_op.da = da0;
    outer_op.db = db0;
    TransposeOp inner_op;
    inner_op.count = inner.count;
    inner_op.da = inner.da;
    inner_op.db = inner.db;
    inner_op.lda = inner.bytes;
    inner_op.ldb = inner.tail_bytes;
    ops.push_back(outer_op);
    ops.push_back(inner_op);
  }

  // Emits `plan` with an optional pending outer loop `(count, da, db)` from an
  // enclosing `Plan::Loop` (`count == 1` when unlooped). Ops with a built-in
  // loop (all leaves, `Pipe`, and `Copy2D` patterns) absorb it directly; other
  // ops flush an `OpLoop` first. Returns the peak scratch memory in bytes
  // needed by this subtree.
  int64_t Emit(const Plan& plan, int64_t count = 1, int64_t da = 0,
               int64_t db = 0) {
    return std::visit(
        [&]<typename NodeT>(const NodeT& node) -> int64_t {
          if constexpr (std::is_same_v<NodeT, Plan::Noop>) {
            return 0;
          } else if constexpr (std::is_same_v<NodeT, Plan::Transpose2D>) {
            DCHECK_LE(node.a_elems, std::numeric_limits<uint16_t>::max());
            DCHECK_LE(node.b_elems, std::numeric_limits<uint16_t>::max());
            TransposeOp op;
            op.fn = SelectTranspose2DOp(node.elem_size, node.inner_block_elems,
                                        node.a_elems, node.b_elems);
            op.count = count;
            op.da = da;
            op.db = db;
            op.lda = node.lda;
            op.ldb = node.ldb;
            op.a_elems = static_cast<uint16_t>(node.a_elems);
            op.b_elems = static_cast<uint16_t>(node.b_elems);
            ops.push_back(op);
            return 0;
          } else if constexpr (std::is_same_v<NodeT, Plan::Interleave>) {
            DCHECK_LE(node.a_elems, std::numeric_limits<uint16_t>::max());
            DCHECK_LE(node.k, std::numeric_limits<uint16_t>::max());
            TransposeOp::Fn fn = GetInterleaveOp(node.elem_bits, node.k);
            CHECK(fn != nullptr)
                << "Unsupported interleave kernel: elem_bits=" << node.elem_bits
                << " k=" << node.k;
            TransposeOp op;
            op.fn = fn;
            op.count = count;
            op.da = da;
            op.db = db;
            op.lda = node.lda;
            op.ldb = int64_t{node.k} * node.elem_bits / 8;
            op.a_elems = static_cast<uint16_t>(node.a_elems);
            op.b_elems = static_cast<uint16_t>(node.k);
            ops.push_back(op);
            return 0;
          } else if constexpr (std::is_same_v<NodeT, Plan::Deinterleave>) {
            DCHECK_LE(node.k, std::numeric_limits<uint16_t>::max());
            DCHECK_LE(node.b_elems, std::numeric_limits<uint16_t>::max());
            TransposeOp::Fn fn = GetDeinterleaveOp(node.elem_bits, node.k);
            CHECK(fn != nullptr)
                << "Unsupported deinterleave kernel: "
                << "elem_bits=" << node.elem_bits << " k=" << node.k;
            TransposeOp op;
            op.fn = fn;
            op.count = count;
            op.da = da;
            op.db = db;
            op.lda = int64_t{node.k} * node.elem_bits / 8;
            op.ldb = node.ldb;
            op.a_elems = static_cast<uint16_t>(node.k);
            op.b_elems = static_cast<uint16_t>(node.b_elems);
            ops.push_back(op);
            return 0;
          } else if constexpr (std::is_same_v<NodeT, Plan::Copy1D>) {
            TransposeOp op;
            op.fn = &OpCopy;
            op.count = count;
            op.da = da;
            op.db = db;
            op.lda = node.bytes;
            ops.push_back(op);
            return 0;
          } else if constexpr (std::is_same_v<NodeT, Plan::Fill1D>) {
            TransposeOp op;
            op.fn = &OpFill;
            op.count = count;
            op.db = db;
            op.lda = ToBytes(node.bits);
            op.a_elems = node.value;
            ops.push_back(op);
            return 0;
          } else if constexpr (std::is_same_v<NodeT, Plan::PackSubbyte>) {
            TransposeOp op;
            op.fn = SelectPackSubbyteOp(node.bits_per_element);
            op.count = count;
            op.da = da;
            op.db = db;
            op.lda = node.elems;
            ops.push_back(op);
            return 0;
          } else if constexpr (std::is_same_v<NodeT, Plan::UnpackSubbyte>) {
            TransposeOp op;
            op.fn = SelectUnpackSubbyteOp(node.bits_per_element);
            op.count = count;
            op.da = da;
            op.db = db;
            op.lda = node.elems;
            ops.push_back(op);
            return 0;
          } else if constexpr (std::is_same_v<NodeT, Plan::ConvertEf57>) {
            CHECK_GT(node.floats, 0);
            CHECK_EQ(node.floats % 2, 0);
            TransposeOp op;
            op.fn =
                node.to_f64 ? GetConvertEf57ToF64Op() : GetConvertF64ToEf57Op();
            op.count = count;
            op.da = da;
            op.db = db;
            op.lda = node.floats / 2;
            ops.push_back(op);
            return 0;
          } else if constexpr (std::is_same_v<NodeT, Plan::Pipe>) {
            DCHECK(!node.step1->IsNoop() && !node.step2->IsNoop());
            const int64_t aligned_bytes = RoundUpTo<int64_t>(node.bytes, 64);
            const size_t idx = ops.size();
            TransposeOp op;
            op.fn = &OpPipe;
            op.count = count;
            op.da = da;
            op.db = db;
            op.lda = aligned_bytes;
            ops.push_back(op);
            const int64_t t1 = Emit(*node.step1);
            const size_t right_off = ops.size() - idx;
            DCHECK_LE(right_off, std::numeric_limits<uint32_t>::max());
            ops[idx].right_off = static_cast<uint32_t>(right_off);
            const int64_t t2 = Emit(*node.step2);
            return aligned_bytes + std::max(t1, t2);
          } else if constexpr (std::is_same_v<NodeT, Plan::Seq>) {
            if (std::optional<CopyRowMatch> row = MatchCopySeqRow(node)) {
              EmitCopy2D(count, da, db, *row);
              return 0;
            }
            EmitPendingLoop(count, da, db);
            DCHECK_GE(node.parts.size(), 2);
            // Emit binary OpSeq nodes right-associatively so OpSeq tail-calls
            // down the chain in O(1) stack space.
            int64_t max_temp = 0;
            for (size_t i = 0; i + 1 < node.parts.size(); ++i) {
              const size_t seq_idx = ops.size();
              TransposeOp op;
              op.fn = &OpSeq;
              ops.push_back(op);
              max_temp = std::max(max_temp, Emit(node.parts[i]));
              const size_t right_off = ops.size() - seq_idx;
              DCHECK_LE(right_off, std::numeric_limits<uint32_t>::max());
              ops[seq_idx].right_off = static_cast<uint32_t>(right_off);
            }
            return std::max(max_temp, Emit(node.parts.back()));
          } else if constexpr (std::is_same_v<NodeT, Plan::Offset>) {
            EmitPendingLoop(count, da, db);
            TransposeOp op;
            op.fn = &OpOffset;
            op.da = ToBytes(node.da_bits);
            op.db = ToBytes(node.db_bits);
            ops.push_back(op);
            return Emit(*node.body);
          } else {
            static_assert(std::is_same_v<NodeT, Plan::Loop>);
            CHECK_GE(node.count, 2);
            CHECK_EQ(node.count, node.padded_count);
            const int64_t lda = ToBytes(node.da_bits);
            const int64_t ldb = ToBytes(node.db_bits);
            if (count > 1) {
              if (const auto* copy =
                      std::get_if<Plan::Copy1D>(&node.body->node)) {
                EmitCopy2D(count, da, db,
                           CopyRowMatch{node.count, lda, ldb, copy->bytes,
                                        /*tail_bytes=*/0});
                return 0;
              }
              EmitPendingLoop(count, da, db);
            }
            return Emit(*node.body, node.count, lda, ldb);
          }
        },
        plan.node);
  }
};

// Returns true if `plan` contains any `ConvertEf57` leaf with an odd float
// count.
bool HasUnpairedEf57(const Plan& plan) {
  return std::visit(
      [&](const auto& node) -> bool {
        using NodeT = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<NodeT, Plan::ConvertEf57>) {
          return node.floats % 2 != 0;
        } else if constexpr (std::is_same_v<NodeT, Plan::Loop>) {
          return HasUnpairedEf57(*node.body);
        } else if constexpr (std::is_same_v<NodeT, Plan::Offset>) {
          return HasUnpairedEf57(*node.body);
        } else if constexpr (std::is_same_v<NodeT, Plan::Seq>) {
          return absl::c_any_of(node.parts, HasUnpairedEf57);
        } else if constexpr (std::is_same_v<NodeT, Plan::Pipe>) {
          return HasUnpairedEf57(*node.step1) || HasUnpairedEf57(*node.step2);
        } else {
          return false;
        }
      },
      plan.node);
}

// Appends a flattened depth-first encoding of `plan` into `ops`, binding each
// leaf node to its concrete execution function (fusing immediately enclosing
// `Loop` nodes into leaves, `Pipe`, and 2D `Copy1D` patterns with optional
// trailing partial tiles), and returns the peak scratch memory in bytes needed
// to execute `plan` (with each `Pipe` reservation rounded up to 64 bytes to
// keep nested scratch pointers cache-line aligned).
int64_t FlattenPlan(const Plan& plan, std::vector<TransposeOp>& ops) {
  PlanFlattener flattener{ops};
  return flattener.Emit(plan);
}

// Splits a 1D range of `count` elements into full `block`-element iterations
// (`block_da_bits`, `block_db_bits` strides per block) plus any remainder.
template <typename BuildFn>
Plan Tile1D(int64_t count, int64_t block, int64_t block_da_bits,
            int64_t block_db_bits, BuildFn build) {
  DCHECK_GE(block, 1);
  const int64_t full = count / block;
  const int64_t rem = count % block;
  Plan p = (full > 0) ? Plan::MakeLoop(full, block_da_bits, block_db_bits,
                                       build(static_cast<int>(block)))
                      : Plan::MakeNoop();
  if (rem > 0) {
    p = Plan::MakeSeq(
        std::move(p),
        Plan::MakeOffset(full * block_da_bits, full * block_db_bits,
                         build(static_cast<int>(rem))));
  }
  return p;
}

constexpr int kMaxInterleaveBlockBytes = 32;
constexpr int64_t kMaxPartialStripScratchBytes = 2048;
constexpr int kSubbyteWordBits = sizeof(uint32_t) * 8;

// Counts and strides of a `Plan::Loop` without its `body`.
struct LoopSpec {
  int64_t count;
  int64_t padded_count;
  int64_t da_bits;
  int64_t db_bits;
};

LoopSpec SpecOf(const Plan::Loop& l) {
  return LoopSpec{l.count, l.padded_count, l.da_bits, l.db_bits};
}

Plan WrapLoop(const LoopSpec& s, Plan body) {
  return Plan::MakeLoop(s.count, s.da_bits, s.db_bits, std::move(body),
                        s.padded_count);
}

// The two loops of a 2D matrix transpose `[b.count, a.count] -> [a.count,
// b.count]`: `a` walks contiguous elements in input A (row stride `a.db_bits`
// in B), `b` walks contiguous elements in output B (row stride `b.da_bits` in
// A), and `a_outer` records whether `a` was the outer loop before lowering.
struct TransposeAxes {
  LoopSpec a;
  LoopSpec b;
  bool a_outer;
};

// ---- Blocking / strip-mining helpers used when emitting transpose kernels
// ----

// Chooses the SIMD microkernel width `inner_bs` and L1-sized macro-block
// dimensions `(a_block, b_block)` (up to `kMaxOuterBlockSizeBytes` per side,
// multiples of `inner_bs`, rounded up to `a_align`/`b_align` so sub-byte tiles
// stay byte-aligned and ef57 tiles stay double-aligned) for a `[b_count,
// a_count] -> [a_count, b_count]` transpose of `elem_bytes`-byte elements.
std::tuple<int, int64_t, int64_t> ChooseTransposeTileSizes(int elem_bytes,
                                                           int64_t a_count,
                                                           int64_t b_count,
                                                           int64_t a_align,
                                                           int64_t b_align) {
  const int max_outer = std::max<int>(1, kMaxOuterBlockSizeBytes / elem_bytes);
  int inner_bs = std::min<int>(
      max_outer, GetMaxTransposeInnerBlockSizeBytes(elem_bytes) / elem_bytes);
  while (inner_bs > 1 && inner_bs > std::min(a_count, b_count)) {
    inner_bs /= 2;
  }
  inner_bs = std::max(inner_bs, 1);
  auto pick_block = [&](int64_t n, int64_t align) {
    const int64_t outer = std::max<int64_t>(
        1, FloorOfRatio<int64_t>(std::min<int64_t>(max_outer, n), inner_bs));
    return RoundUpTo<int64_t>(inner_bs * outer, align);
  };
  return {inner_bs, pick_block(a_count, a_align), pick_block(b_count, b_align)};
}

// Tiles a `[b.count, a.count] -> [a.count, b.count]` transpose of
// `kernel_elem_bytes`-byte elements using `ChooseTransposeTileSizes`, calling
// `build_tile(simd_block_elems, a_elems, b_elems)` for each tile and preserving
// the `a_outer` loop order.
template <typename BuildTileFn>
Plan TileTranspose(int kernel_elem_bytes, const TransposeAxes& axes,
                   int64_t a_align, int64_t b_align, BuildTileFn build_tile) {
  const auto [inner_bs, a_blk, b_blk] = ChooseTransposeTileSizes(
      kernel_elem_bytes, axes.a.count, axes.b.count, a_align, b_align);
  if (axes.a_outer) {
    return Tile1D(axes.a.count, a_blk, a_blk * axes.a.da_bits,
                  a_blk * axes.a.db_bits, [&](int a_elems) {
                    return Tile1D(axes.b.count, b_blk, b_blk * axes.b.da_bits,
                                  b_blk * axes.b.db_bits, [&](int b_elems) {
                                    return build_tile(inner_bs, a_elems,
                                                      b_elems);
                                  });
                  });
  }
  return Tile1D(axes.b.count, b_blk, b_blk * axes.b.da_bits,
                b_blk * axes.b.db_bits, [&](int b_elems) {
                  return Tile1D(axes.a.count, a_blk, a_blk * axes.a.da_bits,
                                a_blk * axes.a.db_bits, [&](int a_elems) {
                                  return build_tile(inner_bs, a_elems, b_elems);
                                });
                });
}

int64_t MaxInterleaveStrip(int elem_bytes) {
  const int max_outer = std::max<int>(1, kMaxOuterBlockSizeBytes / elem_bytes);
  const int max_inner_bytes = GetMaxTransposeInnerBlockSizeBytes(elem_bytes);
  return int64_t{std::min(max_inner_bytes, kMaxInterleaveBlockBytes) /
                 elem_bytes} *
         max_outer;
}

constexpr bool CanUseInterleaveKernel(bool is_deinterleave, int elem_bits,
                                      int64_t k, int64_t elems,
                                      int64_t padded) {
  if (elem_bits < 8) {
    return k * elem_bits == kSubbyteWordBits;
  }
  const int elem_bytes = elem_bits / 8;
  const bool faster = is_deinterleave
                          ? DeinterleaveKernelIsFaster(elem_bytes, k)
                          : InterleaveKernelIsFaster(elem_bytes, k);
  return faster && padded >= 8 && elems * elem_bytes >= 8;
}

Plan MakeInterleaveStrip(int elem_bits, int elem_size, int k, int a_elems,
                         int b_elems, int64_t b_da_bits,
                         std::optional<uint8_t> tile_padding) {
  if (b_elems == k) {
    return Plan::MakeInterleave(elem_bits, k, a_elems, ToBytes(b_da_bits));
  }
  const int64_t row_bytes = int64_t{a_elems} * elem_size;
  const int64_t row_bits = row_bytes * 8;
  Plan gather = Plan::MakeSeq(
      Plan::MakeLoop(b_elems, b_da_bits, row_bits, Plan::MakeCopy1D(row_bytes)),
      Plan::MakeOffset(0, int64_t{b_elems} * row_bits,
                       Plan::MakeFill1D(int64_t{k - b_elems} * row_bits,
                                        tile_padding.value_or(0))));
  return Plan::MakePipe(
      int64_t{k} * row_bytes, std::move(gather),
      Plan::MakeInterleave(elem_bits, k, a_elems, row_bytes),
      tile_padding.has_value() ? int64_t{a_elems} * k * elem_bits : 0);
}

Plan MakeDeinterleaveStrip(int elem_bits, int elem_size, int k, int a_elems,
                           int b_elems, int64_t a_db_bits) {
  if (a_elems == k) {
    return Plan::MakeDeinterleave(elem_bits, k, b_elems, ToBytes(a_db_bits));
  }
  const int64_t row_bytes = int64_t{b_elems} * elem_size;
  return Plan::MakePipe(
      int64_t{k} * row_bytes,
      Plan::MakeDeinterleave(elem_bits, k, b_elems, row_bytes),
      Plan::MakeLoop(a_elems, row_bytes * 8, a_db_bits,
                     Plan::MakeCopy1D(row_bytes)));
}

// If `axes` is a `k`-way interleave where `Interleave<elem_bits, k>` beats
// `Transpose2D` (`a` steps in B by `k` elements, `a.db_bits == k * dst_bits`,
// and `b` supplies the `k` rows or `< k` valid rows of a `k`-row output tile),
// emits the strip-mined interleave plan; otherwise returns `std::nullopt`.
//
// On a partial output tile (`b.count < k`), gathers the `b.count` valid rows
// plus `k - b.count` rows of `*tile_padding` into a <= 2 KiB scratch buffer
// before interleaving (or falls back to scalar `Transpose2D` when unpadded).
std::optional<Plan> TryEmitInterleave(int elem_bits, int elem_size,
                                      int64_t dst_bits,
                                      const TransposeAxes& axes,
                                      bool b_is_tiled,
                                      std::optional<uint8_t> tile_padding) {
  if (axes.a.db_bits <= 0 || axes.a.db_bits % dst_bits != 0) {
    return std::nullopt;
  }
  const int64_t k64 = axes.a.db_bits / dst_bits;
  if (axes.b.count != k64 &&
      !(b_is_tiled && axes.b.count < k64 && axes.b.padded_count == k64)) {
    return std::nullopt;
  }
  if (!CanUseInterleaveKernel(/*is_deinterleave=*/false, elem_bits, k64,
                              axes.a.count, axes.a.padded_count)) {
    return std::nullopt;
  }
  const int k = static_cast<int>(k64);
  const int b_elems = static_cast<int>(axes.b.count);
  const int64_t lda = ToBytes(axes.b.da_bits);
  const int64_t strip = std::min(axes.a.count, MaxInterleaveStrip(elem_size));
  return Tile1D(
      axes.a.count, strip, strip * elem_size * 8, strip * axes.a.db_bits,
      [&](int a_elems) -> Plan {
        if (b_elems == k) {
          return Plan::MakeInterleave(elem_bits, k, a_elems, lda);
        }
        if (elem_bits >= 8 && !tile_padding.has_value()) {
          return Plan::MakeTranspose2D(elem_size, /*inner_block_elems=*/1,
                                       a_elems, b_elems, lda,
                                       ToBytes(axes.a.db_bits));
        }
        const int64_t max_cols = std::min<int64_t>(
            a_elems, kMaxPartialStripScratchBytes / (int64_t{k} * elem_size));
        return Tile1D(a_elems, max_cols, max_cols * elem_size * 8,
                      max_cols * axes.a.db_bits, [&](int cols) {
                        return MakeInterleaveStrip(
                            elem_bits, elem_size, k, cols, b_elems,
                            axes.b.da_bits, tile_padding);
                      });
      });
}

// Mirror of `TryEmitInterleave`: when `b` steps in A by `k` elements
// (`b.da_bits == k * src_bits`) and `a` consumes the `k` rows (or `< k` valid
// rows of a `k`-row input tile, staged through scratch), emits a strip-mined
// `Deinterleave<elem_bits, k>` plan; otherwise returns `std::nullopt`.
std::optional<Plan> TryEmitDeinterleave(int elem_bits, int elem_size,
                                        int64_t src_bits,
                                        const TransposeAxes& axes,
                                        bool a_is_tiled) {
  if (axes.b.da_bits <= 0 || axes.b.da_bits % src_bits != 0) {
    return std::nullopt;
  }
  const int64_t k64 = axes.b.da_bits / src_bits;
  if (axes.a.count != k64 &&
      !(a_is_tiled && axes.a.count < k64 && axes.a.padded_count == k64)) {
    return std::nullopt;
  }
  if (!CanUseInterleaveKernel(/*is_deinterleave=*/true, elem_bits, k64,
                              axes.b.count, axes.b.padded_count)) {
    return std::nullopt;
  }
  const int k = static_cast<int>(k64);
  const int a_elems = static_cast<int>(axes.a.count);
  const int64_t ldb = ToBytes(axes.a.db_bits);
  const int64_t strip = std::min(axes.b.count, MaxInterleaveStrip(elem_size));
  return Tile1D(
      axes.b.count, strip, strip * axes.b.da_bits, strip * elem_size * 8,
      [&](int b_elems) -> Plan {
        if (a_elems == k) {
          return Plan::MakeDeinterleave(elem_bits, k, b_elems, ldb);
        }
        const int64_t max_cols = std::min<int64_t>(
            b_elems, kMaxPartialStripScratchBytes / (int64_t{k} * elem_size));
        return Tile1D(b_elems, max_cols, max_cols * axes.b.da_bits,
                      max_cols * elem_size * 8, [&](int cols) {
                        return MakeDeinterleaveStrip(elem_bits, elem_size, k,
                                                     a_elems, cols,
                                                     axes.a.db_bits);
                      });
      });
}

// Three-loop two-stage interleave/deinterleave `Loop(c, Loop(a, Loop(b, ...)))`
// (or with `a` and `b` swapped) when one side ends with a small `k`-element
// axis (`k` in {2, 4} forming <= 8-byte words, up to 16-byte words for ef57,
// or `32 / bits` for sub-byte) preceded by a third axis `c` (`c.count >= 8`)
// rather than the other side's stride-1 axis:
//
// 1. `[k, C, A] -> [A, C, k]` (`c.db_bits == k * out_bits`, `a.count >= 8`):
//    interleave `k` rows into `[c_elems, a_elems]` scratch words, then
//    `Transpose2D` those words into B (and symmetrically `Transpose2D` +
//    `Deinterleave` for `[B, C, k] -> [k, C, B]` when `b.count >= 8`). For
//    ef57, `kEf57ToF64` runs `ConvertEf57` on the interleaved scratch words
//    before `Transpose2D`, and `kF64ToEf57` runs `ConvertEf57` on the
//    transposed scratch words before `Deinterleave`:
//      // bf16[2, 16, 16] -> [16, 16, 2]:
//      Loop(16, da=256b, db=32b,
//        Loop(16, da=16b, db=512b, Loop(2, da=4096b, db=16b, Copy1D(2))))
//      -> Pipe(1024, Loop(16, da=256b, db=512b, Interleave<16, 2>(16, 512)),
//                    Transpose2D<4>(a_elems=16, b_elems=16, lda=64, ldb=64))
//
// 2. `[bk, C, ak] -> [ak, C, bk]` when the other inner axis is also small (e.g.
//    RGB `3`) and immediately precedes `c`: `Deinterleave` + `Interleave` along
//    `c` through `[ak, bk, c_elems]` scratch:
//      // u8[4, 64, 3] -> [3, 64, 4]:
//      Loop(64, da=24b, db=32b,
//        Loop(3, da=8b, db=2048b, Loop(4, da=1536b, db=8b, Copy1D(1))))
//      -> Pipe(768, Loop(4, da=1536b, db=512b, Deinterleave<8, 3>(64, 256)),
//                   Loop(3, da=2048b, db=2048b, Interleave<8, 4>(64, 64)))
std::optional<Plan> TryEmitStaged3D(
    int in_bits, int out_bits, const LoopSpec& c, const LoopSpec& a,
    const LoopSpec& b, bool a_is_tiled, bool b_is_tiled,
    std::optional<uint8_t> tile_padding,
    Transformation xform = Transformation::kNone) {
  const int elem_bytes = std::max(in_bits, out_bits) / 8;
  const bool ef57_in = (xform == Transformation::kF64ToEf57);
  const bool ef57_out = (xform == Transformation::kEf57ToF64);
  const int max_word_bits = (ef57_in || ef57_out) ? 128 : 64;
  auto match_k = [max_word_bits](bool deint, int bits, int64_t c_stride,
                                 const LoopSpec& kl, const LoopSpec& ml,
                                 int64_t m_stride, bool k_tiled) {
    const int64_t k =
        (c_stride > 0 && c_stride % bits == 0) ? c_stride / bits : 0;
    const bool valid_k =
        bits < 8 ? (k * bits == kSubbyteWordBits)
                 : ((k == 2 || k == 4) && k * bits <= max_word_bits);
    return (valid_k &&
            (kl.count == k ||
             (k_tiled && kl.count < k && kl.padded_count == k)) &&
            !(m_stride == c_stride &&
              CanUseInterleaveKernel(deint, bits, k, ml.count,
                                     ml.padded_count)))
               ? static_cast<int>(k)
               : 0;
  };
  int bk = (in_bits >= 8 && !ef57_in)
               ? match_k(false, out_bits, c.db_bits, b, a, a.db_bits,
                         b_is_tiled && !ef57_out)
               : 0;
  if (bk > 0 && b.count < bk && out_bits >= 8 && !tile_padding.has_value()) {
    bk = 0;
  }
  int ak = (out_bits >= 8 && !ef57_out)
               ? match_k(true, in_bits, c.da_bits, a, b, b.da_bits,
                         a_is_tiled && !ef57_in)
               : 0;
  const int ae = static_cast<int>(a.count);
  const int be = static_cast<int>(b.count);
  auto tile_2d = [&](const LoopSpec& m, int w, auto emit) {
    const int64_t blk = std::min(16, kMaxOuterBlockSizeBytes / w);
    return Tile1D(c.count, blk, blk * c.da_bits, blk * c.db_bits, [&](int cn) {
      return Tile1D(
          m.count, blk, blk * m.da_bits, blk * m.db_bits, [&](int mn) {
            const int bs =
                std::get<0>(ChooseTransposeTileSizes(w, mn, cn, 1, 1));
            return emit(cn, mn, int64_t{mn} * w, bs);
          });
    });
  };
  if (bk > 0 && a.count >= 8) {
    const int w = static_cast<int>(c.db_bits / 8);
    return tile_2d(a, w, [&](int cn, int an, int64_t tmp, int bs) {
      const int64_t padded_b =
          (be < bk && tile_padding.has_value() &&
           (an == 1 || a.db_bits == int64_t{cn} * c.db_bits))
              ? int64_t{an} * cn * c.db_bits
              : 0;
      Plan stage1 =
          Plan::MakeLoop(cn, c.da_bits, tmp * 8,
                         MakeInterleaveStrip(out_bits, elem_bytes, bk, an, be,
                                             b.da_bits, tile_padding));
      if (ef57_out) {
        stage1 = Plan::MakePipe(
            int64_t{cn} * tmp, std::move(stage1),
            Plan::MakeConvertEf57(int64_t{cn} * an * bk, /*to_f64=*/true));
      }
      return Plan::MakePipe(
          int64_t{cn} * tmp, std::move(stage1),
          Plan::MakeTranspose2D(w, bs, an, cn, tmp, ToBytes(a.db_bits)),
          padded_b);
    });
  }
  if (ak > 0 && b.count >= 8) {
    const int w = static_cast<int>(c.da_bits / 8);
    return tile_2d(b, w, [&](int cn, int bn, int64_t tmp, int bs) {
      Plan stage2 = Plan::MakeLoop(
          cn, tmp * 8, c.db_bits,
          MakeDeinterleaveStrip(in_bits, elem_bytes, ak, ae, bn, a.db_bits));
      if (ef57_in) {
        stage2 = Plan::MakePipe(
            int64_t{cn} * tmp,
            Plan::MakeConvertEf57(int64_t{cn} * bn * ak, /*to_f64=*/false),
            std::move(stage2));
      }
      return Plan::MakePipe(
          int64_t{cn} * tmp,
          Plan::MakeTranspose2D(w, bs, cn, bn, ToBytes(b.da_bits), tmp),
          std::move(stage2));
    });
  }
  if (ef57_in || ef57_out) {
    return std::nullopt;
  }
  if (bk > 0 && c.da_bits == a.count * in_bits &&
      DeinterleaveKernelIsFaster(elem_bytes, a.count)) {
    ak = ae;
  } else if (ak > 0 && c.db_bits == b.count * out_bits &&
             InterleaveKernelIsFaster(elem_bytes, b.count)) {
    bk = be;
  } else {
    return std::nullopt;
  }
  const int64_t c_blk = std::min<int64_t>(
      64, kMaxPartialStripScratchBytes / (int64_t{ak} * bk * elem_bytes));
  return Tile1D(
      c.count, c_blk, c_blk * c.da_bits, c_blk * c.db_bits, [&](int c_n) {
        const int64_t row = int64_t{c_n} * elem_bytes;
        const int64_t plane = int64_t{bk} * row;
        Plan step1 =
            Plan::MakeLoop(be, b.da_bits, row * 8,
                           Plan::MakeDeinterleave(in_bits, ak, c_n, plane));
        if (be < bk) {
          step1 = Plan::MakeSeq(
              std::move(step1),
              Plan::MakeLoop(ae, 0, plane * 8,
                             Plan::MakeOffset(
                                 0, int64_t{be} * row * 8,
                                 Plan::MakeFill1D(int64_t{bk - be} * row * 8,
                                                  tile_padding.value_or(0)))));
        }
        const int64_t padded_b =
            (be < bk && tile_padding.has_value() &&
             (ae == 1 || a.db_bits == int64_t{c_n} * c.db_bits))
                ? int64_t{ae} * c_n * c.db_bits
                : 0;
        return Plan::MakePipe(
            int64_t{ak} * plane, std::move(step1),
            Plan::MakeLoop(ae, plane * 8, a.db_bits,
                           Plan::MakeInterleave(out_bits, bk, c_n, row)),
            padded_b);
      });
}

// Emits a 2D transpose of `elem_bytes`-byte elements (`elem_bytes` in
// {1, 2, 4, 8, 16}) using `Interleave`, `Deinterleave`, or tiled `Transpose2D`.
// Examples:
//   Loop(64, da=16b, db=32b, Loop(2,  da=1024b, db=16b, Copy1D(2)))
//     -> Interleave<elem_bits=16, K=2>(a_elems=64, lda=128)
//   Loop(16, da=32b, db=512b, Loop(16, da=512b, db=32b, Copy1D(4)))
//     -> Transpose2D<elem_size=4, bs=16>(a_elems=16, b_elems=16, 64, 64)
Plan EmitCopyTranspose(const TransposeAxes& axes, int elem_bytes,
                       bool a_is_tiled, bool b_is_tiled,
                       std::optional<uint8_t> tile_padding) {
  const int elem_bits = elem_bytes * 8;
  if (auto p = TryEmitInterleave(elem_bits, elem_bytes, elem_bits, axes,
                                 b_is_tiled, tile_padding)) {
    return std::move(*p);
  }
  if (auto p = TryEmitDeinterleave(elem_bits, elem_bytes, elem_bits, axes,
                                   a_is_tiled)) {
    return std::move(*p);
  }
  const int64_t lda = ToBytes(axes.b.da_bits);
  const int64_t ldb = ToBytes(axes.a.db_bits);
  return TileTranspose(elem_bytes, axes, /*a_align=*/1, /*b_align=*/1,
                       [&](int bs, int a_elems, int b_elems) {
                         return Plan::MakeTranspose2D(elem_bytes, bs, a_elems,
                                                      b_elems, lda, ldb);
                       });
}

// Emits a 2D transpose that also packs 1-byte inputs into `bits`-bit outputs:
// uses sub-byte `Interleave` when packing into 32-bit words (`k * bits == 32`),
// otherwise transposes bytes into scratch and packs each byte-aligned scratch
// row into `b`:
//   Loop(16, da=8b, db=64b, Loop(16, da=128b, db=4b, PackSubbyte<4>(1)))
//     -> Pipe(256, Transpose2D<1>(16, 16, 16, 16),
//                  Loop(16, da=128b, db=64b, PackSubbyte<4>(16)))
// When `elems == 32 / bits` (a shared inner dim folded into a 4-byte packed
// word), packs input rows into scratch first, then runs `Transpose2D<4>`.
Plan EmitPackTranspose(const TransposeAxes& axes, int bits, int64_t elems,
                       bool b_is_tiled, std::optional<uint8_t> tile_padding) {
  if (elems > 1) {
    DCHECK_EQ(elems * bits, kSubbyteWordBits);
    return TileTranspose(4, axes, 1, 1, [&](int bs, int a, int b) {
      return Plan::MakePipe(
          int64_t{a} * b * 4,
          Plan::MakeLoop(b, axes.b.da_bits, int64_t{a} * 32,
                         Plan::MakePackSubbyte(bits, a * elems)),
          Plan::MakeTranspose2D(4, bs, a, b, int64_t{a} * 4,
                                ToBytes(axes.a.db_bits)));
    });
  }
  if (auto p = TryEmitInterleave(bits, /*elem_size=*/1, bits, axes, b_is_tiled,
                                 tile_padding)) {
    return std::move(*p);
  }
  const int64_t lda = ToBytes(axes.b.da_bits);
  const int elems_per_byte = 8 / bits;
  const uint8_t pad = tile_padding.value_or(0);
  return TileTranspose(
      1, axes, /*a_align=*/1, /*b_align=*/elems_per_byte,
      [&](int bs, int a_elems, int b_elems) {
        const int padded_b = RoundUpTo<int>(b_elems, elems_per_byte);
        Plan prefill =
            (padded_b > b_elems)
                ? Plan::MakeFill1D(int64_t{a_elems} * padded_b * 8, pad)
                : Plan::MakeNoop();
        return Plan::MakePipe(
            int64_t{a_elems} * padded_b,
            Plan::MakeSeq(
                std::move(prefill),
                Plan::MakeTranspose2D(1, bs, a_elems, b_elems, lda, padded_b)),
            Plan::MakeLoop(a_elems, int64_t{padded_b} * 8, axes.a.db_bits,
                           Plan::MakePackSubbyte(bits, padded_b)));
      });
}

// Emits a 2D transpose that also unpacks `bits`-bit inputs into 1-byte outputs
// (exact reverse of `EmitPackTranspose`): uses sub-byte `Deinterleave` when
// `k * bits == 32`, otherwise unpacks byte-aligned input rows into scratch and
// runs `Transpose2D<1>` (or when `elems == 32 / bits`, runs `Transpose2D<4>`
// into scratch and unpacks each scratch row into `b`).
Plan EmitUnpackTranspose(const TransposeAxes& axes, int bits, int64_t elems,
                         bool a_is_tiled) {
  if (elems > 1) {
    DCHECK_EQ(elems * bits, kSubbyteWordBits);
    return TileTranspose(4, axes, 1, 1, [&](int bs, int a, int b) {
      return Plan::MakePipe(
          int64_t{a} * b * 4,
          Plan::MakeTranspose2D(4, bs, a, b, ToBytes(axes.b.da_bits),
                                int64_t{b} * 4),
          Plan::MakeLoop(a, int64_t{b} * 32, axes.a.db_bits,
                         Plan::MakeUnpackSubbyte(bits, b * elems)));
    });
  }
  if (auto p =
          TryEmitDeinterleave(bits, /*elem_size=*/1, bits, axes, a_is_tiled)) {
    return std::move(*p);
  }
  const int64_t ldb = ToBytes(axes.a.db_bits);
  const int elems_per_byte = 8 / bits;
  return TileTranspose(
      1, axes, /*a_align=*/elems_per_byte, /*b_align=*/1,
      [&](int bs, int a_elems, int b_elems) {
        const int padded_a = RoundUpTo<int>(a_elems, elems_per_byte);
        return Plan::MakePipe(
            int64_t{b_elems} * padded_a,
            Plan::MakeLoop(b_elems, axes.b.da_bits, int64_t{padded_a} * 8,
                           Plan::MakeUnpackSubbyte(bits, padded_a)),
            Plan::MakeTranspose2D(1, bs, a_elems, b_elems, padded_a, ldb));
      });
}

// Emits a 2D transpose paired with ef57 conversion (`floats` in {1, 2, 4}):
// `!to_f64` converts input `double` rows into ef57 `float` scratch and runs
// `Deinterleave` or `Transpose2D`; `to_f64` runs `Interleave` or `Transpose2D`
// into scratch and converts ef57 `float` pairs to `double`.
Plan EmitEf57Transpose(const TransposeAxes& axes, int64_t floats, bool to_f64) {
  const int w = static_cast<int>(floats * sizeof(float));
  if (floats <= 2) {
    const LoopSpec& kl = to_f64 ? axes.b : axes.a;
    const LoopSpec& ml = to_f64 ? axes.a : axes.b;
    const int64_t m_stride = to_f64 ? axes.a.db_bits : axes.b.da_bits;
    const int64_t k = kl.count;
    if (k <= 4 && m_stride == k * w * 8 &&
        CanUseInterleaveKernel(/*is_deinterleave=*/!to_f64, w * 8, k, ml.count,
                               ml.padded_count)) {
      const int64_t strip =
          std::min(ml.count, kMaxPartialStripScratchBytes / (k * w));
      return Tile1D(
          ml.count, strip, strip * ml.da_bits, strip * ml.db_bits, [&](int n) {
            const int64_t scratch = int64_t{n} * k * w;
            Plan conv = Plan::MakeConvertEf57(int64_t{n} * k * floats, to_f64);
            return to_f64 ? Plan::MakePipe(scratch,
                                           Plan::MakeInterleave(
                                               w * 8, static_cast<int>(k), n,
                                               ToBytes(axes.b.da_bits)),
                                           std::move(conv))
                          : Plan::MakePipe(scratch, std::move(conv),
                                           Plan::MakeDeinterleave(
                                               w * 8, static_cast<int>(k), n,
                                               ToBytes(axes.a.db_bits)));
          });
    }
  }
  const int a_align = (floats == 1 && !to_f64) ? 2 : 1;
  const int b_align = (floats == 1 && to_f64) ? 2 : 1;
  return TileTranspose(w, axes, a_align, b_align, [&](int bs, int a, int b) {
    if (!to_f64) {
      const int64_t row = int64_t{a} * w;
      return Plan::MakePipe(
          int64_t{b} * row,
          Plan::MakeLoop(b, axes.b.da_bits, row * 8,
                         Plan::MakeConvertEf57(a * floats, /*to_f64=*/false)),
          Plan::MakeTranspose2D(w, bs, a, b, row, ToBytes(axes.a.db_bits)));
    }
    const int64_t row = int64_t{b} * w;
    return Plan::MakePipe(
        int64_t{a} * row,
        Plan::MakeTranspose2D(w, bs, a, b, ToBytes(axes.b.da_bits), row),
        Plan::MakeLoop(a, row * 8, axes.a.db_bits,
                       Plan::MakeConvertEf57(b * floats, /*to_f64=*/true)));
  });
}

// Rewrites a 1D `PackSubbyte` that ends mid-byte so the unused high bits of its
// final output byte are packed from `*tile_padding` instead of left zero by
// `OpPackSubbyte`. For example, packing 5 int4 values (2.5 bytes) with pad
// `0xab` packs the first 4 directly, then packs `{a[4], 0xab}` via a 2-byte
// scratch buffer:
//   PackSubbyte<4>(5)
//     -> Seq(PackSubbyte<4>(4),
//            Offset(da=32b, db=16b,
//              Pipe(2, Seq(Fill1D(16b, 0xab), Copy1D(1)), PackSubbyte<4>(2))))
Plan PadTrailingPackByte(int bits, int64_t elems,
                         std::optional<uint8_t> tile_padding) {
  const int elems_per_byte = 8 / bits;
  if (elems % elems_per_byte == 0 || !tile_padding.has_value()) {
    return Plan::MakePackSubbyte(bits, elems);
  }
  const int64_t full = (elems / elems_per_byte) * elems_per_byte;
  return Plan::MakeSeq(
      Plan::MakePackSubbyte(bits, full),
      Plan::MakeOffset(
          full * 8, full * bits,
          Plan::MakePipe(
              elems_per_byte,
              Plan::MakeSeq(Plan::MakeFill1D(elems_per_byte * 8, *tile_padding),
                            Plan::MakeCopy1D(elems - full)),
              Plan::MakePackSubbyte(bits, elems_per_byte))));
}

// Drops tile-padding `Fill1D(pad_byte)` subtrees whose slots were already
// filled by an earlier `Pipe` with `padded_b_bits > 0` (recorded by
// `TryEmitInterleave`) in the same `Seq`, avoiding a second strided fill pass.
// For example, on
// `bf16[1, 128]` tiled `(2, 128)(2, 1)` with `pad_byte = 0`:
//   Seq(Pipe(512, padded_b=4096b, ..., Interleave<16, 2>(128, 256)),
//       Offset(0, 16b, Loop(128, 0, 32b, Fill1D(16b, 0))))  // in [16b, 4096b)
//   -> Pipe(512, padded_b=4096b, ..., Interleave<16, 2>(128, 256))
// `loops` tracks enclosing `(count, db_bits)` loops (outermost `db_bits` first)
// when a sub-tile loop such as `row_mid` sits outside `col_ext`.
struct PaddedRange {
  int64_t offset;
  int64_t size;
  absl::InlinedVector<std::pair<int64_t, int64_t>, 2> loops;
};

void CollectPaddedInterleaves(const Plan& plan, std::vector<PaddedRange>& out) {
  if (const auto* pipe = std::get_if<Plan::Pipe>(&plan.node);
      pipe != nullptr && pipe->padded_b_bits > 0) {
    out.push_back({0, pipe->padded_b_bits, {}});
  } else if (const auto* off = std::get_if<Plan::Offset>(&plan.node)) {
    const size_t start = out.size();
    CollectPaddedInterleaves(*off->body, out);
    for (size_t i = start; i < out.size(); ++i) {
      out[i].offset += off->db_bits;
    }
    if (start > 0 && start < out.size() &&
        out[start - 1].loops == out[start].loops &&
        out[start - 1].offset + out[start - 1].size == out[start].offset) {
      out[start - 1].size += out[start].size;
      out.erase(out.begin() + start);
    }
  } else if (const auto* loop = std::get_if<Plan::Loop>(&plan.node);
             loop != nullptr && loop->db_bits > 0) {
    const size_t start = out.size();
    CollectPaddedInterleaves(*loop->body, out);
    for (size_t i = start; i < out.size(); ++i) {
      if (out[i].loops.empty() && loop->db_bits == out[i].size) {
        out[i].size *= loop->count;
      } else {
        out[i].loops.push_back({loop->count, loop->db_bits});
      }
    }
  } else if (const auto* seq = std::get_if<Plan::Seq>(&plan.node)) {
    for (const Plan& part : seq->parts) {
      CollectPaddedInterleaves(part, out);
    }
  }
}

struct BitRange {
  int64_t begin;
  int64_t end;
};

// If `plan` only performs `Fill1D(pad_byte)` writes (with `db_bits >= 0`),
// returns their bounding output bit range `[begin, end)`.
std::optional<BitRange> FillBoundsBits(const Plan& plan, uint8_t pad_byte) {
  if (const auto* f = std::get_if<Plan::Fill1D>(&plan.node);
      f != nullptr && f->value == pad_byte) {
    return BitRange{0, f->bits};
  }
  if (const auto* off = std::get_if<Plan::Offset>(&plan.node)) {
    if (std::optional<BitRange> r = FillBoundsBits(*off->body, pad_byte)) {
      return BitRange{off->db_bits + r->begin, off->db_bits + r->end};
    }
  } else if (const auto* loop = std::get_if<Plan::Loop>(&plan.node);
             loop != nullptr && loop->db_bits >= 0) {
    if (std::optional<BitRange> r = FillBoundsBits(*loop->body, pad_byte)) {
      return BitRange{r->begin, r->end + (loop->count - 1) * loop->db_bits};
    }
  }
  return std::nullopt;
}

Plan StripCoveredFills(Plan plan, const PaddedRange& r, size_t depth,
                       int64_t db_off, uint8_t pad_byte) {
  if (depth == r.loops.size()) {
    if (std::optional<BitRange> fb = FillBoundsBits(plan, pad_byte);
        fb && db_off + fb->begin >= r.offset &&
        db_off + fb->end <= r.offset + r.size) {
      return Plan::MakeNoop();
    }
    if (auto* loop = std::get_if<Plan::Loop>(&plan.node);
        loop != nullptr && loop->db_bits > 0) {
      if (std::optional<BitRange> fb = FillBoundsBits(*loop->body, pad_byte);
          fb && db_off + fb->begin >= r.offset &&
          db_off + fb->end <= r.offset + r.size) {
        const int64_t skip =
            std::min(loop->count, 1 + (r.offset + r.size - (db_off + fb->end)) /
                                          loop->db_bits);
        return Plan::MakeOffset(
            0, skip * loop->db_bits,
            Plan::MakeLoop(loop->count - skip, 0, loop->db_bits,
                           std::move(*loop->body)));
      }
    }
  }
  if (auto* off = std::get_if<Plan::Offset>(&plan.node)) {
    return Plan::MakeOffset(off->da_bits, off->db_bits,
                            StripCoveredFills(std::move(*off->body), r, depth,
                                              db_off + off->db_bits, pad_byte));
  }
  if (auto* seq = std::get_if<Plan::Seq>(&plan.node)) {
    for (Plan& part : seq->parts) {
      part = StripCoveredFills(std::move(part), r, depth, db_off, pad_byte);
    }
    return Plan::MakeSeq(std::move(seq->parts));
  }
  if (auto* loop = std::get_if<Plan::Loop>(&plan.node);
      loop != nullptr && depth < r.loops.size() &&
      std::pair{loop->count, loop->db_bits} == r.loops[depth]) {
    return Plan::MakeLoop(loop->count, loop->da_bits, loop->db_bits,
                          StripCoveredFills(std::move(*loop->body), r,
                                            depth + 1, db_off, pad_byte));
  }
  return plan;
}

void DropRedundantFills(std::vector<Plan>& parts, uint8_t pad_byte) {
  std::vector<PaddedRange> covered;
  for (size_t i = 0; i < parts.size(); ++i) {
    for (const PaddedRange& r : covered) {
      parts[i] = StripCoveredFills(std::move(parts[i]), r, /*depth=*/0,
                                   /*db_off=*/0, pad_byte);
      if (parts[i].IsNoop()) {
        break;
      }
    }
    if (i + 1 < parts.size()) {
      const size_t prev = covered.size();
      CollectPaddedInterleaves(parts[i], covered);
      for (size_t j = prev; j < covered.size(); ++j) {
        absl::c_sort(covered[j].loops,
                     [](auto a, auto b) { return a.second > b.second; });
      }
    }
  }
}

// ---- Kernel selection (`OptimizePlan`) ----
//
// Before `OptimizePlan` runs:
//   - `ChooseLoopOrder` placed a contiguous memcpy loop (same stride-1 axis in
//     both A and B) innermost, or else placed the two innermost transposed axes
//     innermost.
//   - `Plan::MakeLoop` hoisted `Offset`s out of `Loop`s and folded contiguous
//     1D runs into a single wide leaf (e.g. `Copy1D(row_bytes)`).
//
// `PlanOptimizer` then runs two bottom-up walks:
//
//   1. `Optimize`: replaces every innermost two-loop matrix transpose
//
//        Loop(x, Loop(y, leaf))
//        // i.e. for i < N: for j < M: leaf(a + j*lda + i*w_a,
//        //                                 b + i*ldb + j*w_b),
//        // where one of (x, y) steps by w_a in A (and ldb in B) and the
//        // other steps by w_b in B (and lda in A)
//
//      with a vectorized kernel (`TryLowerTranspose`):
//        - `Copy1D(1|2|4|8|16)` -> `Interleave`, `Deinterleave`, or tiled
//          `Transpose2D`.
//        - `PackSubbyte` / `UnpackSubbyte` / `ConvertEf57` -> sub-byte
//          `Interleave`/`Deinterleave` when the pack width is 32 bits, or a
//          `Pipe` through an L1 scratch tile pairing row-wise conversion with
//          `Transpose2D` (and three-loop `Loop(c, Loop(x, Loop(y, leaf)))` ->
//          two-stage `Pipe` via `TryEmitStaged3D` when `c` separates a small
//          `k`-element packed axis from the other inner axis).
//
//      When a partial tile or fused tile padding puts an `Offset` or `Seq`
//      between `x` and `y` (such as `Loop(x, Seq(Loop(y, leaf), tail))`),
//      `SinkLoop` distributes `x` into the `Seq` if at least one branch matches
//      `Loop(y, leaf)`, leaving `Loop(x, ...)` intact otherwise (so outer
//      batch/tile loops and `OpCopy2D` rows are never split).
//
//   2. `LowerLeftovers`: fixes up what remains when no two-loop transpose
//      matched, so the resulting `Plan` has only whole-byte offsets/strides:
//        - unwraps any unused `count == 1` (`padded_count > 1`) loop;
//        - lowers any unpaired single-axis gather/scatter loop
//          to a `1 x N` / `N x 1` `Transpose2D` (or scratch-staged sub-byte /
//          ef57 `Pipe` so no loop is left with a sub-byte or half-double
//          stride);
//        - pads the final partial byte of any 1D `PackSubbyte` when
//          `tile_padding` is set (`PadTrailingPackByte`).

// Tries to eliminate an enclosing `Loop(x, plan)` using `match`, stepping
// through `Offset` and `Seq` only (never another `Loop`, a `Pipe`, or a lowered
// kernel):
//   SinkLoop(x, plan, match):
//     - if `match(plan)` returns `q`:  return `q`
//     - if `plan` is `Offset(o, p)`:   return `Offset(o, *SinkLoop(x, p, ...))`
//     - if `plan` is `Seq(p_0..p_k)`:  recurse on each `p_i`; if any matched,
//                                      return `Seq` wrapping unmatched arms in
//                                      `Loop(x, p_j)`; else return `nullopt`
//     - otherwise:                     return `nullopt` (`plan` untouched)
//
// For example, when a partial tile splits the inner transpose axis into 2 full
// 4-byte pairs plus 1 leftover 2-byte element inside `x`:
//   Loop(128, da=8272b, db=32b,
//     Seq(Loop(2, da=32b, db=4096b, Copy1D(4)),
//         Offset(da=64b, db=8192b, Copy1D(2))))
//   -> Seq(Transpose2D<elem_size=4>(a_elems=2, b_elems=128, ...),
//          Offset(da=64b, db=8192b, Loop(128, da=8272b, db=32b, Copy1D(2))))
// (Also handles `Loop(a, Seq(Loop(b, leaf), tile_padding))` the same way.)
template <typename MatchFn>
std::optional<Plan> SinkLoop(const LoopSpec& x, Plan& plan,
                             const MatchFn& match) {
  if (std::optional<Plan> rewritten = match(plan)) {
    return rewritten;
  }
  if (auto* off = std::get_if<Plan::Offset>(&plan.node)) {
    if (std::optional<Plan> body = SinkLoop(x, *off->body, match)) {
      return Plan::MakeOffset(off->da_bits, off->db_bits, std::move(*body));
    }
    return std::nullopt;
  }
  if (auto* seq = std::get_if<Plan::Seq>(&plan.node)) {
    std::vector<std::optional<Plan>> results(seq->parts.size());
    bool any = false;
    for (size_t i = 0; i < seq->parts.size(); ++i) {
      results[i] = SinkLoop(x, seq->parts[i], match);
      any |= results[i].has_value();
    }
    if (!any) {
      return std::nullopt;
    }
    for (size_t i = 0; i < seq->parts.size(); ++i) {
      seq->parts[i] = results[i].has_value()
                          ? std::move(*results[i])
                          : WrapLoop(x, std::move(seq->parts[i]));
    }
    return Plan::MakeSeq(std::move(seq->parts));
  }
  return std::nullopt;
}

// Tree-rewriting driver (dispatches matched nodes to the `Emit*Transpose` and
// `PadTrailingPackByte` kernel builders above).
struct PlanOptimizer {
  bool a_is_tiled;
  bool b_is_tiled;
  std::optional<uint8_t> tile_padding;

  // Checks that one of `(x, y)` has input stride `a_bits` (with `count` a
  // multiple of `a_align`) and the other has output stride `b_bits`, and
  // returns them ordered as `(a, b)`. A `count == 1` loop is only accepted on
  // a tiled buffer (where it represents a 1-row partial tile). When `y` is
  // `std::nullopt` (an unpaired single-axis gather/scatter loop, such as a
  // `1 x N` tail or strided 1D input), supplies a 1-element partner loop on
  // the missing side if that side is byte- and element-aligned:
  //   Loop(16, da=393216b, db=32b, Copy1D(4))
  //     -> Transpose2D<4>(a_elems=1, b_elems=16, lda=49152, ldb=0)
  //   Loop(64, da=16b, db=4b, PackSubbyte<4>(1))
  //     -> Pipe(64, Transpose2D<1>(a_elems=1, b_elems=64, lda=2, ldb=1),
  //                 PackSubbyte<4>(64))
  std::optional<TransposeAxes> MatchAxes(const LoopSpec& x,
                                         std::optional<LoopSpec> y,
                                         int64_t a_bits, int64_t b_bits,
                                         int a_align = 1,
                                         int b_align = 1) const {
    auto is_a = [&](const LoopSpec& s) {
      return s.da_bits == a_bits && s.count % a_align == 0 &&
             (s.count > 1 || a_is_tiled);
    };
    auto is_b = [&](const LoopSpec& s) {
      return s.db_bits == b_bits && s.count % b_align == 0 &&
             (s.count > 1 || b_is_tiled);
    };
    if (!y.has_value()) {
      constexpr LoopSpec kSingle{1, 1, 0, 0};
      if (is_a(x) && b_bits % 8 == 0 && b_align == 1) {
        return TransposeAxes{x, kSingle, /*a_outer=*/true};
      }
      if (is_b(x) && a_bits % 8 == 0 && a_align == 1) {
        return TransposeAxes{kSingle, x, /*a_outer=*/false};
      }
      return std::nullopt;
    }
    if (is_a(x) && is_b(*y)) {
      return TransposeAxes{x, *y, /*a_outer=*/true};
    }
    if (is_b(x) && is_a(*y)) {
      return TransposeAxes{*y, x, /*a_outer=*/false};
    }
    return std::nullopt;
  }

  // If `Loop(x, Loop(y, leaf))` is a 2D matrix transpose (one of `(x, y)`
  // steps by `leaf`'s input width in A and the other steps by `leaf`'s output
  // width in B) -- or if `y` is `std::nullopt` and `Loop(x, leaf)` is a
  // single-axis gather/scatter -- returns the lowered kernel plan; otherwise
  // `std::nullopt`.
  std::optional<Plan> TryLowerTranspose(const LoopSpec& x,
                                        std::optional<LoopSpec> y,
                                        const Plan& leaf) const {
    if (const auto* copy = std::get_if<Plan::Copy1D>(&leaf.node);
        copy != nullptr && copy->bytes <= 16 &&
        std::has_single_bit(static_cast<uint64_t>(copy->bytes))) {
      const int64_t w = copy->bytes;
      if (auto axes = MatchAxes(x, y, w * 8, w * 8)) {
        return EmitCopyTranspose(*axes, static_cast<int>(w), a_is_tiled,
                                 b_is_tiled, tile_padding);
      }
      return std::nullopt;
    }
    if (const auto* pack = std::get_if<Plan::PackSubbyte>(&leaf.node);
        pack != nullptr &&
        (pack->elems == 1 ||
         pack->elems * pack->bits_per_element == kSubbyteWordBits)) {
      const int bits = pack->bits_per_element;
      if (auto axes = MatchAxes(x, y, pack->elems * 8, pack->elems * bits)) {
        return EmitPackTranspose(*axes, bits, pack->elems, b_is_tiled,
                                 tile_padding);
      }
      return std::nullopt;
    }
    if (const auto* unpack = std::get_if<Plan::UnpackSubbyte>(&leaf.node);
        unpack != nullptr &&
        (unpack->elems == 1 ||
         unpack->elems * unpack->bits_per_element == kSubbyteWordBits)) {
      const int bits = unpack->bits_per_element;
      if (auto axes =
              MatchAxes(x, y, unpack->elems * bits, unpack->elems * 8)) {
        return EmitUnpackTranspose(*axes, bits, unpack->elems, a_is_tiled);
      }
      return std::nullopt;
    }
    if (const auto* ef57 = std::get_if<Plan::ConvertEf57>(&leaf.node);
        ef57 != nullptr && ef57->floats <= 4 &&
        std::has_single_bit(static_cast<uint64_t>(ef57->floats)) &&
        (y.has_value() || ef57->floats == 1)) {
      const int64_t bits = ef57->floats * 32;
      const int a_align = (ef57->floats == 1 && !ef57->to_f64) ? 2 : 1;
      const int b_align = (ef57->floats == 1 && ef57->to_f64) ? 2 : 1;
      if (auto axes = MatchAxes(x, y, bits, bits, a_align, b_align)) {
        return EmitEf57Transpose(*axes, ef57->floats, ef57->to_f64);
      }
    }
    return std::nullopt;
  }

  std::optional<Plan> TryLowerStaged(const LoopSpec& c, const LoopSpec& x,
                                     const LoopSpec& y,
                                     const Plan& leaf) const {
    int in_bits = 0;
    int out_bits = 0;
    Transformation xform = Transformation::kNone;
    if (const auto* copy = std::get_if<Plan::Copy1D>(&leaf.node);
        copy != nullptr && copy->bytes <= 4 &&
        std::has_single_bit(static_cast<uint64_t>(copy->bytes))) {
      in_bits = out_bits = static_cast<int>(copy->bytes * 8);
    } else if (const auto* p = std::get_if<Plan::PackSubbyte>(&leaf.node);
               p != nullptr && p->elems == 1) {
      in_bits = 8;
      out_bits = p->bits_per_element;
    } else if (const auto* u = std::get_if<Plan::UnpackSubbyte>(&leaf.node);
               u != nullptr && u->elems == 1) {
      in_bits = u->bits_per_element;
      out_bits = 8;
    } else if (const auto* e = std::get_if<Plan::ConvertEf57>(&leaf.node);
               e != nullptr && e->floats == 1) {
      in_bits = out_bits = 32;
      xform =
          e->to_f64 ? Transformation::kEf57ToF64 : Transformation::kF64ToEf57;
    } else {
      return std::nullopt;
    }
    const int a_align = (xform == Transformation::kF64ToEf57) ? 2 : 1;
    const int b_align = (xform == Transformation::kEf57ToF64) ? 2 : 1;
    if (std::optional<TransposeAxes> axes =
            MatchAxes(x, y, in_bits, out_bits, a_align, b_align)) {
      return TryEmitStaged3D(in_bits, out_bits, c, axes->a, axes->b, a_is_tiled,
                             b_is_tiled, tile_padding, xform);
    }
    return std::nullopt;
  }

  // Pass 1 (bottom-up): sinks transpose loops past intervening `Offset`/`Seq`
  // nodes via `SinkLoop`, rewriting three-loop `Loop(c, Loop(x, Loop(y,
  // leaf)))` nests into two-stage `Pipe`s (`TryLowerStaged`) and deferring
  // surviving two-loop `Loop(x, Loop(y, leaf))` pairs to `LowerLeftovers` so an
  // enclosing `c` loop can fuse with them first.
  Plan Optimize(Plan plan) const {
    if (auto* off = std::get_if<Plan::Offset>(&plan.node)) {
      return Plan::MakeOffset(off->da_bits, off->db_bits,
                              Optimize(std::move(*off->body)));
    }
    if (auto* seq = std::get_if<Plan::Seq>(&plan.node)) {
      for (Plan& part : seq->parts) {
        part = Optimize(std::move(part));
      }
      return Plan::MakeSeq(std::move(seq->parts));
    }
    if (auto* loop = std::get_if<Plan::Loop>(&plan.node)) {
      const LoopSpec x = SpecOf(*loop);
      Plan body = Optimize(std::move(*loop->body));
      auto pair_with_x = [&](Plan& sub) -> std::optional<Plan> {
        const auto* y = std::get_if<Plan::Loop>(&sub.node);
        if (y == nullptr) {
          return std::nullopt;
        }
        if (const auto* z = std::get_if<Plan::Loop>(&y->body->node)) {
          return x.count >= 8
                     ? TryLowerStaged(x, SpecOf(*y), SpecOf(*z), *z->body)
                     : std::nullopt;
        }
        return TryLowerTranspose(x, SpecOf(*y), *y->body)
                   ? std::optional<Plan>(WrapLoop(x, std::move(sub)))
                   : std::nullopt;
      };
      if (std::optional<Plan> lowered = SinkLoop(x, body, pair_with_x)) {
        return std::move(*lowered);
      }
      return WrapLoop(x, std::move(body));
    }
    return plan;
  }

  // Pass 2: lowers every two-loop `Loop(x, Loop(y, leaf))` transpose not fused
  // into a 3D staged `Pipe` in Pass 1, and resolves four remaining cases:
  //   1. `Loop` with `count == 1` (`padded_count > 1`): unwrap to `body`.
  //   2. Single-axis gather/scatter loop with no second transpose loop
  //      (`TryLowerTranspose` with `y = nullopt`): emit a `1 x N` / `N x 1`
  //      `Transpose2D` (avoiding per-element `OpCopy`) or stage sub-byte/ef57
  //      conversion via `Pipe`.
  //   3. 1D `PackSubbyte` ending mid-byte with `tile_padding` set: fill the
  //      unused high bits of the last byte from `*tile_padding`.
  //   4. `Fill1D` tile padding over slots an earlier partial-tile `Interleave`
  //      in the same `Seq` already padded (`DropRedundantFills`): remove it.
  Plan LowerLeftovers(Plan plan) const {
    if (auto* loop = std::get_if<Plan::Loop>(&plan.node)) {
      const LoopSpec x = SpecOf(*loop);
      if (const auto* y = std::get_if<Plan::Loop>(&loop->body->node)) {
        if (std::optional<Plan> lowered =
                TryLowerTranspose(x, SpecOf(*y), *y->body)) {
          return std::move(*lowered);
        }
      }
      if (loop->count == 1) {
        return LowerLeftovers(std::move(*loop->body));
      }
      auto match_1d = [&](const Plan& sub) {
        return TryLowerTranspose(x, /*y=*/std::nullopt, sub);
      };
      if (std::optional<Plan> lowered = SinkLoop(x, *loop->body, match_1d)) {
        return LowerLeftovers(std::move(*lowered));
      }
      return Plan::MakeLoop(x.count, x.da_bits, x.db_bits,
                            LowerLeftovers(std::move(*loop->body)));
    }
    if (auto* off = std::get_if<Plan::Offset>(&plan.node)) {
      return Plan::MakeOffset(off->da_bits, off->db_bits,
                              LowerLeftovers(std::move(*off->body)));
    }
    if (auto* seq = std::get_if<Plan::Seq>(&plan.node)) {
      for (Plan& part : seq->parts) {
        part = LowerLeftovers(std::move(part));
      }
      if (tile_padding.has_value()) {
        DropRedundantFills(seq->parts, *tile_padding);
      }
      return Plan::MakeSeq(std::move(seq->parts));
    }
    if (const auto* pack = std::get_if<Plan::PackSubbyte>(&plan.node)) {
      return PadTrailingPackByte(pack->bits_per_element, pack->elems,
                                 tile_padding);
    }
    return plan;
  }
};

Plan OptimizePlan(Plan plan, bool a_is_tiled, bool b_is_tiled,
                  std::optional<uint8_t> tile_padding) {
  CHECK(!(a_is_tiled && b_is_tiled));
  PlanOptimizer opt{a_is_tiled, b_is_tiled, tile_padding};
  return opt.LowerLeftovers(opt.Optimize(std::move(plan)));
}

// A list of `TiledAxis` entries defines how an array's element indices map to
// byte offsets: an element with index `e` in dimension `dim` contributes
// `((e / unit_size) % extent) * stride` to the byte offset for each `TiledAxis`
// with that `dim`.
//
// An untiled array has one `TiledAxis` per dimension (`unit_size = 1`), with
// contiguous or caller-supplied byte strides. Applying a tile divides each
// tiled `TiledAxis` into a tile-index `TiledAxis` and a within-tile
// `TiledAxis`, with all tile-index entries ordered before all within-tile
// entries; a nested sub-tile divides the trailing entries again the same way
// (left-padding with synthetic size-1 `dim < 0` dimensions if the tile has
// more dimensions than the current list). Each dimension has one outermost
// (`!is_inner`) `TiledAxis`, whose `stride` steps between top-level tiles (and
// may be set by `input_striding`), while within-tile (`is_inner`) entries have
// contiguous strides.
//
// For example, a 2-byte `[M, N]` array with tiling `(8, 128)(2, 1)` (8x128
// tiles, each divided into a 4x128 grid of 2x1 sub-tiles) has six `TiledAxis`
// entries:
//   - `(d0, u=8,   ext=ceil(M/8),   s=ceil(N/128)*2048)` (8x128 tile rows)
//   - `(d1, u=128, ext=ceil(N/128), s=2048)`             (8x128 tile cols)
//   - `(d0, u=2,   ext=4,           s=512,  is_inner)`   (2x1 sub-tile rows)
//   - `(d1, u=1,   ext=128,         s=4,    is_inner)`   (2x1 sub-tile cols)
//   - `(d0, u=1,   ext=2,           s=2,    is_inner)`   (rows in 2x1 sub-tile)
//   - `(d1, u=1,   ext=1,           s=2,    is_inner)`   (cols in 2x1 sub-tile)
// For 1D `s8[300]` with tiling `(1024)(128)(4, 1)`, the five `TiledAxis`
// entries are:
//   - `(d0, u=1024, ext=1,   s=1024)`          (1024-elem tiles)
//   - `(d0, u=512,  ext=2,   s=512, is_inner)` (4x128 row groups)
//   - `(d0, u=1,    ext=128, s=4,   is_inner)` (128 lanes)
//   - `(d0, u=128,  ext=4,   s=1,   is_inner)` (within a 4-row packed word)
//   - `(d0, u=1,    ext=1,   s=1,   is_inner)` (size-1 inner col)
// Without tiling, the same array has two entries:
//   `{(d0, u=1, ext=M, s=2*N), (d1, u=1, ext=N, s=2)}`.
struct TiledAxis {
  // Array dimension in `[0, ndim)` that this entry belongs to, or `-1, -2, ...`
  // for each synthetic size-1 dimension.
  int dim;
  // Number of elements along `dim` covered by one step of this entry (1 for
  // single elements, the sub-tile size for sub-tiles, the tile size for tiles).
  int64_t unit_size;
  // Number of steps along this entry (`0` iff `dims[dim] == 0`).
  int64_t extent;
  // Byte offset between consecutive steps along this entry.
  int64_t stride;
  // True for within-tile entries; false for a dimension's outermost entry.
  bool is_inner;
};

// Internal planning state used during `BuildTransposePlan`.
struct Planner {
  // Number of chunks requested.
  int num_chunks_requested = 1;

  // Size of each element in bytes.
  int64_t elem_size_in_bytes = 0;

  // Number of elements in the input array.
  int64_t num_elems = 0;

  // Dimensions of the input array A.
  absl::InlinedVector<int64_t, 4> a_dims;
  absl::InlinedVector<int64_t, 4> a_strides;

  // Dimension permutation to apply to form B. For each dimension of B, what is
  // the corresponding dimension of A?
  absl::InlinedVector<int64_t, 4> permutation;

  // `TiledAxis` lists for A and B from `ParseTilingSpecification`.
  absl::InlinedVector<TiledAxis, 8> a_axes;
  absl::InlinedVector<TiledAxis, 8> b_axes;
  bool a_is_tiled = false;
  bool b_is_tiled = false;
  bool is_identity_permutation = false;

  // Ordered loop nest shared across all chunks.
  std::vector<Loop> loop_order;

  // Valid and allocated element counts indexed by `Loop::group_id`. Each
  // independent loop of an evenly-divided dimension has its own single-loop
  // entry (`valid == alloc`); tiled dimensions with a remainder share one
  // multi-loop entry (`valid < alloc`). Coalesced-away groups hold `{0, 0}`.
  std::vector<GroupBounds> group_bounds;

  // Per-chunk 0-based `GroupBounds` (indexed by `[chunk_id][group_id]`). Chunk
  // execution offsets the base pointers to each chunk's first iteration, so
  // every chunk plan operates directly on `[0, valid)` and `[0, alloc)`.
  std::vector<std::vector<GroupBounds>> chunk_bounds;

  // Per-chunk byte offsets and sizes into the input and output arrays.
  // `offset_bytes` are the physical offsets of the start of each chunk (minimum
  // byte addresses touched by that chunk) relative to the logical start
  // (index 0) of the array. Note: if the input strides are negative, these
  // offsets can also be negative.
  std::vector<int64_t> input_chunk_offset_bytes;
  std::vector<int64_t> output_chunk_offset_bytes;

  // `iteration_offsets` are the byte offsets of the first logical element of
  // each chunk's iteration space, relative to the physical start of that chunk
  // (i.e. relative to `input_chunk_offset_bytes`). These are non zero for
  // negative strides, where the chunk may start before the logical start of the
  // array.
  std::vector<int64_t> input_chunk_iteration_offsets;
  std::vector<int64_t> output_chunk_iteration_offsets;
  std::vector<int64_t> input_chunk_size_bytes;
  std::vector<int64_t> output_chunk_size_bytes;
  int64_t max_input_chunk_size_bytes = 0;
  int64_t max_output_chunk_size_bytes = 0;

  // Flattened preorder plan ops per chunk (indexed by chunk_id).
  absl::InlinedVector<std::vector<TransposeOp>, 1> chunk_ops;

  // Maximum per-chunk scratch buffer size in bytes (64-byte aligned). 0 means
  // no scratch buffer is required.
  int64_t scratch_size = 0;

  // Element transformation fused with the transpose: `kF64ToEf57` converts
  // input `double`s to ef57 `float` pairs before transposing, `kEf57ToF64`
  // converts ef57 `float` pairs back to `double` after transposing, and
  // internal `kPackSubbyte` / `kUnpackSubbyte` pack or unpack sub-byte data.
  Transformation transformation = Transformation::kNone;
  int bits_per_element = 0;

  ChunkContiguity chunk_contiguity = ChunkContiguity::kNone;
  int num_chunk_planes = 1;
  int64_t chunk_plane_stride_bytes = 0;
  int plane_a_dim = -1;
  int64_t chunk_alignment_bytes = 1;
  std::optional<uint8_t> tile_padding;

  // Padded input and output sizes in number of elements, accounting for tiling
  // (ignoring input striding).
  int64_t InputNumElems() const;
  int64_t OutputNumElems() const;

  // Formats a human-readable dump of the planner state for VLOG debugging,
  // optionally appending pre-formatted per-chunk plan trees.
  std::string ToString(absl::Span<const std::string> plan_strings = {}) const;

  // Builds the loop nest, chooses loop ordering and parallelization, partitions
  // loops into chunks, and builds + flattens each chunk's execution plan.
  absl::Status Initialize();

  // Builds the unflattened execution `Plan` tree (data transfer plus any
  // partial-tile padding) for `chunk_id`.
  Plan BuildChunkPlan(int chunk_id) const;

  // Assigns `parallelism` to each loop in `loop_order` and returns the total
  // number of chunks.
  int ChooseParallelizationStrategy();

  // Marks loops in `loop_order` with `contiguity` (1 = boundary, 2 = deep
  // inner) to preserve the requested `chunk_contiguity`.
  void IdentifyContiguousLoops();

  // Computes per-chunk physical byte offsets, iteration offsets, and byte sizes
  // from `loop_order` and `chunk_bounds`.
  void ComputeChunkSizes();

  // Moves the finished execution state and flattened ops out into a
  // `FlattenedPlan`.
  FlattenedPlan ToFlattenedPlan();
};

}  // namespace

// Returns the byte stride between adjacent logical elements `e` and `e + 1`
// along `dim`: the stride of the unique non-trivial (`!is_inner ||
// extent > 1`) axis of `dim` with `unit_size == 1`.
//
// For example, with `(8, 128)(2, 1)` on 2-byte `[M, N]`, dimension 1 has tile
// size 128 at level 0 and size 1 at level 1; its innermost non-trivial axis is
// `(d1, u=1, ext=128, s=4)` (returning 4 bytes, stepping to the next 2x1 pair),
// while dimension 0's is `(d0, u=1, ext=2, s=2)` (returning 2 bytes).
static int64_t InnermostStride(absl::Span<const TiledAxis> axes, int dim) {
  for (auto it = axes.rbegin(); it != axes.rend(); ++it) {
    if (it->dim == dim && it->unit_size == 1 &&
        (!it->is_inner || it->extent > 1)) {
      return it->stride;
    }
  }
  LOG(FATAL) << "Missing unit_size==1 axis for dim " << dim;
}

static bool HasNonTrivialTiling(absl::Span<const TiledAxis> axes) {
  return absl::c_any_of(
      axes, [](const TiledAxis& a) { return a.is_inner && a.extent > 1; });
}

static std::string FormatAxes(absl::Span<const TiledAxis> axes) {
  if (axes.empty()) {
    return "none";
  }
  return absl::StrJoin(axes, ",", [](std::string* out, const TiledAxis& a) {
    absl::StrAppendFormat(out, "(d%d,u=%d,ext=%d,s=%d%s)", a.dim, a.unit_size,
                          a.extent, a.stride, a.is_inner ? "*" : "");
  });
}

// Returns the padded element count (ignoring any overridden `input_striding`):
// for each dimension, its outer tile axis (`ceil(dims[d] / t0)`) and
// evenly-dividing inner sub-tile axes multiply to `RoundUpTo(dims[d], t0)`.
// An empty `axes` (0D scalar) yields 1, and any zero-sized dimension yields 0.
static int64_t PaddedNumElems(absl::Span<const TiledAxis> axes) {
  return absl::c_accumulate(
      axes, int64_t{1},
      [](int64_t acc, const TiledAxis& a) { return acc * a.extent; });
}

int64_t Planner::InputNumElems() const { return PaddedNumElems(a_axes); }

int64_t Planner::OutputNumElems() const { return PaddedNumElems(b_axes); }

// Parses and validates a multi-level tiling specification using XLA's nested
// tiling rule (`LayoutUtil::LinearIndexForNestedTiling`) in two steps:
//   1. For each tile of rank `k`, left-pads `axes` with size-1 synthetic dims
//      if `k > axes.size()`, then splits the trailing `k` axes into outer
//      `ceil(extent / t)` quotients (with `unit_size * t`) and inner `t`
//      remainders (requiring subtiles to divide inner axes evenly).
//   2. Assigns byte strides right-to-left (contiguous within tiles, and either
//      `outer_striding` or contiguous for outermost entries).
//
// Expansion trace on 2-byte `[M, N]` with `(8, 128)(2, 1)`:
//   start:    [(d0, u=1, M), (d1, u=1, N)]
//   (8, 128): [(d0, 8, M/8), (d1, 128, N/128), (d0, 1, 8)*, (d1, 1, 128)*]
//   (2, 1):   [..., (d0, 2, 4)*, (d1, 1, 128)*, (d0, 1, 2)*, (d1, 1, 1)*]
//
// Expansion trace on 1-byte `[300]` with `(1024)(128)(4, 1)`:
//   start:  [(d0, u=1, 300)]
//   (1024): [(d0, u=1024, 1), (d0, u=1, 1024)*]
//   (128):  [(d0, u=1024, 1), (d0, u=128, 8)*, (d0, u=1, 128)*]
//   (4, 1): [(d0, u=1024, 1), (d0, 512, 2)*, (d0, 1, 128)*, (d0, 128, 4)*, ...]
static absl::Status ParseTilingSpecification(
    int64_t elem_size_in_bytes, absl::Span<const int64_t> dims,
    absl::Span<const absl::Span<int64_t const>> tilings_spec,
    std::optional<absl::Span<int64_t const>> outer_striding,
    bool nonstandard_layout, absl::InlinedVector<TiledAxis, 8>& axes) {
  const int ndim = dims.size();
  // When a tile has more dimensions than `axes` currently has, XLA prepends
  // leading size-1 dimensions (for example, 1D `[300]` tiled by `(8, 128)` is
  // treated as `[1, 300]` tiled by `(8, 128)`, leaving rows `1..7` as padding).
  // Count how many are needed up front and give them distinct negative `dim`
  // IDs (`-num_synthetic..-1`) separate from real dimensions `0..ndim-1`.
  int num_synthetic = 0;
  int num_axes = ndim;
  for (absl::Span<int64_t const> tile : tilings_spec) {
    const int k = tile.size();
    if (k > num_axes) {
      num_synthetic += k - num_axes;
      num_axes = k;
    }
    num_axes += k;
  }
  axes.clear();
  axes.reserve(num_axes);
  for (int s = num_synthetic; s >= 1; --s) {
    axes.push_back(TiledAxis{-s, 1, 1, 0, false});
  }
  for (int d = 0; d < ndim; ++d) {
    axes.push_back(TiledAxis{d, 1, dims[d], 0, false});
  }
  for (absl::Span<int64_t const> tile : tilings_spec) {
    const int k = tile.size();
    const int base = axes.size() - k;
    for (int i = 0; i < k; ++i) {
      const int64_t t = tile[i];
      const TiledAxis a = axes[base + i];
      if (t < 1) {
        return InvalidArgument("Tiling sizes (%s) must be >= 1",
                               absl::StrJoin(tile, ","));
      }
      if (a.is_inner && a.extent % t != 0) {
        return InvalidArgument(
            "Subtiling (%s) must divide enclosing tiling at index %d (%d vs "
            "%d)",
            absl::StrJoin(tile, ","), i, a.extent, t);
      }
      if (t > std::numeric_limits<int64_t>::max() / a.unit_size) {
        return InvalidArgument("Tiling sizes (%s) overflow unit size",
                               absl::StrJoin(tile, ","));
      }
      axes[base + i] = TiledAxis{a.dim, a.unit_size * t,
                                 CeilOfRatio(a.extent, t), 0, a.is_inner};
      axes.push_back(TiledAxis{a.dim, a.unit_size, t, 0, true});
    }
  }
  if (outer_striding.has_value() && outer_striding->size() != dims.size()) {
    return InvalidArgument(
        "dims and input_striding must have equal sizes, got %d and %d",
        dims.size(), outer_striding->size());
  }
  // Within-tile (`is_inner`) entries sit after all outermost (`!is_inner`)
  // entries and are always contiguous; outermost entries use `outer_striding`
  // when provided, or contiguous strides otherwise.
  const bool has_zero =
      absl::c_any_of(axes, [](const TiledAxis& a) { return a.extent == 0; });
  int64_t elem_acc = 1;
  for (int i = axes.size() - 1; i >= 0; --i) {
    if (!has_zero && elem_acc > std::numeric_limits<int64_t>::max() /
                                    elem_size_in_bytes / axes[i].extent) {
      return InvalidArgument("Tiled array size overflows int64_t");
    }
    axes[i].stride =
        (!axes[i].is_inner && outer_striding.has_value() && axes[i].dim >= 0)
            ? (*outer_striding)[axes[i].dim]
            : elem_acc * elem_size_in_bytes;
    elem_acc = has_zero ? 0 : (elem_acc * axes[i].extent);
  }
  // An order-preserving 1D tiling with default layout only adds trailing
  // padding we will never touch, so treat it as untiled.
  if (ndim == 1 && !nonstandard_layout && num_synthetic == 0 &&
      absl::c_is_sorted(axes, [](const TiledAxis& a, const TiledAxis& b) {
        return a.unit_size > b.unit_size;
      })) {
    axes = {TiledAxis{0, 1, dims[0], elem_size_in_bytes, false}};
  }
  return absl::OkStatus();
}

// Returns the padded span enclosing `loop` inside its group: the smallest
// `other.unit_size > loop.unit_size` in the same group, or
// `bounds[loop.group_id].alloc` when `loop` is outermost in its group.
static int64_t EnclosingSpan(const Loop& loop, absl::Span<const Loop> loops,
                             absl::Span<const GroupBounds> bounds) {
  int64_t span = bounds[loop.group_id].alloc;
  for (const Loop& other : loops) {
    if (other.group_id == loop.group_id && other.unit_size > loop.unit_size &&
        other.unit_size < span) {
      span = other.unit_size;
    }
  }
  return span;
}

int64_t LoopExtent(const Loop& loop, absl::Span<const Loop> loops,
                   absl::Span<const GroupBounds> bounds) {
  return CeilOfRatio(EnclosingSpan(loop, loops, bounds), loop.unit_size);
}

// Maximum number of valid (unpadded) iterations of `loop` in a single pass.
// Capped both by the enclosing unit (e.g. size 13 tiled by 8 -> at most 8 per
// tile, not 13) and by total `valid` elements (e.g. size 5 tiled by 8 -> 5,
// not 8).
static int64_t MaxValidTripCount(const Loop& loop, absl::Span<const Loop> loops,
                                 absl::Span<const GroupBounds> bounds) {
  return std::min(LoopExtent(loop, loops, bounds),
                  CeilOfRatio(bounds[loop.group_id].valid, loop.unit_size));
}

static bool IsOutermostInGroup(const Loop& loop, absl::Span<const Loop> loops) {
  return !absl::c_any_of(loops, [&](const Loop& other) {
    return other.group_id == loop.group_id && other.unit_size > loop.unit_size;
  });
}

// Returns true if `loop` may be partitioned across parallel chunks. Every loop
// in a non-partial group may be partitioned. In a partial group (`valid <
// alloc`), only the outermost loop whose every iteration covers at least one
// valid element (`alloc - valid < unit_size`) may be partitioned, avoiding
// empty/pure-padding chunks on the untiled buffer side.
static bool CanParallelizeLoop(const Loop& loop, absl::Span<const Loop> loops,
                               absl::Span<const GroupBounds> bounds) {
  const GroupBounds& b = bounds[loop.group_id];
  if (!b.is_partial()) {
    return true;
  }
  return IsOutermostInGroup(loop, loops) &&
         (b.alloc - b.valid) < loop.unit_size;
}

// Checks that every loop group in `loops` forms a valid mixed-radix digit
// decomposition compatible with `bounds`:
//   - `0 <= valid <= alloc` for every group (and empty groups are non-partial).
//   - Loops within each group have distinct `unit_size`s bounded by `alloc`.
//   - Every `unit_size` and bound is divisible by the group's smallest
//     `unit_size`.
//   - Whenever a finer loop is followed by a coarser loop of the same group
//     (either later in `loops` or with a smaller positive `ldb`, i.e. later in
//     `BuildPadding`'s `ldb`-descending order), its enclosing span `s` is
//     divisible by `unit_size` and divides `alloc` and every later coarser
//     `unit_size` in that group.
static absl::Status CheckLoopGroupInvariants(
    absl::Span<const Loop> loops, absl::Span<const GroupBounds> bounds) {
  const int num_groups = static_cast<int>(bounds.size());
  absl::InlinedVector<absl::InlinedVector<int64_t, 4>, 4> by_group(num_groups);
  for (const Loop& l : loops) {
    if (l.group_id < 0 || l.group_id >= num_groups) {
      return Internal("Loop group_id %d out of range [0, %d)", l.group_id,
                      num_groups);
    }
    if (l.unit_size < 1) {
      return Internal("Loop in group %d has invalid unit_size %d", l.group_id,
                      l.unit_size);
    }
    by_group[l.group_id].push_back(l.unit_size);
  }
  for (int g = 0; g < num_groups; ++g) {
    const GroupBounds& b = bounds[g];
    if (b.valid < 0 || b.valid > b.alloc) {
      return Internal("Group %d has invalid bounds %d/%d", g, b.valid, b.alloc);
    }
    auto& group = by_group[g];
    if (group.empty()) {
      if (b.is_partial()) {
        return Internal("Empty group %d has partial bounds %d/%d", g, b.valid,
                        b.alloc);
      }
      continue;
    }
    absl::c_sort(group, std::greater<int64_t>());
    if (b.alloc <= 0 || group.front() > b.alloc) {
      return Internal("Group %d head unit_size %d exceeds alloc %d", g,
                      group.front(), b.alloc);
    }
    for (size_t j = 1; j < group.size(); ++j) {
      if (group[j - 1] <= group[j]) {
        return Internal("Group %d has duplicate unit_size %d", g, group[j]);
      }
    }
    const int64_t tail_unit = group.back();
    for (int64_t u : group) {
      if (u % tail_unit != 0) {
        return Internal("Group %d unit_size %d is not divisible by tail %d", g,
                        u, tail_unit);
      }
    }
    if (b.valid % tail_unit != 0 || b.alloc % tail_unit != 0) {
      return Internal("Group %d bounds %d/%d not divisible by tail unit %d", g,
                      b.valid, b.alloc, tail_unit);
    }
  }
  // Whenever a coarser loop `o` of the same group follows `l` (either later in
  // `loops` or with a smaller positive `ldb` in `PadFrom`'s decreasing-`ldb`
  // order), `SplitGuard` requires `l`'s span `s` to be a multiple of
  // `l.unit_size` and to divide both `alloc` and `o.unit_size`.
  for (size_t i = 0; i < loops.size(); ++i) {
    const Loop& l = loops[i];
    const int64_t s = EnclosingSpan(l, loops, bounds);
    for (size_t k = 0; k < loops.size(); ++k) {
      const Loop& o = loops[k];
      if (o.group_id == l.group_id && o.unit_size > l.unit_size &&
          (k > i || (o.ldb > 0 && o.ldb < l.ldb))) {
        const int64_t alloc = bounds[l.group_id].alloc;
        if (s % l.unit_size != 0 || alloc % s != 0 || o.unit_size % s != 0) {
          return Internal(
              "Group %d inverted pair (u=%d, span=%d, inner_u=%d, alloc=%d) "
              "is not exact",
              l.group_id, l.unit_size, s, o.unit_size, alloc);
        }
      }
    }
  }
  return absl::OkStatus();
}

std::string Loop::ToString() const {
  return absl::StrFormat(
      "g%d[unit=%d,chunk_step=%d,is_plane=%d,lda=%d,ldb=%d,parallelism=%d,"
      "contiguity=%d]",
      group_id, unit_size, chunk_step, is_plane, lda, ldb, parallelism,
      contiguity);
}

// Builds the naive (pre-`OptimizePlan`) `Plan` tree for a single chunk from its
// 0-based `chunk_bounds`: `BuildTransfer` emits loops and offsets over scalar
// elements in `[0, valid)`, fusing `BuildPadding` at `*pad_idx` (the first
// sub-tile loop) so partial output tiles are padded while still hot in cache.
struct ChunkPlanBuilder {
  const Planner& plan;
  absl::Span<const Loop> chunk_loops;
  absl::InlinedVector<int64_t, 8> chunk_spans;
  int a_unit_bits;
  int b_unit_bits;
  uint8_t pad_byte;
  // Loop index in `chunk_loops` where tile padding is emitted (immediately
  // after the transfer of `chunk_loops[*pad_idx..]`), or `std::nullopt` when
  // this chunk needs no padding.
  //
  // Padding is fused at the first loop that writes inside a single output tile
  // (`ldb < tile_bytes`) rather than as a second pass over the whole chunk.
  // For example, on `float[64, 513, 513]` with `{8, 128}` output tiling, the
  // outer batch and tile-exterior loops stay outside `*pad_idx`, so each 4 KiB
  // partial tile is padded right after its data is written while still hot in
  // L1, while `PadFrom` still sees all inner loops of the tile and coalesces
  // full-row `Fill1D` calls identically to whole-chunk padding.
  std::optional<size_t> pad_idx;

  ChunkPlanBuilder(const Planner& plan, absl::Span<const Loop> loops,
                   absl::Span<const GroupBounds> chunk_bounds)
      : plan(plan),
        chunk_loops(loops),
        a_unit_bits((plan.transformation == Transformation::kUnpackSubbyte)
                        ? plan.bits_per_element
                        : 8),
        b_unit_bits((plan.transformation == Transformation::kPackSubbyte)
                        ? plan.bits_per_element
                        : 8),
        pad_byte(plan.tile_padding.value_or(0)) {
    chunk_spans.reserve(loops.size());
    for (const Loop& l : loops) {
      chunk_spans.push_back(EnclosingSpan(l, loops, chunk_bounds));
    }
    if (!plan.tile_padding.has_value() || !plan.b_is_tiled ||
        !absl::c_any_of(chunk_bounds,
                        [](const GroupBounds& b) { return b.is_partial(); })) {
      return;
    }
    int64_t tile_bytes = plan.elem_size_in_bytes;
    for (const TiledAxis& a : plan.b_axes) {
      if (!a.is_inner) {
        tile_bytes *= a.unit_size;
      }
    }
    // Stop at the first loop whose output stride is smaller than one full tile
    // (for example, on `float[4096, 130]` tiled `{8, 128}`, `tile_bytes = 4096`
    // stops at `row_int` with `ldb = 512` rather than descending into `col_int`
    // and issuing per-row padding), or outside a tile loop once the remaining
    // output span fits in 32 KiB L1 (for example, the 17 1-KiB tiles of
    // `uint8[64, 130, 130]` perm `{1, 2, 0}` tiled `{8, 128}`, keeping the tile
    // loop and fill pass fused while still hot in L1).
    constexpr int64_t kL1PadBits = int64_t{32 * 1024} * 8;
    absl::InlinedVector<int64_t, 8> suffix_bits(
        chunk_loops.size() + 1, plan.elem_size_in_bytes * b_unit_bits);
    for (size_t i = chunk_loops.size(); i-- > 0;) {
      const Loop& l = chunk_loops[i];
      int64_t acc = suffix_bits[i + 1];
      if (l.ldb > 0 && acc <= kL1PadBits) {
        const int64_t steps = LoopExtent(l, chunk_loops, chunk_bounds) - 1;
        acc = (steps > 0 && l.ldb > (kL1PadBits - acc) / b_unit_bits / steps)
                  ? (kL1PadBits + 1)
                  : (acc + steps * l.ldb * b_unit_bits);
      }
      suffix_bits[i] = acc;
    }
    for (size_t i = 0; i < chunk_loops.size(); ++i) {
      const Loop& l = chunk_loops[i];
      if (l.ldb > 0 && (l.ldb < tile_bytes || suffix_bits[i] <= kL1PadBits)) {
        pad_idx = i;
        break;
      }
    }
    DCHECK(pad_idx.has_value());
  }

  // Pushes a tiled dimension's bounds guard `[... < valid]` past `loops[idx]`.
  //
  // A tiled dimension of unpadded size `D` is traversed by one or more loops
  // sharing a `group_id`, where loop `k` (variable `i_k`, full trip count
  // `ext_k`) advances the element index along that dimension by
  // `loops[k].unit_size`. An iteration visits a valid element iff
  // `sum_k unit_size_k * i_k < D`; iterations with index `>= D` are tile
  // padding. Because `Plan` loops have constant trip counts and no
  // conditionals, we push this guard from outside in past one loop at a time,
  // splitting each loop so its variable drops out.
  //
  // For example, copying input `a` to output `b` for 1D `s8[300]` with output
  // tiling `(1024)(128)(4, 1)` has three loops -- `half` in `0..2` (`u = 512`),
  // `lane` in `0..128` (`u = 1`), and `row` in `0..4` (`u = 128`) -- with
  // `lane` outside `row`. Writing `[G]` above a loop nest to restrict it to
  // iterations satisfying `G`:
  //
  //   [512*half + 128*row + lane < 300]
  //   for half in 0..2:          // u=512, ext=2,   s=1024
  //     for lane in 0..128:      // u=1,   ext=128, s=128
  //       for row in 0..4:       // u=128, ext=4,   s=512
  //         b[512*half + 4*lane + row] = a[512*half + 128*row + lane]
  //
  //   // 1. Push past `half` (`half == 0` keeps `< 300`; `half == 1` gets
  //   //    `< 0`, which is pure padding):
  //   [128*row + lane < 300]
  //   for lane in 0..128:
  //     for row in 0..4:
  //       b[4*lane + row] = a[128*row + lane]
  //
  //   // 2. Push past `lane` (`300 = 256 + 44`; round `300` up/down to
  //   //    multiples of `s = 128`):
  //   for lane in 0..44:
  //     [128*row < 384]
  //     for row in 0..4:
  //       b[4*lane + row] = a[128*row + lane]
  //   for lane in 44..128:
  //     [128*row < 256]
  //     for row in 0..4:
  //       b[4*lane + row] = a[128*row + lane]
  //
  //   // 3. Push past `row` (`384 / 128 = 3`, `256 / 128 = 2`):
  //   for lane in 0..44:
  //     for row in 0..3:
  //       b[4*lane + row] = a[128*row + lane]
  //   for lane in 44..128:
  //     for row in 0..2:
  //       b[4*lane + row] = a[128*row + lane]
  //
  // Parameters:
  //   - `b`: the group's current `{valid, alloc}` (`valid` is the guard bound;
  //     `alloc` is the group's padded size, unchanged across dividing splits
  //     and shrunk to the block size on non-dividing `CacheBlockLoops` splits).
  //   - `u`: the loop's `unit_size`.
  //   - `span`: the loop's `EnclosingSpan` (smallest `unit_size > u` in the
  //     group, or the group's initial `alloc` if none). Clamping
  //     `s = min(span, b.alloc)` gives the loop's range (`s == span` on all
  //     dividing splits, with trip count `ext = s / u`; on a non-dividing
  //     `CacheBlockLoops` split, `ext = ceil(s / u)`).
  //   - `has_inner_finer`: whether any later loop in the same group has
  //     `unit_size < u` (if not, `F = 0` and `b.valid` is rounded up to a
  //     multiple of `u` so `rem == 0`).
  //
  // General rule (`s % u == 0`, so `s = u * ext`): every remaining inner loop
  // of the same group either has `unit_size >= s` (a multiple of `s`, summing
  // to `C`) or `unit_size < u` (summing to `F`, with `0 <= F < u`). Write
  // `b.valid = q + full*u + rem` where `q = (b.valid / s) * s` rounds `b.valid`
  // down to a multiple of `s`, `0 <= full < ext`, and `0 <= rem < u`. Then
  // `[C + u*i + F < b.valid]` splits into up to three sub-ranges of `i` whose
  // inner guards omit `i`:
  //   - `0 <= i < full`: `full_bounds = {q + s, b.alloc}`
  //     (`[C + F < q + s]`, i.e. `C <= q` for any `F`).
  //   - `i == full` (when `rem > 0`): `rem_bounds = {q + rem, b.alloc}`
  //     (`[C + F < q + rem]`, substituting `i = full`).
  //   - `tail <= i < ext` (`tail = full + (rem > 0 ? 1 : 0)`):
  //     `tail_bounds = {q, b.alloc}` (`[C + F < q]`, i.e. `C < q`; pure padding
  //     when `q == 0`).
  //
  // On a non-dividing `CacheBlockLoops` split (`s % u != 0`, where `C = 0`),
  // the same `full`/`rem` split applies to `min(b.valid, s)` over `[0, ext)`:
  // `padded_ext = s / u` (`ext` when `u` divides `s`, `ext - 1` otherwise) is
  // the number of full-size iterations, and `last_alloc` (`b.alloc` when `u`
  // divides `s`, else `s % u`) is the shrunk `alloc` for the final short
  // iteration `i == ext - 1`.
  struct GuardSplit {
    int64_t full, rem, tail, ext, padded_ext;
    GroupBounds full_bounds, rem_bounds, tail_bounds;
    int64_t last_alloc;
  };
  static GuardSplit SplitGuard(GroupBounds b, int64_t u, int64_t span,
                               bool has_inner_finer) {
    const int64_t s = std::min(span, b.alloc);
    const int64_t ext = CeilOfRatio(s, u);
    if (s % u != 0) {
      const int64_t v = std::min(b.valid, s);
      const int64_t full = v / u;
      const int64_t rem = v % u;
      const int64_t tail = full + (rem > 0 ? 1 : 0);
      const int64_t last_alloc = s % u;
      return GuardSplit{full,
                        rem,
                        tail,
                        ext,
                        /*padded_ext=*/s / u,
                        /*full_bounds=*/{u, u},
                        /*rem_bounds=*/{rem, full == ext - 1 ? last_alloc : u},
                        /*tail_bounds=*/{0, u},
                        /*last_alloc=*/last_alloc};
    }
    DCHECK_EQ(b.alloc % s, 0);
    const int64_t valid =
        has_inner_finer ? b.valid
                        : std::min(b.alloc, RoundUpTo<int64_t>(b.valid, u));
    const int64_t q = (valid / s) * s;
    const int64_t r = valid - q;
    const int64_t full = r / u;
    const int64_t rem = r % u;
    if (!has_inner_finer) {
      DCHECK_EQ(rem, 0);
    }
    const int64_t tail = full + (rem > 0 ? 1 : 0);
    return GuardSplit{full,
                      rem,
                      tail,
                      ext,
                      /*padded_ext=*/ext,
                      /*full_bounds=*/{full > 0 ? q + s : q, b.alloc},
                      /*rem_bounds=*/{q + rem, b.alloc},
                      /*tail_bounds=*/{q, b.alloc},
                      /*last_alloc=*/b.alloc};
  }

  // Builds the `Plan` transferring all valid elements `[0, valid)` for
  // `chunk_loops[idx..]`; unused padding slots in partial output tiles are
  // left for `BuildPadding`.
  Plan BuildTransfer(size_t idx, std::vector<GroupBounds>& rem_bounds) const {
    if (idx == chunk_loops.size()) {
      switch (plan.transformation) {
        case Transformation::kNone:
          return Plan::MakeCopy1D(plan.elem_size_in_bytes);
        case Transformation::kF64ToEf57:
          return Plan::MakeConvertEf57(1, /*to_f64=*/false);
        case Transformation::kEf57ToF64:
          return Plan::MakeConvertEf57(1, /*to_f64=*/true);
        case Transformation::kPackSubbyte:
          return Plan::MakePackSubbyte(plan.bits_per_element, 1);
        case Transformation::kUnpackSubbyte:
          return Plan::MakeUnpackSubbyte(plan.bits_per_element, 1);
      }
    }

    const Loop& loop = chunk_loops[idx];
    const int g = loop.group_id;
    const GroupBounds saved = rem_bounds[g];
    Plan transfer;
    {
      // Scoped so `rem_bounds[g]` is restored before `BuildPadding` runs at
      // `pad_idx` below.
      const int64_t u = loop.unit_size;
      bool has_inner_finer = false;
      for (size_t k = idx + 1; k < chunk_loops.size(); ++k) {
        if (chunk_loops[k].group_id == g && chunk_loops[k].unit_size < u) {
          has_inner_finer = true;
          break;
        }
      }
      const GuardSplit d =
          SplitGuard(saved, u, chunk_spans[idx], has_inner_finer);
      absl::Cleanup restore_bounds = [&] { rem_bounds[g] = saved; };
      // Populate `Plan::Loop::padded_count` on partial tiles (e.g. 3 of 8 rows,
      // or 1 of 2 rows on a stride-1 tile axis like `bf16[1, 768]` tiled
      // `(2,128)(2,1)`) so `OptimizePlan` can use padded `Interleave` /
      // `Deinterleave`; omit it on non-stride-1 single-trip loops so they fold
      // away immediately.
      const bool record_tile_padding =
          d.tail_bounds.valid == 0 && d.rem == 0 &&
          (d.full > 1 ||
           (plan.a_is_tiled && loop.lda == plan.elem_size_in_bytes) ||
           (plan.b_is_tiled && loop.ldb == plan.elem_size_in_bytes));
      const int64_t padded_count = record_tile_padding ? d.padded_ext : d.full;
      const int64_t lda_bits = loop.lda * a_unit_bits;
      const int64_t ldb_bits = loop.ldb * b_unit_bits;

      Plan head_plan = Plan::MakeNoop();
      if (d.full > 0) {
        rem_bounds[g] = d.full_bounds;
        head_plan =
            Plan::MakeLoop(d.full, lda_bits, ldb_bits,
                           BuildTransfer(idx + 1, rem_bounds), padded_count);
      }
      Plan mid_plan = Plan::MakeNoop();
      if (d.rem > 0) {
        rem_bounds[g] = d.rem_bounds;
        mid_plan = Plan::MakeOffset(d.full * lda_bits, d.full * ldb_bits,
                                    BuildTransfer(idx + 1, rem_bounds));
      }
      Plan tail_plan = Plan::MakeNoop();
      if (d.tail < d.ext && d.tail_bounds.valid > 0) {
        rem_bounds[g] = d.tail_bounds;
        tail_plan = Plan::MakeOffset(
            d.tail * lda_bits, d.tail * ldb_bits,
            Plan::MakeLoop(d.ext - d.tail, lda_bits, ldb_bits,
                           BuildTransfer(idx + 1, rem_bounds)));
      }
      transfer = Plan::MakeSeq(
          std::move(head_plan),
          Plan::MakeSeq(std::move(mid_plan), std::move(tail_plan)));
    }

    if (pad_idx == idx) {
      return Plan::MakeSeq(std::move(transfer), BuildPadding(idx, rem_bounds));
    }
    return transfer;
  }

  struct PadLoop {
    Loop loop;
    int64_t span;
  };

  // Emits the padding plan for `loops[idx..]` using the same `SplitGuard`
  // decomposition as `BuildTransfer`. When `is_padding` is true, an enclosing
  // loop is already in padding, so `valid` is treated as 0 and all of
  // `[0, alloc)` is filled.
  Plan PadFrom(absl::Span<const PadLoop> loops, size_t idx, bool is_padding,
               std::vector<GroupBounds>& rem_bounds) const {
    if (idx == loops.size()) {
      return is_padding ? Plan::MakeFill1D(
                              plan.elem_size_in_bytes * b_unit_bits, pad_byte)
                        : Plan::MakeNoop();
    }
    const Loop& loop = loops[idx].loop;
    const int64_t span = loops[idx].span;
    const int g = loop.group_id;
    const GroupBounds saved = rem_bounds[g];
    const int64_t u = loop.unit_size;
    const int64_t ldb_bits = loop.ldb * b_unit_bits;

    const int64_t raw_valid = is_padding ? 0 : saved.valid;
    bool has_inner_coarser = false;
    bool has_inner_finer = false;
    for (size_t k = idx + 1; k < loops.size(); ++k) {
      if (loops[k].loop.group_id == g) {
        has_inner_coarser |= loops[k].loop.unit_size > u;
        has_inner_finer |= loops[k].loop.unit_size < u;
      }
    }
    const int64_t valid =
        (!has_inner_coarser && b_unit_bits < 8 && loop.ldb == 1)
            ? std::min(saved.alloc,
                       RoundUpTo<int64_t>(raw_valid, (8 / b_unit_bits) * u))
            : raw_valid;
    const GuardSplit d =
        SplitGuard({valid, saved.alloc}, u, span, has_inner_finer);
    absl::Cleanup restore_bounds = [&] { rem_bounds[g] = saved; };

    std::vector<Plan> parts;
    if (d.full > 0) {
      rem_bounds[g] = d.full_bounds;
      parts.push_back(
          Plan::MakeLoop(d.full, /*da_bits=*/0, ldb_bits,
                         PadFrom(loops, idx + 1, is_padding, rem_bounds)));
    }
    if (d.rem > 0) {
      rem_bounds[g] = d.rem_bounds;
      parts.push_back(
          Plan::MakeOffset(/*da_bits=*/0, d.full * ldb_bits,
                           PadFrom(loops, idx + 1, is_padding, rem_bounds)));
    }
    if (d.tail < d.ext) {
      const bool tail_is_pad = is_padding || d.tail_bounds.valid == 0;
      const bool split_last = d.last_alloc < d.tail_bounds.alloc;
      const int64_t tail_end = split_last ? (d.ext - 1) : d.ext;
      if (d.tail < tail_end) {
        rem_bounds[g] = d.tail_bounds;
        parts.push_back(Plan::MakeOffset(
            /*da_bits=*/0, d.tail * ldb_bits,
            Plan::MakeLoop(tail_end - d.tail, /*da_bits=*/0, ldb_bits,
                           PadFrom(loops, idx + 1, tail_is_pad, rem_bounds))));
      }
      if (split_last) {
        rem_bounds[g] = GroupBounds{0, d.last_alloc};
        parts.push_back(Plan::MakeOffset(
            /*da_bits=*/0, (d.ext - 1) * ldb_bits,
            PadFrom(loops, idx + 1, /*is_padding=*/true, rem_bounds)));
      }
    }
    return Plan::MakeSeq(std::move(parts));
  }

  // Builds the `Fill1D` padding plan for unused slots inside partial output
  // tiles of `chunk_loops[start_idx..]`, using `rem_bounds` to track remaining
  // `{valid, alloc}` bounds from enclosing loops in
  // `chunk_loops[0..start_idx)`.
  //
  // For example, a partial row-major 8x128 tile with 3 valid rows and 5 valid
  // columns has an L-shaped padding region. We cut the L horizontally so the
  // bottom rectangle spans full rows and coalesces into a single Fill1D:
  //
  //        col 0    col 5              col 128
  //          +--------+-------------------+
  //    row 0 | valid  |    padding (1)    |  Loop(3, Fill1D(123))
  //          |  3x5   |       3x123       |
  //    row 3 +--------+-------------------+
  //          |        padding (2)         |  Fill1D(5*128)
  //          |           5x128            |
  //    row 8 +----------------------------+
  //
  // Sorting the chunk's loops from largest to smallest output stride gives this
  // cut in N dimensions, and `Plan::MakeLoop` collapses contiguous inner
  // padding loops into a single `Fill1D`.
  Plan BuildPadding(size_t start_idx,
                    std::vector<GroupBounds>& rem_bounds) const {
    std::vector<PadLoop> loops;
    loops.reserve(chunk_loops.size() - start_idx);
    for (size_t i = start_idx; i < chunk_loops.size(); ++i) {
      if (chunk_loops[i].ldb != 0) {
        loops.push_back({chunk_loops[i], chunk_spans[i]});
      }
    }
    absl::c_sort(loops, [](const PadLoop& a, const PadLoop& b) {
      return std::make_tuple(a.loop.ldb, a.loop.unit_size) >
             std::make_tuple(b.loop.ldb, b.loop.unit_size);
    });
    // Collapse adjacent cache-blocked pairs of the same group (where `outer`
    // is a uniform strip-mine of `inner` with no intervening `unit_size`) so
    // their padding stays one `Fill1D`.
    size_t out = 0;
    for (const PadLoop& l : loops) {
      if (out > 0 && loops[out - 1].loop.group_id == l.loop.group_id &&
          loops[out - 1].loop.unit_size == l.span &&
          loops[out - 1].loop.ldb * l.loop.unit_size ==
              l.loop.ldb * loops[out - 1].loop.unit_size) {
        loops[out - 1] = {l.loop, loops[out - 1].span};
      } else {
        loops[out++] = l;
      }
    }
    loops.resize(out);
    return PadFrom(loops, /*idx=*/0, /*is_padding=*/false, rem_bounds);
  }
};

// Builds the execution `Plan` for `chunk_id`.
Plan Planner::BuildChunkPlan(int chunk_id) const {
  std::vector<GroupBounds> bounds = chunk_bounds[chunk_id];
  for (const Loop& l : loop_order) {
    if (bounds[l.group_id].alloc == 0) {
      return Plan::MakeNoop();
    }
  }

  std::vector<Loop> loops = loop_order;
  if (num_chunk_planes > 1) {
    const bool out_planes = chunk_contiguity == ChunkContiguity::kOutput;
    const int64_t local_stride = out_planes ? output_chunk_size_bytes[chunk_id]
                                            : input_chunk_size_bytes[chunk_id];
    for (Loop& l : loops) {
      if (l.is_plane) {
        if (out_planes) {
          l.ldb = local_stride;
        } else {
          l.lda = local_stride;
        }
      }
    }
  }
  DCHECK_OK(CheckLoopGroupInvariants(loops, bounds));

  const int input_elements_per_byte =
      (transformation == Transformation::kUnpackSubbyte)
          ? (8 / bits_per_element)
          : 1;
  const int output_elements_per_byte =
      (transformation == Transformation::kPackSubbyte) ? (8 / bits_per_element)
                                                       : 1;
  const bool did_split =
      CacheBlockLoops(loops, bounds, elem_size_in_bytes,
                      input_elements_per_byte, output_elements_per_byte);

  if (did_split || chunk_bounds.size() > 1 ||
      chunk_contiguity != ChunkContiguity::kNone) {
    for (Loop& l : loops) {
      l.contiguity = 0;
    }
    ChooseLoopOrder(loops, bounds, ChunkContiguity::kNone,
                    is_identity_permutation, elem_size_in_bytes,
                    input_elements_per_byte, output_elements_per_byte);
  }
  DCHECK_OK(CheckLoopGroupInvariants(loops, bounds));

  ChunkPlanBuilder builder(*this, loops, bounds);
  return builder.BuildTransfer(/*idx=*/0, bounds);
}

FlattenedPlan Planner::ToFlattenedPlan() {
  FlattenedPlan out;
  out.elem_size_in_bytes = elem_size_in_bytes;
  out.num_elems = num_elems;
  out.input_num_elems = InputNumElems();
  out.output_num_elems = OutputNumElems();
  out.input_chunk_offset_bytes = std::move(input_chunk_offset_bytes);
  out.output_chunk_offset_bytes = std::move(output_chunk_offset_bytes);
  out.input_chunk_iteration_offsets = std::move(input_chunk_iteration_offsets);
  out.output_chunk_iteration_offsets =
      std::move(output_chunk_iteration_offsets);
  out.input_chunk_size_bytes = std::move(input_chunk_size_bytes);
  out.output_chunk_size_bytes = std::move(output_chunk_size_bytes);
  out.max_input_chunk_size_bytes = max_input_chunk_size_bytes;
  out.max_output_chunk_size_bytes = max_output_chunk_size_bytes;
  out.num_chunk_planes = num_chunk_planes;
  out.chunk_plane_stride_bytes = chunk_plane_stride_bytes;
  out.chunk_ops = std::move(chunk_ops);
  out.scratch_size = scratch_size;
  return out;
}

absl::StatusOr<FlattenedPlan> BuildTransposePlan(const PlanOptions& o) {
  auto is_negative = [](int64_t d) { return d < 0; };
  if (absl::c_find_if(o.dims, is_negative) != o.dims.end()) {
    return InvalidArgument("dims must be non-negative, got %s",
                           absl::StrJoin(o.dims, ","));
  }
  if (o.permutation.size() != o.dims.size()) {
    return InvalidArgument(
        "dims and permutation must have equal sizes, got %d and %d",
        o.dims.size(), o.permutation.size());
  }
  if (!IsPermutation(o.permutation)) {
    return InvalidArgument("permutation argument is not valid, got: %s",
                           absl::StrJoin(o.permutation, ","));
  }
  if (o.num_threads < 1) {
    return InvalidArgument("num_threads argument must be >= 1, got: %d",
                           o.num_threads);
  }
  constexpr int64_t kMaxChunkAlignmentBytes = 32 * 1024;
  if (o.chunk_alignment_bytes < 1 ||
      o.chunk_alignment_bytes > kMaxChunkAlignmentBytes) {
    return InvalidArgument("chunk_alignment_bytes out of range, got: %d",
                           o.chunk_alignment_bytes);
  }
  if (o.chunk_alignment_bytes > 1 &&
      o.chunk_contiguity == ChunkContiguity::kNone) {
    return InvalidArgument(
        "chunk_alignment_bytes > 1 requires chunk_contiguity != kNone");
  }
  if (o.chunk_alignment_bytes > 1 &&
      o.chunk_contiguity == ChunkContiguity::kInput &&
      o.input_striding.has_value()) {
    return InvalidArgument(
        "chunk_alignment_bytes > 1 with kInput cannot be combined with "
        "input_striding");
  }
  int ndim = o.dims.size();
  if (o.chunk_leading_dim_as_planes) {
    if (ndim == 0) {
      return InvalidArgument(
          "chunk_leading_dim_as_planes requires at least one dimension");
    }
    if (o.chunk_contiguity == ChunkContiguity::kNone) {
      return InvalidArgument(
          "chunk_leading_dim_as_planes requires chunk_contiguity != kNone");
    }
    if (o.chunk_contiguity == ChunkContiguity::kInput &&
        o.input_striding.has_value()) {
      return InvalidArgument(
          "chunk_leading_dim_as_planes with kInput cannot be combined with "
          "input_striding");
    }
    if (o.src_bits_per_element.has_value() ||
        o.dest_bits_per_element.has_value()) {
      return InvalidArgument(
          "chunk_leading_dim_as_planes cannot be combined with sub-byte "
          "packing or unpacking");
    }
  }

  Planner plan;
  plan.num_chunks_requested = o.num_threads;
  plan.elem_size_in_bytes = o.elem_size_in_bytes;
  switch (o.elem_size_in_bytes) {
    case 1:
    case 2:
    case 4:
    case 8:
    case 16:
      break;
    default:
      return InvalidArgument("Unsupported elem_size_in_bytes=%d",
                             o.elem_size_in_bytes);
  }
  plan.num_elems = std::accumulate(o.dims.begin(), o.dims.end(), int64_t{1},
                                   std::multiplies<int64_t>());

  bool output_contiguity = o.chunk_contiguity == ChunkContiguity::kOutput;
  bool input_contiguity = o.chunk_contiguity == ChunkContiguity::kInput;

  std::vector<int64_t> b_dims = Permute(o.dims, o.permutation);
  ABSL_RETURN_IF_ERROR(ParseTilingSpecification(
      plan.elem_size_in_bytes, b_dims, o.output_tiling,
      /*outer_striding=*/std::nullopt,
      /*nonstandard_layout=*/output_contiguity || o.tile_padding.has_value() ||
          o.dest_bits_per_element.has_value(),
      plan.b_axes));

  // Parse the tile and stride specifications.
  ABSL_RETURN_IF_ERROR(ParseTilingSpecification(
      plan.elem_size_in_bytes, o.dims, o.input_tiling, o.input_striding,
      /*nonstandard_layout=*/o.input_striding.has_value() || input_contiguity ||
          o.src_bits_per_element.has_value(),
      plan.a_axes));

  // Sort the dimensions from slowest-varying (largest strides) to
  // fastest-varying (smallest strides).
  // Maps new input dim -> old input dim
  std::vector<int64_t> dim_order(ndim);
  absl::c_iota(dim_order, 0);

  absl::InlinedVector<int64_t, 4> outer_strides(ndim, 0);
  absl::InlinedVector<int64_t, 4> inner_strides(ndim, 0);
  for (const TiledAxis& axis : plan.a_axes) {
    if (axis.dim < 0) {
      continue;
    }
    if (!axis.is_inner) {
      outer_strides[axis.dim] = axis.stride;
    }
    if (axis.unit_size == 1 && (!axis.is_inner || axis.extent > 1)) {
      inner_strides[axis.dim] = axis.stride;
    }
  }
  auto cost = [&](int k) {
    const int64_t outer_stride = outer_strides[k];
    const int64_t inner_stride = inner_strides[k];
    // If there is a dimension with size equal to the element size, sort it
    // last. This ensures that we place any stride-1 dimension last.
    const bool is_stride1 = inner_stride == plan.elem_size_in_bytes;
    // If there are multiple stride-1 dimensions, we'd prefer the one that
    // matches the stride-1 dimension of the output.
    // Failing that, we'd just prefer the largest stride-1 dimension last.
    const bool is_trailing_dim_in_b = o.permutation.back() == k;

    // If we are applying ef57 conversion, we want an even-sized stride-1
    // dimension last.
    const bool ef57_even =
        (is_stride1 && o.transformation == Transformation::kF64ToEf57 &&
         o.dims[k] % 2 == 0);

    return std::make_tuple(is_stride1, -std::abs(outer_stride),
                           -std::abs(inner_stride), ef57_even,
                           is_trailing_dim_in_b, o.dims[k]);
  };
  absl::c_stable_sort(dim_order,
                      [&cost](int i, int j) { return cost(i) < cost(j); });

  // Apply permutation to all plan attributes
  // dim_order maps new input dim -> old input dim, we need its inverse to
  // compute the new permutation.
  auto inv_dim_order = InversePermutation(dim_order);
  plan.a_dims.reserve(ndim);
  plan.permutation.reserve(ndim);
  for (int i = 0; i < ndim; ++i) {
    int old_idx = dim_order[i];
    plan.a_dims.push_back(o.dims[old_idx]);
    plan.permutation.push_back(inv_dim_order[o.permutation[i]]);
  }
  for (TiledAxis& axis : plan.a_axes) {
    if (axis.dim >= 0) {
      axis.dim = inv_dim_order[axis.dim];
    }
  }
  if (o.chunk_leading_dim_as_planes) {
    const int a_dim = output_contiguity ? static_cast<int>(plan.permutation[0])
                                        : static_cast<int>(inv_dim_order[0]);
    const int b_dim =
        output_contiguity
            ? 0
            : static_cast<int>(InversePermutation(plan.permutation)[a_dim]);
    auto is_tiled_at = [](absl::Span<const TiledAxis> axes, int d) {
      return absl::c_any_of(axes, [d](const TiledAxis& a) {
        return a.dim == d && a.is_inner && a.extent > 1;
      });
    };
    if (is_tiled_at(plan.a_axes, a_dim) || is_tiled_at(plan.b_axes, b_dim)) {
      return InvalidArgument("Chunk plane dimension cannot be tiled");
    }
    if (plan.a_dims[a_dim] > std::numeric_limits<int>::max()) {
      return InvalidArgument("Chunk plane count overflows int");
    }
    plan.plane_a_dim = a_dim;
    plan.num_chunk_planes = static_cast<int>(plan.a_dims[a_dim]);
  }

  plan.a_is_tiled = HasNonTrivialTiling(plan.a_axes);
  plan.b_is_tiled = HasNonTrivialTiling(plan.b_axes);
  if (plan.a_is_tiled && plan.b_is_tiled) {
    return Unimplemented(
        "Only one of the input and output may have a non-trivial tiling, "
        "got tilings: %s and %s",
        FormatAxes(plan.a_axes), FormatAxes(plan.b_axes));
  }

  plan.bits_per_element = o.elem_size_in_bytes * 8;
  Transformation transformation = o.transformation;
  if (o.dest_bits_per_element.has_value() &&
      transformation == Transformation::kNone) {
    transformation = Transformation::kPackSubbyte;
  }
  if (o.src_bits_per_element.has_value() &&
      transformation == Transformation::kNone) {
    transformation = Transformation::kUnpackSubbyte;
  }
  plan.transformation = transformation;
  plan.chunk_contiguity = o.chunk_contiguity;
  plan.chunk_alignment_bytes = o.chunk_alignment_bytes;
  plan.tile_padding = o.tile_padding;

  auto validate_subbyte = [&](const char* op_name, const char* bits_name,
                              std::optional<int> bits_opt,
                              const char* other_name,
                              std::optional<int> other_opt) -> absl::Status {
    if (other_opt.has_value()) {
      return InvalidArgument("%s conversion cannot be combined with %s",
                             op_name, other_name);
    }
    if (o.elem_size_in_bytes != 1) {
      return InvalidArgument(
          "%s conversion requires an element size of 1 byte, got %d", op_name,
          o.elem_size_in_bytes);
    }
    if (!bits_opt.has_value()) {
      return InvalidArgument("%s conversion requires %s to be set", op_name,
                             bits_name);
    }
    int bits = *bits_opt;
    if (bits != 1 && bits != 2 && bits != 4) {
      return InvalidArgument(
          "%s conversion requires %s to be 1, 2, or 4, got %d", op_name,
          bits_name, bits);
    }
    plan.bits_per_element = bits;
    return absl::OkStatus();
  };
  switch (plan.transformation) {
    case Transformation::kNone:
      break;
    case Transformation::kF64ToEf57:
    case Transformation::kEf57ToF64: {
      if (o.dest_bits_per_element.has_value() ||
          o.src_bits_per_element.has_value()) {
        return InvalidArgument(
            "EF57 conversion cannot be combined with sub-byte bit widths");
      }
      if (o.elem_size_in_bytes != sizeof(float)) {
        return InvalidArgument(
            "EF57 conversion requires a element size of %d bytes, got %d",
            sizeof(float), o.elem_size_in_bytes);
      }
      const bool to_f64 = (plan.transformation == Transformation::kEf57ToF64);
      auto make_ef57_dim_error = [to_f64]() {
        return to_f64
                   ? InvalidArgument(
                         "EF57-to-F64 conversion requires a stride-%d "
                         "innermost output dimension whose size is a multiple "
                         "of 2",
                         sizeof(float))
                   : InvalidArgument(
                         "F64-to-EF57 conversion requires a stride-%d input "
                         "dimension whose size is a multiple of 2",
                         sizeof(float));
      };
      if (plan.a_dims.empty()) {
        return make_ef57_dim_error();
      }
      const int paired_dim = to_f64 ? plan.permutation.back() : (ndim - 1);
      const int b_paired_dim = to_f64 ? (ndim - 1)
                                      : static_cast<int>(InversePermutation(
                                            plan.permutation)[paired_dim]);
      // EF57 stores each f64 as an adjacent pair of 4-byte floats along an
      // even-sized dimension (`paired_dim` in A, `b_paired_dim` in B); verify
      // the f64 side has innermost stride 4 bytes and no odd tile splits pairs.
      const int64_t paired_stride =
          to_f64 ? InnermostStride(plan.b_axes, b_paired_dim)
                 : InnermostStride(plan.a_axes, paired_dim);
      if (plan.a_dims[paired_dim] % 2 != 0 || paired_stride != sizeof(float)) {
        return make_ef57_dim_error();
      }
      auto has_odd_tiling = [](absl::Span<const TiledAxis> axes, int dim) {
        // `a.unit_size * a.extent` is this level's tile size along `dim`.
        return absl::c_any_of(axes, [dim](const TiledAxis& a) {
          return a.dim == dim && a.is_inner && a.extent > 1 &&
                 (a.unit_size * a.extent) % 2 != 0;
        });
      };
      if (has_odd_tiling(plan.a_axes, paired_dim) ||
          has_odd_tiling(plan.b_axes, b_paired_dim)) {
        return InvalidArgument(
            "EF57 conversion requires even tiling on the paired dimension");
      }
      break;
    }
    case Transformation::kPackSubbyte:
      ABSL_RETURN_IF_ERROR(validate_subbyte(
          "Pack", "dest_bits_per_element", o.dest_bits_per_element,
          "src_bits_per_element", o.src_bits_per_element));
      if (plan.tile_padding.has_value()) {
        const uint8_t mask = (1u << plan.bits_per_element) - 1u;
        plan.tile_padding =
            static_cast<uint8_t>((*plan.tile_padding & mask) * (0xffu / mask));
      }
      break;
    case Transformation::kUnpackSubbyte:
      if (o.input_striding.has_value()) {
        return InvalidArgument(
            "src_bits_per_element cannot be combined with input_striding");
      }
      ABSL_RETURN_IF_ERROR(validate_subbyte(
          "Unpack", "src_bits_per_element", o.src_bits_per_element,
          "dest_bits_per_element", o.dest_bits_per_element));
      break;
  }
  if (o.chunk_leading_dim_as_planes && plan.num_chunk_planes > 0) {
    const int64_t plane_elems =
        (output_contiguity ? plan.OutputNumElems() : plan.InputNumElems()) /
        plan.num_chunk_planes;
    plan.chunk_plane_stride_bytes = plane_elems * plan.elem_size_in_bytes;
  }

  ABSL_RETURN_IF_ERROR(plan.Initialize());
  return plan.ToFlattenedPlan();
}

namespace {

// Splits `loop_order` into `num_chunks` slices, populating each chunk's 0-based
// `GroupBounds` (`chunk_bounds[chunk_id]`) and first-iteration byte offsets.
// At most one loop per group has `parallelism > 1` (the sole loop of an
// independent group, or the outermost loop of a partial group).
void PartitionLoops(int num_chunks, absl::Span<const Loop> loop_order,
                    absl::Span<const GroupBounds> group_bounds,
                    std::vector<std::vector<GroupBounds>>& chunk_bounds,
                    std::vector<int64_t>& input_chunk_iteration_offsets,
                    std::vector<int64_t>& output_chunk_iteration_offsets) {
  absl::InlinedVector<int64_t, 8> extents(loop_order.size());
  for (size_t i = 0; i < loop_order.size(); ++i) {
    extents[i] = LoopExtent(loop_order[i], loop_order, group_bounds);
  }
  chunk_bounds.assign(num_chunks, std::vector<GroupBounds>(group_bounds.begin(),
                                                           group_bounds.end()));
  input_chunk_iteration_offsets.assign(num_chunks, 0);
  output_chunk_iteration_offsets.assign(num_chunks, 0);
  for (int chunk_id = 0; chunk_id < num_chunks; ++chunk_id) {
    int task_id_remaining = chunk_id;
    int num_tasks_remaining = num_chunks;

    for (size_t i = 0; i < loop_order.size(); ++i) {
      const Loop& base_loop = loop_order[i];

      num_tasks_remaining /= base_loop.parallelism;
      const int task_id = task_id_remaining / num_tasks_remaining;
      task_id_remaining = task_id_remaining % num_tasks_remaining;
      if (base_loop.parallelism == 1) {
        continue;
      }

      DCHECK(CanParallelizeLoop(base_loop, loop_order, group_bounds));
      const int64_t iterations = extents[i];
      const int64_t blocks = CeilOfRatio(iterations, base_loop.chunk_step);
      const int64_t blocks_per_task =
          CeilOfRatio<int64_t>(blocks, base_loop.parallelism);

      const int64_t start = std::min(
          iterations, task_id * blocks_per_task * base_loop.chunk_step);
      const int64_t end = std::min(
          iterations, (task_id + 1) * blocks_per_task * base_loop.chunk_step);
      const int64_t count = end - start;
      const int g = base_loop.group_id;
      DCHECK_EQ(chunk_bounds[chunk_id][g], group_bounds[g]);
      const int64_t off = start * base_loop.unit_size;
      const int64_t span = count * base_loop.unit_size;
      chunk_bounds[chunk_id][g] = GroupBounds{
          std::clamp<int64_t>(group_bounds[g].valid - off, 0, span),
          std::clamp<int64_t>(group_bounds[g].alloc - off, 0, span),
      };
      input_chunk_iteration_offsets[chunk_id] += start * base_loop.lda;
      output_chunk_iteration_offsets[chunk_id] += start * base_loop.ldb;
    }
  }
}

}  // namespace

absl::Status Planner::Initialize() {
  if (num_elems == 0) {
    return absl::OkStatus();
  }
  // permutation maps dimensions of b to a
  // inverse_permutation maps dimensions of a to b
  std::vector<int64_t> inverse_permutation = InversePermutation(permutation);
  int ndim = static_cast<int>(a_dims.size());

  is_identity_permutation = true;
  for (int i = 0; i < ndim; ++i) {
    if (permutation[i] != i) {
      is_identity_permutation = false;
      break;
    }
  }

  // 1. Emit each dimension's loops in outer-to-inner tiling order, followed by
  //    any prepended size-1 tile dimensions (`dim < 0`). At most one of A and
  //    B is tiled.
  loop_order.clear();
  group_bounds.clear();
  group_bounds.reserve(ndim);
  // Tiled dimensions with a remainder share one `group_id` so inner loop
  // bounds stay coupled to the enclosing tile; evenly-divided dimensions give
  // each tiling level its own single-loop group (`unit_size = 1`) so
  // `ChooseLoopOrder` and `CoalesceLoops` can treat them independently.
  auto emit_dim_loops = [&](int64_t valid, absl::Span<const TiledAxis> dim_axes,
                            int64_t untiled_stride) {
    const int64_t t0 = dim_axes.front().unit_size;
    const int64_t alloc = dim_axes.front().extent * t0;
    const bool has_remainder = (valid != alloc);
    int shared_g = -1;
    if (has_remainder) {
      shared_g = static_cast<int>(group_bounds.size());
      group_bounds.push_back(GroupBounds{valid, alloc});
    }
    for (const TiledAxis& axis : dim_axes) {
      if (axis.extent == 1) {
        continue;
      }
      int g = shared_g;
      int64_t unit_size = axis.unit_size;
      if (!has_remainder) {
        g = static_cast<int>(group_bounds.size());
        group_bounds.push_back(GroupBounds{axis.extent, axis.extent});
        unit_size = 1;
      }
      const int64_t stride_a =
          a_is_tiled ? axis.stride : (untiled_stride * axis.unit_size);
      const int64_t stride_b =
          a_is_tiled ? (untiled_stride * axis.unit_size) : axis.stride;
      loop_order.push_back(Loop{/*group_id=*/g, /*unit_size=*/unit_size,
                                /*lda=*/stride_a, /*ldb=*/stride_b});
    }
  };
  absl::Span<const TiledAxis> tiled_axes = a_is_tiled ? a_axes : b_axes;
  absl::Span<const TiledAxis> untiled_axes = a_is_tiled ? b_axes : a_axes;
  absl::InlinedVector<absl::InlinedVector<TiledAxis, 4>, 4> axes_by_dim(ndim);
  absl::InlinedVector<absl::InlinedVector<TiledAxis, 4>, 2> synth_axes;
  for (const TiledAxis& axis : tiled_axes) {
    if (axis.dim >= 0) {
      axes_by_dim[axis.dim].push_back(axis);
    } else {
      const size_t idx = static_cast<size_t>(-1 - axis.dim);
      if (idx >= synth_axes.size()) {
        synth_axes.resize(idx + 1);
      }
      synth_axes[idx].push_back(axis);
    }
  }
  absl::InlinedVector<int64_t, 4> untiled_strides(ndim, 0);
  for (const TiledAxis& axis : untiled_axes) {
    if (axis.dim >= 0 && !axis.is_inner) {
      untiled_strides[axis.dim] = axis.stride;
    }
  }
  for (int i = 0; i < ndim; ++i) {
    const int b_dim = inverse_permutation[i];
    const size_t before = loop_order.size();
    emit_dim_loops(a_dims[i], axes_by_dim[a_is_tiled ? i : b_dim],
                   untiled_strides[a_is_tiled ? b_dim : i]);
    if (num_chunk_planes > 1 && i == plane_a_dim) {
      DCHECK_EQ(loop_order.size(), before + 1);
      loop_order.back().is_plane = true;
    }
  }
  for (int s = static_cast<int>(synth_axes.size()) - 1; s >= 0; --s) {
    emit_dim_loops(/*valid=*/1, synth_axes[s], /*untiled_stride=*/0);
  }

  auto loops_to_string = [](absl::Span<const Loop> loops) {
    return absl::StrJoin(loops, "\n  ", [](std::string* out, const Loop& l) {
      absl::StrAppend(out, l.ToString());
    });
  };

  // 2. Drop size-1 loops and merge back-to-back contiguous loops BEFORE
  //    choosing the inner leaf operation, so leaf selection sees the real
  //    contiguous run lengths (for example, two full tiles of 3 on a size-6
  //    dimension merge back into a single loop of 6).
  VLOG(5) << "Before RemoveTrivialLoops: " << loops_to_string(loop_order);
  RemoveTrivialLoops(loop_order, group_bounds);
  if (loop_order.empty()) {
    const int g = static_cast<int>(group_bounds.size());
    group_bounds.push_back(GroupBounds{1, 1});
    loop_order.push_back(Loop{/*group_id=*/g, /*unit_size=*/1,
                              /*lda=*/elem_size_in_bytes,
                              /*ldb=*/elem_size_in_bytes});
  }
  VLOG(5) << "After RemoveTrivialLoops: " << loops_to_string(loop_order);
  CoalesceLoops(loop_order, group_bounds);
  DCHECK_OK(CheckLoopGroupInvariants(loop_order, group_bounds));
  VLOG(5) << "After CoalesceLoops: " << loops_to_string(loop_order);

  // Locate the stride-1 loops in B and A. Prefer a loop with > 1 valid element
  // over a size-1 partial-tile loop whose stride happens to equal
  // `elem_size_in_bytes` (for example, `bf16[1, 768]` with `(2, 128)(2, 1)`),
  // so vectorized interleave/deinterleave runs across the 768 elements instead
  // of 768 1-element `memcpy` calls.
  auto find_stride1_loop = [&](int64_t Loop::* stride, int required_align) {
    int fallback = -1;
    int any = -1;
    for (int i = static_cast<int>(loop_order.size()) - 1; i >= 0; --i) {
      if (loop_order[i].*stride == elem_size_in_bytes) {
        const int64_t trip =
            MaxValidTripCount(loop_order[i], loop_order, group_bounds);
        if (trip > 1 && trip % required_align == 0) {
          return i;
        }
        if (fallback < 0 && trip % required_align == 0) {
          fallback = i;
        }
        if (any < 0) {
          any = i;
        }
      }
    }
    return fallback >= 0 ? fallback : any;
  };
  const int b_req_align =
      (transformation == Transformation::kEf57ToF64) ? 2 : 1;
  const int a_req_align =
      (transformation == Transformation::kF64ToEf57) ? 2 : 1;
  // `loop_b_idx` can be -1 for a 0D input with non-trivial `input_tiling`
  // (e.g. `dims = {}`, `input_tiling = {{128}}`), where the only loop is the
  // prepended input-tile axis with `ldb = 0`.
  int loop_b_idx = find_stride1_loop(&Loop::ldb, b_req_align);

  const int64_t b_trip =
      (loop_b_idx >= 0)
          ? MaxValidTripCount(loop_order[loop_b_idx], loop_order, group_bounds)
          : 0;
  int loop_a_idx =
      (loop_b_idx >= 0 && loop_order[loop_b_idx].lda == elem_size_in_bytes &&
       b_trip > 1 && b_trip % a_req_align == 0)
          ? loop_b_idx
          : find_stride1_loop(&Loop::lda, a_req_align);

  // Returns true if every row/tile of the sub-byte buffer starts on a whole
  // byte boundary, so the inner transpose loops can pack or unpack in place.
  // A single flat untiled 1D dimension is always okay even if its length is
  // odd because there is no next row to collide with.
  auto is_subbyte_aligned = [&](int inner_idx, bool is_tiled, bool for_b) {
    if (inner_idx < 0) {
      return false;
    }
    const int elements_per_byte = 8 / bits_per_element;
    const Loop& inner = loop_order[inner_idx];
    bool has_other = false;
    for (int i = 0; i < static_cast<int>(loop_order.size()); ++i) {
      const int64_t stride = for_b ? loop_order[i].ldb : loop_order[i].lda;
      if (i != inner_idx && stride != 0) {
        if (i > inner_idx && loop_order[i].group_id == inner.group_id) {
          return false;
        }
        if (stride % elements_per_byte != 0) {
          return false;
        }
        has_other = true;
      }
    }
    const int64_t inner_extent = LoopExtent(inner, loop_order, group_bounds);
    return (inner_extent % elements_per_byte == 0 &&
            (is_tiled ||
             group_bounds[inner.group_id].valid % elements_per_byte == 0)) ||
           (!is_tiled && !has_other);
  };
  // When sub-byte rows start mid-byte, plan the transpose as a single plain
  // 1-byte chunk in a temporary buffer, then wrap it in one flat pack/unpack
  // pass via `Plan::Pipe` below.
  Transformation unaligned_subbyte = Transformation::kNone;
  const bool had_tile_padding = tile_padding.has_value();
  if (transformation == Transformation::kPackSubbyte &&
      !is_subbyte_aligned(loop_b_idx, b_is_tiled, /*for_b=*/true)) {
    unaligned_subbyte = Transformation::kPackSubbyte;
    transformation = Transformation::kNone;
    num_chunks_requested = 1;
    // Zero-fill any partial output tiles in the temporary buffer so the flat
    // pack pass does not read uninitialized bytes.
    if (!tile_padding.has_value()) {
      tile_padding = 0;
    }
  } else if (transformation == Transformation::kUnpackSubbyte &&
             !is_subbyte_aligned(loop_a_idx, a_is_tiled, /*for_b=*/false)) {
    unaligned_subbyte = Transformation::kUnpackSubbyte;
    transformation = Transformation::kNone;
    num_chunks_requested = 1;
  }

  // Set chunk-partitioning granularity (`Loop::chunk_step`) on the stride-1
  // axes: keep sub-byte chunks byte-aligned, ef57 chunks float-pair-aligned,
  // and 2D transpose chunks aligned to 64-byte cache lines
  // (`kMaxOuterBlockSizeBytes`). Kernel selection itself is deferred to
  // `OptimizePlan` below.
  const int input_elements_per_byte =
      (transformation == Transformation::kUnpackSubbyte)
          ? (8 / bits_per_element)
          : 1;
  const int output_elements_per_byte =
      (transformation == Transformation::kPackSubbyte) ? (8 / bits_per_element)
                                                       : 1;
  auto element_alignment = [&](bool for_output) -> int {
    if (for_output) {
      if (transformation == Transformation::kEf57ToF64) {
        return 2;
      }
      return output_elements_per_byte;
    }
    if (transformation == Transformation::kF64ToEf57) {
      return 2;
    }
    return input_elements_per_byte;
  };
  const int input_align = element_alignment(/*for_output=*/false);
  const int output_align = element_alignment(/*for_output=*/true);
  if (loop_a_idx >= 0 && loop_a_idx == loop_b_idx) {
    loop_order[loop_a_idx].chunk_step = std::max(input_align, output_align);
  } else {
    const int64_t cacheline_elems =
        std::max<int64_t>(1, kMaxOuterBlockSizeBytes / elem_size_in_bytes);
    auto align_axis = [&](Loop& l, int64_t align) {
      const int64_t trip = MaxValidTripCount(l, loop_order, group_bounds);
      l.chunk_step = RoundUpTo<int64_t>(std::min(trip, cacheline_elems), align);
    };
    if (loop_b_idx >= 0) {
      align_axis(loop_order[loop_b_idx], output_align);
    }
    if (loop_a_idx >= 0) {
      align_axis(loop_order[loop_a_idx], input_align);
    }
  }
  if (chunk_alignment_bytes > 1) {
    const bool out_contig = chunk_contiguity == ChunkContiguity::kOutput;
    const int64_t align_units =
        chunk_alignment_bytes *
        (out_contig ? output_elements_per_byte : input_elements_per_byte);
    for (Loop& l : loop_order) {
      const int64_t stride = out_contig ? l.ldb : l.lda;
      if (!l.is_plane && stride > 0) {
        // Every interior chunk boundary sits at `k * l.chunk_step`, advancing
        // the contiguous buffer by `k * l.chunk_step * stride` units; make
        // `l.chunk_step` a multiple of `align_units / gcd(stride, align_units)`
        // so that product is always divisible by `align_units`.
        const int64_t step_align = align_units / std::gcd(stride, align_units);
        l.chunk_step = std::min(LoopExtent(l, loop_order, group_bounds),
                                std::lcm(l.chunk_step, step_align));
      }
    }
  }

  // Identify contiguous loops for chunk scheduling.
  // Loops with smallest strides in the contiguous buffer form the contiguous
  // region. Accumulate loops until their combined iteration count reaches
  // the target chunk size.
  IdentifyContiguousLoops();
  ChooseLoopOrder(loop_order, group_bounds, chunk_contiguity,
                  is_identity_permutation, elem_size_in_bytes,
                  input_elements_per_byte, output_elements_per_byte);

  // It is a required invariant of the loop order that inner tile levels always
  // appear after any enclosing loop of the same dimension. This is enforced
  // by the hard constraint in ChooseLoopOrder.

  int num_chunks = ChooseParallelizationStrategy();
  VLOG(5) << "After ChooseParallelizationStrategy num_chunks=" << num_chunks
          << " loops: " << loops_to_string(loop_order);
  PartitionLoops(num_chunks, loop_order, group_bounds, chunk_bounds,
                 input_chunk_iteration_offsets, output_chunk_iteration_offsets);
  ComputeChunkSizes();
  VLOG(8) << "Before plan build: " << ToString();
  chunk_ops.resize(num_chunks);
  scratch_size = 0;
  std::vector<std::string> vlog_plans;
  const bool vlog_plan = VLOG_IS_ON(5);
  if (vlog_plan) {
    vlog_plans.reserve(num_chunks);
  }
  for (int chunk_id = 0; chunk_id < num_chunks; ++chunk_id) {
    Plan chunk_plan = OptimizePlan(BuildChunkPlan(chunk_id), a_is_tiled,
                                   b_is_tiled, tile_padding);
    if (unaligned_subbyte != Transformation::kNone && !chunk_plan.IsNoop()) {
      DCHECK_EQ(num_chunks, 1);
      if (unaligned_subbyte == Transformation::kPackSubbyte) {
        const int elements_per_byte = 8 / bits_per_element;
        const int64_t unpacked_elems = OutputNumElems();
        const int64_t pack_elems =
            had_tile_padding
                ? RoundUpTo<int64_t>(unpacked_elems, elements_per_byte)
                : unpacked_elems;
        if (pack_elems > unpacked_elems) {
          chunk_plan = Plan::MakeSeq(
              std::move(chunk_plan),
              Plan::MakeOffset(
                  0, unpacked_elems * 8,
                  Plan::MakeFill1D((pack_elems - unpacked_elems) * 8,
                                   *tile_padding)));
        }
        chunk_plan =
            Plan::MakePipe(pack_elems, std::move(chunk_plan),
                           Plan::MakePackSubbyte(bits_per_element, pack_elems));
      } else {
        DCHECK(unaligned_subbyte == Transformation::kUnpackSubbyte);
        const int64_t unpacked_elems = InputNumElems();
        chunk_plan = Plan::MakePipe(
            unpacked_elems,
            Plan::MakeUnpackSubbyte(bits_per_element, unpacked_elems),
            std::move(chunk_plan));
      }
    }
    if (vlog_plan) {
      std::string s = "thread:\n";
      chunk_plan.Format(/*indent=*/4, &s);
      vlog_plans.push_back(std::move(s));
    }
    if (HasUnpairedEf57(chunk_plan)) {
      return InvalidArgument(
          "EF57 conversion could not pair float elements for the requested "
          "layout");
    }
    const int64_t chunk_scratch = FlattenPlan(chunk_plan, chunk_ops[chunk_id]);
    scratch_size = std::max(scratch_size, chunk_scratch);
  }
  if (unaligned_subbyte != Transformation::kNone) {
    DCHECK_EQ(num_chunks, 1);
    const int elements_per_byte = 8 / bits_per_element;
    auto scale_chunk = [&](std::vector<int64_t>& offsets,
                           std::vector<int64_t>& iter_offsets,
                           std::vector<int64_t>& sizes, int64_t& max_size) {
      DCHECK_EQ(offsets[0] % elements_per_byte, 0);
      DCHECK_EQ(iter_offsets[0] % elements_per_byte, 0);
      offsets[0] /= elements_per_byte;
      iter_offsets[0] /= elements_per_byte;
      sizes[0] = CeilOfRatio<int64_t>(sizes[0], elements_per_byte);
      max_size = sizes[0];
    };
    if (unaligned_subbyte == Transformation::kPackSubbyte) {
      scale_chunk(output_chunk_offset_bytes, output_chunk_iteration_offsets,
                  output_chunk_size_bytes, max_output_chunk_size_bytes);
    } else {
      scale_chunk(input_chunk_offset_bytes, input_chunk_iteration_offsets,
                  input_chunk_size_bytes, max_input_chunk_size_bytes);
    }
  }

  if (vlog_plan) {
    VLOG(5) << "Final plan: " << ToString(vlog_plans);
  }
  return absl::OkStatus();
}

namespace {

constexpr int64_t kL1BlockBits = kMaxOuterBlockSizeBytes * 8;

// Returns `stride * unit_bits` when `stride` is a positive sub-cache-line step,
// or `kL1BlockBits` otherwise (including zero/negative strides and large
// strides that might overflow `stride * unit_bits`).
int64_t ClampedL1StrideBits(int64_t stride, int unit_bits) {
  return (stride > 0 && stride < kL1BlockBits / unit_bits)
             ? (stride * unit_bits)
             : kL1BlockBits;
}

// Power-of-two trip count covering up to one 64-byte cache line
// (`kL1BlockBits`) along a loop's narrow stride `min_bits`, capped at
// `kMaxOuterBlockSizeBytes` (64) so 1/2/4-bit sub-byte loops get 64
// (byte-aligned) and every `<= 32 B` stride gets an even power of two
// (preserving ef57 float-pair and sub-byte alignment).
int64_t L1BlockFactor(int64_t min_bits) {
  DCHECK_GT(min_bits, 0);
  DCHECK_LT(min_bits, kL1BlockBits);
  return static_cast<int64_t>(std::bit_floor(static_cast<uint64_t>(
      std::min<int64_t>(kMaxOuterBlockSizeBytes, kL1BlockBits / min_bits))));
}

// Returns the index of the innermost loop sharing a contiguous stride-1 axis in
// both A and B (`unit_size == 1`, `lda == ldb == elem_size_in_bytes`, trip
// count > 1), or -1 if none exists.
int FindContiguousLeaf(absl::Span<const Loop> loops,
                       absl::Span<const GroupBounds> bounds,
                       int64_t elem_size_in_bytes) {
  if (elem_size_in_bytes <= 0) {
    return -1;
  }
  for (int i = static_cast<int>(loops.size()) - 1; i >= 0; --i) {
    const Loop& l = loops[i];
    if (l.unit_size == 1 && l.lda == elem_size_in_bytes &&
        l.ldb == elem_size_in_bytes &&
        (bounds.empty() || MaxValidTripCount(l, loops, bounds) > 1)) {
      return i;
    }
  }
  return -1;
}

// Returns true when `loops[leaf]` spans more than 16 bytes (a wide contiguous
// copy/pack/unpack row, rather than a small shared inner axis up to 16 bytes
// whose enclosing loops still step inside a single 64-byte cache line).
bool IsWideContiguousLeaf(absl::Span<const Loop> loops,
                          absl::Span<const GroupBounds> bounds, int leaf,
                          int min_unit_bits) {
  if (leaf < 0) {
    return false;
  }
  if (bounds.empty()) {
    return true;
  }
  constexpr int64_t kMaxSmallLeafBits = 16 * 8;
  const int64_t step_bits = loops[leaf].lda * min_unit_bits;
  return step_bits > kMaxSmallLeafBits ||
         MaxValidTripCount(loops[leaf], loops, bounds) >
             kMaxSmallLeafBits / step_bits;
}

}  // namespace

void ChooseLoopOrder(std::vector<Loop>& loop_order,
                     absl::Span<const GroupBounds> bounds,
                     ChunkContiguity chunk_contiguity,
                     bool is_identity_permutation, int64_t elem_size_in_bytes,
                     int input_elements_per_byte,
                     int output_elements_per_byte) {
  // Loop order heuristic: try to make loops with small strides innermost.
  // Greedily picks loops from slowest-varying (outer) to fastest-varying
  // (inner), preserving each `group_id`'s outer-to-inner tiling order as the
  // sole hard constraint and ordering eligible loops into three buckets:
  //   bucket 0: outer loops whose A and B strides are both >= 64 bytes
  //             (`kL1BlockBits`, or zero-stride, or all non-leaf loops when a
  //             wide > 16 B contiguous leaf loop is present)
  //   bucket 1: sub-cache-line loops (`min(da, db) < 512b`), ordered from
  //             larger `min_bits` down to smaller `min_bits` (so the narrowest
  //             transposed axes naturally sit innermost for `OptimizePlan`)
  //   bucket 2: shared contiguous inner loop (`lda == ldb == elem_size`), kept
  //             dead-innermost so `MakeLoop` folds it into a single 1D leaf
  DCHECK_EQ(8 % input_elements_per_byte, 0);
  DCHECK_EQ(8 % output_elements_per_byte, 0);
  const int n = static_cast<int>(loop_order.size());
  const int a_unit_bits = 8 / input_elements_per_byte;
  const int b_unit_bits = 8 / output_elements_per_byte;
  const int leaf = FindContiguousLeaf(loop_order, bounds, elem_size_in_bytes);
  const bool has_wide_leaf = IsWideContiguousLeaf(
      loop_order, bounds, leaf, std::min(a_unit_bits, b_unit_bits));
  const bool use_l1_bucket = elem_size_in_bytes > 0 && !has_wide_leaf &&
                             !bounds.empty() &&
                             chunk_contiguity == ChunkContiguity::kNone;
  absl::InlinedVector<int, 8> bucket(n, 0);
  for (int i = 0; i < n; ++i) {
    const Loop& l = loop_order[i];
    if (i == leaf) {
      bucket[i] = 2;
    } else if (use_l1_bucket &&
               std::min(ClampedL1StrideBits(l.lda, a_unit_bits),
                        ClampedL1StrideBits(l.ldb, b_unit_bits)) <
                   kL1BlockBits) {
      bucket[i] = 1;
    }
  }

  struct Candidate {
    Loop loop;
    // Fixed depth within `loop.group_id`: count of earlier loops in the same
    // group. Used as a tie-breaker so outer loops precede inner loops on equal
    // cache-miss cost.
    int depth = 0;
    int bucket = 0;
    int64_t min_bits = 0;
    // Effective step strides (in element-byte units) for cache-line miss
    // scoring: for a sub-cache-line (bucket-1) loop, its strictly narrower side
    // is scaled by `L1BlockFactor(min_bits)` (up to one 64-byte cache line,
    // distinguishing e.g. a 64 B unpacked step from a 32 B 4-bit step).
    int64_t step_lda = 0;
    int64_t step_ldb = 0;
    // Per-row strides (in element-byte units) for the 4 KiB page penalty: equal
    // to `abs(lda)` / `abs(ldb)`, except on the outer half of an L1-blocked
    // transpose axis (e.g. `Loop(2, da=64, db=8192)` over a `32 x 32` tile with
    // `ldb = 256`), whose 32 rows are spaced `256` bytes apart (sharing pages)
    // rather than jumping `8192` bytes per row.
    int64_t page_lda = 0;
    int64_t page_ldb = 0;
  };
  absl::InlinedVector<Candidate, 8> remaining;
  remaining.reserve(n);
  for (int i = 0; i < n; ++i) {
    const Loop& l = loop_order[i];
    int depth = 0;
    int cand_bucket = bucket[i];
    int64_t min_bits = 0;
    int64_t step_lda = std::abs(l.lda);
    int64_t step_ldb = std::abs(l.ldb);
    if (cand_bucket == 1) {
      const int64_t a_bits = ClampedL1StrideBits(l.lda, a_unit_bits);
      const int64_t b_bits = ClampedL1StrideBits(l.ldb, b_unit_bits);
      min_bits = std::min(a_bits, b_bits);
      const int64_t trip = MaxValidTripCount(l, loop_order, bounds);
      const int64_t block = std::min(trip, L1BlockFactor(min_bits));
      if (a_bits < b_bits) {
        step_lda *= block;
        // When explicit input striding gives two loops the same narrow `lda`,
        // keep an even-trip loop inside an odd duplicate (preserving ef57
        // float-pair lowering).
        auto is_even = [&](const Loop& x) {
          return bounds[x.group_id].valid % 2 == 0 &&
                 MaxValidTripCount(x, loop_order, bounds) % 2 == 0;
        };
        if (!is_even(l) && absl::c_any_of(loop_order, [&](const Loop& o) {
              return o.lda == l.lda && is_even(o);
            })) {
          ++min_bits;
        }
      } else if (b_bits < a_bits) {
        step_ldb *= block;
      }
    }
    int64_t page_lda = step_lda;
    int64_t page_ldb = step_ldb;
    const bool is_l1_tile =
        std::abs(l.lda) <= kMaxOuterBlockSizeBytes * input_elements_per_byte ||
        std::abs(l.ldb) <= kMaxOuterBlockSizeBytes * output_elements_per_byte;
    for (int j = 0; j < n; ++j) {
      const Loop& other = loop_order[j];
      if (other.group_id == l.group_id && j < i) {
        ++depth;
      } else if (is_l1_tile && bucket[j] == 1 && other.group_id == l.group_id &&
                 other.unit_size < l.unit_size) {
        const int64_t f = l.unit_size / other.unit_size;
        if (l.unit_size == other.unit_size * f && l.lda == other.lda * f &&
            l.ldb == other.ldb * f) {
          cand_bucket = 0;
          min_bits = 0;
          step_lda = std::abs(l.lda);
          step_ldb = std::abs(l.ldb);
          page_lda = std::abs(other.lda);
          page_ldb = std::abs(other.ldb);
        }
      }
    }
    remaining.push_back(Candidate{l, depth, cand_bucket, min_bits, step_lda,
                                  step_ldb, page_lda, page_ldb});
  }
  loop_order.clear();
  loop_order.reserve(remaining.size());

  // Computes a sort key for each candidate loop:
  //   <bucket, inner_stride_order, contiguity, -miss_cost, depth, -min_stride>
  // Lexicographical ordering selects the smallest tuple first, placing that
  // loop into an outer position (from slowest-varying to fastest-varying):
  // 1. Bucket (0: >= 64 B outer, 1: < 64 B ordered by `-min_bits`, 2: shared
  //    contiguous inner leaf).
  // 2. Contiguity category (non-contiguous loops placed in outer loops).
  // 3. Primary cost: cache-line misses (higher miss cost placed in outer
  //    loops).
  // 4. Group depth: prefer outer loops before inner loops on ties.
  // 5. Secondary tie-breaker: when cache misses and depth tie, the loop
  //    with larger minimum stride goes outer to favor better locality in at
  //    least one buffer for the inner loop.
  auto soft_cost = [&](const Candidate& cand)
      -> std::tuple<int, int64_t, int, double, int, double> {
    const Loop& l = cand.loop;
    const int64_t inner_order = (cand.bucket == 1) ? -cand.min_bits : 0;
    const double a_bytes =
        static_cast<double>(cand.step_lda) / input_elements_per_byte;
    const double b_bytes =
        static_cast<double>(cand.step_ldb) / output_elements_per_byte;

    switch (chunk_contiguity) {
      case ChunkContiguity::kOutput:
        return std::make_tuple(
            cand.bucket, inner_order, 0,
            -static_cast<double>(std::abs(l.ldb)) / output_elements_per_byte,
            cand.depth, 0.0);
      case ChunkContiguity::kInput:
        return std::make_tuple(
            cand.bucket, inner_order, 0,
            -static_cast<double>(std::abs(l.lda)) / input_elements_per_byte,
            cand.depth, 0.0);
      case ChunkContiguity::kNone: {
        constexpr double kOutputPenalty = 1.01;
        const double min_stride =
            std::min<double>(a_bytes * kOutputPenalty, b_bytes);

        // For identity permutations with a wide contiguous copy leaf, preserve
        // the baseline std::min cost to keep 2D layout tile pairings intact.
        if (is_identity_permutation && has_wide_leaf) {
          return std::make_tuple(cand.bucket, inner_order, l.contiguity,
                                 -min_stride, 0, 0.0);
        }

        // Model the memory traffic of placing this loop in an inner position
        // based on the count of cache lines missed (bytes pulled from L2 to
        // L1). Memory transfers occur at cache-line granularity (128-byte cache
        // line pairs on modern CPUs like AMD Zen 3/4).
        // - Strides < 128 bytes share cache lines across iterations (spatial
        //   reuse).
        // - Strides >= 128 bytes incur a full cache-line miss per iteration.
        constexpr double kCacheLineBytes = 128.0;
        constexpr double kPageBytes = 4096.0;
        constexpr double kPagePenalty = 0.25;

        const double page_a =
            static_cast<double>(cand.page_lda) / input_elements_per_byte;
        const double page_b =
            static_cast<double>(cand.page_ldb) / output_elements_per_byte;
        const double misses_a =
            std::min(1.0, a_bytes / kCacheLineBytes) +
            kPagePenalty * std::min(1.0, page_a / kPageBytes);
        const double misses_b =
            std::min(1.0, b_bytes / kCacheLineBytes) +
            kPagePenalty * std::min(1.0, page_b / kPageBytes);
        const double base_cost = misses_a + misses_b * kOutputPenalty;

        // Break ties among loops with full cache-line misses using group depth
        // and minimum stride across both buffers.
        return std::make_tuple(cand.bucket, inner_order, l.contiguity,
                               -base_cost, cand.depth, -min_stride);
      }
    }
  };

  while (!remaining.empty()) {
    int best_idx = -1;
    for (int i = 0; i < remaining.size(); ++i) {
      const Loop& l = remaining[i].loop;

      // Hard constraint: preserve each group's outer-to-inner tiling order.
      auto is_enclosing = [&](const Candidate& r) {
        return r.loop.group_id == l.group_id && r.depth < remaining[i].depth;
      };
      if (absl::c_any_of(remaining, is_enclosing)) {
        continue;
      }

      if (best_idx == -1 ||
          soft_cost(remaining[i]) < soft_cost(remaining[best_idx])) {
        best_idx = i;
      }
    }
    CHECK_NE(best_idx, -1);
    loop_order.push_back(std::move(remaining[best_idx].loop));
    remaining.erase(remaining.begin() + best_idx);
  }

  VLOG(5) << "After loop ordering sort: "
          << absl::StrJoin(loop_order, ", ",
                           [](std::string* out, const Loop& l) {
                             absl::StrAppend(out, l.ToString());
                           });
}

int Planner::ChooseParallelizationStrategy() {
  int available_parallelism = num_chunks_requested;

  // Compute the number of iterations in `loop`.
  auto loop_size = [&](const Loop& loop) {
    return (tile_padding.has_value() && b_is_tiled)
               ? LoopExtent(loop, loop_order, group_bounds)
               : MaxValidTripCount(loop, loop_order, group_bounds);
  };
  auto loop_iterations = [&](const Loop& loop) {
    return CeilOfRatio<int64_t>(loop_size(loop), loop.chunk_step);
  };

  // Estimate the number of bytes each iteration of each loop processes.
  absl::InlinedVector<int64_t, 4> work_in_bytes(loop_order.size());
  int64_t acc = elem_size_in_bytes;
  for (const Loop& l : loop_order) {
    acc *= l.chunk_step;
  }
  auto work_it = work_in_bytes.rbegin();
  for (auto it = loop_order.rbegin(); it != loop_order.rend(); ++it) {
    *work_it++ = acc;
    acc = (acc / it->chunk_step) * loop_size(*it);
  }
  VLOG(7) << "Per-loop iteration work in bytes: "
          << absl::StrJoin(work_in_bytes, ",");

  // Heuristic that attempts to parallelize the outermost loops, down to a
  // minimum per-thread number of bytes processed.
  int num_chunks = 1;
  for (size_t i = 0; i < loop_order.size(); ++i) {
    Loop& loop = loop_order[i];
    CHECK_GE(available_parallelism, 1);

    const int64_t iterations_without_blocking =
        LoopExtent(loop, loop_order, group_bounds);
    const int64_t iterations = loop_iterations(loop);

    // Contiguous loops must not be parallelized to maintain chunk contiguity.
    // In partial groups, skip loops that cannot be split without creating
    // pure-padding or mid-tile chunks.
    if (loop.is_plane) {
      loop.parallelism = 1;
      continue;
    }
    if (loop.contiguity > 1 ||
        !CanParallelizeLoop(loop, loop_order, group_bounds)) {
      loop.parallelism = 1;
      if (chunk_contiguity != ChunkContiguity::kNone &&
          loop.parallelism < iterations_without_blocking) {
        available_parallelism = 1;
      }
      VLOG(8) << "loop " << i << " restricted to parallelism=1"
              << " iterations=" << iterations_without_blocking
              << " available_parallelism=" << available_parallelism;
      continue;
    }

    int kMinBytesPerThread =
        chunk_contiguity != ChunkContiguity::kNone ? 1 : (1 << 26);
    int64_t min_iterations_per_thread =
        CeilOfRatio<int64_t>(kMinBytesPerThread, work_in_bytes[i]);
    int64_t parallel_work = CeilOfRatio(iterations, min_iterations_per_thread);

    VLOG(8) << "loop " << i << ": iterations=" << iterations
            << " parallel_work=" << parallel_work
            << " available_parallelism=" << available_parallelism;
    int parallelism = std::min<int64_t>(available_parallelism, parallel_work);
    if (parallelism > 1) {
      // If we use CeilOfRatio(iterations, parallelism) as the chunk size, we
      // might end up with fewer chunks than parallelism if the chunk size is
      // large. For example, if iterations=17 and parallelism=16,
      // chunk_size=2. Then useful_tasks=9. We should reduce parallelism to 9.
      int64_t chunk_size =
          CeilOfRatio(iterations, static_cast<int64_t>(parallelism));
      int64_t useful_tasks = CeilOfRatio(iterations, chunk_size);
      parallelism = useful_tasks;
    }
    loop.parallelism = parallelism;
    num_chunks *= loop.parallelism;

    // Once a loop is sequential (parallelism < iterations), we must not
    // parallelize any inner loops if we want to maintain chunk contiguity.
    // This is because parallelizing an inner loop while a sequential outer
    // loop has multiple iterations would interleave the inner splits across
    // the outer iterations.
    if (chunk_contiguity != ChunkContiguity::kNone &&
        loop.parallelism < iterations_without_blocking) {
      available_parallelism = 1;
    } else {
      available_parallelism /= loop.parallelism;
    }
  }
  return num_chunks;
}

void Planner::ComputeChunkSizes() {
  const size_t num_chunks = chunk_bounds.size();
  input_chunk_size_bytes.resize(num_chunks, 0);
  output_chunk_size_bytes.resize(num_chunks, 0);
  input_chunk_offset_bytes.resize(num_chunks, 0);
  output_chunk_offset_bytes.resize(num_chunks, 0);
  max_input_chunk_size_bytes = 0;
  max_output_chunk_size_bytes = 0;
  // Compute chunk byte ranges relative to each chunk's first iteration
  // (`{input,output}_chunk_iteration_offsets`). Strides can be negative, so
  // track both min and max relative offsets.
  for (size_t chunk_id = 0; chunk_id < num_chunks; ++chunk_id) {
    absl::Span<const GroupBounds> bounds = chunk_bounds[chunk_id];
    int64_t input_min = 0, input_max = 0;
    int64_t output_min = 0, output_max = 0;

    // Accumulates `loop`'s min/max byte-offset contribution for one buffer
    // (input or output).
    auto accumulate_byte_range = [&](const Loop& loop, int64_t stride,
                                     bool is_tiled, int64_t& min_offset,
                                     int64_t& max_offset) {
      const GroupBounds& b = bounds[loop.group_id];
      if (b.alloc == 0) {
        return;
      }
      const int64_t span = EnclosingSpan(loop, loop_order, bounds);
      int64_t last;
      if (b.is_partial() && !is_tiled) {
        // On the untiled side, expand `valid - 1` across the group's nested
        // units to reach the last real element. Requires pre-cache-blocking
        // divisibility so the mixed-radix terms telescope to `valid - 1`.
        DCHECK_GT(b.valid, 0);
        DCHECK_EQ(span % loop.unit_size, 0);
        last = ((b.valid - 1) % span) / loop.unit_size;
      } else {
        // Non-partial groups and tiled buffers (where an incomplete tile still
        // occupies its full padded tile size in memory) cover `[0, extent)`.
        last = CeilOfRatio(span, loop.unit_size) - 1;
      }

      const int64_t last_off = last * stride;
      min_offset += std::min<int64_t>(0, last_off);
      max_offset += std::max<int64_t>(0, last_off);
    };

    // Exclude the plane loop on the contiguous side so chunk sizes reflect a
    // single plane's contiguous slice rather than spanning the global stride
    // across all planes.
    for (const Loop& loop : loop_order) {
      if (!(loop.is_plane && chunk_contiguity == ChunkContiguity::kInput)) {
        accumulate_byte_range(loop, loop.lda, a_is_tiled, input_min, input_max);
      }
      if (!(loop.is_plane && chunk_contiguity == ChunkContiguity::kOutput)) {
        accumulate_byte_range(loop, loop.ldb, b_is_tiled, output_min,
                              output_max);
      }
    }

    input_chunk_offset_bytes[chunk_id] =
        input_chunk_iteration_offsets[chunk_id] + input_min;
    output_chunk_offset_bytes[chunk_id] =
        output_chunk_iteration_offsets[chunk_id] + output_min;

    // Adjust iteration offsets to be relative to the physical start of the
    // chunk.
    input_chunk_iteration_offsets[chunk_id] = -input_min;
    output_chunk_iteration_offsets[chunk_id] = -output_min;

    // Extent = range of offsets + element size at the max position.
    input_chunk_size_bytes[chunk_id] =
        input_max - input_min + elem_size_in_bytes;
    output_chunk_size_bytes[chunk_id] =
        output_max - output_min + elem_size_in_bytes;

    auto scale_subbyte_chunk = [&](std::vector<int64_t>& offsets,
                                   std::vector<int64_t>& iter_offsets,
                                   std::vector<int64_t>& sizes) {
      const int elements_per_byte = 8 / bits_per_element;
      DCHECK_EQ(offsets[chunk_id] % elements_per_byte, 0);
      DCHECK_EQ(iter_offsets[chunk_id] % elements_per_byte, 0);
      offsets[chunk_id] /= elements_per_byte;
      iter_offsets[chunk_id] /= elements_per_byte;
      sizes[chunk_id] =
          CeilOfRatio<int64_t>(sizes[chunk_id], elements_per_byte);
    };
    if (transformation == Transformation::kPackSubbyte) {
      scale_subbyte_chunk(output_chunk_offset_bytes,
                          output_chunk_iteration_offsets,
                          output_chunk_size_bytes);
    } else if (transformation == Transformation::kUnpackSubbyte) {
      scale_subbyte_chunk(input_chunk_offset_bytes,
                          input_chunk_iteration_offsets,
                          input_chunk_size_bytes);
    }

    max_input_chunk_size_bytes =
        std::max(max_input_chunk_size_bytes, input_chunk_size_bytes[chunk_id]);
    max_output_chunk_size_bytes = std::max(max_output_chunk_size_bytes,
                                           output_chunk_size_bytes[chunk_id]);
  }
}

std::string Planner::ToString(
    absl::Span<const std::string> plan_strings) const {
  std::string plans_str = absl::StrJoin(plan_strings, "\n");
  auto format_loop = [](std::string* out, const Loop& loop) {
    absl::StrAppend(out, loop.ToString());
  };
  auto format_bounds = [](absl::Span<const GroupBounds> bounds) {
    std::vector<std::string> parts;
    for (size_t i = 0; i < bounds.size(); ++i) {
      if (bounds[i].valid == 0 && bounds[i].alloc == 0) {
        continue;
      }
      parts.push_back(
          absl::StrFormat("g%d:%d/%d", i, bounds[i].valid, bounds[i].alloc));
    }
    return absl::StrJoin(parts, ",");
  };
  std::vector<std::string> chunk_strings;
  chunk_strings.reserve(chunk_bounds.size());
  for (size_t i = 0; i < chunk_bounds.size(); ++i) {
    chunk_strings.push_back(absl::StrFormat(
        "    chunk %d: physical_input_offset=%d physical_output_offset=%d "
        "input_size=%d output_size=%d "
        "logical_input_offset=%d logical_output_offset=%d bounds=[%s]",
        i, input_chunk_offset_bytes[i], output_chunk_offset_bytes[i],
        input_chunk_size_bytes[i], output_chunk_size_bytes[i],
        input_chunk_iteration_offsets[i], output_chunk_iteration_offsets[i],
        format_bounds(chunk_bounds[i])));
  }
  std::string chunks_str = absl::StrJoin(chunk_strings, "\n");
  std::string transformation_str;
  switch (transformation) {
    case Transformation::kNone:
      transformation_str = "none";
      break;
    case Transformation::kF64ToEf57:
      transformation_str = "ef57";
      break;
    case Transformation::kEf57ToF64:
      transformation_str = "ef57_to_f64";
      break;
    case Transformation::kPackSubbyte:
      transformation_str = absl::StrCat("pack(", bits_per_element, ")");
      break;
    case Transformation::kUnpackSubbyte:
      transformation_str = absl::StrCat("unpack(", bits_per_element, ")");
      break;
  }
  std::string tile_padding_str = tile_padding.has_value()
                                     ? absl::StrFormat("0x%02x", *tile_padding)
                                     : "none";
  return absl::StrFormat(
      "elem_size=%d a_dims=%s b_dims=%s permutation=%s a_axes=%s b_axes=%s "
      "transformation=%s tile_padding=%s group_bounds=[%s] scratch_size=%d "
      "num_chunks_requested=%d\n"
      "loops:\n      %s\n"
      "chunks:\n%s\n"
      "plans:\n%s",
      elem_size_in_bytes, absl::StrJoin(a_dims, ","),
      absl::StrJoin(Permute(a_dims, permutation), ","),
      absl::StrJoin(permutation, ","), FormatAxes(a_axes), FormatAxes(b_axes),
      transformation_str, tile_padding_str, format_bounds(group_bounds),
      scratch_size, num_chunks_requested,
      absl::StrJoin(loop_order, "\n      ", format_loop), chunks_str,
      plans_str);
}

void Planner::IdentifyContiguousLoops() {
  if (chunk_contiguity != ChunkContiguity::kNone) {
    int64_t target_chunk_bytes = CeilOfRatio<int64_t>(
        (num_elems / num_chunk_planes) * elem_size_in_bytes,
        num_chunks_requested);

    // Sort loops by stride in the contiguous buffer (ascending).
    auto contiguous_stride = [&](const Loop& l) {
      return chunk_contiguity == ChunkContiguity::kInput ? std::abs(l.lda)
                                                         : std::abs(l.ldb);
    };

    // Create index vector and sort by contiguous stride.
    std::vector<size_t> indices(loop_order.size());
    std::iota(indices.begin(), indices.end(), 0);
    auto cost = [&](const Loop& l) {
      const bool cannot_split =
          !CanParallelizeLoop(l, loop_order, group_bounds);
      int64_t stride = contiguous_stride(l);
      return std::make_tuple(!cannot_split,
                             cannot_split ? l.unit_size : int64_t{0}, stride);
    };
    absl::c_stable_sort(indices, [&](size_t a, size_t b) {
      return cost(loop_order[a]) < cost(loop_order[b]);
    });

    int prev = -1;
    for (size_t idx : indices) {
      Loop& loop = loop_order[idx];
      int64_t stride = contiguous_stride(loop);
      if (stride == 0 || LoopExtent(loop, loop_order, group_bounds) == 1) {
        continue;
      }
      if (stride >= target_chunk_bytes) {
        break;
      }
      loop.contiguity = 1;
      if (prev != -1) {
        loop_order[prev].contiguity = 2;
      }
      prev = idx;
    }
  }
}

void RemoveTrivialLoops(std::vector<Loop>& loops,
                        absl::Span<const GroupBounds> bounds) {
  std::erase_if(loops, [&](const Loop& loop) {
    // Every non-outermost loop has `unit_size < EnclosingSpan <= alloc`, so
    // `unit_size >= alloc` only matches a single-iteration outermost loop
    // regardless of within-group ordering.
    return loop.unit_size >= bounds[loop.group_id].alloc;
  });
}

void CoalesceLoops(std::vector<Loop>& loops, std::vector<GroupBounds>& bounds) {
  if (loops.empty()) {
    return;
  }

  absl::InlinedVector<int, 8> group_size(bounds.size(), 0);
  for (const Loop& loop : loops) {
    ++group_size[loop.group_id];
  }

  // Coalesce from slow-varying to fast-varying (outer to inner).
  // Adjacent loops can be merged when both are independent single-loop
  // non-partial groups whose strides are contiguous in both A and B.
  int write_pos = 0;
  for (size_t read_pos = 1; read_pos < loops.size(); ++read_pos) {
    Loop& outer = loops[write_pos];
    const Loop& inner = loops[read_pos];

    const bool independent = group_size[outer.group_id] == 1 &&
                             group_size[inner.group_id] == 1 &&
                             !bounds[outer.group_id].is_partial() &&
                             !bounds[inner.group_id].is_partial();
    if (independent && outer.unit_size == 1 && inner.unit_size == 1 &&
        (outer.is_plane == inner.is_plane) &&
        outer.lda == inner.lda * bounds[inner.group_id].alloc &&
        outer.ldb == inner.ldb * bounds[inner.group_id].alloc) {
      const int64_t merged_ext =
          bounds[outer.group_id].alloc * bounds[inner.group_id].alloc;
      bounds[outer.group_id] = GroupBounds{merged_ext, merged_ext};
      bounds[inner.group_id] = GroupBounds{0, 0};
      group_size[inner.group_id] = 0;
      outer.lda = inner.lda;
      outer.ldb = inner.ldb;
    } else {
      ++write_pos;
      if (write_pos != read_pos) {
        loops[write_pos] = inner;
      }
    }
  }
  loops.resize(write_pos + 1);
}

bool CacheBlockLoops(std::vector<Loop>& loops,
                     absl::Span<const GroupBounds> bounds,
                     int64_t elem_size_in_bytes, int input_elements_per_byte,
                     int output_elements_per_byte) {
  DCHECK_GE(input_elements_per_byte, 1);
  DCHECK_LE(input_elements_per_byte, 8);
  DCHECK_EQ(8 % input_elements_per_byte, 0);
  DCHECK_GE(output_elements_per_byte, 1);
  DCHECK_LE(output_elements_per_byte, 8);
  DCHECK_EQ(8 % output_elements_per_byte, 0);
  // Two levels of loop splitting before `ChooseLoopOrder` runs on a chunk:
  //
  // 1. L2 blocking: split long loops into ~256 KiB blocks (half of a typical L2
  //    cache) along their larger stride so `ChooseLoopOrder` can interleave
  //    them around another dimension.
  //
  //    Example (`float[64, 224, 224, 3]` -> `[224, 224, 3, 64]`, coalesced to
  //    `[64, 150528]` -> `[150528, 64]`):
  //      Before (walks 38 MiB of B per pass of dim 0):
  //        Loop(4, da=77070336b, db=512b, Loop(9408, da=512b, db=32768b,
  //          Transpose2D(16, 16)))
  //      After (each inner pass stays within 256 KiB of B):
  //        Loop(147, da=32768b, db=2097152b, Loop(4, da=77070336b, db=512b,
  //          Loop(64, da=512b, db=32768b, Transpose2D(16, 16))))
  //
  // 2. L1 cache-line blocking: when at least three reorderable loops exist (and
  //    there is no wide contiguous copy leaf), split any non-L2-split loop
  //    whose narrow stride is under one 64-byte cache line (`min(da, db) <
  //    512b`) and whose wide stride is at least 64 bytes (`max(da, db) >=
  //    512b`) by `L1BlockFactor(min_bits)` (covering one 64-byte cache line on
  //    the narrow side, capped at 64 iterations). Its outer half then has both
  //    strides >= 64 bytes and can move past middle dimensions in
  //    `ChooseLoopOrder`, while loops already narrow on both sides (such as an
  //    interleave strip with `da = 16b, db = 32b`) stay unsplit.
  //
  //    Example (`float[256, 4096, 3]` perm `{1, 2, 0}`): dim 0 (`da = 393216b,
  //    db = 32b`) splits by `512b / 32b = 16` into `outer(16, db = 512b)` and
  //    `inner(16, db = 32b)`, letting `ChooseLoopOrder` hoist `outer(16)`
  //    outside `dim1(4096)` (streaming sequentially through A while keeping 16
  //    rows of B hot) instead of jumping 48 KiB across all 256 rows per column.
  //
  // If `ChooseLoopOrder` leaves `outer` and `inner` adjacent, `Plan::MakeLoop`
  // collapses them back into one loop automatically.
  constexpr int64_t kSplitTargetBytes = 256 * 1024;
  // Require each inner block to cover at least one 4 KiB page of output writes
  // so we don't shatter sequential write streams (like `512^3 perm {2, 0, 1}`)
  // into tiny 512 B bursts separated by multi-megabyte jumps.
  constexpr int64_t kMinSplitBurstBytes = 4096;

  // Uniformly splits `orig` by `factor` inside its existing `group_id`;
  // `outer.unit_size` falls strictly between the enclosing span and
  // `orig.unit_size`, so sibling loops and `GroupBounds` need no adjustment
  // (provided `can_split` holds, which requires `factor` to divide
  // `LoopExtent(orig)` for inverted groups).
  auto push_split = [](std::vector<Loop>& dst, const Loop& orig,
                       int64_t factor) {
    Loop outer = orig;
    outer.unit_size *= factor;
    outer.lda *= factor;
    outer.ldb *= factor;
    outer.chunk_step = 1;
    dst.push_back(outer);
    dst.push_back(orig);
  };
  // When a coarser loop of the same group follows `loops[idx]` (either later
  // in `loops` or with a smaller positive `ldb` in `BuildPadding`'s
  // `ldb`-descending order), `SplitGuard` requires `factor` to divide
  // `LoopExtent(loops[idx])` so the enclosing span stays divisible by `u`.
  auto can_split = [&](size_t idx, int64_t factor) {
    const Loop& orig = loops[idx];
    bool has_later_coarser = false;
    for (size_t k = 0; k < loops.size(); ++k) {
      const Loop& o = loops[k];
      if (o.group_id == orig.group_id && o.unit_size > orig.unit_size &&
          (k > idx || (o.ldb > 0 && o.ldb < orig.ldb))) {
        has_later_coarser = true;
        break;
      }
    }
    return !has_later_coarser || LoopExtent(orig, loops, bounds) % factor == 0;
  };

  // Splitting only helps when `ChooseLoopOrder` has another loop to interleave
  // between `outer` and `inner` (a shared contiguous leaf stays innermost).
  const int a_unit_bits = 8 / input_elements_per_byte;
  const int b_unit_bits = 8 / output_elements_per_byte;
  int leaf = FindContiguousLeaf(loops, bounds, elem_size_in_bytes);
  const bool has_wide_leaf = IsWideContiguousLeaf(
      loops, bounds, leaf, std::min(a_unit_bits, b_unit_bits));
  const int64_t reorderable =
      static_cast<int64_t>(loops.size()) - (leaf >= 0 ? 1 : 0);
  if (reorderable < 2) {
    return false;
  }

  // Avoid tiny inner loops (especially on `memcpy` plans where each inner
  // iteration is already a contiguous copy).
  const int64_t min_blocks = has_wide_leaf ? 8 : 4;
  const int64_t max_step = kSplitTargetBytes / min_blocks;
  std::vector<Loop> out;
  absl::InlinedVector<bool, 8> l2_split;
  out.reserve(loops.size() * 2);
  int new_leaf = -1;
  bool did_l2_split = false;
  for (size_t i = 0; i < loops.size(); ++i) {
    const Loop& orig = loops[i];
    if (static_cast<int>(i) == leaf) {
      new_leaf = static_cast<int>(out.size());
    }
    // Never split the contiguous `Copy1D`/`PackSubbyte` memcpy leaf or a
    // zero-stride loop.
    if (orig.lda == 0 || orig.ldb == 0 || static_cast<int>(i) == leaf) {
      out.push_back(orig);
      l2_split.push_back(false);
      continue;
    }
    const int64_t abs_lda = std::abs(orig.lda);
    const int64_t abs_ldb = std::abs(orig.ldb);
    if (abs_lda > max_step * input_elements_per_byte ||
        abs_ldb > max_step * output_elements_per_byte) {
      out.push_back(orig);
      l2_split.push_back(false);
      continue;
    }
    const int64_t a_step = abs_lda / input_elements_per_byte;
    const int64_t b_step = abs_ldb / output_elements_per_byte;
    const int64_t step = std::max(a_step, b_step);
    if (step == 0) {
      out.push_back(orig);
      l2_split.push_back(false);
      continue;
    }
    int64_t factor = kSplitTargetBytes / step;
    DCHECK_GE(factor, min_blocks);
    // Keep splits of small-stride axes aligned to a 64-byte cache line (also
    // preserving ef57 float-pair and sub-byte byte alignment).
    const int64_t min_bits =
        std::min(ClampedL1StrideBits(orig.lda, a_unit_bits),
                 ClampedL1StrideBits(orig.ldb, b_unit_bits));
    if (!has_wide_leaf && min_bits < kL1BlockBits) {
      const int64_t align = L1BlockFactor(min_bits);
      if (align > 1) {
        factor = (factor / align) * align;
      }
    }
    if (factor <= 0 || factor >= MaxValidTripCount(orig, loops, bounds) ||
        (factor * abs_ldb) / output_elements_per_byte < kMinSplitBurstBytes ||
        !can_split(i, factor)) {
      out.push_back(orig);
      l2_split.push_back(false);
      continue;
    }
    push_split(out, orig, factor);
    l2_split.push_back(false);
    l2_split.push_back(true);
    did_l2_split = true;
  }
  if (did_l2_split) {
    loops = std::move(out);
    leaf = new_leaf;
  } else {
    l2_split.assign(loops.size(), false);
  }

  // Pass 2: L1 sub-cache-line blocking when at least one additional loop
  // (`reorderable >= 3`) exists to reorder against. Skip any loop that was just
  // L2-split so its 64-byte block loop cannot re-fuse with and undo its 256 KiB
  // outer block.
  bool did_l1_split = false;
  if (elem_size_in_bytes > 0 && !has_wide_leaf && reorderable >= 3) {
    out.clear();
    out.reserve(loops.size() * 2);
    for (size_t i = 0; i < loops.size(); ++i) {
      const Loop& orig = loops[i];
      if (!l2_split[i] && static_cast<int>(i) != leaf && orig.lda != 0 &&
          orig.ldb != 0) {
        const int64_t a_bits = ClampedL1StrideBits(orig.lda, a_unit_bits);
        const int64_t b_bits = ClampedL1StrideBits(orig.ldb, b_unit_bits);
        const int64_t min_bits = std::min(a_bits, b_bits);
        if (min_bits < kL1BlockBits &&
            std::has_single_bit(static_cast<uint64_t>(min_bits)) &&
            std::max(a_bits, b_bits) >= kL1BlockBits) {
          const int64_t trip = MaxValidTripCount(orig, loops, bounds);
          int64_t factor = L1BlockFactor(min_bits);
          // Split a non-power-of-two inner loop at `bit_floor(trip)` (e.g.
          // `3 -> 2 + 1` on `float[256, 64, 64, 3]` perm `{1, 3, 2, 0}`) so
          // its main block and tail stay aligned and hoist above enclosing
          // loops, unless a sub-cache-line strip steps across all `trip`
          // elements (a `k`-way interleave/deinterleave).
          if (trip < factor && !bounds[orig.group_id].is_partial() &&
              absl::c_none_of(
                  loops,
                  [&](const Loop& o) {
                    return std::max(ClampedL1StrideBits(o.lda, a_unit_bits),
                                    ClampedL1StrideBits(o.ldb, b_unit_bits)) <
                               kL1BlockBits &&
                           (a_bits < b_bits ? o.lda == trip * orig.lda
                                            : o.ldb == trip * orig.ldb);
                  })) {
            factor = static_cast<int64_t>(
                std::bit_floor(static_cast<uint64_t>(trip)));
          }
          if (factor > 1 && factor < trip && can_split(i, factor)) {
            push_split(out, orig, factor);
            did_l1_split = true;
            continue;
          }
        }
      }
      out.push_back(orig);
    }
    if (did_l1_split) {
      loops = std::move(out);
    }
  }
  return did_l2_split || did_l1_split;
}

}  // namespace transpose_internal
}  // namespace xla
