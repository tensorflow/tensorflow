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

// Tree representation of a chunk's execution plan used during plan building
// before flattening into `std::vector<TransposeOp>`.
//
// Each node describes an action parameterized by the current input pointer `a`
// and output pointer `b`. The `Make*` constructors fold trivial cases on the
// fly (zero-work leaves, empty or single-trip loops, zero or nested offsets,
// inner offsets inside loops, contiguous nested `Loop`/`Fill1D`/`Copy1D`/
// `ConvertEf57`/`PackSubbyte`/`UnpackSubbyte` runs, and `Noop` children inside
// `Seq`).
struct Plan {
  // Does nothing. Removed by `Make*` everywhere except at the root of an empty
  // chunk.
  struct Noop {};

  // Runs each child plan in `parts` in order on the same `(a, b)` pointers.
  struct Seq {
    std::vector<Plan> parts;
  };

  // Adds `da` bytes to `a` and `db` bytes to `b`, then executes `body`.
  struct Offset {
    int64_t da;
    int64_t db;
    std::unique_ptr<Plan> body;
  };

  // Executes `body` `count` times; iteration `i` runs with input `a + i * da`
  // and output `b + i * db` (`da` and `db` are byte strides).
  struct Loop {
    int64_t count;
    int64_t da;
    int64_t db;
    std::unique_ptr<Plan> body;
  };

  // Pipes `step1` into `step2` through a `bytes`-byte temporary buffer carved
  // from scratch memory: runs `step1` from `a` into that buffer, then runs
  // `step2` from that buffer into `b`.
  struct Pipe {
    int64_t bytes;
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

  // Fills `bytes` contiguous bytes at `b` with byte `value`.
  struct Fill1D {
    int64_t bytes;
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

  // Converts `doubles` contiguous `double` values at `a` into `2 * doubles`
  // contiguous `float` values in TPU ef57 format at `b`.
  struct ConvertEf57 {
    int64_t doubles;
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
  static Plan MakeOffset(int64_t da, int64_t db, Plan body);
  static Plan MakeLoop(int64_t count, int64_t da, int64_t db, Plan body);
  static Plan MakePipe(int64_t bytes, Plan step1, Plan step2);
  // Decomposes tiles into full power-of-two SIMD blocks (halving
  // `inner_block_elems` down to 16-byte rows and `bs >= 4` for smaller or
  // remainder tiles) plus scalar remainder strips so every `Transpose2D` leaf
  // carries its resolved block size and maps 1-to-1 to a single `TransposeOp`.
  static Plan MakeTranspose2D(int elem_size, int inner_block_elems, int a_elems,
                              int b_elems, int64_t lda, int64_t ldb);
  static Plan MakeInterleave(int elem_bits, int k, int a_elems, int64_t lda);
  static Plan MakeDeinterleave(int elem_bits, int k, int b_elems, int64_t ldb);
  static Plan MakeCopy1D(int64_t bytes);
  static Plan MakeFill1D(int64_t bytes, uint8_t value);
  static Plan MakePackSubbyte(int bits_per_element, int64_t elems);
  static Plan MakeUnpackSubbyte(int bits_per_element, int64_t elems);
  static Plan MakeConvertEf57(int64_t doubles);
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

Plan Plan::MakeOffset(int64_t da, int64_t db, Plan body) {
  if (body.IsNoop()) {
    return body;
  }
  if (auto* inner = std::get_if<Offset>(&body.node)) {
    da += inner->da;
    db += inner->db;
    std::unique_ptr<Plan> inner_body = std::move(inner->body);
    body = std::move(*inner_body);
  }
  if (da == 0 && db == 0) {
    return body;
  }
  return Plan{Offset{da, db, std::make_unique<Plan>(std::move(body))}};
}

Plan Plan::MakeLoop(int64_t count, int64_t da, int64_t db, Plan body) {
  if (count <= 0 || body.IsNoop()) {
    return MakeNoop();
  }
  if (count == 1) {
    return body;
  }
  if (auto* off = std::get_if<Offset>(&body.node)) {
    const int64_t oda = off->da;
    const int64_t odb = off->db;
    std::unique_ptr<Plan> off_body = std::move(off->body);
    return MakeOffset(oda, odb, MakeLoop(count, da, db, std::move(*off_body)));
  }
  if (auto* inner = std::get_if<Loop>(&body.node)) {
    if (da == inner->count * inner->da && db == inner->count * inner->db) {
      count *= inner->count;
      da = inner->da;
      db = inner->db;
      std::unique_ptr<Plan> inner_body = std::move(inner->body);
      body = std::move(*inner_body);
    }
  } else if (const auto* f = std::get_if<Fill1D>(&body.node)) {
    if (da == 0 && db == f->bytes) {
      return MakeFill1D(count * f->bytes, f->value);
    }
  } else if (const auto* c = std::get_if<Copy1D>(&body.node)) {
    if (da == c->bytes && db == c->bytes) {
      return MakeCopy1D(count * c->bytes);
    }
  } else if (const auto* e = std::get_if<ConvertEf57>(&body.node)) {
    if (da == e->doubles * static_cast<int64_t>(sizeof(double)) &&
        db == e->doubles * 2 * static_cast<int64_t>(sizeof(float))) {
      return MakeConvertEf57(count * e->doubles);
    }
  } else if (const auto* p = std::get_if<PackSubbyte>(&body.node)) {
    const int64_t elements_per_byte = 8 / p->bits_per_element;
    if (p->elems % elements_per_byte == 0 && da == p->elems &&
        db == p->elems / elements_per_byte) {
      return MakePackSubbyte(p->bits_per_element, count * p->elems);
    }
  } else if (const auto* u = std::get_if<UnpackSubbyte>(&body.node)) {
    const int64_t elements_per_byte = 8 / u->bits_per_element;
    if (u->elems % elements_per_byte == 0 &&
        da == u->elems / elements_per_byte && db == u->elems) {
      return MakeUnpackSubbyte(u->bits_per_element, count * u->elems);
    }
  }
  return Plan{Loop{count, da, db, std::make_unique<Plan>(std::move(body))}};
}

Plan Plan::MakePipe(int64_t bytes, Plan step1, Plan step2) {
  if (bytes <= 0 || step1.IsNoop() || step2.IsNoop()) {
    DCHECK_EQ(step1.IsNoop(), step2.IsNoop());
    return MakeNoop();
  }
  return Plan{Pipe{bytes, std::make_unique<Plan>(std::move(step1)),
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
            MakeOffset(done_b * lda, int64_t{done_b} * elem_size,
                       MakeTranspose2D(elem_size, inner_block_elems, done_a,
                                       b_elems - done_b, lda, ldb)));
        pieces.push_back(
            MakeOffset(int64_t{done_a} * elem_size, done_a * ldb,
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

Plan Plan::MakeFill1D(int64_t bytes, uint8_t value) {
  if (bytes <= 0) {
    return MakeNoop();
  }
  return Plan{Fill1D{bytes, value}};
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

Plan Plan::MakeConvertEf57(int64_t doubles) {
  if (doubles <= 0) {
    return MakeNoop();
  }
  return Plan{ConvertEf57{doubles}};
}

void Plan::Format(int indent, std::string* out) const {
  auto pad = [&](int n) { out->append(n, ' '); };
  std::visit(
      [&](const auto& node) {
        using NodeT = std::decay_t<decltype(node)>;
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
          absl::StrAppendFormat(out, "Offset(da=%d, db=%d,\n", node.da,
                                node.db);
          node.body->Format(indent + 2, out);
          absl::StrAppend(out, ")");
        } else if constexpr (std::is_same_v<NodeT, Plan::Loop>) {
          pad(indent);
          absl::StrAppendFormat(out, "Loop(count=%d, da=%d, db=%d,\n",
                                node.count, node.da, node.db);
          node.body->Format(indent + 2, out);
          absl::StrAppend(out, ")");
        } else if constexpr (std::is_same_v<NodeT, Plan::Pipe>) {
          pad(indent);
          absl::StrAppendFormat(out, "Pipe(bytes=%d,\n", node.bytes);
          node.step1->Format(indent + 2, out);
          absl::StrAppend(out, ",\n");
          node.step2->Format(indent + 2, out);
          absl::StrAppend(out, ")");
        } else if constexpr (std::is_same_v<NodeT, Plan::Copy1D>) {
          pad(indent);
          absl::StrAppendFormat(out, "Copy1D(bytes=%d)", node.bytes);
        } else if constexpr (std::is_same_v<NodeT, Plan::Fill1D>) {
          pad(indent);
          absl::StrAppendFormat(out, "Fill1D(bytes=%d, value=0x%02x)",
                                node.bytes, node.value);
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
          absl::StrAppendFormat(out, "ConvertEf57(doubles=%d)", node.doubles);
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

// Returns whether to use the `kind` interleave/deinterleave kernel for `k` and
// `elem_size`-byte elements instead of the default 2D transpose (see
// `InterleaveKernelIsFaster` and `DeinterleaveKernelIsFaster` in
// transpose_kernels.h). Among the selected cases, 16-byte interleave at k = 6
// and 7 is up to 6% slower on some x86 CPUs.
constexpr bool SmallDimKernelIsFaster(InnerKernelKind kind, int64_t k,
                                      int64_t elem_size) {
  if (kind == InnerKernelKind::kInterleave) {
    return InterleaveKernelIsFaster(elem_size, k);
  }
  return DeinterleaveKernelIsFaster(elem_size, k);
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
    if (copy != nullptr && off->da == loop->count * loop->da &&
        off->db == loop->count * loop->db) {
      return CopyRowMatch{loop->count, loop->da, loop->db, copy->bytes,
                          tail->bytes};
    }
    return std::nullopt;
  }
  if (const auto* copy = std::get_if<Plan::Copy1D>(&seq.parts[0].node)) {
    return CopyRowMatch{/*count=*/1, off->da, off->db, copy->bytes,
                        tail->bytes};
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
        [&](const auto& node) -> int64_t {
          using NodeT = std::decay_t<decltype(node)>;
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
            op.lda = node.bytes;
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
            TransposeOp op;
            op.fn = &OpConvertEf57;
            op.count = count;
            op.da = da;
            op.db = db;
            op.lda = node.doubles;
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
            op.da = node.da;
            op.db = node.db;
            ops.push_back(op);
            return Emit(*node.body);
          } else {
            static_assert(std::is_same_v<NodeT, Plan::Loop>);
            if (count > 1) {
              if (const auto* copy =
                      std::get_if<Plan::Copy1D>(&node.body->node)) {
                EmitCopy2D(count, da, db,
                           CopyRowMatch{node.count, node.da, node.db,
                                        copy->bytes, /*tail_bytes=*/0});
                return 0;
              }
              EmitPendingLoop(count, da, db);
            }
            return Emit(*node.body, node.count, node.da, node.db);
          }
        },
        plan.node);
  }
};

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

// Scales output byte offsets, strides, and fill sizes in a padding `Plan` from
// unpacked 1-byte element units to packed sub-byte output bytes.
void ScalePlanOutputBytes(Plan& plan, int elements_per_byte) {
  std::visit(
      [&](auto& node) {
        using NodeT = std::decay_t<decltype(node)>;
        if constexpr (std::is_same_v<NodeT, Plan::Noop>) {
          return;
        } else if constexpr (std::is_same_v<NodeT, Plan::Seq>) {
          for (Plan& p : node.parts) {
            ScalePlanOutputBytes(p, elements_per_byte);
          }
        } else if constexpr (std::is_same_v<NodeT, Plan::Offset>) {
          DCHECK_EQ(node.db % elements_per_byte, 0);
          node.db /= elements_per_byte;
          ScalePlanOutputBytes(*node.body, elements_per_byte);
        } else if constexpr (std::is_same_v<NodeT, Plan::Loop>) {
          DCHECK_EQ(node.db % elements_per_byte, 0);
          node.db /= elements_per_byte;
          ScalePlanOutputBytes(*node.body, elements_per_byte);
        } else if constexpr (std::is_same_v<NodeT, Plan::Fill1D>) {
          DCHECK_EQ(node.bytes % elements_per_byte, 0);
          node.bytes /= elements_per_byte;
        } else {
          LOG(FATAL) << "Unexpected node in padding plan";
        }
      },
      plan.node);
}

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

  // Leading-dimension sizes (byte strides) of each dimension at each tiling
  // level: `lda[0]` / `ldb[0]` are strides across outermost tiles, and
  // `lda[1..L]` / `ldb[1..L]` are strides for tile interiors (outermost to
  // innermost). Size is always `tilings.size() + 1` (1 when untiled).
  //
  // Multi-level tile sizes in each dimension, outermost (level 0) to innermost
  // (level L-1). Each level has size equal to the number of dimensions; a 1
  // entry means that dimension is not tiled at that level. Empty means untiled.
  //
  // Running example: a 2D `[M, N]` array of 2-byte values with tiling
  // `(8, 128)(2, 1)` (outer 8x128 tiles, each split into a 4x128 grid of 2x1
  // pairs):
  //   - `a_tilings` = `{{8, 128}, {2, 1}}`
  //   - `lda[0]`    = `{ceil(N / 128) * 2048, 2048}` (across 8x128 tiles)
  //   - `lda[1]`    = `{512, 4}`                     (across 2x1 pairs)
  //   - `lda[2]`    = `{2, 2}`                       (within a 2x1 pair)
  // If untiled, `a_tilings` is empty and `lda` has 1 level: `{{2 * N, 2}}`.
  absl::InlinedVector<absl::InlinedVector<int64_t, 4>, 3> lda;
  absl::InlinedVector<absl::InlinedVector<int64_t, 4>, 3> ldb;
  absl::InlinedVector<absl::InlinedVector<int64_t, 4>, 2> a_tilings;
  absl::InlinedVector<absl::InlinedVector<int64_t, 4>, 2> b_tilings;
  bool a_is_tiled = false;
  bool b_is_tiled = false;
  bool is_identity_permutation = false;
  // K for kInterleave and kDeinterleave. Placed here to fill padding.
  int interleave_size = 0;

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

  // Which kernel handles the innermost (stride-1) dimensions.
  InnerKernelKind inner_kernel_kind = InnerKernelKind::kDefault;

  // Size of the inner (microkernel) block size. This is the unit of work for
  // our vectorized kernels.
  int inner_block_elems = 1;
  // Size of the outer (macrokernel) block size. This is the unit of work for
  // cache blocking and need not be equal between input and output.
  int outer_block_elems_a = 4;
  int outer_block_elems_b = 4;

  // Strides used by an inner transpose kernel. Unused for memcpy kernels.
  int64_t sentinel_lda = -1;
  int64_t sentinel_ldb = -1;

  // Transformations to apply to the input before transposition.
  // Currently the only supported transformation is EF57 conversion, which is
  // a pair-of-floats extended precision representation used on TPU. We
  // support fusing transformations with the transpose for two reasons:
  // (a) it makes sense to fuse cheap computations with a memory-bandwidth
  //     bound transformation, and
  // (b) it allows us to support non-trivial striding.
  Transformation transformation = Transformation::kNone;
  int bits_per_element = 0;

  ChunkContiguity chunk_contiguity = ChunkContiguity::kNone;
  std::optional<uint8_t> tile_padding;

  bool inner_kernel_is_memcpy() const {
    return inner_kernel_kind == InnerKernelKind::kMemcpy;
  }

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

// Computes byte strides for a tiled array (with zero, one, or multiple tiling
// levels), populating `strides` with `tilings.size() + 1` levels from
// outermost (`strides[0]`) to innermost (`strides[L]`):
//   - `strides[L]`: stride of 1 element along dimension `d` inside an
//     innermost `tilings[L - 1]` tile.
//   - `strides[l]` (`1 <= l < L`): stride from one `tilings[l]` block to the
//     next along dimension `d` inside a `tilings[l - 1]` tile.
//   - `strides[0]`: stride from one top-level `tilings[0]` tile to the next
//     along dimension `d` (`ceil(dims[d] / tilings[0][d])` tiles).
//
// For example, on a 2D array `[M, N]` of 2-byte values with tiling `(8, 128)`
// and inner tiling `(2, 1)`:
//   - `strides[2]` = `{2, 2}`   (inside a `2 x 1` pair)
//   - `strides[1]` = `{512, 4}` (across the `4 x 128` grid of `2 x 1` pairs
//                                inside an `8 x 128` tile)
//   - `strides[0]` = `{ceil(N / 128) * 2048, 2048}`
static void ComputeStrides(
    int64_t elem_size_in_bytes, absl::Span<const int64_t> dims,
    absl::Span<const absl::InlinedVector<int64_t, 4>> tilings,
    absl::InlinedVector<absl::InlinedVector<int64_t, 4>, 3>& strides) {
  const int ndim = static_cast<int>(dims.size());
  const int num_levels = static_cast<int>(tilings.size());
  strides.resize(num_levels + 1);
  int64_t acc = elem_size_in_bytes;
  for (int l = num_levels; l >= 1; --l) {
    strides[l].resize(ndim);
    for (int d = ndim - 1; d >= 0; --d) {
      strides[l][d] = acc;
      const int64_t next_t = (l < num_levels) ? tilings[l][d] : 1;
      acc *= tilings[l - 1][d] / next_t;
    }
  }
  strides[0].resize(ndim);
  for (int d = ndim - 1; d >= 0; --d) {
    strides[0][d] = acc;
    const int64_t outer_t = (num_levels > 0) ? tilings[0][d] : 1;
    acc *= CeilOfRatio(dims[d], outer_t);
  }
}

// Returns the byte stride between two adjacent elements along dimension `d`.
//
// A dimension can have tile size > 1 at an outer level and tile size 1 at
// deeper levels. For example, with `(8, 128)` and `(2, 1)` on 2-byte values,
// dimension 1 has tile size 128 at level 0 and tile size 1 at level 1, so
// moving by 1 element along dimension 1 steps to the next `2 x 1` pair at
// level 1 (`strides[1][1] = 4` bytes), not `strides[2][1]`. We therefore
// return `strides[l + 1][d]` from the deepest level `l` where
// `tilings[l][d] > 1`, or `strides[0][d]` if dimension `d` is not tiled.
static int64_t InnermostStride(
    int d, absl::Span<const absl::InlinedVector<int64_t, 4>> strides,
    absl::Span<const absl::InlinedVector<int64_t, 4>> tilings) {
  for (int l = static_cast<int>(tilings.size()) - 1; l >= 0; --l) {
    if (tilings[l][d] > 1) {
      return strides[l + 1][d];
    }
  }
  return strides[0][d];
}

static bool HasNonTrivialTiling(
    absl::Span<const absl::InlinedVector<int64_t, 4>> tilings) {
  return absl::c_any_of(tilings, [](const auto& level) {
    return absl::c_any_of(level, [](int64_t x) { return x != 1; });
  });
}

static std::string FormatLevels(
    absl::Span<const absl::InlinedVector<int64_t, 4>> levels) {
  if (levels.empty()) {
    return "none";
  }
  return absl::StrJoin(
      levels, "",
      [](std::string* out, const absl::InlinedVector<int64_t, 4>& v) {
        absl::StrAppend(out, "(", absl::StrJoin(v, ","), ")");
      });
}

// Only the outermost tiling level affects the padded element count because
// each deeper level evenly divides its enclosing level (rearranging elements
// within an outer tile without adding further padding).
int64_t Planner::InputNumElems() const {
  int64_t size = 1;
  for (size_t i = 0; i < a_dims.size(); ++i) {
    const int64_t t0 = a_tilings.empty() ? 1 : a_tilings[0][i];
    size *= RoundUpTo(a_dims[i], t0);
  }
  return size;
}

int64_t Planner::OutputNumElems() const {
  int64_t size = 1;
  for (size_t i = 0; i < a_dims.size(); ++i) {
    const int64_t t0 = b_tilings.empty() ? 1 : b_tilings[0][i];
    size *= RoundUpTo(a_dims[permutation[i]], t0);
  }
  return size;
}

// Parses and validates a multi-level tiling specification, and populates
// `tilings` (each level padded on the left with 1s to length `ndim`).
static absl::Status ParseTilingSpecification(
    int ndim, absl::Span<const absl::Span<int64_t const>> tilings_spec,
    bool nonstandard_layout,
    absl::InlinedVector<absl::InlinedVector<int64_t, 4>, 2>& tilings) {
  tilings.clear();
  if (tilings_spec.empty()) {
    return absl::OkStatus();
  }
  absl::InlinedVector<absl::InlinedVector<int64_t, 4>, 2> parsed;
  parsed.reserve(tilings_spec.size());
  for (size_t level = 0; level < tilings_spec.size(); ++level) {
    absl::Span<int64_t const> tiling_spec = tilings_spec[level];
    if (tiling_spec.size() > static_cast<size_t>(ndim)) {
      return InvalidArgument(
          "Tiling (%s) must have at most as many dimensions as the array (%d)",
          absl::StrJoin(tiling_spec, ","), ndim);
    }
    absl::InlinedVector<int64_t, 4> t(ndim, 1);
    int offset = ndim - static_cast<int>(tiling_spec.size());
    for (size_t i = 0; i < tiling_spec.size(); ++i) {
      int64_t d = tiling_spec[i];
      if (d < 1) {
        return InvalidArgument("Tiling sizes (%s) must be >= 1",
                               absl::StrJoin(tiling_spec, ","));
      }
      if (!parsed.empty() && parsed.back()[offset + i] % d != 0) {
        return InvalidArgument(
            "Subtiling (%s) must divide enclosing tiling (%s) at dimension %d",
            absl::StrJoin(tiling_spec, ","),
            absl::StrJoin(tilings_spec[level - 1], ","), offset + i);
      }
      t[offset + i] = d;
    }
    parsed.push_back(std::move(t));
  }
  if (ndim == 1 && !nonstandard_layout) {
    // Tiling doesn't do anything for a rank-1 array with default strides,
    // except add padding. Since we're not going to touch any padding elements,
    // we can ignore it.
    // TODO(phawkins): this seems like it should be a loop optimization, not
    // done here.
    return absl::OkStatus();
  }
  tilings = std::move(parsed);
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

// Checks that every loop group in `loops` forms a valid nested chain in
// strictly descending `unit_size` order compatible with `bounds`:
//   - `0 <= valid <= alloc` for every group (and empty groups are non-partial).
//   - Loops within each group appear in strictly decreasing `unit_size` order.
//   - Every `unit_size` and bound is divisible by the group's smallest
//     `unit_size`.
static absl::Status CheckLoopGroupInvariants(
    absl::Span<const Loop> loops, absl::Span<const GroupBounds> bounds) {
  const int num_groups = static_cast<int>(bounds.size());
  absl::InlinedVector<absl::InlinedVector<const Loop*, 4>, 4> by_group(
      num_groups);
  for (const Loop& l : loops) {
    if (l.group_id < 0 || l.group_id >= num_groups) {
      return Internal("Loop group_id %d out of range [0, %d)", l.group_id,
                      num_groups);
    }
    if (l.unit_size < 1) {
      return Internal("Loop in group %d has invalid unit_size %d", l.group_id,
                      l.unit_size);
    }
    by_group[l.group_id].push_back(&l);
  }
  for (int g = 0; g < num_groups; ++g) {
    const GroupBounds& b = bounds[g];
    if (b.valid < 0 || b.valid > b.alloc) {
      return Internal("Group %d has invalid bounds %d/%d", g, b.valid, b.alloc);
    }
    const auto& group = by_group[g];
    if (group.empty()) {
      if (b.is_partial()) {
        return Internal("Empty group %d has partial bounds %d/%d", g, b.valid,
                        b.alloc);
      }
      continue;
    }
    if (b.alloc <= 0 || group.front()->unit_size > b.alloc) {
      return Internal("Group %d head unit_size %d exceeds alloc %d", g,
                      group.front()->unit_size, b.alloc);
    }
    for (size_t j = 1; j < group.size(); ++j) {
      if (group[j - 1]->unit_size <= group[j]->unit_size) {
        return Internal("Group %d loops are out of unit_size order (%d <= %d)",
                        g, group[j - 1]->unit_size, group[j]->unit_size);
      }
    }
    const int64_t tail_unit = group.back()->unit_size;
    for (const Loop* l : group) {
      if (l->unit_size % tail_unit != 0) {
        return Internal("Group %d unit_size %d is not divisible by tail %d", g,
                        l->unit_size, tail_unit);
      }
    }
    if (b.valid % tail_unit != 0 || b.alloc % tail_unit != 0) {
      return Internal("Group %d bounds %d/%d not divisible by tail unit %d", g,
                      b.valid, b.alloc, tail_unit);
    }
  }
  return absl::OkStatus();
}

std::string Loop::ToString() const {
  return absl::StrFormat(
      "g%d[unit=%d,inc=%d,is_inner_dim_in_a=%d,"
      "is_inner_dim_in_b=%d,lda=%d,ldb=%d,parallelism=%d,contiguity=%d]",
      group_id, unit_size, inc, is_inner_dim_in_a, is_inner_dim_in_b, lda, ldb,
      parallelism, contiguity);
}

// Builds the execution `Plan` for a single chunk from its 0-based
// `chunk_bounds`. `BuildTransfer` copies/transposes/transforms valid array
// elements in `[0, valid)` from `a` into `b`, and invokes `BuildPadding` at
// `*pad_idx` (the first sub-tile loop) to fill trailing padding slots in
// `[valid, alloc)` of partial output tiles while each tile is still hot in
// cache.
struct ChunkPlanBuilder {
  const Planner& plan;
  absl::Span<const Loop> chunk_loops;
  // When packing or unpacking 1-, 2-, or 4-bit values, `Loop::lda` and
  // `Loop::ldb` count elements rather than bytes (because a single step inside
  // a tile can be smaller than one byte). Dividing a byte-aligned stride by
  // `src_elements_per_byte` or `dst_elements_per_byte` (`8 / bits_per_element`)
  // turns it into a byte offset in the packed buffer.
  int src_elements_per_byte;
  int dst_elements_per_byte;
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
        src_elements_per_byte(
            (plan.transformation == Transformation::kUnpackSubbyte)
                ? (8 / plan.bits_per_element)
                : 1),
        dst_elements_per_byte(
            (plan.transformation == Transformation::kPackSubbyte)
                ? (8 / plan.bits_per_element)
                : 1),
        pad_byte(plan.tile_padding.value_or(0)) {
    if (!plan.tile_padding.has_value() || !plan.b_is_tiled ||
        !absl::c_any_of(chunk_bounds,
                        [](const GroupBounds& b) { return b.is_partial(); })) {
      return;
    }
    int64_t tile_bytes = plan.elem_size_in_bytes;
    if (!plan.b_tilings.empty()) {
      for (int64_t t : plan.b_tilings[0]) {
        tile_bytes *= t;
      }
    }
    // Stop at the first loop whose output stride is smaller than one full tile
    // (for example, on `float[4096, 130]` tiled `{8, 128}`, `tile_bytes = 4096`
    // stops at `row_int` with `ldb = 512` rather than descending into `col_int`
    // and issuing per-row padding), or at a 2D-kernel axis whose `Plan::Loop`
    // steps by `inc > 1` so `PadFrom` does not run inside a blocked loop.
    for (size_t i = 0; i < chunk_loops.size(); ++i) {
      const Loop& l = chunk_loops[i];
      const bool is_kernel_axis = !plan.inner_kernel_is_memcpy() &&
                                  (l.is_inner_dim_in_a || l.is_inner_dim_in_b);
      if (is_kernel_axis || (l.ldb > 0 && l.ldb < tile_bytes)) {
        pad_idx = i;
        break;
      }
    }
    DCHECK(pad_idx.has_value());
  }

  // Converts `n` steps of loop `l` from unpacked element units (`lda`/`ldb`)
  // to physical byte offsets in the input or output buffer.
  int64_t InputByteOffset(const Loop& l, int64_t n) const {
    DCHECK_EQ((n * l.lda) % src_elements_per_byte, 0);
    return (n * l.lda) / src_elements_per_byte;
  }

  int64_t OutputByteOffset(const Loop& l, int64_t n) const {
    DCHECK_EQ((n * l.ldb) % dst_elements_per_byte, 0);
    return (n * l.ldb) / dst_elements_per_byte;
  }

  // Direct 2D interleave leaf: zips `k` rows of length `a_elems` from A into B.
  // On an incomplete edge block (`b_elems < k`) of a tiled output, copies the
  // `b_elems` valid rows into a `k`-row temporary buffer, fills the remaining
  // `k - b_elems` rows with `pad_byte`, and zips all `k` rows into B (or uses a
  // scalar 2D transpose directly when `tile_padding` is unset and no
  // bit-packing is needed, so padding is left untouched).
  //
  // Partial strips wider than `kMaxPartialStripScratchBytes` are split into
  // chunks inside the leaf so the temporary buffer stays within the 4 KiB
  // stack scratch buffer in `transpose.cc` (avoiding per-Execute heap
  // allocations) without shrinking strip widths for full `k`-row groups.
  static constexpr int64_t kMaxPartialStripScratchBytes = 2048;

  template <typename BuildChunkFn>
  static Plan SplitPartialStrip(int total_cols, int max_cols,
                                int64_t a_col_stride, int64_t b_col_stride,
                                BuildChunkFn build_chunk) {
    DCHECK_GE(max_cols, 1);
    if (total_cols <= max_cols) {
      return build_chunk(total_cols);
    }
    const int full = total_cols / max_cols;
    const int rem = total_cols % max_cols;
    Plan p =
        Plan::MakeLoop(full, int64_t{max_cols} * a_col_stride,
                       int64_t{max_cols} * b_col_stride, build_chunk(max_cols));
    if (rem > 0) {
      p = Plan::MakeSeq(
          std::move(p),
          Plan::MakeOffset(int64_t{full} * max_cols * a_col_stride,
                           int64_t{full} * max_cols * b_col_stride,
                           build_chunk(rem)));
    }
    return p;
  }

  Plan BuildInterleaveLeaf(int a_elems, int b_elems, int64_t lda,
                           int64_t ldb) const {
    const int k = plan.interleave_size;
    const int elem_size = static_cast<int>(plan.elem_size_in_bytes);
    const int elem_bits = (plan.transformation == Transformation::kPackSubbyte)
                              ? plan.bits_per_element
                              : elem_size * 8;
    if (b_elems == k) {
      return Plan::MakeInterleave(elem_bits, k, a_elems, lda);
    }
    DCHECK_LT(b_elems, k);
    DCHECK(plan.b_is_tiled);
    if (plan.transformation != Transformation::kPackSubbyte &&
        !plan.tile_padding.has_value()) {
      return Plan::MakeTranspose2D(elem_size, /*inner_block_elems=*/1, a_elems,
                                   b_elems, lda, ldb);
    }
    DCHECK_EQ(ldb % dst_elements_per_byte, 0);
    const int64_t b_col_stride = ldb / dst_elements_per_byte;
    const int max_cols =
        static_cast<int>(kMaxPartialStripScratchBytes / (k * elem_size));
    return SplitPartialStrip(
        a_elems, max_cols, elem_size, b_col_stride, [&](int cols) -> Plan {
          const int64_t row_bytes = int64_t{cols} * elem_size;
          Plan step1 = Plan::MakeSeq(
              Plan::MakeLoop(b_elems, lda, row_bytes,
                             Plan::MakeCopy1D(row_bytes)),
              Plan::MakeOffset(
                  0, int64_t{b_elems} * row_bytes,
                  Plan::MakeFill1D(int64_t{k - b_elems} * row_bytes,
                                   pad_byte)));
          Plan step2 = Plan::MakeInterleave(elem_bits, k, cols, row_bytes);
          return Plan::MakePipe(int64_t{k} * row_bytes, std::move(step1),
                                std::move(step2));
        });
  }

  // Direct 2D deinterleave leaf: unzips `b_elems` `k`-element groups from A
  // into `k` rows of B. On an incomplete edge block (`a_elems < k`) of a tiled
  // input, unzips all `k` rows into a temporary buffer and copies out the
  // `a_elems` valid rows.
  Plan BuildDeinterleaveLeaf(int a_elems, int b_elems, int64_t ldb) const {
    const int k = plan.interleave_size;
    const int elem_size = static_cast<int>(plan.elem_size_in_bytes);
    const int elem_bits =
        (plan.transformation == Transformation::kUnpackSubbyte)
            ? plan.bits_per_element
            : elem_size * 8;
    if (a_elems == k) {
      return Plan::MakeDeinterleave(elem_bits, k, b_elems, ldb);
    }
    DCHECK_LT(a_elems, k);
    DCHECK(plan.a_is_tiled);
    DCHECK_EQ((int64_t{k} * elem_size) % src_elements_per_byte, 0);
    const int64_t a_col_stride =
        (int64_t{k} * elem_size) / src_elements_per_byte;
    const int max_cols =
        static_cast<int>(kMaxPartialStripScratchBytes / (k * elem_size));
    return SplitPartialStrip(
        b_elems, max_cols, a_col_stride, elem_size, [&](int cols) -> Plan {
          const int64_t row_bytes = int64_t{cols} * elem_size;
          Plan step1 = Plan::MakeDeinterleave(elem_bits, k, cols, row_bytes);
          Plan step2 = Plan::MakeLoop(a_elems, row_bytes, ldb,
                                      Plan::MakeCopy1D(row_bytes));
          return Plan::MakePipe(int64_t{k} * row_bytes, std::move(step1),
                                std::move(step2));
        });
  }

  Plan BuildLeaf(int a_elems, int b_elems) const {
    if (plan.inner_kernel_kind == InnerKernelKind::kInterleave) {
      return BuildInterleaveLeaf(a_elems, b_elems, plan.sentinel_lda,
                                 plan.sentinel_ldb);
    }
    if (plan.inner_kernel_kind == InnerKernelKind::kDeinterleave) {
      return BuildDeinterleaveLeaf(a_elems, b_elems, plan.sentinel_ldb);
    }
    DCHECK(plan.inner_kernel_kind == InnerKernelKind::kDefault);
    auto stage_a_then_transpose = [&](int elem_sz, int64_t tmp_lda,
                                      Plan convert_a) {
      return Plan::MakePipe(
          int64_t{b_elems} * tmp_lda, std::move(convert_a),
          Plan::MakeTranspose2D(elem_sz, plan.inner_block_elems, a_elems,
                                b_elems, tmp_lda,
                                plan.sentinel_ldb / dst_elements_per_byte));
    };
    auto transpose_then_stage_b = [&](int elem_sz, int64_t tmp_ldb,
                                      Plan pre_fill, Plan convert_b) {
      Plan t2d = Plan::MakeTranspose2D(
          elem_sz, plan.inner_block_elems, a_elems, b_elems,
          plan.sentinel_lda / src_elements_per_byte, tmp_ldb);
      return Plan::MakePipe(int64_t{a_elems} * tmp_ldb,
                            Plan::MakeSeq(std::move(pre_fill), std::move(t2d)),
                            std::move(convert_b));
    };
    switch (plan.transformation) {
      case Transformation::kNone:
        return Plan::MakeTranspose2D(plan.elem_size_in_bytes,
                                     plan.inner_block_elems, a_elems, b_elems,
                                     plan.sentinel_lda, plan.sentinel_ldb);
      case Transformation::kF64ToEf57: {
        DCHECK_EQ(a_elems % 2, 0);
        const int64_t tmp_lda = int64_t{a_elems} * sizeof(float);
        Plan convert_a = Plan::MakeLoop(b_elems, plan.sentinel_lda, tmp_lda,
                                        Plan::MakeConvertEf57(a_elems / 2));
        return stage_a_then_transpose(sizeof(float), tmp_lda,
                                      std::move(convert_a));
      }
      case Transformation::kPackSubbyte: {
        DCHECK_EQ(plan.elem_size_in_bytes, 1);
        DCHECK_EQ(plan.sentinel_ldb % dst_elements_per_byte, 0);
        // General 2D transpose + bit-pack: transpose `[b_elems, a_elems]` of
        // 1-byte values into `[a_elems, padded_b]` in a temporary buffer
        // (filling with `pad_byte` first if `b_elems` rounds up to a whole
        // byte), then pack each of the `a_elems` rows into B.
        const int padded_b = RoundUpTo<int>(b_elems, dst_elements_per_byte);
        Plan pre_fill =
            (padded_b > b_elems)
                ? Plan::MakeFill1D(int64_t{a_elems} * padded_b, pad_byte)
                : Plan::MakeNoop();
        return transpose_then_stage_b(
            1, padded_b, std::move(pre_fill),
            Plan::MakeLoop(
                a_elems, /*da=*/padded_b,
                plan.sentinel_ldb / dst_elements_per_byte,
                Plan::MakePackSubbyte(plan.bits_per_element, padded_b)));
      }
      case Transformation::kUnpackSubbyte: {
        DCHECK_EQ(plan.elem_size_in_bytes, 1);
        DCHECK_EQ(plan.sentinel_lda % src_elements_per_byte, 0);
        // General 2D bit-unpack + transpose: unpack `b_elems` rows of
        // `padded_a` values from A into 1-byte values in a temporary buffer,
        // then transpose `[b_elems, a_elems]` into B.
        const int padded_a = RoundUpTo<int>(a_elems, src_elements_per_byte);
        return stage_a_then_transpose(
            1, padded_a,
            Plan::MakeLoop(
                b_elems, plan.sentinel_lda / src_elements_per_byte,
                /*db=*/padded_a,
                Plan::MakeUnpackSubbyte(plan.bits_per_element, padded_a)));
      }
    }
    LOG(FATAL) << "Unhandled transformation "
               << static_cast<int>(plan.transformation);
  }

  // First pass: builds the `Plan` that transfers (copies, transposes, or
  // transforms) the valid array elements from `a` to `b` for
  // `chunk_loops[idx..]`. Unused padding slots in partial output tiles are
  // left for `BuildPadding`.
  //
  // `rem_bounds[g]` holds `{valid, alloc}` along group `g` inside the current
  // enclosing iteration (`0 <= valid <= alloc`). Stepping a loop of unit width
  // `u = loop.unit_size` partitions `[0, valid)` into `valid / u` full units
  // (`{u, u}`) and an optional trailing unit (`{valid % u, min(u, alloc -
  // full_valid * u)}`).
  Plan BuildTransfer(size_t idx, int a_elems, int b_elems,
                     std::vector<GroupBounds>& rem_bounds) const {
    if (idx == chunk_loops.size()) {
      DCHECK(!plan.inner_kernel_is_memcpy());
      DCHECK_GT(a_elems, 0);
      DCHECK_GT(b_elems, 0);
      return BuildLeaf(a_elems, b_elems);
    }

    const Loop& loop = chunk_loops[idx];
    const int g = loop.group_id;
    const GroupBounds saved = rem_bounds[g];
    const int64_t u = loop.unit_size;

    // Emits `count` full (non-partial) tiles/elements of `loop`:
    //   - Innermost memcpy loop -> single `Copy1D` or `PackSubbyte` leaf.
    //   - Inner 2D-kernel axis  -> `loop.inc`-wide full blocks + remainder.
    //   - Any other loop        -> plain `Plan::Loop` (`loop.inc == 1`).
    auto emit_full_tiles = [&](int64_t count) -> Plan {
      if (count <= 0) {
        return Plan::MakeNoop();
      }
      if (plan.inner_kernel_is_memcpy() && loop.is_inner_dim_in_a) {
        DCHECK_EQ(idx + 1, chunk_loops.size());
        if (plan.transformation == Transformation::kPackSubbyte) {
          if (count % dst_elements_per_byte == 0 ||
              !plan.tile_padding.has_value()) {
            return Plan::MakePackSubbyte(plan.bits_per_element, count);
          }
          const int64_t full =
              (count / dst_elements_per_byte) * dst_elements_per_byte;
          return Plan::MakeSeq(
              Plan::MakePackSubbyte(plan.bits_per_element, full),
              Plan::MakeOffset(
                  full, full / dst_elements_per_byte,
                  Plan::MakePipe(
                      dst_elements_per_byte,
                      Plan::MakeSeq(
                          Plan::MakeFill1D(dst_elements_per_byte, pad_byte),
                          Plan::MakeCopy1D(count - full)),
                      Plan::MakePackSubbyte(plan.bits_per_element,
                                            dst_elements_per_byte))));
        }
        if (plan.transformation == Transformation::kUnpackSubbyte) {
          return Plan::MakeUnpackSubbyte(plan.bits_per_element, count);
        }
        return Plan::MakeCopy1D(count * plan.elem_size_in_bytes);
      }
      if (!plan.inner_kernel_is_memcpy() &&
          (loop.is_inner_dim_in_a || loop.is_inner_dim_in_b)) {
        const int64_t block = loop.inc;
        DCHECK_GT(block, 0);
        const int64_t full_blocks = count / block;
        const int64_t rem = count % block;
        auto build_child = [&](int width) -> Plan {
          const int next_a = loop.is_inner_dim_in_a ? width : a_elems;
          const int next_b = loop.is_inner_dim_in_b ? width : b_elems;
          return BuildTransfer(idx + 1, next_a, next_b, rem_bounds);
        };
        Plan full_plan =
            (full_blocks > 0)
                ? Plan::MakeLoop(full_blocks, InputByteOffset(loop, block),
                                 OutputByteOffset(loop, block),
                                 build_child(static_cast<int>(block)))
                : Plan::MakeNoop();
        const int64_t rem_start = full_blocks * block;
        Plan rem_plan =
            (rem > 0) ? Plan::MakeOffset(InputByteOffset(loop, rem_start),
                                         OutputByteOffset(loop, rem_start),
                                         build_child(static_cast<int>(rem)))
                      : Plan::MakeNoop();
        return Plan::MakeSeq(std::move(full_plan), std::move(rem_plan));
      }
      DCHECK_EQ(loop.inc, 1);
      return Plan::MakeLoop(
          count, InputByteOffset(loop, 1), OutputByteOffset(loop, 1),
          BuildTransfer(idx + 1, a_elems, b_elems, rem_bounds));
    };

    Plan transfer;
    {
      // Scoped so `rem_bounds[g]` is restored to `saved` before `BuildPadding`
      // runs at `pad_idx` below.
      absl::Cleanup restore = [&] { rem_bounds[g] = saved; };
      const int64_t full_valid = saved.valid / u;
      const int64_t part_valid = saved.valid % u;

      rem_bounds[g] = GroupBounds{u, u};
      Plan full_plan = emit_full_tiles(full_valid);

      Plan partial_plan = Plan::MakeNoop();
      if (part_valid > 0) {
        DCHECK(!loop.is_inner_dim_in_a && !loop.is_inner_dim_in_b);
        rem_bounds[g] =
            GroupBounds{part_valid, std::min(u, saved.alloc - full_valid * u)};
        partial_plan = Plan::MakeOffset(
            InputByteOffset(loop, full_valid),
            OutputByteOffset(loop, full_valid),
            BuildTransfer(idx + 1, a_elems, b_elems, rem_bounds));
      }
      transfer = Plan::MakeSeq(std::move(full_plan), std::move(partial_plan));
    }

    if (pad_idx == idx) {
      return Plan::MakeSeq(std::move(transfer), BuildPadding(idx, rem_bounds));
    }
    return transfer;
  }

  // Emits the padding plan for `loops[idx..]`. Stepping `loop` by
  // `u = loop.unit_size` partitions `[0, alloc)` into up to four ranges:
  //   1. `[0, full_valid)`: full valid units (`{u, u}`, search deeper).
  //   2. `full_valid`: straddling unit if `valid % u > 0`
  //      (`{part_valid, min(u, alloc - full_valid * u)}`, search deeper).
  //   3. `[pad_begin, full_alloc)`: full padding units (`{0, u}`, fill all).
  //   4. `full_alloc`: trailing partial padding unit if `alloc % u > 0` and
  //      `full_alloc >= pad_begin` (`{0, part_alloc}`, fill all).
  // When `is_padding` is true, an enclosing loop is already in padding, so
  // `valid` is treated as 0 and all of `[0, alloc)` falls into (3) and (4).
  Plan PadFrom(absl::Span<const Loop> loops, size_t idx, bool is_padding,
               std::vector<GroupBounds>& rem_bounds) const {
    if (idx == loops.size()) {
      return is_padding ? Plan::MakeFill1D(plan.elem_size_in_bytes, pad_byte)
                        : Plan::MakeNoop();
    }
    const Loop& loop = loops[idx];
    const int g = loop.group_id;
    const GroupBounds saved = rem_bounds[g];
    absl::Cleanup restore = [&] { rem_bounds[g] = saved; };
    const int64_t u = loop.unit_size;

    if (!is_padding && plan.inner_kernel_kind == InnerKernelKind::kInterleave &&
        loop.is_inner_dim_in_b) {
      if (idx + 1 == loops.size()) {
        return Plan::MakeNoop();
      }
      // `BuildInterleaveLeaf` already pads trailing slots along this dimension
      // for valid columns; only recurse across all `k` rows when deeper loops
      // still have padding to fill.
      DCHECK_EQ(u, 1);
      rem_bounds[g] = GroupBounds{1, 1};
      return Plan::MakeLoop(
          saved.alloc, /*da=*/0, loop.ldb,
          PadFrom(loops, idx + 1, /*is_padding=*/false, rem_bounds));
    }

    const int64_t raw_valid = is_padding ? 0 : saved.valid;
    const int64_t valid =
        (u == 1 && dst_elements_per_byte > 1 && loop.is_inner_dim_in_b)
            ? RoundUpTo<int64_t>(raw_valid, dst_elements_per_byte)
            : raw_valid;
    const int64_t full_valid = valid / u;
    const int64_t part_valid = valid % u;
    const int64_t pad_begin = full_valid + (part_valid > 0 ? 1 : 0);
    const int64_t full_alloc = saved.alloc / u;
    const int64_t part_alloc = saved.alloc % u;

    std::vector<Plan> parts;
    if (idx + 1 < loops.size()) {
      if (full_valid > 0) {
        rem_bounds[g] = GroupBounds{u, u};
        parts.push_back(Plan::MakeLoop(
            full_valid, /*da=*/0, loop.ldb,
            PadFrom(loops, idx + 1, /*is_padding=*/false, rem_bounds)));
      }
      if (part_valid > 0) {
        rem_bounds[g] =
            GroupBounds{part_valid, std::min(u, saved.alloc - full_valid * u)};
        parts.push_back(Plan::MakeOffset(
            /*da=*/0, full_valid * loop.ldb,
            PadFrom(loops, idx + 1, /*is_padding=*/false, rem_bounds)));
      }
    } else {
      DCHECK_EQ(part_valid, 0);
      DCHECK_EQ(part_alloc, 0);
    }
    if (pad_begin < full_alloc) {
      rem_bounds[g] = GroupBounds{0, u};
      parts.push_back(Plan::MakeOffset(
          /*da=*/0, pad_begin * loop.ldb,
          Plan::MakeLoop(
              full_alloc - pad_begin, /*da=*/0, loop.ldb,
              PadFrom(loops, idx + 1, /*is_padding=*/true, rem_bounds))));
    }
    if (part_alloc > 0 && full_alloc >= pad_begin) {
      DCHECK_LT(idx + 1, loops.size());
      rem_bounds[g] = GroupBounds{0, part_alloc};
      parts.push_back(Plan::MakeOffset(
          /*da=*/0, full_alloc * loop.ldb,
          PadFrom(loops, idx + 1, /*is_padding=*/true, rem_bounds)));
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
    std::vector<Loop> loops;
    loops.reserve(chunk_loops.size() - start_idx);
    for (size_t i = start_idx; i < chunk_loops.size(); ++i) {
      const Loop& l = chunk_loops[i];
      if (l.ldb != 0) {
        loops.push_back(l);
      }
    }
    absl::c_sort(loops, [](const Loop& a, const Loop& b) {
      return std::make_tuple(a.ldb, a.unit_size) >
             std::make_tuple(b.ldb, b.unit_size);
    });

    Plan pad_plan = PadFrom(loops, /*idx=*/0, /*is_padding=*/false, rem_bounds);
    if (dst_elements_per_byte > 1) {
      ScalePlanOutputBytes(pad_plan, dst_elements_per_byte);
    }
    return pad_plan;
  }
};

// Builds the execution `Plan` for `chunk_id`.
Plan Planner::BuildChunkPlan(int chunk_id) const {
  DCHECK(!a_dims.empty());
  std::vector<GroupBounds> bounds = chunk_bounds[chunk_id];
  for (const Loop& l : loop_order) {
    if (bounds[l.group_id].alloc == 0) {
      return Plan::MakeNoop();
    }
  }

  std::vector<Loop> loops = loop_order;
  DCHECK_OK(CheckLoopGroupInvariants(loops, bounds));

  const bool is_memcpy = inner_kernel_is_memcpy();
  const int input_elements_per_byte =
      (transformation == Transformation::kUnpackSubbyte)
          ? (8 / bits_per_element)
          : 1;
  const int output_elements_per_byte =
      (transformation == Transformation::kPackSubbyte) ? (8 / bits_per_element)
                                                       : 1;
  const bool did_split =
      CacheBlockLoops(loops, bounds, is_memcpy, input_elements_per_byte,
                      output_elements_per_byte);

  if (did_split || chunk_contiguity != ChunkContiguity::kNone) {
    for (Loop& l : loops) {
      l.contiguity = 0;
    }
    ChooseLoopOrder(loops, is_memcpy, ChunkContiguity::kNone,
                    is_identity_permutation, input_elements_per_byte,
                    output_elements_per_byte);
  }
  DCHECK_OK(CheckLoopGroupInvariants(loops, bounds));

  ChunkPlanBuilder builder(*this, loops, bounds);
  return builder.BuildTransfer(/*idx=*/0, /*a_elems=*/0, /*b_elems=*/0, bounds);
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
  out.chunk_ops = std::move(chunk_ops);
  out.scratch_size = scratch_size;
  out.inner_kernel_is_memcpy = inner_kernel_is_memcpy();
  out.inner_kernel_kind = inner_kernel_kind;
  out.interleave_size = interleave_size;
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

  int ndim = o.dims.size();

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

  ABSL_RETURN_IF_ERROR(ParseTilingSpecification(
      ndim, o.output_tiling,
      /*nonstandard_layout=*/output_contiguity || o.tile_padding.has_value() ||
          o.dest_bits_per_element.has_value(),
      plan.b_tilings));

  // Temporary vectors to hold un-permuted attributes
  absl::InlinedVector<absl::InlinedVector<int64_t, 4>, 3> temp_lda;
  absl::InlinedVector<absl::InlinedVector<int64_t, 4>, 2> temp_a_tilings;

  // Parse the tile and stride specifications.
  ABSL_RETURN_IF_ERROR(ParseTilingSpecification(
      ndim, o.input_tiling,
      /*nonstandard_layout=*/o.input_striding.has_value() || input_contiguity ||
          o.src_bits_per_element.has_value(),
      temp_a_tilings));
  ComputeStrides(plan.elem_size_in_bytes, o.dims, temp_a_tilings, temp_lda);

  // Override outer tile strides if explicit input_striding is provided.
  if (o.input_striding) {
    absl::Span<int64_t const> input_strides_in_bytes = *o.input_striding;
    if (input_strides_in_bytes.size() != o.dims.size()) {
      return InvalidArgument(
          "dims and input_striding must have equal sizes, "
          "got %d and %d",
          o.dims.size(), input_strides_in_bytes.size());
    }
    temp_lda[0].assign(input_strides_in_bytes.begin(),
                       input_strides_in_bytes.end());
  }

  // Sort the dimensions from slowest-varying (largest strides) to
  // fastest-varying (smallest strides).
  // Maps new input dim -> old input dim
  std::vector<int64_t> dim_order(ndim);
  absl::c_iota(dim_order, 0);

  auto cost = [&](int k) {
    const int64_t outer_stride = temp_lda[0].at(k);
    const int64_t inner_stride = InnermostStride(k, temp_lda, temp_a_tilings);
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
  plan.lda.resize(temp_lda.size());
  for (auto& level : plan.lda) {
    level.reserve(ndim);
  }
  plan.a_tilings.resize(temp_a_tilings.size());
  for (auto& level : plan.a_tilings) {
    level.reserve(ndim);
  }

  for (int i = 0; i < ndim; ++i) {
    int old_idx = dim_order[i];
    plan.a_dims.push_back(o.dims[old_idx]);
    plan.permutation.push_back(inv_dim_order[o.permutation[i]]);
    for (size_t l = 0; l < temp_lda.size(); ++l) {
      plan.lda[l].push_back(temp_lda[l][old_idx]);
    }
    for (size_t l = 0; l < temp_a_tilings.size(); ++l) {
      plan.a_tilings[l].push_back(temp_a_tilings[l][old_idx]);
    }
  }

  plan.a_is_tiled = HasNonTrivialTiling(plan.a_tilings);
  plan.b_is_tiled = HasNonTrivialTiling(plan.b_tilings);
  if (plan.a_is_tiled && plan.b_is_tiled) {
    return Unimplemented(
        "Only one of the input and output may have a non-trivial tiling, "
        "got tilings: %s and %s",
        FormatLevels(plan.a_tilings), FormatLevels(plan.b_tilings));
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
      if (plan.a_dims.empty() || plan.a_dims.back() % 2 != 0 ||
          InnermostStride(ndim - 1, plan.lda, plan.a_tilings) !=
              sizeof(float)) {
        return InvalidArgument(
            "EF57 conversion requires a stride-%d dimension whose size is a "
            "multiple of 2",
            sizeof(float));
      }
      break;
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
      const int64_t blocks = CeilOfRatio(iterations, base_loop.inc);
      const int64_t blocks_per_task =
          CeilOfRatio<int64_t>(blocks, base_loop.parallelism);

      const int64_t start =
          std::min(iterations, task_id * blocks_per_task * base_loop.inc);
      const int64_t end =
          std::min(iterations, (task_id + 1) * blocks_per_task * base_loop.inc);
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
  if (a_dims.empty()) {
    a_dims.push_back(1);
    permutation.push_back(0);
    for (auto& level : lda) {
      level.push_back(elem_size_in_bytes);
    }
    for (auto& level : a_tilings) {
      level.push_back(1);
    }
    for (auto& level : b_tilings) {
      level.push_back(1);
    }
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

  std::vector<int64_t> b_dims = Permute(a_dims, permutation);
  ComputeStrides(elem_size_in_bytes, b_dims, b_tilings, ldb);

  // 1. Turn each dimension into its outer tile loop (level 0) plus any inner
  //    tile loops (levels 1..L). At most one of A and B is tiled, so at each
  //    level `l` at most one of `a_tilings[l]` and `b_tilings[l]` is > 1.
  loop_order.clear();
  group_bounds.clear();
  group_bounds.reserve(ndim);
  const int num_a_levels = static_cast<int>(a_tilings.size());
  const int num_b_levels = static_cast<int>(b_tilings.size());
  const int num_levels = std::max(num_a_levels, num_b_levels);

  for (int i = 0; i < ndim; ++i) {
    const int b_dim = inverse_permutation[i];
    const int64_t dim_size = a_dims[i];

    auto level_tile_size = [&](int l) -> int64_t {
      if (l >= num_levels) {
        return 1;
      }
      const int64_t ta = (l < num_a_levels) ? a_tilings[l][i] : 1;
      const int64_t tb = (l < num_b_levels) ? b_tilings[l][b_dim] : 1;
      return std::max(ta, tb);
    };

    const int64_t t0 = level_tile_size(0);
    const bool has_remainder = (dim_size % t0 != 0);
    // Tiled dimensions with a remainder share one `group_id` so inner loop
    // bounds stay coupled to the enclosing tile. Evenly-divided dimensions
    // give each level its own single-loop group (`unit_size = 1`).
    int shared_g = -1;
    if (has_remainder) {
      shared_g = static_cast<int>(group_bounds.size());
      group_bounds.push_back(GroupBounds{dim_size, RoundUpTo(dim_size, t0)});
    }
    auto push_level = [&](int64_t ext, int64_t unit_size, int64_t stride_a,
                          int64_t stride_b) {
      int g = shared_g;
      if (!has_remainder) {
        g = static_cast<int>(group_bounds.size());
        group_bounds.push_back(GroupBounds{ext, ext});
        unit_size = 1;
      }
      loop_order.push_back(Loop{/*group_id=*/g, /*unit_size=*/unit_size,
                                /*lda=*/stride_a, /*ldb=*/stride_b});
    };
    push_level(CeilOfRatio(dim_size, t0), t0, lda[0][i] * (a_is_tiled ? 1 : t0),
               ldb[0][b_dim] * (b_is_tiled ? 1 : t0));

    for (int l = 0; l < num_levels; ++l) {
      const int64_t parent_u = level_tile_size(l);
      const int64_t child_u = level_tile_size(l + 1);
      if (parent_u == child_u) {
        continue;
      }
      push_level(parent_u / child_u, child_u,
                 a_is_tiled ? lda[l + 1][i] : (lda[0][i] * child_u),
                 b_is_tiled ? ldb[l + 1][b_dim] : (ldb[0][b_dim] * child_u));
    }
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
    loop_order.push_back(Loop{/*group_id=*/0, /*unit_size=*/1,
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
  auto find_stride1_loop = [&](int64_t Loop::* stride) {
    int fallback = -1;
    for (int i = static_cast<int>(loop_order.size()) - 1; i >= 0; --i) {
      if (loop_order[i].unit_size == 1 &&
          loop_order[i].*stride == elem_size_in_bytes) {
        if (MaxValidTripCount(loop_order[i], loop_order, group_bounds) > 1) {
          return i;
        }
        if (fallback < 0) {
          fallback = i;
        }
      }
    }
    return fallback;
  };
  int loop_b_idx = find_stride1_loop(&Loop::ldb);
  CHECK_GE(loop_b_idx, 0);

  int loop_a_idx =
      (loop_order[loop_b_idx].lda == elem_size_in_bytes &&
       MaxValidTripCount(loop_order[loop_b_idx], loop_order, group_bounds) > 1)
          ? loop_b_idx
          : find_stride1_loop(&Loop::lda);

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

  // If A has no stride-1 loop (e.g. strided or negative-stride input), append a
  // synthetic size-1 stride-1 loop for A.
  if (loop_a_idx < 0) {
    loop_a_idx = static_cast<int>(loop_order.size());
    const int synthetic_group_id = static_cast<int>(group_bounds.size());
    group_bounds.push_back(GroupBounds{1, 1});
    loop_order.push_back(Loop{/*group_id=*/synthetic_group_id, /*unit_size=*/1,
                              /*lda=*/elem_size_in_bytes, /*ldb=*/0});
    a_dims.push_back(1);
    permutation.push_back(ndim);
    for (auto& level : lda) {
      level.push_back(elem_size_in_bytes);
    }
    for (auto& level : ldb) {
      level.push_back(0);
    }
    for (auto& level : a_tilings) {
      level.push_back(1);
    }
    for (auto& level : b_tilings) {
      level.push_back(1);
    }
    ++ndim;
  }

  loop_order[loop_a_idx].is_inner_dim_in_a = true;
  loop_order[loop_b_idx].is_inner_dim_in_b = true;

  const bool is_memcpy = (loop_a_idx == loop_b_idx);
  const int input_elements_per_byte =
      (transformation == Transformation::kUnpackSubbyte)
          ? (8 / bits_per_element)
          : 1;
  const int output_elements_per_byte =
      (transformation == Transformation::kPackSubbyte) ? (8 / bits_per_element)
                                                       : 1;
  if (is_memcpy) {
    if (transformation == Transformation::kF64ToEf57) {
      return InvalidArgument(
          "Memcpy-based plans cannot be used with transformations.");
    }
    inner_kernel_kind = InnerKernelKind::kMemcpy;
    inner_block_elems = -1;
    outer_block_elems_a = -1;
    outer_block_elems_b = -1;
    if (transformation == Transformation::kPackSubbyte ||
        transformation == Transformation::kUnpackSubbyte) {
      loop_order[loop_a_idx].inc =
          std::max(input_elements_per_byte, output_elements_per_byte);
    }
  } else {
    sentinel_lda = loop_order[loop_b_idx].lda;
    sentinel_ldb = loop_order[loop_a_idx].ldb;

    const Loop& la = loop_order[loop_a_idx];
    const Loop& lb = loop_order[loop_b_idx];
    const int64_t a_full = LoopExtent(la, loop_order, group_bounds);
    const int64_t b_full = LoopExtent(lb, loop_order, group_bounds);
    const int64_t a_trip = MaxValidTripCount(la, loop_order, group_bounds);
    const int64_t b_trip = MaxValidTripCount(lb, loop_order, group_bounds);

    const int max_outer_block_elems =
        std::max<int>(1, kMaxOuterBlockSizeBytes / elem_size_in_bytes);
    const int max_inner_block_bytes =
        GetMaxTransposeInnerBlockSizeBytes(elem_size_in_bytes);
    const int max_inner_block_elems = std::min<int>(
        max_outer_block_elems, max_inner_block_bytes / elem_size_in_bytes);
    // Cap the auto vectorized interleave strip size at the 32 byte block
    // scale (at most 2048 elements for 1 byte types, or 28 KiB across input
    // and output at K = 7) so strips fit in L1D and kF64ToEf57 scratch stays
    // within kStackScratchBytes (4 KiB).
    constexpr int kMaxInterleaveBlockBytes = 32;
    const int max_interleave_block_elems =
        std::min(max_inner_block_bytes, kMaxInterleaveBlockBytes) /
        elem_size_in_bytes;

    const bool is_plain = transformation == Transformation::kNone;
    const int64_t interleave_stride = b_full * elem_size_in_bytes;
    const int64_t deinterleave_stride = a_full * elem_size_in_bytes;
    // Direct 2D interleave/deinterleave pads/unpads incomplete inner `K`-blocks
    // only when that side is tiled; untiled axes must divide cleanly by `K`.
    const bool b_ok =
        b_is_tiled || group_bounds[lb.group_id].valid % b_full == 0;
    const bool a_ok =
        a_is_tiled || group_bounds[la.group_id].valid % a_full == 0;

    // Direct 2D interleave or deinterleave when one array's small innermost
    // loop (`K`) sits right next to the other array's innermost loop in memory.
    // The sub-byte interleave/deinterleave kernels pack one column of rows
    // into a single 32-bit word (`sizeof(uint32_t) * CHAR_BIT` bits).
    constexpr int kSubbyteInterleaveWordBits = sizeof(uint32_t) * 8;
    inner_kernel_kind = InnerKernelKind::kDefault;
    if (b_ok && sentinel_ldb == interleave_stride &&
        ((is_plain &&
          SmallDimKernelIsFaster(InnerKernelKind::kInterleave, b_full,
                                 elem_size_in_bytes) &&
          a_trip >= 8) ||
         (transformation == Transformation::kPackSubbyte &&
          b_full * bits_per_element == kSubbyteInterleaveWordBits))) {
      const int k = static_cast<int>(b_full);
      inner_kernel_kind = InnerKernelKind::kInterleave;
      interleave_size = k;
      inner_block_elems = 1;
      outer_block_elems_a = std::min<int64_t>(
          a_trip, max_interleave_block_elems * max_outer_block_elems);
      outer_block_elems_b = 1;
      loop_order[loop_a_idx].inc = outer_block_elems_a;
      loop_order[loop_b_idx].inc = k;
    } else if (a_ok && sentinel_lda == deinterleave_stride &&
               ((is_plain &&
                 SmallDimKernelIsFaster(InnerKernelKind::kDeinterleave, a_full,
                                        elem_size_in_bytes) &&
                 b_trip >= 8) ||
                (transformation == Transformation::kUnpackSubbyte &&
                 a_full * bits_per_element == kSubbyteInterleaveWordBits))) {
      const int k = static_cast<int>(a_full);
      inner_kernel_kind = InnerKernelKind::kDeinterleave;
      interleave_size = k;
      inner_block_elems = 1;
      outer_block_elems_a = 1;
      outer_block_elems_b = std::min<int64_t>(
          b_trip, max_interleave_block_elems * max_outer_block_elems);
      loop_order[loop_a_idx].inc = k;
      loop_order[loop_b_idx].inc = outer_block_elems_b;
    }

    if (inner_kernel_kind == InnerKernelKind::kDefault) {
      int inner_bs = max_inner_block_elems;
      while (inner_bs > 1 && inner_bs > std::min(a_trip, b_trip)) {
        inner_bs /= 2;
      }
      inner_bs = std::max(inner_bs, 1);
      inner_block_elems = inner_bs;
      outer_block_elems_a = std::max<int64_t>(
          1, FloorOfRatio<int64_t>(
                 std::min<int64_t>(max_outer_block_elems, a_trip), inner_bs));
      outer_block_elems_b = std::max<int64_t>(
          1, FloorOfRatio<int64_t>(
                 std::min<int64_t>(max_outer_block_elems, b_trip), inner_bs));
      const int64_t default_a_align =
          (transformation == Transformation::kF64ToEf57)
              ? 2
              : input_elements_per_byte;
      const int64_t default_b_align = output_elements_per_byte;
      loop_order[loop_a_idx].inc =
          RoundUpTo<int64_t>(inner_bs * outer_block_elems_a, default_a_align);
      loop_order[loop_b_idx].inc =
          RoundUpTo<int64_t>(inner_bs * outer_block_elems_b, default_b_align);
    }
  }

  // Identify contiguous loops for chunk scheduling.
  // Loops with smallest strides in the contiguous buffer form the contiguous
  // region. Accumulate loops until their combined iteration count reaches
  // the target chunk size.
  IdentifyContiguousLoops();
  ChooseLoopOrder(loop_order, inner_kernel_is_memcpy(), chunk_contiguity,
                  is_identity_permutation, input_elements_per_byte,
                  output_elements_per_byte);

  // It is a required invariant of the loop order that inner tile levels always
  // appear after any enclosing loop of the same dimension. This is enforced
  // by the hard constraint in ChooseLoopOrder.

  // The stride-1 loop must be innermost for a memcpy loop.
  DCHECK(!inner_kernel_is_memcpy() || loop_order.back().is_inner_dim_in_a)
      << ToString();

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
    Plan chunk_plan = BuildChunkPlan(chunk_id);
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
              Plan::MakeOffset(0, unpacked_elems,
                               Plan::MakeFill1D(pack_elems - unpacked_elems,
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

void ChooseLoopOrder(std::vector<Loop>& loop_order, bool is_memcpy,
                     ChunkContiguity chunk_contiguity,
                     bool is_identity_permutation, int input_elements_per_byte,
                     int output_elements_per_byte) {
  // Loop order heuristic: try to make loops with small strides innermost.
  // We use a greedy selection to pick loops from slowest-varying to
  // fastest-varying, subject to hard constraints:
  // 1. If the inner kernel is a memcpy, the stride-1 dimension MUST be
  //    innermost.
  // 2. Within each `group_id`, loops MUST appear in strictly descending
  //    `unit_size` order (outer before inner).
  struct Candidate {
    Loop loop;
    // Fixed depth within `loop.group_id`: count of loops in the input with the
    // same `group_id` and strictly larger `unit_size`. Used as a tie-breaker so
    // outer loops precede inner loops on equal cache-miss cost.
    int depth = 0;
  };
  std::vector<Candidate> remaining;
  remaining.reserve(loop_order.size());
  for (const Loop& l : loop_order) {
    int depth = 0;
    for (const Loop& other : loop_order) {
      if (other.group_id == l.group_id && other.unit_size > l.unit_size) {
        ++depth;
      }
    }
    remaining.push_back(Candidate{l, depth});
  }
  loop_order.clear();
  loop_order.reserve(remaining.size());

  // Computes a sort key for each candidate loop, returning a 4-tuple:
  //   <contiguity, -miss_cost, depth, -stride_tie_breaker>
  // Lexicographical ordering selects the smallest tuple first, placing that
  // loop into an outer position (from slowest-varying to fastest-varying):
  // 1. Contiguity category (non-contiguous loops placed in outer loops).
  // 2. Primary cost: cache-line misses (higher miss cost placed in outer
  //    loops).
  // 3. Group depth: prefer outer loops before inner loops on ties.
  // 4. Secondary tie-breaker: when cache misses and depth tie, the loop
  //    with larger minimum stride goes outer to favor better locality in at
  //    least one buffer for the inner loop.
  auto soft_cost =
      [&](const Candidate& cand) -> std::tuple<int, double, int, double> {
    const Loop& l = cand.loop;
    int64_t a_stride = std::abs(l.lda);
    if (!is_memcpy && l.is_inner_dim_in_a) {
      a_stride *= l.inc;
    }
    int64_t b_stride = std::abs(l.ldb);
    if (!is_memcpy && l.is_inner_dim_in_b) {
      b_stride *= l.inc;
    }

    const double a_bytes =
        static_cast<double>(a_stride) / input_elements_per_byte;
    const double b_bytes =
        static_cast<double>(b_stride) / output_elements_per_byte;

    switch (chunk_contiguity) {
      case ChunkContiguity::kOutput:
        return std::make_tuple(
            0, -static_cast<double>(std::abs(l.ldb)) / output_elements_per_byte,
            cand.depth, 0.0);
      case ChunkContiguity::kInput:
        return std::make_tuple(
            0, -static_cast<double>(std::abs(l.lda)) / input_elements_per_byte,
            cand.depth, 0.0);
      case ChunkContiguity::kNone: {
        constexpr double kOutputPenalty = 1.01;
        const double min_stride =
            std::min<double>(a_bytes * kOutputPenalty, b_bytes);

        // For memcpy-based identity linearizers/delinearizers, preserve the
        // baseline std::min cost to keep 2D layout tile pairings intact.
        if (is_identity_permutation && is_memcpy) {
          return std::make_tuple(l.contiguity, -min_stride, 0, 0.0);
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

        const double misses_a =
            std::min(1.0, a_bytes / kCacheLineBytes) +
            kPagePenalty * std::min(1.0, a_bytes / kPageBytes);
        const double misses_b =
            std::min(1.0, b_bytes / kCacheLineBytes) +
            kPagePenalty * std::min(1.0, b_bytes / kPageBytes);
        const double base_cost = misses_a + misses_b * kOutputPenalty;

        // Break ties among loops with full cache-line misses using group depth
        // and minimum stride across both buffers.
        return std::make_tuple(l.contiguity, -base_cost, cand.depth,
                               -min_stride);
      }
    }
  };

  while (!remaining.empty()) {
    int best_idx = -1;
    for (int i = 0; i < remaining.size(); ++i) {
      const Loop& l = remaining[i].loop;

      // Hard constraint 1: memcpy kernel requirement.
      if (is_memcpy && l.is_inner_dim_in_a && remaining.size() > 1) {
        continue;
      }

      // Hard constraint 2: keep outer (larger `unit_size`) loops before inner
      // loops of the same group.
      auto is_enclosing = [&](const Candidate& r) {
        return r.loop.group_id == l.group_id && r.loop.unit_size > l.unit_size;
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
  auto loop_iterations = [&](const Loop& loop) {
    int64_t size = (tile_padding.has_value() && b_is_tiled)
                       ? LoopExtent(loop, loop_order, group_bounds)
                       : MaxValidTripCount(loop, loop_order, group_bounds);
    return CeilOfRatio<int64_t>(size, loop.inc);
  };

  // Estimate the number of bytes each iteration of each loop processes.
  absl::InlinedVector<int64_t, 4> work_in_bytes(loop_order.size());
  int64_t acc = elem_size_in_bytes;
  for (const Loop& l : loop_order) {
    acc *= l.inc;
  }
  auto work_it = work_in_bytes.rbegin();
  for (auto it = loop_order.rbegin(); it != loop_order.rend(); ++it) {
    *work_it++ = acc;
    acc *= loop_iterations(*it);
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

    for (const Loop& loop : loop_order) {
      accumulate_byte_range(loop, loop.lda, a_is_tiled, input_min, input_max);
      accumulate_byte_range(loop, loop.ldb, b_is_tiled, output_min, output_max);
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
    case Transformation::kPackSubbyte:
      transformation_str = absl::StrCat("pack(", bits_per_element, ")");
      break;
    case Transformation::kUnpackSubbyte:
      transformation_str = absl::StrCat("unpack(", bits_per_element, ")");
      break;
  }
  std::string inner_kernel_str;
  switch (inner_kernel_kind) {
    case InnerKernelKind::kDefault:
      inner_kernel_str = "default";
      break;
    case InnerKernelKind::kMemcpy:
      inner_kernel_str = "memcpy";
      break;
    case InnerKernelKind::kInterleave:
      inner_kernel_str = absl::StrCat("interleave(", interleave_size, ")");
      break;
    case InnerKernelKind::kDeinterleave:
      inner_kernel_str = absl::StrCat("deinterleave(", interleave_size, ")");
      break;
  }
  std::string tile_padding_str = tile_padding.has_value()
                                     ? absl::StrFormat("0x%02x", *tile_padding)
                                     : "none";
  return absl::StrFormat(
      "elem_size=%d a_dims=%s b_dims=%s permutation=%s a_tilings=%s "
      "b_tilings=%s lda=%s ldb=%s "
      "outer_bs=[%d,%d] inner_bs=%d inner_kernel=%s "
      "transformation=%s tile_padding=%s group_bounds=[%s] scratch_size=%d "
      "num_chunks_requested=%d\n"
      "loops:\n      %s\n"
      "chunks:\n%s\n"
      "plans:\n%s",
      elem_size_in_bytes, absl::StrJoin(a_dims, ","),
      absl::StrJoin(Permute(a_dims, permutation), ","),
      absl::StrJoin(permutation, ","), FormatLevels(a_tilings),
      FormatLevels(b_tilings), FormatLevels(lda), FormatLevels(ldb),
      outer_block_elems_a, outer_block_elems_b, inner_block_elems,
      inner_kernel_str, transformation_str, tile_padding_str,
      format_bounds(group_bounds), scratch_size, num_chunks_requested,
      absl::StrJoin(loop_order, "\n      ", format_loop), chunks_str,
      plans_str);
}

void Planner::IdentifyContiguousLoops() {
  if (chunk_contiguity != ChunkContiguity::kNone) {
    int64_t target_chunk_bytes = CeilOfRatio<int64_t>(
        num_elems * elem_size_in_bytes, num_chunks_requested);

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
    // Preserve loops explicitly flagged as stride-1 inner dimensions (used by
    // direct unit-test callers; `Planner::Initialize` assigns those flags after
    // `RemoveTrivialLoops` and synthesizes a size-1 loop if needed).
    if (loop.is_inner_dim_in_a || loop.is_inner_dim_in_b) {
      return false;
    }
    // Within a group `unit_size` strictly decreases, so every inner loop has
    // `extent >= 2`. Only an outermost loop covering the entire group has
    // `extent == 1`.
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
        outer.lda == inner.lda * bounds[inner.group_id].alloc &&
        outer.ldb == inner.ldb * bounds[inner.group_id].alloc) {
      const int64_t merged_ext =
          bounds[outer.group_id].alloc * bounds[inner.group_id].alloc;
      bounds[outer.group_id] = GroupBounds{merged_ext, merged_ext};
      bounds[inner.group_id] = GroupBounds{0, 0};
      group_size[inner.group_id] = 0;
      outer.lda = inner.lda;
      outer.ldb = inner.ldb;
      outer.is_inner_dim_in_a =
          inner.is_inner_dim_in_a || outer.is_inner_dim_in_a;
      outer.is_inner_dim_in_b =
          inner.is_inner_dim_in_b || outer.is_inner_dim_in_b;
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
                     absl::Span<const GroupBounds> bounds, bool is_memcpy,
                     int input_elements_per_byte,
                     int output_elements_per_byte) {
  DCHECK_GE(input_elements_per_byte, 1);
  DCHECK_LE(input_elements_per_byte, 8);
  DCHECK_GE(output_elements_per_byte, 1);
  DCHECK_LE(output_elements_per_byte, 8);
  // Split long loops into ~256 KiB blocks (half of a typical L2 cache) along
  // their larger stride so `ChooseLoopOrder` can interleave them around another
  // dimension.
  //
  // Example: `float[64, 224, 224, 3]` -> `[224, 224, 3, 64]` (coalesced to
  // `[64, 150528]` -> `[150528, 64]`):
  //   Before (walks 38 MiB of B per pass of dim 0):
  //     Loop(count=4, da=9633792, db=64,
  //       Loop(count=9408, da=64, db=4096,
  //         Transpose2D(a_elems=16, b_elems=16)))
  //   After (each inner pass stays within 256 KiB of B):
  //     Loop(count=147, da=4096, db=262144,
  //       Loop(count=4, da=9633792, db=64,
  //         Loop(count=64, da=64, db=4096,
  //           Transpose2D(a_elems=16, b_elems=16))))
  //
  // If `ChooseLoopOrder` leaves `outer` and `inner` adjacent, `Plan::MakeLoop`
  // collapses them back into one loop automatically.
  constexpr int64_t kSplitTargetBytes = 256 * 1024;
  // Require each inner block to cover at least one 4 KiB page of output writes
  // so we don't shatter sequential write streams (like `512^3 perm {2, 0, 1}`)
  // into tiny 512 B bursts separated by multi-megabyte jumps.
  constexpr int64_t kMinSplitBurstBytes = 4096;

  // Splitting only helps when `ChooseLoopOrder` has another loop to interleave
  // between `outer` and `inner` (a memcpy leaf is pinned innermost).
  const int64_t reorderable = absl::c_count_if(loops, [&](const Loop& l) {
    return !(is_memcpy && l.is_inner_dim_in_a);
  });
  if (reorderable < 2) {
    return false;
  }

  std::vector<Loop> out;
  out.reserve(loops.size() * 2);
  bool did_split = false;
  for (const Loop& orig : loops) {
    // Never split the contiguous `Copy1D`/`PackSubbyte` memcpy leaf or a
    // zero-stride loop.
    if (orig.lda == 0 || orig.ldb == 0 ||
        (is_memcpy && orig.is_inner_dim_in_a)) {
      out.push_back(orig);
      continue;
    }
    // Avoid tiny inner loops (especially on `memcpy` plans where each inner
    // iteration is already a contiguous copy).
    const int64_t min_blocks = is_memcpy ? 8 : 4;
    const int64_t max_step = kSplitTargetBytes / min_blocks;
    const int64_t abs_lda = std::abs(orig.lda);
    const int64_t abs_ldb = std::abs(orig.ldb);
    // Guard stride products against int64 overflow on multi-gigabyte tensors.
    if (orig.inc <= 0 ||
        abs_lda > (max_step * input_elements_per_byte) / orig.inc ||
        abs_ldb > (max_step * output_elements_per_byte) / orig.inc) {
      out.push_back(orig);
      continue;
    }
    const int64_t a_step = (orig.inc * abs_lda) / input_elements_per_byte;
    const int64_t b_step = (orig.inc * abs_ldb) / output_elements_per_byte;
    const int64_t step = std::max(a_step, b_step);
    const int64_t blocks = kSplitTargetBytes / step;
    DCHECK_GE(blocks, min_blocks);
    const int64_t factor = blocks * orig.inc;
    if (factor >= MaxValidTripCount(orig, loops, bounds) ||
        (factor * abs_ldb) / output_elements_per_byte < kMinSplitBurstBytes) {
      out.push_back(orig);
      continue;
    }
    // Uniformly split `orig` inside its existing `group_id`. Its `unit_size`
    // falls strictly between its enclosing span and `orig.unit_size`, so
    // sibling loops and `GroupBounds` require no adjustment.
    Loop outer = orig;
    outer.unit_size *= factor;
    outer.lda *= factor;
    outer.ldb *= factor;
    outer.is_inner_dim_in_a = false;
    outer.is_inner_dim_in_b = false;
    outer.inc = 1;
    out.push_back(outer);
    out.push_back(orig);
    did_split = true;
  }
  if (did_split) {
    loops = std::move(out);
  }
  return did_split;
}

}  // namespace transpose_internal
}  // namespace xla
