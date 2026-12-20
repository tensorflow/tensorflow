/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/runtime/buffer_use.h"

#include "absl/algorithm/container.h"
#include "absl/types/span.h"
#include "xla/service/buffer_allocation.h"

namespace xla {

namespace {

// Returns true if `slice` conflicts with one of `slices`: it overlaps it, or
// both are the same zero-size slice.
bool ConflictsWithAny(absl::Span<const BufferAllocation::Slice> slices,
                      const BufferAllocation::Slice& slice) {
  return absl::c_any_of(slices, [&](const BufferAllocation::Slice& other) {
    return other.OverlapsWith(slice) || other == slice;
  });
}

}  // namespace

BufferUse::ReadWriteSet::ReadWriteSet() = default;

void BufferUse::ReadWriteSet::Add(const BufferUse& use) {
  switch (use.access()) {
    case BufferUse::MemoryAccess::kRead:
      AddRead(use);
      break;
    case BufferUse::MemoryAccess::kWrite:
      AddWrite(use);
      break;
  }
}

void BufferUse::ReadWriteSet::AddRead(const BufferUse& use) {
  read_.push_back(use.slice());
}

void BufferUse::ReadWriteSet::AddWrite(const BufferUse& use) {
  write_.push_back(use.slice());
}

void BufferUse::ReadWriteSet::AddAll(absl::Span<const BufferUse> uses) {
  for (const auto& use : uses) {
    Add(use);
  }
}

bool BufferUse::ReadWriteSet::HasConflicts(const BufferUse& use) const {
  const BufferAllocation::Slice& slice = use.slice();
  return use.access() == MemoryAccess::kWrite
             ? ConflictsWithAny(write_, slice) || ConflictsWithAny(read_, slice)
             : ConflictsWithAny(write_, slice);
}

bool BufferUse::ReadWriteSet::HasConflicts(const ReadWriteSet& other) const {
  return absl::c_any_of(other.read_,
                        [&](const BufferAllocation::Slice& slice) {
                          return ConflictsWithAny(write_, slice);
                        }) ||
         absl::c_any_of(other.write_,
                        [&](const BufferAllocation::Slice& slice) {
                          return ConflictsWithAny(write_, slice) ||
                                 ConflictsWithAny(read_, slice);
                        });
}

}  // namespace xla
