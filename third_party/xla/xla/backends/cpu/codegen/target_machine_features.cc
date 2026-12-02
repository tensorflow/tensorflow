/* Copyright 2018 The OpenXLA Authors.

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

#include "xla/backends/cpu/codegen/target_machine_features.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <string>

#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/SubtargetFeature.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/backends/cpu/alignment.h"
#include "xla/codegen/device_spec.h"
#include "xla/service/llvm_ir/llvm_type_conversion_util.h"

namespace xla::cpu {

std::string GetEnabledTargetFeatures(
    const llvm::TargetMachine& target_machine) {
  return absl::StrJoin(
      target_machine.getMCSubtargetInfo().getEnabledProcessorFeatures(), ",",
      [](std::string* out, const llvm::SubtargetFeatureKV* feature) {
        absl::StrAppend(out, "+", llvm_ir::AsStringView(feature->key()));
      });
}

CpuDeviceSpec CpuDeviceSpecFromTargetMachine(
    const llvm::TargetMachine& target_machine) {
  const llvm::Triple& triple = target_machine.getTargetTriple();
  const llvm::MCSubtargetInfo& subtarget = target_machine.getMCSubtargetInfo();

  if (triple.isX86_64()) {
    // 128 bit atomics require +cx16 (otherwise LLVM emits __atomic_*_16
    // libcalls not provided by the JIT), plus +avx without soft float for
    // single instruction vmovdqa stores.
    const bool has_cx16 = subtarget.checkFeatures("+cx16");
    const bool has_direct_128 =
        has_cx16 && subtarget.checkFeatures("+avx,-soft-float");
    return CpuDeviceSpec{
        /*max_atomic_store_bit_width=*/has_direct_128 ? 128 : 64,
        /*max_atomic_rmw_bit_width=*/has_cx16 ? 128 : 64,
    };
  }

  if (triple.isAArch64()) {
    // +lse2 enables single copy atomic 128 bit stp; +outline-atomics without
    // +lse emits __aarch64_cas*/ld* calls that the JIT does not resolve.
    const bool has_inline_rmw = subtarget.checkFeatures("+lse") ||
                                !subtarget.checkFeatures("+outline-atomics");
    return CpuDeviceSpec{
        /*max_atomic_store_bit_width=*/subtarget.checkFeatures("+lse2") ? 128
                                                                        : 64,
        /*max_atomic_rmw_bit_width=*/has_inline_rmw ? 128 : 0,
    };
  }

  return {};
}

TargetMachineFeatures::TargetMachineFeatures(
    llvm::TargetMachine* target_machine)
    : target_machine_(target_machine) {
  // Calling virtual methods in the constructor is discouraged, so we don't
  // call `get_target_feature_string` here.
  if (target_machine_) {
    const std::string feature_string =
        target_machine_->getTargetFeatureString().str();
    has_avx512bf16_ = absl::StrContains(feature_string, "+avx512bf16");
    has_avx512fp16_ = absl::StrContains(feature_string, "+avx512fp16");
    has_amx_fp16_ = absl::StrContains(feature_string, "+amx-fp16");
    has_amx_fp8_ = absl::StrContains(feature_string, "+amx-fp8");
    cpu_device_spec_ = CpuDeviceSpecFromTargetMachine(*target_machine_);
  }
}

const llvm::TargetMachine* TargetMachineFeatures::target_machine() const {
  return target_machine_;
}

int32_t TargetMachineFeatures::effective_vector_register_byte_size(
    int32_t prefer_vector_width_bits) const {
  if (target_machine_ == nullptr) {
    return 0;
  }
  const llvm::Triple& triple = target_machine_->getTargetTriple();
  const llvm::MCSubtargetInfo& sti = target_machine_->getMCSubtargetInfo();
  if (triple.isX86()) {
    int32_t prefer_bits = prefer_vector_width_bits;
    if (prefer_bits <= 0) {
      if (sti.checkFeatures("+prefer-128-bit")) {
        prefer_bits = 128;
      } else if (sti.checkFeatures("+prefer-256-bit")) {
        prefer_bits = 256;
      } else {
        prefer_bits = 512;
      }
    }
    if (sti.checkFeatures("+avx512f") && prefer_bits >= 512) {
      return 64;
    }
    if (sti.checkFeatures("+avx") && prefer_bits >= 256) {
      return 32;
    }
    if (sti.checkFeatures("+sse") && prefer_bits >= 128) {
      return 16;
    }
    return 0;
  }

  int32_t reg_bits = 0;
  if (triple.isAArch64()) {
    reg_bits = sti.checkFeatures("+neon") ? 128 : 0;
  } else if (triple.isARM()) {
    reg_bits =
        (sti.checkFeatures("+neon") || sti.checkFeatures("+mve")) ? 128 : 0;
  } else if (triple.isPPC()) {
    reg_bits = sti.checkFeatures("+altivec") ? 128 : 0;
  } else if (triple.isSystemZ()) {
    reg_bits = sti.checkFeatures("+vector") ? 128 : 0;
  }
  if (prefer_vector_width_bits > 0) {
    reg_bits = std::min(reg_bits, prefer_vector_width_bits);
  }
  return reg_bits / CHAR_BIT;
}

int64_t TargetMachineFeatures::minimum_alignment_for_allocation(
    int64_t size_bytes) const {
  // Assume that all pointers are aligned to at least
  // xla::cpu_function_runtime::kMinAlign.
  if (size_bytes == 0) {
    // No need to align empty buffers.
    return 1;
  }

  // Allow small buffers to be underaligned, there is no vectorization benefit
  // anyways.
  return std::min<int64_t>(llvm::PowerOf2Ceil(size_bytes), MinAlign());
}

std::string TargetMachineFeatures::get_target_feature_string() const {
  return target_machine_ == nullptr
             ? ""
             : target_machine_->getTargetFeatureString().str();
}

std::string TargetMachineFeatures::get_enabled_target_features() const {
  return target_machine_ == nullptr
             ? ""
             : GetEnabledTargetFeatures(*target_machine_);
}

}  // namespace xla::cpu
