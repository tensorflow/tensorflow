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

#ifndef XLA_BACKENDS_CPU_CODEGEN_TARGET_MACHINE_FEATURES_H_
#define XLA_BACKENDS_CPU_CODEGEN_TARGET_MACHINE_FEATURES_H_

#include <cstdint>
#include <string>

#include "llvm/Target/TargetMachine.h"
#include "xla/codegen/device_spec.h"

namespace xla::cpu {

// Derives inline CPU atomic bit widths from `target_machine`'s triple and
// subtarget info (including features implied by the target CPU model).
CpuDeviceSpec CpuDeviceSpecFromTargetMachine(
    const llvm::TargetMachine& target_machine);

// Resolves target and alignment properties from the LLVM TargetMachine.
class TargetMachineFeatures {
 public:
  // Input and output tensor buffers must be aligned to this many bytes if we
  // want to call an Eigen backed GEMM or Convolution.
  static constexpr int32_t kEigenExpectedTensorAlignment = 16;

  explicit TargetMachineFeatures(llvm::TargetMachine* target_machine);
  virtual ~TargetMachineFeatures() = default;

  TargetMachineFeatures(TargetMachineFeatures&&) = delete;
  TargetMachineFeatures& operator=(TargetMachineFeatures&&) = delete;

  virtual const llvm::TargetMachine* target_machine() const;

  // Returns the minimum alignment for a buffer of size size_bytes.
  virtual int64_t minimum_alignment_for_allocation(int64_t size_bytes) const;

  virtual std::string get_target_feature_string() const;

  virtual CpuDeviceSpec cpu_device_spec() const { return cpu_device_spec_; }

  virtual bool has_avx512bf16() const { return has_avx512bf16_; }
  virtual bool has_avx512fp16() const { return has_avx512fp16_; }
  virtual bool has_amx_fp16() const { return has_amx_fp16_; }
  virtual bool has_amx_fp8() const { return has_amx_fp8_; }

 private:
  llvm::TargetMachine* target_machine_;

  CpuDeviceSpec cpu_device_spec_;

  // Store availability of popular features here for efficient checks.
  bool has_avx512bf16_ = false;
  bool has_avx512fp16_ = false;
  bool has_amx_fp16_ = false;
  bool has_amx_fp8_ = false;
};

}  // namespace xla::cpu

#endif  // XLA_BACKENDS_CPU_CODEGEN_TARGET_MACHINE_FEATURES_H_
