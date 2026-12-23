// Copyright 2026 The OpenXLA Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================
// RUN: emitters_opt %s -split-input-file -xla-lower-xla-intrinsic-lib | FileCheck %s
// RUN: emitters_opt %s -split-input-file \
// RUN:   -xla-lower-xla-intrinsic-lib="cpu_features=+avx,+avx2,+avx512f" \
// RUN:   | FileCheck %s --check-prefix=AVX512

module {
  func.func @exp_f64(%arg0: f64) -> f64 {
    %ret = math.exp %arg0 : f64
    return %ret : f64
  }
}

// CHECK: func @exp_f64
// CHECK: %[[RESULT:.*]] = call @xla.exp.f64(%arg0) : (f64) -> f64
// CHECK: return %[[RESULT]] : f64

// -----

module {
  func.func @exp_f32(%arg0: f32) -> f32 {
    %ret = math.exp %arg0 : f32
    return %ret : f32
  }
}

// CHECK: func @exp_f32
// CHECK-NOT: math.exp
// CHECK: %[[RESULT:.*]] = call @xla.exp.f32(%arg0) : (f32) -> f32
// CHECK: return %[[RESULT]] : f32

// -----

module {
  func.func @exp_f64_vector(%arg0: vector<4xf64>) -> vector<4xf64> {
    %ret = math.exp %arg0 : vector<4xf64>
    return %ret : vector<4xf64>
  }
}

// CHECK: func @exp_f64_vector
// CHECK-NOT: math.exp %arg0 : vector<4xf64>
// CHECK: @xla.exp.v4f64

// -----

module {
  func.func @trunc(%input: f32) -> bf16 {
    %truncated = arith.truncf %input : f32 to bf16
    func.return %truncated : bf16
  }
}
// CHECK-LABEL: @trunc
// CHECK-SAME: (%[[ARG:.*]]: f32) -> bf16
// CHECK: %[[TRUNC_CALL:.*]] = call @xla.fptrunc.f32.to.bf16(%[[ARG]])
// CHECK: return %[[TRUNC_CALL]]

// -----

module {
  // CHECK-LABEL: @trunc
  func.func @trunc_vector(%input: vector<8xf32>) -> vector<8xbf16> {
    // CHECK-SAME: (%[[ARG:.*]]: vector<8xf32>) -> vector<8xbf16>
    // CHECK: %[[TRUNC_CALL:.*]] = call @xla.fptrunc.v8f32.to.v8bf16(%[[ARG]])
    %truncated = arith.truncf %input : vector<8xf32> to vector<8xbf16>
    // CHECK: return %[[TRUNC_CALL]]
    func.return %truncated : vector<8xbf16>
  }
}

// -----

module {
  func.func @erf32(%arg0: f32) -> f32 {
    %ret = math.erf %arg0 : f32
    return %ret : f32
  }
}

// CHECK-LABEL: @erf32
// CHECK-NOT: math.erf
// CHECK: %[[ERF_CALL:.*]] = call @xla.erf.f32
// CHECK: return %[[ERF_CALL]]

// -----

module {
  func.func @erf32_vector(%arg0: vector<4xf32>) -> vector<4xf32> {
    %ret = math.erf %arg0 : vector<4xf32>
    return %ret : vector<4xf32>
  }
}

// CHECK-LABEL: @erf32_vector
// CHECK-NOT: math.erf
// CHECK: %[[ERF_CALL:.*]] = call @xla.erf.v4f32
// CHECK: return %[[ERF_CALL]]

// -----

module {
  func.func @erf64(%arg0: f64) -> f64 {
    %ret = math.erf %arg0 : f64
    return %ret : f64
  }
}

// CHECK-LABEL: @erf64
// CHECK-NOT: math.erf
// CHECK: %[[ERF_CALL:.*]] = call @xla.erf.f64
// CHECK: return %[[ERF_CALL]]


// -----

module {
  func.func @erf64_vector(%arg0: vector<4xf64>) -> vector<4xf64> {
    %ret = math.erf %arg0 : vector<4xf64>
    return %ret : vector<4xf64>
  }
}

// CHECK-LABEL: @erf64_vector
// CHECK-NOT: math.erf
// CHECK-COUNT-4: call @xla.erf.f64

// -----

module {
  func.func @rsqrt(%arg0: f32) -> f32 {
    %ret = math.rsqrt %arg0 : f32
    return %ret : f32
  }
}

// CHECK-LABEL: @xla.rsqrt.f32
// CHECK-NOT: math.rsqrt
// CHECK: %[[RSQRT_CALL:.*]] = call @xla.rsqrt.f32
// CHECK: return %[[RSQRT_CALL]]

// -----

module {
  func.func @rsqrt(%arg0: f64) -> f64 {
    %ret = math.rsqrt %arg0 : f64
    return %ret : f64
  }
}

// CHECK-LABEL: @xla.rsqrt.f64
// CHECK-NOT: math.rsqrt
// CHECK: %[[RSQRT_CALL:.*]] = call @xla.rsqrt.f64
// CHECK: return %[[RSQRT_CALL]]

// -----

// Use a vector length of 3 as we know that will never be supported.
func.func @rsqrt_unsupported_vector_size(%arg0: vector<3xf32>) -> vector<3xf32> {
  // CHECK: %[[IN0:.*]] = vector.extract %arg0[0]
  // CHECK: %[[RSQRT0:.*]] = call @xla.rsqrt.f32(%[[IN0]])
  // CHECK: %[[IN1:.*]] = vector.extract %arg0[1]
  // CHECK: %[[RSQRT1:.*]] = call @xla.rsqrt.f32(%[[IN1]])
  // CHECK: %[[IN2:.*]] = vector.extract %arg0[2]
  // CHECK: %[[RSQRT2:.*]] = call @xla.rsqrt.f32(%[[IN2]])
  // CHECK: %[[RESULT:.*]] = vector.from_elements %[[RSQRT0]], %[[RSQRT1]], %[[RSQRT2]]
  %ret = math.rsqrt %arg0 : vector<3xf32>
  // CHECK: return %[[RESULT]]
  return %ret : vector<3xf32>
}
// -----

func.func @exp_f16(%arg0: f16) -> f16 {
  %ret = math.exp %arg0 : f16
  return %ret : f16
}
// CHECK-LABEL: @exp_f16
// CHECK-NOT: math.exp
// CHECK: %[[EXT:.*]] = arith.extf %arg0 : f16 to f32
// CHECK: %[[CALL:.*]] = call @xla.exp.f32(%[[EXT]])
// CHECK: %[[TRUNC:.*]] = arith.truncf %[[CALL]] : f32 to f16
// CHECK: return %[[TRUNC]]


// -----

func.func @tanh_bf16_vector(%arg0: vector<4xbf16>) -> vector<4xbf16> {
  %ret = math.tanh %arg0 : vector<4xbf16>
  return %ret : vector<4xbf16>
}
// CHECK-LABEL: @tanh_bf16_vector
// CHECK: %[[EXT:.*]] = arith.extf %arg0 : vector<4xbf16> to vector<4xf32>
// CHECK: %[[CALL:.*]] = call @xla.tanh.v4f32(%[[EXT]])
// CHECK: %[[TRUNC:.*]] = call @xla.fptrunc.v4f32.to.v4bf16(%[[CALL]])
// CHECK: return %[[TRUNC]]

// -----

func.func @rsqrt_unsupported_f16_vector(%arg0: vector<3xf16>) -> vector<3xf16> {
  %ret = math.rsqrt %arg0 : vector<3xf16>
  return %ret : vector<3xf16>
}
// CHECK-LABEL: @rsqrt_unsupported_f16_vector
// CHECK: %[[EXT:.*]] = arith.extf %arg0 : vector<3xf16> to vector<3xf32>
// CHECK: %[[EX0:.*]] = vector.extract %[[EXT]][0]
// CHECK: %[[C0:.*]] = call @xla.rsqrt.f32(%[[EX0]])
// CHECK: %[[EX1:.*]] = vector.extract %[[EXT]][1]
// CHECK: %[[C1:.*]] = call @xla.rsqrt.f32(%[[EX1]])
// CHECK: %[[EX2:.*]] = vector.extract %[[EXT]][2]
// CHECK: %[[C2:.*]] = call @xla.rsqrt.f32(%[[EX2]])
// CHECK: %[[FROM:.*]] = vector.from_elements %[[C0]], %[[C1]], %[[C2]] : vector<3xf32>
// CHECK: %[[TRUNC:.*]] = arith.truncf %[[FROM]] : vector<3xf32> to vector<3xf16>
// CHECK: return %[[TRUNC]]



// -----

module {
  func.func @atan_vector(%arg0: vector<4xf32>) -> vector<4xf32> {
    %ret = math.atan %arg0 : vector<4xf32>
    return %ret : vector<4xf32>
  }
}

// CHECK-LABEL: @atan_vector
// CHECK-NOT: math.atan
// CHECK: %[[ATAN_CALL:.*]] = call @xla.atan.v4f32(%arg0) : (vector<4xf32>) -> vector<4xf32>
// CHECK: return %[[ATAN_CALL]]

// -----

module {
  func.func @atan_vector_unsupported(%arg0: vector<3xf32>) -> vector<3xf32> {
    %ret = math.atan %arg0 : vector<3xf32>
    return %ret : vector<3xf32>
  }
}

// CHECK-LABEL: @atan_vector_unsupported
// CHECK: %[[IN0:.*]] = vector.extract %arg0[0]
// CHECK: %[[ATAN0:.*]] = call @xla.atan.f32(%[[IN0]])
// CHECK: %[[IN1:.*]] = vector.extract %arg0[1]
// CHECK: %[[ATAN1:.*]] = call @xla.atan.f32(%[[IN1]])
// CHECK: %[[IN2:.*]] = vector.extract %arg0[2]
// CHECK: %[[ATAN2:.*]] = call @xla.atan.f32(%[[IN2]])
// CHECK: %[[RESULT:.*]] = vector.from_elements %[[ATAN0]], %[[ATAN1]], %[[ATAN2]]
// CHECK: return %[[RESULT]]

// -----

module {
  func.func @atan_f32(%arg0: f32) -> f32 {
    %ret = math.atan %arg0 : f32
    return %ret : f32
  }
}

// CHECK-LABEL: @atan_f32
// CHECK-NOT: math.atan
// CHECK: %[[RESULT:.*]] = call @xla.atan.f32(%arg0) : (f32) -> f32
// CHECK: return %[[RESULT]] : f32

// -----

module {
  func.func @tanh_f32_vector_64(%arg0: vector<64xf32>) -> vector<64xf32> {
    %ret = math.tanh %arg0 : vector<64xf32>
    return %ret : vector<64xf32>
  }
}

// CHECK-LABEL: @tanh_f32_vector_64
// CHECK-NOT: math.tanh
// CHECK: %[[INIT:.*]] = arith.constant dense<0.000000e+00> : vector<64xf32>
// CHECK: %[[S0:.*]] = vector.extract_strided_slice %arg0 offsets = [0], sizes = [16], strides = [1] : vector<64xf32> to vector<16xf32>
// CHECK: %[[C0:.*]] = call @xla.tanh.v16f32(%[[S0]])
// CHECK: %[[I0:.*]] = vector.insert_strided_slice %[[C0]], %[[INIT]] offsets = [0], strides = [1] : vector<16xf32> into vector<64xf32>
// CHECK: %[[S1:.*]] = vector.extract_strided_slice %arg0 offsets = [16], sizes = [16], strides = [1] : vector<64xf32> to vector<16xf32>
// CHECK: %[[C1:.*]] = call @xla.tanh.v16f32(%[[S1]])
// CHECK: %[[I1:.*]] = vector.insert_strided_slice %[[C1]], %[[I0]] offsets = [16], strides = [1] : vector<16xf32> into vector<64xf32>
// CHECK: %[[S2:.*]] = vector.extract_strided_slice %arg0 offsets = [32], sizes = [16], strides = [1] : vector<64xf32> to vector<16xf32>
// CHECK: %[[C2:.*]] = call @xla.tanh.v16f32(%[[S2]])
// CHECK: %[[I2:.*]] = vector.insert_strided_slice %[[C2]], %[[I1]] offsets = [32], strides = [1] : vector<16xf32> into vector<64xf32>
// CHECK: %[[S3:.*]] = vector.extract_strided_slice %arg0 offsets = [48], sizes = [16], strides = [1] : vector<64xf32> to vector<16xf32>
// CHECK: %[[C3:.*]] = call @xla.tanh.v16f32(%[[S3]])
// CHECK: %[[I3:.*]] = vector.insert_strided_slice %[[C3]], %[[I2]] offsets = [48], strides = [1] : vector<16xf32> into vector<64xf32>
// CHECK: return %[[I3]] : vector<64xf32>

// -----

module {
  func.func @tanh_bf16_vector_32(%arg0: vector<32xbf16>) -> vector<32xbf16> {
    %ret = math.tanh %arg0 : vector<32xbf16>
    return %ret : vector<32xbf16>
  }
}

// CHECK-LABEL: @tanh_bf16_vector_32
// CHECK-NOT: math.tanh
// CHECK: %[[S0:.*]] = vector.extract_strided_slice %arg0 offsets = [0], sizes = [16], strides = [1] : vector<32xbf16> to vector<16xbf16>
// CHECK: %[[EXT0:.*]] = arith.extf %[[S0]] : vector<16xbf16> to vector<16xf32>
// CHECK: %[[C0:.*]] = call @xla.tanh.v16f32(%[[EXT0]])
// CHECK: %[[TR0:.*]] = call @xla.fptrunc.v16f32.to.v16bf16(%[[C0]])
// CHECK: %[[S1:.*]] = vector.extract_strided_slice %arg0 offsets = [16], sizes = [16], strides = [1] : vector<32xbf16> to vector<16xbf16>
// CHECK: %[[EXT1:.*]] = arith.extf %[[S1]] : vector<16xbf16> to vector<16xf32>
// CHECK: %[[C1:.*]] = call @xla.tanh.v16f32(%[[EXT1]])
// CHECK: %[[TR1:.*]] = call @xla.fptrunc.v16f32.to.v16bf16(%[[C1]])
// CHECK: return

// -----

// log1p vector_16 variant is gated on CPU features (AVX512).
func.func @log1p_f32_vector_16(%arg0: vector<16xf32>) -> vector<16xf32> {
  %ret = math.log1p %arg0 : vector<16xf32>
  return %ret : vector<16xf32>
}
// CHECK-LABEL: @log1p_f32_vector_16
// CHECK-NOT: @xla.log1p.v16f32
// CHECK: %[[S0:.*]] = vector.extract_strided_slice %arg0 offsets = [0], sizes = [8], strides = [1] : vector<16xf32> to vector<8xf32>
// CHECK: %[[C0:.*]] = call @xla.log1p.v8f32(%[[S0]])
// CHECK: %[[S1:.*]] = vector.extract_strided_slice %arg0 offsets = [8], sizes = [8], strides = [1] : vector<16xf32> to vector<8xf32>
// CHECK: %[[C1:.*]] = call @xla.log1p.v8f32(%[[S1]])
// CHECK: return

// AVX512-LABEL: @log1p_f32_vector_16
// AVX512-NOT: vector.extract_strided_slice
// AVX512: %[[CALL:.*]] = call @xla.log1p.v16f32(%arg0) : (vector<16xf32>) -> vector<16xf32>
// AVX512: return %[[CALL]]

// -----

func.func @exp_f32_vector_16(%arg0: vector<16xf32>) -> vector<16xf32> {
  %ret = math.exp %arg0 : vector<16xf32>
  return %ret : vector<16xf32>
}
// CHECK-LABEL: @exp_f32_vector_16
// CHECK-NOT: vector.extract_strided_slice
// CHECK: %[[CALL:.*]] = call @xla.exp.v16f32(%arg0) : (vector<16xf32>) -> vector<16xf32>
// CHECK: return %[[CALL]]

// -----

// log vector_16 variant is gated on CPU features (AVX512).
func.func @log_f32_vector_16(%arg0: vector<16xf32>) -> vector<16xf32> {
  %ret = math.log %arg0 : vector<16xf32>
  return %ret : vector<16xf32>
}
// CHECK-LABEL: @log_f32_vector_16
// CHECK-NOT: @xla.log.v16f32
// CHECK: %[[S0:.*]] = vector.extract_strided_slice %arg0 offsets = [0], sizes = [8], strides = [1] : vector<16xf32> to vector<8xf32>
// CHECK: %[[C0:.*]] = call @xla.log.v8f32(%[[S0]])
// CHECK: %[[S1:.*]] = vector.extract_strided_slice %arg0 offsets = [8], sizes = [8], strides = [1] : vector<16xf32> to vector<8xf32>
// CHECK: %[[C1:.*]] = call @xla.log.v8f32(%[[S1]])
// CHECK: return

// AVX512-LABEL: @log_f32_vector_16
// AVX512-NOT: vector.extract_strided_slice
// AVX512: %[[CALL:.*]] = call @xla.log.v16f32(%arg0) : (vector<16xf32>) -> vector<16xf32>
// AVX512: return %[[CALL]]

// -----

func.func @erf_f32_vector_16(%arg0: vector<16xf32>) -> vector<16xf32> {
  %ret = math.erf %arg0 : vector<16xf32>
  return %ret : vector<16xf32>
}
// CHECK-LABEL: @erf_f32_vector_16
// CHECK-NOT: vector.extract_strided_slice
// CHECK: %[[CALL:.*]] = call @xla.erf.v16f32(%arg0) : (vector<16xf32>) -> vector<16xf32>
// CHECK: return %[[CALL]]

// -----

func.func @trunc_vector_16(%arg0: vector<16xf32>) -> vector<16xbf16> {
  %ret = arith.truncf %arg0 : vector<16xf32> to vector<16xbf16>
  return %ret : vector<16xbf16>
}
// CHECK-LABEL: @trunc_vector_16
// CHECK-NOT: vector.extract_strided_slice
// CHECK: %[[CALL:.*]] = call @xla.fptrunc.v16f32.to.v16bf16(%arg0) : (vector<16xf32>) -> vector<16xbf16>
// CHECK: return %[[CALL]]

// -----

// rsqrt vector variants are gated on CPU features.
func.func @rsqrt_f32_vector_16(%arg0: vector<16xf32>) -> vector<16xf32> {
  %ret = math.rsqrt %arg0 : vector<16xf32>
  return %ret : vector<16xf32>
}
// CHECK-LABEL: @rsqrt_f32_vector_16
// CHECK-NOT: @xla.rsqrt.v
// CHECK-COUNT-16: call @xla.rsqrt.f32

// AVX512-LABEL: @rsqrt_f32_vector_16
// AVX512: %[[CALL:.*]] = call @xla.rsqrt.v16f32(%arg0) : (vector<16xf32>) -> vector<16xf32>
// AVX512: return %[[CALL]]

// -----

module {
  func.func @expm1_f32(%arg0: f32) -> f32 {
    %ret = math.expm1 %arg0 : f32
    return %ret : f32
  }
}

// CHECK-LABEL: @expm1_f32
// CHECK-NOT: math.expm1
// CHECK: %[[RESULT:.*]] = call @xla.expm1.f32(%arg0) : (f32) -> f32
// CHECK: return %[[RESULT]] : f32

// -----

module {
  func.func @expm1_f32_vector(%arg0: vector<4xf32>) -> vector<4xf32> {
    %ret = math.expm1 %arg0 : vector<4xf32>
    return %ret : vector<4xf32>
  }
}

// CHECK-LABEL: @expm1_f32_vector
// CHECK-NOT: math.expm1
// CHECK: %[[RESULT:.*]] = call @xla.expm1.v4f32(%arg0) : (vector<4xf32>) -> vector<4xf32>
// CHECK: return %[[RESULT]] : vector<4xf32>

// -----

module {
  func.func @expm1_f64(%arg0: f64) -> f64 {
    %ret = math.expm1 %arg0 : f64
    return %ret : f64
  }
}

// CHECK-LABEL: @expm1_f64
// CHECK-NOT: math.expm1
// CHECK: %[[RESULT:.*]] = call @xla.expm1.f64(%arg0) : (f64) -> f64
// CHECK: return %[[RESULT]] : f64

// -----

module {
  func.func @expm1_f64_vector(%arg0: vector<4xf64>) -> vector<4xf64> {
    %ret = math.expm1 %arg0 : vector<4xf64>
    return %ret : vector<4xf64>
  }
}

// CHECK-LABEL: @expm1_f64_vector
// CHECK-NOT: math.expm1
// CHECK: %[[RESULT:.*]] = call @xla.expm1.v4f64(%arg0) : (vector<4xf64>) -> vector<4xf64>
// CHECK: return %[[RESULT]] : vector<4xf64>

// -----

func.func @expm1_f32_vector_16(%arg0: vector<16xf32>) -> vector<16xf32> {
  %ret = math.expm1 %arg0 : vector<16xf32>
  return %ret : vector<16xf32>
}
// CHECK-LABEL: @expm1_f32_vector_16
// CHECK-NOT: vector.extract_strided_slice
// CHECK: %[[CALL:.*]] = call @xla.expm1.v16f32(%arg0) : (vector<16xf32>) -> vector<16xf32>
// CHECK: return %[[CALL]]

// -----

func.func @expm1_f32_vector_2(%arg0: vector<2xf32>) -> vector<2xf32> {
  %ret = math.expm1 %arg0 : vector<2xf32>
  return %ret : vector<2xf32>
}
// CHECK-LABEL: @expm1_f32_vector_2
// CHECK-NOT: math.expm1
// CHECK: %[[CALL:.*]] = call @xla.expm1.v2f32(%arg0) : (vector<2xf32>) -> vector<2xf32>
// CHECK: return %[[CALL]]

// -----

func.func @expm1_f64_vector_2(%arg0: vector<2xf64>) -> vector<2xf64> {
  %ret = math.expm1 %arg0 : vector<2xf64>
  return %ret : vector<2xf64>
}
// CHECK-LABEL: @expm1_f64_vector_2
// CHECK-NOT: math.expm1
// CHECK: %[[CALL:.*]] = call @xla.expm1.v2f64(%arg0) : (vector<2xf64>) -> vector<2xf64>
// CHECK: return %[[CALL]]

// -----

func.func @expm1_f64_vector_8(%arg0: vector<8xf64>) -> vector<8xf64> {
  %ret = math.expm1 %arg0 : vector<8xf64>
  return %ret : vector<8xf64>
}
// CHECK-LABEL: @expm1_f64_vector_8
// CHECK-NOT: vector.extract_strided_slice
// CHECK: %[[CALL:.*]] = call @xla.expm1.v8f64(%arg0) : (vector<8xf64>) -> vector<8xf64>
// CHECK: return %[[CALL]]

// -----

func.func @sin_cos_vector(%arg0: vector<8xf32>, %arg1: vector<4xf64>) -> (vector<8xf32>, vector<4xf64>) {
  %s = math.sin %arg0 : vector<8xf32>
  %c = math.cos %arg1 : vector<4xf64>
  return %s, %c : vector<8xf32>, vector<4xf64>
}
// CHECK-LABEL: @sin_cos_vector
// CHECK-NOT: math.sin
// CHECK-NOT: math.cos
// CHECK: %[[SIN:.*]] = call @xla.sin.v8f32(%arg0) : (vector<8xf32>) -> vector<8xf32>
// CHECK: %[[COS:.*]] = call @xla.cos.v4f64(%arg1) : (vector<4xf64>) -> vector<4xf64>
// CHECK: return %[[SIN]], %[[COS]]

// -----

module {
  func.func @sinh_f32(%arg0: f32) -> f32 {
    %ret = math.sinh %arg0 : f32
    return %ret : f32
  }
}

// CHECK-LABEL: @sinh_f32
// CHECK-NOT: math.sinh
// CHECK: %[[RESULT:.*]] = call @xla.sinh.f32(%arg0) : (f32) -> f32
// CHECK: return %[[RESULT]] : f32

// -----

module {
  func.func @sinh_vector(%arg0: vector<8xf32>) -> vector<8xf32> {
    %ret = math.sinh %arg0 : vector<8xf32>
    return %ret : vector<8xf32>
  }
}

// CHECK-LABEL: @sinh_vector
// CHECK-NOT: math.sinh
// CHECK: %[[SINH_CALL:.*]] = call @xla.sinh.v8f32(%arg0) : (vector<8xf32>) -> vector<8xf32>
// CHECK: return %[[SINH_CALL]]
// -----

func.func @sin_cos_of_neg(%arg0: f32) -> (f32, f32) {
  %n = arith.negf %arg0 : f32
  %s = math.sin %n : f32
  %c = math.cos %n : f32
  return %s, %c : f32, f32
}
// CHECK-LABEL: @sin_cos_of_neg
// CHECK-DAG: %[[SIN:.*]] = call @xla.sin.f32(%arg0) : (f32) -> f32
// CHECK-DAG: %[[NEG_SIN:.*]] = arith.negf %[[SIN]] : f32
// CHECK-DAG: %[[COS:.*]] = call @xla.cos.f32(%arg0) : (f32) -> f32
// CHECK: return %[[NEG_SIN]], %[[COS]]

// -----

module {
  func.func @cosh_f32(%arg0: f32) -> f32 {
    %ret = math.cosh %arg0 : f32
    return %ret : f32
  }
}

// CHECK-LABEL: @cosh_f32
// CHECK-NOT: math.cosh
// CHECK: %[[RESULT:.*]] = call @xla.cosh.f32(%arg0) : (f32) -> f32
// CHECK: return %[[RESULT]] : f32

// -----

module {
  func.func @cosh_vector(%arg0: vector<8xf32>) -> vector<8xf32> {
    %ret = math.cosh %arg0 : vector<8xf32>
    return %ret : vector<8xf32>
  }
}

// CHECK-LABEL: @cosh_vector
// CHECK-NOT: math.cosh
// CHECK: %[[COSH_CALL:.*]] = call @xla.cosh.v8f32(%arg0) : (vector<8xf32>) -> vector<8xf32>
// CHECK: return %[[COSH_CALL]]

// -----

module {
  func.func @asin_f32(%arg0: f32) -> f32 {
    %ret = math.asin %arg0 : f32
    return %ret : f32
  }
}

// CHECK-LABEL: @asin_f32
// CHECK-NOT: math.asin
// CHECK: %[[RESULT:.*]] = call @xla.asin.f32(%arg0) : (f32) -> f32
// CHECK: return %[[RESULT]] : f32

// -----

module {
  func.func @asin_vector(%arg0: vector<8xf32>) -> vector<8xf32> {
    %ret = math.asin %arg0 : vector<8xf32>
    return %ret : vector<8xf32>
  }
}

// CHECK-LABEL: @asin_vector
// CHECK-NOT: math.asin
// CHECK: %[[ASIN_CALL:.*]] = call @xla.asin.v8f32(%arg0) : (vector<8xf32>) -> vector<8xf32>
// CHECK: return %[[ASIN_CALL]]

// -----

module {
  func.func @acos_f32(%arg0: f32) -> f32 {
    %ret = math.acos %arg0 : f32
    return %ret : f32
  }
}

// CHECK-LABEL: @acos_f32
// CHECK-NOT: math.acos
// CHECK: %[[RESULT:.*]] = call @xla.acos.f32(%arg0) : (f32) -> f32
// CHECK: return %[[RESULT]] : f32

// -----

module {
  func.func @acos_vector(%arg0: vector<8xf32>) -> vector<8xf32> {
    %ret = math.acos %arg0 : vector<8xf32>
    return %ret : vector<8xf32>
  }
}

// CHECK-LABEL: @acos_vector
// CHECK-NOT: math.acos
// CHECK: %[[ACOS_CALL:.*]] = call @xla.acos.v8f32(%arg0) : (vector<8xf32>) -> vector<8xf32>
// CHECK: return %[[ACOS_CALL]]

// -----

module {
  func.func @exp2_bf16_vector(%arg0: vector<8xbf16>) -> vector<8xbf16> {
    %ret = math.exp2 %arg0 : vector<8xbf16>
    return %ret : vector<8xbf16>
  }
}
// CHECK-LABEL: @exp2_bf16_vector
// CHECK-NOT: math.exp2
// CHECK: %[[EXT:.*]] = arith.extf %arg0 : vector<8xbf16> to vector<8xf32>
// CHECK: %[[CALL:.*]] = call @xla.exp2.v8f32(%[[EXT]]) : (vector<8xf32>) -> vector<8xf32>
// CHECK: %[[TRUNC:.*]] = call @xla.fptrunc.v8f32.to.v8bf16(%[[CALL]]) : (vector<8xf32>) -> vector<8xbf16>
// CHECK: return %[[TRUNC]] : vector<8xbf16>

// -----

module {
  func.func @exp2_f32_vector(%arg0: vector<4xf32>) -> vector<4xf32> {
    %ret = math.exp2 %arg0 : vector<4xf32>
    return %ret : vector<4xf32>
  }
}
// CHECK-LABEL: @exp2_f32_vector
// CHECK-NOT: math.exp2
// CHECK: %[[CALL:.*]] = call @xla.exp2.v4f32(%arg0) : (vector<4xf32>) -> vector<4xf32>
// CHECK: return %[[CALL]] : vector<4xf32>

// -----

module {
  func.func @exp2_f64_vector(%arg0: vector<4xf64>) -> vector<4xf64> {
    %ret = math.exp2 %arg0 : vector<4xf64>
    return %ret : vector<4xf64>
  }
}
// CHECK-LABEL: @exp2_f64_vector
// CHECK-NOT: math.exp2
// CHECK: %[[CALL:.*]] = call @xla.exp2.v4f64(%arg0) : (vector<4xf64>) -> vector<4xf64>
// CHECK: return %[[CALL]] : vector<4xf64>

// -----

func.func @fptrunc_f8_scalar(%a: f32, %b: f16, %c: bf16, %d: f64)
    -> (f8E4M3FN, f8E5M2, f8E4M3FN, f8E8M0FNU) {
  %0 = arith.truncf %a : f32 to f8E4M3FN
  %1 = arith.truncf %b : f16 to f8E5M2
  %2 = arith.truncf %c : bf16 to f8E4M3FN
  %3 = arith.truncf %d : f64 to f8E8M0FNU
  return %0, %1, %2, %3 : f8E4M3FN, f8E5M2, f8E4M3FN, f8E8M0FNU
}
// CHECK-LABEL: @fptrunc_f8_scalar
// CHECK-NOT: arith.truncf
// CHECK: call @xla.fptrunc.f32.to.f8e4m3fn(%arg0) : (f32) -> f8E4M3FN
// CHECK: call @xla.fptrunc.f16.to.f8e5m2(%arg1) : (f16) -> f8E5M2
// CHECK: call @xla.fptrunc.bf16.to.f8e4m3fn(%arg2) : (bf16) -> f8E4M3FN
// CHECK: call @xla.fptrunc.f64.to.f8e8m0fnu(%arg3) : (f64) -> f8E8M0FNU

// -----

func.func @fptrunc_f8_vector_16(%arg0: vector<16xf32>) -> vector<16xf8E4M3FN> {
  %ret = arith.truncf %arg0 : vector<16xf32> to vector<16xf8E4M3FN>
  return %ret : vector<16xf8E4M3FN>
}
// CHECK-LABEL: @fptrunc_f8_vector_16
// CHECK-NOT: arith.truncf
// CHECK: %[[CALL:.*]] = call @xla.fptrunc.v16f32.to.v16f8e4m3fn(%arg0) : (vector<16xf32>) -> vector<16xf8E4M3FN>
// CHECK: return %[[CALL]] : vector<16xf8E4M3FN>

// -----

func.func @fpext_f8_scalar(%a: f8E4M3FN, %b: f8E5M2, %c: f8E4M3FN, %d: f8E8M0FNU)
    -> (f32, f16, bf16, f64) {
  %0 = arith.extf %a : f8E4M3FN to f32
  %1 = arith.extf %b : f8E5M2 to f16
  %2 = arith.extf %c : f8E4M3FN to bf16
  %3 = arith.extf %d : f8E8M0FNU to f64
  return %0, %1, %2, %3 : f32, f16, bf16, f64
}
// CHECK-LABEL: @fpext_f8_scalar
// CHECK-NOT: arith.extf
// CHECK: call @xla.fpext.f8e4m3fn.to.f32(%arg0) : (f8E4M3FN) -> f32
// CHECK: call @xla.fpext.f8e5m2.to.f16(%arg1) : (f8E5M2) -> f16
// CHECK: call @xla.fpext.f8e4m3fn.to.bf16(%arg2) : (f8E4M3FN) -> bf16
// CHECK: call @xla.fpext.f8e8m0fnu.to.f64(%arg3) : (f8E8M0FNU) -> f64

// -----

func.func @fpext_f8_vector_16(%arg0: vector<16xf8E4M3FN>) -> vector<16xf32> {
  %ret = arith.extf %arg0 : vector<16xf8E4M3FN> to vector<16xf32>
  return %ret : vector<16xf32>
}
// CHECK-LABEL: @fpext_f8_vector_16
// CHECK-NOT: arith.extf
// CHECK: %[[CALL:.*]] = call @xla.fpext.v16f8e4m3fn.to.v16f32(%arg0) : (vector<16xf8E4M3FN>) -> vector<16xf32>
// CHECK: return %[[CALL]] : vector<16xf32>

// -----

func.func @fpext_f8_vector_32(%arg0: vector<32xf8E4M3FN>) -> vector<32xf32> {
  %ret = arith.extf %arg0 : vector<32xf8E4M3FN> to vector<32xf32>
  return %ret : vector<32xf32>
}
// CHECK-LABEL: @fpext_f8_vector_32
// CHECK-NOT: arith.extf
// CHECK: %[[S0:.*]] = vector.extract_strided_slice %arg0 offsets = [0], sizes = [16], strides = [1] : vector<32xf8E4M3FN> to vector<16xf8E4M3FN>
// CHECK: %[[C0:.*]] = call @xla.fpext.v16f8e4m3fn.to.v16f32(%[[S0]])
// CHECK: %[[S1:.*]] = vector.extract_strided_slice %arg0 offsets = [16], sizes = [16], strides = [1] : vector<32xf8E4M3FN> to vector<16xf8E4M3FN>
// CHECK: %[[C1:.*]] = call @xla.fpext.v16f8e4m3fn.to.v16f32(%[[S1]])
// CHECK: return

// -----

func.func @fpext_f8_vector_3(%arg0: vector<3xf8E4M3FN>) -> vector<3xf32> {
  %ret = arith.extf %arg0 : vector<3xf8E4M3FN> to vector<3xf32>
  return %ret : vector<3xf32>
}
// CHECK-LABEL: @fpext_f8_vector_3
// CHECK-NOT: arith.extf
// CHECK-COUNT-3: call @xla.fpext.f8e4m3fn.to.f32
// CHECK: return

// -----

func.func @non_f8_casts_untouched(%a: bf16, %b: f32) -> (f32, f16) {
  %0 = arith.extf %a : bf16 to f32
  %1 = arith.truncf %b : f32 to f16
  return %0, %1 : f32, f16
}
// CHECK-LABEL: @non_f8_casts_untouched
// CHECK: arith.extf %arg0 : bf16 to f32
// CHECK: arith.truncf %arg1 : f32 to f16

// -----

// Intrinsics nested in control flow must still be lowered when region
// simplification is disabled for this pass.
func.func @exp_in_if(%arg0: f64, %cond: i1) -> f64 {
  %result = scf.if %cond -> (f64) {
    %exp = math.exp %arg0 : f64
    scf.yield %exp : f64
  } else {
    %exp = math.exp %arg0 : f64
    scf.yield %exp : f64
  }
  return %result : f64
}
// CHECK-LABEL: @exp_in_if
// CHECK: scf.if
// CHECK: call @xla.exp.f64
// CHECK: scf.yield
// CHECK: } else {
// CHECK: call @xla.exp.f64
// CHECK: scf.yield

// -----

// Intrinsic lowering must not also simplify nested region block arguments.
// This extra region work is pathological on large fusions with many nested regions.
func.func @preserve_cfg_blocks(%arg0: f64) -> f64 {
  cf.br ^next(%arg0 : f64)
^next(%unused: f64):
  %exp = math.exp %arg0 : f64
  return %exp : f64
}
// CHECK-LABEL: @preserve_cfg_blocks
// CHECK: cf.br ^[[NEXT:.*]](%arg0 : f64)
// CHECK: ^[[NEXT]](%[[UNUSED:.*]]: f64):
// CHECK: call @xla.exp.f64

// -----

module {
  func.func @pow_f32(%lhs: f32, %rhs: f32) -> f32 {
    %ret = math.powf %lhs, %rhs : f32
    return %ret : f32
  }
}

// CHECK-LABEL: @pow_f32
// CHECK-NOT: math.powf
// CHECK: %[[POW_CALL:.*]] = call @xla.pow.f32.f32(%arg0, %arg1) : (f32, f32) -> f32
// CHECK: return %[[POW_CALL]] : f32

// -----

// pow_f64 vector_8 variant is gated on CPU features (AVX512).
module {
  func.func @pow_f64_vector(%lhs: vector<8xf64>, %rhs: vector<8xf64>) -> vector<8xf64> {
    %ret = math.powf %lhs, %rhs : vector<8xf64>
    return %ret : vector<8xf64>
  }
}

// CHECK-LABEL: @pow_f64_vector
// CHECK-NOT: math.powf
// CHECK-NOT: @xla.pow.v8f64.v8f64
// CHECK-COUNT-2: call @xla.pow.v4f64.v4f64

// AVX512-LABEL: @pow_f64_vector
// AVX512-NOT: math.powf
// AVX512-NOT: vector.extract_strided_slice
// AVX512: %[[POW_CALL:.*]] = call @xla.pow.v8f64.v8f64(%arg0, %arg1) : (vector<8xf64>, vector<8xf64>) -> vector<8xf64>
// AVX512: return %[[POW_CALL]] : vector<8xf64>

// -----

module {
  func.func @pow_bf16_vector(%lhs: vector<4xbf16>, %rhs: vector<4xbf16>) -> vector<4xbf16> {
    %ret = math.powf %lhs, %rhs : vector<4xbf16>
    return %ret : vector<4xbf16>
  }
}

// CHECK-LABEL: @pow_bf16_vector
// CHECK-NOT: math.powf
// CHECK: %[[EXT0:.*]] = arith.extf %arg0 : vector<4xbf16> to vector<4xf32>
// CHECK: %[[EXT1:.*]] = arith.extf %arg1 : vector<4xbf16> to vector<4xf32>
// CHECK: %[[POW_CALL:.*]] = call @xla.pow.v4f32.v4f32(%[[EXT0]], %[[EXT1]]) : (vector<4xf32>, vector<4xf32>) -> vector<4xf32>
// CHECK: %[[TRUNC:.*]] = call @xla.fptrunc.v4f32.to.v4bf16(%[[POW_CALL]])
// CHECK: return %[[TRUNC]] : vector<4xbf16>

// -----

// pow vector_16 variant is gated on CPU features (AVX512).
module {
  func.func @pow_f32_vector_16(%lhs: vector<16xf32>, %rhs: vector<16xf32>) -> vector<16xf32> {
    %ret = math.powf %lhs, %rhs : vector<16xf32>
    return %ret : vector<16xf32>
  }
}

// CHECK-LABEL: @pow_f32_vector_16
// CHECK-NOT: math.powf
// CHECK-NOT: @xla.pow.v16f32.v16f32
// CHECK-COUNT-2: call @xla.pow.v8f32.v8f32

// AVX512-LABEL: @pow_f32_vector_16
// AVX512-NOT: math.powf
// AVX512-NOT: vector.extract_strided_slice
// AVX512: %[[POW_CALL:.*]] = call @xla.pow.v16f32.v16f32(%arg0, %arg1) : (vector<16xf32>, vector<16xf32>) -> vector<16xf32>
// AVX512: return %[[POW_CALL]] : vector<16xf32>

// -----

module {
  func.func @pow_f32_vector_32(%lhs: vector<32xf32>, %rhs: vector<32xf32>) -> vector<32xf32> {
    %ret = math.powf %lhs, %rhs : vector<32xf32>
    return %ret : vector<32xf32>
  }
}

// CHECK-LABEL: @pow_f32_vector_32
// CHECK-NOT: math.powf
// CHECK-NOT: @xla.pow.v16f32.v16f32
// CHECK-COUNT-4: call @xla.pow.v8f32.v8f32

// AVX512-LABEL: @pow_f32_vector_32
// AVX512-NOT: math.powf
// AVX512-COUNT-2: call @xla.pow.v16f32.v16f32
