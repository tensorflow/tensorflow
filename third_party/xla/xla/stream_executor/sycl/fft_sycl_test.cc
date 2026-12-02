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

#include <gtest/gtest.h>
#include "xla/error_spec.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/tests/hlo_test_base.h"

namespace xla::gpu {
namespace {

using FftSyclTest = HloInterpreterReferenceMixin<HloTestBase>;

// XLA ignores the imaginary parts of the DC (index 0) and Nyquist (index N/2)
// elements. oneMKL does not, so this fails without the preprocessing.
TEST_F(FftSyclTest, IrfftEvenLength) {
  const char* hlo = R"hlo(
  HloModule irfft

  ENTRY main {
    input = c64[11]{0} parameter(0)
    ROOT fft = f32[20]{0} fft(input), fft_type=IRFFT, fft_length={20}
  })hlo";
  EXPECT_TRUE(RunAndCompare(hlo, ErrorSpec{1e-4, 1e-4}));
}

// An odd length has no Nyquist element, so only index 0 is preprocessed.
TEST_F(FftSyclTest, IrfftOddLength) {
  const char* hlo = R"hlo(
  HloModule irfft_odd

  ENTRY main {
    input = c64[6]{0} parameter(0)
    ROOT fft = f32[11]{0} fft(input), fft_type=IRFFT, fft_length={11}
  })hlo";
  EXPECT_TRUE(RunAndCompare(hlo, ErrorSpec{1e-4, 1e-4}));
}

TEST_F(FftSyclTest, IrfftBatched) {
  const char* hlo = R"hlo(
  HloModule irfft_batched

  ENTRY main {
    input = c64[3,11]{1,0} parameter(0)
    ROOT fft = f32[3,20]{1,0} fft(input), fft_type=IRFFT, fft_length={20}
  })hlo";
  EXPECT_TRUE(RunAndCompare(hlo, ErrorSpec{1e-4, 1e-4}));
}

// For rank > 1, the preprocessing covers the whole DC and Nyquist slice of the
// last axis.
TEST_F(FftSyclTest, Irfft2DEvenLastLength) {
  const char* hlo = R"hlo(
  HloModule irfft2d

  ENTRY main {
    input = c64[4,5]{1,0} parameter(0)
    ROOT fft = f32[4,8]{1,0} fft(input), fft_type=IRFFT, fft_length={4,8}
  })hlo";
  EXPECT_TRUE(RunAndCompare(hlo, ErrorSpec{1e-4, 1e-4}));
}

TEST_F(FftSyclTest, Irfft2DOddLastLength) {
  const char* hlo = R"hlo(
  HloModule irfft2d_odd

  ENTRY main {
    input = c64[4,4]{1,0} parameter(0)
    ROOT fft = f32[4,7]{1,0} fft(input), fft_type=IRFFT, fft_length={4,7}
  })hlo";
  EXPECT_TRUE(RunAndCompare(hlo, ErrorSpec{1e-4, 1e-4}));
}

TEST_F(FftSyclTest, Irfft3DBatched) {
  const char* hlo = R"hlo(
  HloModule irfft3d

  ENTRY main {
    input = c64[2,3,4,5]{3,2,1,0} parameter(0)
    ROOT fft = f32[2,3,4,8]{3,2,1,0} fft(input), fft_type=IRFFT, fft_length={3,4,8}
  })hlo";
  EXPECT_TRUE(RunAndCompare(hlo, ErrorSpec{1e-4, 1e-4}));
}

// No double precision tests: the HLO evaluator only supports c64 and f32.

}  // namespace
}  // namespace xla::gpu
