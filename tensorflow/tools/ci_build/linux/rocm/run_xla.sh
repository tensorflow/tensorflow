#!/usr/bin/env bash
# Copyright 2024 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ==============================================================================

set -e
set -x

N_BUILD_JOBS=$(grep -c ^processor /proc/cpuinfo)
# Whether this machine has a ROCm install of its own decides everything below:
# which toolchain Bazel builds against, and where the GPU count and gfx target
# come from. `amd-smi` answers it directly -- it ships with the ROCm userspace
# (replacing the deprecated rocm-smi CLI as of ROCm 7.14), so it runs on a
# developer box with ROCm installed and is absent from the CI container, which
# installs no ROCm at all: there the hermetic toolchain downloads the distro
# under test. Asking the tool beats the old proxy of "is TF_GPU_COUNT set?",
# which said nothing about what is installed and quietly picked the hermetic
# toolchain for any local run that happened to export it.
if amd-smi list >/dev/null 2>&1; then
    echo "amd-smi found: building against the ROCm installed on this machine."

    # Local: the installed ROCm, and no CI-only remote execution.
    ROCM_CONFIG_FLAGS=(--config=rocm_clang_local)
    ROCM_REPO_ENV_FLAGS=(--repo_env=ROCM_PATH="${ROCM_PATH:-/opt/rocm}")

    # The GPUs that are actually here, not the ones the environment claims.
    TF_GPU_COUNT=$(amd-smi list 2>/dev/null | grep -c '^GPU:') || true
    if [[ -z "${TF_GPU_COUNT}" || "${TF_GPU_COUNT}" -eq 0 ]]; then
        TF_GPU_COUNT=1
    fi

    # The gfx target of the first GPU. Leaving this empty is safe: the ROCm
    # Bazel rules then detect the target with rocm_agent_enumerator, whereas a
    # non-gfx value fails the build outright.
    TARGET_ARCHS=$(amd-smi static --gpu 0 2>/dev/null \
        | awk '/TARGET_GRAPHICS_VERSION/ {print $NF}') || true
    if [[ -n "${TARGET_ARCHS}" && "${TARGET_ARCHS}" != gfx* ]]; then
        echo "Ignoring unexpected amd-smi TARGET_GRAPHICS_VERSION" \
             "'${TARGET_ARCHS}'; letting rocm_agent_enumerator detect it."
        TARGET_ARCHS=""
    fi
else
    echo "No amd-smi: building against the hermetic ROCm toolchain."

    # CI: the hermetic ROCm distro, built with remote execution. The tests
    # themselves stay on this runner: they are built for its GPU and are
    # meant to exercise it, not whatever GPU a remote worker has.
    ROCM_CONFIG_FLAGS=(
        --config=rocm_ci_hermetic
        --config=rocm_rbe_internal
        --repo_env=REMOTE_GPU_TESTING=0
    )
    ROCM_REPO_ENV_FLAGS=(
        --repo_env=ROCM_DISTRO_URL="${ROCM_DISTRO_URL}"
        --repo_env=ROCM_DISTRO_HASH="${ROCM_DISTRO_HASH}"
        --repo_env=ROCM_PATH=""
    )

    # TF_GPU_COUNT and TARGET_ARCHS come from the workflow, which reads them
    # off the runner host before this container starts. The default keeps the
    # arithmetic below from dividing by an empty string if neither is set.
    TF_GPU_COUNT="${TF_GPU_COUNT:-1}"
fi
export TF_GPU_COUNT
export TARGET_ARCHS

TF_TESTS_PER_GPU=1
N_TEST_JOBS=$(expr ${TF_GPU_COUNT} \* ${TF_TESTS_PER_GPU})

echo ""
echo "Bazel will use ${N_BUILD_JOBS} concurrent build job(s) and ${N_TEST_JOBS} concurrent test job(s)."
echo ""

export TF_NEED_ROCM=1

if [ ! -d /tf ];then
        # The bazelrc files in /usertools expect /tf to exist
        mkdir /tf
fi

# vvv TODO (rocm) weekly-sync-20260915 excluded tests
EXCLUDED_TESTS=(
    # @xla//xla/backends/gpu/autotuner:fission_backend_test_amdgpu_any
    CublasFissionBackendTest.CublasFallbackForBf16Bf16F32Algorithm

    # @xla//xla/backends/gpu/autotuner:triton_test_amdgpu_any
    TritonBackendTest.CostModelOptions_Combination
    TritonBackendTest.CostModelOptions_Filter
    TritonBackendTest.CostModelOptions_TopFromDefault

    # @xla//xla/backends/gpu/transforms:gemm_rewriter_test_amdgpu_any
    GemmRewriteTest.CheckCustomCallHipblasLtBF16
    ParameterizedGemmRewriteTest.GemmTypeCombinationCheck

    # @xla//xla/service/gpu:dot_algorithm_support_test_amdgpu_any
    F8E5M2Tests/DotAlgorithmSupportTest.AlgorithmIsSupportedFromCudaCapability/dot_any_f8_any_f8_f32_*
    F8E4M3FNTests/DotAlgorithmSupportTest.AlgorithmIsSupportedFromCudaCapability/dot_any_f8_any_f8_f32_*

    # @xla//xla/backends/gpu/codegen/triton/dot_algorithms-test_amdgpu_any
    BlasAlgorithmTest.Algorithm_BF16_BF16_F32*

    # @xla//xla/service/gpu:float_support_test_amdgpu_any
    FloatSupportTestWithCublas.MixedTypeDotIsNotUpcasted

    # @xla//xla/tests:convolution_1d_autotune_disabled_test_amdgpu_any
    Convolve1D1WindowTest_Instantiation/Convolve1D1WindowTestHalf.Convolve1D1Window/6

    # @xla//xla/tests:convolution_autotune_disabled_test_amdgpu_any
    ConvolutionTest.Convolve3D_1x4x2x3x3_2x2x2x3x3_Valid

    # @xla//xla/backends/gpu/profiler:kernel_name_tracer_test
    KernelNameTracerTest.Create
    KernelNameTracerTest.CaptureKernelNames
    KernelNameTracerTest.CaptureKernelNamesFromCommandBufferThunk

    # @xla//xla/service/gpu:gpu_compiler_test_amdgpu_any
    GpuCompilerTest.MixedPrecisionMultiDimDotDoesNotUpcastOperands      # per gemm_rewriter extended_type_combinations are not supported on mi200
)

bazel --bazelrc=tensorflow/tools/tf_sig_build_dockerfiles/devel.usertools/rocm.bazelrc test \
    -k \
    --config=sigbuild_local_cache \
    "${ROCM_CONFIG_FLAGS[@]}" \
    --config=xla_cpp_filters \
    --test_output=errors \
    --test_sharding_strategy=disabled \
    --local_test_jobs=${N_TEST_JOBS} \
    --test_env=TF_TESTS_PER_GPU=$TF_TESTS_PER_GPU \
    --test_env=TF_GPU_COUNT=$TF_GPU_COUNT \
    --test_env=MIOPEN_FIND_ENFORCE=5 \
    --test_env=MIOPEN_FIND_MODE=1 \
    "${ROCM_REPO_ENV_FLAGS[@]}" \
    --repo_env="TF_ROCM_AMDGPU_TARGETS=$TARGET_ARCHS" \
    --action_env=XLA_FLAGS=--xla_gpu_force_compilation_parallelism=16 \
    --test_filter=-$(IFS=: ; echo "${EXCLUDED_TESTS[*]}") \
    -- @xla//xla/... \
    # ^^^ TODO (rocm) weekly-sync-20251021 excluded test files
