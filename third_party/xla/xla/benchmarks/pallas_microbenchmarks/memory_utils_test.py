# Copyright 2026 The OpenXLA Authors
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
# ==============================================================================
"""Unit tests for memory_utils and VMEM placement in matmul benchmarks."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from xla.benchmarks.core import platform_info
from xla.benchmarks.pallas_microbenchmarks import dense_matmul_lib
from xla.benchmarks.pallas_microbenchmarks import memory_utils
from xla.benchmarks.pallas_microbenchmarks import subchannel_matmul_lib


class MemoryUtilsTest(parameterized.TestCase):

  def test_copy_to_vmem_applies_vmem_memory_space_constraint(self):
    arr = jax.ShapeDtypeStruct((1024, 1024), jnp.bfloat16)
    pallas_callable = mock.MagicMock(return_value=mock.sentinel.copied)
    with (
        mock.patch.object(
            pl, "pallas_call", return_value=pallas_callable, autospec=True
        ) as mock_pallas_call,
        mock.patch.object(
            pltpu,
            "with_memory_space_constraint",
            return_value=mock.sentinel.constrained,
            autospec=True,
        ) as mock_constraint,
    ):
      out = memory_utils.copy_to_vmem(arr)

    self.assertIs(out, mock.sentinel.constrained)
    mock_pallas_call.assert_called_once()
    pallas_callable.assert_called_once_with(arr)
    mock_constraint.assert_called_once_with(mock.sentinel.copied, pltpu.VMEM)

  @parameterized.named_parameters(
      dict(
          testcase_name="int4_2048x2048",
          shape=(2048, 2048),
          dtype=jnp.int4,
          expected_bytes=2 * 1024 * 1024,
      ),
      dict(
          testcase_name="fp8_2048x2048",
          shape=(2048, 2048),
          dtype=jnp.float8_e4m3fn,
          expected_bytes=4 * 1024 * 1024,
      ),
      dict(
          testcase_name="bf16_2048x2048",
          shape=(2048, 2048),
          dtype=jnp.bfloat16,
          expected_bytes=8 * 1024 * 1024,
      ),
      dict(
          testcase_name="f32_2048x2048",
          shape=(2048, 2048),
          dtype=jnp.float32,
          expected_bytes=16 * 1024 * 1024,
      ),
  )
  def test_array_size_bytes(self, shape, dtype, expected_bytes):
    self.assertEqual(
        memory_utils.array_size_bytes(shape, dtype), expected_bytes
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="tpu7x_2048_bf16_bf16_bf16",
          chip=pltpu.ChipVersion.TPU_7X,
          unscoped_bytes=24 * 1024 * 1024,
          default_kib=32 * 1024,
          expected_kib=32 * 1024,
      ),
      dict(
          testcase_name="tpu7x_2048_bf16_bf16_f32",
          chip=pltpu.ChipVersion.TPU_7X,
          unscoped_bytes=32 * 1024 * 1024,
          default_kib=32 * 1024,
          expected_kib=28 * 1024,
      ),
      dict(
          testcase_name="tpu8i_2048_f32_f32_f32",
          chip=pltpu.ChipVersion.TPU_8I,
          unscoped_bytes=48 * 1024 * 1024,
          default_kib=96 * 1024,
          expected_kib=96 * 1024,
      ),
      dict(
          testcase_name="tight_headroom_fallback",
          chip=pltpu.ChipVersion.TPU_7X,
          unscoped_bytes=62 * 1024 * 1024,
          default_kib=32 * 1024,
          expected_kib=2 * 1024,
      ),
  )
  def test_get_scoped_vmem_limit_kib(
      self, chip, unscoped_bytes, default_kib, expected_kib
  ):
    tpu_info = pltpu.get_tpu_info_for_chip(chip, 1)
    with mock.patch.object(
        pltpu, "get_tpu_info", return_value=tpu_info, autospec=True
    ):
      self.assertEqual(
          memory_utils.get_scoped_vmem_limit_kib(unscoped_bytes, default_kib),
          expected_kib,
      )

  def test_dense_matmul_applies_layout_before_copy_to_vmem_and_sets_budget(
      self,
  ):
    tpu_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    cfg = dense_matmul_lib.DenseMatmulConfig(
        m=2048,
        k=2048,
        n=2048,
        block_m=2048,
        block_k=2048,
        block_n=2048,
        lhs_mem=pltpu.VMEM,
        rhs_mem=pltpu.VMEM,
        out_mem=pltpu.VMEM,
        lhs_dtype=jnp.dtype(jnp.bfloat16),
        rhs_dtype=jnp.dtype(jnp.bfloat16),
        out_dtype=jnp.dtype(jnp.float32),
        acc_dtype=jnp.dtype(jnp.float32),
    )

    captured_fns = []
    captured_compiler_args = {}

    def fake_jit(fn):
      captured_fns.append(fn)
      lowered = mock.MagicMock()

      def fake_compile(args):
        captured_compiler_args.update(args)
        return fn

      lowered.compile.side_effect = fake_compile
      wrapper = mock.MagicMock()
      wrapper.lower.return_value = lowered
      return wrapper

    call_order = []

    def record_layout(arr):
      call_order.append(("layout", arr))
      return f"layout({arr})"

    def record_copy(arr):
      call_order.append(("copy", arr))
      return f"vmem({arr})"

    fake_pallas_func = mock.MagicMock(return_value="out")
    with (
        mock.patch.object(
            pltpu, "get_tpu_info", return_value=tpu_info, autospec=True
        ),
        mock.patch.object(
            platform_info,
            "get_default_internal_scratch_bytes",
            return_value=73728,
            autospec=True,
        ),
        mock.patch.object(
            platform_info,
            "get_default_vmem_limit_kib",
            return_value=32 * 1024,
            autospec=True,
        ),
        mock.patch.object(
            pl, "pallas_call", return_value=fake_pallas_func, autospec=True
        ),
        mock.patch.object(jax, "jit", side_effect=fake_jit, autospec=True),
        mock.patch.object(
            memory_utils,
            "with_large_2nd_minor_layout",
            side_effect=record_layout,
            autospec=True,
        ),
        mock.patch.object(
            memory_utils,
            "copy_to_vmem",
            side_effect=record_copy,
            autospec=True,
        ),
    ):
      target_fn = dense_matmul_lib.dense_matmul_kernel(cfg, "test_dense")
      result = target_fn("lhs", "rhs")

    self.assertEqual(result, "out")
    self.assertEqual(
        call_order,
        [
            ("layout", "lhs"),
            ("copy", "layout(lhs)"),
            ("layout", "rhs"),
            ("copy", "layout(rhs)"),
        ],
    )
    fake_pallas_func.assert_called_once_with(
        "vmem(layout(lhs))", "vmem(layout(rhs))"
    )
    # 64 MiB VMEM - (8 + 8 + 16) MiB unscoped - 4 MiB headroom = 28 MiB.
    self.assertEqual(
        captured_compiler_args["xla_tpu_scoped_vmem_limit_kib"], 28 * 1024
    )

  def test_dense_matmul_hbm_omits_scoped_vmem_limit_and_tpu_info_call(self):
    cfg = dense_matmul_lib.DenseMatmulConfig(
        m=1024,
        k=1024,
        n=1024,
        block_m=512,
        block_k=512,
        block_n=512,
        lhs_mem=pltpu.HBM,
        rhs_mem=pltpu.HBM,
        out_mem=pltpu.HBM,
        lhs_dtype=jnp.dtype(jnp.bfloat16),
        rhs_dtype=jnp.dtype(jnp.bfloat16),
        out_dtype=jnp.dtype(jnp.bfloat16),
        acc_dtype=jnp.dtype(jnp.float32),
    )
    captured_compiler_args = {}

    def fake_jit(fn):
      lowered = mock.MagicMock()

      def fake_compile(args):
        captured_compiler_args.update(args)
        return fn

      lowered.compile.side_effect = fake_compile
      wrapper = mock.MagicMock()
      wrapper.lower.return_value = lowered
      return wrapper

    with (
        mock.patch.object(
            pltpu, "get_tpu_info", side_effect=AssertionError("unexpected call")
        ),
        mock.patch.object(
            platform_info,
            "get_default_internal_scratch_bytes",
            return_value=73728,
            autospec=True,
        ),
        mock.patch.object(
            pl, "pallas_call", return_value=mock.MagicMock(), autospec=True
        ),
        mock.patch.object(jax, "jit", side_effect=fake_jit, autospec=True),
    ):
      dense_matmul_lib.dense_matmul_kernel(cfg, "test_dense_hbm")

    self.assertNotIn("xla_tpu_scoped_vmem_limit_kib", captured_compiler_args)

  def test_subchannel_matmul_applies_layout_before_copy_to_vmem(self):
    tpu_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_8I, 1)
    cfg = subchannel_matmul_lib.SubchannelMatmulConfig(
        m=1024,
        k=1024,
        n=1024,
        block_m=1024,
        block_k=1024,
        block_n=1024,
        subchannel_size=512,
        lhs_mem=pltpu.VMEM,
        rhs_mem=pltpu.VMEM,
        out_mem=pltpu.VMEM,
        lhs_dtype=jnp.dtype(jnp.bfloat16),
        rhs_dtype=jnp.dtype(jnp.bfloat16),
        out_dtype=jnp.dtype(jnp.bfloat16),
        inner_acc_dtype=jnp.dtype(jnp.float32),
        outer_acc_dtype=jnp.dtype(jnp.float32),
        lhs_quantized_dtype=jnp.dtype(jnp.int4),
        rhs_quantized_dtype=jnp.dtype(jnp.int4),
        pre_quantize_lhs=True,
    )
    captured_compiler_args = {}

    def fake_jit(fn):
      lowered = mock.MagicMock()

      def fake_compile(args):
        captured_compiler_args.update(args)
        return fn

      lowered.compile.side_effect = fake_compile
      wrapper = mock.MagicMock()
      wrapper.lower.return_value = lowered
      return wrapper

    call_order = []

    def record_layout(arr):
      call_order.append(("layout", arr))
      return f"layout({arr})"

    def record_copy(arr):
      call_order.append(("copy", arr))
      return f"vmem({arr})"

    fake_pallas_func = mock.MagicMock(return_value="out")
    with (
        mock.patch.object(
            pltpu, "get_tpu_info", return_value=tpu_info, autospec=True
        ),
        mock.patch.object(
            platform_info,
            "get_default_internal_scratch_bytes",
            return_value=73728,
            autospec=True,
        ),
        mock.patch.object(
            platform_info,
            "get_default_vmem_limit_kib",
            return_value=96 * 1024,
            autospec=True,
        ),
        mock.patch.object(
            pl, "pallas_call", return_value=fake_pallas_func, autospec=True
        ),
        mock.patch.object(jax, "jit", side_effect=fake_jit, autospec=True),
        mock.patch.object(
            memory_utils,
            "with_large_2nd_minor_layout",
            side_effect=record_layout,
            autospec=True,
        ),
        mock.patch.object(
            memory_utils,
            "copy_to_vmem",
            side_effect=record_copy,
            autospec=True,
        ),
    ):
      target_fn = subchannel_matmul_lib.subchannel_matmul_kernel(
          cfg, "test_subchannel"
      )
      result = target_fn("lhs", "rhs", "lhs_scales", "rhs_scales")

    self.assertEqual(result, "out")
    self.assertEqual(
        call_order,
        [
            ("layout", "lhs"),
            ("copy", "layout(lhs)"),
            ("copy", "lhs_scales"),
            ("layout", "rhs"),
            ("copy", "layout(rhs)"),
            ("copy", "rhs_scales"),
        ],
    )
    fake_pallas_func.assert_called_once_with(
        "vmem(layout(lhs))",
        "vmem(layout(rhs))",
        "vmem(lhs_scales)",
        "vmem(rhs_scales)",
    )
    self.assertEqual(
        captured_compiler_args["xla_tpu_scoped_vmem_limit_kib"], 96 * 1024
    )


if __name__ == "__main__":
  absltest.main()
