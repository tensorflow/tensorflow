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

"""Script for benchmarking Pallas matmuls on TPUs."""

import dataclasses
import math
from typing import Any, Callable, Sequence

from absl import logging
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from xla.benchmarks.core import benchmark
from xla.benchmarks.core import flag_utils
from xla.benchmarks.core import platform_info
from xla.benchmarks.pallas_microbenchmarks import cost_model as pallas_cost_model
from xla.benchmarks.pallas_microbenchmarks import memory_utils

Benchmark = benchmark.Benchmark
InputSpec = benchmark.InputSpec


_KERNEL_NAME_TEMPLATE = "matmul_{m}_{k}_{n}_{lhs_dtype}_{rhs_dtype}_{out_dtype}"

_NO_ACCUMULATORS_DEFAULT_SUBBLOCK_M = 256


def get_default_subblock_m(
    chip_version: pltpu.ChipVersion | None = None,
) -> int | None:
  """Returns a default subblock_m size utilizing all accumulators."""
  pinfo = platform_info.get_platform_info(chip_version)
  num_accumulators = pinfo.num_accumulators
  if num_accumulators > 0:
    num_sublanes, _ = pinfo.vreg_size
    return num_sublanes * num_accumulators
  else:
    # Accumulation occurs in vregs + vmem, so there may be additional spills
    # that the cost model doesn't account for if there are too many
    # accumulations in-flight. So we set subblock_m to a relatively low value
    # to avoid this.
    return _NO_ACCUMULATORS_DEFAULT_SUBBLOCK_M


def select_window(
    m: int,
    k: int,
    n: int,
    lhs_mem: pltpu.MemorySpace,
    rhs_mem: pltpu.MemorySpace,
    out_mem: pltpu.MemorySpace,
    lhs_dtype: jnp.dtype,
    rhs_dtype: jnp.dtype,
    out_dtype: jnp.dtype,
    acc_dtype: jnp.dtype,
    subblock_m: int | None = None,
    chip_version: pltpu.ChipVersion | None = None,
) -> tuple[int, int, int]:
  """Derives the optimal window size for dense matmul using the cost model."""
  default_vmem_kib = platform_info.get_default_vmem_limit_kib(chip_version)
  vmem_limit_kib = flag_utils.get_flag_value(
      "xla_tpu_scoped_vmem_limit_kib", default=default_vmem_kib, flag_type=int
  )
  vmem_limit_bytes = vmem_limit_kib * 1024
  p_state = flag_utils.get_flag_value(
      "xla_tpu_dvfs_p_state", default=None, flag_type=int
  )
  if p_state is not None and p_state < 0:
    p_state = None
  block_m, block_k, block_n = pallas_cost_model.DenseCostModel(
      m,
      k,
      n,
      lhs_mem,
      rhs_mem,
      out_mem,
      lhs_dtype,
      rhs_dtype,
      out_dtype,
      acc_dtype,
      subblock_m=subblock_m,
      chip_version=chip_version,
  ).select_window(
      vmem_limit_bytes,
      p_state,
  )
  return int(block_m), int(block_k), int(block_n)


@dataclasses.dataclass(frozen=True, kw_only=True, repr=False)
class DenseMatmulConfig(benchmark.BenchmarkConfig):
  """Config for Pallas dense matmul benchmark.

  Attributes:
    m: The number of rows in the first operand.
    k: The contraction dimension.
    n: The number of columns in the second operand.
    block_m: The block size for the m dimension.
    block_k: The block size for the k dimension.
    block_n: The block size for the n dimension.
    lhs_mem: The memory space of the first operand.
    rhs_mem: The memory space of the second operand.
    out_mem: The memory space of the output.
    lhs_dtype: The dtype of the first operand.
    rhs_dtype: The dtype of the second operand.
    out_dtype: The dtype of the output.
    acc_dtype: The dtype of the accumulator.
    subblock_m: Subblock size in the m dimension on which the matmuls are
      emitted.
  """
  m: int
  k: int
  n: int
  block_m: int
  block_k: int
  block_n: int
  lhs_mem: pltpu.MemorySpace
  rhs_mem: pltpu.MemorySpace
  out_mem: pltpu.MemorySpace
  lhs_dtype: jnp.dtype
  rhs_dtype: jnp.dtype
  out_dtype: jnp.dtype
  acc_dtype: jnp.dtype
  subblock_m: int | None = None

  def get_benchmark(self) -> benchmark.Benchmark:
    return DenseMatmulBenchmark(self)


def dense_matmul_kernel(
    cfg: DenseMatmulConfig, kernel_name: str
) -> Callable[..., Any]:
  """Returns a Pallas kernel for dense matmul benchmark.

  Args:
    cfg: The config for the dense matmul benchmark.
    kernel_name: The name of the kernel.

  Returns:
    A Pallas kernel for dense matmul benchmark accepting two arguments
    (lhs, rhs) and returning the result of the matmul.
  """
  m, k, n = cfg.m, cfg.k, cfg.n
  block_m, block_k, block_n = cfg.block_m, cfg.block_k, cfg.block_n
  lhs_mem, rhs_mem, out_mem = cfg.lhs_mem, cfg.rhs_mem, cfg.out_mem
  lhs_dtype, rhs_dtype, out_dtype = (
      cfg.lhs_dtype,
      cfg.rhs_dtype,
      cfg.out_dtype,
  )
  acc_dtype = cfg.acc_dtype
  subblock_m = cfg.subblock_m or block_m

  grid_m = math.ceil(m / block_m)
  grid_n = math.ceil(n / block_n)
  grid_k = math.ceil(k / block_k)

  logging.info(
      "block_m: %s, block_k: %s, block_n: %s", block_m, block_k, block_n
  )
  logging.info("grid_m: %s, grid_k: %s, grid_n: %s", grid_m, grid_k, grid_n)

  @jax.jit
  def _matmul_kernel_inner(x_tile_ref, y_tile_ref, o_tile_ref, acc_ref):

    @pl.when(pl.program_id(2) == 0)
    def init():
      acc_ref[...] = jnp.zeros_like(acc_ref)

    num_iters = math.ceil(block_m / subblock_m)
    for i in range(num_iters):
      x = x_tile_ref[
          i * subblock_m : (i + 1) * subblock_m,
          :,
      ]
      matmul = jnp.dot(
          x,
          y_tile_ref[...],
          preferred_element_type=acc_ref.dtype,
      )
      acc_ref[i * subblock_m : (i + 1) * subblock_m, :] = (
          acc_ref[i * subblock_m : (i + 1) * subblock_m, :] + matmul
      )

    @pl.when(pl.program_id(2) == grid_k - 1)
    def store():
      o_tile_ref[...] = acc_ref[...].astype(o_tile_ref.dtype)

  pallas_func = pl.pallas_call(
      _matmul_kernel_inner,
      out_shape=jax.ShapeDtypeStruct((m, n), out_dtype)
      if out_mem == pltpu.HBM
      else out_mem((m, n), out_dtype),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=[
              pl.BlockSpec((block_m, block_k), lambda i, _, k: (i, k)),
              pl.BlockSpec((block_k, block_n), lambda _, j, k: (k, j)),
          ],
          out_specs=pl.BlockSpec((block_m, block_n), lambda i, j, k: (i, j)),
          grid=(grid_m, grid_n, grid_k),
          scratch_shapes=[pltpu.VMEM((block_m, block_n), acc_dtype)],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "arbitrary"),
          internal_scratch_in_bytes=platform_info.get_default_internal_scratch_bytes(),
      ),
      cost_estimate=pl.CostEstimate(
          flops=2 * m * k * n,
          transcendentals=0,
          bytes_accessed=(
              m * k * jax.dtypes.itemsize_bits(lhs_dtype) // 8
              + k * n * jax.dtypes.itemsize_bits(rhs_dtype) // 8
              + m * n * jax.dtypes.itemsize_bits(out_dtype) // 8
          ),
      ),
      name=kernel_name,
  )

  @jax.jit
  def _target_fn(lhs, rhs):
    lhs = memory_utils.with_large_2nd_minor_layout(lhs)
    if lhs_mem == pltpu.VMEM:
      lhs = memory_utils.copy_to_vmem(lhs)
    rhs = memory_utils.with_large_2nd_minor_layout(rhs)
    if rhs_mem == pltpu.VMEM:
      rhs = memory_utils.copy_to_vmem(rhs)
    return pallas_func(lhs, rhs)

  compiler_args: dict[str, Any] = {
      "xla_detailed_logging": True,
      "xla_tpu_control_large_2nd_minor_layout_for_x16": True,
  }
  if (
      lhs_mem == pltpu.VMEM
      or rhs_mem == pltpu.VMEM
      or out_mem == pltpu.VMEM
  ):
    unscoped_vmem_bytes = 0
    if lhs_mem == pltpu.VMEM:
      unscoped_vmem_bytes += memory_utils.array_size_bytes((m, k), lhs_dtype)
    if rhs_mem == pltpu.VMEM:
      unscoped_vmem_bytes += memory_utils.array_size_bytes((k, n), rhs_dtype)
    if out_mem == pltpu.VMEM:
      unscoped_vmem_bytes += memory_utils.array_size_bytes((m, n), out_dtype)
    compiler_args["xla_tpu_scoped_vmem_limit_kib"] = (
        memory_utils.get_scoped_vmem_limit_kib(
            unscoped_vmem_bytes,
            platform_info.get_default_vmem_limit_kib(),
        )
    )
  return _target_fn.lower(
      jax.ShapeDtypeStruct((m, k), lhs_dtype),
      jax.ShapeDtypeStruct((k, n), rhs_dtype),
  ).compile(compiler_args)


def dense_matmul_reference(cfg: DenseMatmulConfig) -> Callable[..., Any]:
  """Returns a reference implementation for dense matmul benchmark.

  Args:
    cfg: The config for the dense matmul benchmark.

  Returns:
    A function accepting two arguments (lhs, rhs) that implements the reference
    for dense matmul benchmark.
  """

  def _reference_fn(lhs, rhs):
    return jnp.dot(lhs, rhs, preferred_element_type=cfg.acc_dtype).astype(
        cfg.out_dtype
    )

  return _reference_fn


class DenseMatmulBenchmark(Benchmark):
  """Pallas dense matmul benchmark subclassing core Benchmark."""

  def __init__(
      self,
      cfg: DenseMatmulConfig,
  ):
    """Initializes the dense matmul benchmark.

    Args:
      cfg: The config for the dense matmul benchmark.
    """
    super().__init__()
    self._cfg = cfg
    self._kernel_name = _KERNEL_NAME_TEMPLATE.format(
        m=cfg.m,
        k=cfg.k,
        n=cfg.n,
        lhs_dtype=benchmark.dtype_to_str(cfg.lhs_dtype),
        rhs_dtype=benchmark.dtype_to_str(cfg.rhs_dtype),
        out_dtype=benchmark.dtype_to_str(cfg.out_dtype),
    )

  def get_input_shapes_and_dtypes(self) -> Sequence[InputSpec | None]:
    cfg = self._cfg
    return [
        InputSpec(shape=(cfg.m, cfg.k), dtype=cfg.lhs_dtype),
        InputSpec(shape=(cfg.k, cfg.n), dtype=cfg.rhs_dtype),
    ]

  def target_fn(self) -> Callable[..., Any]:
    return dense_matmul_kernel(self._cfg, self._kernel_name)

  def kernel_name(self) -> str:
    return self._kernel_name

  def reference_fn(self) -> Callable[..., Any] | None:
    return dense_matmul_reference(self._cfg)
