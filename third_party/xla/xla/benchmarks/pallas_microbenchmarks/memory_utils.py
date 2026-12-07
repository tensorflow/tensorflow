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

"""Utility functions for memory operations used in XLA benchmarks.
"""

from collections.abc import Sequence
import math

import jax
from jax.experimental import layout
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def array_size_bytes(
    shape: Sequence[int], dtype: jax.typing.DTypeLike
) -> int:
  """Returns the logical size in bytes of an array with `shape` and `dtype`."""
  return math.ceil(math.prod(shape) * jax.dtypes.itemsize_bits(dtype) / 8)


def get_scoped_vmem_limit_kib(
    unscoped_vmem_bytes: int,
    default_vmem_limit_kib: int,
    *,
    headroom_kib: int = 4096,
) -> int:
  """Computes a scoped VMEM limit leaving room for unscoped VMEM buffers.

  Args:
    unscoped_vmem_bytes: Total size in bytes of operands and outputs resident in
      VMEM outside scoped VMEM.
    default_vmem_limit_kib: Default scoped VMEM limit in KiB for the target
      chip.
    headroom_kib: Extra VMEM headroom in KiB reserved for compiler and runtime
      overhead.

  Returns:
    The scoped VMEM limit in KiB, capped at `default_vmem_limit_kib`.
  """
  vmem_capacity_kib = pltpu.get_tpu_info().vmem_capacity_bytes // 1024
  unscoped_vmem_kib = math.ceil(unscoped_vmem_bytes / 1024)
  available_kib = vmem_capacity_kib - unscoped_vmem_kib - headroom_kib
  if available_kib <= 0:
    available_kib = max(0, vmem_capacity_kib - unscoped_vmem_kib)
  return min(default_vmem_limit_kib, available_kib)


@jax.jit
def copy_kernel(
    x_hbm_ref: jax.Array, x_vmem_ref: jax.Array, copy_sem: jax.Array
) -> None:
  """Kernel for copying an HBM array to VMEM.

  Args:
    x_hbm_ref: The HBM array reference to copy from.
    x_vmem_ref: The VMEM array reference to copy to.
    copy_sem: The semaphore to use for the copy.
  """
  pltpu.async_copy(x_hbm_ref, x_vmem_ref, copy_sem).wait()


def copy_to_vmem(arr: jax.Array) -> jax.Array:
  """Utility function to copy an HBM array to VMEM.

  Used for benchmarks where one or more operands are in VMEM.

  Args:
    arr: The HBM array to copy to VMEM.

  Returns:
    The array in VMEM.
  """
  return pltpu.with_memory_space_constraint(
      pl.pallas_call(
          copy_kernel,
          out_shape=pltpu.VMEM(arr.shape, arr.dtype),
          grid_spec=pltpu.PrefetchScalarGridSpec(
              num_scalar_prefetch=0,
              in_specs=[
                  pl.BlockSpec(memory_space=pltpu.HBM),
              ],
              out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
              grid=(1,),
              scratch_shapes=[
                  pltpu.SemaphoreType.DMA(()),
              ],
          ),
      )(arr),
      pltpu.VMEM,
  )


def with_large_2nd_minor_layout(arr: jax.Array) -> jax.Array:
  """Applies a large 2nd-minor layout constraint if applicable.

  Note: `layout.with_layout_constraint` defaults to HBM memory space, so callers
  that place arrays in VMEM must apply this constraint before `copy_to_vmem`.

  Args:
    arr: The input array to constrain.

  Returns:
    `arr` constrained to a large 2nd-minor layout when applicable, or `arr`
    unchanged otherwise.
  """
  dtype = arr.dtype
  bits = jax.dtypes.itemsize_bits(dtype)
  elems_per_word = 32 // bits
  lanes = pltpu.get_tpu_info().num_lanes
  sublanes = pltpu.get_tpu_info().num_sublanes
  large_second_minor = elems_per_word * sublanes
  if arr.ndim < 2 or arr.shape[-2] < large_second_minor or elems_per_word <= 1:
    # No-op if the array is less than 2D, the second minor is too small to
    # adopt the large 2nd minor layout, or elements are not packed.
    return arr
  return layout.with_layout_constraint(
      arr,
      layout.Layout(
          major_to_minor=tuple(range(0, arr.ndim)),
          tiling=((large_second_minor, lanes), (elems_per_word, 1)),
      ),
  )
