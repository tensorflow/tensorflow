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

"""Core benchmark base classes for JAX microbenchmarks."""

import abc
from collections.abc import Callable, Sequence
import dataclasses
import functools
import math
from typing import Any

from absl import flags
from absl import logging
import immutabledict
import jax
import jax.numpy as jnp
import numpy as np

from xla.benchmarks.core import platform_info
from xla.benchmarks.jax_microbenchmarks import jax_profiler_utils


_USE_PROFILER = flags.DEFINE_bool(
    "use_profiler",
    True,
    "Whether to use the profiler to profile the kernel.",
)


STR_TO_DTYPE_MAPPING = immutabledict.immutabledict({
    "bf16": jnp.bfloat16,
    "f16": jnp.float16,
    "f32": jnp.float32,
    "f8e4m3fn": jnp.float8_e4m3fn,
    "f8e5m2": jnp.float8_e5m2,
    "f4e2m1fn": jnp.float4_e2m1fn,
    "s2": jnp.int2,
    "s4": jnp.int4,
    "s8": jnp.int8,
    "s16": jnp.int16,
    "s32": jnp.int32,
    "u2": jnp.uint2,
    "u4": jnp.uint4,
    "u8": jnp.uint8,
    "u16": jnp.uint16,
    "u32": jnp.uint32,
})


def str_to_dtype(dtype_str: str) -> jnp.dtype:
  """Converts a string to a JAX/NumPy dtype."""
  if dtype_str not in STR_TO_DTYPE_MAPPING:
    raise ValueError(f"Unsupported dtype: {dtype_str}")
  return jnp.dtype(STR_TO_DTYPE_MAPPING[dtype_str])


DTYPE_TO_STR_MAPPING = platform_info.DtypeDict(
    {v: k for k, v in STR_TO_DTYPE_MAPPING.items()}
)


def dtype_to_str(dtype: Any) -> str:
  """Converts a JAX/NumPy dtype to its string representation."""
  if dtype in DTYPE_TO_STR_MAPPING:
    return DTYPE_TO_STR_MAPPING[dtype]
  return getattr(dtype, "name", str(dtype))


@dataclasses.dataclass(frozen=True)
class InputSpec:
  """Specification for input tensors to a benchmark.

  Attributes:
    shape: Shape of the input tensor.
    dtype: Data type of the input tensor.
  """
  shape: Sequence[int]
  dtype: np.dtype


def _block_until_ready(tree: Any) -> Any:
  """Recursively calls block_until_ready on leaves if supported."""
  return jax.tree_util.tree_map(
      lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x,
      tree,
  )


# Maximum estimated host NumPy staging size (bytes) before switching to
# on-device JAX generation. NumPy normal/integer sampling allocates 8-byte
# temporaries, so 1 GiB keeps <= 8192x8192 tensors (512 MiB staging) on the
# host with zero extra XLA compilations, while >= 16384x16384 tensors (2 GiB+)
# run on device to avoid host OOM and slow single-threaded CPU RNG.
_MAX_HOST_STAGING_BYTES = 1 << 30


def _exceeds_host_staging_limit(shape: Sequence[int]) -> bool:
  return math.prod(shape) * 8 > _MAX_HOST_STAGING_BYTES


def _generate_random_input_host(
    rng: np.random.Generator, shape: tuple[int, ...], dtype: jnp.dtype
) -> np.ndarray:
  """Generates a random tensor on host with NumPy."""
  if jnp.issubdtype(dtype, jnp.floating):
    arr = rng.normal(size=shape)
  elif jnp.issubdtype(dtype, jnp.integer):
    arr = rng.integers(jnp.iinfo(dtype).min, jnp.iinfo(dtype).max, size=shape)
  elif jnp.issubdtype(dtype, jnp.bool_):
    arr = rng.integers(0, 2, size=shape)
  else:
    raise ValueError(f"Unsupported dtype: {dtype}")
  return arr.astype(dtype)


@functools.partial(jax.jit, static_argnums=(2, 3))
def _generate_random_input(
    seed: int, slot: int, shape: tuple[int, ...], dtype: jnp.dtype
) -> jax.Array:
  """Generates a random tensor on device without host NumPy staging."""
  key = jax.random.fold_in(jax.random.key(seed), slot)
  if jnp.issubdtype(dtype, jnp.floating):
    sample_dtype = dtype if dtype == jnp.float64 else jnp.float32
    return jax.random.normal(key, shape, dtype=sample_dtype).astype(dtype)
  if jnp.issubdtype(dtype, jnp.integer):
    bits = max(8, jax.dtypes.itemsize_bits(dtype))
    return jax.random.bits(key, shape, dtype=jnp.dtype(f"uint{bits}")).astype(
        dtype
    )
  if jnp.issubdtype(dtype, jnp.bool_):
    return jax.random.bernoulli(key, shape=shape)
  raise ValueError(f"Unsupported dtype: {dtype}")


@functools.partial(jax.jit, static_argnums=(0, 1))
def _generate_zero_input(shape: tuple[int, ...], dtype: jnp.dtype) -> jax.Array:
  return jnp.zeros(shape, dtype=dtype)


class Benchmark(abc.ABC):
  """Base class for JAX microbenchmarks.

  Subclasses define:
    - `get_input_shapes_and_dtypes()`: shapes and dtypes of input tensors.
    - `target_fn()`: target function to benchmark.
    - `kernel_name()`: name of the HLO of interest for profiling.
    - `reference_fn()`: (optional) reference implementation for verifying
      numerical accuracy.
  """

  @abc.abstractmethod
  def get_input_shapes_and_dtypes(self) -> Sequence[InputSpec | None]:
    """Returns shape and dtype specifications for input tensors."""

  @abc.abstractmethod
  def target_fn(self) -> Callable[..., Any]:
    """Returns the target function to benchmark."""

  @abc.abstractmethod
  def kernel_name(self) -> str:
    """Returns the name of the HLO being benchmarked."""

  def reference_fn(self) -> Callable[..., Any] | None:
    """Optional reference implementation for numerical verification."""
    return None

  def generate_inputs(
      self, use_random_data: bool = True, seed: int = 1234
  ) -> Sequence[jax.Array | np.ndarray | None]:
    """Instantiate input tensors and wait for them to be ready.

    Args:
      use_random_data: Whether to use random data for input tensors, or zeros.
      seed: Random seed for reproducibility.

    Returns:
      A sequence of input tensors.
    """
    specs = self.get_input_shapes_and_dtypes()
    rng = None
    inputs: list[jax.Array | np.ndarray | None] = []
    for slot, spec in enumerate(specs):
      if spec is None:
        inputs.append(None)
        continue
      shape = tuple(spec.shape)
      dtype = jnp.dtype(spec.dtype)
      if _exceeds_host_staging_limit(shape):
        if use_random_data:
          inputs.append(_generate_random_input(seed, slot, shape, dtype))
        else:
          inputs.append(_generate_zero_input(shape, dtype))
      elif use_random_data:
        if rng is None:
          rng = np.random.default_rng(seed)
        inputs.append(_generate_random_input_host(rng, shape, dtype))
      else:
        inputs.append(np.zeros(shape, dtype=dtype))
    return _block_until_ready(inputs)

  def run(
      self,
      *,
      repeat: int = 1,
      runs: int = 1,
      use_random_data: bool = True,
      check_numerics: bool = False,
      rtol: float = 1e-2,
      atol: float = 1e-2,
  ) -> list[jax_profiler_utils.JaxProfilerResult | None]:
    """Runs the benchmark.

    Args:
      repeat: Number of times target_fn is executed per benchmark run. The same
        inputs are used for each repeat.
      runs: Number of end-to-end benchmark iterations. A different set of inputs
        are generated for each run.
      use_random_data: Whether to use random data for input tensors, or zeros.
      check_numerics: Whether to verify output accuracy against reference_fn.
        This check is only performed on the output of the last repeat, but for
        all runs.
      rtol: Relative tolerance for numerical verification.
      atol: Absolute tolerance for numerical verification.

    Returns:
      A list of JaxProfilerResult objects, one for each run.
    """
    if repeat < 1:
      raise ValueError("repeat must be at least 1.")
    if runs < 1:
      raise ValueError("runs must be at least 1.")

    kernel_name = self.kernel_name()
    logging.info("xprof_hlos_of_interest=[%s.1]", kernel_name)

    profiler_results = []
    for _ in range(runs):
      # Drop the previous run's device buffers before allocating new inputs.
      inputs = result = None
      inputs = self.generate_inputs(use_random_data=use_random_data)

      with jax_profiler_utils.JaxProfiler(
          kernel_name, enable_profiling=_USE_PROFILER.value
      ) as profiler:
        target_fn = self.target_fn()
        result = target_fn(*inputs)
        _block_until_ready(result)

        for _ in range(repeat - 1):
          result = target_fn(*inputs)
          _block_until_ready(result)

      if profiler.result is not None:
        logging.info(
            "Profiler results:\n%s", profiler.result.as_dataframe().to_string()
        )
      else:
        logging.warning("No profiler results found.")

      if check_numerics:
        reference_fn = self.reference_fn()
        if reference_fn is not None:
          ref = reference_fn(*inputs)
          _block_until_ready(ref)
          jax.tree_util.tree_map(
              lambda r, e: np.testing.assert_allclose(
                  r, e, rtol=rtol, atol=atol
              ),
              result,
              ref,
          )
        else:
          logging.warning(
              "check_numerics requested but reference_fn returned None."
          )

      profiler_results.append(profiler.result)

    return profiler_results


@dataclasses.dataclass(frozen=True, repr=False)
class BenchmarkConfig(abc.ABC):
  """Base class for benchmark configs."""

  def as_dict(self) -> dict[str, Any]:
    """Returns a dictionary representation of the config."""

    def _is_dtype(val):
      try:
        jnp.dtype(val)
        return True
      except (TypeError, ValueError):
        return False

    return {
        k: dtype_to_str(v) if _is_dtype(v) else v
        for k, v in dataclasses.asdict(self).items()
    }

  def __repr__(self) -> str:
    return (
        f"{self.__class__.__name__}"
        f"({', '.join(f'{k}={v!r}' for k, v in self.as_dict().items())})"
    )

  @abc.abstractmethod
  def get_benchmark(self) -> Benchmark:
    """Returns a Benchmark instance for this config."""
