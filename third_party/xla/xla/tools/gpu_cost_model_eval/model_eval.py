# Copyright 2026 The OpenXLA Authors.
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
"""Evaluates GPU backend cost models against an autotuner dump directory."""

import bisect
import collections
from collections.abc import Mapping, Sequence
import dataclasses
import itertools
import os
import statistics
import subprocess
import tempfile
from typing import TypeAlias

from absl import app
from absl import flags
from google.protobuf import text_format

from xla.backends.core.autotuner import autotuning_pb2
from xla.backends.core.autotuner import backends_pb2
from xla.tools.gpu_cost_model_eval import config_estimates_pb2

_DUMP_DIR = flags.DEFINE_string(
    'dump_dir',
    '',
    'Path to the autotuner dump directory containing a .txtpb autotuner log '
    'and .before_config_assignment.txt HLO dumps.',
)
_TARGET_CONFIG = flags.DEFINE_string(
    'target_config',
    '',
    'Path to the GPU target config textproto.',
)

# Fingerprint, backend, serialized config
_ConfigKey: TypeAlias = tuple[str, backends_pb2.Backend, bytes]


@dataclasses.dataclass(frozen=True, kw_only=True)
class EstimationStats:
  """Aggregated estimation stats for a backend or overall.

  Attributes:
    num_success: Number of configs with a valid runtime estimate.
    num_unsupported: Number of configs rejected as unsupported.
    num_inf: Number of configs with a non-finite runtime estimate.
    num_error: Number of configs that failed with an estimation error.
    mape_percent: Mean absolute percentage error, or None if nothing succeeded.
    norm_mape_percent: Normalized MAPE minimizing error under a scalar
      multiplier, or None if no positive runtime estimate succeeded.
    norm_mape_coeff: Multiplier used for normalized MAPE (< 1 means the model
      overestimates, > 1 means it underestimates), or None if no positive
      runtime estimate succeeded.
  """

  num_success: int
  num_unsupported: int
  num_inf: int
  num_error: int
  mape_percent: float | None
  norm_mape_percent: float | None
  norm_mape_coeff: float | None

  @property
  def num_configs(self) -> int:
    """Total number of evaluated configs."""
    return (
        self.num_success + self.num_unsupported + self.num_inf + self.num_error
    )


@dataclasses.dataclass(frozen=True)
class EvalSummary:
  """Evaluation summary comparing estimated vs. measured runtimes.

  Attributes:
    num_instructions: Number of instructions with at least one evaluated config.
    overall_stats: Overall statistics across all backends.
    stats_by_backend: Mapping from backend name to per-backend statistics.
  """

  num_instructions: int
  overall_stats: EstimationStats
  stats_by_backend: Mapping[str, EstimationStats]


def _calculate_normalized_mape(
    ratios: Sequence[float],
) -> tuple[float | None, float | None]:
  """Returns normalized MAPE (percent) and scale coefficient, or Nones."""
  # Minimizing mean(|1 - c * r|) = mean(r * |c - 1/r|) is the weighted median
  # of 1/r with weights r.
  positive_ratios = sorted(ratio for ratio in ratios if ratio > 0)
  if not positive_ratios:
    return None, None
  cumulative = list(itertools.accumulate(positive_ratios))
  median_index = bisect.bisect_left(cumulative, cumulative[-1] / 2.0)
  coeff = 1.0 / positive_ratios[median_index]
  norm_mape = statistics.mean(
      abs(1.0 - coeff * ratio) * 100.0 for ratio in ratios
  )
  return norm_mape, coeff


@dataclasses.dataclass
class _StatsAccumulator:
  """Mutable accumulator for estimation counts and estimate/measured ratios."""

  num_unsupported: int = 0
  num_inf: int = 0
  num_error: int = 0
  ratios: list[float] = dataclasses.field(default_factory=list)

  def record(
      self,
      config_estimate: config_estimates_pb2.ConfigEstimate,
      measured_ns: int,
  ) -> None:
    """Records one config estimate."""
    if config_estimate.HasField('run_time'):
      estimated_ns = config_estimate.run_time.ToNanoseconds()
      self.ratios.append(estimated_ns / measured_ns)
      return
    match config_estimate.error_status:
      case config_estimates_pb2.ConfigEstimate.ERROR_STATUS_INFINITE:
        self.num_inf += 1
      case config_estimates_pb2.ConfigEstimate.ERROR_STATUS_FAILED:
        self.num_error += 1
      case config_estimates_pb2.ConfigEstimate.ERROR_STATUS_UNSUPPORTED:
        self.num_unsupported += 1
      case _:
        raise ValueError(
            'Unexpected ConfigEstimate.error_status:'
            f' {config_estimate.error_status}'
        )

  def to_stats(self) -> EstimationStats:
    """Computes aggregated `EstimationStats` from recorded ratios and counts."""
    mape_percent = (
        statistics.mean(abs(ratio - 1.0) * 100.0 for ratio in self.ratios)
        if self.ratios
        else None
    )
    norm_mape_percent, norm_mape_coeff = _calculate_normalized_mape(self.ratios)
    return EstimationStats(
        num_success=len(self.ratios),
        num_unsupported=self.num_unsupported,
        num_inf=self.num_inf,
        num_error=self.num_error,
        mape_percent=mape_percent,
        norm_mape_percent=norm_mape_percent,
        norm_mape_coeff=norm_mape_coeff,
    )


def evaluate_dump_dir(
    dump_dir: str,
    target_config_path: str,
    estimator_bin: str | None = None,
) -> EvalSummary:
  """Runs the estimation on the dump and returns the stats.

  Args:
    dump_dir: Path to the autotuner dump directory.
    target_config_path: Path to the GPU target config textproto.
    estimator_bin: Optional path to the `get_backend_estimates` binary. If None,
      uses the binary next to this module.

  Returns:
    Aggregated evaluation summary comparing estimated and measured runtimes.

  Raises:
    ValueError: If `dump_dir` does not contain exactly one `.txtpb` autotuner
      log or has no `.before_config_assignment.txt` HLO dumps.
    subprocess.CalledProcessError: If `get_backend_estimates` exits with a
      non-zero status.
  """
  resolved_bin = estimator_bin or os.path.join(
      os.path.dirname(__file__), 'get_backend_estimates'
  )
  entries = sorted(os.listdir(dump_dir))
  log_paths = [
      os.path.join(dump_dir, entry)
      for entry in entries
      if entry.endswith('.txtpb')
  ]
  if len(log_paths) != 1:
    raise ValueError(
        f'Expected 1 .txtpb autotuner log in {dump_dir}, found {len(log_paths)}'
    )
  module_hlos = [
      os.path.join(dump_dir, entry)
      for entry in entries
      if entry.endswith('.before_config_assignment.txt')
  ]
  if not module_hlos:
    raise ValueError(
        f'No .before_config_assignment.txt files found in {dump_dir}'
    )

  log_path = log_paths[0]
  with open(log_path, 'r', encoding='utf-8') as f:
    # Use MergeLines because XLA appends multiple AllRawConfigProfiles
    # messages.
    profiles = text_format.MergeLines(f, autotuning_pb2.AllRawConfigProfiles())

  estimates_by_fingerprint: dict[
      str, config_estimates_pb2.InstructionEstimates
  ] = {}
  with tempfile.TemporaryDirectory() as tmp_dir:
    output_path = os.path.join(tmp_dir, 'estimates.pb')
    for hlo_path in module_hlos:
      subprocess.run(
          [
              resolved_bin,
              f'--hlo={hlo_path}',
              f'--autotune_log={log_path}',
              f'--xla_gpu_target_config_filename={target_config_path}',
              f'--output={output_path}',
          ],
          check=True,
      )
      with open(output_path, 'rb') as f:
        estimates = config_estimates_pb2.ConfigEstimates.FromString(f.read())
      for instruction_estimates in estimates.instructions:
        estimates_by_fingerprint[instruction_estimates.hlo_fingerprint] = (
            instruction_estimates
        )

  return evaluate_estimates(
      profiles,
      config_estimates_pb2.ConfigEstimates(
          instructions=estimates_by_fingerprint.values()
      ),
  )


def _index_measured_runtimes_ns(
    profiles: autotuning_pb2.AllRawConfigProfiles,
) -> Mapping[_ConfigKey, int]:
  """Maps (fingerprint, backend, serialized config) to positive runtime ns."""
  records_by_fingerprint = {
      record.hlo_fingerprint: record for record in profiles.instruction_profiles
  }
  measured_ns_by_key: dict[_ConfigKey, int] = {}
  for fingerprint, record in records_by_fingerprint.items():
    for profile in record.config_profiles:
      if not profile.HasField('run_time'):
        continue
      measured_ns = profile.run_time.ToNanoseconds()
      if measured_ns <= 0:
        continue
      config_key = profile.config.backend_config.SerializeToString(
          deterministic=True
      )
      measured_ns_by_key[(fingerprint, profile.config.backend, config_key)] = (
          measured_ns
      )
  return measured_ns_by_key


def _accumulate_instruction(
    instruction_estimates: config_estimates_pb2.InstructionEstimates,
    measured_ns_by_key: Mapping[_ConfigKey, int],
    accumulators: collections.defaultdict[str, _StatsAccumulator],
) -> bool:
  """Accumulates estimates for one instruction; returns whether any matched."""
  fingerprint = instruction_estimates.hlo_fingerprint
  any_evaluated = False
  for backend_estimates in instruction_estimates.backends:
    backend_name = backends_pb2.Backend.Name(backend_estimates.backend)
    for config_estimate in backend_estimates.configs:
      config_key = config_estimate.config.SerializeToString(deterministic=True)
      measured_ns = measured_ns_by_key.get(
          (fingerprint, backend_estimates.backend, config_key)
      )
      if measured_ns is None:
        continue
      accumulators[backend_name].record(config_estimate, measured_ns)
      any_evaluated = True
  return any_evaluated


def evaluate_estimates(
    profiles: autotuning_pb2.AllRawConfigProfiles,
    estimates: config_estimates_pb2.ConfigEstimates,
) -> EvalSummary:
  """Computes overall and per-backend stats from logs and estimates."""
  measured_ns_by_key = _index_measured_runtimes_ns(profiles)
  accumulators: collections.defaultdict[str, _StatsAccumulator] = (
      collections.defaultdict(_StatsAccumulator)
  )
  num_instructions = 0
  for instruction_estimates in estimates.instructions:
    if _accumulate_instruction(
        instruction_estimates, measured_ns_by_key, accumulators
    ):
      num_instructions += 1

  overall_ratios: list[float] = []
  for accumulator in accumulators.values():
    overall_ratios.extend(accumulator.ratios)
  overall_accumulator = _StatsAccumulator(
      num_unsupported=sum(
          accumulator.num_unsupported for accumulator in accumulators.values()
      ),
      num_inf=sum(accumulator.num_inf for accumulator in accumulators.values()),
      num_error=sum(
          accumulator.num_error for accumulator in accumulators.values()
      ),
      ratios=overall_ratios,
  )
  return EvalSummary(
      num_instructions=num_instructions,
      overall_stats=overall_accumulator.to_stats(),
      stats_by_backend={
          name: accumulator.to_stats()
          for name, accumulator in sorted(accumulators.items())
      },
  )


def _format_stats_section(name: str, stats: EstimationStats) -> str:
  """Formats a single backend or overall statistics section."""
  total = stats.num_configs
  lines = [f'{name}:', f'{total} configs:']
  for count, label in (
      (stats.num_success, 'success'),
      (stats.num_unsupported, 'unsupported'),
      (stats.num_inf, 'inf'),
      (stats.num_error, 'error'),
  ):
    if count > 0:
      lines.append(f'  {count} ({100.0 * count / total:.1f}%) {label}')
  mape = 'N/A' if stats.mape_percent is None else f'{stats.mape_percent:.2f}%'
  norm_mape = 'N/A'
  if stats.norm_mape_percent is not None and stats.norm_mape_coeff is not None:
    norm_mape = (
        f'{stats.norm_mape_percent:.2f}%'
        f' (coefficient: {stats.norm_mape_coeff:.3f})'
    )
  lines.extend([
      'Metrics:',
      f'  MAPE: {mape}',
      f'  Normalized MAPE: {norm_mape}',
  ])
  return '\n'.join(lines)


def format_eval_summary(summary: EvalSummary) -> str:
  """Formats an `EvalSummary` into a human-readable report."""
  if summary.overall_stats.num_configs == 0:
    return 'No configs evaluated.\n'
  sections = [
      (
          f'Evaluated {summary.overall_stats.num_configs} configs across'
          f' {summary.num_instructions} instructions.\n'
          'Note: Normalized MAPE coefficient < 1 means the model'
          ' overestimates, > 1 means it underestimates.'
      ),
      *(
          _format_stats_section(name, stats)
          for name, stats in summary.stats_by_backend.items()
      ),
      _format_stats_section('Overall', summary.overall_stats),
  ]
  return '\n\n'.join(sections) + '\n'


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f'Too many positional arguments: {argv[1:]}')
  if not _DUMP_DIR.value or not _TARGET_CONFIG.value:
    raise app.UsageError('Both --dump_dir and --target_config are required.')

  summary = evaluate_dump_dir(_DUMP_DIR.value, _TARGET_CONFIG.value)
  print(format_eval_summary(summary), end='')


if __name__ == '__main__':
  app.run(main)
