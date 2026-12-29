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
from collections.abc import Iterable, Mapping, Sequence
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

from xla.core.autotuner import autotuning_pb2
from xla.core.autotuner import backends_pb2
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
_PRINT_TOP_K_EFFICIENCY = flags.DEFINE_list(
    'print_top_k_efficiency',
    ['1', '5', '10'],
    'Comma-separated list of positive k values for which to print top-k '
    'efficiency vs. the best autotuned config. Pass an empty value to disable.',
)
_TOP_K_PRECISION = flags.DEFINE_integer(
    'top_k_precision',
    3,
    'Precision (number of decimal places) for top-k efficiency stats.',
    lower_bound=0,
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _MeasuredConfig:
  """Measured runtime and autotuner log position for one profiled config.

  Attributes:
    measured_ns: Positive measured runtime in nanoseconds.
    profile_index: Position in the instruction's autotuner log, used to break
      ties between equal estimates the same way `ConfigAssigner` does.
  """

  measured_ns: int
  profile_index: int


@dataclasses.dataclass(frozen=True, kw_only=True)
class _EstimatedMeasuredConfig:
  """Estimated and measured runtime for one profiled config.

  Attributes:
    estimated_ns: Model-estimated runtime in nanoseconds.
    profile_index: Position in the instruction's autotuner log.
    measured_ns: Positive measured runtime in nanoseconds.
  """

  estimated_ns: int
  profile_index: int
  measured_ns: int


# Keyed by backend, then deterministically serialized `BackendConfig` bytes.
_MeasuredConfigsByBackend: TypeAlias = Mapping[
    backends_pb2.Backend, Mapping[bytes, _MeasuredConfig]
]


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
    top_k_efficiencies: Mapping from k to average top-k efficiency across
      instructions with at least one valid estimate, measured against the
      fastest profiled config in the same backend (or across all backends for
      overall), including unestimated configs.
  """

  num_success: int
  num_unsupported: int
  num_inf: int
  num_error: int
  mape_percent: float | None
  norm_mape_percent: float | None
  norm_mape_coeff: float | None
  top_k_efficiencies: Mapping[int, float] = dataclasses.field(
      default_factory=dict
  )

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


def _parse_top_k_values(raw_values: Sequence[str]) -> tuple[int, ...]:
  """Parses and deduplicates positive integer k values from flag entries."""
  try:
    top_k_values = tuple(sorted({int(raw_value) for raw_value in raw_values}))
  except ValueError as err:
    raise app.UsageError(
        f'Invalid --print_top_k_efficiency value: {err}'
    ) from err
  if top_k_values and top_k_values[0] < 1:
    raise app.UsageError(
        f'--print_top_k_efficiency values must be >= 1, got: {top_k_values[0]}'
    )
  return top_k_values


@dataclasses.dataclass
class _StatsAccumulator:
  """Mutable accumulator for estimation counts, ratios, and top-k stats.

  Attributes:
    num_unsupported: Count of configs rejected as unsupported.
    num_inf: Count of configs with a non-finite runtime estimate.
    num_error: Count of configs that failed estimation.
    ratios: Estimate-to-measured runtime ratios for successful configs.
    top_k_efficiencies_by_k: Per-instruction top-k efficiencies keyed by k.
  """

  num_unsupported: int = 0
  num_inf: int = 0
  num_error: int = 0
  ratios: list[float] = dataclasses.field(default_factory=list)
  top_k_efficiencies_by_k: collections.defaultdict[int, list[float]] = (
      dataclasses.field(default_factory=lambda: collections.defaultdict(list))
  )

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

  def record_top_k(
      self,
      estimated_configs: Sequence[_EstimatedMeasuredConfig],
      fastest_measured_ns: int,
      top_k_values: Sequence[int],
  ) -> None:
    """Records one instruction's top-k efficiency vs. `fastest_measured_ns`."""
    # Match ConfigAssigner::GetEstimatedConfigs: sort by estimated runtime, then
    # backend and GetSupportedConfigs order (preserved in profile_index).
    ranked_configs = sorted(
        estimated_configs,
        key=lambda config: (config.estimated_ns, config.profile_index),
    )
    for k in top_k_values:
      fastest_top_k_ns = min(
          config.measured_ns for config in ranked_configs[:k]
      )
      self.top_k_efficiencies_by_k[k].append(
          fastest_measured_ns / fastest_top_k_ns
      )

  def to_stats(self) -> EstimationStats:
    """Computes aggregated `EstimationStats` from recorded stats."""
    mape_percent = (
        statistics.mean(abs(ratio - 1.0) * 100.0 for ratio in self.ratios)
        if self.ratios
        else None
    )
    norm_mape_percent, norm_mape_coeff = _calculate_normalized_mape(self.ratios)
    top_k_efficiencies = {
        k: statistics.mean(efficiencies)
        for k, efficiencies in sorted(self.top_k_efficiencies_by_k.items())
    }
    return EstimationStats(
        num_success=len(self.ratios),
        num_unsupported=self.num_unsupported,
        num_inf=self.num_inf,
        num_error=self.num_error,
        mape_percent=mape_percent,
        norm_mape_percent=norm_mape_percent,
        norm_mape_coeff=norm_mape_coeff,
        top_k_efficiencies=top_k_efficiencies,
    )


def evaluate_dump_dir(
    dump_dir: str,
    target_config_path: str,
    estimator_bin: str | None = None,
    top_k_values: Sequence[int] | None = None,
) -> EvalSummary:
  """Runs the estimation on the dump and returns the stats.

  Args:
    dump_dir: Path to the autotuner dump directory.
    target_config_path: Path to the GPU target config textproto.
    estimator_bin: Optional path to the `get_backend_estimates` binary. If None,
      uses the binary next to this module.
    top_k_values: Positive k values for which to compute top-k efficiency. If
      None or empty, top-k efficiency is not computed.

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
      top_k_values=top_k_values,
  )


def _index_measured_profiles(
    profiles: autotuning_pb2.AllRawConfigProfiles,
) -> Mapping[str, _MeasuredConfigsByBackend]:
  """Returns positive measured configs by fingerprint, backend, and key."""
  records_by_fingerprint = {
      record.hlo_fingerprint: record for record in profiles.instruction_profiles
  }
  measured_configs_by_fingerprint: dict[
      str, dict[backends_pb2.Backend, dict[bytes, _MeasuredConfig]]
  ] = {}
  for fingerprint, record in records_by_fingerprint.items():
    for profile_index, profile in enumerate(record.config_profiles):
      if not profile.HasField('run_time'):
        continue
      measured_ns = profile.run_time.ToNanoseconds()
      if measured_ns <= 0:
        continue
      config_key = profile.config.backend_config.SerializeToString(
          deterministic=True
      )
      measured_configs_by_backend = measured_configs_by_fingerprint.setdefault(
          fingerprint, {}
      )
      measured_configs_by_key = measured_configs_by_backend.setdefault(
          profile.config.backend, {}
      )
      measured_configs_by_key[config_key] = _MeasuredConfig(
          measured_ns=measured_ns,
          profile_index=profile_index,
      )
  return measured_configs_by_fingerprint


def _fastest_measured_ns(
    measured_configs_by_key: Mapping[bytes, _MeasuredConfig],
) -> int:
  """Returns the smallest measured runtime among profiled configs."""
  return min(
      measured_config.measured_ns
      for measured_config in measured_configs_by_key.values()
  )


def _accumulate_backend_estimates(
    config_estimates: Sequence[config_estimates_pb2.ConfigEstimate],
    measured_configs_by_key: Mapping[bytes, _MeasuredConfig],
    backend_accumulator: _StatsAccumulator,
    overall_accumulator: _StatsAccumulator,
    collect_estimated_configs: bool,
) -> tuple[bool, Sequence[_EstimatedMeasuredConfig]]:
  """Records matched estimates for one backend of one instruction."""
  any_evaluated = False
  estimated_configs: list[_EstimatedMeasuredConfig] = []
  for config_estimate in config_estimates:
    config_key = config_estimate.config.SerializeToString(deterministic=True)
    measured_config = measured_configs_by_key.get(config_key)
    if measured_config is None:
      continue
    backend_accumulator.record(config_estimate, measured_config.measured_ns)
    overall_accumulator.record(config_estimate, measured_config.measured_ns)
    if collect_estimated_configs and config_estimate.HasField('run_time'):
      estimated_configs.append(
          _EstimatedMeasuredConfig(
              estimated_ns=config_estimate.run_time.ToNanoseconds(),
              profile_index=measured_config.profile_index,
              measured_ns=measured_config.measured_ns,
          )
      )
    any_evaluated = True
  return any_evaluated, estimated_configs


def _accumulate_instruction(
    instruction_estimates: config_estimates_pb2.InstructionEstimates,
    measured_configs_by_backend: _MeasuredConfigsByBackend,
    accumulators_by_backend: collections.defaultdict[str, _StatsAccumulator],
    overall_accumulator: _StatsAccumulator,
    top_k_values: Sequence[int] | None,
) -> bool:
  """Accumulates estimates for one instruction; returns whether any matched."""
  any_evaluated = False
  estimated_instruction_configs: list[_EstimatedMeasuredConfig] = []
  for backend_estimates in instruction_estimates.backends:
    measured_configs_by_key = measured_configs_by_backend.get(
        backend_estimates.backend
    )
    if not measured_configs_by_key:
      continue
    backend_name = backends_pb2.Backend.Name(backend_estimates.backend)
    backend_accumulator = accumulators_by_backend[backend_name]
    backend_matched, estimated_backend_configs = _accumulate_backend_estimates(
        backend_estimates.configs,
        measured_configs_by_key,
        backend_accumulator,
        overall_accumulator,
        collect_estimated_configs=bool(top_k_values),
    )
    any_evaluated = any_evaluated or backend_matched
    if top_k_values and estimated_backend_configs:
      fastest_backend_ns = _fastest_measured_ns(measured_configs_by_key)
      backend_accumulator.record_top_k(
          estimated_backend_configs, fastest_backend_ns, top_k_values
      )
      estimated_instruction_configs.extend(estimated_backend_configs)

  if top_k_values and estimated_instruction_configs:
    fastest_instruction_ns = min(
        _fastest_measured_ns(measured_configs_by_key)
        for measured_configs_by_key in measured_configs_by_backend.values()
    )
    overall_accumulator.record_top_k(
        estimated_instruction_configs, fastest_instruction_ns, top_k_values
    )
  return any_evaluated


def evaluate_estimates(
    profiles: autotuning_pb2.AllRawConfigProfiles,
    estimates: config_estimates_pb2.ConfigEstimates,
    top_k_values: Sequence[int] | None = None,
) -> EvalSummary:
  """Computes stats from logs and estimates (None/empty skips top-k)."""
  if top_k_values and any(k < 1 for k in top_k_values):
    raise ValueError('Expected top-k >=1')

  measured_configs_by_fingerprint = _index_measured_profiles(profiles)
  accumulators_by_backend: collections.defaultdict[str, _StatsAccumulator] = (
      collections.defaultdict(_StatsAccumulator)
  )
  overall_accumulator = _StatsAccumulator()
  num_instructions = 0
  for instruction_estimates in estimates.instructions:
    measured_configs_by_backend = measured_configs_by_fingerprint.get(
        instruction_estimates.hlo_fingerprint
    )
    if not measured_configs_by_backend:
      continue
    if _accumulate_instruction(
        instruction_estimates,
        measured_configs_by_backend,
        accumulators_by_backend,
        overall_accumulator,
        top_k_values,
    ):
      num_instructions += 1
  return EvalSummary(
      num_instructions=num_instructions,
      overall_stats=overall_accumulator.to_stats(),
      stats_by_backend={
          backend_name: accumulator.to_stats()
          for backend_name, accumulator in sorted(
              accumulators_by_backend.items()
          )
      },
  )


def _format_count_with_percent(count: int, total: int) -> str:
  """Formats a status count alongside its share of `total`."""
  # A backend column can have 0 configs if none of its estimates matched.
  percent = 100.0 * count / total if total else 0.0
  return f'{count} ({percent:.1f}%)'


def _format_metric_row(
    label: str,
    values: Iterable[float | None],
    precision: int,
    suffix: str = '',
) -> list[str]:
  """Formats a metric row with fixed-precision values or 'N/A'."""
  return [
      label,
      *(
          'N/A' if value is None else f'{value:.{precision}f}{suffix}'
          for value in values
      ),
  ]


def _format_table(rows: Sequence[Sequence[str] | None]) -> str:
  """Formats rows with column 0 left-aligned and `None` as a divider."""
  data_rows = (row for row in rows if row is not None)
  column_widths = [
      max(len(cell) for cell in column)
      for column in zip(*data_rows, strict=True)
  ]
  divider = '  '.join('-' * width for width in column_widths)
  lines = []
  for row in rows:
    if row is None:
      lines.append(divider)
    else:
      lines.append(
          '  '.join(
              cell.ljust(width) if index == 0 else cell.rjust(width)
              for index, (cell, width) in enumerate(zip(row, column_widths))
          )
      )
  return '\n'.join(lines)


def format_eval_summary(
    summary: EvalSummary,
    top_k_precision: int | None = None,
) -> str:
  """Formats an `EvalSummary`; omits top-k if `top_k_precision` is None."""
  overall_stats = summary.overall_stats
  if overall_stats.num_configs == 0:
    return 'No configs evaluated.\n'

  column_stats = [*summary.stats_by_backend.values(), overall_stats]
  rows: list[list[str] | None] = [
      ['Metric', *summary.stats_by_backend, 'Overall'],
      None,
      ['Configs', *(str(stats.num_configs) for stats in column_stats)],
  ]
  for label, counts in (
      ('Success', [stats.num_success for stats in column_stats]),
      ('Unsupported', [stats.num_unsupported for stats in column_stats]),
      ('Inf', [stats.num_inf for stats in column_stats]),
      ('Error', [stats.num_error for stats in column_stats]),
  ):
    if any(counts):
      rows.append([
          label,
          *(
              _format_count_with_percent(count, stats.num_configs)
              for count, stats in zip(counts, column_stats, strict=True)
          ),
      ])

  rows.extend([
      None,
      _format_metric_row(
          'MAPE', (stats.mape_percent for stats in column_stats), 2, '%'
      ),
      _format_metric_row(
          'Norm MAPE',
          (stats.norm_mape_percent for stats in column_stats),
          2,
          '%',
      ),
      _format_metric_row(
          'Norm coeff', (stats.norm_mape_coeff for stats in column_stats), 3
      ),
  ])
  if top_k_precision is not None:
    rows.extend(
        _format_metric_row(
            f'Top-{k} eff',
            (stats.top_k_efficiencies.get(k) for stats in column_stats),
            top_k_precision,
        )
        for k in sorted(overall_stats.top_k_efficiencies)
    )

  return (
      f'Evaluated {overall_stats.num_configs} configs across'
      f' {summary.num_instructions} instructions.\n'
      'Note: Normalized MAPE coefficient < 1 means the model overestimates,'
      ' > 1 means it underestimates.\n\n'
      f'{_format_table(rows)}\n'
  )


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f'Too many positional arguments: {argv[1:]}')
  if not _DUMP_DIR.value or not _TARGET_CONFIG.value:
    raise app.UsageError('Both --dump_dir and --target_config are required.')

  top_k_values = _parse_top_k_values(_PRINT_TOP_K_EFFICIENCY.value)
  summary = evaluate_dump_dir(
      _DUMP_DIR.value, _TARGET_CONFIG.value, top_k_values=top_k_values
  )
  print(
      format_eval_summary(summary, top_k_precision=_TOP_K_PRECISION.value),
      end='',
  )


if __name__ == '__main__':
  app.run(main)
