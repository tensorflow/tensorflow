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
from collections.abc import Mapping, Sequence
import dataclasses
import subprocess
from unittest import mock

from absl import app
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
from google.protobuf import text_format

from xla.core.autotuner import autotuning_pb2
from xla.core.autotuner import backend_config_pb2
from xla.core.autotuner import backends_pb2
from xla.tools.gpu_cost_model_eval import config_estimates_pb2
from xla.tools.gpu_cost_model_eval import model_eval


def _set_backend_config(
    config: backend_config_pb2.BackendConfig,
    block_m: int | None,
    algorithm: int | None,
) -> None:
  if block_m is not None:
    config.triton.block_m = block_m
  elif algorithm is not None:
    config.gemm.algorithm = algorithm


def _profile(
    backend: backends_pb2.Backend,
    run_time_ns: int | None = None,
    *,
    block_m: int | None = None,
    algorithm: int | None = None,
) -> autotuning_pb2.ConfigProfile:
  profile = autotuning_pb2.ConfigProfile()
  profile.config.backend = backend
  _set_backend_config(profile.config.backend_config, block_m, algorithm)
  if run_time_ns is not None:
    profile.run_time.nanos = run_time_ns
  return profile


def _estimate(
    run_time_ns: int | None = None,
    *,
    error: config_estimates_pb2.ConfigEstimate.ErrorStatus | None = None,
    block_m: int | None = None,
    algorithm: int | None = None,
) -> config_estimates_pb2.ConfigEstimate:
  estimate = config_estimates_pb2.ConfigEstimate()
  _set_backend_config(estimate.config, block_m, algorithm)
  if run_time_ns is not None:
    estimate.run_time.nanos = run_time_ns
  elif error is not None:
    estimate.error_status = error
  return estimate


def _profiles(
    profiles_by_fingerprint: Mapping[
        str, Sequence[autotuning_pb2.ConfigProfile]
    ],
    *,
    device: str = '',
) -> autotuning_pb2.AllRawConfigProfiles:
  return autotuning_pb2.AllRawConfigProfiles(
      device=device,
      instruction_profiles=[
          autotuning_pb2.InstructionRawConfigProfiles(
              hlo_fingerprint=fingerprint, config_profiles=config_profiles
          )
          for fingerprint, config_profiles in profiles_by_fingerprint.items()
      ],
  )


def _estimates(
    estimates_by_fingerprint: Mapping[
        str,
        Mapping[
            backends_pb2.Backend, Sequence[config_estimates_pb2.ConfigEstimate]
        ],
    ],
) -> config_estimates_pb2.ConfigEstimates:
  return config_estimates_pb2.ConfigEstimates(
      instructions=[
          config_estimates_pb2.InstructionEstimates(
              hlo_fingerprint=fingerprint,
              backends=[
                  config_estimates_pb2.BackendEstimates(
                      backend=backend, configs=config_estimates
                  )
                  for backend, config_estimates in estimates_by_backend.items()
              ],
          )
          for fingerprint, estimates_by_backend in (
              estimates_by_fingerprint.items()
          )
      ]
  )


class ModelEvalTest(parameterized.TestCase):

  def test_evaluate_estimates_computes_per_backend_and_overall_mape(
      self,
  ) -> None:
    profiles = _profiles({
        'fp1': [
            _profile(backends_pb2.TRITON, 100, block_m=16),
            _profile(backends_pb2.TRITON, 100, block_m=64),
            _profile(backends_pb2.TRITON, 200, block_m=128),
            _profile(backends_pb2.TRITON, 200, block_m=192),
            _profile(backends_pb2.TRITON, 0, block_m=256),
            _profile(backends_pb2.CUBLASLT_FISSION, 200, algorithm=0),
            _profile(backends_pb2.BLOCK_LEVEL_EMITTER, 300),
        ],
        'fp2': [_profile(backends_pb2.TRITON, block_m=32)],
    })
    estimates = _estimates({
        'fp1': {
            backends_pb2.TRITON: [
                _estimate(
                    error=config_estimates_pb2.ConfigEstimate.ERROR_STATUS_UNSUPPORTED,
                    block_m=16,
                ),
                _estimate(150, block_m=64),
                _estimate(300, block_m=128),
                _estimate(
                    error=config_estimates_pb2.ConfigEstimate.ERROR_STATUS_INFINITE,
                    block_m=192,
                ),
                _estimate(50, block_m=256),
                _estimate(100, block_m=512),
            ],
            backends_pb2.CUBLASLT_FISSION: [_estimate(240, algorithm=0)],
        },
        'fp2': {backends_pb2.TRITON: [_estimate(100, block_m=32)]},
    })

    summary = model_eval.evaluate_estimates(profiles, estimates)

    # Weighted by num_success across backends: (50% + 50% + 20%) / 3 = 40%
    # (unweighted mean of 50% and 20% would be 35%).
    self.assertEqual(
        model_eval.format_eval_summary(summary),
        'Evaluated 5 configs across 1 instructions.\n'
        'Note: Normalized MAPE coefficient < 1 means the model overestimates,'
        ' > 1 means it underestimates.\n\n'
        'Metric       CUBLASLT_FISSION     TRITON    Overall\n'
        '-----------  ----------------  ---------  ---------\n'
        'Configs                     1          4          5\n'
        'Success            1 (100.0%)  2 (50.0%)  3 (60.0%)\n'
        'Unsupported          0 (0.0%)  1 (25.0%)  1 (20.0%)\n'
        'Inf                  0 (0.0%)  1 (25.0%)  1 (20.0%)\n'
        '-----------  ----------------  ---------  ---------\n'
        'MAPE                   20.00%     50.00%     40.00%\n'
        'Norm MAPE               0.00%      0.00%      6.67%\n'
        'Norm coeff              0.833      0.667      0.667\n',
    )

  def test_evaluate_estimates_records_failed_status_without_mape(self) -> None:
    profiles = _profiles(
        {'fp1': [_profile(backends_pb2.TRITON, 100, block_m=16)]}
    )
    estimates = _estimates({
        'fp1': {
            backends_pb2.TRITON: [
                _estimate(
                    error=config_estimates_pb2.ConfigEstimate.ERROR_STATUS_FAILED,
                    block_m=16,
                )
            ]
        }
    })

    summary = model_eval.evaluate_estimates(profiles, estimates)

    expected_stats = model_eval.EstimationStats(
        num_success=0,
        num_unsupported=0,
        num_inf=0,
        num_error=1,
        mape_percent=None,
        norm_mape_percent=None,
        norm_mape_coeff=None,
    )
    self.assertEqual(summary.num_instructions, 1)
    self.assertEqual(summary.stats_by_backend['TRITON'], expected_stats)
    self.assertEqual(summary.overall_stats, expected_stats)
    self.assertEqual(
        model_eval.format_eval_summary(summary),
        'Evaluated 1 configs across 1 instructions.\n'
        'Note: Normalized MAPE coefficient < 1 means the model overestimates,'
        ' > 1 means it underestimates.\n\n'
        'Metric          TRITON     Overall\n'
        '----------  ----------  ----------\n'
        'Configs              1           1\n'
        'Error       1 (100.0%)  1 (100.0%)\n'
        '----------  ----------  ----------\n'
        'MAPE               N/A         N/A\n'
        'Norm MAPE          N/A         N/A\n'
        'Norm coeff         N/A         N/A\n',
    )

  def test_evaluate_estimates_empty_returns_zero_configs(self) -> None:
    summary = model_eval.evaluate_estimates(
        autotuning_pb2.AllRawConfigProfiles(),
        config_estimates_pb2.ConfigEstimates(),
    )
    self.assertEqual(summary.num_instructions, 0)
    self.assertEqual(summary.overall_stats.num_configs, 0)
    self.assertEqual(
        model_eval.format_eval_summary(summary),
        'No configs evaluated.\n',
    )

  def test_evaluate_estimates_raises_negative_topk(self) -> None:
    with self.assertRaises(ValueError):
      model_eval.evaluate_estimates(
          autotuning_pb2.AllRawConfigProfiles(),
          config_estimates_pb2.ConfigEstimates(),
          top_k_values=[-1],
      )

  def test_evaluate_dump_dir_runs_estimator_and_merges_appended_logs(
      self,
  ) -> None:
    dump_dir = self.create_tempdir()
    log_file = dump_dir.create_file(
        'autotune_logs.txtpb',
        content=(
            text_format.MessageToString(
                _profiles(
                    {'fp1': [_profile(backends_pb2.TRITON, 100)]},
                    device='test_gpu',
                )
            )
            + text_format.MessageToString(
                _profiles(
                    {'fp2': [_profile(backends_pb2.CUBLASLT_FISSION, 200)]},
                    device='test_gpu',
                )
            )
        ),
    )
    hlo_a = dump_dir.create_file('a.before_config_assignment.txt', content='')
    hlo_b = dump_dir.create_file('b.before_config_assignment.txt', content='')
    dump_dir.create_file('c.after_config_assignment.txt', content='')
    target_config = self.create_tempfile(content='')

    estimates_by_hlo = {
        hlo_a.full_path: _estimates(
            {'fp1': {backends_pb2.TRITON: [_estimate(150)]}}
        ),
        hlo_b.full_path: _estimates({
            'fp1': {backends_pb2.TRITON: [_estimate(110)]},
            'fp2': {backends_pb2.CUBLASLT_FISSION: [_estimate(260)]},
        }),
    }

    def fake_run(
        cmd: Sequence[str], check: bool = False
    ) -> subprocess.CompletedProcess[bytes]:
      del check
      args = dict(arg.split('=', 1) for arg in cmd[1:])
      with open(args['--output'], 'wb') as f:
        f.write(estimates_by_hlo[args['--hlo']].SerializeToString())
      return subprocess.CompletedProcess(cmd, 0)

    with mock.patch.object(
        subprocess, 'run', autospec=True, side_effect=fake_run
    ) as mock_run:
      summary = model_eval.evaluate_dump_dir(
          dump_dir.full_path,
          target_config.full_path,
          estimator_bin='/fake/get_backend_estimates',
      )

    self.assertEqual(mock_run.call_count, 2)
    mock_run.assert_has_calls([
        mock.call(
            [
                '/fake/get_backend_estimates',
                f'--hlo={hlo_a.full_path}',
                f'--autotune_log={log_file.full_path}',
                f'--xla_gpu_target_config_filename={target_config.full_path}',
                mock.ANY,
            ],
            check=True,
        ),
        mock.call(
            [
                '/fake/get_backend_estimates',
                f'--hlo={hlo_b.full_path}',
                f'--autotune_log={log_file.full_path}',
                f'--xla_gpu_target_config_filename={target_config.full_path}',
                mock.ANY,
            ],
            check=True,
        ),
    ])

    self.assertEqual(summary.num_instructions, 2)
    self.assertEqual(summary.overall_stats.num_success, 2)
    # fp1 uses hlo_b's estimate (10%) and fp2 is 30% -> (10% + 30%) / 2 = 20%.
    self.assertAlmostEqual(summary.overall_stats.mape_percent, 20.0)

  def test_evaluate_estimates_normalized_mape_weighted_median_and_zero_estimate(
      self,
  ) -> None:
    profiles = _profiles({
        'fp1': [
            _profile(backends_pb2.TRITON, 1000, block_m=block_m)
            for block_m in (16, 32, 64, 128, 256)
        ]
    })
    estimates = _estimates({
        'fp1': {
            backends_pb2.TRITON: [
                _estimate(800, block_m=16),
                _estimate(0, block_m=32),
                _estimate(200, block_m=64),
                _estimate(500, block_m=128),
                _estimate(400, block_m=256),
            ]
        }
    })

    summary = model_eval.evaluate_estimates(profiles, estimates)

    self.assertAlmostEqual(summary.overall_stats.norm_mape_percent, 48.0)
    self.assertAlmostEqual(summary.overall_stats.norm_mape_coeff, 2.0)

  def test_evaluate_estimates_all_zero_estimates_leaves_normalized_mape_none(
      self,
  ) -> None:
    profiles = _profiles(
        {'fp1': [_profile(backends_pb2.TRITON, 100, block_m=16)]}
    )
    estimates = _estimates(
        {'fp1': {backends_pb2.TRITON: [_estimate(0, block_m=16)]}}
    )

    summary = model_eval.evaluate_estimates(profiles, estimates)

    self.assertEqual(
        summary.overall_stats,
        model_eval.EstimationStats(
            num_success=1,
            num_unsupported=0,
            num_inf=0,
            num_error=0,
            mape_percent=100.0,
            norm_mape_percent=None,
            norm_mape_coeff=None,
        ),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='ordering_and_log_ties',
          # fp1: est=10 beats earlier log_index (est=20); tied est=20 keeps log
          # order [200, 400, 100]. fp2: estimates reverse enum order vs. log.
          profiles=_profiles({
              'fp1': [
                  _profile(backends_pb2.TRITON, 400, block_m=2),
                  _profile(backends_pb2.TRITON, 200, block_m=1),
                  _profile(backends_pb2.TRITON, 100, block_m=3),
              ],
              'fp2': [
                  _profile(backends_pb2.CUDNN_FISSION, 200),
                  _profile(backends_pb2.CUBLASLT_FISSION, 100),
              ],
          }),
          estimates=_estimates({
              'fp1': {
                  backends_pb2.TRITON: [
                      _estimate(20, block_m=2),
                      _estimate(10, block_m=1),
                      _estimate(20, block_m=3),
                  ],
              },
              'fp2': {
                  backends_pb2.CUBLASLT_FISSION: [_estimate(50)],
                  backends_pb2.CUDNN_FISSION: [_estimate(50)],
              },
          }),
          top_k_values=(1, 2, 5),
          expected_triton={1: 0.5, 2: 0.5, 5: 1.0},
          expected_overall={1: 0.5, 2: 0.75, 5: 1.0},
      ),
      dict(
          testcase_name='unestimated_baseline',
          # TRITON vs. fastest TRITON (100ns UNSUPPORTED); Overall vs. 50ns
          # BLOCK_LEVEL_EMITTER.
          profiles=_profiles({
              'fp1': [
                  _profile(backends_pb2.TRITON, 100, block_m=1),
                  _profile(backends_pb2.TRITON, 200, block_m=2),
                  _profile(backends_pb2.BLOCK_LEVEL_EMITTER, 50),
              ],
          }),
          estimates=_estimates({
              'fp1': {
                  backends_pb2.TRITON: [
                      _estimate(
                          error=config_estimates_pb2.ConfigEstimate.ERROR_STATUS_UNSUPPORTED,
                          block_m=1,
                      ),
                      _estimate(150, block_m=2),
                  ],
              },
          }),
          top_k_values=(1, 5),
          expected_triton={1: 0.5, 5: 0.5},
          expected_overall={1: 0.25, 5: 0.25},
      ),
  )
  def test_evaluate_estimates_top_k(
      self,
      profiles: autotuning_pb2.AllRawConfigProfiles,
      estimates: config_estimates_pb2.ConfigEstimates,
      top_k_values: Sequence[int],
      expected_triton: Mapping[int, float],
      expected_overall: Mapping[int, float],
  ) -> None:
    summary = model_eval.evaluate_estimates(
        profiles, estimates, top_k_values=top_k_values
    )

    self.assertEqual(
        summary.stats_by_backend['TRITON'].top_k_efficiencies, expected_triton
    )
    self.assertEqual(summary.overall_stats.top_k_efficiencies, expected_overall)

  @parameterized.named_parameters(
      dict(
          testcase_name='three_decimals',
          precision=3,
          expected='Top-2 eff                N/A       0.750      0.750\n',
      ),
      dict(
          testcase_name='two_decimals',
          precision=2,
          expected='Top-2 eff                N/A        0.75       0.75\n',
      ),
  )
  def test_format_eval_summary_top_k(
      self, precision: int, expected: str
  ) -> None:
    failed_stats = model_eval.EstimationStats(
        num_success=0,
        num_unsupported=0,
        num_inf=0,
        num_error=1,
        mape_percent=None,
        norm_mape_percent=None,
        norm_mape_coeff=None,
    )
    triton_stats = model_eval.EstimationStats(
        num_success=1,
        num_unsupported=0,
        num_inf=0,
        num_error=0,
        mape_percent=0.0,
        norm_mape_percent=0.0,
        norm_mape_coeff=1.0,
        top_k_efficiencies={2: 0.75},
    )
    overall_stats = dataclasses.replace(triton_stats, num_error=1)
    summary = model_eval.EvalSummary(
        1,
        overall_stats,
        {'CUBLASLT_FISSION': failed_stats, 'TRITON': triton_stats},
    )

    self.assertIn(
        expected,
        model_eval.format_eval_summary(summary, top_k_precision=precision),
    )
    self.assertNotIn('Top-2 eff', model_eval.format_eval_summary(summary))

  @parameterized.named_parameters(
      dict(
          testcase_name='non_positive',
          raw_values=['1', '0'],
          error_regex='must be >= 1',
      ),
      dict(
          testcase_name='non_integer',
          raw_values=['abc'],
          error_regex='Invalid',
      ),
  )
  def test_main_rejects_invalid_print_top_k_efficiency(
      self, raw_values: Sequence[str], error_regex: str
  ) -> None:
    with flagsaver.flagsaver(
        dump_dir='/fake/dump',
        target_config='/fake/target.txtpb',
        print_top_k_efficiency=raw_values,
    ):
      with self.assertRaisesRegex(app.UsageError, error_regex):
        model_eval.main(['model_eval'])

  def test_main_passes_parsed_top_k_flags(self) -> None:
    with (
        flagsaver.flagsaver(
            dump_dir='/fake/dump',
            target_config='/fake/target.txtpb',
            print_top_k_efficiency=['10', '1', '5', '5'],
            top_k_precision=2,
        ),
        mock.patch.object(
            model_eval, 'evaluate_dump_dir', autospec=True
        ) as mock_eval,
        mock.patch.object(
            model_eval, 'format_eval_summary', autospec=True, return_value=''
        ) as mock_format,
    ):
      model_eval.main(['model_eval'])

    mock_eval.assert_called_once_with(
        '/fake/dump', '/fake/target.txtpb', top_k_values=(1, 5, 10)
    )
    mock_format.assert_called_once_with(
        mock_eval.return_value, top_k_precision=2
    )


if __name__ == '__main__':
  absltest.main()
