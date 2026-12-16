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
from collections.abc import Sequence
import subprocess
from unittest import mock

from absl.testing import absltest
from google.protobuf import text_format

from xla.backends.core.autotuner import autotuning_pb2
from xla.tools.gpu_cost_model_eval import config_estimates_pb2
from xla.tools.gpu_cost_model_eval import model_eval


class ModelEvalTest(absltest.TestCase):

  def test_evaluate_estimates_computes_per_backend_and_overall_mape(
      self,
  ) -> None:
    profiles = text_format.Parse(
        """
        instruction_profiles {
          hlo_fingerprint: "fp1"
          config_profiles {
            config {
              backend: TRITON
              backend_config { triton { block_m: 16 } }
            }
            run_time { nanos: 100 }
          }
          config_profiles {
            config {
              backend: TRITON
              backend_config { triton { block_m: 64 } }
            }
            run_time { nanos: 100 }
          }
          config_profiles {
            config {
              backend: TRITON
              backend_config { triton { block_m: 128 } }
            }
            run_time { nanos: 200 }
          }
          config_profiles {
            config {
              backend: TRITON
              backend_config { triton { block_m: 192 } }
            }
            run_time { nanos: 200 }
          }
          config_profiles {
            config {
              backend: TRITON
              backend_config { triton { block_m: 256 } }
            }
            run_time { nanos: 0 }
          }
          config_profiles {
            config {
              backend: CUBLASLT_FISSION
              backend_config { gemm { algorithm: 0 } }
            }
            run_time { nanos: 200 }
          }
          config_profiles {
            config {
              backend: BLOCK_LEVEL_EMITTER
              backend_config { block_level {} }
            }
            run_time { nanos: 300 }
          }
        }
        instruction_profiles {
          hlo_fingerprint: "fp2"
          config_profiles {
            config {
              backend: TRITON
              backend_config { triton { block_m: 32 } }
            }
          }
        }
        """,
        autotuning_pb2.AllRawConfigProfiles(),
    )
    estimates = text_format.Parse(
        """
        instructions {
          hlo_fingerprint: "fp1"
          instruction_name: "fusion1"
          backends {
            backend: TRITON
            configs {
              config { triton { block_m: 16 } }
              error_status: ERROR_STATUS_UNSUPPORTED
            }
            configs {
              config { triton { block_m: 64 } }
              run_time { nanos: 150 }
            }
            configs {
              config { triton { block_m: 128 } }
              run_time { nanos: 300 }
            }
            configs {
              config { triton { block_m: 192 } }
              error_status: ERROR_STATUS_INFINITE
            }
            configs {
              config { triton { block_m: 256 } }
              run_time { nanos: 50 }
            }
            configs {
              config { triton { block_m: 512 } }
              run_time { nanos: 100 }
            }
          }
          backends {
            backend: CUBLASLT_FISSION
            configs {
              config { gemm { algorithm: 0 } }
              run_time { nanos: 240 }
            }
          }
        }
        instructions {
          hlo_fingerprint: "fp2"
          instruction_name: "fusion2"
          backends {
            backend: TRITON
            configs {
              config { triton { block_m: 32 } }
              run_time { nanos: 100 }
            }
          }
        }
        """,
        config_estimates_pb2.ConfigEstimates(),
    )

    summary = model_eval.evaluate_estimates(profiles, estimates)

    # Weighted by num_success across backends: (50% + 50% + 20%) / 3 = 40%
    # (unweighted mean of 50% and 20% would be 35%).
    self.assertEqual(
        model_eval.format_eval_summary(summary),
        'Evaluated 5 configs across 1 instructions.\n'
        'Note: Normalized MAPE coefficient < 1 means the model overestimates,'
        ' > 1 means it underestimates.\n\n'
        'CUBLASLT_FISSION:\n'
        '1 configs:\n'
        '  1 (100.0%) success\n'
        'Metrics:\n'
        '  MAPE: 20.00%\n'
        '  Normalized MAPE: 0.00% (coefficient: 0.833)\n\n'
        'TRITON:\n'
        '4 configs:\n'
        '  2 (50.0%) success\n'
        '  1 (25.0%) unsupported\n'
        '  1 (25.0%) inf\n'
        'Metrics:\n'
        '  MAPE: 50.00%\n'
        '  Normalized MAPE: 0.00% (coefficient: 0.667)\n\n'
        'Overall:\n'
        '5 configs:\n'
        '  3 (60.0%) success\n'
        '  1 (20.0%) unsupported\n'
        '  1 (20.0%) inf\n'
        'Metrics:\n'
        '  MAPE: 40.00%\n'
        '  Normalized MAPE: 6.67% (coefficient: 0.667)\n',
    )

  def test_evaluate_estimates_records_failed_status_without_mape(self) -> None:
    profiles = text_format.Parse(
        """
        instruction_profiles {
          hlo_fingerprint: "fp1"
          config_profiles {
            config {
              backend: TRITON
              backend_config { triton { block_m: 16 } }
            }
            run_time { nanos: 100 }
          }
        }
        """,
        autotuning_pb2.AllRawConfigProfiles(),
    )
    estimates = text_format.Parse(
        """
        instructions {
          hlo_fingerprint: "fp1"
          backends {
            backend: TRITON
            configs {
              config { triton { block_m: 16 } }
              error_status: ERROR_STATUS_FAILED
            }
          }
        }
        """,
        config_estimates_pb2.ConfigEstimates(),
    )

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
        'TRITON:\n'
        '1 configs:\n'
        '  1 (100.0%) error\n'
        'Metrics:\n'
        '  MAPE: N/A\n'
        '  Normalized MAPE: N/A\n\n'
        'Overall:\n'
        '1 configs:\n'
        '  1 (100.0%) error\n'
        'Metrics:\n'
        '  MAPE: N/A\n'
        '  Normalized MAPE: N/A\n',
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

  def test_evaluate_dump_dir_runs_estimator_and_merges_appended_logs(
      self,
  ) -> None:
    dump_dir = self.create_tempdir()
    log_file = dump_dir.create_file(
        'autotune_logs.txtpb',
        content="""
        device: "test_gpu"
        instruction_profiles {
          hlo_fingerprint: "fp1"
          config_profiles {
            config { backend: TRITON }
            run_time { nanos: 100 }
          }
        }
        device: "test_gpu"
        instruction_profiles {
          hlo_fingerprint: "fp2"
          config_profiles {
            config { backend: CUBLASLT_FISSION }
            run_time { nanos: 200 }
          }
        }
        """,
    )
    hlo_a = dump_dir.create_file('a.before_config_assignment.txt', content='')
    hlo_b = dump_dir.create_file('b.before_config_assignment.txt', content='')
    dump_dir.create_file('c.after_config_assignment.txt', content='')
    target_config = self.create_tempfile(content='')

    estimates_by_hlo = {
        hlo_a.full_path: (
            """
            instructions {
              hlo_fingerprint: "fp1"
              backends {
                backend: TRITON
                configs { run_time { nanos: 150 } }
              }
            }
        """
        ),
        hlo_b.full_path: (
            """
            instructions {
              hlo_fingerprint: "fp1"
              backends {
                backend: TRITON
                configs { run_time { nanos: 110 } }
              }
            }
            instructions {
              hlo_fingerprint: "fp2"
              backends {
                backend: CUBLASLT_FISSION
                configs { run_time { nanos: 260 } }
              }
            }
        """
        ),
    }

    def fake_run(
        cmd: Sequence[str], check: bool = False
    ) -> subprocess.CompletedProcess[bytes]:
      del check
      args = dict(arg.split('=', 1) for arg in cmd[1:])
      est = text_format.Parse(
          estimates_by_hlo[args['--hlo']],
          config_estimates_pb2.ConfigEstimates(),
      )
      with open(args['--output'], 'wb') as f:
        f.write(est.SerializeToString())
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
    profiles = text_format.Parse(
        """
        instruction_profiles {
          hlo_fingerprint: "fp1"
          config_profiles {
            config { backend: TRITON backend_config { triton { block_m: 16 } } }
            run_time { nanos: 1000 }
          }
          config_profiles {
            config { backend: TRITON backend_config { triton { block_m: 32 } } }
            run_time { nanos: 1000 }
          }
          config_profiles {
            config { backend: TRITON backend_config { triton { block_m: 64 } } }
            run_time { nanos: 1000 }
          }
          config_profiles {
            config {
              backend: TRITON
              backend_config { triton { block_m: 128 } }
            }
            run_time { nanos: 1000 }
          }
          config_profiles {
            config {
              backend: TRITON
              backend_config { triton { block_m: 256 } }
            }
            run_time { nanos: 1000 }
          }
        }
        """,
        autotuning_pb2.AllRawConfigProfiles(),
    )
    estimates = text_format.Parse(
        """
        instructions {
          hlo_fingerprint: "fp1"
          backends {
            backend: TRITON
            configs {
              config { triton { block_m: 16 } }
              run_time { nanos: 800 }
            }
            configs {
              config { triton { block_m: 32 } }
              run_time { nanos: 0 }
            }
            configs {
              config { triton { block_m: 64 } }
              run_time { nanos: 200 }
            }
            configs {
              config { triton { block_m: 128 } }
              run_time { nanos: 500 }
            }
            configs {
              config { triton { block_m: 256 } }
              run_time { nanos: 400 }
            }
          }
        }
        """,
        config_estimates_pb2.ConfigEstimates(),
    )

    summary = model_eval.evaluate_estimates(profiles, estimates)

    self.assertAlmostEqual(summary.overall_stats.norm_mape_percent, 48.0)
    self.assertAlmostEqual(summary.overall_stats.norm_mape_coeff, 2.0)

  def test_evaluate_estimates_all_zero_estimates_leaves_normalized_mape_none(
      self,
  ) -> None:
    profiles = text_format.Parse(
        """
        instruction_profiles {
          hlo_fingerprint: "fp1"
          config_profiles {
            config { backend: TRITON backend_config { triton { block_m: 16 } } }
            run_time { nanos: 100 }
          }
        }
        """,
        autotuning_pb2.AllRawConfigProfiles(),
    )
    estimates = text_format.Parse(
        """
        instructions {
          hlo_fingerprint: "fp1"
          backends {
            backend: TRITON
            configs {
              config { triton { block_m: 16 } }
              run_time { nanos: 0 }
            }
          }
        }
        """,
        config_estimates_pb2.ConfigEstimates(),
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


if __name__ == '__main__':
  absltest.main()
