# Copyright 2025 The OpenXLA Authors. All Rights Reserved.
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
# ============================================================================
"""Tests for json_to_tensorboard.py."""

import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from unittest import mock

from tensorboardX.proto import event_pb2

from xla.tools.benchmarks import json_to_tensorboard


def _read_scalar_events(log_dir):
  """Reads scalar events grouped by tag from TensorBoard event files."""
  scalars = {}
  event_files = sorted(
      os.path.join(log_dir, name)
      for name in os.listdir(log_dir)
      if ".tfevents." in name
  )
  for event_file in event_files:
    with open(event_file, "rb") as f:
      while True:
        length_bytes = f.read(8)
        if not length_bytes:
          break
        if len(length_bytes) != 8:
          raise ValueError(f"Truncated TFRecord header in {event_file}")
        length = struct.unpack("<Q", length_bytes)[0]
        if len(f.read(4)) != 4:
          raise ValueError(f"Truncated TFRecord length CRC in {event_file}")
        payload = f.read(length)
        if len(payload) != length:
          raise ValueError(f"Truncated TFRecord payload in {event_file}")
        if len(f.read(4)) != 4:
          raise ValueError(f"Truncated TFRecord payload CRC in {event_file}")
        event = event_pb2.Event.FromString(payload)
        if event.HasField("summary"):
          for value in event.summary.value:
            scalars.setdefault(value.tag, []).append(
                (event.step, value.simple_value)
            )
  return scalars


class TestJsonToTensorBoard(unittest.TestCase):
  """Tests parsing of results.json and conversion to TensorBoard events."""

  def setUp(self):
    super().setUp()
    self.temp_dir = tempfile.TemporaryDirectory()
    self.addCleanup(self.temp_dir.cleanup)
    self.gpu_json_path = os.path.join(self.temp_dir.name, "gpu_results.json")
    self.cpu_json_path = os.path.join(self.temp_dir.name, "cpu_results.json")
    self.output_dir = os.path.join(self.temp_dir.name, "test_tb_output")

    self.gpu_data = {
        "metrics": {
            "GPU_DEVICE_TIME": {"value": 10.5, "unit": "ms"},
            "GPU_DEVICE_MEMCPY_TIME": {"value": 1.2, "unit": "ms"},
            "PEAK_GPU_MEMORY": {"value": 4.5, "unit": "GB"},
        }
    }
    self.cpu_data = {
        "metrics": {
            "WALL_TIME": {"value": 100.0, "unit": "ms"},
            "CPU_TIME": {"value": 85.0, "unit": "ms"},
        }
    }

    with open(self.gpu_json_path, "w") as f:
      json.dump(self.gpu_data, f)
    with open(self.cpu_json_path, "w") as f:
      json.dump(self.cpu_data, f)

    self.enterContext(
        mock.patch.dict(
            os.environ, {"TENSORBOARD_OUTPUT_DIR": self.output_dir}
        )
    )

  def run_script(self, json_path, step):
    """Helper to run the json_to_tensorboard script with specific arguments."""
    test_args = ["prog", "--results-json", json_path, "--step", str(step)]
    original_argv = sys.argv
    try:
      sys.argv = test_args
      json_to_tensorboard.main()
    finally:
      sys.argv = original_argv

  def test_gpu_metrics(self):
    """Verifies that GPU metrics are correctly converted to TensorBoard."""
    test_step = 10
    self.run_script(self.gpu_json_path, test_step)

    self.assertTrue(os.path.exists(self.output_dir))
    scalars = _read_scalar_events(self.output_dir)

    expected_tags = [
        "GPU_DEVICE_TIME",
        "GPU_DEVICE_MEMCPY_TIME",
        "PEAK_GPU_MEMORY",
    ]
    for tag in expected_tags:
      self.assertIn(tag, scalars)
      events = scalars[tag]
      self.assertEqual(len(events), 1)
      step, value = events[0]
      self.assertEqual(step, test_step)
      self.assertAlmostEqual(
          value, self.gpu_data["metrics"][tag]["value"], places=5
      )

  def test_cpu_metrics(self):
    """Verifies that CPU metrics are correctly converted to TensorBoard."""
    test_step = 20
    self.run_script(self.cpu_json_path, test_step)

    self.assertTrue(os.path.exists(self.output_dir))
    scalars = _read_scalar_events(self.output_dir)

    expected_tags = ["WALL_TIME", "CPU_TIME"]
    for tag in expected_tags:
      self.assertIn(tag, scalars)
      events = scalars[tag]
      self.assertEqual(len(events), 1)
      step, value = events[0]
      self.assertEqual(step, test_step)
      self.assertAlmostEqual(
          value, self.cpu_data["metrics"][tag]["value"], places=5
      )

  def test_skipped_metrics_not_counted_as_written(self):
    """Verifies that skipped metrics are not included in the written count."""
    mixed_data = {
        "metrics": {
            "latency": {"value": 2.5},
            "missing": {},
            "unit": {"value": "n/a"},
        }
    }

    with open(self.gpu_json_path, "w") as f:
      json.dump(mixed_data, f)

    output = io.StringIO()
    test_step = 30
    with contextlib.redirect_stdout(output):
      self.run_script(self.gpu_json_path, test_step)

    self.assertIn(
        "Successfully wrote 1 metrics to TensorBoard.", output.getvalue()
    )

  def test_preserves_verbatim_metric_tag(self):
    """Verifies that tags with spaces and punctuation are not sanitized."""
    tag = "GPU Device Time (ms)"
    with open(self.gpu_json_path, "w") as f:
      json.dump({"metrics": {tag: {"value": 3.5}}}, f)

    self.run_script(self.gpu_json_path, step=40)

    scalars = _read_scalar_events(self.output_dir)
    self.assertIn(tag, scalars)
    self.assertEqual(scalars[tag][0][0], 40)
    self.assertAlmostEqual(scalars[tag][0][1], 3.5, places=5)

  def test_multiple_runs_do_not_overwrite_event_file(self):
    """Verifies that repeated runs write separate event files."""
    self.run_script(self.gpu_json_path, step=1)
    self.run_script(self.cpu_json_path, step=2)

    event_files = [
        name for name in os.listdir(self.output_dir) if ".tfevents." in name
    ]
    self.assertEqual(len(event_files), 2)
    scalars = _read_scalar_events(self.output_dir)
    self.assertIn("GPU_DEVICE_TIME", scalars)
    self.assertEqual(len(scalars["GPU_DEVICE_TIME"]), 1)
    gpu_step, gpu_value = scalars["GPU_DEVICE_TIME"][0]
    self.assertEqual(gpu_step, 1)
    self.assertAlmostEqual(gpu_value, 10.5, places=5)
    self.assertIn("CPU_TIME", scalars)
    self.assertEqual(len(scalars["CPU_TIME"]), 1)
    cpu_step, cpu_value = scalars["CPU_TIME"][0]
    self.assertEqual(cpu_step, 2)
    self.assertAlmostEqual(cpu_value, 85.0, places=5)


if __name__ == "__main__":
  unittest.main()
