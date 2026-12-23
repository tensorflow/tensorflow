# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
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
"""Tests for inspect_checkpoint."""

import argparse

from tensorflow.python.platform import test
from tensorflow.python.tools import inspect_checkpoint


class InspectCheckpointTest(test.TestCase):

  def testParseNumpyPrintoptionRejectsInvalidValue(self):
    for kv_str in ["threshold=abc", "suppress=maybe"]:
      with self.assertRaises(argparse.ArgumentTypeError):
        inspect_checkpoint.parse_numpy_printoption(kv_str)


if __name__ == "__main__":
  test.main()
