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
"""Checks that resetting XLA device memory stats does not break graph capture.

tf.config.experimental.reset_memory_stats on an XLA_GPU device calls
XlaDeviceAllocator::ClearStats(), which waits for the whole GPU.

Another thread may be capturing a CUDA graph on the same GPU at that moment
(XLA command buffers trace cuBLAS gemms with stream capture). An unprotected
synchronization of the whole context then fails and invalidates the capture, or
crashes in the CUDA driver.
"""

from concurrent import futures
import threading
import time

import numpy as np

from tensorflow.python.eager import def_function
from tensorflow.python.framework import config
from tensorflow.python.framework import constant_op
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import ops
from tensorflow.python.ops import linalg_ops
from tensorflow.python.ops import math_ops
from tensorflow.python.platform import test
from tensorflow.python.platform import tf_logging as logging

_NUM_THREADS = 4
_DURATION_SECONDS = 25.0
_DEVICE = '/device:XLA_GPU:0'

_SIZE = 256
# Each step is a cuBLAS gemm plus a fusion, so the XLA command buffer is above
# --xla_gpu_graph_min_graph_size and contains stream-captured gemm commands.
_NUM_STEPS = 8


@def_function.function(jit_compile=True)
def _chain(x):
  # x @ I + 1 is exact for small integers, so the result is x + _NUM_STEPS.
  eye = linalg_ops.eye(_SIZE, dtype=dtypes.float32)
  for _ in range(_NUM_STEPS):
    x = math_ops.matmul(x, eye) + 1.0
  return x


class XlaDeviceClearStatsCaptureTest(test.TestCase):

  def testClearStatsDoesNotBreakCapture(self):
    # ClearStats is protected only when the process uses a single GPU.
    if len(config.list_physical_devices('GPU')) != 1:
      self.skipTest('Needs exactly one GPU.')
    deadline = time.monotonic() + _DURATION_SECONDS
    done = threading.Event()

    def worker(k):
      i = 0
      while time.monotonic() < deadline:
        # A fresh input each run moves the input buffer, so the command buffer
        # updates and recaptures its traced gemms. Keep values below 1024:
        # under TF32 only integers up to 2048 are exact.
        v = float((i % 64) * _NUM_THREADS + k)
        with ops.device(_DEVICE):
          out = _chain(constant_op.constant(np.full((_SIZE, _SIZE), v, 'f4')))
        np.testing.assert_array_equal(out.numpy(), v + _NUM_STEPS)
        i += 1
      return i

    def reset_stats():
      i = 0
      while not done.is_set():
        try:
          config.reset_memory_stats('XLA_GPU:0')
        except ValueError:
          # The GPU cannot clear its stats, but ClearStats() has waited for the
          # GPU by the time it reports that.
          pass
        i += 1
      return i

    with futures.ThreadPoolExecutor(_NUM_THREADS + 1) as executor:
      resetter = executor.submit(reset_stats)
      workers = [executor.submit(worker, k) for k in range(_NUM_THREADS)]
      futures.wait(workers)
      done.set()

    # A broken capture fails the launch, so result() raises.
    num_runs = sum(w.result() for w in workers)
    logging.info(
        'Completed %d runs and %d resets.', num_runs, resetter.result()
    )


if __name__ == '__main__':
  ops.enable_eager_execution()
  test.main()
