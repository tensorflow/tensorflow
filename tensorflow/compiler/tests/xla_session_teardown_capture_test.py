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
"""Checks that session teardown does not break CUDA graph capture.

Every TF1 session owns its own GPU devices and XlaDeviceCompiler, while all
sessions in a process share one CUDA context per GPU. Destroying a session runs
~DeviceCompiler -> XlaDeviceCompilerClient::WaitForProgramsToFinish().

Another session may be capturing a CUDA graph on the same GPU at that moment
(XLA command buffers trace cuBLAS gemms with stream capture). An unprotected
synchronization of the whole context then fails and invalidates the capture, or
crashes in the CUDA driver.
"""

from concurrent import futures
import contextlib
import gc
import os
import sys
import time

import numpy as np

from tensorflow.core.protobuf import config_pb2
from tensorflow.python.client import session as session_lib
from tensorflow.python.eager import def_function
from tensorflow.python.framework import config
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import ops
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import linalg_ops
from tensorflow.python.ops import math_ops
from tensorflow.python.platform import test
from tensorflow.python.platform import tf_logging as logging

_NUM_THREADS = 8
_DURATION_SECONDS = 25.0
_RUNS_PER_SESSION = 4

_SIZE = 256
# Each step is a cuBLAS gemm plus a fusion, so the XLA command buffer is above
# --xla_gpu_graph_min_graph_size and contains stream-captured gemm commands.
_NUM_STEPS = 8

# Error text from the two sides of the capture-vs-teardown race.
_FAILURE_MARKERS = (
    'CUDA_ERROR_STREAM_CAPTURE',  # _UNSUPPORTED, _INVALIDATED, _ISOLATION...
    'Error synchronizing activity while waiting for all programs to complete',
    'could not synchronize on CUDA context',
)


@contextlib.contextmanager
def _capture_stderr(path):
  """Redirects file descriptor 2 (where C++ logging writes) into `path`."""
  if os.name == 'nt':
    with open(path, 'w'):
      pass
    yield
    return
  sys.stderr.flush()
  saved = os.dup(2)
  with open(path, 'w') as f:
    os.dup2(f.fileno(), 2)
    try:
      yield
    finally:
      sys.stderr.flush()
      os.dup2(saved, 2)
      os.close(saved)


def _build_graph(seed, device=None):
  """Returns (graph, input placeholder, output) for a jit_compile chain."""
  graph = ops.Graph()
  device_ctx = (
      graph.device(device) if device is not None else contextlib.nullcontext()
  )
  with graph.as_default(), device_ctx:
    x = array_ops.placeholder(dtypes.float32, shape=(_SIZE, _SIZE))
    eye = linalg_ops.eye(_SIZE, dtype=dtypes.float32)

    @def_function.function(jit_compile=True)
    def chain(x):
      # x @ I + 1 is exact for small integers, so the result is x + _NUM_STEPS.
      # The seed makes every thread's graph a distinct XLA cluster.
      for _ in range(_NUM_STEPS):
        x = math_ops.matmul(x, eye) + 1.0
      return x + 0.0 * seed

    y = chain(x)
  return graph, x, y


class XlaSessionTeardownCaptureTest(test.TestCase):

  def testTeardownDoesNotBreakCapture(self):
    # Teardown is protected only when the sessions use a single GPU.
    if len(config.list_physical_devices('GPU')) != 1:
      self.skipTest('Needs exactly one GPU.')
    session_config = config_pb2.ConfigProto()
    # Cap GPU:0's allocator so virtual GPU tests in this process have room.
    session_config.gpu_options.per_process_gpu_memory_fraction = 0.25
    self._run_sessions(session_config)

  def testTeardownDoesNotBreakCaptureWithVisibleDeviceList(self):
    # The process sees several GPUs, and the sessions are limited to the first.
    if len(config.list_physical_devices('GPU')) < 2:
      self.skipTest('Needs at least two GPUs.')
    session_config = config_pb2.ConfigProto()
    session_config.gpu_options.visible_device_list = '0'
    session_config.gpu_options.per_process_gpu_memory_fraction = 0.25
    self._run_sessions(session_config)

  def testTeardownDoesNotBreakCaptureWithVirtualDevices(self):
    # Two virtual GPUs on the same physical GPU share one CUDA context but get
    # separate compute streams. With several physical GPUs, GPU:1 is already
    # mapped to the second one and cannot become a virtual device of the first.
    if len(config.list_physical_devices('GPU')) != 1:
      self.skipTest('Needs exactly one GPU.')
    session_config = config_pb2.ConfigProto()
    session_config.gpu_options.visible_device_list = '0'
    vdevs = session_config.gpu_options.experimental.virtual_devices.add()
    vdevs.memory_limit_mb.extend([512, 512])
    self._run_sessions(
        session_config, device_fn=lambda k: f'/device:GPU:{k % 2}'
    )

  def _run_sessions(self, session_config, device_fn=None):
    deadline = time.monotonic() + _DURATION_SECONDS

    def worker(k):
      i = 0
      device = device_fn(k) if device_fn is not None else None
      while time.monotonic() < deadline:
        graph, x, y = _build_graph(seed=k, device=device)
        sess = session_lib.Session(graph=graph, config=session_config)
        try:
          for _ in range(_RUNS_PER_SESSION):
            # A fresh input each run moves the input buffer, so the command
            # buffer updates and recaptures its traced gemms. Keep values below
            # 1024: under TF32 only integers up to 2048 are exact.
            v = float((i % 64) * _NUM_THREADS + k)
            out = sess.run(y, {x: np.full((_SIZE, _SIZE), v, np.float32)})
            np.testing.assert_array_equal(out, v + _NUM_STEPS)
            i += 1
        finally:
          # Destroying the session destroys its devices and XlaDeviceCompiler,
          # which waits for its programs.
          sess.close()
          del sess
          gc.collect()
      return i

    # Keep the captured log in test outputs when available so it survives a
    # driver crash.
    log_dir = (
        os.environ.get('TEST_UNDECLARED_OUTPUTS_DIR')
        or self.create_tempdir().full_path
    )
    log_path = os.path.join(log_dir, f'{self._testMethodName}_stderr.log')
    with _capture_stderr(log_path):
      with futures.ThreadPoolExecutor(_NUM_THREADS) as executor:
        workers = [executor.submit(worker, k) for k in range(_NUM_THREADS)]

    num_runs = sum(w.result() for w in workers)
    logging.info(
        'Completed %d runs, %d per session.', num_runs, _RUNS_PER_SESSION
    )

    with open(log_path) as f:
      bad_lines = [
          line
          for line in f
          if any(marker in line for marker in _FAILURE_MARKERS)
      ]
    self.assertEmpty(bad_lines)


if __name__ == '__main__':
  ops.disable_eager_execution()
  test.main()
