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
"""Checks that session teardown does not break cuDNN CUDA graph capture.

Every TF1 session owns its own GPU devices and XlaDeviceCompiler, while all
sessions in a process share one CUDA context per GPU. Destroying a session runs
~DeviceCompiler -> XlaDeviceCompilerClient::WaitForProgramsToFinish(), which
synchronizes the whole GPU.

Another thread may be running cuDNN v9 autotuning at that moment (inside XLA
compilation or non-XLA TensorFlow Conv2D), which internally captures temporary
CUDA graphs. An unprotected synchronization of the whole context invalidates
those internal captures and causes cuDNN autotuning to fail.
"""

from concurrent import futures
import queue
import threading
import time

from tensorflow.python.client import session as session_lib
from tensorflow.python.eager import def_function
from tensorflow.python.framework import config
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import ops
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import nn_ops
from tensorflow.python.platform import test
from tensorflow.python.platform import tf_logging as logging

_NUM_WAVES = 5
_SESSIONS_PER_WAVE = 80
_WARMUP_THREADS = 8
_NUM_TEARDOWN_THREADS = 2
_TEARDOWN_INTERVAL_SECONDS = 0.005


def _conv_shape(idx):
  """Returns a distinct conv2d shape and dtype for each index to miss caches."""
  h = 16 + idx * 2
  c = 32 + (idx % 4) * 16
  k = 5 if idx % 3 == 0 else 3
  dtype = (dtypes.float16, dtypes.bfloat16, dtypes.float32)[idx % 3]
  return (4, h, 16, c), (k, k, c, c), c, dtype


def _build_teardown_graph():
  """Returns (graph, output) for a tiny jit_compile op."""
  graph = ops.Graph()
  with graph.as_default():
    x = array_ops.ones((16, 16), dtype=dtypes.float32)

    @def_function.function(jit_compile=True)
    def tiny(t):
      return t + 1.0

    y = tiny(x)
  return graph, y


def _build_conv_graph(idx, jit_compile):
  """Returns (graph, output) for a fresh-shape conv2d + bias_add + relu."""
  x_shape, f_shape, c_out, dtype = _conv_shape(idx)
  graph = ops.Graph()
  with graph.as_default():
    x = array_ops.ones(x_shape, dtype=dtype)
    flt = array_ops.ones(f_shape, dtype=dtype)
    bias = array_ops.zeros((c_out,), dtype=dtype)

    def conv_block(a, b, c):
      y = nn_ops.conv2d(a, b, strides=[1, 1, 1, 1], padding='SAME')
      y = nn_ops.bias_add(y, c)
      return nn_ops.relu(y)

    if jit_compile:
      conv_block = def_function.function(conv_block, jit_compile=True)
    out = conv_block(x, flt, bias)[0, 0, 0, 0]
  return graph, out


def _teardown_worker(start, done, sessions):
  """Destroys pre-warmed sessions at a steady cadence during a wave."""
  start.wait()
  count = 0
  while not done.is_set():
    try:
      sess = sessions.get_nowait()
    except queue.Empty:
      break
    sess.close()
    # Drop the last reference before sleeping so ~DirectSession runs now.
    del sess
    count += 1
    time.sleep(_TEARDOWN_INTERVAL_SECONDS)
  return count


def _conv_worker(start, sess, out):
  start.wait()
  sess.run(out)


class XlaSessionTeardownCudnnCaptureTest(test.TestCase):

  def testTeardownDoesNotBreakCudnnCapture(self):
    if not config.list_physical_devices('GPU'):
      self.skipTest('Needs a GPU.')

    # Load cuDNN once up front so library initialization does not consume the
    # teardown burst of the first wave.
    warmup_graph, warmup_out = _build_conv_graph(idx=0, jit_compile=True)
    with session_lib.Session(graph=warmup_graph) as sess:
      sess.run(warmup_out)

    teardown_graph, y_out = _build_teardown_graph()

    def make_teardown_session(_):
      sess = session_lib.Session(graph=teardown_graph)
      sess.run(y_out)
      return sess

    total_teardowns = 0
    conv_idx = 1

    for _ in range(_NUM_WAVES):
      # Pre-warm sessions that each own an XlaDeviceCompiler, then destroy them
      # in a dense burst while fresh XLA and non-XLA conv2d graphs autotune.
      sessions = queue.Queue()
      with futures.ThreadPoolExecutor(_WARMUP_THREADS) as warmup_pool:
        for sess in warmup_pool.map(
            make_teardown_session, range(_SESSIONS_PER_WAVE)
        ):
          sessions.put(sess)

      # Run two fresh XLA fused convs (cuDNN fusion autotuning) and one non-XLA
      # TF conv2d (direct CudnnSupport::GetConvolveRunners + autotune) per wave.
      conv_sessions = []
      for jit_compile in (True, True, False):
        g, out = _build_conv_graph(conv_idx, jit_compile=jit_compile)
        conv_sessions.append((session_lib.Session(graph=g), out))
        conv_idx += 1

      start = threading.Barrier(len(conv_sessions) + _NUM_TEARDOWN_THREADS)
      done = threading.Event()

      try:
        with futures.ThreadPoolExecutor(
            len(conv_sessions) + _NUM_TEARDOWN_THREADS
        ) as pool:
          teardown_futs = [
              pool.submit(_teardown_worker, start, done, sessions)
              for _ in range(_NUM_TEARDOWN_THREADS)
          ]
          conv_futs = [
              pool.submit(_conv_worker, start, sess, out)
              for sess, out in conv_sessions
          ]
          futures.wait(conv_futs)
          done.set()
      finally:
        for sess, _ in conv_sessions:
          sess.close()
        conv_sessions.clear()
        while not sessions.empty():
          sessions.get_nowait().close()

      # A broken capture fails all cuDNN candidates and raises NotFoundError.
      for fut in conv_futs:
        fut.result()
      total_teardowns += sum(f.result() for f in teardown_futs)

    logging.info(
        'Completed %d teardowns across %d waves.', total_teardowns, _NUM_WAVES
    )
    self.assertGreater(total_teardowns, 0)


if __name__ == '__main__':
  ops.disable_eager_execution()
  test.main()
