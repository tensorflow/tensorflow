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
"""Checks that legacy (non-PJRT) XLA GPU launches on a device are serialized.

With the PJRT device API off, XlaLocalLaunchBase, XlaRunOp, and
XlaCompileOnDemandOp run XLA through LocalExecutable, whose host side is
GpuExecutable::ExecuteAsyncOnStreamImpl. A per-device compute-stream lock
serializes those launches so host threads never enqueue onto the same stream at
the same time.

Each test launches independent executables concurrently from Python threads
under the TF profiler and checks from the host trace that at most one launch
runs at a time.
"""

import collections
from concurrent import futures
import pathlib

from absl import logging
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
from tensorflow.python.profiler import profiler_v2
from tsl.profiler.protobuf import xplane_pb2

_SIZE = 128
_ITERATIONS = 20
# Distinct step counts give each thread its own executable; long chains make
# each host launch take milliseconds so unserialized launches overlap.
_STEP_COUNTS = (400, 401, 402, 403)
# On-demand mode compiles and launches each op separately.
_ON_DEMAND_STEP_COUNTS = (20, 21, 22, 23)

# TraceMe from GpuExecutable::ExecuteThunksImpl: "<module>:XLA GPU module".
_LAUNCH_EVENT_SUFFIX = ':XLA GPU module'


def _chain(x, eye, num_steps):
  # x @ I + 1 is exact for small integers, so the result is x + num_steps.
  for _ in range(num_steps):
    x = math_ops.matmul(x, eye) + 1.0
  return x


def _host_events(logdir):
  """Returns (name, start_ps, end_ps, thread_id) for every host trace event."""
  paths = list(pathlib.Path(logdir).glob('plugins/profile/*/*.xplane.pb'))
  if len(paths) != 1:
    raise ValueError(f'Expected one profile in {logdir}, found {paths}.')
  xspace = xplane_pb2.XSpace.FromString(paths[0].read_bytes())
  events = []
  for plane in xspace.planes:
    if plane.name != '/host:CPU':
      continue
    for line in plane.lines:  # One line per thread.
      line_start_ps = line.timestamp_ns * 1000
      for event in line.events:
        start = line_start_ps + event.offset_ps
        name = plane.event_metadata[event.metadata_id].name
        events.append((name, start, start + event.duration_ps, line.id))
  return events


def _max_concurrency(intervals):
  events = []
  for start, end in intervals:
    events.append((start, 1))
    events.append((end, -1))
  events.sort()
  active = best = 0
  for _, delta in events:
    active += delta
    best = max(best, active)
  return best


def _run_in_threads(run_one, step_counts):
  def worker(k, n):
    for i in range(_ITERATIONS):
      v = float(i * len(step_counts) + k)
      if not (run_one(k, v) == v + n).all():
        raise AssertionError(f'Wrong result for thread {k}, input {v}')

  with futures.ThreadPoolExecutor(max_workers=len(step_counts)) as pool:
    for fut in [pool.submit(worker, k, n) for k, n in enumerate(step_counts)]:
      fut.result()


class XlaLegacyDispatchSerialTest(test.TestCase):

  def setUp(self):
    super().setUp()
    if not config.list_physical_devices('GPU'):
      self.skipTest('Needs a GPU.')

  def _assert_launches_serialized(
      self, expected_module_prefix, step_counts, run_one
  ):
    # Compile every executable before profiling.
    for k, n in enumerate(step_counts):
      self.assertAllEqual(run_one(k, 0.0), np.full((_SIZE, _SIZE), n))

    logdir = self.create_tempdir().full_path
    with profiler_v2.Profile(
        logdir, profiler_v2.ProfilerOptions(device_tracer_level=0)
    ):
      _run_in_threads(run_one, step_counts)

    events = _host_events(logdir)
    launches = [
        (name.removesuffix(_LAUNCH_EVENT_SUFFIX), start, end, tid)
        for name, start, end, tid in events
        if name.endswith(_LAUNCH_EVENT_SUFFIX)
    ]
    modules = collections.Counter(name for name, _, _, _ in launches)
    threads = collections.Counter(tid for _, _, _, tid in launches)
    max_concurrency = _max_concurrency(
        (start, end) for _, start, end, _ in launches
    )
    logging.info(
        '%s: %d launches of %s on threads %s, max %d at once',
        self.id(),
        len(launches),
        dict(modules),
        dict(threads),
        max_concurrency,
    )

    # Check launches used the expected TF op and GpuExecutable, not PJRT.
    self.assertNotEmpty(launches, f'No "*{_LAUNCH_EVENT_SUFFIX}" events.')
    self.assertGreater(len(threads), 1, 'All launches ran on one thread.')
    pjrt_events = {name for name, _, _, _ in events if 'PjRt' in name}
    self.assertEmpty(pjrt_events, 'Launches went through PJRT.')
    self.assertTrue(
        any(m.startswith(expected_module_prefix) for m in modules),
        f'No {expected_module_prefix}* module among {list(modules)}.',
    )
    self.assertEqual(
        max_concurrency,
        1,
        f'{max_concurrency} launches ran at once on threads {dict(threads)}.',
    )

  def _assert_session_serialized(self, expected_module_prefix, auto_jit):
    graph = ops.Graph()
    with graph.as_default(), ops.device('/GPU:0'):
      eye = linalg_ops.eye(_SIZE, dtype=dtypes.float32)
      placeholders = [
          array_ops.placeholder(dtypes.float32, [_SIZE, _SIZE])
          for _ in _STEP_COUNTS
      ]
      if auto_jit:
        outputs = [
            _chain(x, eye, n) for n, x in zip(_STEP_COUNTS, placeholders)
        ]
      else:
        outputs = [
            def_function.function(
                lambda x, eye, n=n: _chain(x, eye, n), jit_compile=True
            )(x, eye)
            for n, x in zip(_STEP_COUNTS, placeholders)
        ]

    session_config = config_pb2.ConfigProto(
        inter_op_parallelism_threads=len(_STEP_COUNTS)
    )
    session_config.graph_options.optimizer_options.global_jit_level = (
        config_pb2.OptimizerOptions.ON_2
        if auto_jit
        else config_pb2.OptimizerOptions.OFF
    )
    with session_lib.Session(graph=graph, config=session_config) as sess:

      def run_one(k, v):
        return sess.run(
            outputs[k],
            {placeholders[k]: np.full((_SIZE, _SIZE), v, np.float32)},
        )

      self._assert_launches_serialized(
          expected_module_prefix, _STEP_COUNTS, run_one
      )

  def testXlaLocalLaunchRunsOneAtATime(self):
    self._assert_session_serialized('a_inference_', auto_jit=False)

  def testXlaRunOpRunsOneAtATime(self):
    self._assert_session_serialized('cluster_', auto_jit=True)

  def testXlaCompileOnDemandRunsOneAtATime(self):
    def run_one(k, v):
      with ops.device('/device:XLA_GPU:0'):
        eye = linalg_ops.eye(_SIZE, dtype=dtypes.float32)
        x = array_ops.fill([_SIZE, _SIZE], v)
        return _chain(x, eye, _ON_DEMAND_STEP_COUNTS[k]).numpy()

    self._assert_launches_serialized('MatMul', _ON_DEMAND_STEP_COUNTS, run_one)


if __name__ == '__main__':
  ops.enable_eager_execution()
  test.main()
