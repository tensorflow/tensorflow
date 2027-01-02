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
"""Unit tests for keras tf_inspect."""

import functools

from tensorflow.python.keras.utils import tf_inspect
from tensorflow.python.platform import test


class TfInspectTest(test.TestCase):

  def testGetArgSpecOnPartialPositionalArgumentOnly(self):
    """Tests getargspec on partial function with only positional arguments."""

    def func(m, n):
      return 2 * m + n

    partial_func = functools.partial(func, 7)
    argspec = tf_inspect.ArgSpec(
        args=['n'], varargs=None, keywords=None, defaults=None)

    self.assertEqual(argspec, tf_inspect.getargspec(partial_func))

  def testGetArgSpecOnPartialPositionalPrunesDefaults(self):
    """Tests getargspec when bound positional args prune default values.

    Regression test for the same defect fixed in
    tensorflow/python/util/tf_inspect.py by PR #132005 (issue #131988):
    slice assignment into all_defaults expanded the list whenever
    len(defaults) > len(args) after pruning bound positional arguments.
    """

    def sample(a=1, b=2, c=3):
      return a, b, c

    partial_func = functools.partial(sample, 10, 20)
    argspec = tf_inspect.ArgSpec(
        args=['c'], varargs=None, keywords=None, defaults=(3,))
    self.assertEqual(argspec, tf_inspect.getargspec(partial_func))

    all_bound = functools.partial(sample, 10, 20, 30)
    all_bound_argspec = tf_inspect.ArgSpec(
        args=[], varargs=None, keywords=None, defaults=None)
    self.assertEqual(all_bound_argspec, tf_inspect.getargspec(all_bound))

  def testGetArgSpecOnPartialKeywordArgumentWithDefaultValue(self):
    """Tests getargspec on partial function that prunes argument by keyword."""

    def func(m=1, n=2):
      return 2 * m + n

    partial_func = functools.partial(func, n=7)
    argspec = tf_inspect.ArgSpec(
        args=['m', 'n'], varargs=None, keywords=None, defaults=(1, 7))

    self.assertEqual(argspec, tf_inspect.getargspec(partial_func))


if __name__ == '__main__':
  test.main()
