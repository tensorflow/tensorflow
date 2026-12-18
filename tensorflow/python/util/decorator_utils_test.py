# Copyright 2016 The TensorFlow Authors. All Rights Reserved.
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
"""decorator_utils tests."""

# pylint: disable=unused-import
import functools

from tensorflow.python.platform import test
from tensorflow.python.platform import tf_logging as logging
from tensorflow.python.util import decorator_utils


def _test_function(unused_arg=0):
  pass


class GetQualifiedNameTest(test.TestCase):

  def test_method(self):
    self.assertEqual(
        "GetQualifiedNameTest.test_method",
        decorator_utils.get_qualified_name(GetQualifiedNameTest.test_method))

  def test_function(self):
    self.assertEqual("_test_function",
                     decorator_utils.get_qualified_name(_test_function))


class AddNoticeToDocstringTest(test.TestCase):

  def _check(self, doc, expected):
    self.assertEqual(
        decorator_utils.add_notice_to_docstring(
            doc=doc,
            instructions="Instructions",
            no_doc_str="Nothing here",
            suffix_str="(suffix)",
            notice=["Go away"]),
        expected)

  def test_regular(self):
    expected = (
        "Brief (suffix)\n\nWarning: Go away\nInstructions\n\nDocstring\n\n"
        "Args:\n  arg1: desc")
    # No indent for main docstring
    self._check("Brief\n\nDocstring\n\nArgs:\n  arg1: desc", expected)
    # 2 space indent for main docstring, blank lines not indented
    self._check("Brief\n\n  Docstring\n\n  Args:\n    arg1: desc", expected)
    # 2 space indent for main docstring, blank lines indented as well.
    self._check("Brief\n  \n  Docstring\n  \n  Args:\n    arg1: desc", expected)
    # No indent for main docstring, first line blank.
    self._check("\n  Brief\n  \n  Docstring\n  \n  Args:\n    arg1: desc",
                expected)
    # 2 space indent, first line blank.
    self._check("\n  Brief\n  \n  Docstring\n  \n  Args:\n    arg1: desc",
                expected)

  def test_brief_only(self):
    expected = "Brief (suffix)\n\nWarning: Go away\nInstructions"
    self._check("Brief", expected)
    self._check("Brief\n", expected)
    self._check("Brief\n  ", expected)
    self._check("\nBrief\n  ", expected)
    self._check("\n  Brief\n  ", expected)

  def test_no_docstring(self):
    expected = "Nothing here\n\nWarning: Go away\nInstructions"
    self._check(None, expected)
    self._check("", expected)

  def test_no_empty_line(self):
    expected = "Brief (suffix)\n\nWarning: Go away\nInstructions\n\nDocstring"
    # No second line indent
    self._check("Brief\nDocstring", expected)
    # 2 space second line indent
    self._check("Brief\n  Docstring", expected)
    # No second line indent, first line blank
    self._check("\nBrief\nDocstring", expected)
    # 2 space second line indent, first line blank
    self._check("\n  Brief\n  Docstring", expected)

  def test_suffix_not_duplicated_when_already_present(self):
    expected = "Brief (suffix)\n\nWarning: Go away\nInstructions"
    self._check("Brief (suffix)", expected)
    self._check("Brief (suffix)   ", expected)
    self._check("   ", "Nothing here\n\nWarning: Go away\nInstructions")

  def test_notice_is_not_modified(self):
    notice = ["Go away", "Additional guidance"]
    doc = decorator_utils.add_notice_to_docstring(
        doc="Brief",
        instructions="Instructions",
        no_doc_str="Nothing here",
        suffix_str="(suffix)",
        notice=notice)

    self.assertEqual(notice, ["Go away", "Additional guidance"])
    self.assertEqual(
        doc, "Brief (suffix)\n\nWarning: Go away\nAdditional guidance\n"
        "Instructions")

  def test_notice_can_be_reused_for_docstrings(self):
    notice = ["Go away"]
    first = decorator_utils.add_notice_to_docstring(
        doc="First",
        instructions="Instructions",
        no_doc_str="Nothing here",
        suffix_str="(suffix)",
        notice=notice)
    second = decorator_utils.add_notice_to_docstring(
        doc="Second",
        instructions="Instructions",
        no_doc_str="Nothing here",
        suffix_str="(suffix)",
        notice=notice)

    self.assertEqual(
        first, "First (suffix)\n\nWarning: Go away\nInstructions")
    self.assertEqual(
        second, "Second (suffix)\n\nWarning: Go away\nInstructions")

  def test_reused_notice_can_have_a_different_type(self):
    notice = ["Go away", "Additional guidance"]
    warning = decorator_utils.add_notice_to_docstring(
        doc="First",
        instructions="Instructions",
        no_doc_str="Nothing here",
        suffix_str="(suffix)",
        notice=notice,
        notice_type="Warning")
    deprecated = decorator_utils.add_notice_to_docstring(
        doc="Second",
        instructions="Instructions",
        no_doc_str="Nothing here",
        suffix_str="(suffix)",
        notice=notice,
        notice_type="Deprecated")

    self.assertEqual(
        warning, "First (suffix)\n\nWarning: Go away\nAdditional guidance\n"
        "Instructions")
    self.assertEqual(
        deprecated, "Second (suffix)\n\nDeprecated: Go away\n"
        "Additional guidance\nInstructions")


class ValidateCallableTest(test.TestCase):

  def test_function(self):
    decorator_utils.validate_callable(_test_function, "test")

  def test_method(self):
    decorator_utils.validate_callable(self.test_method, "test")

  def test_callable(self):

    class TestClass(object):

      def __call__(self):
        pass

    decorator_utils.validate_callable(TestClass(), "test")

  def test_partial(self):
    partial = functools.partial(_test_function, unused_arg=7)
    decorator_utils.validate_callable(partial, "test")

  def test_fail_non_callable(self):
    x = 0
    self.assertRaises(ValueError, decorator_utils.validate_callable, x, "test")


class CachedClassPropertyTest(test.TestCase):

  def testCachedClassProperty(self):
    log = []  # log all calls to `MyClass.value`.

    class MyClass(object):

      @decorator_utils.cached_classproperty
      def value(cls):  # pylint: disable=no-self-argument
        log.append(cls)
        return cls.__name__

    class MySubclass(MyClass):
      pass

    # Property is computed first time it is accessed.
    self.assertLen(log, 0)
    self.assertEqual(MyClass.value, "MyClass")
    self.assertEqual(log, [MyClass])

    # Cached values are used on subsequent accesses.
    self.assertEqual(MyClass.value, "MyClass")
    self.assertEqual(MyClass.value, "MyClass")
    self.assertEqual(log, [MyClass])

    # The wrapped method is called for each subclass.
    self.assertEqual(MySubclass.value, "MySubclass")
    self.assertEqual(log, [MyClass, MySubclass])
    self.assertEqual(MySubclass.value, "MySubclass")
    self.assertEqual(MySubclass.value, "MySubclass")
    self.assertEqual(log, [MyClass, MySubclass])

    # The property can also be accessed via an instance.
    self.assertEqual(MyClass().value, "MyClass")
    self.assertEqual(MySubclass().value, "MySubclass")
    self.assertEqual(log, [MyClass, MySubclass])

    # Attempts to modify the property via an instance will fail.
    with self.assertRaises(AttributeError):
      MyClass().value = 12
    with self.assertRaises(AttributeError):
      del MyClass().value


if __name__ == "__main__":
  test.main()
