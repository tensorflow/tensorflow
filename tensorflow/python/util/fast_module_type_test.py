# Copyright 2021 The TensorFlow Authors. All Rights Reserved.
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
"""Tests for tensorflow.python.util.fast_module_type."""

import gc
import weakref

from tensorflow.python.platform import test
from tensorflow.python.util import fast_module_type
FastModuleType = fast_module_type.get_fast_module_type_class()


class _Trackable:
  """Simple weak-referenceable object for verifying reference cleanup."""


class ChildFastModule(FastModuleType):

  def _getattribute1(self, name):  # pylint: disable=unused-argument
    return 2

  def _getattribute2(self, name):  # pylint: disable=unused-argument
    raise AttributeError("Pass to getattr")

  def _getattr(self, name):  # pylint: disable=unused-argument
    return 3


class ChildFastModuleWithProperty(FastModuleType):

  @property
  def read_only(self):
    return 42


class EarlyAttrAccessModule(FastModuleType):

  def __init__(self, name):
    self.some_attr = 1
    super().__init__(name)  # pytype: disable=too-many-function-args


class FastModuleTypeTest(test.TestCase):

  def testAttributeAccessBeforeSuperInitDoesNotCrash(self):
    # Tests that the attribute access before super().__init__() does not crash.
    module = EarlyAttrAccessModule("early_attr")
    self.assertEqual(1, module.some_attr)

  def testMissingModuleNameCallDoesNotCrash(self):
    with self.assertRaises(TypeError):
      ChildFastModule()

  def testBaseGetattribute(self):
    # Tests that the default attribute lookup works.
    module = ChildFastModule("test")
    module.foo = 1
    self.assertEqual(1, module.foo)

  def testGetattributeCallback(self):
    # Tests that functionality of __getattribute__ can be set as a callback.
    module = ChildFastModule("test")
    FastModuleType.set_getattribute_callback(module,
                                             ChildFastModule._getattribute1)
    self.assertEqual(2, module.foo)

  def testInvalidGetattributeCallbackRaisesAndKeepsExistingCallback(self):
    module = ChildFastModule("test")
    FastModuleType.set_getattribute_callback(
        module, ChildFastModule._getattribute1
    )

    with self.assertRaisesRegex(TypeError, "input args must be callable"):
      FastModuleType.set_getattribute_callback(module, 1)

    self.assertEqual(2, module.foo)

  def testGetattrCallback(self):
    # Tests that functionality of __getattr__ can be set as a callback.
    module = ChildFastModule("test")
    FastModuleType.set_getattribute_callback(module,
                                             ChildFastModule._getattribute2)
    FastModuleType.set_getattr_callback(module, ChildFastModule._getattr)
    self.assertEqual(3, module.foo)

  def testInvalidGetattrCallbackRaisesAndKeepsExistingCallback(self):
    module = ChildFastModule("test")
    FastModuleType.set_getattr_callback(module, ChildFastModule._getattr)

    with self.assertRaisesRegex(TypeError, "input args must be callable"):
      FastModuleType.set_getattr_callback(module, 1)

    self.assertEqual(3, module.foo)

  def testFastdictApis(self):
    module = ChildFastModule("test")
    # At first "bar" does not exist in the module's attributes
    self.assertFalse(module._fastdict_key_in("bar"))
    with self.assertRaisesRegex(KeyError, "module has no attribute 'bar'"):
      module._fastdict_get("bar")

    module._fastdict_insert("bar", 1)
    # After _fastdict_insert() the attribute is added.
    self.assertTrue(module._fastdict_key_in("bar"))
    self.assertEqual(1, module._fastdict_get("bar"))
    self.assertEqual(1, module.bar)

  def testFastdictOverwriteAndPop(self):
    module = ChildFastModule("test")
    val1 = _Trackable()
    ref1 = weakref.ref(val1)
    val2 = _Trackable()

    module._fastdict_insert("bar", val1)
    self.assertIs(val1, module._fastdict_get("bar"))

    # Overwriting an existing cache entry replaces and releases the old value.
    del val1
    module._fastdict_insert("bar", val2)
    gc.collect()
    self.assertIs(val2, module._fastdict_get("bar"))
    self.assertIs(val2, module.bar)
    self.assertIsNone(ref1())

    # Popping returns the cached value and removes it from the fastdict.
    popped = module._fastdict_pop("bar")
    self.assertIs(val2, popped)
    self.assertFalse(module._fastdict_key_in("bar"))

    with self.assertRaisesRegex(KeyError, "module has no attribute 'bar'"):
      module._fastdict_get("bar")
    with self.assertRaisesRegex(KeyError, "module has no attribute 'bar'"):
      module._fastdict_pop("bar")

  def testFastdictInvalidArguments(self):
    module = ChildFastModule("test")
    with self.assertRaisesRegex(
        TypeError, "_fastdict_insert: incorrect inputs"
    ):
      module._fastdict_insert("only_key")
    with self.assertRaisesRegex(TypeError, "_fastdict_get: incorrect inputs"):
      module._fastdict_get()
    with self.assertRaisesRegex(TypeError, "_fastdict_pop: incorrect inputs"):
      module._fastdict_pop()
    with self.assertRaisesRegex(
        TypeError, "_fastdict_key_in: incorrect inputs"
    ):
      module._fastdict_key_in()

  def testAttributeOverwriteReleasesPreviousValue(self):
    module = ChildFastModule("test")
    val1 = _Trackable()
    ref1 = weakref.ref(val1)
    val2 = _Trackable()

    module.foo = val1
    del val1
    module.foo = val2
    gc.collect()

    self.assertIs(val2, module.foo)
    self.assertIs(val2, module._fastdict_get("foo"))
    self.assertIsNone(ref1())

  def testReplacingCallbacksReleasesOldCallbacks(self):
    module = ChildFastModule("test")

    def old_getattribute(self, name):
      del self
      raise AttributeError(name)

    def old_getattr(self, name):
      del self, name
      return 10

    ref_old_getattribute = weakref.ref(old_getattribute)
    ref_old_getattr = weakref.ref(old_getattr)
    FastModuleType.set_getattribute_callback(module, old_getattribute)
    FastModuleType.set_getattr_callback(module, old_getattr)
    del old_getattribute, old_getattr

    self.assertEqual(10, module.missing)

    def new_getattribute(self, name):
      del self
      raise AttributeError(name)

    def new_getattr(self, name):
      del self, name
      return 20

    FastModuleType.set_getattribute_callback(module, new_getattribute)
    FastModuleType.set_getattr_callback(module, new_getattr)
    gc.collect()

    self.assertEqual(20, module.missing)
    self.assertIsNone(ref_old_getattribute())
    self.assertIsNone(ref_old_getattr())

  def testGetattributeNonAttributeErrorPropagates(self):
    module = ChildFastModule("test")

    def failing_getattribute(self, name):
      del self
      raise RuntimeError(f"boom: {name}")

    FastModuleType.set_getattribute_callback(module, failing_getattribute)
    FastModuleType.set_getattr_callback(module, ChildFastModule._getattr)

    with self.assertRaisesRegex(RuntimeError, "boom: foo"):
      _ = module.foo

  def testGcTraverseVisitsCachedAttributesAndCallbacks(self):
    empty_module = ChildFastModule("empty")
    self.assertIsInstance(gc.get_referents(empty_module), list)

    module = ChildFastModule("populated")
    key1 = "".join(["cached", "_key_", "1"])
    key2 = "".join(["cached", "_key_", "2"])
    val1 = _Trackable()
    val2 = _Trackable()
    module._fastdict_insert(key1, val1)
    module._fastdict_insert(key2, val2)

    def custom_getattribute(self, name):
      del self
      raise AttributeError(name)

    def custom_getattr(self, name):
      del self, name
      return 99

    FastModuleType.set_getattribute_callback(module, custom_getattribute)
    FastModuleType.set_getattr_callback(module, custom_getattr)

    referents = gc.get_referents(module)
    self.assertIn(key1, referents)
    self.assertIn(key2, referents)
    self.assertIn(val1, referents)
    self.assertIn(val2, referents)
    self.assertIn(custom_getattribute, referents)
    self.assertIn(custom_getattr, referents)
    gc.collect()

  def testDeallocReleasesCachedAttributesAndCallbacks(self):
    # Deallocate an empty module with no callbacks.
    empty_module = ChildFastModule("empty")
    del empty_module
    gc.collect()

    # Deallocate a populated module with sole references to cached values
    # and callbacks.
    val1 = _Trackable()
    val2 = _Trackable()
    ref1 = weakref.ref(val1)
    ref2 = weakref.ref(val2)

    def cb_getattribute(self, name):
      del self
      raise AttributeError(name)

    def cb_getattr(self, name):
      del self, name
      return 7

    ref_cb_getattribute = weakref.ref(cb_getattribute)
    ref_cb_getattr = weakref.ref(cb_getattr)

    module = ChildFastModule("populated")
    module._fastdict_insert("attr1", val1)
    module._fastdict_insert("attr2", val2)
    FastModuleType.set_getattribute_callback(module, cb_getattribute)
    FastModuleType.set_getattr_callback(module, cb_getattr)
    self.assertIs(val1, module.attr1)
    self.assertEqual(7, module.missing)

    del val1, val2, cb_getattribute, cb_getattr, module
    gc.collect()

    self.assertIsNone(ref1())
    self.assertIsNone(ref2())
    self.assertIsNone(ref_cb_getattribute())
    self.assertIsNone(ref_cb_getattr())

  def testGcCollectsReferenceCycleWithFastModule(self):
    val = _Trackable()
    ref_val = weakref.ref(val)

    def cb_getattr(self, name):
      del self, name
      return 123

    ref_cb = weakref.ref(cb_getattr)

    module = ChildFastModule("cyclic")
    module._fastdict_insert("cached_val", val)
    FastModuleType.set_getattr_callback(module, cb_getattr)
    holder = [module]
    module.holder = holder

    del val, cb_getattr, holder, module
    gc.collect()

    self.assertIsNone(ref_val())
    self.assertIsNone(ref_cb())

  def testAttributeDeletion(self):
    module = ChildFastModule("test")
    module.foo = 1
    self.assertEqual(1, module.foo)
    self.assertTrue(module._fastdict_key_in("foo"))

    del module.foo
    self.assertFalse(module._fastdict_key_in("foo"))

    with self.assertRaises(AttributeError):
      _ = module.foo

    with self.assertRaises(AttributeError):
      del module.bar

  def testCacheConsistencyOnSettingError(self):
    module = ChildFastModuleWithProperty("test")

    with self.assertRaises(AttributeError):
      module.read_only = 1

    self.assertFalse(module._fastdict_key_in("read_only"))
    self.assertEqual(42, module.read_only)


if __name__ == "__main__":
  test.main()
