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
"""Unit tests for xla/python/bytes_dtype and kBytes type conversions."""

import copy
import pickle

from absl.testing import absltest
import numpy as np

from xla.python import bytes_dtype_test_ext as ext


class BytesDTypeTest(absltest.TestCase):

  def test_singleton_registration_and_metadata(self):
    dt = ext.bytes_dtype
    self.assertIs(dt, ext.bytes_dtype_fn())
    self.assertIs(type(dt)(), dt)
    self.assertEqual(repr(dt), "BytesDType()")
    self.assertEqual(str(dt), "BytesDType()")
    self.assertEqual(dt.str, "BytesDType()")
    self.assertEqual(dt.kind, "y")
    with self.assertRaises(TypeError):
      type(dt)(1)
    with self.assertRaises(TypeError):
      type(dt)(x=1)

  def test_is_bytes_dtype(self):
    self.assertTrue(ext.is_bytes_dtype(ext.bytes_dtype))
    self.assertTrue(ext.is_bytes_nb_dtype(ext.bytes_dtype))
    self.assertFalse(ext.is_bytes_dtype_null())
    self.assertFalse(ext.is_bytes_dtype(None))
    self.assertFalse(ext.is_bytes_nb_dtype(np.dtype(object)))
    self.assertFalse(ext.is_bytes_nb_dtype(np.dtype("S4")))
    self.assertFalse(ext.is_bytes_nb_dtype(np.dtype(np.int32)))

  def test_getitem_setitem_and_defaults(self):
    arr = np.empty((3,), dtype=ext.bytes_dtype)
    self.assertEqual(arr[0], b"")
    self.assertEqual(arr[1], b"")
    self.assertFalse(bool(arr[0]))

    zeros = np.zeros((3,), dtype=ext.bytes_dtype)
    self.assertEqual(zeros.tolist(), [b"", b"", b""])

    raw = b"\x00\xff\xfeinvalid-utf8\x00"
    arr[0] = raw
    arr[1] = b"hello"
    arr[2] = b""
    self.assertEqual(arr[0], raw)
    self.assertEqual(arr[1], b"hello")
    self.assertEqual(arr[2], b"")
    self.assertTrue(bool(arr[0]))
    self.assertEqual(arr.tolist(), [raw, b"hello", b""])

    arr.resize((5,), refcheck=False)
    self.assertEqual(arr.tolist(), [raw, b"hello", b"", b"", b""])

    with self.assertRaises(TypeError):
      arr[0] = "not-bytes"
    with self.assertRaises(TypeError):
      arr[0] = 123

  def test_copy_compare_and_nonzero(self):
    arr = np.array([b"b", b"", b"a\x00z", b"a"], dtype=ext.bytes_dtype)
    copied = arr.copy()
    self.assertEqual(copied.dtype, ext.bytes_dtype)
    self.assertEqual(copied.tolist(), arr.tolist())
    self.assertEqual(np.nonzero(arr)[0].tolist(), [0, 2, 3])
    self.assertEqual(np.sort(arr).tolist(), [b"", b"a", b"a\x00z", b"b"])

  def test_equality_and_inequality_ufuncs(self):
    a = np.array([b"", b"a\x00b", b"\xff", b"same"], dtype=ext.bytes_dtype)
    b = np.array([b"", b"a\x00c", b"\xff", b"same"], dtype=ext.bytes_dtype)
    self.assertEqual((a == b).tolist(), [True, False, True, True])
    self.assertEqual((a != b).tolist(), [False, True, False, False])

    # Strided non-contiguous view exercises the unaligned/strided loop paths.
    self.assertEqual((a[::2] == b[::2]).tolist(), [True, True])
    self.assertEqual((a[::2] != b[::2]).tolist(), [False, False])

    # Broadcasting 2D against 1D.
    grid = np.array([[b"x", b"y"], [b"y", b"x"]], dtype=ext.bytes_dtype)
    row = np.array([b"x", b"y"], dtype=ext.bytes_dtype)
    self.assertEqual((grid == row).tolist(), [[True, True], [False, False]])

  def test_pickle_and_deepcopy(self):
    # pylint: disable=g-unsafe-pickle-load
    dt = ext.bytes_dtype
    self.assertIs(pickle.loads(pickle.dumps(dt)), dt)
    self.assertIs(copy.deepcopy(dt), dt)

    arr0 = np.array(b"\x00raw\xff", dtype=dt)
    arr0_rt = pickle.loads(pickle.dumps(arr0))
    self.assertEqual(arr0_rt.dtype, dt)
    self.assertEqual(arr0_rt.shape, ())
    self.assertEqual(arr0_rt.item(), b"\x00raw\xff")

    arr2 = np.array([[b"a", b"\x00\xff"], [b"", b"xyz"]], dtype=dt)
    arr2_rt = pickle.loads(pickle.dumps(arr2))
    self.assertEqual(arr2_rt.dtype, dt)
    self.assertEqual(arr2_rt.shape, (2, 2))
    self.assertEqual(arr2_rt.tolist(), arr2.tolist())
    # pylint: enable=g-unsafe-pickle-load

  def test_cord_to_py_bytes(self):
    self.assertEqual(ext.cord_to_py_bytes([]), b"")
    self.assertEqual(ext.cord_to_py_bytes([b"single"]), b"single")
    # Multi-chunk absl::Cord with embedded NULs and non-UTF8 bytes.
    chunks = [b"chunk0\x00", b"\xff\xfe" * 64, b"tail"]
    self.assertEqual(ext.cord_chunk_count(chunks), 3)
    self.assertEqual(ext.cord_to_py_bytes(chunks), b"".join(chunks))

  def test_fill_bytes_numpy_array_valid_and_overwrite(self):
    arr = np.empty((2, 2), dtype=ext.bytes_dtype)
    ext.fill_bytes_numpy_array(
        [[b"a"], [b"b", b"\x00c"], [], [b"\xff" * 16]],
        arr,
    )
    self.assertEqual(arr.tolist(), [[b"a", b"b\x00c"], [b"", b"\xff" * 16]])

    # Overwriting existing populated slots must release old PyBytes references.
    ext.fill_bytes_numpy_array([[b"x"], [b"y"], [b"z"], [b"w"]], arr)
    self.assertEqual(arr.tolist(), [[b"x", b"y"], [b"z", b"w"]])

    # 0-D scalar array.
    arr0 = np.empty((), dtype=ext.bytes_dtype)
    ext.fill_bytes_numpy_array([[b"scalar\x00", b"\xfe"]], arr0)
    self.assertEqual(arr0.item(), b"scalar\x00\xfe")

  def test_fill_bytes_numpy_array_validation_errors(self):
    # Wrong dtype (including itemsize < sizeof(PyObject*) such as uint8).
    for wrong_dtype in (np.uint8, np.int64, object, "S4"):
      wrong_arr = np.zeros((2,), dtype=wrong_dtype)
      with self.assertRaisesRegex(ValueError, "Expected BytesDType"):
        ext.fill_bytes_numpy_array([[b"a"], [b"b"]], wrong_arr)

    # Read-only array.
    ro_arr = np.empty((2,), dtype=ext.bytes_dtype)
    ro_arr.flags.writeable = False
    with self.assertRaisesRegex(ValueError, "not writeable"):
      ext.fill_bytes_numpy_array([[b"a"], [b"b"]], ro_arr)

    # Non-C-contiguous array (Fortran order and strided slice).
    f_arr = np.empty((2, 2), dtype=ext.bytes_dtype, order="F")
    with self.assertRaisesRegex(ValueError, "C-contiguous"):
      ext.fill_bytes_numpy_array([[b"a"], [b"b"], [b"c"], [b"d"]], f_arr)

    strided = np.empty((4,), dtype=ext.bytes_dtype)[::2]
    with self.assertRaisesRegex(ValueError, "C-contiguous"):
      ext.fill_bytes_numpy_array([[b"a"], [b"b"]], strided)

    # Size mismatch.
    arr = np.empty((2,), dtype=ext.bytes_dtype)
    with self.assertRaisesRegex(ValueError, "Array size does not match"):
      ext.fill_bytes_numpy_array([[b"only-one"]], arr)

  def test_ifrt_kbytes_type_conversions(self):
    self.assertEqual(ext.ifrt_kbytes_to_nb_dtype(), ext.bytes_dtype)
    self.assertTrue(ext.nb_dtype_to_ifrt_is_kbytes(ext.bytes_dtype))
    self.assertFalse(ext.nb_dtype_to_ifrt_is_kbytes(np.dtype(np.int32)))


if __name__ == "__main__":
  absltest.main()
