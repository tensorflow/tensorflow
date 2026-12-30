# Copyright 2017 The TensorFlow Authors. All Rights Reserved.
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
"""Tests for DecodeBmpOp."""

import struct

from tensorflow.python.framework import constant_op
from tensorflow.python.framework import dtypes
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import image_ops
from tensorflow.python.platform import test


def _rgb_bmp(width, height, pixels):
  header = struct.pack('<2sI4xI', b'BM', 54 + len(pixels), 54)
  info = struct.pack('<IiiHH4xI16x', 40, width, height, 1, 24, len(pixels))
  return header + info + pixels


class DecodeBmpOpTest(test.TestCase):

  def testPaddedScanlines(self):
    # One BGR pixel followed by a nonzero padding byte in each row.
    top = bytes([3, 2, 1, 99])
    bottom = bytes([6, 5, 4, 88])
    for height, rows in ((2, bottom + top), (-2, top + bottom)):
      with self.subTest(height=height):
        encoded = _rgb_bmp(1, height, rows)
        self.assertAllEqual(
            self.evaluate(image_ops.decode_bmp(encoded, channels=4)),
            [[[1, 2, 3, 255]], [[4, 5, 6, 255]]],
        )

  def testDecodeImageUint16(self):
    encoded = _rgb_bmp(1, -1, bytes([3, 2, 1, 99]))
    decoded = image_ops.decode_image(encoded, channels=4, dtype=dtypes.uint16)
    self.assertAllEqual(self.evaluate(decoded), [[[256, 512, 768, 65280]]])

  def testRequiresExactPixelBuffer(self):
    for size in (6, 7, 9):
      with self.subTest(size=size):
        encoded = _rgb_bmp(1, 2, bytes(size))
        with self.assertRaisesOpError(f'they differ by {size - 8}'):
          self.evaluate(image_ops.decode_bmp(encoded))

  def testRejectsOversizedDimensions(self):
    # Cover negating INT32_MIN, a row wider than INT32_MAX bytes, and
    # dimensions whose padded stride times height would overflow int64.
    max_int = 2**31 - 1
    for width, height in (
        (1, -(2**31)),
        (max_int, 1),
        (max_int, max_int),
        (max_int // 8, 1),
    ):
      with self.subTest(width=width, height=height):
        encoded = _rgb_bmp(width, height, b'')
        with self.assertRaisesOpError('Total possible pixel bytes'):
          self.evaluate(image_ops.decode_bmp(encoded))

  def testex1(self):
    img_bytes = [[[0, 0, 255], [0, 255, 0]], [[255, 0, 0], [255, 255, 255]]]
    # Encoded BMP bytes from Wikipedia
    # BMP header bytes: https://en.wikipedia.org/wiki/List_of_file_signatures
    encoded_bytes = [
        0x42, 0x4d,
        0x46, 0, 0, 0,
        0, 0,
        0, 0,
        0x36, 0, 0, 0,
        0x28, 0, 0, 0,
        0x2, 0, 0, 0,
        0x2, 0, 0, 0,
        0x1, 0,
        0x18, 0,
        0, 0, 0, 0,
        0x10, 0, 0, 0,
        0x13, 0xb, 0, 0,
        0x13, 0xb, 0, 0,
        0, 0, 0, 0,
        0, 0, 0, 0,
        0, 0, 0xff,
        0xff, 0xff, 0xff,
        0, 0,
        0xff, 0, 0,
        0, 0xff, 0,
        0, 0,
    ]

    byte_string = bytes(bytearray(encoded_bytes))
    img_in = constant_op.constant(byte_string, dtype=dtypes.string)
    decode = array_ops.squeeze(image_ops.decode_bmp(img_in))

    with self.cached_session():
      decoded = self.evaluate(decode)
      self.assertAllEqual(decoded, img_bytes)

  def testGrayscale(self):
    img_bytes = [[[255], [0]], [[255], [0]]]
    # BMP header bytes: https://en.wikipedia.org/wiki/List_of_file_signatures
    encoded_bytes = [
        0x42,
        0x4d,
        0x3d,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0x36,
        0,
        0,
        0,
        0x28,
        0,
        0,
        0,
        0x2,
        0,
        0,
        0,
        0x2,
        0,
        0,
        0,
        0x1,
        0,
        0x8,
        0,
        0,
        0,
        0,
        0,
        0x10,
        0,
        0,
        0,
        0x13,
        0xb,
        0,
        0,
        0x13,
        0xb,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0xff,
        0,
        0,
        0,
        0xff,
        0,
        0,
        0,
    ]

    byte_string = bytes(bytearray(encoded_bytes))
    img_in = constant_op.constant(byte_string, dtype=dtypes.string)
    # TODO(b/159600494): Currently, `decode_bmp` op does not validate input
    # magic bytes.
    decode = image_ops.decode_bmp(img_in)

    with self.cached_session():
      decoded = self.evaluate(decode)
      self.assertAllEqual(decoded, img_bytes)


if __name__ == "__main__":
  test.main()
