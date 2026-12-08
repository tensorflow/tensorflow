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
"""Tests for decode_image."""

import os.path

import numpy as np

from tensorflow.python.framework import dtypes
from tensorflow.python.framework import errors_impl
from tensorflow.python.framework import test_util
from tensorflow.python.ops import image_ops
from tensorflow.python.ops import io_ops
import tensorflow.python.ops.nn_grad  # pylint: disable=unused-import
from tensorflow.python.platform import test

prefix_path = "tensorflow/core/lib"


class DecodeImageOpTest(test.TestCase):

  def _gifWithLogicalScreen(self, width, height):
    # Minimal single-frame GIF89a: the given logical screen size, a 2-color
    # global color table and one 1x1 frame.
    return (
        b"GIF89a"
        + width.to_bytes(2, "little")
        + height.to_bytes(2, "little")
        + b"\x80\x00\x00"
        + b"\x00\x00\x00\xff\xff\xff"
        + b"\x2c\x00\x00\x00\x00\x01\x00\x01\x00\x00"
        + b"\x02\x02\x44\x01\x00"
        + b"\x3b"
    )

  def testGifHugeLogicalScreenRaises(self):
    with self.assertRaisesRegex(
        errors_impl.InvalidArgumentError, "GIF logical screen too large"
    ):
      self.evaluate(
          image_ops.decode_image(self._gifWithLogicalScreen(32767, 32767))
      )

  def testGifZeroLogicalScreenDecodes(self):
    image = self.evaluate(
        image_ops.decode_image(self._gifWithLogicalScreen(0, 0))
    )
    self.assertEqual((1, 1, 1, 3), image.shape)

  def testBmp(self):
    # Read a real bmp and verify shape
    path = os.path.join(prefix_path, "bmp", "testdata", "lena.bmp")
    with self.session():
      bmp0 = io_ops.read_file(path)
      image0 = image_ops.decode_image(bmp0)
      image1 = image_ops.decode_bmp(bmp0)
      bmp0, image0, image1 = self.evaluate([bmp0, image0, image1])
      self.assertEqual(len(bmp0), 4194)
      self.assertAllEqual(image0, image1)

  def testGif(self):
    # Read some real GIFs
    path = os.path.join(prefix_path, "gif", "testdata", "scan.gif")
    width = 20
    height = 40
    stride = 5
    shape = (12, height, width, 3)

    with self.session():
      gif0 = io_ops.read_file(path)
      image0 = image_ops.decode_image(gif0)
      image1 = image_ops.decode_gif(gif0)
      gif0, image0, image1 = self.evaluate([gif0, image0, image1])

      self.assertEqual(image0.shape, shape)
      self.assertAllEqual(image0, image1)

      for frame_idx, frame in enumerate(image0):
        gt = np.zeros(shape[1:], dtype=np.uint8)
        start = frame_idx * stride
        end = (frame_idx + 1) * stride
        if end <= width:
          gt[:, start:end, :] = 255
        else:
          start -= width
          end -= width
          gt[start:end, :, :] = 255

        self.assertAllClose(frame, gt)

        with self.assertRaises(errors_impl.InvalidArgumentError):
          bad_channels = image_ops.decode_image(gif0, channels=1)
          self.evaluate(bad_channels)

  def testJpeg(self):
    # Read a real jpeg and verify shape
    path = os.path.join(prefix_path, "jpeg", "testdata", "jpeg_merge_test1.jpg")
    with self.session():
      jpeg0 = io_ops.read_file(path)
      image0 = image_ops.decode_image(jpeg0)
      image1 = image_ops.decode_jpeg(jpeg0)
      jpeg0, image0, image1 = self.evaluate([jpeg0, image0, image1])
      self.assertEqual(len(jpeg0), 3771)
      self.assertEqual(image0.shape, (256, 128, 3))
      self.assertAllEqual(image0, image1)

      with self.assertRaises(errors_impl.InvalidArgumentError):
        bad_channels = image_ops.decode_image(jpeg0, channels=4)
        self.evaluate(bad_channels)

  def testPng(self):
    # Read some real PNGs, converting to different channel numbers
    inputs = [(1, "lena_gray.png")]
    for channels_in, filename in inputs:
      for channels in 0, 1, 3, 4:
        with self.cached_session() as sess:
          path = os.path.join(prefix_path, "png", "testdata", filename)
          png0 = io_ops.read_file(path)
          image0 = image_ops.decode_image(png0, channels=channels)
          image1 = image_ops.decode_png(png0, channels=channels)
          png0, image0, image1 = self.evaluate([png0, image0, image1])
          self.assertEqual(image0.shape, (26, 51, channels or channels_in))
          self.assertAllEqual(image0, image1)

  @test_util.run_deprecated_v1
  def testInvalidBytes(self):
    image_bytes = b"ThisIsNotAnImage!"
    decode = image_ops.decode_image(image_bytes)
    with self.cached_session():
      with self.assertRaises(errors_impl.InvalidArgumentError):
        self.evaluate(decode)

  @test_util.run_in_graph_and_eager_modes
  def testEmptyBytes(self):
    with self.assertRaisesRegex(
        errors_impl.InvalidArgumentError, "Input is empty"
    ):
      self.evaluate(image_ops.decode_image(b""))

  @test_util.run_in_graph_and_eager_modes
  def testInvalidJxlDimensions(self):
    # JXL header declaring xsize = 0x80000000, which does not fit in int.
    data = bytes.fromhex(
        "ff0afeffffff7f980208c400b19f200000152aa38c1bbc9ceb3232f24387c5b48"
        "deb0c6db56f0d68b89028a2e1af323374f8b7e479d69e5c16c2c99153d4c95c14"
        "669b6c39b9c4f30734c4"
    )
    with self.assertRaisesRegex(
        errors_impl.InvalidArgumentError, "Failed to decode JXL header"
    ):
      self.evaluate(image_ops.decode_image(data))

  @test_util.run_in_graph_and_eager_modes
  def testJxlOversizedDimensionsRaises(self):
    # 524238 x 262119 x 3 JXL header (~384 GiB uint8 allocation).
    poc_a = bytes.fromhex("ff0a34ffff03c7f82ce490")
    # 98283 x 98283 x 3 JXL header (~27 GiB uint8 allocation).
    poc_b = bytes.fromhex("ff0a54ff2bff4d656d6c3a20")
    # 2^27 x 1 x 3 JXL header (exceeds per-dimension bound < 2^27).
    wide_1d = bytes.fromhex("ff0a06000000f0ffffff11")

    with self.assertRaisesRegex(
        errors_impl.InvalidArgumentError, "JXL size too large"
    ):
      self.evaluate(image_ops.decode_image(poc_a, channels=3))
    with self.assertRaisesRegex(
        errors_impl.InvalidArgumentError, "JXL size too large"
    ):
      self.evaluate(image_ops.decode_jpeg(poc_a, channels=3))
    with self.assertRaisesRegex(
        errors_impl.InvalidArgumentError, "JXL size too large"
    ):
      self.evaluate(image_ops.decode_png(poc_b, channels=0))
    with self.assertRaisesRegex(
        errors_impl.InvalidArgumentError, "JXL size too large"
    ):
      self.evaluate(image_ops.decode_jxl(poc_b))
    with self.assertRaisesRegex(
        errors_impl.InvalidArgumentError, "JXL size too large"
    ):
      self.evaluate(image_ops.decode_image(wide_1d))

  @test_util.run_in_graph_and_eager_modes
  def testJxlOversizedByteBudgetRaises(self):
    # 16384 x 16384 x 3 JXL header: passes dimension (< 2^27) and pixel
    # (< 2^29) checks, but exceeds 2^30 bytes for uint16 (1.5 GiB) and
    # float32 (3 GiB).
    sq_16k = bytes.fromhex("ff0afcff21ff4d656d6c3a20")
    with self.assertRaisesRegex(
        errors_impl.InvalidArgumentError, "JXL image too large"
    ):
      self.evaluate(image_ops.decode_image(sq_16k, dtype=dtypes.uint16))
    with self.assertRaisesRegex(
        errors_impl.InvalidArgumentError, "JXL image too large"
    ):
      self.evaluate(image_ops.decode_image(sq_16k, dtype=dtypes.float32))


if __name__ == "__main__":
  test.main()
