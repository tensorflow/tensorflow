# Copyright 2015 The TensorFlow Authors. All Rights Reserved.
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
"""Tests for StringToHashBucket op from string_ops."""
from tensorflow.python.framework import constant_op
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import test_util
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import string_ops
from tensorflow.python.platform import test


class StringToHashBucketOpTest(test.TestCase):

  @test_util.run_deprecated_v1
  def testStringToOneHashBucketFast(self):
    with self.cached_session():
      input_string = array_ops.placeholder(dtypes.string)
      output = string_ops.string_to_hash_bucket_fast(input_string, 1)
      result = output.eval(feed_dict={input_string: ['a', 'b', 'c']})

      self.assertAllEqual([0, 0, 0], result)

  @test_util.run_deprecated_v1
  def testStringToHashBucketsFast(self):
    with self.cached_session():
      input_string = array_ops.placeholder(dtypes.string)
      output = string_ops.string_to_hash_bucket_fast(input_string, 10)
      result = output.eval(feed_dict={input_string: ['a', 'b', 'c', 'd']})

      # Fingerprint64('a') -> 12917804110809363939 -> mod 10 -> 9
      # Fingerprint64('b') -> 11795596070477164822 -> mod 10 -> 2
      # Fingerprint64('c') -> 11430444447143000872 -> mod 10 -> 2
      # Fingerprint64('d') -> 4470636696479570465 -> mod 10 -> 5
      self.assertAllEqual([9, 2, 2, 5], result)

  @test_util.run_deprecated_v1
  def testStringToOneHashBucketLegacyHash(self):
    with self.cached_session():
      input_string = array_ops.placeholder(dtypes.string)
      output = string_ops.string_to_hash_bucket(input_string, 1)
      result = output.eval(feed_dict={input_string: ['a', 'b', 'c']})

      self.assertAllEqual([0, 0, 0], result)

  @test_util.run_deprecated_v1
  def testStringToHashBucketsLegacyHash(self):
    with self.cached_session():
      input_string = array_ops.placeholder(dtypes.string)
      output = string_ops.string_to_hash_bucket(input_string, 10)
      result = output.eval(feed_dict={input_string: ['a', 'b', 'c']})

      # Hash64('a') -> 2996632905371535868 -> mod 10 -> 8
      # Hash64('b') -> 5795986006276551370 -> mod 10 -> 0
      # Hash64('c') -> 14899841994519054197 -> mod 10 -> 7
      self.assertAllEqual([8, 0, 7], result)

  def testStringToOneHashBucketStrongOneHashBucket(self):
    with self.cached_session():
      input_string = constant_op.constant(['a', 'b', 'c'])
      output = string_ops.string_to_hash_bucket_strong(
          input_string, 1, key=[123, 345])
      self.assertAllEqual([0, 0, 0], self.evaluate(output))

  def testStringToHashBucketsStrong(self):
    with self.cached_session():
      input_string = constant_op.constant(['a', 'b', 'c'])
      output = string_ops.string_to_hash_bucket_strong(
          input_string, 10, key=[98765, 132])
      # key = [98765, 132]
      # StrongKeyedHash(key, 'a') -> 7157389809176466784 -> mod 10 -> 4
      # StrongKeyedHash(key, 'b') -> 15805638358933211562 -> mod 10 -> 2
      # StrongKeyedHash(key, 'c') -> 18100027895074076528 -> mod 10 -> 8
      self.assertAllEqual([4, 2, 8], self.evaluate(output))

  def testStringToHashBucketsStrongLengthsAndBucketCounts(self):
    # Known-good SipHash-2-4 vectors for lengths 0..32 (crossing 8-byte packet
    # boundaries and the 22-byte tstring inline-storage boundary), plus inputs
    # with embedded NUL and high-bit bytes.
    key = [0x0706050403020100, 0x0F0E0D0C0B0A0908]
    inputs = [bytes(range(i)) for i in range(33)] + [
        b'a\x00b',
        b'a\x00c',
        b'\x80\x81\x82\x83\x84\x85\x86',
        b'\xff' * 23,
        b'\x00\xfe\x80\x01' * 8 + b'\xff\x00\x80',
    ]
    expected_hashes = [
        0x726FDB47DD0E0E31,
        0x74F839C593DC67FD,
        0x0D6C8009D9A94F5A,
        0x85676696D7FB7E2D,
        0xCF2794E0277187B7,
        0x18765564CD99A68D,
        0xCBC9466E58FEE3CE,
        0xAB0200F58B01D137,
        0x93F5F5799A932462,
        0x9E0082DF0BA9E4B0,
        0x7A5DBBC594DDB9F3,
        0xF4B32F46226BADA7,
        0x751E8FBC860EE5FB,
        0x14EA5627C0843D90,
        0xF723CA908E7AF2EE,
        0xA129CA6149BE45E5,
        0x3F2ACC7F57C29BDB,
        0x699AE9F52CBE4794,
        0x4BC1B3F0968DD39C,
        0xBB6DC91DA77961BD,
        0xBED65CF21AA2EE98,
        0xD0F2CBB02E3B67C7,
        0x93536795E3A33E88,
        0xA80C038CCD5CCEC8,
        0xB8AD50C6F649AF94,
        0xBCE192DE8A85B8EA,
        0x17D835B85BBB15F3,
        0x2F2E6163076BCFAD,
        0xDE4DAAACA71DC9A5,
        0xA6A2506687956571,
        0xAD87A3535C49EF28,
        0x32D892FAD841C342,
        0x7127512F72F27CCE,
        0x56D984989527C8D6,
        0xDFD22BEECA90A3F1,
        0x318F7823AA610802,
        0x59B30388AB4E323B,
        0x18C04F4548D909B9,
    ]
    with self.cached_session():
      input_tensor = constant_op.constant(inputs, dtype=dtypes.string)
      for num_buckets in (
          1,
          2,
          16,
          1 << 20,
          1 << 62,
          10,
          1000003,
          (1 << 63) - 1,
      ):
        with self.subTest(num_buckets=num_buckets):
          output = string_ops.string_to_hash_bucket_strong(
              input_tensor, num_buckets, key=key
          )
          expected = [
              expected_hash % num_buckets for expected_hash in expected_hashes
          ]
          self.assertAllEqual(expected, self.evaluate(output))

      empty = constant_op.constant([], dtype=dtypes.string)
      for num_buckets in (10, 16):
        with self.subTest(empty_num_buckets=num_buckets):
          self.assertAllEqual(
              [],
              self.evaluate(
                  string_ops.string_to_hash_bucket_strong(
                      empty, num_buckets, key=key
                  )
              ),
          )

      matrix = constant_op.constant(
          [[b'a\x00b', b'a\x00c']], dtype=dtypes.string
      )
      self.assertAllEqual(
          [[0x56D984989527C8D6 % 16, 0xDFD22BEECA90A3F1 % 16]],
          self.evaluate(
              string_ops.string_to_hash_bucket_strong(matrix, 16, key=key)
          ),
      )

  def testStringToHashBucketsStrongInvalidKey(self):
    with self.cached_session():
      input_string = constant_op.constant(['a', 'b', 'c'])
      with self.assertRaisesOpError('Key must have 2 elements'):
        string_ops.string_to_hash_bucket_strong(
            input_string, 10, key=[98765]).eval()


if __name__ == '__main__':
  test.main()
