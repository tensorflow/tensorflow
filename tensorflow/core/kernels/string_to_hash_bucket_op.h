/* Copyright 2015 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef TENSORFLOW_CORE_KERNELS_STRING_TO_HASH_BUCKET_OP_H_
#define TENSORFLOW_CORE_KERNELS_STRING_TO_HASH_BUCKET_OP_H_

#include <cstdint>
#include <cstring>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/op_requires.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/lib/core/errors.h"
#include "tensorflow/core/lib/core/status.h"
#include "tensorflow/core/platform/macros.h"
#include "tensorflow/core/platform/tstring.h"

namespace tensorflow {

template <uint64_t hash(const uint64_t (&)[2], absl::string_view)>
class StringToKeyedHashBucketOp : public OpKernel {
 public:
  explicit StringToKeyedHashBucketOp(OpKernelConstruction* ctx)
      : OpKernel(ctx) {
    OP_REQUIRES_OK(ctx, ctx->GetAttr("num_buckets", &num_buckets_));
    OP_REQUIRES(ctx, num_buckets_ >= 1,
                absl::InvalidArgumentError("num_buckets must be >= 1"));

    std::vector<int64_t> key;
    OP_REQUIRES_OK(ctx, ctx->GetAttr("key", &key));
    OP_REQUIRES(ctx, key.size() == 2,
                absl::InvalidArgumentError("Key must have 2 elements"));
    std::memcpy(key_, key.data(), sizeof(key_));
  }

  void Compute(OpKernelContext* context) override {
    const Tensor& input_tensor = context->input(0);
    const auto input_flat = input_tensor.flat<tstring>();

    Tensor* output_tensor = nullptr;
    OP_REQUIRES_OK(context, context->allocate_output(0, input_tensor.shape(),
                                                     &output_tensor));
    auto output_flat = output_tensor->flat<int64_t>();

    const tstring* const in = input_flat.data();
    int64_t* const out = output_flat.data();
    const int64_t n = input_flat.size();
    const uint64_t key[2] = {key_[0], key_[1]};
    const uint64_t num_buckets = static_cast<uint64_t>(num_buckets_);
    // The op definition and constructor enforce num_buckets >= 1, so
    // num_buckets is in the positive range of int64 and casting the resulting
    // bucket_id from uint64 to int64 is safe.
    if ((num_buckets & (num_buckets - 1)) == 0) {
      const uint64_t mask = num_buckets - 1;
      for (int64_t i = 0; i < n; ++i) {
        const uint64_t input_hash =
            hash(key, absl::string_view(in[i].data(), in[i].size()));
        out[i] = static_cast<int64_t>(input_hash & mask);
      }
    } else {
      for (int64_t i = 0; i < n; ++i) {
        const uint64_t input_hash =
            hash(key, absl::string_view(in[i].data(), in[i].size()));
        out[i] = static_cast<int64_t>(input_hash % num_buckets);
      }
    }
  }

 private:
  int64_t num_buckets_;
  uint64_t key_[2];

  StringToKeyedHashBucketOp(const StringToKeyedHashBucketOp&) = delete;
  void operator=(const StringToKeyedHashBucketOp&) = delete;
};

}  // namespace tensorflow

#endif  // TENSORFLOW_CORE_KERNELS_STRING_TO_HASH_BUCKET_OP_H_
