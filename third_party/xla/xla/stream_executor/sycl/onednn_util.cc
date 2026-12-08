/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/stream_executor/sycl/onednn_util.h"

#include <string>

// clang-format off
#include <sycl/sycl.hpp>  // NOLINT
// clang-format on

#include "absl/base/const_init.h"
#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "dnnl.hpp"
#include "dnnl_sycl.hpp"
#include "xla/primitive_util.h"
#include "xla/stream_executor/sycl/sycl_gpu_runtime.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/util/env_var.h"
#include "tsl/platform/str_util.h"

namespace stream_executor {
namespace sycl {

static absl::Mutex engine_map_mutex(absl::kConstInit);

dnnl::memory::dims ComputeRowMajorStrides(
    const dnnl::memory::dims& dims_tf_order) {
  CHECK_GT(dims_tf_order.size(), 0);
  dnnl::memory::dims strides(dims_tf_order.size(), 1);
  for (int d = strides.size() - 2; d >= 0; d--) {
    strides[d] = strides[d + 1] * dims_tf_order[d + 1];
  }
  return strides;
}

dnnl::engine FindOrCreateEngine(::sycl::queue* stream) {
  static absl::NoDestructor<absl::flat_hash_map<::sycl::queue*, dnnl::engine>>
      stream_engine_map;

  {
    absl::ReaderMutexLock lock(&engine_map_mutex);
    if (auto it = stream_engine_map->find(stream);
        it != stream_engine_map->end()) {
      return it->second;
    }
  }

  absl::MutexLock lock(&engine_map_mutex);
  auto [it, inserted] = stream_engine_map->try_emplace(
      stream, dnnl::sycl_interop::make_engine(stream->get_device(),
                                              stream->get_context()));
  return it->second;
}

absl::StatusOr<dnnl::engine> GetEngineForDevice(int device_ordinal) {
  static absl::Mutex mutex(absl::kConstInit);
  static absl::NoDestructor<absl::flat_hash_map<int, dnnl::engine>>
      device_engine_map ABSL_GUARDED_BY(mutex);

  absl::MutexLock lock(mutex);
  if (auto it = device_engine_map->find(device_ordinal);
      it != device_engine_map->end()) {
    return it->second;
  }
  ABSL_ASSIGN_OR_RETURN(::sycl::device device,
                   SyclDevicePool::GetDevice(device_ordinal));
  ABSL_ASSIGN_OR_RETURN(const ::sycl::context& context,
                   SyclDevicePool::GetDeviceContext());
  try {
    auto [it, inserted] = device_engine_map->try_emplace(
        device_ordinal, dnnl::sycl_interop::make_engine(device, context));
    return it->second;
  } catch (const dnnl::error& e) {
    return absl::InternalError(
        absl::StrCat("Failed to create oneDNN engine for device ",
                     device_ordinal, ": ", e.message));
  }
}

dnnl::fpmath_mode GetFP32MathMode() {
  // TODO (intel-tf): Add support to check for GPU capability for FP32,
  // TF32 and BF32 math mode.
  return dnnl::fpmath_mode::strict;
}

dnnl::memory CreateDnnlMemory(const dnnl::memory::desc& md,
                              const dnnl::engine& engine, void* data_handle) {
  // TODO(intel-tf): Return absl::StatusOr
  CHECK(engine.get_kind() == dnnl::engine::kind::gpu);
  auto kind = dnnl::sycl_interop::memory_kind::usm;
  if (data_handle == nullptr) {
    return dnnl::sycl_interop::make_memory(md, engine, kind,
                                           DNNL_MEMORY_ALLOCATE);
  } else {
    return dnnl::sycl_interop::make_memory(md, engine, kind, data_handle);
  }
}

absl::StatusOr<dnnl::memory::data_type> ToOneDnnDataType(
    xla::PrimitiveType xla_type) {
  switch (xla_type) {
    case xla::PrimitiveType::F16:
      return dnnl::memory::data_type::f16;
    case xla::PrimitiveType::BF16:
      return dnnl::memory::data_type::bf16;
    case xla::PrimitiveType::F32:
      return dnnl::memory::data_type::f32;
    case xla::PrimitiveType::F64:
      return dnnl::memory::data_type::f64;
    case xla::PrimitiveType::S8:
      return dnnl::memory::data_type::s8;
    case xla::PrimitiveType::U8:
      return dnnl::memory::data_type::u8;
    case xla::PrimitiveType::S32:
      return dnnl::memory::data_type::s32;
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported element type: ",
          xla::primitive_util::LowercasePrimitiveTypeName(xla_type)));
  }
}

absl::StatusOr<dnnl::memory::data_type> ToOneDnnDataType(
    dnn::DataType dnn_type) {
  switch (dnn_type) {
    case dnn::DataType::kHalf:
      return dnnl::memory::data_type::f16;
    case dnn::DataType::kBF16:
      return dnnl::memory::data_type::bf16;
    case dnn::DataType::kFloat:
      return dnnl::memory::data_type::f32;
    case dnn::DataType::kDouble:
      return dnnl::memory::data_type::f64;
    case dnn::DataType::kInt8:
      return dnnl::memory::data_type::s8;
    case dnn::DataType::kInt32:
      return dnnl::memory::data_type::s32;
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported DNN datatype: ", dnn::DataType_Name(dnn_type)));
  }
}

}  // namespace sycl
}  // namespace stream_executor
