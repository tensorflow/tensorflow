/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/service/cpu/onednn_memory_util.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "oneapi/dnnl/dnnl.hpp"
#include "xla/literal.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace xla {
namespace cpu {

// Put structure definition together with dependant code
// to simplify consistency maintenance.
struct MemrefInfoPOD {
  int64_t dtype;
  int64_t rank;
  const void* data;
  int64_t unused;  // This unused value pads the struct to align with a 64-byte
                   // cacheline
  int64_t dims[kOneDnnMaxNDims];
  int64_t strides[kOneDnnMaxNDims];
};

MemrefInfoHandler CreateMemrefFromShape(const Shape& shape, const void* buf) {
  MemrefInfoHandler result(new MemrefInfoPOD);
  result->dtype = shape.element_type();
  result->rank = shape.dimensions().size();
  auto dimensions = shape.dimensions();
  absl::c_copy(dimensions, absl::MakeSpan(result->dims).begin());

  int64_t stride = 1;
  for (int i : shape.layout().minor_to_major()) {
    result->strides[i] = stride;
    stride *= dimensions.at(i);
  }
  result->data = buf;
  return result;
}

MemrefInfoHandler CreateMemrefInfoFromLiteral(const Literal* literal) {
  const auto& shape = literal->shape();
  return CreateMemrefFromShape(shape, literal->untyped_data());
}

std::pair<std::vector<int64_t>, std::vector<int64_t>> GetDimsStrides(
    const Shape& shape) {
  // oneDNN handles scalar as a vector of size 1.
  const bool is_scalar = shape.dimensions().empty();
  int64_t rank = is_scalar ? 1 : shape.dimensions().size();
  std::vector<int64_t> strides(rank);
  std::vector<int64_t> scalar_shape(1, 1);
  absl::Span<const int64_t> dimensions =
      is_scalar ? scalar_shape : shape.dimensions();
  std::vector<int64_t> dims(dimensions.begin(), dimensions.end());
  if (is_scalar) {
    strides[0] = 1;
  } else {
    int64_t stride = 1;
    for (int i : shape.layout().minor_to_major()) {
      strides.at(i) = stride;
      stride *= dims.at(i);
    }
  }
  return std::make_pair(dims, strides);
}

MemrefInfo::MemrefInfo(void* pod_data)
    : pod_(reinterpret_cast<MemrefInfoPOD*>(pod_data)) {
  // TODO(intel-tf): verify pod_
}

dnnl::memory::dims MemrefInfo::GetOneDnnDims() const {
  return dnnl::memory::dims(pod_->dims, pod_->dims + pod_->rank);
}

dnnl::memory::dims MemrefInfo::GetOneDnnStrides() const {
  return dnnl::memory::dims(pod_->strides, pod_->strides + pod_->rank);
}

dnnl::memory::data_type MemrefInfo::GetOneDnnDataType() const {
  return ToOneDnnDataType(static_cast<PrimitiveType>(pod_->dtype));
}

dnnl::memory::desc MemrefInfo::GetOneDnnMemDesc() const {
  auto dtype = GetOneDnnDataType();
  auto dims = GetOneDnnDims();
  auto strides = GetOneDnnStrides();
  return dnnl::memory::desc{dims, dtype, strides};
}

void* MemrefInfo::Data() {
  // NOLINTNEXTLINE: For dnnl::memory constructor.
  return const_cast<void*>(pod_->data);
}

void MemrefInfo::Print() {
  std::cout << "Data type: " << pod_->dtype << "\t";
  std::cout << "Rank: " << pod_->rank << "\t";
  std::cout << "Dims: [ ";
  for (int i = 0; i < pod_->rank; ++i) {
    std::cout << pod_->dims[i] << " ";
  }
  std::cout << "]\t";

  std::cout << "Strides: [ ";
  for (int i = 0; i < pod_->rank; ++i) {
    std::cout << pod_->strides[i] << " ";
  }
  std::cout << "]\n";
}

int64_t MemrefInfo::GetChannels() const { return pod_->dims[pod_->rank - 1]; }

int64_t MemrefInfo::GetRank() const { return pod_->rank; }

absl::StatusOr<dnnl::memory::desc> TransposeLastTwoDims(
    const dnnl::memory::desc& md) {
  int64_t ndims = md.get_ndims();
  if (ndims < 2) {
    return absl::InvalidArgumentError("Requires at least 2D shape.");
  }
  std::vector<int> permutation(ndims);
  absl::c_iota(permutation, 0);
  std::swap(permutation[ndims - 1], permutation[ndims - 2]);
  return md.permute_axes(permutation);
}

dnnl::memory::desc ShapeToMemDesc(const Shape& shape) {
  auto [dims, strides] = GetDimsStrides(shape);
  if (dims.empty()) {
    return dnnl::memory::desc{};
  }
  auto dt = ToOneDnnDataType(static_cast<PrimitiveType>(shape.element_type()));
  return dnnl::memory::desc(dims, dt, strides);
}

Shape MemDescToXlaShapeFlattened(const dnnl::memory::desc& md) {
  if (md.is_zero()) {
    LOG(FATAL) << "Memory descriptor is zero.";
  }
  auto dtype = md.get_data_type();
  auto element_size = dnnl::memory::data_type_size(dtype);
  int64_t bytes_num = md.get_size();
  auto elements_num = static_cast<int64_t>(bytes_num / element_size);
  return ShapeUtil::MakeShape(ToXlaPrimitiveType(dtype), {elements_num});
}

}  // namespace cpu
}  // namespace xla
