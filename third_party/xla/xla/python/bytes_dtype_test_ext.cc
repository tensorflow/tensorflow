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

#include <Python.h>

#include <cstddef>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/cord_test_helpers.h"
#include "absl/strings/string_view.h"
#include "nanobind/nanobind.h"
#include "nanobind/stl/vector.h"  // IWYU pragma: keep
#include "xla/python/bytes_dtype.h"
#include "xla/python/ifrt/dtype.h"
#include "xla/python/nb_numpy.h"
#include "xla/python/types.h"

namespace xla {
namespace {

namespace nb = ::nanobind;

absl::Cord MakeCordFromChunks(const std::vector<nb::bytes>& chunks) {
  std::vector<absl::string_view> views;
  views.reserve(chunks.size());
  for (const nb::bytes& chunk : chunks) {
    views.push_back(absl::string_view(chunk.c_str(), chunk.size()));
  }
  return absl::MakeFragmentedCord(views);
}

std::size_t CordChunkCount(const std::vector<nb::bytes>& chunks) {
  absl::Cord cord = MakeCordFromChunks(chunks);
  return static_cast<std::size_t>(
      std::distance(cord.chunk_begin(), cord.chunk_end()));
}

nb::bytes CordToPyBytesWrapper(const std::vector<nb::bytes>& chunks) {
  PyObject* obj = CordToPyBytes(MakeCordFromChunks(chunks));
  if (obj == nullptr) {
    throw nb::python_error();
  }
  return nb::steal<nb::bytes>(obj);
}

void FillBytesNumpyArrayWrapper(
    const std::vector<std::vector<nb::bytes>>& elements, nb_numpy_ndarray arr) {
  std::vector<absl::Cord> cords;
  cords.reserve(elements.size());
  for (const auto& chunks : elements) {
    cords.push_back(MakeCordFromChunks(chunks));
  }
  absl::Status status = FillBytesNumpyArray(cords, arr);
  if (!status.ok()) {
    if (status.code() == absl::StatusCode::kInvalidArgument) {
      throw nb::value_error(std::string(status.message()).c_str());
    }
    throw std::runtime_error(std::string(status.message()));
  }
}

nb_dtype IfrtKBytesToNbDtype() {
  absl::StatusOr<nb_dtype> result =
      IfrtDtypeToNbDtype(ifrt::DType(ifrt::DType::kBytes));
  if (!result.ok()) {
    throw std::runtime_error(std::string(result.status().message()));
  }
  return *result;
}

bool NbDtypeToIfrtIsKBytes(const nb_dtype& dtype) {
  absl::StatusOr<ifrt::DType> result = DtypeToIfRtDType(dtype);
  if (!result.ok()) {
    throw std::runtime_error(std::string(result.status().message()));
  }
  return result->kind() == ifrt::DType::kBytes;
}

NB_MODULE(bytes_dtype_test_ext, m) {
  ExportBytesDType(m);
  m.def("bytes_dtype_fn", &BytesDType);
  m.def(
      "is_bytes_dtype", [](nb::handle h) { return IsBytesDType(h.ptr()); },
      nb::arg("h").none());
  m.def("is_bytes_nb_dtype",
        [](const nb_dtype& dtype) { return IsBytesDType(dtype); });
  m.def("is_bytes_dtype_null", []() { return IsBytesDType(nullptr); });
  m.def("cord_chunk_count", &CordChunkCount);
  m.def("cord_to_py_bytes", &CordToPyBytesWrapper);
  m.def("fill_bytes_numpy_array", &FillBytesNumpyArrayWrapper);
  m.def("ifrt_kbytes_to_nb_dtype", &IfrtKBytesToNbDtype);
  m.def("nb_dtype_to_ifrt_is_kbytes", &NbDtypeToIfrtIsKBytes);
}

}  // namespace
}  // namespace xla
