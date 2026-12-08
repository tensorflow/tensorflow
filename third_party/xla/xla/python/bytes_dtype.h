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

#ifndef XLA_PYTHON_BYTES_DTYPE_H_
#define XLA_PYTHON_BYTES_DTYPE_H_

#include <Python.h>

#include "absl/status/status.h"
#include "absl/strings/cord.h"
#include "absl/types/span.h"
#include "nanobind/nanobind.h"
#include "xla/python/nb_numpy.h"

namespace xla {

// Returns the process-global singleton NumPy BytesDType descriptor
// (variable-length raw bytes elements stored as refcounted PyBytesObject
// pointers). Safe across separate extension DSOs. Caller must hold the GIL.
nb_dtype BytesDType();

// Exports `bytes_dtype` and its pickle reconstruction hook on `m`. Must be
// called from the primary extension module that owns the dtype (e.g. `_jax`).
// Caller must hold the GIL.
void ExportBytesDType(nanobind::module_& m);

// Returns true if `descr` is an instance of BytesDType. Caller must hold the
// GIL.
bool IsBytesDType(PyObject* descr);
bool IsBytesDType(const nb_dtype& dtype);

// Converts `cord` to a new Python `bytes` object with a single allocation and
// chunk copy (no UTF-8 validation, no Cord::Flatten). Caller must hold the GIL.
PyObject* CordToPyBytes(const absl::Cord& cord);

// Fills a writeable, C-contiguous BytesDType NumPy array whose element count
// matches `contents.size()`. Returns InvalidArgumentError if any precondition
// is violated. Caller must hold the GIL.
absl::Status FillBytesNumpyArray(absl::Span<const absl::Cord> contents,
                                 nb_numpy_ndarray& value);

}  // namespace xla

#endif  // XLA_PYTHON_BYTES_DTYPE_H_
