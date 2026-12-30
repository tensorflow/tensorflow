/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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

#include <memory>
#include <string>
#include <utility>
#include <variant>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "pybind11/pybind11.h"  // from @pybind11
#include "tensorflow/core/profiler/rpc/profiler_server.h"
#include "tensorflow/python/lib/core/pybind11_status.h"
#include "tensorflow/python/profiler/internal/profiler_pywrap_impl.h"

namespace py = ::pybind11;

namespace {

using ::tensorflow::profiler::pywrap::ProfilerSessionWrapper;
using ToolOptions =
    absl::flat_hash_map<std::string, std::variant<bool, int, std::string>>;

bool IsPythonFinalizing() {
#if PY_VERSION_HEX >= 0x030D0000
  return Py_IsFinalizing() != 0;
#else
  return _Py_IsFinalizing() != 0;
#endif
}

// Wraps ProfilerSessionWrapper so Python teardown releases the GIL before
// ~ProfilerSession() stops and joins background profiler threads.
class PyProfilerSessionWrapper {
 public:
  PyProfilerSessionWrapper()
      : impl_(std::make_unique<ProfilerSessionWrapper>()) {}

  PyProfilerSessionWrapper(const PyProfilerSessionWrapper&) = delete;
  PyProfilerSessionWrapper& operator=(const PyProfilerSessionWrapper&) = delete;

  ~PyProfilerSessionWrapper() {
    if (impl_ == nullptr) {
      return;
    }
    if (Py_IsInitialized() && !IsPythonFinalizing() && PyGILState_Check()) {
      py::gil_scoped_release release;
      impl_.reset();
    } else {
      impl_.reset();
    }
  }

  ProfilerSessionWrapper& impl() { return *impl_; }

 private:
  std::unique_ptr<ProfilerSessionWrapper> impl_;
};

// These must be called under GIL because it reads Python objects. Reading
// Python objects require GIL because the objects can be mutated by other Python
// threads. In addition, Python objects are reference counted; reading py::dict
// will increase its reference count.
ToolOptions ToolOptionsFromPythonDict(const py::dict& dictionary) {
  ToolOptions map;

  // PyDict_Copy takes a stable snapshot of the options before iteration.
  // This prevents concurrent mutation of the caller's dict from invalidating
  // the iteration on free-threaded Python.
  PyObject* copied = PyDict_Copy(dictionary.ptr());
  if (copied == nullptr) {
    throw py::error_already_set();
  }
  py::dict snapshot = py::reinterpret_steal<py::dict>(copied);

  for (const auto& item : snapshot) {
    std::variant<bool, int, std::string> value;
    try {
      value = item.second.cast<bool>();
    } catch (...) {
      try {
        value = item.second.cast<int>();
      } catch (...) {
        try {
          value = item.second.cast<std::string>();
        } catch (...) {
          continue;
        }
      }
    }
    map.emplace(item.first.cast<std::string>(), value);
  }
  return map;
}

}  // namespace

PYBIND11_MODULE(_pywrap_profiler, m, pybind11::mod_gil_not_used()) {
  py::class_<PyProfilerSessionWrapper> profiler_session_class(
      m, "ProfilerSession");
  profiler_session_class.def(py::init<>())
      .def("start",
           [](PyProfilerSessionWrapper& wrapper, const char* logdir,
              const py::dict& options) {
             absl::Status status;
             ToolOptions tool_options = ToolOptionsFromPythonDict(options);
             {
               py::gil_scoped_release release;
               status = wrapper.impl().Start(logdir, tool_options);
             }
             // Py_INCREF and Py_DECREF must be called holding the GIL.
             tensorflow::MaybeRaiseRegisteredFromStatus(status);
           })
      .def("stop",
           [](PyProfilerSessionWrapper& wrapper) {
             std::string content;
             absl::Status status;
             {
               py::gil_scoped_release release;
               status = wrapper.impl().Stop(&content);
             }
             // Py_INCREF and Py_DECREF must be called holding the GIL.
             tensorflow::MaybeRaiseRegisteredFromStatus(status);
             // The content is not valid UTF-8. It must be converted to bytes.
             return py::bytes(content);
           })
      .def("export_to_tb", [](PyProfilerSessionWrapper& wrapper) {
        absl::Status status;
        {
          py::gil_scoped_release release;
          status = wrapper.impl().ExportToTensorBoard();
        }
        // Py_INCREF and Py_DECREF must be called holding the GIL.
        tensorflow::MaybeRaiseRegisteredFromStatus(status);
      });

  m.def("start_server", [](int port) {
    auto profiler_server = std::make_unique<tsl::profiler::ProfilerServer>();
    profiler_server->StartProfilerServer(port);
    // Intentionally release profiler server. Should transfer ownership to
    // caller instead.
    profiler_server.release();
  });
};
