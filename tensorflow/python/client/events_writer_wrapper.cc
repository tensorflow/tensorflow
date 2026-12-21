/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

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

#include <stdexcept>
#include <string>

#include "absl/status/status.h"
#include "pybind11/attr.h"
#include "pybind11/pybind11.h"
#include "tensorflow/core/util/events_writer.h"

namespace py = pybind11;

PYBIND11_MODULE(_pywrap_events_writer, m, pybind11::mod_gil_not_used()) {
  py::class_<absl::Status>(m, "Status", py::module_local())
      .def("ok", &absl::Status::ok)
      .def("message", [](const absl::Status& s) {
        return std::string(s.message());
      });

  py::class_<tensorflow::EventsWriter>(m, "EventsWriter")
      .def(py::init<const std::string&>())
      .def("InitWithSuffix", &tensorflow::EventsWriter::InitWithSuffix)
      .def("FileName", &tensorflow::EventsWriter::FileName)
      .def("_WriteSerializedEvent",
           &tensorflow::EventsWriter::WriteSerializedEvent)
      .def("Flush", &tensorflow::EventsWriter::Flush)
      .def("Close", &tensorflow::EventsWriter::Close)
      .def("WriteEvent",
           [](tensorflow::EventsWriter& self, const py::object& obj) {
             // Verify the object has a DESCRIPTOR matching tensorflow.Event
             if (!py::hasattr(obj, "DESCRIPTOR") ||
                 obj.attr("DESCRIPTOR").attr("full_name").cast<std::string>() !=
                     "tensorflow.Event") {
               throw std::invalid_argument(
                   "Expected a tensorflow.Event protobuf object.");
             }
             self.WriteSerializedEvent(
                 obj.attr("SerializeToString")().cast<std::string>());
           });
}

