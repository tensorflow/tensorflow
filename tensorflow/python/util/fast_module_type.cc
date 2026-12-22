/* Copyright 2021 The TensorFlow Authors. All Rights Reserved.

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
#include <new>
#include <utility>
#include <vector>

// clang-format off
// These headers must be at the top, before including Python.h header
// Otherwise, we get C2039 on MSVC due to 'copysign'
#include "absl/log/check.h"
#include "pybind11/complex.h"  // from @pybind11
#include "pybind11/pybind11.h"  // from @pybind11
// clang-format on

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/synchronization/mutex.h"

namespace py = pybind11;

// Byte offset of FastModuleFields within a FastModuleObject, computed at
// module initialization from PyModule_Type.tp_basicsize so it adapts to
// PyModuleObject layout changes across Python versions and build modes.
static size_t fast_module_fields_offset = 0;

struct FastModuleFields {
  // A cache that helps reduce attribute lookup overhead.
  absl::flat_hash_map<PyObject*, PyObject*> attr_map ABSL_GUARDED_BY(mutex);
  // pointer to the external getattribute function
  PyObject* cb_getattribute = nullptr;
  // pointer to the external getattr function
  PyObject* cb_getattr = nullptr;
  // mutex to protect attr_map
  absl::Mutex mutex;
};

struct FastModuleObject {
  FastModuleObject() = delete;
  ~FastModuleObject() = delete;
  static FastModuleObject *UncheckedCast(PyObject *obj);
  FastModuleFields* fields() {
    return std::launder(reinterpret_cast<FastModuleFields*>(
        reinterpret_cast<char*>(this) + fast_module_fields_offset));
  }
};

static PyObject *FastModule_new(PyTypeObject *subtype, PyObject *args,
                                PyObject *kwds) {
  PyObject *obj = PyModule_Type.tp_new(subtype, args, kwds);
  if (obj == nullptr) return nullptr;
  new (reinterpret_cast<char*>(obj) + fast_module_fields_offset)
      FastModuleFields();
  return obj;
}

static int FastModule_traverse(PyObject *self, visitproc visit, void *arg) {
  if (int super_result = PyModule_Type.tp_traverse(self, visit, arg) != 0) {
    return super_result;
  }
  FastModuleFields* fields = FastModuleObject::UncheckedCast(self)->fields();
  {
    absl::MutexLock lock(fields->mutex);
    for (auto& it : fields->attr_map) {
      Py_VISIT(it.first);
      Py_VISIT(it.second);
    }
    // Visit the callbacks to ensure the GC tracks them and detects cycles.
    Py_VISIT(fields->cb_getattribute);
    Py_VISIT(fields->cb_getattr);
  }
  return 0;
}

// Parses the input as a callable and checks the result.
static PyObject *ParseFunc(PyObject *args) {
  PyObject *func;
  if (!PyArg_ParseTuple(args, "O:set_callback", &func)) return nullptr;
  if (!PyCallable_Check(func)) {
    PyErr_SetString(PyExc_TypeError, "input args must be callable");
    return nullptr;
  }
  Py_INCREF(func);  // Add a reference to new callback
  return func;
}

// Sets the pointer 'cb_getattribute' in the FastModuleObject object
// corresponding to 'self'.
static PyObject *SetGetattributeCallback(PyObject *self, PyObject *args) {
  PyObject *func = ParseFunc(args);
  if (func == nullptr) return nullptr;
  FastModuleFields* fields = FastModuleObject::UncheckedCast(self)->fields();
  PyObject* old_func = nullptr;
  {
    absl::MutexLock lock(fields->mutex);
    old_func = fields->cb_getattribute;
    fields->cb_getattribute = func;
  }
  Py_XDECREF(old_func);
  Py_RETURN_NONE;
}

// Sets the pointer 'cb_getattr' in the FastModuleObject object
// corresponding to 'self'.
static PyObject *SetGetattrCallback(PyObject *self, PyObject *args) {
  PyObject *func = ParseFunc(args);
  if (func == nullptr) return nullptr;
  FastModuleFields* fields = FastModuleObject::UncheckedCast(self)->fields();
  PyObject* old_func = nullptr;
  {
    absl::MutexLock lock(fields->mutex);
    old_func = fields->cb_getattr;
    fields->cb_getattr = func;
  }
  Py_XDECREF(old_func);
  Py_RETURN_NONE;
}

// Inserts or updates a key-value pair in the cache 'attr_map'
// of the FastModuleObject object corresponding to 'self'.
static PyObject *FastDictInsert(FastModuleObject *self, PyObject *args) {
  PyObject *name, *value;
  if (!PyArg_ParseTuple(args, "OO", &name, &value)) {
    PyErr_SetString(PyExc_TypeError, "_fastdict_insert: incorrect inputs");
    return nullptr;
  }
  FastModuleFields* fields = self->fields();
  Py_INCREF(value);
  PyObject* to_decref = nullptr;
  {
    absl::MutexLock lock(fields->mutex);
    auto& attr_map = fields->attr_map;
    if (auto [it, inserted] = attr_map.emplace(name, value); inserted) {
      Py_INCREF(name);
    } else {
      to_decref = it->second;
      it->second = value;
    }
  }
  Py_XDECREF(to_decref);

  // Properly handle returning Py_None
  Py_RETURN_NONE;
}

// Gets a value from a key in the cache 'attr_map'
// of the FastModuleObject object corresponding to 'self'.
static PyObject *FastDictGet(FastModuleObject *self, PyObject *args) {
  PyObject *name;
  if (!PyArg_ParseTuple(args, "O", &name)) {
    PyErr_SetString(PyExc_TypeError, "_fastdict_get: incorrect inputs");
    return nullptr;
  }
  FastModuleFields* fields = self->fields();
  {
    absl::MutexLock lock(fields->mutex);
    auto& attr_map = fields->attr_map;
    if (auto it = attr_map.find(name); it != attr_map.end()) {
      Py_INCREF(it->second);
      return it->second;
    }
  }
  // Copied from CPython's moduleobject.c
  PyErr_Format(PyExc_KeyError, "module has no attribute '%U'", name);
  return nullptr;
}

// Gets a value from a key in the cache 'attr_map'
// of the FastModuleObject object corresponding to 'self'.
static PyObject *FastDictPop(FastModuleObject *self, PyObject *args) {
  PyObject *name;
  if (!PyArg_ParseTuple(args, "O", &name)) {
    PyErr_SetString(PyExc_TypeError, "_fastdict_pop: incorrect inputs");
    return nullptr;
  }
  FastModuleFields* fields = self->fields();
  PyObject* key_to_decref = nullptr;
  PyObject* value = nullptr;
  {
    absl::MutexLock lock(fields->mutex);
    auto& attr_map = fields->attr_map;
    if (auto it = attr_map.find(name); it != attr_map.end()) {
      key_to_decref = it->first;
      value = it->second;
      attr_map.erase(it);
    }
  }
  if (value) {
    Py_DECREF(key_to_decref);
    return value;
  }
  // Copied from CPython's moduleobject.c
  PyErr_Format(PyExc_KeyError, "module has no attribute '%U'", name);
  return nullptr;
}

// Returns true if a key exists in the cache 'attr_map'
// of the FastModuleObject object corresponding to 'self',
// otherwise returns false.
static PyObject *FastDictContains(FastModuleObject *self, PyObject *args) {
  PyObject *name;
  if (!PyArg_ParseTuple(args, "O", &name)) {
    PyErr_SetString(PyExc_TypeError, "_fastdict_key_in: incorrect inputs");
    return nullptr;
  }
  FastModuleFields* fields = self->fields();
  bool result;
  {
    absl::MutexLock lock(fields->mutex);
    const auto& attr_map = fields->attr_map;
    result = attr_map.contains(name);
  }
  if (result) {
    // Properly handle returning Py_True
    Py_RETURN_TRUE;
  }
  // Properly handle returning Py_False
  Py_RETURN_FALSE;
}

// Calls a function 'func' with inputs 'self' and 'args'.
static PyObject *CallFunc(FastModuleObject *self, PyObject *args,
                          PyObject *func) {
  if (func == nullptr) {
    PyErr_SetString(PyExc_NameError,
                    "Attempting to call a callback that was not defined");
    return nullptr;
  }
  PyObject *name;
  if (!PyArg_ParseTuple(args, "O", &name)) {
    PyErr_SetString(PyExc_TypeError, "CallFunc: incorrect inputs");
    return nullptr;
  }
  PyObject *arglist = Py_BuildValue("(OO)", self, name);
  auto result = PyObject_CallObject(func, arglist);
  Py_DECREF(arglist);
  return result;
}

static PyMethodDef FastModule_methods[] = {
    {"_fastdict_insert", reinterpret_cast<PyCFunction>(FastDictInsert),
     METH_VARARGS, "Registers a method to the fast lookup table."},
    {"_fastdict_get", reinterpret_cast<PyCFunction>(FastDictGet), METH_VARARGS,
     "Gets a method from the fast lookup table."},
    {"_fastdict_pop", reinterpret_cast<PyCFunction>(FastDictPop), METH_VARARGS,
     "Removes a method in the fast lookup table."},
    {"_fastdict_key_in", reinterpret_cast<PyCFunction>(FastDictContains),
     METH_VARARGS, "Checks if a method exists in the fast lookup table."},
    {"set_getattribute_callback", SetGetattributeCallback, METH_VARARGS,
     "Defines the callback function to replace __getattribute__"},
    {"set_getattr_callback", SetGetattrCallback, METH_VARARGS,
     "Defines the callback function to replace __getattr__"},
    {nullptr, nullptr, 0, nullptr},
};

// Attempts to get the attribute based on 'name' as the key in cache 'attr_map'
// of the FastModuleObject object corresponding to 'module'.
// If the lookup fails in the cache, either uses
// a user-defined callback 'cb_getattribute'
// or the default 'tp_getattro' function to look for the attribute.
static PyObject *FastTpGetattro(PyObject *module, PyObject *name) {
  FastModuleObject *fast_module = FastModuleObject::UncheckedCast(module);
  FastModuleFields* fields = fast_module->fields();
  {
    absl::MutexLock lock(fields->mutex);
    auto& attr_map = fields->attr_map;
    // If the attribute lookup is successful in the cache, directly return it.
    if (auto it = attr_map.find(name); it != attr_map.end()) {
      PyObject* value = it->second;
      Py_INCREF(value);
      return value;
    }
  }
  PyObject *arglist = Py_BuildValue("(O)", name);
  PyObject *result;
  PyObject* cb_getattribute = nullptr;
  {
    absl::MutexLock lock(fields->mutex);
    cb_getattribute = fields->cb_getattribute;
    Py_XINCREF(cb_getattribute);
  }
  // Prefer the customized callback function over the default function.
  if (cb_getattribute != nullptr) {
    result = CallFunc(fast_module, arglist, cb_getattribute);
    Py_DECREF(cb_getattribute);
  } else {
    result = PyModule_Type.tp_getattro(module, name);
  }
  // Return result if it's found
  if (result != nullptr) {
    Py_DECREF(arglist);
    return result;
  }
  // If the default lookup fails and an AttributeError is raised,
  // clear the error status before using the __getattr__ callback function.
  auto is_error = PyErr_Occurred();
  PyObject* cb_getattr = nullptr;
  if (is_error && PyErr_ExceptionMatches(PyExc_AttributeError)) {
    absl::MutexLock lock(fields->mutex);
    cb_getattr = fields->cb_getattr;
    Py_XINCREF(cb_getattr);
  }
  if (cb_getattr != nullptr) {
    PyErr_Clear();
    result = CallFunc(fast_module, arglist, cb_getattr);
    Py_DECREF(cb_getattr);
  }
  // If all options were used up
  Py_DECREF(arglist);
  return result;
}

// Customized destructor for FastModuleType.tp_dealloc
// In addition to default behavior it also clears up the contents in attr_map.
static void FastModuleObjectDealloc(PyObject *module) {
  FastModuleFields* fields = FastModuleObject::UncheckedCast(module)->fields();
  std::vector<std::pair<PyObject*, PyObject*>> items;
  {
    absl::MutexLock lock(fields->mutex);
    items.reserve(fields->attr_map.size());
    for (auto [key, value] : fields->attr_map) {
      items.push_back({key, value});
    }
    fields->attr_map.~flat_hash_map<PyObject*, PyObject*>();
  }
  for (auto [key, value] : items) {
    Py_DECREF(key);
    Py_DECREF(value);
  }
  fields->mutex.~Mutex();
  Py_XDECREF(fields->cb_getattribute);
  Py_XDECREF(fields->cb_getattr);
  Py_TYPE(module)->tp_free(module);
}

static PyTypeObject FastModuleType = []() {
  PyTypeObject obj = {PyVarObject_HEAD_INIT(&PyType_Type, 0)};
  obj.tp_name = "fast_module_type.FastModuleType";
  // Set dynamically in PYBIND11_MODULE once PyModule_Type.tp_basicsize is
  // known.
  obj.tp_basicsize = 0;
  obj.tp_itemsize = 0;
  obj.tp_dealloc = FastModuleObjectDealloc;
  obj.tp_getattro = FastTpGetattro;
  obj.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HAVE_GC;
  obj.tp_doc = "FastModuleType objects";
  obj.tp_methods = FastModule_methods;
  obj.tp_traverse = reinterpret_cast<traverseproc>(FastModule_traverse);
  obj.tp_new = reinterpret_cast<newfunc>(FastModule_new);
  return obj;
}();

// Returns true if the type of 'obj' or any of its parent class
// is equal to 'target'. Otherwise returns false.
bool IsAnyBaseSameType(const PyObject *obj, const PyTypeObject *target) {
  auto *tp = Py_TYPE(obj);
  while (true) {
    if (tp == target) return true;
    // If the default type is found, there is no need to search further
    if (tp == &PyBaseObject_Type) break;
    tp = tp->tp_base;
  }
  return false;
}

// Casts 'obj' to 'FastModuleObject *'.
// Conducts a check only in non-optimized builds.
FastModuleObject *FastModuleObject::UncheckedCast(PyObject *obj) {
  DCHECK(IsAnyBaseSameType(obj, &FastModuleType));
  return reinterpret_cast<FastModuleObject *>(obj);
}

PYBIND11_MODULE(fast_module_type, m) {
  constexpr size_t kAlign = alignof(FastModuleFields);
  const size_t base_size = static_cast<size_t>(PyModule_Type.tp_basicsize);
  fast_module_fields_offset = (base_size + kAlign - 1) & ~(kAlign - 1);
  FastModuleType.tp_basicsize = static_cast<Py_ssize_t>(
      fast_module_fields_offset + sizeof(FastModuleFields));
  FastModuleType.tp_base = &PyModule_Type;
  FastModuleType.tp_setattro = [](PyObject* module, PyObject* name,
                                  PyObject* value) -> int {
    FastModuleFields* fields =
        FastModuleObject::UncheckedCast(module)->fields();
    PyObject* to_decref = nullptr;

    if (value == nullptr) {
      PyObject* key_to_decref = nullptr;
      {
        absl::MutexLock lock(fields->mutex);
        auto& attr_map = fields->attr_map;
        if (auto it = attr_map.find(name); it != attr_map.end()) {
          key_to_decref = it->first;
          to_decref = it->second;
          attr_map.erase(it);
        }
      }
      Py_XDECREF(key_to_decref);
      Py_XDECREF(to_decref);
      return PyObject_GenericSetAttr(module, name, value);
    }

    Py_INCREF(value);
    {
      absl::MutexLock lock(fields->mutex);
      auto& attr_map = fields->attr_map;
      if (auto [it, inserted] = attr_map.emplace(name, value); inserted) {
        Py_INCREF(name);
      } else {
        to_decref = it->second;
        it->second = value;
      }
    }
    Py_XDECREF(to_decref);
    int status = PyObject_GenericSetAttr(module, name, value);
    if (status < 0) {
      PyObject* key_to_decref = nullptr;
      PyObject* val_to_decref = nullptr;
      {
        absl::MutexLock lock(fields->mutex);
        auto& attr_map = fields->attr_map;
        if (auto it = attr_map.find(name); it != attr_map.end()) {
          key_to_decref = it->first;
          val_to_decref = it->second;
          attr_map.erase(it);
        }
      }
      Py_XDECREF(key_to_decref);
      Py_XDECREF(val_to_decref);
    }
    return status;
  };

  m.doc() = R"pbdoc(
    fast_module_type
    -----
  )pbdoc";
  // Use getter function to hold attributes rather than pybind11's m.attr due to
  // b/145559202.
  m.def(
      "get_fast_module_type_class",
      []() {
        return py::cast<py::object>(
            reinterpret_cast<PyObject *>(&FastModuleType));
      },
      py::return_value_policy::reference);
}
