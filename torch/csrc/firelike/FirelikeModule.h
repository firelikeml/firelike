#pragma once

#include <torch/csrc/python_headers.h>

namespace firelike {

// Initialize the native firelike._C._firelike submodule
void initFirelikeBindings(PyObject* module);

// Fast C++ check used inside THPVariable_to to intercept x.to(multiDevice(...))
bool isMultiDeviceObject(PyObject* obj);

// Dispatch x.to(multiDevice(...)) from C++ THPVariable_to
PyObject* dispatchToMultiDevice(
    PyObject* self,
    PyObject* device_obj,
    PyObject* dtype_obj,
    bool non_blocking);

} // namespace firelike
