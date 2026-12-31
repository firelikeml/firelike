#include <torch/csrc/firelike/FirelikeModule.h>

#include <ATen/ATen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>

#ifdef USE_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/FirelikeKernels.h>
#include <c10/cuda/CUDAFunctions.h>
#endif

#include <sstream>
#include <string>
#include <vector>

namespace py = pybind11;

namespace firelike {

namespace {

// Cached Python type pointer for O(1) C++ check in THPVariable_to
static PyObject* g_multi_device_pytype = nullptr;

class MultiDevice {
 public:
  MultiDevice(std::vector<int> device_ids, int64_t shard_dim = 0)
      : logical_devices_(std::move(device_ids)), shard_dim_(shard_dim) {
    TORCH_CHECK(
        !logical_devices_.empty(),
        "firelike.multiDevice requires a non-empty list of GPU indices");
    for (int id : logical_devices_) {
      TORCH_CHECK(id >= 0, "multiDevice GPU indices must be non-negative, got ", id);
    }

#ifdef USE_CUDA
    int phys_count = static_cast<int>(c10::cuda::device_count());
#else
    int phys_count = 0;
#endif
    physical_gpu_count_ = phys_count;
    physical_devices_.reserve(logical_devices_.size());

    if (phys_count > 0) {
      for (int id : logical_devices_) {
        if (id >= phys_count) {
          is_virtual_ = true;
          physical_devices_.push_back(id % phys_count);
        } else {
          physical_devices_.push_back(id);
        }
      }
      // Also mark virtual if duplicate physical GPUs are mapped
      if (!is_virtual_) {
        std::vector<int> sorted = physical_devices_;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
          is_virtual_ = true;
        }
      }
#ifdef USE_CUDA
      p2p_enabled_ = firelike::cuda::md_enable_peer_access(physical_devices_);
      stream_ptrs_ = firelike::cuda::md_create_streams(physical_devices_);
#endif
    } else {
      is_virtual_ = true;
      for (size_t i = 0; i < logical_devices_.size(); ++i) {
        physical_devices_.push_back(-1);
        stream_ptrs_.push_back(0);
      }
    }
  }

  ~MultiDevice() {
#ifdef USE_CUDA
    if (physical_gpu_count_ > 0 && !stream_ptrs_.empty()) {
      firelike::cuda::md_destroy_streams(physical_devices_, stream_ptrs_);
    }
#endif
  }

  MultiDevice(const MultiDevice&) = delete;
  MultiDevice& operator=(const MultiDevice&) = delete;

  const std::vector<int>& devices() const { return logical_devices_; }
  const std::vector<int>& physical_devices() const { return physical_devices_; }
  const std::vector<int64_t>& stream_ptrs() const { return stream_ptrs_; }
  int64_t shard_dim() const { return shard_dim_; }
  size_t num_shards() const { return logical_devices_.size(); }
  bool is_virtual() const { return is_virtual_; }
  bool p2p_enabled() const { return p2p_enabled_; }
  int physical_gpu_count() const { return physical_gpu_count_; }

  void synchronize() const {
#ifdef USE_CUDA
    if (physical_gpu_count_ > 0 && !stream_ptrs_.empty()) {
      firelike::cuda::md_synchronize_streams(physical_devices_, stream_ptrs_);
    }
#endif
  }

  bool equals(const MultiDevice& other) const {
    return logical_devices_ == other.logical_devices_ &&
           shard_dim_ == other.shard_dim_;
  }

  std::string repr() const {
    std::ostringstream oss;
    oss << "multiDevice([";
    for (size_t i = 0; i < logical_devices_.size(); ++i) {
      if (i > 0) oss << ", ";
      oss << logical_devices_[i];
    }
    oss << "], shard_dim=" << shard_dim_;
    if (is_virtual_) {
      oss << ", virtual_on_gpus=" << physical_gpu_count_;
    } else if (p2p_enabled_) {
      oss << ", p2p=True";
    }
    oss << ")";
    return oss.str();
  }

 private:
  std::vector<int> logical_devices_;
  std::vector<int> physical_devices_;
  std::vector<int64_t> stream_ptrs_;
  int64_t shard_dim_{0};
  int physical_gpu_count_{0};
  bool is_virtual_{false};
  bool p2p_enabled_{false};
};

} // namespace

bool isMultiDeviceObject(PyObject* obj) {
  if (!obj || obj == Py_None || !g_multi_device_pytype) {
    return false;
  }
  int res = PyObject_IsInstance(obj, g_multi_device_pytype);
  if (res < 0) {
    PyErr_Clear();
    return false;
  }
  return res == 1;
}

PyObject* dispatchToMultiDevice(
    PyObject* self,
    PyObject* device_obj,
    PyObject* dtype_obj,
    bool non_blocking) {
  PyObject* md_mod = PyImport_ImportModule("firelike.multidevice");
  if (!md_mod) {
    return nullptr;
  }
  PyObject* fn = PyObject_GetAttrString(md_mod, "_tensor_to_multidevice");
  Py_DECREF(md_mod);
  if (!fn) {
    return nullptr;
  }
  PyObject* dtype_arg = dtype_obj ? dtype_obj : Py_None;
  PyObject* nb_arg = non_blocking ? Py_True : Py_False;
  PyObject* result = PyObject_CallFunctionObjArgs(
      fn, self, device_obj, dtype_arg, nb_arg, nullptr);
  Py_DECREF(fn);
  return result;
}

void initFirelikeBindings(PyObject* module) {
  auto m = py::handle(module).cast<py::module>();
  auto fl = m.def_submodule("_firelike", "Firelike native C++/CUDA engine");

  fl.attr("ACT_NONE") = 0;
  fl.attr("ACT_RELU") = 1;
  fl.attr("ACT_GELU_TANH") = 2;
  fl.attr("ACT_SILU") = 3;
  fl.attr("ACT_SIGMOID") = 4;
  fl.attr("ACT_TANH") = 5;

  fl.attr("REDUCE_SUM") = 0;
  fl.attr("REDUCE_MAX") = 1;
  fl.attr("REDUCE_MIN") = 2;
  fl.attr("REDUCE_MEAN") = 3;

  auto md_cls = py::class_<MultiDevice, std::shared_ptr<MultiDevice>>(fl, "_MultiDevice")
      .def(
          py::init<std::vector<int>, int64_t>(),
          py::arg("devices"),
          py::arg("shard_dim") = 0)
      .def_property_readonly("devices", &MultiDevice::devices)
      .def_property_readonly("physical_devices", &MultiDevice::physical_devices)
      .def_property_readonly("stream_ptrs", &MultiDevice::stream_ptrs)
      .def_property_readonly("shard_dim", &MultiDevice::shard_dim)
      .def_property_readonly("num_shards", &MultiDevice::num_shards)
      .def_property_readonly("is_virtual", &MultiDevice::is_virtual)
      .def_property_readonly("p2p_enabled", &MultiDevice::p2p_enabled)
      .def_property_readonly("physical_gpu_count", &MultiDevice::physical_gpu_count)
      .def("synchronize", &MultiDevice::synchronize)
      .def("__len__", &MultiDevice::num_shards)
      .def("__repr__", &MultiDevice::repr)
      .def("__str__", &MultiDevice::repr)
      .def("__eq__", [](const MultiDevice& a, py::object b) {
        if (!py::isinstance<MultiDevice>(b)) return false;
        return a.equals(b.cast<const MultiDevice&>());
      });

  g_multi_device_pytype = md_cls.ptr();
  Py_INCREF(g_multi_device_pytype);

#ifdef USE_CUDA
  py::class_<firelike::cuda::FastGraph>(fl, "FastGraph")
      .def(py::init<>())
      .def("capture_begin", &firelike::cuda::FastGraph::capture_begin)
      .def("capture_end", &firelike::cuda::FastGraph::capture_end)
      .def("replay", &firelike::cuda::FastGraph::replay, py::call_guard<py::gil_scoped_release>())
      .def(
          "replay_n",
          &firelike::cuda::FastGraph::replay_n,
          py::arg("n"),
          py::arg("synchronize") = true,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "copy_and_replay",
          &firelike::cuda::FastGraph::copy_and_replay,
          py::arg("src"),
          py::arg("static_input"))
      .def("synchronize", &firelike::cuda::FastGraph::synchronize, py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("is_captured", &firelike::cuda::FastGraph::is_captured);

  fl.def(
      "fused_affine_act",
      &firelike::cuda::fused_affine_act,
      py::arg("x"),
      py::arg("scale"),
      py::arg("bias"),
      py::arg("act_type") = 0);

  fl.def(
      "fused_elementwise_chain",
      &firelike::cuda::fused_elementwise_chain,
      py::arg("x"),
      py::arg("scales"),
      py::arg("biases"),
      py::arg("act_types"));

  fl.def(
      "fused_bias_act",
      &firelike::cuda::fused_bias_act,
      py::arg("x"),
      py::arg("bias"),
      py::arg("act_type") = 0);

  fl.def(
      "fused_rms_norm",
      &firelike::cuda::fused_rms_norm,
      py::arg("x"),
      py::arg("weight"),
      py::arg("eps") = 1e-6f);

  fl.def(
      "fused_residual_layer_norm",
      &firelike::cuda::fused_residual_layer_norm,
      py::arg("x"),
      py::arg("residual"),
      py::arg("weight"),
      py::arg("bias"),
      py::arg("eps") = 1e-5f);

  fl.def(
      "fused_mlp_forward",
      &firelike::cuda::fused_mlp_forward,
      py::arg("x"),
      py::arg("w1"),
      py::arg("b1"),
      py::arg("w2"),
      py::arg("b2"),
      py::arg("act_type") = 2);

  // Multi-device C++/CUDA collectives & parallel shard dispatchers
  fl.def(
      "md_scatter",
      [](const at::Tensor& x, const MultiDevice& md) {
        return firelike::cuda::md_scatter(
            x, md.physical_devices(), md.stream_ptrs(), md.shard_dim());
      });

  fl.def(
      "md_gather",
      [](const std::vector<at::Tensor>& shards, const MultiDevice& md, const std::string& target) {
        return firelike::cuda::md_gather(
            shards, md.physical_devices(), md.stream_ptrs(), md.shard_dim(), c10::Device(target));
      });

  fl.def(
      "md_all_reduce",
      [](const std::vector<at::Tensor>& shards, const MultiDevice& md, int reduce_op) {
        return firelike::cuda::md_all_reduce(
            shards, md.physical_devices(), md.stream_ptrs(), reduce_op);
      },
      py::arg("shards"),
      py::arg("device"),
      py::arg("reduce_op") = 0);

  fl.def(
      "md_all_gather",
      [](const std::vector<at::Tensor>& shards, const MultiDevice& md) {
        return firelike::cuda::md_all_gather(
            shards, md.physical_devices(), md.stream_ptrs(), md.shard_dim());
      });

  fl.def(
      "md_parallel_fused_affine_act",
      [](const std::vector<at::Tensor>& shards, const MultiDevice& md, float scale, float bias, int act_type) {
        return firelike::cuda::md_parallel_fused_affine_act(
            shards, md.physical_devices(), md.stream_ptrs(), scale, bias, act_type);
      });

  fl.def(
      "md_parallel_fused_chain",
      [](const std::vector<at::Tensor>& shards, const MultiDevice& md,
         const std::vector<float>& scales, const std::vector<float>& biases, const std::vector<int>& act_types) {
        return firelike::cuda::md_parallel_fused_chain(
            shards, md.physical_devices(), md.stream_ptrs(), scales, biases, act_types);
      });

  fl.def(
      "md_parallel_fused_rms_norm",
      [](const std::vector<at::Tensor>& shards, const std::vector<at::Tensor>& weights,
         const MultiDevice& md, float eps) {
        return firelike::cuda::md_parallel_fused_rms_norm(
            shards, weights, md.physical_devices(), md.stream_ptrs(), eps);
      });

  fl.def(
      "md_parallel_matmul",
      [](const std::vector<at::Tensor>& a_shards, const std::vector<at::Tensor>& b_shards,
         const MultiDevice& md) {
        return firelike::cuda::md_parallel_matmul(
            a_shards, b_shards, md.physical_devices(), md.stream_ptrs());
      });

  fl.def(
      "md_parallel_fused_mlp",
      [](const std::vector<at::Tensor>& x_shards,
         const std::vector<at::Tensor>& w1_shards,
         const std::vector<at::Tensor>& b1_shards,
         const std::vector<at::Tensor>& w2_shards,
         const std::vector<at::Tensor>& b2_shards,
         const MultiDevice& md,
         int act_type) {
        return firelike::cuda::md_parallel_fused_mlp(
            x_shards, w1_shards, b1_shards, w2_shards, b2_shards,
            md.physical_devices(), md.stream_ptrs(), act_type);
      });
#endif

  fl.def("engine_info", []() {
    py::dict d;
    d["name"] = "firelike";
    d["fork_base"] = "pytorch-v2.14.1";
    d["native_cpp_cuda"] = true;
#ifdef USE_CUDA
    d["cuda_enabled"] = true;
    d["cuda_device_count"] = static_cast<int>(c10::cuda::device_count());
#else
    d["cuda_enabled"] = false;
    d["cuda_device_count"] = 0;
#endif
    return d;
  });
}

} // namespace firelike
