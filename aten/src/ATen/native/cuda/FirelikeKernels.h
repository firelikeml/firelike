#pragma once

#include <ATen/ATen.h>
#include <c10/macros/Export.h>
#include <cstdint>
#include <string>
#include <vector>

namespace firelike {
namespace cuda {

// Activation codes shared between Python/C++/CUDA kernels
enum ActType : int {
  ACT_NONE = 0,
  ACT_RELU = 1,
  ACT_GELU_TANH = 2,
  ACT_SILU = 3,
  ACT_SIGMOID = 4,
  ACT_TANH = 5,
};

// Collective reduction modes for multiDevice
enum ReduceOp : int {
  REDUCE_SUM = 0,
  REDUCE_MAX = 1,
  REDUCE_MIN = 2,
  REDUCE_MEAN = 3,
};

// ---------------------------------------------------------------------------
// Custom Vectorized Fused CUDA Kernels (float4 coalesced global access)
// ---------------------------------------------------------------------------

// Single-pass vectorized: out = act(x * scale + bias)
TORCH_CUDA_CPP_API at::Tensor fused_affine_act(
    const at::Tensor& x,
    float scale,
    float bias,
    int act_type);

// Single-pass register-resident chain of up to 32 (scale, bias, act) stages.
// Eliminates all intermediate VRAM traffic and kernel launch overhead.
TORCH_CUDA_CPP_API at::Tensor fused_elementwise_chain(
    const at::Tensor& x,
    const std::vector<float>& scales,
    const std::vector<float>& biases,
    const std::vector<int>& act_types);

// 2D/ND fused bias add + activation: out[..., c] = act(x[..., c] + bias[c])
TORCH_CUDA_CPP_API at::Tensor fused_bias_act(
    const at::Tensor& x,
    const at::Tensor& bias,
    int act_type);

// Single-pass warp-shuffle RMSNorm: out = x * rsqrt(mean(x^2) + eps) * weight
TORCH_CUDA_CPP_API at::Tensor fused_rms_norm(
    const at::Tensor& x,
    const at::Tensor& weight,
    float eps);

// Single-pass warp-shuffle Residual + LayerNorm:
// h = x + residual; out = (h - mean(h)) * rsqrt(var(h) + eps) * weight + bias
// Returns {out, h}
TORCH_CUDA_CPP_API std::vector<at::Tensor> fused_residual_layer_norm(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& weight,
    const at::Tensor& bias,
    float eps);

// Zero-Python-overhead C++ fused 2-layer MLP forward:
// y = linear(act(linear(x, w1) + b1), w2) + b2
TORCH_CUDA_CPP_API at::Tensor fused_mlp_forward(
    const at::Tensor& x,
    const at::Tensor& w1,
    const at::Tensor& b1,
    const at::Tensor& w2,
    const at::Tensor& b2,
    int act_type);

// ---------------------------------------------------------------------------
// Native C++ CUDA Graph Capture & Ultra-Low-Latency Replay Engine
// ---------------------------------------------------------------------------
class TORCH_CUDA_CPP_API FastGraph {
 public:
  FastGraph();
  ~FastGraph();

  FastGraph(const FastGraph&) = delete;
  FastGraph& operator=(const FastGraph&) = delete;

  // Begin capturing all CUDA work launched on the current CUDA stream
  void capture_begin();
  // End capture and instantiate cudaGraphExec_t
  void capture_end();
  // Single zero-overhead replay on capture stream
  void replay();
  // Tight C++ replay loop (N launches with zero Python round-trips)
  void replay_n(int64_t n, bool synchronize);
  // Async copy src -> static_input + immediate replay in one C++ call
  void copy_and_replay(const at::Tensor& src, at::Tensor& static_input);
  // Synchronize the graph's execution stream
  void synchronize();
  bool is_captured() const { return captured_; }

 private:
  void destroy();
  void* impl_{nullptr}; // owns at::cuda::CUDAGraph*
  void* stream_{nullptr};
  void* prev_stream_{nullptr};
  int device_index_{0};
  bool capturing_{false};
  bool captured_{false};
};

// ---------------------------------------------------------------------------
// Native C++/CUDA Multi-Device Always-Sharded Execution & Collectives
// ---------------------------------------------------------------------------

// Query & enable CUDA P2P access between all unique physical GPU pairs
TORCH_CUDA_CPP_API bool md_enable_peer_access(
    const std::vector<int>& physical_devices);

// Scatter a tensor along shard_dim across per-shard devices & streams
TORCH_CUDA_CPP_API std::vector<at::Tensor> md_scatter(
    const at::Tensor& x,
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs,
    int64_t shard_dim);

// Gather sharded tensors back into a contiguous tensor on target_device
TORCH_CUDA_CPP_API at::Tensor md_gather(
    const std::vector<at::Tensor>& shards,
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs,
    int64_t shard_dim,
    const c10::Device& target_device);

// Cross-shard collective AllReduce (SUM/MAX/MIN/MEAN) across streams/GPUs
TORCH_CUDA_CPP_API std::vector<at::Tensor> md_all_reduce(
    const std::vector<at::Tensor>& shards,
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs,
    int reduce_op);

// Cross-shard collective AllGather along shard_dim onto every shard device
TORCH_CUDA_CPP_API std::vector<at::Tensor> md_all_gather(
    const std::vector<at::Tensor>& shards,
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs,
    int64_t shard_dim);

// Parallel per-shard C++ dispatchers (single C++ call launches all shards on
// their dedicated CUDA streams concurrently with zero Python loop overhead)
TORCH_CUDA_CPP_API std::vector<at::Tensor> md_parallel_fused_affine_act(
    const std::vector<at::Tensor>& shards,
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs,
    float scale,
    float bias,
    int act_type);

TORCH_CUDA_CPP_API std::vector<at::Tensor> md_parallel_fused_chain(
    const std::vector<at::Tensor>& shards,
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs,
    const std::vector<float>& scales,
    const std::vector<float>& biases,
    const std::vector<int>& act_types);

TORCH_CUDA_CPP_API std::vector<at::Tensor> md_parallel_fused_rms_norm(
    const std::vector<at::Tensor>& shards,
    const std::vector<at::Tensor>& weights,
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs,
    float eps);

TORCH_CUDA_CPP_API std::vector<at::Tensor> md_parallel_matmul(
    const std::vector<at::Tensor>& a_shards,
    const std::vector<at::Tensor>& b_shards,
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs);

TORCH_CUDA_CPP_API std::vector<at::Tensor> md_parallel_fused_mlp(
    const std::vector<at::Tensor>& x_shards,
    const std::vector<at::Tensor>& w1_shards,
    const std::vector<at::Tensor>& b1_shards,
    const std::vector<at::Tensor>& w2_shards,
    const std::vector<at::Tensor>& b2_shards,
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs,
    int act_type);

// Synchronize all shard streams
TORCH_CUDA_CPP_API void md_synchronize_streams(
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs);

// Create/destroy raw non-blocking cudaStream_t handles for _MultiDevice
TORCH_CUDA_CPP_API std::vector<int64_t> md_create_streams(
    const std::vector<int>& physical_devices);

TORCH_CUDA_CPP_API void md_destroy_streams(
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs);

} // namespace cuda
} // namespace firelike
