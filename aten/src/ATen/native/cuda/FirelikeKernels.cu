#include <ATen/native/cuda/FirelikeKernels.h>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <set>

namespace firelike {
namespace cuda {

namespace {

constexpr int kMaxChainStages = 32;

struct ChainParams {
  int num_stages;
  float scales[kMaxChainStages];
  float biases[kMaxChainStages];
  int acts[kMaxChainStages];
};

__device__ __forceinline__ float apply_act(float v, int act_type) {
  switch (act_type) {
    case ACT_NONE:
      return v;
    case ACT_RELU:
      return v > 0.0f ? v : 0.0f;
    case ACT_GELU_TANH: {
      // Fast tanh-approximated GELU: 0.5 * x * (1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
      constexpr float kSqrt2OverPi = 0.7978845608028654f;
      constexpr float kCoeff = 0.044715f;
      float inner = kSqrt2OverPi * (v + kCoeff * v * v * v);
      return 0.5f * v * (1.0f + tanhf(inner));
    }
    case ACT_SILU:
      return v / (1.0f + __expf(-v));
    case ACT_SIGMOID:
      return 1.0f / (1.0f + __expf(-v));
    case ACT_TANH:
      return tanhf(v);
    default:
      return v;
  }
}

// ---------------------------------------------------------------------------
// Kernel 1: Vectorized float4 Fused Affine + Activation
// ---------------------------------------------------------------------------
__global__ void fused_affine_act_vec4_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int64_t numel,
    float scale,
    float bias,
    int act_type) {
  int64_t vec_n = numel >> 2;
  int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

  const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
  float4* __restrict__ o4 = reinterpret_cast<float4*>(out);

  for (int64_t i = tid; i < vec_n; i += stride) {
    float4 v = x4[i];
    v.x = apply_act(__fmaf_rn(v.x, scale, bias), act_type);
    v.y = apply_act(__fmaf_rn(v.y, scale, bias), act_type);
    v.z = apply_act(__fmaf_rn(v.z, scale, bias), act_type);
    v.w = apply_act(__fmaf_rn(v.w, scale, bias), act_type);
    o4[i] = v;
  }

  int64_t tail_start = vec_n << 2;
  for (int64_t i = tail_start + tid; i < numel; i += stride) {
    out[i] = apply_act(__fmaf_rn(x[i], scale, bias), act_type);
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Vectorized float4 Register-Resident Multi-Stage Elementwise Chain
// ---------------------------------------------------------------------------
__global__ void fused_chain_vec4_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int64_t numel,
    ChainParams params) {
  int64_t vec_n = numel >> 2;
  int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

  const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
  float4* __restrict__ o4 = reinterpret_cast<float4*>(out);

  for (int64_t i = tid; i < vec_n; i += stride) {
    float4 v = x4[i];
    #pragma unroll 4
    for (int s = 0; s < params.num_stages; ++s) {
      float sc = params.scales[s];
      float bi = params.biases[s];
      int act = params.acts[s];
      v.x = apply_act(__fmaf_rn(v.x, sc, bi), act);
      v.y = apply_act(__fmaf_rn(v.y, sc, bi), act);
      v.z = apply_act(__fmaf_rn(v.z, sc, bi), act);
      v.w = apply_act(__fmaf_rn(v.w, sc, bi), act);
    }
    o4[i] = v;
  }

  int64_t tail_start = vec_n << 2;
  for (int64_t i = tail_start + tid; i < numel; i += stride) {
    float v = x[i];
    for (int s = 0; s < params.num_stages; ++s) {
      v = apply_act(__fmaf_rn(v, params.scales[s], params.biases[s]), params.acts[s]);
    }
    out[i] = v;
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: Vectorized 2D/ND Fused Bias + Activation
// ---------------------------------------------------------------------------
__global__ void fused_bias_act_vec4_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t rows,
    int64_t cols_vec4,
    int act_type) {
  int64_t total = rows * cols_vec4;
  int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

  const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
  const float4* __restrict__ b4 = reinterpret_cast<const float4*>(bias);
  float4* __restrict__ o4 = reinterpret_cast<float4*>(out);

  for (int64_t idx = tid; idx < total; idx += stride) {
    int64_t c = idx % cols_vec4;
    float4 v = x4[idx];
    float4 bv = b4[c];
    v.x = apply_act(v.x + bv.x, act_type);
    v.y = apply_act(v.y + bv.y, act_type);
    v.z = apply_act(v.z + bv.z, act_type);
    v.w = apply_act(v.w + bv.w, act_type);
    o4[idx] = v;
  }
}

__global__ void fused_bias_act_scalar_kernel(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t rows,
    int64_t cols,
    int act_type) {
  int64_t total = rows * cols;
  int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

  for (int64_t idx = tid; idx < total; idx += stride) {
    int64_t c = idx % cols;
    out[idx] = apply_act(x[idx] + bias[c], act_type);
  }
}

// ---------------------------------------------------------------------------
// Warp / Block Reduction Helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_reduce_sum(float val) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffff, val, offset);
  }
  return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
  __shared__ float shared[32];
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  val = warp_reduce_sum(val);
  if (lane == 0) shared[wid] = val;
  __syncthreads();
  int num_warps = (blockDim.x + 31) >> 5;
  val = (threadIdx.x < num_warps) ? shared[lane] : 0.0f;
  if (wid == 0) val = warp_reduce_sum(val);
  return val;
}

// ---------------------------------------------------------------------------
// Kernel 4: Single-Pass Warp-Shuffle Fused RMSNorm
// ---------------------------------------------------------------------------
__global__ void fused_rms_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int64_t cols,
    float eps) {
  int64_t row = blockIdx.x;
  const float* row_x = x + row * cols;
  float* row_out = out + row * cols;

  float sum_sq = 0.0f;
  if ((cols & 3) == 0 && (reinterpret_cast<uintptr_t>(row_x) & 15) == 0) {
    int64_t vec_cols = cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(row_x);
    for (int64_t c = threadIdx.x; c < vec_cols; c += blockDim.x) {
      float4 v = x4[c];
      sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    float total_sq = block_reduce_sum(sum_sq);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
      inv_rms = rsqrtf(total_sq / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    float s = inv_rms;
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    float4* o4 = reinterpret_cast<float4*>(row_out);
    for (int64_t c = threadIdx.x; c < vec_cols; c += blockDim.x) {
      float4 v = x4[c];
      float4 w = w4[c];
      float4 r;
      r.x = v.x * s * w.x;
      r.y = v.y * s * w.y;
      r.z = v.z * s * w.z;
      r.w = v.w * s * w.w;
      o4[c] = r;
    }
  } else {
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
      float v = row_x[c];
      sum_sq += v * v;
    }
    float total_sq = block_reduce_sum(sum_sq);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
      inv_rms = rsqrtf(total_sq / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    float s = inv_rms;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
      row_out[c] = row_x[c] * s * weight[c];
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 5: Single-Pass Warp-Shuffle Fused Residual + LayerNorm
// ---------------------------------------------------------------------------
__global__ void fused_residual_layer_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    float* __restrict__ hidden_out,
    int64_t cols,
    float eps) {
  int64_t row = blockIdx.x;
  const float* rx = x + row * cols;
  const float* rr = residual + row * cols;
  float* ro = out + row * cols;
  float* rh = hidden_out + row * cols;

  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
    float h = rx[c] + rr[c];
    rh[c] = h;
    sum += h;
    sum_sq += h * h;
  }

  float total_sum = block_reduce_sum(sum);
  float total_sq = block_reduce_sum(sum_sq);

  __shared__ float s_mean;
  __shared__ float s_inv_std;
  if (threadIdx.x == 0) {
    float mean = total_sum / static_cast<float>(cols);
    float var = fmaxf(total_sq / static_cast<float>(cols) - mean * mean, 0.0f);
    s_mean = mean;
    s_inv_std = rsqrtf(var + eps);
  }
  __syncthreads();

  float mean = s_mean;
  float inv_std = s_inv_std;
  for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
    float norm = (rh[c] - mean) * inv_std;
    ro[c] = norm * weight[c] + bias[c];
  }
}

inline int pick_grid_size(int64_t work_items, int block_size) {
  int64_t blocks = (work_items + block_size - 1) / block_size;
  return static_cast<int>(std::min<int64_t>(std::max<int64_t>(blocks, 1), 65535));
}

inline int pick_norm_block_size(int64_t cols) {
  int bs = 256;
  if (cols <= 64) bs = 64;
  else if (cols <= 128) bs = 128;
  else if (cols <= 256) bs = 256;
  else bs = 512;
  return bs;
}

} // namespace

// ---------------------------------------------------------------------------
// Public C++ API Implementations (Fused Kernels)
// ---------------------------------------------------------------------------

at::Tensor fused_affine_act(
    const at::Tensor& x_in,
    float scale,
    float bias,
    int act_type) {
  TORCH_CHECK(x_in.is_cuda(), "firelike.fused_affine_act requires a CUDA tensor");
  auto x = x_in.scalar_type() == at::kFloat ? x_in.contiguous() : x_in.to(at::kFloat).contiguous();
  auto out = at::empty_like(x);
  int64_t n = x.numel();
  if (n == 0) return out;

  c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  constexpr int kBlock = 256;
  int grid = pick_grid_size((n + 3) >> 2, kBlock);

  fused_affine_act_vec4_kernel<<<grid, kBlock, 0, stream>>>(
      x.data_ptr<float>(), out.data_ptr<float>(), n, scale, bias, act_type);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return x_in.scalar_type() == at::kFloat ? out : out.to(x_in.scalar_type());
}

at::Tensor fused_elementwise_chain(
    const at::Tensor& x_in,
    const std::vector<float>& scales,
    const std::vector<float>& biases,
    const std::vector<int>& act_types) {
  TORCH_CHECK(x_in.is_cuda(), "firelike.fused_elementwise_chain requires a CUDA tensor");
  TORCH_CHECK(
      scales.size() == biases.size() && scales.size() == act_types.size(),
      "scales, biases, and act_types must have the same length");
  TORCH_CHECK(!scales.empty(), "chain must have at least 1 stage");
  TORCH_CHECK(
      static_cast<int>(scales.size()) <= kMaxChainStages,
      "chain exceeds maximum 32 stages per fused kernel");

  auto x = x_in.scalar_type() == at::kFloat ? x_in.contiguous() : x_in.to(at::kFloat).contiguous();
  auto out = at::empty_like(x);
  int64_t n = x.numel();
  if (n == 0) return out;

  ChainParams params{};
  params.num_stages = static_cast<int>(scales.size());
  for (int i = 0; i < params.num_stages; ++i) {
    params.scales[i] = scales[i];
    params.biases[i] = biases[i];
    params.acts[i] = act_types[i];
  }

  c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  constexpr int kBlock = 256;
  int grid = pick_grid_size((n + 3) >> 2, kBlock);

  fused_chain_vec4_kernel<<<grid, kBlock, 0, stream>>>(
      x.data_ptr<float>(), out.data_ptr<float>(), n, params);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return x_in.scalar_type() == at::kFloat ? out : out.to(x_in.scalar_type());
}

at::Tensor fused_bias_act(
    const at::Tensor& x_in,
    const at::Tensor& bias_in,
    int act_type) {
  TORCH_CHECK(x_in.is_cuda() && bias_in.is_cuda(), "fused_bias_act requires CUDA tensors");
  TORCH_CHECK(x_in.dim() >= 1 && bias_in.dim() == 1, "expected x.dim() >= 1 and 1D bias");
  int64_t cols = x_in.size(-1);
  TORCH_CHECK(bias_in.size(0) == cols, "bias length must match last dimension of x");

  auto x = x_in.scalar_type() == at::kFloat ? x_in.contiguous() : x_in.to(at::kFloat).contiguous();
  auto bias = bias_in.scalar_type() == at::kFloat ? bias_in.contiguous() : bias_in.to(at::kFloat).contiguous();
  auto out = at::empty_like(x);
  int64_t rows = x.numel() / cols;
  if (rows == 0 || cols == 0) return out;

  c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  constexpr int kBlock = 256;

  if ((cols & 3) == 0) {
    int64_t cols4 = cols >> 2;
    int grid = pick_grid_size(rows * cols4, kBlock);
    fused_bias_act_vec4_kernel<<<grid, kBlock, 0, stream>>>(
        x.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
        rows, cols4, act_type);
  } else {
    int grid = pick_grid_size(rows * cols, kBlock);
    fused_bias_act_scalar_kernel<<<grid, kBlock, 0, stream>>>(
        x.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
        rows, cols, act_type);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return x_in.scalar_type() == at::kFloat ? out : out.to(x_in.scalar_type());
}

at::Tensor fused_rms_norm(
    const at::Tensor& x_in,
    const at::Tensor& weight_in,
    float eps) {
  TORCH_CHECK(x_in.is_cuda() && weight_in.is_cuda(), "fused_rms_norm requires CUDA tensors");
  TORCH_CHECK(x_in.dim() >= 1 && weight_in.dim() == 1, "expected x.dim() >= 1 and 1D weight");
  int64_t cols = x_in.size(-1);
  TORCH_CHECK(weight_in.size(0) == cols, "weight size must match last dim of x");

  auto x = x_in.scalar_type() == at::kFloat ? x_in.contiguous() : x_in.to(at::kFloat).contiguous();
  auto weight = weight_in.scalar_type() == at::kFloat ? weight_in.contiguous() : weight_in.to(at::kFloat).contiguous();
  auto out = at::empty_like(x);
  int64_t rows = x.numel() / cols;
  if (rows == 0 || cols == 0) return out;

  c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  int bs = pick_norm_block_size(cols);

  fused_rms_norm_kernel<<<static_cast<unsigned int>(rows), bs, 0, stream>>>(
      x.data_ptr<float>(), weight.data_ptr<float>(), out.data_ptr<float>(), cols, eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return x_in.scalar_type() == at::kFloat ? out : out.to(x_in.scalar_type());
}

std::vector<at::Tensor> fused_residual_layer_norm(
    const at::Tensor& x_in,
    const at::Tensor& residual_in,
    const at::Tensor& weight_in,
    const at::Tensor& bias_in,
    float eps) {
  TORCH_CHECK(
      x_in.is_cuda() && residual_in.is_cuda() && weight_in.is_cuda() && bias_in.is_cuda(),
      "fused_residual_layer_norm requires CUDA tensors");
  TORCH_CHECK(x_in.sizes() == residual_in.sizes(), "x and residual must have identical shape");
  int64_t cols = x_in.size(-1);
  TORCH_CHECK(weight_in.size(0) == cols && bias_in.size(0) == cols, "weight/bias mismatch");

  auto x = x_in.scalar_type() == at::kFloat ? x_in.contiguous() : x_in.to(at::kFloat).contiguous();
  auto residual = residual_in.scalar_type() == at::kFloat ? residual_in.contiguous() : residual_in.to(at::kFloat).contiguous();
  auto weight = weight_in.scalar_type() == at::kFloat ? weight_in.contiguous() : weight_in.to(at::kFloat).contiguous();
  auto bias = bias_in.scalar_type() == at::kFloat ? bias_in.contiguous() : bias_in.to(at::kFloat).contiguous();

  auto out = at::empty_like(x);
  auto hidden = at::empty_like(x);
  int64_t rows = x.numel() / cols;
  if (rows == 0 || cols == 0) return {out, hidden};

  c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  int bs = pick_norm_block_size(cols);

  fused_residual_layer_norm_kernel<<<static_cast<unsigned int>(rows), bs, 0, stream>>>(
      x.data_ptr<float>(),
      residual.data_ptr<float>(),
      weight.data_ptr<float>(),
      bias.data_ptr<float>(),
      out.data_ptr<float>(),
      hidden.data_ptr<float>(),
      cols,
      eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (x_in.scalar_type() != at::kFloat) {
    return {out.to(x_in.scalar_type()), hidden.to(x_in.scalar_type())};
  }
  return {out, hidden};
}

at::Tensor fused_mlp_forward(
    const at::Tensor& x,
    const at::Tensor& w1,
    const at::Tensor& b1,
    const at::Tensor& w2,
    const at::Tensor& b2,
    int act_type) {
  TORCH_CHECK(x.is_cuda(), "fused_mlp_forward requires CUDA tensors");
  c10::cuda::CUDAGuard guard(x.device());
  // Layer 1: cuBLAS GEMM + our custom vectorized fused bias + activation
  auto h1 = at::matmul(x, w1.t());
  auto h1_act = fused_bias_act(h1, b1, act_type);
  // Layer 2: cuBLAS addmm/matmul + bias
  if (h1_act.dim() == 2) {
    return at::addmm(b2, h1_act, w2.t());
  }
  return fused_bias_act(at::matmul(h1_act, w2.t()), b2, ACT_NONE);
}

// ---------------------------------------------------------------------------
// FastGraph: Native C++ CUDA Graph Capture & Replay (Mempool-safe via ATen)
// ---------------------------------------------------------------------------
FastGraph::FastGraph() = default;

FastGraph::~FastGraph() {
  destroy();
}

void FastGraph::destroy() {
  if (impl_) {
    delete reinterpret_cast<at::cuda::CUDAGraph*>(impl_);
    impl_ = nullptr;
  }
  if (stream_) {
    cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream_));
    stream_ = nullptr;
  }
  capturing_ = false;
  captured_ = false;
}

void FastGraph::capture_begin() {
  TORCH_CHECK(!capturing_, "FastGraph is already capturing");
  destroy();
  device_index_ = c10::cuda::current_device();
  c10::cuda::CUDAGuard guard(device_index_);

  C10_CUDA_CHECK(cudaDeviceSynchronize());

  cudaStream_t raw_stream = nullptr;
  C10_CUDA_CHECK(cudaStreamCreateWithFlags(&raw_stream, cudaStreamNonBlocking));
  stream_ = reinterpret_cast<void*>(raw_stream);

  auto prev = c10::cuda::getCurrentCUDAStream(device_index_);
  prev_stream_ = reinterpret_cast<void*>(prev.stream());
  auto wrapped = c10::cuda::getStreamFromExternal(raw_stream, device_index_);
  c10::cuda::setCurrentCUDAStream(wrapped);

  auto* g = new at::cuda::CUDAGraph(/*keep_graph=*/false);
  impl_ = reinterpret_cast<void*>(g);
  g->capture_begin({0, 0}, cudaStreamCaptureModeRelaxed);
  capturing_ = true;
}

void FastGraph::capture_end() {
  TORCH_CHECK(capturing_, "FastGraph::capture_end called without capture_begin");
  c10::cuda::CUDAGuard guard(device_index_);

  auto* g = reinterpret_cast<at::cuda::CUDAGraph*>(impl_);
  std::exception_ptr eptr;
  try {
    g->capture_end();
  } catch (...) {
    eptr = std::current_exception();
  }

  auto restored = c10::cuda::getStreamFromExternal(
      reinterpret_cast<cudaStream_t>(prev_stream_), device_index_);
  c10::cuda::setCurrentCUDAStream(restored);
  capturing_ = false;

  if (eptr) {
    std::rethrow_exception(eptr);
  }
  captured_ = true;
}

void FastGraph::replay() {
  TORCH_CHECK(captured_ && impl_, "FastGraph has not been captured yet");
  c10::cuda::CUDAGuard guard(device_index_);
  auto* g = reinterpret_cast<at::cuda::CUDAGraph*>(impl_);
  cudaStream_t s = at::cuda::getCurrentCUDAStream(device_index_).stream();
  C10_CUDA_CHECK(cudaGraphLaunch(g->raw_cuda_graph_exec(), s));
}

void FastGraph::replay_n(int64_t n, bool sync) {
  TORCH_CHECK(captured_ && impl_, "FastGraph has not been captured yet");
  c10::cuda::CUDAGuard guard(device_index_);
  auto* g = reinterpret_cast<at::cuda::CUDAGraph*>(impl_);
  cudaGraphExec_t exec = g->raw_cuda_graph_exec();
  cudaStream_t s = at::cuda::getCurrentCUDAStream(device_index_).stream();
  for (int64_t i = 0; i < n; ++i) {
    C10_CUDA_CHECK(cudaGraphLaunch(exec, s));
  }
  if (sync) {
    C10_CUDA_CHECK(cudaStreamSynchronize(s));
  }
}

void FastGraph::copy_and_replay(const at::Tensor& src, at::Tensor& static_input) {
  TORCH_CHECK(captured_ && impl_, "FastGraph has not been captured yet");
  TORCH_CHECK(src.numel() == static_input.numel(), "Input size mismatch for FastGraph");
  c10::cuda::CUDAGuard guard(device_index_);
  auto* g = reinterpret_cast<at::cuda::CUDAGraph*>(impl_);
  cudaStream_t s = at::cuda::getCurrentCUDAStream(device_index_).stream();
  auto src_contig = src.contiguous();
  cudaMemcpyKind kind = src_contig.is_cuda() ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
  C10_CUDA_CHECK(cudaMemcpyAsync(
      static_input.data_ptr(),
      src_contig.data_ptr(),
      static_input.nbytes(),
      kind,
      s));
  C10_CUDA_CHECK(cudaGraphLaunch(g->raw_cuda_graph_exec(), s));
}

void FastGraph::synchronize() {
  c10::cuda::CUDAGuard guard(device_index_);
  C10_CUDA_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream(device_index_).stream()));
}

// ---------------------------------------------------------------------------
// Native Multi-Device Always-Sharded C++/CUDA Engine & Collectives
// ---------------------------------------------------------------------------

std::vector<int64_t> md_create_streams(const std::vector<int>& physical_devices) {
  std::vector<int64_t> ptrs;
  ptrs.reserve(physical_devices.size());
  for (int dev : physical_devices) {
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev));
    cudaStream_t s = nullptr;
    C10_CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    ptrs.push_back(reinterpret_cast<int64_t>(s));
  }
  return ptrs;
}

void md_destroy_streams(
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs) {
  size_t n = std::min(physical_devices.size(), stream_ptrs.size());
  for (size_t i = 0; i < n; ++i) {
    if (stream_ptrs[i] != 0) {
      c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(physical_devices[i]));
      cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream_ptrs[i]));
    }
  }
}

void md_synchronize_streams(
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs) {
  size_t n = std::min(physical_devices.size(), stream_ptrs.size());
  for (size_t i = 0; i < n; ++i) {
    if (stream_ptrs[i] != 0) {
      c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(physical_devices[i]));
      C10_CUDA_CHECK(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream_ptrs[i])));
    }
  }
}

bool md_enable_peer_access(const std::vector<int>& physical_devices) {
  std::set<int> uniq(physical_devices.begin(), physical_devices.end());
  if (uniq.size() <= 1) {
    return false;
  }
  bool any_p2p = false;
  for (int src : uniq) {
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(src));
    for (int dst : uniq) {
      if (src == dst) continue;
      int can_access = 0;
      if (cudaDeviceCanAccessPeer(&can_access, src, dst) == cudaSuccess && can_access) {
        cudaError_t err = cudaDeviceEnablePeerAccess(dst, 0);
        if (err == cudaSuccess || err == cudaErrorPeerAccessAlreadyEnabled) {
          any_p2p = true;
          cudaGetLastError(); // clear already-enabled status
        }
      }
    }
  }
  return any_p2p;
}

std::vector<at::Tensor> md_scatter(
    const at::Tensor& x,
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs,
    int64_t shard_dim) {
  size_t num_shards = physical_devices.size();
  TORCH_CHECK(num_shards > 0, "multiDevice must have at least 1 device");
  TORCH_CHECK(stream_ptrs.size() == num_shards, "stream count mismatch");

  int64_t ndim = x.dim();
  if (ndim == 0) {
    // 0D scalar tensor: replicate across shards
    std::vector<at::Tensor> shards;
    shards.reserve(num_shards);
    for (size_t i = 0; i < num_shards; ++i) {
      c10::Device dev(c10::kCUDA, static_cast<c10::DeviceIndex>(physical_devices[i]));
      c10::cuda::CUDAGuard guard(dev);
      auto stream = c10::cuda::getStreamFromExternal(
          reinterpret_cast<cudaStream_t>(stream_ptrs[i]), dev.index());
      c10::cuda::CUDAStreamGuard sguard(stream);
      shards.push_back(x.to(dev, /*non_blocking=*/true, /*copy=*/true));
    }
    md_synchronize_streams(physical_devices, stream_ptrs);
    return shards;
  }

  int64_t dim = shard_dim < 0 ? shard_dim + ndim : shard_dim;
  TORCH_CHECK(dim >= 0 && dim < ndim, "shard_dim out of range");

  // Compute balanced split sizes (handles both divisible & uneven sizes)
  int64_t dim_size = x.size(dim);
  int64_t base = dim_size / static_cast<int64_t>(num_shards);
  int64_t rem = dim_size % static_cast<int64_t>(num_shards);

  std::vector<at::Tensor> shards;
  shards.reserve(num_shards);
  int64_t offset = 0;

  // Ensure source producer stream has completed before cross-stream copy
  if (x.is_cuda()) {
    c10::cuda::CUDAGuard src_guard(x.device());
    C10_CUDA_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream().stream()));
  }

  for (size_t i = 0; i < num_shards; ++i) {
    int64_t chunk_len = base + (static_cast<int64_t>(i) < rem ? 1 : 0);
    auto slice = x.narrow(dim, offset, chunk_len).contiguous();
    offset += chunk_len;

    c10::Device dev(c10::kCUDA, static_cast<c10::DeviceIndex>(physical_devices[i]));
    c10::cuda::CUDAGuard guard(dev);
    auto stream = c10::cuda::getStreamFromExternal(
        reinterpret_cast<cudaStream_t>(stream_ptrs[i]), dev.index());
    c10::cuda::CUDAStreamGuard sguard(stream);

    auto dst = at::empty(slice.sizes(), slice.options().device(dev));
    if (slice.numel() > 0) {
      if (slice.is_cuda()) {
        if (slice.device().index() == dev.index()) {
          C10_CUDA_CHECK(cudaMemcpyAsync(
              dst.data_ptr(), slice.data_ptr(), slice.nbytes(),
              cudaMemcpyDeviceToDevice, stream.stream()));
        } else {
          C10_CUDA_CHECK(cudaMemcpyPeerAsync(
              dst.data_ptr(), dev.index(),
              slice.data_ptr(), slice.device().index(),
              slice.nbytes(), stream.stream()));
        }
      } else {
        C10_CUDA_CHECK(cudaMemcpyAsync(
            dst.data_ptr(), slice.data_ptr(), slice.nbytes(),
            cudaMemcpyHostToDevice, stream.stream()));
      }
    }
    shards.push_back(std::move(dst));
  }
  md_synchronize_streams(physical_devices, stream_ptrs);
  return shards;
}

at::Tensor md_gather(
    const std::vector<at::Tensor>& shards,
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs,
    int64_t shard_dim,
    const c10::Device& target_device) {
  TORCH_CHECK(!shards.empty(), "md_gather requires non-empty shards");
  md_synchronize_streams(physical_devices, stream_ptrs);

  if (shards[0].dim() == 0) {
    return shards[0].to(target_device);
  }

  int64_t ndim = shards[0].dim();
  int64_t dim = shard_dim < 0 ? shard_dim + ndim : shard_dim;

  // Move each shard to target_device and concatenate along dim
  std::vector<at::Tensor> moved;
  moved.reserve(shards.size());
  for (size_t i = 0; i < shards.size(); ++i) {
    if (shards[i].device() == target_device) {
      moved.push_back(shards[i]);
    } else {
      moved.push_back(shards[i].to(target_device));
    }
  }
  return at::cat(moved, dim);
}

std::vector<at::Tensor> md_all_reduce(
    const std::vector<at::Tensor>& shards,
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs,
    int reduce_op) {
  size_t num_shards = shards.size();
  TORCH_CHECK(num_shards > 0, "md_all_reduce requires non-empty shards");
  md_synchronize_streams(physical_devices, stream_ptrs);

  // Reduce onto shard 0's physical GPU (using P2P / cross-device copy when multi-GPU)
  c10::Device root_dev(c10::kCUDA, static_cast<c10::DeviceIndex>(physical_devices[0]));
  c10::cuda::CUDAGuard root_guard(root_dev);

  at::Tensor acc = shards[0].clone();
  for (size_t i = 1; i < num_shards; ++i) {
    at::Tensor peer = (shards[i].device() == root_dev) ? shards[i] : shards[i].to(root_dev);
    switch (reduce_op) {
      case REDUCE_SUM:
      case REDUCE_MEAN:
        acc.add_(peer);
        break;
      case REDUCE_MAX:
        acc = at::maximum(acc, peer);
        break;
      case REDUCE_MIN:
        acc = at::minimum(acc, peer);
        break;
      default:
        TORCH_CHECK(false, "Unknown reduce_op");
    }
  }
  if (reduce_op == REDUCE_MEAN) {
    acc.div_(static_cast<double>(num_shards));
  }
  C10_CUDA_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream().stream()));

  // Broadcast reduced result back to every shard device asynchronously
  std::vector<at::Tensor> outputs;
  outputs.reserve(num_shards);
  outputs.push_back(acc);
  for (size_t i = 1; i < num_shards; ++i) {
    c10::Device dev(c10::kCUDA, static_cast<c10::DeviceIndex>(physical_devices[i]));
    c10::cuda::CUDAGuard guard(dev);
    auto stream = c10::cuda::getStreamFromExternal(
        reinterpret_cast<cudaStream_t>(stream_ptrs[i]), dev.index());
    c10::cuda::CUDAStreamGuard sguard(stream);
    auto dst = at::empty(acc.sizes(), acc.options().device(dev));
    if (acc.numel() > 0) {
      if (dev.index() == root_dev.index()) {
        C10_CUDA_CHECK(cudaMemcpyAsync(
            dst.data_ptr(), acc.data_ptr(), acc.nbytes(),
            cudaMemcpyDeviceToDevice, stream.stream()));
      } else {
        C10_CUDA_CHECK(cudaMemcpyPeerAsync(
            dst.data_ptr(), dev.index(),
            acc.data_ptr(), root_dev.index(),
            acc.nbytes(), stream.stream()));
      }
    }
    outputs.push_back(std::move(dst));
  }
  md_synchronize_streams(physical_devices, stream_ptrs);
  return outputs;
}

std::vector<at::Tensor> md_all_gather(
    const std::vector<at::Tensor>& shards,
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs,
    int64_t shard_dim) {
  size_t num_shards = shards.size();
  c10::Device root_dev(c10::kCUDA, static_cast<c10::DeviceIndex>(physical_devices[0]));
  at::Tensor full = md_gather(shards, physical_devices, stream_ptrs, shard_dim, root_dev);

  std::vector<at::Tensor> outputs;
  outputs.reserve(num_shards);
  outputs.push_back(full);
  for (size_t i = 1; i < num_shards; ++i) {
    c10::Device dev(c10::kCUDA, static_cast<c10::DeviceIndex>(physical_devices[i]));
    c10::cuda::CUDAGuard guard(dev);
    auto stream = c10::cuda::getStreamFromExternal(
        reinterpret_cast<cudaStream_t>(stream_ptrs[i]), dev.index());
    c10::cuda::CUDAStreamGuard sguard(stream);
    outputs.push_back(full.to(dev, /*non_blocking=*/true, /*copy=*/true));
  }
  md_synchronize_streams(physical_devices, stream_ptrs);
  return outputs;
}

std::vector<at::Tensor> md_parallel_fused_affine_act(
    const std::vector<at::Tensor>& shards,
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs,
    float scale,
    float bias,
    int act_type) {
  size_t n = shards.size();
  std::vector<at::Tensor> out;
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    c10::Device dev(c10::kCUDA, static_cast<c10::DeviceIndex>(physical_devices[i]));
    c10::cuda::CUDAGuard guard(dev);
    auto stream = c10::cuda::getStreamFromExternal(
        reinterpret_cast<cudaStream_t>(stream_ptrs[i]), dev.index());
    c10::cuda::CUDAStreamGuard sguard(stream);
    out.push_back(fused_affine_act(shards[i], scale, bias, act_type));
  }
  return out;
}

std::vector<at::Tensor> md_parallel_fused_chain(
    const std::vector<at::Tensor>& shards,
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs,
    const std::vector<float>& scales,
    const std::vector<float>& biases,
    const std::vector<int>& act_types) {
  size_t n = shards.size();
  std::vector<at::Tensor> out;
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    c10::Device dev(c10::kCUDA, static_cast<c10::DeviceIndex>(physical_devices[i]));
    c10::cuda::CUDAGuard guard(dev);
    auto stream = c10::cuda::getStreamFromExternal(
        reinterpret_cast<cudaStream_t>(stream_ptrs[i]), dev.index());
    c10::cuda::CUDAStreamGuard sguard(stream);
    out.push_back(fused_elementwise_chain(shards[i], scales, biases, act_types));
  }
  return out;
}

std::vector<at::Tensor> md_parallel_fused_rms_norm(
    const std::vector<at::Tensor>& shards,
    const std::vector<at::Tensor>& weights,
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs,
    float eps) {
  size_t n = shards.size();
  std::vector<at::Tensor> out;
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    c10::Device dev(c10::kCUDA, static_cast<c10::DeviceIndex>(physical_devices[i]));
    c10::cuda::CUDAGuard guard(dev);
    auto stream = c10::cuda::getStreamFromExternal(
        reinterpret_cast<cudaStream_t>(stream_ptrs[i]), dev.index());
    c10::cuda::CUDAStreamGuard sguard(stream);
    out.push_back(fused_rms_norm(shards[i], weights[i], eps));
  }
  return out;
}

std::vector<at::Tensor> md_parallel_matmul(
    const std::vector<at::Tensor>& a_shards,
    const std::vector<at::Tensor>& b_shards,
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs) {
  size_t n = a_shards.size();
  std::vector<at::Tensor> out;
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    c10::Device dev(c10::kCUDA, static_cast<c10::DeviceIndex>(physical_devices[i]));
    c10::cuda::CUDAGuard guard(dev);
    auto stream = c10::cuda::getStreamFromExternal(
        reinterpret_cast<cudaStream_t>(stream_ptrs[i]), dev.index());
    c10::cuda::CUDAStreamGuard sguard(stream);
    out.push_back(at::matmul(a_shards[i], b_shards[i]));
  }
  return out;
}

std::vector<at::Tensor> md_parallel_fused_mlp(
    const std::vector<at::Tensor>& x_shards,
    const std::vector<at::Tensor>& w1_shards,
    const std::vector<at::Tensor>& b1_shards,
    const std::vector<at::Tensor>& w2_shards,
    const std::vector<at::Tensor>& b2_shards,
    const std::vector<int>& physical_devices,
    const std::vector<int64_t>& stream_ptrs,
    int act_type) {
  size_t n = x_shards.size();
  std::vector<at::Tensor> out;
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    c10::Device dev(c10::kCUDA, static_cast<c10::DeviceIndex>(physical_devices[i]));
    c10::cuda::CUDAGuard guard(dev);
    auto stream = c10::cuda::getStreamFromExternal(
        reinterpret_cast<cudaStream_t>(stream_ptrs[i]), dev.index());
    c10::cuda::CUDAStreamGuard sguard(stream);
    out.push_back(fused_mlp_forward(
        x_shards[i], w1_shards[i], b1_shards[i], w2_shards[i], b2_shards[i], act_type));
  }
  return out;
}

} // namespace cuda
} // namespace firelike
