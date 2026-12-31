# `firelike` — High-Performance Standalone PyTorch/CUDA Fork

`firelike` is a **standalone C++/CUDA fork of PyTorch `v2.14.1`** compiled directly from source on Windows (MSVC 19.44 + CUDA 12.6.85 + cuDNN 9.10.2 + LLVM `lld-link`), with zero runtime dependency on external `torch` (`"torch" not in sys.modules`).

## Key Capabilities

### 1. Native C++/CUDA `multiDevice` Always-Sharded Execution
`Tensor.to(...)` is patched directly in C++ (`THPVariable_to` in `tools/autograd/templates/python_variable_methods.cpp`) to recognize `firelike.multiDevice`:

```python
import firelike
from firelike import multiDevice

device = multiDevice([0, 1, 2, 3])   # Always sharded along dim 0
x = firelike.randn(1024, 512)
x_sharded = x.to(device)             # Native C++ async scatter onto per-shard CUDA streams

y = (x_sharded * 2.0 + 1.0).relu()   # Parallel per-shard execution
total = y.sum()                      # Native C++/CUDA AllReduce across shards
w = firelike.randn(512, 256)
out = y @ w                          # Row-sharded parallel matmul
full = out.to("cpu")                 # Gather shards back to CPU
```

- **Multi-GPU hardware**: Maps shards 1:1 onto physical GPUs `[0, 1, 2, 3]`, enables CUDA Peer-to-Peer (`cudaDeviceEnablePeerAccess`) where supported, and runs collectives (`AllReduce`, `AllGather`, `Scatter`, `Gather`) via `cudaMemcpyPeerAsync` on per-GPU non-blocking CUDA streams.
- **Single-GPU hardware** (e.g., Quadro P620): Automatically enters virtual multi-device mode (`device.is_virtual == True`), partitioning shards across independent non-blocking CUDA streams so the exact same API and collectives run and test end-to-end.

### 2. Custom Vectorized `float4` Fused CUDA Kernels (`FirelikeKernels.cu`)
Compiled directly into `firelike_cuda.dll` with `--use_fast_math`:
- `firelike.fused_affine_act(x, scale, bias, act)`
- `firelike.fused_elementwise_chain(x, stages)` — up to 32 sequential stages executed in GPU registers in a single kernel launch
- `firelike.fused_bias_act(x, bias, act)`
- `firelike.fused_rms_norm(x, weight, eps)` — single-pass warp-shuffle RMSNorm
- `firelike.fused_residual_layer_norm(x, residual, weight, bias, eps)` — single-pass fused residual add + LayerNorm
- `firelike.fused_mlp(x, w1, b1, w2, b2, act)` — zero-Python-overhead C++ 2-layer MLP

### 3. Native C++ CUDA Graph Capture & Replay (`FastGraph` / `capture_graph`)
```python
runner = firelike.capture_graph(fn, example_input, warmup=5)
out = runner(new_input)     # Single C++ async D2D copy + cudaGraphLaunch
runner.replay_n(1000)       # Tight C++ replay loop with zero Python overhead
```

## Verified Benchmarks (NVIDIA Quadro P620 `sm_61`, Windows WDDM)

Measured via `python firelike_benchmarks/benchmark_vs_pytorch.py` (isolated subprocesses, `firelike` vs stock `PyTorch 2.14.1+cu126`):

| Workload | Stock PyTorch | `firelike` | Speedup |
|---|---:|---:|---:|
| 24-Op Small Pipeline (`16x256`, WDDM launch-bound) | `1.428 ms` | `0.026 ms` | **55.81x** |
| 24-Op Elementwise Chain (`1M` elems, fused) | `9.047 ms` | `1.376 ms` | **6.58x** |
| RMSNorm (`1024x1024`) | `0.470 ms` | `0.153 ms` | **3.07x** |
| Residual + LayerNorm (`1024x1024`) | `0.366 ms` | `0.275 ms` | **1.33x** |
| 2-Layer MLP (`64x256 -> 1024 -> 256`, fused + FastGraph) | `0.158 ms` | `0.137 ms` | **1.15x** |
| Large GEMM (`2048x2048`, cuBLAS roofline baseline) | `15.029 ms` | `14.977 ms` | **1.00x** |

## Running Tests & Benchmarks

```powershell
python firelike_tests/test_firelike.py
python firelike_benchmarks/benchmark_vs_pytorch.py
```
