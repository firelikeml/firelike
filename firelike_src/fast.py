"""High-performance native C++/CUDA kernels & CUDA Graph engine for firelike."""
from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple, Union

import firelike
from firelike._C import _firelike as _fl
from firelike.multidevice import MultiDeviceTensor, _ACT_MAP


FastGraph = _fl.FastGraph


def engine_info() -> dict:
    """Return build & runtime metadata for the native firelike C++/CUDA engine."""
    return dict(_fl.engine_info())


def set_fast_mode(enabled: bool = True) -> None:
    """Configure aggressive GPU/cuDNN runtime flags for maximum throughput."""
    if firelike.cuda.is_available():
        firelike.backends.cudnn.benchmark = enabled
        firelike.backends.cuda.matmul.allow_tf32 = enabled
        firelike.backends.cudnn.allow_tf32 = enabled
    firelike.autograd.set_detect_anomaly(False)
    firelike.autograd.profiler.profile(enabled=False)


def _act_code(act: Optional[Union[str, int]]) -> int:
    if isinstance(act, int):
        return act
    key = act.lower() if isinstance(act, str) else None
    if key not in _ACT_MAP:
        raise ValueError(f"Unsupported activation {act!r}. Choose from {list(_ACT_MAP.keys())}")
    return _ACT_MAP[key]


def fused_affine_act(
    x: Union["firelike.Tensor", MultiDeviceTensor],
    scale: float = 1.0,
    bias: float = 0.0,
    act: Optional[Union[str, int]] = "relu",
):
    """Single-pass vectorized float4 CUDA kernel: out = act(x * scale + bias)."""
    if isinstance(x, MultiDeviceTensor):
        return x.fused_affine_act(scale, bias, act if isinstance(act, str) or act is None else "none")
    return _fl.fused_affine_act(x, float(scale), float(bias), _act_code(act))


def fused_elementwise_chain(
    x: Union["firelike.Tensor", MultiDeviceTensor],
    stages: Sequence[Tuple[float, float, Optional[Union[str, int]]]],
):
    """Execute up to 32 sequential (scale, bias, act) ops in ONE register-resident CUDA kernel."""
    if isinstance(x, MultiDeviceTensor):
        return x.fused_chain(stages)
    scales = [float(s[0]) for s in stages]
    biases = [float(s[1]) for s in stages]
    acts = [_act_code(s[2]) for s in stages]
    return _fl.fused_elementwise_chain(x, scales, biases, acts)


def fused_bias_act(
    x: "firelike.Tensor",
    bias: "firelike.Tensor",
    act: Optional[Union[str, int]] = "gelu",
) -> "firelike.Tensor":
    """Vectorized 2D/ND fused bias addition + activation kernel."""
    return _fl.fused_bias_act(x, bias, _act_code(act))


def fused_rms_norm(
    x: Union["firelike.Tensor", MultiDeviceTensor],
    weight: "firelike.Tensor",
    eps: float = 1e-6,
):
    """Single-pass warp-shuffle vectorized RMSNorm CUDA kernel."""
    if isinstance(x, MultiDeviceTensor):
        return x.fused_rms_norm(weight, eps)
    return _fl.fused_rms_norm(x, weight, float(eps))


def fused_residual_layer_norm(
    x: "firelike.Tensor",
    residual: "firelike.Tensor",
    weight: "firelike.Tensor",
    bias: "firelike.Tensor",
    eps: float = 1e-5,
) -> Tuple["firelike.Tensor", "firelike.Tensor"]:
    """Single-pass fused (x + residual) + warp-shuffle LayerNorm CUDA kernel.

    Returns (normalized_output, residual_sum).
    """
    out = _fl.fused_residual_layer_norm(x, residual, weight, bias, float(eps))
    return out[0], out[1]


def fused_mlp(
    x: Union["firelike.Tensor", MultiDeviceTensor],
    w1: "firelike.Tensor",
    b1: "firelike.Tensor",
    w2: "firelike.Tensor",
    b2: "firelike.Tensor",
    act: Union[str, int] = "gelu",
):
    """Zero-Python-overhead C++ fused 2-layer MLP forward pass."""
    if isinstance(x, MultiDeviceTensor):
        return x.fused_mlp(w1, b1, w2, b2, act if isinstance(act, str) else "gelu")
    return _fl.fused_mlp_forward(x, w1, b1, w2, b2, _act_code(act))


class CapturedGraphRunner:
    """Ultra-low-latency C++ CUDA Graph wrapper for any callable."""

    def __init__(
        self,
        fn: Callable[["firelike.Tensor"], "firelike.Tensor"],
        example_input: "firelike.Tensor",
        warmup: int = 3,
    ):
        if not example_input.is_cuda:
            raise ValueError("capture_graph requires a CUDA example_input tensor")
        self._static_in = example_input.detach().clone()
        # Warmup on default stream to populate cuBLAS/allocator caches
        with firelike.no_grad():
            for _ in range(max(1, warmup)):
                _ = fn(self._static_in)
        firelike.cuda.synchronize()

        self._graph = FastGraph()
        with firelike.no_grad():
            self._graph.capture_begin()
            try:
                self._static_out = fn(self._static_in)
            finally:
                self._graph.capture_end()
        self._graph.synchronize()

    @property
    def output(self) -> "firelike.Tensor":
        return self._static_out

    def __call__(self, x: Optional["firelike.Tensor"] = None) -> "firelike.Tensor":
        if x is None or x is self._static_in:
            self._graph.replay()
        else:
            self._graph.copy_and_replay(x, self._static_in)
        return self._static_out

    def replay(self) -> "firelike.Tensor":
        self._graph.replay()
        return self._static_out

    def replay_n(self, n: int, synchronize: bool = True) -> "firelike.Tensor":
        """Launch the captured CUDA graph N times tightly in C++ with zero Python overhead."""
        self._graph.replay_n(int(n), bool(synchronize))
        return self._static_out

    def synchronize(self) -> None:
        self._graph.synchronize()


def capture_graph(
    fn: Callable[["firelike.Tensor"], "firelike.Tensor"],
    example_input: "firelike.Tensor",
    warmup: int = 3,
) -> CapturedGraphRunner:
    """Warm up and capture `fn` into a native C++ CUDA Graph for ultra-low-latency replay."""
    return CapturedGraphRunner(fn, example_input, warmup=warmup)
