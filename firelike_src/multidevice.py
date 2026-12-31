"""Native C++/CUDA always-sharded multiDevice support for firelike.

Usage:
    import firelike
    from firelike import multiDevice

    device = multiDevice([0, 1, 2, 3])
    x = firelike.randn(1024, 512)
    x_sharded = x.to(device)
    y = (x_sharded * 2.0 + 1.0).relu()
    total = y.sum()
    full = y.to("cpu")
"""
from __future__ import annotations

from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union

import firelike
from firelike._C import _firelike as _fl


_ACT_MAP = {
    None: _fl.ACT_NONE,
    "none": _fl.ACT_NONE,
    "relu": _fl.ACT_RELU,
    "gelu": _fl.ACT_GELU_TANH,
    "silu": _fl.ACT_SILU,
    "swish": _fl.ACT_SILU,
    "sigmoid": _fl.ACT_SIGMOID,
    "tanh": _fl.ACT_TANH,
}

_REDUCE_MAP = {
    "sum": _fl.REDUCE_SUM,
    "max": _fl.REDUCE_MAX,
    "min": _fl.REDUCE_MIN,
    "mean": _fl.REDUCE_MEAN,
}


def _parse_device_ids(devices: Sequence[Union[int, str, "firelike.device"]]) -> List[int]:
    ids: List[int] = []
    for d in devices:
        if isinstance(d, int):
            ids.append(d)
        elif isinstance(d, str):
            s = d.strip().lower()
            if s.startswith("cuda:"):
                ids.append(int(s.split(":", 1)[1]))
            elif s.isdigit():
                ids.append(int(s))
            else:
                raise ValueError(f"Unsupported device spec in multiDevice: {d!r}")
        elif hasattr(d, "index") and d.index is not None:
            ids.append(int(d.index))
        else:
            raise TypeError(f"Unsupported device spec in multiDevice: {d!r}")
    if not ids:
        raise ValueError("multiDevice requires at least one GPU device index")
    return ids


def multiDevice(
    devices: Sequence[Union[int, str, Any]],
    shard_dim: int = 0,
) -> "_fl._MultiDevice":
    """Create a native C++/CUDA sharded multi-GPU device group.

    Args:
        devices: Sequence of GPU indices (e.g. ``[0, 1, 2, 3]`` or ``["cuda:0", "cuda:1"]``).
        shard_dim: Dimension along which tensors are sharded when moved with ``x.to(device)``.
    """
    ids = _parse_device_ids(devices)
    return _fl._MultiDevice(ids, int(shard_dim))


class _ScatterAutogradFn(firelike.autograd.Function):
    @staticmethod
    def forward(ctx, x: "firelike.Tensor", md: "_fl._MultiDevice"):
        ctx.md = md
        ctx.src_device = x.device
        shards = _fl.md_scatter(x, md)
        return tuple(shards)

    @staticmethod
    def backward(ctx, *grad_shards):
        grad_x = _fl.md_gather(list(grad_shards), ctx.md, str(ctx.src_device))
        return grad_x, None


class _GatherAutogradFn(firelike.autograd.Function):
    @staticmethod
    def forward(ctx, md: "_fl._MultiDevice", target: str, *shards):
        ctx.md = md
        return _fl.md_gather(list(shards), md, target)

    @staticmethod
    def backward(ctx, grad_out):
        grad_shards = _fl.md_scatter(grad_out, ctx.md)
        return (None, None, *grad_shards)


def _tensor_to_multidevice(
    tensor: "firelike.Tensor",
    device: "_fl._MultiDevice",
    dtype: Optional[Any] = None,
    non_blocking: bool = False,
) -> "MultiDeviceTensor":
    """Called directly from C++ THPVariable_to when x.to(multiDevice(...)) is invoked."""
    src = tensor
    if dtype is not None and src.dtype != dtype:
        src = src.to(dtype=dtype, non_blocking=non_blocking)
    if src.requires_grad:
        shards = list(_ScatterAutogradFn.apply(src, device))
    else:
        shards = _fl.md_scatter(src, device)
    return MultiDeviceTensor(shards, device)


class MultiDeviceTensor:
    """Always-sharded tensor spanning multiple GPUs/CUDA streams via firelike's C++ engine."""

    __slots__ = ("_shards", "_device", "_shard_dim")

    def __init__(
        self,
        shards: List["firelike.Tensor"],
        device: "_fl._MultiDevice",
        shard_dim: Optional[int] = None,
    ):
        if not shards:
            raise ValueError("MultiDeviceTensor requires non-empty shards")
        self._shards: List["firelike.Tensor"] = list(shards)
        self._device = device
        self._shard_dim: int = device.shard_dim if shard_dim is None else int(shard_dim)

    @property
    def device(self) -> "_fl._MultiDevice":
        return self._device

    @property
    def shards(self) -> Tuple["firelike.Tensor", ...]:
        return tuple(self._shards)

    @property
    def shard_dim(self) -> int:
        return self._shard_dim

    @property
    def dtype(self):
        return self._shards[0].dtype

    @property
    def ndim(self) -> int:
        return self._shards[0].ndim

    def dim(self) -> int:
        return self._shards[0].dim()

    @property
    def requires_grad(self) -> bool:
        return any(s.requires_grad for s in self._shards)

    def requires_grad_(self, mode: bool = True) -> "MultiDeviceTensor":
        for s in self._shards:
            s.requires_grad_(mode)
        return self

    @property
    def shape(self) -> "firelike.Size":
        if self.ndim == 0:
            return firelike.Size([])
        d = self._shard_dim if self._shard_dim >= 0 else self._shard_dim + self.ndim
        dims = list(self._shards[0].shape)
        dims[d] = sum(s.shape[d] for s in self._shards)
        return firelike.Size(dims)

    def size(self, dim: Optional[int] = None):
        sh = self.shape
        return sh if dim is None else sh[dim]

    def numel(self) -> int:
        return sum(s.numel() for s in self._shards)

    def is_cuda(self) -> bool:
        return all(s.is_cuda for s in self._shards)

    def synchronize(self) -> None:
        self._device.synchronize()

    # ------------------------------------------------------------------
    # Placement / Collectives
    # ------------------------------------------------------------------
    def gather(self, target_device: Union[str, "firelike.device"] = "cuda:0") -> "firelike.Tensor":
        target = str(target_device)
        if self.requires_grad:
            return _GatherAutogradFn.apply(self._device, target, *self._shards)
        return _fl.md_gather(self._shards, self._device, target)

    def all_gather(self) -> "MultiDeviceTensor":
        gathered = _fl.md_all_gather(self._shards, self._device)
        return MultiDeviceTensor(gathered, self._device, self._shard_dim)

    def all_reduce(self, op: str = "sum") -> "MultiDeviceTensor":
        op_code = _REDUCE_MAP.get(op.lower())
        if op_code is None:
            raise ValueError(f"Unsupported all_reduce op: {op!r}")
        reduced = _fl.md_all_reduce(self._shards, self._device, op_code)
        return MultiDeviceTensor(reduced, self._device, self._shard_dim)

    def to(
        self,
        device: Optional[Any] = None,
        dtype: Optional[Any] = None,
        non_blocking: bool = False,
        copy: bool = False,
    ):
        if isinstance(device, _fl._MultiDevice):
            if device == self._device and dtype is None and not copy:
                return self
            full = self.gather("cuda:0")
            return _tensor_to_multidevice(full, device, dtype=dtype, non_blocking=non_blocking)
        if device is None:
            if dtype is None and not copy:
                return self
            new_shards = [
                s.to(dtype=dtype, non_blocking=non_blocking, copy=copy)
                for s in self._shards
            ]
            return MultiDeviceTensor(new_shards, self._device, self._shard_dim)
        # Moving from multiDevice -> single device (e.g. "cpu" or "cuda:0") gathers shards!
        target = str(device)
        gathered = self.gather(target)
        if dtype is not None and gathered.dtype != dtype:
            gathered = gathered.to(dtype=dtype, non_blocking=non_blocking)
        return gathered

    def cpu(self) -> "firelike.Tensor":
        return self.to("cpu")

    def cuda(self, device: int = 0) -> "firelike.Tensor":
        return self.to(f"cuda:{device}")

    def numpy(self):
        return self.cpu().detach().numpy()

    def item(self):
        return self.cpu().item()

    def clone(self) -> "MultiDeviceTensor":
        return MultiDeviceTensor([s.clone() for s in self._shards], self._device, self._shard_dim)

    def detach(self) -> "MultiDeviceTensor":
        return MultiDeviceTensor([s.detach() for s in self._shards], self._device, self._shard_dim)

    def backward(self, gradient: Optional[Any] = None, **kwargs):
        if self.numel() == 1:
            self.gather("cuda:0").backward(gradient, **kwargs)
        else:
            if gradient is None:
                raise RuntimeError("grad can be implicitly created only for scalar outputs")
            if isinstance(gradient, MultiDeviceTensor):
                for s, g in zip(self._shards, gradient._shards):
                    s.backward(g, **kwargs)
            else:
                self.gather("cuda:0").backward(gradient, **kwargs)

    # ------------------------------------------------------------------
    # Parallel Per-Shard Helpers
    # ------------------------------------------------------------------
    def _apply_unary(self, fn) -> "MultiDeviceTensor":
        phys = self._device.physical_devices
        ptrs = self._device.stream_ptrs
        out = []
        for s, dev_idx, ptr in zip(self._shards, phys, ptrs):
            ext = firelike.cuda.ExternalStream(ptr, device=dev_idx)
            with firelike.cuda.device(dev_idx), firelike.cuda.stream(ext):
                out.append(fn(s))
        return MultiDeviceTensor(out, self._device, self._shard_dim)

    def _apply_binary(self, other: Any, fn) -> "MultiDeviceTensor":
        phys = self._device.physical_devices
        ptrs = self._device.stream_ptrs
        out = []
        if isinstance(other, MultiDeviceTensor):
            if len(other._shards) != len(self._shards):
                raise ValueError("Shard count mismatch between MultiDeviceTensors")
            for a, b, dev_idx, ptr in zip(self._shards, other._shards, phys, ptrs):
                ext = firelike.cuda.ExternalStream(ptr, device=dev_idx)
                with firelike.cuda.device(dev_idx), firelike.cuda.stream(ext):
                    out.append(fn(a, b))
        elif isinstance(other, firelike.Tensor):
            # Replicate/broadcast non-sharded tensor to each shard's physical GPU
            for a, dev_idx, ptr in zip(self._shards, phys, ptrs):
                ext = firelike.cuda.ExternalStream(ptr, device=dev_idx)
                with firelike.cuda.device(dev_idx), firelike.cuda.stream(ext):
                    b = other if (other.is_cuda and other.device.index == dev_idx) else other.to(f"cuda:{dev_idx}", non_blocking=True)
                    out.append(fn(a, b))
        else:
            for a, dev_idx, ptr in zip(self._shards, phys, ptrs):
                ext = firelike.cuda.ExternalStream(ptr, device=dev_idx)
                with firelike.cuda.device(dev_idx), firelike.cuda.stream(ext):
                    out.append(fn(a, other))
        return MultiDeviceTensor(out, self._device, self._shard_dim)

    # ------------------------------------------------------------------
    # Native Fused CUDA Ops Across All Shards (Single C++ Call!)
    # ------------------------------------------------------------------
    def fused_affine_act(self, scale: float, bias: float, act: Optional[str] = "relu") -> "MultiDeviceTensor":
        act_code = _ACT_MAP[act.lower() if isinstance(act, str) else act]
        out = _fl.md_parallel_fused_affine_act(self._shards, self._device, float(scale), float(bias), act_code)
        return MultiDeviceTensor(out, self._device, self._shard_dim)

    def fused_chain(self, stages: Sequence[Tuple[float, float, Optional[str]]]) -> "MultiDeviceTensor":
        scales = [float(s[0]) for s in stages]
        biases = [float(s[1]) for s in stages]
        acts = [_ACT_MAP[s[2].lower() if isinstance(s[2], str) else s[2]] for s in stages]
        out = _fl.md_parallel_fused_chain(self._shards, self._device, scales, biases, acts)
        return MultiDeviceTensor(out, self._device, self._shard_dim)

    def fused_rms_norm(self, weight: "firelike.Tensor", eps: float = 1e-6) -> "MultiDeviceTensor":
        w_shards = [
            weight if (weight.is_cuda and weight.device.index == d) else weight.to(f"cuda:{d}")
            for d in self._device.physical_devices
        ]
        out = _fl.md_parallel_fused_rms_norm(self._shards, w_shards, self._device, float(eps))
        return MultiDeviceTensor(out, self._device, self._shard_dim)

    def fused_mlp(
        self,
        w1: "firelike.Tensor",
        b1: "firelike.Tensor",
        w2: "firelike.Tensor",
        b2: "firelike.Tensor",
        act: str = "gelu",
    ) -> "MultiDeviceTensor":
        act_code = _ACT_MAP[act.lower()]
        phys = self._device.physical_devices
        def _repl(t):
            return [t if (t.is_cuda and t.device.index == d) else t.to(f"cuda:{d}") for d in phys]
        out = _fl.md_parallel_fused_mlp(
            self._shards, _repl(w1), _repl(b1), _repl(w2), _repl(b2), self._device, act_code
        )
        return MultiDeviceTensor(out, self._device, self._shard_dim)

    # ------------------------------------------------------------------
    # Standard Operators & Reductions
    # ------------------------------------------------------------------
    def __add__(self, other): return self._apply_binary(other, lambda a, b: a + b)
    def __radd__(self, other): return self._apply_binary(other, lambda a, b: b + a)
    def __sub__(self, other): return self._apply_binary(other, lambda a, b: a - b)
    def __rsub__(self, other): return self._apply_binary(other, lambda a, b: b - a)
    def __mul__(self, other): return self._apply_binary(other, lambda a, b: a * b)
    def __rmul__(self, other): return self._apply_binary(other, lambda a, b: b * a)
    def __truediv__(self, other): return self._apply_binary(other, lambda a, b: a / b)
    def __rtruediv__(self, other): return self._apply_binary(other, lambda a, b: b / a)
    def __pow__(self, other): return self._apply_binary(other, lambda a, b: a ** b)
    def __neg__(self): return self._apply_unary(lambda a: -a)
    def __abs__(self): return self._apply_unary(lambda a: a.abs())

    def relu(self): return self._apply_unary(lambda a: a.relu())
    def gelu(self): return self._apply_unary(lambda a: firelike.nn.functional.gelu(a))
    def silu(self): return self._apply_unary(lambda a: firelike.nn.functional.silu(a))
    def sigmoid(self): return self._apply_unary(lambda a: a.sigmoid())
    def tanh(self): return self._apply_unary(lambda a: a.tanh())
    def exp(self): return self._apply_unary(lambda a: a.exp())
    def log(self): return self._apply_unary(lambda a: a.log())
    def sqrt(self): return self._apply_unary(lambda a: a.sqrt())
    def abs(self): return self._apply_unary(lambda a: a.abs())
    def clamp(self, min=None, max=None): return self._apply_unary(lambda a: a.clamp(min=min, max=max))

    def matmul(self, other: Any) -> "MultiDeviceTensor":
        phys = self._device.physical_devices
        if isinstance(other, MultiDeviceTensor):
            # Gather right operand so row-sharded A @ full B -> row-sharded C
            b_full = other.gather(f"cuda:{phys[0]}")
            b_shards = [b_full if d == phys[0] else b_full.to(f"cuda:{d}") for d in phys]
        elif isinstance(other, firelike.Tensor):
            b_shards = [other if (other.is_cuda and other.device.index == d) else other.to(f"cuda:{d}") for d in phys]
        else:
            raise TypeError(f"Unsupported matmul operand: {type(other)}")
        out = _fl.md_parallel_matmul(self._shards, b_shards, self._device)
        return MultiDeviceTensor(out, self._device, self._shard_dim)

    def __matmul__(self, other):
        return self.matmul(other)

    def _run_on_shard_streams(self, fn):
        phys = self._device.physical_devices
        ptrs = self._device.stream_ptrs
        out = []
        for s, dev_idx, ptr in zip(self._shards, phys, ptrs):
            ext = firelike.cuda.ExternalStream(ptr, device=dev_idx)
            with firelike.cuda.device(dev_idx), firelike.cuda.stream(ext):
                out.append(fn(s))
        return out

    def sum(self, dim: Optional[int] = None, keepdim: bool = False):
        if dim is None:
            local_sums = self._run_on_shard_streams(lambda s: s.sum())
            reduced = _fl.md_all_reduce(local_sums, self._device, _fl.REDUCE_SUM)
            return reduced[0]
        d = dim if dim >= 0 else dim + self.ndim
        sd = self._shard_dim if self._shard_dim >= 0 else self._shard_dim + self.ndim
        if d == sd:
            local_sums = self._run_on_shard_streams(lambda s: s.sum(dim=d, keepdim=keepdim))
            reduced = _fl.md_all_reduce(local_sums, self._device, _fl.REDUCE_SUM)
            return reduced[0]
        new_sd = sd - 1 if (not keepdim and d < sd) else sd
        return MultiDeviceTensor(
            self._run_on_shard_streams(lambda s: s.sum(dim=d, keepdim=keepdim)),
            self._device,
            new_sd,
        )

    def mean(self, dim: Optional[int] = None, keepdim: bool = False):
        if dim is None:
            return self.sum() / float(self.numel())
        d = dim if dim >= 0 else dim + self.ndim
        sd = self._shard_dim if self._shard_dim >= 0 else self._shard_dim + self.ndim
        if d == sd:
            return self.sum(dim=d, keepdim=keepdim) / float(self.shape[d])
        new_sd = sd - 1 if (not keepdim and d < sd) else sd
        return MultiDeviceTensor(
            self._run_on_shard_streams(lambda s: s.mean(dim=d, keepdim=keepdim)),
            self._device,
            new_sd,
        )

    def max(self, dim: Optional[int] = None, keepdim: bool = False):
        if dim is None:
            local_max = self._run_on_shard_streams(lambda s: s.max())
            reduced = _fl.md_all_reduce(local_max, self._device, _fl.REDUCE_MAX)
            return reduced[0]
        return self.gather("cuda:0").max(dim=dim, keepdim=keepdim)

    def min(self, dim: Optional[int] = None, keepdim: bool = False):
        if dim is None:
            local_min = self._run_on_shard_streams(lambda s: s.min())
            reduced = _fl.md_all_reduce(local_min, self._device, _fl.REDUCE_MIN)
            return reduced[0]
        return self.gather("cuda:0").min(dim=dim, keepdim=keepdim)

    def softmax(self, dim: int = -1) -> "MultiDeviceTensor":
        d = dim if dim >= 0 else dim + self.ndim
        sd = self._shard_dim if self._shard_dim >= 0 else self._shard_dim + self.ndim
        if d != sd:
            return self._apply_unary(lambda a: firelike.softmax(a, dim=d))
        full = firelike.softmax(self.gather("cuda:0"), dim=d)
        return _tensor_to_multidevice(full, self._device)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is firelike.relu or func is firelike.nn.functional.relu:
            return args[0].relu()
        if func is firelike.nn.functional.gelu:
            return args[0].gelu()
        if func is firelike.nn.functional.silu:
            return args[0].silu()
        if func is firelike.sigmoid:
            return args[0].sigmoid()
        if func is firelike.tanh:
            return args[0].tanh()
        if func is firelike.exp:
            return args[0].exp()
        if func is firelike.sqrt:
            return args[0].sqrt()
        if func is firelike.sum:
            return args[0].sum(**kwargs)
        if func is firelike.mean:
            return args[0].mean(**kwargs)
        if func is firelike.matmul or func is firelike.mm:
            return args[0].matmul(args[1])
        if func is firelike.nn.functional.linear:
            x, weight = args[0], args[1]
            bias = args[2] if len(args) > 2 else kwargs.get("bias")
            out = x.matmul(weight.t())
            if bias is not None:
                out = out + bias
            return out
        # Fallback: gather MultiDeviceTensor args, run op, re-shard if output matches shape
        md_ref = None
        def _unwrap(v):
            nonlocal md_ref
            if isinstance(v, MultiDeviceTensor):
                md_ref = v._device
                return v.gather("cuda:0")
            return v
        new_args = tuple(_unwrap(a) for a in args)
        new_kwargs = {k: _unwrap(v) for k, v in kwargs.items()}
        res = func(*new_args, **new_kwargs)
        if md_ref is not None and isinstance(res, firelike.Tensor) and res.ndim > 0:
            return _tensor_to_multidevice(res, md_ref)
        return res

    def __repr__(self) -> str:
        shard_shapes = [tuple(s.shape) for s in self._shards]
        return (
            f"MultiDeviceTensor(shape={tuple(self.shape)}, dtype={self.dtype}, "
            f"device={self._device}, shards={shard_shapes})"
        )
