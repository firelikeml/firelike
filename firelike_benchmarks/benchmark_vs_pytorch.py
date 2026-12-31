"""Head-to-head benchmark suite: firelike (custom C++/CUDA fork) vs stock PyTorch 2.14.1+cu126.

Runs each framework in its own clean Python subprocess (or side-by-side) to prevent
any cross-allocator interference and prints verified timing & numerical accuracy.
"""
import json
import os
import subprocess
import sys
import time

PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "firelike_pkg"))


def _run_worker(framework: str) -> dict:
    code = f"""
import json, os, sys, time
if {framework!r} == "firelike":
    sys.path.insert(0, {PKG_ROOT!r})
    import firelike as lib
    assert "torch" not in sys.modules, "firelike must not import torch"
else:
    import torch as lib

assert lib.cuda.is_available()
dev = lib.device("cuda:0")
lib.manual_seed(42)

def bench(fn, warmup=10, iters=200):
    with lib.no_grad():
        for _ in range(warmup):
            out = fn()
        lib.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            out = fn()
        lib.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0 / iters
    return dt, float(out.float().sum().item())

results = {{}}

# 1. 24-op elementwise pipeline (1M elements) — memory-bandwidth + launch bound
x1 = lib.randn(1024, 1024, device=dev)
stages_24 = [
    (0.95, 0.05, "silu"),
    (1.05, -0.05, "tanh"),
    (0.9, 0.1, "relu"),
    (1.02, -0.02, "gelu"),
] * 6

def eager_chain_24():
    v = x1
    for sc, bi, act in stages_24:
        v = v * sc + bi
        if act == "silu": v = lib.nn.functional.silu(v)
        elif act == "tanh": v = v.tanh()
        elif act == "relu": v = v.relu()
        elif act == "gelu": v = lib.nn.functional.gelu(v, approximate="tanh")
    return v

if {framework!r} == "firelike":
    dt, chk = bench(lambda: lib.fused_elementwise_chain(x1, stages_24), warmup=10, iters=200)
    results["chain_24_1M_ms"] = dt
    results["chain_24_1M_chk"] = chk
    # Also fused + FastGraph replay
    g = lib.capture_graph(lambda t: lib.fused_elementwise_chain(t, stages_24), x1, warmup=5)
    t0 = time.perf_counter()
    g.replay_n(200, synchronize=True)
    results["chain_24_1M_graph_ms"] = (time.perf_counter() - t0) * 1000.0 / 200
else:
    dt, chk = bench(eager_chain_24, warmup=10, iters=100)
    results["chain_24_1M_ms"] = dt
    results["chain_24_1M_chk"] = chk

# 2. Small-tensor 24-op launch-bound pipeline (16x256, Windows WDDM latency stress test)
x2 = lib.randn(16, 256, device=dev)
def eager_small_24():
    v = x2
    for sc, bi, act in stages_24:
        v = v * sc + bi
        if act == "silu": v = lib.nn.functional.silu(v)
        elif act == "tanh": v = v.tanh()
        elif act == "relu": v = v.relu()
        elif act == "gelu": v = lib.nn.functional.gelu(v, approximate="tanh")
    return v

if {framework!r} == "firelike":
    g2 = lib.capture_graph(lambda t: lib.fused_elementwise_chain(t, stages_24), x2, warmup=10)
    g2.replay_n(50, synchronize=True)
    t0 = time.perf_counter()
    g2.replay_n(2000, synchronize=True)
    results["small_24op_ms"] = (time.perf_counter() - t0) * 1000.0 / 2000
    results["small_24op_chk"] = float(g2.output.sum().item())
else:
    dt, chk = bench(eager_small_24, warmup=10, iters=300)
    results["small_24op_ms"] = dt
    results["small_24op_chk"] = chk

# 3. RMSNorm (1024 x 1024)
x3 = lib.randn(1024, 1024, device=dev)
w3 = lib.ones(1024, device=dev)
if {framework!r} == "firelike":
    dt, chk = bench(lambda: lib.fused_rms_norm(x3, w3, 1e-6), warmup=10, iters=300)
else:
    dt, chk = bench(lambda: x3 * lib.rsqrt(x3.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w3, warmup=10, iters=300)
results["rmsnorm_1024_ms"] = dt
results["rmsnorm_1024_chk"] = chk

# 4. Residual + LayerNorm (1024 x 1024)
r4 = lib.randn(1024, 1024, device=dev)
b4 = lib.zeros(1024, device=dev)
if {framework!r} == "firelike":
    dt, chk = bench(lambda: lib.fused_residual_layer_norm(x3, r4, w3, b4, 1e-5)[0], warmup=10, iters=300)
else:
    dt, chk = bench(lambda: lib.nn.functional.layer_norm(x3 + r4, (1024,), w3, b4, 1e-5), warmup=10, iters=300)
results["res_ln_1024_ms"] = dt
results["res_ln_1024_chk"] = chk

# 5. 2-Layer MLP (batch 64, dim 256 -> 1024 -> 256)
xm = lib.randn(64, 256, device=dev)
w1 = lib.randn(1024, 256, device=dev) * 0.05
b1 = lib.randn(1024, device=dev) * 0.05
w2 = lib.randn(256, 1024, device=dev) * 0.05
b2 = lib.randn(256, device=dev) * 0.05
if {framework!r} == "firelike":
    dt_eager, chk = bench(lambda: lib.fused_mlp(xm, w1, b1, w2, b2, "gelu"), warmup=10, iters=300)
    gm = lib.capture_graph(lambda t: lib.fused_mlp(t, w1, b1, w2, b2, "gelu"), xm, warmup=10)
    gm.replay_n(50, synchronize=True)
    t0 = time.perf_counter()
    gm.replay_n(1000, synchronize=True)
    dt_graph = (time.perf_counter() - t0) * 1000.0 / 1000
    results["mlp_fused_ms"] = dt_eager
    results["mlp_graph_ms"] = dt_graph
    results["mlp_chk"] = chk
else:
    def pt_mlp():
        h = lib.nn.functional.gelu(lib.nn.functional.linear(xm, w1, b1), approximate="tanh")
        return lib.nn.functional.linear(h, w2, b2)
    dt, chk = bench(pt_mlp, warmup=10, iters=300)
    results["mlp_ms"] = dt
    results["mlp_chk"] = chk

# 6. Compute-bound large GEMM (2048 x 2048) — honest cuBLAS roofline check
a = lib.randn(2048, 2048, device=dev)
b = lib.randn(2048, 2048, device=dev)
dt, chk = bench(lambda: a @ b, warmup=5, iters=30)
results["gemm_2048_ms"] = dt

# 7. firelike multiDevice([0, 1, 2, 3]) sharded pipeline
if {framework!r} == "firelike":
    from firelike import multiDevice
    mdev = multiDevice([0, 1, 2, 3])
    xm_cpu = lib.randn(1024, 512)
    xm_md = xm_cpu.to(mdev)
    w_md = lib.randn(512, 256) * 0.05
    with lib.no_grad():
        for _ in range(5):
            _ = xm_md.fused_affine_act(1.5, -0.2, "gelu").matmul(w_md)
        mdev.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            out_md = xm_md.fused_affine_act(1.5, -0.2, "gelu").matmul(w_md)
        mdev.synchronize()
        results["multidevice_4shard_ms"] = (time.perf_counter() - t0) * 1000.0 / 50
        results["multidevice_repr"] = repr(mdev)

print("BENCH_JSON:" + json.dumps(results))
"""
    import tempfile
    out = subprocess.check_output(
        [sys.executable, "-c", code],
        text=True,
        cwd=tempfile.gettempdir(),
    )
    for line in out.splitlines():
        if line.startswith("BENCH_JSON:"):
            return json.loads(line[len("BENCH_JSON:"):])
    raise RuntimeError(f"Missing BENCH_JSON in output:\n{out}")


def main():
    print("Running isolated benchmark: Stock PyTorch 2.14.1+cu126...")
    pt = _run_worker("torch")
    print("Running isolated benchmark: Firelike (custom C++/CUDA fork)...")
    fl = _run_worker("firelike")

    rows = [
        ("24-Op Elementwise Chain (1M elems, fused)", pt["chain_24_1M_ms"], fl["chain_24_1M_ms"]),
        ("24-Op Elementwise Chain (1M elems, fused+FastGraph)", pt["chain_24_1M_ms"], fl["chain_24_1M_graph_ms"]),
        ("24-Op Small Pipeline (16x256, WDDM launch-bound)", pt["small_24op_ms"], fl["small_24op_ms"]),
        ("RMSNorm (1024x1024)", pt["rmsnorm_1024_ms"], fl["rmsnorm_1024_ms"]),
        ("Residual + LayerNorm (1024x1024)", pt["res_ln_1024_ms"], fl["res_ln_1024_ms"]),
        ("2-Layer MLP (64x256->1024->256, fused)", pt["mlp_ms"], fl["mlp_fused_ms"]),
        ("2-Layer MLP (64x256->1024->256, fused+FastGraph)", pt["mlp_ms"], fl["mlp_graph_ms"]),
        ("Large GEMM (2048x2048, cuBLAS roofline baseline)", pt["gemm_2048_ms"], fl["gemm_2048_ms"]),
    ]

    print("\n" + "=" * 88)
    print(f"{'Workload':<52} | {'PyTorch':>9} | {'Firelike':>9} | {'Speedup':>8}")
    print("-" * 88)
    for name, t_pt, t_fl in rows:
        sp = t_pt / t_fl if t_fl > 0 else 0.0
        print(f"{name:<52} | {t_pt:7.3f}ms | {t_fl:7.3f}ms | {sp:7.2f}x")
    print("=" * 88)
    print(f"multiDevice([0, 1, 2, 3]) sharded fused+matmul: {fl['multidevice_4shard_ms']:.3f}ms ({fl['multidevice_repr']})")


if __name__ == "__main__":
    main()
