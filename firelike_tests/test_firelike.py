"""Comprehensive test suite for firelike (standalone PyTorch/CUDA fork).

Run from workspace root:
    python firelike_tests/test_firelike.py
"""
import os
import sys

# Ensure we import our freshly built standalone firelike package
PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "firelike_pkg"))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

import firelike
from firelike import multiDevice, MultiDeviceTensor


def test_01_standalone_no_torch_import():
    assert "torch" not in sys.modules, (
        "FAIL: 'torch' was imported! firelike must be 100% standalone, not a wrapper."
    )
    info = firelike.engine_info()
    print("[PASS] Standalone check: 'torch' NOT in sys.modules. Engine info:", info)
    assert info["name"] == "firelike"
    assert info["native_cpp_cuda"] is True
    assert firelike.cuda.is_available(), "CUDA must be available on Quadro P620"


def test_02_core_cuda_and_cudnn():
    x = firelike.randn(64, 128, device="cuda", requires_grad=True)
    w = firelike.randn(128, 64, device="cuda", requires_grad=True)
    y = (x @ w).relu().sum()
    y.backward()
    assert x.grad is not None and x.grad.shape == x.shape
    assert w.grad is not None and w.grad.shape == w.shape

    # Verify cuDNN 9.10.2 convolution works cleanly on sm_61
    conv = firelike.nn.Conv2d(8, 16, kernel_size=3, padding=1).cuda()
    img = firelike.randn(4, 8, 16, 16, device="cuda")
    out = conv(img)
    assert out.shape == (4, 16, 16, 16)
    firelike.cuda.synchronize()
    print("[PASS] Core CUDA matmul, autograd, and cuDNN Conv2d verified.")


def test_03_fused_cuda_kernels_accuracy():
    # 1. fused_affine_act (including non-multiple-of-4 tail)
    for n in (1024, 1027, 65539):
        x = firelike.randn(n, device="cuda")
        for act in ("none", "relu", "gelu", "silu", "sigmoid", "tanh"):
            out = firelike.fused_affine_act(x, 1.75, -0.35, act=act)
            ref = x * 1.75 - 0.35
            if act == "relu":
                ref = ref.relu()
            elif act == "gelu":
                ref = firelike.nn.functional.gelu(ref, approximate="tanh")
            elif act == "silu":
                ref = firelike.nn.functional.silu(ref)
            elif act == "sigmoid":
                ref = ref.sigmoid()
            elif act == "tanh":
                ref = ref.tanh()
            max_diff = (out - ref).abs().max().item()
            assert max_diff < 1e-4, f"fused_affine_act({act}, n={n}) max_diff={max_diff}"

    # 2. fused_elementwise_chain (16 stages in 1 register-resident kernel)
    x = firelike.randn(4099, device="cuda")
    stages = [(0.9, 0.1, "silu"), (1.1, -0.2, "tanh"), (0.8, 0.05, "relu"), (1.05, -0.1, "gelu")] * 4
    out = firelike.fused_elementwise_chain(x, stages)
    ref = x.clone()
    for sc, bi, act in stages:
        ref = ref * sc + bi
        if act == "silu":
            ref = firelike.nn.functional.silu(ref)
        elif act == "tanh":
            ref = ref.tanh()
        elif act == "relu":
            ref = ref.relu()
        elif act == "gelu":
            ref = firelike.nn.functional.gelu(ref, approximate="tanh")
    max_diff = (out - ref).abs().max().item()
    assert max_diff < 1e-3, f"fused_elementwise_chain max_diff={max_diff}"

    # 3. fused_bias_act (divisible and non-divisible by 4)
    for cols in (256, 259):
        x = firelike.randn(32, cols, device="cuda")
        b = firelike.randn(cols, device="cuda")
        out = firelike.fused_bias_act(x, b, act="gelu")
        ref = firelike.nn.functional.gelu(x + b, approximate="tanh")
        assert (out - ref).abs().max().item() < 1e-4

    # 4. fused_rms_norm
    for cols in (512, 515):
        x = firelike.randn(64, cols, device="cuda")
        w = firelike.randn(cols, device="cuda")
        out = firelike.fused_rms_norm(x, w, eps=1e-6)
        ref = x * firelike.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w
        max_diff = (out - ref).abs().max().item()
        assert max_diff < 1e-4, f"fused_rms_norm(cols={cols}) max_diff={max_diff}"

    # 5. fused_residual_layer_norm
    x = firelike.randn(32, 512, device="cuda")
    res = firelike.randn(32, 512, device="cuda")
    w = firelike.randn(512, device="cuda")
    b = firelike.randn(512, device="cuda")
    out, hidden = firelike.fused_residual_layer_norm(x, res, w, b, eps=1e-5)
    ref_h = x + res
    ref_out = firelike.nn.functional.layer_norm(ref_h, (512,), w, b, 1e-5)
    assert (hidden - ref_h).abs().max().item() < 1e-5
    assert (out - ref_out).abs().max().item() < 1e-4

    # 6. fused_mlp
    x = firelike.randn(64, 256, device="cuda")
    w1 = firelike.randn(512, 256, device="cuda") * 0.05
    b1 = firelike.randn(512, device="cuda") * 0.05
    w2 = firelike.randn(256, 512, device="cuda") * 0.05
    b2 = firelike.randn(256, device="cuda") * 0.05
    out = firelike.fused_mlp(x, w1, b1, w2, b2, act="gelu")
    ref = firelike.nn.functional.linear(
        firelike.nn.functional.gelu(firelike.nn.functional.linear(x, w1, b1), approximate="tanh"),
        w2,
        b2,
    )
    assert (out - ref).abs().max().item() < 1e-4
    print("[PASS] All 6 custom vectorized CUDA kernels verified numerically accurate.")


def test_04_fast_graph_capture_and_replay():
    w1 = firelike.randn(256, 128, device="cuda") * 0.05
    b1 = firelike.randn(256, device="cuda") * 0.05
    w2 = firelike.randn(128, 256, device="cuda") * 0.05
    b2 = firelike.randn(128, device="cuda") * 0.05
    rmsw = firelike.ones(128, device="cuda")

    def block(inp):
        h = firelike.fused_mlp(inp, w1, b1, w2, b2, act="gelu")
        return firelike.fused_rms_norm(h + inp, rmsw)

    x1 = firelike.randn(32, 128, device="cuda")
    runner = firelike.capture_graph(block, x1, warmup=3)

    x2 = firelike.randn(32, 128, device="cuda")
    out_graph = runner(x2).clone()
    runner.synchronize()
    out_ref = block(x2)
    max_diff = (out_graph - out_ref).abs().max().item()
    assert max_diff < 1e-5, f"FastGraph output mismatch: {max_diff}"

    runner.replay_n(10, synchronize=True)
    assert (runner.output - out_ref).abs().max().item() < 1e-5
    print("[PASS] Native C++ FastGraph CUDA Graph capture & replay verified.")


def test_05_native_multidevice_always_sharded():
    # Exact user-requested API:
    device = multiDevice([0, 1, 2, 3])
    print("  Created device:", device)
    assert len(device) == 4
    assert list(device.devices) == [0, 1, 2, 3]

    # Even split: (1024, 256) -> 4 shards of (256, 256)
    x_cpu = firelike.randn(1024, 256)
    x_md = x_cpu.to(device)
    assert isinstance(x_md, MultiDeviceTensor)
    assert x_md.shape == (1024, 256)
    assert len(x_md.shards) == 4
    assert all(s.shape == (256, 256) for s in x_md.shards)
    assert x_md.device == device

    # Round-trip gather back to CPU
    assert (x_md.to("cpu") - x_cpu).abs().max().item() < 1e-6

    # Uneven split: (103, 64) -> shards of 26, 26, 26, 25
    x_uneven = firelike.randn(103, 64)
    u_md = x_uneven.to(device)
    assert [s.shape[0] for s in u_md.shards] == [26, 26, 26, 25]
    assert (u_md.to("cpu") - x_uneven).abs().max().item() < 1e-6

    # Parallel pointwise ops across all 4 shard streams
    y_md = (x_md * 2.5 - 0.75).relu()
    y_ref = (x_cpu * 2.5 - 0.75).relu()
    assert (y_md.to("cpu") - y_ref).abs().max().item() < 1e-5

    # Collective reductions across shards (C++ AllReduce)
    assert abs(y_md.sum().item() - y_ref.sum().item()) < 1e-1
    assert abs(y_md.mean().item() - y_ref.mean().item()) < 1e-4
    assert abs(y_md.max().item() - y_ref.max().item()) < 1e-5
    assert abs(y_md.min().item() - y_ref.min().item()) < 1e-5
    assert (y_md.sum(dim=0).cpu() - y_ref.sum(dim=0)).abs().max().item() < 1e-2
    assert (y_md.sum(dim=1).cpu() - y_ref.sum(dim=1)).abs().max().item() < 1e-3

    # Sharded matmul: [1024, 256] (sharded) @ [256, 128] (weight) -> [1024, 128] (sharded)
    w = firelike.randn(256, 128) * 0.1
    mm_md = x_md @ w
    mm_ref = x_cpu @ w
    assert isinstance(mm_md, MultiDeviceTensor)
    assert mm_md.shape == (1024, 128)
    assert (mm_md.to("cpu") - mm_ref).abs().max().item() < 1e-3

    # Sharded fused CUDA kernels dispatched in ONE C++ call across all 4 streams
    rmsw = firelike.ones(256)
    rms_md = x_md.fused_rms_norm(rmsw, eps=1e-6)
    rms_ref = x_cpu * firelike.rsqrt(x_cpu.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * rmsw
    assert (rms_md.to("cpu") - rms_ref).abs().max().item() < 1e-4

    # Autograd backward through x.to(multiDevice([0, 1, 2, 3]))
    x_ag = firelike.randn(64, 32, requires_grad=True)
    loss = ((x_ag.to(device) * 3.0).relu()).gather("cuda:0").sum()
    loss.backward()
    x_ref = x_ag.detach().clone().requires_grad_(True)
    ((x_ref * 3.0).relu()).sum().backward()
    assert (x_ag.grad - x_ref.grad).abs().max().item() < 1e-5

    # Resharding from 4 shards -> 2 shards
    dev2 = multiDevice([0, 1])
    x_md2 = x_md.to(dev2)
    assert len(x_md2.shards) == 2
    assert (x_md2.to("cpu") - x_cpu).abs().max().item() < 1e-6

    # Confirm torch is STILL never loaded!
    assert "torch" not in sys.modules
    print("[PASS] Native C++/CUDA multiDevice([0, 1, 2, 3]) sharding, collectives, matmul, fused ops & autograd verified!")


if __name__ == "__main__":
    test_01_standalone_no_torch_import()
    test_02_core_cuda_and_cudnn()
    test_03_fused_cuda_kernels_accuracy()
    test_04_fast_graph_capture_and_replay()
    test_05_native_multidevice_always_sharded()
    print("\nALL FIRELKE TESTS PASSED! ('torch' never imported)")
