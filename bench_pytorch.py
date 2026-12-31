import os
import torch
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.cpp_extension import load

D = "/content/drive/MyDrive/fused-bias-relu"

print("Compiling PyTorch C++ CUDA extension...")
fused_ext = load(
    name="fused_ext",
    sources=[f"{D}/fused_ext.cu"],
    extra_cuda_cflags=["-O3", "-arch=sm_75"],
    verbose=False,
)

def eager_bias_relu(x, b):
    return torch.relu(x + b.view(1, -1, 1, 1))

compiled_bias_relu = torch.compile(eager_bias_relu)

def verify_correctness():
    shapes = [
        (1, 1, 1, 1),       # scalar fallback
        (2, 3, 7, 7),       # non-multiple of 4 & 256
        (1, 64, 56, 56),    # float4 vectorized path
        (4, 32, 31, 29),    # odd spatial dims
    ]
    for shape in shapes:
        x = torch.randn(shape, device="cuda", dtype=torch.float32)
        b = torch.randn(shape[1], device="cuda", dtype=torch.float32)
        x[0, 0, 0, 0] = float("nan")  # verify NaN propagation

        ref = eager_bias_relu(x, b)
        out = fused_ext.bias_relu(x, b)
        torch.testing.assert_close(ref, out, rtol=0, atol=0, equal_nan=True)
    print("PASS: All PyTorch & NaN correctness tests passed!\n")

def benchmark_fn(fn, x, b, warmup=30, iters=200):
    for _ in range(warmup):
        fn(x, b)
    torch.cuda.synchronize()

    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        start_events[i].record()
        fn(x, b)
        end_events[i].record()
    torch.cuda.synchronize()

    times_us = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(start_events, end_events))
    return times_us[iters // 2]  # median latency in microseconds

if __name__ == "__main__":
    verify_correctness()

    # Bring GPU clocks up
    warm_x = torch.randn((4, 64, 448, 448), device="cuda")
    warm_b = torch.randn(64, device="cuda")
    for _ in range(50):
        fused_ext.bias_relu(warm_x, warm_b)
    torch.cuda.synchronize()

    shapes = [
        (1, 64, 8, 8),
        (1, 64, 14, 14),
        (1, 64, 28, 28),
        (1, 64, 56, 56),
        (1, 64, 112, 112),
        (1, 64, 224, 224),
        (1, 64, 448, 448),
        (4, 64, 448, 448),
    ]

    rows = []
    for s in shapes:
        x = torch.randn(s, device="cuda", dtype=torch.float32)
        b = torch.randn(s[1], device="cuda", dtype=torch.float32)
        n = x.numel()

        # Trigger Triton compilation before timing
        for _ in range(10):
            compiled_bias_relu(x, b)
        torch.cuda.synchronize()

        t_eager = benchmark_fn(eager_bias_relu, x, b)
        t_compile = benchmark_fn(compiled_bias_relu, x, b)
        t_custom = benchmark_fn(fused_ext.bias_relu, x, b)

        # Effective DRAM bandwidth (8 bytes/elem: 4B read + 4B write)
        custom_gbps = (8.0 * n) / (t_custom * 1e3)

        rows.append({
            "Shape": f"{s[0]}x{s[1]}x{s[2]}x{s[3]}",
            "Elements": n,
            "Eager_us": round(t_eager, 2),
            "Compile_us": round(t_compile, 2),
            "CustomCUDA_us": round(t_custom, 2),
            "Speedup_vs_Eager": round(t_eager / t_custom, 2),
            "Speedup_vs_Compile": round(t_compile / t_custom, 2),
            "Custom_GBps": round(custom_gbps, 1),
        })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(f"{D}/results/pytorch_comparison.csv", index=False)

    # Plot PyTorch Eager vs torch.compile vs Custom float4 CUDA
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    df.plot(x="Elements", y=["Eager_us", "Compile_us", "CustomCUDA_us"],
            ax=ax[0], logx=True, logy=True, marker="o", ylabel="Median Latency (µs)",
            title="Latency: PyTorch Eager vs torch.compile vs Custom CUDA")
    df.plot(x="Elements", y=["Speedup_vs_Eager", "Speedup_vs_Compile"],
            ax=ax[1], logx=True, marker="o", ylabel="Speedup (x)",
            title="Custom float4 CUDA Speedup")
    ax[1].axhline(1.0, color="gray", linestyle="--", linewidth=1)
    plt.tight_layout()
    plt.savefig(f"{D}/results/pytorch_comparison.png", dpi=150)
    print("\nSaved results/pytorch_comparison.csv and results/pytorch_comparison.png")
