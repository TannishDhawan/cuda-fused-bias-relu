Fused Bias-ReLU CUDA Kernel & PyTorch C++ Extension

A systems-level investigation of operator fusion (BiasAdd + ReLU) on an NVIDIA Tesla T4 (Turing, sm_75), progressing from PyTorch workload profiling to a 128-bit float4 vectorized CUDA kernel integrated into PyTorch via pybind11 and benchmarked against torch.compile.

Engineering Progression

1. Workload Isolation (torch.profiler): Profiled MobileNetV3-Small and isolated standalone elementwise aten::add + aten::clamp_min launch and memory overhead.
2. Bottleneck Diagnosis (ncu): Used NVIDIA Nsight Compute and control kernels (empty_k, copy_k) to separate launch-latency-bound regimes (small tensors) from DRAM-bandwidth-bound regimes (large feature maps).
3. Kernel Optimization (kernels.cuh):
	• 2D Grid Mapping (grid.y = N * C): Eliminates per-element integer division/modulo ((i / hw) % c) in the hot loop.
	• 128-bit Vectorized Loads/Stores (float4): Issues LDG.E.128 / STG.E.128 instructions when 16-byte aligned and H * W % 4 == 0, with automatic scalar fallback for unaligned or odd spatial dimensions.
	• IEEE-754 Parity: Preserves NaN propagation (v < 0.0f ? 0.0f : v) to match PyTorch semantics (equal_nan=True).
4. PyTorch C++ Extension & Compiler Comparison (fused_ext.cu): Wrapped the dispatcher as a native PyTorch custom op and benchmarked head-to-head against PyTorch Eager and torch.compile (Inductor/Triton).

Hardware Profiling (Nsight Compute / ncu on 1×64×448×448)

Profiling the 2D-grid scalar kernel against the 128-bit float4 vectorized kernel (profile_vec4.cu) confirms that vectorization improves memory coalescing and drives sustained DRAM throughput to 85.29% of the Tesla T4 hardware peak:

Kernel Variant	GPU Duration (µs)	DRAM Bytes (MB)	Peak DRAM Throughput (%)	L1TEX Global Load Sectors
Unfused Baseline (add_bias + relu)
	997.37	225.80	—	—
Fused 1D Scalar (bias_relu)
	569.12	114.50	—	—
Fused 2D Scalar (bias_relu_scalar)
	508.58	114.06	70.50%	2,007,040
Fused 2D float4 (bias_relu_vec4)
	418.62	112.71	85.29%	1,705,984


End-to-End PyTorch & torch.compile Benchmarks (NVIDIA T4, Median Latency)


Shape	Elements	PyTorch Eager (µs)	torch.compile (µs)	Custom float4 CUDA (µs)	Speedup vs Eager	Speedup vs compile	Effective BW (GB/s)
1×64×8×8
	4,096	55.71	109.57	28.13	1.98x	3.90x	1.2
1×64×14×14
	12,544	40.80	94.82	19.74	2.07x	4.80x	5.1
1×64×28×28
	50,176	39.10	92.29	20.03	1.95x	4.61x	20.0
1×64×56×56
	200,704	39.62	101.98	21.12	1.88x	4.83x	76.0
1×64×112×112
	802,816	55.10	97.57	30.75	1.79x	3.17x	208.8
1×64×224×224
	3,211,264	222.91	135.46	107.17	2.08x	1.26x	239.7
1×64×448×448
	12,845,056	863.01	426.46	420.90	2.05x	1.01x	244.1
4×64×448×448
	51,380,224	3388.99	2615.23	1681.41	2.02x	1.56x	244.5


Key Takeaways

• Launch-Latency & Framework Overhead (≤ 1×64×112×112): Native C++/CUDA binding avoids both the second kernel launch and Python Dynamo guard overhead, outperforming PyTorch Eager by 1.79x–2.07x and torch.compile by 3.17x–4.83x.
• DRAM-Bandwidth Ceiling (≥ 1×64×224×224): Fusing cuts global DRAM traffic by 49.4% (from 225.8 MB down to 112.7 MB), saturating sustained T4 memory bandwidth at 244.5 GB/s (85.29% of theoretical peak) and outperforming torch.compile by 1.56x at batch size 4.


Repository Structure

• kernels.cuh — Scalar & float4 vectorized 2D-grid CUDA kernels + alignment dispatcher
• fused_ext.cu — PyTorch C++ / pybind11 extension
• bench_pytorch.py — Correctness suite (equal_nan=True + odd shapes) & benchmark vs Eager PyTorch and torch.compile
• bench.cu — Standalone C++ microbenchmark with empty_k and copy_k controls
• profile_vec4.cu — Nsight Compute (ncu) profiling harness
• Makefile — Build & profiling automation
• results/ — Saved profiler logs (ncu_vec4.txt, phase1_mobilenet.txt), CSVs, and benchmark plots

Quickstart

bash
# Install ninja if needed for PyTorch JIT compilation
pip install ninja

# Run PyTorch C++ extension correctness tests & benchmark vs torch.compile
make pytorch

# Build profiling binary & collect Nsight Compute metrics
make profile
Use code with caution.