# Fused Bias-ReLU: a CUDA kernel and PyTorch C++ extension

How much does fusing `relu(x + b[c])` on NCHW float32 tensors save on an NVIDIA T4 (`sm_75`), and where does the saving come from?

## Findings

- **Fusion halves the cost of the unfused CUDA pair** (about 2x in the C++ sweep).
- **At large sizes the fused scalar kernel runs at the speed of a plain copy**, so memory traffic is the limit.
- **`float4` is not a general win.** It is 34% faster than 2D scalar at 200K elements but 3–4% slower from 800K up.
- **Against `torch.compile` the result depends on size**, from 6.6x faster to slightly slower (0.95x).

## Where the time goes

C++ benchmark on a warmed-up T4, median of 15 randomized trials (µs per call):

| Elements | Empty | Copy | Unfused | Fused 1D | 2D scalar | 2D `float4` |
|---:|---:|---:|---:|---:|---:|---:|
| 12,544 | 2.46 | 2.46 | 5.02 | 2.49 | 2.46 | 2.47 |
| 200,704 | 2.46 | 3.48 | 8.20 | 4.73 | 4.69 | 3.09 |
| 802,816 | 2.43 | 27.68 | 56.01 | 28.13 | 28.07 | 28.89 |
| 12,845,056 | 2.61 | 414.0 | 829.7 | 416.1 | 415.8 | 431.3 |
| 51,380,224 | 3.68 | 1646.1 | 3288.5 | 1651.5 | 1652.9 | 1725.0 |

Up to about 50K elements a fused kernel costs the same as an empty one: launch overhead dominates.

The dispatcher still picks `float4` whenever alignment allows, so large tensors pay the 3–4%.

### A profiling pitfall

Nsight Compute reported `float4` at 417 µs and 2D scalar at 551 µs for 1×64×448×448, which looks like a 24% win. The warmed-up, randomized sweep does not reproduce it. The profiling harness has no warm-up and always runs scalar first, so clock ramp is a likely cause, though not a confirmed one. Use `ncu` here for traffic counters, not for comparing durations.

DRAM traffic for the fused kernels is about 113–115 MB. An earlier run of the unfused pair measured 225.7 MB.

## Against PyTorch

Median latency in µs, measured from Python. The custom op uses the `float4` path.

| Shape | Eager | `torch.compile` | Custom | vs. eager | vs. compile |
|---|---:|---:|---:|---:|---:|
| 1×64×8×8 | 36.99 | 80.86 | 20.10 | 1.84x | 4.02x |
| 1×64×14×14 | 69.66 | 214.98 | 32.51 | 2.14x | 6.61x |
| 1×64×28×28 | 69.73 | 211.10 | 32.45 | 2.15x | 6.51x |
| 1×64×56×56 | 55.68 | 138.88 | 30.11 | 1.85x | 4.61x |
| 1×64×112×112 | 65.22 | 122.69 | 39.97 | 1.63x | 3.07x |
| 1×64×224×224 | 225.38 | 169.92 | 109.09 | 2.07x | 1.56x |
| 1×64×448×448 | 862.18 | 413.95 | 436.22 | 1.98x | 0.95x |
| 4×64×448×448 | 3479.01 | 2060.58 | 1738.75 | 2.00x | 1.19x |

Small-tensor timings are dominated by Python-side overhead and vary a lot between runs, so treat those ratios as rough. The cause of the `torch.compile` gap there has not been profiled.

## Implementation

- `grid.y` and `grid.z` together index the `N * C` planes, so there is no per-element division and no 65,535-plane limit.
- A `float4` path is used when input and output are 16-byte aligned and `H * W` is divisible by 4. Otherwise a scalar kernel runs.
- NaN propagates as it does in `torch.relu`.
- The extension checks for launch errors, follows the input's device and rejects inputs that need gradients.

## Limitations

- No backward pass. Inputs must be 4D float32. Non-contiguous inputs are copied first.
- Results come from a single T4.

## Files

| File | Purpose |
|---|---|
| `kernels.cuh` | Scalar and `float4` kernels, dispatcher |
| `baselines.cuh` | Unfused, 1D fused, copy and empty kernels |
| `fused_ext.cu` | PyTorch C++ extension |
| `test_ext.py` | Extension tests against eager PyTorch |
| `test_vs_pytorch.py`, `fused.cu` | Baseline kernel tests |
| `bench.cu`, `plot_sweep.py` | C++ microbenchmark and plot |
| `bench_pytorch.py` | PyTorch benchmarks |
| `profile_vec4.cu` | Nsight Compute harness |
| `results/` | Profiler logs, CSVs, plots |

## Running it

Requires an NVIDIA GPU, the CUDA toolkit and PyTorch.

```bash
pip install ninja pandas matplotlib
make test      # correctness
make sweep     # C++ benchmark
make pytorch   # PyTorch benchmarks
make profile   # Nsight Compute metrics
```
