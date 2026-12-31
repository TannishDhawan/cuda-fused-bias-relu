#pragma once
// 1D baseline and control kernels used by bench.cu and fused.cu.
#include <cuda_runtime.h>

__global__ void add_bias(const float* x, const float* b, float* out, int n, int hw, int c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + b[(i / hw) % c];
}
__global__ void relu(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = x[i]; out[i] = v < 0.0f ? 0.0f : v; }  // keeps NaN
}
__global__ void bias_relu(const float* x, const float* b, float* out, int n, int hw, int c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = x[i] + b[(i / hw) % c]; out[i] = v < 0.0f ? 0.0f : v; }
}
__global__ void copy_k(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i];
}
__global__ void empty_k() {}
