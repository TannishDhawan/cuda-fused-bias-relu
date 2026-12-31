#pragma once
#include <cuda_runtime.h>
#include <cstdint>

// 1. Scalar 2D-grid kernel (zero per-element integer division)
__global__ void bias_relu_scalar(const float* __restrict__ x,
                                 const float* __restrict__ b,
                                 float* __restrict__ out,
                                 int hw, int c) {
    int nc = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < hw) {
        float bias = b[nc % c];
        int offset = nc * hw + idx;
        float v = x[offset] + bias;
        out[offset] = v < 0.0f ? 0.0f : v;  // preserves NaN
    }
}

// 2. Vectorized float4 2D-grid kernel (128-bit LDG.E.128 / STG.E.128 transactions)
__global__ void bias_relu_vec4(const float* __restrict__ x,
                               const float* __restrict__ b,
                               float* __restrict__ out,
                               int hw4, int c) {
    int nc = blockIdx.y;
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 < hw4) {
        float bias = b[nc % c];
        int offset4 = nc * hw4 + idx4;

        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* out4 = reinterpret_cast<float4*>(out);

        float4 v = x4[offset4];
        v.x += bias; v.x = v.x < 0.0f ? 0.0f : v.x;
        v.y += bias; v.y = v.y < 0.0f ? 0.0f : v.y;
        v.z += bias; v.z = v.z < 0.0f ? 0.0f : v.z;
        v.w += bias; v.w = v.w < 0.0f ? 0.0f : v.w;

        out4[offset4] = v;
    }
}

// Dispatcher: uses float4 when 16-byte aligned and hw % 4 == 0, else scalar fallback
inline void launch_bias_relu(const float* x, const float* b, float* out,
                             int N, int C, int H, int W, cudaStream_t stream = 0) {
    int hw = H * W;
    int nc = N * C;
    constexpr int BLOCK = 256;

    bool is_aligned = (reinterpret_cast<uintptr_t>(x) % 16 == 0) &&
                      (reinterpret_cast<uintptr_t>(out) % 16 == 0);

    if (is_aligned && (hw % 4 == 0)) {
        int hw4 = hw / 4;
        dim3 grid((hw4 + BLOCK - 1) / BLOCK, nc);
        bias_relu_vec4<<<grid, BLOCK, 0, stream>>>(x, b, out, hw4, C);
    } else {
        dim3 grid((hw + BLOCK - 1) / BLOCK, nc);
        bias_relu_scalar<<<grid, BLOCK, 0, stream>>>(x, b, out, hw, C);
    }
}
