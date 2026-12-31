#pragma once
#include <cuda_runtime.h>
#include <cstdint>

// Fused relu(x + b[c]) on contiguous NCHW float32.
// One row of blocks per (n, c) plane. Planes are spread over grid.y and grid.z
// because a single grid dimension is capped at 65,535.

__global__ void bias_relu_scalar(const float* __restrict__ x,
                                 const float* __restrict__ b,
                                 float* __restrict__ out,
                                 int hw, int c, long long nc) {
    long long plane = (long long)blockIdx.z * gridDim.y + blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (plane < nc && idx < hw) {
        float bias = b[plane % c];
        long long offset = plane * hw + idx;
        float v = x[offset] + bias;
        out[offset] = v < 0.0f ? 0.0f : v;  // preserves NaN
    }
}

// Requires x and out to be 16-byte aligned and H*W divisible by 4.
__global__ void bias_relu_vec4(const float* __restrict__ x,
                               const float* __restrict__ b,
                               float* __restrict__ out,
                               int hw4, int c, long long nc) {
    long long plane = (long long)blockIdx.z * gridDim.y + blockIdx.y;
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (plane < nc && idx4 < hw4) {
        float bias = b[plane % c];
        long long offset4 = plane * hw4 + idx4;

        float4 v = reinterpret_cast<const float4*>(x)[offset4];
        v.x += bias; v.x = v.x < 0.0f ? 0.0f : v.x;
        v.y += bias; v.y = v.y < 0.0f ? 0.0f : v.y;
        v.z += bias; v.z = v.z < 0.0f ? 0.0f : v.z;
        v.w += bias; v.w = v.w < 0.0f ? 0.0f : v.w;
        reinterpret_cast<float4*>(out)[offset4] = v;
    }
}

constexpr int BIAS_RELU_BLOCK = 256;
constexpr long long BIAS_RELU_MAX_Y = 32768;

inline dim3 bias_relu_grid(int elems, long long nc) {
    unsigned gx = (elems + BIAS_RELU_BLOCK - 1) / BIAS_RELU_BLOCK;
    unsigned gy = static_cast<unsigned>(nc < BIAS_RELU_MAX_Y ? nc : BIAS_RELU_MAX_Y);
    unsigned gz = static_cast<unsigned>((nc + gy - 1) / gy);
    return dim3(gx, gy, gz);
}

// The caller must check for launch errors after this returns.
inline void launch_bias_relu(const float* x, const float* b, float* out,
                             int N, int C, int H, int W, cudaStream_t stream = 0) {
    int hw = H * W;
    long long nc = static_cast<long long>(N) * C;
    if (hw == 0 || nc == 0) return;  // a zero-sized grid is an invalid launch

    bool aligned = (reinterpret_cast<uintptr_t>(x) % 16 == 0) &&
                   (reinterpret_cast<uintptr_t>(out) % 16 == 0);

    if (aligned && hw % 4 == 0) {
        bias_relu_vec4<<<bias_relu_grid(hw / 4, nc), BIAS_RELU_BLOCK, 0, stream>>>(
            x, b, out, hw / 4, C, nc);
    } else {
        bias_relu_scalar<<<bias_relu_grid(hw, nc), BIAS_RELU_BLOCK, 0, stream>>>(
            x, b, out, hw, C, nc);
    }
}
