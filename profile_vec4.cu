#include <cuda_runtime.h>
#include <cstdio>
#include "kernels.cuh"

int main() {
    int N = 1, C = 64, H = 448, W = 448;
    int hw = H * W, hw4 = hw / 4, nc = N * C;
    size_t bytes_x = (size_t)N * C * hw * sizeof(float);
    size_t bytes_b = (size_t)C * sizeof(float);

    float *x, *b, *out;
    cudaMalloc(&x, bytes_x);
    cudaMalloc(&b, bytes_b);
    cudaMalloc(&out, bytes_x);
    cudaMemset(x, 0, bytes_x);
    cudaMemset(b, 0, bytes_b);

    dim3 grid_scalar((hw + 255) / 256, nc);
    dim3 grid_vec4((hw4 + 255) / 256, nc);

    bias_relu_scalar<<<grid_scalar, 256>>>(x, b, out, hw, C);
    bias_relu_vec4<<<grid_vec4, 256>>>(x, b, out, hw4, C);
    cudaDeviceSynchronize();

    cudaFree(x); cudaFree(b); cudaFree(out);
    return 0;
}
