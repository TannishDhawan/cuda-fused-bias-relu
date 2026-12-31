#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include "kernels.cuh"

torch::Tensor bias_relu_forward(torch::Tensor x, torch::Tensor b) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(b.is_cuda(), "b must be a CUDA tensor");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(b.dtype() == torch::kFloat32, "b must be float32");
    TORCH_CHECK(x.dim() == 4, "x must be 4D (N, C, H, W)");
    TORCH_CHECK(b.dim() == 1 && b.size(0) == x.size(1), "b must be 1D of size C");

    x = x.contiguous();
    b = b.contiguous();
    auto out = torch::empty_like(x);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    launch_bias_relu(
        x.data_ptr<float>(),
        b.data_ptr<float>(),
        out.data_ptr<float>(),
        x.size(0), x.size(1), x.size(2), x.size(3), stream
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bias_relu", &bias_relu_forward, "Fused Bias + ReLU (CUDA)");
}
