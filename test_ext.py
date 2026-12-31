"""Tests the PyTorch extension (kernels.cuh) against eager PyTorch."""
import os
import torch
from torch.utils.cpp_extension import load

D = os.path.dirname(os.path.abspath(__file__))
ext = load(name="fused_ext", sources=[f"{D}/fused_ext.cu"],
           extra_cuda_cflags=["-O3", "-arch=sm_75"])


def check(name, x, b):
    ref = torch.relu(x + b.view(1, -1, 1, 1))
    out = ext.bias_relu(x, b)
    torch.testing.assert_close(out, ref, rtol=0, atol=0, equal_nan=True)
    print(f"PASS  {name}  {tuple(x.shape)}")


def rand(*shape):
    return torch.randn(shape, device="cuda")


SHAPES = {
    "single element": (1, 1, 1, 1),
    "scalar path": (2, 3, 7, 7),
    "scalar, odd dims": (4, 32, 31, 29),
    "float4, N=1": (1, 64, 56, 56),
    "float4, N>1": (4, 32, 28, 28),
    "float4, partial block": (3, 5, 2, 6),
    "NC=65535": (1, 65535, 1, 1),
    "NC=65536": (1024, 64, 2, 2),
    "NC=70000, scalar": (7, 10000, 1, 3),
}
for name, shape in SHAPES.items():
    x = rand(*shape)
    x.view(-1)[0] = float("nan")
    x.view(-1)[-1] = float("inf") if x.numel() > 1 else float("nan")
    check(name, x, rand(shape[1]))

# Input 4 bytes off 16-byte alignment must take the scalar path
shape = (2, 8, 4, 4)
x = rand(2 * 8 * 4 * 4 + 1)[1:].view(shape)
assert x.data_ptr() % 16 != 0
check("unaligned", x, rand(8))

check("non-contiguous", rand(2, 8, 4, 6).transpose(2, 3), rand(8))
check("channels_last", rand(2, 8, 4, 4).to(memory_format=torch.channels_last), rand(8))
check("empty batch", rand(0, 8, 4, 4), rand(8))


def must_raise(name, x, b):
    try:
        ext.bias_relu(x, b)
    except RuntimeError:
        print(f"PASS  rejects {name}")
    else:
        raise AssertionError(f"expected an error for {name}")


must_raise("wrong bias size", rand(1, 4, 2, 2), rand(3))
must_raise("float64", rand(1, 4, 2, 2).double(), rand(4))
must_raise("CPU input", torch.randn(1, 4, 2, 2), rand(4))
must_raise("requires_grad", rand(1, 4, 2, 2).requires_grad_(), rand(4))
print("\nAll extension tests passed.")
