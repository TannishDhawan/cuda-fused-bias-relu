import subprocess, tempfile, os
import numpy as np
import torch

BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fused")

def check_case(name, x_np, b_np, block=256):
    N, C, H, W = x_np.shape
    x_np = np.ascontiguousarray(x_np, dtype=np.float32)
    b_np = np.ascontiguousarray(b_np, dtype=np.float32)

    with tempfile.TemporaryDirectory() as d:
        px = os.path.join(d, "x.bin")
        pb = os.path.join(d, "b.bin")
        po_base = os.path.join(d, "base.bin")
        po_fused = os.path.join(d, "fused.bin")
        x_np.tofile(px)
        b_np.tofile(pb)

        subprocess.run(
            [BIN, "--verify", str(N), str(C), str(H), str(W),
             px, pb, po_base, po_fused, str(block)],
            check=True,
        )

        out_base = torch.from_numpy(np.fromfile(po_base, dtype=np.float32).reshape(N, C, H, W))
        out_fused = torch.from_numpy(np.fromfile(po_fused, dtype=np.float32).reshape(N, C, H, W))

    ref = torch.relu(torch.from_numpy(x_np) + torch.from_numpy(b_np).view(1, -1, 1, 1))
    assert torch.equal(out_base, ref), f"{name}: baseline != PyTorch"
    assert torch.equal(out_fused, ref), f"{name}: fused != PyTorch"
    print(f"PASS  {name}  shape={(N, C, H, W)} block={block}")

rng = np.random.default_rng(0)

# 1. Single element
check_case("single_elem_pos", np.array([[[[1.5]]]], np.float32), np.array([0.5], np.float32))
check_case("single_elem_neg", np.array([[[[-2.0]]]], np.float32), np.array([0.5], np.float32))
# 2. Non-multiple of block size (tail threads!)
check_case("non_multiple", rng.standard_normal((2, 3, 7, 7)).astype(np.float32),
           rng.standard_normal(3).astype(np.float32), block=256)
# 3. All negative
check_case("all_negative", -np.abs(rng.standard_normal((1, 16, 13, 11))).astype(np.float32) - 1.0,
           np.full(16, -0.5, np.float32))
# 4. All zeros
check_case("all_zeros", np.zeros((1, 8, 5, 5), np.float32), np.zeros(8, np.float32))
# 5. Same shape we profiled in Phase 1
check_case("phase1_shape", rng.standard_normal((1, 64, 56, 56)).astype(np.float32),
           rng.standard_normal(64).astype(np.float32))
# 6. Larger batch + odd block size
check_case("batch_odd_block", rng.standard_normal((4, 32, 31, 29)).astype(np.float32),
           rng.standard_normal(32).astype(np.float32), block=128)

print("\nAll PyTorch equality tests passed.")
