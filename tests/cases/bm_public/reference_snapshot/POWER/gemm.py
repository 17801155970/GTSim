import time
import torch

DEVICE = "cuda:0"
DTYPE = torch.bfloat16

# 矩阵规模、测试时间（秒）
CASES = [
    (4096, 30),
    (8192, 30),
    (12288, 30),
]

torch.cuda.set_device(0)
torch.set_grad_enabled(False)

for n, duration in CASES:
    print(f"\nStarting BF16 GEMM: {n}x{n}", flush=True)

    # 预先分配矩阵，避免测试期间反复分配显存
    A = torch.randn(n, n, device=DEVICE, dtype=DTYPE)
    B = torch.randn(n, n, device=DEVICE, dtype=DTYPE)
    C = torch.empty_like(A)

    # 预热
    for _ in range(10):
        torch.mm(A, B, out=C)

    torch.cuda.synchronize()

    # 持续执行 GEMM
    start = time.monotonic()
    ops = 0

    while time.monotonic() - start < duration:
        for _ in range(16):
            torch.mm(A, B, out=C)
            ops += 1

        torch.cuda.synchronize()

    elapsed = time.monotonic() - start

    # GEMM FLOPs = 2*M*N*K
    tflops = 2 * n**3 * ops / elapsed / 1e12

    print(
        f"Shape={n}, Time={elapsed:.2f}s, "
        f"TFLOPS={tflops:.2f}",
        flush=True
    )

    del A, B, C
    torch.cuda.empty_cache()

print("\nAll tests finished.")