import os
import math
import time
import torch
import deep_gemm

M = N = K = 4096
K_PACKED = K // 2
NUM_SCALES = K // 32
WARMUP = 20
TARGET_MS = 8000.0

def main():
    print("========================================")
    print("Case                : MXFP4")
    print("Device              :", torch.cuda.get_device_name(0))
    print("Capability          :", torch.cuda.get_device_capability(0))
    print(f"Shape               : M=N=K={M}")
    print(f"Packed K            : {K_PACKED}")
    print(f"Scales/row          : {NUM_SCALES}")
    print("========================================")

    A = torch.full((M, K_PACKED), 0x22, dtype=torch.uint8, device="cuda")
    B = torch.full((N, K_PACKED), 0x22, dtype=torch.uint8, device="cuda")
    A_scale = torch.full((M, NUM_SCALES), 0x7f, dtype=torch.uint8, device="cuda")
    B_scale = torch.full((N, NUM_SCALES), 0x7f, dtype=torch.uint8, device="cuda")
    C = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")

    def gemm():
        deep_gemm.gemm_fp4_fp4_bf16_nt(
            (A, A_scale),
            (B, B_scale),
            None,
            C,
        )

    acu_mode = int(os.getenv("ACU_MODE", "0")) != 0
    if acu_mode:
        gemm()
        torch.cuda.synchronize()
        print("[ACU_MODE] exactly 1 GEMM launch completed.")
        return

    for _ in range(WARMUP):
        gemm()
    torch.cuda.synchronize()

    # Calibration.
    calib = 20
    st = torch.cuda.Event(enable_timing=True)
    ed = torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(calib):
        gemm()
    ed.record()
    torch.cuda.synchronize()
    calib_ms = st.elapsed_time(ed)
    one_ms = max(0.001, calib_ms / calib)

    repeat = max(200, min(1_000_000, math.ceil(TARGET_MS / one_ms)))

    st = torch.cuda.Event(enable_timing=True)
    ed = torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(repeat):
        gemm()
    ed.record()
    torch.cuda.synchronize()

    total_ms = st.elapsed_time(ed)
    avg_ms = total_ms / repeat
    ops = 2.0 * M * N * K
    tops = ops / (avg_ms * 1e-3) / 1e12

    print(f"Calibration         : {one_ms:.6f} ms/launch")
    print(f"Repeat              : {repeat}")
    print(f"Total time          : {total_ms:.3f} ms")
    print(f"Average time        : {avg_ms:.6f} ms")
    print(f"MXFP4 throughput    : {tops:.3f} TOPS")

    # One correctness check, outside timed region.
    expected = float(K)
    sample = C[:4, :4].float()
    max_error = (sample - expected).abs().max().item()
    print("C[0:4,0:4]          :")
    print(sample)
    print(f"Expected            : {expected}")
    print(f"Sample max error    : {max_error}")
    print("[PASS]" if max_error < 1e-3 else "[WARN] sample mismatch")

if __name__ == "__main__":
    main()
