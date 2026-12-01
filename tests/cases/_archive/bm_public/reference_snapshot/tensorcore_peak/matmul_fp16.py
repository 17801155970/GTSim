import torch

DEVICE = 0  # 进程内的逻辑设备编号
N = 4096

torch.cuda.set_device(DEVICE)
device = torch.device(f"cuda:{DEVICE}")

with torch.inference_mode():
    a = torch.randn((N, N), device=device, dtype=torch.float16)
    b = torch.randn((N, N), device=device, dtype=torch.float16)

    c = torch.matmul(a, b)
    torch.cuda.synchronize()

print(f"设备：{torch.cuda.get_device_name(DEVICE)}")
print(f"输出：shape={tuple(c.shape)}, dtype={c.dtype}")


# acu \
#   --profile-from-start on \
#   --set=full \
#   --target-processes all \
#   -o "matmul_fp16_$(date +%Y%m%d_%H%M%S)" \
#   -f \
#   python3 matmul_fp16.py