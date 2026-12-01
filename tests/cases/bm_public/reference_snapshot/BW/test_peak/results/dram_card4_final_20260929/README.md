# DRAM 峰值带宽测试结论（4 号卡）

## 结果

- 设备：ZW-M890P，物理卡 4，PCI `00000000:83:00.0`
- 工作集：16 GiB；模式：read；正式迭代：20
- 优化后的默认启动：`156 blocks (auto) x 512 threads`
- 计时前预热：100 次（不进入 ACU profile range）
- 未插桩实测：`2117.334 GB/s`（162.278 ms）
- 服务器正式程序再次验证：`2121.834 GB/s`（161.934 ms）
- ACU DRAM 读速率：`2118.189 GB/s`
- 原始 ACU 正式 kernel：`1865.142 GB/s`
- ACU 对比提升：`13.57%`
- 相对 2.77 TB/s 目标：达到 `76.47%`，尚差 `23.53%`

## 判断

1. **不是 LLC 命中造成的。** 新报告 L2 hit rate 为 `0.000025%`，LLC hit rate 为 `0.090628%`，几乎所有读请求都落到了 DRAM。`llc__throughput` 高代表 LLC/DRAM 通路繁忙，不等于数据被 LLC 命中。
2. **原代码的预热和启动参数是主要可修正问题。** 原来只预热 1 次，进程刚启动时 CU 仍可能处于低频；固定 `1024 x 256` 在本卡上产生 3.28 waves/CU。现在按 occupancy 自动计算为 39 CU x 4 blocks/CU = 156 blocks，保持 100% occupancy，但只运行一个完整 wave。
3. **剩余差距表现为内存依赖/发射效率，而不是硬件节流。** 新报告中 issue active 为 `24.70%`，eligible warps 为 `0.288 warp/cycle`，memory-dependency stall 为 `28.68`，memory-throttle stall 为 `0`。因此 kernel 仍未产生足够高的并行 DRAM 请求率。
4. **目前没有硬件故障证据。** 4 号卡可以稳定到约 2.12 TB/s，HBM 时钟为 1600 MHz，报告没有显示 memory throttle。若要最终排除单卡/固件差异，应使用厂商基准或在其他空闲卡上运行同一二进制做 A/B 对照。

## 推荐命令

```bash
cd /bmcp_lvm_fs/xxy/BM/BW/test_peak
nvcc -O3 -arch=sm_89 dram_bw.cu -o dram_bw

# 不传 blocks/threads，让程序根据设备 occupancy 自动选择
CUDA_VISIBLE_DEVICES=4 ./dram_bw 16 20 read
```

完整 ACU 报告建议只采正式 kernel：

```bash
CUDA_VISIBLE_DEVICES=4 acu \
  --profile-from-start off \
  --set=full \
  --target-processes all \
  --kernel-name-base function \
  --kernel-name read_kernel_u4 \
  --launch-count 1 \
  --kill no \
  -o dram_read_card4_full \
  -f \
  ./dram_bw 16 20 read
```

注意：ACU full 会 replay kernel，多 pass 下程序打印的 event 计时会被放大；带宽判断应使用 `dram__bytes_read.sum.per_second` 或未插桩运行结果。

## 文件说明

- `dram_bw.cu`：最终源码
- `dram_read_card4_full.acurep`：完整 ACU 报告
- `dram_read_card4_full_raw.csv`：完整报告 raw CSV
- `dram_read_card4_metrics.acurep`：关键指标报告
- `dram_read_card4_metrics_raw.csv`：关键指标 raw CSV
- `run_unprofiled.log`：未插桩运行输出
- `ppu_before.csv` / `ppu_after.csv`：卡 4 状态
- `sha256.txt`：测试时源码和二进制哈希
