# DRAM 峰值带宽代码优化总结

## 结论

修改后的 `dram_bw.cu` 能把读带宽从冷启动约 `1.58 TB/s`、原始 ACU 正式结果约 `1.87 TB/s`，提高并稳定到约 `2.12 TB/s`。其中，已有对照实验能够直接证明的主要因素是**充分预热**；`threads/blocks` 的调整则让 grid 与卡 4 的常驻能力对齐，避免旧配置的欠载尾段。两项改动不能混成一句“occupancy 更高”：实际上新旧配置在主体阶段都可以达到 100% 理论 occupancy。

## 关键代码变化

| 项目 | 最开始的代码 | 修改后的代码 | 作用 |
| --- | --- | --- | --- |
| blocks | 固定 `1024` | 根据 kernel occupancy 自动计算 | 让全部 block 恰好一轮常驻，避免最后一批欠载 |
| threads | 默认 `256` | 默认 `512` | 每个 block 从 8 个 warp 增加为 16 个 warp，用 4 个 block/CU 填满 64 warp/CU |
| 卡 4 实际启动 | `1024 × 256` | `156 × 512` | 从约 `3.28 waves/CU` 变为一个完整常驻 wave |
| warmup | 只执行 `1` 次 | 默认执行 `100` 次 | 正式计时前稳定 CU/HBM 频率和功耗状态 |
| 参数检查 | 较少 | 检查工作集、迭代数、线程数和预热次数 | 防止无效配置影响结果 |

核心变化对应以下代码：

```cpp
int blocks = argc > 4 ? atoi(argv[4]) : 0;
int threads = argc > 5 ? atoi(argv[5]) : 512;
int warmup_iters = argc > 6 ? atoi(argv[6]) : 100;

bool auto_blocks = blocks <= 0;
if (auto_blocks) blocks = auto_blocks_for_mode(mode, threads);
```

`auto_blocks_for_mode()` 分别查询 read、write、copy kernel 的每 CU 最大常驻 block 数：

```cpp
cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &blocks_per_cu, read_kernel_u4, threads, 0);
return prop.multiProcessorCount * blocks_per_cu;
```

在卡 4 上，read kernel 使用 `512 threads/block` 时每个 CU 可常驻 4 个 block；39 个 CU 对应：

```text
39 CU × 4 blocks/CU = 156 blocks
```

这仍然提供 `4 × 512 = 2048 threads/CU`，即 100% occupancy。

## 为什么调整 threads 和 blocks 有用

### 1. 不是为了把理论 occupancy 从低变高

read kernel 寄存器占用不高。卡 4 有 39 个 CU，每个 CU 最多常驻 2048 个线程，即 64 个 warp：

| 配置 | 每个 block 的 warp | 每个 CU 可常驻 block | 每个 CU 常驻 warp | 理论 occupancy |
| --- | ---: | ---: | ---: | ---: |
| 旧：`1024 × 256` | 8 | 8 | 64 | 100% |
| 新：`156 × 512` | 16 | 4 | 64 | 100% |

因此，不能简单地说“512 threads 让 occupancy 更高”。两种配置的主体阶段都能填满 64 个 warp；`512` 的意义是用更少的 block 达到同样的满驻留，便于把整个 grid 精确设置成一轮常驻容量：

```text
旧配置一轮最多常驻：39 CU × 8 blocks/CU = 312 blocks
旧配置需要的轮数：  1024 / 312 = 3.28 轮

新配置一轮最多常驻：39 CU × 4 blocks/CU = 156 blocks
新配置总 block 数：  156，正好一轮
```

### 2. 旧配置的最后一批 block 并不能填满整张卡

旧配置的 1024 个 block 不能同时运行，超过 312 个的部分只能排队。执行到最后只剩：

```text
1024 - 3 × 312 = 88 blocks
```

88 个 block 只相当于一轮容量的 `88 / 312 = 28.2%`。由于每个 block 内仍有很长的 grid-stride 循环，这不是一个只有几条指令的瞬时收尾；尾段可用于隐藏 DRAM 延迟的 warp 数明显减少，部分 CU 也会提前空闲。新配置的 156 个 block 全部同时常驻，没有额外的欠载 block wave。

### 3. grid-stride 的访问组织也随启动配置改变

kernel 的步长不是常数，而是：

```cpp
size_t stride = gridDim.x * blockDim.x;
for (size_t i = tid; i < n; i += stride) {
  uint4 v = a[i];
  // ...
}
```

对 16 GiB 工作集，元素类型是 16 字节的 `uint4`：

| 配置 | stride | 每线程每次完整扫描约读取 |
| --- | ---: | ---: |
| `1024 × 256` | 262,144 个 `uint4` = 4 MiB | 4,096 次 |
| `156 × 512` | 79,872 个 `uint4` ≈ 1.219 MiB | 13,443 次 |

两种配置中，同一个 warp 的 32 个线程始终读取连续的 `32 × 16 = 512 B`，所以合并访存方式没有变。区别在于旧 grid 有大量尚未常驻的 block：当前常驻 block 处理完一段后，会跨过由排队 block 对应的地址区域再继续；新 grid 的全部 block 都已常驻，每轮循环由整张卡共同覆盖一个连续的 stride 区间。后者减少 block 批次切换和欠载尾段，并让每个线程承担更多循环工作，从而摊薄一次性的线程初始化与最终 `sink` 写回开销。

### 4. 但不能把全部提升都归因于 threads/blocks

现有最干净的单变量对照是同一套 `156 × 512` 配置只改变预热次数：

| 配置 | 预热 | 读带宽 |
| --- | ---: | ---: |
| `156 × 512` | 1 次 | 约 `1.581 TB/s` |
| `156 × 512` | 100 次 | 约 `2.124 TB/s` |

这说明目前观察到的最大提升主要来自频率/功耗状态稳定。原始 ACU 的 `1.865 TB/s` 与优化后 `2.118 TB/s` 还同时改变了启动配置和预热条件，因此不能把这 `13.57%` 全算到 threads/blocks 上。

要单独量化启动配置的贡献，应在相同预热条件下运行：

```bash
# 旧配置
CUDA_VISIBLE_DEVICES=4 ./dram_bw 16 20 read 1024 256 100

# 只消除多余 wave，仍使用 256 threads
CUDA_VISIBLE_DEVICES=4 ./dram_bw 16 20 read 312 256 100

# 当前自动配置
CUDA_VISIBLE_DEVICES=4 ./dram_bw 16 20 read 156 512 100
```

其中 `1024×256 → 312×256` 隔离 block 排队和尾波的影响，`312×256 → 156×512` 才隔离 block 大小的影响。

## 预热为什么重要

最开始只预热 1 次：

```cpp
read_kernel_u4<<<blocks, threads>>>(d_a, d_sink, nvec, 1);
```

修改后在 profiler range 和正式计时之前预热 100 次：

```cpp
read_kernel_u4<<<blocks, threads>>>(
    d_a, d_sink, nvec, warmup_iters);
cudaDeviceSynchronize();
cudaProfilerStart();
```

实测冷启动时 CU 可能仍处于约 200 MHz，带宽约 `1.58 TB/s`；充分预热后 CU 可稳定到 1300 MHz，带宽约 `2.12 TB/s`。锁频测试也证明：当已经预热 100 次时，继续锁频不会再提高峰值，因此关键是消除冷启动，而不是必须长期锁频。

## 为什么不是缓存或计算口径造成的提升

- 前后版本都使用 `uint4`，每条线程按 16 字节向量读取，访存合并方式没有改变。
- 前后版本的 read kernel 都用 XOR 消费数据并写入 `sink`，读取不会被编译器删除。
- 工作集仍为 16 GiB，远大于 LLC。
- 优化后 ACU 显示 L2 hit 约 `0.000025%`、LLC hit 约 `0.0906%`，几乎全部流量来自 DRAM。
- 程序计算出的约 `2.12 TB/s` 与 ACU 的 `dram__bytes_read.sum.per_second ≈ 2.118 TB/s` 一致，没有虚算字节数。

## 最终效果

| 场景 | 读带宽 |
| --- | ---: |
| 原代码，1 次预热、冷启动 | 约 `1.581 TB/s` |
| 原始 ACU 正式 kernel | 约 `1.865 TB/s` |
| 修改后未插桩运行 | `2.117–2.122 TB/s` |
| 修改后 ACU DRAM read | `2.118 TB/s` |

因此，更准确的结论是：**充分预热解决了已经实测确认的冷启动/频率问题；`threads=512` 与 `blocks=156` 配套使用，在保持 100% occupancy 的同时，让整个 grid 恰好一轮常驻，消除旧 `1024×256` 配置的排队 block 和欠载尾段。`512 threads` 本身不是带宽提高的直接原因。**

推荐运行方式：

```bash
CUDA_VISIBLE_DEVICES=4 ./dram_bw 16 20 read
```
