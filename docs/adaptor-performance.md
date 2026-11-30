# Adaptor 构建与原生执行性能

2026-12-01 的后续结构复用见 [CTA 模板与静态数组共享](cta-template-performance.md)。

PERF-01/02/03 的后续实现、完整 MHA 对比和缓存命中测量见
[ISSUE 10 第 7 节](issue/010-adaptor-and-simulator-performance.md#7-第一批实现与验收记录)，
命令与统计口径见 [DAG 复用与宿主机性能统计](dag-cache-and-profiling.md)。下文保留此前优化的测量记录。

2026-11-30。这轮优化针对 ISSUE 9 修复后的完整 TIR 展开成本，不调整硬件参数、
工作量、节点服务时间或访存流量。

## 实现

1. `gtsim_ranges.py` 按真实访问边界分割字节区间，维护 RAW/WAR/WAW 依赖。
   不同 dtype 的重叠视图仍按物理字节相交。相同状态的 register lanes 共享区间表；
   部分 lane 访问时分割 lane mask，保留各线程的独立状态。
2. 寄存器存活期按区间长度和 lane mask 更新，保留原来的 read-before-write 阶段。
   有界缓存只保存不可变的访问几何，不缓存节点 ID、依赖状态或运行时张量值。
3. `gtsim_scalar.py` 将受支持的整数地址表达式编译为白名单 Python AST，保留每一级
   有符号溢出、转换、短路和条件选择语义。未覆盖表达式走原解释器。
   编译计划限定在单次 block 构建期间，避免复用已修改的 IR；能证明 lane 无关的索引只求值一次。
4. 多进程构建使用有界 FIFO 窗口。主进程序列化上一 CTA 时，worker 可开始下一 CTA，
   输出仍按原 CTA 和节点 ID 排序。
5. 原生调度器仅在 CU 空闲资源、block 入驻条件或待入驻集合变化时重搜 grid。
   dispatch deadline 到期仍触发重搜，模拟 cycle、事件顺序和资源竞争保持原语义。

## 单 CTA 对比

以下是同机 WSL、同一原始 IR 的顺序构建计时，均开启寄存器存活期估算。
这是一次 wall-time 样本，受宿主机负载影响；不代表整核加速比。
基线为本轮开始时保存的 ISSUE 9 修复版本，并非尚不支持这些输入的仓库 HEAD。

| 原始完整 CTA | 节点数 | 优化前构建 | 第一轮优化后构建 | 加速 |
|---|---:|---:|---:|---:|
| mHC post | 3,547 | 2.780 s | 0.875 s | 3.18× |
| Split-K GEMM | 8,896 | 29.935 s | 2.179 s | 13.74× |
| mHC pre GEMM | 130,379 | 281.863 s | 41.022 s | 6.87× |

三者序列化 DAG 的 SHA256 逐一相同，寄存器峰值分别保持 212、640、568 B/thread。
后续 lane 无关索引优化的 mHC post CTA 0/1/4095 构建约为 0.78/0.76/0.85 s；
该补充样本与上表的测量时段不同，不用于声称额外精确加速比。

本机材料：`E:\ppu\speed-validation`，包括基线 Python 文件、比较日志、完整源文件快照和回归日志。
远程完整规模验证：`/home/wch/work/ppu/speed-validation-20261130`。
完整规模耗时以该目录的实际完成报告为准，不从上述单 CTA 时间外推填写。

## 完整 grid 实测

同一远端服务器、`--jobs 16`、原始 mHC post shape 和 tiling：

| 项目 | 结果 |
|---|---:|
| 优化前端到端 | 3,398.11 s（56.64 min） |
| 第一轮优化后端到端 | 1,098.32 s（18.31 min） |
| 实际加速 | 3.09× |
| 新版构建与序列化 | 767.77 s |
| 新版原生进程 | 329.96 s |
| CTA / 节点数 | 4,096 / 14,528,512 |
| 优化前后预测周期 | 均为 404,899 cycles |

寄存器估算仍为 212 B/thread、27,136 B/block；两份报告中除程序版本和 profile 路径外的
全部共同字段一致，包括计算成本、访存与 fabric 统计。远端使用 Release 原生构建。
这是公共服务器上的两次实际回放，后台负载并非严格受控，不能作为所有机器的固定加速比。
完整回放对应 `source.tar` 中第一轮优化快照；最终版本随后补充了 lane 无关索引求值优化、
辅助模块版本记录和测试，并通过完整回归及非零 CTA 的 DAG 差分检查。
最终源码另存为 `source-final.tar`，不覆盖用于完整回放的快照。

当前完整大 grid 仍需分钟级时间：除 Python 构建之外，数千万节点的序列化、解析和初始化
仍有明显成本。这轮没有引入 CTA 模板复用或粗化算子节点，也没有删减 grid 或外推整核时间。

另对同一份完整 mHC fuse DAG（2,048 CTA、2,584,576 节点）单独测量原生进程：
由 161.15 s 降到 117.60 s，约 1.37×。两次输出仅 `Profile:` 的绝对路径不同，
配置 SHA256 相同，其余输出逐行一致。最初的逐字节比对脚本把路径差异也计为失败，
后由 `collect_speed.py` 校验配置内容后重新比较，成功结果保存在 `results/comparison.json`。

## 正确性验证与复测

43 项 CTest 通过。新增差分测试用逐字节参考实现核对随机部分重叠、不同 allocation、
lane 分歧、读改写依赖及完整存活期变化；整数表达式对比覆盖中间溢出、转换和绑定值。
动态 block 入驻回归验证资源不变时停止重搜，并验证 deadline 到期时准时恢复入驻。
256 个负载不均衡 CTA 的原生对比中，完整输出、节点事件 timeline 与 block residency
逐字节一致。H100 的 8 个 GEMM 和 6 个 FA3 验证点也已完成。

单 CTA 构建基准工具：

```sh
python3 scripts/benchmark_adaptor.py device.json.gz \
  --inputs inputs.json --blocks 0,1 --repeats 3 --report benchmark.json
```

无动态输入时省略 `--inputs`；多 PrimFunc 模块使用 `--kernel`。
`--frontend /absolute/path/gtsim_tilelang_before.py` 可加载已保存的基线进行同输入对比。
报告包含每次构建/序列化 wall time、原始 grid、CTA ID、节点数、寄存器峰值和 DAG 哈希。

正常 CLI 的 JSON 报告新增：

- `wall_seconds.dag_build_and_serialize`：DAG 构建、多进程传输和临时流序列化。
- `wall_seconds.native_process`：原生进程启动、DAG 解析、初始化、模拟及结果输出。
- `adaptor_modules`：辅助实现文件的 SHA256，补充主 adaptor 文件的版本记录。

上述 wall time 与预测硬件执行时间 `total_cycles / core_frequency_mhz` 是不同指标。
本轮仍显式展开完整 grid 的所有节点；超大 DAG 的内存、IPC、文本解析成本仍然存在。
