# CTA 模板与静态数组共享

后续原生循环优化见 [完成队列与 atomic 索引](runtime-queue-performance.md)。

2026-12-01。本轮针对重复构图、展开文本和重复地址表的存储开销，
不改变节点粒度、硬件参数、计算/搬运工作量、依赖事件或资源竞争。

## 使用方式

```sh
# 默认：能证明 CTA 等价时只构建一个模板，否则使用原来的逐 CTA 构图。
python3 scripts/gtsim_tilelang.py device.json.gz --dag-format auto \
  --build-only --dag kernel.dag --report build.json --stats

# 参考路径：逐 CTA 构建与序列化，仍支持 --jobs。
python3 scripts/gtsim_tilelang.py device.json.gz --dag-format expanded \
  --build-only --dag reference.dag --report reference.json --stats --jobs 4

# 验证某份 IR 能否使用模板；不能证明时明确报错。
python3 scripts/gtsim_tilelang.py device.json.gz --dag-format template \
  --build-only --dag compact.dag --report compact.json
```

构建后的 `.dag` 和 `.dag.manifest.json` 可以由 `gtsim_replay.py` 重放。
旧 V1–V6 DAG 仍可由原生端读取；模板使用 V7/V8，分别对应 V5 的显式/未知寄存器预算
和 V6 的逻辑寄存器峰值估算。DSL 版本及模板分析模块哈希参与构图缓存身份。

`cta_template.enabled` 和 `fallback_reason` 说明选择结果。开启 `--stats` 后：

- `cta_count`、`nodes`、`edges` 是完整逻辑工作量；
- `template_nodes` 是模板实际保存的节点数；
- `ctas` 只记录实际执行过的 CTA 构建，模板模式通常只有 CTA 0；
- `dsl_bytes` 是文件大小，不能当作原生模拟器峰值内存。

## 等价条件

`scripts/gtsim_templates.py` 对整个 launch 的线程、循环和 block 范围做静态分析。
它要求所有 block 坐标的影响都能归结为每个全局 tensor 的统一字节地址平移：

```text
address(block, iteration, lane)
  = address(0, iteration, lane) + dx*block_x + dy*block_y + dz*block_z
```

同一个 tensor 的所有访问必须使用同一组系数。循环次数、分支、有效 lane、TSM 地址、
操作类型和工作量不能依赖 block 坐标。每一级整数地址运算必须能证明不会溢出；
除法/取余只有在平移与除数兼容时才允许。普通 buffer 访问校验整个 grid 的边界，
AIU 校验完整矩形范围。寄存器生命周期和 RAW/WAR/WAW 拓扑因此保持不变。

无法证明的情况自动走参考路径，例如尾块裁剪、数据相关整数索引、未覆盖表达式、
同一 tensor 的不同平移模式和 backend 的逐 CTA spill 记录。
这是充分条件分析，不按算子名识别 GEMM，也不抽查几个 CTA 后假设其余相同。

V7/V8 保存 CTA 0 的完整节点及依赖、grid/swizzle 和 tensor 平移系数。
原生端在绑定硬件模型之前复制节点实例、重定位地址和依赖 ID。
每个实例仍具有独立的执行状态；所有 CTA 都参与原来的调度、cache、HBM 和 NoC 竞争。
不缓存或回放 CTA 的模拟耗时。

## 内存与循环处理的边界

`SharedArray` 为相同 fragment 地址表、TSM 子请求字节表和 bank penalty 表共享存储。
按完整内容比较，不仅依赖哈希；修改时分离存储。池只存在于加载/绑定阶段，
节点独立持有共享数组的生命周期。硬件配置变化时重新计算子请求描述，不复用旧的时序结果。

本轮消除了不同 CTA 对相同循环体的重复解释和序列化，**没有实现结构化 K 循环或按需节点生成**。
单个 CTA 内的循环仍由现有构图器完整展开，原生端也仍持有完整 grid 的节点状态和依赖。
因此文件大小与构图时间可以大幅下降，但运行内存仍随逻辑节点数增长。
后续若实现活跃 CTA/迭代窗口，需要同时改造节点生命周期、跨窗口依赖和 trace 输出。

## 验证

`tests/cta_templates.py` 对比独立构建的每个 CTA 与平移模板的全部节点字段和寄存器峰值，
并逐字节比较完整原生统计、节点 timeline、CTA residency 与 fabric trace。
覆盖 AIU on/off、FP8/FP4 GEMM、copy/add/cast、Softmax、swizzle 和多 CTA atomic 地址冲突。
另检查边界回退、非法地址平移、模板格式、整数溢出和并行参考构图。
`tests/shared_array.cpp` 验证共享、池释放、节点副本修改与独立生命周期。

完整 50 项 CTest 通过；最后补充的 intrinsic 指针单位检查后，模板、缓存、逐元素三项受影响测试
再次通过。安装后的独立构图/重放 smoke 通过。原有 H100 reference 回归也在这 50 项检查中。

## 实测结果

材料保存于 `E:\ppu\cta-template-validation`。基线为本轮开始前的 `e2b6a3a`，
使用相同 WSL Python、GCC Release `-O3 -DNDEBUG` 和 PPU 配置，顺序运行。
下表是同一份 4096³ split-K IR 的前 64 个 CTA：原 grid 为 `32×32×4`，
选择的工作量是 `32×2×1`，共 569,344 节点。它不是完整 4096³ 仿真。

构图基准直接调用两版 adaptor 的相同构建 API，单进程、开启寄存器估算，
包含 TIR 读取、构图和序列化；原生两版都使用优化过的 grouped retry。
主性能运行不输出 trace，避免把 trace 保存成本混入内存对比。
这是一次前后顺序采样，不是多轮中位数，也不能作为所有机器的固定加速比。

| 项目 | 优化前 | 优化后 |
|---|---:|---:|
| 64 CTA 构图与序列化 | 133.907 s | 2.155 s |
| DSL 字节数 | 280,785,646 | 4,274,486 |
| 构图进程峰值 RSS | 84,312,064 B | 61,988,864 B |
| 原生 profile/DSL 加载 | 10.415 s | 1.467 s |
| 原生初始化 | 2.806 s | 3.164 s |
| 原生仿真循环 | 53.326 s | 53.154 s |
| 原生峰值 RSS | 1,195,847,680 B | 1,042,309,120 B |
| 预测周期 | 260,450 | 260,450 |

本样本构图约快 62.1 倍，文件减少 98.48%，原生峰值内存下降 12.84%。
初始化略有增加，仿真循环基本不变；本轮并未减少实际模拟的事件数量。
峰值内存下降幅度远小于文件缩小幅度，原因是原生端仍实例化全部节点的独立执行状态。
不能据此宣称数千万节点的运行内存问题已彻底解决。

64 CTA 的原生标准输出逐字节一致，包括完成周期、工作量、搬运、cache 和 fabric 统计；
retry 的 eligible/attempted/accepted/skip 计数也一致。
另对前 4 CTA（35,584 节点）启用全部 trace，优化前后标准输出、逐节点 issue/read/end、
residency 和 fabric trace 的 SHA256 全部相同。64 CTA 没有保存完整逐节点 trace，
不把它描述为 64 CTA 的逐节点比对。

完整原始 grid 的 **build-only** 也实际运行了两次：4,096 CTA、36,438,016 逻辑节点，
模板保存 8,896 个节点，文件为 4,274,491 B，两次 SHA256 相同。
CLI 报告的构图/序列化分别为 9.054 s、9.550 s，开启 `--stats`；
这组 CLI 测量与上面的 API 对比是独立运行，不混为同一次计时。
完整 grid 未进行原生仿真，没有完整 grid 的峰值运行内存或端到端耗时结果。

关键材料：`benchmark.py`、`benchmark.json`、`before64.json`、`after64.json`、
`full4096-template.json`、`full4096-repeat.json`、`ctest-final.log` 和 `final-proof-tests.log`。
