# TileLang 多 kernel 回放与新增建模假设

设备模块里的 PrimFunc 列表不是 host 调用顺序。单核入口可通过
`--kernel <PrimFunc 名称>` 选择函数；`scripts/gtsim_launches.py` 使用明确的
host launch manifest，顺序执行每个 kernel，并且每个 kernel 都从冷缓存开始。

例如 mHC pre 的两个 Python 调用应写为：

```json
{
  "version": 1,
  "order_source": "regression_example_mhc.py: GEMM/sqrsum call followed by big-fuse call",
  "launches": [
    {"device_json": "tir/mhc_pre_gemm.json.gz", "inputs": "tir/mhc_pre_gemm.inputs.json"},
    {"device_json": "tir/mhc_pre_fuse.json.gz", "inputs": "tir/mhc_pre_fuse.inputs.json"}
  ]
}
```

路径相对 manifest 所在目录。一个模块中的多个函数则给每条记录增加 `kernel`。
同一个函数也可以重复列出；不能通过遍历模块函数名代替 host 调用序列。

```sh
python3 scripts/gtsim_launches.py launches.json --sim /absolute/path/gtsim_ir \
  --jobs 8 --output-dir /absolute/path/new-results
```

输出目录必须是新目录。每个调用有独立 JSON/log，总报告为 `report.json`。
仅当全部调用完成时，才写出 `predicted_us`，其值为各核 cycles / MHz 之和；
`policy=serial_sum_cold_kernels`。任一核失败时保留诊断和已运行核的报告，但没有总预测时间。
该策略不加入未建模的 host launch overhead，也不保留跨 kernel 热缓存。
它不是数值执行器：若后核控制流需要前核生成的整数数组，仍须提供实际数组。

## 类型和计算

- FP16/BF16 都使用真实 16-bit 存储，分别选择对应的 Cube 配置。
- `custom[tfloat32]` 是独立的 32-bit 存储类型；TF32 `m16n16k8` 选择显式
  `cube.custom[tfloat32].float32`。当前数值借用 FP32 Cube 表，来源标为
  `tf32_borrow_fp32_cube_assumption`，并非已测 TF32 延迟。
  IR 中的 TF32 标量加减乘和转换也有独立、注明借用 FP32 的 `cost.*` 项。
- x4 ldmatrix 的输出固定为每 lane 四个 32-bit 寄存器，即 16B。TF32 指针 extent
  可能大于实际访问宽度，不能用 extent 扩大访问或寄存器写入范围。
- `rsqrt`、`log2` 单独注册到 SFU；`cost.*` 显式借用 exp 的速率、粒度、tail。
  未列出的特殊函数继续报错，不会自动变成 exp。

## 值绑定与寄存器生命周期

`tirx.Bind` 为表达式结果命名，本身不按一次 VALU 操作计费。加载或计算已经产生结果时，
绑定直接关联该 producer；对已有不可变绑定再次命名时，多个名称共享同一个值的存储和依赖。
广播或位重解释不会仅因名称的逻辑向量宽度而扩大原结果的寄存器占用。

从可变 local buffer 捕获值时仍生成快照 `move`，保留读后写依赖，避免后续覆盖改变旧值。
每次动态绑定有独立的值版本，重绑定和内层作用域不会覆盖旧别名。运行时整数值逐线程、
逐向量分量保存，后续地址计算使用该快照，并依赖真正产生该值的节点。
寄存器存活期按共享值的实际使用追踪，不按别名数量重复计数。

## 异步复制和同步

`tl.ptx_cp_async` 的第三参数是元素数，`tirx.ptx_cp_async` 的第三参数是字节数。
这与配对版本的 PPU codegen 和 `src/tl_templates/ppu/copy.h` 一致。
支持每 lane 4/8/16B、散布的源/目的地址及谓词。谓词为假时不产生 global 读流量，
但产生 shared 零填充和写依赖。commit 仅等待命令接收；wait 按保留组数等待数据完成。
shared 消费者和 buffer 复用继续通过真实字节范围维护依赖。

复制复用既有异步 copy command/TSM 完成机制；`.ca` 保留 KVD，16B 的 `.cg`
绕过 KVD，均经过 CE L2/LLC/HBM 层级。**复用 CopyCommand 资源及其时序是一项
未校准的建模假设，不表示 cp.async 与 AIU 是同一硬件单元**。源码标记为
`cp_async_copy_command_resource_assumption`。零填充暂用普通 shared 写端口计费。

`storage_sync("shared")` 和 `shared.dyn` 是 CTA rendezvous，等待参与线程的普通
global/shared 访存及 RMW 完成（异步复制仍需要显式 wait）；带 barrier id 和
thread count 的形式仅同步明确参与的完整 warps，检查 id/count 一致性。
没有显式人数的 named barrier 仍拒绝。`storage_sync("warp")` 按该 PPU codegen
不生成额外 barrier，不扩大为全 CTA 同步。

## Atomic add

当前实现支持 device-scope、relaxed、FP32、不返回旧值的 `atomic_add_elem_op`。
相同地址的多个 lane 更新不会被访存合并丢掉。跨 CU 的请求在共享 LLC 仲裁，
按重叠字节范围持锁，直到 read → service → write 的写确认完成才释放。
不同地址可并行；原子操作结束事件对应完整读改写，而不是普通 store 接收。

两段访问均复用既有 LLC/NoC/HBM 队列、背压和有效字节计费。当前采用保守的
两段访存往返模型，未恢复实际原子单元所在位置、缓存一致性协议及是否省略读返回。
`atomic_elements_per_cycle=128`、`atomic_tail_cycles=4` 暂借普通 FP32 vector add
参数，作为整个模型内原子服务队列的占位值；它们**不是原子吞吐实测值**。
来源为 `llc_rmw_borrow_vector_add_unmeasured`。该模型不做数值更新，也不支持
返回旧值、acquire/release 或其他原子类型；这些形式明确报错。

## 比较口径

必须按原 `source + benchmark` 匹配 Old 计时。完整预测误差为
`(predicted_us - measured_us) / measured_us`。单 CTA 检查、synthetic MoE 分布、
多核流程的部分成功均不能填写完整基准误差。时序假设与覆盖是否跑通应分别报告。
