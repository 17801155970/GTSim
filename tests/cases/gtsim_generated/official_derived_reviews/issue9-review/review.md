# ISSUE 9 修复复核（2026-11-30）

复核对象：`E:\ppu\GTSim-ppu` 当前未提交工作树，HEAD 为 `a6783f8`。本次未修改待审代码。

## 已完成验证

- 在本目录独立 Release 构建，完整 CTest **42/42 通过**，见 `ctest.log`；非复用上一轮报告。
- 检查了 FP16/TF32 输入、片段载荷与 MMA 注册，SFU 显式借参、cp.async/group/wait、partial barrier、atomic 读改写及 host manifest runner。
- 多 kernel 使用明确的 host 顺序，逐核冷启动相加；任一子核失败不输出总预测时间，符合当前约定。
- MoE 缺失真实路由数据、MHA inference combine 未初始化值仍被拒绝，没有填零或以部分结果冒充完整比较。
- 修复记录中完整 shape 与单 CTA 检查分开标注。mHC pre GEMM、mHC post、两种 split-K 的完整规模结果尚未全部齐备，不能将 ISSUE 9 视为全量配对验收完成。

## 确认问题：变量绑定无条件增加 VALU move（P2）

位置：`scripts/gtsim_tilelang.py` 的 `tirx.Bind` 分支，约 L1234–1245。

当绑定表达式读取内存/局部值时，代码先用 `expression_operand` 产生真正的运算/加载，再无条件调用
`compute_value(..., "move", ...)`，把绑定槽写到第二个节点。对 `let x = load(A)` 或
`let x = a+b`，Bind 本身只是命名/保存表达式结果，不能据此断言额外发生一次 VALU move。
当前普通 `store_value` 对“local 目的 + 已有 producer”恰好会复用 producer，两种等价 TIR 的计时因此不同。

独立复现 `probe_bind.py`：采用现有 `copy_fp16.json.gz`，只将原输出赋值中的读取表达式拆成
`Bind(tmp, original_load)` 后再存储 `tmp`。地址、字节数、dtype、grid 和计算内容完全相同。

| 表达 | vector_load | store | 额外 move | 总周期 | TIR 估算寄存器峰值/线程 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原直接复制 | 4 | 4 | 0 | 597 | 4 B |
| 增加 Bind 名称 | 4 | 4 | 4 | 603 | 4 B |

详见 `bind-probe.json`、`direct/bind.dag`、`direct/bind.tsv`。这是一个等价性诊断，
不是对官方实测的性能误差，也不足以解释完整 MHA 的全部偏差。

建议：保留绑定值的快照、局部槽和依赖；当已有唯一结果 producer 时将槽绑定到原 producer，
或者用不收费的别名/依赖记录表达。确有局部值复制语义时再按统一规则产生 move，不能统一删除所有 move。
增加“直接结果 vs Bind 命名结果”计时/运算计数一致性验证，避免测试只检查是否多了一个 move。

## 性能结果与边界

本轮独立的完整 MHA BHSD 重放已通过：64 CTA、536,960 个节点全部 issued/retired，31,858 cycles，
在 1.3 GHz 下为 **24.506154 µs**，相对官方 Old **10.892615 µs** 为 **+124.98%**。
报告与 block 0 流水图保存为 `mha_bhsd.json` / `.log` / `.tsv`。结果与此前附带报告一致；
MHA BSHD 附带报告为 51.980769 µs，对应实测 41.617348 µs，约 +24.90%。
BSHD 此值属于已提供的完整报告，本轮未重新计算该完整用例。

FP16/TF32/SFU 等借参、串行冷启动求和、cp.async 复用 CopyCommand 和 atomic 服务率未校准，
是已声明的当前近似。不能因这些占位参数尚未实测而否定输入支持的修复，也不能把跑通解释成性能已校准。

对未取得完整结果的 mHC/split-K，以及缺少真实 MoE 输入的情形，继续报告未完成/阻塞，不计算误差率。

