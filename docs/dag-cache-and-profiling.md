# DAG 复用与宿主机性能统计

这些功能减少软件构图开销，不保存硬件缓存热状态，也不改变预测的 PPU 执行模型。
默认命令仍然构建并模拟全部 CTA；`--stats` 才启用详细宿主机统计。

默认构图可使用经静态证明的 CTA 模板，`--dag-format expanded` 保留逐 CTA 参考路径。
模板不复用模拟耗时，具体格式、统计口径和限制见 [CTA 模板与静态数组共享](cta-template-performance.md)。

## 构图、保存与重放

```sh
# 构图后退出，不需要设备 SDK，也不启动 gtsim_ir。
python3 scripts/gtsim_tilelang.py device.json.gz \
  --inputs inputs.json --build-only --dag workload.dag --report build.json

# 重放保存的完整 DAG，校验其 manifest、版本、字节数和 SHA256。
python3 scripts/gtsim_replay.py workload.dag \
  --sim build/gtsim_ir --report replay.json --stats
```

没有动态整数输入时省略 `--inputs`。多 PrimFunc 模块必须选择 `--kernel`。
`--dag workload.dag` 同时生成 `workload.dag.manifest.json`，共享/搬运时需要保留二者。
独立重放接受这对完整产物；历史无 sidecar 的裸 DAG 仍可由原生 `gtsim_ir` 读取。
`--build-only` 必须指定 `--dag` 或 `--cache-dir`；成功状态是 `built`，不包含模拟周期。

```sh
# 首次构图，成功后保存缓存并模拟；以后同身份输入直接复用。
python3 scripts/gtsim_tilelang.py device.json.gz \
  --cache-dir /path/to/dag-cache --report first.json --sim build/gtsim_ir --jobs 4

# 只改变运行期硬件配置：命中同一 DAG，重新初始化并模拟。
python3 scripts/gtsim_tilelang.py device.json.gz \
  --cache-dir /path/to/dag-cache --report changed-profile.json \
  --config-dir /path/to/configs --sim build/gtsim_ir
```

配置根目录必须含 `ppu15/device.cfg`。`--config-dir` 只为子进程设置配置路径，
不修改全局环境。缓存命中状态在 `dag_cache` 中；原有 `cache` 字段仍为模拟硬件的缓存统计。
`--cache-dir` 要求 `--report`，每次构图/重放都有独立的成功或失败记录。
缓存命中仍需读取和校验 DAG，原生解析及模拟也仍执行，不是直接取以前的预测周期。

## 缓存身份与发布

身份包含未压缩 TIR 哈希、选定 kernel、实际整数输入及输入文件哈希、target、DSL 版本、
全部构图模块哈希、寄存器策略/override、backend allocation/spill 报告和可选编译来源信息。
编译产物中的 shape、dtype、tiling 和指令变化会改变 TIR 哈希。
`--compile-metadata compiler.json` 可补充编译器版本、源码和 flags，内容也参与缓存身份；
没有提供的信息保留为未知，不从 kernel 名称猜测。
manifest 另记录 grid、线程数、参数 dtype、寄存器峰值、节点计数、DAG 哈希和大小。

运行期算力、延迟、缓存参数及 CU 数不进入构图键。`--jobs`、trace 选项和 `--stats`
也不进入键。若新硬件需要重新编译、改变 tiling/指令或产生不同 spill，必须提供新产物。
直接重放会保留原图的构图来源，允许重放历史版本生成的、仍受支持的 DSL；
重新从 TIR 使用 `--cache-dir` 时，当前构图模块版本必须匹配。

缓存先写唯一临时目录，完整构图成功后原子发布整个目录。并发构建同一键时校验并采用
已发布的同内容产物，读取方不会看到正在写的条目。损坏、缺少 manifest 或格式不兼容会明确失败，
不会悄悄当成命中。缓存目录中的产物不可原位修改；`--dag` 导出到目录外。
中断的导出没有有效完整的 sidecar/DAG 对，后续哈希校验会拒绝它。

构图成功与模拟成功独立：一个有效 `built` 产物可能在某个运行期配置下模拟失败。
失败运行的报告标记 `failed`，不会产生成功预测；有效构图产物仍可用于其他配置。
缓存没有自动磁盘淘汰策略，旧身份条目的清理由使用方管理。

## 多配置与多 kernel

```sh
# 多次 --config-dir 独立模拟同一图；不把不同硬件配置的时间相加。
python3 scripts/gtsim_replay.py workload.dag --sim build/gtsim_ir \
  --config-dir /profiles/a --config-dir /profiles/b --report sweep.json --stats

# 显式 host 顺序保持不变，逐 kernel 使用独立的缓存身份和运行报告。
python3 scripts/gtsim_launches.py launches.json --sim build/gtsim_ir \
  --cache-dir /path/to/dag-cache --output-dir new-results --jobs 4 --stats
```

多配置报告为 `independent_cold_runs`，每项保留 DAG、profile 和二进制哈希、状态、wall time
及预测周期；任一项失败时停止，并保留已完成的项。需要 timeline、residency 或 fabric trace
时为每组配置单独调用重放，避免覆盖输出。
多 kernel 继续按显式 host 顺序冷启动串行求和；任一 kernel 失败时不输出整体预测。

## 统计口径

`wall_seconds` 保留 `dag_build_and_serialize` 和 `native_process`，并补充输入读取、IR 准备、
缓存校验/发布、DAG 导出及 `total_before_report_write`。总时间包括这些阶段之外的文件哈希、
临时目录清理等开销，截止报告写入前；不要用几个子字段之和代替总时间。

`--stats` 下的 `performance` 提供：

| 字段组 | 含义 |
|---|---|
| `host` | Python/平台、jobs、CPU 数、affinity、可见 cgroup CPU 配额、临时目录 |
| `adaptor.ctas` | 每个实际构建 CTA 的 wall/CPU 时间、worker PID、进程峰值 RSS |
| `adaptor.result_wait_seconds` | 父进程等待结果的时间，包含等待 worker 计算和 IPC，不是纯传输时间 |
| `adaptor.group_delivery_seconds` | CTA 结果取得、spill 插入及父进程计数的时间 |
| `adaptor.serialization_write_and_pool_close_seconds` | 构图大阶段扣除结果交付后剩余的序列化、写出、pool 关闭等时间 |
| `adaptor` 规模 | 完整工作负载的 CTA/节点/DSL 字节数，以及实际构图时统计的依赖边数 |
| `native.wall_seconds` | profile/DSL 解析、初始化、模拟循环、配置/结果控制台输出、trace 文件写出 |
| 内存 | 父进程、各 worker 和原生进程的进程级峰值 RSS |

worker CPU/wall 时间之和可以大于端到端 wall time；worker 峰值不是同时发生，不能简单相加
当作整项任务的峰值内存。`jobs=1` 时构图进程就是父进程。缓存命中没有新构建的 CTA 样本。
RSS 在 Linux/macOS 使用 `getrusage`，是进程生命周期的高水位；当前 Windows 原生环境记为
`null`，可在 WSL/Linux 获取该统计。CPU 配额字段只报告可见 cgroup 信息，不声称检测了所有宿主限制。

模拟循环计时包含既有的周期进度打印；原生阶段不包含进程退出时的析构开销，该部分仍包含在
外层 `native_process` 中。详细统计只添加宿主机计时，不参与模拟 cycle、排队或仲裁。
原生工具也可单独使用 `--perf-report native.json`。

公共服务器可通过 `--temp-dir /home/wch/work/ppu/tmp` 将 DAG 和原生统计临时文件放在授权目录。
进程池仍使用有界窗口并按 CTA 顺序输出，不会自动使用全部 CPU。

## 几何复用的边界

局部范围缓存限定在单 Block，最多 4,096 个键；片段几何 LRU 最多 512 项。
局部访问始终先检查当前 allocation 和范围，缓存键包含 dtype、地址、lane、长度和容量。
片段缓存包含完整几何与视图边界，诊断上下文不进入键，失败时添加本次调用的位置。
buffer 描述在 Block 内预解析；只有字面常量 shape/stride/offset 被保留为结果，动态部分仍按环境求值。
这要求单次 Block 构建过程中 IR 结构不变；新的 Block 会重新解析描述。
缓存不保存 writer/readers、节点 ID、依赖集合或内存整数值，Bind 快照及所有动态状态继续实时维护。
