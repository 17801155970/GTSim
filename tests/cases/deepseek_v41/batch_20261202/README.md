# DeepSeek V4.1：内网 PPU 实卡测试入口

本目录单独保存 **2026-12-02 新增批次**，与上级的 13 个历史归档分开：

```text
batch_20261202/
├── tilelang/    # 49 个官方 TileLang kernel 测试点
├── pytorch/     # 36 个官方 PyTorch 操作/表达式测试点
├── source/      # 共享的固定版本官方源码
├── index.json   # 全部 85 个用例及后端分类
└── *.py         # 批量测试、GTSim 仿真与结果整理入口
```

原 `hardware/cases/<名称>/` 已迁移到对应的后端子目录，shape、dtype、源码和用例 ID 不变。


本目录提供 **85个重要算子的具体shape测试点**：49个直接编译官方TileLang kernel，36个执行官方PyTorch算子或明确划出的表达式片段。它们不是85种不同算子，也不是完整模型推理。与上级目录13个历史GTSim归档用例分开保存。

每个测试点都有 `tilelang/<名称>/` 或 `pytorch/<名称>/` 下的 `case.json`、`README.md`、`run.py`；公共源码原样保存在 `source/`，来源和SHA256见 [source/provenance.json](source/provenance.json)。测试不需要下载模型权重或联网。源码实现来自DeepSeek；PPU编译器使用机房提供的阿里SAIL环境。

**状态：运行入口和无卡校验已提供；此处没有PPU，尚未实际验证PPU编译/执行。先跑冒烟检查，不把ready状态当作实卡通过。**

## 1. 选哪些测试

| group | 测试点数 | 内容 |
|---|---:|---|
| gemm | 24 | Q两级投影、KV、分组输出投影、输出第二投影、Indexer Q、routed/shared expert gate/up/down |
| attention | 9 | prefill B=1,S=128,L=128；decode B=1或8,S=1,L=8192；每种场景r=0/1/2 |
| quant | 16 | hidden/Q latent/expert intermediate/output latent的FP8量化；KV/output的FP8 QDQ；Indexer/压缩latent的FP4 QDQ |
| mhc | 8 | 统计+GEMM、Sinkhorn、pre、post |
| norm | 8 | RMSNorm宽度5120、1280、512、128 |
| moe | 6 | Router、SwiGLU及路由权重、预计算expert输出的聚合 |
| compress | 4 | 官方Compressor，r=1/2，包含投影、必要的pooling和norm |
| index | 10 | Indexer K/weights投影、score、top-k/sort、candidate block选择 |
| **合计** | **85** | 非attention项各取T=32/256 |

固定宽度来自发布版config；T、B、S、L由本套件选择，不称为官方性能测试shape。routed expert的T表示单expert收到的token数，不代表完整MoE每个expert都收到这些token。TP=1逻辑维度，不是8卡分片结果。

未覆盖整模型、跨卡通信、完整路由分发、RoPE单独计时、Engram、LM head、视觉和DSpark。Indexer测试使用合成输入；attention索引满足窗口/因果约束，但压缩位置选择是确定性合成选择，不是运行Indexer得到的真实模型路由。不能把独立测试耗时简单相加成模型token延迟。

精确参数无需卡即可查看：

```bash
cd tests/cases/deepseek_v41/batch_20261202
python3 deepseek_v41.py plan --suite important plan.json
python3 deepseek_v41.py plan --suite important --group attention
python3 tilelang/expert_up_t256/run.py plan
```

`plan.json`含完整shapes、dtype/量化选项、模型来源和logical_shapes；[index.json](index.json)列出85个用例目录。`--suite smoke`复用原实卡套件12个小输入；`--suite model`保留原20个场景供历史对齐。`--suite all`包含三组共117点，不是仅85点。

## 2. 环境与第一次运行

遵守机房规定：只用现成 `nerdctl` 进入分配的容器，不安装Docker，不改全局环境或自动锁频。以下命令在已配置SAIL SDK的容器内执行。使用平台分配的可见卡，程序使用逻辑设备0；不要在同一卡并发跑多个benchmark。

仓库根目录更新时先确认远程指向 `wang-chonghao/GTSim`，再更新对应main。进入测试目录后：

```bash
python3 check_environment.py
python3 -m unittest discover -s . -p 'test_*.py' -v
python3 sync_cases.py --check
```

`check_environment.py`检查固定来源哈希、PPU target、Torch FP8类型、设备可见性并记录路径/capability。此前机房报告capability为(8,9)，但这个值不能单独证明装的是正确PPU后端。预检查失败应检查容器和Python，不要安装上游CUDA版TileLang替代SAIL。

先用一个已有小GEMM检查编译、正确性和计时，再跑一个模型维度用例、一个attention和一个PyTorch用例：

```bash
python3 deepseek_v41.py run /home/USER/results/dsv41-smoke-001 --suite smoke --cases gemm_fp8
python3 tilelang/expert_up_t256/run.py /home/USER/results/dsv41-expert-001
python3 tilelang/attn_decode_b1_s1_l8192_r2/run.py /home/USER/results/dsv41-attn-001
python3 pytorch/mhc_post_t32/run.py /home/USER/results/dsv41-mhc-001
```

把USER换成分配的账号，输出目录必须不存在，程序防止覆盖已有结果。默认每点超时1800秒，可加 `--timeout 3600`。没有PPU或版本不兼容会报错，不静默转成CPU计时或另一种kernel。

## 3. 批量运行与ACU

```bash
# 先只计时，拿到全部成功/失败清单
python3 deepseek_v41.py run /home/USER/results/dsv41-important-001 --suite important

# 也可按组分配到不同空闲卡，目录必须各不相同
python3 deepseek_v41.py run /home/USER/results/dsv41-gemm-001 --suite important --group gemm
python3 deepseek_v41.py run /home/USER/results/dsv41-attention-001 --suite important --group attention

# 对关键点补采ACU；不是在已有目录上追加
python3 deepseek_v41.py run /home/USER/results/dsv41-acu-001 --suite important \
  --cases expert_up_t256 mhc_post_t256 attn_decode_b8_s1_l8192_r2 --acu
```

`--acu`单独启动profile进程，保留源码/输入身份检查，调用窗口内恰好执行一次被测操作。TileLang项通常是一条kernel；PyTorch组合项可能是多个kernel，应汇总窗口内完整操作，而不是只取其中最大的一条。

不自动调整设备频率。若平台已经锁频，可加 `--clock-note site-locked-1300`；该参数仅是记录，默认 `not_verified`。同时保存平台的 `ppu-smi -q` 和频率监控日志；ACU导出应保留实际时钟、kernel duration、grid/block、寄存器/TSM、spill、各级读写字节和FU计数。缺失指标保留未知，不反推伪造。

失败不阻断其他点：每点隔离子进程，写日志及manifest；有任何失败最终返回非零。重跑失败点时使用 `--cases` 与新目录。`--cases`必须属于所选suite。

## 4. 计时与正确性口径

- 默认20次预热，graph中重复50次操作，用设备event计时，除以50，采7组。`hot_median_us`是热缓存重复执行的中位耗时。
- CPU参考、输入生成/上传、JIT、预热、graph捕获不计入耗时。PyTorch表达式保留其设备kernel及中间操作；Graph消除了逐次Python提交间隙，不等于默认Python逐调用的墙钟时间。
- 另测写256MiB清扫缓冲后的单次操作，记录 `after_scrub_median_us`。这不保证全部层级冷缓存，结果明确记录 `cold_cache_guaranteed=false`。
- 若Graph不支持，失败后可在新目录显式加 `--timing event`；此模式可能包含Python提交导致的设备空闲。不能与graph结果直接混为同一口径。
- TileLang使用独立CPU数学参考，检查量化舍入/scale、FP4打包、GEMM、含sink/mask的attention及Sinkhorn。默认3次验证并在计时后再次检查；量化要求精确一致，其他容差写入validation。
- PyTorch测试对比同一官方表达式的CPU执行，并有mHC/SwiGLU的独立公式单测。这是CPU/PPU一致性校验，不冒充另一套独立算法参考；Router/top-k整数输出严格比较。
- GEMM计时从已经量化的输入开始，不自动包含激活量化；Compressor包含其投影/pooling/norm；SwiGLU和MoE combine输入是预计算中间结果。每项边界写入 `model_operation.json`，不能将这些片段称为完整MoE。

不要为“跑通”而改tile、改dtype、换算法、放宽容差或丢弃失败点。先保留错误、具体源码/编译版本和输入，确认兼容性或数值差异来源。

## 5. 输出在哪里、之后如何与GTSim对比

批量输出结构：

```text
OUTPUT/
  plan.json                 精确shape与选项
  manifest.json             全部点的成败，运行中也会更新
  summary.csv               成败、host耗时、hot/after_scrub微秒
  NAME.log                  编译/执行日志
  NAME/
    request.json            来源、参数和本次请求
    result.json             原始样本、微秒中位数、设备信息、检查结果
    validation.json         参考方法、容差和误差
    tensors.pt              输入/权重；只留内网
    inputs.json             TileLang符号与索引，或PyTorch输入shape/hash
    environment.json        环境快照状态
    ppu-smi.log / sdk.log / tilelang-git.log
    input.json / input.tir  TileLang编译前PrimFunc
    device.json / device.tir  TileLang同次编译后的device IR
    kernel.ppu.cc           TileLang生成源代码
    binary.json / kernel.so 尝试导出同次编译binary，失败有原因
    model_operation.json    仅PyTorch项：表达式、边界、抽取方式
    outputs.pt              仅PyTorch项：实际输出，含路由等结果
  NAME-profile/             可选ACU独立运行
  NAME-acu.acurep / NAME-acu.csv / NAME-acu.status.json
```

文件按后端生成：**PyTorch项没有TileLang TIR**，不得用旧TIR假配对；它们可先作为实测基线，之后需要相同表达式的DAG/builder或对应编译产物再对照。TileLang项优先使用这里导出的 `device.json`、`inputs.json` 和源码/参数哈希接入GTSim。`input.json`保存高层PrimFunc，不能未经检查就声称已满足当前双层IR adaptor的全部bundle格式。

`summary.csv`中的 `elapsed_s` 是编译/CPU参考/执行等整个测试进程的host用时，不是算子预测时间或设备时间。真正实卡时间看微秒列。ACU结果失败会标 `timing_passed_profile_failed`，不能当完整采集成功。

所有数据可留在内网；至少保留plan、manifest、result、validation、源码/IR哈希和ACU原始文件供内网agent复查。不要只保留一个耗时数。

## 6. 用例维护

`model_cases.py`是85项具体测试的参数源；`sync_cases.py`生成逐例目录和index。修改参数后运行生成器，再用 `--check` 和单测核对。逐例runner拒绝与参数源不一致的case.json，防止说明shape和实际运行shape不同。公共source文件受SHA256检查，不自动下载或更新。

runner由PPU-benchmark原DeepSeek套件迁入并扩展，导入时文件哈希见 [runner_provenance.json](runner_provenance.json)。官方source保持原字节；PyTorch测试从固定model.py抽取定义，或明确标注原表达式片段与输入替换，不把测试包装代码冒充官方完整kernel。

## 7. 49个TileLang用例的GTSim tile仿真

`run_gtsim.py`从同一个 `important_cases()` 选择49个TileLang项：22个GEMM、16个量化/QDQ、2个Sinkhorn、9个attention。36个PyTorch项没有被替换成手写近似结果。

在支持PPU target和GTSim编译阶段导出的SAIL TileLang环境中执行；**导出和模拟不需要实卡**，但不能使用不含PPU扩展的上游TileLang包。`--gtsim-root`必须指向含 `scripts/gtsim_region.py` 和双层IR前端的GTSim版本。

```bash
cd tests/cases/deepseek_v41/batch_20261202
python3 run_gtsim.py plan
python3 run_gtsim.py run /home/USER/results/dsv41-tile-001 \
  --gtsim-root /home/USER/GTSim-ppu --workers 2 --timeout 7200

# 单项检查；使用新目录保留之前的记录
python3 run_gtsim.py run /home/USER/results/dsv41-tile-one \
  --gtsim-root /home/USER/GTSim-ppu --cases expert_up_t256

# 完成后生成两份完全离线的HTML；多个互不重复的分批目录可以一起输入
python3 build_gtsim_pages.py /home/USER/results/dsv41-tile-001 \
  --result /home/USER/GTSim-ppu/result
```

运行步骤为：官方 `kernel.py` → 固定shape的PrimFunc → 编译器携带来源信息的四阶段bundle → 双层IR tile前端 → `--model basic` 全grid仿真。attention使用与实卡runner相同的 `attention_indices()`，并非随意省掉无效索引；shape已在编译时绑定，`tile_inputs.json`仅传入整数索引数组。

每项保留 `case.json`、`bundle.json`、`tile_inputs.json`、导出/模拟命令及日志、`report.json`、`trace.jsonl`、`progress.json`、`run.json`；总目录保存源码哈希与 `summary.json`。已有同参数bundle会复用，模拟会重跑；若希望重新编译，应使用新输出目录。不要把失败后的旧report单独当成本次成功，须同时检查run状态和退出码。

页面输出为：

- `DeepSeek-V4.1-PPU15-tile-traces.html`：可切换用例、展开泳道、滚轮缩放、拖动平移。总体预测是完整grid；为控制文件体积，流水记录CTA 0在全grid竞争下的服务区间，**不是所有CTA的全卡活动图**。
- `DeepSeek-V4.1-PPU15-tile-time-comparison.html`：49项时间汇总。实卡时间留空，不将已有其他shape或实现的实测混入。
- `DeepSeek-V4.1-PPU15-tile-data/`：报告、参数、源码哈希、压缩服务流水及主机用时。主机用时仅写入数据文件，不显示为设备耗时。

两份HTML内嵌所需数据，不依赖联网或本地HTTP服务；使用支持 `DecompressionStream` 的新版Chrome/Edge。后续实卡配对仍须核对源码、shape、dtype、索引生成方法、编译版本和冷/热计时口径。官方实现来自DeepSeek，PPU编译器来自平头哥，不能将全部shape称作阿里官方benchmark提供的shape。

Attention的因果掩码/索引可能触发很多launch区域特化，串行构图会很慢。可在CPU资源允许时加 `--domain-workers 4`：`parallel_tile_family.py`使用原版 `ProgramFamily.compile_leaf` 和相同的二分规则并行准备区域，按源码、profile、输入哈希保存 `prepared-family/`，随后**仍运行一次完整grid模拟**。它没有把各CTA的独立时间相加，也不修改tile、依赖、带宽或缓存状态。总CPU进程数约为 `--workers × --domain-workers`，共享服务器应适度设置。常规小用例可保留默认入口。

本次运行使用同版本 `src/region_cache.cpp` 构建的native cache库加速主机上的LRU分析。Linux下可在GTSim仓内执行 `c++ -O3 -std=c++17 -shared -fPIC src/region_cache.cpp -o scripts/gtsim_region_cache.so`；前端会自动发现，报告记录库哈希。没有该库时使用Python cache实现；不要把其他版本的不匹配库放到scripts中。

例如仅并行准备attention：

```bash
python3 run_gtsim.py run /home/USER/results/dsv41-tile-prefill \
  --gtsim-root /home/USER/GTSim-ppu --workers 1 --domain-workers 4 \
  --timeout 7200 --cases attn_prefill_b1_s128_l128_r2
```

`report.host.prepare_seconds`记录并行构图墙钟时间，另有正常入口的加载/校验与模拟时间；不能将准备阶段漏掉后声称端到端构图更快。准备产物可通过 `parallel_tile_family.py OUTPUT/NAME --gtsim-root ... --reuse` 重放，哈希不符会拒绝复用。

### 切换硬件参数（PPU 1.7）

`run_gtsim.py`和`parallel_tile_family.py`均支持`--profile`；同一参数表传给主进程、并行构图worker和最终模拟入口。省略时保持原有PPU 1.5默认值。编译target仍为兼容的`ppu_15`，这里比较同一个kernel实现更换硬件参数后的表现，不声称已经验证1.7 SDK的重新优化。

```bash
python3 run_gtsim.py run /home/USER/results/dsv41-ppu17 \
  --gtsim-root /home/USER/GTSim-ppu \
  --profile /home/USER/GTSim-ppu/configs/ppu17/device.cfg \
  --workers 2 --timeout 10800

python3 build_gtsim_pages.py /home/USER/results/dsv41-ppu17 \
  --result /home/USER/GTSim-ppu/result --require-complete --device ppu17 \
  --profile /home/USER/GTSim-ppu/configs/ppu17/device.cfg \
  --baseline /home/USER/GTSim-ppu/result/DeepSeek-V4.1-PPU15-tile-data
```

使用独立输出目录；可以复制上一批每项的`case.json`、`bundle.json`和`tile_inputs.json`，复用相同的编译输入。不要复制旧预测时间或绕过profile哈希检查复用旧`prepared-family`。新输出文件名包含`PPU17`，不会覆盖`PPU15`页面。

页面生成器核对所有已完成报告的profile哈希；可选`--baseline`要求每项输入IR、索引和GTSim实现哈希与旧报告一致，然后显示1.5预测及预测加速比。1.5、1.7都是仿真值，实卡时间继续留空。

需要将两版结果合并到原PPU15耗时表时，在两份结果生成之后执行以下命令。它核对49项IR、索引和模型哈希，保留原预测数据，只重建汇总HTML及同名JSON；点击两列预测时间分别打开对应版本流水。

```bash
python3 build_gtsim_device_comparison.py \
  --base /home/USER/GTSim-ppu/result/DeepSeek-V4.1-PPU15-tile-data \
  --target /home/USER/GTSim-ppu/result/DeepSeek-V4.1-PPU17-tile-data \
  --output /home/USER/GTSim-ppu/result/DeepSeek-V4.1-PPU15-tile-time-comparison.html
```

加速比为`T15/T17`；耗时降低为`(1-T17/T15)*100%`。重新生成单版本页面后，应最后再运行此合并命令。

### 补入内网实测（2026-12-03）

`result/DeepSeek-V4.1-PPU15-hardware.json` 保存用户提供的 85 项实测汇总：
49 项 TileLang、36 项 PyTorch，84 项通过，`attn_prefill_b1_s128_l128_r0` 失败。
分别保存热态、冷态中位数，不将失败当成零，不交换冷态低于热态的原始结果。
来源日期是收到数据的日期；测量日期、频率、编译版本和原始计时协议未随表提供。
按此前实卡环境记录为 PPU 1.5，PPU 1.7 仍只有预测结果。

在仓库根目录执行以下命令即可从已归档数据刷新页面，无需重新仿真：

```bash
python tests/cases/deepseek_v41/batch_20261202/build_gtsim_pages.py \
  result/DeepSeek-V4.1-PPU15-tile-data --result result --require-complete \
  --hardware result/DeepSeek-V4.1-PPU15-hardware.json

python tests/cases/deepseek_v41/batch_20261202/build_gtsim_pages.py \
  result/DeepSeek-V4.1-PPU17-tile-data --result result --require-complete \
  --device ppu17 --profile result/DeepSeek-V4.1-PPU17-tile-data/device.cfg \
  --baseline result/DeepSeek-V4.1-PPU15-tile-data \
  --hardware result/DeepSeek-V4.1-PPU15-hardware.json

python tests/cases/deepseek_v41/batch_20261202/build_gtsim_device_comparison.py \
  --base result/DeepSeek-V4.1-PPU15-tile-data \
  --target result/DeepSeek-V4.1-PPU17-tile-data \
  --output result/DeepSeek-V4.1-PPU15-tile-time-comparison.html \
  --hardware result/DeepSeek-V4.1-PPU15-hardware.json
```

联合汇总展示全部 85 项，支持后端与分类筛选；PyTorch 只展示实测，不填入其他实现的预测。
两个流水浏览器仍展示原有 49 项 TileLang 流水，在图下分别显示热态、冷态实测及 PPU 1.5 误差。
误差为 `(T15 / 对应实测中位数 - 1) * 100%`，负值表示预测偏快。
实测关联以 case 名和后端为键，不代表已经比对实卡编译产物；失败项的仿真结果保留，误差留空。

联合耗时表新增“1.7 优化后”列。生成器默认读取输出目录内的 `DeepSeek-V4.1-PPU17-tile-optimization.json`，也可用 `--optimization` 指定；导入时核对 49 项用例、shape、profile 与原始 1.7 基线。单元格中的优化降幅以原始 1.7 预测为基准，原有 1.5/1.7 数值和实测保持不变。
