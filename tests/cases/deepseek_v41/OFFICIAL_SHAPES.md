# DeepSeek V4.1 重要算子与官方 shape

本清单用于补齐 GTSim 性能用例，优先覆盖文本主干的 GEMM、attention、MoE、mHC、量化、归一化和 Engram。视觉、DSpark/MTP、采样和零散辅助操作暂不展开。

**这里的 shape 是发布版模型的逻辑维度，不是 CUDA/PPU tile 大小，不代表每行都已有可运行用例或实测结果。** 现有13个历史用例的输入、TIR和结果保持原样，覆盖关系见末尾。

## 来源与维度约定

- 模型：DeepSeek 发布的 `DeepSeek-V4.1-Flash-1017`，不是阿里发布的模型。
- 固定版本：`1bae0e1088993b9b82de08f59de5be5a34e42170`。
- [本地官方配置](gemm_fp4_expert/source/config.json)、[官方 kernel 副本](gemm_fp4_expert/source/kernel.py)、[来源及 SHA256](gemm_fp4_expert/source/provenance.json)。
- 上游：[model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/inference/model.py)、[config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/inference/config.json)。下表根据发布配置和前向代码推导，并非上游提供的独立 benchmark shape 表。
- `model.py` 的 `ModelArgs` 默认值用于小模型演示。性能用例必须读取发布版 `config.json`，不能使用这些默认值代替发布版维度。

| 符号 | 含义 |
|---|---|
| `B` | batch size，由测试场景选择 |
| `S` | 本次输入 token 数；普通 decode 为1，prefill 为本次输入长度 |
| `T=B*S` | 当前计算的 token 总数 |
| `L=start_pos+S` | 包含历史的上下文长度 |
| `T_e` | 路由到 expert e 的 token 数，由路由输入决定 |
| `r` | KV 压缩比，发布版主干为1或2；0表示无压缩分支 |
| `C=floor(L/r)` | 当前有效压缩 KV 数 |
| `U` | 本次新生成的压缩 token 数；prefill 为 `floor(S/r)`，decode 可能为0或1 |
| `(M,N,K)` | GEMM：`[M,K] @ [K,N] -> [M,N]` |

固定维度：hidden=5120、主干40层、attention heads=64、head_dim=512、RoPE维度=64、Q latent=1280、输出8组且每组rank=1024、expert中间维度=2304、mHC copies=4、Sinkhorn=20次。

以下默认未做多卡切分。官方实现的 ColumnParallelLinear 按输出维分片、RowParallelLinear 按K维分片；attention head/group、词表及 expert 所属也受 world_size 影响。单卡测试必须注明采用完整逻辑维度还是某一并行分片，不能默认给所有算子同一个除数。

## 1. GEMM 与 expert 计算（首要覆盖）

| ID | 操作 / 官方入口 | 官方 `(M,N,K)` | 说明 |
|---|---|---|---|
| q_a | Attention.wq_a | `(T,1280,5120)` | Q 第一投影 |
| q_b | Attention.wq_b | `(T,32768,1280)` | 输出reshape成 `[B,S,64,512]` |
| window_kv | Attention.wkv | `(T,512,5120)` | 共享 KV latent，并非独立的64头K/V |
| o_a | Attention.wo_a / einsum | 8组，各 `(T,1024,4096)` | 每组只投影本组的8个head，不能视为一个稠密全连接 |
| o_b | Attention.wo_b | `(T,5120,8192)` | 合并8组输出 |
| expert_gate | Expert.w1 | `(T_e,2304,5120)` | routed expert FP4权重，FP8激活 |
| expert_up | Expert.w3 | `(T_e,2304,5120)` | 与gate相同shape，但是另一组权重 |
| expert_down | Expert.w2 | `(T_e,5120,2304)` | routed expert FP4权重，FP8激活 |
| shared_gate_up | shared_experts.w1 / w3 | 各 `(T,2304,5120)` | shared expert采用默认FP8权重，不沿用routed expert的FP4配置 |
| shared_down | shared_experts.w2 | `(T,5120,2304)` | 默认FP8权重 |
| lm_head | ParallelHead | `(T_out,129280,5120)` | 普通生成只取最后位置，`T_out=B`；full_logits路径才是T |

不能把所有 GEMM 都换成 `(32,128,128)`。该shape仅验证 kernel/编译链路，不能代表模型中的投影或expert。

## 2. Attention 核心（首要覆盖）

官方入口为 `sparse_attn` / `sparse_attn_kernel`，见 [源码](sparse_window/source/kernel.py)。输入：

| 张量 | 官方逻辑 shape |
|---|---|
| Q | `[B,S,64,512]` |
| KV | `[B,L_kv,512]`，窗口与压缩KV按实际调用拼接 |
| topk_idxs | `[B,S,J]`，无效索引为-1 |
| attention sink | `[64]`，FP32 |
| 输出 | `[B,S,64,512]` |

每个query执行：索引gather `[J,512]` → QK `[64,512] @ [512,J]` → mask、在线softmax和sink → 加权KV `[64,J] @ [J,512]`。核心kernel的Q/KV接口是BF16；模型的量化/反量化数值路径不等于该接口传入打包FP4。

| 场景 | `L_kv` | 索引槽数 `J` |
|---|---|---|
| 纯窗口 prefill | `S` | `min(S,128)` |
| 纯窗口 decode | `128`，ring cache | `128` |
| 窗口+压缩 prefill | `S+C` | `min(S,128)+min(512,C)` |
| 窗口+压缩 decode | `128+C` | `128+min(512,C)` |

上述J是槽数，不是每个query的有效访问数：prefill有因果mask，短上下文decode有未填满的窗口槽。`J=640`只是在窗口和压缩候选均达到上限时成立。

官方kernel每轮处理64个KV位置、256线程、2级流水。这些是实现参数，不能与64个head或模型上下文长度混淆。历史 `sparse_compressed` 仅测此核心，不包含压缩KV生成或Indexer。

## 3. 压缩 KV 与 Indexer（重要前置算子）

| ID | 操作 | 官方 shape / 参数 |
|---|---|---|
| compress_kv | Compressor.wkv | GEMM `(T,512,5120)`；r=2时FP32，r=1时BF16 |
| compress_gate | Compressor.wgate | GEMM `(T,512,5120)`，FP32；仅r>1存在 |
| compress_pool | 分组softmax、乘法、归约 | 完整组 `[B,U,r,512] -> [B,U,512]`，沿r维归约 |
| compress_norm | RMSNorm | `[B,U,512]` |
| compress_rope_qdq | RoPE、FP4 QDQ、cache写入 | 最后64维RoPE；group16、E4M3 scale；cache有效部分 `[B,C,512]` |
| index_q | Indexer.wq_b | GEMM `(T,4096,1280)` → `[B,S,32,128]` |
| index_k | Indexer.wk | GEMM `(B*U,128,512)`，BF16；只在key所属源层执行 |
| index_norm_rope_qdq | K RMSNorm、Q/K RoPE、FP4 QDQ | K `[B,U,128]`，Q `[B,S,32,128]`；RoPE64维；group32 |
| index_weights | Indexer.weights_proj | GEMM `(T,32,5120)`，BF16 |
| index_score | einsum、ReLU、head加权求和 | `[B,S,32,128]` 与 `[B,C,128]` → `[B,S,32,C]` → `[B,S,C]` |
| candidate_select | block max、top-k、mask | 每8个位置一块，选至多2048块，再展开位置mask |
| index_topk | 因果/candidate mask、top-k、排序 | `[B,S,C] -> [B,S,min(512,C)]` |

执行位置按0起始层号：层0–1为纯窗口；层2–19为r=2；层20–39为r=1。压缩KV源层为 `[2,8,14,20]`；Indexer源层为 `[2,8,14,20,24,28,32,36]`；candidate源层为20。其他层复用对应数据，不能把所有前置计算都乘40。

## 4. MoE 路由、激活与聚合

| ID | 操作 | 官方 shape / 参数 |
|---|---|---|
| router | Router投影 | GEMM `(T,384,5120)`，FP32 |
| router_scores | sqrt(softplus)、bias、top-k | `[T,384] -> [T,6]`，384个routed expert、top-6 |
| route_weights | gather、归一化、route_scale | `[T,6]`，scale=1.5 |
| dispatch | 路由计数、token gather | `[T,5120] -> [T_e,5120]` |
| swiglu | clamp、SiLU、gate*up | 两路 `[T_e,2304] -> [T_e,2304]`；limit=10 |
| weighted_expert | 路由权重乘法 | `[T_e,2304] * [T_e,1]`，在down之前 |
| combine | expert输出scatter/累加、shared输出相加 | 各expert `[T_e,5120] -> [T,5120]` |

expert的三个GEMM见第1节。shared expert也有SwiGLU，但没有top-6路由权重。`sum(T_e)=6*T`不等于每个expert均匀；均匀分配只能作为明确标注的合成输入。比较完整MoE时，实卡与仿真必须使用同一份路由数组或等价的确定性工作量描述。

## 5. mHC、RMSNorm 与量化

| ID | 操作 | 官方 shape / 参数 |
|---|---|---|
| mhc_stats | flatten、平方均值、rsqrt | `[B,S,4,5120] -> [T,20480] -> [T,1]` |
| mhc_project | 混合系数GEMM、统计量缩放 | `(T,24,20480)`，FP32；输出 `[T,24]` |
| mhc_sinkhorn | scale/base、激活、拆分、Sinkhorn | `[T,24] -> pre[T,4], post[T,4], comb[T,4,4]`，20次迭代 |
| mhc_pre | 对4个残差分支加权求和 | `[T,4,5120]` 和 `[T,4]` → `[T,5120]` |
| mhc_post | 子层输出展开、残差混合 | 子层 `[T,5120]`、残差 `[T,4,5120]`、comb `[T,4,4]` → `[T,4,5120]` |
| rmsnorm | attention/FFN/最终norm、Q latent norm、KV norm | 分别为 `[T,5120]`、`[T,1280]`、`[T,512]`；Indexer为 `[B*U,128]` |
| window_rope | Q和窗口KV RoPE | Q `[B,S,64,512]`、KV `[B,S,512]`，各旋转最后64维；输出还有逆RoPE |
| act_fp8 | GEMM激活量化 | `[M,K]`，沿K每32元素一组；scale `[M,ceil(K/32)]` |
| kv_o_fp8_qdq | 窗口KV和attention输出QDQ | `[B,S,512]`、`[B,S,8,4096]`，group32 |
| index_fp4_qdq | Indexer Q/K QDQ | `[B,S,32,128]` / `[B,U,128]`，group32、E8M0 scale |
| latent_fp4_qdq | 压缩KV QDQ | `[B,U,512]`，group16、E4M3 scale |

主干attention和FFN周围各有mHC操作，不能用一次Sinkhorn代替完整mHC。FP8权重scale块为32×32；routed expert FP4权重沿K每32元素一个scale，逻辑 `[N,K]` 打包成 `[N,K/2]`。FP4 GEMM内部还包括解包和转换，必须保留对应工作量。

## 6. Engram（重要的非连续访存场景）

在0起始层号1、14执行。虽然只占两层，其hash gather的访问模式值得单独覆盖。

| ID | 操作 | 官方 shape |
|---|---|---|
| engram_lookup | 2/3/4-gram各8个head，hash gather及FP8反量化 | IDs `[B,S,24]` → `[B,S,24,256]` |
| engram_project | 拼接、key/value投影 | GEMM `(T,25600,6144)` |
| engram_gate | 归一化点积、signed-sqrt、sigmoid | key/残差 `[B,S,4,5120]` → gate `[B,S,4]` |
| engram_add | value门控及残差加法 | value `[B,S,5120]` → 输出 `[B,S,4,5120]` |

两张表的行数为384006168和384016682，每行256维；每次只读选中的行，不能按整表容量计算搬运量。测试需要明确hash ID分布及缓存初始状态。

## 7. 已有用例覆盖与待补项

“kernel已验证”不等于“发布版shape已经测过”，也不等于“完整模块已覆盖”。历史结果未因本清单更新而重跑。

| 已有用例 | 历史shape | 可证明的覆盖 | 重要待补项 |
|---|---|---|---|
| [gemm_fp4_expert](gemm_fp4_expert/README.md) | `(32,2304,5120)` | routed expert gate/up的一种真实N/K，T_e=32自选 | down `(T_e,5120,2304)`；多个T_e |
| [gemm_fp8](gemm_fp8/README.md)、[gemm_fp4](gemm_fp4/README.md) | `(32,128,128)` | 缩小shape的kernel功能验证 | Q/KV/输出投影、shared expert的官方维度 |
| [sparse_window](sparse_window/README.md) | Q `[1,1,64,512]`，KV `[1,1024,512]`，J=128 | 官方attention核心，head/dim匹配 | 实际ring cache shape、多batch和prefill；旧KV长度1024是合成输入 |
| [sparse_compressed](sparse_compressed/README.md) | 同上，J=640 | 同一核心，合成压缩/窗口索引 | 正确L_kv/J关系、压缩KV/Indexer及输出投影全链 |
| [sparse_dynamic](sparse_dynamic/README.md) | 同上，J=70 | 动态索引、mask和尾块 | 不是模型规定的固定top-k |
| [act_fp8_hidden](act_fp8_hidden/README.md) | `[32,5120]`，group32 | hidden维匹配，T=32自选 | 1280/2304/8192等实际调用宽度和更多T |
| [act_fp8](act_fp8/README.md)、[act_fp8_qdq](act_fp8_qdq/README.md) | `[32,128]`，group32 | FP8量化/QDQ功能 | 窗口KV512、attention输出每组4096 |
| [act_fp4_qdq](act_fp4_qdq/README.md) | `[32,128]`，group32 | Indexer单向量宽度匹配 | 按实际head/token数展开的输入 |
| [act_fp4_latent_qdq](act_fp4_latent_qdq/README.md) | `[32,128]`，group16 | 压缩KV所用量化方法 | 真实latent宽度512 |
| [mhc_sinkhorn](mhc_sinkhorn/README.md)、[mhc_dynamic](mhc_dynamic/README.md) | `[1,24]`，hc=4，20次 | Sinkhorn子核；T=1自选 | mHC统计/GEMM/pre/post与多个T |

MoE路由/聚合、完整压缩/Indexer、RMSNorm和Engram目前不在这13个独立用例中。其他来源目录中同名或相近算子不自动算作DeepSeek相同实现/shape的覆盖。

## 8. 补测选择规则

1. 第一批补齐第1节GEMM、窗口/压缩attention核心、mHC pre/post、实际宽度的量化及RMSNorm。
2. 第二批覆盖压缩/Indexer、完整MoE路由链和Engram；保留实际索引、路由输入，或明确声明使用合成分布。
3. 场景维度另行选定并记录 `B/S/L/T_e/world_size`。例如 `T_e=32/256` 或选择某个prefill长度都属于测试选择，不能标成“官方给定batch/seq”。
4. 新shape必须重新从对应官方实现编译并导出IR，再仿真/实测；不能只改旧case.json的shape而继续引用旧TIR和时间。没有编译产物的新项不得标为passed。
5. 实卡对照必须一致到实现、shape、dtype、量化分组、并行切分与输入分布。多个kernel串联的完整模块结果应与单kernel结果分别登记。

配套 [batch_20261202/README.md](batch_20261202/README.md) 已提供85个具体shape的实卡入口，含49个TileLang和36个PyTorch测试点；均等待内网PPU编译/执行验证，不生成或冒充新的实测/预测时间。它覆盖上述重要部分的多个shape，尚不包含Engram、LM head、独立RoPE、完整MoE分发及整模型。第7节仍描述原13个历史归档的覆盖，不将新增未跑的测试计入历史passed结果。
