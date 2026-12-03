"""Build a local report from completed receipts; no historical timing substitution."""
from pathlib import Path
import html
import json

BASE=Path(__file__).resolve().parent
OUT=BASE/'results'
rows=json.loads((OUT/'summary.json').read_text())
groups=['bf16_gemm','mha_fwd_bhsd','mha_fwd_bshd']
shapes={groups[0]:'M=1, N=49152, K=7168; BF16 → FP32 累加 → BF16',
        groups[1]:'B=1, H=32, Sq=Skv=256, D=64; FP16，非因果',
        groups[2]:'B=1, S=256, H=32, D=128; FP16，非因果'}
selected=[]
plots=[]
lines=['# PPU 1.5 首轮 tile 调度寻优（2026-12-03）','',
       '固定硬件参数，只修改 DSL 的分块、双缓冲或 CTA 顺序。以下为模型预测；没有声称实卡加速，也没有替换原有硬件对照结果。','',
       '## 版本与运行边界','',
       '- Skill 与运行引擎：`17801155970/GTSim@e6a53c68e4355699142ff54a9f8f242a942fef71`。',
       '- 当前主线起点：`09f8d37`；主线缺少 tile 入口，故使用 `upstream/` 隔离快照，没有修改主线硬件配置或引擎。',
       '- 配置：快照中的 `configs/ppu15/device.cfg`，basic 模型；每次从冷缓存开始，完整 grid，包含最终回写，不包含实机 kernel launch 开销。',
       '- 原始回执、DSL、输入/配置哈希、墙钟耗时及 CTA 0 服务区间均保存在 `results/<candidate>/`。配置展开见 `results/environment.json`。',
       '- MHA 的两份 bundle 是小型覆盖用例，不能与旧页面中其他 shape 的实测时间直接比较。',
       '', '## 优胜结果','',
       '| 工作负载 | 基线 μs | 最佳 μs | 耗时减少 | 加速比 | 方案 |',
       '|---|---:|---:|---:|---:|---|']
for group in groups:
    candidates=[r for r in rows if r['group']==group]
    baseline=candidates[0]
    best=min(candidates,key=lambda r:r['microseconds'])
    checks=[r for r in rows if r['group']==group+'_recheck']
    assert len(checks)==1 and abs(checks[0]['microseconds']-best['microseconds'])<1e-9
    speed=baseline['microseconds']/best['microseconds']
    saving=(1-best['microseconds']/baseline['microseconds'])*100
    selected.append(dict(group=group,shape=shapes[group],baseline=baseline['name'],winner=best['name'],
                         baseline_us=baseline['microseconds'],winner_us=best['microseconds'],
                         saving_percent=saving,speedup=speed,recheck_equal=True))
    lines.append(f"| {group} | {baseline['microseconds']:.3f} | {best['microseconds']:.3f} | {saving:.2f}% | {speed:.3f}× | `{best['name']}` |")
    pair=[]
    for r in (baseline,best):
        trace=json.loads((OUT/r['name']/'trace-cta0.json').read_text())
        lanes={}
        for key,segments in trace['lanes'].items():
            lanes.setdefault(key.split(':')[-1],[]).extend([[a/1300,b/1300] for a,b in segments])
        pair.append(dict(name=r['name'],us=r['microseconds'],lanes=lanes))
    plots.append(dict(group=group,shape=shapes[group],pair=pair))
lines+=['','## 所有候选（包括变慢方案）','','| 候选 | CTA 数 | 预测 μs | 仿真墙钟秒 | 每 CU 驻留上限 | HBM 读 MB |','|---|---:|---:|---:|---:|---:|']
for r in rows:
    report=json.loads((OUT/r['name']/'report.json').read_text())
    lines.append(f"| `{r['name']}` | {r['ctas']} | {r['microseconds']:.3f} | {r['wall_seconds']:.2f} | {report['accounting']['resident_ctas_per_cu']} | {report['memory_stats'].get('bytes:HBM:read',0)/1e6:.3f} |")
lines+=['','## 本轮解释','',
        '- GEMM：BN=128/BK=128 单缓冲 → BN=256/BK=128 单缓冲 → 同分块双缓冲，是可分离的两步实验。前一步减少 A 的跨 CTA 重复读及相应 TSM 服务量；后一步的运算工作量、逻辑字节均保持不变，收益来自加载与计算重叠。双缓冲 TSM 从 69632 B/CTA 增到 139264 B/CTA，容量导致的驻留变化仍计入模型。',
        '- BN=64/BK=1024 和 BN=128/BK=512 均比起点慢，不能把更大 K 分块或更少请求数量当作必然优化；这两组 TSM 容量均将驻留压到每 CU 1 个 CTA。',
        '- MHA 只扫描 panel=0/4/16/32。BHSD 的结果并列，保留 panel=0；BSHD 的差异很小，不能推广为其他 shape 或真实芯片上的显著收益。',
        '- 范围是首轮 3 个工作负载、13 个候选，不是完整 DeepSeek 网络的全局最优搜索。',
        '', '## 审计范围与结论的边界','',
        '- MHA：使用官方编译器 `cd65f13` 对应源码和双层 IR。实际 grid 为 `[2,32,1]`，逐一核对 64 个 CTA 的 Q/K/V 地址与输出并集。BHSD/BSHD 的 Cube 工作量分别是 536870912 / 1073741824 FLOP；读请求分别是 5242880 / 10485760 B，写回分别是 1048576 / 2097152 B。',
        '- MHA 候选仅改变 CTA 坐标排列；所有坐标保持双射，操作、地址函数和依赖边不变。输入只读、输出唯一写者，不引入跨 CTA 通信。检查了最终输出对全体 global read 与 Cube 的可达依赖；没有声称已经独立证明前端的每一条内部依赖或数值语义。详见 `contract-audit.json`。',
        '- GEMM 是 skill 提供的 DeepGEMM-like 手写 DSL，不是从优化后 C++/PASM 自动导出的 kernel。有效 M=1，计算按 BM=16 对齐；有效 FLOP=704643072，执行 Cube FLOP=11274289152。',
        '- GEMM 检查了完整 K 覆盖、输出覆盖、各分块边界、逻辑读写量；双缓冲保留槽位复用和累加先后边，TSM 容量加倍。5 个候选各检查 8 个输出列（全 K），按实际 byte ranges 重建数值，固定 BF16 可精确表示输入，BF16 舍入后最大误差为 0。见 `gemm-numeric-audit.json`。这不是所有浮点输入的证明，也不是实卡测试。',
        '- 所有优胜方案均以相同 profile 冷启动复跑，预测值一致。原有实机时间不参与选优，候选要转成实际 kernel 并重新测量后才能谈实机收益。',
        '', '## 复现','',
        '在有 Python 3.10+、NumPy 的环境中，把 `run_round.py` 和 `upstream/` 放入新的空目录，然后执行：','',
        '```sh','python run_round.py','```','',
        '会运行 5 个 GEMM 候选、8 个 MHA 候选和 3 次优胜复跑。不要在已有结果目录中重复运行以覆盖证据。',
        '前端独立校验：','',
        '```sh','python upstream/scripts/gtsim_region.py upstream/tests/data/tile_bundles/coverage/mha_fwd_bhsd.json.gz --model basic --validate-only --emit-region frontend-check/bhsd.region.json --report frontend-check/bhsd.json',
        '# bshd 同理，需先创建 frontend-check 目录','python audit_contracts.py','python check_gemm_numeric.py','python build_report.py','```','',
        '本轮计算在 `liteserver-wch:/home/wch/work/ppu/ppu15-skill-run-20261203` 执行，使用已有 Python 环境；没有安装软件或修改全局环境。',
        '交互式服务图见 `report.html`。图中仅有物理 CTA 0 的服务区间，顶部耗时来自完整 launch，不能将 CTA 0 的末尾当作全算子耗时。']
(BASE/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
(BASE/'selected.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
table='<table><tr><th>工作负载</th><th>基线 μs</th><th>最佳 μs</th><th>耗时减少</th><th>加速比</th></tr>'+''.join(
    f"<tr><td>{html.escape(s['group'])}</td><td>{s['baseline_us']:.3f}</td><td>{s['winner_us']:.3f}</td><td>{s['saving_percent']:.2f}%</td><td>{s['speedup']:.3f}×</td></tr>" for s in selected)+'</table>'
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>PPU 1.5 调度寻优</title>
<style>body{font:16px system-ui;margin:32px;color:#172b43;background:#f6f8fc}table{border-collapse:collapse;background:white}td,th{padding:12px;border:1px solid #ccd4df}canvas{width:100%;display:block;background:white;border:1px solid #ccd4df;margin:16px 0}select{padding:8px;font:inherit}.note{color:#52647b}h2{font-size:20px}</style>
<h1>PPU 1.5 · 固定硬件参数的调度寻优</h1><p class="note">e6a53c6 · basic · 冷缓存 · 1.3 GHz。模型预测收益，未在实卡验证。</p>TABLE
<h2>控制与优胜方案：CTA 0 服务区间</h2><select id="case"></select><p id="shape"></p>
<p class="note">两图使用相同的时间轴；空白可包含依赖与到达等待。顶部时间为完整 grid 耗时，泳道只展示物理 CTA 0，不能据此比较全片活跃率。</p><div id="plots"></div>
<p><a href="REPORT.md">完整报告与复现方法</a></p><script>const data=PAYLOAD;
const select=document.getElementById('case');data.forEach((v,i)=>select.add(new Option(v.group,i)));
function draw(){const d=data[+select.value];document.getElementById('shape').textContent=d.shape;const host=document.getElementById('plots');host.innerHTML='';const max=Math.max(...d.pair.map(p=>p.us));const names=[...new Set(d.pair.flatMap(p=>Object.keys(p.lanes)))].sort();
d.pair.forEach((p,i)=>{const title=document.createElement('h2');title.textContent=(i?'优胜：':'控制：')+p.name+' · '+p.us.toFixed(3)+' μs';host.append(title);const c=document.createElement('canvas');const w=Math.max(850,host.clientWidth),h=60+names.length*30;c.width=w*2;c.height=h*2;c.style.height=h+'px';host.append(c);const x=c.getContext('2d');x.scale(2,2);const left=120,right=w-75,span=right-left;x.font='12px system-ui';x.fillStyle='#27364c';
for(let j=0;j<=5;j++){let px=left+j*span/5;x.fillText((max*j/5).toFixed(1)+' μs',px-14,20);x.strokeStyle='#e4e9f0';x.beginPath();x.moveTo(px,28);x.lineTo(px,h-10);x.stroke()}
names.forEach((n,j)=>{let y=45+j*30;x.fillStyle='#27364c';x.fillText(n,8,y+11);x.fillStyle=['#346ee5','#168f83'][i];for(const [a,b] of p.lanes[n]||[])x.fillRect(left+a/max*span,y,Math.max(.6,(b-a)/max*span),16)})})}
select.onchange=draw;window.onresize=draw;draw();</script></html>'''.replace('TABLE',table).replace('PAYLOAD',json.dumps(plots).replace('</','<\\/'))
(BASE/'report.html').write_text(page,encoding='utf-8')
print(json.dumps(selected,indent=2))
