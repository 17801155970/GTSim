"""Build a standalone Chinese report from the supplied historical pages and this run."""
import ast
import base64
from collections import defaultdict
import gzip
import html
from html import escape as E
import json
from pathlib import Path
import re
import sys

A=Path(__file__).resolve().parent
R=A.parents[1]
out=Path(sys.argv[1])
cs=json.loads((A/"catalog.json").read_bytes())
results=json.loads(gzip.decompress((A/"evidence/results.json.gz").read_bytes()))
num=lambda x: "—" if x is None else f"{x:,.3f}"
histpage=(out.parent/'PPU15-GTSim-time-comparison.html').read_text(encoding='utf8')
hdr=re.findall(r'<th>(.*?)</th>',histpage.split('</thead>')[0]); ih=hdr.index('实机时间 (µs)'); it=hdr.index('GTSim-tile (µs)')
history={}
for tr in re.findall(r'<tr>(.*?)</tr>',histpage,re.S):
 cells=re.findall(r'<td>(.*?)</td>',tr,re.S)
 if not cells:continue
 name=html.unescape(re.search(r'<summary>(.*?)</summary>',cells[0],re.S)[1])
 def val(x):
  tx=re.sub('<[^>]+>','',x).strip().replace(',','')
  return None if tx in ('—','–','-','') else float(tx)
 history[name]=(val(cells[ih]),val(cells[it]))
assert set(history)=={c['name'] for c in cs}
hpage=(out.parent/'PPU15-GTSim-vs-Hardware.html').read_text(encoding='utf8')
raw=json.loads(gzip.decompress(base64.b64decode(re.search('data-encoding="gzip-base64">([^<]+)',hpage)[1])))
data=[]
rows=""
details=[]
for i,(c,r) in enumerate(zip(cs,results,strict=True)):
 name=c["name"]
 assert name==r["name"]
 hw,old=history[name]
 best=r["us"]
 first=next(iter(r["candidates"].values()))
 gain=None if first is None or best is None else first-best
 proxy=26<=i<=32
 mode="低精度分阶段估计" if proxy else "完整 grid 回放"
 if i in (7,22,23,24):mode+=" · 等价重建共用"
 rows+=f'<tr><td><a href="#op{i}">{E(name)}</a></td>'+''.join(f'<td>{num(v)}</td>' for v in (hw,old,best,None if old is None or best is None else old-best,gain))+f'<td>{mode}</td></tr>'
 groups=[]
 hc=next(k for k in raw['cases'] if k['name']==name)
 hist=[]
 for kernel in hc['kernels']:
  tile=kernel.get('tile',{}); t=raw['traces'].get(tile.get('trace_key'),{})
  if not t.get('rows'):continue
  lanes=defaultdict(list);ix={v:j for j,v in enumerate(t['columns'])}
  for event in t['rows']:
   a,b=event[ix['issue']],event[ix['end']]
   if a is None or b is None or b<=a:continue
   lane=str(event[ix['component']]);lanes[lane].append([float(a)/1300,float(b)/1300])
  for lane,intervals in lanes.items():
   merged=[]
   for a,b in sorted(intervals):
    if merged and a<=merged[-1][1]+1e-9:merged[-1][1]=max(merged[-1][1],b)
    else:merged.append([a,b])
   lanes[lane]=[[round(a,7),round(b,7)] for a,b in merged]
  if lanes:hist.append(dict(name='历史 · '+kernel['label'],end=tile.get('simulated_us') or max(b for arr in lanes.values() for a,b in arr),lanes=lanes))
 if hist:groups.append(dict(title="历史报告 · tile 服务区间",series=hist))
 for title,key in (("本轮起点","control"),("本轮选用","selected")):
    if r[key]:groups.append(dict(title=title+(" · 分阶段串行估计" if proxy else " · 完整 grid 内的 CTA 0"),series=r[key]))
 if r["control"] and r["selected"]:
    comparison=[]
    for label,key in (("起点","control"),("选用","selected")):
        comparison.extend(dict(chart,name=label+" · "+chart["name"]) for chart in r[key])
    groups=groups[:int(bool(hist))]+[dict(title="本轮同轴对照 · "+("串行阶段" if proxy else "完整 grid 的 CTA 0"),series=comparison)]
 data.append(dict(groups=groups))
 notes=("本轮回放超过 20 分钟，已跳过；当前没有可用的全算子候选时间。" if best is None else "")+("旧报告缺少本项流水。" if not hist else "")+(" 输入路由与硬件采样可能不同。按类别串行累加冷访问和计算服务，缺少原始低精度内核的逐元素验证。" if proxy else "")
 if i in (4,23):notes+=" 采用初始化最大值后的 combine，主核与 combine 分别冷启动后求和。"
 if i in (12,24):notes+=" 两个输入形状分别回放后求和。"
 if i in (7,22,23,24):notes+=" 共用重建模型，未逐入口证明机器码行为一致。"
 if i<=1:notes+=" 调整循环中可并行推进的迭代数。mHC pre 的 GEMM 与 fuse 分开计时。"
 if i in (2,3):notes+=" 从当前分支 semantic bundle 编译四种 CTA panel，核对 64 个 CTA 和工作量。图中的相同物理 CTA 编号可能对应不同逻辑块。"
 if i==5:notes+=" 对专家尾块按 16 行粒度裁剪填充；两个投影各自执行，并保留路由与门控。"
 if i in (6,7):notes+=" 四路 K 分片以 FP32 原子加写回，本轮比较 BK=128、256。归档版窗口实验超过 20 分钟，已跳过。"
 if i in (8,9,10,12,21,24):notes+=" 在同一组输出 tile 上枚举 panel=0、8、4；mask、KV 块集合和 softmax 次序固定。"
 if i in (11,22):notes+=" 每组有效查询头只有 4 行，候选把计算 tile 从 64 行收窄到 16 行，保留 mask 和全部 KV。"
 if 13<=i<=20:notes+=" 将独立 LSE 读取移至 QK 之前。保留 dQ 原子累加、dK/dV 写回和每个反向主核的完整网格。"
 if i==25:notes+=" 固定块掩码与各 CTA 的非零 K 块遍历顺序，比较三种 CTA panel。"
 if i==33:notes+=" 先搜索 BN/BK，再比较双槽预取与 BN=256、BK=128 单缓冲。槽位审计核对 K 次序、复用依赖和 TSM 容量。"
 def active(series):
    total=defaultdict(float)
    for chart in series:
        for lane,intervals in chart["lanes"].items():
            stop=0
            for a,b in sorted(intervals):
                total[lane]+=max(0,b-max(stop,a))
                stop=max(stop,b)
    return total
 before,after=active(r["control"]),active(r["selected"])
 lanes=sorted(before.keys()|after.keys(),key=lambda k:-max(before[k],after[k]))[:4]
 notes+=" 本轮起点与选用方案各资源的采样忙时（µs，跨子核求和）："+"，".join(f"{k} {num(before[k])} → {num(after[k])}" for k in lanes)+"。"
 details.append(f'<section class="op" hidden id="op{i}"><h2>{E(name)}</h2><p>{E(c["shape"])} · {mode}</p><p>实机 {num(hw)} µs　历史 tile {num(old)} µs　本轮选用 {num(best)} µs</p><p>选用 {E(r["best"])}，相对本轮起点减少 {num(gain)} µs。{notes}</p><p>'+ '　'.join(f'{E(k)} = {num(v)} µs' for k,v in r["candidates"].items())+'</p><div class="plots"></div></section>')
desc={
'mha_order.py':'从归档 MHA BHSD TIR 与绑定生成 region。逐个检查 64 个 CTA 的 Q/K/V/O 字节区间、输出唯一写入和坐标双射。只改变 swizzle，支持 basic 与 legacy 两套口径。',
'attention_forward.py':'按布局、头分组、序列前缀和稀疏掩码生成各 CTA 的精确访问区间。保留 QK、online softmax、FP16 概率片段和 PV；ForwardGrid 组合完整网格并检查输出字节连续覆盖。',
'backward.py':'重建八种反向主核。根据 head 分组、窗口和 dQ 物理布局生成五次 GEMM、LSE/Delta 读取与梯度写回；实验只把独立的 LSE 读取提前。检查 dQ 原子更新、dK/dV 分组写回和覆盖范围。',
'bf16.py':'重建 M=1、N=49152、K=7168 的 BF16 NT。计算 tile 补齐到 16 行，仅写回有效行；变化 BN、BK，并校验完整 B、重复读取的 A 和有效输出字节。',
'bf16_pipeline.py':'将相邻两个 K 块显式放入独立 TSM 槽，允许下一次搬运与本次 Cube 计算重叠。检查所有 K 地址区间、槽位复用、累加次序和总工作量。',
'catalog.json':'固定报告中 34 个条目的显示名称、形状、源码位置和历史硬件测量，用于逐项对齐。',
'check_backward.py':'构造全尺寸 FP16 输入，按候选 DSL 的 dQ 物理范围、分组 dK/dV 布局及原子语义写回，与独立稠密参考计算对照。覆盖八种 backward 主核。',
'check_decode.py':'固定 8192 个 KV、32 个查询头、8 个 KV 头和非平凡 mask，比较 block_H=64 与 16 的 FP16 输出，记录最大绝对差与不一致元素数。',
'check_forward.py':'按候选 DSL 实际 Q/K/V 范围取数，执行分块 softmax 和 PV，将写回范围映射到输出，再与稠密掩码参考比较；覆盖 GQA、Sink、变长和两种稀疏 shape。',
'check_moe.py':'以同一路由核对两种尾块策略与按专家分别计算的 NumPy 参考。比较上投影中间值及完整下投影输出，保留 FP16 中间舍入和 SiLU。',
'decode.py':'重建无 split 的 GQA decode。完整扫描 8192 个 KV，保留 mask、两次 GEMM 与在线归一化，仅收缩多余的查询头计算行。',
'forward-validation.json':'保存六个前向验证用例的输出元素数和最大绝对差，可追溯到 check_forward.py。',
'backward-validation.json':'按八个 backward 用例分别保存 dQ、dK、dV 的元素数和最大绝对差，可追溯到 check_backward.py。',
'moe-bindings.json':'固定每个专家的有效行数、实际偏移、补齐偏移以及 40 个 bx 的专家映射；保存的数据足以重放控制流。',
'moe.py':'按绑定分别重建路由上投影和下投影，保留 gate、up、SiLU、路由权重与有效行写回。在固定 128 行和有效行向上补齐至 16 两种策略下重放。',
'pack_reports.py':'归档完整计时回执，核对 cycles 与 1300 MHz 下 µs 的关系，对纯重排候选核对模型工作量，压缩后再读取验证。',
'quantized.py':'为三组 prefill、三组 decode 和 MXFP4 构造显式服务模型。按行数类别、up/down、gather、unpack、scale 和核心计算计时。跨阶段串行、冷流量和低精度吞吐代理是模型假设。',
'rebuild_combine.py':'校验归档内容哈希后修复四路 LSE 归约的最终写入。原 TIR 对从未初始化的目标取 max；补丁直接写入已经从负无穷初始化并归约完成的最大值。',
'receipts.json.gz':'完整计时回执集合，保存各候选可用的 cycles、µs、资源服务量、内存统计或逐阶段明细；不包含所有候选的完整逐事件 trace。',
'replay.py':'按 case.json 的真实入口、TIR、inputs 运行 basic tile 模型，禁止自动回退；对 MHA BSHD 检查 launch 坐标覆盖后枚举 panel。',
'report.py':'按原报告的顺序汇总 34 项。多子核需要全部完成才求和，对每项从已测候选选最快值，并将该轮结果追加或更新到寻优日志。',
'routing.py':'以 seed=42 为每个 token 生成互异的 top-k 专家，统计行数，按源码规则生成 group offsets、padded offsets 和整数控制张量。',
'sparse_gemm.py':'用固定的三维块掩码为每个输出 CTA 构造实际 K 块序列，保留掩码读、A/B 读、Cube、写回；数值验证直接读取 DSL 地址范围。',
'splitk.py':'重建完整 4096 CTA 和四个 K 分片。BK 变化只改变搬运分块；内部仍按 K=32 的顺序累加，输出保留 FP32 atomic_add。',
'window.py':'仅缩小已有 phase 的迭代窗口，保留原始操作和依赖边。分别生成新 region 与计时回执。',
'SKILL.md':'仓内可复用的操作说明，完整工作流及本轮例子见技能章节。'}

def section_files():
 items=[]
 for p in sorted([*A.rglob("*"),*(R/"skills").glob("*/SKILL.md")]):
    if not p.is_file() or "__pycache__" in p.parts:continue
    name=p.relative_to(R).as_posix()
    if p.suffix==".py":
        source=p.read_text(encoding="utf-8-sig")
        info=desc.get(p.name) or ast.get_docstring(ast.parse(source)) or "实验执行与计时回执生成"
        body="<pre>"+E(source)+"</pre>"
    elif p.suffix==".md":
        info="完整技能说明" if p.name=="SKILL.md" else "实验入口、回执位置与报告复现步骤"
        body="<pre>"+E(p.read_text(encoding="utf-8-sig"))+"</pre>"
    elif p.name.endswith(".gz"):
        info="冻结的 region DSL 输入，用于完整网格回放。" if p.parent.name=="inputs" else "34 项候选耗时及其控制、选用方案的流水区间。"
        body=""
    else:
        info=desc.get(p.name,"PPT 算子逐候选计时、工作量和输入 bundle 哈希" if p.parent.name=="slide" else "结构或数值验证回执")
        body="<pre>"+E(p.read_text(encoding="utf-8-sig"))+"</pre>"
    items.append(f'<details><summary>{E(name)}</summary><p>{E(info)}</p>{body}</details>')
 return ''.join(items)
style="""
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;background:#f1f4f5;color:#142e3c}main{max-width:1420px;margin:auto;padding:20px clamp(12px,3vw,50px) 60px}header,section.card,.op{background:white;border:1px solid #d9e3e7;border-radius:12px;padding:clamp(16px,2.4vw,36px);margin:14px 0}h1{font-size:clamp(25px,4vw,43px);margin:0 0 8px}h2{margin:4px 0 14px}h3{color:#11685c}a{color:#125c88}nav a{margin-right:20px}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid #dde6e8;text-align:right;padding:7px 9px}td:first-child,th:first-child{text-align:left}th{background:#edf3f4}.scroll{overflow:auto}.metrics{display:flex;flex-wrap:wrap;gap:12px}.metrics div{flex:1;min-width:175px;background:#edf5f3;border-left:4px solid #318678;padding:10px 15px}.metrics b{display:block;font-size:24px}label{display:inline-flex;align-items:center;gap:8px;margin:5px 10px 5px 0}select,button,input{font:inherit;border:1px solid #abc2ca;padding:3px 8px;border-radius:4px;background:white}select{max-width:100%}.hint,.meta,small{color:#43606c}.chart{border-top:1px solid #cee0df;margin-top:26px}.track{margin:10px 0 16px}.track canvas{display:block;width:100%;background:#f8fbfb}.file{border-bottom:1px solid #dae4e7;padding:9px 0}.file p{margin:4px 0}pre{background:#f1f5f7;white-space:pre-wrap;overflow-wrap:anywhere;max-height:26em;overflow:auto;padding:12px;font:12px/1.6 monospace}summary{cursor:pointer;color:#145c70}details{margin:8px 0}.tools{position:sticky;top:0;z-index:3;background:#f1f4f5ee;padding:8px 0}.tools select{max-width:85vw}.num{font-variant-numeric:tabular-nums}@media print{.op[hidden]{display:block}.tools,nav,button{display:none}main{max-width:none}.plots{break-inside:avoid}}
"""
outtext='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>PPU1.5 · tile_1203 寻优</title><style>'+style+'pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><main><header><h1>PPU1.5 全算子 DSL 寻优</h1><p>tile_1203 · basic 模型 · 1300 MHz · 34 项</p></header><section class="card"><h2>实机、历史 tile 与本轮候选</h2><p>时间单位为 µs。历史值取原表 GTSim-tile (µs)，缺值显示 —。历史差值包含前端、重建输入和调度差异。同输入收益用本轮起点减去选用方案衡量。优化后实机耗时尚未测量。</p><table><thead><tr><th>算子</th><th>实机</th><th>寻优前</th><th>寻优后</th><th>历史差值</th><th>同输入收益</th><th>计时依据</th></tr></thead><tbody>'+rows+'</tbody></table></section><section class="card"><h2>逐算子流水</h2><p>选择算子可查看历史、本轮起点及选用方案。资源行在相同时间着色表示服务重叠。横轴可缩放。历史记录和本轮 CTA 的采样范围可能不同。多子核分别展示，低精度图中的区间来自阶段服务量。</p><select id="picker">'+''.join(f'<option value="{i}">{E(c["name"])}</option>' for i,c in enumerate(cs))+'</select></section>'+''.join(details)+'<section class="card"><h2>代码、输入、验证回执与两项技能</h2><p>展开每个文件可查看职责及实现。正确性技能从 kernel 实参、TIR 和地址域追到依赖及数值输出。寻优技能在相同输入、冷缓存与硬件参数下调整 CTA 顺序、分块和预取，再检查有效工作量、资源服务区间与完整 launch 耗时。</p>'+section_files()+'</section></main>'
outtext+='<script type="application/json" id="plotdata">'+json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('</',r'<\/')+'</script>'
outtext+=r"""<script>
const ds=JSON.parse(document.querySelector('#plotdata').textContent), picker=document.querySelector('#picker');
const palette=['#257a71','#cc733f','#4177a0','#926c9d','#668a43','#bc5368','#5266aa','#9a763d'];
function color(s){let h=0;for(const c of s)h=(h*31+c.charCodeAt(0))>>>0;return palette[h%palette.length]}
function buildChart(box,g){
 const title=document.createElement('h3');title.textContent=g.title;box.append(title);
 const toolbar=document.createElement('div');toolbar.innerHTML='<label>起点 µs <input type="number" step="any" min="0" size="8"></label><label>终点 µs <input type="number" step="any" min="0" size="8"></label><button>查看全部</button>';box.append(toolbar);
 const [lo,hi]=toolbar.querySelectorAll('input');const limit=Math.max(...g.series.map(s=>s.end));lo.value=0;hi.value=limit.toFixed(6);
 const names=[...new Set(g.series.flatMap(s=>Object.keys(s.lanes)))];const graphs=g.series.map(s=>{const wrap=document.createElement('div');wrap.className='track';const cap=document.createElement('b');cap.textContent=s.name+'　｜　'+s.end.toFixed(3)+' µs';const can=document.createElement('canvas');wrap.append(cap,can);box.append(wrap);return {s,can}});
 function draw(){const a=Math.max(0,+lo.value),b=+hi.value;if(!(b>a))return;
 for(const {s,can} of graphs){const w=Math.max(350,Math.round(box.clientWidth)),h=34+names.length*19,dpr=Math.min(2,window.devicePixelRatio||1);can.width=w*dpr;can.height=h*dpr;can.style.height=h+'px';const ctx=can.getContext('2d');ctx.scale(dpr,dpr);const left=Math.min(160,w*.31),width=w-left-14;ctx.font='11px system-ui';for(let j=0;j<=4;j++){const x=left+width*j/4;ctx.fillStyle='#47606c';ctx.textAlign=j===4?'right':j===0?'left':'center';ctx.fillText((a+(b-a)*j/4).toFixed(2),x,13);ctx.fillStyle='#dbe7e8';ctx.fillRect(x,20,1,h-22)}ctx.textAlign='left';
 names.forEach((n,j)=>{const y=24+19*j;ctx.fillStyle='#274953';ctx.fillText(n,3,y+10);ctx.fillStyle=color(n);for(const [x,z] of s.lanes[n]||[]){if(z<=a||x>=b)continue;const x0=left+width*(Math.max(x,a)-a)/(b-a),x1=left+width*(Math.min(z,b)-a)/(b-a);ctx.fillRect(x0,y,Math.max(.55,x1-x0),11)}})
 }}
 for(const it of [lo,hi])it.oninput=draw;toolbar.querySelector('button').onclick=()=>{lo.value=0;hi.value=limit.toFixed(6);draw()};draw();return draw
}
let renders=[];
function show(i,scroll){if(!Number.isInteger(i)||i<0||i>=ds.length)i=0;picker.value=i;for(const op of document.querySelectorAll('.op'))op.hidden=true;const op=document.querySelector('#op'+i);op.hidden=false;const dest=op.querySelector('.plots');dest.replaceChildren();renders=[];for(const g of ds[i].groups){let box=document.createElement('div');box.className='chart';dest.append(box);renders.push(buildChart(box,g))}if(scroll)op.scrollIntoView({block:'start'})}
picker.onchange=()=>{history.replaceState(null,'','#op'+picker.value);show(+picker.value,true)};
document.querySelectorAll('a[href^="#op"]').forEach(a=>a.onclick=e=>{e.preventDefault();history.replaceState(null,'',a.hash);show(+a.hash.slice(3),true)});window.addEventListener('hashchange',()=>{if(/^#op\d+$/.test(location.hash))show(+location.hash.slice(3),true)});window.addEventListener('resize',()=>renders.forEach(f=>f()));show(/^#op\d+$/.test(location.hash)?+location.hash.slice(3):0,false);
</script></html>"""
outtext=outtext.replace(r'#op\\d',r'#op\d')
verified=json.loads((A/"evidence/bundles.json").read_bytes())
slide_dir=A/"evidence/slide"
paired=json.loads((A/"evidence/upstream-compare.json").read_bytes())
assert len(paired["rows"])==13
slide_html=f'<section class=card><h2>PPT 的 13 个 DeepInfer 算子</h2><p>同输入、完整 grid、PPU1.5 basic，单位 µs。左列取 wang-chonghao/GTSim 的 feature/tile-region-model（{paired["upstream"][:7]}），右列取 tile_1203（{paired["optimized"][:7]}）候选中最短的回放。相同表示在该模型和显示精度下未观察到加速。</p><table><tr><th>算子</th><th>寻优前 · 上游</th><th>寻优后 · tile_1203</th><th>差值 µs</th></tr>'
for row in paired["rows"]:
    slide_html+=f'<tr><td>{E(row["case"])}</td><td>{row["before"]:.4f}</td><td>{row["after"]:.4f}</td><td>{row["before"]-row["after"]:+.4f}</td></tr>'
slide_html+="</table></section>"
audit=slide_html+"<section class='card'><h2>前端与数值验证范围</h2><p>以下检查从当前分支的 semantic bundle 编译 region，核对绑定及 launch。成功编译只覆盖结构验证。前向、反向、decode、MoE 的独立数值对照见下列回执；冻结 region 及低精度阶段模型尚缺完整的 TileLang 端到端数值对拍。</p><table><tr><th>bundle</th><th>factory</th><th>grid / 前端诊断</th></tr>"+''.join(f'<tr><td>{E(k)}</td><td>{E(v["factory"])}</td><td>{E(str(v.get("grid",v.get("error"))))}</td></tr>' for k,v in verified.items())+"</table></section>"
complete=[r for r in results if r["us"] is not None]
faster=sum(r["us"]<next(iter(r["candidates"].values()))-1e-8 for r in complete if next(iter(r["candidates"].values())) is not None)
outtext=outtext.replace("</header>",f"<p>本轮已有 {len(complete)}/34 项包含完整组成部分的计时，其中 {faster} 项优于本轮首个候选。原表提供 {sum(v[1] is not None for v in history.values())} 项寻优前 tile 耗时。</p></header>",1)
outtext=outtext.replace('<section class="card"><h2>代码、',audit+'<section class="card"><h2>代码、')
out.write_text(outtext,encoding="utf8")







