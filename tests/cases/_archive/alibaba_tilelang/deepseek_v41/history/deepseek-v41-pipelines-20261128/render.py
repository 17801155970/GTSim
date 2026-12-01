"""Create one portable HTML: inline SVG, code, trace, logs and run manifests."""
import base64
from collections import Counter, defaultdict
import csv
import gzip
from html import escape
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"replay"
COLORS={"CopyCommand":"#137c8b","LD":"#258fa6","ST":"#cb7936","SIMD":"#4f6cc8",
        "PPU-matrix":"#8b55bc","SFU":"#ce5577","SHFL":"#238666","control":"#738195"}
LABELS={"CopyCommand":"AIU command","LD":"Load","ST":"Store","SIMD":"Vector ALU",
        "PPU-matrix":"Matrix","SFU":"SFU","SHFL":"Shuffle","control":"Control"}


def jsjson(value):
    return json.dumps(value,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")


def text(x,y,s,**attrs):
    attr=" ".join(f'{k.replace("_","-")}="{escape(str(v))}"' for k,v in attrs.items())
    return f'<text x="{x}" y="{y}" {attr}>{escape(str(s))}</text>'


def merged(intervals):
    out=[]
    for start,end in sorted(intervals):
        if out and start<=out[-1][1]:
            out[-1]=(out[-1][0],max(end,out[-1][1]))
        else:
            out.append((start,end))
    return out


def chart(spans,lo,hi,title,detail=False):
    width=1240; left=255 if detail else 160; right=1210
    rowheight=29 if detail else 33; top=52; height=top+len(spans)*rowheight+43
    hi=max(hi,lo+1)
    scale=lambda t:left+(t-lo)*(right-left)/(hi-lo)
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
           '<rect width="100%" height="100%" fill="#fff"/>',
           '<g font-family="Arial, sans-serif" font-size="12" fill="#506077">',text(16,24,title,font_size=16,fill="#192e46",font_weight=600)]
    for i in range(6):
        tick=lo+(hi-lo)*i/5; x=scale(tick)
        parts.extend([f'<path d="M{x:.2f},{top-6} V{height-34}" stroke="#e4eaf0"/>',
                      text(round(x,2),height-13,f'{tick:,.0f}',text_anchor="middle")])
    for index,(label,component,intervals) in enumerate(spans):
        y=top+index*rowheight
        parts.append(text(16,y+16,label[:36],fill="#20374f"))
        for start,end,tooltip,read in intervals:
            x=scale(start); length=max(.9,scale(end)-x)
            parts.append(f'<rect x="{x:.3f}" y="{y+3}" width="{length:.3f}" height="17" rx="2" fill="{COLORS[component]}"><title>{escape(tooltip)}</title></rect>')
            if detail and start<=read<=end:
                xx=scale(read)
                parts.append(f'<path d="M{xx:.3f},{y+1} v21" stroke="#1b2d41" stroke-width="1.1"><title>Operands read: {read}</title></path>')
    parts.append('</g></svg>')
    return "".join(parts)


def analyze(name,report):
    intervals=defaultdict(list); detail=[]; components=Counter(); service=Counter(); blocks=set(); cus=set()
    count=0
    with (DATA/(name+".tsv")).open() as f:
        for row in csv.DictReader(f,delimiter="\t"):
            comp=row["component"] or "control"
            if row["op"]=="ppu15.aiu_load": comp="CopyCommand"
            assert comp in COLORS,comp
            a,b=int(row["issue"]),int(row["end"])
            intervals[comp].append((a,b)); components[comp]+=1; service[comp]+=float(row["fu_service_cycles"])
            blocks.add(int(row["block"])); cus.add(int(row["cu"]))
            if int(row["block"])==0 and int(row["warp"])==0:
                detail.append((a,b,row,comp))
            count+=1
    assert count==sum(report["nodes"].values())
    spans=[(LABELS[c],c,[(a,b,f'{c}: {a:,}–{b:,} cycles',-1) for a,b in merged(intervals[c])]) for c in COLORS if c in intervals]
    overview=chart(spans,0,report["completion_cycle"],"All recorded CTAs / node lifetimes")
    detail.sort(key=lambda p:(p[0],int(p[2]["id"])))
    target="mma" if name.startswith(("gemm","sparse","aiu")) else "exp" if name.startswith("mhc") else "shuffle"
    pivot=next((i for i,p in enumerate(detail) if target in p[2]["op"]),0)
    chosen=detail[max(0,pivot-5):max(0,pivot-5)+16]
    detailspans=[]
    for a,b,row,c in chosen:
        op=row["op"].removeprefix("ppu15.")
        if len(op)>25: op="mma "+next((p for p in op.split(".") if p.startswith("m16")),op[:20])
        detailspans.append((f'#{row["id"]}  {op}',c,[(a,b,f'{row["op"]}\nnode={row["id"]}, CU={row["cu"]}, warp=0\nissue={a}, end={b}\n{row["detail"]}',int(row["operands_read"]))]))
    detail_svg=chart(detailspans,min(p[0] for p in chosen),max(p[1] for p in chosen),"CTA 0 / warp 0 · first compute region",True)
    return dict(count=count,blocks=sorted(blocks),cus=sorted(cus),components=dict(components),service=dict(service)),overview,detail_svg


def table(headers,rows):
    return '<div class="table-scroll"><table><thead><tr>'+''.join('<th>'+escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def make_report():
    snapshot=json.loads((ROOT/"snapshot.json").read_text(encoding="utf-8")); cases=snapshot["cases"]
    preview="--preview" in sys.argv
    if preview: cases={name:case for name,case in cases.items() if (DATA/(name+".run.json")).exists()}
    reports={name:json.loads((DATA/(name+".run.json")).read_text(encoding="utf-8")) for name in cases}
    assert (preview or len(reports)==15) and all(r["status"]=="passed" for r in reports.values())
    clock=float(snapshot["settings"]["core_frequency_mhz"])
    analyses={}; cards=[]; blobs=[]; metadata={}
    def attach(name,suffix,label):
        path=DATA/(name+suffix)
        if not path.exists(): return ""
        identity=name+suffix
        blobs.append(f'<script type="application/octet-stream" id="blob-{identity}">{base64.b64encode(path.read_bytes()).decode()}</script>')
        return f'<button type="button" class="download" data-asset="{identity}">{label}</button>'
    for name,case in cases.items():
        report=reports[name]
        stats,overview,detail=analyze(name,report); analyses[name]=stats
        metadata[name]=dict(**case,**stats,end=report["completion_cycle"],threads=report["threads_per_block"],grid=report["grid"])
        downloads="".join(attach(name,suffix,label) for suffix,label in [
            (".tsv.gz","完整 trace · TSV.gz"),(".run.json","运行报告 · JSON"),(".residency.tsv.gz","CTA 驻留 · TSV.gz"),
            (".log.gz","模拟器日志 · TXT.gz"),(".tir.json.gz","输入 device TIR · JSON.gz"),(".inputs.json","绑定输入 · JSON")])
        rate_rows=[]
        for cost in report.get("compute_costs",[]):
            rate_rows.append([escape(cost["resource"]),escape(cost["operation"].removeprefix("ppu15.")),escape(cost["dtype"]),
                              escape(cost["unit"]),f'{cost["valid"]:,}',f'{cost["executed"]:,}',f'{cost["service_cycles"]:,.3f}',
                              escape(str(cost.get("rate", "II="+str(cost.get("II","—"))))),escape(cost["source"])])
        cache_rows=[]
        for level,values in report.get("cache",{}).items():
            if not values.get("request"): continue
            cache_rows.append([escape(level),f'{values["request"]:,}',f'{values["hit"]:,}',
                               f'{values["downstream_read"]:,}',f'{values["downstream_write"]:,}'])
        regs=report.get("register_estimate",{})
        source_info=f'Grid {" × ".join(map(str,report["grid"]))} · {report["threads_per_block"]} threads/CTA · {len(stats["cus"])} 个 CU 实际参与'
        cards.append(f'''<section class="case" id="{name}" data-family="{escape(case['family'])}">
<div class="case-head"><div><span class="eyebrow">{escape(case['family'])}</span><h2>{name}</h2><p class="shape">{escape(case['shape'])}</p></div>
<div class="result"><b>{report['completion_cycle']:,}</b><span>cycles · {report['completion_cycle']/clock:.3f} μs</span></div></div>
<p>{escape(case['note'])}</p><p class="muted">{source_info}</p>
<div class="pills"><span>PASS</span><span>全量 {stats['count']:,} / {stats['count']:,} 节点</span><span>{len(stats['blocks'])} / {len(stats['blocks'])} CTA</span><span>寄存器策略 auto</span></div>
<figure>{overview}<figcaption>跨全部 CTA 按组件合并的节点存活区间；色带含等待与传输，不代表 FU 始终忙碌，也不是带宽利用率。</figcaption></figure>
<details class="detail-chart"><summary>查看逐节点局部流水图 · CTA 0 / warp 0</summary><figure>{detail}<figcaption>横轴为整个 kernel 的 cycle。条形为 issue → result；黑色竖线为 operands-read 事件。悬停可查看节点信息。</figcaption></figure></details>
<details><summary>计算工作量与存储流量</summary><p class="muted">服务周期可在多个 CU 或不同组件间重叠，不能直接相加作为 kernel 时间；搬运按有效字节计费。</p>
{table(['资源','操作','计算 → 输出类型','工作单位','有效工作','执行工作','服务周期','元素率 / II','参数来源'],rate_rows)}
{table(['缓存实例','请求 B','命中 B','下行读 B','下行写 B'],cache_rows)}
<p class="muted">寄存器估计：{escape(json.dumps(regs,ensure_ascii=False))}</p></details>
<div class="case-actions"><button class="inspect" data-case="{name}">打开交互 trace 查看器</button>{downloads}</div></section>''')
        print("RENDER",name,stats["count"],flush=True)
    on,off=(reports[n]["completion_cycle"] for n in ("aiu_on","aiu_off"))
    paired=[]
    for name,mode in (("aiu_on","ON"),("aiu_off","OFF")):
        spans=defaultdict(list)
        with (DATA/(name+".tsv")).open() as stream:
            for row in csv.DictReader(stream,delimiter="\t"):
                comp="CopyCommand" if row["op"]=="ppu15.aiu_load" else row["component"] or "control"
                spans[comp].append((int(row["issue"]),int(row["end"])))
        for comp in COLORS:
            if comp in spans:
                paired.append((mode+" / "+LABELS[comp],comp,[(a,b,f'{mode} {comp}: {a}–{b}',-1) for a,b in merged(spans[comp])]))
        assert reports[name]["nodes"]["mma"]==192
    comparison_svg=chart(paired,0,max(on,off),"AIU ON / OFF · same cycle axis · all CTAs")
    aiu_rows=[]
    for n in ("aiu_on","aiu_off"):
        r=reports[n]; requests=r.get("global_source_request_bytes",{})
        aiu_rows.append([f'<a href="#{n}">{n}</a>',f'{r["completion_cycle"]:,}',f'{r["completion_cycle"]/clock:.3f}',
                         f'{sum(r["nodes"].values()):,}',str(r["nodes"].get("aiu_load",0)),str(r["nodes"].get("shared_store",0))])
    summary_rows=[]
    for name in cases:
        r=reports[name]
        summary_rows.append([f'<a href="#{name}">{name}</a>',escape(cases[name]["shape"]),
                             f'{r["completion_cycle"]:,}',f'{r["completion_cycle"]/clock:.3f}',
                             f'{analyses[name]["count"]:,}',f'{len(analyses[name]["blocks"])} / {len(analyses[name]["blocks"])}'])
    nav=''.join(f'<a href="#{n}">{n}</a>' for n in cases)
    legend=''.join(f'<span><i style="background:{color}"></i>{LABELS[comp]}</span>' for comp,color in COLORS.items())
    css=(ROOT/"report.css").read_text(encoding="utf-8"); script=(ROOT/"report.js").read_text(encoding="utf-8")
    total=sum(s["count"] for s in analyses.values())
    timestamp=snapshot['generated_at'].replace('T',' ').replace('+08:00',' HKT')
    html=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light"><title>DeepSeek V4.1 · PPU 1.5 流水报告 · 2026-11-28</title><style>{css}</style></head>
<body><header><div class="eyebrow">GTSim / PPU 1.5 / ISSUE 7 MODEL</div><h1>DeepSeek V4.1<br><span>算子 trace 与 AIU 流水对照</span></h1>
<p>基于当前工作区重新回放 · {escape(timestamp)} · 所有图表与数据均嵌入本文件</p>
<div class="hero-stats"><div><b>{len(cases)} / 15</b><span>回放完成</span></div><div><b>{total:,}</b><span>全量 trace 节点</span></div><div><b>39 CU</b><span>1.3 GHz · 冷启动</span></div><div><b>单文件 / 离线</b><span>无需图片目录或 CDN</span></div></div></header>
<main><aside class="notice"><b>阅读口径</b>　这是算子级性能模型的仿真流水，不是实机 profiler，也不是 DeepSeek 整网端到端时间。
沿用既有 device TIR 与测试形状，使用最新 adaptor / 模拟器 / PPU profile 重新生成全部 trace。
TSM 读写共享 128 B/周期，固定 30 周期；运算按操作、dtype 与执行粒度绑定。结果延迟和部分速率/粒度仍为具名假设。</aside>
<nav aria-label="用例目录">{nav}</nav>
<section class="panel"><div class="eyebrow">AT A GLANCE</div><h2>全部用例</h2>{table(['用例','形状 / 参数','周期','μs @ 1.3 GHz','记录节点','记录 CTA'],summary_rows)}</section>
<section class="panel aiu"><div class="eyebrow">SAME MATMUL · DIFFERENT LOAD PATHS</div><h2>AIU 开启 / 关闭</h2>
<p>BF16 matmul：A[128,96] × B[96,64]，相同逻辑工作量、2 个 CTA、每 CTA 4 个 warp。AIU 开启为异步搬运到 TSM；关闭为普通全局读到寄存器，再写 TSM。</p>
{table(['模式','周期','μs','节点数','AIU 命令','普通 TSM store 节点'],aiu_rows)}
<div class="compare-bars"><label>AIU ON</label><div><span style="width:{100*on/max(on,off):.2f}%">{on:,}</span></div><label>AIU OFF</label><div><span class="off" style="width:{100*off/max(on,off):.2f}%">{off:,}</span></div></div>
<p>本次仿真 OFF / ON = <b>{off/on:.3f}×</b>。两种路径均有 192 个 MMA 分型、1,572,864 个有效矩阵 FLOPs；寄存器估计均为 24,576 B/CTA。节点组织和存储路径不同，此比值仅适用于这里的样例与参数。</p>
<figure>{comparison_svg}<figcaption>两种模式共用 cycle 横轴，覆盖全部 CTA；色带仍表示节点存活，包含排队与等待。可直观看到总时长与加载 / 计算的重叠范围。</figcaption></figure></section>
<div class="legend">{legend}</div>
<section id="explorer" class="panel explorer"><div class="eyebrow">TRACE EXPLORER</div><h2>逐节点查看器</h2>
<p class="muted">先选择用例与 CTA，再读取嵌入的完整 trace。可按 warp / 组件过滤、调整 cycle 窗口、点击节点查看字段。静态图无需 JavaScript；交互查看器使用浏览器内置 gzip 解压。</p>
<div class="controls"><label>用例<select id="caseSelect">{''.join(f'<option value="{n}">{n}</option>' for n in cases)}</select></label><label>CTA<select id="blockSelect"></select></label><button id="loadTrace">读取 trace</button><span id="loadStatus" role="status">尚未载入</span></div>
<div class="controls"><label>Warp<select id="warpSelect"><option value="all">全部</option></select></label><label>组件<select id="compSelect"><option value="all">全部</option>{''.join(f'<option>{c}</option>' for c in COLORS)}</select></label><label>起始 cycle<input id="lo" type="number" min="0" value="0"></label><label>结束 cycle<input id="hi" type="number" min="1" value="1"></label><button id="drawTrace">应用窗口</button><button id="resetTrace" class="secondary">完整时间轴</button><button id="zoomIn" class="secondary">放大 2×</button></div>
<div class="canvas-scroll"><canvas id="traceCanvas" width="1200" height="200" aria-label="交互流水图"></canvas></div><p class="muted" id="traceCaption">点击图中的条形可查看节点 ID、发射 / 读取 / 完成时刻与实际绑定的工作参数。</p><pre id="nodeInfo">未选择节点</pre></section>
{''.join(cards)}
<section class="panel"><h2>参数、输入与可复核信息</h2><p>工作区 HEAD：<code>{snapshot['git_head']}</code>，包含未提交的 ISSUE 6 / 7 修改；所有用例使用相同模拟器和配置哈希。寄存器策略统一为 auto（TIR 估计），不将估计视为后端实测分配。</p>
<p>模拟器 SHA-256：<code>{snapshot['simulator_sha256']}</code><br>配置 SHA-256：<code>{snapshot['profile_sha256']}</code></p>
<p>DeepSeek fixtures：reference revision 1bae0e10 / tilelang-for-sail cd65f13d / target ppu_15。专家 GEMM 的 FP4 权重经转换后使用 FP8 MMA，不等于原生 FP4 MMA。稀疏索引为复用上一版的合成输入，包含重复与 -1；各用例输入和 trace 均可在对应卡片下载。</p>
<details><summary>完整 PPU 1.5 profile</summary><pre>{escape(snapshot['profile'])}</pre></details>
<details><summary>模型 inference 配置</summary><pre>{escape(json.dumps(snapshot['model_config'],ensure_ascii=False,indent=2))}</pre></details>
<button id="downloadSnapshot" class="secondary">下载本次快照信息</button></section>
<footer>只需分发此 HTML 文件。图为内联 SVG，trace / 日志为无损 gzip 内嵌，配置与运行报告为内嵌 JSON。没有外部运行依赖。</footer></main>
<script type="application/json" id="metadata">{jsjson(metadata)}</script><script type="application/json" id="snapshot">{jsjson(snapshot)}</script>
{''.join(blobs)}<script>{script}</script></body></html>'''
    output=ROOT/("preview.html" if preview else "DeepSeek-V4.1-PPU15-traces.html")
    output.write_text(html,encoding="utf-8")
    (ROOT/"summary.json").write_text(json.dumps({n:{**metadata[n],"completion_us":reports[n]["completion_cycle"]/clock} for n in cases},ensure_ascii=False,indent=2),encoding="utf-8")
    print("HTML",output,"bytes",output.stat().st_size,"nodes",total,flush=True)


if __name__=="__main__":
    make_report()
