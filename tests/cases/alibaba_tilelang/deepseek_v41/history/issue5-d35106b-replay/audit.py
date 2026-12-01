from pathlib import Path
from collections import Counter, defaultdict
import csv, json, re, html
r=Path(__file__).resolve().parent
events={"A":"issue","I":"issue_release","R":"operands_read","D":"end"}
summary={}
plots=[]
for rep in sorted(r.glob("*/report.json")):
 d=rep.parent
 j=json.loads(rep.read_text())
 if j["status"]!="passed":
  summary[d.name]={"error":j["diagnostic"]}
  continue
 rows={int(row["id"]):row for row in csv.DictReader((d/"timeline.tsv").open(),delimiter="\t")}
 edges=Counter()
 types=defaultdict(list)
 bad=[]
 for line in (d/"kernel.dag").read_text().splitlines()[1:]:
  tok=line.split()
  if tok[0]!="node": continue
  node=int(tok[1]); row=rows[node]; now=int(row["issue"]); end=int(row["end"])
  assert 0<=now<=end
  deps=re.findall(r"(?<!\S)([AIRD]) (\d+)(?=\s|$)",line)
  for event,parent in deps:
   assert event in events
   edges[event]+=1
   t=int(rows[int(parent)][events[event]])
   if not 0<=t<now: bad.append((node,parent,event,t,now))
  if row["block"]=="0":
   types[row["op"].removeprefix("ppu15.")].append((now,end))
 assert sum(j["nodes"].values())==len(rows)
 assert max(int(a["end"]) for a in rows.values())==j["completion_cycle"]
 cache=j["cache"]["Device cache"]
 res=dict(cycles=j["completion_cycle"],nodes=len(rows),edges=dict(edges),violations=len(bad),
          dram_read=cache["downstream_read"],dram_write=cache["downstream_write"])
 summary[d.name]=res
 if not d.name.startswith("aiu_"):
  figures=[]
  for name,times in sorted(types.items(),key=lambda item:min(item[1])):
   merged=[]
   for start,end in sorted(times):
    if merged and start<=merged[-1][1]: merged[-1][1]=max(merged[-1][1],end)
    else: merged.append([start,end])
   figures.append((name,merged,len(times)))
  plots.append((d.name,res,figures))
 print(d.name,res)
 if d.name=="official_bf16_on":
  for n,v in types.items(): print(n,min(v),max(e for s,e in v))
print("errors",{k:v for k,v in summary.items() if "error" in v})
(r/"audit.json").write_text(json.dumps(summary,indent=2))
out=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>PPU 1.5 算子流水复核</title><style>body{font:16px system-ui;max-width:1120px;margin:2em auto;color:#17283d;padding:0 1em}section{margin:2.5em 0}svg{width:100%;height:auto;background:#f5f7fa}svg text{font:13px monospace}code{background:#f5f7fa}</style><h1>PPU 1.5 算子流水复核</h1><p>GTSim d35106b，默认校准配置。横轴为模拟核心周期。每行合并 block 0 所有 warp 同类节点从发射到完成的区间，包含等待；括号为节点数。纵向重叠表示节点同时在途。各图终点为整个 kernel 退休周期，各图比例不同。</p>']
for case,res,fig in plots:
 w=840; x0=238; h=52+24*len(fig); total=res["cycles"]
 out.append(f'<section><h2>{case}</h2><p>{total:,} 周期 · 全部 block 共 {res["nodes"]:,} 个节点</p><svg viewBox="0 0 1100 {h}" role="img" aria-label="{case} 各类节点在途区间">')
 for tick in range(5):
  x=x0+w*tick/4
  out.append(f'<path stroke="#d2d9df" d="M{x} 24v{h-28}"/><text x="{x}" y="18" text-anchor="middle">{round(total*tick/4)}</text>')
 for i,(name,merged,count) in enumerate(fig):
  y=30+i*24
  short = name.replace("ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32","TC02 MMA BF16").replace("ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3.e4m3.f32","TC02 MMA FP8")
  out.append(f'<text x="6" y="{y+12}"><title>{html.escape(name)}</title>{html.escape(short)} ({count})</text>')
  for a,b in merged:
   x=x0+w*a/total; width=max(.65,w*(b-a)/total)
   out.append(f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="14" fill="#287794"><title>{name}: {a}–{b}</title></rect>')
 out.append('</svg></section>')
out.append('<h2>未能生成流水的官方用例</h2>')
for case,res in summary.items():
 if "error" in res: out.append(f'<p>{case} · <code>{html.escape(res["error"])}</code></p>')
(r/"pipelines.html").write_text("".join(out)+"</html>",encoding="utf-8")


