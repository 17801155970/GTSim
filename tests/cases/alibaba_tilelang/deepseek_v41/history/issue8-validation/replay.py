import concurrent.futures, csv, hashlib, html, json, os, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parent/'GTSim-ppu'
SIM=ROOT.parent/'bm-gtsim-review-20261127/kvd-effective-validation/build/gtsim_ir'
DATA=REPO/'tests/data/tilelang'
def replay(path):
    name=path.name.removesuffix('.json.gz')
    cmd=['python3',str(REPO/'scripts/gtsim_tilelang.py'),str(path),'--sim',str(SIM),
         '--timeline',str(ROOT/(name+'.tsv')),'--report',str(ROOT/(name+'.json'))]
    inputs=ROOT.parent/'deepseek-v41-pipelines/replay'/f'{name}.inputs.json'
    if inputs.exists(): cmd+=['--inputs',str(inputs)]
    with (ROOT/(name+'.log')).open('w') as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,
                       env={**os.environ,'GTSIM_CONFIG_DIR':str(REPO/'configs')})
    report=json.loads((ROOT/(name+'.json')).read_text())
    with (ROOT/(name+'.tsv')).open() as stream: rows=list(csv.DictReader(stream,delimiter='\t'))
    end=max(int(r['end']) for r in rows)
    lanes=sorted(set(r['component'] for r in rows))
    svg=f'<svg viewBox="0 0 1100 {60+len(lanes)*35}" role="img" aria-label="{name}">'
    for i,lane in enumerate(lanes):
        svg+=f'<text x="0" y="{30+i*35}">{html.escape(lane)}</text>'
        spans=sorted((int(r['issue']),int(r['end'])) for r in rows if r['component']==lane)
        merged=[]
        for a,b in spans:
            if merged and a<=merged[-1][1]: merged[-1][1]=max(b,merged[-1][1])
            else: merged.append([a,b])
        for a,b in merged:
            svg+=f'<rect x="{150+a/end*900:.3f}" y="{12+i*35}" width="{max(.3,(b-a)/end*900):.3f}" height="24" fill="#168494"><title>{a}–{b} cycles</title></rect>'
    svg+=f'<text x="150" y="{50+len(lanes)*35}">0 → {end} cycles</text></svg>'
    print(name,end,flush=True)
    return dict(name=name,cycles=end,nodes=len(rows),tir_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),svg=svg,report=report)
if __name__=='__main__':
    paths=sorted((DATA/'deepseek_v41').glob('*.json.gz'))+[DATA/'aiu_on.json.gz',DATA/'aiu_off.json.gz']
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool: results=list(pool.map(replay,paths))
    (ROOT/'replay-summary.json').write_text(json.dumps([{k:v for k,v in r.items() if k not in ('svg','report')} for r in results],indent=2))
    page='<meta charset="utf-8"><title>ISSUE 8 校准回放</title><style>body{font:16px system-ui;max-width:1200px;margin:40px auto}section{margin:40px 0}svg{width:100%}pre{white-space:pre-wrap}</style><h1>ISSUE 8 · DeepSeek V4.1 校准回放</h1><p>2026-11-30：仓内同次编译的 7 个 DeepSeek device IR，加 AIU 开/关示例。全部 CTA。图表示节点 issue→end 的存活区间，包含排队与等待，不代表组件忙碌占比。模型结果，非实卡测量。完整运行报告内嵌。</p>'
    for r in results:
        page+=f'<section><h2>{r["name"]}</h2><p>{r["cycles"]} cycles · {r["nodes"]} nodes</p>'+r['svg']+'<details><summary>完整报告与配置</summary><pre>'+html.escape(json.dumps(r['report'],ensure_ascii=False,indent=2))+'</pre></details></section>'
    (ROOT/'issue8-pipelines.html').write_text(page,encoding='utf-8')
