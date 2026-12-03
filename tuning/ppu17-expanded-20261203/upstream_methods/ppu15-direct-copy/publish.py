"""Refresh the 13-row comparison and include the new matched-axis CTA timelines."""
import gzip
import json
from html import escape
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/"ppu15-1203"
sys.path.insert(0,str(PREV))
from versioned_slide import render

def chart(name,candidates,winner):
    selected=[candidates["baseline"],candidates[winner]]
    lanes=sorted({res.split(":")[-1] for item in selected for a,b,resources in item["trace"] for res in resources if not res.startswith("private:")})
    limit=max(item["us"] for item in selected)
    lines=[f"<h3>{escape(name)}</h3><p>同轴 µs，从 0 到 {limit:.4f}；完整 launch 内物理 CTA 0。</p>"]
    for label,item in zip(("原始","寻优后"),selected):
        lines.append(f"<b>{label} · {item['us']:.4f} µs</b><svg viewBox='0 0 860 {len(lanes)*15+5}' width='100%'>")
        for i,lane in enumerate(lanes):
            y=15*i
            lines.append(f"<text x='0' y='{y+11}' font-size='11'>{escape(lane)}</text>")
            for a,b,resources in item["trace"]:
                if any(r.split(":")[-1]==lane and not r.startswith("private:") for r in resources):
                    lines.append(f"<rect x='{90+760*a/limit:.3f}' y='{y+2}' width='{max(.2,760*(b-a)/limit):.3f}' height='9' fill='#177e77'/>")
        lines.append("</svg>")
    return "".join(lines)

def main(folder):
    pairs=json.loads((PREV/"evidence/upstream-compare.json").read_bytes())
    pairs["optimized"]="a3aea444e8892603dd1c80c7053e8bca82ebb6ff"
    sections=[]
    for row in pairs["rows"]:
        path=HERE/(row["case"]+".json.gz")
        if path.exists():
            item=json.loads(gzip.decompress(path.read_bytes()))
            options=item["candidates"]
            assert row["before"]==options["baseline"]["us"]
            row["after"]=options[item["best"]]["us"]
            sections.append(chart(row["case"],options,item["best"]))
    assert len(sections)==5
    table="<table><tr><th>算子</th><th>上游 µs</th><th>新候选 µs</th><th>降幅</th></tr>"+ "".join(f"<tr><td>{r['case']}</td><td>{r['before']:.4f}</td><td>{r['after']:.4f}</td><td>{100*(1-r['after']/r['before']):.2f}%</td></tr>" for r in pairs["rows"])+"</table>"
    target=folder/"PPU_1_5寻优1202.html"
    subprocess.run([sys.executable,str(PREV/"report.py"),str(target)],check=True)
    page=target.read_text(encoding="utf8")
    start=page.index("<section class=card><h2>PPT 的 13 个")
    end=page.index("</section>",start)+len("</section>")
    section="<section class=card><h2>PPT 的 13 个算子 · 上游与新 DSL</h2><p>上游 9bc0508；寻优后 a3aea44。五个激活量化算子消除了片段输入或输出经 TSM 中转的拷贝，其余八项沿用前轮结果。算术及归约顺序保留。模型假设全局访存可直接交付目标寄存器片段，尚未验证实机指令及线程布局。</p>"+table+"<p>新增目录 tuning/ppu15-direct-copy 中 direct_copy.py 生成并验证四个调度，五个 region 压缩文件是可执行赢家 DSL，五个同名回执含各候选资源流水。README 说明假设与复现命令；publish.py 用上游回执生成本节和 PPT。</p>"+"".join(sections)+"</section>"
    target.write_text(page[:start]+section+page[end:],encoding="utf8")
    render(next(folder.glob("f99*.pptx")),folder/"PPU1.5-GTSim跨版本寻优对比-直接访存.pptx",pairs)

if __name__=="__main__":
    main(Path(sys.argv[1]))
