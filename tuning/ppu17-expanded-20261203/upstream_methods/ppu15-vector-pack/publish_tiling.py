"""Compare the prior winners with the three tile schedules, and publish only measured gains."""
import json
import sys
from pathlib import Path
import subprocess
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"ppu15-async-stage"))
from publish_round import read,PREV,DIRECT,chart,render

def collect():
    pairs=json.loads((PREV/"evidence/upstream-compare.json").read_bytes())
    details=[]
    for row in pairs["rows"]:
        name=row["case"]
        old=HERE.parent/"ppu15-async-stage"/(name+".receipt.json.gz")
        if old.exists():
            a=read(old)
            base=dict(us=a["before"],trace=a["control_trace"])
            previous=dict(us=a["us"],trace=a["trace"])
        else:
            a=read(DIRECT/(name+".json.gz"))
            base=a["candidates"]["baseline"]
            previous=a["candidates"][a["best"]]
        assert base["us"]==row["before"]
        best=previous
        method="前轮方案"
        experiments=[]
        path=None
        for tag,label in (("","独立向量行合并"),(".heads","按查询头分 CTA"),(".cols","按输出列分 CTA"),(".preload","按列分 CTA、预取 K 面板")):
            receipt=HERE/(name+tag+".receipt.json.gz")
            if not receipt.exists():continue
            item=read(receipt)
            experiments.append(label+"："+"，".join(f"{k} → {v:.4f} µs" for k,v in item["candidates"].items()))
            if item["us"]<best["us"]:
                best=item
                method=label
                path=name+tag+".region.json.gz"
        row.update(after=best["us"],previous=previous["us"],method=method,region=path)
        details.append("<details><summary>"+name+" · "+method+"</summary><p>"+"；".join(experiments)+"</p>"+chart(name,dict(baseline=base,winner=best),"winner")+"</details>")
    return pairs,details

def main(folder,revision):
    pairs,details=collect()
    pairs["optimized"]=revision
    rows="".join(f'<tr><td>{r["case"]}</td><td>{r["before"]:.4f}</td><td>{r["previous"]:.4f}</td><td>{r["after"]:.4f}</td><td>{100*(1-r["after"]/r["before"]):.2f}%</td><td>{r["method"]}</td></tr>' for r in pairs["rows"])
    section='<section class=card><h2>DeepInfer · 分块与向量寻优</h2><p>同输入、完整 grid、PPU1.5 basic，时间为 µs。上游提交 9bc0508，本轮 '+revision[:7]+'。逐项保留本轮和前轮的最短回放。</p><table><tr><th>算子</th><th>上游</th><th>上轮</th><th>本轮最佳</th><th>较上游降幅</th><th>选用方案</th></tr>'+rows+'</table><p>pack_rows.py 将无同迭代数据依赖、指令链相同的向量行打包，保留归约子组、有效元素和完成依赖；减少执行粒度的填充。head_tiles.py 按头分块，对 64 个头的全部输出做 BF16 数值对照。column_tiles.py 缩小输出列块，保留有序的 32 宽 K 部分和逐组缩放，以可精确表示的低精度输入对照。preload.py 和 expert_panel.py 将共同使用的连续 K 分块一次装入 TSM，按原次序逐 32 元素取 scale，包含新增缓冲占用和 TSM 服务。矩阵与注意力分块方案为按 TileLang 源码重建的显式 DSL，重建起点和每种宽度均列于下方。总收益含建模表达变化，单因素收益应比较同一重建内不同宽度。未验证硬件编译及实机耗时。按算子命名的 region 与 receipt 压缩文件分别保存可复跑程序、候选耗时及代表 CTA 流水。</p>'+''.join(details)+'</section>'
    out=folder/"PPU_1_5寻优1202.html"
    subprocess.run([sys.executable,str(PREV/"report.py"),str(out)],check=True)
    html=out.read_text(encoding="utf8")
    a=html.index("<section class=card><h2>PPT 的 13 个")
    b=html.index("</section>",a)+len("</section>")
    out.write_text(html[:a]+section+html[b:],encoding="utf8")
    render(next(folder.glob("f99*.pptx")),folder/"PPU1.5-GTSim跨版本寻优对比-分块.pptx",pairs)
if __name__=="__main__":main(Path(sys.argv[1]),sys.argv[2])

