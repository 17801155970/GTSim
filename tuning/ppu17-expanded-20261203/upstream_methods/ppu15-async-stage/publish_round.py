"""Produce the cumulative comparison, preserving the upstream and historical baselines."""
import gzip
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
DIRECT=HERE.parent/"ppu15-direct-copy"
PREV=HERE.parent/"ppu15-1203"
sys.path.insert(0,str(DIRECT))
from publish import chart
from versioned_slide import render

def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))

def main(folder,revision):
    pairs=json.loads((PREV/"evidence/upstream-compare.json").read_bytes())
    pairs["optimized"]=revision
    rows=[]
    figures=[]
    for row in pairs["rows"]:
        case=row["case"]
        archive=HERE/(case+".receipt.json.gz")
        if archive.is_file():
            item=read(archive)
            options={"baseline":dict(us=item["before"],trace=item["control_trace"]),
                     "stage":dict(us=item["us"],trace=item["trace"])}
            winner="stage" if item["us"]<item["before"] else "baseline"
            method="L2 至 TSM 搬运" if winner=="stage" else "原调度"
        else:
            direct=read(DIRECT/(case+".json.gz"))
            options=direct["candidates"]
            winner=direct["best"]
            method="片段直接读写"
        assert options["baseline"]["us"]==row["before"]
        row["after"]=options[winner]["us"]
        gain=100*(1-row["after"]/row["before"])
        rows.append(f'<tr><td>{case}</td><td>{row["before"]:.4f}</td><td>{row["after"]:.4f}</td><td>{gain:.3f}%</td><td>{method}</td></tr>')
        figures.append(f'<details><summary>{case} · 流水对照</summary>'+chart(case,options,winner)+'</details>')
    target=folder/"PPU_1_5寻优1202.html"
    subprocess.run([sys.executable,str(PREV/"report.py"),str(target)],check=True)
    page=target.read_text(encoding="utf8")
    start=page.index("<section class=card><h2>PPT 的 13 个")
    end=page.index("</section>",start)+len("</section>")
    section=('<section class=card><h2>DeepInfer · 13 项逐算子寻优</h2><p>寻优前为上游 9bc0508 的完整 tile 回放；寻优后为 '+revision[:7]+'，每行选用已回放的较快 DSL。时间单位 µs。此前单 CTA 或一维网格的调序经常保持原执行次序。五项通过消除中转拷贝获益，其余测试将紧邻 TSM 写入的全局读从 KVD 改走模型已有的异步 L2 路径。保留原有等待关系，两个方案的缓存争用可能不同。</p><table><tr><th>算子</th><th>上游</th><th>寻优后</th><th>降幅</th><th>方案</th></tr>'+''.join(rows)+'</table><p>结构审计对八项逐操作还原访问路径，再与原 DSL 完整比较。访问字节范围、运算精度、mask、归约顺序、TSM 服务和完成依赖一致。异步路径在实际芯片上的指令合法性、对齐限制和时间仍需验证。</p><p>tuning/ppu15-async-stage/stage.py 负责变换、结构校验和全网格回放；各算子的 region.json.gz 是可执行程序，receipt.json.gz 保存修改点、工作量、前后时间和 CTA 0 服务流水；publish_round.py 汇总两轮赢家并更新 HTML 和 PPT。</p>'+''.join(figures)+'</section>')
    target.write_text(page[:start]+section+page[end:],encoding="utf8")
    render(next(folder.glob("f99*.pptx")),folder/"PPU1.5-GTSim跨版本寻优对比-访存路径.pptx",pairs)

if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
