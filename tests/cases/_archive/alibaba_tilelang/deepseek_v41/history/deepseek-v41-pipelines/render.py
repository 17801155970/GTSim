"""Render the archived Issue 4 replay. Requires Python 3 and Pillow."""
import csv
import json
from pathlib import Path
from html import escape
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
CASES = {
    "act_fp8": ("FP8 激活量化", "X [32,128]  /  group 32", "32 行、128 列的小样例，每行 4 个缩放组，输出量化值。"),
    "act_fp8_qdq": ("FP8 激活量化", "X [32,128]  /  group 32", "相同输入，融合量化与反量化，写回 BF16。"),
    "act_fp8_hidden": ("FP8 激活量化", "X [32,5120]  /  group 32", "列数取模型 hidden size 5120，行数取测试值 32，每行 160 个缩放组。"),
    "act_fp4_qdq": ("FP4 激活量化", "X [32,128]  /  group 32", "32 行、128 列的小样例；分组缩放采用 E8M0，写回 BF16。"),
    "act_fp4_latent_qdq": ("FP4 激活量化", "X [32,128]  /  group 16", "输入仍是小样例，沿用 latent 路径的 16 元素分组及 FP8 E4M3 缩放，每行 8 组。"),
    "gemm_fp8": ("FP8 GEMM", "(M,N,K) = (32,128,128)", "A、B 为 FP8。输出刚好一个 32×128 tile，沿 K 轴跑 4 轮。"),
    "gemm_fp4": ("FP4 权重 GEMM", "(M,N,K) = (32,128,128)", "与小 FP8 GEMM 对齐逻辑尺寸，观察 FP4 权重路径。"),
    "gemm_fp4_expert": ("FP4 权重 GEMM", "(M,N,K) = (32,2304,5120)", "K 和 N 取模型隐藏宽度与专家中间宽度。32 个输入行是测试设定。全程模拟 18 个 CTA，逐节点记录 CTA 0、17。"),
    "sparse_window": ("稀疏注意力", "Q [1,1,64,512]  /  KV [1,1024,512]  /  topk 128", "128 取模型窗口长度；batch=1、单个查询位置、1024 个 KV 位置是回放设定。"),
    "sparse_compressed": ("稀疏注意力", "Q [1,1,64,512]  /  KV [1,1024,512]  /  topk 640", "640 = 窗口 128 + 索引候选 512。具体候选索引由测试构造，含掩码与重复值。"),
    "sparse_dynamic": ("稀疏注意力", "Q [1,1,64,512]  /  KV [1,1024,512]  /  topk 70", "运行时绑定 70 个索引槽，覆盖按 64 分块后的尾块。"),
    "mhc_sinkhorn": ("mHC Sinkhorn", "mixes [1,24]  /  hc 4  /  20 iterations", "单行输入；24 = 4 + 4 + 4×4。四路及 20 次迭代取自模型配置。"),
    "mhc_dynamic": ("mHC Sinkhorn", "mixes [1,24]  /  hc 4  /  20 iterations", "保留动态维度 n，本次绑定 n=1，与静态版使用相同数据规模。"),
}
COLORS = {"LD":"#117A96", "ST":"#C57224", "SIMD":"#4165AD", "PPU-matrix":"#7445A7",
          "SFU":"#BD496F", "SHFL":"#188265", "control":"#68758B"}
BG, INK, GRAY, GRID = "#FAFBFD", "#18263A", "#47586F", "#D9E0E9"
def font(size, bold=False):
    return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size, layout_engine=ImageFont.Layout.BASIC)

def render(name, shape, events_path, report):
    end = report["completion_cycle"]
    spans = {}
    warp = []
    recorded = 0
    blocks = set()
    with events_path.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            comp = row["component"] or "control"
            start, stop = int(row["issue"]), int(row["end"])
            block = int(row["block"])
            spans.setdefault(comp, []).append((start, stop))
            blocks.add(block)
            if block == 0 and int(row["warp"]) == 0:
                warp.append((start, stop, int(row["id"]), row["op"], comp))
            recorded += 1
    total = sum(report["nodes"].values())
    assert report["status"] == "passed" and (recorded == total or name == "gemm_fp4_expert")
    if name == "gemm_fp4_expert":
        assert blocks == {0,17} and total == 1507356
    assert not spans.keys() - COLORS.keys()
    warp.sort()
    target = "mma" if name.startswith(("gemm","sparse")) else "exp" if name.startswith("mhc") else "shuffle"
    pivot = next(i for i,e in enumerate(warp) if target in e[3])
    first = max(0, pivot - 5)
    detail = warp[first:first+14]
    image = Image.new("RGB",(1710,1030),BG)
    d = ImageDraw.Draw(image)
    def label(x,y,s,size=20,color=INK,bold=False,anchor=None):
        d.text((x,y),s,font=font(size,bold),fill=color,anchor=anchor)
    x0,x1 = 320,1640
    grid = " x ".join(map(str,report["grid"]))
    coverage = "CTA 0 and 17 of 18" if recorded != total else "all CTAs"
    label(50,29,name,43,bold=True)
    label(51,90,shape,27)
    label(51,138,f"PPU 1.5   |   Grid {grid}   |   {report['threads_per_block']} threads/CTA   |   {end:,} simulated cycles   |   Trace: {coverage}",21,GRAY)
    def axis(lo,hi,top,bottom):
        def xx(t):
            return round(x0+(t-lo)*(x1-x0)/(hi-lo))
        for i in range(6):
            tick = round(lo+(hi-lo)*i/5)
            x = xx(tick)
            d.line((x,top,x,bottom),fill=GRID,width=1)
            label(x,bottom+6,f"{tick:,}",17,GRAY,anchor="mt")
        return xx
    label(50,205,"Kernel timeline",30,bold=True)
    label(50,249,"Each colored span covers one or more in-flight nodes of that component across the recorded CTAs.",20,GRAY)
    comps = [c for c in COLORS if c in spans]
    top = 297
    xx = axis(0,end,top,top+len(comps)*27)
    for j,comp in enumerate(comps):
        y = top+27*j
        label(52,y+1,comp,18)
        for start,stop in spans[comp]:
            x = xx(start)
            d.rectangle((x,y+6,max(x,xx(stop)-1),y+18),fill=COLORS[comp])
    label(50,558,"CTA 0 / warp 0",30,bold=True)
    label(50,603,f"Consecutive nodes in issue order around the first {target.upper()} operation. Each bar runs from issue to completion.",20,GRAY)
    lo, hi = min(e[0] for e in detail), max(e[1] for e in detail)
    top = 651
    xx = axis(lo,hi,top,top+len(detail)*22)
    for j,(start,stop,node,op,comp) in enumerate(detail):
        short = op.removeprefix("ppu15.")
        if ".mma." in op:
            short = "mma " + next((p for p in op.split(".") if p.startswith("m16")),"")
        y = top+j*22
        label(50,y,f"#{node}   {short}",16)
        x = xx(start)
        d.rectangle((x,y+4,max(x+1,xx(stop)-1),y+16),fill=COLORS[comp])
    label(50,997,"GTSim Issue 4 replay   /   Both axes use kernel cycles. Node lifetimes include waits.",17,GRAY)
    image.save(OUT/(name+".png"),optimize=True)
    return end,recorded,total

def main():
    cards = []
    for name,(family,shape,note) in CASES.items():
        folder = ROOT/"replay"
        log = folder/(name+".run.json")
        report = json.loads(log.read_text())
        path = folder/(name+(".sample" if name=="gemm_fp4_expert" else "")+".tsv")
        end, recorded, total = render(name,shape,path,report)
        src = "figures/"+name+".png"
        cards.append(f'<article id="{name}"><small>{family}</small><h2>{name}</h2><strong>{escape(shape)}</strong><p>{note}</p><p>{end:,} 仿真周期 · 已记录 {recorded:,} / {total:,} 个节点</p><a href="{src}"><img loading="lazy" alt="{name} 流水图" src="{src}"></a><footer><a href="{src}">打开原图</a><a href="replay/{path.name}">节点 TSV</a><a href="replay/{log.name}">仿真配置及报告</a></footer></article>')
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DeepSeek V4.1 · GTSim 流水图</title><style>
    *{box-sizing:border-box}body{margin:32px auto;max-width:1500px;padding:0 24px;background:#f3f6fa;color:#18263a;font:16px/1.55 'Microsoft YaHei',sans-serif}h1{font-size:34px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(520px,100%),1fr));gap:20px}article{background:white;padding:22px;border:1px solid #d9e0e9;border-radius:8px}article p{margin:8px 0}h2{margin:4px 0 8px;font-size:24px}img{width:100%;margin:10px 0}small{color:#47586f}a{color:#175d78}footer a{margin-right:18px}nav a{display:inline-block;margin:3px 12px 3px 0}nav{margin:16px 0 22px}</style><h1>DeepSeek V4.1 · GTSim 流水图</h1>
    <p>PPU 1.5，Issue 4 回放。上图按组件合并在途节点区间，颜色表示至少一个节点从发射到完成，可包含等待时间。下图按发射顺序展示 CTA 0、warp 0 的连续节点，左侧编号可在 TSV 中检索。点击图片可查看原图。</p>
    <p>模型参数见 <a href="inference-config.json">inference-config.json</a>，静态用例见 <a href="probe-static.py">probe-static.py</a>，动态稀疏注意力和 mHC 的实际绑定值见 <a href="replay/sparse_dynamic.inputs.json">sparse_dynamic</a>、<a href="replay/mhc_dynamic.inputs.json">mhc_dynamic</a>。仿真沿用当时 39 CU、1.3 GHz、128 KiB 寄存器/CU 的配置。</p>"""
    nav = " ".join(f'<a href="#{name}">{name}</a>' for name in CASES)
    (ROOT/"index.html").write_text(html+"<nav>"+nav+"</nav><main>"+"\n".join(cards)+"</main></html>",encoding="utf-8")

if __name__ == "__main__":
    main()
