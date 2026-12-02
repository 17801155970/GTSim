"""Aggregate completed full-kernel reports and update the HTML round in place."""
import argparse
import html
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def collect(root):
    cases=json.loads((HERE/"catalog.json").read_bytes())
    entries=[]
    def us(folder,file):
        path=root/folder/file
        if not path.exists():
            return None
        r=json.loads(path.read_bytes())
        return r.get("us",r.get("microseconds")) if r.get("status","simulated")=="simulated" else None
    def total(values):
        return sum(values) if all(v is not None for v in values) else None
    for i,c in enumerate(cases):
        note=""
        model="手工 tile DAG，缓存层次"
        if i==0 or i in (6,7):
            f,k={0:("mhc_post","mhc_post"),6:("gemm_splitk_4096","gemm_splitk"),
                 7:("gemm_splitk_vector_atomic_4096","gemm_splitk_vec")}[i]
            times={"归档":us(f,k+"-0.json"),"窗口 2":us("window-"+f,"window-2.json")}
            model="归档 TIR"
            if i in (6,7):
                note="两个归档入口独立回放；完整 DSL 内容相同。各自覆盖 4096 个 CTA、四个 K 分片及最终原子写回。"
                separate={bk:us("splitk-rebuilt",f"bk-{bk}.json") for bk in (128,256)}
                if all(v is not None for v in separate.values()):
                    note+=" 另建串行搬运模型（完整 grid），BK=128 / 256 分别为 "+ " / ".join(f"{v:.3f}" for v in separate.values())+" µs；两种模型分别比较。"
            if i==0:
                note="归档基线 122.510 µs，其中最终排空 5.490 µs。最忙 CU 的 SIMD 服务 95,400 cycles（73.385 µs），其余差额包含等待和其他资源，不能简单相加。缩小窗口后耗时增加。"
        elif i==1:
            f="mhc_pre"
            base=total([us(f,"mhc_pre_gemm-0.json"),us(f,"mhc_pre_fuse-0.json")])
            times={"归档":base,"fuse 窗口 2":total([us(f,"mhc_pre_gemm-0.json"),us("window-mhc_pre_fuse","window-2.json")])}
            model="归档 TIR"
        elif i==2:
            prev=json.loads((HERE.parent/"ppu15-tile-1202/results.json").read_bytes())
            times={str(v["panel"]):v["microseconds"] for v in prev["basic"]["runs"]}
            model="归档 TIR，第一轮"
        elif i==3:
            times={str(p):us("mha_fwd_bshd",f"mha_bshd-{p}.json") for p in [0,8,16,32]}
            model="归档 TIR"
        elif i in (4,23):
            base=total([us("mha_inference","mha_inference_main-0.json"),us("mha_inference","combine-fixed.json")])
            times={"修复后":base,"combine 窗口 1":total([us("mha_inference","mha_inference_main-0.json"),us("window-combine","window-1.json")])}
            note="PPU 归档 combine 含未初始化 max；重建四路归约。generic 源的归约初始化语义与修复一致。两入口共用重建模型。"
            model="归档主核＋重建 combine"
        elif i==5:
            times={name:total([us("moe",f"trim-{t}-down-{k}.json") for k in (0,1)]) for t,name in enumerate(("固定 128 行","有效行补齐至 16"))}
            model="手工 tile DAG，固定种子路由"
            note="参照归档输入 TIR 的两次投影进行重建，保留 SiLU、路由权重和带保护的写回；两子核均计入。另行尝试将固定路由交给归档 TIR 提取器，在本轮暂停前未产出完整 DSL；该路径无计时。seed=42 检查覆盖 1,048,576 个 FP16 中间值和 4,194,304 个输出；中间值完全一致，输出通过 rtol=atol=0.001，最大绝对差 0.001953125。"
        elif i in (8,9,10,21):
            f={8:"gqa",9:"sink",10:"sink128",21:"varlen"}[i]
            times={str(p):us(f,f"panel-{p}.json") for p in (0,8)}
            note="源码级串行 tile DAG；统计逻辑访问和 padded Cube 工作，未复原编译器布局指令。"
        elif i in (11,22):
            times={f"block_H={v}":us("decode",f"height-{v}.json") for v in (64,16)}
            note="同一 KV 头仅有四个有效查询头；保留这四行和完整的 8192 个 KV，减少冗余计算行。CPU 参考以 seed=42 对全部 4096 个 FP16 输出逐元素比对，最大绝对差 0。两个入口共用源码级重建。"
        elif i in (12,24):
            times={str(p):total([us(f,f"panel-{p}.json") for f in ("sparse1","sparse2")]) for p in (0,8)}
            note="两个 shape 均计入；重建 top-k 与三角掩码，两个入口共用源码级模型。"
        elif 13<=i<=20:
            f="bwd-"+["gqa_sink","gqa_sink_window","mha_sink","mha_sink_window","gqa","gqa_varlen","mha_bhsd","mha_bshd"][i-13]
            times={name:us(f,f"early-lse-{j}.json") for j,name in enumerate(("原顺序","提前读取 LSE"))}
            note="仅 backward 主核，保留五次 GEMM、dQ atomic 以及各自 dK/dV 写回；固定输入的稠密参考与全域 tile dQ/dK/dV 比对通过（rtol=0.008，atol=0.0008）。"
        elif i==25:
            times={str(p):us("rebuilt_sparse",f"panel-{p}.json") for p in (0,4,8)}
            note="重建 seed=42 掩码；对整数值 FP16 测试输入，全部 1024² 个输出通过逐元素比对。"
        else:
            f=["kimi-prefill","deepseek-prefill","mimo-prefill","kimi-decode","deepseek-decode","mimo-decode","mxfp4","bf16"][i-26]
            times={f"BN={bn}":us(f,f"bn-{bn}.json") for bn in (128,256)}
            if f!="bf16":
                model="手工显式冷流量模型"
                note="全形状 payload 服务估算；按行数类别串行计时，没有动态缓存命中或跨 stage 异步重叠。仅供同模型筛选，不能从这些时间反推实机速度。"
                if f=="mxfp4":
                    note+=" scale 预处理按读写估算；归约按每 32 个 K 乘双侧 scale 再累加，具体融合方式及历史子核边界未知。"
            else:
                for bn,bk in [(64,1024),(128,512)]:
                    times[f"BN={bn},BK={bk}"]=us(f,f"bn-{bn}-bk-{bk}.json")
                times["BN=256,BK=128 双缓冲"]=us(f,"double.json")
                note="重建 BF16 NT，完整 B 冷读；B 使用 L2 路径近似 read-through。BN=256 的 HBM 读流量为 704,792,064 字节，按 3.2 TB/s 的纯读取下界为 220.248 µs；双缓冲将每两个 K 块分配给独立 TSM 槽，共 139,264 字节；逐项检查 A/B 地址与累加反馈边，同工作量相对单缓冲 400.390 → 309.971 µs。"
        base=next(iter(times.values()))
        done={k:v for k,v in times.items() if v is not None}
        winner=min(done,key=done.get) if done else None
        best=done.get(winner)
        if i in (8,9,10,21):
            v=json.loads((HERE/"forward-validation.json").read_bytes())[f]
            note+=f" CPU 稠密参考覆盖 {v['elements']:,} 个输出，最大绝对差 {v['max_abs_error']:.6g}。"
        if i in (12,24):
            note+=" 两个 shape 的稠密参考比对均通过，最大绝对差 0.00048828125。"
        additional={}
        if i in (6,7):
            additional={"重建搬运完整 grid":{f"BK={k}":us("splitk-rebuilt",f"bk-{k}.json") for k in (128,256)}}
        entries.append(dict(additional_experiments=additional,name=c["name"],shape=c["shape"],hardware=c["measured_us"],model=model,
                            candidates=times,best=winner,us=best,gain_pct=(1-best/base)*100 if best and base else None,note=note))
    return entries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("html",type=Path)
    a=p.parse_args()
    entries=collect(a.root)
    (HERE/"results.json").write_text(json.dumps(entries,indent=2,ensure_ascii=False),encoding="utf8")
    def fmt(v):
        return "—" if v is None else f"{v:,.3f}"
    rows=[]
    for e in entries:
        times=" / ".join(f"{html.escape(k)} {fmt(v)}" for k,v in e["candidates"].items())
        rows.append("<tr>"+"".join(f"<td>{s}</td>" for s in [html.escape(e["name"]),e["model"],fmt(e["hardware"]),times,
                    fmt(e["us"]),fmt(e["gain_pct"]),fmt(100*(e["us"]/e["hardware"]-1) if e["us"] is not None and e["hardware"] else None),html.escape(e["note"])])+"</tr>")
    section='<section id="all-tile-round"><h2>第二轮 · 全算子 tile 寻优</h2><p>单位为 µs。每个算子在相同配置下比较；降幅以本行第一项为基线，最佳值仅在已完成候选中选择。— 表示尚无完整结果。同源码模型复用已注明。</p><p>归档重放、源码级重建和显式冷流量估算具有不同精度。取消下发时间和在途限制只移除了部分开销；冷缓存、带宽、算术吞吐、串行依赖、分块填充和估算误差均会影响结果。实机测量使用原实现。</p><table><thead><tr><th>算子</th><th>证据来源</th><th>实测</th><th>本轮候选（参数 耗时）</th><th>已完成最佳</th><th>降幅 %</th><th>相对实机 %</th><th>说明</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></section>'
    old=a.html.read_text(encoding="utf8")
    start=old.find('<section id="all-tile-round">')
    if start>=0:
        end=old.index("</section>",start)+len("</section>")
        updated=old[:start]+section+old[end:]
    else:
        pos=old.rindex("</main>")
        updated=old[:pos]+section+old[pos:]
    a.html.write_text(updated,encoding="utf8")
    print(len(entries),sum(e["us"] is not None for e in entries))


if __name__=="__main__":
    main()
