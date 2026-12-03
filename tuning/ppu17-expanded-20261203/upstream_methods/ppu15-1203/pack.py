"""Pack current-run candidate timings and representative timelines in catalog order."""
import gzip
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
out=Path(sys.argv[1])
def read(path):
    return json.loads(path.read_bytes())

def candidate(name, parts):
    if any(not (out/(path+".json")).is_file() for path,_ in parts):
        return dict(name=name,us=None,charts=[])
    total=0
    charts=[]
    for path,trace in parts:
        receipt=read(out/(path+".json"))
        us=receipt.get("us",receipt.get("microseconds"))
        total+=us
        if trace=="stages":
            lanes={}
            start=0
            for leg in ("up","down","gemm"):
                for row in receipt.get(leg,{}).get("classes",[]):
                    end=start+row["us"]
                    lanes.setdefault(leg+"/"+row["stage"],[]).append([start,end])
                    start=end
        elif trace is None:
            lanes=receipt["lanes"]
        else:
            lanes=read(out/(trace+".trace.json"))["lanes"]
        charts.append(dict(name=path,end=us,lanes=lanes))
    return dict(name=name,us=total,charts=charts)

def frozen(*names):
    return candidate("+".join(names),[(n,None) for n in names])

def family(folders,script,options):
    return [candidate(option,[(folder+"/"+option,folder+"/"+(option if option=="panel-4" and script=="attention_forward" else script+"-"+str(j))) for folder in folders]) for j,option in enumerate(options)]

rows=[
    [frozen("post0"),frozen("post2")],[frozen("preg","pref0"),frozen("preg","pref2")],
    [frozen("bh0"),frozen("bh32")],[frozen("bs0"),frozen("bs32")],
    [frozen("main","comb0"),frozen("main","comb1")],
    [candidate("trim-"+str(k),[(f"moe/trim-{k}-down-{j}",f"moe/moe-{2*k+j}") for j in (0,1)]) for k in (0,1)],
    [frozen("bk128"),frozen("bk256")]]
rows.append(rows[-1])
for index,layout in ((2,"bhsd"),(3,"bshd")):
    rows[index]=[frozen(f"semantic-{layout}-{p}") for p in (0,4,16,32)]
def forward(*dirs):
    return family(dirs,"attention_forward",["panel-0","panel-8","panel-4"])
rows.extend(forward(n) for n in ("gqa","sink","sink128"))
rows.append(family(["decode"],"decode",["height-64","height-16"]))
rows.append(forward("sparse1","sparse2"))
for n in ("gqa_sink","gqa_sink_window","mha_sink","mha_sink_window","gqa","gqa_varlen","mha_bhsd","mha_bshd"):
    rows.append(family(["bwd-"+n],"backward",["early-lse-0","early-lse-1"]))
rows.extend([forward("varlen"),rows[11],rows[4],rows[12],family(["rebuilt_sparse"],"sparse_gemm",["panel-0","panel-4","panel-8"])])
for n in ("kimi-prefill","deepseek-prefill","mimo-prefill","kimi-decode","deepseek-decode","mimo-decode","mxfp4"):
    rows.append([candidate(f"bn-{bn}",[(f"{n}/bn-{bn}","stages")]) for bn in (128,256)])
rows.append(family(["bf16"],"bf16",["bn-128","bn-256","bn-64-bk-1024","bn-128-bk-512"])+[candidate("double",[("bf16/double","bf16/bf16_pipeline-0")])])
catalog=read(HERE/"catalog.json")
assert len(rows)==len(catalog)==34
result=[]
for case, options in zip(catalog,rows):
    complete=[c for c in options if c["us"] is not None]
    best=min(complete,key=lambda c:c["us"]) if complete else options[0]
    result.append(dict(name=case["name"],best=best["name"],us=best["us"],candidates={c["name"]:c["us"] for c in options},control=options[0]["charts"],selected=best["charts"]))
(HERE/"evidence/results.json.gz").write_bytes(gzip.compress(json.dumps(result,separators=(",",":")).encode(),mtime=0))




