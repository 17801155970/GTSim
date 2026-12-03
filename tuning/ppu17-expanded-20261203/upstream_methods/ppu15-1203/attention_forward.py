"""Manual tile-region reconstruction of GQA BSHD, Attention Sink, and packed varlen forward."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random

from sparse_gemm import Program, Profile, Simulator, coordinates, default_profile


def build(case, profile, panel):
    rng = random.Random(0)
    packed = case == "varlen"
    sink = case.startswith("sink")
    h, hk, d = (16, 1, 128) if case == "gqa" else (16, 16, 64) if packed else (32, 32, 128)
    qlens = [rng.randint(492, 512) for _ in range(4)] if packed else [256 if sink else 1024]
    klens = [rng.randint(492, 512) for _ in range(4)] if packed else qlens
    block = 64 if case == "gqa" else 128
    sparse = case in ("sparse1", "sparse2")
    masks = {}
    if sparse:
        h = hk = 2 if case == "sparse1" else 1
        qlens = [256]*4 if case == "sparse1" else [128]
        klens = [256]*len(qlens)
        d = block = 64
        for batch in range(len(qlens)):
            for head in range(h):
                for row in range(4):
                    # Regression pins column zero to 100 before top-k, then tril.
                    selected = [0] + (rng.sample([1,2,3],1) if case=="sparse1" else [])
                    masks[batch,head,row] = sorted(k for k in selected if k <= row)
    grid = [math.ceil(max(qlens)/block), h, len(qlens)]
    counts = {"Q": sum(qlens)*h*d*2, "O": sum(qlens)*h*d*2,
              "K": sum(klens)*hk*d*2, "V": sum(klens)*hk*d*2}
    if sparse:
        counts["Mask"] = len(qlens)*h*16
    if sink:
        counts["Sink"] = 2*h
    if packed:
        counts.update(Qprefix=4*(len(qlens)+1), Kprefix=4*(len(klens)+1))

    def tile(x, head, batch):
        ops = []
        def add(kind, **kw):
            ops.append(dict(id=f"o{len(ops)}", kind=kind,
                            depends=[ops[-1]["id"]] if ops else [], **kw))
        def mem(name, ranges):
            add("memory", allocation=name, access="write" if name=="O" else "read",
                ranges=ranges, path="kvd", request_bytes=128)
        def vec(op, count, **kw):
            add("vector", op=op, dtype="float32", elements=count, **kw)
        def tsm(n):
            add("port", port="TSM", bytes=n)
        def addresses(name, first, n):
            kv = name in ("K","V")
            heads = hk if kv else h
            hh = head // (h//heads)
            lens = klens if kv else qlens
            if sink or sparse:
                base = ((batch*heads+hh)*lens[batch]+first)*d*2
                return [[base, base+n*d*2]]
            base = ((sum(lens[:batch])+first)*heads+hh)*d*2
            return [[base+i*heads*d*2, base+i*heads*d*2+d*2] for i in range(n)]
        bq = x*block
        valid_q = min(block, qlens[batch]-bq)
        if packed:
            for name in ["Qprefix","Kprefix"]:
                mem(name,[[4*batch,4*batch+8]])
        mem("Q",addresses("Q",bq,valid_q))
        tsm(block*d*2)
        vec("fill",block*d+2*block)
        if sink:
            mem("Sink",[[head*2,head*2+2]])
        start=max(0,(bq-128)//block) if case=="sink128" else 0
        end=min(math.ceil(klens[batch]/block),x+1) if sink else math.ceil(klens[batch]/block)
        if sparse:
            offset=((batch*h+head)*4+x)*4
            mem("Mask",[[offset,offset+4]])
        selected = masks[batch,head,x] if sparse else range(start,end)
        for kk in selected:
            first=kk*block
            valid=min(block,klens[batch]-first)
            mem("K",addresses("K",first,valid))
            tsm(block*d*2)
            vec("fill",block*block)
            if sink or sparse or (packed and valid < block):
                vec("select",block*block)
            tsm(2*block*d*2)
            add("cube",dtype="float16",mnk=[block,block,d])
            # Source-level online softmax: max, rescale, exp2, sum, normalize.
            vec("fill",block)
            vec("max",block*(block-1))
            vec("max",block)
            vec("mul",2*block)
            vec("sub",block)
            vec("exp2",block)
            vec("mul",block*block+block)
            vec("sub",block*block)
            vec("exp2",block*block)
            vec("add",block*(block-1))
            vec("mul",block)
            vec("add",block)
            vec("cast",block*block,output_dtype="float16")
            vec("mul",block*d)
            mem("V",addresses("V",first,valid))
            tsm(2*block*d*2)
            add("cube",dtype="float16",mnk=[block,d,block])
        if sink:
            vec("mul",2*block)
            vec("sub",block)
            vec("exp2",block)
            vec("add",block)
        vec("div",block*d)
        vec("cast",block*d,output_dtype="float16")
        tsm(2*block*d*2)
        mem("O",addresses("O",bq,valid_q))
        alloc={k:dict(storage="global",bytes=v,slots=1,lane_stride=0) for k,v in counts.items()}
        views={k:dict(allocation=k,offset=0,dtype="uint8",shape=[v]) for k,v in counts.items()}
        reg=block*block*6+4*block*d+20*block
        doc=dict(schema="gtsim.region.v2", arch="ppu15",memory_model="effective-byte-hierarchy",
                 request_quantum_bytes=128,grid=[1,1,1],lanes=1,provenance=case+" manual TileLang reconstruction",
                 assumptions=["Source-level conservative serial CTA DAG; compiler reductions and layout shuffles are not calibrated.",
                              "FP16 score fragments and FP32 accumulators. Padded lanes cost full Cube work."],
                 cta=dict(warps=4 if block==64 else 8,register_bytes=reg,tsm_bytes=4*block*d*2,
                          source="tile source buffer estimates"),allocations=alloc,views=views,
                 templates=[dict(id="forward",view="O",chunks=1,execution="dag",operations=ops,
                                 evidence="Explicit QK, online softmax recurrence, PV, normalization, output")],
                 phases=[dict(id="main",window=1,iterations=1,boundary_reason="one query tile",
                              regions=[dict(id="forward",template="forward",reads=[k for k in counts if k!="O"],
                                            writes=["O"],depends=[])])])
        return Program(doc,profile)
    return ForwardGrid(grid,panel,tile,profile),dict(q=qlens,kv=klens,selected_blocks={str(k): v for k,v in masks.items()})


class ForwardGrid:
    def __init__(self,grid,panel,build,profile):
        self.profile=profile
        self.ctas=math.prod(grid)
        order=[coordinates(i,grid,panel) for i in range(self.ctas)]
        assert len(set(order))==self.ctas
        self.programs=[build(*pt) for pt in order]
        self.document=self.programs[0].document
        service=Counter()
        self.work=Counter()
        spans=[]
        for program in self.programs:
            s=program.summary()
            service.update(s["physical_service_cycles"])
            self.work.update(s["work"])
            spans.extend(program.document["templates"][0]["operations"][-1]["ranges"])
        pos=0
        for lo,hi in sorted(spans):
            if lo!=pos or hi<=lo:
                raise ValueError("output coverage or overlap")
            pos=hi
        assert pos==self.document["allocations"]["O"]["bytes"]
        self.total=dict(regions=self.ctas,physical_service_cycles=service)

    def summary(self):
        return self.total

    def program_for(self,i):
        return self.programs[i]

    def address_coordinates(self,i,program):
        return (0,0,0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",choices=["gqa","sink","sink128","varlen","sparse1","sparse2"])
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for panel in [0,8]:
        grid,fixture=build(args.case,Profile(default_profile(),model="basic"),panel)
        report=Simulator(grid).run()
        report.update(work=grid.work,ctas=grid.ctas,fixture=fixture)
        (args.out/f"panel-{panel}.json").write_text(json.dumps(report))
        print(args.case,panel,report["microseconds"],flush=True)
