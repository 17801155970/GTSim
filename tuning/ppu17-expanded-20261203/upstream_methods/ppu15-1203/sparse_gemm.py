"""Source-level region reconstruction of examples/blocksparse_gemm/example_blocksparse_gemm.py."""
from collections import Counter
from pathlib import Path
import argparse
import json
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_region_model import Program, Profile, default_profile
from gtsim_region_runtime import Simulator
from gtsim_templates import coordinates

M = N = K = 1024
BM = BN = 128
BK = 32


def rows(first, height, width, stride):
    return [[2*(first+i*stride), 2*(first+i*stride+width)] for i in range(height)]


def block(x, y, mask, profile):
    allocations = {a: dict(storage="global", bytes=n, slots=1, lane_stride=0)
                   for a, n in (("A", M*K*2), ("B", K*N*2), ("C", M*N*2), ("Mask", 2048))}
    allocations["reg"] = dict(storage="register", bytes=BM*BN*4, slots=1, lane_stride=0)
    ops = []

    def add(kind, **args):
        name = f"op{len(ops)}"
        ops.append(dict(id=name, kind=kind, depends=[ops[-1]["id"]] if ops else [], **args))

    def memory(a, ranges, access="read"):
        add("memory", allocation=a, ranges=ranges, access=access, shift=[0]*5,
            path="kvd", request_bytes=128, repeat=1)

    add("vector", op="fill", dtype="float32", elements=BM*BN)
    for k, active in enumerate(mask):
        offset=(y*8+x)*32+k
        memory("Mask", [[offset, offset+1]])
        if active:
            memory("A", rows(y*BM*K+k*BK, BM, BK, K))
            add("port", port="TSM", bytes=BM*BK*2)
            memory("B", rows(k*BK*N+x*BN, BK, BN, N))
            add("port", port="TSM", bytes=BK*BN*2)
            add("port", port="TSM", bytes=(BM+BN)*BK*2)
            add("cube", dtype="float16", mnk=[BM, BN, BK])
    add("vector", op="cast", dtype="float32", output_dtype="float16", elements=BM*BN)
    add("port", port="TSM", bytes=BM*BN*2)
    add("port", port="TSM", bytes=BM*BN*2)
    memory("C", rows(y*BM*N+x*BN, BM, BN, N), "write")
    doc = dict(schema="gtsim.region.v2", arch="ppu15", memory_model="effective-byte-hierarchy",
               request_quantum_bytes=128, provenance="TileLang block sparse GEMM, concrete mask",
               assumptions=["Conservative sequential tile DAG; each mask read is a single logical bool.",
                            "Register and shared footprints derive from source tiles; no compiler spill model."],
               grid=[1,1,1], lanes=1, cta=dict(warps=4, register_bytes=BM*BN*4,
                   tsm_bytes=2*(BM*BK+BK*BN+BM*BN), source="source-level tile buffers"),
               allocations=allocations, views={"acc":dict(allocation="reg",offset=0,shape=[BM,BN],dtype="float32")},
               templates=[dict(id="tile",view="acc",chunks=1,execution="dag",operations=ops,
                               evidence="Retain active K blocks in source order")],
               phases=[dict(id="kernel",iterations=1,window=1,boundary_reason="one output block",
                            regions=[dict(id="tile",template="tile",reads=[],writes=["acc"],depends=[])])])
    for name in ("A", "B", "C", "Mask"):
        doc["views"][name] = dict(allocation=name, offset=0, dtype="uint8",
                                  shape=[allocations[name]["bytes"]])
    region = doc["phases"][0]["regions"][0]
    region["reads"] = ["A", "B", "Mask"]
    region["writes"].append("C")
    return Program(doc, profile)


class Grid:
    def __init__(self, programs, panel):
        self.profile = programs[0].profile
        self.document = programs[0].document
        self.ctas = len(programs)
        order = [coordinates(i,[8,8,1],panel)[:2] for i in range(64)]
        assert len(set(order)) == 64
        self.programs = [programs[y*8+x] for x,y in order]
        service = Counter()
        for program in programs:
            service.update(program.summary()["physical_service_cycles"])
        self.total = dict(regions=64,physical_service_cycles=service)

    def program_for(self, i):
        return self.programs[i]

    def address_coordinates(self, i, program):
        return (0,0,0)

    def summary(self):
        return self.total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rng=random.Random(42)
    mask=np.array([rng.random()>0.5 for _ in range(2048)]).reshape(8,8,32)
    (args.out/"mask.json").write_text(json.dumps(mask.tolist()))
    # Exact integer-valued FP16 fixture lets the two accumulation routes compare bitwise.
    rng=np.random.default_rng(42)
    a=rng.integers(-2,3,(M,K)).astype("float32")
    b=rng.integers(-2,3,(K,N)).astype("float32")
    ref=np.empty((M,N),dtype="float16")
    out=np.empty_like(ref)
    profile=Profile(default_profile(),model="basic")
    programs=[]
    for y in range(8):
        for x in range(8):
            active=mask[y,x]
            aa=a[y*BM:(y+1)*BM]
            bb=b[:,x*BN:(x+1)*BN]
            sl=np.s_[y*BM:(y+1)*BM,x*BN:(x+1)*BN]
            ref[sl]=(aa*np.repeat(active,BK)) @ bb
            program=block(x,y,active,profile)
            # Evaluate the A/B address ranges actually issued by the region.
            acc=np.zeros((BM,BN),dtype="float32")
            for op in program.document["templates"][0]["operations"]:
                if op.get("allocation") in ("A","B"):
                    arr=a if op["allocation"]=="A" else b
                    tile=np.concatenate([arr.ravel()[lo//2:hi//2] for lo,hi in op["ranges"]])
                    if op["allocation"]=="A":
                        at=tile.reshape(BM,BK)
                    else:
                        acc+=at @ tile.reshape(BK,BN)
            out[sl]=acc
            programs.append(program)
    np.testing.assert_array_equal(out,ref)
    for panel in (0,4,8):
        r=Simulator(Grid(programs,panel)).run()
        (args.out/f"panel-{panel}.json").write_text(json.dumps(r))
        print(panel,r["microseconds"],flush=True)


if __name__=="__main__":
    main()
