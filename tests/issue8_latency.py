"""Calibrate issue-to-dependent-issue, without equating latency with throughput."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "scripts"))
from gtsim_tilelang import Node, serialize


def main(sim, output=None):
    report = {}
    with tempfile.TemporaryDirectory() as folder:
        folder=Path(folder)
        def run(name,nodes,shared=4096):
            path=folder/(name+".tsv")
            result=subprocess.run([sim,"--timeline",str(path)],input=serialize((1,2,shared),nodes),
                                  text=True,capture_output=True,timeout=30)
            assert result.returncode==0,result.stderr
            with path.open() as stream: rows=list(csv.DictReader(stream,delimiter="\t"))
            if output:
                out=Path(output); out.mkdir(parents=True,exist_ok=True)
                (out/path.name).write_text(path.read_text())
                (out/(name+".log")).write_text(result.stdout)
            report[name]=[{k:r[k] for k in ("issue","end","operands_read","fu_service_cycles","tail","cost_source")} for r in rows]
            return rows,result.stdout

        def chain(op,dtype="float32",matrix=False):
            return [Node(op,0,0,dtype=dtype,tile=(0,0,16,16,0) if matrix else (0,0,1,32,0),
                         matrix_shape=(16,16,16) if matrix else (),
                         deps={("D",i-1)} if i else set()) for i in range(16)]
        for op,target in (("fma",4),("mma",10),("shuffle_xor",6)):
            nodes=chain(op,matrix=op=="mma")
            rows,_=run(op,nodes)
            assert all(int(b["issue"])-int(a["issue"])==target for a,b in zip(rows,rows[1:])),rows
            for node in nodes: node.deps=set()
            independent,_=run(op+"_independent",nodes)
            assert max(int(r["issue"]) for r in independent)<int(rows[-1]["issue"])
            service=sum(float(r["fu_service_cycles"]) for r in independent)
            assert service== (4 if op=="fma" else 16), service
        # A logical K recurrence and separate encoded fragments use the same wake rule.
        nodes=chain("mma",matrix=True)[:2]
        rows,_=run("encoded_k",nodes)
        logical=Node("matrix_tile",0,0,dtype="float32",tile=(0,0,16,16,0),
                     matrix_shape=(16,16,32),logical_matrix=True)
        grouped,_=run("logical_k",[logical])
        assert grouped[0]["end"]==rows[-1]["end"]
        for op in ("shared_load","vector_load"):
            # Repeat one address. For global loads, discard cold fill and verify KVD hits.
            nodes=[Node(op,0,0,dtype="float32",tile=(0,0,1,1,0),
                        deps={("D",i-1)} if i else set()) for i in range(16)]
            rows,log=run(op,nodes)
            gaps=[int(b["issue"])-int(a["issue"]) for a,b in zip(rows[1:],rows[2:])]
            assert len(set(gaps))==1
            report[op+"_steady_interval"]=gaps[0]
            if op=="vector_load":
                assert "KVD cache 0 request/hit/downstream bytes: 64/60/4" in log,log
        # Sync consumes its release latency once after all incoming dependencies.
        for late in (False,True):
            a=Node("add",0,0,dtype="float32",tile=(0,0,1,32,0))
            b=Node("exp" if late else "add",0,1,dtype="float32",tile=(0,0,1,128 if late else 32,0))
            barrier=Node("sync",0,0,deps={("D",0),("D",1)})
            consumer=Node("add",0,0,dtype="float32",tile=(0,0,1,32,0),deps={("D",2)})
            rows,_=run("barrier_"+str(late),[a,b,barrier,consumer])
            assert int(rows[2]["issue"])==max(int(r["end"]) for r in rows[:2])+1
            assert int(rows[2]["end"])-int(rows[2]["issue"])==1
            assert int(rows[3]["issue"])==int(rows[2]["end"])+1
    if output: (Path(output)/"summary.json").write_text(json.dumps(report,indent=2))
    print("dependency intervals FMA/MMA/SHFL: 4/10/6; TSM/global-hot:",
          report["shared_load_steady_interval"],report["vector_load_steady_interval"])

if __name__=="__main__": main(*sys.argv[1:])
