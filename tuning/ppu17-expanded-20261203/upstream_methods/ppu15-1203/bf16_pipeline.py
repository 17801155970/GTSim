"""Overlap B tile fetch with prior Cube work using two real staging slots."""
import argparse
import copy
import json
from pathlib import Path
from bf16 import document
from sparse_gemm import Program, Profile, Simulator, default_profile


def pipeline(bn,bk):
    doc=document(bn,bk)
    tilebytes=(16+bn)*bk*2
    doc["cta"]["tsm_bytes"]=2*tilebytes
    doc["cta"]["source"]="two alternating TSM slots"
    templ=doc["templates"].pop(1)
    phase=doc["phases"][1]
    phase["window"]=2
    phase["iterations"]//=2
    phase["regions"]=[]
    def dep(name,distance,view):
        edge=dict(region=name,distance=distance,lanes="same",view=view,event="complete",reason="producer or slot reuse")
        if distance:
            edge["initial"]="ready"
        return edge
    for slot in (0,1):
        stage=f"stage{slot}"
        doc["allocations"][stage]=dict(storage="tsm",bytes=tilebytes,slots=1,lane_stride=0)
        doc["views"][stage]=dict(allocation=stage,offset=0,shape=[tilebytes],dtype="uint8")
        load_ops=copy.deepcopy(templ["operations"][:3])
        math_ops=copy.deepcopy(templ["operations"][3:])
        math_ops[0]["depends"]=[]
        read_views=[]
        for op in load_ops[:2]:
            a=op["allocation"]
            v=copy.deepcopy(doc["views"][a])
            delta=v["shift"][3]
            v["ranges"]=[[lo+slot*delta,hi+slot*delta] for lo,hi in v["ranges"]]
            v["shift"][3]*=2
            doc["views"][a+str(slot)]=v
            op.update(ranges=v["ranges"],shift=v["shift"])
            read_views.append(a+str(slot))
        load,compute=f"load{slot}",f"compute{slot}"
        doc["templates"].extend([
            dict(id=load,view=stage,chunks=1,execution="dag",operations=load_ops,
                 evidence="A/B fetch then TSM delivery into explicit slot"),
            dict(id=compute,view="acc",chunks=1,execution="dag",operations=math_ops,
                 evidence="TSM read then Cube update to FP32 accumulator")])
        phase["regions"].extend([
            dict(id=load,template=load,reads=read_views,writes=[stage],depends=[dep(compute,1,stage)]),
            dict(id=compute,template=compute,reads=[stage,"acc"],writes=["acc"],
                 depends=[dep(load,0,stage),dep(f"compute{1-slot}",1-slot,"acc")])])
    return doc


def audit_staging(doc, bn=256, bk=128):
    """Prove both slots cover every K interval in order for every A/B tile."""
    phase=doc["phases"][1]
    for allocation in ("A","B"):
        for slot in (0,1):
            stage=next(t for t in doc["templates"] if t["id"]==f"load{slot}")
            op=next(o for o in stage["operations"] if o.get("allocation")==allocation)
            dx,dy,dz,di,dl=op["shift"]
            assert (dy,dz,dl)==(0,0,0)
            for pair in range(phase["iterations"]):
                kk=(2*pair+slot)*bk
                offsets=[(lo+di*pair,hi+di*pair) for lo,hi in op["ranges"]]
                rows=range(bn) if allocation=="B" else range(1)
                expected=[(2*(row*7168+kk),2*(row*7168+kk+bk)) for row in rows]
                assert offsets==expected
                assert dx==(2*bn*7168 if allocation=="B" else 0)
    assert phase["iterations"]*2*bk==7168
    assert doc["grid"][0]*bn==49152
    assert doc["cta"]["tsm_bytes"]==2*(16+bn)*bk*2


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    doc=pipeline(256,128)
    audit_staging(doc)
    (args.output/"double.region.json").write_text(json.dumps(doc))
    prof=Profile(default_profile(),model="basic")
    base=Program(document(256,128),prof).summary()
    prog=Program(doc,prof)
    assert base["work"]==prog.summary()["work"]
    r=Simulator(prog).run()
    r.update(ctas=prog.ctas,work=prog.summary()["work"])
    (args.output/"double.json").write_text(json.dumps(r))
    print(r["microseconds"])
