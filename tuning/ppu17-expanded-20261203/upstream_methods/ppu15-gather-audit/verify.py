"""Bind address-tagged byte responses in the archived region to logical score columns."""
from collections import defaultdict, deque
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
WIDTH,D=64,512
ROW_BYTES=2*D

def route(indices, reads):
    """Assign the nth request for a repeated row to its nth active logical slot."""
    slots=defaultdict(deque)
    for j,key in enumerate(indices):
        if key!=-1:
            assert 0<=key<1024
            slots[key].append(j)
    result=[]
    for op in reads:
        assert op["access"]=="read" and not any(op.get("shift",[]))
        for lo,hi in op["ranges"]:
            assert lo%ROW_BYTES==0 and hi-lo==ROW_BYTES
            key=lo//ROW_BYTES
            assert slots[key],("unexpected read",op["id"],key)
            result.append(dict(op=op["id"],lo=lo,hi=hi,slot=slots[key].popleft()))
    assert not any(slots.values()),"missing read"
    return result

def unpack(indices, mapping, memory, rng, fragment):
    # No assumption about response arrival order. Op ID and source address are explicit.
    lookup={(r["op"],r["lo"]):r["slot"] for r in mapping}
    events=[(r["op"],r["lo"]+off,min(fragment,ROW_BYTES-off))
            for r in mapping for off in range(0,ROW_BYTES,fragment)]
    rng.shuffle(events)
    dst=np.zeros((WIDTH,ROW_BYTES),np.uint8)
    written=np.zeros_like(dst,bool)
    for op,addr,size in events:
        base=addr//ROW_BYTES*ROW_BYTES
        slot=lookup[op,base]
        span=slice(addr-base,addr-base+size)
        assert not written[slot,span].any()
        dst[slot,span]=memory[addr:addr+size]
        written[slot,span]=True
    active=np.zeros(WIDTH,bool)
    active[:len(indices)]=np.asarray(indices)!=-1
    assert np.all(written==active[:,None])
    return dst,active

def round_bf(x):
    bits=np.ascontiguousarray(x,dtype=np.float32).view(np.uint32)
    return ((bits+32767+((bits>>16)&1))>>16).astype(np.uint16)

def expand(x):
    return (x.astype(np.uint32)<<16).view(np.float32)

def attention(q,sink,blocks):
    m=np.full(len(q),-1e30,np.float32)
    z=np.zeros(len(q),np.float32)
    out=np.zeros_like(q)
    scores=[]
    for v,active in blocks:
        score=np.einsum("hd,kd->hk",q,v,optimize=False)*np.float32(D**-.5)
        score[:,~active]=-np.inf
        scores.append(score)
        new=np.maximum(m,score.max(axis=1))
        alpha=np.exp(m-new)
        p=np.exp(score-new[:,None])
        z=z*alpha+p.sum(axis=1)
        out=out*alpha[:,None]+np.einsum("hk,kd->hd",expand(round_bf(p)),v,optimize=False)
        m=new
    return scores,round_bf(out/(z+np.exp(sink-m))[:,None])

def verify(name,indices,kv,q,sink,rng):
    path=ROOT/"tuning/ppu15-vector-pack"/(name+".heads.region.json.gz")
    raw=path.read_bytes()
    doc=json.loads(gzip.decompress(raw))
    blocks=[]
    for op in doc["templates"][0]["operations"]:
        if op.get("allocation")=="Idx":
            start=len(blocks)*WIDTH
            assert op["ranges"]==[[start*4,min(start+WIDTH,len(indices))*4]]
            blocks.append([])
        if op.get("allocation")=="KV":blocks[-1].append(op)
    assert len(blocks)==(len(indices)+WIDTH-1)//WIDTH
    memory=kv.view(np.uint8).reshape(-1)
    src=[];candidate=[];routes=[]
    zeros=duplicates=padded=linear_bad=0
    for i,reads in enumerate(blocks):
        idx=indices[i*WIDTH:(i+1)*WIDTH]
        mapping=route(idx,reads)
        routes.append(mapping)
        active=np.zeros(WIDTH,bool);active[:len(idx)]=np.array(idx)!=-1
        ref=np.zeros((WIDTH,D),np.uint16)
        for j,key in enumerate(idx):
            if key!=-1:ref[j]=kv[key]
        for fragment in (128,237):
            dst,mask=unpack(idx,mapping,memory,rng,fragment)
            np.testing.assert_array_equal(dst.view(np.uint16),ref)
            np.testing.assert_array_equal(mask,active)
        # Deliberately omit the inverse permutation but retain the valid-slot mask.
        wrong=np.zeros_like(ref)
        wrong[active]=kv[[r["lo"]//ROW_BYTES for r in mapping]]
        linear_bad+=int(np.any(wrong!=ref,axis=1).sum())
        zeros+=idx.count(-1);padded+=WIDTH-len(idx)
        duplicates+=len(mapping)-len({r["lo"] for r in mapping})
        src.append((expand(ref),active));candidate.append((expand(dst.view(np.uint16)),mask))
    assert linear_bad>0
    scores,out=attention(q,sink,src)
    h=64//doc["grid"][0]
    pieces=[attention(q[i:i+h],sink[i:i+h],candidate) for i in range(0,64,h)]
    for i,s in enumerate(scores):
        np.testing.assert_array_equal(np.concatenate([p[0][i] for p in pieces]).view(np.uint32),s.view(np.uint32))
    np.testing.assert_array_equal(np.concatenate([p[1] for p in pieces]),out)
    return dict(case=name,region_sha256=hashlib.sha256(raw).hexdigest(),index_sha256=hashlib.sha256(np.asarray(indices,dtype="<i4").tobytes()).hexdigest(),
                blocks=len(blocks),duplicate_reads=duplicates,masked_indices=zeros,padding=padded,wrong_slots_without_route=linear_bad,
                score_values=sum(s.size for s in scores),bf16_outputs=out.size,output_mismatches=0,routes=routes)

def main():
    seed=12791
    rng=np.random.default_rng(seed)
    kv=round_bf(rng.standard_normal((1024,D),dtype=np.float32))
    q=expand(round_bf(rng.standard_normal((64,D),dtype=np.float32)))
    sink=rng.standard_normal(64,dtype=np.float32)
    inputs=json.loads((ROOT/"tests/data/tile_bundles/coverage/inputs.json").read_bytes())
    results=[]
    for name in ("sparse_window","sparse_dynamic","sparse_compressed"):
        r=verify(name,inputs[name]["topk_idxs"],kv,q,sink,rng)
        routes=r.pop("routes")
        (HERE/(name+".routes.json")).write_text(json.dumps(dict(region_sha256=r["region_sha256"],input_sha256=r["index_sha256"],blocks=routes),separators=(",",":")))
        results.append(r)
    (HERE/"results.json").write_text(json.dumps(dict(seed=seed,fragment_bytes=[128,237],cases=results),indent=2))
    print(json.dumps(results,indent=2))

if __name__=="__main__":main()
