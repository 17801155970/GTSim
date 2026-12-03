"""Check full-domain backward tile math, physical dQ ranges and grouped dK/dV placement."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np

from backward import tile
from sparse_gemm import Profile, default_profile


def validate(case):
    sink="sink" in case
    grouped=case.startswith("gqa")
    split=grouped and not sink
    bshd=split or case.endswith("bshd")
    packed="varlen" in case
    h,hk,s,d,dv=(32,2,256,192,128) if split else ((8,4,512,64,64) if grouped
        else (32,32,512,128,128) if sink else (16,16,512,64,64))
    bm,bn=(128,32) if sink or split else (64,64)
    g=h//hk
    rng=np.random.default_rng(42)
    def values(heads,dim):
        return rng.normal(0,0.2,(heads,s,dim)).astype("float16").astype("float32")
    q,k,v,do=values(h,d),values(hk,d),values(hk,dv),values(h,dv)
    sinks=rng.normal(0,0.2,h).astype("float32")
    dq,dk,dval=np.zeros_like(q),np.zeros_like(k),np.zeros_like(v)
    outputs={"dQ":np.zeros(q.size,np.float32),"dK":np.zeros(k.size*(g if split else 1),np.float32),
             "dV":np.zeros(v.size*(g if split else 1),np.float32)}
    prof=Profile(default_profile(),model="basic")
    factor=np.float32(d**-0.5)
    def flush(name,ranges,values,mode):
        off=0
        unit=4 if name=="dQ" or (grouped and sink) else 2
        flat=values.ravel().astype("float16").astype("float32") if unit==2 else values.ravel()
        for lo,hi in ranges:
            target=outputs[name][lo//unit:hi//unit]
            if mode=="atomic_add":
                target+=flat[off:off+len(target)]
            else:
                target[:]=flat[off:off+len(target)]
            off+=len(target)
        assert off==flat.size
    for head in range(h):
        kh=head//g
        score=q[head]@k[kh].T*factor
        if sink:
            ii,jj=np.arange(s)[:,None],np.arange(s)[None,:]
            mask=jj<=ii
            if "window" in case:
                mask&=ii<jj+128
            score=np.where(mask,score,-np.inf)
        high=score.max(axis=1,keepdims=True)
        ex=np.exp(score-high)
        den=ex.sum(axis=1,keepdims=True)+(np.exp(sinks[head]-high) if sink else 0)
        lse=np.log(den)+high
        p=ex/den
        delta=(do[head]*(p@v[kh])).sum(axis=1)
        ds=p*((do[head]@v[kh].T)-delta[:,None])*factor
        dq[head]=ds@k[kh]
        dk[kh]+=ds.T@q[head]
        dval[kh]+=p.T@do[head]
        for k0 in range(0,s,bm):
            prog=tile(case,head,k0,True,prof)
            ops=prog.document["templates"][0]["operations"]
            writes=defaultdict(list)
            for op in ops:
                if op.get("access") in ("atomic_add","write"):
                    writes[op["allocation"]].append(op)
            ks=slice(k0,k0+bm)
            kd=np.zeros((bm,d),np.float32)
            vd=np.zeros((bm,dv),np.float32)
            start=k0 if sink else 0
            end=min(s,k0+bm+128) if "window" in case else s
            for idx,q0 in enumerate(range(start,end,bn)):
                qs=slice(q0,q0+bn)
                prod=q[head,qs]@k[kh,ks].T*factor
                pt=np.exp(prod-lse[qs])
                if sink:
                    pt*=mask[qs,ks]
                dt=pt*((do[head,qs]@v[kh,ks].T)-delta[qs,None])*factor
                pt=pt.astype("float16").astype("float32")
                dt=dt.astype("float16").astype("float32")
                val=dt@k[kh,ks]
                if not packed:
                    # dQ layout permutes inner 8x8 values. The interval union
                    # in the DSL charges these bytes; encode contents before atomic_add.
                    val=val.reshape(bn//8,8,d//8,4,2).transpose(0,2,4,1,3).copy()
                op=writes["dQ"][idx]
                flush("dQ",op["ranges"],val,op["access"])
                kd+=dt.T@q[head,qs]
                vd+=pt.T@do[head,qs]
            for name,value in (("dK",kd),("dV",vd)):
                op=writes[name][0]
                flush(name,op["ranges"],value,op["access"])
    if packed:
        gotq=outputs["dQ"].reshape(h,s,d)
    else:
        shape=(s//8,h,d//8,2,8,4) if bshd else (h,s//8,d//8,2,8,4)
        arr=outputs["dQ"].reshape(shape)
        if bshd:
            arr=arr.swapaxes(0,1)
        gotq=arr.transpose(0,1,4,2,5,3).reshape(h,s,d)
    results={}
    for name,reference,dim in (("dQ",dq,d),("dK",dk,d),("dV",dval,dv)):
        if name=="dQ":
            got=gotq
        elif bshd:
            got=outputs[name].reshape(-1,s,hk,dim).sum(axis=0).transpose(1,0,2)
        else:
            got=outputs[name].reshape(hk,s,dim)
        np.testing.assert_allclose(got,reference,rtol=.008,atol=.0008)
        results[name]=dict(elements=got.size,max_abs=float(np.abs(got-reference).max()))
    return results


if __name__=="__main__":
    cases=["gqa_sink","gqa_sink_window","mha_sink","mha_sink_window","gqa","gqa_varlen","mha_bhsd","mha_bshd"]
    output={}
    for case in cases:
        output[case]=validate(case)
        print(case,output[case],flush=True)
    Path(sys.argv[1]).write_text(json.dumps(output,indent=2))
