"""Compare the numerical tile recurrence on actual modeled ranges with dense masked attention."""
import argparse
import json
from pathlib import Path
import numpy as np
from attention_forward import build
from sparse_gemm import Profile, default_profile


def validate(case):
    grid,fixture=build(case,Profile(default_profile(),model="basic"),8)
    rng=np.random.default_rng(42)
    alloc=grid.document["allocations"]
    arrays={k:rng.normal(0,0.25,v["bytes"]//2).astype("float16") for k,v in alloc.items()
            if k in ("Q","K","V","Sink")}
    qlens,klens=fixture["q"],fixture["kv"]
    sink=case.startswith("sink")
    sparse=case.startswith("sparse")
    packed=case=="varlen"
    heads=2 if case=="sparse1" else 1 if case=="sparse2" else 16 if (packed or case=="gqa") else 32
    dim=64 if sparse or packed else 128
    hk=1 if case=="gqa" else heads
    expected=np.empty(alloc["O"]["bytes"]//2,dtype=np.float16)
    actual=np.empty_like(expected)
    block=64 if sparse or case=="gqa" else 128
    def tensor(name,b,h,ln,hcount):
        prefix=sum(ln[:b])*hcount*dim
        data=arrays[name][prefix:prefix+ln[b]*hcount*dim]
        if sink or sparse:
            return data.reshape(hcount,ln[b],dim)[h].astype("float32")
        return data.reshape(ln[b],hcount,dim)[:,h].astype("float32")
    for b,nq in enumerate(qlens):
        for h in range(heads):
            q=tensor("Q",b,h,qlens,heads)
            k=tensor("K",b,h//(heads//hk),klens,hk)
            v=tensor("V",b,h//(heads//hk),klens,hk)
            scores=(q@k.T)/np.float32(np.sqrt(dim))
            ii=np.arange(nq)[:,None]+klens[b]-nq
            jj=np.arange(klens[b])[None,:]
            if sink or sparse:
                scores=np.where(ii>=jj,scores,-np.inf)
            if case=="sink128":
                scores=np.where(ii<jj+128,scores,-np.inf)
            if sparse:
                for row in range(nq//block):
                    allowed=fixture["selected_blocks"][str((b,h,row))]
                    scores[row*block:(row+1)*block,~np.isin(jj[0]//block,allowed)]=-np.inf
            high=scores.max(axis=1,keepdims=True)
            e=np.exp(scores-high)
            norm=e.sum(axis=1,keepdims=True)
            if sink:
                norm+=np.exp(np.float32(arrays["Sink"][h])-high)
            ref=(e/norm)@v
            ls=sum(qlens[:b])*heads*dim
            region=expected[ls:ls+nq*heads*dim]
            if sink or sparse:
                region.reshape(heads,nq,dim)[h]=ref
            else:
                region.reshape(nq,heads,dim)[:,h]=ref
    def gather(op):
        data=arrays[op["allocation"]]
        return np.concatenate([data[lo//2:hi//2] for lo,hi in op["ranges"]]).astype("float32")
    for p in grid.programs:
        mem=[o for o in p.document["templates"][0]["operations"] if o["kind"]=="memory"]
        qop=next(o for o in mem if o["allocation"]=="Q")
        q=gather(qop).reshape(-1,dim)
        head_count=heads
        element=qop["ranges"][0][0]//(2*dim)
        if sink or sparse:
            length=qlens[0]
            b=element//(length*heads)
            h=(element//length)%heads
            q0=element%length
        else:
            h=element%heads
            token=element//heads
            b=int(np.searchsorted(np.cumsum(qlens),token,side="right"))
            q0=token-sum(qlens[:b])
        maxv=np.full(len(q),-np.inf,np.float32)
        norm=np.zeros(len(q),np.float32)
        acc=np.zeros_like(q)
        ks=[o for o in mem if o["allocation"]=="K"]
        vs=[o for o in mem if o["allocation"]=="V"]
        for kop,vop in zip(ks,vs):
            k=gather(kop).reshape(-1,dim)
            v=gather(vop).reshape(-1,dim)
            scores=q@k.T/np.float32(np.sqrt(dim))
            if sink or sparse:
                k0=kop["ranges"][0][0]//(2*dim)%klens[b]
                ii=q0+np.arange(len(q))[:,None]+klens[b]-qlens[b]
                jj=k0+np.arange(len(k))[None,:]
                mask=jj<=ii
                if case=="sink128":
                    mask &= ii<jj+128
                scores=np.where(mask,scores,-np.inf)
            mh=np.maximum(maxv,scores.max(axis=1))
            # Fully masked rows of a leading tile contribute zero.
            safe=np.where(np.isfinite(mh),mh,0)
            a=np.exp(maxv-safe)
            e=np.exp(scores-safe[:,None])
            norm=norm*a+e.sum(axis=1)
            acc=acc*a[:,None]+e.astype("float16").astype("float32")@v
            maxv=mh
        if sink:
            norm+=np.exp(np.float32(arrays["Sink"][h])-maxv)
        flat=(acc/norm[:,None]).astype("float16").ravel()
        offset=0
        for lo,hi in mem[-1]["ranges"]:
            n=(hi-lo)//2
            actual[lo//2:hi//2]=flat[offset:offset+n]
            offset+=n
        assert offset==flat.size
    np.testing.assert_allclose(actual,expected,rtol=0.005,atol=0.0005)
    return dict(elements=actual.size,max_abs_error=float(np.abs(actual.astype("float32")-expected).max()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    results={c:validate(c) for c in ("gqa","sink","sink128","varlen","sparse1","sparse2")}
    args.out.write_text(json.dumps(results,indent=2))
    print(results)
