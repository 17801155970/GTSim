"""CPU numerical witnesses for retiling, separate from full-domain DSL auditing."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np


def bf16(x):
    u=np.ascontiguousarray(x,dtype=np.float32).view(np.uint32)
    return ((u+32767+((u>>16)&1))&np.uint32(0xffff0000)).view(np.float32)


def gemm(spec,bn):
    s=spec['shapes'];m,n,k=s['M'],s['N'],s['K'];group=spec['options']['group']
    assert group==32 and k%group==0 and n%bn==0
    rows=sorted({0,m//2,m-1});rng=np.random.default_rng(820)
    ref=np.zeros((len(rows),n),np.float32);actual=ref.copy()
    a=rng.integers(-2,3,(len(rows),k)).astype(np.float32)
    sa=np.exp2(rng.integers(-3,4,(len(rows),k//32))).astype(np.float32)
    fp4=spec['family']=='fp4_gemm_kernel'
    for j in range(k//32):
        if fp4:
            codes=rng.integers(0,16,(n,32),dtype=np.uint8)
            packed=codes[:,0::2] | (codes[:,1::2]<<4)
            unpacked=np.empty_like(codes);unpacked[:,0::2]=packed&15;unpacked[:,1::2]=packed>>4
            np.testing.assert_array_equal(unpacked,codes)
            table=np.array([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],np.float32)
            b=table[unpacked]
        else:b=rng.integers(-2,3,(n,32)).astype(np.float32)
        scales=np.exp2(rng.integers(-3,4,n if fp4 else n//32)).astype(np.float32)
        sb=scales if fp4 else np.repeat(scales,32)
        left=a[:,j*32:(j+1)*32]
        ref+=(left@b.T)*sa[:,j,None]*sb[None,:]
        for start in range(0,n,bn):
            actual[:,start:start+bn]+=(left@b[start:start+bn].T)*sa[:,j,None]*sb[None,start:start+bn]
    np.testing.assert_array_equal(bf16(actual),bf16(ref))
    return dict(seed=820,numeric_status='passed',sampled_m_rows=rows,all_n_columns=n,all_k_groups=k//32,
        compared_outputs=ref.size,mismatches=0,comparison='exact BF16 after source-ordered FP32 scaled partials',
        scope='Representative M rows including boundaries, all N columns and K groups; full M address coverage checked separately; bounded exactly representable inputs')


def attention(spec,inputs,heads):
    s=spec['shapes'];b,m,n,h,d,topk=(s[k] for k in ('b','m','n','h','d','topk'))
    assert h%heads==0
    ids=np.asarray(inputs['topk_idxs'],dtype=np.int64).reshape(b,m,topk)
    rng=np.random.default_rng(471);queries=sorted({0,min(1,m-1),m//2,m-1})
    # Include an adversarial duplicate/invalid routing row independently of the actual bindings.
    adversarial=np.array([n-1,0,n-1,-1,2,-1]+[-1]*(topk-6),np.int64)
    count=0;routes=0
    def execute(q,sink,kv,index):
        maximum=np.full(len(q),-1e30,np.float32);z=np.zeros(len(q),np.float32);out=np.zeros_like(q)
        for start in range(0,len(index),64):
            ix=np.full(64,-1,np.int64);ix[:len(index[start:start+64])]=index[start:start+64]
            v=kv[np.maximum(ix,0)].copy();v[ix<0]=0
            scores=np.einsum('hd,kd->hk',q,v,optimize=False)*np.float32(d**-.5)
            scores[:,ix<0]=-np.inf;next_max=np.maximum(maximum,scores.max(axis=1))
            alpha=np.exp(maximum-next_max);p=np.exp(scores-next_max[:,None])
            z=z*alpha+p.sum(axis=1)
            out=out*alpha[:,None]+np.einsum('hk,kd->hd',bf16(p),v,optimize=False)
            maximum=next_max
        return bf16(out/(z+np.exp(sink-maximum))[:,None])
    for batch in range(b):
        kv=bf16(rng.standard_normal((n,d),dtype=np.float32))
        for index in [ids[batch,q] for q in queries]+[adversarial,np.full(topk,-1,np.int64)]:
            q=bf16(rng.standard_normal((h,d),dtype=np.float32));sink=rng.standard_normal(h,dtype=np.float32)
            ref=execute(q,sink,kv,index)
            actual=np.concatenate([execute(q[i:i+heads],sink[i:i+heads],kv,index) for i in range(0,h,heads)])
            np.testing.assert_array_equal(actual,ref);count+=ref.size
            # Address-tagged returns can arrive in any order; preserve duplicate logical slots.
            for start in range(0,topk,64):
                ix=index[start:start+64];entries=[(j,int(key)) for j,key in enumerate(ix) if key>=0]
                order=rng.permutation(len(entries));dst=np.zeros((len(ix),d),np.float32)
                for e in order:
                    slot,key=entries[e];dst[slot]=kv[key]
                target=kv[np.maximum(ix,0)].copy();target[ix<0]=0
                np.testing.assert_array_equal(dst,target);routes+=len(entries)
    return dict(seed=471,numeric_status='passed',query_samples=queries,batches=b,heads=h,d=d,
        compared_outputs=count,mismatches=0,gather_return_rows_checked=routes,
        comparison='exact BF16; preserve online max/sum, 64-key order and BF16 probability conversion',
        scope='Boundary/middle queries for every batch plus duplicate/invalid and all-invalid indices; all queries receive full-domain DSL address checks')
