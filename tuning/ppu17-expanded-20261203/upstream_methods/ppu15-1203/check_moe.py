"""Compare full routed buffers from reconstructed M tiles with an independent expert-wise NumPy reference."""
from pathlib import Path
import json
import numpy as np


def main():
    bindings=json.loads(Path(__file__).with_name("moe-bindings.json").read_bytes())
    rng=np.random.default_rng(42)
    # Small integer values keep dot-products exactly representable in FP32;
    # the SiLU path and FP16 intermediate/output rounding still execute normally.
    def matrix(shape):
        return (rng.integers(-2,3,shape,dtype=np.int8).astype(np.float32)/8)
    x=matrix((4096,1024))
    gate=matrix((8,256,1024))
    up=matrix((8,256,1024))
    down=matrix((8,1024,256))
    weight=rng.random(4096,dtype=np.float32).astype("float16").astype("float32")
    ref=np.empty((4096,1024),dtype="float16")
    intermediate=np.empty((4096,256),dtype="float16")
    for e,(lo,n) in enumerate(zip(bindings["group_offsets"],bindings["group_sizes"])):
        rows=slice(lo,lo+n)
        v=x[rows]@gate[e].T
        intermediate[rows]=(v/(1+np.exp(-v)))*(x[rows]@up[e].T)
        ref[rows]=(intermediate[rows].astype("float32")@down[e].T)*weight[rows,None]
    worst=0
    for trim in (False,True):
        mid=np.empty_like(intermediate)
        out=np.empty_like(ref)
        for stage in (0,1):
            source=x if stage==0 else mid.astype("float32")
            for bx,e in enumerate(bindings["group_idx_for_bx"]):
                local=128*bx-bindings["group_padded_offsets"][e]
                lo=bindings["group_offsets"][e]+local
                n=max(0,min(128,bindings["group_sizes"][e]-local))
                if not n:
                    continue
                rows=slice(lo,lo+n)
                height=(n+15)//16*16 if trim else 128
                buf=np.zeros((height,source.shape[1]),np.float32)
                buf[:n]=source[rows]
                for offset in range(0,256 if stage==0 else 1024,128):
                    cols=slice(offset,offset+128)
                    def dot(w):
                        acc=np.zeros((height,128),np.float32)
                        for start in range(0,w.shape[1],128):
                            kk=slice(start,start+128)
                            acc+=buf[:,kk] @ w[cols,kk].T
                        return acc[:n]
                    if stage==0:
                        v=dot(gate[e])
                        mid[rows,cols]=v/(1+np.exp(-v))*dot(up[e])
                    else:
                        out[rows,cols]=dot(down[e])*weight[rows,None]
        np.testing.assert_array_equal(intermediate,mid)
        err=float(np.abs(out.astype("float32")-ref.astype("float32")).max())
        np.testing.assert_allclose(out,ref,rtol=1e-3,atol=1e-3)
        worst=max(worst,err)
    print(json.dumps(dict(seed=42,intermediate_elements=mid.size,output_elements=out.size,
                          worst_absolute_error=worst)))


if __name__=="__main__":
    main()
