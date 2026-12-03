"""Check block_H narrowing with all 8192 keys, 32 heads and nontrivial masks."""
import json
import numpy as np


def main():
    rng=np.random.default_rng(42)
    q=rng.normal(size=(32,128)).astype("float16")
    k=rng.normal(size=(8192,8,128)).astype("float16")
    v=rng.normal(size=(8192,8,128)).astype("float16")
    mask=rng.random((8192,8))>0.25
    outputs=[]
    for height in (64,16):
        out=np.empty_like(q)
        for g in range(8):
            query=np.zeros((height,128),np.float32)
            valid=q[4*g:4*g+height]
            query[:len(valid)]=valid
            high=np.full(height,-np.inf,np.float32)
            denom=np.zeros(height,np.float32)
            acc=np.zeros((height,128),np.float32)
            for start in range(0,8192,128):
                sl=slice(start,start+128)
                scores=query @ k[sl,g].astype("float32").T
                scores[:,~mask[sl,g]]=-np.inf
                new=np.maximum(high,scores.max(axis=1))
                factor=np.exp2((high-new)*np.float32(np.log2(np.e)/np.sqrt(128)))
                weights=np.exp2((scores-new[:,None])*np.float32(np.log2(np.e)/np.sqrt(128)))
                acc=acc*factor[:,None]+weights.astype("float16").astype("float32") @ v[sl,g].astype("float32")
                denom=denom*factor+weights.sum(axis=1)
                high=new
            out[g*4:g*4+4]=(acc[:4]/denom[:4,None]).astype("float16")
        outputs.append(out)
    delta=np.abs(outputs[0].astype("float32")-outputs[1].astype("float32"))
    np.testing.assert_allclose(outputs[0],outputs[1],rtol=1e-3,atol=1e-4)
    print(json.dumps(dict(seed=42,outputs=int(delta.size),max_abs_error=float(delta.max()),
                          unequal=int(np.count_nonzero(delta)),mask_valid=int(mask.sum()))))


if __name__=="__main__":
    main()
