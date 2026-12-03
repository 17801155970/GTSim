"""Sample valid GEMM outputs using the candidate's actual global byte ranges.

This is a deterministic address/arithmetic reconstruction, not execution of PPU
code or a complete numerical interpreter for the performance DSL.
"""
from pathlib import Path
import json
import sys
import numpy as np

BASE=Path(__file__).resolve().parent
sys.path[:0]=[str(BASE/'upstream/scripts'),str(BASE/'upstream/tuning/ppu15-1203')]
from bf16 import document
from bf16_pipeline import pipeline

def value(indices, salt):
    # Exactly BF16-representable signed, position-sensitive inputs.
    return (((indices*17+indices//13+salt)%31)-15).astype(np.float32)/16

def bf16(x):
    y=np.asarray(x,dtype=np.float32)
    u=y.view(np.uint32)
    return ((u+np.uint32(0x7fff)+((u>>16)&1))&np.uint32(0xffff0000)).view(np.float32)

evidence=[]
for bn,bk,double in [(128,128,False),(256,128,False),(64,1024,False),(128,512,False),(256,128,True)]:
    doc=pipeline(bn,bk) if double else document(bn,bk)
    templates={t['id']:t for t in doc['templates']}
    columns=sorted({0,1,bn-1,bn,bn+1,49152-bn-1,49152-bn,49151})
    outputs=[];reference=[]
    for col in columns:
        block,row=divmod(col,bn)
        acc=np.float32(0)
        for kt in range(7168//bk):
            slot=kt%2
            iteration=kt//2 if double else kt
            temp=templates[f'load{slot}'] if double else templates['dot']
            vectors={}
            for op in temp['operations']:
                if op['kind']!='memory':continue
                a=op['allocation'];lo,hi=op['ranges'][row if a=='B' else 0]
                delta=op['shift'][0]*block+op['shift'][3]*iteration
                indices=np.arange((lo+delta)//2,(hi+delta)//2,dtype=np.int64)
                expected=np.arange(kt*bk,(kt+1)*bk)+(col*7168 if a=='B' else 0)
                np.testing.assert_array_equal(indices,expected)
                vectors[a]=value(indices,3 if a=='A' else 11)
            acc=np.float32(acc+np.dot(vectors['A'],vectors['B']))
        output_op=next(o for o in templates['store']['operations'] if o['kind']=='memory')
        output_addr=output_op['ranges'][0][0]+output_op['shift'][0]*block+2*row
        assert output_addr==2*col
        k=np.arange(7168,dtype=np.int64)
        reference.append(np.dot(value(k,3).astype(np.float64),value(k+col*7168,11).astype(np.float64)))
        outputs.append(acc)
    actual=bf16(outputs);expected=bf16(reference)
    np.testing.assert_array_equal(actual,expected)
    evidence.append(dict(BN=bn,BK=bk,double_buffer=double,columns=columns,
        compared_outputs=len(columns),maximum_absolute_error=float(np.max(np.abs(actual-expected))),
        tolerance='exact equality after BF16 round-to-nearest-even',
        input='fixed index-dependent dyadic BF16 values; full K=7168 for every sampled column',
        limitation='Sampled outputs only; not PPU execution, not all floating-point inputs or complete DSL interpretation.'))
(BASE/'gemm-numeric-audit.json').write_text(json.dumps(evidence,indent=2))
print(json.dumps(evidence,indent=2))
