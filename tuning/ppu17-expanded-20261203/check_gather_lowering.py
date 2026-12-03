"""Enumerate actual device-TIR gather writers across every participating lane.

This witness interprets only the index-load and gather-store AST subtrees, with
address tags in place of values. It checks the head-tiling change against the
original physical shared layout, separately from source-level numerical tests.
"""
import ast
import copy
from pathlib import Path
import types
import numpy as np
import baseline_tools as core

ROOT=Path(__file__).resolve().parent


def script(bundle):
    from tilelang import tvm
    import json
    return tvm.ir.load_json(json.dumps(bundle['artifacts']['device']['ir'])).script()


def subtree(text,target):
    tree=ast.parse(text);parents={child:parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    stores=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Subscript) and isinstance(t.value,ast.Name) and t.value.id==target for t in n.targets)]
    assert len(stores)==1,(target,len(stores))
    root=stores[0]
    while isinstance(parents.get(root),(ast.For,ast.If)):
        parent=parents[root]
        if isinstance(parent,ast.For) and isinstance(parent.target,ast.Name) and parent.target.id=='t':break
        root=parents[root]
    class Clean(ast.NodeTransformer):
        def visit_Expr(self,n):
            if isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='attr':return None
            return n
    return compile(ast.fix_missing_locations(ast.Module(body=[Clean().visit(copy.deepcopy(root))],type_ignores=[])),'<device-gather>','exec')


def mapping(text):
    load,store=subtree(text,'idxs_1'),subtree(text,'kv_shared_1')
    # Tokens are global logical indices, avoiding repeated values hiding a wrong address.
    kv=np.arange(128*512,dtype=np.int64)
    result=np.full(32768,-1,np.int64);counts=np.zeros(32768,np.int64)
    class Destination:
        def __setitem__(self,key,value):
            result[key]=value;counts[key]+=1
    t=types.SimpleNamespace(unroll=range,Cast=lambda dtype,x:x,int64=int,
        if_then_else=lambda cond,a,b:a if cond else b,Broadcast=lambda x,n:np.full(n,x),bfloat16=float)
    for lane in range(256):
        env=dict(T=t,thread_binding=lane,t=0,bx=0,by=0,bz=0,idxs_1=np.full(8,-999,np.int64),
            topk_idxs_1=np.arange(128,dtype=np.int64),kv_1=kv,kv_shared_1=Destination())
        exec(load,{'__builtins__':{'range':range}},env)
        exec(store,{'__builtins__':{'range':range}},env)
    assert np.all(counts==1),dict(unwritten=int(np.count_nonzero(counts==0)),duplicate=int(np.count_nonzero(counts>1)))
    assert len(np.unique(result))==32768 and set(result)==set(range(32768))
    return result


def check(original,candidate):
    a,b=script(original),script(candidate)
    np.testing.assert_array_equal(mapping(a),mapping(b))
    # Both generated kernels place an unconditional shared barrier between the
    # gather writes (op5) and the first MMA's shared reads (op7). No barrier is
    # needed *inside* the gather branch: every destination has exactly one writer.
    for text in (a,b):
        start=text.index('T.attr("op5"');end=text.index('T.tix_ldmatrix_swzl',start)
        between=text[start:end]
        assert 'T.tvm_storage_sync("shared.dyn")' in between
        sync_line=next(l for l in between.splitlines() if 'T.tvm_storage_sync' in l)
        assert len(sync_line)-len(sync_line.lstrip())==16
        assert 'with T.attr("op7"' in between
    return dict(status='passed',threads=256,shared_elements=32768,unique_writers=True,
        physical_gather_address_tags_equal=True,unconditional_barrier_before_mma=True,
        scope='Actual lowered gather for all lanes, full 64x512 tile with distinct address tags; source numeric check separately covers masks and duplicate indices')


if __name__=='__main__':
    import sys
    old=core.read(ROOT/'inputs/attn_decode_b1_s1_l8192_r0/bundle.json.gz')
    folder=Path(sys.argv[1]);result=check(old,core.read(folder/'bundle.json'))
    core.save(folder/'gather-lowering-check.json',result);print(result)
