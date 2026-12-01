"""Isolated feasibility experiment; no repository files are modified."""
import gzip, hashlib, json, statistics, sys, time
from functools import lru_cache
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0,str(root/'snapshot'))
import gtsim_tilelang as f
original_local, original_fragment = f.Block.local, f.fragment_offsets

def cached_local(self, ptr, starts, count, dtype, lanes):
    cache = self.__dict__.setdefault('_geometry_probe_cache', {})
    key = (ptr,tuple(starts),count,dtype,tuple(lanes),self.allocation_bytes.get(ptr))
    if key not in cache:
        result = tuple(original_local(self,ptr,starts,count,dtype,lanes))
        if len(cache) >= 4096: cache.clear()
        cache[key] = result
    return list(cache[key])

@lru_cache(maxsize=512)
def fragment_geometry(view, offset, bounds, mode, transpose, trans_block):
    return original_fragment.__wrapped__(view,offset,bounds,mode,transpose,'geometry probe',trans_block=trans_block)

def cached_fragment(view,offset,bounds,mode,transpose,context,*,trans_block=False):
    try:
        return fragment_geometry(view,offset,bounds,mode,transpose,trans_block)
    except ValueError:
        return original_fragment.__wrapped__(view,offset,bounds,mode,transpose,context,trans_block=trans_block)

rows=[]
for name in ['mha_fwd_bhsd','mhc_post']:
    path=Path('E:/ppu/public-perf-review-20261130/tir')
    document=json.loads(gzip.decompress((path/(name+'.json.gz')).read_bytes()))
    inputs=json.loads((path/(name+'.inputs.json')).read_text())
    for repeat in range(3):
        for mode in (['baseline','cached'] if repeat%2==0 else ['cached','baseline']):
            original_fragment.cache_clear(); fragment_geometry.cache_clear()
            f.Block.local = cached_local if mode=='cached' else original_local
            f.fragment_offsets = cached_fragment if mode=='cached' else original_fragment
            ir=f.TIR(document,inputs); grid,threads=f.launch_geometry(ir)
            t=time.perf_counter()
            nodes,peak=f.build_block(ir,grid,(threads+31)//32,0,True)
            elapsed=time.perf_counter()-t
            dag=f.serialize((1,(threads+31)//32,ir.shared),nodes)
            row=dict(name=name,repeat=repeat,mode=mode,seconds=elapsed,nodes=len(nodes),peak=peak,
                     sha256=hashlib.sha256(dag.encode()).hexdigest())
            rows.append(row); print(json.dumps(row),flush=True)
            del nodes,dag,ir
    subset=[r for r in rows if r['name']==name]
    assert len({(r['sha256'],r['peak']) for r in subset})==1
summary={name:{mode:statistics.median(r['seconds'] for r in rows if r['name']==name and r['mode']==mode)
               for mode in ['baseline','cached']} for name in {r['name'] for r in rows}}
(root/'geometry-cache-comparison.json').write_text(json.dumps(dict(runs=rows,median_seconds=summary),indent=2))
print(json.dumps(summary,indent=2))
