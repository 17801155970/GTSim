import argparse, cProfile, gzip, hashlib, json, pickle, pstats, sys, time
from collections import Counter
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--source', required=True)
p.add_argument('--tir', required=True)
p.add_argument('--out', required=True)
p.add_argument('--profile', action='store_true')
p.add_argument('--inputs')
p.add_argument('--no-registers', action='store_true')
p.add_argument('--block', type=int, default=0)
p.add_argument('--geometry-census', action='store_true')
a = p.parse_args()
sys.path.insert(0, a.source)
from gtsim_tilelang import TIR, build_block, launch_geometry, serialize
import gtsim_tilelang as frontend
census = {}
if a.geometry_census:
    original_local = frontend.Block.local
    original_fragment = frontend.fragment_offsets
    local_keys, fragment_keys = set(), set()
    census = dict(local_calls=0, fragment_calls=0)
    def count_local(self, ptr, starts, count, dtype, lanes):
        census['local_calls'] += 1
        local_keys.add((ptr, tuple(starts), count, dtype, tuple(lanes), self.allocation_bytes.get(ptr)))
        return original_local(self,ptr,starts,count,dtype,lanes)
    def count_fragment(view,offset,bounds,mode,transpose,context,*,trans_block=False):
        census['fragment_calls'] += 1
        fragment_keys.add((view,offset,bounds,mode,transpose,trans_block))
        return original_fragment(view,offset,bounds,mode,transpose,context,trans_block=trans_block)
    frontend.Block.local = count_local
    frontend.fragment_offsets = count_fragment

out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
t = time.perf_counter()
doc = json.loads(gzip.decompress(Path(a.tir).read_bytes()))
ir = TIR(doc, json.loads(Path(a.inputs).read_text()) if a.inputs else None)
grid, threads = launch_geometry(ir)
load_seconds = time.perf_counter() - t
prof = cProfile.Profile()
if a.profile: prof.enable()
t = time.perf_counter()
nodes, peak = build_block(ir, grid, (threads+31)//32, a.block, not a.no_registers)
build_seconds = time.perf_counter() - t
if a.profile:
    prof.disable(); prof.dump_stats(str(out.with_suffix('.prof')))
    with out.with_suffix('.profile.txt').open('w', encoding='utf8') as f:
        stats = pstats.Stats(prof, stream=f)
        stats.sort_stats('cumulative').print_stats(35)
        stats.sort_stats('tottime').print_stats(30)
t = time.perf_counter(); text = serialize((1,(threads+31)//32,ir.shared), nodes)
serialize_seconds = time.perf_counter() - t
t = time.perf_counter(); packed = pickle.dumps((nodes,peak)); pack_seconds=time.perf_counter()-t
t = time.perf_counter(); recovered=pickle.loads(packed); unpack_seconds=time.perf_counter()-t
summary = dict(tir=a.tir, block=a.block, python=sys.version, profiled=a.profile,
    register_estimation=not a.no_registers, load_seconds=load_seconds,
    build_seconds=build_seconds, serialize_seconds=serialize_seconds,
    pickle_seconds=pack_seconds, unpickle_seconds=unpack_seconds,
    pickle_bytes=len(packed), dsl_bytes=len(text.encode()), nodes=len(nodes),
    edges=sum(len(n.deps) for n in nodes), counts=dict(Counter(n.op for n in nodes)),
    register_peak=peak, dsl_sha256=hashlib.sha256(text.encode()).hexdigest())
out.write_text(json.dumps(summary,indent=2), encoding='utf8')
if a.geometry_census:
    census.update(distinct_local_geometry=len(local_keys),distinct_fragment_geometry=len(fragment_keys),
                  existing_fragment_cache=str(original_fragment.cache_info()))
    summary['geometry_census']=census
    out.write_text(json.dumps(summary,indent=2), encoding='utf8')
print(json.dumps(summary,indent=2),flush=True)
