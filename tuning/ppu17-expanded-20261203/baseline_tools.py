"""Fixed-profile, full-grid schedule search for the 49 archived TileLang cases.

The engine and native cache are not modified. Each child owns its simulator and
cold cache. Workload contracts, frozen DSL and all rejected/no-op candidates are
retained. Use --workers to bound CPU use on a shared server.
"""
import argparse
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import gzip
import hashlib
import json
from math import prod, isclose
from pathlib import Path
import subprocess
import tempfile
import sys
import time
import traceback
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'engine/scripts'),str(ROOT/'support')]
from gtsim_region_model import Profile, Program
from gtsim_region_family import ProgramFamily
from gtsim_region_tile import compile_bundle
from gtsim_region_runtime import Simulator
from gtsim_region_native import cache_factory
from gtsim_region_memory import union
from gtsim_templates import coordinates
from load_order import schedule as early_load


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def encoded(obj): return json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def identity(obj): return hashlib.sha256(encoded(obj)).hexdigest()
def read(path):
    path=Path(path);data=path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix=='.gz' else data)
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=encoded(obj)
    if path.suffix=='.gz': data=gzip.compress(data,mtime=0)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+'.',suffix='.tmp',delete=False) as handle:
        tmp=Path(handle.name);handle.write(data)
    try:tmp.replace(path)
    finally:
        if tmp.exists():tmp.unlink()


def transform(doc,mode):
    """Only list priority or a smaller existing semantic window can change."""
    out=copy.deepcopy(doc);edits=0
    if mode=='early_load':
        edits=early_load(out)
    elif mode in ('window1','window2'):
        limit=int(mode[-1])
        for phase in out.get('phases',[]):
            if phase.get('window_kind')=='software': continue
            old=phase['window'];new=min(old,limit)
            if phase['iterations']>1 and new!=old:
                phase['window']=new;edits+=1
    a,b=copy.deepcopy(doc),copy.deepcopy(out)
    for pa,pb in zip(a['phases'],b['phases']):
        assert pa['iterations']==pb['iterations']
        assert pb['window']<=pa['window']
        pb['window']=pa['window']
        pa['regions']=sorted(pa['regions'],key=lambda r:r['id'])
        pb['regions']=sorted(pb['regions'],key=lambda r:r['id'])
    assert a==b,'Candidate changed operations, addresses, capacity or dependency edges'
    return out,edits


def keys(node):
    return {**node,'children':{int(k):keys(v) for k,v in node['children'].items()}} if 'children' in node else dict(node)


class FrozenFamily(ProgramFamily):
    def __init__(self,manifest,directory,profile):
        super().__init__(copy.deepcopy(manifest['document']),profile)
        self.manifest=manifest;self.directory=directory;self.tree=keys(manifest['tree'])
    def compile_leaf(self,bounds):
        key=tuple(bounds)
        if key in self.cache:
            self.cache.move_to_end(key);return self.cache[key]
        name='-'.join(f'{lo}_{hi}' for lo,hi in bounds)
        path=self.directory/(name+'.json.gz')
        assert sha(path)==self.manifest['leaves'][name]
        p=Program(read(path),self.profile);self.cache[key]=p
        if len(self.cache)>self.CACHE_SIZE:self.cache.popitem(last=False)
        return p


def domain_programs(program):
    if isinstance(program,ProgramFamily):yield from program.leaves()
    else:yield program,tuple((0,n) for n in program.document['grid'])


def expected_output(spec):
    s,o=spec['shapes'],spec['options'];family=spec['family']
    if family in ('fp4_gemm_kernel','fp8_gemm_kernel'):return s['M']*s['N']*2
    if family=='sparse_attn_kernel':return s['b']*s['m']*s['h']*s['d']*2
    if family=='hc_split_sinkhorn_kernel':return s['n']*(2*s['hc']+s['hc']**2)*4
    if family in ('act_quant_kernel','fp4_quant_kernel'):
        width=2 if o.get('inplace') else (0.5 if family=='fp4_quant_kernel' else 1)
        scale=4 if o.get('scale','float32')=='float32' else 1
        return int(s['M']*s['N']*width+s['M']*(s['N']//o['group'])*scale)
    raise ValueError(family)


def audit(program,spec):
    """Check full output coverage/writers and derive GEMM work independently."""
    accounting=program.summary();writers=defaultdict(list);allocations={};read_alloc=set();cube=0
    windows=[];domains=0
    for p,bounds in domain_programs(program):
        domains+=1;allocations.update(p.allocations)
        ProgramFamily.collect_writers(None,p,bounds,writers)
        for phase in p.phases:
            windows.append(dict(iterations=phase['iterations'],window=phase['window'],kind=phase.get('window_kind')))
            factor=p.ctas*p.lanes*phase['iterations']
            for region in phase['regions']:
                t=p.templates[region['template']]
                for op in t.operations:
                    if 'cu:CUBE' in op.service:
                        cube+=op.work.get('useful_flops',0)*t.repetitions*factor
                    if op.memory:
                        assert op.memory['access']!='atomic_add','Atomic candidate requires a separate proof'
                        if op.memory['access']=='read':read_alloc.add(op.memory['allocation'])
    output={}
    for allocation,spans in writers.items():
        last=-1;owner=None
        for lo,hi,who in sorted(spans):
            assert lo>=last or who==owner,'Cross-CTA output collision'
            if hi>last:last,owner=hi,who
        ranges=union([(lo,hi) for lo,hi,_ in spans])
        assert list(ranges)==[(0,allocations[allocation]['bytes'])] or list(ranges)==[[0,allocations[allocation]['bytes']]],(allocation,ranges)
        output[allocation]=sum(hi-lo for lo,hi in ranges)
    assert not read_alloc.intersection(writers),'Read/write global alias requires explicit cross-CTA proof'
    assert sum(output.values())==expected_output(spec),(sum(output.values()),expected_output(spec))
    if spec['group']=='gemm':
        s=spec['shapes'];assert cube==2*s['M']*s['N']*s['K'],(cube,s)
    return dict(status='structural_pass',ctas=program.ctas,grid=program.document['grid'],
        domains=domains,unique_output_bytes=output,expected_output_bytes=expected_output(spec),
        cube_flops=cube,phase_windows=windows,accounting=accounting,
        scope='Full output-domain/unique-writer and GEMM FLOP checks; Program validates declared intra-CTA hazards. No arithmetic or dtype change in candidates.',
        input_aliasing='Archived separate global allocations; in-place source scenarios remain per-tile independent.',
        numeric_execution='not needed for unchanged arithmetic under the checked schedule transformations; no numerical DSL interpreter used')


class OrderedLaunch:
    def __init__(self,base,order):
        assert sorted(order)==list(range(base.ctas))
        self.base=base;self.order=order;self.ctas=base.ctas;self.profile=base.profile;self.document=base.document
    def program_for(self,number):return self.base.program_for(self.order[number])
    def address_coordinates(self,number,program):return self.base.address_coordinates(self.order[number],program)
    def summary(self):return self.base.summary()


def launch_order(program,mode):
    n=program.ctas;grid=program.document['grid'];original=program.document.get('swizzle',0)
    if mode.startswith('panel'):
        inverse={coordinates(i,grid,original):i for i in range(n)}
        return [inverse[coordinates(i,grid,int(mode[5:]))] for i in range(n)]
    if mode=='reverse':return list(reversed(range(n)))
    return list(range(n))


def run_variant(program,folder,base_hash,variant,library,frequency):
    start=time.monotonic();traces=defaultdict(list)
    # One typical and one tail physical CTA, always on the full-grid timeline.
    samples=sorted({0,program.ctas-1})
    def trace(e):
        if e['event']!='service':return
        for resource in e['work_cycles']:
            if resource.startswith('private'):continue
            cta=e.get('cta',0);key=f'{cta}|{resource}'
            a,b=e['cycle'],e['end'];rows=traces[key]
            if rows and abs(rows[-1][1]-a)<1e-9:rows[-1][1]=b
            else:rows.append([a,b])
    def progress(completed,cycles,events):
        save(folder/'progress.json',dict(completed_ctas=completed,cycles=cycles,events=events))
    report=Simulator(program,trace=trace,trace_ctas=samples,progress=progress,
                     cache_factory=cache_factory(library)).run()
    report.update(status='simulated',variant=variant,wall_seconds=time.monotonic()-start,
        base_dsl_sha256=base_hash,profile_sha256=program.profile.sha256,
        cache_library_sha256=sha(library),effective_parameters=program.profile.effective_parameters(),
        cold_cache=True,launch_overhead=False)
    save(folder/'report.json',report)
    save(folder/'trace.json.gz',dict(core_frequency_mhz=frequency,units='core_cycles',
        sampled_physical_ctas=samples,full_launch_cycles=report['cycles'],lanes=traces))
    return report


def case_run(name,args):
    folder=ROOT/'runs'/name;folder.mkdir(parents=True,exist_ok=True)
    source=ROOT/'inputs'/name;spec=read(source/'case.json');profile=Profile(ROOT/'profile/device.cfg',model='basic')
    frozen=read(ROOT/'freeze.json')
    assert profile.sha256==frozen['profile_sha256']
    for filename in ('case.json','bundle.json.gz','tile_inputs.json'):
        assert sha(source/filename)==frozen['inputs'][f'inputs/{name}/{filename}']
    assert {p.name:sha(p) for p in (ROOT/'engine/scripts').glob('*.py')}==frozen['engine']
    bundle=read(source/'bundle.json.gz');inputs=read(source/'tile_inputs.json')
    assert spec==bundle['provenance']['bindings'],'Case/bundle static arguments differ'
    if (folder/'result.json').exists():
        if args.resume:return read(folder/'result.json')
        raise ValueError('Completed receipts already exist; use --resume or a fresh copy without runs/')
    save(folder/'status.json',dict(status='preparing',case=name))
    begin=time.monotonic()
    (folder/'tile_inputs.json').write_bytes((source/'tile_inputs.json').read_bytes())
    raw_path=folder/'base.region.json.gz'
    if raw_path.exists() and args.resume:
        doc=read(raw_path)
    else:
        doc=compile_bundle(bundle,profile,inputs,None)
        save(raw_path,doc)
    family=doc['schema']=='gtsim.region.family.v1'
    prepared=folder/'prepared-family'
    if family:
        from parallel_tile_family import prepare
        if not (prepared/'manifest.json').exists():
            prepare(SimpleNamespace(folder=folder,workers=args.domain_workers,gtsim_root=ROOT/'engine'),bundle,inputs,profile)
        manifest=read(prepared/'manifest.json')
        assert manifest['profile_sha256']==profile.sha256
        assert manifest['bundle_sha256']==bundle['bundle_sha256']
        expected={p.name:sha(p) for p in (ROOT/'engine/scripts').glob('*.py')}
        assert expected==manifest['implementation_sha256']
        base=FrozenFamily(manifest,prepared,profile)
    else:base=Program(doc,profile)
    baseline_audit=audit(base,spec);save(folder/'audit.json',baseline_audit)
    original_work=base.summary()['work'];base_hash=identity(dict(doc=doc,leaves=manifest['leaves'] if family else None))
    save(folder/'inputs.json',dict(case=spec,bundle_sha256=sha(source/'bundle.json.gz'),
        tile_inputs_sha256=sha(source/'tile_inputs.json'),profile_sha256=profile.sha256,
        base_dsl_sha256=base_hash,prepare_seconds=time.monotonic()-begin))
    base_semantic_leaves={key:identity(read(prepared/(key+'.json.gz'))) for key in manifest['leaves']} if family else None
    variants=[];fingerprints={};program_paths={}
    modes=['baseline','panel4','panel16','panel32','reverse','window2','window1','early_load']
    # Each candidate is frozen before timing; exact duplicate schedules are recorded, not re-simulated.
    for mode in modes:
        target=folder/'candidates'/mode;target.mkdir(parents=True,exist_ok=True)
        changes=0
        if mode in ('window1','window2','early_load'):
            if family:
                candidate_manifest=copy.deepcopy(manifest)
                semantic_leaves={}
                for key in manifest['leaves']:
                    leaf=read(prepared/(key+'.json.gz'));new,edits=transform(leaf,mode);changes+=edits
                    semantic_leaves[key]=identity(new)
                    save(target/'leaves'/(key+'.json.gz'),new)
                    candidate_manifest['leaves'][key]=sha(target/'leaves'/(key+'.json.gz'))
                save(target/'family.json',candidate_manifest)
                candidate=FrozenFamily(candidate_manifest,target/'leaves',profile)
                schedule_hash=identity(semantic_leaves)
            else:
                new,changes=transform(doc,mode);save(target/'program.region.json.gz',new)
                candidate=Program(new,profile);schedule_hash=identity(new)
        else:
            candidate=base
            schedule_hash=identity(base_semantic_leaves) if family else identity(doc)
        assert candidate.summary()['work']==original_work,'Candidate altered work'
        order=launch_order(candidate,mode)
        fingerprint=identity([schedule_hash,order])
        descriptor=dict(mode=mode,base_dsl_sha256=base_hash,order=order,edits=changes,
            fingerprint=fingerprint,dependency_edges_unchanged=True,operations_addresses_unchanged=True,
            logical_coordinates=[coordinates(i,doc['grid'],doc.get('swizzle',0)) for i in order])
        save(target/'schedule.json',descriptor)
        if fingerprint in fingerprints:
            entry=dict(mode=mode,status='identical_schedule',equivalent_to=fingerprints[fingerprint],measured_us=None,edits=changes)
            variants.append(entry);save(target/'result.json',entry)
            continue
        fingerprints[fingerprint]=mode
        save(folder/'status.json',dict(status='simulating',case=name,variant=mode,finished=variants))
        report=run_variant(OrderedLaunch(candidate,order),target,base_hash,mode,args.cache_library,profile.rate('core_frequency_mhz'))
        entry=dict(mode=mode,status='simulated',microseconds=report['microseconds'],wall_seconds=report['wall_seconds'],edits=changes)
        variants.append(entry);save(target/'result.json',entry)
        program_paths[mode]=descriptor
        save(folder/'candidates.json',variants)
    timed=[v for v in variants if v['status']=='simulated']
    baseline=timed[0];winner=min(timed,key=lambda v:v['microseconds'])
    # Keep the original control in a numerical tie.
    if isclose(winner['microseconds'],baseline['microseconds'],rel_tol=1e-10):winner=baseline
    mode=winner['mode'];path=folder/'candidates'/mode
    if mode in ('window1','window2','early_load'):
        best=FrozenFamily(read(path/'family.json'),path/'leaves',profile) if family else Program(read(path/'program.region.json.gz'),profile)
    else:best=base
    order=read(path/'schedule.json')['order']
    save(folder/'status.json',dict(status='rechecking',case=name,winner=mode))
    repeated=run_variant(OrderedLaunch(best,order),folder/'recheck',base_hash,mode,args.cache_library,profile.rate('core_frequency_mhz'))
    assert isclose(repeated['microseconds'],winner['microseconds'],rel_tol=1e-10),'Repeat mismatch'
    result=dict(case=spec,status='complete',historical_us=read(source/'historical_report.json')['microseconds'],
        baseline_us=baseline['microseconds'],best_us=winner['microseconds'],best_mode=mode,
        saving_percent=100*(1-winner['microseconds']/baseline['microseconds']),
        speedup=baseline['microseconds']/winner['microseconds'],variants=variants,recheck_equal=True,
        wall_seconds=time.monotonic()-begin,profile_sha256=profile.sha256,base_dsl_sha256=base_hash)
    save(folder/'result.json',result);save(folder/'status.json',dict(status='complete',case=name))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case');ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--domain-workers',type=int,default=2)
    ap.add_argument('--cache-library',type=Path,default=ROOT/'engine/scripts/gtsim_region_cache.so')
    ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    if args.case:
        # Linux host lock: multiple bounded drivers may help the same queue,
        # but only one process may generate or time a given case at a time.
        import fcntl
        folder=ROOT/'runs'/args.case;folder.mkdir(parents=True,exist_ok=True)
        with (folder/'worker.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            try:print(json.dumps(case_run(args.case,args)),flush=True)
            except Exception as error:
                save(folder/'failure.json',dict(error=repr(error),traceback=traceback.format_exc()))
                raise
        return
    plan=read(ROOT/'plan.json');assert len(plan)==49
    # Run all families early; independent child processes cap overall concurrency.
    plan=sorted(plan,key=lambda c:(c['shapes'].get('M',c['shapes'].get('n',0)),c['name']))
    results=[];start=time.monotonic()
    def child(spec):
        folder=ROOT/'runs'/spec['name'];folder.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,str(Path(__file__).resolve()),'--case',spec['name'],
             '--domain-workers',str(args.domain_workers),'--cache-library',str(args.cache_library)]
        if args.resume:cmd+=['--resume']
        with (folder/'worker.log').open('w') as log:
            proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        result=read(folder/'result.json') if proc.returncode==0 else dict(case=spec,status='failed',error=read(folder/'failure.json'))
        return result
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future={pool.submit(child,c):c for c in plan}
        for f in as_completed(future):
            result=f.result();results.append(result)
            save(ROOT/'summary.json',dict(elapsed_seconds=time.monotonic()-start,results=results))
            print(result['case']['name'],result['status'],result.get('baseline_us'),result.get('best_us'),result.get('best_mode'),flush=True)
    if any(r['status']!='complete' for r in results):raise SystemExit(1)


if __name__=='__main__':main()
