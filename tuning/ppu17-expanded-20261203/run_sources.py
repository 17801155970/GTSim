"""Compile, audit, numerically check and time source-level retiling candidates."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import isclose
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

import baseline_tools as core

ROOT=Path(__file__).resolve().parent


def load_program(folder,profile):
    doc=core.read(folder/'program.region.json.gz')
    if doc['schema']=='gtsim.region.family.v1':
        program=core.FrozenFamily(core.read(folder/'prepared-family/manifest.json'),folder/'prepared-family',profile)
    else:program=core.Program(doc,profile)
    if (folder/'schedule.json').exists():
        program=core.OrderedLaunch(program,core.read(folder/'schedule.json')['order'])
    return program


def modes(spec):
    return ('bn64','bn256','stages4') if spec['group']=='gemm' else ('heads32','heads16')


def evaluate(spec,mode,args):
    folder=ROOT/'source-runs'/spec['name']/mode;folder.mkdir(parents=True,exist_ok=True)
    if args.resume and (folder/'result.json').exists():return core.read(folder/'result.json')
    start=time.monotonic();profile=core.Profile(ROOT/'profile/device.cfg',model='basic')
    assert profile.sha256==core.read(ROOT/'freeze.json')['profile_sha256']
    core.save(folder/'status.json',dict(case=spec['name'],mode=mode,status='exporting'))
    try:
        if not (folder/'source-proof.json').exists():
            cmd=[sys.executable,str(ROOT/'source_candidates.py'),spec['name'],mode,str(folder)]
            with (folder/'export.log').open('w') as log:
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1200)
        proof=core.read(folder/'source-proof.json')
        assert proof['candidate_source_sha256']==core.sha(folder/'kernel.py')
        assert proof['original_source_sha256']==core.sha(ROOT/'source/kernel.py')
        assert proof['case']==spec
        bundle=core.read(folder/'bundle.json');inputs=core.read(folder/'tile_inputs.json')
        assert bundle['provenance']['bindings']==spec
        assert inputs==core.read(ROOT/'inputs'/spec['name']/'tile_inputs.json')
        if spec['group']=='attention':
            from check_gather_lowering import check
            lower=check(core.read(ROOT/'inputs'/spec['name']/'bundle.json.gz'),bundle)
            core.save(folder/'gather-lowering-check.json',lower)
        core.save(folder/'status.json',dict(case=spec['name'],mode=mode,status='compiling_tile'))
        prior=Path(core.read(ROOT/'provenance.json')['previous_remote'])/'runs'/spec['name']/'prepared-family/manifest.json'
        use_seed=spec['group']=='attention' and prior.exists()
        if not (folder/'program.region.json.gz').exists():
            if use_seed:
                from gtsim_region_family import family_document
                doc=family_document(bundle,inputs,None,profile,'Reuse verified input-domain boundaries; recompile every candidate leaf')
            else:doc=core.compile_bundle(bundle,profile,inputs,None)
            core.save(folder/'program.region.json.gz',doc)
        else:doc=core.read(folder/'program.region.json.gz')
        if doc['schema']=='gtsim.region.family.v1' and not (folder/'prepared-family/manifest.json').exists():
            if use_seed:
                from seeded_prepare import prepare
                prepare(folder,doc,profile,prior,workers=8)
            else:
                from parallel_tile_family import prepare
                prepare(SimpleNamespace(folder=folder,workers=2,gtsim_root=ROOT/'engine'),bundle,inputs,profile)
        program=load_program(folder,profile)
        audit=core.audit(program,spec)
        audit['numeric_execution']='See numeric.json for separate CPU reconstruction coverage and tolerances'
        audit['scope']='Recompiled original source: full output-domain/unique-writer and GEMM 2MNK checks; declared dependency validation'
        core.save(folder/'audit.json',audit)
        core.save(folder/'status.json',dict(case=spec['name'],mode=mode,status='numeric_check'))
        if not (folder/'numeric.json').exists():
            from numeric_checks import gemm,attention
            numeric=gemm(spec,int(mode[2:]) if mode.startswith('bn') else 128) if spec['group']=='gemm' else attention(spec,inputs,int(mode[5:]))
            core.save(folder/'numeric.json',numeric)
        core.save(folder/'status.json',dict(case=spec['name'],mode=mode,status='simulating'))
        from reuse_equivalent import find_receipt
        report=find_receipt(folder,profile,args.cache_library)
        if report is None:
            report=core.run_variant(program,folder,core.sha(folder/'program.region.json.gz'),mode,args.cache_library,profile.rate('core_frequency_mhz'))
        result=dict(mode=mode,status='simulated',microseconds=report['microseconds'],wall_seconds=time.monotonic()-start,
            source_sha256=core.sha(folder/'kernel.py'),profile_sha256=profile.sha256)
        if report.get('reused_from'):result['reused_from']=report['reused_from']
    except Exception as exc:
        result=dict(mode=mode,status='rejected',error=repr(exc),traceback=traceback.format_exc(),wall_seconds=time.monotonic()-start)
    core.save(folder/'result.json',result)
    return result


def case_run(spec,args):
    folder=ROOT/'source-runs'/spec['name'];folder.mkdir(parents=True,exist_ok=True)
    if args.resume and (folder/'result.json').exists():return core.read(folder/'result.json')
    core.save(folder/'status.json',dict(case=spec['name'],status='evaluating_candidates'))
    variants=[]
    if spec['group']=='gemm':
        def child_variant(mode):
            target=folder/mode;target.mkdir(parents=True,exist_ok=True)
            cmd=[sys.executable,__file__,'--case',spec['name'],'--variant',mode,'--cache-library',str(args.cache_library)]
            if args.resume:cmd.append('--resume')
            with (target/'variant-worker.log').open('w') as log:
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
            return core.read(target/'result.json')
        with ThreadPoolExecutor(max_workers=2) as pool:
            variants=list(pool.map(child_variant,modes(spec)))
        core.save(folder/'candidates.json',variants)
    else:
        for mode in modes(spec):
            variants.append(evaluate(spec,mode,args));core.save(folder/'candidates.json',variants)
    prior=Path(core.read(ROOT/'provenance.json')['previous_remote'])/'runs'/spec['name']/'candidates/baseline'
    control=core.read(prior/'report.json')
    assert control['profile_sha256']==core.sha(ROOT/'profile/device.cfg')
    assert control['cache_library_sha256']==core.sha(args.cache_library)
    assert {p.name:core.sha(p) for p in (ROOT/'engine/scripts').glob('*.py')}==core.read(ROOT/'freeze.json')['engine']
    baseline=control['microseconds']
    valid=[v for v in variants if v['status']=='simulated']
    winner=min(valid,key=lambda v:v['microseconds']) if valid else None
    recheck=False
    if winner and winner['microseconds']<baseline:
        profile=core.Profile(ROOT/'profile/device.cfg',model='basic')
        path=folder/winner['mode'];program=load_program(path,profile)
        core.save(folder/'status.json',dict(case=spec['name'],status='rechecking',winner=winner['mode']))
        report=core.run_variant(program,folder/'recheck',core.sha(path/'program.region.json.gz'),winner['mode'],args.cache_library,profile.rate('core_frequency_mhz'))
        assert isclose(report['microseconds'],winner['microseconds'],rel_tol=1e-10)
        recheck=True
    result=dict(case=spec,status='complete',baseline_us=baseline,variants=variants,
        best_mode=winner['mode'] if winner and winner['microseconds']<baseline else 'baseline',
        best_us=min(baseline,winner['microseconds']) if winner else baseline,recheck_equal=recheck)
    core.save(folder/'result.json',result);core.save(folder/'status.json',dict(case=spec['name'],status='complete'))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case');p.add_argument('--variant');p.add_argument('--workers',type=int,default=3);p.add_argument('--resume',action='store_true')
    p.add_argument('--cache-library',type=Path,default=ROOT/'engine/scripts/gtsim_region_cache.so')
    a=p.parse_args();plan=[s for s in core.read(ROOT/'plan.json') if s['group'] in ('gemm','attention')]
    if a.case:
        spec=next(s for s in plan if s['name']==a.case)
        import fcntl
        folder=ROOT/'source-runs'/a.case;folder.mkdir(parents=True,exist_ok=True)
        if a.variant:
            assert a.variant in modes(spec)
            target=folder/a.variant;target.mkdir(parents=True,exist_ok=True)
            with (target/'worker.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                print(core.encoded(evaluate(spec,a.variant,a)).decode(),flush=True)
            return
        with (folder/'worker.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            print(core.encoded(case_run(spec,a)).decode(),flush=True)
        return
    results=[];start=time.monotonic()
    def child(spec):
        folder=ROOT/'source-runs'/spec['name'];folder.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,__file__,'--case',spec['name'],'--cache-library',str(a.cache_library)]
        if a.resume:cmd.append('--resume')
        with (folder/'worker.log').open('w') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        return core.read(folder/'result.json') if r.returncode==0 else dict(case=spec,status='failed',returncode=r.returncode)
    # Put attention early so all long families can progress while GEMM jobs run.
    plan=sorted(plan,key=lambda s:(s['group']!='attention',s['name']))
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(child,s) for s in plan]):
            r=f.result();results.append(r);core.save(ROOT/'source-summary.json',dict(elapsed_seconds=time.monotonic()-start,results=results))
            print(r['case']['name'],r['status'],r.get('best_mode'),r.get('best_us'),flush=True)


if __name__=='__main__':main()
