"""Replay generalized tile_1203 candidates against the exact frozen 49-case control."""
import argparse
import copy
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from math import isclose
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import baseline_tools as core
from transforms import transform

ROOT = Path(__file__).resolve().parent
MODES = ('async','pack4','pack16','pack64','both','async+pack16','both+pack16')


def invariant(doc):
    """Check effective arithmetic and ordered memory operations, including repeated requests."""
    vector, cube, memory = Counter(), Counter(), Counter()
    ts = {t['id']:t for t in doc['templates']}
    for phase in doc['phases']:
        for r in phase['regions']:
            t=ts[r['template']]
            factor=phase['iterations']*t['chunks']
            for op in t['operations']:
                o={k:v for k,v in op.items() if k not in ('id','depends','path')}
                if o['kind']=='vector':
                    count=o.pop('elements');vector[core.identity(o)]+=count*factor
                elif o['kind']=='cube':cube[core.identity(o)]+=factor
                elif o['kind']=='memory':memory[core.identity(o)]+=factor
    return dict(vector=dict(vector),cube=dict(cube),memory=dict(memory))


def load_base(folder, profile):
    doc=core.read(folder/'base.region.json.gz')
    if doc['schema']=='gtsim.region.family.v1':
        manifest=core.read(folder/'prepared-family/manifest.json')
        assert manifest['profile_sha256']==profile.sha256
        assert manifest['implementation_sha256']=={p.name:core.sha(p) for p in (ROOT/'engine/scripts').glob('*.py')}
        return core.FrozenFamily(manifest,folder/'prepared-family',profile),doc,manifest
    return core.Program(doc,profile),doc,None


def load_candidate(folder,mode,profile):
    if mode in ('baseline','prior_best'):
        program,_,_=load_base(folder,profile)
    else:
        path=folder/'candidates'/mode
        if (path/'family.json').exists():
            program=core.FrozenFamily(core.read(path/'family.json'),path/'leaves',profile)
        else:program=core.Program(core.read(path/'program.region.json.gz'),profile)
    order=core.read(folder/'candidates'/mode/'schedule.json')['order']
    return core.OrderedLaunch(program,order)


def case_run(name,args):
    folder=ROOT/'runs'/name;folder.mkdir(parents=True,exist_ok=True)
    if args.resume and (folder/'result.json').exists():return core.read(folder/'result.json')
    source=ROOT/'inputs'/name;spec=core.read(source/'case.json')
    profile=core.Profile(ROOT/'profile/device.cfg',model='basic')
    frozen=core.read(ROOT/'freeze.json')
    assert profile.sha256==frozen['profile_sha256']
    for f in ('case.json','bundle.json.gz','tile_inputs.json'):
        assert core.sha(source/f)==frozen['inputs'][f'inputs/{name}/{f}']
    assert {p.name:core.sha(p) for p in (ROOT/'engine/scripts').glob('*.py')}==frozen['engine']
    prior=args.previous/'runs'/name
    if not (folder/'base.region.json.gz').exists():
        shutil.copy2(prior/'base.region.json.gz',folder/'base.region.json.gz')
        if (prior/'prepared-family').exists():shutil.copytree(prior/'prepared-family',folder/'prepared-family')
    base,doc,manifest=load_base(folder,profile)
    start=time.monotonic();variants=[]
    core.save(folder/'status.json',dict(case=name,status='auditing'))
    audit=core.audit(base,spec);core.save(folder/'audit.json',audit)
    baseline_work=base.summary()['work']
    base_hash=core.identity(dict(doc=doc,leaves=manifest['leaves'] if manifest else None))
    base_leaf_ids={k:core.identity(core.read(folder/'prepared-family'/(k+'.json.gz'))) for k in manifest['leaves']} if manifest else None
    baseline_fingerprint=core.identity(base_leaf_ids) if manifest else core.identity(doc)
    fingerprints={baseline_fingerprint:'baseline'}
    # Engine, profile, input and prepared-domain hashes are identical to the prior complete replay.
    original=core.read(prior/'candidates/baseline/report.json')
    assert original['profile_sha256']==profile.sha256 and original['cache_library_sha256']==core.sha(args.cache_library)
    assert original['accounting']['work']==baseline_work
    assert original['base_dsl_sha256']==base_hash
    target=folder/'candidates/baseline';target.mkdir(parents=True,exist_ok=True)
    for f in ('report.json','trace.json.gz','schedule.json'):
        shutil.copy2(prior/'candidates/baseline'/f,target/f)
    variants.append(dict(mode='baseline',status='simulated',microseconds=original['microseconds'],reused_from=str(prior/'candidates/baseline')))
    prior_modes=core.read(prior/'candidates.json')
    measured=[v for v in prior_modes if v['status']=='simulated']
    old_best=min(measured,key=lambda v:v['microseconds'])
    # Retain previous CTA-order winners; transformed winners need their own DSL and are not borrowed.
    if old_best['microseconds']<original['microseconds'] and old_best['mode'] in ('panel4','panel16','panel32','reverse'):
        target=folder/'candidates/prior_best';target.mkdir(parents=True,exist_ok=True)
        for f in ('report.json','trace.json.gz','schedule.json'):
            shutil.copy2(prior/'candidates'/old_best['mode']/f,target/f)
        variants.append(dict(mode='prior_best',prior_mode=old_best['mode'],status='simulated',microseconds=old_best['microseconds'],reused_from=str(prior/'candidates'/old_best['mode'])))
    for mode in MODES:
        target=folder/'candidates'/mode;target.mkdir(parents=True,exist_ok=True)
        if args.resume and (target/'result.json').exists():
            entry=core.read(target/'result.json');variants.append(entry)
            if entry.get('fingerprint'):fingerprints[entry['fingerprint']]=mode
            continue
        core.save(folder/'status.json',dict(case=name,status='preparing',variant=mode,finished=variants))
        proofs={};semantic={};changed=0
        try:
            if manifest:
                cm=copy.deepcopy(manifest)
                for key in manifest['leaves']:
                    old=core.read(folder/'prepared-family'/(key+'.json.gz'))
                    new,proof=transform(old,mode)
                    assert invariant(new)==invariant(old),'arithmetic/address work changed'
                    proofs[key]=proof;changed+=sum(len(v) for v in proof.values());semantic[key]=core.identity(new)
                    core.save(target/'leaves'/(key+'.json.gz'),new)
                    cm['leaves'][key]=core.sha(target/'leaves'/(key+'.json.gz'))
                core.save(target/'family.json',cm)
                fingerprint=core.identity(semantic)
                candidate=core.FrozenFamily(cm,target/'leaves',profile)
            else:
                new,proof=transform(doc,mode)
                assert invariant(new)==invariant(doc),'arithmetic/address work changed'
                proofs['whole']=proof;changed=sum(len(v) for v in proof.values())
                fingerprint=core.identity(new)
                core.save(target/'program.region.json.gz',new)
                candidate=core.Program(new,profile)
            core.save(target/'transformation-proof.json.gz',proofs)
            if not changed or fingerprint in fingerprints:
                entry=dict(mode=mode,status='identical_schedule',equivalent_to=fingerprints.get(fingerprint,'baseline'),edits=changed)
            else:
                checked=core.audit(candidate,spec)
                checked['numeric_execution']='Arithmetic unchanged; row independence and byte-copy checks recorded in transformation-proof.json.gz'
                checked['scope']='Full output coverage, unique writers, unchanged vector/cube operations and ordered global accesses; declared dependency validator'
                core.save(target/'audit.json',checked)
                order=list(range(candidate.ctas))
                core.save(target/'schedule.json',dict(mode=mode,order=order,base_dsl_sha256=base_hash,fingerprint=fingerprint,
                    logical_coordinates=[core.coordinates(i,new['grid'] if not manifest else doc['grid'],doc.get('swizzle',0)) for i in order]))
                core.save(folder/'status.json',dict(case=name,status='simulating',variant=mode,finished=variants))
                report=core.run_variant(core.OrderedLaunch(candidate,order),target,base_hash,mode,args.cache_library,profile.rate('core_frequency_mhz'))
                entry=dict(mode=mode,status='simulated',microseconds=report['microseconds'],wall_seconds=report['wall_seconds'],edits=changed,fingerprint=fingerprint)
                fingerprints[fingerprint]=mode
        except Exception as exc:
            entry=dict(mode=mode,status='rejected',error=repr(exc),traceback=traceback.format_exc())
        variants.append(entry);core.save(target/'result.json',entry);core.save(folder/'candidates.json',variants)
    winner=min((v for v in variants if v['status']=='simulated'),key=lambda v:v['microseconds'])
    core.save(folder/'status.json',dict(case=name,status='rechecking',winner=winner['mode']))
    repeated=core.run_variant(load_candidate(folder,winner['mode'],profile),folder/'recheck',base_hash,winner['mode'],args.cache_library,profile.rate('core_frequency_mhz'))
    assert isclose(repeated['microseconds'],winner['microseconds'],rel_tol=1e-10),'independent replay mismatch'
    result=dict(case=spec,status='complete',baseline_us=original['microseconds'],best_us=winner['microseconds'],best_mode=winner['mode'],
        saving_percent=100*(1-winner['microseconds']/original['microseconds']),variants=variants,recheck_equal=True,
        wall_seconds=time.monotonic()-start,profile_sha256=profile.sha256)
    core.save(folder/'result.json',result);core.save(folder/'status.json',dict(case=name,status='complete',winner=winner['mode']))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case');parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--previous',type=Path,default=ROOT.parent/'ppu17-tune49-20261203')
    parser.add_argument('--cache-library',type=Path,default=ROOT/'engine/scripts/gtsim_region_cache.so')
    parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    if args.case:
        import fcntl
        folder=ROOT/'runs'/args.case;folder.mkdir(parents=True,exist_ok=True)
        with (folder/'worker.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            try:print(json.dumps(case_run(args.case,args)),flush=True)
            except Exception as exc:
                core.save(folder/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise
        return
    plan=core.read(ROOT/'plan.json');results=[];start=time.monotonic()
    def child(spec):
        folder=ROOT/'runs'/spec['name'];folder.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,__file__,'--case',spec['name'],'--previous',str(args.previous),'--cache-library',str(args.cache_library)]
        if args.resume:cmd+=['--resume']
        with (folder/'worker.log').open('w') as log:p=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        return core.read(folder/'result.json') if p.returncode==0 else dict(case=spec,status='failed',error=core.read(folder/'failure.json'))
    # Start expensive attention while other slots process the small workloads.
    plan=sorted(plan,key=lambda c:(c['group']!='attention',c['name']))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(child,c) for c in plan]):
            r=f.result();results.append(r);core.save(ROOT/'summary.json',dict(elapsed_seconds=time.monotonic()-start,results=results))
            print(r['case']['name'],r['status'],r.get('best_mode'),r.get('saving_percent'),flush=True)
    if any(r['status']!='complete' for r in results):raise SystemExit(1)


if __name__=='__main__':main()
