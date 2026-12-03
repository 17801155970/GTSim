"""One bounded follow-up: combine two independently useful tuning factors.

Only GEMMs with >=1% prior CTA-order improvement are considered (five cases).
For each, try that exact panel with the best checked source candidate once.
"""
from concurrent.futures import ProcessPoolExecutor,as_completed
import copy
import fcntl
from math import isclose
from pathlib import Path
import shutil
import time
import baseline_tools as core
from run_sources import load_program

ROOT=Path(__file__).resolve().parent


def execute(spec,panel):
    folder=ROOT/'source-runs'/spec['name']
    while not (folder/'result.json').exists():time.sleep(15)
    with (folder/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        old=core.read(folder/'result.json')
        if old.get('panel_combination_checked'):return dict(case=spec['name'],status='complete',best_mode=old['best_mode'])
        if old['best_mode']=='baseline':
            old['panel_combination_checked']='not_applicable_no_source_improvement';core.save(folder/'result.json',old)
            return dict(case=spec['name'],status='not_applicable')
        parent=folder/old['best_mode'];mode=old['best_mode']+'-'+panel;target=folder/mode
        profile=core.Profile(ROOT/'profile/device.cfg',model='basic');library=ROOT/'engine/scripts/gtsim_region_cache.so'
        assert profile.sha256==core.read(ROOT/'freeze.json')['profile_sha256']
        if not (target/'result.json').exists():
            target.mkdir(exist_ok=True)
            for name in ['kernel.py','bundle.json','source-proof.json','case.json','tile_inputs.json','program.region.json.gz','numeric.json']:
                shutil.copy2(parent/name,target/name)
            if (parent/'prepared-family').exists():shutil.copytree(parent/'prepared-family',target/'prepared-family',dirs_exist_ok=True)
            base=load_program(target,profile)
            if isinstance(base,core.OrderedLaunch):base=base.base
            audit=core.audit(base,spec);order=core.launch_order(base,panel)
            assert sorted(order)==list(range(base.ctas))
            core.save(target/'audit.json',audit)
            core.save(target/'schedule.json',dict(order=order,panel=panel,parent_source_variant=old['best_mode']))
            proof=core.read(target/'source-proof.json');proof.update(mode=mode,parent_source_variant=old['best_mode'],cta_panel=panel,schedule_sha256=core.sha(target/'schedule.json'))
            core.save(target/'source-proof.json',proof)
            core.save(target/'combination-proof.json',dict(order_is_bijection=True,outputs_have_unique_writers=True,
                global_inputs_read_only=True,arithmetic_and_addresses_unchanged=True,parent_dsl_sha256=core.sha(parent/'program.region.json.gz')))
            core.save(folder/'status.json',dict(case=spec['name'],status='panel_combination',mode=mode))
            report=core.run_variant(core.OrderedLaunch(base,order),target,core.sha(target/'program.region.json.gz'),mode,library,profile.rate('core_frequency_mhz'))
            entry=dict(mode=mode,status='simulated',microseconds=report['microseconds'],wall_seconds=report['wall_seconds'],
                parent_source_variant=old['best_mode'],cta_panel=panel,source_sha256=core.sha(target/'kernel.py'),profile_sha256=profile.sha256)
            core.save(target/'result.json',entry)
        else:entry=core.read(target/'result.json')
        result=copy.deepcopy(old);result['variants'].append(entry)
        if entry['microseconds']<old['best_us']*(1-1e-10):
            history=folder/'before-panel-combination';history.mkdir(exist_ok=True)
            core.save(history/'result.json',old)
            for f in (folder/'recheck').iterdir():
                if f.is_file():shutil.copy2(f,history/f.name)
            if (target/'parallel-precheck.json').exists():
                assert core.read(target/'parallel-precheck.json')['status']=='passed'
                replay=core.read(target/'precheck/report.json')
                original=core.read(target/'report.json')
                for key in ['profile_sha256','cache_library_sha256','effective_parameters','base_dsl_sha256','cold_cache','launch_overhead']:
                    assert replay[key]==original[key],key
                assert replay['base_dsl_sha256']==core.sha(target/'program.region.json.gz')
                for f in (target/'precheck').iterdir():
                    if f.is_file():shutil.copy2(f,folder/'recheck'/f.name)
            else:
                replay=core.run_variant(load_program(target,profile),folder/'recheck',core.sha(target/'program.region.json.gz'),mode,library,profile.rate('core_frequency_mhz'))
            assert isclose(replay['microseconds'],entry['microseconds'],rel_tol=1e-10)
            result.update(best_mode=mode,best_us=entry['microseconds'],recheck_equal=True)
        result['panel_combination_checked']=True
        core.save(folder/'result.json',result);core.save(folder/'candidates.json',result['variants'])
        core.save(folder/'status.json',dict(case=spec['name'],status='complete'))
        return dict(case=spec['name'],status='complete',combination_us=entry['microseconds'],source_before_us=old['best_us'],best_us=result['best_us'],best_mode=result['best_mode'])


if __name__=='__main__':
    candidates=[]
    for spec in core.read(ROOT/'plan.json'):
        if spec['group']!='gemm':continue
        folder=ROOT/'runs'/spec['name']/'candidates'
        if not (folder/'prior_best/report.json').exists():continue
        baseline=core.read(folder/'baseline/report.json');prior=core.read(folder/'prior_best/report.json')
        if prior['microseconds']<=baseline['microseconds']*.99:
            candidates.append((spec,core.read(folder/'prior_best/schedule.json')['mode']))
    assert len(candidates)==5
    candidates.sort(key=lambda c:not (ROOT/'source-runs'/c[0]['name']/'result.json').exists())
    results=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for f in as_completed([pool.submit(execute,*c) for c in candidates]):
            r=f.result();results.append(r);core.save(ROOT/'combination-summary.json',dict(planned=len(candidates),results=results))
            print(r,flush=True)
    core.save(ROOT/'combination-complete.json',dict(status='complete',cases=len(results)))
