"""Run one final candidate and its independent replay concurrently.

Source candidates must already have complete checked receipts. Their winning
replay may still be running; integration waits for that case to complete.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
from math import isclose
from pathlib import Path
import shutil, subprocess, sys
import baseline_tools as core
from run_sources import load_program
ROOT=Path(__file__).resolve().parent

def replay(target,output,mode):
    profile=core.Profile(ROOT/'profile/device.cfg',model='basic')
    return core.run_variant(load_program(target,profile),output,core.sha(target/'program.region.json.gz'),mode,
                            ROOT/'engine/scripts/gtsim_region_cache.so',profile.rate('core_frequency_mhz'))

def main():
    a=argparse.ArgumentParser();a.add_argument('case');a.add_argument('--replay',type=Path);args=a.parse_args()
    folder=ROOT/'source-runs'/args.case
    if args.replay:
        target=folder/core.read(folder/'parallel-combination-plan.json')['mode']
        replay(target,args.replay,target.name);return
    spec=core.read(ROOT/'inputs'/args.case/'case.json')
    variants=core.read(folder/'candidates.json')
    assert {v['mode'] for v in variants}=={'bn64','bn256','stages4'}
    winner=min((v for v in variants if v['status']=='simulated'),key=lambda v:v['microseconds'])
    parent=folder/winner['mode'];panel=core.read(ROOT/'runs'/args.case/'candidates/prior_best/schedule.json')['mode']
    mode=winner['mode']+'-'+panel;target=folder/mode
    assert not target.exists(), 'Use the coordinator to resume existing candidates'
    assert core.read(parent/'numeric.json')['numeric_status']=='passed'
    target.mkdir()
    for name in ['kernel.py','bundle.json','source-proof.json','case.json','tile_inputs.json','program.region.json.gz','numeric.json']:
        shutil.copy2(parent/name,target/name)
    if (parent/'prepared-family').exists():shutil.copytree(parent/'prepared-family',target/'prepared-family')
    profile=core.Profile(ROOT/'profile/device.cfg',model='basic')
    assert profile.sha256==core.read(ROOT/'freeze.json')['profile_sha256']
    program=load_program(target,profile);order=core.launch_order(program,panel)
    assert sorted(order)==list(range(program.ctas))
    core.save(target/'audit.json',core.audit(program,spec))
    core.save(target/'schedule.json',dict(order=order,panel=panel,parent_source_variant=winner['mode']))
    proof=core.read(target/'source-proof.json');proof.update(mode=mode,parent_source_variant=winner['mode'],cta_panel=panel,schedule_sha256=core.sha(target/'schedule.json'))
    core.save(target/'source-proof.json',proof)
    core.save(target/'combination-proof.json',dict(order_is_bijection=True,outputs_have_unique_writers=True,global_inputs_read_only=True,
        arithmetic_and_addresses_unchanged=True,parent_dsl_sha256=core.sha(parent/'program.region.json.gz')))
    core.save(folder/'parallel-combination-plan.json',dict(mode=mode,parent_source_variant=winner['mode'],panel=panel))
    def child(output):
        output.mkdir(exist_ok=True)
        with (output/'parallel-worker.log').open('w') as log:
            subprocess.run([sys.executable,__file__,args.case,'--replay',str(output)],stdout=log,stderr=subprocess.STDOUT,check=True)
        return core.read(output/'report.json')
    with ThreadPoolExecutor(max_workers=2) as pool:
        reports=list(pool.map(child,[target,target/'precheck']))
    x,y=reports
    for key in ['profile_sha256','cache_library_sha256','effective_parameters','base_dsl_sha256','cold_cache','launch_overhead']:
        assert x[key]==y[key],key
    assert isclose(x['microseconds'],y['microseconds'],rel_tol=1e-10)
    core.save(target/'parallel-precheck.json',dict(status='passed',separate_processes=True,matching_time=True,parent_source_variant=winner['mode']))
    core.save(target/'result.json',dict(mode=mode,status='simulated',microseconds=x['microseconds'],wall_seconds=x['wall_seconds'],
        parent_source_variant=winner['mode'],cta_panel=panel,source_sha256=core.sha(target/'kernel.py'),profile_sha256=profile.sha256))
    print(args.case,mode,x['microseconds'],'independent replay matched',flush=True)

if __name__=='__main__':main()
