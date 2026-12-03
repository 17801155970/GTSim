"""Retest completed cases' rejected transforms after dependency canonicalization.

Original failures and winner rechecks are retained; no running case is edited.
"""
import copy
import fcntl
from math import isclose
from pathlib import Path
import shutil
import baseline_tools as core
from run_expanded import load_base,load_candidate,invariant
from transforms import transform

ROOT=Path(__file__).resolve().parent


def repair(folder):
    if not (folder/'result.json').exists():return
    with (folder/'worker.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        old=core.read(folder/'result.json');result=copy.deepcopy(old)
        rejected=[v for v in result['variants'] if v['status']=='rejected' and not any(x['mode']==v['mode']+'-r2' for x in result['variants'])]
        if not rejected:return
        profile=core.Profile(ROOT/'profile/device.cfg',model='basic');base,doc,manifest=load_base(folder,profile)
        assert manifest is None,'This repair batch expects already completed uniform cases'
        lib=ROOT/'engine/scripts/gtsim_region_cache.so';control=core.read(folder/'candidates/baseline/report.json')
        assert profile.sha256==control['profile_sha256'] and core.sha(lib)==control['cache_library_sha256']
        for failed in rejected:
            mode=failed['mode']+'-r2';target=folder/'candidates'/mode;target.mkdir(parents=True,exist_ok=True)
            if (target/'result.json').exists():entry=core.read(target/'result.json')
            else:
                new,proof=transform(doc,failed['mode']);assert invariant(new)==invariant(doc)
                candidate=core.Program(new,profile);audit=core.audit(candidate,result['case'])
                core.save(target/'program.region.json.gz',new);core.save(target/'audit.json',audit)
                core.save(target/'transformation-proof.json.gz',proof)
                order=list(range(candidate.ctas));fingerprint=core.identity(new)
                core.save(target/'schedule.json',dict(mode=mode,order=order,fingerprint=fingerprint,base_dsl_sha256=control['base_dsl_sha256']))
                report=core.run_variant(core.OrderedLaunch(candidate,order),target,control['base_dsl_sha256'],mode,lib,profile.rate('core_frequency_mhz'))
                entry=dict(mode=mode,status='simulated',microseconds=report['microseconds'],wall_seconds=report['wall_seconds'],
                    fingerprint=fingerprint,parent_failed_mode=failed['mode'],repair='Canonicalize exact duplicate dependency events only')
                core.save(target/'result.json',entry)
            result['variants'].append(entry)
        winner=min((v for v in result['variants'] if v['status']=='simulated'),key=lambda v:v['microseconds'])
        history=folder/'before-dependency-repair';history.mkdir(exist_ok=True)
        core.save(history/'result.json',old)
        if winner['microseconds']<old['best_us']*(1-1e-10):
            for f in (folder/'recheck').iterdir():
                if f.is_file():shutil.copy2(f,history/f.name)
            repeated=core.run_variant(load_candidate(folder,winner['mode'],profile),folder/'recheck',control['base_dsl_sha256'],winner['mode'],lib,profile.rate('core_frequency_mhz'))
            assert isclose(repeated['microseconds'],winner['microseconds'],rel_tol=1e-10)
            result.update(best_mode=winner['mode'],best_us=winner['microseconds'],saving_percent=100*(1-winner['microseconds']/old['baseline_us']))
        core.save(folder/'result.json',result);core.save(folder/'candidates.json',result['variants'])
        print(folder.name,'repaired',len(rejected),'best',result['best_mode'],flush=True)


if __name__=='__main__':
    for folder in sorted((ROOT/'runs').iterdir()):
        if folder.is_dir():repair(folder)
