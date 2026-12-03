"""Verify and replay a selected full-grid winner from the final/preview report."""
import argparse
from math import isclose
from pathlib import Path
import baseline_tools as core
from run_expanded import load_candidate,load_base
from run_sources import load_program

ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case');p.add_argument('--selection',type=Path,default=ROOT/'report.json')
    p.add_argument('--output',type=Path);p.add_argument('--validate-only',action='store_true')
    p.add_argument('--cache-library',type=Path,default=ROOT/'engine/scripts/gtsim_region_cache.so')
    args=p.parse_args();selection=core.read(args.selection)
    row=next(r for r in selection['rows'] if r['name']==args.case)
    profile=core.Profile(ROOT/'profile/device.cfg',model='basic')
    assert profile.sha256==selection['metadata']['profile_sha256']
    frozen=core.read(ROOT/'freeze.json')
    assert {p.name:core.sha(p) for p in (ROOT/'engine/scripts').glob('*.py')}==frozen['engine']
    spec=core.read(ROOT/'inputs'/args.case/'case.json')
    folder=ROOT/row['evidence'];old=core.read(folder/'report.json')
    if row['origin']=='source':
        proof=core.read(folder/'source-proof.json')
        assert proof['candidate_source_sha256']==core.sha(folder/'kernel.py')
        if (folder/'schedule.json').exists():assert proof['schedule_sha256']==core.sha(folder/'schedule.json')
        assert old['base_dsl_sha256']==core.sha(folder/'program.region.json.gz')
        assert core.read(folder/'numeric.json')['numeric_status']=='passed'
        program=load_program(folder,profile)
    else:
        case_folder=ROOT/'runs'/args.case
        program=load_candidate(case_folder,row['mode'],profile)
        if row['mode'] in ('baseline','prior_best'):
            _,doc,manifest=load_base(case_folder,profile)
            assert old['base_dsl_sha256']==core.identity(dict(doc=doc,leaves=manifest['leaves'] if manifest else None))
        else:
            base=program.base
            fingerprint=core.identity({k:core.identity(core.read(base.directory/(k+'.json.gz'))) for k in base.manifest['leaves']}) if isinstance(base,core.FrozenFamily) else core.identity(base.document)
            assert fingerprint==core.read(folder/'schedule.json')['fingerprint']
    assert isclose(old['microseconds'],row['best_us'],rel_tol=1e-10)
    audit=core.audit(program.base if isinstance(program,core.OrderedLaunch) else program,spec)
    if args.validate_only:
        print(args.case,row['mode'],audit['status']);return
    output=args.output or ROOT/'replays'/args.case
    if output.exists() and any(output.iterdir()):raise ValueError('Replay output must be empty')
    output.mkdir(parents=True,exist_ok=True)
    new=core.run_variant(program,output,old['base_dsl_sha256'],row['mode'],args.cache_library,profile.rate('core_frequency_mhz'))
    matched=isclose(new['microseconds'],row['best_us'],rel_tol=1e-10)
    core.save(output/'comparison.json',dict(case=args.case,expected_us=row['best_us'],actual_us=new['microseconds'],matched=matched))
    assert matched,'Timing differs from frozen winner'
    print(args.case,row['mode'],new['microseconds'],'us; matched')


if __name__=='__main__':main()
