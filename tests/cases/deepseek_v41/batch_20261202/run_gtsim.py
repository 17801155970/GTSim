"""Compile and simulate the important TileLang cases with the tile frontend only.

Run in the reviewed SAIL compiler environment. --gtsim-root may name the tile
branch checkout; the hardware case manifests remain independent of that path.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from model_cases import important_cases, attention_indices

HERE = Path(__file__).resolve().parent


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n',encoding='utf-8')


def export_case(name, root, destination):
    sys.path.insert(0,str(root/'scripts'))
    from deepseek_v41 import check_source,load_kernel,elaborate
    from gtsim_tile_export import export
    from tilelang import tvm
    case={c['name']:c for c in important_cases()}[name]
    check_source()
    destination.mkdir(parents=True,exist_ok=True)
    module=load_kernel()
    with tvm.target.Target({'kind':'ppu','arch':'ppu_15'}):
        prim,_=elaborate(module,case)
        export(prim,destination/'bundle.json',pass_configs=dict(module.pass_configs),bindings=case)
    # Shapes have already been bound at compilation. The tile frontend accepts
    # only explicit integer tensor data here, not late scalar shape overrides.
    inputs={}
    if case['family']=='sparse_attn_kernel':
        inputs['topk_idxs']=[i for batch in attention_indices(case) for row in batch for i in row]
    save(destination/'tile_inputs.json',inputs)
    save(destination/'case.json',case)


def one(case,args):
    folder=args.out/case['name']
    folder.mkdir(parents=True,exist_ok=True)
    record=dict(case=case,status='running',measured_us=None,trace_scope='CTA 0; timing covers full grid')
    bundle=folder/'bundle.json'
    if bundle.exists():
        previous=json.loads(bundle.read_text())
        if previous['provenance']['bindings']!=case:
            raise ValueError('existing bundle has different case parameters: '+case['name'])
    steps=[]
    if not bundle.exists() or not (folder/'tile_inputs.json').exists():
        steps.append(('export',[sys.executable,__file__,'_export',str(args.out),
                      '--gtsim-root',str(args.gtsim_root),'--cases',case['name']]))
    command=[sys.executable,str(args.gtsim_root/'scripts/gtsim_region.py'),str(bundle),
             '--model','basic','--inputs',str(folder/'tile_inputs.json'),
             '--report',str(folder/'report.json'),'--trace',str(folder/'trace.jsonl'),
             '--trace-cta','0','--progress',str(folder/'progress.json')]
    if args.cache_library:
        command+=['--cache-library',str(args.cache_library)]
    if args.profile:
        command+=['--profile',str(args.profile)]
    if args.domain_workers:
        command=[sys.executable,str(HERE/'parallel_tile_family.py'),str(folder),
                 '--gtsim-root',str(args.gtsim_root),'--workers',str(args.domain_workers)]
        if args.cache_library:
            command+=['--cache-library',str(args.cache_library)]
        if args.profile:
            command+=['--profile',str(args.profile)]
    steps.append(('simulate',command))
    for stage,cmd in steps:
        save(folder/(stage+'.command.json'),cmd)
        start=time.monotonic()
        with (folder/(stage+'.log')).open('w',encoding='utf-8') as log:
            try:
                result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=args.timeout)
                record[stage]=dict(returncode=result.returncode,seconds=time.monotonic()-start)
            except subprocess.TimeoutExpired:
                record[stage]=dict(status='timeout',seconds=time.monotonic()-start)
        if record[stage].get('returncode')!=0:
            record['status']=stage+'_'+record[stage].get('status','failed')
            record['diagnostic']=(folder/(stage+'.log')).read_text(encoding='utf-8')[-4000:]
            break
    else:
        report=json.loads((folder/'report.json').read_text())
        record['status']=report['status']
        record['predicted_us']=report.get('microseconds')
        record['host']=report.get('host')
        if report['status']!='simulated' or record['predicted_us'] is None:
            record['status']='incomplete'
    save(folder/'run.json',record)
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['plan','run','_export'])
    p.add_argument('out',type=Path,nargs='?')
    p.add_argument('--gtsim-root',type=Path,default=HERE.parents[3])
    p.add_argument('--cache-library',type=Path)
    p.add_argument('--profile',type=Path,help='explicit hardware profile for simulation (export target unchanged)')
    p.add_argument('--cases',nargs='+')
    p.add_argument('--exclude-attention',action='store_true')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--domain-workers',type=int,default=0,
                   help='parallel exact domain compilation per case (0: ordinary frontend)')
    p.add_argument('--timeout',type=int,default=3600)
    args=p.parse_args()
    cases=[c for c in important_cases() if c['backend']=='tilelang']
    if args.exclude_attention:
        cases=[c for c in cases if c['group']!='attention']
    if args.cases:
        unknown=set(args.cases)-{c['name'] for c in cases}
        if unknown:
            p.error('unknown/not-TileLang cases: '+str(sorted(unknown)))
        cases=[c for c in cases if c['name'] in args.cases]
    if args.action=='plan':
        print(json.dumps(cases,indent=2))
        return
    if args.out is None or args.timeout<1 or args.workers<1 or args.domain_workers<0:
        p.error('output directory and positive timeout/workers required')
    args.out=args.out.resolve()
    args.gtsim_root=args.gtsim_root.resolve()
    if args.cache_library:
        args.cache_library=args.cache_library.resolve()
    if args.profile:
        args.profile=args.profile.resolve()
        if not args.profile.is_file():
            p.error('profile does not exist: '+str(args.profile))
    if not (args.gtsim_root/'scripts/gtsim_region.py').is_file():
        p.error('this GTSim checkout lacks the tile frontend; select the tile branch with --gtsim-root')
    if args.action=='_export':
        if len(cases)!=1:
            p.error('_export requires one case')
        export_case(cases[0]['name'],args.gtsim_root,args.out/cases[0]['name'])
        return
    args.out.mkdir(parents=True,exist_ok=True)
    save(args.out/'plan.json',cases)
    save(args.out/'simulation_sources.json',{f.name:hashlib.sha256(f.read_bytes()).hexdigest()
         for f in (args.gtsim_root/'scripts').glob('*.py')})
    records=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(one,c,args):c for c in cases}
        for future in as_completed(futures):
            case=futures[future]
            try:
                row=future.result()
            except Exception as error:
                row=dict(case=case,status='runner_failed',diagnostic=repr(error),measured_us=None)
            records.append(row)
            save(args.out/'summary.json',sorted(records,key=lambda x:x['case']['name']))
            print(case['name'],row['status'],row.get('predicted_us'),flush=True)
    if any(row['status']!='simulated' for row in records):
        raise SystemExit(1)


if __name__=='__main__':
    main()
