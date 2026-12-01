#!/usr/bin/env python3
"""List archived cases, print replay commands, or explicitly execute them."""
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--list',action='store_true');p.add_argument('--case')
 p.add_argument('--sim',type=Path);p.add_argument('--config-dir',type=Path)
 p.add_argument('--output',type=Path);p.add_argument('--jobs',type=int,default=1)
 p.add_argument('--execute',action='store_true');p.add_argument('--build-only',action='store_true')
 a=p.parse_args();entries=[x for x in read(ROOT/'index.json')['cases'] if 'manifest' in x]
 if a.list:
  for x in entries:print(x['id'],x['source_category'],x['status'],sep='\t')
  return
 p.error('--case or --list is required') if not a.case else None
 matches=[x for x in entries if x['id']==a.case]
 if len(matches)!=1:p.error('unknown or ambiguous case; use --list')
 case=read(ROOT/matches[0]['manifest'])
 if a.execute and not a.build_only and not a.sim:p.error('--execute requires --sim (or --build-only)')
 output=(a.output or REPO/'build/case-runs'/a.case).resolve()
 if output==ROOT or ROOT in output.parents:p.error('output must be outside the archived cases directory')
 for k in case['kernels']:
  if not k.get('tir'):raise ValueError('Missing archived TIR: '+k['name'])
  tir=ROOT/k['tir'];assert tir.is_file(),tir
  folder=output/k['name'];inputs=folder/'inputs.json'
  cmd=[sys.executable,str(REPO/'scripts/gtsim_tilelang.py'),str(tir),'--kernel',k['kernel'],
       '--inputs',str(inputs),'--jobs',str(a.jobs),'--report',str(folder/'report.json'),
       '--dag',str(folder/'workload.dag'),'--timeline',str(folder/'timeline.tsv'),'--timeline-blocks','0']
  if a.sim:cmd+=['--sim',str(a.sim.resolve())]
  profile=a.config_dir or (ROOT/k['profile_root'] if k.get('profile_root') else None)
  if profile:cmd+=['--config-dir',str(profile.resolve())]
  if a.build_only:cmd+=['--build-only']
  print(json.dumps({'kernel':k['name'],'archived_status':k['status'],'inputs':k['inputs'],'command':cmd},ensure_ascii=False))
  if a.execute:
   folder.mkdir(parents=True,exist_ok=True)
   if (folder/'report.json').exists():raise FileExistsError('Choose a new --output; preserving existing results')
   inputs.write_text(json.dumps(k['inputs']),encoding='utf8')
   subprocess.run(cmd,check=True)
if __name__=='__main__':main()
