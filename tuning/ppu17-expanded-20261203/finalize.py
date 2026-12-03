"""Seal a complete campaign after all searches and winner rechecks finish."""
import hashlib
import json
from pathlib import Path
import subprocess
import shutil
import sys

ROOT=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__=='__main__':
    frozen=json.loads((ROOT/'freeze.json').read_text(encoding='utf-8'))
    assert sha(ROOT/'profile/device.cfg')==frozen['profile_sha256']
    assert {p.name:sha(p) for p in (ROOT/'engine/scripts').glob('*.py')}==frozen['engine']
    for path,value in frozen['inputs'].items():assert sha(ROOT/path.replace('\\','/'))==value,path
    assert json.loads((ROOT/'host-check/result.json').read_text())['status']=='passed'
    assert json.loads((ROOT/'host-reuse-check.json').read_text())['status']=='passed'
    assert json.loads((ROOT/'combination-complete.json').read_text())['status']=='complete'
    subprocess.run([sys.executable,str(ROOT/'repair_candidates.py')],check=True)
    subprocess.run([sys.executable,str(ROOT/'build_report.py')],check=True)
    report=json.loads((ROOT/'report.json').read_text(encoding='utf-8'))
    assert report['metadata']['cases']==49 and not report['metadata']['pending']
    for suffix in ('.html','.json','.md'):
        shutil.copy2(ROOT/('report'+suffix),ROOT/('preview'+suffix))
    paths=[p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts
        and 'jit-cache' not in p.parts and p.name not in ('artifact-manifest.json','finish.log')
        and not p.name.endswith(('.tar.gz','.png'))]
    manifest={str(p.relative_to(ROOT)).replace('\\','/'):dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(paths)}
    (ROOT/'artifact-manifest.json').write_text(json.dumps(dict(schema='gtsim.tuning-artifacts.v1',files=manifest),indent=2),encoding='utf-8',newline='\n')
    print('Sealed',len(manifest),'files; 49 checked winners')
