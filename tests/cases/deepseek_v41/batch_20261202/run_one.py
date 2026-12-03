"""Shared per-directory entry: validate its manifest before dispatch."""
import json
from pathlib import Path
import subprocess
import sys
from model_cases import important_cases


def main(folder):
    folder=Path(folder).resolve()
    manifest=json.loads((folder/'case.json').read_text(encoding='utf-8'))
    expected={c['name']:c for c in important_cases()}[manifest['id']]
    if manifest['spec']!=expected:
        raise SystemExit('case.json differs from model_cases.py; run sync_cases.py and review before testing')
    if not sys.argv[1:]:
        raise SystemExit('Usage: python run.py plan | python run.py OUTPUT_DIRECTORY [--acu] [--timing event]')
    action='plan' if sys.argv[1]=='plan' else 'run'
    rest=sys.argv[2:] if action=='plan' else sys.argv[1:]
    # The directory owns case selection. Other timing/profiling arguments pass through.
    if any(x in ('--suite','--cases','--group') for x in rest):
        raise SystemExit('Use the central runner to select other cases or suites')
    cmd=[sys.executable,str(folder.parents[1]/'deepseek_v41.py'),action,
         '--suite','important','--cases',manifest['id']]
    # nargs='+' on --cases would consume the output path if placed immediately
    # after the case name; put the positional output before options instead.
    if action=='run':
        cmd.insert(3,rest[0])
        rest=rest[1:]
    raise SystemExit(subprocess.call(cmd+rest))
