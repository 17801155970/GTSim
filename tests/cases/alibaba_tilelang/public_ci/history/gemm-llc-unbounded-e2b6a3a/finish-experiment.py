from pathlib import Path
import json,os,signal,time
r=Path('/home/wch/work/ppu/gemm-llc-unbounded-e2b6a3a')
done=r/'fabric-optimized-run'
c=json.loads((done/'comparison.json').read_text())
s=json.loads((done/'status.json').read_text())
assert s['phase']=='complete' and c['node_counts']==[36438016]*3
assert c['after']['llc_flow']['inflight']['peak']<1000000
assert c['after']['llc_flow']['blocked_cycles']['inflight_full']==0
old=r/'optimized-run';state=json.loads((old/'status.json').read_text())
if state['phase']=='native_running':
    proc=Path('/proc')/str(state['pid'])
    if proc.exists():
        args=(proc/'cmdline').read_bytes().split(b'\0')
        assert args[0].decode()==str(r/'optimized-build/gtsim_ir')
        assert str(old/'gemm_splitk.tsv').encode() in args
        (old/'stopped-after-result.json').write_text(json.dumps({'reason':'Validated second isolated run completed the same full DAG with the same model configuration. Stop slower backup to free public-server resources.','finished_result':str(done/'comparison.json'),'status_before_stop':state,'progress':json.loads((old/'progress.json').read_text()),'stopped_utc_epoch':time.time()},indent=2))
        os.kill(state['pid'],signal.SIGTERM)
        print('Stopped only this experiment backup PID',state['pid'])
else:
    print('Backup already',state['phase'])
