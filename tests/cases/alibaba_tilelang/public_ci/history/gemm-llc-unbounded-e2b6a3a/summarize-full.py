from pathlib import Path
import json, re, hashlib, sys, csv
r=Path('/home/wch/work/ppu/gemm-llc-unbounded-e2b6a3a')
base=Path('/home/wch/work/ppu/gemm-speed-e2b6a3a')
out=r/(sys.argv[1] if len(sys.argv)>1 else 'optimized-run')
a=json.loads((base/'report.json').read_text())
b=json.loads((out/'report.json').read_text())
assert b['phase']=='complete' and b['exit_code']==0
assert a['dag_sha256']==b['dag_sha256']
assert a['core_frequency_mhz']==b['core_frequency_mhz']==1300
assert a['compute_costs']==b['compute_costs'], 'Arithmetic work or cost changed unexpectedly.'
assert a['global_source_request_bytes']==b['global_source_request_bytes'], 'Logical transfer work changed unexpectedly.'
text=(out/'native.log').read_text()
counts=list(map(int,re.search(r'Nodes planned/issued/retired: (\d+)/(\d+)/(\d+)',text).groups()))
assert counts==[36438016]*3
assert b['cache_flow']['LLC']['inflight']['current']==0
trace=out/'gemm_splitk.tsv'
with trace.open() as f: rows=list(csv.DictReader(f,delimiter='\t'))
assert len(rows)==8896 and {int(x['id']) for x in rows}==set(range(8896))
assert all(0<=int(x['issue'])<=int(x['end'])<=b['total_cycles'] for x in rows)
stock_lines=(base/'repo/configs/ppu15/device.cfg').read_text().splitlines()
experiment_lines=(out/'profiles/ppu15/device.cfg').read_text().splitlines()
assert len(stock_lines)==len(experiment_lines)
assert [(x,y) for x,y in zip(stock_lines,experiment_lines) if x!=y]==[('cache_inflight_requests=1024','cache_inflight_requests=1000000')]
hardware_us=1314.488304347825
result={'shape':b['shape'],'node_counts':counts,'dag_sha256':b['dag_sha256'],
        'before':{'limit':1024,'cycles':a['total_cycles'],'predicted_us':a['predicted_us'],'llc_flow':a['cache_flow']['LLC']},
        'after':{'limit':1000000,'cycles':b['total_cycles'],'predicted_us':b['predicted_us'],'llc_flow':b['cache_flow']['LLC']},
        'hardware_us':hardware_us,'prediction_reduction_percent':100*(1-b['predicted_us']/a['predicted_us']),
        'ratio_to_hardware_before':a['predicted_us']/hardware_us,'ratio_to_hardware_after':b['predicted_us']/hardware_us,
        'native_wall_seconds':b['native_wall_seconds'],'perf':b['perf'],
        'trace_rows':len(rows),'trace_sha256':hashlib.sha256(trace.read_bytes()).hexdigest(),
        'note':'Only cache_inflight_requests changed in hardware configuration; this also changes atomic slot capacity. After uses isolated, differentially validated host optimization, not the stock binary.'}
(out/'comparison.json').write_text(json.dumps(result,indent=2))
assert b['cache_flow']['LLC']['inflight']['peak']<1000000, 'LLC cap still reached; cannot call it nonbinding.'
assert b['cache_flow']['LLC']['blocked_cycles']['inflight_full']==0
print(json.dumps(result,indent=2),flush=True)
