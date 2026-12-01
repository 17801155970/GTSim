import csv,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
old=json.loads((root.parent/'public-perf-review-20261130/old_payload.json').read_bytes())
measured={(c['source'],c['name']):1000*c['latency'] for c in old['cases'] if c['status']=='success'}
rows=json.loads((root.parent/'public-perf-review-20261130/comparison.json').read_bytes())
paths={'mha_fwd_bhsd':'mha_bhsd_full.json','mha_fwd_bshd':'mha_bshd_full.json','moe_routed':'moe_missing_routes.json','mha_inference_ppu':'mha_combine_uninitialized.json'}
for row in rows:
    row['measured_us']=measured[row['source'],row['benchmark']]
    row.update(simulated_us=None,error_percent=None,status='full_replay_pending',errors=[],reports=[])
    results=[]
    for kernel in row['kernels']:
        path=root/paths.get(kernel,kernel+'.json')
        if path.exists():
            result=json.loads(path.read_bytes());results.append(result)
            row['reports'].append(dict(path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            if result.get('status')!='passed':row['errors'].append(result.get('diagnostic','failed'))
    if row['errors']:row['status']='blocked_by_input_or_IR'
    elif len(results)==len(row['kernels']) and all(r.get('status')=='passed' and 'total_cycles' in r for r in results):
        value=sum(r['total_cycles']/r['core_frequency_mhz'] for r in results)
        row.update(status='passed_full_grid',simulated_us=value,error_percent=100*(value/row['measured_us']-1),policy='serial_sum_cold_kernels')
(root/'comparison.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
with (root/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=['source','benchmark','status','measured_us','simulated_us','error_percent'],extrasaction='ignore');writer.writeheader();writer.writerows(rows)
print(json.dumps([{k:r.get(k) for k in ('name','status','simulated_us','error_percent')} for r in rows],ensure_ascii=False,indent=2))
