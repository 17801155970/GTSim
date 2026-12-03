"""Join checked DSL and source candidates into an offline, reproducible report."""
import argparse
import base64
from collections import Counter
import gzip
import hashlib
import html
import json
from math import isclose
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def read(path):
    raw=path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix=='.gz' else raw)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--partial',action='store_true');args=p.parse_args()
    plan=read(ROOT/'plan.json');profile=read(ROOT/'freeze.json')['profile_sha256']
    rows=[];plots=[];counts=Counter();pending=[];pending_combinations=[]
    for spec in plan:
        if spec["group"]!="gemm":continue
        path=ROOT/"runs"/spec["name"]/"candidates"
        if not (path/"prior_best/report.json").exists():continue
        if read(path/"prior_best/report.json")["microseconds"]<=read(path/"baseline/report.json")["microseconds"]*.99:
            result=ROOT/"source-runs"/spec["name"]/"result.json"
            if not result.exists() or not read(result).get("panel_combination_checked"):
                pending_combinations.append(spec["name"])
    if pending_combinations and not args.partial:raise ValueError("Combination checks incomplete: "+str(pending_combinations))
    for spec in plan:
        name=spec['name'];generic=ROOT/'runs'/name;source=ROOT/'source-runs'/name
        source_needed=spec['group'] in ('gemm','attention')
        complete=(generic/'result.json').exists() and (not source_needed or (source/'result.json').exists())
        if not complete:
            pending.append(name)
            if not args.partial:raise ValueError('Search incomplete: '+name)
            continue
        g=read(generic/'result.json');assert g['status']=='complete' and g['recheck_equal']
        control=read(generic/'candidates/baseline/report.json')
        bestpath=generic/'candidates'/g['best_mode'];best=read(bestpath/'report.json');mode=g['best_mode'];kind='DSL'
        repeat=read(generic/'recheck/report.json');assert isclose(best['microseconds'],repeat['microseconds'],rel_tol=1e-10)
        variants=[dict(v,origin='DSL') for v in g['variants']]
        source_best=None
        if source_needed:
            s=read(source/'result.json');assert s['status']=='complete' and isclose(s['baseline_us'],control['microseconds'],rel_tol=1e-10)
            variants.extend(dict(v,origin='source') for v in s['variants'])
            source_best=s['best_us']
            if s['best_us'] < best['microseconds']*(1-1e-10):
                assert s['recheck_equal'] and s['best_mode']!='baseline'
                mode=s['best_mode'];kind='source';bestpath=source/mode;best=read(bestpath/'report.json')
                repeat=read(source/'recheck/report.json');assert isclose(best['microseconds'],repeat['microseconds'],rel_tol=1e-10)
                assert read(bestpath/'numeric.json')['numeric_status']=='passed'
                if spec['group']=='attention':assert read(bestpath/'gather-lowering-check.json')['status']=='passed'
        for v in variants:
            counts[v['status']]+=1
            if v['status']!='simulated':continue
            path=source/v['mode'] if v['origin']=='source' else generic/'candidates'/v['mode']
            checked=read(path/'report.json')
            assert checked['effective_parameters']==control['effective_parameters']
            assert checked['profile_sha256']==profile and checked['cache_library_sha256']==control['cache_library_sha256']
            assert isclose(checked['microseconds'],v['microseconds'],rel_tol=1e-10)
            assert best['microseconds']<=checked['microseconds']*(1+1e-10)
            if v['origin']=='source':
                proof=read(path/'source-proof.json')
                if (path/'schedule.json').exists():
                    assert proof['schedule_sha256']==hashlib.sha256((path/'schedule.json').read_bytes()).hexdigest()
                assert read(path/'numeric.json')['numeric_status']=='passed'
                if spec['group']=='attention':assert read(path/'gather-lowering-check.json')['status']=='passed'
        for receipt in (control,best,repeat):
            assert receipt['profile_sha256']==profile
            assert receipt['cache_library_sha256']==control['cache_library_sha256']
            assert receipt['cold_cache'] and not receipt['launch_overhead']
            assert receipt['effective_parameters']==control['effective_parameters']
        before,after=control['microseconds'],best['microseconds']
        row=dict(name=name,family=spec['family'],shapes=spec['shapes'],baseline_us=before,best_us=after,
            generic_best_us=g['best_us'],source_best_us=source_best,mode=mode,origin=kind,
            saving_percent=100*(1-after/before),speedup=before/after,
            ctas_before=control['accounting']['ctas'],ctas_after=best['accounting']['ctas'],
            evidence=str(bestpath.relative_to(ROOT)).replace('\\','/'),variants=variants,
            hbm_read_before=control.get('memory_stats',{}).get('bytes:HBM:read',0),
            hbm_read_after=best.get('memory_stats',{}).get('bytes:HBM:read',0),
            work_before=control['accounting']['work'],work_after=best['accounting']['work'],
            service_cycles_before=control.get('physical_service_cycles',{}),service_cycles_after=best.get('physical_service_cycles',{}))
        rows.append(row)
        pair=[]
        for title,folder,receipt in [('原调度',generic/'candidates/baseline',control),('最佳方案',bestpath,best)]:
            trace=read(folder/'trace.json.gz')
            pair.append(dict(title=title,microseconds=receipt['microseconds'],trace=trace))
        plots.append(base64.b64encode(gzip.compress(json.dumps(pair,separators=(',',':')).encode(),mtime=0)).decode())
    improved=[r for r in rows if r['saving_percent']>1e-8]
    metadata=dict(cases=len(rows),planned=len(plan),pending=pending,improved=len(improved),candidate_statuses=dict(counts),
        winners_rechecked=len(rows),pending_combinations=pending_combinations,profile_sha256=profile,source_provenance=read(ROOT/'provenance.json'))
    document=dict(metadata=metadata,rows=rows)
    stem='preview' if args.partial else 'report'
    (ROOT/(stem+'.json')).write_text(json.dumps(document,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
    lines=['# PPU 1.7 扩展寻优结果','',f'完成 {len(rows)}/49 项，其中 {len(improved)} 项改善。','',
        '| 用例 | 原调度 μs | 最佳 μs | 耗时减少 | 最佳候选 |','|---|---:|---:|---:|---|']
    body=[]
    for i,r in enumerate(rows):
        lines.append(f"| {r['name']} | {r['baseline_us']:.6f} | {r['best_us']:.6f} | {r['saving_percent']:.3f}% | {r['origin']} / {r['mode']} |")
        cells=[f'<button data-case="{i}">{html.escape(r["name"])}</button>',f'{r["baseline_us"]:.4f}',f'{r["generic_best_us"]:.4f}',
            '—' if r['source_best_us'] is None else f'{r["source_best_us"]:.4f}',f'{r["best_us"]:.4f}',f'{r["saving_percent"]:.2f}%',
            html.escape(r['origin']+' / '+r['mode'])]
        body.append('<tr>'+''.join('<td>'+c+'</td>' for c in cells)+'</tr>')
    lines+=['','基线来自逐项哈希匹配的完整回放；最终赢家均有独立冷缓存复跑。未改变硬件参数。',
        '源码候选有覆盖范围明确的 CPU 数值重建；DSL 候选使用算术不变及地址/依赖检查。详见 README.md 和逐项证据。',
        '失败、无变化和变慢候选保留在 JSON 与 HTML 中。Attention 的 16 头布局冲突不计入最优。']
    if pending:lines+=['','仍在运行：'+', '.join(pending)]
    if pending_combinations:lines+=['','组合核验仍在运行：'+', '.join(pending_combinations)]
    (ROOT/(stem+'.md')).write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    payload=json.dumps(dict(**document,plots=plots),ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    page=(ROOT/'report_template.html').read_text(encoding='utf-8').replace('@@ROWS@@',''.join(body)).replace('@@DATA@@',payload)
    (ROOT/(stem+'.html')).write_text(page,encoding='utf-8',newline='\n')
    print(json.dumps(metadata,ensure_ascii=True))


if __name__=='__main__':main()
