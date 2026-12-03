"""Join the PPU 1.5 and 1.7 result sets without changing either simulation."""
import argparse
import json
import math
from pathlib import Path

from build_gtsim_pages import html_page


SCRIPT = r'''
function render(){
 const cs=DATA.cases.filter(matches);$('count').textContent=cs.length;
 $('body').innerHTML=cs.map(c=>`<tr>
 <td><a class="case-name" href="${DATA.viewer15}#${encodeURIComponent(c.name)}">${esc(c.name)}</a><div class="table-shape">${esc(shape(c))}</div></td>
 <td>${esc(c.family)}</td>
 <td class="num muted">${fmt(c.measured_us)}</td>
 <td class="num value"><a href="${DATA.viewer15}#${encodeURIComponent(c.name)}">${fmt(c.ppu15_us)}</a></td>
 <td class="num value"><a href="${DATA.viewer17}#${encodeURIComponent(c.name)}">${fmt(c.ppu17_us)}</a></td>
 <td class="num value">${c.speedup.toFixed(3)}×</td>
 <td class="num value">${c.time_reduction_pct.toFixed(2)}%</td>
 <td class="num muted">${c.error15_pct==null?'—':c.error15_pct.toFixed(2)+'%'}</td>
 <td><span class="badge">均已完成</span></td></tr>`).join('');
}
$('group').onchange=render;$('search').oninput=render;render();
'''


def build(base, target, output):
    first=json.loads((base/'summary.json').read_text(encoding='utf-8'))
    second=json.loads((target/'summary.json').read_text(encoding='utf-8'))
    indexed={c['name']:c for c in second['cases']}
    names={c['name'] for c in first['cases']}
    if len(names)!=49 or len(first['cases'])!=49 or len(indexed)!=49 or len(second['cases'])!=49 or names!=set(indexed):
        raise ValueError('expected the same 49 unique TileLang cases')
    rows=[]
    for a in first['cases']:
        b=indexed[a['name']]
        ra=json.loads((base/a['name']/'report.json').read_text(encoding='utf-8'))
        rb=json.loads((target/a['name']/'report.json').read_text(encoding='utf-8'))
        for key in ('family','shapes','options','source_symbol'):
            if a[key]!=b[key]:
                raise ValueError(f"case mismatch: {a['name']} {key}")
        for key in ('input_sha256','inputs_sha256','implementation_sha256','model'):
            if ra[key]!=rb[key]:
                raise ValueError(f"report mismatch: {a['name']} {key}")
        for case,report in ((a,ra),(b,rb)):
            t=case['predicted_us']
            if case['status']!='simulated' or report['status']!='simulated' or not math.isfinite(t) or t<=0 or t!=report['microseconds']:
                raise ValueError('invalid simulation result: '+a['name'])
        t15,t17=a['predicted_us'],b['predicted_us']
        measured=a.get('measured_us')
        rows.append(dict(a,ppu15_us=t15,ppu17_us=t17,speedup=t15/t17,
                         time_reduction_pct=(1-t17/t15)*100,
                         error15_pct=None if measured is None else (t15/measured-1)*100,
                         profile15_sha256=ra['profile_sha256'],profile17_sha256=rb['profile_sha256']))
    data=dict(cases=rows,viewer15=first['viewer'],viewer17=second['viewer'],
              device_label='PPU 1.5 / PPU 1.7',
              evidence_name=base.name+' 和 '+target.name,
              scenario_note='同一 TileLang IR、Shape、静态索引和 GTSim 实现。PPU 1.7 未提供的参数继承 PPU 1.5；下面的性能提升是预测值。')
    body='''<div class="card"><div class="toolbar"><select id="group"><option value="">全部分类</option></select><input id="search" placeholder="筛选用例 / Shape"><span>显示 <b id="count">49</b> 个用例</span><a class="right" href="'''+data['viewer15']+'''">1.5 流水 ↗</a><a href="'''+data['viewer17']+'''">1.7 流水 ↗</a></div>
<div class="tablewrap"><table><thead><tr><th>用例 / Shape</th><th>官方 kernel</th><th class="num">PPU 1.5 实测 / µs</th><th class="num">PPU 1.5 预测 / µs</th><th class="num">PPU 1.7 预测 / µs</th><th class="num">预测加速比</th><th class="num">预测耗时降低</th><th class="num">1.5 实测误差</th><th>状态</th></tr></thead><tbody id="body"></tbody></table></div></div>
<p class="intro small">加速比 = 1.5 预测时间 ÷ 1.7 预测时间；耗时降低 = (1 − 1.7 预测时间 ÷ 1.5 预测时间) × 100%。例如 2× 表示耗时降低 50%。点击两个预测时间可分别查看对应版本流水。<br>实卡测量尚未提供，误差留空；这里不是实机性能提升，也不是完整模型推理加速比。</p>'''
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(html_page('DeepSeek V4.1 · PPU 1.5 / 1.7 算子耗时对照',body,data,SCRIPT),encoding='utf-8')
    output.with_suffix('.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'Joined {len(rows)} cases: {output}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--target',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    build(args.base,args.target,args.output)
