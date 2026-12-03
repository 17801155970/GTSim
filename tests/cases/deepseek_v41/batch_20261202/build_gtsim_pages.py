"""Build self-contained offline tile timelines and timing table from run_gtsim outputs."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

from hardware_results import attach_hardware, load_hardware

HERE = Path(__file__).resolve().parent
VIEWER = 'DeepSeek-V4.1-PPU15-tile-traces.html'
TABLE = 'DeepSeek-V4.1-PPU15-tile-time-comparison.html'
COLORS = {'HBM':'#5471d9','LLC':'#397ca6','NoC / RETURN':'#6085a1','L2':'#35a0aa',
          'KVD':'#63a782','TSM':'#a59647','VALU':'#db9450','CUBE':'#a66ac2',
          'SFU':'#cb719a','SHFL':'#819467'}


def resource_group(resource):
    key = resource.split(':')[-1]
    return {'SIMD':'VALU','RETURN':'NoC / RETURN','L2_WRITE':'L2'}.get(key,key)


def compact_trace(path, cycles_per_us):
    """Retain every service segment, including sharing changes; no time averaging."""
    events, details, detail_ids = [], [], {}
    end = 0
    for line in path.open(encoding='utf-8'):
        event = json.loads(line)
        if event['event'] == 'cta_complete':
            end = max(end,event['cycle']/cycles_per_us)
        if event['event'] != 'service':
            continue
        start, stop = event['cycle']/cycles_per_us, event['end']/cycles_per_us
        if stop <= start:
            continue
        end = max(end,stop)
        for resource, work in event['work_cycles'].items():
            if work <= 0:
                continue
            group = resource_group(resource)
            stage = event.get('stage','')
            lane = ('访存服务' if stage.startswith('memory:') else
                    '稳态流水' if stage == 'steady' else '首段服务')
            detail = (group, lane, resource, stage, event.get('region',''),
                      event.get('iteration',0), event.get('phase',0), event.get('lane',0))
            if detail not in detail_ids:
                detail_ids[detail] = len(details)
                details.append(detail)
            events.append([start,stop,detail_ids[detail],event.get('speed',1)])
    events.sort(key=lambda e:(e[0],e[1],e[2]))
    return dict(end_us=end,details=details,events=events)


CSS = '''
:root{font-family:system-ui,"Microsoft YaHei",sans-serif;color:#233343;background:#f4f6fa;font-size:14px}
*{box-sizing:border-box}body{margin:0}main{max-width:1560px;margin:auto;padding:28px 30px 40px}
h1{font-size:26px;font-weight:650;margin:6px 0 8px;letter-spacing:-.5px}h2{font-size:17px;margin:0}
a{color:#3260ab;text-decoration:none}a:hover{text-decoration:underline}.eyebrow{font-size:12px;letter-spacing:1.7px;color:#60738a}
.intro{color:#65758a;line-height:1.7;margin:0 0 19px}.card{background:white;border:1px solid #dce3ec;border-radius:12px;margin-bottom:16px;overflow:hidden}
.toolbar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:14px 18px;border-bottom:1px solid #e7ecf1}
button,select,input{font:inherit;background:white;border:1px solid #cbd5e1;border-radius:6px;padding:7px 10px;color:#243449}
button{cursor:pointer}button:hover{background:#edf3fb}select{max-width:100%}#case{flex:1;min-width:280px}#search{width:205px}
.metadata{display:grid;grid-template-columns:1.15fr 1fr;gap:12px 24px;padding:18px;line-height:1.8}.label{color:#748295;font-size:12px}.shape{font-size:16px;font-weight:600;word-break:break-word}
.muted{color:#7c8998}.small{font-size:12px}.badge{display:inline-block;background:#e8f3ed;color:#2b7354;border-radius:5px;font-size:12px;padding:2px 7px}.warn{background:#fff1db;color:#95621e}
.hint{padding:11px 18px;font-size:12px;color:#63738a;line-height:1.7;background:#f9fbfd}.plothead{display:flex;justify-content:space-between;align-items:center;padding:14px 18px;gap:10px;flex-wrap:wrap}
.plotwrap{overflow:auto;max-height:590px;position:relative;border-top:1px solid #e7ecf1;border-bottom:1px solid #e7ecf1;touch-action:none}
canvas{display:block;width:100%;cursor:crosshair}.legend{display:flex;gap:17px;flex-wrap:wrap;padding:10px 18px;color:#6e7d8d;font-size:12px}.dot{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px}
.comparison{padding:18px}.comparison table{max-width:720px}.value{font-variant-numeric:tabular-nums;font-weight:650}.note{color:#65758a;font-size:12px;line-height:1.8;padding:0 18px 16px}
table{width:100%;border-collapse:collapse;font-size:13px}th{text-align:left;font-size:12px;color:#64758c;font-weight:550;background:#f8fafc}td,th{padding:11px 14px;border-bottom:1px solid #e8edf3}td.num,th.num{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}tr:last-child td{border-bottom:0}tbody tr:hover{background:#f7faff}.tablewrap{overflow:auto}.case-name{font-weight:550;font-size:13px}.table-shape{font-family:ui-monospace,monospace;font-size:11px;color:#728297;margin-top:5px}#tip{position:fixed;display:none;z-index:5;pointer-events:none;max-width:420px;white-space:pre-line;background:#1e2e42;color:#f4f8fc;padding:10px 13px;border-radius:7px;font-size:12px;line-height:1.7;box-shadow:0 5px 25px #22334433}
.footer{font-size:11px;color:#8894a2;line-height:1.8;margin-top:18px}.empty{padding:45px;text-align:center;color:#7d8998}.right{margin-left:auto}.stats{display:flex;gap:25px;padding:14px 18px;color:#64748b}.stats b{font-size:20px;color:#283d54;margin-right:5px}
@media(max-width:750px){main{padding:18px 10px}.metadata{grid-template-columns:1fr}h1{font-size:21px}#search{width:100%}.toolbar{gap:7px}.plothead{padding:12px}.stats{gap:14px;flex-wrap:wrap}}
'''

COMMON_JS = '''
const $=id=>document.getElementById(id), esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=n=>n==null?'待提供':Number(n).toLocaleString('en-US',{minimumFractionDigits:3,maximumFractionDigits:3});
function shape(c){return Object.entries(c.shapes).map(([k,v])=>k+'='+v).join(' · ')}
function matches(c){return (!$('group').value||c.group===$('group').value)&&(!$('backend')||!$('backend').value||c.backend===$('backend').value)&&JSON.stringify([c.name,c.family,c.shapes,c.source_symbol]).toLowerCase().includes($('search').value.toLowerCase())}
const pct=n=>n==null?'—':(n>=0?'+':'')+n.toFixed(2)+'%';
function hardwareValue(c,key){return c.hardware?.status==='failed'?'失败':c.hardware?.[key]==null?'待提供':fmt(c.hardware[key])}
function hardwareRows(c){return ['hot','cold'].map(k=>`<tr><td>PPU 1.5 实机 · ${k==='hot'?'热态':'冷态'}中位数</td><td class="num value">${hardwareValue(c,k+'_median_us')}${c.hardware?.[k+'_median_us']!=null?' µs':''}</td><td>内网实测 · ${esc(c.hardware?.backend||'TileLang')}</td></tr>`).join('')}
function errorRows(c){return ['hot','cold'].map(k=>`<tr><td>1.5 预测相对${k==='hot'?'热态':'冷态'}误差</td><td class="num">${pct(c['error15_'+k+'_pct'])}</td><td>(1.5 预测 / 对应实测 − 1) × 100%</td></tr>`).join('')}
for(const g of [...new Set(DATA.cases.map(c=>c.group))])$('group').add(new Option(({gemm:'GEMM',quant:'量化 / QDQ',mhc:'mHC / Sinkhorn',attention:'Attention'})[g]||g,g));
'''

VIEW_JS = r'''
let selected=null,trace=null,rows=[],expanded=new Set(),range=[0,1],generation=0,drag=null,hits=[];
const canvas=$('plot'),ctx=canvas.getContext('2d'),LEFT=176,TOP=35,RH=34;
function fillSelect(){let old=$('case').value;const cs=DATA.cases.filter(matches);$('case').replaceChildren(...cs.map(c=>new Option(c.name,c.name)));if(cs.some(c=>c.name===old))$('case').value=old;if(cs.length)loadCase($('case').value);else{$('meta').innerHTML='没有匹配用例';trace=null;draw()}}
async function loadCase(name){const token=++generation;selected=DATA.cases.find(c=>c.name===name);if(!selected)return;const c=selected;history.replaceState(null,'','#'+encodeURIComponent(name));
 $('meta').innerHTML=`<div><div class="label">输入 Shape</div><div class="shape">${esc(shape(c))}</div><div class="small muted">${esc(c.family)} · ${esc(c.source_symbol)}</div></div><div><div class="label">来源与场景</div><div>DeepSeek 官方 TileLang 源码 · 官方模型宽度</div><div class="small muted">batch / token / context 为测试选定；${c.group==='attention'?'使用因果有效的合成索引，未运行模型 Indexer':'独立算子测试，非完整模型推理'}。</div></div>`;
 $('compare').innerHTML=hardwareRows(c)+`<tr><td>GTSim-tile · ${esc(DATA.device_label)}</td><td class="num value">${c.predicted_us==null?'未完成':fmt(c.predicted_us)+' µs'}</td><td>完整 grid · 冷启动</td></tr>`+errorRows(c);
 if(DATA.baseline_label&&c.baseline_us!=null)$('compare').insertAdjacentHTML('beforeend',`<tr><td>GTSim-tile · ${esc(DATA.baseline_label)}</td><td class="num value">${fmt(c.baseline_us)} µs</td><td>同一 IR、Shape 和模型，原参数</td></tr><tr><td>相对 ${esc(DATA.baseline_label)} 预测加速比</td><td class="num value">${c.speedup.toFixed(3)}×</td><td>旧预测时间 ÷ 新预测时间；不是实机提速</td></tr>`);
 $('status').textContent=c.status==='simulated'?'已完成':'未完成';$('status').className='badge'+(c.status==='simulated'?'':' warn');
 $('traceinfo').textContent='正在解压离线流水…';trace=null;draw();
 const packed=$('payload-'+name);if(!packed){$('traceinfo').textContent='没有流水记录：'+(c.diagnostic||c.status);return}
 try{const bytes=Uint8Array.from(atob(packed.textContent.trim()),c=>c.charCodeAt(0));const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));const obj=JSON.parse(await new Response(stream).text());if(token!==generation)return;trace=obj;expanded=new Set();range=[0,Math.max(trace.end_us,0.001)];makeRows();draw();$('traceinfo').textContent=`CTA 0 的资源服务片段${c.options.stage==='prefill'?'（首个 query，掩码最多）':''} · CTA 0 记录至 ${fmt(trace.end_us)} µs · 全 grid ${fmt(c.predicted_us)} µs`}
 catch(e){if(token===generation)$('traceinfo').textContent='解压失败，请用新版 Chrome / Edge 打开。'+e.message}
}
function makeRows(){const groups=new Map();for(let i=0;i<trace.details.length;i++){const d=trace.details[i];if(!groups.has(d[0]))groups.set(d[0],new Set());groups.get(d[0]).add(d[1]+'|'+d[2])}const order=Object.keys(DATA.colors);rows=[];for(const group of [...groups.keys()].sort((a,b)=>order.indexOf(a)-order.indexOf(b))){rows.push({group,label:group,parent:true});if(expanded.has(group))for(const lane of [...groups.get(group)].sort())rows.push({group,lane,label:lane.split('|')[0]+' · '+lane.split('|')[1],parent:false})}}
let drawing=false;function requestDraw(){if(!drawing){drawing=true;requestAnimationFrame(()=>{drawing=false;draw()})}}
function draw(){const w=Math.max(500,$('plotwrap').clientWidth),h=Math.max(200,TOP+rows.length*RH+20),dpr=devicePixelRatio||1;canvas.style.height=h+'px';canvas.width=w*dpr;canvas.height=h*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);ctx.fillStyle='#fff';ctx.fillRect(0,0,w,h);hits=[];if(!trace){ctx.fillStyle='#8995a2';ctx.font='13px system-ui';ctx.fillText('等待流水数据',200,90);return}
const pw=w-LEFT-16,x=t=>LEFT+(t-range[0])/(range[1]-range[0])*pw;
ctx.font='11px system-ui';for(let i=0;i<=8;i++){let t=range[0]+i*(range[1]-range[0])/8,px=x(t);ctx.strokeStyle='#e9edf3';ctx.beginPath();ctx.moveTo(px,TOP-10);ctx.lineTo(px,h-10);ctx.stroke();ctx.fillStyle='#778597';ctx.textAlign=i===8?'right':'left';ctx.fillText(t.toFixed(range[1]-range[0]<1?4:2)+' µs',px+2,19)}ctx.textAlign='left';
rows.forEach((r,i)=>{const y=TOP+i*RH;ctx.fillStyle=r.parent?'#f4f7fb':'#fbfcfe';ctx.fillRect(0,y,LEFT-1,RH);ctx.strokeStyle='#edf1f6';ctx.beginPath();ctx.moveTo(0,y+RH);ctx.lineTo(w,y+RH);ctx.stroke();ctx.fillStyle=r.parent?'#2c3e55':'#7d8999';ctx.font=r.parent?'600 12px system-ui':'10px system-ui';ctx.fillText((r.parent?(expanded.has(r.group)?'▾  ':'▸  '):'    ')+r.label,12,y+21,LEFT-20)});
const index=new Map(rows.map((r,i)=>[r.group+'|'+(r.parent?'*':r.lane),i]));ctx.save();ctx.beginPath();ctx.rect(LEFT,TOP,pw,h-TOP);ctx.clip();
for(const e of trace.events){if(e[1]<range[0]||e[0]>range[1])continue;const d=trace.details[e[2]],xs=x(Math.max(e[0],range[0])),xe=x(Math.min(e[1],range[1]));for(const key of [d[0]+'|*',d[0]+'|'+d[1]+'|'+d[2]]){const ri=index.get(key);if(ri===undefined)continue;const y=TOP+ri*RH+7;ctx.fillStyle=DATA.colors[d[0]]||'#8899aa';ctx.globalAlpha=rows[ri].parent?.75:.9;ctx.fillRect(xs,y,Math.max(.8,xe-xs),20);hits.push({e,ri,xs,xe:Math.max(xs+1,xe)})}}ctx.restore();ctx.globalAlpha=1;
$('range').textContent=range[0].toFixed(3)+' – '+range[1].toFixed(3)+' µs';
}
canvas.addEventListener('wheel',e=>{if(!trace)return;e.preventDefault();const box=canvas.getBoundingClientRect(),px=e.clientX-box.left;if(px<LEFT)return;const fraction=Math.max(0,Math.min(1,(px-LEFT)/(box.width-LEFT-16))),total=Math.max(trace.end_us,.001),width=Math.min(total,Math.max(total/1e5,(range[1]-range[0])*Math.exp(e.deltaY*.0017))),anchor=range[0]+fraction*(range[1]-range[0]),lo=Math.max(0,Math.min(total-width,anchor-fraction*width));range=[lo,lo+width];$('tip').style.display='none';requestDraw()},{passive:false});
canvas.addEventListener('pointerdown',e=>{if(!trace)return;const b=canvas.getBoundingClientRect(),px=e.clientX-b.left,y=e.clientY-b.top,ri=Math.floor((y-TOP)/RH);if(px<LEFT){const r=rows[ri];if(r?.parent){expanded.has(r.group)?expanded.delete(r.group):expanded.add(r.group);makeRows();draw()}return}drag={x:e.clientX,range:[...range],width:b.width};canvas.setPointerCapture(e.pointerId)});
canvas.addEventListener('pointermove',e=>{if(!trace)return;if(drag){const dx=(e.clientX-drag.x)/(drag.width-LEFT-16)*(drag.range[1]-drag.range[0]),width=drag.range[1]-drag.range[0],lo=Math.max(0,Math.min(trace.end_us-width,drag.range[0]-dx));range=[lo,lo+width];requestDraw();return}const b=canvas.getBoundingClientRect(),px=e.clientX-b.left,ri=Math.floor((e.clientY-b.top-TOP)/RH);let hit=null;for(let i=hits.length-1;i>=0;i--){let h=hits[i];if(h.ri===ri&&px>=h.xs&&px<=h.xe){hit=h;break}}if(!hit){$('tip').style.display='none';return}const ev=hit.e,d=trace.details[ev[2]];$('tip').textContent=`${d[0]} · ${d[2]}\n${d[3]} · region ${d[4]} · iteration ${d[5]}\n${fmt(ev[0])} → ${fmt(ev[1])} µs\n服务片段 ${fmt(ev[1]-ev[0])} µs · speed ${ev[3].toPrecision(4)}\nphase ${d[6]} · stream lane ${d[7]}`;$('tip').style.display='block';$('tip').style.left=Math.max(8,Math.min(innerWidth-350,e.clientX+14))+'px';$('tip').style.top=Math.max(8,Math.min(innerHeight-165,e.clientY+16))+'px'});
canvas.addEventListener('pointerup',()=>drag=null);canvas.addEventListener('pointercancel',()=>drag=null);canvas.addEventListener('pointerleave',()=>$('tip').style.display='none');
$('fit').onclick=()=>{if(trace){range=[0,Math.max(trace.end_us,.001)];draw()}};$('expand').onclick=()=>{if(trace){expanded=new Set(trace.details.map(d=>d[0]));makeRows();draw()}};$('collapse').onclick=()=>{if(trace){expanded.clear();makeRows();draw()}};
$('case').onchange=()=>loadCase($('case').value);$('search').oninput=fillSelect;$('group').onchange=fillSelect;new ResizeObserver(requestDraw).observe($('plotwrap'));
const fromHash=decodeURIComponent(location.hash.slice(1));fillSelect();if(DATA.cases.some(c=>c.name===fromHash)){$('case').value=fromHash;loadCase(fromHash)}
'''

TABLE_JS = """
if(DATA.baseline_label){const h=document.querySelector('thead tr');h.insertAdjacentHTML('beforeend',`<th class="num">${esc(DATA.baseline_label)}预测 / µs</th><th class="num">预测加速比</th>`)}
function render(){const cs=DATA.cases.filter(matches);$('count').textContent=cs.length;$('body').innerHTML=cs.map(c=>`<tr><td><a class="case-name" href="${DATA.viewer}#${encodeURIComponent(c.name)}">${esc(c.name)}</a><div class="table-shape">${esc(shape(c))}</div></td><td>${esc(c.family)}</td><td class="num">${hardwareValue(c,'hot_median_us')}</td><td class="num">${hardwareValue(c,'cold_median_us')}</td><td class="num value">${c.predicted_us==null?'未完成':fmt(c.predicted_us)}</td><td class="num">${pct(c.error15_hot_pct)}</td><td class="num">${pct(c.error15_cold_pct)}</td><td><span class="badge ${c.hardware?.status==='failed'?'warn':''}">${c.hardware?.status==='failed'?'实测失败':c.hardware?'实测通过':'实测待提供'}</span><div class="small muted">仿真${c.status==='simulated'?'已完成':'未完成'}</div></td>${DATA.baseline_label?`<td class="num">${c.baseline_us==null?'—':fmt(c.baseline_us)}</td><td class="num">${c.speedup==null?'—':c.speedup.toFixed(3)+'×'}</td>`:''}</tr>`).join('')}
$('group').onchange=render;$('search').oninput=render;render();
"""


def html_page(title, body, data, script, payloads=''):
    safe_json = json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{CSS}</style><body><main><div class="eyebrow">DEEPSEEK V4.1 / {data['device_label']} / TILE MODEL</div><h1>{title}</h1><p class="intro">{data.get('intro_note', '官方 TileLang 实现 · 49 个用例 · 完整 grid 预测 · 实卡测量待补入')}<br>{data['scenario_note']}</p>{body}<div class="footer">源码：<a href="https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017">DeepSeek-V4.1-Flash-1017</a> @ 1bae0e108899 · 编译器：tilelang-for-sail @ cd65f13dbfff · GTSim tile basic · 精确实现及参数哈希见报告<br>模型宽度来自官方配置；batch、token、context 为 benchmark 选定。结果是独立算子冷启动估算，不等同于完整 DeepSeek 推理性能。<br>页面完全离线，无外部脚本、字体或网络请求。版本与报告见同目录 {data['evidence_name']}。</div></main><div id="tip"></div>{payloads}<script>const DATA={safe_json};{COMMON_JS}{script}</script></body></html>'''


def build(roots, destination, require_complete=False, device='ppu15', profile=None, baseline=None, hardware_path=None):
    from model_cases import important_cases
    global VIEWER, TABLE
    tag=device.upper()
    device_label={'ppu15':'PPU 1.5','ppu17':'PPU 1.7'}[device]
    VIEWER=f'DeepSeek-V4.1-{tag}-tile-traces.html'
    TABLE=f'DeepSeek-V4.1-{tag}-tile-time-comparison.html'
    evidence_name=f'DeepSeek-V4.1-{tag}-tile-data'
    profile_hash=hashlib.sha256(profile.read_bytes()).hexdigest() if profile else None
    if device!='ppu15' and profile is None:
        raise ValueError('a nondefault device requires --profile to verify the simulation identity')
    destination.mkdir(parents=True,exist_ok=True)
    evidence = destination/evidence_name
    evidence.mkdir(exist_ok=True)
    if profile:
        (evidence/'device.cfg').write_bytes(profile.read_bytes())
    (evidence/'source_provenance.json').write_bytes((HERE/'source/provenance.json').read_bytes())
    hardware = load_hardware(hardware_path)
    cases, payloads, hosts = [], [], []
    for spec in important_cases():
        if spec['backend'] != 'tilelang':
            continue
        found = [root/spec['name'] for root in roots if (root/spec['name']/'run.json').exists()]
        if len(found)>1:
            raise ValueError('ambiguous repeated run: '+spec['name'])
        row = dict(spec,status='not_run',predicted_us=None,measured_us=None)
        if found:
            folder=found[0]
            run=json.loads((folder/'run.json').read_text(encoding='utf-8'))
            if run['case'] != spec:
                raise ValueError('case manifest mismatch: '+spec['name'])
            row.update({k:run[k] for k in ('status','predicted_us','diagnostic') if k in run})
            hosts.append(dict(name=spec['name'],export=run.get('export'),simulate=run.get('simulate'),host=run.get('host')))
            out=evidence/spec['name'];out.mkdir(exist_ok=True)
            for name in ('case.json','run.json','report.json','tile_inputs.json','export.command.json','simulate.command.json','export.log'):
                if (folder/name).exists():
                    (out/name).write_bytes((folder/name).read_bytes())
            if (folder/'bundle.json').exists():
                (out/'bundle.json.gz').write_bytes(gzip.compress((folder/'bundle.json').read_bytes(),mtime=0))
            prepared=folder/'prepared-family/manifest.json'
            if prepared.exists():
                (out/'host_preparation_manifest.json.gz').write_bytes(gzip.compress(prepared.read_bytes(),mtime=0))
            if row['status']=='simulated':
                report=json.loads((folder/'report.json').read_text())
                if profile_hash and report['profile_sha256']!=profile_hash:
                    raise ValueError('simulation profile mismatch: '+spec['name'])
                if row['predicted_us']!=report['microseconds']:
                    raise ValueError('run/report time mismatch: '+spec['name'])
                if baseline:
                    previous_path=baseline/spec['name']/'report.json'
                    previous=json.loads(previous_path.read_text())
                    for key in ('input_sha256','inputs_sha256','implementation_sha256','model'):
                        if previous[key]!=report[key]:
                            raise ValueError('baseline '+key+' mismatch: '+spec['name'])
                    if previous['status']!='simulated':
                        raise ValueError('baseline did not finish: '+spec['name'])
                    row['baseline_us']=previous['microseconds']
                    row['speedup']=previous['microseconds']/report['microseconds']
                    (out/'baseline_report.json').write_bytes(previous_path.read_bytes())
                if (folder/'trace.jsonl').exists():
                    trace=compact_trace(folder/'trace.jsonl',report['cycles']/report['microseconds'])
                    packed=gzip.compress(json.dumps(trace,separators=(',',':')).encode(),mtime=0)
                else:
                    # Rebuild offline pages from archived evidence without rerunning simulation.
                    packed=(folder/'trace.compact.json.gz').read_bytes()
                    trace=json.loads(gzip.decompress(packed))
                (out/'trace.compact.json.gz').write_bytes(packed)
                row['trace_end_us']=trace['end_us']
                row['service_segments']=len(trace['events'])
                payloads.append('<script type="application/octet-stream" id="payload-'+spec['name']+'">'+base64.b64encode(packed).decode()+'</script>')
        attach_hardware(row, hardware, row.get('baseline_us') if device=='ppu17' else row['predicted_us'])
        cases.append(row)
    if require_complete:
        missing=[c['name'] for c in cases if c['status']!='simulated']
        if missing:
            raise ValueError('cannot publish incomplete suite: '+', '.join(missing))
    data=dict(cases=cases,colors=COLORS,viewer=VIEWER,table=TABLE,
              device_label=device_label,evidence_name=evidence_name,
              baseline_label='PPU 1.5' if baseline else None,profile_sha256=profile_hash,
              scenario_note=('PPU 1.7 使用用户提供的 HBM / Cube / Vector 参数，其余继承 PPU 1.5；保持相同编译实现。'
                             if device=='ppu17' else 'PPU 1.5 当前参数场景；未完成实卡校准。'))
    if hardware:
        data['hardware_metadata']=hardware['metadata']
        data['intro_note']='官方 TileLang 实现 · 49 个用例 · 内网 PPU 1.5 热态 / 冷态中位数已补入'
        data['scenario_note']+=' 实测按用例名与后端关联；原始计时协议及编译日志未随汇总表提供。'
    body='''<div class="card"><div class="toolbar"><select id="group"><option value="">全部分类</option></select><input id="search" placeholder="筛选用例 / Shape"><select id="case" aria-label="选择用例"></select><a href="'''+TABLE+'''">耗时汇总 ↗</a></div><div class="metadata" id="meta"></div></div>
<div class="card"><div class="plothead"><h2>GTSim-tile 模拟流水 <span id="status" class="badge"></span></h2><div><button id="expand">展开全部</button> <button id="collapse">收起</button> <button id="fit">完整区间</button></div></div><div class="hint">点击组件名前的小三角展开；鼠标滚轮缩放，拖动平移，悬停查看片段。<span id="range" class="right"></span><br><span id="traceinfo"></span></div><div class="plotwrap" id="plotwrap"><canvas id="plot"></canvas></div><div class="hint">图中仅记录 CTA 0；它参与全 grid 的资源竞争，图宽不是算子总时长。色块表示带宽 / 算力服务区间，空白可能是等待、依赖或传输时延。同一任务可同时占用多个资源，各行时长不可直接相加。</div><div class="comparison"><h2>整体耗时对比</h2><table style="margin-top:10px"><thead><tr><th>来源</th><th class="num">时间</th><th>口径</th></tr></thead><tbody id="compare"></tbody></table></div></div>'''
    table_body='''<div class="card"><div class="toolbar"><select id="group"><option value="">全部分类</option></select><input id="search" placeholder="筛选用例 / Shape"><span>显示 <b id="count">49</b> 个用例</span><a class="right" href="'''+VIEWER+'''">模拟流水浏览器 ↗</a></div><div class="tablewrap"><table><thead><tr><th>用例 / Shape</th><th>官方 kernel</th><th class="num">1.5 热态 / µs</th><th class="num">1.5 冷态 / µs</th><th class="num">GTSim-tile / µs</th><th class="num">1.5 热态误差</th><th class="num">1.5 冷态误差</th><th>状态</th></tr></thead><tbody id="body"></tbody></table></div></div><p class="intro small">误差口径：(PPU 1.5 预测时间 / 对应热态或冷态实机中位数 − 1) × 100%；负值表示预测偏快。PPU 1.7 无实卡数据；失败项不计算误差。完整 85 项实测请看 PPU 1.5 / 1.7 联合耗时表。</p>'''
    (destination/VIEWER).write_text(html_page('DeepSeek V4.1 · '+device_label+' · 模拟流水与实测对照',body,data,VIEW_JS,''.join(payloads)),encoding='utf-8',newline='\n')
    (destination/TABLE).write_text(html_page('DeepSeek V4.1 · '+device_label+' · 算子耗时汇总',table_body,data,TABLE_JS),encoding='utf-8',newline='\n')
    (evidence/'summary.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
    (evidence/'host_times.json').write_text(json.dumps(hosts,indent=2),encoding='utf-8',newline='\n')
    for i,root in enumerate(roots):
        if (root/'simulation_sources.json').exists():
            (evidence/f'simulation_sources_{i}.json').write_bytes((root/'simulation_sources.json').read_bytes())
    print(json.dumps(dict(cases=len(cases),completed=sum(c['status']=='simulated' for c in cases),
                         viewer_bytes=(destination/VIEWER).stat().st_size),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path,nargs='+')
    parser.add_argument('--result',required=True,type=Path)
    parser.add_argument('--require-complete',action='store_true')
    parser.add_argument('--device',choices=['ppu15','ppu17'],default='ppu15')
    parser.add_argument('--profile',type=Path)
    parser.add_argument('--baseline',type=Path,help='PPU 1.5 evidence directory; input/model hashes must match')
    parser.add_argument('--hardware',type=Path,help='PPU 1.5 hot/cold median JSON')
    args=parser.parse_args()
    build(args.runs,args.result,args.require_complete,args.device,args.profile,args.baseline,args.hardware)
