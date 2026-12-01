from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'report-template.html').read_text(encoding='utf8')
s=s.replace('<label>warp<select id="warpSelect">','<label>kernel<select id="kernelSelect"></select></label><label>warp<select id="warpSelect">')
a=s.index('const choices=');b=s.index('function merge(',a)
s=s[:a]+'''
const choices=data.cases;
$('traceCase').innerHTML=choices.map(c=>`<option value="${c.benchmark}">${esc(c.name)}${c.simulated_us===null?'（未完整配对）':''}</option>`).join('');
let trace=[],hits=[],filtered=[];
const currentCase=()=>choices.find(c=>c.benchmark===$('traceCase').value);
const currentKernel=()=>currentCase().kernels.find(k=>k.key===$('kernelSelect').value);
const maxEnd=()=>trace.reduce((m,r)=>Math.max(m,Number(r.end)),0);
function setCase(){
 const c=currentCase();$('shape').textContent=c.shape;
 $('kernelSelect').innerHTML=c.kernels.map(k=>`<option value="${k.key}">${esc(k.label)}${k.trace_key?'':'（暂无流水）'}</option>`).join('');
 $('kernelSelect').disabled=c.kernels.length===1;
 const hasTotal=c.simulated_us!==null;
 const max=hasTotal?Math.max(c.measured_us,c.simulated_us):c.measured_us;
 $('comparison').innerHTML=`<div class="comparison-head"><h2>整体耗时对比</h2><span>${hasTotal?`仿真比实测${c.error_percent>=0?'高':'低'} <b>${fmt(Math.abs(c.error_percent),1)}%</b> · ${fmt(c.simulated_us/c.measured_us,2)}×`:esc(c.status)}</span></div>
 <div class="compare-row"><span>实机测量</span><div class="track"><div class="fill real" style="width:${c.measured_us/max*100}%"></div></div><b>${fmt(c.measured_us)} µs</b></div>
 <div class="compare-row"><span>GTSim</span><div class="track">${hasTotal?`<div class="fill sim" style="width:${c.simulated_us/max*100}%"></div>`:''}</div><b>${hasTotal?fmt(c.simulated_us)+' µs':'未完成'}</b></div>
 ${c.kernels.length>1?`<p class="small">仿真子核：${c.kernels.map(k=>esc(k.label)+' '+(k.simulated_us===null?'未完成':fmt(k.simulated_us)+' µs')).join(' → ')}。${hasTotal?'总耗时为串行子核之和，各子核冷启动。':'子核结果不冒充整个算子的时间，不计算整体偏差。'}</p>`:''}
 <p class="small">${esc(c.note)}</p>
 <p class="small">GTSim ${esc(c.simulator_labels.join(' / ')||'暂无完整结果')}。上图仅为所选 kernel 的 CTA 0；耗时对比使用完整 grid 的总周期（含 drain），不是上图末端。</p>
 <p class="small">实测：<a href="${esc(data.ci_url)}" target="_blank" rel="noreferrer">阿里公开 CI · ZW-M890P</a>，改动前版本测量值（原报告 Old）。<a href="${esc(c.source_url)}" target="_blank" rel="noreferrer">官方实现</a><br>仿真为 1.3 GHz、冷启动；实测频率/缓存状态及机器码尚未完全对齐，偏差仅作初步对照。</p>`;
 setKernel();
}
function setKernel(){
 const k=currentKernel(),t=data.traces[k.trace_key];
 $('traceArea').hidden=!t;$('emptyTrace').hidden=!!t;$('nodeDetails').hidden=!t;$('nodeDetails').open=false;
 for(const id of ['warpSelect','cycleLo','cycleHi','drawButton','fullButton','earlyButton'])$(id).disabled=!t;
 if(!t){trace=[];hits=[];filtered=[];$('warpSelect').innerHTML='<option>—</option>';$('cycleLo').value='';$('cycleHi').value='';$('emptyTrace').textContent=currentCase().note;return;}
 trace=t.rows.map(r=>Object.fromEntries(t.columns.map((c,i)=>[c,r[i]])));
 const ws=[...new Set(trace.map(r=>Number(r.warp)))].sort((a,b)=>a-b);
 $('warpSelect').innerHTML='<option value="all">所有 warp</option>'+ws.map(w=>`<option value="${w}">warp ${w}</option>`).join('');
 $('cycleLo').value=0;$('cycleHi').value=maxEnd();$('nodeInfo').textContent='点击图中条带查看节点。';draw();
}
''' + s[b:]
s=s.replace("const meta=data.cases.find(c=>c.benchmark===$('traceCase').value).report;", "const meta=currentKernel().report;")
s=s.replace('Math.max(...trace.map(r=>Number(r.end)))','maxEnd()')
s=s.replace("const t=data.traces[$('traceCase').value];download", "const t=data.traces[currentKernel().trace_key];download")
a=s.index('const originalSetCase=');b=s.index('setCase();window.reportReady=true;',a)
s=s[:a]+"$('kernelSelect').onchange=setKernel;\n"+s[b:]
s=s.replace('width:110px','width:100px').replace('#traceCase{min-width:215px}', '#traceCase{min-width:180px;max-width:285px}#kernelSelect{max-width:225px}')
s=s.replace("$('fuLegend').innerHTML=", "for(const t of Object.values(data.traces)){const i=t.columns.indexOf('component');for(const r of t.rows){const k=r[i]||'control';if(!colors[k]){colors[k]='#758491';labels[k]=k;}}}\n$('fuLegend').innerHTML=")
s=s.replace("trace=t.rows.map(r=>Object.fromEntries(t.columns.map((c,i)=>[c,r[i]])));", "trace=t.rows.map(r=>{const n=Object.fromEntries(t.columns.map((c,i)=>[c,r[i]]));n.component=n.component||'control';return n;});")
s=s.replace("const cv=$('traceCanvas'),ctx=cv.getContext('2d');", "$('fuLegend').innerHTML=names.map(k=>`<span><i style=\"background:${colors[k]}\"></i>${labels[k]}</span>`).join('');const cv=$('traceCanvas'),ctx=cv.getContext('2d');")
s=s.replace('下载当前用例 CTA 0 TSV</button>', '下载当前 kernel 的 CTA 0 TSV</button><button id="reportDownload" class="secondary">下载当前 kernel 的完整仿真报告</button>')
s=s.replace("$('kernelSelect').onchange=setKernel;", "$('reportDownload').onclick=()=>download(currentKernel().key+'-report.json',currentKernel().report);\n$('kernelSelect').onchange=setKernel;")
s=s.replace('setCase();window.reportReady=true;', "$('traceCase').value='example_tilelang_gemm_splitk';setCase();window.reportReady=true;")
(p/'complete-template.html').write_text(s,encoding='utf8')
