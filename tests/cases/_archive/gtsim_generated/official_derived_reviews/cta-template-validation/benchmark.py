import gzip, hashlib, itertools, json, resource, subprocess, sys, time
from pathlib import Path

ROOT=Path('/mnt/e/ppu/GTSim-ppu')
OUT=Path('/mnt/e/ppu/cta-template-validation')
SOURCE=Path('/mnt/e/ppu/public-perf-review-20261130/tir/gemm_splitk.json.gz')
BEFORE=OUT/'gtsim_ir_before'
AFTER=OUT/'build/gtsim_ir'

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as s:
        for b in iter(lambda:s.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def build(mode):
    sys.path.insert(0,str(OUT/'before-scripts' if mode=='expanded' else ROOT/'scripts'))
    import gtsim_tilelang as f
    start=time.perf_counter()
    ir=f.TIR(json.loads(gzip.decompress(SOURCE.read_bytes())))
    grid,threads=f.launch_geometry(ir); warps=(threads+31)//32
    assert grid==(32,32,4) and not ir.swizzle
    peak=0; count=0
    def groups():
        nonlocal peak,count
        for block in range(64):
            nodes,p=f.build_block(ir,grid,warps,block,True)
            peak=max(peak,p); count+=len(nodes)
            if block%16==0:print(mode,'CTA',block,flush=True)
            yield nodes
    dag=OUT/(mode+'64.dag')
    if mode=='expanded':
        with dag.open('w') as s:s.writelines(f.dag_lines((64,warps,ir.shared),groups(),register_peak=lambda:peak))
    else:
        from gtsim_templates import translation_plan
        shifts,reason=translation_plan(ir,grid,f.ELEMENT_BITS)
        assert shifts is not None,reason
        nodes,peak=f.build_block(ir,grid,warps,0,True); count=len(nodes)*64
        with dag.open('w') as s:s.writelines(f.template_lines((64,warps,ir.shared),nodes,(32,2,1),0,shifts,register_peak=lambda:peak))
        with (OUT/'template4.dag').open('w') as s:s.writelines(f.template_lines((4,warps,ir.shared),nodes,(4,1,1),0,shifts,register_peak=lambda:peak))
    report=dict(seconds=time.perf_counter()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                bytes=dag.stat().st_size,nodes=count,register_peak=peak,original_grid=grid,selected_ctas=64)
    (OUT/(mode+'-build.json')).write_text(json.dumps(report,indent=2));print(mode,report,flush=True)

def main():
    result={}
    for mode in ('expanded','template'):
        if not (OUT/(mode+'-build.json')).exists():
            subprocess.run([sys.executable,__file__,'build',mode],check=True,timeout=600)
        result[mode+'_build']=json.loads((OUT/(mode+'-build.json')).read_bytes())
    for label,binary,dag in [('before',BEFORE,OUT/'expanded64.dag'),('after',AFTER,OUT/'template64.dag')]:
        elapsed=None
        if not (OUT/(label+'64.json')).exists():
            start=time.perf_counter()
            with dag.open('rb') as s,(OUT/(label+'64.log')).open('w') as log:
                subprocess.run([str(binary),'--perf-report',str(OUT/(label+'64.json'))],stdin=s,stdout=log,check=True,timeout=600)
            elapsed=time.perf_counter()-start
        result[label+'_native']=dict(process_wall_seconds=elapsed,**json.loads((OUT/(label+'64.json')).read_bytes()))
        print(label,result[label+'_native'],flush=True)
    assert (OUT/'before64.log').read_bytes()==(OUT/'after64.log').read_bytes(),'64 CTA full statistics differ'
    for label,binary,dag in [('before',BEFORE,Path('/mnt/e/ppu/retry-validation/splitk-first4.dag')),
                              ('after',AFTER,OUT/'template4.dag')]:
        command=[str(binary)]
        for flag in ('timeline','residency','fabric-trace'):
            command+=['--'+flag,str(OUT/(label+'4.'+flag+'.tsv'))]
        with dag.open('rb') as s,(OUT/(label+'4.log')).open('w') as log:
            subprocess.run(command,stdin=s,stdout=log,check=True,timeout=90)
    for suffix in ('log','timeline.tsv','residency.tsv','fabric-trace.tsv'):
        assert digest(OUT/('before4.'+suffix))==digest(OUT/('after4.'+suffix)),suffix
    result['fidelity']='64 CTA stdout identical; 4 CTA full stdout, timeline, residency and fabric traces SHA256 identical'
    (OUT/'benchmark.json').write_text(json.dumps(result,indent=2))
    print(result['fidelity'],flush=True)

if __name__=='__main__':
    if len(sys.argv)>1:build(sys.argv[2])
    else:main()
