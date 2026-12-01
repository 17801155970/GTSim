import sys,gzip,json,traceback
from pathlib import Path
sys.path.insert(0,'scripts')
from gtsim_tilelang import TIR,launch_geometry,build_block,serialize
root=Path('E:/ppu/public-perf-review-20261130/tir')
out=Path('E:/ppu/issue9-validation');out.mkdir(exist_ok=True)
for p in root.glob('*.json.gz'):
    name=p.name.removesuffix('.json.gz')
    try:
        inp=root/(name+'.inputs.json')
        ir=TIR(json.loads(gzip.decompress(p.read_bytes())),json.loads(inp.read_bytes()) if inp.exists() else None)
        grid,threads=launch_geometry(ir)
        nodes,_=build_block(ir,grid,(threads+31)//32,0)
        (out/(name+'.dag')).write_text(serialize((1,(threads+31)//32,ir.shared),nodes))
        print(name,'OK',len(nodes),flush=True)
    except Exception as e: print(name,type(e).__name__,str(e),flush=True)
