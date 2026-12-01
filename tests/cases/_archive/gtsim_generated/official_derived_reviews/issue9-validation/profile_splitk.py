import cProfile, gzip, json, pstats, sys
from pathlib import Path
sys.path.insert(0, '/mnt/e/ppu/GTSim-ppu/scripts')
from gtsim_tilelang import TIR, launch_geometry, build_block
doc=json.loads(gzip.decompress(Path('/mnt/e/ppu/public-perf-review-20261130/tir/gemm_splitk.json.gz').read_bytes()))
ir=TIR(doc)
grid,threads=launch_geometry(ir)
prof=cProfile.Profile()
prof.enable()
nodes,peak=build_block(ir,grid,(threads+31)//32,0,True)
prof.disable()
print(len(nodes),peak)
pstats.Stats(prof).sort_stats('cumtime').print_stats(30)
