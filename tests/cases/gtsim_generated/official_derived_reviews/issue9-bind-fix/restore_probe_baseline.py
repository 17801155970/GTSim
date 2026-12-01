import importlib.util,runpy,subprocess,sys
from pathlib import Path
root=Path('/mnt/e/ppu/GTSim-ppu')
path=Path(__file__).with_name('baseline_adaptor.py')
path.write_bytes(subprocess.check_output(['git','show','HEAD:scripts/gtsim_tilelang.py'],cwd=root))
sys.path.insert(0,str(root/'scripts'))
spec=importlib.util.spec_from_file_location('gtsim_tilelang',path)
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
runpy.run_path('/mnt/e/ppu/issue9-review/probe_bind.py',run_name='__main__')
