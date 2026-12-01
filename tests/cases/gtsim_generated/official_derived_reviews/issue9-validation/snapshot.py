import subprocess, tarfile
from pathlib import Path
root=Path('/mnt/e/ppu/GTSim-ppu')
out=Path('/mnt/e/ppu/issue9-validation')
files=set(subprocess.check_output(['git','ls-files','-z'],cwd=root).decode().split('\0'))-{''}
files.update(['docs/issue/009-ppu15-official-tilelang-benchmark-coverage.md',
              'docs/tilelang-host-launches.md','scripts/gtsim_launches.py',
              'tests/atomic.cpp','tests/issue9_coverage.py'])
files.update(str(p.relative_to(root)) for p in (root/'tests/data/tilelang/official').rglob('*') if p.is_file())
with tarfile.open(out/'source-final.tar','w') as archive:
    for name in sorted(files):
        if (root/name).is_file():archive.add(root/name,arcname=name)
(out/'changes.patch').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=root))
print('Archived',len(files),'source paths; unrelated docs/figures excluded.')
