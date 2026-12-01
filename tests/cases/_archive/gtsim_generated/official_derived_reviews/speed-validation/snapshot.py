import subprocess, tarfile
from pathlib import Path
root=Path('/mnt/e/ppu/GTSim-ppu')
files=set(subprocess.check_output(['git','ls-files','-z'],cwd=root).decode().split('\0'))-{''}
for directory in ('scripts','tests','docs/issue'):
    files.update(str(p.relative_to(root)) for p in (root/directory).rglob('*')
                 if p.is_file() and '__pycache__' not in p.parts)
files.add('docs/tilelang-host-launches.md')
files.add('docs/adaptor-performance.md')
with tarfile.open('/mnt/e/ppu/speed-validation/source-final.tar','w') as archive:
    for name in sorted(files):
        if (root/name).is_file():archive.add(root/name,arcname=name)
