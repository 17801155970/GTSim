"""Replay this case using the repository's shared runner."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
if __name__ == '__main__':
    raise SystemExit(subprocess.call([sys.executable, str(HERE.parents[1] / 'replay.py'),
                                     '--case-file', str(HERE / 'case.json'), *sys.argv[1:]]))
