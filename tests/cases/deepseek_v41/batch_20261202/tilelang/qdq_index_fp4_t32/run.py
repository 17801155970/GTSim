"""Run this exact hardware case; inputs/results are described in case.json."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from run_one import main
if __name__=='__main__':
    main(HERE)
