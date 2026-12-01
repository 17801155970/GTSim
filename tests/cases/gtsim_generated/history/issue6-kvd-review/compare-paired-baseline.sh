#!/usr/bin/env bash
set -euo pipefail
root=/mnt/e/ppu/bm-gtsim-review-20261127
result=$root/kvd-effective-validation
export TMPDIR="$result/tmp" PYTHONDONTWRITEBYTECODE=1
python3 /mnt/e/ppu/GTSim-ppu/scripts/gtsim_tilelang.py "$result/aiu_off.json" \
    --sim "$root/kvd-validation/build/gtsim_ir" --report "$result/aiu_off.baseline.json" \
    --timeline "$result/aiu_off.baseline.tsv" > "$result/aiu_off.baseline.log"
python3 - "$result" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
for name in ("aiu_off.baseline.json", "aiu_off.report.json"):
    report = json.loads((root / name).read_text())
    print(name, report["completion_cycle"])
    for level in ("KVD cache 0", "KVD cache 1", "Local cache 0", "Device cache"):
        cache = report["cache"][level]
        print(level, {k: cache[k] for k in ("read_requests", "read_hits", "read_merged_misses", "downstream_read")})
PY
