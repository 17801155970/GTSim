"""Replay the archived PPU cases with the basic tile simulator and explicit bindings."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_templates import coordinates


def run(case, output):
    source = ROOT / "tests/cases/alibaba_tilelang" / case
    metadata = json.loads((source / "case.json").read_bytes())
    output.mkdir(parents=True, exist_ok=True)
    runner = [sys.executable, str(ROOT / "scripts/gtsim_region.py"), "--model", "basic",
              "--python-cache", "--fallback", "error"]
    for kernel in metadata["kernels"]:
        name = kernel["name"]
        region = output / (name + ".region.json")
        validation = output / (name + ".validation.json")
        args = runner + [str(source / kernel["tir"]), "--kernel", kernel["kernel"],
                         "--inputs", str(source / kernel["inputs_file"]), "--validate-only",
                         "--emit-region", str(region), "--report", str(validation)]
        if subprocess.run(args).returncode:
            continue
        program = json.loads(region.read_bytes())
        grid = program["grid"]
        # In BSHD each query/head pair owns a distinct output tile. Split-K
        # uses atomic sums: leave its accumulation order at the archive schedule.
        panels = [program.get("swizzle", 0)]
        if case == "mha_fwd_bshd":
            panels.extend([8, 16, 32])
        for panel in dict.fromkeys(panels):
            points = {coordinates(i, grid, panel) for i in range(math.prod(grid))}
            if len(points) != math.prod(grid) or any(
                not all(0 <= a < n for a, n in zip(pt, grid)) for pt in points
            ):
                raise ValueError("Invalid CTA permutation")
            path = region
            if panel != panels[0]:
                path = output / f"{name}-{panel}.region.json"
                path.write_text(json.dumps(dict(program, swizzle=panel)), encoding="utf8")
            subprocess.run(runner + [str(path), "--report", str(output / f"{name}-{panel}.json")],
                           check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.case, args.output)
