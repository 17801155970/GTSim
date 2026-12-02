"""Reproduce full-grid MHA BHSD CTA-order experiments from the archived TIR."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_templates import coordinates


def audit_global_accesses(program):
    """Compare the actual DSL byte intervals to BHSD source slices for every CTA."""
    # Archive-specific lowering: Q and O are sliced by query block; K/V span a head.
    roles = {"global2": ("read", True), "global1": ("write", True),
             "global0": ("read", False), "global3": ("read", False)}
    templates = {t["id"]: t for t in program["templates"]}
    for x in range(2):
        for head in range(32):
            covered = {name: [] for name in roles}
            for phase in program["phases"]:
                for region in phase["regions"]:
                    template = templates[region["template"]]
                    for op in template["operations"]:
                        if op["kind"] != "memory":
                            continue
                        name = op["allocation"]
                        if (op["access"] != roles[name][0] or op["repeat"] != 1
                                or phase["iterations"] != 1 or program["lanes"] != 1
                                or template["execution"] != "chunk_stream"):
                            raise ValueError("unexpected global memory operation")
                        dx, dy, dz, di, dl = op["shift"]
                        offset = dx * x + dy * head
                        covered[name].extend((offset + lo, offset + hi) for lo, hi in op["ranges"])
            for name, ranges in covered.items():
                tiled = roles[name][1]
                begin = head * 32768 + (x * 16384 if tiled else 0)
                end = begin + (16384 if tiled else 32768)
                for lo, hi in sorted(ranges):
                    if lo != begin or hi <= lo:
                        raise ValueError(f"{name} has overlapping or missing bytes at {begin}")
                    begin = hi
                if begin != end:
                    raise ValueError(f"{name} ends at {begin}, expected {end}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("panels", nargs="+", type=int)
    parser.add_argument("--model", choices=("basic", "legacy"), default="basic")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    case = ROOT / "tests/cases/alibaba_tilelang/mha_fwd_bhsd"
    runner = [sys.executable, str(ROOT / "scripts/gtsim_region.py"), "--model", args.model,
              "--arch", "ppu15", "--python-cache"]
    baseline = args.output / "baseline.region.json"
    subprocess.run(runner + [str(next((case / "ir").glob("*.json.gz"))), "--inputs",
                   str(case / "inputs/mha_bhsd.json"), "--validate-only", "--emit-region",
                   str(baseline), "--report", str(args.output / "validation.json")], check=True)
    original = json.loads(baseline.read_bytes())
    grid = original["grid"]
    if grid != [2, 32, 1] or original["swizzle"] != 0:
        raise ValueError("unexpected archived MHA launch")
    audit_global_accesses(original)
    expected = {(x, y, 0) for y in range(32) for x in range(2)}
    for panel in args.panels:
        if panel < 0 or panel > 32:
            raise ValueError("panel must be between 0 and 32")
        # Each logical CTA writes Output[0, head, 128*x:128*(x+1), :].
        # Q/K/V are read-only and every dot product stays within one CTA.
        if {coordinates(i, grid, panel) for i in range(64)} != expected:
            raise ValueError("CTA permutation lost output coverage")
        program = dict(original, swizzle=panel)
        path = args.output / f"panel-{panel}.region.json"
        path.write_text(json.dumps(program), encoding="utf-8")
        subprocess.run(runner + [str(path), "--report",
                       str(args.output / f"panel-{panel}.json")], check=True)


if __name__ == "__main__":
    main()
