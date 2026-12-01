#!/usr/bin/env python3
"""Replay a self-contained case from its archived TileLang device TIR."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--list", action="store_true")
    selection.add_argument("--case")
    selection.add_argument("--case-file", type=Path)
    parser.add_argument("--sim", type=Path)
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    entries = [row for row in read(ROOT / "index.json")["cases"] if "manifest" in row]
    if args.list:
        for row in entries:
            print(row["id"], row["status"], str(Path(row["manifest"]).parent), sep="\t")
        return
    if args.case_file:
        manifest = args.case_file.resolve()
    else:
        matches = [row for row in entries if row["id"] == args.case]
        if len(matches) != 1:
            parser.error("unknown case; use --list")
        manifest = ROOT / matches[0]["manifest"]
    case = read(manifest)
    if case.get("schema") != 2:
        parser.error("use a current case bundle, not a historical manifest under _archive")
    if args.execute and not args.build_only and not args.sim:
        parser.error("--execute requires --sim (or --build-only)")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    folder = manifest.parent
    output = (args.output or REPO / "build/case-runs" / case["id"]).resolve()
    if output == ROOT or ROOT in output.parents:
        parser.error("output must be outside the archived cases directory")
    for kernel in case["kernels"]:
        tir = folder / kernel["tir"]
        inputs = folder / kernel["inputs_file"]
        if not tir.is_file() or not inputs.is_file():
            raise FileNotFoundError(f"Missing TIR or inputs for {kernel['name']}")
        destination = output / kernel["name"]
        command = [sys.executable, str(REPO / "scripts/gtsim_tilelang.py"), str(tir),
                   "--kernel", kernel["kernel"], "--inputs", str(inputs),
                   "--jobs", str(args.jobs), "--report", str(destination / "report.json"),
                   "--dag", str(destination / "workload.dag"),
                   "--timeline", str(destination / "timeline.tsv"), "--timeline-blocks", "0"]
        if args.sim:
            command += ["--sim", str(args.sim.resolve())]
        profile = args.config_dir or (folder / kernel["profile_root"] if kernel.get("profile_root") else None)
        if profile:
            command += ["--config-dir", str(profile.resolve())]
        if args.build_only:
            command += ["--build-only"]
        print(json.dumps({"case": case["id"], "kernel": kernel["name"],
                          "archived_status": kernel["status"], "starts_from": "archived_device_TIR",
                          "command": command}, ensure_ascii=False), flush=True)
        if args.execute:
            destination.mkdir(parents=True, exist_ok=True)
            if (destination / "report.json").exists():
                raise FileExistsError("Choose a new --output; preserving existing results")
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
