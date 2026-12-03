#!/usr/bin/env python3
"""Replay an explicitly ordered host launch manifest with cold caches per kernel.

Paths in a manifest are relative to its directory. An entry contains device_json,
optional kernel (PrimFunc name), and optional inputs (JSON path). The launches
array is host execution order; device-module function order is never inferred.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from gtsim_tilelang import file_digest, require, write_manifest


def replay(manifest_path, output, simulator, jobs=1, *, cache_dir=None, stats=False, config_dir=None, temp_dir=None):
    spec = json.loads(manifest_path.read_bytes())
    require(isinstance(spec, dict) and spec.get("version") == 1 and isinstance(spec.get("launches"), list) and spec["launches"],
            "expected version=1 and a nonempty launches array in host order")
    require(isinstance(spec.get("order_source"), str) and spec["order_source"].strip(),
            "record the host launch order source in order_source")
    prepared = []
    for entry in spec["launches"]:
        require(isinstance(entry, dict) and not (entry.keys() - {"device_json", "kernel", "inputs"}),
                "invalid launch entry")
        paths = {key: (manifest_path.parent / entry[key]).resolve()
                 for key in ("device_json", "inputs") if key in entry}
        require("device_json" in paths and all(path.is_file() for path in paths.values()), "missing launch input file")
        prepared.append((entry, paths))
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status="failed", policy="serial_sum_cold_kernels", order_source=spec["order_source"],
                  manifest_sha256=file_digest(manifest_path), launches=[])
    try:
        total = 0.0
        for i, (entry, paths) in enumerate(prepared):
            result_path = output / f"{i:03d}.json"
            command = [sys.executable, str(Path(__file__).with_name("gtsim_tilelang.py")),
                       str(paths["device_json"]), "--sim", simulator, "--jobs", str(jobs), "--report", str(result_path)]
            if "kernel" in entry:
                command += ["--kernel", entry["kernel"]]
            if "inputs" in paths:
                command += ["--inputs", str(paths["inputs"])]
            for option, value in (("--cache-dir", cache_dir), ("--config-dir", config_dir), ("--temp-dir", temp_dir)):
                if value is not None:
                    command += [option, str(value)]
            if stats:
                command.append("--stats")
            with (output / f"{i:03d}.log").open("w") as log:
                process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            result = json.loads(result_path.read_bytes()) if result_path.exists() else dict(status="failed")
            report["launches"].append(dict(index=i, command=command, result=result))
            require(process.returncode == 0 and result.get("status") == "passed", f"launch {i} failed; no aggregate prediction")
            require(result.get("core_frequency_mhz", 0) > 0 and "total_cycles" in result, "missing complete timing")
            total += result["total_cycles"] / result["core_frequency_mhz"]
        report.update(status="passed", predicted_us=total)
        return report
    except Exception as error:
        report["diagnostic"] = str(error)
        raise
    finally:
        write_manifest(output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="new output directory")
    parser.add_argument("--sim", required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--config-dir", type=Path)
    parser.add_argument("--temp-dir", type=Path)
    parser.add_argument("--stats", action="store_true")
    args = parser.parse_args()
    require(args.jobs > 0, "jobs must be positive")
    result = replay(args.manifest.resolve(), args.output_dir.resolve(), args.sim, args.jobs,
                    cache_dir=args.cache_dir, config_dir=args.config_dir, temp_dir=args.temp_dir, stats=args.stats)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError) as error:
        sys.exit(f"gtsim_launches: {error}")
