"""Compare independent PPU 1.5 timing scenarios against archived hardware times."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "tests/cases/alibaba_tilelang"


def cycles(log):
    match = re.search(r"^Total cycles: (\d+)$", log, re.MULTILINE)
    retired = re.search(r"Nodes planned/issued/retired: (\d+)/(\d+)/(\d+)", log)
    if not match or not retired or len(set(retired.groups())) != 1:
        raise ValueError("Incomplete full-grid simulation")
    return int(match[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", choices=("tsm24", "tsm27", "div-full"), required=True,
                        help="Select a single experiment; all are compared to round one")
    parser.add_argument("--jobs", type=int, default=1, help="Number of CTA builder workers")
    args = parser.parse_args()
    sim = args.sim.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    div = (ROOT / "configs/ppu15/scenarios/fp32-div-approx.cfg").read_text()
    rows = []
    for case_name, kernel_name in (("mha_fwd_bhsd", "mha_bhsd"),
                                   ("mha_fwd_bshd", "mha_bshd"),
                                   ("mhc_pre", "mhc_pre_fuse")):
        case = CASES / case_name
        manifest = json.loads((case / "case.json").read_text(encoding="utf-8"))
        work = output / case_name
        work.mkdir()
        dag = work / "kernel.dag"
        kernel = next(k for k in manifest["kernels"] if k["name"] == kernel_name)
        subprocess.run([sys.executable, ROOT / "scripts/gtsim_tilelang.py",
                        case / kernel["tir"], "--inputs", case / kernel["inputs_file"],
                        "--jobs", str(args.jobs), "--build-only", "--dag", dag, "--report", work / "build.json"],
                       check=True)
        # Only the fused kernel opts into the candidate in the multi-launch case.
        fixed_cycles = sum(json.loads((case / k["report"]).read_text(encoding="utf-8"))["total_cycles"]
                           for k in manifest["kernels"] if k["name"] != kernel_name)
        profile = (case / kernel["profile_root"] / "ppu15/device.cfg").read_text()
        if profile.splitlines().count("shared_latency_cycles=30") != 1:
            raise ValueError("Unexpected calibration baseline")
        if kernel_name.startswith("mha_"):
            profile += "\n" + div
        frequency = int(re.search(r"^core_frequency_mhz=(\d+)$", profile, re.M)[1])
        with dag.open("rb") as stream:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
            digest = checksum.hexdigest()
        row = dict(case=case_name, hardware_us=manifest["measured_us"], fixed_cycles=fixed_cycles,
                   dag_sha256=digest, frequency_mhz=frequency)
        for label in ("previous", "candidate"):
            config_root = work / label
            config = config_root / "ppu15/device.cfg"
            config.parent.mkdir(parents=True)
            effective = profile
            if label == "candidate":
                if args.candidate.startswith("tsm"):
                    delay = int(args.candidate[3:])
                    effective = profile.replace("shared_latency_cycles=30\n",
                                                f"shared_latency_cycles={delay}\n")
                elif kernel_name == "mhc_pre_fuse":
                    fragment = ROOT / "configs/ppu15/scenarios/fp32-div-full.cfg"
                    effective += "\n" + fragment.read_text(encoding="utf-8")
            config.write_text(effective, encoding="utf-8")
            log = config_root / "run.log"
            with dag.open("rb") as stdin, log.open("wb") as stdout:
                subprocess.run([sim], stdin=stdin, stdout=stdout, stderr=subprocess.STDOUT,
                               env={**os.environ, "GTSIM_CONFIG_DIR": str(config_root)}, check=True)
            runtime = cycles(log.read_text(errors="replace"))
            predicted = (runtime + fixed_cycles) / frequency
            row[label] = dict(replayed_cycles=runtime, predicted_us=predicted,
                              ape=100 * abs(predicted / row["hardware_us"] - 1))
        rows.append(row)
    summary = {"cases": rows, "candidate_model": args.candidate}
    for label in ("previous", "candidate"):
        summary[label] = {
            "mape": mean(row[label]["ape"] for row in rows),
            "wape": 100 * sum(abs(row[label]["predicted_us"] - row["hardware_us"]) for row in rows)
                    / sum(row["hardware_us"] for row in rows),
        }
    passed = all(summary["candidate"][metric] < summary["previous"][metric]
                 for metric in ("mape", "wape"))
    passed &= all(row["candidate"]["ape"] <= row["previous"]["ape"] for row in rows)
    summary["passed"] = passed
    result = json.dumps(summary, indent=2)
    (output / "summary.json").write_text(result + "\n", encoding="utf-8")
    print(result)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

