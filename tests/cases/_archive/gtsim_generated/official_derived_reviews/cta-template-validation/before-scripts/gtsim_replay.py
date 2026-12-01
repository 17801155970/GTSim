#!/usr/bin/env python3
"""Replay a verified DAG artifact against one or more independent cold profiles."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter

from gtsim_cache import distinct_paths, sidecar, validate_artifact
from gtsim_perf import host_info, peak_rss, run_native
from gtsim_tilelang import record_simulation, require, safe_report_path, write_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dag", type=Path, help="DAG with its .manifest.json sidecar")
    parser.add_argument("--sim")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, action="append", help="repeat to sweep multiple runtime profiles")
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--temp-dir", type=Path)
    parser.add_argument("--timeline", type=Path)
    parser.add_argument("--timeline-blocks")
    parser.add_argument("--residency", type=Path)
    parser.add_argument("--fabric-trace", type=Path)
    args = parser.parse_args()
    paths = [p for p in (args.dag, sidecar(args.dag), args.timeline, args.residency, args.fabric_trace) if p]
    safe_report = safe_report_path(args.report, paths)
    report = dict(status="failed", returncode=1)
    started = perf_counter()
    try:
        require(safe_report is not None and distinct_paths(paths),
                "input and output paths must be distinct")
        require(not args.timeline_blocks or args.timeline, "--timeline-blocks requires --timeline")
        profiles = args.config_dir or [None]
        require(len(profiles) == 1 or not any((args.timeline, args.residency, args.fabric_trace)),
                "use separate replay calls for per-profile traces")
        artifact = validate_artifact(args.dag)
        validation_seconds = perf_counter() - started
        if len(profiles) > 1:
            report.update(policy="independent_cold_runs", runs=[])
        for profile in profiles:
            run = report if len(profiles) == 1 else dict(status="failed", returncode=1)
            if len(profiles) > 1:
                report["runs"].append(run)
            run.update(artifact=artifact, kernel=artifact["identity"]["kernel"],
                       dag=dict(**artifact["dag"], path=str(args.dag.resolve()), retained=True),
                       wall_seconds=dict(artifact_validation=validation_seconds))
            if args.stats:
                run["performance"] = dict(host=host_info(0, args.temp_dir or tempfile.gettempdir()))
            args.config_dir = profile
            result = run_native(args.dag, args, run, record_simulation)
            if args.stats:
                run["performance"]["parent_peak_rss_bytes"] = peak_rss()
            if result:
                report.update(status="failed", returncode=result)
                return result
        report.update(status="passed", returncode=0)
        return 0
    except Exception as error:
        report.update(status="failed", returncode=1, diagnostic=str(error))
        raise
    finally:
        report.setdefault("wall_seconds", {})["total_before_report_write"] = perf_counter() - started
        if safe_report is not None:
            write_manifest(safe_report, report)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, TypeError) as error:
        sys.exit(f"gtsim_replay: {error}")
