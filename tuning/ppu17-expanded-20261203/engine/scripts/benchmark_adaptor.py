#!/usr/bin/env python3
"""Time complete CTA imports and record exact DAG/liveness fingerprints.

This measures adaptor wall time, not predicted device time. Use --frontend to
compare a saved implementation with the current one on the same IR and inputs.
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device_json", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--kernel")
    parser.add_argument("--frontend", type=Path, default=Path(__file__).with_name("gtsim_tilelang.py"))
    parser.add_argument("--blocks", default="0", help="comma-separated zero-based CTA IDs")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    protected = [args.device_json, args.frontend, args.inputs]
    if args.report.resolve() in [path.resolve() for path in protected if path]:
        parser.error("report must not overwrite an input")
    path = args.frontend.resolve()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("benchmark_frontend", path)
    frontend = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = frontend
    spec.loader.exec_module(frontend)
    raw = args.device_json.read_bytes()
    document = json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)
    inputs = json.loads(args.inputs.read_bytes()) if args.inputs else None
    ir = frontend.TIR(document, inputs, args.kernel)
    grid, threads = frontend.launch_geometry(ir)
    blocks = [int(item) for item in args.blocks.split(",")]
    if any(block < 0 or block >= grid[0]*grid[1]*grid[2] for block in blocks):
        parser.error("block ID outside original grid")
    report = dict(python=sys.version, platform=platform.platform(), grid=grid,
                  frontend=str(path), frontend_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  tir_sha256=hashlib.sha256(raw).hexdigest(), runs=[])
    report["inputs_sha256"] = hashlib.sha256(args.inputs.read_bytes()).hexdigest() if args.inputs else None
    report["helper_sha256"] = {name: hashlib.sha256(path.with_name(name).read_bytes()).hexdigest()
                              for name in ("gtsim_ranges.py", "gtsim_scalar.py", "gtsim_cache.py", "gtsim_perf.py")
                              if path.with_name(name).exists()}
    for repeat in range(args.repeats):
        for block in blocks:
            started = perf_counter()
            nodes, peak = frontend.build_block(ir,grid,(threads+31)//32,block,True)
            built = perf_counter()
            dag = frontend.serialize((1,(threads+31)//32,ir.shared),nodes)
            serialized = perf_counter()
            result = dict(repeat=repeat, block=block, nodes=len(nodes), register_peak=peak,
                          build_seconds=built-started, serialize_seconds=serialized-built,
                          dag_sha256=hashlib.sha256(dag.encode()).hexdigest())
            report["runs"].append(result)
            print(json.dumps(result),flush=True)
            del nodes, dag
    args.report.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
