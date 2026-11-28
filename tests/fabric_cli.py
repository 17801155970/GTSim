"""End-to-end TIR replay: ordinary/AIU traffic, report and per-cycle conservation."""
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_tilelang import Node, record_simulation, serialize


def main(sim):
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        config = tmp / "ppu15/device.cfg"
        config.parent.mkdir()
        baseline = (ROOT / "configs/ppu15/device.cfg").read_text()
        env = {**os.environ, "GTSIM_CONFIG_DIR": str(tmp)}
        for fixture in ("aiu_on", "aiu_off", "deepseek_v41/gemm_fp8"):
            config.write_text(baseline)
            run = subprocess.run([sys.executable, str(ROOT / "scripts/gtsim_tilelang.py"),
                str(ROOT / f"tests/data/tilelang/{fixture}.json.gz"), "--sim", sim,
                "--fabric-trace", str(tmp / "fabric.tsv"), "--timeline", str(tmp / "nodes.tsv"),
                "--report", str(tmp / "report.json")], env=env, text=True, capture_output=True, timeout=90)
            assert run.returncode == 0, run.stderr + run.stdout[-2000:]
            report = json.loads((tmp / "report.json").read_text())
            assert report["fabric"]["policy"] == "ce_equal"
            assert report["fabric"]["direction"] == "equal_ready"
            assert report["fabric"]["ce_write"] == "0"
            cycles, endpoints = {}, {}
            with (tmp / "fabric.tsv").open() as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            assert rows
            for row in rows:
                read, write = float(row["read_bytes"]), float(row["write_bytes"])
                assert 0 <= read <= 256 + 1e-7 and write >= 0
                cycle = int(row["cycle"])
                total = cycles.setdefault(cycle, [0,0])
                total[0] += read; total[1] += write
                total = endpoints.setdefault(row["ce"], [0,0])
                total[0] += read; total[1] += write
            for read, write in cycles.values():
                assert read + write <= 2048 + 1e-7 and write <= 2048 + 1e-7
            for ce, (read,write) in endpoints.items():
                stats = report["fabric_endpoints"][ce]
                assert math.isclose(stats["read_bytes"],read,abs_tol=1e-5)
                assert math.isclose(stats["write_bytes"],write,abs_tol=1e-5)
            # Every returned byte is charged once at the LLC/Fabric resource;
            # CE-return limiting must not charge another copy of that payload.
            with (tmp / "nodes.tsv").open() as stream:
                nodes = list(csv.DictReader(stream, delimiter="\t"))
            assert report["fabric_drain_cycle"] >= max(int(node["end"]) for node in nodes)
            assert sum(s["read_bytes"] for s in report["fabric_endpoints"].values()) > 0
            assert all(flow["inflight"]["current"] == 0 for flow in report["cache_flow"].values())
            ce_caches = [cache for name,cache in report["cache"].items() if name.startswith("Local cache ")]
            assert sum(s["read_bytes"] for s in report["fabric_endpoints"].values()) == sum(
                cache["downstream_read"] for cache in ce_caches)
            assert sum(s["write_bytes"] for s in report["fabric_endpoints"].values()) == sum(
                cache["downstream_write"] for cache in ce_caches) + report["cache"]["Device cache"]["downstream_writeback"]
        # AIU and ordinary vector loads enter the same resource concurrently,
        # with different tensors to isolate payload accounting from cache reuse.
        config.write_text(baseline.replace("cu_count=39", "cu_count=10")
                          .replace("cus_per_local_cache=4", "cus_per_local_cache=1")
                          .replace("device_cache_bytes_per_cycle=2048", "device_cache_bytes_per_cycle=128"))
        nodes = []
        for block in range(10):
            predecessor = len(nodes)
            nodes.append(Node("aiu_load" if block % 2 == 0 else "vector_load", block, 0,
                              tensor=block, tile=(0,0,1,1024,1024),
                              copy_destination_byte=0 if block % 2 == 0 else None))
            nodes.append(Node("add",block,0,tile=(0,0,1,32,0),deps={("D",predecessor)}))
        result = subprocess.run([sim,"--timeline",str(tmp / "mixed.tsv"),
                                 "--fabric-trace",str(tmp / "mixed-fabric.tsv")],
                                input=serialize((10,1,2048),nodes), env=env,
                                text=True,capture_output=True,timeout=30)
        assert result.returncode == 0, result.stderr
        report = {}; record_simulation(report,result.stdout)
        assert sum(s["read_bytes"] for s in report["fabric_endpoints"].values()) == 20480
        with (tmp / "mixed.tsv").open() as stream:
            timeline = list(csv.DictReader(stream,delimiter="\t"))
        for i in range(0,len(nodes),2):
            assert int(timeline[i+1]["issue"]) > int(timeline[i]["end"])
        with (tmp / "mixed-fabric.tsv").open() as stream:
            granted = {}
            for row in csv.DictReader(stream,delimiter="\t"):
                granted.setdefault(row["cycle"],0)
                granted[row["cycle"]] += float(row["read_bytes"]) + float(row["write_bytes"])
            assert all(value <= 128 + 1e-6 for value in granted.values())
        print("TIR AIU/ordinary/FP8 fabric traces and reports passed")


if __name__ == "__main__":
    main(sys.argv[1])
