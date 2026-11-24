"""Check the evidence and service contracts for PPU kernel replay."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tilelang_ir import ROOT, Node, TIR, build, fixture, serialize


def json_file(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def replay(sim, tmp, launch, nodes, budget=None, *, env=None, residency=False):
    trace, occupancy = tmp / "native.tsv", tmp / "occupancy.tsv"
    command = [sim, "--timeline", str(trace)]
    if residency:
        command += ["--residency", str(occupancy)]
    result = subprocess.run(command, input=serialize(launch, nodes, budget), env=env,
                            text=True, capture_output=True, check=True)
    assert f"Finished: {len(nodes)}/{len(nodes)}" in result.stdout
    return table(occupancy if residency else trace)


def verify_residency(sim, tmp, env, config):
    nodes = [Node("add", block, 0, dtype="float32", tile=(0, 0, 1, 32, 0)) for block in range(4)]
    profile = config.read_text()
    for budget, warps, shared, max_blocks, resident in (
        (65536, 1, 0, 8, 2), (32768, 1, 0, 8, 4), (32768, 1, 132*1024, 8, 1),
        (32768, 24, 0, 8, 2), (32768, 1, 0, 3, 3), (32768, 8, 65536, 4, 4),
    ):
        config.write_text(profile.replace("max_blocks_per_cu=8", f"max_blocks_per_cu={max_blocks}"))
        events = replay(sim, tmp, (4, warps, shared), nodes, budget, env=env, residency=True)
        assert max(int(row["resident_blocks"]) for row in events) == resident
        assert len(events) == 8 and all(row["cu"] == "0" for row in events)
        admitted, retired = {}, {}
        live = 0
        for row in events:
            by_event = admitted if row["event"] == "admit" else retired
            live += 1 if row["event"] == "admit" else -1
            by_event[int(row["block"])] = int(row["cycle"])
            assert int(row["resident_blocks"]) == live
            assert int(row["used_register_bytes"]) == live * budget
            assert int(row["used_warps"]) == live * warps
            assert int(row["used_shared_bytes"]) == live * shared
        assert set(admitted) == set(retired) == set(range(4)) and live == 0
        assert sum(cycle == 0 for cycle in admitted.values()) == resident
        if resident < 4:
            assert admitted[resident] == retired[0]


def verify_conversion(sim, tmp, env, config):
    with config.open("a") as output:
        output.write("\nconversion.float4_e2m1fn.float32.4=SIMD 16 7\n"
                     "conversion.float4_e2m1fn.float32.2=SFU 32 3\n")

    def cast(pack, deps=()):
        return Node("cast", 0, 0, dtype="float4_e2m1fn", result_dtype="float32",
                    conversion_pack=pack, tile=(0, 0, 1, 32, 0), deps=set(deps))

    independent = replay(sim, tmp, (1, 1, 0), [cast(4), cast(4), cast(2)], env=env)
    assert [int(row["issue"]) for row in independent] == [1, 3, 1]
    assert [row["component"] for row in independent] == ["SIMD", "SIMD", "SFU"]
    assert [float(row["fu_service_cycles"]) for row in independent] == [2, 2, 1]
    assert [int(row["end"]) - int(row["issue"]) for row in independent] == [9, 9, 4]
    chain = replay(sim, tmp, (1, 1, 0), [cast(4), cast(4, [("D", 0)])], env=env)
    assert int(chain[1]["issue"]) == int(chain[0]["end"]) + 1
    assert all(float(row["fu_service_cycles"]) == 2 for row in chain)
    burst = [Node("mma_fp8", 0, 0, dtype="float32", tile=(0, 0, 16, 16, 0),
                  matrix_input="float8_e4m3", matrix_shape=(16, 16, 32)) for _ in range(2)]
    matrix = replay(sim, tmp, (1, 1, 0), burst, env=env)
    assert int(matrix[1]["issue"]) == int(matrix[0]["issue"]) + 1 < int(matrix[0]["end"])
    assert all(float(row["fu_service_cycles"]) == 1 for row in matrix)


def run_frontend(sim, name, *options, check=True):
    path = ROOT / "tests/data/tilelang" / (name + ".json.gz")
    return subprocess.run([sys.executable, str(ROOT / "scripts/gtsim_tilelang.py"), str(path), "--sim", sim,
                           *map(str, options)], text=True, capture_output=True, check=check)


def verify_backend(sim, tmp):
    name = "copy_fp16"
    raw = fixture(name)
    doc = json.loads(raw)
    ir = TIR(doc)
    launch, nodes = build(doc)
    anchor = next(i for i, node in enumerate(nodes) if node.op == "store")
    data = dict(version=1, arch="ppu_15", kernel=ir.kernel, threads_per_block=ir.launch["threadIdx.x"],
                grid=[launch[0], 1, 1], tir_sha256=hashlib.sha256(raw).hexdigest(),
                compiler="synthetic regression fixture", binary_sha256=hashlib.sha256(b"synthetic").hexdigest(),
                register_bytes_per_block=0, register_allocation_granularity_bytes=256, spill_status="none")
    backend, report, trace = tmp / "backend.json", tmp / "run.json", tmp / "spill.tsv"
    json_file(backend, data)
    unknown = run_frontend(sim, name)
    assert "Register allocation source: unknown" in unknown.stdout and "Backend spill coverage: unknown" in unknown.stdout
    known = run_frontend(sim, name, "--backend-report", backend, "--report", report)
    assert "Register allocation source: backend" in known.stdout and "Backend spill coverage: none" in known.stdout
    assert json.loads(report.read_text())["spill_logical_bytes"] == {"store": 0, "reload": 0}
    data.update(register_bytes_per_block=32768, spill_status="trace")
    site = dict(block=0, before_node=anchor, warp=nodes[anchor].warp, byte_offsets=[0, 4], bytes_per_lane=4,
                depends_on=[p for event, p in nodes[anchor].deps if event == "D"])
    data["spills"] = [dict(site, op=op) for op in ("spill_store", "spill_reload")]
    json_file(backend, data)
    run = run_frontend(sim, name, "--backend-report", backend, "--report", report, "--timeline", trace,
                       "--register-bytes-per-block", 65536)
    assert "Modeled register bytes/block: 65536" in run.stdout and "Register allocation source: explicit" in run.stdout
    assert "Spill store/reload logical bytes: 8/8" in run.stdout
    events = table(trace)
    store, reload, consumer = events[anchor:anchor+3]
    assert [store["op"], reload["op"], consumer["op"]] == ["ppu15.spill_store", "ppu15.spill_reload", "ppu15.store"]
    assert int(store["end"]) < int(reload["issue"]) and int(reload["end"]) < int(consumer["issue"])
    manifest = json.loads(report.read_text())
    assert manifest["status"] == "passed" and manifest["simulator"]["sha256"] and manifest["profile"]["sha256"]
    data["threads_per_block"] += 1
    json_file(backend, data)
    bad = run_frontend(sim, name, "--backend-report", backend, "--report", report, check=False)
    assert bad.returncode and "does not match threads_per_block" in bad.stderr
    assert json.loads(report.read_text())["status"] == "failed"


def verify_shards(sim, tmp):
    name = "deepseek_v41/act_fp8"
    serial, parallel = tmp / "serial.dag", tmp / "parallel.dag"
    full, sample = tmp / "full.tsv", tmp / "sample.tsv"
    normal = run_frontend(sim, name, "--dag", serial, "--timeline", full)
    sharded = run_frontend(sim, name, "--jobs", 2, "--dag", parallel, "--timeline", sample, "--timeline-blocks", "1,3")
    assert serial.read_bytes() == parallel.read_bytes()
    assert normal.stdout == sharded.stdout
    assert table(sample) == [row for row in table(full) if row["block"] in ("1", "3")]


def verify_sparse_pair(sim, tmp):
    name = "deepseek_v41/sparse_window"
    repeats = [-1 if i % 7 == 0 else 512 + (i * 11) % 57 for i in range(128)]
    distinct = [-1 if i % 7 == 0 else 512 + i for i in range(128)]
    reports = []
    for values in (repeats, distinct):
        inputs = json_file(tmp / "indices.json", {"topk_idxs": values})
        manifest = tmp / "sparse.json"
        run_frontend(sim, name, "--inputs", inputs, "--report", manifest)
        reports.append(json.loads(manifest.read_text()))
    repeated, unique = reports
    assert repeated["nodes"] == unique["nodes"] and repeated["nodes"]["mma"] == 2048
    stats = [run["integer_tensor_summary"]["topk_idxs"] for run in reports]
    assert [s["nonnegative_entries"] for s in stats] == [109, 109]
    assert [s["distinct_nonnegative"] for s in stats] == [57, 109]
    assert [s["negative_counts"] for s in stats] == [{"-1": 19}, {"-1": 19}]
    downstream = [run["cache"]["Local cache 0"]["downstream"] for run in reports]
    assert downstream[1] - downstream[0] == 52 * 1024
    assert unique["completion_cycle"] > repeated["completion_cycle"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        device = tmp / "ppu15"
        device.mkdir()
        path = device / "device.cfg"
        profile = (ROOT / "configs/ppu15/device.cfg").read_text().replace("cu_count=39", "cu_count=1")
        path.write_text(profile)
        environment = {**os.environ, "GTSIM_CONFIG_DIR": folder}
        verify_residency(sys.argv[1], tmp, environment, path)
        path.write_text(profile)
        verify_conversion(sys.argv[1], tmp, environment, path)
        verify_backend(sys.argv[1], tmp)
        verify_shards(sys.argv[1], tmp)
        verify_sparse_pair(sys.argv[1], tmp)
