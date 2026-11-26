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
from gtsim_tilelang import Block, build_block, dag_lines, launch_geometry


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


def verify_m890p_residency(sim, tmp, env):
    nodes = [Node("add", block, 0, dtype="float32", tile=(0, 0, 1, 32, 0)) for block in range(64)]
    for threads, shared, maximum in ((256, 0, 7), (64, 0, 28), (64, 32768, 8), (64, 163840, 1)):
        budget = threads * 72 * 4
        rows = replay(sim, tmp, (64, threads // 32, shared), nodes, budget, env=env, residency=True)
        assert len(rows) == 2 * len(nodes)
        assert max(int(row["resident_blocks"]) for row in rows) == maximum
        assert all(int(row["used_register_bytes"]) == int(row["resident_blocks"]) * budget for row in rows)
        assert sum(row["event"] == "admit" and row["cycle"] == "0" for row in rows) == maximum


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


def run_frontend(sim, name, *options, check=True, env=None):
    path = name if isinstance(name, Path) else ROOT / "tests/data/tilelang" / (name + ".json.gz")
    return subprocess.run([sys.executable, str(ROOT / "scripts/gtsim_tilelang.py"), str(path), "--sim", sim,
                           *map(str, options)], text=True, capture_output=True, check=check, env=env)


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
    unknown = run_frontend(sim, name, "--register-policy", "legacy")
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
    assert "logical transfer bytes: 1040" in run.stdout
    assert "Logical bytes (AIU to TSM / TSM to registers / output store): 0 / 0 / 512" in run.stdout
    events = table(trace)
    store, reload, consumer = events[anchor:anchor+3]
    assert [store["op"], reload["op"], consumer["op"]] == ["ppu15.spill_store", "ppu15.spill_reload", "ppu15.store"]
    assert int(store["end"]) < int(reload["issue"]) and int(reload["end"]) < int(consumer["issue"])
    manifest = json.loads(report.read_text())
    assert manifest["status"] == "passed" and manifest["simulator"]["sha256"] and manifest["profile"]["sha256"]
    assert "register_estimate" not in manifest

    # Independent reloads keep warp issue order and can be in flight together.
    # The anchor still waits for completion of both.
    data["spills"] = [dict(site, op="spill_reload"), dict(site, op="spill_reload", byte_offsets=[256, 260])]
    json_file(backend, data)
    run_frontend(sim, name, "--backend-report", backend, "--timeline", trace)
    first, second, consumer = table(trace)[anchor:anchor+3]
    assert int(first["issue_release"]) < int(second["issue"]) < int(first["end"])
    assert max(int(first["end"]), int(second["end"])) < int(consumer["issue"])

    # An overlap of only two bytes, away from the original starts, still
    # requires store visibility for a reload. A later overwrite waits for it.
    data["spills"] = [dict(site, op="spill_store"),
                      dict(site, op="spill_reload", byte_offsets=[6, 12]),
                      dict(site, op="spill_store", byte_offsets=[4, 20])]
    json_file(backend, data)
    run_frontend(sim, name, "--backend-report", backend, "--timeline", trace)
    write, read, overwrite = table(trace)[anchor:anchor+3]
    assert int(write["end"]) < int(read["issue"]) and int(read["end"]) < int(overwrite["issue"])

    data["threads_per_block"] += 1
    json_file(backend, data)
    bad = run_frontend(sim, name, "--backend-report", backend, "--report", report, check=False)
    assert bad.returncode and "does not match threads_per_block" in bad.stderr
    assert json.loads(report.read_text())["status"] == "failed"


def verify_failed_manifest(sim, tmp):
    report, trace = tmp / "status.json", tmp / "rejected.tsv"
    for options, diagnostic in [(("--jobs", 0), "--jobs must be a positive integer"),
                                (("--jobs", "invalid"), "--jobs must be a positive integer"),
                                (("--timline", trace), "unrecognized arguments: --timline"),
                                (("--timeline",), "expected one argument"),
                                (("--timeline", trace, "--timeline-blocks", 999), "invalid block ID")]:
        run_frontend(sim, "copy_fp16", "--report", report)
        assert json.loads(report.read_text())["status"] == "passed"
        bad = run_frontend(sim, "copy_fp16", "--report", report, *options, check=False)
        data = json.loads(report.read_text())
        assert bad.returncode == data["returncode"] != 0
        assert data["status"] == "failed" and diagnostic in data["diagnostic"]
    contents = report.read_bytes()
    for extra, diagnostic in [((), "input and output paths must be distinct"),
                              (("--timline", trace), "unrecognized arguments: --timline")]:
        bad = run_frontend(sim, "copy_fp16", f"--inputs={report}", "--report", report, *extra, check=False)
        assert bad.returncode and diagnostic in bad.stderr
        assert report.read_bytes() == contents
    second = tmp / "ambiguous.json"
    bad = run_frontend(sim, "copy_fp16", "--report", report, f"--report={second}", "--unknown", check=False)
    assert bad.returncode == 2 and report.read_bytes() == contents and not second.exists()
    bad = run_frontend(sim, "copy_fp16", "--jobs", f"--report={report}", check=False)
    assert bad.returncode == 2 and json.loads(report.read_text())["returncode"] == 2


def verify_empty_manifest(sim, tmp, env, config):
    document = json.loads(fixture("copy_fp16"))
    nodes = TIR(document).nodes
    store = next(i for i, node in enumerate(nodes) if node["type"] == "tirx.BufferStore")
    condition = len(nodes)
    nodes.append({"type": "ir.IntImm", "data": {"dtype": "bool", "value": 0}})
    nodes.append(nodes[store])
    nodes[store] = {"type": "tirx.IfThenElse",
                    "data": {"condition": condition, "then_case": condition + 1, "else_case": 0}}
    empty_tir = json_file(tmp / "empty-tir.json", document)
    report, trace, residency = (tmp / name for name in ("empty.json", "empty.tsv", "empty-residency.tsv"))
    run_frontend(sim, "copy_fp16", "--report", report, env=env)
    regular = json.loads(report.read_text())
    run = run_frontend(sim, empty_tir, "--report", report, "--timeline", trace, "--residency", residency, env=env)
    empty = json.loads(report.read_text())
    assert empty.keys() == regular.keys()
    assert empty["status"] == "passed" and empty["returncode"] == 0
    assert empty["completion_cycle"] == 0 < regular["completion_cycle"] and empty["nodes"] == {}
    assert Path(empty["profile"]["path"]) == config
    assert empty["profile"] == regular["profile"]
    assert empty["profile"]["sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert all(not any(cache.values()) for cache in empty["cache"].values())
    assert "Finished: 0/0" in run.stdout and table(trace) == table(residency) == []


def verify_liveness():
    ir = TIR(json.loads(fixture("copy_fp16")))
    # Exact logical temporary size for an ordinary two-element BF16 load.
    grid, threads = launch_geometry(ir)
    assert build_block(ir, grid, (threads + 31) // 32, 0, True)[1] == 4

    def peak(iterations, double_buffer):
        block = Block(ir, 0, {}, 1, [], estimate_registers=True)
        slots = lambda allocation, width: [(("local", allocation, 0), i) for i in range(width)]
        acc = slots(0, 32)
        panels = [slots(i, 16) for i in (1, 2)]
        block.registers(0, block.add(0, "fill"), writes=acc)
        for i in range(iterations):
            if not double_buffer or i == 0:
                block.registers(0, block.add(0, "load"), writes=panels[i % 2])
            if double_buffer and i + 1 < iterations:
                block.registers(0, block.add(0, "load"), writes=panels[(i+1) % 2])
            block.registers(0, block.add(0, "accumulate"), reads=acc + panels[i % 2], writes=acc)
        return block.warps[0].pressure.peak_bytes()

    for iterations in (2, 17):
        assert peak(iterations, False) == 48
        assert peak(iterations, True) == 64

    block = Block(ir, 0, {}, 1, [], estimate_registers=True)
    first = block.compute_value(0, "add", "float32", 2, [], active=(0,))
    second = block.compute_value(0, "mul", "float32", 4, [], active=(0,))
    block.compute_value(0, "sub", "float32", 4, [({first}, ()), ({first, second}, ())], active=(0,))
    assert block.warps[0].pressure.peak_bytes() == 24


def verify_estimated_residency(sim, tmp, env, config):
    with config.open("a") as output:
        output.write("\nregister_estimate_warp_granularity_bytes=256\n"
                     "register_estimate_block_granularity_bytes=4096\n")
    nodes = [Node("add", i, 0, dtype="float32", tile=(0, 0, 1, 32, 0)) for i in range(4)]
    for logical, rounded, maximum in ((256, 32768, 4), (511, 65536, 2), (513, 69632, 1)):
        trace = tmp / "estimate.tsv"
        dag = "".join(dag_lines((4, 4, 0), [nodes], register_peak=lambda: logical))
        result = subprocess.run([sim, "--residency", trace], input=dag, env=env,
                                text=True, capture_output=True, check=True)
        assert f"Register estimate rounded bytes/block: {rounded}" in result.stdout
        assert f"Modeled register bytes/block: {rounded}" in result.stdout
        rows = table(trace)
        assert max(int(row["resident_blocks"]) for row in rows) == maximum
        assert len(rows) == 8
        assert f"Modeled resident block limits (registers / TSM / warps / blocks): {maximum} / unconstrained / 16 / 8" in result.stdout


def verify_estimate_cap(sim, tmp, env, config):
    profile = config.read_text()
    trace, report = tmp / "estimate-cap.tsv", tmp / "estimate-cap.json"
    for cus, capacity, maximum in ((1, 8192, 2), (1, 4096, 1), (1, 3840, 1), (2, 3840, 1)):
        config.write_text(profile.replace("cu_count=1", f"cu_count={cus}")
                          .replace("register_bytes_per_cu=131072", f"register_bytes_per_cu={capacity}"))
        result = run_frontend(sim, "deepseek_v41/act_fp8", "--residency", trace, "--report", report, env=env)
        estimate = json.loads(report.read_text())["register_estimate"]
        effective = min(4096, capacity)
        assert estimate["rounded_bytes_per_block"] == 4096
        assert estimate["effective_bytes_per_block"] == effective and estimate["capacity_bytes_per_cu"] == capacity
        assert estimate["cap_reason"] == ("exceeds_cu_capacity" if capacity < 4096 else "none")
        assert f"Modeled register bytes/block: {effective}" in result.stdout
        events = table(trace)
        assert len(events) == 8
        for cu in range(cus):
            rows = [row for row in events if int(row["cu"]) == cu]
            assert max(int(row["resident_blocks"]) for row in rows) == maximum
            assert all(int(row["used_register_bytes"]) == int(row["resident_blocks"]) * effective for row in rows)
            assert [row["event"] for row in rows[:maximum]] == ["admit"] * maximum
            assert all(row["cycle"] == "0" for row in rows[:maximum])
            remaining = rows[maximum:]
            if len(rows) > 2 * maximum:
                assert remaining[0]["event"] == "retire"
                assert next(row["cycle"] for row in remaining if row["event"] == "admit") == remaining[0]["cycle"]

    legacy = run_frontend(sim, "deepseek_v41/act_fp8", "--register-policy", "legacy", "--residency", trace, env=env)
    assert "Modeled register bytes/block: 0" in legacy.stdout
    assert max(int(row["resident_blocks"]) for row in table(trace)) == 2
    for source in ("explicit", "backend"):
        node = Node("add", 0, 0, dtype="float32", tile=(0, 0, 1, 32, 0))
        dag = "".join(dag_lines((1, 1, 0), [[node]], 4096, source=source))
        result = subprocess.run([sim], input=dag, env=env, text=True, capture_output=True)
        assert result.returncode and "cannot fit CU resources" in result.stderr
    for warps, shared in ((65, 0), (1, 262145)):
        dag = "".join(dag_lines((1, warps, shared), [[node]], register_peak=lambda: 128))
        result = subprocess.run([sim], input=dag, env=env, text=True, capture_output=True)
        assert result.returncode and "cannot fit CU resources" in result.stderr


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
    trace = tmp / "sparse-residency.tsv"
    for values in (repeats, distinct):
        inputs = json_file(tmp / "indices.json", {"topk_idxs": values})
        manifest = tmp / "sparse.json"
        run_frontend(sim, name, "--inputs", inputs, "--report", manifest, "--residency", trace)
        assert max(int(row["resident_blocks"]) for row in table(trace)) == 1
        assert max(int(row["used_register_bytes"]) for row in table(trace)) == 204800
        reports.append(json.loads(manifest.read_text()))
    repeated, unique = reports
    assert repeated["nodes"] == unique["nodes"] and repeated["nodes"]["mma"] == 2048
    stats = [run["integer_tensor_summary"]["topk_idxs"] for run in reports]
    assert [s["nonnegative_entries"] for s in stats] == [109, 109]
    assert [s["distinct_nonnegative"] for s in stats] == [57, 109]
    assert [s["negative_counts"] for s in stats] == [{"-1": 19}, {"-1": 19}]
    for run in reports:
        estimate = run["register_estimate"]
        assert estimate["rounded_bytes_per_block"] == 204800
        assert estimate["effective_bytes_per_block"] == 204800
        assert estimate["capacity_bytes_per_cu"] == 524288 and estimate["cap_reason"] == "none"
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
        environment = {**os.environ, "GTSIM_CONFIG_DIR": folder}
        path.write_text(profile)
        verify_m890p_residency(sys.argv[1], tmp, environment)
        small_profile = profile.replace("register_bytes_per_cu=524288", "register_bytes_per_cu=131072").replace(
            "max_blocks_per_cu=64", "max_blocks_per_cu=8")
        path.write_text(small_profile)
        verify_residency(sys.argv[1], tmp, environment, path)
        path.write_text(profile)
        verify_conversion(sys.argv[1], tmp, environment, path)
        verify_liveness()
        path.write_text("\n".join(line for line in small_profile.splitlines()
                                 if not line.startswith(("register_estimate_warp_", "register_estimate_block_"))) + "\n")
        verify_estimated_residency(sys.argv[1], tmp, environment, path)
        path.write_text(small_profile)
        verify_estimate_cap(sys.argv[1], tmp, environment, path)
        path.write_text(profile.replace("startup_delay_cycles=0", "startup_delay_cycles=17"))
        verify_empty_manifest(sys.argv[1], tmp, environment, path)
        verify_backend(sys.argv[1], tmp)
        verify_failed_manifest(sys.argv[1], tmp)
        verify_shards(sys.argv[1], tmp)
        verify_sparse_pair(sys.argv[1], tmp)
