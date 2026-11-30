"""End-to-end DAG cache, cold-profile sweep and host measurement regression."""
import copy
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_cache import BUILD_MODULES, identity_key, sidecar, validate_artifact
from gtsim_launches import replay
from gtsim_tilelang import TIR, launch_geometry


def main(sim):
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        source = ROOT / "tests/data/tilelang/copy_fp16.json.gz"
        cli, player = ROOT / "scripts/gtsim_tilelang.py", ROOT / "scripts/gtsim_replay.py"
        cache, dag = tmp / "cache", tmp / "copy.dag"
        serial = 0

        def run(*options, script=cli, input_path=source, success=True):
            nonlocal serial
            serial += 1
            report = tmp / f"run-{serial}.json"
            command = [sys.executable, str(script), str(input_path), "--sim", sim, "--report", str(report), *map(str, options)]
            result = subprocess.run(command, text=True, capture_output=True, timeout=90)
            assert (result.returncode == 0) == success, result.stderr + result.stdout[-1000:]
            return json.loads(report.read_bytes()), result

        # Build-only cannot run a simulator, even if an invalid binary was supplied.
        build, _ = run("--build-only", "--dag", dag, "--cache-dir", cache, "--stats", "--sim", tmp / "absent")
        assert build["status"] == "built" and "total_cycles" not in build
        artifact = validate_artifact(dag)
        timeline, resident, fabric = (tmp / name for name in ("timeline.tsv", "resident.tsv", "fabric.tsv"))
        first, _ = run("--cache-dir", cache, "--stats", "--jobs", 2, "--timeline", timeline,
                       "--residency", resident, "--fabric-trace", fabric)
        assert first["dag_cache"]["hit"] and first["wall_seconds"]["dag_build_and_serialize"] == 0
        expected_traces = [path.read_bytes() for path in (timeline, resident, fabric)]
        direct, _ = run("--jobs", 2, "--stats", "--dag", tmp / "parallel.dag",
                        "--timeline", timeline, "--residency", resident, "--fabric-trace", fabric)
        assert [path.read_bytes() for path in (timeline, resident, fabric)] == expected_traces
        assert dag.read_bytes() == (tmp / "parallel.dag").read_bytes()
        for field in ("total_cycles", "nodes", "register_estimate", "cache", "fabric_endpoints"):
            assert first[field] == direct[field], field
        stats = direct["performance"]
        assert len(stats["adaptor"]["ctas"]) == 1 and stats["adaptor"]["edges"] > 0
        assert stats["adaptor"]["template_blocks_built"] == 1 and stats["adaptor"]["cta_count"] == 2
        assert sum(stats["native"]["wall_seconds"].values()) <= direct["wall_seconds"]["native_process"] + .01
        assert stats["adaptor"]["dsl_bytes"] == dag.stat().st_size
        plain, _ = run("--timeline", timeline, "--residency", resident, "--fabric-trace", fabric,
                       script=player, input_path=dag)
        assert "performance" not in plain and [path.read_bytes() for path in (timeline, resident, fabric)] == expected_traces

        # Runtime profiles do not invalidate a graph; each independent run is cold.
        profiles = []
        for frequency in (1300, 1000):
            root = tmp / str(frequency)
            (root / "ppu15").mkdir(parents=True)
            text = (ROOT / "configs/ppu15/device.cfg").read_text().replace("core_frequency_mhz=1300", f"core_frequency_mhz={frequency}")
            (root / "ppu15/device.cfg").write_text(text)
            profiles.append(root)
        sweep, _ = run("--config-dir", profiles[0], "--config-dir", profiles[1], "--stats", script=player, input_path=dag)
        assert [r["core_frequency_mhz"] for r in sweep["runs"]] == [1300, 1000]
        assert all(r["cache_initial_state"] == "cold" for r in sweep["runs"])
        hit, _ = run("--cache-dir", cache, "--config-dir", profiles[1])
        assert hit["dag_cache"]["hit"] and hit["total_cycles"] == sweep["runs"][1]["total_cycles"]

        # Identity includes policy, overrides, compiler provenance and backend reports.
        keys = {build["dag_cache"]["key"]}
        metadata = tmp / "compiler.json"
        metadata.write_text(json.dumps(dict(compiler="test", flags=["test-flag"])))
        for options in [("--register-policy", "legacy"), ("--register-bytes-per-block", 1024),
                        ("--compile-metadata", metadata)]:
            changed, _ = run("--build-only", "--cache-dir", cache, *options)
            assert not changed["dag_cache"]["hit"] and changed["dag_cache"]["key"] not in keys
            keys.add(changed["dag_cache"]["key"])
        raw = gzip.decompress(source.read_bytes())
        ir = TIR(json.loads(raw)); grid, threads = launch_geometry(ir)
        backend = dict(version=1, arch="ppu_15", kernel=ir.kernel, grid=list(grid), threads_per_block=threads,
                       tir_sha256=hashlib.sha256(raw).hexdigest(), inputs_sha256=None,
                       compiler="synthetic", binary_sha256="0"*64, register_bytes_per_block=1024, spill_status="none")
        path = tmp / "backend.json"
        for budget in (1024,2048):
            backend["register_bytes_per_block"] = budget
            path.write_text(json.dumps(backend))
            changed, _ = run("--build-only", "--cache-dir", cache, "--backend-report", path)
            assert changed["dag_cache"]["key"] not in keys
            keys.add(changed["dag_cache"]["key"])
        backend.update(spill_status="trace", spills=[dict(block=0, before_node=1, warp=0, byte_offsets=[0],
                       bytes_per_lane=4, depends_on=[], op=op) for op in ("spill_store", "spill_reload")])
        path.write_text(json.dumps(backend))
        changed, _ = run("--build-only", "--cache-dir", cache, "--backend-report", path)
        assert changed["dag_cache"]["key"] not in keys and changed["nodes"]["spill_reload"] == 1

        # Real integer tensor input contents, IR contents and helper code invalidate reuse.
        integer = tmp / "integer.json"
        integer.write_text(raw.decode().replace("float16", "int32"))
        integer_ir = TIR(json.loads(integer.read_bytes()))
        ptr = next(iter(integer_ir.readonly))
        parameter = integer_ir.data(integer_ir.data(ptr)["name"])
        values = tmp / "inputs.json"
        for offset in (0,1):
            values.write_text(json.dumps({parameter: [i+offset for i in range(256)]}))
            changed, _ = run("--build-only", "--cache-dir", cache, "--inputs", values, input_path=integer)
            assert changed["dag_cache"]["key"] not in keys
            keys.add(changed["dag_cache"]["key"])
        module = json.loads(raw)
        functions = module["nodes"][module["nodes"][module["root_index"]]["data"]["functions"]]["data"]
        name_ref = len(module["nodes"])
        module["nodes"].append(dict(type="ffi.String", data="second_kernel"))
        variable = copy.deepcopy(module["nodes"][functions[0]])
        variable["data"]["name_hint"] = name_ref
        module["nodes"].append(variable)
        functions.extend([len(module["nodes"])-1, functions[1]])
        module_path = tmp / "module.json"; module_path.write_text(json.dumps(module))
        for kernel in (ir.kernel, "second_kernel"):
            changed, _ = run("--build-only", "--cache-dir", cache, "--kernel", kernel, input_path=module_path)
            assert changed["dag_cache"]["key"] not in keys
            keys.add(changed["dag_cache"]["key"])
        code = tmp / "code"; code.mkdir()
        for name in BUILD_MODULES:
            shutil.copyfile(ROOT / "scripts" / name, code / name)
        with (code / "gtsim_ranges.py").open("a") as stream:
            stream.write("\n# changed helper version\n")
        changed, _ = run("--build-only", "--cache-dir", cache, script=code / cli.name)
        assert not changed["dag_cache"]["hit"] and changed["dag_cache"]["key"] not in keys

        # Concurrent construction publishes one complete entry, never a half-written DAG.
        shared = tmp / "concurrent"
        commands = [[sys.executable, str(cli), str(source), "--build-only", "--cache-dir", str(shared),
                     "--report", str(tmp / f"concurrent-{i}.json")] for i in range(2)]
        processes = [subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for command in commands]
        for process in processes:
            stdout, stderr = process.communicate(timeout=60)
            assert process.returncode == 0, stdout + stderr
        assert len(list(shared.iterdir())) == 1
        validate_artifact(next(shared.iterdir()) / "workload.dag")

        # Both kernel instances retain host order, cache reuse and failure propagation.
        launches = tmp / "launches.json"
        launches.write_text(json.dumps(dict(version=1, order_source="test host order", launches=[
            dict(device_json=str(source)), dict(device_json=str(source))])))
        result = replay(launches, tmp / "multi", sim, cache_dir=cache, stats=True)
        assert all(item["result"]["dag_cache"]["hit"] for item in result["launches"])
        assert result["predicted_us"] == 2*first["total_cycles"]/first["core_frequency_mhz"]

        # Rejected inputs never become artifacts; native failures are not successful runs.
        failed, _ = run("--kernel", "missing", "--cache-dir", tmp / "failed-cache", success=False)
        assert failed["status"] == "failed" and not (tmp / "failed-cache").exists()
        broken = json.loads(raw)
        model = TIR(broken)
        load = next(e["data"] for e in model.nodes if e["type"] == "tirx.BufferLoad")
        extent = len(model.nodes)
        model.nodes.append(dict(type="ir.IntImm", data=dict(dtype="int32", value=128)))
        shape = len(model.nodes); model.nodes.append(dict(type="ffi.Array", data=[extent]))
        model.data(load["buffer"])["shape"] = shape
        bad_ir = tmp / "bad-ir.json"; bad_ir.write_text(json.dumps(broken))
        failed, _ = run("--build-only", "--cache-dir", tmp / "partial-cache", input_path=bad_ir, success=False)
        assert failed["status"] == "failed" and not (tmp / "partial-cache").exists()
        failed, _ = run("--cache-dir", cache, "--sim", tmp / "missing", success=False)
        assert failed["status"] == "failed"
        cached_dag = cache / build["dag_cache"]["key"] / "workload.dag"
        with cached_dag.open("ab") as stream:
            stream.write(b"corrupt")
        rejected, _ = run("--cache-dir", cache, success=False)
        assert "invalid DAG artifact" in rejected["diagnostic"]
        with dag.open("ab") as stream:
            stream.write(b"corrupt")
        rejected, _ = run(script=player, input_path=dag, success=False)
        assert rejected["status"] == "failed" and "invalid DAG artifact" in rejected["diagnostic"]
        dag.write_bytes((tmp / "parallel.dag").read_bytes())
        altered = copy.deepcopy(artifact)
        altered["identity"]["dsl_version"] = 999
        altered["key"] = identity_key(altered["identity"])
        altered["metadata_sha256"] = identity_key({name: altered[name] for name in ("identity", "dag", "build")})
        sidecar(dag).write_text(json.dumps(altered))
        run(script=player, input_path=dag, success=False)
    print("Cache identity, concurrency, replay, profile sweep and instrumentation checks passed")


if __name__ == "__main__":
    main(sys.argv[1])
