"""Coverage and semantic tests, distinct from full official-shape timing runs."""
import copy
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_tilelang import Block, Node, TIR, build, build_block, launch_geometry, serialize
from gtsim_launches import replay


def fixture(name, official=False):
    return json.loads(gzip.decompress((ROOT / "tests/data/tilelang" /
                                      ("official" if official else "") / (name + ".json.gz")).read_bytes()))


def first_block(doc, inputs=None, kernel=None):
    ir = TIR(doc, inputs, kernel)
    grid, threads = launch_geometry(ir)
    nodes, _ = build_block(ir, grid, (threads+31)//32, 0, True)
    return (1, (threads+31)//32, ir.shared), nodes


def main(sim):
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        def run(launch, nodes):
            path = folder / "timeline.tsv"
            p = subprocess.run([sim, "--timeline", str(path)], input=serialize(launch, nodes),
                               text=True, capture_output=True, timeout=60)
            assert p.returncode == 0, p.stderr
            with path.open() as stream:
                return list(csv.DictReader(stream, delimiter="\t")), p.stdout

        # Preserve actual FP16 types through an otherwise identical encoded MMA.
        fp16 = json.loads(json.dumps(fixture("aiu_on")).replace("bfloat16", "float16").replace('"bf16"', '"fp16"'))
        launch, nodes = build(fp16)
        assert any(n.op == "mma_fp16" and n.matrix_input == "float16" for n in nodes)
        run(launch, nodes)
        tf32 = [Node("vector_load", 0, 0, dtype="custom[tfloat32]", tile=(0,0,1,32,0), lanes=tuple(range(32))),
                Node("tsm_fragment_load", 0, 0, dtype="custom[tfloat32]", tile=(0,0,1,128,0), fragment_offsets=tuple(range(128))),
                Node("mma_tf32", 0, 0, dtype="float32", tile=(0,0,16,16,0), matrix_shape=(16,16,8), matrix_input="custom[tfloat32]"),
                Node("rsqrt", 0, 0, dtype="float32", tile=(0,0,1,32,0)),
                Node("log2", 0, 0, dtype="float32", tile=(0,0,1,32,0))]
        rows, _ = run((1,1,512), tf32)
        assert rows[0]["compute_dtype"] == "custom[tfloat32]"
        assert rows[1]["tsm_subop_bytes"] == "128,128,128,128"
        assert "borrow_fp32" in rows[2]["cost_source"]
        assert all(row["component"] == "SFU" and "borrow_exp" in row["cost_source"] for row in rows[3:])

        doc = fixture("mhc_post", True)
        launch, nodes = first_block(doc, {"num_tokens":4096})
        copies = [i for i,n in enumerate(nodes) if n.op == "cp_async"]
        assert copies and all(nodes[i].tile[3] == 128 and len(nodes[i].copy_destination_lanes) == 32 for i in copies)
        assert any(("A", i) in n.deps for i in copies for n in nodes if n.op == "commit")
        assert any(("D", i) in n.deps for i in copies for n in nodes if n.op == "wait")
        run(launch, nodes)
        # All predicates false: still initialize TSM, never read global for cp_async.
        ir = TIR(doc, {"num_tokens":4096})
        false = len(doc["nodes"])
        doc["nodes"].append(dict(type="ir.IntImm", data=dict(dtype="bool", value=0)))
        for ref, entry in enumerate(doc["nodes"]):
            if entry["type"] == "tirx.Call" and ir.call(ref)[0] == "tl.ptx_cp_async":
                args = ir.data(entry["data"]["args"])
                args.append(false)
        launch, nodes = first_block(doc, {"num_tokens":4096})
        assert not any(n.op == "cp_async" for n in nodes)
        assert any(n.detail.get("async_zero_fill") for n in nodes)
        run(launch, nodes)

        # A mixed predicate charges only active global bytes but initializes all
        # requested destinations. Reuse the exact exported copy sites.
        tx = next(ir.data(e["data"]["node"])["var"] for e in ir.nodes
                  if e["type"] == "tirx.AttrStmt" and ir.data(e["data"]["attr_key"]) == "thread_extent"
                  and ir.data(ir.data(e["data"]["node"])["thread_tag"]) == "threadIdx.x")
        def add_ir(kind, data):
            ir.nodes.append(dict(type=kind, data=data)); return len(ir.nodes)-1
        zero = add_ir("ir.IntImm", dict(dtype="int32", value=0))
        two = add_ir("ir.IntImm", dict(dtype="int32", value=2))
        mod = add_ir("tirx.FloorMod", dict(dtype="int32", a=tx, b=two))
        predicate = add_ir("tirx.EQ", dict(dtype="bool", a=mod, b=zero))
        for ref, entry in enumerate(ir.nodes):
            if entry["type"] == "tirx.Call" and ir.call(ref)[0] == "tl.ptx_cp_async":
                ir.data(entry["data"]["args"])[-1] = predicate
        launch, nodes = first_block(doc, {"num_tokens":4096})
        assert all(len(n.lanes) == 16 and n.tile[3] == 64 for n in nodes if n.op == "cp_async")
        assert any(n.detail.get("async_zero_fill") for n in nodes)
        run(launch, nodes)

        launch, nodes = first_block(fixture("mhc_pre_fuse", True), {"num_tokens":2048})
        partial = [i for i,n in enumerate(nodes) if n.op == "sync" and n.detail.get("thread_count") == 64]
        assert partial and all(nodes[i].warp == 1 for i in partial)
        assert all(nodes[j].warp in (1,2) for i in partial for _,j in nodes[i].deps)
        run(launch, nodes)

        for name, kernel, error in [
            ("moe_routed", "moe_forward_tilelang_routed_kernel", "missing integer tensor data"),
            ("mha_inference_ppu", "main_kernel_1", "uninitialized local operand")]:
            doc = fixture(name, True)
            if name == "mha_inference_ppu":
                functions = doc["nodes"][doc["nodes"][doc["root_index"]]["data"]["functions"]]["data"]
                names = [doc["nodes"][doc["nodes"][functions[i]]["data"]["name_hint"]]["data"] for i in range(0,len(functions),2)]
                kernel = next(n for n in names if n.endswith("_1"))
            try:
                first_block(doc, kernel=kernel)
            except ValueError as exc:
                assert error in str(exc), str(exc)
            else:
                raise AssertionError("invalid input was silently accepted")

        # Independent atomic requests on different CTAs exercise shared LLC locking.
        atomic = [Node("atomic_add", b, 0, dtype="float32", tile=(0,0,1,32,0), lanes=tuple(range(32))) for b in range(2)]
        rows, log = run((2,1,0), atomic)
        assert all(int(r["end"]) > int(r["issue"]) for r in rows)
        assert "Finished: 2/2" in log
        ir = TIR(fixture("copy_fp16"))
        nodes = []
        block = Block(ir, 0, {}, 1, nodes)
        output = next(ptr for ptr in ir.tensors if ptr not in ir.readonly)
        block.memory(0, output, "float16", tuple(range(32)), 1, True)
        block.sync("shared")
        block.memory(0, output, "float16", tuple(range(32)), 1, False)
        rows, _ = run((1,1,0), nodes)
        assert int(rows[1]["issue"]) > int(rows[0]["end"])
        assert int(rows[2]["issue"]) > int(rows[1]["end"])

        # Runtime scalar Bind used as an address: emit its load once, retain
        # the dependency, and evaluate each lane's supplied integer input.
        indexed = json.loads(json.dumps(fixture("copy_fp16")).replace("float16", "int32"))
        ir = TIR(indexed)
        def append(kind, data):
            indexed["nodes"].append(dict(type=kind, data=data))
            return len(indexed["nodes"])-1
        site = next(i for i,e in enumerate(ir.nodes) if e["type"] == "tirx.BufferStore")
        statement = copy.deepcopy(ir.data(site))
        load = ir.data(statement["value"], "tirx.BufferLoad")
        ramp = ir.data(ir.data(load["indices"])[0], "tirx.Ramp")
        scalar_load = append("tirx.BufferLoad", {**load, "dtype":"int32",
            "indices":append("ffi.Array", [ramp["base"]])})
        variable = append("tirx.Var", {"dtype":"int32", "name":append("ffi.String", "runtime_index")})
        binding = append("tirx.Bind", dict(var=variable, value=scalar_load))
        # Copy the vector ramp so the destination address stays unchanged.
        source_ramp = append("tirx.Ramp", {**ramp, "base":variable})
        load["indices"] = append("ffi.Array", [source_ramp])
        original = append("tirx.BufferStore", statement)
        ir.nodes[site] = dict(type="tirx.SeqStmt", data=dict(seq=append("ffi.Array", [binding,original])))
        pointer = ir.data(load["buffer"])["data"]
        parameter = ir.data(ir.data(pointer)["name"])
        launch, nodes = build(indexed, {parameter:list(range(256))})
        indexed_loads = [n for n in nodes if n.op == "vector_load" and n.tile[3] > 32]
        assert indexed_loads and all(any(event == "D" and nodes[parent].op == "vector_load"
                                         and nodes[parent].tile[3] == 32 and nodes[parent].warp == n.warp
                                         for event, parent in n.deps) for n in indexed_loads)
        assert not any(n.op == "move" for n in nodes)
        run(launch, nodes)

        # A bound integer vector snapshots every element, not just element zero.
        # Changing its backing input after Bind must not change the bound value.
        doc = json.loads(json.dumps(fixture("copy_fp16")).replace("float16", "int32"))
        ir = TIR(doc)
        site = next(i for i,e in enumerate(ir.nodes) if e["type"] == "tirx.BufferStore")
        stmt = ir.data(site)
        source = stmt["value"]
        pointer = ir.data(ir.data(source)["buffer"])["data"]
        parameter = ir.data(ir.data(pointer)["name"])
        variable = len(ir.nodes)
        ir.nodes.append(dict(type="tirx.Var", data=dict(dtype=ir.data(source)["dtype"], name=ir.data(pointer)["name"])))
        binding_ref = len(ir.nodes)
        ir.nodes.append(dict(type="tirx.Bind", data=dict(var=variable,value=source)))
        original = len(ir.nodes)
        ir.nodes.append(dict(type="tirx.BufferStore", data={**stmt,"value":variable}))
        sequence = len(ir.nodes)
        ir.nodes.append(dict(type="ffi.Array", data=[binding_ref,original]))
        ir.nodes[site] = dict(type="tirx.SeqStmt",data=dict(seq=sequence))
        ir = TIR(doc, {parameter:list(range(256))})
        class ObservedBlock(Block):
            def walk(self, ref, env, guards=None):
                super().walk(ref, env, guards)
                if ref == binding_ref:
                    before = ir.input_values[pointer]
                    ir.input_values[pointer] = tuple(-1 for _ in before)
                    try:
                        assert [ir.scalar(variable, {**env,"warp_start":0,"lane":1,"vector_index":i})
                                for i in range(2)] == [2,3]
                    finally:
                        ir.input_values[pointer] = before
        block = ObservedBlock(ir, 0, {"blockIdx.x":0,"blockIdx.y":0,"blockIdx.z":0}, 1, [])
        block.walk(ir.body, {"read_integer":block.read_integer})

        # Host order is explicit, including two selections from one multi-function module.
        doc = fixture("copy_fp16")
        ir = TIR(doc)
        functions = ir.data(ir.data(doc["root_index"])["functions"])
        name_ref = len(doc["nodes"])
        doc["nodes"].append(dict(type="ffi.String", data="second_kernel"))
        var_ref = len(doc["nodes"])
        var = copy.deepcopy(ir.data(functions[0])); var["name_hint"] = name_ref
        doc["nodes"].append(dict(type="ir.GlobalVar", data=var))
        functions += [var_ref, functions[1]]
        module = folder / "module.json"; module.write_text(json.dumps(doc))
        spec = dict(version=1, order_source="test explicit host calls", launches=[
            dict(device_json="module.json", kernel="second_kernel"), dict(device_json="module.json", kernel=ir.kernel)])
        manifest = folder / "launch.json"; manifest.write_text(json.dumps(spec))
        result = replay(manifest, folder / "serial", sim)
        assert result["status"] == "passed" and result["policy"] == "serial_sum_cold_kernels"
        assert [x["result"]["kernel"] for x in result["launches"]] == ["second_kernel",ir.kernel]
        assert result["predicted_us"] == sum(x["result"]["total_cycles"]/x["result"]["core_frequency_mhz"] for x in result["launches"])
        spec["launches"][1]["kernel"] = "missing"
        manifest.write_text(json.dumps(spec))
        try:
            replay(manifest, folder / "failed", sim)
        except ValueError:
            result = json.loads((folder / "failed/report.json").read_bytes())
            assert result["status"] == "failed" and "predicted_us" not in result
        else:
            raise AssertionError("partial launch result reported as success")
    print("ISSUE 9 dtype, async, partial barrier, atomics, launch order and rejection checks passed")


if __name__ == "__main__":
    main(sys.argv[1])
