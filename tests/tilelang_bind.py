"""Value naming must not charge work; mutable local captures still copy."""
from collections import Counter
import copy
import gzip
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_tilelang import Block, TIR, build_block, launch_geometry, serialize


class CopyIR:
    """Small edits of a compiler-exported vector copy, preserving its launch."""

    def __init__(self, dtype="float16"):
        source = gzip.decompress((ROOT / "tests/data/tilelang/copy_fp16.json.gz").read_bytes())
        self.doc = json.loads(source.decode().replace("float16", dtype))
        self.ir = TIR(self.doc)
        self.site = next(i for i, e in enumerate(self.ir.nodes) if e["type"] == "tirx.BufferStore")
        self.store = copy.deepcopy(self.ir.data(self.site))
        self.source = self.store["value"]
        self.dtype = dtype

    def add(self, kind, data):
        self.ir.nodes.append(dict(type=kind, data=data))
        return len(self.ir.nodes) - 1

    def var(self, name, dtype=None):
        return self.add("tirx.Var", dict(dtype=dtype or self.dtype + "x2", name=self.add("ffi.String", name)))

    def bind(self, var, value):
        return self.add("tirx.Bind", dict(var=var, value=value))

    def output(self, value):
        return self.add("tirx.BufferStore", {**self.store, "value": value})

    def sequence(self, statements):
        self.ir.nodes[self.site] = dict(type="tirx.SeqStmt", data=dict(seq=self.add("ffi.Array", statements)))

    def constant(self, value):
        scalar = self.add("ir.IntImm" if self.dtype == "int32" else "ir.FloatImm",
                          dict(dtype=self.dtype, value=value))
        return self.add("tirx.Broadcast", dict(dtype=self.dtype + "x2", value=scalar,
                                              lanes=self.add("ir.IntImm", dict(dtype="int32", value=2))))

    def inputs(self):
        buffer = self.ir.data(self.ir.data(self.source)["buffer"])
        name = self.ir.data(self.ir.data(buffer["data"])["name"])
        return {name: list(range(256))} if self.dtype == "int32" else None


def model(case):
    ir = TIR(case.doc, case.inputs())
    grid, threads = launch_geometry(ir)
    warps = (threads + 31) // 32
    nodes, peak = build_block(ir, grid, warps, 0, True)
    return (1, warps, ir.shared), nodes, peak


def cycles(sim, launch, nodes):
    result = subprocess.run([sim], input=serialize(launch, nodes), text=True,
                            capture_output=True, timeout=60, check=True)
    return int(next(line.split(": ")[1] for line in result.stdout.splitlines()
                    if line.startswith("Total cycles: ")))


def per_warp(nodes):
    """Compare operation payloads and edges without depending on traversal order."""
    result = []
    for warp in sorted({n.warp for n in nodes}):
        indices = [i for i, n in enumerate(nodes) if n.warp == warp]
        remap = {old: new for new, old in enumerate(indices)}
        result.append([(nodes[i].op, nodes[i].dtype, nodes[i].tile, nodes[i].lanes,
                        sorted((kind, remap[parent]) for kind, parent in nodes[i].deps)) for i in indices])
    return result


def equivalence(sim):
    for expression in ("load", "arithmetic", "cast", "broadcast"):
        direct = CopyIR()
        source = direct.source
        if expression == "arithmetic":
            source = direct.add("tirx.Add", dict(dtype="float16x2", a=source, b=direct.constant(1)))
        elif expression == "cast":
            wide = direct.add("tirx.Cast", dict(dtype="float32x2", value=source))
            source = direct.add("tirx.Cast", dict(dtype="float16x2", value=wide))
        elif expression == "broadcast":
            load = direct.ir.data(source)
            ramp = direct.ir.data(direct.ir.data(load["indices"])[0])
            scalar = direct.add("tirx.BufferLoad", {**load, "dtype": "float16",
                                "indices": direct.add("ffi.Array", [ramp["base"]])})
            source = direct.add("tirx.Broadcast", dict(dtype="float16x2", value=scalar, lanes=ramp["lanes"]))
        direct.sequence([direct.output(source)])
        launch, expected, peak = model(direct)
        expected_cycles = cycles(sim, launch, expected)
        for aliases in (1, 2):
            bound = copy.deepcopy(direct)
            statements, value = [], source
            for number in range(aliases):
                var = bound.var(f"value_{number}")
                statements.append(bound.bind(var, value))
                value = var
            bound.sequence([*statements, bound.output(value)])
            actual_launch, actual, actual_peak = model(bound)
            assert Counter(n.op for n in actual) == Counter(n.op for n in expected)
            assert not any(n.op == "move" for n in actual)
            assert per_warp(actual) == per_warp(expected), expression
            expected_peak = 2 if expression == "broadcast" else 8 if expression == "cast" else 4
            assert actual_peak == peak == expected_peak
            assert cycles(sim, actual_launch, actual) == expected_cycles, expression
        print(f"{expression}: direct/bind/alias = {expected_cycles} cycles, {peak} B/thread")


def observe_values(case, observations):
    ir = TIR(case.doc, case.inputs())
    _, threads = launch_geometry(ir)

    class ObservedBlock(Block):
        def walk(self, ref, env, guards=None):
            super().walk(ref, env, guards)
            for var, expected in observations.get(ref, ()):
                # Check both vector components, multiple lanes and warp boundaries.
                for thread in (0, 1, 31, 32, threads - 1):
                    values = [ir.scalar(var, {**env, "warp_start": thread // 32 * 32,
                                             "lane": thread % 32, "vector_index": i}) for i in range(2)]
                    assert values == expected(thread), (thread, values)

    block = ObservedBlock(ir, 0, {"blockIdx.x": 0, "blockIdx.y": 0, "blockIdx.z": 0},
                          (threads + 31) // 32, [])
    block.walk(ir.body, {"read_integer": block.read_integer})


def rebinding(sim):
    case = CopyIR("int32")
    x, y = case.var("x"), case.var("y")
    changed = case.add("tirx.Add", dict(dtype="int32x2", a=case.source, b=case.constant(1)))
    first, alias, second = case.bind(x, case.source), case.bind(y, x), case.bind(x, changed)
    case.sequence([first, alias, second, case.output(y), case.output(x)])
    observe_values(case, {second: [(y, lambda t: [2*t, 2*t+1]), (x, lambda t: [2*t+1, 2*t+2])]})
    launch, nodes, peak = model(case)
    assert not any(n.op == "move" for n in nodes)
    assert peak == 16  # Both immutable vector values remain live.
    for warp in range(launch[1]):
        loads = [i for i, n in enumerate(nodes) if n.warp == warp and n.op == "vector_load"]
        stores = [n for n in nodes if n.warp == warp and n.op == "store"]
        add = next(i for i, n in enumerate(nodes) if n.warp == warp and n.op == "add")
        assert ("D", loads[0]) in stores[0].deps and ("D", add) not in stores[0].deps
        assert ("D", add) in stores[1].deps
    cycles(sim, launch, nodes)


def mutable_snapshot(sim):
    case = CopyIR("int32")
    load = case.ir.data(case.source)
    buffer = case.ir.data(load["buffer"])
    pointer = case.ir.data(buffer["data"])
    annotation = case.ir.data(pointer["type_annotation"])
    local_type = case.add("ir.PointerType", {**annotation, "storage_scope": case.add("ffi.String", "local")})
    local_ptr = case.add("tirx.Var", {**pointer, "type_annotation": local_type})
    two = case.add("ir.IntImm", dict(dtype="int32", value=2))
    zero = case.add("ir.IntImm", dict(dtype="int32", value=0))
    local_buf = case.add("tirx.Buffer", {**buffer, "data": local_ptr, "shape": case.add("ffi.Array", [two])})
    ramp = case.ir.data(case.ir.data(load["indices"])[0])
    indices = case.add("ffi.Array", [case.add("tirx.Ramp", {**ramp, "base": zero})])
    local_load = case.add("tirx.BufferLoad", {**load, "buffer": local_buf, "indices": indices})
    local_store = {**case.store, "buffer": local_buf, "indices": indices}
    x = case.var("snapshot")
    bind = case.bind(x, local_load)
    overwrite = case.add("tirx.BufferStore", {**local_store, "value": case.constant(99)})
    case.sequence([case.add("tirx.AllocBuffer", dict(buffer=local_buf)),
                   case.add("tirx.BufferStore", {**local_store, "value": case.source}),
                   bind, overwrite, case.output(x)])
    observe_values(case, {overwrite: [(x, lambda t: [2*t, 2*t+1])]})
    launch, nodes, _ = model(case)
    for warp in range(launch[1]):
        ops = [(i, n) for i, n in enumerate(nodes) if n.warp == warp]
        assert [n.op for _, n in ops] == ["vector_load", "move", "fill", "store"]
        load_id, snapshot_id, fill_id, _ = [i for i, _ in ops]
        assert ("D", load_id) in ops[1][1].deps
        assert ("R", snapshot_id) in ops[2][1].deps
        assert ("D", snapshot_id) in ops[3][1].deps
        assert ("D", fill_id) not in ops[3][1].deps
    cycles(sim, launch, nodes)


def scoped_partial_binding(sim):
    case = CopyIR()
    x = case.var("scoped")
    tx = next(case.ir.data(entry["data"]["node"])["var"] for entry in case.ir.nodes
              if entry["type"] == "tirx.AttrStmt"
              and case.ir.data(entry["data"]["attr_key"]) == "thread_extent"
              and case.ir.data(case.ir.data(entry["data"]["node"])["thread_tag"]) == "threadIdx.x")
    two = case.add("ir.IntImm", dict(dtype="int32", value=2))
    zero = case.add("ir.IntImm", dict(dtype="int32", value=0))
    parity = case.add("tirx.FloorMod", dict(dtype="int32", a=tx, b=two))
    condition = case.add("tirx.EQ", dict(dtype="bool", a=parity, b=zero))
    inner = case.add("tirx.SeqStmt", dict(seq=case.add("ffi.Array", [case.bind(x, case.source), case.output(x)])))
    branch = case.add("tirx.IfThenElse", dict(condition=condition, then_case=inner, else_case=0))
    case.sequence([case.bind(x, case.source), branch, case.output(x)])
    launch, nodes, peak = model(case)
    assert peak == 8  # Inner and outer values overlap only in the active lanes.
    for warp in range(launch[1]):
        ops = [(i, n) for i, n in enumerate(nodes) if n.warp == warp]
        assert [n.op for _, n in ops] == ["vector_load", "vector_load", "store", "store"]
        outer, inner, _, _ = [i for i, _ in ops]
        assert len(nodes[inner].lanes) == 16
        assert ("D", inner) in ops[2][1].deps
        assert ("D", outer) in ops[3][1].deps and ("D", inner) not in ops[3][1].deps
    cycles(sim, launch, nodes)


if __name__ == "__main__":
    equivalence(sys.argv[1])
    rebinding(sys.argv[1])
    mutable_snapshot(sys.argv[1])
    scoped_partial_binding(sys.argv[1])
