"""Compare translated templates with independently built CTAs and full traces.

The expanded builder is the oracle, including all node metadata and dependency
events. These tests do not approximate a kernel by multiplying one CTA's time.
"""
import copy
import gzip
import json
from math import prod
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gtsim_tilelang as f
from gtsim_templates import Affine, NotTranslatable, TranslationProof, coordinates, translation_plan


def fixture(name):
    return json.loads(gzip.decompress((ROOT / "tests/data/tilelang" / (name + ".json.gz")).read_bytes()))


def relocate(nodes, block, grid, swizzle, shifts):
    result = copy.deepcopy(nodes)
    coords = coordinates(block, grid, swizzle or 0)
    for node in result:
        node.block = block
        if node.op not in {"vector_load", "store", "aiu_load", "cp_async", "atomic_add"}:
            continue
        delta = sum(a*b for a, b in zip(shifts[node.tensor], coords)) // f.ELEMENT_BYTES[node.dtype]
        if node.lanes:
            node.lanes = tuple(value + delta for value in node.lanes)
        else:
            r, c, rows, cols, stride = node.tile
            r, c = divmod(r*stride + c + delta, stride)
            node.tile = r, c, rows, cols, stride
    return result


def arithmetic():
    ir = f.TIR.__new__(f.TIR)
    ir.nodes = [{"type": "", "data": {}}]
    ir.bindings = {}
    def add(kind, **data):
        ir.nodes.append(dict(type=kind, data=data))
        return len(ir.nodes)-1
    x = add("tirx.Var", dtype="int32")
    loop = add("tirx.Var", dtype="int32")
    eight = add("ir.IntImm", dtype="int32", value=8)
    two = add("ir.IntImm", dtype="int32", value=2)
    mul = add("tirx.Mul", a=x, b=eight, dtype="int32")
    plus = add("tirx.Add", a=mul, b=loop, dtype="int32")
    div = add("tirx.FloorDiv", a=plus, b=two, dtype="int32")
    mod = add("tirx.FloorMod", a=plus, b=two, dtype="int32")
    proof = TranslationProof(ir, (4, 1, 1), f.ELEMENT_BITS)
    env = {x: Affine(0, 3, (1, 0, 0)), loop: Affine(0, 7)}
    assert proof.affine(div, env).shift == (4, 0, 0)
    assert proof.affine(mod, env).shift == (0, 0, 0)
    for expr in [add("tirx.FloorDiv", a=x, b=two, dtype="int32"),
                 add("tirx.Mul", a=x, b=loop, dtype="int32"),
                 add("tirx.Min", a=x, b=two, dtype="int32"),
                 add("tirx.Cast", value=plus, dtype="int4")]:
        try:
            proof.affine(expr, env)
        except NotTranslatable:
            pass
        else:
            raise AssertionError("unproven block-dependent expression accepted")
    for grid, swizzle in [((5, 7, 2), 3), ((2, 2, 1), 10)]:
        coords = {coordinates(i, grid, swizzle) for i in range(prod(grid))}
        assert coords == {(x,y,z) for x in range(grid[0]) for y in range(grid[1]) for z in range(grid[2])}
    def call(name, args, dtype):
        op = len(ir.nodes); ir.nodes.append(dict(type="ir.Op", data=name))
        arguments = len(ir.nodes); ir.nodes.append(dict(type="ffi.Array", data=args))
        return add("tirx.Call", op=op, args=arguments, dtype=dtype)
    ptr = add("tirx.Var", dtype="handle")
    ir.tensors, ir.types = {ptr: 0}, {ptr: "float16"}
    annotation = call("tirx.type_annotation", [], "float16")
    access = call("tirx.tvm_access_ptr", [annotation, ptr, mul, two, two], "handle")
    proof.independent(access, env)
    assert proof.shifts[ptr] == (16, 0, 0)
    ir.data(annotation)["dtype"] = "float32"
    try:
        proof.independent(access, env)
    except NotTranslatable as error:
        assert "reinterpreted" in str(error)
    else:
        raise AssertionError("mixed element units accepted for one global pointer")


def main(sim):
    arithmetic()
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        def run(dsl, success=True):
            paths = [tmp / (kind + ".tsv") for kind in ("timeline", "residency", "fabric-trace")]
            cmd = [sim]
            for flag, path in zip(("timeline", "residency", "fabric-trace"), paths):
                cmd += ["--"+flag, str(path)]
            proc = subprocess.run(cmd, input=dsl, text=True, capture_output=True, timeout=90)
            assert (proc.returncode == 0) == success, proc.stdout + proc.stderr
            return (proc.stdout, *(p.read_bytes() for p in paths)) if success else proc.stderr

        names = ["copy_fp16", "copy_bf16", "copy_2d", "add_fp32", "fused_cast", "aiu_on", "aiu_off",
                 "softmax32", "softmax128", "deepseek_v41/gemm_fp8", "deepseek_v41/gemm_fp4"]
        cases = [(name, None) for name in names] + [("copy_2d", 1), ("copy_2d", 10)]
        for name, swizzle in cases:
            ir = f.TIR(fixture(name)); grid, threads = f.launch_geometry(ir)
            if swizzle is not None:
                ir.swizzle = swizzle
            warps = (threads+31)//32; launch = prod(grid), warps, ir.shared
            shifts, reason = translation_plan(ir, grid, f.ELEMENT_BITS)
            assert shifts is not None, (name, reason)
            prototype, peak = f.build_block(ir, grid, warps, 0, True)
            groups = []
            for block in range(launch[0]):
                nodes, other_peak = f.build_block(ir, grid, warps, block, True)
                assert nodes == relocate(prototype, block, grid, ir.swizzle, shifts), (name, block)
                assert peak == other_peak, (name, "register pressure")
                groups.append(nodes)
            expanded = "".join(f.dag_lines(launch, groups, register_peak=lambda: peak))
            compact = "".join(f.template_lines(launch, prototype, grid, ir.swizzle, shifts, register_peak=lambda: peak))
            assert run(expanded) == run(compact), (name, "event or contention difference")
            if name == "copy_2d":
                invalid = compact.replace("instances 2 2 1", "instances 2 2 2")
                assert "invalid CTA template launch" in run(invalid, False)
                invalid = compact.replace("translate 0 32 256 0", "translate 0 9223372036854775807 256 0")
                assert run(invalid, False)
                invalid = compact.replace("translate 1 32 256 0", "translate 0 32 256 0")
                assert "invalid CTA template translation" in run(invalid, False)
            print(name, "all nodes, register peaks, traces and statistics identical", flush=True)

        # Guards and integer tensors must retain ordinary per-CTA evaluation.
        for name in ("tail_add_fp32", "deepseek_v41/sparse_window", "deepseek_v41/act_fp4_qdq"):
            ir = f.TIR(fixture(name)); grid, _ = f.launch_geometry(ir)
            shifts, reason = translation_plan(ir, grid, f.ELEMENT_BITS)
            assert shifts is None and reason, name

        ir = f.TIR(fixture("aiu_on"))
        block_y = next(ir.data(entry["data"]["node"])["var"] for entry in ir.nodes
                       if entry["type"] == "tirx.AttrStmt" and ir.data(entry["data"]["attr_key"]) == "thread_extent"
                       and ir.data(ir.data(entry["data"]["node"])["thread_tag"]) == "blockIdx.y")
        call = next(entry["data"] for i, entry in enumerate(ir.nodes)
                    if entry["type"] == "tirx.Call" and ir.call(i)[0] == "tl.ppu_aiu_load")
        flags = ir.data(call["annotations"])
        flag = next(i+1 for i in range(0, len(flags), 2) if ir.data(flags[i]) == "no_implicit_async_commit_wait")
        expression = len(ir.nodes)
        ir.nodes.append(dict(type="tirx.Add", data=dict(a=block_y, b=flags[flag], dtype="int32")))
        flags[flag] = expression
        grid, threads = f.launch_geometry(ir)
        assert translation_plan(ir, grid, f.ELEMENT_BITS)[0] is None, "block-dependent call annotation ignored"
        f.build_block(ir, grid, (threads+31)//32, 0)
        try:
            f.build_block(ir, grid, (threads+31)//32, 1)
        except ValueError as error:
            assert "explicit commit/wait" in str(error)
        else:
            raise AssertionError("nonzero CTA did not exercise the changed annotation")

        # Multiple CTAs contend for the same atomic addresses. A shared template
        # must not share execution state, suppress requests, or alter dependency events.
        proto = [f.Node("atomic_add", 0, 0, dtype="float32", tile=(0,0,1,32,0), lanes=tuple(range(32))),
                 f.Node("vector_load", 0, 0, dtype="float32", tile=(0,0,1,32,0), lanes=tuple(range(32)), deps={("D",0)}),
                 f.Node("store", 0, 0, dtype="float32", tile=(0,0,1,32,0), lanes=tuple(range(32)), deps={("R",1)})]
        groups = []
        for block in range(8):
            group = copy.deepcopy(proto)
            for node in group:
                node.block = block
            groups.append(group)
        expanded = "".join(f.dag_lines((8,1,0), groups))
        compact = "".join(f.template_lines((8,1,0), proto, (8,1,1), 0, {0:(0,0,0)}))
        assert run(expanded) == run(compact), "atomic address conflicts changed"

        cli = ROOT / "scripts/gtsim_tilelang.py"
        source = ROOT / "tests/data/tilelang/copy_2d.json.gz"
        def build_cli(fmt, jobs=1, source=source, success=True):
            dag, report = tmp / (fmt+".dag"), tmp / (fmt+".json")
            proc = subprocess.run([sys.executable, str(cli), str(source), "--dag-format", fmt, "--jobs", str(jobs),
                                   "--dag", str(dag), "--report", str(report), "--stats", "--build-only"],
                                  text=True, capture_output=True, timeout=60)
            assert (proc.returncode == 0) == success, proc.stdout+proc.stderr
            return (dag.read_bytes() if success else None), json.loads(report.read_bytes())
        expanded, old = build_cli("expanded")
        parallel, _ = build_cli("expanded", 2)
        compact, new = build_cli("auto")
        assert expanded == parallel and len(compact) < len(expanded)
        assert old["nodes"] == new["nodes"]
        assert old["performance"]["adaptor"]["cta_count"] == new["performance"]["adaptor"]["cta_count"] == 4
        assert len(old["performance"]["adaptor"]["ctas"]) == 4
        assert len(new["performance"]["adaptor"]["ctas"]) == 1
        assert run(expanded.decode()) == run(compact.decode())
        tail = ROOT / "tests/data/tilelang/tail_add_fp32.json.gz"
        expanded, _ = build_cli("expanded", source=tail)
        auto, report = build_cli("auto", source=tail)
        assert auto == expanded and not report["cta_template"]["enabled"]
        _, report = build_cli("template", source=tail, success=False)
        assert "CTA translation not proven" in report["diagnostic"]
    print("Template proof, fallback, parallel reference path and native fidelity passed")


if __name__ == "__main__":
    main(sys.argv[1])
