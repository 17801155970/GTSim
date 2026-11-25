"""Check the imported work and native replay of DeepSeek-V4.1 device TIR."""

from collections import Counter
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from tilelang_ir import ROOT, TIR, addresses, build, fixture, serialize


DATA = ROOT / "tests/data/tilelang/deepseek_v41"


def read_fixture(name):
    return json.loads(fixture("deepseek_v41/" + name))


def tensor(ir, name):
    return next(i for ptr, i in ir.tensors.items() if ir.data(ir.data(ptr)["name"]) == name)


def check_memory_coverage(nodes):
    initialized = set()
    block = None
    for node in nodes:
        if node.block != block:
            initialized.clear()
            block = node.block
        if node.op == "shared_store":
            size = {"float8_e4m3": 1, "uint8": 1, "bfloat16": 2, "float32": 4}[node.dtype]
            initialized.update(byte for i in addresses(node) for byte in range(i * size, (i + 1) * size))
        if node.fragment_offsets:
            size = 2 if node.dtype == "bfloat16" else 1
            assert len(node.fragment_offsets) * size == 512
            assert len(set(node.fragment_offsets)) == len(node.fragment_offsets)
            assert all(byte in initialized for i in node.fragment_offsets for byte in range(i * size, (i + 1) * size))


def replay(sim, tmp, name, launch, nodes, inputs=None):
    trace = tmp / (name + ".tsv")
    if inputs is None:
        result = subprocess.run([sim, "--timeline", str(trace)], input=serialize(launch, nodes),
                                text=True, capture_output=True, check=True)
    else:
        data = tmp / (name + ".inputs.json")
        data.write_text(json.dumps(inputs))
        dag = tmp / (name + ".dag")
        result = subprocess.run([sys.executable, str(ROOT / "scripts/gtsim_tilelang.py"),
                                 str(DATA / (name + ".json.gz")), "--inputs", str(data), "--dag", str(dag),
                                 "--timeline", str(trace), "--sim", sim, "--register-policy", "legacy"],
                                text=True, capture_output=True, check=True)
        assert dag.read_text() == serialize(launch, nodes)
    assert f"Finished: {len(nodes)}/{len(nodes)}" in result.stdout, result.stdout[-1000:]
    with trace.open() as handle:
        events = list(csv.DictReader(handle, delimiter="\t"))
    assert len(events) == len(nodes)
    for i, node in enumerate(nodes):
        if node.fragment_offsets:
            assert events[i]["tsm_subop_bytes"] == "128,128,128,128"
        issued = int(events[i]["issue"])
        assert 0 <= issued <= int(events[i]["end"])
        for event, parent in node.deps:
            field = {"A": "issue", "I": "issue_release", "R": "operands_read", "D": "end"}[event]
            assert 0 <= int(events[parent][field]) < issued, (node.op, event, nodes[parent].op)
    return result.stdout


def verify_dense(sim, tmp):
    for name in ("act_fp8", "act_fp4_qdq", "gemm_fp8", "gemm_fp4", "mhc_sinkhorn"):
        doc = read_fixture(name)
        ir = TIR(doc)
        launch, nodes = build(doc)
        out = replay(sim, tmp, name, launch, nodes)
        if name.startswith("act_"):
            src = [i for n in nodes if n.op == "vector_load" and n.tensor == tensor(ir, "X") for i in addresses(n)]
            scales = [i for n in nodes if n.op == "store" and n.tensor == tensor(ir, "S") for i in addresses(n)]
            outputs = [i for n in nodes if n.op == "store" and n.tensor == tensor(ir, "Y") for i in addresses(n)]
            assert sorted(src) == sorted(outputs) == list(range(4096))
            assert sorted(scales) == list(range(128))
            expected_cast = "float8_e4m3" if name == "act_fp8" else "float4_e2m1fn"
            assert sum(n.tile[3] for n in nodes if n.result_dtype == expected_cast) == 4096
        if name.startswith("gemm_"):
            check_memory_coverage(nodes)
            matrix = [n for n in nodes if n.op == "mma_fp8"]
            assert len(matrix) == 64 and all(n.matrix_shape == (16, 16, 32) and n.matrix_input == "float8_e4m3"
                                             for n in matrix)
            assert "Matrix instructions: 64, FLOP: 1048576" in out
            outputs = [i for n in nodes if n.op == "store" and n.tensor == tensor(ir, "C") for i in addresses(n)]
            assert sorted(outputs) == list(range(4096))
            if name == "gemm_fp4":
                packed = [n for n in nodes if n.op == "vector_load" and n.tensor == tensor(ir, "B")]
                assert packed and all(n.dtype == "uint8" and n.detail["logical_elements"] == 2 * n.tile[3] for n in packed)
                assert sorted(i for n in packed for i in addresses(n)) == list(range(8192))
        if name == "mhc_sinkhorn":
            assert {n.op for n in nodes} >= {"exp", "div", "shuffle_xor"}
            expected = {"pre": 4, "post": 4, "comb": 16}
            for key, count in expected.items():
                assert sorted(i for n in nodes if n.op == "store" and n.tensor == tensor(ir, key)
                              for i in addresses(n)) == list(range(count))


def verify_sparse(sim, tmp):
    name = "sparse_window"
    doc = read_fixture(name)
    ir = TIR(doc)
    indices = [-1 if i % 7 == 0 else 512 + (i * 11) % 57 for i in range(128)]
    inputs = {"topk_idxs": indices}
    launch, nodes = build(doc, inputs)
    check_memory_coverage(nodes)
    gather = Counter(i for n in nodes if n.op == "vector_load" and n.tensor == tensor(ir, "kv")
                     for i in addresses(n))
    expected = Counter(row * 512 + col for row in indices if row >= 0 for col in range(512))
    assert gather == expected
    output = [i for n in nodes if n.op == "store" and n.tensor == tensor(ir, "o") for i in addresses(n)]
    assert sorted(output) == list(range(64 * 512))
    assert any(n.detail.get("trans_block") == 1 for n in nodes)
    assert sum(n.op == "mma" for n in nodes) == 2048
    out = replay(sim, tmp, name, launch, nodes, inputs)
    assert "Matrix instructions: 2048, FLOP: 16777216" in out

    for values, message in [(None, "missing integer tensor data for topk_idxs"),
                            ({"topk_idxs": [0]}, "integer tensor input is shorter")]:
        try:
            build(doc, values)
        except ValueError as error:
            assert message in str(error), str(error)
        else:
            raise AssertionError("sparse kernel accepted without a complete index tensor")


def verify_bound_shape(sim, tmp):
    name = "mhc_dynamic"
    doc = read_fixture(name)
    inputs = {"n": 2}
    ir = TIR(doc, inputs)
    launch, nodes = build(doc, inputs)
    assert launch == (2, 2, 96)
    assert sorted(i for node in nodes if node.op == "store" and node.tensor == tensor(ir, "comb")
                  for i in addresses(node)) == list(range(32))
    replay(sim, tmp, name, launch, nodes, inputs)
    try:
        build(doc)
    except ValueError as error:
        assert "missing integer scalar kernel parameter n" in str(error), str(error)
    else:
        raise AssertionError("symbolic launch silently accepted without its extent")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        verify_dense(sys.argv[1], Path(folder))
        verify_bound_shape(sys.argv[1], Path(folder))
        verify_sparse(sys.argv[1], Path(folder))
