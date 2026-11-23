"""End-to-end checks on serialized PPU device modules."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_tilelang import Node, TIR, build, fragment_offsets, serialize


def fixture(mode):
    return gzip.decompress((ROOT / "tests/data/tilelang" / (mode + ".json.gz")).read_bytes())


def addresses(node):
    r, c, rows, cols, stride = node.tile
    if node.lanes:
        width = rows * cols // len(node.lanes)
        return [base + i for base in node.lanes for i in range(width)]
    return [(r + i) * stride + c + j for i in range(rows) for j in range(cols)]


def verify_fragments(nodes, events):
    # Independent oracle: AIU-off's real vector stores tell us where every logical
    # input element was written, including buffer rotation. No XOR decoder here.
    _, producer = build(json.loads(fixture("aiu_off")))
    shared = {}
    for store in producer:
        if store.op == "shared_store":
            load, = [producer[i] for e, i in store.deps if e == "D" and producer[i].op == "vector_load"]
            for logical, physical in zip(addresses(load), addresses(store)):
                shared[store.block, load.tensor, logical] = physical
    issued = Counter()
    for idx, n in enumerate(nodes):
        if n.op != "tsm_fragment_load":
            continue
        key = n.block, n.warp
        batch, inner = divmod(issued[key], 8)
        ki, packet = divmod(inner, 4)
        operand, tile = divmod(packet, 2)
        issued[key] += 1
        expected = [None] * 256
        for row in range(16):
            for col in range(16):
                if operand == 0:
                    logical = (n.block*64 + n.warp%2*32 + tile*16 + row)*96 + batch*32 + ki*16 + col
                    lane, half = (row%8)*4 + (col%8)//2, col%2
                else:
                    logical = (batch*32 + ki*16 + row)*64 + n.warp//2*32 + tile*16 + col
                    lane, half = (col%8)*4 + (row%8)//2, row%2
                register = (col//8)*2 + row//8
                expected[8*lane + 2*register + half] = shared[n.block, operand, logical]
        assert n.fragment_offsets == tuple(expected), (idx, n.detail)
        assert (n.detail["swizzle"], n.detail["transpose"]) == (1-operand, bool(operand))
        penalties = []
        for reg in range(4):
            words = {expected[lane*8 + reg*2 + half] // 2 for lane in range(32) for half in range(2)}
            penalties.append(max(Counter(word % 32 for word in words).values()) - 1)
        assert events[idx]["tsm_subop_bytes"] == "128,128,128,128"
        assert events[idx]["tsm_bank_penalties"] == ",".join(map(str, penalties))
    assert list(issued.values()) == [24]*8


def verify_bounds():
    # Last aligned packet of a nonzero view, in its second 4 KiB pipeline slot.
    start, end = 8192, 16384
    offset = 2048 + 16*64
    args = start, offset, end, 0, True, "second slot"
    offsets = fragment_offsets(*args)
    assert min(offsets)*2 >= 12288 and (max(offsets)+1)*2 == end
    try:
        fragment_offsets(start, offset, end-2, 0, True, "second slot")
    except ValueError as e:
        assert "touches [16382,16384)B" in str(e)
    else:
        raise AssertionError("last BF16 outside view silently accepted")
    for mode, offset, text in [("aiu_on", 8191, "base=16382B"), ("aiu_off", 4096, "bounds=[0,8192)")]:
        doc = json.loads(fixture(mode))
        ir = TIR(doc)
        ref = next(i for i in range(len(ir.nodes)) if ir.kind(i) == "tirx.Call" and
                   ir.call(i)[0] == "tl.tix_ldmatrix_swzl")
        _, args = ir.call(ref)
        _, ptr_args = ir.call(args[2])
        ptr_args[2] = len(ir.nodes)
        ir.nodes.append({"type": "ir.IntImm", "data": {"dtype": "int32", "value": offset}})
        try:
            build(doc)
        except ValueError as e:
            assert all(s in str(e) for s in ("block=0 warp=0", "tl.tix_ldmatrix_swzl IR#",
                                              "view_base=0B", f"offset={offset} BF16", text)), str(e)
        else:
            raise AssertionError("invalid fragment origin silently accepted")


def verify_fragment_replay(sim, tmp):
    # Same bytes, different bank service. Check the native timing path as well as the trace.
    def replay(stream):
        path = tmp / "fragment.tsv"
        subprocess.run([sim, "--timeline", str(path)], input=stream, text=True, capture_output=True, check=True)
        with path.open() as source:
            return next(csv.DictReader(source, delimiter="\t"))

    # V2 stored a contiguous tile and used the historical swizzle shortcut.
    old = replay("GTSIM_PPU15_DAG_V2 1 1 512 0\n"
                 "node 0 0 0 tsm_fragment_load bfloat16 0 0 0 1 256 0 0 0 swizzle=1\nend 1\n")
    results = []
    for strided in (False, True):
        offsets = tuple(lane*8 + slot if strided else (slot//2)*64 + lane*2 + slot%2
                        for lane in range(32) for slot in range(8))
        node = Node("tsm_fragment_load", 0, 0, tile=(0,0,1,256,0), fragment_offsets=offsets)
        results.append(replay(serialize((1,1,512), [node])))
    plain, conflict = results
    assert plain["tsm_bank_penalties"] == old["tsm_bank_penalties"] == "0,0,0,0"
    assert plain["end"] == old["end"]
    assert conflict["tsm_bank_penalties"] == "3,3,3,3" and int(conflict["end"]) > int(plain["end"])


def verify(mode, sim, tmp):
    raw = fixture(mode)
    device = tmp / "device.json"
    device.write_bytes(raw)
    launch, nodes = build(json.loads(raw))
    assert launch == (2, 4, 16384)
    counts = Counter(n.op for n in nodes)
    assert counts["mma"] == counts["tsm_fragment_load"] == 192
    assert counts["sync"] == 10 and counts["wait"] == counts["commit"] == 24
    assert counts["cast_bf16"] == counts["store"] == 128
    aiu = mode == "aiu_on"
    assert counts["aiu_load"] == (48 if aiu else 0)
    assert counts["vector_load"] == counts["shared_store"] == (0 if aiu else 96)
    # Both transfer routes touch exactly the same source and output elements.
    for b in range(2):
        for tensor, start, length in [(0, b*6144, 6144), (1, 0, 6144), (2, b*4096, 4096)]:
            offsets = []
            for n in nodes:
                if n.block == b and n.tensor == tensor and n.op in ("vector_load", "aiu_load", "store"):
                    offsets.extend(addresses(n))
            assert sorted(offsets) == list(range(start, start + length))

    result = subprocess.run([sys.executable, str(ROOT / "scripts/gtsim_tilelang.py"), str(device),
                             "--sim", sim, "--dag", str(tmp / "kernel.dag"),
                             "--timeline", str(tmp / "timeline.tsv")], capture_output=True, text=True)
    assert result.returncode == 0, (result.stderr, result.stdout)
    assert f"Finished: {len(nodes)}/{len(nodes)}" in result.stdout
    assert "Matrix instructions: 192, FLOP: 1572864" in result.stdout
    assert "Last output write transaction accepted by cache cycle:" in result.stdout
    with (tmp / "timeline.tsv").open() as source:
        events = list(csv.DictReader(source, delimiter="\t"))
    assert len(events) == len(nodes)
    for i, n in enumerate(nodes):
        issue = int(events[i]["issue"])
        assert events[i]["id"] == str(i) and 0 <= issue <= int(events[i]["end"])
        for kind, prev in n.deps:
            t = {"D": "end", "R": "operands_read", "A": "issue", "I": "issue_release"}[kind]
            assert 0 <= int(events[prev][t]) < issue, (n, events[prev])

    verify_fragments(nodes, events)

    if aiu:
        for block in range(2):
            for warp in range(4):
                def indices(op):
                    return [i for i,n in enumerate(nodes) if (n.block,n.warp,n.op) == (block,warp,op)]
                copies, waits = indices("aiu_load"), indices("wait")
                assert len(copies) == 6 and len(waits) == 3
                for batch, wait in enumerate(waits):
                    retired = {i for event, i in nodes[wait].deps if event == "D" and nodes[i].op == "aiu_load"}
                    assert retired == set(copies[2*batch:2*batch+2])
                assert nodes[copies[0]].detail["shared_byte"] == nodes[copies[4]].detail["shared_byte"]
                assert nodes[copies[0]].detail["shared_byte"] != nodes[copies[2]].detail["shared_byte"]
            # CTA-wide reuse must wait for the last reader, including other warps.
            reads = [i for i,n in enumerate(nodes) if n.block == block and n.op == "tsm_fragment_load"]
            copies = [i for i,n in enumerate(nodes) if n.block == block and n.op == "aiu_load"]
            assert min(int(events[i]["issue"]) for i in copies[16:]) >= max(
                int(events[i]["end"]) for i in reads[:32])
    return raw


def verify_pointwise(sim, tmp):
    for name, size, dtype, inputs in (
        ("copy_bf16", 256, "bfloat16", 1), ("copy_fp16", 256, "float16", 1),
        ("copy_2d", 128, "float32", 1), ("add_fp32", 256, "float32", 2),
        ("tail_add_fp32", 273, "float32", 2),
    ):
        doc = json.loads(fixture(name))
        launch, nodes = build(doc)
        assert launch[2] == 0 and all(n.dtype == dtype for n in nodes)
        assert {n.op for n in nodes} == ({"vector_load", "store", "add"} if inputs == 2
                                         else {"vector_load", "store"})
        # The compiler placed the output first, with input tensor IDs starting at one.
        for t in range(1 + inputs):
            op = "store" if t == 0 else "vector_load"
            visits = [i for n in nodes if n.op == op and n.tensor == t for i in addresses(n)]
            assert sorted(visits) == list(range(size))
        for n in nodes:
            deps = [nodes[i] for event, i in n.deps if event == "D"]
            if n.op == "add":
                assert sorted(p.tensor for p in deps if p.op == "vector_load") == [1, 2]
            if n.op == "store":
                assert any(p.op == ("add" if inputs == 2 else "vector_load") for p in deps)
        if name == "copy_2d":
            assert launch == (4, 1, 0)
            assert nodes[0].lanes == tuple(row * 16 + col for row in range(4) for col in range(8))
        if name == "tail_add_fp32":
            tail = [n for n in nodes if n.block == 2 and n.op == "store"]
            assert len(tail) == 1 and tail[0].lanes == tuple(range(256, 273))
            assert tail[0].detail["active_mask"] == "0x1ffff"
            assert sum(n.tile[3] for n in nodes if n.op == "add") == 273
        dag = tmp / "pointwise.dag"
        fixture_path = ROOT / "tests/data/tilelang" / (name + ".json.gz")
        result = subprocess.run([sys.executable, str(ROOT / "scripts/gtsim_tilelang.py"), str(fixture_path),
                                 "--sim", sim, "--dag", str(dag), "--register-bytes-per-block", "512"],
                                capture_output=True, text=True, check=True)
        byte_count = size * (inputs + 1) * (4 if dtype == "float32" else 2)
        assert f"vector elements: {size if inputs == 2 else 0}, logical transfer bytes: {byte_count}" in result.stdout
        assert "Modeled register bytes/block: 512" in result.stdout
        assert f"Finished: {len(nodes)}/{len(nodes)}" in result.stdout
        assert dag.read_text().startswith("GTSIM_PPU15_DAG_V3 ")
    fused_path = ROOT / "tests/data/tilelang/fused_cast.json.gz"
    _, nodes = build(json.loads(fixture("fused_cast")))
    counts = Counter(n.op for n in nodes)
    assert counts == {"vector_load": 8, "add": 4, "sub": 4, "mul": 4, "cast": 4, "store": 4}
    for n in nodes:
        ready = {nodes[i].op for event, i in n.deps if event == "D"}
        if n.op == "mul":
            assert {"add", "sub"} <= ready
        if n.op == "cast":
            assert "mul" in ready and n.dtype == "float32" and n.detail["to"] == "float16"
        if n.op == "store":
            assert "cast" in ready and n.dtype == "float16"
    fused = subprocess.run([sys.executable, str(ROOT / "scripts/gtsim_tilelang.py"), str(fused_path),
                            "--sim", sim], capture_output=True, text=True, check=True)
    assert "logical transfer bytes: 2560" in fused.stdout and "Finished: 28/28" in fused.stdout
    invalid = json.loads(fixture("add_fp32"))
    store = next(n["data"] for n in invalid["nodes"] if n["type"] == "tirx.BufferStore")
    invalid["nodes"][store["value"]]["type"] = "tirx.Div"
    try:
        build(invalid)
    except ValueError as error:
        assert "unsupported value expression tirx.Div" in str(error)
    else:
        raise AssertionError("unmodeled arithmetic silently accepted")
    # The old stream encodes BF16 memory implicitly and has no register-budget field.
    replay = "GTSIM_PPU15_DAG_V1 1 1 0\nnode 0 0 0 store 2 0 0 1 32 0 0 0 -\nend 1\n"
    output = subprocess.run([sim], input=replay, capture_output=True, text=True, check=True)
    assert "logical transfer bytes: 64" in output.stdout and "Finished: 1/1" in output.stdout


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        if sys.argv[2:] == ["pointwise"]:
            verify_pointwise(sys.argv[1], Path(folder))
            sys.exit(0)
        verify_bounds()
        verify_fragment_replay(sys.argv[1], Path(folder))
        for mode in ("aiu_on", "aiu_off"):
            raw = verify(mode, sys.argv[1], Path(folder))
        invalid = raw.replace(b'tirx.ptx_mma"', b'tirx.unmodeled_mma"')
        try:
            build(json.loads(invalid))
        except ValueError as e:
            assert "unsupported intrinsic" in str(e)
        else:
            raise AssertionError("unknown MMA silently accepted")
