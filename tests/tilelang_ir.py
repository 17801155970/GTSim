"""End-to-end checks on serialized PPU device modules."""
from collections import Counter
import csv
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_tilelang import Node, TIR, build, fragment_offsets, record_simulation, serialize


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
    args = start, offset, (start, end), 0, True, "second slot"
    offsets = fragment_offsets(*args)
    assert min(offsets)*2 >= 12288 and (max(offsets)+1)*2 == end
    try:
        fragment_offsets(start, offset, (start, end-2), 0, True, "second slot")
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


class FragmentSite:
    """Edit the first A ldmatrix in the actual AIU-off device module."""
    def __init__(self, mode="aiu_off", op="tl.tix_ldmatrix_swzl"):
        self.doc = json.loads(fixture(mode))
        self.ir = ir = TIR(self.doc)
        self.site = next(i for i,n in enumerate(ir.nodes) if n["type"] == "tirx.Evaluate" and
                         ir.call(n["data"]["value"])[0] == op)
        _, args = ir.call(ir.data(self.site)["value"])
        _, self.ptr_args = ir.call(args[2 if op == "tl.tix_ldmatrix_swzl" else 0])
        self.ptr = self.ptr_args[1]

    def node(self, kind, data):
        self.ir.nodes.append({"type": kind, "data": data})
        return len(self.ir.nodes) - 1

    def integer(self, value):
        return self.node("ir.IntImm", {"dtype": "int32", "value": value})

    def surround(self, before, after=()):
        original = self.node("tirx.Evaluate", self.ir.data(self.site))
        seq = self.node("ffi.Array", [*before, original, *after])
        self.ir.nodes[self.site] = {"type": "tirx.SeqStmt", "data": {"seq": seq}}

    def bind_alias(self, byte_offset):
        ir = self.ir
        template = next(n["data"] for n in ir.nodes if n["type"] == "tirx.Bind" and n["data"]["var"] == self.ptr)
        name = self.node("ffi.String", f"test_alias_{len(ir.nodes)}")
        alias = self.node("tirx.Var", {**ir.data(self.ptr), "name":name})
        args = self.node("ffi.Array", [self.ptr_args[1], self.integer(byte_offset)])
        value = self.node("tirx.Call", {**ir.data(template["value"]), "args": args})
        self.ptr_args[1] = alias
        return self.node("tirx.Bind", {"var": alias, "value": value})

    def lane_zero_store(self, element):
        ir = self.ir
        buf = next((i for i,n in enumerate(ir.nodes) if n["type"] == "tirx.Buffer" and n["data"]["data"] == self.ptr), None)
        if buf is None:
            template = next(n["data"] for n in ir.nodes if n["type"] == "tirx.Buffer" and n["data"]["dtype"] == "bfloat16")
            shape = self.node("ffi.Array", [self.integer(12288)])
            buf = self.node("tirx.Buffer", {**template, "data":self.ptr, "shape":shape})
        tx = next(n["data"]["var"] for n in ir.nodes if n["type"] == "tirx.IterVar" and
                  ir.data(n["data"]["thread_tag"]) == "threadIdx.x")
        store = self.node("tirx.BufferStore", {"buffer": buf, "predicate": 0,
                          "indices": self.node("ffi.Array", [self.integer(element)]),
                          "value": self.node("ir.FloatImm", {"dtype": "bfloat16", "value": 1.0})})
        guard = self.node("tirx.EQ", {"a": tx, "b": self.integer(0)})
        return self.node("tirx.IfThenElse", {"condition": guard, "then_case": store, "else_case": 0})


def verify_alias_bounds():
    for element in (3584, 4096):
        reference = None
        for chain in ((), (0,), (64,), (2, 62), (65, -1)):
            site = FragmentSite()
            site.surround([site.bind_alias(n) for n in chain])
            base = sum(chain)
            site.ptr_args[2] = site.integer(element - base//2)
            if element == 4096:
                try:
                    build(site.doc)
                except ValueError as exc:
                    assert "bounds=[0,8192)" in str(exc) and "base=8192B" in str(exc), str(exc)
                else:
                    raise AssertionError("fragment crossed parent view end")
            else:
                _, nodes = build(site.doc)
                offsets = next(n.fragment_offsets for n in nodes if n.op == "tsm_fragment_load")
                assert 2 * (max(offsets) + 1) == 8192
                if reference is None:
                    reference = offsets
                assert offsets == reference


def verify_bound_fragment_offset():
    reference = serialize(*build(FragmentSite().doc))
    for depth in (1, 2):
        site = FragmentSite()
        value = site.ptr_args[2]
        bindings = []
        for layer in range(depth):
            name = site.node("ffi.String", f"uniform_offset_{layer}")
            var = site.node("tirx.Var", {"name": name, "dtype": "int32"})
            bindings.append(site.node("tirx.Bind", {"var": var, "value": value}))
            value = var
        site.ptr_args[2] = value
        site.surround(bindings)
        assert serialize(*build(site.doc)) == reference


def verify_global_view_bounds():
    def append(ir, kind, data):
        ir.nodes.append({"type": kind, "data": data})
        return len(ir.nodes) - 1

    def small_view(ir, template, pointer):
        extent = append(ir, "ir.IntImm", {"dtype": "int32", "value": 16})
        shape = append(ir, "ffi.Array", [extent])
        return append(ir, "tirx.Buffer", {**template, "data": pointer, "shape": shape})

    name = "copy_fp16"
    reference = serialize(*build(json.loads(fixture(name))))
    for small_first in (True, False):
        doc = json.loads(fixture(name))
        ir = TIR(doc)
        original = next(i for i, n in enumerate(ir.nodes) if n["type"] == "tirx.DeclBuffer" and
                        ir.data(n["data"]["buffer"])["data"] in ir.readonly)
        stmt = ir.data(original)
        buffer = ir.data(stmt["buffer"])
        large = append(ir, "tirx.DeclBuffer", stmt)
        small_buffer = small_view(ir, buffer, buffer["data"])
        small = append(ir, "tirx.DeclBuffer", {"buffer": small_buffer})
        seq = append(ir, "ffi.Array", [small, large] if small_first else [large, small])
        ir.nodes[original] = {"type": "tirx.SeqStmt", "data": {"seq": seq}}
        assert serialize(*build(doc)) == reference
    original_shape = buffer["shape"]
    buffer["shape"] = ir.data(small_buffer)["shape"]
    try:
        build(doc)
    except ValueError as error:
        assert "vector outside buffer" in str(error)
    else:
        raise AssertionError("access outside its global view accepted")
    buffer["shape"] = original_shape
    ir.nodes[small]["type"] = "tirx.AllocBuffer"
    try:
        build(doc)
    except ValueError as error:
        assert "outside global allocation" in str(error)
    else:
        raise AssertionError("access outside known global allocation accepted")

    site = FragmentSite("aiu_on", "tl.ppu_aiu_load")
    ir = site.ir
    reference = serialize(*build(site.doc))
    _, args = ir.call(ir.data(site.site)["value"])
    template = next(n["data"] for n in ir.nodes if n["type"] == "tirx.Buffer" and
                    n["data"]["data"] in ir.tensors)
    buf = small_view(ir, template, args[1])
    decl = site.node("tirx.DeclBuffer", {"buffer": buf})
    site.surround([decl])
    assert serialize(*build(site.doc)) == reference
    ir.nodes[decl]["type"] = "tirx.AllocBuffer"
    try:
        build(site.doc)
    except ValueError as error:
        assert "outside global allocation" in str(error)
    else:
        raise AssertionError("AIU rectangle outside known global allocation accepted")


def relocate_shared(mode, padding, chain, shrink=0, bind_each=True):
    """Translate both GEMM panels, optionally factoring their addresses through raw byte aliases."""
    doc = json.loads(fixture(mode))
    ir = TIR(doc)
    def append(kind, data):
        ir.nodes.append({"type": kind, "data": data})
        return len(ir.nodes) - 1
    def integer(value):
        return append("ir.IntImm", {"dtype":"int32", "value":value})
    seq = next(ir.data(n["data"]["seq"]) for n in ir.nodes if n["type"] == "tirx.SeqStmt"
               and any(ir.kind(s) == "tirx.Bind" for s in ir.data(n["data"]["seq"])))
    binds = [s for s in seq if ir.kind(s) == "tirx.Bind"]
    first = ir.data(binds[0])["value"]
    root, _ = ir.call(first)[1]
    buf = next(n["data"] for n in ir.nodes if n["type"] == "tirx.Buffer" and n["data"]["data"] == root)
    ir.data(buf["shape"])[0] = integer(ir.shared + padding - shrink)
    fn = next(n["data"] for n in ir.nodes if n["type"] == "tirx.PrimFunc")
    attrs = ir.mapping(ir.data(fn["attrs"])["__dict__"])
    ir.data(attrs["dyn_shared_memory_buf"])["value"] = ir.shared + padding
    parent = root
    for byte in chain:
        if byte is not None:
            args = append("ffi.Array", [parent, integer(byte)])
            parent = append("tirx.Call", {**ir.data(first), "args":args})
        if bind_each:
            alias = append("tirx.Var", dict(ir.data(root)))
            seq.insert(seq.index(binds[0]), append("tirx.Bind", {"var":alias, "value":parent}))
            parent = alias
    for bind in binds:
        _, args = ir.call(ir.data(bind)["value"])
        args[1] = integer(ir.scalar(args[1], {}) + padding - sum(b for b in chain if b is not None))
        args[0] = parent
    return doc


def verify_pointer_equivalence():
    for mode in ("aiu_on", "aiu_off"):
        _, original = build(json.loads(fixture(mode)))
        for padding, chain, bound in [(128, (), True), (128, (0,None), True), (384, (5,258,-7), True),
                                      (384, (5,258,-7), False), (128, (129,), True)]:
            launch, moved = build(relocate_shared(mode, padding, chain, bind_each=bound))
            assert launch[2] == 16384 + padding and len(original) == len(moved)
            for a,b in zip(original,moved):
                assert (a.op,a.deps) == (b.op,b.deps)
                if a.op == "tsm_fragment_load":
                    assert b.fragment_offsets == tuple(i + padding//2 for i in a.fragment_offsets)
                elif a.op == "aiu_load":
                    assert b.detail["shared_byte"] == a.detail["shared_byte"] + padding
                elif a.op == "shared_store":
                    assert b.lanes == tuple(i + padding//2 for i in a.lanes)
        try:
            build(relocate_shared(mode, 128, (0,), shrink=2))
        except ValueError as e:
            assert "bounds=" in str(e) and "16510)" in str(e), str(e)
        else:
            raise AssertionError("access past the backing allocation accepted")
    try:
        build(relocate_shared("aiu_off", 64, (0,)))
    except ValueError as e:
        assert "B_shared at 8256B requires 128B alignment" in str(e)
    else:
        raise AssertionError("violation of compiler's swizzle alignment accepted")


def verify_operand_contracts(sim, tmp):
    site = FragmentSite()
    call = site.ir.data(site.site)["value"]
    _, args = site.ir.call(call)
    _, dst = site.ir.call(args[3])
    dst[2] = site.integer(9)
    try:
        build(site.doc)
    except ValueError as e:
        assert "local operand outside allocation" in str(e) and "32B" in str(e)
    else:
        raise AssertionError("fragment wrote past the local allocation")

    site = FragmentSite("aiu_on", "tl.ppu_aiu_load")
    ir = site.ir
    fn = next(n["data"] for n in ir.nodes if n["type"] == "tirx.PrimFunc")
    attrs = ir.mapping(ir.data(fn["attrs"])["__dict__"])
    ir.data(attrs["tl.readonly_param_indices"]).pop(0)
    site.ptr = ir.params[0]
    site.surround([site.lane_zero_store(64), site.lane_zero_store(0)], [site.lane_zero_store(0)])
    launch, nodes = build(site.doc)
    first = next(i for i,n in enumerate(nodes) if n.op == "aiu_load")
    stores = [i for i,n in enumerate(nodes) if n.op == "store" and n.detail.get("active_mask") == "0x1"]
    disjoint, before, after = stores[:3]
    assert ("D", disjoint) not in nodes[first].deps
    assert ("D", before) in nodes[first].deps and ("R", first) in nodes[after].deps
    path = tmp / "aiu-dependencies.tsv"
    result = subprocess.run([sim, "--timeline", str(path)], input=serialize(launch, nodes),
                            text=True, capture_output=True, check=True)
    assert f"Finished: {len(nodes)}/{len(nodes)}" in result.stdout
    with path.open() as source:
        events = list(csv.DictReader(source, delimiter="\t"))
    aiu = events[first]
    assert int(events[before]["end"]) < int(aiu["issue"]) < int(aiu["operands_read"]) < int(aiu["end"])
    assert int(events[after]["issue"]) > int(aiu["operands_read"])

    def replay(nodes, shared=0):
        return subprocess.run([sim], input=serialize((1,1,shared), nodes), text=True, capture_output=True)
    read = Node("vector_load",0,0,tile=(0,0,1,1,0),lanes=(2**31,))
    result = replay([read])
    assert result.returncode == 0 and "logical transfer bytes: 2" in result.stdout
    read.lanes = (2**63 - 1,)
    assert "outside representable byte range" in replay([read]).stderr
    copy = Node("aiu_load",0,0,tile=(0,0,1,64,64),copy_destination_byte=32)
    assert replay([copy], 160).returncode == 0
    assert "outside block TSM" in replay([copy], 159).stderr
    cast = Node("cast",0,0,dtype="float32")
    assert "work descriptor" in replay([cast]).stderr
    cast.result_dtype = "float16"
    assert replay([cast]).returncode == 0
    cast.op = "cast_bf16"
    assert "unsupported conversion result type" in replay([cast]).stderr
    mma = Node("mma",0,0,dtype="float32",matrix_shape=(16,16,16))
    assert "tile disagrees" in replay([mma]).stderr
    mma.tile = (0,0,16,16,0)
    assert "8192" in replay([mma]).stdout
    assert "Total cycles: 0" in replay([]).stdout


def verify_static_control():
    doc = json.loads(fixture("copy_fp16"))
    ir = TIR(doc)
    def add(kind, **data):
        ir.nodes.append({"type":kind, "data":data})
        return len(ir.nodes) - 1
    def integer(value, dtype="uint32"):
        return add("ir.IntImm", dtype=dtype, value=value)
    eq = add("tirx.Add", dtype="uint32", a=integer(2**32-1), b=integer(1))
    assert ir.scalar(eq,{}) == 0
    assert ir.scalar(add("tirx.Cast", dtype="int8", value=integer(255)),{}) == -1
    idx = next(i for i,n in enumerate(ir.nodes) if n["type"] == "tirx.BufferStore")
    store = add("tirx.BufferStore", **ir.data(idx))
    ramp = ir.data(ir.data(ir.data(store)["indices"])[0], "tirx.Ramp")
    original = ramp["base"]
    name = next(n["data"]["name"] for n in ir.nodes if n["type"] == "tirx.Var")
    var = add("tirx.Var", dtype="int32", name=name)
    ramp["base"] = var
    expr = add("tirx.Add", dtype="int32", a=original, b=add("tirx.Cast", dtype="int32", value=eq))
    seq = [add("tirx.Bind", var=var, value=expr), store]
    array = add("ffi.Array")
    ir.nodes[array]["data"] = seq
    ir.nodes[idx] = {"type":"tirx.SeqStmt", "data":{"seq":array}}
    _, nodes = build(doc)
    indices = [j for n in nodes if n.op == "store" for j in addresses(n)]
    assert sorted(indices) == list(range(256))
    guard = add("tirx.IfThenElse", condition=integer(0,"bool"), then_case=store, else_case=0)
    seq[-1] = guard
    assert build(doc)[1] == []

    doc = json.loads(fixture("tail_add_fp32"))
    ir = TIR(doc)
    for node in list(ir.nodes):
        if node["type"] == "tirx.Buffer" and node["data"]["data"] in ir.params:
            buf = node["data"]
            offset = integer(5)
            stride = integer(3)
            ir.nodes.append({"type":"ffi.Array", "data":[stride]})
            buf["strides"] = len(ir.nodes) - 1
            buf["elem_offset"] = offset
    _, nodes = build(doc)
    for op, count in [("vector_load",2), ("store",1)]:
        visits = Counter(i for n in nodes if n.op == op for i in addresses(n))
        assert visits == Counter({5+3*i:count for i in range(273)})


def verify_shared_hazards(sim, tmp):
    site = FragmentSite()
    hit, miss = site.lane_zero_store(0), site.lane_zero_store(2047)
    site.surround([miss, hit], [hit, miss])
    launch, nodes = build(site.doc)
    frag = next(i for i,n in enumerate(nodes) if n.op == "tsm_fragment_load")
    writes = [i for i,n in enumerate(nodes) if n.op == "shared_store" and n.block == n.warp == 0
              and n.detail.get("active_mask") == "0x1"]
    miss_before, hit_before, hit_after, miss_after = writes[:4]
    assert ("D", hit_before) in nodes[frag].deps and ("D", miss_before) not in nodes[frag].deps
    assert ("D", frag) in nodes[hit_after].deps and ("D", frag) not in nodes[miss_after].deps
    path = tmp / "hazards.tsv"
    subprocess.run([sim, "--timeline", str(path)], input=serialize(launch, nodes),
                   text=True, capture_output=True, check=True)
    with path.open() as source:
        events = list(csv.DictReader(source, delimiter="\t"))
    for prev, succ in ((hit_before, frag), (frag, hit_after)):
        assert int(events[succ]["issue"]) > int(events[prev]["end"])


def verify_fragment_replay(sim, tmp):
    # Same bytes, different bank service. Check the native timing path as well as the trace.
    def replay(stream, env=None):
        path = tmp / "fragment.tsv"
        subprocess.run([sim, "--timeline", str(path)], input=stream, env=env, text=True, capture_output=True, check=True)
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
    vec = Node("shared_load", 0, 0, tile=(0,0,1,256,0), lanes=tuple(range(0,256,8)))
    profile = tmp / "configs" / "ppu15" / "device.cfg"
    profile.parent.mkdir(parents=True)
    default = (ROOT / "configs/ppu15/device.cfg").read_text()
    env = {**os.environ, "GTSIM_CONFIG_DIR": str(profile.parent.parent)}
    for width, sizes, penalties, release in [(4,"128,128,128,128","3,3,3,3","4"), (8,"256,256","2,2","2")]:
        profile.write_text(default.replace("tsm_read_bytes_per_lane=4", f"tsm_read_bytes_per_lane={width}"))
        for read in (node, vec):
            ev = replay(serialize((1,1,512), [read]), env)
            assert (ev["tsm_subop_bytes"], ev["tsm_bank_penalties"], ev["issue_release"]) == (sizes, penalties, release), ev
    # Compare single- and two-beat reads to a one-cycle reference on the same pipeline.
    small = Node("shared_load", 0, 0, tile=(0,0,1,64,0), lanes=tuple(range(0,64,4)))
    ref = replay(serialize((1,1,512), [small]), env)
    assert (ref["tsm_subop_bytes"], ref["tsm_bank_penalties"]) == ("128","0")
    overhead = int(ref["end"]) - int(ref["issue"]) - 1
    for bandwidth in (64, 96, 128, 256):
        profile.write_text(default.replace("tsm_read_bytes_per_lane=4", "tsm_read_bytes_per_lane=8")
                           .replace("shared_bytes_per_cycle=128", f"shared_bytes_per_cycle={bandwidth}"))
        bus_cycles = (256 + bandwidth - 1) // bandwidth
        for stride, depth in [(4,2), (8,4), (0,1)]:
            lanes = tuple(i * stride for i in range(32))
            for op, width in [("shared_load",4), ("shared_load",8), ("tsm_fragment_load",8)]:
                frag = op == "tsm_fragment_load"
                offsets = tuple(i+j for i in lanes for j in range(width))
                read = Node(op, 0, 0, tile=(0,0,1,32*width,0), lanes=() if frag else lanes,
                            fragment_offsets=offsets if frag else ())
                trace = replay(serialize((1,1,512), [read]), env)
                beats = width // 4
                assert trace["tsm_bank_penalties"].split(",") == [str(max(0,depth-bus_cycles))]*beats
                assert trace["tsm_subop_bytes"].split(",") == ["256"]*beats
                assert int(trace["issue_release"]) == int(trace["issue"]) + beats - 1
                assert int(trace["end"]) - int(trace["issue"]) == overhead + beats * max(depth,bus_cycles)
    # Three active lanes, five BF16 per lane, a short final beat.
    vec = Node("shared_load", 0, 0, tile=(0,0,1,15,0), lanes=(0,64,128))
    tail = replay(serialize((1,1,512), [vec]))
    assert tail["tsm_subop_bytes"] == "12,12,6" and tail["tsm_bank_penalties"] == "2,2,2"
    profile.write_text(default.replace("tsm_read_bytes_per_lane=4", "tsm_read_bytes_per_lane=2"))
    vec = Node("shared_load", 0, 0, tile=(0,0,1,2,0), lanes=(0,32), dtype="float32")
    split = replay(serialize((1,1,512), [vec]), env)
    assert split["tsm_subop_bytes"] == "4,4" and split["tsm_bank_penalties"] == "1,1"
    for op in ("shared_load","shared_store","tsm_fragment_load"):
        reads = ([Node(op,0,0, tile=(0,0,1,256,0), fragment_offsets=tuple(reversed(range(256))))]
                 if op == "tsm_fragment_load" else
                 [Node(op,0,0, tile=(0,0,1,4,0), lanes=(254,0)),
                  Node(op,0,0, tile=(14,12,2,4,16))])
        for read in reads:
            replay(serialize((1,1,512), [read]))
            rejected = subprocess.run([sim], input=serialize((1,1,511), [read]), text=True, capture_output=True)
            assert rejected.returncode and "outside block TSM at node 0" in rejected.stderr
    profile.write_text(default + "\ntsm_write_bytes_per_lane=4\ncopy_coalescing=command\n")
    for stride, penalty in [(1,"0"), (32,"31")]:
        scatter = Node("shared_store",0,0,dtype="float32",tile=(0,0,1,32,0),
                       lanes=tuple(i*stride for i in range(32)))
        row = replay(serialize((1,1,4096), [scatter]), env)
        assert row["tsm_subop_bytes"] == "128" and row["tsm_bank_penalties"] == penalty
    for start in (0,1):
        copy = Node("aiu_load",0,0,tile=(0,start,1,66,128),copy_destination_byte=0)
        stream = serialize((1,1,256), [copy])
        row = replay(stream, env)
        assert row["batches_or_copy_transactions"] == "2"
        old = replay(stream)
        assert old["batches_or_copy_transactions"] == str(2+start)


def verify_global_cache_fills(sim):
    def replay(*ops):
        nodes = [Node(op, 0, 0, dtype="float32", tile=(0, 0, 1, width, width))
                 for op, width in ops]
        for i, node in enumerate(nodes[1:]):
            node.deps.add(("D", i))
        result = subprocess.run([sim], input=serialize((1, 1, 0), nodes, 1024),
                                text=True, capture_output=True, check=True)
        report = {}
        record_simulation(report, result.stdout)
        return [report["cache"][level] for level in ("KVD cache 0", "Local cache 0", "Device cache")]

    cold = replay(("vector_load", 4))
    assert [level["downstream_read"] for level in cold] == [16, 16, 16]

    read_after_write = replay(("store", 4), ("vector_load", 4))
    assert [level["downstream_read"] for level in read_after_write] == [16, 16, 0]
    assert [level["downstream_completed_write"] for level in read_after_write] == [16, 16, 0]

    partial = replay(("vector_load", 4), ("vector_load", 8))
    assert [level["downstream_read"] for level in partial] == [32, 32, 32]
    assert [level["read_request_bytes"] for level in partial] == [48, 32, 32]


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
                             "--timeline", str(tmp / "timeline.tsv"), "--report", str(tmp / "report.json")],
                            capture_output=True, text=True)
    assert result.returncode == 0, (result.stderr, result.stdout)
    assert f"Finished: {len(nodes)}/{len(nodes)}" in result.stdout
    assert "Matrix instructions: 192, FLOP: 1572864" in result.stdout
    assert "Last output write transaction accepted by cache cycle:" in result.stdout
    report = json.loads((tmp / "report.json").read_text())
    assert report["block_placement"] == "dynamic"
    assert report["shared_requests_per_cycle"] == 1
    for cache in report["cache_flow"].values():
        for resource in ("inflight", "writeback_bytes"):
            assert 0 <= cache[resource]["current"] <= cache[resource]["peak"] <= cache[resource]["limit"]
    load_op = "ppu15.aiu_load" if aiu else "ppu15.vector_load"
    assert report["global_source_request_bytes"] == {load_op: {"0": 24576, "1": 24576},
                                                      "ppu15.store": {"2": 16384}}
    tsm_store_bytes = sum(n.tile[2] * n.tile[3] * 2 for n in nodes if n.op == "shared_store")
    assert tsm_store_bytes == (0 if aiu else 49152)
    kvd = [cache for name, cache in report["cache"].items() if name.startswith("KVD cache ")]
    assert len(kvd) == 39 and report["cache_initial_state"] == "cold"
    assert sum(cache["read_request_bytes"] for cache in kvd) == (0 if aiu else 49152)
    assert sum(cache["downstream_completed_write"] for cache in kvd) == 16384
    llc = report["cache"]["Device cache"]
    assert llc["downstream_demand_read"] == 36864
    assert llc["downstream_write_allocate_read"] == 0
    assert llc["downstream_read"] == 36864 and llc["downstream_write"] == 0
    assert llc["downstream_writeback"] == llc["downstream_completed_writeback"] == 0
    assert llc["last_downstream_writeback_cycle"] is None
    assert sum(cache["downstream_completed_write"] for name, cache in report["cache"].items()
               if name.startswith("Local cache ")) == 16384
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
        expected_version = 5 if name == "tail_add_fp32" else 7
        assert dag.read_text().startswith(f"GTSIM_PPU15_DAG_V{expected_version} ")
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
    invalid["nodes"][store["value"]]["type"] = "tirx.Pow"
    try:
        build(invalid)
    except ValueError as error:
        assert "unsupported value expression tirx.Pow" in str(error)
    else:
        raise AssertionError("unmodeled arithmetic silently accepted")
    # The old stream encodes BF16 memory implicitly and has no register-budget field.
    replay = "GTSIM_PPU15_DAG_V1 1 1 0\nnode 0 0 0 store 2 0 0 1 32 0 0 0 -\nend 1\n"
    output = subprocess.run([sim], input=replay, capture_output=True, text=True, check=True)
    assert "logical transfer bytes: 64" in output.stdout and "Finished: 1/1" in output.stdout


def verify_softmax(sim, tmp):
    for threads in (32, 128):
        mode = f"softmax{threads}"
        file = ROOT / "tests/data/tilelang" / (mode + ".json.gz")
        launch, nodes = build(json.loads(fixture(mode)))
        warp_count = threads // 32
        assert launch == (1, warp_count, 0 if threads == 32 else 512)
        expected_rounds = [16, 8, 4, 2, 1]
        for w in range(warp_count):
            warp = [(i, n) for i, n in enumerate(nodes) if n.warp == w]
            for reducer in ("max", "sum"):
                shuffles = [n for _, n in warp if n.op == "shuffle_xor" and n.detail["reducer"] == reducer]
                assert [n.detail["xor"] for n in shuffles] == expected_rounds
                merges = [(i, n) for i, n in warp if n.op == ("add" if reducer == "sum" else "max")
                          and n.detail.get("reducer") == reducer]
                assert [n.detail["xor"] for _, n in merges] == ([64, 32] if threads == 128 else []) + expected_rounds
                for i, n in merges:
                    exchange, = [nodes[p] for event, p in n.deps if event == "D" and
                                 nodes[p].op in ("shuffle_xor", "shared_load")]
                    assert exchange.detail["xor"] == n.detail["xor"]
                consumer = "exp2" if reducer == "max" else "div"
                found = [i for i, n in warp if n.op == consumer]
                assert len(found) == 1
                pending = found[:]
                ancestors = set()
                while pending:
                    for event, p in nodes[pending.pop()].deps:
                        if event == "D" and p not in ancestors:
                            ancestors.add(p)
                            pending.append(p)
                assert merges[-1][0] in ancestors
        for op in ("vector_load", "store"):
            visits = [i for n in nodes if n.op == op for i in addresses(n)]
            assert sorted(visits) == list(range(threads))
        if threads == 32:
            assert not any(n.op in ("shared_load", "shared_store", "sync") for n in nodes)
        else:
            for reducer in ("max", "sum"):
                for distance in (64, 32):
                    def stage(op):
                        return [(i, n) for i, n in enumerate(nodes) if n.op == op
                                and n.detail.get("reducer") == reducer and n.detail["xor"] == distance]
                    stores = stage("shared_store")
                    loads = stage("shared_load")
                    assert len(stores) == len(loads) == 4
                    _, barrier = stage("sync")[0]
                    after, write_barrier = stage("sync")[1]
                    assert barrier.detail["phase"] == "before_store" and write_barrier.detail["phase"] == "before_load"
                    assert {("D", i) for i, _ in stores} <= write_barrier.deps
                    for _, load in loads:
                        partner = stores[load.warp ^ (distance // 32)][1]
                        assert load.lanes == partner.lanes and ("D", after) in load.deps
        timeline = tmp / f"{mode}.tsv"
        dag = tmp / f"{mode}.dag"
        result = subprocess.run([sys.executable, str(ROOT / "scripts/gtsim_tilelang.py"), str(file),
                                 "--sim", sim, "--dag", str(dag), "--timeline", str(timeline)],
                                capture_output=True, text=True, check=True)
        assert f"Finished: {len(nodes)}/{len(nodes)}" in result.stdout
        replay = subprocess.run([sim], input=dag.read_text(), capture_output=True, text=True, check=True)
        assert replay.stdout == result.stdout[result.stdout.index("Modeled register bytes/block:"):]
        with timeline.open() as source:
            trace = list(csv.DictReader(source, delimiter="\t"))
        assert len(trace) == len(nodes)
        for i,n in enumerate(nodes):
            assert int(trace[i]["end"]) >= int(trace[i]["issue"]) >= 0
            for event, p in n.deps:
                field = {"A": "issue", "I": "issue_release", "D": "end", "R": "operands_read"}[event]
                assert 0 <= int(trace[p][field]) < int(trace[i]["issue"]), (trace[p], trace[i])

    invalid = fixture("softmax128").replace(b"128, 1, 0>::run", b"96, 1, 0>::run")
    try:
        build(json.loads(invalid))
    except ValueError as error:
        assert "invalid AllReduce span or stride" in str(error)
    else:
        raise AssertionError("non-butterfly AllReduce span silently accepted")


def verify_component_rates(sim, tmp):
    path = tmp / "component.tsv"
    profile = tmp / "ppu15" / "device.cfg"
    profile.parent.mkdir()
    config = (ROOT / "configs/ppu15/device.cfg").read_text()

    def replay(nodes, warps=2, legacy_settings=""):
        profile.write_text(config + legacy_settings)
        subprocess.run([sim, "--timeline", str(path)], input=serialize((1, warps, 0), nodes),
                       env={**os.environ, "GTSIM_CONFIG_DIR": str(tmp)},
                       text=True, capture_output=True, check=True)
        with path.open() as stream:
            return list(csv.DictReader(stream, delimiter="\t"))

    def work(op, warp, count=32):
        return Node(op, 0, warp, tile=(0, 0, 1, count, 0), dtype="float32")

    exp = [work("exp2", i % 2) for i in range(64)]
    trace = replay(exp)
    assert trace == replay(exp, legacy_settings="\nschedulers_per_cu=2\nscheduling_policy=rr\n")
    assert sorted(int(row["end"]) for row in trace) == list(range(7, 134, 2))

    chain = [work("exp2", i % 2) for i in range(4)]
    for i, node in enumerate(chain[1:]):
        node.deps.add(("D", i))
    trace = replay(chain)
    assert [int(row["issue"]) for row in trace] == [1, 8, 15, 22]
    assert all(int(row["end"]) - int(row["issue"]) == 6 for row in trace)

    mixed = replay([work("add", i % 2) for i in range(5)] + [work("exp2", 0)])
    assert sorted(int(row["issue"]) for row in mixed[:-1]) == [1, 1, 1, 1, 2]
    assert sorted(int(row["end"]) for row in mixed[:-1]) == [6, 6, 6, 6, 7]
    assert (int(mixed[-1]["issue"]), int(mixed[-1]["end"])) == (1, 7)
    single = replay([work("add", 0, 1024)])
    split = replay([work("add", i % 2) for i in range(32)])
    assert max(int(row["end"]) for row in single) == max(int(row["end"]) for row in split) == 13


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        if sys.argv[2:] == ["pointwise"]:
            verify_pointwise(sys.argv[1], Path(folder))
            sys.exit(0)
        if sys.argv[2:] == ["softmax"]:
            verify_softmax(sys.argv[1], Path(folder))
            verify_component_rates(sys.argv[1], Path(folder))
            sys.exit(0)
        verify_bounds()
        verify_alias_bounds()
        verify_bound_fragment_offset()
        verify_global_view_bounds()
        verify_pointer_equivalence()
        verify_operand_contracts(sys.argv[1], Path(folder))
        verify_static_control()
        verify_shared_hazards(sys.argv[1], Path(folder))
        verify_fragment_replay(sys.argv[1], Path(folder))
        verify_global_cache_fills(sys.argv[1])
        for mode in ("aiu_on", "aiu_off"):
            raw = verify(mode, sys.argv[1], Path(folder))
        invalid = raw.replace(b'tirx.ptx_mma"', b'tirx.unmodeled_mma"')
        try:
            build(json.loads(invalid))
        except ValueError as e:
            assert "unsupported intrinsic" in str(e)
        else:
            raise AssertionError("unknown MMA silently accepted")
