"""Small serialized device-TIR programs for semantic partition tests.

Use the archived module's target/launch ABI; build statements, not region DAGs.
"""

import gzip
import json
from pathlib import Path

from gtsim_tilelang import TIR


class DeviceTIR:
    def __init__(self, threads=128):
        path = Path(__file__).parent / "data/tilelang/add_fp32.json.gz"
        self.document = json.loads(gzip.decompress(path.read_bytes()))
        self.ir = TIR(self.document)
        self.nodes = self.ir.nodes
        root = self.ir.data(self.document["root_index"])
        self.fn = self.ir.data(self.ir.data(root["functions"])[1])
        attrs = self.ir.mapping(self.ir.data(self.fn["attrs"])["__dict__"])
        launch = self.ir.data(attrs["thread_extent"])
        for i in range(0, len(launch), 2):
            name = self.ir.data(launch[i])
            launch[i + 1] = self.integer(threads if name == "threadIdx.x" else 1)
        self.threads = threads
        self.thread = self.variable("threadIdx.x")
        self.axis = self.node(
            "tirx.IterVar", var=self.thread, thread_tag=self.value("ffi.String", "threadIdx.x")
        )
        self.declarations = []

    def node(self, type_name, **data):
        self.nodes.append(dict(type=type_name, data=data))
        return len(self.nodes) - 1

    def value(self, kind, data):
        self.nodes.append(dict(type=kind, data=data))
        return len(self.nodes) - 1

    def integer(self, n):
        return self.node("ir.IntImm", dtype="int32", value=n)

    def array(self, entries):
        return self.value("ffi.Array", entries)

    def variable(self, name, dtype="int32", annotation=0):
        return self.node(
            "tirx.Var", name=self.value("ffi.String", name), dtype=dtype, type_annotation=annotation
        )

    def buffer(self, name, extent, scope="local"):
        typ = self.node("ir.PrimType", dtype="float32")
        pointer = self.node("ir.PointerType", element_type=typ, storage_scope=self.value("ffi.String", scope))
        ptr = self.variable(name, "handle", pointer)
        ref = self.node(
            "tirx.Buffer",
            data=ptr,
            dtype="float32",
            shape=self.array([self.integer(extent)]),
            strides=self.array([]),
            elem_offset=self.integer(0),
        )
        self.declarations.append(self.node("tirx.AllocBuffer", buffer=ref))
        return ref

    def load(self, buffer, index):
        return self.node(
            "tirx.BufferLoad", buffer=buffer, indices=self.array([index]), dtype="float32", predicate=0
        )

    def store(self, buffer, index, value):
        return self.node(
            "tirx.BufferStore", buffer=buffer, indices=self.array([index]), value=value, predicate=0
        )

    def binary(self, kind, left, right):
        return self.node("tirx." + kind, a=left, b=right, dtype="float32")

    def call(self, name, args, dtype="float32"):
        return self.node("tirx.Call", op=self.value("ir.Op", name), args=self.array(args), dtype=dtype)

    def sequence(self, statements):
        return self.node("tirx.SeqStmt", seq=self.array(statements))

    def loop(self, var, count, body):
        return self.node(
            "tirx.For",
            loop_var=var,
            min=self.integer(0),
            extent=self.integer(count),
            kind=0,
            thread_binding=0,
            body=body,
            step=0,
        )

    def barrier(self):
        scope = self.node("tirx.StringImm", value=self.value("ffi.String", "shared"))
        return self.node("tirx.Evaluate", value=self.call("tirx.tvm_storage_sync", [scope], "int32"))

    def finish(self, statements):
        body = self.sequence(self.declarations + statements)
        self.fn["body"] = self.node(
            "tirx.AttrStmt",
            node=self.axis,
            attr_key=self.value("ffi.String", "thread_extent"),
            value=self.integer(self.threads),
            body=body,
        )
        return self.document


def elementwise(branch=False, barrier=False, threads=128):
    ir = DeviceTIR(threads)
    a, b, c, d = [ir.buffer(name, 32) for name in "abcd"]
    i = ir.variable("i")
    one = ir.node("ir.FloatImm", dtype="float32", value=1.0)
    statements = [
        ir.store(a, i, one),
        ir.store(b, i, ir.binary("Add", ir.load(a, i), one)),
        ir.store(c, i, ir.call("tirx.exp", [ir.load(b, i)])),
    ]
    if branch:
        statements.append(ir.store(a, i, ir.binary("Add", ir.load(b, i), one)))
    if barrier:
        statements.append(ir.barrier())
    statements.append(ir.store(d, i, ir.binary("Mul", ir.load(c, i), ir.load(a if branch else b, i))))
    return ir.finish([s if ir.ir.kind(s) == "tirx.Evaluate" else ir.loop(i, 32, s) for s in statements])


def softmax_rows():
    ir = DeviceTIR(128)
    a, b, c, d = [ir.buffer(name, 1) for name in "abcd"]
    zero = ir.integer(0)

    def reduce(kind, buffer):
        name = ir.node(
            "tirx.StringImm", value=ir.value("ffi.String", f"tl::AllReduce<tl::{kind}Op, 32, 1, 0>::run")
        )
        return ir.call("tirx.call_extern", [name, ir.load(buffer, zero)])

    return ir.finish(
        [
            ir.store(a, zero, ir.node("ir.FloatImm", dtype="float32", value=1.0)),
            ir.store(b, zero, reduce("Max", a)),
            ir.store(c, zero, ir.call("tirx.exp", [ir.binary("Sub", ir.load(a, zero), ir.load(b, zero))])),
            ir.store(d, zero, reduce("Sum", c)),
            ir.store(a, zero, ir.binary("Div", ir.load(c, zero), ir.load(d, zero))),
        ]
    )


def buffered_loop(slots, barrier=False):
    ir = DeviceTIR(128)
    panel, accum = ir.buffer("panel", slots), ir.buffer("accum", 1)
    ptr = ir.ir.params[0]
    source = ir.node(
        "tirx.Buffer",
        data=ptr,
        dtype="float32",
        shape=ir.array([ir.integer(16 * 128)]),
        strides=ir.array([]),
        elem_offset=ir.integer(0),
    )
    i, zero = ir.variable("k"), ir.integer(0)
    slot = ir.node("tirx.FloorMod", a=i, b=ir.integer(slots), dtype="int32")
    row = ir.node("tirx.Mul", a=i, b=ir.integer(128), dtype="int32")
    index = ir.node("tirx.Add", a=row, b=ir.thread, dtype="int32")
    body = [
        ir.store(panel, slot, ir.load(source, index)),
        ir.store(accum, zero, ir.binary("Add", ir.load(accum, zero), ir.load(panel, slot))),
    ]
    if barrier:
        body.append(ir.barrier())
    return ir.finish(
        [
            ir.store(accum, zero, ir.node("ir.FloatImm", dtype="float32", value=0.0)),
            ir.loop(i, 16, ir.sequence(body)),
        ]
    )


def cube_vector_cube():
    """Insert a real vector update between two encoded MMAs in the archived TIR."""
    ir = DeviceTIR()
    path = Path(__file__).parent / "data/tilelang/aiu_off.json.gz"
    ir.document = json.loads(gzip.decompress(path.read_bytes()))
    ir.ir = TIR(ir.document)
    ir.nodes = ir.ir.nodes
    site = next(
        i
        for i, n in enumerate(ir.nodes)
        if n["type"] == "tirx.Evaluate" and ir.ir.call(n["data"]["value"])[0] == "tirx.ptx_mma"
    )
    call = ir.ir.data(site)["value"]
    args = ir.ir.call(call)[1]
    buffer = next(
        i for i, n in enumerate(ir.nodes) if n["type"] == "tirx.Buffer" and n["data"]["data"] == args[10]
    )
    variable = ir.variable("post_index")
    index = ir.node("tirx.Add", a=args[11], b=variable, dtype="int32")
    post = ir.store(
        buffer,
        index,
        ir.binary("Mul", ir.load(buffer, index), ir.node("ir.FloatImm", dtype="float32", value=2.0)),
    )
    before = ir.node("tirx.Evaluate", value=call)
    after = ir.node("tirx.Evaluate", value=call)
    ir.nodes[site] = dict(
        type="tirx.SeqStmt", data=dict(seq=ir.array([before, ir.loop(variable, 8, post), after]))
    )
    return ir.document
