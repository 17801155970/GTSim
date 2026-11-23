#!/usr/bin/env python3
"""Import a statically shaped PPU 1.5 device TIR module and run its GTSim DAG."""
import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
import gzip
import json
import operator
from pathlib import Path
import shutil
import subprocess
import sys

ELEMENT_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}


def require(condition, message):
    if not condition:
        raise ValueError(message)


class TIR:
    """Read the indexed TVM-FFI serialization without loading a device SDK."""
    binary = {"tirx.Add": operator.add, "tirx.Mul": operator.mul, "tirx.Sub": operator.sub,
              "tirx.FloorDiv": operator.floordiv, "tirx.FloorMod": operator.mod,
              "tirx.LT": operator.lt, "tirx.LE": operator.le, "tirx.GT": operator.gt,
              "tirx.GE": operator.ge, "tirx.EQ": operator.eq, "tirx.NE": operator.ne,
              "tirx.And": operator.and_, "tirx.Or": operator.or_}

    def __init__(self, document):
        self.nodes = document["nodes"]
        root = self.data(document["root_index"], "ir.IRModule")
        functions = self.data(root["functions"], "ffi.Map")
        require(len(functions) == 2, "expected one device PrimFunc")
        fn = self.data(functions[1], "tirx.PrimFunc")
        self.body = fn["body"]
        self.params = self.data(fn["params"], "ffi.Array")
        self.tensors = {ptr: i for i, ptr in enumerate(self.params)}
        self.types = {}
        for param in self.params:
            pointer = self.data(self.data(param)["type_annotation"], "ir.PointerType")
            dtype = self.data(pointer["element_type"])["dtype"]
            require(dtype in ELEMENT_BYTES and self.data(pointer["storage_scope"]) == "global",
                    f"unsupported kernel parameter: expected global floating-point pointer, got {dtype}")
            self.types[param] = dtype
        attrs = self.mapping(self.data(fn["attrs"])["__dict__"])
        target = self.data(attrs["target"], "target.Target")
        target_attrs = self.mapping(target["attrs"])
        require(self.data(target["kind"]) == "ppu" and self.data(target_attrs["arch"]) == "ppu_15"
                and self.data(target_attrs["thread_warp_size"]) == 32, "expected target ppu_15, warp size 32")
        self.launch = {k: self.scalar(v, {}) for k, v in self.mapping(attrs["thread_extent"]).items()}
        self.shared = self.scalar(attrs["dyn_shared_memory_buf"], {}) if "dyn_shared_memory_buf" in attrs else 0
        self.readonly = {self.params[self.scalar(idx, {})] for idx in
                         (self.data(attrs["tl.readonly_param_indices"]) if "tl.readonly_param_indices" in attrs else [])}

    def kind(self, ref):
        return self.nodes[ref]["type"]

    def data(self, ref, kind=None):
        if kind:
            require(self.kind(ref) == kind, f"expected {kind} at node {ref}, got {self.kind(ref)}")
        return self.nodes[ref]["data"]

    def mapping(self, ref):
        pairs = self.data(ref, "ffi.Map")
        return {self.data(k): v for k, v in zip(pairs[::2], pairs[1::2])}

    def call(self, ref):
        fields = self.data(ref, "tirx.Call")
        return self.data(fields["op"], "ir.Op"), self.data(fields["args"], "ffi.Array")

    def scalar(self, ref, env):
        kind, data = self.kind(ref), self.data(ref)
        if kind == "ir.IntImm":
            return data["value"]
        if kind == "tirx.StringImm":
            return self.data(data["value"])
        if kind == "tirx.Var":
            require(ref in env, f"unbound or dynamic scalar {self.data(data['name'])}")
            return env[ref]
        if kind in self.binary:
            return self.binary[kind](self.scalar(data["a"], env), self.scalar(data["b"], env))
        if kind == "tirx.Call":
            name, args = self.call(ref)
            if name == "tl.ppu_to_uniform_b32" and "warp_base" in env:
                return self.scalar(args[0], {**env, **env["warp_base"]})
        raise ValueError(f"unsupported scalar expression {kind} at node {ref}")


@dataclass
class Node:
    op: str
    block: int
    warp: int
    tensor: int = 0
    tile: tuple = (0, 0, 1, 1, 0)  # row, column, rows, columns, leading dimension
    lanes: tuple = ()
    deps: set = field(default_factory=set)
    detail: dict = field(default_factory=dict)
    dtype: str = "bfloat16"
    # Physical TSM element offsets, indexed by destination lane then local element.
    fragment_offsets: tuple = ()


def fragment_offsets(view, offset, limit, mode, transpose, context):
    """BF16 x4, trans_block=0, within one TileLang half/full-bank column panel."""
    pitch = 64 if mode == 0 else 32  # BF16 elements
    row0, col0 = divmod(offset, pitch)
    base = view + 2 * offset
    where = (f"{context}: view_base={view}B offset={offset} BF16 base={base}B "
             f"bounds=[{view},{limit})")
    require(view <= base < limit, f"{where}: first byte outside view")
    # At an eight-row atom boundary the physical column equals the logical column.
    # Other starting phases / panel crossings need more view shape information.
    require(view % (2 * pitch) == 0 and row0 % 8 == 0 and col0 % 8 == 0
            and col0 + 16 <= pitch, f"{where}: unsupported x4 fragment origin")
    offsets = []
    for lane in range(32):
        for slot in range(8):
            matrix, half = divmod(slot, 2)
            r, c = lane // 4, 2 * (lane % 4) + half
            if transpose:
                r, c = c, r
            row = row0 + (matrix % 2) * 8 + r
            col = col0 + (matrix // 2) * 8 + c
            phase = (row % 8) // (2 if mode == 1 else 1)
            elem = view // 2 + row * pitch + ((col // 8) ^ phase) * 8 + col % 8
            require(view <= elem * 2 and (elem + 1) * 2 <= limit,
                    f"{where}: lane={lane} slot={slot} touches [{elem * 2},{(elem + 1) * 2})B")
            offsets.append(elem)
    return tuple(offsets)


class Warp:
    def __init__(self):
        self.last = None
        self.pending = []
        self.groups = deque()
        self.writers = {}
        self.readers = defaultdict(set)
        self.memory_writers = {}
        self.memory_readers = defaultdict(set)


class Block:
    def __init__(self, ir, block, coords, warps, nodes):
        self.ir, self.block, self.coords, self.nodes = ir, block, coords, nodes
        self.warps = [Warp() for _ in range(warps)]
        self.shared_base = {}
        self.shared_view_bytes = {}
        self.shared_traffic = set()
        self.thread_vars = {}
        self.thread_shape = tuple(ir.launch.get(f"threadIdx.{axis}", 1) for axis in "xyz")

    def thread_values(self, linear):
        x, y, _ = self.thread_shape
        coords = (linear % x, linear // x % y, linear // (x * y))
        return {self.thread_vars[axis]: value for axis, value in zip("xyz", coords) if axis in self.thread_vars}

    def lane_env(self, env, lane):
        return {**env, **self.thread_values(env["warp_start"] + lane)}

    def prior(self, w):
        i = self.warps[w].last
        if i is None:
            return set()
        op = self.nodes[i].op
        # AIU enqueue releases the issuing warp. A wait/sync releases it on completion.
        event = "A" if op == "aiu_load" else "D" if op in ("sync", "wait", "commit") else "I"
        return {(event, i)}

    def add(self, w, op, **kwargs):
        node = Node(op, self.block, w, **kwargs)
        node.deps.update(self.prior(w))
        index = len(self.nodes)
        self.nodes.append(node)
        self.warps[w].last = index
        return index

    def registers(self, w, index, reads=(), writes=()):
        """Track per-thread local slots, shared by all lanes in these warp-uniform fragments."""
        warp = self.warps[w]
        reads, writes = set(reads), set(writes)
        for slot in reads:
            require(slot in warp.writers, f"uninitialized local operand {slot}")
        for slot in reads | writes:
            if slot in warp.writers:
                self.nodes[index].deps.add(("D", warp.writers[slot]))
        for slot in writes:
            self.nodes[index].deps.update(("R", r) for r in warp.readers.pop(slot, ()) if r != index)
            warp.writers[slot] = index
        for slot in reads - writes:
            warp.readers[slot].add(index)

    @staticmethod
    def local(ptr, start, count):
        return [(ptr, lane, start + i) for lane in range(32) for i in range(count)]

    def scope(self, ptr):
        pointer = self.ir.data(self.ir.data(ptr)["type_annotation"], "ir.PointerType")
        return self.ir.data(pointer["storage_scope"])

    def vector(self, access, env):
        ir = self.ir
        buf = ir.data(access["buffer"], "tirx.Buffer")
        require(not access["predicate"], "unsupported inline BufferLoad/Store predicate")
        indices = ir.data(access["indices"])
        require(len(indices) == 1 and not ir.data(buf["strides"]) and
                ir.scalar(buf["elem_offset"], env) == 0, "expected a flattened compact buffer")
        base, = indices
        width = 1
        if ir.kind(base) == "tirx.Ramp":
            ramp = ir.data(base)
            require(ir.scalar(ramp["stride"], env) == 1, "noncontiguous lane vector")
            width = ir.scalar(ramp["lanes"], env)
            base = ramp["base"]
        starts = tuple(ir.scalar(base, self.lane_env(env, lane)) for lane in env["active"])
        extent, = ir.data(buf["shape"])
        size = ir.scalar(extent, env)
        require(width > 0 and min(starts) >= 0 and max(starts) + width <= size, "vector outside buffer")
        pointer, dtype = buf["data"], buf["dtype"]
        require(dtype in ELEMENT_BYTES, f"unsupported buffer dtype {dtype}")
        if pointer in ir.tensors:
            require(ir.types[pointer] == dtype, "unsupported reinterpreted global buffer")
        return pointer, dtype, starts, width

    def locations(self, ptr, starts, width, env):
        return [(ptr, lane, base + i) for lane, base in zip(env["active"], starts) for i in range(width)]

    def memory(self, w, ptr, dtype, starts, width, write, deps=()):
        """Emit one warp access and preserve same-warp hazards on mutable memory."""
        ir = self.ir
        if ptr in ir.tensors:
            require(not write or ptr not in ir.readonly, "write to read-only parameter")
            tensor = ir.tensors[ptr]
            op = "store" if write else "vector_load"
            space = ("global", ptr)
        else:
            require(ptr in self.shared_base, f"unsupported memory scope {self.scope(ptr)}")
            size = ELEMENT_BYTES[dtype]
            origin = self.shared_base[ptr]
            require(origin % size == 0, "unaligned TSM view")
            starts = tuple(origin // size + base for base in starts)
            require(0 <= min(starts) and (max(starts) + width) * size <= ir.shared, "access outside TSM")
            tensor, space = 0, ("shared", 0)
            op = "shared_store" if write else "shared_load"
        n = self.add(w, op, tensor=tensor, tile=(0, 0, 1, len(starts) * width, 0),
                     lanes=starts, deps=set(deps), dtype=dtype)
        if ptr in self.shared_base:
            self.shared_traffic.add(n)
        if ptr not in ir.readonly:
            warp = self.warps[w]
            # Byte ranges also cover shared views of different element widths.
            size = ELEMENT_BYTES[dtype]
            for byte in {i for start in starts for i in range(start * size, (start + width) * size)}:
                key = (space, byte)
                if key in warp.memory_writers:
                    self.nodes[n].deps.add(("D", warp.memory_writers[key]))
                if write:
                    self.nodes[n].deps.update(("D", r) for r in warp.memory_readers.pop(key, ()))
                    warp.memory_writers[key] = n
                else:
                    warp.memory_readers[key].add(n)
        return n

    def value(self, ref, dtype, width, w, env):
        """Return producer nodes and local slots read by a scalar or vector expression."""
        ir = self.ir
        kind, expr = ir.kind(ref), ir.data(ref)
        actual = expr.get("dtype")
        expected = dtype if width == 1 else f"{dtype}x{width}"
        require(actual == expected, f"expected {expected}, got {actual} in {kind}")
        tile = (0, 0, 1, len(env["active"]) * width, 0)
        if kind == "tirx.BufferLoad":
            ptr, typ, starts, count = self.vector(expr, env)
            require((typ, count) == (dtype, width), "load shape/type mismatch")
            if self.scope(ptr) == "local":
                return set(), self.locations(ptr, starts, width, env)
            return {self.memory(w, ptr, dtype, starts, width, False)}, []
        if kind == "ir.FloatImm":
            return set(), []
        if kind == "tirx.Broadcast":
            require(ir.scalar(expr["lanes"], env) == width and ir.kind(expr["value"]) == "ir.FloatImm",
                    "unsupported broadcast operand")
            return set(), []
        if kind == "tirx.Cast":
            source = expr["value"]
            src_type = ir.data(source)["dtype"].split("x")[0]
            require(src_type in ELEMENT_BYTES, f"unsupported cast from {src_type}")
            deps, slots = self.value(source, src_type, width, w, env)
            op = "cast_bf16" if (src_type, dtype) == ("float32", "bfloat16") else "cast"
            work_dtype = src_type
        elif kind in ("tirx.Add", "tirx.Sub", "tirx.Mul"):
            deps, slots = self.value(expr["a"], dtype, width, w, env)
            rhs_deps, rhs_slots = self.value(expr["b"], dtype, width, w, env)
            deps.update(rhs_deps)
            slots.extend(rhs_slots)
            op, work_dtype = kind[5:].lower(), dtype
        else:
            raise ValueError(f"unsupported value expression {kind} at node {ref}")
        n = self.add(w, op, tile=tile, dtype=work_dtype, deps={("D", i) for i in deps})
        if kind == "tirx.Cast":
            self.nodes[n].detail["to"] = dtype
        self.registers(w, n, reads=slots)
        return {n}, []

    def store(self, w, stmt, env):
        ptr, dtype, starts, width = self.vector(stmt, env)
        producers, slots = self.value(stmt["value"], dtype, width, w, env)
        local = self.scope(ptr) == "local"
        if local and producers:
            # Attach the local destination to the instruction that produced the value.
            n, = producers
        elif local or not (producers or slots):
            kind = self.ir.kind(stmt["value"])
            op = "move" if slots else "fill"
            if kind == "tirx.Broadcast" and dtype == "float32":
                imm = self.ir.data(stmt["value"])["value"]
                if self.ir.data(imm)["value"] == 0:
                    op = "clear"
            n = self.add(w, op, tile=(0, 0, 1, width * len(starts), 0), dtype=dtype)
            if not local:
                producers = {n}
        if local:
            self.registers(w, n, reads=slots, writes=self.locations(ptr, starts, width, env))
        else:
            n = self.memory(w, ptr, dtype, starts, width, True, (("D", i) for i in producers))
            self.registers(w, n, reads=slots)

    def uniform(self, expr, env):
        val = self.ir.scalar(expr, env)
        if self.ir.kind(expr) not in ("ir.IntImm", "tirx.StringImm"):
            for lane in range(1, 32):
                require(val == self.ir.scalar(expr, self.lane_env(env, lane)),
                        "lane-varying collective argument")
        return val

    def access_ptr(self, ref, mode, env):
        name, args = self.ir.call(ref)
        require(name == "tirx.tvm_access_ptr" and len(args) == 5 and
                self.ir.scalar(args[4], env) == mode, "invalid intrinsic access pointer")
        annotation, _ = self.ir.call(args[0])
        require(annotation == "tirx.type_annotation" and self.ir.data(args[0])["dtype"] == "bfloat16",
                "expected BF16 intrinsic pointer")
        return args[1], self.uniform(args[2], env), self.uniform(args[3], env)

    def intrinsic(self, w, name, args, env, call_ref):
        ir, warp = self.ir, self.warps[w]
        def val(i):
            return self.uniform(args[i], env)
        if name == "tl.ppu_aiu_load":
            dest, offset, extent = self.access_ptr(args[0], 2, env)
            dim_bytes, dim_rows, width, height, pitch, x, y, swizzle, enable, prefetch = (
                val(i) for i in range(2, 12))
            require(ir.types.get(args[1]) == "bfloat16" and dest in self.shared_base and enable == 1
                    and min(width, height) > 0 and width % 2 == x % 2 == pitch % 2 == 0
                    and swizzle in (0, 1) and prefetch in (0, 64, 128, 256)
                    and 0 <= x <= dim_bytes - width and 0 <= y <= dim_rows - height
                    and pitch >= dim_bytes and width * height == extent * 2, "unsupported AIU rectangle")
            shared_byte = self.shared_base[dest] + offset * 2
            require(0 <= shared_byte <= ir.shared - extent * 2, "AIU outside TSM")
            n = self.add(w, "aiu_load", tensor=ir.tensors[args[1]],
                         tile=(y, x // 2, height, width // 2, pitch // 2),
                         detail=dict(shared_byte=shared_byte, swizzle=swizzle, prefetch=prefetch))
            warp.pending.append(n)
        elif name == "tirx.ptx_commit_group":
            self.add(w, "commit", deps={("A", i) for i in warp.pending})
            warp.groups.append(warp.pending)
            warp.pending = []
        elif name == "tirx.ptx_wait_group":
            keep = val(0)
            require(keep >= 0, "negative wait depth")
            done = set()
            while len(warp.groups) > keep:
                done.update(("D", i) for i in warp.groups.popleft())
            self.add(w, "wait", deps=done, detail=dict(keep=keep))
        elif name == "tl.tix_ldmatrix_swzl":
            src, offset, extent = self.access_ptr(args[2], 1, env)
            dst, slot, count = self.access_ptr(args[3], 2, env)
            mode, trans = val(4), val(0)
            require(src in self.shared_base and val(1) == 4 and count == extent == 8 and
                    trans in (0, 1) and mode in (0, 1) and val(5) == 0, "unsupported ldmatrix encoding")
            view = self.shared_base[src]
            limit = min(ir.shared, view + self.shared_view_bytes.get(src, ir.shared))
            offsets = fragment_offsets(view, offset, limit, mode, trans,
                                       f"block={self.block} warp={w} {name} IR#{call_ref}")
            n = self.add(w, "tsm_fragment_load", tile=(0, 0, 1, count * 32, 0),
                         fragment_offsets=offsets,
                         detail=dict(transpose=bool(trans), swizzle=mode, trans_block=0, local_slot=slot,
                                     view_byte=view, offset_bf16=offset, model="x4_lane_words"))
            self.registers(w, n, writes=self.local(dst, slot, count))
            self.shared_traffic.add(n)
        elif name == "tirx.ptx_mma":
            require(tuple(val(i) for i in range(6)) == ("m16n16k16", "row", "col", "bf16", "bf16", "fp32")
                    and val(12) == 0, "unsupported MMA encoding")
            a = self.local(args[6], val(7), 8)
            b = self.local(args[8], val(9), 8)
            acc = self.local(args[10], val(11), 8)
            n = self.add(w, "mma", tile=(0, 0, 16, 16, 0), dtype="float32",
                         tensor=len(ir.params) + args[10], detail=dict(acc_slot=val(11)))
            self.registers(w, n, a + b + acc, acc)
        else:
            raise ValueError(f"unsupported intrinsic {name}")

    def walk(self, ref, env, guards=()):
        ir = self.ir
        kind, stmt = ir.kind(ref), ir.data(ref)
        if kind == "tirx.SeqStmt":
            for child in ir.data(stmt["seq"]):
                self.walk(child, env, guards)
        elif kind == "tirx.AttrStmt":
            attr = ir.data(stmt["attr_key"])
            if attr == "thread_extent":
                axis = ir.data(stmt["node"], "tirx.IterVar")
                tag = ir.data(axis["thread_tag"])
                require(tag in ir.launch and ir.scalar(stmt["value"], env) == ir.launch[tag],
                        "launch declaration mismatch")
                if tag.startswith("threadIdx."):
                    self.thread_vars[tag[-1]] = axis["var"]
                env = {**env, axis["var"]: self.coords.get(tag, 0)}
            else:
                require(attr == "lexical_alloc_scope", f"unsupported attribute {attr}")
            self.walk(stmt["body"], env, guards)
        elif kind == "tirx.IfThenElse":
            self.walk(stmt["then_case"], env, guards + ((stmt["condition"], True),))
            if stmt["else_case"]:
                self.walk(stmt["else_case"], env, guards + ((stmt["condition"], False),))
        elif kind == "tirx.For":
            require(stmt["kind"] in (0, 3) and not stmt["thread_binding"], "expected serial or unrolled loop")
            # Trip counts must be static for the block, independent of threadIdx.x.
            bounds_env = {key: value for key, value in env.items() if key not in self.thread_vars.values()}
            require(not stmt["step"] or ir.scalar(stmt["step"], bounds_env) == 1, "unsupported loop step")
            lo, extent = ir.scalar(stmt["min"], bounds_env), ir.scalar(stmt["extent"], bounds_env)
            for i in range(lo, lo + extent):
                self.walk(stmt["body"], {**env, stmt["loop_var"]: i}, guards)
        elif kind in ("tirx.DeclBuffer", "tirx.AllocBuffer"):
            buf = ir.data(stmt["buffer"])
            ptr = buf["data"]
            if ptr in self.shared_base and buf["dtype"] in ELEMENT_BYTES:
                shape = ir.data(buf["shape"])
                if len(shape) == 1 and not ir.data(buf["strides"]) and ir.scalar(buf["elem_offset"], env) == 0:
                    size = ir.scalar(shape[0], env) * ELEMENT_BYTES[buf["dtype"]]
                    self.shared_view_bytes[ptr] = max(size, self.shared_view_bytes.get(ptr, 0))
        elif kind == "tirx.Bind":
            require(not guards, "conditional pointer binding")
            name, args = ir.call(stmt["value"])
            require(name == "tirx.handle_add_byte_offset", "unsupported pointer binding")
            pointer = ir.data(ir.data(args[0])["type_annotation"], "ir.PointerType")
            require(ir.data(pointer["storage_scope"]) == "shared.dyn", "expected dynamic shared base")
            offset = ir.scalar(args[1], env)
            require(offset % 2 == 0 and 0 <= offset < ir.shared, "invalid BF16 shared offset")
            self.shared_base[stmt["var"]] = self.shared_base.get(args[0], 0) + offset
        elif kind in ("tirx.Evaluate", "tirx.BufferStore"):
            require(any(ref in env for ref in self.thread_vars.values()), "operation outside thread binding")
            if kind == "tirx.Evaluate":
                name, args = ir.call(stmt["value"])
                if name == "tl.ppu_aiu_load":
                    flags = ir.mapping(ir.data(stmt["value"])["annotations"])
                    flag = flags.get("no_implicit_async_commit_wait")
                    require(flag is not None and ir.scalar(flag, env) == 1,
                            "expected AIU loads with explicit commit/wait")
                if name == "tirx.tvm_storage_sync":
                    scope = ir.scalar(args[0], env)
                    require(not guards, "unsupported conditional block barrier")
                    require(scope in ("shared", "shared.dyn"), f"unsupported sync scope {scope}")
                    # One rendezvous for the CTA. Ordinary TSM accesses must finish;
                    # pending AIU transfers are waited by their explicit warp groups.
                    deps = {("D", n) for n in self.shared_traffic}
                    for w in range(len(self.warps)):
                        deps.update(self.prior(w))
                    sync = self.add(0, "sync", deps=deps, detail=dict(scope=scope))
                    for warp in self.warps:
                        warp.last = sync
                    self.shared_traffic.clear()
                    return
            for w in range(len(self.warps)):
                base = self.thread_values(32 * w)
                lane0 = {**env, **base, "warp_start": 32 * w, "warp_base": base}
                x, y, z = self.thread_shape
                active = tuple(lane for lane in range(min(32, x * y * z - 32 * w)) if all(
                    bool(ir.scalar(condition, self.lane_env(lane0, lane))) == branch
                    for condition, branch in guards))
                if not active:
                    continue
                lane0["active"] = active
                first_node = len(self.nodes)
                if kind == "tirx.Evaluate":
                    require(len(active) == 32, f"unsupported partial-warp collective {name}")
                    self.intrinsic(w, name, args, lane0, stmt["value"])
                else:
                    self.store(w, stmt, lane0)
                if len(active) != 32:
                    mask = hex(sum(1 << lane for lane in active))
                    for node in self.nodes[first_node:]:
                        node.detail["active_mask"] = mask
        else:
            raise ValueError(f"unsupported statement {kind} at node {ref}")


def build(document):
    ir = TIR(document)
    launch = ir.launch
    require(all(tag in {"blockIdx.x", "blockIdx.y", "blockIdx.z", "threadIdx.x", "threadIdx.y",
                        "threadIdx.z"} and extent > 0 for tag, extent in launch.items()), "invalid launch")
    tx, ty, tz = (launch.get("threadIdx." + axis, 1) for axis in "xyz")
    warps = (tx * ty * tz + 31) // 32
    nx, ny, nz = (launch.get("blockIdx." + axis, 1) for axis in "xyz")
    nodes = []
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                coords = {"blockIdx.x": x, "blockIdx.y": y, "blockIdx.z": z}
                block = Block(ir, (z * ny + y) * nx + x, coords, warps, nodes)
                block.walk(ir.body, {})
                require(all(not w.pending and not any(w.groups) for w in block.warps),
                        "unwaited AIU transfers at kernel exit")
    require(nodes, "kernel produced no modeled operations")
    return (nx * ny * nz, warps, ir.shared), nodes


def serialize(launch, nodes, register_bytes=None):
    require(register_bytes is None or register_bytes >= 0, "negative register allocation")
    budget = -1 if register_bytes is None else register_bytes
    lines = ["GTSIM_PPU15_DAG_V3 " + " ".join(map(str, (*launch, budget)))]
    for i, n in enumerate(nodes):
        row = ["node", i, n.block, n.warp, n.op, n.dtype, n.tensor, *n.tile, len(n.lanes), *n.lanes]
        if n.op == "tsm_fragment_load":
            row.extend(n.fragment_offsets)
        row.append(len(n.deps))
        for edge in sorted(n.deps):
            row.extend(edge)
        row.append(",".join(f"{key}={value}" for key, value in sorted(n.detail.items())) or "-")
        lines.append(" ".join(map(str, row)))
    lines.append(f"end {len(nodes)}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device_json", type=Path)
    parser.add_argument("--sim", help="gtsim_ir executable (default: installed sibling or PATH)")
    parser.add_argument("--dag", type=Path, help="also save the replayable native DAG")
    parser.add_argument("--register-bytes-per-block", type=int, help="measured register allocation for occupancy")
    parser.add_argument("--timeline", type=Path, help="save simulated node issue/read/completion cycles")
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.device_json, args.dag, args.timeline) if p]
    require(len(set(paths)) == len(paths), "input, DAG and timeline must use different files")
    opener = gzip.open if args.device_json.suffix == ".gz" else open
    with opener(args.device_json, "rt", encoding="utf-8") as source:
        launch, nodes = build(json.load(source))
    stream = serialize(launch, nodes, args.register_bytes_per_block)
    if args.dag:
        args.dag.write_text(stream, encoding="utf-8")
    binary = args.sim or shutil.which("gtsim_ir", path=str(Path(__file__).resolve().parent)) or "gtsim_ir"
    command = [binary]
    if args.timeline:
        command.extend(["--timeline", str(args.timeline)])
    print(f"Imported {launch[0]} blocks, {launch[1]} warps/block, {launch[2]} shared bytes/block",
          dict(sorted(Counter(n.op for n in nodes).items())), flush=True)
    return subprocess.run(command, input=stream, text=True).returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, IndexError, TypeError, OSError, ArithmeticError) as error:
        sys.exit(f"gtsim_tilelang: {error}")
