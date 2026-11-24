#!/usr/bin/env python3
"""Import a statically shaped PPU 1.5 device TIR module and run its GTSim DAG."""
import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
import gzip
import json
from math import prod
import operator
from pathlib import Path
import re
import shutil
import subprocess
import sys

ELEMENT_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}
STORAGE_BYTES = {**ELEMENT_BYTES, "uint8": 1, "int8": 1}
INTEGER_TYPES = {f"{prefix}int{bits}": (1 << bits, bool(prefix))
                 for prefix in ("", "u") for bits in (8, 16, 32, 64)}
BINARY_VALUES = {f"tirx.{op.title()}": op for op in ("add", "sub", "mul", "max", "min", "div")}
ALLREDUCE = re.compile(r"tl::AllReduce<tl::(Sum|Max|Min)Op,\s*(\d+),\s*(\d+),\s*(\d+)>::run")
REDUCER_OP = {"Sum": "add", "Max": "max", "Min": "min"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def typed_integer(value, dtype):
    if dtype == "bool":
        return bool(value)
    require(dtype in INTEGER_TYPES, f"unsupported scalar integer type {dtype}")
    modulus, unsigned = INTEGER_TYPES[dtype]
    value %= modulus
    return value - modulus if not unsigned and value >= modulus // 2 else value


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
        align = attrs.get("tl.smem_alignment_map")
        self.shared_alignment = {name: self.scalar(value, {}) for name, value in self.mapping(align).items()} if align else {}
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
            return typed_integer(data["value"], data["dtype"])
        if kind == "tirx.StringImm":
            return self.data(data["value"])
        if kind == "tirx.Var":
            require(ref in env, f"unbound or dynamic scalar {self.data(data['name'])}")
            value = env[ref]
            if isinstance(value, ScalarBinding):
                value = self.scalar(value.expr, {**value.env, **env.get("lane_values", {})})
            return typed_integer(value, data["dtype"])
        if kind in self.binary:
            result = self.binary[kind](self.scalar(data["a"], env), self.scalar(data["b"], env))
            return typed_integer(result, data.get("dtype", "bool" if isinstance(result, bool) else "int32"))
        if kind == "tirx.Cast":
            return typed_integer(self.scalar(data["value"], env), data["dtype"])
        if kind == "tirx.Call":
            name, args = self.call(ref)
            if name == "tl.ppu_to_uniform_b32" and "warp_base" in env:
                return typed_integer(self.scalar(args[0], {**env, **env["warp_base"], "lane_values": env["warp_base"]}),
                                     data["dtype"])
        raise ValueError(f"unsupported scalar expression {kind} at node {ref}")


@dataclass
class ScalarBinding:
    expr: int
    env: dict


@dataclass
class ByteAccess:
    space: tuple
    starts: tuple
    width: int
    element_bytes: int
    release: str = "D"

    def keys(self):
        return {(self.space, byte) for start in self.starts
                for byte in range(start * self.element_bytes, (start + self.width) * self.element_bytes)}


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
    copy_destination_byte: int = None
    result_dtype: str = None
    matrix_shape: tuple = ()


@dataclass
class SharedView:
    base: int
    parent: "SharedView" = None
    declared_bytes: int = None

    def bounds(self, allocation_end):
        lower = 0
        view = self
        while view is not None:
            if view.declared_bytes is not None:
                lower = max(lower, view.base)
                allocation_end = min(allocation_end, view.base + view.declared_bytes)
            view = view.parent
        return lower, allocation_end


def fragment_offsets(view, offset, bounds, mode, transpose, context):
    """BF16 x4, trans_block=0, within one TileLang half/full-bank column panel."""
    pitch = 64 if mode == 0 else 32  # BF16 elements
    base = view + 2 * offset
    lower, limit = bounds
    where = (f"{context}: view_base={view}B offset={offset} BF16 base={base}B "
             f"bounds=[{lower},{limit})")
    require(lower <= base < limit, f"{where}: first byte outside view")
    # The bulk instruction receives the final address in 16-byte units and the mode.
    # Within the supported panel, row and XOR phase are relative to this packet.
    # Pointer derivation supplies bounds only; it is absent from the instruction.
    row_start, col_byte = divmod(base, 2 * pitch)
    col0 = col_byte // 2
    require(base % 16 == 0 and col0 + 16 <= pitch, f"{where}: unsupported x4 fragment origin")
    offsets = []
    for lane in range(32):
        for slot in range(8):
            matrix, half = divmod(slot, 2)
            r, c = lane // 4, 2 * (lane % 4) + half
            if transpose:
                r, c = c, r
            row = (matrix % 2) * 8 + r
            col = col0 + (matrix // 2) * 8 + c
            phase = (row % 8) // (2 if mode == 1 else 1)
            elem = (row_start + row) * pitch + ((col // 8) ^ phase) * 8 + col % 8
            require(lower <= elem * 2 and (elem + 1) * 2 <= limit,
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
        self.shared_views = {}
        self.shared_allocation = None
        self.buffer_bytes = {}
        self.shared_traffic = set()
        self.thread_vars = {}
        self.thread_shape = tuple(ir.launch.get(f"threadIdx.{axis}", 1) for axis in "xyz")

    def thread_values(self, linear):
        x, y, _ = self.thread_shape
        coords = (linear % x, linear // x % y, linear // (x * y))
        return {self.thread_vars[axis]: value for axis, value in zip("xyz", coords) if axis in self.thread_vars}

    def lane_env(self, env, lane):
        values = self.thread_values(env["warp_start"] + lane)
        return {**env, **values, "lane_values": values}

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

    def local(self, ptr, starts, count, dtype, lanes):
        size = ELEMENT_BYTES[dtype]
        limit = self.buffer_bytes.get(ptr)
        require(self.scope(ptr) == "local" and limit is not None, "expected a declared local allocation")
        require(0 <= min(starts) and (max(starts) + count) * size <= limit,
                f"local operand outside allocation: element offsets {min(starts)}..{max(starts) + count - 1} "
                f"of {dtype}, per-lane extent {limit}B")
        return [key for lane, start in zip(lanes, starts)
                for key in ByteAccess(("local", ptr, lane), (start,), count, size).keys()]

    def fragment_local(self, ptr, start, count, dtype):
        return self.local(ptr, (start,) * 32, count, dtype, range(32))

    def scope(self, ptr):
        pointer = self.ir.data(self.ir.data(ptr)["type_annotation"], "ir.PointerType")
        return self.ir.data(pointer["storage_scope"])

    def vector(self, access, env):
        ir = self.ir
        buf = ir.data(access["buffer"], "tirx.Buffer")
        require(not access["predicate"], "unsupported inline BufferLoad/Store predicate")
        indices = ir.data(access["indices"])
        shape = tuple(ir.scalar(dim, env) for dim in ir.data(buf["shape"]))
        require(len(indices) == len(shape) and shape, "buffer index rank mismatch")
        explicit = ir.data(buf["strides"])
        strides = (tuple(ir.scalar(s, env) for s in explicit) if explicit
                   else tuple(prod(shape[i+1:]) for i in range(len(shape))))
        element_offset = ir.scalar(buf["elem_offset"], env)
        require(len(strides) == len(shape) and min(strides) > 0 and element_offset >= 0,
                "unsupported buffer strides or offset")
        bases = []
        width = 1
        for index, stride, extent in zip(indices, strides, shape):
            count = 1
            if ir.kind(index) == "tirx.Ramp":
                ramp = ir.data(index)
                require(width == 1 and ir.scalar(ramp["stride"], env) * stride == 1,
                        "noncontiguous or multidimensional lane vector")
                count = width = ir.scalar(ramp["lanes"], env)
                index = ramp["base"]
            axis = tuple(ir.scalar(index, self.lane_env(env, lane)) for lane in env["active"])
            require(count > 0 and min(axis) >= 0 and max(axis) + count <= extent, "vector outside buffer")
            bases.append(axis)
        starts = tuple(element_offset + sum(i*s for i,s in zip(coords,strides)) for coords in zip(*bases))
        pointer, dtype = buf["data"], buf["dtype"]
        require(dtype in ELEMENT_BYTES, f"unsupported buffer dtype {dtype}")
        if pointer in ir.tensors:
            require(ir.types[pointer] == dtype, "unsupported reinterpreted global buffer")
            limit = self.buffer_bytes.get(pointer)
            require(limit is None or (max(starts) + width) * ELEMENT_BYTES[dtype] <= limit,
                    "vector outside global allocation")
        return pointer, dtype, starts, width

    def memory_dependencies(self, w, n, access, write=False):
        warp = self.warps[w]
        # Physical byte keys make overlapping accesses through different views or dtypes alias.
        for key in access.keys():
            if key in warp.memory_writers:
                self.nodes[n].deps.add(("D", warp.memory_writers[key]))
            if write:
                self.nodes[n].deps.update(warp.memory_readers.pop(key, ()))
                warp.memory_writers[key] = n
            else:
                warp.memory_readers[key].add((access.release, n))

    def memory(self, w, ptr, dtype, starts, width, write, deps=()):
        """Emit one warp access and preserve same-warp hazards on mutable memory."""
        ir = self.ir
        if ptr in ir.tensors:
            require(not write or ptr not in ir.readonly, "write to read-only parameter")
            tensor = ir.tensors[ptr]
            op = "store" if write else "vector_load"
            space = ("global", ptr)
        else:
            require(ptr in self.shared_views, f"unsupported memory scope {self.scope(ptr)}")
            return self.shared_memory(w, self.shared_views[ptr], dtype, starts, width, write, deps)
        n = self.transfer(w, op, tensor, dtype, starts, width, deps)
        if ptr not in ir.readonly:
            self.memory_dependencies(w, n, ByteAccess(space, starts, width, ELEMENT_BYTES[dtype]), write)
        return n

    def transfer(self, w, op, tensor, dtype, starts, width, deps):
        return self.add(w, op, tensor=tensor, tile=(0, 0, 1, len(starts) * width, 0),
                        lanes=starts, deps=set(deps), dtype=dtype)

    def shared_memory(self, w, view, dtype, starts, width, write, deps=()):
        size = ELEMENT_BYTES[dtype]
        lower, limit = view.bounds(self.ir.shared)
        require(view.base % size == 0, "unaligned TSM view")
        starts = tuple(view.base // size + start for start in starts)
        require(lower <= min(starts) * size and (max(starts) + width) * size <= limit,
                f"access outside TSM bounds=[{lower},{limit})")
        op = "shared_store" if write else "shared_load"
        n = self.transfer(w, op, 0, dtype, starts, width, deps)
        self.shared_traffic.add(n)
        self.memory_dependencies(w, n, ByteAccess(("shared", 0), starts, width, size), write)
        return n

    def compute_value(self, w, op, dtype, elements, operands, **detail):
        deps = {("D", p) for producers, _ in operands for p in producers}
        slots = [slot for _, reads in operands for slot in reads]
        n = self.add(w, op, tile=(0, 0, 1, elements, 0), dtype=dtype, deps=deps, detail=detail)
        self.registers(w, n, reads=slots)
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
                return set(), self.local(ptr, starts, width, dtype, env["active"])
            return {self.memory(w, ptr, dtype, starts, width, False)}, []
        if kind == "ir.FloatImm":
            return set(), []
        if kind == "tirx.Broadcast":
            require(ir.scalar(expr["lanes"], env) == width and ir.kind(expr["value"]) == "ir.FloatImm",
                    "unsupported broadcast operand")
            return set(), []
        result_dtype = None
        if kind == "tirx.Cast":
            source = expr["value"]
            src_type = ir.data(source)["dtype"].split("x")[0]
            require(src_type in ELEMENT_BYTES, f"unsupported cast from {src_type}")
            operands = [self.value(source, src_type, width, w, env)]
            op = "cast_bf16" if (src_type, dtype) == ("float32", "bfloat16") else "cast"
            work_dtype = src_type
            result_dtype = dtype
        elif kind in BINARY_VALUES:
            op, work_dtype = BINARY_VALUES[kind], dtype
            require(op in ("add", "sub", "mul") or dtype == "float32", f"unsupported {dtype} {op}")
            operands = [self.value(expr[key], dtype, width, w, env) for key in ("a", "b")]
        elif kind == "tirx.Call":
            name, args = ir.call(ref)
            require(name == "tirx.exp2" and len(args) == 1 and dtype == "float32",
                    f"unsupported value call {name} ({dtype}) at IR#{ref}")
            op, work_dtype = "exp2", dtype
            operands = [self.value(args[0], dtype, width, w, env)]
        else:
            raise ValueError(f"unsupported value expression {kind} at node {ref}")
        n = self.compute_value(w, op, work_dtype, tile[3], operands)
        if result_dtype:
            self.nodes[n].detail["to"] = result_dtype
            self.nodes[n].result_dtype = result_dtype
        return {n}, []

    def store(self, w, stmt, env):
        dest = self.vector(stmt, env)
        _, dtype, _, width = dest
        producers, slots = self.value(stmt["value"], dtype, width, w, env)
        self.store_value(w, dest, env["active"], producers, slots, stmt["value"])

    def store_value(self, w, dest, active, producers, slots, value_ref):
        ptr, dtype, starts, width = dest
        local = self.scope(ptr) == "local"
        if local and producers:
            # Attach the local destination to the instruction that produced the value.
            n, = producers
        elif local or not (producers or slots):
            kind = self.ir.kind(value_ref)
            op = "move" if slots else "fill"
            if kind == "tirx.Broadcast" and dtype == "float32":
                imm = self.ir.data(value_ref)["value"]
                if self.ir.data(imm)["value"] == 0:
                    op = "clear"
            n = self.add(w, op, tile=(0, 0, 1, width * len(starts), 0), dtype=dtype)
            if not local:
                producers = {n}
        if local:
            self.registers(w, n, reads=slots, writes=self.local(ptr, starts, width, dtype, active))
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

    def access_ptr(self, ref, mode, env, dtype="bfloat16"):
        name, args = self.ir.call(ref)
        require(name == "tirx.tvm_access_ptr" and len(args) == 5 and
                self.ir.scalar(args[4], env) == mode, "invalid intrinsic access pointer")
        annotation, _ = self.ir.call(args[0])
        require(annotation == "tirx.type_annotation" and self.ir.data(args[0])["dtype"] == dtype,
                f"expected {dtype} intrinsic pointer")
        return args[1], self.uniform(args[2], env), self.uniform(args[3], env)

    def shared_pointer(self, ref, scalar):
        """Normalize pointer expressions against their declared allocation and views."""
        if ref in self.shared_views:
            return self.shared_views[ref]
        require(self.ir.kind(ref) == "tirx.Call", "unknown dynamic shared pointer")
        name, args = self.ir.call(ref)
        require(name == "tirx.handle_add_byte_offset" and len(args) == 2, "unsupported shared pointer expression")
        parent = self.shared_pointer(args[0], scalar)
        base = parent.base + scalar(args[1])
        lower, limit = parent.bounds(self.ir.shared)
        require(lower <= base <= limit, f"derived TSM pointer at {base}B outside parent bounds=[{lower},{limit})")
        return SharedView(base, parent)

    def intrinsic(self, w, name, args, env, call_ref):
        ir, warp = self.ir, self.warps[w]
        def val(i):
            return self.uniform(args[i], env)
        if name == "tl.ppu_aiu_load":
            dest, offset, extent = self.access_ptr(args[0], 2, env)
            dim_bytes, dim_rows, width, height, pitch, x, y, swizzle, enable, prefetch = (
                val(i) for i in range(2, 12))
            require(ir.types.get(args[1]) == "bfloat16" and enable == 1
                    and min(width, height) > 0 and width % 2 == x % 2 == pitch % 2 == 0
                    and swizzle in (0, 1) and prefetch in (0, 64, 128, 256)
                    and 0 <= x <= dim_bytes - width and 0 <= y <= dim_rows - height
                    and pitch >= dim_bytes and width * height == extent * 2, "unsupported AIU rectangle")
            view = self.shared_pointer(dest, lambda expr: self.uniform(expr, env))
            lower, limit = view.bounds(ir.shared)
            shared_byte = view.base + offset * 2
            require(shared_byte % ELEMENT_BYTES["bfloat16"] == 0, "unaligned AIU BF16 destination")
            require(lower <= shared_byte <= limit - extent * 2,
                    f"AIU outside TSM bounds=[{lower},{limit})")
            n = self.add(w, "aiu_load", tensor=ir.tensors[args[1]],
                         tile=(y, x // 2, height, width // 2, pitch // 2),
                         copy_destination_byte=shared_byte,
                         detail=dict(shared_byte=shared_byte, swizzle=swizzle, prefetch=prefetch))
            starts = tuple(row * (pitch // 2) + x // 2 for row in range(y, y + height))
            limit = self.buffer_bytes.get(args[1])
            require(limit is None or (starts[-1] * 2 + width) <= limit, "AIU source outside global buffer")
            if args[1] not in ir.readonly:
                self.memory_dependencies(w, n, ByteAccess(("global", args[1]), starts, width // 2, 2, "R"))
            self.memory_dependencies(w, n, ByteAccess(("shared", 0), (shared_byte,), extent * 2, 1), write=True)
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
            require(val(1) == 4 and count == extent == 8 and
                    trans in (0, 1) and mode in (0, 1) and val(5) == 0, "unsupported ldmatrix encoding")
            view = self.shared_pointer(src, lambda expr: self.uniform(expr, env))
            offsets = fragment_offsets(view.base, offset, view.bounds(ir.shared), mode, trans,
                                       f"block={self.block} warp={w} {name} IR#{call_ref}")
            n = self.add(w, "tsm_fragment_load", tile=(0, 0, 1, count * 32, 0),
                         fragment_offsets=offsets,
                         detail=dict(transpose=bool(trans), swizzle=mode, trans_block=0, local_slot=slot,
                                     view_byte=view.base, offset_bf16=offset, model="x4_lane_words"))
            self.memory_dependencies(w, n, ByteAccess(("shared", 0), offsets, 1, 2))
            self.registers(w, n, writes=self.fragment_local(dst, slot, count, "bfloat16"))
            self.shared_traffic.add(n)
        elif name == "tirx.ptx_mma":
            require(tuple(val(i) for i in range(6)) == ("m16n16k16", "row", "col", "bf16", "bf16", "fp32")
                    and val(12) == 0, "unsupported MMA encoding")
            a = self.fragment_local(args[6], val(7), 8, "bfloat16")
            b = self.fragment_local(args[8], val(9), 8, "bfloat16")
            acc = self.fragment_local(args[10], val(11), 8, "float32")
            n = self.add(w, "mma", tile=(0, 0, 16, 16, 0), dtype="float32",
                         matrix_shape=(16, 16, 16), tensor=len(ir.params) + args[10], detail=dict(acc_slot=val(11)))
            self.registers(w, n, a + b + acc, acc)
        else:
            raise ValueError(f"unsupported intrinsic {name}")

    def active_warps(self, env, guards):
        threads = prod(self.thread_shape)
        for w in range(len(self.warps)):
            base = self.thread_values(32 * w)
            lane0 = {**env, **base, "warp_start": 32 * w, "warp_base": base, "lane_values": base}
            lane0["active"] = tuple(lane for lane in range(min(32, threads - 32*w)) if all(
                bool(self.ir.scalar(condition, self.lane_env(lane0, lane))) == branch
                for condition, branch in guards))
            if lane0["active"]:
                yield w, lane0

    def sync(self, scope, **detail):
        # A CTA rendezvous waits for ordinary shared accesses. AIU transfers
        # are made visible by their explicit wait groups.
        deps = {("D", n) for n in self.shared_traffic}
        for w in range(len(self.warps)):
            deps.update(self.prior(w))
        n = self.add(0, "sync", deps=deps, detail=dict(scope=scope, **detail))
        for warp in self.warps:
            warp.last = n
        self.shared_traffic.clear()

    def allreduce(self, stmt, active_warps):
        """Lower a scalar PPU AllReduce call across the participating warps."""
        ir, ref = self.ir, stmt["value"]
        name, args = ir.call(ref)
        if name != "tirx.call_extern" or not args or ir.kind(args[0]) != "tirx.StringImm":
            return False
        symbol = ir.scalar(args[0], {})
        if not symbol.startswith("tl::AllReduce<"):
            return False
        match = ALLREDUCE.fullmatch(symbol)
        require(match is not None and ir.data(ref)["dtype"] == "float32",
                f"unsupported PPU reduction {symbol} or dtype at IR#{ref}")
        reducer, span, stride, thread_offset = match.groups()
        span, stride, thread_offset = map(int, (span, stride, thread_offset))
        require(0 < stride <= span and span <= 1024 and span & (span - 1) == 0
                and stride & (stride - 1) == 0, f"invalid AllReduce span or stride at IR#{ref}")
        distances = []
        distance = span // 2
        while distance >= stride:
            distances.append(distance)
            distance //= 2
        cross_warp = bool(distances and distances[0] >= 32)
        require(len(args) == (3 if cross_warp else 2), f"invalid AllReduce operands at IR#{ref}")
        require(all(len(env["active"]) == 32 for _, env in active_warps),
                f"AllReduce requires full participating warps at IR#{ref}")
        dests = {w: self.vector(stmt, env) for w, env in active_warps}
        require(all((dtype, width) == ("float32", 1) for _, dtype, _, width in dests.values()),
                f"AllReduce requires one FP32 destination per lane at IR#{ref}")
        if cross_warp:
            require(self.thread_shape[1:] == (1, 1) and len(active_warps) == len(self.warps),
                    f"cross-warp AllReduce requires a uniform 1D CTA at IR#{ref}")
            workspace, rows = self.reduction_workspace(args[2], active_warps, distances, thread_offset)

        values = {w: self.value(args[1], "float32", 1, w, env) for w, env in active_warps}
        for distance in distances:
            detail = dict(reducer=reducer.lower(), xor=distance, ir=ref)
            if distance >= 32:
                exchanged = self.shared_exchange(workspace, rows, values, distance, detail)
            else:
                exchanged = {w: self.compute_value(w, "shuffle_xor", "float32", 32, [value], **detail)
                             for w, value in values.items()}
            values = {w: ({self.compute_value(w, REDUCER_OP[reducer], "float32", 32,
                                             [value, ({exchanged[w]}, ())], **detail)}, ())
                      for w, value in values.items()}
        for w, env in active_warps:
            self.store_value(w, dests[w], env["active"], *values[w], ref)
        return True

    def reduction_workspace(self, ref, active_warps, distances, thread_offset):
        workspaces = []
        for _, env in active_warps:
            ptr, offset, extent = self.access_ptr(ref, 3, env, "float32")
            view = self.shared_pointer(ptr, lambda expr: self.uniform(expr, env))
            lower, limit = view.bounds(self.ir.shared)
            base = view.base + offset * 4
            require(base % 4 == 0 and extent > 0 and lower <= base and base + extent * 4 <= limit,
                    f"AllReduce workspace outside TSM bounds=[{lower},{limit}) at IR#{ref}")
            workspaces.append((base, extent))
        require(len(set(workspaces)) == 1, f"AllReduce workspace varies across warps at IR#{ref}")
        base, extent = workspaces[0]
        rows = {w: tuple(range(env["warp_start"] - thread_offset, env["warp_start"] - thread_offset + 32))
                for w, env in active_warps}
        participants = {thread for indices in rows.values() for thread in indices}
        require(min(participants) >= 0 and max(participants) < extent and all(
            thread ^ distance in participants for distance in distances if distance >= 32 for thread in participants),
            f"AllReduce partner or thread outside workspace at IR#{ref}")
        return SharedView(base, declared_bytes=extent * 4), rows

    def shared_exchange(self, workspace, rows, values, distance, detail):
        self.sync("shared.dyn", phase="before_store", **detail)
        for w, (producers, slots) in values.items():
            n = self.shared_memory(w, workspace, "float32", rows[w], 1, True,
                                   (("D", p) for p in producers))
            self.nodes[n].detail.update(detail)
            self.registers(w, n, reads=slots)
        self.sync("shared.dyn", phase="before_load", **detail)
        exchanged = {}
        for w, indices in rows.items():
            n = self.shared_memory(w, workspace, "float32", tuple(i ^ distance for i in indices), 1, False)
            self.nodes[n].detail.update(detail)
            exchanged[w] = n
        return exchanged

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
            self.walk(stmt["then_case"], dict(env), guards + ((stmt["condition"], True),))
            if stmt["else_case"]:
                self.walk(stmt["else_case"], dict(env), guards + ((stmt["condition"], False),))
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
            scope = self.scope(ptr)
            element_bytes = STORAGE_BYTES.get(buf["dtype"])
            if element_bytes and not ir.data(buf["strides"]) and ir.scalar(buf["elem_offset"], env) == 0:
                size = prod(ir.scalar(dim, env) for dim in ir.data(buf["shape"])) * element_bytes
                if kind == "tirx.AllocBuffer" or ptr not in self.buffer_bytes:
                    self.buffer_bytes[ptr] = size
            else:
                size = None
            if scope != "shared.dyn":
                return
            is_alloc = kind == "tirx.AllocBuffer"
            if is_alloc:
                require(self.shared_allocation in (None, ptr), "expected merged dynamic shared allocation")
                self.shared_allocation = ptr
                self.shared_views[ptr] = SharedView(0)
            elif ptr == self.shared_allocation or ptr not in self.shared_views:
                return
            if size is not None:
                view = self.shared_views[ptr]
                view.declared_bytes = max(size, view.declared_bytes or 0)
        elif kind == "tirx.Bind":
            var = stmt["var"]
            if ir.data(var)["dtype"] != "handle":
                lexical = {key: value for key, value in env.items() if key not in self.thread_vars.values()}
                env[var] = ScalarBinding(stmt["value"], lexical)
                return
            require(not guards, "conditional pointer binding")
            # These named views are block-wide. A thread-dependent binding needs
            # per-lane views; evaluating it at the traversal's lane zero loses addresses.
            block_env = {key: value for key, value in env.items() if key not in self.thread_vars.values()}
            source = self.shared_pointer(stmt["value"], lambda expr: ir.scalar(expr, block_env))
            name = ir.data(ir.data(var)["name"])
            alignment = ir.shared_alignment.get(name, 1)
            require(alignment > 0 and source.base % alignment == 0,
                    f"shared view {name} at {source.base}B requires {alignment}B alignment")
            self.shared_views[var] = SharedView(source.base, source)
        elif kind in ("tirx.Evaluate", "tirx.BufferStore"):
            require(any(ref in env for ref in self.thread_vars.values()), "operation outside thread binding")
            active_warps = list(self.active_warps(env, guards))
            if not active_warps:
                return
            if kind == "tirx.Evaluate":
                name, args = ir.call(stmt["value"])
                if name == "tl.ppu_aiu_load":
                    flags = ir.mapping(ir.data(stmt["value"])["annotations"])
                    flag = flags.get("no_implicit_async_commit_wait")
                    require(flag is not None and ir.scalar(flag, env) == 1,
                            "expected AIU loads with explicit commit/wait")
                if name == "tirx.tvm_storage_sync":
                    scope = ir.scalar(args[0], env)
                    require(sum(len(lane0["active"]) for _, lane0 in active_warps) == prod(self.thread_shape),
                            "divergent CTA barrier")
                    require(scope in ("shared", "shared.dyn"), f"unsupported sync scope {scope}")
                    self.sync(scope)
                    return
            elif ir.kind(stmt["value"]) == "tirx.Call" and self.allreduce(stmt, active_warps):
                return
            for w, lane0 in active_warps:
                active = lane0["active"]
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
    return (nx * ny * nz, warps, ir.shared), nodes


def serialize(launch, nodes, register_bytes=None):
    require(register_bytes is None or register_bytes >= 0, "negative register allocation")
    budget = -1 if register_bytes is None else register_bytes
    lines = ["GTSIM_PPU15_DAG_V4 " + " ".join(map(str, (*launch, budget)))]
    for i, n in enumerate(nodes):
        row = ["node", i, n.block, n.warp, n.op, n.dtype, n.tensor, *n.tile, len(n.lanes), *n.lanes]
        if n.op == "tsm_fragment_load":
            row.extend(n.fragment_offsets)
        row.append(len(n.deps))
        for edge in sorted(n.deps):
            row.extend(edge)
        if n.copy_destination_byte is not None:
            row.extend(("copy", n.copy_destination_byte))
        elif n.result_dtype is not None:
            row.extend(("convert", n.result_dtype))
        elif n.matrix_shape:
            row.extend(("matrix", *n.matrix_shape, "bfloat16", n.dtype))
        else:
            row.append("-")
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
