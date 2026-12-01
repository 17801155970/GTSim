#!/usr/bin/env python3
"""Import a statically shaped PPU 1.5 device TIR module and run its GTSim DAG."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
import gzip
import hashlib
from itertools import islice
import json
from math import prod
import operator
from pathlib import Path
from time import perf_counter
import re
import shutil
import subprocess
import sys
import tempfile
from gtsim_ranges import Dependencies, RegisterDependencies, Span, memory_footprint
from gtsim_scalar import ScalarEvaluator
from gtsim_cache import (cache_lookup, describe_artifact, distinct_paths, export_artifact, identity_key,
                        module_versions, publish_cache, sidecar)
from gtsim_perf import collect_build, host_info, measured_build, peak_rss, run_native
from gtsim_templates import coordinates, translation_plan

INTEGER_TYPES = {f"{prefix}int{bits}": (1 << bits, bool(prefix))
                 for prefix in ("", "u") for bits in (8, 16, 32, 64)}
ELEMENT_BITS = {"bool": 8, "float16": 16, "bfloat16": 16, "float32": 32, "float64": 64, "custom[tfloat32]": 32,
                "float8_e4m3": 8, "float8_e8m0fnu": 8, "float4_e2m1fn": 4,
                **{name: modulus.bit_length() - 1 for name, (modulus, _) in INTEGER_TYPES.items()}}
ELEMENT_BYTES = {dtype: bits // 8 for dtype, bits in ELEMENT_BITS.items() if bits % 8 == 0}
BINARY_VALUES = {f"tirx.{op.title()}": op for op in ("add", "sub", "mul", "max", "min", "div")}
BINARY_VALUES.update({"tirx.FloorDiv": "idiv", "tirx.FloorMod": "imod"})
COMPARE = {"tirx.LT", "tirx.LE", "tirx.GT", "tirx.GE", "tirx.EQ", "tirx.NE"}
BIT_OPERATORS = {"tirx.bitwise_and": operator.and_, "tirx.bitwise_or": operator.or_,
                 "tirx.bitwise_xor": operator.xor, "tirx.shift_left": operator.lshift,
                 "tirx.shift_right": operator.rshift}
FLOAT_CALLS = {"tirx.exp2": ("exp2", 1), "tirx.exp": ("exp", 1), "tirx.fma": ("fma", 3),
              "tirx.rsqrt": ("rsqrt", 1), "tirx.log2": ("log2", 1),
              "tl.abs2": ("abs", 1), "tl.max2": ("max", 2)}
ALLREDUCE = re.compile(r"tl::AllReduce<tl::(Sum|Max|Min)Op,\s*(\d+),\s*(\d+),\s*(\d+)>::run")
REDUCER_OP = {"Sum": "add", "Max": "max", "Min": "min"}
MMA = {("m16n16k16", "bf16"): ("mma", "bfloat16", (16, 16, 16)),
       ("m16n16k16", "fp16"): ("mma_fp16", "float16", (16, 16, 16)),
       ("m16n16k8", "tf32"): ("mma_tf32", "custom[tfloat32]", (16, 16, 8)),
       ("m16n16k32", "e4m3"): ("mma_fp8", "float8_e4m3", (16, 16, 32))}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dtype_shape(dtype):
    base, sep, lanes = dtype.rpartition("x")
    return (base, int(lanes)) if sep and lanes.isdecimal() else (dtype, 1)


def packed_bytes(starts, width, dtype):
    bits = ELEMENT_BITS[dtype]
    return tuple(start * bits // 8 for start in starts), tuple(
        ((start + width) * bits + 7) // 8 - start * bits // 8 for start in starts)


def typed_integer(value, dtype):
    if dtype == "bool":
        return bool(value)
    require(dtype in INTEGER_TYPES, f"unsupported scalar integer type {dtype}")
    modulus, unsigned = INTEGER_TYPES[dtype]
    value %= modulus
    return value - modulus if not unsigned and value >= modulus // 2 else value


class UnknownScalar(ValueError):
    pass


class TIR:
    """Read the indexed TVM-FFI serialization without loading a device SDK."""
    binary = {"tirx.Add": operator.add, "tirx.Mul": operator.mul, "tirx.Sub": operator.sub,
              "tirx.FloorDiv": operator.floordiv, "tirx.FloorMod": operator.mod,
              "tirx.LT": operator.lt, "tirx.LE": operator.le, "tirx.GT": operator.gt,
              "tirx.GE": operator.ge, "tirx.EQ": operator.eq, "tirx.NE": operator.ne,
              "tirx.And": operator.and_, "tirx.Or": operator.or_}

    def __init__(self, document, inputs=None, kernel=None):
        self.nodes = document["nodes"]
        root = self.data(document["root_index"], "ir.IRModule")
        functions = self.data(root["functions"], "ffi.Map")
        if kernel is not None:
            functions = [ref for i in range(0, len(functions), 2)
                         if self.data(self.data(functions[i], "ir.GlobalVar")["name_hint"]) == kernel
                         for ref in functions[i:i+2]]
        require(len(functions) == 2, "expected one device PrimFunc; select --kernel or use a launch manifest")
        fn = self.data(functions[1], "tirx.PrimFunc")
        self.kernel = self.data(self.data(functions[0], "ir.GlobalVar")["name_hint"])
        self.body = fn["body"]
        self.params = self.data(fn["params"], "ffi.Array")
        self.tensors = {}
        self.types = {}
        self.input_values, self.bindings = {}, {}
        inputs = {} if inputs is None else dict(inputs)
        for i, param in enumerate(self.params):
            decl = self.data(param, "tirx.Var")
            name = self.data(decl["name"])
            annotation = decl["type_annotation"]
            if self.kind(annotation) == "ir.PrimType":
                dtype = self.data(annotation)["dtype"]
                require(dtype in INTEGER_TYPES, f"unsupported scalar parameter {name}: {dtype}")
                require(name in inputs, f"missing integer scalar kernel parameter {name}; pass --inputs")
                self.bindings[param] = self.checked_input(inputs.pop(name), dtype, name)
                continue
            pointer = self.data(annotation, "ir.PointerType")
            dtype = self.data(pointer["element_type"])["dtype"]
            require(dtype in ELEMENT_BITS and self.data(pointer["storage_scope"]) == "global",
                    f"unsupported kernel parameter: expected a supported global pointer, got {dtype}")
            self.types[param] = dtype
            self.tensors[param] = i
            if name in inputs:
                values = inputs.pop(name)
                require(dtype in INTEGER_TYPES and isinstance(values, list), f"expected a flat integer tensor for {name}")
                self.input_values[param] = tuple(self.checked_input(v, dtype, name) for v in values)
        require(not inputs, f"unknown kernel input names: {', '.join(inputs)}")
        attrs = self.mapping(self.data(fn["attrs"])["__dict__"])
        align = attrs.get("tl.smem_alignment_map")
        self.shared_alignment = {name: self.scalar(value, {}) for name, value in self.mapping(align).items()} if align else {}
        target = self.data(attrs["target"], "target.Target")
        target_attrs = self.mapping(target["attrs"])
        require(self.data(target["kind"]) == "ppu" and self.data(target_attrs["arch"]) == "ppu_15"
                and self.data(target_attrs["thread_warp_size"]) == 32, "expected target ppu_15, warp size 32")
        self.launch = {k: self.scalar(v, self.bindings) for k, v in self.mapping(attrs["thread_extent"]).items()}
        self.shared = self.scalar(attrs["dyn_shared_memory_buf"], self.bindings) if "dyn_shared_memory_buf" in attrs else 0
        self.readonly = {self.params[self.scalar(idx, {})] for idx in
                         (self.data(attrs["tl.readonly_param_indices"]) if "tl.readonly_param_indices" in attrs else [])}
        require(self.input_values.keys() <= self.readonly, "integer input data must be read-only")
        self.swizzle = None
        for ref in self.statements(self.body):
            entry = self.nodes[ref]
            if entry["type"] == "tirx.AttrStmt" and self.data(entry["data"]["attr_key"]) == "threadblock_swizzle_pattern":
                op, args = self.call(entry["data"]["value"])
                require(op == "tirx.tvm_tuple" and len(args) == 2 and self.swizzle is None,
                        "invalid CTA swizzle declaration")
                mode, panel = (self.scalar(arg, {}) for arg in args)
                require(mode == "rasterization2DRow" and panel > 0, f"unsupported CTA swizzle {mode}")
                self.swizzle = panel

    def statements(self, ref):
        """Visit only this PrimFunc's statements, never sibling kernels' attributes."""
        yield ref
        data = self.data(ref)
        if self.kind(ref) == "tirx.SeqStmt":
            children = self.data(data["seq"])
        else:
            children = [data[key] for key in ("body", "then_case", "else_case") if data.get(key)]
        for child in children:
            yield from self.statements(child)

    @staticmethod
    def checked_input(value, dtype, name):
        require(type(value) is int and typed_integer(value, dtype) == value,
                f"invalid {dtype} kernel input {name}: {value}")
        return value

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
            if ref not in env:
                raise UnknownScalar(f"unbound or dynamic scalar {self.data(data['name'])}")
            value = env[ref]
            if isinstance(value, ScalarBinding):
                thread = env.get("warp_start", 0) + env.get("lane", 0)
                if thread in value.values:
                    if "address_reads" in env:
                        env["address_reads"].update(value.slots[thread])
                    index = env.get("vector_index", 0)
                    require(0 <= index < len(value.values[thread]), "bound vector index outside value")
                    result = value.values[thread][index]
                    if isinstance(result, UnknownScalar):
                        raise result
                    return result
                context = {key: env[key] for key in ("lane_values", "warp_base", "lane", "read_integer",
                                                       "address_reads", "vector_index", "warp_start", "active") if key in env}
                value = self.scalar(value.expr, {**value.env, **context, **context.get("lane_values", {})})
            return typed_integer(value, dtype_shape(data["dtype"])[0])
        if kind in ("tirx.And", "tirx.Or"):
            a = bool(self.scalar(data["a"], env))
            return (a and bool(self.scalar(data["b"], env))) if kind == "tirx.And" else (a or bool(self.scalar(data["b"], env)))
        if kind == "tirx.Not":
            return not self.scalar(data["a"], env)
        if kind in self.binary:
            result = self.binary[kind](self.scalar(data["a"], env), self.scalar(data["b"], env))
            dtype = data.get("dtype", "bool" if isinstance(result, bool) else "int32")
            return typed_integer(result, dtype_shape(dtype)[0])
        if kind == "tirx.Cast":
            dtype = dtype_shape(data["dtype"])[0]
            if dtype in INTEGER_TYPES or dtype == "bool":
                return typed_integer(self.scalar(data["value"], env), dtype)
        if kind == "tirx.Broadcast":
            return self.scalar(data["value"], {**env, "vector_index": 0})
        if kind == "tirx.BufferLoad" and "lane" in env and "read_integer" in env:
            return env["read_integer"](data, env)
        if kind == "tirx.Call":
            name, args = self.call(ref)
            if name == "tl.ppu_to_uniform_b32" and "warp_base" in env:
                return typed_integer(self.scalar(args[0], {**env, **env["warp_base"], "lane": 0, "lane_values": env["warp_base"]}),
                                     data["dtype"])
            if name == "tirx.if_then_else" and len(args) == 3:
                return self.scalar(args[1] if self.scalar(args[0], env) else args[2], env)
            if name in BIT_OPERATORS:
                dtype = dtype_shape(data["dtype"])[0]
                return typed_integer(BIT_OPERATORS[name](*(self.scalar(arg, env) for arg in args)), dtype)
        raise UnknownScalar(f"unsupported scalar expression {kind} at node {ref}")


@dataclass
class ScalarBinding:
    expr: int
    env: dict
    values: dict = field(default_factory=dict)
    slots: dict = field(default_factory=dict)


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
    copy_destination_lanes: tuple = ()
    result_dtype: str = None
    conversion_pack: int = 0
    matrix_shape: tuple = ()
    matrix_input: str = "bfloat16"
    lowered_vector: bool = False
    execution_ranges: tuple = ()
    execution_groups: tuple = ()
    logical_matrix: bool = False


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


def fragment_offsets(view, offset, bounds, mode, transpose, context, *, trans_block=False):
    try:
        return fragment_geometry(view, offset, bounds, mode, transpose, trans_block)
    except ValueError as error:
        raise ValueError(f"{context}: {error}") from error


@lru_cache(maxsize=512)
def fragment_geometry(view, offset, bounds, mode, transpose, trans_block=False):
    """BF16 x4 within one TileLang half/full-bank column panel."""
    pitch = 64 if mode == 0 else 32  # BF16 elements
    base = view + 2 * offset
    lower, limit = bounds
    where = (f"view_base={view}B offset={offset} BF16 base={base}B "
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
            if trans_block:
                matrix = (0, 2, 1, 3)[matrix]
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


class RegisterPressure:
    """Sweep logical byte lifetimes using read-before-write phases per operation."""

    def __init__(self):
        self.changes = defaultdict(lambda: [0] * 32)
        self.temporaries = {}
        self.temporary_uses = {}

    def interval(self, lane, size, start, end):
        self.changes[start][lane] += size
        self.changes[end][lane] -= size

    def lane_interval(self, lanes, size, start, end):
        first, last = self.changes[start], self.changes[end]
        for lane in lanes:
            first[lane] += size
            last[lane] -= size

    def define_temporary(self, index, active, bits_per_lane):
        self.temporaries[index] = (active, (bits_per_lane + 7) // 8)

    def use_temporaries(self, index, producers):
        for producer in producers:
            self.temporary_uses[producer] = max(index, self.temporary_uses.get(producer, index))

    def bind_local(self, index):
        # A producer attached directly to a local destination defines one value.
        self.temporaries.pop(index, None)

    def peak_bytes(self):
        for index, (active, size) in self.temporaries.items():
            start = 2 * index + 1
            end = max(start + 1, 2 * self.temporary_uses.get(index, index) + 1)
            for lane in active:
                self.interval(lane, size, start, end)
        self.temporaries.clear()
        self.temporary_uses.clear()
        live = [0] * 32
        peak = 0
        for phase in sorted(self.changes):
            live = [before + delta for before, delta in zip(live, self.changes[phase])]
            peak = max(peak, max(live))
        return peak


class Warp:
    def __init__(self, estimate_registers=False):
        self.last = None
        self.pending = []
        self.groups = deque()
        self.register_dependencies = RegisterDependencies()
        self.memory_dependencies = Dependencies()
        self.integer_values = {}
        self.pressure = RegisterPressure() if estimate_registers else None


class Block:
    def __init__(self, ir, block, coords, warps, nodes, *, estimate_registers=False):
        self.ir, self.block, self.coords, self.nodes = ir, block, coords, nodes
        self.warps = [Warp(estimate_registers) for _ in range(warps)]
        self.shared_views = {}
        self.shared_allocation = None
        self.allocation_bytes = {}
        self.barrier_traffic = set()
        self.thread_vars = {}
        self.thread_coordinates = {}
        self.binding_sequence = 0
        # IR descriptors are immutable during one Block build. Values obtained
        # from its changing environment are never retained here.
        self.buffer_layouts = {}
        self.local_geometry = {}
        self.thread_shape = tuple(ir.launch.get(f"threadIdx.{axis}", 1) for axis in "xyz")

    def thread_values(self, linear):
        if linear in self.thread_coordinates:
            return self.thread_coordinates[linear]
        x, y, _ = self.thread_shape
        coords = (linear % x, linear // x % y, linear // (x * y))
        values = {self.thread_vars[axis]: value for axis, value in zip("xyz", coords) if axis in self.thread_vars}
        self.thread_coordinates[linear] = values
        return values

    def lane_env(self, env, lane):
        values = self.thread_values(env["warp_start"] + lane)
        return {**env, **values, "lane_values": values, "lane": lane}

    def prior(self, w):
        i = self.warps[w].last
        if i is None:
            return set()
        op = self.nodes[i].op
        # AIU enqueue releases the issuing warp. A wait/sync releases it on completion.
        event = "A" if op in ("aiu_load", "cp_async") else "D" if op in ("sync", "wait", "commit") else "I"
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
        # Read-before-write preserves read/modify/write lifetimes. The write
        # removes this node's own read entry, without introducing a self edge.
        for spans, write in ((reads, False), (writes, True)):
            self.nodes[index].deps.update(warp.register_dependencies.access(
                spans, index, write=write, pressure=warp.pressure))

    def local(self, ptr, starts, count, dtype, lanes):
        limit = self.allocation_bytes.get(ptr)
        require(self.scope(ptr) == "local" and limit is not None, "expected a declared local allocation")
        require(0 <= min(starts) and (max(starts) + count) * ELEMENT_BITS[dtype] <= limit * 8,
                f"local operand outside allocation: element offsets {min(starts)}..{max(starts) + count - 1} "
                f"of {dtype}, per-lane extent {limit}B")
        key = (ptr, tuple(starts), count, dtype, tuple(lanes), limit)
        spans = self.local_geometry.get(key)
        if spans is None:
            offsets, sizes = packed_bytes(starts, count, dtype)
            spans = tuple(Span(("local", ptr, lane), start, start + size)
                          for lane, start, size in zip(lanes, offsets, sizes))
            if len(self.local_geometry) >= 4096:
                self.local_geometry.clear()
            self.local_geometry[key] = spans
        return spans

    def fragment_local(self, ptr, start, count, dtype):
        return self.local(ptr, (start,) * 32, count, dtype, range(32))

    def scope(self, ptr):
        pointer = self.ir.data(self.ir.data(ptr)["type_annotation"], "ir.PointerType")
        return self.ir.data(pointer["storage_scope"])

    def check_global_range(self, ptr, dtype, starts, width):
        limit = self.allocation_bytes.get(ptr)
        end_bits = (max(starts) + width) * ELEMENT_BITS[dtype]
        require(min(starts) >= 0 and (limit is None or end_bits <= limit * 8),
                "access outside global allocation")

    def buffer_layout(self, ref):
        if ref not in self.buffer_layouts:
            buf = self.ir.data(ref, "tirx.Buffer")
            shape = tuple(self.ir.data(buf["shape"]))
            strides = tuple(self.ir.data(buf["strides"]))
            def constants(refs):
                if all(self.ir.kind(r) == "ir.IntImm" for r in refs):
                    return tuple(self.ir.scalar(r, {}) for r in refs)
                return None
            static_shape = constants(shape)
            static_strides = constants(strides) if strides else (
                tuple(prod(static_shape[i+1:]) for i in range(len(shape))) if static_shape is not None else None)
            self.buffer_layouts[ref] = (buf, shape, strides, static_shape, static_strides,
                                       constants((buf["elem_offset"],)), dtype_shape(buf["dtype"]))
        return self.buffer_layouts[ref]

    def vector(self, access, env):
        ir = self.ir
        buf, shape_refs, stride_refs, static_shape, static_strides, static_offset, dtype_pack = self.buffer_layout(access["buffer"])
        require(not access["predicate"], "unsupported inline BufferLoad/Store predicate")
        indices = ir.data(access["indices"])
        shape = static_shape if static_shape is not None else tuple(ir.scalar(dim, env) for dim in shape_refs)
        require(len(indices) == len(shape) and shape, "buffer index rank mismatch")
        strides = static_strides if static_strides is not None else (tuple(ir.scalar(s, env) for s in stride_refs) if stride_refs
                   else tuple(prod(shape[i+1:]) for i in range(len(shape))))
        element_offset = static_offset[0] if static_offset is not None else ir.scalar(buf["elem_offset"], env)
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
            index_env = {**env, "vector_index": 0}
            if isinstance(ir.scalar, ScalarEvaluator) and ir.scalar.lane_invariant(index, index_env, self.thread_vars.values()):
                axis = (ir.scalar(index, index_env),) * len(env["active"])
            else:
                axis = tuple(ir.scalar(index, self.lane_env(index_env, lane)) for lane in env["active"])
            require(count > 0 and min(axis) >= 0 and max(axis) + count <= extent, "vector outside buffer")
            bases.append(axis)
        starts = tuple(element_offset + sum(i*s for i,s in zip(coords,strides)) for coords in zip(*bases))
        pointer, (dtype, pack) = buf["data"], dtype_pack
        require(dtype in ELEMENT_BITS, f"unsupported buffer dtype {dtype}")
        starts, width = tuple(start * pack for start in starts), width * pack
        if pointer in ir.tensors:
            require(ir.types[pointer] == dtype, "unsupported reinterpreted global buffer")
            self.check_global_range(pointer, dtype, starts, width)
        return pointer, dtype, starts, width

    def read_integer(self, access, env):
        lane, index = env["lane"], env.get("vector_index", 0)
        ptr, dtype, starts, width = self.vector(access, {**env, "active": (lane,)})
        if dtype not in INTEGER_TYPES:
            raise UnknownScalar(f"cannot resolve a {dtype} tensor value as integer control")
        require(0 <= index < width, "integer read outside vector")
        offset = starts[0] + index
        slots = env.get("address_reads")
        if ptr in self.ir.tensors:
            require(slots is None, "stage an integer tensor load in local storage before using it as an index")
            if ptr not in self.ir.input_values:
                name = self.ir.data(self.ir.data(ptr)["name"])
                raise UnknownScalar(f"missing integer tensor data for {name}; pass --inputs")
            data = self.ir.input_values[ptr]
            require(offset < len(data), "integer tensor input is shorter than the accessed offset")
            return data[offset]
        require(self.scope(ptr) == "local", "integer control requires local or read-only global values")
        if slots is not None:
            slots.update(self.local(ptr, (offset,), 1, dtype, (lane,)))
        value = self.warps[env["warp_start"] // 32].integer_values.get((ptr, lane, offset))
        if isinstance(value, UnknownScalar):
            raise value
        if value is None:
            raise UnknownScalar("undefined local integer value in index or control expression")
        return value

    def remember_integers(self, w, dest, value_ref, env):
        ptr, dtype, starts, width = dest
        if dtype not in INTEGER_TYPES or self.scope(ptr) != "local":
            return
        values = {}
        for lane, start in zip(env["active"], starts):
            lane_env = self.lane_env(env, lane)
            for index in range(width):
                try:
                    value = self.ir.scalar(value_ref, {**lane_env, "vector_index": index})
                except UnknownScalar as error:
                    value = UnknownScalar(str(error))
                values[ptr, lane, start + index] = value
        self.warps[w].integer_values.update(values)

    def memory_dependencies(self, w, n, access, write=False):
        # Physical byte intervals preserve aliases through all views and dtypes.
        spans = memory_footprint(access.space, access.starts, access.width, access.element_bytes)
        self.nodes[n].deps.update(self.warps[w].memory_dependencies.access(
            spans, n, write=write, release=access.release, normalized=True))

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
        self.barrier_traffic.add(n)
        if ptr not in ir.readonly:
            node = self.nodes[n]
            self.memory_dependencies(w, n, ByteAccess(space, node.lanes, node.tile[3] // len(node.lanes),
                                                      ELEMENT_BYTES[node.dtype]), write)
        return n

    def transfer(self, w, op, tensor, dtype, starts, width, deps):
        detail = {}
        if dtype not in ELEMENT_BYTES:
            offsets, sizes = packed_bytes(starts, width, dtype)
            require(len(set(sizes)) == 1, "packed transfer requires the same byte footprint per active lane")
            if op in ("store", "shared_store"):
                require(all(start * ELEMENT_BITS[dtype] % 8 == 0 for start in starts)
                        and width * ELEMENT_BITS[dtype] % 8 == 0, "partial-byte packed store requires read-modify-write")
            detail = dict(logical_dtype=dtype, logical_elements=len(starts) * width)
            starts, width, dtype = offsets, sizes[0], "uint8"
        return self.add(w, op, tensor=tensor, tile=(0, 0, 1, len(starts) * width, 0),
                        lanes=starts, deps=set(deps), dtype=dtype, detail=detail)

    def shared_memory(self, w, view, dtype, starts, width, write, deps=()):
        bits = ELEMENT_BITS[dtype]
        lower, limit = view.bounds(self.ir.shared)
        require(view.base * 8 % bits == 0, "unaligned TSM view")
        starts = tuple(view.base * 8 // bits + start for start in starts)
        require(lower * 8 <= min(starts) * bits and (max(starts) + width) * bits <= limit * 8,
                f"access outside TSM bounds=[{lower},{limit})")
        op = "shared_store" if write else "shared_load"
        n = self.transfer(w, op, 0, dtype, starts, width, deps)
        self.barrier_traffic.add(n)
        node = self.nodes[n]
        self.memory_dependencies(w, n, ByteAccess(("shared", 0), node.lanes, node.tile[3] // len(node.lanes),
                                                  ELEMENT_BYTES[node.dtype]), write)
        return n

    def describe_vector(self, n, elements, active, result_dtype):
        self.nodes[n].lowered_vector = True
        self.nodes[n].result_dtype = result_dtype
        self.nodes[n].detail.update(active_mask=hex(sum(1 << lane for lane in active)),
                                   elements_per_lane=elements // len(active), execution_scope="warp_command")

    def compute_value(self, w, op, dtype, elements, operands, *, active, result_dtype=None, **detail):
        deps = {("D", p) for producers, _ in operands for p in producers}
        slots = [slot for _, reads in operands for slot in reads]
        n = self.add(w, op, tile=(0, 0, 1, elements, 0), dtype=dtype, deps=deps, detail=detail)
        self.describe_vector(n, elements, active, result_dtype or dtype)
        self.registers(w, n, reads=slots)
        if (pressure := self.warps[w].pressure) is not None:
            pressure.use_temporaries(n, (producer for _, producer in deps))
            pressure.define_temporary(n, active, ELEMENT_BITS[result_dtype or dtype] * (elements // len(active)))
        return n

    def expression_operand(self, ref, w, env):
        dtype, width = dtype_shape(self.ir.data(ref)["dtype"])
        return self.value(ref, dtype, width, w, env)

    def materialize_value(self, w, operand, dtype, width, active):
        """Reuse an expression result; copy when capturing mutable local slots."""
        producers, slots = operand
        if len(producers) == 1 and not slots:
            return next(iter(producers))
        return self.compute_value(w, "move", dtype, width * len(active), [operand], active=active)

    def call_value(self, ref, dtype, width, w, env):
        ir = self.ir
        name, args = ir.call(ref)
        elements = len(env["active"]) * width

        def emit(op, inputs):
            return ({self.compute_value(w, op, dtype, elements, inputs, active=env["active"])}, ())

        def operands():
            return [self.expression_operand(arg, w, env) for arg in args]

        if name == "tl.infinity":
            require(len(args) == 1 and ir.scalar(args[0], {}) == dtype, "invalid infinity constant")
            return set(), []
        if name == "tirx.reinterpret":
            source, lanes = dtype_shape(ir.data(args[0])["dtype"])
            require(len(args) == 1 and ELEMENT_BITS[source] * lanes == ELEMENT_BITS[dtype] * width,
                    "reinterpret changes storage width")
            return self.expression_operand(args[0], w, env)
        if name == "tl.clamp" and len(args) == 3:
            x, lower, upper = operands()
            return emit("min", [emit("max", [x, lower]), upper])
        if name == "tirx.sigmoid" and len(args) == 1 and dtype == "float32":
            neg = emit("sub", operands())
            exponential = emit("exp", [neg])
            denom = emit("add", [exponential])
            return emit("div", [denom])
        if name == "tirx.if_then_else" and len(args) == 3:
            return self.conditional_value(*args, dtype, width, w, env, short_circuit=True)
        if name in BIT_OPERATORS and len(args) == 2 and dtype in INTEGER_TYPES:
            return emit("shift" if name.startswith("tirx.shift_") else "bitwise", operands())
        require(name in FLOAT_CALLS and len(args) == FLOAT_CALLS[name][1] and
                dtype in ({"float16", "float32"} if name in ("tirx.exp", "tirx.exp2", "tirx.rsqrt", "tirx.log2") else
                          {"float16", "bfloat16", "float32", "float64"}),
                f"unsupported value call {name} ({dtype}) at IR#{ref}")
        require(all(dtype_shape(ir.data(arg)["dtype"])[0] == dtype for arg in args),
                f"mixed-precision call {name} requires explicit casts")
        return emit(FLOAT_CALLS[name][0], operands())

    def conditional_value(self, condition, then, otherwise, dtype, width, w, env, *, short_circuit):
        control = self.expression_operand(condition, w, env)
        operands = [control]
        # TIR if_then_else can suppress evaluating a memory operand. Select is
        # eager, and its operands follow the ordinary expression rules.
        if short_circuit:
            lanes = tuple(env["active"])
            try:
                taken = tuple(lane for lane in lanes if self.ir.scalar(condition, self.lane_env(env, lane)))
                masks = (taken, tuple(lane for lane in lanes if lane not in taken))
            except UnknownScalar as error:
                if any(self.has_memory_read(ref) for ref in (then, otherwise)):
                    raise ValueError(f"cannot resolve conditional memory access: {error}") from error
                masks = (lanes, lanes)
        else:
            masks = (env["active"], env["active"])
        ctrl_deps = set(env.get("control_deps", ())) | {("D", n) for n in control[0]}
        for ref, active in zip((then, otherwise), masks):
            if active:
                branch = {**env, "active": active}
                if short_circuit:
                    branch["control_deps"] = ctrl_deps
                    branch["predicate_slots"] = set(env.get("predicate_slots", ())) | set(control[1])
                operands.append(self.value(ref, dtype, width, w, branch))
        n = self.compute_value(w, "select", dtype, len(env["active"]) * width, operands, active=env["active"])
        return {n}, []

    def has_memory_read(self, ref, *, include_local=False, env=None):
        ir = self.ir
        kind, data = ir.kind(ref), ir.data(ref)
        if kind == "tirx.Var" and env is not None:
            binding = env.get(ref)
            return isinstance(binding, ScalarBinding) and bool(binding.slots)
        if kind == "tirx.BufferLoad":
            return include_local or self.scope(ir.data(data["buffer"])["data"]) != "local"
        if kind == "tirx.Call":
            refs = ir.call(ref)[1]
        elif kind == "tirx.Shuffle":
            refs = ir.data(data["vectors"])
        elif kind in ("tirx.Cast", "tirx.Broadcast", "tirx.Not"):
            refs = (data["a" if kind == "tirx.Not" else "value"],)
        elif kind in BINARY_VALUES or kind in ir.binary:
            refs = (data["a"], data["b"])
        elif kind == "tirx.Select":
            refs = (data["condition"], data["true_value"], data["false_value"])
        else:
            return False
        return any(self.has_memory_read(child, include_local=include_local, env=env) for child in refs)

    def value(self, ref, dtype, width, w, env):
        """Return producer nodes and local slots read by a scalar or vector expression."""
        ir = self.ir
        kind, expr = ir.kind(ref), ir.data(ref)
        actual = expr.get("dtype")
        expected = dtype if width == 1 else f"{dtype}x{width}"
        require(actual == expected, f"expected {expected}, got {actual} in {kind}")
        tile = (0, 0, 1, len(env["active"]) * width, 0)
        if kind == "tirx.BufferLoad":
            address_reads = set(env.get("predicate_slots", ()))
            ptr, typ, starts, count = self.vector(expr, {**env, "address_reads": address_reads})
            require((typ, count) == (dtype, width), "load shape/type mismatch")
            if self.scope(ptr) == "local":
                return set(), [*address_reads, *self.local(ptr, starts, width, dtype, env["active"])]
            n = self.memory(w, ptr, dtype, starts, width, False, env.get("control_deps", ()))
            self.registers(w, n, reads=address_reads)
            if (pressure := self.warps[w].pressure) is not None:
                pressure.define_temporary(n, env["active"], ELEMENT_BITS[dtype] * width)
            if len(env["active"]) != 32:
                self.nodes[n].detail["active_mask"] = hex(sum(1 << lane for lane in env["active"]))
            return {n}, []
        if kind in ("ir.FloatImm", "ir.IntImm"):
            return set(), []
        if kind == "tirx.Var":
            binding = env.get(ref)
            if isinstance(binding, ScalarBinding):
                if binding.slots:
                    return set(), [slot for lane in env["active"] for slot in binding.slots[env["warp_start"] + lane]]
                context = {key: env[key] for key in ("active", "warp_start", "warp_base", "lane_values",
                           "read_integer", "control_deps", "predicate_slots") if key in env}
                return self.value(binding.expr, dtype, width, w, {**binding.env, **context, **context.get("warp_base", {})})
            ir.scalar(ref, env)
            return set(), []
        if kind == "tirx.Broadcast":
            require(ir.scalar(expr["lanes"], env) == width, "broadcast lane count mismatch")
            return self.value(expr["value"], dtype, 1, w, env)
        if kind == "tirx.Call":
            return self.call_value(ref, dtype, width, w, env)
        if kind == "tirx.Select":
            return self.conditional_value(expr["condition"], expr["true_value"], expr["false_value"],
                                          dtype, width, w, env, short_circuit=False)
        result_dtype = None
        if kind == "tirx.Cast":
            source = expr["value"]
            src_type = dtype_shape(ir.data(source)["dtype"])[0]
            require(src_type in ELEMENT_BITS, f"unsupported cast from {src_type}")
            operands = [self.value(source, src_type, width, w, env)]
            op = "cast_bf16" if (src_type, dtype) == ("float32", "bfloat16") else "cast"
            work_dtype = src_type
            result_dtype = dtype
        elif kind in BINARY_VALUES:
            op, work_dtype = BINARY_VALUES[kind], dtype
            require(op != "div" or dtype in {"float16", "bfloat16", "float32", "float64"}, f"unsupported {dtype} {op}")
            require(op not in ("idiv", "imod") or dtype in INTEGER_TYPES, f"unsupported {dtype} {op}")
            operands = [self.value(expr[key], dtype, width, w, env) for key in ("a", "b")]
        elif kind in COMPARE or kind in ("tirx.And", "tirx.Or", "tirx.Not"):
            op, work_dtype = ("compare" if kind in COMPARE else "bitwise"), "bool"
            if kind in COMPARE:
                work_dtype = dtype_shape(ir.data(expr["a"])["dtype"])[0]
                require(dtype_shape(ir.data(expr["b"])["dtype"])[0] == work_dtype,
                        "comparison operands require matching compute types")
                result_dtype = "bool"
            keys = ("a",) if kind == "tirx.Not" else ("a", "b")
            operands = [self.expression_operand(expr[key], w, env) for key in keys]
        elif kind == "tirx.Shuffle":
            vectors = ir.data(expr["vectors"])
            indices = tuple(ir.scalar(i, env) for i in ir.data(expr["indices"]))
            lengths = tuple(dtype_shape(ir.data(v)["dtype"])[1] for v in vectors)
            require(len(indices) == width and all(0 <= index < sum(lengths) for index in indices),
                    "shuffle index outside vector operands")
            boundaries = tuple(sum(lengths[:i]) for i in range(len(vectors) + 1))
            operands = [self.expression_operand(v, w, env) for i, v in enumerate(vectors)
                        if any(boundaries[i] <= index < boundaries[i+1] for index in indices)]
            op, work_dtype = "move", dtype
        else:
            raise ValueError(f"unsupported value expression {kind} at node {ref}")
        n = self.compute_value(w, op, work_dtype, tile[3], operands, active=env["active"], result_dtype=result_dtype)
        if result_dtype:
            self.nodes[n].detail["to"] = result_dtype
            self.nodes[n].result_dtype = result_dtype
            if kind == "tirx.Cast":
                self.nodes[n].conversion_pack = width
        return {n}, []

    def store(self, w, stmt, env):
        address_reads = set(env.get("predicate_slots", ()))
        dest = self.vector(stmt, {**env, "address_reads": address_reads})
        _, dtype, _, width = dest
        producers, slots = self.value(stmt["value"], dtype, width, w, env)
        self.store_value(w, dest, env["active"], producers, [*slots, *address_reads], stmt["value"])
        self.remember_integers(w, dest, stmt["value"], env)

    def store_value(self, w, dest, active, producers, slots, value_ref):
        ptr, dtype, starts, width = dest
        local = self.scope(ptr) == "local"
        pressure = self.warps[w].pressure
        if local and producers:
            # Attach the local destination to the instruction that produced the value.
            n = self.materialize_value(w, (producers, ()), dtype, width, active)
            if pressure is not None:
                pressure.bind_local(n)
        elif local or not (producers or slots):
            kind = self.ir.kind(value_ref)
            op = "move" if slots else "fill"
            if kind == "tirx.Broadcast" and dtype == "float32":
                imm = self.ir.data(value_ref)["value"]
                if self.ir.data(imm)["value"] == 0:
                    op = "clear"
            n = self.add(w, op, tile=(0, 0, 1, width * len(starts), 0), dtype=dtype)
            self.describe_vector(n, width * len(starts), active, dtype)
            if not local:
                producers = {n}
                if pressure is not None:
                    pressure.define_temporary(n, active, ELEMENT_BITS[dtype] * width)
        if local:
            self.registers(w, n, reads=slots, writes=self.local(ptr, starts, width, dtype, active))
        else:
            n = self.memory(w, ptr, dtype, starts, width, True, (("D", i) for i in producers))
            self.registers(w, n, reads=slots)
            if pressure is not None:
                pressure.use_temporaries(n, producers)

    def uniform(self, expr, env):
        val = self.ir.scalar(expr, env)
        invariant = isinstance(self.ir.scalar, ScalarEvaluator) and self.ir.scalar.lane_invariant(
            expr, env, self.thread_vars.values())
        if not invariant and self.ir.kind(expr) not in ("ir.IntImm", "tirx.StringImm"):
            for lane in range(1, 32):
                require(val == self.ir.scalar(expr, self.lane_env(env, lane)),
                        "lane-varying collective argument")
        return val

    def pointer_dtype(self, ref):
        name, args = self.ir.call(ref)
        require(name == "tirx.tvm_access_ptr" and len(args) == 5, "invalid intrinsic access pointer")
        return self.ir.data(args[0])["dtype"]

    def access_ptr(self, ref, mode, env, dtype="bfloat16", *, lane_offsets=False):
        name, args = self.ir.call(ref)
        require(name == "tirx.tvm_access_ptr" and len(args) == 5 and
                self.ir.scalar(args[4], env) == mode, "invalid intrinsic access pointer")
        annotation, _ = self.ir.call(args[0])
        require(annotation == "tirx.type_annotation" and self.ir.data(args[0])["dtype"] == dtype,
                f"expected {dtype} intrinsic pointer")
        offsets = (tuple(self.ir.scalar(args[2], self.lane_env(env, lane)) for lane in env["active"])
                   if lane_offsets else self.uniform(args[2], env))
        return args[1], offsets, self.uniform(args[3], env)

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
        first_node = len(self.nodes)
        address_reads = set(env.get("predicate_slots", ()))
        env = {**env, "address_reads": address_reads}
        def val(i):
            return self.uniform(args[i], env)
        if name in ("tl.ptx_cp_async", "tirx.ptx_cp_async"):
            require(len(args) in (3, 4), "invalid cp_async arguments")
            dtype = self.pointer_dtype(args[0])
            require(dtype in ELEMENT_BYTES, "cp_async requires byte-addressable elements")
            dst, offsets, _ = self.access_ptr(args[0], 2, env, dtype, lane_offsets=True)
            src, starts, _ = self.access_ptr(args[1], 1, env, dtype, lane_offsets=True)
            size = ELEMENT_BYTES[dtype]
            byte_count = val(2) * size if name.startswith("tl.") else val(2)
            require(byte_count in (4, 8, 16) and byte_count % size == 0, "unsupported cp_async transfer width")
            require(src in ir.tensors and ir.types[src] == dtype, "cp_async requires matching global source")
            width = byte_count // size
            view = self.shared_pointer(dst, lambda expr: self.uniform(expr, env))
            lower, limit = view.bounds(ir.shared)
            destinations = tuple(view.base + offset * size for offset in offsets)
            require(all(lower <= offset <= limit-byte_count and offset % byte_count == 0 for offset in destinations),
                    "cp_async destination outside shared view or unaligned")
            valid = tuple(len(args) == 3 or bool(ir.scalar(args[3], self.lane_env(env, lane)))
                          for lane in env["active"])
            for read_global in (True, False):
                selected = [i for i, predicate in enumerate(valid) if predicate == read_global]
                if not selected:
                    continue
                dst_bytes = tuple(destinations[i] for i in selected)
                if read_global:
                    source = tuple(starts[i] for i in selected)
                    self.check_global_range(src, dtype, source, width)
                    n = self.transfer(w, "cp_async", ir.tensors[src], dtype, source, width, ())
                    self.nodes[n].copy_destination_lanes = dst_bytes
                    self.nodes[n].detail.update(cache="cg" if byte_count == 16 else "ca")
                    if src not in ir.readonly:
                        self.memory_dependencies(w, n, ByteAccess(("global", src), source, width, size, "R"))
                else:
                    n = self.transfer(w, "shared_store", 0, dtype, tuple(x // size for x in dst_bytes), width, ())
                    self.nodes[n].detail["async_zero_fill"] = True
                self.memory_dependencies(w, n, ByteAccess(("shared", 0), dst_bytes, byte_count, 1), write=True)
                warp.pending.append(n)
        elif name == "tl.ppu_aiu_load":
            dtype = self.pointer_dtype(args[0])
            require(dtype in ("float16", "bfloat16"), "unsupported AIU storage dtype")
            dest, offset, extent = self.access_ptr(args[0], 2, env, dtype)
            dim_bytes, dim_rows, width, height, pitch, x, y, swizzle, enable, prefetch = (
                val(i) for i in range(2, 12))
            require(ir.types.get(args[1]) == dtype and enable == 1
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
            n = self.add(w, "aiu_load", tensor=ir.tensors[args[1]], dtype=dtype,
                         tile=(y, x // 2, height, width // 2, pitch // 2),
                         copy_destination_byte=shared_byte,
                         detail=dict(shared_byte=shared_byte, swizzle=swizzle, prefetch=prefetch))
            starts = tuple(row * (pitch // 2) + x // 2 for row in range(y, y + height))
            self.check_global_range(args[1], dtype, starts, width // 2)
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
            dtype = self.pointer_dtype(args[2])
            require(dtype in ("bfloat16", "float16"), "swizzled x4 requires 16-bit elements")
            src, offset, extent = self.access_ptr(args[2], 1, env, dtype)
            dst, slot, count = self.access_ptr(args[3], 2, env, dtype)
            mode, trans, trans_block = val(4), val(0), val(5)
            require(val(1) == 4 and count == extent == 8 and
                    trans in (0, 1) and mode in (0, 1) and trans_block in (0, 1), "unsupported ldmatrix encoding")
            view = self.shared_pointer(src, lambda expr: self.uniform(expr, env))
            offsets = fragment_offsets(view.base, offset, view.bounds(ir.shared), mode, trans,
                                       f"block={self.block} warp={w} {name} IR#{call_ref}", trans_block=trans_block)
            n = self.add(w, "tsm_fragment_load", tile=(0, 0, 1, count * 32, 0), dtype=dtype,
                         fragment_offsets=offsets,
                         detail=dict(transpose=bool(trans), swizzle=mode, trans_block=int(trans_block), local_slot=slot,
                                     view_byte=view.base, offset_bf16=offset, model="x4_lane_words"))
            self.memory_dependencies(w, n, ByteAccess(("shared", 0), offsets, 1, 2))
            self.registers(w, n, writes=self.fragment_local(dst, slot, count, dtype))
            self.barrier_traffic.add(n)
        elif name == "tl.ptx_ldmatrix":
            require(len(args) == 4 and val(0) == 0 and val(1) == 4,
                    "expected non-transposed x4 ldmatrix")
            dtype = ir.data(ir.call(args[2])[1][0])["dtype"]
            require(dtype in ("bfloat16", "float16", "custom[tfloat32]", "float8_e4m3"), f"unsupported ldmatrix dtype {dtype}")
            src, rows, extent = self.access_ptr(args[2], 1, env, dtype, lane_offsets=True)
            dst, slot, count = self.access_ptr(args[3], 2, env, dtype)
            size = ELEMENT_BYTES[dtype]
            require(count * size >= 16 and extent * size >= 16, "x4 ldmatrix pointer extent smaller than 16 bytes")
            count = 16 // size  # Four 32-bit registers, irrespective of the pointer's declared extent.
            view = self.shared_pointer(src, lambda expr: self.uniform(expr, env))
            lower, limit = view.bounds(ir.shared)
            row_bytes = tuple(view.base + row * size for row in rows)
            require(all(base % 16 == 0 and lower <= base <= limit - 16 for base in row_bytes),
                    f"x4 ldmatrix source rows outside or unaligned in TSM bounds=[{lower},{limit})")
            # Each group of eight source lanes supplies the 16-byte rows of
            # one m8n8.b16 matrix. Four destination lanes receive one word each.
            offsets = tuple((row_bytes[matrix * 8 + lane // 4] + (lane % 4) * 4) // size + j
                            for lane in range(32) for matrix in range(4) for j in range(4 // size))
            op = "tsm_fragment_load_fp8" if dtype == "float8_e4m3" else "tsm_fragment_load"
            n = self.add(w, op, tile=(0, 0, 1, count * 32, 0), dtype=dtype,
                         fragment_offsets=offsets, detail=dict(local_slot=slot, model="x4_row_addresses"))
            self.memory_dependencies(w, n, ByteAccess(("shared", 0), offsets, 1, size))
            self.registers(w, n, writes=self.fragment_local(dst, slot, count, dtype))
            self.barrier_traffic.add(n)
        elif name == "tl.atomic_add_elem_op":
            require(len(args) in (2, 3) and (len(args) == 2 or val(2) == 0),
                    "only device-scope relaxed atomic_add is currently modeled")
            dtype = self.pointer_dtype(args[0])
            require(dtype == "float32", "atomic_add currently requires float32")
            ptr, starts, extent = self.access_ptr(args[0], 3, {**env, "address_reads": address_reads}, dtype, lane_offsets=True)
            require(ptr in ir.tensors and ptr not in ir.readonly and extent == 1, "atomic_add requires a mutable global scalar pointer")
            self.check_global_range(ptr, dtype, starts, 1)
            producers, reads = self.expression_operand(args[1], w, env)
            # Do not coalesce multiple RMWs to the same address into one update.
            rounds = defaultdict(list)
            seen = Counter()
            for start in starts:
                rounds[seen[start]].append(start)
                seen[start] += 1
            for unique_starts in rounds.values():
                n = self.transfer(w, "atomic_add", ir.tensors[ptr], dtype, tuple(unique_starts), 1,
                                  (("D", producer) for producer in producers))
                self.registers(w, n, reads=[*reads, *address_reads])
                self.memory_dependencies(w, n, ByteAccess(("global", ptr), tuple(unique_starts), 1, ELEMENT_BYTES[dtype]), write=True)
                self.nodes[n].detail.update(memory_order="relaxed", scope="device", model="llc_locked_rmw")
                self.barrier_traffic.add(n)
        elif name == "tirx.ptx_mma":
            shape, layout_a, layout_b, type_a, type_b, accum = (val(i) for i in range(6))
            require((layout_a, layout_b, accum) == ("row", "col", "fp32") and type_a == type_b
                    and (shape, type_a) in MMA and val(12) == 0, "unsupported MMA encoding")
            op, dtype, dimensions = MMA[shape, type_a]
            a = self.fragment_local(args[6], val(7), dimensions[0] * dimensions[2] // 32, dtype)
            b = self.fragment_local(args[8], val(9), dimensions[1] * dimensions[2] // 32, dtype)
            acc = self.fragment_local(args[10], val(11), 8, "float32")
            n = self.add(w, op, tile=(0, 0, *dimensions[:2], 0), dtype="float32",
                         matrix_shape=dimensions, matrix_input=dtype, tensor=len(ir.params) + args[10],
                         detail=dict(acc_slot=val(11)))
            self.registers(w, n, a + b + acc, acc)
        else:
            raise ValueError(f"unsupported intrinsic {name}")
        for n in range(first_node, len(self.nodes)):
            self.registers(w, n, reads=address_reads)

    def active_warps(self, env, guards):
        threads = prod(self.thread_shape)
        for w in range(len(self.warps)) if guards is None else guards:
            base = self.thread_values(32 * w)
            lane0 = {**env, **base, "warp_start": 32 * w, "warp_base": base, "lane_values": base, "lane": 0,
                     "active": tuple(range(min(32, threads - 32*w))), "control_deps": set()}
            if guards is not None:
                lane0["active"], lane0["control_deps"] = guards[w]
            yield w, lane0

    def split_branch(self, condition, env, guards):
        taken, fallthrough = {}, {}
        for w, lanes in self.active_warps(env, guards):
            reads = set()
            condition_env = {**lanes, "address_reads": reads}
            yes, no = [], []
            for lane in lanes["active"]:
                exists = self.ir.scalar(condition, self.lane_env(condition_env, lane))
                (yes if exists else no).append(lane)
            deps = set(lanes["control_deps"])
            if reads:
                predicate = self.compute_value(w, "compare", "bool", len(lanes["active"]), [((), reads)],
                                               active=lanes["active"], predicate="branch")
                self.nodes[predicate].deps.update(deps)
                deps.add(("D", predicate))
            if yes:
                taken[w] = (tuple(yes), deps)
            if no:
                fallthrough[w] = (tuple(no), deps)
        return taken, fallthrough

    def sync(self, scope, participants=None, **detail):
        # A rendezvous waits for participating threads' synchronous memory work,
        # including global RMW. Async copies require their explicit wait groups.
        participants = tuple(range(len(self.warps))) if participants is None else tuple(participants)
        traffic = {n for n in self.barrier_traffic if self.nodes[n].warp in participants}
        deps = {("D", n) for n in traffic}
        for w in participants:
            deps.update(self.prior(w))
        n = self.add(participants[0], "sync", deps=deps, detail=dict(scope=scope, **detail))
        for w in participants:
            self.warps[w].last = n
        self.barrier_traffic.difference_update(traffic)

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
                exchanged = {w: self.compute_value(w, "shuffle_xor", "float32", 32, [value], active=range(32), **detail)
                             for w, value in values.items()}
            values = {w: ({self.compute_value(w, REDUCER_OP[reducer], "float32", 32,
                                             [value, ({exchanged[w]}, ())], active=range(32), **detail)}, ())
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
            if (pressure := self.warps[w].pressure) is not None:
                pressure.use_temporaries(n, producers)
        self.sync("shared.dyn", phase="before_load", **detail)
        exchanged = {}
        for w, indices in rows.items():
            n = self.shared_memory(w, workspace, "float32", tuple(i ^ distance for i in indices), 1, False)
            self.nodes[n].detail.update(detail)
            exchanged[w] = n
            if (pressure := self.warps[w].pressure) is not None:
                pressure.define_temporary(n, range(32), 32)
        return exchanged

    def walk(self, ref, env, guards=None):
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
                    self.thread_coordinates.clear()
                env = {**env, axis["var"]: self.coords.get(tag, 0)}
            elif attr == "tl.assume":
                assumption = stmt["node"]
                message = ir.scalar(stmt["value"], env)
                if any(var in env for var in self.thread_vars.values()):
                    checks = (ir.scalar(assumption, self.lane_env(lanes, lane))
                              for _, lanes in self.active_warps(env, guards) for lane in lanes["active"])
                    require(all(checks), f"violated TIR assumption: {message}")
                else:
                    require(ir.scalar(assumption, env), f"violated TIR assumption: {message}")
            else:
                require(attr in ("lexical_alloc_scope", "threadblock_swizzle_pattern"), f"unsupported attribute {attr}")
            self.walk(stmt["body"], env, guards)
        elif kind == "tirx.IfThenElse":
            taken, fallthrough = self.split_branch(stmt["condition"], env, guards)
            if taken:
                self.walk(stmt["then_case"], dict(env), taken)
            if stmt["else_case"] and fallthrough:
                self.walk(stmt["else_case"], dict(env), fallthrough)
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
            dtype, pack = dtype_shape(buf["dtype"])
            if dtype in ELEMENT_BITS and not ir.data(buf["strides"]) and ir.scalar(buf["elem_offset"], env) == 0:
                bits = prod(ir.scalar(dim, env) for dim in ir.data(buf["shape"])) * ELEMENT_BITS[dtype] * pack
                size = (bits + 7) // 8
                if kind == "tirx.AllocBuffer":
                    self.allocation_bytes[ptr] = size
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
                binding = ScalarBinding(stmt["value"], lexical)
                if any(key in env for key in self.thread_vars.values()) and self.has_memory_read(stmt["value"], include_local=True, env=env):
                    dtype, width = dtype_shape(ir.data(var)["dtype"])
                    identity = self.binding_sequence
                    self.binding_sequence += 1
                    for w, lanes in self.active_warps(env, guards):
                        operand = self.expression_operand(stmt["value"], w, lanes)
                        producers, reads = operand
                        # Renaming an immutable captured value shares its storage.
                        # Local buffer slots are mutable and require a snapshot.
                        aliases = not producers and reads and all(slot.space[0] == "binding" for slot in reads)
                        if not aliases:
                            n = self.materialize_value(w, operand, dtype, width, lanes["active"])
                            self.nodes[n].deps.update(lanes["control_deps"])
                            result = self.nodes[n]
                            # A broadcast/reinterpret can name an existing value
                            # without increasing its actual register footprint.
                            elements = result.detail.get("elements_per_lane",
                                result.tile[3] // len(result.lanes or lanes["active"]))
                            storage_bytes = (ELEMENT_BITS[result.result_dtype or result.dtype] * elements + 7) // 8
                        for lane in lanes["active"]:
                            # Each dynamic binding owns an immutable value version.
                            # An earlier lexical alias survives rebinding the same Var.
                            slots = ([slot for slot in reads if slot.space[2] == lane] if aliases else
                                     [Span(("binding", identity, lane), 0, storage_bytes)])
                            thread = lanes["warp_start"] + lane
                            binding.slots[thread] = slots
                            values = []
                            for index in range(width):
                                try:
                                    values.append(ir.scalar(stmt["value"], {
                                        **self.lane_env(lanes, lane), "vector_index": index}))
                                except UnknownScalar as error:
                                    values.append(error)
                            binding.values[thread] = tuple(values)
                            if not aliases:
                                self.registers(w, n, writes=slots)
                        if not aliases and self.warps[w].pressure is not None:
                            self.warps[w].pressure.bind_local(n)
                env[var] = binding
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
                    if scope == "warp":
                        # The paired PPU code generator emits no instruction for this scope.
                        require(len(args) == 1, "unsupported warp sync arguments")
                        return
                    require(len(args) in (1, 3), "named storage_sync requires an explicit thread count")
                    participants = [w for w, _ in active_warps]
                    expected = prod(self.thread_shape) if len(args) == 1 else self.uniform(args[2], active_warps[0][1])
                    barrier_id = 0 if len(args) == 1 else self.uniform(args[1], active_warps[0][1])
                    if len(args) == 3:
                        require(barrier_id >= 0 and expected > 0 and all(
                            self.uniform(args[1], lanes) == barrier_id and self.uniform(args[2], lanes) == expected
                            for _, lanes in active_warps), "inconsistent partial barrier identity/count")
                    require(all(len(lanes["active"]) == 32 for _, lanes in active_warps) and
                            sum(len(lanes["active"]) for _, lanes in active_warps) == expected,
                            "divergent CTA barrier or unmatched partial barrier participants")
                    require(scope in ("shared", "shared.dyn"), f"unsupported sync scope {scope}")
                    n = len(self.nodes)
                    self.sync(scope, participants, barrier_id=barrier_id,
                              thread_count=expected)
                    self.nodes[n].deps.update(dep for _, lane0 in active_warps for dep in lane0["control_deps"])
                    return
            elif ir.kind(stmt["value"]) == "tirx.Call":
                first_node = len(self.nodes)
                if self.allreduce(stmt, active_warps):
                    deps = {dep for _, lane0 in active_warps for dep in lane0["control_deps"]}
                    for node in self.nodes[first_node:]:
                        node.deps.update(deps)
                    return
            for w, lane0 in active_warps:
                active = lane0["active"]
                first_node = len(self.nodes)
                if kind == "tirx.Evaluate":
                    require(len(active) == 32 or name in ("tl.ptx_cp_async", "tirx.ptx_cp_async", "tl.atomic_add_elem_op"),
                            f"unsupported partial-warp collective {name}")
                    self.intrinsic(w, name, args, lane0, stmt["value"])
                else:
                    self.store(w, stmt, lane0)
                mask = hex(sum(1 << lane for lane in active)) if len(active) != 32 else None
                for node in self.nodes[first_node:]:
                    node.deps.update(lane0["control_deps"])
                    if mask is not None:
                        node.detail.setdefault("active_mask", mask)
        else:
            raise ValueError(f"unsupported statement {kind} at node {ref}")


def launch_geometry(ir):
    launch = ir.launch
    require(all(tag in {"blockIdx.x", "blockIdx.y", "blockIdx.z", "threadIdx.x", "threadIdx.y",
                        "threadIdx.z"} and extent > 0 for tag, extent in launch.items()), "invalid launch")
    tx, ty, tz = (launch.get("threadIdx." + axis, 1) for axis in "xyz")
    grid = tuple(launch.get("blockIdx." + axis, 1) for axis in "xyz")
    return grid, tx * ty * tz


def build_block(ir, grid, warps, block_id, estimate_registers=False):
    x, y, z = coordinates(block_id, grid, ir.swizzle or 0)
    nodes = []
    block = Block(ir, block_id, {"blockIdx.x": x, "blockIdx.y": y, "blockIdx.z": z}, warps, nodes,
                  estimate_registers=estimate_registers)
    interpreted = ir.scalar
    ir.scalar = ScalarEvaluator(ir, INTEGER_TYPES, dtype_shape)
    try:
        block.walk(ir.body, {**ir.bindings, "read_integer": block.read_integer})
    finally:
        ir.scalar = interpreted
    require(all(not w.pending and not any(w.groups) for w in block.warps),
            "unwaited AIU transfers at kernel exit")
    peak = max(w.pressure.peak_bytes() for w in block.warps) if estimate_registers else None
    return nodes, peak


def build(document, inputs=None):
    ir = TIR(document, inputs)
    grid, threads = launch_geometry(ir)
    warps = (threads + 31) // 32
    launch = (prod(grid), warps, ir.shared)
    nodes = []
    for block_id in range(launch[0]):
        group, _ = build_block(ir, grid, warps, block_id)
        base = len(nodes)
        for node in group:
            node.deps = {(event, base + parent) for event, parent in node.deps}
        nodes.extend(group)
    return launch, nodes


def dag_lines(launch, groups, register_bytes=None, *, source=None, granularity=0, spill_state="unknown",
              register_peak=None):
    require(register_bytes is None or register_bytes >= 0, "negative register allocation")
    budget = -1 if register_bytes is None else register_bytes
    source = source or ("unknown" if register_bytes is None else "explicit")
    version = 6 if register_peak is not None else 5
    if register_peak is not None:
        require(register_bytes is None and source == "unknown" and not granularity,
                "estimated register peak cannot override a supplied allocation")
        source = "estimated"
    yield f"GTSIM_PPU15_DAG_V{version} " + " ".join(map(str, (*launch, budget, source, granularity, spill_state))) + "\n"
    base = 0
    for nodes in groups:
        for i, n in enumerate(nodes, base):
            row = ["node", i, n.block, n.warp, n.op, n.dtype, n.tensor, *n.tile, len(n.lanes), *n.lanes]
            if n.fragment_offsets:
                row.extend(n.fragment_offsets)
            row.append(len(n.deps))
            for event, parent in sorted(n.deps):
                row.extend((event, base + parent))
            if n.copy_destination_lanes:
                row.extend(("copy_lanes", len(n.copy_destination_lanes), *n.copy_destination_lanes))
            elif n.copy_destination_byte is not None:
                row.extend(("copy", n.copy_destination_byte))
            elif n.lowered_vector or n.execution_ranges or (n.result_dtype is not None and n.op not in ("cast", "cast_bf16")):
                row.extend(("vector", n.result_dtype or n.dtype, n.conversion_pack,
                            int(n.lowered_vector), len(n.execution_ranges), *n.execution_ranges,
                            len(n.execution_groups), *n.execution_groups))
            elif n.result_dtype is not None:
                row.extend(("convert", n.result_dtype, n.conversion_pack))
            elif n.matrix_shape:
                row.extend(("matrix_tile" if n.logical_matrix else "matrix", *n.matrix_shape, n.matrix_input, n.dtype))
            else:
                row.append("-")
            row.append(",".join(f"{key}={value}" for key, value in sorted(n.detail.items())) or "-")
            yield " ".join(map(str, row)) + "\n"
        base += len(nodes)
    yield f"end {base}\n"
    if register_peak is not None:
        yield f"register_peak {register_peak()}\n"


def serialize(launch, nodes, register_bytes=None):
    return "".join(dag_lines(launch, [nodes], register_bytes))


def template_lines(launch, nodes, grid, swizzle, shifts, **resources):
    """V7/V8 preserve the V5/V6 node grammar but encode one translated CTA."""
    lines = iter(dag_lines(launch, [nodes], **resources))
    header = next(lines)
    yield header.replace('DAG_V5 ', 'DAG_V7 ').replace('DAG_V6 ', 'DAG_V8 ')
    for line in lines:
        if line.startswith('end '):
            yield 'instances ' + ' '.join(map(str, (*grid, swizzle or 0, len(shifts)))) + '\n'
            for tensor, shift in sorted(shifts.items()):
                yield 'translate ' + ' '.join(map(str, (tensor, *shift))) + '\n'
            yield f'end {len(nodes) * launch[0]}\n'
        else:
            yield line


def backend_resources(report, ir, grid, threads, tir_digest, input_digest, override):
    registers, granularity, status, by_block = None, 0, "unknown", defaultdict(list)
    if report is not None:
        require(isinstance(report, dict) and report.get("version") == 1, "expected a version 1 backend report")
        expected = dict(arch="ppu_15", kernel=ir.kernel, threads_per_block=threads, grid=list(grid),
                        tir_sha256=tir_digest, inputs_sha256=input_digest)
        for field, value in expected.items():
            require(report.get(field) == value, f"backend report does not match {field}")
        require(isinstance(report.get("compiler"), str) and report["compiler"].strip() and
                re.fullmatch("[0-9a-f]{64}", str(report.get("binary_sha256"))),
                "backend report requires compiler identity and binary SHA-256")
        registers = report.get("register_bytes_per_block")
        granularity = report.get("register_allocation_granularity_bytes", 0)
        require(registers is None or (type(registers) is int and 0 <= registers < 2**31),
                "invalid backend register allocation")
        require(type(granularity) is int and 0 <= granularity < 2**31 and
                (not granularity or (registers is not None and registers % granularity == 0)),
                "invalid backend register granularity")
        status = report.get("spill_status", "unknown")
        records = report.get("spills", [])
        require(status in ("unknown", "none", "trace") and isinstance(records, list) and
                bool(records) == (status == "trace"), "inconsistent backend spill coverage")
        for event in records:
            require(isinstance(event, dict) and type(event.get("block")) is int and
                    0 <= event["block"] < prod(grid), "invalid block in spill trace")
            by_block[event["block"]].append(event)
    source = "backend" if registers is not None else "unknown"
    if override is not None:
        registers, source, granularity = override, "explicit", 0
    return dict(register_bytes=registers, source=source, granularity=granularity, spill_state=status), by_block


def insert_spills(nodes, records, tensor):
    anchors = defaultdict(list)
    boundaries = set()
    for record in records:
        at, width = record.get("before_node"), record.get("bytes_per_lane")
        starts, dependencies = record.get("byte_offsets"), record.get("depends_on", [])
        require(type(at) is int and 0 <= at < len(nodes) and record.get("warp") == nodes[at].warp and
                record.get("op") in ("spill_store", "spill_reload"), "invalid spill operation or CTA-local anchor")
        require(type(width) is int and 0 < width <= 2**31 // 32 - 1 and
                isinstance(starts, list) and 0 < len(starts) <= 32 and
                all(type(i) is int and 0 <= i < 2**63 - width for i in starts), "invalid spill byte footprint")
        require(isinstance(dependencies, list) and all(type(i) is int and 0 <= i < at for i in dependencies),
                "spill dependencies must refer to earlier CTA-local nodes")
        anchors[at].append((record["op"], width, starts, dependencies))
        for start in starts:
            boundaries.update((start, start + width))

    # Partition the stack footprint at access boundaries, so partial overlap
    # is tracked without allocating one entry for each transferred byte.
    bounds = sorted(boundaries)
    writers, readers = {}, defaultdict(set)
    mapped, previous_spill, result = [], {}, []
    for i, node in enumerate(nodes):
        deps = {(event, mapped[parent]) for event, parent in node.deps}
        inserted = set()
        for op, width, starts, dependencies in anchors.get(i, ()):
            predecessors = deps | {("D", mapped[p]) for p in dependencies}
            footprint = {segment for start in starts
                         for segment in range(bisect_left(bounds, start), bisect_left(bounds, start + width))}
            index = len(result)
            for segment in footprint:
                if segment in writers:
                    predecessors.add(("D", writers[segment]))
                if op == "spill_store":
                    predecessors.update(("D", reader) for reader in readers.pop(segment, ()))
                    writers[segment] = index
                else:
                    readers[segment].add(index)
            prior = previous_spill.get(node.warp)
            if prior is not None and ("D", prior) not in predecessors:
                predecessors.add(("I", prior))
            previous_spill[node.warp] = index
            inserted.add(("D", index))
            result.append(Node(op, node.block, node.warp, tensor=tensor, dtype="uint8", lanes=tuple(starts),
                               tile=(0, 0, 1, len(starts) * width, 0), deps=predecessors,
                               detail=dict(address_space="local_stack", before_node=i)))
        node.deps = deps | inserted
        mapped.append(len(result))
        result.append(node)
    return result


def init_worker(document, inputs):
    global worker_ir
    worker_ir = TIR(document, inputs)


def worker_block(spec):
    return measured_build(build_block, worker_ir, spec[:-1], spec[-1])


def block_groups(document, inputs, ir, grid, warps, jobs, estimate_registers, stats=None):
    specs = ((grid, warps, i, estimate_registers) for i in range(prod(grid)))
    if jobs == 1:
        for spec in specs:
            nodes, peak, sample = measured_build(build_block, ir, spec, stats is not None)
            collect_build(stats, sample)
            yield nodes, peak
        return
    with ProcessPoolExecutor(max_workers=jobs, initializer=init_worker, initargs=(document, inputs)) as pool:
        # Keep a bounded window busy while the caller serializes the previous
        # result. FIFO consumption preserves CTA/ID order without batch barriers.
        pending = deque(pool.submit(worker_block, (*spec, stats is not None)) for spec in islice(specs, jobs))
        while pending:
            started = perf_counter()
            nodes, peak, sample = pending.popleft().result()
            if stats is not None:
                stats["result_wait_seconds"] = stats.get("result_wait_seconds", 0) + perf_counter() - started
            collect_build(stats, sample)
            spec = next(specs, None)
            if spec is not None:
                pending.append(pool.submit(worker_block, (*spec, stats is not None)))
            yield nodes, peak


def file_digest(path):
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_report_path(report, other_paths):
    if report is None:
        return None
    target = report.resolve()
    for path in other_paths:
        if path.resolve() == target:
            return None
        try:
            if target.samefile(path):
                return None
        except FileNotFoundError:
            pass
    return report


def write_manifest(path, manifest):
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def report_after_parse_error(argv):
    # A failed parse may not supply a namespace. Recover a single report
    # option and treat other values conservatively as potential file paths.
    report = None
    other_paths = []
    options = True
    args = iter(argv)
    for token in args:
        if options and token == "--":
            options = False
            continue
        flag, equals, value = token.partition("=")
        if options and flag.startswith("--rep") and "--report".startswith(flag):
            if report is not None:
                return None
            if not equals:
                value = next(args, "")
                if value.startswith("-"):
                    return None
            if not value:
                return None
            report = Path(value)
        elif options and token.startswith("-"):
            if equals:
                other_paths.append(Path(value))
        else:
            other_paths.append(Path(token))
    return safe_report_path(report, other_paths)


class TileLangArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        try:
            path = report_after_parse_error(sys.argv[1:])
            if path is not None:
                write_manifest(path, dict(status="failed", returncode=2, diagnostic=message))
        except (OSError, RuntimeError, ValueError) as error:
            print(f"gtsim_tilelang: could not write failure report: {error}", file=sys.stderr)
        super().error(message)


def record_simulation(manifest, output):
    manifest["compute_costs"] = []
    estimate_fields = {"Register estimate logical bytes/thread": "logical_bytes_per_thread",
                       "Register estimate rounded bytes/block": "rounded_bytes_per_block",
                       "Register estimate effective bytes/block": "effective_bytes_per_block",
                       "Register estimate CU capacity bytes": "capacity_bytes_per_cu",
                       "Register estimate word bytes": "word_bytes",
                       "Register estimate warp granularity bytes": "warp_granularity_bytes",
                       "Register estimate block granularity bytes": "block_granularity_bytes"}
    for line in output.splitlines():
        if line.startswith("Core frequency: "):
            manifest["core_frequency_mhz"] = float(line.split()[2])
        if line.startswith("Total cycles: "):
            manifest["total_cycles"] = int(line.split(": ")[1])
        if line.startswith("LLC/Fabric policy: "):
            policy, *fields = line.removeprefix("LLC/Fabric policy: ").split()
            manifest["fabric"] = dict(policy=policy, **dict(item.split("=",1) for item in fields))
        if line.startswith("Fabric CE "):
            endpoint, *fields = line.removeprefix("Fabric CE ").split()
            manifest.setdefault("fabric_endpoints", {})[endpoint] = {
                key: float(value) for key,value in (item.split("=",1) for item in fields)}
        if line.startswith("Memory fabric drain cycle: "):
            manifest["fabric_drain_cycle"] = int(line.partition(": ")[2])
        if line.startswith("Compute cost "):
            identity, *fields = line.removeprefix("Compute cost ").split()
            cost = dict(zip(("resource", "operation", "dtype"), identity.split("/")))
            for item in fields:
                key, value = item.split("=", 1)
                if key in {"valid", "executed", "grain", "rate", "tail", "II", "L", "read"}:
                    value = int(value)
                elif key == "service_cycles":
                    value = float(value)
                cost[key] = value
            manifest["compute_costs"].append(cost)
        if line.startswith("TSM port mode: "):
            mode, bandwidth, latency = line.removeprefix("TSM port mode: ").split(", ")
            manifest["shared_port"] = dict(mode=mode, bytes_per_cycle=int(bandwidth.split(": ")[1]),
                                            fixed_latency=int(latency.split(": ")[1]))
        if line.startswith("Cache flow "):
            name, fields = line.removeprefix("Cache flow ").split(": ", 1)
            inflight, writeback, blocked = [part.split("=", 1)[1] for part in fields.split(", ")]
            manifest.setdefault("cache_flow", {})[name] = dict(
                inflight=dict(zip(("limit", "peak", "current"), map(int, inflight.split("/")))),
                writeback_bytes=dict(zip(("limit", "peak", "current"), map(int, writeback.split("/")))),
                blocked_cycles=dict(zip(("inflight_full", "writeback", "ingress_full"), map(int, blocked.split("/")))))
        if line.startswith("Device: ") and ", block placement: " in line:
            manifest["block_placement"] = line.split(", block placement: ")[1].split(",")[0]
        if line.startswith("TSM requests per cycle per read/write port: "):
            manifest["shared_requests_per_cycle"] = int(line.split(": ")[1].split()[0])
        if line.startswith("Profile: "):
            path = Path(line.split(": ", 1)[1])
            manifest["profile"] = dict(path=str(path), text=path.read_text(), sha256=file_digest(path))
        if line.startswith("Cache initial state: "):
            manifest["cache_initial_state"] = line.partition(": ")[2]
        if line.startswith(("KVD cache ", "Local cache ", "Device cache request/")):
            name, raw = line.split(" request/hit/downstream bytes: ")
            values, downstream = raw.split(", downstream read/write bytes: ")
            downstream, _, reads = downstream.partition(", read lookups/hits/merged misses: ")
            downstream, _, breakdown = downstream.partition(", demand/write-allocate read bytes: ")
            req, hit, forwarded = map(int, values.split("/"))
            read, write = map(int, downstream.split("/"))
            cache = dict(request=req, hit=hit, downstream=forwarded, downstream_read=read, downstream_write=write)
            if reads:
                lookups, lookup_bytes = reads.split(", read lookup/hit bytes: ")
                count, hits, merged = map(int, lookups.split("/"))
                read_bytes, read_hit_bytes = map(int, lookup_bytes.split("/"))
                cache.update(read_requests=count, read_hits=hits, read_misses=count-hits,
                             read_merged_misses=merged, read_request_bytes=read_bytes,
                             read_hit_bytes=read_hit_bytes, read_miss_bytes=read_bytes-read_hit_bytes)
            if breakdown:
                breakdown, _, writeback = breakdown.partition(", dirty writeback bytes: ")
                demand, allocate = map(int, breakdown.split("/"))
                cache.update(downstream_demand_read=demand, downstream_write_allocate_read=allocate)
                if writeback:
                    dirty, completed = writeback.split(", completed write/writeback bytes: ")
                    completed, cycles = completed.split(", last downstream write/writeback cycles: ")
                    write_done, dirty_done = map(int, completed.split("/"))
                    last_write, last_dirty = map(int, cycles.split("/"))
                    cache.update(downstream_writeback=int(dirty), downstream_completed_write=write_done,
                                 downstream_completed_writeback=dirty_done,
                                 last_downstream_write_cycle=last_write if last_write >= 0 else None,
                                 last_downstream_writeback_cycle=last_dirty if last_dirty >= 0 else None)
            manifest.setdefault("cache", {})[name] = cache
        if line.startswith("Global source request bytes by operation/tensor:"):
            requests = {}
            for field in line.split(":", 1)[1].split():
                op, tensor, size = field.split(",")
                requests.setdefault(op, {})[tensor] = int(size)
            manifest["global_source_request_bytes"] = requests
        if line.startswith("Kernel completion cycle"):
            manifest["completion_cycle"] = int(line.rsplit(" ", 1)[1])
        if line.startswith(("Register allocation source: ", "Modeled register bytes/block: ", "Backend spill coverage: ",
                            "Modeled resident block limits")):
            key, value = line.split(": ", 1)
            manifest.setdefault("effective_resources", {})[key] = value
        label, _, value = line.partition(": ")
        if label in estimate_fields:
            manifest.setdefault("register_estimate", {})[estimate_fields[label]] = int(value)
        if label == "Register estimate cap reason":
            manifest.setdefault("register_estimate", {})["cap_reason"] = value
        if line.startswith("Spill store/reload logical bytes: "):
            store, reload = map(int, line.split(": ", 1)[1].split("/"))
            manifest["spill_logical_bytes"] = dict(store=store, reload=reload)


def main():
    total_started = perf_counter()
    parser = TileLangArgumentParser(description=__doc__)
    parser.add_argument("device_json", type=Path)
    parser.add_argument("--kernel", help="device PrimFunc name (required for a multi-function module)")
    parser.add_argument("--sim", help="gtsim_ir executable (default: installed sibling or PATH)")
    parser.add_argument("--dag", type=Path, help="also save the replayable native DAG")
    parser.add_argument("--build-only", action="store_true", help="build without simulating; requires --dag or --cache-dir")
    parser.add_argument("--cache-dir", type=Path, help="reuse complete DAG artifacts by content identity; requires --report")
    parser.add_argument("--compile-metadata", type=Path, help="optional compiler/source/flags provenance JSON")
    parser.add_argument("--config-dir", type=Path, help="runtime profile root (does not change the DAG identity)")
    parser.add_argument("--stats", action="store_true", help="record detailed host timings and process memory")
    parser.add_argument("--temp-dir", type=Path, help="directory for temporary DAG and native statistics")
    parser.add_argument("--register-bytes-per-block", help="explicit occupancy override in allocated bytes")
    parser.add_argument("--register-policy", default="auto", metavar="{auto,legacy}",
                        help="estimate unknown budgets from TIR, or use the legacy profile fallback")
    parser.add_argument("--backend-report", type=Path, help="matching backend allocation and optional spill trace JSON")
    parser.add_argument("--jobs", default="1", help="parallel CTA builders (default 1)")
    parser.add_argument("--dag-format", choices=("auto", "expanded", "template"), default="auto",
                        help="auto uses a proven translated CTA template; expanded is the reference path")
    parser.add_argument("--timeline", type=Path, help="save simulated node issue/read/completion cycles")
    parser.add_argument("--timeline-blocks", help="only write these comma-separated CTA IDs to the timeline")
    parser.add_argument("--residency", type=Path, help="save CU admission and retirement events")
    parser.add_argument("--fabric-trace", type=Path, help="save per-cycle CE fabric demands and byte grants")
    parser.add_argument("--report", type=Path, help="save reproducible run inputs, profile, cache results, and status")
    parser.add_argument("--inputs", type=Path, help="JSON by parameter name with integer scalars and flat read-only tensors")
    args = parser.parse_args()
    other_paths = [p for p in (args.device_json, args.inputs, args.dag, sidecar(args.dag) if args.dag else None,
                               args.timeline, args.backend_report, args.compile_metadata,
                               args.residency, args.fabric_trace) if p]
    safe_report = safe_report_path(args.report, other_paths)
    if args.cache_dir and safe_report and safe_report.resolve().is_relative_to(args.cache_dir.resolve()):
        safe_report = None
    opener = gzip.open if args.device_json.suffix == ".gz" else open
    manifest = dict(status="failed", returncode=1, jobs=args.jobs, adaptor_sha256=file_digest(Path(__file__)))
    manifest["adaptor_modules"] = module_versions(Path(__file__).parent)
    try:
        require(not args.build_only or args.dag or args.cache_dir, "--build-only requires --dag or --cache-dir")
        require(not args.cache_dir or args.report, "--cache-dir requires --report")
        if args.cache_dir:
            for path in (args.dag, args.report, args.timeline, args.residency, args.fabric_trace):
                require(path is None or not path.resolve().is_relative_to(args.cache_dir.resolve()),
                        "outputs must be outside the immutable cache directory")
        require((args.report is None or safe_report is not None)
                and distinct_paths(other_paths),
                "input and output paths must be distinct")
        require(re.fullmatch("[0-9]+", args.jobs) and int(args.jobs) > 0, "--jobs must be a positive integer")
        args.jobs = int(args.jobs)
        manifest["jobs"] = args.jobs
        require(args.register_policy in ("auto", "legacy"), "--register-policy must be auto or legacy")
        if args.register_bytes_per_block is not None:
            require(re.fullmatch("[0-9]+", args.register_bytes_per_block),
                    "--register-bytes-per-block must be a nonnegative integer")
            args.register_bytes_per_block = int(args.register_bytes_per_block)
            require(args.register_bytes_per_block < 2**31, "--register-bytes-per-block exceeds the supported range")
        require(not args.timeline_blocks or args.timeline, "--timeline-blocks requires --timeline")
        read_started = perf_counter()
        input_raw = args.inputs.read_bytes() if args.inputs else None
        inputs = json.loads(input_raw) if input_raw is not None else None
        require(inputs is None or isinstance(inputs, dict), "expected a JSON object for kernel inputs")
        with opener(args.device_json, "rb") as source:
            raw = source.read()
        document = json.loads(raw)
        manifest["wall_seconds"] = dict(ir_and_inputs_read=perf_counter() - read_started)
        prepare_started = perf_counter()
        if args.kernel:
            root = document["nodes"][document["root_index"]]["data"]
            functions = document["nodes"][root["functions"]]["data"]
            selected = TIR(document, inputs, args.kernel)
            functions[:] = [ref for i in range(0, len(functions), 2)
                            if selected.data(selected.data(functions[i])["name_hint"]) == args.kernel
                            for ref in functions[i:i+2]]
        ir = TIR(document, inputs)
        grid, threads = launch_geometry(ir)
        warps = (threads + 31) // 32
        launch = (prod(grid), warps, ir.shared)
        digest = hashlib.sha256(raw).hexdigest()
        input_digest = hashlib.sha256(input_raw).hexdigest() if input_raw is not None else None
        report = json.loads(args.backend_report.read_bytes()) if args.backend_report else None
        resources, spills = backend_resources(report, ir, grid, threads, digest, input_digest,
                                               args.register_bytes_per_block)
        estimate_registers = args.register_policy == "auto" and resources["register_bytes"] is None
        register_peak = 0
        manifest.update(kernel=ir.kernel, target="ppu_15", grid=grid, threads_per_block=threads,
                        tir_path=str(args.device_json.resolve()), tir_sha256=digest,
                        inputs=inputs, inputs_sha256=input_digest, resources=resources, backend_report=report,
                        register_policy=args.register_policy)
        manifest["integer_tensor_summary"] = {
            name: dict(entries=len(values), nonnegative_entries=sum(v >= 0 for v in values),
                       distinct_nonnegative=len({v for v in values if v >= 0}),
                       negative_counts=dict(Counter(v for v in values if v < 0)))
            for name, values in (inputs or {}).items() if isinstance(values, list)
        }
        compile_metadata = json.loads(args.compile_metadata.read_bytes()) if args.compile_metadata else None
        manifest["compile_metadata"] = compile_metadata
        shifts, template_reason = (None, "expanded format requested")
        if args.dag_format != "expanded":
            shifts, template_reason = (None, "backend spill traces require per-CTA construction") if spills else translation_plan(ir, grid, ELEMENT_BITS)
        require(args.dag_format != "template" or shifts is not None,
                "CTA translation not proven: " + str(template_reason))
        manifest["cta_template"] = dict(enabled=shifts is not None, fallback_reason=template_reason,
                                        byte_shifts=shifts, logical_blocks=launch[0])
        identity = dict(tir_sha256=digest, inputs_sha256=input_digest, inputs=inputs, kernel=ir.kernel,
                        target="ppu_15", dsl_version=(6 if estimate_registers else 5) + (2 if shifts is not None else 0),
                        modules=manifest["adaptor_modules"], register_policy=args.register_policy,
                        register_override=args.register_bytes_per_block, backend_report=report,
                        compile_metadata=compile_metadata)
        manifest["wall_seconds"]["ir_prepare"] = perf_counter() - prepare_started
        statistics = {} if args.stats else None
        if args.stats:
            manifest["performance"] = dict(host=host_info(args.jobs, args.temp_dir or tempfile.gettempdir()),
                                           adaptor=statistics)
        lookup_started = perf_counter()
        cached = cache_lookup(args.cache_dir, identity) if args.cache_dir else None
        manifest["wall_seconds"]["cache_lookup_validate"] = perf_counter() - lookup_started
        manifest["dag_cache"] = dict(key=identity_key(identity), hit=cached is not None, enabled=bool(args.cache_dir))

        def counted_groups():
            nonlocal register_peak
            groups = iter(block_groups(document, inputs, ir, grid, warps, args.jobs, estimate_registers, statistics))
            for block_id in range(launch[0]):
                delivery_started = perf_counter()
                nodes, peak = next(groups)
                if peak is not None:
                    register_peak = max(register_peak, peak)
                if block_id in spills:
                    nodes = insert_spills(nodes, spills[block_id], len(ir.params) + len(ir.nodes) + block_id)
                counts.update(n.op for n in nodes)
                if statistics is not None:
                    statistics["edges"] = statistics.get("edges", 0) + sum(len(n.deps) for n in nodes)
                if (block_id + 1) % max(1, launch[0] // 20) == 0 or block_id + 1 == launch[0]:
                    print(f"Built {block_id + 1}/{launch[0]} CTAs, {sum(counts.values())} nodes", flush=True)
                if statistics is not None:
                    statistics["group_delivery_seconds"] = statistics.get("group_delivery_seconds", 0) + perf_counter() - delivery_started
                yield nodes
            # Exhaust the generator so its process pool is closed before native replay.
            require(next(groups, None) is None, "unexpected extra CTA")

        counts = Counter()
        with tempfile.TemporaryDirectory(prefix="gtsim-build-", dir=args.temp_dir) as folder:
            if cached:
                dag, artifact = cached
                retained_dag = dag
                manifest["nodes"] = artifact["build"]["nodes"]
                manifest["wall_seconds"]["dag_build_and_serialize"] = 0.0
            else:
                dag = Path(folder) / "workload.dag"
                retained_dag = dag
                build_started = perf_counter()
                with dag.open("wb") as stream:
                    if shifts is not None:
                        nodes, register_peak, sample = measured_build(build_block, ir,
                            (grid, warps, 0, estimate_registers), statistics is not None)
                        collect_build(statistics, sample)
                        counts.update({op: count * launch[0] for op, count in Counter(n.op for n in nodes).items()})
                        if statistics is not None:
                            statistics.update(template_nodes=len(nodes), template_blocks_built=1,
                                              edges=sum(len(n.deps) for n in nodes)*launch[0],
                                              group_delivery_seconds=perf_counter()-build_started)
                        lines = template_lines(launch, nodes, grid, ir.swizzle, shifts, **resources,
                            register_peak=(lambda: register_peak) if estimate_registers else None)
                    else:
                        lines = dag_lines(launch, counted_groups(), **resources,
                            register_peak=(lambda: register_peak) if estimate_registers else None)
                    for line in lines:
                        stream.write(line.encode())
                elapsed = perf_counter() - build_started
                manifest["wall_seconds"]["dag_build_and_serialize"] = elapsed
                manifest["nodes"] = dict(counts)
                if statistics is not None:
                    statistics["serialization_write_and_pool_close_seconds"] = max(0, elapsed - statistics.get("group_delivery_seconds", 0))
                hashing_started = perf_counter()
                require(module_versions(Path(__file__).parent) == identity["modules"],
                        "adaptor source changed during construction; refusing to publish a mixed-version DAG")
                artifact = describe_artifact(dag, identity, dict(nodes=dict(counts), grid=grid,
                    threads_per_block=threads, register_peak_bytes_per_thread=register_peak if estimate_registers else None,
                    parameter_dtypes={ir.data(ir.data(ptr)["name"]): dtype for ptr, dtype in ir.types.items()},
                    tir_path=str(args.device_json.resolve()), compile_metadata=compile_metadata))
                manifest["wall_seconds"]["artifact_hash_and_metadata"] = perf_counter() - hashing_started
                publish_started = perf_counter()
                if args.cache_dir:
                    retained_dag = publish_cache(args.cache_dir, dag, artifact)
                    # The first replay can use the temporary file already built
                    # locally, even when the persistent cache is on a slower mount.
                manifest["wall_seconds"]["cache_publish"] = perf_counter() - publish_started
            export_started = perf_counter()
            if args.dag:
                export_artifact(dag, args.dag, artifact)
            manifest["wall_seconds"]["dag_export"] = perf_counter() - export_started
            manifest["dag"] = dict(**artifact["dag"], dsl_version=identity["dsl_version"],
                                   path=str((args.dag or retained_dag).resolve()), retained=bool(args.dag or args.cache_dir))
            print(f"Imported {launch[0]} blocks, {launch[1]} warps/block, {launch[2]} shared bytes/block",
                  dict(sorted(manifest["nodes"].items())), flush=True)
            if args.stats:
                statistics.update(parent_peak_rss_bytes=peak_rss(), dsl_bytes=artifact["dag"]["bytes"],
                                  nodes=sum(manifest["nodes"].values()), cta_count=launch[0])
            if args.build_only:
                manifest.update(status="built", returncode=0)
                return 0
            return run_native(dag, args, manifest, record_simulation)
    except Exception as error:
        manifest["diagnostic"] = str(error)
        raise
    finally:
        manifest.setdefault("wall_seconds", {})["total_before_report_write"] = perf_counter() - total_started
        if safe_report:
            write_manifest(safe_report, manifest)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, IndexError, TypeError, OSError, ArithmeticError) as error:
        sys.exit(f"gtsim_tilelang: {error}")
