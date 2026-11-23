#!/usr/bin/env python3
"""Import a static PPU 1.5 BF16 GEMM device.json and run its GTSim DAG."""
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


def require(condition, message):
    if not condition:
        raise ValueError(message)


class TIR:
    """Read the indexed TVM-FFI serialization without loading a device SDK."""
    binary = {"tirx.Add": operator.add, "tirx.Mul": operator.mul, "tirx.Sub": operator.sub,
              "tirx.FloorDiv": operator.floordiv, "tirx.FloorMod": operator.mod}

    def __init__(self, document):
        self.nodes = document["nodes"]
        root = self.data(document["root_index"], "ir.IRModule")
        functions = self.data(root["functions"], "ffi.Map")
        require(len(functions) == 2, "expected one device PrimFunc")
        fn = self.data(functions[1], "tirx.PrimFunc")
        self.body = fn["body"]
        self.params = self.data(fn["params"], "ffi.Array")
        require(len(self.params) == 3, "expected A, B, C GEMM parameters")
        for param in self.params:
            pointer = self.data(self.data(param)["type_annotation"], "ir.PointerType")
            require(self.data(pointer["element_type"])["dtype"] == "bfloat16" and
                    self.data(pointer["storage_scope"]) == "global", "expected global BF16 pointers")
        attrs = self.mapping(self.data(fn["attrs"])["__dict__"])
        target = self.data(attrs["target"], "target.Target")
        target_attrs = self.mapping(target["attrs"])
        require(self.data(target["kind"]) == "ppu" and self.data(target_attrs["arch"]) == "ppu_15"
                and self.data(target_attrs["thread_warp_size"]) == 32, "expected target ppu_15, warp size 32")
        self.launch = {k: self.scalar(v, {}) for k, v in self.mapping(attrs["thread_extent"]).items()}
        self.shared = self.scalar(attrs["dyn_shared_memory_buf"], {})
        require(self.shared > 0, "expected dynamic TSM allocation")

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
            return env[ref]
        if kind in self.binary:
            return self.binary[kind](self.scalar(data["a"], env), self.scalar(data["b"], env))
        if kind == "tirx.Call":
            name, args = self.call(ref)
            if name == "tl.ppu_to_uniform_b32" and "warp_base" in env:
                thread, first_lane = env["warp_base"]
                return self.scalar(args[0], {**env, thread: first_lane})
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


class Warp:
    def __init__(self):
        self.last = None
        self.pending = []
        self.groups = deque()
        self.writers = {}
        self.readers = defaultdict(set)


class Block:
    def __init__(self, ir, block, coords, warps, nodes):
        self.ir, self.block, self.coords, self.nodes = ir, block, coords, nodes
        self.warps = [Warp() for _ in range(warps)]
        self.shared_base = {}
        self.shared_traffic = set()
        self.tx = None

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
            self.nodes[index].deps.update(("R", r) for r in warp.readers.pop(slot, ()))
            warp.writers[slot] = index
        for slot in reads - writes:
            warp.readers[slot].add(index)

    def local(self, ptr, start, count):
        return [(ptr, start + i) for i in range(count)]

    def vector(self, access, env):
        ir = self.ir
        buf = ir.data(access["buffer"], "tirx.Buffer")
        require(not access["predicate"], "predicated vector access")
        indices = ir.data(access["indices"])
        require(len(indices) == 1 and not ir.data(buf["strides"]) and
                ir.scalar(buf["elem_offset"], env) == 0, "expected a flattened compact buffer")
        ramp = ir.data(indices[0], "tirx.Ramp")
        require(ir.scalar(ramp["stride"], env) == 1, "noncontiguous lane vector")
        width = ir.scalar(ramp["lanes"], env)
        base = env[self.tx]
        starts = tuple(ir.scalar(ramp["base"], {**env, self.tx: base + lane}) for lane in range(32))
        extent, = ir.data(buf["shape"])
        size = ir.scalar(extent, env)
        require(width > 0 and min(starts) >= 0 and max(starts) + width <= size, "vector outside buffer")
        return buf["data"], buf["dtype"], starts, width

    def store(self, w, stmt, env):
        ir = self.ir
        dest, dtype, dst, width = self.vector(stmt, env)
        value = stmt["value"]
        kind, expr = ir.kind(value), ir.data(value)
        tile = (0, 0, 1, 32 * width, 0)
        if kind == "tirx.Broadcast":
            require(dtype == "float32" and len(set(dst)) == 1 and
                    ir.data(expr["value"], "ir.FloatImm")["value"] == 0 and
                    ir.scalar(expr["lanes"], env) == width, "unsupported fragment initialization")
            n = self.add(w, "clear", tile=tile)
            self.registers(w, n, writes=self.local(dest, dst[0], width))
            return
        cast = kind == "tirx.Cast"
        load = ir.data(expr["value"] if cast else value, "tirx.BufferLoad")
        src, src_dtype, starts, src_width = self.vector(load, env)
        require(dtype == "bfloat16" and src_width == width, "unsupported vector conversion")
        if cast:
            require(src_dtype == "float32" and len(set(starts)) == len(set(dst)) == 1 and
                    dest not in ir.params and dest not in self.shared_base, "unsupported cast")
            n = self.add(w, "cast_bf16", tile=tile)
            self.registers(w, n, self.local(src, starts[0], width), self.local(dest, dst[0], width))
        elif src in ir.params[:2] and dest in self.shared_base and src_dtype == "bfloat16":
            read = self.add(w, "vector_load", tensor=ir.params.index(src), tile=tile, lanes=starts)
            base = self.shared_base[dest] // 2
            require((base + max(dst) + width) * 2 <= ir.shared, "TSM vector outside allocation")
            store = self.add(w, "shared_store", tile=tile, lanes=tuple(base + x for x in dst),
                             deps={("D", read)})
            self.shared_traffic.add(store)
        elif dest == ir.params[2] and src_dtype == "bfloat16" and len(set(starts)) == 1:
            n = self.add(w, "store", tensor=2, tile=tile, lanes=dst)
            self.registers(w, n, reads=self.local(src, starts[0], width))
        else:
            raise ValueError("unsupported vector copy endpoints")

    def uniform(self, expr, env):
        val = self.ir.scalar(expr, env)
        if self.ir.kind(expr) not in ("ir.IntImm", "tirx.StringImm"):
            for lane in range(1, 32):
                require(val == self.ir.scalar(expr, {**env, self.tx: env[self.tx] + lane}),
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

    def intrinsic(self, w, name, args, env):
        ir, warp = self.ir, self.warps[w]
        def val(i):
            return self.uniform(args[i], env)
        if name == "tl.ppu_aiu_load":
            dest, offset, extent = self.access_ptr(args[0], 2, env)
            dim_bytes, dim_rows, width, height, pitch, x, y, swizzle, enable, prefetch = (
                val(i) for i in range(2, 12))
            require(args[1] in ir.params[:2] and dest in self.shared_base and enable == 1
                    and min(width, height) > 0 and width % 2 == x % 2 == pitch % 2 == 0
                    and swizzle in (0, 1) and prefetch in (0, 64, 128, 256)
                    and 0 <= x <= dim_bytes - width and 0 <= y <= dim_rows - height
                    and pitch >= dim_bytes and width * height == extent * 2, "unsupported AIU rectangle")
            shared_byte = self.shared_base[dest] + offset * 2
            require(0 <= shared_byte <= ir.shared - extent * 2, "AIU outside TSM")
            n = self.add(w, "aiu_load", tensor=ir.params.index(args[1]),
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
            require(src in self.shared_base and val(1) == 4 and count == extent == 8 and
                    val(4) in (0, 1) and val(5) == 0, "unsupported ldmatrix encoding")
            base = self.shared_base[src] // 2 + offset
            require(0 <= base < ir.shared // 2, "ldmatrix outside TSM")
            n = self.add(w, "tsm_fragment_load", tile=(0, base, 1, count * 32, 0),
                         detail=dict(transpose=bool(val(0)), swizzle=val(4), local_slot=slot))
            self.registers(w, n, writes=self.local(dst, slot, count))
            self.shared_traffic.add(n)
        elif name == "tirx.ptx_mma":
            require(tuple(val(i) for i in range(6)) == ("m16n16k16", "row", "col", "bf16", "bf16", "fp32")
                    and val(12) == 0, "unsupported MMA encoding")
            a = self.local(args[6], val(7), 8)
            b = self.local(args[8], val(9), 8)
            acc = self.local(args[10], val(11), 8)
            n = self.add(w, "mma", tile=(0, 0, 16, 16, 0), tensor=2, detail=dict(acc_slot=val(11)))
            self.registers(w, n, a + b + acc, acc)
        else:
            raise ValueError(f"unsupported intrinsic {name}")

    def walk(self, ref, env):
        ir = self.ir
        kind, stmt = ir.kind(ref), ir.data(ref)
        if kind == "tirx.SeqStmt":
            for child in ir.data(stmt["seq"]):
                self.walk(child, env)
        elif kind == "tirx.AttrStmt":
            attr = ir.data(stmt["attr_key"])
            if attr == "thread_extent":
                axis = ir.data(stmt["node"], "tirx.IterVar")
                tag = ir.data(axis["thread_tag"])
                require(tag in ir.launch and ir.scalar(stmt["value"], env) == ir.launch[tag],
                        "launch declaration mismatch")
                if tag == "threadIdx.x":
                    self.tx = axis["var"]
                env = {**env, axis["var"]: self.coords.get(tag, 0)}
            else:
                require(attr == "lexical_alloc_scope", f"unsupported attribute {attr}")
            self.walk(stmt["body"], env)
        elif kind == "tirx.For":
            require(stmt["kind"] in (0, 3) and not stmt["thread_binding"], "expected serial or unrolled loop")
            # Trip counts must be static for the block, independent of threadIdx.x.
            bounds_env = {key: value for key, value in env.items() if key != self.tx}
            require(not stmt["step"] or ir.scalar(stmt["step"], bounds_env) == 1, "unsupported loop step")
            lo, extent = ir.scalar(stmt["min"], bounds_env), ir.scalar(stmt["extent"], bounds_env)
            for i in range(lo, lo + extent):
                self.walk(stmt["body"], {**env, stmt["loop_var"]: i})
        elif kind in ("tirx.DeclBuffer", "tirx.AllocBuffer"):
            return
        elif kind == "tirx.Bind":
            name, args = ir.call(stmt["value"])
            require(name == "tirx.handle_add_byte_offset", "unsupported pointer binding")
            pointer = ir.data(ir.data(args[0])["type_annotation"], "ir.PointerType")
            require(ir.data(pointer["storage_scope"]) == "shared.dyn", "expected dynamic shared base")
            offset = ir.scalar(args[1], env)
            require(offset % 2 == 0 and 0 <= offset < ir.shared, "invalid BF16 shared offset")
            self.shared_base[stmt["var"]] = self.shared_base.get(args[0], 0) + offset
        elif kind in ("tirx.Evaluate", "tirx.BufferStore"):
            require(self.tx in env, "operation outside threadIdx.x binding")
            if kind == "tirx.Evaluate":
                name, args = ir.call(stmt["value"])
                if name == "tl.ppu_aiu_load":
                    flags = ir.mapping(ir.data(stmt["value"])["annotations"])
                    flag = flags.get("no_implicit_async_commit_wait")
                    require(flag is not None and ir.scalar(flag, env) == 1,
                            "expected AIU loads with explicit commit/wait")
                if name == "tirx.tvm_storage_sync":
                    scope = ir.scalar(args[0], env)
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
                lane0 = {**env, self.tx: 32 * w, "warp_base": (self.tx, 32 * w)}
                if kind == "tirx.Evaluate":
                    self.intrinsic(w, name, args, lane0)
                else:
                    self.store(w, stmt, lane0)
        else:
            raise ValueError(f"unsupported statement {kind} at node {ref}")


def build(document):
    ir = TIR(document)
    launch = ir.launch
    require(all(tag in {"blockIdx.x", "blockIdx.y", "blockIdx.z", "threadIdx.x", "threadIdx.y",
                        "threadIdx.z"} and extent > 0 for tag, extent in launch.items()), "invalid launch")
    require(launch.get("threadIdx.y", 1) == launch.get("threadIdx.z", 1) == 1 and
            launch["threadIdx.x"] % 32 == 0, "expected full 1D warps")
    warps = launch["threadIdx.x"] // 32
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
    ops = Counter(n.op for n in nodes)
    require(ops["mma"] and ops["store"] and ops["tsm_fragment_load"], "expected full BF16 GEMM")
    return (nx * ny * nz, warps, ir.shared), nodes


def serialize(launch, nodes):
    lines = ["GTSIM_PPU15_DAG_V1 " + " ".join(map(str, launch))]
    for i, n in enumerate(nodes):
        row = ["node", i, n.block, n.warp, n.op, n.tensor, *n.tile, len(n.lanes), *n.lanes, len(n.deps)]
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
    parser.add_argument("--timeline", type=Path, help="save simulated node issue/read/completion cycles")
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.device_json, args.dag, args.timeline) if p]
    require(len(set(paths)) == len(paths), "input, DAG and timeline must use different files")
    opener = gzip.open if args.device_json.suffix == ".gz" else open
    with opener(args.device_json, "rt", encoding="utf-8") as source:
        launch, nodes = build(json.load(source))
    stream = serialize(launch, nodes)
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
