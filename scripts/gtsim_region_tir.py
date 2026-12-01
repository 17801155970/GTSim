"""Extract aggregate operations/ranges directly from structured PPU device TIR.

This frontend never calls Block.walk/build_block and never creates a warp Node.
Address geometry is evaluated over bounded static inner domains, while outer
loops and the grid remain parameterized. Unsupported proofs fail the whole case.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import product
from math import prod, lcm

from gtsim_tilelang import TIR, dtype_shape, ELEMENT_BITS, MMA, ALLREDUCE, BINARY_VALUES, fragment_offsets
from gtsim_ranges import Dependencies, Span
from gtsim_region_memory import union, byte_count
from gtsim_region_model import require


class Unsupported(ValueError):
    pass


ZERO = (0, 0, 0, 0, 0)


@dataclass(frozen=True)
class Address:
    base: int
    shift: tuple = ZERO

    def plus(self, other, sign=1):
        return Address(
            self.base + sign * other.base, tuple(a + sign * b for a, b in zip(self.shift, other.shift))
        )

    def scale(self, amount):
        return Address(self.base * amount, tuple(c * amount for c in self.shift))


class Extractor:
    def __init__(self, document, inputs=None, kernel=None):
        self.ir = TIR(document, inputs, kernel)
        self.grid = [self.ir.launch.get("blockIdx." + a, 1) for a in "xyz"]
        self.thread_shape = [self.ir.launch.get("threadIdx." + a, 1) for a in "xyz"]
        self.threads = prod(self.thread_shape)
        self.width = self.threads
        # Explicit AllReduce span is a participation domain, unlike a guessed row
        # shape. Shared-memory/barrier programs conservatively retain full CTA scope.
        spans = []
        for node in self.ir.nodes:
            if node["type"] == "tirx.StringImm":
                match = ALLREDUCE.fullmatch(self.ir.data(node["data"]["value"]))
                if match:
                    spans.append(int(match[2]))
        if spans and len(set(spans)) == 1 and not self.ir.shared and self.threads % spans[0] == 0:
            self.width = spans[0]
        self.lanes = self.threads // self.width
        self.extents = [*self.grid, 1, self.lanes]
        self.axes, self.aliases, self.allocations = {}, {}, {}
        self.global_sizes = {}
        self.local_sizes = {}
        self.views, self.view_keys = {}, {}
        self.templates, self.phases = [], []
        self.dependencies = Dependencies()
        self.known_regions = {}
        self.current = None
        self.fence = None
        self.proofs = []
        self.pending_async = []
        self.async_groups = []
        self.async_regions = set()
        self.unwaited_async = set()
        self.in_parameter_loop = False
        self.temporary_bytes = {}
        self.stream_candidates = {}
        self.control_regions = set()
        self.capture = None
        self.capture_warp = None
        self.env = {k: Address(v) for k, v in self.ir.bindings.items()}
        require(
            not self.ir.input_values, "region extraction does not yet prove data-dependent integer routing"
        )
        for node in self.ir.nodes:
            if node["type"] == "tirx.Buffer":
                d = node["data"]
                if d["data"] in self.ir.tensors:
                    try:
                        size = (
                            prod(self.constant(r, self.env) for r in self.ir.data(d["shape"]))
                            * ELEMENT_BITS[d["dtype"]]
                            // 8
                        )
                        self.global_sizes[d["data"]] = max(self.global_sizes.get(d["data"], 0), size)
                    except (ValueError, KeyError):
                        pass

    def fail(self, ref, reason):
        raise Unsupported(f"IR#{ref} ({self.ir.kind(ref)}): {reason}")

    def bounds(self, value):
        return (
            value.base + sum(min(0, c * (n - 1)) for c, n in zip(value.shift, self.extents)),
            value.base + sum(max(0, c * (n - 1)) for c, n in zip(value.shift, self.extents)),
        )

    def scalar(self, ref, env):
        ir = self.ir
        k, d = ir.kind(ref), ir.data(ref)
        if k == "ir.IntImm":
            result = Address(ir.scalar(ref, {}))
        elif k == "tirx.Var" and ref in env:
            result = env[ref]
        elif k == "tirx.Cast":
            result = self.scalar(d["value"], env)
        elif k == "tirx.Call" and ir.call(ref)[0] == "tl.ppu_to_uniform_b32":
            result = self.scalar(ir.call(ref)[1][0], env.get("uniform", env))
        elif k in ("tirx.Add", "tirx.Sub", "tirx.Mul", "tirx.FloorDiv", "tirx.FloorMod"):
            a, b = self.scalar(d["a"], env), self.scalar(d["b"], env)
            if k in ("tirx.Add", "tirx.Sub"):
                result = a.plus(b, 1 if k == "tirx.Add" else -1)
            elif k == "tirx.Mul":
                if b.shift == ZERO:
                    result = a.scale(b.base)
                elif a.shift == ZERO:
                    result = b.scale(a.base)
                else:
                    self.fail(ref, "non-affine address product")
            else:
                if b.shift != ZERO or b.base <= 0 or any(c % b.base for c in a.shift):
                    self.fail(
                        ref, "unproved periodic/divided outer-loop or CTA address; needs a periodic view"
                    )
                result = (
                    Address(a.base // b.base, tuple(c // b.base for c in a.shift))
                    if k.endswith("FloorDiv")
                    else Address(a.base % b.base)
                )
        else:
            self.fail(ref, "unsupported/dynamic scalar address or predicate")
        dtype = d.get("dtype", "int64")
        if dtype.startswith(("int", "uint")) and "x" not in dtype:
            bits = int(dtype[4:] if dtype.startswith("uint") else dtype[3:])
            lo, hi = self.bounds(result)
            limit = (
                (0, 2**bits - 1) if dtype.startswith("uint") else (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
            )
            require(limit[0] <= lo <= hi <= limit[1], f"IR#{ref}: address arithmetic may overflow {dtype}")
        return result

    def constant(self, ref, env):
        result = self.scalar(ref, env)
        require(result.shift == ZERO, f"IR#{ref}: nonconstant extent or encoding")
        return result.base

    def scope(self, ptr):
        if ptr in self.ir.tensors:
            return "global"
        return self.ir.data(self.ir.data(self.ir.data(ptr)["type_annotation"])["storage_scope"])

    def pointer(self, ptr, env):
        if ptr in self.aliases:
            return self.aliases[ptr]
        if self.ir.kind(ptr) == "tirx.Call":
            name, args = self.ir.call(ptr)
            require(
                name == "tirx.handle_add_byte_offset" and len(args) == 2, "unsupported pointer expression"
            )
            base, offset = self.pointer(args[0], env)
            return base, offset + self.constant(args[1], env)
        return ptr, 0

    def thread_env(self, env, tid):
        def coordinates(thread):
            x = thread % self.thread_shape[0]
            y = thread // self.thread_shape[0] % self.thread_shape[1]
            z = thread // prod(self.thread_shape[:2])
            return x, y, z

        result = dict(env)
        require(
            self.lanes == 1 or self.thread_shape[1:] == [1, 1],
            "independent reduction groups require linear thread layout",
        )
        for axis, value in zip("xyz", coordinates(tid)):
            if "threadIdx." + axis in self.axes:
                shift = (0, 0, 0, 0, self.width) if self.lanes > 1 and axis == "x" else ZERO
                result[self.axes["threadIdx." + axis]] = Address(value, shift)
        result["tid"] = tid
        if tid % 32:
            result["uniform"] = self.thread_env(env, tid // 32 * 32)
        return result

    def contexts(self, environments, collective=False):
        return [
            self.thread_env(env, t)
            for env in environments
            for t in range(0, self.width, 32 if collective else 1)
            if self.capture_warp is None or t // 32 == self.capture_warp
        ]

    def prove_chunks(self, name, ref, environments, emitter):
        """Re-evaluate bounded address geometry, never create per-warp DAG nodes.

        Warp groups here only define an independent data partition; they do not
        introduce issue scheduling or persistent runtime state per warp.
        """
        if self.capture is not None or self.width % 32:
            return
        template = next(t for t in self.templates if t["id"] == name)
        if any(
            op["kind"] not in ("vector", "port", "cube") or op.get("op", "").startswith("shuffle")
            for op in template["operations"]
        ):
            return
        strategies = []
        if self.width > 32:
            strategies.append([(warp, environments) for warp in range(self.width // 32)])
        count = next((n for n in range(min(32, len(environments)), 1, -1) if len(environments) % n == 0), 1)
        if count > 1:
            size = len(environments) // count
            strategies.append([(None, environments[i : i + size]) for i in range(0, len(environments), size)])
        from gtsim_region_pipeline import conflicts

        for strategy in strategies:
            chunks = []
            try:
                for warp, domain in strategy:
                    self.capture, self.capture_warp = [], warp
                    emitter(ref, domain)
                    if len(self.capture) != 1:
                        return
                    chunks.append(self.capture[0])
            finally:
                self.capture = self.capture_warp = None
            if all(c["operations"] == chunks[0]["operations"] for c in chunks[1:]) and not any(
                conflicts(dict(views=self.views), a, b, iterations=self.extents[3])
                for i, a in enumerate(chunks)
                for j, b in enumerate(chunks)
                if i != j
            ):
                self.stream_candidates[name] = chunks
                return

    def geometry(self, ptr, starts, width):
        """One proven translation for a sparse union of byte ranges."""
        require(starts, "empty access")
        shifts = {a.shift for a in starts}
        require(len(shifts) == 1, "access has nonuniform outer-domain translation")
        shift = next(iter(shifts))
        ranges = union((a.base, a.base + width) for a in starts)
        alloc = "global" + str(self.ir.tensors[ptr]) if ptr in self.ir.tensors else "buffer" + str(ptr)
        lo, hi = self.bounds(Address(ranges[0][0], shift))[0], self.bounds(Address(ranges[-1][1], shift))[1]
        require(lo >= 0, "negative accessed address")
        if ptr in self.ir.tensors:
            if ptr in self.global_sizes:
                require(hi <= self.global_sizes[ptr], "global access outside declared buffer extent")
            else:
                self.proofs.append(
                    f"{alloc}: pointer-only allocation bound inferred from accessed domain, not a declared tensor shape"
                )
            self.allocations.setdefault(alloc, dict(storage="global", bytes=0, slots=1, lane_stride=0))
            self.allocations[alloc]["bytes"] = max(
                self.allocations[alloc]["bytes"], self.global_sizes.get(ptr, hi), hi
            )
        else:
            require(
                all(c == 0 or n == 1 or axis == 3 for axis, (c, n) in enumerate(zip(shift, self.extents))),
                f"local/shared outer-domain address needs a periodic/sparse-lane proof: {alloc}, {shift}",
            )
            require(hi <= self.allocations[alloc]["bytes"], "local/shared access outside allocation")
        key = alloc, tuple(ranges), shift
        if key not in self.view_keys:
            name = "v" + str(len(self.views))
            self.view_keys[key] = name
            self.views[name] = dict(
                allocation=alloc,
                offset=0,
                shape=[byte_count(ranges)],
                dtype="uint8",
                ranges=[list(r) for r in ranges],
                shift=list(shift),
            )
        return self.view_keys[key]

    def buffer_access(self, stmt, environments):
        ir = self.ir
        buffer = ir.data(stmt["buffer"])
        dtype, width = dtype_shape(
            stmt.get(
                "dtype",
                (
                    ir.data(stmt.get("value", 0)).get("dtype", buffer["dtype"])
                    if stmt.get("value")
                    else buffer["dtype"]
                ),
            )
        )
        require(
            dtype in ELEMENT_BITS and ELEMENT_BITS[dtype] % 8 == 0,
            "sub-byte buffer accesses need a packed-view proof",
        )
        size = ELEMENT_BITS[dtype] // 8
        ptr, base = self.pointer(buffer["data"], environments[0])
        shape = [self.constant(x, environments[0]) for x in ir.data(buffer["shape"])]
        strides = [self.constant(x, environments[0]) for x in ir.data(buffer["strides"])] or [
            prod(shape[i + 1 :]) for i in range(len(shape))
        ]
        indices = ir.data(stmt["indices"])
        require(
            len(indices) == len(shape) and not stmt.get("predicate"),
            "masked/rank-changing access needs a partition proof",
        )
        starts = []
        for env in environments:
            offset = Address(self.constant(buffer["elem_offset"], env))
            lanes = 1
            for ref, extent, stride in zip(indices, shape, strides):
                if ir.kind(ref) == "tirx.Ramp":
                    ramp = ir.data(ref)
                    lanes = self.constant(ramp["lanes"], env)
                    require(self.constant(ramp["stride"], env) * stride == 1, "non-contiguous vector ramp")
                    ref = ramp["base"]
                value = self.scalar(ref, env)
                lo, hi = self.bounds(value)
                require(0 <= lo and hi + lanes <= extent, "buffer index outside declared shape")
                offset = offset.plus(value.scale(stride))
            require(lanes == width, "buffer value/ramp widths disagree")
            start = offset.scale(size).plus(Address(base))
            if self.scope(ptr) == "local":
                start = start.plus(Address(env["tid"] * self.local_sizes[ptr]))
            starts.append(start)
        return self.geometry(ptr, starts, width * size), dtype, width

    def access_ptr(self, ref, env, mode):
        name, args = self.ir.call(ref)
        require(
            name == "tirx.tvm_access_ptr" and len(args) == 5 and self.constant(args[4], env) == mode,
            "unsupported intrinsic access pointer",
        )
        dtype = self.ir.data(args[0])["dtype"]
        ptr, base = self.pointer(args[1], env)
        return (
            ptr,
            self.scalar(args[2], env).scale(ELEMENT_BITS[dtype] // 8).plus(Address(base)),
            self.constant(args[3], env),
            dtype,
        )

    def add_operation(self, operations, kind, depends=(), **work):
        name = "o" + str(len(operations))
        operations.append(dict(id=name, kind=kind, depends=list(dict.fromkeys(depends)), **work))
        return name

    def memory_operation(
        self, operations, view, write=False, depends=(), atomic=False, request_bytes=None, executed_bytes=None
    ):
        v = self.views[view]
        a = self.allocations[v["allocation"]]
        if a["storage"] == "register":
            return None
        if a["storage"] == "tsm":
            return self.add_operation(
                operations, "port", depends, port="TSM", bytes=executed_bytes or byte_count(v["ranges"])
            )
        require(
            executed_bytes is None or executed_bytes == byte_count(v["ranges"]),
            "repeated global accesses need a request-multiplicity proof",
        )
        require(
            not write
            or v["allocation"] not in {"global" + str(self.ir.tensors[p]) for p in self.ir.readonly},
            "write to read-only parameter",
        )
        require(request_bytes is not None, "global request geometry is required")
        return self.add_operation(
            operations,
            "memory",
            depends,
            access="atomic_add" if atomic else "write" if write else "read",
            allocation=v["allocation"],
            ranges=v["ranges"],
            shift=v["shift"],
            path="l2" if atomic else "kvd",
            request_bytes=request_bytes,
        )

    def expression(self, ref, contexts, operations, reads):
        ir = self.ir
        kind, d = ir.kind(ref), ir.data(ref)
        dtype, width = dtype_shape(d["dtype"])
        if kind == "tirx.BufferLoad":
            view, _, _ = self.buffer_access(d, contexts)
            reads.add(view)
            size = width * ELEMENT_BITS[dtype] // 8
            op = self.memory_operation(
                operations,
                view,
                request_bytes=size * min(32, self.width),
                executed_bytes=size * len(contexts),
            )
            return [op] if op else []
        if kind in ("ir.IntImm", "ir.FloatImm"):
            return []
        if kind == "tirx.Broadcast":
            return self.expression(d["value"], contexts, operations, reads)
        if kind == "tirx.Cast":
            deps = self.expression(d["value"], contexts, operations, reads)
            src = dtype_shape(ir.data(d["value"])["dtype"])[0]
            return [
                self.add_operation(
                    operations,
                    "vector",
                    deps,
                    op="cast",
                    dtype=src,
                    output_dtype=dtype,
                    elements=len(contexts) * width,
                    grain_mode="lowered",
                )
            ]
        if kind in BINARY_VALUES:
            deps = self.expression(d["a"], contexts, operations, reads) + self.expression(
                d["b"], contexts, operations, reads
            )
            return [
                self.add_operation(
                    operations,
                    "vector",
                    deps,
                    op=BINARY_VALUES[kind],
                    dtype=dtype,
                    elements=len(contexts) * width,
                    grain_mode="lowered",
                )
            ]
        if kind == "tirx.Call":
            name, args = ir.call(ref)
            math = {
                "tirx.exp": "exp",
                "tirx.exp2": "exp2",
                "tirx.rsqrt": "rsqrt",
                "tirx.log2": "log2",
                "tirx.fma": "fma",
            }
            if name in math:
                deps = [p for a in args for p in self.expression(a, contexts, operations, reads)]
                return [
                    self.add_operation(
                        operations,
                        "vector",
                        deps,
                        op=math[name],
                        dtype=dtype,
                        elements=len(contexts) * width,
                        grain_mode="lowered",
                    )
                ]
            if name == "tirx.call_extern" and ir.kind(args[0]) == "tirx.StringImm":
                match = ALLREDUCE.fullmatch(ir.data(ir.data(args[0])["value"]))
                if match:
                    reducer, span, stride, offset = match.groups()
                    span, stride, offset = int(span), int(stride), int(offset)
                    require(
                        offset == 0
                        and span == self.width
                        and stride > 0
                        and span & (span - 1) == 0
                        and stride & (stride - 1) == 0,
                        "unsupported reduction participation map",
                    )
                    deps = self.expression(args[1], contexts, operations, reads)
                    distance = span // 2
                    while distance >= stride:
                        if distance >= 32:
                            require(
                                len(args) == 3 and self.lanes == 1 and self.thread_shape[1:] == [1, 1],
                                "cross-warp reduction requires a uniform CTA workspace",
                            )
                            ptr, offset, extent, typ = self.access_ptr(args[2], contexts[0], 3)
                            require(
                                typ == "float32" and offset.shift == ZERO and extent >= self.threads,
                                "invalid reduction workspace",
                            )
                            workspace = self.geometry(ptr, [offset], self.threads * 4)
                            self.expression_writes.add(workspace)
                            self.expression_barrier = True
                            before = self.add_operation(
                                operations,
                                "delay",
                                deps,
                                cycles=1,
                                source="cta_barrier_result_latency_cycles; resolved by CLI profile",
                            )
                            store = self.add_operation(
                                operations, "port", [before], port="TSM", bytes=len(contexts) * 4
                            )
                            sync = self.add_operation(
                                operations,
                                "delay",
                                [store],
                                cycles=1,
                                source="cta_barrier_result_latency_cycles; resolved by CLI profile",
                            )
                            shuffle = self.add_operation(
                                operations, "port", [sync], port="TSM", bytes=len(contexts) * 4
                            )
                        else:
                            shuffle = self.add_operation(
                                operations,
                                "vector",
                                deps,
                                op="shuffle_xor",
                                dtype="float32",
                                elements=len(contexts),
                                grain_mode="lowered",
                            )
                        deps = [
                            self.add_operation(
                                operations,
                                "vector",
                                [shuffle],
                                op={"Sum": "add", "Max": "max", "Min": "min"}[reducer],
                                dtype="float32",
                                elements=len(contexts),
                                grain_mode="lowered",
                            )
                        ]
                        distance //= 2
                    return deps
        self.fail(ref, "unsupported value operation; whole-case fallback required")

    def emit_store(self, ref, environments):
        d = self.ir.data(ref)
        contexts = self.contexts(environments)
        operations = []
        reads = set()
        self.expression_writes = set()
        self.expression_barrier = False
        dest, dtype, width = self.buffer_access(d, contexts)
        deps = self.expression(d["value"], contexts, operations, reads)
        destination_storage = self.allocations[self.views[dest]["allocation"]]["storage"]
        if not deps and (destination_storage == "register" or not reads):
            deps = [
                self.add_operation(
                    operations,
                    "vector",
                    op="move" if reads else "fill",
                    dtype=dtype,
                    elements=len(contexts) * width,
                    grain_mode="lowered",
                )
            ]
        self.memory_operation(
            operations,
            dest,
            True,
            deps,
            request_bytes=width * ELEMENT_BITS[dtype] // 8 * min(32, self.width),
            executed_bytes=len(contexts) * width * ELEMENT_BITS[dtype] // 8,
        )
        # Repeated stores to a lane-private location indicate recurrence/alias.
        # Do not turn such a loop into an independent vector tile.
        if len(environments) > 1 and self.views[dest]["allocation"].startswith("buffer"):
            require(
                byte_count(self.views[dest]["ranges"]) == len(contexts) * width * ELEMENT_BITS[dtype] // 8,
                "serial local recurrence needs a parameterized loop, not an independent tile",
            )
        emitted = self.emit(
            ref, operations, reads, {dest} | self.expression_writes, barrier=self.expression_barrier
        )
        if self.capture is not None:
            return
        temporaries = []
        for op in operations:
            if op["kind"] == "vector":
                temporaries.append(op["elements"] * ELEMENT_BITS[op.get("output_dtype", op["dtype"])] // 8)
            elif op["kind"] == "memory" and op["access"] == "read":
                temporaries.append(byte_count(op["ranges"]))
        # The final local destination is already in the declared register array.
        if destination_storage == "register" and temporaries:
            temporaries.pop()
        self.temporary_bytes[emitted] = (sum(temporaries) + len(environments) - 1) // len(environments)
        self.prove_chunks(emitted, ref, environments, self.emit_store)

    def intrinsic(self, ref, environments):
        ir = self.ir
        name, args = ir.call(ir.data(ref)["value"])
        contexts = self.contexts(environments, True)
        operations = []
        reads = set()
        writes = set()
        if name == "tl.ppu_aiu_load":
            require(
                not self.in_parameter_loop,
                "parameterized async-group state needs a carried-event proof; whole-case fallback",
            )
            flags = ir.mapping(ir.data(ir.data(ref)["value"])["annotations"])
            require(
                "no_implicit_async_commit_wait" in flags
                and self.constant(flags["no_implicit_async_commit_wait"], environments[0]) == 1,
                "AIU requires explicit commit/wait annotation",
            )
            require(len(args) == 12, "invalid AIU argument count")
            sources = []
            destinations = []
            dstptr = None
            source_width = None
            target_width = None
            for env in contexts:
                dst, offset, extent, dtype = self.access_ptr(args[0], env, 2)
                dimx, dimy, width, height, pitch = (self.constant(args[i], env) for i in range(2, 7))
                x, y = self.scalar(args[7], env), self.scalar(args[8], env)
                require(
                    dtype in ("float16", "bfloat16")
                    and ir.types.get(args[1]) == dtype
                    and width * height == extent * 2
                    and min(width, height) > 0
                    and pitch >= dimx
                    and width % 2 == pitch % 2 == 0
                    and self.constant(args[10], env) == 1
                    and self.constant(args[9], env) in (0, 1)
                    and self.constant(args[11], env) in (0, 64, 128, 256),
                    "unsupported AIU rectangle/flags",
                )
                require(
                    self.bounds(x)[0] >= 0
                    and self.bounds(x)[1] + width <= dimx
                    and self.bounds(y)[0] >= 0
                    and self.bounds(y)[1] + height <= dimy,
                    "AIU rectangle outside source",
                )
                require(
                    source_width in (None, width) and target_width in (None, extent * 2),
                    "different AIU warp tile shapes",
                )
                source_width, target_width = width, extent * 2
                sources.extend(x.plus(y.plus(Address(row)).scale(pitch)) for row in range(height))
                destinations.append(offset)
                dstptr = dst
            source = self.geometry(args[1], sources, source_width)
            dest = self.geometry(dstptr, destinations, target_width)
            command = self.add_operation(operations, "copy_command", commands=len(contexts))
            memory = self.memory_operation(
                operations,
                source,
                depends=[command],
                request_bytes=target_width,
                executed_bytes=target_width * len(contexts),
            )
            operations[-1]["path"] = "l2"
            self.memory_operation(operations, dest, True, [memory])
            reads.add(source)
            writes.add(dest)
            emitted = self.emit(ref, operations, reads, writes, asynchronous=True)
            self.pending_async.append(emitted)
            self.async_regions.add(emitted)
            self.unwaited_async.add(emitted)
            return
        elif name == "tirx.ptx_mma":
            require(
                len(args) == 13 and self.constant(args[12], environments[0]) == 0,
                "unsupported matrix argument count/saturation",
            )
            enc = [ir.scalar(a, {}) for a in args[:6]]
            shape, la, lb, ta, tb, acc = enc
            require(
                (la, lb, acc) == ("row", "col", "fp32") and ta == tb and (shape, ta) in MMA,
                "unsupported matrix encoding",
            )
            _, dtype, mnk = MMA[shape, ta]
            accumulators = []
            for pointer, offset, count, typ, write in (
                (args[6], args[7], mnk[0] * mnk[2] // 32, dtype, False),
                (args[8], args[9], mnk[1] * mnk[2] // 32, dtype, False),
                (args[10], args[11], 8, "float32", True),
            ):
                size = ELEMENT_BITS[typ] // 8
                starts = []
                for env in contexts:
                    slot = self.constant(offset, env)
                    if write:
                        accumulators.append((env["tid"], slot))
                    for lane in range(32):
                        starts.append(Address((env["tid"] + lane) * self.local_sizes[pointer] + slot * size))
                view = self.geometry(pointer, starts, count * size)
                reads.add(view)
                if write:
                    writes.add(view)
            self.add_operation(
                operations,
                "cube",
                dtype=dtype,
                mnk=list(mnk),
                fragments=len(contexts),
                accumulators=len(set(accumulators)),
            )
        elif name == "tl.tix_ldmatrix_swzl":
            require(len(args) == 6, "unsupported swizzled fragment argument count")
            starts = []
            destinations = []
            srcptr = dstptr = None
            for env in contexts:
                src, offset, extent, dtype = self.access_ptr(args[2], env, 1)
                dst, slot, count, dsttype = self.access_ptr(args[3], env, 2)
                require(
                    dtype in ("float16", "bfloat16")
                    and dtype == dsttype
                    and extent == count == 8
                    and offset.shift == slot.shift == ZERO,
                    "unsupported swizzled fragment layout",
                )
                require(self.constant(args[1], env) == 4, "unsupported fragment width")
                geometry = fragment_offsets(
                    0,
                    offset.base // 2,
                    (0, self.ir.shared),
                    self.constant(args[4], env),
                    self.constant(args[0], env),
                    f"region IR#{ref}",
                    trans_block=self.constant(args[5], env),
                )
                starts.extend(Address(p * 2) for p in geometry)
                destinations.extend(
                    Address((env["tid"] + lane) * self.local_sizes[dst] + slot.base) for lane in range(32)
                )
                srcptr, dstptr = src, dst
            view = self.geometry(srcptr, starts, 2)
            reads.add(view)
            writes.add(self.geometry(dstptr, destinations, 16))
            # Preserve executed port bytes even when multiple warps read the same TSM range.
            self.add_operation(operations, "port", port="TSM", bytes=len(contexts) * 512)
        elif name == "tl.atomic_add_elem_op":
            require(
                len(args) in (2, 3) and (len(args) == 2 or self.constant(args[2], environments[0]) == 0),
                "unsupported atomic arguments/flags",
            )
            contexts = self.contexts(environments)
            starts = []
            ptr = None
            for env in contexts:
                ptr, offset, extent, dtype = self.access_ptr(args[0], env, 3)
                require(ptr in ir.tensors, "atomic requires a global pointer")
                require(dtype == "float32" and extent == 1, "unsupported atomic type/extent")
                starts.append(offset)
            view = self.geometry(ptr, starts, 4)
            require(
                byte_count(self.views[view]["ranges"]) == len(starts) * 4,
                "duplicate atomic addresses require distinct update rounds",
            )
            deps = self.expression(args[1], contexts, operations, reads)
            self.memory_operation(
                operations,
                view,
                True,
                deps,
                atomic=True,
                request_bytes=4 * min(32, self.width),
                executed_bytes=len(starts) * 4,
            )
            writes.add(view)
        elif name == "tirx.tvm_storage_sync":
            scope = ir.scalar(args[0], {})
            if scope == "warp":
                return
            require(
                len(args) == 1 and scope in ("shared", "shared.dyn"),
                "partial barrier requires explicit participant extraction",
            )
            self.add_operation(
                operations,
                "delay",
                cycles=1,
                source="cta_barrier_result_latency_cycles; resolved by CLI profile",
            )
            self.emit(ref, operations, reads, writes, barrier=True)
            return
        elif name in ("tirx.ptx_commit_group", "tirx.ptx_wait_group"):
            if name == "tirx.ptx_commit_group":
                self.async_groups.append(self.pending_async)
                self.pending_async = []
            else:
                require(len(args) == 1, "invalid wait group")
                keep = self.constant(args[0], environments[0])
                require(keep >= 0, "negative async keep count")
                done = []
                while len(self.async_groups) > keep:
                    done.extend(self.async_groups.pop(0))
                if done:
                    self.add_operation(
                        operations, "delay", cycles=0, source="explicit async-group completion event"
                    )
                    emitted = self.emit(ref, operations, reads, writes, extra=done)
                    self.fence = emitted
                    self.unwaited_async.difference_update(done)
                else:
                    self.proofs.append(f"IR#{ref}: empty async wait; no transfer completion dependency")
            return
        else:
            self.fail(ref, "unsupported intrinsic " + name)
        emitted = self.emit(ref, operations, reads, writes)
        self.prove_chunks(emitted, ref, environments, self.intrinsic)

    def emit(self, ref, operations, reads, writes, barrier=False, asynchronous=False, extra=()):
        if self.capture is not None:
            self.capture.append(dict(operations=operations, reads=sorted(reads), writes=sorted(writes)))
            return "capture"
        if self.current is None:
            self.new_phase(1)
        phase = self.current
        name = "r" + str(len(self.templates))
        # A view is metadata even for a control-only region; choose a known
        # footprint, not a fabricated memory transfer.
        if not self.views:
            self.allocations["control"] = dict(storage="register", bytes=1, slots=1, lane_stride=1)
            self.views["control"] = dict(allocation="control", offset=0, shape=[1], dtype="uint8")
        view = next(iter(sorted(writes or reads)), next(iter(self.views)))
        self.templates.append(
            dict(
                id=name,
                view=view,
                chunks=1,
                execution="dag",
                evidence=f"structured TIR IR#{ref}; aggregate instruction/data domain, conservative region completion edges",
                operations=operations,
            )
        )
        deps = set()
        for write, names in ((False, reads), (True, writes)):
            for v in sorted(names):
                data = self.views[v]
                ranges = data.get("ranges", [(data["offset"], data["offset"] + prod(data["shape"]))])
                local = self.allocations[data["allocation"]]["storage"] == "register"
                if data.get("shift", ZERO)[3]:
                    step = data["shift"][3]
                    require(
                        len(ranges) * phase["iterations"] <= 65536,
                        "loop-domain dependency proof exceeds bound",
                    )
                    ranges = union(
                        (a + i * step, b + i * step) for i in range(phase["iterations"]) for a, b in ranges
                    )
                spans = [Span((data["allocation"],), a, b) for a, b in ranges]
                edges = self.dependencies.access(
                    spans, len(self.templates) - 1, write=write, release="D", local=local
                )
                deps.update((event, "r" + str(parent)) for event, parent in edges)
        if self.fence:
            deps.add(("D", self.fence))
        if not asynchronous:
            require(
                not any(parent in self.unwaited_async for _, parent in deps),
                "shared consumer/overwrite before explicit async wait",
            )
        deps.update(("D", parent) for parent in extra)
        if barrier:
            deps.update(("D", r["id"]) for r in phase["regions"] if r["id"] not in self.async_regions)
        edges = [
            dict(
                region=parent,
                distance=0,
                lanes="all" if barrier else "same",
                view=view,
                event="complete",
                reason="explicit synchronization" if barrier else "range RAW/WAR/WAW or preceding barrier",
            )
            for _, parent in sorted(deps)
            if parent != name and parent in self.known_regions and self.known_regions[parent] is phase
        ]
        phase["regions"].append(
            dict(id=name, template=name, reads=sorted(reads), writes=sorted(writes), depends=edges)
        )
        self.known_regions[name] = phase
        if barrier:
            self.fence = name
            self.control_regions.add(name)
        if extra:
            self.control_regions.add(name)
        return name

    def new_phase(self, count):
        self.current = dict(
            id="p" + str(len(self.phases)),
            iterations=count,
            window=1,
            regions=[],
            boundary_reason="conservative structured sequential loop/statement boundary; no inferred software pipeline",
        )
        self.phases.append(self.current)
        self.fence = None

    def leaf_domain(self, ref, env):
        """Collapse only a pure nested-loop nest, not an arbitrary sequence."""
        ir = self.ir
        kind, d = ir.kind(ref), ir.data(ref)
        if kind in ("tirx.BufferStore", "tirx.Evaluate"):
            return ref, [env]
        if kind == "tirx.For":
            require(not d.get("step") or self.constant(d["step"], env) == 1, "unsupported loop step")
            count = self.constant(d["extent"], env)
            lo = self.constant(d["min"], env)
            require(
                0 < count <= 4096 and d["kind"] in (0, 3) and not d["thread_binding"],
                "unsupported inner-loop domain",
            )
            leaf = None
            environments = []
            for i in range(lo, lo + count):
                part = self.leaf_domain(d["body"], {**env, d["loop_var"]: Address(i)})
                if part is None:
                    return None
                leaf, group = part
                environments.extend(group)
                require(len(environments) <= 4096, "inner geometry domain exceeds analysis bound")
            return leaf, environments
        return None

    def period(self, variable, env):
        """A sufficient residue period for floor/mod uses of this loop variable.

        Expanding one residue period keeps all remaining domain translations
        affine. It does not expand the full loop or recognize an operator name.
        """
        memo = {}

        def uses(ref):
            if ref in memo:
                return memo[ref]
            kind, d = self.ir.kind(ref), self.ir.data(ref)
            if kind == "tirx.Var":
                return ref == variable
            if kind == "tirx.Call":
                children = self.ir.call(ref)[1]
            elif kind in (
                "tirx.Add",
                "tirx.Sub",
                "tirx.Mul",
                "tirx.FloorDiv",
                "tirx.FloorMod",
                "tirx.Min",
                "tirx.Max",
            ):
                children = [d["a"], d["b"]]
            elif kind in ("tirx.Cast", "tirx.Broadcast"):
                children = [d["value"]]
            else:
                children = []
            memo[ref] = any(uses(child) for child in children)
            return memo[ref]

        period = 1
        for node in self.ir.nodes:
            if node["type"] in ("tirx.FloorDiv", "tirx.FloorMod") and uses(node["data"]["a"]):
                divisor = self.constant(node["data"]["b"], env)
                require(divisor > 0, "invalid periodic divisor")
                period = lcm(period, divisor)
                require(period <= 64, "residue domain exceeds bounded periodic proof")
        return period

    def walk(self, ref, env, in_loop=False):
        ir = self.ir
        kind, d = ir.kind(ref), ir.data(ref)
        if kind == "tirx.SeqStmt":
            for child in ir.data(d["seq"]):
                self.walk(child, env, in_loop)
        elif kind == "tirx.AttrStmt":
            attr = ir.data(d["attr_key"])
            nested = dict(env)
            if attr == "thread_extent":
                axis = ir.data(d["node"])
                tag = ir.data(axis["thread_tag"])
                self.axes[tag] = axis["var"]
                if tag.startswith("blockIdx."):
                    shift = tuple(int(tag == "blockIdx." + a) for a in "xyz") + (0, 0)
                    nested[axis["var"]] = Address(0, shift)
            elif attr not in ("lexical_alloc_scope", "threadblock_swizzle_pattern"):
                self.fail(ref, "unhandled attribute " + attr)
            self.walk(d["body"], nested, in_loop)
        elif kind in ("tirx.DeclBuffer", "tirx.AllocBuffer"):
            buffer = ir.data(d["buffer"])
            ptr = buffer["data"]
            if kind == "tirx.AllocBuffer":
                size = (
                    prod(self.constant(r, env) for r in ir.data(buffer["shape"]))
                    * ELEMENT_BITS[buffer["dtype"]]
                    // 8
                )
                scope = self.scope(ptr)
                require(scope in ("local", "shared.dyn"), "unsupported allocation scope")
                self.local_sizes[ptr] = size
                self.allocations["buffer" + str(ptr)] = dict(
                    storage="register" if scope == "local" else "tsm",
                    bytes=size * self.width if scope == "local" else size,
                    slots=1,
                    lane_stride=size * self.width if scope == "local" else 0,
                )
        elif kind == "tirx.Bind":
            if ir.data(d["var"])["dtype"] == "handle":
                self.aliases[d["var"]] = self.pointer(d["value"], env)
            else:
                env[d["var"]] = self.scalar(d["value"], env)
        elif kind == "tirx.For":
            require(not d.get("step") or self.constant(d["step"], env) == 1, "unsupported loop step")
            require(d["kind"] in (0, 3) and not d["thread_binding"], "unsupported loop schedule")
            leaf = self.leaf_domain(ref, env)
            if leaf:
                target, environments = leaf
                (self.emit_store if ir.kind(target) == "tirx.BufferStore" else self.intrinsic)(
                    target, environments
                )
            elif not in_loop:
                count = self.constant(d["extent"], env)
                lo = self.constant(d["min"], env)
                require(
                    count > 0 and d["kind"] in (0, 3) and not d["thread_binding"], "unsupported outer loop"
                )
                if count <= 8:
                    self.proofs.append(
                        f"IR#{ref}: bounded static control expansion ({count} iterations), no warp instances"
                    )
                    for i in range(lo, lo + count):
                        self.walk(d["body"], {**env, d["loop_var"]: Address(i)}, True)
                    return
                period = self.period(d["loop_var"], env)
                blocks, remainder = divmod(count, period)
                if blocks:
                    self.new_phase(blocks)
                    self.extents[3] = blocks
                    self.in_parameter_loop = blocks > 1
                    for residue in range(period):
                        self.walk(
                            d["body"],
                            {**env, d["loop_var"]: Address(lo + residue, (0, 0, 0, period, 0))},
                            True,
                        )
                if remainder:
                    self.new_phase(1)
                    self.extents[3] = 1
                    self.in_parameter_loop = False
                    for i in range(lo + blocks * period, lo + count):
                        self.walk(d["body"], {**env, d["loop_var"]: Address(i)}, True)
                if period > 1:
                    self.proofs.append(
                        f"IR#{ref}: residue period {period}, {blocks} parameterized groups and {remainder} tail iterations"
                    )
                self.in_parameter_loop = False
                self.extents[3] = 1
                self.current = None
            else:
                count = self.constant(d["extent"], env)
                lo = self.constant(d["min"], env)
                require(0 < count <= 32, "nested multi-statement loop needs another template domain")
                for i in range(lo, lo + count):
                    self.walk(d["body"], {**env, d["loop_var"]: Address(i)}, True)
        elif kind in ("tirx.BufferStore", "tirx.Evaluate"):
            (self.emit_store if kind == "tirx.BufferStore" else self.intrinsic)(ref, [env])
        else:
            self.fail(ref, "unproved control flow or statement")

    def compile(self):
        self.walk(self.ir.body, dict(self.env))
        require(
            not self.pending_async and not any(self.async_groups), "unwaited async transfers at kernel exit"
        )
        phases = [p for p in self.phases if p["regions"]]
        registers = sum(
            a["bytes"] + (self.lanes - 1) * a["lane_stride"]
            for a in self.allocations.values()
            if a["storage"] == "register"
        )
        temporary_peak = (
            max((sum(self.temporary_bytes.get(r["id"], 0) for r in p["regions"]) for p in phases), default=0)
            * self.lanes
        )
        registers += temporary_peak
        return dict(
            schema="gtsim.region.v2",
            arch="ppu15",
            memory_model="effective-byte-hierarchy",
            request_quantum_bytes=128,
            provenance=f"automatically extracted from PPU device TIR kernel {self.ir.kernel}; no warp DAG",
            assumptions=[
                "Static allocation sum is a conservative register budget, not liveness/spill inference",
                "Completed-region boundaries retained when chunk/row streaming is unproved",
                "Request credits use the TIR vector width per participating warp or AIU rectangle; no cache-line rounding",
            ],
            grid=self.grid,
            swizzle=self.ir.swizzle or 0,
            lanes=self.lanes,
            cta=dict(
                warps=(self.threads + 31) // 32,
                register_bytes=registers,
                register_budget_kind="tir_estimate",
                tsm_bytes=self.ir.shared,
                source="TIR static allocations plus conservative simultaneous per-statement temporary bounds",
            ),
            allocations=self.allocations,
            views=self.views,
            templates=self.templates,
            phases=phases,
            analysis=dict(
                frontend="structured-device-tir-v1",
                source_objects=len(self.ir.nodes),
                warp_nodes_created=0,
                reasons=list(dict.fromkeys(self.proofs)),
                region_templates=len(self.templates),
                temporary_register_bound_bytes=temporary_peak,
            ),
        )


def compile_tir(document, profile, inputs=None, kernel=None):
    extractor = Extractor(document, inputs, kernel)
    result = extractor.compile()
    result["request_quantum_bytes"] = profile.count("load_store_batch_bytes")
    for template in result["templates"]:
        for op in template["operations"]:
            if op["kind"] == "delay" and op["source"].startswith("cta_barrier_result_latency_cycles"):
                op["cycles"] = profile.latency("cta_barrier_result_latency_cycles")
    from gtsim_region_pipeline import infer_pipeline

    infer_pipeline(result, extractor.stream_candidates, extractor.control_regions, profile)
    return result
