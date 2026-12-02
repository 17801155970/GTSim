"""Build tile regions from pre-materialization semantics and physical evidence.

The shared affine/range evaluator is reused, not the device instruction walker.
Tile copy/GEMM/reduction operations remain aggregate operations. Logical parallel
domains are used for expression footprints; neither warps nor CTA grids expand.
"""

from collections import defaultdict
from itertools import product
from math import prod

from gtsim_region_model import require
from gtsim_region_tir import Extractor, Address, ZERO
from gtsim_region_pipeline import infer_pipeline
from gtsim_tilelang import ELEMENT_BITS, dtype_shape
from gtsim_tile_bundle import validate, prepare_semantic, implementation_summary


class TileExtractor(Extractor):
    def __init__(self, semantic, lower, associations):
        super().__init__(prepare_semantic(semantic, lower))
        self.width = self.lanes = 1
        self.extents[4] = 1
        self.implementation = implementation_summary(lower, associations)
        self.origin = None
        self.region_origins = {}
        self.boundaries = []
        self.reducers = {}
        self.reducer_seeds = {}
        self.open_groups, self.groups = [], []
        self.layouts = {}
        self.buffer_ids = {
            ptr: identity for identity, ptr in semantic.document.get("buffer_origins", {}).items()
        }
        require(self.buffer_ids, "missing buffer origin identities")
        self.physical_views = set()
        self.row_axes, self.fusion_domains = {}, {}
        self.shared_layouts = {}
        require("layout_maps" in semantic.document, "missing explicit shared layout coordinate metadata")
        for identity, spec in semantic.mapping(semantic.document["layout_maps"]).items():
            fields = semantic.mapping(spec)
            variables = semantic.data(fields["variables"])
            shape = [semantic.scalar(x, {}) for x in semantic.data(fields["input_shape"])]
            require(
                len(variables) == len(shape) and prod(shape) <= 65536,
                "shared layout mapping exceeds bounded tile geometry",
            )
            pointer = semantic.document["buffer_origins"][identity]
            types = {
                n["data"]["dtype"]
                for n in semantic.nodes
                if n["type"] == "tirx.Buffer" and n["data"]["data"] == pointer
            }
            require(len(types) == 1, "ambiguous logical shared buffer element type")
            bits = ELEMENT_BITS[next(iter(types))]
            byte_map = defaultdict(set)
            for logical, coordinates in enumerate(product(*(range(n) for n in shape))):
                env = {v: Address(i) for v, i in zip(variables, coordinates)}
                offset = self.constant(fields["offset"], env)
                require(offset >= 0, "negative physical layout coordinate")
                for bit in range(bits):
                    byte_map[(logical * bits + bit) // 8].add((offset * bits + bit) // 8)
            self.shared_layouts[pointer] = byte_map
        # Layout objects remain in the serialized IR and are associated by exact
        # Buffer references in layout_map. Names are only for human inspection.
        for ref, node in enumerate(self.ir.nodes):
            if node["type"] == "tirx.SBlock":
                attrs = self.ir.mapping(node["data"]["annotations"])
                if "layout_map" in attrs:
                    pairs = self.ir.data(attrs["layout_map"])
                    for buffer, layout in zip(pairs[::2], pairs[1::2]):
                        self.layouts[buffer] = layout
                if "reducer_info_v2" in attrs:
                    pairs = self.ir.data(attrs["reducer_info_v2"])
                    for ptr, info in zip(pairs[::2], pairs[1::2]):
                        self.reducers[ptr] = self.ir.data(self.ir.mapping(info)["op"])
            elif node["type"] == "tirx.Call" and self.ir.data(node["data"]["op"]) == "tl.tileop.reduce":
                args = self.ir.data(node["data"]["args"])
                _, src = self.ir.call(args[0])
                _, dst = self.ir.call(args[1])
                axis = self.ir.scalar(args[3], {})
                remaining = [i for i in range(len(src) - 2) if i != axis]
                if len(remaining) == 1:
                    self.row_axes[self.ir.data(self.ir.data(src[0])["buffer"])["data"]] = remaining[0]
                    self.row_axes[self.ir.data(self.ir.data(dst[0])["buffer"])["data"]] = 0

    def geometry(self, ptr, starts, width, groups=None, access_bytes=None):
        view = super().geometry(ptr, starts, width, groups, access_bytes)
        if self.scope(ptr) not in ("shared", "shared.dyn") or view in self.physical_views:
            return view
        identity = self.buffer_ids.get(ptr)
        mapping = self.implementation["buffer_mapping"].get(identity)
        require(mapping is not None, f"lost physical allocation mapping for shared buffer {identity}")
        allocation, offset = mapping["allocation"], mapping["offset"]
        physical = self.implementation["allocations"][allocation]
        self.allocations.setdefault(
            allocation, dict(storage="tsm", bytes=physical["bytes"], slots=1, lane_stride=0)
        )
        v = self.views[view]
        v["allocation"] = allocation
        if ptr in self.shared_layouts:
            from gtsim_region_memory import union

            require(
                not any(v.get("shift", ZERO)),
                "symbolic shared translation through a nonlinear layout needs a residue proof",
            )
            layout = self.shared_layouts[ptr]
            addresses = {p for a, b in v["ranges"] for logical in range(a, b) for p in layout[logical]}
            v["ranges"] = [list(pair) for pair in union((p + offset, p + offset + 1) for p in addresses)]
        else:
            # No layout_map entry means the compiler kept the declared linear
            # storage layout, not that layout metadata can be discarded.
            v["ranges"] = [[a + offset, b + offset] for a, b in v["ranges"]]
        require(
            v["ranges"][-1][1] <= physical["bytes"], "logical view exceeds mapped physical shared storage"
        )
        self.physical_views.add(view)
        return view

    def contexts(self, environments, collective=False):
        return [dict(env, tid=0, __domain=i) for i, env in enumerate(environments)]

    def add_operation(self, operations, kind, depends=(), **work):
        if kind == "vector":
            work["grain_mode"] = "logical"
        return super().add_operation(operations, kind, depends, **work)

    def memory_operation(
        self,
        operations,
        view,
        write=False,
        depends=(),
        atomic=False,
        request_bytes=None,
        executed_bytes=None,
        path=None,
    ):
        # A logical parallel domain owns an effective-byte union. Per-thread
        # scalar load widths would charge packed FP4 bytes twice and broadcast
        # operands once per logical consumer. Neither is a tile byte footprint.
        return super().memory_operation(
            operations, view, write, depends, atomic, request_bytes=1, executed_bytes=None, path=path
        )

    def allocate(self, ref, env):
        b = self.ir.data(ref)
        ptr = b["data"]
        if ptr in self.local_sizes:
            return
        dtype, lanes = dtype_shape(b["dtype"])
        size = (
            prod(self.constant(x, env) for x in self.ir.data(b["shape"])) * ELEMENT_BITS[dtype] * lanes + 7
        ) // 8
        scope = self.scope(ptr)
        require(scope in ("local", "shared", "shared.dyn"), f"unsupported logical buffer scope {scope}")
        self.local_sizes[ptr] = size
        self.allocations["buffer" + str(ptr)] = dict(
            storage="register" if scope == "local" else "tsm", bytes=size, slots=1, lane_stride=0
        )

    def emit(self, ref, operations, reads, writes, **kwargs):
        if not operations:
            operations = [dict(id="empty", kind="delay", cycles=0, source="semantic ordering only")]
        name = super().emit(ref, operations, reads, writes, **kwargs)
        if name != "capture":
            self.region_origins[name] = self.origin
            self.templates[-1]["evidence"] = (
                f"semantic origin {self.origin}; logical tile domain, physical supplement by compiler-carried ID"
            )
        return name

    def tile_view(self, ref, env, slice_axis=None, slice_index=None):
        op, args = self.ir.call(ref)
        require(op == "tl.region", "tile operand must be an explicit region")
        load = self.ir.data(args[0], "tirx.BufferLoad")
        b = self.ir.data(load["buffer"])
        ptr = b["data"]
        shape = [self.constant(x, env) for x in self.ir.data(b["shape"])]
        strides = [self.constant(x, env) for x in self.ir.data(b["strides"])] or [
            prod(shape[i + 1 :]) for i in range(len(shape))
        ]
        extent = [self.constant(x, env) for x in args[2:]]
        require(len(shape) == len(extent) and all(x > 0 for x in extent), "invalid tile region rank/extents")
        start = [self.scalar(x, env) for x in self.ir.data(load["indices"])]
        original_extent = list(extent)
        if slice_axis is not None:
            start[slice_axis] = start[slice_axis].plus(Address(slice_index))
            extent[slice_axis] = 1
        for value, count, bound in zip(start, extent, shape):
            lo, hi = self.bounds(value)
            require(
                0 <= lo and hi + count <= bound,
                "tile region outside declared shape (masked tiles need an explicit partition)",
            )
        bits = ELEMENT_BITS[b["dtype"]]
        base = Address(self.constant(b["elem_offset"], env))
        for index, stride in zip(start, strides):
            base = base.plus(index.scale(stride))
        # Coalesce the maximal physically contiguous suffix. Rectangles retain
        # holes/strides, rather than charging their bounding box as useful bytes.
        count, axis = 1, len(shape) - 1
        while axis >= 0 and strides[axis] == count:
            count *= extent[axis]
            axis -= 1
        require(count * bits % 8 == 0, "sub-byte tile region needs packed-byte ownership proof")
        starts = []
        require(prod(extent[: axis + 1]) <= 65536, "tile rectangle decomposition exceeds analysis bound")
        for indices in product(*(range(n) for n in extent[: axis + 1])):
            value = base.plus(Address(sum(i * s for i, s in zip(indices, strides)))).scale(bits)
            require(
                value.base % 8 == 0 and all(s % 8 == 0 for s in value.shift), "unaligned packed tile view"
            )
            starts.append(Address(value.base // 8, tuple(s // 8 for s in value.shift)))
        view = self.geometry(ptr, starts, count * bits // 8)
        self.access_widths[view] = count * bits // 8
        return view, b["dtype"], prod(extent), original_extent

    def traffic(self, operations, view, write=False, depends=(), path=None):
        node = self.memory_operation(operations, view, write, depends, request_bytes=1, path=path)
        return [node] if node else list(depends)

    def details(self):
        require(
            self.origin in self.implementation["operations"], f"missing physical evidence for {self.origin}"
        )
        return self.implementation["operations"][self.origin]

    def parallel_domain(self, ref, env):
        """Collect a bounded logical element domain, independent of thread layout."""
        ir = self.ir
        kind, d = ir.kind(ref), ir.data(ref)
        if kind == "tirx.For" and d["kind"] == 1:
            count, lo = self.constant(d["extent"], env), self.constant(d["min"], env)
            result = []
            for i in range(lo, lo + count):
                result.extend(self.parallel_domain(d["body"], {**env, d["loop_var"]: Address(i)}))
                require(len(result) <= 65536, "parallel element geometry exceeds analysis bound")
            return result
        if kind == "tirx.AttrStmt" and ir.data(d["attr_key"]) == "gtsim.origin":
            return self.parallel_domain(d["body"], {**env, "__origin": ir.scalar(d["node"], {})})
        require(
            kind in ("tirx.BufferStore", "tirx.Evaluate"),
            "parallel body requires a single store/update; split compound parallel bodies explicitly",
        )
        return [(ref, env)]

    def pointwise_sample(self, ref, environments):
        d = self.ir.data(ref)
        contexts = self.contexts(environments)
        operations, reads = [], set()
        dest, dtype, width = self.buffer_access(d, contexts)
        deps = self.value_expression(d["value"], contexts, operations, reads)
        if not deps:
            deps = [
                self.add_operation(
                    operations,
                    "vector",
                    op="move" if reads else "fill",
                    dtype=dtype,
                    elements=len(contexts) * width,
                )
            ]
        self.traffic(operations, dest, True, deps)
        return dict(operations=operations, reads=sorted(reads), writes=[dest])

    def value_expression(self, ref, contexts, operations, reads):
        """Charge a pure value over its semantic evaluation domain.

        Fill/init has one scalar context, independent of destination tile size;
        pointwise/update has its logical element contexts. The common evaluator
        supplies loads, arithmetic, casts, bound values and internal dependencies.
        Explicit Let-bound values are reused; separate expression occurrences
        remain separate evaluations (no speculative cross-operation CSE).
        """
        self.expression_writes, self.expression_barrier = set(), False
        try:
            deps = self.expression(ref, contexts, operations, reads)
            require(
                not self.expression_writes and not self.expression_barrier,
                "value parameter has storage/synchronization side effects",
            )
            return deps
        except ValueError as error:
            self.fail(ref, f"semantic origin {self.origin}: unsupported value parameter: {error}")

    def pointwise(self, ref, environments, partitioned=False):
        store = self.ir.data(ref)
        dest = self.ir.data(store["buffer"])["data"]
        if dest in self.row_axes and not partitioned:
            index = self.ir.data(store["indices"])[self.row_axes[dest]]
            groups = defaultdict(list)
            for env in environments:
                groups[self.constant(index, env)].append(env)
            for row, group in groups.items():
                before = len(self.templates)
                self.pointwise(ref, group, True)
                for template in self.templates[before:]:
                    self.fusion_domains[template["id"]] = (dest, row)
            return
        sample = self.pointwise_sample(ref, environments)
        name = self.emit(ref, sample["operations"], set(sample["reads"]), set(sample["writes"]))
        # Distinct per-element indices, not a kernel name, prove pointwise
        # in-place updates. Cross-index recurrences keep their completion edge.
        indices = self.ir.data(store["indices"])
        indexed_reads = []
        from gtsim_tile_bundle import IR

        ir = IR.__new__(IR)
        ir.nodes = self.ir.nodes
        for expr in ir.expressions(store["value"]):
            if ir.kind(expr) == "tirx.BufferLoad":
                data = ir.data(expr)
                if ir.data(data["buffer"])["data"] == dest:
                    indexed_reads.append(ir.data(data["indices"]))
        equal = all(
            len(read) == len(indices)
            and all(
                self.scalar(a, env) == self.scalar(b, env)
                for env in environments
                for a, b in zip(read, indices)
            )
            for read in indexed_reads
        )
        if not equal:
            self.control_regions.add(name)
            self.boundaries.append(
                dict(
                    region=name,
                    category="algorithm",
                    reason="cross-index read/write dependence; no pointwise streaming proof",
                )
            )
        elif len(environments) >= 256 and len(environments) % 128 == 0:
            self.stream_candidates[name] = [
                self.pointwise_sample(ref, environments[i : i + 128])
                for i in range(0, len(environments), 128)
            ]

    def reduction(self, ref, args, env):
        source, dtype, count, shape = self.tile_view(args[0], env)
        destination, out, outputs, _ = self.tile_view(args[1], env)
        mode = self.ir.scalar(args[2], {})
        axis = self.constant(args[3], env)
        require(
            mode in ("sum", "max", "min") and 0 <= axis < len(shape), "unsupported reduction operator/axis"
        )
        require(count // shape[axis] == outputs and dtype == out, "reduction shape/dtype mismatch")
        require(self.constant(args[4], env) == 1, "accumulating reduce requires reducer epoch semantics")
        physical = self.details()["reduction"]
        require(physical is not None, "reduction missing lower communication evidence")
        # Keep each independent output row explicit. Later physical workspace
        # edges order rows which the lowered implementation stores at the same
        # address. The semantic axis never becomes a whole-tile reduction.
        row_axes = [i for i in range(len(shape)) if i != axis]
        require(len(row_axes) <= 1, "multi-axis output reduction partition not yet proved")
        for row in range(outputs):
            src = self.tile_view(args[0], env, row_axes[0], row)[0] if row_axes else source
            dst = self.tile_view(args[1], env, 0, row)[0] if row_axes else destination
            operations = []
            deps = self.traffic(operations, src)
            op = self.add_operation(
                operations,
                "vector",
                deps,
                op={"sum": "add", "max": "max", "min": "min"}[mode],
                dtype=dtype,
                elements=shape[axis] - 1,
            )
            deps = self.reduction_communication(operations, physical, [op], 1)
            self.traffic(operations, dst, True, deps)
            self.emit_reduction(ref, operations, {src}, {dst}, physical)

    def reduction_communication(self, operations, physical, depends, rows):
        """Supplement communication only: arithmetic belongs to semantic work."""
        span, stride = physical["span"], physical["stride"]
        require(
            span > 0 and span & (span - 1) == 0 and stride > 0 and stride & (stride - 1) == 0,
            "unsupported reduction participation geometry",
        )
        distance = span // 2
        deps = list(depends)
        while distance >= stride:
            if distance >= 32:
                require("allocation" in physical, "missing cross-warp workspace")
                store = self.add_operation(operations, "port", deps, port="TSM", bytes=span * 4 * rows)
                deps = [self.add_operation(operations, "port", [store], port="TSM", bytes=span * 4 * rows)]
            else:
                deps = [
                    self.add_operation(
                        operations, "vector", deps, op="shuffle_xor", dtype="float32", elements=span * rows
                    )
                ]
            distance //= 2
        return deps

    def emit_reduction(self, ref, operations, reads, writes, physical):
        workspace = physical.get("allocation")
        if workspace:
            allocation = self.implementation["allocations"][workspace]
            self.allocations.setdefault(
                workspace, dict(storage="tsm", bytes=allocation["bytes"], slots=1, lane_stride=0)
            )
            lo, hi = physical["range"]
            view = f"{workspace}:{lo}:{hi}"
            self.views[view] = dict(
                allocation=workspace, offset=0, shape=[hi - lo], dtype="uint8", ranges=[[lo, hi]]
            )
            # Workspace contents have no incoming value: the operation writes
            # its own partials before reading them. WAW encodes lifetime reuse.
            writes = writes | {view}
        name = self.emit(ref, operations, reads, writes)
        self.control_regions.add(name)
        self.boundaries.append(
            dict(
                region=name,
                category="algorithm",
                reason="reduction output waits for its full semantic reduction axis",
            )
        )
        if workspace:
            self.boundaries.append(
                dict(
                    region=name,
                    category="physical_reuse",
                    reason=f"lowered workspace {workspace} {physical['range']}; reused across output rows/operations",
                )
            )

    def intrinsic(self, ref, environments):
        require(len(environments) == 1, "tile intrinsic needs one tile domain")
        env = environments[0]
        ir = self.ir
        value = ir.data(ref)["value"]
        if ir.kind(value) in ("ir.IntImm", "ir.FloatImm"):
            return
        name, args = ir.call(value)
        ops, reads, writes = [], set(), set()
        if name == "tl.tileop.copy":
            require(len(args) == 2, f"semantic origin {self.origin}: unsupported copy parameters")
            src, dtype, count, _ = self.tile_view(args[0], env)
            dst, out, dest_count, _ = self.tile_view(args[1], env)
            require(count == dest_count, "copy source/destination element count mismatch")
            require(
                not self.details()["other_async"],
                "non-AIU asynchronous copy needs an explicit route/group mapping",
            )
            path = "l2" if self.details()["aiu"] else "kvd"
            deps = self.traffic(ops, src, path=path)
            if dtype != out:
                deps = [
                    self.add_operation(
                        ops,
                        "vector",
                        deps,
                        op="cast_bf16" if out == "bfloat16" and dtype == "float32" else "cast",
                        dtype=dtype,
                        output_dtype=out,
                        elements=count,
                    )
                ]
            elif (
                self.allocations[self.views[src]["allocation"]]["storage"]
                == self.allocations[self.views[dst]["allocation"]]["storage"]
                == "register"
            ):
                deps = [self.add_operation(ops, "vector", deps, op="move", dtype=dtype, elements=count)]
            self.traffic(ops, dst, True, deps)
            reads.add(src)
            writes.add(dst)
        elif name == "tl.tileop.fill" or name == "tl.tileop.reducer_init":
            require(
                len(args) in ((1, 2) if name == "tl.tileop.reducer_init" else (2,)),
                f"semantic origin {self.origin}: unexpected {name} parameters",
            )
            dst, dtype, count, _ = self.tile_view(args[0], env)
            deps = []  # Omitted reducer seed is its constant identity.
            if len(args) == 2:
                value_type, width = dtype_shape(ir.data(args[1])["dtype"])
                require(width == 1, f"semantic origin {self.origin}: initialization needs a scalar value")
                deps = self.value_expression(args[1], self.contexts([env]), ops, reads)
                if value_type != dtype and ir.kind(args[1]) not in ("ir.IntImm", "ir.FloatImm"):
                    deps = [
                        self.add_operation(
                            ops, "vector", deps, op="cast", dtype=value_type, output_dtype=dtype, elements=1
                        )
                    ]
            op = self.add_operation(ops, "vector", deps, op="fill", dtype=dtype, elements=count)
            self.traffic(ops, dst, True, [op])
            writes.add(dst)
            if name == "tl.tileop.reducer_init":
                _, region_args = ir.call(args[0])
                ptr = ir.data(ir.data(region_args[0])["buffer"])["data"]
                require(
                    ptr in self.reducers and ptr not in self.reducer_seeds,
                    f"semantic origin {self.origin}: invalid/reopened reducer epoch",
                )
                require(
                    self.reducers[ptr] in ("sum", "max", "min"),
                    f"semantic origin {self.origin}: unsupported reducer operation {self.reducers[ptr]}",
                )
                self.reducer_seeds[ptr] = len(args) == 2
        elif name == "tl.tileop.gemm":
            require(len(args) == 13, f"semantic origin {self.origin}: unsupported GEMM operand protocol")
            # The remaining dense-GEMM slots are static geometry/policy, not
            # silently ignored value expressions. Barrier/scaled protocols need
            # separate semantics and must not lose their source dependencies.
            controls = [self.constant(x, env) for x in args[3:]]
            require(controls[7] == 0, f"semantic origin {self.origin}: GEMM barrier operand unsupported")
            a, dtype, acount, ashape = self.tile_view(args[0], env)
            b, dtype_b, bcount, bshape = self.tile_view(args[1], env)
            c, out, ccount, cshape = self.tile_view(args[2], env)
            require(
                self.allocations[self.views[c]["allocation"]]["storage"] == "register",
                f"semantic origin {self.origin}: non-register GEMM accumulator needs a traffic mapping",
            )
            ta, tb, m, n, k = controls[:5]
            require(ta in (0, 1) and tb in (0, 1) and controls[6] in (0, 1), "invalid GEMM flags")
            require(
                acount == m * k
                and bcount == k * n
                and ccount == m * n
                and ashape[-2:] == ([k, m] if ta else [m, k])
                and bshape[-2:] == ([n, k] if tb else [k, n])
                and cshape[-2:] == [m, n],
                f"semantic origin {self.origin}: GEMM shapes/geometry mismatch",
            )
            require(dtype == dtype_b, "mixed operand GEMM type needs explicit conversion")
            require(
                self.details()["matrix_types"] == [dtype],
                "semantic/lower GEMM dtype mismatch; extra lowering conversion needs an explicit replacement rule",
            )
            deps = self.traffic(ops, a) + self.traffic(ops, b)
            self.add_operation(
                ops,
                "cube",
                deps,
                dtype=dtype,
                output_dtype=out,
                mnk=[self.constant(x, env) for x in args[5:8]],
            )
            reads.update([a, b])
            if not self.constant(args[9], env):
                reads.add(c)
            writes.add(c)
        elif name == "tl.tileop.reduce":
            require(len(args) == 5, f"semantic origin {self.origin}: unsupported reduction parameters")
            self.reduction(ref, args, env)
            return
        elif name == "tl.tileop.finalize_reducer_v2":
            require(len(args) == 2, f"semantic origin {self.origin}: unsupported finalize parameters")
            src, dtype, count, _ = self.tile_view(args[0], env)
            dst, out, n, _ = self.tile_view(args[1], env)
            require(dtype == out and n == count, "reducer finalize shape mismatch")
            physical = self.details()["reduction"]
            require(physical is not None, "reducer finalization requires communication evidence")
            deps = self.reduction_communication(ops, physical, [], count)
            _, region_args = ir.call(args[0])
            ptr = ir.data(ir.data(region_args[0])["buffer"])["data"]
            require(ptr in self.reducer_seeds, f"semantic origin {self.origin}: finalize without init")
            if self.reducer_seeds.pop(ptr):
                # Compiler API: seed is captured at init and combined once per
                # logical output, after reducing physical partials. Never per
                # update, chunk, or replicated participant.
                deps = [
                    self.add_operation(
                        ops,
                        "vector",
                        deps,
                        op={"sum": "add", "max": "max", "min": "min"}[self.reducers[ptr]],
                        dtype=dtype,
                        elements=count,
                    )
                ]
            moved = self.add_operation(ops, "vector", deps, op="move", dtype=dtype, elements=count)
            self.traffic(ops, dst, True, [moved])
            self.emit_reduction(ref, ops, {src}, {dst}, physical)
            return
        elif name == "tirx.ptx_commit_group":
            require(not args, f"semantic origin {self.origin}: unsupported commit parameters")
            if self.open_groups:
                self.groups.append(self.open_groups)
                self.open_groups = []
            return
        elif name == "tirx.ptx_wait_group":
            require(len(args) == 1, f"semantic origin {self.origin}: unsupported wait parameters")
            count = self.constant(args[0], env)
            require(count >= 0, "negative async wait count")
            groups = self.groups[: max(0, len(self.groups) - count)]
            self.groups = self.groups[len(groups) :]
            if groups:
                parents = [r for group in groups for r in group]
                self.fence = self.emit(ref, [], set(), set(), extra=parents)
            return
        else:
            self.fail(ref, "unsupported semantic tile operation " + name)
        emitted = self.emit(ref, ops, reads, writes)
        if name == "tl.tileop.copy" and self.details()["aiu"]:
            require(
                not self.in_parameter_loop, "AIU group association across repeated phases is not yet proved"
            )
            self.open_groups.append(emitted)

    def reducer_update(self, ref, environments):
        ir = self.ir
        name, args = ir.call(ir.data(ref)["value"])
        require(name == "tl.reducer_update", "unsupported parallel intrinsic " + name)
        require(len(args) == 2, f"semantic origin {self.origin}: unsupported reducer update parameters")
        destination = ir.data(args[0], "tirx.BufferLoad")
        ptr = ir.data(destination["buffer"])["data"]
        require(ptr in self.reducers, "reducer update missing epoch operator metadata")
        contexts = self.contexts(environments)
        dst, dtype, _ = self.buffer_access(destination, contexts)
        ops, reads = [], {dst}
        deps = self.value_expression(args[1], contexts, ops, reads)
        self.add_operation(
            ops,
            "vector",
            deps,
            op={"sum": "add", "max": "max", "min": "min"}[self.reducers[ptr]],
            dtype=dtype,
            elements=len(contexts),
        )
        region = self.emit(ref, ops, reads, {dst})
        self.control_regions.add(region)
        self.boundaries.append(
            dict(
                region=region,
                category="algorithm",
                reason="reducer epoch update; finalize consumes all loop contributions",
            )
        )

    def walk(self, ref, env, in_loop=False):
        ir = self.ir
        kind, d = ir.kind(ref), ir.data(ref)
        if kind == "tirx.SBlockRealize":
            require(self.constant(d["predicate"], env), "predicated semantic block is not statically true")
            self.walk(d["block"], env, in_loop)
        elif kind == "tirx.SBlock":
            require(not ir.data(d["match_buffers"]), "logical match-buffer aliases require explicit mapping")
            for buffer in ir.data(d["alloc_buffers"]):
                self.allocate(buffer, env)
            if d.get("init"):
                self.walk(d["init"], env, in_loop)
            self.walk(d["body"], env, in_loop)
        elif kind == "tirx.AttrStmt" and ir.data(d["attr_key"]) == "gtsim.origin":
            previous = self.origin
            self.origin = ir.scalar(d["node"], {})
            self.walk(d["body"], env, in_loop)
            self.origin = previous
        elif kind == "tirx.For" and d["kind"] == 1:
            domain = self.parallel_domain(ref, env)
            if not domain:
                return
            leaves = {r for r, e in domain}
            require(len(leaves) == 1, "nonuniform parallel body")
            leaf = domain[0][0]
            environments = [e for r, e in domain]
            previous = self.origin
            self.origin = environments[0].get("__origin", previous)
            (self.pointwise if ir.kind(leaf) == "tirx.BufferStore" else self.reducer_update)(
                leaf, environments
            )
            self.origin = previous
        elif kind == "tirx.BufferStore":
            self.pointwise(ref, [env])
        elif kind == "tirx.For":
            count, lo = self.constant(d["extent"], env), self.constant(d["min"], env)
            require(d["kind"] in (0, 3) and not d["thread_binding"], "unsupported semantic loop schedule")
            if count > 8 and not in_loop:
                self.parameterized_loop(ref, env, count, lo)
            else:
                require(0 <= count <= 65536, "serial tile loop exceeds analysis bound")
                for i in range(lo, lo + count):
                    self.walk(d["body"], {**env, d["loop_var"]: Address(i)}, True)
        else:
            super().walk(ref, env, in_loop)

    def compile(self):
        result = super().compile()
        require(not self.reducer_seeds, "reducer epoch missing finalization")
        require(not self.open_groups and not self.groups, "unwaited AIU groups at semantic kernel exit")
        physical = self.implementation
        used = {v["allocation"] for v in result["views"].values()}
        result["allocations"] = {k: v for k, v in result["allocations"].items() if k in used}
        result["cta"].update(
            register_bytes=physical["register_bytes"],
            tsm_bytes=physical["tsm_bytes"],
            source=physical["register_source"],
        )
        result["provenance"] = (
            f"dual-stage semantic tile IR for {self.ir.kernel}; compiler-carried origin association"
        )
        result["assumptions"] = [
            "Tile arithmetic is charged once from semantic domains; lower reduction communication is a supplement, not duplicate arithmetic.",
            "Logical pointwise streaming is a microarchitecture exploration approximation, not a claim about emitted instruction scheduling.",
            "Each semantic memory expression charges its effective-byte union; packed sub-byte values and broadcasts do not multiply physical bytes by scalar consumer count.",
            "Fill/reducer initialization evaluates its scalar value once per semantic invocation, then broadcasts; explicit Let-bound values are reused, separate expression occurrences are not implicitly CSE'd.",
            physical["register_source"],
            "Whole-row reduction completion and physical workspace reuse are preserved; unsupported semantic/physical mappings reject prediction.",
        ]
        result["analysis"].update(
            frontend="dual-stage-tile-ir-v1",
            region_origins=self.region_origins,
            boundaries=self.boundaries,
            implementation=physical,
            layout_nodes={str(k): v for k, v in self.layouts.items()},
        )
        return result


def compile_bundle(bundle, profile, inputs=None, kernel=None):
    require(profile.basic, "dual-stage tile input currently supports the basic microarchitecture model")
    require(
        not inputs, "tile bundle must be statically bound at compilation; late input overrides are forbidden"
    )
    stages, associations = validate(bundle)
    require(kernel in (None, bundle["provenance"]["kernel"]), "bundle kernel selection mismatch")
    extractor = TileExtractor(stages["semantic"], stages["device"], associations["device"])
    result = extractor.compile()
    result["request_quantum_bytes"] = 1
    infer_pipeline(
        result,
        extractor.stream_candidates,
        extractor.control_regions,
        profile,
        fusion_domains=extractor.fusion_domains,
        periodic=True,
    )
    result["analysis"]["origin_associations"] = associations
    result["analysis"]["bundle_sha256"] = bundle["bundle_sha256"]
    result["analysis"]["compiler_provenance"] = bundle["provenance"]
    result["analysis"]["export_seconds"] = bundle.get("export_seconds")
    known = {item.get("region") for item in result["analysis"]["boundaries"]}
    for reason in result["analysis"].get("conservative_boundaries", []):
        region = reason.split(":", 1)[0]
        if region not in known:
            result["analysis"]["boundaries"].append(dict(region=region, category="analysis", reason=reason))
    return result
