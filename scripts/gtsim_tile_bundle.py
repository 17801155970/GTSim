"""Validate and join compiler-carried origins without building a low-level DAG."""

from collections import defaultdict
from copy import deepcopy
from math import prod

from gtsim_tile_export import SCHEMA, COMPILER_COMMIT, PIPELINE_SHA256, ORIGIN, digest
from gtsim_tilelang import TIR, ELEMENT_BITS, dtype_shape, ALLREDUCE, MMA
from gtsim_region_model import require


class IR(TIR):
    """Structural access only; accepts host/device and pre-lowering PrimFuncs."""

    def __init__(self, document):
        self.document = document
        self.nodes = document["nodes"]
        module = self.data(document["root_index"], "ir.IRModule")
        functions = self.data(module["functions"], "ffi.Map")
        require(len(functions) == 2, "tile bundle requires exactly one PrimFunc per stage")
        self.fn = self.data(functions[1], "tirx.PrimFunc")
        self.body = self.fn["body"]
        self.kernel = self.data(self.data(functions[0])["name_hint"])
        self.attrs = self.mapping(self.data(self.fn["attrs"])["__dict__"])

    def children(self, ref):
        kind, data = self.kind(ref), self.data(ref)
        if kind == "tirx.SeqStmt":
            return self.data(data["seq"])
        if kind == "tirx.SBlockRealize":
            return [data["block"]]
        return [data[k] for k in ("init", "body", "then_case", "else_case") if data.get(k)]

    def statements(self, ref):
        yield ref
        for child in self.children(ref):
            yield from self.statements(child)

    def origin(self, ref):
        data = self.data(ref)
        if self.kind(ref) == "tirx.AttrStmt" and self.data(data["attr_key"]) == ORIGIN:
            return self.scalar(data["node"], {})
        return None

    def occurrences(self):
        result = defaultdict(list)
        for ref in self.statements(self.body):
            if identity := self.origin(ref):
                result[identity].append(ref)
        return dict(result)

    def expressions(self, ref):
        """Traverse expression references, not layout maps or source metadata."""
        yield ref
        kind, data = self.kind(ref), self.data(ref)
        keys = {
            "tirx.Call": ("args",),
            "tirx.BufferLoad": ("indices",),
            "tirx.BufferStore": ("indices", "value"),
            "tirx.Evaluate": ("value",),
            "tirx.Cast": ("value",),
            "tirx.Broadcast": ("value",),
            "tirx.Ramp": ("base", "stride", "lanes"),
            "tirx.Select": ("condition", "true_value", "false_value"),
        }.get(kind, ("a", "b") if isinstance(data, dict) and "a" in data else ())
        for key in keys:
            child = data.get(key)
            if child:
                refs = self.data(child) if self.kind(child) == "ffi.Array" else [child]
                for item in refs:
                    yield from self.expressions(item)

    def scope(self, pointer):
        annotation = self.data(self.data(pointer)["type_annotation"])
        return self.data(annotation["storage_scope"])


def validate(bundle):
    require(bundle.get("schema") == SCHEMA, "unsupported tile bundle schema")
    sealed = {k: v for k, v in bundle.items() if k not in ("bundle_sha256", "export_seconds")}
    require(
        digest(sealed) == bundle.get("bundle_sha256"),
        "tile bundle seal mismatch (mixed or edited compilation)",
    )
    provenance = bundle["provenance"]
    require(provenance["compiler_commit"] == COMPILER_COMMIT, "unreviewed compiler revision")
    require(provenance["target"] == "ppu_15", "tile bundle target mismatch")
    require(provenance.get("origin_protocol") == "compiler-carried-attr-v1", "missing origin protocol")
    require(
        provenance.get("compiler_files", {}).get("tilelang/ppu/pipeline.py") == PIPELINE_SHA256,
        "unreviewed PPU pass pipeline fingerprint",
    )
    order = [
        "tl.PipelinePlanning",
        "tl.InjectSoftwarePipeline",
        "tl.ppu.LayoutInference",
        "attach_origins",
        "tl.ReducerPlanAndMaterialize",
        "tl.ppu.LowerTileOp",
    ]
    passes = provenance.get("passes", [])
    require(all(passes.count(p) == 1 for p in order), "compiler stage sequence missing/ambiguous")
    positions = [passes.index(p) for p in order]
    require(positions == sorted(positions), "compiler pass order changed")
    required = {"semantic", "materialized", "tile_lowered", "device"}
    require(set(bundle["artifacts"]) == required, "missing compilation stage artifact")
    stages = {}
    for name, artifact in bundle["artifacts"].items():
        require(digest(artifact["ir"]) == artifact["sha256"], f"{name}: artifact hash mismatch")
        stages[name] = IR(artifact["ir"])
    buffer_ids = set(stages["semantic"].document.get("buffer_origins", {}))
    require(
        buffer_ids
        and all(set(ir.document.get("buffer_origins", {})) == buffer_ids for ir in stages.values()),
        "lost/mismatched buffer origin identities",
    )
    require(stages["semantic"].kernel == provenance["kernel"], "semantic kernel identity mismatch")
    identities = bundle["origins"]
    require(len(identities) == len(set(identities)) and identities, "duplicate/empty origin identities")
    associations = {}
    for name, ir in stages.items():
        occurrences = ir.occurrences()
        require(set(occurrences) == set(identities), f"{name}: lost/unknown operation origins")
        if name == "semantic":
            require(all(len(v) == 1 for v in occurrences.values()), "semantic origins must be unique")
            fragment = any(
                n["type"] == "ir.PointerType"
                and ir.data(n["data"]["storage_scope"]) in ("local.fragment", "local.reducer")
                for n in ir.nodes
            )
            require(
                not fragment or any(n["type"] in ("tl.Fragment", "tl.PartialFragment") for n in ir.nodes),
                "missing structured fragment layout metadata",
            )
            shared_layout_ids = set()
            ptr_ids = {ptr: identity for identity, ptr in ir.document["buffer_origins"].items()}
            for ref in ir.statements(ir.body):
                if ir.kind(ref) == "tirx.SBlock":
                    attrs = ir.mapping(ir.data(ref)["annotations"])
                    if "layout_map" in attrs:
                        pairs = ir.data(attrs["layout_map"])
                        values = pairs[1::2]
                        require(
                            all(
                                ir.kind(v) in ("tl.Layout", "tl.Fragment", "tl.PartialFragment")
                                for v in values
                            ),
                            "layout_map has missing/invalid structured metadata",
                        )
                        for buffer, layout in zip(pairs[::2], values):
                            ptr = ir.data(buffer)["data"]
                            if ir.scope(ptr) in ("shared", "shared.dyn"):
                                require(ptr in ptr_ids, "shared layout buffer has no origin")
                                shared_layout_ids.add(ptr_ids[ptr])
            require(
                "layout_maps" in ir.document
                and set(ir.mapping(ir.document["layout_maps"])) == shared_layout_ids,
                "missing/mismatched shared layout coordinate metadata",
            )
        associations[name] = occurrences
    return stages, associations


def prepare_semantic(upper, lower):
    """Adapt launch/parameter envelopes only, leaving semantic statements intact.

    The inherited expression/range evaluator expects device parameter pointers.
    Buffer identity comes from the PrimFunc's explicit buffer_map, not its name.
    Launch extents are from the same compilation's device PrimFunc.
    """
    doc = deepcopy(upper.document)
    ir = IR(doc)

    def append(kind, data):
        index = len(ir.nodes)
        ir.nodes.append(dict(type=kind, data=data))
        return index

    def string(value):
        return append("ffi.String", value)

    def imm(value):
        return append("ir.IntImm", dict(dtype="int32", value=int(value)))

    mapping = ir.data(ir.fn["buffer_map"])
    buffers = dict(zip(mapping[::2], mapping[1::2]))
    params = ir.data(ir.fn["params"])
    require(all(p in buffers for p in params), "bind all scalar parameters before tile export")
    ir.nodes[ir.fn["params"]]["data"] = [ir.data(buffers[p])["data"] for p in params]
    launch = lower.mapping(lower.attrs["thread_extent"])
    values = []
    for tag, value in launch.items():
        values.extend([string(tag), imm(lower.scalar(value, {}))])
    attrs = ir.data(ir.data(ir.fn["attrs"])["__dict__"])
    attrs.extend([string("thread_extent"), append("ffi.Map", values)])
    shared = (
        lower.scalar(lower.attrs["dyn_shared_memory_buf"], {})
        if "dyn_shared_memory_buf" in lower.attrs
        else 0
    )
    attrs.extend([string("dyn_shared_memory_buf"), imm(shared)])
    # Logical fragment arrays have whole-tile geometry, not per-thread storage.
    # The evaluator uses tid=0 and one logical lane for them.
    for node in ir.nodes:
        if node["type"] == "ir.PointerType":
            key = node["data"]["storage_scope"]
            if ir.data(key) in ("local.fragment", "local.reducer"):
                node["data"]["storage_scope"] = string("local")
    return doc


def implementation_summary(ir, associations):
    """Physical allocation and intrinsic evidence, never operation timing nodes."""
    launch = {k: ir.scalar(v, {}) for k, v in ir.mapping(ir.attrs["thread_extent"]).items()}
    threads = prod(launch.get("threadIdx." + a, 1) for a in "xyz")
    registers, allocations, aliases = 0, {}, {}
    for ref in ir.statements(ir.body):
        kind, data = ir.kind(ref), ir.data(ref)
        if kind == "tirx.AllocBuffer":
            b = ir.data(data["buffer"])
            dtype, lanes = dtype_shape(b["dtype"])
            size = (
                prod(ir.scalar(x, {}) for x in ir.data(b["shape"])) * ELEMENT_BITS[dtype] * lanes + 7
            ) // 8
            ptr = b["data"]
            allocations[ptr] = dict(bytes=size, scope=ir.scope(ptr), node=ref)
            if ir.scope(ptr) == "local":
                registers += size * threads
        if kind == "tirx.Bind" and ir.data(data["var"])["dtype"] == "handle":
            value = data["value"]
            if ir.kind(value) == "tirx.Call":
                name, args = ir.call(value)
                if name == "tirx.handle_add_byte_offset":
                    aliases[data["var"]] = (args[0], ir.scalar(args[1], {}))

    def pointer(ptr):
        offset, seen = 0, set()
        while ptr in aliases:
            require(ptr not in seen, "cyclic physical buffer alias")
            seen.add(ptr)
            ptr, step = aliases[ptr]
            offset += step
        return ptr, offset

    operations = {}
    for identity, refs in associations.items():
        calls, workspaces, matrix_types = set(), [], set()
        for ref in refs:
            for stmt in ir.statements(ir.data(ref)["body"]):
                for expr in ir.expressions(stmt):
                    if ir.kind(expr) != "tirx.Call":
                        continue
                    name, args = ir.call(expr)
                    if name == "tirx.ptx_mma":
                        encoding = [ir.scalar(a, {}) for a in args[:6]]
                        shape, layout_a, layout_b, type_a, type_b, accumulator = encoding
                        require(
                            (shape, type_a) in MMA
                            and type_a == type_b
                            and (layout_a, layout_b, accumulator) == ("row", "col", "fp32"),
                            "unsupported lower matrix encoding",
                        )
                        matrix_types.add(MMA[shape, type_a][1])
                    if name == "tirx.call_extern":
                        name += ":" + ir.scalar(args[0], {})
                        match = ALLREDUCE.fullmatch(ir.scalar(args[0], {}))
                        if match:
                            reducer, span, stride, offset = match.groups()
                            item = dict(
                                op=reducer, span=int(span), stride=int(stride), offset=int(offset), node=expr
                            )
                            if len(args) == 3:
                                op, access = ir.call(args[2])
                                require(
                                    op == "tirx.tvm_access_ptr", "unrecognized reduction workspace pointer"
                                )
                                ptr, base = pointer(access[1])
                                typ = ir.data(access[0])["dtype"]
                                width = ELEMENT_BITS[typ] // 8
                                lo = base + ir.scalar(access[2], {}) * width
                                size = ir.scalar(access[3], {}) * width
                                require(
                                    ptr in allocations and allocations[ptr]["scope"].startswith("shared"),
                                    "reduction workspace missing physical shared allocation",
                                )
                                require(
                                    0 <= lo < lo + size <= allocations[ptr]["bytes"],
                                    "workspace outside allocation",
                                )
                                item.update(allocation=f"physical{ptr}", range=[lo, lo + size])
                            workspaces.append(item)
                    calls.add(name)
        # Cloned instructions are evidence, not extra dynamic work. Semantic
        # loop domains determine work exactly once; differing implementations
        # must not be guessed from the first clone.
        reductions = {
            (w["op"], w["span"], w["stride"], w["offset"], w.get("allocation"), tuple(w.get("range", [])))
            for w in workspaces
        }
        require(len(reductions) <= 1, f"{identity}: nonuniform reduction implementations")
        operations[identity] = dict(
            device_nodes=refs,
            calls=sorted(calls),
            aiu="tl.ppu_aiu_load" in calls,
            other_async=bool(calls & {"tl.ptx_cp_async", "tirx.ptx_cp_async"}),
            matrix_types=sorted(matrix_types),
            reduction=workspaces[0] if workspaces else None,
        )
    shared = ir.scalar(ir.attrs["dyn_shared_memory_buf"], {}) if "dyn_shared_memory_buf" in ir.attrs else 0
    buffer_mapping = {}
    for identity, ptr in ir.document.get("buffer_origins", {}).items():
        base, offset = pointer(ptr)
        if base in allocations:
            buffer_mapping[identity] = dict(allocation=f"physical{base}", offset=offset)
    return dict(
        register_bytes=registers,
        tsm_bytes=shared,
        threads=threads,
        buffer_mapping=buffer_mapping,
        register_source="sum of final device local array allocations times thread count; scalar register liveness/spill not inferred",
        allocations={f"physical{p}": a for p, a in allocations.items()},
        operations=operations,
    )
