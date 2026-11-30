"""Cached geometry must preserve DAG bytes, lifetimes and rejection semantics."""
import gzip
import json
from math import prod
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gtsim_tilelang as f

FIXTURES = Path(__file__).parent / "data/tilelang"


def uncached_local(self, ptr, starts, count, dtype, lanes):
    limit = self.allocation_bytes.get(ptr)
    f.require(self.scope(ptr) == "local" and limit is not None, "expected a declared local allocation")
    f.require(0 <= min(starts) and (max(starts) + count) * f.ELEMENT_BITS[dtype] <= limit * 8,
              "local operand outside allocation")
    offsets, sizes = f.packed_bytes(starts, count, dtype)
    return tuple(f.Span(("local", ptr, lane), start, start + size)
                 for lane, start, size in zip(lanes, offsets, sizes))


def uncached_layout(self, ref):
    buf = self.ir.data(ref)
    return (buf, tuple(self.ir.data(buf["shape"])), tuple(self.ir.data(buf["strides"])),
            None, None, None, f.dtype_shape(buf["dtype"]))


def differential():
    for name, inputs in [("aiu_on", None), ("aiu_off", None), ("copy_2d", None),
                         ("tail_add_fp32", None), ("fused_cast", None), ("softmax128", None),
                         ("deepseek_v41/gemm_fp4", None), ("deepseek_v41/act_fp4_qdq", None),
                         ("official/mhc_post", {"num_tokens": 4096}),
                         ("official/mhc_pre_fuse", {"num_tokens": 2048})]:
        doc = json.loads(gzip.decompress((FIXTURES / (name + ".json.gz")).read_bytes()))
        ir = f.TIR(doc, inputs)
        grid, threads = f.launch_geometry(ir)
        warps = (threads + 31) // 32
        for block in sorted({0, min(1, prod(grid)-1), prod(grid)-1}):
            nodes, peak = f.build_block(ir, grid, warps, block, True)
            expected = f.serialize((prod(grid), warps, ir.shared), nodes)
            with patch.object(f.Block, "local", uncached_local), patch.object(f.Block, "buffer_layout", uncached_layout), \
                    patch.object(f, "fragment_geometry", f.fragment_geometry.__wrapped__):
                nodes, uncached_peak = f.build_block(ir, grid, warps, block, True)
                assert f.serialize((prod(grid), warps, ir.shared), nodes) == expected, (name, block)
                assert peak == uncached_peak, (name, block)


def bounds_and_masks():
    class LocalBlock(f.Block):
        def scope(self, ptr):
            return "local"
    block = LocalBlock.__new__(LocalBlock)
    block.allocation_bytes = {1: 32}
    block.local_geometry = {}
    for dtype in ("float4_e2m1fn", "float16", "int32"):
        for lanes in ((0,), (0, 3, 31), tuple(range(32))):
            starts = tuple(lane % 3 for lane in lanes)
            expected = uncached_local(block, 1, starts, 3, dtype, lanes)
            assert block.local(1, starts, 3, dtype, lanes) == expected
            assert block.local(1, starts, 3, dtype, lanes) is block.local(1, starts, 3, dtype, lanes)
    block.local(1, (0,), 8, "int32", (0,))
    block.allocation_bytes[1] = 4
    try:
        block.local(1, (0,), 8, "int32", (0,))
    except ValueError:
        pass
    else:
        raise AssertionError("cached access bypassed a changed allocation bound")
    f.fragment_geometry.cache_clear()
    first = f.fragment_offsets(0, 0, (0,4096), 0, False, "CTA 0")
    assert first == f.fragment_offsets(0, 0, (0,4096), 0, False, "CTA 37")
    assert f.fragment_geometry.cache_info().hits == 1
    for context in ("CTA 3 IR 7", "CTA 5 IR 11"):
        try:
            f.fragment_offsets(0, 0, (0,8), 0, False, context)
        except ValueError as error:
            assert context in str(error)
        else:
            raise AssertionError("cached fragment ignored smaller bounds")


def dynamic_buffer():
    doc = json.loads(gzip.decompress((FIXTURES / "copy_fp16.json.gz").read_bytes()))
    ir = f.TIR(doc)
    load = next(e["data"] for e in ir.nodes if e["type"] == "tirx.BufferLoad")
    buf = ir.data(load["buffer"])
    dim = len(ir.nodes)
    ir.nodes.append(dict(type="tirx.Var", data=dict(dtype="int32", name=buf["name"])))
    ir.data(buf["shape"])[0] = dim
    ir.nodes[load["indices"]] = dict(type="ffi.Array", data=[buf["elem_offset"]])
    block = f.Block(ir, 0, {}, 1, [])
    env = {"active": (0,), "lane": 0, "warp_start": 0, dim: 1}
    block.vector(load, env)
    try:
        block.vector(load, {**env, dim: 0})
    except ValueError:
        pass
    else:
        raise AssertionError("dynamic shape was cached as a value")


if __name__ == "__main__":
    bounds_and_masks()
    dynamic_buffer()
    differential()
    print("Geometry differential, bounds, partial lanes, packed dtype and dynamic shape checks passed")
