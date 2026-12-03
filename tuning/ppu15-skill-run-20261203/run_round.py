"""Reproduce one fixed-profile PPU15 scheduling sweep, without changing the engine."""
from pathlib import Path
import copy
import gzip
import hashlib
import json
import math
import platform
import sys
import time

BASE = Path(__file__).resolve().parent
ROOT = BASE / "upstream"
OUT = BASE / "results"
OUT.mkdir(exist_ok=True)
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tuning/ppu15-1203")]
from bf16 import document
from bf16_pipeline import pipeline, audit_staging
from gtsim_region_model import Program, Profile, default_profile
from gtsim_region_runtime import Simulator
from gtsim_region_tile import compile_bundle
from gtsim_templates import coordinates


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


profile = Profile(default_profile(), model="basic")
save(OUT / "environment.json", dict(
    upstream_commit="e6a53c68e4355699142ff54a9f8f242a942fef71",
    python=sys.version, platform=platform.platform(), profile_sha256=profile.sha256,
    effective_parameters=profile.effective_parameters(), cold_cache=True,
    launch_overhead_included=False, numerical_hardware_validation=False))
rows = []


def run(name, doc, audit, group):
    folder = OUT / name
    save(folder / "program.region.json", doc)
    save(folder / "audit.json", audit)
    start = time.perf_counter()
    program = Program(doc, profile)
    work = program.summary()
    build_seconds = time.perf_counter() - start
    lanes = {}
    def trace(event):
        if event["event"] != "service":
            return
        for resource in event["work_cycles"]:
            if resource.startswith("private:"):
                continue
            segments = lanes.setdefault(resource, [])
            a, b = event["cycle"], event["end"]
            if segments and abs(segments[-1][1] - a) < 1e-8:
                segments[-1][1] = b
            else:
                segments.append([a, b])
    start = time.perf_counter()
    receipt = Simulator(program, trace=trace, trace_ctas=[0]).run()
    seconds = time.perf_counter() - start
    receipt.update(wall_seconds=seconds, build_seconds=build_seconds,
                   ctas=program.ctas, effective_parameters=profile.effective_parameters())
    save(folder / "report.json", receipt)
    save(folder / "trace-cta0.json", dict(units="core_cycles", physical_cta=0,
        logical_coordinates=coordinates(0, doc["grid"], doc.get("swizzle", 0)),
        full_launch_cycles=receipt["cycles"], lanes=lanes))
    row = dict(name=name, group=group, grid=doc["grid"], ctas=program.ctas,
               microseconds=receipt["microseconds"], cycles=receipt["cycles"],
               wall_seconds=seconds, build_seconds=build_seconds,
               profile_sha256=profile.sha256,
               program_sha256=hashlib.sha256((folder / "program.region.json").read_bytes()).hexdigest())
    rows.append(row)
    save(OUT / "summary.json", rows)
    print(json.dumps(row), flush=True)
    return receipt


def gemm_audit(doc, bn, bk, double):
    assert 49152 % bn == 0 and 7168 % bk == 0
    assert doc["grid"] == [49152 // bn, 1, 1]
    if double:
        audit_staging(doc, bn, bk)
    else:
        for a in ("A", "B"):
            view = doc["views"][a]
            expected = [[2 * (r * 7168), 2 * (r * 7168 + bk)]
                        for r in range(bn if a == "B" else 1)]
            assert view["ranges"] == expected
            assert view["shift"] == ([2 * bn * 7168, 0, 0, 2 * bk, 0] if a == "B"
                                     else [0, 0, 0, 2 * bk, 0])
        assert doc["phases"][1]["iterations"] * bk == 7168
    c = doc["views"]["C"]
    assert c["ranges"] == [[0, 2 * bn]] and c["shift"] == [2 * bn, 0, 0, 0, 0]
    work = Program(doc, profile).summary()["work"]
    assert work["requested_bytes:read"] == 2 * 7168 * (49152 + 49152 // bn)
    assert work["requested_bytes:write"] == 2 * 49152
    return dict(kind="structural", M=1, N=49152, K=7168, BM=16, BN=bn, BK=bk,
                useful_flops=2*49152*7168, padded_flops=16*2*49152*7168,
                output_bytes=2*49152, readonly_inputs=True, unique_output_writer=True,
                complete_k_coverage=True, work=work, double_buffer=double,
                tsm_bytes=doc["cta"]["tsm_bytes"],
                limitation="Handwritten DeepGEMM-like DSL, not a compiler-exported optimized kernel; no chip validation.")


if __name__ == "__main__":
    for bn, bk in [(128,128),(256,128),(64,1024),(128,512)]:
        doc = document(bn,bk)
        run(f"gemm-bn{bn}-bk{bk}", doc, gemm_audit(doc,bn,bk,False), "bf16_gemm")
    doc = pipeline(256,128)
    assert Program(doc,profile).summary()["work"] == Program(document(256,128),profile).summary()["work"]
    run("gemm-bn256-bk128-double",doc,gemm_audit(doc,256,128,True),"bf16_gemm")
    cases = json.loads((ROOT / "tests/data/tile_bundles/coverage/cases.json").read_bytes())
    for layout in ("bhsd", "bshd"):
        key = "mha_fwd_" + layout
        source = ROOT / "tests/data/tile_bundles/coverage" / (key + ".json.gz")
        raw = source.read_bytes()
        bundle = json.loads(gzip.decompress(raw))
        start = time.perf_counter()
        doc = compile_bundle(bundle,profile,{},None)
        compile_seconds = time.perf_counter() - start
        work = Program(doc,profile).summary()["work"]
        count = math.prod(doc["grid"])
        assert count == 64
        reference = {coordinates(i,doc["grid"],0) for i in range(count)}
        for panel in (0,4,16,32):
            candidate = copy.deepcopy(doc)
            candidate["swizzle"] = panel
            order = [coordinates(i,doc["grid"],panel) for i in range(count)]
            assert len(set(order)) == count and set(order) == reference
            assert Program(candidate,profile).summary()["work"] == work
            # Only the launch permutation is changed; no operation, view or edge is edited.
            unchanged = copy.deepcopy(candidate)
            unchanged.pop("swizzle",None)
            original = copy.deepcopy(doc)
            original.pop("swizzle",None)
            assert unchanged == original
            audit = dict(kind="CTA-permutation structural proof", case=cases[key],
                bundle_sha256=hashlib.sha256(raw).hexdigest(), compile_seconds=compile_seconds,
                provenance=bundle["provenance"], actual_grid=doc["grid"], actual_ctas=count,
                panel=panel, coordinate_bijection=True, unchanged_operations_views_dependencies=True,
                work=work, mapping=order,
                limitation="No numerical execution of DSL; original frontend semantics require separate audit.")
            run(key+f"-panel{panel}",candidate,audit,key)
    for group in ("bf16_gemm","mha_fwd_bhsd","mha_fwd_bshd"):
        candidates=[x for x in rows if x["group"]==group]
        best=min(candidates,key=lambda x:x["microseconds"])
        doc=json.loads((OUT/best["name"]/"program.region.json").read_text())
        audit=json.loads((OUT/best["name"]/"audit.json").read_text())
        receipt=run(best["name"]+"-recheck",doc,audit,group+"_recheck")
        assert math.isclose(receipt["microseconds"],best["microseconds"],rel_tol=1e-12)
