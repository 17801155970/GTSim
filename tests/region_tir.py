"""Structured extraction versus the existing small-case semantic oracle."""

import copy
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gtsim_tilelang as fine
from gtsim_region_model import Profile, Program, default_profile
from gtsim_region_tir import compile_tir, Unsupported
from gtsim_region_runtime import Simulator

SIM = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else None
NATIVE = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else None


def fixture(name):
    return json.loads(gzip.decompress((ROOT / "tests/data/tilelang" / (name + ".json.gz")).read_bytes()))


def work(nodes):
    result = dict(read=0, write=0, tsm=0, fragments=0, flops=0, atomic=0)
    for n in nodes:
        size = n.tile[2] * n.tile[3] * fine.ELEMENT_BITS[n.dtype] // 8
        if n.op in ("vector_load", "aiu_load", "cp_async"):
            result["read"] += size
        if n.op == "store":
            result["write"] += size
        if n.op in ("shared_store", "shared_load", "tsm_fragment_load", "tsm_fragment_load_fp8"):
            result["tsm"] += size
        if n.op in ("aiu_load", "cp_async"):
            result["tsm"] += size
        if n.op == "atomic_add":
            result["atomic"] += size
        if n.matrix_shape:
            result["fragments"] += 1
            m, k, nk = n.matrix_shape
            result["flops"] += 2 * m * k * nk
    return result


class TIRTests(unittest.TestCase):
    def setUp(self):
        self.profile = Profile(default_profile())

    def test_automatic_stream_partition_chain_branch_and_barrier(self):
        from region_tir_cases import elementwise
        from gtsim_region_tir import Extractor

        for threads in (32, 128):
            for branch in (False, True):
                for barrier in (False, True):
                    source = elementwise(branch, barrier, threads)
                    raw = Extractor(source).compile()
                    # Resolve control delay exactly as the public entry does.
                    for t in raw["templates"]:
                        for op in t["operations"]:
                            if op["kind"] == "delay":
                                op["cycles"] = self.profile.latency("cta_barrier_result_latency_cycles")
                    region = compile_tir(source, self.profile)
                    old = Simulator(Program(raw, self.profile)).run()
                    events = []
                    new = Simulator(Program(region, self.profile), events.append).run()
                    self.assertEqual(old["accounting"]["work"], new["accounting"]["work"])
                    self.assertEqual(
                        old["accounting"]["physical_service_cycles"],
                        new["accounting"]["physical_service_cycles"],
                    )
                    self.assertLess(new["cycles"], old["cycles"])
                    self.assertTrue(region["analysis"]["streaming_regions"])
                    self.assertEqual(len(region["templates"]), 3 if barrier else 1)
                    if barrier:
                        ends = {e["region"]: e["cycle"] for e in events if e["event"] == "complete"}
                        for e in events:
                            if e["event"] == "ready":
                                for dep in e["depends"]:
                                    self.assertGreaterEqual(e["cycle"], ends[dep["region"]])

    def test_real_fragment_stream_keeps_work_and_effective_register_budget(self):
        for name in ("aiu_on", "aiu_off"):
            region = compile_tir(fixture(name), self.profile)
            fused = [
                t
                for t in region["templates"]
                if t["execution"] == "stream" and any(op["kind"] == "cube" for op in t["operations"])
            ]
            self.assertTrue(fused)
            self.assertTrue(all(any(op.get("port") == "TSM" for op in t["operations"]) for t in fused))
        hw = Profile(default_profile())
        hw.values["register_bytes_per_cu"] = "32768"
        p = Program(compile_tir(fixture("aiu_off"), hw), hw)
        self.assertEqual(p.register_budget["requested_bytes"], 45568)
        self.assertEqual(p.register_budget["charged_bytes"], 32768)
        self.assertTrue(p.register_budget["capped"])
        self.assertEqual(Simulator(p).run()["accounting"]["resident_ctas_per_cu"], 1)

    def test_automatic_multiline_softmax_preserves_final_reductions(self):
        from region_tir_cases import softmax_rows

        doc = compile_tir(softmax_rows(), self.profile)
        self.assertEqual(doc["lanes"], 4)
        reductions = [
            t for t in doc["templates"] if any(op.get("op") == "shuffle_xor" for op in t["operations"])
        ]
        self.assertEqual(len(reductions), 2)
        self.assertTrue(all(t["execution"] == "dag" and t["chunks"] == 1 for t in reductions))
        events = []
        Simulator(Program(doc, self.profile), events.append).run()
        ends = {(e["lane"], e["region"]): e["cycle"] for e in events if e["event"] == "complete"}
        for e in events:
            if e["event"] == "ready":
                for d in e["depends"]:
                    self.assertGreaterEqual(e["cycle"], ends[e["lane"], d["region"]])

    def test_periodic_buffer_window_and_recurrence_are_inferred(self):
        from region_tir_cases import buffered_loop

        results = []
        for slots in (1, 2):
            doc = compile_tir(buffered_loop(slots), self.profile)
            phase = next(p for p in doc["phases"] if p["iterations"] > 1)
            self.assertGreater(phase["window"], 1)
            self.assertTrue(any(d["distance"] for r in phase["regions"] for d in r["depends"]))
            events = []
            results.append(Simulator(Program(doc, self.profile), events.append).run())
            ends = {
                (e["phase"], e["iteration"], e["region"]): e["cycle"]
                for e in events
                if e["event"] == "complete"
            }
            for e in events:
                if e["event"] == "ready":
                    for d in e["depends"]:
                        iteration = e["iteration"] - d["distance"]
                        if iteration >= 0:
                            self.assertGreaterEqual(e["cycle"], ends[e["phase"], iteration, d["region"]])
        self.assertEqual(results[0]["accounting"]["work"], results[1]["accounting"]["work"])
        self.assertLess(results[1]["cycles"], results[0]["cycles"])
        fenced = compile_tir(buffered_loop(2, barrier=True), self.profile)
        phase = next(p for p in fenced["phases"] if p["iterations"] > 1)
        self.assertTrue(
            any(d["distance"] == 1 and d["lanes"] == "all" for r in phase["regions"] for d in r["depends"])
        )
        self.assertGreater(Simulator(Program(fenced, self.profile)).run()["cycles"], results[1]["cycles"])

    def test_automatic_cube_vector_cube_keeps_first_chunk_dependencies(self):
        from region_tir_cases import cube_vector_cube

        source = cube_vector_cube()
        doc = compile_tir(source, self.profile)
        found = False
        for t in doc["templates"]:
            kinds = [op["kind"] for op in t["operations"]]
            if "cube" in kinds and "vector" in kinds:
                vector = kinds.index("vector")
                found |= "cube" in kinds[:vector] and "cube" in kinds[vector + 1 :]
        self.assertTrue(found)
        events = []
        result = Simulator(Program(doc, self.profile), events.append).run()
        _, nodes = fine.build(source)
        self.assertEqual(result["accounting"]["work"]["fragments"], work(nodes)["fragments"])
        completed = {}
        templates = {t["id"]: t for t in doc["templates"]}
        for e in events:
            stage = e.get("stage", "")
            if not stage.startswith("first:") or templates[e["template"]]["execution"] != "stream":
                continue
            key = (e["cta"], e["phase"], e["iteration"], e["lane"], e["region"])
            op = stage[len("first:") :]
            if e["event"] == "service_complete":
                completed[key + (op,)] = e["cycle"] + e["result_delay"]
            elif e["event"] == "service_ready":
                spec = next(o for o in templates[e["template"]]["operations"] if o["id"] == op)
                for parent in spec.get("depends", []):
                    self.assertGreaterEqual(e["cycle"] + 1e-9, completed[key + (parent,)])

    def test_automatic_extraction_without_warp_builder(self):
        for name in ("add_fp32", "copy_fp16", "copy_bf16", "softmax32", "softmax128", "aiu_off", "aiu_on"):
            with self.subTest(name=name):
                source = fixture(name)
                with patch.object(
                    fine, "build_block", side_effect=AssertionError("warp builder invoked")
                ), patch.object(fine, "Node", side_effect=AssertionError("warp node created")):
                    region = compile_tir(source, self.profile)
                program = Program(region, self.profile)
                report = Simulator(program).run()
                if NATIVE:
                    from gtsim_region_native import cache_factory

                    self.assertEqual(report, Simulator(program, cache_factory=cache_factory(NATIVE)).run())
                scan_events, fast_events = [], []
                scan = Simulator(
                    program, scan_events.append, event_strategy="scan", admission_strategy="scan"
                ).run()
                fast = Simulator(program, fast_events.append).run()
                self.assertAlmostEqual(scan["cycles"], fast["cycles"], places=7)
                self.assertEqual(scan["memory_stats"], fast["memory_stats"])
                for resource, amount in scan["physical_service_cycles"].items():
                    self.assertAlmostEqual(amount, fast["physical_service_cycles"][resource], places=7)

                def boundaries(events):
                    return {
                        (e["event"], e["cta"], e["phase"], e["iteration"], e["lane"], e["region"]): e["cycle"]
                        for e in events
                        if e["event"] in ("ready", "complete")
                    }

                reference, optimized = boundaries(scan_events), boundaries(fast_events)
                self.assertEqual(reference.keys(), optimized.keys())
                for key, cycle in reference.items():
                    self.assertAlmostEqual(cycle, optimized[key], places=7)
                _, nodes = fine.build(source)
                expected = work(nodes)
                actual = report["accounting"]["work"]
                self.assertEqual(actual.get("requested_bytes:read", 0), expected["read"])
                self.assertEqual(actual.get("requested_bytes:write", 0), expected["write"])
                self.assertEqual(actual.get("bytes:TSM", 0), expected["tsm"])
                self.assertEqual(actual.get("fragments", 0), expected["fragments"])
                self.assertEqual(region["analysis"]["warp_nodes_created"], 0)
                self.assertEqual(
                    report["memory_stats"]["submitted_bytes"], report["memory_stats"]["completed_bytes"]
                )
                self.assertEqual(
                    report["memory_stats"]["source_requests"],
                    sum(
                        n.op in ("vector_load", "aiu_load", "cp_async", "store", "atomic_add") for n in nodes
                    ),
                )

    def test_changed_loop_step_is_rejected(self):
        source = fixture("aiu_off")
        ir = fine.TIR(source)
        step = len(ir.nodes)
        ir.nodes.append(dict(type="ir.IntImm", data=dict(dtype="int32", value=2, span=0)))
        for node in ir.nodes:
            if node["type"] == "tirx.For":
                node["data"]["step"] = step
                break
        with self.assertRaisesRegex(ValueError, "loop step"):
            compile_tir(source, self.profile)

    @unittest.skipUnless(SIM, "native executable not provided")
    def test_whole_case_fallback_uses_selected_profile(self):
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "fallback.json"
            command = [
                sys.executable,
                str(ROOT / "scripts/gtsim_region.py"),
                str(ROOT / "tests/data/tilelang/tail_add_fp32.json.gz"),
                "--report",
                str(report),
                "--fallback",
                "fine",
                "--sim",
                str(SIM),
            ]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads(report.read_text())
            self.assertEqual(summary["status"], "fine_completed")
            native = json.loads(Path(summary["fine_report"]).read_text())
            self.assertGreater(native["total_cycles"], 0)

    def test_real_splitk_keeps_outer_loop_and_full_work(self):
        source = json.loads(
            gzip.decompress(
                (ROOT / "tests/cases/alibaba_tilelang/gemm_splitk_4096/ir/gemm_splitk.json.gz").read_bytes()
            )
        )
        region = compile_tir(source, self.profile)
        program = Program(region, self.profile)
        summary = program.summary()
        self.assertEqual(summary["ctas"], 4096)
        self.assertIn(32, [p["iterations"] for p in region["phases"]])
        self.assertLess(summary["templates"], 32)
        self.assertEqual(summary["work"]["useful_flops"], 2 * 4096**3)
        ir = fine.TIR(source)
        grid, threads = fine.launch_geometry(ir)
        nodes, _ = fine.build_block(ir, grid, (threads + 31) // 32, 0)
        reference = work(nodes)
        self.assertEqual(summary["work"]["fragments"], reference["fragments"] * 4096)
        self.assertEqual(summary["work"]["requested_bytes:atomic_add"], reference["atomic"] * 4096)
        self.assertEqual(summary["work"]["bytes:TSM"], reference["tsm"] * 4096)
        self.assertEqual(summary["work"]["requested_bytes:read"], reference["read"] * 4096)
        # Exercise independent CU clocks, shared NoC and atomic completion using
        # a bounded extracted launch, separately from the full-shape work proof.
        region["grid"] = [2, 2, 4]
        small = Program(region, self.profile)
        scan = Simulator(small, event_strategy="scan", admission_strategy="scan").run()
        fast = Simulator(small).run()
        if NATIVE:
            from gtsim_region_native import cache_factory

            self.assertEqual(fast, Simulator(small, cache_factory=cache_factory(NATIVE)).run())
        self.assertAlmostEqual(scan["cycles"], fast["cycles"], places=6)
        self.assertEqual(scan["accounting"], fast["accounting"])
        for key, value in scan["memory_stats"].items():
            self.assertAlmostEqual(value, fast["memory_stats"][key], places=6, msg=key)

    def test_async_wait_preserves_lifetime_and_rejects_unwaited_exit(self):
        source = fixture("aiu_on")
        document = compile_tir(source, self.profile)
        events = []
        Simulator(Program(document, self.profile), events.append).run()
        ends = {
            (e["cta"], e["phase"], e["lane"], e["iteration"], e["region"]): e["cycle"]
            for e in events
            if e["event"] == "complete"
        }
        for e in events:
            if e["event"] == "ready":
                for dep in e["depends"]:
                    iteration = e["iteration"] - dep["distance"]
                    if iteration < 0:
                        continue
                    self.assertGreaterEqual(
                        e["cycle"], ends[e["cta"], e["phase"], e["lane"], iteration, dep["region"]]
                    )
        # Remove every wait semantically (keep all groups), rather than keying a
        # particular fixture statement or encoded node number.
        ir = fine.TIR(source)
        for node in ir.nodes:
            if node["type"] == "tirx.Call":
                op = ir.data(node["data"]["op"])
                if op == "tirx.ptx_wait_group":
                    args = ir.data(node["data"]["args"])
                    args[0] = len(ir.nodes)
                    ir.nodes.append(dict(type="ir.IntImm", data=dict(dtype="int32", value=1000, span=0)))
        with self.assertRaisesRegex(ValueError, "async"):
            compile_tir(source, self.profile)

    def test_ordinary_write_overlap_is_not_assumed_atomic(self):
        doc = compile_tir(fixture("add_fp32"), self.profile)
        for t in doc["templates"]:
            for op in t["operations"]:
                if op["kind"] == "memory" and op["access"] == "write":
                    op["shift"] = [0] * 5
                    for view in doc["views"].values():
                        if view["allocation"] == op["allocation"]:
                            view["shift"] = [0] * 5
        with self.assertRaisesRegex(ValueError, "cross-CTA"):
            Program(doc, self.profile)

    def test_unsupported_reports_reason_without_fake_timing(self):
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "unsupported.json"
            command = [
                sys.executable,
                str(ROOT / "scripts/gtsim_region.py"),
                str(ROOT / "tests/data/tilelang/tail_add_fp32.json.gz"),
                "--report",
                str(report),
                "--fallback",
                "report",
                "--validate-only",
            ]
            subprocess.run(command, check=True, capture_output=True)
            result = json.loads(report.read_text())
            self.assertEqual(result["status"], "unsupported")
            self.assertNotIn("cycles", result)
            self.assertIn("IR#", result["fallback_reason"])


if __name__ == "__main__":
    unittest.main()
