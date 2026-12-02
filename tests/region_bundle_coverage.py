"""Semantic bundle coverage regressions; no TileLang/SDK dependency at test time."""

import gzip
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_region_model import Profile, Program, default_profile
from gtsim_region_runtime import Simulator
from gtsim_region_tile import compile_bundle, compile_bundle_specialized
from gtsim_tile_bundle import (
    validate,
    select_kernel,
    implementation_summary,
    prepare_semantic,
    semantic_readonly_buffers,
)
from gtsim_tilelang import TIR
from gtsim_tile_export import digest

DATA = ROOT / "tests/data/tile_bundles/coverage"


def load(name):
    return json.loads(gzip.decompress((DATA / (name + ".json.gz")).read_bytes()))


def seal(bundle):
    for artifact in bundle["artifacts"].values():
        artifact["sha256"] = digest(artifact["ir"])
    bundle["bundle_sha256"] = digest(
        {k: v for k, v in bundle.items() if k not in ("bundle_sha256", "export_seconds")}
    )
    return bundle


class CoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = Profile(default_profile())

    def document(self, name, **kwargs):
        # Early semantics must never quietly fall back to device/warp extraction.
        with patch("gtsim_region_tir.compile_specialized", side_effect=AssertionError("device fallback")):
            return compile_bundle(load(name), self.profile, **kwargs)

    def simulate(self, program):
        simulator = Simulator(program)
        result = simulator.run()
        self.assertEqual(simulator.completed_ctas, program.ctas)
        self.assertEqual(result["completed_regions"], program.summary()["regions"])
        self.assertGreater(result["cycles"], 0)
        return result

    def test_masked_copy_compound_body_and_launch_family(self):
        doc = self.document("masked")
        self.assertEqual(doc["schema"], "gtsim.region.family.v1")
        program = Program(doc, self.profile)
        work = program.summary()["work"]
        self.assertEqual(work["requested_bytes:read"], 300 * 4)
        self.assertEqual(work["requested_bytes:write"], 300 * 4)
        self.assertEqual(work["useful_flops"], 3 * 128 * 2)
        # 84 padded lanes are initialized, but never read from or written to HBM.
        self.assertEqual(work["useful_elements"], 3 * 128 * 2 + 84)
        self.simulate(program)

    def test_absmax_conversion_and_accumulation_once_per_output(self):
        doc = self.document("accumulating")
        operations = [o for t in doc["templates"] for o in t["operations"]]
        elements = lambda name: sum(o.get("elements", 0) for o in operations if o.get("op") == name)
        self.assertEqual(elements("abs"), 4 * 128)
        self.assertEqual(elements("cast"), 4 * 128)
        self.assertEqual(elements("max"), 4 * (128 - 1) + 4)
        for region in doc["phases"][0]["regions"]:
            if region["id"] in {
                b["region"] for b in doc["analysis"]["boundaries"] if b["category"] == "algorithm"
            }:
                self.assertTrue(set(region["reads"]) & set(region["writes"]))
        self.simulate(Program(doc, self.profile))

    def test_atomic_duplicate_addresses_keep_all_contributions(self):
        doc = self.document("atomic_collision")
        program = Program(doc, self.profile)
        self.assertEqual(program.summary()["work"]["requested_bytes:atomic_add"], 128 * 4)
        regions = [r for p in doc["phases"] for r in p["regions"]]
        # Each repeated update waits for the previous writer to the same address.
        atomics = regions[1:]
        self.assertEqual(len(atomics), 128)
        for a, b in zip(atomics, atomics[1:]):
            self.assertIn(a["id"], {d["region"] for d in b["depends"]})
        self.simulate(program)

    def test_multistage_reduction_is_ordered_not_duplicate_semantic_work(self):
        stages, associations = validate(load("sparse_window"))
        evidence = implementation_summary(stages["device"], associations["device"])
        reductions = [
            v["reduction"]["stages"]
            for v in evidence["operations"].values()
            if v["reduction"] and "stages" in v["reduction"]
        ]
        self.assertTrue(reductions)
        for pattern in reductions:
            self.assertEqual([(v["span"], v["stride"]) for v in pattern], [(256, 128), (4, 1)])
            self.assertIn("allocation", pattern[0])
            self.assertNotIn("allocation", pattern[1])
        reduction_id = next(k for k, v in evidence["operations"].items() if v["reduction"])
        copy_id = next(
            k for k, v in evidence["operations"].items() if not v["reduction"] and v["device_nodes"]
        )
        mixed = {reduction_id: associations["device"][reduction_id] + associations["device"][copy_id]}
        with self.assertRaisesRegex(ValueError, "nonuniform reduction implementations"):
            implementation_summary(stages["device"], mixed)

    def test_eliminated_literal_origins_are_allowed_but_effects_are_required(self):
        bundle = load("act_fp4_qdq")
        stages, association = validate(bundle)
        self.assertTrue(any(not refs for refs in association["device"].values()))
        ir = stages["device"]
        identity, refs = next((k, v) for k, v in association["device"].items() if v)
        ref = refs[0]
        # Replace one real origin with a foreign ID; reseal to test association,
        # not merely integrity hashing.
        node = ir.nodes[ir.data(ref)["node"]]
        ir.nodes[node["data"]["value"]]["data"] = "missing-effect"
        with self.assertRaisesRegex(ValueError, "lost/unknown operation origins"):
            validate(seal(bundle))

    def test_multi_kernel_requires_explicit_selection_and_buffer_identity(self):
        bundle = load("mha_inference_ppu")
        stages, associations = validate(bundle)
        with self.assertRaisesRegex(ValueError, "multi-kernel bundle requires"):
            compile_bundle(bundle, self.profile)
        seen = []
        for name in stages["device"].functions:
            upper, lower, origins = select_kernel(stages, associations, name)
            seen.append(set(origins))
            self.assertEqual(set(upper.occurrences()), set(origins))
            self.assertTrue(
                set(lower.data(lower.fn["params"])) <= set(lower.document["buffer_origins"].values())
            )
        self.assertFalse(seen[0] & seen[1])
        self.assertEqual(set.union(*seen), set(bundle["origins"]))

    def test_quantization_and_thread_partitioned_mhc_compile(self):
        for name in ("act_fp8", "act_fp4_qdq", "mhc_pre_fuse"):
            with self.subTest(name=name):
                doc = compile_bundle_specialized(
                    load(name), self.profile, coordinates={a: (0, 1) for a in range(3)}
                )
                self.assertEqual(doc["analysis"]["frontend"], "dual-stage-tile-ir-v1")
                self.simulate(Program(doc, self.profile))

    def test_splitk_matrix_work_and_vector_atomic_footprint(self):
        doc = compile_bundle_specialized(
            load("gemm_splitk_vec"), self.profile, coordinates={a: (0, 1) for a in range(3)}
        )
        program = Program(doc, self.profile)
        work = program.summary()["work"]
        self.assertEqual(work["useful_flops"], 2 * 128 * 128 * (4096 // 4))
        self.assertEqual(work["requested_bytes:atomic_add"], 128 * 128 * 4)
        self.simulate(program)

    def test_existing_uninitialized_combine_remains_rejected(self):
        with self.assertRaisesRegex(ValueError, "uninitialized"):
            doc = self.document("mha_inference_ppu", kernel="flashattn_mha_inference_kernel_1")
            Program(doc, self.profile).summary()

    def test_readonly_inputs_survive_untagged_bind_parameter_rewriting(self):
        stages, _ = validate(load("gqa_bwd_tma_reduce_varlen"))
        semantic = stages["semantic"]
        readonly = semantic_readonly_buffers(semantic)
        # Both lengths are read in Bind expressions; dQ is an atomic output.
        pointers = semantic.document["buffer_origins"]
        self.assertTrue({pointers["buf6"], pointers["buf7"]} <= readonly)
        self.assertNotIn(pointers["buf8"], readonly)
        inputs = {"cu_seqlens_q": [0, 256], "cu_seqlens_k": [0, 256]}
        ir = TIR(prepare_semantic(semantic, stages["device"]), inputs)
        self.assertEqual(len(ir.input_values), 2)
        self.assertTrue(ir.input_values.keys() <= ir.readonly)

    def test_predicated_pipeline_blocks_skip_inactive_iterations(self):
        cycles = []
        for block in (0, 1):
            doc = compile_bundle_specialized(
                load("mha_sink_fwd_bhsd"), self.profile, coordinates={0: (block, 1), 1: (0, 1), 2: (0, 1)}
            )
            program = Program(doc, self.profile)
            cycles.append(program.summary()["physical_service_cycles"]["cu:CUBE"])
            self.simulate(program)
        # Causal Q blocks 0 and 1 consume one and two 128-element KV tiles.
        self.assertEqual(cycles[1], 2 * cycles[0])

    def test_data_derived_addresses_and_trip_counts_wait_for_producers(self):
        doc = self.document("indexed_loop", inputs={"I": [1, 2]})
        program = Program(doc, self.profile)
        work = program.summary()["work"]
        self.assertEqual(work["requested_bytes:read"], 2 * 4 + 2 * 128 * 4)
        self.assertEqual(work["requested_bytes:write"], 128 * 4)
        ancestors, controls, copies = {}, set(), []
        for phase in doc["phases"]:
            for region in phase["regions"]:
                parents = {d["region"] for d in region["depends"]}
                ancestors[region["id"]] = parents | set().union(*(ancestors[p] for p in parents))
                global_reads = [
                    doc["views"][v]
                    for v in region["reads"]
                    if doc["allocations"][doc["views"][v]["allocation"]]["storage"] == "global"
                ]
                size = sum(b - a for v in global_reads for a, b in v["ranges"])
                if size == 4:
                    controls.add(region["id"])
                elif size == 128 * 4:
                    copies.append(region["id"])
        self.assertEqual(len(controls), 2)
        self.assertEqual(len(copies), 2)
        for copy in copies:
            self.assertTrue(controls <= ancestors[copy])
        self.assertGreaterEqual(doc["cta"]["register_bytes"], 128 * 4 + 2 * 4)
        self.simulate(program)


if __name__ == "__main__":
    unittest.main()
