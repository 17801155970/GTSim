"""Canonical hardware parameters across aliases, legacy profiles and reports."""
import csv
from dataclasses import replace
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_tilelang import Node, build, record_simulation, serialize


def without(profile, *prefixes):
    return "\n".join(line for line in profile.splitlines() if not line.startswith(prefixes)) + "\n"


def main(sim):
    baseline = (ROOT / "configs/ppu15/device.cfg").read_text()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        config = root / "ppu15/device.cfg"
        config.parent.mkdir()
        env = {**os.environ, "GTSIM_CONFIG_DIR": str(root)}

        def run(profile, nodes, errors=()):
            config.write_text(profile)
            result = subprocess.run([sim, "--timeline", str(root / "trace.tsv")],
                                    input=serialize((1, 1, 32768), nodes), text=True,
                                    capture_output=True, env=env, timeout=30)
            if errors:
                assert result.returncode, "conflicting profile was accepted"
                assert all(e in result.stderr for e in errors), result.stderr
                return
            assert result.returncode == 0, result.stderr
            with (root / "trace.tsv").open() as stream:
                return list(csv.DictReader(stream, delimiter="\t")), result.stdout

        def check_matrix(profile, fragment, ii, latency, read, source):
            # Single lowered fragment and single-quantum logical tile must agree.
            # Two independent fragments use II; the dependent third waits for L.
            for op, logical in ((fragment.op, False),
                                (f"mma.{fragment.matrix_input}.float32", False), ("matrix_tile", True)):
                node = replace(fragment, op=op, block=0, warp=0, deps=set(), logical_matrix=logical)
                rows, log = run(profile, [node, replace(node), replace(node, deps={("D", 0)})])
                assert int(rows[1]["issue"]) - int(rows[0]["issue"]) == ii, rows
                assert int(rows[2]["issue"]) > int(rows[0]["end"]), rows
                for row in rows:
                    assert float(row["fu_service_cycles"]) == ii, row
                    assert int(row["end"]) - int(row["issue"]) == latency, row
                    assert int(row["operands_read"]) - int(row["issue"]) == read, row
                    assert [int(row[k]) for k in ("issue_interval", "result_latency", "read_latency")] == [ii, latency, read]
                    assert row["cost_source"] == source, row
                    assert row["matrix_quanta"] == "1", row
                assert f"operand-read={read}, source={source}" in log, log
                report = {}
                record_simulation(report, log)
                assert report["compute_costs"]
                for cost in report["compute_costs"]:
                    assert [cost[k] for k in ("II", "L", "read", "source")] == [ii, latency, read, source]

        fragments = {}
        # Exercise mnemonics actually emitted by the TIR adaptor, not guessed aliases.
        for fixture, op in (("aiu_on", "mma"), ("deepseek_v41/gemm_fp8", "mma_fp8")):
            doc = json.loads(gzip.decompress((ROOT / f"tests/data/tilelang/{fixture}.json.gz").read_bytes()))
            _, nodes = build(doc)
            node = next(n for n in nodes if n.op == op)
            fragments[node.matrix_input] = node
        for dtype, node in fragments.items():
            key = f"cube.{dtype}.float32"
            shape = " ".join(map(str, node.matrix_shape))
            changed = without(baseline, key + "=") + f"{key}={shape} 2 32 7 explicit_cube\n"
            check_matrix(changed, node, 2, 32, 7, "explicit_cube")
            # A single old field is still a duplicate definition, not an override.
            prefix = "tc02_mma" if dtype == "bfloat16" else "tc02_fp8"
            old_key = prefix + "_result_latency_cycles"
            run(changed + f"{old_key}=32\n", [replace(node, block=0, warp=0, deps=set())],
                ("conflicting settings", key, old_key))

        legacy = without(baseline, "cube.bfloat16.", "cube.float8_e4m3.")
        legacy += "tc02_mma_issue_interval_cycles=2\ntc02_mma_result_latency_cycles=32\ntc02_mma_operand_read_cycles=7\n"
        for node in fragments.values():
            check_matrix(legacy, node, 2, 32, 7, "legacy_cube_assumption")
        # Partial FP8 overrides inherit only from the legacy BF16 definition.
        check_matrix(legacy + "tc02_fp8_issue_interval_cycles=3\n", fragments["float8_e4m3"],
                     3, 32, 7, "legacy_cube_assumption")
        # Explicit FP8 Cube timing is not a duplicate of implicit legacy inheritance.
        mixed = legacy + "cube.float8_e4m3.float32=16 16 32 4 40 9 mixed_cube\n"
        check_matrix(mixed, fragments["float8_e4m3"], 4, 40, 9, "mixed_cube")

        # Each legacy family maps into one exact canonical key. Wildcards remain
        # legal; equal explicit values still conflict, regardless of file order.
        cases = [
            (Node("cast",0,0,dtype="float32",result_dtype="float16",conversion_pack=1,tile=(0,0,1,64,0)),
             "cost.cast.float32.float16.1", "SIMD 64 1 1 2 element_op 0 explicit_cost",
             "conversion.float32.float16.1=SIMD 8 10\n", "legacy_conversion_assumption", 8, 10),
            (Node("div",0,0,dtype="float32",tile=(0,0,1,64,0)),
             "cost.div.float32.*.0", "SIMD 64 1 1 2 flop 1 explicit_cost",
             "fp32_div_width_elements_per_cycle=8\nfp32_div_tail_cycles=10\n", "legacy_div_assumption", 8, 10),
            (Node("shuffle_xor",0,0,dtype="float32",tile=(0,0,1,64,0)),
             "cost.shuffle_xor.float32.*.0", "SHFL 64 32 32 2 exchange 0 explicit_cost",
             "shuffle_issue_interval_cycles=2\nshuffle_result_latency_cycles=9\n", "legacy_shuffle_assumption", 16, 7),
        ]
        for node, key, value, old, source, rate, tail in cases:
            profile = without(baseline, key + "=")
            new = f"{key}={value}\n"
            for settings, expected_rate, expected_tail, expected_source in (
                    (new,64,2,"explicit_cost"), (old,rate,tail,source)):
                rows, log = run(profile + settings, [node])
                row = rows[0]
                assert int(row["rate"]) == expected_rate and int(row["tail"]) == expected_tail, row
                assert float(row["fu_service_cycles"]) == 64 / expected_rate, row
                assert int(row["end"]) - int(row["issue"]) == 64 / expected_rate + expected_tail, row
                assert row["cost_source"] == expected_source and f"source={expected_source}" in log
            for definitions in (new + old, old + new):
                run(profile + definitions, [node], ("conflicting settings", key, old.split("=")[0]))
            # A fully legacy profile still runs ordinary operations through the
            # normalized table, with explicit provenance for component fallback.
            rows, _ = run(without(profile,"cost.") + old,
                          [node, Node("add",0,0,dtype="float32",tile=(0,0,1,64,0))])
            assert rows[0]["cost_source"] == source and rows[1]["cost_source"] == "legacy_component_fallback"

        node, key, value, *_ = cases[0]
        run(baseline + f"{key}={value}\nconversion.float32.float16.1=SIMD 64 2\n", [node],
            ("conflicting settings", key, "conversion.float32.float16.1"))
        # Normalization also catches equivalent numeric PACK spellings.
        run(baseline + f"{key}={value}\ncost.cast.float32.float16.01={value}\n", [node],
            ("conflicting settings", key, "cost.cast.float32.float16.01"))
        # Tail-only legacy division is preserved rather than silently discarded.
        rows, _ = run(baseline + "fp32_div_tail_cycles=11\n", [cases[1][0]])
        assert rows[0]["rate"] == "128" and rows[0]["tail"] == "11"
        fully_legacy = without(legacy, "cube.", "cost.") + "".join(case[3] for case in cases)
        for fragment in fragments.values():
            check_matrix(fully_legacy, fragment, 2, 32, 7, "legacy_cube_assumption")
        run(baseline.replace("cube.bfloat16.float32=16 16 16", "cube.bfloat16.float32=16 8 16"),
            [node], ("cube shape does not match instruction encoding",))
        run(without(baseline, "cube.bfloat16.float32="), [node], ("missing matrix cost",))
    print("canonical PPU parameters: aliases, legacy translation, conflicts and reports passed")


if __name__ == "__main__":
    main(sys.argv[1])
