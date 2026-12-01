from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source/scripts"))
from gtsim_tilelang import Block, TIR, serialize


def build_cta(x):
    with gzip.open(ROOT / "fixtures/gemm_fp4_expert.json.gz", "rt") as source:
        ir = TIR(json.load(source))
    assert ir.launch["blockIdx.x"] == 18
    assert ir.launch.get("blockIdx.y", 1) == ir.launch.get("blockIdx.z", 1) == 1
    assert ir.launch["threadIdx.x"] == 128 and ir.swizzle == 10
    nodes = []
    coord = {"blockIdx.x": x, "blockIdx.y": 0, "blockIdx.z": 0}
    block = Block(ir, x, coord, 4, nodes)
    block.walk(ir.body, {**ir.bindings, "read_integer": block.read_integer})
    assert all(not w.pending and not any(w.groups) for w in block.warps)
    matrix = sum(n.op == "mma_fp8" for n in nodes)
    assert matrix == 32 * 128 * 5120 // (16 * 16 * 32), (x, matrix)
    packed_b = sum(n.tile[3] for n in nodes if n.op == "vector_load" and n.detail.get("logical_dtype") == "float4_e2m1fn")
    assert packed_b == 128 * 5120 // 2, (x, packed_b)
    file = ROOT / "replay" / f"expert.cta{x:02}.dag"
    file.write_text(serialize((18, 4, ir.shared), nodes))
    print(f"CTA {x} finished lowering, {len(nodes)} nodes", flush=True)
    return file, len(nodes)


def merge(dags, destination):
    first_node = 0
    with destination.open("w") as out:
        for file, count in dags:
            with file.open() as source:
                header = next(source)
                if first_node == 0:
                    out.write(header)
                for line in source:
                    row = line.split()
                    if row[0] == "end":
                        assert int(row[1]) == count
                        break
                    assert row[0] == "node"
                    row[1] = str(first_node + int(row[1]))
                    dependency_count = 13 + int(row[12])
                    if row[4] in ("tsm_fragment_load", "tsm_fragment_load_fp8"):
                        dependency_count += int(row[9]) * int(row[10])
                    for i in range(int(row[dependency_count])):
                        parent = dependency_count + 2 + i * 2
                        row[parent] = str(first_node + int(row[parent]))
                    out.write(" ".join(row) + "\n")
            first_node += count
        out.write(f"end {first_node}\n")
    return first_node


if __name__ == "__main__":
    jobs = int(sys.argv[1])
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        dags = list(workers.map(build_cta, range(18)))
    dag = ROOT / "replay/gemm_fp4_expert.sharded.dag"
    count = merge(dags, dag)
    print(f"Replaying {count} nodes from {dag}", flush=True)
    with dag.open() as source:
        result = subprocess.run([str(ROOT / "build/gtsim_ir")], stdin=source, capture_output=True, text=True)
    (ROOT / "replay/gemm_fp4_expert.sharded.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stderr
    assert f"Finished: {count}/{count}" in result.stdout, result.stdout[-1200:]
    assert "Matrix instructions: 46080, FLOP: 754974720" in result.stdout
    print("\n".join(line for line in result.stdout.splitlines() if line.startswith(("Matrix instructions", "Finished:", "Kernel completion"))))
