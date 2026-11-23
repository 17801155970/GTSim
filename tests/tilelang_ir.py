"""End-to-end checks on the two serialized PPU BF16 GEMM device modules."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gtsim_tilelang import build


def fixture(mode):
    return gzip.decompress((ROOT / "tests/data/tilelang" / (mode + ".json.gz")).read_bytes())


def addresses(node):
    r, c, rows, cols, stride = node.tile
    if node.lanes:
        width = rows * cols // len(node.lanes)
        return [base + i for base in node.lanes for i in range(width)]
    return [(r + i) * stride + c + j for i in range(rows) for j in range(cols)]


def verify(mode, sim, tmp):
    raw = fixture(mode)
    device = tmp / "device.json"
    device.write_bytes(raw)
    launch, nodes = build(json.loads(raw))
    assert launch == (2, 4, 16384)
    counts = Counter(n.op for n in nodes)
    assert counts["mma"] == counts["tsm_fragment_load"] == 192
    assert counts["sync"] == 10 and counts["wait"] == counts["commit"] == 24
    assert counts["cast_bf16"] == counts["store"] == 128
    aiu = mode == "aiu_on"
    assert counts["aiu_load"] == (48 if aiu else 0)
    assert counts["vector_load"] == counts["shared_store"] == (0 if aiu else 96)
    # Both transfer routes touch exactly the same source and output elements.
    for b in range(2):
        for tensor, start, length in [(0, b*6144, 6144), (1, 0, 6144), (2, b*4096, 4096)]:
            offsets = []
            for n in nodes:
                if n.block == b and n.tensor == tensor and n.op in ("vector_load", "aiu_load", "store"):
                    offsets.extend(addresses(n))
            assert sorted(offsets) == list(range(start, start + length))

    result = subprocess.run([sys.executable, str(ROOT / "scripts/gtsim_tilelang.py"), str(device),
                             "--sim", sim, "--dag", str(tmp / "kernel.dag"),
                             "--timeline", str(tmp / "timeline.tsv")], capture_output=True, text=True)
    assert result.returncode == 0, (result.stderr, result.stdout)
    assert f"Finished: {len(nodes)}/{len(nodes)}" in result.stdout
    assert "Matrix instructions: 192, FLOP: 1572864" in result.stdout
    assert "Last output write transaction accepted by cache cycle:" in result.stdout
    with (tmp / "timeline.tsv").open() as source:
        events = list(csv.DictReader(source, delimiter="\t"))
    assert len(events) == len(nodes)
    for i, n in enumerate(nodes):
        issue = int(events[i]["issue"])
        assert events[i]["id"] == str(i) and 0 <= issue <= int(events[i]["end"])
        for kind, prev in n.deps:
            t = {"D": "end", "R": "operands_read", "A": "issue", "I": "issue"}[kind]
            assert issue >= int(events[prev][t]), (n, events[prev])

    if aiu:
        for block in range(2):
            for warp in range(4):
                def indices(op):
                    return [i for i,n in enumerate(nodes) if (n.block,n.warp,n.op) == (block,warp,op)]
                copies, waits = indices("aiu_load"), indices("wait")
                assert len(copies) == 6 and len(waits) == 3
                for batch, wait in enumerate(waits):
                    retired = {i for event, i in nodes[wait].deps if event == "D" and nodes[i].op == "aiu_load"}
                    assert retired == set(copies[2*batch:2*batch+2])
                assert nodes[copies[0]].detail["shared_byte"] == nodes[copies[4]].detail["shared_byte"]
                assert nodes[copies[0]].detail["shared_byte"] != nodes[copies[2]].detail["shared_byte"]
            # CTA-wide reuse must wait for the last reader, including other warps.
            reads = [i for i,n in enumerate(nodes) if n.block == block and n.op == "tsm_fragment_load"]
            copies = [i for i,n in enumerate(nodes) if n.block == block and n.op == "aiu_load"]
            assert min(int(events[i]["issue"]) for i in copies[16:]) >= max(
                int(events[i]["end"]) for i in reads[:32])
    return raw


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        for mode in ("aiu_on", "aiu_off"):
            raw = verify(mode, sys.argv[1], Path(folder))
        invalid = raw.replace(b'tirx.ptx_mma"', b'tirx.unmodeled_mma"')
        try:
            build(json.loads(invalid))
        except ValueError as e:
            assert "unsupported intrinsic" in str(e)
        else:
            raise AssertionError("unknown MMA silently accepted")
