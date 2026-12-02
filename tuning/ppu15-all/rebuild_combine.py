"""Reconstruct the identity-initialized four-split LSE maximum from archived TIR."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "tests/cases/alibaba_tilelang/mha_inference/ir/mha_inference_combine.json.gz"


def rebuild(output):
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "80e3acf7dd27d0b47759e35909f06b10e31e72daf7c69e62c0b7f3b514649203":
        raise ValueError("Unexpected archive revision")
    doc = json.loads(gzip.decompress(raw))
    nodes = doc["nodes"]
    store = nodes[4014]["data"]
    assert store["value"] == 4011 and nodes[4011]["type"] == "tirx.Max"
    assert nodes[4007]["data"]["buffer"] == store["buffer"]
    assert nodes[4010]["data"]["buffer"] == nodes[4004]["data"]["buffer"]
    # The reduction already seeded its private two-lane maximum with -inf.
    # Write the reduced value, exactly max(-inf, max(s0,s1,s2,s3)).
    store["value"] = 4010
    output.write_bytes(gzip.compress(json.dumps(doc).encode(), mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    rebuild(parser.parse_args().output)
