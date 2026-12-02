"""Bundle completed timing receipts for the table without including generated multi-MB DSL files."""
import argparse
import gzip
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    receipts={}
    for path in sorted(args.root.glob("*/*.json")):
        if path.name.endswith((".region.json",".validation.json")) or path.name=="mask.json":
            continue
        data=json.loads(path.read_bytes())
        if not ({"us","microseconds"} & data.keys()):
            continue
        key=path.relative_to(args.root).as_posix()
        receipts[key]=data
        if "microseconds" in data:
            assert data["microseconds"]>0 and data["cycles"]>0, key
            assert abs(data["cycles"]/1300-data["microseconds"])<1e-6, key
    # A pure CTA permutation or independent LSE load relocation preserves arithmetic and payload.
    for folder,pattern in [("gqa","panel"),("sink","panel"),("sink128","panel"),
                           ("varlen","panel"),("sparse1","panel"),("sparse2","panel"),
                           ("mha_fwd_bshd","mha_bshd")]+[(d.name,"early-lse") for d in args.root.glob("bwd-*") if d.is_dir()]:
        group=[r.get("work") or r.get("accounting",{}).get("work")
               for name,r in receipts.items() if name.startswith(folder+"/"+pattern+"-")]
        if group:
            assert group[0] and all(w==group[0] for w in group), folder
    raw=json.dumps(receipts,ensure_ascii=False,separators=(",",":")).encode()
    args.output.write_bytes(gzip.compress(raw,mtime=0))
    assert len(json.loads(gzip.decompress(args.output.read_bytes())))==len(receipts)
    print(len(receipts),"timing receipts")


if __name__=="__main__":
    main()
