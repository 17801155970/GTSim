"""Fill slide 2 of the source deck using independently versioned timing receipts."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
from lxml import etree as ET

def render(source,output,pairs):
    slide="ppt/slides/slide2.xml"
    lookup={r["case"]:r for r in pairs["rows"]}
    assert len(lookup)==13
    with ZipFile(source) as original, ZipFile(output,"w") as result:
        doc=ET.fromstring(original.read(slide))
        rows=doc.findall(".//{*}tbl/{*}tr")
        assert len(rows)==14
        seen=set()
        for row in rows[1:]:
            cells=row.findall("{*}tc")
            case="".join(t.text or "" for t in cells[0].findall(".//{*}t"))
            receipt=lookup[case]
            nodes=cells[-1].findall(".//{*}t")
            nodes[0].text=f"{receipt['before']:.4f}（{receipt['after']:.4f}）"
            for t in nodes[1:]:
                t.text=""
            seen.add(case)
        assert seen==lookup.keys()
        header=rows[0].findall("{*}tc")[-1].findall(".//{*}t")
        header[0].text=f"GTSim PPU µs　{pairs['upstream'][:7]}（{pairs['optimized'][:7]}）"
        for t in header[1:]:
            t.text=""
        for info in original.infolist():
            data=ET.tostring(doc,encoding="UTF-8",xml_declaration=True,standalone=True) if info.filename==slide else original.read(info)
            result.writestr(info,data)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    if args.source.resolve()==args.output.resolve():
        p.error("select a separate output file")
    render(args.source,args.output,json.loads((Path(__file__).parent/"evidence/upstream-compare.json").read_bytes()))
