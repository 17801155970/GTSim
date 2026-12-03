"""Independent source-domain checks of the exported MHA programs."""
from pathlib import Path
import json
import math

BASE = Path(__file__).resolve().parent

def merge(ranges):
    out=[]
    for lo,hi in sorted(ranges):
        if out and lo <= out[-1][1]:
            out[-1][1]=max(out[-1][1],hi)
        else:
            out.append([lo,hi])
    return out

evidence={}
for layout,dim in [("bhsd",64),("bshd",128)]:
    doc=json.loads((BASE/f"frontend-check/{layout}.region.json").read_text())
    assert doc["grid"] == [2,32,1] and doc["lanes"] == 1
    assert all(p["iterations"] == 1 for p in doc["phases"])
    ops=[o for t in doc["templates"] for o in t["operations"] if o["kind"]=="memory"]
    cube=[o for t in doc["templates"] for o in t["operations"] if o["kind"]=="cube"]
    cube_flops=64*sum(2*math.prod(o["mnk"])*o.get("repeat",1) for o in cube)
    assert cube_flops == 4*32*256*256*dim
    writes=[]
    totals={"read":0,"write":0}
    for head in range(32):
        for qtile in range(2):
            actual={}
            for o in ops:
                assert o.get("repeat",1)==1 and o["shift"][2:]==[0,0,0]
                offset=o["shift"][0]*qtile+o["shift"][1]*head
                ranges=[[lo+offset,hi+offset] for lo,hi in o["ranges"]]
                assert all(0 <= lo < hi <= doc["allocations"][o["allocation"]]["bytes"] for lo,hi in ranges)
                totals[o["access"]]+=sum(hi-lo for lo,hi in ranges)
                actual.setdefault((o["allocation"],o["access"]),[]).extend(ranges)
                if o["access"]=="write": writes.extend(ranges)
            def rows(first,count):
                if layout=="bhsd":
                    return [[2*(head*256+first)*dim,2*(head*256+first+count)*dim]]
                return [[2*((first+r)*32+head)*dim,2*((first+r)*32+head+1)*dim] for r in range(count)]
            expected={('global0','read'):rows(qtile*128,128),
                      ('global1','read'):rows(0,256),('global2','read'):rows(0,256),
                      ('global3','write'):rows(qtile*128,128)}
            assert set(actual)==set(expected)
            for key in expected: assert merge(actual[key])==merge(expected[key]),(layout,head,qtile,key)
    assert merge(writes)==[[0,2*32*256*dim]]
    assert sum(hi-lo for lo,hi in writes)==2*32*256*dim  # no duplicate output writer
    assert totals==dict(read=10*32*256*dim,write=2*32*256*dim)
    templates={t['id']:t for t in doc['templates']}
    regions={r['id']:r for p in doc['phases'] for r in p['regions']}
    outputs=[r['id'] for r in regions.values() if any(o['kind']=='memory' and o['access']=='write'
             for o in templates[r['template']]['operations'])]
    required=[r['id'] for r in regions.values() if any(o['kind']=='cube' or
              o['kind']=='memory' and o['access']=='read' for o in templates[r['template']]['operations'])]
    seen=set();stack=list(outputs)
    while stack:
        name=stack.pop()
        if name in seen: continue
        seen.add(name)
        assert all(d['distance']==0 for d in regions[name]['depends'])
        stack.extend(d['region'] for d in regions[name]['depends'])
    assert not set(required)-seen
    evidence[layout]=dict(all_64_ctas_checked=True,grid=doc['grid'],cube_flops=cube_flops,
        logical_bytes=totals,global_inputs_readonly=True,output_coverage_and_unique_writer=True,
        expected_unique_input_bytes=3*2*32*256*dim,
        output_ancestors=len(seen),all_global_reads_and_cube_reach_output=True,
        structural_basis="Q/K/V read-only; every (batch,head,query row) output has one writer; no atomics or cross-CTA communication in source.",
        dependency_scope="Candidates change only CTA permutation. All original region and operation edges are preserved; this is not an independent proof of every frontend intra-CTA edge.",
        numeric_status="No numerical DSL interpreter or chip execution. Pure CTA permutation proof, not arbitrary arithmetic equivalence.")
(BASE/'contract-audit.json').write_text(json.dumps(evidence,indent=2))
print(json.dumps(evidence,indent=2))
