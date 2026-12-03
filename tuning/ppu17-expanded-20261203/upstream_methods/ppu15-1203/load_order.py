"""Prioritize independent load regions within each phase, preserving allocation hazards."""
def schedule(doc):
    templates={t["id"]:t for t in doc.get("templates",[])}
    views=doc.get("views",{})
    changes=0
    for phase in doc.get("phases",[]):
        regions=phase["regions"]
        for i in range(1,len(regions)):
            a,b=regions[i-1:i+1]
            def inspect(r):
                ops=templates[r["template"]]["operations"]
                reads={views[v]["allocation"] for v in r.get("reads",[])}
                writes={views[v]["allocation"] for v in r.get("writes",[])}
                for op in ops:
                    if op["kind"]=="memory":
                        (reads if op["access"]=="read" else writes).add(op["allocation"])
                return reads,writes,any(op["kind"]=="memory" and op["access"]=="read" for op in ops)
            ar,aw,al=inspect(a)
            br,bw,bl=inspect(b)
            if al or not bl or aw&(br|bw) or bw&ar:
                continue
            if any(edge["region"]==a["id"] for edge in b.get("depends",[])):
                continue
            if any(edge["region"]==b["id"] for edge in a.get("depends",[])):
                continue
            regions[i-1:i+1]=[b,a]
            changes+=1
    return changes
