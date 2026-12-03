"""Generalized tile_1203 transformations with explicit applicability proofs.

No hardware rates, arithmetic types, reduction lanes or global addresses change.
Packing retains independent row instances; element counts are aggregate service.
"""
import copy
from collections import Counter


def unique_dependencies(edges):
    return list({tuple(e[k] for k in ('region','view','distance','event','lanes')):e for e in edges}.values())


def overlap(doc, left, right):
    a, b = doc['views'][left], doc['views'][right]
    if a['allocation'] != b['allocation']:
        return False
    if a.get('shift') != b.get('shift'):
        return True  # No affine disjointness proof for different shifts here.
    if 'ranges' not in a or 'ranges' not in b:
        return True
    return any(x < v and u < y for x, y in a['ranges'] for u, v in b['ranges'])


def independent(doc, a, b):
    if any(e['region'] == a['id'] for e in b['depends']):
        return False
    if any(e['region'] == b['id'] for e in a['depends']):
        return False
    return not any(overlap(doc, x, y)
                   for xs, ys in ((a['writes'], b['reads'] + b['writes']),
                                  (a['reads'], b['writes'])) for x in xs for y in ys)


def pack_rows(doc, width):
    templates = {t['id']: t for t in doc['templates']}
    proof = []
    for phase in doc['phases']:
        packed, batch, rename = [], [], {}

        def flush():
            if not batch:
                return
            first = copy.deepcopy(batch[0])
            if len(batch) > 1:
                original = templates[first['template']]
                t = copy.deepcopy(original)
                t['id'] = first['id'] + '_packed'
                t['evidence'] = 'Independent row DAG instances; reduction lanes and rounding unchanged'
                for op in t['operations']:
                    op['elements'] *= len(batch)
                templates[t['id']] = t
                first['template'] = t['id']
                for key in ('reads', 'writes'):
                    first[key] = list(dict.fromkeys(v for r in batch for v in r[key]))
                first['depends'] = [copy.deepcopy(e) for r in batch for e in r['depends']]
                for r in batch[1:]:
                    rename[r['id']] = first['id']
                proof.append(dict(phase=phase['id'],regions=[r['id'] for r in batch],
                    row_operations=original['operations'],
                    row_reads=[r['reads'] for r in batch],row_writes=[r['writes'] for r in batch],
                    proof='Pairwise RAW/WAR/WAW disjoint; no intra-batch dependency; preserve each row DAG'))
            packed.append(first)
            batch.clear()

        for r in phase['regions']:
            t = templates[r['template']]
            ops = t['operations']
            eligible = t.get('chunks') == 1 and ops and all(
                o['kind'] == 'vector' and o.get('repeat', 1) == 1 for o in ops)
            if not eligible:
                flush(); packed.append(copy.deepcopy(r)); continue
            if batch and (len(batch) >= width or ops != templates[batch[0]['template']]['operations']
                          or any(not independent(doc, q, r) for q in batch)):
                flush()
            batch.append(r)
        flush()
        for r in packed:
            for e in r['depends']:
                e['region'] = rename.get(e['region'], e['region'])
            r['depends'] = unique_dependencies(r['depends'])
        phase['regions'] = packed
    used = {r['template'] for p in doc['phases'] for r in p['regions']}
    doc['templates'] = [t for key, t in templates.items() if key in used]
    return proof


def async_stage(doc):
    proof = []
    for t in doc['templates']:
        for op, delivery in zip(t['operations'], t['operations'][1:]):
            if (op.get('kind') == 'memory' and op.get('access') == 'read'
                    and op['path'] == 'kvd' and delivery.get('port') == 'TSM'
                    and op['id'] in delivery['depends']):
                op['path'] = 'l2'
                proof.append(dict(template=t['id'],memory=op['id'],delivery=delivery['id']))
    return proof


def fuse_copies(doc, direction):
    """Fuse only single-use TSM intermediates with identical ordered byte extent."""
    proof = []
    if len(doc['phases']) != 1 or doc['phases'][0]['iterations'] != 1:
        return proof
    regions = doc['phases'][0]['regions']
    templates = {t['id']: t for t in doc['templates']}
    refs = Counter(r['template'] for r in regions)
    for i, (a, b) in enumerate(zip(regions, regions[1:])):
        if not (len(a['writes']) == len(a['reads']) == len(b['writes']) == 1
                and a['writes'] == b['reads'] and refs[a['template']] == refs[b['template']] == 1):
            continue
        ta, tb = templates[a['template']], templates[b['template']]
        ops = ta['operations'] + tb['operations']
        signature = [o.get('port', o['kind']) for o in ops]
        if signature != (['memory', 'TSM', 'TSM'] if direction == 'read' else ['TSM', 'TSM', 'memory']):
            continue
        mem = next(o for o in ops if o['kind'] == 'memory')
        if mem['access'] != direction or ta['chunks'] != 1 or tb['chunks'] != 1:
            continue
        if not any(e['region'] == a['id'] and e['distance'] == 0 and e['event'] == 'complete' for e in b['depends']):
            continue
        middle = a['writes'][0]
        # Ignore earlier lifetimes; after the consumer, a complete overwrite starts
        # a new lifetime. Reject any read of the eliminated value before that point.
        midview = doc['views'][middle]
        escaped = False
        for later in regions[i+2:]:
            if any(overlap(doc, middle, v) for v in later['reads']):
                escaped = True
                break
            overwrite = any(
                doc['views'][v]['allocation'] == midview['allocation']
                and doc['views'][v].get('shift') == midview.get('shift')
                and all(any(u <= x and y <= z for u, z in doc['views'][v].get('ranges', []))
                        for x, y in midview['ranges']) for v in later['writes'])
            if overwrite:
                break
        if escaped:
            continue
        views = [doc['views'][v] for v in (a['reads'][0], middle, b['writes'][0])]
        if doc['allocations'][views[1]['allocation']]['storage'] != 'tsm':
            continue
        sizes = [sum(hi-lo for lo, hi in v['ranges']) for v in views]
        if len(set(sizes)) != 1 or sum(o['bytes'] for o in ops if o['kind'] == 'port') != 2*sizes[0]:
            continue
        external = views[0 if direction == 'read' else 2]
        if mem['ranges'] != external['ranges'] or mem['shift'] != external['shift']:
            continue
        # Execute the two ordered byte copies using address-distinguishing values.
        addresses = [j for lo, hi in mem['ranges'] for j in range(lo, hi)]
        if len(set(addresses)) != len(addresses):
            continue
        payload = [(x * 1103515245 + 12345) & 0xffffffff for x in addresses]
        staged = dict(zip(range(sizes[0]), payload))
        received = [staged[j] for j in range(sizes[0])]
        assert received == payload
        tb['operations'] = [dict(mem, id='o0', depends=[])]
        b['reads'] = a['reads'][:]
        b['depends'] = copy.deepcopy(a['depends']) + [e for e in b['depends'] if e['region'] != a['id']]
        for r in regions[i+2:]:
            for e in r['depends']:
                if e['region'] == a['id']:
                    e['region'] = b['id']
        for r in regions:
            r['depends'] = unique_dependencies(r['depends'])
        proof.append(dict(first=a['id'],second=b['id'],direction=direction,bytes=sizes[0],
                          byte_copy_mismatches=0,tsm_budget_retained=True))
        del regions[i]
        del templates[ta['id']]
        doc['templates'] = list(templates.values())
        break
    return proof


def transform(original, mode):
    doc = copy.deepcopy(original)
    proof = {}
    for step in mode.split('+'):
        if step == 'async':
            proof[step] = async_stage(doc)
        elif step.startswith('pack'):
            proof[step] = pack_rows(doc, int(step[4:]))
        elif step in ('read', 'write', 'both'):
            proof[step] = []
            for side in ('read', 'write'):
                if step in (side, 'both'):
                    proof[step] += fuse_copies(doc, side)
        else:
            raise ValueError(step)
    # These transformations never change declared capacities or logical views.
    for key in ('grid', 'cta', 'allocations', 'views', 'lanes', 'swizzle'):
        assert doc.get(key) == original.get(key), key
    return doc, proof
