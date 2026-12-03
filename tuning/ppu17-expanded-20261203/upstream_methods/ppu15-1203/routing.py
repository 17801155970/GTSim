"""Reconstruct concrete top-k routing and the four integer tensors used by the routed kernels."""
from itertools import accumulate
import json
from math import ceil
from pathlib import Path
import random


def fixture(tokens, experts, topk, seed):
    rng=random.Random(seed)
    selected=[rng.sample(range(experts),topk) for _ in range(tokens)]
    counts=[0]*experts
    for row in selected:
        for expert in row:
            counts[expert]+=1
    assert sum(counts)==tokens*topk
    return selected, counts


if __name__=="__main__":
    folder=Path(__file__).resolve().parent
    selected,counts=fixture(1024,8,4,42)
    offsets=list(accumulate(counts,initial=0))[:-1]
    padded=list(accumulate((ceil((c+1)/128)*128 for c in counts),initial=0))[:-1]
    binding=dict(group_sizes=counts,group_offsets=offsets,group_padded_offsets=padded,
                 group_idx_for_bx=[max(i for i,start in enumerate(padded) if start<=bx*128)
                                   for bx in range(40)])
    (folder/"moe-bindings.json").write_text(json.dumps(binding,indent=2))
