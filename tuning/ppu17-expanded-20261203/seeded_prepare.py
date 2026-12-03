"""Reuse proven input-domain boundaries, never old candidate code or timings."""
import copy
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import multiprocessing
from pathlib import Path
import time
import baseline_tools as core
from parallel_tile_family import initialize,compile_domain,name


def prepare(folder,document,profile,seed_path,workers=2):
    seed=core.read(seed_path);old=seed['document']['grid'];new=document['grid']
    assert old[:2]==new[:2] and old[2]==1
    tree=copy.deepcopy(seed['tree']);target=folder/'prepared-family';target.mkdir(exist_ok=True)
    domains=[]
    def visit(node,bounds):
        if 'axis' not in node:
            domains.append((bounds,node));return
        axis=node['axis'];mid=node['middle'];assert axis in (0,1)
        assert bounds[axis][0]<mid<bounds[axis][1]
        for side,interval in enumerate(((bounds[axis][0],mid),(mid,bounds[axis][1]))):
            child=list(bounds);child[axis]=interval;visit(node['children'][str(side)],tuple(child))
    visit(tree,tuple((0,n) for n in new))
    leaves={};started=time.monotonic();root=Path(__file__).resolve().parent
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),
        initializer=initialize,initargs=(str(root/'engine'),document,str(target),str(profile.path))) as pool:
        pending={pool.submit(compile_domain,bounds):(bounds,node) for bounds,node in domains}
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for f in done:
                bounds,node=pending.pop(f);result=f.result()
                if result.get('leaf'):
                    node.clear();node['leaf']=True;leaves[name(bounds)]=result['sha256']
                    print('prepared seeded',name(bounds),'leaves',len(leaves),flush=True)
                else:
                    axis=result['axis'];lo,hi=bounds[axis];mid=(lo+hi)//2
                    node.clear();node.update(axis=axis,middle=mid,children={})
                    for side,interval in enumerate(((lo,mid),(mid,hi))):
                        child=list(bounds);child[axis]=interval;node['children'][str(side)]={}
                        pending[pool.submit(compile_domain,tuple(child))]=(tuple(child),node['children'][str(side)])
    manifest=dict(schema='gtsim.host-prepared-family.v1',document=document,tree=tree,leaves=leaves,
        bundle_sha256=document['source']['bundle_sha256'],inputs_sha256=core.sha(folder/'tile_inputs.json'),
        profile_sha256=profile.sha256,prepare_seconds=time.monotonic()-started,
        implementation_sha256={p.name:core.sha(p) for p in (root/'engine/scripts').glob('*.py')},
        helper_sha256=core.sha(Path(__file__)),seed_manifest_sha256=core.sha(seed_path),
        seed_scope='Only domain boundaries reused; every candidate leaf recompiled, full coverage audited before simulation')
    core.save(target/'manifest.json',manifest)
    return manifest
