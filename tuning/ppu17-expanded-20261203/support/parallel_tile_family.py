"""Parallel host preparation of exact GTSim launch-domain specializations.

Uses the existing ProgramFamily.compile_leaf and split policy, then runs one
full-grid Simulator through the normal CLI. Does not simulate CTAs separately
or add their times. No change to resource limits, cache state, or dependencies.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import gzip
import hashlib
import json
import multiprocessing
from pathlib import Path
import runpy
import sys
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def name(bounds):
    return '-'.join(f'{lo}_{hi}' for lo,hi in bounds)


def initialize(root, document, out, profile_path):
    global family, output
    sys.path.insert(0,str(Path(root)/'scripts'))
    from gtsim_region_family import ProgramFamily
    from gtsim_region_model import Profile
    family=ProgramFamily(document,Profile(profile_path,model='basic'))
    family.CACHE_SIZE=1  # Host object retention only; prepared leaves are on disk.
    output=Path(out)


def compile_domain(bounds):
    from gtsim_region_tir import SpecializationRequired
    try:
        program=family.compile_leaf(bounds)
    except SpecializationRequired as error:
        axes=sorted(a for a in error.axes if a<3 and bounds[a][1]-bounds[a][0]>1)
        if not axes:
            raise
        return dict(axis=axes[0],reason=str(error))
    raw=json.dumps(program.document,separators=(',',':')).encode()
    path=output/(name(bounds)+'.json.gz')
    path.write_bytes(gzip.compress(raw,mtime=0))
    return dict(leaf=True,sha256=digest(path))


def prepare(args,bundle,inputs,profile):
    from gtsim_region_family import family_document
    # The root is still attempted with the stock compiler. This reason labels
    # the host execution path; it does not force any partition or CTA split.
    doc=family_document(bundle,inputs,None,profile,'parallel exact launch-domain preparation')
    target=args.folder/'prepared-family';target.mkdir(exist_ok=True)
    tree={};bounds=tuple((0,n) for n in doc['grid'])
    leaves={};start=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'),
                             initializer=initialize,initargs=(str(args.gtsim_root),doc,str(target),str(profile.path))) as pool:
        pending={pool.submit(compile_domain,bounds):(bounds,tree)}
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                domain,node=pending.pop(future)
                result=future.result()
                if result.get('leaf'):
                    node['leaf']=True;leaves[name(domain)]=result['sha256']
                    print('prepared',name(domain),'leaves',len(leaves),'pending',len(pending),flush=True)
                else:
                    axis=result['axis'];low,high=domain[axis];middle=(low+high)//2
                    node.update(axis=axis,middle=middle,children={})
                    for side,interval in enumerate(((low,middle),(middle,high))):
                        child=list(domain);child[axis]=interval;child=tuple(child)
                        node['children'][side]={}
                        pending[pool.submit(compile_domain,child)]=(child,node['children'][side])
    manifest=dict(schema='gtsim.host-prepared-family.v1',document=doc,tree=tree,leaves=leaves,
                  bundle_sha256=bundle['bundle_sha256'],inputs_sha256=digest(args.folder/'tile_inputs.json'),
                  profile_sha256=profile.sha256,prepare_seconds=time.monotonic()-start,
                  implementation_sha256={p.name:digest(p) for p in (args.gtsim_root/'scripts').glob('*.py')},
                  helper_sha256=digest(Path(__file__)))
    (target/'manifest.json').write_text(json.dumps(manifest,separators=(',',':')))
    return manifest


def run(args,manifest,profile):
    import gtsim_region_tile
    from gtsim_region_family import ProgramFamily
    from gtsim_region_model import Program
    def tree_keys(node):
        return {**node,'children':{int(k):tree_keys(v) for k,v in node['children'].items()}} if 'children' in node else dict(node)
    original_init=ProgramFamily.__init__
    def init(self,document,p):
        original_init(self,document,p)
        self.tree=tree_keys(manifest['tree'])
    def leaf(self,bounds):
        key=tuple(bounds)
        if key in self.cache:
            self.cache.move_to_end(key);return self.cache[key]
        path=args.folder/'prepared-family'/(name(bounds)+'.json.gz')
        if digest(path)!=manifest['leaves'][name(bounds)]:
            raise ValueError('prepared leaf content changed')
        raw=json.loads(gzip.decompress(path.read_bytes()))
        result=Program(raw,self.profile)
        self.cache[key]=result
        if len(self.cache)>self.CACHE_SIZE:self.cache.popitem(last=False)
        return result
    def compiled(bundle,p,inputs=None,kernel=None):
        if bundle['bundle_sha256']!=manifest['bundle_sha256'] or p.sha256!=manifest['profile_sha256']:
            raise ValueError('prepared family source/profile mismatch')
        return manifest['document']
    ProgramFamily.__init__,ProgramFamily.compile_leaf=init,leaf
    gtsim_region_tile.compile_bundle=compiled
    sys.argv=[str(args.gtsim_root/'scripts/gtsim_region.py'),str(args.folder/'bundle.json'),
              '--model','basic','--profile',str(profile.path),'--inputs',str(args.folder/'tile_inputs.json'),
              '--report',str(args.folder/'report.json'),'--trace',str(args.folder/'trace.jsonl'),
              '--trace-cta','0','--progress',str(args.folder/'progress.json')]
    if args.cache_library:
        sys.argv+=['--cache-library',str(args.cache_library)]
    try:
        runpy.run_path(sys.argv[0],run_name='__main__')
    except SystemExit as error:
        if error.code not in (None,0):
            raise


def main():
    command=[sys.executable,*sys.argv]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--gtsim-root',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--cache-library',type=Path)
    p.add_argument('--profile',type=Path,help='same profile for domain preparation and final simulation')
    p.add_argument('--reuse',action='store_true',help='reuse hash-checked host preparation')
    args=p.parse_args();args.folder=args.folder.resolve();args.gtsim_root=args.gtsim_root.resolve()
    if args.workers<1:p.error('positive workers required')
    (args.folder/'simulate.command.json').write_text(json.dumps(command,indent=2))
    sys.path.insert(0,str(args.gtsim_root/'scripts'))
    from gtsim_region_model import Profile,default_profile
    profile=Profile(args.profile.resolve() if args.profile else default_profile(),model='basic')
    bundle=json.loads((args.folder/'bundle.json').read_text());inputs=json.loads((args.folder/'tile_inputs.json').read_text())
    start=time.monotonic()
    if args.reuse:
        manifest=json.loads((args.folder/'prepared-family/manifest.json').read_text())
        actual={p.name:digest(p) for p in (args.gtsim_root/'scripts').glob('*.py')}
        if (actual!=manifest['implementation_sha256'] or profile.sha256!=manifest['profile_sha256']
                or digest(args.folder/'tile_inputs.json')!=manifest['inputs_sha256']
                or bundle['bundle_sha256']!=manifest['bundle_sha256']):
            raise ValueError('prepared family provenance mismatch')
    else:
        manifest=prepare(args,bundle,inputs,profile)
    run(args,manifest,profile)
    report=json.loads((args.folder/'report.json').read_text())
    report['host']['prepare_seconds']=manifest['prepare_seconds']
    report['host_preparation']=dict(kind='parallel-stock-domain-compiler',helper_sha256=digest(Path(__file__)),
                                    leaves=len(manifest['leaves']),workers=args.workers,
                                    manifest_sha256=digest(args.folder/'prepared-family/manifest.json'))
    (args.folder/'report.json').write_text(json.dumps(report,indent=2))
    case=json.loads((args.folder/'case.json').read_text())
    record=dict(case=case,status=report['status'],predicted_us=report.get('microseconds'),measured_us=None,
                host=report['host'],simulate=dict(seconds=time.monotonic()-start,returncode=0),
                trace_scope='CTA 0; timing covers full grid',host_preparation=report['host_preparation'])
    (args.folder/'run.json').write_text(json.dumps(record,indent=2))


if __name__=='__main__':main()
