"""Check seeded host preparation against the archived compiler-generated leaves."""
from pathlib import Path
import baseline_tools as core
from seeded_prepare import prepare

ROOT=Path(__file__).resolve().parent


if __name__=='__main__':
    case='attn_decode_b8_s1_l8192_r1'
    prior=Path(core.read(ROOT/'provenance.json')['previous_remote'])/'runs'/case/'prepared-family'
    seed=core.read(prior/'manifest.json');folder=ROOT/'host-check';folder.mkdir(exist_ok=True)
    (folder/'tile_inputs.json').write_bytes((ROOT/'inputs'/case/'tile_inputs.json').read_bytes())
    profile=core.Profile(ROOT/'profile/device.cfg',model='basic')
    manifest=prepare(folder,seed['document'],profile,prior/'manifest.json')
    assert set(manifest['leaves'])==set(seed['leaves'])
    for name in seed['leaves']:
        assert core.identity(core.read(prior/(name+'.json.gz')))==core.identity(core.read(folder/'prepared-family'/(name+'.json.gz'))),name
    core.save(folder/'result.json',dict(status='passed',leaves=len(seed['leaves']),
        proof='Every new leaf equals archived compiler-generated DSL; only host preparation scheduling changed'))
    print('host preparation leaf equality passed',len(seed['leaves']))
