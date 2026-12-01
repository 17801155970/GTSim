"""Verify completed native runs, allowing only the recorded config path to differ."""
import hashlib,json
from pathlib import Path
root=Path('/home/wch/work/ppu/speed-validation-20261130')
out=root/'results'
old=root.parent/'issue9-validation-20261130'
post=json.loads((out/'mhc_post.json').read_bytes())
previous=json.loads((old/'results/mhc_post.json').read_bytes())
assert post['status']==previous['status']=='passed'
assert post['total_cycles']==previous['total_cycles'] and post['nodes']==previous['nodes']
assert post['register_estimate']==previous['register_estimate']
for key in previous.keys()-{'adaptor_sha256','simulator','profile'}:
    assert post[key]==previous[key],key
assert post['profile']['sha256']==previous['profile']['sha256']
result=dict(mhc_post=dict(equal_all_common_model_fields=True,before_seconds=3398.1128743439913,
    after=json.loads((out/'mhc_post-wall.json').read_bytes()),phases=post['wall_seconds'],
    cycles=post['total_cycles'],nodes=sum(post['nodes'].values())),native_fuse={})
normalized=[]
configs=[]
for version in ('before','after'):
    name='native_fuse_'+version
    wall=json.loads((out/(name+'-wall.json')).read_bytes())
    assert wall['returncode']==0
    raw=(out/(name+'.log')).read_bytes()
    lines=raw.decode().splitlines()
    profile=next(line.removeprefix('Profile: ') for line in lines if line.startswith('Profile: '))
    configs.append(hashlib.sha256(Path(profile).read_bytes()).hexdigest())
    normalized.append([line for line in lines if not line.startswith('Profile: ')])
    result['native_fuse'][version]=dict(wall=wall,stdout_sha256=hashlib.sha256(raw).hexdigest(),profile=profile)
assert configs[0]==configs[1]
assert normalized[0]==normalized[1]
result['native_fuse'].update(equal_output_except_profile_path=True,config_sha256=configs[0])
(out/'comparison.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
