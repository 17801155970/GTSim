import base64,gzip,hashlib,json,math,re,sys
from pathlib import Path
root=Path(sys.argv[1]);data=root/'DeepSeek-V4.1-PPU17-tile-data'
summary=json.loads((data/'summary.json').read_text(encoding='utf-8'))
cases=summary['cases'];assert len(cases)==49
assert len({c['name'] for c in cases})==49
html=(root/'DeepSeek-V4.1-PPU17-tile-traces.html').read_text(encoding='utf-8')
payloads=dict(re.findall(r'<script type="application/octet-stream" id="payload-([^"]+)">([^<]+)</script>',html))
assert len(payloads)==49
profiles=set();implementations=set();families=set();segments=0
for case in cases:
    folder=data/case['name'];report=json.loads((folder/'report.json').read_text())
    assert case['status']==report['status']=='simulated',case['name']
    assert case['measured_us'] is None and case['predicted_us']==report['microseconds']>0
    assert report['model']=='tile-microarchitecture-basic-v1' and report['frontend']=='tile-bundle'
    assert report['completed_regions']==report['accounting']['regions']
    effective=report['effective_parameters']
    assert effective['capacities']['HBM']['value']==216*1024**3
    assert math.isclose(effective['paths']['HBM']['bandwidths'][0]['value']*1300e6,6e12)
    for dtype,target in [('float16',850),('float8_e4m3',2550),('float4_e2m1fn',5100)]:
        rate=effective['peaks']['tile_peak.cube.'+dtype+'.float32']['value']
        assert math.isclose(rate*39*1300e6/1e12,target,rel_tol=1e-12)
    for dtype,rate in [('float16',523),('bfloat16',523),('float32',261),('float64',65)]:
        assert effective['peaks']['cost.fma.'+dtype+'.*.0']['value']==rate
    assert hashlib.sha256(gzip.decompress((folder/'bundle.json.gz').read_bytes())).hexdigest()==report['input_sha256']
    assert hashlib.sha256((folder/'tile_inputs.json').read_bytes()).hexdigest()==report['inputs_sha256']
    baseline=json.loads((folder/'baseline_report.json').read_text())
    for key in ('input_sha256','inputs_sha256','implementation_sha256','model'):
        assert baseline[key]==report[key],(case['name'],key)
    assert case['baseline_us']==baseline['microseconds']
    assert math.isclose(case['speedup'],case['baseline_us']/case['predicted_us'],rel_tol=1e-12)
    assert report['profile_sha256']==hashlib.sha256((data/'device.cfg').read_bytes()).hexdigest()
    packed=(folder/'trace.compact.json.gz').read_bytes()
    assert base64.b64decode(payloads[case['name']])==packed
    trace=json.loads(gzip.decompress(packed));assert trace['events']
    assert trace['end_us']<=case['predicted_us']+1e-6
    for start,end,detail,speed in trace['events']:
        assert all(math.isfinite(v) for v in (start,end,speed))
        assert 0<=start<end<=trace['end_us']+1e-6 and speed>0
        assert 0<=detail<len(trace['details'])
    segments+=len(trace['events']);profiles.add(report['profile_sha256'])
    implementations.add(json.dumps(report['implementation_sha256'],sort_keys=True))
    families.add(case['family'])
assert len(profiles)==len(implementations)==1 and len(families)==6
print(json.dumps(dict(cases=49,kernel_families=len(families),service_segments=segments,
                     profiles=len(profiles),implementations=len(implementations),hardware_values=0,
                     hashes_valid=True,all_regions_completed=True,baseline_inputs_and_implementation_match=True),indent=2))
