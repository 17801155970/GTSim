"""Reuse a receipt only when the complete simulation inputs are identical.

Program accepts top-level analysis as reporting metadata and never reads it in
runtime scheduling. All executable fields, addresses, types, edges, capacities,
launch mappings, profile and native-cache implementation remain in the key.
"""
from pathlib import Path
import copy
import shutil
import baseline_tools as core

ROOT=Path(__file__).resolve().parent


def execution_key(folder,profile,library):
    doc=core.read(folder/'program.region.json.gz')
    def executable(d):return {k:v for k,v in d.items() if k!='analysis'}
    if doc['schema']=='gtsim.region.family.v1':
        m=core.read(folder/'prepared-family/manifest.json')
        structure=dict(envelope={k:v for k,v in doc.items() if k not in ('source','inputs','analysis','provenance','assumptions')},tree=m['tree'],
            leaves={k:core.identity(executable(core.read(folder/'prepared-family'/(k+'.json.gz')))) for k in m['leaves']})
    else:structure=executable(doc)
    if (folder/'schedule.json').exists():
        structure=dict(program=structure,cta_order=core.read(folder/'schedule.json')['order'])
    return core.identity(dict(structure=structure,profile=profile.sha256,native_cache=core.sha(library),
        engine=core.read(ROOT/'freeze.json')['engine'],cold_cache=True,launch_overhead=False))


def find_receipt(folder,profile,library):
    key=execution_key(folder,profile,library)
    core.save(folder/'execution-key.json',dict(sha256=key,excluded='Top-level analysis metadata only'))
    for result_path in sorted((ROOT/'source-runs').glob('*/*/result.json')):
        other=result_path.parent
        if other==folder:continue
        result=core.read(result_path)
        if result['status']!='simulated':continue
        prior_key=core.read(other/'execution-key.json')['sha256'] if (other/'execution-key.json').exists() else execution_key(other,profile,library)
        if prior_key!=key:continue
        report=core.read(other/'report.json')
        assert report['profile_sha256']==profile.sha256 and report['cache_library_sha256']==core.sha(library)
        report=copy.deepcopy(report)
        report.update(variant=folder.name,base_dsl_sha256=core.sha(folder/'program.region.json.gz'),
            reused_from=str(other),reused_report_sha256=core.sha(other/'report.json'),
            equivalent_execution_sha256=key,original_simulation_wall_seconds=report['wall_seconds'],wall_seconds=0)
        core.save(folder/'report.json',report);shutil.copy2(other/'trace.json.gz',folder/'trace.json.gz')
        core.save(folder/'reuse-proof.json',dict(execution_sha256=key,source=str(other),
            source_report_sha256=core.sha(other/'report.json'),
            evidence='All simulation fields equal after excluding unused top-level analysis metadata; target source/DSL audits and numerical checks run separately'))
        return report
    return None
