"""Safely unpack the completed campaign and verify every sealed artifact."""
import argparse, hashlib, json, tarfile
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);a=p.parse_args()
    root=Path(__file__).resolve().parent
    with tarfile.open(a.archive,'r:gz') as archive:
        for member in archive.getmembers():
            target=(root/member.name).resolve()
            assert target==root or root in target.parents,member.name
            assert member.isfile() or member.isdir(),member.name
        archive.extractall(root,filter='data')
    manifest=json.loads((root/'artifact-manifest.json').read_text(encoding='utf-8'))
    total=0
    for name,expected in manifest['files'].items():
        f=root/name;raw=f.read_bytes()
        assert len(raw)==expected['bytes'],name
        assert hashlib.sha256(raw).hexdigest()==expected['sha256'],name
        total+=len(raw)
    report=json.loads((root/'report.json').read_text(encoding='utf-8'))
    m=report['metadata']
    assert m['cases']==49 and m['winners_rechecked']==49
    assert not m['pending'] and not m['pending_combinations']
    print('Verified',len(manifest['files']),'files;',total,'bytes; 49 checked cases')

if __name__=='__main__':main()
