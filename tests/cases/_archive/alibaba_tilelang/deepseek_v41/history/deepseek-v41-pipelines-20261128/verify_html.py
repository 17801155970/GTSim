"""Validate offline references and byte-exact embedded replay artifacts."""
import base64
import csv
import gzip
import hashlib
import io
from html.parser import HTMLParser
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent

class ReportParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.ids=set();self.scripts={};self.current=None;self.links=[];self.downloads=[];self.svg_count=0
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:
            assert a['id'] not in self.ids,('duplicate id',a['id'])
            self.ids.add(a['id'])
        for attribute in ('src','href'):
            if attribute in a:
                assert a[attribute].startswith('#'),('external resource',tag,a[attribute])
                self.links.append(a[attribute][1:])
        if 'data-asset' in a:self.downloads.append(a['data-asset'])
        if tag=='svg':self.svg_count+=1
        if tag=='script' and 'id' in a:
            self.current=a['id'];self.scripts[self.current]=[]
    def handle_endtag(self,tag):
        if tag=='script':self.current=None
    def handle_data(self,data):
        if self.current:self.scripts[self.current].append(data)

def main():
    target=ROOT/(sys.argv[1] if len(sys.argv)>1 else 'DeepSeek-V4.1-PPU15-traces.html')
    parser=ReportParser();parser.feed(target.read_text(encoding='utf-8'))
    assert all(anchor in parser.ids for anchor in parser.links)
    metadata=json.loads(''.join(parser.scripts['metadata']))
    assert (target.name=='preview.html' or len(metadata)==15) and parser.svg_count==2*len(metadata)+1
    total=0
    for name in parser.downloads:
        data=base64.b64decode(''.join(parser.scripts['blob-'+name]),validate=True)
        assert data==(ROOT/'replay'/name).read_bytes(),name
        if name.endswith('.tsv.gz') and '.residency.' not in name:
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
                rows=sum(1 for _ in stream)-1
            case=name.removesuffix('.tsv.gz')
            assert rows==metadata[case]['count'],case
            total+=rows
    result=dict(html=str(target),cases=len(metadata),svg_charts=parser.svg_count,embedded_downloads=len(parser.downloads),
                trace_nodes=total,bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                offline_references=True,embedded_files_byte_exact=True)
    (ROOT/'artifact-validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__':main()
