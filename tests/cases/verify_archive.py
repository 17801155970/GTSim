"""Verify archived bytes and references; does not simulate or access the network."""
from pathlib import Path
import gzip,hashlib,json
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
count=0
for row in read(ROOT/'files.json'):
 p=ROOT/row['path'];h=hashlib.sha256();size=0
 with (gzip.open(p,'rb') if row['gzip_wrapped'] else p.open('rb')) as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b);size+=len(b)
 assert size==row['bytes'] and h.hexdigest()==row['sha256'],row['path']
 count+=1
for row in read(ROOT/'index.json')['cases']:
 if 'manifest' not in row:continue
 c=read(ROOT/row['manifest'])
 for k in c['kernels']:
  assert k.get('tir') and (ROOT/k['tir']).is_file(),(row['id'],k['name'],'TIR')
  assert (ROOT/k['report']).is_file(),(row['id'],k['name'],'report')
  report=ROOT/k['report']
  report_data=json.loads(gzip.decompress(report.read_bytes()) if report.suffix=='.gz' else report.read_bytes())
  tir=ROOT/k['tir'];tir_data=gzip.decompress(tir.read_bytes()) if tir.suffix=='.gz' else tir.read_bytes()
  assert hashlib.sha256(tir_data).hexdigest()==report_data['tir_sha256'],(row['id'],k['name'],'TIR identity')
  if k.get('profile_root'):assert (ROOT/k['profile_root']/'ppu15/device.cfg').is_file()
print(f'Archive verified: {count} files; all case inputs, reports, and profiles resolve.')
