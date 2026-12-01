"""Publish the authorized SHFL issue using the existing Git credential helper."""
import json
import os
from pathlib import Path
import subprocess
import urllib.request
import urllib.error

repo = 'wang-chonghao/PPU-benchmark'
root = Path('E:/ppu/PPU-benchmark')
title = '核查 SHFL 依赖链的循环开销，校准有效结果延迟'
source = root / 'docs/issues/001-shuffle-dependency-latency-loop-overhead.md'
body = source.read_text(encoding='utf-8')
base = 'https://github.com/' + repo + '/blob/main/'
for relative, target in {
    '../../calibration_probe.cu': 'calibration_probe.cu',
    '../../probe_common.cuh': 'probe_common.cuh',
    '../../supplement.py': 'supplement.py',
    '../INTRANET_CALIBRATION.md': 'docs/INTRANET_CALIBRATION.md',
}.items():
    body = body.replace('](' + relative + ')', '](' + base + target + ')')
body += '\n\n仓库离线说明：[' + source.name + '](' + base + 'docs/issues/' + source.name + ')\n'

env = {**os.environ, 'GIT_TERMINAL_PROMPT': '0', 'GCM_INTERACTIVE': 'never'}
p = subprocess.run(['git', 'credential', 'fill'], cwd=root,
                   input='protocol=https\nhost=github.com\npath=' + repo + '.git\n\n',
                   text=True, capture_output=True, env=env, timeout=45)
if p.returncode:
    raise SystemExit('Existing Git credential helper could not provide GitHub API credentials.')
credential = dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
token = credential.get('password')
if not token:
    raise SystemExit('Git credential helper did not supply a token; no issue was created.')

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise RuntimeError('Unexpected API redirect; refusing to forward authorization.')

opener = urllib.request.build_opener(NoRedirect())
def api(path, payload=None):
    request = urllib.request.Request('https://api.github.com' + path,
        data=None if payload is None else json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers={'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json',
                 'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': 'PPU-benchmark-issue-publisher',
                 'Content-Type': 'application/json'})
    try:
        with opener.open(request, timeout=40) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        try:
            message = json.loads(error.read()).get('message', 'GitHub API request failed')
        except Exception:
            message = 'GitHub API request failed'
        raise SystemExit(f'GitHub API HTTP {error.code}: {message}')

page = 1
existing = None
while True:
    issues = api(f'/repos/{repo}/issues?state=all&per_page=100&page={page}')
    existing = next((i for i in issues if 'pull_request' not in i and i['title'] == title), None)
    if existing or len(issues) < 100:
        break
    page += 1
issue = existing or api(f'/repos/{repo}/issues', {'title': title, 'body': body})
verified = api(f'/repos/{repo}/issues/{issue["number"]}')
result = {k: verified[k] for k in ('number', 'html_url', 'title', 'state')}
result['created'] = existing is None
result['body_matches'] = verified['body'] == body
(source.parent.parent.parent.parent / 'issue7-review/shfl-github-issue.json').write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(result, ensure_ascii=False))
