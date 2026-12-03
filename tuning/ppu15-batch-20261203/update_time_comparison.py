"""Add audited PPU1.5 DSL tuning columns to the original 1.5/1.7 table.

The original DATA and 1.5-versus-1.7 calculations stay intact. Re-run after
selected.json and validation.json change, then publish the generated HTML.
"""
import argparse
import html
import json
from pathlib import Path

DEFAULT_ROOT = Path(r'C:\Users\hw\Desktop\资料\仿真\PPU竞分\寻优\20261203')
LOCAL_SOURCE = Path(r'C:\Users\hw\Documents\ChatGPT\仿真\GTSim\result\DeepSeek-V4.1-PPU15-tile-time-comparison.html')
REPO_SOURCE = Path(__file__).resolve().parents[2] / 'result' / 'DeepSeek-V4.1-PPU15-tile-time-comparison.html'
SOURCE = REPO_SOURCE if REPO_SOURCE.exists() else LOCAL_SOURCE


def build(root: Path, source: Path, output: Path):
    original = source.read_text(encoding='utf-8-sig')
    selected = json.loads((root / 'selected.json').read_text(encoding='utf-8-sig'))
    validation = json.loads((root / 'validation.json').read_text(encoding='utf-8-sig'))
    audit = json.loads((root / 'source-audit.json').read_text(encoding='utf-8-sig'))
    assert len(selected) == len(audit) == 49
    tuning = {}
    for item in selected:
        name = item['name']
        mode = item['mode']
        if mode and mode != 'baseline':
            assert validation[name][mode]['passed'] and validation[name][mode]['eligible'], (name, mode)
        assert item['source_passed'] and item['baseline_matched'], name
        assert item['baseline_us'] is not None and item['optimized_us'] is not None, name
        tuning[name] = dict(before=item['baseline_us'], after=item['optimized_us'],
                            gain=item['gain_pct'], mode=mode,
                            verified_candidates=item['verified_candidates'])
    assert len(tuning) == 49

    heading = '<th class="num">PPU 1.5 预测 / µs</th>'
    replacement = (heading + '<th class="num">PPU 1.5 DSL 寻优后 / µs</th>'
                   '<th class="num">DSL 耗时降低</th><th>DSL 选用方案</th>')
    assert original.count(heading) == 1
    page = original.replace(heading, replacement)

    anchor = '<p class="intro small">加速比 ='
    details = ('<p class="intro small">PPU 1.5 DSL 寻优后列采用同一 basic 参数、原始 TileLang bundle 和完整 grid 的复跑结果。'
               'DSL 耗时降低 = (1 − 寻优后 ÷ 基线复跑) × 100%。数值是 GTSim 预测。'
               '原有 PPU 1.5 / 1.7 两列及跨版本加速比继续表示原始 DSL。'
               '源 bundle、候选 DSL、调度依赖与工作量的逐项核验见'
               ' <a href="https://github.com/17801155970/GTSim/tree/main/tuning/ppu15-batch-20261203/evidence">寻优证据</a>。'
               '基线是已经验证的最优方案时，前后时间相同。</p>')
    assert page.count(anchor) == 1
    page = page.replace(anchor, details + anchor)

    css_anchor = '</style><body>'
    assert page.count(css_anchor) == 1
    page = page.replace(css_anchor, '.tuning{background:#f0f8f6}.tuning-note{color:#467b6f;font-size:11px}</style><body>')

    script_anchor = 'const $=id=>document.getElementById(id)'
    assert page.count(script_anchor) == 1
    tuning_json = json.dumps(tuning, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    page = page.replace(script_anchor, 'const TUNING=' + tuning_json + ';\n' + script_anchor)

    row_anchor = ' <td class="num value"><a href="${DATA.viewer15}#${encodeURIComponent(c.name)}">${fmt(c.ppu15_us)}</a></td>'
    assert page.count(row_anchor) == 1
    row_replacement = (row_anchor + '\n'
                       ' <td class="num value tuning">${fmt(TUNING[c.name].after)}</td>\n'
                       ' <td class="num value tuning">${TUNING[c.name].gain.toFixed(2)}%</td>\n'
                       ' <td class="tuning"><span class="badge">${TUNING[c.name].mode===\'baseline\'?\'保留基线\':esc(TUNING[c.name].mode)}</span>'
                       '<div class="tuning-note">已核验 ${TUNING[c.name].verified_candidates} 个候选</div></td>')
    page = page.replace(row_anchor, row_replacement)
    assert page.count('PPU 1.5 DSL 寻优后 / µs') == 1
    assert page.count('TUNING[c.name].after') == 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding='utf-8')
    return tuning


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_ROOT / 'DeepSeek-V4.1-PPU15-tile-time-comparison.html')
    arguments = parser.parse_args()
    print('updated', len(build(arguments.root, arguments.source, arguments.output)), 'cases')
