"""Join supplied medians by exact case/backend identity; never infer a failed timing."""
import json
import math

from model_cases import important_cases


def load_hardware(path):
    if path is None:
        return None
    data = json.loads(path.read_text(encoding='utf-8'))
    if data['device'] != 'ppu15' or data['unit'] != 'microseconds':
        raise ValueError('This comparison requires PPU 1.5 measurements in microseconds')
    specs = {c['name']: c for c in important_cases()}
    rows = {}
    for row in data['cases']:
        name = row['name']
        if name in rows or name not in specs:
            raise ValueError('duplicate or unknown hardware case: ' + name)
        expected = 'TileLang' if specs[name]['backend'] == 'tilelang' else 'PyTorch'
        if row['backend'] != expected:
            raise ValueError('hardware backend mismatch: ' + name)
        values = (row['hot_median_us'], row['cold_median_us'])
        if row['status'] == 'passed':
            if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in values):
                raise ValueError('invalid hardware time: ' + name)
        elif row['status'] != 'failed' or any(v is not None for v in values):
            raise ValueError('invalid hardware status/timing: ' + name)
        rows[name] = row
    return dict(metadata={k: v for k, v in data.items() if k != 'cases'}, rows=rows)


def attach_hardware(row, hardware, ppu15_us=None):
    measured = hardware['rows'].get(row['name']) if hardware else None
    row['hardware'] = measured
    # Avoid an ambiguous measured_us: hot and cold remain separate throughout.
    row['measured_us'] = None
    for condition in ('hot', 'cold'):
        value = measured[f'{condition}_median_us'] if measured else None
        row[f'error15_{condition}_pct'] = (
            (ppu15_us / value - 1) * 100 if ppu15_us is not None and value is not None else None
        )
    return row
