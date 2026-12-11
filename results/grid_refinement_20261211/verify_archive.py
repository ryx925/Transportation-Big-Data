"""Verify source hashes and paired evaluation statistics without ML dependencies."""
from pathlib import Path
import gzip
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parent


def read(relative):
    p = ROOT / relative
    data = p.read_bytes()
    return gzip.decompress(data) if p.suffix == '.gz' else data


def main():
    sources = json.loads((ROOT / 'sources.json').read_text(encoding='utf-8'))
    for item in sources:
        assert hashlib.sha256(read(item['file'])).hexdigest() == item['source_sha256'], item['file']
    row = json.loads(read('urban_row/row_coverage_episodes.json.gz'))
    dqn = json.loads(read('urban_dqn/dqn_episodes.json.gz'))
    summary = json.loads(read('urban_paired_summary.json'))
    assert len(row) == len(dqn) == summary['episodes'] == 1000
    for a, b in zip(row, dqn):
        assert (a['scenario_index'], a['scenario_seed'], a['start_rc']) == (b['scenario_index'], b['scenario_seed'], b['start_rc'])
        assert a['curve'][0] == b['curve'][0]
        for record in (a, b):
            curve = record['curve']
            assert len(curve) == 751
            assert all(x <= y + 1e-12 for x, y in zip(curve, curve[1:]))
            assert math.isclose(curve[-1], record['found_fraction'], abs_tol=1e-12)
    for key, records in [('row_coverage', row), ('dqn', dqn)]:
        for field in ('found_fraction', 'steps', 'path_m', 'road_coverage'):
            actual = sum(r[field] for r in records) / len(records)
            assert math.isclose(actual, summary[key]['mean_' + field], abs_tol=1e-10)
    print(f'PASS: {len(sources)} source hashes; 1000 paired layouts, curves and summary statistics')


if __name__ == '__main__':
    main()
