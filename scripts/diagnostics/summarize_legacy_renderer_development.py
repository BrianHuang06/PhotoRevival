"""Pair legacy and matched renderers using the same frozen cases and metrics."""
from collections import defaultdict
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scripts.diagnostics import evaluate_legacy_renderer_development as run
from scripts.diagnostics import evaluate_cross_renderer_development as base

ARMS = ('frozen', 'control', 'legacy', 'matched')
read, sha, write = run.read, run.sha, run.write
OUT = run.OUT


def normalize(cell):
    return {k.replace('_whole_contribution', '_contribution'): v for k, v in cell.items()}


def metric(rows, arm, common=False):
    key = 'fixed039_counts' if common else 'counts'
    c = {k: sum(r['arms'][arm][key][k] for r in rows) for k in ('tp', 'fp', 'fn', 'tn')}
    sources = defaultdict(lambda: [0, 0])
    for r in rows:
        q = r['arms'][arm][key]; sources[r['source_id']][0] += q['tp']; sources[r['source_id']][1] += q['fn']
    recalls = [tp / (tp + fn) for tp, fn in sources.values() if tp + fn]
    result = {'counts': c, 'source_macro_recall': statistics.mean(recalls) if recalls else None,
        'pixel_precision': c['tp'] / (c['tp'] + c['fp']) if c['tp'] + c['fp'] and recalls else None}
    if not common:
        result['repair'] = {k: statistics.mean(values) if (values := [r['arms'][arm]['repair'][k] for r in rows if r['arms'][arm]['repair'][k] is not None]) else None for k in rows[0]['arms'][arm]['repair']}
        result['worse_than_input_cases'] = sum(r['arms'][arm]['repair']['whole_mse'] > r['input_repair']['whole_mse'] for r in rows)
    return result


def delta(a, b):
    result = {k + '_pp': 100 * (a[k] - b[k]) if a[k] is not None and b[k] is not None else None for k in ('source_macro_recall', 'pixel_precision')}
    if 'repair' in a:
        for k in ('whole_mse', 'outside_mse', 'visible_mse'):
            x, y = a['repair'][k], b['repair'][k]
            result[k + '_difference'] = x - y if x is not None and y is not None else None
            result[k + '_percent'] = 100 * (x / y - 1) if x is not None and y else None
    return result


def dominates(a, b):
    directions = [a['source_macro_recall'] - b['source_macro_recall'], a['pixel_precision'] - b['pixel_precision'],
        b['repair']['whole_mse'] - a['repair']['whole_mse'], b['repair']['outside_mse'] - a['repair']['outside_mse']]
    return all(x >= -1e-12 for x in directions) and any(x > 1e-12 for x in directions)


def summarize(rows):
    selected = {a: metric(rows, a) for a in ARMS}
    result = {'case_count': len(rows), 'source_count': len({r['source_id'] for r in rows}),
        'selected': selected, 'common039_detection_only': {a: metric(rows, a, True) for a in ARMS},
        'input_whole_mse': statistics.mean(r['input_repair']['whole_mse'] for r in rows),
        'legacy_vs_matched': delta(selected['legacy'], selected['matched']),
        'legacy_vs_control': delta(selected['legacy'], selected['control']),
        'groups': {g: {a: metric([r for r in rows if r['group'] == g], a) for a in ARMS} for g in sorted({r['group'] for r in rows})}}
    result['source_rows'] = [{'source_id': sid, 'arms': {a: metric([r for r in rows if r['source_id'] == sid], a) for a in ARMS}} for sid in sorted({r['source_id'] for r in rows})]
    result['source_directions_legacy_vs_matched'] = {
        'recall_higher': sum(r['arms']['legacy']['source_macro_recall'] > r['arms']['matched']['source_macro_recall'] for r in result['source_rows']) if selected['legacy']['source_macro_recall'] is not None else None,
        'whole_mse_lower': sum(r['arms']['legacy']['repair']['whole_mse'] < r['arms']['matched']['repair']['whole_mse'] for r in result['source_rows']),
        'outside_mse_lower': sum(r['arms']['legacy']['repair']['outside_mse'] < r['arms']['matched']['repair']['outside_mse'] for r in result['source_rows'])}
    if selected['legacy']['source_macro_recall'] is not None:
        result['dominance'] = {'legacy_over_matched': dominates(selected['legacy'], selected['matched']),
            'matched_over_legacy': dominates(selected['matched'], selected['legacy'])}
    return result


def main():
    assert not (OUT / 'analysis.json').exists()
    ex = read(OUT / 'execution_verification.json'); p = read(OUT / 'protocol.json')
    assert ex['status'] == 'passed' and ex['training_updates'] == 0 and ex['inference_calls'] == 290
    for key in ('records', 'r0_records'):
        assert sha(OUT / (key + '.json')) == ex[key + '_sha256']
    for path, expected in read(OUT / 'reference_manifest.json').items(): assert sha(path) == expected
    old0 = {r['id']: r for r in read(base.PRIOR / 'records.json')}
    old12 = {r['id']: r for r in read(base.OUT / 'records.json')}
    fresh = read(OUT / 'r0_records.json') + read(OUT / 'records.json')
    assert len(fresh) == 444 and len({r['id'] for r in fresh}) == 444
    combined = []; max_error = 0.
    for row in fresh:
        previous = (old0 if row['dataset'].startswith('r0') else old12)[row['id']]
        assert row['source_id'] == previous['source_id'] and row['group'] == previous['group']
        assert row['region_pixels'] == previous['region_pixels']
        assert row['input_repair'] == normalize(previous['input_repair'])
        arms = {a: {'counts': c['counts'], 'fixed039_counts': c['fixed039_counts'], 'repair': normalize(c['repair'])} for a, c in previous['arms'].items()}
        arms['legacy'] = row['legacy']
        for cell in arms.values():
            for key in ('counts', 'fixed039_counts'):
                assert cell[key]['tp'] + cell[key]['fn'] == row['region_pixels']['visible']
                assert sum(cell[key].values()) == row['region_pixels']['visible'] + row['region_pixels']['outside']
            e = cell['repair']; max_error = max(max_error, abs(sum(v for k, v in e.items() if k.endswith('_contribution')) - e['whole_mse']))
        combined.append({**{k: row[k] for k in ('id', 'source_id', 'dataset', 'group', 'region_pixels', 'input_repair')}, 'arms': arms})
    assert max_error < 1e-10
    result = {d: summarize([r for r in combined if r['dataset'] == d]) for d in ('r0', 'r0_controls', 'r1_matched', 'r2_withheld')}
    # Recompute every comparator aggregate from records and compare to its previous report.
    previous12 = read(base.OUT / 'analysis.json'); previous0 = read(base.PRIOR / 'analysis.json')
    aggregate_checks = 0
    for d in ('r0', 'r0_controls', 'r1_matched', 'r2_withheld'):
        prior = previous0['damaged' if d == 'r0' else 'controls'] if d.startswith('r0') else previous12[d]['selected']
        for arm in ('frozen', 'control', 'matched'):
            cur = result[d]['selected'][arm]; prev = prior[arm]
            assert cur['counts'] == prev['counts']
            if d != 'r0_controls':
                assert abs(cur['source_macro_recall'] - prev['source_macro_recall']) < 1e-12
                assert abs(cur['pixel_precision'] - prev['pixel_precision']) < 1e-12
            for k, value in normalize(prev['repair']).items():
                assert cur['repair'][k] is None if value is None else abs(cur['repair'][k] - value) < 1e-12
            aggregate_checks += 1
    # Independently replay four saved score maps and all saved comparator example arrays.
    all_rows = {r['id']: r for r in combined}; example_checks = []
    for ident in p['examples']:
        row = all_rows[ident]
        with np.load(OUT / 'examples' / (ident + '.npz'), allow_pickle=False) as new, np.load(base.OUT / 'examples' / (ident + '.npz'), allow_pickle=False) as previous:
            arrays = {a: new['legacy_score'] if a == 'legacy' else previous[a + '_score'] for a in ARMS}
            native = base.image(p['sources'][row['source_id']]['ignore_path'], 'L') > 0
            for arm, score in arrays.items():
                cell, _ = run.measure(previous['image'], previous['clean'], previous['truth'], previous['invisible'], native, score, p['thresholds'][arm])
                target = row['arms'][arm]
                assert cell['counts'] == target['counts'] and cell['fixed039_counts'] == target['fixed039_counts']
                for k, value in target['repair'].items():
                    assert cell['repair'][k] is None if value is None else abs(cell['repair'][k] - value) < 1e-12
                if arm == 'legacy':
                    assert all(cell[k] == target[k] for k in ('score_digest', 'mask_digest', 'repair_digest'))
                else:
                    assert all(cell[k] == old12[ident]['arms'][arm][k] for k in ('score_digest', 'mask_digest', 'repair_digest'))
                example_checks.append({'case': ident, 'arm': arm, 'counts_and_repair_exact': True})
    result['comparison_rule'] = read(OUT / 'plan.json')['comparison_rule']
    result['all_three_tasks_dominance'] = {k: all(result[d]['dominance'][k] for d in ('r0', 'r1_matched', 'r2_withheld')) for k in ('legacy_over_matched', 'matched_over_legacy')}
    result['verification'] = {'status': 'passed', 'cases': 444, 'reference_aggregates_reproduced': aggregate_checks,
        'example_replays': len(example_checks), 'regional_mse_sum_max_error': max_error, 'script_sha256': sha(__file__),
        'records_sha256': ex['records_sha256'], 'r0_records_sha256': ex['r0_records_sha256'], 'created_utc': base.now()}
    write('analysis.json', result)
    write('example_verification.json', example_checks)
    write('verification.json', result['verification'])
    for d, group in result.items():
        if d not in ('r0', 'r0_controls', 'r1_matched', 'r2_withheld'): continue
        print(d)
        for arm, m in group['selected'].items():
            print(arm, {k: m[k] for k in ('source_macro_recall', 'pixel_precision')}, {k: m['repair'][k] for k in ('whole_mse', 'outside_mse')}, 'worse_input', m['worse_than_input_cases'])
        print('legacy_vs_matched', group['legacy_vs_matched'], group['source_directions_legacy_vs_matched'])


if __name__ == '__main__':
    main()
