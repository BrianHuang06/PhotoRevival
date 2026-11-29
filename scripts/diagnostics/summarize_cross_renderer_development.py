"""Summarize the frozen no-training development study without selecting thresholds."""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/evaluations/segformer_cross_renderer_development_20261025'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mean(values):
    return statistics.mean(values)


def metric(rows, arm, common=False):
    key = 'fixed039_counts' if common else 'counts'
    by_source = defaultdict(list)
    for row in rows:
        by_source[row['source_id']].append(row['arms'][arm][key])
    counts = {k: sum(row['arms'][arm][key][k] for row in rows) for k in ('tp', 'fp', 'fn', 'tn')}
    recall = [sum(x['tp'] for x in cells) / sum(x['tp'] + x['fn'] for x in cells) for cells in by_source.values()]
    result = {'counts': counts, 'source_macro_recall': mean(recall),
              'pixel_precision': counts['tp'] / (counts['tp'] + counts['fp'])}
    if not common:
        result['repair'] = repair_mean([r['arms'][arm]['repair'] for r in rows])
        result['worse_than_input_cases'] = sum(r['arms'][arm]['repair']['whole_mse'] > r['input_repair']['whole_mse'] for r in rows)
    return result


def repair_mean(cells):
    return {k: mean([c[k] for c in cells if c[k] is not None]) if any(c[k] is not None for c in cells) else None for k in cells[0]}


def percent(new, old):
    return 100 * (new / old - 1) if old else None


def summarize(rows):
    result = {'case_count': len(rows), 'source_count': len({r['source_id'] for r in rows}),
        'selected': {a: metric(rows, a) for a in ('frozen', 'control', 'matched')},
        'common039_detection_only': {a: metric(rows, a, True) for a in ('frozen', 'control', 'matched')},
        'input_repair': repair_mean([r['input_repair'] for r in rows]),
        'interventions': {name: repair_mean([r[name]['repair'] for r in rows]) for name in ('remove_new_outside', 'remove_all_outside')}}
    m, c = result['selected']['matched'], result['selected']['control']
    result['deltas_vs_control'] = {'recall_pp': 100 * (m['source_macro_recall'] - c['source_macro_recall']),
        'precision_pp': 100 * (m['pixel_precision'] - c['pixel_precision']),
        'whole_mse_percent': percent(m['repair']['whole_mse'], c['repair']['whole_mse']),
        'outside_mse_percent': percent(m['repair']['outside_mse'], c['repair']['outside_mse']),
        'visible_mse_percent': percent(m['repair']['visible_mse'], c['repair']['visible_mse'])}
    result['source_rows'] = []
    for sid in sorted({r['source_id'] for r in rows}):
        sub = [r for r in rows if r['source_id'] == sid]
        row = {'source_id': sid, 'arms': {a: metric(sub, a) for a in ('frozen', 'control', 'matched')}}
        row['recall_delta_pp'] = 100 * (row['arms']['matched']['source_macro_recall'] - row['arms']['control']['source_macro_recall'])
        row['whole_mse_delta'] = row['arms']['matched']['repair']['whole_mse'] - row['arms']['control']['repair']['whole_mse']
        row['outside_mse_delta'] = row['arms']['matched']['repair']['outside_mse'] - row['arms']['control']['repair']['outside_mse']
        result['source_rows'].append(row)
    result['source_direction_counts'] = {'recall_positive': sum(r['recall_delta_pp'] > 0 for r in result['source_rows']),
        'whole_mse_worse': sum(r['whole_mse_delta'] > 0 for r in result['source_rows']),
        'outside_mse_worse': sum(r['outside_mse_delta'] > 0 for r in result['source_rows'])}
    result['groups'] = {g: {a: metric([r for r in rows if r['group'] == g], a) for a in ('frozen', 'control', 'matched')} for g in sorted({r['group'] for r in rows})}
    result['comparisons'] = {}
    for ref in ('frozen', 'control'):
        cells = [r['comparisons'][ref] for r in rows]
        total = {'new_by_region': {k: sum(c['new_by_region'][k] for c in cells) for k in cells[0]['new_by_region']},
            'lost_by_region': {k: sum(c['lost_by_region'][k] for c in cells) for k in cells[0]['lost_by_region']},
            'outside_extra_only_on_injected': sum(c['outside_extra_only_on_injected'] for c in cells),
            'outside_delta_contributions': {k: mean([c['outside_delta'][k] for c in cells]) for k in ('new', 'both', 'lost')},
            'new_outside_distance_bins': {k: {'pixels': sum(c['new_outside_distance_bins'][k]['pixels'] for c in cells),
                'whole_mse_contribution': mean([c['new_outside_distance_bins'][k]['whole_mse_contribution'] for c in cells])} for k in ('within2', 'over2_to8', 'over8')}}
        denom = total['outside_delta_contributions']['new']
        for cell in total['new_outside_distance_bins'].values():
            cell['share_of_new_outside_error'] = cell['whole_mse_contribution'] / denom if denom else None
        result['comparisons'][ref] = total
    result['intervention_deltas'] = {k: {'whole_vs_matched_percent': percent(v['whole_mse'], m['repair']['whole_mse']),
        'whole_vs_control_percent': percent(v['whole_mse'], c['repair']['whole_mse']),
        'outside_vs_matched_percent': percent(v['outside_mse'], m['repair']['outside_mse'])} for k, v in result['interventions'].items()}
    return result


def run():
    assert not (OUT / 'analysis.json').exists()
    verification = read(OUT / 'execution_verification.json')
    assert verification['status'] == 'passed' and verification['training_updates'] == 0
    assert verification['records_sha256'] == sha(OUT / 'records.json')
    rows = read(OUT / 'records.json'); plan = read(OUT / 'plan.json')
    assert len(rows) == 288 and len({r['id'] for r in rows}) == 288
    max_error = 0.
    for row in rows:
        assert sum(row['region_pixels'].values()) == 512 * 512
        for cell in [row['input_repair']] + [x['repair'] for x in row['arms'].values()] + [row[k]['repair'] for k in ('remove_new_outside', 'remove_all_outside')]:
            error = abs(sum(v for k, v in cell.items() if k.endswith('_contribution')) - cell['whole_mse'])
            max_error = max(max_error, error)
        for label in ('remove_new_outside', 'remove_all_outside'):
            assert row[label]['counts']['tp'] == row['arms']['matched']['counts']['tp']
        for ref in ('frozen', 'control'):
            c = row['comparisons'][ref]
            assert c['new_by_region']['visible'] - c['lost_by_region']['visible'] == row['arms']['matched']['counts']['tp'] - row['arms'][ref]['counts']['tp']
            assert sum(v['pixels'] for v in c['new_outside_distance_bins'].values()) == c['new_by_region']['outside']
            assert abs(sum(v['whole_mse_contribution'] for v in c['new_outside_distance_bins'].values()) - c['outside_delta']['new']) < 1e-10
    assert max_error < 1e-10
    result = {dataset: summarize([r for r in rows if r['dataset'] == dataset]) for dataset in ('r1_matched', 'r2_withheld')}
    old = read(ROOT / 'artifacts/evaluations/segformer_retention_feasibility_20261025/analysis.json')
    result['r0_reused'] = {'damaged': old['damaged'], 'controls': old['controls'],
        'source': 'artifacts/evaluations/segformer_retention_feasibility_20261025/analysis.json',
        'note': 'Existing frozen R0 result, not new predictions; selected thresholds unchanged. No historical54 scored.'}
    r1, r2 = result['r1_matched'], result['r2_withheld']
    gain = plan['decision_gates']['cross_renderer_gain']; opp = plan['decision_gates']['outside_weighting_opportunity']
    tests = {
        'r2_recall_at_least3pp': r2['deltas_vs_control']['recall_pp'] >= gain['r2_macro_recall_min_gain_pp'],
        'r2_precision_loss_at_most1pp': r2['deltas_vs_control']['precision_pp'] >= -gain['r2_precision_max_loss_pp'],
        'r2_recall_positive_at_least8_sources': r2['source_direction_counts']['recall_positive'] >= gain['r2_positive_sources_min'],
        'r2_support_gated_removal_whole_reduction_at_least5percent': r2['intervention_deltas']['remove_new_outside']['whole_vs_matched_percent'] <= -opp['r2_remove_new_outside_min_whole_mse_reduction_percent'],
        'r1_support_gated_removal_whole_regression_at_most1percent': r1['intervention_deltas']['remove_new_outside']['whole_vs_matched_percent'] <= opp['r1_remove_new_outside_max_whole_mse_regression_percent'],
    }
    passed_gain = all(tests[k] for k in list(tests)[:3])
    passed_opp = all(tests[k] for k in list(tests)[3:])
    result['decision'] = {'tests': tests, 'cross_renderer_gain_gate_passed': passed_gain,
        'outside_weighting_opportunity_gate_passed': passed_opp, 'eligible_to_design_one_matched_pilot': passed_gain and passed_opp,
        'training_started': False, 'production_promotion': False,
        'scope': 'Frozen development screening criteria, not statistical proof or achieved training gain.'}
    result['verification'] = {'status': 'passed', 'mse_contribution_max_abs_error': max_error, 'cases': 288,
        'all_576_interventions_preserve_tp': True, 'all_576_new_lost_tp_balances': True,
        'all_576_distance_partitions': True, 'records_sha256': sha(OUT / 'records.json'), 'script_sha256': sha(__file__),
        'created_utc': datetime.now(timezone.utc).isoformat()}
    (OUT / 'analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    compact = {k: {field: result[k][field] for field in ('selected', 'input_repair', 'deltas_vs_control', 'source_direction_counts', 'intervention_deltas')} for k in ('r1_matched', 'r2_withheld')}
    compact['decision'] = result['decision']
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    run()
