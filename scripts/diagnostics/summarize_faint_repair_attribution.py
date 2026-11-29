"""Recompute compact-mask interventions and summarize their ordered attribution."""
from collections import defaultdict
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from scripts.diagnostics import attribute_faint_repair as run

OUT, read, write = run.OUT, run.read, run.write
VARIANTS = ('predicted', 'inside_support', 'visible_only')
SHARED = ('no_repair', 'oracle_visible', 'oracle_support')


def cells(rows, arm, variant):
    return [r['arms'][arm][variant] if arm else r['shared'][variant] for r in rows]


def aggregate(rows, arm, variant):
    chosen = cells(rows, arm, variant)
    counts = {k: sum(c['counts'][k] for c in chosen) for k in ('tp', 'fp', 'fn', 'tn')}
    sources = defaultdict(lambda: [0, 0])
    for row, cell in zip(rows, chosen):
        sources[row['source_id']][0] += cell['counts']['tp']; sources[row['source_id']][1] += cell['counts']['fn']
    return {'counts': counts, 'source_macro_recall': statistics.mean(tp / (tp+fn) for tp,fn in sources.values()),
        'pixel_precision': counts['tp']/(counts['tp']+counts['fp']) if counts['tp']+counts['fp'] else None,
        'repair': {k: statistics.mean(values) if (values := [c['repair'][k] for c in chosen if c['repair'][k] is not None]) else None for k in chosen[0]['repair']},
        'worse_than_input': sum(c['repair']['whole_mse'] > r['shared']['no_repair']['repair']['whole_mse'] + 1e-12 for r, c in zip(rows, chosen)),
        'better_than_input': sum(c['repair']['whole_mse'] < r['shared']['no_repair']['repair']['whole_mse'] - 1e-12 for r, c in zip(rows, chosen))}


def compare(rows, arms, comparator):
    m, c = arms['matched'], arms[comparator]
    gaps = {v: m[v]['repair']['whole_mse'] - c[v]['repair']['whole_mse'] for v in VARIANTS}
    original = gaps['predicted']; clipped = gaps['inside_support']
    component_gap = {k: m['attribution'][k] - c['attribution'][k] for k in m['attribution']}
    assert abs(sum(component_gap.values()) - original) < 1e-10
    by_source = []
    for sid in sorted({r['source_id'] for r in rows}):
        sub = [r for r in rows if r['source_id'] == sid]
        by_source.append({'source_id': sid, 'gaps': {v: statistics.mean(r['arms']['matched'][v]['repair']['whole_mse'] - r['arms'][comparator][v]['repair']['whole_mse'] for r in sub) for v in VARIANTS},
            'oracle_vs_input': statistics.mean(r['shared']['oracle_visible']['repair']['whole_mse'] - r['shared']['no_repair']['repair']['whole_mse'] for r in sub)})
    return {'matched_minus_comparator_mse': gaps, 'attribution_component_gaps': component_gap,
        'outside_intervention_gap_reduction': original - clipped,
        'outside_intervention_gap_reduction_percent': 100 * (original - clipped) / original if original > 1e-12 else None,
        'positive_gap_removed_by_support_intervention': original > 1e-12 and clipped <= 1e-12,
        'source_rows': by_source,
        'matched_worse_sources_before': sum(r['gaps']['predicted'] > 1e-12 for r in by_source),
        'matched_worse_sources_after_support_clip': sum(r['gaps']['inside_support'] > 1e-12 for r in by_source),
        'oracle_worse_than_input_sources': sum(r['oracle_vs_input'] > 1e-12 for r in by_source)}


def summarize(rows):
    arms = {}
    for arm in run.ARMS:
        arms[arm] = {v: aggregate(rows, arm, v) for v in VARIANTS}
        arms[arm]['attribution'] = {k: statistics.mean(r['arms'][arm]['attribution'][k] for r in rows) for k in rows[0]['arms'][arm]['attribution']}
        arms[arm]['outside_neighborhood_coupling'] = statistics.mean(r['arms'][arm]['attribution']['outside_removal_effect'] - r['arms'][arm]['predicted']['repair']['outside_contribution'] for r in rows)
    return {'cases': len(rows), 'sources': len({r['source_id'] for r in rows}), 'arms': arms,
        'shared': {v: aggregate(rows, None, v) for v in SHARED},
        'matched_vs_legacy': compare(rows, arms, 'legacy'), 'matched_vs_control': compare(rows, arms, 'control')}


def independent_replay(rows, p):
    _, _, originals = run.cases_and_sources()
    cases = {r['id']: r for r in read(OUT / 'input_manifest.json')}
    maximum_error = 0.; checks = 0; clipping_checks = 0
    oracle_pixels = []
    for i, row in enumerate(rows, 1):
        x, clean, truth, invisible, native, regions = run.inputs(cases[row['id']], p['sources'], originals)
        assert run.digest(x) == row['image_digest']
        with np.load(OUT / 'masks' / (row['id'] + '.npz'), allow_pickle=False) as z:
            assert np.array_equal(z['truth'], truth) and np.array_equal(z['invisible'], invisible)
            masks = {a: z[a + '_mask'].copy() for a in run.ARMS}
        choices = [(None, 'no_repair', np.zeros_like(truth)), (None, 'oracle_visible', truth), (None, 'oracle_support', truth | invisible)]
        for a, mask in masks.items():
            choices += [(a, 'predicted', mask), (a, 'inside_support', mask & (truth | invisible)), (a, 'visible_only', mask & truth)]
            assert np.array_equal((mask & (truth | invisible))[truth], mask[truth])
            assert np.array_equal((mask & truth)[truth], mask[truth]); clipping_checks += 2
        input_error = ((x.astype(np.float64)-clean.astype(np.float64))**2).mean(axis=2)
        for arm, kind, mask in choices:
            # Separate implementation from the executor's repair and metric helpers.
            result = cv2.inpaint(x, mask.astype(np.uint8)*255, 3, cv2.INPAINT_TELEA) if np.any(mask) else x.copy()
            result = np.where(mask[..., None], result, x).astype(np.uint8)
            assert np.array_equal(result[~mask], x[~mask])
            expected = row['arms'][arm][kind] if arm else row['shared'][kind]
            assert run.digest(mask) == expected['mask_digest'] and run.digest(result) == expected['repair_digest']
            counts = {'tp': np.count_nonzero(mask & truth), 'fp': np.count_nonzero(mask & ~(truth | invisible)),
                'fn': np.count_nonzero(~mask & truth), 'tn': np.count_nonzero(~mask & ~(truth | invisible))}
            assert counts == expected['counts']
            error = ((result.astype(np.float64)-clean.astype(np.float64))**2).mean(axis=2)
            metrics = {'whole_mse': float(error.mean())}
            for name, region in regions.items():
                metrics[name+'_contribution'] = float(error[region].sum()/error.size)
                metrics[name+'_mse'] = float(error[region].mean()) if region.any() else None
            for k, v in metrics.items():
                target = expected['repair'][k]
                if v is None: assert target is None
                else: maximum_error = max(maximum_error, abs(target-v))
            if arm is None and kind == 'oracle_visible':
                delta = error-input_error
                oracle_pixels.append({'id': row['id'], 'dataset': row['dataset'], 'group': row['group'],
                    'visible_pixels': int(truth.sum()), 'oracle_visible_pixels_helped': int(((delta < -1e-12)&truth).sum()),
                    'oracle_visible_pixels_harmed': int(((delta > 1e-12)&truth).sum()),
                    'oracle_visible_pixels_unchanged': int(((np.abs(delta) <= 1e-12)&truth).sum())})
            checks += 1
        if i % 24 == 0: print('INDEPENDENT REPLAY', i, '/72', flush=True)
    assert checks == 1080 and clipping_checks == 576 and maximum_error < 1e-10
    return {'status': 'passed', 'independent_mask_repair_replays': checks, 'preserved_visible_tp_checks': clipping_checks,
        'maximum_mse_difference': maximum_error, 'all_repair_arrays_and_masks_exact': True}, oracle_pixels


def main():
    assert not (OUT / 'analysis.json').exists()
    p = read(OUT / 'protocol.json'); ex = read(OUT / 'execution_verification.json')
    assert ex['status'] == 'passed' and ex['training_updates'] == 0 and ex['forward_calls'] == 148
    assert run.sha(OUT / 'records.json') == ex['records_sha256']
    rows = read(OUT / 'records.json'); assert len(rows) == 72
    verification, pixel_rows = independent_replay(rows, p)
    result = {}
    for dataset in ('r0', 'r1_matched'):
        selected = [r for r in rows if r['dataset'] == dataset]
        result[dataset] = {'all_selected': summarize(selected), 'faint': summarize([r for r in selected if r['group'].startswith('faint_')]),
            'groups': {g: summarize([r for r in selected if r['group'] == g]) for g in run.GROUPS}}
    result['limits'] = read(OUT / 'plan.json')['limitations']
    verification.update({'script_sha256': run.sha(__file__), 'records_sha256': run.sha(OUT / 'records.json'), 'created_utc': run.now()})
    write('analysis.json', result); write('verification.json', verification); write('oracle_pixel_checks.json', pixel_rows)
    for d in ('r0', 'r1_matched'):
        for subset in ('faint', 'all_selected'):
            data = result[d][subset]; print(d, subset, 'N', data['cases'])
            print('shared', {k: {'MSE': v['repair']['whole_mse'], 'worse_input': v['worse_than_input']} for k,v in data['shared'].items()})
            for arm in run.ARMS:
                x = data['arms'][arm]
                print(arm, {k: x[k]['repair']['whole_mse'] for k in VARIANTS}, 'terms', x['attribution'])
            print('matched_vs_legacy', {k:v for k,v in data['matched_vs_legacy'].items() if k!='source_rows'})
    print('VERIFIED', verification, flush=True)


if __name__ == '__main__': main()
