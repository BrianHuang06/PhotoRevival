"""Independent SciPy geometry, integer repair scores and source aggregation replay."""
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import math
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.diagnostics import attribute_native_point_false_edits as ev
from scripts.evaluation.verify_native_point_coverage import equal_tree


def verify():
    import cv2
    import numpy as np
    from scipy.ndimage import distance_transform_edt
    p = ev.frozen()
    out = ev.OUT
    assert not (out / 'verification.json').exists()
    start = time.perf_counter()
    saved = ev.read(out / 'records.json')
    indexed = {(r['id'], r['arm']): r for r in saved}
    assert len(indexed) == len(saved) == 1152
    old = {(r['id'], r['arm']): r for r in ev.read(ev.prior.OUT / 'evaluation_records.json')}
    assets = {(a['arm'], a['input_pixel_sha256']): a for a in ev.read(ev.prior.OUT / 'predictions.json')}
    regions = ('full', 'any', 'spot', 'line', 'normal_proxy', 'outside_support', 'near_proxy', 'far_proxy',
               'correctly_selected_damage', 'missed_damage', 'other')

    def process(g):
        from PIL import Image
        rgb, packed, _, _, _ = ev.data.render_group(g)
        for condition in ('line_then_spot', 'spot_then_line'):
            x, ref = rgb[condition], rgb['control']
            assert ev.digest(x) == g['input_hashes'][condition]
            assert ev.digest(packed[condition]) == g['label_hashes'][condition]
            lab = ev.data.old.unpack(packed[condition])
            predictions = []
            for model in ('line', 'expanded'):
                asset = assets[model, g['input_hashes'][condition]]
                assert ev.sha(ROOT / asset['mask_path']) == asset['mask_sha256']
                with Image.open(ROOT / asset['mask_path']) as im:
                    arr = np.asarray(im)
                assert set(np.unique(arr)).issubset({0, 255})
                predictions.append(arr == 255)
            pred = predictions[0] | predictions[1]
            support = lab['line_support'] | lab['spot_support']
            normal = ~(support | lab['native_uncertainty'])
            assert np.array_equal(normal, lab['normal_proxy'])
            dist = distance_transform_edt(~support)
            near, far = normal & (dist <= 8), normal & (dist > 8)
            assert np.array_equal(near | far, normal) and not np.any(near & far)
            masks = [pred.copy(), pred.copy(), pred.copy(), pred.copy()]
            masks[1][near] = False
            masks[2][far] = False
            masks[3][normal] = False
            assert np.array_equal(masks[3], masks[1] & masks[2])
            assert np.array_equal(masks[0], masks[1] | masks[2])
            target = lab['any_visible']
            zones = [np.ones_like(pred), target, lab['spot_visible'], lab['line_visible'], normal,
                     ~support, near, far, pred & target, ~pred & target, ~(target | normal)]
            assert np.all(sum(z.astype('int8') for z in (zones[8], zones[9], zones[4], zones[10])) == 1)
            missed_sse = None
            for arm, mask in zip(('original', 'remove_near', 'remove_far', 'remove_both'), masks):
                key = (g['id'] + '__' + condition, arm)
                r = indexed[key]
                for name in ('source_id', 'family', 'density', 'layout'):
                    assert r[name] == g[name]
                assert r['group_id'] == g['id'] and r['condition'] == condition
                assert r['input_pixel_sha256'] == ev.digest(x)
                assert np.all(~mask | pred) and np.array_equal(mask & target, pred & target)
                assert np.array_equal(mask[support | lab['native_uncertainty']], pred[support | lab['native_uncertainty']])
                mask8 = mask.astype('uint8') * 255
                repaired = cv2.inpaint(x, mask8, 3, cv2.INPAINT_TELEA)
                assert ev.digest(mask8) == r['mask_pixel_sha256']
                assert ev.digest(repaired) == r['repair_pixel_sha256']
                assert np.array_equal(repaired[~mask], x[~mask])
                assert np.array_equal(repaired[zones[9]], x[zones[9]])
                difference = repaired.astype(np.int32) - ref.astype(np.int32)
                pixel_sse = np.sum(difference * difference, axis=2, dtype=np.int32)
                expected = {name: {'pixels': int(np.count_nonzero(zone)),
                                  'sse': int(np.sum(pixel_sse[zone], dtype=np.int64))}
                            for name, zone in zip(regions, zones)}
                equal_tree(expected, r['regions'])
                assert sum(expected[n]['sse'] for n in ('correctly_selected_damage', 'missed_damage', 'normal_proxy', 'other')) == expected['full']['sse']
                if missed_sse is None:
                    missed_sse = expected['missed_damage']['sse']
                assert missed_sse == expected['missed_damage']['sse']
                assert r['selected_pixels'] == np.count_nonzero(mask)
                assert r['removed_pixels'] == np.count_nonzero(pred) - np.count_nonzero(mask)
                assert r['visible_true_positive_pixels'] == np.count_nonzero(pred & target)
                if arm == 'original':
                    baseline = old[key[0], 'expanded_union']
                    assert r['repair_pixel_sha256'] == baseline['repair_pixel_sha256']
                    for name in ('full', 'any', 'spot', 'line', 'normal_proxy', 'outside_support'):
                        assert all(expected[name][k] == baseline['regions'][name][k] for k in ('pixels', 'sse'))
        return 8

    count = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, n in enumerate(pool.map(process, p['groups']), 1):
            count += n
            if i % 36 == 0:
                print('Independently verified', count, '/1152 repairs', flush=True)
    # Reconstruct source sums without the diagnostic summarizer or slice helper.
    summary = ev.read(out / 'analysis.json')
    for arm, slices in summary.items():
        for subset, actual in slices.items():
            family, part = subset.split('_', 1)
            bucket = defaultdict(list)
            for r in saved:
                if r['arm'] != arm or (r['family'] == 'soft_pit') != (family == 'heldout'):
                    continue
                if part != 'mixed' and part not in (r['density'], r['layout']):
                    continue
                bucket[r['source_id']].append(r)
            sources = {}
            for sid in sorted(bucket):
                rr = bucket[sid]
                numbers = {}
                for name in regions:
                    pixels = sum(r['regions'][name]['pixels'] for r in rr)
                    sse = sum(r['regions'][name]['sse'] for r in rr)
                    numbers[name + '_mse'] = sse / (3 * pixels) if pixels else None
                numbers['selected_pixels_per_condition'] = sum(r['selected_pixels'] for r in rr) / len(rr)
                sources[sid] = numbers
            macro = {}
            for key in next(iter(sources.values())):
                values = [r[key] for r in sources.values() if r[key] is not None]
                macro[key] = math.fsum(values) / len(values) if values else None
            equal_tree(actual, {'logical_rows': sum(map(len, bucket.values())), 'sources': len(bucket),
                                'per_source': sources, 'macro': macro})
    effects = ev.read(out / 'attribution.json')
    for subset, effect in effects.items():
        for sid, row in effect['per_source'].items():
            for region, actual in row.items():
                a, b, c, d = [summary[arm][subset]['per_source'][sid][region + '_mse'] for arm in ev.ARMS]
                near, far, joint = a - b, a - c, a - d
                expected = {'near_marginal_reduction': near, 'far_marginal_reduction': far,
                    'joint_reduction': joint, 'interaction': near + far - joint,
                    'near_order_averaged': (near + joint - far) / 2,
                    'far_order_averaged': (far + joint - near) / 2}
                equal_tree(actual, expected)
                assert math.isclose(actual['near_order_averaged'] + actual['far_order_averaged'], joint, abs_tol=1e-10)
        for region, row in effect['macro'].items():
            for key, actual in row.items():
                values = [r[region][key] for r in effect['per_source'].values() if region in r]
                assert math.isclose(actual, math.fsum(values) / len(values), rel_tol=1e-12, abs_tol=1e-12)
    result = ev.read(out / 'interpretation.json')
    limits = p['decision_rules']
    a, b = [summary[arm]['matched_mixed']['macro'] for arm in ('original', 'remove_near')]
    contribution = effects['matched_mixed']['macro']['full']
    improving = sum(v['full']['near_marginal_reduction'] > 0 for v in effects['matched_mixed']['per_source'].values())
    expected_checks = {
        'near_full_gain': 1 - b['full_mse'] / a['full_mse'] >= limits['near_full_mse_reduction_min'],
        'near_improving_sources': improving >= limits['near_full_improving_sources_min'],
        'spot_preserved_or_improved': b['spot_mse'] / a['spot_mse'] - 1 <= limits['near_spot_mse_increase_max'],
        'near_dominant_order_averaged': contribution['joint_reduction'] > 0 and contribution['near_order_averaged'] / contribution['joint_reduction'] >= limits['near_attribution_share_of_positive_joint_min'],
        'heldout_direction_preserved': summary['remove_near']['heldout_mixed']['macro']['full_mse'] / summary['original']['heldout_mixed']['macro']['full_mse'] - 1 <= limits['heldout_near_full_mse_max_increase']}
    equal_tree(result['checks'], expected_checks)
    assert result['supports_local_constraint_investigation'] == all(expected_checks.values())
    assert result['near_full_improving_sources'] == improving
    equal_tree(result['matched_near_full_mse_reduction_fraction'], 1 - b['full_mse'] / a['full_mse'])
    equal_tree(result['matched_near_spot_mse_reduction_fraction'], 1 - b['spot_mse'] / a['spot_mse'])
    equal_tree(result['matched_full_attribution'], contribution)
    complete = ev.read(out / 'run_complete.json')
    assert complete['model_inference_calls'] == complete['training_updates'] == complete['downloads'] == 0
    assert complete['records_sha256'] == ev.sha(out / 'records.json')
    assert complete['logical_rows'] == count and complete['unique_mixed_inputs'] == len({r['input_pixel_sha256'] for r in saved}) == 216
    ev.frozen()
    ev.write(out / 'verification.json', {'status': 'passed', 'protocol_sha256': ev.sha(out / 'protocol.json'),
        'script_sha256': ev.sha(Path(__file__)), 'independent_geometry': 'scipy.ndimage.distance_transform_edt',
        'repair_rows_replayed': count, 'fixed_regions_per_row': 11, 'source_macro_slices': 40,
        'true_positive_and_missed_pixel_invariance': True, 'baseline_replay_matches': True,
        'integer_sse_partition_matches': True, 'factorial_attributions_verified': True,
        'decision_rules_verified': True, 'training_updates': 0, 'model_inference_calls': 0,
        'seconds': time.perf_counter() - start,
        'hashes': {n: ev.sha(out / n) for n in ('protocol.json', 'records.json', 'analysis.json', 'attribution.json', 'interpretation.json', 'run_complete.json')}})
    print('Independent verification passed.', flush=True)


if __name__ == '__main__':
    verify()
