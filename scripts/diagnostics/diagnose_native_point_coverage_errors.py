"""Post-hoc localization of existing masks' false edits; no model calls or tuning."""
from pathlib import Path
from collections import defaultdict
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.evaluation import evaluate_native_point_coverage as ev


def main():
    import cv2
    import numpy as np
    from scipy.ndimage import distance_transform_edt
    p = ev.exp.frozen()
    assets = {(a['arm'], a['input_pixel_sha256']): a for a in ev.read(ev.OUT / 'predictions.json')}
    groups = [g for g in p['evaluation_groups'] if g['family'] in ev.data.TRAIN_FAMILIES]
    pooled = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    rows = []
    distance_checks = 0
    for i, g in enumerate(groups, 1):
        _, packed, _, _, _ = ev.data.render_group(g)
        for kind in ('line_then_spot', 'spot_then_line'):
            m = ev.data.old.unpack(packed[kind])
            support = m['line_support'] | m['spot_support']
            distance = distance_transform_edt(~support)
            cvdistance = cv2.distanceTransform((~support).astype('uint8'), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            assert all(np.array_equal(distance <= limit, cvdistance <= limit) for limit in (3, 8))
            distance_checks += 1
            regions = {'within3': m['normal_proxy'] & (distance <= 3),
                'over3_to8': m['normal_proxy'] & (distance > 3) & (distance <= 8),
                'beyond8': m['normal_proxy'] & (distance > 8)}
            assert np.array_equal(np.logical_or.reduce(list(regions.values())), m['normal_proxy'])
            descriptor = {'input_pixel_sha256': g['input_hashes'][kind]}
            for arm, pred in ev.masks(descriptor, assets).items():
                if arm not in ('line', 'control_union', 'expanded_union'):
                    continue
                row = {'group_id': g['id'], 'condition': kind, 'source_id': g['source_id'],
                    'density': g['density'], 'layout': g['layout'], 'arm': arm,
                    'bands': {key: {'pixels': int(region.sum()), 'selected': int(((pred > 0) & region).sum())} for key, region in regions.items()}}
                rows.append(row)
                for subset in ('all', g['density']):
                    target = pooled[arm + '/' + subset][g['source_id']]
                    for key, value in row['bands'].items():
                        target[key + '_pixels'] += value['pixels']
                        target[key + '_selected'] += value['selected']
        if i % 24 == 0:
            print('Localized errors', i, '/', len(groups), 'groups', flush=True)
    summary = {}
    for key, sources in pooled.items():
        per_source = {}
        for sid, values in sources.items():
            total = sum(values[name + '_selected'] for name in ('within3', 'over3_to8', 'beyond8'))
            per_source[sid] = {name: {'false_selection_rate': values[name + '_selected'] / values[name + '_pixels'] if values[name + '_pixels'] else None,
                'share_of_false_selected_pixels': values[name + '_selected'] / total if total else None,
                'selected': values[name + '_selected'], 'pixels': values[name + '_pixels']}
                for name in ('within3', 'over3_to8', 'beyond8')}
        macro = {}
        for name in ('within3', 'over3_to8', 'beyond8'):
            macro[name] = {}
            for metric in ('false_selection_rate', 'share_of_false_selected_pixels'):
                values = [v[name][metric] for v in per_source.values() if v[name][metric] is not None]
                macro[name][metric] = sum(values) / len(values) if values else None
        summary[key] = {'per_source': per_source, 'macro': macro}
    ev.write(ev.OUT / 'error_localization_records.json', rows)
    ev.write(ev.OUT / 'error_localization.json', {'status': 'completed_verified_posthoc_diagnostic',
        'scope': '96matched-family groups/192mixed conditions,12historical development sources; existing binary masks only.',
        'motivation': 'Expanded training nearly eliminates no-injection control response, yet mixed scenes retain large outside-support costs. Localize those errors before proposing more data or training.',
        'distance': 'Euclidean distance to either injected support, restricted to normal_proxy;<=3,>3to8,>8pixels.',
        'distance_bins_independently_checked_scipy_vs_opencv': distance_checks,
        'not_allowed_use': 'No morphology thresholds, mask erosion, test-GT routing or model updates are selected here.',
        'limits': 'Posthoc bands diagnose this procedural dataset only; native background uncertainty remains. Distance proximity is descriptive, not proof of a causal mechanism.',
        'model_inference_calls': 0, 'training_updates': 0, 'summary': summary,
        'references': {ev.rel(path): ev.sha(path) for path in (Path(__file__), ev.OUT / 'protocol.json', ev.OUT / 'predictions.json', ev.OUT / 'evaluation_records.json', ev.OUT / 'error_localization_records.json')}})
    print('Expanded error-location shares:', summary['expanded_union/all']['macro'], flush=True)


if __name__ == '__main__':
    main()
