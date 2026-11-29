"""Post-run descriptive audit; never performs detector inference or training."""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/evaluations/segformer_retention_feasibility_20261025'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_image(path, mode):
    with Image.open(path) as im:
        return np.array(im.convert(mode))


def run():
    cv2.setNumThreads(2)
    target = OUT / 'supplementary_analysis.json'
    assert not target.exists()
    protocol = read(OUT / 'protocol.json')
    records = read(OUT / 'records.json')
    analysis = read(OUT / 'analysis.json')
    old_files = read(OUT / 'read_file_manifest.json')
    parent_path = ROOT / 'artifacts/evaluations/segformer_geometry_matched_rendering_20261025/protocol.json'
    parent = read(parent_path)
    assert sha(parent_path) == protocol['parent_protocol_sha256']
    assert sha(ROOT / 'scripts/diagnostics/diagnose_renderer_retention.py') == protocol['script_sha256']
    scripts_checked = {}
    for path, expected in parent['scripts'].items():
        assert sha(path) == expected, path
        scripts_checked[path] = expected
    rows = [r for r in records if not r['control']]
    assert len(rows) == 144 and len({r['source_id'] for r in rows}) == 12
    common = {}
    for arm in protocol['arms']:
        c = {k: sum(r['arms'][arm]['fixed039_counts'][k] for r in rows) for k in ('tp', 'fp', 'fn', 'tn')}
        src = []
        for sid in protocol['sources']:
            cells = [r['arms'][arm]['fixed039_counts'] for r in rows if r['source_id'] == sid]
            tp = sum(x['tp'] for x in cells)
            src.append(tp / sum(x['tp'] + x['fn'] for x in cells))
        common[arm] = {'counts': c, 'source_macro_recall': float(np.mean(src)),
                       'pixel_precision': c['tp'] / (c['tp'] + c['fp']),
                       'base_control_selected_pixels': sum(r['arms'][arm]['fixed039_counts']['fp'] for r in records if r['control'])}
    # Finite differences independent of the diagnostic's recorded score arithmetic.
    z = np.array([-8., -2., 0., 2., 8.])
    t = np.array([.001, .2, .8, .4, .99])
    p = 1 / (1 + np.exp(-z))
    eps = 1e-5
    def bce(logit, truth):
        return np.logaddexp(0., logit) - truth * logit
    soft_diff = (bce(z + eps, t) - bce(z - eps, t)) / (2 * eps)
    zero_diff = (bce(z + eps, 0.) - bce(z - eps, 0.)) / (2 * eps)
    soft_error = float(np.max(np.abs(soft_diff - (p - t))))
    zero_error = float(np.max(np.abs(zero_diff - p)))
    assert max(soft_error, zero_error) < 1e-8
    # Negative-pixel Dice derivative, with all other outputs held fixed.
    target_y = np.array([0., 1., 0., 1., 0.])
    def dice(logit):
        pred = 1 / (1 + np.exp(-logit))
        return 1 - (2 * (pred * target_y).sum() + 1) / (pred.sum() + target_y.sum() + 1)
    negative_dice_derivatives = []
    for index in np.flatnonzero(target_y == 0):
        plus = z.copy(); minus = z.copy()
        plus[index] += eps; minus[index] -= eps
        derivative = (dice(plus) - dice(minus)) / (2 * eps)
        assert derivative > 0
        negative_dice_derivatives.append(float(derivative))
    # Independently check that every region contribution reconstructs whole MSE.
    max_decomposition_error = 0.
    for row in records:
        for cell in [row['input_repair']] + [x['repair'] for x in row['arms'].values()] + [row[k]['repair'] for k in ('swap_teacher_outside', 'remove_extra_outside')]:
            error = abs(sum(v for k, v in cell.items() if k.endswith('_whole_contribution')) - cell['whole_mse'])
            max_decomposition_error = max(max_decomposition_error, error)
    assert max_decomposition_error < 1e-10
    # Distances are a post-hoc description, not coefficient or threshold selection.
    bins = [('within2', 0., 2.), ('over2_to8', 2., 8.), ('over8', 8., float('inf'))]
    distance = {ref: {name: {'pixels': 0, 'error_sum': 0.} for name, _, _ in bins} for ref in ('frozen', 'control')}
    distance_rows = []
    cases = {r['id']: r for r in parent['evaluation']['development']}
    sources = {r['source_id']: r for r in read(ROOT / 'artifacts/evaluations/segformer_original_pixel_crops_20261024/sources.json')['rows']}
    read_hashes = {}
    def checked(path):
        path = Path(path)
        key = str(path)
        expected = old_files[key]
        assert sha(path) == expected
        read_hashes[key] = expected
        return path
    for row in rows:
        case = cases[row['id']]
        truth = load_image(checked(case['files']['truth']['path']), 'L') > 0
        invisible = load_image(checked(case['files']['ignore']['path']), 'L') > 0
        native = load_image(checked(sources[row['source_id']]['ignore_path']), 'L') > 0
        support = truth | invisible
        outside = ~(support | native)
        dist = cv2.distanceTransform((~support).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        masks = {}
        for arm, folder in protocol['arms'].items():
            with np.load(checked(Path(folder) / 'development/scores' / (row['id'] + '.npz')), allow_pickle=False) as data:
                masks[arm] = data['score'] >= protocol['thresholds'][arm]
        image = load_image(checked(case['files']['input']['path']), 'RGB')
        base = load_image(checked(sources[row['source_id']]['clean_path']), 'RGB')
        mask = masks['matched']
        repaired = cv2.inpaint(image, mask.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA) if mask.any() else image.copy()
        repaired[~mask] = image[~mask]
        err = np.square(repaired.astype(np.float64) - base).mean(2)
        saved = {'id': row['id'], 'source_id': row['source_id'], 'comparisons': {}}
        for ref in distance:
            extra = outside & masks['matched'] & ~masks[ref]
            assert int(extra.sum()) == row['comparisons'][ref]['new_by_region']['outside']
            local = {}
            for name, lo, hi in bins:
                region = extra & (dist > lo) & (dist <= hi)
                item = {'pixels': int(region.sum()), 'error_sum': float(err[region].sum())}
                local[name] = item
                distance[ref][name]['pixels'] += item['pixels']
                distance[ref][name]['error_sum'] += item['error_sum']
            assert sum(v['pixels'] for v in local.values()) == int(extra.sum())
            # A reference mask never edits these extra pixels, whose input equals base.
            exact = sum(v['error_sum'] for v in local.values()) / (512 * 512)
            expected = row['comparisons'][ref]['outside_error_difference_contributions']['new_selected']
            assert abs(exact - expected) < 1e-10
            saved['comparisons'][ref] = local
        distance_rows.append(saved)
    for ref in distance:
        count = sum(v['pixels'] for v in distance[ref].values())
        total_error = sum(v['error_sum'] for v in distance[ref].values())
        for item in distance[ref].values():
            item['pixel_share'] = item['pixels'] / count
            item['error_share'] = item['error_sum'] / total_error
            item['mean_whole_mse_contribution'] = item['error_sum'] / (144 * 512 * 512)
    input_mse = float(np.mean([r['input_repair']['whole_mse'] for r in rows]))
    outcomes = {}
    for arm in protocol['arms']:
        outcomes[arm] = {'worse_than_input_cases': sum(r['arms'][arm]['repair']['whole_mse'] > r['input_repair']['whole_mse'] for r in rows)}
    m = analysis['damaged']['matched']; c = analysis['damaged']['control']; f = analysis['damaged']['frozen']
    derived = {
        'matched_vs_control_recall_pp': 100 * (m['source_macro_recall'] - c['source_macro_recall']),
        'matched_vs_control_whole_mse_percent': 100 * (m['repair']['whole_mse'] / c['repair']['whole_mse'] - 1),
        'matched_vs_control_outside_mse_percent': 100 * (m['repair']['outside_mse'] / c['repair']['outside_mse'] - 1),
        'remove_extra_vs_matched_whole_mse_percent': 100 * (analysis['remove_extra_outside']['whole_mse'] / m['repair']['whole_mse'] - 1),
        'remove_extra_vs_matched_outside_mse_percent': 100 * (analysis['remove_extra_outside']['outside_mse'] / m['repair']['outside_mse'] - 1),
        'swap_vs_matched_whole_mse_percent': 100 * (analysis['swap_teacher_outside']['whole_mse'] / m['repair']['whole_mse'] - 1),
        'teacher_soft_target_opposing_pixel_percent': 100 * analysis['gradient']['soft_target_opposes_zero_bce_pixels'] / analysis['gradient']['outside_pixels'],
        'teacher_soft_target_upward_gradient_L1_share_percent': 100 * analysis['gradient']['teacher_bce_upward_L1'] / analysis['gradient']['teacher_bce_gradient_L1'],
        'matched_extra_outside_injection_only_percent_vs_control': 100 * analysis['compared_to_control']['outside_extra_only_on_injected'] / analysis['compared_to_control']['new_by_region']['outside'],
    }
    result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'verified',
              'scope': 'descriptive supplement after initial result; no inference, training or threshold selection',
              'parent_analysis_sha256': sha(OUT / 'analysis.json'), 'script_sha256': sha(__file__),
              'checked_parent_script_hashes': scripts_checked,
              'common039_detection': common, 'input_whole_mse': input_mse, 'repair_outcomes': outcomes,
              'derived': derived, 'posthoc_distance_to_synthetic_support': distance,
              'distance_scope': 'Euclidean pixel-center distance; bins (0,2], (2,8], (8,infinity); descriptive, not an effect of an implemented constraint',
              'independent_numeric_checks': {'soft_bce_max_abs_error': soft_error, 'negative_bce_max_abs_error': zero_error,
                                             'negative_dice_derivatives': negative_dice_derivatives, 'mse_region_max_abs_error': max_decomposition_error},
              'read_file_count': len(read_hashes), 'additional_telea_case_calls': len(rows)}
    for name, obj in [('supplementary_analysis.json', result), ('posthoc_distance_records.json', distance_rows), ('supplement_read_manifest.json', read_hashes)]:
        (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('common039_detection', 'input_whole_mse', 'repair_outcomes', 'derived', 'posthoc_distance_to_synthetic_support', 'independent_numeric_checks')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    run()
