"""Independent integer scoring, SciPy routing, paired regions, and GPU replay."""
import math
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.evaluation import evaluate_mixed_damage as exp
from scripts.evaluation.verify_damage_type_routing import independent_route

OUT = exp.OUT
read, write, sha, image, digest = exp.read, exp.write, exp.sha, exp.image, exp.digest


def close(a, b):
    if a is None or b is None:
        assert a is b, (a, b)
    else:
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), (a, b)


def frac(a, b):
    return a / b if b else None


def average(v):
    vals = [x for x in v if x is not None]
    return sum(vals) / len(vals) if vals else None


def verify():
    import cv2
    import numpy as np
    import torch
    from photo_revival import detector_zoo_models as models

    p = exp.frozen()
    assert not (OUT / 'verification.json').exists()
    records = read(ROOT / p['manifest'])
    data_index = {r['id']: r for r in records}
    rows = read(OUT / 'evaluation_records.json')
    pairs = read(OUT / 'paired_records.json')
    result_index = {(r['id'], r['arm']): r for r in rows}
    pair_index = {(r['id'], r['arm'], r['damage_class'], r['region']): r for r in pairs}
    assert len(rows) == len(result_index) == 1600
    assert len(pairs) == len(pair_index) == 2560
    assets = exp.mask_index()
    assert len(assets) == 480
    cached = {}
    for key, a in assets.items():
        assert sha(ROOT / a['mask_path']) == a['mask_sha256']
        mask = image(ROOT / a['mask_path'], True)
        assert np.isin(mask, [0, 255]).all() and digest(mask) == a['mask_pixel_sha256']
        assert int((mask > 0).sum()) == a['selected_pixels']
        cached[key] = mask > 0

    def masks(row):
        l = cached['line', row['input_pixel_sha256']]
        s = cached['spot', row['input_pixel_sha256']]
        routed = independent_route(l, s, p['rule'])
        assert not np.any(l & ~routed) and not np.any(routed & ~(l | s))
        return {'line': l, 'spot': s, 'union': l | s, 'routed': routed}

    n_pairs = 0
    for i, r in enumerate(records, 1):
        x, clean, m = exp.data.load_case(r)
        predictions = masks(r)
        targets = {'full': np.ones((512, 512), bool), 'any': m['any_visible'],
            'line': m['line_visible'], 'spot': m['spot_visible'], 'overlap': m['line_visible'] & m['spot_visible'],
            'line_exclusive': m['line_visible'] & ~m['spot_visible'], 'spot_exclusive': m['spot_visible'] & ~m['line_visible'],
            'normal_proxy': ~(m['line_support'] | m['spot_support'] | m['native_uncertainty']),
            'outside_support': ~(m['line_support'] | m['spot_support'])}
        for arm, pred in predictions.items():
            actual = result_index[r['id'], arm]
            mask = pred.astype('uint8') * 255
            restored = cv2.inpaint(x, mask, 3, cv2.INPAINT_TELEA)
            assert np.array_equal(restored[~pred], x[~pred])
            assert digest(mask) == actual['mask_pixel_sha256'] and digest(restored) == actual['repair_pixel_sha256']
            code = 2 * pred.astype('uint8') + m['any_visible'].astype('uint8')
            counts = np.bincount(code[~m['ignore_any']], minlength=4)
            assert dict(zip(('tn', 'fn', 'fp', 'tp'), map(int, counts))) == actual['counts']
            err = np.square(restored.astype('int32') - clean.astype('int32')).sum(axis=2, dtype='int64')
            inp = np.square(x.astype('int32') - clean.astype('int32')).sum(axis=2, dtype='int64')
            for name, region in targets.items():
                expected = {'pixels': int(np.count_nonzero(region)), 'selected': int(np.count_nonzero(pred[region])),
                    'sse': int(np.sum(err[region])), 'input_sse': int(np.sum(inp[region]))}
                assert expected == actual['regions'][name], (r['id'], arm, name)
        if r['condition'] in exp.MIXED:
            for cls, other in [('line', 'spot'), ('spot', 'line')]:
                single = data_index[r['group_id'] + '__' + cls + '_only']
                sx, _, sm = exp.data.load_case(single)
                single_preds = masks(single)
                common = m[cls + '_visible'] & sm[cls + '_visible']
                unchanged = common & ~m[other + '_support']
                assert np.array_equal(x[unchanged], sx[unchanged])
                for arm in exp.ARMS:
                    for name, region in [('common_visible', common), ('unchanged_visible', unchanged)]:
                        actual = pair_index[r['id'], arm, cls, name]
                        before, after = single_preds[arm][region], predictions[arm][region]
                        values = {'pixels': int(region.sum()), 'single_hits': int(before.sum()), 'mixed_hits': int(after.sum()),
                            'lost_hits': int(np.count_nonzero(before & ~after)), 'gained_hits': int(np.count_nonzero(after & ~before))}
                        assert all(actual[k] == v for k, v in values.items())
                        n_pairs += 1
        if i % 100 == 0:
            print('Verified metrics', i, '/400', flush=True)

    summaries = read(OUT / 'analysis.json')
    for role, arms in summaries.items():
        for arm, slices in arms.items():
            for subset, reported in slices.items():
                rr = []
                for r in rows:
                    if r['role'] != role or r['arm'] != arm:
                        continue
                    match = r['condition'] == subset if subset in exp.data.KINDS else r['condition'] in exp.MIXED and (subset == 'mixed' or subset == f'mixed_{r["density"]}_{r["layout"]}')
                    if match:
                        rr.append(r)
                assert len(rr) == reported['logical_rows'] and len({r['source_id'] for r in rr}) == reported['sources']
                for sid, value in reported['per_source'].items():
                    sr = [r for r in rr if r['source_id'] == sid]
                    tp, fp, fn = [sum(r['counts'][k] for r in sr) for k in ('tp', 'fp', 'fn')]
                    close(frac(tp, tp + fp), value['precision'])
                    close(frac(tp, tp + fn), value['recall'])
                    for region in exp.REGIONS:
                        den = sum(r['regions'][region]['pixels'] for r in sr)
                        for suffix, key, multiplier in [('selection', 'selected', 1), ('mse', 'sse', 3), ('input_mse', 'input_sse', 3)]:
                            close(frac(sum(r['regions'][region][key] for r in sr), den * multiplier), value[region + '_' + suffix])
                for key, value in reported['macro'].items():
                    close(average(v[key] for v in reported['per_source'].values()), value)
    paired_summary = read(OUT / 'paired_analysis.json')
    for role, arms in paired_summary.items():
        for arm, slices in arms.items():
            for key, reported in slices.items():
                cls, rest = key.split('_', 1)
                region, layout = rest.rsplit('_', 1)
                rr = [r for r in pairs if r['role'] == role and r['arm'] == arm and r['damage_class'] == cls and r['region'] == region and (layout == 'all' or r['layout'] == layout)]
                for sid, value in reported['per_source'].items():
                    sr = [r for r in rr if r['source_id'] == sid]
                    den = sum(r['pixels'] for r in sr)
                    for name in ('single_hits', 'mixed_hits', 'lost_hits', 'gained_hits'):
                        close(frac(sum(r[name] for r in sr), den), value[name])
                    close(value['mixed_hits'] - value['single_hits'], value['delta'])
                for name, value in reported['macro'].items():
                    close(average(v[name] for v in reported['per_source'].values()), value)
    d = read(OUT / 'decision.json')
    base = summaries['development']['line']['mixed']['macro']
    g = p['gates']
    for arm in ('union', 'routed'):
        a = summaries['development'][arm]['mixed']['macro']
        checks = [a['spot_selection'] - base['spot_selection'] >= g['point_recall_gain_vs_line_min'],
            base['line_selection'] - a['line_selection'] <= g['line_recall_loss_vs_line_max'],
            a['precision'] >= g['binary_precision_min'], a['normal_proxy_selection'] <= g['normal_proxy_fpr_max'],
            a['any_mse'] <= base['any_mse'] * (1 - g['visible_mse_reduction_vs_line_min']),
            a['full_mse'] <= base['full_mse'] * (1 + g['full_mse_increase_vs_line_max']),
            a['outside_support_mse'] <= base['outside_support_mse'] * (1 + g['outside_support_mse_increase_vs_line_max']) + g['outside_support_absolute_slack']]
        assert list(d['arms'][arm]['checks'].values()) == checks
        assert d['arms'][arm]['all_gates_passed'] == all(checks)

    exp.configure()
    forwards = 0
    for arm, cfg in p['experts'].items():
        model = exp.load_model(cfg)
        for rid in p['verification_input_ids']:
            r = data_index[rid]
            x = exp.data.load_case(r, with_labels=False)
            with torch.inference_mode():
                result = model(models.tensor(x, 'cuda')).sigmoid()[0, 0].cpu().numpy()
            assert np.isfinite(result).all()
            assert np.array_equal(result >= .39, cached[arm, r['input_pixel_sha256']])
            forwards += 1
        del model
        torch.cuda.empty_cache()
    exp.frozen()
    write(OUT / 'verification.json', {'status': 'passed', 'binary_mask_files': 480,
        'independent_integer_metrics_and_Telea_records': len(rows), 'independent_SciPy_routing': True,
        'paired_regions_verified': n_pairs, 'source_macro_and_all_gates_verified': True,
        'new_model_replay_calls': forwards, 'outside_mask_unchanged': True,
        'hashes': {name: sha(OUT / name) for name in ('protocol.json', 'predictions.json', 'evaluation_records.json',
            'paired_records.json', 'analysis.json', 'paired_analysis.json', 'decision.json')},
        'verification_code_sha256': sha(Path(__file__))})
    print('PASS:480binary masks,1600repair/metric rows,2560paired regions,20model replays.', flush=True)


if __name__ == '__main__':
    verify()
