"""Independent integer metrics, CPU detector parity and functional A replay."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
OUT = ROOT/'artifacts/evaluations/segformer_a_pipeline_check_20261027'


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(p, mask=False):
    import numpy as np
    from PIL import Image
    with Image.open(p) as im:
        a = np.asarray(im.convert('L' if mask else 'RGB'))
    if mask:
        assert set(np.unique(a)) <= {0, 255}
    return a


def close(a, b):
    import math
    if a is None or b is None:
        assert a is None and b is None
    else:
        assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-9), (a, b)


def main():
    import numpy as np
    import cv2
    import torch
    from scripts.evaluation.verify_telea_residual_pilot import independent_head_forward
    from photo_revival.native_zoo_detection import NativeZooScratchDetector
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    p, analysis, decision = [read(OUT/f) for f in ('protocol.json', 'analysis.json', 'decision.json')]
    assert digest(OUT/'protocol.json') == (OUT/'protocol.sha256').read_text().strip()
    for path, expected in {**p['files_sha256'], **p['input_files_sha256']}.items():
        assert digest(ROOT/path) == expected, path
    state = torch.load(ROOT/p['head']['path'], weights_only=True, map_location='cpu')['model_state']
    detector = NativeZooScratchDetector(ROOT/p['detector_config']['path'], 'cpu')
    definitions = {r['id']: r for r in p['cases']}
    scored = {r['id']: r for r in read(OUT/'evaluation_records.json')}
    predictions = read(OUT/'prediction_records.json')
    assert len(predictions) == len(definitions) == len(scored) == 48
    aggregate = defaultdict(list)
    detection_counts = {'detection_support': np.zeros(3, np.int64), 'detection_visible_ge3': np.zeros(3, np.int64)}
    cpu_parity, head_replays, real_tiles = [], 0, 0

    def forward(x, t, mask):
        tensor = torch.zeros((1, 14, *mask.shape), dtype=torch.float32)
        tensor[0, :3] = torch.tensor(x.transpose(2, 0, 1).copy(), dtype=torch.float32)/127.5-1
        tensor[0, 3:6] = torch.tensor(t.transpose(2, 0, 1).copy(), dtype=torch.float32)/127.5-1
        tensor[0, 6] = torch.tensor(mask != 0, dtype=torch.float32)
        with torch.inference_mode():
            y, delta = independent_head_forward(tensor, state, return_delta=True)
        assert torch.isfinite(y).all() and delta.abs().max() <= 64/255+1e-7
        return np.clip(np.rint(y[0].permute(1, 2, 0).numpy()*255), 0, 255).astype(np.uint8)

    for i, r in enumerate(predictions):
        row, evaluation = definitions[r['id']], scored[r['id']]
        for a in r['outputs'].values():
            assert digest(ROOT/a['path']) == a['sha256']
        x, c = load(ROOT/row['input']['path']), load(ROOT/row['clean']['path'])
        mask = load(ROOT/r['outputs']['mask']['path'], True)
        selected = mask > 0
        truth = load(ROOT/row['truth']['path'], True)>0 if row['truth'] else np.zeros((512, 512), bool)
        visible = abs(x.astype(np.int32)-c).max(axis=2) >= 3
        t, a = load(ROOT/r['outputs']['telea']['path']), load(ROOT/r['outputs']['A']['path'])
        assert np.array_equal(t, cv2.inpaint(x, mask, 3, cv2.INPAINT_TELEA))
        expected = x.copy()
        if selected.any():
            expected[selected] = forward(x, t, mask)[selected]
            head_replays += 1
        assert np.array_equal(a, expected), r['id']
        if i in (0, 1, 2):
            cpu_mask = detector.detect(x)
            assert np.array_equal(mask, cpu_mask), 'CPU/GPU threshold mask mismatch'
            cpu_parity.append(r['id'])
        padded = np.pad(truth, 1, constant_values=False)
        eroded = np.ones(truth.shape, bool)
        for dy in range(3):
            for dx in range(3):
                eroded &= padded[dy:dy+512, dx:dx+512]
        boundary = truth & ~eroded
        for method, y in [('input', x), ('telea', t), ('A', a)]:
            assert not np.any(y[~selected] != x[~selected])
            delta = y.astype(np.int64)-c
            square = delta*delta
            truth_n = int(truth.sum())*3
            m = {'full_mse': int(square.sum())/square.size,
                 'masked_mse': int(square[truth].sum())/truth_n if truth_n else None,
                 'boundary_mae': int(abs(delta[boundary]).sum())/(int(boundary.sum())*3) if boundary.any() else None,
                 'uninjected_mse': int(square[~truth].sum())/(int((~truth).sum())*3),
                 'missed_damage_contribution': int(square[truth & ~selected].sum())/truth_n if truth_n else None,
                 'detected_damage_contribution': int(square[truth & selected].sum())/truth_n if truth_n else None,
                 'outside_predicted_changed_pixels': 0}
            for key, value in m.items():
                close(value, evaluation['metrics'][method][key])
                if not row['control']:
                    aggregate[(row['source_id'], method, key)].append(value)
            if row['control']:
                aggregate[('control', method, 'full_mse')].append(m['full_mse'])
        for definition, target in [('detection_support', truth), ('detection_visible_ge3', visible)]:
            count = [int((target & selected).sum()), int((~target & selected).sum()), int((target & ~selected).sum())]
            for k, value in zip(('tp', 'fp', 'fn'), count):
                assert value == evaluation[definition][k]
            if not row['control']:
                detection_counts[definition] += count
        if (i+1) % 12 == 0:
            print('Verified synthetic/control', i+1, '/48', flush=True)
    computed = {}
    for s, by_method in analysis['by_source'].items():
        computed[s] = {}
        for method, metrics in by_method.items():
            computed[s][method] = {}
            for key, value in metrics.items():
                vals = aggregate[(s, method, key)]
                assert len(vals) == 3
                mean = sum(vals)/3
                close(mean, value)
                computed[s][method][key] = mean
    for method in ('input', 'telea', 'A'):
        for key, val in analysis['means'][method].items():
            close(sum(computed[s][method][key] for s in computed)/12, val)
        close(sum(aggregate[('control', method, 'full_mse')])/12, analysis['control_mse'][method])
    for definition, count in detection_counts.items():
        for key, value in zip(('tp', 'fp', 'fn'), count):
            assert int(value) == analysis['detection'][definition][key]
    m, g = analysis['means'], p['gates']
    effect = 1-m['A']['masked_mse']/m['telea']['masked_mse']
    wins = sum(v['A']['masked_mse'] < v['telea']['masked_mse'] for v in computed.values())
    close(effect, decision['masked_mse_reduction_fraction'])
    assert wins == decision['improving_sources']
    checks = {'masked_mse_reduction': effect >= g['primary_masked_mse_reduction'], 'source_wins': wins >= g['minimum_source_wins'],
              'full_mse_vs_telea': m['A']['full_mse']<=m['telea']['full_mse'], 'full_mse_vs_input': m['A']['full_mse']<=m['input']['full_mse'],
              'boundary': m['A']['boundary_mae']<=m['telea']['boundary_mae'],
              'uninjected': m['A']['uninjected_mse']<=m['telea']['uninjected_mse']*(1+g['uninjected_mse_max_relative_increase']),
              'control': analysis['control_mse']['A']-analysis['control_mse']['telea']<=g['control_mse_max_absolute_increase'],
              'outside_predicted': True}
    for level in ('light', 'medium', 'heavy'):
        rows = [r for r in scored.values() if r['level']==level]
        assert len(rows)==12
        for method in ('input', 'telea', 'A'):
            for key, value in analysis['by_level'][level][method].items():
                close(sum(r['metrics'][method][key] for r in rows)/12, value)
        checks['severity_'+level] = sum(r['metrics']['A']['masked_mse'] for r in rows)<=sum(r['metrics']['telea']['masked_mse'] for r in rows)
    assert checks == decision['checks'] and all(checks.values()) == decision['all_gates_passed']
    for r in read(OUT/'real_records.json'):
        for item in r['assets'].values():
            assert digest(ROOT/item['path']) == item['sha256']
        x, t, mask, a = [load(ROOT/r['assets'][k]['path'], k=='mask') for k in ('input', 'telea', 'mask', 'A')]
        assert np.array_equal(cv2.inpaint(x, mask, 3, cv2.INPAINT_TELEA), t)
        # Fresh CPU prediction verifies the earlier GPU cache's identity and geometry.
        assert np.array_equal(detector.detect(x), mask), 'Cached real detector differs'
        cpu_parity.append(r['id'])
        h, w = mask.shape
        padding = ((64, ((h+383)//384)*384-h+64), (64, ((w+383)//384)*384-w+64))
        px, pt, pm = np.pad(x, (*padding, (0, 0)), mode='reflect'), np.pad(t, (*padding, (0, 0)), mode='reflect'), np.pad(mask, padding, mode='reflect')
        expected = x.copy()
        for y in range(0, h, 384):
            for xx in range(0, w, 384):
                rh, rw = min(384, h-y), min(384, w-xx)
                selected = mask[y:y+rh, xx:xx+rw]>0
                if not selected.any():
                    continue
                region = np.s_[y:y+512, xx:xx+512]
                patch = forward(px[region], pt[region], pm[region])[64:64+rh, 64:64+rw]
                expected[y:y+rh, xx:xx+rw][selected] = patch[selected]
                real_tiles += 1
        assert np.array_equal(expected, a), r['id']
        assert not np.any(a[mask==0] != x[mask==0])
        assert abs(a.astype(int)-t.astype(int)).max() <= 64
        print('Verified real', r['id'], flush=True)
    result = {'status': 'passed', 'synthetic_and_control_cases': 48, 'repair_pixel_replays': 48,
              'independent_functional_A_forwards': head_replays, 'independent_real_A_tiles': real_tiles,
              'cpu_detector_masks_equal_gpu_or_cache': cpu_parity, 'independent_integer_metrics': True,
              'source_macro_means_and_frozen_gates_recomputed': True, 'all_frozen_input_hashes_verified': True,
              'seconds': time.perf_counter()-started,
              'protocol_sha256': digest(OUT/'protocol.json'), 'evaluation_sha256': digest(OUT/'evaluation_records.json'),
              'decision_sha256': digest(OUT/'decision.json'), 'analysis_sha256': digest(OUT/'analysis.json')}
    with (OUT/'verification.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
