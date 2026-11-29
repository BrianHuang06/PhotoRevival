"""Frozen, no-training SegFormer -> identical mask -> Telea / residual-A check."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
OUT = ROOT / 'artifacts/evaluations/segformer_a_pipeline_check_20261027'
OLD = ROOT / 'artifacts/evaluations/telea_residual_pilot_20261018'
DET = ROOT / 'artifacts/evaluations/segformer_original_pixel_crops_20261024'
CONFIG = DET / 'original512_research_detector.json'
HEAD = ROOT / 'models/checkpoints/telea_residual_pilot_20261018/A/final/head.pt'
LEVELS = ('light', 'medium', 'heavy')
METHODS = ('input', 'telea', 'A')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def stamp():
    return datetime.now(timezone.utc).isoformat()


def image(path, mask=False):
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        a = np.array(im.convert('L' if mask else 'RGB'))
    if mask:
        assert np.isin(a, [0, 255]).all(), str(path)
    return a


def asset(path):
    return {'path': rel(path), 'sha256': sha(path)}


def budget(plan):
    used = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    assert used <= plan['resources']['max_new_bytes'], 'Storage cap exceeded'
    assert shutil.disk_usage(ROOT).free >= plan['resources']['minimum_free_bytes']
    return used


def freeze():
    import numpy as np
    from scripts.diagnostics.experiment_preflight import check
    assert not OUT.exists(), 'Fresh output directory required'
    parent = read(OLD / 'protocol.json')
    config = read(CONFIG)
    checkpoint = read(ROOT / 'artifacts/evaluations/telea_residual_a_confirmation_20261019/protocol.json')['checkpoint']
    assert sha(HEAD) == checkpoint['sha256']
    assert sha(config['checkpoint']) == config['checkpoint_sha256']
    samples = sorted([r for r in parent['samples'] if r['group'] == 'dev'],
                     key=lambda r: (r['source_id'], LEVELS.index(r['level'])))
    assert len(samples) == 36 and len({r['source_id'] for r in samples}) == 12
    frozen_roles = read(ROOT / 'artifacts/evaluations/segformer_geometry_matched_rendering_20261025/protocol.json')
    sources = {k: sorted({r['source_id'] for r in rows}) for k, rows in (
        ('train', frozen_roles['train']), ('selection', frozen_roles['evaluation']['development']),
        ('regression', frozen_roles['evaluation']['confirmation']))}
    assert {r['source_id'] for r in samples} == set(sources['selection'])
    head_train = {r['source_id'] for r in parent['samples'] if r['group'] == 'train'}
    assert not head_train.intersection(sources['selection'])
    assert head_train <= set(sources['train'])
    inputs, cases, audits = {}, [], []
    for r in samples:
        for role in ('clean', 'degraded', 'mask'):
            path = ROOT / r[role + '_path']
            assert sha(path) == r[role + '_sha256'], str(path)
            inputs[rel(path)] = sha(path)
        x, c, m = image(ROOT/r['degraded_path']), image(ROOT/r['clean_path']), image(ROOT/r['mask_path'], True)
        assert x.shape == c.shape == (512, 512, 3) and m.shape == (512, 512)
        changed = np.any(x != c, axis=2)
        assert not np.any(changed & (m == 0)), 'Damage outside stored support'
        audits.append({'id': r['id'], 'support_pixels': int((m > 0).sum()), 'changed_pixels': int(changed.sum()),
                       'visible_ge3_pixels': int((np.max(abs(x.astype(int)-c.astype(int)), axis=2) >= 3).sum())})
        cases.append({'id': r['id'], 'source_id': r['source_id'], 'level': r['level'], 'control': False,
                      'input': asset(ROOT/r['degraded_path']), 'clean': asset(ROOT/r['clean_path']),
                      'truth': asset(ROOT/r['mask_path'])})
    for r in samples[::3]:
        cases.append({'id': r['source_id']+'_control', 'source_id': r['source_id'], 'level': 'control',
                      'control': True, 'input': asset(ROOT/r['clean_path']), 'clean': asset(ROOT/r['clean_path']), 'truth': None})
    real = []
    for r in read(DET/'real_review/records.json'):
        if r['id'] not in ('damaged_obvious_000759', 'damaged_obvious_000803', 'damaged_obvious_000197'):
            continue
        meta = r['methods']['original512']
        assert meta['metadata']['checkpoint_sha256'] == config['checkpoint_sha256']
        assert meta['metadata']['threshold'] == config['threshold'] == .39
        paths = {'input': Path(r['path']), 'mask': DET/'real_review'/r['id']/'original512_mask.png',
                 'telea': DET/'real_review'/r['id']/'original512_repair.png'}
        expected = {'input': r['sha256'], 'mask': meta['mask_sha256'], 'telea': meta['repair_sha256']}
        for k, p in paths.items():
            assert sha(p) == expected[k]
            inputs[rel(p)] = expected[k]
        real.append({'id': r['id'], 'source_id': r['source_id'], 'shape': r['shape'],
                     'assets': {k: asset(p) for k, p in paths.items()}, 'detector': meta['metadata']})
    assert len(real) == 3
    plan = {'schema': 'scratch-experiment-plan-v1', 'stage': 'diagnostic',
        'question': 'Frozen original512 SegFormer masks: does the existing A head beat Telea on the same masks without increasing uninjected damage?',
        'decision_if_supported': 'Retain an integrated research preset and the bounded result; no automatic deployment or extra training.',
        'decision_if_rejected': 'Keep Telea as repair comparator; stop this integration check without head/detector fine-tuning.',
        'hypothesis_evidence': [rel(OLD/'evaluation_summary.json'), 'artifacts/evaluations/telea_residual_a_auto_masks_20261019/evaluation_summary.json', rel(CONFIG)],
        'necessity': 'A improved known-support repairs but failed with old U-Net masks. The detector changed since that comparison. This tests the missing fixed-component combination; it does not reopen weak-scratch augmentation.',
        'simpler_alternative': 'Keep Telea; use cached real masks/Telea and avoid architecture search or training.',
        'pipeline': 'detect_then_repair', 'new_real_annotations': False, 'historical54_role': 'regression_only',
        'teacher_is_ground_truth': False, 'source_lineage_check': 'Exact hashes and decoded 512 geometry; old texture_v3 release targets may be upstream resized, not original-pixel crops. Real inputs use original resolution.',
        'label_semantics': 'Stored synthetic support is the historical repair denominator; visible maxRGB difference>=3 detection is supplemental. Uninjected means unchanged from the reference, not certified damage-free. Real photos have no truth.',
        'sources': sources, 'sources_verified_against_manifest': True,
        'resources': {'estimated_new_bytes': 65000000, 'max_new_bytes': 120000000, 'minimum_free_bytes': 5000000000,
                      'cache_retention': 'Binary masks, Telea and A outputs only; no score tensors, duplicated checkpoints or duplicated inputs.'},
        'overwrite_historical_outputs': False, 'runs': [], 'run_count': 0, 'total_updates': 0,
        'cache_inputs': [r['input']['path'] for r in cases],
        'stop_conditions': ['Invalid geometry/hash, nonfinite output, residual >64/255 or mask writeback escape: stop.',
                            '120 MB output cap, 5 GB free reserve, or prediction runtime >20 minutes: stop.',
                            'Gate failure ends this check; no threshold/seed selection or training.'],
        'output_directory': rel(OUT), 'user_authorized_on': '2026-10-27',
        'authorization_scope': 'Fixed detector -> Telea vs A check; prior weak-augmentation stop remains in force.'}
    errors = check(plan)
    assert not errors, errors
    deps = [Path(__file__), ROOT/'scripts/diagnostics/experiment_preflight.py',
            ROOT/'src/photo_revival/native_zoo_detection.py', ROOT/'src/photo_revival/detector_zoo_models.py',
            ROOT/'src/photo_revival/line_method_models.py', ROOT/'src/photo_revival/telea_residual_pilot.py',
            ROOT/'scripts/evaluation/preview_real_photo_own_model.py', CONFIG, Path(config['checkpoint']),
            Path(config['protocol']), HEAD, OLD/'protocol.json', DET/'real_review/records.json']
    p = {'schema': 'segformer-a-fixed-pipeline-v1', 'frozen_at': stamp(), 'cases': cases, 'real': real,
         'detector_config': asset(CONFIG), 'detector': config, 'head': checkpoint,
         'methods': list(METHODS), 'counts': {'synthetic': 36, 'source_controls': 12, 'real': 3, 'training': 0},
         'inference': {'detector': 'CUDA float32 native512; threshold .39; no postprocessing',
                       'repair': 'CPU float32 A seed42; RGB/127.5-1, TeleaRGB/127.5-1, binary mask, seven zero channels',
                       'telea': 'OpenCV INPAINT_TELEA radius3', 'writeback': 'numpy rint/clamp uint8; predicted mask only',
                       'real': 'Reuse exact saved detector masks and Telea; existing 512 tiles,64 halo,384 core A adapter',
                       'reference_pixels_used_for_predictions': False, 'threads': 4},
         'gates': {'primary_masked_mse_reduction': .05, 'minimum_source_wins': 8,
                   'full_mse_no_worse_than': ['input', 'telea'], 'boundary_mae_no_worse_than_telea': True,
                   'each_severity_masked_mse_no_worse_than_telea': True,
                   'uninjected_mse_max_relative_increase': .01, 'control_mse_max_absolute_increase': .0001,
                   'outside_predicted_changed_pixels': 0,
                   'rationale': '5% and 2/3 sources reuse A practical-benefit criterion; full-image and uninjected guards prevent benefit being paid by unwanted change. Frozen before predictions.'},
         'report_selection': {'synthetic': [r['id'] for r in cases if not r['control'] and r['source_id'] in sources['selection'][:2]],
                              'real': [r['id'] for r in real], 'real_detail': 'Fixed central512 and maximum predicted-mask-density512 windows; display only, never inference ROI.',
                              'posthoc_failure': 'Worst source-macro A minus Telea; all individual scores exposed.'},
         'files_sha256': {rel(f): sha(f) for f in deps}, 'input_files_sha256': inputs,
         'limits': ['Previously reused 12 development sources, including A selection; not blind confirmation or real accuracy.',
                    'One fixed A training seed; no new seed robustness claim.', 'No test access, no 54-source run, no new labels or downloads.',
                    'Inference follows supplied 512 release geometry; results cannot establish original-resolution generalization.']}
    write(OUT/'plan.json', plan)
    write(OUT/'protocol.json', p)
    (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json')+'\n')
    write(OUT/'preflight.json', {'status': 'passed', 'errors': errors, 'data_audit': audits,
                                'head_training_sources': sorted(head_train), 'free_bytes': shutil.disk_usage(ROOT).free})
    write(OUT/'iteration_before.json', read(ROOT/'docs/scratch_detector_iteration.json'))
    write(OUT/'policy_before.json', read(ROOT/'docs/experiment_retrospective_20261025.json'))
    print(json.dumps({'frozen': True, 'cases': len(cases), 'real': len(real), 'protocol_sha256': sha(OUT/'protocol.json')}), flush=True)


def check_frozen():
    p = read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json') == (OUT/'protocol.sha256').read_text().strip()
    for path, digest in {**p['files_sha256'], **p['input_files_sha256']}.items():
        assert sha(ROOT/path) == digest, path
    budget(read(OUT/'plan.json'))
    return p


def predict():
    import cv2
    import numpy as np
    from PIL import Image
    import torch
    from photo_revival.native_zoo_detection import NativeZooScratchDetector, _load
    from photo_revival.telea_residual_pilot import load_head
    from scripts.evaluation.preview_real_photo_own_model import predict_patch, tiled_prediction
    p = check_frozen()
    assert not (OUT/'prediction_started.json').exists(), 'Do not silently repeat a run'
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    detector = NativeZooScratchDetector(CONFIG, 'cuda')
    head = load_head(HEAD, 'cpu').requires_grad_(False)
    model, _ = _load(str(CONFIG.resolve()), 'cuda')
    write(OUT/'prediction_started.json', {'at': stamp(), 'detector_parameters': sum(v.numel() for v in model.parameters()),
         'A_parameters': sum(v.numel() for v in head.parameters()), 'training_updates': 0,
         'versions': {'torch': torch.__version__, 'numpy': np.__version__, 'opencv': cv2.__version__}})
    start, records, real_records = time.perf_counter(), [], []
    for i, row in enumerate(p['cases'], 1):
        x = image(ROOT/row['input']['path'])
        mask = detector.detect(x)
        t = cv2.inpaint(x, mask, 3, cv2.INPAINT_TELEA)
        selected = mask > 0
        if selected.any():
            raw, bound = predict_patch(head, x, t, mask)
            raw8 = np.clip(np.rint(raw*255), 0, 255).astype(np.uint8)
            a = x.copy(); a[selected] = raw8[selected]
        else:
            a, bound = x.copy(), 0
        assert np.array_equal(t[~selected], x[~selected]) and np.array_equal(a[~selected], x[~selected])
        assert np.max(abs(a.astype(int)-t.astype(int))) <= 64
        folder = OUT/'outputs'/row['id']; folder.mkdir(parents=True)
        outputs = {}
        for name, val in [('mask', mask), ('telea', t), ('A', a)]:
            path = folder/(name+'.png'); Image.fromarray(val).save(path); outputs[name] = asset(path)
        records.append({'id': row['id'], 'source_id': row['source_id'], 'level': row['level'],
                        'control': row['control'], 'input': row['input'], 'outputs': outputs,
                        'mask_pixels': int(selected.sum()), 'max_delta': bound})
        budget(read(OUT/'plan.json'))
        assert time.perf_counter()-start < 1200, 'Runtime cap exceeded'
        if i % 6 == 0:
            print(json.dumps({'predicted': i, 'total': 48, 'seconds': round(time.perf_counter()-start, 1)}), flush=True)
    for row in p['real']:
        inputs = row['assets']
        x, t, mask = image(ROOT/inputs['input']['path']), image(ROOT/inputs['telea']['path']), image(ROOT/inputs['mask']['path'], True)
        assert np.array_equal(cv2.inpaint(x, mask, 3, cv2.INPAINT_TELEA), t), 'Cached real Telea mismatch'
        raw, details = tiled_prediction(head, x, t, mask)
        a = x.copy(); selected = mask > 0
        a[selected] = np.clip(np.rint(raw[selected]*255), 0, 255).astype(np.uint8)
        assert np.array_equal(a[~selected], x[~selected]) and np.max(abs(a.astype(int)-t.astype(int))) <= 64
        path = OUT/'real'/row['id']/'A.png'; path.parent.mkdir(parents=True); Image.fromarray(a).save(path)
        real_records.append({'id': row['id'], 'assets': {**inputs, 'A': asset(path)}, 'details': details,
                             'mask_pixels': int(selected.sum()), 'changed_from_telea': int(np.any(a != t, axis=2).sum()),
                             'meaning': 'Output differences only; not repair accuracy.'})
        budget(read(OUT/'plan.json'))
        assert time.perf_counter()-start < 1200
        print(json.dumps({'real_completed': row['id'], 'A_tiles': details['network_calls']}), flush=True)
    write(OUT/'prediction_records.json', records)
    write(OUT/'real_records.json', real_records)
    check_frozen()
    write(OUT/'prediction_complete.json', {'status': 'complete', 'at': stamp(), 'seconds': time.perf_counter()-start,
          'detector_calls': 48, 'real_masks_reused': 3, 'prediction_records_sha256': sha(OUT/'prediction_records.json'),
          'real_records_sha256': sha(OUT/'real_records.json'), 'reference_pixels_read_during_prediction': False})


def metrics(c, x, y, truth, pred):
    import numpy as np
    from scipy.ndimage import binary_erosion
    q = (y.astype(np.float64)-c.astype(np.float64))**2
    boundary = truth & ~binary_erosion(truth, structure=np.ones((3, 3)), border_value=0)
    return {'full_mse': float(q.mean()), 'masked_mse': float(q[truth].mean()) if truth.any() else None,
        'boundary_mae': float(abs(y.astype(float)-c)[boundary].mean()) if boundary.any() else None,
        'uninjected_mse': float(q[~truth].mean()),
        'missed_damage_contribution': float(q[truth & ~pred].sum()/(truth.sum()*3)) if truth.any() else None,
        'detected_damage_contribution': float(q[truth & pred].sum()/(truth.sum()*3)) if truth.any() else None,
        'outside_predicted_changed_pixels': int(np.any(y != x, axis=2)[~pred].sum())}


def detection(truth, pred):
    import numpy as np
    tp, fp, fn = (int(np.count_nonzero(a)) for a in (truth & pred, ~truth & pred, truth & ~pred))
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': tp/(tp+fp) if tp+fp else None, 'recall': tp/(tp+fn) if tp+fn else None}


def score():
    import numpy as np
    p = check_frozen()
    completion = read(OUT/'prediction_complete.json')
    assert sha(OUT/'prediction_records.json') == completion['prediction_records_sha256']
    rows = {r['id']: r for r in p['cases']}
    evaluations = []
    for r in read(OUT/'prediction_records.json'):
        row = rows[r['id']]
        x, c = image(ROOT/row['input']['path']), image(ROOT/row['clean']['path'])
        truth = image(ROOT/row['truth']['path'], True)>0 if row['truth'] else np.zeros(x.shape[:2], bool)
        pred = image(ROOT/r['outputs']['mask']['path'], True)>0
        visible = np.max(abs(x.astype(int)-c.astype(int)), axis=2)>=3
        values = {'input': x, **{k: image(ROOT/r['outputs'][k]['path']) for k in ('telea', 'A')}}
        evaluations.append({'id': r['id'], 'source_id': r['source_id'], 'level': r['level'], 'control': r['control'],
            'detection_support': detection(truth, pred), 'detection_visible_ge3': detection(visible, pred),
            'metrics': {k: metrics(c, x, y, truth, pred) for k, y in values.items()}})
    synth, controls = [r for r in evaluations if not r['control']], [r for r in evaluations if r['control']]
    keys = list(synth[0]['metrics']['input'])
    def average(rs):
        return {m: {k: float(np.mean([r['metrics'][m][k] for r in rs])) for k in keys} for m in METHODS}
    by_source = {s: average([r for r in synth if r['source_id']==s]) for s in sorted({r['source_id'] for r in synth})}
    means = {m: {k: float(np.mean([v[m][k] for v in by_source.values()])) for k in keys} for m in METHODS}
    levels = {level: average([r for r in synth if r['level']==level]) for level in LEVELS}
    control_means = {m: float(np.mean([r['metrics'][m]['full_mse'] for r in controls])) for m in METHODS}
    effect = 1-means['A']['masked_mse']/means['telea']['masked_mse']
    wins = sum(s['A']['masked_mse']<s['telea']['masked_mse'] for s in by_source.values())
    g = p['gates']
    checks = {'masked_mse_reduction': effect >= g['primary_masked_mse_reduction'], 'source_wins': wins >= g['minimum_source_wins'],
        'full_mse_vs_telea': means['A']['full_mse'] <= means['telea']['full_mse'],
        'full_mse_vs_input': means['A']['full_mse'] <= means['input']['full_mse'],
        'boundary': means['A']['boundary_mae'] <= means['telea']['boundary_mae'],
        'uninjected': means['A']['uninjected_mse'] <= means['telea']['uninjected_mse']*(1+g['uninjected_mse_max_relative_increase']),
        'control': control_means['A']-control_means['telea'] <= g['control_mse_max_absolute_increase'],
        'outside_predicted': all(r['metrics'][m]['outside_predicted_changed_pixels']==0 for r in evaluations for m in METHODS)}
    checks.update({'severity_'+level: levels[level]['A']['masked_mse'] <= levels[level]['telea']['masked_mse'] for level in LEVELS})
    ds = {}
    for definition in ('detection_support', 'detection_visible_ge3'):
        count = {key: sum(r[definition][key] for r in synth) for key in ('tp', 'fp', 'fn')}
        ds[definition] = {**count, 'precision': count['tp']/(count['tp']+count['fp']) if count['tp']+count['fp'] else None,
                           'recall': count['tp']/(count['tp']+count['fn']),
                           'source_macro_recall': float(np.mean([sum(r[definition]['tp'] for r in synth if r['source_id']==s)/sum(r[definition]['tp']+r[definition]['fn'] for r in synth if r['source_id']==s) for s in by_source]))}
    source_t = np.array([v['telea']['masked_mse'] for v in by_source.values()])
    source_a = np.array([v['A']['masked_mse'] for v in by_source.values()])
    ix = np.random.default_rng(20261027).integers(0, 12, (10000, 12))
    ci = np.quantile(1-source_a[ix].mean(1)/source_t[ix].mean(1), [.025, .975]).tolist()
    decision = {'status': 'completed_pass' if all(checks.values()) else 'completed_not_promoted',
        'at': stamp(), 'masked_mse_reduction_fraction': effect, 'improving_sources': wins,
        'checks': checks, 'all_gates_passed': all(checks.values()), 'failed_gates': [k for k, v in checks.items() if not v],
        'product_default_changed': False, 'training_started': False, 'automatic_followup': False,
        'next': 'Retain bounded research integration evidence; do not change product default automatically.' if all(checks.values()) else 'Keep Telea; close this fixed integration check without fine-tuning or threshold search.'}
    write(OUT/'evaluation_records.json', evaluations)
    write(OUT/'analysis.json', {'means': means, 'by_source': by_source, 'by_level': levels, 'control_mse': control_means,
         'detection': ds, 'bootstrap': {'source_reduction_95_interval': ci, 'replicates': 10000, 'seed': 20261027,
                                      'meaning': 'Descriptive reused-source variability only, not independent significance.'},
         'worse_than_input': {m: sum(r['metrics'][m]['full_mse']>r['metrics']['input']['full_mse'] for r in synth) for m in METHODS}})
    write(OUT/'decision.json', decision)
    print(json.dumps(decision, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['freeze', 'predict', 'score'])
    globals()[parser.parse_args().phase]()
