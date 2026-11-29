"""Independent training-input replay, integer repair scoring and inference checks."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import math
import argparse
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.evaluation import evaluate_native_point_coverage as ev
from scripts.data.verify_native_point_mixed_v2 import floating_blend, label_expected

exp, data, OUT = ev.exp, ev.data, ev.OUT
read, write, sha, image, digest = ev.read, ev.write, ev.sha, ev.image, ev.digest


def equal_tree(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b)
        for k in a:
            equal_tree(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal_tree(x, y)
    elif isinstance(a, float):
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), (a, b)
    else:
        assert a == b, (a, b)


def verify_training(p):
    import numpy as np
    import torch
    from photo_revival import detector_zoo_models as models
    base = torch.load(p['init']['checkpoint'], map_location='cpu', weights_only=True)['state_dict']
    jobs = []
    for arm in ('control', 'expanded'):
        logs = read(OUT / arm / 'training_log.json')
        done = read(OUT / arm / 'complete.json')
        assert len(logs) == done['updates'] == 1280 and done['skipped_updates'] == 0
        assert sha(OUT / arm / 'endpoint.pt') == done['checkpoint_sha256']
        checkpoint = torch.load(OUT / arm / 'endpoint.pt', map_location='cpu', weights_only=True)
        assert checkpoint['updates'] == 1280 and checkpoint['protocol_sha256'] == sha(OUT / 'protocol.json')
        state = checkpoint['state_dict']
        assert set(state) == set(base)
        assert any(not torch.equal(base[k], state[k]) for k in base if k.startswith('encoder.'))
        assert all(torch.isfinite(value).all() for value in state.values())
        for key in base:
            if 'running_' in key or 'num_batches_tracked' in key:
                assert torch.equal(base[key], state[key])
        assert Counter(r['condition'] for r in logs) == Counter(j['condition'] for j in p['jobs'][arm])
        assert {j['source_id'] for j in p['jobs'][arm] if j['condition'] not in ('control', 'line_only')} == set(p['source_pools'][arm])
        for job, log in zip(p['jobs'][arm], logs):
            assert job['step'] == log['step'] and job['source_id'] == log['source_id'] and log['optimizer_update']
            assert all(math.isfinite(log[k]) for k in ('loss', 'positive_loss', 'reference_loss', 'gradient_norm'))
            assert math.isclose(log['loss'], log['positive_loss'] + log['reference_loss'], abs_tol=1e-6, rel_tol=1e-6)
            jobs.append((job, log))
    for a, b in zip(p['jobs']['control'], p['jobs']['expanded']):
        assert all(a[k] == b[k] for k in ('step', 'condition', 'family', 'density', 'layout', 'line_seed', 'shape_seed', 'placement_seed'))

    def check_input(pair):
        job, log = pair
        clean, native = data.background(job['crop_id'])
        if job['condition'] == 'control':
            x, target, anchor = clean, np.zeros((512, 512), bool), ~native
        else:
            la, lp, _ = data.old.line_layer(job)
            sa, sp, _ = data.point_layers(clean, job, la)
            outputs = {'control': clean, 'line_only': floating_blend(clean, la, lp), 'spot_only': floating_blend(clean, sa, sp)}
            outputs['line_then_spot'] = floating_blend(outputs['line_only'], sa, sp)
            outputs['spot_then_line'] = floating_blend(outputs['spot_only'], la, lp)
            masks = label_expected(clean, native, la, sa, outputs, job['condition'])
            x, target, anchor = outputs[job['condition']], masks['any_visible'], masks['normal_proxy']
        assert digest(x) == log['input_sha256']
        assert digest(target) == log['target_sha256'] and int(target.sum()) == log['positive_pixels']
        assert digest(anchor) == log['anchor_sha256'] and int(anchor.sum()) == log['anchor_pixels']
        assert not np.any(target & anchor) and np.array_equal(x[anchor], clean[anchor])
        return 1
    replayed = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for replayed, _ in enumerate(pool.map(check_input, jobs), 1):
            if replayed % 640 == 0:
                print('Verified training input', replayed, '/2560', flush=True)
    # Independent derivative fixture: unknown regions get soft response targets, not zero labels.
    z = torch.tensor([[[[.3, -.8, 1.2, .4]]]], requires_grad=True)
    y, a, r = [torch.tensor([[[[float(v) for v in values]]]]) for values in ((1, 0, 0, 0), (0, 1, 0, 1), (.1, .8, .1, .2))]
    loss, _, _ = exp.loss_value(z, y, a, r)
    loss.backward()
    expected = torch.tensor([[[[torch.sigmoid(torch.tensor(.3)) - 1, (torch.sigmoid(torch.tensor(-.8)) - .8) / 2, 0., (torch.sigmoid(torch.tensor(.4)) - .2) / 2]]]])
    assert torch.allclose(z.grad, expected)
    teacher = exp.load_model(p['init']['checkpoint'])
    refs_checked = 0
    responses = {}
    for arm in ('control', 'expanded'):
        records = read(OUT / arm / 'reference_responses.json')
        assert len(records) == len(p['source_pools'][arm])
        for rr in records:
            key = rr['crop_id']
            clean, _ = data.background(key)
            assert digest(clean) == rr['input_sha256']
            if key not in responses:
                with torch.inference_mode():
                    response = teacher(models.tensor(clean, 'cuda')).sigmoid()[0, 0].cpu().numpy().astype('float32')
                responses[key] = digest(response)
                refs_checked += 1
            assert responses[key] == rr['response_sha256']
    del teacher
    torch.cuda.empty_cache()
    return {'training_cases_independently_replayed': replayed, 'paired_job_seeds_verified': 1280,
        'unique_reference_gpu_replays': refs_checked, 'reference_records_verified': 578,
        'soft_reference_gradient_fixture': True, 'checkpoint_updates_and_frozen_buffers_checked': True}


def verify():
    import cv2
    import numpy as np
    import torch
    from photo_revival import detector_zoo_models as models
    start = time.perf_counter()
    assert not (OUT / 'verification.json').exists()
    p = exp.frozen()
    exp.configure()
    if (OUT / 'training_verification.json').exists():
        cached = read(OUT / 'training_verification.json')
        assert cached['verifier_sha256'] == sha(Path(__file__))
        assert all(sha(ROOT / name) == h for name, h in cached['hashes'].items())
        trained = cached['result']
    else:
        trained = verify_training(p)
    rows = read(OUT / 'evaluation_manifest.json')
    equal_tree(rows, ev.manifest())
    all_records = read(OUT / 'evaluation_records.json')
    indexed = {(r['id'], r['arm']): r for r in all_records}
    assert len(all_records) == len(indexed) == 4380
    predictions = read(OUT / 'predictions.json')
    assets = {(a['arm'], a['input_pixel_sha256']): a for a in predictions}
    assert len(assets) == len(predictions) == 1584
    for asset in predictions:
        x = ev.mask_array(asset['mask_path'], asset['mask_sha256'])
        assert digest(x) == asset['mask_pixel_sha256'] and int((x > 0).sum()) == asset['selected_pixels']
    for i, row in enumerate(rows, 1):
        x, clean, masks = ev.load(row)
        regions = {'full': np.ones((512, 512), bool), 'any': masks['any_visible'], 'line': masks['line_visible'],
            'spot': masks['spot_visible'], 'overlap': masks['line_visible'] & masks['spot_visible'],
            'line_exclusive': masks['line_visible'] & ~masks['spot_visible'],
            'spot_exclusive': masks['spot_visible'] & ~masks['line_visible'],
            'normal_proxy': ~(masks['line_support'] | masks['spot_support'] | masks['native_uncertainty']),
            'outside_support': ~(masks['line_support'] | masks['spot_support'])}
        singles = {arm: ev.mask_array(assets[arm, row['input_pixel_sha256']]['mask_path'], assets[arm, row['input_pixel_sha256']]['mask_sha256']) > 0 for arm in ('line', 'control', 'expanded')}
        predictions_here = {**singles, 'control_union': singles['line'] | singles['control'], 'expanded_union': singles['line'] | singles['expanded']}
        for arm, pred in predictions_here.items():
            mask = pred.astype('uint8') * 255
            repair = cv2.inpaint(x, mask, 3, cv2.INPAINT_TELEA)
            assert np.array_equal(repair[~pred], x[~pred])
            rec = indexed[row['id'], arm]
            assert digest(mask) == rec['mask_pixel_sha256'] and digest(repair) == rec['repair_pixel_sha256']
            codes = 2 * pred.astype('uint8') + masks['any_visible'].astype('uint8')
            counts = np.bincount(codes[~masks['ignore_any']], minlength=4)
            assert dict(zip(('tn', 'fn', 'fp', 'tp'), map(int, counts))) == rec['counts']
            err = np.square(repair.astype('int32') - clean.astype('int32')).sum(axis=2, dtype='int64')
            before = np.square(x.astype('int32') - clean.astype('int32')).sum(axis=2, dtype='int64')
            for key, region in regions.items():
                assert rec['regions'][key] == {'pixels': int(region.sum()), 'selected': int(np.count_nonzero(pred[region])),
                    'sse': int(err[region].sum()), 'input_sse': int(before[region].sum())}
        if i % 219 == 0:
            print('Independently rescored', i, '/876', flush=True)
    # Independent source-pooling of counts and integer sums, then source-macro means.
    summary = read(OUT / 'analysis.json')
    summary_fields = 0
    for arm in ev.ARMS:
        for subset in ev.SUBSETS:
            rr = [r for r in all_records if r['arm'] == arm and ev.belongs(r, subset)]
            expected_sources = {}
            for sid in sorted({r['source_id'] for r in rr}):
                sr = [r for r in rr if r['source_id'] == sid]
                count = {k: sum(r['counts'][k] for r in sr) for k in ('tp', 'fp', 'fn', 'tn')}
                div = lambda n, d: n / d if d else None
                values = {'precision': div(count['tp'], count['tp'] + count['fp']), 'recall': div(count['tp'], count['tp'] + count['fn'])}
                for name in regions:
                    denom = sum(r['regions'][name]['pixels'] for r in sr)
                    values[name + '_selection'] = div(sum(r['regions'][name]['selected'] for r in sr), denom)
                    values[name + '_mse'] = div(sum(r['regions'][name]['sse'] for r in sr), 3 * denom)
                    values[name + '_input_mse'] = div(sum(r['regions'][name]['input_sse'] for r in sr), 3 * denom)
                expected_sources[sid] = values
            equal_tree(expected_sources, summary[arm][subset]['per_source'])
            assert summary[arm][subset]['sources'] == 12 and summary[arm][subset]['logical_rows'] == len(rr)
            for name in next(iter(expected_sources.values())):
                vv = [r[name] for r in expected_sources.values() if r[name] is not None]
                equal_tree(sum(vv) / len(vv) if vv else None, summary[arm][subset]['macro'][name])
                summary_fields += 1
    equal_tree(ev.interpret(summary), read(OUT / 'interpretation.json'))
    selected = [next(r for r in rows if r['kind'] == 'native_v2' and r['condition'] == c) for c in ('control', 'spot_only', 'line_then_spot')]
    selected += [next(r for r in rows if r['kind'] == 'legacy' and r['condition'] == 'line_only')]
    gpu_replays = 0
    for arm, cfg in ev.configs().items():
        model = exp.load_model(cfg['checkpoint'])
        for row in selected:
            x = ev.load(row, False)
            with torch.inference_mode():
                mask = (model(models.tensor(x, 'cuda')).sigmoid()[0, 0].cpu().numpy() >= .39).astype('uint8') * 255
            assert digest(mask) == assets[arm, row['input_pixel_sha256']]['mask_pixel_sha256']
            gpu_replays += 1
        del model
        torch.cuda.empty_cache()
    exp.frozen()
    write(OUT / 'verification.json', {'status': 'passed', **trained, 'binary_masks_verified': len(predictions),
        'repair_score_rows_independently_verified': len(all_records), 'source_macro_fields_verified': summary_fields,
        'evaluation_gpu_replays': gpu_replays, 'training_reference_gpu_replays': trained['unique_reference_gpu_replays'],
        'extra_optimizer_updates': 0, 'historical54_pixels_read': False, 'seconds': time.perf_counter() - start,
        'verifier_sha256': sha(Path(__file__)), 'evaluator_sha256': sha(Path(ev.__file__)),
        'hashes': {name: sha(OUT / name) for name in ('protocol.json', 'evaluation_manifest.json', 'predictions.json',
            'evaluation_records.json', 'analysis.json', 'interpretation.json', 'inference_complete.json', 'scoring_complete.json')}})
    print('All training inputs, predictions, repair records, source summaries and GPU replays passed.', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', nargs='?', default='all', choices=['training', 'all'])
    if ap.parse_args().phase == 'training':
        exp.configure()
        result = verify_training(exp.frozen())
        paths = [OUT / 'protocol.json'] + [OUT / arm / name for arm in ('control', 'expanded')
            for name in ('endpoint.pt', 'training_log.json', 'complete.json', 'reference_responses.json')]
        write(OUT / 'training_verification.json', {'status': 'passed', 'result': result,
            'verifier_sha256': sha(Path(__file__)), 'hashes': {ev.rel(path): sha(path) for path in paths}})
        print('Training verification complete.', flush=True)
    else:
        verify()
