"""Frozen image-only detector -> native Telea / three existing A heads.

Prediction completes for every pair before scoring opens any reference/mask pixels.
Existing validation is historically observed; this is a diagnostic, not a blind test.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.evaluation import confirm_telea_residual_a as base

read, write, sha, local, relative, require = base.read, base.write, base.sha, base.local, base.relative, base.require
OUT = ROOT / 'artifacts/evaluations/telea_residual_a_auto_masks_20261019'
PRIOR = ROOT / 'artifacts/evaluations/telea_residual_a_seeds_20261019'
CONFIRM = base.OUT
SEEDS = (42, 7, 123)
METHODS = ('input', 'telea', *(f'A_seed{s}' for s in SEEDS))
LEVELS = base.LEVELS
METRICS = (*base.METRICS, 'normal_mse', 'normal_changed_fraction',
           'missed_damage_mse_contribution', 'detected_damage_mse_contribution',
           'false_positive_full_mse_contribution', 'outside_predicted_changed_pixels')


def prepare():
    from photo_revival.learned_scratch_detection import CHECKPOINT, MODEL_DIR
    require(not (OUT / 'protocol.json').exists(), 'Already frozen; do not refreeze')
    require(not (OUT / 'predictions').exists(), 'Prediction outputs precede freeze')
    v = read(PRIOR / 'verification.json')
    require(v['status'] == 'passed', 'Prior verification failed')
    require(v['summary_sha256'] == sha(PRIOR / 'evaluation_summary.json'), 'Prior summary changed')
    require(v['records_sha256'] == sha(PRIOR / 'evaluation_records.json'), 'Prior records changed')
    parent = base.verify_protocol(check_inputs=True)
    previous = read(PRIOR / 'protocol.json')
    frozen = read(PRIOR / 'evaluation_freeze.json')
    require(v['protocol_sha256'] == sha(PRIOR / 'protocol.json'), 'Prior protocol changed')
    require(v['evaluation_freeze_sha256'] == sha(PRIOR / 'evaluation_freeze.json'), 'Prior freeze changed')
    require(previous['confirmation_samples'] == parent['samples'], 'Different evaluation sources')
    for path, digest in frozen['files_sha256'].items():
        require(sha(local(path)) == digest, f'Previous frozen file changed: {path}')
    files = [Path(__file__), ROOT / 'scripts/evaluation/verify_telea_residual_a_auto_masks.py',
             ROOT / 'scripts/evaluation/confirm_telea_residual_a.py',
             ROOT / 'scripts/evaluation/verify_telea_residual_a_confirmation.py',
             ROOT / 'scripts/evaluation/verify_telea_residual_pilot.py',
             ROOT / 'src/photo_revival/telea_residual_pilot.py',
             ROOT / 'src/photo_revival/learned_scratch_detection.py',
             ROOT / 'src/photo_revival/scratch_detection.py', ROOT / 'src/photo_revival/paths.py',
             ROOT / 'src/photo_revival/two_stage_restoration.py', CHECKPOINT,
             *sorted((MODEL_DIR / 'detection_models').rglob('*.py')),
             *(PRIOR / name for name in ('protocol.json', 'evaluation_freeze.json', 'verification.json',
                                        'evaluation_records.json', 'evaluation_summary.json')),
             *(local(c['path']) for c in frozen['checkpoints'].values())]
    p = dict(name=OUT.name, frozen_at=base.stamp(), status='frozen_before_auto_mask_predictions',
        parent_protocol_sha256=sha(PRIOR / 'protocol.json'), samples=parent['samples'],
        counts=dict(sources=54, pairs=162, methods=5, records=810, new_repaired_outputs=648),
        methods=list(METHODS), checkpoints=frozen['checkpoints'],
        files_sha256={relative(path): sha(path) for path in files},
        input_files_sha256={row[role+'_path']: row[role+'_sha256'] for row in parent['samples']
                             for role in ('clean', 'degraded', 'mask')},
        detector=dict(algorithm='local-unet-overlap-v1', sensitivity=0.5, max_side=1600,
            threshold=0.7-0.6*0.5, comparison='>=', checkpoint=relative(CHECKPOINT),
            checkpoint_sha256=sha(CHECKPOINT), input='degraded RGB only',
            selection='Existing shared production default; no candidate comparison or threshold tuning',
            native512_path='PIL grayscale -> torch bilinear256 -> UNet sigmoid -> cv2 bilinear512; no tiles',
            mask_postprocessing='none: no dilation, erosion, ground-truth clipping or component filtering',
            pretrained_training_source_overlap='unknown; cannot certify detector population independence'),
        inference=dict(device='cpu', torch_threads=4, deterministic=True, telea_radius=3,
            telea_color='native RGB bytes directly to cv2.inpaint, INPAINT_TELEA',
            head_input='original RGB, auto-mask Telea RGB, auto mask, seven zero SD channels',
            head_weights='all three frozen heads, no checkpoint selection, retraining or image ensemble',
            writeback='copy only predicted binary mask into unchanged degraded image',
            empty_predicted_mask='return original for all methods; skip head; raw artifact also original',
            reference_or_truth_used_for_prediction=False,
            phase_separation='generate all162 predictions before loading reference/truth pixels for scoring'),
        runtime=base.versions(),
        metrics=dict(primary='true-damage source-equal MSE; includes missed damage',
            secondary=list(METRICS), aggregation='mean3 levels per source, then equal mean54 sources',
            detection='TP/FP/FN/TN against synthetic support; macro per-image (equal source) and pixel micro',
            empty_precision='null; macro precision explicitly excludes empty predictions',
            normal='outside synthetic support; preexisting real defects may be included in this reference',
            partitions='FN/TP SSE divided by all true-damage RGB elements; FP SSE divided by full-image RGB elements',
            bootstrap=dict(unit='source', replicates=10000, seed=20261019, confidence=.95),
            retention='(input MSE - auto MSE)/(input MSE - known-mask MSE), ratio of aggregate gains'),
        diagnostic_gate=dict(minimum_A_over_auto_Telea_reduction_percent=5, minimum_source_wins=36,
            full_mse_no_worse_than=['telea', 'input'], normal_mse_no_worse_than_auto_Telea=True,
            inner_boundary_mae_no_worse_than_auto_Telea=True, outside_predicted_changed_pixels=0,
            interpretation='New preregistered engineering screen for auto-mask setting, not deployment approval; prior known-mask gate unchanged'),
        visual_sources=parent['visual_review']['sources'],
        limitations=['Historically observed validation; no fresh blind test.',
            'No sealed-test access, training, threshold search, data generation or production changes.',
            'A heads trained with known masks; this diagnostic includes the resulting mask distribution shift.',
            'Unknown pretrained-detector overlap and synthetic-only ground truth limit real-photo claims.',
            'Outside-prediction preservation is a compositor invariant, not learned normal-region protection.'])
    write(OUT / 'protocol.json', p)
    (OUT / 'protocol.sha256').write_text(sha(OUT / 'protocol.json')+'\n', encoding='ascii')
    print(json.dumps(dict(status='frozen', protocol_sha256=sha(OUT/'protocol.json'), detector=p['detector'])), flush=True)


def check(inputs=False):
    p = read(OUT / 'protocol.json')
    require(sha(OUT/'protocol.json') == (OUT/'protocol.sha256').read_text().strip(), 'Protocol changed')
    for path, digest in p['files_sha256'].items():
        require(sha(local(path)) == digest, f'Frozen file changed: {path}')
    require(base.versions() == p['runtime'], 'Runtime changed')
    if inputs:
        for path, digest in p['input_files_sha256'].items():
            require(sha(local(path)) == digest, f'Data changed: {path}')
    return p


def array(path, mask=False):
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        require(im.size == (512, 512), 'Unexpected geometry')
        result = np.array(im.convert('L' if mask else 'RGB'))
    if mask:
        require(np.isin(result, [0, 255]).all(), 'Not binary mask')
    return result


def asset(path):
    return dict(path=relative(path), sha256=sha(path))


def predict():
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from photo_revival.learned_scratch_detection import LearnedScratchDetector
    from photo_revival.telea_residual_pilot import load_head
    p = check(inputs=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    detector = LearnedScratchDetector(sensitivity=p['detector']['sensitivity'], max_side=p['detector']['max_side'])
    models = {s: load_head(local(p['checkpoints'][str(s)]['path']), 'cpu') for s in SEEDS}
    predictions = []
    started = time.perf_counter()
    for index, row in enumerate(p['samples'], 1):
        directory = OUT / 'predictions' / row['id']
        record_path = directory / 'record.json'
        if record_path.exists():
            r = read(record_path)
            require(r['protocol_sha256'] == sha(OUT/'protocol.json') and r['id'] == row['id'], 'Stale predictions')
            for a in [r['mask'], r['response'], *(v for o in r['outputs'].values() for v in o.values())]:
                require(sha(local(a['path'])) == a['sha256'], 'Saved prediction changed')
            predictions.append(r)
            continue
        degraded = array(local(row['degraded_path']))
        detection = detector.detect_with_details(degraded)
        mask = detection.mask
        require(detection.metadata['network_calls'] == 1 and detection.metadata['tiles'] == [], 'Unexpected detector path')
        require(detection.metadata['weights_sha256'] == p['detector']['checkpoint_sha256'], 'Detector weights changed')
        require(np.array_equal(mask, (detection.score >= p['detector']['threshold']).astype(np.uint8)*255), 'Threshold differs')
        support = mask > 0
        telea = cv2.inpaint(degraded, mask, 3, cv2.INPAINT_TELEA) if support.any() else degraded.copy()
        directory.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(directory/'auto_mask.png')
        np.save(directory/'response.npy', detection.score.astype(np.float32), allow_pickle=False)
        Image.fromarray(telea).save(directory/'telea.png')
        outputs = {'input': {'writeback': asset(local(row['degraded_path']))},
                   'telea': {'writeback': asset(directory/'telea.png')}}
        stats = {}
        for seed, model in models.items():
            method = f'A_seed{seed}'
            if support.any():
                result, raw, details = base.head_prediction(model, degraded, telea, mask)
                details['empty_mask_skipped'] = False
            else:
                result, raw = degraded.copy(), degraded.copy()
                details = dict(empty_mask_skipped=True, seconds=0, sd_channels_zero=True)
            require(np.array_equal(result[~support], degraded[~support]), 'Writeback escapes predicted mask')
            Image.fromarray(result).save(directory/f'{method}.png')
            Image.fromarray(raw).save(directory/f'{method}_raw.png')
            outputs[method] = dict(writeback=asset(directory/f'{method}.png'), raw_native=asset(directory/f'{method}_raw.png'))
            stats[method] = details
        r = dict(id=row['id'], source_id=row['source_id'], level=row['level'], at=base.stamp(),
            protocol_sha256=sha(OUT/'protocol.json'), degraded_sha256=row['degraded_sha256'],
            detector=detection.metadata, mask=asset(directory/'auto_mask.png'), response=asset(directory/'response.npy'),
            outputs=outputs, head_stats=stats)
        write(record_path, r)
        predictions.append(r)
        if index % 6 == 0 or index == 162:
            print(json.dumps(dict(phase='image_only_prediction', pairs=index, total=162,
                seconds=round(time.perf_counter()-started,1))), flush=True)
    check()
    write(OUT/'prediction_records.json', predictions)
    write(OUT/'prediction_complete.json', dict(at=base.stamp(), status='complete', pairs=162,
        records_sha256=sha(OUT/'prediction_records.json'), protocol_sha256=sha(OUT/'protocol.json'),
        reference_or_ground_truth_pixels_loaded_in_predict=False))


def counts(truth, predicted):
    import numpy as np
    return dict(tp=int(np.count_nonzero(truth & predicted)), fp=int(np.count_nonzero(~truth & predicted)),
                fn=int(np.count_nonzero(truth & ~predicted)), tn=int(np.count_nonzero(~truth & ~predicted)))


def detection_metrics(c):
    tp, fp, fn, tn = (c[k] for k in ('tp','fp','fn','tn'))
    return dict(precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn),
                f1=2*tp/(2*tp+fp+fn), iou=tp/(tp+fp+fn),
                predicted_coverage=(tp+fp)/(tp+fp+fn+tn), true_coverage=(tp+fn)/(tp+fp+fn+tn),
                false_positive_rate=fp/(fp+tn))


def extra_metrics(clean, result, degraded, truth, predicted):
    import numpy as np
    squared = (result.astype(np.float64)-clean.astype(np.float64))**2
    changed = np.any(result != degraded, axis=2)
    return dict(normal_mse=float(squared[~truth].mean()),
        normal_changed_fraction=float(changed[~truth].mean()),
        outside_predicted_changed_pixels=int(np.count_nonzero(changed & ~predicted)),
        missed_damage_mse_contribution=float(squared[truth & ~predicted].sum()/(truth.sum()*3)),
        detected_damage_mse_contribution=float(squared[truth & predicted].sum()/(truth.sum()*3)),
        false_positive_full_mse_contribution=float(squared[~truth & predicted].sum()/squared.size))


def score():
    p = check(inputs=True)
    complete = read(OUT/'prediction_complete.json')
    require(complete['records_sha256'] == sha(OUT/'prediction_records.json'), 'Predictions incomplete or changed')
    predictions = {r['id']: r for r in read(OUT/'prediction_records.json')}
    records, detection = [], []
    for index, row in enumerate(p['samples'], 1):
        r = predictions[row['id']]
        clean, degraded = (array(local(row[role+'_path'])) for role in ('clean','degraded'))
        truth = array(local(row['mask_path']), True)
        predicted = array(local(r['mask']['path']), True) > 0
        c = counts(truth > 0, predicted)
        detection.append(dict(id=row['id'], source_id=row['source_id'], level=row['level'], **c, **detection_metrics(c)))
        for method in METHODS:
            a = r['outputs'][method]['writeback']
            require(sha(local(a['path'])) == a['sha256'], 'Output changed before scoring')
            result = array(local(a['path']))
            m = dict(base.score(clean, result, degraded, truth),
                     **extra_metrics(clean, result, degraded, truth > 0, predicted))
            require(m['outside_predicted_changed_pixels'] == 0, 'Writeback invariant failed')
            records.append(dict(id=row['id'], source_id=row['source_id'], level=row['level'], method=method,
                primary_metrics=m, outputs=r['outputs'][method], predicted_mask=r['mask']))
        if index % 18 == 0:
            print(json.dumps(dict(phase='score', pairs=index, total=162)), flush=True)
    write(OUT/'evaluation_records.json', records)
    write(OUT/'detection_records.json', detection)
    summarize(p, records, detection)
    check(inputs=True)


def mean(rows, key):
    valid = [r[key] for r in rows if r[key] is not None]
    return sum(valid)/len(valid) if valid else None


def summarize(p, records, detection):
    import numpy as np
    sources = sorted({r['source_id'] for r in records})
    require(len(records) == len({(r['id'],r['method']) for r in records}) == 810, 'Incomplete matrix')
    per_source = []
    for source in sources:
        for method in METHODS:
            values = [r['primary_metrics'] for r in records if r['source_id']==source and r['method']==method]
            require(len(values) == 3, 'Wrong source/level grouping')
            per_source.append(dict(source_id=source, method=method, **{k:mean(values,k) for k in METRICS}))
    means = {method: {k:mean([r for r in per_source if r['method']==method],k) for k in METRICS} for method in METHODS}
    by_level = {level:{method:{k:mean([r['primary_metrics'] for r in records if r['level']==level and r['method']==method],k)
                              for k in METRICS} for method in METHODS} for level in LEVELS}
    source_lookup = {(r['source_id'],r['method']):r for r in per_source}
    lookup = {(r['id'],r['method']):r for r in records}
    draws = np.random.default_rng(20261019).integers(0,54,size=(10000,54))
    contrasts, failures = {}, []
    for method in METHODS[1:]:
        a = np.array([source_lookup[(s,method)]['masked_mse'] for s in sources])
        for baseline in (('input',) if method=='telea' else ('telea','input')):
            b = np.array([source_lookup[(s,baseline)]['masked_mse'] for s in sources])
            pairs = [(r, lookup[(r['id'],method)]['primary_metrics'], lookup[(r['id'],baseline)]['primary_metrics']) for r in p['samples']]
            contrasts[f'{method}_vs_{baseline}'] = dict(source_wins=int((a<b).sum()), source_ties=int((a==b).sum()),
                pair_wins=sum(x['masked_mse']<y['masked_mse'] for _,x,y in pairs),
                pair_ties=sum(x['masked_mse']==y['masked_mse'] for _,x,y in pairs),
                reduction_percent=float(100*(1-a.mean()/b.mean())),
                reduction_bootstrap95=np.quantile(100*(1-a[draws].mean(1)/b[draws].mean(1)),[.025,.975]).tolist())
            for row, x, y in pairs:
                if x['masked_mse']>y['masked_mse'] or x['full_mse']>y['full_mse']:
                    failures.append(dict(id=row['id'],source_id=row['source_id'],level=row['level'],method=method,baseline=baseline,
                        damaged_mse_delta=x['masked_mse']-y['masked_mse'],full_mse_delta=x['full_mse']-y['full_mse']))
    gates = {}
    for seed in SEEDS:
        method=f'A_seed{seed}'
        m,t=means[method],means['telea']
        c=contrasts[f'{method}_vs_telea']
        clauses=dict(damage_reduction_at_least5pct=c['reduction_percent']>=5,source_wins_at_least36=c['source_wins']>=36,
            full_mse_no_worse_than_telea=m['full_mse']<=t['full_mse'],
            full_mse_no_worse_than_input=m['full_mse']<=means['input']['full_mse'],
            normal_mse_no_worse_than_telea=m['normal_mse']<=t['normal_mse'],
            boundary_mae_no_worse_than_telea=m['inner_boundary_mae']<=t['inner_boundary_mae'],
            outside_predicted_mask_unchanged=m['outside_predicted_changed_pixels']==0)
        gates[str(seed)] = dict(status='passed' if all(clauses.values()) else 'not_passed', clauses=clauses)
    known=read(PRIOR/'evaluation_summary.json')
    retention={}
    for method in METHODS[1:]:
        retention[method]={}
        for key in ('masked_mse','full_mse'):
            inp,auto,old=means['input'][key],means[method][key],known['means'][method][key]
            retention[method][key]=dict(known_mask=old,auto_mask=auto,input=inp,
                gain_retained_percent=100*(inp-auto)/(inp-old),auto_over_known_mse_ratio=auto/old)
    def detector_summary(rows):
        sums={key:sum(r[key] for r in rows) for key in ('tp','fp','fn','tn')}
        keys=('precision','recall','f1','iou','predicted_coverage','true_coverage','false_positive_rate')
        return dict(counts=sums,pixel_micro=detection_metrics(sums),macro={k:mean(rows,k) for k in keys},
            empty_masks=sum(r['tp']+r['fp']==0 for r in rows),precision_nonempty_pairs=sum(r['precision'] is not None for r in rows))
    seed_average={key:float(np.mean([means[f'A_seed{s}'][key] for s in SEEDS])) for key in METRICS}
    avg_source=np.array([np.mean([source_lookup[(s,f'A_seed{seed}')]['masked_mse'] for seed in SEEDS]) for s in sources])
    t_source=np.array([source_lookup[(s,'telea')]['masked_mse'] for s in sources])
    seed_summary=dict(means=seed_average, masked_mse_seed_sample_sd=float(np.std([means[f'A_seed{s}']['masked_mse'] for s in SEEDS],ddof=1)),
        A_over_telea_reduction_percent=float(100*(1-avg_source.mean()/t_source.mean())),
        A_over_telea_reduction_bootstrap95=np.quantile(100*(1-avg_source[draws].mean(1)/t_source[draws].mean(1)),[.025,.975]).tolist(),
        known_mask_A_over_telea_reduction_percent=known['seed_summary']['reduction_percent_mean'])
    result=dict(status='complete',at=base.stamp(),protocol_sha256=sha(OUT/'protocol.json'),
        prediction_sha256=sha(OUT/'prediction_records.json'),records_sha256=sha(OUT/'evaluation_records.json'),
        sources=54,pairs=162,records=810,means=means,by_level=by_level,source_metrics=per_source,
        detection=dict(overall=detector_summary(detection),by_level={level:detector_summary([r for r in detection if r['level']==level]) for level in LEVELS}),
        contrasts=contrasts,gates=gates,seed_summary=seed_summary,known_mask_comparison=retention,failures=failures,
        missed_error_floor=dict(masked_mse=means['input']['missed_damage_mse_contribution'],
            percent_of_input_damaged_error=100*means['input']['missed_damage_mse_contribution']/means['input']['masked_mse'],
            interpretation='Even perfect reconstruction inside this fixed predicted mask cannot alter missed pixels; not an attainable detector/repair estimate'),
        limits=p['limitations'])
    write(OUT/'evaluation_summary.json',result)
    print(json.dumps(dict(status='complete',means={m:means[m]['masked_mse'] for m in METHODS},
        detection=result['detection']['overall'],seed_summary=seed_summary,gates=gates)),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('prepare','predict','score','run'))
    action=parser.parse_args().action
    if action=='prepare': prepare()
    elif action=='predict': predict()
    elif action=='score': score()
    else:
        predict()
        score()
