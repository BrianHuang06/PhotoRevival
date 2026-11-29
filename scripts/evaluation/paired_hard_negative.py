"""Frozen, source-cross-fitted hard-negative weighting of an existing verifier.

All image features/candidates are cached from frozen mixed A. Clean references
are used ONLY to assign training weights and score synthetic evaluation.
No manual masks, new images, model downloads, SDXL, or production changes.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training'))
import cv2
import joblib
import numpy as np
import psutil
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import context_chain_verifier as context

ROOT = context.ROOT
OUT = ROOT / 'artifacts/evaluations/paired_hard_negative_20260915'
HOLDOUT = ROOT / 'artifacts/evaluations/context_holdout_repair_20260915'
read, write, sha, image, stamp, link = context.read, context.write, context.sha, context.image, context.stamp, context.link
ARMS = ('baseline', 'single_hard', 'paired_hard')
MODES = ('raw',) + tuple(a + '_' + gate for a in ARMS for gate in ('safe', 'f1'))
SEED = 2026091506


def load_npz(f):
    with np.load(f) as z:
        return {k: z[k].copy() for k in z.files}


def digest_rank(value):
    return hashlib.sha256(f'{SEED}:{value}'.encode()).hexdigest()


def verify(p):
    assert sha(OUT / 'protocol.json') == (OUT / 'protocol.sha256').read_text().strip()
    for path, digest in p['dependencies'].items():
        assert sha(path) == digest, f'Changed dependency: {path}'


def prepare():
    assert not OUT.exists(), 'Never overwrite an existing experiment'
    assert psutil.virtual_memory().available > 4 * 2**30
    assert shutil.disk_usage(ROOT).free > 2 * 2**30
    cp = read(context.OUT / 'protocol.json')
    context.verify(cp)
    assert read(context.OUT / 'audit.json')['status'] == 'passed'
    assert read(HOLDOUT / 'audit.json')['status'] == 'passed'
    records = read(context.OUT / 'feature_records.json')
    jobs = cp['jobs']
    sources = sorted({r['source_id'] for r in records if r['split'] == 'train'}, key=digest_rank)
    assert len(sources) == 64
    folds = {s: i % 4 for i, s in enumerate(sources)}
    cache = {(r['sample_id'], r['arm']): r for r in read(context.OUT / 'evaluation_features.json')}
    refs = {r['sample_id']: r for r in read(context.OUT / 'records.json')}
    evaluation = []
    deps = set(map(Path, cp['dependencies']))
    deps.update(Path(v['path']) for r in records for v in [r['file']])
    deps.update([Path(__file__), context.OUT / 'protocol.json', context.OUT / 'feature_records.json',
                 context.OUT / 'selection.json', context.OUT / 'audit.json', context.OUT / 'records.json',
                 context.OUT / 'evaluation_features.json', HOLDOUT / 'protocol.json', HOLDOUT / 'audit.json',
                 Path(read(context.OUT / 'selection.json')['model']['path'])])
    for original in cp['evaluation']:
        row = copy.deepcopy(original)
        c = cache[row['sample_id'], 'mixed']
        row['cache'] = c
        row['cohort'] = 'development'
        row['reference_masks'] = {g: stamp(context.OUT / refs[row['sample_id']]['outputs']['mixed_context_' + g]['mask_path']) for g in ('safe', 'f1')}
        deps.update(Path(v['path']) for v in row['files'].values())
        deps.update([Path(c['file']['path']), Path(c['source']['path'])])
        deps.update(Path(v['path']) for v in row['reference_masks'].values())
        evaluation.append(row)
    for original in read(HOLDOUT / 'protocol.json')['samples']:
        directory = Path(original['source_path']).parent
        files = {'input': stamp(original['source_path'])}
        for old, new in [('clean_path', 'clean'), ('truth_path', 'truth'), ('ignore_path', 'ignore')]:
            if original.get(old): files[new] = stamp(original[old])
        if original['kind'] == 'synthetic': files['segments'] = stamp(directory / 'segments.npz')
        row = dict(sample_id='followup_' + original['sample_id'], source_id=original['source_id'],
                   content_group=original['content_group'], kind='new_lines' if original['kind'] == 'synthetic' else original['kind'],
                   width_class=original.get('width_class'), polarity=original.get('polarity'), cohort='followup_development',
                   files=files, detection=stamp(directory / 'detection.npz'),
                   reference_masks={'safe': stamp(directory / 'context_safe_full_mask.png')})
        deps.update(Path(v['path']) for v in files.values())
        deps.update([Path(row['detection']['path']), Path(row['reference_masks']['safe']['path'])])
        evaluation.append(row)
    sets = {}
    for split in ('train', 'calibration'):
        rr = [j['row'] for j in jobs if j['split'] == split]
        sets[split] = {k: set(r[k] for r in rr) for k in ('source_id', 'content_group')}
        sets[split]['clean_hash'] = {r['files']['clean']['sha256'] for r in rr}
    sets['evaluation'] = {k: {r[k] for r in evaluation if k in r} for k in ('source_id', 'content_group')}
    sets['evaluation']['clean_hash'] = {r['files']['clean']['sha256'] for r in evaluation if 'clean' in r['files']}
    for k in ('source_id', 'content_group', 'clean_hash'):
        assert not sets['train'][k] & sets['calibration'][k]
        assert not (sets['train'][k] | sets['calibration'][k]) & sets['evaluation'][k], k
    # Keep the parent's known texture exclusion, with the follow-up cohort's reuse
    # caveat explicit. Do not silently treat that cohort as texture-independent.
    val_tex = {r['texture_sha256'] for r in cp['evaluation'] if 'texture_sha256' in r}
    assert not val_tex & {j['row']['texture_sha256'] for j in jobs}
    backbone_p = read(context.parent.mixed.OUT / 'protocol.json')
    used = {backbone_p['training'][j['training_index']]['source_id'] for a in context.ARMS for j in backbone_p['schedules'][a]}
    assert not used & (sets['train']['source_id'] | sets['calibration']['source_id'] | sets['evaluation']['source_id'])
    pair_checks = []
    for job, record in zip(jobs, records):
        assert job['id'] == record['id']
        gray, truth, ignore, layers = context.parent.load_job(job)
        clean = image(job['row']['files']['clean']['path'])
        assert gray.shape == clean.shape == truth.shape == ignore.shape
        assert np.array_equal(gray[~(truth | ignore)], clean[~(truth | ignore)])
        assert hashlib.sha256(gray.tobytes()).hexdigest() == record['input_decoded_sha256']
        d = load_npz(record['file']['path'])
        tp, fp = context.parent.previous.region_counts(d['labels'], truth, ignore)
        np.testing.assert_array_equal(tp, d['tp']); np.testing.assert_array_equal(fp, d['fp'])
        deps.update(Path(v['path']) for v in job['row']['files'].values())
        pair_checks.append(dict(id=job['id'],shape=list(gray.shape),injected_pixels=int(truth.sum()),ignored_pixels=int(ignore.sum())))
    OUT.mkdir()
    config = {k: v for k, v in cp['classifier'].items() if k in ('max_iter', 'max_leaf_nodes', 'learning_rate', 'min_samples_leaf', 'l2_regularization', 'max_bins', 'early_stopping', 'random_state')}
    p = dict(experiment=OUT.name, arms=list(ARMS), modes=list(MODES), jobs=jobs, feature_records=records,
             evaluation=evaluation, classifier=config, folds=folds,
             design='Fixed 71 image-only features, raw mixed A candidates, classifier, data and positive/negative weight totals. Only within-image negative weight allocation changes.',
             mining=dict(teacher='Four source-disjoint folds of the SAME training sources, baseline-weight models. No calibration/evaluation fitting.',
                         baseline='Original candidate pixel weighting, equal total weight per image',
                         single_hard='Negative weight factor 1+4*cross-fitted score on the damaged input candidate',
                         paired_hard='Negative weight factor 1+4*mean cross-fitted clean-control score at this candidate, after radius-2 pixel dilation of the control score map',
                         normalization='Renormalize negative weights within every image to the EXACT baseline negative total; positive weights unchanged',
                         protect_injected='Known injection and ignored pixels excluded from paired-negative overlap; mixed positive/negative fragments retain unchanged positive weight',
                         strength=4., dilation_radius_original_px=2),
             thresholds=dict(grid=list(context.GATES), safe='Parent frozen thin-safe calibration constraints only', f1='Parent pooled calibration F1 maximization only'),
             downstream_gate=dict(primary='paired_hard_safe versus baseline_safe', groups=['development/new_lines','development/texture'],
                                  requirements='At least 5% reduction of noninjected candidate pixels in EACH group, >=99% baseline detected injected pixels in EACH group and EACH thin polarity, no loss in >=90%-covered thin lines; then consider a separate fixed restoration comparison.'),
             scope=dict(training_sources=64,calibration_sources=16,training_images=192,calibration_images=96,evaluation_images=len(evaluation),
                        original_test_used=False,production_changed=False,downloads=False,gpu_used=False,
                        evaluation='All evaluation images are previously viewed development data. Follow-up synthetic backgrounds also appeared in older LoRA evaluation, and textures may overlap training.',
                        label_semantics='Injected damage versus preserved original reference content. Noninjected/control pixels are weak negatives for ALL-real-damage detection, not verified pristine pixels.'),
             dependencies={str(f):sha(f) for f in sorted(deps)})
    shutil.copyfile(__file__, OUT / 'experiment_script_snapshot.py')
    write(OUT / 'protocol.json', p)
    (OUT / 'protocol.sha256').write_text(sha(OUT / 'protocol.json'), encoding='ascii')
    write(OUT / 'data_audit.json', dict(status='passed',train_calibration_pairs=pair_checks,
          source_content_clean_hash_disjoint=True,mixed_backbone_actual_training_sources_excluded=True,
          historical_validation_texture_files_excluded=True,followup_texture_overlap_not_excluded=True,
          source_folds={str(i):[s for s,f in folds.items() if f==i] for i in range(4)},test_used=False))
    write(OUT / 'status.json', dict(status='prepared'))
    print(p['scope'], flush=True)


def dataset(rows, arrays, factors=None):
    xs, ys, ws = [], [], []
    for r in rows:
        d = arrays[r['id']]
        norm = max(float((d['tp'] + d['fp']).sum()), 1.) / 1000
        for label, key in ((1, 'tp'), (0, 'fp')):
            valid = d[key] > 0
            w = d[key][valid].astype(float) / norm
            if label == 0 and factors is not None and len(w):
                factor = factors[r['id']][valid]
                new = w * factor
                w = new * (w.sum() / new.sum())
            xs.append(d['x'][valid]); ys.append(np.full(int(valid.sum()), label, np.int64)); ws.append(w)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)


def probabilities(model, x):
    return model.predict_proba(x)[:, 1] if len(x) else np.zeros(0)


def train():
    p = read(OUT / 'protocol.json'); verify(p)
    assert read(OUT / 'status.json')['status'] == 'prepared'
    started = time.perf_counter()
    rows = p['feature_records']; train_rows = [r for r in rows if r['split'] == 'train']; cal = [r for r in rows if r['split'] == 'calibration']
    arrays = {r['id']: load_npz(r['file']['path']) for r in rows}
    oof, teacher_records = {}, []
    (OUT / 'models').mkdir(); (OUT / 'weights').mkdir()
    for fold in range(4):
        tr = [r for r in train_rows if p['folds'][r['source_id']] != fold]
        held = [r for r in train_rows if p['folds'][r['source_id']] == fold]
        assert not {r['source_id'] for r in tr} & {r['source_id'] for r in held}
        x, y, w = dataset(tr, arrays)
        model = HistGradientBoostingClassifier(**p['classifier']).fit(x, y, sample_weight=w)
        path = OUT / 'models' / f'teacher_{fold}.joblib'; joblib.dump(model, path, compress=3)
        for r in held: oof[r['id']] = probabilities(model, arrays[r['id']]['x'])
        teacher_records.append(dict(fold=fold,train_sources=sorted({r['source_id'] for r in tr}),held_sources=sorted({r['source_id'] for r in held}),model=stamp(path)))
        print(f'Cross-fitted teacher {fold+1}/4; no evaluation data used.', flush=True)
    np.savez_compressed(OUT / 'oof_scores.npz', **oof)
    controls = {r['source_id']: r for r in train_rows if r['kind'] == 'control'}
    jobs = {j['id']: j for j in p['jobs']}
    factors = {a: {} for a in ARMS[1:]}; weight_records = []
    for r in train_rows:
        d = arrays[r['id']]; control = controls[r['source_id']]; cd = arrays[control['id']]
        score_map = np.r_[0., oof[control['id']]][cd['labels']].astype(np.float32)
        score_map = cv2.dilate(score_map, np.ones((5,5), np.uint8))
        _, truth, ignore, _ = context.parent.load_job(jobs[r['id']])
        negative = ~truth & ~ignore
        overlap = np.bincount(d['labels'][negative], weights=score_map[negative], minlength=len(d['x'])+1)[1:]
        pair_score = overlap / np.maximum(d['fp'], 1)
        assert np.all(pair_score >= 0) and np.all(pair_score <= 1+1e-6)
        factors['single_hard'][r['id']] = 1 + 4 * oof[r['id']]
        factors['paired_hard'][r['id']] = 1 + 4 * pair_score
        file = OUT / 'weights' / f'{r["id"]}.npz'
        np.savez_compressed(file, single=factors['single_hard'][r['id']], paired=factors['paired_hard'][r['id']], pair_score=pair_score)
        weight_records.append(dict(id=r['id'],source_id=r['source_id'],kind=r['kind'],file=stamp(file),
                                   negative_pixels=int(d['fp'].sum()),paired_overlap_score_sum=float(overlap.sum()),
                                   changed_negative_regions=int(np.count_nonzero((pair_score>0)&(d['fp']>0)))))
    selections = {}; x, y, base_w = dataset(train_rows, arrays)
    old_model = joblib.load(read(context.OUT / 'selection.json')['model']['path'])
    baseline_cal = None
    for arm in ARMS:
        _, _, w = dataset(train_rows, arrays, None if arm == 'baseline' else factors[arm])
        np.testing.assert_array_equal(w[y==1], base_w[y==1])
        np.testing.assert_allclose(w[y==0].sum(), base_w[y==0].sum(), rtol=1e-12)
        model = HistGradientBoostingClassifier(**p['classifier']).fit(x, y, sample_weight=w)
        file = OUT / 'models' / f'{arm}.joblib'; joblib.dump(model, file, compress=3)
        scores = {r['id']: probabilities(model, arrays[r['id']]['x']) for r in cal}
        if arm == 'baseline':
            for r in rows: np.testing.assert_array_equal(probabilities(model, arrays[r['id']]['x']), probabilities(old_model, arrays[r['id']]['x']))
            baseline_cal = copy.deepcopy(scores)
        for r in cal: arrays[r['id']]['scores'] = scores[r['id']]
        curves = context.curves_for(cal, arrays, False)
        safe = max(t for t in context.GATES if context.parent.feasible(curves[str(t)], curves['0.0']))
        f1 = max(context.GATES, key=lambda t: (curves[str(t)]['all']['f1'], -t))
        if arm == 'baseline':
            old = read(context.OUT / 'selection.json')['thresholds']
            assert safe == old['context_safe'] and f1 == old['context_f1']
        sf = OUT / f'calibration_{arm}.npz'; np.savez_compressed(sf, **scores)
        selections[arm] = dict(model=stamp(file),scores=stamp(sf),safe=safe,f1=f1,curves=curves,
                               positive_weight=float(w[y==1].sum()),negative_weight=float(w[y==0].sum()))
        print(dict(arm=arm,safe=safe,f1=f1), flush=True)
    write(OUT / 'weight_records.json', weight_records)
    write(OUT / 'teachers.json', teacher_records)
    selection = dict(arms=selections,selected_without_evaluation=True,baseline_exact_reproduction=True,
                     protocol_sha256=sha(OUT/'protocol.json'),oof_scores=stamp(OUT/'oof_scores.npz'),weight_records=stamp(OUT/'weight_records.json'))
    write(OUT / 'selection.json', selection); (OUT / 'selection.sha256').write_text(sha(OUT/'selection.json'),encoding='ascii')
    write(OUT / 'training_runtime.json',dict(seconds=time.perf_counter()-started,training_rows=len(y),teacher_fits=4,final_fits=3,gpu_used=False,process_rss_GiB=psutil.Process().memory_info().rss/2**30))
    write(OUT / 'status.json',dict(status='trained'))


def features_for(row):
    if 'detection' in row:
        d = load_npz(row['detection']['path'])
        return d['extended'], d['labels']
    return load_npz(row['cache']['file']['path'])['x'], load_npz(row['cache']['source']['path'])['labels']


def evaluate():
    p = read(OUT/'protocol.json'); verify(p)
    assert read(OUT/'status.json')['status'] == 'trained'
    assert sha(OUT/'selection.json') == (OUT/'selection.sha256').read_text().strip()
    s = read(OUT/'selection.json'); models = {}
    for a in ARMS:
        assert sha(s['arms'][a]['model']['path']) == s['arms'][a]['model']['sha256']
        models[a] = joblib.load(s['arms'][a]['model']['path'])
    for d in ('inputs','masks','scores'): (OUT/d).mkdir()
    records = []; start = time.perf_counter(); peak = 0
    for i,row in enumerate(p['evaluation']):
        sid = row['sample_id']; x, labels = features_for(row); raw = labels > 0
        scores = {a:probabilities(models[a],x) for a in ARMS}; outputs={}
        sf = OUT/'scores'/f'{sid}.npz'; np.savez_compressed(sf,**scores)
        for mode in MODES:
            if mode == 'raw': mask = raw
            else:
                arm, gate = mode.rsplit('_',1)
                mask = np.r_[False,scores[arm]>=s['arms'][arm][gate]][labels]
            assert not np.any(mask & ~raw)
            f = OUT/'masks'/f'{sid}_{mode}.png'; Image.fromarray(mask.astype(np.uint8)*255).save(f)
            if mode.startswith('baseline_'):
                gate = mode.split('_')[-1]
                if gate in row['reference_masks']: np.testing.assert_array_equal(mask,image(row['reference_masks'][gate]['path'])>0)
            outputs[mode] = dict(mask_path=str(f.relative_to(OUT)),mask_sha256=sha(f),scores=context.score(mask,row,raw))
        link(row['files']['input']['path'],OUT/'inputs'/f'{sid}.png')
        for key in ('clean','truth','ignore'):
            if key in row['files']: link(row['files'][key]['path'],OUT/'inputs'/f'{sid}_{key}.png')
        records.append(dict(sample_id=sid,source_id=row['source_id'],cohort=row['cohort'],kind=row['kind'],
                            width_class=row.get('width_class'),polarity=row.get('polarity'),region_scores=stamp(sf),outputs=outputs))
        peak=max(peak,psutil.Process().memory_info().rss)
        if (i+1)%25==0 or i+1==len(p['evaluation']):
            write(OUT/'records.json',records); print(f'Evaluated {i+1}/{len(p["evaluation"])} inputs; {time.perf_counter()-start:.1f}s',flush=True)
    write(OUT/'evaluation_runtime.json',dict(seconds=time.perf_counter()-start,images=len(records),masks=len(records)*len(MODES),backbone_forwards=0,gpu_used=False,peak_rss_GiB=peak/2**30))
    write(OUT/'status.json',dict(status='complete'))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','train','evaluate'))
    with threadpool_limits(limits=4): globals()[parser.parse_args().action]()
