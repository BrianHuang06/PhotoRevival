"""Frozen mixed-detector candidate calibration and thin-line retention ablation.

No manual masks, ROI, new downloads, detector updates, or evaluation tuning.
One classifier is fitted on mixed A; exactly the same classifier and gates are
tested on mixed B as a transfer probe, not an independent classifier training.
"""
from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import argparse
import copy
import gc
import hashlib
from pathlib import Path
import shutil
import sys
import time
import cv2
import numpy as np
from PIL import Image
import scratch_candidate_verifier as previous
import pilot_mixed_scratch_detector as mixed

ROOT, detector = mixed.ROOT, mixed.detector
OUT = ROOT / 'artifacts/evaluations/mixed_candidate_verifier_20260915'
read, write, sha, image, stamp, link = mixed.read, mixed.write, mixed.sha, mixed.image, mixed.stamp, mixed.link
SEED = 2026091503
GATES = previous.GATES
CONFIDENCES = previous.CONFIDENCES
ARMS = ('mixed', 'mixed_repeat')
SUFFIXES = ('raw', 'old_transfer', 'balanced', 'thin_safe', 'confidence')
MODES = ('base_raw', 'base_old') + tuple(a+'_'+s for a in ARMS for s in SUFFIXES)
CAL_KINDS = ('texture', 'thin_bright', 'thin_dark', 'thick_bright', 'thick_dark')


def seed_for(value):
    return int.from_bytes(hashlib.sha256(f'{SEED}:{value}'.encode()).digest()[:8], 'little')


def verify(p):
    assert sha(OUT/'protocol.json') == (OUT/'protocol.sha256').read_text().strip()
    for f, digest in p['dependencies'].items():
        assert sha(f) == digest, f'Frozen dependency changed: {f}'
    seen = set()
    for row in [j['row'] for j in p['jobs']] + p['evaluation']:
        for f in row['files'].values():
            if f['path'] not in seen:
                assert sha(f['path']) == f['sha256'], f['path']
                seen.add(f['path'])


def prepare():
    import psutil
    assert not OUT.exists(), 'Preserve existing experiment'
    parent = read(mixed.OUT/'protocol.json'); mixed.verify(parent)
    old_p = read(previous.OUT/'protocol.json'); previous.verify(old_p)
    assert read(mixed.OUT/'audit.json')['status'] == read(previous.OUT/'audit.json')['status'] == 'passed'
    used = {parent['training'][j['training_index']]['source_id'] for a in ARMS for j in parent['schedules'][a]}
    by_source = {}
    for row in parent['training']:
        if row['source_id'] not in used:
            by_source.setdefault(row['source_id'], []).append(row)
    sources = sorted(by_source, key=seed_for)[:80]
    assert len(sources) == 80
    jobs = []
    selected = []
    for i, source in enumerate(sources):
        row = copy.deepcopy(min(by_source[source], key=lambda r:seed_for(r['sample_id'])))
        row['files'] = {k:v for k,v in row['files'].items() if not k.startswith('line_')}
        split = 'train' if i < 64 else 'calibration'
        selected.append((split, row))
        kinds = ('texture', 'lines', 'control') if split == 'train' else (*CAL_KINDS, 'control')
        for kind in kinds:
            jobs.append(dict(id=f'{split}_{source}_{kind}', split=split, kind=kind, source_id=source,
                             row=row, seed=seed_for(f'{split}:{source}:{kind}')))
    train_rows = [r for s,r in selected if s == 'train']
    cal_rows = [r for s,r in selected if s == 'calibration']
    evaluation = copy.deepcopy(parent['evaluation'])
    for key in ('source_id', 'content_group'):
        t = {r[key] for r in train_rows}; c = {r[key] for r in cal_rows}; e = {r[key] for r in evaluation if key in r}
        assert not t&c and not (t|c)&e
    t = {r['files']['clean']['sha256'] for r in train_rows}; c = {r['files']['clean']['sha256'] for r in cal_rows}
    e = {r['files']['clean']['sha256'] for r in evaluation if 'clean' in r['files']}
    assert not t&c and not (t|c)&e
    val_tex = {r['texture_sha256'] for r in evaluation if 'texture_sha256' in r}
    assert not val_tex & {r['texture_sha256'] for _,r in selected}
    old_selection = read(previous.OUT/'selection.json')
    deps = [Path(__file__), Path(previous.__file__), Path(mixed.__file__), Path(mixed.old.__file__), Path(detector.__file__),
            detector.CHECKPOINT, detector.MODEL_DIR/'detection_models/networks.py', detector.MODEL_DIR/'detection_models/antialiasing.py',
            mixed.OUT/'protocol.json', mixed.OUT/'records.json', mixed.OUT/'audit.json',
            previous.OUT/'protocol.json', previous.OUT/'records.json', previous.OUT/'selection.json', previous.OUT/'audit.json',
            Path(old_selection['model_path'])]
    for a in ARMS:
        runtime = read(mixed.OUT/a/'runtime.json')
        assert sha(runtime['checkpoint']['path']) == runtime['checkpoint']['sha256']
        deps += [mixed.OUT/a/'runtime.json', Path(runtime['checkpoint']['path'])]
    for r in read(mixed.OUT/'records.json'):
        for a in ('base', *ARMS):
            o=r['outputs'][a+'_union']; f=mixed.OUT/o['mask_path']; assert sha(f)==o['mask_sha256']; deps.append(f)
    for r in read(previous.OUT/'records.json'):
        o=r['outputs']['balanced']; f=previous.OUT/o['mask_path']; assert sha(f)==o['mask_sha256']; deps.append(f)
    if psutil.virtual_memory().available < 5*2**30 or shutil.disk_usage(ROOT).free < 2*2**30:
        raise RuntimeError('Insufficient RAM/disk for bounded CPU experiment')
    OUT.mkdir(parents=True)
    p=dict(experiment=OUT.name, seed=SEED, jobs=jobs, evaluation=evaluation, modes=list(MODES),
        dependencies={str(f):sha(f) for f in deps},
        selection=dict(unused_backbone_sources=len(by_source), train_sources=64, calibration_sources=16,
                       training_images=192, calibration_images=96, evaluation_images=205,
                       train_calibration_evaluation_source_content_clean_hash_disjoint=True,
                       classifier_train_and_calibration_sources_not_seen_by_either_mixed_backbone=True,
                       validation_texture_files_excluded=True,
                       calibration_texture_caveat='Training and calibration may share texture files with each other and backbone training; only photo backgrounds are fully held out from backbone training.',
                       independent_test_used=False),
        classifier=dict(type='HistGradientBoostingClassifier', features='Same 37 image/geometry/confidence features as prior candidate verifier',
                        max_iter=120, max_leaf_nodes=15, learning_rate=.06, min_samples_leaf=30, l2_regularization=1., max_bins=128,
                        early_stopping=False, random_state=SEED,
                        training='Mixed A candidates only; weighted positive and negative rows by injected TP/FP, equal total weight per training image',
                        transfer='Same saved classifier and calibration gates on mixed B, no second classifier fit'),
        candidates=dict(inference='CPU float32, global short256/maxlong512, max(original,inversion)>=0.4',
                        regions='Unchanged uniform-grid connected fragments; no manual ROI or reference image features'),
        thresholds=dict(gates=list(GATES), confidences=list(CONFIDENCES), old_transfer=old_selection['balanced'],
                        balanced='Maximize pooled calibration synthetic F1, lower gate breaks ties',
                        thin_safe='Largest gate with >=95% total detected-TP retention, >=90% texture retention, >=99% retention separately for thin bright/dark; no loss in count of >=90%-covered lines separately for thin bright/dark',
                        confidence='Largest raw probability threshold meeting identical thin-safe constraints',
                        frozen_before_evaluation=True),
        line_generation='Reuse mixed pilot generator with fresh fixed per-source seeds: training 8 mixed-polarity lines; calibration 3 lines for each thin/thick and bright/dark condition',
        supervision='Automatically injected visible supports; <3 grayscale difference ignored. Noninjected areas and source controls are weak negatives, not verified clean truth.',
        limitations=['Filtering cannot recover missing first-stage scratches', 'Thin-safe means calibration constraint only, not guaranteed on evaluation',
                     'Evaluation backgrounds previously viewed; development comparison, not blind test', 'Real photos have no pixel truth',
                     'Old-classifier transfer is distribution-shift diagnostic, not fair matched-data training ablation', 'No SDXL restoration evaluated'])
    shutil.copyfile(__file__, OUT/'experiment_script_snapshot.py')
    write(OUT/'protocol.json', p); (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'), encoding='ascii')
    write(OUT/'status.json', dict(status='prepared'))
    print(p['selection'], flush=True)


def load_model(arm):
    import torch
    detector._load_model.cache_clear()
    model, provenance = detector._load_model(); model.cpu().float().eval().requires_grad_(False)
    if arm != 'base':
        runtime=read(mixed.OUT/arm/'runtime.json'); assert sha(runtime['checkpoint']['path'])==runtime['checkpoint']['sha256']
        state=torch.load(runtime['checkpoint']['path'], map_location='cpu', weights_only=True)
        assert state['protocol_sha256']==sha(mixed.OUT/'protocol.json') and state['base_sha256']==provenance['weights_sha256']
        bn_names={module_name+'.'+name for module_name,module in model.named_modules()
                  if isinstance(module,torch.nn.modules.batchnorm._BatchNorm) for name,_ in module.named_parameters(recurse=False)}
        assert set(state['trainable_state'])=={n for n,_ in model.named_parameters() if n.startswith(mixed.old.PREFIXES) and n not in bn_names}
        params=dict(model.named_parameters())
        with torch.no_grad():
            for k,v in state['trainable_state'].items(): params[k].copy_(v)
    return model


def load_job(job):
    f=job['row']['files']; clean=image(f['clean']['path']); kind=job['kind']
    if kind=='texture': return image(f['input']['path']), image(f['truth']['path'])>0, np.zeros_like(clean,bool), np.empty((0,*clean.shape),bool)
    if kind=='control': return clean, np.zeros_like(clean,bool), np.zeros_like(clean,bool), np.empty((0,*clean.shape),bool)
    width, polarity = (None,None) if kind=='lines' else kind.split('_')
    return mixed.line_pair(clean,job['seed'],width,polarity)


def line_counts(labels, layers, truth):
    n=int(labels.max())+1
    counts=np.stack([np.bincount(labels[layer&truth], minlength=n)[1:] for layer in layers]) if len(layers) else np.empty((0,n-1),np.int64)
    totals=np.array([(layer&truth).sum() for layer in layers],np.int64)
    return counts, totals


def extract():
    import torch
    import psutil
    p=read(OUT/'protocol.json'); verify(p); assert read(OUT/'status.json')['status']=='prepared'
    torch.set_num_threads(4); cv2.setNumThreads(1); model=load_model('mixed')
    (OUT/'features').mkdir(); (OUT/'examples').mkdir(); records=[]; started=time.perf_counter(); peak=0
    for i,job in enumerate(p['jobs']):
        gray,truth,ignore,layers=load_job(job); first,second=previous.predict(model,gray); probability=np.maximum(first,second)
        assert np.isfinite(probability).all()
        baseline=probability>=.4; x,labels,names=previous.features(gray,first,second,baseline)
        tp,fp=previous.region_counts(labels,truth,ignore); lc,lt=line_counts(labels,layers,truth)
        assert tp.sum()==(baseline&truth&~ignore).sum()
        file=OUT/'features'/f'{job["id"]}.npz'
        np.savez_compressed(file,x=x,tp=tp,fp=fp,line_counts=lc,line_totals=lt)
        confidence={}
        for t in CONFIDENCES:
            mask=probability>=t; c=previous.pixel_counts(mask,truth,ignore)
            c['lines_90pct']=sum((mask&part&truth).sum()/total>=.9 for part,total in zip(layers,lt))
            confidence[str(t)]={k:int(v) for k,v in c.items()}
        records.append(dict(id=job['id'],split=job['split'],kind=job['kind'],source_id=job['source_id'],
            file=stamp(file),regions=len(x),truth_pixels=int((truth&~ignore).sum()),
            baseline=confidence['0.4'],confidence=confidence,input_decoded_sha256=hashlib.sha256(gray.tobytes()).hexdigest()))
        if i<3 or 192<=i<198:
            for name,a in [('input',gray),('truth',truth.astype(np.uint8)*255),('candidate',baseline.astype(np.uint8)*255)]:
                Image.fromarray(a).save(OUT/'examples'/f'{job["id"]}_{name}.png')
        peak=max(peak,psutil.Process().memory_info().rss)
        if i==0 or (i+1)%12==0 or i+1==len(p['jobs']):
            write(OUT/'feature_records.json',records); write(OUT/'status.json',dict(status='extracting',completed=i+1,total=len(p['jobs'])))
            print(f'Candidates {i+1}/{len(p["jobs"])}; {time.perf_counter()-started:.1f}s',flush=True)
    write(OUT/'feature_names.json',names)
    write(OUT/'feature_runtime.json',dict(seconds=time.perf_counter()-started,images=len(records),regions=sum(r['regions'] for r in records),peak_rss_bytes=peak,gpu_used=False))
    write(OUT/'status.json',dict(status='features_complete'))


def curve_entry(rows, arrays, threshold, confidence=False):
    result={}
    for kind in CAL_KINDS:
        tp=fp=truth=n90=0
        for r in rows:
            if r['kind']!=kind: continue
            if confidence:
                counts=r['confidence'][str(threshold)]; a,b,c=counts['tp'],counts['fp'],counts['lines_90pct']
            else:
                d=arrays[r['id']]; keep=d['scores']>=threshold
                a,b=int(d['tp'][keep].sum()),int(d['fp'][keep].sum())
                c=int(np.count_nonzero(d['line_counts'][:,keep].sum(axis=1)/np.maximum(d['line_totals'],1)>=.9))
            tp+=a; fp+=b; truth+=r['truth_pixels']; n90+=c
        result[kind]=previous.totals(tp,fp,truth); result[kind]['lines_90pct']=n90
    result['all']=previous.totals(sum(r['tp'] for r in result.values()),sum(r['fp'] for r in result.values()),sum(r['tp']+r['fn'] for r in result.values()))
    return result


def feasible(scores,base):
    retained=lambda k: scores[k]['tp']/max(base[k]['tp'],1)
    return (retained('all')>=.95 and retained('texture')>=.90 and
            all(retained(k)>=.99 and scores[k]['lines_90pct']>=base[k]['lines_90pct'] for k in ('thin_bright','thin_dark')))


def train():
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    p=read(OUT/'protocol.json'); verify(p); assert read(OUT/'status.json')['status']=='features_complete'
    rows=read(OUT/'feature_records.json'); assert len(rows)==288
    xs=[]; ys=[]; ws=[]; calibration=[]; arrays={}
    for r in rows:
        assert sha(r['file']['path'])==r['file']['sha256']
        with np.load(r['file']['path']) as z: d={k:z[k].copy() for k in z.files}
        if r['split']=='calibration': calibration.append(r); arrays[r['id']]=d; continue
        norm=max(float((d['tp']+d['fp']).sum()),1.)/1000
        for label,key in ((1,'tp'),(0,'fp')):
            valid=d[key]>0; xs.append(d['x'][valid]); ys.append(np.full(int(valid.sum()),label,np.int64)); ws.append(d[key][valid]/norm)
    x,y,w=np.concatenate(xs),np.concatenate(ys),np.concatenate(ws); assert np.isfinite(x).all() and len(np.unique(y))==2
    config={k:v for k,v in p['classifier'].items() if k in ('max_iter','max_leaf_nodes','learning_rate','min_samples_leaf','l2_regularization','max_bins','early_stopping','random_state')}
    model=HistGradientBoostingClassifier(**config); started=time.perf_counter(); model.fit(x,y,sample_weight=w)
    for d in arrays.values(): d['scores']=model.predict_proba(d['x'])[:,1] if len(d['x']) else np.zeros(0)
    curves={str(t):curve_entry(calibration,arrays,t) for t in GATES}; base=curves['0.0']
    safe=max(t for t in GATES if feasible(curves[str(t)],base)); balanced=max(GATES,key=lambda t:(curves[str(t)]['all']['f1'],-t))
    cc={str(t):curve_entry(calibration,arrays,t,True) for t in CONFIDENCES}
    confidence=max(t for t in CONFIDENCES if feasible(cc[str(t)],base))
    model_file=OUT/'candidate_classifier.joblib'; joblib.dump(model,model_file,compress=3)
    cal_file=OUT/'calibration_scores.npz'; np.savez_compressed(cal_file,**{r['id']:arrays[r['id']]['scores'] for r in calibration})
    selection=dict(thin_safe=safe,balanced=balanced,confidence=confidence,old_transfer=p['thresholds']['old_transfer'],
        model=stamp(model_file),calibration_scores=stamp(cal_file),curves=curves,confidence_curves=cc,
        feature_records=stamp(OUT/'feature_records.json'),protocol_sha256=sha(OUT/'protocol.json'),selected_without_evaluation=True)
    write(OUT/'selection.json',selection); (OUT/'selection.sha256').write_text(sha(OUT/'selection.json'),encoding='ascii')
    write(OUT/'training_runtime.json',dict(seconds=time.perf_counter()-started,training_rows=len(y),features=x.shape[1],model_bytes=model_file.stat().st_size,gpu_used=False))
    write(OUT/'status.json',dict(status='trained')); print({k:selection[k] for k in ('thin_safe','balanced','confidence','old_transfer')},flush=True)


def output(mask,row,target,baseline,reused=False):
    mask=np.asarray(mask,dtype=bool); assert not np.any(mask&~baseline)
    if not target.exists(): Image.fromarray(mask.astype(np.uint8)*255).save(target)
    np.testing.assert_array_equal(image(target)>0,mask)
    stats=mixed.score(mask.astype(np.uint8)*255,row)
    stats.update(removed_candidate_pixels=int((baseline&~mask).sum()),baseline_candidate_pixels=int(baseline.sum()))
    return dict(mask_path=str(target.relative_to(OUT)),mask_sha256=sha(target),scores=stats,reused=reused)


def evaluate():
    import torch
    import joblib
    import psutil
    p=read(OUT/'protocol.json'); verify(p); assert read(OUT/'status.json')['status']=='trained'
    assert sha(OUT/'selection.json')==(OUT/'selection.sha256').read_text().strip()
    s=read(OUT/'selection.json'); assert sha(s['model']['path'])==s['model']['sha256']
    classifier=joblib.load(s['model']['path']); old_selection=read(previous.OUT/'selection.json'); old_classifier=joblib.load(old_selection['model_path'])
    torch.set_num_threads(4); cv2.setNumThreads(1)
    for name in ('inputs','masks','regions'): (OUT/name).mkdir()
    refs={r['sample_id']:r for r in read(mixed.OUT/'records.json')}; old_refs={r['sample_id']:r for r in read(previous.OUT/'records.json')}
    records=[dict(sample_id=r['sample_id'],source_id=r['source_id'],kind=r['kind'],width_class=r.get('width_class'),polarity=r.get('polarity'),outputs={}) for r in p['evaluation']]
    names=read(OUT/'feature_names.json'); started=time.perf_counter(); forwards=0; peak=0
    for arm in ('base',*ARMS):
        model=load_model(arm)
        for i,(row,record) in enumerate(zip(p['evaluation'],records)):
            sid=row['sample_id']; ref=refs[sid]['outputs'][arm+'_union']; baseline=image(mixed.OUT/ref['mask_path'])>0
            rawmode='base_raw' if arm=='base' else arm+'_raw'
            target=OUT/'masks'/f'{sid}_{rawmode}.png'; link(mixed.OUT/ref['mask_path'],target)
            record['outputs'][rawmode]=output(baseline,row,target,baseline,True)
            if arm=='base' and sid in old_refs:
                old=old_refs[sid]['outputs']['balanced']; target=OUT/'masks'/f'{sid}_base_old.png'; link(previous.OUT/old['mask_path'],target)
                record['outputs']['base_old']=output(image(target)>0,row,target,baseline,True)
            else:
                gray=image(row['files']['input']['path']); first,second=previous.predict(model,gray); probability=np.maximum(first,second); forwards+=1
                assert np.isfinite(probability).all(); np.testing.assert_array_equal(probability>=.4,baseline)
                x,labels,fnames=previous.features(gray,first,second,baseline); assert fnames==names
                old_scores=old_classifier.predict_proba(x)[:,1] if len(x) else np.zeros(0)
                scores=classifier.predict_proba(x)[:,1] if len(x) else np.zeros(0)
                assert np.isfinite(scores).all() and np.isfinite(old_scores).all()
                rfile=OUT/'regions'/f'{sid}_{arm}.npz'
                np.savez_compressed(rfile,labels=labels,x=x,scores=scores,old_scores=old_scores,confidence_keep=probability>=s['confidence'])
                record.setdefault('regions',{})[arm]=stamp(rfile)
                modes={'base_old':baseline&np.r_[False,old_scores>=s['old_transfer']][labels]} if arm=='base' else {
                    arm+'_old_transfer':baseline&np.r_[False,old_scores>=s['old_transfer']][labels],
                    arm+'_balanced':baseline&np.r_[False,scores>=s['balanced']][labels],
                    arm+'_thin_safe':baseline&np.r_[False,scores>=s['thin_safe']][labels],
                    arm+'_confidence':baseline&(probability>=s['confidence'])}
                for mode,mask in modes.items(): record['outputs'][mode]=output(mask,row,OUT/'masks'/f'{sid}_{mode}.png',baseline)
            link(row['files']['input']['path'],OUT/'inputs'/f'{sid}.png'); peak=max(peak,psutil.Process().memory_info().rss)
            if i==0 or (i+1)%15==0 or i+1==len(records):
                write(OUT/'records.json',records); write(OUT/'status.json',dict(status='evaluating',arm=arm,completed=i+1,total=len(records)))
                print(f'{arm} {i+1}/{len(records)}; {time.perf_counter()-started:.1f}s',flush=True)
        detector._load_model.cache_clear(); del model; gc.collect()
    assert all(set(r['outputs'])==set(MODES) for r in records)
    write(OUT/'records.json',records); write(OUT/'evaluation_runtime.json',dict(seconds=time.perf_counter()-started,images=205,masks=205*len(MODES),forward_images=forwards,reused_masks=724,peak_rss_bytes=peak,gpu_used=False))
    write(OUT/'status.json',dict(status='complete')); print('All fixed evaluations complete.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('action',choices=('prepare','extract','train','evaluate'))
    action=parser.parse_args().action; globals()[action]()
