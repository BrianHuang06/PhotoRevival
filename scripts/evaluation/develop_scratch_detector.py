"""Select an existing detector on 12 development sources, then confirm on54.

No new degradation/training, no threshold search on the54, no production changes.
Raw candidate scores are ranking signals, not calibrated damage probabilities.
"""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import confirm_telea_residual_a as base
read,write,sha,relative,local,require=base.read,base.write,base.sha,base.relative,base.local,base.require
OUT=ROOT/'artifacts/evaluations/scratch_detector_development_20261019'
AUTO=ROOT/'artifacts/evaluations/telea_residual_a_auto_masks_20261019'
MIXED=ROOT/'artifacts/evaluations/mixed_scratch_pilot_20260915'
ALPHA=ROOT/'artifacts/evaluations/combined_alpha_multiseed_20260919'
COMBINED=ROOT/'data/work/combined_damage_v1'
THRESHOLDS=(.02,.05,.1,.2,.3,.4,.6,.8)
PRESETS={
    'production256':dict(checkpoint=None,sizes=[256],polarities=[False]),
    'base512':dict(checkpoint=None,sizes=[512],polarities=[False]),
    'mixed512':dict(checkpoint=relative(MIXED/'mixed/decoder_step300.pt'),sizes=[512],polarities=[False,True]),
    'alpha_multiscale':dict(checkpoint=relative(ALPHA/'alpha_combined_seed2026091902_step1200.pt'),sizes=[256,512],polarities=[False,True]),
}
METRICS=('full_mse','masked_mse','normal_mse','normal_changed_fraction','mask_coverage','precision','recall','f1','iou')


def image(path,mask=False):
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        require(im.size==(512,512),'Expected native512')
        a=np.array(im.convert('L' if mask else 'RGB'))
    if mask: require(np.isin(a,[0,255]).all(),'Nonbinary truth')
    return a


def prepare():
    from PIL import Image
    from photo_revival.learned_scratch_detection import CHECKPOINT,MODEL_DIR
    require(not OUT.exists(),'Do not overwrite an experiment')
    ap=read(AUTO/'protocol.json'); av=read(AUTO/'verification.json')
    require(av['status']=='passed' and av['protocol_sha256']==sha(AUTO/'protocol.json'),'Prior audit binding')
    for key,file in (('summary_sha256','evaluation_summary.json'),('records_sha256','evaluation_records.json'),('prediction_sha256','prediction_records.json')):
        require(av[key]==sha(AUTO/file),'Prior evidence changed')
    old=read(base.PRIOR/'protocol.json')
    dev=sorted([r for r in old['samples'] if r['group']=='dev'],key=lambda r:(r['source_id'],base.LEVELS.index(r['level'])))
    hold=ap['samples']
    require(len(dev)==36 and len({r['source_id'] for r in dev})==12,'Dev scope')
    require(not {r['source_id'] for r in dev}&{r['source_id'] for r in hold},'Dev/confirmation overlap')
    mixed=read(MIXED/'protocol.json')
    require(read(MIXED/'audit.json')['protocol_sha256']==sha(MIXED/'protocol.json'),'Mixed audit binding')
    require(read(ALPHA/'audit.json')['protocol_sha256']==sha(ALPHA/'protocol.json'),'Alpha audit binding')
    with (COMBINED/'paired_train.csv').open(encoding='utf-8-sig',newline='') as f: train=list(csv.DictReader(f))
    require(len(train)==1875 and all(r['split']=='train' for r in train),'Combined training pool differs')
    eval_sources={r['source_id'] for r in dev+hold}; eval_groups={r['content_group'] for r in dev+hold}
    for rows in (train,mixed['training']):
        require(not eval_sources&{r['source_id'] for r in rows},'Training source overlap')
        require(not eval_groups&{r['content_group'] for r in rows},'Training content overlap')
    eval_encoded={r['clean_sha256'] for r in dev+hold}
    eval_decoded={r['clean_decoded_sha256'] for r in dev+hold}
    clean_paths={r['clean_path'] for r in train}|{relative(Path(r['files']['clean']['path'])) for r in mixed['training']}
    training_clean={}
    for path in sorted(clean_paths):
        digest=sha(local(path))
        with Image.open(local(path)) as im: decoded=hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
        require(digest not in eval_encoded and decoded not in eval_decoded,'Training target duplicate')
        training_clean[path]=digest
    mr=read(MIXED/'mixed/runtime.json'); ar=read(ALPHA/'training_runtime_seed2026091902.json')
    require(sha(local(PRESETS['mixed512']['checkpoint']))==mr['checkpoint']['sha256'],'Mixed checkpoint changed')
    require(sha(local(PRESETS['alpha_multiscale']['checkpoint']))==ar['checkpoint_sha256'],'Alpha checkpoint changed')
    files=[Path(__file__),ROOT/'scripts/evaluation/verify_scratch_detector_development.py',
        ROOT/'scripts/evaluation/confirm_telea_residual_a.py',ROOT/'src/photo_revival/learned_scratch_detection.py',
        ROOT/'src/photo_revival/scratch_detection.py',ROOT/'src/photo_revival/paths.py',CHECKPOINT,
        *sorted((MODEL_DIR/'detection_models').rglob('*.py')),
        MIXED/'protocol.json',MIXED/'audit.json',MIXED/'mixed/runtime.json',MIXED/'mixed/training_log.json',
        ALPHA/'protocol.json',ALPHA/'audit.json',ALPHA/'training_runtime_seed2026091902.json',ALPHA/'training_log_seed2026091902.json',
        COMBINED/'paired_train.csv',COMBINED/'audit.json',base.PRIOR/'protocol.json',
        *(AUTO/f for f in ('protocol.json','verification.json','prediction_records.json','evaluation_records.json','evaluation_summary.json')),
        *(local(v['checkpoint']) for v in PRESETS.values() if v['checkpoint'])]
    inputs={r[k+'_path']:r[k+'_sha256'] for r in dev+hold for k in ('clean','degraded','mask')}
    for path,digest in inputs.items(): require(sha(local(path))==digest,'Eval input changed')
    p=dict(name=OUT.name,at=base.stamp(),status='frozen_before_development_predictions',dev=dev,confirmation=hold,
        presets=PRESETS,thresholds=list(THRESHOLDS),baseline=dict(preset='production256',threshold=.4),
        detector_base=dict(path=relative(CHECKPOINT),sha256=sha(CHECKPOINT)),
        files_sha256={relative(f):sha(f) for f in files},input_files_sha256=inputs,
        training_clean_sha256=training_clean,runtime=base.versions(),device='cpu',threads=4,
        model_origins=dict(mixed512='final300-step mixed texture/continuous-line decoder, historical seed20260914',
            alpha_multiscale='historical final1200-step combined alpha seed2026091902; no new seed selection'),
        inference='PIL grayscale, normalized[-1,1]; torch bilinear to frozen size; sigmoid; cv2 linear native; max polarities per size then mean sizes; binary >= threshold; RGB Telea radius3; hard writeback only predicted support',
        selection=dict(data='only36 dev pairs and12 paired reference controls',
            eligibility='fullMSE <= .95*min(input,production); maskedMSE < production; normalMSE <= production; clean-control MSE <= production; recall >= production; at least8/12 source fullMSE wins vs each input and production',
            objective='minimum .5*(mean damaged fullMSE + mean clean-control MSE); ties prefer higher threshold then preset name',
            no_eligible='stop before54 confirmation; retain failure evidence; no silent gate relaxation'),
        confirmation_gate=dict(full_mse_reduction_vs_production_at_least=.05,full_mse_below_input=True,
            masked_mse_below_production=True,normal_mse_no_worse_than_production=True,
            clean_control_mse_no_worse_than_production=True,recall_higher_than_production=True,
            source_full_mse_wins_at_least=36),
        aggregates='equal source means;3 severity rows within each source; clean controls once per source',
        bootstrap=dict(unit='source',seed=20261019,replicates=10000),
        visual_sources=ap['visual_sources'],
        audit=dict(training_pool_sources=len({r['source_id'] for r in train}),training_target_files=len(training_clean),
            source_content_exact_encoded_and_decoded_target_overlap=0,base_pretraining_overlap='unknown'),
        limitations=['All66 validation sources historically observed;54 are a locked current-stage confirmation, not a new blind test.',
            'Some historical candidate designs/calibrations already used these54; no claim of fresh model-selection independence.',
            'Paired reference controls may contain preexisting damage; zero target means preserve current reference content.',
            'Synthetic mask semantics include texture wear and speckles as well as scratches; no real pixel-label accuracy claim.',
            'Existing texture assets can overlap train and validation. No new training, synthetic degradation, sealed-test access or production change.'])
    write(OUT/'protocol.json',p)
    (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json')+'\n',encoding='ascii')
    print(json.dumps(dict(status='frozen',protocol_sha256=sha(OUT/'protocol.json'),audit=p['audit'],dev=36,confirmation=162)),flush=True)


def check(inputs=False):
    p=read(OUT/'protocol.json')
    require(sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip(),'Protocol changed')
    require(base.versions()==p['runtime'],'Runtime changed')
    hashes=dict(p['files_sha256'])
    if inputs: hashes.update(p['input_files_sha256'])
    for path,digest in hashes.items(): require(sha(local(path))==digest,'Frozen file changed: '+path)
    return p


def load_model(preset):
    import torch
    from photo_revival.learned_scratch_detection import _load_model
    model,provenance=_load_model()
    model=copy.deepcopy(model)
    path=PRESETS[preset]['checkpoint']
    if path:
        ck=torch.load(local(path),map_location='cpu',weights_only=True)
        require(ck['base_sha256']==provenance['weights_sha256'],'Base mismatch')
        expected=MIXED/'protocol.json' if preset=='mixed512' else ALPHA/'protocol.json'
        require(ck['protocol_sha256']==sha(expected),'Training protocol mismatch')
        params=dict(model.named_parameters())
        with torch.no_grad():
            for name,value in ck['trainable_state'].items(): params[name].copy_(value)
    return model.float().eval().requires_grad_(False)


def predict(model,rgb,preset):
    import cv2
    import numpy as np
    import torch
    from torch.nn import functional as F
    from PIL import Image
    gray=np.array(Image.fromarray(rgb).convert('L'))
    scales=[]
    for side in PRESETS[preset]['sizes']:
        maps=[]
        for inverse in PRESETS[preset]['polarities']:
            a=255-gray if inverse else gray
            x=torch.from_numpy(a.copy()).float()[None,None]/127.5-1
            x=F.interpolate(x,size=(side,side),mode='bilinear',align_corners=False)
            with torch.inference_mode(): prob=torch.sigmoid(model(x))[0,0].numpy()
            require(np.isfinite(prob).all(),'Nonfinite response')
            maps.append(cv2.resize(prob,(512,512),interpolation=cv2.INTER_LINEAR))
        scales.append(np.maximum.reduce(maps))
    return np.mean(np.stack(scales),axis=0,dtype=np.float32)


def telea(rgb,predicted):
    import cv2
    import numpy as np
    result=cv2.inpaint(rgb,predicted.astype(np.uint8)*255,3,cv2.INPAINT_TELEA) if predicted.any() else rgb.copy()
    require(np.array_equal(result[~predicted],rgb[~predicted]),'Writeback escaped mask')
    return result


def metrics(clean,degraded,result,truth,predicted):
    import numpy as np
    square=(result.astype(np.float64)-clean.astype(np.float64))**2
    tp=int((truth&predicted).sum()); fp=int((~truth&predicted).sum()); fn=int((truth&~predicted).sum()); tn=int((~truth&~predicted).sum())
    return dict(full_mse=float(square.mean()),masked_mse=float(square[truth].mean()) if truth.any() else None,
        normal_mse=float(square[~truth].mean()),normal_changed_fraction=float(np.any(result!=degraded,axis=2)[~truth].mean()),
        mask_coverage=float(predicted.mean()),tp=tp,fp=fp,fn=fn,tn=tn,
        precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,iou=tp/(tp+fp+fn) if tp+fp+fn else None)


def mean(rows,key):
    values=[r[key] for r in rows if r[key] is not None]
    return sum(values)/len(values) if values else None


def aggregate(rows):
    source_rows=[dict(source_id=s,**{k:mean([r for r in rows if r['source_id']==s],k) for k in METRICS})
                 for s in sorted({r['source_id'] for r in rows})]
    counts={k:sum(r[k] for r in rows) for k in ('tp','fp','fn','tn')}
    tp,fp,fn=counts['tp'],counts['fp'],counts['fn']
    return dict(means={k:mean(source_rows,k) for k in METRICS},source_metrics=source_rows,counts=counts,
        pixel_precision=tp/(tp+fp) if tp+fp else None,pixel_recall=tp/(tp+fn) if tp+fn else None,
        pixel_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        empty_masks=sum(r['tp']+r['fp']==0 for r in rows),precision_defined_pairs=sum(r['precision'] is not None for r in rows))


def settings():
    import torch
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)


def response_cache(row,preset,model,phase,control=False):
    import numpy as np
    sid=row['source_id']+'_control' if control else row['id']
    path=OUT/phase/'responses'/preset/(sid+'.npy')
    if path.exists(): return np.load(path,allow_pickle=False),path
    rgb=image(local(row['clean_path'] if control else row['degraded_path']))
    probability=predict(model,rgb,preset)
    path.parent.mkdir(parents=True,exist_ok=True)
    np.save(path,probability,allow_pickle=False)
    return probability,path


def key(preset,threshold): return f'{preset}_t{threshold:.2f}'


def develop():
    import numpy as np
    p=check(inputs=True);settings()
    require(not (OUT/'selection.json').exists(),'Selection already frozen')
    controls=list({r['source_id']:r for r in p['dev']}.values())
    records=[]; assets={}; original=[]
    for row in p['dev']:
        clean,degraded=(image(local(row[k+'_path'])) for k in ('clean','degraded'))
        truth=image(local(row['mask_path']),True)>0
        original.append(dict(id=row['id'],source_id=row['source_id'],level=row['level'],
            **metrics(clean,degraded,degraded,truth,np.zeros_like(truth))))
    for preset in PRESETS:
        model=load_model(preset);started=time.perf_counter()
        for control,rows in ((False,p['dev']),(True,controls)):
            for index,row in enumerate(rows,1):
                clean=image(local(row['clean_path']))
                degraded=clean if control else image(local(row['degraded_path']))
                truth=np.zeros((512,512),bool) if control else image(local(row['mask_path']),True)>0
                response,path=response_cache(row,preset,model,'development',control)
                assets[relative(path)]=sha(path)
                for threshold in THRESHOLDS:
                    predicted=response>=threshold
                    result=telea(degraded,predicted)
                    records.append(dict(id=row['source_id']+'_control' if control else row['id'],
                        source_id=row['source_id'],level='control' if control else row['level'],control=control,
                        candidate=key(preset,threshold),preset=preset,threshold=threshold,
                        response_path=relative(path),**metrics(clean,degraded,result,truth,predicted)))
                if index%6==0: print(json.dumps(dict(phase='development',preset=preset,control=control,done=index,total=len(rows),seconds=round(time.perf_counter()-started,1))),flush=True)
        del model
    require(len(records)==4*8*48,'Development matrix incomplete')
    write(OUT/'development/records.json',records)
    write(OUT/'development/input_records.json',original)
    write(OUT/'development/response_manifest.json',assets)
    candidates={}
    for preset in PRESETS:
        for threshold in THRESHOLDS:
            name=key(preset,threshold)
            rows=[r for r in records if r['candidate']==name]
            a=aggregate([r for r in rows if not r['control']])
            c=aggregate([r for r in rows if r['control']])
            candidates[name]=dict(preset=preset,threshold=threshold,damaged=a,controls=c,
                selection_score=.5*(a['means']['full_mse']+c['means']['full_mse']))
    baseline=candidates[key('production256',.4)]
    inp=aggregate(original)
    for name,item in candidates.items():
        m,b=item['damaged']['means'],baseline['damaged']['means']
        source={r['source_id']:r for r in item['damaged']['source_metrics']}
        wins_b=sum(source[r['source_id']]['full_mse']<r['full_mse'] for r in baseline['damaged']['source_metrics'])
        wins_i=sum(source[r['source_id']]['full_mse']<r['full_mse'] for r in inp['source_metrics'])
        clauses=dict(full_mse_gain5pct=m['full_mse']<=.95*min(inp['means']['full_mse'],b['full_mse']),
            damaged_mse_lower=m['masked_mse']<b['masked_mse'],normal_mse_no_worse=m['normal_mse']<=b['normal_mse'],
            clean_control_mse_no_worse=item['controls']['means']['full_mse']<=baseline['controls']['means']['full_mse'],
            recall_no_lower=m['recall']>=b['recall'],source_wins_vs_production_at_least8=wins_b>=8,
            source_wins_vs_input_at_least8=wins_i>=8)
        item.update(clauses=clauses,eligible=all(clauses.values()),source_wins_vs_production=wins_b,source_wins_vs_input=wins_i)
    eligible=[(k,v) for k,v in candidates.items() if v['eligible']]
    chosen=min(eligible,key=lambda kv:(kv[1]['selection_score'],-kv[1]['threshold'],kv[1]['preset']))[0] if eligible else None
    selected=dict(at=base.stamp(),status='selected' if chosen else 'no_eligible_candidate',selected=chosen,
        selected_config=candidates[chosen] if chosen else None,candidates=candidates,input=inp,
        protocol_sha256=sha(OUT/'protocol.json'),development_records_sha256=sha(OUT/'development/records.json'),
        response_manifest_sha256=sha(OUT/'development/response_manifest.json'),confirmation_predictions_started=False)
    check(inputs=True)
    write(OUT/'selection.json',selected)
    (OUT/'selection.sha256').write_text(sha(OUT/'selection.json')+'\n',encoding='ascii')
    print(json.dumps(dict(status=selected['status'],selected=chosen,
        baseline=baseline['damaged']['means'],candidate=candidates[chosen]['damaged']['means'] if chosen else None,
        eligible=len(eligible),ranked=[dict(name=k,score=v['selection_score'],eligible=v['eligible'],failed=[k for k,vv in v['clauses'].items() if not vv])
          for k,v in sorted(candidates.items(),key=lambda kv:kv[1]['selection_score'])[:8]])),flush=True)


def confirm():
    import numpy as np
    from PIL import Image
    p=check(inputs=True);settings()
    selection=read(OUT/'selection.json')
    require(sha(OUT/'selection.json')==(OUT/'selection.sha256').read_text().strip(),'Selection changed')
    require(selection['status']=='selected','No eligible development candidate; do not open confirmation')
    audit=read(OUT/'development/verification.json')
    require(audit['status']=='passed' and audit['selection_sha256']==sha(OUT/'selection.json'),'Development selection must be independently verified first')
    selected=selection['selected_config'];preset=selected['preset'];threshold=selected['threshold']
    model=load_model(preset)
    baseline={r['id']:r for r in read(AUTO/'prediction_records.json')}
    controls=list({r['source_id']:r for r in p['confirmation']}.values())
    assets={};predictions=[]
    for control,rows in ((False,p['confirmation']),(True,controls)):
        for index,row in enumerate(rows,1):
            sid=row['source_id']+'_control' if control else row['id']
            response,response_path=response_cache(row,preset,model,'confirmation',control)
            assets[relative(response_path)]=sha(response_path)
            rgb=image(local(row['clean_path'] if control else row['degraded_path']))
            support=response>=threshold
            result=telea(rgb,support)
            directory=OUT/'confirmation/predictions'/sid
            directory.mkdir(parents=True,exist_ok=True)
            Image.fromarray((support*255).astype(np.uint8)).save(directory/'selected_mask.png')
            Image.fromarray(result).save(directory/'selected_telea.png')
            outputs=dict(selected_mask=relative(directory/'selected_mask.png'),selected_telea=relative(directory/'selected_telea.png'))
            if control:
                # Defer the clean production comparison until after the selected model loop.
                pass
            else:
                old=baseline[row['id']]
                for a in [old['mask'],old['response'],old['outputs']['telea']['writeback']]:
                    require(sha(local(a['path']))==a['sha256'],'Prior auto baseline changed')
                    assets[a['path']]=a['sha256']
                outputs.update(production_mask=old['mask']['path'],production_telea=old['outputs']['telea']['writeback']['path'])
            for path in outputs.values(): assets[path]=sha(local(path))
            predictions.append(dict(id=sid,source_id=row['source_id'],level='control' if control else row['level'],control=control,
                response_path=relative(response_path),
                outputs=outputs))
            if index%6==0: print(json.dumps(dict(phase='confirmation_prediction',control=control,done=index,total=len(rows))),flush=True)
    del model
    model=load_model('production256')
    for index,row in enumerate(controls,1):
        response,path=response_cache(row,'production256',model,'confirmation',True)
        assets[relative(path)]=sha(path)
        rgb=image(local(row['clean_path']));mask=response>=.4
        directory=OUT/'confirmation/predictions'/(row['source_id']+'_control')
        Image.fromarray((mask*255).astype(np.uint8)).save(directory/'production_mask.png')
        Image.fromarray(telea(rgb,mask)).save(directory/'production_telea.png')
        r=next(r for r in predictions if r['control'] and r['source_id']==row['source_id'])
        r['production_response_path']=relative(path)
        for role in ('production_mask','production_telea'):
            dest=directory/(role+'.png');r['outputs'][role]=relative(dest);assets[relative(dest)]=sha(dest)
    write(OUT/'confirmation/prediction_records.json',predictions)
    write(OUT/'confirmation/assets.json',assets)
    write(OUT/'confirmation/prediction_complete.json',dict(at=base.stamp(),selection_sha256=sha(OUT/'selection.json'),
        records_sha256=sha(OUT/'confirmation/prediction_records.json'),truth_pixels_read_during_prediction=False))
    rows={r['id']:r for r in p['confirmation']}
    rows.update({r['source_id']+'_control':r for r in controls})
    records=[]
    for r in predictions:
        row=rows[r['id']]
        clean=image(local(row['clean_path']))
        degraded=clean if r['control'] else image(local(row['degraded_path']))
        truth=np.zeros((512,512),bool) if r['control'] else image(local(row['mask_path']),True)>0
        for method in ('input','production','selected'):
            mask=np.zeros_like(truth) if method=='input' else image(local(r['outputs'][method+'_mask']),True)>0
            result=degraded if method=='input' else image(local(r['outputs'][method+'_telea']))
            records.append(dict(id=r['id'],source_id=r['source_id'],level=r['level'],control=r['control'],method=method,
                **metrics(clean,degraded,result,truth,mask)))
    write(OUT/'confirmation/records.json',records)
    summarize(p,selection,records)
    check(inputs=True)


def summarize(p,selection,records):
    import numpy as np
    groups={m:dict(damaged=aggregate([r for r in records if r['method']==m and not r['control']]),
        controls=aggregate([r for r in records if r['method']==m and r['control']])) for m in ('input','production','selected')}
    chosen,b,inp=(groups[m]['damaged'] for m in ('selected','production','input'))
    a=chosen['means'];bm=b['means'];im=inp['means']
    source={r['source_id']:r for r in chosen['source_metrics']}
    wins_b=sum(source[r['source_id']]['full_mse']<r['full_mse'] for r in b['source_metrics'])
    wins_i=sum(source[r['source_id']]['full_mse']<r['full_mse'] for r in inp['source_metrics'])
    clauses=dict(full_mse_reduction_vs_production_at_least5pct=a['full_mse']<=bm['full_mse']*.95,
        full_mse_below_input=a['full_mse']<im['full_mse'],masked_mse_below_production=a['masked_mse']<bm['masked_mse'],
        normal_mse_no_worse_than_production=a['normal_mse']<=bm['normal_mse'],
        clean_control_mse_no_worse_than_production=groups['selected']['controls']['means']['full_mse']<=groups['production']['controls']['means']['full_mse'],
        recall_higher_than_production=a['recall']>bm['recall'],source_wins_at_least36=wins_b>=36)
    av=np.array([r['full_mse'] for r in chosen['source_metrics']]); bv=np.array([r['full_mse'] for r in b['source_metrics']])
    draws=np.random.default_rng(20261019).integers(0,54,size=(10000,54))
    lookup={(r['id'],r['method']):r for r in records}
    failures=[]
    for row in p['confirmation']:
        x=lookup[(row['id'],'selected')]
        for method in ('production','input'):
            y=lookup[(row['id'],method)]
            if x['full_mse']>y['full_mse'] or x['masked_mse']>y['masked_mse']:
                failures.append(dict(id=row['id'],source_id=row['source_id'],level=row['level'],baseline=method,
                    full_mse_delta=x['full_mse']-y['full_mse'],masked_mse_delta=x['masked_mse']-y['masked_mse']))
    by_level={level:{m:aggregate([r for r in records if r['method']==m and r['level']==level]) for m in groups} for level in base.LEVELS}
    s=dict(status='complete',at=base.stamp(),protocol_sha256=sha(OUT/'protocol.json'),selection_sha256=sha(OUT/'selection.json'),
        records_sha256=sha(OUT/'confirmation/records.json'),selected=selection['selected'],groups=groups,by_level=by_level,
        source_full_mse_wins_vs_production=wins_b,source_full_mse_wins_vs_input=wins_i,
        full_mse_reduction_vs_production_percent=100*(1-a['full_mse']/bm['full_mse']),
        full_mse_reduction_vs_input_percent=100*(1-a['full_mse']/im['full_mse']),
        full_mse_reduction_vs_production_bootstrap95=np.quantile(100*(1-av[draws].mean(1)/bv[draws].mean(1)),[.025,.975]).tolist(),
        gate=dict(status='passed' if all(clauses.values()) else 'not_passed',clauses=clauses),failures=failures,limits=p['limitations'])
    write(OUT/'summary.json',s)
    print(json.dumps(dict(status='complete',selected=s['selected'],means={m:g['damaged']['means'] for m,g in groups.items()},
        controls={m:g['controls']['means']['full_mse'] for m,g in groups.items()},gate=s['gate'])),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','develop','confirm'))
    action=parser.parse_args().action
    {'prepare':prepare,'develop':develop,'confirm':confirm}[action]()
