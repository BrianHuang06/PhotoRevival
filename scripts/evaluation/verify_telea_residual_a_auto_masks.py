"""Independent saved-pixel audit; does not import the automatic-mask evaluator.

All810 final images are rescored, all162 Telea images regenerated, and 18 fixed
detector paths / up to54 functional A forwards replayed. Detector replay reuses
the frozen network definition and loader, but spells out preprocessing separately.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.verify_telea_residual_a_confirmation import (
    read,sha,require,close,local,picture,independent_metrics)

OUT=ROOT/'artifacts/evaluations/telea_residual_a_auto_masks_20261019'
PRIOR=ROOT/'artifacts/evaluations/telea_residual_a_seeds_20261019'
METHODS=('input','telea','A_seed42','A_seed7','A_seed123')
LEVELS=('light','medium','heavy')
METRICS=('full_mse','masked_mse','masked_mae','inner_boundary_mae','full_psnr_db','masked_psnr_db',
         'full_ssim','outside_change_mae','normal_mse','normal_changed_fraction',
         'missed_damage_mse_contribution','detected_damage_mse_contribution',
         'false_positive_full_mse_contribution','outside_predicted_changed_pixels')


def compare(actual, expected, label):
    if isinstance(expected,dict):
        require(actual.keys()==expected.keys(),label+' keys')
        for key,value in expected.items(): compare(actual[key],value,label+'.'+key)
    elif isinstance(expected,list):
        require(len(actual)==len(expected),label+' length')
        for i,value in enumerate(expected): compare(actual[i],value,label+str(i))
    elif isinstance(expected,(float,int)) and not isinstance(expected,bool): close(actual,expected,label)
    else: require(actual==expected,label)


def average(rows,key):
    values=[r[key] for r in rows if r[key] is not None]
    return math.fsum(values)/len(values) if values else None


def rates(c):
    hit,false,miss,negative=(c[k] for k in ('tp','fp','fn','tn'))
    n=hit+false+miss+negative
    return dict(precision=hit/(hit+false) if hit+false else None,recall=hit/(hit+miss),
        f1=2*hit/(2*hit+false+miss),iou=hit/(hit+false+miss),predicted_coverage=(hit+false)/n,
        true_coverage=(hit+miss)/n,false_positive_rate=false/(false+negative))


def verify():
    import cv2
    import numpy as np
    import torch
    from torch.nn import functional as F
    from PIL import Image
    from scripts.evaluation.verify_telea_residual_pilot import independent_head_forward
    from photo_revival.learned_scratch_detection import _load_model
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    p=read(OUT/'protocol.json')
    require(sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip(),'Protocol hash')
    for path,digest in {**p['files_sha256'],**p['input_files_sha256']}.items():
        require(sha(local(path))==digest,'Frozen file changed: '+path)
    require(p['samples']==read(PRIOR/'protocol.json')['confirmation_samples'],'Scope changed')
    require(len(p['samples'])==162 and len({r['source_id'] for r in p['samples']})==54,'Sample counts')
    completion=read(OUT/'prediction_complete.json')
    require(completion['records_sha256']==sha(OUT/'prediction_records.json'),'Prediction completion binding')
    prediction={r['id']:r for r in read(OUT/'prediction_records.json')}
    records=read(OUT/'evaluation_records.json')
    lookup={(r['id'],r['method']):r for r in records}
    require(len(records)==len(lookup)==810,'Result matrix')
    stored_detection={r['id']:r for r in read(OUT/'detection_records.json')}
    detector,provenance=_load_model()
    require(provenance['weights_sha256']==p['detector']['checkpoint_sha256'],'Detector weights')
    states={s:torch.load(local(p['checkpoints'][str(s)]['path']),map_location='cpu',weights_only=True)['model_state'] for s in (42,7,123)}
    independent_records,independent_detection=[],[]
    detector_forwards,head_forwards,empty_checks=[],[],[]
    for index,row in enumerate(p['samples'],1):
        r=prediction[row['id']]
        require(r['protocol_sha256']==sha(OUT/'protocol.json'),'Prediction protocol binding')
        require(r['degraded_sha256']==row['degraded_sha256'],'Prediction input binding')
        for a in [r['mask'],r['response'],*(a for outputs in r['outputs'].values() for a in outputs.values())]:
            require(sha(local(a['path']))==a['sha256'],'Prediction artifact changed')
        clean,degraded=(picture(local(row[role+'_path'])) for role in ('clean','degraded'))
        truth=picture(local(row['mask_path']),True)!=0
        mask=picture(local(r['mask']['path']),True)
        require(np.isin(mask,[0,255]).all(),'Binary mask')
        predicted=mask!=0
        response=np.load(local(r['response']['path']),allow_pickle=False)
        require(response.shape==(512,512) and response.dtype==np.float32 and np.isfinite(response).all(),'Response validity')
        require(np.array_equal(predicted,response >= (0.7-0.6*0.5)),'Threshold reconstruction')
        require(np.array_equal(clean[~truth],degraded[~truth]),'Original normal pixels differ')
        require(r['detector']['algorithm']=='local-unet-overlap-v1' and r['detector']['sensitivity']==.5
                and r['detector']['max_side']==1600 and r['detector']['network_calls']==1
                and r['detector']['tiles']==[] and r['detector']['uses_annotations'] is False,'Detector configuration')
        close(r['detector']['threshold'],.7-.6*.5,'Threshold metadata')
        close(r['detector']['coverage'],predicted.mean(),'Coverage metadata')
        if row['source_id'] in p['visual_sources']:
            gray=np.array(Image.fromarray(degraded).convert('L'))
            tensor=torch.tensor(gray,dtype=torch.float32)[None,None].div(127.5).sub(1)
            tensor=F.interpolate(tensor,size=(256,256),mode='bilinear',align_corners=False)
            with torch.inference_mode(): network=torch.sigmoid(detector(tensor))[0,0].numpy()
            replay=cv2.resize(network,(512,512),interpolation=cv2.INTER_LINEAR)
            require(np.array_equal(replay,response),'Detector replay differs')
            detector_forwards.append(row['id'])
        tp=int(np.logical_and(truth,predicted).sum())
        fp=int(np.logical_and(~truth,predicted).sum())
        fn=int(truth.sum())-tp
        tn=int((~truth).sum())-fp
        c=dict(tp=tp,fp=fp,fn=fn,tn=tn)
        detection=dict(id=row['id'],source_id=row['source_id'],level=row['level'],**c,**rates(c))
        compare(stored_detection[row['id']],detection,'Detection')
        independent_detection.append(detection)
        telea=cv2.inpaint(degraded,mask,3,cv2.INPAINT_TELEA) if predicted.any() else degraded.copy()
        for method in METHODS:
            record=lookup[(row['id'],method)]
            require(record['outputs']==r['outputs'][method] and record['predicted_mask']==r['mask'],'Output identity')
            result=picture(local(record['outputs']['writeback']['path']))
            if method in ('input','telea'):
                require(np.array_equal(result,degraded if method=='input' else telea),'Baseline regeneration')
            else:
                raw=picture(local(record['outputs']['raw_native']['path']))
                composed=degraded.copy()
                composed[predicted]=raw[predicted]
                require(np.array_equal(composed,result),'A writeback differs')
                if not predicted.any():
                    require(np.array_equal(raw,degraded) and r['head_stats'][method]['empty_mask_skipped'],'Empty mask policy')
                    empty_checks.append([row['id'],method])
                elif row['source_id'] in p['visual_sources']:
                    x=np.concatenate((degraded.astype(np.float32).transpose(2,0,1)/127.5-1,
                                      telea.astype(np.float32).transpose(2,0,1)/127.5-1,
                                      predicted.astype(np.float32)[None],np.zeros((7,512,512),np.float32)),axis=0)
                    with torch.inference_mode(): value=independent_head_forward(torch.from_numpy(x)[None],states[int(method[6:])])
                    expected=np.clip(np.rint(value[0].permute(1,2,0).numpy()*255),0,255).astype(np.uint8)
                    require(np.array_equal(raw,expected),'Independent A forward differs')
                    head_forwards.append([row['id'],method])
            m=independent_metrics(clean,result,degraded,truth.astype(np.uint8)*255)
            squared=(result.astype(np.int64)-clean.astype(np.int64))**2
            changed=np.any(result!=degraded,axis=2)
            m.update(normal_mse=int(squared[~truth].sum())/(int((~truth).sum())*3),
                normal_changed_fraction=int(changed[~truth].sum())/int((~truth).sum()),
                outside_predicted_changed_pixels=int(changed[~predicted].sum()),
                missed_damage_mse_contribution=int(squared[truth & ~predicted].sum())/(int(truth.sum())*3),
                detected_damage_mse_contribution=int(squared[truth & predicted].sum())/(int(truth.sum())*3),
                false_positive_full_mse_contribution=int(squared[~truth & predicted].sum())/squared.size)
            compare(record['primary_metrics'],m,'Saved pixel metrics')
            require(m['outside_predicted_changed_pixels']==0,'Outside predicted support changed')
            close(m['masked_mse'],m['missed_damage_mse_contribution']+m['detected_damage_mse_contribution'],'Damage partition')
            close(m['full_mse'],m['masked_mse']*float(truth.mean())+m['false_positive_full_mse_contribution'],'Full error partition')
            independent_records.append(dict(id=row['id'],source_id=row['source_id'],level=row['level'],method=method,**m))
        if index%18==0: print(json.dumps(dict(phase='independent_pixel_and_forward_audit',pairs=index,total=162)),flush=True)
    summary=read(OUT/'evaluation_summary.json')
    require(summary['records_sha256']==sha(OUT/'evaluation_records.json'),'Summary records binding')
    sources=sorted({r['source_id'] for r in p['samples']})
    grouped=[dict(source_id=s,method=m,**{k:average([r for r in independent_records if r['source_id']==s and r['method']==m],k)
             for k in METRICS}) for s in sources for m in METHODS]
    means={m:{k:average([r for r in grouped if r['method']==m],k) for k in METRICS} for m in METHODS}
    compare(summary['source_metrics'],grouped,'Source aggregates')
    compare(summary['means'],means,'Means')
    by_level={l:{m:{k:average([r for r in independent_records if r['level']==l and r['method']==m],k) for k in METRICS}
                for m in METHODS} for l in LEVELS}
    compare(summary['by_level'],by_level,'Severity aggregates')
    def detect_summary(rows):
        counts={k:sum(r[k] for r in rows) for k in ('tp','fp','fn','tn')}
        return dict(counts=counts,pixel_micro=rates(counts),macro={k:average(rows,k) for k in rates(counts)},
            empty_masks=sum(r['tp']+r['fp']==0 for r in rows),precision_nonempty_pairs=sum(r['precision'] is not None for r in rows))
    compare(summary['detection'],dict(overall=detect_summary(independent_detection),
        by_level={l:detect_summary([r for r in independent_detection if r['level']==l]) for l in LEVELS}),'Detection aggregates')
    sample_lookup={(r['id'],r['method']):r for r in independent_records}
    source_lookup={(r['source_id'],r['method']):r for r in grouped}
    draws=np.random.default_rng(20261019).integers(0,54,size=(10000,54))
    contrasts,failures={},[]
    for method in METHODS[1:]:
        a=np.array([source_lookup[(s,method)]['masked_mse'] for s in sources])
        for baseline in (('input',) if method=='telea' else ('telea','input')):
            b=np.array([source_lookup[(s,baseline)]['masked_mse'] for s in sources])
            xs=[sample_lookup[(r['id'],method)]['masked_mse'] for r in p['samples']]
            ys=[sample_lookup[(r['id'],baseline)]['masked_mse'] for r in p['samples']]
            contrasts[f'{method}_vs_{baseline}']=dict(source_wins=int((a<b).sum()),source_ties=int((a==b).sum()),
                pair_wins=sum(x<y for x,y in zip(xs,ys)),pair_ties=sum(x==y for x,y in zip(xs,ys)),
                reduction_percent=float(100*(1-a.mean()/b.mean())),
                reduction_bootstrap95=np.percentile(100*(1-a[draws].mean(1)/b[draws].mean(1)),[2.5,97.5]).tolist())
            for row in p['samples']:
                x,y=(sample_lookup[(row['id'],m)] for m in (method,baseline))
                if x['masked_mse']>y['masked_mse'] or x['full_mse']>y['full_mse']:
                    failures.append(dict(id=row['id'],source_id=row['source_id'],level=row['level'],method=method,baseline=baseline,
                        damaged_mse_delta=x['masked_mse']-y['masked_mse'],full_mse_delta=x['full_mse']-y['full_mse']))
    compare(summary['contrasts'],contrasts,'Contrasts/bootstrap')
    compare(summary['failures'],failures,'Failures')
    for seed in (42,7,123):
        m,t=means[f'A_seed{seed}'],means['telea']
        c=contrasts[f'A_seed{seed}_vs_telea']
        clauses=dict(damage_reduction_at_least5pct=c['reduction_percent']>=5,source_wins_at_least36=c['source_wins']>=36,
            full_mse_no_worse_than_telea=m['full_mse']<=t['full_mse'],full_mse_no_worse_than_input=m['full_mse']<=means['input']['full_mse'],
            normal_mse_no_worse_than_telea=m['normal_mse']<=t['normal_mse'],boundary_mae_no_worse_than_telea=m['inner_boundary_mae']<=t['inner_boundary_mae'],
            outside_predicted_mask_unchanged=m['outside_predicted_changed_pixels']==0)
        compare(summary['gates'][str(seed)],dict(status='passed' if all(clauses.values()) else 'not_passed',clauses=clauses),'Diagnostic gate')
    known=read(PRIOR/'evaluation_summary.json')
    for method in METHODS[1:]:
        for key in ('masked_mse','full_mse'):
            inp,auto,old=means['input'][key],means[method][key],known['means'][method][key]
            compare(summary['known_mask_comparison'][method][key],dict(known_mask=old,auto_mask=auto,input=inp,
                gain_retained_percent=100*(inp-auto)/(inp-old),auto_over_known_mse_ratio=auto/old),'Known-mask comparison')
    average_a={k:average([means[f'A_seed{s}'] for s in (42,7,123)],k) for k in METRICS}
    av=np.array([average([source_lookup[(s,f'A_seed{seed}')] for seed in (42,7,123)],'masked_mse') for s in sources])
    tv=np.array([source_lookup[(s,'telea')]['masked_mse'] for s in sources])
    expected=dict(means=average_a,masked_mse_seed_sample_sd=float(np.std([means[f'A_seed{s}']['masked_mse'] for s in (42,7,123)],ddof=1)),
        A_over_telea_reduction_percent=float(100*(1-av.mean()/tv.mean())),
        A_over_telea_reduction_bootstrap95=np.percentile(100*(1-av[draws].mean(1)/tv[draws].mean(1)),[2.5,97.5]).tolist(),
        known_mask_A_over_telea_reduction_percent=known['seed_summary']['reduction_percent_mean'])
    compare(summary['seed_summary'],expected,'Seed averages')
    close(summary['missed_error_floor']['masked_mse'],means['input']['missed_damage_mse_contribution'],'Missed floor')
    close(summary['missed_error_floor']['percent_of_input_damaged_error'],100*means['input']['missed_damage_mse_contribution']/means['input']['masked_mse'],'Missed error percent')
    for path,digest in {**p['files_sha256'],**p['input_files_sha256']}.items():
        require(sha(local(path))==digest,'Changed during audit: '+path)
    return dict(status='passed',at=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(OUT/'protocol.json'),
        records_sha256=sha(OUT/'evaluation_records.json'),summary_sha256=sha(OUT/'evaluation_summary.json'),
        prediction_sha256=sha(OUT/'prediction_records.json'),detection_sha256=sha(OUT/'detection_records.json'),
        verification_script_sha256=sha(Path(__file__)),independently_scored_records=810,
        regenerated_Telea=162,threshold_reconstructions=162,detector_replays=detector_forwards,
        independent_A_forwards=head_forwards,empty_mask_checks=empty_checks,
        source_severity_seed_aggregates_bootstraps_gates_and_failures_verified=True,
        frozen_inputs_checkpoints_and_prior_results_unchanged=True,sealed_test_images_read=0,
        limitations='All saved final pixels scored independently. Detector18 replays reuse frozen network/loader with separate preprocessing. Functional A equations checked on fixed sources only; same SSIM library.')


if __name__=='__main__':
    result=verify()
    (OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False),flush=True)
