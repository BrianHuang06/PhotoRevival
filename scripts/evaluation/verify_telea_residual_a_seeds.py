"""Independent training trace and saved-pixel audit of A seed replication.

No new trainer, evaluator, project model, data loader or scoring helper imported.
Reused records remain bound to their prior independent audit; new scores are
recomputed using the earlier independent integer-pixel metric implementation.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime,timedelta,timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
os.environ['CUDA_VISIBLE_DEVICES']='-1'
OUT=ROOT/'artifacts/evaluations/telea_residual_a_seeds_20261019'
CONFIRM=ROOT/'artifacts/evaluations/telea_residual_a_confirmation_20261019'
PRIOR=ROOT/'artifacts/evaluations/telea_residual_pilot_20261018'
SEEDS=(7,42,123)
METHODS=('input','telea','A_seed7','A_seed42','A_seed123')
LEVELS=('light','medium','heavy')
METRICS=('full_mse','masked_mse','masked_mae','inner_boundary_mae','full_psnr_db',
         'masked_psnr_db','full_ssim','outside_change_mae')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024**2),b''):
            h.update(chunk)
    return h.hexdigest()


def local(path):
    p=(ROOT/path).resolve()
    p.relative_to(ROOT.resolve())
    return p


def require(value,message):
    if not value:
        raise AssertionError(message)


def close(actual,expected,message):
    if actual is None or expected is None:
        require(actual is None and expected is None,message)
    else:
        require(math.isclose(float(actual),float(expected),rel_tol=1e-10,abs_tol=1e-8),f'{message}: {actual} != {expected}')


def signature(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def picture(path,mask=False):
    import numpy as np
    from PIL import Image
    with Image.open(path) as image:
        require(image.size==(512,512),'Image dimensions differ')
        return np.array(image.convert('L' if mask else 'RGB'))


def audit_training(p):
    import numpy as np
    import torch
    from scripts.evaluation.verify_telea_residual_pilot import tensor_sha,state_sha
    expected_parameters=read(PRIOR/'training_freeze.json')['config']['parameters']
    training=sorted(p['training_samples'],key=lambda r:r['id'])
    require(len(training)==192 and len({r['source_id'] for r in training})==64,'Training population differs')
    for key in ('source_id','content_group'):
        require(not({r[key] for r in training}&{r[key] for r in p['confirmation_samples']}),'Train/validation overlap')
    pre=read(OUT/'preflight.json')
    require(pre['status']=='passed' and pre['seed42_training_parity_microsteps']==12 and pre['no_preflight_weights_reused'],'Preflight missing')
    by_id={r['id']:r for r in training}
    fingerprints={}
    zero_sha=tensor_sha(torch.zeros((7,512,512)))
    result=[]
    for seed in (7,123):
        r=p['runs'][str(seed)]
        require(r['parameters']==dict(expected_parameters,seed=seed),'Changed training parameters beyond seed')
        plan=[]
        epoch=0
        while len(plan)<6000:
            order=list(training)
            random.Random(seed+epoch).shuffle(order)
            for row in order:
                step=len(plan)+1
                plan.append(dict(microstep=step,epoch=epoch,sample_id=row['id'],
                    flip=random.Random(f'pixel-fusion-v1|{seed}|{step}|flip').random()<.5))
                if len(plan)==6000:
                    break
            epoch+=1
        require(plan==read(local(r['schedule_path'])),'Frozen sampling schedule differs')
        summary=read(OUT/f'seed{seed}/training_summary.json')
        require(summary['status']=='complete' and summary['all_finite'] and summary['skipped_updates']==0,'Training failed')
        require(summary['optimizer_steps']==1500 and summary['microsteps_completed']==6000,'Wrong training budget')
        require(summary['training_seed']==seed and summary['protocol_sha256']==sha(OUT/'protocol.json'),'Training provenance mismatch')
        require(summary['preflight_sha256']==sha(OUT/'preflight.json'),'Preflight changed')
        trace_path=OUT/f'seed{seed}/microsteps.jsonl'
        require(sha(trace_path)==summary['trace_sha256'],'Training trace changed')
        trace=[json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines()]
        require(len(trace)==6000,'Missing microstep records')
        for expected,actual in zip(plan,trace):
            common=actual['common']
            require({k:common[k] for k in expected}==expected,'Actual sampling differs from frozen seed')
            key=(expected['sample_id'],expected['flip'])
            if key not in fingerprints:
                row=by_id[key[0]]
                d=picture(local(row['degraded_path'])).astype(np.float32)
                c=picture(local(row['clean_path'])).astype(np.float32)
                mask=picture(local(row['mask_path']),True)>0
                record=read(PRIOR/'telea'/row['id']/'record.json')
                telea=picture(local(record['outputs']['writeback']['path'])).astype(np.float32)
                tensors={'degraded_sha256':torch.from_numpy(d/127.5-1).permute(2,0,1),
                    'telea_sha256':torch.from_numpy(telea/127.5-1).permute(2,0,1),
                    'target_sha256':torch.from_numpy(c/255).permute(2,0,1),
                    'mask_sha256':torch.from_numpy(mask.astype(np.float32))[None]}
                fingerprints[key]={name:tensor_sha(value.flip(-1) if key[1] else value) for name,value in tensors.items()}
            require(all(common[k]==v for k,v in fingerprints[key].items()),'Training trace pixels do not match source files')
            require(signature(common)==actual['common_sha256'],'Bad microstep signature')
            require(actual['sd_feature_sha256']==zero_sha and actual['max_sd_input_weight_gradient']==0,'A uses nonzero SD features/gradients')
            require(math.isfinite(actual['loss']) and actual['loss']>=0,'Invalid training loss')
            index=expected['microstep']
            if index%4:
                require(actual['update'] is None,'Unexpected optimizer update')
            else:
                update=actual['update']
                step=index//4
                require(update['step']==step,'Optimizer step mismatch')
                t=step-1
                rate=2e-4*(t/50 if t<50 else (1+math.cos(math.pi*(t-50)/1450))/2)
                close(update['learning_rate'],rate,'Learning rate mismatch')
                require(math.isfinite(update['gradient_norm_before_clip']),'Nonfinite gradient')
        close(summary['mean_loss'],sum(t['loss'] for t in trace)/6000,'Training mean loss')
        initial=torch.load(local(r['initial_path']),weights_only=True,map_location='cpu')['model_state']
        require(state_sha(initial)==r['initial_state_sha256']==summary['initial_state_sha256'],'Initial fingerprint differs')
        require(not bool(initial['output.weight'].any()) and not bool(initial['output.bias'].any()),'Initial residual is nonzero')
        require(sha(local(summary['checkpoint_path']))==summary['checkpoint_sha256'],'Final checkpoint changed')
        final=torch.load(local(summary['checkpoint_path']),weights_only=True,map_location='cpu')
        require(final['training_seed']==seed and final['arm']=='A' and final['optimizer_steps']==1500,'Wrong saved checkpoint')
        require(state_sha(final['model_state'])==summary['final_state_sha256']!=state_sha(initial),'Final weights differ or never changed')
        require(all(bool(torch.isfinite(t).all()) for t in final['model_state'].values()),'Nonfinite final weights')
        result.append(dict(training_seed=seed,verified_microsteps=6000,verified_optimizer_updates=1500,
            final_state_sha256=summary['final_state_sha256'],checkpoint_sha256=summary['checkpoint_sha256']))
        print(json.dumps(dict(training_audit_seed=seed,status='passed',microsteps=6000)),flush=True)
    require(p['runs']['7']['initial_state_sha256']!=p['runs']['123']['initial_state_sha256'],'New seeds share initialization')
    return result


def audit_metrics(p,e,records):
    import cv2
    import numpy as np
    import torch
    from scripts.evaluation.verify_telea_residual_a_confirmation import independent_metrics
    from scripts.evaluation.verify_telea_residual_pilot import independent_head_forward
    previous=read(CONFIRM/'verification.json')
    require(previous['status']=='passed' and previous['records_sha256']==sha(CONFIRM/'evaluation_records.json'),'Reused metric audit changed')
    original={(r['id'],r['method']):r for r in read(CONFIRM/'evaluation_records.json')}
    lookup={(r['id'],r['method']):r for r in records}
    require(len(records)==810 and len(lookup)==810,'Duplicate or missing records')
    expected={(row['id'],method) for row in p['confirmation_samples'] for method in METHODS}
    require(set(lookup)==expected,'Incorrect evaluation matrix')
    states={seed:torch.load(local(e['checkpoints'][str(seed)]['path']),weights_only=True,map_location='cpu')['model_state'] for seed in (7,123)}
    forwards=[]
    new_metrics=0
    reuse_count=0
    selected=set(p['evaluation']['prior_visual_sources'])
    for index,row in enumerate(p['confirmation_samples'],1):
        degraded=picture(local(row['degraded_path']))
        clean=picture(local(row['clean_path']))
        mask=picture(local(row['mask_path']),True)
        support=mask>0
        require(np.isin(mask,[0,255]).all() and support.any(),'Mask is not nonempty binary')
        require(np.array_equal(clean[~support],degraded[~support]),'Original data differ outside damage')
        telea=cv2.inpaint(degraded,mask,3,cv2.INPAINT_TELEA)
        require(np.array_equal(telea,picture(local(lookup[(row['id'],'telea')]['outputs']['writeback']['path']))),'Telea differs')
        for method in METHODS:
            record=lookup[(row['id'],method)]
            require(record['source_id']==row['source_id'] and record['level']==row['level'],'Record identity differs')
            require(record['protocol_sha256']==sha(OUT/'protocol.json') and record['evaluation_freeze_sha256']==sha(OUT/'evaluation_freeze.json'),'Record provenance differs')
            require(record['inference_seed'] is None,'Deterministic inference was replicated as a random draw')
            require(record['data_hashes']=={role:row[role+'_sha256'] for role in ('clean','degraded','mask')},'Input provenance differs')
            for asset in record['outputs'].values():
                require(sha(local(asset['path']))==asset['sha256'],'Output changed')
            if method in ('input','telea','A_seed42'):
                old=original[(row['id'],'A' if method=='A_seed42' else method)]
                for key in ('outputs','primary_metrics','raw_metrics','stats'):
                    require(record[key]==old[key],'Reused evidence differs from independently verified original')
                require(record['reused_from']['sha256']==previous['records_sha256'],'Reused source binding differs')
                require(record['training_seed']==(42 if method=='A_seed42' else None),'Wrong reused seed')
                reuse_count+=1
                continue
            seed=int(method.removeprefix('A_seed'))
            require(record['training_seed']==seed and record['checkpoint_sha256']==e['checkpoints'][str(seed)]['sha256'],'Wrong new seed/checkpoint')
            result=picture(local(record['outputs']['writeback']['path']))
            raw=picture(local(record['outputs']['raw_native']['path']))
            require(np.array_equal(result,np.where(support[...,None],raw,degraded)),'Writeback differs')
            for pixels,key in ((result,'primary_metrics'),(raw,'raw_metrics')):
                values=independent_metrics(clean,pixels,degraded,mask)
                for name,value in values.items():
                    close(record[key][name],value,'Independent '+key+':'+name)
            require(record['primary_metrics']['outside_changed_pixels']==0,'Changed normal pixels')
            new_metrics+=1
            if row['source_id'] in selected:
                x=torch.cat((torch.from_numpy(degraded.astype(np.float32)/127.5-1).permute(2,0,1),
                    torch.from_numpy(telea.astype(np.float32)/127.5-1).permute(2,0,1),
                    torch.from_numpy(support.astype(np.float32))[None],torch.zeros((7,512,512))),0)
                with torch.inference_mode():
                    value=independent_head_forward(x[None],states[seed])
                quantized=np.clip(np.rint(value[0].permute(1,2,0).numpy()*255),0,255).astype(np.uint8)
                require(np.array_equal(quantized,raw),'Independent A forward differs')
                require(hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()==record['stats']['input_tensor_sha256'],'Input tensor differs')
                forwards.append(dict(training_seed=seed,id=row['id']))
        if index%27==0:
            print(json.dumps(dict(verified_pairs=index,total=162,new_record_metrics=new_metrics)),flush=True)
    require(new_metrics==324 and reuse_count==486 and len(forwards)==36,'Wrong audit coverage')
    return dict(new_records_independently_scored=new_metrics,new_raw_images_independently_scored=new_metrics,
        reused_records_bound_to_prior_audit=reuse_count,Telea_regenerations=162,independent_head_forwards=forwards)


def audit_summary(p,records,summary):
    import numpy as np
    require(summary['status']=='complete' and summary['sources']==54 and summary['pairs']==162 and summary['records']==810,'Wrong summary scope')
    lookup={(r['id'],r['method']):r['primary_metrics'] for r in records}
    by_source=defaultdict(list)
    for record in records:
        by_source[(record['source_id'],record['method'])].append(record)
    sources=sorted({r['source_id'] for r in records})
    means={}
    source_means={}
    for (source,method),values in by_source.items():
        require(len(values)==3 and {r['level'] for r in values}==set(LEVELS),'Source lacks one severity')
        source_means[(source,method)]={k:sum(r['primary_metrics'][k] for r in values)/3 for k in METRICS}
    reported_sources={(r['source_id'],r['method']):r for r in summary['source_metrics']}
    require(set(reported_sources)==set(source_means),'Wrong source summaries')
    for key,values in source_means.items():
        for metric in METRICS:
            close(values[metric],reported_sources[key][metric],'Source mean')
    for method in METHODS:
        means[method]={k:sum(source_means[(s,method)][k] for s in sources)/54 for k in METRICS}
        for k in METRICS:
            close(summary['means'][method][k],means[method][k],'Overall mean')
        for level in LEVELS:
            values=[r['primary_metrics'] for r in records if r['method']==method and r['level']==level]
            require(len(values)==54,'Wrong severity count')
            for k in METRICS:
                close(summary['by_level'][level][method][k],sum(r[k] for r in values)/54,'Severity mean')
    draws=np.random.default_rng(20261019).integers(0,54,size=(10000,54))
    expected_losses=[]
    expected_source_losses=[]
    gates={}
    gains=[]
    for seed in SEEDS:
        method=f'A_seed{seed}'
        a=np.array([source_means[(s,method)]['masked_mse'] for s in sources])
        for baseline in ('telea','input'):
            b=np.array([source_means[(s,baseline)]['masked_mse'] for s in sources])
            r=summary['contrasts'][f'{method}_vs_{baseline}']
            require(r['source_wins']==int(np.sum(a<b)) and r['source_ties']==int(np.sum(a==b)),'Wrong source wins/ties')
            close(r['masked_mse_delta'],np.mean(a-b),'Contrast difference')
            close(r['reduction_percent'],100*(1-a.mean()/b.mean()),'Contrast reduction')
            close(r['median_source_reduction_percent'],np.median(100*(1-a/b)),'Contrast median')
            for actual,expected in zip(r['delta_bootstrap95'],np.quantile((a-b)[draws].mean(1),[.025,.975])):
                close(actual,expected,'Source bootstrap difference')
            for actual,expected in zip(r['reduction_bootstrap95'],np.quantile(100*(1-a[draws].mean(1)/b[draws].mean(1)),[.025,.975])):
                close(actual,expected,'Source bootstrap reduction')
            wins,losses,ties=0,0,0
            level_wins={level:0 for level in LEVELS}
            for row in p['confirmation_samples']:
                av=lookup[(row['id'],method)]['masked_mse']
                bv=lookup[(row['id'],baseline)]['masked_mse']
                wins+=av<bv
                ties+=av==bv
                if av<bv:
                    level_wins[row['level']]+=1
                if av>bv:
                    losses+=1
                    expected_losses.append((seed,baseline,row['id'],av,bv))
            require((r['pair_wins'],r['pair_losses'],r['pair_ties'])==(wins,losses,ties),'Wrong per-image wins/losses/ties')
            require(r['wins_by_level']==level_wins,'Wrong level wins')
            expected_source_losses.extend((seed,baseline,s,float(av),float(bv)) for s,av,bv in zip(sources,a,b) if av>bv)
        am,bm=means[method],means['telea']
        reduction=100*(1-am['masked_mse']/bm['masked_mse'])
        gains.append(reduction)
        clauses=dict(A_vs_telea_at_least5pct=reduction>=5,
            A_wins_at_least36_of54=sum(source_means[(s,method)]['masked_mse']<source_means[(s,'telea')]['masked_mse'] for s in sources)>=36,
            full_mse_no_worse_than_telea=am['full_mse']<=bm['full_mse'],
            full_mse_no_worse_than_input=am['full_mse']<=means['input']['full_mse'],
            inner_boundary_mae_no_worse=am['inner_boundary_mae']<=bm['inner_boundary_mae'],
            outside_pixels_unchanged=all(r['primary_metrics']['outside_changed_pixels']==0 for r in records if r['method']==method))
        gates[str(seed)]=dict(status='passed' if all(clauses.values()) else 'not_passed',clauses=clauses)
    require(summary['gates']==gates,'Per-seed gate differs')
    require(summary['overall_gate']==('passed' if all(v['status']=='passed' for v in gates.values()) else 'not_passed'),'Overall gate differs')
    for key,expected in [('case_losses',expected_losses),('source_losses',expected_source_losses)]:
        id_key='id' if key=='case_losses' else 'source_id'
        actual={(r['training_seed'],r['baseline'],r[id_key]):r for r in summary[key]}
        require(len(actual)==len(summary[key])==len(expected),'Missing/duplicated failures')
        for seed,baseline,identity,av,bv in expected:
            row=actual[(seed,baseline,identity)]
            close(row['A_masked_mse'],av,'Failure A metric')
            close(row['baseline_masked_mse'],bv,'Failure baseline metric')
            close(row['delta'],av-bv,'Failure difference')
    ss=summary['seed_summary']
    seed_values=np.array([means[f'A_seed{s}']['masked_mse'] for s in SEEDS])
    close(ss['masked_mse_seed_sample_sd'],seed_values.std(ddof=1),'Training-seed SD')
    close(ss['reduction_percent_seed_sample_sd'],np.std(gains,ddof=1),'Reduction seed SD')
    close(ss['reduction_percent_mean'],np.mean(gains),'Mean reduction across seeds')
    for reported,expected in [(ss['masked_mse_seed_range'],[min(seed_values),max(seed_values)]),
                               (ss['reduction_percent_seed_range'],[min(gains),max(gains)])]:
        for av,bv in zip(reported,expected):
            close(av,bv,'Training seed range')
    for k in METRICS:
        close(ss['metric_means'][k],sum(means[f'A_seed{s}'][k] for s in SEEDS)/3,'Mean seed metric')
    source_average=np.array([sum(source_means[(s,f'A_seed{seed}')]['masked_mse'] for seed in SEEDS)/3 for s in sources])
    baseline=np.array([source_means[(s,'telea')]['masked_mse'] for s in sources])
    require(ss['source_wins_after_seed_metric_average']==int((source_average<baseline).sum()),'Seed-averaged source wins')
    for av,bv in zip(ss['source_bootstrap_reduction95'],np.quantile(100*(1-source_average[draws].mean(1)/baseline[draws].mean(1)),[.025,.975])):
        close(av,bv,'Seed-averaged source bootstrap')
    audit_recurrence(p,lookup,summary,expected_losses)


def audit_recurrence(p,lookup,summary,losses):
    expected_ids={row['id'] for row in p['evaluation']['prior_Telea_failures']}
    input_ids={row['id'] for row in p['evaluation']['prior_input_failures'] if row['A']>row['input']}
    rec=summary['failure_recurrence']
    require(read(OUT/'failure_recurrence.json')==rec,'Separate recurrence file differs')
    require(rec['prior_Telea_failures']==len(expected_ids) and rec['prior_input_failures']==len(input_ids),'Prior failure counts differ')
    cases={r['id']:r for r in rec['cases']}
    union=expected_ids|input_ids|{r[2] for r in losses}
    require(set(cases)==union and len(cases)==len(rec['cases']),'Missing recurrence cases')
    repeat_T=0
    repeat_I=0
    for identity,row in cases.items():
        values={m:lookup[(identity,m)]['masked_mse'] for m in METHODS}
        for key,value in values.items():
            close(row['masked_mse'][key],value,'Recurrence metric')
        require(row['prior_seed42_Telea_failure']==(identity in expected_ids),'Prior Telea failure flag')
        require(row['prior_seed42_input_failure']==(identity in input_ids),'Prior input failure flag')
        for baseline,key in [('telea','worse_than_telea_seeds'),('input','worse_than_input_seeds')]:
            seeds=[seed for seed in SEEDS if values[f'A_seed{seed}']>values[baseline]]
            require(row[key]==seeds,'Recurrence seeds differ')
        repeat_T+=identity in expected_ids and len(row['worse_than_telea_seeds'])==3
        repeat_I+=identity in input_ids and len(row['worse_than_input_seeds'])==3
    require(rec['prior_Telea_failures_repeated_all3']==repeat_T and rec['prior_input_failures_repeated_all3']==repeat_I,'Failure repeat count')
    for baseline,key in [('telea','any_seed_Telea_failure_pairs'),('input','any_seed_input_failure_pairs')]:
        require(rec[key]==len({r[2] for r in losses if r[1]==baseline}),'Failure union count')


def main():
    import torch
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    p=read(OUT/'protocol.json')
    e=read(OUT/'evaluation_freeze.json')
    require(sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip(),'Protocol checksum mismatch')
    require(sha(OUT/'evaluation_freeze.json')==(OUT/'evaluation_freeze.sha256').read_text().strip(),'Evaluation checksum mismatch')
    require(e['protocol_sha256']==sha(OUT/'protocol.json'),'Evaluation protocol mismatch')
    for name,version in p['runtime']['versions'].items():
        require(importlib.metadata.version(name)==version,'Runtime mismatch')
    files={**p['files_sha256'],**e['files_sha256']}
    for path,digest in files.items():
        require(sha(local(path))==digest,'Frozen input changed: '+path)
    training=audit_training(p)
    records=read(OUT/'evaluation_records.json')
    summary=read(OUT/'evaluation_summary.json')
    require(summary['protocol_sha256']==sha(OUT/'protocol.json') and summary['evaluation_freeze_sha256']==sha(OUT/'evaluation_freeze.json'),'Summary identity differs')
    pixels=audit_metrics(p,e,records)
    audit_summary(p,records,summary)
    for path,digest in files.items():
        require(sha(local(path))==digest,'Frozen input changed during verification: '+path)
    return dict(status='passed',at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        protocol_sha256=sha(OUT/'protocol.json'),evaluation_freeze_sha256=sha(OUT/'evaluation_freeze.json'),
        records_sha256=sha(OUT/'evaluation_records.json'),summary_sha256=sha(OUT/'evaluation_summary.json'),
        verification_script_sha256=sha(Path(__file__)),training=training,pixel_audit=pixels,
        source_severity_seed_aggregates_verified=True,source_bootstraps_and_all_gates_verified=True,
        all_failure_and_recurrence_lists_verified=True,input_and_checkpoint_hashes_unchanged=True,
        sealed_test_images_read=0,
        limits='All324 new saved outputs and raw metrics independently recomputed;486 reused records bound to prior passed audit. Independent head forwards cover36 preselected images. Same SSIM library as evaluator; no full training replay.')


if __name__=='__main__':
    try:
        result=main()
    except Exception as error:
        result=dict(status='failed',error=str(error),traceback=traceback.format_exc())
        (OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        raise
    (OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result),flush=True)
