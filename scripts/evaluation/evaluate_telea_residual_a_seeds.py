"""Frozen CPU evaluation of the two new A seeds and reused seed42/baselines."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime,timedelta,timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from scripts.evaluation import confirm_telea_residual_a as base

OUT=ROOT/'artifacts/evaluations/telea_residual_a_seeds_20261019'
CONFIRM=base.OUT
PRIOR=base.PRIOR
NEW_SEEDS=(7,123)
SEEDS=(7,42,123)
METHODS=('input','telea','A_seed7','A_seed42','A_seed123')
LEVELS=base.LEVELS
METRICS=base.METRICS
read,write,sha,local,relative,require=base.read,base.write,base.sha,base.local,base.relative,base.require


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def check_protocol():
    p=read(OUT/'protocol.json')
    require(sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip(),'Protocol changed')
    for path,digest in p['files_sha256'].items():
        require(sha(local(path))==digest,f'Frozen source changed: {path}')
    for name,version in p['runtime']['versions'].items():
        require(importlib.metadata.version(name)==version,'Runtime changed')
    require(sys.version.split()[0]==p['runtime']['python'],'Python version changed')
    return p


def freeze():
    p=check_protocol()
    require(not (OUT/'evaluation_freeze.json').exists(),'Evaluation already frozen')
    pre=read(OUT/'preflight.json')
    require(pre['status']=='passed' and pre['protocol_sha256']==sha(OUT/'protocol.json'),'Training preflight absent')
    files={relative(OUT/'preflight.json'):sha(OUT/'preflight.json')}
    checkpoints={}
    for seed in NEW_SEEDS:
        path=OUT/f'seed{seed}/training_summary.json'
        s=read(path)
        require(s['status']=='complete' and s['training_seed']==seed and s['optimizer_steps']==1500
            and s['microsteps_completed']==6000 and s['skipped_updates']==0 and s['all_finite'],'Training incomplete')
        require(s['protocol_sha256']==sha(OUT/'protocol.json') and s['preflight_sha256']==sha(OUT/'preflight.json'),'Training provenance changed')
        require(s['parameters']==p['runs'][str(seed)]['parameters'],'Training parameters differ')
        require(sha(local(s['checkpoint_path']))==s['checkpoint_sha256'],'Checkpoint changed')
        trace=OUT/f'seed{seed}/microsteps.jsonl'
        require(sha(trace)==s['trace_sha256'],'Training trace changed')
        for asset in (path,trace,local(s['checkpoint_path'])):
            files[relative(asset)]=sha(asset)
        checkpoints[str(seed)]=dict(path=s['checkpoint_path'],sha256=s['checkpoint_sha256'])
    checkpoints['42']=read(CONFIRM/'protocol.json')['checkpoint']
    files[checkpoints['42']['path']]=checkpoints['42']['sha256']
    for record in read(CONFIRM/'evaluation_records.json'):
        for asset in record['outputs'].values():
            require(sha(local(asset['path']))==asset['sha256'],'Reusable image changed')
            files[asset['path']]=asset['sha256']
    for path in (Path(__file__),ROOT/'scripts/evaluation/verify_telea_residual_a_seeds.py',
                 ROOT/'scripts/evaluation/verify_telea_residual_a_confirmation.py'):
        files[relative(path)]=sha(path)
    frozen=dict(at=stamp(),protocol_sha256=sha(OUT/'protocol.json'),checkpoints=checkpoints,files_sha256=files,
        device='cpu',threads=4,deterministic_algorithms=True,metrics=list(METRICS),
        records=810,new_A_predictions=324,reused_records=486,no_checkpoint_or_parameter_selection=True)
    write(OUT/'evaluation_freeze.json',frozen)
    (OUT/'evaluation_freeze.sha256').write_text(sha(OUT/'evaluation_freeze.json')+'\n',encoding='ascii')
    print(json.dumps(dict(status='frozen',evaluation_freeze_sha256=sha(OUT/'evaluation_freeze.json'))),flush=True)


def check_freeze():
    p=check_protocol()
    e=read(OUT/'evaluation_freeze.json')
    require(sha(OUT/'evaluation_freeze.json')==(OUT/'evaluation_freeze.sha256').read_text().strip(),'Evaluation freeze changed')
    require(e['protocol_sha256']==sha(OUT/'protocol.json'),'Wrong evaluation protocol')
    for path,digest in e['files_sha256'].items():
        require(sha(local(path))==digest,f'Frozen evaluation file changed: {path}')
    return p,e


def evaluate():
    import torch
    from PIL import Image
    from photo_revival.telea_residual_pilot import load_head
    p,e=check_freeze()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    digest=sha(OUT/'evaluation_freeze.json')
    old=read(CONFIRM/'evaluation_records.json')
    telea={r['id']:r for r in old if r['method']=='telea'}
    records=[]
    for record in old:
        method='A_seed42' if record['method']=='A' else record['method']
        records.append(dict(record,method=method,training_seed=42 if method=='A_seed42' else None,
            inference_seed=None,protocol_sha256=sha(OUT/'protocol.json'),evaluation_freeze_sha256=digest,
            reused_from=dict(path=relative(CONFIRM/'evaluation_records.json'),sha256=sha(CONFIRM/'evaluation_records.json'),
                original_method=record['method'],original_protocol_sha256=record['protocol_sha256']),
            checkpoint_sha256=e['checkpoints']['42']['sha256'] if method=='A_seed42' else None))
    for seed in NEW_SEEDS:
        ck=e['checkpoints'][str(seed)]
        state=torch.load(local(ck['path']),map_location='cpu',weights_only=True)
        require(state['arm']=='A' and state['training_seed']==seed and state['protocol_sha256']==sha(OUT/'protocol.json'),'Wrong checkpoint')
        model=load_head(local(ck['path']),'cpu')
        started=time.perf_counter()
        for index,row in enumerate(p['confirmation_samples'],1):
            directory=OUT/'predictions'/f'seed{seed}'/row['id']
            record_path=directory/'record.json'
            if record_path.exists():
                saved=read(record_path)
                require(saved['evaluation_freeze_sha256']==digest and saved['training_seed']==seed and saved['id']==row['id'],'Stale evaluation record')
                for asset in saved['outputs'].values():
                    require(sha(local(asset['path']))==asset['sha256'],'Saved image changed')
                records.append(saved)
                continue
            degraded=base.picture(local(row['degraded_path']))
            mask=base.picture(local(row['mask_path']),True)
            telea_image=base.picture(local(telea[row['id']]['outputs']['writeback']['path']))
            result,raw,stats=base.head_prediction(model,degraded,telea_image,mask)
            clean=base.picture(local(row['clean_path']))
            metrics=base.score(clean,result,degraded,mask)
            require(metrics['outside_changed_pixels']==0,'Output changed outside support')
            directory.mkdir(parents=True,exist_ok=True)
            Image.fromarray(result).save(directory/'A.png','PNG')
            Image.fromarray(raw).save(directory/'A_raw.png','PNG')
            record=dict(id=row['id'],source_id=row['source_id'],level=row['level'],method=f'A_seed{seed}',
                training_seed=seed,inference_seed=None,seed=None,protocol_sha256=sha(OUT/'protocol.json'),
                evaluation_freeze_sha256=digest,checkpoint_sha256=ck['sha256'],reused_from=None,
                primary_metrics=metrics,raw_metrics=base.score(clean,raw,degraded,mask),stats=stats,
                outputs=dict(writeback=base.image_record(directory/'A.png'),raw_native=base.image_record(directory/'A_raw.png')),
                data_hashes={role:row[role+'_sha256'] for role in ('clean','degraded','mask')})
            write(record_path,record)
            records.append(record)
            if index%18==0 or index==162:
                print(json.dumps(dict(seed=seed,pairs=index,total=162,elapsed_seconds=round(time.perf_counter()-started,1))),flush=True)
        del model,state
    require(len(records)==810 and len({(r['id'],r['method']) for r in records})==810,'Incomplete result matrix')
    check_freeze()
    write(OUT/'evaluation_records.json',records)
    summarize(p,records)


def summarize(p,records):
    import numpy as np
    groups=defaultdict(list)
    for r in records:
        groups[(r['source_id'],r['method'])].append(r['primary_metrics'])
    source_metrics=[]
    for (source,method),values in sorted(groups.items()):
        require(len(values)==3,'Wrong source aggregation')
        source_metrics.append(dict(source_id=source,method=method,**{k:base.average(values,k) for k in METRICS}))
    means={m:{k:base.average([r for r in source_metrics if r['method']==m],k) for k in METRICS} for m in METHODS}
    by_level={level:{m:{k:base.average([r['primary_metrics'] for r in records if r['method']==m and r['level']==level],k)
        for k in METRICS} for m in METHODS} for level in LEVELS}
    source_lookup={(r['source_id'],r['method']):r for r in source_metrics}
    lookup={(r['id'],r['method']):r for r in records}
    sources=sorted({r['source_id'] for r in source_metrics})
    draws=np.random.default_rng(20261019).integers(0,54,size=(10000,54))
    contrasts={}
    gates={}
    all_losses=[]
    all_source_losses=[]
    for seed in SEEDS:
        method=f'A_seed{seed}'
        a=np.array([source_lookup[(s,method)]['masked_mse'] for s in sources])
        for baseline in ('telea','input'):
            b=np.array([source_lookup[(s,baseline)]['masked_mse'] for s in sources])
            reduction=100*(1-a.mean()/b.mean())
            item=dict(source_wins=int((a<b).sum()),source_ties=int((a==b).sum()),sources=54,
                masked_mse_delta=float((a-b).mean()),reduction_percent=float(reduction),
                median_source_reduction_percent=float(np.median(100*(1-a/b))),
                delta_bootstrap95=np.quantile((a-b)[draws].mean(1),[.025,.975]).tolist(),
                reduction_bootstrap95=np.quantile(100*(1-a[draws].mean(1)/b[draws].mean(1)),[.025,.975]).tolist())
            case_losses=[]
            wins_by_level={level:0 for level in LEVELS}
            for row in p['confirmation_samples']:
                av=lookup[(row['id'],method)]['primary_metrics']['masked_mse']
                bv=lookup[(row['id'],baseline)]['primary_metrics']['masked_mse']
                if av<bv:
                    wins_by_level[row['level']]+=1
                if av>bv:
                    case_losses.append(dict(training_seed=seed,baseline=baseline,id=row['id'],source_id=row['source_id'],
                        level=row['level'],A_masked_mse=av,baseline_masked_mse=bv,delta=av-bv,increase_percent=100*(av/bv-1)))
            item.update(pair_wins=sum(wins_by_level.values()),pair_losses=len(case_losses),pairs=162,
                pair_ties=162-sum(wins_by_level.values())-len(case_losses),wins_by_level=wins_by_level)
            contrasts[f'{method}_vs_{baseline}']=item
            all_losses.extend(case_losses)
            for index,source in enumerate(sources):
                if a[index]>b[index]:
                    all_source_losses.append(dict(training_seed=seed,baseline=baseline,source_id=source,
                        A_masked_mse=float(a[index]),baseline_masked_mse=float(b[index]),delta=float(a[index]-b[index])))
        av,bv=means[method],means['telea']
        against=contrasts[f'{method}_vs_telea']
        clauses=dict(A_vs_telea_at_least5pct=against['reduction_percent']>=5,
            A_wins_at_least36_of54=against['source_wins']>=36,
            full_mse_no_worse_than_telea=av['full_mse']<=bv['full_mse'],
            full_mse_no_worse_than_input=av['full_mse']<=means['input']['full_mse'],
            inner_boundary_mae_no_worse=av['inner_boundary_mae']<=bv['inner_boundary_mae'],
            outside_pixels_unchanged=all(r['primary_metrics']['outside_changed_pixels']==0 for r in records if r['method']==method))
        gates[str(seed)]=dict(status='passed' if all(clauses.values()) else 'not_passed',clauses=clauses)
    seed_means=[means[f'A_seed{s}']['masked_mse'] for s in SEEDS]
    gains=[contrasts[f'A_seed{s}_vs_telea']['reduction_percent'] for s in SEEDS]
    all_seed_means={k:float(np.mean([means[f'A_seed{s}'][k] for s in SEEDS])) for k in METRICS}
    mean_source=np.array([np.mean([source_lookup[(source,f'A_seed{s}')]['masked_mse'] for s in SEEDS]) for source in sources])
    baseline=np.array([source_lookup[(source,'telea')]['masked_mse'] for source in sources])
    all_seed_summary=dict(metric_means=all_seed_means,masked_mse_seed_sample_sd=float(np.std(seed_means,ddof=1)),
        masked_mse_seed_range=[min(seed_means),max(seed_means)],reduction_percent_mean=float(np.mean(gains)),
        reduction_percent_seed_sample_sd=float(np.std(gains,ddof=1)),reduction_percent_seed_range=[min(gains),max(gains)],
        source_wins_after_seed_metric_average=int((mean_source<baseline).sum()),
        source_bootstrap_reduction95=np.quantile(100*(1-mean_source[draws].mean(1)/baseline[draws].mean(1)),[.025,.975]).tolist(),
        interpretation='Arithmetic average of metrics across3 fitted seeds, not predictions; bootstrap resamples54sources, conditional on these3seeds')
    prior_ids={r['id'] for r in p['evaluation']['prior_Telea_failures']}
    prior_input_ids={r['id'] for r in p['evaluation']['prior_input_failures'] if r['A']>r['input']}
    tracked=[]
    union_ids=prior_ids|prior_input_ids|{r['id'] for r in all_losses}
    for row in p['confirmation_samples']:
        if row['id'] not in union_ids:
            continue
        values={m:lookup[(row['id'],m)]['primary_metrics']['masked_mse'] for m in METHODS}
        tracked.append(dict(id=row['id'],source_id=row['source_id'],level=row['level'],masked_mse=values,
            prior_seed42_Telea_failure=row['id'] in prior_ids,prior_seed42_input_failure=row['id'] in prior_input_ids,
            worse_than_telea_seeds=[s for s in SEEDS if values[f'A_seed{s}']>values['telea']],
            worse_than_input_seeds=[s for s in SEEDS if values[f'A_seed{s}']>values['input']]))
    recurrence=dict(prior_Telea_failures=len(prior_ids),prior_input_failures=len(prior_input_ids),
        prior_Telea_failures_repeated_all3=sum(r['prior_seed42_Telea_failure'] and len(r['worse_than_telea_seeds'])==3 for r in tracked),
        prior_input_failures_repeated_all3=sum(r['prior_seed42_input_failure'] and len(r['worse_than_input_seeds'])==3 for r in tracked),
        any_seed_Telea_failure_pairs=len({r['id'] for r in all_losses if r['baseline']=='telea'}),
        any_seed_input_failure_pairs=len({r['id'] for r in all_losses if r['baseline']=='input'}),cases=tracked)
    summary=dict(status='complete',at=stamp(),protocol_sha256=sha(OUT/'protocol.json'),
        evaluation_freeze_sha256=sha(OUT/'evaluation_freeze.json'),sources=54,pairs=162,records=810,
        seeds=list(SEEDS),new_predictions=324,reused_records=486,means=means,by_level=by_level,
        source_metrics=source_metrics,contrasts=contrasts,gates=gates,
        overall_gate='passed' if all(g['status']=='passed' for g in gates.values()) else 'not_passed',
        seed_summary=all_seed_summary,case_losses=all_losses,source_losses=all_source_losses,
        failure_recurrence=recurrence,limits=p['limits'])
    write(OUT/'evaluation_summary.json',summary)
    write(OUT/'failure_recurrence.json',recurrence)
    with (OUT/'per_image.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['id','source_id','level','method','training_seed',*METRICS]);writer.writeheader()
        for r in records:
            writer.writerow({**{k:r[k] for k in ('id','source_id','level','method','training_seed')},**{k:r['primary_metrics'][k] for k in METRICS}})
    with (OUT/'per_source.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['source_id','method',*METRICS]);writer.writeheader();writer.writerows(source_metrics)
    print(json.dumps(dict(status='complete',overall_gate=summary['overall_gate'],seed_summary=all_seed_summary,
        per_seed={str(seed):contrasts[f'A_seed{seed}_vs_telea'] for seed in SEEDS})),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--freeze',action='store_true')
    action.add_argument('--evaluate',action='store_true')
    args=parser.parse_args()
    freeze() if args.freeze else evaluate()
