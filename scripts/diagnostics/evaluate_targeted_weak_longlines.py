"""Frozen two-arm development evaluation and Telea guards for170-slot data pilot."""
from __future__ import annotations
import argparse
import io
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from scripts.training import pilot_targeted_weak_longlines as train
from scripts.diagnostics import diagnose_r2_miss_geometry as geo
from scripts.diagnostics import audit_scratch_coverage as audit
previous=geo.previous
base,read,sha,digest=train.base,train.read,train.sha,train.digest
OUT=train.OUT
ARMS=('control','weak');MODES=('selected','common077')
write=train.write


def save_npz(name,**arrays):
    data=io.BytesIO();np.savez_compressed(data,**arrays);payload=data.getvalue();train.disk_check(len(payload))
    f=OUT/name;assert not f.exists();f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(payload)


def evaluate():
    import torch
    p=train.frozen();train.old.configure();choices=read(OUT/'frozen_selections.json');cases=previous.cases(p)
    assert not (OUT/'evaluation_started.json').exists()
    write('evaluation_started.json',dict(utc=base.now(),script_sha256=sha(__file__),selections_sha256=sha(OUT/'frozen_selections.json'),
        cases=[c['id'] for c in cases],fp32=True,modes=list(MODES),model_forwards=888,score_cache=False))
    models={}
    for arm in ARMS:
        ckpt=OUT/arm/'endpoint.pt';assert sha(ckpt)==choices[arm]['checkpoint_sha256']
        models[arm]=train.old.base.previous.load_model(ckpt).eval().requires_grad_(False)
    original_r0={arm:{r['id']:r for r in read(OUT/arm/'development_records.json')} for arm in ARMS}
    baseline_masks={};records=[]
    with torch.inference_mode():
        for index,c in enumerate(cases,1):
            x,clean,y,ignore,regions=previous.inputs(c,p);variants={};saved_masks={}
            main=axis=gap=None
            if c['dataset']=='r2_withheld':
                g=geo.geometry(c['source_id'],c['width']);main=y&(g['effect']>0);axis=main&g['axis']
                f=audit.features(x,clean,main);gap=main&np.isin(f['cell'],[2,12,13,14,16,17])
            for arm in ARMS:
                score=models[arm](train.models.tensor(x,'cuda')).sigmoid()[0,0].cpu().numpy()
                assert score.dtype==np.float32 and np.isfinite(score).all();variants[arm]={}
                for mode in MODES:
                    threshold=choices[arm]['threshold'] if mode=='selected' else .77
                    mask=score>=threshold;saved_masks[arm+'_'+mode]=mask
                    value,repaired=previous.measure(x,clean,mask,y,ignore,regions)
                    if c['dataset']=='r0_controls':baseline_masks[(arm,mode,c['source_id'])]=mask.copy()
                    else:value['new_outside_vs_base']=int((mask&~baseline_masks[(arm,mode,c['source_id'])]&regions['outside']).sum())
                    if main is not None:
                        error=base.error_map(repaired,clean)
                        value['main']=dict(truth_pixels=int(main.sum()),tp=int((main&mask).sum()),axis_pixels=int(axis.sum()),
                            axis_radius1_tp=int(geo.near_axis(mask,main,axis).sum()),mse=float(error[main].mean()),
                            whole_contribution=float(error[main].sum()/error.size),gap_pixels=int(gap.sum()),gap_tp=int((gap&mask).sum()))
                    if c['dataset'].startswith('r0'):
                        ref=original_r0[arm][c['r0_id']];key=str(threshold)
                        assert (value['selected_pixels']==ref['selected'][key]) if c['dataset']=='r0_controls' else (value['counts']==ref['curve'][key])
                    variants[arm][mode]=value
            f='masks/'+c['id']+'.npz';save_npz(f,truth=y,invisible=ignore,**saved_masks)
            records.append(dict(case=c,image_digest=digest(x),truth_digest=digest(y),invisible_digest=digest(ignore),
                input_repair=base.regional(base.error_map(x,clean),regions),variants=variants,mask_file_sha256=sha(OUT/f)))
            if index%60==0:print('EVALUATED',index,'/444',flush=True)
    assert len(records)==444;write('records.json',records)
    write('execution.json',dict(status='complete',cases=444,model_forwards=888,modes=2,repair_results=1776,float_scores_saved=False,training_done_separately=True))
    print('EVALUATION COMPLETE',flush=True)


def main_aggregate(rows,arm,mode='selected'):
    per_source={}
    for sid in sorted({r['case']['source_id'] for r in rows}):
        v=[r['variants'][arm][mode]['main'] for r in rows if r['case']['source_id']==sid]
        per_source[sid]=dict(recall=sum(x['tp'] for x in v)/sum(x['truth_pixels'] for x in v),
            axis_recall=sum(x['axis_radius1_tp'] for x in v)/sum(x['axis_pixels'] for x in v),
            gap_recall=sum(x['gap_tp'] for x in v)/sum(x['gap_pixels'] for x in v))
    return dict(source_macro_recall=float(np.mean([v['recall'] for v in per_source.values()])),
        source_macro_axis_recall=float(np.mean([v['axis_recall'] for v in per_source.values()])),
        source_macro_gap_recall=float(np.mean([v['gap_recall'] for v in per_source.values()])),
        main_mse=float(np.mean([r['variants'][arm][mode]['main']['mse'] for r in rows])),per_source=per_source)


def summarize():
    train.frozen();records=read(OUT/'records.json');plan=read(OUT/'plan.json');choices=read(OUT/'frozen_selections.json')
    analysis={}
    for ds in ('r0','r1_matched','r2_withheld','r0_controls'):
        rows=[r for r in records if r['case']['dataset']==ds]
        analysis[ds]={mode:{arm:previous.aggregate(rows,arm,mode) for arm in ARMS} for mode in MODES}
        analysis[ds]['groups']={g:{a:previous.aggregate([r for r in rows if r['case']['group']==g],a,'selected') for a in ARMS} for g in sorted({r['case']['group'] for r in rows})}
        analysis[ds]['families']={g:{a:previous.aggregate([r for r in rows if r['case']['group'].startswith(g+'_')],a,'selected') for a in ARMS}
            for g in ('faint','short','broken','thick') if any(r['case']['group'].startswith(g+'_') for r in rows)}
    r2=[r for r in records if r['case']['dataset']=='r2_withheld']
    main={mode:{a:main_aggregate(r2,a,mode) for a in ARMS} for mode in MODES};analysis['r2_main']=main
    effect=main['selected']['weak']['source_macro_recall']-main['selected']['control']['source_macro_recall']
    per_source={sid:{a:main['selected'][a]['per_source'][sid]['recall'] for a in ARMS} for sid in main['selected']['control']['per_source']}
    improving=sum(v['weak']>v['control'] for v in per_source.values());checks=[]
    def guard(name,scope,c,v,direction='increase',relative=False):
        limit=plan['guardrails'][name]['max_regression']
        change=((v-c)/c if c else (0. if v==0 else 1e99)) if relative else v-c
        regression=change if direction=='increase' else -change
        checks.append(dict(name=name,scope=scope,control=c,weak=v,regression=regression,max_regression=limit,passed=regression<=limit+1e-12))
    for ds in ('r0','r1_matched','r2_withheld'):
        c,v=[analysis[ds]['selected'][arm] for arm in ARMS]
        guard('injection_precision',ds,c['pixel_precision'],v['pixel_precision'],'decrease')
        guard('injection_recall',ds,c['source_macro_recall'],v['source_macro_recall'],'decrease')
        guard('whole_repair_mse',ds,c['repair']['whole_mse'],v['repair']['whole_mse'],relative=True)
        guard('uninjected_change_mse',ds,c['repair']['outside_mse'],v['repair']['outside_mse'],relative=True)
        for family,arms in analysis[ds]['families'].items():
            guard('subgroup_recall',ds+'/'+family,arms['control']['source_macro_recall'],arms['weak']['source_macro_recall'],'decrease')
            if family=='faint':guard('faint_dataset_mse',ds,arms['control']['repair']['whole_mse'],arms['weak']['repair']['whole_mse'])
    guard('control_change_mse','r0_controls',*[analysis['r0_controls']['selected'][a]['repair']['whole_mse'] for a in ARMS])
    guard('main_repair_mse','r2_main',*[main['selected'][a]['main_mse'] for a in ARMS])
    primary_pass=effect>=plan['primary']['minimum_effect'];coverage=improving>=8;feasible=all(v['eligible'] for v in choices.values());guards=all(v['passed'] for v in checks)
    decision=dict(status='pass' if primary_pass and coverage and feasible and guards else 'fail',primary_effect=effect,minimum_effect=plan['primary']['minimum_effect'],
        primary_pass=primary_pass,improving_sources=improving,source_total=12,coverage_pass=coverage,thresholds_feasible=feasible,
        guardrails=checks,guardrails_pass=guards,per_source=per_source,training_orders=1,product_default_changed=False,historical54_evaluated=False,
        next_step='Review before adding other training orders; retain existing models.' if primary_pass and coverage and feasible and guards else 'Retain any local gains; stop this fixed data recipe, no automatic fraction/intensity/threshold tuning.')
    write('analysis.json',analysis);write('decision.json',decision)
    print('DECISION',decision['status'],'R2main gain',effect,'sources',improving,'failed',[(g['name'],g['scope']) for g in checks if not g['passed']],flush=True)


def verify():
    p=train.frozen();spec=read(OUT/'evaluation_started.json');records=read(OUT/'records.json')
    assert sha(__file__)==spec['script_sha256'] and sha(OUT/'frozen_selections.json')==spec['selections_sha256']
    assert [r['case']['id'] for r in records]==spec['cases'];checked=0
    for r in records:
        c=r['case'];x,clean,y,ignore,regions=previous.inputs(c,p);assert digest(x)==r['image_digest']
        f=OUT/'masks'/(c['id']+'.npz');assert sha(f)==r['mask_file_sha256']
        with np.load(f) as z:
            assert np.array_equal(y,z['truth']) and np.array_equal(ignore,z['invisible'])
            for a in ARMS:
                for mode in MODES:
                    mask=z[a+'_'+mode];v=r['variants'][a][mode];measure,repair=previous.measure(x,clean,mask,y,ignore,regions)
                    for k in ('counts','mask_digest','repair_digest','repair'):assert measure[k]==v[k]
                    if c['dataset']=='r2_withheld':
                        g=geo.geometry(c['source_id'],c['width']);main=y&(g['effect']>0);axis=main&g['axis']
                        assert int((mask&main).sum())==v['main']['tp'] and int(main.sum())==v['main']['truth_pixels']
                        assert int(geo.near_axis(mask,main,axis).sum())==v['main']['axis_radius1_tp']
                        assert abs(float(base.error_map(repair,clean)[main].mean())-v['main']['mse'])<1e-12
                    checked+=1
    # Training schedule is matched; only frozen170 keys may differ in pixels.
    logs={a:read(OUT/a/'training_log.json') for a in ARMS};specs={r['key']:r for r in read(train.data.OUT/'records.json')}
    assert [r['key'] for r in logs['control']]==[r['key'] for r in logs['weak']] and len(logs['control'])==2284
    changed=0
    for c,v in zip(logs['control'],logs['weak']):
        assert not c['changed_input']
        if c['key'] in specs:
            assert v['changed_input'] and v['input_digest']==specs[c['key']]['new_image_digest'];changed+=1
        else:assert not v['changed_input'] and v['input_digest']==c['input_digest']
    assert changed==170
    write('verification.json',dict(status='passed',repair_and_mask_replays=checked,paired_training_updates_checked=2284,changed_inputs_checked=170,
        all_other_inputs_exact=True,model_forwards=0,protocols_unchanged=True))
    print('VERIFIED',checked,'repair/mask outputs and2284 matched updates',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['evaluate','summarize','verify']);globals()[ap.parse_args().action]()
