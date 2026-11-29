"""Matched 640-update memorization check; original image -> mask -> fixed Telea."""
from pathlib import Path
from collections import defaultdict
import argparse
import hashlib
import json
import math
import os
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.diagnostics import prepare_spot_detection_smallfit as data
read,write,sha,rel,image,digest=data.read,data.write,data.sha,data.rel,data.image,data.digest
OUT=ROOT/'artifacts/evaluations/spot_detection_smallfit_20261027'
CONFIG=ROOT/'artifacts/evaluations/segformer_original_pixel_crops_20261024/original512_research_detector.json'
NATIVE=ROOT/'artifacts/evaluations/segformer_original_pixel_crops_20261024/protocol.json'
PRIOR=ROOT/'artifacts/evaluations/segformer_a_pipeline_check_20261027'
SEED=2026102701
THRESHOLD=.39


def configure():
    import torch
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def instances(target,labels,components,pred):
    import numpy as np
    covered=np.bincount(labels[pred & target],minlength=int(labels.max())+1)
    hits=[int(covered[r['label']]*2>=r['area']) for r in components]
    strata={}
    for field in ('area_bin','polarity','density'):
        for name in sorted({r[field] for r in components}):
            ii=[i for i,r in enumerate(components) if r[field]==name]
            strata[field+'/'+name]={'components':len(ii),'hits':sum(hits[i] for i in ii),
                'pixels':sum(components[i]['area'] for i in ii),
                'tp':sum(int(covered[components[i]['label']]) for i in ii)}
    return {'components':len(components),'hits':sum(hits),'strata':strata}


def point_record(row,mask):
    import numpy as np
    import cv2
    x,c,support,native,y,ignore,labels,components,_=data.arrays(row)
    valid=~ignore;pred=mask>0
    tp=int((pred&y).sum());fp=int((pred&valid&~y).sum());fn=int((~pred&y).sum());tn=int((~pred&valid&~y).sum())
    repair=cv2.inpaint(x,mask,3,cv2.INPAINT_TELEA)
    q=(repair.astype(np.float64)-c)**2;before=(x.astype(np.float64)-c)**2
    assert np.array_equal(repair[~pred],x[~pred])
    return {'id':row['id'],'source_id':row['source_id'],'level':row['level'],'tp':tp,'fp':fp,'fn':fn,'tn':tn,
        'precision':tp/(tp+fp) if tp+fp else 0.,'recall':tp/(tp+fn),'normal_fpr':fp/(fp+tn),
        **instances(y,labels,components,pred), 'point_mse':float(q[y].mean()),'input_point_mse':float(before[y].mean()),
        'full_mse':float(q.mean()),'input_full_mse':float(before.mean()),
        'uninjected_mse':float(q[~support].mean()),'predicted_pixels':int(pred.sum()),
        'prediction_in_ignored_damage':int((pred & support & ~y).sum()),
        'outside_prediction_changed':0}


def summarize(rows):
    import numpy as np
    sources=sorted({r['source_id'] for r in rows});per={}
    for s in sources:
        rr=[r for r in rows if r['source_id']==s]
        tp,fp,fn,tn=[sum(r[k] for r in rr) for k in ('tp','fp','fn','tn')]
        hits,n=sum(r['hits'] for r in rr),sum(r['components'] for r in rr)
        per[s]={'recall':tp/(tp+fn),'precision':tp/(tp+fp) if tp+fp else 0.,'instance_recall50':hits/n,
                **{k:float(np.mean([r[k] for r in rr])) for k in ('point_mse','full_mse','uninjected_mse','input_point_mse','input_full_mse')}}
    tp,fp,fn,tn=[sum(r[k] for r in rows) for k in ('tp','fp','fn','tn')]
    return {'counts':{'tp':tp,'fp':fp,'fn':fn,'tn':tn},'pixel_precision':tp/(tp+fp) if tp+fp else 0.,
        'source_macro_recall':float(np.mean([r['recall'] for r in per.values()])),
        'source_macro_instance_recall50':float(np.mean([r['instance_recall50'] for r in per.values()])),
        'normal_fpr':fp/(fp+tn),'per_source':per,
        **{k:float(np.mean([r[k] for r in per.values()])) for k in ('point_mse','full_mse','uninjected_mse','input_point_mse','input_full_mse')}}


def freeze():
    import numpy as np
    from scripts.diagnostics.experiment_preflight import check
    assert not OUT.exists()
    dp=read(data.OUT/'protocol.json');verification=read(data.OUT/'verification.json')
    assert verification['status']=='passed' and verification['protocol_sha256']==sha(data.OUT/'protocol.json')
    config=read(CONFIG);assert sha(config['checkpoint'])==config['checkpoint_sha256']
    prior={r['id']:r for r in read(PRIOR/'prediction_records.json')}
    baseline=[];reused={}
    for row in dp['heldout']:
        old=prior[row['id']]
        assert old['input']['sha256']==row['degraded_sha256']
        asset=old['outputs']['mask'];assert sha(ROOT/asset['path'])==asset['sha256']
        baseline.append(point_record(row,image(ROOT/asset['path'],True)));reused[row['id']]=asset
    for row in dp['heldout']:
        sid=row['source_id'];key=sid+'_control'
        if key not in reused:
            old=prior[key];assert old['input']['sha256']==row['clean_sha256']
            asset=old['outputs']['mask'];assert sha(ROOT/asset['path'])==asset['sha256'];reused[key]=asset
    b=summarize(baseline)
    jobs=[]
    train=sorted(dp['train'],key=lambda r:(r['source_id'],r['level']))
    templates=[{'id':r['id'],'source_id':r['source_id'],'control':False,'row_index':i} for i,r in enumerate(train)]
    templates += [{'id':sid+'_control','source_id':sid,'control':True,'row_index':next(i for i,r in enumerate(train) if r['source_id']==sid)} for sid in dp['train_sources']]
    rng=np.random.default_rng(SEED)
    for cycle in range(40):
        for index in rng.permutation(16):
            task=dict(templates[int(index)],cycle=cycle+1,step=len(jobs)+1)
            task['data_seed']=int.from_bytes(hashlib.sha256(f'spot-control:{cycle}:{task["id"]}'.encode()).digest()[:8],'little')
            jobs.append(task)
    runs=[{'id':arm,'arm':arm,'seed':SEED,'updates':640} for arm in ('control','spot')]
    plan={'schema':'scratch-experiment-plan-v1','stage':'pilot',
        'question':'Can the unchanged detector fit point-like damage on four training sources and transfer to twelve other sources at a fixed threshold?',
        'decision_if_supported':'Keep the fitted research checkpoint and distinguish capacity, heldout utility, and line retention. No automatic expanded training.',
        'decision_if_rejected':'Report the bounded failure or fit/generalization gap; do not claim architectural incapacity or extend steps automatically.',
        'hypothesis_evidence':[rel(data.OUT/'summary.json'),rel(PRIOR/'interpretation.json')],
        'necessity':'Old line-only detector missed geometric points on existing repair inputs. Same-architecture point training versus same-budget line continuation tests missing task exposure, before model expansion.',
        'pipeline':'detect_then_repair','new_real_annotations':False,'historical54_role':'regression_only','teacher_is_ground_truth':False,
        'source_lineage_check':'Data subset independently replayed; existing512 inputs unchanged, no source overlap between four fit and twelve heldout sources.',
        'label_semantics':dp['geometry_limit'],'sources':dict(dp['source_roles'],train=dp['train_sources']),
        'sources_verified_against_manifest':True,
        'resources':{'estimated_new_bytes':60000000,'max_new_bytes':100000000,'minimum_free_bytes':5000000000,
            'cache_retention':'Two endpoint weights without optimizer; binary masks and scalar records; no new full data cache or probability arrays.'},
        'overwrite_historical_outputs':False,'runs':runs,'run_count':2,'total_updates':1280,
        'comparison':'same_budget_control','threshold_selection_split':'selection',
        'threshold_selection_rule':'No new selection; inherit .39 previously frozen from native development selection. All reported comparisons use .39.',
        'fixed_endpoint':'Exactly 640 updates per arm; steps320/640 fit metrics diagnostic only; no endpoint selection.',
        'prior_diagnostic':rel(data.OUT/'verification.json'),
        'primary':{'metric':'heldout_source_macro_point_recall','unit':'fraction','direction':'increase','control_value':b['source_macro_recall'],
            'minimum_effect':.10,'effect_rationale':'At least10 percentage points over frozen baseline and5 over continued control needed for material heldout gain; training memorization has separate gates.'},
        'guardrails':{'injection_precision':{'max_regression':0.,'rationale':'Also require point-evaluable precision>=90%, not simply higher recall.'},
            'uninjected_change_mse':{'max_regression':.01,'rationale':'At most1% plus1e-4 absolute slack versus frozen reference.'},
            'whole_repair_mse':{'max_regression':.01,'rationale':'At most1% increase versus frozen and continued controls; damaged region must improve5%.'}},
        'stop_conditions':['Stop on nonfinite loss, skipped optimizer updates, changed data hashes, or incorrect mask geometry.',
            'Stop at640updates each regardless of score; no new labels, model downloads, threshold scans or further seeds.',
            'Stop if outputs exceed100MB or disk free below5GB. No automatic expansion after fit or holdout result.'],
        'output_directory':rel(OUT),'new_mechanistic_evidence':'New point-like damage task exposure; stopped weak-longline recipe remains closed.'}
    errors=check(plan);assert not errors,errors
    dependencies=[Path(__file__),Path(data.__file__),ROOT/'scripts/training/compare_detector_zoo.py',
        ROOT/'scripts/training/compare_segformer_scratch_lines.py',ROOT/'scripts/training/refine_segformer_fragments.py',
        ROOT/'src/photo_revival/detector_zoo_models.py',ROOT/'src/photo_revival/line_method_models.py',CONFIG,Path(config['checkpoint']),NATIVE]
    native=read(NATIVE)['evaluation']['development']
    refs={rel(p):sha(p) for p in dependencies}
    refs.update(dp['reference_files'])
    for row in native:
        refs[rel(row['clean_path'])]=row['clean_sha256']
        for item in row['files'].values():refs[rel(item['path'])]=item['sha256']
    for item in reused.values():refs[item['path']]=item['sha256']
    protocol={'schema':'spot-smallfit-v1','init':config,'train':train,'heldout':dp['heldout'],'jobs':jobs,'runs':runs,
        'line_regression':native,'baseline_cached_masks':reused,'threshold':THRESHOLD,
        'training':{'updates_each':640,'cycles':40,'cases_per_cycle':16,'damaged_cases':12,'control_cases':4,
            'augmentation':'none: exact fixed examples for fit diagnosis; original control line geometry deterministically regenerated per cycle',
            'optimizer':'AdamW reset,wd1e-4, encoder3e-5/head3e-4, cosine1.0->0.1 across40cycles',
            'loss':'same BCE(pos3)+0.5Dice on damaged; BCE on controls; nonpoint/invisible/native-uncertain pixels ignored in spot arm',
            'precision':'AMP float16 forward/FP32loss,GradScaler256,clip1,frozenBN,no skipped updates',
            'control':'Same four backgrounds/order/normal slots/budget; original legacy lines and fragments, deterministic labels. This is training-package comparison, not a pure morphology-only causal ablation.'},
        'gates':{'fit_min_per_case_pixel_recall':.90,'fit_min_per_case_precision':.90,'fit_min_per_case_instance_recall50':.90,
            'fit_control_fpr_max':.002,'heldout_gain_vs_frozen':.10,'heldout_gain_vs_control':.05,
            'heldout_precision_min':.90,'heldout_instance_gain':.10,'heldout_improving_sources':8,
            'point_mse_reduction_vs_both':.05,'whole_mse_relative_increase_max':.01,
            'outside_relative_increase_max':.01,'outside_absolute_slack':.0001,
            'control_fpr_max':.002,'line_recall_loss_max':.01,'line_precision_loss_max':.005},
        'references':refs,'subset_protocol_sha256':sha(data.OUT/'protocol.json'),
        'limitations':[dp['shared_texture_limit'],dp['geometry_limit'],'No real-photo claim; thresholds not tuned for points. A failed640-step fit does not prove model capacity limit.']}
    write(OUT/'plan.json',plan);write(OUT/'protocol.json',protocol);(OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json')+'\n')
    write(OUT/'baseline_point_preflight.json',b);write(OUT/'preflight.json',{'status':'passed','errors':errors,'training_updates':1280,'subset_independently_verified':True})
    write(OUT/'iteration_before.json',read(ROOT/'docs/scratch_detector_iteration.json'))
    write(OUT/'policy_before.json',read(ROOT/'docs/experiment_retrospective_20261025.json'))
    print(json.dumps({'frozen':True,'baseline_point_recall':b['source_macro_recall'],'runs':runs}),flush=True)


def frozen():
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    assert sha(data.OUT/'protocol.json')==p['subset_protocol_sha256']
    for path,d in p['references'].items():assert sha(ROOT/path)==d,path
    import shutil
    assert sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file())<100000000
    assert shutil.disk_usage(ROOT).free>5000000000
    return p


def load_model(checkpoint):
    import torch
    from photo_revival import detector_zoo_models as models
    record=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=models.build('segformer_b0',pretrained=False);model.load_state_dict(record['state_dict'],strict=True)
    return model.cuda().float()


def quick_fit(model,rows,arrays):
    import numpy as np
    import torch
    from photo_revival import detector_zoo_models as models
    model.eval();records=[]
    with torch.inference_mode():
        for r in rows:
            x=arrays[r['id']][0]
            mask=(model(models.tensor(x,'cuda')).sigmoid()[0,0].cpu().numpy()>=THRESHOLD).astype(np.uint8)*255
            records.append(point_record(r,mask))
    return {'summary':summarize(records),'min_case_recall':min(r['recall'] for r in records),
            'min_case_precision':min(r['precision'] for r in records),'min_case_instance_recall50':min(r['hits']/r['components'] for r in records)}


def train(arm):
    import numpy as np
    import torch
    from photo_revival import detector_zoo_models as models
    from scripts.training import compare_detector_zoo as old
    p=frozen();configure();folder=OUT/arm;assert not folder.exists()
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    model=models.training_mode(load_model(p['init']['checkpoint']))
    encoder_before=next(v for n,v in model.named_parameters() if n.startswith('encoder.') and v.requires_grad).detach().cpu().clone()
    bn=old.base.frozen_digest(model)
    optimizer=models.optimizer(model);scaler=torch.amp.GradScaler('cuda',init_scale=256.)
    cached={r['id']:data.arrays(r) for r in p['train']};logs=[];curves=[];start=time.perf_counter()
    folder.mkdir();write(folder/'started.json',{'arm':arm,'seed':SEED,'updates':640,'protocol_sha256':sha(OUT/'protocol.json')})
    torch.cuda.reset_peak_memory_stats()
    for job in p['jobs']:
        r=p['train'][job['row_index']];damaged,c,support,native,target,ignore,*_=cached[r['id']]
        models.training_mode(model)
        if job['control']:
            x,y,ig=c,np.zeros(native.shape,bool),native
        elif arm=='spot':
            x,y,ig=damaged,target,ignore
        else:
            group='legacy_lines' if job['data_seed']%2==0 else old.NEW_GROUPS[(job['data_seed']//2)%len(old.NEW_GROUPS)]
            generated={'control':False,'rotate':0,'flip':False,'seed':job['data_seed'],'group':group}
            x,y,ig=old.training_pair(c,generated);ig=ig | (native & ~y)
        factor=.1+.9*(1+math.cos(math.pi*(job['cycle']-1)/39))/2
        for group,lr in zip(optimizer.param_groups,(3e-5,3e-4)):group['lr']=lr*factor
        tx=models.tensor(x,'cuda');ty=torch.from_numpy(y.astype(np.float32))[None,None].cuda();valid=torch.from_numpy((~ig).astype(np.float32))[None,None].cuda()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):logits=model(tx)
        loss=old.loss_value(logits,ty,valid,job['control'])
        assert torch.isfinite(loss)
        scaler.scale(loss).backward();scaler.unscale_(optimizer)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        previous_scale=scaler.get_scale();scaler.step(optimizer);scaler.update()
        assert scaler.get_scale()>=previous_scale,'Skipped update: stop'
        logs.append({'step':job['step'],'id':job['id'],'source_id':job['source_id'],'control':job['control'],
            'image_sha256':digest(x),'target_sha256':digest(y),'ignore_sha256':digest(ig),'loss':float(loss),'grad_norm':float(norm),'optimizer_update':True})
        if job['step']%160==0:print(json.dumps({'arm':arm,'step':job['step'],'loss':float(loss),'seconds':round(time.perf_counter()-start,1)}),flush=True)
        if job['step'] in (320,640):
            curves.append({'step':job['step'],**quick_fit(model,p['train'],cached)})
    assert old.base.frozen_digest(model)==bn
    encoder_after=next(v for n,v in model.named_parameters() if n.startswith('encoder.') and v.requires_grad).detach().cpu()
    assert not torch.equal(encoder_before,encoder_after)
    torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'arm':'segformer_b0',
        'experiment_arm':arm,'updates':640,'protocol_sha256':sha(OUT/'protocol.json')},folder/'endpoint.pt')
    write(folder/'training_log.json',logs);write(folder/'fit_curve.json',curves)
    write(folder/'complete.json',{'status':'trained','updates':640,'skipped_updates':0,'encoder_updated':True,'frozen_BN_unchanged':True,
        'parameters':sum(v.numel() for v in model.parameters()),'checkpoint_sha256':sha(folder/'endpoint.pt'),
        'seconds':time.perf_counter()-start,'peak_reserved_GiB':torch.cuda.max_memory_reserved()/2**30})
    print(arm,'complete',json.dumps(curves[-1]['summary']['source_macro_recall']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['freeze','control','spot'])
    args=parser.parse_args();freeze() if args.phase=='freeze' else train(args.phase)
