"""Two fresh A-head training seeds with an immutable, inherited experiment.

Only initialization, epoch permutations and paired flips vary. Seed42 is reused.
Run --prepare, --preflight, --train-all; every run retains its failure evidence.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
from scripts.training import train_telea_residual_pilot as prior

OUT=ROOT/'artifacts/evaluations/telea_residual_a_seeds_20261019'
MODELS=ROOT/'models/checkpoints/telea_residual_a_seeds_20261019'
CONFIRM=ROOT/'artifacts/evaluations/telea_residual_a_confirmation_20261019'
SEEDS=(7,123)
read,write,sha,signature=prior.read,prior.write,prior.sha,prior.signature
local,relative=prior.local,prior.relative
tensor_sha,state_sha=prior.tensor_sha,prior.state_fingerprint


def require(value,message):
    if not value:
        raise ValueError(message)


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def schedule(rows,seed):
    result=[]
    epoch=0
    while len(result)<6000:
        order=list(rows)
        random.Random(seed+epoch).shuffle(order)
        for row in order:
            step=len(result)+1
            result.append(dict(microstep=step,epoch=epoch,sample_id=row['id'],
                flip=random.Random(f'pixel-fusion-v1|{seed}|{step}|flip').random()<.5))
            if len(result)==6000:
                break
        epoch+=1
    return result


def lr_scale(step):
    return step/50 if step<50 else .5*(1+math.cos(math.pi*min(1.,(step-50)/(1500-50))))


def runtime():
    import torch
    return dict(python=sys.version.split()[0],versions={n:importlib.metadata.version(n) for n in
        ('torch','numpy','Pillow','opencv-python','scipy','scikit-image')},cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)


def prepare():
    import torch
    from photo_revival.telea_residual_pilot import MODEL_CONFIG,TeleaResidualHead,load_telea
    require(not (OUT/'protocol.json').exists(),'Protocol exists; never refreeze or overwrite it')
    torch.set_num_threads(4)
    parent=read(prior.OUT/'protocol.json')
    frozen=read(prior.OUT/'training_freeze.json')
    cfg=frozen['config']
    require(signature(cfg)==frozen['signature'],'Old training freeze differs')
    require(cfg['parameters']==prior.PARAMETERS and cfg['model_config']==MODEL_CONFIG,'Old training contract differs')
    require(sha(prior.OUT/'protocol.json')==cfg['protocol_sha256'],'Old protocol differs')
    for path,digest in cfg['code_sha256'].items():
        require(sha(local(path))==digest,'Original training implementation changed')
    require(read(prior.OUT/'training_pair_audit.json')['status']=='passed','Prior training audit absent')
    confirm=read(CONFIRM/'protocol.json')
    verified=read(CONFIRM/'verification.json')
    require(verified['status']=='passed','Seed42 confirmation not verified')
    for name,key in [('protocol.json','protocol_sha256'),('evaluation_summary.json','summary_sha256'),('evaluation_records.json','records_sha256')]:
        require(sha(CONFIRM/name)==verified[key],'Seed42 result identity differs')
    for path,digest in confirm['files_sha256'].items():
        require(sha(local(path))==digest,'Confirmation dependency changed')
    train=sorted((r for r in parent['samples'] if r['group']=='train'),key=lambda r:r['id'])
    require(len(train)==192 and len({r['source_id'] for r in train})==64,'Training scope differs')
    require([r['id'] for r in train]==cfg['sample_ids'],'Training order differs')
    for key in ('source_id','content_group'):
        require(not({r[key] for r in train}&{r[key] for r in confirm['samples']}),'Training/confirmation overlap')
    files={**confirm['files_sha256'],**confirm['input_files_sha256']}
    for row in train:
        for role in ('clean','degraded','mask'):
            require(sha(local(row[role+'_path']))==row[role+'_sha256'],'Training input changed')
            files[row[role+'_path']]=row[role+'_sha256']
        record_path=prior.TELEA/row['id']/'record.json'
        require(sha(record_path)==cfg['telea_records'][relative(record_path)],'Training Telea record changed')
        load_telea(row,prior.TELEA,verify_hashes=True)
        image=read(record_path)['outputs']['writeback']
        files[relative(record_path)]=sha(record_path)
        files[image['path']]=image['sha256']
    require(schedule(train,42)==cfg['schedule'],'Seed42 schedule is not equivalent')
    torch.manual_seed(42)
    initial42=TeleaResidualHead()
    require(state_sha(initial42.state_dict())==cfg['initial_head_sha256'],'Seed42 initialization is not equivalent')
    old_trace=[json.loads(line) for line in (prior.OUT/'A/microsteps.jsonl').read_text(encoding='utf-8').splitlines()]
    old_summary=read(prior.OUT/'A/training_summary.json')
    require(sha(prior.OUT/'A/microsteps.jsonl')==old_summary['trace_sha256'],'Seed42 training trace changed')
    require(len(old_trace)==6000,'Seed42 trace incomplete')
    for update in range(1,1501):
        require(old_trace[update*4-1]['update']['learning_rate']==2e-4*lr_scale(update-1),'Learning rate differs')
    dependencies=[Path(__file__),CONFIRM/'protocol.json',CONFIRM/'verification.json',
        CONFIRM/'evaluation_records.json',CONFIRM/'evaluation_summary.json',
        CONFIRM/'case_losses_vs_telea.json',CONFIRM/'case_comparison_vs_input.json',
        prior.OUT/'A/microsteps.jsonl',prior.OUT/'initial_head.pt']
    for path in dependencies:
        files[relative(path)]=sha(path)
    runs={}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=TeleaResidualHead()
        state={k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()}
        initial_path=OUT/'setup'/f'seed{seed}_initial.pt'
        require(not initial_path.exists(),'Initial weights already exist')
        initial_path.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(model_config=MODEL_CONFIG,model_state=state,training_seed=seed),initial_path)
        plan_path=OUT/'setup'/f'seed{seed}_schedule.json'
        write(plan_path,schedule(train,seed))
        files[relative(initial_path)]=sha(initial_path)
        files[relative(plan_path)]=sha(plan_path)
        runs[str(seed)]=dict(initial_path=relative(initial_path),initial_sha256=sha(initial_path),
            initial_state_sha256=state_sha(state),schedule_path=relative(plan_path),schedule_sha256=sha(plan_path),
            parameters=dict(prior.PARAMETERS,seed=seed))
    require(len({cfg['initial_head_sha256'],*[r['initial_state_sha256'] for r in runs.values()]})==3,'Seeds share identical initialization')
    observed=runtime()
    require(observed['device'] is not None,'CUDA required for bounded training')
    for name,version in cfg['versions'].items():
        require(observed['versions'][name]==version,'Training runtime differs')
    protocol=dict(name='telea_residual_a_seeds_20261019',frozen_at=stamp(),
        question='Does the A gain persist across three independent training RNG seeds?',
        new_training_seeds=list(SEEDS),reused_training_seed=42,runs=runs,model_config=MODEL_CONFIG,
        training_samples=train,confirmation_samples=confirm['samples'],runtime=observed,
        files_sha256=files,original_training_freeze_signature=frozen['signature'],
        original_confirmation_protocol_sha256=sha(CONFIRM/'protocol.json'),
        preflight_sample_ids=parent['preflight_sample_ids'],
        sole_changed_factors=['initial hidden-layer weights','training epoch permutation','paired horizontal flips'],
        checkpoint_policy='fresh initialization; exact final1500 optimizer updates /6000microsteps; no selection or warm start',
        failure_policy='stop on nonfinite/skipped update; preserve failure; never silently change precision/budget',
        evaluation=dict(methods=['input','telea','A_seed42','A_seed7','A_seed123'],sources=54,pairs=162,
            newly_generated_outputs=324,reused_outputs=486,total_records=810,device='cpu',threads=4,
            deterministic_prediction_once=True,metrics=list(read(CONFIRM/'evaluation_summary.json')['means']['A']),
            same_native512_rgb_radius3_telea_and_binary_writeback=True,
            bootstrap_replicates=10000,bootstrap_seed=20261019,unit='source, three severities averaged first',
            aggregate='equal average of per-seed metrics; not an image ensemble; training seeds are not independent photos',
            acceptance='every one of all3 seeds must independently pass the inherited confirmation gate',
            gate=confirm['confirmation_gate'],prior_visual_sources=confirm['visual_review']['sources'],
            prior_Telea_failures=read(CONFIRM/'case_losses_vs_telea.json'),
            prior_input_failures=read(CONFIRM/'case_comparison_vs_input.json')['losses']),
        limits=['historically observed validation, not blind test','known synthetic masks','three training seeds only',
            'no automatic-mask/real-damage validation','no production promotion','no new data synthesis'])
    write(OUT/'protocol.json',protocol)
    (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json')+'\n',encoding='ascii')
    check_protocol()
    print(json.dumps(dict(status='frozen',seeds=list(SEEDS),train_pairs=192,confirmation_pairs=162,
        seed42_initial_schedule_and_lr_equivalent=True,protocol_sha256=sha(OUT/'protocol.json'))),flush=True)


def check_protocol():
    p=read(OUT/'protocol.json')
    require(sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip(),'Protocol changed')
    for path,digest in p['files_sha256'].items():
        require(sha(local(path))==digest,f'Frozen file changed: {path}')
    require(runtime()==p['runtime'],'Runtime changed')
    return p


def cuda_setup(seed):
    import torch
    require(torch.cuda.is_available(),'CUDA unavailable')
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()


def training_loop(p,seed,initial,plan,stream=None,callback=None):
    import torch
    from photo_revival.telea_residual_pilot import TeleaResidualHead,load_feature_tensor,load_normalization,masked_mse
    cuda_setup(seed)
    model=TeleaResidualHead()
    model.load_state_dict(initial,strict=True)
    model=model.to('cuda').train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_scale)
    optimizer.zero_grad(set_to_none=True)
    normalization=load_normalization(prior.OUT/'normalization.json')
    rows={r['id']:r for r in p['training_samples']}
    losses=[]
    records=[]
    for item in plan:
        x,clean,mask=load_feature_tensor(rows[item['sample_id']],'A',normalization,prior.CACHE,42,telea_root=prior.TELEA)
        if item['flip']:
            x,clean,mask=(torch.flip(t,(-1,)) for t in (x,clean,mask))
        require(not bool(x[7:].any()),'A SD channels must be exact zero')
        common=dict(**item,degraded_sha256=tensor_sha(x[:3]),telea_sha256=tensor_sha(x[3:6]),
            target_sha256=tensor_sha(clean),mask_sha256=tensor_sha(mask))
        feature_sha=tensor_sha(x[7:])
        prediction=model(x[None].to('cuda'))
        loss=masked_mse(prediction,clean[None].to('cuda'),mask[None].to('cuda'))
        require(bool(torch.isfinite(prediction).all()) and bool(torch.isfinite(loss)),'Nonfinite output/loss')
        (loss/4).backward()
        grad=model.encoder1.layers[0].weight.grad[:,7:]
        require(bool(torch.isfinite(grad).all()) and float(grad.detach().abs().max())==0,'Nonzero/nonfinite SD-channel gradient')
        update=None
        if item['microstep']%4==0:
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            require(bool(torch.isfinite(norm)),'Nonfinite gradient, no skipping/extension allowed')
            used_lr=optimizer.param_groups[0]['lr']
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            update=dict(step=item['microstep']//4,learning_rate=used_lr,gradient_norm_before_clip=float(norm))
        value=float(loss.detach())
        losses.append(value)
        record=dict(common=common,common_sha256=signature(common),sd_feature_sha256=feature_sha,loss=value,
            max_sd_input_weight_gradient=0.,update=update)
        if stream:
            stream.write(json.dumps(record,allow_nan=False)+'\n')
            stream.flush()
        else:
            records.append(record)
        if callback and update:
            callback(update,losses[-4:])
        del x,clean,mask,prediction,loss,grad
    final={k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()}
    del model,optimizer,scheduler
    torch.cuda.empty_cache()
    return final,dict(mean_loss=sum(losses)/len(losses),microsteps=len(losses),records=records)


def preflight():
    import numpy as np
    import torch
    from photo_revival.telea_residual_pilot import TeleaResidualHead,load_feature_tensor,load_normalization,load_telea,compose_prediction
    p=check_protocol()
    require(not (OUT/'preflight.json').exists(),'Preflight already exists')
    torch.set_num_threads(4)
    rows={r['id']:r for r in p['training_samples']}
    norm=load_normalization(prior.OUT/'normalization.json')
    checks=[]
    for seed in SEEDS:
        run=p['runs'][str(seed)]
        initial=torch.load(local(run['initial_path']),weights_only=True,map_location='cpu')['model_state']
        require(state_sha(initial)==run['initial_state_sha256'],'Initial state differs')
        model=TeleaResidualHead().eval()
        model.load_state_dict(initial,strict=True)
        for sample in p['preflight_sample_ids']:
            row=rows[sample]
            x,_,mask=load_feature_tensor(row,'A',norm,prior.CACHE,42,verify_hashes=True,telea_root=prior.TELEA)
            with torch.inference_mode():
                pred,delta=model(x[None],return_delta=True)
            require(not bool(delta.any()),'Fresh seed does not start at zero residual')
            telea=load_telea(row,prior.TELEA,verify_hashes=True)
            require(np.array_equal(compose_prediction(pred,telea,mask[0].numpy()>0),telea),'Initial output is not native Telea')
            checks.append(dict(seed=seed,id=sample,initial_equals_telea=True,sd_features_zero=not bool(x[7:].any())))
        del model
        final,probe=training_loop(p,seed,initial,read(local(run['schedule_path']))[:8])
        require(state_sha(final)!=state_sha(initial) and probe['microsteps']==8,'Disposable training did not update')
    # Same shared loop must reproduce the first three old CUDA updates.
    initial42=torch.load(prior.OUT/'initial_head.pt',weights_only=True,map_location='cpu')['model_state']
    plan42=read(prior.OUT/'training_freeze.json')['config']['schedule'][:12]
    _,probe42=training_loop(p,42,initial42,plan42)
    old_trace=[json.loads(s) for s in (prior.OUT/'A/microsteps.jsonl').read_text(encoding='utf-8').splitlines()][:12]
    for actual,expected in zip(probe42['records'],old_trace):
        require(actual['common']==expected['common'] and actual['sd_feature_sha256']==expected['sd_feature_sha256'],'Seed42 input parity failed')
        require(math.isclose(actual['loss'],expected['loss'],rel_tol=1e-6,abs_tol=1e-10),'Seed42 training loss parity failed')
        if actual['update']:
            require(actual['update']['learning_rate']==expected['update']['learning_rate'],'Seed42 scheduler parity failed')
            require(math.isclose(actual['update']['gradient_norm_before_clip'],expected['update']['gradient_norm_before_clip'],rel_tol=1e-5,abs_tol=1e-8),'Seed42 gradient parity failed')
    check_protocol()
    write(OUT/'preflight.json',dict(status='passed',at=stamp(),protocol_sha256=sha(OUT/'protocol.json'),
        initial_checks=checks,new_seed_disposable_microsteps=8,seed42_training_parity_microsteps=12,
        seed42_input_loss_gradient_lr_parity=True,no_preflight_weights_reused=True))
    print(json.dumps(dict(preflight='passed',initial_checks=len(checks),seed42_training_parity_microsteps=12)),flush=True)


def train(seed):
    import torch
    from photo_revival.telea_residual_pilot import MODEL_CONFIG
    p=check_protocol()
    pre=read(OUT/'preflight.json')
    require(pre['status']=='passed' and pre['protocol_sha256']==sha(OUT/'protocol.json'),'Preflight must pass')
    pre_sha=sha(OUT/'preflight.json')
    run=p['runs'][str(seed)]
    logdir=OUT/f'seed{seed}'
    modeldir=MODELS/f'seed{seed}'
    require(not logdir.exists() and not modeldir.exists(),'Never overwrite/resume training, including failures')
    initial=torch.load(local(run['initial_path']),weights_only=True,map_location='cpu')['model_state']
    require(state_sha(initial)==run['initial_state_sha256'],'Initial state differs')
    plan=read(local(run['schedule_path']))
    require(len(plan)==6000,'Frozen training budget differs')
    logdir.mkdir(parents=True)
    modeldir.mkdir(parents=True)
    state=dict(status='running',arm='A',training_seed=seed,started_at=stamp(),pid=os.getpid(),
        protocol_sha256=sha(OUT/'protocol.json'),preflight_sha256=pre_sha,optimizer_steps=0,
        microsteps_completed=0,skipped_updates=0,parameters=run['parameters'],initial_state_sha256=state_sha(initial))
    write(logdir/'status.json',state)
    started=time.perf_counter()
    def progress(update,losses):
        state.update(optimizer_steps=update['step'],microsteps_completed=update['step']*4,
            elapsed_seconds=time.perf_counter()-started,latest_batch_mean_loss=sum(losses)/4,
            peak_cuda_memory_allocated_bytes=torch.cuda.max_memory_allocated())
        write(logdir/'status.json',state)
        if update['step']==1 or update['step']%50==0:
            print(json.dumps(dict(seed=seed,update=update['step'],total=1500,elapsed_seconds=round(state['elapsed_seconds'],1),
                loss=state['latest_batch_mean_loss'])),flush=True)
    trace_path=logdir/'microsteps.jsonl'
    try:
        with trace_path.open('x',encoding='utf-8') as stream:
            final,stats=training_loop(p,seed,initial,plan,stream,progress)
        require(stats['microsteps']==6000 and state['optimizer_steps']==1500,'Incomplete training')
        require(state_sha(final)!=state_sha(initial),'Weights never updated')
        check_protocol()
        require(sha(OUT/'preflight.json')==pre_sha,'Preflight changed')
        pending=modeldir/'final_pending'
        pending.mkdir()
        torch.save(dict(model_config=MODEL_CONFIG,model_state=final,arm='A',training_seed=seed,
            protocol_sha256=sha(OUT/'protocol.json'),optimizer_steps=1500,microsteps=6000,
            normalization_sha256=sha(prior.OUT/'normalization.json')),pending/'head.pt')
        pending.rename(modeldir/'final')
        state.update(status='complete',completed_at=stamp(),elapsed_seconds=time.perf_counter()-started)
        summary=dict(**state,all_finite=True,mean_loss=stats['mean_loss'],trace_sha256=sha(trace_path),
            final_state_sha256=state_sha(final),checkpoint_path=relative(modeldir/'final/head.pt'),
            checkpoint_sha256=sha(modeldir/'final/head.pt'),sd_input_gradient_nonzero=False)
        write(logdir/'training_summary.json',summary)
        write(modeldir/'training_summary.json',summary)
        write(logdir/'status.json',state)
        print(json.dumps(dict(status='complete',seed=seed,elapsed_seconds=summary['elapsed_seconds'],checkpoint=summary['checkpoint_path'])),flush=True)
    except BaseException as error:
        state.update(status='failed',failed_at=stamp(),error=repr(error),traceback=traceback.format_exc())
        write(logdir/'status.json',state)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare',action='store_true')
    action.add_argument('--preflight',action='store_true')
    action.add_argument('--train-all',action='store_true')
    action.add_argument('--seed',type=int,choices=SEEDS)
    args=parser.parse_args()
    if args.prepare:
        prepare()
    elif args.preflight:
        preflight()
    elif args.train_all:
        for seed in SEEDS:
            train(seed)
    else:
        train(args.seed)
