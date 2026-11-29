"""Frozen 300-step data-mixture ablation of the local BOPBTL decoder.

Reuses the previous texture-only run; trains line-only, mixed, and a second
mixed seed. No download, hand mask, per-photo threshold or production changes.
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
import random
import shutil
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
import pilot_bopbtl_detector as old

ROOT, detector = old.ROOT, old.detector
OUT = ROOT/'artifacts/evaluations/mixed_scratch_pilot_20260915'
PREV = old.OUT
SEED, REPEAT_SEED, STEPS = old.SEED, 2026091502, 300
ARMS = ('lines', 'mixed', 'mixed_repeat')
ALL_ARMS = ('base', 'texture', *ARMS)
MODES = tuple(f'{a}_{m}' for a in ALL_ARMS for m in ('original', 'union'))
read, write, sha, image, stamp, link = old.read, old.write, old.sha, old.image, old.stamp, old.link


def seed_for(value):
    return int.from_bytes(hashlib.sha256(('mixed-lines-20260915:'+value).encode()).digest()[:8], 'little')


def line_pair(clean, seed, width_class=None, polarity=None):
    rng=np.random.default_rng(seed);h,w=clean.shape
    damaged=clean.astype(np.float32).copy();layers=[]
    polarities=[0,1]*4 if polarity is None else [int(polarity=='bright')]*3
    rng.shuffle(polarities)
    for index,bright in enumerate(polarities):
        center=rng.uniform(.15,.85,2)*[w,h]
        theta=rng.uniform(0,np.pi)
        direction=np.array([np.cos(theta),np.sin(theta)])
        cross=np.array([-direction[1],direction[0]])
        length=rng.uniform(*((.15,.9) if width_class is None else (.55,.95)))*min(h,w)
        bend=0 if index%3==0 else rng.uniform(-.10,.10)*min(h,w)
        points=[tuple(center+t*length*direction+bend*np.sin((t+.5)*np.pi)*cross) for t in np.linspace(-.5,.5,41)]
        widths=[1,2,3,4,6] if width_class is None else ([1,2] if width_class=='thin' else [4,6])
        layer=Image.new('L',(w,h));ImageDraw.Draw(layer).line(points,fill=255,width=int(rng.choice(widths)),joint='curve')
        support=np.asarray(layer)>0;layers.append(support)
        alpha=support.astype(np.float32)*rng.uniform(.55,.95)
        color=int(rng.integers(220,251) if bright else rng.integers(5,36))
        damaged=damaged*(1-alpha)+color*alpha
    damaged=np.rint(damaged).clip(0,255).astype(np.uint8)
    layers=np.stack(layers);support=layers.any(axis=0)
    visible=np.abs(damaged.astype(float)-clean)>=3
    truth,ignore=support&visible,support&~visible
    assert np.array_equal(damaged[~support],clean[~support])
    assert all((v&truth).any() for v in layers)
    return damaged,truth,ignore,layers


def save_lines(directory,clean,seed,width_class=None,polarity=None):
    directory.mkdir(parents=True)
    damaged,truth,ignore,layers=line_pair(clean,seed,width_class,polarity)
    paths={}
    for name,arr in [('input',damaged),('truth',truth.astype(np.uint8)*255),('ignore',ignore.astype(np.uint8)*255)]:
        path=directory/f'{name}.png';Image.fromarray(arr).save(path);paths[name]=stamp(path)
    path=directory/'segments.npz';np.savez_compressed(path,layers=layers);paths['segments']=stamp(path)
    return paths


def verify(p):
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    for path,digest in p['dependencies'].items():assert sha(path)==digest,f'Frozen dependency changed: {path}'
    seen=set()
    for row in p['training']+p['evaluation']:
        for f in row['files'].values():
            if f['path'] not in seen:assert sha(f['path'])==f['sha256'],f['path'];seen.add(f['path'])


def prepare():
    import psutil
    if OUT.exists():raise RuntimeError(f'Preserve existing experiment: {OUT}')
    parent=read(PREV/'protocol.json');old.verify(parent)
    assert read(PREV/'audit.json')['status']=='passed'
    assert parent['steps']==STEPS and parent['seed']==SEED
    training=copy.deepcopy(parent['training']);evaluation=copy.deepcopy(parent['evaluation'])
    train_sources={r['source_id'] for r in training}
    assert not train_sources&{r['source_id'] for r in evaluation}
    tr_groups={r['content_group'] for r in training}
    assert not tr_groups&{r['content_group'] for r in evaluation if 'content_group' in r}
    tr_clean={r['files']['clean']['sha256'] for r in training}
    assert not tr_clean&{r['files']['clean']['sha256'] for r in evaluation if 'clean' in r['files']}
    val_textures={r['texture_sha256'] for r in evaluation if 'texture_sha256' in r}
    assert not val_textures&{r['texture_sha256'] for r in training}
    schedules={}
    for arm in ARMS:
        jobs=copy.deepcopy(parent['schedule'])
        if arm=='mixed_repeat':
            rng=random.Random(REPEAT_SEED);order=list(range(len(training)));rng.shuffle(order)
            jobs=[dict(step=i+1,training_index=order[i],negative=i%4==3,rotate=rng.randrange(4),
                       flip=bool(rng.randrange(2)),invert=bool(rng.randrange(2))) for i in range(STEPS)]
        positive=0
        for job in jobs:
            if job['negative']:job['kind']='control'
            else:
                job['kind']='lines' if arm=='lines' or positive%2 else 'texture';positive+=1
        schedules[arm]=jobs
    needed=sorted({j['training_index'] for jobs in schedules.values() for j in jobs if j['kind']=='lines'})
    if psutil.virtual_memory().available<6*2**30 or shutil.disk_usage(ROOT).free<2*2**30:raise RuntimeError('Insufficient RAM/disk')
    OUT.mkdir(parents=True)
    print(f'Prepare {len(needed)} reproducible training line pairs; no new source images.',flush=True)
    for i,index in enumerate(needed):
        row=training[index];clean=image(row['files']['clean']['path'])
        generated=save_lines(OUT/'training_lines'/row['sample_id'],clean,seed_for('train:'+row['sample_id']))
        row['files'].update({'line_'+k:v for k,v in generated.items()})
        if (i+1)%50==0:print(f'Training pairs {i+1}/{len(needed)}',flush=True)
    source_rows={}
    for row in evaluation:
        if row['kind']=='texture':source_rows.setdefault(row['source_id'],row)
    assert len(source_rows)==24
    for source,row in sorted(source_rows.items()):
        clean=image(row['files']['clean']['path'])
        for width in ('thin','thick'):
            for polarity in ('bright','dark'):
                sid=f'new_{source}_{width}_{polarity}'
                files=save_lines(OUT/'new_lines'/sid,clean,seed_for('evaluation:'+sid),width,polarity)
                files['clean']=row['files']['clean']
                evaluation.append(dict(sample_id=sid,source_id=source,content_group=row['content_group'],kind='new_lines',
                                       width_class=width,polarity=polarity,files=files))
    assert len(evaluation)==205
    runtime=read(PREV/'training_runtime.json');assert sha(runtime['checkpoint']['path'])==runtime['checkpoint']['sha256']
    deps=[Path(__file__),Path(old.__file__),Path(detector.__file__),detector.CHECKPOINT,
          detector.MODEL_DIR/'detection_models/networks.py',detector.MODEL_DIR/'detection_models/antialiasing.py',
          PREV/'protocol.json',PREV/'training_log.json',PREV/'training_runtime.json',PREV/'records.json',PREV/'audit.json',Path(runtime['checkpoint']['path'])]
    # Freeze historical reference masks too; cached references are reported as such.
    for r in read(PREV/'records.json'):
        for o in r['outputs'].values():
            f=PREV/o['mask_path'];assert sha(f)==o['mask_sha256'];deps.append(f)
    p=dict(experiment=OUT.name,training=training,evaluation=evaluation,schedules=schedules,
        dependencies={str(f):sha(f) for f in deps},steps=STEPS,training_seeds=dict(lines=SEED,mixed=SEED,mixed_repeat=REPEAT_SEED),
        design='Matched source schedule, augmentations, optimizer and 300 updates for historical texture-only, line-only and mixed A. Mixed B changes training shuffle/augmentation seed as a stability probe.',
        data_mix={a:{k:sum(j['kind']==k for j in jobs) for k in ('texture','lines','control')} for a,jobs in schedules.items()},
        train_config=parent['train_config'],trainable_prefixes=list(old.PREFIXES),
        selection=dict(training_pool_pairs=len(training),training_pool_sources=len(train_sources),new_training_lines=len(needed),
                       validation_sources=sorted(source_rows),new_validation_lines=96,prior_evaluation_images=109,
                       source_content_clean_hash_disjoint=True,texture_file_disjoint=True,reserved_test_used=False),
        supervision='Texture alpha support and visible injected line support. Below-3 grayscale-difference line pixels ignored in BCE/Dice. Source controls and noninjected regions are weak negatives, not verified clean gold.',
        line_generation=dict(train_count=8,train_polarity='four bright/four dark',train_widths=[1,2,3,4,6],
                             validation_count=3,validation_widths=dict(thin=[1,2],thick=[4,6]),
                             validation='24 held-out photo sources x thin/thick x bright/dark. Newly injected patterns, previously viewed backgrounds; not a new blind real test.'),
        evaluation_config=dict(modes=list(MODES),threshold=.4,inference='CPU float32; same original global short256/maxlong512 and original+inversion union, full image; no manual ROI',
            primary='Separate pooled F1/precision/recall on 38 texture images and 96 new line images, plus line coverage >=90%; source-level paired differences.',
            diagnostic='Old32 lines,32 source controls and7 real photos; control candidate coverage is not a true false-positive rate.',
            selection='Final 300-step checkpoint only, no threshold/step/model tuning on evaluation. Mixed B is a training-seed probe, not extra independent photos.'),
        limits=dict(start_free_gpu_GiB=4,start_available_ram_GiB=6,stop_available_ram_GiB=4,max_reserved_gpu_GiB=3),
        limitations=['Real photos have no pixel truth','Original targets are assistant-reviewed weak negatives and can contain native damage',
                     'Historical texture-only run has one seed; seed B is not a full multi-seed causal ablation',
                     'Texture alpha includes speckles/abrasions, not pure scratch semantics','Original pretrained data overlap unknown',
                     'Detection improvements do not establish restoration-quality improvements'])
    shutil.copyfile(__file__,OUT/'experiment_script_snapshot.py')
    write(OUT/'protocol.json',p);(OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'),encoding='ascii')
    write(OUT/'status.json',dict(status='prepared',training={a:'pending' for a in ARMS}))
    print(dict(selection=p['selection'],mixtures=p['data_mix']),flush=True)


def frozen_digest(model,names):
    digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        if name not in names:digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def train():
    import psutil
    import torch
    import torch.nn.functional as F
    p=read(OUT/'protocol.json');verify(p)
    assert read(OUT/'status.json')['status']=='prepared','Single-use training; inspect any interrupted run before retry.'
    assert torch.cuda.is_available()
    if torch.cuda.mem_get_info()[0]<4*2**30 or psutil.virtual_memory().available<6*2**30:raise RuntimeError('Insufficient current memory')
    torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False
    state=dict(status='training',training={a:'pending' for a in ARMS});write(OUT/'status.json',state)
    for arm in ARMS:
        directory=OUT/arm;directory.mkdir()
        seed=p['training_seeds'][arm];torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        detector._load_model.cache_clear();model,provenance=detector._load_model()
        for name,param in model.named_parameters():param.requires_grad_(name.startswith(old.PREFIXES))
        for module in model.modules():
            if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.requires_grad_(False)
        names={n for n,v in model.named_parameters() if v.requires_grad}
        initial={n:v.detach().clone() for n,v in model.named_parameters() if n in names}
        before=frozen_digest(model,names);param_count=sum(v.numel() for v in model.parameters() if v.requires_grad)
        assert param_count==922753
        model.to('cuda').eval();params=[v for v in model.parameters() if v.requires_grad]
        optimizer=torch.optim.AdamW(params,lr=3e-5,weight_decay=.0001);scaler=torch.amp.GradScaler('cuda')
        torch.cuda.reset_peak_memory_stats();started=time.perf_counter();logs=[];rss_peak=0;available_min=psutil.virtual_memory().available
        state['training'][arm]='running';state['current_arm']=arm;write(OUT/'status.json',state)
        try:
            for job in p['schedules'][arm]:
                row=p['training'][job['training_index']];files=row['files'];kind=job['kind']
                input_key={'control':'clean','texture':'input','lines':'line_input'}[kind]
                gray=image(files[input_key]['path'])
                target=np.zeros_like(gray) if kind=='control' else image(files['line_truth' if kind=='lines' else 'truth']['path'])
                valid=image(files['line_ignore']['path'])==0 if kind=='lines' else np.ones_like(gray,bool)
                gray,target,valid=[np.rot90(a,job['rotate']) for a in (gray,target,valid)]
                if job['flip']:gray,target,valid=[np.fliplr(a) for a in (gray,target,valid)]
                if job['invert']:gray=255-gray
                x=torch.from_numpy(gray.copy()).float()[None,None].to('cuda')/127.5-1
                y=torch.from_numpy(target.copy()).float()[None,None].to('cuda')/255
                weight=torch.from_numpy(valid.copy()).float()[None,None].to('cuda')
                x=F.interpolate(x,(256,256),mode='bilinear',align_corners=False)
                weight=F.interpolate(weight,(256,256),mode='area');y=F.interpolate(y,(256,256),mode='area')/weight.clamp_min(1e-8)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):logits=model(x)
                logits=logits.float();probs=logits.sigmoid()
                pixel_bce=F.binary_cross_entropy_with_logits(logits,y,pos_weight=torch.tensor(3.,device='cuda'),reduction='none')
                bce=(pixel_bce*weight).sum()/weight.sum().clamp_min(1)
                dice=1-(2*(probs*y*weight).sum()+1)/((probs*weight).sum()+(y*weight).sum()+1)
                loss=bce if kind=='control' else bce+.5*dice
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                scaler.scale(loss).backward();scaler.unscale_(optimizer)
                norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                previous_scale=scaler.get_scale();scaler.step(optimizer);scaler.update()
                assert scaler.get_scale()>=previous_scale,'Skipped optimizer step'
                rss_peak=max(rss_peak,psutil.Process().memory_info().rss);available_min=min(available_min,psutil.virtual_memory().available)
                logs.append(dict(step=job['step'],sample_id=row['sample_id'],source_id=row['source_id'],kind=kind,
                                 loss=float(loss.detach()),bce=float(bce.detach()),dice_loss=float(dice.detach()),grad_norm=float(norm),
                                 elapsed_seconds=time.perf_counter()-started))
                if job['step']==1 or job['step']%50==0:
                    write(directory/'training_log.json',logs);state['step']=job['step'];write(OUT/'status.json',state)
                    print(f'{arm} [{job["step"]}/300] loss={logs[-1]["loss"]:.4f}, {logs[-1]["elapsed_seconds"]:.1f}s, GPU {torch.cuda.max_memory_allocated()/2**30:.2f} GiB',flush=True)
                if torch.cuda.max_memory_reserved()>3*2**30 or available_min<4*2**30:raise RuntimeError('Resource guard reached')
            torch.cuda.synchronize();seconds=time.perf_counter()-started
            allocated,reserved=torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()
            model.cpu();assert frozen_digest(model,names)==before
            tuned={n:v.detach().cpu().clone() for n,v in model.named_parameters() if n in names}
            delta=sum(float((tuned[n]-initial[n]).square().sum()) for n in names)**.5
            assert delta>0 and all(torch.isfinite(v).all() for v in tuned.values())
            checkpoint=directory/'decoder_step300.pt'
            torch.save(dict(trainable_state=tuned,base_sha256=provenance['weights_sha256'],protocol_sha256=sha(OUT/'protocol.json'),steps=STEPS,arm=arm),checkpoint)
            write(directory/'runtime.json',dict(arm=arm,seed=seed,steps=STEPS,seconds=seconds,trainable_parameters=param_count,
                checkpoint=stamp(checkpoint),checkpoint_bytes=checkpoint.stat().st_size,peak_gpu_allocated_bytes=allocated,peak_gpu_reserved_bytes=reserved,
                peak_rss_bytes=rss_peak,min_available_ram_bytes=available_min,frozen_state_sha256=before,frozen_state_unchanged=True,parameter_delta_l2=delta,
                source_counts={k:len({r['source_id'] for r in logs if r['kind']==k}) for k in ('texture','lines','control')},
                kind_counts={k:sum(r['kind']==k for r in logs) for k in ('texture','lines','control')}))
            write(directory/'training_log.json',logs);state['training'][arm]='complete';write(OUT/'status.json',state)
        except Exception as exc:
            write(directory/'training_log.json',logs);state.update(status='stopped',error_type=type(exc).__name__,error=str(exc));write(OUT/'status.json',state);raise
        finally:
            detector._load_model.cache_clear();del model,params,optimizer,scaler,initial
            gc.collect();torch.cuda.empty_cache()
    state.update(status='trained');write(OUT/'status.json',state)
    print('All three fixed training arms finished; compact checkpoints saved.',flush=True)


def score(mask,row):
    stats=old.score(mask,row)
    if row['kind']=='new_lines':
        truth=image(row['files']['truth']['path'])>0;pred=mask>0
        with np.load(row['files']['segments']['path']) as f:layers=f['layers']
        fractions=[float((pred&part&truth).sum()/(part&truth).sum()) for part in layers]
        stats.update(line_count=len(fractions),lines_90pct=sum(v>=.9 for v in fractions),line_coverage_sum=sum(fractions),line_coverages=fractions)
    return stats


def evaluate():
    import torch
    p=read(OUT/'protocol.json');verify(p);assert read(OUT/'status.json')['status']=='trained'
    torch.set_num_threads(4);cv2.setNumThreads(1)
    rows=p['evaluation'];historical={r['sample_id']:r for r in read(PREV/'records.json')}
    records=[dict(sample_id=r['sample_id'],source_id=r['source_id'],kind=r['kind'],style=r.get('style'),
                  width_class=r.get('width_class'),polarity=r.get('polarity'),outputs={}) for r in rows]
    for row in rows:link(row['files']['input']['path'],OUT/'inputs'/f'{row["sample_id"]}.png')
    (OUT/'masks').mkdir();started=time.perf_counter();reused=0;forward_images=0
    for arm in ALL_ARMS:
        detector._load_model.cache_clear();model,provenance=detector._load_model();model.cpu().float().eval().requires_grad_(False)
        if arm!='base':
            runtime=read(PREV/'training_runtime.json') if arm=='texture' else read(OUT/arm/'runtime.json')
            checkpoint_path=runtime['checkpoint']['path'];assert sha(checkpoint_path)==runtime['checkpoint']['sha256']
            checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
            expected_protocol=sha(PREV/'protocol.json') if arm=='texture' else sha(OUT/'protocol.json')
            assert checkpoint['base_sha256']==provenance['weights_sha256'] and checkpoint['protocol_sha256']==expected_protocol
            params=dict(model.named_parameters());assert set(checkpoint['trainable_state'])<=set(params)
            with torch.no_grad():
                for name,value in checkpoint['trainable_state'].items():params[name].copy_(value)
        for i,(row,record) in enumerate(zip(rows,records)):
            sid=row['sample_id'];cached=arm in ('base','texture') and sid in historical
            if not cached:
                gray=image(row['files']['input']['path'])
                first=detector.LearnedScratchDetector._predict(model,gray)
                second=detector.LearnedScratchDetector._predict(model,255-gray);forward_images+=1
            for suffix in ('original','union'):
                mode=f'{arm}_{suffix}';target=OUT/'masks'/f'{sid}_{mode}.png'
                if cached:
                    reference=historical[sid]['outputs'][f'{"base" if arm=="base" else "tuned"}_{suffix}']
                    assert sha(PREV/reference['mask_path'])==reference['mask_sha256']
                    link(PREV/reference['mask_path'],target);mask=image(target);reused+=1
                else:
                    probability=first if suffix=='original' else np.maximum(first,second)
                    mask=(probability>=.4).astype(np.uint8)*255;Image.fromarray(mask).save(target)
                record['outputs'][mode]=dict(mask_path=str(target.relative_to(OUT)),mask_sha256=sha(target),scores=score(mask,row),reused_historical_mask=cached)
            if i==0 or (i+1)%20==0 or i+1==len(rows):
                write(OUT/'records.json',records);write(OUT/'status.json',dict(status='evaluating',arm=arm,completed=i+1,total=len(rows)))
                print(f'{arm} [{i+1}/{len(rows)}], elapsed {time.perf_counter()-started:.1f}s',flush=True)
        detector._load_model.cache_clear();del model;gc.collect()
    assert reused==436
    write(OUT/'records.json',records)
    write(OUT/'evaluation_runtime.json',dict(seconds=time.perf_counter()-started,images=len(rows),masks=len(rows)*len(MODES),
          reused_verified_masks=reused,forward_image_conditions=forward_images,device='CPU float32',downloads=False))
    write(OUT/'status.json',dict(status='complete',images=len(rows),masks=len(rows)*len(MODES)))
    print('Evaluation complete; all fixed images and model arms retained.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('prepare','train','evaluate'))
    args=parser.parse_args();{'prepare':prepare,'train':train,'evaluate':evaluate}[args.action]()
