"""Bounded original1024 role-aware mixed LoRA; cache frozen FP32 VAE latents for8GB GPU."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,gc,math,time,json
import numpy as np
import torch
import torch.nn.functional as F
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol,latent_role_weights,role_loss,parameter_hash
from photo_revival.training.supervision_dataset import SupervisionDataset
from photo_revival.training.diffusion_mainline import DiffusionLoRAConfig
from photo_revival.training.diffusion_lora_trainer import _load_inpaint_pipeline,_save_checkpoint
from photo_revival.training.common import set_seed,min_snr_weight
from photo_revival.training.precision import training_autocast,validate_precision
from photo_revival.training.method_lock import check_method_lock
from photo_revival.spatial_lora import lora_target_modules

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/sdxl_train1024_20261111'
DATA=Path('D:/PhotoRevivalData/datasets/sdxl_supervision_1024_20261111')
WEIGHTS=Path('D:/PhotoRevivalData/experiments/sdxl_train1024_20261111')
CACHE=WEIGHTS/'latent_cache_v2'
OLD=ROOT/'artifacts/evaluations/sdxl_supervision_recipe_20261111'

def freeze():
    assert not (OUT/'protocol_v2.json').exists(),'Never overwrite frozen experiment'
    assert read(DATA/'verification.json')['passed']
    from scripts.data.finalize_sdxl_1024_metadata_20261111 import main as finalize_metadata
    finalize_metadata()
    ds=SupervisionDataset(DATA,verify_hashes=True);entries={e['id']:i for i,e in enumerate(ds.entries)}
    grouped=defaultdict(list)
    for r in ds.rows.values():grouped[r['source']].append(r)
    rng=np.random.default_rng(20261111);schedule=[];skipped=[];fallback=[]
    for source,rows in sorted(grouped.items()):
        degraded=sorted([r for r in rows if r['kind']=='degraded'],key=lambda r:r['id'])
        auto_index=int(rng.integers(3))
        for r in sorted(rows,key=lambda r:r['id']):
            condition='automatic' if r['kind']=='identity' or r==degraded[auto_index] else 'full_coverage'
            eid=r['id']+'__'+condition
            # Never fabricate identity supervision when the fixed detector selects nothing.
            if eid not in entries:
                if r['kind']=='identity':skipped.append(dict(id=r['id'],reason='empty automatic supervision'));continue
                eid=r['id']+'__full_coverage';fallback.append(r['id'])
            sample=ds.load(entries[eid]);w=latent_role_weights(*[torch.from_numpy(sample[k])[None] for k in
                ('repair_mask','protect_mask','trusted_reference')],(128,128))
            if not w.any():skipped.append(dict(id=r['id'],reason='empty conservative latent supervision'));continue
            schedule.append(dict(source=source,row_id=r['id'],entry_id=eid,condition=ds.entries[entries[eid]]['condition'],
                role=ds.entries[entries[eid]]['role'],flip=bool(rng.integers(2))))
    rng.shuffle(schedule)
    for i,s in enumerate(schedule):s.update(index=i,vae_seed=720000+i,training_seed=820000+i)
    OUT.mkdir(parents=True,exist_ok=True);write(OUT/'schedule.json',schedule)
    config=DiffusionLoRAConfig.from_json(OLD/'mixed_config.json')
    config.resolution=1024;config.manifest=str(DATA/'train.json');config.output_dir=str(WEIGHTS/'mixed')
    config.max_train_steps=math.ceil(len(schedule)/4);config.epochs=1;config.save(OUT/'config.json')
    config.validate();identity=check_method_lock(config)
    real=read(OLD/'real_cases.json');write(OUT/'real_cases.json',real)
    old_config=read(OLD/'mixed_config.json');old_endpoint=Path(old_config['output_dir'])/'final'
    files=[DATA/(n+'.json') for n in ('train','validation','sources','training_conditions','protocol','verification','build_protocol','metadata_amendment')]
    files += [OUT/'schedule.json',OUT/'config.json',OUT/'real_cases.json',old_endpoint/'adapter_model.safetensors',old_endpoint/'adapter_config.json']
    files += [ROOT/'configs/research_method_lock.json',ROOT/read(ROOT/'configs/research_method_lock.json')['detector_config']]
    impl=[Path(__file__),ROOT/'scripts/evaluation/evaluate_sdxl_1024_20261111.py',
        ROOT/'scripts/data/prepare_sdxl_1024_20261111.py',ROOT/'src/photo_revival/training/supervision_lora_trainer.py',
        ROOT/'src/photo_revival/training/supervision_dataset.py',ROOT/'src/photo_revival/training/diffusion_lora_trainer.py',
        ROOT/'src/photo_revival/training/precision.py',ROOT/'src/photo_revival/restoration_inputs.py',
        ROOT/'src/photo_revival/training/diffusion_mainline.py',ROOT/'src/photo_revival/training/config.py',
        ROOT/'src/photo_revival/training/common.py',ROOT/'src/photo_revival/spatial_lora.py',
        ROOT/'src/photo_revival/training/method_lock.py',ROOT/'scripts/data/generate_restoration_pairs.py',
        ROOT/'scripts/data/finalize_sdxl_1024_metadata_20261111.py',
        ROOT/'scripts/evaluation/evaluate_supervision_recipe_20261111_v2.py',
        ROOT/'src/photo_revival/native_zoo_detection.py',ROOT/'src/photo_revival/detector_zoo_models.py']
    p=dict(date='2026-11-11',authorization='User: use original texture materials, retrain1024 then inference test',
        config=str(OUT/'config.json'),release=str(DATA),schedule=str(OUT/'schedule.json'),method_check=identity,
        budget=dict(sources=len(grouped),prepared_pairs=2272,scheduled_samples=len(schedule),optimizer_updates=config.max_train_steps,
            epochs=1,scope='One pass over every nonempty prepared pair, final endpoint only; no automatic extension'),
        mixture=dict(Counter(s['condition']+':'+s['role'] for s in schedule)),skipped=skipped,automatic_empty_fallback=fallback,
        initialization='Fresh rank8/alpha8 original SDXL LoRA, seed42; not continued from512',
        precision='CUDA BF16 UNet autocast; FP32 masters, AdamW, loss and VAE; no GradScaler',
        cache='Frozen VAE: one deterministic posterior sample per scheduled flipped input/target; FP32 cache, separate training seeds. VAE removed during updates.',
        working_resolution=1024,time_ids=[1024,1024,0,0,1024,1024],protect_weight=1.0,
        loss='Unchanged separate area-normalized repair/protect epsilon MSE, minSNR5, no RGB/perceptual loss',
        old_adapter=str(old_endpoint),old_adapter_training_resolution=512,
        evaluation=dict(arms=['base','old512','new1024'],validation_cases=116,validation_sources=29,real_photos=8,
            strength=.95,planned_steps=30,actual_steps=28,guidance=7.5,seed=42,working_resolution=1024,
            mask='Fresh fixed hard010 on1024 paired inputs; fresh detector on native real photos then mask scaled with photo',
            endpoint='final only; no selection using validation',aggregation='source-macro; development, not blind test'),
        acceptance='Repair MSE must improve vs input; damage MSE/all damage MSE and selected-normal MAE no worse than old512 and base; visual guard on all8 real photos. No automatic promotion.',
        limitations='Resolution, full-pass budget, regenerated texture geometry and latent caching differ from512 pilot; this is an end-to-end recipe test, not isolated resolution causality.',
        implementation_hashes={str(x):sha(x) for x in impl},data_hashes={str(x):sha(x) for x in files},production_changed=False)
    write(OUT/'protocol_v2.json',p);print(json.dumps(p['budget']),flush=True)

def cache(probe=False):
    from diffusers import AutoencoderKL
    p=verify_protocol(OUT/'protocol_v2.json');config=DiffusionLoRAConfig.from_json(p['config']);validate_precision('bf16')
    ds=SupervisionDataset(DATA,verify_hashes=True);indices={e['id']:i for i,e in enumerate(ds.entries)}
    schedule=read(p['schedule']);CACHE.mkdir(parents=True,exist_ok=True)
    if probe:schedule=schedule[:8]
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    vae=AutoencoderKL.from_pretrained(str(Path(config.base_model)/'vae'),variant=config.weight_variant,
        torch_dtype=torch.float32,local_files_only=True).to('cuda').requires_grad_(False).eval()
    vae.enable_tiling();vae.enable_slicing();records=[];start=time.monotonic()
    with torch.inference_mode():
        for i,s in enumerate(schedule):
            path=CACHE/f'{i:05d}.pt';meta=path.with_suffix('.json')
            if meta.exists():
                r=read(meta);assert r['protocol_sha256']==sha(OUT/'protocol_v2.json') and sha(path)==r['sha256'];records.append(r);continue
            sample=ds.load(indices[s['entry_id']],flip=s['flip'])
            t={k:torch.from_numpy(sample[k])[None].to('cuda') for k in
                ('input','target','condition_mask','repair_mask','protect_mask','trusted_reference')}
            assert t['input'].shape==(1,3,1024,1024) and t['target'].dtype==torch.float32
            set_seed(s['vae_seed'])
            clean=vae.encode(t['target']).latent_dist.sample()*vae.config.scaling_factor
            condition=vae.encode(t['input']*(t['condition_mask']<.5)).latent_dist.sample()*vae.config.scaling_factor
            roles=latent_role_weights(t['repair_mask'],t['protect_mask'],t['trusted_reference'],(128,128))
            data=dict(clean=clean,condition=condition,mask=F.interpolate(t['condition_mask'],size=(128,128),mode='nearest'),weights=roles)
            assert clean.shape==(1,4,128,128) and roles.sum()>0
            assert all(x.dtype==torch.float32 and torch.isfinite(x).all() for x in data.values())
            torch.save({k:v.cpu() for k,v in data.items()},path)
            r=dict(index=i,entry_id=s['entry_id'],file=str(path),sha256=sha(path),protocol_sha256=sha(OUT/'protocol_v2.json'))
            write(meta,r);records.append(r)
            if (i+1)%16==0 or i==0:print(f'VAE cache {i+1}/{len(schedule)} {time.monotonic()-start:.0f}s',flush=True)
    write(OUT/'cache_manifest.json',records);write(OUT/'cache_complete.json',dict(samples=len(records),seconds=time.monotonic()-start,
        manifest_sha256=sha(OUT/'cache_manifest.json'),protocol_sha256=sha(OUT/'protocol_v2.json')))

def train(check=False):
    from peft import LoraConfig,get_peft_model
    from diffusers import DDPMScheduler
    from diffusers.optimization import get_scheduler
    p=verify_protocol(OUT/'protocol_v2.json');config=DiffusionLoRAConfig.from_json(p['config']);config.validate();validate_precision('bf16')
    cache_done=read(OUT/'cache_complete.json');assert sha(OUT/'cache_manifest.json')==cache_done['manifest_sha256']
    schedule=read(p['schedule']);cached=read(OUT/'cache_manifest.json')
    if check:schedule=schedule[:8]
    else:
        assert read(OUT/'implementation_check.json')['passed']
        assert cache_done['samples']==len(schedule)
    dest=WEIGHTS/('implementation_check_v2' if check else 'mixed')
    assert not dest.exists(),'Never overwrite training';dest.mkdir(parents=True);config.save(dest/'config.json')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    set_seed(config.seed);pipe=_load_inpaint_pipeline(config)
    with torch.no_grad():embedding,_,pooled,_=pipe.encode_prompt(config.prompt,device='cpu',do_classifier_free_guidance=False)
    embedding=embedding.to('cuda');pooled=pooled.to('cuda')
    scheduler=DDPMScheduler.from_config(pipe.scheduler.config);assert scheduler.config.prediction_type=='epsilon'
    targets=lora_target_modules(False,config.lora_targets)
    unet=get_peft_model(pipe.unet,LoraConfig(r=config.lora_r,lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,target_modules=targets,bias='none'))
    pipe.unet=None;del pipe;gc.collect();torch.cuda.empty_cache()
    for name,v in unet.named_parameters():
        if v.requires_grad:assert 'lora_' in name;v.data=v.data.float()
    initial=parameter_hash(unet);unet.to('cuda').train();unet.enable_gradient_checkpointing()
    params=[v for v in unet.parameters() if v.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=config.learning_rate,weight_decay=config.weight_decay)
    lr=get_scheduler('cosine',optimizer=optimizer,num_warmup_steps=config.warmup_steps,num_training_steps=config.max_train_steps)
    optimizer.zero_grad(set_to_none=True);start=time.monotonic();updates=0;total=0;torch.cuda.reset_peak_memory_stats()
    write(dest/'initialization.json',dict(trainable_sha256=initial,protocol_sha256=sha(OUT/'protocol_v2.json')))
    with (dest/'steps.jsonl').open('w',encoding='utf-8') as log:
        for i,s in enumerate(schedule):
            c=cached[i];assert c['entry_id']==s['entry_id'] and sha(c['file'])==c['sha256']
            d={k:v.to('cuda') for k,v in torch.load(c['file'],map_location='cpu',weights_only=True).items()}
            assert d['clean'].shape==(1,4,128,128) and d['weights'].shape==(1,2,128,128)
            set_seed(s['training_seed']);noise=torch.randn_like(d['clean'])
            noise+=config.noise_offset*torch.randn(1,4,1,1,device='cuda')
            timestep=torch.randint(0,scheduler.config.num_train_timesteps,(1,),device='cuda')
            noisy=scheduler.add_noise(d['clean'],noise,timestep)
            time_ids=torch.tensor([p['time_ids']],device='cuda',dtype=embedding.dtype)
            with training_autocast('bf16'):
                pred=unet(torch.cat([noisy,d['mask'],d['condition']],1),timestep,encoder_hidden_states=embedding,
                    added_cond_kwargs={'text_embeds':pooled,'time_ids':time_ids}).sample
            assert pred.dtype==torch.bfloat16
            loss,stats=role_loss(pred,noise,d['weights'],min_snr_weight(scheduler,timestep,config.snr_gamma),p['protect_weight'])
            assert loss.dtype==torch.float32 and torch.isfinite(loss)
            group_size=min(config.gradient_accumulation,len(schedule)-(i//config.gradient_accumulation)*config.gradient_accumulation)
            (loss/group_size).backward();norm=None
            if (i+1)%config.gradient_accumulation==0 or i+1==len(schedule):
                norm=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(norm)
                optimizer.step();lr.step();optimizer.zero_grad(set_to_none=True);updates+=1
                assert all(v.dtype==torch.float32 for v in params)
                assert all(v.dtype==torch.float32 for state in optimizer.state.values() for v in state.values() if torch.is_tensor(v))
            total+=float(loss.detach())
            rec=dict(sample=i+1,updates=updates,id=s['entry_id'],source=s['source'],loss=float(loss.detach()),
                timestep=int(timestep),gradient_norm=float(norm) if norm is not None else None,
                seconds=time.monotonic()-start,resolution=1024,**stats)
            log.write(json.dumps(rec)+'\n');log.flush()
            if (i+1)%8==0 or i==0:print(f'{"CHECK" if check else "TRAIN"} {i+1}/{len(schedule)} updates={updates} loss={float(loss):.5f} {rec["seconds"]:.0f}s',flush=True)
    final_hash=parameter_hash(unet);assert final_hash!=initial
    summary=dict(passed=True,check_only=check,samples=len(schedule),sources=len({s['source'] for s in schedule}),optimizer_steps=updates,
        resolution=1024,time_ids=p['time_ids'],precision='bf16',master_parameters='float32',optimizer_states='float32',loss_dtype='float32',vae_dtype='float32',
        trainable_parameters=sum(v.numel() for v in params),initial_parameters_sha256=initial,final_parameters_sha256=final_hash,
        mean_training_loss=total/len(schedule),seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),protocol_sha256=sha(OUT/'protocol_v2.json'),validation_used_for_training=False)
    if not check:
        assert updates==config.max_train_steps
        _save_checkpoint(unet,dest/'final',config,targets);summary['adapter_sha256']=sha(dest/'final/adapter_model.safetensors')
        summary['checkpoint']=str(dest/'final')
    write(dest/'training_summary.json',summary)
    if check:write(OUT/'implementation_check.json',summary)
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['freeze','cache_probe','cache','check','train']);a=ap.parse_args()
    {'freeze':freeze,'cache_probe':lambda:cache(True),'cache':cache,'check':lambda:train(True),'train':train}[a.action]()
