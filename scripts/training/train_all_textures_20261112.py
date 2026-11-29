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
OUT=ROOT/'artifacts/evaluations/all_textures1024_20261112'
DATA=Path('D:/PhotoRevivalData/datasets/all_textures1024_detail_20261112')
WEIGHTS=Path('D:/PhotoRevivalData/experiments/all_textures1024_20261112')
CACHE=WEIGHTS/'latent_cache'

def cache(probe=False):
    from diffusers import AutoencoderKL
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    p=verify_protocol(OUT/'protocol.json');config=DiffusionLoRAConfig.from_json(p['config']);validate_precision('bf16')
    ds=SupervisionDataset(DATA,verify_hashes=True);indices={e['id']:i for i,e in enumerate(ds.entries)}
    schedule=read(p['schedule']);CACHE.mkdir(parents=True,exist_ok=True)
    target_cache=CACHE/'target_posteriors';target_cache.mkdir(exist_ok=True)
    if probe:schedule=schedule[:8]
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    vae=AutoencoderKL.from_pretrained(str(Path(config.base_model)/'vae'),variant=config.weight_variant,
        torch_dtype=torch.float32,local_files_only=True).to('cuda').requires_grad_(False).eval()
    vae.enable_tiling();vae.enable_slicing();records=[];start=time.monotonic()
    with torch.inference_mode():
        for i,s in enumerate(schedule):
            path=CACHE/f'{s["cache_index"]:05d}.pt';meta=path.with_suffix('.json')
            if meta.exists():
                r=read(meta);assert r['protocol_sha256']==sha(OUT/'protocol.json') and sha(path)==r['sha256'];records.append(r);continue
            sample=ds.load(indices[s['entry_id']],flip=s['flip'])
            t={k:torch.from_numpy(sample[k])[None].to('cuda') for k in
                ('input','target','condition_mask','repair_mask','protect_mask','trusted_reference')}
            assert t['input'].shape==(1,3,1024,1024) and t['target'].dtype==torch.float32
            set_seed(s['vae_seed'])
            # Repeated photos share deterministic posterior parameters, not sampled latents.
            # Each condition still uses its own original VAE seed and draw order.
            row=ds.rows[s['row_id']];key=row['hashes']['target']+('_flip' if s['flip'] else '')
            target_file=target_cache/(key+'.pt');target_meta=target_file.with_suffix('.json')
            if target_meta.exists():
                tm=read(target_meta);assert tm['protocol_sha256']==sha(OUT/'protocol.json') and tm['sha256']==sha(target_file)
                posterior=DiagonalGaussianDistribution(torch.load(target_file,map_location='cuda',weights_only=True))
                clean_sample=posterior.sample()
            else:
                posterior=vae.encode(t['target']).latent_dist
                torch.save(posterior.parameters.detach().cpu(),target_file)
                restored=DiagonalGaussianDistribution(torch.load(target_file,map_location='cuda',weights_only=True))
                direct=posterior.sample();set_seed(s['vae_seed']);clean_sample=restored.sample()
                assert torch.equal(direct,clean_sample),'Posterior caching changed the sampled target'
                write(target_meta,dict(sha256=sha(target_file),target_sha256=row['hashes']['target'],flip=s['flip'],
                    protocol_sha256=sha(OUT/'protocol.json'),seeded_sample_exact=True))
            clean=clean_sample*vae.config.scaling_factor
            condition=vae.encode(t['input']*(t['condition_mask']<.5)).latent_dist.sample()*vae.config.scaling_factor
            roles=latent_role_weights(t['repair_mask'],t['protect_mask'],t['trusted_reference'],(128,128))
            data=dict(clean=clean,condition=condition,mask=F.interpolate(t['condition_mask'],size=(128,128),mode='nearest'),weights=roles)
            assert clean.shape==(1,4,128,128) and roles.sum()>0
            assert all(x.dtype==torch.float32 and torch.isfinite(x).all() for x in data.values())
            torch.save({k:v.cpu() for k,v in data.items()},path)
            r=dict(index=s['cache_index'],entry_id=s['entry_id'],file=str(path),sha256=sha(path),protocol_sha256=sha(OUT/'protocol.json'))
            write(meta,r);records.append(r)
            if (i+1)%16==0 or i==0:print(f'VAE cache {i+1}/{len(schedule)} {time.monotonic()-start:.0f}s',flush=True)
    write(OUT/'cache_manifest.json',records);write(OUT/'cache_complete.json',dict(samples=len(records),seconds=time.monotonic()-start,
        manifest_sha256=sha(OUT/'cache_manifest.json'),protocol_sha256=sha(OUT/'protocol.json')))

def train(check=False):
    from peft import LoraConfig,get_peft_model
    from diffusers import DDPMScheduler
    from diffusers.optimization import get_scheduler
    p=verify_protocol(OUT/'protocol.json');config=DiffusionLoRAConfig.from_json(p['config']);config.validate();validate_precision('bf16')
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
    write(dest/'initialization.json',dict(trainable_sha256=initial,protocol_sha256=sha(OUT/'protocol.json')))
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
            weighted_loss=loss*s['loss_weight']
            (weighted_loss/group_size).backward();norm=None
            if (i+1)%config.gradient_accumulation==0 or i+1==len(schedule):
                norm=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(norm)
                optimizer.step();lr.step();optimizer.zero_grad(set_to_none=True);updates+=1
                assert all(v.dtype==torch.float32 for v in params)
                assert all(v.dtype==torch.float32 for state in optimizer.state.values() for v in state.values() if torch.is_tensor(v))
            total+=float(loss.detach())
            rec=dict(sample=i+1,updates=updates,id=s['entry_id'],source=s['source'],loss=float(loss.detach()),
                timestep=int(timestep),gradient_norm=float(norm) if norm is not None else None,
                seconds=time.monotonic()-start,resolution=1024,donor=s['texture'],epoch=s['epoch'],loss_weight=s['loss_weight'],weighted_loss=float(weighted_loss.detach()),**stats)
            log.write(json.dumps(rec)+'\n');log.flush()
            if (i+1)%8==0 or i==0:print(f'{"CHECK" if check else "TRAIN"} {i+1}/{len(schedule)} updates={updates} loss={float(loss):.5f} {rec["seconds"]:.0f}s',flush=True)
    final_hash=parameter_hash(unet);assert final_hash!=initial
    summary=dict(passed=True,check_only=check,samples=len(schedule),sources=len({s['source'] for s in schedule}),optimizer_steps=updates,
        resolution=1024,time_ids=p['time_ids'],precision='bf16',master_parameters='float32',optimizer_states='float32',loss_dtype='float32',vae_dtype='float32',
        trainable_parameters=sum(v.numel() for v in params),initial_parameters_sha256=initial,final_parameters_sha256=final_hash,
        mean_training_loss=total/len(schedule),seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),protocol_sha256=sha(OUT/'protocol.json'),validation_used_for_training=False)
    if not check:
        assert updates==config.max_train_steps
        _save_checkpoint(unet,dest/'final',config,targets);summary['adapter_sha256']=sha(dest/'final/adapter_model.safetensors')
        summary['checkpoint']=str(dest/'final')
    write(dest/'training_summary.json',summary)
    if check:write(OUT/'implementation_check.json',summary)
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['cache_probe','cache','check','train']);a=ap.parse_args()
    {'cache_probe':lambda:cache(True),'cache':cache,'check':lambda:train(True),'train':train}[a.action]()
