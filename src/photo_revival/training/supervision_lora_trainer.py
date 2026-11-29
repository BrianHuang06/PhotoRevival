"""Explicit role-aware SDXL/LoRA recipe, separate from frozen historical trainers."""
from pathlib import Path
import gc
import hashlib
import json
import time

import torch
import torch.nn.functional as F

from photo_revival.training.common import set_seed, min_snr_weight
from photo_revival.training.precision import training_autocast, validate_precision
from photo_revival.training.supervision_dataset import SupervisionDataset
from photo_revival.training.diffusion_lora_trainer import _load_inpaint_pipeline, _save_checkpoint
from photo_revival.spatial_lora import lora_target_modules


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def latent_role_weights(repair, protect, trusted, size):
    """Keep fractional role area; exclude cells touching explicitly unknown pixels.

    VAE latents have spatial receptive fields, so this is conservative block
    supervision, not a claim of pixel-local VAE independence.
    """
    if torch.any((repair>0)&(protect>0)) or torch.any(((repair+protect)>0)&(trusted<1)):
        raise ValueError('Overlapping roles or supervision outside trusted reference')
    trust=F.interpolate(trusted.float(),size=size,mode='area')>=1-1e-7
    return F.interpolate(torch.cat([repair,protect],1).float(),size=size,mode='area')*trust


def role_loss(prediction, target, weights, snr, protect_weight=1.0):
    """Separate nonempty role normalization; FP32 reductions; no whole-image fallback."""
    error=(prediction.float()-target.float()).square().mean(1,keepdim=True)
    if weights.shape != (error.shape[0],2,*error.shape[-2:]):
        raise ValueError('Role weights must match latent resolution')
    areas=weights.float().sum((2,3)); active=areas>0
    if not active.any(1).all():
        raise ValueError('Empty latent supervision; do not invent a full-image loss')
    per=(error*weights.float()).sum((2,3))/areas.clamp_min(1e-8)
    terms=(per*snr.float()[:,None]*active).sum(0)/active.sum(0).clamp_min(1)
    total=terms[0]+protect_weight*terms[1]
    return total,dict(repair=float(terms[0].detach()),protect=float(terms[1].detach()),
                     repair_area=float(areas[:,0].sum()),protect_area=float(areas[:,1].sum()))


def parameter_hash(unet):
    h=hashlib.sha256()
    for name,p in unet.named_parameters():
        if p.requires_grad:
            h.update(name.encode());h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def verify_protocol(protocol_path):
    p=read(protocol_path)
    for path,digest in p['implementation_hashes'].items():
        if sha(path)!=digest: raise ValueError('Frozen implementation changed: '+path)
    for path,digest in p['data_hashes'].items():
        if sha(path)!=digest: raise ValueError('Frozen data/config changed: '+path)
    return p


def train_supervision(config, protocol_path, arm):
    from diffusers import DDPMScheduler
    from diffusers.optimization import get_scheduler
    from peft import LoraConfig, get_peft_model
    protocol_path=Path(protocol_path);p=verify_protocol(protocol_path)
    config.validate();validate_precision(config.precision)
    if arm not in p['arms']: raise ValueError('Unknown recipe arm')
    expected=read(p['configs'][arm])
    if config.to_dict()!=expected: raise ValueError('Config differs from frozen arm')
    if config.precision!='bf16' or config.resume_from or config.use_ema or config.spatial_lora:
        raise ValueError('Pilot requires fresh standard BF16 LoRA, no EMA or resume')
    ds=SupervisionDataset(p['release'],verify_hashes=True)
    by_entry={e['id']:i for i,e in enumerate(ds.entries)}
    schedule=read(p['schedule']);dest=Path(config.output_dir)
    if dest.exists() and any(dest.iterdir()): raise FileExistsError('Never overwrite training')
    dest.mkdir(parents=True,exist_ok=True);config.save(dest/'config.json')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    set_seed(config.seed)
    pipe=_load_inpaint_pipeline(config)
    targets=lora_target_modules(False,config.lora_targets)
    unet=get_peft_model(pipe.unet,LoraConfig(r=config.lora_r,lora_alpha=config.lora_alpha,
          lora_dropout=config.lora_dropout,target_modules=targets,bias='none'))
    for name,param in unet.named_parameters():
        if param.requires_grad:
            assert 'lora_' in name
            param.data=param.data.float()
    initial_hash=parameter_hash(unet)
    write(dest/'initialization.json',dict(trainable_sha256=initial_hash,seed=config.seed))
    unet.to('cuda').train();unet.enable_gradient_checkpointing()
    pipe.vae.to(device='cuda',dtype=torch.float32).requires_grad_(False).eval()
    pipe.vae.enable_slicing();pipe.vae.enable_tiling()
    with torch.no_grad():
        embedding,_,pooled,_=pipe.encode_prompt(config.prompt,device='cpu',do_classifier_free_guidance=False)
        embedding=embedding.to('cuda');pooled=pooled.to('cuda')
    pipe.text_encoder=None;pipe.text_encoder_2=None;gc.collect()
    scheduler=DDPMScheduler.from_config(pipe.scheduler.config)
    assert scheduler.config.prediction_type=='epsilon'
    optimizer=torch.optim.AdamW([v for v in unet.parameters() if v.requires_grad],
                               lr=config.learning_rate,weight_decay=config.weight_decay)
    lr=get_scheduler('cosine',optimizer=optimizer,num_warmup_steps=config.warmup_steps,
                     num_training_steps=config.max_train_steps)
    scaling=pipe.vae.config.scaling_factor
    optimizer.zero_grad(set_to_none=True);updates=0;total_loss=0;started=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with (dest/'steps.jsonl').open('w',encoding='utf-8') as log:
        for i,item in enumerate(schedule):
            set_seed(item['sample_seed'])
            sample=ds.load(by_entry[item[arm]],flip=item['flip'])
            tensors={key:torch.from_numpy(sample[key])[None].to('cuda',dtype=torch.float32)
                     for key in ('input','target','condition_mask','repair_mask','protect_mask','trusted_reference')}
            with torch.no_grad():
                clean=pipe.vae.encode(tensors['target']).latent_dist.sample()*scaling
                masked=tensors['input']*(tensors['condition_mask']<.5)
                condition=pipe.vae.encode(masked).latent_dist.sample()*scaling
                assert torch.isfinite(clean).all() and torch.isfinite(condition).all()
            noise=torch.randn_like(clean)
            if config.noise_offset:
                noise+=config.noise_offset*torch.randn(clean.shape[0],clean.shape[1],1,1,device='cuda')
            timestep=torch.randint(0,scheduler.config.num_train_timesteps,(1,),device='cuda')
            noisy=scheduler.add_noise(clean,noise,timestep)
            # Standard diffusers inpainting conditioning uses nearest downsampling.
            mask=F.interpolate(tensors['condition_mask'],size=clean.shape[-2:],mode='nearest')
            weights=latent_role_weights(tensors['repair_mask'],tensors['protect_mask'],
                                         tensors['trusted_reference'],clean.shape[-2:])
            time_ids=torch.tensor([[512,512,0,0,512,512]],device='cuda',dtype=embedding.dtype)
            with training_autocast(config.precision):
                prediction=unet(torch.cat([noisy,mask,condition],1),timestep,
                    encoder_hidden_states=embedding,added_cond_kwargs={'text_embeds':pooled,'time_ids':time_ids}).sample
            assert prediction.dtype==torch.bfloat16
            loss,stats=role_loss(prediction,noise,weights,min_snr_weight(scheduler,timestep,config.snr_gamma),p['protect_weight'])
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            (loss/config.gradient_accumulation).backward()
            norm=None
            if (i+1)%config.gradient_accumulation==0:
                norm=torch.nn.utils.clip_grad_norm_([v for v in unet.parameters() if v.requires_grad],1.)
                if not torch.isfinite(norm): raise RuntimeError('Nonfinite gradients')
                optimizer.step();lr.step();optimizer.zero_grad(set_to_none=True);updates+=1
                assert all(v.dtype==torch.float32 for v in unet.parameters() if v.requires_grad)
                assert all(v.dtype==torch.float32 for state in optimizer.state.values() for v in state.values() if torch.is_tensor(v))
            total_loss+=float(loss.detach())
            record=dict(sample=i+1,updates=updates,id=sample['id'],source=sample['source'],
                timestep=int(timestep),loss=float(loss.detach()),gradient_norm=float(norm) if norm is not None else None,
                elapsed_seconds=time.monotonic()-started,**stats)
            log.write(json.dumps(record)+'\n');log.flush()
            if (i+1)%16==0 or i==0:
                print(f'{arm}: {i+1}/{len(schedule)} samples; {updates} updates; loss {float(loss):.5f}; {time.monotonic()-started:.0f}s',flush=True)
    assert updates==config.max_train_steps and len(schedule)==updates*config.gradient_accumulation
    final_hash=parameter_hash(unet);assert initial_hash!=final_hash
    final=dest/'final';_save_checkpoint(unet,final,config,targets)
    summary=dict(arm=arm,samples=len(schedule),sources=len({x['source'] for x in schedule}),optimizer_steps=updates,
        precision='bf16',prediction_dtype='torch.bfloat16',master_parameters='float32',optimizer_states='float32',
        loss_dtype='float32',vae_dtype='float32',grad_scaler=False,only_lora_trainable=True,
        trainable_parameters=sum(v.numel() for v in unet.parameters() if v.requires_grad),
        initial_parameters_sha256=initial_hash,final_parameters_sha256=final_hash,
        mean_training_loss=total_loss/len(schedule),seconds=time.monotonic()-started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        checkpoint=str(final),adapter_sha256=sha(final/'adapter_model.safetensors'),
        protocol_sha256=sha(protocol_path),validation_used_for_training=False)
    write(dest/'training_summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)
    return final
