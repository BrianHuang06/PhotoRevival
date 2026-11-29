"""Matched SDXL training with a zero-initialized masked-image observation branch."""
from scripts.training.train_all_textures_20261112 import (
    OUT, DATA, WEIGHTS, DiffusionLoRAConfig, verify_protocol, validate_precision, read,
    sha, torch, set_seed, _load_inpaint_pipeline, lora_target_modules, gc, parameter_hash,
    training_autocast, role_loss, min_snr_weight, write, time, json, _save_checkpoint,
)
from photo_revival.masked_observation import MaskedObservation, observed_luminance
from PIL import Image
from pathlib import Path
from argparse import ArgumentParser

TRIAL = WEIGHTS.parent/'masked_observation_20261127'

def train(arm,check=False):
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
    dest=TRIAL/(arm+'_check' if check else arm)
    if (dest/'training_summary.json').exists():
        z=read(dest/'training_summary.json')
        assert z['passed'] and z['samples']==len(schedule) and z['arm']==arm
        if not check:assert sha(dest/'final/adapter_model.safetensors')==z['adapter_sha256'] and sha(dest/'hint.pt')==z['hint_sha256']
        return
    entries={e['id']:e for e in read(DATA/'training_conditions.json')}
    rows={r['id']:r for r in read(DATA/'train.json')}
    hint=MaskedObservation().cuda()
    verified=set()
    dest.mkdir(parents=True,exist_ok=True);config.save(dest/'config.json')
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
    params=[v for v in unet.parameters() if v.requires_grad]+list(hint.parameters())
    optimizer=torch.optim.AdamW(params,lr=config.learning_rate,weight_decay=config.weight_decay)
    lr=get_scheduler('cosine',optimizer=optimizer,num_warmup_steps=config.warmup_steps,num_training_steps=config.max_train_steps)
    optimizer.zero_grad(set_to_none=True);start=time.monotonic();updates=0;total=0;torch.cuda.reset_peak_memory_stats()
    write(dest/'initialization.json',dict(trainable_sha256=initial,protocol_sha256=sha(OUT/'protocol.json')))
    assert initial==read(WEIGHTS/'mixed/training_summary.json')['initial_parameters_sha256']
    resume=dest/'resume.pt'
    first=0
    if resume.exists():
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        state=torch.load(resume,map_location='cpu',weights_only=True)
        assert state['arm']==arm and state['protocol']==sha(OUT/'protocol.json')
        set_peft_model_state_dict(unet,state['lora'])
        restored=get_peft_model_state_dict(unet)
        assert restored.keys()==state['lora'].keys()
        assert all(torch.equal(t.cpu(),state['lora'][k]) for k,t in restored.items())
        hint.load_state_dict(state['hint']);optimizer.load_state_dict(state['optimizer']);lr.load_state_dict(state['lr'])
        first,updates,total=state['sample'],state['updates'],state['total']
        path=dest/'steps.jsonl'
        lines=path.read_bytes().splitlines(keepends=True)
        if len(lines)>first:
            (dest/f'interrupted_after_{first}_{time.time_ns()}.jsonl').write_bytes(b''.join(lines[first:]))
            tmp=path.with_suffix('.tmp')
            tmp.write_bytes(b''.join(lines[:first]))
            tmp.replace(path)
        del state
    with (dest/'steps.jsonl').open('a' if first else 'w',encoding='utf-8') as log:
        for i,s in enumerate(schedule):
            if i<first:continue
            c=cached[i];assert c['entry_id']==s['entry_id'] and sha(c['file'])==c['sha256']
            d={k:v.to('cuda') for k,v in torch.load(c['file'],map_location='cpu',weights_only=True).items()}
            assert d['clean'].shape==(1,4,128,128) and d['weights'].shape==(1,2,128,128)
            set_seed(s['training_seed']);noise=torch.randn_like(d['clean'])
            noise+=config.noise_offset*torch.randn(1,4,1,1,device='cuda')
            timestep=torch.randint(0,scheduler.config.num_train_timesteps,(1,),device='cuda')
            noisy=scheduler.add_noise(d['clean'],noise,timestep)
            time_ids=torch.tensor([p['time_ids']],device='cuda',dtype=embedding.dtype)
            entry=entries[s['entry_id']];row=rows[s['row_id']]
            support_key='full_coverage_condition' if entry['condition']=='full_coverage' else 'automatic'
            assert row['split']=='train' and entry['condition_mask']==row[support_key]
            if row['input'] not in verified:
                assert sha(row['input'])==row['hashes']['input'];verified.add(row['input'])
            if entry['condition_mask'] not in verified:
                assert sha(entry['condition_mask'])==row['hashes'][support_key];verified.add(entry['condition_mask'])
            with Image.open(row['input']) as pic,Image.open(entry['condition_mask']) as support:
                obs=observed_luminance(pic.convert('RGB'),support.convert('L')).cuda()
            if s['flip']:obs=obs.flip([-1])
            conditioned=d['condition']+hint(obs,zero=arm=='zero')
            with training_autocast('bf16'):
                pred=unet(torch.cat([noisy,d['mask'],conditioned],1),timestep,encoder_hidden_states=embedding,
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
                if updates%100==0 and not check:
                    from peft import get_peft_model_state_dict
                    state=dict(lora=get_peft_model_state_dict(unet),hint=hint.state_dict(),optimizer=optimizer.state_dict(),lr=lr.state_dict(),sample=i+1,updates=updates,total=total+float(loss.detach()),arm=arm,protocol=sha(OUT/'protocol.json'))
                    torch.save(state,dest/'resume.tmp');(dest/'resume.tmp').replace(resume);del state
                assert all(v.dtype==torch.float32 for v in params)
                assert all(v.dtype==torch.float32 for state in optimizer.state.values() for v in state.values() if torch.is_tensor(v))
            total+=float(loss.detach())
            rec=dict(sample=i+1,updates=updates,id=s['entry_id'],source=s['source'],loss=float(loss.detach()),
                timestep=int(timestep),gradient_norm=float(norm) if norm is not None else None,
                seconds=time.monotonic()-start,resolution=1024,donor=s['texture'],epoch=s['epoch'],loss_weight=s['loss_weight'],weighted_loss=float(weighted_loss.detach()),**stats)
            log.write(json.dumps(rec)+'\n');log.flush()
            if (i+1)%8==0 or i==0:print(f'{"CHECK" if check else "TRAIN"} {i+1}/{len(schedule)} updates={updates} loss={float(loss):.5f} {rec["seconds"]:.0f}s',flush=True)
    final_hash=parameter_hash(unet);assert final_hash!=initial
    assert torch.isfinite(hint.weight).all() and (hint.weight.count_nonzero().item()==0)==(arm=='zero')
    torch.save(hint.state_dict(),dest/'hint.pt')
    summary=dict(arm=arm,hint_sha256=sha(dest/'hint.pt'),passed=True,check_only=check,samples=len(schedule),sources=len({s['source'] for s in schedule}),optimizer_steps=updates,
        resolution=1024,time_ids=p['time_ids'],precision='bf16',master_parameters='float32',optimizer_states='float32',loss_dtype='float32',vae_dtype='float32',
        trainable_parameters=sum(v.numel() for v in params),initial_parameters_sha256=initial,final_parameters_sha256=final_hash,
        mean_training_loss=total/len(schedule),seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),protocol_sha256=sha(OUT/'protocol.json'),validation_used_for_training=False)
    if not check:
        assert updates==config.max_train_steps
        _save_checkpoint(unet,dest/'final',config,targets);summary['adapter_sha256']=sha(dest/'final/adapter_model.safetensors')
        summary['checkpoint']=str(dest/'final')
    write(dest/'training_summary.json',summary)
    
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    ap=ArgumentParser()
    ap.add_argument('arm',choices=['hint','zero'])
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    train(args.arm,args.check)
