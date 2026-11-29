"""Frozen native512 full-photo comparison: base diffusion, trained LoRA, historical A."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time
from types import MethodType

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
from PIL import Image,ImageOps

OUT=ROOT/'artifacts/evaluations/sdxl_r8_full_20261109'
CORE=384;HALO=64;SIDE=512


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def rgb(path):
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert('RGB'))


def mask_array(path):
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert('L'))


def cases(group):
    rows=read(OUT/f'{group}_cases.json')
    if group=='real':
        order=read(OUT/'protocol.json')['evaluation']['focus_ids']
        rows.sort(key=lambda r:(order.index(r['id']) if r['id'] in order else 99,r['id']))
    return rows


def verify_inputs():
    p=read(OUT/'protocol.json')
    for file,digest in p['training_code_hashes'].items():
        assert sha(file)==digest,file
    for name,digest in p['evaluation_manifests'].items():
        assert sha(OUT/name)==digest,name
    d=p['detector'];assert sha(d['config'])==d['config_sha256'] and sha(d['checkpoint'])==d['checkpoint_sha256']
    for old in ('face_loss_20261104','fullflow_A_20261107'):
        previous=read(ROOT/f'artifacts/evaluations/{old}/protocol.json')
        assert previous['detector_sha256']==d['config_sha256'],'Cached mask detector differs'
    for group in ('real','held','validation'):
        for row in cases(group):
            if group=='real':
                assert sha(row['input'])==row['input_sha256'] and sha(row['mask'])==row['mask_sha256']
                assert sha(row['A']['path'])==row['A']['sha256']
            else:
                for key,digest in row['file_hashes'].items():
                    assert sha(row[key])==digest
    return p


def freeze():
    p=verify_inputs()
    execution=read(OUT/'training_execution.json');summary=execution['summary']
    assert execution['returncode']==0 and summary['optimizer_steps']==429
    assert summary['train_samples']==1713 and summary['precision']=='bf16'
    assert summary['trainer_sha256']==sha(ROOT/'src/photo_revival/training/diffusion_lora_trainer.py')
    checkpoint=Path(summary['checkpoint'])/'adapter_model.safetensors'
    assert sha(checkpoint)==execution['checkpoint_sha256']
    dst=OUT/'evaluation_implementation.json'
    expected=dict(evaluator_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),
        checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
        implementation_notes=['Native512/halo64/core384 for ALL images, including validation.',
            'VAE kept FP32 for encode and decode; UNet inference BF16; all arms identical precision.',
            'Pipeline returns latents; manual FP32 decode skips optional watermark in both arms.',
            'Masks are reused byte-for-byte; no detector training, mask expansion, retuning or mild enhancement.',
            'Metrics cannot establish quality outside the limited paired/reference scope.'])
    if dst.exists():
        assert read(dst)==expected,'Evaluation implementation changed after freeze'
    else:
        write(dst,expected)
    print('Frozen evaluation code, final LoRA, detector and all image/mask hashes',flush=True)


def tiles(array,mask):
    h,w=mask.shape
    pad=((HALO,((h+CORE-1)//CORE)*CORE-h+HALO),(HALO,((w+CORE-1)//CORE)*CORE-w+HALO))
    image=np.pad(array,(*pad,(0,0)),mode='reflect');support=np.pad(mask,pad,mode='reflect')
    for y in range(0,h,CORE):
        for x in range(0,w,CORE):
            rh,rw=min(CORE,h-y),min(CORE,w-x)
            if (mask[y:y+rh,x:x+rw]>0).any():
                yield y,x,rh,rw,image[y:y+SIDE,x:x+SIDE],support[y:y+SIDE,x:x+SIDE]


def load_pipeline(arm):
    import torch
    from peft import PeftModel
    from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl_inpaint import retrieve_latents
    from photo_revival.training.diffusion_mainline import DiffusionLoRAConfig
    from photo_revival.training.diffusion_lora_trainer import _load_inpaint_pipeline
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    config=DiffusionLoRAConfig.from_json(OUT/'training_config.json')
    pipe=_load_inpaint_pipeline(config)
    with torch.inference_mode():
        encoded=pipe.encode_prompt(config.prompt,device='cpu',do_classifier_free_guidance=True)
    embeddings={k:v.detach().to('cuda',dtype=torch.bfloat16) for k,v in zip(
        ('prompt_embeds','negative_prompt_embeds','pooled_prompt_embeds','negative_pooled_prompt_embeds'),encoded)}
    pipe.text_encoder=None;pipe.text_encoder_2=None;pipe.tokenizer=None;pipe.tokenizer_2=None
    if arm=='lora':
        endpoint=Path(read(OUT/'evaluation_implementation.json')['checkpoint']).parent
        pipe.unet=PeftModel.from_pretrained(pipe.unet,str(endpoint),local_files_only=True,is_trainable=False)
    pipe.unet.to(device='cuda',dtype=torch.bfloat16).requires_grad_(False).eval()
    pipe.vae.to(device='cuda',dtype=torch.float32).requires_grad_(False).eval()
    pipe.vae.enable_slicing();pipe.vae.enable_tiling()
    # Diffusers otherwise casts the VAE back to the BF16 input dtype after each encode.
    def encode_fp32(self,image,generator):
        dtype=image.dtype
        assert not isinstance(generator,list)
        latent=retrieve_latents(self.vae.encode(image.float()),generator=generator)
        return latent.to(dtype)*self.vae.config.scaling_factor
    pipe._encode_vae_image=MethodType(encode_fp32,pipe)
    pipe.set_progress_bar_config(disable=True)
    return pipe,embeddings


def infer(arm):
    import torch
    p=verify_inputs();f=read(OUT/'evaluation_implementation.json')
    assert f['evaluator_sha256']==sha(__file__) and f['protocol_sha256']==sha(OUT/'protocol.json')
    assert sha(f['checkpoint'])==f['checkpoint_sha256']
    pipe,embeddings=load_pipeline(arm)
    settings=p['evaluation'];started=time.monotonic();total_tiles=0
    step_records=[]
    def observe(model,args,result):
        value=result[0] if isinstance(result,tuple) else result.sample
        step_records.append(str(value.dtype))
    hook=pipe.unet.register_forward_hook(observe)
    with torch.inference_mode():
        for group in ('real','held','validation'):
            for number,row in enumerate(cases(group),1):
                dest=OUT/group/row['id'];dest.mkdir(parents=True,exist_ok=True)
                record_path=dest/f'{arm}.json';output_path=dest/f'{arm}.png'
                if record_path.exists():
                    old=read(record_path)
                    assert old['protocol_sha256']==sha(OUT/'protocol.json') and old['evaluation_sha256']==sha(OUT/'evaluation_implementation.json')
                    assert sha(output_path)==old['output_sha256']
                    continue
                array=rgb(row['input']);mask=mask_array(row['mask']);assert mask.shape==array.shape[:2]
                assert np.isin(mask,[0,255]).all()
                result=array.copy();count=0;case_start=time.monotonic();step_records.clear()
                for y,x,rh,rw,tile,support in tiles(array,mask):
                    local=len(step_records)
                    latents=pipe(image=Image.fromarray(tile),mask_image=Image.fromarray(support),
                        height=SIDE,width=SIDE,strength=settings['strength'],
                        num_inference_steps=settings['planned_steps'],guidance_scale=settings['guidance'],
                        generator=torch.Generator('cuda').manual_seed(settings['seed']),output_type='latent',**embeddings).images
                    assert len(step_records)-local==settings['actual_steps']
                    assert all(t=='torch.bfloat16' for t in step_records[local:])
                    assert pipe.vae.dtype==torch.float32 and torch.isfinite(latents).all()
                    decoded=pipe.vae.decode(latents.float()/pipe.vae.config.scaling_factor,return_dict=False)[0]
                    assert torch.isfinite(decoded).all()
                    pixels=np.array(pipe.image_processor.postprocess(decoded,output_type='pil')[0])
                    region=pixels[HALO:HALO+rh,HALO:HALO+rw]
                    selected=mask[y:y+rh,x:x+rw]>0
                    result[y:y+rh,x:x+rw][selected]=region[selected]
                    count+=1;total_tiles+=1
                    if count%12==0:
                        print(f'{arm} {group} {row["id"]} tile {count}',flush=True)
                assert np.array_equal(result[mask==0],array[mask==0])
                Image.fromarray(result).save(output_path)
                write(record_path,dict(id=row['id'],arm=arm,group=group,input_sha256=sha(row['input']),
                    mask_sha256=sha(row['mask']),output_sha256=sha(output_path),output=str(output_path),
                    protocol_sha256=sha(OUT/'protocol.json'),evaluation_sha256=sha(OUT/'evaluation_implementation.json'),
                    outside_mask_changed=0,size=[array.shape[1],array.shape[0]],tiles=count,
                    actual_unet_calls=len(step_records),seconds=time.monotonic()-case_start))
                print(f'{arm} {group} {number}/{len(cases(group))} {row["id"]}: {count} tiles, {time.monotonic()-case_start:.1f}s',flush=True)
    hook.remove()
    write(OUT/f'{arm}_completion.json',dict(complete=True,new_tiles=total_tiles,seconds=time.monotonic()-started,
          evaluation_sha256=sha(OUT/'evaluation_implementation.json')))


def metric(output,target,region,power=1):
    if not region.any():
        return None
    delta=np.abs(output.astype(np.float64)-target.astype(np.float64))[region]
    return float(np.mean(delta**power))


def measure():
    from photo_revival.current_restoration import CurrentRestorationPipeline
    pipe=CurrentRestorationPipeline('cuda').load()
    results=[]
    for group in ('held','validation'):
        for row in cases(group):
            x=rgb(row['input']);target=rgb(row['target']);mask=mask_array(row['mask'])>0
            damage=np.max(abs(x.astype(int)-target.astype(int)),axis=2)>2
            dest=OUT/group/row['id'];dest.mkdir(parents=True,exist_ok=True)
            a_path=dest/'A.png'
            if not a_path.exists():
                a,_=pipe.repair(x,mask.astype(np.uint8)*255);Image.fromarray(a).save(a_path)
            outputs={'input':x,'A':rgb(a_path),'base':rgb(dest/'base.png'),'lora':rgb(dest/'lora.png')}
            for arm,z in outputs.items():
                assert np.array_equal(z[~mask],x[~mask])
                results.append(dict(id=row['id'],source=row['source'],group=group,kind=row['kind'],arm=arm,
                    normal_mae=metric(z,target,mask & ~damage),damage_mse=metric(z,target,mask & damage,2),
                    all_damage_mse=metric(z,target,damage,2),whole_normal_mae=metric(z,target,~damage),
                    selected_normal_pixels=int((mask & ~damage).sum()),selected_damage_pixels=int((mask & damage).sum())))
            print('Measured',group,row['id'],flush=True)
    write(OUT/'paired_metrics.json',results)
    groups={}
    for group in ('held','validation'):
        subset=[r for r in results if r['group']==group]
        groups[group]={}
        for kind in ['all',*sorted({r['kind'] for r in subset})]:
            group_rows=subset if kind=='all' else [r for r in subset if r['kind']==kind]
            groups[group][kind]={}
            for arm in ('input','A','base','lora'):
                arm_rows=[r for r in group_rows if r['arm']==arm];aggregate={}
                for key in ('normal_mae','damage_mse','all_damage_mse','whole_normal_mae'):
                    source_means={s:float(np.mean([r[key] for r in arm_rows if r['source']==s and r[key] is not None]))
                        for s in sorted({r['source'] for r in arm_rows}) if any(r['source']==s and r[key] is not None for r in arm_rows)}
                    aggregate[key]=dict(mean=float(np.mean(list(source_means.values()))) if source_means else None,
                                        sources=source_means)
                groups[group][kind][arm]=aggregate
    write(OUT/'metrics_summary.json',groups)


def verify():
    p=verify_inputs();f=read(OUT/'evaluation_implementation.json')
    assert f['evaluator_sha256']==sha(__file__)
    count=0
    for group in ('real','held','validation'):
        for row in cases(group):
            x=rgb(row['input']);mask=mask_array(row['mask'])>0
            for arm in ('base','lora'):
                dest=OUT/group/row['id'];record=read(dest/f'{arm}.json');z=rgb(dest/f'{arm}.png')
                assert sha(dest/f'{arm}.png')==record['output_sha256']
                assert record['input_sha256']==sha(row['input']) and record['mask_sha256']==sha(row['mask'])
                assert z.shape==x.shape and np.array_equal(z[~mask],x[~mask])
                assert record['actual_unet_calls']==4*record['tiles']
                count+=1
    write(OUT/'output_verification.json',dict(passed=True,full_resolution_diffusion_outputs=count,
          real_photos=60,paired_photos=222,outside_masks_unchanged=True,detector_unchanged=True,
          evaluator_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json')))
    print('Verified',count,'original-size outputs',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','base','lora','measure','verify'])
    action=parser.parse_args().action
    if action in ('base','lora'):
        infer(action)
    else:
        globals()[action]()
