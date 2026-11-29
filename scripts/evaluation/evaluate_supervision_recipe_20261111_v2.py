"""Frozen all116-case, automatic-mask evaluation for the supervision recipe pilot."""
from pathlib import Path
from collections import defaultdict
from types import MethodType
import argparse
import json
import time
import numpy as np
import cv2
from PIL import Image,ImageOps
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/sdxl_supervision_recipe_20261111'


def rgb(path):
    with Image.open(path) as im:return np.asarray(ImageOps.exif_transpose(im).convert('RGB')).copy()


def mask(path):
    with Image.open(path) as im:a=np.asarray(ImageOps.exif_transpose(im).convert('L')).copy()
    assert np.isin(a,[0,255]).all()
    return a>0


def real_crop(image, support):
    h,w=support.shape
    # Native pixels only; padding is never reported as observed image content.
    hp,wp=max(h,512),max(w,512)
    image=np.pad(image,((0,hp-h),(0,wp-w),(0,0)),mode='edge')
    support=np.pad(support,((0,hp-h),(0,wp-w)),mode='constant')
    ys=sorted(set(range(0,hp-511,128))|{hp-512});xs=sorted(set(range(0,wp-511,128))|{wp-512})
    candidates=[(int(support[y:y+512,x:x+512].sum()),-y,-x) for y in ys for x in xs]
    _,ny,nx=max(candidates);y,x=-ny,-nx
    return image[y:y+512,x:x+512],support[y:y+512,x:x+512],dict(x=x,y=y,original_width=w,original_height=h)


def cases(p):
    rows=[]
    for r in read(Path(p['release'])/'validation.json'):
        for k,v in r['hashes'].items():assert sha(r[k])==v
        rows.append(dict(**r,group='validation',mask=r['automatic']))
    for r in read(OUT/'real_cases.json'):
        assert sha(r['input'])==r['input_sha256'] and sha(r['mask'])==r['mask_sha256']
        a,m,coords=real_crop(rgb(r['input']),mask(r['mask']))
        dest=OUT/'real_inputs'/r['id'];dest.mkdir(parents=True,exist_ok=True)
        for name,value in [('input',a),('mask',m.astype(np.uint8)*255)]:
            path=dest/(name+'.png')
            if path.exists():assert np.array_equal(np.asarray(Image.open(path)),value)
            else:Image.fromarray(value).save(path)
        write(dest/'crop.json',coords)
        rows.append(dict(id=r['id'],source=r['source_id'],group='real',input=str(dest/'input.png'),
                         mask=str(dest/'mask.png'),crop=coords,kind='real'))
    return rows


def metric(output,target,region,power=1):
    if not region.any():return None
    d=np.abs(output.astype(np.float64)-target.astype(np.float64))
    return float((d[region]**power).mean())


def metrics(output,r):
    target=rgb(r['target']);a=mask(r['automatic']);d=mask(r['alpha_support']);t=mask(r['trusted_reference'])
    erode=cv2.erode(a.astype(np.uint8),np.ones((3,3),np.uint8))>0
    dilate=cv2.dilate(a.astype(np.uint8),np.ones((3,3),np.uint8))>0
    return dict(normal_mae=metric(output,target,mask(r['protect'])),
        damage_mse=metric(output,target,mask(r['repair']),2),
        all_damage_mse=metric(output,target,mask(r['effective_damage']),2),
        all_normal_mae=metric(output,target,~d&t),
        boundary_normal_mae=metric(output,target,(dilate&~erode)&~d&t))


def load_pipeline(p,arm):
    import torch
    from peft import PeftModel
    from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl_inpaint import retrieve_latents
    from photo_revival.training.diffusion_mainline import DiffusionLoRAConfig
    from photo_revival.training.diffusion_lora_trainer import _load_inpaint_pipeline
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    config=DiffusionLoRAConfig.from_json(p['configs']['automatic']);pipe=_load_inpaint_pipeline(config)
    with torch.inference_mode():encoded=pipe.encode_prompt(config.prompt,device='cpu',do_classifier_free_guidance=True)
    embeddings={k:v.detach().to('cuda',dtype=torch.bfloat16) for k,v in zip(
        ('prompt_embeds','negative_prompt_embeds','pooled_prompt_embeds','negative_pooled_prompt_embeds'),encoded)}
    pipe.text_encoder=None;pipe.text_encoder_2=None;pipe.tokenizer=None;pipe.tokenizer_2=None
    if arm!='base':
        endpoint=Path(read(p['configs'][arm])['output_dir'])
        summary=read(endpoint/'training_summary.json')
        assert summary['protocol_sha256']==sha(OUT/'protocol.json') and summary['optimizer_steps']==142
        assert sha(endpoint/'final/adapter_model.safetensors')==summary['adapter_sha256']
        pipe.unet=PeftModel.from_pretrained(pipe.unet,str(endpoint/'final'),local_files_only=True,is_trainable=False)
    pipe.unet.to(device='cuda',dtype=torch.bfloat16).requires_grad_(False).eval()
    pipe.vae.to(device='cuda',dtype=torch.float32).requires_grad_(False).eval()
    pipe.vae.enable_slicing();pipe.vae.enable_tiling()
    def encode_fp32(self,image,generator):
        latent=retrieve_latents(self.vae.encode(image.float()),generator=generator)
        return latent.to(image.dtype)*self.vae.config.scaling_factor
    pipe._encode_vae_image=MethodType(encode_fp32,pipe)
    pipe.set_progress_bar_config(disable=True)
    return pipe,embeddings


def infer(arm):
    import torch
    from types import SimpleNamespace
    from photo_revival.training.method_lock import check_method_lock
    p=verify_protocol(OUT/'protocol.json')
    check_method_lock(SimpleNamespace(base_model=read(p['configs']['automatic'])['base_model']))
    rows=cases(p);pipe,embeddings=load_pipeline(p,arm);settings=p['evaluation']
    observed=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,r:observed.append(str((r[0] if isinstance(r,tuple) else r.sample).dtype)))
    start=time.monotonic()
    with torch.inference_mode():
        for i,r in enumerate(rows):
            dest=OUT/r['group']/r['id'];dest.mkdir(parents=True,exist_ok=True)
            record=dest/(arm+'.json');output=dest/(arm+'.png')
            if record.exists():
                old=read(record);assert old['protocol_sha256']==sha(OUT/'protocol.json') and sha(output)==old['output_sha256']
                continue
            inp=rgb(r['input']);support=mask(r['mask']);assert inp.shape==(512,512,3)
            restored=inp.copy();observed.clear()
            if support.any():
                latent=pipe(image=Image.fromarray(inp),mask_image=Image.fromarray(support.astype(np.uint8)*255),
                    height=512,width=512,strength=settings['strength'],num_inference_steps=settings['planned_steps'],
                    guidance_scale=settings['guidance'],generator=torch.Generator('cuda').manual_seed(settings['seed']),
                    output_type='latent',**embeddings).images
                assert len(observed)==settings['actual_steps'] and set(observed)=={'torch.bfloat16'}
                assert pipe.vae.dtype==torch.float32 and torch.isfinite(latent).all()
                decoded=pipe.vae.decode(latent.float()/pipe.vae.config.scaling_factor,return_dict=False)[0]
                assert torch.isfinite(decoded).all()
                generated=np.asarray(pipe.image_processor.postprocess(decoded,output_type='pil')[0])
                restored[support]=generated[support]
            assert np.array_equal(restored[~support],inp[~support])
            Image.fromarray(restored).save(output)
            write(record,dict(id=r['id'],source=r['source'],kind=r['kind'],group=r['group'],arm=arm,
                output=str(output),output_sha256=sha(output),input_sha256=sha(r['input']),mask_sha256=sha(r['mask']),
                protocol_sha256=sha(OUT/'protocol.json'),actual_steps=len(observed),
                metrics=metrics(restored,r) if r['group']=='validation' else None))
            if i%10==0:print(f'{arm}: {i+1}/{len(rows)} outputs, {time.monotonic()-start:.0f}s',flush=True)
    hook.remove()
    write(OUT/(arm+'_evaluation_complete.json'),dict(outputs=len(rows),seconds=time.monotonic()-start,
        protocol_sha256=sha(OUT/'protocol.json')))


def aggregate(records):
    per=defaultdict(lambda:defaultdict(list))
    for r in records:
        for key,value in r['metrics'].items():
            if value is not None:per[r['source']][key].append(value)
    source={s:{k:float(np.mean(v)) for k,v in fields.items()} for s,fields in per.items()}
    keys=sorted({k for fields in source.values() for k in fields})
    means={k:float(np.mean([fields[k] for fields in source.values() if k in fields])) for k in keys}
    return source,means


def paired_comparison(left,right):
    result={};rng=np.random.default_rng(20261111)
    for key in ('normal_mae','damage_mse','all_damage_mse','all_normal_mae','boundary_normal_mae'):
        sources=sorted(s for s in left if key in left[s] and s in right and key in right[s])
        a=np.array([left[s][key] for s in sources]);b=np.array([right[s][key] for s in sources])
        indices=rng.integers(0,len(sources),size=(5000,len(sources)))
        delta=(a-b);ci=np.quantile(delta[indices].mean(1),[.025,.975])
        result[key]=dict(left_mean=float(a.mean()),right_mean=float(b.mean()),difference=float(delta.mean()),
            percent_change=float((a.mean()/b.mean()-1)*100) if b.mean()!=0 else None,
            paired_source_bootstrap95=ci.tolist(),sources=len(sources),improved_sources=int((delta<0).sum()),
            excludes_zero=bool(ci[1]<0 or ci[0]>0))
    return result


def summarize():
    p=verify_protocol(OUT/'protocol.json');rows=cases(p);by_arm={};per_source={};means={}
    for arm in ('input','base','automatic','mixed'):
        records=[]
        for r in rows:
            if r['group']!='validation':continue
            if arm=='input':record=dict(source=r['source'],kind=r['kind'],id=r['id'],metrics=metrics(rgb(r['input']),r))
            else:
                record=read(OUT/'validation'/r['id']/(arm+'.json'))
                assert record['protocol_sha256']==sha(OUT/'protocol.json')
                assert sha(record['output'])==record['output_sha256']
            records.append(record)
        by_arm[arm]=records;per_source[arm],means[arm]=aggregate(records)
    comparisons={f'{a}_vs_{b}':paired_comparison(per_source[a],per_source[b]) for a,b in
                 [('mixed','automatic'),('mixed','base'),('automatic','base'),('mixed','input')]}
    c=comparisons['mixed_vs_automatic'];b=comparisons['mixed_vs_base']
    primary=('normal_mae','damage_mse')
    direction=all(c[k]['difference']<0 for k in primary) and c['all_damage_mse']['difference']<=0
    base_guard=all(b[k]['difference']<=0 for k in primary)
    confident=all(c[k]['paired_source_bootstrap95'][1]<0 for k in primary)
    per_kind={}
    for kind in sorted({r['kind'] for r in by_arm['base']}):
        per_kind[kind]={arm:aggregate([r for r in records if r['kind']==kind])[1] for arm,records in by_arm.items()}
    summaries={arm:read(Path(read(p['configs'][arm])['output_dir'])/'training_summary.json') for arm in p['arms']}
    assert summaries['automatic']['initial_parameters_sha256']==summaries['mixed']['initial_parameters_sha256']
    result=dict(means=means,per_kind=per_kind,comparisons=comparisons,training=summaries,
        numerical_gate=dict(both_primary_lower_and_all_damage_not_worse=direction,
            no_worse_than_base=base_guard,both_primary_bootstrap_intervals_below_zero=confident),
        visual_review_pending=True,production_changed=False,protocol_sha256=sha(OUT/'protocol.json'))
    write(OUT/'metrics_summary.json',result);write(OUT/'source_metrics.json',per_source)
    # All outputs, plus deterministic full-size sheets for real crops and worst validation regressions.
    from PIL import ImageDraw
    for group in ('real','validation'):
        selected=[r for r in rows if r['group']==group]
        if group=='validation':
            automatic={r['id']:r for r in by_arm['automatic']};mixed={r['id']:r for r in by_arm['mixed']}
            selected=sorted(selected,key=lambda r:(mixed[r['id']]['metrics']['normal_mae'] or 0)-(automatic[r['id']]['metrics']['normal_mae'] or 0),reverse=True)[:4]
        for start in range(0,len(selected),4):
            subset=selected[start:start+4];canvas=Image.new('RGB',(2048,548*len(subset)),'white');draw=ImageDraw.Draw(canvas)
            for y,r in enumerate(subset):
                paths=[r['input']]+[str(OUT/group/r['id']/(arm+'.png')) for arm in ('base','automatic','mixed')]
                for x,(label,path) in enumerate(zip(('input','base','automatic','mixed'),paths)):
                    canvas.paste(Image.fromarray(rgb(path)),(512*x,548*y));draw.text((512*x+4,548*y+514),r['id']+' '+label,fill='black')
            canvas.save(OUT/f'{group}_review_{start//4+1}.jpg',quality=97)
    cards=[]
    for r in rows:
        paths=[r['input']]+[str(OUT/r['group']/r['id']/(a+'.png')) for a in ('base','automatic','mixed')]
        cards.append('<article><h3>'+r['group']+' '+r['id']+'</h3>'+''.join('<figure><img loading="lazy" src="'+Path(path).as_uri()+'"><figcaption>'+label+'</figcaption></figure>' for label,path in zip(('input','base','automatic','mixed'),paths))+'</article>')
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>SDXL recipe pilot</title><style>body{font:16px sans-serif;margin:20px}article{border-bottom:1px solid #ccc}figure{display:inline-block;width:23%;margin:.5%}img{width:100%}</style><h1>SDXL＋LoRA：监督条件对照</h1><p>左至右：输入、基础SDXL、自动条件训练、混合条件训练。验证为512工作图；真实图片仅展示预先固定的512局部回归，非整图结果。</p>'+''.join(cards),encoding='utf-8')
    print(json.dumps(result['numerical_gate']),flush=True)
    print(json.dumps(means,indent=2),flush=True)


if __name__=='__main__':
    amendment=read(OUT/'evaluation_amendment.json')
    assert sha(__file__)==amendment['corrected_evaluator_sha256']
    assert sha(OUT/'protocol.json')==amendment['protocol_sha256']
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['base','automatic','mixed','summarize']);args=ap.parse_args()
    summarize() if args.action=='summarize' else infer(args.action)
