"""Matched1024 evaluation: original base, frozen512 adapter, newly trained1024 adapter."""
from pathlib import Path
from types import MethodType
import argparse,gc,time,json,html,zipfile
import numpy as np
import torch
from PIL import Image,ImageOps,ImageDraw
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol
from photo_revival.training.diffusion_mainline import DiffusionLoRAConfig
from photo_revival.training.diffusion_lora_trainer import _load_inpaint_pipeline
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from photo_revival import restoration_inputs as geometry
from scripts.evaluation.evaluate_supervision_recipe_20261111_v2 import metrics,aggregate,paired_comparison,rgb,mask

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/sdxl_train1024_20261111'

def prepare_real():
    p=verify_protocol(OUT/'protocol_v2.json');lock=read(ROOT/'configs/research_method_lock.json');torch.set_num_threads(4)
    detector=NativeZooScratchDetector(ROOT/lock['detector_config'],'cpu')
    for r in read(OUT/'real_cases.json'):
        assert sha(r['input'])==r['input_sha256'];dest=OUT/'real'/r['id'];dest.mkdir(parents=True,exist_ok=True)
        if (dest/'detection.json').exists():
            m=read(dest/'detection.json');assert sha(dest/'mask.png')==m['mask_sha256'];continue
        with Image.open(r['input']) as im:original=ImageOps.exif_transpose(im).convert('RGB')
        a=np.asarray(original);start=time.monotonic();det=detector.detect_with_details(a)
        assert det.metadata['threshold']==.1 and not det.metadata['uses_annotations']
        original.save(dest/'input.png');Image.fromarray(det.mask).save(dest/'mask.png')
        np.savez_compressed(dest/'score.npz',score=det.score)
        overlay=a.copy();selected=det.mask>0;overlay[selected]=np.rint(.55*a[selected]+.45*np.array([255,30,30])).astype(np.uint8)
        Image.fromarray(overlay).save(dest/'overlay.png')
        write(dest/'detection.json',dict(id=r['id'],input_sha256=r['input_sha256'],mask_sha256=sha(dest/'mask.png'),
            score_sha256=sha(dest/'score.npz'),saved_input_sha256=sha(dest/'input.png'),
            selected_fraction=float(selected.mean()),metadata=det.metadata,seconds=time.monotonic()-start,protocol_sha256=sha(OUT/'protocol_v2.json')))
        print('Fresh real detection',r['id'],flush=True)

def cases(p):
    rows=[dict(r,group='validation',mask=r['automatic']) for r in read(Path(p['release'])/'validation.json')]
    for r in rows:
        assert all(sha(r[k])==h for k,h in r['hashes'].items())
    for r in read(OUT/'real_cases.json'):
        dest=OUT/'real'/r['id'];det=read(dest/'detection.json')
        assert sha(dest/'mask.png')==det['mask_sha256'] and sha(dest/'input.png')==det['saved_input_sha256']
        assert sha(dest/'score.npz')==det['score_sha256']
        with np.load(dest/'score.npz') as data:assert np.array_equal(data['score']>=.1,mask(dest/'mask.png'))
        assert np.array_equal(rgb(r['input']),rgb(dest/'input.png'))
        rows.append(dict(id=r['id'],source=r.get('source_id',r['id']),group='real',kind='real',
            input=str(dest/'input.png'),mask=str(dest/'mask.png')))
    return rows

def load(p,arm):
    from peft import PeftModel
    from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl_inpaint import retrieve_latents
    config=DiffusionLoRAConfig.from_json(p['config']);pipe=_load_inpaint_pipeline(config)
    with torch.inference_mode():encoded=pipe.encode_prompt(config.prompt,device='cpu',do_classifier_free_guidance=True)
    embeddings={k:v.detach().to('cuda',dtype=torch.bfloat16) for k,v in zip(
        ('prompt_embeds','negative_prompt_embeds','pooled_prompt_embeds','negative_pooled_prompt_embeds'),encoded)}
    pipe.text_encoder=None;pipe.text_encoder_2=None;pipe.tokenizer=None;pipe.tokenizer_2=None;gc.collect()
    if arm!='base':
        endpoint=Path(p['old_adapter']) if arm=='old512' else Path(config.output_dir)/'final'
        if arm=='new1024':
            summary=read(endpoint.parent/'training_summary.json')
            assert summary['protocol_sha256']==sha(OUT/'protocol_v2.json') and summary['optimizer_steps']==p['budget']['optimizer_updates']
            assert summary['resolution']==1024 and sha(endpoint/'adapter_model.safetensors')==summary['adapter_sha256']
        pipe.unet=PeftModel.from_pretrained(pipe.unet,str(endpoint),local_files_only=True,is_trainable=False)
    pipe.unet.to(device='cuda',dtype=torch.bfloat16).requires_grad_(False).eval()
    pipe.vae.to(device='cuda',dtype=torch.float32).requires_grad_(False).eval();pipe.vae.enable_slicing();pipe.vae.enable_tiling()
    def encode_fp32(self,image,generator):
        latent=retrieve_latents(self.vae.encode(image.float()),generator=generator)
        return latent.to(image.dtype)*self.vae.config.scaling_factor
    pipe._encode_vae_image=MethodType(encode_fp32,pipe);pipe.set_progress_bar_config(disable=True)
    return pipe,embeddings

def infer(arm):
    p=verify_protocol(OUT/'protocol_v2.json');settings=p['evaluation'];torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=sorted(cases(p),key=lambda r:0 if r['group']=='real' else 1);pipe,embeddings=load(p,arm);observed=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,r:observed.append(str((r[0] if isinstance(r,tuple) else r.sample).dtype)))
    start=time.monotonic()
    with torch.inference_mode():
        for i,r in enumerate(rows):
            dest=OUT/r['group']/r['id'];dest.mkdir(parents=True,exist_ok=True)
            output=dest/(arm+'.png');record=dest/(arm+'.json')
            if record.exists():
                rec=read(record);assert sha(output)==rec['output_sha256'] and rec['protocol_sha256']==sha(OUT/'protocol_v2.json');continue
            original=Image.fromarray(rgb(r['input']));support=Image.fromarray(mask(r['mask']).astype(np.uint8)*255)
            work,fitted=geometry.prepare_working_image(original,1024);wm=geometry.mask_to_working(support,fitted,work.size)
            observed.clear();a=np.asarray(work);selected=np.asarray(wm)>0;result=a.copy();started=time.monotonic()
            if selected.any():
                latent=pipe(image=work,mask_image=wm,width=work.width,height=work.height,strength=settings['strength'],
                    num_inference_steps=settings['planned_steps'],guidance_scale=settings['guidance'],
                    generator=torch.Generator('cuda').manual_seed(settings['seed']),output_type='latent',**embeddings).images
                assert len(observed)==settings['actual_steps'] and set(observed)=={'torch.bfloat16'}
                assert pipe.vae.dtype==torch.float32 and torch.isfinite(latent).all()
                decoded=pipe.vae.decode(latent.float()/pipe.vae.config.scaling_factor,return_dict=False)[0]
                assert torch.isfinite(decoded).all()
                raw=pipe.image_processor.postprocess(decoded,output_type='pil')[0]
                result[selected]=np.asarray(raw)[selected]
                if r['group']=='real':raw.save(dest/(arm+'_raw.png'))
            restored=np.asarray(geometry.to_original(Image.fromarray(result),fitted,original.size))
            inp=np.asarray(original);ms=np.asarray(support)>0;final=inp.copy();final[ms]=restored[ms]
            assert np.array_equal(final[~ms],inp[~ms]);Image.fromarray(final).save(output)
            rec=dict(id=r['id'],source=r['source'],kind=r['kind'],group=r['group'],arm=arm,output=str(output),
                output_sha256=sha(output),input_sha256=sha(r['input']),mask_sha256=sha(r['mask']),
                working_size=list(work.size),original_size=list(original.size),actual_steps=len(observed),
                outside_mask_changed_pixels=0,seconds=time.monotonic()-started,protocol_sha256=sha(OUT/'protocol_v2.json'),
                metrics=metrics(final,r) if r['group']=='validation' else None)
            write(record,rec)
            if (i+1)%4==0 or i==0:print(f'{arm} {i+1}/{len(rows)} {time.monotonic()-start:.0f}s',flush=True)
    hook.remove();write(OUT/(arm+'_complete.json'),dict(outputs=len(rows),seconds=time.monotonic()-start,protocol_sha256=sha(OUT/'protocol_v2.json')))

def summarize():
    p=verify_protocol(OUT/'protocol_v2.json');rows=cases(p);records={};source={};means={};verified=0
    for arm in ('input','base','old512','new1024'):
        rr=[]
        for r in rows:
            if arm=='input':
                if r['group']=='real':continue
                rec=dict(source=r['source'],kind=r['kind'],id=r['id'],metrics=metrics(rgb(r['input']),r))
            else:
                dest=OUT/r['group']/r['id'];rec=read(dest/(arm+'.json'))
                assert sha(rec['output'])==rec['output_sha256'] and rec['protocol_sha256']==sha(OUT/'protocol_v2.json')
                out=rgb(rec['output']);inp=rgb(r['input']);a=mask(r['mask'])
                assert out.shape==inp.shape and np.array_equal(out[~a],inp[~a])
                assert rec['actual_steps']==(28 if a.any() else 0)
                if r['group']=='validation':
                    computed=metrics(out,r)
                    for k,v in computed.items():
                        assert (v is None and rec['metrics'][k] is None) or (v is not None and abs(v-rec['metrics'][k])<1e-8)
                verified+=1
            if r['group']=='validation':rr.append(rec)
        records[arm]=rr;source[arm],means[arm]=aggregate(rr)
    comparisons={f'new1024_vs_{arm}':paired_comparison(source['new1024'],source[arm]) for arm in ('input','base','old512')}
    numerics=all(comparisons['new1024_vs_'+arm][k]['difference']<=0 for arm in ('base','old512')
        for k in ('damage_mse','normal_mae','all_damage_mse')) and comparisons['new1024_vs_input']['all_damage_mse']['difference']<0
    kinds=sorted({r['kind'] for r in records['input']})
    result=dict(means=means,comparisons=comparisons,per_kind={k:{a:aggregate([r for r in rr if r['kind']==k])[1]
        for a,rr in records.items()} for k in kinds},numerical_gate_passed=numerics,visual_review_pending=True,
        protocol_sha256=sha(OUT/'protocol_v2.json'),production_changed=False)
    write(OUT/'metrics_summary.json',result);write(OUT/'source_metrics.json',source)
    cards=[]
    for r in rows:
        dest=OUT/r['group']/r['id'];labels=['Input','Base SDXL','512-trained LoRA','1024-trained LoRA']
        paths=[r['input']]+[str(dest/(a+'.png')) for a in ('base','old512','new1024')]
        if r['group']=='real':
            canvas=Image.new('RGB',(2048,560),'white');draw=ImageDraw.Draw(canvas)
            for j,(label,path) in enumerate(zip(labels,paths)):
                im=ImageOps.contain(Image.open(path),(504,512));canvas.paste(im,(j*512+(512-im.width)//2,(512-im.height)//2))
                draw.text((j*512+5,520),r['id']+' '+label,fill='black')
            canvas.save(dest/'comparison.jpg',quality=97)
        cards.append('<article><h3>'+r['group']+' '+r['id']+'</h3><div>'+''.join(
            '<figure><a href="'+Path(path).as_uri()+'"><img loading="lazy" src="'+Path(path).as_uri()+'"></a><figcaption>'+label+'</figcaption></figure>'
            for label,path in zip(labels,paths))+'</div></article>')
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>1024重训对比</title><style>body{font:16px sans-serif;margin:24px}article div{display:flex}figure{width:25%;margin:4px}img{width:100%}</style><h1>1024重训与推理测试</h1><p>同一1024输入、自动检测掩膜和推理参数。旧LoRA训练512；新LoRA训练1024。开发验证与历史真实回归，不是盲测。数值通过：'+str(numerics)+'</p>'+''.join(cards),encoding='utf-8')
    with zipfile.ZipFile(OUT/'restored_photos.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for r in rows:
            if r['group']=='real':
                for name in ('input.png','mask.png','overlay.png','new1024.png','comparison.jpg'):
                    path=OUT/'real'/r['id']/name;z.write(path,f'{r["id"]}/{name}')
        for name in ('protocol.json','metrics_summary.json'):z.write(OUT/name,name)
    write(OUT/'delivery_verification.json',dict(passed=True,outputs=verified,metric_recomputation=True,outside_mask_changes=0,
        training=read(Path(read(p['config'])['output_dir'])/'training_summary.json'),protocol_sha256=sha(OUT/'protocol_v2.json')))
    print(json.dumps(result['means']),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare_real','base','old512','new1024','summarize']);a=ap.parse_args()
    if a.action=='prepare_real':prepare_real()
    elif a.action=='summarize':summarize()
    else:infer(a.action)
