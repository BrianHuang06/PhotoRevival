"""Frozen matched CFG1 evaluation: 250 existing material cases, 500 fresh outputs."""
from pathlib import Path
import json,gc,time,html
import numpy as np
import torch
from PIL import Image,ImageDraw
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol
from scripts.evaluation.evaluate_sdxl_1024_20261111_v3 import load
from scripts.evaluation.evaluate_all_textures_20261112 import measure,rgb,mask
from scripts.evaluation.evaluate_supervision_recipe_20261111_v2 import aggregate
from scripts.evaluation.restore_visible_damage_20261111 import compare
ROOT=Path(__file__).resolve().parents[2]
PREV=ROOT/'artifacts/evaluations/all_textures1024_20261112'
PROBE=ROOT/'artifacts/evaluations/material_repair_probe_20261112'
OUT=ROOT/'artifacts/evaluations/all_materials_cfg1_20261112'

def main():
    OUT.mkdir(exist_ok=True);parent=verify_protocol(PREV/'evaluation_protocol.json')
    rows=[r for r in read(PREV/'evaluation_cases.json') if r['group']=='materials']
    assert len(rows)==250 and len({r['texture'] for r in rows})==250
    assets={}
    for r in rows:
        for key in ['input','target','mask','effective_damage','alpha_support','trusted_reference']:
            assets[r[key]]=sha(r[key])
        for key,digest in r['hashes'].items():assert sha(r[key])==digest
    protocol=dict(parent_protocol_sha256=sha(PREV/'evaluation_protocol.json'),case_manifest_sha256=sha(PREV/'evaluation_cases.json'),
        script_sha256=sha(__file__),asset_hashes=assets,cases=rows,arms=['current','new'],outputs=500,fresh_inferences=500,reuse=0,
        settings=dict(resolution=1024,guidance=1.,strength=.95,planned_steps=30,actual_steps=28,seed=42,precision='BF16 UNet / FP32 VAE',mask='unchanged visible difference>=24; no dilation'),
        old_adapter_sha256=sha(Path(parent['old_adapter'])/'adapter_model.safetensors'),
        new_adapter_sha256=read(Path(read(parent['config'])['output_dir'])/'training_summary.json')['adapter_sha256'],
        interpretation='Known250materials/new29photo sources; CFG chosen after6-case probe, not independent blind test; no training or deployment',
        probe_protocol_sha256=sha(PROBE/'protocol.json'))
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
    else:write(OUT/'protocol.json',protocol)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    for arm,loader in [('current','old512'),('new','new1024')]:
        write(OUT/'execution.json',dict(status='running',stage=arm))
        pipe,emb=load(parent,loader);observed=[]
        hook=pipe.unet.register_forward_hook(lambda m,a,o:observed.append(str((o[0] if isinstance(o,tuple) else o.sample).dtype)))
        start=time.monotonic()
        for i,r in enumerate(rows):
            dest=OUT/r['id'];dest.mkdir(exist_ok=True);output=dest/(arm+'.png');recpath=dest/(arm+'.json')
            if recpath.exists():
                rec=read(recpath);assert rec['protocol_sha256']==sha(OUT/'protocol.json') and sha(output)==rec['output_sha256'];continue
            inp=rgb(r['input']);selected=mask(r['mask']);assert inp.shape==(1024,1024,3) and selected.any();observed.clear()
            with torch.inference_mode():
                latent=pipe(image=Image.fromarray(inp),mask_image=Image.fromarray(selected.astype('uint8')*255),width=1024,height=1024,
                    strength=.95,num_inference_steps=30,guidance_scale=1.,generator=torch.Generator('cuda').manual_seed(42),output_type='latent',**emb).images
                assert len(observed)==28 and set(observed)=={'torch.bfloat16'} and pipe.vae.dtype==torch.float32 and torch.isfinite(latent).all()
                decoded=pipe.vae.decode(latent.float()/pipe.vae.config.scaling_factor,return_dict=False)[0];assert torch.isfinite(decoded).all()
                raw=np.asarray(pipe.image_processor.postprocess(decoded,output_type='pil')[0]);result=inp.copy();result[selected]=raw[selected]
            assert np.array_equal(result[~selected],inp[~selected]);Image.fromarray(result).save(output)
            probe=PROBE/r['id']/(arm+'_g1.png');reproduction=None
            if probe.exists():
                assert sha(probe)==read(probe.with_suffix('.json'))['output_sha256']
                assert np.array_equal(result,rgb(probe));reproduction=dict(path=str(probe),pixel_identical=True)
            write(recpath,dict(id=r['id'],source=r['source'],arm=arm,metrics=measure(result,r),actual_steps=28,
                output_sha256=sha(output),input_sha256=sha(r['input']),mask_sha256=sha(r['mask']),protocol_sha256=sha(OUT/'protocol.json'),probe_reproduction=reproduction))
            write(OUT/'execution.json',dict(status='running',stage=arm,completed=i+1,total=250,seconds=time.monotonic()-start))
            if (i+1)%10==0 or i==0:print(f'{arm} {i+1}/250 {time.monotonic()-start:.0f}s',flush=True)
        hook.remove();del pipe,emb;gc.collect();torch.cuda.empty_cache()
    write(OUT/'execution.json',dict(status='running',stage='verification'))
    records={a:[] for a in ['input','current','new']};scores=[];reproduced=0
    for r in rows:
        inp=rgb(r['input']);selected=mask(r['mask']);metrics={'input':measure(inp,r)}
        for arm in ['current','new']:
            path=OUT/r['id']/(arm+'.png');rec=read(path.with_suffix('.json'));arr=rgb(path)
            assert sha(path)==rec['output_sha256'] and rec['protocol_sha256']==sha(OUT/'protocol.json') and rec['actual_steps']==28
            assert arr.shape==inp.shape and np.array_equal(arr[~selected],inp[~selected]);metrics[arm]=measure(arr,r);assert metrics[arm]==rec['metrics']
            reproduced+=int(rec['probe_reproduction'] is not None)
        for arm in records:records[arm].append(dict(id=r['id'],source=r['source'],metrics=metrics[arm]))
        old=metrics['current']['visible_damage_mse'];new=metrics['new']['visible_damage_mse'];initial=metrics['input']['visible_damage_mse']
        scores.append(dict(id=r['id'],texture=r['texture'],source=r['source'],metrics=metrics,new_vs_old_pct=(new/old-1)*100,new_vs_input_pct=(new/initial-1)*100,
            numeric_pass=new<initial and new<=old))
    assert reproduced==8
    macro={a:{k:float(np.mean([r['metrics'][k] for r in records[a] if r['metrics'][k] is not None])) for k in records[a][0]['metrics']} for a in records}
    source={};source_means={}
    for a in records:source[a],source_means[a]=aggregate(records[a])
    summary=dict(material_macro_means=macro,source_macro_means=source_means,new_vs_old_source=compare(source['new'],source['current']),
        new_vs_input_source=compare(source['new'],source['input']),new_better_than_old=sum(s['new_vs_old_pct']<0 for s in scores),
        new_better_than_input=sum(s['new_vs_input_pct']<0 for s in scores),numeric_pass_count=sum(s['numeric_pass'] for s in scores),materials=250,visual_review_pending=True)
    write(OUT/'summary.json',summary);write(OUT/'scorecard.json',scores)
    write(OUT/'verification.json',dict(passed=True,outputs=500,all_metrics_recomputed=True,outside_mask_changes=0,probe_outputs_exactly_reproduced=8))
    chosen={s['id'] for s in sorted(scores,key=lambda x:x['new_vs_old_pct'])[:4]+sorted(scores,key=lambda x:x['new_vs_old_pct'])[-4:]+sorted(scores,key=lambda x:x['new_vs_input_pct'])[-4:]}
    chosen.update(r['id'] for r in rows if r['texture'] in ['056.jpg','163.jpg','173.jpg','174.jpg','203.jpg'])
    cards=[];reviews=[]
    for r,s in zip(rows,scores):
        assets=[('参考',r['target']),('破损输入',r['input']),('旧模型 CFG1',str(OUT/r['id']/'current.png')),('新模型 CFG1',str(OUT/r['id']/'new.png'))]
        cards.append('<article><h2>'+html.escape(r['id'])+f" · 新/旧误差{s['new_vs_old_pct']:+.2f}%"+'</h2><div>'+''.join('<figure><a href="'+Path(path).as_uri()+'"><img loading="lazy" src="'+Path(path).as_uri()+'"></a><figcaption>'+label+'</figcaption></figure>' for label,path in assets)+'</div></article>')
        if r['id'] in chosen:
            selected=mask(r['mask']);_,x,y=max((int(selected[y:y+256,x:x+256].sum()),x,y) for x in range(0,769,128) for y in range(0,769,128))
            panel=Image.new('RGB',(1280,292),'white');d=ImageDraw.Draw(panel)
            for i,(label,path) in enumerate(assets):
                panel.paste(Image.open(path).convert('RGB').crop((x,y,x+256,y+256)),(i*256,0));d.text((i*256+4,264),['Reference','Input','Old CFG1','New CFG1'][i],fill='black')
            panel.paste(Image.fromarray(selected[y:y+256,x:x+256].astype('uint8')*255).convert('RGB'),(1024,0));d.text((1028,264),'Mask',fill='black')
            panel.save(OUT/r['id']/'detail.png');reviews.append(r['id'])
    write(OUT/'review_cases.json',reviews)
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>250素材CFG1对照</title><style>body{font:16px/1.7 sans-serif;margin:24px}article div{display:flex}figure{flex:1;min-width:0;margin:4px}img{width:100%}</style><h1>250素材：新旧模型CFG1对照</h1><p>同图片、选区、1024、强度0.95、种子42、28步。已知素材在新照片上的开发验证；视觉检查结论见报告。选区外不变由写回限制保证。</p><a href="scorecard.json">逐素材指标</a>'+''.join(cards),encoding='utf-8')
    write(OUT/'execution.json',dict(status='visual_review_pending',outputs=500));print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
