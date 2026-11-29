"""Matched material-by-material evaluation, with independently saved masks."""
from pathlib import Path
import argparse,json,time,html,gc
import numpy as np
import torch
from PIL import Image,ImageOps,ImageDraw
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from photo_revival import restoration_inputs as geometry
from scripts.evaluation.evaluate_sdxl_1024_20261111_v3 import load
from scripts.evaluation.evaluate_supervision_recipe_20261111_v2 import rgb,mask,aggregate
from scripts.evaluation.restore_visible_damage_20261111 import compare

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/all_textures1024_20261112'
DATA=Path('D:/PhotoRevivalData/datasets/all_textures1024_detail_20261112')
PREV=ROOT/'artifacts/evaluations/visible_damage1024_20261111'

def prepare():
    assert not (OUT/'protocol.json').exists(),'Prepare evaluation before freezing training'
    rows=[]
    for r in read(DATA/'validation.json'):
        rows.append(dict(r,id='material_'+r['id'],group='materials',mask=r['full_coverage_condition']))
    for r in read(Path('D:/PhotoRevivalData/datasets/sdxl_texture_validation_1024_20261111')/'validation.json'):
        old=PREV/'cases'/r['id'];rec=read(old/'record.json');assert sha(old/'restored.png')==rec['output_sha256']
        rows.append(dict(r,id='regression_'+r['id'],group='regression',mask=str(PREV/'masks'/r['id']/'mask.png'),
            current_reuse=str(old/'restored.png'),current_record=str(old/'record.json'),current_protocol=str(PREV/'protocol.json')))
    lock=read(ROOT/'configs/research_method_lock.json');detector=NativeZooScratchDetector(ROOT/lock['detector_config'],'cuda');torch.set_num_threads(4)
    for r in read(ROOT/'artifacts/evaluations/sdxl_train1024_20261111/real_cases.json'):
        assert sha(r['input'])==r['input_sha256'];dest=OUT/'real_inputs'/r['id'];dest.mkdir(parents=True,exist_ok=True)
        with Image.open(r['input']) as im:a=np.asarray(ImageOps.exif_transpose(im).convert('RGB')).copy()
        det=detector.detect_with_details(a);assert det.metadata['threshold']==.1 and not det.metadata['uses_annotations']
        Image.fromarray(a).save(dest/'input.png');Image.fromarray(det.mask).save(dest/'mask.png')
        write(dest/'detection.json',dict(metadata=det.metadata,source_sha256=r['input_sha256'],mask_sha256=sha(dest/'mask.png')))
        rows.append(dict(id='real_'+r['id'],source=r.get('source_id',r['id']),group='real',kind='real',input=str(dest/'input.png'),mask=str(dest/'mask.png')))
    assert len(rows)==374
    write(OUT/'evaluation_cases.json',rows)

def measure(out,r):
    if r['group']=='real':return None
    target=rgb(r['target']).astype(np.float64);inp=rgb(r['input']).astype(np.float64);delta=out.astype(np.float64)-target
    selected=mask(r['mask']);effective=mask(r['effective_damage']);support=mask(r['alpha_support']);trust=mask(r['trusted_reference'])
    def score(region,power=2):return float((np.abs(delta[region])**power).mean()) if region.any() else None
    return dict(visible_damage_mse=score(selected),all_damage_mse=score(effective),faint_damage_mse=score(effective&~selected),
        normal_mae=score(~support&trust,1),outside_mask_mae=float(np.abs(out.astype(np.float64)-inp)[~selected].mean()))

def infer(arm,only_reproduction=False):
    p=verify_protocol(OUT/'evaluation_protocol.json');rows=read(OUT/'evaluation_cases.json')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    pipe,emb=load(p,'old512' if arm=='current' else 'new1024');observed=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,r:observed.append(str((r[0] if isinstance(r,tuple) else r.sample).dtype)))
    start=time.monotonic();count=0;reused=0
    # Real photos first, then all250 materials, followed by the unchanged regression set.
    rows=sorted(rows,key=lambda r: {'real':0,'materials':1,'regression':2}[r['group']])
    if only_reproduction:
        assert arm=='current'
        rows=[r for r in rows if r['id']=='regression_clean_near_000022_fine_texture']
        assert len(rows)==1
    with torch.inference_mode():
        for i,r in enumerate(rows):
            dest=OUT/'evaluation'/r['id'];dest.mkdir(parents=True,exist_ok=True);record=dest/(arm+'.json');output=dest/(arm+'.png')
            if record.exists():
                rec=read(record);assert rec['protocol_sha256']==sha(OUT/'evaluation_protocol.json') and sha(output)==rec['output_sha256'];continue
            observed.clear();started=time.monotonic();inp=rgb(r['input']);support=mask(r['mask'])
            lineage=None
            reproduce=arm=='current' and r['id']=='regression_clean_near_000022_fine_texture'
            if arm=='current' and 'current_reuse' in r and not reproduce:
                original_record=read(r['current_record']);assert sha(r['current_reuse'])==original_record['output_sha256']
                final=rgb(r['current_reuse']);reused+=1;steps=original_record['actual_steps']
                lineage=dict(output=r['current_reuse'],record=r['current_record'],protocol=r['current_protocol'],verified_settings='same checkpoint/prompt/1024/seed42/strength0.95/28 actual steps/CFG7.5/BF16 UNet FP32 VAE')
            else:
                original=Image.fromarray(inp);work,fitted=geometry.prepare_working_image(original,1024)
                wm=geometry.mask_to_working(Image.fromarray(support.astype(np.uint8)*255),fitted,work.size)
                selected=np.asarray(wm)>0;result=np.asarray(work).copy()
                if selected.any():
                    latent=pipe(image=work,mask_image=wm,width=work.width,height=work.height,strength=.95,num_inference_steps=30,guidance_scale=7.5,
                        generator=torch.Generator('cuda').manual_seed(42),output_type='latent',**emb).images
                    assert len(observed)==28 and set(observed)=={'torch.bfloat16'} and pipe.vae.dtype==torch.float32 and torch.isfinite(latent).all()
                    decoded=pipe.vae.decode(latent.float()/pipe.vae.config.scaling_factor,return_dict=False)[0];assert torch.isfinite(decoded).all()
                    raw=np.asarray(pipe.image_processor.postprocess(decoded,output_type='pil')[0]);result[selected]=raw[selected];count+=1
                restored=np.asarray(geometry.to_original(Image.fromarray(result),fitted,original.size));final=inp.copy();final[support]=restored[support];steps=len(observed)
                if reproduce:
                    assert np.array_equal(final,rgb(r['current_reuse'])),'Current checkpoint reproduction changed; invalidate reuse before reporting'
                    lineage=dict(reproduced_from=r['current_reuse'],pixel_identical=True,record=r['current_record'])
                    write(OUT/'current_reproduction.json',dict(passed=True,id=r['id'],prior_output_sha256=sha(r['current_reuse']),pixel_identical=True))
            assert np.array_equal(final[~support],inp[~support]);Image.fromarray(final).save(output)
            rec=dict(id=r['id'],source=r['source'],group=r['group'],arm=arm,output_sha256=sha(output),protocol_sha256=sha(OUT/'evaluation_protocol.json'),
                input_sha256=sha(r['input']),mask_sha256=sha(r['mask']),actual_steps=steps,seconds=time.monotonic()-started,outside_mask_changes=0,
                lineage=lineage,metrics=measure(final,r))
            write(record,rec);write(OUT/'execution.json',dict(stage='evaluation',arm=arm,completed=i+1,total=len(rows),fresh_inferences=count,reused=reused,seconds=time.monotonic()-start))
            if (i+1)%10==0 or i==0:print(f'{arm} {i+1}/{len(rows)}; {time.monotonic()-start:.0f}s',flush=True)
    hook.remove()
    if only_reproduction:assert read(OUT/'current_reproduction.json')['passed']
    else:write(OUT/(arm+'_evaluation_complete.json'),dict(outputs=len(rows),fresh_inferences_this_stage=count,reused_this_stage=reused,seconds=time.monotonic()-start))

def summarize():
    verify_protocol(OUT/'evaluation_protocol.json');rows=read(OUT/'evaluation_cases.json');records={a:[] for a in ['input','current','new']};cards=[]
    for r in rows:
        inp=rgb(r['input']);selected=mask(r['mask']);paths=[r['input']]
        if r['group']!='real':records['input'].append(dict(id=r['id'],source=r['source'],group=r['group'],texture=r.get('texture'),metrics=measure(inp,r)))
        for arm in ['current','new']:
            dest=OUT/'evaluation'/r['id'];rec=read(dest/(arm+'.json'));path=dest/(arm+'.png');assert sha(path)==rec['output_sha256']
            assert rec['protocol_sha256']==sha(OUT/'evaluation_protocol.json')
            out=rgb(path);assert out.shape==inp.shape and np.array_equal(out[~selected],inp[~selected]);mm=measure(out,r)
            assert rec['actual_steps']==(28 if selected.any() else 0)
            if mm is not None:
                for k,v in mm.items():assert (v is None and rec['metrics'][k] is None) or (v is not None and abs(v-rec['metrics'][k])<1e-8)
                records[arm].append(dict(id=r['id'],source=r['source'],group=r['group'],texture=r.get('texture'),metrics=mm))
            paths.append(str(path))
        labels=['破损输入','当前模型','新训练模型']
        if r['group']!='real':paths.insert(0,r['target']);labels.insert(0,'近干净参考')
        cards.append('<article><h3>'+html.escape(r['id'])+'</h3><div>'+''.join('<figure><a href="'+Path(path).as_uri()+'"><img loading="lazy" src="'+Path(path).as_uri()+'"></a><figcaption>'+label+'</figcaption></figure>' for label,path in zip(labels,paths))+'</div><a href="'+Path(r['mask']).as_uri()+'">实际修复选区</a></article>')
        if r['group']=='real':
            c=Image.new('RGB',(1536,560),'white');d=ImageDraw.Draw(c)
            for i,path in enumerate(paths):
                im=ImageOps.contain(Image.open(path).convert('RGB'),(504,512));c.paste(im,(i*512+(512-im.width)//2,0));d.text((i*512+4,520),['Input','Current','New'][i],fill='black')
            c.save(OUT/'evaluation'/r['id']/'comparison.jpg',quality=97)
    summary={}
    for group in ['materials','regression']:
        ss={};means={}
        for arm in records:ss[arm],means[arm]=aggregate([r for r in records[arm] if r['group']==group])
        summary[group]=dict(source_macro_means=means,new_vs_input=compare(ss['new'],ss['input']),new_vs_current=compare(ss['new'],ss['current']))
    previous_means=read(PREV/'metrics_summary.json')['means']['visible']
    for key in ['visible_damage_mse','all_damage_mse','faint_damage_mse','normal_mae']:
        assert abs(summary['regression']['source_macro_means']['current'][key]-previous_means[key])<1e-8
    byid={a:{r['id']:r for r in rr} for a,rr in records.items()};donors=[]
    for r in rows:
        if r['group']!='materials':continue
        m={a:byid[a][r['id']]['metrics'] for a in records}
        a=m['input']['visible_damage_mse'];b=m['current']['visible_damage_mse'];c=m['new']['visible_damage_mse']
        donors.append(dict(texture=r['texture'],id=r['id'],input_mse=a,current_mse=b,new_mse=c,change_vs_input_pct=(c/a-1)*100,change_vs_current_pct=(c/b-1)*100,
            numeric_pass=c<a and c<=b,metrics=m))
    summary['material_numeric_pass_count']=sum(r['numeric_pass'] for r in donors);summary['material_count']=250
    summary['material_macro_means']={a:{k:float(np.mean([r['metrics'][a][k] for r in donors if r['metrics'][a][k] is not None])) for k in donors[0]['metrics'][a]} for a in records}
    summary['all_materials_numeric_passed']=all(r['numeric_pass'] for r in donors);summary['visual_review_pending']=True
    write(OUT/'metrics_summary.json',summary);write(OUT/'case_metrics.json',records);write(OUT/'material_scorecard.json',donors)
    write(OUT/'verification.json',dict(passed=True,outputs=748,all_saved_png_metrics_recomputed=True,outside_mask_changes=0,materials=250,regression_cases=116,real_photos=8))
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>全部素材重训与评测</title><style>body{font:16px/1.6 sans-serif;margin:20px}article div{display:flex}figure{flex:1;min-width:0;margin:4px}img{width:100%}</style><h1>250份素材逐项检查</h1><p>同素材、不同照片的开发评测，不是未知素材盲测。仅像素指标通过不代表细节修复成功。</p><a href="material_scorecard.json">逐素材分数</a>'+''.join(cards),encoding='utf-8')
    write(OUT/'execution.json',dict(stage='visual_review_pending',status='computed'))
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','reproduce','current','new','summarize']);a=p.parse_args().action
    {'prepare':prepare,'reproduce':lambda:infer('current',True),'current':lambda:infer('current'),'new':lambda:infer('new'),'summarize':summarize}[a]()
