"""Bounded inference-only repair diagnosis; preserves the completed training pilot."""
from pathlib import Path
import argparse
import html
import json
import time
import numpy as np
import cv2
from PIL import Image, ImageDraw
from scripts.evaluation.evaluate_supervision_recipe_20261111_v2 import (
    load_pipeline, rgb, mask, metric, OUT as PILOT)
from photo_revival.training.supervision_lora_trainer import read, write, sha, verify_protocol

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/repair_capacity_20261111'
DATA=Path('D:/PhotoRevivalData/datasets/sdxl_supervision_v2_20261110')
CONDITIONS=[('auto_low','automatic',.4),('full_low','full_coverage_condition',.4),
            ('auto_high','automatic',.95),('full_high','full_coverage_condition',.95)]


def prepare():
    assert not (OUT/'protocol.json').exists(), 'Frozen diagnosis already exists'
    schedule=read(PILOT/'schedule.json');seen={r['row_id'] for r in schedule}
    train=[r for r in read(DATA/'train.json') if r['id'] in seen and r['kind']!='identity']
    val=read(DATA/'validation.json');selected=[]
    # Select before inference, solely using damage size, not model performance.
    for split,rows,field,labels in [('train',train,'level',['light','medium','heavy']),
                                   ('validation',val,'kind',['bright_thin','dark_thin','white_loss'])]:
        for label in labels:
            pool=[r for r in rows if r.get(field)==label and mask(r['effective_damage']).any()]
            pool.sort(key=lambda r:(int(mask(r['effective_damage']).sum()),r['id']))
            r=dict(pool[len(pool)//2]);r['diagnostic_class']=label
            assert r['split']==split
            if split=='train': r['training_exposure']=next(s for s in schedule if s['row_id']==r['id'])
            selected.append(r)
    dependencies=['scripts/evaluation/evaluate_supervision_recipe_20261111_v2.py',
        'src/photo_revival/training/supervision_lora_trainer.py',
        'src/photo_revival/training/diffusion_lora_trainer.py']
    p=dict(date='2026-11-11',purpose='Can observed damage be repaired with fixed or complete diagnostic coverage?',
        selection='Median effective damage pixel count in each of 3 seen-training levels and 3 validation damage kinds; ties by id; selected before inference.',
        cases=selected,arms=['base','mixed'],conditions=CONDITIONS,seed=42,planned_steps=30,guidance=7.5,
        actual_steps={'low':12,'high':28},resolution=512,precision='BF16 UNet; FP32 VAE',
        training=False,production_changed=False,complete_mask_is_diagnostic_not_detector=True,
        pilot_protocol_sha256=sha(PILOT/'protocol.json'),implementation_sha256=sha(__file__),
        dependencies={path:sha(ROOT/path) for path in dependencies},
        limits=['Six purposively stratified examples, single seed; no success-rate or convergence claim.',
                'High strength also increases actual denoising steps; not an isolated step-count experiment.',
                'Training cases were each exposed once; this is not an overfit-training test.',
                'Complete masks use synthetic support, unavailable on real deployment photos.'])
    write(OUT/'protocol.json',p)
    for r in selected:
        inp=rgb(r['input']);target=rgb(r['target']);d=mask(r['effective_damage']);a=mask(r['automatic'])
        residual=(inp.astype(np.float64)-target)**2
        diagnostics=dict(id=r['id'],split=r['split'],damage_pixels=int(d.sum()),
            automatic_coverage=float((d&a).sum()/d.sum()),
            complete_coverage=float((d&mask(r['full_coverage_condition'])).sum()/d.sum()),
            input_damage_mse=float(residual[d].mean()),
            automatic_writeback_mse_floor=float(residual[d&~a].sum()/(3*d.sum())))
        write(OUT/r['id']/'coverage.json',diagnostics)
    print(json.dumps([read(OUT/r['id']/'coverage.json') for r in selected],indent=2),flush=True)


def verify():
    p=read(OUT/'protocol.json');assert sha(__file__)==p['implementation_sha256']
    assert sha(PILOT/'protocol.json')==p['pilot_protocol_sha256']
    for path,digest in p['dependencies'].items():assert sha(ROOT/path)==digest
    for r in p['cases']:
        for key,digest in r['hashes'].items():assert sha(r[key])==digest
    return p


def score(output,r):
    target=rgb(r['target']);d=mask(r['effective_damage']);alpha=mask(r['alpha_support']);trust=mask(r['trusted_reference'])
    band=(cv2.dilate(alpha.astype(np.uint8),np.ones((17,17),np.uint8))>0)&~alpha&trust
    return dict(damage_mse=metric(output,target,d,2),normal_mae=metric(output,target,~alpha&trust),
                boundary_normal_mae=metric(output,target,band))


def run(arm):
    import torch
    from types import SimpleNamespace
    from photo_revival.training.method_lock import check_method_lock
    p=verify();old=verify_protocol(PILOT/'protocol.json')
    check_method_lock(SimpleNamespace(base_model=read(old['configs']['automatic'])['base_model']))
    pipe,embeddings=load_pipeline(old,arm);steps=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,r:steps.append(str((r[0] if isinstance(r,tuple) else r.sample).dtype)))
    start=time.monotonic()
    with torch.inference_mode():
        for r in p['cases']:
            inp=rgb(r['input']);assert inp.shape==(512,512,3)
            for label,key,strength in p['conditions']:
                dest=OUT/r['id']/arm/label;dest.mkdir(parents=True,exist_ok=True)
                assert not (dest/'record.json').exists(),'Do not overwrite completed inference'
                support=mask(r[key]);steps.clear()
                latent=pipe(image=Image.fromarray(inp),mask_image=Image.fromarray(support.astype(np.uint8)*255),
                    height=512,width=512,strength=strength,num_inference_steps=p['planned_steps'],
                    guidance_scale=p['guidance'],generator=torch.Generator('cuda').manual_seed(p['seed']),
                    output_type='latent',**embeddings).images
                assert len(steps)==(12 if strength==.4 else 28) and set(steps)=={'torch.bfloat16'}
                assert torch.isfinite(latent).all() and pipe.vae.dtype==torch.float32
                decoded=pipe.vae.decode(latent.float()/pipe.vae.config.scaling_factor,return_dict=False)[0]
                assert torch.isfinite(decoded).all()
                generated=np.asarray(pipe.image_processor.postprocess(decoded,output_type='pil')[0])
                output=inp.copy();output[support]=generated[support]
                assert np.array_equal(output[~support],inp[~support])
                Image.fromarray(output).save(dest/'output.png');Image.fromarray(generated).save(dest/'raw.png')
                rec=dict(id=r['id'],arm=arm,condition=label,output=str(dest/'output.png'),
                    output_sha256=sha(dest/'output.png'),raw_sha256=sha(dest/'raw.png'),mask_sha256=sha(r[key]),
                    input_sha256=sha(r['input']),protocol_sha256=sha(OUT/'protocol.json'),actual_steps=len(steps),
                    metrics=score(output,r),outside_mask_unchanged=True)
                if key=='full_coverage_condition':
                    a=mask(r['automatic']);restricted=inp.copy();restricted[a]=generated[a]
                    Image.fromarray(restricted).save(dest/'automatic_writeback.png')
                    rec['restricted_writeback_metrics']=score(restricted,r)
                    rec['restricted_writeback_sha256']=sha(dest/'automatic_writeback.png')
                write(dest/'record.json',rec)
                print(f'{arm} {r["id"]} {label}: damage MSE {rec["metrics"]["damage_mse"]:.2f}; elapsed {time.monotonic()-start:.0f}s',flush=True)
    hook.remove();write(OUT/(arm+'_complete.json'),dict(outputs=24,seconds=time.monotonic()-start))


def summarize():
    p=verify();records=[];cards=[]
    for r in p['cases']:
        coverage=read(OUT/r['id']/'coverage.json');rows=[]
        for arm in p['arms']:
            canvas=Image.new('RGB',(1536,1096),'white');draw=ImageDraw.Draw(canvas)
            paths=[('input',r['input']),('reference',r['target'])]
            for label,key,strength in p['conditions']:
                rec=read(OUT/r['id']/arm/label/'record.json');assert sha(rec['output'])==rec['output_sha256']
                a=mask(r[key]);output=rgb(rec['output']);assert np.array_equal(output[~a],rgb(r['input'])[~a])
                assert rec['metrics']==score(output,r)
                rec['coverage']=coverage;rec['split']=r['split'];records.append(rec)
                paths.append((label,rec['output']))
                rows.append(f'<tr><td>{arm}</td><td>{label}</td><td>{rec["metrics"]["damage_mse"]:.2f}</td><td>{rec["metrics"]["boundary_normal_mae"]:.3f}</td></tr>')
            for i,(label,path) in enumerate(paths):
                x=(i%3)*512;y=(i//3)*548;canvas.paste(Image.open(path),(x,y));draw.text((x+5,y+514),label,fill='black')
            canvas.save(OUT/r['id']/(arm+'_sheet.jpg'),quality=96)
        cards.append(f'<article><h2>{html.escape(r["id"])} ({r["split"]})</h2><p>自动覆盖 {coverage["automatic_coverage"]:.1%}；输入破损 MSE {coverage["input_damage_mse"]:.2f}；自动写回不可消除的误差下限 {coverage["automatic_writeback_mse_floor"]:.2f}</p><table><tr><th>模型</th><th>设置</th><th>破损MSE↓</th><th>破损周围正常MAE↓</th></tr>{"".join(rows)}</table>'+''.join(f'<h3>{arm}</h3><a href="{r["id"]}/{arm}_sheet.jpg"><img src="{r["id"]}/{arm}_sheet.jpg"></a>' for arm in p['arms'])+'</article>')
    write(OUT/'results.json',dict(records=records,outputs=48,verification='output hashes, fixed-region metrics recomputed, outside-mask equality passed',protocol_sha256=sha(OUT/'protocol.json')))
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>破损修复能力诊断</title><style>body{max-width:1500px;margin:24px auto;font:17px sans-serif}img{width:100%}td,th{padding:6px 15px;border:1px solid #ccc}article{border-top:2px solid #555;margin-top:40px}</style><h1>破损修复能力诊断</h1><p>六组、单种子推理诊断，无新训练。base为原版SDXL；mixed为已完成的混合LoRA。自动/完整诊断覆盖 × strength0.4/0.95；计划30步，实际12/28步。完整覆盖借助合成破损位置，不代表检测器能力；训练样本不能用于泛化结论。</p>'+''.join(cards),encoding='utf-8')
    print('48 outputs independently checked; gallery complete',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','base','mixed','summarize']);a=ap.parse_args()
    if a.mode=='prepare':prepare()
    elif a.mode=='summarize':summarize()
    else:run(a.mode)
