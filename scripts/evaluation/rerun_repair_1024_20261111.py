"""Six-case1024 rerun; compares unchanged512-trained LoRA and base, no training."""
from pathlib import Path
import argparse,subprocess,sys,time
import numpy as np
from PIL import Image,ImageDraw
from scripts.evaluation.diagnose_repair_capacity_20261111 import (
    OUT as PREVIOUS, score, rgb, mask, load_pipeline, PILOT, verify as verify_previous)
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/repair_1024_rerun_20261111'


def prepare():
    assert not (OUT/'protocol.json').exists(),'Do not overwrite frozen experiment'
    old=verify_previous()
    p=dict(date='2026-11-11',cases=old['cases'],arms=old['arms'],conditions=old['conditions'],
        seed=old['seed'],planned_steps=old['planned_steps'],guidance=old['guidance'],resolution=1024,
        precision='BF16 UNet, FP32 VAE',new_training=False,production_changed=False,
        adapter_status='Existing512-trained mixed LoRA transferred to1024; no1024 training',
        previous_protocol_sha256=sha(PREVIOUS/'protocol.json'),pilot_protocol_sha256=sha(PILOT/'protocol.json'),
        implementation_sha256=sha(__file__),
        dependencies={path:sha(ROOT/path) for path in [
            'scripts/evaluation/diagnose_repair_capacity_20261111.py',
            'scripts/evaluation/evaluate_supervision_recipe_20261111_v2.py',
            'src/photo_revival/training/diffusion_lora_trainer.py']},
        transforms='Same512 reference assets: input LANCZOS to1024; binary mask NEAREST; raw generated1024 LANCZOS to512, then original512 support writeback for identical-region metrics. Also retain native1024 raw and composite.',
        limitations=['Six selected examples, single seed; no population success rate.',
                    'Upsampling does not add source detail; not a new native1024 dataset.',
                    'Three training cases cannot establish generalization.',
                    'Full coverage masks are diagnostic synthetic truth, not automatic detection.',
                    'High strength changes actual steps from12 to28.'])
    write(OUT/'protocol.json',p)
    print('Frozen:48 new inferences,1024, base and512-trained mixed LoRA',flush=True)


def verify():
    p=read(OUT/'protocol.json');assert sha(__file__)==p['implementation_sha256']
    assert sha(PREVIOUS/'protocol.json')==p['previous_protocol_sha256']
    for path,digest in p['dependencies'].items():assert sha(ROOT/path)==digest
    for r in p['cases']:
        for key,digest in r['hashes'].items():assert sha(r[key])==digest
    return p


def run(arm):
    import torch
    from types import SimpleNamespace
    from photo_revival.training.method_lock import check_method_lock
    p=verify();old=verify_protocol(PILOT/'protocol.json')
    check_method_lock(SimpleNamespace(base_model=read(old['configs']['automatic'])['base_model']))
    pipe,embeddings=load_pipeline(old,arm);steps=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,r:steps.append(str((r[0] if isinstance(r,tuple) else r.sample).dtype)))
    started=time.monotonic();count=0
    with torch.inference_mode():
        for r in p['cases']:
            inp=rgb(r['input']);im=Image.fromarray(inp).resize((1024,1024),Image.Resampling.LANCZOS)
            up=np.asarray(im)
            for label,key,strength in p['conditions']:
                dest=OUT/r['id']/arm/label;dest.mkdir(parents=True,exist_ok=True)
                assert not (dest/'record.json').exists(),'Completed output must not be overwritten'
                support=mask(r[key]);mi=Image.fromarray(support.astype(np.uint8)*255).resize((1024,1024),Image.Resampling.NEAREST)
                high_mask=np.asarray(mi)>0;steps.clear()
                latent=pipe(image=im,mask_image=mi,height=1024,width=1024,strength=strength,
                    num_inference_steps=p['planned_steps'],guidance_scale=p['guidance'],
                    generator=torch.Generator('cuda').manual_seed(p['seed']),output_type='latent',**embeddings).images
                assert len(steps)==(12 if strength==.4 else 28) and set(steps)=={'torch.bfloat16'}
                assert torch.isfinite(latent).all() and pipe.vae.dtype==torch.float32
                decoded=pipe.vae.decode(latent.float()/pipe.vae.config.scaling_factor,return_dict=False)[0]
                assert torch.isfinite(decoded).all()
                generated=pipe.image_processor.postprocess(decoded,output_type='pil')[0]
                generated.save(dest/'raw_1024.png')
                native=up.copy();native[high_mask]=np.asarray(generated)[high_mask]
                Image.fromarray(native).save(dest/'output_1024.png')
                down=np.asarray(generated.resize((512,512),Image.Resampling.LANCZOS))
                output=inp.copy();output[support]=down[support];Image.fromarray(output).save(dest/'output_512.png')
                assert np.array_equal(output[~support],inp[~support]) and np.array_equal(native[~high_mask],up[~high_mask])
                previous=read(PREVIOUS/r['id']/arm/label/'record.json');assert sha(previous['output'])==previous['output_sha256']
                metrics=score(output,r)
                record=dict(id=r['id'],arm=arm,condition=label,split=r['split'],resolution=1024,
                    output=str(dest/'output_512.png'),output_sha256=sha(dest/'output_512.png'),
                    native_sha256=sha(dest/'output_1024.png'),raw_sha256=sha(dest/'raw_1024.png'),
                    protocol_sha256=sha(OUT/'protocol.json'),input_sha256=sha(r['input']),mask_sha256=sha(r[key]),
                    actual_steps=len(steps),metrics=metrics,previous512=previous,
                    damage_change_percent_vs512=100*(metrics['damage_mse']/previous['metrics']['damage_mse']-1),
                    outside_mask_unchanged=True)
                write(dest/'record.json',record);count+=1
                print(f'{arm} {count}/24 {r["id"]} {label}: MSE {metrics["damage_mse"]:.2f}, vs512 {record["damage_change_percent_vs512"]:+.1f}%, elapsed {time.monotonic()-started:.0f}s',flush=True)
    hook.remove();write(OUT/(arm+'_complete.json'),dict(outputs=count,seconds=time.monotonic()-started))


def summarize():
    p=verify();records=[];cards=[]
    for r in p['cases']:
        cards.append(f'<h2>{r["id"]} ({r["split"]})</h2>')
        for arm in p['arms']:
            canvas=Image.new('RGB',(1536,4*548),'white');draw=ImageDraw.Draw(canvas)
            table=[]
            for i,(label,key,_) in enumerate(p['conditions']):
                dest=OUT/r['id']/arm/label;rec=read(dest/'record.json');out=rgb(rec['output']);inp=rgb(r['input']);a=mask(r[key])
                assert sha(rec['output'])==rec['output_sha256'] and sha(dest/'raw_1024.png')==rec['raw_sha256']
                assert sha(dest/'output_1024.png')==rec['native_sha256'] and np.array_equal(out[~a],inp[~a])
                # Independently recompute primary metric without evaluator helper.
                target=rgb(r['target']);d=mask(r['effective_damage'])
                mse=float(((out.astype(np.float64)-target)**2)[d].mean())
                assert abs(mse-rec['metrics']['damage_mse'])<1e-9
                records.append(rec)
                for j,(caption,path) in enumerate([('reference',r['target']),('previous512',rec['previous512']['output']),('new1024',rec['output'])]):
                    canvas.paste(Image.open(path),(512*j,548*i));draw.text((512*j+5,548*i+516),label+' '+caption,fill='black')
                rel=f'{r["id"]}/{arm}/{label}'
                table.append(f'<tr><td>{label}</td><td>{rec["previous512"]["metrics"]["damage_mse"]:.2f}</td><td>{mse:.2f}</td><td>{rec["damage_change_percent_vs512"]:+.1f}%</td><td><a href="{rel}/output_1024.png">1024写回</a> / <a href="{rel}/raw_1024.png">原始生成</a></td></tr>')
            canvas.save(OUT/r['id']/(arm+'_compare.jpg'),quality=96)
            cards.append(f'<h3>{arm}</h3><table><tr><th>条件</th><th>旧512破损MSE</th><th>新1024破损MSE</th><th>变化</th><th>原尺寸</th></tr>{"".join(table)}</table><a href="{r["id"]}/{arm}_compare.jpg"><img src="{r["id"]}/{arm}_compare.jpg"></a>')
    assert len(records)==48
    write(OUT/'results.json',dict(records=records,outputs=48,metrics_frame=512,independent_damage_metric_recomputation=True,
        artifact_hashes_verified=True,new_training=False,production_changed=False,visual_review_pending=True))
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>1024重新推理对照</title><style>body{font:17px sans-serif;max-width:1500px;margin:25px auto}img{width:100%}td,th{border:1px solid #ccc;padding:6px}</style><h1>1024重新推理：基础SDXL与旧混合LoRA</h1><p>6组×2模型×4设置，共48次新推理。mixed是512训练的旧LoRA在1024上的迁移；没有新训练。图像仍来自同一512配对，放大不会新增原始细节。指标统一回到原512区域计算；完整选区仅是诊断条件。每排左至右：参考、旧512、新1024。</p>'+''.join(cards),encoding='utf-8')
    print('48 outputs verified; comparison gallery ready',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['all','prepare','base','mixed','summarize']);args=parser.parse_args()
    if args.mode=='all':
        prepare()
        for mode in ['base','mixed','summarize']:
            subprocess.run([sys.executable,'-X','utf8','-m','scripts.evaluation.rerun_repair_1024_20261111',mode],check=True)
    elif args.mode=='prepare':prepare()
    elif args.mode=='summarize':summarize()
    else:run(args.mode)
