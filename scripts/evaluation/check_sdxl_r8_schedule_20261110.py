"""Explicit post-hoc schedule diagnostic; preserves the frozen primary comparison."""
from pathlib import Path
import sys
import gc
import time
import argparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_sdxl_r8_full_20261109 as primary
from evaluate_sdxl_r8_full_20261109 import OUT, read, write, sha, rgb, mask_array, cases, tiles, np, Image

DEST = OUT/'schedule_check'
IDS = ['D070', 'D071', 'D038', 'N134']


def prepare():
    assert not (DEST/'protocol.json').exists(), 'Never overwrite the supplementary protocol'
    rows = {r['id']: r for r in cases('real')}
    write(DEST/'protocol.json', dict(
        timing='Explicit post-hoc diagnostic, after first13 real-photo visual reviews; before any12-step outputs.',
        reason='Primary4-step outputs showed color artifacts and retained damage. Earlier mainline reference used12 actual denoising steps. Test the schedule confound without retraining or selecting a new checkpoint.',
        earlier_reference='artifacts/evaluations/unified_training_control_20260921/protocol.json',
        not_historical_reproduction='Earlier reference was256 whole-image; this check keeps current512 native tiling and changes only planned steps10->30 (actual4->12).',
        ids=IDS, cases=[rows[k] for k in IDS], arms=['base','lora'],
        planned_steps=30, actual_steps=12, strength=.4, guidance=7.5, seed=42,
        primary_protocol_sha256=sha(OUT/'protocol.json'),
        primary_implementation_sha256=sha(OUT/'evaluation_implementation.json'),
        script_sha256=sha(__file__),
        interpretation='Four real images, no clean targets: qualitative schedule sensitivity only, not a new global efficacy score. Do not pool with primary282-image metrics or promote weights from this check.'))
    print('Prepared independent12-step diagnostic: D070,D071,D038,N134; primary unchanged', flush=True)


def run():
    import torch
    p=read(DEST/'protocol.json')
    assert p['script_sha256']==sha(__file__)
    assert p['primary_protocol_sha256']==sha(OUT/'protocol.json')
    assert p['primary_implementation_sha256']==sha(OUT/'evaluation_implementation.json')
    assert read(OUT/'phase_measure.json')['returncode']==0, 'Wait for the primary GPU phase to finish'
    primary.verify_inputs()
    for arm in p['arms']:
        pipe,embeddings=primary.load_pipeline(arm)
        observed=[]
        def observe(model,args,result):
            value=result[0] if isinstance(result,tuple) else result.sample
            observed.append(str(value.dtype))
        hook=pipe.unet.register_forward_hook(observe)
        with torch.inference_mode():
            for row in p['cases']:
                dest=DEST/row['id'];dest.mkdir(parents=True,exist_ok=True)
                record_path=dest/f'{arm}.json';output=dest/f'{arm}.png'
                if record_path.exists():
                    r=read(record_path)
                    assert r['protocol_sha256']==sha(DEST/'protocol.json') and sha(output)==r['output_sha256']
                    continue
                x=rgb(row['input']);mask=mask_array(row['mask']);result=x.copy()
                assert sha(row['input'])==row['input_sha256'] and sha(row['mask'])==row['mask_sha256']
                started=time.monotonic();count=0;observed.clear()
                for y,left,rh,rw,tile,support in tiles(x,mask):
                    before=len(observed)
                    z=pipe(image=Image.fromarray(tile),mask_image=Image.fromarray(support),height=512,width=512,
                        strength=p['strength'],num_inference_steps=p['planned_steps'],guidance_scale=p['guidance'],
                        generator=torch.Generator('cuda').manual_seed(p['seed']),output_type='latent',**embeddings).images
                    assert len(observed)-before==12 and all(d=='torch.bfloat16' for d in observed[before:])
                    assert pipe.vae.dtype==torch.float32 and torch.isfinite(z).all()
                    decoded=pipe.vae.decode(z.float()/pipe.vae.config.scaling_factor,return_dict=False)[0]
                    assert torch.isfinite(decoded).all()
                    pixels=np.array(pipe.image_processor.postprocess(decoded,output_type='pil')[0])
                    selected=mask[y:y+rh,left:left+rw]>0
                    result[y:y+rh,left:left+rw][selected]=pixels[64:64+rh,64:64+rw][selected]
                    count+=1
                    if count%12==0: print(arm,row['id'],'tile',count,flush=True)
                assert np.array_equal(result[mask==0],x[mask==0])
                Image.fromarray(result).save(output)
                write(record_path,dict(id=row['id'],arm=arm,protocol_sha256=sha(DEST/'protocol.json'),
                    output_sha256=sha(output),tiles=count,actual_unet_calls=len(observed),outside_mask_changed=0,
                    input_sha256=sha(row['input']),mask_sha256=sha(row['mask']),seconds=time.monotonic()-started))
                print('Completed',arm,row['id'],flush=True)
        hook.remove();del pipe,embeddings,z,decoded;gc.collect();torch.cuda.empty_cache()
    write(DEST/'execution.json',dict(completed=True,outputs=8,actual_steps=12))
    render()


def render():
    import html
    from report_sdxl_r8_full_20261109 import panel
    p=read(DEST/'protocol.json')
    review=read(DEST/'review.json') if (DEST/'review.json').exists() else dict(conclusion='结果已生成，待视觉核对。',cases=[])
    notes={r['id']:r['finding'] for r in review['cases']}
    page='<!doctype html><meta charset="utf-8"><title>固定权重：4步与12步补充核验</title><style>body{font:18px system-ui;margin:24px;background:#f5f3ed}img{width:100%}article{background:white;padding:16px;margin:24px 0}a{margin-right:20px}</style>'
    page+='<h1>相同权重、相同检测：4步与12步补充核验</h1><p>'+html.escape(review['conclusion'])+'</p><p>这是看到首批失败后的补充诊断，固定4张整图；仅把计划步数从10改为30。实际去噪4→12，强度0.4、CFG7.5、种子42和掩码均不变。不能与主实验指标混合，也不是旧256分辨率实验的复现。</p><a href="../index.html">返回全部60张主对照</a><a href="protocol.json">补充协议</a>'
    for row in p['cases']:
        k=row['id'];dest=DEST/k
        images=[rgb(row['input']),rgb(OUT/'real'/k/'base.png'),rgb(OUT/'real'/k/'lora.png'),rgb(dest/'base.png'),rgb(dest/'lora.png')]
        panel(images,['原图','基础模型 · 4步','新 LoRA · 4步','基础模型 · 12步','新 LoRA · 12步'],dest/'comparison.jpg',380)
        page+=f'<article><h2>{k}</h2><p>{html.escape(notes.get(k,"待审阅"))}</p><a href="{k}/comparison.jpg"><img src="{k}/comparison.jpg"></a><a href="{k}/base.png">基础模型12步原尺寸</a><a href="{k}/lora.png">新LoRA12步原尺寸</a></article>'
    (DEST/'index.html').write_text(page,encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run','render'])
    {'prepare':prepare,'run':run,'render':render}[parser.parse_args().action]()
