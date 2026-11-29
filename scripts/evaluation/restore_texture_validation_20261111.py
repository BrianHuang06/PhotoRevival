"""Frozen new1024 LoRA inference on user-material development inputs."""
from pathlib import Path
import json,time,zipfile,html
import numpy as np
import torch
from PIL import Image,ImageDraw
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol
from scripts.evaluation.evaluate_sdxl_1024_20261111_v3 import load
from scripts.evaluation.evaluate_supervision_recipe_20261111_v2 import rgb,mask,metrics,aggregate,paired_comparison

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/texture_restore1024_20261111'
DATA=Path('D:/PhotoRevivalData/datasets/sdxl_texture_validation_1024_20261111')
PREVIOUS=ROOT/'artifacts/evaluations/sdxl_train1024_20261111/evaluation_v3/protocol.json'

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():return verify_protocol(OUT/'protocol.json')
    old=verify_protocol(PREVIOUS)
    p={k:old[k] for k in ['config','budget','training_protocol_sha256','method_check']}
    p.update(authorization='User: rerun repair on newly prepared original-texture inputs',release=str(DATA),
        evaluation=dict(resolution=1024,strength=.95,planned_steps=30,actual_steps=28,guidance=7.5,seed=42,
            arm='new1024',cases=116,sources=29,mask='Fixed hard010 auto masks from this texture release; no oracle repair masks'),
        precision='BF16 UNet, FP32 VAE, seed42',training=False,production_changed=False,
        limitations='Development sources; donor textures may overlap training. No base/old model inference in this run.',
        implementation_hashes=dict(old['implementation_hashes']),data_hashes=dict(old['data_hashes']))
    p['implementation_hashes'][str(Path(__file__).resolve())]=sha(__file__)
    for path in [DATA/'validation.json',DATA/'protocol.json',DATA/'verification.json']:
        p['data_hashes'][str(path)]=sha(path)
    write(OUT/'protocol.json',p);return verify_protocol(OUT/'protocol.json')

def gallery(rows,portable=False):
    cards=[]
    labels=[('target','近干净参考'),('input','原素材合成输入'),('automatic','自动检测选区'),('restored','1024 LoRA修复')]
    for r in rows:
        figures=[]
        for key,label in labels:
            path=OUT/'cases'/r['id']/'restored.png' if key=='restored' else Path(r[key])
            url='cases/'+r['id']+'/'+key+'.png' if portable else path.as_uri()
            figures.append('<figure><a href="'+url+'"><img loading="lazy" src="'+url+'"></a><figcaption>'+label+'</figcaption></figure>')
        donor=r['degradation'].get('texture',{}).get('filename','原样保护')
        cards.append('<article><h3>'+html.escape(r['id']+' · '+donor)+'</h3><div>'+''.join(figures)+'</div></article>')
    return '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>原素材输入重新修复</title><style>body{font:16px/1.7 sans-serif;background:#f7f8fa;margin:24px}article{background:white;margin:20px 0;padding:15px}article div{display:flex;gap:8px}figure{flex:1;margin:0;min-width:0}img{width:100%}header{padding:20px;background:white}a{color:#1655a0}@media(max-width:700px){article div{display:grid;grid-template-columns:1fr 1fr}}</style><header><h1>原素材输入：1024 LoRA重新修复</h1><p>29个参考来源，87组纹理合成＋29组原样保护；全部使用固定hard010自动选区和已训练1024 LoRA。未重新训练。图像为素材合成开发验证，不是实拍破损配对或盲测。</p><p>先看参考、输入与修复图；检测选区外原样保留。大片漏检与选区内正常误修均可能存在，误差下降不代表已修好。</p><p><a href="metrics_summary.json">本次指标</a> · <a href="visual_review.json">视觉复查记录</a></p></header>'+''.join(cards)

def main():
    p=prepare();rows=read(DATA/'validation.json');assert len(rows)==116
    for r in rows:assert all(sha(r[k])==h for k,h in r['hashes'].items())
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    write(OUT/'execution.json',dict(status='running',completed=0,total=116))
    pipe,embeddings=load(p,'new1024');observed=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,r:observed.append(str((r[0] if isinstance(r,tuple) else r.sample).dtype)))
    start=time.monotonic()
    with torch.inference_mode():
        for i,r in enumerate(rows):
            dest=OUT/'cases'/r['id'];dest.mkdir(parents=True,exist_ok=True)
            if (dest/'record.json').exists():
                rec=read(dest/'record.json');assert sha(dest/'restored.png')==rec['output_sha256'] and rec['protocol_sha256']==sha(OUT/'protocol.json');continue
            inp=rgb(r['input']);support=mask(r['automatic']);assert inp.shape==(1024,1024,3)
            output=inp.copy();observed.clear();began=time.monotonic()
            if support.any():
                latent=pipe(image=Image.fromarray(inp),mask_image=Image.fromarray(support.astype(np.uint8)*255),width=1024,height=1024,
                    strength=.95,num_inference_steps=30,guidance_scale=7.5,generator=torch.Generator('cuda').manual_seed(42),
                    output_type='latent',**embeddings).images
                assert len(observed)==28 and set(observed)=={'torch.bfloat16'} and pipe.vae.dtype==torch.float32
                assert torch.isfinite(latent).all()
                decoded=pipe.vae.decode(latent.float()/pipe.vae.config.scaling_factor,return_dict=False)[0]
                assert torch.isfinite(decoded).all()
                raw=np.asarray(pipe.image_processor.postprocess(decoded,output_type='pil')[0]);output[support]=raw[support]
            assert np.array_equal(inp[~support],output[~support]);Image.fromarray(output).save(dest/'restored.png')
            rec=dict(id=r['id'],source=r['source'],kind=r['kind'],output_sha256=sha(dest/'restored.png'),
                input_sha256=sha(r['input']),mask_sha256=sha(r['automatic']),protocol_sha256=sha(OUT/'protocol.json'),
                actual_steps=len(observed),seconds=time.monotonic()-began,outside_mask_changed_pixels=0,metrics=metrics(output,r))
            write(dest/'record.json',rec);write(OUT/'execution.json',dict(status='running',completed=i+1,total=116,seconds=time.monotonic()-start))
            if (i+1)%4==0 or i==0:print('Restored',i+1,'/116',round(time.monotonic()-start),'s',flush=True)
    hook.remove();del pipe;torch.cuda.empty_cache()
    records=[];inputs=[];coverage=[]
    for r in rows:
        dest=OUT/'cases'/r['id'];rec=read(dest/'record.json');actual=rgb(dest/'restored.png');inp=rgb(r['input']);auto=mask(r['automatic'])
        assert sha(dest/'restored.png')==rec['output_sha256'] and np.array_equal(actual[~auto],inp[~auto])
        assert rec['actual_steps']==(28 if auto.any() else 0)
        recomputed=metrics(actual,r)
        for k,v in recomputed.items():assert (v is None and rec['metrics'][k] is None) or (v is not None and abs(v-rec['metrics'][k])<1e-8)
        records.append(rec);inputs.append(dict(id=r['id'],source=r['source'],kind=r['kind'],metrics=metrics(inp,r)))
        if r['kind']!='identity':coverage.append(dict(id=r['id'],repair=r['repair_pixels'],effective=r['effective_damage_pixels']))
    ss,means=aggregate(records);si,mi=aggregate(inputs)
    summary=dict(means=dict(input=mi,restored=means),comparison=paired_comparison(ss,si),
        per_kind={kind:{a:aggregate([r for r in rr if r['kind']==kind])[1] for a,rr in [('input',inputs),('restored',records)]} for kind in sorted({r['kind'] for r in rows})},
        automatic_damage_coverage=dict(median=float(np.median([r['repair']/r['effective'] for r in coverage])),pooled=sum(r['repair'] for r in coverage)/sum(r['effective'] for r in coverage)),
        protocol_sha256=sha(OUT/'protocol.json'),blind_test=False,visual_review_pending=True)
    write(OUT/'metrics_summary.json',summary)
    write(OUT/'verification.json',dict(passed=True,outputs=116,metrics_recomputed=True,outside_mask_changes=0,protocol_sha256=sha(OUT/'protocol.json')))
    (OUT/'index.html').write_text(gallery(rows),encoding='utf-8')
    # Every source gets a three-row contact sheet, making failures visible too.
    for sid in sorted({r['dataset_id'] for r in rows}):
        subset=[r for r in rows if r['dataset_id']==sid and r['kind']!='identity'];canvas=Image.new('RGB',(1536,1656),'white');draw=ImageDraw.Draw(canvas)
        for i,r in enumerate(subset):
            for j,(path,label) in enumerate([(r['target'],'Reference'),(r['input'],'Input'),(OUT/'cases'/r['id']/'restored.png','Restored')]):
                canvas.paste(Image.open(path).convert('RGB').resize((504,504)),(j*512,i*552));draw.text((j*512+4,i*552+512),r['kind']+' '+label,fill='black')
        canvas.save(OUT/(sid+'_comparison.jpg'),quality=96)
    write(OUT/'execution.json',dict(status='computed_visual_review_pending',completed=116,total=116))
    print(json.dumps(summary['means']),flush=True)

if __name__=='__main__':main()
