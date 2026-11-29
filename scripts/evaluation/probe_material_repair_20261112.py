"""Bounded six-case material repair inference; no training or mask modification."""
from pathlib import Path
import json,gc,html,time
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageOps
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol
from scripts.evaluation.evaluate_sdxl_1024_20261111_v3 import load
from scripts.evaluation.evaluate_all_textures_20261112 import measure,rgb,mask

ROOT=Path(__file__).resolve().parents[2]
PREV=ROOT/'artifacts/evaluations/all_textures1024_20261112'
OUT=ROOT/'artifacts/evaluations/material_repair_probe_20261112'
IDS=['material_tex056_v00_dark','material_tex173_v00_light','material_tex174_v00_dark','material_tex203_v00_light','regression_clean_near_000022_fine_texture','regression_clean_near_000365_edge_wear']

def main():
    OUT.mkdir(exist_ok=True);p=verify_protocol(PREV/'evaluation_protocol.json')
    rows=[r for r in read(PREV/'evaluation_cases.json') if r['id'] in IDS];assert len(rows)==6
    protocol=dict(cases=rows,parent_protocol_sha256=sha(PREV/'evaluation_protocol.json'),script_sha256=sha(__file__),
      purpose='Diagnostic six-case convenience subset; not unbiased validation or unseen-material generalization',
      settings=dict(resolution=1024,strength=.95,planned_steps=30,actual_steps=28,seed=42,guidance=[1.,7.5],mask='unchanged known visible region >=24; no dilation'),
      arms=['base_g1','base_g75','current_g1','current_g75','new_g1','new_g75'],fresh_inferences=24,
      reused_inferences=12,training=False,old_adapter_sha256=sha(Path(p['old_adapter'])/'adapter_model.safetensors'),
      new_adapter_sha256=read(Path(read(p['config'])['output_dir'])/'training_summary.json')['adapter_sha256'])
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
    else:write(OUT/'protocol.json',protocol)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    for arm,loader in [('base','base'),('current','old512'),('new','new1024')]:
        pipe,emb=load(p,loader);steps=[]
        hook=pipe.unet.register_forward_hook(lambda m,a,o:steps.append(1))
        for r in rows:
            dest=OUT/r['id'];dest.mkdir(exist_ok=True);inp=rgb(r['input']);selected=mask(r['mask'])
            assert inp.shape==(1024,1024,3) and selected.any()
            for guidance,label in [(1.,'g1'),(7.5,'g75')]:
                name=arm+'_'+label;record=dest/(name+'.json');output=dest/(name+'.png')
                if record.exists():assert read(record)['output_sha256']==sha(output);continue
                lineage=None;steps.clear();start=time.monotonic()
                if guidance==7.5 and arm!='base':
                    old=PREV/'evaluation'/r['id']/(arm+'.png');rec=read(old.with_suffix('.json'));assert sha(old)==rec['output_sha256']
                    result=rgb(old);lineage=str(old)
                else:
                    with torch.inference_mode():
                        latent=pipe(image=Image.fromarray(inp),mask_image=Image.fromarray(selected.astype('uint8')*255),width=1024,height=1024,
                          strength=.95,num_inference_steps=30,guidance_scale=guidance,generator=torch.Generator('cuda').manual_seed(42),output_type='latent',**emb).images
                        assert len(steps)==28 and pipe.vae.dtype==torch.float32 and torch.isfinite(latent).all()
                        decoded=pipe.vae.decode(latent.float()/pipe.vae.config.scaling_factor,return_dict=False)[0]
                        assert torch.isfinite(decoded).all()
                        raw=np.asarray(pipe.image_processor.postprocess(decoded,output_type='pil')[0]);result=inp.copy();result[selected]=raw[selected]
                assert np.array_equal(result[~selected],inp[~selected]);Image.fromarray(result).save(output)
                write(record,dict(id=r['id'],arm=name,metrics=measure(result,r),output_sha256=sha(output),input_sha256=sha(r['input']),mask_sha256=sha(r['mask']),
                  actual_steps=28,protocol_sha256=sha(OUT/'protocol.json'),lineage=lineage,seconds=time.monotonic()-start))
                print(r['id']+' '+name,flush=True)
        hook.remove();del pipe,emb;gc.collect();torch.cuda.empty_cache()
    results=[];cards=[]
    for r in rows:
        inp=rgb(r['input']);selected=mask(r['mask']);scores={'input':measure(inp,r)}
        assets=[('Reference',r['target']),('Input',r['input'])]+[(a,str(OUT/r['id']/(a+'.png'))) for a in protocol['arms']]
        for a in protocol['arms']:
            path=OUT/r['id']/(a+'.png');rec=read(path.with_suffix('.json'));arr=rgb(path)
            assert sha(path)==rec['output_sha256'] and np.array_equal(arr[~selected],inp[~selected])
            mm=measure(arr,r);assert mm==rec['metrics'];scores[a]=mm
        best=min(protocol['arms'],key=lambda a:scores[a]['visible_damage_mse'])
        results.append(dict(id=r['id'],scores=scores,best_numeric_arm=best,change_vs_input_pct=(scores[best]['visible_damage_mse']/scores['input']['visible_damage_mse']-1)*100))
        _,x,y=max((int(selected[y:y+256,x:x+256].sum()),x,y) for x in range(0,769,128) for y in range(0,769,128))
        panel=Image.new('RGB',(1024,584),'white');d=ImageDraw.Draw(panel)
        for i,(label,path) in enumerate(assets):
            panel.paste(Image.open(path).convert('RGB').crop((x,y,x+256,y+256)),((i%4)*256,(i//4)*292));d.text(((i%4)*256+4,(i//4)*292+263),label,fill='black')
        panel.save(OUT/r['id']/'detail.png')
        cards.append('<article><h2>'+r['id']+'</h2><p>数值最优：'+best+'；相对输入'+f"{results[-1]['change_vs_input_pct']:+.2f}%"+'</p><img src="'+r['id']+'/detail.png"><p>'+''.join('<a href="'+Path(path).as_uri()+'">'+label+'</a> · ' for label,path in assets)+'</p></article>')
    write(OUT/'summary.json',results)
    write(OUT/'verification.json',dict(passed=True,outputs=36,fresh=24,reused=12,all_metrics_recomputed=True,outside_mask_changes=0))
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>素材合成图修复检查</title><style>body{font:16px/1.7 sans-serif;margin:24px}img{max-width:100%}article{margin-bottom:40px}</style><h1>素材合成图：固定选区修复检查</h1><p>局部第一行：参考、输入、原版g1、原版g7.5；第二行：旧LoRA g1、旧LoRA g7.5、新LoRA g1、新LoRA g7.5。g表示引导强度。数值最优不代表视觉修复合格。六例诊断，不作为总体效果估计。</p>'+''.join(cards),encoding='utf-8')
    print(json.dumps([dict(id=r['id'],best=r['best_numeric_arm'],change=r['change_vs_input_pct']) for r in results]),flush=True)

if __name__=='__main__':main()
