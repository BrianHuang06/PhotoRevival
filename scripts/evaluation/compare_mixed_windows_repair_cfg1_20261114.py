"""Matched full automatic pipeline diagnostic: fixed14 inputs, two detectors."""
from pathlib import Path
import gc,time,json,html
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont,ImageOps
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol
from photo_revival.native_zoo_detection import NativeZooScratchDetector,_load
from photo_revival import restoration_inputs as geometry
from scripts.evaluation.evaluate_sdxl_1024_20261111_v3 import load
from scripts.evaluation.evaluate_all_textures_20261112 import measure,rgb,mask
from scripts.diagnostics.diagnose_detector_materials_20261112_v2 import IDS
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/mixed_windows_repair_cfg1_20261114'
PARENT=ROOT/'artifacts/evaluations/all_textures1024_20261112'

def prepare():
    OUT.mkdir(exist_ok=True)
    rows=[r for r in read(PARENT/'evaluation_cases.json') if r['group']=='real' or r['id'] in IDS]
    assert len(rows)==14
    configs={'old':str(ROOT/'artifacts/evaluations/detector_interleave_20261114/detector_calibrated.json'),'new':str(ROOT/'artifacts/evaluations/detector_mixed_windows_20261114/detector_calibrated.json')}
    parent=verify_protocol(PARENT/'evaluation_protocol.json');adapter=Path(read(parent['config'])['output_dir'])/'final/adapter_model.safetensors'
    assets={}
    for r in rows:
        for k in ['input','target','mask','effective_damage','alpha_support','trusted_reference']:
            if k in r:assets[r[k]]=sha(r[k])
    p=dict(script_sha256=sha(__file__),parent_protocol_sha256=sha(PARENT/'evaluation_protocol.json'),adapter_sha256=sha(adapter),adapter_path=str(adapter),detector_configs=configs,detector_hashes={a:sha(c) for a,c in configs.items()},assets=assets,cases=rows,settings=dict(resolution=1024,guidance=1.,strength=.95,planned_steps=30,actual_steps=28,seed=42,precision='BF16 UNet / FP32 VAE'),scope='Six predefined material diagnostic cases plus eight existing real full photos; 14 fresh candidate outputs plus14 hash-verified reused interleave baseline outputs, not full250 validation. GT used for scoring only. No dilation. Fresh original-size detection then aspect-preserving long-side1024 repair and original-size mask-only writeback.',training=False,production_changed=False,decision_basis='User asks to judge detector improvements by final restoration, stratified damage benefit and normal-content harm. Compare interleave versus mixed ordinary/hard windows. Reuse exact prior interleave repairs with recorded lineage. No additional training or threshold tuning.')
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==p
    else:write(OUT/'protocol.json',p)
    torch.set_num_threads(4)
    for arm,cfg in configs.items():
        detector=NativeZooScratchDetector(cfg,'cuda')
        for r in rows:
            dest=OUT/r['id'];dest.mkdir(exist_ok=True);record=dest/(arm+'_detection.json')
            if record.exists():
                rec=read(record);assert sha(dest/(arm+'_mask.png'))==rec['mask_sha256'] and rec['protocol_sha256']==sha(OUT/'protocol.json');continue
            inp=rgb(r['input']);det=detector.detect_with_details(inp);assert not det.metadata['uses_annotations']
            Image.fromarray(det.mask).save(dest/(arm+'_mask.png'))
            write(record,dict(metadata=det.metadata,input_sha256=sha(r['input']),mask_sha256=sha(dest/(arm+'_mask.png')),selected_fraction=float((det.mask>0).mean()),protocol_sha256=sha(OUT/'protocol.json')))
        print('Fresh detection complete',arm,flush=True)
    reuse_root=ROOT/'artifacts/evaluations/interleave_repair_cfg1_20261114'
    source_protocol=read(reuse_root/'protocol.json')
    assert source_protocol['settings']==p['settings'] and source_protocol['adapter_sha256']==p['adapter_sha256']
    assert source_protocol['detector_hashes']['new']==p['detector_hashes']['old']
    lineage=[]
    for r in rows:
        dest=OUT/r['id'];source=reuse_root/r['id'];rec=read(source/'new.json')
        assert rec['protocol_sha256']==sha(reuse_root/'protocol.json') and rec['input_sha256']==sha(r['input'])
        assert sha(source/'new.png')==rec['output_sha256']
        assert np.array_equal(mask(source/'new_mask.png'),mask(dest/'old_mask.png'))
        if not (dest/'old.json').exists():
            (dest/'old.png').write_bytes((source/'new.png').read_bytes())
            write(dest/'old.json',dict(rec,arm='old',mask_sha256=sha(dest/'old_mask.png'),protocol_sha256=sha(OUT/'protocol.json'),reused=True,reused_source=str(source/'new.png'),reused_record_sha256=sha(source/'new.json'),reused_protocol_sha256=sha(reuse_root/'protocol.json')))
        lineage.append(dict(id=r['id'],source=str(source/'new.png'),output_sha256=rec['output_sha256']))
    write(OUT/'reuse_lineage.json',dict(source_protocol=str(reuse_root/'protocol.json'),source_protocol_sha256=sha(reuse_root/'protocol.json'),same_settings=True,same_model_and_input=True,fresh_masks_equal=True,outputs=lineage))
    _load.cache_clear();gc.collect();torch.cuda.empty_cache()
    return p,parent

def main():
    p,parent=prepare();rows=p['cases'];torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    pipe,emb=load(parent,'new1024');observed=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,o:observed.append(str((o[0] if isinstance(o,tuple) else o.sample).dtype)))
    started=time.monotonic();done=0
    for r in rows:
        dest=OUT/r['id'];inp=rgb(r['input']);original=Image.fromarray(inp)
        for arm in ['old','new']:
            output=dest/(arm+'.png');record=dest/(arm+'.json');support=mask(dest/(arm+'_mask.png'));observed.clear()
            if record.exists():
                rec=read(record);assert sha(output)==rec['output_sha256'] and rec['protocol_sha256']==sha(OUT/'protocol.json');done+=1;continue
            work,fitted=geometry.prepare_working_image(original,1024)
            wm=geometry.mask_to_working(Image.fromarray(support.astype('uint8')*255),fitted,work.size);selected=np.asarray(wm)>0;result=np.asarray(work).copy()
            if selected.any():
                with torch.inference_mode():
                    latent=pipe(image=work,mask_image=wm,width=work.width,height=work.height,strength=.95,num_inference_steps=30,guidance_scale=1.,generator=torch.Generator('cuda').manual_seed(42),output_type='latent',**emb).images
                    assert len(observed)==28 and set(observed)=={'torch.bfloat16'} and pipe.vae.dtype==torch.float32 and torch.isfinite(latent).all()
                    decoded=pipe.vae.decode(latent.float()/pipe.vae.config.scaling_factor,return_dict=False)[0];assert torch.isfinite(decoded).all()
                    raw=np.asarray(pipe.image_processor.postprocess(decoded,output_type='pil')[0]);result[selected]=raw[selected]
            restored=np.asarray(geometry.to_original(Image.fromarray(result),fitted,original.size));final=inp.copy();final[support]=restored[support]
            assert np.array_equal(final[~support],inp[~support]);Image.fromarray(final).save(output)
            write(record,dict(id=r['id'],arm=arm,output_sha256=sha(output),input_sha256=sha(r['input']),mask_sha256=sha(dest/(arm+'_mask.png')),working_size=work.size,original_size=original.size,actual_steps=len(observed),protocol_sha256=sha(OUT/'protocol.json'),metrics=measure(final,r)))
            done+=1;write(OUT/'execution.json',dict(status='running',completed=done,total=28,case=r['id'],arm=arm,seconds=time.monotonic()-started));print(json.dumps(read(OUT/'execution.json')),flush=True)
    hook.remove();del pipe,emb;gc.collect();torch.cuda.empty_cache();finish(p)

def finish(p):
    records=[];cards=[];font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18);verified=0
    for r in p['cases']:
        dest=OUT/r['id'];inp=rgb(r['input']);metrics={'input':measure(inp,r)}
        for arm in ['old','new']:
            rec=read(dest/(arm+'.json'));a=rgb(dest/(arm+'.png'));support=mask(dest/(arm+'_mask.png'))
            assert sha(dest/(arm+'.png'))==rec['output_sha256'] and rec['protocol_sha256']==sha(OUT/'protocol.json')
            assert np.array_equal(a[~support],inp[~support]);metrics[arm]=measure(a,r);assert metrics[arm]==rec['metrics'];verified+=1
        if r['group']=='materials':records.append(dict(id=r['id'],source=r['source'],metrics=metrics))
        panels=[('输入',r['input']),('上轮穿插检测器＋同一修复模型',str(dest/'old.png')),('本轮普通难例混合＋同一修复模型',str(dest/'new.png'))]
        canvas=Image.new('RGB',(1536,556),'white');draw=ImageDraw.Draw(canvas)
        for j,(label,path) in enumerate(panels):
            im=ImageOps.contain(Image.open(path).convert('RGB'),(504,512));canvas.paste(im,(j*512+(512-im.width)//2,0));draw.text((j*512+6,522),label,fill='black',font=font)
        canvas.save(dest/'comparison.jpg',quality=97)
        # Full-resolution crop selected by automatic mask union, independent of repair output.
        union=mask(dest/'old_mask.png')|mask(dest/'new_mask.png');h,w=union.shape;side=min(256,h,w)
        ys=list(range(0,h-side+1,max(1,side//2)))+[h-side];xs=list(range(0,w-side+1,max(1,side//2)))+[w-side]
        _,x,y=max((int(union[y:y+side,x:x+side].sum()),x,y) for x in xs for y in ys)
        detail=Image.new('RGB',(side*3,side+36),'white');dd=ImageDraw.Draw(detail)
        for j,(label,path) in enumerate(panels):detail.paste(Image.open(path).convert('RGB').crop((x,y,x+side,y+side)),(j*side,0));dd.text((j*side+4,side+4),['Input','Old detector','New detector'][j],fill='black')
        detail.save(dest/'detail.png')
        cards.append('<h2>'+html.escape(r['id'])+'</h2><img style="width:100%" src="'+r['id']+'/comparison.jpg"><p><a href="'+r['id']+'/detail.png">局部原像素对比</a> · <a href="'+r['id']+'/old_mask.png">旧自动掩膜</a> · <a href="'+r['id']+'/new_mask.png">新自动掩膜</a></p>')
    means={a:{k:float(np.mean([r['metrics'][a][k] for r in records if r['metrics'][a][k] is not None])) for k in records[0]['metrics'][a]} for a in ['input','old','new']}
    summary=dict(means=means,new_better_damage_than_old=sum(r['metrics']['new']['visible_damage_mse']<r['metrics']['old']['visible_damage_mse'] for r in records),material_cases=6,real_cases=8,outputs=verified,visual_review_pending=True)
    write(OUT/'summary.json',summary);write(OUT/'scorecard.json',records);write(OUT/'verification.json',dict(passed=True,outputs=verified,all_metrics_recomputed=True,outside_automatic_mask_changes=0))
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>新旧检测器完整修复对比</title><h1>自动检测→SDXL＋同一LoRA：CFG1 / 1024</h1><p>六素材诊断图＋八实拍；同强度0.95、28实际步、seed42。自动选区外写回不变，不代表模型学会保护。不是全250例测试。</p>'+''.join(cards),encoding='utf-8')
    write(OUT/'execution.json',dict(status='visual_review_pending',completed=verified,total=28));print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
