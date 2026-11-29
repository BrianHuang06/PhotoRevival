"""Fresh fixed detector -> original SDXL + existing mixed LoRA, full real photos."""
from pathlib import Path
import time,json,html,zipfile
import numpy as np
from PIL import Image,ImageOps,ImageDraw
import torch
from types import SimpleNamespace
from scripts.evaluation.evaluate_supervision_recipe_20261111_v2 import load_pipeline,OUT as PILOT
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol
from photo_revival.training.method_lock import check_method_lock
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from photo_revival import restoration_inputs as geometry

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/real_end_to_end_1024_20261111'


def main():
    assert not (OUT/'protocol.json').exists(),'Preserve existing run'
    old=verify_protocol(PILOT/'protocol.json');lock=read(ROOT/'configs/research_method_lock.json')
    identity=check_method_lock(SimpleNamespace(base_model=lock['base_model']))
    config=read(old['configs']['mixed']);endpoint=Path(config['output_dir'])/'final'
    cases=[dict(id=r['id'],input=r['input'],input_sha256=r['input_sha256']) for r in read(PILOT/'real_cases.json')]
    for r in cases:assert sha(r['input'])==r['input_sha256']
    p=dict(date='2026-11-11',cases=cases,scope='All8 prior real-photo focus originals, full images, no synthetic damage or label pixels',
        detector_config=lock['detector_config'],detector=read(ROOT/lock['detector_config']),method_check=identity,
        detector_execution='Fresh CPU FP32 native512 tiles/stride384 at fixed threshold0.1; no resize, morphology, manual completion or cached masks',
        restoration='Original SDXL Inpainting plus existing mixed LoRA',adapter=str(endpoint),adapter_sha256=sha(endpoint/'adapter_model.safetensors'),
        base_model=lock['base_model'],working_long_side=1024,geometry='Preserve aspect ratio; pad right/bottom to multiples64, mask padding0; retain full photo',
        writeback='Composite raw at working automatic mask; remove padding, LANCZOS to original size, hard-write only original detector mask pixels',
        strength=.95,planned_steps=30,actual_steps=28,guidance=7.5,seed=42,
        prompt=config['prompt'],precision='BF16 UNet, FP32 VAE',adapter_training_resolution=512,
        new_training=False,production_changed=False,manual_masks_used=False,cached_masks_used=False,
        implementation_sha256=sha(__file__),pilot_protocol_sha256=sha(PILOT/'protocol.json'),
        dependencies={name:sha(ROOT/name) for name in ['src/photo_revival/native_zoo_detection.py',
            'src/photo_revival/detector_zoo_models.py','src/photo_revival/restoration_inputs.py',
            'scripts/evaluation/evaluate_supervision_recipe_20261111_v2.py','src/photo_revival/training/diffusion_lora_trainer.py']})
    write(OUT/'protocol.json',p);torch.set_num_threads(4)
    detector=NativeZooScratchDetector(ROOT/lock['detector_config'],device='cpu')
    for i,r in enumerate(cases,1):
        dest=OUT/r['id'];dest.mkdir(parents=True,exist_ok=True)
        with Image.open(r['input']) as source:original=ImageOps.exif_transpose(source).convert('RGB')
        a=np.asarray(original);started=time.monotonic();det=detector.detect_with_details(a)
        assert det.mask.shape==a.shape[:2] and np.isin(det.mask,[0,255]).all()
        assert det.metadata['threshold']==.1 and det.metadata['uses_annotations'] is False
        original.save(dest/'original.png');Image.fromarray(det.mask).save(dest/'detector_mask.png')
        np.savez_compressed(dest/'detector_score.npz',score=det.score)
        marked=a.copy();selected=det.mask>0;marked[selected]=np.round(.55*a[selected]+.45*np.array([255,30,30])).astype(np.uint8)
        Image.fromarray(marked).save(dest/'detection_overlay.png')
        write(dest/'detection.json',dict(id=r['id'],fresh_detector_call=True,seconds=time.monotonic()-started,
            original_size=list(original.size),selected_pixels=int(selected.sum()),selected_fraction=float(selected.mean()),
            mask_sha256=sha(dest/'detector_mask.png'),score_sha256=sha(dest/'detector_score.npz'),
            details=det.metadata))
        print(f'Detected {i}/8 {r["id"]}: {selected.mean():.2%} selected',flush=True)
    pipe,embeddings=load_pipeline(old,'mixed');observed=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,r:observed.append(str((r[0] if isinstance(r,tuple) else r.sample).dtype)))
    records=[]
    with torch.inference_mode():
        for i,r in enumerate(cases,1):
            dest=OUT/r['id'];original=Image.open(dest/'original.png').convert('RGB');support=Image.open(dest/'detector_mask.png').convert('L')
            work,fitted=geometry.prepare_working_image(original,1024);workmask=geometry.mask_to_working(support,fitted,work.size)
            work.save(dest/'working_input.png');workmask.save(dest/'working_mask.png');observed.clear();started=time.monotonic()
            if workmask.getbbox():
                latent=pipe(image=work,mask_image=workmask,height=work.height,width=work.width,strength=p['strength'],
                    num_inference_steps=p['planned_steps'],guidance_scale=p['guidance'],
                    generator=torch.Generator('cuda').manual_seed(p['seed']),output_type='latent',**embeddings).images
                assert len(observed)==28 and set(observed)=={'torch.bfloat16'} and torch.isfinite(latent).all()
                assert pipe.vae.dtype==torch.float32
                decoded=pipe.vae.decode(latent.float()/pipe.vae.config.scaling_factor,return_dict=False)[0]
                assert torch.isfinite(decoded).all();generated=pipe.image_processor.postprocess(decoded,output_type='pil')[0]
            else:generated=work.copy()
            generated.save(dest/'raw_generation.png')
            w=np.asarray(work).copy();raw=np.asarray(generated);wm=np.asarray(workmask)>0;w[wm]=raw[wm]
            Image.fromarray(w).save(dest/'working_composite.png')
            restored=np.asarray(geometry.to_original(Image.fromarray(w),fitted,original.size))
            inp=np.asarray(original);mask_orig=np.asarray(support)>0;result=inp.copy();result[mask_orig]=restored[mask_orig]
            assert result.shape==inp.shape and np.array_equal(result[~mask_orig],inp[~mask_orig])
            Image.fromarray(result).save(dest/'restored.png')
            rec=dict(id=r['id'],source=r['input'],source_sha256=sha(r['input']),original_size=list(original.size),
                working_size=list(work.size),fitted=list(fitted),detection=read(dest/'detection.json'),
                actual_steps=len(observed),repair_seconds=time.monotonic()-started,outside_mask_changed_pixels=0,
                mean_change_in_selected_pixels=float(np.abs(result.astype(float)-inp)[mask_orig].mean()) if mask_orig.any() else 0,
                protocol_sha256=sha(OUT/'protocol.json'),assets={name:sha(dest/name) for name in ['original.png','detector_mask.png','detection_overlay.png','working_input.png','working_mask.png','raw_generation.png','working_composite.png','restored.png']})
            write(dest/'record.json',rec);records.append(rec)
            # Full images fitted only for display, never cropped.
            canvas=Image.new('RGB',(1536,560),'white');draw=ImageDraw.Draw(canvas)
            for j,(label,path) in enumerate([('Original',dest/'original.png'),('Fresh detector',dest/'detection_overlay.png'),('Our SDXL + LoRA /1024',dest/'restored.png')]):
                im=ImageOps.contain(Image.open(path),(504,512));canvas.paste(im,(j*512+(512-im.width)//2,(512-im.height)//2));draw.text((j*512+5,520),r['id']+' '+label,fill='black')
            canvas.save(dest/'comparison.jpg',quality=97)
            print(f'Restored {i}/8 {r["id"]}: original{original.size}, work{work.size}, {rec["repair_seconds"]:.1f}s',flush=True)
    hook.remove();write(OUT/'records.json',records)
    cards=[]
    for r in records:
        sid=r['id'];cards.append(f'<article><h2>{sid}</h2><p>原图{r["original_size"]}；工作尺寸{r["working_size"]}；自动选中{r["detection"]["selected_fraction"]:.2%}；选区外改变0像素。</p><a href="{sid}/comparison.jpg"><img src="{sid}/comparison.jpg"></a><p>'+ ' · '.join(f'<a href="{sid}/{filename}">{label}</a>' for label,filename in [('原图','original.png'),('检测掩膜','detector_mask.png'),('检测叠加','detection_overlay.png'),('完整修复图','restored.png'),('原始生成','raw_generation.png')])+'</p></article>')
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>真实素材完整流程</title><style>body{font:18px sans-serif;max-width:1500px;margin:24px auto}img{width:100%}article{border-top:2px solid #ccc;margin-top:32px}</style><h1>真实素材：我们的检测器 → SDXL＋LoRA完整修复</h1><p>8张真实完整照片，重新检测hard010，阈值0.1，SDXL长边1024、strength0.95、30计划步/28实际步。现有混合LoRA为512训练模型。无手绘掩膜、无合成破损、无新训练；没有替换线上模型。左：原图；中：红色检测选区；右：原尺寸修复图。没有干净真值，不报告修复准确率。</p>'+''.join(cards),encoding='utf-8')
    with zipfile.ZipFile(OUT/'restored_photos.zip','w',zipfile.ZIP_DEFLATED) as z:
        for r in records:
            for name in ['original.png','detector_mask.png','detection_overlay.png','restored.png','record.json']:z.write(OUT/r['id']/name,r['id']+'/'+name)
        z.write(OUT/'protocol.json','protocol.json')
    write(OUT/'completion.json',dict(status='inference_complete_visual_review_pending',photos=8,fresh_detections=8,
        repaired_whole_images=8,new_training=False,production_changed=False,protocol_sha256=sha(OUT/'protocol.json')))
    print('8 fresh detections and8 whole-image restorations complete',flush=True)


if __name__=='__main__':main()
