"""Frozen evaluation on the existing monochrome legacy clean/degraded pairs.

All 6 validation + 6 test pairs, two frozen masks, two seeds. No synthetic
scratch truth is invented from image differences. No training or downloads.
"""
from __future__ import annotations
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import argparse
import csv
import gc
import hashlib
import math
from pathlib import Path
import shutil
import sys
import threading
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
import cv2
import joblib
import numpy as np
from PIL import Image,ImageDraw,ImageFilter,ImageOps
import psutil
from skimage.metrics import structural_similarity
import paired_hard_negative as parent
import restore_candidate_ablation as legacy

ROOT=parent.ROOT
RELEASE=ROOT/'data/work/legacy_synthetic_clean_v1'
OUT=ROOT/'artifacts/evaluations/legacy_pair_repair_20260915'
BASE=legacy.BASE
MODES=('current','single_hard')
SEEDS=(42,123)
read,write,sha,image,stamp,link=parent.read,parent.write,parent.sha,parent.image,parent.stamp,parent.link
open_rgb,auto_box=legacy.open_rgb,legacy.auto_box


def load_rows():
    with (RELEASE/'manifest.csv').open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def verify():
    p=read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    for path,digest in p['dependencies'].items():assert sha(path)==digest,path
    return p


def metric(result,source,clean,mask):
    r=np.asarray(result);s=np.asarray(source);c=np.asarray(clean)
    diff=r.astype(np.float64)-c;initial=s.astype(np.float64)-c
    err=(diff**2).mean(axis=2);ie=(initial**2).mean(axis=2)
    changed=np.any(r!=s,axis=2);mse=float(err.mean())
    g=np.asarray(result.convert('L'),dtype=float)-np.asarray(clean.convert('L'),dtype=float)
    out=dict(pixels=int(err.size),sse=float((diff**2).sum()),mse=mse,psnr_db=99. if mse==0 else float(10*np.log10(255**2/mse)),
             mae=float(np.abs(diff).mean()),gray_mse=float((g*g).mean()),
             ssim=float(structural_similarity(r,c,data_range=255,channel_axis=2)),
             input_mse=float(ie.mean()),mse_gain=float(ie.mean()-mse),changed_pixels=int(changed.sum()),
             worsened_reference_pixels=int((err>ie+1e-9).sum()),improved_reference_pixels=int((err<ie-1e-9).sum()),
             outside_writeback_changed=int((changed&~mask).sum()),
             new_near_white_pixels=int((np.all(r>=245,axis=2)&np.any(s<220,axis=2)).sum()))
    assert out['outside_writeback_changed']==0
    return out


def prepare():
    import torch
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline
    assert not OUT.exists(),'Never overwrite an experiment'
    assert psutil.virtual_memory().available>6*2**30 and shutil.disk_usage(ROOT).free>4*2**30
    rows=load_rows();assert len(rows)==75
    counts={s:sum(r['split']==s for r in rows) for s in ('train','validation','test')};assert counts==dict(train=63,validation=6,test=6)
    assert len({r['content_group'] for r in rows})==len(rows)
    release_hashes=read(RELEASE/'files_sha256.json')
    for rel,digest in release_hashes.items():assert sha(RELEASE/rel)==digest
    selected=sorted([r for r in rows if r['split'] in ('validation','test')],key=lambda r:(r['split']=='test',r['sample_id']))
    assert len(selected)==12 and all(not r['mask_path'] for r in selected)
    selection=read(parent.OUT/'selection.json');assert read(parent.OUT/'audit.json')['status']=='passed'
    assert sha(parent.OUT/'selection.json')==(parent.OUT/'selection.sha256').read_text().strip()
    model_specs={'current':selection['arms']['baseline'],'single_hard':selection['arms']['single_hard']}
    assert model_specs['current']['safe']==.05 and model_specs['single_hard']['safe']==.075
    classifiers={m:joblib.load(a['model']['path']) for m,a in model_specs.items()}
    frozen=[Path(__file__),Path(parent.__file__),Path(legacy.__file__),Path(parent.context.__file__),
            Path(parent.context.parent.__file__),Path(parent.context.parent.previous.__file__),
            Path(parent.context.parent.mixed.__file__),Path(parent.context.parent.mixed.old.__file__),
            Path(parent.context.parent.detector.__file__),ROOT/'src/photo_revival/two_stage_restoration.py',
            RELEASE/'manifest.csv',RELEASE/'files_sha256.json',RELEASE/'DATASET_CARD.md',RELEASE/'cleaning_report.json',
            parent.OUT/'selection.json',parent.OUT/'audit.json',parent.context.parent.detector.CHECKPOINT]
    frozen += [Path(a['model']['path']) for a in model_specs.values()]
    runtime=read(parent.context.parent.mixed.OUT/'mixed/runtime.json');frozen += [Path(runtime['checkpoint']['path'])]
    frozen += list(BASE.rglob('*.fp16.safetensors'))+list(BASE.rglob('*.json'))+list(BASE.rglob('merges.txt'))
    original_prompt=parent.HOLDOUT/'cached_prompt.pt'
    frozen += [original_prompt,parent.HOLDOUT/'prompt_cache_verification.json']
    OUT.mkdir();(OUT/'inputs').mkdir();started=time.monotonic()
    write(OUT/'plan.json',dict(samples=[r['sample_id'] for r in selected],splits=counts,modes=list(MODES),seeds=list(SEEDS),
          thresholds={m:a['safe'] for m,a in model_specs.items()},steps=30,strength=.75,guidance=7.5,
          changed_only='Candidate classifier and its previously fixed calibration gate.',
          no_training=True,no_selection_using_validation_or_test_outputs=True,generated_before_detector_inference=True))
    torch.set_num_threads(4);cv2.setNumThreads(4)
    detector=parent.context.parent.load_model('mixed');samples=[]
    for row in selected:
        sid=row['sample_id'];d=OUT/'inputs'/sid;d.mkdir()
        original_input=ImageOps.exif_transpose(open_rgb(RELEASE/row['degraded_path']))
        original_target=ImageOps.exif_transpose(open_rgb(RELEASE/row['clean_path']))
        assert original_input.size==original_target.size==(int(row['width']),int(row['height']))
        source=original_input;clean=original_target
        if max(source.size)>1024:
            size=tuple(max(1,round(v*1024/max(source.size))) for v in source.size)
            source=source.resize(size,Image.Resampling.LANCZOS);clean=clean.resize(size,Image.Resampling.LANCZOS)
        source.save(d/'input_full.png');clean.save(d/'target_full.png')
        caches={};masks={}
        for condition,picture in [('degraded',source),('target_control',clean)]:
            gray=np.asarray(picture.convert('L'));p,q=parent.context.parent.previous.predict(detector,gray)
            raw=np.maximum(p,q)>=.4
            x,labels,_=parent.context.parent.previous.features(gray,p,q,raw)
            extended,edges=parent.context.context_features(gray,labels,x)
            scores={m:parent.probabilities(c,extended) for m,c in classifiers.items()}
            np.savez_compressed(d/f'{condition}_detection.npz',p=p,q=q,x=x,extended=extended,labels=labels,edges=edges,**scores)
            condition_masks={'raw':raw,**{m:np.r_[False,v>=model_specs[m]['safe']][labels] for m,v in scores.items()}}
            for m,mask in condition_masks.items():Image.fromarray(mask.astype(np.uint8)*255).save(d/f'{condition}_{m}_mask.png')
            caches[condition]=dict(coverage={m:float(v.mean()) for m,v in condition_masks.items()},
                                   path=str(d/f'{condition}_detection.npz'))
            if condition=='degraded':masks=condition_masks
        box=auto_box(masks['raw']);crop=source.crop(box);target_crop=clean.crop(box)
        crop.save(d/'input_crop.png');target_crop.save(d/'target_crop.png')
        work,fit=Pipeline._prepare_working_image(crop,1024);work.save(d/'working_input.png')
        radius=math.ceil(4*max(source.size)/512);packed={}
        for m in MODES:
            full=Image.fromarray(masks[m].astype(np.uint8)*255);wb=full.crop(box)
            gen=Pipeline._mask_to_working(full.filter(ImageFilter.MaxFilter(2*radius+1)).crop(box),fit,work.size)
            wb.save(d/f'{m}_writeback.png');gen.save(d/f'{m}_generation.png')
            work_wb=np.asarray(Pipeline._mask_to_working(wb,fit,work.size))>0
            assert np.all((np.asarray(gen)>0)[work_wb])
            latent=cv2.resize((np.asarray(gen)>0).astype(np.uint8),(work.width//8,work.height//8),interpolation=cv2.INTER_NEAREST)
            coverage=cv2.resize(latent,(work.width,work.height),interpolation=cv2.INTER_NEAREST)>0
            packed[m]=dict(writeback_path=str(d/f'{m}_writeback.png'),generation_path=str(d/f'{m}_generation.png'),
                           writeback_pixels=int((np.asarray(wb)>0).sum()),latent_pixels=int(latent.sum()),
                           latent_writeback_coverage=float(coverage[work_wb].mean()) if work_wb.any() else None)
            assert not work_wb.any() or packed[m]['latent_pixels']>0
            Image.composite(Image.blend(crop,Image.new('RGB',crop.size,'#ed2244'),.5),crop,wb).save(d/f'{m}_overlay.png')
        window=source.copy();ImageDraw.Draw(window).rectangle(box,outline='#ed2244',width=3);window.save(d/'automatic_window.png')
        samples.append(dict(sample_id=sid,split=row['split'],source_id=row['source_id'],source_record=row,
                            source_path=str(d/'input_full.png'),clean_full_path=str(d/'target_full.png'),
                            crop_input_path=str(d/'input_crop.png'),clean_path=str(d/'target_crop.png'),working_input_path=str(d/'working_input.png'),
                            original_size=list(original_input.size),source_size=list(source.size),crop_box=box,fitted_size=list(fit),working_size=list(work.size),
                            radius=radius,masks=packed,detection=caches))
        frozen += [RELEASE/row[k] for k in ('clean_path','degraded_path')]
        print(f'Prepared {len(samples)}/12 {sid} {row["split"]}; masks '+str({m:v['writeback_pixels'] for m,v in packed.items()}),flush=True)
    del detector,classifiers;parent.context.parent.detector._load_model.cache_clear();gc.collect()
    frozen += [OUT/'plan.json']+[f for f in (OUT/'inputs').rglob('*') if f.is_file()]
    p=dict(experiment=OUT.name,samples=samples,modes=list(MODES),seeds=list(SEEDS),planned_results=48,
           dependencies={str(f):sha(f) for f in frozen},classifiers=model_specs,
           repair=dict(base=str(BASE),lora=False,swinir=False,prompt='restored old photo, repaired, clean, no scratches',
                       steps=30,effective_steps=22,strength=.75,guidance=7.5,working_size=1024),
           geometry='Source/target same maxside1024 normalization; shared automatic raw-candidate square<=512 crop; working1024; mode-specific radius dilation; hard writeback through original mode mask only.',
           evaluation='Full normalized image and shared window versus existing clean target: RGB MSE/PSNR/SSIM, grayscale MSE, pixel error improvement/worsening. No scratch precision/recall or normal-pixel truth claims.',
           source_scope='Use all six remaining validation and six remaining test pairs. No training or threshold/step/sample choice on this dataset. Original train63 is unused this round.',
           limitations=['Legacy targets may have existing damage, paper tints, blur and noise.',
                        'Input contains global noise/color changes and local defects; a local repair window cannot repair the entire degradation.',
                        'Only six sources per split. Target photos have been visually reviewed for color/quality; not a blinded dataset.',
                        'Historical use by old LoRA/legacy tools and upstream base-model training overlap are not ruled out. Current run loads no LoRA.',
                        'Target-control candidates show preservation risk, not a labelled false-positive rate.'],
           seed_policy='Reset CUDA generator for each unique sample/mask/seed; byte-identical working image+generation mask+seed may reuse an already computed raw output.',
           memory_policy='Encode prompt once, compare cached embeddings with prior verified cache, release text encoders/tokenizers before denoising; start available RAM>=11GiB, floor6GiB, free disk>=4GiB, CUDA allocator fraction0.9.',
           prompt_reference=str(original_prompt),preparation_seconds=time.monotonic()-started)
    shutil.copyfile(__file__,OUT/'experiment_script_snapshot.py');write(OUT/'protocol.json',p)
    (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'),encoding='ascii')
    write(OUT/'status.json',dict(status='prepared',completed=0,total=48))
    print('Frozen existing-pair restoration comparison prepared.',flush=True)


def run():
    import torch
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline
    p=verify();assert read(OUT/'status.json')['status']=='prepared','Inspect an interrupted run before continuing'
    assert torch.cuda.is_available() and psutil.virtual_memory().available>=11*2**30
    assert shutil.disk_usage(OUT).free>=4*2**30
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.9,0)
    stop=threading.Event();process=psutil.Process();rows=[];cache={}
    resources=dict(max_process_rss_GiB=0.,min_available_ram_GiB=psutil.virtual_memory().available/2**30,device=torch.cuda.get_device_name(),downloads=False)
    def monitor():
        while not stop.is_set():
            resources['max_process_rss_GiB']=max(resources['max_process_rss_GiB'],process.memory_info().rss/2**30)
            resources['min_available_ram_GiB']=min(resources['min_available_ram_GiB'],psutil.virtual_memory().available/2**30)
            stop.wait(.5)
    thread=threading.Thread(target=monitor,daemon=True);thread.start();pipeline=Pipeline(str(BASE),None,device='cuda')
    try:
        start=time.monotonic();pipeline.load_sdxl();pipe=pipeline.sdxl_pipe;pipe.set_progress_bar_config(disable=True)
        with torch.inference_mode():
            tensors=pipe.encode_prompt(prompt=p['repair']['prompt'],device=torch.device('cuda'),num_images_per_prompt=1,do_classifier_free_guidance=True)
            cached={k:v.detach().cpu().clone() for k,v in zip(('prompt_embeds','negative_prompt_embeds','pooled_prompt_embeds','negative_pooled_prompt_embeds'),tensors)}
        old=torch.load(p['prompt_reference'],map_location='cpu',weights_only=True)
        assert set(cached)==set(old) and all(torch.equal(cached[k],old[k]) for k in old)
        del tensors,old;pipe.remove_all_hooks();pipe.text_encoder=None;pipe.text_encoder_2=None;pipe.tokenizer=None;pipe.tokenizer_2=None
        gc.collect();torch.cuda.empty_cache();pipe.enable_model_cpu_offload()
        resources['model_load_prompt_seconds']=time.monotonic()-start
        resources['prompt_matches_previously_verified_cache']=True
        print('Prompt verified; text encoders released. Free RAM '+str(psutil.virtual_memory().available/2**30)+' GiB',flush=True)
        for sample in p['samples']:
            for seed in SEEDS:
                for mode in MODES:
                    assert psutil.virtual_memory().available>=6*2**30 and shutil.disk_usage(OUT).free>=4*2**30
                    sid=sample['sample_id'];d=OUT/'predictions'/sid/f'{mode}_seed{seed}';d.mkdir(parents=True)
                    start=time.monotonic();torch.cuda.reset_peak_memory_stats();steps=[];decodes=[]
                    write(OUT/'status.json',dict(status='running',completed=len(rows),total=48,current=dict(sample_id=sid,mode=mode,seed=seed)))
                    record=dict(sample_id=sid,split=sample['split'],mode=mode,seed=seed,protocol_sha256=sha(OUT/'protocol.json'))
                    source=open_rgb(sample['source_path']);target=open_rgb(sample['clean_full_path']);crop=open_rgb(sample['crop_input_path']);clean=open_rgb(sample['clean_path'])
                    work=open_rgb(sample['working_input_path']);mask=Image.open(sample['masks'][mode]['writeback_path']).convert('L');gen=Image.open(sample['masks'][mode]['generation_path']).convert('L')
                    wb=np.asarray(mask)>0;generator=torch.Generator('cuda').manual_seed(seed)
                    record['initial_rng_sha256']=hashlib.sha256(generator.get_state().cpu().numpy().tobytes()).hexdigest()
                    key=sha(sample['working_input_path'])+sha(sample['masks'][mode]['generation_path'])+str(seed)
                    record['generation_key']=key;record['reused_from']=None;record['passthrough']=not wb.any()
                    if wb.any():
                        if key in cache:
                            reference=cache[key];raw=open_rgb(reference['raw_path']);steps=reference['denoising_steps'];decodes=reference['decode_tiles']
                            record['reused_from']=dict(sample_id=reference['sample_id'],mode=reference['mode'],seed=seed)
                            link(reference['raw_path'],d/'raw.png')
                        else:
                            def callback(_pipe,index,timestep,values):
                                finite=bool(torch.isfinite(values['latents']).all());steps.append(dict(index=index,timestep=float(timestep),finite=finite))
                                if not finite:raise FloatingPointError('Nonfinite latent')
                                if psutil.virtual_memory().available<6*2**30:raise RuntimeError('RAM floor during inference')
                                return {}
                            def decode_hook(_module,_args,output):
                                finite=bool(torch.isfinite(output).all());decodes.append(dict(shape=list(output.shape),finite=finite))
                                if not finite:raise FloatingPointError('Nonfinite decode')
                            hook=pipe.vae.decoder.register_forward_hook(decode_hook)
                            try:
                                raw=pipe(image=work,mask_image=gen,**cached,strength=.75,guidance_scale=7.5,num_inference_steps=30,
                                         generator=generator,width=work.width,height=work.height,callback_on_step_end=callback).images[0].convert('RGB')
                            finally:hook.remove();pipe.maybe_free_model_hooks();torch.cuda.empty_cache()
                            assert len(steps)==22==pipe.num_timesteps and decodes and raw.size==work.size
                            raw.save(d/'raw.png')
                        projected=raw.crop((0,0,*sample['fitted_size'])).resize(crop.size,Image.Resampling.LANCZOS)
                        roi=Image.composite(projected,crop,mask)
                        record.update(raw_path=str(d/'raw.png'),raw_sha256=sha(d/'raw.png'))
                        del raw,projected
                    else:roi=crop.copy();record.update(raw_path=None,raw_sha256=None)
                    final=source.copy();final.paste(roi,sample['crop_box'][:2]);fullmask=Image.new('L',source.size);fullmask.paste(mask,sample['crop_box'][:2])
                    for name,im in [('roi',roi),('final',final)]:
                        im.save(d/f'{name}.png');record[name+'_path']=str(d/f'{name}.png');record[name+'_sha256']=sha(d/f'{name}.png')
                    record.update(status='ok',roi_scores=metric(roi,crop,clean,wb),full_scores=metric(final,source,target,np.asarray(fullmask)>0),
                                  roi_input_scores=metric(crop,crop,clean,np.zeros_like(wb)),full_input_scores=metric(source,source,target,np.zeros_like(np.asarray(fullmask),bool)),
                                  denoising_steps=steps,decode_tiles=decodes,elapsed_seconds=time.monotonic()-start,
                                  peak_cuda_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_cuda_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                                  available_ram_GiB=psutil.virtual_memory().available/2**30)
                    rows.append(record)
                    if wb.any() and key not in cache:cache[key]=record
                    write(OUT/'records.json',rows)
                    print(f'[{len(rows)}/48] {sid} {mode} seed{seed}: {record["elapsed_seconds"]:.1f}s; full MSE {record["full_scores"]["mse"]:.2f} vs input {record["full_input_scores"]["mse"]:.2f}; RAM {record["available_ram_GiB"]:.2f} GiB',flush=True)
                    del source,target,crop,clean,work,mask,gen,wb,roi,final,fullmask,generator;gc.collect()
        write(OUT/'status.json',dict(status='complete',completed=48,total=48,diffusion_calls=len(cache),reused_conditions=sum(r['reused_from'] is not None for r in rows)))
    except Exception as error:
        write(OUT/'status.json',dict(status='stopped',completed=len(rows),total=48,error=type(error).__name__+': '+str(error)))
        raise
    finally:
        pipeline.cleanup();stop.set();thread.join(timeout=2);resources['successful_conditions']=len(rows);resources['diffusion_calls']=len(cache)
        write(OUT/'resources.json',resources)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('prepare','run'))
    globals()[parser.parse_args().action]()
