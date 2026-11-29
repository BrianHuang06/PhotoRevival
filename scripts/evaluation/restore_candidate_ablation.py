"""Does candidate filtering improve repair? Frozen automatic local1024 pilot.

15 inputs x 3 candidate masks x 2 seeds; no manual ROI/masks, no training,
no download, no production changes. One shared algorithmic crop per input.
"""
from __future__ import annotations
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import argparse
import gc
import hashlib
import math
from pathlib import Path
import shutil
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
import scratch_candidate_verifier as parent

ROOT = parent.ROOT
OUT = ROOT / "artifacts/evaluations/candidate_repair_local1024_20260914"
BASE = ROOT / "models/base/AI-ModelScope/stable-diffusion-xl-1___0-inpainting-0___1"
PREV = parent.OUT
MODES = ("baseline", "conservative", "balanced")
SEEDS = (42, 123)
read, write, sha, image, link = parent.read, parent.write, parent.sha, parent.image, parent.link


def rank(key):
    return hashlib.sha256(("candidate-repair-20260914:"+key).encode()).hexdigest()


def open_rgb(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def auto_box(mask):
    h,w=mask.shape;size=min(512,h,w)
    def positions(n): return sorted(set([*range(0,n-size+1,64),n-size]))
    weighted=mask.copy().astype(np.uint8)
    border=max(1,round(min(h,w)*.03))
    weighted[:border]=0;weighted[-border:]=0;weighted[:,:border]=0;weighted[:,-border:]=0
    integral=cv2.integral(weighted)
    best=None
    for y in positions(h):
        for x in positions(w):
            count=integral[y+size,x+size]-integral[y,x+size]-integral[y+size,x]+integral[y,x]
            distance=(x+size/2-w/2)**2+(y+size/2-h/2)**2
            score=(int(count),-distance,-y,-x)
            if best is None or score>best[0]: best=(score,[x,y,x+size,y+size])
    return best[1]


def metrics(result, source, clean, truth, ignore, writeback):
    result=np.asarray(result,np.uint8);source=np.asarray(source,np.uint8)
    changed=np.any(result!=source,axis=2)
    output=dict(changed_pixels=int(changed.sum()),outside_writeback_changed_pixels=int((changed & ~writeback).sum()),
                mean_absolute_input_change=float(np.abs(result.astype(float)-source).mean()),
                new_near_white_pixels=int((np.all(result>=245,axis=2) & np.any(source<220,axis=2)).sum()))
    assert output['outside_writeback_changed_pixels']==0
    if clean is not None:
        clean=np.asarray(clean,np.uint8)
        diff=result.astype(np.float64)-clean
        initial=source.astype(np.float64)-clean
        valid=~ignore
        for name,region in [('damage',truth & valid),('normal',~truth & valid),('all',valid)]:
            count=int(region.sum())
            mse=float(np.mean(diff[region]**2)) if count else None
            initial_mse=float(np.mean(initial[region]**2)) if count else None
            output[name]=dict(pixels=count,mse=mse,input_mse=initial_mse,
                repair_gain=initial_mse-mse if count else None,
                mae=float(np.mean(np.abs(diff[region]))) if count else None,
                changed_pixels=int((changed & region).sum()))
    return output


def prepare():
    import psutil
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline
    if OUT.exists(): raise RuntimeError(f"Preserve existing experiment: {OUT}")
    pp=read(PREV / 'protocol.json');parent.verify(pp)
    assert read(PREV / 'audit.json')['status']=='passed'
    lookup={r['sample_id']:r for r in read(PREV / 'records.json')}
    real=sorted([r for r in pp['evaluation'] if r['kind']=='real'],key=lambda r:r['sample_id'])
    selected=list(real);used=set()
    # One line example per width/polarity, using distinct sources. No mask-score
    # or previous success based selection; no retrospective sample replacement.
    for width,polarity in [('thin','bright'),('thin','dark'),('thick','bright'),('thick','dark')]:
        pool=[r for r in pp['evaluation'] if r['kind']=='synthetic' and r['width_class']==width and r['polarity']==polarity and r['source_id'] not in used]
        row=min(pool,key=lambda r:rank(r['sample_id']));selected.append(row);used.add(row['source_id'])
    for style in ('light_abrasion','dark_emulsion_crack'):
        pool=sorted([r for r in pp['evaluation'] if r['kind']=='texture' and r['style']==style],key=lambda r:rank(r['sample_id']))
        for _ in range(2):
            row=next(r for r in pool if r['source_id'] not in used)
            selected.append(row);used.add(row['source_id'])
    assert len(selected)==15 and len(real)==7
    OUT.mkdir(parents=True);(OUT/'inputs').mkdir()
    samples=[];hashes={}
    controls={r['source_id']:r for r in pp['evaluation'] if r['kind']=='source_control'}
    for row in selected:
        sid=row['sample_id'];directory=OUT/'inputs'/sid;directory.mkdir()
        source=open_rgb(row['files']['input']['path'])
        link(row['files']['input']['path'],directory/'source.png')
        full_masks={m:image(PREV/lookup[sid]['outputs'][m]['mask_path'])>0 for m in MODES}
        for m in MODES:
            original=PREV/lookup[sid]['outputs'][m]['mask_path']
            assert sha(original)==lookup[sid]['outputs'][m]['mask_sha256']
            hashes[str(original)]=sha(original)
            assert not np.any(full_masks[m] & ~full_masks['baseline'])
        box=auto_box(full_masks['baseline']);crop=source.crop(box)
        crop.save(directory/'crop_input.png')
        working,fit=Pipeline._prepare_working_image(crop,1024)
        working.save(directory/'working_input.png')
        radius=math.ceil(4*max(source.size)/512)
        masks={}
        for m in MODES:
            mask=Image.fromarray(full_masks[m].astype(np.uint8)*255).crop(box)
            generation=Image.fromarray(full_masks[m].astype(np.uint8)*255).filter(ImageFilter.MaxFilter(radius*2+1)).crop(box)
            workmask=Pipeline._mask_to_working(generation,fit,working.size)
            mask.save(directory/f'{m}_writeback.png');workmask.save(directory/f'{m}_generation.png')
            mask_pixels=np.asarray(mask)>0
            original_truth=image(row['files']['truth']['path'])>0 if 'truth' in row['files'] else None
            # Operation-only latent check, not a restoration-quality score.
            gen=np.asarray(workmask)>0
            latent=cv2.resize(gen.astype(np.uint8),(working.width//8,working.height//8),interpolation=cv2.INTER_NEAREST)
            reconstructed=cv2.resize(latent,(working.width,working.height),interpolation=cv2.INTER_NEAREST)>0
            wm=np.asarray(Pipeline._mask_to_working(mask,fit,working.size))>0
            assert np.all(gen[wm])
            masks[m]=dict(writeback_path=str(directory/f'{m}_writeback.png'),generation_path=str(directory/f'{m}_generation.png'),
                          writeback_pixels=int(mask_pixels.sum()),latent_generation_pixels=int(latent.sum()),
                          writeback_covered_by_latent_fraction=float(reconstructed[wm].mean()) if wm.any() else None)
            overlay=Image.composite(Image.blend(crop,Image.new('RGB',crop.size,'#ef2341'),.55),crop,mask)
            overlay.save(directory/f'{m}_overlay.png')
        clean_path=None;truth_path=None;ignore_path=None
        if row['kind'] in ('synthetic','texture'):
            full_clean=open_rgb(row['files']['clean']['path'] if row['kind']=='texture' else controls[row['source_id']]['files']['input']['path'])
            assert full_clean.size==source.size
            truth=image(row['files']['truth']['path'])>0
            ignore=image(row['files']['ignore']['path'])>0 if 'ignore' in row['files'] else np.zeros_like(truth)
            assert np.array_equal(np.asarray(source)[~truth & ~ignore],np.asarray(full_clean)[~truth & ~ignore])
            full_clean.crop(box).save(directory/'clean_crop.png')
            Image.fromarray(truth.astype(np.uint8)*255).crop(box).save(directory/'truth_crop.png')
            Image.fromarray(ignore.astype(np.uint8)*255).crop(box).save(directory/'ignore_crop.png')
            clean_path=str(directory/'clean_crop.png');truth_path=str(directory/'truth_crop.png');ignore_path=str(directory/'ignore_crop.png')
        context=source.copy();ImageDraw.Draw(context).rectangle(box,outline='#ff3157',width=3);context.save(directory/'automatic_window.png')
        samples.append(dict(sample_id=sid,source_id=row['source_id'],kind=row['kind'],style=row.get('style'),
            polarity=row.get('polarity'),width_class=row.get('width_class'),source_path=str(directory/'source.png'),
            crop_input_path=str(directory/'crop_input.png'),working_input_path=str(directory/'working_input.png'),
            crop_box=box,source_size=list(source.size),working_size=list(working.size),fitted_size=list(fit),
            context_radius_original=radius,masks=masks,clean_path=clean_path,truth_path=truth_path,ignore_path=ignore_path))
    dependencies=[Path(__file__),Path(parent.__file__),ROOT/'src/photo_revival/two_stage_restoration.py',
                  PREV/'protocol.json',PREV/'selection.json',PREV/'records.json',PREV/'audit.json']
    # Hash only the local fp16 components actually loaded, plus configs/tokenizers.
    dependencies += list(BASE.rglob('*.fp16.safetensors'))+list(BASE.rglob('*.json'))+list(BASE.rglob('merges.txt'))
    hashes.update({str(p):sha(p) for p in dependencies})
    hashes.update({str(p):sha(p) for p in (OUT/'inputs').rglob('*') if p.is_file()})
    protocol=dict(experiment=OUT.name,samples=samples,modes=list(MODES),seeds=list(SEEDS),file_hashes=hashes,
        selection='All 7 previous real photos; 4 width/polarity line examples and 2 light/2 dark texture examples via seeded hash, distinct synthetic sources.',
        window='One square <=512px automatically selected from baseline candidates on common <=1024 input, stride64; omit outer3% from selection score, ties prefer image center then top-left. Same crop for all masks and seeds; no manual ROI.',
        repair=dict(base=str(BASE),lora=False,swinir=False,working_long_side=1024,steps=30,strength=.75,guidance=7.5,
                    prompt='restored old photo, repaired, clean, no scratches',effective_steps=22,
                    generation='Expand each full-image mask by ceil(4*max_image_side/512), then use the shared crop and working transform.',
                    writeback='Hard composite through that branch unexpanded mask only, then paste the one crop into input; all other pixels identical.',
                    noise='Reset CUDA Generator to the same seed before every branch; conditioning changes with the mask.',
                    skip='Empty writeback mask yields unchanged input, no diffusion call, recorded as a valid passthrough'),
        planned_results=90,maximum_diffusion_calls=90,stop_rule='Finish fixed cells; no post-result retuning or sample replacement. Stop on OOM/nonfinite/low RAM, no automatic failed-cell retry.',
        limits=dict(gpu_allocator_fraction=.9,start_available_ram_GiB=11,stop_available_ram_GiB=6,free_disk_GiB=5),
        preflight=dict(available_ram_GiB=psutil.virtual_memory().available/2**30,free_disk_GiB=shutil.disk_usage(OUT).free/2**30),
        metrics='Synthetic common-ROI error vs pre-injection image: all known damage pixels (including missed candidates), non-damage pixels separately. Input unchanged control. Zero-truth windows remain recorded. Real photos: operation checks and qualitative review only.',
        limitations=['This is a selected automatic local window, not full-photo restoration.', 'Development images already viewed; no independent real pixel labels.',
                     'Two seeds are a stability probe, not 90 independent photos.', 'Synthetic targets may already contain damage; normal means outside known injection.',
                     'Changing the mask changes diffusion conditioning; lower input change is not by itself better restoration.'])
    shutil.copyfile(__file__,OUT/'experiment_script_snapshot.py')
    write(OUT/'protocol.json',protocol);(OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'),encoding='ascii')
    write(OUT/'status.json',dict(status='prepared',completed=0,total=90))
    print('Prepared 15 automatic windows, 3 candidate masks, 2 seeds = 90 fixed results.',flush=True)
    print(protocol['preflight'],flush=True)


def verify():
    protocol=read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    for path,digest in protocol['file_hashes'].items():
        assert sha(path)==digest,f'Frozen dependency changed: {path}'
    return protocol


def run():
    import psutil
    import torch
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline
    p=verify();results=read(OUT/'records.json') if (OUT/'records.json').exists() else []
    for record in results:
        assert record['protocol_sha256']==sha(OUT/'protocol.json')
        if record['status']!='ok': raise RuntimeError('A failed cell is recorded. Inspect before any retry; no automatic rerun.')
        for key in ('raw','roi','final'):
            if record.get(key+'_path'): assert sha(record[key+'_path'])==record[key+'_sha256']
    done={(r['sample_id'],r['mode'],r['seed']) for r in results}
    pending=[(s,m,seed) for s in p['samples'] for seed in SEEDS for m in MODES if (s['sample_id'],m,seed) not in done]
    if not pending: print('All 90 cells recorded; no rerun.',flush=True);return
    if not torch.cuda.is_available(): raise RuntimeError('Local CUDA GPU required')
    if psutil.virtual_memory().available<11*2**30 or shutil.disk_usage(OUT).free<5*2**30:
        raise RuntimeError('Insufficient RAM/disk before model load; no model loaded')
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.9,0)
    torch.cuda.reset_peak_memory_stats()
    stop=threading.Event();process=psutil.Process()
    resource=dict(min_available_ram_GiB=psutil.virtual_memory().available/2**30,max_process_rss_GiB=0.,
                  device=torch.cuda.get_device_name(),torch_version=str(torch.__version__),downloads=False)
    def monitor():
        while not stop.is_set():
            resource['min_available_ram_GiB']=min(resource['min_available_ram_GiB'],psutil.virtual_memory().available/2**30)
            resource['max_process_rss_GiB']=max(resource['max_process_rss_GiB'],process.memory_info().rss/2**30)
            stop.wait(.5)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    pipeline=Pipeline(str(BASE),None,device='cuda')
    try:
        loaded=time.monotonic();pipeline.load_sdxl();pipe=pipeline.sdxl_pipe;pipe.set_progress_bar_config(disable=True)
        assert type(pipe.unet).__name__=='UNet2DConditionModel' and pipe.unet.config.in_channels==9
        resource['model_load_seconds']=time.monotonic()-loaded
        print(f"Local SDXL loaded in {resource['model_load_seconds']:.1f}s; {len(pending)} cells pending",flush=True)
        for s,mode,seed in pending:
            if psutil.virtual_memory().available<6*2**30 or shutil.disk_usage(OUT).free<5*2**30:
                raise RuntimeError('Stopped before next cell for RAM/disk headroom')
            sid=s['sample_id'];directory=OUT/'predictions'/sid/f'{mode}_seed{seed}'
            directory.mkdir(parents=True,exist_ok=True)
            if any(directory.iterdir()): raise RuntimeError(f'Unrecorded output exists, inspect before retry: {directory}')
            started=time.monotonic();torch.cuda.reset_peak_memory_stats()
            record=dict(sample_id=sid,source_id=s['source_id'],kind=s['kind'],mode=mode,seed=seed,
                        status='running',protocol_sha256=sha(OUT/'protocol.json'),crop_box=s['crop_box'])
            write(OUT/'status.json',dict(status='running',completed=len(results),total=90,current=dict(sample_id=sid,mode=mode,seed=seed)))
            try:
                source=open_rgb(s['source_path']);crop=open_rgb(s['crop_input_path']);work=open_rgb(s['working_input_path'])
                mask=Image.open(s['masks'][mode]['writeback_path']).convert('L')
                workmask=Image.open(s['masks'][mode]['generation_path']).convert('L')
                clean=open_rgb(s['clean_path']) if s['clean_path'] else None
                truth=image(s['truth_path'])>0 if s['truth_path'] else None
                ignore=image(s['ignore_path'])>0 if s['ignore_path'] else None
                writeback=np.asarray(mask)>0
                steps=[];decodes=[]
                if writeback.any():
                    assert s['masks'][mode]['latent_generation_pixels']>0
                    def callback(_pipe,index,timestep,values):
                        finite=bool(torch.isfinite(values['latents']).all())
                        steps.append(dict(index=index,timestep=float(timestep),finite=finite))
                        if not finite: raise FloatingPointError('Non-finite denoising latent')
                        if psutil.virtual_memory().available<6*2**30: raise RuntimeError('RAM floor reached during inference')
                        return {}
                    def decode_hook(_module,_args,output):
                        finite=bool(torch.isfinite(output).all())
                        decodes.append(dict(shape=list(output.shape),finite=finite))
                        if not finite: raise FloatingPointError('Non-finite VAE decode')
                    generator=torch.Generator('cuda').manual_seed(seed)
                    record['initial_rng_sha256']=hashlib.sha256(generator.get_state().cpu().numpy().tobytes()).hexdigest()
                    hook=pipe.vae.decoder.register_forward_hook(decode_hook)
                    try:
                        raw=pipe(image=work,mask_image=workmask,prompt=p['repair']['prompt'],strength=.75,
                            guidance_scale=7.5,num_inference_steps=30,generator=generator,width=work.width,height=work.height,
                            callback_on_step_end=callback).images[0].convert('RGB')
                    finally:
                        hook.remove();pipe.maybe_free_model_hooks();torch.cuda.empty_cache()
                    assert len(steps)==22==pipe.num_timesteps and decodes
                    assert raw.size==work.size
                    projected=raw.crop((0,0,*s['fitted_size'])).resize(crop.size,Image.Resampling.LANCZOS)
                    roi=Image.composite(projected,crop,mask)
                    raw.save(directory/'raw.png');record.update(raw_path=str(directory/'raw.png'),raw_sha256=sha(directory/'raw.png'),passthrough=False)
                else:
                    roi=crop.copy();record.update(raw_path=None,passthrough=True,passthrough_reason='empty automatic filtered mask')
                final=source.copy();final.paste(roi,s['crop_box'][:2])
                full_mask=Image.new('L',source.size);full_mask.paste(mask,s['crop_box'][:2])
                outside=np.asarray(full_mask)==0
                assert np.array_equal(np.asarray(final)[outside],np.asarray(source)[outside])
                stats=metrics(roi,crop,clean,truth,ignore,writeback)
                control=metrics(crop,crop,clean,truth,ignore,np.zeros_like(writeback))
                for key,im in [('roi',roi),('final',final)]:
                    path=directory/f'{key}.png';im.save(path);record[key+'_path']=str(path);record[key+'_sha256']=sha(path)
                record.update(status='ok',scores=stats,input_control_scores=control,effective_steps=len(steps),
                    denoising_steps=steps,decode_tiles=decodes,outside_writeback_identical=True,
                    elapsed_seconds=time.monotonic()-started,peak_cuda_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                    peak_cuda_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                    available_ram_GiB=psutil.virtual_memory().available/2**30)
                del source,crop,work,workmask,mask,clean,truth,ignore,roi,final,full_mask,outside
                if not record['passthrough']: del raw,projected,generator
                gc.collect()
            except Exception as exc:
                record.update(status='failed',error_type=type(exc).__name__,error=str(exc),elapsed_seconds=time.monotonic()-started)
                results.append(record);write(OUT/'records.json',results)
                write(OUT/'status.json',dict(status='stopped',completed=sum(r['status']=='ok' for r in results),total=90,error=record))
                raise
            results.append(record);write(OUT/'records.json',results)
            write(OUT/'status.json',dict(status='running',completed=len(results),total=90))
            print(f"[{len(results)}/90] {sid} {mode} seed{seed}: {record['elapsed_seconds']:.1f}s, GPU {record['peak_cuda_allocated_GiB']:.2f} GiB",flush=True)
        assert len(results)==90
        write(OUT/'status.json',dict(status='complete',completed=90,total=90,diffusion_calls=sum(not r['passthrough'] for r in results)))
    finally:
        pipeline.cleanup();stop.set();thread.join(timeout=2)
        resource['recorded_cells']=len(results);resource['successful_cells']=sum(r['status']=='ok' for r in results)
        write(OUT/'resources.json',resource)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('prepare','run'))
    args=parser.parse_args();{'prepare':prepare,'run':run}[args.action]()
