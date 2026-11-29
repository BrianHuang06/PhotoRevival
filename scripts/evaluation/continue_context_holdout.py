"""Documented memory-only continuation: cache prompt, release text encoders.

Original protocol/scripts and completed cells remain unchanged. A saved original
raw SDXL result must match pixel-for-pixel before any pending cell is run.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
from pathlib import Path
import shutil
import threading
import time
import numpy as np
from PIL import Image
import restore_context_holdout as exp
OUT=exp.OUT

def run():
    import psutil
    import torch
    import diffusers.pipelines.pipeline_utils as pipe_utils
    import diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl_inpaint as inpaint_module
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline
    p=exp.verify();rows=exp.read(OUT/'records.json');total=p['planned_results'];initial_count=len(rows)
    assert initial_count==21 and all(r['status']=='ok' for r in rows),'Only the inspected 21-cell resource stop is covered'
    assert not (OUT/'continuation.json').exists(),'Inspect existing continuation before any retry'
    for r in rows:
        for k in ('raw','roi','final'):
            if r.get(k+'_path'):assert exp.sha(r[k+'_path'])==r[k+'_sha256']
    assert psutil.virtual_memory().available>=11*2**30 and shutil.disk_usage(OUT).free>=5*2**30
    initial_resources=exp.read(OUT/'resources.json');shutil.copyfile(OUT/'resources.json',OUT/'resources_initial.json')
    amendment=dict(reason='Original run stopped before cell22 as free RAM fell below frozen6GiB floor. No failed inference cell. GPU was released.',
        original_protocol_sha256=exp.sha(OUT/'protocol.json'),initial_records_sha256=exp.sha(OUT/'records.json'),initial_completed=21,
        change='Encode identical positive/negative prompt once under inference_mode, detach CPU embeddings, remove offload hooks, release both text encoders/tokenizers, re-enable model CPU offload for remaining modules.',
        unchanged='Detector, masks, windows, image transforms, SDXL denoiser/VAE, scheduler, prompt, strength, guidance, timesteps, seeds, writeback,6GiB RAM floor.',
        required_validation='First original raw result (000199, raw, seed42) must match exactly before continuing. One extra verification inference.',
        files={str(f):exp.sha(f) for f in [Path(__file__),Path(pipe_utils.__file__),Path(inpaint_module.__file__),OUT/'resources_initial.json']})
    exp.write(OUT/'continuation.json',amendment);(OUT/'continuation.sha256').write_text(exp.sha(OUT/'continuation.json'),encoding='ascii')
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.9,0)
    stop=threading.Event();process=psutil.Process();resource=dict(min_available_ram_GiB=psutil.virtual_memory().available/2**30,max_process_rss_GiB=0.,device=torch.cuda.get_device_name(),downloads=False)
    def monitor():
        while not stop.is_set():
            resource['min_available_ram_GiB']=min(resource['min_available_ram_GiB'],psutil.virtual_memory().available/2**30)
            resource['max_process_rss_GiB']=max(resource['max_process_rss_GiB'],process.memory_info().rss/2**30);stop.wait(.5)
    thread=threading.Thread(target=monitor,daemon=True);thread.start();pipeline=Pipeline(str(exp.BASE),None,device='cuda')
    try:
        started=time.monotonic();pipeline.load_sdxl();pipe=pipeline.sdxl_pipe;pipe.set_progress_bar_config(disable=True)
        with torch.inference_mode():
            tensors=pipe.encode_prompt(prompt=p['repair']['prompt'],device=torch.device('cuda'),num_images_per_prompt=1,do_classifier_free_guidance=True)
            cached={k:v.detach().cpu().clone() for k,v in zip(('prompt_embeds','negative_prompt_embeds','pooled_prompt_embeds','negative_pooled_prompt_embeds'),tensors)}
        del tensors
        pipe.remove_all_hooks();pipe.text_encoder=None;pipe.text_encoder_2=None;pipe.tokenizer=None;pipe.tokenizer_2=None
        gc.collect();torch.cuda.empty_cache();pipe.enable_model_cpu_offload()
        assert not any('text_encoder' in k for k,v in pipe.components.items() if v is not None)
        torch.save(cached,OUT/'cached_prompt.pt')
        resource.update(model_and_prompt_seconds=time.monotonic()-started,available_ram_after_text_release_GiB=psutil.virtual_memory().available/2**30,
            prompt_cache_bytes=(OUT/'cached_prompt.pt').stat().st_size,prompt_cache_sha256=exp.sha(OUT/'cached_prompt.pt'))
        print('Cached prompt and released text encoders; RAM free '+str(resource['available_ram_after_text_release_GiB'])+' GiB',flush=True)
        def infer(s,mode,seed):
            if psutil.virtual_memory().available<6*2**30 or shutil.disk_usage(OUT).free<5*2**30:raise RuntimeError('RAM/disk floor before inference')
            work=exp.open_rgb(s['working_input_path']);mask=Image.open(s['masks'][mode]['generation_path']).convert('L');steps=[];decodes=[]
            generator=torch.Generator('cuda').manual_seed(seed);rng=hashlib.sha256(generator.get_state().cpu().numpy().tobytes()).hexdigest()
            def callback(_pipe,index,timestep,values):
                finite=bool(torch.isfinite(values['latents']).all());steps.append(dict(index=index,timestep=float(timestep),finite=finite))
                if not finite:raise FloatingPointError('Non-finite denoising latent')
                if psutil.virtual_memory().available<6*2**30:raise RuntimeError('RAM floor during inference')
                return {}
            def decode_hook(_module,_args,output):
                finite=bool(torch.isfinite(output).all());decodes.append(dict(shape=list(output.shape),finite=finite))
                if not finite:raise FloatingPointError('Non-finite VAE decode')
            hook=pipe.vae.decoder.register_forward_hook(decode_hook)
            try:
                raw=pipe(image=work,mask_image=mask,**cached,strength=p['repair']['strength'],guidance_scale=p['repair']['guidance'],num_inference_steps=p['repair']['steps'],generator=generator,width=work.width,height=work.height,callback_on_step_end=callback).images[0].convert('RGB')
            finally:hook.remove();pipe.maybe_free_model_hooks();torch.cuda.empty_cache()
            assert len(steps)==22==pipe.num_timesteps and decodes and raw.size==work.size
            return raw,steps,decodes,rng
        reference=rows[0];sample=next(s for s in p['samples'] if s['sample_id']==reference['sample_id']);started=time.monotonic()
        raw,steps,decodes,rng=infer(sample,reference['mode'],reference['seed']);raw.save(OUT/'prompt_cache_verification.png')
        expected=np.asarray(exp.open_rgb(reference['raw_path']));actual=np.asarray(raw);identical=np.array_equal(expected,actual)
        validation=dict(status='passed' if identical else 'failed',reference=reference,raw_pixels_identical=bool(identical),raw_file_sha256=exp.sha(OUT/'prompt_cache_verification.png'),
            max_pixel_difference=int(np.abs(actual.astype(int)-expected.astype(int)).max()),initial_rng_identical=rng==reference['initial_rng_sha256'],
            elapsed_seconds=time.monotonic()-started,finite_latents_and_decodes=all(v['finite'] for v in steps+decodes),cached_prompt_sha256=exp.sha(OUT/'cached_prompt.pt'))
        exp.write(OUT/'prompt_cache_verification.json',validation);assert identical and validation['initial_rng_identical'],'Cached-prompt result must match original exactly'
        del raw,expected,actual;gc.collect();print('Cached-prompt verification is pixel-identical; continuing remaining51 cells.',flush=True)
        done={(r['sample_id'],r['mode'],r['seed']) for r in rows}
        pending=[(s,m,seed) for s in p['samples'] for seed in exp.SEEDS for m in exp.MODES if (s['sample_id'],m,seed) not in done]
        for s,mode,seed in pending:
            d=OUT/'predictions'/s['sample_id']/f'{mode}_seed{seed}';d.mkdir(parents=True,exist_ok=True);assert not any(d.iterdir()),str(d)
            record=dict(sample_id=s['sample_id'],source_id=s['source_id'],kind=s['kind'],mode=mode,seed=seed,status='running',protocol_sha256=exp.sha(OUT/'protocol.json'),
                continuation_sha256=exp.sha(OUT/'continuation.json'),crop_box=s['crop_box']);started=time.monotonic();torch.cuda.reset_peak_memory_stats()
            exp.write(OUT/'status.json',dict(status='running',completed=len(rows),total=total,current=dict(sample_id=s['sample_id'],mode=mode,seed=seed),memory_optimization='verified_cached_prompt'))
            try:
                source=exp.open_rgb(s['source_path']);crop=exp.open_rgb(s['crop_input_path']);mask=Image.open(s['masks'][mode]['writeback_path']).convert('L');wb=np.asarray(mask)>0
                clean=exp.open_rgb(s['clean_path']) if s['clean_path'] else None;truth=exp.image(s['truth_path'])>0 if s['truth_path'] else None;ignore=exp.image(s['ignore_path'])>0 if s['ignore_path'] else None
                if wb.any():
                    raw,steps,decodes,rng=infer(s,mode,seed);projected=raw.crop((0,0,*s['fitted_size'])).resize(crop.size,Image.Resampling.LANCZOS);roi=Image.composite(projected,crop,mask);raw.save(d/'raw.png')
                    record.update(raw_path=str(d/'raw.png'),raw_sha256=exp.sha(d/'raw.png'),passthrough=False,initial_rng_sha256=rng);del raw,projected
                else:roi=crop.copy();steps=[];decodes=[];record.update(raw_path=None,passthrough=True)
                final=source.copy();final.paste(roi,s['crop_box'][:2]);fullmask=Image.new('L',source.size);fullmask.paste(mask,s['crop_box'][:2]);outside=np.asarray(fullmask)==0
                np.testing.assert_array_equal(np.asarray(final)[outside],np.asarray(source)[outside])
                for k,im in [('roi',roi),('final',final)]:im.save(d/f'{k}.png');record[k+'_path']=str(d/f'{k}.png');record[k+'_sha256']=exp.sha(d/f'{k}.png')
                record.update(status='ok',scores=exp.metrics(roi,crop,clean,truth,ignore,wb),input_control_scores=exp.metrics(crop,crop,clean,truth,ignore,np.zeros_like(wb)),
                    effective_steps=len(steps),denoising_steps=steps,decode_tiles=decodes,outside_writeback_identical=True,elapsed_seconds=time.monotonic()-started,
                    peak_cuda_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_cuda_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,available_ram_GiB=psutil.virtual_memory().available/2**30)
                del source,crop,mask,clean,truth,ignore,roi,final,fullmask,outside;gc.collect()
            except Exception as e:
                record.update(status='failed',error_type=type(e).__name__,error=str(e),elapsed_seconds=time.monotonic()-started);rows.append(record);exp.write(OUT/'records.json',rows)
                exp.write(OUT/'status.json',dict(status='stopped',completed=sum(r['status']=='ok' for r in rows),total=total,error=record));raise
            rows.append(record);exp.write(OUT/'records.json',rows);exp.write(OUT/'status.json',dict(status='running',completed=len(rows),total=total,memory_optimization='verified_cached_prompt'))
            print(f'[{len(rows)}/{total}] {s["sample_id"]} {mode} seed{seed}: {record["elapsed_seconds"]:.1f}s; RAM free {record["available_ram_GiB"]:.2f} GiB',flush=True)
        exp.write(OUT/'status.json',dict(status='complete',completed=total,total=total,diffusion_calls=sum(not r['passthrough'] for r in rows),extra_verification_calls=1))
    finally:
        pipeline.cleanup();stop.set();thread.join(timeout=2);resource.update(new_successful_cells=sum(r['status']=='ok' for r in rows)-initial_count,successful_cells=sum(r['status']=='ok' for r in rows))
        exp.write(OUT/'resources_continuation.json',resource)
        combined=dict(initial_resources);combined.update(recorded_cells=len(rows),successful_cells=sum(r['status']=='ok' for r in rows),
            min_available_ram_GiB=min(initial_resources['min_available_ram_GiB'],resource['min_available_ram_GiB']),max_process_rss_GiB=max(initial_resources['max_process_rss_GiB'],resource['max_process_rss_GiB']),
            continuation=resource,initial_resource_stop=True,extra_verification_calls=1)
        exp.write(OUT/'resources.json',combined)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('run',));globals()[p.parse_args().action]()
