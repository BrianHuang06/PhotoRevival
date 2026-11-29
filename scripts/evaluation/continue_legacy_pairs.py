"""Resume the inspected four-result RAM stop without loading text encoders.

The cached prompt was compared tensor-for-tensor in the original run. First
reproduce its first raw image exactly; keep all original results immutable.
"""
import gc
import hashlib
from pathlib import Path
import shutil
import threading
import time
import numpy as np
from PIL import Image
import psutil
import restore_legacy_pairs as exp

OUT = exp.OUT


def main():
    import torch
    from diffusers import StableDiffusionXLInpaintPipeline, UNet2DConditionModel
    p = exp.verify()
    rows = exp.read(OUT / 'records.json')
    assert len(rows) == 4 and exp.read(OUT / 'status.json')['status'] == 'stopped'
    assert not (OUT / 'continuation.json').exists()
    assert psutil.virtual_memory().available >= 11 * 2**30
    for row in rows:
        for name in ('raw', 'roi', 'final'):
            assert exp.sha(row[name + '_path']) == row[name + '_sha256']
    for name in ('records', 'resources', 'status'):
        shutil.copyfile(OUT / (name + '.json'), OUT / (name + '_initial.json'))
    amendment = dict(protocol_sha256=exp.sha(OUT / 'protocol.json'),
        script_sha256=exp.sha(Path(__file__)), original_records_sha256=exp.sha(OUT / 'records_initial.json'),
        change='Load UNet first and construct the identical pipeline with text encoders/tokenizers=None; use verified cached prompt tensors. All inference parameters, masks, thresholds and samples unchanged.',
        reason='Stopped after four successful conditions at available RAM floor 6 GiB.',
        prompt_sha256=exp.sha(p['prompt_reference']), first_raw_exact_equivalence_required=True)
    exp.write(OUT / 'continuation.json', amendment)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.9, 0)
    stop = threading.Event()
    process = psutil.Process()
    resource = dict(max_process_rss_GiB=0., min_available_ram_GiB=psutil.virtual_memory().available/2**30,
                    downloads=False, device=torch.cuda.get_device_name())
    def monitor():
        while not stop.is_set():
            resource['max_process_rss_GiB'] = max(resource['max_process_rss_GiB'], process.memory_info().rss/2**30)
            resource['min_available_ram_GiB'] = min(resource['min_available_ram_GiB'], psutil.virtual_memory().available/2**30)
            stop.wait(.5)
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    pipe = None
    cache = {r['generation_key']: r for r in rows}
    try:
        unet = UNet2DConditionModel.from_pretrained(str(exp.BASE/'unet'), torch_dtype=torch.float16,
            variant='fp16', local_files_only=True, low_cpu_mem_usage=True, use_safetensors=True)
        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(str(exp.BASE), unet=unet,
            text_encoder=None, text_encoder_2=None, tokenizer=None, tokenizer_2=None,
            torch_dtype=torch.float16, variant='fp16', local_files_only=True,
            low_cpu_mem_usage=True, use_safetensors=True)
        del unet
        pipe.enable_model_cpu_offload()
        pipe.enable_vae_tiling()
        pipe.enable_vae_slicing()
        pipe.set_progress_bar_config(disable=True)
        cached = torch.load(p['prompt_reference'], map_location='cpu', weights_only=True)
        def generate(sample, mode, seed):
            steps, decodes = [], []
            def callback(_pipe, index, timestep, values):
                finite = bool(torch.isfinite(values['latents']).all())
                steps.append(dict(index=index, timestep=float(timestep), finite=finite))
                assert finite, 'Nonfinite latent'
                assert psutil.virtual_memory().available >= 6*2**30, 'RAM floor during inference'
                return {}
            def decode_hook(_module, _args, output):
                finite = bool(torch.isfinite(output).all())
                decodes.append(dict(shape=list(output.shape), finite=finite))
                assert finite, 'Nonfinite decode'
            work = exp.open_rgb(sample['working_input_path'])
            gen = Image.open(sample['masks'][mode]['generation_path']).convert('L')
            hook = pipe.vae.decoder.register_forward_hook(decode_hook)
            try:
                raw = pipe(image=work, mask_image=gen, **cached, strength=.75, guidance_scale=7.5,
                    num_inference_steps=30, generator=torch.Generator('cuda').manual_seed(seed),
                    width=work.width, height=work.height, callback_on_step_end=callback).images[0].convert('RGB')
            finally:
                hook.remove()
                pipe.maybe_free_model_hooks()
                torch.cuda.empty_cache()
            assert len(steps) == 22 and decodes and raw.size == work.size
            return raw, steps, decodes
        first = rows[0]
        raw, steps, decodes = generate(p['samples'][0], first['mode'], first['seed'])
        assert np.array_equal(np.asarray(raw), np.asarray(exp.open_rgb(first['raw_path']))), 'Loader change altered raw pixels'
        exp.write(OUT/'continuation_equivalence.json', dict(status='passed', sample_id=first['sample_id'],
            mode=first['mode'], seed=first['seed'], raw_pixels_exactly_equal=True,
            original_raw_sha256=first['raw_sha256'], denoising_steps=steps, decode_tiles=decodes))
        del raw
        gc.collect()
        print('Cached-only loader reproduces original raw pixels exactly; free RAM %.2f GiB' % (psutil.virtual_memory().available/2**30), flush=True)
        done = {(r['sample_id'], r['mode'], r['seed']) for r in rows}
        for sample in p['samples']:
            for seed in exp.SEEDS:
                for mode in exp.MODES:
                    sid = sample['sample_id']
                    if (sid, mode, seed) in done:
                        continue
                    assert psutil.virtual_memory().available >= 6*2**30 and shutil.disk_usage(OUT).free >= 4*2**30
                    d = OUT/'predictions'/sid/f'{mode}_seed{seed}'
                    d.mkdir(parents=True)
                    exp.write(OUT/'status.json', dict(status='running', completed=len(rows), total=48,
                        current=dict(sample_id=sid, mode=mode, seed=seed), loader='verified_cached_prompt_only'))
                    started = time.monotonic()
                    torch.cuda.reset_peak_memory_stats()
                    source, target = exp.open_rgb(sample['source_path']), exp.open_rgb(sample['clean_full_path'])
                    crop, clean = exp.open_rgb(sample['crop_input_path']), exp.open_rgb(sample['clean_path'])
                    mask = Image.open(sample['masks'][mode]['writeback_path']).convert('L')
                    wb = np.asarray(mask)>0
                    key = exp.sha(sample['working_input_path'])+exp.sha(sample['masks'][mode]['generation_path'])+str(seed)
                    row = dict(sample_id=sid, split=sample['split'], mode=mode, seed=seed,
                        protocol_sha256=exp.sha(OUT/'protocol.json'), continuation_sha256=exp.sha(OUT/'continuation.json'),
                        initial_rng_sha256=hashlib.sha256(torch.Generator('cuda').manual_seed(seed).get_state().cpu().numpy().tobytes()).hexdigest(),
                        generation_key=key, reused_from=None, passthrough=not wb.any())
                    steps, decodes = [], []
                    if wb.any():
                        if key in cache:
                            ref = cache[key]
                            raw = exp.open_rgb(ref['raw_path'])
                            steps, decodes = ref['denoising_steps'], ref['decode_tiles']
                            row['reused_from'] = {k:ref[k] for k in ('sample_id', 'mode', 'seed')}
                            exp.link(ref['raw_path'], d/'raw.png')
                        else:
                            raw, steps, decodes = generate(sample, mode, seed)
                            raw.save(d/'raw.png')
                        projected = raw.crop((0,0,*sample['fitted_size'])).resize(crop.size, Image.Resampling.LANCZOS)
                        roi = Image.composite(projected, crop, mask)
                        row.update(raw_path=str(d/'raw.png'), raw_sha256=exp.sha(d/'raw.png'))
                        del raw, projected
                    else:
                        roi = crop.copy()
                        row.update(raw_path=None, raw_sha256=None)
                    final = source.copy()
                    final.paste(roi, sample['crop_box'][:2])
                    fullmask = Image.new('L', source.size)
                    fullmask.paste(mask, sample['crop_box'][:2])
                    for name, im in [('roi', roi), ('final', final)]:
                        im.save(d/f'{name}.png')
                        row[name+'_path'], row[name+'_sha256'] = str(d/f'{name}.png'), exp.sha(d/f'{name}.png')
                    row.update(status='ok', roi_scores=exp.metric(roi,crop,clean,wb),
                        full_scores=exp.metric(final,source,target,np.asarray(fullmask)>0),
                        roi_input_scores=exp.metric(crop,crop,clean,np.zeros_like(wb)),
                        full_input_scores=exp.metric(source,source,target,np.zeros_like(np.asarray(fullmask),bool)),
                        denoising_steps=steps, decode_tiles=decodes, elapsed_seconds=time.monotonic()-started,
                        peak_cuda_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                        peak_cuda_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                        available_ram_GiB=psutil.virtual_memory().available/2**30)
                    rows.append(row)
                    if wb.any() and key not in cache:
                        cache[key] = row
                    exp.write(OUT/'records.json', rows)
                    print('[%d/48] %s %s seed%d: %.1fs MSE %.2f vs input %.2f; RAM %.2f GiB' %
                        (len(rows),sid,mode,seed,row['elapsed_seconds'],row['full_scores']['mse'],row['full_input_scores']['mse'],row['available_ram_GiB']), flush=True)
                    del source,target,crop,clean,mask,wb,roi,final,fullmask
                    gc.collect()
        exp.write(OUT/'status.json', dict(status='complete', completed=48, total=48,
            diffusion_calls=len(cache), reused_conditions=sum(r['reused_from'] is not None for r in rows), extra_equivalence_calls=1))
    except Exception as error:
        exp.write(OUT/'status.json', dict(status='stopped', completed=len(rows), total=48, error=repr(error)))
        raise
    finally:
        if pipe is not None:
            pipe.remove_all_hooks()
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        stop.set()
        thread.join(timeout=2)
        resource.update(new_conditions=len(rows)-4, successful_conditions=len(rows))
        exp.write(OUT/'resources_continuation.json', resource)


if __name__ == '__main__':
    main()
