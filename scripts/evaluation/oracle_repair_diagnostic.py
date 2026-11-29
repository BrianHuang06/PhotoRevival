"""Frozen 2x2 diagnostic on eight existing controlled synthetic development pairs.

No detector tuning, new data, download, training, or manual masks. Reuse the
validated automatic SDXL cells; compare the synthetic truth mask and Telea.
"""
from __future__ import annotations
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import threading
import time
import cv2
import numpy as np
from PIL import Image, ImageFilter
import psutil

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / 'artifacts/evaluations/context_holdout_repair_20260915'
OUT = ROOT / 'artifacts/evaluations/oracle_repair_diagnostic_20260917'
REFERENCE_HASH = 'a55cabe244f12e7f01ccdd3f552d204fdd493ee69bfc71f8956d2b71f354b32a'
SEEDS = (42, 123)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def rgb(path):
    with Image.open(path) as im:
        return im.convert('RGB')


def mask(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert('L'))
    assert set(np.unique(a)).issubset({0, 255}), str(path)
    return a > 0


def scores(result, source, clean, truth, ignore, wb):
    a, b, c = (np.asarray(x, np.uint8) for x in (result, source, clean))
    changed = np.any(a != b, axis=2)
    assert not np.any(changed & ~wb), 'Change outside writeback'
    error, initial = a.astype(float) - c, b.astype(float) - c
    out = dict(changed_pixels=int(changed.sum()), outside_writeback_changed_pixels=0,
        mean_absolute_input_change=float(np.abs(a.astype(float)-b).mean()),
        new_near_white_pixels=int((np.all(a >= 245, axis=2) & np.any(b < 220, axis=2)).sum()))
    for name, region in [('damage', truth & ~ignore), ('normal', ~truth & ~ignore), ('all', ~ignore)]:
        n = int(region.sum())
        mse = float(np.mean(error[region]**2)) if n else None
        before = float(np.mean(initial[region]**2)) if n else None
        out[name] = dict(pixels=n, mse=mse, input_mse=before,
            repair_gain=before-mse if n else None,
            mae=float(np.abs(error[region]).mean()) if n else None,
            changed_pixels=int((changed & region).sum()))
    return out


def project(raw, sample, branch):
    crop = rgb(sample['crop_input_path'])
    projected = raw.crop((0, 0, *sample['fitted_size'])).resize(crop.size, Image.Resampling.LANCZOS)
    with Image.open(sample['masks'][branch]['writeback_path']) as m:
        return Image.composite(projected, crop, m.convert('L'))


def evaluate(result, sample, branch):
    return scores(result, rgb(sample['crop_input_path']), rgb(sample['clean_path']),
        mask(sample['truth_path']), mask(sample['ignore_path']), mask(sample['masks'][branch]['writeback_path']))


def prepare():
    assert not (OUT/'protocol.json').exists(), 'Already frozen; use run/report, never prepare again'
    assert sha(REF/'protocol.json') == REFERENCE_HASH
    p = read(REF/'protocol.json')
    assert read(REF/'status.json')['status'] == 'complete'
    assert read(REF/'audit.json')['status'] == 'passed'
    print('Verifying immutable prior input, detector and model hashes...', flush=True)
    for f, h in p['file_hashes'].items():
        assert sha(f) == h, f'Changed reference dependency: {f}'
    refs = read(REF/'records.json')
    samples = [s for s in p['samples'] if s['kind'] != 'real']
    assert len(samples) == len({s['source_id'] for s in samples}) == 8
    assert sum(s['kind'] == 'synthetic' for s in samples) == 4
    OUT.mkdir(exist_ok=True)
    prompt = REF/'cached_prompt.pt'
    eq = read(REF/'prompt_cache_verification.json')
    assert eq['raw_pixels_identical'] and eq['initial_rng_identical']
    assert sha(prompt) == eq['cached_prompt_sha256']
    packed, reused, diagnostics = [], [], []
    for old in samples:
        s = {k:v for k,v in old.items() if k not in ('source_record', 'masks')}
        d = OUT/'inputs'/s['sample_id']
        d.mkdir(parents=True, exist_ok=False)
        crop, source = rgb(s['crop_input_path']), rgb(s['source_path'])
        clean = rgb(s['clean_path'])
        t, ig = mask(s['truth_path']), mask(s['ignore_path'])
        assert crop.size == source.size == (512,512) and s['crop_box'] == [0,0,512,512]
        assert s['working_size'] == s['fitted_size'] == [1024,1024]
        np.testing.assert_array_equal(np.asarray(crop), np.asarray(source))
        np.testing.assert_array_equal(np.asarray(crop)[~t & ~ig], np.asarray(clean)[~t & ~ig])
        np.testing.assert_array_equal(np.asarray(crop.resize((1024,1024), Image.Resampling.LANCZOS)),
                                      np.asarray(rgb(s['working_input_path'])))
        s['masks'] = {'auto': old['masks']['context_safe'].copy()}
        truth_im = Image.fromarray(t.astype(np.uint8)*255)
        gen = truth_im.filter(ImageFilter.MaxFilter(2*s['context_radius_original']+1)).resize((1024,1024), Image.Resampling.NEAREST)
        truth_im.save(d/'oracle_writeback.png')
        gen.save(d/'oracle_generation.png')
        s['masks']['oracle'] = dict(writeback_path=str(d/'oracle_writeback.png'), generation_path=str(d/'oracle_generation.png'))
        auto = mask(s['masks']['auto']['writeback_path'])
        expected = Image.fromarray(auto.astype(np.uint8)*255).filter(ImageFilter.MaxFilter(2*s['context_radius_original']+1)).resize((1024,1024), Image.Resampling.NEAREST)
        np.testing.assert_array_equal(np.asarray(expected)>0, mask(s['masks']['auto']['generation_path']))
        for branch in ('auto','oracle'):
            wb = mask(s['masks'][branch]['writeback_path'])
            generation = mask(s['masks'][branch]['generation_path'])
            workwb = cv2.resize(wb.astype(np.uint8), (1024,1024), interpolation=cv2.INTER_NEAREST)>0
            latent = cv2.resize(generation.astype(np.uint8),(128,128),interpolation=cv2.INTER_NEAREST)
            latent_up = cv2.resize(latent,(1024,1024),interpolation=cv2.INTER_NEAREST)>0
            assert np.all(generation[workwb]) and np.all(latent_up[workwb])
            diagnostic = dict(sample_id=s['sample_id'], kind=s['kind'], mask=branch,
                truth_pixels=int((t & ~ig).sum()), covered_truth_pixels=int((wb & t & ~ig).sum()),
                missed_truth_pixels=int((~wb & t & ~ig).sum()), normal_mask_pixels=int((wb & ~t & ~ig).sum()),
                normal_pixels=int((~t & ~ig).sum()), ignored_pixels=int(ig.sum()))
            diagnostics.append(diagnostic)
        for seed in SEEDS:
            r, = [r for r in refs if r['sample_id']==s['sample_id'] and r['mode']=='context_safe' and r['seed']==seed]
            assert r['status']=='ok' and r['protocol_sha256']==REFERENCE_HASH
            assert len(r['denoising_steps'])==22 and all(v['finite'] for v in r['denoising_steps']+r['decode_tiles'])
            for name in ('raw','roi','final'):
                assert sha(r[name+'_path'])==r[name+'_sha256']
            np.testing.assert_array_equal(np.asarray(project(rgb(r['raw_path']),s,'auto')),np.asarray(rgb(r['roi_path'])))
            assert evaluate(rgb(r['roi_path']),s,'auto')==r['scores']
            reused.append(dict(sample_id=s['sample_id'], source_id=s['source_id'], kind=s['kind'],
                method='sdxl', mask='auto', seed=seed, status='ok', reused=True,
                reference_record=dict(path=str(REF/'records.json'), mode='context_safe',seed=seed),
                **{k:r[k] for k in ('raw_path','raw_sha256','roi_path','roi_sha256','scores','initial_rng_sha256',
                                    'denoising_steps','decode_tiles')}, new_elapsed_seconds=0))
        packed.append(s)
    dependencies = {str(f):sha(f) for f in [Path(__file__), REF/'protocol.json', REF/'records.json', REF/'audit.json',
        REF/'prompt_cache_verification.json', prompt]}
    dependencies.update(p['file_hashes'])
    dependencies.update({str(f):sha(f) for f in (OUT/'inputs').rglob('*.png')})
    protocol = dict(experiment=OUT.name, samples=packed, reference_protocol_sha256=REFERENCE_HASH,
        repair=p['repair'], prompt_reference=str(prompt), seeds=list(SEEDS), planned_results=48,
        reused_sdxl_results=16, new_sdxl_results=16, new_telea_results=16,
        automatic_detector=p['detector'], file_hashes=dependencies,
        factors=dict(mask=['auto','oracle'], repair=['sdxl','telea']),
        telea=dict(working_size=1024, radius=6, radius_equivalent_original_pixels=3,
                   generation_mask='identical dilated working mask as SDXL; undilated hard writeback'),
        oracle='Saved synthetic truth core, NOT image-difference-derived or assistant marked. Existing ignore band remains excluded from all scores. Not a deployable detector.',
        design='Same eight previously observed development backgrounds, clean reference, damaged input, working image, generation dilation, crop and hard writeback. Reuse validated automatic SDXL cells. Telea deterministic: once per mask, never count twice as independent seeds.',
        selection='All four line and four texture samples of prior protocol; no output-based selection.',
        decision_rules=[
            'Primary unit is source: average two SDXL seeds first; report damage, normal and all-window error with no-repair control, source win counts and both degradation groups.',
            'Diagnostic lead requires >=10% median source relative all-window MSE reduction and >=6/8 source wins; disclose if either four-source family regresses. This is an engineering branch criterion, not significance.',
            'If oracle mask materially improves both repair methods, prioritize detector/normal-structure discrimination. If Telea beats SDXL even with oracle mask, prioritize repair routing and test scale dependence on CPU before more diffusion or LoRA.',
            'If both oracle methods fail, inspect injected masks, alignment and repair assumptions. Do not tune candidate thresholds on these eight sources.',
            'At most two nonproductive rounds of one family before reassessing; identical input/config hashes reuse completed results. No new training or model download in this diagnostic.'
        ], limitations=p['limitations'] + ['Eight already observed synthetic development sources, not a blind test. Oracle normal preservation is enforced by writeback, not learned detection ability.',
            'Ground truth covers newly injected damage only; old imperfections in the background are part of the reference.',
            'Primary comparison uses 1024 working input for both methods. Oracle retains the original truth core; ignored edge band is not added to writeback.'],
        limits=dict(start_ram_GiB=11,stop_ram_GiB=6,free_disk_GiB=4,gpu_fraction=.9),
        preparation=dict(available_ram_GiB=psutil.virtual_memory().available/2**30, downloads=False))
    write(OUT/'mask_diagnostics.json', diagnostics)
    write(OUT/'protocol.json',protocol)
    (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'),encoding='ascii')
    for r in reused:
        r['protocol_sha256']=sha(OUT/'protocol.json')
    write(OUT/'records.json',reused)
    write(OUT/'status.json',dict(status='prepared',completed=16,total=48))
    print('Prepared: verified/reused 16 SDXL cells; 16 Telea and 16 oracle SDXL pending.',flush=True)


def verify():
    assert sha(OUT/'protocol.json') == (OUT/'protocol.sha256').read_text().strip()
    p=read(OUT/'protocol.json')
    for f,h in p['file_hashes'].items():
        assert sha(f)==h, f'Frozen dependency changed: {f}'
    rows=read(OUT/'records.json')
    for r in rows:
        assert r['status']=='ok' and r['protocol_sha256']==sha(OUT/'protocol.json')
        for key in ('roi','raw'):
            if r.get(key+'_path'):
                assert sha(r[key+'_path'])==r[key+'_sha256']
    return p,rows


def save_result(p,rows,s,method,branch,seed,raw,started,extra):
    d=OUT/'predictions'/s['sample_id']/f'{method}_{branch}_{seed if seed is not None else "deterministic"}'
    d.mkdir(parents=True,exist_ok=False)
    roi=project(raw,s,branch)
    roi.save(d/'roi.png')
    r=dict(sample_id=s['sample_id'],source_id=s['source_id'],kind=s['kind'], method=method,mask=branch,seed=seed,
        status='ok',reused=False,protocol_sha256=sha(OUT/'protocol.json'),roi_path=str(d/'roi.png'),roi_sha256=sha(d/'roi.png'),
        scores=evaluate(roi,s,branch),new_elapsed_seconds=time.monotonic()-started,**extra)
    if method=='sdxl':
        raw.save(d/'raw.png')
        r.update(raw_path=str(d/'raw.png'),raw_sha256=sha(d/'raw.png'))
    rows.append(r)
    write(OUT/'records.json',rows)
    write(OUT/'status.json',dict(status='running',completed=len(rows),total=48))
    print(f'[{len(rows)}/48] {s["sample_id"]} {method}/{branch}/{seed}: damage {r["scores"]["damage"]["mse"]:.2f}, normal {r["scores"]["normal"]["mse"]:.2f}, all {r["scores"]["all"]["mse"]:.2f}',flush=True)


def run():
    p,rows=verify()
    assert read(OUT/'status.json')['status']!='stopped','Inspect the recorded failure before any retry'
    if len(rows)==48:
        print('Complete; no identical experiment rerun.',flush=True)
        return
    keys={(r['sample_id'],r['method'],r['mask'],r['seed']) for r in rows}
    cv2.setNumThreads(4)
    for s in p['samples']:
        for branch in ('auto','oracle'):
            if (s['sample_id'],'telea',branch,None) in keys:
                continue
            started=time.monotonic()
            work=np.asarray(rgb(s['working_input_path']))
            gen=(mask(s['masks'][branch]['generation_path']).astype(np.uint8)*255)
            raw=Image.fromarray(cv2.inpaint(work,gen,p['telea']['radius'],cv2.INPAINT_TELEA))
            save_result(p,rows,s,'telea',branch,None,raw,started,dict(opencv_version=cv2.__version__))
    import torch
    from diffusers import StableDiffusionXLInpaintPipeline,UNet2DConditionModel
    assert torch.cuda.is_available()
    assert psutil.virtual_memory().available>=p['limits']['start_ram_GiB']*2**30,'RAM preflight'
    assert shutil.disk_usage(OUT).free>=p['limits']['free_disk_GiB']*2**30,'Disk preflight'
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.9,0)
    resource=dict(downloads=False,device=torch.cuda.get_device_name(),torch_version=str(torch.__version__),
        max_process_rss_GiB=0.,min_available_ram_GiB=psutil.virtual_memory().available/2**30,new_diffusion_calls=0)
    event=threading.Event()
    process=psutil.Process()
    def monitor():
        while not event.is_set():
            resource['max_process_rss_GiB']=max(resource['max_process_rss_GiB'],process.memory_info().rss/2**30)
            resource['min_available_ram_GiB']=min(resource['min_available_ram_GiB'],psutil.virtual_memory().available/2**30)
            event.wait(.5)
    thread=threading.Thread(target=monitor,daemon=True)
    thread.start()
    pipe=None
    current=None
    try:
        started=time.monotonic()
        base=Path(p['repair']['base'])
        unet=UNet2DConditionModel.from_pretrained(str(base/'unet'),torch_dtype=torch.float16,variant='fp16',
            local_files_only=True,low_cpu_mem_usage=True,use_safetensors=True)
        pipe=StableDiffusionXLInpaintPipeline.from_pretrained(str(base),unet=unet,text_encoder=None,text_encoder_2=None,
            tokenizer=None,tokenizer_2=None,torch_dtype=torch.float16,variant='fp16',local_files_only=True,
            low_cpu_mem_usage=True,use_safetensors=True)
        del unet
        pipe.enable_model_cpu_offload()
        pipe.enable_vae_tiling()
        pipe.enable_vae_slicing()
        pipe.set_progress_bar_config(disable=True)
        cached=torch.load(p['prompt_reference'],map_location='cpu',weights_only=True)
        resource['load_seconds']=time.monotonic()-started
        print(f'Local SDXL loaded ({resource["load_seconds"]:.1f}s), cached prompt, no text encoders.',flush=True)
        def infer(s,branch,seed):
            assert psutil.virtual_memory().available>=6*2**30,'RAM floor before inference'
            assert shutil.disk_usage(OUT).free>=4*2**30,'Disk floor'
            work=rgb(s['working_input_path'])
            gen=Image.fromarray(mask(s['masks'][branch]['generation_path']).astype(np.uint8)*255)
            steps,decodes=[],[]
            def callback(_pipe,index,timestep,values):
                finite=bool(torch.isfinite(values['latents']).all())
                steps.append(dict(index=index,timestep=float(timestep),finite=finite))
                assert finite,'Nonfinite latent'
                assert psutil.virtual_memory().available>=6*2**30,'RAM floor during inference'
                return {}
            def hook(_module,_args,output):
                finite=bool(torch.isfinite(output).all())
                decodes.append(dict(shape=list(output.shape),finite=finite))
                assert finite,'Nonfinite decode'
            generator=torch.Generator('cuda').manual_seed(seed)
            rng=hashlib.sha256(generator.get_state().cpu().numpy().tobytes()).hexdigest()
            handle=pipe.vae.decoder.register_forward_hook(hook)
            resource['new_diffusion_calls']+=1
            try:
                raw=pipe(image=work,mask_image=gen,**cached,strength=p['repair']['strength'],guidance_scale=p['repair']['guidance'],
                    num_inference_steps=p['repair']['steps'],generator=generator,width=1024,height=1024,callback_on_step_end=callback).images[0].convert('RGB')
            finally:
                handle.remove()
                pipe.maybe_free_model_hooks()
                torch.cuda.empty_cache()
            assert len(steps)==22 and decodes
            return raw,dict(initial_rng_sha256=rng,denoising_steps=steps,decode_tiles=decodes)
        # One repeat is an equivalence control, not another favorable seed trial.
        if not (OUT/'loader_equivalence.json').exists():
            s=p['samples'][0]
            reference=next(r for r in rows if r['sample_id']==s['sample_id'] and r['method']=='sdxl' and r['mask']=='auto' and r['seed']==42)
            current=dict(sample_id=s['sample_id'],mask='auto',seed=42,purpose='loader_equivalence')
            raw,extra=infer(s,'auto',42)
            actual,expected=np.asarray(raw),np.asarray(rgb(reference['raw_path']))
            exact=bool(np.array_equal(actual,expected))
            write(OUT/'loader_equivalence.json',dict(raw_pixels_exact=exact,max_pixel_difference=int(np.abs(actual.astype(int)-expected.astype(int)).max()),
                rng_exact=extra['initial_rng_sha256']==reference['initial_rng_sha256'],reference_raw_path=reference['raw_path']))
            assert exact and extra['initial_rng_sha256']==reference['initial_rng_sha256'],'Loader not equivalent; stop, do not pool new outputs'
            del raw,actual,expected
            print('Loader equivalence passed: prior raw image reproduced exactly.',flush=True)
        else:
            eq=read(OUT/'loader_equivalence.json')
            assert eq['raw_pixels_exact'] and eq['rng_exact']
        for s in p['samples']:
            for seed in SEEDS:
                if (s['sample_id'],'sdxl','oracle',seed) in keys:
                    continue
                current=dict(sample_id=s['sample_id'],mask='oracle',seed=seed)
                write(OUT/'status.json',dict(status='running',completed=len(rows),total=48,current=current))
                started=time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                raw,extra=infer(s,'oracle',seed)
                extra.update(peak_cuda_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                    peak_cuda_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,available_ram_GiB=psutil.virtual_memory().available/2**30)
                save_result(p,rows,s,'sdxl','oracle',seed,raw,started,extra)
                del raw
                gc.collect()
        write(OUT/'status.json',dict(status='complete',completed=len(rows),total=48))
    except Exception as error:
        write(OUT/'status.json',dict(status='stopped',completed=len(rows),total=48,current=current,error=repr(error)))
        raise
    finally:
        if pipe is not None:
            pipe.remove_all_hooks()
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
        event.set()
        thread.join(timeout=2)
        write(OUT/'resources.json',resource)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run'))
    globals()[parser.parse_args().action]()
