"""Fixed route screening: official DiffPIR vs conservative Telea+SDXL refinement.

198 existing v3 pairs, 66 sources, 2 seeds; 792 NEW calls. All comparison
parameters, subgroups and gates freeze before validation inference. No training.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from datetime import datetime
import gc
import hashlib
import html
from html.parser import HTMLParser
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import cv2
import numpy as np
import psutil
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(Path(__file__).parent)]
OUT=ROOT/'artifacts/evaluations/diffusion_route_screen_20261007'
OLD=ROOT/'artifacts/evaluations/local1024_mask_lora_balanced_20260927'
spec=importlib.util.spec_from_file_location('old_local1024',ROOT/'scripts/evaluation/compare_local1024_mask_lora_balanced.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
from diffpir_screen_backend import DiffPIR,closed_form_checks,VENDOR,WEIGHT
read=old.read;write=old.write;sha=old.sha
SEEDS=(42,817)
ARMS=('diffpir','hybrid')
LABELS={'input':'破损输入','telea':'Telea','telea_resize':'Telea 仅缩放写回',
    'D':'旧 SDXL＋LoRA 最佳组','diffpir':'DiffPIR 原生局部','hybrid':'Telea＋SDXL 保守细化'}
METRICS=('masked_mse','masked_mae','roi_ssim','damaged_edge_mae')
_last_gpu=-100.;_gpu_used=0

def stamp(): return datetime.now().astimezone().isoformat(timespec='seconds')
def relative(p): return Path(p).relative_to(ROOT).as_posix()
def guard(start=False):
    global _last_gpu,_gpu_used
    ram=psutil.virtual_memory().available/2**30
    assert ram>=(11 if start else 6),f'Available RAM below guard: {ram:.2f} GiB'
    disk=shutil.disk_usage(ROOT).free/2**30
    assert disk>=5,f'Free disk below guard: {disk:.2f} GiB'
    if time.monotonic()-_last_gpu>=30:
        result=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],
            capture_output=True,text=True,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
        _gpu_used=int(result.stdout.strip().splitlines()[0]);_last_gpu=time.monotonic()
    return dict(ram_available_GiB=ram,free_disk_GiB=disk,driver_gpu_MiB=_gpu_used)

def setup():
    import torch
    guard(True);assert torch.cuda.is_available()
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.9,0)

def native_compose(row,raw):
    d=old.image(ROOT/row['degraded_path']);m=old.image(ROOT/row['mask_path'],'L').crop(row['crop_box'])
    crop=d.crop(row['crop_box']);a=np.array(crop);b=np.asarray(raw)
    assert a.shape==b.shape==(384,384,3)
    a[np.asarray(m)>0]=b[np.asarray(m)>0]
    result=d.copy();result.paste(Image.fromarray(a),row['crop_box'][:2])
    return result

def get_telea(row):
    path=OLD/'predictions'/row['record_id']/'telea.png'
    if path.exists(): return old.image(path)
    records=read(OLD/'records.json')
    record=next(r for r in records if r['record_id']==row['record_id'] and r['arm']=='telea')
    return old.image(ROOT/record['image_path'])

def telea_work(row):
    from photo_revival import restoration_inputs as inputs
    crop=get_telea(row).crop(row['crop_box'])
    work,fit=inputs.prepare_working_image(crop,1024)
    assert work.size==fit==(1024,1024)
    return work

def hybrid_infer(pipe,row,seed,embeddings):
    import torch
    work=telea_work(row)
    generation=old.geometry(row,'expanded')[7]
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats();start=time.monotonic();resources=[];steps=[];decodes=[]
    def callback(_pipe,index,timestep,values):
        assert torch.isfinite(values['latents']).all()
        steps.append(index);resources.append(guard());return {}
    def hook(_module,_args,output):
        assert torch.isfinite(output).all();decodes.append(True)
    handle=pipe.vae.decoder.register_forward_hook(hook)
    try:
        with torch.no_grad():
            raw=pipe(image=work,mask_image=generation,height=1024,width=1024,
                strength=.2,num_inference_steps=60,guidance_scale=2.5,
                generator=torch.Generator('cuda').manual_seed(seed),callback_on_step_end=callback,
                **embeddings).images[0].convert('RGB')
        assert len(steps)==12 and decodes
    finally:
        handle.remove();pipe.maybe_free_model_hooks()
    return raw,dict(seconds=time.monotonic()-start,steps=len(steps),finite_decodes=len(decodes),
        peak_gpu_GiB=torch.cuda.max_memory_allocated()/2**30,
        min_available_ram_GiB=min(r['ram_available_GiB'] for r in resources),
        max_driver_gpu_MiB=max(r['driver_gpu_MiB'] for r in resources),
        target_used_for_inference=False,work_side=1024,
        initial_image_sha256=hashlib.sha256(work.tobytes()).hexdigest())

def training_control():
    p=old.protocol();row=p['train_control']
    assert row['source_id'] not in {r['source_id'] for r in p['validation']}
    # Native Telea for the control only; never regenerate old validation Telea.
    folder=OUT/'preflight';folder.mkdir(parents=True,exist_ok=True)
    return row

def preflight_hybrid():
    import torch
    setup();row=training_control()
    d,c,m=old.pair(row);box=row['crop_box']
    fixed=Image.fromarray(cv2.inpaint(np.asarray(d.crop(box)),np.asarray(m.crop(box)),3,cv2.INPAINT_TELEA))
    full=d.copy();full.paste(fixed,box[:2])
    original_get=globals()['get_telea']
    globals()['get_telea']=lambda candidate: full if candidate['record_id']==row['record_id'] else original_get(candidate)
    pipe=old.loader('base');embeddings=old.load_embeddings()
    raw,stats=hybrid_infer(pipe,row,42,embeddings)
    raw2,stats2=hybrid_infer(pipe,row,42,embeddings)
    assert np.array_equal(np.asarray(raw),np.asarray(raw2)),'Hybrid seeded reproducibility failed'
    final=old.compose(row,raw);old.scores(row,final) # numerical/mask checks, no scores selected or persisted
    raw.save(OUT/'preflight/hybrid_raw.png');final.save(OUT/'preflight/hybrid_final.png')
    write(OUT/'preflight_hybrid.json',dict(passed=True,at=stamp(),source_id=row['source_id'],
        script_sha256=sha(Path(__file__)),stats=stats,repeat_stats=stats2,
        seeded_outputs_identical=True,unchanged_outside_original_support=True,
        prompt_embeddings_only_no_text_encoder_download=True,validation_used=False))
    del pipe,embeddings;gc.collect();torch.cuda.empty_cache()
    print(json.dumps(read(OUT/'preflight_hybrid.json'),ensure_ascii=False,indent=2),flush=True)

def preflight_diffpir():
    import torch
    setup();row=training_control();box=row['crop_box']
    crop=old.image(ROOT/row['degraded_path']).crop(box);support=old.image(ROOT/row['mask_path'],'L').crop(box)
    checks=closed_form_checks();model=DiffPIR()
    raw,stats=model.infer(crop,support,42,guard)
    corrupted=np.array(crop);corrupted[np.asarray(support)>0]=[137,29,221]
    raw2,stats2=model.infer(Image.fromarray(corrupted),support,42,guard)
    assert np.array_equal(np.asarray(raw),np.asarray(raw2)),'Unknown pixels leaked or seeded reproducibility failed'
    final=native_compose(row,raw);old.scores(row,final)
    raw.save(OUT/'preflight/diffpir_raw.png');final.save(OUT/'preflight/diffpir_final.png')
    write(OUT/'preflight_diffpir.json',dict(passed=True,at=stamp(),source_id=row['source_id'],stats=stats,
        script_sha256=sha(Path(__file__)),backend_sha256=sha(ROOT/'scripts/evaluation/diffpir_screen_backend.py'),
        repeat_stats=stats2,masked_input_invariance_and_reproducibility=True,
        unchanged_outside_original_support=True,weight_strict_load=True,validation_used=False,**checks))
    model.close();del model;gc.collect();torch.cuda.empty_cache()
    print(json.dumps(read(OUT/'preflight_diffpir.json'),ensure_ascii=False,indent=2),flush=True)

def input_strata(rows):
    audits=[];per_source=defaultdict(list)
    for row in rows:
        crop=np.asarray(old.image(ROOT/row['degraded_path']).crop(row['crop_box']))
        support=np.asarray(old.image(ROOT/row['mask_path'],'L').crop(row['crop_box']))>0
        distance=cv2.distanceTransform(support.astype(np.uint8),cv2.DIST_L2,5)
        width=float(np.quantile(2*distance[support]-.0,.9))
        near=cv2.dilate(support.astype(np.uint8),np.ones((9,9),np.uint8))>0
        known=~cv2.dilate(support.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
        ring=near&known
        gray=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY).astype(np.float32)
        grad=cv2.magnitude(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1))
        texture=float(np.mean(grad[ring])) if ring.any() else float(np.mean(grad[known]))
        rec=dict(record_id=row['record_id'],source_id=row['source_id'],level=row['level'],
            width_proxy_q90=width,known_context_gradient_mean=texture,masked_fraction=float(support.mean()))
        audits.append(rec);per_source[row['source_id']].append(rec)
    sources={s:dict(width=float(np.mean([r['width_proxy_q90'] for r in v])),
        texture=float(np.mean([r['known_context_gradient_mean'] for r in v]))) for s,v in per_source.items()}
    ordered=sorted(sources,key=lambda s:(sources[s]['width'],s))
    groups={}
    for wi,ids in enumerate((ordered[:33],ordered[33:])):
        ids=sorted(ids,key=lambda s:(sources[s]['texture'],s))
        for ti,sub in enumerate((ids[:16],ids[16:])):
            name=('relatively_narrow','relatively_wide')[wi]+'_'+('lower_structure','higher_structure')[ti]
            groups[name]=sub
            for s in sub:sources[s]['stratum']=name
    return dict(rule='66 sources ranked by mean q90 of 2*distanceTransform within masks, 33/33; each half ranked by mean known-only 9x9 context gradient excluding 3x3 damage dilation, 16/17; ties source_id. Relative bins, not externally validated scratch-width categories.',
        uses_clean_target=False,uses_model_outputs=False,groups=groups,sources=sources,pairs=audits)

def prepare():
    assert not (OUT/'protocol.json').exists(),'Frozen experiment exists; use run/report'
    prior=old.protocol(full=True);rows=prior['validation'];assert len(rows)==198
    for method in ARMS:
        test=read(OUT/f'preflight_{method}.json')
        assert test['passed'] and test['script_sha256']==sha(Path(__file__))
    assert read(OUT/'preflight_diffpir.json')['backend_sha256']==sha(ROOT/'scripts/evaluation/diffpir_screen_backend.py')
    weights=read(OUT/'weight_manifest.json');assert sha(WEIGHT)==weights['sha256']
    vendor=read(OUT/'vendor_manifest.json')
    hashes=dict(prior['file_hashes'])
    for rel,digest in vendor['files'].items():
        assert sha(VENDOR/rel)==digest;hashes[relative(VENDOR/rel)]=digest
    for path in (Path(__file__),ROOT/'scripts/evaluation/diffpir_screen_backend.py',
        OLD/'protocol.json',OLD/'records.json',OUT/'vendor_manifest.json',OUT/'weight_manifest.json',WEIGHT):
        hashes[relative(path)]=sha(path)
    strata=input_strata(rows);write(OUT/'strata.json',strata);hashes[relative(OUT/'strata.json')]=sha(OUT/'strata.json')
    inherited=[]
    for rec in read(OLD/'records.json'):
        if rec['arm'] in ('input','telea','D'):
            assert sha(ROOT/rec['image_path'])==rec['image_sha256']
            inherited.append(rec)
    assert len(inherited)==792
    write(OUT/'reused_records.json',inherited);hashes[relative(OUT/'reused_records.json')]=sha(OUT/'reused_records.json')
    plan=dict(name=OUT.name,created_at=stamp(),validation=rows,seeds=list(SEEDS),
        planned_new_generations=792,planned_metric_records=1782,planned_sources=66,
        diffpir=dict(weights=weights,source_revision=vendor['revision'],work_side=384,training_side=256,
            dtype='float32',iterations=20,inner_iterations=1,batch_size=1,noise_model=0,
            sigma_floor=.001,lambda_=1.,zeta=1.,eta=0.,guidance_scale=1.,skip_type='quad',
            final_convention='Original author loop x at timestep zero, last x0 prediction unused; direct original-support writeback',
            known_mask='1 minus original binary damage support, repeated over RGB',
            no_telea_initialization=True,known_pixels_only=True),
        hybrid=dict(model='existing vanilla SDXL inpainting, no LoRA',initial_image='original native Telea result',
            work_side=1024,strength=.2,steps=60,actual_steps=12,guidance=2.5,
            prompt=prior['prompt'],generation_mask='existing expanded 8x8 coverage mask',
            writeback='identical frozen old two-stage original support compositor',
            cpu_control='Telea working image fed to same compositor with zero neural calls'),
        metrics=list(METRICS),subgroups=relative(OUT/'strata.json'),
        aggregation='Three levels and two seeds within source first; then equal sources. Four INPUT-only relative geometry/context strata. 10000 source bootstrap replicates, exploratory unadjusted intervals.',
        gate=dict(mean_masked_mse_reduction_vs_telea_at_least=.10,source_win_fraction_at_least=2/3,
            both_seed_means_better=True,also_better_than_input=True,
            damaged_edge_mae_no_worse=True,roi_ssim_drop_at_most=.001,
            hybrid_also_beats_telea_resize=True,min_sources_per_subgroup=16,
            meaning='Internal investment gate, not publication or independent significance criterion. No automatic training.'),
        stop_rule='Complete these fixed 792 calls; no score-driven tuning or extra samples. Resource, nonfinite, or integrity failures stop for investigation; never silently lower resolution.',
        limitations=['Previously inspected validation sources and textures; developmental screening, not blind confirmation.',
            'Known synthetic masks; no claim of improved automatic detection.',
            'Only the same 384 crop per source, covering mean 62.13% of full-image damage.',
            'Relative width strata may all contain narrow defects; no claim of large-hole coverage.',
            'DiffPIR 256-trained prior applied at native384; SDXL works at1024; complete configurations, not backbone-only comparison.',
            'Hybrid changes initialization, strength and CFG together; not a causal estimate of Telea prefill alone.',
            'DiffPIR and hybrid use fixed inference settings, not exhaustive searches.',
            'v4 translucent broad aging is a separate task and is not silently pooled into v3.',
            'Pixel/edge metrics do not establish identity fidelity; visual review remains required.'],file_hashes=hashes)
    write(OUT/'protocol.json',plan);(OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'),encoding='ascii')
    write(OUT/'status.json',dict(status='prepared',at=stamp(),planned_new_generations=792))
    print(json.dumps(dict(protocol_sha256=sha(OUT/'protocol.json'),pairs=198,sources=66,new_calls=792,
        strata={k:len(v) for k,v in strata['groups'].items()}),indent=2),flush=True)

def verify(full=False):
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    p=read(OUT/'protocol.json')
    for name,digest in p['file_hashes'].items():
        path=ROOT/name
        if full or path.suffix in ('.py','.json','.csv'):
            assert sha(path)==digest,f'Frozen file changed: {name}'
    return p

def completed_count():
    return sum(1 for arm in ARMS for _ in (OUT/'predictions'/arm).glob('*/*.json'))

def run(only=None):
    import torch
    p=verify(full=True);setup()
    done=completed_count();start=time.monotonic()
    write(OUT/'status.json',dict(status='running',at=stamp(),pid=os.getpid(),completed=done,planned=792))
    for arm in ARMS:
        if only and arm!=only:continue
        work=[]
        for row in p['validation']:
            for seed in SEEDS:
                record=OUT/'predictions'/arm/row['record_id']/f'{seed}.json'
                if record.exists():
                    item=read(record);assert item['protocol_sha256']==sha(OUT/'protocol.json')
                    for path,digest in item['output_hashes'].items():assert sha(ROOT/path)==digest
                else:work.append((row,seed,record))
        if not work:continue
        guard(True)
        model=DiffPIR() if arm=='diffpir' else old.loader('base')
        embeddings=old.load_embeddings() if arm=='hybrid' else None
        for row,seed,record in work:
            guard();record.parent.mkdir(parents=True,exist_ok=True)
            if arm=='diffpir':
                crop=old.image(ROOT/row['degraded_path']).crop(row['crop_box'])
                support=old.image(ROOT/row['mask_path'],'L').crop(row['crop_box'])
                raw,stats=model.infer(crop,support,seed,guard);final=native_compose(row,raw)
            else:
                raw,stats=hybrid_infer(model,row,seed,embeddings);final=old.compose(row,raw)
            outputs={name:record.parent/f'{seed}_{name}.png' for name in ('raw','final','roi')}
            raw.save(outputs['raw']);final.save(outputs['final']);final.crop(row['crop_box']).save(outputs['roi'])
            result=dict(record_id=row['record_id'],source_id=row['source_id'],level=row['level'],arm=arm,seed=seed,
                scores=old.scores(row,final),image_path=relative(outputs['final']),outputs={k:relative(v) for k,v in outputs.items()},
                output_hashes={relative(path):sha(path) for path in outputs.values()},stats=stats,
                protocol_sha256=sha(OUT/'protocol.json'),completed_at=stamp())
            write(record,result);done+=1
            progress=dict(at=stamp(),pid=os.getpid(),arm=arm,completed=done,planned=792,
                source_id=row['source_id'],level=row['level'],seed=seed,last_seconds=stats['seconds'],
                elapsed_this_session_seconds=time.monotonic()-start,resources=guard())
            write(OUT/'progress.json',progress)
            print(json.dumps(progress,ensure_ascii=False),flush=True)
        if arm=='diffpir':model.close()
        else:model.maybe_free_model_hooks()
        del model,embeddings;gc.collect();torch.cuda.empty_cache()
    verify()
    write(OUT/'status.json',dict(status='generated' if done==792 else 'partial',at=stamp(),completed=done,planned=792))

def summarize_records(records,source_ids):
    grouped=defaultdict(list)
    for r in records:
        if r['source_id'] in source_ids:grouped[r['source_id'],r['arm']].append(r)
    source={(s,a):{m:float(np.mean([r['scores'][m] for r in vals if r['scores'][m] is not None]))
        for m in METRICS} for (s,a),vals in grouped.items()}
    means={a:{m:float(np.mean([source[s,a][m] for s in source_ids])) for m in METRICS} for a in LABELS}
    rng=np.random.default_rng(20261007);indices=rng.integers(0,len(source_ids),(10000,len(source_ids)))
    comparisons={};gates={}
    for arm in ARMS:
        for ref in ('telea','input','D','telea_resize'):
            delta=np.array([source[s,arm]['masked_mse']-source[s,ref]['masked_mse'] for s in source_ids])
            comparisons[f'{arm}_minus_{ref}']=dict(mean_delta=float(delta.mean()),wins=int((delta<0).sum()),
                total_sources=len(source_ids),reduction_percent=float(-100*delta.mean()/means[ref]['masked_mse']),
                source_bootstrap_ci95=np.quantile(delta[indices].mean(axis=1),[.025,.975]).tolist())
        seed_means={str(seed):{a:float(np.mean([r['scores']['masked_mse'] for r in records if r['source_id'] in source_ids
            and r['arm']==a and (r['seed'] is None or r['seed']==seed)])) for a in LABELS} for seed in SEEDS}
        checks=dict(reduction_10pct=comparisons[f'{arm}_minus_telea']['reduction_percent']>=10,
            source_wins_two_thirds=comparisons[f'{arm}_minus_telea']['wins']>=math.ceil(len(source_ids)*2/3),
            both_seeds=all(seed_means[str(s)][arm]<seed_means[str(s)]['telea'] for s in SEEDS),
            improves_input=means[arm]['masked_mse']<means['input']['masked_mse'],
            edge_not_worse=means[arm]['damaged_edge_mae']<=means['telea']['damaged_edge_mae'],
            ssim_within_tolerance=means[arm]['roi_ssim']>=means['telea']['roi_ssim']-.001,
            hybrid_increment_over_resize=arm!='hybrid' or means[arm]['masked_mse']<means['telea_resize']['masked_mse'])
        gates[arm]=dict(passed=all(checks.values()),checks=checks)
    return dict(sources=source_ids,source_count=len(source_ids),means=means,comparisons=comparisons,
        gates=gates,per_seed=seed_means),source

def report():
    p=verify(full=True);assert completed_count()==792
    rows={r['record_id']:r for r in p['validation']};records=read(OUT/'reused_records.json');generated=[];hashes_checked=0
    for row in rows.values():
        folder=OUT/'cpu_controls'/row['record_id'];folder.mkdir(parents=True,exist_ok=True)
        result=old.compose(row,telea_work(row));path=folder/'telea_resize.png';result.save(path)
        result.crop(row['crop_box']).save(folder/'telea_resize_roi.png')
        records.append(dict(record_id=row['record_id'],source_id=row['source_id'],level=row['level'],arm='telea_resize',seed=None,
            scores=old.scores(row,result),image_path=relative(path),image_sha256=sha(path)))
        for arm in ARMS:
            for seed in SEEDS:
                rec=read(OUT/'predictions'/arm/row['record_id']/f'{seed}.json')
                assert rec['protocol_sha256']==sha(OUT/'protocol.json')
                assert rec['stats']['steps']==(20 if arm=='diffpir' else 12)
                for path,digest in rec['output_hashes'].items():assert sha(ROOT/path)==digest;hashes_checked+=1
                generated.append(rec);records.append(rec)
    assert len(records)==1782 and len(generated)==792 and hashes_checked==2376
    for rec in records:
        path=ROOT/rec['image_path'];row=rows[rec['record_id']]
        if 'image_sha256' in rec:assert sha(path)==rec['image_sha256']
        computed=old.scores(row,old.image(path))
        for key,val in rec['scores'].items():
            if val is not None:assert math.isclose(computed[key],val,abs_tol=1e-9), (rec['record_id'],key)
        # Independent MSE implementation, integer subtraction before squaring.
        support=np.asarray(old.image(ROOT/row['mask_path'],'L').crop(row['crop_box']))>0
        gt=np.asarray(old.image(ROOT/row['clean_path']).crop(row['crop_box']),dtype=np.int64)
        out=np.asarray(old.image(path).crop(row['crop_box']),dtype=np.int64)
        mse=float(np.sum((gt[support]-out[support])**2,dtype=np.int64)/(3*int(support.sum())))
        assert math.isclose(mse,rec['scores']['masked_mse'],abs_tol=1e-9)
    ids=sorted({r['source_id'] for r in rows.values()});summary,source=summarize_records(records,ids)
    strata=read(OUT/'strata.json');summary['strata']={name:summarize_records(records,subset)[0] for name,subset in strata['groups'].items()}
    summary.update(status='complete',at=stamp(),pairs=198,new_generations=792,metrics=1782,
        resource_by_arm={arm:dict(seconds=sum(r['stats']['seconds'] for r in generated if r['arm']==arm),
            peak_gpu_GiB=max(r['stats']['peak_gpu_GiB'] for r in generated if r['arm']==arm),
            min_available_ram_GiB=min(r['stats']['min_available_ram_GiB'] for r in generated if r['arm']==arm),
            max_driver_gpu_MiB=max(r['stats']['max_driver_gpu_MiB'] for r in generated if r['arm']==arm)) for arm in ARMS},
        new_model_bytes=read(OUT/'weight_manifest.json')['bytes'],limitations=p['limitations'])
    write(OUT/'records.json',records);write(OUT/'summary.json',summary)
    write(OUT/'source_metrics.json',[dict(source_id=s,arm=a,**v) for (s,a),v in source.items()])
    gallery(p,records,summary,source)
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.images=0;self.links=0
        def handle_starttag(self,tag,attrs):
            self.images+=tag=='img'
            for k,v in attrs:
                if k in ('href','src') and not v.startswith('#'):
                    target=(OUT/v).resolve();assert target.is_relative_to(ROOT/'artifacts/evaluations') and target.is_file(),v
                    self.links+=1
    links=Links();links.feed((OUT/'index.html').read_text(encoding='utf-8'))
    write(OUT/'output_audit.json',dict(passed=True,at=stamp(),new_generations=792,metric_records=1782,
        new_raw_final_roi_hashes_checked=2376,independent_integer_mse_checks=1782,
        all_metrics_recomputed=True,all_original_support_outside_pixels_unchanged=True,
        gallery_image_links=links.images,gallery_links_checked=links.links,
        experiment_bytes=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())))
    write(OUT/'status.json',dict(status='complete',at=stamp(),new_generations=792,metrics=1782))
    print(json.dumps({k:summary[k] for k in ('means','comparisons','gates','resource_by_arm')},ensure_ascii=False,indent=2),flush=True)

def gallery(p,records,summary,source):
    lookup={(r['record_id'],r['arm'],r['seed']):r for r in records}
    preview=OUT/'previews';preview.mkdir(exist_ok=True)
    def url(path):return Path(os.path.relpath(path,OUT)).as_posix()
    panels_by_id={}
    for row in p['validation']:
        rid=row['record_id'];folder=preview/rid;folder.mkdir(exist_ok=True);panels=[]
        for title,key in (('破损输入','degraded_path'),('干净参考','clean_path'),('原始破损掩码','mask_path')):
            target=folder/f'{key}.png';old.image(ROOT/row[key],'L' if key=='mask_path' else 'RGB').crop(row['crop_box']).save(target)
            panels.append((title,target))
        for arm in ('telea','telea_resize','D','diffpir','hybrid'):
            for seed in ((None,) if arm in ('telea','telea_resize') else SEEDS):
                rec=lookup[rid,arm,seed];target=folder/f'{arm}_{seed}.png'
                old.image(ROOT/rec['image_path']).crop(row['crop_box']).save(target)
                panels.append((LABELS[arm]+('' if seed is None else f' · {seed}'),target))
        panels_by_id[rid]=panels
    selections=[]
    for arm in ARMS:
        for ref in ('telea','D'):
            ranked=sorted(summary['sources'],key=lambda s:(source[s,arm]['masked_mse']-source[s,ref]['masked_mse'],s))
            for name,index in (('best',0),('median',len(ranked)//2),('worst',-1)):
                sid=ranked[index];row=next(r for r in p['validation'] if r['source_id']==sid and r['level']=='medium')
                labels=[('degraded_path','Damaged'),('clean_path','Target'),('telea_None','Telea'),('D_42','SDXL+LoRA'),(f'{arm}_42',arm)]
                sheet=Image.new('RGB',(384*5,430),'white');draw=ImageDraw.Draw(sheet)
                draw.text((12,5),f'{arm} vs {ref}: {name} / {sid} / medium / seed42',fill='black')
                for i,(filename,label) in enumerate(labels):
                    sheet.paste(old.image(preview/row['record_id']/f'{filename}.png'),(384*i,42));draw.text((384*i+8,24),label,fill='black')
                path=OUT/f'comparison_{arm}_vs_{ref}_{name}.jpg';sheet.save(path,quality=95)
                selections.append(dict(arm=arm,reference=ref,rank=name,source_id=sid,file=path.name))
    write(OUT/'visual_review_selection.json',dict(rule='source-mean difference; all three levels/two seeds; display medium seed42',selections=selections))
    def figures(items):return ''.join(f'<figure><figcaption>{html.escape(title)}</figcaption><a href="{url(path)}"><img loading="lazy" src="{url(path)}" alt="{html.escape(title)}"></a></figure>' for title,path in items)
    table=''.join(f'<tr><td>{LABELS[a]}</td><td>{summary["means"][a]["masked_mse"]:.2f}</td><td>{summary["means"][a]["roi_ssim"]:.4f}</td><td>{summary["means"][a]["damaged_edge_mae"]:.2f}</td></tr>' for a in LABELS)
    cards=[]
    for row in p['validation']:
        title=f'{row["source_id"]} · {row["level"]} · {row["record_id"]}'
        cards.append(f'<section data-key="{html.escape(title)}"><h2>{html.escape(title)}</h2><div class="grid">{figures(panels_by_id[row["record_id"]])}</div></section>')
    representatives=figures([(f'{s["arm"]} vs {s["reference"]} · {s["rank"]} · {s["source_id"]}',OUT/s['file']) for s in selections])
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>扩散修复路线筛选</title><style>body{background:#f5f2eb;color:#17352c;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;margin:24px}main{max-width:1500px;margin:auto}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0;background:white;padding:10px}img{width:100%;height:auto}figcaption{font-weight:600}section{margin:35px 0}.note{padding:16px;background:white;border-left:5px solid #a75437}table{border-collapse:collapse;background:white}td,th{padding:10px 18px;border-bottom:1px solid #ddd;text-align:left}a{color:#225f8d}input{padding:10px;font:inherit;width:min(90%,500px)}@media(max-width:800px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}body{margin:12px}}</style><main><h1>扩散修复路线筛选</h1><p>198 对既有图片 · 66 个照片来源 · 两个种子 · 792 次新增生成</p><div class="note">此为已观察验证集上的固定局部开发实验，使用已知掩码。平均只覆盖整张照片约 62.13% 的破损；不能据此声称自动检测或全图泛化改善。DiffPIR 使用 256 训练权重、原生 384 局部；混合组在 1024 工作，属于完整配置比较。正式分组和继续投入门槛在推理前固定。</div><p><a href="summary.json">全部统计与分组</a> · <a href="protocol.json">冻结方案</a> · <a href="strata.json">输入分组</a> · <a href="output_audit.json">核验</a></p><table><tr><th>方法</th><th>破损 MSE ↓</th><th>局部 SSIM ↑</th><th>结构误差 ↓</th></tr>'''+table+'''</table><h2>最好、中位、最差来源</h2><p>固定展示中度破损与种子 42。最好不一定优于对照。</p><div class="grid">'''+representatives+'''</div><h2>完整逐图对照</h2><input id="filter" placeholder="按来源、编号或破损等级筛选" aria-label="筛选照片">'''+''.join(cards)+'''</main><script>document.querySelector('#filter').addEventListener('input',e=>{let q=e.target.value.toLowerCase();document.querySelectorAll('section').forEach(s=>s.hidden=!s.dataset.key.toLowerCase().includes(q))})</script></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('preflight_hybrid','preflight_diffpir','prepare','run','report','execute'))
    parser.add_argument('--only',choices=ARMS);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    import msvcrt
    with (OUT/'runner.lock').open('a+b') as lock:
        lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if args.action=='execute':run();report()
            elif args.action=='run':run(args.only)
            else:globals()[args.action]()
        except Exception as exc:
            write(OUT/'error.json',dict(action=args.action,at=stamp(),error=repr(exc),traceback=traceback.format_exc()))
            if (OUT/'protocol.json').exists():write(OUT/'status.json',dict(status='failed',action=args.action,at=stamp(),error=repr(exc)))
            raise
