"""Fixed-mask, fixed-legacy-inference comparison of two pretrained SDXL models."""
from pathlib import Path
import argparse
import gc
import json
import os
import sys
import time
import threading
import subprocess

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/evaluation')]
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import evaluate_sdxl_legacy_repro_20261110 as legacy
from evaluate_sdxl_legacy_repro_20261110 import read,write,sha,picture
OLD=legacy.OUT
OUT=ROOT/'artifacts/evaluations/realvis_pretrained_20261110'
MODEL=Path('D:/PhotoRevivalData/models/RealVisXL_V4.0_inpainting')
BASE=Path('D:/PhotoRevivalData/models/sdxl-inpainting-0.1')

def cases():
    return [r for r in legacy.rows() if r['group'] in ('real','held')]

def freeze():
    import numpy as np
    from diffusers import EulerDiscreteScheduler
    source=read(MODEL/'download_source.json')
    assert source['status']=='complete_sha256_verified'
    for f in source['verified_files']:
        assert sha(MODEL/f['path'])==f['sha256']
    old=read(OLD/'evaluation_implementation.json')
    for path,digest in old['code'].items():
        assert sha(path)==digest, path
    old_protocol=read(OLD/'protocol.json')
    for path,entry in old_protocol['base_file_audit'].items():
        assert sha(path)==entry['actual']
    detector=old_protocol['detector']
    assert sha(detector['config'])==detector['config_sha256']
    assert sha(detector['checkpoint'])==detector['checkpoint_sha256']
    schedulers=[EulerDiscreteScheduler.from_pretrained(str(p),subfolder='scheduler',local_files_only=True) for p in (BASE,MODEL)]
    for s in schedulers:s.set_timesteps(10)
    assert np.array_equal(schedulers[0].timesteps.numpy(),schedulers[1].timesteps.numpy())
    assert np.array_equal(schedulers[0].sigmas.numpy(),schedulers[1].sigmas.numpy())
    verified=[]
    for row in cases():
        records={}
        for arm in ('base','r4_reproduced'):
            r=read(OLD/row['group']/row['id']/str(row['seed'])/f'{arm}.json')
            assert r['input_sha256']==sha(row['input']) and r['mask_sha256']==sha(row['mask'])
            assert sha(r['output'])==r['output_sha256']
            assert r['implementation_sha256']==sha(OLD/'evaluation_implementation.json')
            records[arm]=r
        verified.append(dict(row,hashes={k:sha(row[k]) for k in ('input','mask','target') if k in row},references=records))
    protocol=dict(candidate=source,base=str(BASE),detector=detector,cases=verified,
        inference=dict(target_size=256,strength=.4,num_inference_steps=10,actual_steps=4,guidance_scale=7.5,
        seed=42,prompt='restored old photo, repaired, clean, no scratches',precision='fp16',
        lora=None,enhancement=False,mask='unchanged cached automatic hard010 mask',
        scheduler_timesteps=schedulers[0].timesteps.tolist(),scheduler_sigmas=schedulers[0].sigmas.tolist()),
        code={**old['code'],str(Path(__file__)):sha(__file__)},
        limitations=['256 whole-image historical recipe, not model optimal-resolution comparison',
        'Real photographs lack clean ground truth; paired held diagnostics have six sources',
        'Previously viewed cases, not blind evaluation',
        'Outside-mask preservation is imposed by compositing, not learned fidelity'],
        reference_policy='Reuse verified historical base and rank4 outputs; rerun D070 base to check exact reproduction')
    path=OUT/'protocol.json'
    if path.exists():assert read(path)==protocol,'Frozen protocol changed'
    else:write(path,protocol)
    print('Verified 84 inputs/masks, cached comparators, model hashes and identical scheduler timesteps/sigmas',flush=True)

def infer():
    import numpy as np
    import torch
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline
    from evaluate_reconstruction_lora_pilot import metrics
    from evaluate_sdxl_r8_full_20261109 import metric
    protocol=read(OUT/'protocol.json')
    for path,digest in protocol['code'].items():assert sha(path)==digest,path
    psha=sha(OUT/'protocol.json')
    def run_one(runner,row):
        original,support=picture(row['input']),picture(row['mask'],'L')
        calls=[]
        def observe(module,args,output):
            value=output[0] if isinstance(output,tuple) else output.sample
            assert torch.isfinite(value).all()
            calls.append(str(value.dtype))
        handle=runner.sdxl_pipe.unet.register_forward_hook(observe)
        try:
            with torch.inference_mode():
                result=runner.run(original,stage1_strength=.4,stage2_strength=0,use_swinir=False,
                    seed=42,mode='restore',guidance_scale=7.5,num_inference_steps=10,blend_factor=1.,
                    external_mask=support,target_size=256,
                    prompt_stage1='restored old photo, repaired, clean, no scratches')['final']
        finally:handle.remove()
        assert len(calls)==4 and all(c=='torch.float16' for c in calls)
        x,z,m=np.asarray(original),np.asarray(result),np.asarray(support)>0
        assert np.array_equal(x[~m],z[~m]) and result.size==original.size
        scores={}
        if row['group']=='held':
            clean=picture(row['target']);y=np.asarray(clean)
            damaged=np.max(abs(x.astype(int)-y.astype(int)),axis=2)>2
            scores=dict(primary_metrics=metrics(clean,result,original,support),
                selected_metrics=dict(normal_mae=metric(z,y,m & ~damaged),damage_mse=metric(z,y,m & damaged,2),
                all_damage_mse=metric(z,y,damaged,2)))
        return result,scores
    if not (OUT/'baseline_recheck.json').exists():
        runner=TwoStageRestorationPipeline(str(BASE),lora_path=None,device='cuda')
        runner.load_sdxl();runner.sdxl_pipe.set_progress_bar_config(disable=True);runner.sdxl_pipe.unet.eval()
        row=next(r for r in protocol['cases'] if r['id']=='D070')
        result,_=run_one(runner,row)
        assert np.array_equal(np.asarray(result),np.asarray(picture(row['references']['base']['output']))),'Baseline reproduction differs'
        write(OUT/'baseline_recheck.json',dict(case='D070',pixel_exact=True,protocol_sha256=psha))
        runner.cleanup();del runner;gc.collect();torch.cuda.empty_cache()
        print('D070 base rerun exactly matches cached original SDXL output',flush=True)
    samples=[];stop=threading.Event()
    def monitor():
        while not stop.is_set():
            p=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,creationflags=subprocess.CREATE_NO_WINDOW)
            if p.returncode==0:samples.append(int(p.stdout.strip().splitlines()[0]))
            stop.wait(1)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    started=time.monotonic()
    runner=TwoStageRestorationPipeline(str(MODEL),lora_path=None,device='cuda')
    try:
        runner.load_sdxl();runner.sdxl_pipe.set_progress_bar_config(disable=True);runner.sdxl_pipe.unet.eval()
        torch.cuda.reset_peak_memory_stats()
        for i,row in enumerate(protocol['cases'],1):
            dest=OUT/row['group']/row['id'];record_path=dest/'realvis.json'
            if record_path.exists():
                r=read(record_path)
                assert r['protocol_sha256']==psha and sha(r['output'])==r['output_sha256']
                continue
            for key,digest in row['hashes'].items():assert sha(row[key])==digest
            tick=time.monotonic();result,scores=run_one(runner,row)
            dest.mkdir(parents=True,exist_ok=True);output=dest/'realvis.png';result.save(output)
            record=dict(id=row['id'],group=row['group'],source=row.get('source',row.get('source_id')),
                seed=42,arm='realvis',output=str(output),output_sha256=sha(output),
                input_sha256=sha(row['input']),mask_sha256=sha(row['mask']),protocol_sha256=psha,
                seconds=time.monotonic()-tick,actual_steps=4,outside_mask_changed=0,**scores)
            write(record_path,record)
            write(OUT/'status.json',dict(completed=i,total=len(protocol['cases']),last=row['id'],seconds=time.monotonic()-started))
            print(f"RealVis {i}/84 {row['group']} {row['id']} {record['seconds']:.1f}s",flush=True)
        memory=dict(torch_peak_allocated_MiB=torch.cuda.max_memory_allocated()/1024**2,
                    device_peak_MiB=max(samples) if samples else None,device_samples=len(samples))
    finally:
        stop.set();thread.join(timeout=5);runner.cleanup();del runner;gc.collect();torch.cuda.empty_cache()
    write(OUT/'completion.json',dict(complete=True,count=84,seconds=time.monotonic()-started,memory=memory))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['freeze','infer']);args=ap.parse_args()
    freeze() if args.action=='freeze' else infer()
