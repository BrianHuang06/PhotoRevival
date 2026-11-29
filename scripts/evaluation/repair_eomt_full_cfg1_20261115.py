"""Frozen calibrated full EoMT -> same SDXL LoRA:250 materials+8real."""
import sys,time,gc,shutil,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
import torch
from PIL import Image
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol
from photo_revival import restoration_inputs as geometry
from scripts.evaluation.evaluate_sdxl_1024_20261111_v3 import load
from scripts.evaluation.evaluate_all_textures_20261112 import measure,rgb,mask
BASE=ROOT/'artifacts/evaluations';OUT=BASE/'eomt_full_repair_cfg1_20261115';DET=BASE/'eomt_full_finetune_20261115';PARENT=BASE/'all_textures1024_20261112'
def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    parent=verify_protocol(PARENT/'evaluation_protocol.json')
    oldp=read(BASE/'all250_detector_repair_cfg1_20261114/protocol.json');realp=read(BASE/'mixed_windows_repair_cfg1_20261114/protocol.json')
    assert oldp['settings']==realp['settings'] and oldp['adapter_sha256']==realp['adapter_sha256']
    assert oldp['parent_protocol_sha256']==sha(PARENT/'evaluation_protocol.json')==realp['parent_protocol_sha256']
    assert sha(oldp['adapter_path'])==oldp['adapter_sha256']
    assert read(DET/'completion.json')['outputs']==264 and read(DET/'independent_audit.json')['passed']
    dp=read(DET/'protocol.json');cal=read(DET/'calibration.json');training=read(DET/'training_complete.json')
    assert sha(training['endpoint'])==training['endpoint_sha256']
    rows=[r for r in read(PARENT/'evaluation_cases.json') if r['group'] in ('materials','real')]
    assert len(rows)==258;rows=sorted(rows,key=lambda r:(0 if r['group']=='real' else 1,r['id']))
    assets={};lineage={}
    for r in rows:
        for k in ('input','target','mask','effective_damage','alpha_support','trusted_reference'):
            if k in r:assets[r[k]]=sha(r[k])
        det=DET/'evaluation'/r['id'];rec=read(det/'record.json')
        assert rec['input_sha256']==sha(r['input']) and rec['protocol_sha256']==sha(DET/'protocol.json')
        assert sha(det/'score.npz')==rec['score_sha256']
        with np.load(det/'score.npz') as z:assert np.array_equal(mask(det/'calibrated.png'),z['score']>=cal['threshold'])
        baseline=BASE/('all250_detector_repair_cfg1_20261114' if r['group']=='materials' else 'mixed_windows_repair_cfg1_20261114')
        source=baseline/r['id'];br=read(source/'new.json');bp=read(baseline/'protocol.json')
        assert bp['settings']==oldp['settings'] and bp['adapter_sha256']==oldp['adapter_sha256']
        assert br['protocol_sha256']==sha(baseline/'protocol.json') and br['input_sha256']==sha(r['input'])
        assert sha(source/'new.png')==br['output_sha256'] and sha(source/'new_mask.png')==br['mask_sha256']
        assert br['actual_steps']==28
        a=rgb(source/'new.png');inp=rgb(r['input']);assert np.array_equal(a[~mask(source/'new_mask.png')],inp[~mask(source/'new_mask.png')])
        lineage[r['id']]=dict(detector_mask=str(det/'calibrated.png'),detector_mask_sha256=sha(det/'calibrated.png'),detector_record=str(det/'record.json'),detector_record_sha256=sha(det/'record.json'),baseline_output=str(source/'new.png'),baseline_output_sha256=br['output_sha256'],baseline_mask=str(source/'new_mask.png'),baseline_mask_sha256=br['mask_sha256'],baseline_record=str(source/'new.json'),baseline_record_sha256=sha(source/'new.json'),baseline_protocol=str(baseline/'protocol.json'),baseline_protocol_sha256=sha(baseline/'protocol.json'))
    p=dict(script_sha256=sha(__file__),analysis_script_sha256=sha(ROOT/'scripts/evaluation/analyze_eomt_full_repair_20261115.py'),parent_protocol_sha256=sha(PARENT/'evaluation_protocol.json'),adapter_path=oldp['adapter_path'],adapter_sha256=oldp['adapter_sha256'],settings=oldp['settings'],cases=rows,assets=assets,lineage=lineage,detector_protocol_sha256=sha(DET/'protocol.json'),detector_endpoint_sha256=training['endpoint_sha256'],calibration_sha256=sha(DET/'calibration.json'),threshold=cal['threshold'],calibration_sources=dp['calibration_sources'],assessment_sources=dp['assessment_sources'],shared_code_hashes={str(path):sha(path) for path in [ROOT/'scripts/evaluation/evaluate_sdxl_1024_20261111_v3.py',ROOT/'scripts/evaluation/evaluate_all_textures_20261112.py',ROOT/'src/photo_revival/restoration_inputs.py',ROOT/'src/photo_revival/training/diffusion_lora_trainer.py']},scope='User asks to connect full EoMT to repair.250material+8real;258 frozen calibrated automatic EoMT masks reused with verified score threshold, no GT masks or editing.258 fresh candidate repairs,258 matched verified baseline reuse;2 separate current-mask reproduction probes. No new training/threshold tuning/production replacement.',reproduction_probes=['material_tex037_v00_light','material_tex056_v00_dark'],visual_plan='Fixed6materials+8real;4stable-hash cases per tone;top5 relative damage regressions,top5 absolute normal harm,top5 absolute damage gains,top5 residual error;deduplicate. Native256 crops at maximum automatic mask union, independent of repair output.',statistics='Same-region case mean visible/all-damage MSE and trusted-normal MAE;light/dark,19source167cases,source-cluster bootstrap10000 seed20261115;pair counts and added/shared/removed visible SSE. Repeated29sources known-material development,not blind real GT.',training=False,production_changed=False)
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==p
    else:write(OUT/'protocol.json',p)
    ph=sha(OUT/'protocol.json')
    for r in rows:
        dest=OUT/r['id'];dest.mkdir(exist_ok=True);lin=lineage[r['id']]
        for name,source,h in [('new_mask.png',lin['detector_mask'],lin['detector_mask_sha256']),('old_mask.png',lin['baseline_mask'],lin['baseline_mask_sha256']),('old.png',lin['baseline_output'],lin['baseline_output_sha256'])]:
            if not (dest/name).exists():shutil.copyfile(source,dest/name)
            assert sha(dest/name)==h
        br=read(lin['baseline_record'])
        if not (dest/'old.json').exists():write(dest/'old.json',dict(br,arm='old',protocol_sha256=ph,reused=True,lineage=lin))
    write(OUT/'preparation.json',dict(passed=True,cases=258,material=250,real=8,reused_automatic_detector_masks=258,reused_baseline_repairs=258,settings_and_inputs_matched=True,uses_ground_truth_for_inference=False))
    return p,parent
def infer(pipe,emb,r,support,observed):
    inp=rgb(r['input']);original=Image.fromarray(inp);work,fitted=geometry.prepare_working_image(original,1024)
    wm=geometry.mask_to_working(Image.fromarray(support.astype('uint8')*255),fitted,work.size);selected=np.asarray(wm)>0;result=np.asarray(work).copy();observed.clear()
    if selected.any():
        with torch.inference_mode():
            latent=pipe(image=work,mask_image=wm,width=work.width,height=work.height,strength=.95,num_inference_steps=30,guidance_scale=1.,generator=torch.Generator('cuda').manual_seed(42),output_type='latent',**emb).images
            assert len(observed)==28 and set(observed)=={'torch.bfloat16'} and pipe.vae.dtype==torch.float32 and torch.isfinite(latent).all()
            decoded=pipe.vae.decode(latent.float()/pipe.vae.config.scaling_factor,return_dict=False)[0];assert torch.isfinite(decoded).all()
            raw=np.asarray(pipe.image_processor.postprocess(decoded,output_type='pil')[0]);result[selected]=raw[selected]
    restored=np.asarray(geometry.to_original(Image.fromarray(result),fitted,original.size));final=inp.copy();final[support]=restored[support]
    assert np.array_equal(final[~support],inp[~support])
    return final,dict(working_size=list(work.size),original_size=list(original.size),actual_steps=len(observed),working_selected_pixels=int(selected.sum()),original_selected_pixels=int(support.sum()))
def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p,parent=prepare();pipe,emb=load(parent,'new1024');observed=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,o:observed.append(str((o[0] if isinstance(o,tuple) else o.sample).dtype)))
    probe_dir=OUT/'reproduction';probe_dir.mkdir(exist_ok=True)
    for cid in p['reproduction_probes']:
        dest=probe_dir/cid;dest.mkdir(exist_ok=True);r=next(r for r in p['cases'] if r['id']==cid)
        if (dest/'record.json').exists():
            rec=read(dest/'record.json');assert rec['passed'] and rec['protocol_sha256']==sha(OUT/'protocol.json') and sha(dest/'output.png')==rec['output_sha256'];continue
        final,meta=infer(pipe,emb,r,mask(OUT/cid/'old_mask.png'),observed);Image.fromarray(final).save(dest/'output.png')
        passed=np.array_equal(final,rgb(OUT/cid/'old.png'))
        write(dest/'record.json',dict(passed=passed,protocol_sha256=sha(OUT/'protocol.json'),output_sha256=sha(dest/'output.png'),reference_sha256=sha(OUT/cid/'old.png'),max_abs_error=int(np.abs(final.astype('int16')-rgb(OUT/cid/'old.png').astype('int16')).max()),**meta))
        assert passed,'Baseline reproduction differs; preserve failure and stop before candidate batch'
        print('REPRODUCTION_PASSED',cid,flush=True)
    start=time.monotonic();fresh=0
    for i,r in enumerate(p['cases']):
        dest=OUT/r['id'];record=dest/'new.json'
        if record.exists():
            rec=read(record);assert rec['protocol_sha256']==sha(OUT/'protocol.json') and sha(dest/'new.png')==rec['output_sha256'];continue
        t=time.monotonic();support=mask(dest/'new_mask.png');final,meta=infer(pipe,emb,r,support,observed);Image.fromarray(final).save(dest/'new.png')
        write(record,dict(id=r['id'],arm='new',output_sha256=sha(dest/'new.png'),input_sha256=sha(r['input']),mask_sha256=sha(dest/'new_mask.png'),protocol_sha256=sha(OUT/'protocol.json'),reused=False,seconds=time.monotonic()-t,metrics=measure(final,r),**meta))
        fresh+=1;progress=dict(status='running',completed=i+1,total=258,case=r['id'],fresh_this_invocation=fresh,seconds=time.monotonic()-start,last_case_seconds=time.monotonic()-t)
        write(OUT/'execution.json',progress);print(json.dumps(progress),flush=True)
    hook.remove();del pipe,emb;gc.collect();torch.cuda.empty_cache()
    write(OUT/'execution.json',dict(status='inference_complete_pending_analysis',completed=258,total=258,reused_baseline=258,reproduction_probes=2))
    print('ALL_REPAIRS_COMPLETE',flush=True)
if __name__=='__main__':main()
