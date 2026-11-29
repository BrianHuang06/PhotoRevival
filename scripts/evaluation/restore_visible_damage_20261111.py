"""Only repair conspicuous synthetic damage, defined before seeing model outputs."""
from pathlib import Path
import json,time
import numpy as np
import torch
from PIL import Image,ImageDraw
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol
from scripts.evaluation.evaluate_sdxl_1024_20261111_v3 import load
from scripts.evaluation.evaluate_supervision_recipe_20261111_v2 import rgb,mask,aggregate

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/visible_damage1024_20261111'
DATA=Path('D:/PhotoRevivalData/datasets/sdxl_texture_validation_1024_20261111')
AUTO=ROOT/'artifacts/evaluations/texture_restore1024_20261111'
FULL=ROOT/'artifacts/evaluations/texture_fullmask1024_exact_20261111'
THRESHOLD=24

def measure(output,r):
    target=rgb(r['target']).astype(np.float64);inp=rgb(r['input']).astype(np.float64)
    selected=mask(OUT/'masks'/r['id']/'mask.png');effective=mask(r['effective_damage']);alpha=mask(r['alpha_support']);trust=mask(r['trusted_reference'])
    diff=output.astype(np.float64)-target
    def mean(region,power=2):return float((np.abs(diff[region])**power).mean()) if region.any() else None
    return dict(visible_damage_mse=mean(selected),all_damage_mse=mean(effective),
        faint_damage_mse=mean(effective&~selected),normal_mae=mean(~alpha&trust,1),
        outside_selected_mae_to_input=float(np.abs(output.astype(np.float64)-inp)[~selected].mean()))

def compare(left,right):
    result={};rng=np.random.default_rng(20261111)
    for key in sorted({k for s in left.values() for k in s}):
        sources=sorted(s for s in left if key in left[s] and s in right and key in right[s])
        if not sources:continue
        a=np.array([left[s][key] for s in sources]);b=np.array([right[s][key] for s in sources]);delta=a-b
        indices=rng.integers(0,len(sources),size=(5000,len(sources)));ci=np.quantile(delta[indices].mean(1),[.025,.975])
        result[key]=dict(left_mean=float(a.mean()),right_mean=float(b.mean()),difference=float(delta.mean()),
            percent_change=float((a.mean()/b.mean()-1)*100) if b.mean() else None,
            paired_source_bootstrap95=ci.tolist(),sources=len(sources),improved_sources=int((delta<0).sum()))
    return result

def prepare(rows):
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():return verify_protocol(OUT/'protocol.json')
    old=verify_protocol(AUTO/'protocol.json')
    p={k:old[k] for k in ['config','budget','training_protocol_sha256','method_check']}
    p.update(authorization='User: mark only obvious synthetic scratches, exclude faint texture, then repair',
        release=str(DATA),training=False,production_changed=False,
        evaluation=dict(resolution=1024,strength=.95,planned_steps=30,actual_steps=28,guidance=7.5,seed=42,
            mask='max absolute RGB(input-target)>=24 AND original alpha support AND trusted reference; no dilation or morphology',
            threshold=24,threshold_selection='Compared16/24/32 area statistics and visually inspected3 input/mask overlays BEFORE model inference; froze24',
            semantics='Operational contrast-based conspicuous-damage mask; includes conspicuous wear/specks, not manual morphology labels or all-damage coverage',
            comparisons='same inputs; recompute input/automatic/full-alpha/new-visible outputs over identical visible and all-damage regions',
            outside_mask='Strict original-input writeback; faint residual texture intentionally preserved'),
        implementation_hashes=dict(old['implementation_hashes']),data_hashes=dict(old['data_hashes']))
    p['implementation_hashes'][str(Path(__file__).resolve())]=sha(__file__)
    stats=[]
    for r in rows:
        assert all(sha(r[k])==h for k,h in r['hashes'].items())
        inp=rgb(r['input']);target=rgb(r['target']);alpha=mask(r['alpha_support']);trust=mask(r['trusted_reference'])
        delta=np.abs(inp.astype(np.int16)-target.astype(np.int16)).max(2)
        selected=(delta>=THRESHOLD)&alpha&trust;assert not np.any(selected&(delta<24))
        folder=OUT/'masks'/r['id'];folder.mkdir(parents=True,exist_ok=True)
        Image.fromarray(selected.astype(np.uint8)*255).save(folder/'mask.png')
        overlay=inp.copy();overlay[selected]=np.rint(.35*inp[selected]+.65*np.array([255,35,35])).astype(np.uint8)
        Image.fromarray(overlay).save(folder/'overlay.png')
        p['data_hashes'][str(folder/'mask.png')]=sha(folder/'mask.png')
        stats.append(dict(id=r['id'],kind=r['kind'],selected_pixels=int(selected.sum()),old_alpha_pixels=int(alpha.sum()),
            excluded_alpha_pixels=int((alpha&~selected).sum()),min_selected_delta=int(delta[selected].min()) if selected.any() else None))
        for parent in [AUTO,FULL]:
            record=parent/'cases'/r['id']/'record.json';output=record.parent/'restored.png'
            assert read(record)['output_sha256']==sha(output);p['data_hashes'][str(record)]=sha(record);p['data_hashes'][str(output)]=sha(output)
    write(OUT/'mask_stats.json',stats)
    p['data_hashes'][str(OUT/'mask_stats.json')]=sha(OUT/'mask_stats.json')
    write(OUT/'mask_verification.json',dict(passed=True,threshold=24,no_expansion=True,no_selected_pixel_below_threshold=True,
        damaged_cases=87,nonempty_masks=sum(r['selected_pixels']>0 for r in stats),
        old_alpha_median_percent=float(np.median([r['old_alpha_pixels']/1024**2*100 for r in stats if r['kind']!='identity'])),
        new_visible_median_percent=float(np.median([r['selected_pixels']/1024**2*100 for r in stats if r['kind']!='identity']))))
    write(OUT/'protocol.json',p);return verify_protocol(OUT/'protocol.json')

def main():
    rows=read(DATA/'validation.json');p=prepare(rows)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    pipe,embeddings=load(p,'new1024');observed=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,r:observed.append(str((r[0] if isinstance(r,tuple) else r.sample).dtype)))
    started=time.monotonic();calls=0
    for i,r in enumerate(rows):
        dest=OUT/'cases'/r['id'];dest.mkdir(parents=True,exist_ok=True)
        if (dest/'record.json').exists():
            rec=read(dest/'record.json');assert rec['output_sha256']==sha(dest/'restored.png') and rec['protocol_sha256']==sha(OUT/'protocol.json');continue
        inp=rgb(r['input']);selected=mask(OUT/'masks'/r['id']/'mask.png');output=inp.copy();observed.clear();begin=time.monotonic()
        with torch.inference_mode():
            if selected.any():
                latent=pipe(image=Image.fromarray(inp),mask_image=Image.fromarray(selected.astype(np.uint8)*255),width=1024,height=1024,
                    strength=.95,num_inference_steps=30,guidance_scale=7.5,generator=torch.Generator('cuda').manual_seed(42),output_type='latent',**embeddings).images
                assert len(observed)==28 and set(observed)=={'torch.bfloat16'} and pipe.vae.dtype==torch.float32 and torch.isfinite(latent).all()
                decoded=pipe.vae.decode(latent.float()/pipe.vae.config.scaling_factor,return_dict=False)[0];assert torch.isfinite(decoded).all()
                raw=np.asarray(pipe.image_processor.postprocess(decoded,output_type='pil')[0]);output[selected]=raw[selected];calls+=1
        assert np.array_equal(output[~selected],inp[~selected]);Image.fromarray(output).save(dest/'restored.png')
        write(dest/'record.json',dict(id=r['id'],source=r['source'],kind=r['kind'],output_sha256=sha(dest/'restored.png'),
            input_sha256=sha(r['input']),mask_sha256=sha(OUT/'masks'/r['id']/'mask.png'),protocol_sha256=sha(OUT/'protocol.json'),
            actual_steps=len(observed),seconds=time.monotonic()-begin,outside_selected_changes=0,metrics=measure(output,r)))
        write(OUT/'execution.json',dict(status='running',completed=i+1,total=116,inferences=calls,seconds=time.monotonic()-started))
        if (i+1)%4==0:print('Visible-mask',i+1,'/116;',calls,'inferences;',round(time.monotonic()-started),'s',flush=True)
    hook.remove();del pipe;torch.cuda.empty_cache()
    records={a:[] for a in ['input','automatic','full_alpha','visible']};means={};sources={};calls=0
    for r in rows:
        dest=OUT/'cases'/r['id'];rec=read(dest/'record.json');inp=rgb(r['input']);out=rgb(dest/'restored.png');selected=mask(OUT/'masks'/r['id']/'mask.png')
        assert rec['output_sha256']==sha(dest/'restored.png') and np.array_equal(inp[~selected],out[~selected]);assert rec['actual_steps']==(28 if selected.any() else 0);calls+=int(selected.any())
        mm=measure(out,r)
        for k,v in mm.items():assert (v is None and rec['metrics'][k] is None) or (v is not None and abs(v-rec['metrics'][k])<1e-8)
        for arm,pixels in [('input',inp),('automatic',rgb(AUTO/'cases'/r['id']/'restored.png')),('full_alpha',rgb(FULL/'cases'/r['id']/'restored.png')),('visible',out)]:
            records[arm].append(dict(id=r['id'],source=r['source'],kind=r['kind'],metrics=measure(pixels,r)))
    for a,rr in records.items():sources[a],means[a]=aggregate(rr)
    summary=dict(means=means,comparisons={a:compare(sources['visible'],sources[a]) for a in ['input','automatic','full_alpha']},
        per_kind={k:{a:aggregate([r for r in rr if r['kind']==k])[1] for a,rr in records.items()} for k in sorted({r['kind'] for r in rows})},
        metric_scope='Same contrast>=24 region for visible MSE in every arm; original effective region for all-damage MSE. Faint residual is not meant to be repaired.',
        visual_review_pending=True,protocol_sha256=sha(OUT/'protocol.json'))
    write(OUT/'metrics_summary.json',summary);write(OUT/'case_metrics.json',records)
    write(OUT/'verification.json',dict(passed=True,outputs=116,inferences=calls,identity_passthrough=29,metrics_recomputed=True,
        outside_selected_changes=0,faint_texture_outside_selected_unchanged=True,protocol_sha256=sha(OUT/'protocol.json')))
    for sid in sorted({r['dataset_id'] for r in rows}):
        rr=[r for r in rows if r['dataset_id']==sid and r['kind']!='identity'];c=Image.new('RGB',(2048,1656),'white');draw=ImageDraw.Draw(c)
        for i,r in enumerate(rr):
            for j,(path,label) in enumerate(zip([r['target'],r['input'],FULL/'cases'/r['id']/'restored.png',OUT/'cases'/r['id']/'restored.png'],['Reference','Input','All alpha mask','Visible-only mask'])):
                c.paste(Image.open(path).convert('RGB').resize((504,504)),(j*512,i*552));draw.text((j*512+4,i*552+512),r['kind']+' '+label,fill='black')
        c.save(OUT/(sid+'_comparison.jpg'),quality=96)
    write(OUT/'execution.json',dict(status='computed_visual_review_pending',completed=116,total=116,inferences=calls))
    print(json.dumps(means),flush=True)

if __name__=='__main__':main()
