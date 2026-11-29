"""User-authorized full synthetic-mask diagnosis; original detector untouched."""
from pathlib import Path
import json,time,html
import numpy as np
import torch
from PIL import Image,ImageDraw
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol
from scripts.evaluation.evaluate_sdxl_1024_20261111_v3 import load
from scripts.evaluation.evaluate_supervision_recipe_20261111_v2 import rgb,mask,metrics,aggregate,paired_comparison

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/texture_fullmask1024_20261111'
AUTO=ROOT/'artifacts/evaluations/texture_restore1024_20261111'
DATA=Path('D:/PhotoRevivalData/datasets/sdxl_texture_validation_1024_20261111')

def evaluation_row(r):
    # Identical metric regions for input, automatic and full-mask outputs.
    return dict(r,automatic=r['full_coverage_condition'],repair=r['full_coverage_repair'],protect=r['full_coverage_protect'])

def prepare(rows):
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():return verify_protocol(OUT/'protocol.json')
    old=verify_protocol(AUTO/'protocol.json')
    p={k:old[k] for k in ['config','budget','training_protocol_sha256','method_check']}
    p.update(authorization='User: diagnose repair capability using complete synthetic damage mask, excluding detector misses',
        release=str(DATA),training=False,production_changed=False,
        evaluation=dict(resolution=1024,strength=.95,planned_steps=30,actual_steps=28,guidance=7.5,seed=42,
            damaged_cases=87,identity_passthrough=29,arm='same new1024 LoRA final endpoint',
            mask='Saved alpha support dilated by9x9 square (4px margin), intersect trusted region; includes100% alpha and effective damage',
            writeback='Only full diagnostic mask; unchanged outside',comparison='Prior automatic outputs, exact same inputs/model/settings',
            metrics='All three arms recomputed on common full-mask repair/protect regions; all-damage and all-normal unchanged definitions'),
        caveats='Oracle synthetic-mask diagnosis, not detector capability, deployment or blind test. Same development sources and shared texture donors.',
        implementation_hashes=dict(old['implementation_hashes']),data_hashes=dict(old['data_hashes']))
    p['implementation_hashes'][str(Path(__file__).resolve())]=sha(__file__)
    for r in rows:
        record=AUTO/'cases'/r['id']/'record.json';output=record.parent/'restored.png'
        assert read(record)['output_sha256']==sha(output)
        p['data_hashes'][str(record)]=sha(record);p['data_hashes'][str(output)]=sha(output)
    write(OUT/'protocol.json',p);return verify_protocol(OUT/'protocol.json')

def main():
    rows=read(DATA/'validation.json');assert len(rows)==116
    for r in rows:
        assert all(sha(r[k])==h for k,h in r['hashes'].items())
        full=mask(r['full_coverage_condition']);support=mask(r['alpha_support']);effective=mask(r['effective_damage'])
        assert not np.any(support&~full) and not np.any(effective&~full)
        assert np.array_equal(mask(r['full_coverage_repair']),full&effective)
        if r['kind']=='identity':assert not full.any() and np.array_equal(rgb(r['input']),rgb(r['target']))
    p=prepare(rows);write(OUT/'coverage_verification.json',dict(passed=True,damaged_cases=87,alpha_support_coverage=1.,effective_damage_coverage=1.,margin_pixels=4))
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    write(OUT/'execution.json',dict(status='running',completed=0,total=116,inference_cases=87))
    pipe,embeddings=load(p,'new1024');observed=[]
    hook=pipe.unet.register_forward_hook(lambda m,a,r:observed.append(str((r[0] if isinstance(r,tuple) else r.sample).dtype)))
    started=time.monotonic();calls=0
    with torch.inference_mode():
        for i,r in enumerate(rows):
            dest=OUT/'cases'/r['id'];dest.mkdir(parents=True,exist_ok=True)
            if (dest/'record.json').exists():
                rec=read(dest/'record.json');assert rec['output_sha256']==sha(dest/'restored.png') and rec['protocol_sha256']==sha(OUT/'protocol.json');continue
            inp=rgb(r['input']);full=mask(r['full_coverage_condition']);output=inp.copy();observed.clear();begin=time.monotonic()
            if full.any():
                latent=pipe(image=Image.fromarray(inp),mask_image=Image.fromarray(full.astype(np.uint8)*255),width=1024,height=1024,
                    strength=.95,num_inference_steps=30,guidance_scale=7.5,generator=torch.Generator('cuda').manual_seed(42),output_type='latent',**embeddings).images
                assert len(observed)==28 and set(observed)=={'torch.bfloat16'} and pipe.vae.dtype==torch.float32 and torch.isfinite(latent).all()
                decoded=pipe.vae.decode(latent.float()/pipe.vae.config.scaling_factor,return_dict=False)[0];assert torch.isfinite(decoded).all()
                raw=np.asarray(pipe.image_processor.postprocess(decoded,output_type='pil')[0]);output[full]=raw[full];calls+=1
            assert np.array_equal(output[~full],inp[~full]);Image.fromarray(output).save(dest/'restored.png')
            write(dest/'record.json',dict(id=r['id'],source=r['source'],kind=r['kind'],output_sha256=sha(dest/'restored.png'),
                input_sha256=sha(r['input']),mask_sha256=sha(r['full_coverage_condition']),protocol_sha256=sha(OUT/'protocol.json'),
                actual_steps=len(observed),seconds=time.monotonic()-begin,outside_mask_changes=0,metrics=metrics(output,evaluation_row(r))))
            write(OUT/'execution.json',dict(status='running',completed=i+1,total=116,inference_cases_completed=calls,seconds=time.monotonic()-started))
            if (i+1)%4==0:print('Full mask',i+1,'/116;',calls,'inferences;',round(time.monotonic()-started),'s',flush=True)
    hook.remove();del pipe;torch.cuda.empty_cache()
    records={a:[] for a in ['input','automatic','full']};means={};sources={};inferences=0
    for r in rows:
        dest=OUT/'cases'/r['id'];rec=read(dest/'record.json');out=rgb(dest/'restored.png');inp=rgb(r['input']);full=mask(r['full_coverage_condition'])
        assert rec['output_sha256']==sha(dest/'restored.png') and np.array_equal(out[~full],inp[~full])
        assert rec['actual_steps']==(28 if full.any() else 0);inferences+=int(full.any())
        er=evaluation_row(r);computed=metrics(out,er)
        for k,v in computed.items():assert (v is None and rec['metrics'][k] is None) or (v is not None and abs(v-rec['metrics'][k])<1e-8)
        auto=rgb(AUTO/'cases'/r['id']/'restored.png')
        for arm,pixels in [('input',inp),('automatic',auto),('full',out)]:records[arm].append(dict(id=r['id'],source=r['source'],kind=r['kind'],metrics=metrics(pixels,er)))
    for arm,rr in records.items():sources[arm],means[arm]=aggregate(rr)
    summary=dict(means=means,comparisons={a:paired_comparison(sources['full'],sources[a]) for a in ['input','automatic']},
        per_kind={k:{a:aggregate([r for r in rr if r['kind']==k])[1] for a,rr in records.items()} for k in sorted({r['kind'] for r in rows})},
        common_metric_regions='Full diagnostic repair/protect regions for every arm; do not compare selected-region numbers with prior automatic-region report',
        protocol_sha256=sha(OUT/'protocol.json'),visual_review_pending=True,production_changed=False)
    write(OUT/'metrics_summary.json',summary);write(OUT/'case_metrics.json',records)
    write(OUT/'verification.json',dict(passed=True,outputs=116,diffusion_inferences=inferences,identity_passthrough=29,
        complete_damage_coverage=True,metrics_recomputed=True,outside_mask_changes=0,protocol_sha256=sha(OUT/'protocol.json')))
    for sid in sorted({r['dataset_id'] for r in rows}):
        subset=[r for r in rows if r['dataset_id']==sid and r['kind']!='identity'];canvas=Image.new('RGB',(2048,1656),'white');draw=ImageDraw.Draw(canvas)
        for i,r in enumerate(subset):
            paths=[r['target'],r['input'],AUTO/'cases'/r['id']/'restored.png',OUT/'cases'/r['id']/'restored.png']
            for j,(path,label) in enumerate(zip(paths,['Reference','Input','Automatic mask','Full synthetic mask'])):
                canvas.paste(Image.open(path).convert('RGB').resize((504,504)),(j*512,i*552));draw.text((j*512+4,i*552+512),r['kind']+' '+label,fill='black')
        canvas.save(OUT/(sid+'_comparison.jpg'),quality=96)
    write(OUT/'execution.json',dict(status='computed_visual_review_pending',completed=116,total=116,inference_cases_completed=87))
    print(json.dumps(summary['means']),flush=True)

if __name__=='__main__':main()
