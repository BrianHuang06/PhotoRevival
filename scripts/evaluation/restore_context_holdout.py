"""Frozen-context detector to local1024 restoration on held-out development sources."""
from __future__ import annotations
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import time
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageOps,ImageFilter
import context_chain_verifier as context
import restore_candidate_ablation as legacy

ROOT=context.ROOT
OUT=ROOT/'artifacts/evaluations/context_holdout_repair_20260915'
MANIFEST=ROOT/'data/work/markedimages_v1/manifest.csv'
BASE=legacy.BASE
MODES=('raw','previous_safe','context_safe')
SEEDS=(42,123)
read,write,sha,image,stamp=context.read,context.write,context.sha,context.image,context.stamp
open_rgb,auto_box,metrics=legacy.open_rgb,legacy.auto_box,legacy.metrics

def rank(s):return hashlib.sha256(('context-holdout-20260915:'+s).encode()).hexdigest()

def manifest():
    with MANIFEST.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def excluded():
    ids=set();sources=set();groups=set();files={}
    def walk(x):
        if isinstance(x,dict):
            if isinstance(x.get('source_id'),str):sources.add(x['source_id'])
            if isinstance(x.get('content_group'),str):groups.add(x['content_group'])
            for y in x.values():walk(y)
        elif isinstance(x,list):
            for y in x:walk(y)
        elif isinstance(x,str):ids.update(re.findall(r'(?:clean_near|damaged_obvious)_\d{6}',x))
    # Include older experiments whose inputs only appear in samples/per_image JSON.
    for f in sorted((ROOT/'artifacts/evaluations').glob('*/*.json')):
        if f.parent==OUT:continue
        files[str(f)]=sha(f)
        with f.open(encoding='utf-8-sig') as stream:walk(json.load(stream))
    return ids,sources,groups,files

def normalized(row):
    im=ImageOps.exif_transpose(open_rgb(ROOT/'MarkedImages'/row['export_path']))
    if max(im.size)>1024:
        im=im.resize(tuple(max(1,round(v*1024/max(im.size))) for v in im.size),Image.Resampling.LANCZOS)
    return im

def scout():
    assert not (OUT/'protocol.json').exists(),'Experiment already frozen'
    ids,sources,groups,files=excluded();rows=manifest()
    remaining=[r for r in rows if r['split']!='test' and r['dataset_id'] not in ids and r['source_id'] not in sources and r['content_group'] not in groups]
    real=[r for r in remaining if r['dataset_class']=='damaged_obvious' and re.search('scratch|crack|fold|tear',r['damage_label_list'])]
    # Prioritize the original validation split, then fixed hash; this is eligibility
    # review before any detection, not selection for a favorable algorithm result.
    real=sorted(real,key=lambda r:(r['split']!='validation',rank(r['dataset_id'])))[:68]
    clean=sorted([r for r in remaining if r['dataset_class']=='clean_near' and r['split']=='validation'],key=lambda r:rank(r['dataset_id']))
    OUT.mkdir(parents=True,exist_ok=True)
    write(OUT/'source_scout.json',dict(excluded_ids=sorted(ids),excluded_sources=sorted(sources),excluded_groups=sorted(groups),
        prior_protocols=files,real_candidates=real,clean_candidates=clean,manual_masks=False))
    for start in range(0,len(real),12):
        sheet=Image.new('RGB',(1200,1005),'#eeeeea');d=ImageDraw.Draw(sheet)
        for i,r in enumerate(real[start:start+12]):
            x=(i%4)*300;y=(i//4)*335
            im=ImageOps.contain(normalized(r),(292,298));sheet.paste(im,(x+(300-im.width)//2,y+28))
            d.text((x+4,y+5),r['dataset_id']+' '+r['split'],fill='black')
        sheet.save(OUT/f'scout_{start//12+1}.jpg',quality=95)
    print(json.dumps(dict(excluded_ids=len(ids),excluded_sources=len(sources),remaining=len(remaining),real_candidates=len(real),clean_candidates=len(clean),real_ids=[r['dataset_id'] for r in real],clean_ids=[r['dataset_id'] for r in clean]),indent=2),flush=True)

def prepare():
    import joblib
    import psutil
    import torch
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline
    assert not (OUT/'protocol.json').exists(),'Preserve frozen experiment'
    assert not (OUT/'inputs').exists(),'Inspect incomplete preparation before retry'
    assert psutil.virtual_memory().available>11*2**30 and shutil.disk_usage(ROOT).free>5*2**30
    scout_data=read(OUT/'source_scout.json')
    real_notes={
        'damaged_obvious_000199':'Broad irregular light/dark deterioration in a group photo; broad-damage stress case, not a pure thin-scratch example.',
        'damaged_obvious_001117':'Visible pale surface-loss spot near the lower left and small marks; sky stamp is existing archival content, not labelled damage truth.',
        'damaged_obvious_000683':'Small diagonal light scratch over lower-left water; top horizontal line is a net/rope and must not be assumed to be a scratch.',
        'damaged_obvious_000774':'Multiple visible fine scratches and lower-border abrasion on dark portrait; selected before detector outputs.'}
    by_id={r['dataset_id']:r for r in scout_data['real_candidates']}
    selected=[dict(row=by_id[sid],kind='real',eligibility_note=note) for sid,note in real_notes.items()]
    release=context.parent.mixed.old.RELEASE
    with (release/'manifest.csv').open(encoding='utf-8-sig',newline='') as f:release_rows=list(csv.DictReader(f))
    # No approved validation targets remain globally unseen: all appeared in
    # historical LoRA evaluation. Keep test untouched and report this distinction.
    prior_protocol_text='\n'.join(f.read_text(encoding='utf-8-sig') for f in (ROOT/'artifacts/evaluations').glob('*/protocol.json') if f.parent!=OUT)
    prior_protocol_ids=set(re.findall(r'(?:clean_near|damaged_obvious)_\d{6}',prior_protocol_text))
    prior_protocol_sources=set(re.findall(r'"source_id"\s*:\s*"([^"\n]+)"',prior_protocol_text))
    available={r['source_id']:r for r in manifest() if r['dataset_class']=='clean_near' and r['split']=='validation'
        and r['dataset_id'] not in prior_protocol_ids and r['source_id'] not in prior_protocol_sources}
    pool=[r for r in release_rows if r['split']=='validation' and r['source_id'] in available]
    sources=sorted({r['source_id'] for r in pool},key=lambda sid:rank(available[sid]['dataset_id']))
    used=set()
    for width,polarity in [('thin','bright'),('thin','dark'),('thick','bright'),('thick','dark')]:
        sid=next(s for s in sources if s not in used);used.add(sid)
        r=min((r for r in pool if r['source_id']==sid),key=lambda r:rank(r['sample_id']))
        selected.append(dict(row=available[sid],pair=r,kind='synthetic',width_class=width,polarity=polarity))
    meta={r['sample_id']:read(release/r['metadata_path']) for r in pool}
    for style in ('light_abrasion','dark_emulsion_crack'):
        for _ in range(2):
            eligible=[r for r in pool if r['source_id'] not in used and meta[r['sample_id']]['degradation']['operation']['kind']==style]
            r=min(eligible,key=lambda r:rank(r['sample_id']));used.add(r['source_id'])
            selected.append(dict(row=available[r['source_id']],pair=r,kind='texture',style=style))
    assert len(selected)==12 and len({r['row']['source_id'] for r in selected})==12
    # Supplement the protocol audit with all historical top-level JSON records;
    # this catches older demos that did not have a protocol.json.
    tracked_ids=set();tracked_sources=set();history={}
    for f in sorted((ROOT/'artifacts/evaluations').glob('*/*.json')):
        if f.parent==OUT:continue
        text=f.read_text(encoding='utf-8-sig');history[str(f)]=sha(f)
        tracked_ids.update(re.findall(r'(?:clean_near|damaged_obvious)_\d{6}',text))
        tracked_sources.update(re.findall(r'"source_id"\s*:\s*"([^"\n]+)"',text))
    for s in selected:
        if s['kind']=='real':
            assert s['row']['dataset_id'] not in tracked_ids,s['row']['dataset_id']
            assert s['row']['source_id'] not in tracked_sources,s['row']['source_id']
        else:
            assert s['row']['dataset_id'] not in prior_protocol_ids
            assert s['row']['source_id'] not in prior_protocol_sources
    write(OUT/'source_review.json',dict(method='assistant_visual_photo_eligibility_only',manual_masks=False,manual_roi=False,
        reviewed_contact_sheet_candidates=68,full_size_reviewed=['001006','000683','001195','000199','001117','000774'],
        selected=selected,selection='4 globally unused real eligibility choices before detection; 4 width/polarity lines and 2+2 textures by fixed hash from detector-unused validation sources.',
        caveat='Synthetic backgrounds appeared in earlier LoRA evaluations; not globally new or a blind test. Not a random real-photo prevalence sample. No real pixel labels. Original test untouched.',historical_json_hashes=history))
    # Conservative near-duplicate screen against identifiable historical inputs.
    def phash(im):
        g=np.asarray(im.convert('L').resize((32,32),Image.Resampling.LANCZOS),np.float32)
        d=cv2.dct(g)[:8,:8];return (d>np.median(d.ravel()[1:])).ravel()
    all_rows={r['dataset_id']:r for r in manifest()};old_prints=[]
    for sid in sorted(tracked_ids & set(all_rows)):
        old_prints.append((sid,phash(open_rgb(ROOT/'MarkedImages'/all_rows[sid]['export_path']))))
    duplicate=[]
    for s in selected:
        row=s['row'];f=ROOT/'MarkedImages'/row['export_path'];bits=phash(open_rgb(f))
        compare_ids=tracked_ids if s['kind']=='real' else prior_protocol_ids
        best=min(((int(np.count_nonzero(bits!=b)),sid) for sid,b in old_prints if sid in compare_ids),default=(64,None))
        duplicate.append(dict(dataset_id=row['dataset_id'],nearest_historical_id=best[1],phash_hamming=best[0]))
        assert best[0]>4,('Near-duplicate needs review before inference',row['dataset_id'],best)
    write(OUT/'source_overlap_audit.json',dict(status='passed',samples=12,real_no_recorded_source_or_id_overlap=True,
        synthetic_no_detection_protocol_source_or_id_overlap=True,synthetic_previously_used_in_lora_evaluation=True,
        checked_historical_json_files=len(history),historical_image_fingerprints=len(old_prints),near_duplicates=duplicate,
        limitations='Recorded project inputs only; archive/provider overlap and base-model pretraining overlap are unknown. pHash screen is not exhaustive duplicate detection.'))
    oldsel=read(context.parent.OUT/'selection.json');newsel=read(context.OUT/'selection.json')
    assert sha(context.parent.OUT/'selection.json')==(context.parent.OUT/'selection.sha256').read_text().strip()
    assert sha(context.OUT/'selection.json')==(context.OUT/'selection.sha256').read_text().strip()
    for s in (oldsel,newsel):assert sha(s['model']['path'])==s['model']['sha256']
    old_classifier=joblib.load(oldsel['model']['path']);new_classifier=joblib.load(newsel['model']['path'])
    torch.set_num_threads(4);detector=context.parent.load_model('mixed')
    (OUT/'inputs').mkdir();samples=[];started=time.monotonic();file_hashes={}
    for choice in selected:
        row=choice['row'];kind=choice['kind'];sid=row['dataset_id']
        if kind=='synthetic':sid+='_'+choice['width_class']+'_'+choice['polarity']
        elif kind=='texture':sid=choice['pair']['sample_id']
        d=OUT/'inputs'/sid;d.mkdir();clean=truth=ignore=None
        if kind=='real':source=normalized(row)
        else:
            pair=choice['pair'];target=release/pair['clean_path'];file_hashes[str(target)]=sha(target)
            clean=open_rgb(target)
            if kind=='synthetic':
                clean=clean.convert('L').convert('RGB');seed=int(rank(sid)[:16],16)
                damaged,truth,ignore,layers=context.parent.mixed.line_pair(np.asarray(clean.convert('L')),seed,choice['width_class'],choice['polarity'])
                source=Image.fromarray(damaged).convert('RGB');np.savez_compressed(d/'segments.npz',layers=layers)
            else:
                source=open_rgb(release/pair['degraded_path']);truth=image(release/pair['mask_path'])>0;ignore=np.zeros_like(truth)
                for k in ('degraded_path','mask_path','metadata_path'):file_hashes[str(release/pair[k])]=sha(release/pair[k])
            assert source.size==clean.size
            np.testing.assert_array_equal(np.asarray(source)[~truth & ~ignore],np.asarray(clean)[~truth & ~ignore])
            clean.save(d/'clean_full.png');Image.fromarray(truth.astype(np.uint8)*255).save(d/'truth_full.png');Image.fromarray(ignore.astype(np.uint8)*255).save(d/'ignore_full.png')
        source.save(d/'source.png');gray=np.asarray(source.convert('L'))
        p,q=context.parent.previous.predict(detector,gray);raw=np.maximum(p,q)>=.4
        x,labels,names=context.parent.previous.features(gray,p,q,raw);extended,edges=context.context_features(gray,labels,x)
        old_score=old_classifier.predict_proba(x)[:,1] if len(x) else np.zeros(0)
        new_score=new_classifier.predict_proba(extended)[:,1] if len(x) else np.zeros(0)
        masks=dict(raw=raw,previous_safe=np.r_[False,old_score>=oldsel['thin_safe']][labels],
            context_safe=np.r_[False,new_score>=newsel['thresholds']['context_safe']][labels])
        np.savez_compressed(d/'detection.npz',p=p,q=q,x=x,extended=extended,labels=labels,edges=edges,old_score=old_score,new_score=new_score)
        box=auto_box(raw);crop=source.crop(box);crop.save(d/'crop_input.png');working,fit=Pipeline._prepare_working_image(crop,1024);working.save(d/'working_input.png')
        radius=math.ceil(4*max(source.size)/512);packed={}
        for mode,mask in masks.items():
            assert not np.any(mask&~raw)
            full=Image.fromarray(mask.astype(np.uint8)*255);full.save(d/f'{mode}_full_mask.png');wb=full.crop(box)
            gen=Pipeline._mask_to_working(full.filter(ImageFilter.MaxFilter(radius*2+1)).crop(box),fit,working.size)
            wb.save(d/f'{mode}_writeback.png');gen.save(d/f'{mode}_generation.png')
            Image.composite(Image.blend(crop,Image.new('RGB',crop.size,'#ef2341'),.55),crop,wb).save(d/f'{mode}_overlay.png')
            latent=cv2.resize((np.asarray(gen)>0).astype(np.uint8),(working.width//8,working.height//8),interpolation=cv2.INTER_NEAREST)
            coverage=cv2.resize(latent,(working.width,working.height),interpolation=cv2.INTER_NEAREST)>0
            wm=np.asarray(Pipeline._mask_to_working(wb,fit,working.size))>0
            assert np.all((np.asarray(gen)>0)[wm])
            packed[mode]=dict(writeback_path=str(d/f'{mode}_writeback.png'),generation_path=str(d/f'{mode}_generation.png'),
                writeback_pixels=int((np.asarray(wb)>0).sum()),latent_generation_pixels=int(latent.sum()),
                latent_writeback_coverage=float(coverage[wm].mean()) if wm.any() else None)
        clean_path=truth_path=ignore_path=None
        if clean is not None:
            clean.crop(box).save(d/'clean_crop.png');Image.fromarray(truth.astype(np.uint8)*255).crop(box).save(d/'truth_crop.png');Image.fromarray(ignore.astype(np.uint8)*255).crop(box).save(d/'ignore_crop.png')
            clean_path=str(d/'clean_crop.png');truth_path=str(d/'truth_crop.png');ignore_path=str(d/'ignore_crop.png')
        window=source.copy();ImageDraw.Draw(window).rectangle(box,outline='#f03252',width=3);window.save(d/'automatic_window.png')
        samples.append(dict(sample_id=sid,source_id=row['source_id'],dataset_id=row['dataset_id'],content_group=row['content_group'],original_split=row['split'],
            kind=kind,style=choice.get('style'),width_class=choice.get('width_class'),polarity=choice.get('polarity'),eligibility_note=choice.get('eligibility_note'),
            source_path=str(d/'source.png'),crop_input_path=str(d/'crop_input.png'),working_input_path=str(d/'working_input.png'),
            crop_box=box,source_size=list(source.size),working_size=list(working.size),fitted_size=list(fit),context_radius_original=radius,
            masks=packed,clean_path=clean_path,truth_path=truth_path,ignore_path=ignore_path,source_record=row,
            synthetic_seed=int(rank(sid)[:16],16) if kind=='synthetic' else None))
        source_file=ROOT/'MarkedImages'/row['export_path'];file_hashes[str(source_file)]=sha(source_file)
        print(f'Prepared {len(samples)}/12 {sid}; crop {box}; writeback '+str({k:v['writeback_pixels'] for k,v in packed.items()}),flush=True)
    del detector,old_classifier,new_classifier
    runtime=read(context.parent.mixed.OUT/'mixed/runtime.json')
    deps=[Path(__file__),Path(legacy.__file__),Path(context.__file__),Path(context.parent.__file__),Path(context.parent.previous.__file__),
        Path(context.parent.mixed.__file__),Path(context.parent.mixed.old.__file__),Path(context.parent.detector.__file__),
        ROOT/'src/photo_revival/two_stage_restoration.py',context.parent.detector.CHECKPOINT,
        context.parent.detector.MODEL_DIR/'detection_models/networks.py',context.parent.detector.MODEL_DIR/'detection_models/antialiasing.py',
        Path(runtime['checkpoint']['path']),Path(oldsel['model']['path']),Path(newsel['model']['path']),
        context.OUT/'selection.json',context.parent.OUT/'selection.json',OUT/'source_review.json',OUT/'source_overlap_audit.json',OUT/'source_scout.json',MANIFEST]
    deps+=list(BASE.rglob('*.fp16.safetensors'))+list(BASE.rglob('*.json'))+list(BASE.rglob('merges.txt'))
    file_hashes.update({str(f):sha(f) for f in deps});file_hashes.update({str(f):sha(f) for f in (OUT/'inputs').rglob('*') if f.is_file()})
    protocol=dict(experiment=OUT.name,samples=samples,modes=list(MODES),seeds=list(SEEDS),planned_results=72,file_hashes=file_hashes,
        detector=dict(backbone='frozen mixed A',candidate_threshold=.4,old_safe=oldsel['thin_safe'],context_safe=newsel['thresholds']['context_safe'],training_calls=0),
        repair=dict(base=str(BASE),lora=False,swinir=False,prompt='restored old photo, repaired, clean, no scratches',working_long_side=1024,steps=30,effective_steps=22,strength=.75,guidance=7.5),
        window='Unchanged historical auto_box(raw): square <=512, stride64, ignore outer3% in selection count; ties center then top-left. Same window for all modes/seeds; one window only, not whole-photo repair.',
        generation='Dilate each full mask by ceil(4*max(source.size)/512), crop common window, transform to 1024; hard writeback only through unexpanded branch mask.',
        rng='Reset CUDA generator to seed before every cell; equal initial noise, mask conditioning differs.',
        eligibility='Photo-level assistant visual eligibility before detection; never manual masks/coordinates. Synthetic source selection by fixed hash; all original test untouched.',
        stop_rule='Exactly 72 cells; no threshold tuning, sample replacement or automatic failed-cell retry. Empty masks pass through.',
        limits=dict(start_available_ram_GiB=11,stop_available_ram_GiB=6,free_disk_GiB=5,gpu_allocator_fraction=.9),
        preflight=dict(available_ram_GiB=psutil.virtual_memory().available/2**30,free_disk_GiB=shutil.disk_usage(OUT).free/2**30),
        preparation_seconds=time.monotonic()-started,
        metrics='Synthetic common-window MSE against pre-injection image, all known damage including misses, normal outside injection, full-window; real qualitative only.',
        limitations=['Small development-source holdout, not blinded external test or statistical confirmation.',
            'Real photo IDs/sources absent from historical top-level experiment JSON. Synthetic IDs/sources absent from prior detection protocols but present in old LoRA evaluations; not globally new.',
            'Providers and base-model pretraining may overlap.',
            'Texture files may have been used on other training backgrounds. Pre-injection targets may contain old damage.',
            'Two seeds are stability probes, not independent photos. No verified real pixel truth or human ratings.',
            'Four real examples include broad deterioration, spot loss and minor scratches; not all are pure scratches. Automatic crop may miss their visible damage.',
            'Lower changed-pixel count is not equivalent to better restoration. Masks can only delete first-stage candidates.'])
    shutil.copyfile(__file__,OUT/'experiment_script_snapshot.py');write(OUT/'protocol.json',protocol)
    (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'),encoding='ascii');write(OUT/'status.json',dict(status='prepared',completed=0,total=72))
    print('Frozen 12 photos x 3 masks x 2 seeds = 72 results. '+str(protocol['preflight']),flush=True)

def verify():
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    for f,h in p['file_hashes'].items():assert sha(f)==h,f'Frozen dependency changed: {f}'
    return p

def run():
    import gc
    import threading
    import psutil
    import torch
    from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline
    p=verify();total=p['planned_results'];results=read(OUT/'records.json') if (OUT/'records.json').exists() else []
    for r in results:
        assert r['status']=='ok','Inspect recorded failure; no automatic retry'
        assert r['protocol_sha256']==sha(OUT/'protocol.json')
        for k in ('raw','roi','final'):
            if r.get(k+'_path'):assert sha(r[k+'_path'])==r[k+'_sha256']
    done={(r['sample_id'],r['mode'],r['seed']) for r in results}
    pending=[(s,m,seed) for s in p['samples'] for seed in SEEDS for m in MODES if (s['sample_id'],m,seed) not in done]
    if not pending:print('All fixed cells complete; no rerun.',flush=True);return
    assert torch.cuda.is_available(),'Local CUDA GPU required'
    if psutil.virtual_memory().available<11*2**30 or shutil.disk_usage(OUT).free<5*2**30:raise RuntimeError('Insufficient RAM/disk before model load')
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.9,0);torch.cuda.reset_peak_memory_stats()
    stop=threading.Event();process=psutil.Process()
    resource=dict(min_available_ram_GiB=psutil.virtual_memory().available/2**30,max_process_rss_GiB=0.,device=torch.cuda.get_device_name(),torch_version=str(torch.__version__),downloads=False)
    def monitor():
        while not stop.is_set():
            resource['min_available_ram_GiB']=min(resource['min_available_ram_GiB'],psutil.virtual_memory().available/2**30)
            resource['max_process_rss_GiB']=max(resource['max_process_rss_GiB'],process.memory_info().rss/2**30)
            stop.wait(.5)
    thread=threading.Thread(target=monitor,daemon=True);thread.start();pipeline=Pipeline(str(BASE),None,device='cuda')
    try:
        started=time.monotonic();pipeline.load_sdxl();pipe=pipeline.sdxl_pipe;pipe.set_progress_bar_config(disable=True)
        assert type(pipe.unet).__name__=='UNet2DConditionModel' and pipe.unet.config.in_channels==9
        resource['model_load_seconds']=time.monotonic()-started
        print(f'Local SDXL loaded in {resource["model_load_seconds"]:.1f}s; {len(pending)} cells pending',flush=True)
        for s,mode,seed in pending:
            if psutil.virtual_memory().available<6*2**30 or shutil.disk_usage(OUT).free<5*2**30:raise RuntimeError('Stopped before next cell for RAM/disk headroom')
            sid=s['sample_id'];d=OUT/'predictions'/sid/f'{mode}_seed{seed}';d.mkdir(parents=True,exist_ok=True)
            assert not any(d.iterdir()),f'Unrecorded output exists: {d}'
            started=time.monotonic();torch.cuda.reset_peak_memory_stats()
            record=dict(sample_id=sid,source_id=s['source_id'],kind=s['kind'],mode=mode,seed=seed,status='running',protocol_sha256=sha(OUT/'protocol.json'),crop_box=s['crop_box'])
            write(OUT/'status.json',dict(status='running',completed=len(results),total=total,current=dict(sample_id=sid,mode=mode,seed=seed)))
            try:
                source=open_rgb(s['source_path']);crop=open_rgb(s['crop_input_path']);work=open_rgb(s['working_input_path'])
                mask=Image.open(s['masks'][mode]['writeback_path']).convert('L');workmask=Image.open(s['masks'][mode]['generation_path']).convert('L')
                clean=open_rgb(s['clean_path']) if s['clean_path'] else None;truth=image(s['truth_path'])>0 if s['truth_path'] else None;ignore=image(s['ignore_path'])>0 if s['ignore_path'] else None
                writeback=np.asarray(mask)>0;steps=[];decodes=[]
                if writeback.any():
                    assert s['masks'][mode]['latent_generation_pixels']>0
                    def callback(_pipe,index,timestep,values):
                        finite=bool(torch.isfinite(values['latents']).all());steps.append(dict(index=index,timestep=float(timestep),finite=finite))
                        if not finite:raise FloatingPointError('Non-finite denoising latent')
                        if psutil.virtual_memory().available<6*2**30:raise RuntimeError('RAM floor reached during inference')
                        return {}
                    def decode_hook(_module,_args,output):
                        finite=bool(torch.isfinite(output).all());decodes.append(dict(shape=list(output.shape),finite=finite))
                        if not finite:raise FloatingPointError('Non-finite VAE decode')
                    generator=torch.Generator('cuda').manual_seed(seed)
                    record['initial_rng_sha256']=hashlib.sha256(generator.get_state().cpu().numpy().tobytes()).hexdigest()
                    hook=pipe.vae.decoder.register_forward_hook(decode_hook)
                    try:
                        raw=pipe(image=work,mask_image=workmask,prompt=p['repair']['prompt'],strength=p['repair']['strength'],guidance_scale=p['repair']['guidance'],num_inference_steps=p['repair']['steps'],generator=generator,width=work.width,height=work.height,callback_on_step_end=callback).images[0].convert('RGB')
                    finally:hook.remove();pipe.maybe_free_model_hooks();torch.cuda.empty_cache()
                    assert len(steps)==22==pipe.num_timesteps and decodes and raw.size==work.size
                    projected=raw.crop((0,0,*s['fitted_size'])).resize(crop.size,Image.Resampling.LANCZOS)
                    roi=Image.composite(projected,crop,mask);raw.save(d/'raw.png')
                    record.update(raw_path=str(d/'raw.png'),raw_sha256=sha(d/'raw.png'),passthrough=False)
                else:roi=crop.copy();record.update(raw_path=None,passthrough=True,passthrough_reason='empty automatic mask')
                final=source.copy();final.paste(roi,s['crop_box'][:2]);fullmask=Image.new('L',source.size);fullmask.paste(mask,s['crop_box'][:2]);outside=np.asarray(fullmask)==0
                np.testing.assert_array_equal(np.asarray(final)[outside],np.asarray(source)[outside])
                for k,im in [('roi',roi),('final',final)]:im.save(d/f'{k}.png');record[k+'_path']=str(d/f'{k}.png');record[k+'_sha256']=sha(d/f'{k}.png')
                record.update(status='ok',scores=metrics(roi,crop,clean,truth,ignore,writeback),input_control_scores=metrics(crop,crop,clean,truth,ignore,np.zeros_like(writeback)),
                    effective_steps=len(steps),denoising_steps=steps,decode_tiles=decodes,outside_writeback_identical=True,elapsed_seconds=time.monotonic()-started,
                    peak_cuda_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_cuda_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,available_ram_GiB=psutil.virtual_memory().available/2**30)
                del source,crop,work,mask,workmask,clean,truth,ignore,roi,final,fullmask,outside
                if not record['passthrough']:del raw,projected,generator
                gc.collect()
            except Exception as exc:
                record.update(status='failed',error_type=type(exc).__name__,error=str(exc),elapsed_seconds=time.monotonic()-started);results.append(record);write(OUT/'records.json',results)
                write(OUT/'status.json',dict(status='stopped',completed=sum(r['status']=='ok' for r in results),total=total,error=record));raise
            results.append(record);write(OUT/'records.json',results);write(OUT/'status.json',dict(status='running',completed=len(results),total=total))
            print(f'[{len(results)}/{total}] {sid} {mode} seed{seed}: {record["elapsed_seconds"]:.1f}s; GPU {record["peak_cuda_allocated_GiB"]:.2f} GiB; RAM free {record["available_ram_GiB"]:.2f} GiB',flush=True)
        assert len(results)==total;write(OUT/'status.json',dict(status='complete',completed=total,total=total,diffusion_calls=sum(not r['passthrough'] for r in results)))
    finally:
        pipeline.cleanup();stop.set();thread.join(timeout=2);resource['recorded_cells']=len(results);resource['successful_cells']=sum(r['status']=='ok' for r in results);write(OUT/'resources.json',resource)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('scout','prepare','run'))
    globals()[p.parse_args().action]()
