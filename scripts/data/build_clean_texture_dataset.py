"""Build a clean-source release with only existing local scratch textures, no noise."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import random
import shutil
import time
import cv2
import numpy as np
import psutil
from PIL import Image, ImageOps, ImageDraw
from prepare_clean_texture_release import ROOT, SOURCE, TEXTURES, sha, write

AUDIT=ROOT/'artifacts/dataset_audits/clean_texture_20260917'
OUT=ROOT/'data/work/clean_texture_scratch_v1'
LEVELS={'light':0.40,'medium':0.70,'heavy':1.00}
TEXTURE_NAMES=['009.jpg','018.jpg','035.jpg','048.jpg','109.jpg','116.jpg','179.jpg','181.jpg','185.jpg','240.jpg']
EXCLUSIONS={
    'lrp_img39.jpg':'existing_large_emulsion_loss_and_stains',
    'lrp_img41.jpg':'existing_scratches_stains_and_torn_edges',
    'lrp_img49.jpg':'severe_blur_and_resampling_artifacts',
    'lrp_img53.jpg':'severe_target_blur',
    'lrp_img94.jpg':'widespread_existing_surface_damage',
    'lrp_img96.jpg':'visible_Henry_Ford_watermark',
    'lrp_img105.jpg':'existing_crossing_scratches_and_coarse_reproduction',
    'lrp_img118.jpg':'severe_target_blur',
    'lrp_img165.jpg':'composite_image_and_coarse_print_halftone',
    'lrp_img181.jpg':'severe_target_blur',
    'lrp_img190.jpg':'severe_target_blur_at_native_resolution',
}

def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def rgb(f):
    with Image.open(f) as im:return ImageOps.exif_transpose(im).convert('RGB')

def normalized(f):
    im=rgb(f)
    if max(im.size)>1024:
        im=im.resize(tuple(max(1,round(v*1024/max(im.size))) for v in im.size),Image.Resampling.LANCZOS)
    return im

def seed_for(s):return int.from_bytes(hashlib.sha256(('user_clean_texture_v1:'+s).encode()).digest()[:8],'big')

def texture_image(f):
    # JPEG draft reduces decoding memory before any full-size pixel allocation.
    with Image.open(f) as raw:
        original=list(raw.size);raw.draft('L',(2048,2048));draft=list(raw.size)
        im=ImageOps.exif_transpose(raw).convert('L')
    im.thumbnail((2048,2048),Image.Resampling.LANCZOS)
    return im,dict(original_size=original,jpeg_draft_size=draft,decoded_working_size=list(im.size))

def scratch_alpha(f,size,seed):
    rng=random.Random(seed);tex,info=texture_image(f)
    turn=rng.randrange(4);flip=rng.choice([False,True]);tex=tex.rotate(90*turn,expand=True)
    if flip:tex=ImageOps.mirror(tex)
    centering=(rng.random(),rng.random())
    tex=ImageOps.fit(tex,size,Image.Resampling.LANCZOS,centering=centering)
    values=np.asarray(tex);inverted=float(np.median(values))>127
    if inverted:values=255-values
    short=min(size);attempts=[]
    for cutoff in (18,28,42,60,90,120):
        raw=(values>=cutoff).astype(np.uint8)
        n,labels,stats,_=cv2.connectedComponentsWithStats(raw,8)
        keep=np.zeros(n,dtype=bool)
        for k in range(1,n):
            _,_,w,h,area=stats[k];span=max(w,h);thin=min(w,h)
            keep[k]=(area>=6 and span>=max(10,short*.025) and
                     (span/max(thin,1)>=2.5 or span>=short*.12) and area/span<=max(4,short*.016))
        support=keep[labels];coverage=float(support.mean());attempts.append(dict(cutoff=cutoff,coverage=coverage))
        if .002<=coverage<=.06:
            # Alpha contains only surviving pixels from the user's material.
            a=np.zeros(values.shape,dtype=np.uint8)
            a[support]=np.rint(55+np.clip((values[support].astype(float)-cutoff)/max(1,255-cutoff),0,1)*185).astype(np.uint8)
            return Image.fromarray(a),dict(**info,rotation_degrees=90*turn,horizontal_flip=flip,
                cover_fit_centering=list(centering),polarity_inverted=inverted,threshold=cutoff,
                filter='connected texture components: area>=6, span>=max(10,short*0.025), elongated or long branched, area/span<=max(4,short*0.016)',
                alpha_range=[int(a[support].min()),int(a.max())],support_coverage=coverage,threshold_attempts=attempts)
    raise ValueError(f'No sparse scratch support: {f.name} {size} {attempts}')

def picture_sheet(panels,titles,path):
    canvas=Image.new('RGB',(len(panels)*370,430),'#f2f1eb');d=ImageDraw.Draw(canvas)
    for i,(im,title) in enumerate(zip(panels,titles)):
        display=ImageOps.contain(im.convert('RGB'),(360,385));canvas.paste(display,(i*370+(370-display.width)//2,30))
        d.text((i*370+8,8),title,fill='black')
    canvas.save(path,quality=94)

def prepare():
    assert not OUT.exists(),'Output already exists: inspect; never overwrite'
    inspection=read(AUDIT/'inspection.json')
    for f,h in inspection['dependencies'].items():assert sha(f)==h,f
    records=inspection['records']
    for r in records:
        assert sha(r['path'])==r['sha256']
        r['historically_accepted']=r['accepted']
        if r['name'] in EXCLUSIONS:
            assert r['accepted'];r['accepted']=False;r['reasons']=[EXCLUSIONS[r['name']]]
        r['review']='assistant_visual_full_clean_contact_review_20260917; 11 additional exclusions checked at native resolution'
    accepted=[r for r in records if r['accepted']]
    assert len(accepted)==64 and len(set(r['decoded_sha256'] for r in accepted))==64
    assert dict(Counter(r['split'] for r in accepted))=={'train':54,'validation':5,'test':5}
    tex={r['name']:r for r in inspection['texture_records']}
    selected=[tex[n] for n in TEXTURE_NAMES]
    for t in selected:assert sha(t['path'])==t['sha256']
    assert len(set(t['sha256'] for t in selected))==len(selected)
    OUT.mkdir(parents=True)
    for name in ('clean_originals','target','degraded','masks','alpha','metadata','review'):(OUT/name).mkdir()
    protocol=dict(version='clean_texture_scratch_v1',user_instruction='Clean the explicitly supplied Train_GT_Clean directory, then age with existing local textures. No added noise, blur, global color/fade/vignette or procedural scratches.',
        source=str(SOURCE),textures=str(TEXTURES),source_count=146,accepted_sources=64,excluded_sources=82,
        source_splits=dict(Counter(r['split'] for r in accepted)),levels=LEVELS,planned_pairs=192,
        selected_textures=selected,geometry='Preserve full frame and aspect ratio; downsize longest side to 1024 only when larger; never upscale. Original JPEG copied byte-for-byte separately.',
        alpha_generation='Material-derived sparse connected scratch components; no random pixel noise, no drawn lines or invented shape fallback.',
        image_compositing='One neutral light (245) or dark (20) constant color through texture alpha. All other pixels exactly preserved.',
        severities='Same material and shape per source; three alpha amplitudes. Levels describe opacity, not fixed coverage or independently sampled photos.',
        no_added_noise=True,no_global_degradation=True,output_format='Lossless PNG RGB image pairs, L alpha and binary support masks',
        split_policy='Preserve earlier source split; every opacity variant stays with its source. Same texture pool may be used across splits; not an unseen-texture benchmark.',
        evaluation_caveat='Targets were previously observed and may retain native grain or small old defects. Masks label only newly applied texture support, not every real defect. Assistant quality review is not human gold.',
        dependencies={str(AUDIT/'inspection.json'):sha(AUDIT/'inspection.json'),str(Path(__file__)):sha(Path(__file__))})
    write(OUT/'protocol.json',protocol);write(OUT/'cleaning_records.json',records)
    write(OUT/'status.json',dict(status='prepared',completed=0,total=192))
    preview=AUDIT/'scratch_material_previews';preview.mkdir(exist_ok=False)
    base=normalized(SOURCE/'lrp_img15.jpg');material_notes=[]
    for i,t in enumerate(selected):
        try:
            alpha,meta=scratch_alpha(Path(t['path']),base.size,seed_for(t['name']))
            composite=Image.composite(Image.new('RGB',base.size,(245,245,245)),base,alpha)
            picture_sheet([base,alpha,composite],['Clean reference',t['name']+' extracted scratch alpha','Texture only / no added noise'],preview/(Path(t['name']).stem+'.jpg'))
            material_notes.append(dict(texture=t['name'],status='ok',metadata=meta))
        except ValueError as e:material_notes.append(dict(texture=t['name'],status='no_usable_support_for_preview',error=str(e)))
    write(AUDIT/'material_preview_results.json',material_notes)
    print(json.dumps(dict(status='prepared',sources=64,pairs=192,material_previews=material_notes),ensure_ascii=False),flush=True)

def verify_sources(p):
    for f,h in p['dependencies'].items():assert sha(f)==h,f
    for r in read(OUT/'cleaning_records.json'):assert sha(r['path'])==r['sha256'],r['path']
    for t in p['selected_textures']:assert sha(t['path'])==t['sha256'],t['path']

def write_csv(f,rows,fields):
    with Path(f).open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=fields);w.writeheader();w.writerows([{k:r.get(k,'') for k in fields} for r in rows])

def build():
    p=read(OUT/'protocol.json');verify_sources(p)
    assert read(OUT/'status.json')['status']=='prepared','Inspect existing run before retrying'
    assert psutil.virtual_memory().available>3*2**30 and shutil.disk_usage(OUT).free>2*2**30
    cv2.setNumThreads(2);rows=[];start=time.monotonic();rss=[]
    sources=[r for r in read(OUT/'cleaning_records.json') if r['accepted']]
    try:
        for index,r in enumerate(sources):
            assert psutil.virtual_memory().available>2*2**30
            sid=Path(r['name']).stem;seed=seed_for(sid);clean=normalized(r['path']);raw=np.asarray(clean)
            copy=OUT/'clean_originals'/r['name'];shutil.copy2(r['path'],copy);assert sha(copy)==r['sha256']
            cleanrel=f'target/{sid}.png';clean.save(OUT/cleanrel)
            material_attempts=[]
            for offset in range(len(p['selected_textures'])):
                t=p['selected_textures'][(index+offset)%len(p['selected_textures'])]
                try:basealpha,texture_meta=scratch_alpha(Path(t['path']),clean.size,seed);break
                except ValueError as e:material_attempts.append(str(e))
            else:raise ValueError(f'No existing material usable for {sid}; do not invent scratches')
            tone=20 if index%4==3 else 245;color=(tone,tone,tone)
            composite_previews=[]
            for level,factor in LEVELS.items():
                sample_id=sid+'_'+level;a=np.rint(np.asarray(basealpha).astype(float)*factor).astype(np.uint8)
                alpha=Image.fromarray(a);mask=a>0;mask_image=Image.fromarray(mask.astype(np.uint8)*255)
                damaged=Image.composite(Image.new('RGB',clean.size,color),clean,alpha)
                paths={k:f'{k}/{sample_id}.png' for k in ('degraded','masks','alpha')}
                for im,k in ((damaged,'degraded'),(mask_image,'masks'),(alpha,'alpha')):im.save(OUT/paths[k])
                changed=np.any(np.asarray(damaged)!=raw,axis=2)
                assert not np.any(changed&~mask) and np.any(changed)
                assert .002<=float(mask.mean())<=.06
                meta=dict(sample_id=sample_id,source_id=sid,source_path=r['path'],source_sha256=r['sha256'],source_size=[r['width'],r['height']],output_size=list(clean.size),
                    split=r['split'],seed=seed,texture=t,texture_transform=texture_meta,texture_fallbacks=material_attempts,
                    level=level,opacity_multiplier=factor,color_rgb=list(color),new_noise=False,new_global_degradation=False,
                    mask_rule='alpha > 0, exact applied texture support; does not label pre-existing source defects',
                    changed_pixels=int(changed.sum()),support_pixels=int(mask.sum()),support_coverage=float(mask.mean()),outside_mask_changed_pixels=0)
                metarel=f'metadata/{sample_id}.json';write(OUT/metarel,meta)
                rows.append(dict(sample_id=sample_id,source_id=sid,content_group=r['decoded_sha256'],split=r['split'],
                    clean_path=cleanrel,degraded_path=paths['degraded'],mask_path=paths['masks'],alpha_path=paths['alpha'],
                    task_kind='local_restoration',seed=seed,metadata_path=metarel,review_status='assistant_visual',
                    texture_name=t['name'],level=level,support_coverage=float(mask.mean())))
                composite_previews.append(damaged)
            picture_sheet([clean,*composite_previews],[sid+' clean','Light scratch','Medium scratch','Heavy scratch'],OUT/'review'/f'{sid}.jpg')
            rss.append(psutil.Process().memory_info().rss)
            write(OUT/'records.json',rows);write(OUT/'status.json',dict(status='building',completed=len(rows),total=192))
            if (index+1)%8==0:print(f'Generated {index+1}/64 sources, {len(rows)}/192 pairs',flush=True)
        write_csv(OUT/'manifest.csv',rows,list(rows[0]))
        excluded=[r for r in read(OUT/'cleaning_records.json') if not r['accepted']]
        write_csv(OUT/'excluded.csv',[dict(filename=r['name'],path=r['path'],reasons=';'.join(r['reasons'])) for r in excluded],['filename','path','reasons'])
        write(OUT/'status.json',dict(status='generated_pending_audit',completed=192,total=192))
    except Exception as e:
        write(OUT/'status.json',dict(status='stopped',completed=len(rows),error=repr(e)));raise
    finally:
        write(OUT/'resources.json',dict(elapsed_seconds=time.monotonic()-start,sampled_rss_peak_GiB=max(rss or [0])/2**30,
            sampling='source boundaries, not a continuous peak monitor',downloads=0,gpu_calls=0,training_calls=0))

def verify():
    p=read(OUT/'protocol.json');verify_sources(p);rows=read(OUT/'records.json')
    assert len(rows)==192 and len({r['sample_id'] for r in rows})==192
    sourcegroups={};outside=0;cover=[];full_changed=0
    for r in rows:
        meta=read(OUT/r['metadata_path']);clean=rgb(OUT/r['clean_path']);damaged=rgb(OUT/r['degraded_path'])
        alpha=np.asarray(Image.open(OUT/r['alpha_path']));mask=np.asarray(Image.open(OUT/r['mask_path']))
        assert alpha.shape==mask.shape==np.asarray(clean).shape[:2]
        assert set(np.unique(mask)).issubset({0,255}) and np.array_equal(mask>0,alpha>0)
        actual=np.asarray(damaged);ref=np.asarray(clean);changed=np.any(actual!=ref,axis=2)
        outside+=int((changed&(mask==0)).sum());assert outside==0
        expected=Image.composite(Image.new('RGB',clean.size,tuple(meta['color_rgb'])),clean,Image.fromarray(alpha))
        np.testing.assert_array_equal(actual,np.asarray(expected))
        assert int(changed.sum())==meta['changed_pixels'] and int((mask>0).sum())==meta['support_pixels']
        assert meta['new_noise'] is False and meta['new_global_degradation'] is False
        assert r['split']==meta['split'];sourcegroups.setdefault(r['source_id'],set()).add(r['split'])
        cover.append(float((mask>0).mean()));full_changed+=int(changed.sum())
    assert len(sourcegroups)==64 and all(len(s)==1 for s in sourcegroups.values())
    for r in read(OUT/'cleaning_records.json'):
        if r['accepted']:
            assert sha(OUT/'clean_originals'/r['name'])==r['sha256']
            np.testing.assert_array_equal(np.asarray(normalized(r['path'])),np.asarray(rgb(OUT/'target'/(Path(r['name']).stem+'.png'))))
    # Texture-alpha replay for a fixed example of every actually used material.
    replays=[]
    for texture in sorted({r['texture_name'] for r in rows}):
        r=next(r for r in rows if r['texture_name']==texture and r['level']=='heavy');m=read(OUT/r['metadata_path'])
        regenerated,_=scratch_alpha(Path(m['texture']['path']),tuple(m['output_size']),m['seed'])
        np.testing.assert_array_equal(np.asarray(regenerated),np.asarray(Image.open(OUT/r['alpha_path'])))
        replays.append(r['sample_id'])
    write(OUT/'audit.json',dict(status='passed',input_clean_count=146,accepted_clean_count=64,excluded_clean_count=82,
        historical_exclusions=71,additional_visual_exclusions=11,source_split_counts=p['source_splits'],
        pair_count=192,pair_split_counts=dict(Counter(r['split'] for r in rows)),outside_mask_changed_pixels=outside,
        source_files_unchanged=True,original_copy_hashes_match=True,normalized_targets_match_source=True,
        saved_composites_verified=192,alpha_binary_support_verified=192,texture_replay_examples=replays,
        source_split_overlap=False,added_noise=False,global_degradation=False,
        mask_coverage_min=min(cover),mask_coverage_max=max(cover),mask_coverage_mean=float(np.mean(cover)),
        changed_pixel_count=full_changed,selected_texture_count=len(p['selected_textures']),used_textures=sorted({r['texture_name'] for r in rows}),
        current_photos_not_fresh_blind_test=True,shared_texture_pool_across_splits=True))
    write(OUT/'status.json',dict(status='complete',completed=192,total=192))
    hashes={f.relative_to(OUT).as_posix():sha(f) for f in sorted(OUT.rglob('*')) if f.is_file() and f.name!='files_sha256.json'}
    write(OUT/'files_sha256.json',hashes)
    print(json.dumps(read(OUT/'audit.json'),ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','build','verify']);globals()[parser.parse_args().action]()
