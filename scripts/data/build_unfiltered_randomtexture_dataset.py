"""Build v4: random draws from every local texture JPG, with no candidate filtering."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import secrets
import shutil
import time
import cv2
import numpy as np
import psutil
from PIL import Image,ImageOps

from build_clean_texture_dataset import ROOT,TEXTURES,LEVELS,read,sha,write,rgb,write_csv,texture_image
import build_multitexture_scratch_dataset as multi

V1=ROOT/'data/work/clean_texture_scratch_v1'
OUT=ROOT/'data/work/clean_texture_scratch_v4_unfiltered_random'

def derived_seed(master,*parts):
    return int.from_bytes(hashlib.sha256('|'.join([master,*map(str,parts)]).encode()).digest()[:8],'big')

def raw_alpha(path,size,seed):
    """Convert the whole texture to alpha. No component, coverage, or shape filter."""
    rng=random.Random(seed);texture,decode=texture_image(path)
    turn=rng.randrange(4);flip=rng.choice([False,True]);centering=[rng.random(),rng.random()]
    texture=texture.rotate(turn*90,expand=True)
    if flip:texture=ImageOps.mirror(texture)
    texture=ImageOps.fit(texture,size,Image.Resampling.BILINEAR,centering=centering)
    values=np.asarray(texture).copy();inverted=float(np.median(values))>127
    if inverted:values=255-values
    # Direct luminance-to-opacity conversion. Even faint texture pixels are retained.
    alpha=np.rint(values.astype(np.float64)*240/255).astype(np.uint8)
    return Image.fromarray(alpha),dict(**decode,rotation_degrees=turn*90,horizontal_flip=flip,
        centering=centering,polarity_inverted=inverted,conversion='whole grayscale texture * 240/255; no threshold, connected-component, shape, density, or candidate filter',
        nonzero_coverage=float((alpha>0).mean()),alpha_mean=float(alpha.mean()),alpha_max=int(alpha.max()),seed=seed)

def raw_color(path,size,seed):
    """Transform the original RGB texture with the exact geometry used by raw_alpha."""
    rng=random.Random(seed)
    with Image.open(path) as source:
        source.draft('RGB',(2048,2048))
        texture=ImageOps.exif_transpose(source).convert('RGB')
    texture.thumbnail((2048,2048),Image.Resampling.LANCZOS)
    turn=rng.randrange(4);flip=rng.choice([False,True]);centering=[rng.random(),rng.random()]
    texture=texture.rotate(turn*90,expand=True)
    if flip:texture=ImageOps.mirror(texture)
    return ImageOps.fit(texture,size,Image.Resampling.BILINEAR,centering=centering)

def compose_original_color(clean,colors,alphas,factor):
    result=clean.copy()
    for color,base in zip(colors,alphas):
        applied=Image.fromarray(np.rint(np.asarray(base).astype(np.float64)*factor).astype(np.uint8))
        result=Image.composite(color,result,applied)
    return result

def preview_layer(color,alpha,path):
    y,x=np.indices((color.height,color.width));check=((x//24+y//24)%2)
    background=np.where(check[...,None],218,246).astype(np.uint8)
    preview=Image.composite(color,Image.fromarray(np.repeat(background,3,axis=2)),alpha)
    preview.thumbnail((900,900),Image.Resampling.LANCZOS);preview.save(path,quality=90)

def build():
    assert not OUT.exists(),'v4 exists; never overwrite.'
    assert read(V1/'status.json')['status']=='complete'
    textures=sorted(TEXTURES.glob('*.jpg'));assert len(textures)==250
    material=[dict(name=f.name,path=str(f),sha256=sha(f)) for f in textures]
    assert len({m['name'] for m in material})==250 and len({m['sha256'] for m in material})==250
    cleaning=read(V1/'cleaning_records.json');sources=[s for s in cleaning if s['accepted']];assert len(sources)==64
    assert psutil.virtual_memory().available>3*2**30 and shutil.disk_usage(V1).free>3*2**30
    master=secrets.token_hex(16);previous={str(p.relative_to(V1)):sha(p) for p in V1.rglob('*') if p.is_file()}
    dependencies={str(Path(__file__)):sha(Path(__file__)),str(Path(__file__).with_name('build_clean_texture_dataset.py')):sha(Path(__file__).with_name('build_clean_texture_dataset.py'))}
    OUT.mkdir()
    for name in ('clean_originals','target','degraded','masks','alpha','layers','layer_previews','metadata','review'):(OUT/name).mkdir()
    for s in sources:
        sid=Path(s['name']).stem;shutil.copy2(V1/'target'/f'{sid}.png',OUT/'target'/f'{sid}.png');shutil.copy2(V1/'clean_originals'/s['name'],OUT/'clean_originals'/s['name'])
    write(OUT/'cleaning_records.json',cleaning);write(OUT/'previous_release_hashes.json',previous)
    write(OUT/'protocol.json',dict(version='clean_texture_scratch_v4_unfiltered_random',user_instruction='Randomly choose from all textures; do not select or filter them.',
        texture_directory=str(TEXTURES),texture_pool=material,texture_pool_size=250,candidate_filter=None,rejection_or_retry_policy=None,
        random_master_seed=master,selection='For each source: random choice of 2 or 3, then random.sample(all 250 distinct files, count). No content-based rejection or replacement.',
        texture_application='Whole material is transformed without pixel filtering. Its original RGB supplies the applied color; grayscale brightness (or inverted brightness for light-background materials) supplies opacity.',
        levels=LEVELS,source_count=64,planned_pairs=192,no_added_procedural_noise=True,no_global_blur_or_color_shift=True,
        consequence='The textures themselves may contain dust, grain, stains and broad regions. These remain because the user requested no filtering.',
        split_policy='Reuse source splits 54/5/5; texture pool shared across splits.',dependencies=dependencies))
    rows=[];usage=Counter();layer_counts=Counter();rss=[];start=time.monotonic();cv2.setNumThreads(2)
    try:
        for index,s in enumerate(sources):
            sid=Path(s['name']).stem;clean=rgb(OUT/'target'/f'{sid}.png');raw=np.asarray(clean)
            rng=random.Random(derived_seed(master,sid,'draw'));count=rng.choice([2,3]);chosen=rng.sample(material,count);layer_counts[count]+=1
            layers=[];colors=[];details=[]
            for number,m in enumerate(chosen,1):
                seed=derived_seed(master,sid,m['name'],'transform');alpha,t=raw_alpha(Path(m['path']),clean.size,seed)
                color=raw_color(Path(m['path']),clean.size,seed)
                rel=f'layers/{sid}_{number}_{Path(m["name"]).stem}.png';alpha.save(OUT/rel);layers.append(alpha);colors.append(color);usage[m['name']]+=1
                preview=f'layer_previews/{sid}_{number}_{Path(m["name"]).stem}.jpg';preview_layer(color,alpha,OUT/preview)
                details.append(dict(texture_name=m['name'],texture_path=m['path'],texture_sha256=m['sha256'],base_alpha_path=rel,base_alpha_sha256=sha(OUT/rel),preview_path=preview,transform=t))
            for level,factor in LEVELS.items():
                sample=f'{sid}_{level}';effective=multi.effective_alpha(layers,factor);support=effective>0
                damaged=compose_original_color(clean,colors,layers,factor)
                paths={k:f'{k}/{sample}.png' for k in ('degraded','masks','alpha')};damaged.save(OUT/paths['degraded']);Image.fromarray(effective).save(OUT/paths['alpha']);Image.fromarray(support.astype(np.uint8)*255).save(OUT/paths['masks'])
                changed=np.any(np.asarray(damaged)!=raw,axis=2);assert changed.any() and not np.any(changed&~support)
                metadata=f'metadata/{sample}.json';write(OUT/metadata,dict(sample_id=sample,source_id=sid,split=s['split'],random_master_seed=master,
                    layer_count=count,layers=details,level=level,opacity_multiplier=factor,color_mode='original_texture_rgb',no_file_filter=True,no_pixel_filter=True,
                    outside_mask_changed_pixels=0,support_coverage=float(support.mean()),changed_coverage=float(changed.mean())))
                rows.append(dict(sample_id=sample,source_id=sid,content_group=s['decoded_sha256'],split=s['split'],clean_path=f'target/{sid}.png',
                    degraded_path=paths['degraded'],mask_path=paths['masks'],alpha_path=paths['alpha'],metadata_path=metadata,task_kind='texture_aging',
                    level=level,layer_count=count,texture_name=' + '.join(x['name'] for x in chosen),support_coverage=float(support.mean())))
            rss.append(psutil.Process().memory_info().rss);write(OUT/'records.json',rows);write(OUT/'status.json',dict(status='building',completed=len(rows),total=192))
            if (index+1)%8==0:print(f'Generated {index+1}/64; {len(usage)} random files used from the full 250-file pool',flush=True)
        write_csv(OUT/'manifest.csv',rows,list(rows[0]));write(OUT/'material_usage.json',dict(sorted(usage.items())))
        multi.OUT=OUT;multi.overview(sources,rows);write(OUT/'status.json',dict(status='generated_pending_audit',completed=192,total=192))
    except Exception as e:
        write(OUT/'status.json',dict(status='stopped',completed=len(rows),error=repr(e)));raise
    finally:
        write(OUT/'resources.json',dict(elapsed_seconds=time.monotonic()-start,sampled_boundary_rss_peak_GiB=max(rss or [0])/2**30,continuous_peak_measured=False,downloads=0,gpu_calls=0,training_calls=0))

def recolor():
    """Migrate the already-generated v4 in place, preserving every random draw."""
    p=read(OUT/'protocol.json');rows=read(OUT/'records.json');pool={m['name']:m for m in p['texture_pool']}
    (OUT/'layer_previews').mkdir(exist_ok=True);started=time.monotonic()
    by_source={}
    for row in rows:by_source.setdefault(row['source_id'],[]).append(row)
    for index,(sid,group) in enumerate(by_source.items()):
        clean=rgb(OUT/group[0]['clean_path']);base=read(OUT/group[0]['metadata_path']);alphas=[];colors=[]
        for number,detail in enumerate(base['layers'],1):
            alpha=Image.open(OUT/detail['base_alpha_path']).copy();again,_=raw_alpha(Path(detail['texture_path']),clean.size,detail['transform']['seed'])
            assert np.array_equal(np.asarray(alpha),np.asarray(again))
            color=raw_color(Path(detail['texture_path']),clean.size,detail['transform']['seed']);alphas.append(alpha);colors.append(color)
            preview=f'layer_previews/{sid}_{number}_{Path(detail["texture_name"]).stem}.jpg';preview_layer(color,alpha,OUT/preview);detail['preview_path']=preview
        for row in group:
            meta=read(OUT/row['metadata_path']);meta['layers']=base['layers'];meta.pop('color_rgb',None);meta['color_mode']='original_texture_rgb'
            damaged=compose_original_color(clean,colors,alphas,LEVELS[row['level']]);damaged.save(OUT/row['degraded_path'])
            changed=np.any(np.asarray(damaged)!=np.asarray(clean),axis=2);support=np.asarray(Image.open(OUT/row['alpha_path']))>0
            assert changed.any() and not np.any(changed&~support);meta['changed_coverage']=float(changed.mean());write(OUT/row['metadata_path'],meta)
        if (index+1)%8==0:print(f'Recolored {index+1}/64 sources with original texture RGB',flush=True)
    p['texture_application']='Whole material is transformed without pixel filtering. Its original RGB supplies the applied color; grayscale brightness (or inverted brightness for light-background materials) supplies opacity.'
    p['forced_light_or_dark_tone']=False;p['dependencies'][str(Path(__file__))]=sha(Path(__file__));write(OUT/'protocol.json',p)
    multi.OUT=OUT;multi.overview([s for s in read(OUT/'cleaning_records.json') if s['accepted']],rows)
    resources=read(OUT/'resources.json');resources['original_color_migration_seconds']=time.monotonic()-started;write(OUT/'resources.json',resources)
    write(OUT/'status.json',dict(status='recolored_pending_audit',completed=192,total=192))

def verify():
    p=read(OUT/'protocol.json');rows=read(OUT/'records.json');sources=[s for s in read(OUT/'cleaning_records.json') if s['accepted']]
    assert len(rows)==192 and p['texture_pool_size']==250 and p['candidate_filter'] is None and p['rejection_or_retry_policy'] is None
    for f,h in p['dependencies'].items():assert sha(f)==h
    assert {str(f.relative_to(V1)):sha(f) for f in V1.rglob('*') if f.is_file()}==read(OUT/'previous_release_hashes.json')
    pool={m['name']:m for m in p['texture_pool']};assert len(pool)==250
    for m in pool.values():assert sha(m['path'])==m['sha256']
    usage=Counter();replayed=set();counts={};support_cover=[];changed_cover=[]
    for s in read(OUT/'cleaning_records.json'):assert sha(s['path'])==s['sha256']
    for s in sources:
        sid=Path(s['name']).stem;assert sha(OUT/'clean_originals'/s['name'])==s['sha256'] and sha(OUT/'target'/f'{sid}.png')==sha(V1/'target'/f'{sid}.png')
    for r in rows:
        meta=read(OUT/r['metadata_path']);names=[x['texture_name'] for x in meta['layers']]
        assert len(names)==len(set(names))==meta['layer_count'] in (2,3) and names==r['texture_name'].split(' + ')
        counts.setdefault(r['source_id'],meta['layer_count']);assert counts[r['source_id']]==meta['layer_count']
        clean=rgb(OUT/r['clean_path']);layers=[];colors=[]
        for d in meta['layers']:
            layer=Image.open(OUT/d['base_alpha_path']).copy();layers.append(layer);assert sha(OUT/d['base_alpha_path'])==d['base_alpha_sha256']
            assert (OUT/d['preview_path']).is_file();colors.append(raw_color(Path(pool[d['texture_name']]['path']),clean.size,d['transform']['seed']))
            if d['base_alpha_path'] not in replayed:
                again,t=raw_alpha(Path(pool[d['texture_name']]['path']),clean.size,d['transform']['seed']);assert np.array_equal(np.asarray(again),np.asarray(layer))
                assert t['conversion']==d['transform']['conversion'];replayed.add(d['base_alpha_path']);usage[d['texture_name']]+=1
        effective=multi.effective_alpha(layers,LEVELS[r['level']]);assert np.array_equal(effective,np.asarray(Image.open(OUT/r['alpha_path'])))
        assert np.array_equal(np.asarray(Image.open(OUT/r['mask_path'])),(effective>0).astype(np.uint8)*255)
        assert meta['color_mode']=='original_texture_rgb'
        expected=np.asarray(compose_original_color(clean,colors,layers,LEVELS[r['level']]));actual=np.asarray(rgb(OUT/r['degraded_path']))
        assert np.array_equal(expected,actual);changed=np.any(actual!=np.asarray(clean),axis=2);assert not np.any(changed&(effective==0))
        support_cover.append(float((effective>0).mean()));changed_cover.append(float(changed.mean()))
    assert dict(usage)==read(OUT/'material_usage.json') and len(replayed)==sum(counts.values())
    audit=dict(status='passed',texture_pool_size=250,file_selection_filter='none',file_rejections=0,random_draws_retried=0,
        actual_randomly_selected_files=len(usage),material_usage=dict(sorted(usage.items())),sources=64,pairs=192,
        source_splits=dict(Counter(s['split'] for s in sources)),pair_splits=dict(Counter(r['split'] for r in rows)),layer_counts_per_source=dict(Counter(counts.values())),
        layer_replays=len(replayed),exact_composites_checked=192,outside_mask_changed_pixels=0,old_release_files_unchanged=len(read(OUT/'previous_release_hashes.json')),
        support_coverage_min=min(support_cover),support_coverage_mean=float(np.mean(support_cover)),support_coverage_max=max(support_cover),
        changed_coverage_min=min(changed_cover),changed_coverage_mean=float(np.mean(changed_cover)),changed_coverage_max=max(changed_cover),
        color_mode='original_texture_rgb',forced_light_or_dark_tone=False)
    write(OUT/'audit.json',audit);write(OUT/'status.json',dict(status='complete',completed=192,total=192));print(json.dumps(audit),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['build','recolor','verify']);globals()[parser.parse_args().command]()
