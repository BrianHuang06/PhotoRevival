"""An additive release using 2-3 distinct local scratch materials per source.

No learned generator, noise synthesis, source editing, or new split is used.
Commands: scan (review material sheets), build, verify.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil
import time
import cv2
import numpy as np
import psutil
from PIL import Image, ImageOps, ImageDraw
from build_clean_texture_dataset import ROOT, TEXTURES, LEVELS, read, sha, write, texture_image, rgb, write_csv

V1 = ROOT / 'data/work/clean_texture_scratch_v1'
OUT = ROOT / 'data/work/clean_texture_scratch_v2'
POOL = ROOT / 'artifacts/dataset_audits/multitexture_20260917'
CANDIDATES = [9,18,32,35,36,48,53,69,93,109,111,116,117,127,136,146,147,179,181,185,193,199,207,213,215,226,232,240,242,246,248,250]

def seed_for(text):
    return int.from_bytes(hashlib.sha256(('multitexture_v2:' + text).encode()).digest()[:8], 'big')

def extract(path):
    image, info = texture_image(path)
    image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    values = np.asarray(image)
    inverted = float(np.median(values)) > 127
    if inverted:
        values = 255 - values
    short = min(image.size)
    attempts = []
    for cutoff in (12,18,28,42,60,90,120):
        n, labels, stats, _ = cv2.connectedComponentsWithStats((values >= cutoff).astype(np.uint8), 8)
        keep = np.zeros(n, dtype=bool)
        for i in range(1, n):
            _, _, w, h, area = stats[i]
            span, thin = max(w,h), min(w,h)
            keep[i] = (area >= 10 and span >= max(24, short*.045)
                       and (span/max(1,thin) >= 3 or (span >= short*.15 and area/(w*h) <= .30))
                       and area/span <= max(3, short*.009))
        support = keep[labels]
        coverage = float(support.mean())
        attempts.append(dict(threshold=cutoff, coverage=coverage, components=int(keep.sum())))
        if .0007 <= coverage <= .025:
            alpha = np.zeros(values.shape, dtype=np.uint8)
            alpha[support] = np.rint(65 + np.clip((values[support].astype(float)-cutoff)/(255-cutoff),0,1)*175).astype(np.uint8)
            return Image.fromarray(alpha), dict(**info, canonical_size=list(image.size), threshold=cutoff,
                inverted=inverted, coverage=coverage, components=int(keep.sum()), attempts=attempts)
    raise ValueError(f'No sparse line support: {attempts}')

def material_sheets(materials):
    for offset in range(0,len(materials),12):
        sheet = Image.new('RGB', (1600, 4*300), '#eeeee8')
        draw = ImageDraw.Draw(sheet)
        for j,m in enumerate(materials[offset:offset+12]):
            x,y = (j%3)*530,(j//3)*300
            source,_ = texture_image(Path(m['path']))
            with Image.open(POOL/m['alpha_path']) as a:
                panels=[source,a.point(lambda v: 255 if v else 0)]
                for k,im in enumerate(panels):
                    im=ImageOps.contain(im.convert('RGB'),(255,258))
                    sheet.paste(im,(x+k*265+(255-im.width)//2,y+28))
            draw.text((x+5,y+5),f"{m['name']} raw | selected lines {m['extraction']['coverage']*100:.2f}%",fill='black')
        sheet.save(POOL/f'materials_{offset//12+1:02d}.jpg',quality=94)

def scan():
    assert not POOL.exists(), 'Material scan already exists; inspect it instead of overwriting.'
    POOL.mkdir(parents=True)
    (POOL/'alpha').mkdir()
    cv2.setNumThreads(2)
    materials, rejected = [], []
    for number in CANDIDATES:
        path=TEXTURES/f'{number:03d}.jpg'
        try:
            alpha,info=extract(path)
            rel=f'alpha/{path.stem}.png'
            alpha.save(POOL/rel)
            materials.append(dict(name=path.name,path=str(path),sha256=sha(path),alpha_path=rel,
                                  alpha_sha256=sha(POOL/rel),extraction=info))
        except ValueError as e:
            rejected.append(dict(name=path.name,reason=str(e)))
    assert len({m['sha256'] for m in materials}) == len(materials)
    write(POOL/'materials.json',materials)
    write(POOL/'scan.json',dict(candidates=len(CANDIDATES),qualified=len(materials),rejected=rejected,
        note='Distinct files, not a claim of independent texture families. Automatic elongated component filtering; no painted masks.'))
    material_sheets(materials)
    print(json.dumps(dict(candidates=len(CANDIDATES),qualified=len(materials),names=[m['name'] for m in materials],rejected=rejected)),flush=True)

def transform(material,size,seed):
    rng=random.Random(seed)
    with Image.open(POOL/material['alpha_path']) as im:
        im=im.copy()
    turn=rng.randrange(4);flip=rng.choice([False,True]);centering=[rng.random(),rng.random()]
    im=im.rotate(turn*90,expand=True)
    if flip: im=ImageOps.mirror(im)
    # Bilinear interpolation avoids ringing outside scratch edges.
    im=ImageOps.fit(im,size,Image.Resampling.BILINEAR,centering=centering)
    a=np.asarray(im).copy()
    a[a<12]=0
    return Image.fromarray(a),dict(seed=seed,rotation_degrees=turn*90,horizontal_flip=flip,
        centering=centering,resampling='bilinear; values below 12 set to zero',size=list(size))

def effective_alpha(layers,factor):
    alphas=[np.rint(np.asarray(a).astype(np.float64)*factor).astype(np.uint8) for a in layers]
    transmission=np.ones(alphas[0].shape,dtype=np.float64)
    for a in alphas: transmission *= 1-a.astype(np.float64)/255
    return np.rint(255*(1-transmission)).astype(np.uint8)

def overview(sources,rows):
    for offset in range(0,len(sources),8):
        sheet=Image.new('RGB',(1500,8*260),'#f3f2eb');draw=ImageDraw.Draw(sheet)
        for j,s in enumerate(sources[offset:offset+8]):
            sid=Path(s['name']).stem
            r=next(r for r in rows if r['source_id']==sid and r['level']=='heavy')
            for col,(p,label) in enumerate([(r['clean_path'],'clean'),(r['degraded_path'],r['texture_name']),(r['mask_path'],'union mask')]):
                with Image.open(OUT/p) as im: im=ImageOps.contain(im.convert('RGB'),(488,228))
                sheet.paste(im,(col*500+(500-im.width)//2,j*260+27))
                draw.text((col*500+5,j*260+5),sid+' '+label,fill='black')
        sheet.save(OUT/'review'/f'{offset//8+1:02d}.jpg',quality=94)

def build():
    assert not OUT.exists(), 'Release already exists; do not overwrite.'
    assert read(V1/'status.json')['status']=='complete'
    materials=read(POOL/'materials.json')
    review=read(POOL/'visual_review.json')
    materials=[m for m in materials if m['name'] in review['accepted']]
    assert len(materials)>=12, 'Expanded pool must actually use more materials.'
    for m in materials:
        assert sha(m['path'])==m['sha256'] and sha(POOL/m['alpha_path'])==m['alpha_sha256']
    cleaning=read(V1/'cleaning_records.json');sources=[s for s in cleaning if s['accepted']]
    assert len(sources)==64
    assert psutil.virtual_memory().available > 3*2**30 and shutil.disk_usage(V1).free > 2*2**30
    # Freeze the previous release, inputs, and actual code before creating output.
    previous={str(p.relative_to(V1)):sha(p) for p in V1.rglob('*') if p.is_file()}
    dependencies={str(p):sha(p) for p in [Path(__file__),Path(__file__).with_name('build_clean_texture_dataset.py'),
        Path(__file__).with_name('prepare_clean_texture_release.py'),POOL/'materials.json',POOL/'visual_review.json']}
    OUT.mkdir()
    for name in ('clean_originals','target','degraded','masks','alpha','layers','metadata','review','materials'):
        (OUT/name).mkdir()
    for m in materials:
        shutil.copy2(POOL/m['alpha_path'],OUT/'materials'/Path(m['alpha_path']).name)
    for p in POOL.glob('materials_*.jpg'):shutil.copy2(p,OUT/'materials'/p.name)
    write(OUT/'cleaning_records.json',cleaning)
    write(OUT/'previous_release_hashes.json',previous)
    protocol=dict(version='clean_texture_scratch_v2',user_instruction='Use more of my local materials and overlay different textures.',
        source_release=str(V1),textures=str(TEXTURES),source_count=64,planned_pairs=192,levels=LEVELS,
        planned_layer_counts={'2':32,'3':32},materials=materials,dependencies=dependencies,
        no_added_noise=True,no_global_degradation=True,
        composition='Each source has 2 or 3 distinct texture files, one neutral tone (245 or 20). Effective alpha = round(255*(1-product(1-round(layer*level)/255))); apply one exact Pillow composite.',
        geometry='Reuse byte-identical v1 normalized PNG targets and original JPG copies. Texture rotation, mirror and cover-fit only.',
        mask_semantics='Union of all nonzero applied layer support. Only new synthetic scratches, not native historical defects.',
        splits='Reuse source splits 54/5/5. Shared texture pool; test images previously seen, not blind or unknown-material evaluation.',
        caveat='64 independent source photos; 192 opacity variants. Sources may retain native grain and slight old marks. Material files can have related shapes.')
    write(OUT/'protocol.json',protocol)
    rows=[];usage=Counter();start=time.monotonic();rss=[];cv2.setNumThreads(2)
    try:
        for index,s in enumerate(sources):
            assert psutil.virtual_memory().available>2*2**30
            sid=Path(s['name']).stem
            assert sha(s['path'])==s['sha256']
            cleanrel=f'target/{sid}.png'
            shutil.copy2(V1/cleanrel,OUT/cleanrel)
            shutil.copy2(V1/'clean_originals'/s['name'],OUT/'clean_originals'/s['name'])
            clean=rgb(OUT/cleanrel);raw=np.asarray(clean)
            count=2+index%2;layers=[];details=[];union=np.zeros((clean.height,clean.width),bool)
            for layer in range(count):
                chosen={d['texture_name'] for d in details}
                tie=random.Random(seed_for(f'{sid}:{layer}:order'))
                candidates=list(materials);tie.shuffle(candidates);candidates.sort(key=lambda m:usage[m['name']])
                found=False
                for m in candidates:
                    if m['name'] in chosen:continue
                    for attempt in range(4):
                        a,t=transform(m,clean.size,seed_for(f'{sid}:{layer}:{m["name"]}:{attempt}'))
                        support=np.asarray(a)>0
                        # Each layer must contribute distinct visible support; prevent a dense blanket.
                        if (float(support.mean())>=.0005 and float((support&~union).mean())>=.00035
                                and float((support|union).mean())<=.06):
                            found=True;break
                    if found:break
                if not found:raise ValueError(f'No valid different material for {sid} layer {layer}; no drawn fallback.')
                rel=f'layers/{sid}_{layer+1}_{Path(m["name"]).stem}.png';a.save(OUT/rel)
                layers.append(a);union|=support;usage[m['name']]+=1
                details.append(dict(texture_name=m['name'],texture_sha256=m['sha256'],base_alpha_path=rel,
                    base_alpha_sha256=sha(OUT/rel),transform=t,support_coverage=float(support.mean())))
            tone=20 if index%4==3 else 245
            for level,factor in LEVELS.items():
                sample=f'{sid}_{level}';alpha=effective_alpha(layers,factor);support=alpha>0
                assert np.array_equal(support,union)
                damaged=Image.composite(Image.new('RGB',clean.size,(tone,)*3),clean,Image.fromarray(alpha))
                paths={k:f'{k}/{sample}.png' for k in ('degraded','masks','alpha')}
                damaged.save(OUT/paths['degraded']);Image.fromarray(alpha).save(OUT/paths['alpha'])
                Image.fromarray(support.astype(np.uint8)*255).save(OUT/paths['masks'])
                changed=np.any(np.asarray(damaged)!=raw,axis=2)
                assert not np.any(changed&~support) and changed.any()
                metadata=f'metadata/{sample}.json'
                write(OUT/metadata,dict(sample_id=sample,source_id=sid,source_path=s['path'],source_sha256=s['sha256'],
                    split=s['split'],layers=details,layer_count=count,level=level,opacity_multiplier=factor,color_rgb=[tone]*3,
                    no_added_noise=True,outside_mask_changed_pixels=0,support_coverage=float(support.mean())))
                rows.append(dict(sample_id=sample,source_id=sid,content_group=s['decoded_sha256'],split=s['split'],
                    clean_path=cleanrel,degraded_path=paths['degraded'],mask_path=paths['masks'],alpha_path=paths['alpha'],
                    metadata_path=metadata,task_kind='local_restoration',level=level,layer_count=count,
                    texture_name=' + '.join(d['texture_name'] for d in details),support_coverage=float(support.mean())))
            rss.append(psutil.Process().memory_info().rss)
            write(OUT/'records.json',rows);write(OUT/'status.json',dict(status='building',completed=len(rows),total=192))
            if (index+1)%8==0:print(f'Generated {index+1}/64 sources; {len(usage)} materials actually used',flush=True)
        write_csv(OUT/'manifest.csv',rows,list(rows[0]))
        overview(sources,rows)
        write(OUT/'status.json',dict(status='generated_pending_audit',completed=len(rows),total=192))
        write(OUT/'material_usage.json',dict(sorted(usage.items())))
    except Exception as e:
        write(OUT/'status.json',dict(status='stopped',completed=len(rows),error=repr(e)));raise
    finally:
        write(OUT/'resources.json',dict(elapsed_seconds=time.monotonic()-start,
            sampled_boundary_rss_peak_GiB=max(rss or [0])/2**30,continuous_peak_measured=False,downloads=0,gpu_calls=0,training_calls=0))

def verify():
    p=read(OUT/'protocol.json');rows=read(OUT/'records.json');sources=[s for s in read(OUT/'cleaning_records.json') if s['accepted']]
    assert len(rows)==192 and len({r['sample_id'] for r in rows})==192
    for f,h in p['dependencies'].items():assert sha(f)==h,f
    previous=read(OUT/'previous_release_hashes.json')
    assert {str(f.relative_to(V1)):sha(f) for f in V1.rglob('*') if f.is_file()}==previous, 'v1 must remain unchanged'
    materials={m['name']:m for m in p['materials']}
    cv2.setNumThreads(2)
    for m in materials.values():
        assert sha(m['path'])==m['sha256']
        a,_=extract(Path(m['path']))
        assert np.array_equal(np.asarray(a),np.asarray(Image.open(OUT/'materials'/Path(m['alpha_path']).name)))
    replayed=set();usage=Counter();splits={};coverage=[]
    for s in read(OUT/'cleaning_records.json'):assert sha(s['path'])==s['sha256']
    for s in sources:
        sid=Path(s['name']).stem
        assert sha(OUT/'clean_originals'/s['name'])==s['sha256']
        assert sha(OUT/'target'/f'{sid}.png')==sha(V1/'target'/f'{sid}.png')
    for r in rows:
        meta=read(OUT/r['metadata_path']);names=[d['texture_name'] for d in meta['layers']]
        assert len(set(names))==meta['layer_count']==r['layer_count'] and len(names) in (2,3)
        assert names==r['texture_name'].split(' + ')
        source=next(s for s in sources if Path(s['name']).stem==r['source_id'])
        assert meta['split']==r['split']==source['split'] and r['content_group']==source['decoded_sha256']
        splits.setdefault(r['source_id'],set()).add(r['split'])
        layers=[]
        clean=rgb(OUT/r['clean_path'])
        for d in meta['layers']:
            layer=Image.open(OUT/d['base_alpha_path']).copy();layers.append(layer)
            assert sha(OUT/d['base_alpha_path'])==d['base_alpha_sha256']
            if d['base_alpha_path'] not in replayed:
                again,_=transform(materials[d['texture_name']],clean.size,d['transform']['seed'])
                assert np.array_equal(np.asarray(again),np.asarray(layer))
                replayed.add(d['base_alpha_path']);usage[d['texture_name']]+=1
        alpha=effective_alpha(layers,LEVELS[r['level']])
        savedalpha=np.asarray(Image.open(OUT/r['alpha_path']));savedmask=np.asarray(Image.open(OUT/r['mask_path']))
        assert np.array_equal(alpha,savedalpha) and np.array_equal(savedmask,(alpha>0).astype(np.uint8)*255)
        composite=Image.composite(Image.new('RGB',clean.size,tuple(meta['color_rgb'])),clean,Image.fromarray(alpha))
        actual=np.asarray(rgb(OUT/r['degraded_path']))
        assert np.array_equal(np.asarray(composite),actual)
        changes=np.any(actual!=np.asarray(clean),axis=2)
        assert not np.any(changes&(alpha==0)) and changes.any()
        assert .001<=float((alpha>0).mean())<=.06
        coverage.append(float((alpha>0).mean()))
    assert all(len(v)==1 for v in splits.values())
    assert len(usage)==len(materials) and dict(usage)==read(OUT/'material_usage.json')
    audit=dict(status='passed',sources=len(sources),pairs=len(rows),source_splits=dict(Counter(s['split'] for s in sources)),
        pair_splits=dict(Counter(r['split'] for r in rows)),layer_counts_per_source=dict(Counter(r['layer_count'] for r in rows if r['level']=='heavy')),
        actual_material_files=len(usage),material_names=sorted(usage),layer_replays=len(replayed),material_extraction_replays=len(materials),
        exact_composites_checked=len(rows),outside_mask_changed_pixels=0,old_release_files_unchanged=len(previous),all_original_sources_unchanged=True,
        coverage_min=min(coverage),coverage_mean=float(np.mean(coverage)),coverage_max=max(coverage),
        files_size_MiB_before_viewer=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())/2**20)
    write(OUT/'audit.json',audit);write(OUT/'status.json',dict(status='complete',completed=192,total=192))
    print(json.dumps(audit),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['scan','build','verify'])
    globals()[parser.parse_args().command]()
