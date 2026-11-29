"""Build v3 by randomly choosing from every automatically eligible local texture."""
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
import numpy as np
import psutil
from PIL import Image
import cv2

import build_multitexture_scratch_dataset as multi
from build_clean_texture_dataset import ROOT, TEXTURES, LEVELS, read, sha, write, rgb, write_csv

V1=ROOT/'data/work/clean_texture_scratch_v1'
OUT=ROOT/'data/work/clean_texture_scratch_v3_random'
POOL=ROOT/'artifacts/dataset_audits/randomtexture_20260917'

def stable_seed(master,*parts):
    text='|'.join([master,*map(str,parts)])
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],'big')

def scan():
    files=sorted(TEXTURES.glob('*.jpg'))
    assert len(files)==250 and len({f.name for f in files})==250
    multi.POOL=POOL
    multi.CANDIDATES=[int(f.stem) for f in files]
    multi.scan()
    scan_record=read(POOL/'scan.json')
    scan_record.update(selection_policy='All 250 JPG texture files were examined automatically; none were preselected by filename. Any file passing the same sparse elongated-component rule is eligible for random drawing.',
                       filenames_hardcoded=False,source_files=[dict(name=f.name,sha256=sha(f)) for f in files])
    write(POOL/'scan.json',scan_record)

def copy_inputs(sources,materials):
    OUT.mkdir()
    for name in ('clean_originals','target','degraded','masks','alpha','layers','metadata','review','materials'):(OUT/name).mkdir()
    for m in materials:shutil.copy2(POOL/m['alpha_path'],OUT/'materials'/Path(m['alpha_path']).name)
    for p in POOL.glob('materials_*.jpg'):shutil.copy2(p,OUT/'materials'/p.name)
    for s in sources:
        sid=Path(s['name']).stem
        shutil.copy2(V1/'target'/f'{sid}.png',OUT/'target'/f'{sid}.png')
        shutil.copy2(V1/'clean_originals'/s['name'],OUT/'clean_originals'/s['name'])

def build():
    multi.POOL=POOL
    assert not OUT.exists(),'Random release already exists; never overwrite it.'
    assert read(V1/'status.json')['status']=='complete'
    materials=read(POOL/'materials.json');scan_record=read(POOL/'scan.json')
    assert scan_record['candidates']==250 and len(materials)==scan_record['qualified']
    assert len(materials)>=20
    for m in materials:assert sha(m['path'])==m['sha256'] and sha(POOL/m['alpha_path'])==m['alpha_sha256']
    cleaning=read(V1/'cleaning_records.json');sources=[s for s in cleaning if s['accepted']]
    assert len(sources)==64 and psutil.virtual_memory().available>3*2**30 and shutil.disk_usage(V1).free>2*2**30
    master=secrets.token_hex(16)
    previous={str(p.relative_to(V1)):sha(p) for p in V1.rglob('*') if p.is_file()}
    dependencies={str(p):sha(p) for p in [Path(__file__),Path(multi.__file__),POOL/'materials.json',POOL/'scan.json']}
    copy_inputs(sources,materials);write(OUT/'cleaning_records.json',cleaning);write(OUT/'previous_release_hashes.json',previous)
    protocol=dict(version='clean_texture_scratch_v3_random',user_instruction='Randomly choose textures; do not restrict selection to a fixed handful.',
        source_release=str(V1),textures=str(TEXTURES),all_texture_jpgs_scanned=250,eligible_texture_files=len(materials),
        material_filter='Automatic sparse elongated connected-component rule only; no filename allow-list and no manual mask drawing.',
        random_master_seed=master,random_algorithm='Python random.Random seeded from SHA256(master|source|purpose). Candidate order is independently shuffled for each source. Final choices are stored for exact replay.',
        layer_count_policy='Randomly choose 2 or 3 for each source.',source_count=64,planned_pairs=192,levels=LEVELS,
        no_added_noise=True,no_global_degradation=True,dependencies=dependencies,
        split_policy='Reuse source splits 54/5/5. Same eligible texture pool across splits; not an unseen-texture benchmark.',
        caveat='Random does not mean every eligible file must appear in one 64-source run. Sources may retain native grain and slight old marks; masks label only added material support.')
    write(OUT/'protocol.json',protocol)
    rows=[];usage=Counter();layer_counts=Counter();rss=[];start=time.monotonic();cv2.setNumThreads(2)
    try:
        for index,s in enumerate(sources):
            assert psutil.virtual_memory().available>2*2**30
            sid=Path(s['name']).stem;clean=rgb(OUT/'target'/f'{sid}.png');raw=np.asarray(clean)
            rng=random.Random(stable_seed(master,sid,'draw'))
            count=rng.choice([2,3]);layer_counts[count]+=1
            candidate_order=list(materials);rng.shuffle(candidate_order)
            layers=[];details=[];union=np.zeros((clean.height,clean.width),bool)
            for m in candidate_order:
                if len(layers)==count:break
                for attempt in range(4):
                    transform_seed=stable_seed(master,sid,m['name'],attempt)
                    alpha,t=multi.transform(m,clean.size,transform_seed);support=np.asarray(alpha)>0
                    if (float(support.mean())>=.0005 and float((support&~union).mean())>=.00035
                            and float((support|union).mean())<=.06):break
                else:continue
                rel=f'layers/{sid}_{len(layers)+1}_{Path(m["name"]).stem}.png';alpha.save(OUT/rel)
                layers.append(alpha);union|=support;usage[m['name']]+=1
                details.append(dict(texture_name=m['name'],texture_sha256=m['sha256'],base_alpha_path=rel,
                    base_alpha_sha256=sha(OUT/rel),transform=t,support_coverage=float(support.mean()),random_draw_rank=candidate_order.index(m)+1))
            if len(layers)!=count:raise ValueError(f'Only {len(layers)}/{count} random candidates usable for {sid}')
            tone=20 if index%4==3 else 245
            for level,factor in LEVELS.items():
                sample=f'{sid}_{level}';effective=multi.effective_alpha(layers,factor);support=effective>0
                damaged=Image.composite(Image.new('RGB',clean.size,(tone,)*3),clean,Image.fromarray(effective))
                paths={k:f'{k}/{sample}.png' for k in ('degraded','masks','alpha')}
                damaged.save(OUT/paths['degraded']);Image.fromarray(effective).save(OUT/paths['alpha']);Image.fromarray(support.astype(np.uint8)*255).save(OUT/paths['masks'])
                changed=np.any(np.asarray(damaged)!=raw,axis=2);assert changed.any() and not np.any(changed&~support)
                metadata=f'metadata/{sample}.json';write(OUT/metadata,dict(sample_id=sample,source_id=sid,split=s['split'],
                    random_master_seed=master,layer_count=count,layers=details,level=level,opacity_multiplier=factor,color_rgb=[tone]*3,
                    no_added_noise=True,outside_mask_changed_pixels=0,support_coverage=float(support.mean())))
                rows.append(dict(sample_id=sample,source_id=sid,content_group=s['decoded_sha256'],split=s['split'],clean_path=f'target/{sid}.png',
                    degraded_path=paths['degraded'],mask_path=paths['masks'],alpha_path=paths['alpha'],metadata_path=metadata,
                    task_kind='local_restoration',level=level,layer_count=count,texture_name=' + '.join(d['texture_name'] for d in details),support_coverage=float(support.mean())))
            rss.append(psutil.Process().memory_info().rss);write(OUT/'records.json',rows);write(OUT/'status.json',dict(status='building',completed=len(rows),total=192))
            if (index+1)%8==0:print(f'Generated {index+1}/64; random run has used {len(usage)}/{len(materials)} eligible files',flush=True)
        write_csv(OUT/'manifest.csv',rows,list(rows[0]));write(OUT/'material_usage.json',dict(sorted(usage.items())))
        multi.OUT=OUT;multi.overview(sources,rows)
        write(OUT/'status.json',dict(status='generated_pending_audit',completed=192,total=192))
    except Exception as e:
        write(OUT/'status.json',dict(status='stopped',completed=len(rows),error=repr(e)));raise
    finally:
        write(OUT/'resources.json',dict(elapsed_seconds=time.monotonic()-start,sampled_boundary_rss_peak_GiB=max(rss or [0])/2**30,
            continuous_peak_measured=False,downloads=0,gpu_calls=0,training_calls=0))

def verify():
    multi.POOL=POOL
    p=read(OUT/'protocol.json');rows=read(OUT/'records.json');materials={m['name']:m for m in read(POOL/'materials.json')}
    sources=[s for s in read(OUT/'cleaning_records.json') if s['accepted']]
    assert len(rows)==192 and len({r['sample_id'] for r in rows})==192
    for f,h in p['dependencies'].items():assert sha(f)==h,f
    assert {str(f.relative_to(V1)):sha(f) for f in V1.rglob('*') if f.is_file()}==read(OUT/'previous_release_hashes.json')
    usage=Counter();replayed=set();coverages=[];source_layer_counts={}
    for s in read(OUT/'cleaning_records.json'):assert sha(s['path'])==s['sha256']
    for s in sources:
        sid=Path(s['name']).stem;assert sha(OUT/'clean_originals'/s['name'])==s['sha256']
        assert sha(OUT/'target'/f'{sid}.png')==sha(V1/'target'/f'{sid}.png')
    for r in rows:
        meta=read(OUT/r['metadata_path']);names=[x['texture_name'] for x in meta['layers']]
        assert len(names)==len(set(names))==meta['layer_count'] in (2,3)
        assert meta['random_master_seed']==p['random_master_seed'] and names==r['texture_name'].split(' + ')
        source_layer_counts.setdefault(r['source_id'],meta['layer_count']);assert source_layer_counts[r['source_id']]==meta['layer_count']
        clean=rgb(OUT/r['clean_path']);layers=[]
        for detail in meta['layers']:
            m=materials[detail['texture_name']];assert sha(m['path'])==m['sha256']
            layer=Image.open(OUT/detail['base_alpha_path']).copy();layers.append(layer);assert sha(OUT/detail['base_alpha_path'])==detail['base_alpha_sha256']
            if detail['base_alpha_path'] not in replayed:
                again,_=multi.transform(m,clean.size,detail['transform']['seed']);assert np.array_equal(np.asarray(again),np.asarray(layer))
                replayed.add(detail['base_alpha_path']);usage[detail['texture_name']]+=1
        effective=multi.effective_alpha(layers,LEVELS[r['level']]);saved=np.asarray(Image.open(OUT/r['alpha_path']))
        assert np.array_equal(effective,saved) and np.array_equal(np.asarray(Image.open(OUT/r['mask_path'])),(effective>0).astype(np.uint8)*255)
        expected=np.asarray(Image.composite(Image.new('RGB',clean.size,tuple(meta['color_rgb'])),clean,Image.fromarray(effective)))
        actual=np.asarray(rgb(OUT/r['degraded_path']));assert np.array_equal(expected,actual)
        assert not np.any(np.any(actual!=np.asarray(clean),axis=2)&(effective==0));coverages.append(float((effective>0).mean()))
    assert dict(usage)==read(OUT/'material_usage.json') and len(replayed)==sum(source_layer_counts.values())
    audit=dict(status='passed',all_texture_jpgs_scanned=p['all_texture_jpgs_scanned'],eligible_texture_files=p['eligible_texture_files'],
        actual_randomly_selected_files=len(usage),actual_material_names=sorted(usage),material_usage=dict(sorted(usage.items())),
        sources=64,pairs=192,source_splits=dict(Counter(s['split'] for s in sources)),pair_splits=dict(Counter(r['split'] for r in rows)),
        layer_counts_per_source=dict(Counter(source_layer_counts.values())),layer_replays=len(replayed),exact_composites_checked=192,
        outside_mask_changed_pixels=0,old_release_files_unchanged=len(read(OUT/'previous_release_hashes.json')),
        coverage_min=min(coverages),coverage_mean=float(np.mean(coverages)),coverage_max=max(coverages))
    write(OUT/'audit.json',audit);write(OUT/'status.json',dict(status='complete',completed=192,total=192));print(json.dumps(audit),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['scan','build','verify']);globals()[parser.parse_args().command]()
