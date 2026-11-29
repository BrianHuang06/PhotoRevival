"""New original-source 1024 release; frozen 512 releases remain read-only."""
from pathlib import Path
from collections import Counter
import csv, json, time
import cv2
import numpy as np
import torch
from PIL import Image, ImageOps, ImageDraw
from scripts.data.generate_restoration_pairs import fit_target, texture_local_degradation, DEFAULT_TEXTURE_DIR, TextureContrastError
from photo_revival.training.supervision_lora_trainer import read, write, sha
from photo_revival.native_zoo_detection import NativeZooScratchDetector

ROOT=Path(__file__).resolve().parents[2]
OLD=Path('D:/PhotoRevivalData/datasets/sdxl_supervision_v2_20261110')
DEST=Path('D:/PhotoRevivalData/datasets/sdxl_supervision_1024_20261111')
LEGACY=ROOT/'data/work/markedimages_v1/releases/texture_v3_512'
ASSETS=('input','target','automatic','alpha_support','trusted_reference','uncertain',
        'effective_damage','repair','protect','full_coverage_condition','full_coverage_repair','full_coverage_protect')

def binary(path):
    with Image.open(path) as im:
        a=np.asarray(im.convert('L')); assert np.isin(a,[0,255]).all(); return a>0

def save_mask(path,a):
    Image.fromarray(a.astype(np.uint8)*255).save(path); return str(path)

def validation_damage(clean,trust,kind,seed):
    # Same normalized geometry and seed as the existing development probes.
    rng=np.random.default_rng(seed); alpha=Image.new('L',(1024,1024)); draw=ImageDraw.Draw(alpha)
    if kind!='identity':
        width={'bright_thin':2,'dark_thin':3,'white_loss':18}[kind]*2
        for _ in range(3 if kind!='white_loss' else 2):
            x=int(rng.integers(48,464));y=int(rng.integers(24,150))
            pts=[(2*int(np.clip(x+rng.integers(-25,26),0,511)),2*int(min(490,y+k*85))) for k in range(5)]
            draw.line(pts,fill=255 if kind=='white_loss' else 220,width=width)
    a=np.asarray(alpha).copy();a[~trust]=0
    tone=20 if kind=='dark_thin' else 245
    damaged=np.rint(clean*(1-a[...,None]/255)+tone*a[...,None]/255).astype(np.uint8)
    return Image.fromarray(damaged),a>0,dict(kind=kind,seed=seed,geometry_scale=2)

def main():
    if (DEST/'verification.json').exists():
        print('Completed release exists; no overwrite');return
    DEST.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    lock=read(ROOT/'configs/research_method_lock.json')
    recipe=dict(schema='sdxl_original1024_build_v1',implementation_sha256=sha(__file__),
        old_train_sha256=sha(OLD/'train.json'),old_validation_sha256=sha(OLD/'validation.json'),
        generator_sha256=sha(ROOT/'scripts/data/generate_restoration_pairs.py'),
        detector_config_sha256=sha(ROOT/lock['detector_config']),resolution=1024,
        texture_policy='Same original texture filename; original seed first, retry seed+offset up to32 only on insufficient contrast; regenerate1024',
        reference_policy='Original source center crop at1024; inherited review regions scaled2 using nearest; not a new pristine review',
        validation_policy='Same29 sources, four probes, normalized geometry/width scaled2; new1024 pixels and fresh automatic masks',
        method='fixed hard010 -> original SDXL Inpainting + LoRA',production_changed=False)
    if (DEST/'build_protocol.json').exists():assert read(DEST/'build_protocol.json')==recipe
    else:write(DEST/'build_protocol.json',recipe)
    with (ROOT/'MarkedImages/indexes/dataset_index.csv').open(encoding='utf-8-sig',newline='') as f:
        originals={r['dataset_id']:r for r in csv.DictReader(f)}
    detector=NativeZooScratchDetector(ROOT/lock['detector_config'],'cuda')
    allrows=[]; sources={};start=time.monotonic()
    for split in ('train','validation'):
        rows=read(OLD/(split+'.json'))
        for i,old in enumerate(rows):
            sid=old.get('dataset_id') or '_'.join(old['id'].split('_')[:3])
            # IDs are clean_near_NNNNNN, shared by all variants.
            folder=DEST/split/sid;folder.mkdir(parents=True,exist_ok=True)
            sub=folder/old['id'];sub.mkdir(exist_ok=True)
            record=sub/'record.json'
            if sid not in sources:
                raw=ROOT/'MarkedImages'/originals[sid]['export_path']
                assert sha(raw)==originals[sid]['export_sha256']
                with Image.open(raw) as im: target,geom=fit_target(im,1024,'crop')
                target.save(folder/'target.png')
                with Image.open(old['trusted_reference']) as im:trust=np.asarray(im.resize((1024,1024),Image.Resampling.NEAREST))>0
                save_mask(folder/'trusted_reference.png',trust);save_mask(folder/'uncertain.png',~trust)
                sources[sid]=dict(id=sid,source=old['source'],split=split,original=str(raw),original_sha256=sha(raw),
                    geometry=geom,target=str(folder/'target.png'),target_sha256=sha(folder/'target.png'),
                    inherited_review=old['review_status'])
            if record.exists():
                row=read(record)
                assert all(sha(row[k])==h for k,h in row['hashes'].items())
                allrows.append(row);continue
            clean=np.asarray(Image.open(folder/'target.png').convert('RGB'))
            trust=binary(folder/'trusted_reference.png')
            if split=='train' and old['kind']=='degraded':
                metadata=read(LEGACY/'metadata'/(old['id']+'.json'))['degradation']
                texture=DEFAULT_TEXTURE_DIR/metadata['texture']['filename']
                assert sha(texture)==metadata['texture']['sha256']
                for offset in range(33):
                    try:
                        inp,mask,alpha,meta=texture_local_degradation(Image.fromarray(clean),texture,metadata['seed']+offset,old['level'])
                        break
                    except TextureContrastError:
                        if offset==32:raise
                meta['original_seed']=metadata['seed'];meta['contrast_retry_offset']=offset
                support=np.asarray(mask)>0
                meta['texture']['original_path']=str(texture)
            elif split=='validation':
                inp,support,meta=validation_damage(clean,trust,old['kind'],old['seed'])
            else:
                inp=Image.fromarray(clean);support=np.zeros((1024,1024),bool);meta=dict(kind='identity')
            a=np.asarray(inp);det=detector.detect_with_details(a);automatic=det.mask>0
            assert det.metadata['threshold']==.1 and not det.metadata['uses_annotations']
            delta=np.max(np.abs(a.astype(np.int16)-clean.astype(np.int16)),axis=2)
            assert not np.any((delta>0)&~support)
            effective=(delta>2)&support&trust
            full=(cv2.dilate(support.astype(np.uint8),np.ones((9,9),np.uint8))>0)&trust
            masks=dict(automatic=automatic,alpha_support=support,effective_damage=effective,
                repair=automatic&effective,protect=automatic&~support&trust,
                full_coverage_condition=full,full_coverage_repair=full&effective,full_coverage_protect=full&~support&trust)
            row={k:v for k,v in old.items() if k not in ASSETS and k!='hashes' and not k.endswith('_pixels')}
            row.update(dataset_id=sid,sampling_group=old.get('sampling_group',sid),
                input=str(sub/'input.png'),target=str(folder/'target.png'),
                trusted_reference=str(folder/'trusted_reference.png'),uncertain=str(folder/'uncertain.png'),
                resolution=1024,geometry=sources[sid]['geometry'],degradation=meta,detector=det.metadata)
            inp.save(row['input'])
            for k,m in masks.items():row[k]=save_mask(sub/(k+'.png'),m);row[k+'_pixels']=int(m.sum())
            row['hashes']={k:sha(row[k]) for k in ASSETS}
            write(record,row);allrows.append(row)
            if (i+1)%16==0 or i==0:print(f'{split} {i+1}/{len(rows)} {time.monotonic()-start:.0f}s',flush=True)
    train=[r for r in allrows if r['split']=='train'];val=[r for r in allrows if r['split']=='validation']
    assert len(train)==2272 and len(val)==116
    assert {r['source'] for r in train}.isdisjoint({r['source'] for r in val})
    assert {r['content_group'] for r in train}.isdisjoint({r['content_group'] for r in val})
    entries=[]
    for r in train:
        for full in (False,True):
            if full and r['kind']=='identity':continue
            condition='full_coverage' if full else 'automatic'
            repair='full_coverage_repair' if full else 'repair';protect='full_coverage_protect' if full else 'protect'
            if r[repair+'_pixels']+r[protect+'_pixels']==0:continue
            entries.append(dict(id=r['id']+'__'+condition,row_id=r['id'],source=r['source'],sampling_group=r['sampling_group'],
                condition=condition,condition_mask=r['full_coverage_condition'] if full else r['automatic'],
                repair_mask=r[repair],protect_mask=r[protect],
                role='normal_only' if r['kind']=='identity' else 'repair' if r[repair+'_pixels'] else 'protect_only'))
    for name,value in [('train',train),('validation',val),('sources',list(sources.values())),('training_conditions',entries)]:
        write(DEST/(name+'.json'),value)
    write(DEST/'protocol.json',dict(schema='sdxl_effective_supervision_v2',working_resolution=1024,
        build_protocol_sha256=sha(DEST/'build_protocol.json'),counts=dict(train_sources=568,train_pairs=2272,validation_sources=29,validation_cases=116),
        original_source_detail=True,role_dilation_radius=4,review_caveat=recipe['reference_policy'],production_changed=False))
    # Independently read every published asset and recompute role relationships.
    checked={}
    for r in allrows:
        for k,h in r['hashes'].items():
            if r[k] not in checked:
                assert sha(r[k])==h
                with Image.open(r[k]) as im:assert im.size==(1024,1024)
                checked[r[k]]=h
            assert checked[r[k]]==h
        t=binary(r['trusted_reference']);d=binary(r['alpha_support']);a=binary(r['automatic'])
        x=np.asarray(Image.open(r['input'])).astype(np.int16);y=np.asarray(Image.open(r['target'])).astype(np.int16)
        e=(np.max(np.abs(x-y),axis=2)>2)&d&t
        assert np.array_equal(binary(r['effective_damage']),e)
        assert np.array_equal(binary(r['repair']),a&e)
        assert np.array_equal(binary(r['protect']),a&~d&t)
        assert not np.any(np.any(x!=y,axis=2)&~d)
    write(DEST/'verification.json',dict(passed=True,rows=len(allrows),unique_assets=len(checked),all_sizes=1024,
        cross_split_source_conflicts=0,train_conditions=len(entries),condition_roles=dict(Counter(e['condition']+':'+e['role'] for e in entries)),
        manifest_hashes={n:sha(DEST/(n+'.json')) for n in ['train','validation','sources','training_conditions','protocol']},
        seconds=time.monotonic()-start))
    print('1024 release verified',flush=True)

if __name__=='__main__':main()
