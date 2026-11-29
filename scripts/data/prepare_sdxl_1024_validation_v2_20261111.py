"""Correct development-only alpha blending; preserve erroneous release and training."""
from pathlib import Path
import json,shutil
import cv2
import numpy as np
import torch
from PIL import Image,ImageDraw
from photo_revival.training.supervision_lora_trainer import read,write,sha
from photo_revival.native_zoo_detection import NativeZooScratchDetector

ROOT=Path(__file__).resolve().parents[2]
OLD=Path('D:/PhotoRevivalData/datasets/sdxl_supervision_1024_20261111')
DEST=Path('D:/PhotoRevivalData/datasets/sdxl_supervision_1024_validation_v2_20261111')

def synthesize(clean,trust,kind,seed):
    rng=np.random.default_rng(seed);image=Image.new('L',(1024,1024));draw=ImageDraw.Draw(image)
    if kind!='identity':
        width={'bright_thin':4,'dark_thin':6,'white_loss':36}[kind]
        for _ in range(2 if kind=='white_loss' else 3):
            x=int(rng.integers(48,464));y=int(rng.integers(24,150))
            pts=[(2*int(np.clip(x+rng.integers(-25,26),0,511)),2*int(min(490,y+k*85))) for k in range(5)]
            draw.line(pts,fill=255 if kind=='white_loss' else 220,width=width)
    alpha=np.asarray(image).copy();alpha[~trust]=0
    opacity=alpha.astype(np.float64)[...,None]/255.0
    tone=20 if kind=='dark_thin' else 245
    damaged=np.rint(clean.astype(np.float64)*(1.0-opacity)+float(tone)*opacity).astype(np.uint8)
    return damaged,alpha

def main():
    assert not DEST.exists(),'Never overwrite release'
    DEST.mkdir(parents=True);torch.set_num_threads(4)
    lock=read(ROOT/'configs/research_method_lock.json');detector=NativeZooScratchDetector(ROOT/lock['detector_config'],'cuda')
    rows=[];copied=set()
    for i,old in enumerate(read(OLD/'validation.json')):
        sid=old['dataset_id'];folder=DEST/'validation'/sid;folder.mkdir(parents=True,exist_ok=True)
        sub=folder/old['id'];sub.mkdir();r=dict(old)
        for key in ('target','trusted_reference','uncertain'):
            path=folder/(key+'.png')
            if str(path) not in copied:shutil.copyfile(old[key],path);copied.add(str(path))
            assert sha(path)==old['hashes'][key];r[key]=str(path)
        clean=np.asarray(Image.open(r['target']).convert('RGB'));trust=np.asarray(Image.open(r['trusted_reference']))>0
        inp,alpha=synthesize(clean,trust,r['kind'],r['seed']);support=alpha>0
        det=detector.detect_with_details(inp);auto=det.mask>0
        assert det.metadata['threshold']==.1 and not det.metadata['uses_annotations']
        effective=(np.max(np.abs(inp.astype(np.int16)-clean.astype(np.int16)),axis=2)>2)&support&trust
        full=(cv2.dilate(support.astype(np.uint8),np.ones((9,9),np.uint8))>0)&trust
        masks=dict(automatic=auto,alpha_support=support,effective_damage=effective,repair=auto&effective,
            protect=auto&~support&trust,full_coverage_condition=full,full_coverage_repair=full&effective,full_coverage_protect=full&~support&trust)
        r['input']=str(sub/'input.png');Image.fromarray(inp).save(r['input'])
        r['alpha']=str(sub/'alpha.png');Image.fromarray(alpha).save(r['alpha'])
        for key,m in masks.items():
            r[key]=str(sub/(key+'.png'));Image.fromarray(m.astype(np.uint8)*255).save(r[key]);r[key+'_pixels']=int(m.sum())
        r['automatic_role']='repair_and_protect' if r['repair_pixels'] else 'protect_only' if r['protect_pixels'] else 'no_supervision'
        r['degradation']=dict(kind=r['kind'],seed=r['seed'],geometry_scale=2,blend='float64 alpha before multiplication',tone=20 if r['kind']=='dark_thin' else 245)
        r['detector']=det.metadata;r['hashes']={key:sha(r[key]) for key in list(old['hashes'])+['alpha']}
        write(sub/'record.json',r);rows.append(r)
        if i%16==0:print('Corrected validation',i+1,'/116',flush=True)
    assert len(rows)==116 and len({r['source'] for r in rows})==29
    train_sources={r['source'] for r in read(OLD/'train.json')};assert train_sources.isdisjoint({r['source'] for r in rows})
    # Independent recomposition from saved opacity, with explicit signed/float promotion.
    for r in rows:
        clean=np.asarray(Image.open(r['target']),dtype=np.float64);actual=np.asarray(Image.open(r['input']))
        alpha=np.asarray(Image.open(r['alpha']),dtype=np.float64);support=alpha>0
        expected=np.rint((clean*(255.0-alpha[...,None])+r['degradation']['tone']*alpha[...,None])/255.0).astype(np.uint8)
        assert np.array_equal(actual,expected)
        assert np.array_equal(actual[~support],clean.astype(np.uint8)[~support])
        if r['kind']=='white_loss':assert np.all(actual[support]==245)
        if r['kind']=='bright_thin':assert np.all(actual[support]>=211)
        assert all(sha(r[k])==h for k,h in r['hashes'].items())
    write(DEST/'validation.json',rows)
    write(DEST/'protocol.json',dict(schema='corrected_1024_development_v2',original_validation_sha256=sha(OLD/'validation.json'),
        reason='uint8 tone*alpha overflow in first1024 validation generator; promote alpha before multiplication',
        same29_sources_and_seeds=True,training_changed=False,real_inputs_changed=False,
        implementation_sha256=sha(__file__),detector_config_sha256=sha(ROOT/lock['detector_config'])))
    write(DEST/'verification.json',dict(passed=True,rows=116,sources=29,independent_recomposition_exact=True,
        white_loss_pixels_exact245=True,bright_thin_pixels_at_least211=True,cross_split_source_conflicts=0,
        validation_sha256=sha(DEST/'validation.json'),protocol_sha256=sha(DEST/'protocol.json')))
    print('Corrected116 validation cases verified',flush=True)

if __name__=='__main__':main()
