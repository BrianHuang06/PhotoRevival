"""Transfer fixed Telea geometry to the user's existing legacy paired images.

No newly generated degradation, no oracle masks, no training, no GPU use.
Reuse current-detector SDXL baselines and evaluate all 6 validation + 6 test.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
import cv2
import numpy as np
from PIL import Image,ImageOps,ImageFilter
import psutil
from skimage.metrics import structural_similarity

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/work/legacy_synthetic_clean_v1'
REF=ROOT/'artifacts/evaluations/legacy_pair_repair_20260915'
OUT=ROOT/'artifacts/evaluations/legacy_telea_transfer_20260917'
GEOMETRY=ROOT/'artifacts/evaluations/oracle_repair_diagnostic_20260917/telea_geometry'
EXPECTED_REF='f10d2d7300ce2423f95be3aa93c4962fbd544f9720beb21a0e7298719c86e19b'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def write(p,x):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def rgb(p):
    with Image.open(p) as im:return im.convert('RGB')
def mask(p):
    with Image.open(p) as im:a=np.asarray(im.convert('L'))
    assert set(np.unique(a)).issubset({0,255})
    return a>0


def metric(result,source,clean,wb):
    r,s,c=(np.asarray(x) for x in (result,source,clean))
    diff=r.astype(np.float64)-c;initial=s.astype(np.float64)-c
    err=(diff**2).mean(axis=2);ie=(initial**2).mean(axis=2)
    changed=np.any(r!=s,axis=2);mse=float(err.mean())
    g=np.asarray(result.convert('L'),dtype=float)-np.asarray(clean.convert('L'),dtype=float)
    out=dict(pixels=int(err.size),sse=float((diff**2).sum()),mse=mse,psnr_db=99. if mse==0 else float(10*np.log10(255**2/mse)),
        mae=float(np.abs(diff).mean()),gray_mse=float((g*g).mean()),ssim=float(structural_similarity(r,c,data_range=255,channel_axis=2)),
        input_mse=float(ie.mean()),mse_gain=float(ie.mean()-mse),changed_pixels=int(changed.sum()),
        worsened_reference_pixels=int((err>ie+1e-9).sum()),improved_reference_pixels=int((err<ie-1e-9).sum()),
        outside_writeback_changed=int((changed&~wb).sum()),
        new_near_white_pixels=int((np.all(r>=245,axis=2)&np.any(s<220,axis=2)).sum()))
    assert out['outside_writeback_changed']==0
    return out


def fullmask(s):
    im=Image.new('L',tuple(s['source_size']))
    im.paste(Image.fromarray(mask(s['masks']['current']['writeback_path']).astype(np.uint8)*255),s['crop_box'][:2])
    return np.asarray(im)>0


def infer(s,variant):
    work=rgb(s['working_input_path']);crop=rgb(s['crop_input_path'])
    wb=Image.fromarray(mask(s['masks']['current']['writeback_path']).astype(np.uint8)*255)
    if variant=='telea_tight':
        gen=Image.new('L',work.size)
        gen.paste(wb.resize(tuple(s['fitted_size']),Image.Resampling.NEAREST),(0,0))
    else:
        gen=Image.fromarray(mask(s['masks']['current']['generation_path']).astype(np.uint8)*255)
    # Fixed selected radius in 1024 working-image pixels; no per-image tuning.
    raw=Image.fromarray(cv2.inpaint(np.asarray(work),np.asarray(gen),6,cv2.INPAINT_TELEA))
    projected=raw.crop((0,0,*s['fitted_size'])).resize(crop.size,Image.Resampling.LANCZOS)
    roi=Image.composite(projected,crop,wb)
    final=rgb(s['source_path']);final.paste(roi,s['crop_box'][:2])
    return roi,final,gen


def prepare():
    assert not OUT.exists(),'Never overwrite a completed or partial experiment'
    assert sha(REF/'protocol.json')==EXPECTED_REF
    p=read(REF/'protocol.json');refrows=read(REF/'records.json')
    final=read(REF/'final_manifest.json')
    for name in ('protocol.json','records.json','audit.json','summary.json'):
        assert sha(REF/name)==final['files'][name],name
    assert read(REF/'status.json')['status']=='complete' and read(REF/'audit.json')['status']=='passed'
    with (DATA/'manifest.csv').open(encoding='utf-8-sig',newline='') as f:manifest=list(csv.DictReader(f))
    assert len(manifest)==75 and {k:sum(r['split']==k for r in manifest) for k in ('train','validation','test')}=={'train':63,'validation':6,'test':6}
    assert all(not r['mask_path'] for r in manifest)
    for rel,h in read(DATA/'files_sha256.json').items():assert sha(DATA/rel)==h,rel
    for name in ('manifest.csv','files_sha256.json','DATASET_CARD.md','cleaning_report.json'):
        assert sha(DATA/name)==p['dependencies'][str(DATA/name)]
    selected=[r for r in manifest if r['split'] in ('validation','test')]
    assert {r['sample_id'] for r in selected}=={s['sample_id'] for s in p['samples']} and len(selected)==12
    geometry=read(GEOMETRY/'protocol.json');choice=read(GEOMETRY/'selection.json')
    assert choice['selected']=='1024_tight' and choice['production_default_changed'] is False
    assert geometry['variants']['1024_tight']['scale']==1024
    assert geometry['variants']['1024_tight']['expand_generation_mask'] is False
    dependencies={str(f):sha(f) for f in [Path(__file__),REF/'protocol.json',REF/'records.json',REF/'audit.json',REF/'final_manifest.json',
        DATA/'manifest.csv',DATA/'files_sha256.json',DATA/'DATASET_CARD.md',GEOMETRY/'protocol.json',GEOMETRY/'selection.json']}
    reused=[]
    for s in p['samples']:
        actual=next(r for r in selected if r['sample_id']==s['sample_id'])
        assert actual==s['source_record']
        for original,saved in [('degraded_path','source_path'),('clean_path','clean_full_path')]:
            f=DATA/actual[original]
            assert sha(f)==p['dependencies'][str(f)]
            picture=ImageOps.exif_transpose(rgb(f))
            if max(picture.size)>1024:
                picture=picture.resize(tuple(max(1,round(v*1024/max(picture.size))) for v in picture.size),Image.Resampling.LANCZOS)
            np.testing.assert_array_equal(np.asarray(picture),np.asarray(rgb(s[saved])))
            dependencies[str(f)]=sha(f)
        for k in ('source_path','clean_full_path','crop_input_path','clean_path','working_input_path'):
            assert sha(s[k])==p['dependencies'][s[k]]
            dependencies[s[k]]=sha(s[k])
        crop=rgb(s['crop_input_path']);clean=rgb(s['clean_path']);source=rgb(s['source_path']);target=rgb(s['clean_full_path'])
        assert crop.width==crop.height and s['fitted_size']==s['working_size']==[1024,1024]
        np.testing.assert_array_equal(np.asarray(crop),np.asarray(source.crop(s['crop_box'])))
        np.testing.assert_array_equal(np.asarray(clean),np.asarray(target.crop(s['crop_box'])))
        np.testing.assert_array_equal(np.asarray(rgb(s['working_input_path'])),np.asarray(crop.resize((1024,1024),Image.Resampling.LANCZOS)))
        for key in ('writeback_path','generation_path'):
            f=s['masks']['current'][key]
            assert sha(f)==p['dependencies'][f];dependencies[f]=sha(f)
        # Original detector mask and dilation verified without re-running or training a detector.
        f=Path(s['source_path']).parent/'degraded_current_mask.png'
        assert sha(f)==p['dependencies'][str(f)];dependencies[str(f)]=sha(f)
        with Image.open(f) as m:
            full=m.convert('L')
            np.testing.assert_array_equal(np.asarray(full.crop(s['crop_box']))>0,mask(s['masks']['current']['writeback_path']))
            expected=full.filter(ImageFilter.MaxFilter(2*s['radius']+1)).crop(s['crop_box']).resize((1024,1024),Image.Resampling.NEAREST)
            np.testing.assert_array_equal(np.asarray(expected)>0,mask(s['masks']['current']['generation_path']))
        wb=mask(s['masks']['current']['writeback_path']);fm=fullmask(s)
        for seed in (42,123):
            r,=[r for r in refrows if r['sample_id']==s['sample_id'] and r['mode']=='current' and r['seed']==seed]
            assert r['status']=='ok' and r['protocol_sha256']==EXPECTED_REF
            for k in ('raw','roi','final'):
                assert sha(r[k+'_path'])==r[k+'_sha256']
            assert metric(rgb(r['roi_path']),crop,clean,wb)==r['roi_scores']
            assert metric(rgb(r['final_path']),source,target,fm)==r['full_scores']
            reused.append(dict(sample_id=s['sample_id'],split=s['split'],method='sdxl',seed=seed,reused=True,status='ok',
                reference_protocol_sha256=EXPECTED_REF,
                **{k:r[k] for k in ('roi_path','roi_sha256','final_path','final_sha256','roi_scores','full_scores','roi_input_scores','full_input_scores')}))
    OUT.mkdir()
    protocol=dict(experiment=OUT.name,data_root=str(DATA),data_counts={'train':63,'validation':6,'test':6},
        samples=p['samples'],selected_splits=['validation','test'],planned_results=48,reused_sdxl_results=24,new_cpu_results=24,
        methods=['sdxl','telea_expanded','telea_tight'],sdxl_seeds=[42,123],telea_seeds=None,
        generation=dict(new_degraded_images=0,new_clean_images=0,manual_masks=0,oracle_masks=0),
        telea=dict(working_size=1024,radius_working_pixels=6,writeback='unchanged frozen current mask',
            expanded='use same saved generation mask as prior SDXL',tight='no additional generation-mask expansion'),
        source_scope='Every existing validation/test pair; no train used and no selection by output. Existing test was already observed in prior work, not a fresh blind test.',
        evaluation='Use supplied paired reference for full-image and common-crop MSE/PSNR/SSIM, source-level two-seed SDXL means. No scratch precision/recall or invented truth from image differences.',
        stop_rule='One fixed transfer only. No thresholds, masks, radii, sample replacements, or parameter search on these pairs.',
        source_requirement='User specifically requires existing synthetic degraded images in legacy_synthetic_clean_v1; do not generate more damage or substitute the prior assistant-generated controlled set.',
        limitations=p['limitations'],dependencies=dependencies)
    write(OUT/'protocol.json',protocol);(OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'),encoding='ascii')
    for r in reused:r['protocol_sha256']=sha(OUT/'protocol.json')
    write(OUT/'records.json',reused);write(OUT/'status.json',dict(status='prepared',completed=24,total=48))
    print('Verified existing 75-pair dataset; reused 24 SDXL outputs on all 12 evaluation pairs.',flush=True)


def verify():
    p=read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    for f,h in p['dependencies'].items():assert sha(f)==h,f
    rows=read(OUT/'records.json')
    for r in rows:
        assert r['protocol_sha256']==sha(OUT/'protocol.json') and r['status']=='ok'
        for k in ('roi','final'):assert sha(r[k+'_path'])==r[k+'_sha256']
    return p,rows


def run():
    p,rows=verify()
    assert read(OUT/'status.json')['status']!='stopped','Inspect failure before retry'
    if len(rows)==48:
        print('Complete; not repeating identical successful conditions.',flush=True);return
    assert psutil.virtual_memory().available>=3*2**30 and shutil.disk_usage(OUT).free>=2**30
    cv2.setNumThreads(4);process=psutil.Process();peak=process.memory_info().rss;start=time.monotonic()
    done={(r['sample_id'],r['method']) for r in rows}
    try:
        for s in p['samples']:
            for method in ('telea_expanded','telea_tight'):
                if (s['sample_id'],method) in done:continue
                assert psutil.virtual_memory().available>=2*2**30
                d=OUT/'predictions'/s['sample_id']/method;d.mkdir(parents=True,exist_ok=False)
                started=time.monotonic();roi,final,gen=infer(s,method)
                roi.save(d/'roi.png');final.save(d/'final.png');gen.save(d/'generation_mask.png')
                crop,clean=rgb(s['crop_input_path']),rgb(s['clean_path'])
                source,target=rgb(s['source_path']),rgb(s['clean_full_path'])
                wb,fm=mask(s['masks']['current']['writeback_path']),fullmask(s)
                row=dict(sample_id=s['sample_id'],split=s['split'],method=method,seed=None,reused=False,status='ok',
                    protocol_sha256=sha(OUT/'protocol.json'),
                    roi_path=str(d/'roi.png'),roi_sha256=sha(d/'roi.png'),final_path=str(d/'final.png'),final_sha256=sha(d/'final.png'),
                    generation_path=str(d/'generation_mask.png'),generation_sha256=sha(d/'generation_mask.png'),
                    roi_scores=metric(roi,crop,clean,wb),full_scores=metric(final,source,target,fm),
                    roi_input_scores=metric(crop,crop,clean,np.zeros_like(wb)),full_input_scores=metric(source,source,target,np.zeros_like(fm)),
                    elapsed_seconds=time.monotonic()-started)
                rows.append(row);write(OUT/'records.json',rows)
                write(OUT/'status.json',dict(status='running',completed=len(rows),total=48))
                peak=max(peak,process.memory_info().rss)
                print(f'[{len(rows)}/48] {s["sample_id"]} {method}: full MSE {row["full_scores"]["mse"]:.3f}, SSIM {row["full_scores"]["ssim"]:.5f}',flush=True)
        write(OUT/'status.json',dict(status='complete',completed=48,total=48))
    except Exception as error:
        write(OUT/'status.json',dict(status='stopped',completed=len(rows),total=48,error=repr(error)));raise
    finally:
        write(OUT/'resources.json',dict(new_cpu_results=len(rows)-24,new_gpu_calls=0,training_calls=0,downloads=False,
            new_degradation_generation_calls=0,elapsed_seconds=time.monotonic()-start,
            sampled_process_rss_peak_GiB=peak/2**30,rss_sampling='at condition boundaries; not continuous peak monitor'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('prepare','run'))
    globals()[parser.parse_args().action]()
