"""All 250 donors, continuous alpha and matched visible masks; no training."""
from pathlib import Path
from collections import Counter
import time, json
import numpy as np
import torch
from PIL import Image,ImageOps
from photo_revival.training.supervision_lora_trainer import read,write,sha
from photo_revival.native_zoo_detection import NativeZooScratchDetector

ROOT=Path(__file__).resolve().parents[2]
AUDIT=ROOT/'artifacts/data/texture_learning_20261112'
OUT=ROOT/'artifacts/evaluations/all_textures1024_20261112'
DATA=Path('D:/PhotoRevivalData/datasets/all_textures1024_20261112')
OLD=Path('D:/PhotoRevivalData/datasets/sdxl_supervision_1024_20261111')
DEV=Path('D:/PhotoRevivalData/datasets/sdxl_texture_validation_1024_20261111')
FIELDS=['input','target','trusted_reference','uncertain','effective_damage','automatic','repair','protect','full_coverage_condition','full_coverage_repair','full_coverage_protect','alpha_support','alpha']

def array(path,mode='RGB'):
    with Image.open(path) as im:return np.asarray(im.convert(mode)).copy()

def save_mask(path,a):
    Image.fromarray(a.astype(np.uint8)*255).save(path);return str(path)

def normalized_donor(plan):
    path=Path(plan['original_path']);assert sha(path)==plan['texture_sha256']
    with Image.open(path) as im:
        im=im.convert('L');original=im.size;im.thumbnail((4096,4096),Image.Resampling.LANCZOS)
        a=np.asarray(im,dtype=np.float32)
    inverted=float(np.median(a))>127
    if inverted:a=255-a
    floor=float(np.median(a)+3);ceiling=float(np.percentile(a,99.8))
    ceiling_percentile=99.8
    if ceiling-floor<5:
        ceiling=float(np.percentile(a,99.98));ceiling_percentile=99.98
    assert ceiling-floor>=5,('Donor contrast review required even after sparse-tail handling',plan['texture'])
    norm=np.clip((a-floor)/(ceiling-floor),0,1)
    return Image.fromarray(norm,mode='F'),dict(original_size=list(original),canonical_size=list(im.size),inverted=inverted,floor=floor,ceiling=ceiling,ceiling_percentile=ceiling_percentile,max_opacity=.78)

def view_alpha(donor,view,original):
    w,h=original;l,t,r,b=view['box'];dw,dh=donor.size
    box=(round(l*dw/w),round(t*dh/h),round(r*dw/w),round(b*dh/h))
    im=donor.crop(box)
    if view['mode']=='full_aspect_preserved':
        im=ImageOps.contain(im,(1024,1024),Image.Resampling.BILINEAR)
        canvas=Image.new('F',(1024,1024),0);canvas.paste(im,((1024-im.width)//2,(1024-im.height)//2));im=canvas
    else:im=im.resize((1024,1024),Image.Resampling.BILINEAR)
    return np.rint(np.clip(np.asarray(im),0,1)*255*.78).astype(np.uint8)

def make_row(cid,ref,alpha,tone,split,donor,vi,detector=None):
    folder=DATA/split/cid;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'record.json').exists():
        r=read(folder/'record.json');assert all(sha(r[k])==v for k,v in r['hashes'].items());return r
    clean=array(ref['target']);trust=array(ref['trusted_reference'],'L')>0
    alpha=alpha.copy();alpha[~trust]=0
    color=np.array([238,232,216] if tone=='light' else [32,28,24],dtype=np.float64)
    a=alpha.astype(np.float64)[...,None]/255
    inp=np.rint(clean.astype(np.float64)*(1-a)+color*a).astype(np.uint8)
    delta=np.abs(inp.astype(np.int16)-clean.astype(np.int16)).max(2)
    support=alpha>0;visible=(delta>=24)&support&trust;effective=(delta>2)&support&trust
    identity=donor is None
    if not identity:assert visible.any(),('Empty visible repair',cid)
    if detector is not None:
        det=detector.detect_with_details(inp);auto=det.mask>0;detmeta=det.metadata
        assert detmeta['threshold']==.1 and not detmeta['uses_annotations']
    else:auto=np.zeros_like(trust);detmeta={'status':'not_requested_for_known_mask_condition'}
    assert np.array_equal(inp[~support],clean[~support])
    r=dict(id=cid,source=ref['source'],dataset_id=ref['dataset_id'],sampling_group=ref['dataset_id'],split=split,
        kind='identity' if identity else 'degraded',texture=donor,tone=tone,view_index=vi,
        target=ref['target'],trusted_reference=ref['trusted_reference'],uncertain=ref['uncertain'],
        resolution=1024,detector=detmeta,visible_pixels=int(visible.sum()),effective_damage_pixels=int(effective.sum()),
        degradation=dict(color_rgb=color.tolist(),opacity=.78,threshold=24,continuous_alpha=True,no_dilation=True))
    for name,pixels in [('input',inp),('alpha',alpha)]:
        p=folder/(name+'.png');Image.fromarray(pixels).save(p);r[name]=str(p)
    masks=dict(effective_damage=effective,alpha_support=support,automatic=auto,repair=auto&visible,
        protect=auto&~support&trust,full_coverage_condition=visible,full_coverage_repair=visible,full_coverage_protect=np.zeros_like(visible))
    for name,pixels in masks.items():r[name]=save_mask(folder/(name+'.png'),pixels);r[name+'_pixels']=int(pixels.sum())
    r['hashes']={k:sha(r[k]) for k in FIELDS};write(folder/'record.json',r);return r

def main():
    DATA.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    if (DATA/'verification.json').exists():assert read(DATA/'verification.json')['passed'];print('Verified dataset already prepared');return
    plan=read(AUDIT/'coverage_plan.json');lock=read(ROOT/'configs/research_method_lock.json')
    build=dict(schema='all_texture_continuous_visible_v2',amends_build_protocol_sha256=sha(DATA/'build_protocol.json'),date='2026-11-12',authorization='User requested整理后重新训练并推理评测',
        plan_sha256=sha(AUDIT/'coverage_plan.json'),implementation_sha256=sha(__file__),train_sources_sha256=sha(OLD/'train.json'),
        dev_sources_sha256=sha(DEV/'validation.json'),detector_config_sha256=sha(ROOT/lock['detector_config']),
        alpha='Whole-donor median+3 /p99.8 normalization at max4096; only when contrast<5 use p99.98 to retain sparse genuine donor marks, continuous opacity0.78; preserve aspect; no coverage quota',
        masks='Actual maxRGB difference>=24, trust AND alpha support; no expansion; faint alpha remains input outside selection',
        validation='250 full-view cases, one per donor with alternating light/dark tone, separate29 photo sources; existing87 cases and8 real photos retained as regression',
        limitation='Geometric donor coverage is not every native pixel supervised:1024 resampling, trust exclusion and visible threshold apply')
    if (DATA/'build_protocol_v2.json').exists():assert read(DATA/'build_protocol_v2.json')==build
    else:write(DATA/'build_protocol_v2.json',build)
    trainrefs={r['dataset_id']:r for r in read(OLD/'train.json')};devrefs={r['dataset_id']:r for r in read(DEV/'validation.json')}
    assert set(trainrefs).isdisjoint(devrefs)
    torch.set_num_threads(4);detector=NativeZooScratchDetector(ROOT/lock['detector_config'],'cuda')
    train=[];val=[];entries=[];donors=[];start=time.monotonic()
    for di,d in enumerate(plan['materials']):
        image,meta=normalized_donor(d);donors.append(dict(texture=d['texture'],sha256=d['texture_sha256'],**meta))
        for vi,view in enumerate(d['views']):
            alpha=view_alpha(image,view,meta['original_size'])
            for v in view['variants']:
                cid=f'tex{Path(d["texture"]).stem}_v{vi:02d}_{v["tone"]}'
                auto=vi==0 and v['tone']=='light'
                r=make_row(cid,trainrefs[v['train_photo_id']],alpha,v['tone'],'train',d['texture'],vi,detector if auto else None)
                r['donor_weight']=1/len(d['views']);train.append(r)
                for condition in (['full_coverage','automatic'] if auto else ['full_coverage']):
                    full=condition=='full_coverage';repair=r['full_coverage_repair_pixels'] if full else r['repair_pixels'];protect=r['full_coverage_protect_pixels'] if full else r['protect_pixels']
                    if not repair and not protect:continue
                    entries.append(dict(id=cid+'__'+condition,row_id=cid,source=r['source'],sampling_group=r['sampling_group'],condition=condition,
                        condition_mask=r['full_coverage_condition' if full else 'automatic'],repair_mask=r['full_coverage_repair' if full else 'repair'],protect_mask=r['full_coverage_protect' if full else 'protect'],
                        role='repair' if repair else 'protect_only',donor_weight=r['donor_weight'] if full else 1.0))
                if vi==0 and v['tone']==('light' if di%2==0 else 'dark'):
                    val.append(make_row(cid,devrefs[v['dev_photo_id']],alpha,v['tone'],'validation',d['texture'],vi,detector))
        write(OUT/'execution.json',dict(stage='prepare_data',materials=di+1,total=250,train_pairs=len(train),seconds=time.monotonic()-start))
        if (di+1)%10==0:print(f'Donors {di+1}/250; {len(train)} training pairs; {time.monotonic()-start:.0f}s',flush=True)
    zero=np.zeros((1024,1024),np.uint8)
    for i,(sid,ref) in enumerate(sorted(trainrefs.items())):
        r=make_row(sid+'_identity',ref,zero,'light','train',None,0,detector);train.append(r)
        if r['protect_pixels']:
            entries.append(dict(id=r['id']+'__automatic',row_id=r['id'],source=r['source'],sampling_group=sid,condition='automatic',
                condition_mask=r['automatic'],repair_mask=r['repair'],protect_mask=r['protect'],role='normal_only',donor_weight=1.0))
        if (i+1)%50==0:print(f'Identity {i+1}/568',flush=True)
    assert len(train)==1934 and len(val)==250 and len({r['texture'] for r in val})==250
    assert {r['source'] for r in train}.isdisjoint({r['source'] for r in val})
    assert all(r['full_coverage_repair_pixels']>0 for r in train if r['texture'])
    # Independent recomposition checks every saved input, not just the renderer arrays.
    for r in train+val:
        clean=array(r['target']).astype(np.float64);a=array(r['alpha'],'L').astype(np.float64)[...,None]/255
        inp=array(r['input']);assert np.array_equal(np.rint(clean*(1-a)+np.array(r['degradation']['color_rgb'])*a).astype(np.uint8),inp)
        selected=array(r['full_coverage_condition'],'L')>0;delta=np.abs(inp.astype(np.int16)-clean.astype(np.int16)).max(2)
        assert np.array_equal(selected,(delta>=24)&(a[...,0]>0)&(array(r['trusted_reference'],'L')>0))
    write(DATA/'train.json',train);write(DATA/'validation.json',val);write(DATA/'training_conditions.json',entries);write(DATA/'donors.json',donors)
    write(DATA/'protocol.json',dict(schema='sdxl_effective_supervision_v2',method='original SDXL Inpainting + LoRA',build_protocol_sha256=sha(DATA/'build_protocol_v2.json'),resolution=1024,role_policy='known visible repair + fixed automatic repair/protection + identity protection'))
    result=dict(passed=True,materials=250,training_photo_sources=len(trainrefs),validation_photo_sources=len(devrefs),train_pairs=len(train),damaged_train_pairs=1366,identity_pairs=568,validation_pairs=len(val),training_conditions=len(entries),condition_counts=dict(Counter(e['condition']+':'+e['role'] for e in entries)),source_disjoint=True,all_materials_have_nonempty_repair=True,independent_recomposition_exact=True,mask_recomputed_exact=True,seconds=time.monotonic()-start)
    write(DATA/'verification.json',result);write(OUT/'data_ready.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
