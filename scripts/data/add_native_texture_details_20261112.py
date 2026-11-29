"""Immutable child release: add one native-scale donor crop in each polarity."""
from pathlib import Path
import json,time
import numpy as np
from PIL import Image
from photo_revival.training.supervision_lora_trainer import read,write,sha
from scripts.data import prepare_all_textures_20261112_v2 as renderer

ROOT=Path(__file__).resolve().parents[2]
BASE=Path('D:/PhotoRevivalData/datasets/all_textures1024_20261112')
DEST=Path('D:/PhotoRevivalData/datasets/all_textures1024_detail_20261112')
OUT=ROOT/'artifacts/evaluations/all_textures1024_20261112'

def crop_alpha(path,meta):
    with Image.open(path) as im:
        original=im.convert('L');w,h=original.size
    small=original.copy();small.thumbnail((4096,4096),Image.Resampling.LANCZOS)
    a=np.asarray(small,dtype=np.float32)
    if meta['inverted']:a=255-a
    a=np.clip((a-meta['floor'])/(meta['ceiling']-meta['floor']),0,1)
    integral=np.pad(a.cumsum(0,dtype=np.float64).cumsum(1),((1,0),(1,0)));dw,dh=small.size
    side=min(1024,w,h);step=max(1,side//2)
    xx=sorted(set(list(range(0,w-side+1,step))+[w-side]));yy=sorted(set(list(range(0,h-side+1,step))+[h-side]))
    candidates=[]
    for y in yy:
        for x in xx:
            l,t,r,b=round(x*dw/w),round(y*dh/h),round((x+side)*dw/w),round((y+side)*dh/h)
            score=integral[b,r]-integral[t,r]-integral[b,l]+integral[t,l]
            candidates.append((float(score),-y,-x))
    _,ny,nx=max(candidates);x,y=-nx,-ny;box=[x,y,x+side,y+side]
    patch=original.crop(box)
    if side!=1024:patch=patch.resize((1024,1024),Image.Resampling.LANCZOS)
    values=np.asarray(patch,dtype=np.float32)
    if meta['inverted']:values=255-values
    alpha=np.rint(np.clip((values-meta['floor'])/(meta['ceiling']-meta['floor']),0,1)*255*.78).astype(np.uint8)
    return alpha,dict(crop_box=box,native_side=side,output_size=[1024,1024],selection='Highest summed globally normalized donor intensity on deterministic half-window grid; chosen before any model results',candidate_windows=len(candidates))

def main():
    assert read(BASE/'verification.json')['passed'];DEST.mkdir(parents=True,exist_ok=True)
    if (DEST/'verification.json').exists():assert read(DEST/'verification.json')['passed'];print('Native detail release already verified');return
    plan=read(ROOT/'artifacts/data/texture_learning_20261112/coverage_plan.json')
    protocol=dict(schema='all_texture_native_detail_child_v1',implementation_sha256=sha(__file__),base_release=str(BASE),
        base_hashes={str(BASE/(n+'.json')):sha(BASE/(n+'.json')) for n in ['train','validation','training_conditions','protocol','build_protocol_v2','verification','donors']},
        addition='500 native-scale paired crops, one1024-pixel donor crop per material in both light/dark tone; same global normalization, continuous alpha, visible>=24 masks; no synthetic marks/dilation',
        motivation='Full-view resizing can attenuate thin donor marks. Add native detail as well as existing full and overlapping views; not a claim every native pixel has been supervised.',
        validation='Unchanged250 full-view donor cases + prior116 regression +8 real photos. Native detail training is not an extra validation set.')
    if (DEST/'build_protocol.json').exists():assert read(DEST/'build_protocol.json')==protocol
    else:write(DEST/'build_protocol.json',protocol)
    train=read(BASE/'train.json');val=read(BASE/'validation.json');entries=read(BASE/'training_conditions.json');refs={r['dataset_id']:r for r in train};ids=sorted(refs)
    donors={r['texture']:r for r in read(BASE/'donors.json')};plans=[];start=time.monotonic();renderer.DATA=DEST
    for di,d in enumerate(plan['materials']):
        assert sha(d['original_path'])==d['texture_sha256'];alpha,meta=crop_alpha(d['original_path'],donors[d['texture']]);assigned=[]
        for ti,tone in enumerate(['light','dark']):
            cid='detail_tex'+Path(d['texture']).stem+'_'+tone;initial=(1366+di*2+ti)%len(ids)
            for retry in range(32):
                sid=ids[(initial+retry*2)%len(ids)]
                try:r=renderer.make_row(cid,refs[sid],alpha,tone,'train',d['texture'],100,None);break
                except AssertionError as exc:
                    if 'Empty visible repair' not in str(exc):raise
            else:raise RuntimeError('No nonempty visible native-detail pairing for '+cid)
            retry=r.get('reference_retry',retry)
            r['donor_weight']=1.0;r['native_detail']=meta;r['reference_retry']=retry;train.append(r)
            write(DEST/'train'/cid/'record.json',r)
            entries.append(dict(id=cid+'__full_coverage',row_id=cid,source=r['source'],sampling_group=r['sampling_group'],condition='full_coverage',
                condition_mask=r['full_coverage_condition'],repair_mask=r['full_coverage_repair'],protect_mask=r['full_coverage_protect'],role='repair',donor_weight=1.0))
            clean=renderer.array(r['target']).astype(np.float64);a=renderer.array(r['alpha'],'L').astype(np.float64)[...,None]/255;inp=renderer.array(r['input'])
            assert np.array_equal(np.rint(clean*(1-a)+np.array(r['degradation']['color_rgb'])*a).astype(np.uint8),inp)
            delta=np.abs(inp.astype(np.int16)-clean.astype(np.int16)).max(2)
            assert np.array_equal(renderer.array(r['full_coverage_condition'],'L')>0,(delta>=24)&(a[...,0]>0)&(renderer.array(r['trusted_reference'],'L')>0))
            assigned.append(dict(id=cid,source=r['source'],source_retry=retry,visible_pixels=r['visible_pixels']))
        plans.append(dict(texture=d['texture'],sha256=d['texture_sha256'],**meta,assignments=assigned))
        if (di+1)%25==0:print(f'Native details {di+1}/250; {time.monotonic()-start:.0f}s',flush=True)
        write(OUT/'execution.json',dict(stage='native_detail_data',materials=di+1,total=250,seconds=time.monotonic()-start))
    assert len(train)==2434 and len(val)==250
    assert {r['source'] for r in train}.isdisjoint({r['source'] for r in val})
    write(DEST/'train.json',train);write(DEST/'validation.json',val);write(DEST/'training_conditions.json',entries);write(DEST/'donors.json',list(donors.values()));write(DEST/'native_detail_plan.json',plans)
    write(DEST/'protocol.json',dict(schema='sdxl_effective_supervision_v2',resolution=1024,base_protocol_sha256=sha(BASE/'protocol.json'),build_protocol_sha256=sha(DEST/'build_protocol.json'),role_policy='Matched visible repair, equal donor loss weight in training; fixed automatic and identity protection'))
    result=dict(passed=True,materials=250,train_pairs=len(train),damaged_train_pairs=1866,identity_pairs=568,native_detail_pairs=500,validation_pairs=250,
        training_conditions=len(entries),training_photo_sources=568,validation_photo_sources=29,base_assets_unchanged=True,independent_recomposition_exact=True,source_disjoint=True,seconds=time.monotonic()-start)
    for name,digest in protocol['base_hashes'].items():assert sha(name)==digest
    write(DEST/'verification.json',result);write(OUT/'data_ready.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
