"""Expanded independent backgrounds, exact injected positives, real-label negatives."""
from pathlib import Path
import sys,collections,random
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch,cv2
from PIL import Image,ImageOps
from photo_revival.scope_refiner_research import OUT,DETECTOR,BASE_SHA,read,write,sha
from photo_revival.lama_preserve_research import OUT as PREV
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from scripts.training.train_single_multiscale_20261103 import grouped
TARGET=[1,2,3,4,5,6,7,9,13]

def render(a,valid,kind,seed,templates):
    rng=np.random.default_rng(seed);alpha=np.zeros((512,512),np.float32)
    if kind in ['wide_white','wide_dark']:
        pts=np.stack([np.linspace(-30,542,24),np.clip(rng.uniform(80,430)+np.cumsum(rng.normal(0,8,24)),20,492)],1).astype(np.int32)
        width=int(rng.integers(7,55));paint=np.zeros((512,512),np.uint8)
        for i in range(23):cv2.line(paint,tuple(pts[i]),tuple(pts[i+1]),255,max(2,int(width*rng.uniform(.6,1.4))),cv2.LINE_AA)
        if rng.random()<.6:
            q=pts[int(rng.integers(4,20))];cv2.line(paint,tuple(q),tuple(np.clip(q+rng.integers(-100,101,2),0,511)),255,max(1,width//5),cv2.LINE_AA)
        alpha=paint.astype(np.float32)/255
        noise=cv2.resize(rng.uniform(.75,1,(64,64)).astype(np.float32),(512,512));alpha*=noise
        alpha[alpha>.78]=1
        if rng.random()<.5:alpha=alpha.T.copy()
        if rng.random()<.25:alpha*=rng.uniform(.4,.75)
    else:
        shape=templates[int(rng.integers(len(templates)))];h,w=int(rng.integers(45,190)),int(rng.integers(45,240));top,left=int(rng.integers(0,513-h)),int(rng.integers(0,513-w))
        alpha[top:top+h,left:left+w]=cv2.resize(shape,(w,h),interpolation=cv2.INTER_NEAREST)
        if seed%2:alpha=cv2.GaussianBlur(alpha,(0,0),1)*cv2.resize(rng.uniform(.3,.8,(32,32)).astype(np.float32),(512,512))
    alpha*=valid;level=rng.uniform(5,45) if kind=='wide_dark' else rng.uniform(220,255)
    color=np.clip(level+rng.normal(0,2,(512,512,1)),0,255)
    x=np.clip(np.rint(a*(1-alpha[...,None])+color*alpha[...,None]),0,255).astype(np.uint8)
    d=((np.max(np.abs(x.astype(np.int16)-a.astype(np.int16)),2)>=3)&(alpha>.02)&(valid>0)).astype(np.uint8)
    return x,d

def main():
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if (OUT/'protocol.json').exists():print('PREPARED');return
    backgrounds=read(OUT/'backgrounds.json');old=read(ROOT/'artifacts/evaluations/targeted_pairs_20261103/protocol.json');det=NativeZooScratchDetector(DETECTOR,'cuda')
    folder=OUT/'samples';folder.mkdir(exist_ok=True);templates=[];records=[]
    for r in old['train']:
        g=np.array(Image.open(ROOT/r['annotation']));g=cv2.resize(np.isin(g,[1,2,13]).astype(np.uint8),(768,768),interpolation=cv2.INTER_NEAREST)
        n,l,stats,_=cv2.connectedComponentsWithStats(g)
        for j in np.argsort(stats[1:,4])[-2:]+1:
            x,y,w,h,area=stats[j]
            if area>=100 and min(w,h)>=5:templates.append((l[y:y+h,x:x+w]==j).astype(np.float32))
    assert templates
    for i,r in enumerate(backgrounds):
        with np.load(r['crop_path']) as z:a=z['image'];valid=z['valid']
        ref=folder/(r['id']+'_reference.npz')
        if not ref.exists():np.savez_compressed(ref,image=a,score=det.detect_with_details(a).score.astype(np.float16),valid=valid)
        for k,kind in enumerate(['wide_white','wide_dark','peel_wear']):
            key=r['id']+'_'+kind;path=folder/(key+'.npz');seed=2026110470+i*3+k
            if not path.exists():
                x,d=render(a,valid,kind,seed,templates);s=det.detect_with_details(x).score
                # Unknown existing marks are not clean segmentation labels.
                labels=np.full(d.shape,255,np.uint8);labels[d>0]=1
                np.savez_compressed(path,image=x,score=s.astype(np.float16),labels=labels,damage=d,valid=valid)
            records.append(dict(id=key,kind=kind,split=r['split'],source=r['id'],path=str(path),sha256=sha(path),reference=str(ref),reference_sha256=sha(ref),supervision='exact injected-positive labels; outside injection unknown, weak old-score consistency only',seed=seed))
        if (i+1)%30==0:print('BACKGROUNDS',i+1,'/',len(backgrounds),flush=True)
    # Original ARTeFACT labelled TRAIN photos only. Preserve its97/33 split.
    for i,r in enumerate(old['train']):
        with Image.open(ROOT/r['image']) as im:a=np.array(ImageOps.exif_transpose(im).convert('RGB'))
        g=np.array(Image.open(ROOT/r['annotation']));assert a.shape[:2]==g.shape
        rng=np.random.default_rng(2026110480+i);h,w=g.shape
        for k in range(4):
            scale=1 if k<2 else .5;hh,ww=max(512,round(h*scale)),max(512,round(w*scale))
            x=cv2.resize(a,(ww,hh),interpolation=cv2.INTER_AREA);gg=cv2.resize(g,(ww,hh),interpolation=cv2.INTER_NEAREST)
            wanted=np.isin(gg,[1,2,13] if k%2==0 else TARGET);loc=np.argwhere(wanted)
            if len(loc):cy,cx=loc[int(rng.integers(len(loc)))];top=int(np.clip(cy-256,0,hh-512));left=int(np.clip(cx-256,0,ww-512))
            else:top=int(rng.integers(hh-511));left=int(rng.integers(ww-511))
            x=x[top:top+512,left:left+512];gt=gg[top:top+512,left:left+512];labels=np.full(gt.shape,255,np.uint8);labels[gt==0]=0;labels[np.isin(gt,TARGET)]=1
            key=f'real_{r["review_id"]}_{k}';path=folder/(key+'.npz')
            if not path.exists():np.savez_compressed(path,image=x,score=det.detect_with_details(x).score.astype(np.float16),labels=labels,damage=(labels==1).astype(np.uint8),valid=(labels!=255).astype(np.uint8))
            records.append(dict(id=key,kind='real',split='train',source=r['review_id'],path=str(path),sha256=sha(path),original_image_sha256=r['image_sha256'],annotation_sha256=r['annotation_sha256'],supervision='original ART annotation0 normal, target classes positive, others ignored'))
        if (i+1)%20==0:print('LABELLED',i+1,flush=True)
    for r in read(PREV/'manifest.json'):
        if r['split']!='train' or r['kind'] not in ['normal','target_normal','real_normal']:continue
        with np.load(r['path']) as z:a=z['x'];v=z['valid'];s=z['score1']
        path=folder/('control_'+r['id']+'.npz');labels=np.where(v>0,0,255).astype(np.uint8)
        if not path.exists():np.savez_compressed(path,image=a,score=s.astype(np.float16),labels=labels,damage=np.zeros(v.shape,np.uint8),valid=v)
        records.append(dict(id='control_'+r['id'],kind='normal_control',split='train',source=r['source'],path=str(path),sha256=sha(path),supervision='inherited reviewed/annotated normal ROI; all uncertain pixels ignored'))
    val=sorted(old['validation'],key=lambda r:r['review_id']);rng=random.Random(202611047);rng.shuffle(val)
    write(OUT/'manifest.json',records);train={r['source'] for r in records if r['split']=='train'};dev={r['source'] for r in records if r['split']=='development'};test={r['source'] for r in records if r['split']=='test'};assert not train&dev and not train&test and not dev&test
    write(OUT/'protocol.json',dict(seed=202611047,steps=3600,batch_size=2,lr=2e-4,thresholds=[.1,.3,.5,.7],primary_threshold_rule='Development only: real normal FPR<=old010, real target recall>=.95*old010, synthetic injected core recall>=old010+.10. Among passing minimize .6*normal_FPR/old_FPR+.4*(1-core_recall)/(1-old_core_recall). If none pass choose minimum score and mark exploratory.',
        source_split_sha256=sha(OUT/'source_split.json'),manifest_sha256=sha(OUT/'manifest.json'),data_script_sha256=sha(__file__),model_sha256=sha(ROOT/'src/photo_revival/scope_refiner_research.py'),detector_config=str(DETECTOR),detector_config_sha256=sha(DETECTOR),detector_checkpoint_sha256=read(DETECTOR)['checkpoint_sha256'],repair_base_sha256=BASE_SHA,
        counts=dict(collections.Counter(r['split']+'_'+r['kind'] for r in records)),source_counts={k:len({r['source'] for r in records if r['split']==k}) for k in ['train','development','test']},background_source_count=len(backgrounds),real_train=old['train'],real_development=val[:16],real_test=val[16:],historical=old['comparison'],real_validation=old['validation'],
        negatives='Real original annotations and inherited reviewed normal controls only. New archive background outside injected damage is NOT asserted clean; teacher scores provide weak consistency, never evaluation truth.',
        geometry='Refiner native512 overlapping stride384; fixed pretrained LaMa native512/core384; generated core,2px inner boundary mix; outside predicted mask exact original; no Telea in new repair path.',
        evaluation='Freeze checkpoint and threshold on40 new background sources+16 labelled development photos. Then evaluate50 separate backgrounds+17 labelled test photos and all69 historical regression photos. Partial background labels cannot yield valid full-image precision.',
        limits=['Approximate pHash source grouping is not a proof of all same-scene independence.','New holdouts excluded from this branch and recent experiments; unknown exposure in older/pretrained models.','Source photos may contain existing damage. Synthetic targets mean pre-injection reference, not globally clean truth.','Historical69 images are regressions, not blind tests.','This changes data and mask architecture together; not an isolated causal data-size ablation.'],default_changed=False))
    print('DATA READY',collections.Counter(r['split'] for r in records),flush=True)
if __name__=='__main__':main()
