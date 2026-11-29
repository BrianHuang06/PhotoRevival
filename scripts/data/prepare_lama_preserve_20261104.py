"""Paired repair targets with frozen automatic masks and source-separated validation."""
from pathlib import Path
import sys, os
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np, cv2, torch
from PIL import Image,ImageOps
from photo_revival.lama_preserve_research import OUT,OLD,BASE,BASE_SHA,read,write,sha
from photo_revival.current_restoration import CONFIG,HEAD
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from scripts.training.train_artefact_real import fingerprints

PAIRS=ROOT/'artifacts/datasets/targeted_normal_pairs_20261103'
RECENT=OLD/'trained/detector.json'
HOLD={181,186,190,192,193,195}
def rgb(path):
    with Image.open(path) as im:return np.array(ImageOps.exif_transpose(im).convert('RGB'))
def crops(a):
    h,w=a.shape[:2]
    for scale in [1.,min(1.,512/max(h,w))]:
        z=cv2.resize(a,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA) if scale!=1 else a
        hh,ww=z.shape[:2];valid=np.ones((hh,ww),np.uint8)
        pad=((0,max(0,512-hh)),(0,max(0,512-ww)))
        z=np.pad(z,(*pad,(0,0)),mode='reflect');valid=np.pad(valid,pad)
        for top,left in ([(0,0),(z.shape[0]-512,z.shape[1]-512)] if scale==1 else [(0,0)]):
            yield z[top:top+512,left:left+512].copy(),valid[top:top+512,left:left+512].copy()

def synth(a,valid,kind,seed,shapes):
    rng=np.random.default_rng(seed);shape=np.zeros((512,512),np.uint8)
    if kind=='scratch':
        for _ in range(int(rng.integers(4,14))):
            pts=rng.integers(5,507,(int(rng.integers(2,5)),2)).astype(np.int32)
            cv2.polylines(shape,[pts],False,255,int(rng.integers(1,5)),cv2.LINE_AA)
        alpha=shape.astype(np.float32)/255*float(rng.uniform(.5,1))
    else:
        template=shapes[int(rng.integers(len(shapes)))]
        ys,xs=np.where(template)
        box=template[ys.min():ys.max()+1,xs.min():xs.max()+1]
        hh,ww=int(rng.integers(100,350)),int(rng.integers(100,350))
        patch=cv2.resize(box,(ww,hh),interpolation=cv2.INTER_NEAREST)
        y,x=int(rng.integers(0,513-hh)),int(rng.integers(0,513-ww));shape[y:y+hh,x:x+ww]=patch*255
        if kind=='wear':
            alpha=cv2.GaussianBlur(shape.astype(np.float32)/255,(0,0),1.5)*float(rng.uniform(.18,.65))
            grain=cv2.resize(rng.uniform(.3,1,(64,64)).astype(np.float32),(512,512),interpolation=cv2.INTER_LINEAR)
            alpha*=grain
        else:alpha=shape.astype(np.float32)/255
    alpha*=valid
    value=float(rng.uniform(215,255) if rng.random()<.7 else rng.uniform(0,40))
    layer=np.clip(value+rng.normal(0,2,(512,512,1)),0,255)
    result=np.clip(np.rint(a*(1-alpha[...,None])+layer*alpha[...,None]),0,255).astype(np.uint8)
    return result,(np.max(np.abs(result.astype(np.int16)-a.astype(np.int16)),axis=2)>2).astype(np.uint8)

def main():
    torch.set_num_threads(4);cv2.setNumThreads(1)
    OUT.mkdir(parents=True,exist_ok=True);folder=OUT/'pairs';folder.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists(): print('DATA ALREADY FROZEN');return
    p=read(OLD/'protocol.json');mining=read(OLD/'mining.json')['records']
    real=[r for r in mining if r['kind']=='real'];shapes=[]
    for r in real:
        assert sha(r['labels'])==r['labels_sha256'];g=np.array(Image.open(r['labels']))
        if (g==1).sum()>100:shapes.append((g==1).astype(np.uint8))
    assert shapes
    detectors=[NativeZooScratchDetector(CONFIG,'cuda'),NativeZooScratchDetector(RECENT,'cuda')]
    records=[];source_records=[]
    def add(a,target,valid,damage,split,kind,source,description):
        key=f'{split}_{len(records):04d}';path=folder/(key+'.npz')
        if path.exists():
            with np.load(path) as z:
                assert np.array_equal(z['x'],a) and np.array_equal(z['y'],target) and np.array_equal(z['valid'],valid)
                selected=[int((z[f'score{k}']>=.1).sum()) for k in range(2)]
        else:
            scores=[d.detect_with_details(a).score for d in detectors]
            np.savez_compressed(path,x=a,y=target,valid=valid,damage=damage,score0=scores[0],score1=scores[1])
            selected=[int((s>=.1).sum()) for s in scores]
        records.append(dict(id=key,path=str(path),sha256=sha(path),split=split,kind=kind,source=source,
                            valid_pixels=int(valid.sum()),damage_pixels=int(damage.sum()),automatic_selected=selected,description=description))
        if len(records)%40==0:print('PAIRS',len(records),flush=True)
    for source in p['clean_training_sources']:
        n=int(source['name'].replace('lrp_img','').split('.')[0])
        if n==63:continue # Existing targeted development source, never replay whole photo.
        assert sha(source['path'])==source['sha256']
        split='development' if n in HOLD else 'train';sid='clean_'+str(n)
        source_records.append(dict(id=sid,path=source['path'],sha256=source['sha256'],split=split,role='reviewed_normal_source'))
        for ci,(a,v) in enumerate(crops(rgb(source['path']))):
            for ki,kind in enumerate(['normal','scratch','wear','loss']):
                x,d=(a,np.zeros_like(v)) if kind=='normal' else synth(a,v,kind,2026110400+n*100+ci*4+ki,shapes)
                add(x,a,v,d,split,kind,sid,dict(crop=ci,seed=2026110400+n*100+ci*4+ki,shape_source='ARTeFACT train annotations only'))
    for r in read(PAIRS/'manifest.json')['samples']:
        assert sha(PAIRS/r['image'])==r['image_sha256'];assert sha(PAIRS/r['labels'])==r['labels_sha256']
        a=rgb(PAIRS/r['image']);target=rgb(PAIRS/r['clean']);g=np.array(Image.open(PAIRS/r['roi_labels']))
        v=(g==0).astype(np.uint8);damage=(np.max(np.abs(a.astype(np.int16)-target.astype(np.int16)),axis=2)>2).astype(np.uint8)*v
        add(a,target,v,damage,r['split'],'target_normal' if r['kind']=='normal_control' else 'target_scratch','clean_'+str(r['source_id']),dict(manifest_id=r['id'],region=r['region']))
    for r in real:
        assert sha(r['image'])==r['image_sha256'];a=rgb(r['image']);g=np.array(Image.open(r['labels']));v=(g==0).astype(np.uint8)
        add(a,a,v,np.zeros_like(v),'train','real_normal',r['source_id'],dict(mining_id=r['id'],label_source='ARTeFACT annotation 0 only; all actual damage ignored'))
    # Whole-source split, including targeted regions and whole-image controls.
    trains={r['source'] for r in records if r['split']=='train'};devs={r['source'] for r in records if r['split']=='development'}
    assert not trains&devs
    # Exact/source pHash review includes full/inset/mirror variants.
    compare=[(r['id'],r['path']) for r in p['comparison']]+[(r['review_id'],str(ROOT/r['image'])) for r in p['validation']]
    heldfps=[(name,fingerprints({'image':path})) for name,path in compare]
    audits=[]
    for r in source_records:
        fp=fingerprints({'image':r['path']});matches=[name for name,hf in heldfps if min((a^b).bit_count() for a in fp for b in hf)<=10]
        assert not matches,(r['id'],matches)
        audits.append(dict(source=r['id'],historical_or_validation_matches=matches))
    write(OUT/'manifest.json',records);write(OUT/'overlap_audit.json',audits)
    from collections import Counter
    protocol=dict(date='2026-11-04',seed=20261104,steps=1200,batch_size=1,decoder_lr=1e-5,fusion_lr=2e-4,
        pretrained=str(BASE),pretrained_sha256=BASE_SHA,detectors=[dict(config=str(c),config_sha256=sha(c),checkpoint_sha256=read(c)['checkpoint_sha256'],threshold=.1) for c in [CONFIG,RECENT]],
        A=str(HEAD),A_sha256=sha(HEAD),manifest_sha256=sha(OUT/'manifest.json'),data_runner_sha256=sha(__file__),
        train_source_ids=sorted(trains),development_source_ids=sorted(devs),normal_sources=source_records,
        counts=dict(Counter(r['split']+'_'+r['kind'] for r in records)),comparison=p['comparison'],validation=p['validation'],
        trained='LaMa decoder convolutions 24,27,30,34 + original-preserving fusion; FFC backbone and normalization frozen',
        losses='Selected valid damage L1 + 2*selected valid normal L1 + .2*boundary-safe gradient + .05*frozen VGG16 feature L1',
        schedule='75% damaged paired samples, 25% normal-only controls; choose one of two frozen detectors per step. Horizontal flip only. 25% of training masks dilated 1-3px; exact masks used for evaluation.',
        geometry='Native512, halo64/core384 output; same original-mask writeback for every arm; no enhancement',
        selection='Fixed final 1200-step checkpoint; no best-epoch selection on the historical photos',
        limitations=['Reviewed normal sources and ROI labels are not independent gold; uncertain pixels ignored.',
                    'Wear/loss layers use real training damage silhouettes but synthetic appearance; not proof of real-world realism.',
                    'Development sources held out from this repair adaptation, may have appeared in earlier detector/model history.',
                    '69 photos are historical regressions, not a new blind test. No clean restoration targets for their damaged pixels.',
                    'Partial decoder finetuning with VGG/gradient preservation objectives, not reproduction of full LaMa adversarial training.'],default_changed=False)
    write(OUT/'protocol.json',protocol);print('DATA FROZEN',protocol['counts'],flush=True)
if __name__=='__main__':main()
