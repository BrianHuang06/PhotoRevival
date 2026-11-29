"""Source-separated opaque wide light/dark cracks, actual frozen detector masks."""
from pathlib import Path
import sys,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch,cv2
from photo_revival.wide_repair_research import OUT,BAL,PREV,read,write,sha,tensor
from photo_revival.lama_preserve_research import PreserveLaMa
from photo_revival.native_zoo_detection import NativeZooScratchDetector

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():print('PREPARED');return
    torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    old=read(BAL/'manifest.json');p=read(PREV/'protocol.json')
    detectors=[NativeZooScratchDetector(x['config'],'cuda') for x in p['detectors']]
    model=PreserveLaMa().load_adapted(PREV/'trained/endpoint.pt').eval()
    folder=OUT/'wide_pairs';folder.mkdir(exist_ok=True);rows=list(old)
    for i,r in enumerate(x for x in old if x['kind']=='normal'):
        with np.load(r['path']) as z:y=z['y'];valid=z['valid']
        for k,kind in enumerate(['wide_white','wide_dark']):
            key=f'wide_{r["id"]}_{k}';path=folder/(key+'.npz');cache=folder/(key+'_anchor.npz')
            if not path.exists():
                rng=np.random.default_rng(2026110450+i*2+k);mask=np.zeros((512,512),np.uint8)
                pts=np.stack([np.linspace(-15,527,7),np.clip(rng.uniform(90,420)+np.cumsum(rng.normal(0,22,7)),30,482)],1).astype(np.int32)
                width=int(rng.integers(8,49));cv2.polylines(mask,[pts],False,255,width,cv2.LINE_AA)
                if rng.random()<.5:mask=mask.T.copy()
                alpha=mask.astype(np.float32)/255*valid
                level=rng.uniform(225,255) if k==0 else rng.uniform(0,40)
                layer=np.clip(level+rng.normal(0,2,(512,512,1)),0,255)
                x=np.clip(np.rint(y*(1-alpha[...,None])+layer*alpha[...,None]),0,255).astype(np.uint8)
                d=(np.max(np.abs(x.astype(np.int16)-y.astype(np.int16)),2)>2).astype(np.uint8)*valid
                scores=[det.detect_with_details(x).score for det in detectors]
                np.savez_compressed(path,x=x,y=y,valid=valid,damage=d,score0=scores[0],score1=scores[1])
            with np.load(path) as z:x=z['x'];v=z['valid'];d=z['damage'];scores=[z['score0'],z['score1']]
            if not cache.exists():
                values={}
                for di,s in enumerate(scores):
                    m=torch.from_numpy((s>=.1).astype(np.float32))[None,None].cuda()
                    with torch.inference_mode():z=model(tensor(x),m,torch.from_numpy(s.astype(np.float32))[None,None].cuda())[0]
                    values[f'preserve{di}']=np.clip(np.rint(z[0].permute(1,2,0).cpu().numpy()*255),0,255).astype(np.uint8)
                np.savez_compressed(cache,**values)
            rows.append(dict(id=key,path=str(path),sha256=sha(path),source=r['source'],split=r['split'],kind=kind,damage_pixels=int(d.sum()),cache=str(cache),cache_sha256=sha(cache),usable=[bool(((s>=.1)&(v>0)).any()) for s in scores]))
        if (i+1)%20==0:print('WIDE DATA',i+1,flush=True)
    train={r['source'] for r in rows if r['split']=='train'};dev={r['source'] for r in rows if r['split']=='development'};assert train.isdisjoint(dev)
    write(OUT/'manifest.json',rows);prior=read(BAL/'protocol.json')
    write(OUT/'protocol.json',dict(seed=202611044,steps=1200,arms={'preserve':{'damage':1.5,'core':2.,'normal':4.,'anchor':2.},'repair':{'damage':2.,'core':4.,'normal':4.,'anchor':2.}},
        decoder_lr=5e-6,fusion_lr=1e-4,manifest_sha256=sha(OUT/'manifest.json'),parent_sha256=sha(PREV/'trained/endpoint.pt'),balance_sha256=sha(BAL/'recovery/endpoint.pt'),
        model_sha256=sha(ROOT/'src/photo_revival/wide_repair_research.py'),data_script_sha256=sha(__file__),selection_sources=prior['selection_sources'],confirmation_sources=prior['confirmation_sources'],counts=dict(collections.Counter(r['split']+'_'+r['kind'] for r in rows)),
        architecture='Train prior LaMa decoder and width-conditioned preservation fusion. FFC and BN frozen. No Telea input, target, teacher, loss or inference dependency. Old caches read preserve keys only.',
        supervision='Actual detector masks at0.1; paired known damage center (distance>=4px), boundary and normal separately; valid-only gradients/VGG; previous output anchor only on normal pixels. Training center labels never used at inference.',
        selection='Recent detector on selection sources only: normal MAE <= previous+.30*(A-previous) on original development pairs; original damage MSE <=1.03*balance; wide center MSE <=.95*balance; scratch,target_scratch,loss MSE <=1.10*balance. Choose normalized .6 normal/A + .2 original_damage/balance + .2 wide_core/balance among passing; otherwise best among normal-guard passing, exploratory only. Confirmation cannot change choice.',
        spatial='native512/core384/halo64 fixed to prior experiment; no enlarged padded input',
        limitations=['Synthetic opaque wide cracks are controlled targets, not new real damaged photos.','Existing development sources previously inspected, not blind.','Historical damaged regions have no clean truth.','Only decoder/fusion finetuning; no adversarial training.'],default_changed=False))
    print('PREPARED',collections.Counter(r['split'] for r in rows),flush=True)
if __name__=='__main__':main()
