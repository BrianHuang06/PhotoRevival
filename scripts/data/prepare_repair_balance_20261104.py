"""Add white-loss targets and cache actual automatic-mask repair inputs."""
from pathlib import Path
import sys,os,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch,cv2
from PIL import Image
from photo_revival.repair_balance_research import OUT,PREV,read,write,sha,fill
from photo_revival.lama_preserve_research import OLD,PreserveLaMa,tensor
from photo_revival.native_zoo_detection import NativeZooScratchDetector

def main():
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():print('PREPARED');return
    p=read(PREV/'protocol.json');oldrows=read(PREV/'manifest.json');detectors=[NativeZooScratchDetector(d['config'],'cuda') for d in p['detectors']]
    extras=[];folder=OUT/'white_pairs';folder.mkdir(exist_ok=True)
    # Extract only Material loss / Peel connected shapes, not folds or normal structures.
    templates=[]
    for r in read(OLD/'protocol.json')['train']:
        if sum(r['counts'].get(str(c),0) for c in [1,2])<300:continue
        g=np.array(Image.open(ROOT/r['annotation']));small=cv2.resize(np.isin(g,[1,2]).astype(np.uint8),(768,768),interpolation=cv2.INTER_NEAREST)
        n,labels,stats,_=cv2.connectedComponentsWithStats(small)
        for k in np.argsort(stats[1:,4])[-2:]+1:
            x,y,w,h,area=stats[k]
            if area<100 or min(w,h)<6:continue
            templates.append((labels[y:y+h,x:x+w]==k).astype(np.uint8))
    assert len(templates)>5
    for i,r in enumerate(x for x in oldrows if x['split']=='train' and x['kind']=='normal'):
        with np.load(r['path']) as z:a=z['y'];valid=z['valid']
        for k in range(2):
            rng=np.random.default_rng(2026110410+i*2+k);shape=templates[int(rng.integers(len(templates)))];alpha=np.zeros((512,512),np.float32)
            if k==0:ww,hh=int(rng.integers(150,440)),int(rng.integers(7,42))
            else:ww,hh=int(rng.integers(35,190)),int(rng.integers(35,190))
            patch=cv2.resize(shape,(ww,hh),interpolation=cv2.INTER_NEAREST).astype(np.float32)
            patch=cv2.morphologyEx(patch,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
            top,left=int(rng.integers(0,513-hh)),int(rng.integers(0,513-ww));alpha[top:top+hh,left:left+ww]=patch
            alpha*=valid;layer=np.clip(rng.uniform(220,255)+rng.normal(0,1.5,(512,512,1)),0,255)
            x=np.clip(np.rint(a*(1-alpha[...,None])+layer*alpha[...,None]),0,255).astype(np.uint8)
            damage=(np.max(np.abs(x.astype(np.int16)-a.astype(np.int16)),2)>2).astype(np.uint8)*valid
            key=f'white_{i:03d}_{k}';path=folder/(key+'.npz')
            if not path.exists():
                scores=[d.detect_with_details(x).score for d in detectors]
                np.savez_compressed(path,x=x,y=a,valid=valid,damage=damage,score0=scores[0],score1=scores[1])
            extras.append(dict(id=key,path=str(path),sha256=sha(path),source=r['source'],split='train',kind='white_loss',damage_pixels=int(damage.sum())))
        if (i+1)%20==0:print('WHITE SOURCES/CROPS',i+1,flush=True)
    rows=oldrows+extras;cache=OUT/'repair_inputs';cache.mkdir(exist_ok=True)
    model=PreserveLaMa().load_adapted(PREV/'trained/endpoint.pt').eval();records=[]
    for i,r in enumerate(rows):
        assert sha(r['path'])==r['sha256']
        with np.load(r['path']) as z:a=z['x'];v=z['valid'];scores=[z['score0'],z['score1']]
        path=cache/(r['id']+'.npz')
        if not path.exists():
            values={}
            for di,s in enumerate(scores):
                m=(s>=.1).astype(np.uint8)*255
                if m.any():
                    with torch.inference_mode():result=model(tensor(a),torch.from_numpy((m>0).astype(np.float32))[None,None].cuda(),torch.from_numpy(s)[None,None].cuda())[0]
                    output=np.clip(np.rint(result[0].permute(1,2,0).cpu().numpy()*255),0,255).astype(np.uint8)
                else:output=a.copy()
                values[f'preserve{di}']=output;values[f'telea{di}']=fill(a,m)
            np.savez_compressed(path,**values)
        records.append(dict(**r,cache=str(path),cache_sha256=sha(path),usable=[bool(((s>=.1)&(v>0)).any()) for s in scores]))
        if (i+1)%100==0:print('CACHE',i+1,'/',len(rows),flush=True)
    write(OUT/'manifest.json',records)
    protocol=dict(previous=str(PREV),previous_protocol_sha256=sha(PREV/'protocol.json'),preserve_sha256=sha(PREV/'trained/endpoint.pt'),
        data_runner_sha256=sha(__file__),model_sha256=sha(ROOT/'src/photo_revival/repair_balance_research.py'),manifest_sha256=sha(OUT/'manifest.json'),
        steps=1200,seed=202611041,arms={'balanced':{'damage_weight':3.,'normal_weight':2.,'anchor_weight':1.},'recovery':{'damage_weight':5.,'normal_weight':2.,'anchor_weight':1.}},
        selection_sources=['clean_181','clean_190','clean_192','clean_4'],confirmation_sources=['clean_186','clean_193','clean_195','clean_63'],
        selection='On selection sources/recent detector, require normal MAE <= previous + .35*(A-previous), overall damage MSE <= 1.10*A and scratch/target_scratch/loss MSE <= 1.15*A. Among passing arms minimize .6*(normal MAE/A)+.4*(damage MSE/A). If none pass, mark exploratory only. Confirmation sources cannot change the selected arm.',
        schedule='Repeat 4-step cycle: scratch, white/loss, scratch/wear, normal controls; each step alternates frozen automatic detectors randomly; all exact masks, no manual repair masks.',
        training_scope='Frozen prior preservation LaMa model; train one new local-fill correction head with Telea as deterministic proposal. Not another LaMa backbone finetune.',
        supervision='Paired target for damage/normal, previous output anchor on known normal only, oracle blend target derived from paired RGB for proposal selection, valid-pixel gradients and VGG16 perception.',
        counts=dict(collections.Counter(r['split']+'_'+r['kind'] for r in records)),templates=len(templates),
        limitations=p['limitations']+['Added white shapes use real train peel/loss silhouettes with synthetic appearance; existing112 development pairs unchanged.', 'Selection/confirmation split is new within an already inspected development set, not blind.', 'A correction head blends learned preservation and deterministic local fill; original LaMa weights remain frozen.'],
        default_changed=False)
    write(OUT/'protocol.json',protocol);print('DATA COMPLETE',protocol['counts'],flush=True)
if __name__=='__main__':main()
