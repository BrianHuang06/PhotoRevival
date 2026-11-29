"""Reviewed face targets and source-separated synthetic damage with automatic masks."""
from pathlib import Path
import sys,random,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,cv2,torch
from PIL import Image,ImageDraw
from photo_revival.face_loss_research import OUT,read,write,sha,face_grid
from photo_revival.current_restoration import CONFIG,HEAD
from photo_revival.native_zoo_detection import NativeZooScratchDetector
ACCEPT=[0,1,2,6,7,9,10,11,12,13,14,15,16,18,20,22,23,24,26,27,29,34,35,36,37,38,40,42,43,45,46,47,49,50,54,59,63,64,66,67,70,72,73,74,78,83,85,87,88,89,90,96,98,99,102,104,105]
# Same-person images must remain in the same partition (Monroe; two boy portraits).
CONFIRM={29,38,50,64,70,78,87};DEV_EXTRA={27,37,54}
def main():
    torch.set_num_threads(4);cv2.setNumThreads(1)
    if (OUT/'protocol.json').exists():print('ALREADY FROZEN');return
    sources=[r for r in read(OUT/'candidates.json') if int(r['key'][1:]) in ACCEPT]
    for r in sources:
        n=int(r['key'][1:]);r['original_split']=r['split']
        r['split']='confirmation' if r['split']=='test' or n in CONFIRM else 'development' if r['split']=='development' or n in DEV_EXTRA else 'train'
    write(OUT/'face_review.json',dict(accepted=sources,rejected=[r['key'] for r in read(OUT/'candidates.json') if int(r['key'][1:]) not in ACCEPT],
        method='Visual face inspection of candidate sheets; reject overt damage, severe blur, poor alignment. Only inner face ellipse is supervised; surrounding image unknown.',
        limitation='Visually reviewed reference faces, not independently adjudicated pristine ground truth. Known repeated identities grouped; identity-disjointness not guaranteed.'))
    detector=NativeZooScratchDetector(CONFIG,'cuda');folder=OUT/'pairs';folder.mkdir(exist_ok=True);rows=[]
    def add(x,y,v,d,split,kind,source,local,grid):
        key=f'{source}_{kind}';path=folder/(key+'.npz')
        score=detector.detect_with_details(x).score;mask=(score>=.1).astype(np.uint8)
        telea=cv2.inpaint(x,mask*255,3,cv2.INPAINT_TELEA);telea[mask==0]=x[mask==0]
        np.savez_compressed(path,x=x,y=y,valid=v,damage=d,mask=mask,telea=telea,local=local,grid=grid)
        rows.append(dict(id=key,path=str(path),sha256=sha(path),split=split,kind=kind,source=source,face=bool(grid.size),selected_valid=int((mask*v).sum()),selected_damage=int((mask*v*d).sum())))
    for r in sources:
        y=np.array(Image.open(r['crop']).convert('RGB'));pts=np.array(r['landmarks']);box=np.array(r['box']);v=np.zeros((512,512),np.uint8)
        cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
        cv2.ellipse(v,(round(cx),round(cy)),(round((box[2]-box[0])*.43),round((box[3]-box[1])*.44)),0,0,360,1,-1)
        local=np.zeros_like(v);eye_dist=np.linalg.norm(pts[0]-pts[1]);radius=max(8,round(eye_dist*.20))
        for p in [*pts[:2],(pts[3]+pts[4])/2]:cv2.circle(local,tuple(np.rint(p).astype(int)),radius,1,-1)
        local*=v;grid,mat=face_grid(pts)
        for ki,kind in enumerate(['normal','bright_thin','dark_thin','bright_wide','dark_wide','white_chip','mixed']):
            rng=np.random.default_rng(20261104+int(r['key'][1:])*100+ki);alpha=np.zeros_like(v)
            if kind!='normal':
                width=2 if 'thin' in kind else 6
                if kind=='white_chip':
                    p=pts[int(rng.integers(5))];cv2.ellipse(alpha,tuple(np.rint(p).astype(int)),(7,12),30,0,360,255,-1)
                else:
                    for j in range(3 if kind=='mixed' else 1):
                        p=pts[(ki+j)%5];dx=round(rng.uniform(-70,70));dy=round(rng.uniform(75,150))
                        pathpts=np.rint([p+[-dx,-dy],p+[rng.uniform(-6,6),0],p+[dx,dy]]).astype(np.int32)
                        cv2.polylines(alpha,[pathpts],False,255,width if kind!='mixed' else j+1,cv2.LINE_AA)
                opacity=alpha.astype(np.float32)/255*.9
                value=15 if 'dark' in kind else 245
                x=np.clip(np.rint(y*(1-opacity[...,None])+value*opacity[...,None]),0,255).astype(np.uint8)
            else:x=y.copy()
            d=(np.max(np.abs(x.astype(np.int16)-y.astype(np.int16)),axis=2)>2).astype(np.uint8)
            add(x,y,v,d,r['split'],kind,r['key'],local,grid)
        print('FACE',r['key'],len(rows),flush=True)
    # Replay reviewed non-face/normal targets; never use real_normal images as clean GT.
    prior=read(ROOT/'artifacts/evaluations/lama_preserve_20261104/manifest.json')
    face_orig={r['id']:r['split'] for r in sources}
    seen=set()
    for r in prior:
        if r['kind'] not in ('normal','scratch','wear','loss') or r['description'].get('crop')!=2:continue
        # Keep every source split consistent with the new face source split.
        split=face_orig.get(r['source'],r['split'])
        if r['source'] in face_orig:continue # Face sources appear only in the face pool.
        with np.load(r['path']) as z:x=z['x'];y=z['y'];v=z['valid'];d=z['damage']
        v=v.copy();v[:64]=0;v[-64:]=0;v[:,:64]=0;v[:,-64:]=0
        add(x,y,v,d,split,'replay_'+r['kind'],r['source'],np.zeros_like(v),np.empty((0,),np.float32));seen.add(r['source'])
    write(OUT/'manifest.json',rows)
    splits={s:{r['source'] for r in rows if r['split']==s} for s in ['train','development','confirmation']}
    assert not splits['train']&splits['development'] and not splits['train']&splits['confirmation'] and not splits['development']&splits['confirmation']
    protocol=dict(seed=20261104,steps=800,learning_rate=1e-5,batch_size=1,arms=['control','face'],
        A=str(HEAD),A_sha256=sha(HEAD),detector=str(CONFIG),detector_sha256=sha(CONFIG),manifest_sha256=sha(OUT/'manifest.json'),
        face_sources=dict(collections.Counter(r['split'] for r in sources)),pairs=dict(collections.Counter(r['split'] for r in rows)),
        source_splits={k:sorted(v) for k,v in splits.items()},architecture='Unchanged A including 64/255 Telea correction limit; exact automatic mask writeback',
        control_loss='selected damage MSE + normal L1 + .1 valid-region gradient L1',
        extra_face_loss='.05 ArcFace cosine distance + .5 eye/mouth normal L1 + .2 eye/mouth damage L1',
        schedule='Same seeded sample sequence in both arms. Face sources 75%, replay 25%; within face pool 25% normal controls. Final fixed 800-step checkpoint, no selection on historical images.',
        alignment='Target-only fixed 5-point similarity grid to RGB112, normalized [-1,1]. Frozen IR-SE50; gradient through prediction only. Unknown face surroundings held equal to target in both teacher inputs.',
        gates=dict(face_normal_mae_reduction_vs_control=.10,face_scratch_mse_max_ratio_vs_control=1.05,face_scratch_mse_max_ratio_vs_A=1.05,replay_damage_mse_max_ratio_vs_A=1.05),
        limitations=['Small source-separated pilot; synthetic bright/dark scratches and chips are not real damage ground truth.', 'Source holdouts apply to this adaptation only, not all historical model training.', 'Historical60 are regression examples, not blind validation.','Existing detector masks unchanged; missed damage remains outside the editable area.'],default_changed=False)
    write(OUT/'protocol.json',protocol);print('FROZEN',protocol['face_sources'],protocol['pairs'],flush=True)
if __name__=='__main__':main()
