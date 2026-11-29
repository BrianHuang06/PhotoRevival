"""Mine actual frozen-detector false selections from already separated target sources."""
from pathlib import Path
import sys,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,cv2,torch
from PIL import Image,ImageDraw
from photo_revival.structure_A_research import *
from photo_revival.current_restoration import CONFIG,HEAD,HEAD_SHA
from photo_revival.native_zoo_detection import NativeZooScratchDetector
TRANSFORMS=[(1,0,1),(.8,0,1),(1.2,0,1),(1,3,1),(1,-3,1),(.9,0,.85),(1.1,0,1.15),(1.2,2,.9)]
def main():
    torch.set_num_threads(4);cv2.setNumThreads(1);OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():print('ALREADY FROZEN');return
    assert sha(HEAD)==HEAD_SHA
    detector=NativeZooScratchDetector(CONFIG,'cuda');rows=[];mining=[];folder=OUT/'pairs';folder.mkdir(exist_ok=True)
    previous=read(OLD/'manifest.json');review=read(OLD/'face_review.json')['accepted'];faces={r['key']:r for r in review}
    # All existing source splits are inherited. Old confirmation is now a historical held-source regression.
    for r in previous:rows.append(dict(**r,pool='old',pair_family='old'))
    bases=[r for r in previous if r['kind'] in ('normal','replay_normal')]
    def add(base,key,x,y,v,d,s,description):
        score=detector.detect_with_details(x).score;mask=(score>=.1).astype(np.uint8)
        telea=cv2.inpaint(x,mask*255,3,cv2.INPAINT_TELEA);telea[mask==0]=x[mask==0]
        path=folder/(key+'.npz');np.savez_compressed(path,x=x,y=y,valid=v,damage=d,mask=mask,telea=telea,structure=s)
        rows.append(dict(id=key,path=str(path),sha256=sha(path),source=base['source'],split=base['split'],face=base['face'],kind=description['kind'],pool='hard',pair_family=description['family'],selected_valid=int((mask*v).sum()),selected_damage=int((mask*v*d).sum()),selected_structure_normal=int((mask*v*(1-d)*s).sum()),description=description))
    for bi,base in enumerate(bases):
        assert sha(base['path'])==base['sha256']
        z=arrays(base);original=z['y'];valid=z['valid'];candidates=[]
        points=np.array(faces[base['source']]['landmarks']) if base['face'] else None
        for ti,(scale,angle,gamma) in enumerate(TRANSFORMS):
            mat=cv2.getRotationMatrix2D((256,256),angle,scale)
            y=cv2.warpAffine(original,mat,(512,512),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
            y=np.rint(255*(y.astype(np.float32)/255)**gamma).astype(np.uint8)
            v=cv2.warpAffine(valid,mat,(512,512),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
            v[:64]=0;v[-64:]=0;v[:,:64]=0;v[:,-64:]=0
            pts=np.c_[points,np.ones(5)]@mat.T if points is not None else None
            s=structure(y,v,pts);mask=(detector.detect_with_details(y).score>=.1).astype(np.uint8)
            selected=int((mask*s*v).sum());candidates.append((selected,ti,y,v,s,pts,mask))
        ranked=sorted(candidates,key=lambda z:(-z[0],z[1]));selected=ranked[:2]
        for n,(count,ti,y,v,s,pts,mask) in enumerate(selected):
            family=f'{base["source"]}_t{ti}';key=family+'_normal'
            # Cache the exact detector result used to choose this training condition.
            telea=cv2.inpaint(y,mask*255,3,cv2.INPAINT_TELEA);telea[mask==0]=y[mask==0]
            path=folder/(key+'.npz');np.savez_compressed(path,x=y,y=y,valid=v,damage=np.zeros_like(v),mask=mask,telea=telea,structure=s)
            rows.append(dict(id=key,path=str(path),sha256=sha(path),source=base['source'],split=base['split'],face=base['face'],kind='hard_normal',pool='hard',pair_family=family,selected_valid=int((mask*v).sum()),selected_damage=0,selected_structure_normal=count,description=dict(transform=TRANSFORMS[ti],kind='hard_normal',family=family)))
            rng=np.random.default_rng(20261105+bi*100+ti)
            coords=np.argwhere((mask*s*v)>0)
            p=np.array([coords[len(coords)//2,1],coords[len(coords)//2,0]]) if len(coords) else (pts[0] if pts is not None else np.array([256,256]))
            for ki,kind in enumerate(['hard_bright','hard_dark','hard_chip']):
                layer=np.zeros_like(v)
                if kind=='hard_chip':cv2.ellipse(layer,tuple(np.rint(p).astype(int)),(6,10),30,0,360,255,-1)
                else:
                    dx=rng.uniform(-40,40);dy=100;offset=round(rng.uniform(7,15))
                    line=np.rint([p+[offset-dx,-dy],p+[offset,0],p+[offset+dx,dy]]).astype(np.int32)
                    cv2.polylines(layer,[line],False,255,2 if n==0 else 5,cv2.LINE_AA)
                alpha=layer.astype(np.float32)/255*.9;value=15 if kind=='hard_dark' else 245
                x=np.rint(y*(1-alpha[...,None])+value*alpha[...,None]).astype(np.uint8)
                d=(np.max(np.abs(x.astype(np.int16)-y.astype(np.int16)),axis=2)>2).astype(np.uint8)
                add(base,family+'_'+kind,x,y,v,d,s,dict(transform=TRANSFORMS[ti],kind=kind,family=family,synthetic=True))
        mining.append(dict(source=base['source'],split=base['split'],candidate_selected_counts=[r[0] for r in candidates],chosen_transforms=[r[1] for r in selected]))
        print('MINED',bi+1,len(bases),base['source'],'structure pixels',[r[0] for r in selected],flush=True)
    # Freeze geometry-based structure labels for old paired data without duplicating its RGB tensors.
    for r in rows:
        if r['pool']=='old':
            a=arrays(r);pts=np.array(faces[r['source']]['landmarks']) if r['face'] else None
            s=structure(a['y'],a['valid'],pts);label=folder/(r['id']+'_structure.npy');np.save(label,s)
            r['structure_path']=str(label);r['structure_sha256']=sha(label)
            r['selected_structure_normal']=int((a['mask']*a['valid']*(1-a['damage'])*s).sum())
    write(OUT/'manifest.json',rows);write(OUT/'mining.json',mining)
    train=[r for r in rows if r['split']=='train'];hard=[r for r in train if r['kind']=='hard_normal' and r['selected_structure_normal']>=16]
    assert hard,'No actual hard normal selections found'
    protocol=dict(date='2026-11-05',seed=20261105,steps=1200,microbatches_per_step=2,learning_rate=2e-5,
        A=str(HEAD),A_sha256=sha(HEAD),detector=str(CONFIG),detector_sha256=sha(CONFIG),detector_checkpoint_sha256=read(CONFIG)['checkpoint_sha256'],
        manifest_sha256=sha(OUT/'manifest.json'),preparation_sha256=sha(__file__),architecture='Unchanged A, unchanged 64/255 correction limit, unchanged automatic detector, Telea and output composition',
        arms=['data_control','protect'],selection='Fixed endpoint1200; no checkpoint or weight selection on historical/held-source regression',
        schedule='Every update: one actual hard-normal sample (>=16 selected structure pixels), one damaged sample. Damaged stream rotates new face vicinity scratches/chips, original face scratches, nonface/general replay. Matched sequence for both arms.',
        base_loss='selected damage MSE + selected normal L1 + .1 valid gradient L1',
        extra_loss='.5 selected normal structure L1 + .25 worst20percent selected normal L1 + 10*relu(damage MSE - 1.02*frozen original A damage MSE)',
        normal_semantics='Face eye/mouth disks radius .32 interocular distance plus clean-target high-gradient edges; intersect known-valid normal pixels. No identity loss or extra local damage loss. All repair masks remain detector generated.',
        sources=dict(collections.Counter(r['split'] for r in bases)),face_sources=dict(collections.Counter(r['split'] for r in bases if r['face'])),pairs=dict(collections.Counter(r['split'] for r in rows)),
        hard_normal_pool=dict(samples=len(hard),sources=len({r['source'] for r in hard}),selected_structure_pixel_quantiles=np.quantile([r['selected_structure_normal'] for r in hard],[0,.25,.5,.75,1]).tolist()),
        gates=dict(normal_mae_ratio_vs_A=.9,local_normal_mae_ratio_vs_A=.9,normal_mae_ratio_vs_data_control=.95,damage_mse_ratio_vs_A=1.05,damage_mse_ratio_vs_data_control=1.05,each_damage_type_max_ratio_vs_A=1.05),
        limitations=['Only existing sources expanded in conditions, not new independent photos.','Previously examined heldout sources are historical regression, not new blind test.','Synthetic scratches/chips and visually reviewed clean regions; no independent dense real restoration truth.','Selection by detector false-positive coverage makes new stress set unrepresentative of prevalence.','Hard correction guard operates on training samples; held-source preservation still must be checked.'],default_changed=False)
    write(OUT/'protocol.json',protocol);print('FROZEN',protocol['hard_normal_pool'],protocol['pairs'],flush=True)
if __name__=='__main__':main()
