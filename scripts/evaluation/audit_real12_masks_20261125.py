"""Original-only scratch tracings and a wider, native-mask counterfactual."""
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from observation_trial_20261118 import ROOT,BASE,im,read,write,sha,process

OLD=BASE/'annotated_real_repairs_20261118'
BLIND=BASE/'real_blind_contours_20261125'
OUT=BASE/'real12_mask_audit_20261125'
# Per visible branch: polarity, brush width, manually identified trajectory in original crop.
TRACES={
8:[(1,6,[(36,94),(42,101),(51,111),(62,122),(73,133),(84,143)])],
10:[],
24:[(1,6,[(48,143),(62,130),(77,114),(91,100),(101,91),(110,80),(117,73)])],
28:[(-1,7,[(26,64),(37,75),(52,88),(70,106),(89,123),(108,140)]),(1,5,[(33,44),(50,48),(63,57),(70,61),(90,66),(110,74),(125,81),(141,89)])],
31:[(1,7,[(1,48),(19,50),(34,54),(55,58),(75,64),(98,72),(119,79),(142,87)])],
32:[(1,6,[(2,73),(8,78),(17,82),(26,83),(34,80),(43,75),(54,73),(69,75),(82,77),(95,79),(108,78)])],
36:[(1,7,[(69,1),(66,16),(64,31),(63,44),(61,58),(63,67),(73,78),(85,92),(96,110),(110,119)]),
    (1,6,[(74,1),(76,18),(78,34),(81,50),(83,65),(86,71),(95,74),(104,81)])],
38:[(1,5,[(65,53),(67,57),(67,62),(68,65),(76,67),(84,67),(81,70),(72,73),(69,77),(63,82)]),
    (1,4,[(65,54),(65,58),(69,59),(74,57)])],
44:[(1,9,[(1,116),(16,111),(30,108),(44,106),(60,101),(73,97),(81,98),(91,95),(100,91),(111,90)])],
45:[(-1,6,[(1,55),(18,59),(36,64),(54,68),(73,73),(95,78),(116,84),(142,89)])],
48:[(-1,12,[(23,21),(31,31),(43,44),(56,57),(69,71),(84,87),(102,105),(122,124),(142,142)])],
49:[(1,6,[(50,51),(61,60),(74,72),(85,84),(96,95),(108,108),(116,118),(128,132)])]}


def raster(a,paths):
    gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype('float32')
    center=np.zeros(gray.shape,'uint8');band=center.copy()
    for polarity,width,pts in paths:
        v=gray*polarity
        signal=v-cv2.morphologyEx(v,cv2.MORPH_OPEN,np.ones((9,9),'uint8'))
        aligned=[]
        for p,q in zip(pts,pts[1:]):
            delta=np.subtract(q,p);direction=delta/np.linalg.norm(delta)
            normal=direction[::-1]*[-1,1]
            for coord in np.linspace(p,q,round(np.linalg.norm(delta))+1):
                offsets=np.arange(-2,3)
                samples=np.clip(np.rint(coord+offsets[:,None]*normal).astype(int),0,143)
                point=samples[np.argmax(signal[samples[:,1],samples[:,0]]-4*np.abs(offsets))]
                aligned.append(point)
        for dest,thick in [(center,1),(band,width)]:
            cv2.polylines(dest,[np.array(aligned,'int32')],False,1,thick)
    return center>0,band>0


def inventory():
    cases={c['id']:c for c in read(OLD/'protocol.json')['cases']}
    for r in read(BLIND/'sites.json'):
        if r['i'] in TRACES:yield r,cases[r['id']]


def prepare(slim=False):
    OUT.mkdir(exist_ok=True);rows=[]
    for r,c in inventory():
        i=r['i'];d=OLD/'outputs'/r['id'];o=OUT/str(i);o.mkdir(exist_ok=True)
        x,y,w,h=r['box'];s=np.s_[y:y+h,x:x+w]
        a=im(c['input']);m=im(d/'red_only_mask.png','L')>0
        meta=read(d/'red_only.json')
        assert sha(c['input'])==meta['input_sha256'] and sha(d/'red_only.png')==meta['output_sha256'] and sha(d/'red_only_mask.png')==meta['mask_sha256']
        center,band=raster(a[s],TRACES[i]);new=m.copy()
        test=i not in (10,32)
        if test and slim:
            # Restrict additions to the center and neighboring pixels with a same-polarity response.
            g=cv2.cvtColor(a[s],cv2.COLOR_RGB2GRAY).astype('float32')
            for polarity,width,points in TRACES[i]:
                cc,support=raster(a[s],[(polarity,max(2,width-3),points)])
                v=polarity*g
                response=v-cv2.morphologyEx(v,cv2.MORPH_OPEN,np.ones((11,11),'uint8'))
                new[s]|=cc | (support & (response>=10))
        elif test:new[s]|=band
        Image.fromarray(new.astype('uint8')*255).save(o/'test_mask.png')
        rec=dict(i=i,id=r['id'],box=r['box'],center=int(center.sum()),center_in_old=int((center&m[s]).sum()),
                 added=int((new&~m).sum()),test=test,test_mask_sha256=sha(o/'test_mask.png'))
        rows.append(rec)
        orig=a[s].copy();color=orig.copy();color[m[s]]=[242,59,77];color[new[s]&~m[s]]=[34,201,224]
        tracing=orig.copy();tracing[center]=[255,181,0]
        Image.fromarray(np.hstack([orig,tracing,color])).save(o/'support.png')
    write(OUT/'audit.json',rows)


def repairs():
    sys.path[:0]=[str(ROOT),str(ROOT/'src')]
    from scripts.evaluation import repair_eomt_full_cfg1_20261115 as core
    torch=core.torch;torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=read(OLD/'protocol.json');assert sha(p['adapter_path'])==p['adapter_sha256']
    pipe,emb=core.load(core.verify_protocol(core.PARENT/'evaluation_protocol.json'),'new1024')
    observed=[];hook=pipe.unet.register_forward_hook(lambda module,args,o:observed.append(str((o[0] if isinstance(o,tuple) else o.sample).dtype)))
    for r,c in inventory():
        i=r['i'];o=OUT/str(i);d=OLD/'outputs'/r['id']
        a=im(c['input']);m=im(d/'red_only_mask.png','L')>0;new=im(o/'test_mask.png','L')>0
        x,y,w,h=r['box'];s=np.s_[y:y+h,x:x+w]
        oldsd=im(d/'red_only.png');oldinv=process(a,m,oldsd)[1]
        if i==8:
            probe,_=core.infer(pipe,emb,c,m,observed);assert np.array_equal(probe,oldsd)
        if np.any(new!=m):
            sd,meta=core.infer(pipe,emb,c,new,observed);assert meta['actual_steps']==28
            inv=process(a,new,sd)[1]
        else:
            sd=oldsd;inv=oldinv;meta={'reuse':True}
        for mask,res in [(m,oldsd),(m,oldinv),(new,sd),(new,inv)]:
            assert np.array_equal(a[~mask],res[~mask])
        for k,res in [('old_inverse',oldinv),('old_sdxl',oldsd),('new_inverse',inv),('new_sdxl',sd)]:
            Image.fromarray(res[s]).save(o/(k+'.png'))
        support=im(o/'support.png')
        board=Image.fromarray(np.hstack([support,oldinv[s],oldsd[s],inv[s],sd[s]]))
        board.save(o/'comparison.png')
        write(o/'execution.json',dict(id=r['id'],i=i,metadata=meta,mask=sha(o/'test_mask.png'),old_exact_probe=i==8))
        print(i,flush=True)
    hook.remove()


if __name__=='__main__':
    slim='--slim' in sys.argv
    if slim:OUT=OUT/'tight'
    if sys.argv[1]=='prepare':prepare(slim)
    elif sys.argv[1]=='repairs':repairs()
