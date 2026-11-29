"""Locate native review windows in historically designated ARTeFACT train photos."""
from mine_wide_failures_20261118 import AUD, ROOT, read, write, image_list, cv2, np, Image

PROTOCOL=ROOT/'artifacts/evaluations/artefact_real_training_20261103/protocol.json'

def run():
    rows=[]; canvases=[]
    for r in read(PROTOCOL)['train']:
        if not any(r['counts'].get(str(c),0)>80 for c in (1,2,7,9)):continue
        # Native labels remain authoritative; downsampling is used only to locate proposals.
        rgb=Image.open(ROOT/r['image']).convert('RGB')
        scale=3 if max(rgb.size)>4400 else 2
        sw,sh=tuple(max(1,s//scale) for s in rgb.size)
        a=np.array(rgb.resize((sw,sh),Image.Resampling.BOX))
        ann=Image.open(ROOT/r['annotation'])
        l=np.array(ann.resize((sw,sh),Image.Resampling.NEAREST))
        lum=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
        for mode in ('white','crack'):
            if mode=='white':
                m=np.isin(l,[1,2,7,9])&(lum>=175)
                score=np.maximum(lum.astype(float)-150,0)/80
            else:
                m=np.isin(l,[7,9]);score=1
            dist=cv2.distanceTransform(m.astype('uint8'),cv2.DIST_L2,3)
            core=(dist>=max(1.35,3/scale))&(dist<=45/scale)
            if core.sum()<12:continue
            # Favour a strip with some surrounding intact content, not one solid rectangle.
            k=min(224//scale,sw,sh)
            mass=cv2.boxFilter(m.astype('float32'),-1,(k,k))
            field=cv2.boxFilter((core*score).astype('float32'),-1,(k,k))
            field[(mass<.018)|(mass>.58)]=0
            field[:k//2]=0;field[-k//2:]=0;field[:,:k//2]=0;field[:,-k//2:]=0
            if field.max()<=0:continue
            y,x=np.unravel_index(field.argmax(),field.shape)
            x=max(0,min(rgb.width-224,x*scale-112));y=max(0,min(rgb.height-224,y*scale-112))
            bbox=(x,y,min(x+224,rgb.width),min(y+224,rgb.height))
            raw=np.array(rgb.crop(bbox));v=np.array(ann.crop(bbox))
            active=np.isin(v,[1,2,7,9] if mode=='white' else [7,9])
            over=raw.copy();over[active]=raw[active]*.52+np.array([245,65,40])*.48
            key=f"{r['review_id']}_{mode}"
            canvases.append((key,Image.fromarray(np.hstack([raw,over]))))
            rows.append(dict(key=key,id=r['review_id'],x=int(x),y=int(y),side=224,mode=mode))
    image_list(canvases,'af',3,288,144,18)
    write(AUD/'af_proposals.json',rows)

def normal_windows():
    rows=[];panels=[]
    for r in read(PROTOCOL)['train']:
        d=AUD/'masks'/r['review_id']
        if not d.is_dir():continue
        a=np.array(Image.open(ROOT/r['image']).convert('RGB'));l=np.array(Image.open(ROOT/r['annotation']))
        old,new=[np.array(Image.open(d/(tag+'_mask.png')))>0 for tag in ('old_auto','new_auto')]
        clean=cv2.erode((l==0).astype('uint8'),np.ones((9,9),'uint8'))>0
        m=clean&(old|new);side=144
        win=[]
        for y in range(0,l.shape[0]-side+1,64):
            for x in range(0,l.shape[1]-side+1,64):
                n=m[y:y+side,x:x+side].sum()
                if n>=12:win.append((n,x,y))
        chosen=[]
        for n,x,y in sorted(win,reverse=True):
            if any(abs(x-i)<side*2 and abs(y-j)<side*2 for i,j in chosen):continue
            s=np.s_[y:y+side,x:x+side];b=a[s].copy();b[m[s]]=b[m[s]]*.44+np.array([0,205,225])*.56
            key=f"{r['review_id']}_n{len(chosen)}"
            rows.append(dict(key=key,id=r['review_id'],x=x,y=y,side=side))
            panels.append((key,Image.fromarray(np.hstack((a[s],b)))))
            chosen.append((x,y))
            if len(chosen)==3:break
    image_list(panels,'af_normal',3,288,144,18);write(AUD/'af_normal.json',rows)

if __name__=='__main__':
    import sys
    cv2.setNumThreads(2)
    (normal_windows if 'normal' in sys.argv else run)()
