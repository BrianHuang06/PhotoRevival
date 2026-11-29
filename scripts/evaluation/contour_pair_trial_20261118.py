"""Match scene edge fragments across a fixed scratch support, after frozen SDXL inference."""
from pathlib import Path
import json
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from observation_trial_20261118 import BASE, cases, im, read, sha, u8, write

OUT=BASE/'contour_pair_trial_20261118'

def edge_field(image):
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    smooth=cv2.GaussianBlur(gray,(3,3),.75)
    gx=cv2.Sobel(smooth,cv2.CV_32F,1,0)
    gy=cv2.Sobel(smooth,cv2.CV_32F,0,1)
    norm=np.maximum(1,np.hypot(gx,gy))
    return cv2.Canny(smooth,40,80,L2gradient=True)>0, np.stack((gx/norm,gy/norm),-1)

def bridge(y,m,base):
    corrected=base.copy();flat=base.copy();nearest=base.copy()
    bridges=[[],[]]
    if not m.any():return corrected,flat,nearest,bridges
    edge,normal=edge_field(y)
    mask=m.astype('uint8')
    # Gradient footprint stays outside selection; only sample outskirts of gaps.
    shell=(cv2.dilate(mask,np.ones((11,11),'uint8'))>0)&(cv2.dilate(mask,np.ones((5,5),'uint8'))==0)
    shell[:5]=False;shell[-5:]=False;shell[:,:5]=False;shell[:,-5:]=False
    py,px=np.where(edge&shell)
    points=np.stack((px,py),1)
    if len(points)<2:return corrected,flat,nearest,bridges
    # One representative per 3px cell to bound duplicate traces.
    _,ix=np.unique((py//3)*(y.shape[1]+2)+(px//3),return_index=True)
    points=points[ix];px,py=points.T
    pair=cKDTree(points).query_pairs(32,output_type='ndarray')
    if not len(pair):return corrected,flat,nearest,bridges
    a,b=pair.T;dv=points[b]-points[a];length=np.linalg.norm(dv,axis=1)
    unit=dv/length[:,None];n=normal[py,px]
    tangency=np.maximum(np.abs((n[a]*unit).sum(1)),np.abs((n[b]*unit).sum(1)))
    agreement=(n[a]*n[b]).sum(1)
    mid=(points[a]+points[b])//2
    ok=(length>=6)&m[mid[:,1],mid[:,0]]
    pair=pair[ok];length=length[ok];tangency=tangency[ok];agreement=agreement[ok]
    if not len(pair):return corrected,flat,nearest,bridges
    for arm in (0,1):
        used=set()
        # arm 0 tests geometry-free nearest crossing, arm 1 the proposed matching.
        score=length if arm==0 else length+22*tangency+12*(1-agreement)
        legal=np.arange(len(pair)) if arm==0 else np.where((tangency<.40)&(agreement>.80))[0]
        occupied=np.zeros(m.shape,bool)
        result=nearest if arm==0 else corrected
        for j in legal[np.argsort(score[legal],kind='stable')]:
            a,b=pair[j]
            if a in used or b in used:continue
            p,q=points[a],points[b]
            v=(q-p)/length[j];side=np.array([-v[1],v[0]])
            tt=np.linspace(0,1,int(np.ceil(length[j]))+1)
            line=np.rint(p+tt[:,None]*(q-p)).astype(int)
            inside=m[line[:,1],line[:,0]]
            ids=np.flatnonzero(inside)
            if len(ids)==0 or len(ids)!=ids[-1]-ids[0]+1:continue
            offsets=np.arange(-3,4)[:,None]*side
            left=np.rint(p+offsets).astype(int);right=np.rint(q+offsets).astype(int)
            if m[left[:,1],left[:,0]].any() or m[right[:,1],right[:,0]].any():continue
            l=y[left[:,1],left[:,0]].astype(float);r=y[right[:,1],right[:,0]].astype(float)
            if arm==1 and np.abs(l-r).mean()>28:continue
            if occupied[line[ids,1],line[ids,0]].any():continue
            used.update((a,b))
            ribbon=np.rint(p+tt[:,None,None]*(q-p)+offsets).astype(int)
            xx=ribbon[:,:,0];yy=ribbon[:,:,1];valid=m[yy,xx]&~occupied[yy,xx]
            weight=(.65*np.exp(-.5*(np.arange(-3,4)/1.8)**2))[None,:,None]
            profile=(1-tt[:,None,None])*l+tt[:,None,None]*r
            old=base[yy,xx]
            result[yy[valid],xx[valid]]=u8((old*(1-weight)+profile*weight)[valid])
            if arm==1:
                flat[yy[valid],xx[valid]]=u8((old*(1-weight)+profile.mean(axis=1,keepdims=True)*weight)[valid])
            occupied[yy[valid],xx[valid]]=True
            bridges[arm].append([*map(int,p),*map(int,q)])
    return corrected,flat,nearest,bridges

def ref_alignment(ref,m,links):
    if not links:return []
    edge,n=edge_field(ref)
    scores=[]
    for x,y,X,Y in links:
        delta=np.array([X-x,Y-y]);v=delta/np.linalg.norm(delta)
        p=np.rint([x,y]+np.linspace(0,1,int(np.ceil(np.linalg.norm(delta)))+1)[:,None]*delta).astype(int)
        p=np.unique(p[m[p[:,1],p[:,0]]],axis=0)
        support=np.zeros(len(p),bool)
        for dx,dy in ((0,0),(1,0),(-1,0),(0,1),(0,-1)):
            xx,yy=p[:,0]+dx,p[:,1]+dy
            support|=edge[yy,xx]&(np.abs(n[yy,xx]@v)<.50)
        scores.append(float(support.mean()))
    return scores

def visual(path,y,base,out,links,truth,m):
    h,w=m.shape;k=min(h,w,164)
    marks=np.zeros(m.shape,'uint8')
    for x,y0,X,Y in links:cv2.line(marks,(x,y0),(X,Y),255,1)
    density=cv2.boxFilter((marks if links else m.astype('uint8')).astype('float32'),-1,(k,k))
    yy,xx=np.unravel_index(density.argmax(),density.shape)
    x=int(np.clip(xx-k//2,0,w-k));top=int(np.clip(yy-k//2,0,h-k))
    crop=lambda a:a[top:top+k,x:x+k]
    overlay=crop(y).copy();overlay[crop(marks)>0]=[255,45,45]
    panes=[('Input',crop(y)),('Matched paths',overlay),('SDXL',crop(base)),('Guided',crop(out))]
    if truth is not None:panes.append(('Reference',crop(truth)))
    can=Image.new('RGB',(k*len(panes),k+20),'white');draw=ImageDraw.Draw(can)
    for idx,(name,part) in enumerate(panes):
        can.paste(Image.fromarray(part),(idx*k,0));draw.text((idx*k+3,k+2),name,fill='black')
    can.save(path)

def main(group):
    cv2.setNumThreads(2);rows=[];folder=OUT/group;folder.mkdir(parents=True,exist_ok=True)
    for c in cases(group):
        image=im(c['input']);mask=im(c['mask'],'L')>0;base=im(c['base'])
        meta=read(c['record']) if 'record' in c else c
        assert sha(c['base'])==meta['output_sha256']
        assert np.array_equal(base[~mask],image[~mask])
        paired,flat,nearest,links=bridge(image,mask,base)
        changed=np.any(paired!=base,axis=2)
        assert not changed[~mask].any()
        cid=c['id'];r=dict(id=cid,source=c['source'],tone=c['tone'],changed=int(changed.sum()),selected=int(mask.sum()),base=str(c['base']),sha256=meta['output_sha256'],pairs=links[1],nearest_pairs=len(links[0]))
        np.savez_compressed(folder/(cid+'.npz'),idx=np.flatnonzero(changed),rgb=paired[changed])
        truth=None
        if group=='real':Image.fromarray(paired).save(folder/(cid+'.png'))
        else:
            truth=im(c['target']);visible=im(c.get('visible',c['mask']),'L')>0
            alpha=im(c['alpha'],'L')
            normal=alpha==0
            if 'trusted_reference' in c:normal&=im(c['trusted_reference'],'L')>0
            r['support_scores']=ref_alignment(truth,mask,links[1]);r['nearest_scores']=ref_alignment(truth,mask,links[0])
            r['metrics']={}
            for tag,pred in [('base',base),('guided',paired),('flat',flat),('nearest',nearest)]:
                diff=pred.astype('int16')-truth
                def mse(s):return float(np.mean(diff[s].astype(float)**2)) if s.any() else None
                r['metrics'][tag]=dict(visible=mse(visible),edited_visible=mse(visible&changed),normal_mae=float(np.abs(diff[normal]).mean()) if normal.any() else None)
        visual(folder/(cid+'_board.png'),image,base,paired,links[1],truth,mask)
        rows.append(r)
    write(OUT/(group+'.json'),rows);print(group,len(rows),flush=True)
if __name__=='__main__':
    for group in sys.argv[1:]:main(group)
