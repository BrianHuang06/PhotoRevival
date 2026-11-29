"""Original-only sampling, independent per-site permutation, locked blind scoring."""
import hashlib
import json
import secrets
import sys
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
from PIL import Image, ImageDraw
from observation_trial_20261118 import BASE, im, read, sha, process

OUT=BASE/'real_blind_contours_20261125'
OLD=BASE/'annotated_real_repairs_20261118'
SIDE=144


def lock(name,obj):
    with (OUT/name).open('x',encoding='utf8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)


def sheets(name,panels,cols,rows):
    w,h=panels[0].size
    for i in range(0,len(panels),cols*rows):
        sheet=Image.new('RGB',(w*cols,h*rows),'white')
        for j,p in enumerate(panels[i:i+cols*rows]):
            sheet.paste(p,(j%cols*w,j//cols*h))
        sheet.save(OUT/f'{name}_{1+i//(cols*rows)}.png')


def panel(title,pics):
    p=Image.new('RGB',(SIDE*len(pics),SIDE+18),'white')
    ImageDraw.Draw(p).text((2,1),title,fill='black')
    for j,a in enumerate(pics):p.paste(Image.fromarray(a),(j*SIDE,18))
    return p


def screen():
    OUT.mkdir(exist_ok=True)
    lock('protocol.json',dict(size=SIDE,panels='two separated sites if available per red-positive original; rank by surrounding edge strength and mask density; selection conditional on annotations',
        rule={'visible':'inverse','partial':'mix','interrupted':'sdxl','ungradable':'abstain'},
        prediction='visible=contour trackable through scratch; partial=some trace and uncertain stretch; interrupted=two corresponding sides with unresolved gap; ungradable=no independently identifiable crossing',
        scales='0/1/2 each: scratch remains prominent/partially reduced/substantially removed; detail disrupted/uncertain or partly retained/visible anchors continuous and faithful to observed structure',
        primary='maximize minimum of two scores, then their sum; report ties and all-identical separately; prediction success credits 1/k for k winners; paired source means and constant methods descriptive',
        fixed_mix='equal weights in original RGB, round halves up', roles='all 38 real sources screened, no training'))
    sites=[];panels=[]
    for c in read(OLD/'protocol.json')['cases']:
        d=OLD/'outputs'/c['id']
        a=im(c['input']);m=im(d/'red_only_mask.png','L')>0
        assert np.array_equal(a,im(d/'original.png')) and np.array_equal(m,im(c['masks']['red_only'],'L')>0)
        if not m.any():continue
        g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype('float32')
        edge=cv2.magnitude(cv2.Sobel(g,-1,1,0),cv2.Sobel(g,-1,0,1))
        around=cv2.dilate(m.astype('uint8'),np.ones((19,19),'uint8')).astype(bool)&~m
        score=cv2.boxFilter((np.minimum(edge,180)*around).astype('float32'),-1,(41,41))*m
        for _ in range(2):
            if score.max()<=0:break
            y,x=np.unravel_index(score.argmax(),score.shape)
            left=int(np.clip(x-SIDE//2,0,a.shape[1]-SIDE));top=int(np.clip(y-SIDE//2,0,a.shape[0]-SIDE))
            s=np.s_[top:top+SIDE,left:left+SIDE];crop=a[s];mark=crop.copy()
            mark[m[s]]=(mark[m[s]]*.4+[150,0,0]).astype('uint8')
            idx=len(sites)+1
            sites.append(dict(i=idx,id=c['id'],role=c['role'],box=[left,top,SIDE,SIDE]))
            panels.append(panel(f'{idx} {c["id"]}     original / scratch label',[crop,mark]))
            score[max(0,top-SIDE):top+2*SIDE,max(0,left-SIDE):left+2*SIDE]=0
    sheets('original',panels,3,4);lock('sites.json',sites)


def blind():
    pred=read(OUT/'predictions.json')
    sites=read(OUT/'sites.json')
    assert len(sites)==len(pred) and [r['i'] for r in pred]==[r['i'] for r in sites]
    sealed=dict(predictions=sha(OUT/'predictions.json'),protocol=sha(OUT/'protocol.json'))
    if (OUT/'prediction_lock.json').exists():assert read(OUT/'prediction_lock.json')==sealed
    else:lock('prediction_lock.json',sealed)
    originals={c['id']:c for c in read(OLD/'protocol.json')['cases']}
    keys={};panels=[];marks=[]
    prior=None
    for r,p in zip(sites,pred):
        if p['state']=='ungradable':continue
        if prior!=r['id']:
            d=OLD/'outputs'/r['id'];rec=read(d/'red_only.json')
            assert sha(originals[r['id']]['input'])==rec['input_sha256']
            for file,k in [('red_only_mask.png','mask'),('red_only.png','output')]:
                assert sha(d/file)==rec[k+'_sha256']
            a=im(d/'original.png');m=im(d/'red_only_mask.png','L')>0;base=im(d/'red_only.png')
            inv=process(a,m,base)[1]
            mix=((inv.astype('uint16')+base+1)//2).astype('uint8')
            assert all(np.array_equal(a[~m],v[~m]) for v in [base,inv,mix])
            experts={'inverse':inv,'sdxl':base,'mix':mix};prior=r['id']
        x,y,w,h=r['box'];s=np.s_[y:y+h,x:x+w];key=list(experts);secrets.SystemRandom().shuffle(key)
        keys[str(r['i'])]=key
        orig=a[s]; overlay=Image.fromarray(orig.copy());pen=ImageDraw.Draw(overlay)
        for path in p['lines']:
            assert len(path)>=2 and all(0<=n<SIDE for pt in path for n in pt)
            pen.line([tuple(pt) for pt in path],fill=(0,255,255),width=2)
        marks.append(panel(str(r['i'])+'  original / visible contour',[orig,np.array(overlay)]))
        panels.append(panel(str(r['i'])+'  original                      A                         B                          C',
                            [orig]+[experts[k][s] for k in key]))
    sheets('marked',marks,3,4);sheets('blind',panels,1,5);lock('key.json',keys)


if __name__=='__main__':
    {'screen':screen,'blind':blind}[sys.argv[1]]()
