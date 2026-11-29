"""Soften frozen selector weights inside connected scratch supports; keep expert pixels fixed."""
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix, diags
from observation_trial_20261118 import BASE, OUT as OBS, cases, im, read, write, process, sha
from evaluate_local_selector_20261118 import eval_cases, seam_errors

OLD=BASE/'local_selector_20261118'
OUT=BASE/'selector_transition_20261118'
STEPS=48
SIGMA=18.
GROUPS=('real','original_auto','original','expanded','stress')


def transitions(mask,route,sdxl):
    """Two matched graph diffusions. Only the structure arm attenuates cross-edge transport."""
    initial=route[mask].astype(np.float32)
    if not len(initial) or initial.min()==initial.max():
        alpha=(initial*255).astype(np.uint8)
        return alpha,alpha.copy()
    h,w=mask.shape
    node=np.full((h,w),-1,np.int32)
    node[mask]=np.arange(len(initial),dtype=np.int32)
    # A single fixed guide avoids introducing a discontinuity from the hard routing itself.
    guide=cv2.GaussianBlur(sdxl,(3,3),.8)[mask].astype(np.float32)
    heads=[];tails=[];spatial=[]
    for dy,dx in ((0,1),(1,-1),(1,0),(1,1)):
        y0,y1=0,h-dy
        x0,x1=max(0,-dx),min(w,w-dx)
        a=node[y0:y1,x0:x1];b=node[y0+dy:y1+dy,x0+dx:x1+dx]
        ok=(a>=0)&(b>=0)
        heads.append(a[ok]);tails.append(b[ok])
        spatial.append(np.full(ok.sum(),1/np.hypot(dx,dy),np.float32))
    a=np.concatenate(heads);b=np.concatenate(tails);s=np.concatenate(spatial)
    u=np.r_[a,b];v=np.r_[b,a]
    scale=np.sqrt(np.mean((guide[a]-guide[b])**2,axis=1))/SIGMA
    # Common spatial denominator and retained self-weight give both arms the same time scale.
    def operator(weights):
        return coo_matrix((np.r_[weights,weights],(u,v)),shape=(len(initial),len(initial))).tocsr()
    free=operator(s)
    degree=np.asarray(free.sum(axis=1)).ravel()
    result=[]
    for graph in (free,operator(s/(1+scale**2))):
        used=np.asarray(graph.sum(axis=1)).ravel()
        transition=diags(1/(1+degree))@(graph+diags(1+degree-used))
        val=initial.copy()
        for _ in range(STEPS):
            val=transition@val
        result.append(np.rint(val.clip(0,1)*255).astype(np.uint8))
    return tuple(result)


def blend(inverse,base,mask,weight):
    out=inverse.copy()
    a=weight.astype(np.int32)[:,None]
    out[mask]=((inverse[mask]*(255-a)+base[mask]*a+127)//255).astype(np.uint8)
    return out


def preview(dest,images,mask,route):
    k=min(192,*mask.shape)
    kernel=np.ones((3,3),np.uint8)
    boundary=(cv2.dilate(route.astype(np.uint8),kernel)>0)&(cv2.dilate((mask&~route).astype(np.uint8),kernel)>0)&mask
    change=np.abs(images['Hard'].astype(np.int16)-images['Structure']).mean(2)
    density=(boundary*(1+change)).astype(np.float32)
    if not density.any():
        density=mask.astype(np.float32)
    yy,xx=np.unravel_index(cv2.boxFilter(density,-1,(k,k)).argmax(),mask.shape)
    x=int(np.clip(xx-k//2,0,mask.shape[1]-k));y=int(np.clip(yy-k//2,0,mask.shape[0]-k))
    canvas=Image.new('RGB',(k*len(images),k+20),'white');draw=ImageDraw.Draw(canvas)
    for j,(key,img) in enumerate(images.items()):
        canvas.paste(Image.fromarray(img[y:y+k,x:x+k]),(j*k,0));draw.text((j*k+3,k+2),key,fill='black')
    canvas.save(dest)


def inputs(c,group,m,y,s):
    if group=='original_auto':
        obs,inv,_,_=process(y,m,s)
    else:
        with np.load(OBS/group/(c['id']+'.npz')) as patch:
            assert np.array_equal(patch['index'],np.flatnonzero(m))
            obs=y.copy();inv=y.copy();obs[m]=patch['corrected'];inv[m]=patch['inverse']
    return obs,inv


def evaluate(group):
    folder=OUT/group;folder.mkdir(exist_ok=True)
    old_rows=read(OLD/(group+'.json'));rows=[]
    for c,old in zip(eval_cases(group),old_rows,strict=True):
        cid=c['id'];assert old['id']==cid
        y=im(c['input']);m=im(c['mask'],'L')>0;s=im(c['base'])
        meta=read(c['record']) if 'record' in c else c
        assert sha(c['base'])==meta['output_sha256']
        if 'mask_sha256' in meta:
            assert sha(c['mask'])==meta['mask_sha256']
        route_file=OLD/group/(cid+'_sdxl.png')
        assert sha(route_file)==old['route_sha256']
        route=im(route_file,'L')>0;assert not route[~m].any()
        obs,inv=inputs(c,group,m,y,s)
        hard=inv.copy();hard[route]=s[route]
        plain,edge=transitions(m,route,s)
        np.savez_compressed(folder/(cid+'.npz'),plain=plain,structure=edge)
        with np.load(folder/(cid+'.npz')) as disk:
            assert np.array_equal(disk['plain'],plain) and np.array_equal(disk['structure'],edge)
        soft=blend(inv,s,m,plain);aware=blend(inv,s,m,edge)
        arms={'Inverse':inv,'SDXL':s,'Observation':obs,'Hard':hard,'Smooth':soft,'Structure':aware}
        assert all(np.array_equal(img[~m],y[~m]) for img in arms.values())
        row=dict(id=cid,source=c['source'],tone=c['tone'],selected=int(m.sum()),
                 altered=int(np.any(aware[m]!=hard[m],axis=1).sum()),route=old['route_sha256'])
        panel={'Input':y,**{k:arms[k] for k in ('Observation','Hard','Smooth','Structure')}}
        if group=='real':
            assert np.array_equal(hard,im(OLD/group/(cid+'.png')))
            assert np.array_equal(obs,im(OBS/group/(cid+'_corrected.png')))
            for name,img in [('smooth',soft),('structure',aware)]:
                dest=folder/(cid+'_'+name+'.png')
                Image.fromarray(img).save(dest)
                assert np.array_equal(im(dest),img)
        else:
            gt=im(c['target']);panel['Reference']=gt
            vis=im(c['visible'],'L')>0;normal=im(c['alpha'],'L')==0
            if 'trusted_reference' in c:
                normal&=im(c['trusted_reference'],'L')>0
            row['metrics']={}
            for key,img in arms.items():
                diff=img.astype(np.int16)-gt
                row['metrics'][key]=dict(visible=float((diff[vis].astype(float)**2).mean()) if vis.any() else None,
                                         normal=float(np.abs(diff[normal]).mean()) if normal.any() else None)
            n,seams=seam_errors(m&(vis|normal),route,gt,arms)
            assert n==old['seam_pairs']
            row.update(seam_pairs=n,seam_sums=seams)
            for key,oldkey in [('Hard','selector'),('SDXL','sdxl'),('Observation','opacity'),('Inverse','inverse')]:
                assert np.isclose(seams[key],old['seam_sums'][oldkey])
                assert row['metrics'][key]==old['metrics'][oldkey]
        preview(folder/(cid+'_board.png'),panel,m,route)
        rows.append(row)
    write(OUT/(group+'.json'),rows)
    print(group,len(rows),flush=True)


def run():
    OUT.mkdir(exist_ok=True)
    config=dict(method='8-connected masked graph, self-weight, spatial or image-guided diffusion of identical frozen routes',
                steps=STEPS,edge_rgb_rms_scale=SIGMA,guide='3x3 Gaussian SDXL RGB sigma 0.8',weights='rounded uint8',
                precision='CPU float32 diffusion, integer rounded RGB blend; no gradient updates',groups=list(GROUPS),
                selector_sha256=read(OLD/'training.json')['sha256'],runner_sha256=sha(__file__),
                metrics='case-mean visible MSE, trusted normal MAE, identical historical switch-edge gradient MAE',
                primary='original 250 automatic masks; compare hard, observation correction, and ordinary smoothing')
    path=OUT/'protocol.json'
    if path.exists():
        assert read(path)==config
    else:
        write(path,config)
    for g in sys.argv[1:] or GROUPS:
        evaluate(g)


if __name__=='__main__':
    cv2.setNumThreads(2)
    run()
