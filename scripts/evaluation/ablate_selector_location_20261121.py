"""Matched spatial-weight ablations using the frozen November 18 expert outputs."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from integrated_repair_20261118 import (
    BASE, OUT as PRIOR, OLD, PREVIOUS, inventory, Selector, torch, cv2, np,
    im, read, write, sha, process, transitions, Image)

OUT=BASE/'selector_location_20261121'
GROUPS={'material_fusion':250,'thin_fusion':120,'material_candidate':250,
        'thin_candidate':120,'material_given':250,'stress_given':6,
        'line_fusion':6,'line_candidate':6,'real_fusion':38,'real_candidate':38}
HIST={'material_fusion':'original_auto','thin_fusion':'expanded','material_given':'original','stress_given':'stress'}
ARMS=['local','image','component','block','equal']

def items(group):
    if not group.startswith('line_'):
        yield from inventory(group)
        return
    arm=group.split('_')[1]
    for c in read(BASE/'eomt_all250_20261115/protocol.json')['cases']:
        if c['group']=='line':
            yield dict(c,visible=c['mask'],alpha=c['mask'],trusted_reference=c['normal'],
                       mask=BASE/'real_red_fusion_20261118/detection'/c['id']/(arm+'_mask.png'),
                       base=PRIOR/group/(c['id']+'_sdxl.png'),tone='legacy',target=Path(c['input']).with_name('clean.png'))

def averages(ids,w):
    n=np.bincount(ids)
    return (np.bincount(ids,weights=w)/np.maximum(n,1))[ids]

def edges(m,route,ok):
    ids=np.full(m.shape,-1,np.int32);ids[m]=np.arange(m.sum())
    pairs=[]
    for left,right in [(np.s_[1:,:],np.s_[:-1,:]),(np.s_[:,1:],np.s_[:,:-1])]:
        keep=ok[left]&ok[right]&(route[left]!=route[right])
        pairs.append((ids[left][keep],ids[right][keep]))
    return tuple(np.concatenate([p[i] for p in pairs]) for i in (0,1))

def run_group(group):
    torch.set_num_threads(1);cv2.setNumThreads(1);selector=Selector()
    rows=[];real=group.startswith('real');past={r['id']:r for r in read(PRIOR/(group+'.json'))}
    folder=OUT/group;folder.mkdir(exist_ok=True)
    for c in items(group):
        cid=c['id'];old=past[cid]
        for key in ('input','mask','base'):assert sha(c[key])==old[key+'_sha256'],(group,cid,key)
        y=im(c['input']);m=im(c['mask'],'L')>0;base=im(c['base'])
        corrected,inverse,_,_=process(y,m,base)
        if group in HIST:
            with np.load(PREVIOUS/HIST[group]/(cid+'.npz')) as z:w=z['plain']
            route=im(OLD/HIST[group]/(cid+'_sdxl.png'),'L')>0
        else:
            _,route,inv,_,_=selector.apply(y,m,base);assert np.array_equal(inv,inverse)
            w,_=transitions(m,route,base)
        assert len(w)==m.sum()==old['selected'] and not route[~m].any()
        yy,xx=np.nonzero(m);weights={'local':w.astype(float),'equal':np.full(len(w),127.5)}
        if len(w):
            _,lab=cv2.connectedComponents(m.astype('uint8'),connectivity=8)
            weights.update(image=np.full(len(w),w.mean()),component=averages(lab[m],w),
                block=averages((yy//32)*((m.shape[1]+31)//32)+xx//32,w))
            for k in ('image','component','block'):assert abs(weights[k].mean()-w.mean())<1e-8
        else:weights.update({k:w for k in ('image','component','block')})
        variable=bool(len(w) and w.min()!=w.max())
        row=dict(id=cid,source=c['source'],tone=c['tone'],n=len(w),varying=variable,
                 mean_weight=float(w.mean()/255) if len(w) else None,metrics={})
        a=inverse[m].astype(float);panels={}
        if not real:
            gt=im(c['target']);ref=gt[m].astype('int16')
            v=im(c['visible'],'L')>0;n=im(c['alpha'],'L')==0
            if 'trusted_reference' in c:n&=im(c['trusted_reference'],'L')>0
            outside=y.astype('int16')-gt
            vm,nm=v[m],n[m]
            vs=np.square(outside[v&~m].astype(float)).sum();ns=np.abs(outside[n&~m]).sum()
            vn,nn=int(v.sum()),int(n.sum())
            h,j=edges(m,route,m&(v|n));row['edges']=len(h);assert len(h)==old['seam_n']
        for expert,b,baseline in [('raw',base,'Smooth'),('corrected',corrected,'Combined')]:
            b=b[m].astype(float)
            for name in ARMS:
                weight=weights[name][:,None]
                pix=np.floor((a*(255-weight)+b*weight)/255+.5).astype('uint8')
                key=expert+'_'+name
                if expert=='raw' and name in ('local','image','component'):panels[name]=pix
                if real:
                    if expert=='corrected' and name=='local':
                        cached=im(PRIOR/group/(cid+'_combined.png'));assert np.array_equal(pix,cached[m]) and np.array_equal(y[~m],cached[~m])
                    continue
                d=pix.astype('int16')-ref
                metric=dict(visible=float((vs+np.square(d[vm].astype(float)).sum())/(3*vn)) if vn else None,
                    normal=float((ns+np.abs(d[nm]).sum())/(3*nn)) if nn else None,
                    seam_sum=float(np.abs(d[h]-d[j]).sum()/3))
                row['metrics'][key]=metric
                if name=='local':
                    for f in ('visible','normal'):assert metric[f]==old['metrics'][baseline][f],(cid,f)
                    assert np.isclose(metric['seam_sum'],old['seams'][baseline])
        # Fixed detail showing the largest local-vs-image output disagreement. No target used to place it.
        side=min(160,*m.shape);mass=np.zeros(m.shape,'float32')
        mass[m]=np.abs(panels['local'].astype('int16')-panels['image']).mean(1)
        cy,cx=np.unravel_index(cv2.boxFilter(mass,-1,(side,side)).argmax(),m.shape)
        x=int(np.clip(cx-side//2,0,m.shape[1]-side));y0=int(np.clip(cy-side//2,0,m.shape[0]-side))
        sl=np.s_[y0:y0+side,x:x+side];near=(xx>=x)&(xx<x+side)&(yy>=y0)&(yy<y0+side)
        pics=[y[sl]]
        for k in ('image','component','local'):
            pic=y[sl].copy();pic[m[sl]]=panels[k][near];pics.append(pic)
        if not real:pics.append(gt[sl])
        Image.fromarray(np.hstack(pics)).save(folder/(cid+'.jpg'),quality=93)
        rows.append(row)
    assert len(rows)==GROUPS[group];write(OUT/(group+'.json'),rows)
    print(group,len(rows),flush=True)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    write(OUT/'protocol.json',dict(groups=GROUPS,primary='raw local minus equal-image-mean, original fusion 250 and expanded 96',
        controls=ARMS,component='8-connected automatic or given mask',block='fixed native 32px grid',
        branches=['inverse + raw SDXL','inverse + observation-corrected SDXL'],metrics=['visible MSE','trusted normal MAE','fixed switch-edge RGB gradient MAE'],
        uncertainty='10000 source-cluster paired bootstrap replicates, case means for damage/normal and pooled pair sums for seams',
        historical=sha(PRIOR/'protocol.json'),script=sha(__file__),training=False,new_diffusion=False))
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(run_group,sys.argv[1:] or GROUPS))
