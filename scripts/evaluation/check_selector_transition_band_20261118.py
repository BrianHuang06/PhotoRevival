"""Check gradient error across a neighborhood on both sides of the old switching seam."""
import cv2
import numpy as np
from selector_transition_20261118 import OUT, OLD, eval_cases, inputs, read, write, im


def main():
    group='original_auto'
    names=('Observation','Hard','Smooth','Structure')
    counts=0
    sums=np.zeros(len(names))
    rows=[]
    for c in eval_cases(group):
        cid=c['id']
        m=im(c['mask'],'L')>0
        hard=im(OLD/group/(cid+'_sdxl.png'),'L')>0
        endpoints=np.zeros(m.shape,bool)
        axes=[((slice(1,None),slice(None)),(slice(None,-1),slice(None))),
              ((slice(None),slice(1,None)),(slice(None),slice(None,-1)))]
        for r,l in axes:
            crossing=m[r]&m[l]&(hard[r]!=hard[l])
            endpoints[r]|=crossing;endpoints[l]|=crossing
        band=(cv2.dilate(endpoints.astype('uint8'),np.ones((9,9),'uint8'))>0)&m
        normal=(im(c['alpha'],'L')==0)&(im(c['trusted_reference'],'L')>0)
        band&=normal|(im(c['visible'],'L')>0)
        if not band.any():
            rows.append(dict(id=cid,pairs=0,sums=[0]*len(names)))
            continue
        s=im(c['base']);obs,inv=inputs(c,group,m,im(c['input']),s)
        gt=im(c['target'])
        with np.load(OUT/group/(cid+'.npz')) as weights:
            # Reconstruct only valid mask pixels, then apply the common reference gradient metric.
            field=np.zeros(m.shape,np.int32);field[m]=np.arange(m.sum(),dtype=np.int32)
            base=s[m].astype(np.int32);alternative=inv[m].astype(np.int32)
            preds=[obs[m],np.where(hard[m,None],base,alternative)]
            for k in ('plain','structure'):
                a=weights[k].astype(np.int32)[:,None]
                preds.append((base*a+alternative*(255-a)+127)//255)
        subtotal=np.zeros(len(names));size=0
        for r,l in axes:
            pair=band[r]&band[l]
            size+=int(pair.sum())
            true=gt[r][pair].astype(np.int32)-gt[l][pair]
            i=field[r][pair];j=field[l][pair]
            for k,pix in enumerate(preds):
                subtotal[k]+=np.abs(pix[i].astype(np.int32)-pix[j]-true).sum()/3
        counts+=size;sums+=subtotal
        rows.append(dict(id=cid,pairs=size,sums=subtotal.tolist()))
    write(OUT/'automatic_seam_band.json',dict(radius=4,n=counts,means=dict(zip(names,(sums/counts).tolist())),rows=rows))


if __name__=='__main__':
    cv2.setNumThreads(2)
    main()
