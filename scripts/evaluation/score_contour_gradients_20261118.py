"""Measure edge contrast in the direction perpendicular to reference-supported paths."""
import cv2
import numpy as np
from contour_pair_trial_20261118 import OUT, cases, im, read, write
from report_contour_trial_20261118 import interval


def gradients(rgb):
    gray=cv2.GaussianBlur(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(3,3),.75)
    return np.stack([cv2.Sobel(gray,cv2.CV_32F,x,y,scale=1/8) for x,y in ((1,0),(0,1))],axis=-1)


def main():
    results={}
    for group in ('original','expanded','stress'):
        included=[]
        for row,c in zip(read(OUT/(group+'.json')),cases(group),strict=True):
            if c['tone']=='identity':
                continue
            links=[p for p,s in zip(row['pairs'],row['support_scores'],strict=True) if s>=.75]
            if not links:
                continue
            mask=im(c['mask'],'L')>0
            visible=im(c['visible'],'L')>0
            base=im(c['base'])
            out=base.copy()
            with np.load(OUT/group/(c['id']+'.npz')) as patch:
                out.reshape(-1,3)[patch['idx']]=patch['rgb']
            gt=gradients(im(c['target']))
            fields=[gradients(image)-gt for image in (base,out)]
            scores=[]
            for x,y,xx,yy in links:
                delta=np.array([xx-x,yy-y])
                distance=np.linalg.norm(delta)
                normal=np.array([-delta[1],delta[0]])/distance
                points=np.rint([x,y]+np.linspace(0,1,int(np.ceil(distance))+1)[:,None]*delta).astype(int)
                px,py=np.unique(points,axis=0).T
                keep=mask[py,px]&visible[py,px]
                if keep.any():
                    scores.append(np.stack([np.abs(f[py[keep],px[keep]]@normal) for f in fields],axis=1))
            if scores:
                data=np.concatenate(scores)
                included.append(dict(id=c['id'],source=c['source'],pixels=len(data),scores=data.mean(0).tolist()))
        values=np.array([r['scores'] for r in included])
        results[group]=dict(cases=len(included),pixels=sum(r['pixels'] for r in included),means=values.mean(0).tolist(),
                            difference_ci=interval(included,values[:,1]-values[:,0]),rows=included)
        print(group,{k:v for k,v in results[group].items() if k!='rows'},flush=True)
    write(OUT/'reference_edge_contrast.json',results)


if __name__=='__main__':
    main()
