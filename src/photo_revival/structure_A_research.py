"""Research-only supervision and sampling; production detector and A stay unchanged."""
from pathlib import Path
import cv2,numpy as np,torch
from photo_revival.face_loss_research import read,write,sha,tensor,plane,l1,mse,gradient
ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'artifacts/evaluations/face_loss_20261104'
OUT=ROOT/'artifacts/evaluations/structure_A_20261105'
def structure(y,valid,points=None):
    gray=cv2.cvtColor(y,cv2.COLOR_RGB2GRAY).astype(np.float32)
    magnitude=cv2.magnitude(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1))
    values=magnitude[valid>0];threshold=max(20,float(np.quantile(values,.75))) if values.size else 20
    edge=((magnitude>=threshold)&(valid>0)).astype(np.uint8)
    edge=cv2.dilate(edge,np.ones((3,3),np.uint8))*valid
    local=np.zeros_like(valid)
    if points is not None:
        dist=np.linalg.norm(points[0]-points[1]);radius=max(10,round(dist*.32))
        for p in [*points[:2],(points[3]+points[4])/2]:cv2.circle(local,tuple(np.rint(p).astype(int)),radius,1,-1)
    return np.maximum(local,edge)*valid
def arrays(row):
    with np.load(row['path']) as z:a={k:z[k] for k in z.files}
    if 'mask' not in a:a['mask']=(a['score0']>=.1).astype(np.uint8)
    if 'telea' not in a:
        a['telea']=cv2.inpaint(a['x'],a['mask']*255,3,cv2.INPAINT_TELEA);a['telea'][a['mask']==0]=a['x'][a['mask']==0]
    if 'structure_path' in row:a['structure']=np.load(row['structure_path'])
    if 'structure' not in a:a['structure']=structure(a['y'],a['valid'])
    return a
def batch(row):
    a=arrays(row);x=tensor(a['x']);y=tensor(a['y']);t=tensor(a['telea']);m=plane(a['mask']);v=plane(a['valid']);d=plane(a['damage']);s=plane(a['structure'])
    inp=torch.cat([2*x-1,2*t-1,m,torch.zeros((1,7,512,512),device='cuda')],1)
    return a,x,y,m,v,d,s,inp
def worst_normal(a,b,m):
    error=(a-b).abs().mean(1,keepdim=True);values=error[m>0]
    if not values.numel():return a.sum()*0
    return values.topk(max(1,int(np.ceil(values.numel()*.2)))).values.mean()
