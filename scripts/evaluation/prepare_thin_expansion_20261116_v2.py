"""Pre-inference label amendment: reject bushy elongated abrasion clusters."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation import prepare_thin_expansion_20261116 as p
old_regions=p.thin_regions;old_write=p.write
def thin_regions(binary):
    _,stats=old_regions(binary);labels,_=p.ndi.label(binary,p.np.ones((3,3),bool));result=p.np.zeros(binary.shape,bool);accepted=[]
    for s in stats:
        x,y,r,b=s['box'];region=labels[y:b,x:r]==s['component'];yy,xx=p.np.nonzero(region)
        eig=p.np.linalg.eigvalsh(p.np.cov(p.np.stack([xx,yy])))
        ratio=float(s['length']/(4*p.np.sqrt(eig[1])))
        if ratio>1.5:continue
        result[y:b,x:r]|=region;accepted.append(dict(s,skeleton_to_major_axis=ratio))
    return result,accepted
def write(path,x):
    if Path(path).name=='plan.json':
        x['morphology']+=' Additional skeleton_length/(4*sqrt(largest covariance eigenvalue))<=1.5 rejects bushy clusters. Conservative isolated thin-mark proxy; curved networks may be excluded.'
        x['amendment']='v1 visual inspection before model outputs found elongated bushy abrasion classified as fine lines. Add extent check, preserve all v1 inventory; no model-driven selection.'
    old_write(path,x)
p.OUT=p.OUT/'v2';p.DATA=p.DATA/'v2';p.thin_regions=thin_regions;p.write=write
if __name__=='__main__':p.inventory()
