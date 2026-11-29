"""Pre-training visual screening and explicit training-only normal ROIs."""
from pathlib import Path
import sys,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from photo_revival.scope_refiner_research import OUT,read,write,sha
EXCLUDE={'clean_near_000453':'severe existing plate damage','clean_near_000461':'severe existing plate damage','clean_near_000451':'dense existing scratches','clean_near_000539':'blueprint/non-photographic subject','clean_near_000546':'severe motion blur','clean_near_000547':'severe motion blur'}
ROIS={31:[230,5,130,150],63:[145,60,340,380],80:[0,0,260,340],157:[100,80,330,400],210:[0,110,490,360],222:[90,60,360,410],242:[315,15,185,410],250:[60,80,400,300],262:[90,0,390,450],269:[140,0,340,390],272:[0,0,420,380],297:[70,40,370,450]}
def main():
    assert not (OUT/'training_protocol.json').exists(),'Review must be finalized before training'
    sources=read(OUT/'backgrounds.json');records=[r for r in read(OUT/'manifest.json') if r['source'] not in EXCLUDE and r['kind']!='reviewed_normal'];reviewed=[]
    for i,box in ROIS.items():
        r=sources[i];assert r['split']=='train';ref=OUT/'samples'/(r['id']+'_reference.npz')
        with np.load(ref) as z:a=z['image'];s=z['score'];v=z['valid']
        labels=np.full((512,512),255,np.uint8);x,y,w,h=box;labels[y:y+h,x:x+w]=0;labels[v==0]=255
        path=OUT/'samples'/(r['id']+'_reviewed_normal.npz');np.savez_compressed(path,image=a,score=s,labels=labels,damage=np.zeros(v.shape,np.uint8),valid=(labels==0).astype(np.uint8))
        records.append(dict(id=r['id']+'_reviewed_normal',kind='reviewed_normal',split='train',source=r['id'],path=str(path),sha256=sha(path),supervision='Assistant-screened training-only normal ROI; not independent dense gold',box=box));reviewed.append(dict(source=r['id'],box=box))
    write(OUT/'visual_data_review.json',dict(train_contact_sheets_reviewed=10,training_candidates_screened=300,excluded=EXCLUDE,native_normal_candidates_reviewed=14,normal_rois=reviewed,test_predictions_seen=False,normal_label_limit='Local training-only visual screening. Small unrecognized marks may remain. No inference masks manually edited.'))
    write(OUT/'manifest.json',records);p=read(OUT/'protocol.json');p.update(manifest_sha256=sha(OUT/'manifest.json'),finalizer_sha256=sha(__file__),visual_review_sha256=sha(OUT/'visual_data_review.json'),background_train_used=294,counts=dict(collections.Counter(r['split']+'_'+r['kind'] for r in records)),source_counts={k:len({r['source'] for r in records if r['split']==k}) for k in ['train','development','test']})
    write(OUT/'protocol.json',p);print('FINAL DATA',p['source_counts'],p['counts'],flush=True)
if __name__=='__main__':main()
