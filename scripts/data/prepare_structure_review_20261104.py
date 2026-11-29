"""Independent-source structure candidates for visual ROI review, not clean gold."""
from pathlib import Path
import sys, collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scripts.training.train_single_multiscale_20261103 import read,write,sha
from scripts.training.train_artefact_real import fingerprints
OUT=ROOT/'artifacts/evaluations/structure_preserve_20261104'

def main():
    OUT.mkdir(exist_ok=True)
    rows=read(ROOT/'artifacts/evaluations/scope_expansion_20261104/backgrounds.json')
    old=read(ROOT/'artifacts/evaluations/targeted_pairs_20261103/protocol.json')
    reviewed=read(ROOT/'artifacts/evaluations/existing_case_review_20261104/records.json')
    protected=[r['source'] for r in reviewed]+[str(ROOT/r['image']) for r in old['train']+old['validation']]
    fps=[fingerprints({'image':p}) for p in sorted(set(protected))]
    rows=[r for r in rows if r['split'] in ['train','development'] and r['content_type'] in ['architecture','outdoor_scene','indoor_scene','other']]
    candidates=[];excluded=[]
    for split,n in [('train',32),('development',12)]:
        buckets=collections.defaultdict(list)
        for r in sorted(rows,key=lambda r:r['sha256']):
            if r['split']==split:buckets[r['content_type']].append(r)
        chosen=[]
        while len(chosen)<n and any(buckets.values()):
            for k in sorted(buckets):
                if not buckets[k] or len(chosen)>=n:continue
                r=buckets[k].pop(0)
                if any(min((a^b).bit_count() for a in r['fingerprints'] for b in f)<=10 for f in fps):
                    excluded.append(r['id']);continue
                chosen.append(r)
        candidates.extend(chosen)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
    for i,r in enumerate(candidates):r['review_id']=f'S{i+1:02d}'
    for start in range(0,len(candidates),8):
        canvas=Image.new('RGB',(1200,660),'#f5f3ed');d=ImageDraw.Draw(canvas)
        for j,r in enumerate(candidates[start:start+8]):
            with np.load(r['crop_path']) as z:im=Image.fromarray(z['image'])
            x=j%4*300;y=j//4*330;canvas.paste(im.resize((294,294)),(x,y+32));d.text((x+4,y+3),r['review_id']+' '+r['split']+' '+r['id'][-6:],font=font,fill='black')
        canvas.save(OUT/f'structure_candidates_{start//8:02d}.jpg',quality=95)
    write(OUT/'structure_candidates.json',dict(candidates=candidates,excluded=excluded,protected_paths=protected,rule='Existing source-separated train/development backgrounds; pHash full/inset/mirror distance<=10 exclusion against all60 regressions and all130 ARTeFACT photos. No source is presumed clean without ROI review.'))
    print('CANDIDATES',len(candidates),flush=True)
if __name__=='__main__':main()
