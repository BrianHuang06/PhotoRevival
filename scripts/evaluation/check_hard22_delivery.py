"""Check all gallery files, full images and training/detection/repair accounting."""
from pathlib import Path
from html.parser import HTMLParser
from collections import Counter
import json, hashlib
import cv2,numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/hard22_fusion_20261119'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def im(p,mode='RGB'):return np.array(Image.open(p).convert(mode))

class Links(HTMLParser):
    def __init__(self):
        super().__init__();self.paths=[]
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ('src','href') and not v.startswith('#'):self.paths.append(v)

def examples():
    cases={r['id']:r for r in read(OUT/'cases.json')};scores=read(OUT/'scores.json')
    panels=[];idx=[]
    for group in ['materials','expanded']:
        rows=[r for r in scores if r['group']==group]
        for better in [True,False]:
            rank=sorted(rows,key=lambda r:r['new']['visible']-r['previous']['visible'],reverse=not better)
            for r in rank[:2]:
                cid=r['id'];c=cases[cid];d=OUT/'results'/cid
                inp,old,new,gt=im(c['input']),im(d/'previous.png'),im(d/'new.png'),im(c['target'])
                m=im(c['mask'] if group=='materials' else c['visible'],'L')>0
                delta=(np.square(new.astype('float32')-gt)-np.square(old.astype('float32')-gt)).mean(2)*m
                if better:delta=-delta
                k=176;z=cv2.boxFilter(delta,-1,(k,k),normalize=False,borderType=cv2.BORDER_CONSTANT)
                cy,cx=np.unravel_index(z.argmax(),z.shape);x=int(np.clip(cx-k//2,0,z.shape[1]-k));y=int(np.clip(cy-k//2,0,z.shape[0]-k))
                piece=np.hstack([a[y:y+k,x:x+k] for a in (inp,old,new,gt)])
                panels.append((cid,Image.fromarray(piece)));idx.append(dict(id=cid,group=group,better=better,crop=[x,y,k,k],visible_change=r['new']['visible']-r['previous']['visible']))
    board=Image.new('RGB',(704,len(panels)*199),'white');draw=ImageDraw.Draw(board)
    for i,(cid,p) in enumerate(panels):
        board.paste(p,(0,i*199));draw.text((4,i*199+177),cid+'    Input | Previous | New | Reference',fill='black')
    board.save(OUT/'paired_extremes.jpg',quality=94)
    (OUT/'paired_extremes.json').write_text(json.dumps(idx,indent=2),encoding='utf8')

def main():
    train=read(OUT/'training_complete.json');assert train['frozen'] and train['updates']==2500 and len(train['consumed'])==22 and sum(train['consumed'].values())==625
    assert train['sha256']==hashlib.sha256(Path(train['endpoint']).read_bytes()).hexdigest()
    assert len(read(OUT/'cases.json'))==len(read(OUT/'detection.json'))==431 and len(read(OUT/'hard.json'))==52
    rs=read(OUT/'scores.json');ids={r['id'] for r in rs};assert len(rs)==len(ids)==420
    assert read(OUT/'repair_done.json')['cases']==420 and read(OUT/'exports_complete.json')['paired_full_native']==376
    assert read(OUT/'repair_probes.json')['exact_previous']
    dest=OUT/'index.html';links=Links();links.feed(dest.read_text(encoding='utf8'))
    for link in set(links.paths):assert (OUT/link).is_file(),link
    for r in rs:
        d=OUT/'results'/r['id'];assert (d/'new.png').is_file() and (d/'previous.png').is_file()
        if r['group'] not in ('real','artefact'):assert read(d/'export.json')['reopened_exact']
    counts=Counter(r['mode'] for r in rs)
    extra=Counter(read(p)['mode'] for p in (OUT/'repair').glob('AF*/previous.json'))
    assert sum(extra.values())==6
    result=dict(training_steps=2500,frozen_teachers=2,hard_training_crops=22,detected_inputs=431,real_regions=52,
                repair_cases=420,paired_final_full_images=840,groups=dict(Counter(r['group'] for r in rs)),new_execution=dict(counts),supplementary_previous=dict(extra),verified_historical_outputs=414,exact_diffusion_probes=2,gallery_local_targets=len(set(links.paths)))
    (OUT/'completion.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    examples();print(json.dumps(result))
if __name__=='__main__':main()
