"""Native failure mining and visual review canvases, without assigning new labels."""
from pathlib import Path
import csv,json,hashlib,sys
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageOps

ROOT=Path(__file__).resolve().parents[2]
KEY='wide_damage_hard_cases_20261118'
AUD=ROOT/'artifacts/dataset_audits'/KEY
DATA=ROOT/'data/work'/KEY
ORIG=ROOT/'data/work/real_whole_red_20261118/v2/dataset.json'
REPAIR=ROOT/'artifacts/evaluations/annotated_real_repairs_20261118'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,obj):Path(p).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def mask(p):return np.array(Image.open(p).convert('L'))>0
def catalog():
    with (ROOT/'data/work/markedimages_v1/manifest.csv').open(encoding='utf-8-sig') as f:
        return {r['dataset_id']:r for r in csv.DictReader(f)}
def image_list(items,stem,ncol,w,h,per):
    for first in range(0,len(items),per):
        sub=items[first:first+per]
        board=Image.new('RGB',(w*ncol,(h+18)*((len(sub)+ncol-1)//ncol)),'white')
        draw=ImageDraw.Draw(board)
        for j,(label,pic) in enumerate(sub):
            thumb=pic.copy();thumb.thumbnail((w,h))
            x=j%ncol*w;y=j//ncol*(h+18)
            board.paste(thumb,(x+(w-thumb.width)//2,y));draw.text((x+2,y+h),label,fill='black')
        board.save(AUD/f'{stem}_{first//per:02d}.jpg',quality=91)
def overview():
    previous=read(ORIG)['items'];excluded={r['source_id'] for r in previous}
    recs=[];thumbs={}
    for r in catalog().values():
        if r['dataset_class']!='damaged_obvious' or r['split']!='train' or r['source_id'] in excluded:continue
        cid=r['dataset_id'];im=Image.open(ROOT/'MarkedImages'/r['export_path']).convert('RGB')
        im.thumbnail((230,175));gray=cv2.cvtColor(np.array(im),cv2.COLOR_RGB2GRAY)
        # Screen for elongated high-contrast light areas at thumbnail scale; proposals only.
        resp=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(19,19)))
        lab=((resp>36)&(gray>155)).astype(np.uint8);lab[:4]=0;lab[-4:]=0;lab[:,:4]=0;lab[:,-4:]=0
        _,_,st,_=cv2.connectedComponentsWithStats(lab,8)
        score=max([float(n)*max(w,h)/max(1,min(w,h))**.5 for _,_,w,h,n in st[1:] if n>=12] or [0])
        thumbs[cid]=im;recs.append(dict(id=cid,score=score,tag=r['damage_label_list'],source=r['source_id']))
    ranked=sorted(recs,key=lambda r:-r['score'])
    short=sorted({r['id'] for r in ranked[:150]}|{r['id'] for r in recs if any(t in r['tag'].split('|') for t in ('crack','tear','fold'))})
    image_list([(cid[-6:],thumbs[cid]) for cid in short],'screen',6,180,135,36)
    write(AUD/'screen.json',dict(scanned=len(recs),shortlist=short))
def existing():
    records=read(ORIG)['items'];whole=[];raws={'pos':[],'neg':[]};review=[]
    for r in records:
        cid=r['id'];d=REPAIR/'outputs'/cid
        rgb=np.array(Image.open(r['source_path']).convert('RGB'));gt=mask(r['paths']['positive_mask'])
        old=mask(d/'old_auto_mask.png');new=mask(d/'new_auto_mask.png')
        small=Image.fromarray(rgb);small.thumbnail((205,205));whole.append((cid,small))
        thickness=cv2.distanceTransform(gt.astype('uint8'),cv2.DIST_L2,5)
        for side,field in [('pos',((~old|~new)&gt)*np.minimum(thickness,10)**2*(thickness>=2)),
                           ('neg',(old|new)&~(cv2.dilate(gt.astype('uint8'),np.ones((13,13),'uint8'))>0))]:
            k=min(144,*gt.shape);stride=64;windows=[]
            for y in sorted(set([*range(0,gt.shape[0]-k+1,stride),gt.shape[0]-k])):
                for x in sorted(set([*range(0,gt.shape[1]-k+1,stride),gt.shape[1]-k])):
                    count=field[y:y+k,x:x+k].sum()
                    if count>10:windows.append((float(count),x,y))
            picked=[]
            for count,x,y in sorted(windows,reverse=True):
                if any(abs(x-X)<k and abs(y-Y)<k for X,Y in picked):continue
                picked.append((x,y))
                sy=slice(y,y+k);sx=slice(x,x+k)
                a=rgb[sy,sx].copy();b=a.copy()
                if side=='pos':
                    active=gt[sy,sx];color=np.array([250,52,52])
                else:
                    active=(old|new)[sy,sx];color=np.array([0,210,230])
                b[active]=np.rint(b[active]*.42+.58*color)
                num=len(raws[side]);key=f'{side}{num:03d}'
                raws[side].append((f'{key} {cid} {x},{y}',Image.fromarray(np.hstack((a,b)))))
                review.append(dict(key=key,id=cid,x=x,y=y,side=k,type=side))
                if len(picked)==(2 if side=='pos' else 3):break
    image_list(whole,'known',6,195,155,24)
    for side in raws:image_list(raws[side],side,3,288,144,18)
    write(AUD/'native_proposals.json',review)
if __name__=='__main__':
    AUD.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2)
    for stage in sys.argv[1:]:{'overview':overview,'existing':existing}[stage]()
