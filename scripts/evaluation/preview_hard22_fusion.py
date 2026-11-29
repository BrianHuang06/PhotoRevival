"""Native detector panels and repair detail panels tied to the same approved supports."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/hard22_fusion_20261119'
DATA=ROOT/'data/work/wide_damage_hard_cases_20261118'
def load(p):return json.loads(p.read_text(encoding='utf8'))
def overlay(a,m,c):
    b=a.copy();b[m]=np.rint(b[m]*.44+np.asarray(c)*.56)
    return b
def sheet(items,dest,width=560,per=8):
    for first in range(0,len(items),per):
        rows=items[first:first+per];tile=(width//4)+24
        b=Image.new('RGB',(width*2,tile*((len(rows)+1)//2)),'white');draw=ImageDraw.Draw(b)
        for j,(key,p) in enumerate(rows):
            a=Image.open(p);a.thumbnail((width,tile-24));x=width*(j%2);y=tile*(j//2)
            b.paste(a,(x,y));draw.text((x+3,y+tile-22),key,fill='black')
        b.save(dest/f'{first//per:02d}.jpg',quality=92)
def main():
    refs=load(DATA/'dataset.json')['items']+load(OUT/'heldout_review/validation.json');rr=load(OUT/'hard.json');index={r['key']:r for r in rr}
    dest=OUT/'detector_details';dest.mkdir(exist_ok=True);boards=[]
    for r in refs:
        row=index[r['key']];cid=row['case'];d=OUT/'detection'/cid
        box=r.get('review_xyxy',r['bbox_xyxy']);x,y,X,Y=r['bbox_xyxy']
        label=Image.open(r['label'] if 'label' in r else DATA/r['paths']['labels'])
        # Review window can extend beyond the saved supervision crop. Pad as ignore.
        local=Image.new('L',(box[2]-box[0],box[3]-box[1]),255);local.paste(label,(x-box[0],y-box[1]))
        v=np.array(local)!=255;a=np.array(Image.open(r['source']).convert('RGB').crop(box))
        ms=[np.array(Image.open(d/(k+'.png')).crop(box))>0 for k in ('previous','new')]
        assert int(v.sum())==r['labeled_pixels']
        panel=np.hstack([a,overlay(a,v,[53,205,88] if r['kind']=='normal_texture' else [242,60,56]),*[overlay(a,m,[0,174,222]) for m in ms]])
        path=dest/(r['key']+'.jpg');Image.fromarray(panel).save(path,quality=93);boards.append((r['key'],path))
    sheet(boards,dest)
    if (OUT/'scores.json').exists():
        exports=[];sub=OUT/'repair_details';sub.mkdir(exist_ok=True)
        for c in load(OUT/'scores.json'):
            for r in c['hard']:exports.append((c['source']+' '+r['key'],OUT/'results'/c['id']/(r['key']+'.jpg')))
        sheet(exports,sub)
    samples=[('real_D038','D038_band_2','D038  横贯天空的宽白带'),('AF123','AF123_crack5','AF123  背景上的斜裂纹'),('real_N081','neg095','N081  需要保留的墙面数字'),('annotated_R23','neg065','R23  需要保留的支撑线')]
    if all((OUT/'results'/cid/(key+'.jpg')).exists() for cid,key,_ in samples):
        font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
        board=Image.new('RGB',(840,790),'#f6f5f1');draw=ImageDraw.Draw(board)
        for j,label in enumerate(['输入','上一版修复','本版修复']):
            draw.text((j*280+12,6),label,font=font,fill='#233633')
        for i,(cid,key,label) in enumerate(samples):
            src=Image.open(OUT/'results'/cid/(key+'.jpg'));w=src.width//3
            top=36+i*188
            draw.text((10,top),label,font=font,fill='#233633')
            for j in range(3):
                part=src.crop((j*w,0,(j+1)*w,src.height));part.thumbnail((266,151),Image.Resampling.LANCZOS)
                board.paste(part,(10+j*280,top+28))
        board.save(OUT/'real_examples.jpg',quality=95)
if __name__=='__main__':main()
