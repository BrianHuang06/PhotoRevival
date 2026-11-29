"""Review contact sheets from existing outputs only; never change experiment images."""
import json,argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageOps
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'artifacts/evaluations';DET=BASE/'detector_fusion_20261116';REP=BASE/'fusion_repair_cfg1_20261116'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def mask(p):return np.asarray(Image.open(p).convert('L'))>0
def detector():
    p=read(DET/'protocol_v2.json');cases={c['id']:c for c in read(p['eval_parent_protocol'])['cases']};ids=read(DET/'visual_selection.json');paths=[];native=[]
    for cid in ids:
        d=DET/'evaluation_v4'/cid;c=cases[cid];a=np.asarray(Image.open(c['input']).convert('RGB'))
        mm=[mask(d/'current.png'),mask(BASE/'eomt_full_finetune_20261115/evaluation'/cid/'calibrated.png'),mask(d/'fusion.png')];union=mm[0]|mm[1]|mm[2];h,w=union.shape;side=min(256,h,w)
        xs=list(range(0,w-side+1,max(1,side//2)))+[w-side];ys=list(range(0,h-side+1,max(1,side//2)))+[h-side];_,x,y=max((int(union[y:y+side,x:x+side].sum()),x,y) for x in xs for y in ys)
        panels=[a]
        for m in mm:
            ov=a.copy();ov[m]=np.rint(a[m]*.4+np.array([255,35,35])*.6).astype('uint8');panels.append(ov)
        board=Image.new('RGB',(4*side,side+30),'white');draw=ImageDraw.Draw(board)
        for j,(label,v) in enumerate(zip(['Input','Current','EoMT','Fusion'],panels)):board.paste(Image.fromarray(v[y:y+side,x:x+side]),(j*side,0));draw.text((j*side+4,side+5),label,fill='black')
        board.save(d/'review_native.png');paths.append((cid,d/'comparison.jpg'));native.append((cid,d/'review_native.png'))
    sheets(DET,paths,'overview');sheets(DET,native,'native')
def sheets(out,items,prefix):
    dest=out/'review_sheets';dest.mkdir(exist_ok=True)
    for k in range(0,len(items),4):
        ims=[]
        for cid,path in items[k:k+4]:
            im=Image.open(path).convert('RGB');row=Image.new('RGB',(im.width,im.height+24),'#eeeeee');row.paste(im,(0,24));ImageDraw.Draw(row).text((4,5),cid,fill='black');ims.append(row)
        canvas=Image.new('RGB',(max(v.width for v in ims),sum(v.height for v in ims)),'white');y=0
        for im in ims:canvas.paste(im,(0,y));y+=im.height
        canvas.save(dest/f'{prefix}_{k//4:02d}.jpg',quality=97)
    print(prefix,len(items),'cases',str(dest))
def repair():
    ids=read(REP/'review_selection.json')['unique'];sheets(REP,[(cid,REP/cid/'review_reference.png') for cid in ids],'native')
    p=read(REP/'protocol.json');sheets(REP,[(c['id'],REP/c['id']/'comparison.jpg') for c in p['cases'] if c['group']=='real'],'real_overview')
def ready():
    p=read(REP/'protocol.json');ids=['material_tex037_v00_light','material_tex047_v00_light','material_tex056_v00_dark','material_tex173_v00_light','material_tex116_v00_dark','material_tex240_v00_dark'];dest=REP/'early_fixed_review';dest.mkdir(exist_ok=True)
    for c in p['cases']:
        if c['id'] not in ids and c['group']!='real':continue
        d=REP/c['id'];path=dest/(c['id']+'.png')
        if path.exists() or not (d/'fusion.json').exists():continue
        union=mask(d/'current_mask.png')|mask(d/'eomt_mask.png')|mask(d/'fusion_mask.png');h,w=union.shape;side=min(256,h,w)
        xs=list(range(0,w-side+1,max(1,side//2)))+[w-side];ys=list(range(0,h-side+1,max(1,side//2)))+[h-side];_,x,y=max((int(union[y:y+side,x:x+side].sum()),x,y) for x in xs for y in ys)
        panels=([('Reference',c['target'])] if c['group']=='materials' else [])+[('Input',c['input'])]+[(a,d/(a+'.png')) for a in ('current','eomt','fusion')]
        board=Image.new('RGB',(side*len(panels),side+35),'white');draw=ImageDraw.Draw(board)
        for j,(label,src) in enumerate(panels):board.paste(Image.open(src).convert('RGB').crop((x,y,x+side,y+side)),(j*side,0));draw.text((j*side+4,side+6),label,fill='black')
        board.save(path);print(c['id'],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['detector','repair','ready']);args=parser.parse_args();{'detector':detector,'repair':repair,'ready':ready}[args.stage]()
