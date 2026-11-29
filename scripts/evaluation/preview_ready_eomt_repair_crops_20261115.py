"""Predeclared fixed/representative crops; safely preview completed outputs."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/eomt_full_repair_cfg1_20261115'
p=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'));cases=p['cases'];mats=[r for r in cases if r['group']=='materials']
ids=['material_tex'+n+'_v00_'+tone for n,tone in [('037','light'),('047','light'),('056','dark'),('173','light'),('116','dark'),('240','dark')]]
ids += [r['id'] for r in cases if r['group']=='real']
ids += [r['id'] for tone in ('light','dark') for r in sorted([r for r in mats if r['tone']==tone],key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())[:4]]
ready=[]
for c in cases:
    if c['id'] not in ids:continue
    d=OUT/c['id']
    if not (d/'new.json').exists():continue
    union=(np.asarray(Image.open(d/'old_mask.png'))>0)|(np.asarray(Image.open(d/'new_mask.png'))>0)
    h,w=union.shape;side=min(256,h,w);xs=list(range(0,w-side+1,max(1,side//2)))+[w-side];ys=list(range(0,h-side+1,max(1,side//2)))+[h-side]
    _,x,y=max((int(union[y:y+side,x:x+side].sum()),x,y) for x in xs for y in ys)
    panels=([('Reference',c['target'])] if c['group']=='materials' else [])+[('Input',c['input']),('Current',d/'old.png'),('EoMT full',d/'new.png')]
    board=Image.new('RGB',(side*len(panels),side+36),'white');draw=ImageDraw.Draw(board)
    for j,(label,path) in enumerate(panels):board.paste(Image.open(path).convert('RGB').crop((x,y,x+side,y+side)),(j*side,0));draw.text((j*side+4,side+6),label,fill='black')
    board.save(d/'early_native_preview.png');ready.append(c['id'])
print(json.dumps(ready))
