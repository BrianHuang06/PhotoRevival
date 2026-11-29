from pathlib import Path
import json
from PIL import Image,ImageOps,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/scratch_other_sources_20261103'
OUT.mkdir(exist_ok=True)
files=sorted((ROOT/'data/datasets/photo_dataset/damaged_photos').glob('*.jpg'))
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
items=[]
for i,p in enumerate(files,1):items.append(dict(id=f'S{i:03d}',path=str(p)))
for start in range(0,len(items),24):
    board=Image.new('RGB',(1440,1440),'#faf8f2');d=ImageDraw.Draw(board)
    for j,r in enumerate(items[start:start+24]):
        x=j%6*240;y=j//6*360
        im=ImageOps.contain(Image.open(r['path']).convert('RGB'),(232,315))
        board.paste(im,(x+(240-im.width)//2,y+35));d.text((x+4,y+5),r['id']+' '+Path(r['path']).stem,font=font,fill='black')
    board.save(OUT/f'sheet_{start//24+1}.jpg',quality=94)
(OUT/'candidates.json').write_text(json.dumps(items,ensure_ascii=False,indent=2),encoding='utf-8')
print(len(items))
