"""Whole-photo review sheets and display-only detail crops, never repair masks."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from PIL import Image,ImageOps,ImageDraw,ImageFont
from scripts.evaluation.evaluate_structure_preserve_20261104 import read,rgb,board
OUT=ROOT/'artifacts/evaluations/structure_anchor_20261104'

def main():
    dest=OUT/'review';dest.mkdir(exist_ok=True)
    rows=read(OUT/'historical_results.json');lookup={r['id']:r for r in rows}
    boxes=read(ROOT/'artifacts/evaluations/existing_case_review_20261104/detail_boxes.json')
    for rid,box in boxes.items():
        row=lookup[rid];images=[]
        for path in [row['source'],row['baseline_repair'],OUT/'historical'/rid/'repair.png']:
            a=rgb(path);h,w=a.shape[:2];x0,y0,x1,y1=box;images.append(a[int(y0*h):int(y1*h),int(x0*w):int(x1*w)])
        board(images,[rid+' 原图细节','原检测器 + A','保护候选 + A'],dest/(rid+'_detail.jpg'))
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20)
    for start in range(0,len(rows),5):
        panels=[]
        for row in rows[start:start+5]:
            with Image.open(OUT/'historical'/row['id']/'comparison.jpg') as im:thumb=ImageOps.contain(im,(1380,570))
            panel=Image.new('RGB',(1400,thumb.height+38),'white');ImageDraw.Draw(panel).text((10,5),row['id'],font=font,fill='black');panel.paste(thumb,((1400-thumb.width)//2,34));panels.append(panel)
        sheet=Image.new('RGB',(1400,sum(p.height for p in panels)), '#dddddd');y=0
        for panel in panels:sheet.paste(panel,(0,y));y+=panel.height
        sheet.save(dest/f'sheet_{start//5:02d}.jpg',quality=92)
    print('Generated',len(boxes),'details and',len(range(0,len(rows),5)),'whole-photo sheets')

if __name__=='__main__':main()
