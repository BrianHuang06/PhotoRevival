"""Supplemental fixed real-input review; no labels or threshold tuning."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont
from photo_revival.training.supervision_lora_trainer import read,write,sha
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from scripts.training.train_detector_hard_mining_20261113 import OUT,ROOT,CASES,arr
def main():
    torch.set_num_threads(4);p=read(OUT/'protocol.json');s=read(OUT/'summary.json');t=s['calibrated_threshold']
    write(OUT/'real_review_protocol.json',dict(script_sha256=sha(__file__),cases_sha256=sha(CASES),threshold=t,scope='Eight existing real research inputs; no ground truth, no threshold tuning, no repair inference'))
    old=NativeZooScratchDetector(p['baseline_config'],'cuda');new=NativeZooScratchDetector(OUT/'detector.json','cuda')
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18);html=[];stats=[]
    rows=read(CASES)
    chosen=[r for r in rows if r['group']=='real' or r['id'] in ['material_tex037_v00_light','material_tex047_v00_light','material_tex056_v00_dark','material_tex173_v00_light','material_tex116_v00_dark','material_tex240_v00_dark']]
    for r in chosen:
        a=arr(r['input']);dest=OUT/r['id'];dest.mkdir(exist_ok=True)
        if r['group']=='real':
            b=old.detect_with_details(a).score>=.1;score=new.detect_with_details(a).score;n=score>=t
            np.savez_compressed(dest/'score.npz',score=score)
            Image.fromarray((b*255).astype('uint8')).save(dest/'old.png');Image.fromarray((n*255).astype('uint8')).save(dest/'new_calibrated.png')
        else:b=arr(dest/'old.png','L')>0;n=arr(dest/'new_calibrated.png','L')>0
        images=[Image.fromarray(a)]
        previous=arr(ROOT/'artifacts/evaluations/material_detector_retention_20261113'/r['id']/'new_calibrated.png','L')>0
        assert previous.shape==b.shape
        for mask in [b,previous,n]:
            ov=a.copy();ov[mask]=np.rint(a[mask]*.4+np.array([255,30,30])*.6).astype('uint8');images.append(Image.fromarray(ov))
        w=500;h=round(a.shape[0]*w/a.shape[1]);board=Image.new('RGB',(w*4,h+42),'white');draw=ImageDraw.Draw(board)
        for j,(im,label) in enumerate(zip(images,['输入','原始旧检测器 0.1','上一轮保留细线候选',f'本轮难例候选 {t:.4f}'])):
            board.paste(im.resize((w,h)),(w*j,42));draw.text((w*j+8,8),label,font=font,fill='black')
        board.save(dest/'review.jpg',quality=93);html.append(f'<h2>{r["id"]}</h2><img style="max-width:100%" src="{r["id"]}/review.jpg">')
        stats.append(dict(id=r['id'],group=r['group'],old_selected=float(b.mean()),new_selected=float(n.mean())))
    write(OUT/'real_review_selection.json',stats)
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>检测器素材监督候选：旧 / 新</h1><p>红色为自动选区。实拍无人工真值，不能用选区更多证明更准确；只查看校准候选，未进行修复。</p>'+''.join(html),encoding='utf-8')
    print('Created',len(stats),'review boards')
if __name__=='__main__':main()
