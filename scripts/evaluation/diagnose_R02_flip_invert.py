from pathlib import Path
import os,sys,json
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path.cwd();sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch
from PIL import Image
from scripts.evaluation.repair_auto_real50 import read,write,sha,rgb,board,OUT as OLD
from photo_revival.native_zoo_detection import NativeZooScratchDetector
OUT=ROOT/'artifacts/evaluations/R02_flip_invert_20261102';OUT.mkdir(exist_ok=True)
p=read(OLD/'protocol.json');item=next(i for i in p['items'] if i['review_id']=='R02')
source=ROOT/'MarkedImages'/item['export_path'];assert sha(source)==item['export_sha256']
a=rgb(source);h,w=a.shape[:2]
cfg=read(OLD/'detector.json');cfg['threshold']=.1;write(OUT/'detector.json',cfg)
torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
d=NativeZooScratchDetector(OUT/'detector.json',device='cuda')
labels=['原图检测','水平翻转后检测（已对齐）','明暗反转后检测','翻转＋明暗反转（已对齐）'];overlays=[];records=[]
for name,flip,invert in [('original',False,False),('flip',True,False),('invert',False,True),('flip_invert',True,True)]:
 x=a.copy()
 if invert:x=255-x
 if flip:x=x[:,::-1].copy()
 Image.fromarray(x).save(OUT/(name+'_input.png'))
 result=d.detect_with_details(x);score=result.score[:,::-1].copy() if flip else result.score
 np.savez_compressed(OUT/(name+'_score.npz'),score=score)
 m=score>=.1;Image.fromarray(m.astype(np.uint8)*255).save(OUT/(name+'_mask.png'))
 overlay=a.copy();overlay[m]=np.rint(a[m]*.4+np.array([255,35,20])*.6).astype(np.uint8)
 Image.fromarray(overlay).save(OUT/(name+'_overlay.png'));overlays.append(overlay)
 records.append({'variant':name,'selected_fraction':float(m.mean()),'tiles':result.metadata['tiles']})
 print(name,records[-1]['selected_fraction'],flush=True)
board(overlays,labels,OUT/'comparison.jpg',width=600)
# A broad viewing crop, never supplied to the detector and not a damage label.
box=[0,int(h*.27),w,int(h*.64)]
l,t,r,b=box;board([v[t:b,l:r] for v in overlays],labels,OUT/'crack_comparison.jpg',width=600)
with np.load(OLD/'images/R02/response.npz') as z:old=z['score']
with np.load(OUT/'original_score.npz') as z:new=z['score']
write(OUT/'results.json',{'source':item,'threshold':.1,'records':records,'native_size':[w,h],'original_replay_max_abs_difference':float(np.abs(new-old).max()),'manual_masks':False,'view_crop_only':box,'note':'All predictions native resolution, flip outputs aligned back; scores are not calibrated probabilities. No restoration or training.'})
(OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>R02 翻转与明暗反转诊断</title><h1>R02：原图 / 水平翻转 / 明暗反转 / 两者组合</h1><p>阈值均为0.1，全部结果已对齐原图。红色为自动检测区域。局部裁图仅用于展示。</p><img style="width:100%" src="comparison.jpg"><h2>裂痕局部</h2><img style="width:100%" src="crack_comparison.jpg">',encoding='utf-8')
print('DONE',flush=True)
