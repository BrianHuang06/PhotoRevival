from pathlib import Path
import os,sys
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path.cwd();sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import torch,numpy as np,cv2
from scripts.evaluation.repair_auto_real50 import read,write,rgb
from scripts.data.thick_white_flake_renderer import render as thick
from scripts.data.r14_scuff_renderer import render as scuff
from photo_revival.native_zoo_detection import _load
from photo_revival import detector_zoo_models as models
P=ROOT/'artifacts/evaluations/thick_white_flake_pilot_20261102';torch.set_num_threads(4)
cases=[]
for n in [19,73,194]:
 clean=rgb(ROOT/f'artifacts/evaluations/normal_texture_pilot_20261102/lrp_img{n}.png')
 for draw in range(4):
  seed=660000+n*10+draw;x,t,v=thick(clean,seed);under,_,_=scuff(clean,seed);white=t&(np.max(np.abs(x.astype(np.int16)-under.astype(np.int16)),axis=2)>=3);core=cv2.erode(white.astype(np.uint8),np.ones((3,3),np.uint8))>0;cases.append((n,draw,x,t,v,white,core))
rows=[]
for arm in ['baseline','control','hard']:
 cfg=ROOT/'artifacts/evaluations/r14_scuff_training_20261102/hard/detector.json' if arm=='baseline' else P/arm/'detector.json';model,_=_load(str(cfg),'cuda')
 for n,draw,x,t,v,white,core in cases:
  with torch.inference_mode():m=model(models.tensor(x,'cuda')).sigmoid()[0,0].cpu().numpy()>=.1
  rows.append({'arm':arm,'source':n,'draw':draw,'white_recall':float(m[white].mean()),'core_recall':float(m[core].mean()),'normal_fpr':float(m[v&~t].mean())})
summary={a:{k:float(np.mean([r[k] for r in rows if r['arm']==a])) for k in ['white_recall','core_recall','normal_fpr']} for a in ['baseline','control','hard']}
write(P/'white_validation.json',{'cases':rows,'summary':summary,'scope':'12 same-renderer heldout-seed synthetic cases on3 backgrounds heldout from this finetune; not real recall'})
print(summary)
