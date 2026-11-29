from pathlib import Path
import sys,os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path.cwd();sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import torch,numpy as np,cv2
from scripts.data.organic_wear_20261102 import render
from scripts.evaluation.repair_auto_real50 import rgb,read,write,board
from photo_revival.native_zoo_detection import _load
from photo_revival import detector_zoo_models as models
P=ROOT/'artifacts/evaluations/organic_wear_pilot_20261102';BASE=ROOT/'artifacts/evaluations/large_damage_mixed_pilot_20261102/hard/detector.json';prior=ROOT/'artifacts/evaluations/normal_texture_pilot_20261102'
torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
cases=[]
for n in [19,73,194]:
 clean=rgb(prior/f'lrp_img{n}.png')
 for kind in ['abrasion','peeling']:
  for draw in range(8):
   x,t,v,meta=render(clean,555000+n*100+draw,kind);interior=cv2.erode(t.astype(np.uint8),np.ones((7,7),np.uint8))>0;cases.append((n,kind,draw,x,t,v,interior,meta))
rows=[]
for arm in ['baseline','control','hard']:
 model,_=_load(str(BASE if arm=='baseline' else P/arm/'detector.json'),'cuda')
 for n,kind,draw,x,t,v,interior,meta in cases:
  with torch.inference_mode():score=model(models.tensor(x,'cuda')).sigmoid()[0,0].cpu().numpy()
  m=score>=.1;boundary=t&~interior
  rows.append({'arm':arm,'source':n,'kind':kind,'draw':draw,**meta,'recall':float(m[t].mean()),'interior_recall':float(m[interior].mean()) if interior.any() else None,'boundary_recall':float(m[boundary].mean()),'normal_fpr':float(m[v&~t].mean())})
 print(arm,'48 validation cases',flush=True)
write(P/'coverage_evaluation.json',rows)
summary={a:{k:{key:float(np.mean([r[key] for r in rows if r['arm']==a and r['kind']==k and r[key] is not None])) for key in ['recall','interior_recall','boundary_recall','normal_fpr']} for k in ['abrasion','peeling']} for a in ['baseline','control','hard']}
write(P/'coverage_summary.json',summary);print(summary)
