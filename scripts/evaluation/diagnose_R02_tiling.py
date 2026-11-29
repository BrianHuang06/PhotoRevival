from pathlib import Path
import os,sys
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path.cwd();sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch
from PIL import Image
from scripts.evaluation.repair_auto_real50 import read,write,rgb,board,sha
from photo_revival.native_zoo_detection import NativeZooScratchDetector
P=ROOT/'artifacts/evaluations/R02_flip_invert_20261102';OUT=ROOT/'artifacts/evaluations/R02_tiling_audit_20261102';OUT.mkdir(exist_ok=True)
a=rgb(P/'original_input.png');h,w=a.shape[:2]
torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
d=NativeZooScratchDetector(P/'detector.json',device='cuda')
class Dense(NativeZooScratchDetector):
 @staticmethod
 def positions(n):return [0] if n<=512 else sorted({*range(0,n-512+1,256),n-512})
with np.load(P/'original_score.npz') as z:base=z['score']
variants=[('baseline',base)];stats=[]
for name,dx,dy in [('shift_x192',192,0),('shift_y192',0,192),('shift_xy192',192,192),('stride256',0,0)]:
 x=np.pad(a,((dy,0),(dx,0),(0,0)),mode='reflect')
 result=(Dense(P/'detector.json',device='cuda') if name=='stride256' else d).detect_with_details(x)
 score=result.score[dy:dy+h,dx:dx+w];np.savez_compressed(OUT/(name+'.npz'),score=score);variants.append((name,score));print(name,flush=True)
labels=['原分块','横向错开192','纵向错开192','横纵均错开192','重叠加大：步长256'];overlays=[]
for name,s in variants:
 m=s>=.1;v=a.copy();v[m]=np.rint(a[m]*.4+np.array([255,35,20])*.6).astype(np.uint8);overlays.append(v);Image.fromarray(v).save(OUT/(name+'.png'))
 stats.append({'name':name,'selected_fraction':float(m.mean()),'mask_iou_with_baseline':float((m&(base>=.1)).sum()/np.maximum(1,(m|(base>=.1)).sum()))})
board(overlays,labels,OUT/'comparison.jpg',width=500)
board([v[int(h*.27):int(h*.64)] for v in overlays],labels,OUT/'crack_comparison.jpg',width=600)
write(OUT/'results.json',{'threshold':.1,'source_sha256':sha(P/'original_input.png'),'manual_masks':False,'resize':False,'stats':stats,'padding':'reflect left/top for grid shifts; scores cropped back to original coordinates'})
print('DONE',flush=True)
