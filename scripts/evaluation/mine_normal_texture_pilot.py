import os,sys
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
ROOT=Path.cwd();sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch
from PIL import Image
from scripts.evaluation.repair_auto_real50 import read,write,sha,rgb,board
from photo_revival.native_zoo_detection import _load
from photo_revival import detector_zoo_models as models
OUT=ROOT/'artifacts/evaluations/normal_texture_pilot_20261102';OUT.mkdir(exist_ok=True)
torch.set_num_threads(4)
model,_=_load(str(ROOT/'artifacts/evaluations/auto_real50_20261029/detector.json'),'cuda')
rows=[]
for r in read(ROOT/'artifacts/dataset_audits/clean_texture_20260917/inspection.json')['records']:
 if not r['accepted'] or min(r['width'],r['height'])<512 or r['split']=='test':continue
 assert sha(r['path'])==r['sha256']
 a=rgb(r['path']);h,w=a.shape[:2];x=(w-512)//2;y=(h-512)//2;a=a[y:y+512,x:x+512].copy()
 with torch.inference_mode():s=model(models.tensor(a,'cuda')).sigmoid()[0,0].cpu().numpy()
 f=OUT/(Path(r['name']).stem+'.png');Image.fromarray(a).save(f)
 rows.append({**r,'crop':str(f),'box':[x,y,512,512],'crop_sha256':sha(f),'selected_fraction':float((s>=.1).mean())})
rows.sort(key=lambda r:-r['selected_fraction']);write(OUT/'candidates.json',rows)
for i in range(0,len(rows),6):board([rgb(r['crop']) for r in rows[i:i+6]],[r['name']+' '+r['split']+' %.2f%%'%(100*r['selected_fraction']) for r in rows[i:i+6]],OUT/f'candidates_{i//6}.jpg',width=350)
print([(r['name'],r['split'],round(r['selected_fraction'],4)) for r in rows])
