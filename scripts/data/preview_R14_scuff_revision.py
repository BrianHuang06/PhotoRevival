"""R14-inspired fragmented scuff previews, no training or real annotation masks."""
from pathlib import Path
import sys,cv2,numpy as np
ROOT=Path.cwd();sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from PIL import Image
from scripts.evaluation.repair_auto_real50 import rgb,read,write,board
OUT=ROOT/'artifacts/evaluations/R14_scuff_sample_revision_20261102';OUT.mkdir(exist_ok=True)
a=rgb(ROOT/'artifacts/evaluations/normal_texture_pilot_20261102/lrp_img13.png')
imgs=[];labels=[]
for seed in [101,102,103]:
 rng=np.random.default_rng(seed);alpha=np.zeros((512,512),np.float32)
 # Clusters of short, nearly horizontal scuffs concentrated near the left edge.
 for _ in range(32):
  cx=float(np.clip(rng.normal(65,40),5,195));cy=float(rng.uniform(10,502))
  for j in range(int(rng.integers(8,27))):
   x=int(np.clip(rng.normal(cx,14),0,510));y=int(np.clip(rng.normal(cy,8),0,510));length=int(rng.integers(2,23));layer=np.zeros_like(alpha)
   cv2.line(layer,(x,y),(min(511,x+length),int(np.clip(y+rng.integers(-3,4),0,511))),float(rng.uniform(.12,.65)),1)
   alpha=np.maximum(alpha,layer)
  # Tiny ragged flakes, not a large filled polygon.
  for j in range(int(rng.integers(2,7))):
   x,y=int(np.clip(rng.normal(cx,10),0,511)),int(np.clip(rng.normal(cy,7),0,511));rx,ry=rng.uniform(1,5),rng.uniform(1,3);t=np.linspace(0,2*np.pi,9,endpoint=False);rad=rng.uniform(.5,1.3,9)
   pts=np.stack([x+rx*np.cos(t)*rad,y+ry*np.sin(t)*rad],1).astype(np.int32);layer=np.zeros_like(alpha);cv2.fillPoly(layer,[pts],float(rng.uniform(.35,.95)));alpha=np.maximum(alpha,layer)
 # Sparse hairline scratches across the surface; do not whiten a whole region.
 for _ in range(70):
  x,y=rng.integers(0,512,2);length=int(rng.integers(5,55));layer=np.zeros_like(alpha);cv2.line(layer,(int(x),int(y)),(min(511,int(x+length)),int(np.clip(y+rng.integers(-10,11),0,511))),float(rng.uniform(.06,.22)),1);alpha=np.maximum(alpha,layer)
 alpha=cv2.GaussianBlur(alpha,(3,3),.35)
 paint=np.clip(220+rng.normal(0,10,(512,512)),180,250)
 x=np.rint(a*(1-alpha[...,None])+paint[...,None]*alpha[...,None]).clip(0,255).astype(np.uint8)
 m=np.max(np.abs(x.astype(np.int16)-a.astype(np.int16)),axis=2)>=3
 Image.fromarray(x).save(OUT/f'sample_{seed}.png');Image.fromarray(m.astype(np.uint8)*255).save(OUT/f'synthetic_truth_{seed}.png');imgs.append(x);labels.append('细擦痕与碎片剥蚀 '+str(seed))
board([a,*imgs],['背景',*labels],OUT/'samples.jpg',width=500)
old=read(ROOT/'artifacts/evaluations/auto_real50_20261029/protocol.json');r=next(r for r in old['items'] if r['review_id']=='R14');ref=rgb(ROOT/'MarkedImages'/r['export_path']);Image.fromarray(ref).save(OUT/'R14_reference.png')
write(OUT/'status.json',{'status':'appearance_draft_only_not_validated','trained':False,'reference':'R14 original image; qualitative morphology only, no copied damage pixels or manually drawn real masks','difference_from_rejected':'short fine scuffs and small flakes in edge clusters; no continuous opaque or cloudy filled large patch','limitations':['not yet demonstrated to match real distribution','no model accuracy claim','R14 must remain a diagnostic example, not a blind test after this use']})
(OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>以R14为参照的样本草稿：未训练</h1><p>上一轮大片斑块样本及模型已淘汰。当前改为短细擦痕、小碎片剥蚀和边缘聚集。只是外观草稿，不代表检测改善。</p><img style="width:100%" src="samples.jpg"><h2>真实参照R14</h2><img style="max-width:650px;width:100%" src="R14_reference.png">',encoding='utf-8')
