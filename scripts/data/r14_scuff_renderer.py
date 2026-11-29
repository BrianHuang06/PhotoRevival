"""Approved fragmented-scuff morphology, no real damage mask input."""
import numpy as np
import cv2
def render(a,seed):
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
 return x,m,(alpha==0)|m
