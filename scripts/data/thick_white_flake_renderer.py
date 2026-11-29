"""Small thick paper-like white flakes added to the approved scuff morphology."""
import numpy as np
import cv2
from scripts.data.r14_scuff_renderer import render as scuff

def render(clean,seed):
 under,scuff_target,scuff_valid=scuff(clean,seed)
 rng=np.random.default_rng(seed+3317);mask=np.zeros((512,512),np.uint8)
 for i in range(int(rng.integers(12,30))):
  cx=float(np.clip(rng.normal(60,38),4,200)) if i%3 else float(rng.uniform(20,492));cy=float(rng.uniform(8,504))
  rx=float(rng.uniform(3,15));ry=float(rng.uniform(2,11))
  if i%6==0:rx*=1.6;ry*=1.5
  theta=np.linspace(0,2*np.pi,32,endpoint=False);radius=rng.uniform(.65,1.25,32)
  pts=np.stack([cx+np.cos(theta)*rx*radius,cy+np.sin(theta)*ry*radius],1).astype(np.int32)
  cv2.fillPoly(mask,[pts],255)
 # Opaque interior, ragged thin rim and variable paper grain, never a huge uniform blob.
 core=cv2.erode(mask,np.ones((3,3),np.uint8))>0;support=mask>0
 noise=rng.random((512,512)).astype(np.float32)
 alpha=support*(.65+.3*noise);alpha[core]=.94+.06*noise[core]
 mottled=cv2.resize(rng.random((64,64)).astype(np.float32),(512,512),interpolation=cv2.INTER_LINEAR)
 paint=np.clip(218+28*mottled+10*(noise-.5),205,250)
 out=np.clip(np.rint(under*(1-alpha[...,None])+paint[...,None]*alpha[...,None]),0,255).astype(np.uint8)
 target=np.max(np.abs(out.astype(np.int16)-clean.astype(np.int16)),axis=2)>=3
 total_support=support|scuff_target|~scuff_valid
 valid=(~total_support)|target
 assert np.array_equal(out[~total_support],clean[~total_support])
 return out,target,valid
