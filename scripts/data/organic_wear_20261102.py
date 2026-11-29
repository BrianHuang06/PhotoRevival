"""Organic edge/interior wear synthesis; labels cover all visible changed pixels."""
import numpy as np
import cv2

def render(clean,seed,kind):
 rng=np.random.default_rng(seed);h,w=clean.shape[:2];yy,xx=np.mgrid[:h,:w].astype(np.float32)
 def field(n):return cv2.resize(rng.random((n,n)).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC).clip(0,1)
 coarse,medium,fine=field(7),field(27),field(110)
 edge=bool(rng.integers(2));side=int(rng.integers(4))
 if edge:
  dist=[xx,w-1-xx,yy,h-1-yy][side];boundary=rng.uniform(45,130)+55*(coarse-.5)+20*(medium-.5);level=(boundary-dist)/35
 else:
  cx,cy=rng.uniform(.2,.8,2)*[w,h];rx,ry=rng.uniform(55,190,2)
  level=(1-((xx-cx)/rx)**2-((yy-cy)/ry)**2)+.5*(coarse-.5)+.2*(medium-.5)
 support=level>0
 if kind=='abrasion':
  # Continuous faded underlayer plus clustered grains and directional scuffs.
  fade=np.clip(level,0,1)*rng.uniform(.10,.32)
  grain=np.clip((.55*medium+.45*fine-.42)*2.7,0,1)
  strokes=np.zeros((h,w),np.float32)
  for _ in range(140):
   x,y=rng.integers(0,w),rng.integers(0,h);length=int(rng.integers(3,35));cv2.line(strokes,(int(x),int(y)),(int(x+length),int(y+rng.integers(-4,5))),float(rng.uniform(.2,.9)),int(rng.integers(1,3)))
  alpha=support*np.clip(fade+grain*.65+strokes*.65,0,.97)
  alpha=cv2.GaussianBlur(alpha.astype(np.float32),(3,3),.35);support=alpha>0
 else:
  # Opaque worn interior with torn rim, thin fissures and retained emulsion islands.
  body=np.clip(level*10,0,1);islands=(medium>.77)&(fine>.55)
  alpha=body*rng.uniform(.75,1.)*(1-islands*.9)
  rim=(level>0)&(level<.17);alpha[rim]*=(.45+.55*fine[rim]);support=alpha>0
 # Paper/substrate is not a uniform polygon; preserve low-frequency mottling and fine grain.
 bright=rng.random()<.85
 paint=(rng.uniform(175,240) if bright else rng.uniform(20,75))+20*(coarse-.5)+16*(fine-.5)
 out=np.clip(np.rint(clean*(1-alpha[...,None])+paint[...,None]*alpha[...,None]),0,255).astype(np.uint8)
 delta=np.max(np.abs(out.astype(np.int16)-clean.astype(np.int16)),axis=2)
 positive=(delta>=3)&support;valid=(~support)|positive
 assert not np.any(positive&~valid);assert np.array_equal(out[~support],clean[~support])
 meta={'kind':kind,'edge':edge,'side':side if edge else None,'positive_fraction':float(positive.mean()),'support_fraction':float(support.mean()),'ambiguous_pixels':int((support&~positive).sum())}
 return out,positive,valid,meta
