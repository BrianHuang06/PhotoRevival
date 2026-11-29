"""Bounded same-mask texture-copy diagnostic; no model or mask selection."""
from pathlib import Path
import json, hashlib, time
import cv2
import numpy as np
from PIL import Image
from scripts.diagnostics.local_abrasion_repair_probe import board

ROOT=Path(__file__).resolve().parents[2]
PRIOR=ROOT/'artifacts/evaluations/manual_left_damage_probe_20261029'
OUT=ROOT/'artifacts/evaluations/texture_patch_repair_probe_20261029'
ROI=[64,176,310,952]
DETAIL=[76,590,304,920]
PATCH=11
RADIUS=96

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,v):
    with p.open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2)

def repair(original,mask,domain):
    """Greedy confidence-front copying from originally unselected donor patches.

    Simplified exemplar mechanism, not a Criminisi/PatchMatch reproduction.
    A donor is merely outside this mask; that does not certify it is undamaged.
    """
    h,w=mask.shape;r=PATCH//2;start=time.monotonic()
    out=original.copy();unknown=mask.copy();trace=[]
    allowed=np.zeros((h,w),np.uint8)
    x0,y0,x1,y1=domain;allowed[y0:y1,x0:x1]=1;allowed[mask]=0
    donor_ok=cv2.erode(allowed,np.ones((PATCH,PATCH),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    source=original.astype(np.float32)
    while unknown.any():
        assert len(trace)<2000 and time.monotonic()-start<180,'Bounded probe budget exceeded'
        known=(~unknown).astype(np.float32)
        front=unknown & (cv2.dilate(known,np.ones((3,3),np.uint8))>0)
        confidence=cv2.boxFilter(known,-1,(PATCH,PATCH),normalize=True,borderType=cv2.BORDER_CONSTANT)
        confidence[~front]=-1
        cy,cx=np.unravel_index(np.argmax(confidence),confidence.shape)
        assert r<=cx<w-r and r<=cy<h-r
        tx,ty=cx-r,cy-r
        local_unknown=unknown[ty:ty+PATCH,tx:tx+PATCH].copy()
        weight=(~local_unknown).astype(np.float32)
        assert weight.sum()>0
        sx0=max(x0,cx-RADIUS-r);sy0=max(y0,cy-RADIUS-r)
        sx1=min(x1,cx+RADIUS+r+1);sy1=min(y1,cy+RADIUS+r+1)
        crop=source[sy0:sy1,sx0:sx1]
        template=out[ty:ty+PATCH,tx:tx+PATCH].astype(np.float32)
        score=cv2.matchTemplate(crop,template,cv2.TM_SQDIFF,mask=weight)
        score=np.maximum(score,0)/(3*weight.sum())
        yy,xx=np.indices(score.shape);center_y=yy+sy0+r;center_x=xx+sx0+r
        valid=donor_ok[sy0+r:sy1-r,sx0+r:sx1-r]
        assert valid.any(),'No originally unselected source patch in local domain'
        score+=25*((center_y-cy)**2+(center_x-cx)**2)/(RADIUS**2)
        score[~valid]=np.inf
        iy,ix=np.unravel_index(np.argmin(score),score.shape);dy,dx=iy+sy0,ix+sx0
        donor=original[dy:dy+PATCH,dx:dx+PATCH]
        assert not mask[dy:dy+PATCH,dx:dx+PATCH].any()
        out[ty:ty+PATCH,tx:tx+PATCH][local_unknown]=donor[local_unknown]
        unknown[ty:ty+PATCH,tx:tx+PATCH][local_unknown]=False
        trace.append(dict(target_xy=[int(tx),int(ty)],donor_xy=[int(dx),int(dy)],filled=int(local_unknown.sum()),cost=float(score[iy,ix])))
        if len(trace)%100==0:print('patches',len(trace),'remaining',int(unknown.sum()),flush=True)
    assert np.array_equal(out[~mask],original[~mask])
    return out,trace,time.monotonic()-start

def main():
    assert not OUT.exists();OUT.mkdir(parents=True)
    cv2.setNumThreads(1)
    protocol=dict(question='Can local exemplar texture copying reduce the broad smooth patches left by Telea under the identical manual selection?',
      necessity='Previous hand-mask repair failed; residual A inherits Telea as its output base. Existing SDXL/DiffPIR and alpha-blend trials do not test direct native-pixel texture copying.',
      mechanism='Copy originally unselected texture patches matched on known boundary pixels, rather than interpolate missing interior colors.',
      alternatives='Do nothing preserves damage; more Telea radius/threshold sweeps do not test a new source of texture. Reuse prior exact Telea and A outputs.',
      evaluation='One historical real photo, nonblind visual inspection of identical frozen left and detail windows plus whole photo. No clean reference, texture energy is not correctness.',
      choice_if_helpful='Retain only a partial reduction of smoothing; examine seams and copied damage before any production or training proposal.',
      choice_if_failed='Stop this prototype, preserve output; do not expand donors, patch sizes or tuning.',
      parameters=dict(patch=PATCH,search_radius=RADIUS,distance_cost=25,fill_order='highest known-pixel fraction on current fill front; row-major tie',donor_domain=ROI,donors='only original image patches with zero overlap with original hand mask; unselected does not mean clean',blend='none; copy only originally selected pixels'),
      input_sha256=sha(PRIOR/'input.png'),mask_sha256=sha(PRIOR/'manual_mask.png'),telea_sha256=sha(PRIOR/'telea.png'),A_sha256=sha(PRIOR/'A.png'),
      script_sha256=sha(Path(__file__)),limits=dict(images=1,variants=1,seconds=180,patches=2000,max_bytes=15000000),training_updates=0,product_default_changed=False,
      sources=['https://webspace.science.uu.nl/~telea001/Shapes/Inpainting','https://www.microsoft.com/en-us/research/publication/region-filling-and-object-removal-by-exemplar-based-inpainting/'],
      caveat='Simplified exemplar-copy diagnostic, not an exact implementation of the cited research, not a learned large-hole restoration model. Manual selection may include original texture; source patches may contain missed damage.')
    write(OUT/'protocol.json',protocol)
    a=np.array(Image.open(PRIOR/'input.png'));mask=np.array(Image.open(PRIOR/'manual_mask.png'))>0
    telea=np.array(Image.open(PRIOR/'telea.png'));old=np.array(Image.open(PRIOR/'A.png'))
    result,trace,seconds=repair(a,mask,ROI)
    Image.fromarray(result).save(OUT/'texture_copy.png');write(OUT/'patch_trace.json',trace)
    # Independent replay verifies every selected pixel comes from the recorded original donor,
    # donors avoid all selected pixels, and no unselected pixel changes.
    replay=a.copy();remaining=mask.copy();total=0
    for t in trace:
        x,y=t['target_xy'];dx,dy=t['donor_xy'];region=np.s_[y:y+PATCH,x:x+PATCH];s=remaining[region].copy()
        assert int(s.sum())==t['filled'];assert not mask[dy:dy+PATCH,dx:dx+PATCH].any()
        assert ROI[0]<=dx and dx+PATCH<=ROI[2] and ROI[1]<=dy and dy+PATCH<=ROI[3]
        replay[region][s]=a[dy:dy+PATCH,dx:dx+PATCH][s];remaining[region][s]=False;total+=t['filled']
    assert not remaining.any() and total==int(mask.sum()) and np.array_equal(result,replay)
    assert np.array_equal(np.array(Image.open(OUT/'texture_copy.png')),replay)
    assert np.array_equal(replay[~mask],a[~mask])
    labels=['原图','此前 Telea','此前修复 A','同选区纹理块复制']
    for name,box,width in [('left',ROI,270),('detail',DETAIL,300),('full',None,350)]:
        board([a,telea,old,result],labels,OUT/(name+'_comparison.png'),box,width=width)
    write(OUT/'verification.json',dict(status='passed',patches=len(trace),selected_pixels=total,seconds=seconds,exact_trace_replay=True,outside_unchanged=True,
      source_patches_avoid_original_mask=True,source_patches_semantically_clean='unknown',output_sha256=sha(OUT/'texture_copy.png'),training_updates=0))
    assert sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())<protocol['limits']['max_bytes']
    print('Complete',len(trace),'patches',round(seconds,2),'seconds',flush=True)

if __name__=='__main__':main()
