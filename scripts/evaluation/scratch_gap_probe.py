"""Frozen known-gap stress probe; only images are passed to the detector."""
from __future__ import annotations
import hashlib
import cv2
import numpy as np
from PIL import Image,ImageDraw


def render(clean,source_id,gap,polarity,native_ignore=None):
    assert clean.shape==(512,512,3) and gap in (12,24) and polarity in ("bright","dark")
    seed=int.from_bytes(hashlib.sha256(("cldice_gap_20261025:"+source_id).encode()).digest()[:8],"little")
    rng=np.random.default_rng(seed); yy,xx=np.indices((512,512))
    support=np.zeros((512,512),bool);corridors=[];lefts=[];rights=[];gaps=[]
    lo,hi=256-gap//2,256+gap//2
    for width,center_y in ((1,160),(2,352)):
        x=np.arange(96,417);phase=rng.uniform(0,2*np.pi)
        curve=np.rint(center_y+5*np.sin((x-96)/320*2*np.pi+phase)).astype(int)
        canvas=Image.new("L",(512,512));draw=ImageDraw.Draw(canvas)
        for part in (x<lo,x>=hi):
            points=[(int(px),int(py)) for px,py in zip(x[part],curve[part])]
            draw.line(points,fill=255,width=width)
        painted=np.asarray(canvas)>0
        # Trim raster endpoints to ensure the nominal gap is genuinely untouched.
        painted[:,lo:hi]=False;support|=painted
        centerline=np.rint(center_y+5*np.sin((np.arange(512)-96)/320*2*np.pi+phase)).astype(int)
        band=np.abs(yy-centerline[None,:])<=4
        corridor=band&(xx>=lo-16)&(xx<hi+16)
        corridors.append(corridor)
        lefts.append(painted&(xx>=lo-16)&(xx<lo))
        rights.append(painted&(xx>=hi)&(xx<hi+16))
        gaps.append((np.abs(yy-centerline[None,:])<=width)&(xx>=lo)&(xx<hi))
    change=24 if polarity=="bright" else -24
    image=clean.copy();image[support]=np.clip(clean[support].astype(np.int16)+change,0,255).astype(np.uint8)
    difference=np.abs(image.astype(np.int16)-clean.astype(np.int16)).max(2)
    truth=support&(difference>=3);ignore=support&~truth
    if native_ignore is not None:ignore|=native_ignore&~truth
    assert np.array_equal(truth,difference>=3) and np.array_equal(image[~support],clean[~support])
    left=np.asarray(lefts)&truth;right=np.asarray(rights)&truth;gap_masks=np.asarray(gaps);corridors=np.asarray(corridors)
    assert not np.any(gap_masks&support) and np.array_equal(image[np.any(gap_masks,axis=0)],clean[np.any(gap_masks,axis=0)])
    return image,truth,ignore,dict(corridors=corridors,left=left,right=right,gaps=gap_masks)


def measure(pred,ignore,geometry):
    records=[]
    for corridor,left,right,gap in zip(geometry["corridors"],geometry["left"],geometry["right"],geometry["gaps"]):
        eligible=bool(left.any() and right.any() and not (gap&ignore).any())
        _,labels=cv2.connectedComponents((pred&corridor).astype(np.uint8),connectivity=8)
        a=set(np.unique(labels[left]))-{0};b=set(np.unique(labels[right]))-{0}
        records.append(dict(eligible=eligible,bridged=bool(a&b) if eligible else None,
            both_anchors_detected=bool(a and b) if eligible else None,
            gap_pixels=int((gap&~ignore).sum()),selected_gap_pixels=int((pred&gap&~ignore).sum())))
    return records


def numeric_checks():
    clean=np.full((512,512,3),128,np.uint8);checks=[]
    for gap in (12,24):
        for polarity in ("bright","dark"):
            image,truth,ignore,g=render(clean,"analytic",gap,polarity)
            exact=measure(truth,ignore,g)
            assert all(r["eligible"] and not r["bridged"] and r["both_anchors_detected"] for r in exact)
            connected=truth|np.any(g["gaps"],axis=0)
            assert all(r["bridged"] for r in measure(connected,ignore,g))
            assert all(not r["both_anchors_detected"] and not r["bridged"] for r in measure(truth&~np.any(g["right"],axis=0),ignore,g))
            checks.append(dict(gap=gap,polarity=polarity,truth_pixels=int(truth.sum()),gap_pixels=int(g["gaps"].sum())))
    return dict(status="passed",cases=checks)
