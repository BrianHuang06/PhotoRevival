"""Bounded automatic local bright-abrasion proposal; not annotation or oracle."""
from pathlib import Path
import json
import hashlib
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scripts.diagnostics.experiment_preflight import check

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/local_abrasion_repair_probe_20261029'
PRIOR=ROOT/'artifacts/evaluations/native_point_visual_comparison_20261029/damaged_obvious_000803'
ROI=[64,96,304,928]
DETAIL=[80,560,304,840]
RECIPES={'fine':9,'broad':31}


def read(p): return json.loads(p.read_text(encoding='utf8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v): p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def save(p,a): Image.fromarray(a).save(p)


def proposal(image,size):
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    response=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size)))
    mask=(response>=16).astype(np.uint8)*255
    mask=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    region=np.zeros(mask.shape,np.uint8)
    x,y,r,b=ROI;region[y:b,x:r]=255
    return cv2.bitwise_and(mask,region)


def freeze():
    assert not OUT.exists()
    prior=ROOT/'artifacts/evaluations/real_left_damage_diagnostic_20261029_verified'
    plan=read(prior/'plan.json')
    plan.update(question='Does a fixed local bright-residual proposal reduce the visible left abrasion, and does repair choice change artifacts?',
        necessity='Prior threshold-only test misses the user-identified abrasion. This tests an alternate automatic proposal on that region and holds each mask fixed across two existing repairs.',
        decision_if_supported='Retain local visual improvement only as an assisted research probe; investigate false edits before any full-image deployment.',
        decision_if_rejected='Record residual damage/blur and stop these two recipes; no parameter sweep or training.',
        hypothesis_evidence=['artifacts/evaluations/real_left_damage_diagnostic_20261029_verified/findings.json','artifacts/evaluations/real_scratch_boundary_v2_telea_20261022/visual_review.json'],
        cache_inputs=[(PRIOR/'input.png').relative_to(ROOT).as_posix(),(PRIOR/'restored_0.8.png').relative_to(ROOT).as_posix()],
        label_semantics='Automatic local-contrast candidates are not verified damage labels. User-pointed ROI is an intervention boundary, not ground truth. No hand-painted masks, training labels or accuracy claims.',
        stop_conditions=['Exactly one historical photo, fixed ROI, two kernels9/31 with threshold16 and 1px margin, two repairs each. No post-view adjustment.','Preserve all pixels outside proposal; stop on nonfinite outputs, hash mismatch or >40MB.'],
        resources=dict(estimated_new_bytes=20000000,max_new_bytes=40000000,minimum_free_bytes=5000000000,cache_retention='Four full outputs, two masks, overlays and finite crops; no new weights or latent caches.'),
        output_directory=OUT.relative_to(ROOT).as_posix())
    errors=check(plan); assert not errors,errors
    own=read(ROOT/'artifacts/evaluations/real_photo_own_model_20261022/protocol.json')
    assert sha(ROOT/own['checkpoint']['path'])==own['checkpoint']['sha256']
    OUT.mkdir();write(OUT/'plan.json',plan);write(OUT/'preflight.json',dict(status='passed'))
    write(OUT/'protocol.json',dict(input_sha256=sha(PRIOR/'input.png'),baseline_sha256=sha(PRIOR/'restored_0.8.png'),
        recipes=RECIPES,roi=ROI,detail=DETAIL,threshold=16,margin_pixels=1,telea_radius=3,checkpoint=own['checkpoint'],
        script_sha256=sha(Path(__file__)),
        runner_sha256=sha(ROOT/'scripts/evaluation/preview_real_photo_own_model.py'),
        head_sha256=sha(ROOT/'src/photo_revival/telea_residual_pilot.py'),
        design='Replace automatic detector proposal only within user-indicated left window; outside that window use original pixels. No claim of fully automatic localization or perfect masks.',
        readout='Nonblind visible residual and texture preservation. Compare repairers under identical masks. Not PSNR, accuracy or faithful reconstruction proof.'))
    (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'))
    print('Frozen one photo, two automatic local proposals, four repairs.',flush=True)


def board(images,labels,path,box=None,width=250):
    if box:
        a,b,c,d=box; images=[im[b:d,a:c] for im in images]
    thumbs=[ImageOps.contain(Image.fromarray(im),(width-12,850)) for im in images]
    canvas=Image.new('RGB',(width*len(images),max(im.height for im in thumbs)+46),'#faf9f6')
    draw=ImageDraw.Draw(canvas);font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    for i,(im,label) in enumerate(zip(thumbs,labels)):
        draw.text((i*width+6,8),label,fill='#222',font=font);canvas.paste(im,(i*width+6,38))
    canvas.save(path)


def run():
    import torch
    from scripts.evaluation import preview_real_photo_own_model as own
    p=read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text()
    assert sha(Path(__file__))==p['script_sha256']
    assert sha(Path(own.__file__))==p['runner_sha256']
    assert sha(ROOT/'src/photo_revival/telea_residual_pilot.py')==p['head_sha256']
    assert sha(PRIOR/'input.png')==p['input_sha256'] and sha(PRIOR/'restored_0.8.png')==p['baseline_sha256']
    assert sha(ROOT/p['checkpoint']['path'])==p['checkpoint']['sha256']
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1)
    model=own.load_head(ROOT/p['checkpoint']['path'],'cpu').requires_grad_(False)
    image=np.array(Image.open(PRIOR/'input.png'));base=np.array(Image.open(PRIOR/'restored_0.8.png'))
    records=[];arrays={}
    for name,size in RECIPES.items():
        mask=proposal(image,size);support=mask>0
        telea=cv2.inpaint(image,mask,3,cv2.INPAINT_TELEA)
        prediction,details=own.tiled_prediction(model,image,telea,mask)
        repaired=image.copy();repaired[support]=np.clip(np.rint(prediction[support]*255),0,255).astype(np.uint8)
        assert np.array_equal(telea[~support],image[~support]) and np.array_equal(repaired[~support],image[~support])
        assert details['network_calls']<=3
        overlay=image.copy();overlay[support]=(image[support]*.35+np.array([255,40,20])*.65).astype(np.uint8)
        for kind,a in [('mask',mask),('telea',telea),('A',repaired),('overlay',overlay)]:save(OUT/f'{name}_{kind}.png',a)
        arrays[name]=(telea,repaired)
        board([image,overlay,telea,repaired],['原图','自动提议范围（红）','同范围 + Telea','同范围 + A'],OUT/f'{name}_left.png',ROI)
        board([image,base,telea,repaired],['原图','此前 0.80','局部提议 + Telea','局部提议 + A'],OUT/f'{name}_detail.png',DETAIL,width=300)
        records.append(dict(recipe=name,kernel=size,mask_pixels=int(support.sum()),roi_pixels=(ROI[2]-ROI[0])*(ROI[3]-ROI[1]),
            inference=details,changed_pixels_telea=int(np.any(telea!=image,axis=2).sum()),changed_pixels_A=int(np.any(repaired!=image,axis=2).sum())))
        print(name,records[-1],flush=True)
    board([image,base,arrays['fine'][0],arrays['broad'][0]],['原图','此前 0.80','细痕提议 + Telea','宽磨损提议 + Telea'],OUT/'full_comparison.png',width=300)
    write(OUT/'results.json',dict(records=records,training_updates=0,detector_network_calls=0,repair_network_calls=sum(r['inference']['network_calls'] for r in records),outside_mask_unchanged=True,
        scope='Assisted local diagnostic, not ground truth or full-image autonomous detector. Awaiting visual review.'))
    assert sum(f.stat().st_size for f in OUT.iterdir())<40000000


if __name__=='__main__': {'freeze':freeze,'run':run}[sys.argv[1]]()
