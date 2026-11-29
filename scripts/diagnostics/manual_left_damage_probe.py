"""Assistant hand-drawn repair selection, explicitly not a ground-truth mask."""
from pathlib import Path
import json, hashlib, sys
import numpy as np
import cv2
from PIL import Image, ImageDraw
from scripts.diagnostics.local_abrasion_repair_probe import board

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/manual_left_damage_probe_20261029'
SOURCE=ROOT/'artifacts/evaluations/native_point_visual_comparison_20261029/damaged_obvious_000803/input.png'
ROI=[64,176,310,952]
DETAIL=[76,590,304,920]
# Native 816x1024 coordinates, manually traced from the input photograph.
# No threshold, learned detector, or image-dependent pixel selection is used.
POLYGONS=[
 [[102,205],[117,203],[123,211],[116,226],[103,229],[99,218]],
 [[283,192],[295,194],[299,205],[292,219],[280,218],[278,207]],
 [[274,225],[297,225],[299,236],[289,246],[271,250],[266,241]],
 [[269,252],[284,253],[286,264],[277,277],[259,282],[256,273]],
 [[245,282],[261,280],[270,289],[259,301],[241,310],[234,305]],
 [[224,304],[242,299],[246,311],[234,321],[215,327],[210,321]],
 [[177,288],[194,286],[202,296],[195,307],[179,307],[173,299]],
 [[145,317],[160,319],[164,332],[155,342],[138,340],[138,330]],
 [[128,338],[143,338],[145,350],[135,360],[124,371],[115,367],[115,356]],
 [[113,389],[133,389],[139,399],[130,411],[111,408],[105,400]],
 [[117,414],[136,416],[149,421],[145,429],[120,430],[113,423]],
 [[157,423],[173,424],[176,439],[166,454],[153,449],[151,438]],
 [[151,463],[163,462],[171,474],[161,491],[159,505],[146,502],[144,489]],
 [[156,511],[168,510],[174,519],[169,533],[153,541],[146,535],[148,521]],
 [[91,511],[106,510],[114,518],[106,530],[92,538],[84,532],[83,521]],
 [[91,564],[103,570],[103,585],[97,601],[99,610],[86,615],[80,606],[84,591],[84,579]],
 [[170,610],[192,609],[213,617],[210,630],[191,635],[173,632],[161,624]],
 [[134,637],[151,634],[166,643],[171,654],[158,665],[144,676],[130,670],[125,657]],
 [[124,681],[140,683],[146,695],[139,708],[123,717],[114,711],[113,696]],
 [[113,730],[129,726],[142,735],[140,751],[132,764],[119,770],[110,759],[107,744]],
 [[199,728],[213,734],[218,750],[212,766],[201,775],[190,767],[190,752],[193,738]],
 [[135,791],[153,792],[165,799],[177,802],[181,813],[164,823],[141,822],[128,815],[123,806]],
 [[256,861],[270,859],[283,866],[286,876],[299,879],[305,891],[288,898],[269,895],[251,889],[247,877]],
 [[212,897],[230,895],[241,901],[239,911],[224,919],[208,915],[201,906]],
 [[130,931],[148,928],[166,936],[166,945],[151,952],[135,949],[123,941]]
]
STROKES=[
 ([(102,242),(111,245),(112,254)],3),
 ([(104,281),(120,285),(131,285)],3),
 ([(267,234),(252,236)],3),
 ([(267,264),(251,267)],3),
 ([(229,325),(215,334),(201,338)],4),
 ([(192,341),(179,349),(166,355)],4),
 ([(137,376),(146,382),(158,384)],3),
 ([(140,400),(152,403),(169,405)],3),
 ([(171,409),(178,416)],3),
 ([(123,430),(142,433)],3),
 ([(159,452),(155,463)],3),
 ([(173,472),(180,474)],3),
 ([(162,547),(154,553),(145,554)],3),
 ([(88,610),(112,610)],4),
 ([(112,630),(130,634)],3),
 ([(113,646),(133,650),(153,652)],4),
 ([(117,674),(131,679)],3),
 ([(133,710),(156,706),(169,702)],3),
 ([(135,722),(155,718)],3),
 ([(187,727),(190,718)],3),
 ([(198,777),(201,797),(202,813),(199,832)],5),
 ([(146,823),(163,827),(174,823)],3),
 ([(257,900),(249,906),(242,911)],3),
 ([(224,926),(238,929),(249,933)],3)
]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,v):
    with p.open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2)

def prepare():
    assert not OUT.exists()
    im=Image.open(SOURCE).convert('RGB');assert im.size==(816,1024)
    OUT.mkdir(parents=True)
    mask=Image.new('L',im.size);d=ImageDraw.Draw(mask)
    for points in POLYGONS:d.polygon([tuple(p) for p in points],fill=255)
    for points,width in STROKES:d.line([tuple(p) for p in points],fill=255,width=width,joint='curve')
    mask.save(OUT/'manual_mask.png');im.save(OUT/'input.png')
    a=np.array(im);s=np.array(mask)>0;overlay=a.copy()
    overlay[s]=np.rint(a[s]*.4+np.array([255,35,20])*.6).astype(np.uint8)
    Image.fromarray(overlay).save(OUT/'manual_overlay.png')
    board([a,overlay],['原图','助手手工选区（红）'],OUT/'annotation_left.png',ROI,width=350)
    checkpoint=read(ROOT/'artifacts/evaluations/real_photo_own_model_20261022/protocol.json')['checkpoint']
    assert sha(ROOT/checkpoint['path'])==checkpoint['sha256']
    write(OUT/'protocol.json',dict(question='Does hand-selecting visible left abrasion improve the same existing repair methods?',
      necessity='Automatic detector missed the region and automatic local contrast proposals covered almost all of it. A hand-drawn selection has not been tested; user explicitly requested this diagnostic.',
      prior_evidence=['local_abrasion_repair_probe_20261029','local_abrasion_pilot_20261029_verified'],
      alternatives='No new training, thresholds, downloads or generated reconstruction; reuse two existing repairers with one identical hand mask.',
      decision='If selected lesions improve, retain assisted repair evidence; if texture is lost, record the repair limitation without claiming a perfect-mask upper bound.',
      source_sha256=sha(SOURCE),mask_sha256=sha(OUT/'manual_mask.png'),script_sha256=sha(Path(__file__)),
      runner_sha256=sha(ROOT/'scripts/evaluation/preview_real_photo_own_model.py'),
      head_sha256=sha(ROOT/'src/photo_revival/telea_residual_pilot.py'),checkpoint=checkpoint,
      polygons=POLYGONS,strokes=STROKES,roi=ROI,detail=DETAIL,
      scope='Assistant visual repair selection, not exhaustive, not pixel-accurate ground truth. Broad faded wear and fine ambiguous marks may remain. Unselected pixels are unknown, not normal labels. No training use.',
      stop='One mask reviewed before results, exactly Telea radius3 and frozen residual A. No result-driven mask revision or parameter sweep; preserve original outside selection; under25MB.',
      manual_mask_pixels=int(s.sum()),roi_fraction=float(s[ROI[1]:ROI[3],ROI[0]:ROI[2]].mean()),
      training_updates=0,detector_calls=0,product_defaults_changed=False))
    print('Manual overlay ready for inspection before repair.',flush=True)

def run():
    import torch
    from scripts.evaluation import preview_real_photo_own_model as own
    p=read(OUT/'protocol.json');review=read(OUT/'annotation_review.json')
    assert review['proceed'] and review['mask_sha256']==p['mask_sha256']
    for path,key in [(SOURCE,'source_sha256'),(OUT/'manual_mask.png','mask_sha256'),(Path(__file__),'script_sha256'),(Path(own.__file__),'runner_sha256'),(ROOT/'src/photo_revival/telea_residual_pilot.py','head_sha256')]:assert sha(path)==p[key]
    assert sha(ROOT/p['checkpoint']['path'])==p['checkpoint']['sha256']
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);cv2.setNumThreads(1)
    a=np.array(Image.open(SOURCE).convert('RGB'));mask=np.array(Image.open(OUT/'manual_mask.png'));s=mask>0
    telea=cv2.inpaint(a,mask,3,cv2.INPAINT_TELEA)
    model=own.load_head(ROOT/p['checkpoint']['path'],'cpu').requires_grad_(False)
    pred,stats=own.tiled_prediction(model,a,telea,mask)
    restored=a.copy();restored[s]=np.clip(np.rint(pred[s]*255),0,255).astype(np.uint8)
    assert stats['network_calls']<=3
    for name,result in [('telea',telea),('A',restored)]:
        assert np.array_equal(result[~s],a[~s]);Image.fromarray(result).save(OUT/f'{name}.png')
        assert np.array_equal(np.array(Image.open(OUT/f'{name}.png')),result)
    overlay=np.array(Image.open(OUT/'manual_overlay.png'))
    board([a,overlay,telea,restored],['原图','手工选区（红）','手工选区 + Telea','手工选区 + 现有修复 A'],OUT/'left_comparison.png',ROI,width=270)
    board([a,overlay,telea,restored],['原图','手工选区（红）','手工选区 + Telea','手工选区 + 现有修复 A'],OUT/'detail_comparison.png',DETAIL,width=300)
    board([a,telea,restored],['原图','手工选区 + Telea','手工选区 + 现有修复 A'],OUT/'full_comparison.png',width=400)
    write(OUT/'results.json',dict(inference=stats,mask_pixels=int(s.sum()),outside_mask_unchanged=True,
      outputs={name:dict(sha256=sha(OUT/f'{name}.png'),changed_pixels=int(np.any(res!=a,axis=2).sum())) for name,res in [('telea',telea),('A',restored)]},
      selected_input_mean=float(a[s].mean()),telea_mean=float(telea[s].mean()),A_mean=float(restored[s].mean()),
      warning='Brightness change is descriptive, not repair accuracy. No clean reference.',training_updates=0))
    assert sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<25_000_000
    print(json.dumps(stats),flush=True)

if __name__=='__main__':{'prepare':prepare,'run':run}[sys.argv[1]]()
