"""Single-photo response diagnosis, not threshold optimization or a benchmark."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scripts.diagnostics.experiment_preflight import check

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / 'artifacts/evaluations/native_point_visual_comparison_20261029'
OUT = ROOT / 'artifacts/evaluations/real_left_damage_diagnostic_20261029_verified'
THRESHOLDS = [.01, .05, .2, .39, .8, .95]
REGIONS = dict(left=[64,96,304,928], face=[336,208,568,504])
CONFIGS = dict(expanded='artifacts/evaluations/native_point_coverage_pilot_20261027/expanded_research_detector.json',
               original='artifacts/evaluations/segformer_original_pixel_crops_20261024/original512_research_detector.json')


def read(p): return json.loads(p.read_text(encoding='utf8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p, value): p.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
def crop(a, box):
    x,y,r,b=box
    return a[y:b,x:r]


def freeze():
    assert not OUT.exists()
    plan=read(PRIOR/'plan.json')
    plan.update(question='Why is the user-identified left abrasion not repaired: low response, threshold filtering, or tile blending?',
        necessity='The previous disagreement-selected crop underrepresented the main visible failure. Inspect raw responses on the user-identified area, not optimize a threshold.',
        decision_if_supported='Record response failure and whether lower thresholds introduce visible collateral edits; keep model/default unchanged.',
        decision_if_rejected='If coverage is adequate, investigate same-mask repair limitations; no automatic training.',
        hypothesis_evidence=['artifacts/evaluations/native_point_visual_comparison_20261029/observations.json'],
        cache_inputs=['artifacts/evaluations/native_point_visual_comparison_20261029/damaged_obvious_000803/input.png'],
        actual_evaluated_sources=['damaged_obvious_000803'],
        sources_registry_note='Inherited development registry is not evaluated in this single historical-real-photo diagnostic.',
        source_lineage_check='Exact saved original-resolution RGB from the preceding comparison; hash verified. ROI is a viewing window, never a damage label.',
        label_semantics='No new labels. ROI includes damage and background. Mask area and score quantiles are not recall or accuracy.',
        stop_conditions=['Two frozen models x six original512 tiles maximum. Six fixed score cutoffs; no extension, training or hand-painted masks.', 'Require exact replay of earlier expanded .8/.95 masks and outputs.'],
        resources=dict(estimated_new_bytes=25000000,max_new_bytes=50000000,minimum_free_bytes=5000000000,
            cache_retention='Two float32 response maps, finite diagnostic PNGs and scalar stats; no new weights.'),
        output_directory=OUT.relative_to(ROOT).as_posix())
    errors=check(plan)
    assert not errors, errors
    OUT.mkdir()
    write(OUT/'plan.json',plan)
    write(OUT/'preflight.json',dict(status='passed',errors=errors))
    configs={k:dict(path=v,sha256=sha(ROOT/v),checkpoint_sha256=read(ROOT/v)['checkpoint_sha256']) for k,v in CONFIGS.items()}
    write(OUT/'protocol.json',dict(thresholds=THRESHOLDS,regions=REGIONS,configs=configs,
        input_sha256=sha(PRIOR/'damaged_obvious_000803/input.png'),script_sha256=sha(Path(__file__)),
        purpose='Single already-seen photo causal inspection; cutoffs are fixed stress checks, not selected defaults. No clean reference or ground-truth damage masks.',
        roi_selection='User-identified left abrasion plus face safety view selected from original before response inspection.'))
    (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json'))
    print('Frozen two models, one photo, six fixed response cutoffs.',flush=True)


def panel(arrays, labels, path, box=None, width=240):
    images=[Image.fromarray(crop(a,box) if box else a) for a in arrays]
    thumbs=[ImageOps.contain(im,(width-12,800)) for im in images]
    height=max(im.height for im in thumbs)+48
    canvas=Image.new('RGB',(width*len(images),height),'#faf9f6')
    d=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    for i,(im,label) in enumerate(zip(thumbs,labels)):
        d.text((i*width+6,8),label,fill='#222',font=font)
        canvas.paste(im,(i*width+6,38))
    canvas.save(path)


def run():
    from scripts.training.pilot_native_point_coverage import configure
    import cv2
    import torch
    from photo_revival.native_zoo_detection import NativeZooScratchDetector, _load
    configure()
    protocol=read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text()
    assert sha(Path(__file__))==protocol['script_sha256']
    inputpath=PRIOR/'damaged_obvious_000803/input.png'
    assert sha(inputpath)==protocol['input_sha256']
    image=np.array(Image.open(inputpath).convert('RGB'))
    h,w=image.shape[:2]
    records=[]; calls=0
    for arm,config in protocol['configs'].items():
        configpath=ROOT/config['path']
        assert sha(configpath)==config['sha256']
        model,_=_load(str(configpath.resolve()),'cuda')
        tile_scores=[]
        handle=model.register_forward_hook(lambda m,args,out: tile_scores.append(out.detach().sigmoid()[0,0].cpu().numpy()))
        try:
            result=NativeZooScratchDetector(configpath,device='cuda').detect_with_details(image)
        finally:
            handle.remove()
        scores=result.score
        tiles=result.metadata['tiles']
        assert len(tiles)==len(tile_scores)==6
        calls+=len(tiles)
        cover=np.zeros((h,w),np.uint8);maximum=np.zeros((h,w),np.float32)
        for box, response in zip(tiles,tile_scores):
            x,y,r,b=box
            cover[y:b,x:r]+=1
            maximum[y:b,x:r]=np.maximum(maximum[y:b,x:r],response[:b-y,:r-x])
        assert np.all(cover>0) and np.isfinite(scores).all()
        np.savez_compressed(OUT/f'{arm}_scores.npz',score=scores)
        quantiles={name:dict(zip(['min','p50','p90','p95','p99','max'],map(float,np.quantile(crop(scores,box),[0,.5,.9,.95,.99,1])))) for name,box in REGIONS.items()}
        rows=[];outputs={};overlays={}
        for t in THRESHOLDS:
            mask=(scores>=t).astype(np.uint8)*255
            repaired=cv2.inpaint(image,mask,3,cv2.INPAINT_TELEA)
            assert np.array_equal(repaired[mask==0],image[mask==0])
            if arm=='expanded' and t in [.8,.95]:
                for name,a in [('mask',mask),('restored',repaired)]:
                    assert np.array_equal(a,np.array(Image.open(PRIOR/f'damaged_obvious_000803/{name}_{t}.png')))
            overlay=image.copy()
            overlay[mask>0]=(image[mask>0]*.35+np.array([255,40,20])*.65).astype(np.uint8)
            for kind,a in [('mask',mask),('restored',repaired),('overlay',overlay)]:
                Image.fromarray(a).save(OUT/f'{arm}_{kind}_{t}.png')
            rows.append(dict(threshold=t,full_mask_pixels=int((mask>0).sum()),
                regions={name:dict(pixels=int(crop(mask,box).size),mask_pixels=int((crop(mask,box)>0).sum()),
                    mask_fraction=float((crop(mask,box)>0).mean()),raw_any_tile_fraction=float((crop(maximum,box)>=t).mean())) for name,box in REGIONS.items()}))
            outputs[t]=repaired;overlays[t]=overlay
        for region,box in REGIONS.items():
            panel([image]+[outputs[t] for t in [.8,.39,.05,.01]],['原图','0.80 修复','0.39 修复','0.05 修复','0.01 修复'],OUT/f'{arm}_{region}_repairs.png',box)
            panel([image]+[overlays[t] for t in [.8,.39,.05,.01]],['原图','0.80 检测','0.39 检测','0.05 检测','0.01 检测'],OUT/f'{arm}_{region}_overlays.png',box)
        panel([image,outputs[.8],outputs[.05],outputs[.01]],['原图','0.80','0.05','0.01'],OUT/f'{arm}_full.png',width=300)
        records.append(dict(arm=arm,metadata=result.metadata,minimum_tile_coverage=int(cover.min()),regions=REGIONS,quantiles=quantiles,thresholds=rows))
        print(arm,json.dumps(quantiles),flush=True)
    write(OUT/'results.json',dict(records=records,model_calls=calls,training_updates=0,
        replay_expanded_high_thresholds_exact=True,outside_mask_unchanged=True,
        limitations='Region area is not damage recall. Uncalibrated score is not confidence probability. No clean target. Visual conclusions pending.'))
    assert sum(p.stat().st_size for p in OUT.iterdir())<50000000
    print('Complete: twelve tile calls, no training.',flush=True)


if __name__=='__main__':
    {'freeze':freeze,'run':run}[sys.argv[1]]()
