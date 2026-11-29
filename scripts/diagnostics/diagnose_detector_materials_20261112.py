"""Read-only threshold/geometry/data-domain diagnostics; frozen detector unchanged."""
from pathlib import Path
import json,time
import numpy as np
import cv2,torch
from PIL import Image
from photo_revival.training.supervision_lora_trainer import read,write,sha
from photo_revival.native_zoo_detection import NativeZooScratchDetector,_load
from photo_revival import detector_zoo_models as models
from scripts.data.build_mixed_damage_diagnostic import line_layer,apply_layer
ROOT=Path(__file__).resolve().parents[2];AUDIT=ROOT/'artifacts/evaluations/detector_materials_20261112';OUT=ROOT/'artifacts/evaluations/detector_diagnosis_20261112'
THRESHOLDS=[.0001,.001,.003,.01,.03,.05,.1,.2,.5]
IDS=['material_tex037_v00_light','material_tex047_v00_light','material_tex056_v00_dark','material_tex173_v00_light','material_tex116_v00_dark','material_tex240_v00_dark']
def arr(path,mode='RGB'):return np.asarray(Image.open(path).convert(mode))
def counts(score,vis,normal,trust,t=.1):
    pred=score>=t
    return dict(tp=int((pred&vis).sum()),positive=int(vis.sum()),selected_trusted=int((pred&trust).sum()),selected=int(pred.sum()),normal_fp=int((pred&normal).sum()),normal=int(normal.sum()))
def summary(c):
    div=lambda a,b:a/b if b else None
    return dict(**c,recall=div(c['tp'],c['positive']),precision=div(c['tp'],c['selected_trusted']),normal_fpr=div(c['normal_fp'],c['normal']),
      normal_share=div(c['normal_fp'],c['selected']),f1=div(2*c['tp'],c['positive']+c['selected_trusted']))
def total(rows):return summary({k:sum(r[k] for r in rows) for k in ['tp','positive','selected_trusted','selected','normal_fp','normal']})
def main():
    OUT.mkdir(exist_ok=True);rows=[r for r in read(ROOT/'artifacts/evaluations/all_textures1024_20261112/evaluation_cases.json') if r['group']=='materials']
    lock=read(ROOT/'configs/research_method_lock.json');cfg=ROOT/lock['detector_config'];parent=ROOT/'artifacts/evaluations/auto_real50_20261029/detector.json'
    protocol=dict(script_sha256=sha(__file__),audit_protocol_sha256=sha(AUDIT/'protocol.json'),detector_config_sha256=sha(cfg),parent_config_sha256=sha(parent),
      threshold_grid=THRESHOLDS,diagnostic_cases=IDS,scale_factors=[.5,1.,2.],boundary_tolerance_pixels=[0,1,2,4,8,16],
      synthetic_line_control='Historical line renderer, six new fixed seeds, same clean512windows as material crops; diagnostic only, not new repair dataset',training=False,production_changed=False)
    write(OUT/'protocol.json',protocol);torch.set_num_threads(4)
    grid={str(t):[] for t in THRESHOLDS};boundary={str(k):[] for k in [0,1,2,4,8,16]};distributions=[]
    for r in rows:
        rec=read(AUDIT/r['id']/'record.json');sp=AUDIT/r['id']/'score.npz';assert sha(sp)==rec['score_sha256']
        with np.load(sp) as z:score=z['score']
        vis=arr(r['mask'],'L')>0;trust=arr(r['trusted_reference'],'L')>0;normal=(arr(r['alpha_support'],'L')==0)&trust
        for t in THRESHOLDS:grid[str(t)].append(counts(score,vis,normal,trust,t))
        pred=score>=.1
        for k in [0,1,2,4,8,16]:
            expanded=pred if k==0 else cv2.dilate(pred.astype('uint8'),np.ones((2*k+1,2*k+1),'uint8'))>0
            boundary[str(k)].append(dict(hit=int((expanded&vis).sum()),positive=int(vis.sum()),normal_hit=int((expanded&normal).sum()),normal=int(normal.sum())))
        distributions.append(dict(id=r['id'],visible_score_quantiles=np.quantile(score[vis],[0,.1,.5,.9,1]).tolist(),fraction_visible_below_001=float((score[vis]<.001).mean())))
    write(OUT/'threshold_sweep.json',{k:total(v) for k,v in grid.items()});write(OUT/'score_distributions.json',distributions)
    write(OUT/'boundary_diagnostic.json',{k:dict(recall=sum(r['hit'] for r in v)/sum(r['positive'] for r in v),normal_fpr=sum(r['normal_hit'] for r in v)/sum(r['normal'] for r in v)) for k,v in boundary.items()})
    detector=NativeZooScratchDetector(cfg,'cuda');older=NativeZooScratchDetector(parent,'cuda');tests=[];tensor_checks=[]
    for r in rows:
        if r['id'] not in IDS:continue
        inp=arr(r['input']);target=arr(r['target']);vis=arr(r['mask'],'L')>0;trust=arr(r['trusted_reference'],'L')>0;normal=(arr(r['alpha_support'],'L')==0)&trust
        for scale in [.5,1.,2.]:
            im=Image.fromarray(inp).resize((int(1024*scale),)*2,Image.Resampling.BICUBIC);result=detector.detect_with_details(np.asarray(im))
            score=cv2.resize(result.score,(1024,1024),interpolation=cv2.INTER_LINEAR) if scale!=1 else result.score
            if scale==1:
                with np.load(AUDIT/r['id']/'score.npz') as z:assert np.allclose(score,z['score'],atol=1e-6)
            tests.append(dict(id=r['id'],arm=f'current_scale{scale}',**counts(score,vis,normal,trust)))
        old=older.detect_with_details(inp).score;tests.append(dict(id=r['id'],arm='before_hard_negative_same_threshold',**counts(old,vis,normal,trust)))
        _,x,y=max((int(vis[y:y+512,x:x+512].sum()),x,y) for x in [0,256,512] for y in [0,256,512])
        clean=target[y:y+512,x:x+512];material=inp[y:y+512,x:x+512];valid=trust[y:y+512,x:x+512]
        alpha,paint,_=line_layer(dict(line_seed=2026111200+IDS.index(r['id'])));line=apply_layer(clean,alpha,paint)
        linevis=(np.abs(line.astype('int16')-clean.astype('int16')).max(2)>=24)&(alpha>0)&valid
        model,_=_load(str(cfg.resolve()),'cuda');tensor=models.tensor(material,'cuda');assert tensor.dtype==torch.float32 and tensor.shape==(1,3,512,512)
        assert np.allclose(tensor.cpu().numpy()[0].transpose(1,2,0),material.astype('float32')/255,atol=0)
        with torch.inference_mode():direct=model(tensor).sigmoid()[0,0].cpu().numpy()
        wrapped=detector.detect_with_details(material).score;assert np.array_equal(direct,wrapped)
        tensor_checks.append(dict(id=r['id'],rgb_uint8_to_float01_exact=True,direct512_equals_wrapper=True,no_resize_native=True))
        for name,a,label,n in [('historical_lines',line,linevis,(alpha==0)&valid),('material_crop',material,vis[y:y+512,x:x+512],normal[y:y+512,x:x+512])]:
            score=detector.detect_with_details(a).score;tests.append(dict(id=r['id'],arm=name,**counts(score,label,n,valid)))
        dest=OUT/r['id'];dest.mkdir(exist_ok=True);Image.fromarray(clean).save(dest/'clean.png');Image.fromarray(line).save(dest/'line_control.png');Image.fromarray(material).save(dest/'material_crop.png')
        print(r['id'],flush=True)
    write(OUT/'controls.json',tests);write(OUT/'input_checks.json',tensor_checks)
    arms=sorted({r['arm'] for r in tests});write(OUT/'control_summary.json',{a:total([r for r in tests if r['arm']==a]) for a in arms})
    write(OUT/'verification.json',dict(passed=True,threshold_cases=250,control_cases=6,normalization_and_native_wrapper_checks=6,training=False,detector_unchanged=sha(cfg)==protocol['detector_config_sha256']))
    print(json.dumps(read(OUT/'threshold_sweep.json')),flush=True);print(json.dumps(read(OUT/'control_summary.json')),flush=True)
if __name__=='__main__':main()
