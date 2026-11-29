"""Fresh fixed hard010 detection audit on 250 material composites, no training."""
from pathlib import Path
import json,time,html
import numpy as np
import torch
from PIL import Image,ImageDraw
from photo_revival.training.supervision_lora_trainer import read,write,sha,verify_protocol
from photo_revival.native_zoo_detection import NativeZooScratchDetector
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/detector_materials_20261112'
PREV=ROOT/'artifacts/evaluations/all_textures1024_20261112'
def arr(path,mode='RGB'):return np.asarray(Image.open(path).convert(mode))
def ratio(a,b):return a/b if b else None
def metrics(c):
    tp,fp,fn,tn=[c[k] for k in ['tp','fp','fn','tn']]
    return dict(visible_recall=ratio(tp,tp+fn),visible_precision_strict=ratio(tp,tp+fp),f1=ratio(2*tp,2*tp+fp+fn),iou=ratio(tp,tp+fp+fn),
      pixel_accuracy=ratio(tp+tn,tp+fp+fn+tn),effective_recall=ratio(c['hit_effective'],c['effective']),
      known_normal_false_positive_rate=ratio(c['hit_normal'],c['normal']),selected_visible_fraction=ratio(tp,c['selected']),
      selected_normal_fraction=ratio(c['hit_normal'],c['selected']),
      visible_vs_known_normal_precision=ratio(tp,tp+c['hit_normal']))
def main():
    OUT.mkdir(exist_ok=True);verify_protocol(PREV/'evaluation_protocol.json');lock=read(ROOT/'configs/research_method_lock.json')
    config=ROOT/lock['detector_config'];assert sha(config)==lock['detector_config_sha256']
    rows=[r for r in read(PREV/'evaluation_cases.json') if r['group']=='materials'];assert len(rows)==250
    protocol=dict(script_sha256=sha(__file__),detector_config_sha256=sha(config),checkpoint_sha256=lock['detector_checkpoint_sha256'],
      case_manifest_sha256=sha(PREV/'evaluation_cases.json'),cases=250,threshold=.1,tile_size=512,stride=384,input_size=1024,
      labels='visible=maxRGB delta>=24 AND alpha>0 AND trust; effective=delta>2 AND alpha>0 AND trust; normal=alpha==0 AND trust',
      strict_metrics='Within trusted reference: faint injected pixels count as negative for visible-target precision; also report faint/normal/uncertain categories separately',
      limitation='Known injected changes, near-clean references, not human real-photo scratch truth; development data; no detector change')
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
    else:write(OUT/'protocol.json',protocol)
    torch.set_num_threads(4);det=NativeZooScratchDetector(config,'cuda');records=[];start=time.monotonic()
    for i,r in enumerate(rows):
        for k in ['input','target','alpha_support','trusted_reference','automatic','effective_damage','full_coverage_condition']:assert sha(r[k])==r['hashes'][k]
        inp=arr(r['input']);target=arr(r['target']);support=arr(r['alpha_support'],'L')>0;trust=arr(r['trusted_reference'],'L')>0
        delta=np.abs(inp.astype('int16')-target.astype('int16')).max(2);visible=(delta>=24)&support&trust;effective=(delta>2)&support&trust;normal=~support&trust
        assert np.array_equal(visible,arr(r['mask'],'L')>0) and np.array_equal(effective,arr(r['effective_damage'],'L')>0)
        dest=OUT/r['id'];dest.mkdir(exist_ok=True);recfile=dest/'record.json'
        if recfile.exists():
            rec=read(recfile);assert rec['protocol_sha256']==sha(OUT/'protocol.json') and sha(dest/'automatic.png')==rec['mask_sha256'];pred=arr(dest/'automatic.png','L')>0
        else:
            result=det.detect_with_details(inp);pred=result.mask>0
            assert not result.metadata['uses_annotations'] and result.metadata['threshold']==.1
            Image.fromarray(result.mask).save(dest/'automatic.png');np.savez_compressed(dest/'score.npz',score=result.score)
            rec=dict(id=r['id'],texture=r['texture'],source=r['source'],tone=r['tone'],metadata=result.metadata,
              mask_sha256=sha(dest/'automatic.png'),score_sha256=sha(dest/'score.npz'),input_sha256=sha(r['input']),protocol_sha256=sha(OUT/'protocol.json'),
              prior_mask_pixel_identical=bool(np.array_equal(pred,arr(r['automatic'],'L')>0)))
        count=dict(tp=int((pred&visible).sum()),fn=int((~pred&visible).sum()),fp=int((pred&trust&~visible).sum()),tn=int((~pred&trust&~visible).sum()),
          hit_effective=int((pred&effective).sum()),effective=int(effective.sum()),hit_normal=int((pred&normal).sum()),normal=int(normal.sum()),
          selected=int(pred.sum()),hit_faint=int((pred&effective&~visible).sum()),hit_subtle=int((pred&support&trust&~effective).sum()),hit_uncertain=int((pred&~trust).sum()))
        assert count['selected']==count['tp']+count['hit_faint']+count['hit_subtle']+count['hit_normal']+count['hit_uncertain']
        with np.load(dest/'score.npz') as z:assert np.array_equal(z['score']>=.1,pred)
        rec.update(counts=count,metrics=metrics(count));write(recfile,rec);records.append(rec)
        write(OUT/'execution.json',dict(status='running',completed=i+1,total=250,seconds=time.monotonic()-start))
        if (i+1)%25==0:print(f'{i+1}/250 {time.monotonic()-start:.0f}s',flush=True)
    totals={k:sum(r['counts'][k] for r in records) for k in records[0]['counts']};micro=metrics(totals)
    median={k:float(np.median([r['metrics'][k] for r in records if r['metrics'][k] is not None])) for k in micro}
    tone={}
    for t in ['light','dark']:
        rr=[r for r in records if r['tone']==t];tone[t]=metrics({k:sum(r['counts'][k] for r in rr) for k in totals})
    summary=dict(micro=micro,median=median,counts=totals,by_tone=tone,materials=250,sources=len({r['source'] for r in rows}),
      zero_visible_hits=sum(r['counts']['tp']==0 for r in records),recall_below_10pct=sum(r['metrics']['visible_recall']<.1 for r in records),
      prior_masks_identical=sum(r['prior_mask_pixel_identical'] for r in records))
    write(OUT/'summary.json',summary);write(OUT/'scorecard.json',records)
    selected={r['id'] for r in sorted(records,key=lambda r:r['metrics']['visible_recall'])[:3]+sorted(records,key=lambda r:r['metrics']['visible_recall'])[-3:]+sorted(records,key=lambda r:r['counts']['hit_normal'])[-3:]}
    cards=[]
    for r,rec in zip(rows,records):
        pred=arr(OUT/r['id']/'automatic.png','L')>0;visible=arr(r['mask'],'L')>0;trust=arr(r['trusted_reference'],'L')>0;normal=(arr(r['alpha_support'],'L')==0)&trust
        paths=[('Input',r['input']),('Known visible',r['mask']),('Detector',str(OUT/r['id']/'automatic.png'))]
        cards.append('<article><h2>'+r['id']+f" · recall {rec['metrics']['visible_recall']:.2%}"+'</h2><div>'+''.join('<figure><img loading="lazy" src="'+Path(path).as_uri()+'"><figcaption>'+label+'</figcaption></figure>' for label,path in paths)+'</div></article>')
        if r['id'] in selected:
            inp=arr(r['input']);overlay=inp.copy();overlay[visible&~pred]=[255,60,60];overlay[visible&pred]=[20,220,80];overlay[pred&normal]=[40,120,255]
            panel=Image.new('RGB',(1536,542),'white');d=ImageDraw.Draw(panel)
            for i,a in enumerate([inp,np.repeat(pred[...,None]*255,3,2).astype('uint8'),overlay]):panel.paste(Image.fromarray(a).resize((512,512)),(512*i,0))
            for i,label in enumerate(['Input','Automatic mask','Red missed / green hit / blue normal false selection']):d.text((512*i+3,520),label,fill='black')
            panel.save(OUT/r['id']/'review.jpg',quality=97)
    write(OUT/'review_cases.json',sorted(selected))
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>检测器250素材核对</title><style>body{font:16px/1.7 sans-serif;margin:24px}article div{display:flex}figure{flex:1;min-width:0}img{width:100%}</style><h1>检测器自动选区核对</h1><p>输入、已知明显破损、实际检测；不是人工实拍标注真值。</p>'+''.join(cards),encoding='utf-8')
    write(OUT/'verification.json',dict(passed=True,fresh_detections=250,all_labels_recomputed=True,all_scores_threshold_verified=True,prior_masks_identical=summary['prior_masks_identical']))
    write(OUT/'execution.json',dict(status='visual_review_pending'));print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
