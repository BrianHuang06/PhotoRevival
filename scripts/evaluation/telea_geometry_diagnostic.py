"""CPU-only scale x generation-mask ablation; fixed writeback masks unchanged.

Motivation: visible seam/blur remains even with injected truth in the shared
SDXL-style expanded conditioning mask. Test algorithm geometry, not more models.
"""
from __future__ import annotations
import json
from pathlib import Path
import statistics
import time
import cv2
import numpy as np
from PIL import Image,ImageDraw
import oracle_repair_diagnostic as exp

OUT=exp.OUT/'telea_geometry'
VARIANTS={'1024_expanded':(1024,True),'512_expanded':(512,True),
          '1024_tight':(1024,False),'512_tight':(512,False)}


def infer(s,branch,variant):
    scale,expanded=VARIANTS[variant]
    crop=exp.rgb(s['crop_input_path'])
    wb=exp.mask(s['masks'][branch]['writeback_path'])
    if expanded:
        with Image.open(s['masks'][branch]['generation_path']) as im:
            generation=im.convert('L').resize((scale,scale),Image.Resampling.NEAREST)
    else:
        generation=Image.fromarray(wb.astype(np.uint8)*255).resize((scale,scale),Image.Resampling.NEAREST)
    work=exp.rgb(s['working_input_path']) if scale==1024 else crop
    repaired=Image.fromarray(cv2.inpaint(np.asarray(work),np.asarray(generation),3*scale/512,cv2.INPAINT_TELEA))
    projected=repaired.resize(crop.size,Image.Resampling.LANCZOS) if scale==1024 else repaired
    return Image.composite(projected,crop,Image.fromarray(wb.astype(np.uint8)*255))


def main():
    assert exp.read(exp.OUT/'status.json')['status']=='complete','Finish the primary matrix before interpreting geometry'
    assert not (OUT/'protocol.json').exists(),'Frozen run already exists; do not repeat'
    p,prior=exp.verify()
    OUT.mkdir(exist_ok=True)
    protocol=dict(question='Does resolution or SDXL-style generation-mask expansion hurt Telea?',
        variants={k:dict(scale=v[0],expand_generation_mask=v[1],radius_native_pixels=3) for k,v in VARIANTS.items()},
        sample_ids=[s['sample_id'] for s in p['samples']],masks=['auto','oracle'],planned_synthetic_cells=64,
        reuse_baseline_cells=16,new_cpu_cells=48,manual_masks=False,downloads=False,
        parent_protocol_sha256=exp.sha(exp.OUT/'protocol.json'),parent_records_sha256=exp.sha(exp.OUT/'records.json'),
        script_sha256=exp.sha(__file__),
        selection='Only automatic masks select a provisional geometry; oracle rows diagnose. Need >=6/8 source all-window wins and >=10% median source reduction versus 1024_expanded; pooled damage and normal MSE must not worsen in either degradation group. Tie-break higher median reduction then fixed variant order. No production default change.',
        transfer='If one candidate passes, apply selected geometry plus original geometry to all four prior real inputs using the same frozen automatic masks; compare stored two-seed SDXL crops. Qualitative only, no real accuracy claims.',
        limitations='Post-primary development ablation on same 8 sources, no blind test; narrow parameter choices predeclared before CPU results. Existing real sources also previously viewed.')
    exp.write(OUT/'protocol.json',protocol)
    (OUT/'protocol.sha256').write_text(exp.sha(OUT/'protocol.json'),encoding='ascii')
    cv2.setNumThreads(4)
    rows=[]
    for s in p['samples']:
        for branch in ('auto','oracle'):
            for variant in VARIANTS:
                started=time.monotonic()
                if variant=='1024_expanded':
                    r,=[r for r in prior if r['sample_id']==s['sample_id'] and r['method']=='telea' and r['mask']==branch]
                    roi=exp.rgb(r['roi_path'])
                    np.testing.assert_array_equal(np.asarray(infer(s,branch,variant)),np.asarray(roi))
                    path=Path(r['roi_path'])
                else:
                    roi=infer(s,branch,variant)
                    path=OUT/'predictions'/s['sample_id']/f'{branch}_{variant}.png'
                    path.parent.mkdir(parents=True,exist_ok=True)
                    assert not path.exists()
                    roi.save(path)
                rows.append(dict(sample_id=s['sample_id'],kind=s['kind'],mask=branch,variant=variant,
                    reused=variant=='1024_expanded',roi_path=str(path),roi_sha256=exp.sha(path),
                    scores=exp.evaluate(roi,s,branch),elapsed_seconds=time.monotonic()-started))
    exp.write(OUT/'records.json',rows)
    lookup={(r['sample_id'],r['mask'],r['variant']):r for r in rows}
    decisions={}
    for variant in list(VARIANTS)[1:]:
        rr=[]
        for s in p['samples']:
            before=lookup[s['sample_id'],'auto','1024_expanded']['scores']['all']['mse']
            after=lookup[s['sample_id'],'auto',variant]['scores']['all']['mse']
            rr.append((before-after)/before)
        pooled={}
        passed=True
        for group in ('synthetic','texture'):
            ids=[s['sample_id'] for s in p['samples'] if s['kind']==group]
            pooled[group]={}
            for area in ('damage','normal','all'):
                values={}
                for v in ('1024_expanded',variant):
                    metrics=[lookup[sid,'auto',v]['scores'][area] for sid in ids]
                    values[v]=sum(m['mse']*m['pixels'] for m in metrics)/sum(m['pixels'] for m in metrics)
                pooled[group][area]=values
                if area in ('damage','normal') and values[variant]>values['1024_expanded']+1e-9:
                    passed=False
        wins=sum(x>1e-8 for x in rr)
        median=statistics.median(rr)
        decisions[variant]=dict(source_wins=wins,median_source_relative_reduction=median,
            passes=wins>=6 and median>=.10 and passed,pooled=pooled,relative_reductions=rr)
    eligible=[v for v in decisions if decisions[v]['passes']]
    selected=max(eligible,key=lambda v:decisions[v]['median_source_relative_reduction']) if eligible else None
    exp.write(OUT/'selection.json',dict(selected=selected,decisions=decisions,production_default_changed=False))
    real=[]
    if selected:
        parent=exp.read(exp.REF/'protocol.json')
        oldrows=exp.read(exp.REF/'records.json')
        for old in parent['samples']:
            if old['kind']!='real':
                continue
            s=dict(old,masks={'auto':old['masks']['context_safe']})
            crop=exp.rgb(s['crop_input_path'])
            paths={}
            for variant in ('1024_expanded',selected):
                roi=infer(s,'auto',variant)
                wb=exp.mask(s['masks']['auto']['writeback_path'])
                assert not np.any(np.any(np.asarray(roi)!=np.asarray(crop),axis=2)&~wb)
                f=OUT/'real'/f'{s["sample_id"]}_{variant}.png'
                f.parent.mkdir(exist_ok=True)
                roi.save(f)
                paths[variant]=str(f)
            for seed in exp.SEEDS:
                sd,=[r for r in oldrows if r['sample_id']==s['sample_id'] and r['mode']=='context_safe' and r['seed']==seed]
                assert exp.sha(sd['roi_path'])==sd['roi_sha256']
                files=[s['crop_input_path'],sd['roi_path'],paths['1024_expanded'],paths[selected]]
                labels=['Damaged input',f'Auto SDXL seed {seed}','Auto Telea 1024 expanded',f'Auto Telea {selected}']
                canvas=Image.new('RGB',(1040,1110),'#f3f1ed')
                draw=ImageDraw.Draw(canvas)
                for i,(path,label) in enumerate(zip(files,labels)):
                    x=(i%2)*520;y=(i//2)*550
                    canvas.paste(exp.rgb(path),(x+4,y+28))
                    draw.text((x+8,y+8),label,fill='black')
                canvas.save(OUT/'real'/f'{s["sample_id"]}_seed{seed}_comparison.jpg',quality=95)
            real.append(dict(sample_id=s['sample_id'],input=s['crop_input_path'],results=paths,
                evaluation='qualitative only; no real pixel truth',mask_path=s['masks']['auto']['writeback_path']))
    exp.write(OUT/'real_transfer.json',real)
    # Re-read serialized outputs and recompute scores, rather than trust bookkeeping.
    samples={s['sample_id']:s for s in p['samples']}
    for r in exp.read(OUT/'records.json'):
        assert exp.sha(r['roi_path'])==r['roi_sha256']
        assert exp.evaluate(exp.rgb(r['roi_path']),samples[r['sample_id']],r['mask'])==r['scores']
    exp.write(OUT/'audit.json',dict(status='passed',synthetic_results=64,reused_baseline=16,new_cpu_results=48,
        matched_geometry_reconstructed=True,metrics_recomputed=True,real_transfer_sources=len(real),
        protocol_sha256=exp.sha(OUT/'protocol.json'),new_gpu_calls=0))
    exp.write(OUT/'status.json',dict(status='complete',completed=64,total=64,real_sources=len(real)))
    print(json.dumps(dict(selected=selected,decisions=decisions,real_sources=len(real)),indent=2),flush=True)


if __name__=='__main__':
    main()
