"""Post-hoc threshold tradeoff audit; no training or default changes."""
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from photo_revival.training.supervision_lora_trainer import read, write, sha
from scripts.diagnostics.diagnose_detector_materials_20261112_v2 import IDS
from scripts.data.build_mixed_damage_diagnostic import line_layer

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/detector_balance_20261114'
BASE=ROOT/'artifacts/evaluations'
ARMS={'prior':BASE/'material_detector_retention_20261113','current':BASE/'detector_hard_mining_20261113'}
def arr(p, mode='RGB'): return np.asarray(Image.open(p).convert(mode))
def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    rows=[r for r in read(BASE/'all_textures1024_20261112/evaluation_cases.json') if r['group']=='materials']
    ts=np.unique(np.r_[np.linspace(.1,.9,17),np.linspace(.90,.9999,201),[read(p/'summary.json')['calibrated_threshold'] for p in ARMS.values()]])
    write(OUT/'protocol.json',dict(script_sha256=sha(__file__),thresholds=ts.tolist(),scope='Post-hoc exploratory development audit, not new held-out validation; cached 250 material scores per arm plus 12 fresh line detections; no training/default change',arms={k:dict(config=str(v/'detector.json'),sha256=sha(v/'detector.json')) for k,v in ARMS.items()}))
    results={}
    for name,p in ARMS.items():
        protocol=read(p/'protocol.json'); groups={}
        def add(group,score,vis,normal,trust):
            g=groups.setdefault(group,dict(tp=np.zeros(len(ts),np.int64),fp=np.zeros(len(ts),np.int64),selected=np.zeros(len(ts),np.int64),positive=0,normal=0))
            bins=np.searchsorted(ts,score,side='right')
            for key,mask in [('tp',vis),('fp',normal),('selected',trust)]:
                hist=np.bincount(bins[mask],minlength=len(ts)+1)
                g[key]+=np.cumsum(hist[::-1])[::-1][1:]
            g['positive']+=int(vis.sum());g['normal']+=int(normal.sum())
        for i,r in enumerate(rows):
            with np.load(p/r['id']/'score.npz') as z: score=z['score']
            trust=arr(r['trusted_reference'],'L')>0;vis=arr(r['mask'],'L')>0;normal=(arr(r['alpha_support'],'L')==0)&trust
            split='calibration' if r['source'] in protocol['calibration_sources'] else 'assessment'
            add(split+'_'+r['tone'],score,vis,normal,trust)
            if (i+1)%50==0: print(name,i+1,flush=True)
        det=NativeZooScratchDetector(p/'detector.json','cuda')
        for cid in IDS:
            r=next(r for r in rows if r['id']==cid);v=arr(r['mask'],'L')>0
            _,x,y=max((int(v[y:y+512,x:x+512].sum()),x,y) for x in [0,256,512] for y in [0,256,512])
            trust=arr(r['trusted_reference'],'L')[y:y+512,x:x+512]>0
            folder=BASE/'detector_diagnosis_20261112'/cid
            a=arr(folder/'line_control.png');clean=arr(folder/'clean.png');alpha,_,_=line_layer(dict(line_seed=2026111200+IDS.index(cid)))
            vis=(np.abs(a.astype('int16')-clean.astype('int16')).max(2)>=24)&(alpha>0)&trust;normal=(alpha==0)&trust
            score=det.detect_with_details(a).score
            np.savez_compressed(OUT/(name+'_'+cid+'.npz'),score=score)
            add('lines',score,vis,normal,trust)
        for split in ['calibration','assessment']:
            groups[split]={k:groups[split+'_light'][k]+groups[split+'_dark'][k] for k in groups['lines']}
        result=[]
        for i,t in enumerate(ts):
            record={'threshold':float(t)}
            for key,g in groups.items():
                tp=int(g['tp'][i]);fp=int(g['fp'][i]);sel=int(g['selected'][i]);pos=g['positive'];n=g['normal']
                record[key]=dict(recall=tp/max(1,pos),normal_fpr=fp/max(1,n),precision=tp/max(1,sel),tp=tp,positive=pos,normal_fp=fp,normal=n)
            result.append(record)
        # Reproduction checks at the frozen endpoint threshold.
        summary=read(p/'summary.json'); ref=next(r for r in result if r['threshold']==summary['calibrated_threshold'])
        for split in ['calibration','assessment']:
            for key in ['recall','normal_fpr','precision']: assert ref[split][key]==summary['metrics'][split]['new_calibrated'][key]
        for key in ['recall','normal_fpr','precision']: assert ref['lines'][key]==read(p/'line_regression.json')['new_calibrated'][key]
        results[name]=result
    write(OUT/'sweep.json',results)
    mining=read(ARMS['current']/'material_mining.json');schedule=read(ARMS['current']/'schedule.json');logs=read(ARMS['current']/'training.json')['logs']
    stats={}
    for tone in ['light','dark']:
        selected=[m['chosen'] for m in mining if m['tone']==tone]
        norms=[l['gradient'] for s,l in zip(schedule,logs) if s['kind']=='material' and s['row']['tone']==tone]
        stats[tone]=dict(samples=len(selected),positive_pixels=sum(m['positive'] for m in selected),mean_miner_hardness=float(np.mean([m['hardness'] for m in selected])),mean_preclip_gradient_norm=float(np.mean(norms)))
    write(OUT/'sampling_audit.json',stats)
    write(OUT/'verification.json',dict(frozen_endpoint_metrics_reproduced=True,material_score_maps=500,fresh_line_detections=12,training=False,production_changed=False))
    print(json.dumps(stats),flush=True)
if __name__=='__main__': main()
