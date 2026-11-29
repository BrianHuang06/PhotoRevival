"""Independent arithmetic, selection, reconstruction and detector-path audits.

No evaluator import. The detector replay reuses the third-party network and base
loader but independently applies decoder patches and prepares input tensors.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.verify_telea_residual_a_confirmation import read,sha,local,picture,require,close
OUT=ROOT/'artifacts/evaluations/scratch_detector_development_20261019'
KEYS=('full_mse','masked_mse','normal_mse','normal_changed_fraction','mask_coverage','precision','recall','f1','iou')


def same(x,y,label):
    if isinstance(y,dict):
        require(x.keys()==y.keys(),label+' keys')
        for k,v in y.items(): same(x[k],v,label+'.'+k)
    elif isinstance(y,list):
        require(len(x)==len(y),label+' length')
        for i,v in enumerate(y): same(x[i],v,label+str(i))
    elif isinstance(y,(float,int)) and not isinstance(y,bool): close(x,y,label)
    else: require(x==y,label)


def mean(rows,key):
    values=[r[key] for r in rows if r[key] is not None]
    return math.fsum(values)/len(values) if values else None


def aggregate(rows):
    sources=sorted({r['source_id'] for r in rows})
    per=[dict(source_id=s,**{k:mean([r for r in rows if r['source_id']==s],k) for k in KEYS}) for s in sources]
    counts={k:sum(r[k] for r in rows) for k in ('tp','fp','fn','tn')}
    tp,fp,fn=(counts[k] for k in ('tp','fp','fn'))
    return dict(means={k:mean(per,k) for k in KEYS},source_metrics=per,counts=counts,
        pixel_precision=tp/(tp+fp) if tp+fp else None,pixel_recall=tp/(tp+fn) if tp+fn else None,
        pixel_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        empty_masks=sum(r['tp']+r['fp']==0 for r in rows),precision_defined_pairs=sum(r['precision'] is not None for r in rows))


def score(clean,degraded,result,truth,predicted):
    import numpy as np
    diff=result.astype(np.int64)-clean.astype(np.int64)
    square=diff*diff
    tp=int(np.count_nonzero(predicted[truth]));fp=int(np.count_nonzero(predicted[~truth]))
    fn=int(truth.sum())-tp;tn=int((~truth).sum())-fp
    changed=np.any(result!=degraded,axis=2)
    require(not changed[~predicted].any(),'Writeback outside prediction')
    return dict(full_mse=int(square.sum())/square.size,
        masked_mse=int(square[truth].sum())/(3*int(truth.sum())) if truth.any() else None,
        normal_mse=int(square[~truth].sum())/(3*int((~truth).sum())),
        normal_changed_fraction=int(changed[~truth].sum())/int((~truth).sum()),
        mask_coverage=int(predicted.sum())/predicted.size,tp=tp,fp=fp,fn=fn,tn=tn,
        precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,iou=tp/(tp+fp+fn) if tp+fp+fn else None)


def check():
    p=read(OUT/'protocol.json')
    require(sha(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip(),'Protocol changed')
    for path,digest in {**p['files_sha256'],**p['input_files_sha256'],**p['training_clean_sha256']}.items():
        require(sha(local(path))==digest,'Frozen dependency changed: '+path)
    return p


def models(p):
    import torch
    from photo_revival.learned_scratch_detection import _load_model
    base,provenance=_load_model()
    require(provenance['weights_sha256']==p['detector_base']['sha256'],'Base weight mismatch')
    result={}
    for name,config in p['presets'].items():
        model=copy.deepcopy(base)
        if config['checkpoint']:
            ck=torch.load(local(config['checkpoint']),map_location='cpu',weights_only=True)
            require(ck['base_sha256']==provenance['weights_sha256'],'Tuned base mismatch')
            full=model.state_dict()
            for key,value in ck['trainable_state'].items():
                require(key in full,'Unexpected tensor')
                full[key]=value
            model.load_state_dict(full,strict=True)
        result[name]=model.eval().requires_grad_(False)
    return result


def response(model,rgb,config):
    import torch
    from torch.nn import functional as F
    import numpy as np
    import cv2
    from PIL import Image
    g=np.array(Image.fromarray(rgb).convert('L'))
    scales=[]
    for side in config['sizes']:
        ps=[]
        for inverse in config['polarities']:
            x=torch.tensor(255-g if inverse else g,dtype=torch.float32)[None,None]
            x=x.div(127.5).sub(1)
            x=F.interpolate(x,(side,side),mode='bilinear',align_corners=False)
            with torch.inference_mode(): y=torch.sigmoid(model(x))[0,0].numpy()
            ps.append(cv2.resize(y,(512,512),interpolation=cv2.INTER_LINEAR))
        scales.append(np.max(np.stack(ps),axis=0))
    return np.mean(np.stack(scales),axis=0,dtype=np.float32)


def regenerate(rgb,predicted):
    import cv2
    import numpy as np
    return cv2.inpaint(rgb,predicted.astype(np.uint8)*255,3,cv2.INPAINT_TELEA) if predicted.any() else rgb.copy()


def dev(p):
    import numpy as np
    manifest=read(OUT/'development/response_manifest.json')
    for path,digest in manifest.items(): require(sha(local(path))==digest,'Response changed')
    selection=read(OUT/'selection.json')
    require(sha(OUT/'selection.json')==(OUT/'selection.sha256').read_text().strip(),'Selection changed')
    require(selection['protocol_sha256']==sha(OUT/'protocol.json'),'Selection protocol')
    require(selection['development_records_sha256']==sha(OUT/'development/records.json'),'Dev records binding')
    rows={r['id']:r for r in p['dev']}
    rows.update({r['source_id']+'_control':r for r in p['dev']})
    records=read(OUT/'development/records.json')
    require(len(records)==1536,'Dev result matrix')
    cache={};verified=[]
    for i,r in enumerate(records,1):
        row=rows[r['id']]
        if r['id'] not in cache:
            c=picture(local(row['clean_path']))
            d=c if r['control'] else picture(local(row['degraded_path']))
            t=np.zeros((512,512),bool) if r['control'] else picture(local(row['mask_path']),True)>0
            cache[r['id']]=(c,d,t)
        c,d,t=cache[r['id']]
        predicted=np.load(local(r['response_path']),allow_pickle=False)>=r['threshold']
        m=score(c,d,regenerate(d,predicted),t,predicted)
        same({k:r[k] for k in m},m,'Development pixels')
        verified.append(dict(r,**m))
        if i%256==0: print(json.dumps(dict(phase='verify_development',records=i,total=1536)),flush=True)
    inputs=[]
    for row in p['dev']:
        c,d,t=cache[row['id']]
        inputs.append(dict(id=row['id'],source_id=row['source_id'],level=row['level'],**score(c,d,d,t,np.zeros_like(t))))
    same(read(OUT/'development/input_records.json'),inputs,'Input records')
    same(selection['input'],aggregate(inputs),'Input aggregation')
    candidates={}
    for preset in p['presets']:
        for threshold in p['thresholds']:
            name=f'{preset}_t{threshold:.2f}'
            rs=[r for r in verified if r['candidate']==name]
            d=aggregate([r for r in rs if not r['control']]);c=aggregate([r for r in rs if r['control']])
            candidates[name]=dict(preset=preset,threshold=threshold,damaged=d,controls=c,selection_score=.5*(d['means']['full_mse']+c['means']['full_mse']))
    b=candidates['production256_t0.40'];inp=aggregate(inputs)
    for name,item in candidates.items():
        m,bm=item['damaged']['means'],b['damaged']['means']
        sl={r['source_id']:r for r in item['damaged']['source_metrics']}
        wb=sum(sl[r['source_id']]['full_mse']<r['full_mse'] for r in b['damaged']['source_metrics'])
        wi=sum(sl[r['source_id']]['full_mse']<r['full_mse'] for r in inp['source_metrics'])
        clauses=dict(full_mse_gain5pct=m['full_mse']<=.95*min(inp['means']['full_mse'],bm['full_mse']),
            damaged_mse_lower=m['masked_mse']<bm['masked_mse'],normal_mse_no_worse=m['normal_mse']<=bm['normal_mse'],
            clean_control_mse_no_worse=item['controls']['means']['full_mse']<=b['controls']['means']['full_mse'],
            recall_no_lower=m['recall']>=bm['recall'],source_wins_vs_production_at_least8=wb>=8,source_wins_vs_input_at_least8=wi>=8)
        item.update(clauses=clauses,eligible=all(clauses.values()),source_wins_vs_production=wb,source_wins_vs_input=wi)
    same(selection['candidates'],candidates,'Candidate aggregates and gates')
    eligible=[(k,v) for k,v in candidates.items() if v['eligible']]
    chosen=sorted(eligible,key=lambda kv:(kv[1]['selection_score'],-kv[1]['threshold'],kv[1]['preset']))[0][0] if eligible else None
    require(chosen==selection['selected'],'Selected candidate differs')
    ms=models(p); replays=[]
    chosen_sources=sorted({r['source_id'] for r in p['dev']})[:2]
    for preset in p['presets']:
        for row in p['dev']:
            if row['source_id'] not in chosen_sources or row['level']!='medium': continue
            for control in (False,True):
                sid=row['source_id']+'_control' if control else row['id']
                rgb=picture(local(row['clean_path'] if control else row['degraded_path']))
                path=OUT/'development/responses'/preset/(sid+'.npy')
                require(np.array_equal(response(ms[preset],rgb,p['presets'][preset]),np.load(path,allow_pickle=False)),'Independent dev response replay')
                replays.append([sid,preset])
    check()
    return dict(status='passed',phase='development',selected=chosen,records_recomputed=1536,response_replays=replays,
        protocol_sha256=sha(OUT/'protocol.json'),selection_sha256=sha(OUT/'selection.json'),
        records_sha256=sha(OUT/'development/records.json'),all_development_gates_and_selection_verified=True,
        sealed_test_images_read=0,confirmation_predictions_read=0)


def confirm(p):
    import numpy as np
    selection=read(OUT/'selection.json');config=selection['selected_config']
    require(read(OUT/'development/verification.json')['selection_sha256']==sha(OUT/'selection.json'),'Dev audit binding')
    manifest=read(OUT/'confirmation/assets.json')
    for path,digest in manifest.items(): require(sha(local(path))==digest,'Confirmation asset changed')
    predictions=read(OUT/'confirmation/prediction_records.json')
    rows={r['id']:r for r in p['confirmation']}
    rows.update({r['source_id']+'_control':r for r in p['confirmation']})
    saved={(r['id'],r['method']):r for r in read(OUT/'confirmation/records.json')}
    require(len(saved)==648 and len(predictions)==216,'Confirmation matrix')
    verified=[];replays=[];ms=models(p)
    for i,r in enumerate(predictions,1):
        row=rows[r['id']]
        c=picture(local(row['clean_path']));d=c if r['control'] else picture(local(row['degraded_path']))
        t=np.zeros((512,512),bool) if r['control'] else picture(local(row['mask_path']),True)>0
        response_path=local(r['response_path']);resp=np.load(response_path,allow_pickle=False)
        require(np.array_equal(resp>=config['threshold'],picture(local(r['outputs']['selected_mask']),True)>0),'Selected threshold')
        if r['source_id'] in p['visual_sources']:
            require(np.array_equal(response(ms[config['preset']],d,p['presets'][config['preset']]),resp),'Selected response replay')
            replays.append([r['id'],config['preset']])
        if r['control']:
            bp=np.load(local(r['production_response_path']),allow_pickle=False)
            require(np.array_equal(bp>=.4,picture(local(r['outputs']['production_mask']),True)>0),'Control baseline threshold')
            if r['source_id'] in p['visual_sources']:
                require(np.array_equal(response(ms['production256'],d,p['presets']['production256']),bp),'Production control response replay')
                replays.append([r['id'],'production256'])
        for method in ('input','production','selected'):
            mask=np.zeros_like(t) if method=='input' else picture(local(r['outputs'][method+'_mask']),True)>0
            result=d if method=='input' else picture(local(r['outputs'][method+'_telea']))
            require(np.array_equal(result,regenerate(d,mask)),'Telea regeneration')
            m=score(c,d,result,t,mask)
            record=dict(id=r['id'],source_id=r['source_id'],level=r['level'],control=r['control'],method=method,**m)
            same(saved[(r['id'],method)],record,'Confirmation pixels')
            verified.append(record)
        if i%36==0: print(json.dumps(dict(phase='verify_confirmation',images=i,total=216)),flush=True)
    s=read(OUT/'summary.json')
    groups={m:dict(damaged=aggregate([r for r in verified if r['method']==m and not r['control']]),
        controls=aggregate([r for r in verified if r['method']==m and r['control']])) for m in ('input','production','selected')}
    same(s['groups'],groups,'Confirmation aggregation')
    levels={level:{m:aggregate([r for r in verified if r['method']==m and r['level']==level]) for m in groups} for level in ('light','medium','heavy')}
    same(s['by_level'],levels,'Level aggregation')
    a,b,inp=(groups[m]['damaged']['means'] for m in ('selected','production','input'))
    ar=groups['selected']['damaged']['source_metrics'];br=groups['production']['damaged']['source_metrics'];ir=groups['input']['damaged']['source_metrics']
    wb=sum(x['full_mse']<y['full_mse'] for x,y in zip(ar,br));wi=sum(x['full_mse']<y['full_mse'] for x,y in zip(ar,ir))
    require(s['source_full_mse_wins_vs_production']==wb and s['source_full_mse_wins_vs_input']==wi,'Source win counts')
    clauses=dict(full_mse_reduction_vs_production_at_least5pct=a['full_mse']<=b['full_mse']*.95,
        full_mse_below_input=a['full_mse']<inp['full_mse'],masked_mse_below_production=a['masked_mse']<b['masked_mse'],
        normal_mse_no_worse_than_production=a['normal_mse']<=b['normal_mse'],
        clean_control_mse_no_worse_than_production=groups['selected']['controls']['means']['full_mse']<=groups['production']['controls']['means']['full_mse'],
        recall_higher_than_production=a['recall']>b['recall'],source_wins_at_least36=wb>=36)
    same(s['gate'],dict(status='passed' if all(clauses.values()) else 'not_passed',clauses=clauses),'Confirmation gate')
    av=np.array([r['full_mse'] for r in ar]);bv=np.array([r['full_mse'] for r in br])
    draws=np.random.default_rng(20261019).integers(0,54,size=(10000,54))
    same(s['full_mse_reduction_vs_production_bootstrap95'],np.percentile(100*(1-av[draws].mean(1)/bv[draws].mean(1)),[2.5,97.5]).tolist(),'Source bootstrap')
    close(s['full_mse_reduction_vs_production_percent'],100*(1-a['full_mse']/b['full_mse']),'Gain vs production')
    close(s['full_mse_reduction_vs_input_percent'],100*(1-a['full_mse']/inp['full_mse']),'Gain vs input')
    lookup={(r['id'],r['method']):r for r in verified};failures=[]
    for row in p['confirmation']:
        x=lookup[(row['id'],'selected')]
        for method in ('production','input'):
            y=lookup[(row['id'],method)]
            if x['full_mse']>y['full_mse'] or x['masked_mse']>y['masked_mse']:
                failures.append(dict(id=row['id'],source_id=row['source_id'],level=row['level'],baseline=method,
                    full_mse_delta=x['full_mse']-y['full_mse'],masked_mse_delta=x['masked_mse']-y['masked_mse']))
    same(s['failures'],failures,'Failure disclosure')
    check()
    return dict(status='passed',phase='confirmation',protocol_sha256=sha(OUT/'protocol.json'),selection_sha256=sha(OUT/'selection.json'),
        summary_sha256=sha(OUT/'summary.json'),records_sha256=sha(OUT/'confirmation/records.json'),
        scored_records=648,Telea_regenerations=432,response_replays=replays,all_aggregates_bootstraps_gates_failures_verified=True,
        unchanged_frozen_inputs_weights_and_old_results=True,sealed_test_images_read=0,
        limitations='Detector replays reuse frozen architecture/base loader, independently apply decoder state and preprocessing. Original54 production outputs bound to prior audit; no independent reimplementation of neural architecture.')


if __name__=='__main__':
    import torch
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('dev','confirm'));phase=parser.parse_args().phase
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    result=(dev if phase=='dev' else confirm)(check())
    path=OUT/('development' if phase=='dev' else 'confirmation')/'verification.json'
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False),flush=True)
