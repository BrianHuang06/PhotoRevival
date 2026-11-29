"""Independent pixel, selection, training-scope and forward replay audit.

Does not import the new trainer/evaluator. Shares only the existing upstream
model architecture/weight loader and OpenCV/PIL numerical libraries.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
OUT=ROOT/'artifacts/evaluations/native512_finetune_20261019'
METRICS=('full_mse','masked_mse','normal_mse','normal_changed_fraction','mask_coverage','precision','recall','f1','iou')
ARMS=('damage_only','paired_structure')


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def require(ok,message):
    if not ok: raise RuntimeError(message)
def array(path,rgb=False):
    import numpy as np
    from PIL import Image
    with Image.open(ROOT/path) as im:
        require(im.size==(512,512),'Non-native image')
        return np.array(im.convert('RGB' if rgb else 'L'))
def close(actual,expected,path='value'):
    import math
    if isinstance(expected,dict):
        for k,v in expected.items(): close(actual[k],v,path+'.'+k)
    elif isinstance(expected,list):
        require(len(actual)==len(expected),path+' length')
        for i,v in enumerate(expected): close(actual[i],v,path+f'[{i}]')
    elif isinstance(expected,float):
        require(math.isclose(actual,expected,rel_tol=1e-10,abs_tol=1e-10),path+' differs')
    else: require(actual==expected,path+' differs')


def score(clean,damaged,predicted,truth):
    import cv2
    import numpy as np
    result=cv2.inpaint(damaged,predicted.astype(np.uint8)*255,3,cv2.INPAINT_TELEA) if predicted.any() else damaged.copy()
    require(np.array_equal(result[~predicted],damaged[~predicted]),'Outside-mask change')
    errors=result.astype(np.int64)-clean.astype(np.int64)
    squared=errors*errors
    tp=int(np.count_nonzero(predicted&truth));fp=int(np.count_nonzero(predicted&~truth))
    fn=int(np.count_nonzero(~predicted&truth));tn=int(np.count_nonzero(~predicted&~truth))
    expected=dict(full_mse=int(squared.sum())/squared.size,
        masked_mse=int(squared[truth].sum())/(3*int(truth.sum())) if truth.any() else None,
        normal_mse=int(squared[~truth].sum())/(3*int((~truth).sum())),
        normal_changed_fraction=int(np.count_nonzero(np.any(result!=damaged,axis=2)&~truth))/int((~truth).sum()),
        mask_coverage=int(predicted.sum())/predicted.size,tp=tp,fp=fp,fn=fn,tn=tn,
        precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,iou=tp/(tp+fp+fn) if tp+fp+fn else None)
    return expected,result


def mean(rows,key):
    values=[r[key] for r in rows if r[key] is not None]
    return sum(values)/len(values) if values else None
def aggregate(rows):
    sources=[dict(source_id=s,**{k:mean([r for r in rows if r['source_id']==s],k) for k in METRICS}) for s in sorted({r['source_id'] for r in rows})]
    counts={k:sum(r[k] for r in rows) for k in ('tp','fp','fn','tn')}
    tp,fp,fn=counts['tp'],counts['fp'],counts['fn']
    return dict(means={k:mean(sources,k) for k in METRICS},source_metrics=sources,counts=counts,
        pixel_precision=tp/(tp+fp) if tp+fp else None,pixel_recall=tp/(tp+fn) if tp+fn else None,
        pixel_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        empty_masks=sum(r['tp']+r['fp']==0 for r in rows),precision_defined_pairs=sum(r['precision'] is not None for r in rows))
def group(records):
    return {m:dict(damaged=aggregate([r for r in records if r['method']==m and not r['control']]),
        controls=aggregate([r for r in records if r['method']==m and r['control']])) for m in sorted({r['method'] for r in records})}
def gate(c,b,i,w):
    cm,bm,im=(x['damaged']['means'] for x in (c,b,i))
    lookup={r['source_id']:r for r in c['damaged']['source_metrics']}
    wins=sum(lookup[r['source_id']]['full_mse']<r['full_mse'] for r in b['damaged']['source_metrics'])
    clauses=dict(recall_gain_at_least25pct=cm['recall']>=1.25*bm['recall'],
        pixel_precision_no_worse=c['damaged']['pixel_precision']>=b['damaged']['pixel_precision'],
        normal_mse_no_worse=cm['normal_mse']<=bm['normal_mse'],
        clean_control_mse_no_worse=c['controls']['means']['full_mse']<=b['controls']['means']['full_mse'],
        full_mse_below_baseline=cm['full_mse']<bm['full_mse'],full_mse_below_input=cm['full_mse']<im['full_mse'],
        masked_mse_below_baseline=cm['masked_mse']<bm['masked_mse'],source_wins=wins>=w)
    return dict(eligible=all(clauses.values()),clauses=clauses,source_wins_vs_baseline=wins)


def audit(phase):
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from photo_revival.learned_scratch_detection import _load_model
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    p=read(OUT/'protocol.json');selection=read(OUT/'selection.json')
    amendment=read(OUT/'verification_amendment.json')
    require(amendment['verifier_sha256']==digest(Path(__file__)),'Verifier correction changed')
    require(amendment['protocol_sha256']==digest(OUT/'protocol.json'),'Verifier protocol binding')
    require(digest(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip(),'Protocol changed')
    require(digest(OUT/'selection.json')==(OUT/'selection.sha256').read_text().strip(),'Selection changed')
    for path,sha in {**p['dependencies'],**p['train_input_sha256'],**p['eval_input_sha256']}.items():
        require(digest(ROOT/path)==sha,'Changed input/dependency '+path)
    require(selection['protocol_sha256']==digest(OUT/'protocol.json'),'Selection protocol binding')
    sources={r['source_id'] for r in p['train']};evalrows=p['dev']+p['confirmation']
    require(len(sources)==571 and len(p['train'])==1713,'Train scope')
    require(not sources&{r['source_id'] for r in evalrows},'Training/evaluation source overlap')
    require(not {r['content_group'] for r in p['train']}&{r['content_group'] for r in evalrows},'Content-group overlap')
    evalhash={r['clean_decoded_sha256'] for r in evalrows};seen=set()
    for r in p['train']:
        clean=array(r['clean_path'],True);damage=array(r['degraded_path'],True);truth=array(r['mask_path'])>0
        require(np.array_equal(clean[~truth],damage[~truth]),'Training target support mismatch')
        if r['source_id'] not in seen:
            seen.add(r['source_id'])
            require(hashlib.sha256(clean.tobytes()).hexdigest() not in evalhash,'Exact train/eval content overlap')
            with Image.open(ROOT/r['clean_path']) as im: gray=np.array(im.convert('L'))
            structure=cv2.dilate(cv2.Canny(gray,50,150),np.ones((3,3),np.uint8))>0
            entry=p['structure_masks'][r['source_id']]
            require(digest(ROOT/entry['path'])==entry['sha256'],'Structure asset changed')
            require(np.array_equal(structure,array(entry['path'])>0),'Structure mask differs')
    rowmap={r['record_id']:r for r in p['train']}
    base,provenance=_load_model();training={};models={}
    for arm in ARMS:
        ck=torch.load(OUT/arm/'final.pt',map_location='cpu',weights_only=True)
        runtime=read(OUT/arm/'runtime.json');logs=read(OUT/arm/'training_log.json')
        require(runtime['checkpoint_sha256']==digest(OUT/arm/'final.pt')==selection['checkpoint_sha256'][arm],'Checkpoint binding')
        require(runtime['training_log_sha256']==digest(OUT/arm/'training_log.json'),'Log binding')
        require(ck['base_sha256']==provenance['weights_sha256'] and ck['protocol_sha256']==digest(OUT/'protocol.json'),'Checkpoint provenance')
        require(ck['steps']==900 and ck['native_size']==512 and ck['arm']==arm,'Checkpoint configuration')
        require(len(logs)==900==len(p['schedule']),'Training schedule length')
        for log,job in zip(logs,p['schedule']):
            require(log['step']==job['step'] and log['id']==job['record_id'],'Training schedule replay')
            require(log['source_id']==rowmap[job['record_id']]['source_id'],'Source binding')
            require(all(np.isfinite(log[k]) for k in ('positive_loss','negative_loss','grad_norm')),'Nonfinite training')
            # Reproduce the logged GPU float32 arithmetic, not a float64 expression.
            negative=np.float32(.25)*(np.float32(.75)*np.float32(log['clean_weighted_bce'])+np.float32(.25)*np.float32(log['structure_hard_bce']))
            close(log['negative_loss'],float(negative))
            require(log['negative_loss']>0 if arm=='paired_structure' else log['negative_loss']==0,'Negative loss not used as specified')
        params=dict(base.named_parameters());names=set(runtime['trainable_names'])
        require(set(ck['trainable_state'])==names,'Trainable names')
        require(all(n.startswith(('up_path.2.','up_path.3.','last.')) for n in names),'Trainable prefix')
        bn_names=set()
        for name,module in base.named_modules():
            if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):
                bn_names.update(name+'.'+n for n,_ in module.named_parameters())
        require(not names&bn_names,'Batch norm trained')
        h=hashlib.sha256()
        for name,value in base.state_dict().items():
            if name not in names: h.update(name.encode());h.update(value.numpy().tobytes())
        require(h.hexdigest()==runtime['frozen_state_before']==runtime['frozen_state_after'],'Frozen state differs')
        delta=sum(float((ck['trainable_state'][n]-params[n].detach()).square().sum()) for n in names)**.5
        close(runtime['parameter_delta_l2'],delta)
        model=copy.deepcopy(base)
        with torch.no_grad():
            for name,value in ck['trainable_state'].items(): dict(model.named_parameters())[name].copy_(value)
        models[arm]=model.eval().requires_grad_(False)
        training[arm]=dict(steps=900,negative_updates=sum(l['negative_loss']>0 for l in logs),frozen_state_unchanged=True)
    assets=read(OUT/phase/'assets.json')
    for path,sha in assets.items(): require(digest(ROOT/path)==sha,'Changed output '+path)
    records=read(OUT/phase/'records.json')
    rows=p['dev' if phase=='development' else 'confirmation']
    lookup={r['id']:r for r in rows};lookup.update({r['source_id']+'_control':r for r in rows})
    expected_count=(36+12)*22 if phase=='development' else (162+54)*4
    require(len(records)==expected_count and len({(r['id'],r['method']) for r in records})==expected_count,'Incomplete matrix')
    predlookup={(r['id'],r['method']):r for r in read(OUT/'confirmation/prediction_records.json')} if phase=='confirmation' else {}
    replays=[];replayed=set();fixed_sources=sorted({r['source_id'] for r in rows})[:3]
    for index,r in enumerate(records,1):
        row=lookup[r['id']]
        clean=array(row['clean_path'],True);damaged=clean if r['control'] else array(row['degraded_path'],True)
        truth=np.zeros((512,512),bool) if r['control'] else array(row['mask_path'])>0
        prob=None if r['method']=='input' else np.load(ROOT/r['response_path'],allow_pickle=False)
        predicted=np.zeros_like(truth) if prob is None else prob>=r['threshold']
        metrics,result=score(clean,damaged,predicted,truth);close(r,metrics,f'record{index}')
        if phase=='confirmation' and r['method']!='input':
            expected_threshold=.6 if r['method']=='baseline' else selection['arms'][r['method']]['threshold']
            require(r['threshold']==expected_threshold,'Confirmation threshold differs from frozen selection')
            pred=predlookup[(r['id'],r['method'])]
            require(np.array_equal(array(pred['mask_path'])>0,predicted),'Saved mask mismatch')
            require(np.array_equal(array(pred['telea_path'],True),result),'Saved repair mismatch')
        arm=next((a for a in ARMS if r['method'].startswith(a)),None)
        key=(r['id'],arm)
        if arm and row['source_id'] in fixed_sources and key not in replayed:
            gray=np.array(Image.fromarray(damaged).convert('L'))
            x=torch.from_numpy(gray.copy()).float()[None,None]/127.5-1
            with torch.inference_mode(): replay=torch.sigmoid(models[arm](x))[0,0].numpy()
            require(np.array_equal(replay,prob),'Independent forward differs')
            replayed.add(key);replays.append(dict(id=r['id'],arm=arm))
        if index%200==0: print(json.dumps(dict(phase=phase,verified=index,total=len(records))),flush=True)
    aggregated=group(records)
    if phase=='development':
        require(selection['records_sha256']==digest(OUT/phase/'records.json') and selection['assets_sha256']==digest(OUT/phase/'assets.json'),'Development binding')
        close(selection['baseline'],aggregated['baseline']);close(selection['input'],aggregated['input'])
        for name,item in selection['candidates'].items():
            close(item,aggregated[name]);close(item,gate(aggregated[name],aggregated['baseline'],aggregated['input'],8))
        chosen={}
        for arm in ARMS:
            allnames=[k for k,v in selection['candidates'].items() if v['arm']==arm]
            eligible=[k for k in allnames if selection['candidates'][k]['eligible']]
            if eligible:
                best=min(eligible,key=lambda k:(-aggregated[k]['damaged']['means']['recall'],aggregated[k]['damaged']['means']['full_mse'],-selection['candidates'][k]['threshold']))
            else:
                best=min(allnames,key=lambda k:(-aggregated[k]['damaged']['means']['f1'],aggregated[k]['damaged']['means']['full_mse'],-selection['candidates'][k]['threshold']))
            require(selection['arms'][arm]['candidate']==best and selection['arms'][arm]['eligible']==bool(eligible),'Wrong selected candidate')
            chosen[arm]=best
        require(selection['selected']==(chosen['paired_structure'] if selection['arms']['paired_structure']['eligible'] else None),'Wrong primary selection')
    else:
        summary=read(OUT/'summary.json')
        require(summary['selection_sha256']==digest(OUT/'selection.json') and summary['records_sha256']==digest(OUT/phase/'records.json'),'Confirmation binding')
        close(summary['groups'],aggregated)
        close(summary['gate'],gate(aggregated['paired_structure'],aggregated['baseline'],aggregated['input'],36))
        for level in ('light','medium','heavy'): close(summary['by_level'][level],group([r for r in records if r['level'] in (level,'control')]))
        b=np.array([r['full_mse'] for r in aggregated['baseline']['damaged']['source_metrics']])
        c=np.array([r['full_mse'] for r in aggregated['paired_structure']['damaged']['source_metrics']])
        draws=np.random.default_rng(p['seed']).integers(0,54,size=(10000,54))
        close(summary['full_mse_reduction_vs_baseline_percent'],100*(1-c.mean()/b.mean()))
        close(summary['source_bootstrap95_gain_percent'],np.quantile(100*(1-c[draws].mean(1)/b[draws].mean(1)),[.025,.975]).tolist())
        lookup={(r['id'],r['method']):r for r in records};failures=[]
        for row in rows:
            c=lookup[(row['id'],'paired_structure')]
            for other in ('baseline','input','damage_only'):
                b=lookup[(row['id'],other)]
                if c['full_mse']>b['full_mse'] or c['masked_mse']>b['masked_mse']:
                    failures.append(dict(id=row['id'],source_id=row['source_id'],level=row['level'],baseline=other,
                        full_mse_delta=c['full_mse']-b['full_mse'],masked_mse_delta=c['masked_mse']-b['masked_mse']))
        close(summary['failures'],failures)
    output=dict(status='passed',phase=phase,protocol_sha256=digest(OUT/'protocol.json'),selection_sha256=digest(OUT/'selection.json'),
        records_sha256=digest(OUT/phase/'records.json'),checked_records=len(records),independent_forward_replays=replays,
        training=training,all_structure_masks_recomputed=571,source_isolation_verified=True,
        verifier_path=str(Path(__file__).relative_to(ROOT)),verifier_sha256=digest(Path(__file__)),
        verification_amendment_sha256=digest(OUT/'verification_amendment.json'))
    if phase=='confirmation': output['summary_sha256']=digest(OUT/'summary.json')
    (OUT/phase/'verification.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='passed',phase=phase,records=len(records),forward_replays=len(replays))),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=('development','confirmation'))
    audit(parser.parse_args().phase)
