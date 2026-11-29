"""Reconstruct every training input; independently audit saved binary-mask metrics."""
from pathlib import Path
import hashlib
import json
import math
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import pilot_spot_detection_smallfit as exp
from scripts.training import compare_detector_zoo as old
from photo_revival import detector_zoo_models as models
read,write,sha,image,digest=exp.read,exp.write,exp.sha,exp.image,exp.digest
OUT=exp.OUT


def close(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1e-8,rel_tol=1e-10),(x,y)


def main():
    import cv2
    import numpy as np
    import torch
    exp.configure();p=exp.frozen();rows=read(OUT/'evaluation_records.json');a=read(OUT/'analysis.json');d=read(OUT/'decision.json')
    assert len(rows)==660 and len({(r['arm'],r['kind'],r['id']) for r in rows})==660
    point_rows={r['id']:r for role in ('train','heldout') for r in p[role]}
    cache={k:exp.data.arrays(r) for k,r in point_rows.items()}
    logs={arm:read(OUT/arm/'training_log.json') for arm in ('control','spot')}
    replayed=0
    for arm in ('control','spot'):
        assert len(logs[arm])==640
        for job,log in zip(p['jobs'],logs[arm]):
            row=p['train'][job['row_index']];xx,c,s,native,y,ignore,*_=cache[row['id']]
            assert (job['step'],job['id'],job['source_id'],job['control'])==(log['step'],log['id'],log['source_id'],log['control'])
            if job['control']:
                x,target,ig=c,np.zeros(native.shape,bool),native
            elif arm=='spot':x,target,ig=xx,y,ignore
            else:
                group='legacy_lines' if job['data_seed']%2==0 else old.NEW_GROUPS[(job['data_seed']//2)%len(old.NEW_GROUPS)]
                x,target,ig=old.training_pair(c,{'control':False,'rotate':0,'flip':False,'seed':job['data_seed'],'group':group})
                ig=ig|(native&~target)
            assert digest(x)==log['image_sha256'] and digest(target)==log['target_sha256'] and digest(ig)==log['ignore_sha256']
            assert log['optimizer_update'];replayed+=1
        print('Training hashes verified',arm,flush=True)
    controls_equal=sum(x['control'] and all(x[k]==y[k] for k in ('id','image_sha256','target_sha256','ignore_sha256')) for x,y in zip(logs['control'],logs['spot']))
    assert controls_equal==160
    line_rows={r['id']:r for r in p['line_regression']}
    computed=[]
    for r in rows:
        assert sha(ROOT/r['mask']['path'])==r['mask']['sha256']
        mask=image(ROOT/r['mask']['path'],True);assert np.isin(mask,[0,255]).all();pred=mask>0
        x=image(ROOT/r['input_path']);assert sha(ROOT/r['input_path'])==r['input_sha256']
        repaired=cv2.inpaint(x,mask,3,cv2.INPAINT_TELEA)
        assert np.array_equal(x[~pred],repaired[~pred])
        record=dict(r)
        if r['kind']=='point':
            xx,c,s,native,y,ignore,labels,components,_=cache[r['id']]
            assert np.array_equal(x,xx);valid=~ignore
            counts=[int(v.sum()) for v in (pred&y, pred&valid&~y, ~pred&y, ~pred&valid&~y)]
            for key,value in zip(('tp','fp','fn','tn'),counts):assert r[key]==value
            q=(repaired.astype(np.int64)-c.astype(np.int64))**2;before=(x.astype(np.int64)-c.astype(np.int64))**2
            vals={'point_mse':int(q[y].sum())/(int(y.sum())*3),'full_mse':int(q.sum())/q.size,
                'uninjected_mse':int(q[~s].sum())/(int((~s).sum())*3),
                'input_point_mse':int(before[y].sum())/(int(y.sum())*3),'input_full_mse':int(before.sum())/before.size}
            for key,value in vals.items():close(value,r[key]);record[key]=value
            # Bincount component intersections without invoking the evaluation helper.
            overlaps=np.bincount(labels[pred&y],minlength=int(labels.max())+1)
            hits=sum(int(overlaps[t['label']])>=math.ceil(t['area']/2) for t in components)
            assert r['components']==len(components) and r['hits']==hits
            for name,stats in r['strata'].items():
                field,category=name.split('/');parts=[t for t in components if t[field]==category]
                assert len(parts)==stats['components']
                assert sum(t['area'] for t in parts)==stats['pixels']
                assert sum(int(overlaps[t['label']]) for t in parts)==stats['tp']
                assert sum(int(overlaps[t['label']])>=math.ceil(t['area']/2) for t in parts)==stats['hits']
        elif r['kind']=='point_control':
            sid=r['source_id'];row=next(rr for rr in point_rows.values() if rr['source_id']==sid)
            native=image(ROOT/row['native_ignore']['path'],True)>0 if row['native_ignore'] else np.zeros(x.shape[:2],bool)
            assert r['selected_valid']==int((pred&~native).sum()) and r['valid_pixels']==int((~native).sum())
            close(np.square(repaired.astype(np.int64)-x).sum()/x.size,r['full_mse'])
        else:
            row=line_rows[r['id']];c=image(row['clean_path']);y=image(row['files']['truth']['path'],True)>0;valid=image(row['files']['ignore']['path'],True)==0
            for key,v in zip(('tp','fp','fn','tn'),(pred&y&valid,pred&~y&valid,~pred&y&valid,~pred&~y&valid)):assert r[key]==int(v.sum())
            close(np.square(repaired.astype(np.int64)-c).sum()/c.size,r['full_mse'])
        computed.append(record)
    # Source-level rates from integer numerators, not averaging cases' recall.
    for arm in ('frozen','control','spot'):
        for cohort in ('train','heldout'):
            rr=[r for r in computed if r['arm']==arm and r['cohort']==cohort and r['kind']=='point']
            for sid,values in a[arm][cohort]['per_source'].items():
                src=[r for r in rr if r['source_id']==sid];tp=sum(r['tp'] for r in src);fp=sum(r['fp'] for r in src);fn=sum(r['fn'] for r in src)
                close(tp/(tp+fn),values['recall']);close(tp/(tp+fp) if tp+fp else 0.,values['precision'])
                close(sum(r['hits'] for r in src)/sum(r['components'] for r in src),values['instance_recall50'])
                for key in ('point_mse','full_mse','uninjected_mse'):close(sum(r[key] for r in src)/3,values[key])
            close(sum(v['recall'] for v in a[arm][cohort]['per_source'].values())/len(a[arm][cohort]['per_source']),a[arm][cohort]['source_macro_recall'])
    fit=a['spot']['train'];g=p['gates']
    expected_fit=fit['min_case_recall']>=.9 and fit['min_case_precision']>=.9 and fit['min_case_instance_recall50']>=.9 and fit['control_fpr']<=.002
    assert expected_fit==d['fit_passed']
    test,frozen,control=[a[k]['heldout'] for k in ('spot','frozen','control')]
    assert d['heldout_checks']['recall_vs_frozen']==(test['source_macro_recall']-frozen['source_macro_recall']>=.10)
    assert d['heldout_checks']['recall_vs_control']==(test['source_macro_recall']-control['source_macro_recall']>=.05)
    assert d['heldout_passed']==all(d['heldout_checks'].values())
    assert d['line_checks']['recall_preserved']==(a['frozen']['line']['source_macro_recall']-a['spot']['line']['source_macro_recall']<=.01)
    assert d['line_checks']['precision_preserved']==(a['frozen']['line']['precision']-a['spot']['line']['precision']<=.005)
    parity=[]
    ids=[p['train'][0]['id'],p['heldout'][0]['id'],p['line_regression'][0]['id']]
    for arm in ('frozen','control','spot'):
        path=p['init']['checkpoint'] if arm=='frozen' else OUT/arm/'endpoint.pt'
        model=models.build('segformer_b0',pretrained=False);model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict']);model.eval().requires_grad_(False)
        with torch.inference_mode():
            for ident in ids:
                r=next(rr for rr in rows if rr['arm']==arm and rr['id']==ident)
                x=image(ROOT/r['input_path']);prediction=model(models.tensor(x,'cpu')).sigmoid()[0,0].numpy()>=.39
                assert np.array_equal(prediction,image(ROOT/r['mask']['path'],True)>0),(arm,ident)
                parity.append({'arm':arm,'id':ident,'exact_mask_equal':True})
    result={'status':'passed','training_input_replays':replayed,'identical_control_updates_per_arm':controls_equal,
        'binary_mask_and_Telea_replays':len(rows),'independent_integer_metrics':True,'component_overlap_and_strata_verified':True,
        'cpu_gpu_mask_checks':parity,'source_macro_and_primary_decisions_verified':True,
        'evaluation_sha256':sha(OUT/'evaluation_records.json'),'analysis_sha256':sha(OUT/'analysis.json'),'decision_sha256':sha(OUT/'decision.json')}
    write(OUT/'verification.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
