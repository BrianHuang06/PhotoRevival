"""Endpoint-only evaluation at the inherited .39 threshold, no tuning."""
from pathlib import Path
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import pilot_spot_detection_smallfit as exp
read,write,sha,rel,image=exp.read,exp.write,exp.sha,exp.rel,exp.image
OUT=exp.OUT


def evaluate():
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from photo_revival import detector_zoo_models as models
    p=exp.frozen();exp.configure()
    assert not (OUT/'evaluation_started.json').exists()
    for arm in ('control','spot'):
        assert read(OUT/arm/'complete.json')['checkpoint_sha256']==sha(OUT/arm/'endpoint.pt')
    write(OUT/'evaluation_started.json',{'threshold':exp.THRESHOLD,'endpoint_updates':640,'threshold_search':False})
    point_cases=[dict(r,cohort=role) for role in ('train','heldout') for r in p[role]]
    controls=[]
    for cohort in ('train','heldout'):
        for sid in sorted({r['source_id'] for r in p[cohort]}):
            r=next(r for r in p[cohort] if r['source_id']==sid)
            controls.append(dict(r,cohort=cohort,id=sid+'_control'))
    rows=[];start=time.perf_counter();calls={};reuse=0
    for arm in ('frozen','control','spot'):
        checkpoint=p['init']['checkpoint'] if arm=='frozen' else OUT/arm/'endpoint.pt'
        model=exp.load_model(checkpoint).eval().requires_grad_(False);calls[arm]=0
        def mask_for(x,key,kind,cache=None):
            nonlocal reuse
            if arm=='frozen' and cache is not None:
                assert sha(ROOT/cache['path'])==cache['sha256'];reuse+=1
                return image(ROOT/cache['path'],True),cache
            with torch.inference_mode():
                score=model(models.tensor(x,'cuda')).sigmoid()[0,0].cpu().numpy()
            assert np.isfinite(score).all();mask=(score>=exp.THRESHOLD).astype(np.uint8)*255;calls[arm]+=1
            path=OUT/'masks'/arm/kind/(key+'.png');path.parent.mkdir(parents=True,exist_ok=True)
            assert not path.exists();Image.fromarray(mask).save(path)
            return mask,{'path':rel(path),'sha256':sha(path)}
        for r in point_cases:
            x=image(ROOT/r['degraded_path'])
            mask,asset=mask_for(x,r['id'],'point',p['baseline_cached_masks'].get(r['id']))
            record=exp.point_record(r,mask)
            rows.append(dict(record,arm=arm,cohort=r['cohort'],kind='point',mask=asset,
                input_path=r['degraded_path'],input_sha256=r['degraded_sha256']))
        for r in controls:
            x=image(ROOT/r['clean_path']);native=image(ROOT/r['native_ignore']['path'],True)>0 if r['native_ignore'] else np.zeros(x.shape[:2],bool)
            mask,asset=mask_for(x,r['id'],'point_control',p['baseline_cached_masks'].get(r['id']))
            pred=mask>0;restored=cv2.inpaint(x,mask,3,cv2.INPAINT_TELEA)
            rows.append({'id':r['id'],'source_id':r['source_id'],'cohort':r['cohort'],'arm':arm,'kind':'point_control',
                'mask':asset,'input_path':r['clean_path'],'input_sha256':r['clean_sha256'],
                'selected_valid':int((pred&~native).sum()),'valid_pixels':int((~native).sum()),
                'full_mse':float(np.mean((restored.astype(float)-x)**2)),'mask_pixels':int(pred.sum()),
                'outside_prediction_changed':int(np.any(restored!=x,axis=2)[~pred].sum())})
        print(arm,'point cases complete',flush=True)
        for i,r in enumerate(p['line_regression'],1):
            x=image(r['files']['input']['path']);c=image(r['clean_path'])
            y=image(r['files']['truth']['path'],True)>0;ignore=image(r['files']['ignore']['path'],True)>0
            mask,asset=mask_for(x,r['id'],'line')
            pred=mask>0;valid=~ignore;restored=cv2.inpaint(x,mask,3,cv2.INPAINT_TELEA)
            tp,fp,fn,tn=[int(v.sum()) for v in (pred&y&valid,pred&~y&valid,~pred&y&valid,~pred&~y&valid)]
            rows.append({'id':r['id'],'source_id':r['source_id'],'arm':arm,'kind':'line_control' if r['control'] else 'line',
                'group':r['group'],'cohort':'heldout','mask':asset,'input_path':r['files']['input']['path'],'input_sha256':r['files']['input']['sha256'],
                'tp':tp,'fp':fp,'fn':fn,'tn':tn,'full_mse':float(np.mean((restored.astype(float)-c)**2)),
                'outside_prediction_changed':int(np.any(restored!=x,axis=2)[~pred].sum())})
            if i%52==0:print(arm,'line',i,'/156',flush=True)
        del model;torch.cuda.empty_cache()
    exp.frozen()
    write(OUT/'evaluation_records.json',rows)
    write(OUT/'evaluation_complete.json',{'status':'complete','rows':len(rows),'forward_calls':calls,'reused_binary_masks':reuse,
        'seconds':time.perf_counter()-start,'threshold':exp.THRESHOLD,'records_sha256':sha(OUT/'evaluation_records.json')})
    analyze()


def analyze():
    import numpy as np
    p=read(OUT/'protocol.json');rows=read(OUT/'evaluation_records.json');g=p['gates'];summaries={}
    for arm in ('frozen','control','spot'):
        rr=[r for r in rows if r['arm']==arm];summary={}
        for cohort in ('train','heldout'):
            pp=[r for r in rr if r['kind']=='point' and r['cohort']==cohort]
            cc=[r for r in rr if r['kind']=='point_control' and r['cohort']==cohort]
            summary[cohort]=exp.summarize(pp)
            summary[cohort]['min_case_recall']=min(r['recall'] for r in pp)
            summary[cohort]['min_case_precision']=min(r['precision'] for r in pp)
            summary[cohort]['min_case_instance_recall50']=min(r['hits']/r['components'] for r in pp)
            summary[cohort]['control_fpr']=sum(r['selected_valid'] for r in cc)/sum(r['valid_pixels'] for r in cc)
            summary[cohort]['control_mse']=float(np.mean([r['full_mse'] for r in cc]))
            strata={}
            for name in sorted({k for r in pp for k in r['strata']}):
                vals=[r['strata'][name] for r in pp if name in r['strata']]
                totals={k:sum(v[k] for v in vals) for k in ('components','hits','pixels','tp')}
                strata[name]={**totals,'pixel_recall':totals['tp']/totals['pixels'],'instance_recall50':totals['hits']/totals['components']}
            summary[cohort]['strata']=strata
        ll=[r for r in rr if r['kind']=='line'];lc=[r for r in rr if r['kind']=='line_control']
        totals={k:sum(r[k] for r in ll) for k in ('tp','fp','fn','tn')}
        source_recall={sid:sum(r['tp'] for r in ll if r['source_id']==sid)/sum(r['tp']+r['fn'] for r in ll if r['source_id']==sid) for sid in sorted({r['source_id'] for r in ll})}
        summary['line']={**totals,'precision':totals['tp']/(totals['tp']+totals['fp']) if totals['tp']+totals['fp'] else 0.,
            'source_macro_recall':float(np.mean(list(source_recall.values()))),'full_mse':float(np.mean([r['full_mse'] for r in ll])),
            'control_fpr':sum(r['fp'] for r in lc)/sum(r['fp']+r['tn'] for r in lc)}
        summaries[arm]=summary
    fit=summaries['spot']['train'];test=summaries['spot']['heldout'];f=summaries['frozen']['heldout'];c=summaries['control']['heldout']
    fit_checks={'every_case_recall90':fit['min_case_recall']>=.9,'every_case_precision90':fit['min_case_precision']>=.9,
        'every_case_instances90':fit['min_case_instance_recall50']>=.9,'control_fpr':fit['control_fpr']<=g['fit_control_fpr_max']}
    wins=sum(test['per_source'][s]['recall']>f['per_source'][s]['recall'] for s in test['per_source'])
    held_checks={'recall_vs_frozen':test['source_macro_recall']-f['source_macro_recall']>=g['heldout_gain_vs_frozen'],
        'recall_vs_control':test['source_macro_recall']-c['source_macro_recall']>=g['heldout_gain_vs_control'],
        'precision90':test['pixel_precision']>=g['heldout_precision_min'],
        'instances_vs_frozen':test['source_macro_instance_recall50']-f['source_macro_instance_recall50']>=g['heldout_instance_gain'],
        'improving_sources':wins>=g['heldout_improving_sources'],
        'point_mse_vs_both':all(test['point_mse']<=r['point_mse']*(1-g['point_mse_reduction_vs_both']) for r in (f,c)),
        'whole_mse_vs_both':all(test['full_mse']<=r['full_mse']*(1+g['whole_mse_relative_increase_max']) for r in (f,c)),
        'uninjected_vs_frozen':test['uninjected_mse']<=f['uninjected_mse']*(1+g['outside_relative_increase_max'])+g['outside_absolute_slack'],
        'control_fpr':test['control_fpr']<=g['control_fpr_max']}
    line_checks={'recall_preserved':summaries['frozen']['line']['source_macro_recall']-summaries['spot']['line']['source_macro_recall']<=g['line_recall_loss_max'],
        'precision_preserved':summaries['frozen']['line']['precision']-summaries['spot']['line']['precision']<=g['line_precision_loss_max']}
    decision={'status':'completed_bounded_diagnostic','fit_checks':fit_checks,'fit_passed':all(fit_checks.values()),
        'heldout_checks':held_checks,'heldout_passed':all(held_checks.values()),'line_checks':line_checks,'line_retention_passed':all(line_checks.values()),
        'improving_heldout_sources':wins,'product_default_changed':False,'training_extended':False,'automatic_next_experiment':False,
        'interpretation_rule':'Fit, transfer and retention are separate claims; failed640-step fit does not prove architecture cannot learn; repeated-source results do not establish real-photo quality.'}
    write(OUT/'analysis.json',summaries);write(OUT/'decision.json',decision)
    print(json.dumps(decision,ensure_ascii=False),flush=True)


if __name__=='__main__':evaluate()
