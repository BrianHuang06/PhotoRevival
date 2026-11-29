"""Check local guard provenance and replay both matched training ledgers."""
from __future__ import annotations
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from scripts.training import refine_segformer_boundary_guard as exp


def main():
    import torch
    p=exp.check();old=exp.reference.check();counts=[]
    assert exp.read(exp.reference.OUT/'verification.json')['status']=='passed'
    for row in p['guard_train']:
        for key in ('image','label','guard','source_path','added_positive'):
            assert exp.sha(row[key])==row['source_sha256' if key=='source_path' else key+'_sha256']
        guard=exp.gray(row['guard'])>0;label=exp.gray(row['label']);image=exp.rgb(row['image'])
        assert np.array_equal(guard,exp.review.make_guard(row)) and not (guard&(label!=255)).any()
        x,y,w,h=row['roi'];assert np.array_equal(image,exp.rgb(row['source_path'])[y:y+h,x:x+w])
        original=next(r for r in old['paired_train'] if r['id']==row['id'])
        assert row['label']==original['label'] and row['label_sha256']==original['label_sha256']
        combined=label.copy();combined[guard]=0
        assert np.array_equal(combined,exp.gray(row['review_label']))
        counts.append({'id':row['id'],'guard_pixels':int(guard.sum()),'positive_pixels':int((label==1).sum())})
    assert sum(r['guard_pixels'] for r in counts)==860
    cohorts=[p['real_train']+[r for r in p['normal_train'] if r['id'] in ('R11','R21')]+[r for r in p['paired_train'] if r['id']=='R13'],*p['evaluation'].values()]
    for key in ('source_id','content_group','source_sha256'):
        groups=[{r[key] for r in rows} for rows in cohorts]
        assert all(not groups[i]&groups[j] for i in range(3) for j in range(i))
    training_sources={r['source_id'] for r in cohorts[0]}
    assert not training_sources&{r['source_id'] for r in p['train']+p['synthetic_confirmation']+p['real7']}
    for rows in (p['real_train'],p['normal_train'],*p['evaluation'].values()):
        for r in rows:
            assert exp.sha(r['image'])==r['image_sha256'] and exp.sha(r['label'])==r['label_sha256']
    synthetics={r['source_id']:exp.rgb(r['clean_path']) for r in p['train']};ignores={r['source_id']:exp.gray(r['ignore_path'])>0 for r in p['train']}
    reals={r['id']:(exp.rgb(r['image']),exp.gray(r['label'])) for r in p['real_train']}
    negatives={r['id']:(exp.rgb(r['image']),exp.gray(r['label']),exp.gray(r['hard_mask'])>0) for r in p['normal_train']}
    paired={r['id']:(exp.rgb(r['image']),exp.gray(r['label'])) for r in p['paired_train']};guards={r['id']:exp.gray(r['guard'])>0 for r in p['guard_train']}
    jobs=[(r,j) for e in range(1,5) for r,j in exp.schedule(e,p['train'])]
    reference=exp.read(exp.reference.OUT/'structure/training_log.json');logs={a:exp.read(exp.OUT/a/'training_log.json') for a in exp.ARMS[1:]}
    initial=torch.load(p['initialization']['path'],map_location='cpu',weights_only=True)['state_dict'];summary={}
    match_keys=('source_id','epoch','trial_epoch','rotate','flip','control','seed','group','real_id','image_digest','label_digest','hard_digest','positive_pixels','normal_pixels','ignored_pixels','hard_pixels')
    for arm,ledger in logs.items():
        assert len(ledger)==len(jobs)==len(reference)==2284
        replacements=dict.fromkeys(('R04','R09','R16','R19','R11','R21','R13'),0);guard_updates=0
        for i,((row,job),log,ref) in enumerate(zip(jobs,ledger,reference),1):
            assert all(log[k]==v for k,v in job.items()) and all(log[k]==ref[k] for k in match_keys)
            image,label,hard,guard,rid=exp.pair(row,job,arm,synthetics,ignores,reals,negatives,paired,guards)
            for array,key in ((image,'image'),(label,'label'),(hard,'hard'),(guard,'guard')):
                assert exp.previous.base.digest(array)==log[key+'_digest']
            assert int(guard.sum())==log['guard_pixels'] and not (guard&(label!=255)).any()
            assert all(int((label==v).sum())==log[k] for v,k in ((0,'normal_pixels'),(1,'positive_pixels'),(255,'ignored_pixels')))
            if rid: replacements[rid]+=1
            guard_updates+=bool(guard.any())
            if i%1000==0:print('Matched training replay',arm,i,'/2284',flush=True)
        assert replacements==p['training']['replacement_counts'][arm] and sum(r['control'] for r in ledger)==571 and guard_updates==146
        state=torch.load(exp.OUT/arm/'endpoint.pt',map_location='cpu',weights_only=True)
        assert state['protocol_sha256']==exp.sha(exp.OUT/'protocol.json')
        assert any(not torch.equal(v,state['state_dict'][k]) for k,v in initial.items() if k.startswith('encoder.'))
        assert all(torch.equal(v,state['state_dict'][k]) for k,v in initial.items() if k.endswith(('running_mean','running_var','num_batches_tracked')))
        runtime=exp.read(exp.OUT/arm/'runtime.json');assert runtime['updates']==2284 and runtime['skipped_updates']==0 and runtime['checkpoint_sha256']==exp.sha(exp.OUT/arm/'endpoint.pt')
        summary[arm]={'updates':2284,'controls':571,'replacements':replacements,'available_guard_updates':guard_updates,'applied_guard_updates':guard_updates if arm=='structure' else 0}
    drift=exp.read(exp.OUT/'continued/runtime.json')['paired_control_state_max_abs_difference'];assert np.isfinite(drift)
    assert all(all(a[k]==b[k] for k in match_keys+('guard_digest','guard_pixels')) for a,b in zip(logs['continued'],logs['structure']))
    exp.write(exp.OUT/'data_verification.json',{'status':'passed','guard_counts':counts,'source_isolation':True,'native_crop_mapping_exact':True,
       'unchanged_positive_and_base_normal_labels':True,'no_detector_used_for_new_labels':True,'training_pair_replays':summary,
       'inputs_base_labels_and_hard_normals_identical_to_previous_paired_run':True,'historical_control_recipe_and_inputs_reproduced':True,'historical_control_state_max_abs_difference':drift,
       'verifier_sha256':exp.sha(__file__),'historical_verification_sha256':exp.sha(exp.reference.OUT/'verification.json')})
    print('Boundary guard data verification passed',flush=True)


if __name__=='__main__': main()
