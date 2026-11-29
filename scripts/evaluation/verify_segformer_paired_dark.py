"""Independent source, schedule, sparse-label, score, mask and Telea checks."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from PIL import Image,ImageDraw
from scripts.evaluation import evaluate_segformer_paired_dark as ev
exp,OUT=ev.exp,ev.OUT


def data():
    import torch
    p=exp.check();counts=[]
    added_count=0
    for row in p['paired_train']:
        assert exp.sha(row['image'])==row['image_sha256'] and exp.sha(row['label'])==row['label_sha256'] and exp.sha(row['added_positive'])==row['added_positive_sha256']
        assert exp.sha(row['source_path'])==row['source_sha256'] and exp.sha(row['old_label'])==row['old_label_sha256']
        x,y,w,h=row['roi'];image=exp.rgb(row['image']);assert np.array_equal(image,exp.rgb(row['source_path'])[y:y+h,x:x+w])
        positive=exp.review.make_positive(image,row['definition']);assert np.array_equal(positive,exp.gray(row['added_positive'])>0)
        label=exp.gray(row['label'])
        if row['base_label']:
            assert exp.sha(row['base_label'])==row['base_label_sha256']
            base=exp.gray(row['base_label']);assert np.array_equal(label==1,(base==1)|positive) and np.array_equal(label==0,base==0)
            assert not (positive&(base==0)).any();added_count+=int((positive&(base!=1)).sum())
        else:
            old=exp.gray(row['old_label']);assert np.array_equal(label==1,positive) and np.array_equal(label==0,old==0);added_count+=int(positive.sum())
    assert added_count==805 and p['training']['positive_core_count_paired']==1080
    original={r['sample_id']:r for r in exp.read(ROOT/'data/work/real_scratch_assistant_v1_20261022/dataset.json')['items']}
    for row in p['normal_train']:
        for key in ('image','label','hard_mask','old_image','old_label','source_path'):
            digest_key='source_sha256' if key=='source_path' else key+'_sha256'
            assert exp.sha(row[key])==row[digest_key]
        image,label=exp.rgb(row['image']),exp.gray(row['label']);x,y,w,h=row['roi']
        assert np.array_equal(image,exp.rgb(row['source_path'])[y:y+h,x:x+w]) and image.shape==(512,512,3)
        assert set(np.unique(label))=={0,255}
        assert original[row['id']]['partition']=='train'
        ox,oy,ow,oh=row['old_roi'];old=np.full((512,512),255,np.uint8)
        old[oy-y:oy-y+oh,ox-x:ox-x+ow]=exp.gray(row['old_label'])
        definition=row['definition'];normal=np.zeros((512,512),bool)
        for left,top,right,bottom in definition['old_boxes']:normal[top:bottom,left:right]=True
        normal&=old==0
        if row['id']=='R19':normal=exp.gray(next(r for r in p['real_train'] if r['id']=='R19')['label'])==0
        extra=Image.new('L',(512,512));draw=ImageDraw.Draw(extra)
        for poly in definition['polygons']:draw.polygon([tuple(v) for v in poly],fill=1)
        for line in definition['lines']:draw.line([tuple(v) for v in line],fill=1,width=3)
        normal|=np.asarray(extra)>0
        assert np.array_equal(label==0,normal) and not (normal&(old==1)).any()
        with np.load(row['score']) as z:score=z['score']
        hard=exp.gray(row['hard_mask'])>0
        assert exp.sha(row['score'])==row['score_sha256'] and np.array_equal(hard,normal&(score>=.02)) and int(hard.sum())==row['hard_pixels']
        counts.append({'id':row['id'],'normal_pixels':int(normal.sum()),'hard_pixels':int(hard.sum())})
    cohorts=[p['real_train']+[r for r in p['normal_train'] if r['id'] in ('R11','R21')]+[r for r in p['paired_train'] if r['id']=='R13'],*p['evaluation'].values()]
    for key in ('source_id','content_group','source_sha256'):
        sets=[{r[key] for r in rows} for rows in cohorts]
        assert all(not sets[i]&sets[j] for i in range(3) for j in range(i))
    for row in p['real_train']+[r for rows in p['evaluation'].values() for r in rows]:
        assert exp.sha(row['image'])==row['image_sha256'] and exp.sha(row['label'])==row['label_sha256']
    synthetics={r['source_id']:exp.rgb(r['clean_path']) for r in p['train']};ignores={r['source_id']:exp.gray(r['ignore_path'])>0 for r in p['train']}
    reals={r['id']:(exp.rgb(r['image']),exp.gray(r['label'])) for r in p['real_train']}
    negatives={r['id']:(exp.rgb(r['image']),exp.gray(r['label']),exp.gray(r['hard_mask'])>0) for r in p['normal_train']}
    paired={r['id']:(exp.rgb(r['image']),exp.gray(r['label'])) for r in p['paired_train']}
    jobs=[(r,j) for e in range(1,5) for r,j in exp.schedule(e,p['train'])]
    initial=torch.load(p['initialization']['path'],map_location='cpu',weights_only=True)['state_dict'];ledgers={}
    logs_by_arm={arm:exp.read(OUT/arm/'training_log.json') for arm in exp.ARMS[1:]}
    for arm,logs in logs_by_arm.items():
        assert len(logs)==len(jobs)==2284
        replacements=dict.fromkeys(('R04','R09','R16','R19','R11','R21','R13'),0)
        hard_updates=0
        for i,((row,job),log) in enumerate(zip(jobs,logs),1):
            assert all(log[k]==v for k,v in job.items())
            image,label,hard,rid=exp.pair(row,job,arm,synthetics,ignores,reals,negatives,paired)
            assert rid==log['real_id'] and exp.previous.base.digest(image)==log['image_digest'] and exp.previous.base.digest(label)==log['label_digest'] and exp.previous.base.digest(hard)==log['hard_digest']
            assert int(hard.sum())==log['hard_pixels'] and not (hard&(label==1)).any()
            assert all(int((label==v).sum())==log[k] for v,k in ((0,'normal_pixels'),(1,'positive_pixels'),(255,'ignored_pixels')))
            if rid:replacements[rid]+=1;assert job['control']==(rid in ('R19','R11','R21'))
            hard_updates+=bool(hard.any())
            if i%800==0:print('Training replay',arm,i,'/2284',flush=True)
        assert replacements==p['training']['replacement_counts'][arm] and sum(r['control'] for r in logs)==571
        state=torch.load(OUT/arm/'endpoint.pt',map_location='cpu',weights_only=True)
        assert state['protocol_sha256']==exp.sha(OUT/'protocol.json')
        assert any(not torch.equal(v,state['state_dict'][k]) for k,v in initial.items() if k.startswith('encoder.'))
        assert all(torch.equal(v,state['state_dict'][k]) for k,v in initial.items() if k.endswith(('running_mean','running_var','num_batches_tracked')))
        runtime=exp.read(OUT/arm/'runtime.json');assert runtime['updates']==2284 and runtime['skipped_updates']==0 and runtime['checkpoint_sha256']==exp.sha(OUT/arm/'endpoint.pt')
        ledgers[arm]={'updates':2284,'replacements':replacements,'hard_updates':hard_updates,'encoder_updated':True,'BN_unchanged':True}
    for a,b in zip(logs_by_arm['continued'],logs_by_arm['structure']):
        assert all(a[k]==b[k] for k in ('source_id','epoch','trial_epoch','rotate','flip','control','seed','group'))
        if b['real_id']!='R13':
            assert a['image_digest']==b['image_digest'] and a['hard_digest']==b['hard_digest']
            if a['real_id']!='R04':assert a['label_digest']==b['label_digest']
    strong=exp.read(exp.reference.OUT/'structure/training_log.json')
    assert all(all(a[k]==b[k] for k in ('source_id','epoch','trial_epoch','rotate','flip','control','seed','group','real_id','image_digest','label_digest','hard_digest')) for a,b in zip(logs_by_arm['continued'],strong))
    exp.write(OUT/'data_verification.json',{'status':'passed','normal_review_counts':counts,'source_isolation':True,'native_crop_and_label_mapping_exact':True,
                                          'training_pair_replays':ledgers,'original_positive_labels_preserved':True,'added_dark_core_pixels_verified':added_count,'normal_control_roles_preserved':True,
                                          'weaker_negative_control_inputs_identical_to_previous_strong_negative_trial':True,'verifier_sha256':exp.sha(__file__)})
    print('Data verification passed',flush=True)


def outputs():
    import torch
    exp.configure();p=exp.check();frozen=exp.read(OUT/'frozen_selections.json');result=exp.read(OUT/'confirmation.json');opening=exp.read(OUT/'confirmation_opening.json')
    assert opening['evaluator_sha256']==exp.sha(ev.__file__) and opening['protocol_sha256']==exp.sha(OUT/'protocol.json') and opening['frozen_selections_sha256']==exp.sha(OUT/'frozen_selections.json')
    real_replays=synthetic_replays=baseline_parity=0;cpu_checks=[]
    for arm in exp.ARMS:
        f=frozen[arm];assert exp.sha(f['checkpoint'])==f['checkpoint_sha256'] and f['threshold']==.02
        calibration=exp.read(OUT/arm/'calibration/records.json');assert exp.previous.select(calibration)==exp.read(OUT/arm/'selection.json')
        for split,rows,records,directory in (('calibration',p['evaluation']['calibration'],calibration,OUT/arm/'calibration/scores'),('confirmation',p['evaluation']['confirmation'],result['arms'][arm]['real']['records'],OUT/arm/'real_confirmation/scores')):
            for row,r in zip(rows,records):
                path=directory/f'{row["id"]}.npz';assert exp.sha(path)==r['score_sha256'] and row['id']==r['id']
                with np.load(path) as z:score=z['score']
                assert score.dtype==np.float32 and np.isfinite(score).all()
                for t,m in r['thresholds'].items():assert exp.previous.pilot.metrics(score,exp.gray(row['label']),float(t))==m
                if split=='confirmation':
                    folder=OUT/arm/'real_confirmation/outputs'/row['id'];image=exp.rgb(row['image']);mask=exp.gray(folder/'mask.png');restored=exp.rgb(folder/'repair.png')
                    assert np.array_equal(mask,(score>=.02).astype(np.uint8)*255) and np.array_equal(restored,ev.repair(image,mask)) and np.array_equal(restored[mask==0],image[mask==0]);real_replays+=1
                    if arm=='frozen':
                        with np.load(exp.previous.OUT/'mixed_real/real_confirmation/scores'/f'{row["id"]}.npz') as z:assert np.array_equal(score,z['score'])
                        baseline_parity+=1
        real=result['arms'][arm]['real'];synthetic=result['arms'][arm]['synthetic']
        for t,key in ((.02,'metrics'),(.5,'fixed05'),(f['calibrated_supplement_threshold'],'calibrated_supplement')):
            assert exp.previous.aggregate(real['records'],t)==real[key]
            assert exp.previous.base.parent.aggregate(synthetic['records'],t)==synthetic[key]
        for row,r,case in zip(p['synthetic_confirmation'],synthetic['records'],synthetic['repairs']['cases']):
            path=ev.score_path(arm,row['id']);assert exp.sha(path)==r['score_sha256'] and row['id']==r['id']==case['id']
            with np.load(path) as z:score=z['score']
            assert score.dtype==np.float32 and np.isfinite(score).all()
            folder=OUT/arm/'synthetic/outputs'/row['id'];image,clean=exp.rgb(row['files']['input']['path']),exp.rgb(row['clean_path']);mask,restored=exp.gray(folder/'mask.png'),exp.rgb(folder/'repair.png')
            assert np.array_equal(mask,(score>=.02).astype(np.uint8)*255) and np.array_equal(restored,ev.repair(image,mask)) and np.array_equal(restored[mask==0],image[mask==0])
            assert exp.sha(folder/'mask.png')==case['mask_sha256'] and exp.sha(folder/'repair.png')==case['repair_sha256'] and ev.mse(restored,clean)==case['whole_mse'] and ev.mse(image,clean)==case['input_mse']
            if not row['control']:
                truth,ignore=exp.gray(row['files']['truth']['path'])>0,exp.gray(row['files']['ignore']['path'])>0
                assert ev.mse(restored,clean,~truth&~ignore)==case['normal_mse'] and ev.mse(restored,clean,truth)==case['scratch_mse']
                for t,counts in r['curve'].items():assert exp.previous.base.parent.base.counts(score>=float(t),truth,ignore)==counts
            else:
                assert all(int((score>=float(t)).sum())==v for t,v in r['selected'].items())
            synthetic_replays+=1
            if synthetic_replays%500==0:print('Output replay',synthetic_replays,'/2106',flush=True)
        row=p['evaluation']['confirmation'][0];model=exp.previous.base.previous.load_model(f['checkpoint'],'cpu').requires_grad_(False)
        with torch.inference_mode():cpu=model(exp.models.tensor(exp.rgb(row['image']),'cpu')).sigmoid()[0,0].numpy()
        with np.load(OUT/arm/'real_confirmation/scores'/f'{row["id"]}.npz') as z:gpu=z['score']
        difference=float(np.max(np.abs(cpu-gpu)));assert difference<1e-3
        cpu_checks.append({'arm':arm,'max_difference':difference,'primary_threshold_flips':int(((cpu>=.02)!=(gpu>=.02)).sum())});del model
    assert ev.comparison(result['arms'])==result['comparison']
    real7_replays=0
    for row in exp.read(OUT/'real7/records.json'):
        image=exp.rgb(row['path']);folder=OUT/'real7'/row['id'];assert exp.sha(row['path'])==row['sha256']==exp.sha(folder/'input.png')
        for arm,method in row['methods'].items():
            with np.load(folder/f'{arm}_score.npz') as z:score=z['score']
            mask,restored=exp.gray(folder/f'{arm}_mask.png'),exp.rgb(folder/f'{arm}_repair.png')
            assert np.array_equal(mask,(score>=.02).astype(np.uint8)*255) and np.array_equal(restored,ev.repair(image,mask)) and np.array_equal(restored[mask==0],image[mask==0])
            assert exp.sha(folder/f'{arm}_mask.png')==method['mask_sha256'] and exp.sha(folder/f'{arm}_repair.png')==method['repair_sha256']
            assert not method['metadata']['uses_annotations'] and not method['metadata']['resize']
            if arm=='frozen':
                with np.load(exp.previous.OUT/'real7'/row['id']/'mixed_real_score.npz') as z:assert np.array_equal(score,z['score'])
                baseline_parity+=1
            real7_replays+=1
    exp.write(OUT/'output_verification.json',{'status':'passed','real_confirmation_replays':real_replays,'synthetic_replays':synthetic_replays,'real7_replays':real7_replays,
        'retained_baseline_raw_score_parity':baseline_parity,'cpu_gpu_checks':cpu_checks,'outside_mask_unchanged':True,'selection_and_comparisons_recomputed':True,'verifier_sha256':exp.sha(__file__)})
    print('Output verification passed',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('data','outputs'));args=ap.parse_args();{'data':data,'outputs':outputs}[args.stage]()
