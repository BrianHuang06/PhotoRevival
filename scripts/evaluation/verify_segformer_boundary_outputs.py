"""Replay every score, metric, saved mask and Telea output."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from scripts.evaluation import evaluate_segformer_boundary_guard as ev
exp,OUT=ev.exp,ev.OUT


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


if __name__=='__main__': outputs()
