"""Independent replay of the prespecified calibrated-point repair supplement."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from scripts.evaluation import evaluate_boundary_guard_calibrated as cal
ev,exp,OUT=cal.ev,cal.exp,cal.OUT


def main():
    p=exp.check();s=cal.check();r=exp.read(OUT/'results.json');primary=exp.read(exp.OUT/'confirmation.json')
    assert (OUT/'protocol.json').stat().st_mtime <= (exp.OUT/'confirmation_opening.json').stat().st_mtime
    assert r['supplement_protocol_sha256']==exp.sha(OUT/'protocol.json') and r['fixed_primary_unchanged']
    synthetic_count=real_count=real7_count=0
    for arm in exp.ARMS:
        threshold=s['configs'][arm]['threshold'];a=r['arms'][arm]
        assert a['threshold']==threshold and a['real']['metrics']==primary['arms'][arm]['real']['calibrated_supplement'] and a['synthetic']['metrics']==primary['arms'][arm]['synthetic']['calibrated_supplement']
        records=primary['arms'][arm]['synthetic']['records']
        assert exp.previous.base.parent.aggregate(records,threshold)==a['synthetic']['metrics']
        assert exp.previous.aggregate(primary['arms'][arm]['real']['records'],threshold)==a['real']['metrics']
        config=exp.read(s['configs'][arm]['path']);assert config['threshold']==threshold and exp.sha(config['checkpoint'])==config['checkpoint_sha256']==a['checkpoint_sha256']
        for row,case in zip(p['synthetic_confirmation'],a['synthetic']['repairs']['cases']):
            assert row['id']==case['id'];image,clean=exp.rgb(row['files']['input']['path']),exp.rgb(row['clean_path'])
            with np.load(ev.score_path(arm,row['id'])) as z:score=z['score']
            folder=OUT/arm/'synthetic'/row['id'];mask,restored=exp.gray(folder/'mask.png'),exp.rgb(folder/'repair.png')
            assert np.array_equal(mask,(score>=threshold).astype(np.uint8)*255) and np.array_equal(restored,ev.repair(image,mask)) and np.array_equal(restored[mask==0],image[mask==0])
            assert exp.sha(folder/'mask.png')==case['mask_sha256'] and exp.sha(folder/'repair.png')==case['repair_sha256']
            assert ev.mse(restored,clean)==case['whole_mse'] and ev.mse(image,clean)==case['input_mse']
            if not row['control']:
                truth,ignore=exp.gray(row['files']['truth']['path'])>0,exp.gray(row['files']['ignore']['path'])>0
                assert ev.mse(restored,clean,~truth&~ignore)==case['normal_mse'] and ev.mse(restored,clean,truth)==case['scratch_mse']
            synthetic_count+=1
            if synthetic_count%500==0:print('Calibrated output replay',synthetic_count,'/2106',flush=True)
        damaged=[z for z in a['synthetic']['repairs']['cases'] if not z['control']]
        assert {k:float(np.mean([z[k] for z in damaged])) for k in ('whole_mse','input_mse','normal_mse','scratch_mse')}==a['synthetic']['repairs']['all']
        for row in p['evaluation']['confirmation']:
            with np.load(exp.OUT/arm/'real_confirmation/scores'/f'{row["id"]}.npz') as z:score=z['score']
            folder=OUT/arm/'real_confirmation'/row['id'];image=exp.rgb(row['image']);mask,restored=exp.gray(folder/'mask.png'),exp.rgb(folder/'repair.png')
            assert np.array_equal(mask,(score>=threshold).astype(np.uint8)*255) and np.array_equal(restored,ev.repair(image,mask)) and np.array_equal(restored[mask==0],image[mask==0]);real_count+=1
        for row in exp.read(exp.OUT/'real7/records.json'):
            with np.load(exp.OUT/'real7'/row['id']/f'{arm}_score.npz') as z:score=z['score']
            folder=OUT/'real7'/row['id'];image=exp.rgb(row['path']);mask,restored=exp.gray(folder/f'{arm}_mask.png'),exp.rgb(folder/f'{arm}_repair.png')
            assert np.array_equal(mask,(score>=threshold).astype(np.uint8)*255) and np.array_equal(restored,ev.repair(image,mask)) and np.array_equal(restored[mask==0],image[mask==0]);real7_count+=1
    assert ev.comparison(r['arms'])==r['comparison']
    exp.write(OUT/'verification.json',{'status':'passed','supplement_protocol_sha256':exp.sha(OUT/'protocol.json'),'results_sha256':exp.sha(OUT/'results.json'),
        'prepared_before_first_main_confirmation':True,'synthetic_replays':synthetic_count,'real_confirmation_replays':real_count,'real7_replays':real7_count,
        'only_frozen_calibration_thresholds_used':True,'outside_mask_unchanged':True,'verifier_sha256':exp.sha(__file__)})
    print('Calibrated pipeline verification passed',flush=True)


if __name__=='__main__':main()
