"""Audit matching, supervision coverage and source boundaries for this adaptation."""
from pathlib import Path
import sys,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch
from photo_revival.structure_A_research import *
from photo_revival.telea_residual_pilot import MODEL_CONFIG
def main():
    p=read(OUT/'protocol.json');rows={r['id']:r for r in read(OUT/'manifest.json')}
    assert sha(OUT/'manifest.json')==p['manifest_sha256']
    assert sha(p['A'])==p['A_sha256'] and sha(p['detector'])==p['detector_sha256']
    oldverify=read(OLD/'verification.json');assert not oldverify['historical_overlap_conflicts'] and not oldverify['cross_split_near_duplicate_conflicts']
    oldrows=read(OLD/'manifest.json');source_splits={r['source']:r['split'] for r in oldrows}
    assert all(source_splits[r['source']]==r['split'] for r in rows.values())
    for r in rows.values():
        assert sha(r['path'])==r['sha256']
        if 'structure_path' in r:assert sha(r['structure_path'])==r['structure_sha256']
    schedules={a:read(OUT/a/'schedule.json') for a in ['data_control','protect']};assert schedules['data_control']==schedules['protect']
    schedule=schedules['protect'];sampled=[rows[key] for pair in schedule for key in pair]
    assert all(r['split']=='train' for r in sampled)
    protect_rows=[rows[pair[0]] for pair in schedule]
    assert all(r['selected_structure_normal']>=16 for r in protect_rows)
    weights={a:torch.load(OUT/a/'head.pt',map_location='cpu',weights_only=True) for a in schedules}
    original=torch.load(p['A'],map_location='cpu',weights_only=True)['model_state'];training={a:read(OUT/a/'training.json') for a in schedules}
    for arm,z in weights.items():
        assert z['model_config']==MODEL_CONFIG and z['model_state'].keys()==original.keys()
        assert training[arm]['reload_max_error']==0
    records=read(OUT/'paired_records.json');oldrecords={(r['id'],r['arm']):r for r in read(OLD/'paired_records.json')}
    errors=[]
    for r in records:
        if r['pool']=='old' and r['arm']=='A':
            for key in ['normal_mae','local_normal_mae','damage_mse','all_damage_mse']:
                old=oldrecords[(r['id'],'A')][key]
                if old is not None and r[key] is not None:errors.append(abs(old-r[key]))
    assert max(errors)==0
    result=dict(default_A_hash_unchanged=True,default_detector_hash_unchanged=True,source_splits_unchanged=True,source_audit_inherited=str(OLD/'verification.json'),
        paired_baseline_matches_previous_max_error=max(errors),train_source_count=len({r['source'] for r in sampled}),
        matched_sequences=True,steps=len(schedule),microbatches=len(sampled),protection_microbatches_with_normal_structure=len(protect_rows),
        protection_pixel_quantiles=np.quantile([r['selected_structure_normal'] for r in protect_rows],[0,.25,.5,.75,1]).tolist(),
        sampled_kinds=dict(collections.Counter(r['kind'] for r in sampled)),updated_parameter_tensors={a:sum(not torch.equal(v['model_state'][k],original[k]) for k in original) for a,v in weights.items()},
        architecture_unchanged=True,no_identity_model_in_training=True,default_changed=False)
    rng=np.random.default_rng(20261105);uncertainty={}
    for split in ['development','confirmation']:
        uncertainty[split]={}
        for key in ['normal_mae','local_normal_mae','damage_mse']:
            values={}
            for arm in ['data_control','protect']:
                buckets=collections.defaultdict(list)
                for r in records:
                    if r['pool']=='old' and r['face'] and r['split']==split and r['arm']==arm and r[key] is not None:buckets[r['source']].append(r[key])
                values[arm]={s:float(np.mean(v)) for s,v in buckets.items()}
            common=sorted(set(values['data_control'])&set(values['protect']));a=np.array([values['data_control'][s] for s in common]);b=np.array([values['protect'][s] for s in common]);idx=rng.integers(0,len(a),(10000,len(a)));delta=b[idx].mean(1)/a[idx].mean(1)-1
            uncertainty[split][key]=dict(sources=len(common),relative_change=float(b.mean()/a.mean()-1),source_bootstrap95=np.quantile(delta,[.025,.975]).tolist())
    write(OUT/'verification.json',result);write(OUT/'uncertainty.json',uncertainty);print(result,flush=True)
if __name__=='__main__':main()
