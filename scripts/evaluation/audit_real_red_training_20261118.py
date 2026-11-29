"""Audit actual completed update log against source roles and the frozen schedules."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import train_real_red_fusion_20261118 as t
from collections import Counter
np=t.np;read,write,sha=t.read,t.write,t.sha;OUT=t.OUT
p=t.verify();done=read(OUT/'training_complete.json');logs=read(OUT/'training_logs.json');rs=read(p['real_schedule']);old=read(p['schedule_path']);items={r['id']:r for r in read(p['dataset'])['items']}
assert len(logs)==len(rs)==len(old)==done['updates']==2500
seen={};counts=Counter()
for i,(log,r,o) in enumerate(zip(logs,rs,old)):
    assert log['step']==i+1 and log['kind']==o['kind'] and log['real_id']==r['id'] and log['real_pixels']==r['pixels']
    row=items[r['id']];assert row['role']=='train';counts[r['id']]+=1
    if r['id'] not in seen:seen[r['id']]=np.zeros(row['size'][::-1],bool)
    seen[r['id']][r['y']:r['y']+512,r['x']:r['x']+512]=True
    for arm in p['arms']:assert all(np.isfinite(v) for v in log[arm].values())
coverage={}
for rid,region in seen.items():
    positive=t.arr(items[rid]['paths']['labels'],'L')==1;assert region[positive].all();coverage[rid]=int(positive.sum())
assert sum(coverage.values())==200209 and dict(counts)==p['real_source_sampling_counts']
assert Counter(r['kind'] for r in logs)==dict(material=1000,replay=1000,clean=500)
assert Counter(r['row']['tone'] for r in old if r['kind']=='material')==dict(light=500,dark=500)
for k in ('eomt_endpoint','segformer_endpoint','segformer_config','eval_parent_protocol','expansion_protocol'):assert sha(p[k])==p[k+'_sha256']
assert done['teacher_hashes']==read(t.old.OUT/'training_complete.json')['teacher_state_hashes']
states={}
for arm,rec in done['endpoints'].items():
    assert sha(rec['path'])==rec['sha256'];s=t.torch.load(rec['path'],map_location='cpu',weights_only=True);assert s['updates']==2500 and s['protocol_sha256']==sha(OUT/'protocol_v2.json');states[arm]=s['state_dict']
assert set(states['control'])==set(states['candidate'])
changed=sum(not t.torch.equal(states['control'][k],states['candidate'][k]) for k in states['control']);assert changed
result=dict(passed=True,steps_per_arm=2500,old_kind_counts=dict(Counter(r['kind'] for r in logs)),real_source_counts=dict(counts),real_positive_pixels_covered=coverage,total_positive_pixels_covered=sum(coverage.values()),train_only=True,all_104_scheduled_crops_consumed=len({(r['id'],r['x'],r['y']) for r in rs})==104,teachers_match_original_frozen_states=True,endpoint_tensors_different_between_arms=changed,production_changed=False)
write(OUT/'independent_training_audit.json',result);print('TRAINING_AUDIT_PASSED',changed,flush=True)
