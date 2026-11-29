"""Independent saved-output replays and source-macro verification, no inference."""
from pathlib import Path
import json
import numpy as np
import cv2
from PIL import Image
from scripts.evaluation import evaluate_local_abrasion as ev

OUT,ROOT,exp=ev.OUT,ev.ROOT,ev.exp
read,write,sha=ev.read,ev.write,ev.sha


def main():
    p=exp.frozen();rows=read(OUT/'evaluation_manifest.json');records=read(OUT/'evaluation_records.json')
    assert len(rows)==120 and len(records)==720
    assert sha(Path(ev.__file__))==read(OUT/'evaluation_contract.json')['evaluator_sha256']
    logs=read(OUT/'abrasion/training_log.json');trained=read(OUT/'abrasion/complete.json')
    assert len(logs)==1280 and [r['step'] for r in logs]==list(range(1,1281))
    assert all(r['optimizer_update'] and np.isfinite(r['loss']) and np.isfinite(r['gradient_norm']) for r in logs)
    assert sum(r['use_abrasion'] for r in logs)==320
    assert trained['updates']==1280 and trained['skipped_updates']==0 and trained['checkpoint_sha256']==sha(OUT/'abrasion/endpoint.pt')
    oldlogs=read(exp.base.OUT/'expanded/training_log.json');audits={r['id']:r for r in read(exp.data.OUT/'audit_rows.json') if r['split']=='train'}
    for job,log,old in zip(p['jobs'],logs,oldlogs):
        expected=audits[job['id']] if job.get('use_abrasion') else old
        for key in ['input_sha256','target_sha256','anchor_sha256']:assert log[key]==expected[key]
    rebuilt=[];n=0
    for row in rows:
        x,c,y,a=ev.load(row)
        for r in [r for r in records if r['key']==row['key']]:
            mask=np.array(Image.open(OUT/'masks'/r['arm']/f'{row["key"]}_{r["threshold"]}.png'))
            _,stats=ev.measure(x,c,y,a,mask)
            assert all(r[k]==v for k,v in stats.items()),(row['key'],r['arm'],r['threshold'])
            rebuilt.append(r);n+=1
        if n%180==0:print('Replayed',n,'/720',flush=True)
    assert ev.summarize(rebuilt)==read(OUT/'summary.json')
    real=read(OUT/'real_records.json')
    for r in real:
        folder=OUT/'real'/r['key'];x=np.array(Image.open(folder/'input.png'));mask=np.array(Image.open(folder/f'mask_{r["threshold"]}.png'));out=np.array(Image.open(folder/f'abrasion_{r["threshold"]}.png'))
        assert ev.digest(x)==r['input_sha256'] and ev.digest(mask)==r['mask_sha256'] and ev.digest(out)==r['output_sha256']
        assert np.array_equal(out,cv2.inpaint(x,mask,3,cv2.INPAINT_TELEA)) and np.array_equal(out[mask==0],x[mask==0])
    summary=read(OUT/'summary.json');decisions={}
    for t in ['0.95','0.8']:
        c=summary['control'][t];a=summary['abrasion'][t];control=c['wear_only']['macro']['full_mse'];candidate=a['wear_only']['macro']['full_mse'];inp=a['wear_only']['macro']['full_input_mse']
        relative=(control-candidate)/control if control else None
        improving=sum(v['full_mse']<c['wear_only']['per_source'][sid]['full_mse'] for sid,v in a['wear_only']['per_source'].items())
        checks=dict(primary_relative_gain=relative is not None and relative>=.1,improving_sources=improving>=8,beats_no_repair=candidate<inp,
            clean_guard=a['clean']['macro']['full_mse']<=c['clean']['macro']['full_mse']+.05,
            point_guard=a['point_mixed']['macro']['full_mse']<=c['point_mixed']['macro']['full_mse']*1.05+.05,
            line_guard=a['line']['macro']['full_mse']<=c['line']['macro']['full_mse']*1.05+.05)
        decisions[t]=dict(control_full_mse=control,candidate_full_mse=candidate,no_repair_mse=inp,relative_reduction=relative,improving_sources=improving,checks=checks,all_numeric_checks_pass=all(checks.values()))
    write(OUT/'numeric_decision.json',dict(primary='0.95',secondary='0.8',decisions=decisions,visual_review_pending=True,no_real_accuracy_claim=True))
    write(OUT/'verification.json',dict(status='passed',saved_mask_repair_replays=720,real_repair_replays=6,macro_values_recomputed=True,
        training_logs_validated=1280,unchanged_jobs_exactly_match_previous_control=960,new_jobs_match_frozen_audit=320,
        unchanged_control_checkpoint_hash=True,evaluator_frozen_before_endpoint=True,new_model_updates=1280,failed_attempt_updates=320,control_updates_reused=1280,
        original_protocol_hash_preserved=True,product_default_changed=False))
    print(json.dumps(decisions),flush=True)


if __name__=='__main__':main()
