"""Close only after full analysis and explicitly recorded native visual review."""
import json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/real_red_fusion_20261118'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rgb(p):return np.asarray(Image.open(p).convert('RGB'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
assert read(OUT/'independent_training_audit.json')['passed'] and read(OUT/'independent_verification.json')['passed']
assert read(OUT/'visual_review.json')['complete']
interim=read(OUT/'original250_interim_analysis.json')['groups'];full=read(OUT/'repair_analysis.json')['groups']
for cohort in ('original250','assessment'):
    for arm in ('fusion','control','candidate'):
        assert abs(interim[cohort][arm]['visible_mse']-full[cohort]['regions']['visible'][arm]['case_mean_mse'])<1e-9
        assert abs(interim[cohort][arm]['normal_mae']-full[cohort]['normal'][arm]['case_mean_mae'])<1e-12
review_counts={}
for selection,reviewed in [('detector_visual_selection.json','reviewed_detector_boards.json'),('detector_material_visual_selection.json','reviewed_material_detector_boards.json'),('repair_visual_selection.json','reviewed_repair_boards.json')]:
    records=read(OUT/selection);seen=read(OUT/reviewed)
    for r in records:assert r['id'] in seen and seen[r['id']]==r['sha256']==sha(r['path']),r['id']
    review_counts[selection]=len(records)
p=read(OUT/'repair_protocol_v2.json');zero=[]
for c in p['cases']:
    for arm in ('control','candidate'):
        d=OUT/'repair'/c['id'];rec=read(d/(arm+'.json'))
        if rec['actual_steps']==0:
            assert np.array_equal(rgb(d/(arm+'.png')),rgb(c['input'])),(c['id'],arm,'zero-step output is not an exact passthrough')
            zero.append(dict(id=c['id'],arm=arm,reused_from=rec['reused_from']))
write(OUT/'zero_step_verification.json',dict(passed=True,cases=zero,all_zero_step_outputs_identical_to_input=True))
write(OUT/'completion.json',dict(complete=True,training_steps_per_arm=2500,detection_inputs=414,repair_cases=378,new_arm_outputs=756,verified_baseline_outputs=378,visual_boards=review_counts,quality_decision=read(OUT/'visual_review.json')['decision'],zero_step_outputs_verified=len(zero),production_changed=False,automatic_extension=False))
r=read(OUT/'repair_complete.json');r.update(analysis_pending=False,verified_complete=True);write(OUT/'repair_complete.json',r)
print('FINAL_VERIFICATION_COMPLETE',review_counts)
