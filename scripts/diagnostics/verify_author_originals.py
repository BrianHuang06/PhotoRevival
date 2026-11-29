"""Validate saved same-A comparisons and masks without rerunning inference."""
from pathlib import Path
import json,hashlib,re
import numpy as np
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/author_eomt_originals_20261103'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(OUT/'protocol.json');assert len(p['items'])==24
assert len({r['sha256'] for r in p['items']})==24
assert sha(ROOT/'scripts/evaluation/evaluate_author_originals.py')==p['runner_sha256']
assert sha(ROOT/'scripts/evaluation/infer_author_eomt.py')==p['author_runner_sha256']
assert sha(p['baseline_config'])==p['baseline_config_sha256']
assert sha(read(p['baseline_config'])['checkpoint'])==p['baseline_checkpoint_sha256']
assert sha(p['A_checkpoint'])==p['A_sha256']
assert read(OUT/'geometry_verification.json')['passed']
for row in p['items']:
    f=OUT/'images'/row['id'];assert sha(row['path'])==row['sha256']
    with Image.open(row['path']) as im:a=np.array(ImageOps.exif_transpose(im).convert('RGB'))
    assert np.array_equal(a,np.array(Image.open(f/'original.png')))
    pred=np.array(Image.open(f/'author_classes.png'));assert pred.shape==a.shape[:2]
    auth=np.array(Image.open(f/'author_mask.png'))
    assert np.array_equal(auth,np.isin(pred,p['repair_class_ids']).astype(np.uint8)*255)
    assert not (auth[np.isin(pred,p['excluded_repair_class_ids'])]>0).any()
    det=read(f/'author_detection.json');assert sha(f/'author_classes.png')==det['classes_sha256'] and sha(f/'author_mask.png')==det['mask_sha256']
    for arm in ['baseline','author']:
        record=read(f/(arm+'.json'));mask=np.array(Image.open(f/(arm+'_mask.png')));repaired=np.array(Image.open(f/(arm+'_A.png')))
        assert mask.shape==a.shape[:2] and repaired.shape==a.shape
        changed=np.any(repaired!=a,axis=2)
        assert not changed[mask==0].any()
        assert int(changed.sum())==record['changed_pixels']
        assert float((mask>0).mean())==record['mask_fraction']
        assert sha(f/(arm+'_mask.png'))==record['mask_sha256'] and sha(f/(arm+'_A.png'))==record['repair_sha256']
    print('VERIFIED',row['id'],flush=True)
links=0
for name in ['index.html','reviewed.html']:
    for link in re.findall(r'(?:href|src)="([^"]+)"',(OUT/name).read_text(encoding='utf-8')):
        assert (OUT/link).is_file(),link;links+=1
result=dict(passed=True,photos=24,links=links,checks=['source and runtime/checkpoint hashes','same A checkpoint','saved original equals decoded input','author repair mask exactly matches permitted predicted classes','both pipelines write only inside their own automatic masks','output metrics and hashes','all report links','portrait/landscape/square padding coordinate test'],no_ground_truth_accuracy_claim=True)
(OUT/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('ALL VERIFIED',flush=True)
