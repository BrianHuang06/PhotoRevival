"""Check all saved predictions, masks, source integrity and report files."""
from pathlib import Path
import json,hashlib,re
import numpy as np
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/evaluations/author_detection_expanded_20261103'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(OUT/'protocol.json');records=read(OUT/'records.json');assert len(p['items'])==len(records)==91
assert sha(ROOT/'scripts/evaluation/author_detection_expanded.py')==p['runner_sha256']
assert sha(ROOT/'scripts/evaluation/infer_author_eomt.py')==p['shared_inference_sha256']
cached=0
for row,r in zip(p['items'],records):
    assert row['id']==r['id'];assert sha(row['path'])==row['sha256']==r['source_sha256']
    f=OUT/'images'/row['id'];pred=np.array(Image.open(f/'classes.png'));mask=np.array(Image.open(f/'scratch_mask.png'))
    with Image.open(row['path']) as im:im=ImageOps.exif_transpose(im);size=im.size
    assert pred.shape==mask.shape==(size[1],size[0])
    assert pred.max()<=16 and np.array_equal(mask,(pred==4).astype(np.uint8)*255)
    assert np.bincount(pred.ravel(),minlength=17).tolist()==r['class_pixels']
    assert r['scratch_fraction']==float((pred==4).mean())
    assert sha(f/'classes.png')==r['classes_sha256'] and sha(f/'scratch_mask.png')==r['scratch_mask_sha256']
    if r['cached_from']:
        assert sha(Path(r['cached_from'])/'author_classes.png')==r['classes_sha256'];cached+=1
    for name in ['original.jpg','scratch_overlay.jpg','damage_overlay.jpg']:
        with Image.open(f/name) as im:assert im.size==size;im.verify()
    for name in ['comparison.jpg','scratch_comparison.jpg','damage_comparison.jpg']:
        with Image.open(f/name) as im:im.verify()
assert cached==24
links=0
for name in ['index.html','reviewed.html']:
    for link in re.findall(r'(?:href|src)="([^"]+)"',(OUT/name).read_text(encoding='utf-8')):
        assert (OUT/link).is_file(),link;links+=1
result=dict(passed=True,photos=91,new_inference=67,cached_predictions_verified=24,local_links=links,checks=['all source hashes unchanged','frozen inference implementation hashes','native output geometry','Scratch-only masks equal class 4 exactly','class counts recomputed','prediction cache exact hashes','all saved images decode','all local HTML links resolve'],restoration=False,annotations_are='automatic model predictions only')
(OUT/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)
