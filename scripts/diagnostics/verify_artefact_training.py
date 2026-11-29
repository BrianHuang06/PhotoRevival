"""Independently verify saved real-label training evaluation, without inference."""
from pathlib import Path
import json, hashlib, re
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/evaluations/artefact_real_training_20261103'
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

p = read(OUT / 'protocol.json')
train = {r['review_id'] for r in p['train']}
val = {r['review_id'] for r in p['validation']}
assert len(train) == 97 and len(val) == 33 and not train & val
assert not {r['image_sha256'] for r in p['train']} & {r['image_sha256'] for r in p['validation']}
assert all(not (set(g) & train and set(g) & val) for g in p['groups'])
assert sha(ROOT / 'scripts/training/train_artefact_real.py') == p['runner_sha256']
cfg = read(OUT / 'trained/detector.json')
assert sha(Path(cfg['checkpoint'])) == cfg['checkpoint_sha256']
assert sha(OUT / 'protocol.json') == cfg['protocol_sha256']
assert sha(Path(p['repair_checkpoint'])) == p['repair_sha256']
totals = {a: dict(tp=0, fp=0, fn=0, clean=0, clean_changed=0, text_selected=0, text_pixels=0) for a in ['baseline', 'trained010', 'trained050']}
for row in p['validation']:
    folder = OUT / 'validation' / row['review_id']
    old = ROOT / 'artifacts/evaluations/artefact_current_20261103/images' / row['id']
    assert sha(ROOT / row['image']) == row['image_sha256']
    assert sha(ROOT / row['annotation']) == row['annotation_sha256']
    a = np.array(Image.open(ROOT / row['image']).convert('RGB'))
    g = np.array(Image.open(ROOT / row['annotation']))
    target, clean, text = np.isin(g, p['targets']), g == 0, np.isin(g, [8, 11])
    rec = read(folder / 'record.json')['metrics']
    for arm in totals:
        mask = np.array(Image.open(old / 'mask.png' if arm == 'baseline' else folder / (arm + '_mask.png'))) > 0
        repair = np.array(Image.open(old / 'own_A.png' if arm == 'baseline' else folder / (arm + '.png')))
        assert mask.shape == g.shape and repair.shape == a.shape
        changed = np.any(repair != a, axis=2)
        assert not changed[~mask].any()
        values = dict(tp=int((mask & target).sum()), fp=int((mask & clean).sum()), fn=int((~mask & target).sum()), clean=int(clean.sum()), clean_changed=int((clean & changed).sum()), text_selected=int((mask & text).sum()), text_pixels=int(text.sum()))
        assert all(rec[arm][k] == v for k, v in values.items())
        for k, v in values.items(): totals[arm][k] += v
        for c in p['targets']:
            assert rec[arm]['classes'][str(c)] == dict(pixels=int((g == c).sum()), detected=int((mask & (g == c)).sum()))
    print('verified', row['review_id'], flush=True)
summary = read(OUT / 'summary.json')
assert all(summary[a][k] == v for a, values in totals.items() for k, v in values.items())
for page in ['index.html', 'reviewed.html']:
    if (OUT / page).exists():
        for path in re.findall(r'(?:href|src)="([^"]+)"', (OUT / page).read_text(encoding='utf-8')):
            assert (OUT / path).is_file(), path
result = dict(passed=True, validation_photos=33, train_photos=97, checks=['split and perceptual groups disjoint', 'runner, protocol, checkpoint and source hashes', 'all saved mask metrics independently recomputed', 'no repair edits outside automatic mask', 'gallery file links'], limits=p['limits'])
(OUT / 'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print('ALL VERIFIED', flush=True)
