"""Audit existing supervision and reserve source-disjoint development data. No training.

Run audit first, then review full 512 targets and provide review_decisions.json.
The legacy release, historical evaluator and checkpoints are read-only inputs.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
OUT = ROOT / 'artifacts/data/sdxl_supervision_20261110'
RELEASE = ROOT / 'data/work/markedimages_v1/releases/texture_v3_512'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def csvread(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))


def csvwrite(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def image(path):
    with Image.open(path) as im: return np.asarray(ImageOps.exif_transpose(im).convert('RGB')).copy()


def binary(path):
    with Image.open(path) as im: a = np.asarray(im.convert('L'))
    assert np.isin(a, [0, 255]).all(), path
    return a > 0


def regions(automatic, damage, trustworthy):
    """Unknown reference content is excluded, never silently called normal."""
    assert automatic.shape == damage.shape == trustworthy.shape
    return automatic & damage & trustworthy, automatic & ~damage & trustworthy, ~trustworthy


def phash(a):
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    d = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8]
    bits = d > np.median(d.ravel()[1:]); bits[0, 0] = False
    return bits.ravel()


def sheets(rows, prefix):
    # Six exact 512x512 working targets per sheet: no thumbnail-only approval.
    for start in range(0, len(rows), 6):
        group = rows[start:start+6]
        canvas = Image.new('RGB', (1536, 1088), 'white'); draw = ImageDraw.Draw(canvas)
        for i, row in enumerate(group):
            x, y = (i % 3)*512, (i//3)*544
            with Image.open(row['target']) as im: canvas.paste(im.convert('RGB'), (x, y))
            draw.text((x+6, y+514), row['id'], fill='black')
        canvas.save(OUT / f'{prefix}_{start//6+1:02d}.jpg', quality=96)


def audit():
    if (OUT/'audit.json').exists(): raise FileExistsError('Audit already exists; preserve the release')
    OUT.mkdir(parents=True, exist_ok=True)
    rows_path = ROOT/'artifacts/evaluations/realvis_lora_recipe_20261110/train_rows.json'
    rows = read(rows_path)
    manifest = {r['sample_id']: r for r in csvread(RELEASE/'manifest.csv')}
    sources, metrics = {}, []
    target_masks = {r['source']: binary(r['automatic']) for r in rows if r['kind']=='identity'}
    verified = {}
    for i, row in enumerate(rows):
        for key, expected in row['hashes'].items():
            path = row[key]
            if path not in verified: verified[path] = sha(path)
            assert verified[path] == expected, (row['id'], key)
        a, d = binary(row['automatic']), binary(row['damage'])
        clean, inp = image(row['target']), image(row['input'])
        changed = np.max(np.abs(inp.astype(np.int16)-clean.astype(np.int16)), axis=2)>2
        assert not np.any(changed & ~d)
        effective = changed & d
        base = row['id'].split('_light')[0].split('_medium')[0].split('_heavy')[0]
        metadata = read(RELEASE/'metadata'/f'{row["id"]}.json') if row['kind']=='degraded' else {}
        hit, normal = a & effective, a & ~d
        # Diagnostic suspect map, NOT a damage label or an automatic approval.
        suspect = cv2.dilate(target_masks[row['source']].astype(np.uint8), np.ones((9,9), np.uint8))>0
        role = 'identity_reference' if row['kind']=='identity' else ('repair_and_reference' if hit.any() else 'no_effective_repair')
        metric = dict(id=row['id'], source=row['source'], dataset_id=base, kind=row['kind'], role=role,
            level=metadata.get('degradation',{}).get('level','identity'),
            damage_type=metadata.get('degradation',{}).get('operation',{}).get('kind','identity'),
            automatic_pixels=int(a.sum()), alpha_support_pixels=int(d.sum()), effective_damage_pixels=int(effective.sum()),
            selected_alpha_pixels=int((a&d).sum()), selected_effective_pixels=int(hit.sum()),
            reference_only_pixels=int(normal.sum()), missed_effective_pixels=int((effective&~a).sum()),
            effective_recall=float(hit.sum()/effective.sum()) if effective.any() else None,
            target_suspect_fraction=float(suspect.mean()),
            trusted_normal_pixels=0, review_status='pending_pixel_review', eligible_new_training=False,
            input=row['input'],target=row['target'],damage=row['damage'],automatic=row['automatic'])
        metrics.append(metric)
        if row['source'] not in sources:
            m = manifest[row['id']]
            sources[row['source']] = dict(id=base,source=row['source'],content_group=m['content_group'],target=row['target'],
                suspect_fraction=float(suspect.mean()),sha256=sha(row['target']))
        if (i+1)%400==0: print(f'Audited {i+1}/{len(rows)}',flush=True)
    write(OUT/'supervision_inventory.json',metrics); csvwrite(OUT/'supervision_inventory.csv',metrics)
    write(OUT/'training_sources.json',list(sources.values()))
    # Representative starter review: distribute across suspect-coverage ranks.
    ordered=sorted(sources.values(),key=lambda r:(r['suspect_fraction'],r['id']))
    selected=[ordered[int(i)] for i in np.linspace(0,len(ordered)-1,36)]
    write(OUT/'training_review_candidates.json',selected); sheets(selected,'train_review')
    degraded=[r for r in metrics if r['kind']=='degraded']
    summary=dict(rows=len(rows),training_sources=len(sources),degraded_rows=len(degraded),
        alpha_no_hit=sum(r['selected_alpha_pixels']==0 for r in degraded),
        effective_no_hit=sum(r['selected_effective_pixels']==0 for r in degraded),
        role_counts=dict(Counter(r['role'] for r in metrics)),
        unique_files_verified=len(verified),historical_rows_sha256=sha(rows_path),
        threshold='effective injected RGB max difference > 2/255; alpha support retained separately',
        protection_policy='No unreviewed pixel is promoted to trusted normal. Detector-on-reference is a suspect queue only.',
        training_started=False)
    write(OUT/'audit.json',summary); print(json.dumps(summary),flush=True)


def candidates():
    if (OUT/'validation_reservation.json').exists(): raise FileExistsError('Reservation already exists')
    all_rows=csvread(ROOT/'data/work/markedimages_v1/manifest.csv')
    pool=[r for r in all_rows if r['split']=='test' and r['dataset_class']=='clean_near']
    # Search historical execution/report records, not raw source inventories.
    ids={r['dataset_id'] for r in pool}; hits=defaultdict(list)
    pattern=re.compile(r'clean_near_\d{6}')
    scanned=[]
    for folder in ('artifacts/evaluations','artifacts/reviews','docs','data/work'):
        for path in (ROOT/folder).rglob('*'):
            if path.suffix.lower() not in ('.json','.jsonl','.csv','.md'): continue
            if folder=='data/work' and 'markedimages_v1' in path.parts: continue
            if path.stat().st_size>100_000_000: continue
            try: text=path.read_text(encoding='utf-8-sig')
            except (UnicodeError,OSError): continue
            scanned.append(str(path.relative_to(ROOT)))
            for id_ in ids.intersection(pattern.findall(text)): hits[id_].append(str(path.relative_to(ROOT)))
    write(OUT/'historical_reference_scan.json',dict(scanned_files=scanned,prior_id_hits=dict(hits)))
    # User permits reuse/repartitioning. Historical references mean this is
    # development data, never an unseen/blind test; do not hide those references.
    available=list(pool)
    # Balanced deterministic selection by provider/content; no image/result-based selection.
    counts=Counter(); chosen=[]
    while available and len(chosen)<36:
        def key(r):
            meta=json.loads(r['original_index_json']); group=(meta.get('provider',''),meta.get('content_type',''))
            return counts[group],len(hits[r['dataset_id']]),hashlib.sha256(('20261110:'+r['dataset_id']).encode()).hexdigest()
        row=min(available,key=key); available.remove(row); chosen.append(row)
        meta=json.loads(row['original_index_json']); counts[(meta.get('provider',''),meta.get('content_type',''))]+=1
    assert len(chosen)>=12, 'Too few unreferenced sources; inspect exposure evidence'
    from scripts.data.generate_restoration_pairs import fit_target
    prepared=[]
    for r in chosen:
        src=ROOT/'MarkedImages'/r['export_path']; target=OUT/'validation_targets'/f'{r["dataset_id"]}.png'
        target.parent.mkdir(exist_ok=True)
        with Image.open(src) as im: crop,geometry=fit_target(im,512,'crop')
        crop.save(target)
        meta=json.loads(r['original_index_json'])
        prepared.append(dict(id=r['dataset_id'],source=r['source_id'],content_group=r['content_group'],
            original_split='test',split='development_validation',target=str(target),original=str(src),
            original_sha256=sha(src),target_sha256=sha(target),geometry=geometry,
            provider=meta.get('provider',''),content_type=meta.get('content_type',''),
            prior_id_references=hits.get(r['dataset_id'],[]),review_status='pending'))
    write(OUT/'validation_reservation.json',prepared)
    reserve=[dict(id=r['dataset_id'],source=r['source_id'],content_group=r['content_group'],split='test_reserved',
        prior_references=hits.get(r['dataset_id'],[])) for r in pool if r['dataset_id'] not in {x['id'] for x in prepared}]
    write(OUT/'test_reserve.json',reserve)
    write(OUT/'exposure_audit.json',dict(scanned_files=scanned,prior_id_hits=dict(hits),reserved_for_development=len(prepared),remaining_test=len(reserve),
        limits='Text ID reference scan; not proof of no historical exposure under aliases. Source/pixel/pHash checks run before release. All reviewed candidates remain development-only even if rejected.'))
    sheets(prepared,'validation_review')
    print('Validation candidates',len(prepared),'remaining test',len(reserve),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['audit','candidates']);args=parser.parse_args()
    globals()[args.phase]()
