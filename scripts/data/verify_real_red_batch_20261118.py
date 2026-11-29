"""Check exported positive-only labels and provenance independently of the builder."""
from pathlib import Path
import json
import hashlib
import re
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/work/real_red_batch_20261118/v2'
OUT=ROOT/'artifacts/dataset_audits/real_red_batch_20261118/v2'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    d=read(DATA/'dataset.json');screen=read(DATA/'screening.json')['items'];inventory=read(DATA/'inventory.json')['items']
    assert len(screen)==len(inventory)==38
    assert len({r['id'] for r in screen})==38
    assert len({r['source_sha256'] for r in inventory})==38
    samples={r['id']:r for r in d['items']}
    checks=[]
    for r in d['items']:
        for name,digest in r['hashes'].items():
            assert sha(DATA/'samples'/r['id']/name)==digest
        assert sha(r['input'])==r['input_sha256'] and sha(r['source_path'])==r['source_sha256']
        im=np.asarray(Image.open(r['paths']['image']).convert('RGB'))
        assert np.array_equal(im,np.asarray(Image.open(r['input']).convert('RGB')))
        labels=np.asarray(Image.open(r['paths']['labels']))
        scratch=np.asarray(Image.open(r['paths']['scratch']))
        assert set(np.unique(labels))=={1,255}
        assert set(np.unique(scratch))=={0,255}
        assert np.array_equal(labels==1,scratch==255)
        assert int((labels==1).sum())==r['positive_pixels']>0
        full=np.asarray(Image.open(r['paths']['full_labels']))
        x,y=r['crop_origin_xy'];h,w=labels.shape
        assert np.array_equal(full[y:y+h,x:x+w],labels)
        assert int((full==1).sum())==r['positive_pixels']
        assert set(np.unique(full))=={1,255}
        overlay=np.asarray(Image.open(OUT/r['id']/'overlay.png').convert('RGB'))
        assert np.array_equal(overlay[labels!=1],im[labels!=1])
        if r['approved_lineage']:
            ref=np.asarray(Image.open(r['approved_lineage']['mask_path']))>0
            assert np.array_equal(labels==1,ref),r['id']
        checks.append(dict(id=r['id'],passed=True,positive_pixels=r['positive_pixels']))
    assert sum(r['positive_pixels'] for r in checks)==d['positive_pixels']
    for r in screen:
        if r['decision'].startswith('no_positive'):
            assert r['id'] not in samples
            assert not (DATA/'samples'/r['id']).exists()
    # Preserve historical roles; the current real-photo diagnostics are not silently added to training.
    old={r['sample_id']:r for r in read(ROOT/'data/work/real_scratch_assistant_v1_20261022/dataset.json')['items']}
    for r in d['items']:
        if r['id'] in old:assert r['role']==old[r['id']]['partition']
        else:assert r['role']=='existing_real_diagnostic_only'
    role_manifest=dict(scope='Partial positives only; use alongside independently valid negatives; not standalone balanced training data.',roles={})
    for role in d['counts_by_role']:
        role_manifest['roles'][role]=[dict(id=r['id'],source_id=r['source_id'],source_sha256=r['source_sha256'],**r['paths']) for r in d['items'] if r['role']==role]
    write(DATA/'roles.json',role_manifest)
    # Verify gallery links are local existing files.
    links=re.findall(r'(?:href|src)="([^"]+)"',(OUT/'index.html').read_text(encoding='utf-8'))
    assert all((OUT/link).is_file() for link in links)
    result=dict(status='passed',label_values=[1,255],no_normal_labels=True,no_all_unknown_negative_samples=True,
                approved_three_exact=True,source_hashes_unchanged=True,original_coordinate_mapping_passed=True,
                normal_overlay_pixels_unchanged=True,historical_roles_preserved=True,
                near_duplicate_screen=read(DATA/'near_duplicate_screen.json'),
                gallery_links_checked=len(links),items=checks,
                scope='Data integrity checks; no independent semantic annotation accuracy measurement.')
    write(DATA/'verification.json',result)
    print(json.dumps(dict(status='passed',images=len(checks),pixels=d['positive_pixels'],links=len(links)),ensure_ascii=False))

if __name__=='__main__':main()
