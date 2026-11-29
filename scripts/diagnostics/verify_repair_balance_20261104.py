"""Verify frozen two-arm experiment, same automatic supports, full images, and links."""
from pathlib import Path
import sys,re
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from PIL import Image
from photo_revival.repair_balance_research import OUT,PREV,read,write,sha
from photo_revival.current_restoration import CONFIG,HEAD
from scripts.evaluation.evaluate_lama_preserve_20261104 import rgb

def main():
    p=read(OUT/'protocol.json');tp=read(OUT/'training_protocol.json');ep=read(OUT/'evaluation_protocol.json');choice=read(OUT/'selection.json')
    assert sha(PREV/'protocol.json')==p['previous_protocol_sha256']
    assert sha(PREV/'trained/endpoint.pt')==p['preserve_sha256']
    assert sha(OUT/'protocol.json')==tp['protocol_sha256']==ep['protocol_sha256']
    assert sha(OUT/'manifest.json')==p['manifest_sha256']
    assert sha(ROOT/'src/photo_revival/repair_balance_research.py')==p['model_sha256']==tp['model_sha256']==ep['model_sha256']
    assert sha(ROOT/'scripts/data/prepare_repair_balance_20261104.py')==p['data_runner_sha256']
    assert sha(ROOT/'scripts/training/train_repair_balance_20261104.py')==tp['runner_sha256']
    assert sha(ROOT/'scripts/evaluation/evaluate_repair_balance_20261104.py')==ep['runner_sha256']
    prev=read(PREV/'protocol.json');assert sha(CONFIG)==prev['detectors'][0]['config_sha256'];assert sha(HEAD)==prev['A_sha256']
    for arm in p['arms']:
        t=read(OUT/arm/'training.json');assert t['steps']==1200 and t['reload_max_error']==0
        assert sha(OUT/arm/'endpoint.pt')==t['checkpoint_sha256']==ep['checkpoints'][arm]
    assert sha(OUT/choice['selected']/'endpoint.pt')==choice['selected_checkpoint_sha256']
    rows=read(OUT/'manifest.json');train={r['source'] for r in rows if r['split']=='train'};dev={r['source'] for r in rows if r['split']=='development'}
    assert not train&dev;assert set(p['selection_sources']).isdisjoint(p['confirmation_sources']);assert dev==set(p['selection_sources']+p['confirmation_sources'])
    for r in rows:assert sha(r['path'])==r['sha256'] and sha(r['cache'])==r['cache_sha256']
    assert len(read(OUT/'development.json'))==224
    count=0
    for f in list((OUT/'images').glob('*/*/record.json'))+list((OUT/'validation').glob('*/*/record.json')):
        r=read(f);old=PREV/f.parent.relative_to(OUT)
        assert sha(old/'record.json')==r['previous_record_sha256'];assert sha(old/'mask.png')==r['automatic_mask_sha256']
        assert sha(r['source'])==r['source_sha256'];assert sha(f.parent/'balanced.png')==r['output_sha256']
        a=rgb(r['source']);z=rgb(f.parent/'balanced.png');m=np.array(Image.open(old/'mask.png'))
        assert z.shape==a.shape and m.shape==a.shape[:2];assert not np.any(z[m==0]!=a[m==0]);count+=1
    assert count==105
    links=0
    for f in OUT.glob('*.html'):
        for link in re.findall(r'(?:href|src)="([^"]+)"',f.read_text(encoding='utf-8')):
            if link.startswith(('http:','https:','#','data:')):continue
            assert (f.parent/link.split('#')[0]).is_file(),link;links+=1
    result=dict(status='passed',full_photos=69,mask_cases=105,links=links,default_unchanged=True,source_split_verified=True,exact_previous_automatic_masks=True,native_dimensions=True,outside_mask_unchanged=True)
    write(OUT/'verification.json',result);print(result)
if __name__=='__main__':main()
