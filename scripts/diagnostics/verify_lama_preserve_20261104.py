"""Audit data provenance, fixed masks, full-size outputs, and default preservation."""
from pathlib import Path
import sys,argparse,re
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from PIL import Image,ImageOps
from photo_revival.lama_preserve_research import OUT,OLD,BASE,BASE_SHA,sha,read,write
from photo_revival.current_restoration import CONFIG,HEAD
from scripts.training.train_artefact_real import fingerprints

def source_audit():
    p=read(OUT/'protocol.json');mining=read(OLD/'mining.json')['records']
    paths={r['source_id']:r['source'] for r in mining if r['kind']=='real'}
    for sid in p['train_source_ids']+p['development_source_ids']:
        if sid.startswith('clean_'):paths[sid]=str(ROOT/'data/datasets/03_Synthetic_Dataset/Train_GT_Clean'/('lrp_img'+sid[6:]+'.jpg'))
    fp={k:fingerprints({'image':v}) for k,v in paths.items()}
    near=[]
    for a in p['train_source_ids']:
        for b in p['development_source_ids']:
            distance=min((x^y).bit_count() for x in fp[a] for y in fp[b])
            if distance<=10:near.append(dict(train=a,development=b,distance=distance))
    comparisons=[(r['id'],r['path']) for r in p['comparison']]+[(r['review_id'],str(ROOT/r['image'])) for r in p['validation']]
    evalfp={k:fingerprints({'image':v}) for k,v in comparisons};leaks=[]
    for a in p['train_source_ids']:
        for b,values in evalfp.items():
            distance=min((x^y).bit_count() for x in fp[a] for y in values)
            if distance<=10:leaks.append(dict(train=a,evaluation=b,distance=distance))
    result=dict(train_sources=len(p['train_source_ids']),development_sources=len(p['development_source_ids']),
        train_development_near_matches=near,train_evaluation_near_matches=leaks,method='pHash full/inset/mirror Hamming<=10; no guarantee for all near duplicates')
    write(OUT/'source_split_audit.json',result);print(result,flush=True)
    assert not near and not leaks

def final():
    p=read(OUT/'protocol.json');t=read(OUT/'training_protocol.json');e=read(OUT/'evaluation_protocol.json')
    assert sha(BASE)==BASE_SHA;assert sha(CONFIG)==p['detectors'][0]['config_sha256'];assert sha(HEAD)==p['A_sha256']==e['A_sha256']
    for d in p['detectors']:
        assert sha(d['config'])==d['config_sha256'];assert sha(read(d['config'])['checkpoint'])==d['checkpoint_sha256']
    assert sha(OUT/'protocol.json')==t['protocol_sha256']==e['protocol_sha256']
    assert sha(OUT/'manifest.json')==p['manifest_sha256']
    assert sha(ROOT/'scripts/data/prepare_lama_preserve_20261104.py')==p['data_runner_sha256']
    assert sha(ROOT/'scripts/training/train_lama_preserve_20261104.py')==t['runner_sha256']
    assert sha(ROOT/'src/photo_revival/lama_preserve_research.py')==t['implementation_sha256']==e['implementation_sha256']
    assert sha(ROOT/'scripts/evaluation/evaluate_lama_preserve_20261104.py')==e['runner_sha256']
    training=read(OUT/'training.json');assert sha(OUT/'trained/endpoint.pt')==training['checkpoint_sha256']==e['checkpoint_sha256']
    assert training['steps']==1200 and training['reload_max_error']<1e-7
    audit=read(OUT/'source_split_audit.json');assert not audit['train_development_near_matches'] and not audit['train_evaluation_near_matches']
    repairs=0;cases=0
    for f in list((OUT/'images').glob('*/*/record.json'))+list((OUT/'validation').glob('*/*/record.json')):
        r=read(f);assert sha(r['source'])==r['source_sha256'];assert sha(f.parent/'mask.png')==r['mask_sha256']
        with Image.open(r['source']) as im:a=np.array(ImageOps.exif_transpose(im).convert('RGB'))
        mask=np.array(Image.open(f.parent/'mask.png'))
        for name,v in r['outputs'].items():
            image=f.parent/(name+'.png');assert sha(image)==v['sha256'];z=np.array(Image.open(image))
            assert a.shape==z.shape and mask.shape==a.shape[:2];assert not np.any(z[mask==0]!=a[mask==0])
            assert int(np.any(z!=a,2).sum())==v['changed_pixels'];repairs+=1
        cases+=1
    assert cases==105 and repairs==420
    links=0
    for f in OUT.glob('*.html'):
        for link in re.findall(r'(?:src|href)="([^"]+)"',f.read_text(encoding='utf-8')):
            if link.startswith(('http:','https:','#','data:')):continue
            assert (f.parent/link.split('#')[0]).is_file(),link;links+=1
    result=dict(status='passed',mask_cases=cases,repair_files=repairs,links=links,default_unchanged=True,
        native_dimensions=True,outside_mask_unchanged=True,source_split_audited=True,reload_max_error=training['reload_max_error'])
    write(OUT/'verification.json',result);c=read(OUT/'completion.json');c.update(verification='passed',visual_review=read(OUT/'visual_review.json')['status']);write(OUT/'completion.json',c);print(result)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['sources','final']);args=parser.parse_args()
    source_audit() if args.stage=='sources' else final()
