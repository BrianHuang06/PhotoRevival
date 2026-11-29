"""Verify complete photos, fixed model provenance and mask-limited writeback."""
from pathlib import Path
import sys,re
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from PIL import Image,ImageOps
from scripts.training.train_single_multiscale_20261103 import OUT,read,write,sha
from photo_revival.current_restoration import CONFIG,HEAD

def rgb(p):
    with Image.open(p) as im:return np.array(ImageOps.exif_transpose(im).convert('RGB'))

def main():
    p=read(OUT/'protocol.json');e=read(OUT/'evaluation_protocol.json');cfg=read(OUT/'trained/detector.json')
    assert sha(CONFIG)==p['initial_config_sha256']==e['baseline_config_sha256']
    assert sha(HEAD)==p['repair_sha256']==e['A_sha256']
    assert sha(cfg['checkpoint'])==cfg['checkpoint_sha256']
    assert sha(OUT/'protocol.json')==cfg['protocol_sha256']==e['training_protocol_sha256']
    assert sha(OUT/'trained/detector.json')==e['candidate_config_sha256']
    assert sha(ROOT/'scripts/evaluation/evaluate_single_multiscale_20261103.py')==e['runner_sha256']
    assert sha(ROOT/'scripts/training/train_single_multiscale_20261103.py')==p['runner_sha256']
    checked=0
    for split,rows in [('images',p['comparison']),('validation',p['validation'])]:
        for row in rows:
            rid=row['id'] if split=='images' else row['review_id'];f=OUT/split/rid;r=read(f/'record.json')
            source=row['path'] if split=='images' else ROOT/row['image'];a=rgb(source)
            assert sha(source)==(row['sha256'] if split=='images' else row['image_sha256'])
            if split=='images':assert np.array_equal(a,rgb(f/'original.png'))
            for name,record in r['arms'].items():
                mp=f/(name+'_mask.png');rp=f/(name+'_A.png')
                assert sha(mp)==record['mask_sha256'];assert sha(rp)==record['repair_sha256']
                m=np.array(Image.open(mp));repair=rgb(rp)
                assert m.shape==a.shape[:2] and repair.shape==a.shape
                assert set(np.unique(m))<={0,255}
                changed=np.any(repair!=a,axis=2)
                assert not changed[m==0].any();assert int(changed.sum())==record['changed_pixels']
                assert abs(float((m>0).mean())-record['mask_fraction'])<1e-12
                checked+=1
    links=0
    for path in OUT.glob('*.html'):
        content=path.read_text(encoding='utf-8')
        for target in re.findall(r'(?:href|src)="([^"]+)"',content):
            if target.startswith(('https:','http:','#','data:')):continue
            assert (path.parent/target.split('#')[0]).is_file(),(path,target);links+=1
    training=read(OUT/'training.json');assert training['steps']==p['steps']==1800
    assert training['export_reload_max_error']==0 and not training['auxiliary_head_exported']
    result=dict(historical_photos=len(p['comparison']),validation_photos=len(p['validation']),verified_repair_outputs=checked,html_links=links,
        source_hashes_verified=True,native_dimensions=True,outside_mask_unchanged=True,default_unchanged=True,single_detector_export_verified=True,
        visual_review=read(OUT/'visual_review.json')['status'])
    write(OUT/'verification.json',result)
    completion=read(OUT/'completion.json');completion['visual_review']=result['visual_review'];completion['verification']='passed';write(OUT/'completion.json',completion)
    print(result)

if __name__=='__main__':main()
