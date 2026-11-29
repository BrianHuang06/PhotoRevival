from pathlib import Path
import sys,re
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training.train_targeted_pairs_20261103 import OUT,OLD,DATA,read,write,sha
from photo_revival.current_restoration import CONFIG,HEAD
from scripts.evaluation.evaluate_single_multiscale_20261103 import rgb
import numpy as np
from PIL import Image

def main():
    p=read(OUT/'protocol.json');e=read(OUT/'evaluation_protocol.json');c=read(OUT/'trained/detector.json')
    assert sha(CONFIG)==e['baseline_config_sha256']==p['initial_config_sha256'];assert sha(HEAD)==e['A_sha256']==p['repair_sha256']
    assert sha(c['checkpoint'])==c['checkpoint_sha256'];assert sha(OUT/'protocol.json')==c['protocol_sha256']==e['protocol_sha256']
    assert sha(OUT/'trained/detector.json')==e['config_sha256'];assert sha(OLD/'trained/detector.json')==e['before_config_sha256']
    for key,path in [('runner_sha256','scripts/training/train_targeted_pairs_20261103.py'),('training_engine_sha256','scripts/training/train_single_multiscale_20261103.py'),('expanded_engine_sha256','scripts/training/train_expanded_normals_20261103.py')]:assert sha(ROOT/path)==p[key]
    assert sha(ROOT/'scripts/evaluation/evaluate_targeted_pairs_20261103.py')==e['runner_sha256']
    assert sha(DATA/'manifest.json')==p['targeted_manifest_sha256'];assert sha(DATA/'protocol.json')==p['targeted_protocol_sha256']
    train_sources={r['source_id'] for r in p['targeted_train_samples']};dev_sources={r['source_id'] for r in p['targeted_development']}
    assert not train_sources&dev_sources
    for r in read(OUT/'mining.json')['records']:assert r['source_id'] not in {f'lrp_img{n}.jpg' for n in dev_sources}
    assert not any(r['real_train_near_matches'] for r in read(OUT/'development_overlap_check.json'))
    for r in p['targeted_train_samples']+p['targeted_development']:
        assert sha(DATA/r['image'])==r['image_sha256'];assert sha(DATA/r['labels'])==r['labels_sha256']
    total=0
    for split,rows in [('images',p['comparison']),('validation',p['validation'])]:
        for row in rows:
            rid=row['id'] if split=='images' else row['review_id'];f=OUT/split/rid;record=read(f/'record.json')
            source=row['path'] if split=='images' else ROOT/row['image'];assert sha(source)==(row['sha256'] if split=='images' else row['image_sha256'])
            a=rgb(source)
            for name,r in record['arms'].items():
                mp=f/(name+'_mask.png');rp=f/(name+'_A.png');assert sha(mp)==r['mask_sha256'];assert sha(rp)==r['repair_sha256']
                m=np.array(Image.open(mp));repair=rgb(rp);assert m.shape==a.shape[:2] and repair.shape==a.shape
                changed=np.any(a!=repair,axis=2);assert not changed[m==0].any();assert int(changed.sum())==r['changed_pixels'];total+=1
    links=0
    for f in OUT.glob('*.html'):
        for link in re.findall(r'(?:href|src)="([^"]+)"',f.read_text(encoding='utf-8')):
            if link.startswith(('http:','https:','#','data:')):continue
            assert (f.parent/link.split('#')[0]).is_file(),link;links+=1
    t=read(OUT/'training.json');assert t['steps']==1800 and t['export_reload_max_error']==0 and not t['auxiliary_head_exported']
    v=dict(historical_photos=36,labelled_validation_photos=33,verified_repairs=total,links=links,default_unchanged=True,targeted_source_split_verified=True,source_hashes_verified=True,mask_only_writeback=True,single_detector_export=True,visual_review=read(OUT/'visual_review.json')['status'])
    write(OUT/'verification.json',v);completion=read(OUT/'completion.json');completion.update(verification='passed',visual_review=v['visual_review']);write(OUT/'completion.json',completion);print(v)

if __name__=='__main__':main()
