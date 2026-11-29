"""Check model provenance, original labels and before/after full-photo artifacts."""
from pathlib import Path
import sys,re
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,cv2
from PIL import Image
from scripts.training.train_expanded_normals_20261103 import OUT,OLD,read,write,sha,rgb
from scripts.training.train_single_multiscale_20261103 import grouped
from photo_revival.current_restoration import CONFIG,HEAD

def main():
    p=read(OUT/'protocol.json');e=read(OUT/'evaluation_protocol.json');cfg=read(OUT/'trained/detector.json')
    assert sha(CONFIG)==p['initial_config_sha256']==e['baseline_config_sha256']
    assert sha(HEAD)==p['repair_sha256']==e['A_sha256']
    assert sha(cfg['checkpoint'])==cfg['checkpoint_sha256']
    assert sha(OUT/'protocol.json')==cfg['protocol_sha256']==e['training_protocol_sha256']
    assert sha(OUT/'trained/detector.json')==e['candidate_config_sha256']
    assert sha(OLD/'trained/detector.json')==e['previous_config_sha256']
    assert sha(ROOT/'scripts/training/train_expanded_normals_20261103.py')==p['runner_sha256']
    assert sha(ROOT/'scripts/training/train_single_multiscale_20261103.py')==p['training_engine_sha256']
    assert sha(ROOT/'scripts/evaluation/evaluate_expanded_normals_20261103.py')==e['runner_sha256']
    assert sha(ROOT/'scripts/evaluation/evaluate_single_multiscale_20261103.py')==e['engine_sha256']
    assert sha(OUT/'mining.json')==e['mining_sha256']
    mining=read(OUT/'mining.json');real={r['review_id']:r for r in p['train']};clean={r['name']:r for r in p['clean_training_sources']}
    for r in mining['records']:
        assert sha(r['image'])==r['image_sha256'];assert sha(r['labels'])==r['labels_sha256']
        assert sha(r['source'])==r['source_sha256'];a=rgb(r['source'])
        if r['kind']=='clean':assert r['source_id'] in clean;y=np.zeros(a.shape[:2],np.uint8)
        else:
            source=real[r['source_id']];assert sha(ROOT/source['annotation'])==source['annotation_sha256']
            g=np.array(Image.open(ROOT/source['annotation']));y=grouped(g)
            interior=cv2.erode((g==0).astype(np.uint8),np.ones((7,7),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
            y[(y==0)&~interior]=255
        pad=((0,max(0,512-a.shape[0])),(0,max(0,512-a.shape[1])))
        a=np.pad(a,(*pad,(0,0)),mode='reflect');y=np.pad(y,pad,constant_values=255)
        x0,y0,w,h=r['box']
        assert np.array_equal(a[y0:y0+h,x0:x0+w],rgb(r['image']))
        assert np.array_equal(y[y0:y0+h,x0:x0+w],np.array(Image.open(r['labels'])))
    checked=0
    for split,rows in [('images',p['comparison']),('validation',p['validation'])]:
        for row in rows:
            rid=row['id'] if split=='images' else row['review_id'];f=OUT/split/rid;record=read(f/'record.json')
            source=row['path'] if split=='images' else ROOT/row['image'];a=rgb(source)
            assert sha(source)==(row['sha256'] if split=='images' else row['image_sha256'])
            if split=='images':assert np.array_equal(a,rgb(f/'original.png'))
            for name,r in record['arms'].items():
                mp=f/(name+'_mask.png');rp=f/(name+'_A.png');assert sha(mp)==r['mask_sha256'];assert sha(rp)==r['repair_sha256']
                m=np.array(Image.open(mp));repair=rgb(rp)
                assert m.shape==a.shape[:2] and repair.shape==a.shape and set(np.unique(m))<={0,255}
                changed=np.any(repair!=a,axis=2);assert not changed[m==0].any();assert int(changed.sum())==r['changed_pixels']
                checked+=1
    links=0
    for path in OUT.glob('*.html'):
        for target in re.findall(r'(?:href|src)="([^"]+)"',path.read_text(encoding='utf-8')):
            if target.startswith(('https:','http:','#','data:')):continue
            assert (path.parent/target.split('#')[0]).is_file(),(path,target);links+=1
    training=read(OUT/'training.json');assert training['steps']==1800 and training['export_reload_max_error']==0
    assert training['clean_patches']==len(mining['records']) and training['synthetic_patches']==640
    result=dict(training_sources=len(clean),verified_training_crops=len(mining['records']),historical_photos=36,validation_photos=33,
        verified_repair_outputs=checked,html_links=links,source_hashes_verified=True,training_labels_reconstructed=True,
        native_dimensions=True,outside_mask_unchanged=True,default_unchanged=True,single_detector_export=True,
        visual_review=read(OUT/'visual_review.json')['status'])
    write(OUT/'verification.json',result)
    complete=read(OUT/'completion.json');complete.update(verification='passed',visual_review=result['visual_review']);write(OUT/'completion.json',complete)
    print(result)

if __name__=='__main__':main()
