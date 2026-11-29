"""Check source isolation, frozen inputs and full-photo output integrity."""
from pathlib import Path
import sys,collections,re
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch,cv2
from PIL import Image,ImageOps
from photo_revival.scope_refiner_research import OUT,read,write,sha,load,load_repair,repair,score_image,BASE
from photo_revival.current_restoration import CONFIG,HEAD,CurrentRestorationPipeline

def main():
    p=read(OUT/'protocol.json');tp=read(OUT/'training_protocol.json');ep=read(OUT/'evaluation_protocol.json');tr=read(OUT/'training.json');s=read(OUT/'selection.json');checks=[]
    for path,expected in [
        (OUT/'source_split.json',p['source_split_sha256']),
        (OUT/'manifest.json',p['manifest_sha256']),
        (ROOT/'scripts/data/prepare_scope_refiner_20261104.py',p['data_script_sha256']),
        (ROOT/'scripts/data/finalize_scope_review_20261104.py',p['finalizer_sha256']),
        (OUT/'visual_data_review.json',p['visual_review_sha256']),
        (ROOT/'src/photo_revival/scope_refiner_research.py',p['model_sha256']),
        (ROOT/'scripts/training/train_scope_refiner_20261104.py',tp['script_sha256']),
        (ROOT/'scripts/evaluation/evaluate_scope_refiner_20261104.py',ep['script_sha256']),
        (OUT/'protocol.json',tp['protocol_sha256']),
        (OUT/'protocol.json',ep['protocol_sha256']),
        (p['detector_config'],p['detector_config_sha256']),
        (BASE,p['repair_base_sha256']),
        (OUT/'trained/endpoint.pt',tr['checkpoint_sha256']),
        (OUT/'trained/endpoint.pt',ep['checkpoint_sha256']),
        (OUT/'trained/endpoint.pt',s['checkpoint_sha256'])]:
        assert sha(path)==expected,str(path)
    dc=read(p['detector_config']);assert sha(dc['checkpoint'])==p['detector_checkpoint_sha256']
    assert tr['steps']==3600 and tr['reload_max_error']<1e-6
    checks.append('Frozen data, model, training, evaluation and checkpoint hashes match; 3600 steps and exact reload verified.')
    rows=read(OUT/'manifest.json');bg=read(OUT/'backgrounds.json');sets={k:{r['source'] for r in rows if r['split']==k} for k in ['train','development','test']}
    assert {k:len(v) for k,v in sets.items()}==p['source_counts']
    assert not(sets['train']&sets['development'] or sets['train']&sets['test'] or sets['development']&sets['test'])
    assert sum(r['split']=='train' for r in rows)==1567
    grouped={k:{x for r in bg if r['split']==k for x in r['group_members']} for k in sets}
    assert not(grouped['train']&grouped['test'] or grouped['train']&grouped['development'] or grouped['test']&grouped['development'])
    assert all(r['original_split']=='train' for r in bg if r['split']=='train')
    excluded=read(OUT/'visual_data_review.json')['excluded'];assert not(sets['train']&set(excluded))
    assert len({r['source'] for r in rows if r['split']=='train' and r['kind']=='wide_white'})==294
    realsets={k:{r['image_sha256'] for r in p['real_'+k]} for k in sets}
    assert [len(realsets[k]) for k in ['train','development','test']]==[97,16,17]
    assert not(realsets['train']&realsets['test'] or realsets['train']&realsets['development'] or realsets['test']&realsets['development'])
    for r in rows:
        assert sha(r['path'])==r['sha256'],r['id']
        if 'reference_sha256' in r:assert sha(r['reference'])==r['reference_sha256']
    for r in bg:assert sha(r['path'])==r['sha256'] and sha(r['crop_path'])==r['crop_sha256']
    checks.append('Manifest 1567 training samples / 422 source IDs; background groups and ARTeFACT original hashes separated across splits; every stored sample hash checked.')
    assert s['chosen_before_test'] and s['threshold'] in p['thresholds']
    dev=read(OUT/'development_detection.json');test=read(OUT/'test_detection.json');paired=read(OUT/'test_repair.json')
    assert len(dev['records'])==136 and len(test['records'])==167 and len(paired['records'])==150
    assert len({r['source'] for r in paired['records']})==50
    assert {r['id'] for r in paired['records']}=={r['id'] for r in rows if r['split']=='test'}
    for r in test['records']:assert set(r['counts'])=={'old',str(s['threshold'])}
    assert (OUT/'selection.json').stat().st_mtime<=(OUT/'test_detection.json').stat().st_mtime
    checks.append('Threshold frozen on development; test includes 150 pairs from 50 sources and 17 real annotated photos.')
    expected={'images':{r['id'] for r in p['historical']},'validation':{r['review_id'] for r in p['real_validation']},'fresh':{r['id'] for r in ep['fresh_full_sources']}}
    assert len(expected['fresh'])==12 and expected['fresh']<=sets['test']
    seen=0
    for split,ids in expected.items():
        files=list((OUT/split).glob('*/record.json'));assert {read(f)['id'] for f in files}==ids
        for f in files:
            r=read(f);folder=f.parent
            assert sha(r['source'])==r['source_sha256']
            for name,key in [('restored.png','output_sha256'),('mask.png','mask_sha256'),('old_mask.png','old_mask_sha256')]:assert sha(folder/name)==r[key]
            with Image.open(r['source']) as im:a=np.array(ImageOps.exif_transpose(im).convert('RGB'))
            z=np.array(Image.open(folder/'restored.png'));m=np.array(Image.open(folder/'mask.png'))
            assert z.shape==a.shape and m.shape==a.shape[:2]
            assert np.array_equal(z[m==0],a[m==0]) and r['outside_mask_changes']==0
            assert r['threshold']==s['threshold'];seen+=1
    assert seen==81
    checks.append('All 81 full-photo sources, outputs, masks, dimensions and exact preservation outside each new mask verified.')
    default=read(CONFIG);assert sha(default['checkpoint'])=='df7d8c152969399ebdfd5b23843ddbedd0ad02412f50d603a1fe9ef03cf8ec84'
    assert sha(HEAD)=='cf6dd160a33ca1232304a12d13c2fa110a0c2971319a21a1942e2350b0d596d0'
    def forbidden(*args,**kwargs):raise AssertionError('Telea or production repair called by experimental branch')
    old=cv2.inpaint;oldrepair=CurrentRestorationPipeline.repair
    cv2.inpaint=forbidden;CurrentRestorationPipeline.repair=forbidden
    try:
        torch.set_num_threads(4);cv2.setNumThreads(1)
        row=next(r for r in rows if r['split']=='test')
        with np.load(row['path']) as z:a=z['image'];score=z['score'].astype(np.float32)
        model=load();m=(score_image(model,a,score)>=s['threshold']).astype(np.uint8)*255
        result=repair(load_repair(),a,m);assert result.shape==a.shape
    finally:cv2.inpaint=old;CurrentRestorationPipeline.repair=oldrepair
    checks.append('Production detector/A hashes unchanged; no-Telea branch executed successfully with Telea and production repair explicitly blocked.')
    for page in OUT.glob('*.html'):
        for link in re.findall(r'(?:href|src)="([^"]+)"',page.read_text(encoding='utf8')):
            if not link.startswith(('http:','https:','#','data:')):assert (page.parent/link).is_file(),link
    assert read(OUT/'visual_review.json')['cases']
    checks.append('Local gallery links exist; visual review is explicitly limited to listed cases.')
    write(OUT/'verification.json',dict(passed=True,checks=checks,limitations='Source IDs/pHash groups are an approximate duplicate screen, not proof of global independence. Verification passing does not mean the restoration quality passed.'))
    done=read(OUT/'completion.json');done['verification']='passed';write(OUT/'completion.json',done)
    print('VERIFIED',seen,'full photos;',len(checks),'checks')
if __name__=='__main__':main()
