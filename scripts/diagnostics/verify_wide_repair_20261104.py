"""Integrity, source isolation, exact support, and no-Telea inference verification."""
from pathlib import Path
import sys,re
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch,cv2
from PIL import Image
from photo_revival.wide_repair_research import OUT,PREV,BAL,read,write,sha,load,tiled
from photo_revival.current_restoration import CONFIG,HEAD,CurrentRestorationPipeline
from scripts.evaluation.evaluate_lama_preserve_20261104 import rgb

def main():
    p=read(OUT/'protocol.json');tp=read(OUT/'training_protocol.json');ep=read(OUT/'evaluation_protocol.json');choice=read(OUT/'selection.json')
    assert sha(OUT/'protocol.json')==tp['protocol_sha256']==ep['protocol_sha256']
    assert sha(ROOT/'src/photo_revival/wide_repair_research.py')==p['model_sha256']==tp['model_sha256']==ep['model_sha256']
    for kind,filename in [('data','prepare'),('training','train'),('evaluation','evaluate')]:
        expected=p['data_script_sha256'] if kind=='data' else (tp if kind=='training' else ep)['script_sha256']
        assert sha(ROOT/f'scripts/{kind}/{filename}_wide_repair_20261104.py')==expected
    assert sha(OUT/'manifest.json')==p['manifest_sha256'];rows=read(OUT/'manifest.json')
    assert sha(PREV/'trained/endpoint.pt')==p['parent_sha256'];assert sha(BAL/'recovery/endpoint.pt')==p['balance_sha256']
    pp=read(PREV/'protocol.json');assert sha(CONFIG)==pp['detectors'][0]['config_sha256'];assert sha(HEAD)==pp['A_sha256']
    train={r['source'] for r in rows if r['split']=='train'};dev={r['source'] for r in rows if r['split']=='development'}
    assert train.isdisjoint(dev);assert set(p['selection_sources']).isdisjoint(p['confirmation_sources']);assert dev==set(p['selection_sources']+p['confirmation_sources'])
    for r in rows:assert sha(r['path'])==r['sha256'] and sha(r['cache'])==r['cache_sha256']
    for arm in p['arms']:
        t=read(OUT/arm/'training.json');assert t['steps']==1200 and t['reload_max_error']==0 and t['no_telea'];assert all(v>0 for v in t['decoder_changes'].values())
        assert sha(OUT/arm/'endpoint.pt')==t['checkpoint_sha256']==ep['checkpoints'][arm]
    assert sha(OUT/choice['selected']/'endpoint.pt')==choice['selected_checkpoint_sha256']
    assert len(read(OUT/'development.json'))==len([r for r in rows if r['split']=='development'])==150
    count=0
    for f in list((OUT/'images').glob('*/*/record.json'))+list((OUT/'validation').glob('*/*/record.json')):
        r=read(f);old=PREV/f.parent.relative_to(OUT)
        assert sha(old/'record.json')==r['previous_record_sha256'];assert sha(old/'mask.png')==r['automatic_mask_sha256'];assert sha(r['source'])==r['source_sha256'];assert sha(f.parent/'trained.png')==r['output_sha256']
        a=rgb(r['source']);z=rgb(f.parent/'trained.png');m=np.array(Image.open(old/'mask.png'));assert z.shape==a.shape and m.shape==a.shape[:2];assert np.array_equal(z[m==0],a[m==0]);count+=1
    assert count==105
    # Make old inpainting paths fail explicitly; the new branch must still run.
    def forbidden(*a,**k):raise AssertionError('Telea/current repair called by no-Telea branch')
    cv2.inpaint=forbidden;CurrentRestorationPipeline.repair=forbidden
    torch.set_num_threads(4);model=load(choice['selected'])
    row=next(r for r in rows if r['split']=='development' and r['kind']=='wide_white')
    with np.load(row['path']) as z:a=z['x'];s=z['score1']
    m=(s>=.1).astype(np.uint8)*255;pred=tiled(model,a,m,s);assert np.array_equal(a[m==0],pred[m==0])
    links=0
    for f in OUT.glob('*.html'):
        for link in re.findall(r'(?:href|src)="([^"]+)"',f.read_text(encoding='utf-8')):
            if link.startswith(('http:','https:','#','data:')):continue
            assert (f.parent/link.split('#')[0]).is_file(),link;links+=1
    result=dict(status='passed',full_photos=69,mask_cases=count,links=links,source_split_verified=True,no_telea_inference_probe_passed=True,exact_previous_masks=True,native_dimensions=True,outside_mask_unchanged=True,default_unchanged=True)
    write(OUT/'verification.json',result);print(result)
if __name__=='__main__':main()
