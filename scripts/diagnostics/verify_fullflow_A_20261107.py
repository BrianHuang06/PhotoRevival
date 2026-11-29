"""Provenance, matched-control and artifact checks for the full-flow A trial."""
from pathlib import Path
import sys,re,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch
from PIL import Image
from scripts.training.fullflow_A_20261107 import OUT,read,write,sha,rgb,average,HEAD,CONFIG
from scripts.training.train_artefact_real import fingerprints

def sources():
    p=read(OUT/'protocol.json');src=p['sources'];historical=read(ROOT/'artifacts/evaluations/face_loss_20261104/historical_records.json')
    fp={r['id']:fingerprints({'image':r['path']}) for r in src};hf={r['id']:fingerprints({'image':r['source']}) for r in historical}
    train=[r for r in src if r['split']=='train'];dev=[r for r in src if r['split']!='train'];near=[];leaks=[]
    for a in train:
        for b in dev:
            dist=min((x^y).bit_count() for x in fp[a['id']] for y in fp[b['id']])
            if dist<=10:near.append([a['id'],b['id'],dist])
    for a in src:
        for key,values in hf.items():
            dist=min((x^y).bit_count() for x in fp[a['id']] for y in values)
            if dist<=10:leaks.append([a['id'],key,dist])
    assert not near and not leaks,(near,leaks)
    write(OUT/'source_audit.json',dict(train=len(train),development=len(dev),historical=len(historical),train_development_near_matches=near,source_historical_near_matches=leaks,method='Full/inset/mirrored pHash Hamming <=10; cannot rule out every near duplicate; prior reviewed references, not independently certified pristine photos'))
    code=['scripts/training/fullflow_A_20261107.py','src/photo_revival/current_restoration.py','src/photo_revival/native_zoo_detection.py','src/photo_revival/face_loss_research.py']
    write(OUT/'execution_inputs.json',dict(code={f:sha(ROOT/f) for f in code},protocol_sha256=sha(OUT/'protocol.json'),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),default_A_sha256=sha(HEAD),detector_sha256=sha(CONFIG),detector_checkpoint_sha256=sha(read(CONFIG)['checkpoint'])))
    print('SOURCE AUDIT PASSED',len(train),len(dev),len(historical),flush=True)

def final():
    p=read(OUT/'protocol.json');inputs=read(OUT/'execution_inputs.json');rows=read(OUT/'manifest.json');parity=read(OUT/'input_parity.json')
    assert sha(HEAD)==p['A_sha256']==inputs['default_A_sha256']
    assert sha(CONFIG)==p['detector_sha256']==inputs['detector_sha256']
    assert sha(read(CONFIG)['checkpoint'])==p['detector_checkpoint_sha256']==inputs['detector_checkpoint_sha256']
    assert sha(OUT/'protocol.json')==inputs['protocol_sha256']
    for f,h in inputs['code'].items():assert sha(ROOT/f)==h,f
    assert sha(OUT/'manifest.json')==p['manifest_sha256']
    assert all(x['input_exact'] and x['output_max_error']==0 for x in parity)
    byid={r['id']:r for r in rows};schedules={a:read(OUT/a/'schedule.json') for a in ['local','full']};assert schedules['local']==schedules['full'];coverage={a:[] for a in schedules}
    normal_counts={}
    for r in rows:
        assert sha(r['path'])==r['sha256']
        with np.load(r['path']) as z:normal_counts[r['id']]={a:int((z[a+'_mask']*z['valid']*(1-z['damage'])).sum()) for a in coverage}
    for pair in schedules['full']:
        assert len(pair)==2
        for rid in pair:
            r=byid[rid];assert r['split']=='train'
            for a in coverage:coverage[a].append(normal_counts[rid][a])
    base=torch.load(HEAD,map_location='cpu',weights_only=True)['model_state'];updated={}
    for a in schedules:
        t=read(OUT/a/'training.json');cp=torch.load(OUT/a/'head.pt',map_location='cpu',weights_only=True)
        assert sha(OUT/a/'head.pt')==t['sha256'];assert t['steps']==1200 and t['microbatches']==2400 and t['reload_error']==0
        assert cp['protocol_sha256']==sha(OUT/'protocol.json');assert set(cp['model_state'])==set(base)
        updated[a]=sum(not torch.equal(v,cp['model_state'][k]) for k,v in base.items());assert updated[a]>0
    old={r['id']:r for r in read(ROOT/'artifacts/evaluations/face_loss_20261104/historical_records.json')};hr=read(OUT/'historical_records.json');assert len(hr)==60;files=0
    for r in hr:
        assert sha(r['source'])==r['source_sha256']==old[r['id']]['source_sha256'];x=rgb(r['source']);m=np.array(Image.open(ROOT/'artifacts/evaluations/face_loss_20261104/historical'/r['id']/'mask.png'))>0
        assert r['mask_sha256']==old[r['id']]['mask_sha256']
        for v in r['outputs'].values():
            assert sha(v['path'])==v['sha256'];z=rgb(v['path']);assert z.shape==x.shape and np.array_equal(z[~m],x[~m]);files+=1
    from photo_revival.current_restoration import CurrentRestorationPipeline
    torch.set_num_threads(4)
    pipe=CurrentRestorationPipeline('cuda').load();baseline_replay=[]
    for key in ['D070','D071','N134']:
        r=old[key];x=rgb(r['source']);mp=ROOT/'artifacts/evaluations/face_loss_20261104/historical'/key/'mask.png';m=np.array(Image.open(mp));detected=pipe.detector.detect(x)
        assert np.array_equal(detected,m),key
        z,_=pipe.repair(x,m);assert np.array_equal(z,rgb(r['outputs']['A']['path'])),key
        baseline_replay.append(dict(id=key,detector_mask_exact=True,original_A_output_exact=True))
    records=read(OUT/'paired_records.json');assert len(records)==72
    metrics=['normal_mae','damage_mse','all_damage_mse'];groups={}
    for name,group in [('all',records)]+[(k,[r for r in records if r['kind']==k]) for k in ['normal','bright','dark','white_loss']]+[(k,[r for r in records if r['large']==v]) for k,v in [('native_gt1024',True),('native_le1024',False)]]:
        groups[name]={a:{k:average([r for r in group if r['arm']==a],k) for k in metrics} for a in ['A','local','full']}
    assert groups['all']==read(OUT/'summary.json')
    write(OUT/'group_metrics.json',groups)
    ratio=lambda g,k,b:groups[g]['full'][k]['mean']/groups[g][b][k]['mean']
    decision=dict(normal_ratio_vs_local=ratio('all','normal_mae','local'),normal_ratio_vs_A=ratio('all','normal_mae','A'),damage_ratio_vs_local=ratio('all','damage_mse','local'),damage_ratio_vs_A=ratio('all','damage_mse','A'),per_type_damage_ratio_vs_local={k:ratio(k,'damage_mse','local') for k in ['bright','dark','white_loss']},default_changed=False)
    decision['numerical_gate_pass']=decision['normal_ratio_vs_local']<=.9 and decision['damage_ratio_vs_local']<=1.05 and decision['damage_ratio_vs_A']<=1.05 and all(v<=1.05 for v in decision['per_type_damage_ratio_vs_local'].values())
    visual=read(OUT/'visual_review.json');decision.update(status='completed_not_promoted',visual_review=visual['conclusion']);write(OUT/'decision.json',decision)
    links=0;page=(OUT/'index.html').read_text(encoding='utf8')
    for link in re.findall(r'(?:src|href)="([^"]+)"',page):
        if link.startswith('#'):assert f'id="{link[1:]}"' in page,link
        else:assert (OUT/link.split('#')[0]).is_file(),link
        links+=1
    verification=dict(status='passed',default_unchanged=True,matched_schedule=True,steps_per_arm=1200,source_audit=read(OUT/'source_audit.json'),input_parity_count=len(parity),baseline_replay=baseline_replay,updated_parameter_tensors=updated,normal_supervision={a:dict(nonzero_samples=sum(x>0 for x in v),median_pixels=float(np.median(v))) for a,v in coverage.items()},counts=dict(collections.Counter(r['split']+'_'+r['kind'] for r in rows)),historical_photos=60,native_outputs=files,links=links,outside_mask_unchanged=True)
    write(OUT/'verification.json',verification);write(OUT/'completion.json',dict(status='completed',default_changed=False,decision='decision.json',report='report.md',gallery='index.html',verification='verification.json'));print(decision,flush=True);print(verification,flush=True)

if __name__=='__main__':sources() if sys.argv[1]=='sources' else final()
