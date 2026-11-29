"""Bounded material-supervised detector candidate; frozen baseline untouched."""
from pathlib import Path
import json, hashlib, time, argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from photo_revival import detector_zoo_models as models
from photo_revival.native_zoo_detection import NativeZooScratchDetector
from photo_revival.training.precision import training_autocast, validate_precision
from photo_revival.training.supervision_lora_trainer import read,write,sha
from scripts.diagnostics.diagnose_detector_materials_20261112_v2 import counts,total,IDS
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/material_detector_20261113_v2'
WEIGHTS=Path('D:/PhotoRevivalData/experiments/material_detector_20261113_v2')
DATA=Path('D:/PhotoRevivalData/datasets/all_textures1024_detail_20261112/train.json')
CASES=ROOT/'artifacts/evaluations/all_textures1024_20261112/evaluation_cases.json'
AUDIT=ROOT/'artifacts/evaluations/detector_materials_20261112'
def arr(p,mode='RGB'): return np.asarray(Image.open(p).convert(mode))
def freeze():
    assert not (OUT/'protocol.json').exists()
    OUT.mkdir(parents=True,exist_ok=True);WEIGHTS.mkdir(parents=True,exist_ok=True)
    data=read(DATA);evaluation=[r for r in read(CASES) if r['group']=='materials']
    assert not ({r['source'] for r in data}&{r['source'] for r in evaluation})
    cfg=ROOT/read(ROOT/'configs/research_method_lock.json')['detector_config'];base=read(cfg)
    assert sha(base['checkpoint'])==base['checkpoint_sha256']
    chosen=[]
    for donor in sorted({r['texture'] for r in data if r['kind']=='degraded'}):
        pool=[r for r in data if r.get('texture')==donor]
        for detail in [False,True]:
            r=next(r for r in pool if r['id'].startswith('detail_')==detail and r['visible_pixels']>0)
            for key in ['input','target','trusted_reference','alpha_support','full_coverage_condition']:
                assert sha(r[key])==r['hashes'][key]
            v=arr(r['full_coverage_condition'],'L')>0
            _,x,y=max((int(v[y:y+512,x:x+512].sum()),x,y) for x in [0,256,512] for y in [0,256,512])
            assert v[y:y+512,x:x+512].any()
            chosen.append(dict(row=r,x=x,y=y,kind='material'))
        clean_row=chosen[-1]['row'];trust=arr(clean_row['trusted_reference'],'L')>0
        valid_count,cx,cy=max((int(trust[cy:cy+512,cx:cx+512].sum()),cx,cy) for cx in [0,256,512] for cy in [0,256,512])
        assert valid_count>0
        chosen.append(dict(row=clean_row,x=cx,y=cy,kind='clean'))
    assert len(chosen)==750
    rng=np.random.default_rng(20261113);rng.shuffle(chosen)
    sources=sorted({r['source'] for r in evaluation},key=lambda x:hashlib.sha256(x.encode()).hexdigest())
    write(OUT/'schedule.json',chosen)
    write(OUT/'protocol.json',dict(script_sha256=sha(__file__),schedule_sha256=sha(OUT/'schedule.json'),data_sha256=sha(DATA),cases_sha256=sha(CASES),baseline_config=str(cfg),baseline_config_sha256=sha(cfg),baseline_checkpoint_sha256=base['checkpoint_sha256'],architecture='segformer_b0 unchanged',authorization='User 2026-11-13: improve detector; research candidate only',precision='CUDA BF16 autocast; FP32 masters, AdamW states and loss; no GradScaler',updates=750,material_updates=500,clean_updates=250,passes=1,encoder_lr=1e-5,head_lr=1e-4,seed=20261113,resolution='1024 source, native512 crops matched to unchanged sliding-window detector',label='maxRGB delta>=24 & alpha support & trusted; faint injected/uncertain ignored; clean trusted negative',calibration_sources=sources[:10],assessment_sources=sources[10:],threshold_policy='fixed0.1 plus calibration-only matched baseline normal FPR; no assessment threshold selection',endpoint='final only, no extension',production_changed=False))
def train():
    p=read(OUT/'protocol.json');assert sha(__file__)==p['script_sha256'];assert sha(OUT/'schedule.json')==p['schedule_sha256']
    assert not (WEIGHTS/'endpoint.pt').exists();validate_precision();torch.set_num_threads(4)
    torch.manual_seed(p['seed']);torch.cuda.manual_seed_all(p['seed'])
    base=read(p['baseline_config']);m=models.build('segformer_b0',False).cuda().float()
    m.load_state_dict(torch.load(base['checkpoint'],map_location='cpu',weights_only=True)['state_dict']);models.training_mode(m)
    opt=models.optimizer(m);opt.param_groups[0]['lr']=p['encoder_lr'];opt.param_groups[1]['lr']=p['head_lr']
    logs=[];start=time.time();seen=set()
    for i,item in enumerate(read(OUT/'schedule.json')):
        r=item['row'];x=item['x'];y=item['y'];sl=np.s_[y:y+512,x:x+512]
        clean=arr(r['target'])[sl];trust=arr(r['trusted_reference'],'L')[sl]>0
        if item['kind']=='material':
            a=arr(r['input'])[sl];support=arr(r['alpha_support'],'L')[sl]>0
            positive=(np.abs(a.astype('int16')-clean.astype('int16')).max(2)>=24)&support&trust
            assert np.array_equal(positive,arr(r['full_coverage_condition'],'L')[sl]>0)
            negative=~support&trust;assert positive.any();seen.add(r['texture'])
        else:a=clean;positive=np.zeros(trust.shape,bool);negative=trust
        opt.zero_grad(set_to_none=True)
        before=next(m.parameters()).detach().clone() if i==0 else None
        with training_autocast():z=m(models.tensor(a,'cuda'))[0,0]
        z=z.float();pos=torch.from_numpy(positive).cuda();neg=torch.from_numpy(negative).cuda()
        terms=[]
        if neg.any():terms.append(F.softplus(z[neg]).mean())
        if pos.any():terms.append(F.softplus(-z[pos]).mean())
        loss=sum(terms);assert torch.isfinite(loss);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        if i==0:
            assert not torch.equal(before,next(m.parameters()).detach())
            assert all(v.dtype==torch.float32 for v in m.parameters())
            assert all(v.dtype==torch.float32 for state in opt.state.values() for v in state.values() if torch.is_tensor(v))
            write(OUT/'implementation_check.json',dict(nonzero_update=True,fp32_parameters_and_optimizer=True,finite_gradient=float(norm),bf16=True))
        logs.append(dict(step=i+1,kind=item['kind'],donor=r['texture'],loss=float(loss.detach()),gradient=float(norm)))
        if (i+1)%25==0:
            write(OUT/'progress.json',dict(step=i+1,total=750,seconds=time.time()-start,loss=logs[-1]['loss']))
            print(json.dumps(read(OUT/'progress.json')),flush=True)
    assert len(seen)==250
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in m.state_dict().items()},arm='segformer_b0',protocol_sha256=sha(OUT/'protocol.json')),WEIGHTS/'endpoint.pt')
    write(OUT/'training.json',dict(updates=750,donors=250,seconds=time.time()-start,logs=logs))
    write(OUT/'detector.json',{**base,'checkpoint':str(WEIGHTS/'endpoint.pt'),'checkpoint_sha256':sha(WEIGHTS/'endpoint.pt'),'protocol':str(OUT/'protocol.json'),'protocol_sha256':sha(OUT/'protocol.json'),'threshold':.1})
def evaluate():
    p=read(OUT/'protocol.json');assert sha(__file__)==p['script_sha256'];assert sha(CASES)==p['cases_sha256']
    torch.set_num_threads(4);det=NativeZooScratchDetector(OUT/'detector.json','cuda')
    rows=[r for r in read(CASES) if r['group']=='materials'];cal=[];old_fp=old_n=0
    for i,r in enumerate(rows):
        dest=OUT/r['id'];dest.mkdir(exist_ok=True)
        score=det.detect_with_details(arr(r['input'])).score
        np.savez_compressed(dest/'score.npz',score=score)
        normal=(arr(r['alpha_support'],'L')==0)&(arr(r['trusted_reference'],'L')>0)
        if r['source'] in p['calibration_sources']:
            cal.append(score[normal]);rec=read(AUDIT/r['id']/'record.json');assert sha(AUDIT/r['id']/'score.npz')==rec['score_sha256']
            with np.load(AUDIT/r['id']/'score.npz') as z:old=z['score']
            old_fp+=int(((old>=.1)&normal).sum());old_n+=int(normal.sum())
        if (i+1)%25==0:print('evaluate',i+1,flush=True)
    budget=old_fp/old_n;threshold=float(np.quantile(np.concatenate(cal),1-budget));del cal
    records=[]
    for r in rows:
        with np.load(OUT/r['id']/'score.npz') as z:new=z['score']
        rec=read(AUDIT/r['id']/'record.json');assert sha(AUDIT/r['id']/'score.npz')==rec['score_sha256']
        with np.load(AUDIT/r['id']/'score.npz') as z:old=z['score']
        trust=arr(r['trusted_reference'],'L')>0;normal=(arr(r['alpha_support'],'L')==0)&trust;vis=arr(r['mask'],'L')>0
        split='calibration' if r['source'] in p['calibration_sources'] else 'assessment'
        for arm,s,t in [('old',old,.1),('new_fixed',new,.1),('new_calibrated',new,threshold)]:
            records.append(dict(id=r['id'],split=split,arm=arm,**counts(s,vis,normal,trust,t)))
            Image.fromarray(((s>=t)*255).astype('uint8')).save(OUT/r['id']/(arm+'.png'))
    summary={split:{arm:total([r for r in records if r['arm']==arm and (split=='all' or r['split']==split)]) for arm in ['old','new_fixed','new_calibrated']} for split in ['all','calibration','assessment']}
    write(OUT/'records.json',records);write(OUT/'summary.json',dict(calibrated_threshold=threshold,calibration_normal_budget=budget,metrics=summary))
    # Prior diagnostic line controls are evaluation only, never training data.
    regression=[]
    from scripts.data.build_mixed_damage_diagnostic import line_layer
    previous=read(ROOT/'artifacts/evaluations/detector_diagnosis_20261112/controls.json')
    for cid in IDS:
        r=next(r for r in rows if r['id']==cid);v=arr(r['mask'],'L')>0
        _,x,y=max((int(v[y:y+512,x:x+512].sum()),x,y) for x in [0,256,512] for y in [0,256,512])
        trust=arr(r['trusted_reference'],'L')[y:y+512,x:x+512]>0
        folder=ROOT/'artifacts/evaluations/detector_diagnosis_20261112'/cid
        a=arr(folder/'line_control.png');clean=arr(folder/'clean.png');alpha,_,_=line_layer(dict(line_seed=2026111200+IDS.index(cid)))
        vis=(np.abs(a.astype('int16')-clean.astype('int16')).max(2)>=24)&(alpha>0)&trust;normal=(alpha==0)&trust
        score=det.detect_with_details(a).score
        regression.append(dict(id=cid,arm='old',**{k:v for k,v in next(q for q in previous if q['id']==cid and q['arm']=='historical_lines').items() if k not in ['id','arm']}))
        for arm,t in [('new_fixed',.1),('new_calibrated',threshold)]:regression.append(dict(id=cid,arm=arm,**counts(score,vis,normal,trust,t)))
    write(OUT/'line_regression.json',{arm:total([r for r in regression if r['arm']==arm]) for arm in ['old','new_fixed','new_calibrated']})
    assert sha(p['baseline_config'])==p['baseline_config_sha256'];assert sha(read(p['baseline_config'])['checkpoint'])==p['baseline_checkpoint_sha256']
    write(OUT/'verification.json',dict(passed=True,baseline_unchanged=True,material_cases=250,regression_cases=6,training_updates=750,training_donors=250,source_disjoint=True,production_changed=False))
    print(json.dumps(read(OUT/'summary.json')),flush=True);print(json.dumps(read(OUT/'line_regression.json')),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['all','evaluate']);args=parser.parse_args()
    if args.stage=='all':freeze();train()
    evaluate()
