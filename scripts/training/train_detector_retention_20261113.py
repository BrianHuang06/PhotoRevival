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
OUT=ROOT/'artifacts/evaluations/material_detector_retention_20261113'
WEIGHTS=Path('D:/PhotoRevivalData/experiments/material_detector_retention_20261113')
DATA=Path('D:/PhotoRevivalData/datasets/all_textures1024_detail_20261112/train.json')
CASES=ROOT/'artifacts/evaluations/all_textures1024_20261112/evaluation_cases.json'
AUDIT=ROOT/'artifacts/evaluations/detector_materials_20261112'
def arr(p,mode='RGB'): return np.asarray(Image.open(p).convert(mode))
def freeze():
    assert not (OUT/'protocol.json').exists()
    OUT.mkdir(parents=True,exist_ok=True);WEIGHTS.mkdir(parents=True,exist_ok=True)
    previous=ROOT/'artifacts/evaluations/material_detector_20261113_v2'
    schedule=read(previous/'schedule.json');oldp=read(previous/'protocol.json')
    assert sha(previous/'schedule.json')==oldp['schedule_sha256']
    ev=[r for r in read(CASES) if r['group']=='materials'];eval_sources={r['source'] for r in ev}
    legacy=ROOT/'artifacts/datasets/mixed_damage_diagnostic_20261027/train_manifest.json'
    replay=[r for r in read(legacy) if r['condition']=='line_only' and r['source_id'] not in eval_sources]
    assert len(replay)==32
    for r in replay:assert sha(ROOT/r['pack'])==r['pack_sha256']
    for item in schedule:
        r=item['row'];assert r['source'] not in eval_sources
        for k in ['input','target','trusted_reference','alpha_support','full_coverage_condition']:assert sha(r[k])==r['hashes'][k]
    material=[r for r in schedule if r['kind']=='material'];clean=[r for r in schedule if r['kind']=='clean']
    # Reuse archived damage layers; original old background files were pruned.
    # Render on source-disjoint CURRENT training references, never evaluation images.
    replay_jobs=[]
    for i in range(500):
        item=dict(clean[i%len(clean)]);item['kind']='replay';item['legacy']=replay[i%len(replay)];replay_jobs.append(item)
    jobs=[]
    rng=np.random.default_rng(2026111302)
    for epoch in range(2):
        batch=material+clean+replay_jobs;order=rng.permutation(len(batch));jobs.extend(dict(batch[int(i)],epoch=epoch) for i in order)
    assert len(jobs)==2500
    # Prepare replay tensors and reliable masks before any model update.
    from scripts.data.build_mixed_damage_diagnostic import apply_layer
    replay_dir=OUT/'replay';replay_dir.mkdir()
    for i,item in enumerate(replay_jobs):
        r=item['row'];x=item['x'];y=item['y'];sl=np.s_[y:y+512,x:x+512]
        reference=arr(r['target'])[sl];trust=arr(r['trusted_reference'],'L')[sl]>0
        with np.load(ROOT/item['legacy']['pack']) as z:alpha=z['line_alpha'];paint=z['line_paint']
        image=apply_layer(reference,alpha,paint);positive=(np.abs(image.astype('int16')-reference.astype('int16')).max(2)>=24)&(alpha>0)&trust
        negative=(alpha==0)&trust;assert positive.any() and negative.any()
        path=replay_dir/f'{i:03d}.npz';np.savez_compressed(path,image=image,positive=positive,negative=negative)
        item['cache']=str(path);item['cache_sha256']=sha(path)
    # Regenerate jobs after cached paths were assigned.
    jobs=[];rng=np.random.default_rng(2026111302)
    for epoch in range(2):
        batch=material+clean+replay_jobs;jobs.extend(dict(batch[int(i)],epoch=epoch) for i in rng.permutation(len(batch)))
    write(OUT/'schedule.json',jobs)
    protocol={**oldp,'script_sha256':sha(__file__),'schedule_sha256':sha(OUT/'schedule.json'),'updates':2500,'material_updates':1000,'clean_updates':500,'replay_updates':1000,'passes':2,'encoder_lr':3e-6,'head_lr':3e-5,'seed':2026111302,'authorization':'User requests simultaneous thin-scratch retention and material improvement, train and compare old models','replay':'32 archived line alpha/paint layers, reused on current training near-clean backgrounds because original backgrounds missing; NOT old byte-identical images; no new drawn line geometry; six diagnostic eval controls excluded','replay_manifest_sha256':sha(legacy),'teacher':'frozen original hard010 FP32; replay-only clipped logit MSE, balanced by true positive/normal groups, coefficient0.1','prior_candidate_config':str(previous/'detector.json'),'prior_candidate_config_sha256':sha(previous/'detector.json'),'acceptance':'Assessment material recall above old and prior candidate, normal FPR <= old*1.10; six-case calibrated line recall no more than2 percentage points below original; visual real review required. Known-material development, not blind test.'}
    write(OUT/'protocol.json',protocol)
def train():
    p=read(OUT/'protocol.json');assert sha(__file__)==p['script_sha256'];assert sha(OUT/'schedule.json')==p['schedule_sha256']
    assert not (WEIGHTS/'endpoint.pt').exists();validate_precision();torch.set_num_threads(4)
    torch.manual_seed(p['seed']);torch.cuda.manual_seed_all(p['seed'])
    base=read(p['baseline_config']);assert sha(base['checkpoint'])==p['baseline_checkpoint_sha256']
    state=torch.load(base['checkpoint'],map_location='cpu',weights_only=True)['state_dict']
    m=models.build('segformer_b0',False).cuda().float();m.load_state_dict(state);models.training_mode(m)
    teacher=models.build('segformer_b0',False).cuda().float();teacher.load_state_dict(state);teacher.eval().requires_grad_(False)
    opt=models.optimizer(m);opt.param_groups[0]['lr']=p['encoder_lr'];opt.param_groups[1]['lr']=p['head_lr']
    logs=[];start=time.time();seen={0:set(),1:set()};teacher_cache={}
    for i,item in enumerate(read(OUT/'schedule.json')):
        r=item['row'];x=item['x'];y=item['y'];sl=np.s_[y:y+512,x:x+512]
        if item['kind']=='replay':
            assert sha(item['cache'])==item['cache_sha256']
            with np.load(item['cache']) as pack:a=pack['image'];positive=pack['positive'];negative=pack['negative']
        else:
            clean=arr(r['target'])[sl];trust=arr(r['trusted_reference'],'L')[sl]>0
            if item['kind']=='material':
                a=arr(r['input'])[sl];support=arr(r['alpha_support'],'L')[sl]>0
                positive=(np.abs(a.astype('int16')-clean.astype('int16')).max(2)>=24)&support&trust
                assert np.array_equal(positive,arr(r['full_coverage_condition'],'L')[sl]>0)
                negative=~support&trust;assert positive.any();seen[item['epoch']].add(r['texture'])
            else:a=clean;positive=np.zeros(trust.shape,bool);negative=trust
        opt.zero_grad(set_to_none=True);before=next(m.parameters()).detach().clone() if i==0 else None
        inp=models.tensor(a,'cuda')
        with training_autocast():z=m(inp)[0,0]
        z=z.float();pos=torch.from_numpy(positive).cuda();neg=torch.from_numpy(negative).cuda();terms=[]
        if neg.any():terms.append(F.softplus(z[neg]).mean())
        if pos.any():terms.append(F.softplus(-z[pos]).mean())
        supervised=sum(terms);distill=z.sum()*0
        if item['kind']=='replay':
            key=item['cache']
            if key not in teacher_cache:
                with torch.inference_mode():teacher_cache[key]=teacher(inp)[0,0].clamp(-12,12).cpu()
            target=teacher_cache[key].cuda()
            distill=F.mse_loss(z[pos].clamp(-12,12),target[pos])+F.mse_loss(z[neg].clamp(-12,12),target[neg])
        loss=supervised+.1*distill;assert torch.isfinite(loss);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        if i==0:
            assert not torch.equal(before,next(m.parameters()).detach());assert all(v.dtype==torch.float32 for v in m.parameters())
            assert all(v.dtype==torch.float32 for st in opt.state.values() for v in st.values() if torch.is_tensor(v))
            write(OUT/'implementation_check.json',dict(nonzero_update=True,fp32_parameters_and_optimizer=True,finite_gradient=float(norm),bf16=True))
        logs.append(dict(step=i+1,kind=item['kind'],donor=r['texture'],loss=float(loss.detach()),distillation=float(distill.detach()),gradient=float(norm)))
        if (i+1)%100==0:
            write(OUT/'progress.json',dict(step=i+1,total=p['updates'],seconds=time.time()-start,loss=logs[-1]['loss']));print(json.dumps(read(OUT/'progress.json')),flush=True)
    assert all(len(v)==250 for v in seen.values())
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in m.state_dict().items()},arm='segformer_b0',protocol_sha256=sha(OUT/'protocol.json')),WEIGHTS/'endpoint.pt')
    write(OUT/'training.json',dict(updates=p['updates'],donors=250,passes=2,seconds=time.time()-start,logs=logs))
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
    write(OUT/'verification.json',dict(passed=True,baseline_unchanged=True,material_cases=250,regression_cases=6,training_updates=2500,training_donors=250,source_disjoint=True,production_changed=False))
    print(json.dumps(read(OUT/'summary.json')),flush=True);print(json.dumps(read(OUT/'line_regression.json')),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['all','evaluate']);args=parser.parse_args()
    if args.stage=='all':freeze();train()
    evaluate()
