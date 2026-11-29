"""Paired continuation: old supervision alone versus additional real positive-only labels."""
import sys, time, argparse, copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import train_detector_fusion_20261116_v2 as old
from PIL import Image
torch,np,F=old.torch,old.np,old.F
read,write,sha,arr=old.read,old.write,old.sha,old.arr
OUT=old.base.BASE/'real_red_fusion_20261118'
WEIGHTS=Path('D:/PhotoRevivalData/experiments/real_red_fusion_20261118')
DATA=ROOT/'data/work/real_whole_red_20261118/v2/dataset.json'
EXPAND=old.base.BASE/'thin_expansion_20261116/v2'

def positions(n):return [0] if n<=512 else sorted({*range(0,n-512+1,384),n-512})

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);WEIGHTS.mkdir(parents=True,exist_ok=True)
    p=copy.deepcopy(read(old.OUT/'protocol_v2.json'));data=read(DATA);rows=data['items']
    train=[r for r in rows if r['role']=='train' and r['positive_pixels']]
    evals=read(p['eval_parent_protocol'])['cases']+read(EXPAND/'protocol.json')['cases']
    assert len(train)==15
    train_sources={r['source_id'] for r in train}
    forbidden={c['source'] for c in evals if c['source']}|{r['source_id'] for r in rows if r['role']!='train' and r['source_id']}
    assert not train_sources&forbidden
    assert not set(p['training_sources'])&{r['source_id'] for r in rows if r['role']!='train' and r['source_id']}
    assets={};pools={};coverage={}
    for r in rows:
        assert sha(r['source_path'])==r['source_sha256']
        assert sha(r['paths']['labels'])==r['hashes']['labels']
        assets[r['source_path']]=r['source_sha256'];assets[r['paths']['labels']]=r['hashes']['labels']
        lab=arr(r['paths']['labels'],'L');assert set(np.unique(lab))<={1,255}
        assert int((lab==1).sum())==r['positive_pixels'] and list(lab.shape[::-1])==r['size']
        if r not in train:continue
        seen=np.zeros(lab.shape,bool);pool=[]
        for y in positions(lab.shape[0]):
            for x in positions(lab.shape[1]):
                n=int((lab[y:y+512,x:x+512]==1).sum())
                if n:pool.append(dict(id=r['id'],x=x,y=y,pixels=n));seen[y:y+512,x:x+512]=True
        assert np.all(seen[lab==1]);pools[r['id']]=pool;coverage[r['id']]=int((seen&(lab==1)).sum())
    schedule=[];ids=sorted(pools);rng=np.random.default_rng(2026111801)
    for k in pools:rng.shuffle(pools[k])
    counts={k:0 for k in ids}
    while len(schedule)<2500:
        for k in rng.permutation(ids):
            if len(schedule)==2500:break
            schedule.append(pools[k][counts[k]%len(pools[k])]);counts[k]+=1
    assert all(counts[k]>=len(pools[k]) for k in ids)
    write(OUT/'real_schedule.json',schedule)
    for path,h in p['assets'].items():assert sha(path)==h,path
    ep=read(old.OUT/'training_complete.json');assert sha(ep['endpoint'])==ep['endpoint_sha256']
    p.update(date='2026-11-18',authorization='User requests retraining with completed whole-source red annotations and comparison.',
        baseline_protocol=str(old.OUT/'protocol_v2.json'),baseline_protocol_sha256=sha(old.OUT/'protocol_v2.json'),
        initialization=ep['endpoint'],initialization_sha256=ep['endpoint_sha256'],
        dataset=str(DATA),dataset_sha256=sha(DATA),real_assets=assets,real_training_ids=ids,
        real_training_sources=sorted(train_sources),real_source_sampling_counts=counts,real_positive_coverage=coverage,
        real_schedule=str(OUT/'real_schedule.json'),real_schedule_sha256=sha(OUT/'real_schedule.json'),
        expansion_protocol=str(EXPAND/'protocol.json'),expansion_protocol_sha256=sha(EXPAND/'protocol.json'),
        train_script_sha256=sha(__file__),seed=2026111801,lr=3e-5,real_weight=.25,updates=2500,
        arms=['control','candidate'],architecture='Unchanged 38482-parameter original fusion; both teacher detectors frozen. Start both arms from same original fusion2500 endpoint.',
        supervision='Both arms exact original2500 material/replay/clean sequence and loss. Candidate additionally .25*mean positive BCE on one source-balanced real512 crop each update. Labels1 positive,255 ignored; NO invented real negatives. Control has identical updates/optimizer/LR, no real term.',
        precision='BF16 fusion forward; FP32 masters/optimizer/loss; historical frozen teacher forward FP32.',
        evaluation='Final endpoints only; original384 detection cases plus30 whole historical real sources. Compare initial fusion, replay-only control, real-label candidate. Calibration only original10source normal budget;19source assessment separate. Real positive coverage by role, micro and equal-source; no real precision/FPR or blind claim.',
        repair='Candidate and matched control: all378 prior repair cases, same frozen SDXL CFG1/1024/.95/28steps/seed42; original fusion cached baseline verified. No annotations used as inference masks.',
        statistics='Original250/19source, bright/dark, old6thin, expanded96thin+24identity separate; source-cluster bootstrap; real heldout3positive sources insufficient for broad claims.',
        visual_selection='All8 real diagnostics plus heldout/calibration positive real sources; native crops around largest added selection and labeled misses; material fixed6 and worst normal/recall regressions. Repair review all8 real and worst errors.',
        acceptance='Final repair visible error and normal protection govern; detector recall alone not acceptance. Report regressions and uncertainty; do not select endpoints or extend run.',production_changed=False)
    if (OUT/'protocol_v2.json').exists():assert read(OUT/'protocol_v2.json')==p
    else:write(OUT/'protocol_v2.json',p)
    write(OUT/'preparation.json',dict(passed=True,real_positive_train_sources=15,real_positive_pixels=200209,unique_real_crops=sum(map(len,pools.values())),all_train_positive_pixels_covered=True,source_ids_disjoint=True,exact_source_hashes_distinct=len({r['source_sha256'] for r in rows})==38,independent_human_gt=False))
    print('PREPARED',flush=True)

def verify():
    p=read(OUT/'protocol_v2.json')
    for path,key in [(Path(__file__),'train_script_sha256'),(DATA,'dataset_sha256'),(Path(p['initialization']),'initialization_sha256'),(Path(p['real_schedule']),'real_schedule_sha256'),(Path(p['schedule_path']),'schedule_sha256')]:assert sha(path)==p[key],path
    for path,h in {**p['shared_hashes'],**p['real_assets']}.items():assert sha(path)==h,path
    return p

def old_loss(m,x,z,pos,neg,kind):
    pm=torch.from_numpy(pos).cuda();nm=torch.from_numpy(neg).cuda()
    with old.training_autocast():out=m(x,z)[0,0]
    positive=F.softplus(-out[pm]).mean() if pm.any() else out.sum()*0
    negative=F.softplus(out[nm]).mean();retention=out.sum()*0
    if kind=='replay':retention=F.mse_loss(out.sigmoid()[pm],z[0,0].sigmoid()[pm])+F.mse_loss(out.sigmoid()[nm],z[0,0].sigmoid()[nm])
    return positive+negative+.1*retention

def run(smoke=False):
    p=verify();old.base.setup();torch.manual_seed(p['seed']);torch.cuda.manual_seed_all(p['seed'])
    if not smoke:assert read(OUT/'implementation_check.json')['passed'] and not (WEIGHTS/'candidate.pt').exists()
    seg,e=old.load_teachers(p);before=[old.state_digest(q) for q in (seg,e)]
    saved=torch.load(p['initialization'],map_location='cpu',weights_only=True)
    assert saved['protocol_sha256']==p['baseline_protocol_sha256']
    models={};opts={}
    for arm in p['arms']:
        models[arm]=old.Fusion().cuda().float().train();models[arm].load_state_dict(saved['state_dict'])
        opts[arm]=torch.optim.AdamW(models[arm].parameters(),lr=p['lr'],weight_decay=p['weight_decay'])
    initial=old.state_digest(models['control']);assert initial==old.state_digest(models['candidate'])
    schedule=read(p['schedule_path']);real=read(p['real_schedule']);items={r['id']:r for r in read(DATA)['items']}
    if smoke:schedule=[next(x for x in schedule if x['kind']==k) for k in ('material','replay','clean')]
    cache={};logs=[];start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    for i,item in enumerate(schedule):
        r=real[i];key=(r['id'],r['x'],r['y'])
        if key not in cache:
            row=items[r['id']];sl=np.s_[r['y']:r['y']+512,r['x']:r['x']+512]
            rgb=arr(row['source_path'])[sl];lab=arr(row['paths']['labels'],'L')[sl]
            assert rgb.shape==(512,512,3) and (lab==1).any() and set(np.unique(lab))<={1,255}
            rz,_=old.teacher_logits(seg,e,old.tensor(rgb));cache[key]=(rgb.copy(),(lab==1).copy(),rz.cpu())
        rgb,pm,rz=cache[key];rx=old.tensor(rgb);rp=torch.from_numpy(pm).cuda();rz=rz.cuda()
        a,pos,neg=old.base.sample(item);x=old.tensor(a);z,_=old.teacher_logits(seg,e,x)
        log=dict(step=i+1,kind=item['kind'],real_id=r['id'],real_pixels=int(pm.sum()))
        for arm in p['arms']:
            m=models[arm];opt=opts[arm];opt.zero_grad(set_to_none=True)
            loss=old_loss(m,x,z,pos,neg,item['kind']);assert torch.isfinite(loss);loss.backward()
            real_loss=loss.detach()*0
            if arm=='candidate':
                with old.training_autocast():ro=m(rx,rz)[0,0]
                real_loss=F.softplus(-ro[rp]).mean();assert torch.isfinite(real_loss)
                if smoke:
                    probe=ro.detach().clone().requires_grad_(True);F.softplus(-probe[rp]).mean().backward()
                    assert probe.grad[~rp].count_nonzero()==0 and probe.grad[rp].abs().sum()>0
                (p['real_weight']*real_loss).backward()
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            for group in opt.param_groups:group['lr']=p['lr']*min((i+1)/p['warmup'],1.)
            opt.step();log[arm]=dict(replay_loss=float(loss.detach()),real_loss=float(real_loss.detach()),gradient=float(norm))
        logs.append(log)
        if (i+1)%25==0 or smoke:
            progress=dict(stage='smoke' if smoke else 'training',step=i+1,total=len(schedule),seconds=time.monotonic()-start,**{a:log[a] for a in p['arms']})
            write(OUT/('smoke_progress.json' if smoke else 'progress.json'),progress);print(old.base.json.dumps(progress),flush=True)
            write(OUT/('smoke_logs.json' if smoke else 'training_logs.json'),logs)
    assert before==[old.state_digest(q) for q in (seg,e)]
    assert all(v.grad is None and not v.requires_grad for q in (seg,e) for v in q.parameters())
    for arm,m in models.items():
        assert old.state_digest(m)!=initial and all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in m.parameters())
        assert all(v.dtype==torch.float32 for state in opts[arm].state.values() for v in state.values() if torch.is_tensor(v))
    result=dict(passed=True,updates=len(schedule),seconds=time.monotonic()-start,both_teachers_unchanged=True,teacher_hashes=before,fp32_master_optimizer=True,bf16_forward=True,ignored_real_pixels_no_loss_gradient=True,initial_states_identical=True,trainable_parameters=38482,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    if smoke:write(OUT/'implementation_check.json',result)
    else:
        endpoints={}
        for arm,m in models.items():
            path=WEIGHTS/(arm+'.pt');torch.save(dict(state_dict=m.cpu().state_dict(),protocol_sha256=sha(OUT/'protocol_v2.json'),updates=2500,arm=arm),path)
            endpoints[arm]=dict(path=str(path),sha256=sha(path))
        write(OUT/'training_complete.json',dict(result,endpoints=endpoints))
    print('SMOKE_PASSED' if smoke else 'TRAINING_COMPLETE',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','smoke','train']);a=ap.parse_args()
    prepare() if a.stage=='prepare' else run(a.stage=='smoke')
