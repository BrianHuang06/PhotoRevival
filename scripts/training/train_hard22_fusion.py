"""Matched re-training of the real-label fusion recipe with additional hard examples."""
from pathlib import Path
from collections import Counter
import sys,time
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import train_real_red_fusion_20261118 as t
torch,np,old=t.torch,t.np,t.old
OUT=t.OUT.parent/'hard22_fusion_20261119'
DATA=ROOT/'data/work/wide_damage_hard_cases_20261118'
END=Path('D:/PhotoRevivalData/experiments/hard22_fusion_20261119/fusion.pt')

def prepare():
    OUT.mkdir(exist_ok=True);END.parent.mkdir(exist_ok=True,parents=True)
    p=t.verify()
    for k in ('eomt_endpoint','segformer_endpoint','segformer_config'):assert t.sha(p[k])==p[k+'_sha256']
    rows=[t.old.base.json.loads(line) for line in (DATA/'train.jsonl').read_text(encoding='utf8').splitlines()]
    audit=t.read(DATA/'verification.json')
    assert len(rows)==22 and audit['patches_and_lineage_verified'] and {r['role'] for r in rows}=={'train'}
    forbidden=set(p['calibration_sources']+p['assessment_sources'])|{r['source_id'] for r in t.read(t.DATA)['items'] if r['role']!='train'}
    assert not forbidden&{r['source_id'] for r in rows}
    prior=t.read(t.OUT/'training_complete.json')['endpoints']['candidate']
    assert t.sha(prior['path'])==prior['sha256']
    kinds=['wide_white_band','wide_crack','normal_texture']
    rng=np.random.default_rng(2026111901)
    lists={k:[r['key'] for r in rows if r['kind']==k] for k in kinds}
    queues={k:[] for k in kinds};schedule={}
    for i in range(3,p['updates'],4):
        k=kinds[len(schedule)%3]
        if not queues[k]:queues[k]=list(rng.permutation(lists[k]))
        schedule[str(i+1)]=str(queues[k].pop())
    assert set(schedule.values())=={r['key'] for r in rows}
    experiment=dict(previous_protocol=t.sha(t.OUT/'protocol_v2.json'),previous_endpoint=prior,
        initialization_sha256=p['initialization_sha256'],train_manifest=t.sha(DATA/'train.jsonl'),
        script=t.sha(__file__),updates=2500,hard_weight=.25,period=4,hard_schedule=schedule,
        original_real_weight=p['real_weight'],seed=p['seed'],lr=p['lr'],
        evaluation='Matched final endpoint vs prior real-label candidate. Fixed old cutoff and independent matched normal-budget cutoff from original ten calibration sources. Matched-budget mask for automatic repair. All 43 hard windows by role; original 250, expansion 96 + 24 identities, six legacy lines, 38 project real. Frozen CFG1/1024 SDXL and combined smooth selector; standard paired sets and real originals. No threshold selection on hard examples.')
    dest=OUT/'protocol.json'
    if dest.exists():assert t.read(dest)==experiment
    else:t.write(dest,experiment)
    return p,rows,schedule

def run():
    p,rows,extra=prepare();assert not END.exists()
    old.base.setup();torch.manual_seed(p['seed']);torch.cuda.manual_seed_all(p['seed'])
    seg,e=old.load_teachers(p);before=[old.state_digest(m) for m in (seg,e)]
    assert before==t.read(t.OUT/'training_complete.json')['teacher_hashes']
    m=old.Fusion().cuda().float().train()
    m.load_state_dict(torch.load(p['initialization'],map_location='cpu',weights_only=True)['state_dict'])
    initial=old.state_digest(m)
    opt=torch.optim.AdamW(m.parameters(),lr=p['lr'],weight_decay=p['weight_decay'])
    def cache_entry(a,lab):
        h,w=lab.shape
        if h<512 or w<512:
            a=np.pad(a,((0,512-h),(0,512-w),(0,0)),mode='reflect')
            lab=np.pad(lab,((0,512-h),(0,512-w)),constant_values=255)
        assert lab.shape==(512,512) and np.any(lab!=255)
        z,_=old.teacher_logits(seg,e,old.tensor(a))
        return a.copy(),lab.copy(),z.cpu()
    hard={}
    for r in rows:
        paths={k:DATA/r['paths'][k] for k in ('input','labels')}
        assert all(t.sha(v)==r['hashes'][k] for k,v in paths.items())
        hard[r['key']]=cache_entry(t.arr(paths['input']),t.arr(paths['labels'],'L'))
    def extra_loss(entry,weight):
        a,lab,z=entry
        with old.training_autocast():pred=m(old.tensor(a),z.cuda())[0,0]
        selected=lab!=255
        loss=t.F.binary_cross_entropy_with_logits(pred[torch.from_numpy(selected).cuda()],torch.from_numpy(lab[selected].astype('float32')).cuda())
        assert torch.isfinite(loss)
        (loss*weight).backward()
        return float(loss.detach())
    normal=t.read(p['real_schedule']);all_real={r['id']:r for r in t.read(t.DATA)['items']}
    schedule=t.read(p['schedule_path']);cache={};consumed=Counter();logs=[]
    assert len(normal)==len(schedule)==2500
    start=time.monotonic()
    for step,(item,r) in enumerate(zip(schedule,normal),1):
        k=(r['id'],r['x'],r['y'])
        if k not in cache:
            rr=all_real[r['id']];assert rr['role']=='train'
            sl=np.s_[r['y']:r['y']+512,r['x']:r['x']+512]
            cache[k]=cache_entry(t.arr(rr['source_path'])[sl],t.arr(rr['paths']['labels'],'L')[sl])
        a,pos,neg=old.base.sample(item);x=old.tensor(a);z,_=old.teacher_logits(seg,e,x)
        opt.zero_grad(set_to_none=True)
        main=t.old_loss(m,x,z,pos,neg,item['kind']);assert torch.isfinite(main);main.backward()
        real_loss=extra_loss(cache[k],p['real_weight'])
        key=extra.get(str(step));hard_loss=None
        if key:
            hard_loss=extra_loss(hard[key],.25);consumed[key]+=1
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        for g in opt.param_groups:g['lr']=p['lr']*min(step/p['warmup'],1.)
        opt.step();logs.append([step,item['kind'],r['id'],float(main.detach()),real_loss,key,hard_loss])
        if step%50==0:t.write(OUT/'progress.json',dict(step=step,total=2500,seconds=time.monotonic()-start))
    assert set(consumed)==set(hard) and sum(consumed.values())==625
    assert before==[old.state_digest(q) for q in (seg,e)] and all(not p.requires_grad and p.grad is None for q in (seg,e) for p in q.parameters())
    assert sum(v.numel() for v in m.parameters())==38482 and old.state_digest(m)!=initial
    torch.save(dict(state_dict=m.cpu().state_dict(),protocol_sha256=t.sha(OUT/'protocol.json')),END)
    t.write(OUT/'logs.json',logs)
    t.write(OUT/'training_complete.json',dict(endpoint=str(END),sha256=t.sha(END),teacher_hashes=before,frozen=True,updates=2500,consumed=dict(consumed),unique_original_real_crops=len(cache),seconds=time.monotonic()-start))
if __name__=='__main__':run()
