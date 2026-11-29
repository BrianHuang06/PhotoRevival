"""Continue the original fusion with its unchanged replay loss and same-window partial labels."""
from pathlib import Path
import sys
import time
from collections import Counter
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'scripts/evaluation')]
from paired_lines_data import DATA,OUT,sha,read,write
from scripts.training import train_real_red_fusion_20261118 as t


def main():
    p=t.verify()
    old=t.old
    torch=t.torch
    control=read(t.OUT/'training_complete.json')['endpoints']['control']
    assert sha(control['path'])==control['sha256']
    rows=read(DATA/'annotations.json')
    assert all(r['role']=='train' and r['source'] in p['real_training_sources'] for r in rows)
    rng=t.np.random.default_rng(p['seed'])
    ids=sorted({r['source'] for r in rows})
    by={s:[r['key'] for r in rows if r['source']==s] for s in ids}
    extra=[];counts=Counter()
    while len(extra)<p['updates']:
        for s in rng.permutation(ids):
            extra.append(by[s][counts[s]%len(by[s])])
            counts[s]+=1
    extra=extra[:p['updates']]
    hist=read(t.OUT/'training_complete.json')
    write(OUT/'training_protocol.json',dict(parent=sha(t.OUT/'protocol_v2.json'),init=p['initialization_sha256'],control=control,lr=p['lr'],seed=p['seed'],updates=p['updates'],schedule=p['schedule_sha256'] if 'schedule_sha256' in p else sha(p['schedule_path']),annotation_manifest=sha(DATA/'annotations.json'),extra_schedule=extra,loss='0.25 * (mean positive softplus + mean negative softplus) / 2',script=sha(__file__)))
    old.base.setup();torch.manual_seed(p['seed']);torch.cuda.manual_seed_all(p['seed'])
    seg,e=old.load_teachers(p)
    before=[old.state_digest(q) for q in (seg,e)]
    assert before==hist['teacher_hashes'] and sha(p['initialization'])==p['initialization_sha256']
    m=old.Fusion().cuda().train()
    m.load_state_dict(torch.load(p['initialization'],map_location='cpu',weights_only=True)['state_dict'])
    initial=old.state_digest(m)
    opt=torch.optim.AdamW(m.parameters(),lr=p['lr'],weight_decay=p['weight_decay'])
    cache={}
    for r in rows:
        d=DATA/r['key']
        assert all(sha(d/(k+'.png'))==r['hashes'][k] for k in ('labels','input'))
        a=old.tensor(t.arr(d/'input.png'));l=t.arr(d/'labels.png','L');z,_=old.teacher_logits(seg,e,a)
        cache[r['key']]=(a.cpu(),z.cpu(),torch.from_numpy(l==1).cuda(),torch.from_numpy(l==0).cuda())
    logs=[];start=time.monotonic()
    primary=read(p['schedule_path'])
    assert len(extra)==len(primary)==2500
    for i,(item,key) in enumerate(zip(primary,extra),1):
        a,pos,neg=old.base.sample(item);x=old.tensor(a);z,_=old.teacher_logits(seg,e,x)
        opt.zero_grad(set_to_none=True)
        base=t.old_loss(m,x,z,pos,neg,item['kind']);base.backward()
        a,z,pos,neg=cache[key]
        with old.training_autocast():pred=m(a.cuda(),z.cuda())[0,0]
        loss=(t.F.softplus(-pred[pos].float()).mean()+t.F.softplus(pred[neg].float()).mean())*.5
        assert torch.isfinite(loss) and torch.isfinite(base)
        (p['real_weight']*loss).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        for g in opt.param_groups:g['lr']=p['lr']*min(i/p['warmup'],1.)
        opt.step();logs.append([i,key,float(base.detach()),float(loss.detach())])
        if i%50==0:write(OUT/'training_progress.json',dict(step=i,seconds=time.monotonic()-start))
    assert before==[old.state_digest(q) for q in (seg,e)] and all(not v.requires_grad and v.grad is None for q in (seg,e) for v in q.parameters())
    assert sum(v.numel() for v in m.parameters())==38482 and old.state_digest(m)!=initial
    ep=Path('D:/PhotoRevivalData/experiments/paired_lines_20261125/candidate.pt')
    ep.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(state_dict=m.cpu().state_dict(),protocol_sha256=sha(OUT/'training_protocol.json')),ep)
    write(OUT/'train_log.json',logs)
    write(OUT/'trained.json',dict(endpoint=str(ep),sha256=sha(ep),teachers=before,steps=len(logs),seen=dict(Counter(extra)),seconds=time.monotonic()-start))


if __name__=='__main__':main()
