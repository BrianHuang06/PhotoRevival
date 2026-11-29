"""Matched hard-example training, with an isolated direct preservation intervention."""
from pathlib import Path
import os,sys,time,random,argparse,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch,numpy as np,cv2
from photo_revival.structure_A_research import *
from photo_revival.telea_residual_pilot import load_head,MODEL_CONFIG
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',required=True,choices=['data_control','protect']);args=ap.parse_args()
    p=read(OUT/'protocol.json');assert sha(p['A'])==p['A_sha256'];assert sha(p['detector'])==p['detector_sha256'];assert sha(OUT/'manifest.json')==p['manifest_sha256']
    dest=OUT/args.arm;dest.mkdir(exist_ok=True)
    if (dest/'head.pt').exists():print('ALREADY TRAINED');return
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.manual_seed(p['seed']);np.random.seed(p['seed']);random.seed(p['seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=[r for r in read(OUT/'manifest.json') if r['split']=='train' and r['selected_valid']>0]
    for r in rows:
        assert sha(r['path'])==r['sha256']
        if 'structure_path' in r:assert sha(r['structure_path'])==r['structure_sha256']
    normals=[r for r in rows if r['kind']=='hard_normal' and r['selected_structure_normal']>=16]
    protection_pools=[
        [r for r in normals if r['face']],
        [r for r in rows if r['face'] and r['pool']=='hard' and r['selected_damage']>0 and r['selected_structure_normal']>=32],
        [r for r in normals if not r['face']],
        [r for r in rows if r['face'] and r['pool']=='old' and r['selected_damage']>0 and r['selected_structure_normal']>=32]]
    pools=[[r for r in rows if r['pool']=='hard' and r['selected_damage']>0],
           [r for r in rows if r['pool']=='old' and r['face'] and r['selected_damage']>0],
           [r for r in rows if r['pool']=='old' and not r['face'] and r['selected_damage']>0]]
    # Older manifest records count selected damage differently: add verified counts on preparation.
    assert all(protection_pools) and all(pools)
    rng=random.Random(p['seed']);schedule=[[rng.choice(protection_pools[i%4]),rng.choice(pools[i%3])] for i in range(p['steps'])]
    write(dest/'schedule.json',[[r['id'] for r in batch] for batch in schedule])
    model=load_head(p['A'],'cuda').train().requires_grad_(True);teacher=load_head(p['A'],'cuda').eval().requires_grad_(False)
    opt=torch.optim.Adam(model.parameters(),lr=p['learning_rate']);history=[];allterms=collections.defaultdict(list);window=collections.defaultdict(list);counts=collections.Counter();start=time.monotonic();checks=[]
    write(dest/'training_protocol.json',dict(parent_sha256=sha(OUT/'protocol.json'),runner_sha256=sha(__file__),implementation_sha256=sha(ROOT/'src/photo_revival/structure_A_research.py'),schedule_sha256=sha(dest/'schedule.json'),frozen_teacher_sha256=p['A_sha256']))
    for step,pair in enumerate(schedule,1):
        opt.zero_grad(set_to_none=True)
        for r in pair:
            a,x,y,m,v,d,s,inp=batch(r);pred=x+m*(model(inp)-x);pn=m*v*(1-d);pd=m*v*d
            dl=mse(pred,y,pd);nl=l1(pred,y,pn);edge=gradient(y+v*(pred-y),y,v)
            loss=dl+nl+.1*edge
            struct=l1(pred,y,pn*s);hard=worst_normal(pred,y,pn)
            with torch.no_grad():base=x+m*(teacher(inp)-x);reference=mse(base,y,pd)
            guard=torch.relu(dl-1.02*reference) if pd.sum()>0 else pred.sum()*0
            if args.arm=='protect':loss=loss+.5*struct+.25*hard+10*guard
            assert torch.isfinite(loss)
            if args.arm=='protect' and not checks and (pn*s).sum()>0:
                g=torch.autograd.grad(struct,model.output.weight,retain_graph=True)[0];checks.append(float(g.abs().sum()));assert checks[-1]>0
            (loss/2).backward()
            terms=dict(total=float(loss.detach()),damage=float(dl.detach()),normal=float(nl.detach()),structure=float(struct.detach()),worst_normal=float(hard.detach()),damage_guard=float(guard.detach()),structure_pixels=float((pn*s).sum()),damage_pixels=float(pd.sum()))
            for k,value in terms.items():window[k].append(value);allterms[k].append(value)
            counts[r['kind']]+=1;counts['effective_structure_microbatches']+=int((pn*s).sum()>0);counts['effective_damage_microbatches']+=int(pd.sum()>0)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if step==1 or step%100==0:
            record=dict(step=step,window_microbatches=len(window['total']),means={k:float(np.mean(v)) for k,v in window.items()},seconds=time.monotonic()-start)
            history.append(record);write(dest/'progress.json',record);print(args.arm,record,flush=True);window.clear()
    model.eval();torch.save(dict(model_config=MODEL_CONFIG,model_state={k:v.detach().cpu() for k,v in model.state_dict().items()},training_protocol_sha256=sha(dest/'training_protocol.json')),dest/'head.pt')
    with torch.no_grad():parity=float((load_head(dest/'head.pt','cuda')(inp)-model(inp)).abs().max())
    assert parity==0 and all(t.grad is None for t in teacher.parameters())
    write(dest/'training.json',dict(steps=p['steps'],microbatches=2*p['steps'],history=history,means={k:float(np.mean(v)) for k,v in allterms.items()},counts=dict(counts),seconds=time.monotonic()-start,structure_gradient_check=checks,reload_max_error=parity,checkpoint_sha256=sha(dest/'head.pt'),detector_hash_unchanged=sha(p['detector'])==p['detector_sha256'],default_changed=False))
    print(args.arm,'COMPLETE',flush=True)
if __name__=='__main__':main()
