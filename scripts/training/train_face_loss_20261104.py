"""Matched A fine-tuning: generic preservation versus additional semantic face losses."""
from pathlib import Path
import sys,os,time,random,argparse,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch,numpy as np,cv2
from photo_revival.face_loss_research import *
from photo_revival.telea_residual_pilot import load_head,MODEL_CONFIG
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['control','face'],required=True);args=ap.parse_args()
    p=read(OUT/'protocol.json');assert sha(OUT/'manifest.json')==p['manifest_sha256'];assert sha(p['A'])==p['A_sha256']
    folder=OUT/args.arm;folder.mkdir(exist_ok=True)
    if (folder/'head.pt').exists():print('ALREADY TRAINED');return
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.manual_seed(p['seed']);np.random.seed(p['seed']);random.seed(p['seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=read(OUT/'manifest.json');train=[r for r in rows if r['split']=='train' and r['selected_valid']>0]
    for r in rows:assert sha(r['path'])==r['sha256']
    normal=[r for r in train if r['face'] and r['kind']=='normal'];damage=[r for r in train if r['face'] and r['kind']!='normal'];replay=[r for r in train if not r['face']]
    assert normal and damage and replay
    rng=random.Random(p['seed']);schedule=[]
    for step in range(p['steps']):schedule.append(rng.choice(replay if step%4==3 else normal if step%4==0 else damage))
    write(folder/'schedule.json',[r['id'] for r in schedule])
    model=load_head(p['A'],'cuda').train().requires_grad_(True);teacher=recognition() if args.arm=='face' else None
    opt=torch.optim.Adam(model.parameters(),lr=p['learning_rate']);targets={};history=[];start=time.monotonic();identity_gradient=None
    write(folder/'protocol.json',dict(arm=args.arm,parent_protocol_sha256=sha(OUT/'protocol.json'),runner_sha256=sha(__file__),implementation_sha256=sha(ROOT/'src/photo_revival/face_loss_research.py'),schedule_sha256=sha(folder/'schedule.json'),teacher_sha256=sha(WEIGHTS/'recognition_arcface_ir_se50.pth') if teacher is not None else None))
    for step,r in enumerate(schedule,1):
        a,x,y,t,m,v,d,inp=load_pair(r);opt.zero_grad(set_to_none=True)
        out=x+m*(model(inp)-x);pd=v*m*d;pn=v*m*(1-d)
        dl=mse(out,y,pd);nl=l1(out,y,pn);edge=gradient(y+v*(out-y),y,v)
        loss=dl+nl+.1*edge;identity=out.sum()*0;localnormal=out.sum()*0;localdamage=out.sum()*0
        if teacher is not None and r['face']:
            grid=torch.from_numpy(a['grid'])[None].cuda();local=plane(a['local'])
            if r['source'] not in targets:
                with torch.no_grad():targets[r['source']]=teacher(2*align(y,grid)-1).detach()
            # Unknown surroundings are fixed to target in both teacher inputs.
            feat=teacher(2*align(y+v*(out-y),grid)-1)
            identity=(1-(feat*targets[r['source']]).sum(1)).mean()
            localnormal=l1(out,y,pn*local);localdamage=l1(out,y,pd*local)
            if identity_gradient is None and identity.detach().item()>1e-6:
                g=torch.autograd.grad(identity,out,retain_graph=True)[0];identity_gradient=float(g.abs().sum());assert identity_gradient>0
            loss=loss+.05*identity+.5*localnormal+.2*localdamage
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if step==1 or step%40==0:
            record=dict(step=step,loss=float(loss.detach()),damage_mse=float(dl.detach()),normal_l1=float(nl.detach()),identity=float(identity.detach()),localnormal=float(localnormal.detach()),localdamage=float(localdamage.detach()),seconds=time.monotonic()-start)
            history.append(record);write(folder/'progress.json',record);print(args.arm,record,flush=True)
    model.eval();state=dict(model_config=MODEL_CONFIG,model_state={k:v.detach().cpu() for k,v in model.state_dict().items()},experiment_protocol_sha256=sha(folder/'protocol.json'))
    torch.save(state,folder/'head.pt')
    with torch.no_grad():expected=model(inp).cpu();actual=load_head(folder/'head.pt','cuda')(inp).cpu()
    parity=float((expected-actual).abs().max());assert parity==0
    if teacher is not None:assert all(v.grad is None for v in teacher.parameters()) and identity_gradient is not None
    write(folder/'training.json',dict(steps=p['steps'],seconds=time.monotonic()-start,history=history,schedule_sha256=sha(folder/'schedule.json'),checkpoint_sha256=sha(folder/'head.pt'),identity_gradient_l1=identity_gradient,teacher_frozen=True,reload_max_error=parity,sample_counts=dict(collections.Counter(r['kind'] for r in schedule)),default_changed=False))
    print(args.arm,'COMPLETE',flush=True)
if __name__=='__main__':main()
