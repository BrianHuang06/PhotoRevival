"""Current A training entry: frozen full-flow pairs, BF16 by default, new run directory."""
from pathlib import Path
import sys,argparse,time,random
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
import torch
from photo_revival.face_loss_research import read,write,sha,tensor,plane,l1,mse,gradient
from photo_revival.telea_residual_pilot import load_head,MODEL_CONFIG
from photo_revival.current_restoration import HEAD,CONFIG
from photo_revival.training.precision import DEFAULT_PRECISION,validate_precision,a_forward

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True,help='New experiment directory; refuses existing protocol/checkpoint.')
    p.add_argument('--manifest',type=Path,default=ROOT/'artifacts/evaluations/fullflow_A_20261107/manifest.json')
    p.add_argument('--initial',type=Path,default=HEAD)
    p.add_argument('--precision',choices=['bf16','fp32'],default=DEFAULT_PRECISION)
    p.add_argument('--steps',type=int,default=1200);p.add_argument('--seed',type=int,default=20261107)
    p.add_argument('--lr',type=float,default=2e-5);p.add_argument('--normal-weight',type=float,default=1.)
    p.add_argument('--damage-weight',type=float,default=1.);p.add_argument('--edge-weight',type=float,default=.1)
    return p

def main(args):
    if args.steps<1 or args.lr<=0 or min(args.normal_weight,args.damage_weight,args.edge_weight)<0 or args.normal_weight+args.damage_weight<=0:raise ValueError('Invalid training budget/loss weights.')
    validate_precision(args.precision)
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if any((out/f).exists() for f in ['protocol.json','head.pt']):raise FileExistsError('Use a new output directory; frozen runs are never overwritten.')
    torch.set_num_threads(4);torch.manual_seed(args.seed);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=read(args.manifest);train=[r for r in rows if r['split']=='train' and r['full_selected'] and r.get('local_selected',1)]
    train_sources={r['source'] for r in train};held_sources={r['source'] for r in rows if r['split']!='train'}
    assert not train_sources&held_sources
    for r in train:assert sha(r['path'])==r['sha256']
    pools=[[r for r in train if r['kind']=='normal'],[r for r in train if r['kind']!='normal']]
    if not all(pools):raise ValueError('Need normal and damaged training samples.')
    rng=random.Random(args.seed);schedule=[[rng.choice(pool) for pool in pools] for _ in range(args.steps)]
    write(out/'schedule.json',[[r['id'] for r in pair] for pair in schedule])
    before=sha(HEAD);detector_sha=sha(CONFIG)
    write(out/'protocol.json',dict(precision=args.precision,parameter_dtype='float32',loss_dtype='float32',final_residual_dtype='float32',grad_scaler=False,
        steps=args.steps,microbatches_per_update=2,seed=args.seed,lr=args.lr,weights=dict(normal=args.normal_weight,damage=args.damage_weight,edge=args.edge_weight),
        initial=str(args.initial.resolve()),initial_sha256=sha(args.initial),manifest=str(args.manifest.resolve()),manifest_sha256=sha(args.manifest),schedule_sha256=sha(out/'schedule.json'),
        training_sources=len(train_sources),held_sources=len(held_sources),input='Frozen production full_mask/full_telea, native512/core384',
        implementation_sha256=sha(__file__),precision_helper_sha256=sha(ROOT/'src/photo_revival/training/precision.py'),
        torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),default_changed=False))
    model=load_head(args.initial,'cuda').train().requires_grad_(True);opt=torch.optim.Adam(model.parameters(),lr=args.lr);history=[];window=[];start=time.monotonic()
    for step,pair in enumerate(schedule,1):
        opt.zero_grad(set_to_none=True)
        for r in pair:
            with np.load(r['path']) as z:
                x,y=tensor(z['x']),tensor(z['y']);m,t=plane(z['full_mask']),tensor(z['full_telea']);v,d=plane(z['valid']),plane(z['damage'])
            inp=torch.cat([2*x-1,2*t-1,m,torch.zeros((1,7,512,512),device='cuda')],1)
            pred=a_forward(model,inp,args.precision);restored=x+m*(pred-x)
            dl=mse(restored,y,m*v*d);nl=l1(restored,y,m*v*(1-d));edge=gradient(y+v*(restored-y),y,v)
            loss=args.damage_weight*dl+args.normal_weight*nl+args.edge_weight*edge
            assert loss.dtype==torch.float32 and torch.isfinite(loss)
            (loss/2).backward();window.append([float(dl.detach()),float(nl.detach()),float(edge.detach())])
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
        if step%100==0 or step==args.steps:
            entry=dict(step=step,damage_normal_edge=np.mean(window,axis=0).tolist(),seconds=time.monotonic()-start);history.append(entry);window=[];write(out/'progress.json',history);print(entry,flush=True)
    model.eval();torch.save(dict(model_config=MODEL_CONFIG,model_state={k:v.detach().cpu() for k,v in model.state_dict().items()},protocol_sha256=sha(out/'protocol.json'),precision=args.precision),out/'head.pt')
    with torch.no_grad():
        error=float((model(inp)-load_head(out/'head.pt','cuda')(inp)).abs().max())
    assert error==0 and sha(HEAD)==before and sha(CONFIG)==detector_sha
    write(out/'training.json',dict(steps=args.steps,precision=args.precision,history=history,reload_fp32_max_error=error,checkpoint_sha256=sha(out/'head.pt'),default_changed=False,status='training_completed_not_quality_evaluated'))

if __name__=='__main__':main(parser().parse_args())
