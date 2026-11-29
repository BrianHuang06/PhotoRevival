"""Matched two-strength training with explicit normal-detail preservation."""
from pathlib import Path
import sys,os,time,random,math,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch,cv2
from torch.nn import functional as F
from photo_revival.repair_balance_research import OUT,PREV,BalanceHead,read,write,sha,tensor
from scripts.training.train_lama_preserve_20261104 import norm_l1,gradient

def main():
    p=read(OUT/'protocol.json');assert sha(OUT/'manifest.json')==p['manifest_sha256']
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=read(OUT/'manifest.json')
    for r in rows:assert sha(r['path'])==r['sha256'] and sha(r['cache'])==r['cache_sha256']
    train=[r for r in rows if r['split']=='train' and any(r['usable'])]
    pools=[[r for r in train if r['kind'] in kinds] for kinds in [('scratch','target_scratch'),('white_loss','loss'),('scratch','target_scratch','wear'),('normal','target_normal','real_normal')]]
    from torchvision.models import vgg16
    weights=Path.home()/'.cache/torch/hub/checkpoints/vgg16-397923af.pth';feature=vgg16(weights=None)
    feature.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True));feature=feature.features[:16].cuda().eval().requires_grad_(False)
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    frozen=dict(runner_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),model_sha256=sha(ROOT/'src/photo_revival/repair_balance_research.py'),perceptual_sha256=sha(weights))
    if (OUT/'training_protocol.json').exists():assert read(OUT/'training_protocol.json')==frozen
    else:write(OUT/'training_protocol.json',frozen)
    for arm,weights in p['arms'].items():
        folder=OUT/arm;folder.mkdir(exist_ok=True)
        if (folder/'training.json').exists():continue
        torch.manual_seed(p['seed']);rng=random.Random(p['seed']);head=BalanceHead().cuda();opt=torch.optim.AdamW(head.parameters(),lr=2e-4,weight_decay=1e-4)
        start=time.monotonic();counts=collections.Counter();history=[];window=[]
        for step in range(1,p['steps']+1):
            di=rng.randrange(2);pool=pools[(step-1)%4]
            for _ in range(100):
                r=rng.choice(pool)
                if r['usable'][di]:break
            else:raise ValueError('No usable automatic mask')
            with np.load(r['path']) as z:x,y,v,d,s=[z[k] for k in ['x','y','valid','damage',f'score{di}']]
            with np.load(r['cache']) as z:prev,telea=z[f'preserve{di}'],z[f'telea{di}']
            if rng.random()<.5:x,y,v,d,s,prev,telea=[np.flip(z,1).copy() for z in [x,y,v,d,s,prev,telea]]
            x,y,prev,telea=[tensor(z) for z in [x,y,prev,telea]]
            v,d,s=[torch.from_numpy(z.astype(np.float32).copy())[None,None].cuda() for z in [v,d,s]];m=(s>=.1).float();pd=m*v*d;pn=m*v*(1-d)
            opt.param_groups[0]['lr']=2e-4*(.1+.9*(1+math.cos(math.pi*(step-1)/p['steps']))/2)
            opt.zero_grad(set_to_none=True);out,g=head(x,prev,telea,m,s)
            dl=norm_l1(out,y,pd);nl=norm_l1(out,y,pn);anchor=norm_l1(out,prev,pn)
            direction=telea-prev;oracle=(((y-prev)*direction).sum(1,keepdim=True)/(direction.square().sum(1,keepdim=True)+1e-5)).clamp(0,1)
            actionable=(direction.abs().mean(1,keepdim=True)>2/255).float()
            gate_loss=norm_l1(g,oracle,pd*actionable)+norm_l1(g,oracle,pn*actionable)
            prediction=x+v*(out-x);target=x+v*(y-x);edge=gradient(prediction,target,v)
            with torch.no_grad():fy=feature((F.interpolate(target,(224,224),mode='bilinear',align_corners=False)-mean)/std)
            perceptual=F.l1_loss(feature((F.interpolate(prediction,(224,224),mode='bilinear',align_corners=False)-mean)/std),fy)
            loss=weights['damage_weight']*dl+weights['normal_weight']*nl+weights['anchor_weight']*anchor+.1*gate_loss+.2*edge+.05*perceptual
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1);opt.step()
            counts[r['kind']]+=1;window.append([float(z.detach()) for z in [loss,dl,nl,anchor]])
            if step%100==0:
                record=dict(step=step,mean_loss_components=np.mean(window,axis=0).tolist(),seconds=time.monotonic()-start);window=[];history.append(record)
                write(folder/'progress.json',record);print(arm,record,flush=True)
        saved=dict(state_dict=head.state_dict(),preserve_sha256=p['preserve_sha256'],protocol_sha256=sha(OUT/'protocol.json'),arm=arm)
        torch.save(saved,folder/'endpoint.pt');head.eval()
        with torch.inference_mode():expected=head(x,prev,telea,m,s)[0]
        reload=BalanceHead().cuda().eval();reload.load_state_dict(torch.load(folder/'endpoint.pt',map_location='cpu',weights_only=True)['state_dict'])
        with torch.inference_mode():error=float((reload(x,prev,telea,m,s)[0]-expected).abs().max())
        assert error==0
        write(folder/'training.json',dict(steps=p['steps'],seconds=time.monotonic()-start,history=history,sampled_counts=dict(counts),checkpoint_sha256=sha(folder/'endpoint.pt'),reload_max_error=error))
        print('TRAINED',arm,flush=True)
if __name__=='__main__':main()
