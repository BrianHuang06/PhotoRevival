"""Matched no-Telea fine-tunes with center reconstruction and normal protection."""
from pathlib import Path
import sys,os,math,time,random,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch,cv2
from torch.nn import functional as F
from photo_revival.wide_repair_research import OUT,PREV,make,load,read,write,sha,tensor,BASE_SHA
from scripts.training.train_lama_preserve_20261104 import norm_l1,gradient

def main():
    p=read(OUT/'protocol.json');assert sha(OUT/'manifest.json')==p['manifest_sha256']
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=read(OUT/'manifest.json')
    for r in rows:assert sha(r['path'])==r['sha256'] and sha(r['cache'])==r['cache_sha256']
    train=[r for r in rows if r['split']=='train' and any(r['usable'])]
    pools=[[r for r in train if r['kind'] in kinds] for kinds in [('wide_white','wide_dark'),('white_loss','loss'),('scratch','target_scratch','wear'),('normal','target_normal','real_normal')]]
    from torchvision.models import vgg16
    weights=Path.home()/'.cache/torch/hub/checkpoints/vgg16-397923af.pth';feature=vgg16(weights=None);feature.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True));feature=feature.features[:16].cuda().eval().requires_grad_(False)
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    frozen=dict(script_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),model_sha256=sha(ROOT/'src/photo_revival/wide_repair_research.py'),vgg_sha256=sha(weights))
    if (OUT/'training_protocol.json').exists():assert read(OUT/'training_protocol.json')==frozen
    else:write(OUT/'training_protocol.json',frozen)
    for arm,w in p['arms'].items():
        folder=OUT/arm;folder.mkdir(exist_ok=True)
        if (folder/'training.json').exists():continue
        torch.manual_seed(p['seed']);rng=random.Random(p['seed']);model=make();decoder=[v for v in model.lama.parameters() if v.requires_grad]
        initial={n:v.detach().cpu().clone() for n,v in model.lama.named_parameters() if v.requires_grad}
        opt=torch.optim.AdamW([dict(params=decoder,lr=p['decoder_lr']),dict(params=model.fusion.parameters(),lr=p['fusion_lr'])],weight_decay=1e-4)
        start=time.monotonic();history=[];counts=collections.Counter();window=[]
        for step in range(1,p['steps']+1):
            di=rng.randrange(2);pool=pools[(step-1)%4]
            for _ in range(100):
                r=rng.choice(pool)
                if r['usable'][di]:break
            else:raise ValueError('No usable mask')
            with np.load(r['path']) as z:x,y,v,d,s=[z[k] for k in ['x','y','valid','damage',f'score{di}']]
            with np.load(r['cache']) as z:prev=z[f'preserve{di}']
            c=(cv2.distanceTransform(d.astype(np.uint8),cv2.DIST_L2,5)>=4).astype(np.float32)
            if rng.random()<.5:x,y,v,d,s,prev,c=[np.flip(z,1).copy() for z in [x,y,v,d,s,prev,c]]
            x,y,prev=[tensor(z) for z in [x,y,prev]]
            v,d,s,c=[torch.from_numpy(z.astype(np.float32).copy())[None,None].cuda() for z in [v,d,s,c]];m=(s>=.1).float();pd=m*v*d;pn=m*v*(1-d);pc=pd*c
            fraction=.1+.9*(1+math.cos(math.pi*(step-1)/p['steps']))/2
            for group,lr in zip(opt.param_groups,[p['decoder_lr'],p['fusion_lr']]):group['lr']=lr*fraction
            opt.zero_grad(set_to_none=True);out,proposal,alpha=model(x,m,s)
            dl=norm_l1(out,y,pd);core=norm_l1(out,y,pc)+.5*norm_l1(proposal,y,pc);nl=norm_l1(out,y,pn);anchor=norm_l1(out,prev,pn)
            prediction=x+v*(out-x);target=x+v*(y-x);edge=gradient(prediction,target,v)
            with torch.no_grad():fy=feature((F.interpolate(target,(224,224),mode='bilinear',align_corners=False)-mean)/std)
            perception=F.l1_loss(feature((F.interpolate(prediction,(224,224),mode='bilinear',align_corners=False)-mean)/std),fy)
            loss=w['damage']*dl+w['core']*core+w['normal']*nl+w['anchor']*anchor+.2*edge+.05*perception
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_([*decoder,*model.fusion.parameters()],1);opt.step()
            counts[r['kind']]+=1;window.append([float(z.detach()) for z in [loss,dl,core,nl,anchor]])
            if step%100==0:
                record=dict(step=step,mean_loss=np.mean(window,0).tolist(),seconds=time.monotonic()-start);window=[];history.append(record);write(folder/'progress.json',record);print(arm,record,flush=True)
        saved=model.adapted_state();saved.update(base_sha256=BASE_SHA,parent_sha256=p['parent_sha256'],protocol_sha256=sha(OUT/'protocol.json'))
        torch.save(saved,folder/'endpoint.pt')
        with torch.inference_mode():expected=model(x,m,s)[0]
        reloaded=load(arm)
        with torch.inference_mode():parity=float((reloaded(x,m,s)[0]-expected).abs().max())
        assert parity==0
        changes={n:float((v.detach().cpu()-initial[n]).abs().mean()) for n,v in model.lama.named_parameters() if v.requires_grad};assert all(v>0 for v in changes.values())
        write(folder/'training.json',dict(steps=p['steps'],seconds=time.monotonic()-start,history=history,sampled_counts=dict(counts),decoder_changes=changes,reload_max_error=parity,checkpoint_sha256=sha(folder/'endpoint.pt'),no_telea=True))
        del reloaded,model,opt;torch.cuda.empty_cache();print('TRAINED',arm,flush=True)
if __name__=='__main__':main()
