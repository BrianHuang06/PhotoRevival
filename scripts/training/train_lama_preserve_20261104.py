"""One fixed-budget decoder/fusion adaptation; never overwrite retained A."""
from pathlib import Path
import sys,os,time,random,math,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch,cv2
from torch.nn import functional as F
from photo_revival.lama_preserve_research import OUT,BASE_SHA,PreserveLaMa,tensor,read,write,sha

def norm_l1(a,b,m):
    return ((a-b).abs()*m).sum()/(m.sum()*a.shape[1]).clamp_min(1)
def gradient(a,b,v):
    vx=v[:,:,:,1:]*v[:,:,:,:-1];vy=v[:,:,1:,:]*v[:,:,:-1,:]
    return norm_l1(a[:,:,:,1:]-a[:,:,:,:-1],b[:,:,:,1:]-b[:,:,:,:-1],vx)+norm_l1(a[:,:,1:,:]-a[:,:,:-1,:],b[:,:,1:,:]-b[:,:,:-1,:],vy)
def main():
    p=read(OUT/'protocol.json');assert sha(OUT/'manifest.json')==p['manifest_sha256']
    if (OUT/'trained/endpoint.pt').exists():print('TRAINED ALREADY');return
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.manual_seed(p['seed']);np.random.seed(p['seed']);random.seed(p['seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=read(OUT/'manifest.json');train=[r for r in rows if r['split']=='train' and max(r['automatic_selected'])>0]
    damage=[r for r in train if r['damage_pixels']>0];normal=[r for r in train if r['damage_pixels']==0]
    for r in rows:assert sha(r['path'])==r['sha256']
    vgg_path=Path.home()/'.cache/torch/hub/checkpoints/vgg16-397923af.pth'
    frozen=dict(protocol_sha256=sha(OUT/'protocol.json'),runner_sha256=sha(__file__),
        implementation_sha256=sha(ROOT/'src/photo_revival/lama_preserve_research.py'),perceptual_weights_sha256=sha(vgg_path))
    write(OUT/'training_protocol.json',frozen)
    from torchvision.models import vgg16
    feature=vgg16(weights=None);feature.load_state_dict(torch.load(vgg_path,map_location='cpu',weights_only=True))
    feature=feature.features[:16].cuda().eval().requires_grad_(False)
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    model=PreserveLaMa();decoder=[v for v in model.lama.parameters() if v.requires_grad]
    initial={n:v.detach().cpu().clone() for n,v in model.lama.named_parameters() if v.requires_grad}
    opt=torch.optim.AdamW([dict(params=decoder,lr=p['decoder_lr']),dict(params=model.fusion.parameters(),lr=p['fusion_lr'])],weight_decay=1e-4)
    rng=random.Random(p['seed']);history=[];counts=collections.Counter();start=time.monotonic()
    for step in range(1,p['steps']+1):
        detector=rng.randrange(2);pool=normal if step%4==0 else damage
        for retry in range(50):
            r=rng.choice(pool)
            with np.load(r['path']) as z:
                x=z['x'];y=z['y'];valid=z['valid'];dam=z['damage'];score=z[f'score{detector}']
            m=(score>=.1).astype(np.uint8)
            if rng.random()<.25:
                k=rng.choice([3,5,7]);m=cv2.dilate(m,np.ones((k,k),np.uint8))
            if (m*valid).any():break
        else:raise ValueError('No valid selected training pixels')
        if rng.random()<.5:x,y,valid,dam,score,m=[np.flip(z,1).copy() for z in [x,y,valid,dam,score,m]]
        x=tensor(x);y=tensor(y)
        v,d,s,m=[torch.from_numpy(z.astype(np.float32).copy())[None,None].cuda() for z in [valid,dam,score,m]]
        fraction=.1+.9*(1+math.cos(math.pi*(step-1)/p['steps']))/2
        for group,lr in zip(opt.param_groups,[p['decoder_lr'],p['fusion_lr']]):group['lr']=lr*fraction
        opt.zero_grad(set_to_none=True)
        out,proposal,alpha=model(x,m,s)
        pd=v*m*d;pn=v*m*(1-d)
        dl=norm_l1(out,y,pd);nl=norm_l1(out,y,pn)
        # Unknown pixels are identical in both perceptual inputs and carry no gradient.
        pred=x+v*(out-x);target=x+v*(y-x)
        edge=gradient(pred,target,v)
        predsmall=F.interpolate(pred,(224,224),mode='bilinear',align_corners=False)
        targetsmall=F.interpolate(target,(224,224),mode='bilinear',align_corners=False)
        with torch.no_grad():fy=feature((targetsmall-mean)/std)
        perceptual=F.l1_loss(feature((predsmall-mean)/std),fy)
        loss=dl+2*nl+.2*edge+.05*perceptual
        assert torch.isfinite(loss)
        loss.backward();torch.nn.utils.clip_grad_norm_([*decoder,*model.fusion.parameters()],1.)
        opt.step();counts[r['kind']]+=1;counts['detector'+str(detector)]+=1
        if step==1 or step%40==0:
            record=dict(step=step,loss=float(loss.detach()),damage_l1=float(dl.detach()),normal_l1=float(nl.detach()),
                        edge=float(edge.detach()),perceptual=float(perceptual.detach()),elapsed_seconds=time.monotonic()-start)
            history.append(record);write(OUT/'training_progress.json',record);print(record,flush=True)
    model.eval();state=model.adapted_state();state.update(base_sha256=BASE_SHA,protocol_sha256=frozen['protocol_sha256'],training_protocol_sha256=sha(OUT/'training_protocol.json'))
    folder=OUT/'trained';folder.mkdir(exist_ok=True);torch.save(state,folder/'endpoint.pt')
    with torch.inference_mode():expected=model(x,m,s)[0].cpu()
    reloaded=PreserveLaMa().load_adapted(folder/'endpoint.pt').eval()
    with torch.inference_mode():actual=reloaded(x,m,s)[0].cpu()
    parity=float((expected-actual).abs().max());assert parity<1e-7
    changes={n:float((v.detach().cpu()-initial[n]).abs().mean()) for n,v in model.lama.named_parameters() if v.requires_grad}
    assert all(v>0 for v in changes.values())
    write(OUT/'training.json',dict(steps=p['steps'],seconds=time.monotonic()-start,history=history,sampled_counts=dict(counts),
        decoder_mean_changes=changes,reload_max_error=parity,checkpoint_sha256=sha(folder/'endpoint.pt'),
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),default_changed=False))
    print('TRAINING COMPLETE',flush=True)
if __name__=='__main__':main()
