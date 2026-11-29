"""Train support completion from exact injected positives and real normal labels."""
from pathlib import Path
import sys,os,math,time,random,collections,functools
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch,cv2
from torch.nn import functional as F
from photo_revival.scope_refiner_research import OUT,ScopeRefiner,load,read,write,sha

@functools.lru_cache(maxsize=96)
def arrays(path,reference):
    with np.load(path) as z:a=z['image'];s=z['score'];y=z['labels'];d=z['damage'];valid=z['valid']
    if reference:
        with np.load(reference) as z:q=z['score']
        weak=(cv2.dilate(d,np.ones((7,7),np.uint8))==0)&(valid>0)
    else:q=np.zeros(y.shape,np.float16);weak=np.zeros(y.shape,bool)
    core=(cv2.distanceTransform(d.astype(np.uint8),cv2.DIST_L2,5)>=4).astype(np.float32)
    return a,s,y,q,weak,core

def main():
    p=read(OUT/'protocol.json');folder=OUT/'trained';folder.mkdir(exist_ok=True)
    if (OUT/'training.json').exists():print('TRAINED');return
    assert sha(OUT/'manifest.json')==p['manifest_sha256'];rows=read(OUT/'manifest.json')
    for r in rows:assert sha(r['path'])==r['sha256']
    train=[r for r in rows if r['split']=='train'];synth=[r for r in train if r['kind'] in ['wide_white','wide_dark','peel_wear']];real=[r for r in train if r['kind']=='real'];normal=[r for r in train if r['kind']=='normal_control']+[r for r in train if r['kind']=='reviewed_normal']*6
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.manual_seed(p['seed']);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    write(OUT/'training_protocol.json',dict(script_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),model_sha256=p['model_sha256'],loss='normalized positive BCE with center weight3 +2 normalized real/reviewed negative BCE +.25 hardest5% negative BCE +.15 weak reference-score BCE only outside injected support; no clean claims on weak backgrounds',schedule='two samples per step: synth+normal, real+synth, synth+normal, real+normal; horizontal flips; fixed3600 steps;12 newly screened normal ROIs have6x sampling weight, not6x source count'))
    rng=random.Random(p['seed']);model=ScopeRefiner().cuda();opt=torch.optim.AdamW(model.parameters(),lr=p['lr'],weight_decay=1e-4);history=[];window=[];counts=collections.Counter();start=time.monotonic()
    for step in range(1,p['steps']+1):
        pools=[(synth,normal),(real,synth),(synth,normal),(real,normal)][(step-1)%4];batch=[]
        for pool in pools:
            r=rng.choice(pool);items=arrays(r['path'],r.get('reference',''))
            if rng.random()<.5:items=tuple(np.flip(z,1).copy() for z in items)
            batch.append(items);counts[r['kind']]+=1
        a,s,y,q,w,c=[np.stack([b[k] for b in batch]) for k in range(6)]
        x=torch.from_numpy(a.copy()).float().permute(0,3,1,2).cuda()/255
        s,q,c=[torch.from_numpy(z.astype(np.float32).copy()).cuda() for z in [s,q,c]];y=torch.from_numpy(y.copy()).cuda();w=torch.from_numpy(w.copy()).cuda()
        opt.param_groups[0]['lr']=p['lr']*(.1+.9*(1+math.cos(math.pi*(step-1)/p['steps']))/2)
        opt.zero_grad(set_to_none=True);logits=model(x,s[:,None])[:,0];loss=logits.sum()*0
        for j in range(2):
            pos=y[j]==1;neg=y[j]==0
            if pos.any():
                bce=F.softplus(-logits[j][pos]);weight=1+2*c[j][pos];loss=loss+(bce*weight).sum()/weight.sum()
            if neg.any():
                bce=F.softplus(logits[j][neg]);loss=loss+2*bce.mean()+.25*bce.topk(max(1,bce.numel()//20)).values.mean()
            if w[j].any():loss=loss+.15*F.binary_cross_entropy_with_logits(logits[j][w[j]],q[j][w[j]])
        loss=loss/2;assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();window.append(float(loss.detach()))
        if step%200==0:
            rec=dict(step=step,loss=float(np.mean(window)),seconds=time.monotonic()-start);window=[];history.append(rec);write(OUT/'progress.json',rec);print(rec,flush=True)
    torch.save(dict(state_dict=model.state_dict(),protocol_sha256=sha(OUT/'protocol.json')),folder/'endpoint.pt');other=load();model.eval()
    with torch.inference_mode():delta=float((model(x,s[:,None])-other(x,s[:,None])).abs().max())
    assert delta<1e-6
    write(OUT/'training.json',dict(steps=p['steps'],seconds=time.monotonic()-start,history=history,sampled_counts=dict(counts),checkpoint_sha256=sha(folder/'endpoint.pt'),reload_max_error=delta,default_changed=False))
    print('TRAINING COMPLETE',flush=True)
if __name__=='__main__':main()
