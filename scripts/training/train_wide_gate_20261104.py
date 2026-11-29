"""One fixed follow-up: explicit fusion oracle, complete/incomplete synthetic supports."""
from pathlib import Path
import sys,os,random,math,time,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch,cv2
from torch.nn import functional as F
from photo_revival.wide_gate_research import OUT,PARENT,make,load,read,write,sha,tensor
from scripts.training.train_lama_preserve_20261104 import norm_l1,gradient

def main():
    OUT.mkdir(parents=True,exist_ok=True);folder=OUT/'gate';folder.mkdir(exist_ok=True)
    if (folder/'training.json').exists():print('TRAINED');return
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    parent=read(PARENT/'protocol.json');rows=read(PARENT/'manifest.json')
    if not (OUT/'protocol.json').exists():
        write(OUT/'manifest.json',rows)
        p=dict(parent);p.update(arms={'gate':{}},seed=202611046,steps=1200,manifest_sha256=sha(OUT/'manifest.json'),parent_sha256=sha(PARENT/'preserve/endpoint.pt'),model_sha256=sha(ROOT/'src/photo_revival/wide_gate_research.py'),
            selection='Same gates and60/20/20 score as first phase; single fixed endpoint. Development sources already inspected in first phase; this is iterative development, not independent confirmation.',
            training_scope='Freeze first-phase preserve decoder. Train only width-aware preservation fusion. Explicit per-pixel optimum blend supervision; 50% of damaged training draws use union(auto mask, known synthetic damage), otherwise unchanged auto mask. Original scores retained. No Telea input/teacher/loss/inference.',
            report_training='本阶段在诊断后追加一档1200步：冻结第一阶段修补网络，只训练保真融合控制。对有破损训练样本，随机一半使用自动遮罩与已知合成破损的并集，其余使用原自动遮罩；正常区域仍含误检控制。融合比例用干净配对目标监督。旧照片推理不补画遮罩，也不使用真实破损标签。',
            limitations=parent['limitations']+['This follow-up was designed after inspecting the first-phase development results and synthetic support probe. All8 development sources are reused; confirmation label here denotes prior source grouping, not a fresh blind confirmation.'])
        write(OUT/'protocol.json',p)
    p=read(OUT/'protocol.json');assert sha(OUT/'manifest.json')==p['manifest_sha256']
    for r in rows:assert sha(r['path'])==r['sha256'] and sha(r['cache'])==r['cache_sha256']
    train=[r for r in rows if r['split']=='train' and any(r['usable'])]
    pools=[[r for r in train if r['kind'] in kinds] for kinds in [('wide_white','wide_dark'),('white_loss','loss'),('scratch','target_scratch','wear'),('normal','target_normal','real_normal')]]
    from torchvision.models import vgg16
    weights=Path.home()/'.cache/torch/hub/checkpoints/vgg16-397923af.pth';feature=vgg16(weights=None);feature.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True));feature=feature.features[:16].cuda().eval().requires_grad_(False)
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    write(OUT/'training_protocol.json',dict(script_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),model_sha256=p['model_sha256'],parent_model_sha256=sha(ROOT/'src/photo_revival/wide_repair_research.py'),vgg_sha256=sha(weights)))
    torch.manual_seed(p['seed']);rng=random.Random(p['seed']);model=make();opt=torch.optim.AdamW(model.fusion.parameters(),lr=2e-4,weight_decay=1e-4)
    start=time.monotonic();history=[];counts=collections.Counter();window=[]
    for step in range(1,p['steps']+1):
        di=rng.randrange(2);pool=pools[(step-1)%4]
        for _ in range(100):
            r=rng.choice(pool)
            if r['usable'][di]:break
        else:raise ValueError('No usable mask')
        with np.load(r['path']) as z:x,y,v,d,s=[z[k] for k in ['x','y','valid','damage',f'score{di}']]
        with np.load(r['cache']) as z:prev=z[f'preserve{di}']
        m=(s>=.1).astype(np.float32);complete=bool(d.any() and rng.random()<.5)
        if complete:m=np.maximum(m,d)
        c=(cv2.distanceTransform(d.astype(np.uint8),cv2.DIST_L2,5)>=4).astype(np.float32)
        if rng.random()<.5:x,y,v,d,s,prev,c,m=[np.flip(z,1).copy() for z in [x,y,v,d,s,prev,c,m]]
        x,y,prev=[tensor(z) for z in [x,y,prev]]
        v,d,s,c,m=[torch.from_numpy(z.astype(np.float32).copy())[None,None].cuda() for z in [v,d,s,c,m]];pd=m*v*d;pn=m*v*(1-d);pc=pd*c
        opt.param_groups[0]['lr']=2e-4*(.1+.9*(1+math.cos(math.pi*(step-1)/p['steps']))/2)
        opt.zero_grad(set_to_none=True);out,proposal,alpha=model(x,m,s)
        direction=proposal-x;oracle=(((y-x)*direction).sum(1,keepdim=True)/(direction.square().sum(1,keepdim=True)+1e-5)).clamp(0,1).detach()
        actionable=(direction.abs().mean(1,keepdim=True)>2/255).float()
        gate=norm_l1(alpha,oracle,pd*actionable)+norm_l1(alpha,torch.zeros_like(alpha),pn*actionable)
        dl=norm_l1(out,y,pd);cl=norm_l1(out,y,pc);nl=norm_l1(out,y,pn);anchor=norm_l1(out,prev,pn)
        pred=x+v*(out-x);target=x+v*(y-x);edge=gradient(pred,target,v)
        with torch.no_grad():fy=feature((F.interpolate(target,(224,224),mode='bilinear',align_corners=False)-mean)/std)
        percept=F.l1_loss(feature((F.interpolate(pred,(224,224),mode='bilinear',align_corners=False)-mean)/std),fy)
        loss=2*dl+2*cl+4*nl+2*anchor+.5*gate+.2*edge+.05*percept
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.fusion.parameters(),1);opt.step()
        counts[r['kind']]+=1;counts['complete_mask_draws' if complete else 'automatic_mask_draws']+=1;window.append([float(z.detach()) for z in [loss,dl,cl,nl,gate]])
        if step%100==0:
            rec=dict(step=step,mean_loss=np.mean(window,0).tolist(),seconds=time.monotonic()-start);window=[];history.append(rec);write(folder/'progress.json',rec);print(rec,flush=True)
    torch.save(dict(fusion=model.fusion.state_dict(),parent_sha256=p['parent_sha256'],protocol_sha256=sha(OUT/'protocol.json')),folder/'endpoint.pt')
    reloaded=load()
    # TorchScript optimizes its execution graph after the first calls. Compare
    # both instances after identical warm-up, not cold versus optimized graphs.
    with torch.inference_mode():
        for _ in range(3):expected=model(x,m,s)[0];actual=reloaded(x,m,s)[0]
        parity=float((actual-expected).abs().max())
    print('WARMED RELOAD ERROR',parity,flush=True)
    assert parity<1e-6 and not any(v.requires_grad for v in model.lama.parameters())
    write(folder/'training.json',dict(steps=p['steps'],seconds=time.monotonic()-start,history=history,sampled_counts=dict(counts),reload_max_error=parity,reload_tolerance=1e-6,reload_warmup_calls=3,checkpoint_sha256=sha(folder/'endpoint.pt'),decoder_frozen=True,no_telea=True))
    print('TRAINED GATE',flush=True)
if __name__=='__main__':main()
