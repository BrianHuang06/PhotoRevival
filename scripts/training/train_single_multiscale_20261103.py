"""Fixed-budget single-detector training: real labels, type supervision and replay.

The auxiliary type head exists only during training. Export is the unchanged
SegFormerLine architecture, usable by the frozen native512 detector loader.
No historical comparison image or author pseudo-label is used for training.
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['HF_HUB_OFFLINE'] = '1'
from pathlib import Path
import sys, json, time, hashlib
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
import numpy as np
import cv2, torch
import torch.nn.functional as F
from PIL import Image
from photo_revival import detector_zoo_models as models
from photo_revival.current_restoration import CONFIG, HEAD
from scripts.data.build_mixed_damage_diagnostic import line_layer, apply_layer

OUT = ROOT/'artifacts/evaluations/single_multiscale_20261103'
PREVIOUS = ROOT/'artifacts/evaluations/artefact_real_training_20261103'
NORMAL = ROOT/'artifacts/evaluations/normal_texture_pilot_20261102'
SEED = 2026110307
TARGET = [1,2,3,4,5,6,7,9,13]

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p, value): Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
def grouped(labels):
    result=np.full(labels.shape,255,np.uint8)
    result[labels==0]=0
    for value,classes in [(1,[4,5,7,9]),(2,[1,2,13]),(3,[3,6])]: result[np.isin(labels,classes)]=value
    return result

def prepare():
    old=read(PREVIOUS/'protocol.json'); normal=read(NORMAL/'protocol.json')
    baseline=read(CONFIG)
    expanded=read(ROOT/'artifacts/evaluations/author_detection_expanded_20261103/protocol.json')['items']
    heavy=read(ROOT/'artifacts/evaluations/heavy_detector_comparison_20261103/protocol.json')['items']
    earlier=read(ROOT/'artifacts/evaluations/author_eomt_originals_20261103/protocol.json')['items']
    wanted={r['sha256'] for r in heavy+earlier}
    comparison=[r for r in expanded if r['sha256'] in wanted]
    train_hashes={r['image_sha256'] for r in old['train']}
    assert not train_hashes & {r['sha256'] for r in comparison}
    p=dict(seed=SEED,steps=1800,batch_size=2,train=old['train'],validation=old['validation'],
        split_source=str(PREVIOUS/'protocol.json'),split_sha256=sha(PREVIOUS/'protocol.json'),
        comparison=comparison,targets=TARGET,ignored=[8,10,11,12,14,15,255],
        normal_sources={k:normal['sources'][k] for k in ['13','17','121','42','72']},
        heldout_normal_sources={str(k):normal['sources'][str(k)] for k in normal['heldout_from_this_finetune']},
        sample_schedule='One real-label crop plus one replay crop per step; replay alternates synthetic lines and clean texture',
        real_scales='3 native512 crops, 2 half-scale crops, 1 whole-photo longest512 crop per training photo',
        auxiliary='4-class head from shared quarter-resolution fused features: clean, lines/folds/cracks/hair, material loss/peel/puncture, dust/dirt; discarded at export',
        loss='per-image valid BCE (positive weight 2) + 0.25 Dice when positives exist + 0.15 hardest 5% normal BCE; auxiliary CE weight 0.2, class weights [1,2,2,2]',
        encoder_lr=1e-5,decoder_lr=1e-4,auxiliary_lr=1e-4,
        thresholds=[.1,.5],primary_threshold=.1,selection='Final fixed 1800-step model; both thresholds fixed before training; no photo-specific tuning',
        initial_config=str(CONFIG),initial_config_sha256=sha(CONFIG),initial_checkpoint_sha256=baseline['checkpoint_sha256'],
        repair_checkpoint=str(HEAD),repair_sha256=sha(HEAD),runner_sha256=sha(__file__),
        external_teacher=False,manual_repair_masks=False,default_changed=False,
        limitations=['33 validation photos held out from this training, but previously reviewed; not blind.',
                    'Historical photos are regression cases, not unbiased generalization estimates; same-scene variants may occur.',
                    'Replay uses five previously reviewed normal crops; normal structure diversity remains limited.',
                    'Global context is a training scale; inference remains one native512 tiled detector, not a global-context second network.',
                    'This bundle tests feasibility, not the individual causal contribution of each training change.'])
    write(OUT/'protocol.json',p)
    print('FROZEN',len(p['train']),'train',len(p['validation']),'validation',len(comparison),'historical',flush=True)
    return p

def patches(p,rng):
    real=[]
    for index,row in enumerate(p['train']):
        assert sha(ROOT/row['image'])==row['image_sha256']
        assert sha(ROOT/row['annotation'])==row['annotation_sha256']
        with Image.open(ROOT/row['image']) as im: a=np.array(im.convert('RGB'))
        with Image.open(ROOT/row['annotation']) as im: labels=grouped(np.array(im))
        h,w=labels.shape
        for scale,kinds in [(1.,[1,2,0]),(.5,[2,0]),(512/max(h,w),[-1])]:
            nh,nw=max(1,round(h*scale)),max(1,round(w*scale))
            x=cv2.resize(a,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
            y=cv2.resize(labels,(nw,nh),interpolation=cv2.INTER_NEAREST)
            padding=((0,max(0,512-nh)),(0,max(0,512-nw)))
            x=np.pad(x,(*padding,(0,0)),mode='reflect');y=np.pad(y,padding,constant_values=255)
            for kind in kinds:
                loc=np.flatnonzero(y==kind)
                if loc.size:
                    cy,cx=divmod(int(rng.choice(loc)),y.shape[1])
                    top=int(np.clip(cy-rng.integers(64,449),0,y.shape[0]-512))
                    left=int(np.clip(cx-rng.integers(64,449),0,y.shape[1]-512))
                else: top=int(rng.integers(y.shape[0]-511));left=int(rng.integers(y.shape[1]-511))
                real.append((x[top:top+512,left:left+512].copy(),y[top:top+512,left:left+512].copy()))
        if (index+1)%25==0: print('PREPARE',index+1,flush=True)
    clean=[];synthetic=[]
    for row in p['normal_sources'].values():
        assert sha(row['crop'])==row['crop_sha256']
        with Image.open(row['crop']) as im: a=np.array(im.convert('RGB'))
        clean.append((a,np.zeros(a.shape[:2],np.uint8)))
    for i in range(160):
        a=clean[i%len(clean)][0];alpha,paint,_=line_layer({'line_seed':SEED*1000+i})
        x=apply_layer(a,alpha,paint)
        visible=(np.max(np.abs(x.astype(np.int16)-a.astype(np.int16)),axis=2)>=3)&(alpha>0)
        y=np.zeros(a.shape[:2],np.uint8);y[(alpha>0)&~visible]=255;y[visible]=1
        synthetic.append((x,y))
    return real,clean,synthetic

def train(p):
    if (OUT/'trained/detector.json').exists(): return
    rng=np.random.default_rng(SEED);real,clean,synthetic=patches(p,rng)
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    cfg=read(CONFIG);assert sha(cfg['checkpoint'])==cfg['checkpoint_sha256']
    model=models.build('segformer_b0',pretrained=False).cuda()
    model.load_state_dict(torch.load(cfg['checkpoint'],map_location='cpu',weights_only=True)['state_dict'])
    models.training_mode(model)
    auxiliary=torch.nn.Conv2d(64,4,1).cuda()
    captured={}
    hook=model.fuse.register_forward_hook(lambda module,inputs,output: captured.update(coarse=output))
    opt=torch.optim.AdamW([
        dict(params=[v for n,v in model.named_parameters() if n.startswith('encoder.')],lr=p['encoder_lr']),
        dict(params=[v for n,v in model.named_parameters() if not n.startswith('encoder.')],lr=p['decoder_lr']),
        dict(params=auxiliary.parameters(),lr=p['auxiliary_lr'])],weight_decay=1e-4)
    logs=[];start=time.monotonic()
    for step in range(p['steps']):
        pools=[real,synthetic if step%2==0 else clean];xs=[];ys=[]
        for pool in pools:
            x,y=pool[int(rng.integers(len(pool)))];rotation=int(rng.integers(4))
            x=np.rot90(x,rotation);y=np.rot90(y,rotation)
            if rng.random()<.5: x=np.fliplr(x);y=np.fliplr(y)
            xs.append(np.clip(x.astype(np.float32)*rng.uniform(.9,1.1),0,255));ys.append(y.copy())
        x=torch.from_numpy(np.stack(xs)).permute(0,3,1,2).cuda()/255
        y=torch.from_numpy(np.stack(ys).astype(np.int64)).cuda()
        opt.zero_grad(set_to_none=True);z=model(x)[:,0];loss=z.sum()*0
        for i in range(2):
            valid=y[i]!=255;target=((y[i]>0)&valid).float();normal=y[i]==0
            if valid.any():
                part=F.binary_cross_entropy_with_logits(z[i][valid],target[valid],pos_weight=z.new_tensor(2.))
                if target.any():
                    probability=z[i].sigmoid()*valid
                    part=part+.25*(1-(2*(probability*target).sum()+1)/(probability.sum()+target.sum()+1))
                if normal.any():
                    normal_loss=F.softplus(z[i][normal]);part=part+.15*normal_loss.topk(max(1,normal_loss.numel()//20)).values.mean()
                loss=loss+part/2
        az=auxiliary(captured['coarse']);ay=F.interpolate(y[:,None].float(),size=az.shape[-2:],mode='nearest')[:,0].long()
        av=ay!=255;safe=ay.masked_fill(~av,0)
        aw=az.new_tensor([1,2,2,2])[safe]*av
        # Equivalent weighted CE, avoiding CUDA's nondeterministic 2D NLL kernel.
        an=-F.log_softmax(az,dim=1).gather(1,safe[:,None])[:,0]
        al=(an*aw).sum()/aw.sum().clamp_min(1)
        loss=loss+.2*al
        assert torch.isfinite(loss)
        loss.backward();torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(auxiliary.parameters()),1.,error_if_nonfinite=True);opt.step()
        logs.append(dict(loss=float(loss.detach()),auxiliary=float(al.detach())))
        if (step+1)%100==0:
            progress=dict(step=step+1,loss=float(np.mean([r['loss'] for r in logs[-100:]])),seconds=time.monotonic()-start)
            write(OUT/'training_progress.json',progress);print('TRAIN',progress,flush=True)
    hook.remove();captured.clear();model.eval()
    # Export contains one standard detector only. Check reload parity before saving config.
    folder=OUT/'trained';folder.mkdir(exist_ok=True)
    state={k:v.detach().cpu() for k,v in model.state_dict().items()}
    torch.save(dict(state_dict=state,arm='segformer_b0',protocol_sha256=sha(OUT/'protocol.json')),folder/'endpoint.pt')
    check=models.build('segformer_b0',pretrained=False).cuda().eval();check.load_state_dict(state)
    with torch.inference_mode(): error=float((model(x[:1])-check(x[:1])).abs().max())
    assert error==0
    new={**cfg,'checkpoint':str(folder/'endpoint.pt'),'checkpoint_sha256':sha(folder/'endpoint.pt'),
         'protocol':str(OUT/'protocol.json'),'protocol_sha256':sha(OUT/'protocol.json'),
         'threshold':.1,'real_validation':'pending','experiment_arm':'single_multiscale_aux_replay'}
    write(folder/'detector.json',new)
    write(OUT/'training.json',dict(steps=p['steps'],logs=logs,seconds=time.monotonic()-start,real_patches=len(real),synthetic_patches=len(synthetic),clean_patches=len(clean),export_reload_max_error=error,auxiliary_head_exported=False))
    print('TRAINING_COMPLETE',flush=True)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=read(OUT/'protocol.json') if (OUT/'protocol.json').exists() else prepare()
    assert p['runner_sha256']==sha(__file__);assert p['initial_config_sha256']==sha(CONFIG)
    train(p)
