"""Correct known false positives without learning broader damage recall.

Same data/schedule/initialization as the first attempt. Replace positive expansion
objective with baseline-logit retention. Teacher is training-only, export unchanged.
"""
from pathlib import Path
import sys,os,time,math,argparse
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['HF_HUB_OFFLINE']='1'
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,torch,cv2
import torch.nn.functional as F
from scripts.training import train_structure_preserve_20261104 as base
from photo_revival.native_zoo_detection import _load
from photo_revival import detector_zoo_models as models
from photo_revival.current_restoration import CONFIG,HEAD
read,write,sha=base.read,base.write,base.sha
OUT=ROOT/'artifacts/evaluations/structure_anchor_20261104'

def main():
    OUT.mkdir(exist_ok=True);old=read(base.OUT/'protocol.json');manifest=read(base.OUT/'data_manifest.json')
    p={**old,'previous_attempt':str(base.OUT),'previous_protocol_sha256':sha(base.OUT/'protocol.json'),
        'loss':'Only correct baseline-positive known-normal pixels toward score<=.03 (logit hinge squared,weight1); preserve teacher logits on all ground-truth damage (smoothL1 weight2, extra squared shortfall weight2 for previously detected damage); soft distill remaining valid pixels(weight.10). No positive BCE/Dice that expands damage recall.',
        'runner_sha256':sha(__file__),'selection_rule':old['selection_rule'],
        'change_reason':'First supervised attempt increased both damage recall and normal false positives. Keep data, initialization, step budget and evaluation gates fixed; isolate corrective training objective.',
        'limitations':old['limitations']+['Selection data inspected during first attempt; this is an adaptive development follow-up. Confirmation set is historically observed, not a fresh blind test.']}
    write(OUT/'data_manifest.json',manifest);p['data_manifest_sha256']=sha(OUT/'data_manifest.json');write(OUT/'protocol.json',p)
    pools=base.load_samples();torch.manual_seed(base.SEED);torch.cuda.manual_seed_all(base.SEED);rng=np.random.default_rng(base.SEED)
    cfg=read(CONFIG);teacher,_=_load(str(CONFIG),'cuda');model=models.build('segformer_b0',pretrained=False).cuda();model.load_state_dict(teacher.state_dict());models.training_mode(model);model.encoder.requires_grad_(False).eval()
    opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=p['decoder_lr'],weight_decay=1e-4)
    replay=['structure_normal','structure_line','normal','line'];logs=[];start=time.monotonic();cut=math.log(.1/.9);normal_target=math.log(.03/.97)
    for step in range(p['steps']):
        xs=[];ys=[]
        for kind in ['real',replay[step%4]]:
            pool=pools['train',kind];x,y,_=pool[int(rng.integers(len(pool)))];rotation=int(rng.integers(4));x=np.rot90(x,rotation);y=np.rot90(y,rotation)
            if rng.random()<.5:x=np.fliplr(x);y=np.fliplr(y)
            xs.append(np.clip(x.astype('float32')*rng.uniform(.95,1.05),0,255));ys.append(y.copy())
        x=torch.from_numpy(np.stack(xs)).permute(0,3,1,2).cuda()/255;y=torch.from_numpy(np.stack(ys)).cuda()
        with torch.no_grad():tz=teacher(x)[:,0]
        opt.zero_grad(set_to_none=True);z=model(x)[:,0];loss=z.sum()*0;correct_loss=z.sum()*0;anchor=z.sum()*0
        for i in range(2):
            valid=y[i]!=255;pos=y[i]==1;normal=y[i]==0;correct=normal&(tz[i]>=cut)
            part=z[i].sum()*0
            if correct.any():
                cl=F.relu(z[i][correct]-normal_target).square().mean();part+=cl;correct_loss+=cl/2
            if pos.any():
                al=F.smooth_l1_loss(z[i][pos],tz[i][pos]);part+=2*al;anchor+=al/2
            retained=pos&(tz[i]>=cut)
            if retained.any():part+=2*F.relu(tz[i][retained]-z[i][retained]-.10).square().mean()
            other=valid&~correct&~pos
            if other.any():part+=.10*F.smooth_l1_loss(z[i][other],tz[i][other])
            loss+=part/2
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad],1.,error_if_nonfinite=True);opt.step()
        logs.append(dict(step=step+1,loss=float(loss.detach()),correction=float(correct_loss.detach()),anchor=float(anchor.detach())))
        if (step+1)%50==0:
            progress=dict(step=step+1,loss=float(np.mean([r['loss'] for r in logs[-50:]])),seconds=time.monotonic()-start);write(OUT/'training_progress.json',progress);print('TRAIN',progress,flush=True)
        if step+1 in p['checkpoints']:
            folder=OUT/f'step{step+1:04d}';folder.mkdir(exist_ok=True);state={k:v.detach().cpu() for k,v in model.state_dict().items()}
            assert all(torch.equal(v,teacher.state_dict()[k].cpu()) for k,v in state.items() if k.startswith('encoder.'))
            torch.save(dict(state_dict=state,arm='segformer_b0',protocol_sha256=sha(OUT/'protocol.json')),folder/'endpoint.pt')
            new={**cfg,'checkpoint':str(folder/'endpoint.pt'),'checkpoint_sha256':sha(folder/'endpoint.pt'),'protocol':str(OUT/'protocol.json'),'protocol_sha256':sha(OUT/'protocol.json'),'experiment_arm':'normal_correction_with_logit_retention','threshold':.1,'real_validation':'pending'}
            write(folder/'detector.json',new)
    write(OUT/'training.json',dict(steps=p['steps'],seconds=time.monotonic()-start,logs=logs,encoder_unchanged=True,parameters=sum(v.numel() for v in model.parameters()),trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),single_detector_export=True))
    print('TRAINING_COMPLETE',flush=True)

if __name__=='__main__':
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    main()
