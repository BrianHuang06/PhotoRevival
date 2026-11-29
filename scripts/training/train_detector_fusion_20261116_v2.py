"""Frozen SegFormer + full EoMT, supervised confidence fusion; one final endpoint."""
import sys,time,argparse,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import finetune_eomt_20261115 as base
from photo_revival.native_zoo_detection import _load
from photo_revival.training.precision import training_autocast
torch=base.torch;np=base.np;F=base.F
read,write,sha,arr=base.read,base.write,base.sha,base.arr
OUT=base.BASE/'detector_fusion_20261116'
WEIGHTS=Path('D:/PhotoRevivalData/experiments/detector_fusion_20261116')
EOMT=base.BASE/'eomt_full_finetune_20261115'
CONFIG=base.PRIOR/'detector_calibrated.json'

def block(a,b,stride=1):
    return torch.nn.Sequential(torch.nn.Conv2d(a,b,3,stride=stride,padding=1,bias=False),torch.nn.GroupNorm(4,b),torch.nn.GELU())

class Fusion(torch.nn.Module):
    """RGB and detached teacher logits -> spatial gate plus bounded correction."""
    def __init__(self):
        super().__init__()
        self.detail=block(5,16)
        self.half_branch=block(16,24,2)
        self.context=torch.nn.Sequential(block(24,32,2),block(32,32))
        self.decode_half=block(56,24)
        self.decode_full=block(40,16)
        self.head=torch.nn.Conv2d(16,2,1)
        torch.nn.init.zeros_(self.head.weight)
        with torch.no_grad():self.head.bias.copy_(torch.tensor([2.,0.]))

    def forward(self,rgb,logits):
        z=logits.float().clamp(-12,12)
        d=self.detail(torch.cat([rgb*2-1,z/12],1));h=self.half_branch(d);c=self.context(h)
        h=self.decode_half(torch.cat([h,F.interpolate(c,size=h.shape[-2:],mode='bilinear',align_corners=False)],1))
        d=self.decode_full(torch.cat([d,F.interpolate(h,size=d.shape[-2:],mode='bilinear',align_corners=False)],1))
        out=self.head(d).float();g=out[:,0:1].sigmoid()
        return g*z[:,0:1]+(1-g)*z[:,1:2]+4*out[:,1:2].tanh()

def tensor(a):return torch.from_numpy(a.copy()).cuda().permute(2,0,1).unsqueeze(0).float()/255

def load_teachers(p):
    seg,_=_load(str(CONFIG.resolve()),'cuda')
    e=base.load_model(p['source']['path'])
    saved=torch.load(p['eomt_endpoint'],map_location='cpu',weights_only=True)
    assert saved['protocol_sha256']==p['eomt_protocol_sha256']
    assert set(saved['state_dict'])==set(dict(e.named_parameters()))
    with torch.no_grad():
        for n,v in e.named_parameters():v.copy_(saved['state_dict'][n])
    del saved
    for m in (seg,e):m.eval().requires_grad_(False)
    return seg,e

def teacher_logits(seg,e,x):
    # Frozen inference is FP32, matching historical detector evaluation; no AMP.
    with torch.no_grad():
        s=seg(x)
        mean=x.new_tensor([.485,.456,.406])[None,:,None,None];std=x.new_tensor([.229,.224,.225])[None,:,None,None]
        output=e(pixel_values=(x-mean)/std)
        semantic=base.author.semantic_scores(output)
        q=(semantic[:,base.TARGET].sum(1,keepdim=True)/semantic.sum(1,keepdim=True).clamp_min(1e-8)).clamp(1e-6,1-1e-6)
        return torch.cat([s,torch.logit(q)],1).detach(),semantic.detach()

def state_digest(m):
    digest=hashlib.sha256()
    for n,v in m.state_dict().items():digest.update(n.encode());digest.update(v.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);WEIGHTS.mkdir(parents=True,exist_ok=True)
    parent=read(base.OUT/'protocol.json');et=read(EOMT/'training_complete.json');config=read(CONFIG)
    for path,h in parent['assets'].items():assert sha(path)==h
    assert sha(parent['schedule_path'])==parent['schedule_sha256']
    assert sha(et['endpoint'])==et['endpoint_sha256'] and sha(config['checkpoint'])==config['checkpoint_sha256']
    evalpath=ROOT/'scripts/evaluation/evaluate_detector_fusion_20261116_v2.py'
    shared=[Path(base.__file__),ROOT/'src/photo_revival/native_zoo_detection.py',ROOT/'src/photo_revival/line_method_models.py',ROOT/'src/photo_revival/detector_zoo_models.py',ROOT/'src/photo_revival/training/precision.py',ROOT/'scripts/evaluation/infer_author_eomt.py',Path(base.author.RUNTIME)/'transformers/models/eomt_dinov3/modeling_eomt_dinov3.py']
    p=dict(date='2026-11-16',authorization='User requests frozen two detectors, train fusion, compare all250 plus thin-line and normal FPR, then same SDXL repair.',
        train_script_sha256=sha(__file__),eval_script_sha256=sha(evalpath),shared_hashes={str(x):sha(x) for x in shared},
        source=parent['source'],assets=parent['assets'],schedule_path=parent['schedule_path'],schedule_sha256=parent['schedule_sha256'],
        training_sources=parent['training_sources'],calibration_sources=parent['calibration_sources'],assessment_sources=parent['assessment_sources'],
        eomt_endpoint=et['endpoint'],eomt_endpoint_sha256=et['endpoint_sha256'],eomt_protocol_sha256=sha(EOMT/'protocol.json'),
        segformer_config=str(CONFIG),segformer_config_sha256=sha(CONFIG),segformer_endpoint=config['checkpoint'],segformer_endpoint_sha256=config['checkpoint_sha256'],
        eval_parent_protocol=parent['eval_parent_protocol'],eval_parent_protocol_sha256=parent['eval_parent_protocol_sha256'],
        updates=2500,seed=2026111601,batch_size=1,lr=.0003,weight_decay=.0001,warmup=50,gradient_clip=1.,
        architecture='RGB+two detached logits, native512 full16/half24/quarter32 features; spatial convex-logit gate plus4*tanh residual. Initial gate sigmoid(2), residual0. Only fusion is trainable; confidence-level fusion, not backbone feature fusion.',
        supervision='Trusted positive/negative independently mean BCE, faint/untrusted ignored. Replay only:0.1*(positive+negative separately mean squared probability distance to frozen current SegFormer). No pseudo GT from union. Exact prior2500 sample sequence.',
        precision='Fusion CUDA BF16 autocast, FP32 masters/AdamW/loss; both frozen teacher forwards FP32 as explicit inference exception, same FP32 evaluation, no GradScaler.',
        final_endpoint_only=True,smoke='3 updates material/replay/clean, then fresh seed/model/optimizer restart; frozen full state digests before/after and no gradients.',
        evaluation='All250material+6line+8real native512/stride384; fusion tile sigmoid Hann average. Frozen current and full EoMT calibrated comparators. Threshold only same10source current normal-FPR quantile budget, 19source assessment separately. Fixed0.5 secondary; no sweep or selected checkpoints.',
        visual_selection='All8real+6line+6fixedmaterial;max TP gain and FP increase per tone vs each comparator, deduplicated.',
        repair='All250+8real automatic calibrated fusion masks, same latest SDXL LoRA CFG1/long-side1024/strength0.95/28steps/seed42, compare verified prior current and full EoMT outputs.2 baseline reproduction probes. No oracle masks.',
        repair_statistics='Per-image equal mean visible/all-damage MSE and normalMAE;bright/dark,19source,paired counts,source-cluster bootstrap10000; native reference crops fixed6+8real+hash4per tone+worst5 damage/normal+best5 damage+remaining5.',
        acceptance='Versus both calibrated comparators:19source bright/dark recall no regression, normalFPR no worse than current,6line recall no worse than current. Final repair visible error lower than both overall and each tone with normalMAE no worse, plus native visual structure protection; numeric gates necessary not sufficient. No promotion or automatic extension.',production_changed=False)
    assert not set(p['training_sources'])&set(p['calibration_sources']+p['assessment_sources'])
    if (OUT/'protocol_v2.json').exists():assert read(OUT/'protocol_v2.json')==p
    else:write(OUT/'protocol_v2.json',p)
    write(OUT/'preparation.json',dict(passed=True,assets_verified=len(p['assets']),sources=len(p['training_sources']),source_disjoint=True,updates=2500))
    return p

def verify():
    p=read(OUT/'protocol_v2.json');assert sha(__file__)==p['train_script_sha256']
    for path,h in p['shared_hashes'].items():assert sha(path)==h
    for k in ('eomt_endpoint','segformer_endpoint','segformer_config','schedule_path','eval_parent_protocol'):
        hk='schedule_sha256' if k=='schedule_path' else k+'_sha256';assert sha(p[k])==p[hk]
    return p

def run(smoke=False):
    p=verify();base.setup();torch.manual_seed(p['seed']);torch.cuda.manual_seed_all(p['seed'])
    if not smoke:assert read(OUT/'implementation_check.json')['passed'] and not (WEIGHTS/'endpoint.pt').exists()
    seg,e=load_teachers(p);before=[state_digest(m) for m in (seg,e)]
    m=Fusion().cuda().float().train();init=state_digest(m)
    opt=torch.optim.AdamW(m.parameters(),lr=p['lr'],weight_decay=p['weight_decay'])
    schedule=read(p['schedule_path'])
    if smoke:schedule=[next(x for x in schedule if x['kind']==k) for k in ('material','replay','clean')]
    logs=[];start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    for i,item in enumerate(schedule):
        a,pos,neg=base.sample(item);x=tensor(a);z,sem=teacher_logits(seg,e,x);del sem
        pm=torch.from_numpy(pos).cuda();nm=torch.from_numpy(neg).cuda();opt.zero_grad(set_to_none=True)
        with training_autocast():out=m(x,z)[0,0]
        assert out.dtype==torch.float32
        positive=F.softplus(-out[pm]).mean() if pm.any() else out.sum()*0
        negative=F.softplus(out[nm]).mean();retention=out.sum()*0
        if item['kind']=='replay':
            target=z[0,0].sigmoid();pred=out.sigmoid()
            retention=F.mse_loss(pred[pm],target[pm])+F.mse_loss(pred[nm],target[nm])
        loss=positive+negative+.1*retention;assert torch.isfinite(loss)
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        for group in opt.param_groups:group['lr']=p['lr']*min((i+1)/p['warmup'],1.)
        opt.step();logs.append(dict(step=i+1,kind=item['kind'],loss=float(loss.detach()),positive=float(positive.detach()),negative=float(negative.detach()),retention=float(retention.detach()),gradient=float(norm)))
        if (i+1)%25==0 or smoke:
            progress=dict(stage='smoke' if smoke else 'training',step=i+1,total=len(schedule),seconds=time.monotonic()-start,loss=logs[-1]['loss'],peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
            write(OUT/('smoke_progress.json' if smoke else 'progress.json'),progress);print(base.json.dumps(progress),flush=True)
            write(OUT/('smoke_logs.json' if smoke else 'training_logs.json'),logs)
    assert before==[state_digest(q) for q in (seg,e)]
    assert all(not v.requires_grad and v.grad is None for q in (seg,e) for v in q.parameters())
    assert state_digest(m)!=init and all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in m.parameters())
    assert all(v.dtype==torch.float32 for st in opt.state.values() for v in st.values() if torch.is_tensor(v))
    result=dict(passed=True,updates=len(schedule),seconds=time.monotonic()-start,teacher_state_hashes=before,both_teachers_unchanged=True,both_teachers_no_grad=True,fp32_master_optimizer=True,bf16_fusion=True,trainable_parameters=sum(v.numel() for v in m.parameters()),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,final_loss=logs[-1]['loss'])
    if smoke:write(OUT/'implementation_check.json',result)
    else:
        torch.save(dict(state_dict=m.cpu().state_dict(),protocol_sha256=sha(OUT/'protocol_v2.json'),updates=2500),WEIGHTS/'endpoint.pt')
        write(OUT/'training_complete.json',dict(result,endpoint=str(WEIGHTS/'endpoint.pt'),endpoint_sha256=sha(WEIGHTS/'endpoint.pt')))
    print('SMOKE_PASSED' if smoke else 'TRAINING_COMPLETE',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','smoke','train']);args=parser.parse_args()
    if args.stage=='prepare':prepare()
    else:run(args.stage=='smoke')
