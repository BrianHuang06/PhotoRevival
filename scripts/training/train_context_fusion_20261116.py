"""One controlled local-statistics extension of the frozen-detector fusion."""
import sys,argparse,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import train_detector_fusion_20261116_v2 as old
torch,F,np=old.torch,old.F,old.np
read,write,sha=old.read,old.write,old.sha
BASELINE=old.OUT
OUT=old.base.BASE/'context_fusion_20261116'
WEIGHTS=Path('D:/PhotoRevivalData/experiments/context_fusion_20261116')
EXPAND=old.base.BASE/'thin_expansion_20261116/v2'
OriginalFusion=old.Fusion

def box(y,k):
    r=k//2
    return F.avg_pool2d(F.pad(F.avg_pool2d(F.pad(y,(r,r,0,0),mode='reflect'),(1,k),1),(0,0,r,r),mode='reflect'),(k,1),1)

def background_features(rgb):
    # Image-only local statistics; damaged pixels may affect these estimates.
    with torch.autocast(device_type='cuda',enabled=False):
        y=(rgb.float()*rgb.new_tensor([.2126,.7152,.0722])[None,:,None,None]).sum(1,keepdim=True)
        features=[]
        for k in (7,21,63):
            mean=box(y,k);var=(box(y*y,k)-mean*mean).clamp_min(0)
            std=(var+(2/255)**2).sqrt()
            features.extend([mean*2-1,((y-mean)/std).clamp(-4,4)/4,(std*4).clamp(0,1)])
        return torch.cat(features,1)

class ContextFusion(OriginalFusion):
    def __init__(self):
        super().__init__()
        self.background=torch.nn.Conv2d(9,16,1,bias=False)
        torch.nn.init.zeros_(self.background.weight)

    def forward(self,rgb,logits):
        z=logits.float().clamp(-12,12)
        d=self.detail(torch.cat([rgb*2-1,z/12],1))+self.background(background_features(rgb))
        h=self.half_branch(d);c=self.context(h)
        h=self.decode_half(torch.cat([h,F.interpolate(c,size=h.shape[-2:],mode='bilinear',align_corners=False)],1))
        d=self.decode_full(torch.cat([d,F.interpolate(h,size=d.shape[-2:],mode='bilinear',align_corners=False)],1))
        out=self.head(d).float();g=out[:,0:1].sigmoid()
        return g*z[:,0:1]+(1-g)*z[:,1:2]+4*out[:,1:2].tanh()

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);WEIGHTS.mkdir(parents=True,exist_ok=True)
    p=copy.deepcopy(read(BASELINE/'protocol_v2.json'))
    ep=read(EXPAND/'protocol.json')
    assert not set(p['training_sources'])&{c['source'] for c in ep['cases']}
    p.update(authorization='User: first implement judging scratches with surrounding background. Controlled2500-step context fusion, frozen teachers and SDXL; full250+expanded120+8real repair comparison.',
        train_script_sha256=sha(__file__),eval_script_sha256=sha(ROOT/'scripts/evaluation/evaluate_context_fusion_20261116.py'),
        baseline_protocol=str(BASELINE/'protocol_v2.json'),baseline_protocol_sha256=sha(BASELINE/'protocol_v2.json'),
        expansion_protocol=str(EXPAND/'protocol.json'),expansion_protocol_sha256=sha(EXPAND/'protocol.json'),
        architecture='Exact original fusion initialization plus zero144-parameter1x1 projection of9 FP32 local luminance statistics at7/21/63px (mean,signed standardized residual,std), added to16-channel detail feature. Two teachers frozen. Local averages include damage; not clean-background truth.',
        evaluation='Final endpoint only. Native512 stride384 historical exact teacher inference. Original250+6 historical line+8real+120 expanded cases. Threshold only original10source current normalFPR budget;19source and expanded24source separately. Baseline fusion exact masks reproduced. No expanded-set tuning.',
        repair='All250+8real+120expanded, candidate automatic masks, same SDXL LoRA CFG1/1024/.95/28actualsteps/seed42. Hash-verified frozen current/EoMT/fusion baselines; only exact identical masks may reuse outputs. Separate SDXL process.',
        statistics='Paired per-case errors, bright/dark, original19source, unchanged old thin labels and expanded thin/contrast/width, normalFPR/MAE/harm24, missed/selected residual. Source-cluster bootstrap10000,seed20261116. Do not pool old/new distributions.',
        visual_selection='Original fixed6+8real, expanded one stable-SHA representative per24source+all24identity; add worst3 damage and normal regressions per old/new scope vs priorfusion; extra normal-density crop for normal regressions. Source-native crops, not just thumbnails.',
        acceptance='Compared to priorfusion: lower repair visibleMSE in original19source and new96, no bright/dark or thin-recall regression and no normalMAE/FPR regression; include source bootstrap and visual fidelity. Numerical criteria not sufficient. No promotion, extension, checkpoint selection.',
        mechanism='Test explicit local image statistics beyond existing learned neighborhood features. Not an isolated estimate of each statistic or proof of causal background confusion.',
        production_changed=False)
    p['shared_hashes'][str(Path(old.__file__))]=sha(old.__file__)
    p['shared_hashes'][str(BASELINE/'protocol_v2.json')]=sha(BASELINE/'protocol_v2.json')
    p['shared_hashes'][str(EXPAND/'protocol.json')]=sha(EXPAND/'protocol.json')
    for path,h in p['assets'].items():assert sha(path)==h,path
    for path,h in ep['assets'].items():assert sha(path)==h,path
    if (OUT/'protocol_v2.json').exists():assert read(OUT/'protocol_v2.json')==p
    else:write(OUT/'protocol_v2.json',p)
    write(OUT/'preparation.json',dict(passed=True,updates=p['updates'],exact_schedule=True,expanded_training_disjoint=True,trainable_parameters=38626))

def verify():
    p=read(OUT/'protocol_v2.json');assert sha(__file__)==p['train_script_sha256']
    for path,h in p['shared_hashes'].items():assert sha(path)==h,path
    for k in ('eomt_endpoint','segformer_endpoint','segformer_config','schedule_path','eval_parent_protocol','expansion_protocol'):
        assert sha(p[k])==p['schedule_sha256' if k=='schedule_path' else k+'_sha256']
    return p

def implementation_checks():
    p=verify();old.base.setup()
    torch.manual_seed(p['seed']);a=OriginalFusion().cuda().eval()
    torch.manual_seed(p['seed']);b=ContextFusion().cuda().eval()
    assert all(torch.equal(v,b.state_dict()[n]) for n,v in a.state_dict().items())
    x=torch.rand(1,3,512,512,device='cuda');z=torch.randn(1,2,512,512,device='cuda')
    with torch.no_grad():assert torch.equal(a(x,z),b(x,z))
    flat=torch.full_like(x,.4);f=background_features(flat)
    assert torch.isfinite(f).all() and f[:,[1,4,7]].abs().max()<.001
    with torch.no_grad():b.background.weight.fill_(.03)
    with torch.no_grad():b.head.weight.fill_(.02)
    b.train();out=b(x,z);out.square().mean().backward()
    assert b.background.weight.grad.abs().sum()>0
    write(OUT/'feature_implementation_check.json',dict(passed=True,original_parameters_identical=True,initial_outputs_exact=True,flat_input_finite=True,context_gradient_nonzero=True,feature_scales=[7,21,63],extra_parameters=144))

def run(smoke):
    old.OUT=OUT;old.WEIGHTS=WEIGHTS;old.Fusion=ContextFusion;old.verify=verify
    old.run(smoke)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','smoke','train']);a=parser.parse_args()
    if a.stage=='prepare':prepare()
    elif a.stage=='smoke':implementation_checks();run(True)
    else:run(False)
