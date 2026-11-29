"""Research-only LaMa decoder adaptation with an original-image preservation path."""
from pathlib import Path
import hashlib, json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('D:/PhotoRevivalData/models/lama_training_20261104/big-lama.pt')
BASE_SHA = '7ba7aa7ac37a4d41fdbbeba3a2af7ead18058552997e3a3cd1a3b2210c9e6b4c'
OUT = ROOT/'artifacts/evaluations/lama_preserve_20261104'
OLD = ROOT/'artifacts/evaluations/targeted_pairs_20261103'
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while b := f.read(4*1024**2): h.update(b)
    return h.hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def tensor(a, device='cuda'):
    return torch.from_numpy(np.asarray(a).copy()).float().permute(2,0,1)[None].to(device)/255

class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.Conv2d(8,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,24,3,padding=1),nn.SiLU())
        self.context=nn.Sequential(nn.Conv2d(24,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,48,3,padding=1),nn.SiLU())
        self.output=nn.Sequential(nn.Conv2d(72,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,4,1))
        nn.init.zeros_(self.output[-1].weight);nn.init.zeros_(self.output[-1].bias)
        with torch.no_grad(): self.output[-1].bias[0]=2
    def forward(self,x,candidate,mask,score):
        a=self.local(torch.cat([x,candidate,mask,score],1))
        b=self.context(F.avg_pool2d(a,4));b=F.interpolate(b,size=a.shape[-2:],mode='bilinear',align_corners=False)
        o=self.output(torch.cat([a,b],1));alpha=o[:,:1].sigmoid()
        proposal=(x+alpha*(candidate-x)+.05*o[:,1:].tanh()).clamp(0,1)
        return x*(1-mask)+proposal*mask, alpha

class PreserveLaMa(nn.Module):
    def __init__(self,device='cuda'):
        super().__init__()
        assert sha(BASE)==BASE_SHA
        self.lama=torch.jit.load(str(BASE),map_location=device).eval()
        self.fusion=Fusion().to(device)
        for n,p in self.lama.named_parameters():
            # Freeze all FFC context blocks and BN statistics. Adapt decoder convolutions only.
            p.requires_grad_(any(n.startswith(f'model.generator.model.{i}.') for i in [24,27,30,34]))
    def forward(self,x,mask,score):
        proposal=self.lama(x,mask)
        result,alpha=self.fusion(x,proposal,mask,score)
        return result,proposal,alpha
    def adapted_state(self):
        return dict(decoder={n:p.detach().cpu() for n,p in self.lama.named_parameters() if p.requires_grad},fusion=self.fusion.state_dict())
    def load_adapted(self,path):
        saved=torch.load(path,map_location='cpu',weights_only=True)
        assert saved['base_sha256']==BASE_SHA
        params=dict(self.lama.named_parameters())
        with torch.no_grad():
            for n,p in saved['decoder'].items():params[n].copy_(p)
        self.fusion.load_state_dict(saved['fusion'])
        return self

def tiled(model,array,mask,score,adapted=True):
    """Native512, 64-pixel context, core384. Same spatial policy as A."""
    h,w=mask.shape;pad=((64,((h+383)//384)*384-h+64),(64,((w+383)//384)*384-w+64))
    pa=np.pad(array,(*pad,(0,0)),mode='reflect');pm=np.pad(mask,pad,mode='reflect');ps=np.pad(score,pad,mode='reflect')
    result=array.copy()
    with torch.inference_mode():
        for y in range(0,h,384):
            for x in range(0,w,384):
                rh,rw=min(384,h-y),min(384,w-x);support=mask[y:y+rh,x:x+rw]>0
                if not support.any():continue
                region=np.s_[y:y+512,x:x+512]
                xx=tensor(pa[region]);mm=torch.from_numpy((pm[region]>0).astype(np.float32))[None,None].cuda()
                ss=torch.from_numpy(ps[region].astype(np.float32))[None,None].cuda()
                pred=model(xx,mm,ss)[0] if adapted else model(xx,mm)
                assert torch.isfinite(pred).all()
                z=np.clip(np.rint(pred[0,:,64:64+rh,64:64+rw].permute(1,2,0).cpu().numpy()*255),0,255).astype(np.uint8)
                result[y:y+rh,x:x+rw][support]=z[support]
    assert not np.any(result[mask==0]!=array[mask==0])
    return result
