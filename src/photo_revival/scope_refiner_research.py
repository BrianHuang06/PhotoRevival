"""Image/score conditioned support correction and no-Telea center replacement."""
from pathlib import Path
import numpy as np,torch,cv2
from torch import nn
from torch.nn import functional as F
from photo_revival.lama_preserve_research import ROOT,BASE,BASE_SHA,read,write,sha,tensor,tiled as lama_tiled
OUT=ROOT/'artifacts/evaluations/scope_expansion_20261104'
DETECTOR=ROOT/'artifacts/evaluations/targeted_pairs_20261103/trained/detector.json'

class ScopeRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        def block(a,b):return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.SiLU(),nn.Conv2d(b,b,3,padding=1),nn.SiLU())
        self.e1=block(4,24);self.e2=block(24,48);self.e3=block(48,96);self.mid=block(96,128)
        self.d3=block(224,96);self.d2=block(144,48);self.d1=block(72,24);self.last=nn.Conv2d(24,1,1)
        nn.init.zeros_(self.last.weight);nn.init.zeros_(self.last.bias)
    def forward(self,x,s):
        a=self.e1(torch.cat([x,s],1));b=self.e2(F.avg_pool2d(a,2));c=self.e3(F.avg_pool2d(b,2));z=self.mid(F.avg_pool2d(c,2))
        z=self.d3(torch.cat([F.interpolate(z,size=c.shape[-2:],mode='bilinear',align_corners=False),c],1))
        z=self.d2(torch.cat([F.interpolate(z,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1))
        z=self.d1(torch.cat([F.interpolate(z,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1))
        prior=torch.logit(s.clamp(.0001,.9999)).clamp(-5,5)
        return prior+self.last(z)

def load():
    saved=torch.load(OUT/'trained/endpoint.pt',map_location='cpu',weights_only=True)
    assert saved['protocol_sha256']==sha(OUT/'protocol.json')
    model=ScopeRefiner().cuda().eval();model.load_state_dict(saved['state_dict']);return model

def score_image(model,a,score):
    from photo_revival.native_zoo_detection import NativeZooScratchDetector
    h,w=score.shape;pad=((0,max(0,512-h)),(0,max(0,512-w)));x=np.pad(a,(*pad,(0,0)),mode='reflect');s=np.pad(score,pad,mode='reflect')
    sums=np.zeros(s.shape,np.float32);weights=np.zeros(s.shape,np.float32);win=np.maximum(np.outer(np.hanning(512),np.hanning(512)),.05).astype(np.float32)
    with torch.inference_mode():
        for top in NativeZooScratchDetector.positions(s.shape[0]):
            for left in NativeZooScratchDetector.positions(s.shape[1]):
                tile=np.s_[top:top+512,left:left+512]
                q=model(tensor(x[tile]),torch.from_numpy(s[tile].astype(np.float32).copy())[None,None].cuda()).sigmoid()[0,0].cpu().numpy()
                sums[tile]+=q*win;weights[tile]+=win
    z=(sums/weights)[:h,:w];assert np.isfinite(z).all();return z

def load_repair():
    assert sha(BASE)==BASE_SHA
    return torch.jit.load(str(BASE),map_location='cuda').eval()

def repair(model,a,mask):
    # Only a 2px inside-boundary transition mixes original pixels. Deep core is
    # entirely generated; support is selected by the learned score, never GT.
    raw=lama_tiled(model,a,mask,np.zeros(mask.shape,np.float32),adapted=False)
    weight=np.minimum(cv2.distanceTransform((mask>0).astype(np.uint8),cv2.DIST_L2,5)/2.,1.)[...,None]
    out=np.clip(np.rint(a*(1-weight)+raw*weight),0,255).astype(np.uint8)
    assert np.array_equal(out[mask==0],a[mask==0]);return out
