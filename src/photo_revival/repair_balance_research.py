"""Learned local-fill correction to the frozen preservation repair model."""
from pathlib import Path
import numpy as np,torch,cv2
from torch import nn
from torch.nn import functional as F
from photo_revival.lama_preserve_research import OUT as PREV,ROOT,read,write,sha,tensor
OUT=ROOT/'artifacts/evaluations/repair_balance_20261104'

class BalanceHead(nn.Module):
    def __init__(self):
        super().__init__()
        def conv(i,o):return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.SiLU(),nn.Conv2d(o,o,3,padding=1),nn.SiLU())
        self.e1=conv(11,24);self.e2=conv(24,48);self.mid=conv(48,96)
        self.d2=conv(144,48);self.d1=conv(72,24);self.output=nn.Conv2d(24,4,1)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        with torch.no_grad():self.output.bias[0]=-3
    def forward(self,x,preserve,telea,mask,score):
        a=self.e1(torch.cat([x,preserve,telea,mask,score],1));b=self.e2(F.avg_pool2d(a,2));z=self.mid(F.avg_pool2d(b,2))
        z=self.d2(torch.cat([F.interpolate(z,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1))
        z=self.d1(torch.cat([F.interpolate(z,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1));o=self.output(z)
        gate=o[:,:1].sigmoid();proposal=(preserve+gate*(telea-preserve)+.04*o[:,1:].tanh()).clamp(0,1)
        return x*(1-mask)+proposal*mask,gate

def fill(a,mask):
    # Full image maxside1024/radius3, exactly the existing production Telea path.
    from PIL import Image
    im=Image.fromarray(a);im.thumbnail((1024,1024),Image.Resampling.LANCZOS)
    m=np.array(Image.fromarray(mask).resize(im.size,Image.Resampling.NEAREST))
    z=cv2.inpaint(np.array(im),m,3,cv2.INPAINT_TELEA)
    z=np.array(Image.fromarray(z).resize((a.shape[1],a.shape[0]),Image.Resampling.BICUBIC));out=a.copy();out[mask>0]=z[mask>0]
    return out

def tiled(head,a,preserve,telea,mask,score):
    h,w=mask.shape;pad=((64,((h+383)//384)*384-h+64),(64,((w+383)//384)*384-w+64))
    images=[np.pad(z,(*pad,(0,0)),mode='reflect') for z in [a,preserve,telea]]
    mm=np.pad(mask,pad,mode='reflect');ss=np.pad(score,pad,mode='reflect');out=a.copy()
    with torch.inference_mode():
        for y in range(0,h,384):
            for x in range(0,w,384):
                rh,rw=min(384,h-y),min(384,w-x);support=mask[y:y+rh,x:x+rw]>0
                if not support.any():continue
                region=np.s_[y:y+512,x:x+512];xx=[tensor(z[region]) for z in images]
                m=torch.from_numpy((mm[region]>0).astype(np.float32))[None,None].cuda();s=torch.from_numpy(ss[region].astype(np.float32))[None,None].cuda()
                pred,_=head(*xx,m,s);assert torch.isfinite(pred).all()
                z=np.clip(np.rint(pred[0,:,64:64+rh,64:64+rw].permute(1,2,0).cpu().numpy()*255),0,255).astype(np.uint8)
                out[y:y+rh,x:x+rw][support]=z[support]
    assert not np.any(out[mask==0]!=a[mask==0]);return out

def load(name):
    saved=torch.load(OUT/name/'endpoint.pt',map_location='cpu',weights_only=True)
    assert saved['preserve_sha256']==sha(PREV/'trained/endpoint.pt')
    head=BalanceHead().cuda();head.load_state_dict(saved['state_dict']);return head.eval()
