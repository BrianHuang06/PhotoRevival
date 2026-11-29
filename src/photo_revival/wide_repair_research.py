"""No-Telea repair: adapt LaMa decoder and width-aware preservation fusion."""
import torch
from torch import nn
from torch.nn import functional as F
from photo_revival.lama_preserve_research import PreserveLaMa,OUT as PREV,ROOT,BASE_SHA,read,write,sha,tensor,tiled
OUT=ROOT/'artifacts/evaluations/wide_repair_20261104'
BAL=ROOT/'artifacts/evaluations/repair_balance_20261104'

def depth(mask):
    e=mask;d=mask
    for _ in range(7):
        e=-F.max_pool2d(-e,3,1,1);d=d+e
    return d/8

class WideFusion(nn.Module):
    def __init__(self,old):
        super().__init__()
        self.local=old.local;self.context=old.context;self.output=old.output
        first=self.local[0];expanded=nn.Conv2d(9,24,3,padding=1).to(first.weight.device)
        with torch.no_grad():
            expanded.weight.zero_();expanded.weight[:,:8].copy_(first.weight);expanded.bias.copy_(first.bias)
        self.local[0]=expanded
    def forward(self,x,candidate,mask,score):
        a=self.local(torch.cat([x,candidate,mask,score,depth(mask)],1))
        b=self.context(F.avg_pool2d(a,4));b=F.interpolate(b,size=a.shape[-2:],mode='bilinear',align_corners=False)
        o=self.output(torch.cat([a,b],1));alpha=o[:,:1].sigmoid()
        proposal=(x+alpha*(candidate-x)+.05*o[:,1:].tanh()).clamp(0,1)
        return x*(1-mask)+proposal*mask,alpha

def make():
    model=PreserveLaMa().load_adapted(PREV/'trained/endpoint.pt').eval()
    model.fusion=WideFusion(model.fusion)
    return model

def load(arm):
    saved=torch.load(OUT/arm/'endpoint.pt',map_location='cpu',weights_only=True)
    assert saved['base_sha256']==BASE_SHA and saved['parent_sha256']==sha(PREV/'trained/endpoint.pt')
    model=make();params=dict(model.lama.named_parameters())
    with torch.no_grad():
        for n,p in saved['decoder'].items():params[n].copy_(p)
    model.fusion.load_state_dict(saved['fusion']);return model.eval()
