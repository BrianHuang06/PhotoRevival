"""Controlled residual detail adapters; local adaptation of DSConv sampling.

Reference: https://arxiv.org/abs/2307.08388 and YaoleiQi/DSCNet,
DSCNet_2D_opensource/Code/DRIVE/S3_DSConv_pro.py (read 2026-10-25).
This is not the full DSCNet: no topology loss, new backbone or decoder.
We retain only active perpendicular increments, accumulate from an anchored
center, and use border-clamped bilinear samples as in the author's pro version.
Two directions share one offset predictor; GroupNorm/GELU and a zero-output
residual projection integrate the operator into our existing scratch detector.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from photo_revival import line_method_models as lines

ARMS=("conv","snake")
KERNEL=7
INIT_SEED=2026102507


def accumulate(increments):
    """Six perpendicular steps -> seven ordered points, center exactly zero."""
    center=increments.shape[1]//2
    left=increments[:,:center].flip(1).cumsum(1).flip(1)
    right=increments[:,center:].cumsum(1)
    return torch.cat((left,torch.zeros_like(increments[:,:1]),right),1)


def coordinates(increments,axis):
    b,_,h,w=increments.shape
    offsets=accumulate(increments.float())
    delta=torch.arange(-3,4,device=increments.device,dtype=torch.float32)[None,:,None,None]
    y=torch.arange(h,device=increments.device,dtype=torch.float32)[None,None,:,None]
    x=torch.arange(w,device=increments.device,dtype=torch.float32)[None,None,None,:]
    if axis==0:y=y+offsets;x=x+delta+torch.zeros_like(offsets)
    elif axis==1:x=x+offsets;y=y+delta+torch.zeros_like(offsets)
    else:raise ValueError(axis)
    return y.clamp(0,h-1),x.clamp(0,w-1)


def sample(feature,increments,axis):
    # FP32 coordinates prevent half precision position quantization at native512.
    with torch.autocast(device_type=feature.device.type,enabled=False):
        b,c,h,w=feature.shape;y,x=coordinates(increments,axis)
        grid=torch.stack((2*x/max(w-1,1)-1,2*y/max(h-1,1)-1),-1)
        grid=grid.permute(0,2,3,1,4).reshape(b,h,w*KERNEL,2)
        value=F.grid_sample(feature.float(),grid,mode="bilinear",padding_mode="border",align_corners=True)
        return value.reshape(b,c,h,w,KERNEL).permute(0,1,4,2,3).reshape(b,c*KERNEL,h,w)


class SnakeAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.offset=nn.Conv2d(16,12,3,padding=1)
        self.offset_norm=nn.GroupNorm(2,12)
        self.horizontal=nn.Conv2d(16*KERNEL,8,1)
        self.vertical=nn.Conv2d(16*KERNEL,8,1)
        self.norm=nn.GroupNorm(4,16)
        self.project=nn.Conv2d(16,16,1,bias=False)
        nn.init.zeros_(self.offset.weight);nn.init.zeros_(self.offset.bias)
        nn.init.zeros_(self.project.weight)

    def forward(self,x):
        inc=self.offset_norm(self.offset(x).float()).tanh()
        features=torch.cat((self.horizontal(sample(x,inc[:,:6],0)),self.vertical(sample(x,inc[:,6:],1))),1)
        return self.project(F.gelu(self.norm(features)))


class ConvAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(16,12,3,padding=1,bias=False),nn.GroupNorm(4,12),nn.GELU(),
            nn.Conv2d(12,16,3,padding=1,bias=False),nn.GroupNorm(4,16),nn.GELU())
        self.project=nn.Conv2d(16,16,1,bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self,x):return self.project(self.layers(x))


class DetailSegFormer(lines.SegFormerLine):
    def __init__(self,arm):
        super().__init__(pretrained=False)
        if arm not in ARMS:raise ValueError(arm)
        self.detail_adapter=SnakeAdapter() if arm=="snake" else ConvAdapter()
        self.arm=arm

    def forward(self,rgb):
        features=self.encoder((rgb-self.mean)/self.std,output_hidden_states=True,return_dict=True).hidden_states
        size=features[0].shape[-2:]
        projected=[F.interpolate(proj(f),size=size,mode="bilinear",align_corners=False) for proj,f in zip(self.project,features)]
        coarse=self.fuse(torch.cat(projected,dim=1))
        full=self.detail_full(rgb);full=full+self.detail_adapter(full)
        half=self.detail_half(full)
        fused_half=self.decode_half(torch.cat((F.interpolate(coarse,size=half.shape[-2:],mode="bilinear",align_corners=False),half),1))
        return self.decode_full(torch.cat((F.interpolate(fused_half,size=rgb.shape[-2:],mode="bilinear",align_corners=False),full),1))


def initialize(arm,checkpoint,device="cuda"):
    torch.manual_seed(INIT_SEED)
    model=DetailSegFormer(arm)
    saved=torch.load(checkpoint,map_location="cpu",weights_only=True)["state_dict"]
    missing,unexpected=model.load_state_dict(saved,strict=False)
    assert missing and all(k.startswith("detail_adapter.") for k in missing) and not unexpected
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in saved.items())
    return model.to(device).float()


def load(checkpoint,device="cuda"):
    saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
    model=DetailSegFormer(saved["run"]["arm"])
    model.load_state_dict(saved["state_dict"],strict=True)
    return model.to(device).float()
