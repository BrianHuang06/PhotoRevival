"""Image-only native512 model definitions for the controlled method pilot."""
from __future__ import annotations
import copy
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "hrnet_w18_small_v2.ms_in1k"
WEIGHTS = ROOT / "models/weights/hrnet_w18_small_v2_ms_in1k/model.safetensors"
ARMS = ("unet_full", "hrnet_rgb")


class HRNetDamage(nn.Module):
    """ImageNet HRNet features plus a newly initialized full-resolution head."""
    def __init__(self, pretrained=True):
        super().__init__()
        import timm
        self.backbone = timm.create_model(MODEL_NAME, pretrained=False, features_only=True,
                                          feature_location="", out_indices=(0, 1, 2, 3, 4))
        if pretrained:
            from safetensors.torch import load_file
            state = load_file(str(WEIGHTS), device="cpu")
            expected = self.backbone.state_dict()
            missing = set(expected) - set(state)
            if missing:
                raise RuntimeError(f"Missing HRNet backbone tensors: {sorted(missing)}")
            self.backbone.load_state_dict({k: state[k] for k in expected}, strict=True)
        channels = self.backbone.feature_info.channels()
        if channels != [64, 18, 36, 72, 144]:
            raise RuntimeError(f"Unexpected HRNet feature channels: {channels}")
        self.fuse = nn.Sequential(nn.Conv2d(sum(channels[1:]), 64, 3, padding=1, bias=False),
                                  nn.GroupNorm(8, 64), nn.ReLU())
        self.half_fuse = nn.Sequential(nn.Conv2d(64 + channels[0], 32, 3, padding=1, bias=False),
                                       nn.GroupNorm(8, 32), nn.ReLU())
        self.detail = nn.Sequential(nn.Conv2d(32 + 3, 16, 3, padding=1, bias=False),
                                    nn.GroupNorm(4, 16), nn.ReLU(), nn.Conv2d(16, 1, 1))
        nn.init.constant_(self.detail[-1].bias, -3.)

    def forward(self, x):
        features = self.backbone(x)
        quarter = features[1].shape[-2:]
        fused = self.fuse(torch.cat([F.interpolate(f, size=quarter, mode="bilinear", align_corners=False)
                                    if f.shape[-2:] != quarter else f for f in features[1:]], dim=1))
        half = self.half_fuse(torch.cat([F.interpolate(fused, size=features[0].shape[-2:],
                                                  mode="bilinear", align_corners=False), features[0]], dim=1))
        return self.detail(torch.cat([F.interpolate(half, size=x.shape[-2:], mode="bilinear", align_corners=False), x], dim=1))


def build(arm, pretrained=True):
    if arm == "unet_full":
        from photo_revival.learned_scratch_detection import _load_model
        model = copy.deepcopy(_load_model()[0]).float()
    elif arm == "hrnet_rgb":
        model = HRNetDamage(pretrained=pretrained).float()
    else:
        raise ValueError(arm)
    return model.eval()


def trainable(model):
    model.requires_grad_(True).eval()
    # Batch=1: retain pretrained normalization parameters/statistics in both arms.
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.requires_grad_(False)
    return model


def optimizer(model, arm):
    if arm == "unet_full":
        groups = [dict(params=[p for p in model.parameters() if p.requires_grad], lr=3e-5)]
    else:
        groups = [
            dict(params=[p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")], lr=3e-5),
            dict(params=[p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")], lr=3e-4),
        ]
    return torch.optim.AdamW(groups, weight_decay=1e-4)


def tensor(rgb, arm, device="cpu"):
    if rgb.dtype != np.uint8 or rgb.shape != (512, 512, 3):
        raise ValueError("Expected native512 uint8 RGB")
    if arm == "unet_full":
        gray = np.array(Image.fromarray(rgb).convert("L"))
        return torch.from_numpy(gray).float()[None, None].to(device) / 127.5 - 1
    x = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float()[None].to(device) / 255
    mean, std = x.new_tensor([.485, .456, .406])[None, :, None, None], x.new_tensor([.229, .224, .225])[None, :, None, None]
    return (x - mean) / std


def predict(model, rgb, arm):
    with torch.inference_mode():
        result = model(tensor(rgb, arm)).sigmoid()[0, 0].numpy().copy()
    if result.shape != (512, 512) or not np.isfinite(result).all():
        raise RuntimeError("Invalid prediction")
    return result


def losses(logits, truth=None, structure=None):
    if truth is not None:
        prob = logits.sigmoid()
        bce = F.binary_cross_entropy_with_logits(logits, truth, pos_weight=logits.new_tensor(3.))
        dice = 1 - (2 * (prob * truth).sum() + 1) / (prob.sum() + truth.sum() + 1)
        return bce + .5 * dice
    values = F.softplus(logits)
    weights = 1 + 3 * structure.float()
    weighted = (values * weights).sum() / weights.sum()
    selected = values[structure] if bool(structure.any()) else values.flatten()
    hard = selected.topk(max(1, round(selected.numel() * .01))).values.mean()
    return .25 * (.75 * weighted + .25 * hard)
