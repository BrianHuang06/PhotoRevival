"""Native-resolution RGB scratch segmentation models for a controlled comparison.

Both consume float RGB in [0, 1] and return one full-resolution logit channel.
The SegFormer decoder is a local detail-preserving adaptation, not an official
pretrained scratch model.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "models/weights/segformer_mit_b0_imagenet"
ARMS = ("unet_rgb", "segformer_b0")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class RGBUNet(nn.Module):
    def __init__(self):
        super().__init__()
        from photo_revival.learned_scratch_detection import _load_model
        self.network = copy.deepcopy(_load_model()[0]).float()
        original = self.network.first[1]
        assert isinstance(original, nn.Conv2d) and original.in_channels == 1
        expanded = nn.Conv2d(3, original.out_channels, original.kernel_size,
                             stride=original.stride, padding=original.padding,
                             dilation=original.dilation, bias=original.bias is not None)
        with torch.no_grad():
            coeff = original.weight.new_tensor([.299, .587, .114])[None, :, None, None]
            expanded.weight.copy_(original.weight * coeff)
            if original.bias is not None:
                expanded.bias.copy_(original.bias)
        self.network.first[1] = expanded

    def forward(self, rgb):
        return self.network(rgb * 2 - 1)


def block(inp, out):
    return nn.Sequential(nn.Conv2d(inp, out, 3, padding=1, bias=False),
                         nn.GroupNorm(8 if out >= 32 else 4, out), nn.GELU())


class SegFormerLine(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        from transformers import SegformerConfig, SegformerModel
        config = SegformerConfig.from_json_file(str(WEIGHTS / "config.json"))
        config.drop_path_rate = 0.
        config.output_hidden_states = True
        self.encoder = SegformerModel(config)
        if pretrained:
            provenance = json.loads((WEIGHTS / "provenance.json").read_text(encoding="utf-8"))
            for filename, digest in provenance["files_sha256"].items():
                assert sha(WEIGHTS / filename) == digest, filename
            state = torch.load(WEIGHTS / "pytorch_model.bin", map_location="cpu", weights_only=True)
            encoder = {k.removeprefix("segformer."): v for k, v in state.items() if k.startswith("segformer.")}
            assert set(state) - {"segformer." + k for k in encoder} == {"classifier.weight", "classifier.bias"}
            self.encoder.load_state_dict(encoder, strict=True)
        self.project = nn.ModuleList(nn.Conv2d(c, 32, 1) for c in config.hidden_sizes)
        self.fuse = block(128, 64)
        self.detail_full = block(3, 16)
        self.detail_half = nn.Sequential(nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
                                         nn.GroupNorm(8, 32), nn.GELU())
        self.decode_half = block(64 + 32, 32)
        self.decode_full = nn.Sequential(block(32 + 16, 16), nn.Conv2d(16, 1, 1))
        nn.init.constant_(self.decode_full[-1].bias, -3.)
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, rgb):
        features = self.encoder((rgb - self.mean) / self.std,
                                output_hidden_states=True, return_dict=True).hidden_states
        size = features[0].shape[-2:]
        projected = [F.interpolate(proj(f), size=size, mode="bilinear", align_corners=False)
                     for proj, f in zip(self.project, features)]
        coarse = self.fuse(torch.cat(projected, dim=1))
        full = self.detail_full(rgb)
        half = self.detail_half(full)
        fused_half = self.decode_half(torch.cat([
            F.interpolate(coarse, size=half.shape[-2:], mode="bilinear", align_corners=False), half], dim=1))
        return self.decode_full(torch.cat([
            F.interpolate(fused_half, size=rgb.shape[-2:], mode="bilinear", align_corners=False), full], dim=1))


def build(arm, pretrained=True):
    if arm == "unet_rgb":
        return RGBUNet()
    if arm == "segformer_b0":
        return SegFormerLine(pretrained)
    raise ValueError(arm)


def training_mode(model):
    model.requires_grad_(True).train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval().requires_grad_(False)
    return model


def optimizer(model, arm):
    if arm == "segformer_b0":
        groups = [dict(params=[p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad], lr=3e-5),
                  dict(params=[p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad], lr=3e-4)]
    else:
        groups = [dict(params=[p for p in model.parameters() if p.requires_grad], lr=3e-5)]
    return torch.optim.AdamW(groups, weight_decay=1e-4)


def tensor(rgb, device="cpu"):
    if rgb.dtype.name != "uint8" or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("Expected uint8 RGB")
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].to(device).float() / 255
