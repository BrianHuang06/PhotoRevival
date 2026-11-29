"""Four ImageNet-initialized methods with native-resolution scratch heads.

U-Net++ and DeepLabv3+ are compact local adaptations (GroupNorm/GELU,
no auxiliary supervision, RGB detail heads), not official scratch models.
"""
from __future__ import annotations
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from photo_revival import line_method_models as lines

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("segformer_b0", "unetpp_r18", "deeplabv3p_mobile", "hrnet_w18")
ENCODERS = {"unetpp_r18": "resnet18.a1_in1k", "deeplabv3p_mobile": "mobilenetv3_large_100.ra_in1k",
            "hrnet_w18": "hrnet_w18_small_v2.ms_in1k"}
WEIGHT_PATHS = {arm: ROOT / "models/weights/detector_zoo" / name / "model.safetensors" for arm, name in ENCODERS.items() if arm != "hrnet_w18"}
WEIGHT_PATHS["hrnet_w18"] = ROOT / "models/weights/hrnet_w18_small_v2_ms_in1k/model.safetensors"
WEIGHT_PATHS["segformer_b0"] = lines.WEIGHTS / "pytorch_model.bin"


def encoder(arm, pretrained, **kwargs):
    import timm
    result = timm.create_model(ENCODERS[arm], pretrained=False, features_only=True, **kwargs)
    if pretrained:
        from safetensors.torch import load_file
        state = load_file(str(WEIGHT_PATHS[arm]), device="cpu")
        expected = result.state_dict()
        missing = set(expected) - set(state)
        if missing:
            raise RuntimeError(f"Missing encoder tensors: {sorted(missing)}")
        result.load_state_dict({name: state[name] for name in expected}, strict=True)
    return result


def block(inp, out, kernel=3):
    return nn.Sequential(nn.Conv2d(inp, out, kernel, padding=kernel // 2, bias=False),
                         nn.GroupNorm(8 if out >= 32 else 4, out), nn.GELU())


def up(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class RGBModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def normalize(self, x):
        return (x - self.mean) / self.std


class UNetPlusPlus(RGBModel):
    def __init__(self, pretrained=True):
        super().__init__()
        self.encoder = encoder("unetpp_r18", pretrained, out_indices=(0, 1, 2, 3, 4))
        channels = self.encoder.feature_info.channels()
        assert channels == [64, 64, 128, 256, 512]
        widths = [32, 48, 64, 96, 128]
        self.project = nn.ModuleList(block(c, w, 1) for c, w in zip(channels, widths))
        self.nodes = nn.ModuleDict()
        for j in range(1, 5):
            for i in range(5 - j):
                self.nodes[f"{i}_{j}"] = nn.Sequential(block(widths[i] * j + widths[i + 1], widths[i]), block(widths[i], widths[i]))
        self.detail = block(3, 16)
        self.head = nn.Sequential(block(32 + 16, 16), nn.Conv2d(16, 1, 1))
        nn.init.constant_(self.head[-1].bias, -3.)

    def forward(self, x):
        nodes = {(i, 0): project(f) for i, (project, f) in enumerate(zip(self.project, self.encoder(self.normalize(x))))}
        for j in range(1, 5):
            for i in range(5 - j):
                nodes[i, j] = self.nodes[f"{i}_{j}"](torch.cat([*[nodes[i, k] for k in range(j)], up(nodes[i + 1, j - 1], nodes[i, 0].shape[-2:])], dim=1))
        return self.head(torch.cat([up(nodes[0, 4], x.shape[-2:]), self.detail(x)], dim=1))


class SeparableAtrous(nn.Module):
    def __init__(self, inp, out, dilation):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(inp, inp, 3, dilation=dilation, padding=dilation, groups=inp, bias=False),
                                    nn.GroupNorm(8, inp), nn.GELU(), block(inp, out, 1))

    def forward(self, x):
        return self.layers(x)


class DeepLabMobile(RGBModel):
    def __init__(self, pretrained=True):
        super().__init__()
        self.encoder = encoder("deeplabv3p_mobile", pretrained, output_stride=16, out_indices=(0, 1, 2, 3, 4))
        channels = self.encoder.feature_info.channels()
        assert channels == [16, 24, 40, 112, 960]
        self.high = block(channels[-1], 160, 1)
        self.aspp = nn.ModuleList([block(160, 64, 1)] + [SeparableAtrous(160, 64, d) for d in (6, 12, 18)])
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), block(160, 64, 1))
        self.aspp_fuse = block(64 * 5, 64, 1)
        self.low = block(channels[1], 24, 1)
        self.decode = nn.Sequential(block(64 + 24, 64), block(64, 32))
        self.detail_full = block(3, 16)
        self.detail_half = nn.Sequential(nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 32), nn.GELU())
        self.decode_half = block(64, 32)
        self.head = nn.Sequential(block(32 + 16, 16), nn.Conv2d(16, 1, 1))
        nn.init.constant_(self.head[-1].bias, -3.)

    def forward(self, x):
        features = self.encoder(self.normalize(x))
        high = self.high(features[-1])
        coarse = self.aspp_fuse(torch.cat([*[m(high) for m in self.aspp], up(self.pool(high), high.shape[-2:])], dim=1))
        quarter = self.decode(torch.cat([up(coarse, features[1].shape[-2:]), self.low(features[1])], dim=1))
        full = self.detail_full(x)
        half = self.detail_half(full)
        half = self.decode_half(torch.cat([up(quarter, half.shape[-2:]), half], dim=1))
        return self.head(torch.cat([up(half, x.shape[-2:]), full], dim=1))


class HRNetLine(RGBModel):
    def __init__(self, pretrained=True):
        super().__init__()
        self.encoder = encoder("hrnet_w18", pretrained, feature_location="", out_indices=(0, 1, 2, 3, 4))
        channels = self.encoder.feature_info.channels()
        assert channels == [64, 18, 36, 72, 144]
        self.fuse = block(sum(channels[1:]), 64)
        self.half_fuse = block(64 + channels[0], 32)
        self.detail = block(3, 16)
        self.head = nn.Sequential(block(32 + 16, 16), nn.Conv2d(16, 1, 1))
        nn.init.constant_(self.head[-1].bias, -3.)

    def forward(self, x):
        f = self.encoder(self.normalize(x))
        coarse = self.fuse(torch.cat([up(v, f[1].shape[-2:]) for v in f[1:]], dim=1))
        half = self.half_fuse(torch.cat([up(coarse, f[0].shape[-2:]), f[0]], dim=1))
        return self.head(torch.cat([up(half, x.shape[-2:]), self.detail(x)], dim=1))


def build(arm, pretrained=True):
    classes = {"segformer_b0": lines.SegFormerLine, "unetpp_r18": UNetPlusPlus,
               "deeplabv3p_mobile": DeepLabMobile, "hrnet_w18": HRNetLine}
    return classes[arm](pretrained=pretrained)


def training_mode(model):
    return lines.training_mode(model)


def optimizer(model):
    return torch.optim.AdamW([{"params": [v for n, v in model.named_parameters() if n.startswith("encoder.") and v.requires_grad], "lr": 3e-5},
                             {"params": [v for n, v in model.named_parameters() if not n.startswith("encoder.") and v.requires_grad], "lr": 3e-4}], weight_decay=1e-4)


tensor = lines.tensor
sha = lines.sha
