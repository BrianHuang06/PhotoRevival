"""Bounded pixel-domain Telea residual head over frozen SD/LoRA evidence.

The zero-initialized final layer starts exactly at the native Telea image after
uint8 composition. The head learns only a bounded RGB correction; the compositor
copies original degraded pixels outside the original damage support.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("A", "B", "C")
MODEL_CONFIG = {
    "name": "telea_residual_unet_v1", "input_channels": 14,
    "widths": [24, 48, 96], "normalization": "none", "dropout": 0,
    "activation": "SiLU", "output_activation": "clamp(telea + (64/255)*tanh(raw),0,1)",
    "downsample": "avg_pool2", "upsample": "bilinear_align_corners_false",
    "pixel_residual": True, "maximum_correction_0_1": 64 / 255,
    "output_initialization": "zero_weight_and_bias",
    "input_order": "degraded_RGB3,telea_RGB3,original_support1,SD_RGB3,SD_latent4",
}
FEATURE_NAMES = ["raw_red", "raw_green", "raw_blue", "latent_0", "latent_1", "latent_2", "latent_3"]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def local_path(value):
    path = (ROOT / value).resolve()
    path.relative_to(ROOT.resolve())
    return path


def rgb_array(path):
    with Image.open(path) as source:
        return np.array(source.convert("RGB"), dtype=np.uint8)


def mask_array(path):
    with Image.open(path) as source:
        values = np.array(source.convert("L"), dtype=np.uint8)
    if not np.isin(values, [0, 255]).all() or not (values > 0).any():
        raise ValueError("A nonempty binary original support is required")
    return values > 0


class DoubleConv(nn.Module):
    def __init__(self, input_channels, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(input_channels, width, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(width, width, 3, padding=1), nn.SiLU())

    def forward(self, value):
        return self.layers(value)


class TeleaResidualHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder1 = DoubleConv(14, 24)
        self.encoder2 = DoubleConv(24, 48)
        self.bottleneck = DoubleConv(48, 96)
        self.decoder2 = DoubleConv(96 + 48, 48)
        self.decoder1 = DoubleConv(48 + 24, 24)
        self.output = nn.Conv2d(24, 3, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, value, return_delta=False):
        if value.ndim != 4 or value.shape[1] != 14:
            raise ValueError("Expected Bx14xHxW head input")
        e1 = self.encoder1(value)
        e2 = self.encoder2(F.avg_pool2d(e1, 2))
        z = self.bottleneck(F.avg_pool2d(e2, 2))
        d2 = self.decoder2(torch.cat((F.interpolate(z, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2), 1))
        d1 = self.decoder1(torch.cat((F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1), 1))
        delta = (64 / 255) * torch.tanh(self.output(d1))
        prediction = ((value[:, 3:6] + 1) / 2 + delta).clamp(0, 1)
        return (prediction, delta) if return_delta else prediction


def cache_record_path(cache_root, source, sample_id, seed):
    if source not in {"base", "lora"}:
        raise ValueError("Unknown frozen SD cache source")
    return Path(cache_root) / source / sample_id / f"seed{seed}" / "record.json"


def cache_record(cache_root, source, row, seed=42, verify_hashes=False):
    path = cache_record_path(cache_root, source, row["id"], seed)
    record = read_json(path)
    for name in ("raw_native", "latent"):
        item = record["outputs"][name]
        asset = local_path(item["path"])
        if verify_hashes and sha256(asset) != item["sha256"]:
            raise ValueError(f"Changed cache asset: {asset}")
    return record


def align_latent(latent, geometry):
    """Scaled final SD latent -> work pixels -> unpad -> original pixels."""
    working_width, working_height = geometry["working_size"]
    fitted_width, fitted_height = geometry["fitted_size"]
    native_width, native_height = geometry["native_size"]
    if latent.ndim != 3 or latent.shape[0] != 4 or tuple(latent.shape[1:]) != (working_height // 8, working_width // 8):
        raise ValueError("Latent geometry does not match frozen working image")
    if not (0 < fitted_width <= working_width and 0 < fitted_height <= working_height):
        raise ValueError("Invalid content extent in cached padded image")
    value = torch.from_numpy(np.asarray(latent, dtype=np.float32).copy()).unsqueeze(0)
    value = F.interpolate(value, size=(working_height, working_width), mode="bilinear", align_corners=False)
    value = value[..., :fitted_height, :fitted_width]
    return F.interpolate(value, size=(native_height, native_width), mode="bilinear", align_corners=False)[0]


def load_sd_features(row, source, cache_root, seed=42, verify_hashes=False):
    record = cache_record(cache_root, source, row, seed, verify_hashes)
    raw = rgb_array(local_path(record["outputs"]["raw_native"]["path"]))
    latent = np.load(local_path(record["outputs"]["latent"]["path"]), allow_pickle=False)
    geometry = record["geometry"]
    aligned = align_latent(latent, geometry)
    if list(raw.shape[1::-1]) != geometry["native_size"] or raw.shape[:2] != tuple(aligned.shape[1:]):
        raise ValueError("Native cache image and aligned latent do not match")
    rgb = torch.from_numpy(raw.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)
    features = torch.cat((rgb, aligned), dim=0)
    if not bool(torch.isfinite(features).all()):
        raise ValueError("Nonfinite frozen SD feature")
    return features


def load_normalization(path):
    value = read_json(path)
    if value["feature_names"] != FEATURE_NAMES or len(value["mean"]) != 7 or len(value["std"]) != 7:
        raise ValueError("Wrong feature normalization contract")
    mean, std = np.asarray(value["mean"]), np.asarray(value["std"])
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or not (std > 0).all():
        raise ValueError("Invalid normalization values")
    if not np.array_equal(mean[:3], [0, 0, 0]) or not np.array_equal(std[:3], [1, 1, 1]):
        raise ValueError("Raw RGB must retain its fixed[-1,1]scale")
    return value


def telea_record_path(telea_root, sample_id):
    return Path(telea_root) / sample_id / "record.json"


def load_telea(row, telea_root, verify_hashes=False):
    record = read_json(telea_record_path(telea_root, row["id"]))
    for key in ("id", "source_id", "group", "level"):
        if record[key] != row[key]:
            raise ValueError("Telea cache identity differs from protocol")
    if record["data_hashes"] != {role: row[role + "_sha256"] for role in ("clean", "degraded", "mask")}:
        raise ValueError("Telea cache input hashes differ from protocol")
    item = record["outputs"]["writeback"]
    path = local_path(item["path"])
    if verify_hashes and sha256(path) != item["sha256"]:
        raise ValueError("Changed Telea image")
    value = rgb_array(path)
    if value.shape != (512, 512, 3):
        raise ValueError("Telea must remain native512 RGB")
    return value


def load_feature_tensor(row, arm, normalization, cache_root, seed=42, verify_hashes=False,
                        telea_root=None):
    """Return CPU (input14,H,W; targetRGB[0,1]; binary support1,H,W)."""
    if arm not in ARMS:
        raise ValueError("Unknown A/B/C arm")
    degraded = rgb_array(local_path(row["degraded_path"]))
    clean = rgb_array(local_path(row["clean_path"]))
    support = mask_array(local_path(row["mask_path"]))
    if degraded.shape != clean.shape or clean.shape[:2] != support.shape or clean.shape[:2] != (512, 512):
        raise ValueError("This frozen pilot requires aligned native512x512 inputs")
    if telea_root is None:
        telea_root = ROOT / "artifacts/evaluations/telea_residual_pilot_20261018/telea"
    telea = load_telea(row, telea_root, verify_hashes)
    if not np.array_equal(telea[~support], degraded[~support]):
        raise ValueError("Cached Telea writeback changed pixels outside original support")
    rgb = torch.from_numpy(degraded.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)
    telea_rgb = torch.from_numpy(telea.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)
    mask = torch.from_numpy(support.astype(np.float32))[None]
    target = torch.from_numpy(clean.astype(np.float32) / 255).permute(2, 0, 1)
    if arm == "A":
        # Ablation removes features AFTER normalization, hence exactly zero.
        features = torch.zeros((7, 512, 512), dtype=torch.float32)
    else:
        features = load_sd_features(row, "base" if arm == "B" else "lora", cache_root, seed, verify_hashes)
        mean = torch.tensor(normalization["mean"], dtype=torch.float32)[:, None, None]
        std = torch.tensor(normalization["std"], dtype=torch.float32)[:, None, None]
        features = (features - mean) / std
    return torch.cat((rgb, telea_rgb, mask, features), 0), target, mask


def masked_mse(prediction, target, support):
    if prediction.shape != target.shape or support.shape != (prediction.shape[0], 1, *prediction.shape[-2:]):
        raise ValueError("Masked MSE geometry mismatch")
    denominator = support.sum(dim=(1, 2, 3))
    if not bool((denominator > 0).all()):
        raise ValueError("Masked MSE requires nonempty support per image")
    squared_rgb = (prediction.float() - target.float()).square().mean(dim=1, keepdim=True)
    per_image = (squared_rgb * support).sum(dim=(1, 2, 3)) / denominator
    return per_image.mean()


def compose_prediction(prediction, degraded_uint8, support_bool):
    value = prediction.detach().cpu().float().numpy() if isinstance(prediction, torch.Tensor) else np.asarray(prediction)
    if value.ndim == 4 and value.shape[0] == 1:
        value = value[0]
    if value.shape[0] == 3:
        value = value.transpose(1, 2, 0)
    if value.shape != degraded_uint8.shape or support_bool.shape != degraded_uint8.shape[:2] or not np.isfinite(value).all():
        raise ValueError("Prediction composition shape/values invalid")
    generated = np.clip(np.rint(value * 255), 0, 255).astype(np.uint8)
    result = np.asarray(degraded_uint8).copy()
    result[np.asarray(support_bool, dtype=bool)] = generated[np.asarray(support_bool, dtype=bool)]
    return result


def load_head(checkpoint, device="cpu"):
    record = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if record["model_config"] != MODEL_CONFIG:
        raise ValueError("Checkpoint head architecture differs")
    model = TeleaResidualHead()
    model.load_state_dict(record["model_state"], strict=True)
    return model.to(device).eval()
