"""Versioned image geometry and mask roles shared by training and inference.

The UNet mask follows Diffusers' nearest-neighbour convention. A separate
max-pooled mask supervises thin damage; neither is a compositing opacity.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from photo_revival.spatial_lora import resize_binary_mask

UNIFIED = "aspect_pad_v1"
LEGACY = "legacy_square_maxpool_v0"
CONTRACT_FILE = "restoration_preprocessing.json"


def prepare_working_image(image: Image.Image, target_size: int = 512):
    if not isinstance(image, Image.Image):
        raise ValueError("image must be a PIL image")
    if isinstance(target_size, bool) or not isinstance(target_size, Integral) or target_size < 1:
        raise ValueError("target_size must be a positive integer")
    image = image.convert("RGB")
    width, height = image.size
    if width < 1 or height < 1:
        raise ValueError("image dimensions must be positive")
    scale = target_size / max(width, height)
    fitted = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = image.resize(fitted, Image.Resampling.LANCZOS)
    padded = np.pad(np.asarray(resized), ((0, (-fitted[1]) % 64),
                    (0, (-fitted[0]) % 64), (0, 0)), mode="edge")
    return Image.fromarray(padded), fitted


def mask_to_working(mask: Image.Image, fitted, working_size):
    resized = mask.convert("L").resize(fitted, Image.Resampling.NEAREST)
    padded = Image.new("L", working_size, 0)
    padded.paste(resized, (0, 0))
    return padded


def to_original(image: Image.Image, fitted, original_size, *, mask=False):
    sampling = Image.Resampling.NEAREST if mask else Image.Resampling.LANCZOS
    return image.crop((0, 0, *fitted)).resize(original_size, sampling)


def prepare_pair(condition, clean, mask, resolution):
    """Orient once; reject misaligned pairs instead of silently stretching them."""
    condition = ImageOps.exif_transpose(condition).convert("RGB")
    clean = ImageOps.exif_transpose(clean).convert("RGB")
    mask = (Image.new("L", condition.size, 255) if mask is None
            else ImageOps.exif_transpose(mask).convert("L"))
    if condition.size != clean.size or mask.size != clean.size:
        raise ValueError("Oriented condition, clean image and mask dimensions must match")
    if not np.isin(np.asarray(mask), [0, 255]).all():
        raise ValueError("Training support mask must be binary; alpha is a separate target")
    work, fitted = prepare_working_image(condition, resolution)
    target, target_fitted = prepare_working_image(clean, resolution)
    assert target_fitted == fitted
    support = mask_to_working(mask, fitted, work.size)
    valid = Image.new("L", work.size, 0)
    valid.paste(255, (0, 0, *fitted))
    return work, target, support, valid, fitted


def image_tensor(image, device="cpu"):
    values = np.array(image.convert("RGB"), dtype=np.float32) / 127.5 - 1
    return torch.from_numpy(values).permute(2, 0, 1).unsqueeze(0).to(device)


def mask_tensor(mask, device="cpu"):
    values = np.array(mask.convert("L"), dtype=np.float32) / 255
    return torch.from_numpy(values)[None, None].to(device)


def _check_binary_tensor(support, name):
    if support.ndim != 4 or support.shape[1] != 1:
        raise ValueError(f"{name} must have shape Bx1xHxW")
    if not torch.isfinite(support).all() or not ((support == 0) | (support == 1)).all():
        raise ValueError(f"{name} must be binary, finite, and in [0,1]")


@dataclass(frozen=True)
class LatentMaskRoles:
    unet_input: torch.Tensor
    loss_supervision: torch.Tensor
    spatial_gate: torch.Tensor
    valid_content: torch.Tensor | None


def build_latent_mask_roles(*, generation_support, loss_support, size, valid=None):
    """Keep generation conditioning independent of the trusted loss support.

    Spatial gating follows generation support in both training and inference;
    a change to a loss label must never alter model conditioning or the gate.
    """
    _check_binary_tensor(generation_support, "generation_support")
    _check_binary_tensor(loss_support, "loss_support")
    if generation_support.shape != loss_support.shape or generation_support.device != loss_support.device:
        raise ValueError("Generation and loss support must share shape and device")
    if valid is not None:
        _check_binary_tensor(valid, "valid")
        if valid.shape != generation_support.shape or valid.device != generation_support.device:
            raise ValueError("Valid content must share the support shape and device")
    condition = F.interpolate(generation_support.float(), size=size, mode="nearest")
    supervision = resize_binary_mask(loss_support, size)
    gate = resize_binary_mask(generation_support, size)
    valid_latent = None if valid is None else F.interpolate(valid.float(), size=size, mode="area")
    return LatentMaskRoles(condition, supervision, gate, valid_latent)


def latent_masks(support, size, valid=None):
    """Compatibility wrapper for callers using one unexpanded support mask."""
    roles = build_latent_mask_roles(generation_support=support, loss_support=support, size=size, valid=valid)
    return roles.unet_input, roles.loss_supervision, roles.valid_content


def validate_generation_writeback(generation_mask, writeback_mask, size):
    """Explicit mask roles are binary, aligned, and write only generated areas."""
    for name, mask in (("generation_mask", generation_mask), ("writeback_mask", writeback_mask)):
        if not isinstance(mask, Image.Image) or mask.size != size:
            raise ValueError(f"{name} must match image dimensions")
        if not np.isin(np.asarray(mask.convert("L")), [0, 255]).all():
            raise ValueError(f"{name} must be binary; texture alpha is not a support mask")
    if np.any((np.asarray(writeback_mask.convert("L")) > 0) & (np.asarray(generation_mask.convert("L")) == 0)):
        raise ValueError("writeback_mask must be contained in generation_mask")


def composite_writeback(generated, baseline, writeback_mask):
    """Use only the explicitly supplied writeback region, never the model mask."""
    if generated.size != baseline.size or writeback_mask.size != baseline.size:
        raise ValueError("Writeback images and mask must have identical dimensions")
    return Image.composite(generated, baseline, writeback_mask.convert("L"))


def preprocessing_contract(version, resolution):
    if version not in {LEGACY, UNIFIED}:
        raise ValueError(f"Unknown preprocessing version: {version}")
    return {
        "version": version, "training_resolution": resolution,
        "geometry": "long_side_fit_edge_pad_64" if version == UNIFIED else "square_stretch",
        "image_range": [-1, 1], "support_range": [0, 1],
        "unet_mask_downsample": "nearest" if version == UNIFIED else "max_pool",
        "loss_mask_downsample": "max_pool", "spatial_gate_downsample": "max_pool",
        "padding_loss": "excluded_area_weighted" if version == UNIFIED else "not_applicable",
        "writeback": "original_support_separate_from_alpha",
        "sdxl_time_ids": "working_height_width_zero_crop",
    }


def save_preprocessing_contract(directory, version, resolution):
    path = Path(directory) / CONTRACT_FILE
    path.write_text(json.dumps(preprocessing_contract(version, resolution), indent=2), encoding="utf-8")


def load_preprocessing_contract(directory):
    path = Path(directory) / CONTRACT_FILE
    if not path.is_file():
        return None  # unversioned historical adapter; never silently label it unified
    value = json.loads(path.read_text(encoding="utf-8"))
    resolution = value.get("training_resolution")
    if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 64 or resolution % 8:
        raise ValueError(f"Invalid training resolution in {path}")
    if value != preprocessing_contract(value.get("version"), resolution):
        raise ValueError(f"Incompatible preprocessing contract in {path}")
    return value


def validate_resume_contract(directory, version, resolution):
    saved = load_preprocessing_contract(directory)
    previous_version = saved["version"] if saved else LEGACY
    if previous_version != version:
        raise ValueError("Resume preprocessing mismatch: use a matching legacy configuration or start a new run")
    if saved and saved["training_resolution"] != resolution:
        raise ValueError("Resume training resolution must match the checkpoint preprocessing contract")
