"""Spatial gating for PEFT LoRA updates in local image restoration.

The controller hooks only the trainable LoRA ``B`` projections.  The frozen
base-model output is therefore left untouched, while each LoRA update is
multiplied by the current latent-space damage mask.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps


ADAPTER_METADATA_NAME = "photo_revival_adapter.json"
ADAPTER_METADATA_VERSION = 1
STANDARD_LORA_TARGET_MODULES = ("to_q", "to_k", "to_v", "to_out.0")
# Query and output updates are spatial tokens in both self- and cross-attention.
# Updating cross-attention K/V would modify text tokens globally and would let a
# nominally local adapter affect every image position.
SPATIAL_LORA_TARGET_MODULES = ("to_q", "to_out.0")


def lora_target_modules(spatial_lora: bool, preset: str = "auto") -> list[str]:
    """Resolve attention targets, including a parameter-matched local baseline."""
    if preset not in {"auto", "q_out", "qkv_out"}:
        raise ValueError(f"Unknown LoRA target preset: {preset}")
    if preset == "auto":
        preset = "q_out" if spatial_lora else "qkv_out"
    if spatial_lora and preset != "q_out":
        raise ValueError("Spatial LoRA cannot update globally shared key/value projections")
    targets = SPATIAL_LORA_TARGET_MODULES if preset == "q_out" else STANDARD_LORA_TARGET_MODULES
    return list(targets)


def _normalise_mask(mask: torch.Tensor) -> torch.Tensor:
    if not isinstance(mask, torch.Tensor):
        raise TypeError("Spatial LoRA mask must be a torch.Tensor")
    if mask.ndim == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.ndim == 3:
        mask = mask.unsqueeze(1)
    if mask.ndim != 4 or mask.shape[1] != 1:
        raise ValueError("Spatial LoRA mask must have shape HxW, BxHxW, or Bx1xHxW")
    if mask.shape[-2] < 1 or mask.shape[-1] < 1:
        raise ValueError("Spatial LoRA mask dimensions must be positive")
    mask = mask.detach().to(dtype=torch.float32)
    if not torch.isfinite(mask).all():
        raise ValueError("Spatial LoRA mask contains non-finite values")
    if float(mask.min()) < 0 or float(mask.max()) > 1:
        raise ValueError("Spatial LoRA mask values must be between 0 and 1")
    return (mask >= 0.5).to(dtype=torch.float32)


def resize_binary_mask(mask: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Resize a binary mask while retaining thin damage during downsampling."""
    mask = _normalise_mask(mask)
    height, width = (int(size[0]), int(size[1]))
    if height < 1 or width < 1:
        raise ValueError("Spatial LoRA target mask dimensions must be positive")
    source_height, source_width = mask.shape[-2:]
    if (source_height, source_width) == (height, width):
        return mask
    if height <= source_height and width <= source_width:
        resized = F.adaptive_max_pool2d(mask, (height, width))
    else:
        resized = F.interpolate(mask, size=(height, width), mode="nearest")
    return (resized >= 0.5).to(dtype=torch.float32)


def image_mask_to_latent(mask: Image.Image, latent_size: tuple[int, int]) -> torch.Tensor:
    """Convert a PIL damage mask to a thin-line-preserving latent mask."""
    if not isinstance(mask, Image.Image):
        raise TypeError("Spatial LoRA image mask must be a PIL image")
    values = torch.from_numpy(
        # Copy makes the tensor writable and avoids retaining PIL's buffer.
        np.array(ImageOps.exif_transpose(mask).convert("L"), dtype=np.float32, copy=True) / 255.0
    )
    return resize_binary_mask(values, latent_size)


def adapter_metadata(spatial_lora: bool, target_modules: list[str] | None = None) -> dict:
    target_modules = target_modules or lora_target_modules(spatial_lora)
    return {
        "format_version": ADAPTER_METADATA_VERSION,
        "adapter_kind": "spatial_lora" if spatial_lora else "standard_lora",
        "spatial_lora": bool(spatial_lora),
        "gate": {
            "coordinates": "latent_damage_mask",
            "mode": "binary_max_pool",
            "unmatched_tokens": "zero",
        }
        if spatial_lora
        else None,
        "target_modules": list(target_modules),
    }


def save_adapter_metadata(
    directory: str | Path,
    spatial_lora: bool,
    target_modules: list[str] | None = None,
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ADAPTER_METADATA_NAME
    path.write_text(
        json.dumps(adapter_metadata(spatial_lora, target_modules), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def load_adapter_metadata(directory: str | Path) -> dict | None:
    path = Path(directory) / ADAPTER_METADATA_NAME
    if not path.is_file():
        return None
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if metadata.get("format_version") != ADAPTER_METADATA_VERSION:
        raise ValueError(f"Unsupported PhotoRevival adapter metadata version in {path}")
    if not isinstance(metadata.get("spatial_lora"), bool):
        raise ValueError(f"Invalid spatial_lora flag in {path}")
    targets = metadata.get("target_modules")
    allowed_targets = [list(SPATIAL_LORA_TARGET_MODULES), list(STANDARD_LORA_TARGET_MODULES)]
    if targets not in allowed_targets or (metadata["spatial_lora"] and targets != allowed_targets[0]):
        raise ValueError(f"Unexpected LoRA target modules in {path}")
    return metadata


def checkpoint_uses_spatial_lora(directory: str | Path) -> bool:
    metadata = load_adapter_metadata(directory)
    return bool(metadata and metadata["spatial_lora"])


class SpatialLoRAGateController:
    """Multiply LoRA projection updates by a latent-space damage mask.

    PEFT computes a LoRA update as ``B(A(x))`` and then adds it to the frozen
    base projection.  Forward hooks on every ``lora_B`` module gate precisely
    that update.  Spatial token lengths are matched only to the latent mask and
    its successive half-resolution shapes.  Cross-attention text sequences do
    not match those shapes and are suppressed as a defensive fallback.
    """

    def __init__(self, model) -> None:
        self._mask: torch.Tensor | None = None
        self._cache: dict[tuple, tuple[torch.Tensor, bool]] = {}
        self._handles = []
        self._hooked_projection_ids: set[int] = set()
        self.hooked_projections: list[str] = []
        self.matched_calls = 0
        self.unmatched_calls = 0
        self._install(model)
        if not self._handles:
            raise ValueError("No PEFT LoRA B projections were found for spatial gating")

    @property
    def hook_count(self) -> int:
        return len(self._handles)

    def _install(self, model) -> None:
        for module_name, module in model.named_modules():
            projections = getattr(module, "lora_B", None)
            if projections is None or not hasattr(projections, "items"):
                continue
            for adapter_name, projection in projections.items():
                if id(projection) in self._hooked_projection_ids:
                    continue
                label = f"{module_name}.lora_B.{adapter_name}".strip(".")
                self._handles.append(projection.register_forward_hook(self._make_hook(label)))
                self._hooked_projection_ids.add(id(projection))
                self.hooked_projections.append(label)

    def _make_hook(self, label: str):
        def gate_update(_module, _inputs, output):
            if not isinstance(output, torch.Tensor):
                raise TypeError(f"Spatial LoRA projection {label} returned a non-tensor output")
            return output * self._gate_for(output)

        return gate_update

    def _spatial_shape(self, token_count: int) -> tuple[int, int] | None:
        assert self._mask is not None
        height, width = self._mask.shape[-2:]
        while True:
            if height * width == token_count:
                return height, width
            if height == 1 and width == 1:
                return None
            height = max(1, (height + 1) // 2)
            width = max(1, (width + 1) // 2)

    @staticmethod
    def _expand_batch(gate: torch.Tensor, batch_size: int) -> torch.Tensor:
        gate_batch = gate.shape[0]
        if gate_batch == batch_size:
            return gate
        if gate_batch < 1 or batch_size % gate_batch:
            raise ValueError(
                f"Spatial LoRA mask batch {gate_batch} cannot broadcast to model batch {batch_size}"
            )
        repeats = (batch_size // gate_batch,) + (1,) * (gate.ndim - 1)
        return gate.repeat(repeats)

    def _gate_for(self, output: torch.Tensor) -> torch.Tensor:
        if self._mask is None:
            raise RuntimeError("Spatial LoRA forward requires an active damage-mask context")
        cache_key = (output.device.type, output.device.index, output.dtype, tuple(output.shape))
        cached = self._cache.get(cache_key)
        if cached is not None:
            gate, matched = cached
            if matched:
                self.matched_calls += 1
            else:
                self.unmatched_calls += 1
            return gate

        if output.ndim == 3:
            batch_size, token_count, _ = output.shape
            spatial_shape = self._spatial_shape(token_count)
            if spatial_shape is None:
                gate = output.new_zeros((batch_size, token_count, 1))
                matched = False
            else:
                gate = resize_binary_mask(self._mask, spatial_shape)
                gate = gate.flatten(2).transpose(1, 2)
                gate = self._expand_batch(gate, batch_size).to(device=output.device, dtype=output.dtype)
                matched = True
        elif output.ndim == 4:
            batch_size, _, height, width = output.shape
            gate = resize_binary_mask(self._mask, (height, width))
            gate = self._expand_batch(gate, batch_size).to(device=output.device, dtype=output.dtype)
            matched = True
        else:
            gate = output.new_zeros((1,) * output.ndim)
            matched = False

        if matched:
            self.matched_calls += 1
        else:
            self.unmatched_calls += 1
        self._cache[cache_key] = (gate, matched)
        return gate

    @contextmanager
    def use_mask(self, latent_mask: torch.Tensor) -> Iterator["SpatialLoRAGateController"]:
        previous_mask = self._mask
        previous_cache = self._cache
        self._mask = _normalise_mask(latent_mask)
        self._cache = {}
        try:
            yield self
        finally:
            self._mask = previous_mask
            self._cache = previous_cache

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._hooked_projection_ids.clear()
        self.hooked_projections.clear()
        self._mask = None
        self._cache.clear()
