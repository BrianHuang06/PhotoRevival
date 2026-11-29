"""Configuration model for the unified SDXL LoRA trainer."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from photo_revival.paths import (
    BASE_MODELS_DIR,
    CACHE_DIR,
    CHECKPOINTS_DIR,
    DATASETS_DIR,
)


@dataclass
class TrainingConfig:
    manifest: str | None = None
    base_model: str = str(
        BASE_MODELS_DIR
        / "AI-ModelScope"
        / "stable-diffusion-xl-1___0-inpainting-0___1"
    )
    clean_dir: str = str(DATASETS_DIR / "archive" / "03_Synthetic_Dataset" / "Train_GT_Clean")
    degraded_dir: str = str(
        DATASETS_DIR / "archive" / "03_Synthetic_Dataset" / "Train_Input_Degraded"
    )
    output_dir: str = str(CHECKPOINTS_DIR / "lora_inpainting")
    swinir_cache_dir: str = str(CACHE_DIR / "swinir")
    mask_cache_dir: str = str(CACHE_DIR / "bopbtl_masks")
    swinir_weights: str | None = None
    preprocessor: str = "none"
    preprocessing_version: str = "aspect_pad_v1"
    mask_mode: str = "bopbtl"
    prompt: str = "restored old photo, clear, sharp, natural colors, high quality"
    resolution: int = 512
    epochs: int = 50
    test_samples: int = 6
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    spatial_lora: bool = False
    lora_targets: str = "auto"
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    gradient_accumulation: int = 4
    warmup_steps: int = 100
    patience: int = 6
    eval_every: int = 5
    save_every: int = 5
    noise_offset: float = 0.1
    snr_gamma: float = 5.0
    mse_weight: float = 1.0
    mask_normalized_loss: bool = False
    mask_context_weight: float = 0.05
    lpips_weight: float = 0.0
    ssim_weight: float = 0.0
    use_ema: bool = True
    ema_decay: float = 0.9999
    use_8bit_adam: bool = False
    gradient_checkpointing: bool = True
    resume_from: str | None = None
    start_epoch: int = 0
    seed: int = 42
    max_train_steps: int | None = None
    checkpoint_steps: list[int] = field(default_factory=list)
    smoke: bool = False
    allow_assistant_visual: bool = False

    def validate(self) -> None:
        from photo_revival.restoration_inputs import UNIFIED, LEGACY

        if self.preprocessing_version not in {UNIFIED, LEGACY}:
            raise ValueError("Unknown preprocessing_version")
        if self.preprocessing_version == UNIFIED and self.preprocessor != "none":
            raise ValueError("aspect_pad_v1 requires preprocessor='none'; legacy SwinIR caches use square geometry")
        if self.preprocessor not in {"none", "swinir"}:
            raise ValueError("preprocessor must be 'none' or 'swinir'")
        if self.mask_mode not in {"full", "bopbtl", "external"}:
            raise ValueError("mask_mode must be 'full', 'bopbtl', or 'external'")
        if self.mask_mode == "external" and not self.manifest:
            raise ValueError("external masks require --manifest")
        if self.spatial_lora and self.mask_mode == "full":
            raise ValueError("spatial LoRA requires a local damage mask, not mask_mode='full'")
        if self.lora_targets not in {"auto", "q_out", "qkv_out"}:
            raise ValueError("lora_targets must be 'auto', 'q_out', or 'qkv_out'")
        if self.spatial_lora and self.lora_targets == "qkv_out":
            raise ValueError("spatial LoRA requires q_out targets to preserve strict locality")
        if self.mask_normalized_loss and self.mask_mode == "full":
            raise ValueError("mask-normalized loss requires a local damage mask")
        if self.resolution < 64 or self.resolution % 8:
            raise ValueError("resolution must be at least 64 and divisible by 8")
        if self.epochs < 1 or self.gradient_accumulation < 1:
            raise ValueError("epochs and gradient_accumulation must be positive")
        if min(self.mse_weight, self.lpips_weight, self.ssim_weight) < 0:
            raise ValueError("loss weights cannot be negative")
        if not 0 <= self.mask_context_weight <= 1:
            raise ValueError("mask_context_weight must be between 0 and 1")
        if self.mse_weight + self.lpips_weight + self.ssim_weight == 0:
            raise ValueError("at least one loss weight must be positive")
        if self.max_train_steps is not None and self.max_train_steps < 1:
            raise ValueError("max_train_steps must be positive")
        if (
            not isinstance(self.checkpoint_steps, list)
            or any(not isinstance(step, int) or isinstance(step, bool) or step < 1 for step in self.checkpoint_steps)
        ):
            raise ValueError("checkpoint_steps must be a list of positive optimizer steps")
        if len(set(self.checkpoint_steps)) != len(self.checkpoint_steps):
            raise ValueError("checkpoint_steps cannot contain duplicates")
        if self.max_train_steps is not None and any(step > self.max_train_steps for step in self.checkpoint_steps):
            raise ValueError("checkpoint_steps cannot exceed max_train_steps")
        if self.smoke and (self.max_train_steps is None or self.max_train_steps > 20):
            raise ValueError("smoke experiments require between 1 and 20 optimizer steps")
        if self.allow_assistant_visual and not self.manifest:
            raise ValueError("allow_assistant_visual requires --manifest")
        if min(self.eval_every, self.save_every, self.patience) < 1:
            raise ValueError("eval_every, save_every, and patience must be positive")
        if self.start_epoch < 0 or self.start_epoch >= self.epochs:
            raise ValueError("start_epoch must be between 0 and epochs - 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainingConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            values = json.load(handle)
        # Old JSON files retain their historical geometry and default preprocessor.
        if "preprocessing_version" not in values:
            values["preprocessing_version"] = "legacy_square_maxpool_v0"
            values.setdefault("preprocessor", "swinir")
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"Unknown config keys: {', '.join(unknown)}")
        config = cls(**values)
        config.validate()
        return config

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)
