"""Explicit diffusion/LoRA recovery configuration and offline readiness checks."""
from dataclasses import dataclass
import json
from pathlib import Path

from photo_revival.training.config import TrainingConfig
from photo_revival.training.precision import validate_precision


@dataclass
class DiffusionLoRAConfig(TrainingConfig):
    precision: str = "bf16"
    # File variant is independent of arithmetic: fp16 files load into BF16.
    weight_variant: str | None = "fp16"
    memory_profile: bool = False

    def validate(self):
        super().validate()
        if self.precision not in ("bf16", "fp32"):
            raise ValueError("New diffusion training requires bf16 or an explicit fp32 exception")
        if not self.manifest or self.mask_mode != "external":
            raise ValueError("Mainline training requires an explicit paired-data manifest with masks")
        if self.use_8bit_adam:
            raise ValueError("Recovery baseline uses FP32 AdamW states; 8-bit Adam is a separate experiment")


def _weight_files(folder: Path, stem: str, variant: str | None):
    """Validate single-file or indexed safetensors, not just a config directory."""
    suffix = f".{variant}" if variant else ""
    single = folder / f"{stem}{suffix}.safetensors"
    if single.is_file() and single.stat().st_size > 0:
        return [str(single)]
    indices = [folder / f"{stem}.safetensors{suffix}.index.json",
               folder / f"{stem}{suffix}.safetensors.index.json"]
    for index in indices:
        if index.is_file():
            names = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
            shards = [folder / name for name in sorted(names)]
            if shards and all(p.is_file() and p.stat().st_size > 0 for p in shards):
                return [str(index), *map(str, shards)]
    return []


def preflight(config: DiffusionLoRAConfig):
    config.validate()
    base = Path(config.base_model)
    blockers, components = [], {}
    for name in ("unet", "vae", "text_encoder", "text_encoder_2"):
        stem = "diffusion_pytorch_model" if name in ("unet", "vae") else "model"
        files = _weight_files(base / name, stem, config.weight_variant)
        components[name] = files
        if not files:
            blockers.append(f"Missing local {name} safetensors: {base / name}")
        if not (base / name / "config.json").is_file():
            blockers.append(f"Missing {name}/config.json")
    for name in ("model_index.json", "scheduler/scheduler_config.json",
                 "tokenizer/vocab.json", "tokenizer/merges.txt",
                 "tokenizer_2/vocab.json", "tokenizer_2/merges.txt"):
        if not (base / name).is_file():
            blockers.append(f"Missing pipeline metadata: {name}")
    unet_config = base / "unet/config.json"
    if unet_config.is_file() and json.loads(unet_config.read_text())["in_channels"] != 9:
        blockers.append("Expected SDXL inpainting UNet with 9 input channels")
    if not Path(config.manifest).is_file():
        blockers.append(f"Missing training manifest: {config.manifest}")
    if config.resume_from and not _weight_files(Path(config.resume_from), "adapter_model", None):
        blockers.append(f"Missing requested LoRA weights: {config.resume_from}")
    try:
        validate_precision(config.precision)
    except (RuntimeError, ValueError) as error:
        blockers.append(str(error))
    return {"method": "SDXL Inpainting + LoRA", "precision": config.precision,
            "config": config.to_dict(), "component_files": components,
            "ready_for_data_validation_and_loading": not blockers,
            "blockers": blockers, "training_started": False,
            "limits": "File presence and hardware check only. Full manifest validation, model loading, "
                      "GPU training, restoration quality and production deployment are not verified."}
