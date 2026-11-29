"""Train the unified PhotoRevival SDXL inpainting LoRA pipeline."""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from photo_revival.training.config import TrainingConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON configuration file")
    parser.add_argument("--prepare-only", action="store_true", help="Build caches without training")
    parser.add_argument("--manifest", help="CSV with reviewed local restoration pairs and explicit splits")
    parser.add_argument("--smoke", action="store_true", default=None,
                        help="Bounded smoke experiment, saved in a new subdirectory (default: 2 optimizer steps)")
    parser.add_argument(
        "--allow-assistant-visual",
        dest="allow_assistant_visual",
        action="store_true",
        default=None,
        help=(
            "Allow assistant_visual manifest rows for an explicitly labelled pilot run; "
            "this does not treat them as human-reviewed data"
        ),
    )
    parser.add_argument("--max-train-steps", dest="max_train_steps", type=int)
    parser.add_argument(
        "--checkpoint-steps",
        dest="checkpoint_steps",
        type=int,
        nargs="+",
        help="Save reproducible LoRA snapshots after these optimizer update counts",
    )
    parser.add_argument("--base-model", dest="base_model")
    parser.add_argument("--clean-dir", dest="clean_dir")
    parser.add_argument("--degraded-dir", dest="degraded_dir")
    parser.add_argument("--output-dir", dest="output_dir")
    parser.add_argument("--swinir-cache-dir", dest="swinir_cache_dir")
    parser.add_argument("--mask-cache-dir", dest="mask_cache_dir")
    parser.add_argument("--swinir-weights", dest="swinir_weights")
    parser.add_argument("--preprocessor", choices=["none", "swinir"])
    parser.add_argument("--preprocessing-version", choices=["aspect_pad_v1", "legacy_square_maxpool_v0"],
                        help="New runs use shared aspect-preserving geometry; old JSON configs remain legacy")
    parser.add_argument("--mask-mode", choices=["full", "bopbtl", "external"])
    parser.add_argument("--prompt")
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--test-samples", dest="test_samples", type=int)
    parser.add_argument("--lora-r", dest="lora_r", type=int)
    parser.add_argument("--lora-alpha", dest="lora_alpha", type=int)
    parser.add_argument(
        "--spatial-lora",
        dest="spatial_lora",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Gate a single LoRA by the latent damage mask (stage-one experiment)",
    )
    parser.add_argument(
        "--lora-targets",
        dest="lora_targets",
        choices=["auto", "q_out", "qkv_out"],
        help="Attention projections to train; q_out gives a parameter-matched local baseline",
    )
    parser.add_argument("--learning-rate", dest="learning_rate", type=float)
    parser.add_argument("--gradient-accumulation", dest="gradient_accumulation", type=int)
    parser.add_argument("--warmup-steps", dest="warmup_steps", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--eval-every", dest="eval_every", type=int)
    parser.add_argument("--save-every", dest="save_every", type=int)
    parser.add_argument("--noise-offset", dest="noise_offset", type=float)
    parser.add_argument("--snr-gamma", dest="snr_gamma", type=float)
    parser.add_argument("--mse-weight", dest="mse_weight", type=float)
    parser.add_argument(
        "--mask-normalized-loss",
        dest="mask_normalized_loss",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Normalize diffusion MSE over damage pixels plus a narrow context ring",
    )
    parser.add_argument("--mask-context-weight", dest="mask_context_weight", type=float)
    parser.add_argument("--lpips-weight", dest="lpips_weight", type=float)
    parser.add_argument("--ssim-weight", dest="ssim_weight", type=float)
    parser.add_argument("--ema", dest="use_ema", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--8bit-adam",
        dest="use_8bit_adam",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--gradient-checkpointing",
        dest="gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--resume-from", dest="resume_from")
    parser.add_argument("--start-epoch", dest="start_epoch", type=int)
    parser.add_argument("--seed", type=int)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> TrainingConfig:
    config = TrainingConfig.from_json(args.config) if args.config else TrainingConfig()
    valid_fields = {field.name for field in fields(TrainingConfig)}
    for name, value in vars(args).items():
        if name in valid_fields and value is not None:
            setattr(config, name, value)
    if config.manifest:
        if args.mask_mode is not None and args.mask_mode != "external":
            raise ValueError("Manifest local_restoration uses its trusted external masks; omit --mask-mode")
        config.mask_mode = "external"
    if config.smoke:
        config.max_train_steps = config.max_train_steps or 2
        if args.resolution is None and not args.config:
            config.resolution = 256
        if args.preprocessor is None and not args.config:
            config.preprocessor = "none"
        if args.use_ema is None and not args.config:
            config.use_ema = False
    config.validate()
    if config.resume_from:
        from photo_revival.restoration_inputs import validate_resume_contract
        validate_resume_contract(config.resume_from, config.preprocessing_version, config.resolution)
    return config


def prepare_split(source_pairs, split_name: str, config: TrainingConfig):
    from photo_revival.training.preprocessing import (
        build_training_samples,
        prepare_condition_images,
        prepare_masks,
    )

    conditions = prepare_condition_images(
        source_pairs,
        config.preprocessor,
        Path(config.swinir_cache_dir) / split_name,
        config.swinir_weights,
        config.resolution,
    )
    masks = prepare_masks(
        source_pairs,
        config.mask_mode,
        Path(config.mask_cache_dir) / split_name,
    )
    return build_training_samples(source_pairs, conditions, masks)


def prepare_manifest_splits(config: TrainingConfig):
    from photo_revival.training.manifest import load_manifest
    from photo_revival.training.preprocessing import build_training_samples, prepare_condition_images

    splits = load_manifest(
        config.manifest,
        allow_assistant_visual=config.smoke or config.allow_assistant_visual,
    )
    if not splits["train"]:
        raise ValueError("Training manifest has no train split")
    if not config.smoke and not splits["validation"]:
        raise ValueError("Formal training requires a nonempty independent validation split")
    prepared = {}
    # Test rows have already been validated, but never preprocessed for training or early stopping.
    for split in ("train", "validation"):
        rows = splits[split]
        pairs = [(row.degraded_path, row.clean_path, row.sample_id) for row in rows]
        conditions = prepare_condition_images(
            pairs, config.preprocessor, Path(config.swinir_cache_dir) / split,
            config.swinir_weights, config.resolution,
        )
        prepared[split] = build_training_samples(pairs, conditions, [row.mask_path for row in rows])
    return prepared["train"], prepared["validation"], splits


def main() -> None:
    args = parse_args()
    config = build_config(args)
    import torch

    from photo_revival.training.common import (
        find_training_pairs,
        log,
        set_seed,
        split_training_pairs,
    )
    from photo_revival.training.lora_trainer import train_lora

    set_seed(config.seed)
    log(f"PyTorch {torch.__version__}; CUDA available: {torch.cuda.is_available()}")

    if config.smoke:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
        config.output_dir = str(Path(config.output_dir) / f"smoke_{run_id}")
    output_dir = Path(config.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not config.resume_from:
        raise FileExistsError(f"Output directory is not empty; choose a new --output-dir: {output_dir}")
    split_manifest = None
    if config.manifest:
        train_samples, validation_samples, splits = prepare_manifest_splits(config)
        split_manifest = {name: [row.sample_id for row in rows] for name, rows in splits.items()}
        log(f"Manifest: {len(train_samples)} train, {len(validation_samples)} validation, "
            f"{len(splits['test'])} held-out test (not used)")
    else:
        if config.mask_mode == "full":
            log("Full-mask training removes all condition content; this is whole-image generation, "
                "not a local preservation experiment", "WARN")
        pairs = find_training_pairs(config.clean_dir, config.degraded_dir)
        train_pairs, validation_pairs = split_training_pairs(pairs, config.test_samples)
        log(f"Legacy dataset: {len(train_pairs)} train pairs, {len(validation_pairs)} validation pairs")
        train_samples = prepare_split(train_pairs, "train", config)
        validation_samples = prepare_split(validation_pairs, "validation", config)

    output_dir.mkdir(parents=True, exist_ok=True)
    config.save(output_dir / "config.json")
    if split_manifest is not None:
        (output_dir / "split_sample_ids.json").write_text(
            json.dumps(split_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if args.prepare_only:
        log("Preprocessing complete; training skipped by --prepare-only")
        return
    train_lora(train_samples, validation_samples, config)


if __name__ == "__main__":
    main()
