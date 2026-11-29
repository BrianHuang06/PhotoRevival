"""Reproducible restoration comparisons for paired manifests or real photos.

No-reference data never receives PSNR/SSIM. Image-level labels are not masks,
and predicted masks are never treated as segmentation ground truth.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from photo_revival.paths import BASE_MODELS_DIR, EVALUATIONS_DIR, WEIGHTS_DIR
from photo_revival.training.manifest import file_sha256, load_manifest


@dataclass(frozen=True)
class BenchmarkSample:
    sample_id: str
    image_path: Path
    clean_path: Path | None = None
    mask_path: Path | None = None
    source_id: str = ""
    split: str = "unspecified"
    damage_labels: str = ""
    review_status: str = "unreviewed_real_input"


def paired_metrics(reference: Image.Image | None, prediction: Image.Image,
                   mask: Image.Image | None = None) -> dict:
    """Only compute full-reference metrics when an aligned clean target exists."""
    unavailable = {"full_reference_available": False, "mse": None, "psnr_db": None,
                   "psnr_infinite": False, "ssim": None, "masked_mse": None,
                   "outside_mask_mae": None}
    if reference is None:
        return unavailable
    if reference.size != prediction.size:
        raise ValueError("Prediction and clean reference must have identical dimensions")
    from skimage.metrics import structural_similarity

    target = np.asarray(reference.convert("RGB"), dtype=np.float64)
    output = np.asarray(prediction.convert("RGB"), dtype=np.float64)
    squared = (target - output) ** 2
    mse = float(squared.mean())
    shortest = min(target.shape[:2])
    window = min(7, shortest if shortest % 2 else shortest - 1)
    result = dict(unavailable, full_reference_available=True, mse=mse,
                  psnr_db=None if mse == 0 else 10 * math.log10(255 ** 2 / mse),
                  psnr_infinite=mse == 0,
                  ssim=float(structural_similarity(target, output, data_range=255,
                             channel_axis=2, win_size=window)) if window >= 3 else None)
    if mask is not None:
        if mask.size != reference.size:
            raise ValueError("Reference mask dimensions do not match")
        damaged = np.asarray(mask.convert("L")) >= 128
        if damaged.any():
            result["masked_mse"] = float(squared[damaged].mean())
        if (~damaged).any():
            result["outside_mask_mae"] = float(np.abs(target - output)[~damaged].mean())
    return result


def read_samples(args) -> list[BenchmarkSample]:
    if args.manifest:
        splits = load_manifest(args.manifest, allow_assistant_visual=args.allow_assistant_visual)
        rows = [row for split, values in splits.items() if args.split == "all" or split == args.split
                for row in values]
        samples = [BenchmarkSample(row.sample_id, row.degraded_path, row.clean_path,
                   row.mask_path, row.source_id, row.split, "", row.review_status) for row in rows]
    else:
        root = Path(args.real_dir).resolve()
        if not root.is_dir():
            raise FileNotFoundError(root)
        index = root / "indexes" / "dataset_index.csv"
        if index.exists():
            with index.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            samples = []
            for row in rows:
                if args.split != "all" and row.get("split") != args.split:
                    continue
                if args.dataset_class != "all" and row.get("dataset_class") != args.dataset_class:
                    continue
                image_path = (root / row["export_path"]).resolve()
                if not image_path.is_relative_to(root) or not image_path.is_file():
                    raise ValueError(f"Invalid dataset image path: {row['export_path']}")
                samples.append(BenchmarkSample(row["dataset_id"], image_path,
                    source_id=row.get("source_id", ""), split=row.get("split", "unspecified"),
                    damage_labels=row.get("damage_label_list", "")))
        else:
            files = sorted(path for path in root.rglob("*") if path.is_file()
                           and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"})
            samples = [BenchmarkSample(str(path.relative_to(root)), path) for path in files]
    if args.sample_ids:
        selected = {value.strip() for value in args.sample_ids.split(",") if value.strip()}
        samples = [sample for sample in samples if sample.sample_id in selected]
        missing = selected - {sample.sample_id for sample in samples}
        if missing:
            raise ValueError(f"Sample IDs not present in selected split/class: {sorted(missing)}")
    if args.limit:
        samples = samples[:args.limit]
    if not samples:
        raise ValueError("No samples match the requested dataset/split/class")
    return samples


def _read_image(path: Path, mode="RGB") -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert(mode)


def _safe_name(sample_id: str) -> str:
    readable = "".join(char if char.isascii() and (char.isalnum() or char in "-_") else "_"
                       for char in sample_id)[:70]
    return readable + "_" + hashlib.sha256(sample_id.encode()).hexdigest()[:10]


def _save_reports(output_dir: Path, records: list[dict], config: dict) -> None:
    (output_dir / "per_image.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    if records:
        columns = list(dict.fromkeys(key for record in records for key in record))
        with (output_dir / "per_image.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(records)
    summaries = {}
    for method in config["methods"]:
        rows = [row for row in records if row["method"] == method]
        success = [row for row in rows if row["status"] == "ok"]
        stats = {"attempted": len(rows), "succeeded": len(success), "failed": len(rows) - len(success),
                 "perfect_reconstructions": sum(row.get("psnr_infinite", False) for row in success)}
        for metric in ("psnr_db", "ssim", "mse", "masked_mse", "outside_mask_mae", "elapsed_seconds"):
            values = [row[metric] for row in success if row.get(metric) is not None]
            stats["mean_" + metric] = float(np.mean(values)) if values else None
        summaries[method] = stats
    (output_dir / "summary.json").write_text(json.dumps({
        "config": config, "methods": summaries,
        "limitations": ["Real photographs have no clean reference; PSNR/SSIM remain unavailable.",
                        "No Dice/IoU is reported: image-level damage tags are not pixel truth.",
                        "Each method is aggregated over successful cases; consult failures and per-image comparisons.",
                        "Infinite PSNR is represented by psnr_infinite=true, not a fabricated finite value."],
    }, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _comparison(sample: BenchmarkSample, rows: list[dict], destination: Path) -> None:
    panels = [("Input", _read_image(sample.image_path))]
    if sample.clean_path:
        panels.append(("Clean target", _read_image(sample.clean_path)))
    for row in rows:
        if row["method"] == "input":
            continue
        if row.get("prediction_path") and row["status"] == "ok":
            panels.append((row["method"], _read_image(Path(row["prediction_path"]))))
        else:
            panels.append((row["method"] + " FAILED", None))
    thumb_size = (256, 256)
    canvas = Image.new("RGB", (len(panels) * 272 + 16, 306), "#eceff2")
    draw = ImageDraw.Draw(canvas)
    for index, (label, panel) in enumerate(panels):
        x = 16 + index * 272
        draw.text((x, 12), label, fill="#141a22")
        if panel is not None:
            panel = ImageOps.contain(panel, thumb_size, Image.Resampling.LANCZOS)
            canvas.paste(panel, (x + (256 - panel.width) // 2, 38 + (256 - panel.height) // 2))
    canvas.save(destination)


def resolve_target_size(args, methods):
    """Choose ONE size for every arm, including the base-model comparator."""
    from photo_revival.restoration_inputs import load_preprocessing_contract, UNIFIED

    contract = load_preprocessing_contract(args.lora_path) if "lora" in methods else None
    unified = contract is not None and contract["version"] == UNIFIED
    size = args.target_size
    if size is None:
        size = contract["training_resolution"] if unified else 512
    if unified and size != contract["training_resolution"] and not getattr(args, "allow_resolution_mismatch", False):
        raise ValueError("Benchmark resolution differs from training; use --allow-resolution-mismatch for an explicit transfer experiment")
    return size


def run_benchmark(args) -> Path:
    methods = list(dict.fromkeys(value.strip() for value in args.methods.split(",") if value.strip()))
    if not methods or set(methods) - {"input", "swinir", "sdxl", "lora"}:
        raise ValueError("--methods must contain input,swinir,sdxl,lora")
    if "lora" in methods and (not args.lora_path or not Path(args.lora_path).is_dir()):
        raise ValueError("The lora method requires an existing --lora-path directory")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    args.target_size = resolve_target_size(args, methods)
    if args.num_inference_steps < 1 or args.target_size < 64 or args.target_size % 8:
        raise ValueError("Positive inference steps and target_size >=64 divisible by 8 are required")
    if not 0 <= args.strength <= 1 or not 0 <= args.blend_factor <= 1:
        raise ValueError("strength and blend_factor must be between 0 and 1")
    samples = read_samples(args)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
    output_dir = Path(args.output_dir).resolve() if args.output_dir else EVALUATIONS_DIR / ("benchmark_" + run_id)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Benchmark output must be a new or empty directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "predictions").mkdir(exist_ok=True)
    (output_dir / "masks").mkdir(exist_ok=True)
    (output_dir / "comparisons").mkdir(exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(methods=methods, sample_count=len(samples), output_dir=str(output_dir),
                  created_at=datetime.now().isoformat(), method_load_seconds={},
                  mask_policy="Same original-image mask and seed for sdxl/lora; external truth if paired, predicted if real",
                  second_diffusion_stage="disabled", sdxl_use_swinir=False)
    if args.manifest:
        config["manifest_sha256"] = file_sha256(args.manifest)
    config["resolved_models"] = {
        "base_model": str(Path(args.base_model).resolve()),
        "lora_path": str(Path(args.lora_path).resolve()) if args.lora_path else None,
        "swinir_weights": str(Path(args.swinir_weights).resolve()),
    }
    sample_info = [{**asdict(sample), "input_sha256": file_sha256(sample.image_path)} for sample in samples]
    (output_dir / "samples.json").write_text(json.dumps(sample_info, default=str, ensure_ascii=False, indent=2), encoding="utf-8")
    records: list[dict] = []
    # Reuse lossless files between methods without keeping a whole dataset's masks in RAM.
    masks: dict[str, Path] = {}
    for method in methods:
        pipeline = None
        load_error = None
        load_start = time.perf_counter()
        if method != "input":
            try:
                from photo_revival.two_stage_restoration import TwoStageRestorationPipeline
                pipeline = TwoStageRestorationPipeline(
                    sdxl_model_path=args.base_model,
                    lora_path=args.lora_path if method == "lora" else None,
                    swinir_model_path=args.swinir_weights,
                    device=args.device,
                )
                # Loading is lazy inside run so sdxl/lora never load SwinIR.
                if method == "swinir":
                    pipeline.load(load_sdxl=False)
                else:
                    pipeline.load_sdxl()
            except Exception as error:
                load_error = f"{type(error).__name__}: {error}"
        config["method_load_seconds"][method] = time.perf_counter() - load_start
        for sample in samples:
            start = time.perf_counter()
            row = {"sample_id": sample.sample_id, "source_id": sample.source_id, "split": sample.split,
                   "method": method, "input_path": str(sample.image_path), "clean_path": str(sample.clean_path) if sample.clean_path else None,
                   "damage_labels": sample.damage_labels, "review_status": sample.review_status,
                   "seed": args.seed, "status": "error", "error": None, "prediction_path": None,
                   "mask_source": "external_ground_truth" if sample.mask_path else "predicted" if method in {"sdxl", "lora"} else "not_used",
                   "elapsed_seconds": None, **paired_metrics(None, Image.new("RGB", (1, 1)))}
            try:
                if load_error:
                    raise RuntimeError(load_error)
                image = _read_image(sample.image_path)
                clean = _read_image(sample.clean_path) if sample.clean_path else None
                truth_mask = _read_image(sample.mask_path, "L") if sample.mask_path else None
                if method == "input":
                    result = image.copy()
                elif method == "swinir":
                    result = pipeline.run(image, mode="enhance_only", use_swinir=True, seed=args.seed,
                                          target_size=args.target_size, blend_factor=args.blend_factor)["final"]
                else:
                    if sample.sample_id not in masks:
                        selected_mask = truth_mask if truth_mask is not None else pipeline.detect_preview(
                            image, sensitivity=args.detection_sensitivity, target_size=args.target_size)
                        masks[sample.sample_id] = output_dir / "masks" / (_safe_name(sample.sample_id) + ".png")
                        selected_mask.save(masks[sample.sample_id])
                    result = pipeline.run(image, mode="restore", use_swinir=False, seed=args.seed,
                        stage1_strength=args.strength, stage2_strength=0.0, guidance_scale=args.guidance_scale,
                        num_inference_steps=args.num_inference_steps, target_size=args.target_size,
                        allow_resolution_mismatch=getattr(args, "allow_resolution_mismatch", False),
                        blend_factor=args.blend_factor, external_mask=_read_image(masks[sample.sample_id], "L"),
                        detection_sensitivity=args.detection_sensitivity)["final"]
                if result.size != image.size:
                    raise ValueError(f"Method changed original size from {image.size} to {result.size}")
                row.update(paired_metrics(clean, result, truth_mask))
                destination = output_dir / "predictions" / f"{_safe_name(sample.sample_id)}_{method}.png"
                result.save(destination)
                row.update(status="ok", prediction_path=str(destination), width=result.width, height=result.height)
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"
            row["elapsed_seconds"] = time.perf_counter() - start
            records.append(row)
            _save_reports(output_dir, records, config)
            print(f"{method}: {sample.sample_id}: {row['status']} ({row['elapsed_seconds']:.2f}s) "
                  f"{row['error'] or ''}", flush=True)
        if pipeline is not None:
            pipeline.cleanup()
            del pipeline
    for sample in samples:
        try:
            _comparison(sample, [row for row in records if row["sample_id"] == sample.sample_id],
                        output_dir / "comparisons" / (_safe_name(sample.sample_id) + ".png"))
        except Exception as error:
            config.setdefault("comparison_errors", []).append(f"{sample.sample_id}: {error}")
    _save_reports(output_dir, records, config)
    print(f"Benchmark saved to {output_dir}", flush=True)
    return output_dir


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest")
    source.add_argument("--real-dir", help="MarkedImages root or a directory of unpaired real photographs")
    parser.add_argument("--split", choices=["train", "validation", "test", "all"], default="validation")
    parser.add_argument("--dataset-class", choices=["damaged_obvious", "clean_near", "all"], default="damaged_obvious")
    parser.add_argument("--sample-ids", help="Comma-separated IDs within the selected split/class")
    parser.add_argument("--allow-assistant-visual", action="store_true", help="Allow explicitly labelled exploratory targets")
    parser.add_argument("--methods", default="input,swinir,sdxl")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--base-model", default=str(BASE_MODELS_DIR / "AI-ModelScope" / "stable-diffusion-xl-1___0-inpainting-0___1"))
    parser.add_argument("--lora-path")
    parser.add_argument("--swinir-weights", default=str(WEIGHTS_DIR / "realesrgan_s4_swinir_100k.pth"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strength", type=float, default=0.4)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--num-inference-steps", type=int, default=20)
    parser.add_argument("--target-size", type=int, default=None,
                        help="Use the versioned LoRA training size for ALL comparison arms; otherwise 512")
    parser.add_argument("--allow-resolution-mismatch", action="store_true")
    parser.add_argument("--blend-factor", type=float, default=1.0)
    parser.add_argument("--detection-sensitivity", type=float, default=0.5)
    return parser.parse_args()


def main():
    run_benchmark(parse_args())


if __name__ == "__main__":
    main()
