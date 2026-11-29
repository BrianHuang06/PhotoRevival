"""Paired five-source pilot for strength and write-back policy on user texture v4."""
from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import psutil
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from skimage.metrics import structural_similarity


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline


DATA = ROOT / "data/work/clean_texture_scratch_v4_unfiltered_random"
OUT = ROOT / "artifacts/evaluations/v4_writeback_strength_pilot_20260917"
BASE = ROOT / "models/base/AI-ModelScope/stable-diffusion-xl-1___0-inpainting-0___1"
LORA = ROOT / "models/checkpoints/texture_v3_ablation/standard_qkvout_maskloss_seed42_full_epoch_step429_20260909/final"
PROMPT = "restore old photo, remove scratches, dust, stains and damage, preserve the original person, clothing and background, natural photographic detail"
STRENGTHS = (0.40, 0.55)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def open_image(path: Path, mode: str = "RGB") -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert(mode)


def metrics(clean: np.ndarray, output: np.ndarray, mask: np.ndarray) -> dict:
    error = (clean.astype(np.float64) - output.astype(np.float64)) ** 2
    mse = float(error.mean())
    return {
        "mse": mse,
        "psnr_db": float(10 * math.log10(255**2 / mse)) if mse else 99.0,
        "ssim": float(structural_similarity(clean, output, data_range=255, channel_axis=2)),
        "masked_mse": float(error[mask].mean()),
        "outside_mask_mae": float(np.abs(clean.astype(np.float64) - output.astype(np.float64))[~mask].mean()) if (~mask).any() else None,
    }


def blend(generated: np.ndarray, degraded: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    alpha = np.clip(alpha, 0, 1)[..., None]
    return np.clip(generated * alpha + degraded * (1 - alpha), 0, 255).round().astype(np.uint8)


def main() -> None:
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError(f"Refusing to overwrite {OUT}")
    OUT.mkdir(parents=True)
    (OUT / "predictions").mkdir()
    (OUT / "comparisons").mkdir()
    audit = json.loads((DATA / "audit.json").read_text(encoding="utf-8"))
    assert audit["status"] == "passed" and audit["texture_pool_size"] == 250
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if psutil.virtual_memory().available < 7 * 2**30:
        raise RuntimeError("Less than 7 GiB available RAM")
    with (DATA / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        samples = [row for row in csv.DictReader(handle) if row["split"] == "test" and row["level"] == "medium"]
    assert len(samples) == 5 and len({row["source_id"] for row in samples}) == 5

    dependencies = [Path(__file__), DATA / "manifest.csv", DATA / "audit.json", LORA / "adapter_model.safetensors", LORA / "adapter_config.json"]
    protocol = {
        "status": "locked_before_inference",
        "dataset": str(DATA),
        "selection": "all five test sources, medium level, one sample per source",
        "sample_ids": [row["sample_id"] for row in samples],
        "input_to_model": "degraded image plus exact synthetic support mask; clean target and alpha never enter generation",
        "strengths": STRENGTHS,
        "writeback": ["hard_binary", "feather_r3", "oracle_alpha"],
        "primary_metrics": ["masked_mse", "full_psnr_db", "ssim"],
        "fixed": {"seed": 42, "steps": 30, "guidance": 7.5, "working_long_side": 1024, "prompt": PROMPT},
        "interpretation": "oracle_alpha is diagnostic only and cannot be used for unpaired real photographs",
        "dependencies": {str(path): sha256(path) for path in dependencies},
        "downloads": False,
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.9, 0)
    torch.cuda.reset_peak_memory_stats()
    pipe = Pipeline(str(BASE), str(LORA), device="cuda")
    started = time.perf_counter()
    records = []
    try:
        pipe.load_sdxl()
        for sample_index, row in enumerate(samples, 1):
            degraded_image = open_image(DATA / row["degraded_path"])
            clean_image = open_image(DATA / row["clean_path"])
            mask_image = open_image(DATA / row["mask_path"], "L")
            alpha_image = open_image(DATA / row["alpha_path"], "L")
            assert degraded_image.size == clean_image.size == mask_image.size == alpha_image.size
            degraded = np.asarray(degraded_image, dtype=np.float32)
            clean = np.asarray(clean_image, dtype=np.uint8)
            mask = np.asarray(mask_image) >= 128
            binary_alpha = mask.astype(np.float32)
            feather_alpha = np.asarray(mask_image.filter(ImageFilter.GaussianBlur(3.0)), dtype=np.float32) / 255.0
            oracle_alpha = np.asarray(alpha_image, dtype=np.float32) / 255.0
            records.append({"sample_id": row["sample_id"], "source_id": row["source_id"], "variant": "input", **metrics(clean, degraded.astype(np.uint8), mask)})

            working, fitted = Pipeline._prepare_working_image(degraded_image, 1024)
            radius = math.ceil(4 * max(degraded_image.size) / 512)
            generation_mask = mask_image.filter(ImageFilter.MaxFilter(radius * 2 + 1))
            work_mask = Pipeline._mask_to_working(generation_mask, fitted, working.size)
            outputs = {}
            for strength in STRENGTHS:
                raw = pipe.stage1_repair(working, work_mask, prompt=PROMPT, strength=strength, seed=42, guidance_scale=7.5, num_inference_steps=30)
                generated_image = Pipeline._to_original(raw, fitted, degraded_image.size)
                generated = np.asarray(generated_image, dtype=np.float32)
                for policy, alpha in (("hard", binary_alpha), ("feather", feather_alpha), ("oracle_alpha", oracle_alpha)):
                    name = f"s{int(strength * 100):02d}_{policy}"
                    output = blend(generated, degraded, alpha)
                    outputs[name] = Image.fromarray(output)
                    path = OUT / "predictions" / f"{row['sample_id']}_{name}.png"
                    outputs[name].save(path)
                    records.append({"sample_id": row["sample_id"], "source_id": row["source_id"], "variant": name, **metrics(clean, output, mask)})

            font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
            panels = [(degraded_image, "破损输入"), (clean_image, "干净真值"), (outputs["s40_feather"], "强度0.40 柔化"), (outputs["s55_feather"], "强度0.55 柔化")]
            cell_w, cell_h, label_h = 360, 300, 38
            sheet = Image.new("RGB", (cell_w * 4, cell_h + label_h), (244, 242, 234))
            draw = ImageDraw.Draw(sheet)
            for index, (image, label) in enumerate(panels):
                copy = image.copy(); copy.thumbnail((cell_w - 12, cell_h - 12), Image.Resampling.LANCZOS)
                sheet.paste(copy, (index * cell_w + (cell_w - copy.width) // 2, label_h + (cell_h - copy.height) // 2))
                draw.text((index * cell_w + 8, 6), label, font=font, fill=(25, 45, 39))
            sheet.save(OUT / "comparisons" / f"{row['sample_id']}.jpg", quality=94)
            (OUT / "records.partial.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"[{sample_index}/5] {row['sample_id']} complete", flush=True)
    finally:
        pipe.cleanup()
        del pipe
        gc.collect(); torch.cuda.empty_cache()

    grouped = defaultdict(list)
    for record in records:
        grouped[record["variant"]].append(record)
    summary = {}
    for variant, values in grouped.items():
        summary[variant] = {"n_sources": len(values)}
        for key in ("mse", "psnr_db", "ssim", "masked_mse", "outside_mask_mae"):
            present = [value[key] for value in values if value[key] is not None]
            summary[variant]["mean_" + key] = float(np.mean(present)) if present else None
        summary[variant]["better_masked_mse_than_input"] = sum(value["masked_mse"] < next(x["masked_mse"] for x in records if x["sample_id"] == value["sample_id"] and x["variant"] == "input") for value in values)
    result = {
        "status": "complete",
        "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
        "peak_gpu_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
        "summary": summary,
        "limitations": ["Five source pilot only", "The test texture pool is shared with training splits", "oracle_alpha is unavailable for real photographs"],
        "downloads": False,
    }
    (OUT / "records.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "status.json").write_text(json.dumps({"status": "complete"}) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
