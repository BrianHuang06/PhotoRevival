"""Run a single-variable real-photo ablation: detector threshold 0.30 vs 0.40."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import psutil
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline


SOURCE_RUN = ROOT / "artifacts/restorations/user_20260917_da577068_lora_v3"
OUT = SOURCE_RUN / "mask_coverage_ablation_t030"
BASE = ROOT / "models/base/AI-ModelScope/stable-diffusion-xl-1___0-inpainting-0___1"
LORA = ROOT / "models/checkpoints/texture_v3_ablation/standard_qkvout_maskloss_seed42_full_epoch_step429_20260909/final"
PROMPT = "restored historical photograph of two people, repaired emulsion damage and stains, preserve identity and composition, natural sepia tone, photographic detail"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    audit = json.loads((SOURCE_RUN / "audit.json").read_text(encoding="utf-8"))
    assert audit["status"] == "passed"
    assert sha256(SOURCE_RUN / "input.jpg") == audit["input_sha256"]
    if (OUT / "status.json").exists():
        raise RuntimeError("A completed or partial run already exists; refusing to overwrite it")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if psutil.virtual_memory().available < 7 * 2**30:
        raise RuntimeError("Less than 7 GiB available RAM")

    source_image = open_rgb(SOURCE_RUN / "input.jpg")
    writeback = Image.open(SOURCE_RUN / "mask_0.3.png").convert("L")
    radius = math.ceil(4 * max(source_image.size) / 512)
    generation_mask = writeback.filter(ImageFilter.MaxFilter(radius * 2 + 1))
    generation_mask.save(OUT / "generation_mask.png")

    protocol = {
        "purpose": "mask threshold ablation",
        "changed_variable": {"detector_threshold": 0.30},
        "fixed": {"seed": 42, "strength": 0.55, "steps": 30, "guidance": 7.5, "working_long_side": 1024, "prompt": PROMPT},
        "source_input_sha256": audit["input_sha256"],
        "mask_sha256": sha256(SOURCE_RUN / "mask_0.3.png"),
        "lora_sha256": sha256(LORA / "adapter_model.safetensors"),
        "script_sha256": sha256(Path(__file__)),
        "downloads": False,
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.9, 0)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    pipe = None
    try:
        pipe = Pipeline(str(BASE), str(LORA), device="cuda")
        pipe.load_sdxl()
        working, fitted = Pipeline._prepare_working_image(source_image, 1024)
        work_mask = Pipeline._mask_to_working(generation_mask, fitted, working.size)
        raw = pipe.stage1_repair(working, work_mask, prompt=PROMPT, strength=0.55, seed=42, guidance_scale=7.5, num_inference_steps=30)
        raw.save(OUT / "raw_working_output.png")
        projected = Pipeline._to_original(raw, fitted, source_image.size)
        projected.save(OUT / "projected_generation.png")
    finally:
        if pipe is not None:
            pipe.cleanup()
        gc.collect()
        torch.cuda.empty_cache()

    source = np.asarray(source_image, dtype=np.float32)
    generated = np.asarray(projected, dtype=np.float32)
    probability = np.load(SOURCE_RUN / "damage_probability.npz")["probability"].astype(np.float32)
    alpha = np.clip((probability - 0.20) / 0.32, 0.0, 1.0)
    alpha = np.asarray(Image.fromarray((alpha * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.0)), dtype=np.float32) / 255.0
    height, width = alpha.shape
    yy, xx = np.mgrid[:height, :width]
    distance = np.minimum.reduce((xx, yy, width - 1 - xx, height - 1 - yy)).astype(np.float32)
    alpha *= np.clip((distance - 8.0) / 24.0, 0.0, 1.0)
    output = np.clip(generated * alpha[..., None] + source * (1.0 - alpha[..., None]), 0, 255).round().astype(np.uint8)
    Image.fromarray(output).save(OUT / "restored_t030.png")

    previous = open_rgb(SOURCE_RUN / "compositing_ablation/confidence_border_guard.png")
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 23)
    items = [(source_image, "输入原图"), (previous, "阈值 0.4"), (Image.fromarray(output), "阈值 0.3")]
    cell_w, cell_h, label_h = 520, 400, 42
    comparison = Image.new("RGB", (cell_w * 3, cell_h + label_h), (244, 242, 234))
    draw = ImageDraw.Draw(comparison)
    for index, (image, label) in enumerate(items):
        copy = image.copy()
        copy.thumbnail((cell_w - 14, cell_h - 14), Image.Resampling.LANCZOS)
        comparison.paste(copy, (index * cell_w + (cell_w - copy.width) // 2, label_h + (cell_h - copy.height) // 2))
        draw.text((index * cell_w + 10, 7), label, font=font, fill=(25, 45, 39))
    comparison.save(OUT / "comparison.jpg", quality=95)

    changed = np.any(output != source.astype(np.uint8), axis=2)
    record = {
        "status": "complete",
        "seconds": time.perf_counter() - started,
        "binary_mask_coverage": float((np.asarray(writeback) > 0).mean()),
        "changed_coverage": float(changed.mean()),
        "mean_alpha": float(alpha.mean()),
        "peak_gpu_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
        "peak_gpu_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
        "output_sha256": sha256(OUT / "restored_t030.png"),
        "comparison_sha256": sha256(OUT / "comparison.jpg"),
        "downloads": False,
    }
    (OUT / "status.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
