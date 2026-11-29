"""Compare hard and soft write-back for the completed real-photo LoRA inference."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline


SOURCE_RUN = ROOT / "artifacts/restorations/user_20260917_da577068_lora_v3"
OUT = SOURCE_RUN / "compositing_ablation"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def composite(generated: np.ndarray, source: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    alpha = np.clip(alpha, 0.0, 1.0)[..., None]
    return np.clip(generated * alpha + source * (1.0 - alpha), 0, 255).round().astype(np.uint8)


def boundary_score(output: np.ndarray, source: np.ndarray, hard_mask: np.ndarray) -> float:
    kernel = np.ones((3, 3), np.uint8)
    boundary = cv2.dilate(hard_mask, kernel) != cv2.erode(hard_mask, kernel)
    src_l = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY).astype(np.float32)
    out_l = cv2.cvtColor(output, cv2.COLOR_RGB2GRAY).astype(np.float32)
    src_g = cv2.magnitude(cv2.Sobel(src_l, cv2.CV_32F, 1, 0), cv2.Sobel(src_l, cv2.CV_32F, 0, 1))
    out_g = cv2.magnitude(cv2.Sobel(out_l, cv2.CV_32F, 1, 0), cv2.Sobel(out_l, cv2.CV_32F, 0, 1))
    return float(np.mean(np.abs(out_g[boundary] - src_g[boundary])))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    audit = json.loads((SOURCE_RUN / "audit.json").read_text(encoding="utf-8"))
    assert audit["status"] == "passed"
    assert sha256(SOURCE_RUN / "input.jpg") == audit["input_sha256"]
    assert sha256(SOURCE_RUN / "restored.png") == audit["output_sha256"]

    source_image = open_rgb(SOURCE_RUN / "input.jpg")
    raw = open_rgb(SOURCE_RUN / "raw_working_output.png")
    _, fitted = Pipeline._prepare_working_image(source_image, 1024)
    projected = Pipeline._to_original(raw, fitted, source_image.size)
    projected.save(OUT / "projected_generation.png")

    source = np.asarray(source_image, dtype=np.float32)
    generated = np.asarray(projected, dtype=np.float32)
    hard = np.asarray(Image.open(SOURCE_RUN / "mask_0.4.png").convert("L"), dtype=np.uint8) > 0
    probability = np.load(SOURCE_RUN / "damage_probability.npz")["probability"].astype(np.float32)

    hard_alpha = hard.astype(np.float32)
    feather_alpha = np.asarray(
        Image.fromarray((hard_alpha * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3.0)),
        dtype=np.float32,
    ) / 255.0
    # A continuous confidence matte avoids a separate patch edge around every small component.
    confidence_alpha = np.clip((probability - 0.28) / 0.32, 0.0, 1.0)
    confidence_alpha = np.asarray(
        Image.fromarray((confidence_alpha * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.0)),
        dtype=np.float32,
    ) / 255.0
    height, width = confidence_alpha.shape
    yy, xx = np.mgrid[:height, :width]
    edge_distance = np.minimum.reduce((xx, yy, width - 1 - xx, height - 1 - yy)).astype(np.float32)
    border_ramp = np.clip((edge_distance - 8.0) / 24.0, 0.0, 1.0)
    confidence_border_guard = confidence_alpha * border_ramp

    variants = {
        "hard": hard_alpha,
        "feather_r3": feather_alpha,
        "confidence_028_060": confidence_alpha,
        "confidence_border_guard": confidence_border_guard,
    }
    records = {}
    images = {}
    for name, alpha in variants.items():
        output = composite(generated, source, alpha)
        images[name] = Image.fromarray(output)
        images[name].save(OUT / f"{name}.png")
        changed = np.any(output != source.astype(np.uint8), axis=2)
        records[name] = {
            "boundary_gradient_delta": boundary_score(output, source.astype(np.uint8), hard.astype(np.uint8)),
            "changed_coverage": float(changed.mean()),
            "mean_alpha": float(alpha.mean()),
            "output_sha256": sha256(OUT / f"{name}.png"),
        }

    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
    items = [(source_image, "输入原图"), (images["hard"], "硬边写回"), (images["feather_r3"], "3px 柔化写回"), (images["confidence_028_060"], "置信度渐变写回"), (images["confidence_border_guard"], "置信度渐变 + 边框保护")]
    cell_w, cell_h, label_h = 430, 330, 40
    canvas = Image.new("RGB", (cell_w * 2, (cell_h + label_h) * 3), (244, 242, 234))
    draw = ImageDraw.Draw(canvas)
    for index, (image, label) in enumerate(items):
        row, col = divmod(index, 2)
        copy = image.copy()
        copy.thumbnail((cell_w - 12, cell_h - 12), Image.Resampling.LANCZOS)
        x0, y0 = col * cell_w, row * (cell_h + label_h)
        canvas.paste(copy, (x0 + (cell_w - copy.width) // 2, y0 + label_h + (cell_h - copy.height) // 2))
        draw.text((x0 + 10, y0 + 6), label, font=font, fill=(25, 45, 39))
    canvas.save(OUT / "comparison.jpg", quality=95)

    report = {
        "status": "complete",
        "purpose": "isolate write-back seams while holding the SDXL+LoRA generation fixed",
        "source_run": str(SOURCE_RUN),
        "source_output_sha256": audit["output_sha256"],
        "variants": records,
        "comparison_sha256": sha256(OUT / "comparison.jpg"),
    }
    (OUT / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
