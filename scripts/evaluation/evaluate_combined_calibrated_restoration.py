"""Downstream restoration check for the validation-calibrated combined detector."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/training"))
sys.path.insert(0, str(ROOT / "scripts/evaluation"))
from photo_revival import learned_scratch_detection as detector
import train_combined_alpha_ablation as parent
from pilot_v4_writeback_strength import metrics


DATA = ROOT / "data/work/combined_damage_v1"
CALIBRATION = ROOT / "artifacts/evaluations/combined_alpha_calibration_20260919"
PARENT = ROOT / "artifacts/evaluations/combined_alpha_ablation_1200_20260919"
CHECKPOINT = PARENT / "alpha_combined_3to1_1200_step1200.pt"
HISTORY = ROOT / "artifacts/evaluations/v4_alpha_multiscale_20260918/probabilities"
RESTORE = ROOT / "artifacts/evaluations/v4_writeback_strength_pilot_20260917/predictions"
OUT = CALIBRATION / "restoration_check"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path): return json.loads(path.read_text(encoding="utf-8"))
def write_json(path: Path, value): path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle: return list(csv.DictReader(handle))


def rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image: return np.asarray(image.convert("RGB"), dtype=np.uint8)


def composite(generated: np.ndarray, degraded: np.ndarray, matte: np.ndarray) -> np.ndarray:
    return np.clip(generated.astype(np.float32) * matte[..., None] + degraded.astype(np.float32) * (1 - matte[..., None]), 0, 255).round().astype(np.uint8)


def make_sheet(samples: list[dict], path: Path) -> None:
    labels = ("clean", "damaged", "history300", "combined_cal", "oracle")
    cell, header = 260, 28
    sheet = Image.new("RGB", (cell * len(labels), (cell + header) * len(samples)), "white")
    draw = ImageDraw.Draw(sheet)
    for row_index, sample in enumerate(samples):
        for column, label in enumerate(labels):
            image = ImageOps.contain(Image.open(sample[label]).convert("RGB"), (cell - 4, cell - header - 4))
            x = column * cell + (cell - image.width) // 2; y = row_index * (cell + header) + header
            sheet.paste(image, (x, y)); draw.text((column * cell + 5, row_index * (cell + header) + 6), f"{sample['sample_id']} {label}", fill="black")
    sheet.save(path, quality=92)


def main() -> None:
    if OUT.exists(): raise RuntimeError(f"Preserve existing check: {OUT}")
    scale = float(read_json(CALIBRATION / "selection.json")["selected_scale"])
    rows = [row for row in read_csv(DATA / "paired_test.csv") if row["level"] == "medium"]
    if len(rows) != 5: raise RuntimeError("expected five medium test rows")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    detector._load_model.cache_clear(); model, provenance = detector._load_model()
    if checkpoint["base_sha256"] != provenance["weights_sha256"]: raise RuntimeError("base mismatch")
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in checkpoint["trainable_state"].items(): parameters[name].copy_(value)
    device = "cuda" if torch.cuda.is_available() else "cpu"; model.to(device).float().eval().requires_grad_(False)
    OUT.mkdir(parents=True); visuals = []; records = []
    for row in rows:
        sample_id = row["original_sample_id"]
        clean_path = ROOT / row["clean_path"]; degraded_path = ROOT / row["degraded_path"]; mask_path = ROOT / row["mask_path"]; oracle_path = ROOT / row["alpha_path"]
        generated_path = RESTORE / f"{sample_id}_s40_hard.png"; history_path = HISTORY / f"{sample_id}.npz"
        clean = rgb(clean_path); degraded = rgb(degraded_path); generated = rgb(generated_path); mask = parent.gray(mask_path) >= 128; oracle_alpha = parent.alpha(oracle_path)
        with np.load(history_path) as values: history_alpha = values["mean"].copy()
        combined_alpha = np.clip(parent.predict_multiscale(model, parent.gray(degraded_path), device) * scale, 0, 1)
        outputs = {
            "input": degraded,
            "history300": composite(generated, degraded, history_alpha),
            "combined_cal": composite(generated, degraded, combined_alpha),
            "oracle": composite(generated, degraded, oracle_alpha),
        }
        sample_dir = OUT / sample_id; sample_dir.mkdir()
        paths = {"clean": clean_path, "damaged": degraded_path}
        for arm, output in outputs.items():
            output_path = sample_dir / f"{arm}.png"; Image.fromarray(output).save(output_path); paths[arm] = output_path
            records.append({"sample_id": sample_id, "arm": arm, **metrics(clean, output, mask)})
        visuals.append({"sample_id": sample_id, "clean": str(paths["clean"]), "damaged": str(paths["damaged"]), "history300": str(paths["history300"]), "combined_cal": str(paths["combined_cal"]), "oracle": str(paths["oracle"])})
    summary = {}
    for arm in ("input", "history300", "combined_cal", "oracle"):
        values = [row for row in records if row["arm"] == arm]
        summary[arm] = {"sources": len(values), **{"mean_" + key: float(np.mean([row[key] for row in values])) for key in ("psnr_db", "ssim", "masked_mse")}, "better_than_input": sum(row["masked_mse"] < next(item["masked_mse"] for item in records if item["sample_id"] == row["sample_id"] and item["arm"] == "input") for row in values)}
    make_sheet(visuals, OUT / "comparison.jpg")
    protocol = {"scale": scale, "test_selection": "none; reuses validation-only scale", "same_generated_candidate": "existing LoRA strength-0.40 hard output for every matte", "dependencies": {str(path): sha256(path) for path in [Path(__file__), CHECKPOINT, CALIBRATION / "selection.json", DATA / "paired_test.csv"] + [RESTORE / f"{row['original_sample_id']}_s40_hard.png" for row in rows] + [HISTORY / f"{row['original_sample_id']}.npz" for row in rows]}}
    write_json(OUT / "protocol.json", protocol); write_json(OUT / "records.json", records); write_json(OUT / "summary.json", summary); write_json(OUT / "audit.json", {"status": "passed", "sources": 5, "outputs": 20, "comparison_sha256": sha256(OUT / "comparison.jpg"), "summary_sha256": sha256(OUT / "summary.json")})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__": main()
