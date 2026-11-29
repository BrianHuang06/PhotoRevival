"""Test whether the learned detector probability can serve as a soft write-back matte."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/evaluation"))
from photo_revival import learned_scratch_detection as detector
import scratch_candidate_verifier as candidate
from pilot_v4_writeback_strength import metrics, open_image, sha256


DATA = ROOT / "data/work/clean_texture_scratch_v4_unfiltered_random"
GEN = ROOT / "artifacts/evaluations/v4_writeback_strength_pilot_20260917"
DETECTOR_RUN = ROOT / "artifacts/evaluations/v4_general_damage_segmentation_fp32_20260917"
CHECKPOINT = DETECTOR_RUN / "decoder_step300.pt"
OUT = ROOT / "artifacts/evaluations/v4_soft_confidence_pilot_20260917"


def blend(generated: np.ndarray, degraded: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    alpha = np.clip(alpha, 0, 1)[..., None]
    return np.clip(generated * alpha + degraded * (1 - alpha), 0, 255).round().astype(np.uint8)


def main() -> None:
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError(f"Refusing to overwrite {OUT}")
    OUT.mkdir(parents=True); (OUT / "predictions").mkdir(); (OUT / "comparisons").mkdir(); (OUT / "probabilities").mkdir()
    assert json.loads((GEN / "status.json").read_text())["status"] == "complete"
    detector_audit = json.loads((DETECTOR_RUN / "audit.json").read_text(encoding="utf-8"))
    assert detector_audit["status"] == "passed"
    with (DATA / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        samples = [row for row in csv.DictReader(handle) if row["split"] == "test" and row["level"] == "medium"]
    assert len(samples) == 5

    protocol = {
        "status": "locked_before_inference",
        "purpose": "replace binary write-back with learned soft confidence",
        "samples": [row["sample_id"] for row in samples],
        "generation_source": "saved s40_hard result; clean target and alpha were not used for SDXL generation",
        "variants": {"pred_raw": "raw detector probability", "pred_calibrated": "clip((p-0.28)/0.32), fixed before this paired evaluation", "oracle_alpha": "diagnostic ceiling from previous pilot"},
        "limitations": "Saved hard output contains generated pixels only inside true support; detector false positives outside support cannot be assessed here.",
        "dependencies": {str(path): sha256(path) for path in [Path(__file__), CHECKPOINT, DATA / "manifest.csv", GEN / "summary.json"]},
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    detector._load_model.cache_clear()
    model, provenance = detector._load_model()
    model.cpu().float().eval().requires_grad_(False)
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    assert state["base_sha256"] == provenance["weights_sha256"]
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state["trainable_state"].items():
            parameters[name].copy_(value)

    records = []
    calibration = []
    for row in samples:
        sample_id = row["sample_id"]
        degraded_image = open_image(DATA / row["degraded_path"])
        clean_image = open_image(DATA / row["clean_path"])
        mask_image = open_image(DATA / row["mask_path"], "L")
        oracle_image = open_image(DATA / row["alpha_path"], "L")
        generated_image = open_image(GEN / "predictions" / f"{sample_id}_s40_hard.png")
        oracle_output = open_image(GEN / "predictions" / f"{sample_id}_s40_oracle_alpha.png")
        degraded = np.asarray(degraded_image, dtype=np.float32)
        clean = np.asarray(clean_image, dtype=np.uint8)
        generated = np.asarray(generated_image, dtype=np.float32)
        mask = np.asarray(mask_image) >= 128
        oracle_alpha = np.asarray(oracle_image, dtype=np.float32) / 255.0
        gray = np.asarray(degraded_image.convert("L"), dtype=np.uint8)
        first, second = candidate.predict(model, gray)
        probability = np.maximum(first, second).astype(np.float32)
        np.savez_compressed(OUT / "probabilities" / f"{sample_id}.npz", probability=probability)
        Image.fromarray((np.clip(probability, 0, 1) * 255).astype(np.uint8)).save(OUT / "probabilities" / f"{sample_id}.png")
        pred_calibrated = np.clip((probability - 0.28) / 0.32, 0.0, 1.0)
        variants = {
            "input": degraded.astype(np.uint8),
            "s40_pred_raw": blend(generated, degraded, probability),
            "s40_pred_calibrated": blend(generated, degraded, pred_calibrated),
            "s40_oracle_alpha": np.asarray(oracle_output, dtype=np.uint8),
        }
        for name, output in variants.items():
            if name != "input":
                Image.fromarray(output).save(OUT / "predictions" / f"{sample_id}_{name}.png")
            records.append({"sample_id": sample_id, "source_id": row["source_id"], "variant": name, **metrics(clean, output, mask)})
        calibration.append({
            "sample_id": sample_id,
            "alpha_mae_raw": float(np.mean(np.abs(probability - oracle_alpha))),
            "alpha_mae_calibrated": float(np.mean(np.abs(pred_calibrated - oracle_alpha))),
            "alpha_mse_raw": float(np.mean((probability - oracle_alpha) ** 2)),
            "alpha_mse_calibrated": float(np.mean((pred_calibrated - oracle_alpha) ** 2)),
            "pearson_raw": float(np.corrcoef(probability.ravel(), oracle_alpha.ravel())[0, 1]),
        })
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 19)
        panels = [(degraded_image, "输入"), (clean_image, "真值"), (Image.fromarray(variants["s40_pred_raw"]), "检测概率写回"), (Image.fromarray(variants["s40_pred_calibrated"]), "校准概率写回"), (oracle_output, "真实透明度上限")]
        cell_w, cell_h, label_h = 300, 280, 38
        sheet = Image.new("RGB", (cell_w * 5, cell_h + label_h), (244, 242, 234)); draw = ImageDraw.Draw(sheet)
        for index, (image, label) in enumerate(panels):
            copy = image.copy(); copy.thumbnail((cell_w - 10, cell_h - 10), Image.Resampling.LANCZOS)
            sheet.paste(copy, (index * cell_w + (cell_w - copy.width) // 2, label_h + (cell_h - copy.height) // 2)); draw.text((index * cell_w + 7, 6), label, font=font, fill=(25, 45, 39))
        sheet.save(OUT / "comparisons" / f"{sample_id}.jpg", quality=94)
        print(f"{sample_id} complete", flush=True)

    grouped = defaultdict(list)
    for record in records: grouped[record["variant"]].append(record)
    summary = {}
    for variant, values in grouped.items():
        summary[variant] = {"n_sources": len(values)}
        for key in ("mse", "psnr_db", "ssim", "masked_mse", "outside_mask_mae"):
            summary[variant]["mean_" + key] = float(np.mean([value[key] for value in values if value[key] is not None]))
        summary[variant]["better_masked_mse_than_input"] = sum(value["masked_mse"] < next(x["masked_mse"] for x in records if x["sample_id"] == value["sample_id"] and x["variant"] == "input") for value in values)
    result = {"status": "complete", "summary": summary, "calibration_mean": {key: float(np.mean([row[key] for row in calibration])) for key in calibration[0] if key != "sample_id"}, "limitations": [protocol["limitations"], "Five source pilot", "Detector was trained on the same v4 release training split, with source-disjoint test photos but a shared texture pool"]}
    (OUT / "records.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "calibration.json").write_text(json.dumps(calibration, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "status.json").write_text(json.dumps({"status": "complete"}) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
