"""Evaluate a fixed arithmetic ensemble of three calibrated combined models."""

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
from pilot_v4_writeback_strength import metrics as restoration_metrics


DATA = ROOT / "data/work/combined_damage_v1"
MULTI = ROOT / "artifacts/evaluations/combined_alpha_multiseed_20260919"
FIRST = ROOT / "artifacts/evaluations/combined_alpha_ablation_1200_20260919"
CAL = ROOT / "artifacts/evaluations/combined_alpha_calibration_20260919"
RESTORE = ROOT / "artifacts/evaluations/v4_writeback_strength_pilot_20260917/predictions"
OUT = ROOT / "artifacts/evaluations/combined_alpha_seed_ensemble_20260919"
SEEDS = (2026091901, 2026091902, 2026091903)


def read_json(path: Path): return json.loads(path.read_text(encoding="utf-8"))
def write_json(path: Path, value): path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""): digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle: return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n"); writer.writeheader(); writer.writerows(rows)


def checkpoints_and_scales() -> tuple[dict[int, Path], dict[int, float]]:
    checkpoints = {
        2026091901: FIRST / "alpha_combined_3to1_1200_step1200.pt",
        2026091902: MULTI / "alpha_combined_seed2026091902_step1200.pt",
        2026091903: MULTI / "alpha_combined_seed2026091903_step1200.pt",
    }
    scales = {
        2026091901: float(read_json(CAL / "selection.json")["selected_scale"]),
        2026091902: float(read_json(MULTI / "selection_seed2026091902.json")["selected_scale"]),
        2026091903: float(read_json(MULTI / "selection_seed2026091903.json")["selected_scale"]),
    }
    return checkpoints, scales


def weak_auc(records: list[dict]) -> float:
    positives = [row["top1pct_mean"] for row in records if row["dataset_class"] == "damaged_obvious"]
    negatives = [row["top1pct_mean"] for row in records if row["dataset_class"] == "clean_near"]
    return sum(1 if p > n else .5 if p == n else 0 for p in positives for n in negatives) / (len(positives) * len(negatives))


def contact_sheet(records: list[dict], path: Path) -> None:
    rows = sorted((row for row in records if row["dataset_class"] == "clean_near"), key=lambda row: row["coverage_gt_0_1"], reverse=True)[:12]
    cell, header, columns = 280, 50, 4
    sheet = Image.new("RGB", (cell * columns, (cell + header) * 3), "white"); draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(rows):
        image = ImageOps.contain(Image.open(ROOT / row["image_path"]).convert("RGB"), (cell - 6, cell - header - 6))
        x = (index % columns) * cell + (cell - image.width) // 2; y = (index // columns) * (cell + header) + header
        sheet.paste(image, (x, y)); draw.text(((index % columns) * cell + 5, (index // columns) * (cell + header) + 5), f"{row['record_id']}\ncoverage={row['coverage_gt_0_1']:.4f}", fill="black")
    sheet.save(path, quality=92)


def main() -> None:
    if OUT.exists(): raise RuntimeError(f"Preserve existing ensemble: {OUT}")
    checkpoints, scales = checkpoints_and_scales()
    dependencies = [Path(__file__), DATA / "paired_test.csv", DATA / "real_test_manifest.csv", MULTI / "summary.json", CAL / "summary.json", Path(detector.__file__), detector.CHECKPOINT] + list(checkpoints.values())
    protocol = {
        "experiment": OUT.name, "seeds": list(SEEDS), "scales": scales,
        "ensemble": "arithmetic mean of three independently trained, validation-calibrated probability maps",
        "parameters_selected_from_test": False,
        "motivation": "suppress seed-specific high responses on normal structures after multiseed replication failed the clean-coverage criterion",
        "disclosure": "This ensemble rule is a development response to the multiseed real-test diagnostic, not a new blind result.",
        "dependencies": {str(path): sha256(path) for path in dependencies},
    }
    OUT.mkdir(parents=True); (OUT / "restorations").mkdir(); write_json(OUT / "protocol.json", protocol)
    states = {}; base_hash = None
    for seed, path in checkpoints.items():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True); base_hash = base_hash or checkpoint["base_sha256"]
        if checkpoint["base_sha256"] != base_hash: raise RuntimeError("base mismatch")
        states[seed] = checkpoint["trainable_state"]
    detector._load_model.cache_clear(); model, provenance = detector._load_model()
    if provenance["weights_sha256"] != base_hash: raise RuntimeError("base changed")
    parameters = dict(model.named_parameters()); device = "cuda" if torch.cuda.is_available() else "cpu"; model.to(device).float().eval().requires_grad_(False)

    def predict(image: np.ndarray) -> np.ndarray:
        total = None
        for seed in SEEDS:
            with torch.no_grad():
                for name, value in states[seed].items(): parameters[name].copy_(value)
            probability = np.clip(parent.predict_multiscale(model, image, device) * scales[seed], 0, 1)
            total = probability if total is None else total + probability
        return total / len(SEEDS)

    paired_records = []; restoration = []
    paired_rows = read_csv(DATA / "paired_test.csv")
    for row in paired_rows:
        probability = predict(parent.gray(ROOT / row["degraded_path"])); target = parent.alpha(ROOT / row["alpha_path"])
        paired_records.append({"record_id": row["record_id"], "source_id": row["source_id"], "level": row["level"], **parent.alpha_metrics(probability, target)})
        if row["level"] == "medium":
            sample = row["original_sample_id"]; clean = np.asarray(Image.open(ROOT / row["clean_path"]).convert("RGB"), np.uint8); degraded = np.asarray(Image.open(ROOT / row["degraded_path"]).convert("RGB"), np.float32); generated = np.asarray(Image.open(RESTORE / f"{sample}_s40_hard.png").convert("RGB"), np.float32); mask = parent.gray(ROOT / row["mask_path"]) >= 128
            output = np.clip(generated * probability[..., None] + degraded * (1 - probability[..., None]), 0, 255).round().astype(np.uint8); output_path = OUT / "restorations" / f"{sample}.png"; Image.fromarray(output).save(output_path)
            restoration.append({"sample_id": sample, **restoration_metrics(clean, output, mask), "output_path": str(output_path)})
    real_records = []; real_rows = read_csv(DATA / "real_test_manifest.csv")
    for index, row in enumerate(real_rows, 1):
        probability = predict(parent.gray(ROOT / row["image_path"])); flat = probability.ravel(); count = max(1, round(flat.size * .01))
        real_records.append({"record_id": row["record_id"], "source_id": row["source_id"], "dataset_class": row["dataset_class"], "image_path": row["image_path"], "mean_alpha": float(flat.mean()), "p95_alpha": float(np.quantile(flat, .95)), "top1pct_mean": float(np.partition(flat, -count)[-count:].mean()), "coverage_gt_0_1": float(np.mean(flat > .1))})
        if index % 25 == 0: print(f"real [{index}/{len(real_rows)}]", flush=True)
    clean = [row for row in real_records if row["dataset_class"] == "clean_near"]
    summary = {
        "status": "complete",
        "paired_test": {"rows": len(paired_records), **{"mean_" + key: float(np.mean([row[key] for row in paired_records if row[key] is not None])) for key in ("mae", "mse", "support_mae", "background_mean", "pearson")}},
        "real_test": {"weak_image_auc": weak_auc(real_records), "clean_mean_coverage_gt_0_1": float(np.mean([row["coverage_gt_0_1"] for row in clean])), "clean_mean_alpha": float(np.mean([row["mean_alpha"] for row in clean]))},
        "restoration": {"sources": len(restoration), **{"mean_" + key: float(np.mean([row[key] for row in restoration])) for key in ("psnr_db", "ssim", "masked_mse")}, "records": restoration},
    }
    multiseed = read_json(MULTI / "summary.json"); history = multiseed["history"]
    decision = {
        "restoration_beats_history": summary["restoration"]["mean_masked_mse"] < history["restoration"]["mean_masked_mse"],
        "test_pearson_beats_history": summary["paired_test"]["mean_pearson"] > history["test"]["macro_mean_pearson"],
        "clean_coverage_within_10pct_history": summary["real_test"]["clean_mean_coverage_gt_0_1"] <= history["real"]["classes"]["clean_near"]["mean_coverage_gt_0_1"] * 1.1,
    }
    decision["all_pass"] = all(decision.values())
    write_json(OUT / "paired_records.json", paired_records); write_csv(OUT / "real_records.csv", real_records, list(real_records[0])); write_json(OUT / "summary.json", summary); write_json(OUT / "decision.json", decision); contact_sheet(real_records, OUT / "top_clean_responses.jpg"); write_json(OUT / "audit.json", {"status": "passed", "paired": len(paired_records), "real": len(real_records), "summary_sha256": sha256(OUT / "summary.json"), "contact_sheet_sha256": sha256(OUT / "top_clean_responses.jpg")})
    print(json.dumps({"summary": summary, "decision": decision}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__": main()
