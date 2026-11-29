"""Validation-only multiplicative calibration for the selected combined model."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/training"))
from photo_revival import learned_scratch_detection as detector
import train_combined_alpha_ablation as parent


DATA = ROOT / "data/work/combined_damage_v1"
PARENT = ROOT / "artifacts/evaluations/combined_alpha_ablation_1200_20260919"
CHECKPOINT = PARENT / "alpha_combined_3to1_1200_step1200.pt"
OUT = ROOT / "artifacts/evaluations/combined_alpha_calibration_20260919"
SCALES = tuple(round(value, 2) for value in np.arange(0.5, 3.001, 0.05))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path): return json.loads(path.read_text(encoding="utf-8"))
def write_json(path: Path, value): path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def macro_mse(records: list[dict], scale: float) -> tuple[float, dict[str, float]]:
    by_domain: dict[str, list[float]] = defaultdict(list)
    for row in records:
        probability = np.clip(row["probability"] * scale, 0, 1)
        by_domain[row["source_dataset"]].append(float(np.mean((probability - row["target"]) ** 2)))
    domain_values = {domain: float(np.mean(values)) for domain, values in by_domain.items()}
    return float(np.mean(list(domain_values.values()))), domain_values


def metrics(probability: np.ndarray, target: np.ndarray) -> dict:
    return parent.alpha_metrics(probability, target)


def summarize(records: list[dict]) -> dict:
    by_domain: dict[str, list[dict]] = defaultdict(list)
    for row in records: by_domain[row["source_dataset"]].append(row["metrics"])
    result = {"domains": {}}
    for domain, values in by_domain.items():
        result["domains"][domain] = {
            "rows": len(values),
            **{"mean_" + key: float(np.mean([value[key] for value in values if value[key] is not None])) for key in ("mae", "mse", "support_mae", "background_mean", "pearson")},
        }
    for key in ("mae", "mse", "support_mae", "background_mean", "pearson"):
        result["macro_mean_" + key] = float(np.mean([value["mean_" + key] for value in result["domains"].values()]))
    return result


def real_summary(records: list[dict]) -> dict:
    result = {"classes": {}}
    for label in ("clean_near", "damaged_obvious"):
        rows = [row for row in records if row["dataset_class"] == label]
        result["classes"][label] = {
            "images": len(rows),
            "mean_alpha": float(np.mean([row["mean_alpha"] for row in rows])),
            "mean_p95_alpha": float(np.mean([row["p95_alpha"] for row in rows])),
            "mean_top1pct": float(np.mean([row["top1pct_mean"] for row in rows])),
            "mean_coverage_gt_0_1": float(np.mean([row["coverage_gt_0_1"] for row in rows])),
        }
    positives = [row["top1pct_mean"] for row in records if row["dataset_class"] == "damaged_obvious"]
    negatives = [row["top1pct_mean"] for row in records if row["dataset_class"] == "clean_near"]
    wins = sum(1 if p > n else 0.5 if p == n else 0 for p in positives for n in negatives)
    result["weak_image_auc"] = wins / (len(positives) * len(negatives))
    return result


def main() -> None:
    if OUT.exists(): raise RuntimeError(f"Preserve existing experiment: {OUT}")
    parent_summary = read_json(PARENT / "summary.json")
    if parent_summary["selected_on_validation"] != "combined_3to1_1200": raise RuntimeError("unexpected parent selection")
    dependencies = [Path(__file__), CHECKPOINT, PARENT / "protocol.json", PARENT / "summary.json", DATA / "paired_manifest.csv", DATA / "real_test_manifest.csv", Path(detector.__file__), detector.CHECKPOINT]
    protocol = {
        "experiment": OUT.name,
        "parent": str(PARENT),
        "model": "combined_3to1_1200",
        "calibration": "multiply predicted alpha by a nonnegative scalar and clip to [0,1]",
        "candidate_scales": list(SCALES),
        "selection": "lowest equal-domain macro validation MSE; paired and real test are unopened until selection.json is saved",
        "inference": read_json(PARENT / "protocol.json")["inference"],
        "motivation": "development diagnostic: combined model improved spatial correlation and background suppression but underpredicted v4 damage amplitude",
        "disclosure": "The need for calibration was identified after the parent development test; this is not a new blind benchmark.",
        "dependencies": {str(path): sha256(path) for path in dependencies},
    }
    OUT.mkdir(parents=True); write_json(OUT / "protocol.json", protocol); (OUT / "protocol.sha256").write_text(sha256(OUT / "protocol.json"), encoding="ascii")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    detector._load_model.cache_clear(); model, provenance = detector._load_model()
    if checkpoint["base_sha256"] != provenance["weights_sha256"]: raise RuntimeError("base mismatch")
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in checkpoint["trainable_state"].items(): parameters[name].copy_(value)
    device = "cuda" if torch.cuda.is_available() else "cpu"; model.to(device).float().eval().requires_grad_(False); cv2.setNumThreads(1)
    pairs = read_csv(DATA / "paired_manifest.csv")
    validation_rows = [row for row in pairs if row["split"] == "validation"]
    validation = []
    for index, row in enumerate(validation_rows, 1):
        validation.append({"record_id": row["record_id"], "source_dataset": row["source_dataset"], "probability": parent.predict_multiscale(model, parent.gray(ROOT / row["degraded_path"]), device), "target": parent.alpha(ROOT / row["alpha_path"])})
        if index % 50 == 0: print(f"validation [{index}/{len(validation_rows)}]", flush=True)
    curve = []
    for scale in SCALES:
        value, domains = macro_mse(validation, scale); curve.append({"scale": scale, "macro_mse": value, "domain_mse": domains})
    selected = min(curve, key=lambda row: (row["macro_mse"], abs(row["scale"] - 1)))
    write_json(OUT / "selection.json", {"selected_scale": selected["scale"], "criterion": protocol["selection"], "curve": curve})
    validation_records = []
    for row in validation:
        for variant, scale in (("raw", 1.0), ("calibrated", selected["scale"])):
            validation_records.append({"record_id": row["record_id"], "source_dataset": row["source_dataset"], "variant": variant, "metrics": metrics(np.clip(row["probability"] * scale, 0, 1), row["target"])})
    del validation; gc.collect()

    test_records = []
    test_rows = [row for row in pairs if row["split"] == "test"]
    for row in test_rows:
        probability = parent.predict_multiscale(model, parent.gray(ROOT / row["degraded_path"]), device); target = parent.alpha(ROOT / row["alpha_path"])
        for variant, scale in (("raw", 1.0), ("calibrated", selected["scale"])):
            test_records.append({"record_id": row["record_id"], "source_dataset": row["source_dataset"], "variant": variant, "metrics": metrics(np.clip(probability * scale, 0, 1), target)})
    real_records = []
    real_rows = read_csv(DATA / "real_test_manifest.csv")
    for index, row in enumerate(real_rows, 1):
        probability = np.clip(parent.predict_multiscale(model, parent.gray(ROOT / row["image_path"]), device) * selected["scale"], 0, 1)
        flat = probability.ravel(); count = max(1, round(flat.size * 0.01))
        real_records.append({"record_id": row["record_id"], "dataset_class": row["dataset_class"], "mean_alpha": float(flat.mean()), "p95_alpha": float(np.quantile(flat, .95)), "top1pct_mean": float(np.partition(flat, -count)[-count:].mean()), "coverage_gt_0_1": float(np.mean(flat > .1))})
        if index % 50 == 0: print(f"real [{index}/{len(real_rows)}]", flush=True)
    summary = {
        "status": "complete", "selected_scale": selected["scale"],
        "validation": {variant: summarize([row for row in validation_records if row["variant"] == variant]) for variant in ("raw", "calibrated")},
        "paired_test": {variant: summarize([row for row in test_records if row["variant"] == variant]) for variant in ("raw", "calibrated")},
        "real_test_calibrated": real_summary(real_records),
        "history_reference": {
            "paired_test": parent_summary["paired"]["test"]["history_v4_300"],
            "real_test": parent_summary["real_test"]["history_v4_300"],
        },
        "disclosure": protocol["disclosure"],
    }
    write_json(OUT / "validation_records.json", validation_records); write_json(OUT / "paired_test_records.json", test_records); write_json(OUT / "real_records.json", real_records); write_json(OUT / "summary.json", summary)
    write_json(OUT / "audit.json", {"status": "passed", "selected_scale": selected["scale"], "validation_rows": len(validation_rows), "paired_test_rows": len(test_rows), "real_test_rows": len(real_rows), "summary_sha256": sha256(OUT / "summary.json")})
    calibrated = summary["paired_test"]["calibrated"]; domain = next(iter(calibrated["domains"].values())); history = parent_summary["paired"]["test"]["history_v4_300"]
    clean = summary["real_test_calibrated"]["classes"]["clean_near"]; history_clean = parent_summary["real_test"]["history_v4_300"]["classes"]["clean_near"]
    decision = {
        "test_mse_not_worse_than_history": domain["mean_mse"] <= history["macro_mean_mse"],
        "clean_false_positive_coverage_within_10pct_of_history": clean["mean_coverage_gt_0_1"] <= history_clean["mean_coverage_gt_0_1"] * 1.1,
        "test_pearson_better_than_history": domain["mean_pearson"] > history["macro_mean_pearson"],
    }
    write_json(OUT / "decision.json", decision)
    print(json.dumps({"selected_scale": selected["scale"], "summary": summary, "decision": decision}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__": main()
