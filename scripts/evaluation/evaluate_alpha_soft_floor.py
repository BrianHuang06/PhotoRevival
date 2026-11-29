"""Validation-selected nonlinear calibration for the frozen combined alpha model.

The detector weights stay unchanged.  A soft floor removes weak alpha responses:
q = clip((clip(raw * scale, 0, 1) - floor) / (1 - floor), 0, 1).
The existing seed-2 validation scale stays fixed so this experiment isolates the
effect of the floor.  The floor is selected on paired validation damage plus
source-unique paired-validation clean targets.  Test and real-photo rows remain
unseen until selection is frozen.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/training"))
import hard_negative_alpha_finetune as old

OUT = ROOT / "artifacts/evaluations/combined_alpha_soft_floor_20260919"
FLOORS = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12)


def transform(raw: np.ndarray, scale: float, floor: float) -> np.ndarray:
    calibrated = np.clip(raw * scale, 0.0, 1.0)
    if floor <= 0:
        return calibrated
    return np.clip((calibrated - floor) / (1.0 - floor), 0.0, 1.0)


def summarize(records: list[dict]) -> dict:
    return {
        "rows": len(records),
        **{
            "mean_" + key: float(np.mean([row[key] for row in records if row[key] is not None]))
            for key in ("mae", "mse", "support_mae", "background_mean", "pearson")
        },
    }


def main() -> None:
    if OUT.exists():
        raise RuntimeError(f"Preserve existing output: {OUT}")
    OUT.mkdir(parents=True)
    base_selection = old.read_json(old.BASE_SELECTION)
    fixed_scale = float(base_selection["selected_scale"])
    protocol = {
        "experiment": OUT.name,
        "model": str(old.BASE_CHECKPOINT),
        "model_sha256": old.sha256(old.BASE_CHECKPOINT),
        "weights_frozen": True,
        "transform": "clip((clip(raw*scale,0,1)-floor)/(1-floor),0,1)",
        "floors": list(FLOORS),
        "fixed_scale": fixed_scale,
        "selection": {
            "data": "paired validation damage plus unique paired-validation clean targets",
            "calibration": "reuse the frozen seed-2 validation scale; isolate floor only",
            "eligibility": "macro MSE <= floor0*1.05 and macro Pearson >= floor0*0.98",
            "criterion": "lowest clean validation coverage above alpha 0.1; then lower MSE and lower floor",
            "test_used": False,
        },
        "dependencies": {
            str(path): old.sha256(path)
            for path in (
                Path(__file__), old.DATA / "paired_validation.csv", old.DATA / "paired_test.csv",
                old.DATA / "real_test_manifest.csv", old.BASE_CHECKPOINT, old.BASE_RESULT,
                old.HISTORY_SUMMARY,
            )
        },
    }
    old.write_json(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(old.sha256(OUT / "protocol.json"), encoding="ascii")

    started = time.perf_counter()
    model, _ = old.load_model_state(old.BASE_CHECKPOINT)
    device = "cuda"
    model.to(device).float().eval().requires_grad_(False)

    validation = old.read_csv(old.DATA / "paired_validation.csv")
    clean_validation = old.unique_sources(validation)
    cache_dir = OUT / "validation_cache"
    cache_dir.mkdir()
    damaged_cache = []
    for index, row in enumerate(validation, 1):
        raw = old.parent.predict_multiscale(model, old.parent.gray(ROOT / row["degraded_path"]), device)
        target = old.parent.alpha(ROOT / row["alpha_path"])
        cache_file = cache_dir / f"damaged_{index:04d}.npz"
        np.savez_compressed(cache_file, raw=raw, target=target)
        damaged_cache.append((row, raw, target))
        if index % 75 == 0:
            print(f"damaged validation [{index}/{len(validation)}]", flush=True)
    clean_cache = []
    for index, row in enumerate(clean_validation, 1):
        raw = old.parent.predict_multiscale(model, old.parent.gray(ROOT / row["clean_path"]), device)
        np.savez_compressed(cache_dir / f"clean_{index:04d}.npz", raw=raw)
        clean_cache.append((row, raw))

    candidates = {}
    for floor in FLOORS:
        metrics = []
        for row, raw, target in damaged_cache:
            metrics.append({"source_dataset": row["source_dataset"], **old.parent.alpha_metrics(transform(raw, fixed_scale, floor), target)})
        summary = old.paired_summary(metrics)
        clean_scores = [transform(raw, fixed_scale, floor) for _, raw in clean_cache]
        summary.update(
            floor=floor,
            scale=fixed_scale,
            clean_validation={
                "sources": len(clean_scores),
                "mean_coverage_gt_0_1": float(np.mean([np.mean(p > 0.1) for p in clean_scores])),
                "mean_alpha": float(np.mean([p.mean() for p in clean_scores])),
            },
        )
        candidates[str(floor)] = summary

    base = candidates["0.0"]
    for candidate in candidates.values():
        candidate["eligible"] = (
            candidate["macro_mean_mse"] <= base["macro_mean_mse"] * 1.05
            and candidate["macro_mean_pearson"] >= base["macro_mean_pearson"] * 0.98
        )
    eligible = [value for value in candidates.values() if value["eligible"]]
    selected = min(
        eligible,
        key=lambda value: (
            value["clean_validation"]["mean_coverage_gt_0_1"],
            value["macro_mean_mse"],
            value["floor"],
        ),
    )
    selection = {
        "selected_floor": selected["floor"],
        "selected_scale": selected["scale"],
        "criterion": protocol["selection"],
        "candidates": candidates,
        "test_used": False,
    }
    old.write_json(OUT / "selection.json", selection)
    old.write_json(OUT / "status.json", {"status": "selected"})
    print(json.dumps({str(k): {"scale": v["scale"], "mse": v["macro_mean_mse"], "pearson": v["macro_mean_pearson"], "clean_coverage": v["clean_validation"]["mean_coverage_gt_0_1"], "eligible": v["eligible"]} for k, v in candidates.items()}, indent=2), flush=True)
    print(f"selected floor={selected['floor']} scale={selected['scale']}", flush=True)

    floor, scale = selected["floor"], fixed_scale
    test_records, restoration = [], []
    (OUT / "restorations").mkdir()
    for row in old.read_csv(old.DATA / "paired_test.csv"):
        raw = old.parent.predict_multiscale(model, old.parent.gray(ROOT / row["degraded_path"]), device)
        probability = transform(raw, scale, floor)
        target = old.parent.alpha(ROOT / row["alpha_path"])
        test_records.append({"record_id": row["record_id"], **old.parent.alpha_metrics(probability, target)})
        if row["level"] == "medium":
            sample = row["original_sample_id"]
            clean = np.asarray(Image.open(ROOT / row["clean_path"]).convert("RGB"), np.uint8)
            degraded = np.asarray(Image.open(ROOT / row["degraded_path"]).convert("RGB"), np.float32)
            generated = np.asarray(Image.open(old.RESTORE / f"{sample}_s40_hard.png").convert("RGB"), np.float32)
            mask = old.parent.gray(ROOT / row["mask_path"]) >= 128
            output = np.clip(generated * probability[..., None] + degraded * (1 - probability[..., None]), 0, 255).round().astype(np.uint8)
            output_path = OUT / "restorations" / f"{sample}.png"
            Image.fromarray(output).save(output_path)
            restoration.append({"sample_id": sample, **old.restoration_metrics(clean, output, mask), "output_path": str(output_path)})

    real_records = []
    real_rows = old.read_csv(old.DATA / "real_test_manifest.csv")
    for index, row in enumerate(real_rows, 1):
        raw = old.parent.predict_multiscale(model, old.parent.gray(ROOT / row["image_path"]), device)
        probability = transform(raw, scale, floor)
        flat = probability.ravel()
        count = max(1, round(flat.size * 0.01))
        real_records.append({
            "record_id": row["record_id"], "dataset_class": row["dataset_class"],
            "mean_alpha": float(flat.mean()),
            "top1pct_mean": float(np.partition(flat, -count)[-count:].mean()),
            "coverage_gt_0_1": float(np.mean(flat > 0.1)),
        })
        if index % 50 == 0:
            print(f"real [{index}/{len(real_rows)}]", flush=True)

    clean_real = [row for row in real_records if row["dataset_class"] == "clean_near"]
    test = summarize(test_records)
    real = {
        "weak_image_auc": old.weak_auc(real_records),
        "clean_mean_coverage_gt_0_1": float(np.mean([row["coverage_gt_0_1"] for row in clean_real])),
        "clean_mean_alpha": float(np.mean([row["mean_alpha"] for row in clean_real])),
    }
    restore = {
        "sources": len(restoration),
        **{"mean_" + key: float(np.mean([row[key] for row in restoration])) for key in ("psnr_db", "ssim", "masked_mse")},
        "records": restoration,
    }
    histories = old.read_json(old.HISTORY_SUMMARY)
    history = histories["history"]
    seed2 = old.read_json(old.BASE_RESULT)
    decision = {
        "real_clean_reduction_at_least_25pct_vs_seed2": real["clean_mean_coverage_gt_0_1"] <= seed2["real_test"]["clean_mean_coverage_gt_0_1"] * 0.75,
        "real_clean_within_10pct_history": real["clean_mean_coverage_gt_0_1"] <= history["real"]["classes"]["clean_near"]["mean_coverage_gt_0_1"] * 1.1,
        "test_pearson_beats_history": test["mean_pearson"] > history["test"]["macro_mean_pearson"],
        "restoration_beats_history": restore["mean_masked_mse"] < history["restoration"]["mean_masked_mse"],
    }
    decision["all_pass"] = all(decision.values())
    summary = {
        "status": "complete", "selected_floor": floor, "selected_scale": scale,
        "paired_test": test, "real_test": real, "restoration": restore,
        "decision": decision, "references": {"seed2": seed2, "history": history},
        "runtime_seconds": time.perf_counter() - started, "downloads": 0,
    }
    old.write_json(OUT / "test_records.json", test_records)
    old.write_json(OUT / "real_records.json", real_records)
    old.write_json(OUT / "summary.json", summary)
    old.write_json(OUT / "audit.json", {"status": "passed", "selected_before_test": True, "summary_sha256": old.sha256(OUT / "summary.json")})
    old.write_json(OUT / "status.json", {"status": "complete", "success": decision["all_pass"]})
    print(json.dumps({"selected_floor": floor, "selected_scale": scale, "test": test, "real": real, "restoration": restore, "decision": decision}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
