"""Validation-selected scale-consistency aggregation for the frozen alpha model."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/training"))
import hard_negative_alpha_finetune as old

OUT = ROOT / "artifacts/evaluations/combined_alpha_scale_consistency_20260919"
VARIANTS = ("mean", "geometric", "minimum", "blend25", "blend50", "agree25", "agree50", "agree100")
DOMAINS = old.DOMAINS


def views(model, gray: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    low = np.maximum(old.parent.predict_once(model, gray, 256, 512, device), old.parent.predict_once(model, 255 - gray, 256, 512, device))
    high = np.maximum(old.parent.predict_once(model, gray, 512, 1024, device), old.parent.predict_once(model, 255 - gray, 512, 1024, device))
    return low, high


def aggregate(low: np.ndarray, high: np.ndarray, name: str) -> np.ndarray:
    mean = (low + high) * .5
    minimum, maximum = np.minimum(low, high), np.maximum(low, high)
    if name == "mean": return mean
    if name == "geometric": return np.sqrt(np.maximum(low * high, 0))
    if name == "minimum": return minimum
    if name == "blend25": return mean * .75 + minimum * .25
    if name == "blend50": return mean * .5 + minimum * .5
    ratio = minimum / np.maximum(maximum, 1e-6)
    power = {"agree25": .25, "agree50": .5, "agree100": 1.0}[name]
    return mean * np.power(ratio, power)


def verify(protocol: dict) -> None:
    if old.sha256(OUT / "protocol.json") != (OUT / "protocol.sha256").read_text().strip(): raise RuntimeError("protocol changed")
    for path, digest in protocol["dependencies"].items():
        if old.sha256(Path(path)) != digest: raise RuntimeError(f"dependency changed: {path}")


def prepare() -> None:
    if OUT.exists(): raise RuntimeError(f"Preserve existing output: {OUT}")
    dependencies = [Path(__file__), old.BASE_CHECKPOINT, old.DATA / "paired_validation.csv", old.DATA / "paired_test.csv", old.DATA / "real_test_manifest.csv", old.BASE_RESULT, old.HISTORY_SUMMARY]
    protocol = {
        "experiment": OUT.name, "model": str(old.BASE_CHECKPOINT), "model_sha256": old.sha256(old.BASE_CHECKPOINT), "weights_frozen": True,
        "variants": list(VARIANTS),
        "views": "low and high scales each use max(original-polarity, inverted-polarity), identical to current detector",
        "selection": {"data": "paired validation damage plus 71 unique paired-validation clean targets", "scale": "per-variant validation least-squares estimate refined at +/-0.10 in 0.05 steps", "eligibility": "macro MSE <= mean*1.05 and macro Pearson >= mean*0.98", "criterion": "lowest clean validation coverage alpha>0.1, then MSE", "test_used": False},
        "limitations": ["Inherited combined dataset is source-disjoint but not texture-disjoint", "Real-photo labels are weak image labels", "Two-scale inference cost is unchanged from current model"],
        "dependencies": {str(path): old.sha256(path) for path in dependencies},
    }
    OUT.mkdir(parents=True); (OUT / "validation_views").mkdir(); shutil.copyfile(__file__, OUT / "experiment_script_snapshot.py")
    old.write_json(OUT / "protocol.json", protocol); (OUT / "protocol.sha256").write_text(old.sha256(OUT / "protocol.json"), encoding="ascii")
    old.write_json(OUT / "status.json", {"status": "prepared"}); print(json.dumps(protocol["selection"], indent=2), flush=True)


def select() -> None:
    protocol = old.read_json(OUT / "protocol.json"); verify(protocol)
    if old.read_json(OUT / "status.json")["status"] != "prepared": raise RuntimeError("requires prepared")
    model, _ = old.load_model_state(old.BASE_CHECKPOINT); model.to("cuda").float().eval().requires_grad_(False)
    validation = old.read_csv(old.DATA / "paired_validation.csv"); clean_rows = old.unique_sources(validation)
    started = time.perf_counter()
    for index, row in enumerate(validation, 1):
        low, high = views(model, old.parent.gray(ROOT / row["degraded_path"]), "cuda")
        np.savez_compressed(OUT / "validation_views" / f"damaged_{index:04d}.npz", low=low.astype(np.float16), high=high.astype(np.float16))
        if index % 75 == 0: print(f"damaged validation [{index}/{len(validation)}]", flush=True)
    for index, row in enumerate(clean_rows, 1):
        low, high = views(model, old.parent.gray(ROOT / row["clean_path"]), "cuda")
        np.savez_compressed(OUT / "validation_views" / f"clean_{index:04d}.npz", low=low.astype(np.float16), high=high.astype(np.float16))
    del model; torch.cuda.empty_cache()

    stats = {name: {domain: [0.0, 0.0, 0] for domain in DOMAINS} for name in VARIANTS}
    for index, row in enumerate(validation, 1):
        with np.load(OUT / "validation_views" / f"damaged_{index:04d}.npz") as z: low, high = z["low"].astype(np.float32), z["high"].astype(np.float32)
        target = old.parent.alpha(ROOT / row["alpha_path"]); domain = row["source_dataset"]
        for name in VARIANTS:
            p = aggregate(low, high, name); cell = stats[name][domain]
            cell[0] += float(np.sum(p * target, dtype=np.float64)); cell[1] += float(np.sum(p * p, dtype=np.float64)); cell[2] += p.size
    estimates = {}
    for name in VARIANTS:
        numerator = np.mean([stats[name][domain][0] / stats[name][domain][2] for domain in DOMAINS])
        denominator = np.mean([stats[name][domain][1] / stats[name][domain][2] for domain in DOMAINS])
        estimates[name] = float(np.clip(numerator / max(denominator, 1e-12), .5, 3.0))

    candidates = {}
    for name in VARIANTS:
        center = estimates[name]
        scale_grid = sorted(set(round(float(np.clip(center + delta, .5, 3.0)), 4) for delta in (-.1, -.05, 0, .05, .1)))
        curves = []
        for scale in scale_grid:
            domain_values = {domain: [] for domain in DOMAINS}
            for index, row in enumerate(validation, 1):
                with np.load(OUT / "validation_views" / f"damaged_{index:04d}.npz") as z: p = aggregate(z["low"].astype(np.float32), z["high"].astype(np.float32), name)
                target = old.parent.alpha(ROOT / row["alpha_path"]); domain_values[row["source_dataset"]].append(float(np.mean((np.clip(p * scale, 0, 1) - target) ** 2)))
            curves.append({"scale": scale, "macro_mse": float(np.mean([np.mean(domain_values[d]) for d in DOMAINS]))})
        chosen = min(curves, key=lambda item: (item["macro_mse"], item["scale"])); scale = chosen["scale"]
        metrics = []
        for index, row in enumerate(validation, 1):
            with np.load(OUT / "validation_views" / f"damaged_{index:04d}.npz") as z: p = aggregate(z["low"].astype(np.float32), z["high"].astype(np.float32), name)
            metrics.append({"source_dataset": row["source_dataset"], **old.parent.alpha_metrics(np.clip(p * scale, 0, 1), old.parent.alpha(ROOT / row["alpha_path"]))})
        clean_outputs = []
        for index, _ in enumerate(clean_rows, 1):
            with np.load(OUT / "validation_views" / f"clean_{index:04d}.npz") as z: p = aggregate(z["low"].astype(np.float32), z["high"].astype(np.float32), name)
            clean_outputs.append(np.clip(p * scale, 0, 1))
        summary = old.paired_summary(metrics); summary.update(scale=scale, estimated_scale=center, curve=curves, clean_validation={"sources": len(clean_outputs), "mean_coverage_gt_0_1": float(np.mean([np.mean(p > .1) for p in clean_outputs])), "mean_alpha": float(np.mean([p.mean() for p in clean_outputs]))})
        candidates[name] = summary
    base = candidates["mean"]
    for value in candidates.values(): value["eligible"] = value["macro_mean_mse"] <= base["macro_mean_mse"] * 1.05 and value["macro_mean_pearson"] >= base["macro_mean_pearson"] * .98
    eligible = [name for name, value in candidates.items() if value["eligible"]]
    selected = min(eligible, key=lambda name: (candidates[name]["clean_validation"]["mean_coverage_gt_0_1"], candidates[name]["macro_mean_mse"], VARIANTS.index(name)))
    selection = {"selected": selected, "scale": candidates[selected]["scale"], "criterion": protocol["selection"], "candidates": candidates, "test_used": False, "runtime_seconds": time.perf_counter() - started}
    old.write_json(OUT / "selection.json", selection); old.write_json(OUT / "status.json", {"status": "selected"})
    print(json.dumps({name: {"scale": value["scale"], "mse": value["macro_mean_mse"], "pearson": value["macro_mean_pearson"], "clean_coverage": value["clean_validation"]["mean_coverage_gt_0_1"], "eligible": value["eligible"]} for name, value in candidates.items()}, indent=2), flush=True)
    print(f"selected={selected} scale={selection['scale']}", flush=True)


def evaluate() -> None:
    protocol = old.read_json(OUT / "protocol.json"); verify(protocol); selection = old.read_json(OUT / "selection.json")
    name, scale = selection["selected"], float(selection["scale"])
    model, _ = old.load_model_state(old.BASE_CHECKPOINT); model.to("cuda").float().eval().requires_grad_(False)
    test_records, restoration = [], []; (OUT / "restorations").mkdir()
    for row in old.read_csv(old.DATA / "paired_test.csv"):
        gray = old.parent.gray(ROOT / row["degraded_path"]); low, high = views(model, gray, "cuda"); probability = np.clip(aggregate(low, high, name) * scale, 0, 1)
        target = old.parent.alpha(ROOT / row["alpha_path"]); test_records.append({"record_id": row["record_id"], **old.parent.alpha_metrics(probability, target)})
        if row["level"] == "medium":
            sample = row["original_sample_id"]; clean = np.asarray(Image.open(ROOT / row["clean_path"]).convert("RGB"), np.uint8); degraded = np.asarray(Image.open(ROOT / row["degraded_path"]).convert("RGB"), np.float32); generated = np.asarray(Image.open(old.RESTORE / f"{sample}_s40_hard.png").convert("RGB"), np.float32); mask = old.parent.gray(ROOT / row["mask_path"]) >= 128
            output = np.clip(generated * probability[..., None] + degraded * (1 - probability[..., None]), 0, 255).round().astype(np.uint8); output_path = OUT / "restorations" / f"{sample}.png"; Image.fromarray(output).save(output_path)
            restoration.append({"sample_id": sample, **old.restoration_metrics(clean, output, mask), "output_path": str(output_path)})
    real_records = []; real_rows = old.read_csv(old.DATA / "real_test_manifest.csv")
    for index, row in enumerate(real_rows, 1):
        gray = old.parent.gray(ROOT / row["image_path"]); low, high = views(model, gray, "cuda"); probability = np.clip(aggregate(low, high, name) * scale, 0, 1); flat = probability.ravel(); count = max(1, round(flat.size * .01))
        real_records.append({"record_id": row["record_id"], "dataset_class": row["dataset_class"], "mean_alpha": float(flat.mean()), "top1pct_mean": float(np.partition(flat, -count)[-count:].mean()), "coverage_gt_0_1": float(np.mean(flat > .1))})
        if index % 50 == 0: print(f"real [{index}/{len(real_rows)}]", flush=True)
    clean_real = [row for row in real_records if row["dataset_class"] == "clean_near"]
    test = {"rows": len(test_records), **{"mean_" + key: float(np.mean([row[key] for row in test_records if row[key] is not None])) for key in ("mae", "mse", "support_mae", "background_mean", "pearson")}}
    real = {"weak_image_auc": old.weak_auc(real_records), "clean_mean_coverage_gt_0_1": float(np.mean([row["coverage_gt_0_1"] for row in clean_real])), "clean_mean_alpha": float(np.mean([row["mean_alpha"] for row in clean_real]))}
    restore = {"sources": len(restoration), **{"mean_" + key: float(np.mean([row[key] for row in restoration])) for key in ("psnr_db", "ssim", "masked_mse")}, "records": restoration}
    histories = old.read_json(old.HISTORY_SUMMARY); history = histories["history"]; seed2 = old.read_json(old.BASE_RESULT)
    decision = {"real_clean_reduction_at_least_25pct_vs_seed2": real["clean_mean_coverage_gt_0_1"] <= seed2["real_test"]["clean_mean_coverage_gt_0_1"] * .75, "real_clean_within_10pct_history": real["clean_mean_coverage_gt_0_1"] <= history["real"]["classes"]["clean_near"]["mean_coverage_gt_0_1"] * 1.1, "test_pearson_beats_history": test["mean_pearson"] > history["test"]["macro_mean_pearson"], "restoration_beats_history": restore["mean_masked_mse"] < history["restoration"]["mean_masked_mse"]}; decision["all_pass"] = all(decision.values())
    summary = {"status": "complete", "selected": name, "scale": scale, "paired_test": test, "real_test": real, "restoration": restore, "decision": decision, "references": {"seed2": seed2, "history": history}}
    old.write_json(OUT / "test_records.json", test_records); old.write_json(OUT / "real_records.json", real_records); old.write_json(OUT / "summary.json", summary); old.write_json(OUT / "audit.json", {"status": "passed", "selected_before_test": True, "summary_sha256": old.sha256(OUT / "summary.json")}); old.write_json(OUT / "status.json", {"status": "complete", "success": decision["all_pass"]})
    print(json.dumps({"selected": name, "scale": scale, "test": test, "real": real, "restoration": restore, "decision": decision}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("action", choices=("prepare", "select", "evaluate")); {"prepare": prepare, "select": select, "evaluate": evaluate}[parser.parse_args().action]()
