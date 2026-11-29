"""Frozen alpha detector plus a source-disjoint candidate-region rejection gate."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/training"))
sys.path.insert(0, str(ROOT / "scripts/evaluation"))
import hard_negative_alpha_finetune as old
import scratch_candidate_verifier as region

OUT = ROOT / "artifacts/evaluations/combined_alpha_candidate_gate_20260919"
SOFT = ROOT / "artifacts/evaluations/combined_alpha_soft_floor_20260919"
SCALE = 1.35
CANDIDATE_THRESHOLD = 0.03
GATES = (0.0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
DOMAINS = ("markedimages_texture_v3_512", "clean_texture_scratch_v4_unfiltered_random")
SEED = 2026091905


def rank(value: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{SEED}:{value}".encode()).digest()[:8], "little")


def choose_rows(rows: list[dict]) -> list[dict]:
    by_domain: dict[str, dict[str, list[dict]]] = {name: defaultdict(list) for name in DOMAINS}
    for row in rows:
        by_domain[row["source_dataset"]][row["source_id"]].append(row)
    selected = []
    for domain, count in zip(DOMAINS, (128, 32)):
        sources = sorted(by_domain[domain], key=rank)[:count]
        if len(sources) != count:
            raise RuntimeError(f"not enough {domain} sources")
        for source in sources:
            group = by_domain[domain][source]
            selected.append(next((row for row in group if row["level"] == "medium"), min(group, key=lambda row: rank(row["record_id"]))))
    return selected


def verify(protocol: dict) -> None:
    if old.sha256(OUT / "protocol.json") != (OUT / "protocol.sha256").read_text().strip():
        raise RuntimeError("protocol changed")
    for path, digest in protocol["dependencies"].items():
        if old.sha256(Path(path)) != digest:
            raise RuntimeError(f"dependency changed: {path}")


def prepare() -> None:
    if OUT.exists():
        raise RuntimeError(f"Preserve existing output: {OUT}")
    train = old.read_csv(old.DATA / "paired_train.csv")
    validation = old.read_csv(old.DATA / "paired_validation.csv")
    test = old.read_csv(old.DATA / "paired_test.csv")
    selected = choose_rows(train)
    train_sources = {row["source_id"] for row in selected}
    val_sources = {row["source_id"] for row in validation}
    test_sources = {row["source_id"] for row in test}
    if train_sources & val_sources or train_sources & test_sources or val_sources & test_sources:
        raise RuntimeError("source leakage")
    cache_files = sorted((SOFT / "validation_cache").glob("*.npz"))
    if len(cache_files) != 284:
        raise RuntimeError("expected 284 frozen validation caches")
    soft_protocol = old.read_json(SOFT / "protocol.json")
    if soft_protocol["model_sha256"] != old.sha256(old.BASE_CHECKPOINT):
        raise RuntimeError("validation cache model mismatch")
    dependencies = [
        Path(__file__), Path(region.__file__), old.BASE_CHECKPOINT,
        old.DATA / "paired_train.csv", old.DATA / "paired_validation.csv",
        old.DATA / "paired_test.csv", old.DATA / "real_test_manifest.csv",
        SOFT / "protocol.json", SOFT / "audit.json",
    ] + cache_files
    protocol = {
        "experiment": OUT.name,
        "seed": SEED,
        "model": str(old.BASE_CHECKPOINT),
        "model_sha256": old.sha256(old.BASE_CHECKPOINT),
        "detector_frozen": True,
        "scale": SCALE,
        "candidate_threshold": CANDIDATE_THRESHOLD,
        "training_rows": selected,
        "training": {
            "sources": len(selected), "images": len(selected) * 2,
            "domains": {domain: sum(row["source_dataset"] == domain for row in selected) for domain in DOMAINS},
            "damaged_positive": "exact saved compositing alpha; region receives alpha-mass positive weight",
            "damaged_negative": "candidate pixels outside alpha support",
            "clean_negative": "the paired clean target of the same training source",
            "classifier": "HistGradientBoostingClassifier, image-normalized weights, positive weight x2",
        },
        "features": "Frozen 35-feature region extractor: grayscale, gradients, coherence, local contrast/std, alpha confidence/density and geometry; no filename/reference/truth feature",
        "selection": {
            "data": "paired validation damage plus 71 unique paired-validation clean targets",
            "gates": list(GATES),
            "eligibility": "macro MSE <= all-keep*1.05 and macro Pearson >= all-keep*0.98",
            "criterion": "lowest clean validation coverage alpha>0.1; then lower macro MSE and lower gate",
            "test_used": False,
        },
        "limitations": [
            "Gate can only remove detector candidates and cannot recover misses",
            "A grid-split component receives one keep/reject decision",
            "Texture files are not guaranteed disjoint by the inherited combined dataset",
            "Real-photo class labels are image-level weak labels",
        ],
        "dependencies": {str(path): old.sha256(path) for path in dependencies},
    }
    OUT.mkdir(parents=True)
    (OUT / "train_features").mkdir()
    shutil.copyfile(__file__, OUT / "experiment_script_snapshot.py")
    old.write_json(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(old.sha256(OUT / "protocol.json"), encoding="ascii")
    old.write_json(OUT / "status.json", {"status": "prepared"})
    print(json.dumps({"sources": len(selected), "domains": protocol["training"]["domains"]}, indent=2), flush=True)


def extract_features(gray: np.ndarray, raw: np.ndarray):
    probability = np.clip(raw * SCALE, 0, 1)
    candidate = probability >= CANDIDATE_THRESHOLD
    x, labels, names = region.features(gray, probability, probability, candidate)
    return probability, x, labels, names


def region_mass(labels: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = int(labels.max()) + 1
    positive = np.bincount(labels.ravel(), weights=target.ravel(), minlength=n)[1:].astype(np.float64)
    candidate = labels > 0
    negative_map = np.zeros_like(target, np.float32)
    negative_map[candidate] = 1.0 - target[candidate]
    negative = np.bincount(labels.ravel(), weights=negative_map.ravel(), minlength=n)[1:].astype(np.float64)
    return positive, negative


def extract_train() -> None:
    protocol = old.read_json(OUT / "protocol.json"); verify(protocol)
    if old.read_json(OUT / "status.json")["status"] != "prepared":
        raise RuntimeError("requires prepared status")
    model, _ = old.load_model_state(old.BASE_CHECKPOINT)
    model.to("cuda").float().eval().requires_grad_(False)
    records, feature_names = [], None
    started = time.perf_counter()
    for index, row in enumerate(protocol["training_rows"], 1):
        for kind, path_key in (("damaged", "degraded_path"), ("clean", "clean_path")):
            gray = old.parent.gray(ROOT / row[path_key])
            raw = old.parent.predict_multiscale(model, gray, "cuda")
            probability, x, labels, names = extract_features(gray, raw)
            target = old.parent.alpha(ROOT / row["alpha_path"]) if kind == "damaged" else np.zeros_like(gray, np.float32)
            positive, negative = region_mass(labels, target)
            file = OUT / "train_features" / f"{index:04d}_{kind}.npz"
            np.savez_compressed(file, x=x, positive=positive, negative=negative)
            records.append({
                "record_id": row["record_id"], "source_id": row["source_id"], "source_dataset": row["source_dataset"],
                "kind": kind, "file": str(file), "sha256": old.sha256(file), "regions": len(x),
                "candidate_coverage": float(np.mean(probability >= CANDIDATE_THRESHOLD)),
            })
            feature_names = names
        if index % 20 == 0:
            old.write_json(OUT / "feature_records.json", records)
            print(f"training sources [{index}/{len(protocol['training_rows'])}]", flush=True)
    old.write_json(OUT / "feature_records.json", records)
    old.write_json(OUT / "feature_names.json", feature_names)
    old.write_json(OUT / "feature_runtime.json", {"seconds": time.perf_counter() - started, "images": len(records), "regions": sum(r["regions"] for r in records), "downloads": 0})
    old.write_json(OUT / "status.json", {"status": "features_complete"})
    print(json.dumps({"images": len(records), "regions": sum(r["regions"] for r in records), "seconds": time.perf_counter() - started}, indent=2), flush=True)


def train() -> None:
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    protocol = old.read_json(OUT / "protocol.json"); verify(protocol)
    if old.read_json(OUT / "status.json")["status"] != "features_complete":
        raise RuntimeError("requires extracted features")
    xs, ys, ws = [], [], []
    records = old.read_json(OUT / "feature_records.json")
    for record in records:
        if old.sha256(Path(record["file"])) != record["sha256"]:
            raise RuntimeError("feature file changed")
        with np.load(record["file"]) as z:
            x, positive, negative = z["x"], z["positive"], z["negative"]
        norm = max(float((positive + negative).sum()), 1.0)
        for label, weights, multiplier in ((1, positive, 2.0), (0, negative, 1.0)):
            valid = weights > 0
            if valid.any():
                xs.append(x[valid]); ys.append(np.full(valid.sum(), label, np.int64)); ws.append(weights[valid] / norm * multiplier)
    x, y, weights = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
    config = dict(max_iter=160, max_leaf_nodes=15, learning_rate=.05, min_samples_leaf=40, l2_regularization=1.5, max_bins=128, early_stopping=False, random_state=SEED)
    model = HistGradientBoostingClassifier(**config)
    started = time.perf_counter(); model.fit(x, y, sample_weight=weights)
    model_path = OUT / "candidate_gate.joblib"; joblib.dump(model, model_path, compress=3)
    old.write_json(OUT / "training_runtime.json", {"seconds": time.perf_counter() - started, "rows": len(y), "features": x.shape[1], "model_path": str(model_path), "model_sha256": old.sha256(model_path), "gpu_used": False})
    old.write_json(OUT / "status.json", {"status": "trained"})
    print(json.dumps({"rows": len(y), "features": x.shape[1], "seconds": time.perf_counter() - started}, indent=2), flush=True)


def apply_gate(probability: np.ndarray, labels: np.ndarray, scores: np.ndarray, gate: float) -> np.ndarray:
    output = probability.copy()
    if len(scores):
        keep = np.r_[True, scores >= gate]
        output[(labels > 0) & ~keep[labels]] = 0.0
    return output


def paired_summary(records: list[dict]) -> dict:
    return old.paired_summary(records)


def select() -> None:
    import joblib
    protocol = old.read_json(OUT / "protocol.json"); verify(protocol)
    runtime = old.read_json(OUT / "training_runtime.json")
    if old.sha256(Path(runtime["model_path"])) != runtime["model_sha256"]:
        raise RuntimeError("classifier changed")
    model = joblib.load(runtime["model_path"])
    validation = old.read_csv(old.DATA / "paired_validation.csv")
    clean_rows = old.unique_sources(validation)
    damaged = []
    for index, row in enumerate(validation, 1):
        with np.load(SOFT / "validation_cache" / f"damaged_{index:04d}.npz") as z:
            raw, target = z["raw"].copy(), z["target"].copy()
        probability, x, labels, _ = extract_features(old.parent.gray(ROOT / row["degraded_path"]), raw)
        scores = model.predict_proba(x)[:, 1] if len(x) else np.zeros(0, np.float32)
        damaged.append((row, probability, target, labels, scores))
    clean = []
    for index, row in enumerate(clean_rows, 1):
        with np.load(SOFT / "validation_cache" / f"clean_{index:04d}.npz") as z:
            raw = z["raw"].copy()
        probability, x, labels, _ = extract_features(old.parent.gray(ROOT / row["clean_path"]), raw)
        scores = model.predict_proba(x)[:, 1] if len(x) else np.zeros(0, np.float32)
        clean.append((row, probability, labels, scores))
    candidates = {}
    for gate in GATES:
        metrics = []
        for row, probability, target, labels, scores in damaged:
            metrics.append({"source_dataset": row["source_dataset"], **old.parent.alpha_metrics(apply_gate(probability, labels, scores, gate), target)})
        summary = paired_summary(metrics)
        clean_outputs = [apply_gate(probability, labels, scores, gate) for _, probability, labels, scores in clean]
        summary.update(gate=gate, clean_validation={"sources": len(clean_outputs), "mean_coverage_gt_0_1": float(np.mean([np.mean(p > .1) for p in clean_outputs])), "mean_alpha": float(np.mean([p.mean() for p in clean_outputs]))})
        candidates[str(gate)] = summary
    base = candidates["0.0"]
    for value in candidates.values():
        value["eligible"] = value["macro_mean_mse"] <= base["macro_mean_mse"] * 1.05 and value["macro_mean_pearson"] >= base["macro_mean_pearson"] * .98
    eligible = [value for value in candidates.values() if value["eligible"]]
    selected = min(eligible, key=lambda value: (value["clean_validation"]["mean_coverage_gt_0_1"], value["macro_mean_mse"], value["gate"]))
    selection = {"selected_gate": selected["gate"], "criterion": protocol["selection"], "candidates": candidates, "test_used": False}
    old.write_json(OUT / "selection.json", selection)
    old.write_json(OUT / "status.json", {"status": "selected"})
    print(json.dumps({key: {"mse": value["macro_mean_mse"], "pearson": value["macro_mean_pearson"], "clean_coverage": value["clean_validation"]["mean_coverage_gt_0_1"], "eligible": value["eligible"]} for key, value in candidates.items()}, indent=2), flush=True)
    print(f"selected gate={selected['gate']}", flush=True)


def make_review(records: list[dict], path: Path) -> None:
    rows = sorted((row for row in records if row["dataset_class"] == "clean_near"), key=lambda row: row["baseline_coverage"], reverse=True)[:12]
    tile_w, tile_h = 280, 240
    sheet = Image.new("RGB", (tile_w * 4, tile_h * 3), "white")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        image = Image.open(row["image_path"]).convert("RGB"); image.thumbnail((tile_w - 12, tile_h - 35))
        x, y = (i % 4) * tile_w, (i // 4) * tile_h
        sheet.paste(image, (x + (tile_w - image.width) // 2, y + 25))
        draw.text((x + 4, y + 4), f"{row['record_id']} {row['baseline_coverage']:.3f}->{row['coverage_gt_0_1']:.3f}", fill="black")
    sheet.save(path, quality=92)


def evaluate() -> None:
    import joblib
    protocol = old.read_json(OUT / "protocol.json"); verify(protocol)
    selection = old.read_json(OUT / "selection.json"); gate = float(selection["selected_gate"])
    runtime = old.read_json(OUT / "training_runtime.json")
    model_gate = joblib.load(runtime["model_path"])
    model, _ = old.load_model_state(old.BASE_CHECKPOINT); model.to("cuda").float().eval().requires_grad_(False)
    test_records, restoration = [], []
    (OUT / "restorations").mkdir()
    for row in old.read_csv(old.DATA / "paired_test.csv"):
        gray = old.parent.gray(ROOT / row["degraded_path"])
        raw = old.parent.predict_multiscale(model, gray, "cuda")
        probability, x, labels, _ = extract_features(gray, raw)
        scores = model_gate.predict_proba(x)[:, 1] if len(x) else np.zeros(0)
        output_probability = apply_gate(probability, labels, scores, gate)
        target = old.parent.alpha(ROOT / row["alpha_path"])
        test_records.append({"record_id": row["record_id"], **old.parent.alpha_metrics(output_probability, target)})
        if row["level"] == "medium":
            sample = row["original_sample_id"]
            clean = np.asarray(Image.open(ROOT / row["clean_path"]).convert("RGB"), np.uint8)
            degraded = np.asarray(Image.open(ROOT / row["degraded_path"]).convert("RGB"), np.float32)
            generated = np.asarray(Image.open(old.RESTORE / f"{sample}_s40_hard.png").convert("RGB"), np.float32)
            mask = old.parent.gray(ROOT / row["mask_path"]) >= 128
            restored = np.clip(generated * output_probability[..., None] + degraded * (1 - output_probability[..., None]), 0, 255).round().astype(np.uint8)
            output_path = OUT / "restorations" / f"{sample}.png"; Image.fromarray(restored).save(output_path)
            restoration.append({"sample_id": sample, **old.restoration_metrics(clean, restored, mask), "output_path": str(output_path)})
    real_records = []
    real_rows = old.read_csv(old.DATA / "real_test_manifest.csv")
    for index, row in enumerate(real_rows, 1):
        gray = old.parent.gray(ROOT / row["image_path"])
        raw = old.parent.predict_multiscale(model, gray, "cuda")
        probability, x, labels, _ = extract_features(gray, raw)
        scores = model_gate.predict_proba(x)[:, 1] if len(x) else np.zeros(0)
        output_probability = apply_gate(probability, labels, scores, gate)
        flat = output_probability.ravel(); count = max(1, round(flat.size * .01))
        real_records.append({
            "record_id": row["record_id"], "dataset_class": row["dataset_class"], "image_path": str(ROOT / row["image_path"]),
            "mean_alpha": float(flat.mean()), "top1pct_mean": float(np.partition(flat, -count)[-count:].mean()),
            "coverage_gt_0_1": float(np.mean(flat > .1)), "baseline_coverage": float(np.mean(probability > .1)),
        })
        if index % 50 == 0: print(f"real [{index}/{len(real_rows)}]", flush=True)
    clean_real = [row for row in real_records if row["dataset_class"] == "clean_near"]
    test = {"rows": len(test_records), **{"mean_" + key: float(np.mean([row[key] for row in test_records if row[key] is not None])) for key in ("mae", "mse", "support_mae", "background_mean", "pearson")}}
    real = {"weak_image_auc": old.weak_auc(real_records), "clean_mean_coverage_gt_0_1": float(np.mean([row["coverage_gt_0_1"] for row in clean_real])), "clean_mean_alpha": float(np.mean([row["mean_alpha"] for row in clean_real]))}
    restore = {"sources": len(restoration), **{"mean_" + key: float(np.mean([row[key] for row in restoration])) for key in ("psnr_db", "ssim", "masked_mse")}, "records": restoration}
    histories = old.read_json(old.HISTORY_SUMMARY); history = histories["history"]; seed2 = old.read_json(old.BASE_RESULT)
    decision = {
        "real_clean_reduction_at_least_25pct_vs_seed2": real["clean_mean_coverage_gt_0_1"] <= seed2["real_test"]["clean_mean_coverage_gt_0_1"] * .75,
        "real_clean_within_10pct_history": real["clean_mean_coverage_gt_0_1"] <= history["real"]["classes"]["clean_near"]["mean_coverage_gt_0_1"] * 1.1,
        "test_pearson_beats_history": test["mean_pearson"] > history["test"]["macro_mean_pearson"],
        "restoration_beats_history": restore["mean_masked_mse"] < history["restoration"]["mean_masked_mse"],
    }; decision["all_pass"] = all(decision.values())
    summary = {"status": "complete", "selected_gate": gate, "paired_test": test, "real_test": real, "restoration": restore, "decision": decision, "references": {"seed2": seed2, "history": history}}
    old.write_json(OUT / "test_records.json", test_records); old.write_json(OUT / "real_records.json", real_records); old.write_json(OUT / "summary.json", summary)
    make_review(real_records, OUT / "real_clean_gate_review.jpg")
    old.write_json(OUT / "audit.json", {"status": "passed", "selected_before_test": True, "summary_sha256": old.sha256(OUT / "summary.json")})
    old.write_json(OUT / "status.json", {"status": "complete", "success": decision["all_pass"]})
    print(json.dumps({"selected_gate": gate, "test": test, "real": real, "restoration": restore, "decision": decision}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "extract_train", "train", "select", "evaluate"))
    {"prepare": prepare, "extract_train": extract_train, "train": train, "select": select, "evaluate": evaluate}[parser.parse_args().action]()
