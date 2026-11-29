"""Two-seed replication of the selected 3:1 combined alpha model."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
import torch.nn.functional as F
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/training"))
sys.path.insert(0, str(ROOT / "scripts/evaluation"))
from photo_revival import learned_scratch_detection as detector
import train_combined_alpha_ablation as parent
from pilot_v4_writeback_strength import metrics as restoration_metrics


DATA = ROOT / "data/work/combined_damage_v1"
OUT = ROOT / "artifacts/evaluations/combined_alpha_multiseed_20260919"
SEED1_PARENT = ROOT / "artifacts/evaluations/combined_alpha_ablation_1200_20260919"
SEED1_CAL = ROOT / "artifacts/evaluations/combined_alpha_calibration_20260919"
RESTORE = ROOT / "artifacts/evaluations/v4_writeback_strength_pilot_20260917/predictions"
SEEDS = (2026091902, 2026091903)
STEPS = 1200
PREFIXES = ("up_path.2.", "up_path.3.", "last.")
DOMAINS = ("markedimages_texture_v3_512", "clean_texture_scratch_v4_unfiltered_random")
SCALES = tuple(round(value, 2) for value in np.arange(0.5, 3.001, 0.05))


def read_json(path: Path): return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""): digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle: return list(csv.DictReader(handle))


def cycle_ids(rows: list[dict], count: int, rng: random.Random) -> list[str]:
    result = []; ids = [row["record_id"] for row in rows]
    while len(result) < count:
        block = ids.copy(); rng.shuffle(block); result.extend(block)
    return result[:count]


def make_schedule(seed: int, rows: list[dict]) -> list[dict]:
    marked = [row for row in rows if row["source_dataset"] == DOMAINS[0]]
    v4 = [row for row in rows if row["source_dataset"] == DOMAINS[1]]
    if (len(marked), len(v4)) != (1713, 162): raise RuntimeError("train composition changed")
    rng = random.Random(seed)
    domains = [DOMAINS[0]] * 900 + [DOMAINS[1]] * 300; rng.shuffle(domains)
    negatives = [False] * 900 + [True] * 300; rng.shuffle(negatives)
    marked_ids = cycle_ids(marked, 900, random.Random(seed + 101)); v4_ids = cycle_ids(v4, 300, random.Random(seed + 102))
    cursors = Counter(); jobs = []
    for index, domain in enumerate(domains):
        ids = marked_ids if domain == DOMAINS[0] else v4_ids
        jobs.append({"step": index + 1, "record_id": ids[cursors[domain]], "negative": negatives[index], "rotate": rng.randrange(4), "flip": bool(rng.randrange(2)), "invert": bool(rng.randrange(2))})
        cursors[domain] += 1
    return jobs


def prepare() -> None:
    if OUT.exists(): raise RuntimeError(f"Preserve existing replication: {OUT}")
    if read_json(DATA / "audit.json")["status"] != "passed": raise RuntimeError("dataset audit failed")
    train_rows = read_csv(DATA / "paired_train.csv")
    schedules = {str(seed): make_schedule(seed, train_rows) for seed in SEEDS}
    lookup = {row["record_id"]: row for row in train_rows}
    counts = {}
    for seed, schedule in schedules.items():
        counter = Counter((lookup[job["record_id"]]["source_dataset"], "negative" if job["negative"] else "positive") for job in schedule)
        counts[seed] = {f"{domain}:{kind}": value for (domain, kind), value in sorted(counter.items())}
    dependencies = [Path(__file__), Path(parent.__file__), DATA / "paired_manifest.csv", DATA / "real_test_manifest.csv", DATA / "audit.json", SEED1_PARENT / "summary.json", SEED1_CAL / "summary.json", SEED1_CAL / "restoration_check/summary.json", Path(detector.__file__), detector.CHECKPOINT]
    protocol = {
        "experiment": OUT.name, "new_seeds": list(SEEDS), "existing_seed": 2026091901,
        "steps": STEPS, "model": "combined 3:1 alpha regressor",
        "schedules": schedules, "schedule_counts": counts,
        "training": "same base, prefixes, float32, AdamW, loss, augmentations and 25% clean controls as selected parent experiment",
        "calibration": "per-seed scalar from 0.50..3.00 step 0.05, selected by equal-domain validation MSE",
        "evaluation": "paired test, 223 real weak-label photos, and five medium downstream restorations are opened only after each seed calibration is saved",
        "success": "mean downstream masked MSE below history and at least two of three seeds beat history; mean test Pearson above history; mean real clean coverage no more than 10% above history",
        "dependencies": {str(path): sha256(path) for path in dependencies},
        "limits": ["only five paired test photo sources", "texture files overlap across existing splits", "real labels are weak image-level labels"],
    }
    OUT.mkdir(parents=True); write_json(OUT / "protocol.json", protocol); (OUT / "protocol.sha256").write_text(sha256(OUT / "protocol.json"), encoding="ascii"); write_json(OUT / "status.json", {"status": "prepared", "completed_seeds": []})
    print(json.dumps(counts, ensure_ascii=False, indent=2), flush=True)


def verify(protocol: dict) -> None:
    if sha256(OUT / "protocol.json") != (OUT / "protocol.sha256").read_text().strip(): raise RuntimeError("protocol changed")
    for path, digest in protocol["dependencies"].items():
        if sha256(Path(path)) != digest: raise RuntimeError(f"dependency changed: {path}")


def train_seed(seed: int, schedule: list[dict], rows: dict[str, dict]) -> dict:
    detector._load_model.cache_clear(); model, provenance = detector._load_model()
    for name, parameter in model.named_parameters(): parameter.requires_grad_(name.startswith(PREFIXES))
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm): module.requires_grad_(False)
    trainable = {name for name, value in model.named_parameters() if value.requires_grad}
    initial = {name: value.detach().clone() for name, value in model.named_parameters() if name in trainable}
    model.to("cuda").eval(); optimizer = torch.optim.AdamW([value for value in model.parameters() if value.requires_grad], lr=3e-5, weight_decay=1e-4)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); torch.cuda.reset_peak_memory_stats()
    logs = []; started = time.perf_counter(); peak_rss = 0; min_available = psutil.virtual_memory().available
    for job in schedule:
        row = rows[job["record_id"]]
        x = parent.gray(ROOT / (row["clean_path"] if job["negative"] else row["degraded_path"]))
        y = np.zeros_like(x, dtype=np.float32) if job["negative"] else parent.alpha(ROOT / row["alpha_path"])
        x = np.rot90(x, job["rotate"]); y = np.rot90(y, job["rotate"])
        if job["flip"]: x = np.fliplr(x); y = np.fliplr(y)
        if job["invert"]: x = 255 - x
        xt = torch.from_numpy(x.copy()).float()[None, None].to("cuda") / 127.5 - 1; yt = torch.from_numpy(y.copy()).float()[None, None].to("cuda")
        xt = F.interpolate(xt, (256, 256), mode="bilinear", align_corners=False); yt = F.interpolate(yt, (256, 256), mode="area")
        optimizer.zero_grad(set_to_none=True); logits = model(xt).float(); probability = logits.sigmoid()
        bce = F.binary_cross_entropy_with_logits(logits, yt); l1 = (torch.abs(probability - yt) * (1 + 3 * yt)).mean()
        gradient = F.l1_loss(probability[:, :, :, 1:] - probability[:, :, :, :-1], yt[:, :, :, 1:] - yt[:, :, :, :-1]) + F.l1_loss(probability[:, :, 1:, :] - probability[:, :, :-1, :], yt[:, :, 1:, :] - yt[:, :, :-1, :])
        loss = bce + l1 + .1 * gradient
        if not torch.isfinite(loss): raise RuntimeError(f"non-finite seed {seed} step {job['step']}")
        loss.backward(); norm = torch.nn.utils.clip_grad_norm_([value for value in model.parameters() if value.requires_grad], 1., error_if_nonfinite=True); optimizer.step()
        logs.append({"step": job["step"], "record_id": row["record_id"], "domain": row["source_dataset"], "negative": job["negative"], "loss": float(loss.detach()), "grad_norm": float(norm)})
        peak_rss = max(peak_rss, psutil.Process().memory_info().rss); min_available = min(min_available, psutil.virtual_memory().available)
        if job["step"] == 1 or job["step"] % 100 == 0:
            write_json(OUT / f"training_log_seed{seed}.json", logs); print(f"seed{seed} [{job['step']}/{STEPS}] loss={float(loss):.4f} reserved={torch.cuda.max_memory_reserved()/2**30:.3f}GiB", flush=True)
        if torch.cuda.max_memory_reserved() > 6.5 * 2**30 or min_available < 4 * 2**30: raise RuntimeError("resource guard reached")
    torch.cuda.synchronize(); elapsed = time.perf_counter() - started; model.cpu()
    state = {name: value.detach().cpu().clone() for name, value in model.named_parameters() if name in trainable}
    checkpoint = OUT / f"alpha_combined_seed{seed}_step{STEPS}.pt"
    torch.save({"trainable_state": state, "base_sha256": provenance["weights_sha256"], "protocol_sha256": sha256(OUT / "protocol.json"), "seed": seed, "steps": STEPS}, checkpoint)
    runtime = {"seed": seed, "seconds": elapsed, "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint), "parameter_delta_l2": sum(float((state[name] - initial[name]).square().sum()) for name in trainable) ** .5, "peak_gpu_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30, "peak_gpu_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30, "peak_rss_GiB": peak_rss / 2**30, "min_available_ram_GiB": min_available / 2**30, "downloads": 0}
    write_json(OUT / f"training_runtime_seed{seed}.json", runtime); del model, optimizer, state; gc.collect(); torch.cuda.empty_cache(); return runtime


def macro_mse(records: list[dict], scale: float) -> float:
    by_domain = defaultdict(list)
    for row in records: by_domain[row["source_dataset"]].append(float(np.mean((np.clip(row["probability"] * scale, 0, 1) - row["target"]) ** 2)))
    return float(np.mean([np.mean(values) for values in by_domain.values()]))


def summarize_metrics(records: list[dict]) -> dict:
    return {"rows": len(records), **{"mean_" + key: float(np.mean([row[key] for row in records if row[key] is not None])) for key in ("mae", "mse", "support_mae", "background_mean", "pearson")}}


def weak_auc(records: list[dict]) -> float:
    positives = [row["top1pct_mean"] for row in records if row["dataset_class"] == "damaged_obvious"]
    negatives = [row["top1pct_mean"] for row in records if row["dataset_class"] == "clean_near"]
    return sum(1 if p > n else .5 if p == n else 0 for p in positives for n in negatives) / (len(positives) * len(negatives))


def evaluate_seed(seed: int, checkpoint_path: Path) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True); detector._load_model.cache_clear(); model, provenance = detector._load_model()
    if checkpoint["base_sha256"] != provenance["weights_sha256"]: raise RuntimeError("base mismatch")
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in checkpoint["trainable_state"].items(): parameters[name].copy_(value)
    device = "cuda"; model.to(device).float().eval().requires_grad_(False); cv2.setNumThreads(1)
    pairs = read_csv(DATA / "paired_manifest.csv"); validation_rows = [row for row in pairs if row["split"] == "validation"]
    validation = []
    for index, row in enumerate(validation_rows, 1):
        validation.append({"source_dataset": row["source_dataset"], "probability": parent.predict_multiscale(model, parent.gray(ROOT / row["degraded_path"]), device), "target": parent.alpha(ROOT / row["alpha_path"])})
        if index % 50 == 0: print(f"seed{seed} validation [{index}/{len(validation_rows)}]", flush=True)
    curve = [{"scale": scale, "macro_mse": macro_mse(validation, scale)} for scale in SCALES]
    selected = min(curve, key=lambda row: (row["macro_mse"], abs(row["scale"] - 1))); scale = selected["scale"]
    write_json(OUT / f"selection_seed{seed}.json", {"seed": seed, "selected_scale": scale, "criterion": "equal-domain validation MSE", "curve": curve, "test_used": False})
    validation_metrics = []
    for row in validation: validation_metrics.append(parent.alpha_metrics(np.clip(row["probability"] * scale, 0, 1), row["target"]))
    del validation; gc.collect()

    test_metrics = []; restoration = []; output_dir = OUT / f"restoration_seed{seed}"; output_dir.mkdir()
    for row in [item for item in pairs if item["split"] == "test"]:
        probability = np.clip(parent.predict_multiscale(model, parent.gray(ROOT / row["degraded_path"]), device) * scale, 0, 1); target = parent.alpha(ROOT / row["alpha_path"])
        test_metrics.append(parent.alpha_metrics(probability, target))
        if row["level"] == "medium":
            sample = row["original_sample_id"]; clean = np.asarray(Image.open(ROOT / row["clean_path"]).convert("RGB"), np.uint8); degraded = np.asarray(Image.open(ROOT / row["degraded_path"]).convert("RGB"), np.float32); generated = np.asarray(Image.open(RESTORE / f"{sample}_s40_hard.png").convert("RGB"), np.float32); mask = parent.gray(ROOT / row["mask_path"]) >= 128
            output = np.clip(generated * probability[..., None] + degraded * (1 - probability[..., None]), 0, 255).round().astype(np.uint8); output_path = output_dir / f"{sample}.png"; Image.fromarray(output).save(output_path)
            restoration.append({"sample_id": sample, **restoration_metrics(clean, output, mask), "output_path": str(output_path)})
    real_records = []
    real_rows = read_csv(DATA / "real_test_manifest.csv")
    for index, row in enumerate(real_rows, 1):
        probability = np.clip(parent.predict_multiscale(model, parent.gray(ROOT / row["image_path"]), device) * scale, 0, 1); flat = probability.ravel(); count = max(1, round(flat.size * .01))
        real_records.append({"dataset_class": row["dataset_class"], "mean_alpha": float(flat.mean()), "p95_alpha": float(np.quantile(flat, .95)), "top1pct_mean": float(np.partition(flat, -count)[-count:].mean()), "coverage_gt_0_1": float(np.mean(flat > .1))})
        if index % 50 == 0: print(f"seed{seed} real [{index}/{len(real_rows)}]", flush=True)
    clean = [row for row in real_records if row["dataset_class"] == "clean_near"]
    result = {
        "seed": seed, "selected_scale": scale, "validation_macro_mse": selected["macro_mse"],
        "validation_all_rows": summarize_metrics(validation_metrics), "paired_test": summarize_metrics(test_metrics),
        "real_test": {"weak_image_auc": weak_auc(real_records), "clean_mean_coverage_gt_0_1": float(np.mean([row["coverage_gt_0_1"] for row in clean])), "clean_mean_alpha": float(np.mean([row["mean_alpha"] for row in clean]))},
        "restoration": {"sources": len(restoration), **{"mean_" + key: float(np.mean([row[key] for row in restoration])) for key in ("psnr_db", "ssim", "masked_mse")}, "records": restoration},
    }
    write_json(OUT / f"result_seed{seed}.json", result); del model; gc.collect(); torch.cuda.empty_cache(); return result


def seed1_result() -> dict:
    calibration = read_json(SEED1_CAL / "summary.json"); restoration = read_json(SEED1_CAL / "restoration_check/summary.json")
    test = next(iter(calibration["paired_test"]["calibrated"]["domains"].values())); clean = calibration["real_test_calibrated"]["classes"]["clean_near"]
    return {"seed": 2026091901, "selected_scale": calibration["selected_scale"], "validation_macro_mse": calibration["validation"]["calibrated"]["macro_mean_mse"], "paired_test": {key: test[key] for key in test}, "real_test": {"weak_image_auc": calibration["real_test_calibrated"]["weak_image_auc"], "clean_mean_coverage_gt_0_1": clean["mean_coverage_gt_0_1"], "clean_mean_alpha": clean["mean_alpha"]}, "restoration": restoration["combined_cal"]}


def aggregate(results: list[dict]) -> dict:
    baseline_parent = read_json(SEED1_PARENT / "summary.json"); baseline_restoration = read_json(SEED1_CAL / "restoration_check/summary.json")["history300"]
    baseline = {"test": baseline_parent["paired"]["test"]["history_v4_300"], "real": baseline_parent["real_test"]["history_v4_300"], "restoration": baseline_restoration}
    paths = {
        "selected_scale": lambda row: row["selected_scale"],
        "validation_macro_mse": lambda row: row["validation_macro_mse"],
        "test_mae": lambda row: row["paired_test"]["mean_mae"],
        "test_mse": lambda row: row["paired_test"]["mean_mse"],
        "test_pearson": lambda row: row["paired_test"]["mean_pearson"],
        "real_auc": lambda row: row["real_test"]["weak_image_auc"],
        "clean_coverage": lambda row: row["real_test"]["clean_mean_coverage_gt_0_1"],
        "restoration_psnr": lambda row: row["restoration"]["mean_psnr_db"],
        "restoration_ssim": lambda row: row["restoration"]["mean_ssim"],
        "restoration_masked_mse": lambda row: row["restoration"]["mean_masked_mse"],
    }
    statistics = {}
    for name, getter in paths.items():
        values = [float(getter(row)) for row in results]; statistics[name] = {"values": values, "mean": float(np.mean(values)), "sample_std": float(np.std(values, ddof=1))}
    history_mse = baseline_restoration["mean_masked_mse"]; history_pearson = baseline["test"]["macro_mean_pearson"]; history_clean = baseline["real"]["classes"]["clean_near"]["mean_coverage_gt_0_1"]
    decision = {
        "restoration_mean_beats_history": statistics["restoration_masked_mse"]["mean"] < history_mse,
        "restoration_seeds_beating_history": sum(value < history_mse for value in statistics["restoration_masked_mse"]["values"]),
        "mean_test_pearson_beats_history": statistics["test_pearson"]["mean"] > history_pearson,
        "mean_clean_coverage_within_10pct_history": statistics["clean_coverage"]["mean"] <= history_clean * 1.1,
    }
    decision["predeclared_success"] = decision["restoration_mean_beats_history"] and decision["restoration_seeds_beating_history"] >= 2 and decision["mean_test_pearson_beats_history"] and decision["mean_clean_coverage_within_10pct_history"]
    return {"status": "complete", "seeds": results, "statistics": statistics, "history": baseline, "decision": decision}


def run() -> None:
    protocol = read_json(OUT / "protocol.json"); verify(protocol)
    if read_json(OUT / "status.json")["status"] != "prepared": raise RuntimeError("run requires prepared status")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 2 * 2**30: raise RuntimeError("CUDA resources unavailable")
    torch.set_num_threads(4); torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True; torch.backends.cuda.matmul.allow_tf32 = False
    rows = {row["record_id"]: row for row in read_csv(DATA / "paired_train.csv")}; results = [seed1_result()]; runtimes = []
    for seed in SEEDS:
        write_json(OUT / "status.json", {"status": "running", "seed": seed})
        runtime = train_seed(seed, protocol["schedules"][str(seed)], rows); runtimes.append(runtime)
        results.append(evaluate_seed(seed, Path(runtime["checkpoint"])))
    summary = aggregate(results); write_json(OUT / "training_runtimes.json", runtimes); write_json(OUT / "summary.json", summary); write_json(OUT / "audit.json", {"status": "passed", "seeds": [row["seed"] for row in results], "summary_sha256": sha256(OUT / "summary.json"), "protocol_sha256": sha256(OUT / "protocol.json")}); write_json(OUT / "status.json", {"status": "complete", "success": summary["decision"]["predeclared_success"]})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("action", choices=("prepare", "run")); {"prepare": prepare, "run": run}[parser.parse_args().action]()
