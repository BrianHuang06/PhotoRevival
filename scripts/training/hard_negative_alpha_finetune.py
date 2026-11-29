"""Mine normal-structure hard negatives and fine-tune the best validation seed."""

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
BASE_CHECKPOINT = MULTI / "alpha_combined_seed2026091902_step1200.pt"
BASE_SELECTION = MULTI / "selection_seed2026091902.json"
BASE_RESULT = MULTI / "result_seed2026091902.json"
HISTORY_SUMMARY = MULTI / "summary.json"
RESTORE = ROOT / "artifacts/evaluations/v4_writeback_strength_pilot_20260917/predictions"
OUT = ROOT / "artifacts/evaluations/combined_alpha_hard_negative_20260919"
SEED = 2026091904
STEPS = 300
CHECKPOINT_STEPS = (100, 200, 300)
PREFIXES = ("up_path.2.", "up_path.3.", "last.")
DOMAINS = ("markedimages_texture_v3_512", "clean_texture_scratch_v4_unfiltered_random")
SCALES = tuple(round(value, 2) for value in np.arange(.5, 3.001, .05))


def read_json(path: Path): return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + ".tmp"); temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"); temp.replace(path)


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


def load_model_state(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True); detector._load_model.cache_clear(); model, provenance = detector._load_model()
    if checkpoint["base_sha256"] != provenance["weights_sha256"]: raise RuntimeError("base mismatch")
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in checkpoint["trainable_state"].items(): parameters[name].copy_(value)
    return model, provenance


def unique_sources(rows: list[dict]) -> list[dict]:
    result = {}
    for row in rows: result.setdefault((row["source_dataset"], row["source_id"]), row)
    return list(result.values())


def low_predict(model, image: np.ndarray, device: str) -> np.ndarray:
    first = parent.predict_once(model, image, 256, 512, device); second = parent.predict_once(model, 255 - image, 256, 512, device)
    return np.maximum(first, second)


def make_sheet(rows: list[dict], path: Path) -> None:
    chosen = sorted(rows, key=lambda row: row["top1pct_mean"], reverse=True)[:12]; cell, header, columns = 280, 48, 4
    sheet = Image.new("RGB", (cell * columns, (cell + header) * 3), "white"); draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(chosen):
        image = ImageOps.contain(Image.open(ROOT / row["clean_path"]).convert("RGB"), (cell - 6, cell - header - 6)); x = index % columns * cell + (cell - image.width) // 2; y = index // columns * (cell + header) + header
        sheet.paste(image, (x, y)); draw.text((index % columns * cell + 5, index // columns * (cell + header) + 5), f"{row['source_id']}\nscore={row['top1pct_mean']:.4f}", fill="black")
    sheet.save(path, quality=92)


def cycle(rows: list[dict], count: int, rng: random.Random) -> list[dict]:
    result = []
    while len(result) < count:
        block = rows.copy(); rng.shuffle(block); result.extend(block)
    return result[:count]


def prepare_mine() -> None:
    if OUT.exists(): raise RuntimeError(f"Preserve existing experiment: {OUT}")
    OUT.mkdir(parents=True)
    train_rows = read_csv(DATA / "paired_train.csv"); sources = unique_sources(train_rows)
    if len(sources) != 625: raise RuntimeError("unexpected train source count")
    model, provenance = load_model_state(BASE_CHECKPOINT); device = "cuda" if torch.cuda.is_available() else "cpu"; model.to(device).float().eval().requires_grad_(False)
    mining = []
    for index, row in enumerate(sources, 1):
        probability = low_predict(model, parent.gray(ROOT / row["clean_path"]), device); flat = probability.ravel(); count = max(1, round(flat.size * .01))
        mining.append({"record_id": row["record_id"], "source_id": row["source_id"], "source_dataset": row["source_dataset"], "clean_path": row["clean_path"], "top1pct_mean": float(np.partition(flat, -count)[-count:].mean()), "p95": float(np.quantile(flat, .95)), "coverage_gt_0_1": float(np.mean(flat > .1))})
        if index % 100 == 0: print(f"mining [{index}/{len(sources)}]", flush=True)
    selected = []
    for domain, count in ((DOMAINS[0], 128), (DOMAINS[1], 32)):
        selected.extend(sorted((row for row in mining if row["source_dataset"] == domain), key=lambda row: row["top1pct_mean"], reverse=True)[:count])
    selected_ids = {(row["source_dataset"], row["source_id"]) for row in selected}
    positive_by_domain = {domain: [row for row in train_rows if row["source_dataset"] == domain] for domain in DOMAINS}
    negative_by_domain = {domain: [row for row in selected if row["source_dataset"] == domain] for domain in DOMAINS}
    rng = random.Random(SEED)
    positives = cycle(positive_by_domain[DOMAINS[0]], 113, random.Random(SEED + 1)) + cycle(positive_by_domain[DOMAINS[1]], 37, random.Random(SEED + 2))
    negatives = cycle(negative_by_domain[DOMAINS[0]], 120, random.Random(SEED + 3)) + cycle(negative_by_domain[DOMAINS[1]], 30, random.Random(SEED + 4))
    jobs = [{"kind": "positive", "record_id": row["record_id"], "source_dataset": row["source_dataset"]} for row in positives] + [{"kind": "hard_negative", "source_id": row["source_id"], "source_dataset": row["source_dataset"], "clean_path": row["clean_path"]} for row in negatives]
    rng.shuffle(jobs)
    for index, job in enumerate(jobs): job.update(step=index + 1, rotate=rng.randrange(4), flip=bool(rng.randrange(2)), invert=bool(rng.randrange(2)))
    dependencies = [Path(__file__), DATA / "paired_manifest.csv", DATA / "audit.json", BASE_CHECKPOINT, BASE_SELECTION, BASE_RESULT, HISTORY_SUMMARY, Path(detector.__file__), detector.CHECKPOINT]
    protocol = {
        "experiment": OUT.name, "seed": SEED, "base_seed": 2026091902, "base_selection_reason": "lowest equal-domain validation MSE among the three replicated seeds",
        "mining": {"split": "train only", "sources_scored": len(sources), "score": "raw low-scale top-1% mean alpha on clean target", "selected": {DOMAINS[0]: 128, DOMAINS[1]: 32}, "test_used": False},
        "training": {"steps": STEPS, "jobs": {"positive": 150, "hard_negative": 150}, "lr": 1e-5, "positive_loss": "parent soft BCE + weighted L1 + gradient", "hard_negative_loss": "zero-target BCE + 0.5 mean top-5% predicted probability", "checkpoints": list(CHECKPOINT_STEPS)},
        "selection": {"data": "paired validation damage plus unique paired-validation clean targets", "calibration": "each candidate scale selected by equal-domain damaged validation MSE", "eligibility": "macro MSE <= base*1.05 and macro Pearson >= base*0.98", "criterion": "lowest clean validation coverage above alpha 0.1; fewer steps break ties", "test_used": False},
        "success": "real clean coverage drops at least 25% from seed2 and reaches <=1.1x history, while test Pearson and restoration masked MSE remain better than history",
        "jobs": jobs, "selected_hard_negative_ids": sorted(f"{a}:{b}" for a, b in selected_ids),
        "dependencies": {str(path): sha256(path) for path in dependencies},
    }
    write_csv(OUT / "mining_records.csv", mining, list(mining[0])); write_csv(OUT / "selected_hard_negatives.csv", selected, list(selected[0])); make_sheet(selected, OUT / "selected_hard_negatives.jpg"); write_json(OUT / "protocol.json", protocol); (OUT / "protocol.sha256").write_text(sha256(OUT / "protocol.json"), encoding="ascii"); write_json(OUT / "status.json", {"status": "prepared", "mined": len(selected)})
    print(json.dumps({"mined": len(mining), "selected": Counter(row["source_dataset"] for row in selected), "jobs": Counter(job["kind"] for job in jobs)}, ensure_ascii=False, default=dict), flush=True)


def verify(protocol: dict) -> None:
    if sha256(OUT / "protocol.json") != (OUT / "protocol.sha256").read_text().strip(): raise RuntimeError("protocol changed")
    for path, digest in protocol["dependencies"].items():
        if sha256(Path(path)) != digest: raise RuntimeError(f"dependency changed: {path}")


def train() -> None:
    protocol = read_json(OUT / "protocol.json"); verify(protocol)
    if read_json(OUT / "status.json")["status"] != "prepared": raise RuntimeError("requires prepared status")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    torch.set_num_threads(4); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True; torch.backends.cuda.matmul.allow_tf32 = False
    rows = {row["record_id"]: row for row in read_csv(DATA / "paired_train.csv")}; model, provenance = load_model_state(BASE_CHECKPOINT)
    for name, parameter in model.named_parameters(): parameter.requires_grad_(name.startswith(PREFIXES))
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm): module.requires_grad_(False)
    model.to("cuda").eval(); optimizer = torch.optim.AdamW([value for value in model.parameters() if value.requires_grad], lr=1e-5, weight_decay=1e-4)
    logs = []; started = time.perf_counter(); torch.cuda.reset_peak_memory_stats(); peak_rss = 0; min_available = psutil.virtual_memory().available
    for job in protocol["jobs"]:
        row = rows[job["record_id"]] if job["kind"] == "positive" else job
        x = parent.gray(ROOT / (row["degraded_path"] if job["kind"] == "positive" else row["clean_path"])); y = parent.alpha(ROOT / row["alpha_path"]) if job["kind"] == "positive" else np.zeros_like(x, np.float32)
        x = np.rot90(x, job["rotate"]); y = np.rot90(y, job["rotate"])
        if job["flip"]: x = np.fliplr(x); y = np.fliplr(y)
        if job["invert"]: x = 255 - x
        xt = F.interpolate(torch.from_numpy(x.copy()).float()[None, None].to("cuda") / 127.5 - 1, (256, 256), mode="bilinear", align_corners=False); yt = F.interpolate(torch.from_numpy(y.copy()).float()[None, None].to("cuda"), (256, 256), mode="area")
        optimizer.zero_grad(set_to_none=True); logits = model(xt).float(); probability = logits.sigmoid(); bce = F.binary_cross_entropy_with_logits(logits, yt)
        if job["kind"] == "positive":
            l1 = (torch.abs(probability - yt) * (1 + 3 * yt)).mean(); gradient = F.l1_loss(probability[:, :, :, 1:] - probability[:, :, :, :-1], yt[:, :, :, 1:] - yt[:, :, :, :-1]) + F.l1_loss(probability[:, :, 1:, :] - probability[:, :, :-1, :], yt[:, :, 1:, :] - yt[:, :, :-1, :]); auxiliary = l1 + .1 * gradient
        else:
            top_count = max(1, round(probability.numel() * .05)); auxiliary = .5 * torch.topk(probability.flatten(), top_count).values.mean()
        loss = bce + auxiliary
        if not torch.isfinite(loss): raise RuntimeError("non-finite loss")
        loss.backward(); norm = torch.nn.utils.clip_grad_norm_([value for value in model.parameters() if value.requires_grad], 1., error_if_nonfinite=True); optimizer.step()
        logs.append({"step": job["step"], "kind": job["kind"], "loss": float(loss.detach()), "bce": float(bce.detach()), "auxiliary": float(auxiliary.detach()), "grad_norm": float(norm)})
        peak_rss = max(peak_rss, psutil.Process().memory_info().rss); min_available = min(min_available, psutil.virtual_memory().available)
        if job["step"] in CHECKPOINT_STEPS:
            state = {name: value.detach().cpu().clone() for name, value in model.named_parameters() if value.requires_grad}; path = OUT / f"hard_negative_step{job['step']}.pt"; torch.save({"trainable_state": state, "base_sha256": provenance["weights_sha256"], "protocol_sha256": sha256(OUT / "protocol.json"), "step": job["step"]}, path)
        if job["step"] == 1 or job["step"] % 50 == 0: print(f"[{job['step']}/{STEPS}] {job['kind']} loss={float(loss):.4f}", flush=True)
    torch.cuda.synchronize(); runtime = {"seconds": time.perf_counter() - started, "peak_gpu_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30, "peak_gpu_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30, "peak_rss_GiB": peak_rss / 2**30, "min_available_ram_GiB": min_available / 2**30, "downloads": 0, "checkpoints": {str(step): {"path": str(OUT / f"hard_negative_step{step}.pt"), "sha256": sha256(OUT / f"hard_negative_step{step}.pt")} for step in CHECKPOINT_STEPS}}
    write_json(OUT / "training_log.json", logs); write_json(OUT / "training_runtime.json", runtime); write_json(OUT / "status.json", {"status": "trained"}); print(json.dumps(runtime, indent=2), flush=True)


def paired_summary(records: list[dict]) -> dict:
    by_domain = defaultdict(list)
    for row in records: by_domain[row["source_dataset"]].append(row)
    result = {"domains": {}}
    for domain, values in by_domain.items(): result["domains"][domain] = {"rows": len(values), **{"mean_" + key: float(np.mean([row[key] for row in values if row[key] is not None])) for key in ("mae", "mse", "support_mae", "background_mean", "pearson")}}
    for key in ("mae", "mse", "support_mae", "background_mean", "pearson"): result["macro_mean_" + key] = float(np.mean([value["mean_" + key] for value in result["domains"].values()]))
    return result


def evaluate_state(state: dict, paired_rows: list[dict], clean_rows: list[dict], base_hash: str, label: str) -> dict:
    detector._load_model.cache_clear(); model, provenance = detector._load_model()
    if provenance["weights_sha256"] != base_hash: raise RuntimeError("base changed")
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state.items(): parameters[name].copy_(value)
    device = "cuda"; model.to(device).float().eval().requires_grad_(False); damaged = []
    for index, row in enumerate(paired_rows, 1):
        damaged.append({"source_dataset": row["source_dataset"], "probability": parent.predict_multiscale(model, parent.gray(ROOT / row["degraded_path"]), device), "target": parent.alpha(ROOT / row["alpha_path"])})
        if index % 75 == 0: print(f"{label} damaged validation [{index}/{len(paired_rows)}]", flush=True)
    curve = []
    for scale in SCALES:
        domain_mse = []
        for domain in DOMAINS:
            group = [row for row in damaged if row["source_dataset"] == domain]; domain_mse.append(np.mean([np.mean((np.clip(row["probability"] * scale, 0, 1) - row["target"]) ** 2) for row in group]))
        curve.append({"scale": scale, "macro_mse": float(np.mean(domain_mse))})
    selected = min(curve, key=lambda row: (row["macro_mse"], abs(row["scale"] - 1))); scale = selected["scale"]
    metrics = []
    for row in damaged: metrics.append({"source_dataset": row["source_dataset"], **parent.alpha_metrics(np.clip(row["probability"] * scale, 0, 1), row["target"])})
    clean_scores = []
    for row in clean_rows:
        probability = np.clip(parent.predict_multiscale(model, parent.gray(ROOT / row["clean_path"]), device) * scale, 0, 1); clean_scores.append({"source_dataset": row["source_dataset"], "coverage_gt_0_1": float(np.mean(probability > .1)), "mean_alpha": float(probability.mean())})
    summary = paired_summary(metrics); summary.update(scale=scale, curve=curve, clean_validation={"sources": len(clean_scores), "mean_coverage_gt_0_1": float(np.mean([row["coverage_gt_0_1"] for row in clean_scores])), "mean_alpha": float(np.mean([row["mean_alpha"] for row in clean_scores]))})
    del model; gc.collect(); torch.cuda.empty_cache(); return summary


def select() -> None:
    protocol = read_json(OUT / "protocol.json"); verify(protocol)
    if read_json(OUT / "status.json")["status"] != "trained": raise RuntimeError("requires trained status")
    checkpoint = torch.load(BASE_CHECKPOINT, map_location="cpu", weights_only=True); base_hash = checkpoint["base_sha256"]
    pairs = read_csv(DATA / "paired_manifest.csv"); validation = [row for row in pairs if row["split"] == "validation"]; clean_validation = unique_sources(validation)
    candidates = {"base_step0": {"step": 0, "state": checkpoint["trainable_state"]}}
    for step in CHECKPOINT_STEPS: candidates[f"hard_negative_step{step}"] = {"step": step, "state": torch.load(OUT / f"hard_negative_step{step}.pt", map_location="cpu", weights_only=True)["trainable_state"]}
    summaries = {}
    for label, candidate in candidates.items(): summaries[label] = evaluate_state(candidate["state"], validation, clean_validation, base_hash, label); write_json(OUT / f"validation_{label}.json", summaries[label])
    base = summaries["base_step0"]; eligible = []
    for label, value in summaries.items():
        ok = value["macro_mean_mse"] <= base["macro_mean_mse"] * 1.05 and value["macro_mean_pearson"] >= base["macro_mean_pearson"] * .98
        value["eligible"] = ok
        if ok: eligible.append(label)
    selected = min(eligible, key=lambda label: (summaries[label]["clean_validation"]["mean_coverage_gt_0_1"], candidates[label]["step"]))
    selection = {"selected": selected, "selected_step": candidates[selected]["step"], "criterion": protocol["selection"], "base": "base_step0", "summaries": summaries, "test_used": False}
    write_json(OUT / "selection.json", selection); write_json(OUT / "status.json", {"status": "selected", "selected": selected}); print(json.dumps(selection, ensure_ascii=False, indent=2), flush=True)


def weak_auc(records: list[dict]) -> float:
    positives = [row["top1pct_mean"] for row in records if row["dataset_class"] == "damaged_obvious"]; negatives = [row["top1pct_mean"] for row in records if row["dataset_class"] == "clean_near"]
    return sum(1 if p > n else .5 if p == n else 0 for p in positives for n in negatives) / (len(positives) * len(negatives))


def evaluate() -> None:
    protocol = read_json(OUT / "protocol.json"); verify(protocol); selection = read_json(OUT / "selection.json")
    if read_json(OUT / "status.json")["status"] != "selected": raise RuntimeError("requires selected status")
    step = selection["selected_step"]
    checkpoint_path = BASE_CHECKPOINT if step == 0 else OUT / f"hard_negative_step{step}.pt"; checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True); model, provenance = load_model_state(checkpoint_path); device = "cuda"; model.to(device).float().eval().requires_grad_(False); scale = selection["summaries"][selection["selected"]]["scale"]
    test_records = []; restoration = []; (OUT / "restorations").mkdir()
    for row in read_csv(DATA / "paired_test.csv"):
        probability = np.clip(parent.predict_multiscale(model, parent.gray(ROOT / row["degraded_path"]), device) * scale, 0, 1); target = parent.alpha(ROOT / row["alpha_path"]); test_records.append({"record_id": row["record_id"], **parent.alpha_metrics(probability, target)})
        if row["level"] == "medium":
            sample = row["original_sample_id"]; clean = np.asarray(Image.open(ROOT / row["clean_path"]).convert("RGB"), np.uint8); degraded = np.asarray(Image.open(ROOT / row["degraded_path"]).convert("RGB"), np.float32); generated = np.asarray(Image.open(RESTORE / f"{sample}_s40_hard.png").convert("RGB"), np.float32); mask = parent.gray(ROOT / row["mask_path"]) >= 128; output = np.clip(generated * probability[..., None] + degraded * (1 - probability[..., None]), 0, 255).round().astype(np.uint8); output_path = OUT / "restorations" / f"{sample}.png"; Image.fromarray(output).save(output_path); restoration.append({"sample_id": sample, **restoration_metrics(clean, output, mask), "output_path": str(output_path)})
    real_records = []
    for index, row in enumerate(read_csv(DATA / "real_test_manifest.csv"), 1):
        probability = np.clip(parent.predict_multiscale(model, parent.gray(ROOT / row["image_path"]), device) * scale, 0, 1); flat = probability.ravel(); count = max(1, round(flat.size * .01)); real_records.append({"record_id": row["record_id"], "dataset_class": row["dataset_class"], "mean_alpha": float(flat.mean()), "top1pct_mean": float(np.partition(flat, -count)[-count:].mean()), "coverage_gt_0_1": float(np.mean(flat > .1))})
        if index % 50 == 0: print(f"real [{index}/223]", flush=True)
    clean = [row for row in real_records if row["dataset_class"] == "clean_near"]
    test = {"rows": len(test_records), **{"mean_" + key: float(np.mean([row[key] for row in test_records if row[key] is not None])) for key in ("mae", "mse", "support_mae", "background_mean", "pearson")}}
    restore = {"sources": len(restoration), **{"mean_" + key: float(np.mean([row[key] for row in restoration])) for key in ("psnr_db", "ssim", "masked_mse")}, "records": restoration}
    real = {"weak_image_auc": weak_auc(real_records), "clean_mean_coverage_gt_0_1": float(np.mean([row["coverage_gt_0_1"] for row in clean])), "clean_mean_alpha": float(np.mean([row["mean_alpha"] for row in clean]))}
    histories = read_json(HISTORY_SUMMARY); history = histories["history"]; seed2 = read_json(BASE_RESULT)
    decision = {"real_clean_reduction_at_least_25pct_vs_seed2": real["clean_mean_coverage_gt_0_1"] <= seed2["real_test"]["clean_mean_coverage_gt_0_1"] * .75, "real_clean_within_10pct_history": real["clean_mean_coverage_gt_0_1"] <= history["real"]["classes"]["clean_near"]["mean_coverage_gt_0_1"] * 1.1, "test_pearson_beats_history": test["mean_pearson"] > history["test"]["macro_mean_pearson"], "restoration_beats_history": restore["mean_masked_mse"] < history["restoration"]["mean_masked_mse"]}; decision["all_pass"] = all(decision.values())
    summary = {"status": "complete", "selected": selection["selected"], "selected_step": step, "scale": scale, "paired_test": test, "real_test": real, "restoration": restore, "decision": decision, "references": {"seed2": seed2, "history": history}}
    write_json(OUT / "test_records.json", test_records); write_json(OUT / "real_records.json", real_records); write_json(OUT / "summary.json", summary); write_json(OUT / "audit.json", {"status": "passed", "selected_before_test": True, "paired_test": len(test_records), "real_test": len(real_records), "summary_sha256": sha256(OUT / "summary.json")}); write_json(OUT / "status.json", {"status": "complete", "success": decision["all_pass"]}); print(json.dumps({"selected": selection["selected"], "test": test, "real": real, "restoration": restore, "decision": decision}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("action", choices=("prepare_mine", "train", "select", "evaluate")); {"prepare_mine": prepare_mine, "train": train, "select": select, "evaluate": evaluate}[parser.parse_args().action]()
