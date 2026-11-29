"""Fine-tune only on automatically mined high-frequency structure pixels."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import sys
import time
from collections import Counter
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
import hard_negative_alpha_finetune as old


OUT = ROOT / "artifacts/evaluations/combined_alpha_structural_hard_negative_20260919"
old.OUT = OUT
SEED = 2026091905


def mask_name(row: dict) -> str:
    digest = hashlib.sha256(f"{row['source_dataset']}:{row['source_id']}".encode()).hexdigest()[:16]
    return f"structure_masks/{digest}.png"


def structure_mask(image: np.ndarray, probability: np.ndarray) -> np.ndarray:
    values = image.astype(np.float32) / 255
    edges = cv2.Canny(image, 50, 150).astype(np.float32) / 255
    density = cv2.boxFilter(edges, -1, (31, 31), normalize=True, borderType=cv2.BORDER_REFLECT)
    mean = cv2.boxFilter(values, -1, (31, 31), normalize=True, borderType=cv2.BORDER_REFLECT)
    square = cv2.boxFilter(values * values, -1, (31, 31), normalize=True, borderType=cv2.BORDER_REFLECT)
    local_std = np.sqrt(np.maximum(square - mean * mean, 0))
    candidate = (probability >= .08) & (density >= .10) & (local_std >= .04)
    candidate = cv2.dilate(candidate.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    candidate[:5] = False; candidate[-5:] = False; candidate[:, :5] = False; candidate[:, -5:] = False
    return candidate


def overlay_sheet(rows: list[dict], path: Path) -> None:
    chosen = sorted(rows, key=lambda row: row["masked_probability_mean"], reverse=True)[:12]
    cell, header, columns = 280, 48, 4; sheet = Image.new("RGB", (cell * columns, (cell + header) * 3), "white"); draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(chosen):
        image = Image.open(ROOT / row["clean_path"]).convert("RGB"); mask = np.asarray(Image.open(OUT / row["mask_path"]).convert("L")) > 0
        color = np.asarray(image).copy(); color[mask] = np.rint(color[mask] * .45 + np.array([255, 20, 20]) * .55).astype(np.uint8)
        preview = ImageOps.contain(Image.fromarray(color), (cell - 6, cell - header - 6)); x = index % columns * cell + (cell - preview.width) // 2; y = index // columns * (cell + header) + header
        sheet.paste(preview, (x, y)); draw.text((index % columns * cell + 5, index // columns * (cell + header) + 5), f"{row['source_id']}\nmask={row['mask_coverage']:.3f}", fill="black")
    sheet.save(path, quality=92)


def prepare_mine() -> None:
    if OUT.exists(): raise RuntimeError(f"Preserve existing experiment: {OUT}")
    OUT.mkdir(parents=True); (OUT / "structure_masks").mkdir()
    train_rows = old.read_csv(old.DATA / "paired_train.csv"); sources = old.unique_sources(train_rows)
    model, provenance = old.load_model_state(old.BASE_CHECKPOINT); device = "cuda" if torch.cuda.is_available() else "cpu"; model.to(device).float().eval().requires_grad_(False)
    mining = []
    for index, row in enumerate(sources, 1):
        image = old.parent.gray(ROOT / row["clean_path"]); probability = old.low_predict(model, image, device); mask = structure_mask(image, probability); relative = mask_name(row); Image.fromarray(mask.astype(np.uint8) * 255).save(OUT / relative)
        mining.append({"record_id": row["record_id"], "source_id": row["source_id"], "source_dataset": row["source_dataset"], "clean_path": row["clean_path"], "mask_path": relative, "mask_coverage": float(mask.mean()), "masked_probability_mean": float(probability[mask].mean()) if mask.any() else 0.0, "masked_probability_max": float(probability[mask].max()) if mask.any() else 0.0})
        if index % 100 == 0: print(f"structure mining [{index}/{len(sources)}]", flush=True)
    selected = []
    for domain, count in ((old.DOMAINS[0], 128), (old.DOMAINS[1], 32)):
        eligible = [row for row in mining if row["source_dataset"] == domain and row["mask_coverage"] >= .0005]
        selected.extend(sorted(eligible, key=lambda row: (row["masked_probability_mean"], row["mask_coverage"]), reverse=True)[:count])
    positive_by_domain = {domain: [row for row in train_rows if row["source_dataset"] == domain] for domain in old.DOMAINS}; negative_by_domain = {domain: [row for row in selected if row["source_dataset"] == domain] for domain in old.DOMAINS}
    positives = old.cycle(positive_by_domain[old.DOMAINS[0]], 113, random.Random(SEED + 1)) + old.cycle(positive_by_domain[old.DOMAINS[1]], 37, random.Random(SEED + 2)); negatives = old.cycle(negative_by_domain[old.DOMAINS[0]], 120, random.Random(SEED + 3)) + old.cycle(negative_by_domain[old.DOMAINS[1]], 30, random.Random(SEED + 4))
    jobs = [{"kind": "positive", "record_id": row["record_id"], "source_dataset": row["source_dataset"]} for row in positives] + [{"kind": "structure_negative", "source_id": row["source_id"], "source_dataset": row["source_dataset"], "clean_path": row["clean_path"], "mask_path": row["mask_path"]} for row in negatives]
    rng = random.Random(SEED); rng.shuffle(jobs)
    for index, job in enumerate(jobs): job.update(step=index + 1, rotate=rng.randrange(4), flip=bool(rng.randrange(2)), invert=bool(rng.randrange(2)))
    dependencies = [Path(__file__), Path(old.__file__), old.DATA / "paired_manifest.csv", old.DATA / "audit.json", old.BASE_CHECKPOINT, old.BASE_SELECTION, old.BASE_RESULT, old.HISTORY_SUMMARY, Path(old.detector.__file__), old.detector.CHECKPOINT]
    protocol = {
        "experiment": OUT.name, "seed": SEED, "base_seed": 2026091902, "base_selection_reason": "lowest equal-domain validation MSE among replicated seeds",
        "mining": {"split": "train only", "sources_scored": len(sources), "automatic_mask": "raw alpha >=0.08 AND 31x31 Canny density >=0.10 AND 31x31 grayscale std >=0.04, then 3x3 dilation", "selected": {old.DOMAINS[0]: 128, old.DOMAINS[1]: 32}, "whole_image_zero_target": False, "test_used": False},
        "training": {"steps": old.STEPS, "jobs": {"positive": 150, "structure_negative": 150}, "lr": 1e-5, "positive_loss": "parent soft BCE + weighted L1 + gradient", "structure_negative_loss": "masked zero-target BCE + 0.5 masked mean probability; pixels outside automatic structure mask ignored", "checkpoints": list(old.CHECKPOINT_STEPS)},
        "selection": {"data": "paired validation damage plus unique paired-validation clean targets", "calibration": "each candidate scale selected by equal-domain damaged validation MSE", "eligibility": "macro MSE <= base*1.05 and macro Pearson >= base*0.98", "criterion": "lowest clean validation coverage above alpha 0.1; fewer steps break ties", "test_used": False},
        "success": "real clean coverage drops at least 25% from seed2 and reaches <=1.1x history, while test Pearson and restoration masked MSE remain better than history",
        "jobs": jobs, "dependencies": {str(path): old.sha256(path) for path in dependencies},
    }
    old.write_csv(OUT / "mining_records.csv", mining, list(mining[0])); old.write_csv(OUT / "selected_structure_negatives.csv", selected, list(selected[0])); overlay_sheet(selected, OUT / "selected_structure_masks.jpg"); old.write_json(OUT / "protocol.json", protocol); (OUT / "protocol.sha256").write_text(old.sha256(OUT / "protocol.json"), encoding="ascii"); old.write_json(OUT / "status.json", {"status": "prepared", "selected": len(selected)})
    print(json.dumps({"selected": dict(Counter(row["source_dataset"] for row in selected)), "coverage": {"min": min(row["mask_coverage"] for row in selected), "mean": float(np.mean([row["mask_coverage"] for row in selected])), "max": max(row["mask_coverage"] for row in selected)}}, ensure_ascii=False, indent=2), flush=True)


def train() -> None:
    protocol = old.read_json(OUT / "protocol.json"); old.verify(protocol)
    if old.read_json(OUT / "status.json")["status"] != "prepared": raise RuntimeError("requires prepared status")
    torch.set_num_threads(4); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True; torch.backends.cuda.matmul.allow_tf32 = False
    rows = {row["record_id"]: row for row in old.read_csv(old.DATA / "paired_train.csv")}; model, provenance = old.load_model_state(old.BASE_CHECKPOINT)
    for name, parameter in model.named_parameters(): parameter.requires_grad_(name.startswith(old.PREFIXES))
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm): module.requires_grad_(False)
    model.to("cuda").eval(); optimizer = torch.optim.AdamW([value for value in model.parameters() if value.requires_grad], lr=1e-5, weight_decay=1e-4); logs = []; started = time.perf_counter(); torch.cuda.reset_peak_memory_stats(); peak_rss = 0; min_available = psutil.virtual_memory().available
    for job in protocol["jobs"]:
        row = rows[job["record_id"]] if job["kind"] == "positive" else job; x = old.parent.gray(ROOT / (row["degraded_path"] if job["kind"] == "positive" else row["clean_path"])); y = old.parent.alpha(ROOT / row["alpha_path"]) if job["kind"] == "positive" else np.zeros_like(x, np.float32); supervision = np.ones_like(x, bool) if job["kind"] == "positive" else old.parent.gray(OUT / row["mask_path"]) > 0
        x = np.rot90(x, job["rotate"]); y = np.rot90(y, job["rotate"]); supervision = np.rot90(supervision, job["rotate"])
        if job["flip"]: x = np.fliplr(x); y = np.fliplr(y); supervision = np.fliplr(supervision)
        if job["invert"]: x = 255 - x
        xt = F.interpolate(torch.from_numpy(x.copy()).float()[None, None].to("cuda") / 127.5 - 1, (256, 256), mode="bilinear", align_corners=False); yt = F.interpolate(torch.from_numpy(y.copy()).float()[None, None].to("cuda"), (256, 256), mode="area"); mt = F.interpolate(torch.from_numpy(supervision.copy()).float()[None, None].to("cuda"), (256, 256), mode="nearest")
        optimizer.zero_grad(set_to_none=True); logits = model(xt).float(); probability = logits.sigmoid()
        if job["kind"] == "positive":
            bce = F.binary_cross_entropy_with_logits(logits, yt); l1 = (torch.abs(probability - yt) * (1 + 3 * yt)).mean(); gradient = F.l1_loss(probability[:, :, :, 1:] - probability[:, :, :, :-1], yt[:, :, :, 1:] - yt[:, :, :, :-1]) + F.l1_loss(probability[:, :, 1:, :] - probability[:, :, :-1, :], yt[:, :, 1:, :] - yt[:, :, :-1, :]); auxiliary = l1 + .1 * gradient
        else:
            denominator = mt.sum().clamp_min(1); bce = (F.binary_cross_entropy_with_logits(logits, yt, reduction="none") * mt).sum() / denominator; auxiliary = .5 * (probability * mt).sum() / denominator
        loss = bce + auxiliary
        if not torch.isfinite(loss): raise RuntimeError("non-finite loss")
        loss.backward(); norm = torch.nn.utils.clip_grad_norm_([value for value in model.parameters() if value.requires_grad], 1., error_if_nonfinite=True); optimizer.step(); logs.append({"step": job["step"], "kind": job["kind"], "loss": float(loss.detach()), "bce": float(bce.detach()), "auxiliary": float(auxiliary.detach()), "grad_norm": float(norm), "supervised_fraction": float(mt.mean())})
        peak_rss = max(peak_rss, psutil.Process().memory_info().rss); min_available = min(min_available, psutil.virtual_memory().available)
        if job["step"] in old.CHECKPOINT_STEPS:
            state = {name: value.detach().cpu().clone() for name, value in model.named_parameters() if value.requires_grad}; path = OUT / f"hard_negative_step{job['step']}.pt"; torch.save({"trainable_state": state, "base_sha256": provenance["weights_sha256"], "protocol_sha256": old.sha256(OUT / "protocol.json"), "step": job["step"]}, path)
        if job["step"] == 1 or job["step"] % 50 == 0: print(f"[{job['step']}/{old.STEPS}] {job['kind']} loss={float(loss):.4f}", flush=True)
    torch.cuda.synchronize(); runtime = {"seconds": time.perf_counter() - started, "peak_gpu_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30, "peak_gpu_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30, "peak_rss_GiB": peak_rss / 2**30, "min_available_ram_GiB": min_available / 2**30, "downloads": 0, "checkpoints": {str(step): {"path": str(OUT / f"hard_negative_step{step}.pt"), "sha256": old.sha256(OUT / f"hard_negative_step{step}.pt")} for step in old.CHECKPOINT_STEPS}}
    old.write_json(OUT / "training_log.json", logs); old.write_json(OUT / "training_runtime.json", runtime); old.write_json(OUT / "status.json", {"status": "trained"}); print(json.dumps(runtime, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("action", choices=("prepare_mine", "train", "select", "evaluate")); action = parser.parse_args().action
    if action == "prepare_mine": prepare_mine()
    elif action == "train": train()
    elif action == "select": old.select()
    else: old.evaluate()
