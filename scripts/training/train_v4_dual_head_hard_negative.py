"""Train the dual-head detector with top false-response hard-negative suppression."""
from __future__ import annotations

import cv2
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/evaluation"))
from photo_revival import learned_scratch_detection as detector
from pilot_v4_writeback_strength import metrics as restoration_metrics


DATA = ROOT / "data/work/clean_texture_scratch_v4_unfiltered_random"
BINARY_RUN = ROOT / "artifacts/evaluations/v4_general_damage_segmentation_fp32_20260917"
ALPHA_RUN = ROOT / "artifacts/evaluations/v4_alpha_regression_fp32_20260917"
RESTORE_RUN = ROOT / "artifacts/evaluations/v4_writeback_strength_pilot_20260917"
OUT = ROOT / "artifacts/evaluations/v4_dual_head_hard_negative_20260918"
PREFIXES = ("up_path.2.", "up_path.3.", "last.")
THRESHOLDS = tuple(round(value, 2) for value in np.arange(0.05, 0.951, 0.05))
STEPS = 300


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def alpha(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def visible_truth(clean_path: Path, degraded_path: Path) -> np.ndarray:
    clean, degraded = gray(clean_path), gray(degraded_path)
    return (np.abs(clean.astype(np.int16) - degraded.astype(np.int16)) >= 3).astype(np.float32)


def make_model():
    model, provenance = detector._load_model()
    old = model.last[1]
    replacement = torch.nn.Conv2d(old.in_channels, 2, old.kernel_size, old.stride, old.padding, old.dilation, old.groups, bias=old.bias is not None, padding_mode=old.padding_mode)
    with torch.no_grad():
        replacement.weight[0].copy_(old.weight[0]); replacement.weight[1].copy_(old.weight[0])
        if old.bias is not None:
            replacement.bias[0].copy_(old.bias[0]); replacement.bias[1].copy_(old.bias[0])
    model.last[1] = replacement
    return model, provenance


def predict_once(model, image: np.ndarray) -> np.ndarray:
    height, width = image.shape
    scale = min(256 / min(height, width), 512 / max(height, width))
    target_height = max(32, round(height * scale / 16) * 16)
    target_width = max(32, round(width * scale / 16) * 16)
    tensor = torch.from_numpy(image.copy()).float()[None, None] / 127.5 - 1
    tensor = F.interpolate(tensor, size=(target_height, target_width), mode="bilinear", align_corners=False)
    with torch.inference_mode():
        probability = torch.sigmoid(model(tensor))[0].cpu().numpy()
    return np.stack([cv2.resize(channel, (width, height), interpolation=cv2.INTER_LINEAR) for channel in probability])


def predict(model, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    original, inverted = predict_once(model, image), predict_once(model, 255 - image)
    union = np.maximum(original, inverted)
    return union[0].astype(np.float32), union[1].astype(np.float32)


def alpha_metrics(probability: np.ndarray, target: np.ndarray) -> dict:
    error = probability - target; support = target > (1 / 255); background = ~support
    correlation = float(np.corrcoef(probability.ravel(), target.ravel())[0, 1]) if np.std(probability) and np.std(target) else 0.0
    return {"mae": float(np.abs(error).mean()), "mse": float((error ** 2).mean()), "support_mae": float(np.abs(error[support]).mean()) if support.any() else 0.0, "background_mean": float(probability[background].mean()) if background.any() else None, "pearson": correlation}


def segmentation_counts(probability: np.ndarray, truth: np.ndarray, threshold: float) -> dict:
    prediction = probability >= threshold; truth = truth.astype(bool)
    return {"tp": int((prediction & truth).sum()), "fp": int((prediction & ~truth).sum()), "fn": int((~prediction & truth).sum())}


def aggregate_counts(values: list[dict]) -> dict:
    tp = sum(value["tp"] for value in values); fp = sum(value["fp"] for value in values); fn = sum(value["fn"] for value in values)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1)}


def prepare() -> None:
    if OUT.exists(): raise RuntimeError(f"Preserve existing experiment: {OUT}")
    source_protocol = read(ALPHA_RUN / "protocol.json")
    assert len(source_protocol["schedule"]) == STEPS and read(DATA / "audit.json")["status"] == "passed"
    dependencies = [Path(__file__), DATA / "manifest.csv", DATA / "audit.json", DATA / "files_sha256.json", ALPHA_RUN / "protocol.json", ALPHA_RUN / "alpha_decoder_step300.pt", BINARY_RUN / "decoder_step300.pt", Path(detector.__file__), detector.CHECKPOINT]
    protocol = {
        "experiment": OUT.name,
        "architecture": "pretrained one-channel UNet with final 64-to-1 convolution replaced by 64-to-2; copied pretrained channel initializes both heads",
        "heads": {"support": "visible paired grayscale difference >=3", "alpha": "dataset compositing alpha in [0,1]"},
        "training": source_protocol["training"], "evaluation": source_protocol["evaluation"], "schedule": source_protocol["schedule"],
        "fairness": "same 300 jobs, source splits, augmentations, trainable decoder blocks, optimizer and learning rate as single-head baselines",
        "loss": "dual-head baseline plus 0.5 mean of the top 10% support probabilities outside visible-damage truth",
        "fusion_candidates": ["alpha_head", "support_times_alpha", "validation_threshold_support_gate_times_alpha"],
        "selection": "support threshold selected by pooled validation F1 only; all fusion candidates reported on test",
        "dependencies": {str(path): sha(path) for path in dependencies},
        "limits": ["five validation and five test sources", "shared texture pool across source splits", "synthetic supervision"],
    }
    OUT.mkdir(parents=True); write(OUT / "protocol.json", protocol); (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii"); write(OUT / "status.json", {"status": "prepared", "steps": 0}); print("prepared", flush=True)


def verify(protocol) -> None:
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    for path, digest in protocol["dependencies"].items(): assert sha(Path(path)) == digest, f"Changed dependency: {path}"


def train() -> None:
    protocol = read(OUT / "protocol.json"); verify(protocol); assert read(OUT / "status.json")["status"] == "prepared"
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    seed = read(BINARY_RUN / "protocol.json")["seed"]
    torch.set_num_threads(4); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True; torch.backends.cuda.matmul.allow_tf32 = False
    detector._load_model.cache_clear(); model, provenance = make_model()
    for name, parameter in model.named_parameters(): parameter.requires_grad_(name.startswith(PREFIXES))
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm): module.requires_grad_(False)
    trainable = [value for value in model.parameters() if value.requires_grad]; model.to("cuda").eval(); optimizer = torch.optim.AdamW(trainable, lr=3e-5, weight_decay=0.0001)
    started = time.perf_counter(); logs = []; peak_rss = 0; min_available = psutil.virtual_memory().available; torch.cuda.reset_peak_memory_stats(); write(OUT / "status.json", {"status": "training", "steps": 0})
    for job in protocol["schedule"]:
        row = protocol["training"][job["training_index"]]
        x = gray(Path(row["clean_path"] if job["negative"] else row["degraded_path"]))
        support = np.zeros_like(x, dtype=np.float32) if job["negative"] else visible_truth(Path(row["clean_path"]), Path(row["degraded_path"]))
        intensity = np.zeros_like(x, dtype=np.float32) if job["negative"] else alpha(DATA / row["alpha_path"])
        x = np.rot90(x, job["rotate"]); support = np.rot90(support, job["rotate"]); intensity = np.rot90(intensity, job["rotate"])
        if job["flip"]: x = np.fliplr(x); support = np.fliplr(support); intensity = np.fliplr(intensity)
        if job["invert"]: x = 255 - x
        xt = F.interpolate(torch.from_numpy(x.copy()).float()[None, None].to("cuda") / 127.5 - 1, (256, 256), mode="bilinear", align_corners=False)
        st = F.interpolate(torch.from_numpy(support.copy()).float()[None, None].to("cuda"), (256, 256), mode="area")
        at = F.interpolate(torch.from_numpy(intensity.copy()).float()[None, None].to("cuda"), (256, 256), mode="area")
        optimizer.zero_grad(set_to_none=True); logits = model(xt).float(); support_probability = logits[:, 0:1].sigmoid(); alpha_probability = logits[:, 1:2].sigmoid()
        support_bce = F.binary_cross_entropy_with_logits(logits[:, 0:1], st)
        support_dice = 1 - (2 * (support_probability * st).sum() + 1) / (support_probability.sum() + st.sum() + 1)
        alpha_bce = F.binary_cross_entropy_with_logits(logits[:, 1:2], at)
        alpha_l1 = (torch.abs(alpha_probability - at) * (1 + 3 * at)).mean()
        alpha_gradient = F.l1_loss(alpha_probability[:, :, :, 1:] - alpha_probability[:, :, :, :-1], at[:, :, :, 1:] - at[:, :, :, :-1]) + F.l1_loss(alpha_probability[:, :, 1:, :] - alpha_probability[:, :, :-1, :], at[:, :, 1:, :] - at[:, :, :-1, :])
        false_scores = (support_probability * (1 - st)).flatten()
        top_count = max(1, false_scores.numel() // 10)
        hard_negative = torch.topk(false_scores, top_count).values.mean()
        loss = support_bce + 0.25 * support_dice + alpha_bce + alpha_l1 + 0.1 * alpha_gradient + 0.5 * hard_negative
        if not torch.isfinite(loss): raise RuntimeError("Non-finite loss")
        loss.backward(); norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True); optimizer.step()
        peak_rss = max(peak_rss, psutil.Process().memory_info().rss); min_available = min(min_available, psutil.virtual_memory().available)
        logs.append({"step": job["step"], "sample_id": row["sample_id"], "negative": job["negative"], "loss": float(loss.detach()), "support_bce": float(support_bce.detach()), "support_dice": float(support_dice.detach()), "alpha_bce": float(alpha_bce.detach()), "alpha_l1": float(alpha_l1.detach()), "alpha_gradient": float(alpha_gradient.detach()), "hard_negative": float(hard_negative.detach()), "grad_norm": float(norm)})
        if job["step"] == 1 or job["step"] % 25 == 0:
            write(OUT / "training_log.json", logs); write(OUT / "status.json", {"status": "training", "steps": job["step"]}); print(f"[{job['step']}/{STEPS}] loss={float(loss):.4f}", flush=True)
    torch.cuda.synchronize(); elapsed = time.perf_counter() - started; model.cpu(); checkpoint = OUT / "dual_head_step300.pt"
    state = {name: value.detach().cpu().clone() for name, value in model.named_parameters() if value.requires_grad}
    torch.save({"trainable_state": state, "base_sha256": provenance["weights_sha256"], "protocol_sha256": sha(OUT / "protocol.json"), "steps": STEPS, "out_channels": 2}, checkpoint)
    runtime = {"seconds": elapsed, "steps": STEPS, "checkpoint": str(checkpoint), "checkpoint_sha256": sha(checkpoint), "trainable_parameters": sum(value.numel() for value in trainable), "peak_gpu_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30, "peak_gpu_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30, "peak_rss_GiB": peak_rss / 2**30, "min_available_ram_GiB": min_available / 2**30, "downloads": 0}
    write(OUT / "training_log.json", logs); write(OUT / "training_runtime.json", runtime); write(OUT / "status.json", {"status": "trained", "steps": STEPS}); print(json.dumps(runtime, indent=2), flush=True)


def evaluate() -> None:
    protocol = read(OUT / "protocol.json"); verify(protocol); runtime = read(OUT / "training_runtime.json"); assert read(OUT / "status.json")["status"] == "trained" and sha(Path(runtime["checkpoint"])) == runtime["checkpoint_sha256"]
    detector._load_model.cache_clear(); model, provenance = make_model(); checkpoint = torch.load(runtime["checkpoint"], map_location="cpu", weights_only=True); assert checkpoint["base_sha256"] == provenance["weights_sha256"]
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in checkpoint["trainable_state"].items(): parameters[name].copy_(value)
    model.cpu().float().eval().requires_grad_(False); (OUT / "probabilities").mkdir(); records = []
    for index, row in enumerate(protocol["evaluation"], 1):
        image = gray(Path(row["degraded_path"])); support_probability, alpha_probability = predict(model, image); target_support = visible_truth(Path(row["clean_path"]), Path(row["degraded_path"])); target_alpha = alpha(DATA / row["alpha_path"])
        path = OUT / "probabilities" / f"{row['sample_id']}.npz"; np.savez_compressed(path, support=support_probability, alpha=alpha_probability)
        records.append({"sample_id": row["sample_id"], "source_id": row["source_id"], "split": row["split"], "level": row["level"], "probability_path": str(path), "alpha_metrics": alpha_metrics(alpha_probability, target_alpha)})
        print(f"[{index}/{len(protocol['evaluation'])}] {row['sample_id']}", flush=True)
    validation_rows = [row for row in records if row["split"] == "validation"]
    curves = {}
    for threshold in THRESHOLDS:
        counts = []
        for record in validation_rows:
            source = next(row for row in protocol["evaluation"] if row["sample_id"] == record["sample_id"])
            with np.load(record["probability_path"]) as values: probability = values["support"]
            counts.append(segmentation_counts(probability, visible_truth(Path(source["clean_path"]), Path(source["degraded_path"])), threshold))
        curves[str(threshold)] = aggregate_counts(counts)
    selected_threshold = max(THRESHOLDS, key=lambda threshold: (curves[str(threshold)]["f1"], -threshold))
    test_counts = []
    for record in records:
        if record["split"] != "test": continue
        source = next(row for row in protocol["evaluation"] if row["sample_id"] == record["sample_id"])
        with np.load(record["probability_path"]) as values: probability = values["support"]
        test_counts.append(segmentation_counts(probability, visible_truth(Path(source["clean_path"]), Path(source["degraded_path"])), selected_threshold))
    selection = {"selected_support_threshold": selected_threshold, "validation_curves": curves, "test_at_selected_threshold": aggregate_counts(test_counts), "test_used_for_selection": False}; write(OUT / "selection.json", selection)

    alpha_records = json.loads((ALPHA_RUN / "records.json").read_text(encoding="utf-8")); alpha_lookup = {row["sample_id"]: row for row in alpha_records}
    alpha_summary = {}
    for split in ("validation", "test"):
        alpha_summary[split] = {}
        for arm in ("single_alpha", "dual_alpha"):
            values = [alpha_lookup[row["sample_id"]]["metrics"]["alpha"] if arm == "single_alpha" else row["alpha_metrics"] for row in records if row["split"] == split]
            alpha_summary[split][arm] = {"sources": len({row["source_id"] for row in records if row["split"] == split}), **{"mean_" + metric: float(np.mean([value[metric] for value in values if value[metric] is not None])) for metric in ("mae", "mse", "support_mae", "background_mean", "pearson")}}

    restoration = []
    for row in protocol["evaluation"]:
        if row["split"] != "test" or row["level"] != "medium": continue
        sample_id = row["sample_id"]; clean = np.asarray(Image.open(row["clean_path"]).convert("RGB"), dtype=np.uint8); degraded = np.asarray(Image.open(row["degraded_path"]).convert("RGB"), dtype=np.float32); mask = np.asarray(Image.open(DATA / row["mask_path"]).convert("L")) >= 128; generated = np.asarray(Image.open(RESTORE_RUN / "predictions" / f"{sample_id}_s40_hard.png").convert("RGB"), dtype=np.float32)
        with np.load(OUT / "probabilities" / f"{sample_id}.npz") as values: support_probability, alpha_probability = values["support"].copy(), values["alpha"].copy()
        with np.load(alpha_lookup[sample_id]["probability_path"]) as values: single_alpha = values["alpha"].copy()
        mattes = {"single_alpha": single_alpha, "dual_alpha": alpha_probability, "dual_product": support_probability * alpha_probability, "dual_gate": (support_probability >= selected_threshold).astype(np.float32) * alpha_probability, "oracle": alpha(DATA / row["alpha_path"])}
        outputs = {"input": degraded.astype(np.uint8), **{name: np.clip(generated * matte[..., None] + degraded * (1 - matte[..., None]), 0, 255).round().astype(np.uint8) for name, matte in mattes.items()}}
        for name, output in outputs.items(): restoration.append({"sample_id": sample_id, "variant": name, **restoration_metrics(clean, output, mask)})
    restoration_summary = {}
    for variant in ("input", "single_alpha", "dual_alpha", "dual_product", "dual_gate", "oracle"):
        values = [row for row in restoration if row["variant"] == variant]; restoration_summary[variant] = {"n_sources": len(values), **{"mean_" + metric: float(np.mean([row[metric] for row in values])) for metric in ("psnr_db", "ssim", "masked_mse")}, "better_than_input": sum(row["masked_mse"] < next(item["masked_mse"] for item in restoration if item["sample_id"] == row["sample_id"] and item["variant"] == "input") for row in values)}
    result = {"status": "complete", "selection": selection, "alpha_comparison": alpha_summary, "restoration_medium_test": restoration_summary, "limitations": protocol["limits"]}
    write(OUT / "records.json", records); write(OUT / "restoration_records.json", restoration); write(OUT / "summary.json", result); write(OUT / "audit.json", {"status": "passed", "protocol_sha256": sha(OUT / "protocol.json"), "summary_sha256": sha(OUT / "summary.json")}); write(OUT / "status.json", {"status": "complete"}); print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("action", choices=("prepare", "train", "evaluate")); {"prepare": prepare, "train": train, "evaluate": evaluate}[parser.parse_args().action]()

