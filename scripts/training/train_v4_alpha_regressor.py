"""Train and evaluate a continuous damage-alpha regressor on texture v4."""
from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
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
import scratch_candidate_verifier as candidate
from pilot_v4_writeback_strength import metrics as restoration_metrics


DATA = ROOT / "data/work/clean_texture_scratch_v4_unfiltered_random"
BINARY_RUN = ROOT / "artifacts/evaluations/v4_general_damage_segmentation_fp32_20260917"
RESTORE_RUN = ROOT / "artifacts/evaluations/v4_writeback_strength_pilot_20260917"
OUT = ROOT / "artifacts/evaluations/v4_alpha_regression_fp32_20260917"
PREFIXES = ("up_path.2.", "up_path.3.", "last.")
STEPS = 300


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def alpha(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def predict(model, image: np.ndarray) -> np.ndarray:
    first, second = candidate.predict(model, image)
    return np.maximum(first, second).astype(np.float32)


def alpha_metrics(probability: np.ndarray, target: np.ndarray) -> dict:
    error = probability - target
    support = target > (1 / 255)
    background = ~support
    correlation = float(np.corrcoef(probability.ravel(), target.ravel())[0, 1]) if np.std(probability) and np.std(target) else 0.0
    return {
        "mae": float(np.mean(np.abs(error))),
        "mse": float(np.mean(error ** 2)),
        "support_mae": float(np.mean(np.abs(error[support]))) if support.any() else 0.0,
        "background_mean": float(np.mean(probability[background])) if background.any() else None,
        "pearson": correlation,
    }


def prepare() -> None:
    if OUT.exists():
        raise RuntimeError(f"Preserve existing experiment: {OUT}")
    binary_protocol = read(BINARY_RUN / "protocol.json")
    assert len(binary_protocol["schedule"]) == STEPS
    assert read(DATA / "audit.json")["status"] == "passed"
    dependencies = [Path(__file__), DATA / "manifest.csv", DATA / "audit.json", DATA / "files_sha256.json", BINARY_RUN / "protocol.json", BINARY_RUN / "decoder_step300.pt", Path(detector.__file__), detector.CHECKPOINT]
    protocol = {
        "experiment": OUT.name,
        "objective": "continuous damage opacity estimation",
        "data": str(DATA),
        "training": binary_protocol["training"],
        "evaluation": binary_protocol["evaluation"],
        "schedule": binary_protocol["schedule"],
        "fairness": "same train/validation/test sources, same 300 training jobs, augmentations and trainable decoder parameters as binary detector",
        "target": "dataset alpha PNG in [0,1]; clean controls use all-zero target",
        "loss": "soft BCE + intensity-weighted L1 + 0.1 finite-difference gradient L1",
        "selection": "no test tuning; raw sigmoid output is evaluated as alpha",
        "primary_metrics": ["alpha MAE", "alpha MSE", "Pearson correlation", "five-source restoration PSNR/SSIM"],
        "dependencies": {str(path): sha(path) for path in dependencies},
        "limits": ["five validation and five test photo sources", "texture pool shared across source splits", "synthetic alpha targets are unavailable for real photographs"],
    }
    OUT.mkdir(parents=True)
    write(OUT / "protocol.json", protocol)
    (OUT / "protocol.sha256").write_text(sha(OUT / "protocol.json"), encoding="ascii")
    write(OUT / "status.json", {"status": "prepared", "steps": 0})
    print("prepared", flush=True)


def verify(protocol) -> None:
    assert sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text().strip()
    for path, digest in protocol["dependencies"].items():
        assert sha(Path(path)) == digest, f"Changed dependency: {path}"


def train() -> None:
    protocol = read(OUT / "protocol.json"); verify(protocol)
    assert read(OUT / "status.json")["status"] == "prepared"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if torch.cuda.mem_get_info()[0] < 2 * 2**30 or psutil.virtual_memory().available < 5 * 2**30:
        raise RuntimeError("Insufficient resources")
    seed = read(BINARY_RUN / "protocol.json")["seed"]
    torch.set_num_threads(4); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True; torch.backends.cuda.matmul.allow_tf32 = False
    detector._load_model.cache_clear(); model, provenance = detector._load_model()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(PREFIXES))
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.requires_grad_(False)
    trainable_names = {name for name, value in model.named_parameters() if value.requires_grad}
    initial = {name: value.detach().clone() for name, value in model.named_parameters() if name in trainable_names}
    model.to("cuda").eval()
    optimizer = torch.optim.AdamW([value for value in model.parameters() if value.requires_grad], lr=3e-5, weight_decay=0.0001)
    logs = []; started = time.perf_counter(); peak_rss = 0; min_available = psutil.virtual_memory().available
    torch.cuda.reset_peak_memory_stats(); write(OUT / "status.json", {"status": "training", "steps": 0})
    for job in protocol["schedule"]:
        row = protocol["training"][job["training_index"]]
        x = gray(Path(row["clean_path"] if job["negative"] else row["degraded_path"]))
        y = np.zeros_like(x, dtype=np.float32) if job["negative"] else alpha(DATA / row["alpha_path"])
        x = np.rot90(x, job["rotate"]); y = np.rot90(y, job["rotate"])
        if job["flip"]: x = np.fliplr(x); y = np.fliplr(y)
        if job["invert"]: x = 255 - x
        xt = torch.from_numpy(x.copy()).float()[None, None].to("cuda") / 127.5 - 1
        yt = torch.from_numpy(y.copy()).float()[None, None].to("cuda")
        xt = F.interpolate(xt, (256, 256), mode="bilinear", align_corners=False)
        yt = F.interpolate(yt, (256, 256), mode="area")
        optimizer.zero_grad(set_to_none=True)
        logits = model(xt).float(); probability = logits.sigmoid()
        soft_bce = F.binary_cross_entropy_with_logits(logits, yt)
        weighted_l1 = (torch.abs(probability - yt) * (1 + 3 * yt)).mean()
        grad = F.l1_loss(probability[:, :, :, 1:] - probability[:, :, :, :-1], yt[:, :, :, 1:] - yt[:, :, :, :-1]) + F.l1_loss(probability[:, :, 1:, :] - probability[:, :, :-1, :], yt[:, :, 1:, :] - yt[:, :, :-1, :])
        loss = soft_bce + weighted_l1 + 0.1 * grad
        if not torch.isfinite(loss): raise RuntimeError("Non-finite loss")
        loss.backward(); norm = torch.nn.utils.clip_grad_norm_([value for value in model.parameters() if value.requires_grad], 1.0, error_if_nonfinite=True); optimizer.step()
        peak_rss = max(peak_rss, psutil.Process().memory_info().rss); min_available = min(min_available, psutil.virtual_memory().available)
        logs.append({"step": job["step"], "sample_id": row["sample_id"], "negative": job["negative"], "loss": float(loss.detach()), "soft_bce": float(soft_bce.detach()), "weighted_l1": float(weighted_l1.detach()), "gradient": float(grad.detach()), "grad_norm": float(norm)})
        if job["step"] == 1 or job["step"] % 25 == 0:
            write(OUT / "training_log.json", logs); write(OUT / "status.json", {"status": "training", "steps": job["step"]}); print(f"[{job['step']}/{STEPS}] loss={float(loss):.4f}", flush=True)
    torch.cuda.synchronize(); elapsed = time.perf_counter() - started
    model.cpu(); tuned = {name: value.detach().cpu().clone() for name, value in model.named_parameters() if name in trainable_names}
    delta = sum(float((tuned[name] - initial[name]).square().sum()) for name in trainable_names) ** 0.5
    checkpoint = OUT / "alpha_decoder_step300.pt"
    torch.save({"trainable_state": tuned, "base_sha256": provenance["weights_sha256"], "protocol_sha256": sha(OUT / "protocol.json"), "steps": STEPS}, checkpoint)
    runtime = {"seconds": elapsed, "steps": STEPS, "checkpoint": str(checkpoint), "checkpoint_sha256": sha(checkpoint), "parameter_delta_l2": delta, "peak_gpu_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30, "peak_gpu_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30, "peak_rss_GiB": peak_rss / 2**30, "min_available_ram_GiB": min_available / 2**30, "downloads": 0}
    write(OUT / "training_log.json", logs); write(OUT / "training_runtime.json", runtime); write(OUT / "status.json", {"status": "trained", "steps": STEPS}); print(json.dumps(runtime, indent=2), flush=True)


def evaluate() -> None:
    protocol = read(OUT / "protocol.json"); verify(protocol)
    assert read(OUT / "status.json")["status"] == "trained"
    runtime = read(OUT / "training_runtime.json"); assert sha(Path(runtime["checkpoint"])) == runtime["checkpoint_sha256"]
    detector._load_model.cache_clear(); model, provenance = detector._load_model(); model.cpu().float().eval().requires_grad_(False)
    parameters = dict(model.named_parameters()); base_state = {name: parameters[name].detach().clone() for name in torch.load(runtime["checkpoint"], map_location="cpu", weights_only=True)["trainable_state"]}
    binary_checkpoint = torch.load(BINARY_RUN / "decoder_step300.pt", map_location="cpu", weights_only=True)
    alpha_checkpoint = torch.load(runtime["checkpoint"], map_location="cpu", weights_only=True)
    assert binary_checkpoint["base_sha256"] == alpha_checkpoint["base_sha256"] == provenance["weights_sha256"]
    states = {"base": base_state, "binary": binary_checkpoint["trainable_state"], "alpha": alpha_checkpoint["trainable_state"]}
    (OUT / "probabilities").mkdir(); records = []
    for index, row in enumerate(protocol["evaluation"], 1):
        image = gray(Path(row["degraded_path"])); target = alpha(DATA / row["alpha_path"]); outputs = {}
        for arm, state in states.items():
            with torch.no_grad():
                for name, value in state.items(): parameters[name].copy_(value)
            outputs[arm] = predict(model, image)
        path = OUT / "probabilities" / f"{row['sample_id']}.npz"; np.savez_compressed(path, **outputs)
        records.append({"sample_id": row["sample_id"], "source_id": row["source_id"], "split": row["split"], "level": row["level"], "probability_path": str(path), "target_alpha_path": str(DATA / row["alpha_path"]), "metrics": {arm: alpha_metrics(value, target) for arm, value in outputs.items()}})
        print(f"[{index}/{len(protocol['evaluation'])}] {row['sample_id']}", flush=True)
    write(OUT / "records.json", records)
    summary = {}
    for split in ("validation", "test"):
        summary[split] = {}
        for level in ("light", "medium", "heavy", "all"):
            group = [record for record in records if record["split"] == split and (level == "all" or record["level"] == level)]
            summary[split][level] = {}
            for arm in states:
                summary[split][level][arm] = {"sources": len({record["source_id"] for record in group})}
                for metric in ("mae", "mse", "support_mae", "background_mean", "pearson"):
                    values = [record["metrics"][arm][metric] for record in group if record["metrics"][arm][metric] is not None]
                    summary[split][level][arm]["mean_" + metric] = float(np.mean(values))

    restoration = []
    for row in protocol["evaluation"]:
        if row["split"] != "test" or row["level"] != "medium": continue
        sample_id = row["sample_id"]
        clean = np.asarray(Image.open(row["clean_path"]).convert("RGB"), dtype=np.uint8)
        degraded = np.asarray(Image.open(row["degraded_path"]).convert("RGB"), dtype=np.float32)
        mask = np.asarray(Image.open(DATA / row["mask_path"]).convert("L")) >= 128
        generated = np.asarray(Image.open(RESTORE_RUN / "predictions" / f"{sample_id}_s40_hard.png").convert("RGB"), dtype=np.float32)
        with np.load(OUT / "probabilities" / f"{sample_id}.npz") as values:
            alphas = {arm: values[arm].copy() for arm in states}
        alphas["oracle"] = alpha(DATA / row["alpha_path"])
        inputs = {"input": degraded.astype(np.uint8)}
        for arm, matte in alphas.items():
            inputs[arm] = np.clip(generated * matte[..., None] + degraded * (1 - matte[..., None]), 0, 255).round().astype(np.uint8)
        for arm, output in inputs.items(): restoration.append({"sample_id": sample_id, "arm": arm, **restoration_metrics(clean, output, mask)})
    restoration_summary = {}
    for arm in ("input", "base", "binary", "alpha", "oracle"):
        values = [row for row in restoration if row["arm"] == arm]
        restoration_summary[arm] = {"n_sources": len(values), **{"mean_" + key: float(np.mean([row[key] for row in values])) for key in ("psnr_db", "ssim", "masked_mse")}, "better_than_input": sum(row["masked_mse"] < next(item["masked_mse"] for item in restoration if item["sample_id"] == row["sample_id"] and item["arm"] == "input") for row in values)}
    result = {"status": "complete", "alpha_summary": summary, "restoration_medium_test": restoration_summary, "limitations": protocol["limits"]}
    write(OUT / "summary.json", result); write(OUT / "restoration_records.json", restoration); write(OUT / "audit.json", {"status": "passed", "records": len(records), "protocol_sha256": sha(OUT / "protocol.json"), "summary_sha256": sha(OUT / "summary.json")}); write(OUT / "status.json", {"status": "complete"})
    print(json.dumps({"test_all": summary["test"]["all"], "restoration": restoration_summary}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("action", choices=("prepare", "train", "evaluate")); {"prepare": prepare, "train": train, "evaluate": evaluate}[parser.parse_args().action]()
