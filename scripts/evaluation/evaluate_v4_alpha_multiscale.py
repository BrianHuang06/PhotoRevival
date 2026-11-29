"""Evaluate low, high, and fused inference scales for the best single alpha regressor."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/training"))
sys.path.insert(0, str(ROOT / "scripts/evaluation"))
from photo_revival import learned_scratch_detection as detector
from train_v4_alpha_regressor import alpha, alpha_metrics, gray, sha
from pilot_v4_writeback_strength import metrics as restoration_metrics


DATA = ROOT / "data/work/clean_texture_scratch_v4_unfiltered_random"
ALPHA_RUN = ROOT / "artifacts/evaluations/v4_alpha_regression_fp32_20260917"
RESTORE_RUN = ROOT / "artifacts/evaluations/v4_writeback_strength_pilot_20260917"
OUT = ROOT / "artifacts/evaluations/v4_alpha_multiscale_20260918"


def read(path: Path): return json.loads(path.read_text(encoding="utf-8"))
def write(path: Path, value): path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def predict_once(model, image: np.ndarray, min_target: int, max_target: int) -> np.ndarray:
    height, width = image.shape
    scale = min(min_target / min(height, width), max_target / max(height, width))
    target_height = max(32, round(height * scale / 16) * 16); target_width = max(32, round(width * scale / 16) * 16)
    tensor = F.interpolate(torch.from_numpy(image.copy()).float()[None, None] / 127.5 - 1, (target_height, target_width), mode="bilinear", align_corners=False)
    with torch.inference_mode(): probability = torch.sigmoid(model(tensor))[0, 0].numpy()
    return cv2.resize(probability, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def predict(model, image: np.ndarray, min_target: int, max_target: int) -> np.ndarray:
    return np.maximum(predict_once(model, image, min_target, max_target), predict_once(model, 255 - image, min_target, max_target))


def main() -> None:
    if OUT.exists(): raise RuntimeError(f"Preserve existing experiment: {OUT}")
    OUT.mkdir(parents=True); (OUT / "probabilities").mkdir()
    alpha_protocol = read(ALPHA_RUN / "protocol.json"); alpha_records = read(ALPHA_RUN / "records.json"); alpha_lookup = {row["sample_id"]: row for row in alpha_records}
    checkpoint_path = ALPHA_RUN / "alpha_decoder_step300.pt"
    protocol = {"experiment": OUT.name, "model": str(checkpoint_path), "variants": {"low": "existing min-side 256/max-side 512", "high": "min-side 512/max-side 1024", "mean": "arithmetic mean of low and high", "max": "per-pixel maximum of low and high"}, "selection": "lowest pooled validation alpha MSE; test unused", "evaluation": alpha_protocol["evaluation"], "dependencies": {str(path): sha(path) for path in [Path(__file__), checkpoint_path, ALPHA_RUN / "records.json", ALPHA_RUN / "protocol.json"]}, "limitations": ["five validation and five test sources", "shared texture pool", "high scale increases inference cost"]}
    write(OUT / "protocol.json", protocol)
    detector._load_model.cache_clear(); model, provenance = detector._load_model(); checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True); assert checkpoint["base_sha256"] == provenance["weights_sha256"]
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in checkpoint["trainable_state"].items(): parameters[name].copy_(value)
    model.cpu().float().eval().requires_grad_(False); records = []
    for index, row in enumerate(protocol["evaluation"], 1):
        image = gray(Path(row["degraded_path"])); target = alpha(DATA / row["alpha_path"])
        with np.load(alpha_lookup[row["sample_id"]]["probability_path"]) as values: low = values["alpha"].copy()
        high = predict(model, image, 512, 1024); variants = {"low": low, "high": high, "mean": (low + high) / 2, "max": np.maximum(low, high)}
        path = OUT / "probabilities" / f"{row['sample_id']}.npz"; np.savez_compressed(path, **variants)
        records.append({"sample_id": row["sample_id"], "source_id": row["source_id"], "split": row["split"], "level": row["level"], "probability_path": str(path), "metrics": {name: alpha_metrics(value, target) for name, value in variants.items()}})
        print(f"[{index}/{len(protocol['evaluation'])}] {row['sample_id']}", flush=True)
    summary = {}
    for split in ("validation", "test"):
        summary[split] = {}
        for variant in ("low", "high", "mean", "max"):
            values = [row["metrics"][variant] for row in records if row["split"] == split]
            summary[split][variant] = {"sources": len({row["source_id"] for row in records if row["split"] == split}), **{"mean_" + metric: float(np.mean([value[metric] for value in values if value[metric] is not None])) for metric in ("mae", "mse", "support_mae", "background_mean", "pearson")}}
    selected = min(("low", "high", "mean", "max"), key=lambda variant: summary["validation"][variant]["mean_mse"])
    restoration = []
    rows_by_id = {row["sample_id"]: row for row in protocol["evaluation"]}
    for record in records:
        if record["split"] != "test" or record["level"] != "medium": continue
        row = rows_by_id[record["sample_id"]]; sample_id = record["sample_id"]
        clean = np.asarray(Image.open(row["clean_path"]).convert("RGB"), dtype=np.uint8); degraded = np.asarray(Image.open(row["degraded_path"]).convert("RGB"), dtype=np.float32); mask = np.asarray(Image.open(DATA / row["mask_path"]).convert("L")) >= 128; generated = np.asarray(Image.open(RESTORE_RUN / "predictions" / f"{sample_id}_s40_hard.png").convert("RGB"), dtype=np.float32)
        with np.load(record["probability_path"]) as values: mattes = {name: values[name].copy() for name in values.files}
        outputs = {"input": degraded.astype(np.uint8), **{name: np.clip(generated * matte[..., None] + degraded * (1 - matte[..., None]), 0, 255).round().astype(np.uint8) for name, matte in mattes.items()}, "oracle": np.clip(generated * alpha(DATA / row["alpha_path"])[..., None] + degraded * (1 - alpha(DATA / row["alpha_path"])[..., None]), 0, 255).round().astype(np.uint8)}
        for name, output in outputs.items(): restoration.append({"sample_id": sample_id, "variant": name, **restoration_metrics(clean, output, mask)})
    restoration_summary = {}
    for variant in ("input", "low", "high", "mean", "max", "oracle"):
        values = [row for row in restoration if row["variant"] == variant]; restoration_summary[variant] = {"n_sources": len(values), **{"mean_" + metric: float(np.mean([row[metric] for row in values])) for metric in ("psnr_db", "ssim", "masked_mse")}, "better_than_input": sum(row["masked_mse"] < next(item["masked_mse"] for item in restoration if item["sample_id"] == row["sample_id"] and item["variant"] == "input") for row in values)}
    result = {"status": "complete", "selected_on_validation": selected, "alpha_summary": summary, "restoration_medium_test": restoration_summary, "limitations": protocol["limitations"]}
    write(OUT / "records.json", records); write(OUT / "restoration_records.json", restoration); write(OUT / "summary.json", result); write(OUT / "audit.json", {"status": "passed", "selected": selected, "summary_sha256": sha(OUT / "summary.json")}); print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__": main()
