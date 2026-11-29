"""CPU-only reproducible audit; no model weights, training, or dataset edits."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageFilter
from diffusers import DDPMScheduler, StableDiffusionXLInpaintPipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from photo_revival.spatial_lora import resize_binary_mask
from photo_revival.training.common import min_snr_weight
from photo_revival.training.config import TrainingConfig
from photo_revival.training.lora_trainer import _mask_tensor, _training_loss
from photo_revival.two_stage_restoration import TwoStageRestorationPipeline as Pipeline

OUT = ROOT / "artifacts/evaluations/code_formula_audit_20260921"
PREVIOUS = ROOT / "artifacts/evaluations/combined_oracle_repair_20260920"


def inference_mask(mask):
    """Execute installed Diffusers method without constructing/loading a model."""
    height, width = mask.shape[-2:]
    result, _ = StableDiffusionXLInpaintPipeline.prepare_mask_latents(
        SimpleNamespace(vae_scale_factor=8), mask,
        torch.zeros(1, 4, height // 8, width // 8),
        1, height, width, torch.float32, "cpu", None, False,
    )
    return result


def contrast(mask):
    size = (mask.shape[-2] // 8, mask.shape[-1] // 8)
    trained = resize_binary_mask(mask, size)
    inferred = inference_mask(mask)
    return {
        "max_pool_coverage": float(trained.mean()),
        "inference_nearest_coverage": float(inferred.mean()),
        "disagreement_fraction": float((trained != inferred).float().mean()),
        "max_pool_positive_cells": int(trained.sum()),
        "inference_positive_cells": int(inferred.sum()),
    }


def formula_checks():
    checks = {}
    scheduler = DDPMScheduler(num_train_timesteps=1000, beta_start=.00085,
                             beta_end=.012, beta_schedule="scaled_linear")
    t = torch.tensor([0, 250, 999])
    a = scheduler.alphas_cumprod[t].double()
    for kind in ("epsilon", "v_prediction"):
        scheduler.register_to_config(prediction_type=kind)
        actual = min_snr_weight(scheduler, t, 5).double()
        snr = a / (1 - a)
        expected = torch.minimum(snr, torch.full_like(snr, 5)) / (snr + (kind == "v_prediction"))
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-7)
        checks[f"min_snr_{kind}_max_error"] = float((actual - expected).abs().max())
    scheduler.register_to_config(prediction_type="epsilon")
    gen = torch.Generator().manual_seed(927)
    clean = torch.randn(3, 4, 5, 5, generator=gen)
    noise = torch.randn(3, 4, 5, 5, generator=gen)
    zt = scheduler.add_noise(clean, noise, t)
    alpha = a.float().reshape(-1, 1, 1, 1)
    expected_zt = alpha.sqrt() * clean + (1 - alpha).sqrt() * noise
    torch.testing.assert_close(zt, expected_zt)
    recovered = (zt - (1 - alpha).sqrt() * noise) / alpha.sqrt()
    torch.testing.assert_close(recovered, clean, atol=1e-5, rtol=1e-5)
    checks["epsilon_reconstruction_max_error"] = float((recovered - clean).abs().max())
    prediction = torch.randn(3, 4, 5, 5, generator=gen, requires_grad=True)
    mask = torch.zeros(3, 1, 5, 5)
    mask[0, 0, 2, 2] = 1
    mask[1, 0, 1:4, 1:4] = 1
    mask[2] = 1  # no context ring
    config = TrainingConfig(mask_normalized_loss=True, mask_context_weight=.05, snr_gamma=0)
    loss, _ = _training_loss(prediction, noise, zt, torch.zeros(3, 3, 5, 5),
                            t, scheduler, None, 1, config, None, mask)
    # Independent coordinate enumeration, no pooling helper or loss reuse.
    err = (prediction.detach().double().numpy() - noise.double().numpy()) ** 2
    manual = []
    for b in range(3):
        pixels = {(y, x) for y in range(5) for x in range(5) if mask[b, 0, y, x]}
        ring = {(y+dy, x+dx) for y, x in pixels for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                if 0 <= y+dy < 5 and 0 <= x+dx < 5} - pixels
        damage = np.mean([err[b, :, y, x].mean() for y, x in pixels])
        context = np.mean([err[b, :, y, x].mean() for y, x in ring]) if ring else 0
        manual.append(damage + .05 * context)
    assert abs(float(loss.detach()) - float(np.mean(manual))) < 1e-6
    loss.backward()
    assert torch.isfinite(prediction.grad).all()
    checks["region_loss_independent_max_error"] = abs(float(loss.detach()) - float(np.mean(manual)))
    # Compositing alpha is NOT an inverse-degradation weight, even with perfect generation.
    c, texture, alpha_value = 100., 200., .2
    d = (1-alpha_value)*c + alpha_value*texture
    blend = alpha_value*c + (1-alpha_value)*d
    assert d == 120 and blend == 116
    checks["alpha_counterexample"] = dict(clean=c, texture=texture, alpha=alpha_value,
                                           degraded=d, perfect_generated=c, alpha_writeback=blend)
    thin = torch.zeros(1, 1, 256, 256)
    thin[:, :, :, 1] = 1
    checks["one_pixel_vertical_line"] = contrast(thin)
    return checks


def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"device": "cpu", "weights_loaded": False, "formulas": formula_checks()}
    suite = unittest.TestSuite()
    for pattern in ("test_training_loss.py", "test_spatial_lora.py", "test_restoration_pipeline.py"):
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern=pattern))
    with (OUT / "tests.txt").open("w", encoding="utf-8") as handle:
        tests = unittest.TextTestRunner(stream=handle, verbosity=2).run(suite)
    result["tests"] = dict(run=tests.testsRun, failures=len(tests.failures), errors=len(tests.errors), skipped=len(tests.skipped))
    assert tests.wasSuccessful()
    with (ROOT / "data/work/combined_damage_v1/paired_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == "validation"]
    details = []
    coverage = {}
    for row in rows:
        path = ROOT / row["mask_path"]
        train_size = _mask_tensor(path, 256, "cpu").float()
        with Image.open(path) as original:
            mask = original.convert("L")
        coverage[row["record_id"]] = float((np.asarray(mask) > 0).mean())
        w, h = mask.size
        x0, y0, x1, y1 = mask.getbbox()
        margin = math.ceil(32 * max(w, h) / 512)
        box = (max(0, x0-margin), max(0, y0-margin), min(w, x1+margin), min(h, y1+margin))
        radius = math.ceil(4 * max(w, h) / 512)
        expanded = mask.filter(ImageFilter.MaxFilter(2*radius+1)).crop(box)
        work, fitted = Pipeline._prepare_working_image(Image.new("RGB", expanded.size), 1024)
        generation = Pipeline._mask_to_working(expanded, fitted, work.size)
        tensor = torch.from_numpy(np.array(generation, dtype=np.float32) / 255)[None, None]
        details.append(dict(record_id=row["record_id"], dataset=row["source_dataset"],
                            same_256_input=contrast(train_size), same_1024_generation_input=contrast(tensor)))
    result["mask_comparison"] = {}
    for domain in sorted({r["dataset"] for r in details}):
        selected = [r for r in details if r["dataset"] == domain]
        result["mask_comparison"][domain] = {"pairs": len(selected)}
        for path in ("same_256_input", "same_1024_generation_input"):
            result["mask_comparison"][domain][path] = {
                k: float(np.mean([r[path][k] for r in selected]))
                for k in ("max_pool_coverage", "inference_nearest_coverage", "disagreement_fraction")}
    records = json.loads((PREVIOUS / "records.json").read_text(encoding="utf-8"))
    # Independent metric identities for every output; no pixel inference repeated.
    mse_errors, psnr_errors = [], []
    grouped = defaultdict(list)
    for record in records:
        s = record["scores"]
        mse_errors.append(abs(s["mse"] - coverage[record["record_id"]] * s["masked_mse"]))
        if s["mse"] > 0:
            psnr_errors.append(abs(s["psnr_db"] - 10*math.log10(255**2 / s["mse"])))
        grouped[record["dataset"], record["variant"]].append(s["masked_mse"])
    result["metric_identities"] = dict(records=len(records),
        max_full_mse_minus_coverage_times_mask_mse=max(mse_errors), max_psnr_error=max(psnr_errors),
        zero_mse_records=sum(r["scores"]["mse"] == 0 for r in records))
    assert max(mse_errors) < 1e-8 and max(psnr_errors) < 1e-10
    result["lora_reduction_percent"] = {
        ds: 100*(1 - np.mean(grouped[ds, "lora_hard"]) / np.mean(grouped[ds, "base_hard"]))
        for ds in sorted({r["dataset"] for r in records})}
    dependencies = [Path(__file__), ROOT / "src/photo_revival/training/lora_trainer.py",
                    ROOT / "src/photo_revival/training/common.py", ROOT / "src/photo_revival/spatial_lora.py",
                    ROOT / ".venv/Lib/site-packages/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl_inpaint.py"]
    result["source_hashes"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in dependencies}
    (OUT / "mask_details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    (OUT / "audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
