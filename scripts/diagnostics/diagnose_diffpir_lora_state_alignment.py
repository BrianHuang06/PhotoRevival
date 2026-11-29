"""Read-only state audit for the frozen DiffPIR LoRA feasibility study.

Runs the unchanged inference backend with a forward pre-hook. This records
statistics, never model outputs or image predictions, and never opens test rows.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/evaluation"))
from diffpir_screen_backend import DiffPIR, WEIGHT  # noqa: E402

FROZEN = ROOT / "artifacts/evaluations/diffpir_lora_feasibility_20261007"
OUT = ROOT / "artifacts/evaluations/diffpir_lora_state_alignment_20261007"
SEED = 42


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def selected_dev_rows() -> list[dict]:
    protocol = json.loads((FROZEN / "evaluation_protocol.json").read_text(encoding="utf-8"))
    rows = protocol["dev"]
    # Six predeclared source-level examples, alternating severity; no score lookup.
    source_ids = sorted({row["source_id"] for row in rows})[:6]
    levels = ("light", "medium", "heavy", "light", "medium", "heavy")
    chosen = []
    for source_id, level in zip(source_ids, levels):
        matches = [row for row in rows if row["source_id"] == source_id and row["level"] == level]
        if len(matches) != 1:
            raise ValueError(f"Expected one {source_id}/{level} development row")
        chosen.append(matches[0])
    return chosen


def region_stats(values, region) -> dict:
    import torch

    selected = values[region.expand_as(values)]
    if not selected.numel():
        raise ValueError("Empty region")
    selected = selected.float()
    return {
        "mean": float(selected.mean().item()),
        "std": float(selected.std(unbiased=False).item()),
        "rms": float(torch.sqrt(selected.square().mean()).item()),
        "mean_abs": float(selected.abs().mean().item()),
    }


def main() -> None:
    import psutil
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is needed to reproduce the unchanged inference loop")
    if (OUT / "state_audit.json").exists():
        raise FileExistsError("State audit already exists; refusing to repeat inference")
    OUT.mkdir(parents=True, exist_ok=True)
    selected = selected_dev_rows()
    model = DiffPIR()
    results = []
    try:
        for row in selected:
            box = tuple(row["crop_box"])
            with Image.open(ROOT / row["clean_path"]) as image:
                clean_image = image.convert("RGB").crop(box)
            with Image.open(ROOT / row["degraded_path"]) as image:
                damaged_image = image.convert("RGB").crop(box)
            with Image.open(ROOT / row["mask_path"]) as image:
                support_image = image.convert("L").crop(box)
            if clean_image.size != damaged_image.size or clean_image.size != support_image.size:
                raise ValueError("Crop geometry mismatch")
            if clean_image.size != (384, 384):
                raise ValueError("Frozen crop is not 384 square")
            clean_u8 = np.asarray(clean_image)
            damage_u8 = np.asarray(damaged_image)
            hole_u8 = np.asarray(support_image) > 0
            if not np.array_equal(clean_u8[~hole_u8], damage_u8[~hole_u8]):
                raise ValueError("Saved pair changed outside its mask")
            if not hole_u8.any() or hole_u8.all():
                raise ValueError("Need both known and missing pixels")
            x0 = torch.from_numpy(np.ascontiguousarray(clean_u8.transpose(2, 0, 1)))
            x0 = x0.cuda().unsqueeze(0).float() / 127.5 - 1
            hole = torch.from_numpy(hole_u8.copy()).cuda()[None, None]
            known = ~hole
            generator = torch.Generator(device="cuda").manual_seed(20261007 + len(results))
            records = []

            def capture(module, args):
                x, t = args[:2]
                step = int(t.item())
                if len(records) >= 20:
                    raise ValueError("Unexpected extra model call")
                if not torch.isfinite(x).all():
                    raise ValueError("Nonfinite model input")
                # The synthetic state uses the frozen masked training equation
                # at the very same t and crop, with an isolated RNG stream.
                with torch.no_grad():
                    noise = torch.randn(x0.shape, device="cuda", generator=generator)
                    replacement = torch.randn(x0.shape, device="cuda", generator=generator)
                    synthetic = model.diffusion.q_sample(x0, t, noise=noise)
                    synthetic = torch.where(hole, replacement, synthetic)
                    alpha = float(model.diffusion.sqrt_alphas_cumprod[step])
                    beta = float(model.diffusion.sqrt_one_minus_alphas_cumprod[step])
                    actual_epsilon_target = (x - alpha * x0) / beta
                    synthetic_epsilon_target = (synthetic - alpha * x0) / beta
                    records.append({
                        "call": len(records), "timestep": step,
                        "actual_hole": region_stats(x, hole),
                        "training_equation_hole": region_stats(synthetic, hole),
                        "actual_known": region_stats(x, known),
                        "training_equation_known": region_stats(synthetic, known),
                        "actual_target_epsilon_hole_rms": region_stats(actual_epsilon_target, hole)["rms"],
                        "training_target_epsilon_hole_rms": region_stats(synthetic_epsilon_target, hole)["rms"],
                    })

            hook = model.model.register_forward_pre_hook(capture)
            try:
                _, run_stats = model.infer(
                    damaged_image, support_image, SEED,
                    lambda: {"ram_available_GiB": psutil.virtual_memory().available / 2**30,
                             "driver_gpu_MiB": 0},
                )
            finally:
                hook.remove()
            if len(records) != 20:
                raise ValueError(f"Expected 20 model calls, received {len(records)}")
            results.append({
                "record_id": row["record_id"], "source_id": row["source_id"],
                "level": row["level"], "crop_box": list(box),
                "mask_fraction": float(hole_u8.mean()),
                "seconds": run_stats["seconds"], "steps": records,
            })
            print(json.dumps({"completed": len(results), "total": len(selected),
                              "record_id": row["record_id"], "seconds": round(run_stats["seconds"], 2)}), flush=True)
    finally:
        model.close()

    first_steps = [record["timestep"] for record in results[0]["steps"]]
    if any([record["timestep"] for record in result["steps"]] != first_steps for result in results):
        raise ValueError("Timestep schedule differed across selected images")
    training_steps = [20, 799]
    audit = {
        "created_at": datetime.now().astimezone().isoformat(),
        "purpose": "Mechanism check only; not a restoration quality evaluation",
        "selection": "First six sorted dev source IDs, levels light/medium/heavy repeated twice; no score-based choice",
        "seed": SEED, "dev_only": True, "test_opened": False,
        "backend_sha256": digest(ROOT / "scripts/evaluation/diffpir_screen_backend.py"),
        "trainer_sha256": digest(ROOT / "scripts/training/train_diffpir_lora_control.py"),
        "protocol_sha256": digest(FROZEN / "evaluation_protocol.json"),
        "base_weight_sha256": digest(WEIGHT),
        "train_timestep_support_inclusive": training_steps,
        "inference_timesteps": first_steps,
        "inference_calls_outside_train_timestep_support": sum(t < 20 or t > 799 for t in first_steps),
        "inference_unique_timestep_count": len(set(first_steps)),
        "sample_count": len(results), "samples": results,
    }
    path = OUT / "state_audit.json"
    path.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": "complete", "path": str(path),
                      "inference_timesteps": first_steps,
                      "outside_train_support": audit["inference_calls_outside_train_timestep_support"]}), flush=True)


if __name__ == "__main__":
    main()
