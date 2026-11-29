"""Frozen two-arm DiffPIR LoRA study on existing v3 pairs; no new damage.

Arms share rank, optimizer steps, train split and base weights. `plain` trains
ordinary clean-photo denoising. `masked` samples synthetic diffusion states
with the recorded damaged region hidden and optimizes the clean target there.
The saved degraded pixels are used only to verify the exact known context;
hard-mask DiffPIR inference does not read pixels inside the hole.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/evaluation"),
                str(ROOT / "third_party/diffpir_official")]
OUT = ROOT / "artifacts/evaluations/diffpir_lora_feasibility_20261007"
MANIFEST = OUT / "manifest.csv"
SEED = 20261007
RANK = 4
ALPHA = 4.0
STEPS = 1203
LR = 1e-4
SIDE = 256
CHECKPOINT_INTERVAL = 100


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def put_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def choose(rows: list[dict], step: int) -> dict:
    epoch, offset = divmod(step, len(rows))
    permutation = list(range(len(rows)))
    random.Random(SEED + epoch).shuffle(permutation)
    return rows[permutation[offset]]


def load_pair(row: dict, arm: str):
    import numpy as np
    import torch
    from PIL import Image
    with Image.open(row["clean_path"]) as image:
        clean = np.asarray(image.convert("RGB").resize((SIDE, SIDE), Image.Resampling.LANCZOS)).copy()
    x0 = torch.from_numpy(clean).permute(2, 0, 1).unsqueeze(0).cuda().float() / 127.5 - 1
    if arm == "plain":
        return x0, None
    # Check at native 512 resolution before any interpolation. The user-supplied
    # saved pair is only read; neither scratch texture nor photo is regenerated.
    with Image.open(row["clean_path"]) as image:
        native_clean = np.asarray(image.convert("RGB"))
    with Image.open(row["degraded_path"]) as image:
        native_degraded = np.asarray(image.convert("RGB"))
    with Image.open(row["mask_path"]) as image:
        native_mask = np.asarray(image.convert("L")) > 0
        mask = np.asarray(image.resize((SIDE, SIDE), Image.Resampling.NEAREST).convert("L")) > 0
    if native_clean.shape != native_degraded.shape or native_mask.shape != native_clean.shape[:2]:
        raise ValueError(f"Pair geometry differs: {row['sample_id']}")
    if not np.array_equal(native_clean[~native_mask], native_degraded[~native_mask]):
        raise ValueError(f"Known pixels differ outside mask: {row['sample_id']}")
    m = torch.from_numpy(mask.copy()).unsqueeze(0).unsqueeze(0).cuda().float()
    return x0, m


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("plain", "masked"), required=True)
    args = parser.parse_args()
    import psutil
    import torch
    from guided_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults, args_to_dict
    from diffpir_screen_backend import official_functions, WEIGHT
    from photo_revival.diffpir_lora import (adapter_state_dict, inject_attention_lora,
                                            enable_resblock_checkpointing, load_adapter_state_dict)

    arm_dir = OUT / args.arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    lock = arm_dir / "running.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"Training already active or lock needs investigation: {lock}") from exc
    os.close(fd)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        if psutil.virtual_memory().available < 8 * 2**30:
            raise RuntimeError("Available system RAM below 8 GiB")
        if shutil.disk_usage(OUT).free < 10 * 2**30:
            raise RuntimeError("Free disk below 10 GiB")
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(.9, 0)
        with MANIFEST.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if r["split"] == "train"]
        if len(rows) != STEPS:
            raise ValueError(f"Frozen train rows changed: {len(rows)}")
        if args.arm == "plain":
            rows = list({r["content_group"]: r for r in rows}.values())
        rows.sort(key=lambda row: row["sample_id"])
        contract = {
            "arm": args.arm, "base_weight_sha256": digest(WEIGHT),
            "manifest_sha256": digest(MANIFEST), "rank": RANK, "alpha": ALPHA,
            "trainer_sha256": digest(Path(__file__)),
            "adapter_code_sha256": digest(ROOT / "src/photo_revival/diffpir_lora.py"),
            "steps": STEPS, "learning_rate": LR, "side": SIDE, "batch_size": 1,
            "seed": SEED, "row_count": len(rows), "dtype": "float32",
            "timestep_range": [20, 799],
            "objective": ("ordinary clean-photo epsilon MSE" if args.arm == "plain" else
                          "masked diffusion state; 0.8 masked and 0.2 full epsilon MSE"),
            "review_status": "assistant_visual; pilot training only",
        }
        contract_path = arm_dir / "contract.json"
        if contract_path.exists():
            if json.loads(contract_path.read_text(encoding="utf-8")) != contract:
                raise ValueError("Frozen training contract changed")
        else:
            put_json(contract_path, contract)

        backend_args = official_functions(torch).create_argparser(dict(
            model_path=str(WEIGHT), num_channels=256, num_res_blocks=2,
            attention_resolutions="8,16,32")).parse_args([])
        model, diffusion = create_model_and_diffusion(
            **args_to_dict(backend_args, model_and_diffusion_defaults().keys()))
        state = torch.load(WEIGHT, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        model.requires_grad_(False).eval().cuda()
        assert diffusion.model_mean_type.name == "EPSILON" and diffusion.num_timesteps == 1000
        adapter = inject_attention_lora(model, RANK, ALPHA)
        if adapter["trainable_parameters"] != 331776:
            raise ValueError("LoRA target set changed")
        # Vendor's checkpoint helper does not accept frozen parameters in its
        # backward, so use PyTorch's non-reentrant helper only while training.
        import guided_diffusion.unet as guided_unet
        from torch.utils.checkpoint import checkpoint as torch_checkpoint
        def train_checkpoint(func, inputs, params, flag):
            return torch_checkpoint(func, *inputs, use_reentrant=False) if flag else func(*inputs)
        guided_unet.checkpoint = train_checkpoint
        enable_resblock_checkpointing(model)
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=LR, weight_decay=0)
        checkpoint = arm_dir / "checkpoint.pt"
        start = 0
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["contract"] != contract:
                raise ValueError("Checkpoint contract mismatch")
            load_adapter_state_dict(model, saved["adapter"])
            opt.load_state_dict(saved["optimizer"])
            start = int(saved["next_step"])

        put_json(arm_dir / "status.json", {"status": "running", "next_step": start,
                                             "updated_at": datetime.now().astimezone().isoformat()})
        started = time.monotonic()
        for step in range(start, STEPS):
            sample = choose(rows, step)
            x0, mask = load_pair(sample, args.arm)
            t_value = random.Random(SEED * 7 + step).randrange(20, 800)
            t = torch.tensor([t_value], device="cuda", dtype=torch.long)
            generator = torch.Generator(device="cuda").manual_seed(SEED * 10000 + step)
            noise = torch.randn(x0.shape, device="cuda", generator=generator)
            xt = diffusion.q_sample(x0, t, noise=noise)
            if args.arm == "plain":
                x_in, target = xt, noise
            else:
                replacement = torch.randn(x0.shape, device="cuda", generator=generator)
                x_in = xt * (1 - mask) + replacement * mask
                sqrt_a = float(diffusion.sqrt_alphas_cumprod[t_value])
                sqrt_b = float(diffusion.sqrt_one_minus_alphas_cumprod[t_value])
                target = (x_in - sqrt_a * x0) / sqrt_b
            prediction = model(x_in, t)[:, :3]
            error = (prediction - target).square()
            if args.arm == "plain":
                loss = error.mean()
            else:
                damaged_loss = (error * mask).sum() / (mask.sum() * 3).clamp_min(1)
                loss = .8 * damaged_loss + .2 * error.mean()
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            if (step + 1) % 10 == 0 or step + 1 == STEPS:
                put_json(arm_dir / "progress.json", {
                    "next_step": step + 1, "total_steps": STEPS,
                    "last_sample": sample["sample_id"], "last_loss": float(loss.item()),
                    "elapsed_seconds": time.monotonic() - started,
                    "peak_gpu_GiB": torch.cuda.max_memory_allocated() / 2**30,
                    "updated_at": datetime.now().astimezone().isoformat(),
                })
            if (step + 1) % CHECKPOINT_INTERVAL == 0 or step + 1 == STEPS:
                payload = {"contract": contract, "adapter": adapter_state_dict(model),
                           "optimizer": opt.state_dict(), "next_step": step + 1}
                tmp = checkpoint.with_suffix(".tmp")
                torch.save(payload, tmp)
                os.replace(tmp, checkpoint)
        final = arm_dir / "adapter_final.pt"
        torch.save({"contract": contract, "adapter": adapter_state_dict(model)}, final)
        put_json(arm_dir / "status.json", {"status": "complete", "next_step": STEPS,
                                             "adapter_sha256": digest(final),
                                             "updated_at": datetime.now().astimezone().isoformat()})
        print(json.dumps({"arm": args.arm, "status": "complete", "steps": STEPS,
                          "adapter": str(final), "sha256": digest(final)}))
    except Exception as exc:
        put_json(arm_dir / "status.json", {"status": "failed", "error": repr(exc),
                                             "updated_at": datetime.now().astimezone().isoformat()})
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
