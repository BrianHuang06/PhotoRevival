"""Frozen small pilot: train rank-4 LoRA on actual frozen-DiffPIR states.

Only existing train images/masks are read. The old dev split is used once for
selection; independent test images are not opened by this program.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import time
import types
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/evaluation"),
                str(ROOT / "third_party/diffpir_official")]
PREVIOUS = ROOT / "artifacts/evaluations/diffpir_lora_feasibility_20261007"
OLD = ROOT / "artifacts/evaluations/diffusion_route_screen_20261007"
OUT = ROOT / "artifacts/evaluations/diffpir_lora_aligned_pilot_20261007"
MANIFEST = PREVIOUS / "manifest.csv"
PROTOCOL = OUT / "protocol.json"
SEED = 20261007
SOURCES_PER_LEVEL = 16
LEVELS = ("light", "medium", "heavy")
TIMESTEPS = (239, 205, 172, 141, 111, 82, 54, 26)
TRAIN_STEPS = 384
LR = 1e-4
SIDE = 256
METRICS = ("masked_mse", "masked_mae", "roi_ssim", "damaged_edge_mae")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def put(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def old_module():
    source = ROOT / "scripts/evaluation/compare_local1024_mask_lora_balanced.py"
    spec = importlib.util.spec_from_file_location("local1024_for_aligned_pilot", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_rows() -> list[dict]:
    with MANIFEST.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == "train"]
    if len(rows) != 1203:
        raise ValueError("Frozen train split changed")
    by_level = {level: [] for level in LEVELS}
    for row in rows:
        level = row["sample_id"].rsplit("_", 1)[-1]
        if level in by_level:
            by_level[level].append(row)
    used_sources = set()
    selected = []
    for level in LEVELS:
        ranked = sorted(by_level[level], key=lambda row:
                        (hashlib.sha256(f"{SEED}/{row['source_id']}".encode()).hexdigest(),
                         row["sample_id"]))
        count = 0
        for row in ranked:
            if row["source_id"] in used_sources:
                continue
            selected.append(row)
            used_sources.add(row["source_id"])
            count += 1
            if count == SOURCES_PER_LEVEL:
                break
        if count != SOURCES_PER_LEVEL:
            raise ValueError(f"Insufficient disjoint {level} sources")
    return selected


def prepare() -> None:
    from diffpir_screen_backend import WEIGHT

    previous = json.loads((PREVIOUS / "evaluation_protocol.json").read_text(encoding="utf-8"))
    if previous["manifest_sha256"] != digest(MANIFEST):
        raise ValueError("Original train manifest changed")
    selected = select_rows()
    if len(selected) != 48 or len({r["source_id"] for r in selected}) != 48:
        raise ValueError("Pilot selection is not 48 independent sources")
    protocol = {
        "name": "diffpir_lora_aligned_pilot_20261007", "status": "frozen",
        "created_at": datetime.now().astimezone().isoformat(),
        "purpose": "Pilot of trajectory-aligned states, not a final model comparison",
        "selection": "48 distinct train sources; 16 existing pairs each at light/medium/heavy, deterministic source hash order",
        "source_split": "train only", "sample_ids": [r["sample_id"] for r in selected],
        "source_ids": [r["source_id"] for r in selected],
        "manifest_sha256": digest(MANIFEST),
        "previous_protocol_sha256": digest(PREVIOUS / "evaluation_protocol.json"),
        "old_screen_records_sha256": digest(OLD / "records.json"),
        "training_script_sha256": digest(Path(__file__)),
        "backend_sha256": digest(ROOT / "scripts/evaluation/diffpir_screen_backend.py"),
        "adapter_code_sha256": digest(ROOT / "src/photo_revival/diffpir_lora.py"),
        "base_weight_sha256": digest(WEIGHT),
        "side": SIDE, "rank": 4, "alpha": 4.0, "train_steps": TRAIN_STEPS,
        "learning_rate": LR, "batch_size": 1, "seed": SEED,
        "cached_timesteps": list(TIMESTEPS),
        "state_source": "frozen author's 20-step DiffPIR loop at 256; eight late states before model call",
        "observation": "existing paired clean pixels outside exact saved mask; damaged pair verifies equality at native 512",
        "target": "epsilon implied by actual state and clean target",
        "loss": "0.8 masked epsilon MSE + 0.2 full epsilon MSE",
        "dev": "all 198 existing development pairs / 66 sources; seed 42; 384 local crop",
        "gate": "source-equal masked MSE strictly below frozen DiffPIR AND damaged-edge MAE no worse; otherwise stop",
        "test": "not accessed in pilot",
        "limitations": ["small 48-source train pilot", "assistant-reviewed synthetic clean photos",
                        "known exact mask", "256 train to 384 dev", "development outcomes previously observed"],
    }
    if PROTOCOL.exists():
        saved = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        protocol["created_at"] = saved["created_at"]
        if saved != protocol:
            raise ValueError("Pilot protocol already exists and differs")
    else:
        put(PROTOCOL, protocol)
    print(json.dumps({"status": "prepared", "sources": 48,
                      "states_expected": 48 * len(TIMESTEPS),
                      "protocol_sha256": digest(PROTOCOL)}), flush=True)


def verify_protocol() -> dict:
    from diffpir_screen_backend import WEIGHT

    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    checks = (("manifest_sha256", MANIFEST),
              ("previous_protocol_sha256", PREVIOUS / "evaluation_protocol.json"),
              ("old_screen_records_sha256", OLD / "records.json"),
              ("training_script_sha256", Path(__file__)),
              ("backend_sha256", ROOT / "scripts/evaluation/diffpir_screen_backend.py"),
              ("adapter_code_sha256", ROOT / "src/photo_revival/diffpir_lora.py"),
              ("base_weight_sha256", WEIGHT))
    for key, path in checks:
        if digest(path) != protocol[key]:
            raise ValueError(f"Frozen pilot dependency changed: {path}")
    selected = select_rows()
    if [r["sample_id"] for r in selected] != protocol["sample_ids"]:
        raise ValueError("Pilot sample selection changed")
    return protocol


def guard() -> dict:
    import psutil
    import torch

    ram = psutil.virtual_memory().available / 2**30
    disk = shutil.disk_usage(OUT).free / 2**30
    if ram < 8 or disk < 10:
        raise RuntimeError(f"Resources low: RAM {ram:.1f} GiB, disk {disk:.1f} GiB")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    return {"ram_available_GiB": ram, "disk_free_GiB": disk}


def load_pair(row):
    import numpy as np
    from PIL import Image

    with Image.open(row["clean_path"]) as image:
        native_clean = np.asarray(image.convert("RGB"))
        clean = np.asarray(image.convert("RGB").resize((SIDE, SIDE), Image.Resampling.LANCZOS)).copy()
    with Image.open(row["degraded_path"]) as image:
        native_degraded = np.asarray(image.convert("RGB"))
    with Image.open(row["mask_path"]) as image:
        native_mask = np.asarray(image.convert("L")) > 0
        mask = np.asarray(image.convert("L").resize((SIDE, SIDE), Image.Resampling.NEAREST)) > 0
    if native_clean.shape != native_degraded.shape or native_mask.shape != native_clean.shape[:2]:
        raise ValueError(f"Pair geometry differs: {row['sample_id']}")
    if not np.array_equal(native_clean[~native_mask], native_degraded[~native_mask]):
        raise ValueError(f"Known source pixels differ: {row['sample_id']}")
    if not mask.any() or mask.all():
        raise ValueError("Pilot mask must have damaged and known pixels")
    return clean, mask


def cache_one(model, row, position):
    import numpy as np
    import torch

    clean, hole = load_pair(row)
    keep = np.repeat((~hole)[..., None], 3, axis=2)
    observed = clean * keep / 255.0
    y = torch.from_numpy(np.ascontiguousarray(observed.transpose(2, 0, 1))).float().unsqueeze(0).cuda() * 2 - 1
    known_mask = torch.from_numpy(np.ascontiguousarray(keep.transpose(2, 0, 1))).float().unsqueeze(0).cuda()
    example_seed = int.from_bytes(hashlib.sha256(f"{SEED}/{row['sample_id']}".encode()).digest()[:4], "big")
    torch.manual_seed(example_seed)
    torch.cuda.manual_seed_all(example_seed)
    betas = torch.from_numpy(np.linspace(.0001, .02, 1000, dtype=np.float32)).cuda()
    acp = torch.from_numpy(np.cumprod((1 - betas).cpu().numpy(), axis=0))
    sqrt_a, sqrt_b = torch.sqrt(acp), torch.sqrt(1 - acp)
    reduced = sqrt_b / sqrt_a
    effective = sqrt_a[999] / sqrt_a[0]
    x = effective * y + torch.sqrt(sqrt_b[999] ** 2 - effective ** 2 * sqrt_b[0] ** 2) * torch.randn_like(y)
    rhos = torch.tensor([1e-6 / (sqrt_b[i] / sqrt_a[i]) ** 2 for i in range(1000)]).cuda()
    sigmas = torch.tensor([reduced[999 - i] for i in range(1000)]).cuda()
    seq = [int(s) for s in np.sqrt(np.linspace(0, 1000 ** 2, 20))]
    seq[-1] -= 1
    captured = []
    seen = []

    def capture_model_fn(*args, **kwargs):
        current_x = args[0]
        t = model.utils.find_nearest(reduced, kwargs["noise_level"] / 255.0)
        seen.append(int(t))
        if t in TIMESTEPS:
            captured.append((int(t), current_x[0].detach().cpu().numpy().astype(np.float16)))
        return model.utils.model_fn(*args, **kwargs)

    wrappers = types.SimpleNamespace(find_nearest=model.utils.find_nearest, model_fn=capture_model_fn)
    ns = dict(np=np, torch=torch, utils_model=wrappers, model=model.model, diffusion=model.diffusion,
              x=x, y=y, mask=known_mask, seq=seq, sigmas=sigmas, rhos=rhos, betas=betas,
              alphas=1 - betas, alphas_cumprod=acp, sqrt_alphas_cumprod=sqrt_a,
              sqrt_1m_alphas_cumprod=sqrt_b, reduced_alpha_cumprod=reduced,
              t_start=999, iter_num_U=1, generate_mode="DiffPIR", model_out_type="pred_xstart",
              ddim_sample=False, sub_1_analytic=True, num_train_timesteps=1000, noise_model_t=0,
              guidance_scale=1.0, eta=0.0, zeta=1.0,
              save_progressive=False, log_process=False, show_img=False)
    with torch.no_grad():
        exec(model.loop, ns)
    if len(seen) != 20 or len(captured) != 8 or [t for t, _ in captured] != list(TIMESTEPS):
        raise ValueError(f"Official loop schedule changed for {row['sample_id']}: {seen}")
    cache_path = OUT / "cache" / f"{position:02d}_{row['sample_id']}.npz"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = cache_path.with_suffix(".tmp")
    with temp_path.open("wb") as stream:
        np.savez_compressed(stream, states=np.stack([state for _, state in captured]),
                            timesteps=np.asarray(TIMESTEPS, dtype=np.int16),
                            clean=clean, hole=hole.astype(np.uint8))
    os.replace(temp_path, cache_path)
    return {"sample_id": row["sample_id"], "source_id": row["source_id"],
            "level": row["sample_id"].rsplit("_", 1)[-1],
            "seed": example_seed, "mask_fraction": float(hole.mean()),
            "cache_path": str(cache_path.relative_to(ROOT)),
            "cache_sha256": digest(cache_path),
            "clean_path": row["clean_path"], "degraded_path": row["degraded_path"],
            "mask_path": row["mask_path"]}


def cache() -> None:
    from diffpir_screen_backend import DiffPIR

    verify_protocol()
    guard()
    rows = select_rows()
    lock = OUT / "cache.running.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError("Cache is already running or stale lock needs investigation") from exc
    os.close(fd)
    model = None
    start = time.monotonic()
    try:
        model = DiffPIR()
        for position, row in enumerate(rows):
            guard()
            record_path = OUT / "cache" / f"{position:02d}_{row['sample_id']}.json"
            if record_path.exists():
                record = json.loads(record_path.read_text(encoding="utf-8"))
                if record["sample_id"] != row["sample_id"] or digest(ROOT / record["cache_path"]) != record["cache_sha256"]:
                    raise ValueError("Existing cache record differs")
            else:
                record = cache_one(model, row, position)
                put(record_path, record)
            put(OUT / "cache_progress.json", {"completed": position + 1, "total": len(rows),
                                               "last_sample": row["sample_id"],
                                               "elapsed_seconds": time.monotonic() - start,
                                               "updated_at": datetime.now().astimezone().isoformat()})
            print(json.dumps({"cache_completed": position + 1, "total": len(rows),
                              "sample_id": row["sample_id"]}), flush=True)
        put(OUT / "cache_status.json", {"status": "complete", "count": len(rows),
                                        "updated_at": datetime.now().astimezone().isoformat()})
    except Exception as exc:
        put(OUT / "cache_status.json", {"status": "failed", "error": repr(exc),
                                        "updated_at": datetime.now().astimezone().isoformat()})
        raise
    finally:
        if model is not None:
            model.close()
        lock.unlink(missing_ok=True)


def cache_records() -> list[dict]:
    if json.loads((OUT / "cache_status.json").read_text(encoding="utf-8"))["status"] != "complete":
        raise ValueError("Cache has not completed")
    rows = select_rows()
    result = []
    for position, row in enumerate(rows):
        path = OUT / "cache" / f"{position:02d}_{row['sample_id']}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["sample_id"] != row["sample_id"] or digest(ROOT / record["cache_path"]) != record["cache_sha256"]:
            raise ValueError(f"Cache hash differs: {path}")
        result.append(record)
    return result


def preflight() -> None:
    """One train pair, one frozen trajectory and backward pass; no update."""
    import numpy as np
    import torch
    import guided_diffusion.unet as guided_unet
    from torch.utils.checkpoint import checkpoint as torch_checkpoint
    from diffpir_screen_backend import DiffPIR
    from photo_revival.diffpir_lora import enable_resblock_checkpointing, inject_attention_lora

    global OUT
    OUT = ROOT / "artifacts/evaluations/diffpir_lora_aligned_preflight_20261007"
    OUT.mkdir(parents=True, exist_ok=True)
    row = select_rows()[0]
    guard()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.9, 0)
    model = DiffPIR()
    try:
        record = cache_one(model, row, 0)
        with np.load(ROOT / record["cache_path"], allow_pickle=False) as data:
            states, clean, hole = data["states"], data["clean"], data["hole"]
        if states.shape != (8, 3, SIDE, SIDE) or not np.isfinite(states).all():
            raise ValueError("Preflight trajectory has incorrect shape or nonfinite state")
        info = inject_attention_lora(model.model, 4, 4.0)
        if info["trainable_parameters"] != 331776:
            raise ValueError("Preflight LoRA parameter count differs")
        def training_checkpoint(func, inputs, params, flag):
            return torch_checkpoint(func, *inputs, use_reentrant=False) if flag else func(*inputs)
        guided_unet.checkpoint = training_checkpoint
        enable_resblock_checkpointing(model.model)
        x = torch.from_numpy(states[-1].astype(np.float32)).unsqueeze(0).cuda()
        x0 = torch.from_numpy(clean.copy()).permute(2, 0, 1).unsqueeze(0).cuda().float() / 127.5 - 1
        mask = torch.from_numpy(hole.copy()).unsqueeze(0).unsqueeze(0).cuda().float()
        t = torch.tensor([TIMESTEPS[-1]], device="cuda", dtype=torch.long)
        alpha = float(model.diffusion.sqrt_alphas_cumprod[TIMESTEPS[-1]])
        beta = float(model.diffusion.sqrt_one_minus_alphas_cumprod[TIMESTEPS[-1]])
        target = (x - alpha * x0) / beta
        prediction = model.model(x, t)[:, :3]
        error = (prediction - target).square()
        loss = .8 * (error * mask).sum() / (mask.sum() * 3) + .2 * error.mean()
        loss.backward()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite preflight loss")
        if not any(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in model.model.parameters() if p.requires_grad):
            raise ValueError("No finite LoRA gradient")
        result = {"status": "preflight_passed", "sample_id": row["sample_id"],
                  "timesteps": list(TIMESTEPS), "loss_at_t26": float(loss.item()),
                  "peak_gpu_GiB": torch.cuda.max_memory_allocated() / 2**30,
                  "cache_sha256": record["cache_sha256"], "optimizer_step": False}
        put(OUT / "preflight.json", result)
        print(json.dumps(result), flush=True)
    finally:
        model.close()


def train() -> None:
    import numpy as np
    import torch
    import guided_diffusion.unet as guided_unet
    from torch.utils.checkpoint import checkpoint as torch_checkpoint
    from diffpir_screen_backend import DiffPIR
    from photo_revival.diffpir_lora import (adapter_state_dict, enable_resblock_checkpointing,
                                            inject_attention_lora, load_adapter_state_dict)

    verify_protocol()
    guard()
    records = cache_records()
    if len(records) * len(TIMESTEPS) != TRAIN_STEPS:
        raise ValueError("Training count differs from frozen 384-step pilot")
    cache_data = []
    for record in records:
        with np.load(ROOT / record["cache_path"], allow_pickle=False) as data:
            states = data["states"]
            clean = data["clean"]
            hole = data["hole"]
            ts = data["timesteps"]
        if states.shape != (8, 3, SIDE, SIDE) or clean.shape != (SIDE, SIDE, 3) or hole.shape != (SIDE, SIDE):
            raise ValueError(f"Cache shape changed: {record['sample_id']}")
        if ts.tolist() != list(TIMESTEPS) or not np.isfinite(states).all():
            raise ValueError(f"Cache schedule or finite state differs: {record['sample_id']}")
        cache_data.append((states, clean, hole))
    order = [(i, j) for i in range(len(records)) for j in range(len(TIMESTEPS))]
    random.Random(SEED).shuffle(order)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.9, 0)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    lock = OUT / "train.running.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError("Training already active or stale lock needs investigation") from exc
    os.close(fd)
    model = None
    try:
        model = DiffPIR()
        injected = inject_attention_lora(model.model, 4, 4.0)
        if injected["trainable_parameters"] != 331776:
            raise ValueError("LoRA target set differs")
        def training_checkpoint(func, inputs, params, flag):
            return torch_checkpoint(func, *inputs, use_reentrant=False) if flag else func(*inputs)
        guided_unet.checkpoint = training_checkpoint
        enable_resblock_checkpointing(model.model)
        model.model.eval()
        optimizer = torch.optim.AdamW((p for p in model.model.parameters() if p.requires_grad),
                                      lr=LR, weight_decay=0)
        contract = {"protocol_sha256": digest(PROTOCOL),
                    "cache_sha256": [r["cache_sha256"] for r in records],
                    "trainable_parameters": 331776, "rank": 4, "alpha": 4.0,
                    "steps": TRAIN_STEPS, "side": SIDE, "seed": SEED,
                    "optimizer": "AdamW", "learning_rate": LR,
                    "target": "actual-state epsilon, 0.8 masked + 0.2 full MSE"}
        checkpoint = OUT / "checkpoint.pt"
        start_step = 0
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["contract"] != contract:
                raise ValueError("Training checkpoint contract differs")
            load_adapter_state_dict(model.model, saved["adapter"])
            optimizer.load_state_dict(saved["optimizer"])
            start_step = int(saved["next_step"])
            torch.set_rng_state(saved["cpu_rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"])
        put(OUT / "train_status.json", {"status": "running", "next_step": start_step,
                                        "updated_at": datetime.now().astimezone().isoformat()})
        began = time.monotonic()
        for step in range(start_step, TRAIN_STEPS):
            i, j = order[step]
            states, clean, hole = cache_data[i]
            x = torch.from_numpy(states[j].astype(np.float32)).unsqueeze(0).cuda()
            x0 = torch.from_numpy(clean.copy()).permute(2, 0, 1).unsqueeze(0).cuda().float() / 127.5 - 1
            mask = torch.from_numpy(hole.copy()).unsqueeze(0).unsqueeze(0).cuda().float()
            t = torch.tensor([TIMESTEPS[j]], device="cuda", dtype=torch.long)
            alpha = float(model.diffusion.sqrt_alphas_cumprod[TIMESTEPS[j]])
            beta = float(model.diffusion.sqrt_one_minus_alphas_cumprod[TIMESTEPS[j]])
            target = (x - alpha * x0) / beta
            prediction = model.model(x, t)[:, :3]
            error = (prediction - target).square()
            masked_loss = (error * mask).sum() / (mask.sum() * 3).clamp_min(1)
            loss = .8 * masked_loss + .2 * error.mean()
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_((p for p in model.model.parameters() if p.requires_grad), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 16 == 0 or step + 1 == TRAIN_STEPS:
                guard()
                put(OUT / "train_progress.json", {
                    "next_step": step + 1, "total_steps": TRAIN_STEPS,
                    "sample_id": records[i]["sample_id"], "timestep": TIMESTEPS[j],
                    "last_loss": float(loss.item()),
                    "elapsed_seconds": time.monotonic() - began,
                    "peak_gpu_GiB": torch.cuda.max_memory_allocated() / 2**30,
                    "updated_at": datetime.now().astimezone().isoformat()})
                print(json.dumps({"train_step": step + 1, "total": TRAIN_STEPS,
                                  "loss": round(float(loss.item()), 5)}), flush=True)
            if (step + 1) % 96 == 0 or step + 1 == TRAIN_STEPS:
                payload = {"contract": contract, "adapter": adapter_state_dict(model.model),
                           "optimizer": optimizer.state_dict(), "next_step": step + 1,
                           "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}
                temp = checkpoint.with_suffix(".tmp")
                torch.save(payload, temp)
                os.replace(temp, checkpoint)
        final = OUT / "adapter_final.pt"
        torch.save({"contract": contract, "adapter": adapter_state_dict(model.model)}, final)
        put(OUT / "train_status.json", {"status": "complete", "steps": TRAIN_STEPS,
                                        "adapter_sha256": digest(final),
                                        "updated_at": datetime.now().astimezone().isoformat()})
        print(json.dumps({"status": "training_complete", "adapter_sha256": digest(final)}), flush=True)
    except Exception as exc:
        put(OUT / "train_status.json", {"status": "failed", "error": repr(exc),
                                        "updated_at": datetime.now().astimezone().isoformat()})
        raise
    finally:
        if model is not None:
            model.close()
        lock.unlink(missing_ok=True)


def evaluate_dev() -> None:
    import numpy as np
    import torch
    from PIL import Image
    from diffpir_screen_backend import DiffPIR
    from photo_revival.diffpir_lora import inject_attention_lora, load_adapter_state_dict

    verify_protocol()
    guard()
    status = json.loads((OUT / "train_status.json").read_text(encoding="utf-8"))
    adapter_path = OUT / "adapter_final.pt"
    if status["status"] != "complete" or digest(adapter_path) != status["adapter_sha256"]:
        raise ValueError("Aligned pilot adapter is not complete and verified")
    previous = json.loads((PREVIOUS / "evaluation_protocol.json").read_text(encoding="utf-8"))
    rows = previous["dev"]
    if len(rows) != 198 or len({r["source_id"] for r in rows}) != 66:
        raise ValueError("Frozen development set changed")
    old = old_module()
    torch.cuda.set_per_process_memory_fraction(.9, 0)
    lock = OUT / "dev.running.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError("Dev evaluation already active or stale lock needs investigation") from exc
    os.close(fd)
    model = None
    try:
        model = DiffPIR()
        saved = torch.load(adapter_path, map_location="cpu", weights_only=True)
        if saved["contract"]["protocol_sha256"] != digest(PROTOCOL):
            raise ValueError("Adapter protocol differs")
        inject_attention_lora(model.model, 4, 4.0)
        load_adapter_state_dict(model.model, saved["adapter"])
        began = time.monotonic()
        for index, row in enumerate(rows):
            guard()
            record_path = OUT / "predictions" / row["record_id"] / "42.json"
            if record_path.exists():
                record = json.loads(record_path.read_text(encoding="utf-8"))
                if (record["protocol_sha256"] != digest(PROTOCOL)
                        or record["adapter_sha256"] != digest(adapter_path)
                        or digest(ROOT / record["image_path"]) != record["image_sha256"]):
                    raise ValueError(f"Existing development output differs: {record_path}")
            else:
                damaged = old.image(ROOT / row["degraded_path"])
                mask_full = old.image(ROOT / row["mask_path"], "L")
                box = row["crop_box"]
                crop = damaged.crop(box)
                support = mask_full.crop(box)
                raw, stats = model.infer(crop, support, 42, guard)
                patch = np.asarray(crop).copy()
                inside = np.asarray(support) > 0
                patch[inside] = np.asarray(raw)[inside]
                final = damaged.copy()
                final.paste(Image.fromarray(patch), box[:2])
                if np.any(np.asarray(final)[np.asarray(mask_full) == 0] != np.asarray(damaged)[np.asarray(mask_full) == 0]):
                    raise ValueError("Evaluation changed original pixels outside full damage mask")
                score = old.scores(row, final)
                image_path = record_path.with_suffix(".png")
                image_path.parent.mkdir(parents=True, exist_ok=True)
                temp_path = image_path.with_suffix(".png.tmp")
                final.save(temp_path, format="PNG")
                os.replace(temp_path, image_path)
                record = {"record_id": row["record_id"], "source_id": row["source_id"],
                          "level": row["level"], "arm": "aligned", "seed": 42,
                          "protocol_sha256": digest(PROTOCOL),
                          "adapter_sha256": digest(adapter_path),
                          "scores": score, "stats": stats,
                          "image_path": str(image_path.relative_to(ROOT)),
                          "image_sha256": digest(image_path)}
                put(record_path, record)
            put(OUT / "dev_progress.json", {"completed": index + 1, "total": len(rows),
                                            "last_record": row["record_id"],
                                            "elapsed_seconds": time.monotonic() - began,
                                            "updated_at": datetime.now().astimezone().isoformat()})
            if (index + 1) % 10 == 0 or index + 1 == len(rows):
                print(json.dumps({"dev_completed": index + 1, "total": len(rows)}), flush=True)
        put(OUT / "dev_status.json", {"status": "complete", "count": len(rows),
                                      "updated_at": datetime.now().astimezone().isoformat()})
    except Exception as exc:
        put(OUT / "dev_status.json", {"status": "failed", "error": repr(exc),
                                      "updated_at": datetime.now().astimezone().isoformat()})
        raise
    finally:
        if model is not None:
            model.close()
        lock.unlink(missing_ok=True)


def report() -> None:
    import html
    import numpy as np
    from PIL import Image, ImageDraw

    verify_protocol()
    if json.loads((OUT / "dev_status.json").read_text(encoding="utf-8"))["status"] != "complete":
        raise ValueError("Development evaluation has not completed")
    previous = json.loads((PREVIOUS / "evaluation_protocol.json").read_text(encoding="utf-8"))
    rows = previous["dev"]
    old_source = json.loads((PREVIOUS / "dev_source_metrics.json").read_text(encoding="utf-8"))
    if len(old_source) != 66:
        raise ValueError("Prior dev source summary changed")
    old_records = json.loads((OLD / "records.json").read_text(encoding="utf-8"))
    old_lookup = {(r["record_id"], r["arm"], r["seed"]): r for r in old_records}
    old = old_module()
    by_source = defaultdict(list)
    records = {}
    adapter_sha = digest(OUT / "adapter_final.pt")
    for row in rows:
        path = OUT / "predictions" / row["record_id"] / "42.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        output = ROOT / record["image_path"]
        if (record["record_id"] != row["record_id"] or record["protocol_sha256"] != digest(PROTOCOL)
                or record["adapter_sha256"] != adapter_sha or digest(output) != record["image_sha256"]):
            raise ValueError(f"Dev output record differs: {path}")
        with Image.open(output) as image:
            image = image.convert("RGB")
            checked = old.scores(row, image)
            damaged = old.image(ROOT / row["degraded_path"])
            full_mask = np.asarray(old.image(ROOT / row["mask_path"], "L")) > 0
            if np.any(np.asarray(image)[~full_mask] != np.asarray(damaged)[~full_mask]):
                raise ValueError(f"Pixels changed outside damage mask: {path}")
        for metric in METRICS:
            value = checked[metric]
            saved = record["scores"][metric]
            if value is None or saved is None:
                if value is not None or saved is not None:
                    raise ValueError(f"Metric missingness changed: {path}")
            elif not math.isclose(value, saved, rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"Metric changed: {path}, {metric}")
        by_source[row["source_id"]].append(record)
        records[row["record_id"]] = record
    if len(records) != 198 or len(by_source) != 66:
        raise ValueError("Incomplete development record set")
    source = []
    old_by_source = {r["source_id"]: r for r in old_source}
    for sid in sorted(by_source):
        old_entry = old_by_source[sid]
        aligned = {metric: float(np.mean([r["scores"][metric] for r in by_source[sid]
                                          if r["scores"][metric] is not None]))
                   for metric in METRICS}
        source.append({"source_id": sid, "pair_count": len(by_source[sid]),
                       "aligned": aligned, **{arm: old_entry[arm]
                                               for arm in ("diffpir", "telea", "plain", "masked")}})
    arms = ("telea", "diffpir", "plain", "masked", "aligned")
    means = {arm: {metric: float(np.mean([entry[arm][metric] for entry in source]))
                   for metric in METRICS} for arm in arms}
    rng = np.random.default_rng(SEED)
    bootstrap = rng.integers(0, 66, size=(10000, 66))
    comparisons = {}
    for reference in ("diffpir", "telea", "plain", "masked"):
        delta = np.asarray([entry["aligned"]["masked_mse"] - entry[reference]["masked_mse"]
                            for entry in source])
        comparisons[f"aligned_minus_{reference}"] = {
            "mean_masked_mse_delta": float(delta.mean()),
            "source_wins": int((delta < 0).sum()), "source_count": 66,
            "exploratory_source_bootstrap_ci95": np.quantile(delta[bootstrap].mean(axis=1), [.025, .975]).tolist()}
    gate_passed = (means["aligned"]["masked_mse"] < means["diffpir"]["masked_mse"]
                   and means["aligned"]["damaged_edge_mae"] <= means["diffpir"]["damaged_edge_mae"])
    summary = {
        "status": "complete", "stage": "dev", "gate_passed": bool(gate_passed),
        "pairs": 198, "sources": 66, "seed": 42,
        "training_sources": 48, "training_steps": TRAIN_STEPS,
        "hashed_and_rescored_outputs": len(records), "outside_mask_invariance": "verified",
        "source_equal_means": means, "comparisons": comparisons,
        "resources": {"cache_seconds": json.loads((OUT / "cache_progress.json").read_text(encoding="utf-8"))["elapsed_seconds"],
                      "training_seconds": json.loads((OUT / "train_progress.json").read_text(encoding="utf-8"))["elapsed_seconds"],
                      "dev_seconds": json.loads((OUT / "dev_progress.json").read_text(encoding="utf-8"))["elapsed_seconds"],
                      "training_peak_gpu_GiB": json.loads((OUT / "train_progress.json").read_text(encoding="utf-8"))["peak_gpu_GiB"],
                      "dev_peak_gpu_GiB": max(r["stats"]["peak_gpu_GiB"] for r in records.values()),
                      "experiment_disk_bytes": sum(path.stat().st_size for path in OUT.rglob("*") if path.is_file())},
        "test_accessed": False,
        "interpretation": "Pilot result on previously observed dev set; no unseen-texture or real-photo claim"}
    put(OUT / "dev_summary.json", summary)
    put(OUT / "dev_source_metrics.json", source)

    sheets = OUT / "review_sheets"
    sheets.mkdir(exist_ok=True)
    links = []
    for reference in ("diffpir", "telea"):
        ranked = sorted(source, key=lambda entry:
                        entry["aligned"]["masked_mse"] - entry[reference]["masked_mse"])
        for tag, entry in (("best", ranked[0]), ("median", ranked[len(ranked) // 2]),
                           ("worst", ranked[-1])):
            members = [r for r in rows if r["source_id"] == entry["source_id"]]
            member = sorted(members, key=lambda r: abs(
                records[r["record_id"]]["scores"]["masked_mse"] -
                old_lookup[(r["record_id"], reference, 42 if reference == "diffpir" else None)]["scores"]["masked_mse"]
            ))[len(members) // 2]
            rid = member["record_id"]
            image_paths = [ROOT / member["degraded_path"], ROOT / member["clean_path"],
                           ROOT / old_lookup[(rid, "telea", None)]["image_path"],
                           ROOT / old_lookup[(rid, "diffpir", 42)]["image_path"],
                           ROOT / records[rid]["image_path"]]
            sheet = Image.new("RGB", (384 * 5, 430), "white")
            draw = ImageDraw.Draw(sheet)
            for col, (path, caption) in enumerate(zip(image_paths,
                                                       ("Damaged", "Clean", "Telea", "DiffPIR", "Aligned LoRA"))):
                with Image.open(path) as image:
                    tile = image.convert("RGB").crop(member["crop_box"])
                sheet.paste(tile, (384 * col, 0))
                draw.text((384 * col + 5, 393), caption, fill="black")
            difference = entry["aligned"]["masked_mse"] - entry[reference]["masked_mse"]
            draw.text((5, 412), f"{entry['source_id']} {member['level']} delta={difference:+.3f}", fill="black")
            path = sheets / f"aligned_vs_{reference}_{tag}.png"
            sheet.save(path)
            links.append(path)
    list_html = "".join(f'<li><a href="{html.escape(path.relative_to(OUT).as_posix())}">{html.escape(path.name)}</a></li>'
                        for path in links)
    imgs_html = "".join(f'<img src="{html.escape(path.relative_to(OUT).as_posix())}">'
                        for path in links)
    (OUT / "index.html").write_text(
        '<!doctype html><html lang="zh"><meta charset="utf-8"><title>DiffPIR 状态对齐 LoRA 小试</title>'
        '<style>body{font:16px sans-serif;max-width:1000px;margin:30px auto;line-height:1.6}img{max-width:100%;margin:12px 0}</style>'
        '<h1>DiffPIR 状态对齐 LoRA 小试</h1><p>198 对、66 来源，已知掩码、开发集种子 42。'
        f'预设门槛：{"通过" if gate_passed else "未通过"}。封存测试集没有运行。</p>'
        '<p><a href="dev_summary.json">完整数值</a> · <a href="dev_source_metrics.json">逐来源</a></p>'
        f'<ul>{list_html}</ul>{imgs_html}</html>', encoding="utf-8")
    print(json.dumps({"status": "reported", "gate_passed": gate_passed,
                      "source_equal_means": means, "comparisons": comparisons},
                     ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("preflight", "prepare", "cache", "train", "dev", "report"))
    stage = parser.parse_args().stage
    if stage == "preflight":
        preflight()
    elif stage == "prepare":
        prepare()
    elif stage == "cache":
        cache()
    elif stage == "train":
        train()
    elif stage == "dev":
        evaluate_dev()
    else:
        report()


if __name__ == "__main__":
    main()
