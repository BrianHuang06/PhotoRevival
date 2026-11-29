"""Frozen, paired SDXL LoRA pilot: masked versus retained degraded condition.

This is an independent experiment entrypoint, not a production trainer change.
Run --freeze after protocol review, then each --arm in a separate process.
No intermediate checkpoint selection, resume, network, or automatic fallback.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
import traceback
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

OUT = ROOT / "artifacts/evaluations/condition_retention_pilot_20261017"
MODELS = ROOT / "models/checkpoints/condition_retention_pilot_20261017"
BASE = ROOT / "models/base/AI-ModelScope/stable-diffusion-xl-1___0-inpainting-0___1"
ARMS = ("masked", "retained")
PROMPT = "restored old photo, clear, sharp, natural colors, high quality"
PARAMETERS = {
    "resolution": 256, "preprocessing_version": "aspect_pad_v1",
    "lora_r": 4, "lora_alpha": 4, "lora_dropout": 0.05,
    "lora_targets": ["to_q", "to_k", "to_v", "to_out.0"],
    "learning_rate": 2e-5, "weight_decay": 0.01,
    "gradient_accumulation": 4, "optimizer_updates": 150,
    "scheduler": "cosine", "warmup_steps": 15,
    "noise_offset": 0.1, "snr_gamma": 5.0,
    "mask_normalized_loss": True, "mask_context_weight": 0.05,
    "mse_weight": 1.0, "lpips_weight": 0.0, "ssim_weight": 0.0,
    "use_ema": False, "gradient_checkpointing": True,
    "seed": 42, "prompt": PROMPT, "generation_mask_expansion": 0,
    "gradient_clip_norm": 1.0, "grad_scaler_initial_scale": 1024.0,
}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def local_path(value):
    path = (ROOT / value).resolve()
    path.relative_to(ROOT.resolve())
    return path


def versions():
    return {name: importlib.metadata.version(name) for name in
            ("torch", "torchvision", "diffusers", "transformers", "peft", "safetensors", "numpy", "Pillow")}


def protocol(check_data=False):
    path = OUT / "protocol.json"
    digest = sha(path)
    if digest != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise RuntimeError("Protocol hash mismatch")
    p = read(path)
    rows = p["samples"]
    if not rows or any(row["group"] not in {"train", "pilot_holdout", "historical_dev"} for row in rows):
        raise ValueError("Unexpected protocol split; this pilot never uses sealed test images")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate sample IDs")
    groups = {name: [row for row in rows if row["group"] == name]
              for name in ("train", "pilot_holdout", "historical_dev")}
    if not all(groups.values()):
        raise ValueError("Train, pilot_holdout, and historical_dev must all be nonempty")
    content_sets = {name: {row["content_group"] for row in values} for name, values in groups.items()}
    if any(content_sets[a] & content_sets[b] for a, b in
           (("train", "pilot_holdout"), ("train", "historical_dev"), ("pilot_holdout", "historical_dev"))):
        raise ValueError("Photo content groups overlap splits")
    for row in rows:
        for role in ("clean", "degraded", "mask"):
            local_path(row[f"{role}_path"])
            if not re.fullmatch(r"[0-9a-f]{64}", row[f"{role}_sha256"]):
                raise ValueError("Every input requires a SHA256")
            # Training never decodes holdout/dev images. Their manifest hashes
            # are bound by the protocol; only training files are read here.
            if check_data and row["group"] == "train":
                if sha(local_path(row[f"{role}_path"])) != row[f"{role}_sha256"]:
                    raise RuntimeError(f"Changed training file: {row['id']} {role}")
    return p, digest, sorted(groups["train"], key=lambda row: row["id"])


def make_schedule(rows, microsteps):
    result = []
    epoch = 0
    while len(result) < microsteps:
        order = list(range(len(rows)))
        random.Random(PARAMETERS["seed"] + epoch).shuffle(order)
        for position, index in enumerate(order):
            result.append({"microstep": len(result) + 1, "epoch": epoch,
                           "epoch_position": position, "sample_id": rows[index]["id"]})
            if len(result) == microsteps:
                break
        epoch += 1
    return result


def source_paths():
    return [Path(__file__), ROOT / "src/photo_revival/restoration_inputs.py",
            ROOT / "src/photo_revival/spatial_lora.py", ROOT / "src/photo_revival/paths.py",
            *sorted((ROOT / "src/photo_revival/training").glob("*.py"))]


def base_paths():
    paths = [BASE / "model_index.json", BASE / "scheduler/scheduler_config.json"]
    for component in ("unet", "vae", "text_encoder", "text_encoder_2"):
        filename = "diffusion_pytorch_model.fp16.safetensors" if component in {"unet", "vae"} else "model.fp16.safetensors"
        paths.extend((BASE / component / "config.json", BASE / component / filename))
    for component in ("tokenizer", "tokenizer_2"):
        paths.extend(sorted(path for path in (BASE / component).iterdir() if path.is_file()))
    return paths


def freeze():
    p, digest, rows = protocol(check_data=True)
    value = {
        "protocol_sha256": digest, "parameters": PARAMETERS,
        "base_path": relative(BASE), "versions": versions(),
        "source_sha256": {relative(path): sha(path) for path in source_paths()},
        "base_assets": {relative(path): {"sha256": sha(path), "bytes": path.stat().st_size} for path in base_paths()},
        "train_ids": [row["id"] for row in rows],
        "train_schedule": make_schedule(rows, PARAMETERS["optimizer_updates"] * PARAMETERS["gradient_accumulation"]),
        "factor": {"masked": "VAE(degraded * (generation_support < 0.5))",
                   "retained": "VAE(degraded)"},
        "sampling": "Per-microstep labelled generators; posterior mean + std * explicit epsilon. Same clean/condition epsilons, target noise, offset, timesteps, dropout seeds, and adapter initialization across arms.",
        "geometry": "Flip before aspect-preserving long-side256 fit; right/bottom edge padding to64. Original mask, no expansion; nearest UNet mask; max-pool loss mask; padding excluded.",
        "time_ids": "[working_height, working_width, 0, 0, working_height, working_width]",
        "budget": "Exactly600 microsteps and150 successful optimizer updates; fail on nonfinite/overflow, no extension or checkpoint selection.",
    }
    wrapped = {"signature": signature(value), "config": value}
    path = OUT / "training_freeze.json"
    if path.exists():
        if read(path) != wrapped:
            raise RuntimeError("Existing training freeze differs; never overwrite or mix runs")
    else:
        write(path, wrapped)
    print(json.dumps({"frozen": wrapped["signature"], "training_samples": len(rows),
                      "source_groups": len({row["content_group"] for row in rows})}), flush=True)
    return wrapped


def verify_frozen(check_data=True, check_base=True):
    wrapped = read(OUT / "training_freeze.json")
    config = wrapped["config"]
    if signature(config) != wrapped["signature"] or config["parameters"] != PARAMETERS:
        raise RuntimeError("Frozen configuration signature mismatch")
    p, digest, rows = protocol(check_data=check_data)
    if digest != config["protocol_sha256"] or versions() != config["versions"]:
        raise RuntimeError("Protocol or environment changed since freeze")
    for path, expected in config["source_sha256"].items():
        if sha(local_path(path)) != expected:
            raise RuntimeError(f"Frozen code changed: {path}")
    if check_base:
        for path, record in config["base_assets"].items():
            actual = local_path(path)
            if actual.stat().st_size != record["bytes"] or sha(actual) != record["sha256"]:
                raise RuntimeError(f"Frozen base weight/config changed: {path}")
    if config["train_ids"] != [row["id"] for row in rows]:
        raise RuntimeError("Training rows changed")
    if config["train_schedule"] != make_schedule(rows, 600):
        raise RuntimeError("Training order changed")
    return wrapped, rows


def run_roots(smoke_run_id):
    if smoke_run_id is None:
        return OUT, MODELS
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,70}", smoke_run_id):
        raise ValueError("Smoke run ID must be a simple directory name")
    return OUT / "smoke" / smoke_run_id, MODELS / "smoke" / smoke_run_id


def tensor_sha(tensor):
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def adapter_fingerprint(unet):
    digest = hashlib.sha256()
    count = 0
    for name, tensor in unet.named_parameters():
        if tensor.requires_grad:
            digest.update(name.encode())
            digest.update(tensor_sha(tensor).encode())
            count += tensor.numel()
    return {"sha256": digest.hexdigest(), "parameters": count}


def stream_seed(microstep, label):
    text = f"condition-retention-v1|{PARAMETERS['seed']}|{microstep}|{label}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little") % (2**63 - 1)


def guard(start=False):
    import psutil
    available = psutil.virtual_memory().available
    if available < (11 if start else 6) * 2**30:
        raise RuntimeError(f"Available system RAM below fixed guard: {available / 2**30:.2f} GiB")
    if shutil.disk_usage(ROOT).free < 5 * 2**30:
        raise RuntimeError("Free disk below5GiB")
    return available


def check_imports():
    import torch
    from diffusers import DDPMScheduler
    from diffusers.optimization import get_scheduler
    from peft import LoraConfig, get_peft_model
    from photo_revival.training.lora_trainer import _load_inpaint_pipeline, _training_loss
    print(json.dumps({"imports": "passed", "cuda_initialized": torch.cuda.is_initialized(),
                      "versions": versions()}), flush=True)


def train(arm, smoke_run_id=None):
    import torch
    from PIL import Image, ImageOps
    from diffusers import DDPMScheduler
    from diffusers.optimization import get_scheduler
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from safetensors.torch import save_file
    from photo_revival import restoration_inputs as inputs
    from photo_revival.training.config import TrainingConfig
    from photo_revival.training.common import set_seed
    from photo_revival.training.lora_trainer import _load_inpaint_pipeline, _training_loss
    from photo_revival.spatial_lora import save_adapter_metadata

    frozen, rows = verify_frozen()
    smoke = smoke_run_id is not None
    logroot, modelroot = run_roots(smoke_run_id)
    logdir, modeldir = logroot / arm, modelroot / arm
    if logdir.exists() or modeldir.exists():
        raise FileExistsError("Never overwrite or resume an existing arm, even after failure")
    guard(start=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this explicitly GPU-only training pilot")
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.9, 0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    logdir.mkdir(parents=True)
    modeldir.mkdir(parents=True)
    updates = 2 if smoke else PARAMETERS["optimizer_updates"]
    schedule = frozen["config"]["train_schedule"][:updates * 4]
    rows_by_id = {row["id"]: row for row in rows}
    config = TrainingConfig(
        manifest=str(OUT / "protocol.json"), base_model=str(BASE), output_dir=str(modeldir),
        preprocessor="none", preprocessing_version="aspect_pad_v1", mask_mode="external",
        prompt=PROMPT, resolution=256, lora_r=4, lora_alpha=4, lora_dropout=0.05,
        lora_targets="qkv_out", learning_rate=2e-5, weight_decay=0.01,
        gradient_accumulation=4, warmup_steps=15, noise_offset=0.1, snr_gamma=5,
        mask_normalized_loss=True, mask_context_weight=0.05, mse_weight=1,
        lpips_weight=0, ssim_weight=0, use_ema=False, use_8bit_adam=False,
        gradient_checkpointing=True, max_train_steps=updates, seed=42, smoke=smoke,
        allow_assistant_visual=True,
    )
    config.validate()
    config.save(modeldir / "config.json")
    run_config = {"arm": arm, "smoke": smoke, "smoke_run_id": smoke_run_id,
                  "training_freeze_signature": frozen["signature"], "parameters": PARAMETERS,
                  "optimizer_updates": updates, "microsteps": len(schedule),
                  "effective_warmup_steps": 15, "lr_scheduler_total_updates": 150,
                  "schedule_sha256": signature(schedule)}
    write(logdir / "run_config.json", run_config)
    state = {"status": "loading", "started_at": stamp(), "arm": arm, "smoke": smoke,
             "optimizer_steps": 0, "microsteps_completed": 0, "skipped_overflow_updates": 0,
             "min_available_system_ram_bytes": guard()}
    write(logdir / "status.json", state)
    started = time.perf_counter()
    pipe = unet = optimizer = None
    trace_path = logdir / "microsteps.jsonl"
    losses = []
    try:
        pipe = _load_inpaint_pipeline(config)
        if pipe.unet.config.in_channels != 9:
            raise RuntimeError("This experiment requires the pretrained9-channel inpaint UNet")
        for component in (pipe.unet, pipe.vae, pipe.text_encoder, pipe.text_encoder_2):
            component.requires_grad_(False)
        del component
        # Reset here: pipeline construction must not perturb adapter initialization.
        set_seed(42)
        unet = get_peft_model(pipe.unet, LoraConfig(r=4, lora_alpha=4, lora_dropout=0.05,
                             target_modules=PARAMETERS["lora_targets"], bias="none"))
        for name, parameter in unet.named_parameters():
            if parameter.requires_grad:
                if "lora_" not in name:
                    raise RuntimeError(f"Unexpected trainable base parameter: {name}")
                parameter.data = parameter.data.float()
        initial = adapter_fingerprint(unet)
        if initial["parameters"] != 5806080:
            raise RuntimeError("Unexpected trainable parameter budget")
        initial_weights = {name: value.detach().cpu().contiguous().clone()
                           for name, value in get_peft_model_state_dict(unet).items()}
        save_file(initial_weights, str(logdir / "initial_adapter.safetensors"))
        del initial_weights
        write(logdir / "initial_adapter.json", initial)
        write(logdir / "initial_adapter_asset.json", {
            "sha256": sha(logdir / "initial_adapter.safetensors"), "fingerprint": initial})
        other = "retained" if arm == "masked" else "masked"
        otherdir = logroot / other
        if (otherdir / "initial_adapter.json").exists() and initial != read(otherdir / "initial_adapter.json"):
            raise RuntimeError("Paired LoRA initialization mismatch")
        peer_trace = None
        if (otherdir / "microsteps.jsonl").exists():
            if read(otherdir / "status.json")["status"] != "complete":
                raise RuntimeError("Do not compare against an incomplete or failed peer arm")
            peer_trace = [json.loads(line) for line in (otherdir / "microsteps.jsonl").read_text(encoding="utf-8").splitlines()]
            if len(peer_trace) != len(schedule):
                raise RuntimeError("Peer trace budget differs")
        with torch.no_grad():
            prompt, _, pooled, _ = pipe.encode_prompt(PROMPT, device="cpu", num_images_per_prompt=1,
                                                       do_classifier_free_guidance=False)
        prompt_record = {"prompt": PROMPT, "prompt_embeds_sha256": tensor_sha(prompt),
                         "pooled_prompt_embeds_sha256": tensor_sha(pooled)}
        prompt_path = logroot / "prompt.pt"
        if prompt_path.exists():
            saved = torch.load(prompt_path, map_location="cpu", weights_only=True)
            if tensor_sha(saved["prompt_embeds"]) != prompt_record["prompt_embeds_sha256"] or tensor_sha(saved["pooled_prompt_embeds"]) != prompt_record["pooled_prompt_embeds_sha256"]:
                raise RuntimeError("Prompt embeddings differ between paired arms")
        else:
            torch.save({"prompt_embeds": prompt.cpu(), "pooled_prompt_embeds": pooled.cpu()}, prompt_path)
        write(logdir / "prompt_record.json", {**prompt_record, "file_sha256": sha(prompt_path)})
        pipe.text_encoder = pipe.text_encoder_2 = None
        gc.collect()
        unet.enable_gradient_checkpointing()
        unet.to("cuda").train()
        pipe.vae.to(device="cuda", dtype=torch.float32).eval()
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()
        prompt, pooled = prompt.to("cuda"), pooled.to("cuda")
        scaling_factor = pipe.vae.config.scaling_factor
        noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
        if noise_scheduler.config.prediction_type not in {"epsilon", "v_prediction"}:
            raise RuntimeError("Unsupported diffusion prediction type")
        optimizer = torch.optim.AdamW([p for p in unet.parameters() if p.requires_grad], lr=2e-5, weight_decay=0.01)
        # Smoke executes exactly the first two updates of the formal LR path.
        # It does not accelerate warmup or compress the cosine schedule.
        lr_scheduler = get_scheduler("cosine", optimizer=optimizer, num_warmup_steps=15,
                                     num_training_steps=150)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
        optimizer.zero_grad(set_to_none=True)
        state["status"] = "training"
        with trace_path.open("x", encoding="utf-8") as trace:
            for item in schedule:
                step = item["microstep"]
                row = rows_by_id[item["sample_id"]]
                state["min_available_system_ram_bytes"] = min(state["min_available_system_ram_bytes"], guard())
                seeds = {label: stream_seed(step, label) for label in
                         ("flip", "clean_vae", "condition_vae", "target_noise", "noise_offset", "timestep", "dropout")}
                flip = random.Random(seeds["flip"]).random() < 0.5
                images = []
                for role in ("degraded", "clean", "mask"):
                    with Image.open(local_path(row[f"{role}_path"])) as opened:
                        image = ImageOps.exif_transpose(opened).convert("L" if role == "mask" else "RGB")
                    images.append(ImageOps.mirror(image) if flip else image)
                work, target_image, support_image, valid_image, fitted = inputs.prepare_pair(*images, 256)
                degraded = inputs.image_tensor(work, "cuda")
                clean = inputs.image_tensor(target_image, "cuda")
                support = inputs.mask_tensor(support_image, "cuda")
                valid = inputs.mask_tensor(valid_image, "cuda")
                if not bool(support.any()):
                    raise RuntimeError(f"Empty mask after256px preprocessing: {row['id']}")
                condition_image = degraded * (support < 0.5) if arm == "masked" else degraded

                def normal(shape, dtype, label):
                    generator = torch.Generator(device="cuda").manual_seed(seeds[label])
                    return torch.randn(shape, dtype=dtype, device="cuda", generator=generator)

                with torch.no_grad():
                    clean_dist = pipe.vae.encode(clean).latent_dist
                    condition_dist = pipe.vae.encode(condition_image).latent_dist
                    clean_epsilon = normal(clean_dist.mean.shape, clean_dist.mean.dtype, "clean_vae")
                    condition_epsilon = normal(condition_dist.mean.shape, condition_dist.mean.dtype, "condition_vae")
                    clean_latent = ((clean_dist.mean + clean_dist.std * clean_epsilon) * scaling_factor).to(torch.float16)
                    condition_latent = ((condition_dist.mean + condition_dist.std * condition_epsilon) * scaling_factor).to(torch.float16)
                noise_raw = normal(clean_latent.shape, clean_latent.dtype, "target_noise")
                offset = normal((1, clean_latent.shape[1], 1, 1), clean_latent.dtype, "noise_offset")
                noise = noise_raw + 0.1 * offset
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (1,), device="cuda",
                                          generator=torch.Generator(device="cuda").manual_seed(seeds["timestep"]))
                noisy_latent = noise_scheduler.add_noise(clean_latent, noise, timesteps)
                roles = inputs.build_latent_mask_roles(generation_support=support, loss_support=support,
                                                       size=clean_latent.shape[-2:], valid=valid)
                unet_mask = roles.unet_input.to(torch.float16)
                supervision_mask = roles.loss_supervision.to(torch.float16)
                height, width = clean.shape[-2:]
                time_ids = torch.tensor([[height, width, 0, 0, height, width]], device="cuda", dtype=prompt.dtype)
                target = noise if noise_scheduler.config.prediction_type == "epsilon" else noise_scheduler.get_velocity(clean_latent, noise, timesteps)
                tensors = {"clean_vae_epsilon": clean_epsilon, "condition_vae_epsilon": condition_epsilon,
                           "raw_target_noise": noise_raw, "noise_offset": offset, "target": target,
                           "clean_latent": clean_latent, "noisy_clean_latent": noisy_latent,
                           "timesteps": timesteps, "unet_mask": unet_mask, "loss_mask": supervision_mask,
                           "valid_mask": roles.valid_content, "time_ids": time_ids}
                for label, tensor in {**tensors, "condition_latent": condition_latent}.items():
                    if not bool(torch.isfinite(tensor).all()):
                        raise RuntimeError(f"Nonfinite input tensor: {label}")
                set_seed(seeds["dropout"] % (2**32))
                common = {**item, "seeds": seeds, "flip": flip, "fitted_size": list(fitted),
                          "working_size": [width, height], "hashes": {k: tensor_sha(v) for k, v in tensors.items()},
                          "dropout_cuda_rng_sha256": tensor_sha(torch.cuda.get_rng_state())}
                if peer_trace is not None and common != peer_trace[step - 1]["common"]:
                    raise RuntimeError(f"Paired stochastic inputs differ at microstep{step}")
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    model_input = torch.cat((noisy_latent, unet_mask, condition_latent), dim=1)
                    prediction = unet(model_input, timesteps, encoder_hidden_states=prompt,
                                      added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids}).sample
                    if not bool(torch.isfinite(prediction).all()):
                        raise RuntimeError("Nonfinite noise prediction")
                    loss, loss_values = _training_loss(prediction, target, noisy_latent, clean, timesteps,
                        noise_scheduler, pipe.vae, scaling_factor, config, None, supervision_mask,
                        roles.valid_content, fitted)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite training loss")
                scaler.scale(loss / 4).backward()
                update_record = None
                if step % 4 == 0:
                    scaler.unscale_(optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
                    if not bool(torch.isfinite(norm)):
                        state["skipped_overflow_updates"] += 1
                        raise RuntimeError("Nonfinite gradients: stop paired budget instead of skipping or extending training")
                    before_scale = scaler.get_scale()
                    used_lr = optimizer.param_groups[0]["lr"]
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() < before_scale:
                        state["skipped_overflow_updates"] += 1
                        raise RuntimeError("Unexpected AMP overflow: no final checkpoint will be saved")
                    lr_scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    state["optimizer_steps"] += 1
                    update_record = {"optimizer_step": state["optimizer_steps"], "gradient_norm_before_clip": float(norm),
                                     "learning_rate": used_lr, "amp_scale": scaler.get_scale()}
                loss_value = float(loss.detach())
                losses.append(loss_value)
                record = {"common": common, "common_sha256": signature(common),
                          "condition_image_sha256": tensor_sha(condition_image),
                          "condition_latent_sha256": tensor_sha(condition_latent),
                          "loss": loss_value, "loss_components": loss_values, "update": update_record}
                trace.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                trace.flush()
                state["microsteps_completed"] = step
                if step % 4 == 0:
                    state.update(elapsed_seconds=time.perf_counter() - started,
                                 peak_cuda_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
                                 peak_cuda_memory_reserved_bytes=torch.cuda.max_memory_reserved(), latest_loss=loss_value)
                    write(logdir / "status.json", state)
                    if state["optimizer_steps"] == 1 or state["optimizer_steps"] % 10 == 0 or step == len(schedule):
                        print(json.dumps({"arm": arm, "smoke": smoke, "update": state["optimizer_steps"],
                                          "total": updates, "loss": loss_value,
                                          "peak_gpu_GiB": torch.cuda.max_memory_allocated() / 2**30}), flush=True)
                # Release graph references before constructing the next step.
                del prediction, model_input, loss
        if state["optimizer_steps"] != updates or state["microsteps_completed"] != updates * 4 or state["skipped_overflow_updates"]:
            raise RuntimeError("Fixed training budget was not completed exactly")
        final_fingerprint = adapter_fingerprint(unet)
        if final_fingerprint == initial:
            raise RuntimeError("LoRA did not change during training")
        verify_frozen(check_data=True, check_base=False)
        pending = modeldir / "final_pending"
        unet.save_pretrained(pending, safe_serialization=True)
        save_adapter_metadata(pending, False, PARAMETERS["lora_targets"])
        inputs.save_preprocessing_contract(pending, "aspect_pad_v1", 256)
        write(pending / "condition_retention.json", {"arm": arm, "training_freeze_signature": frozen["signature"],
              "condition": frozen["config"]["factor"][arm], "requires_matching_inference_condition": True})
        pending.rename(modeldir / "final")
        state.update(status="complete", completed_at=stamp(), elapsed_seconds=time.perf_counter() - started,
                     peak_cuda_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
                     peak_cuda_memory_reserved_bytes=torch.cuda.max_memory_reserved())
        summary = {**state, "training_freeze_signature": frozen["signature"], "train_pairs": len(rows),
                   "training_sources": len({r["content_group"] for r in rows}), "holdout_images_used_in_training": 0,
                   "mean_microstep_loss": sum(losses) / len(losses), "last_update_mean_loss": sum(losses[-4:]) / 4,
                   "initial_adapter": initial, "final_adapter": final_fingerprint,
                   "initial_adapter_file_sha256": sha(logdir / "initial_adapter.safetensors"),
                   "adapter_sha256": sha(modeldir / "final/adapter_model.safetensors"),
                   "trace_sha256": sha(trace_path), "prompt_record": prompt_record,
                   "prediction_type": noise_scheduler.config.prediction_type,
                   "vae_scaling_factor": scaling_factor, "paired_inputs_verified_online": peer_trace is not None,
                   "claim": "Optimization check only" if smoke else "Bounded single-seed condition-retention pilot; no checkpoint selection or claim of blind generalization"}
        write(modeldir / "training_summary.json", summary)
        write(logdir / "training_summary.json", summary)
        write(logdir / "status.json", state)
        print(json.dumps({"complete": arm, "smoke": smoke, "updates": updates,
                          "adapter": relative(modeldir / "final"), "trace_sha256": summary["trace_sha256"]}), flush=True)
    except BaseException as error:
        state.update(status="failed", failed_at=stamp(), error=repr(error), traceback=traceback.format_exc(),
                     elapsed_seconds=time.perf_counter() - started)
        write(logdir / "status.json", state)
        raise
    finally:
        optimizer = unet = pipe = None
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()


def verify_pair(smoke_run_id=None):
    frozen, rows = verify_frozen(check_data=True, check_base=False)
    logroot, modelroot = run_roots(smoke_run_id)
    summaries = {arm: read(logroot / arm / "training_summary.json") for arm in ARMS}
    traces = {arm: [json.loads(line) for line in (logroot / arm / "microsteps.jsonl").read_text(encoding="utf-8").splitlines()] for arm in ARMS}
    expected = 8 if smoke_run_id else 600
    if any(summary["status"] != "complete" or summary["skipped_overflow_updates"] or
           summary["training_freeze_signature"] != frozen["signature"] for summary in summaries.values()):
        raise RuntimeError("Both paired arms must be complete and share one freeze")
    if summaries["masked"]["initial_adapter"] != summaries["retained"]["initial_adapter"]:
        raise RuntimeError("Different adapter initializations")
    if summaries["masked"]["prompt_record"] != summaries["retained"]["prompt_record"]:
        raise RuntimeError("Different prompt embeddings")
    if any(len(values) != expected for values in traces.values()):
        raise RuntimeError("Trace budget mismatch")
    for arm in ARMS:
        if sha(logroot / arm / "microsteps.jsonl") != summaries[arm]["trace_sha256"]:
            raise RuntimeError("Trace changed after training")
        if sha(modelroot / arm / "final/adapter_model.safetensors") != summaries[arm]["adapter_sha256"]:
            raise RuntimeError("Trained adapter changed")
        if sha(logroot / arm / "initial_adapter.safetensors") != summaries[arm]["initial_adapter_file_sha256"]:
            raise RuntimeError("Saved adapter initialization changed")
    differences = 0
    for a, b in zip(traces["masked"], traces["retained"]):
        if a["common"] != b["common"] or a["common_sha256"] != signature(a["common"]) or b["common_sha256"] != signature(b["common"]):
            raise RuntimeError("Paired random inputs or target hashes differ")
        differences += a["condition_latent_sha256"] != b["condition_latent_sha256"]
    if differences != expected:
        raise RuntimeError("Condition intervention did not change every training latent")
    result = {"status": "passed", "training_freeze_signature": frozen["signature"],
              "smoke": smoke_run_id is not None, "matched_microsteps": expected,
              "condition_latents_differ": differences, "same_initial_lora": True,
              "same_prompt_embeddings": True, "zero_skipped_updates": True,
              "trace_sha256": {arm: summaries[arm]["trace_sha256"] for arm in ARMS}}
    write(logroot / "training_pair_audit.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--check-imports", action="store_true")
    action.add_argument("--verify-pair", action="store_true")
    action.add_argument("--arm", choices=ARMS)
    parser.add_argument("--smoke", action="store_true", help="Exactly2 updates, in an isolated smoke directory")
    parser.add_argument("--smoke-run-id", help="Use the same explicit ID for both smoke arms and their pair audit")
    args = parser.parse_args()
    if args.smoke_run_id and not args.smoke:
        parser.error("--smoke-run-id requires --smoke")
    if args.smoke and (args.freeze or args.check_imports):
        parser.error("Smoke is a training/pair-audit option")
    if args.smoke and not args.smoke_run_id:
        if args.verify_pair:
            parser.error("Smoke pair audit requires its existing --smoke-run-id")
        args.smoke_run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
        print(json.dumps({"smoke_run_id": args.smoke_run_id}), flush=True)
    if args.check_imports:
        check_imports()
    elif args.freeze:
        freeze()
    elif args.verify_pair:
        verify_pair(args.smoke_run_id)
    else:
        train(args.arm, args.smoke_run_id)


if __name__ == "__main__":
    main()
