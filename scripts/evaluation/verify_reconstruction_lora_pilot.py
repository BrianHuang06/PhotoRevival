"""Independent CPU audit of the reconstruction-LoRA training experiment.

Does not import the trainer or its loss/preprocessing helpers. Reconstructs
the training masks, timestep gate, loss arithmetic, schedule and fingerprints
from saved artifacts; reads saved adapter tensors on CPU. Never runs inference.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import traceback

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/reconstruction_lora_pilot_20261017"
MODELS = ROOT / "models/checkpoints/reconstruction_lora_pilot_20261017"
ARMS = ("noise", "reconstruction")
LEVELS = ("light", "medium", "heavy")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def local(value):
    path = (ROOT / value).resolve()
    path.relative_to(ROOT.resolve())
    return path


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def array_hash(array, torch_dtype):
    import numpy as np
    data = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(torch_dtype.encode())
    h.update(str(tuple(data.shape)).encode())
    h.update(data.tobytes())
    return h.hexdigest()


def close(actual, expected, label, *, absolute=2e-6, relative_tolerance=2e-5):
    if not math.isfinite(float(actual)) or not math.isfinite(float(expected)):
        raise AssertionError(f"Nonfinite {label}: {actual} vs {expected}")
    if not math.isclose(float(actual), float(expected), rel_tol=relative_tolerance, abs_tol=absolute):
        raise AssertionError(f"Different {label}: {actual} vs {expected}")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def verify_protocol():
    p = read(OUT / "protocol.json")
    digest = sha(OUT / "protocol.json")
    require(digest == (OUT / "protocol.sha256").read_text(encoding="ascii").strip(), "Protocol digest mismatch")
    rows = p["samples"]
    require(len(rows) == 1749 and len({row["id"] for row in rows}) == 1749, "Protocol sample counts/uniqueness")
    require(Counter(row["group"] for row in rows) == Counter(train=1713, dev=36), "Protocol group counts")
    groups = {group: [row for row in rows if row["group"] == group] for group in ("train", "dev")}
    for group, expected_sources in (("train", 571), ("dev", 12)):
        require(len({row["source_id"] for row in groups[group]}) == expected_sources, f"Wrong {group} source count")
        by_source = defaultdict(list)
        for row in groups[group]:
            by_source[row["source_id"]].append(row)
            require(row["original_split"] == ("train" if group == "train" else "validation"), "Unexpected source split")
        require(all(Counter(row["level"] for row in source) == Counter(LEVELS) for source in by_source.values()), "Missing or repeated severity")
    for field in ("source_id", "content_group", "clean_sha256", "clean_decoded_sha256"):
        require(not ({row[field] for row in groups["train"]} & {row[field] for row in groups["dev"]}), f"Train/dev overlap: {field}")
    historical = read(local("artifacts/evaluations/qkvout_full_epoch_step429_seed42/samples.json"))
    require({row["id"] for row in groups["dev"]} == {row["sample_id"] for row in historical}, "Development selection differs from old list")
    cache = {}
    for row in rows:
        for role in ("clean", "degraded", "mask"):
            path = local(row[f"{role}_path"])
            if path not in cache:
                cache[path] = sha(path)
            require(cache[path] == row[f"{role}_sha256"], f"Protocol image hash mismatch: {row['id']} {role}")
    for path, record in p["source_assets"].items():
        require(sha(local(path)) == record["sha256"], f"Protocol source asset changed: {path}")
    require(p["training"]["reconstruction_loss"]["weight"] == 0.1, "Protocol image loss weight")
    require(p["training"]["reconstruction_loss"]["maximum_timestep_inclusive"] == 399, "Protocol timestep gate")
    return p, digest, {"status": "passed", "pairs": len(rows), "train_sources": 571, "dev_sources": 12,
                       "input_files_hashed": len(cache), "sealed_test_files_opened": 0}


def verify_freeze(p, digest):
    frozen = read(OUT / "training_freeze.json")
    f = frozen["config"]
    require(signature(f) == frozen["signature"], "Training freeze signature mismatch")
    require(f["protocol_sha256"] == digest, "Training freeze protocol binding mismatch")
    for path, expected in f["source_sha256"].items():
        require(sha(local(path)) == expected, f"Frozen training code changed: {path}")
    for path, record in f["initial_assets"].items():
        require(sha(local(path)) == record["sha256"], f"Starting checkpoint changed: {path}")
    params = f["parameters"]
    for key in ("resolution", "preprocessing_version", "lora_r", "lora_alpha", "lora_dropout", "lora_targets",
                "learning_rate", "weight_decay", "gradient_accumulation", "optimizer_updates", "scheduler",
                "warmup_steps", "noise_offset", "snr_gamma", "mask_context_weight", "seed", "prompt"):
        require(params[key] == p["training"][key], f"Frozen parameter differs from protocol: {key}")
    require(params["reconstruction_weight"] == 0.1 and params["reconstruction_max_timestep"] == 399,
            "Frozen reconstruction gate/weight differs")
    train = sorted((row for row in p["samples"] if row["group"] == "train"), key=lambda row: row["id"])
    require(f["train_ids"] == [row["id"] for row in train], "Frozen eligible training data differs")
    shuffled = list(range(len(train)))
    random.Random(42).shuffle(shuffled)
    expected_schedule = [{"microstep": i + 1, "epoch": 0, "epoch_position": i,
                          "sample_id": train[index]["id"]} for i, index in enumerate(shuffled[:600])]
    require(f["train_schedule"] == expected_schedule, "Frozen training schedule mismatch")
    return frozen


def check_saved_adapter(initial_path, final_path, source_path):
    import numpy as np
    from safetensors.numpy import load_file
    initial, final, source = (load_file(str(path)) for path in (initial_path, final_path, source_path))
    require(set(initial) == set(final) == set(source), "Adapter tensor names differ")
    changed, squared = 0, 0.0
    for name in initial:
        a, b, c = initial[name], final[name], source[name]
        require(a.shape == b.shape == c.shape, f"Adapter shape differs: {name}")
        require(np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(c).all(), f"Nonfinite adapter: {name}")
        require(np.array_equal(a, c.astype(a.dtype)), f"Initial adapter tensor differs from old checkpoint: {name}")
        changed += not np.array_equal(a, b)
        squared += float(np.square(b.astype(np.float64) - a.astype(np.float64)).sum())
    require(changed > 0 and squared > 0, "Final adapter did not change")
    require(sum(value.size for value in initial.values()) == 5806080, "Unexpected adapter parameter count")
    return {"tensors": len(initial), "parameters": 5806080, "initial_exactly_matches_old": True,
            "changed_tensors": int(changed), "l2_parameter_change": squared ** 0.5}


def expected_step_images(row, flip):
    import numpy as np
    from PIL import Image, ImageOps
    values = {}
    for role in ("clean", "degraded", "mask"):
        with Image.open(local(row[f"{role}_path"])) as image:
            image = ImageOps.exif_transpose(image).convert("L" if role == "mask" else "RGB")
            image = image.resize((256, 256), Image.Resampling.NEAREST if role == "mask" else Image.Resampling.LANCZOS)
            array = np.array(image, dtype=np.float32)
        if role == "mask":
            array = (array / 255)[None, None]
        else:
            array = (array / 127.5 - 1).transpose(2, 0, 1)[None]
        if flip:
            array = array[..., ::-1].copy()
        values[role] = np.ascontiguousarray(array)
    latent = values["mask"].reshape(1, 1, 32, 8, 32, 8).max(axis=(3, 5)).astype(np.float16)
    return {
        "pixel_support": array_hash(values["mask"], "torch.float32"),
        "clean_image": array_hash(values["clean"], "torch.float32"),
        "unet_mask": array_hash(latent, "torch.float16"),
        "loss_mask": array_hash(latent, "torch.float16"),
        "condition_image": array_hash(values["degraded"] * (values["mask"] < 0.5), "torch.float32"),
        "latent_mask_coverage": float(latent.astype(np.float32).mean()),
    }


def noise_schedule(frozen):
    # Recreate the DDPM definition with CPU tensors, without importing Diffusers
    # or any project loss function. CUDA is explicitly hidden for this process.
    import torch
    path = local(frozen["config"]["base_path"]) / "scheduler/scheduler_config.json"
    config = read(path)
    require(config["beta_schedule"] == "scaled_linear" and config["prediction_type"] == "epsilon", "Unexpected noise schedule")
    betas = torch.linspace(config["beta_start"] ** 0.5, config["beta_end"] ** 0.5,
                           config["num_train_timesteps"], dtype=torch.float32).square()
    alpha = torch.cumprod(1 - betas, dim=0)
    snr = alpha / (1 - alpha).clamp_min(1e-8)
    weights = torch.minimum(snr, torch.full_like(snr, 5)) / snr.clamp_min(1e-8)
    require(not torch.cuda.is_initialized(), "Verifier must never initialize CUDA")
    return alpha.numpy(), weights.numpy()


def verify_loss_probe(logdir, frozen, trace, scheduler_alpha):
    import numpy as np
    from safetensors.numpy import load_file
    tensor_path = logdir / "reconstruction_loss_probe.safetensors"
    record_path = logdir / "reconstruction_loss_probe.json"
    require(tensor_path.exists() and record_path.exists(), "Required smoke numerical reconstruction witness missing")
    record = read(record_path)
    values = load_file(str(tensor_path))
    # Probe is written only by the first active smoke step. Its tensors are a
    # separate numerical witness; no trainer formulas are imported here.
    required = {"noisy_latent", "prediction", "alpha", "predicted_clean_latent", "decoded", "clean", "support", "scaling_factor"}
    require(required <= set(values), "Incomplete reconstruction numerical probe")
    require(all(np.isfinite(value).all() for value in values.values()), "Nonfinite reconstruction probe")
    require(record["training_freeze_signature"] == frozen["signature"], "Numerical probe freeze binding differs")
    require(record["sha256"] == sha(tensor_path), "Reconstruction numerical probe hash mismatch")
    require(0 <= record["timestep"] <= 399, "Reconstruction probe outside timestep gate")
    step = record["microstep"]
    require(1 <= step <= len(trace), "Numerical probe microstep outside trace")
    trace_row = trace[step-1]
    require(trace_row["common"]["hashes"]["timesteps"] == array_hash(np.array([record["timestep"]], dtype=np.int64), "torch.int64"),
            "Numerical probe timestep differs from trace")
    for name, trace_name, dtype in (("noisy_latent", "noisy_clean_latent", "torch.float16"),
                                    ("clean", "clean_image", "torch.float32"), ("support", "pixel_support", "torch.float32")):
        require(array_hash(values[name], dtype) == trace_row["common"]["hashes"][trace_name], f"Numerical witness input differs: {name}")
    require(record["noise_weight"] == 1 and record["reconstruction_weight"] == 0.1, "Numerical probe loss weights differ")
    vae_config = read(local(frozen["config"]["base_path"]) / "vae/config.json")
    close(float(values["scaling_factor"]), vae_config["scaling_factor"], "VAE scaling factor", absolute=1e-12)
    alpha = values["alpha"].astype(np.float32)
    require(alpha.shape == (1, 1, 1, 1), "Unexpected alpha tensor shape")
    close(float(alpha.item()), float(scheduler_alpha[record["timestep"]]), "Independent DDPM cumulative alpha", absolute=1e-7)
    expected = (values["noisy_latent"].astype(np.float32) - np.sqrt(1-alpha) * values["prediction"].astype(np.float32)) / np.sqrt(alpha)
    require(np.allclose(expected, values["predicted_clean_latent"], rtol=2e-5, atol=2e-5), "Predicted x0 formula mismatch")
    mask = values["support"].astype(np.float64)
    require(np.isin(mask, [0, 1]).all() and mask.sum() > 0, "Probe support not binary/nonempty")
    absolute = np.abs(values["decoded"].astype(np.float64) - values["clean"].astype(np.float64)) / 2
    loss = float((absolute * mask).sum() / (3 * mask.sum()))
    close(record["l1"], loss, "decoded masked reconstruction L1")
    close(record["noise_mse"], trace_row["loss_components"]["mse"], "Probe noise loss vs trace")
    close(record["l1"], trace_row["loss_components"]["reconstruction_l1"], "Probe reconstruction loss vs trace")
    close(record["total_loss"], record["noise_mse"] + 0.1 * loss, "probe combined loss")
    close(record["total_loss"], trace_row["loss"], "Probe total loss vs trace")
    return {"status": "passed", "x0_formula": True, "masked_rgb_l1": loss,
            "support_pixels": int(mask.sum()), "timestep": record["timestep"],
            "decoded_unclamped_min": float(values["decoded"].min()), "decoded_unclamped_max": float(values["decoded"].max()),
            "limitations": "Independently recomputes x0 and loss from saved decoder output; does not rerun the large VAE on CPU"}


def verify_training(p, frozen, smoke_id, smoke_updates):
    import numpy as np
    logroot = OUT if smoke_id is None else OUT / "smoke" / smoke_id
    modelroot = MODELS if smoke_id is None else MODELS / "smoke" / smoke_id
    if smoke_id is None:
        expected_updates = 150
    else:
        expected_updates = read(logroot / "noise/run_config.json")["optimizer_updates"]
        require(isinstance(expected_updates, int) and 2 <= expected_updates <= 150, "Invalid smoke update budget")
        require(read(logroot / "reconstruction/run_config.json")["optimizer_updates"] == expected_updates,
                "Smoke arms have different declared budgets")
        if smoke_updates is not None:
            require(smoke_updates == expected_updates, "Explicit smoke budget differs from saved run")
    expected_microsteps = expected_updates * 4
    schedule = frozen["config"]["train_schedule"][:expected_microsteps]
    row_by_id = {row["id"]: row for row in p["samples"] if row["group"] == "train"}
    source_path = local(frozen["config"]["initial_adapter_path"]) / "adapter_model.safetensors"
    summaries, traces, adapter_records = {}, {}, {}
    for arm in ARMS:
        logdir, modeldir = logroot / arm, modelroot / arm
        summary = read(logdir / "training_summary.json")
        config = read(logdir / "run_config.json")
        require(summary["status"] == "complete", f"Incomplete arm: {arm}")
        require(summary["optimizer_steps"] == expected_updates and summary["microsteps_completed"] == expected_microsteps,
                f"Wrong budget: {arm}")
        require(summary["skipped_overflow_updates"] == 0, f"Skipped update: {arm}")
        require(summary["training_freeze_signature"] == frozen["signature"] == config["training_freeze_signature"], "Arm freeze mismatch")
        require(config["schedule_sha256"] == signature(schedule), "Arm schedule signature mismatch")
        require(summary["dev_images_used_in_training"] == 0, "Development images used in training")
        require(summary["frozen_weight_gradients_absent"], "Frozen weight gradient guard failed")
        require(config["optimizer_updates"] == expected_updates and config["microsteps"] == expected_microsteps, "Run config budget mismatch")
        for file, field in ((logdir / "microsteps.jsonl", "trace_sha256"),
                            (logdir / "initial_adapter.safetensors", "initial_adapter_file_sha256"),
                            (modeldir / "final/adapter_model.safetensors", "adapter_sha256")):
            require(sha(file) == summary[field], f"Saved {field} differs: {arm}")
        adapter_records[arm] = check_saved_adapter(logdir / "initial_adapter.safetensors",
            modeldir / "final/adapter_model.safetensors", source_path)
        require(read(modeldir / "training_summary.json") == summary, "Model/log summary differs")
        summaries[arm] = summary
        traces[arm] = [json.loads(line) for line in (logdir / "microsteps.jsonl").read_text(encoding="utf-8").splitlines()]
        require(len(traces[arm]) == expected_microsteps, "Trace length differs")
    require(summaries["noise"]["prompt_record"] == summaries["reconstruction"]["prompt_record"], "Prompt embeddings differ")
    timestep_by_hash = {array_hash(np.array([t], dtype=np.int64), "torch.int64"): t for t in range(1000)}
    scheduler_alpha, weights = noise_schedule(frozen)
    active = 0
    all_timesteps = []
    for index, (a, b, item) in enumerate(zip(traces["noise"], traces["reconstruction"], schedule), start=1):
        require(a["common"] == b["common"], f"Paired common inputs differ at {index}")
        common = a["common"]
        require(all(common[key] == value for key, value in item.items()), f"Sample order mismatch at {index}")
        require(a["common_sha256"] == b["common_sha256"] == signature(common), "Common record signature mismatch")
        require(common["fitted_size"] == common["working_size"] == [256, 256], "Training geometry mismatch")
        for label in ("flip", "clean_vae", "condition_vae", "target_noise", "noise_offset", "timestep", "dropout"):
            material = f"reconstruction-lora-v1|42|{index}|{label}".encode()
            expected_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little") % (2**63 - 1)
            require(common["seeds"][label] == expected_seed, f"Labelled seed differs at {index}/{label}")
        require(common["flip"] == (random.Random(common["seeds"]["flip"]).random() < 0.5), "Horizontal flip decision mismatch")
        timestep = timestep_by_hash.get(common["hashes"]["timesteps"])
        require(timestep is not None, "Saved timestep hash is not an integer in [0,999]")
        eligible = timestep <= 399
        all_timesteps.append(timestep)
        require(common["reconstruction_timestep_eligible"] == eligible, "Incorrect reconstruction timestep gate")
        active += eligible
        expected_images = expected_step_images(row_by_id[item["sample_id"]], common["flip"])
        for name in ("pixel_support", "clean_image", "unet_mask", "loss_mask"):
            require(common["hashes"][name] == expected_images[name], f"Independent image/mask tensor mismatch: {index}/{name}")
        require(a["condition_image_sha256"] == b["condition_image_sha256"] == expected_images["condition_image"], "Condition image differs")
        require(a["condition_latent_sha256"] == b["condition_latent_sha256"] == common["hashes"]["condition_latent"], "Condition latent differs")
        for arm, record in (("noise", a), ("reconstruction", b)):
            loss = record["loss_components"]
            require(loss["reconstruction_active"] == (arm == "reconstruction" and eligible), "Unexpected image-loss activation")
            require(loss["reconstruction_weight"] == (0.1 if arm == "reconstruction" else 0), "Wrong logged image-loss weight")
            close(loss["latent_mask_coverage"], expected_images["latent_mask_coverage"], "latent mask coverage", absolute=1e-7)
            expected_mse = (loss["damage_mse"] + 0.05 * loss["context_mse"]) * float(weights[timestep])
            close(loss["mse"], expected_mse, f"MinSNR noise loss at {arm}/{index}")
            reconstruction = loss.get("reconstruction_l1", 0)
            require(reconstruction >= 0 and math.isfinite(reconstruction), "Invalid reconstruction L1")
            if not loss["reconstruction_active"]:
                require(reconstruction == 0, "Inactive reconstruction branch has nonzero loss")
            else:
                require("reconstruction_l1" in loss, "Active reconstruction branch lacks loss")
            close(record["loss"], loss["mse"] + (0.1 * reconstruction if arm == "reconstruction" else 0),
                  f"combined loss at {arm}/{index}")
            if index % 4:
                require(record["update"] is None, "Unexpected optimizer update before accumulation")
            else:
                update = record["update"]
                number = index // 4
                require(update["optimizer_step"] == number, "Optimizer update numbering mismatch")
                previous = number - 1
                multiplier = previous / 15 if previous < 15 else 0.5 * (1 + math.cos(math.pi * (previous - 15) / 135))
                close(update["learning_rate"], 2e-5 * multiplier, "warmup/cosine learning rate", absolute=1e-12)
                require(math.isfinite(update["gradient_norm_before_clip"]) and update["gradient_norm_before_clip"] >= 0, "Invalid gradient norm")
                require(update["amp_scale"] >= 1024, "AMP overflow scale decrease")
        if a["update"]:
            require(a["update"]["learning_rate"] == b["update"]["learning_rate"], "Paired LR mismatch")
    require(active > 0 and summaries["noise"]["reconstruction_active_microsteps"] == 0, "Wrong noise-arm reconstruction count")
    require(summaries["reconstruction"]["reconstruction_active_microsteps"] == active, "Wrong reconstruction activation count")
    for arm in ARMS:
        close(summaries[arm]["mean_microstep_loss"], sum(row["loss"] for row in traces[arm]) / expected_microsteps, "Mean loss summary")
        close(summaries[arm]["last_update_mean_loss"], sum(row["loss"] for row in traces[arm][-4:]) / 4, "Last update loss summary")
    probe = None
    if smoke_id:
        gradient = read(logroot / "reconstruction/reconstruction_gradient_probe.json")
        require(0 <= gradient["timestep"] <= 399 and gradient["decoded_requires_grad"], "Invalid reconstruction gradient witness")
        require(gradient["unweighted_lora_gradient_l2_norm"] > 0 and gradient["parameters_with_nonzero_gradient"] > 0,
                "No nonzero reconstruction gradient into LoRA")
        require(gradient["vae_parameters_trainable"] == 0, "VAE became trainable")
        probe = verify_loss_probe(logroot / "reconstruction", frozen, traces["reconstruction"], scheduler_alpha)
    pair_audit_path = logroot / "training_pair_audit.json"
    if pair_audit_path.exists():
        paired = read(pair_audit_path)
        require(paired["status"] == "passed" and paired["matched_microsteps"] == expected_microsteps,
                "Trainer's pair audit disagrees")
    return {"status": "passed", "smoke_run_id": smoke_id, "optimizer_updates_per_arm": expected_updates,
            "matched_microsteps": expected_microsteps, "independently_reconstructed_masks": expected_microsteps,
            "timesteps_verified_by_hash": expected_microsteps, "reconstruction_active_microsteps": active,
            "initial_and_final_adapter_checks": adapter_records, "reconstruction_numerical_probe": probe,
            "loss_arithmetic_verified": True, "learning_rate_schedule_verified": True,
            "training_freeze_signature": frozen["signature"],
            "limitations": ["Does not independently reproduce CUDA random draws; verifies saved actual paired tensor hashes and labelled seed recipe.",
                            "Frozen-base gradient absence is a checked trainer guard recorded in summaries; no full base weight snapshot is saved.",
                            "Large base checkpoint bytes were frozen and checked by the trainer; this independent CPU audit verifies code, protocol, input files and adapter bytes."]}


def verify_evaluation(p, frozen):
    import cv2
    import importlib.metadata
    import numpy as np
    from PIL import Image
    from skimage.metrics import structural_similarity
    from html.parser import HTMLParser
    from urllib.parse import unquote, urlparse

    methods, references, seeds = ("old", "noise", "reconstruction"), ("input", "telea"), (42, 817)
    scores = ("full_mse", "full_psnr_db", "masked_mse", "masked_psnr_db", "full_ssim", "outside_change_mae")
    expected_settings = {"target_size": 256, "stage1_strength": 0.4, "stage2_strength": 0.0,
                         "num_inference_steps": 10, "actual_steps": 4, "guidance_scale": 7.5,
                         "use_swinir": False, "blend_factor": 1.0, "mode": "restore",
                         "prompt_stage1": "restored old photo, repaired, clean, no scratches"}
    inference = read(OUT / "inference_config.json")
    config = inference["config"]
    require(signature(config) == inference["signature"], "Evaluator signature mismatch")
    require(config["protocol_sha256"] == sha(OUT / "protocol.json"), "Evaluator protocol binding mismatch")
    require(config["settings"] == expected_settings and config["methods"] == list(methods) and config["seeds"] == list(seeds), "Evaluator settings differ")
    for path, digest in config["code_sha256"].items():
        require(sha(path) == digest, f"Frozen evaluation code changed: {path}")
    for path, digest in config["base_sha256"].items():
        require(sha(local(path)) == digest, f"Frozen evaluation base weights changed: {path}")
    for package, version in config["versions"].items():
        require(importlib.metadata.version(package) == version, f"Dependency version differs: {package}")
    training_validation = read(OUT / "validation/training.json")
    require(training_validation["status"] == "passed" and training_validation["protocol_sha256"] == config["protocol_sha256"],
            "Independent formal training validation must pass first")
    require(training_validation["training_audit"]["training_freeze_signature"] == frozen["signature"], "Training validation freeze differs")
    method_configs = {}
    for method in methods:
        wrapped = read(OUT / "evaluation_configs" / f"{method}.json")
        mc = wrapped["config"]
        require(signature(mc) == wrapped["signature"], f"Method signature mismatch: {method}")
        require(mc["method"] == method and mc["settings"] == expected_settings and mc["smoke"] is False,
                f"Wrong method declaration: {method}")
        require(mc["evaluator_signature"] == inference["signature"] and mc["protocol_sha256"] == config["protocol_sha256"], "Method/evaluator binding mismatch")
        for path, digest in mc["adapter_sha256"].items():
            require(sha(local(path)) == digest, f"Inference adapter changed: {path}")
        audit = mc["training_audit"]
        require(sha(local(audit["path"])) == audit["sha256"] and audit["training_freeze_sha256"] == sha(OUT / "training_freeze.json"),
                "Inference training audit binding differs")
        for arm, checked in audit["verified"].items():
            require(sha(OUT / arm / "training_summary.json") == checked["summary_sha256"], "Bound training summary changed")
            require(sha(OUT / arm / "microsteps.jsonl") == checked["trace_sha256"], "Bound training trace changed")
            require(sha(MODELS / arm / "final/adapter_model.safetensors") == checked["adapter_sha256"], "Bound training adapter changed")
        require(read(OUT / "evaluation_status" / f"{method}.json")["status"] == "complete", f"Inference incomplete: {method}")
        method_configs[method] = wrapped

    def picture(path, mode="RGB"):
        with Image.open(path) as image:
            return image.convert(mode)

    def independent_metrics(target, output, original, mask):
        c = np.asarray(target, dtype=np.float64)
        o = np.asarray(output, dtype=np.float64)
        d = np.asarray(original, dtype=np.float64)
        m = np.asarray(mask) != 0
        require(c.shape == o.shape == d.shape and c.shape[:2] == m.shape and m.any(), "Bad metric image dimensions/support")
        diff = o - c
        full = float(np.sum(diff * diff) / diff.size)
        selected = diff[m]
        damaged = float(np.sum(selected * selected) / selected.size)
        return {"full_mse": full, "masked_mse": damaged,
                "full_psnr_db": None if full == 0 else 20 * math.log10(255) - 10 * math.log10(full),
                "masked_psnr_db": None if damaged == 0 else 20 * math.log10(255) - 10 * math.log10(damaged),
                "full_ssim": float(structural_similarity(c, o, data_range=255, channel_axis=2)),
                "outside_change_mae": float(np.abs(o-d)[~m].mean()) if (~m).any() else None,
                "damaged_pixels": int(m.sum()), "outside_pixels": int((~m).sum())}

    def compare_numeric_dict(actual, expected, label):
        require(set(actual) == set(expected), f"Keys differ: {label}")
        for key, value in expected.items():
            if value is None:
                require(actual[key] is None, f"Expected null: {label}/{key}")
            else:
                close(actual[key], value, f"{label}/{key}", absolute=1e-8, relative_tolerance=1e-10)

    rows = [row for row in p["samples"] if row["group"] == "dev"]
    records, checked_outputs = [], 0
    for row in rows:
        clean, original, support = (picture(local(row[role + "_path"]), "L" if role == "mask" else "RGB")
                                     for role in ("clean", "degraded", "mask"))
        scale = 256 / max(original.size)
        fitted = tuple(max(1, round(value * scale)) for value in original.size)
        resized = original.resize(fitted, Image.Resampling.LANCZOS)
        work = Image.fromarray(np.pad(np.asarray(resized), ((0, (-fitted[1]) % 64), (0, (-fitted[0]) % 64), (0, 0)), mode="edge"))
        work_mask = Image.new("L", work.size, 0)
        work_mask.paste(support.resize(fitted, Image.Resampling.NEAREST), (0, 0))
        require(work_mask.getbbox() is not None, "Empty inference mask")
        for method in (*references, *methods):
            for seed in ((None,) if method in references else seeds):
                name = method if seed is None else f"{method}__seed{seed}"
                record_path = OUT / "predictions" / row["id"] / name / "record.json"
                record = read(record_path)
                require((record["id"], record["source_id"], record["level"], record["method"], record["seed"])
                        == (row["id"], row["source_id"], row["level"], method, seed), "Prediction identity mismatch")
                expected_sig = signature({"evaluation": inference["signature"], "method": method, "row": row, "seed": None}) if method in references else signature(
                    {"config_signature": method_configs[method]["signature"], "row": row, "seed": seed})
                require(record["inference_signature"] == expected_sig, "Prediction signature mismatch")
                expected_output_names = {"writeback"} if method in references else {"writeback", "raw_working", "raw_native"}
                require(set(record["outputs"]) == expected_output_names, "Missing/unexpected prediction output")
                pictures = {}
                for key, artifact in record["outputs"].items():
                    path = local(artifact["path"])
                    require(path.parent == record_path.parent, "Prediction output is in another sample directory")
                    require(sha(path) == artifact["sha256"], "Output image hash mismatch")
                    pictures[key] = picture(path)
                    require(list(pictures[key].size) == artifact["size"], "Saved output dimensions differ")
                    checked_outputs += 1
                metrics = independent_metrics(clean, pictures["writeback"], original, support)
                compare_numeric_dict(record["primary_metrics"], metrics, "primary pixel metrics")
                require(metrics["outside_change_mae"] in (None, 0.0), "Writeback changed unselected original pixels")
                if method in references:
                    expected = original if method == "input" else Image.fromarray(cv2.inpaint(np.asarray(original), np.asarray(support), 3, cv2.INPAINT_TELEA))
                    require(np.array_equal(np.asarray(pictures["writeback"]), np.asarray(expected)), "Reference output is not the declared algorithm")
                else:
                    require(record["smoke"] is False and record["config_signature"] == method_configs[method]["signature"], "Model prediction config mismatch")
                    raw = pictures["raw_working"]
                    require(raw.size == work.size, "Raw working image dimensions differ")
                    projected_raw = raw.crop((0, 0, *fitted)).resize(original.size, Image.Resampling.LANCZOS)
                    require(np.array_equal(np.asarray(projected_raw), np.asarray(pictures["raw_native"])), "Raw native projection differs")
                    work_composite = Image.composite(raw, work, work_mask)
                    projected_composite = work_composite.crop((0, 0, *fitted)).resize(original.size, Image.Resampling.LANCZOS)
                    expected = Image.composite(projected_composite, original, support)
                    require(np.array_equal(np.asarray(expected), np.asarray(pictures["writeback"])), "Double-composited final output differs")
                    raw_metrics = independent_metrics(clean, pictures["raw_native"], original, support)
                    compare_numeric_dict(record["raw_metrics"], raw_metrics, "raw pixel metrics")
                    stats = record["stats"]
                    require(stats["original_size"] == list(original.size) and stats["fitted_size"] == list(fitted) and stats["working_size"] == list(work.size), "Inference geometry stats differ")
                    require(stats["work_image_sha256"] == hashlib.sha256(work.tobytes()).hexdigest() and stats["work_mask_sha256"] == hashlib.sha256(work_mask.tobytes()).hexdigest(), "Inference work image/mask fingerprints differ")
                    require(stats["actual_steps"] == 4 and len(stats["timesteps"]) == 4 and stats["audited_adapter_forwards"] > 0
                            and stats["largest_audited_adapter_contribution"] > 0, "Missing actual diffusion/LoRA computation witness")
                    runtime = stats["adapter_runtime"]
                    require(runtime["scale"] == 1.0 and runtime["active_adapter"] == "default"
                            and runtime["exact_saved_tensors_matched"] == 2 * runtime["active_projections"] > 0, "Adapter not active as declared")
                records.append(record)
    require(len(records) == 288 and checked_outputs == 720, "Incomplete independent output audit")
    record_key = lambda record: (record["id"], record["method"], record["seed"])
    lookup = {record_key(record): record for record in records}
    require(len(lookup) == 288, "Duplicate records")
    exported = read(OUT / "evaluation_records.json")
    require(len(exported) == 288 and {record_key(record): record for record in exported} == lookup, "Exported evaluation records differ")
    paired = 0
    for row in rows:
        for seed in seeds:
            arms = [lookup[(row["id"], method, seed)]["stats"] for method in methods]
            for field in ("first_latent_sha256", "mask_sha256", "condition_sha256", "text_sha256", "pooled_sha256", "work_image_sha256", "work_mask_sha256"):
                require(len({arm[field] for arm in arms}) == 1, f"Three-arm inference inputs differ: {field}")
            require(len({tuple(arm["timesteps"]) for arm in arms}) == 1, "Three-arm timesteps differ")
            paired += 1

    def aggregate(metric_name):
        per_source = []
        for source_id in sorted({row["source_id"] for row in rows}):
            for method in (*references, *methods):
                members = [r for r in records if r["source_id"] == source_id and r["method"] == method and metric_name in r]
                if not members:
                    continue
                expected = 3 if method in references else 6
                require(len(members) == expected, "Source group observation count differs")
                source = {"source_id": source_id, "method": method, "observations": expected}
                for metric in scores:
                    values = [member[metric_name][metric] for member in members if member[metric_name][metric] is not None]
                    source[metric] = math.fsum(values)/len(values) if values else None
                per_source.append(source)
        means = {}
        for method in (*references, *methods):
            members = [source for source in per_source if source["method"] == method]
            if not members:
                continue
            require(len(members) == 12, "Source-balanced estimate lacks sources")
            means[method] = {"n_sources": 12}
            for metric in scores:
                values = [source[metric] for source in members if source[metric] is not None]
                means[method][metric] = math.fsum(values)/len(values) if values else None
        return per_source, means

    source_rows, means = aggregate("primary_metrics")
    raw_source_rows, raw_means = aggregate("raw_metrics")
    summary = read(OUT / "evaluation_summary.json")
    require(summary["status"] == "complete" and summary["missing"] == [], "Final summary incomplete")
    require(summary["protocol_sha256"] == config["protocol_sha256"] and summary["evaluator_signature"] == inference["signature"], "Final summary config mismatch")
    require(summary["observed_model_generations"] == summary["expected_model_generations"] == 216
            and summary["observed_references"] == summary["expected_references"] == 72
            and summary["paired_initialization_checks"] == paired == 72, "Final count summary differs")
    for name, independently_computed in (("means", means), ("raw_means", raw_means)):
        require(set(summary[name]) == set(independently_computed), f"Summary methods differ: {name}")
        for method, values in independently_computed.items():
            compare_numeric_dict(summary[name][method], values, f"{name}/{method}")
    for name, computed in (("source_metrics", source_rows), ("raw_source_metrics", raw_source_rows)):
        actual = {(r["source_id"], r["method"]): r for r in summary[name]}
        require(len(actual) == len(computed), "Source summary length differs")
        for row in computed:
            saved = actual[(row["source_id"], row["method"])]
            compare_numeric_dict({k: saved[k] for k in (*scores, "observations")},
                                 {k: row[k] for k in (*scores, "observations")}, name)
    sources = {(row["source_id"], row["method"]): row for row in source_rows}
    contrasts = {}
    for candidate, baseline in (("reconstruction", "noise"), ("reconstruction", "old"), ("noise", "old"),
                                ("reconstruction", "input"), ("reconstruction", "telea")):
        ids = sorted({row["source_id"] for row in rows})
        deltas = np.array([sources[(source, candidate)]["masked_mse"] - sources[(source, baseline)]["masked_mse"] for source in ids])
        base_mean = means[baseline]["masked_mse"]
        rng = np.random.default_rng(20261017)
        boots = deltas[rng.integers(0, 12, size=(10000, 12))].mean(axis=1)
        computed = {"mean_masked_mse_delta": float(deltas.mean()), "reduction_percent": -100*float(deltas.mean())/base_mean,
                    "source_wins": int((deltas<0).sum()), "n_sources": 12}
        key = f"{candidate}_minus_{baseline}"
        saved = summary["contrasts"][key]
        compare_numeric_dict({k: saved[k] for k in computed}, computed, f"contrast/{key}")
        for actual, expected in zip(saved["bootstrap95"], np.quantile(boots, [0.025, 0.975])):
            close(actual, expected, "Source bootstrap interval", absolute=1e-8)
        require(saved["bootstrap_replicates"] == 10000 and saved["bootstrap_seed"] == 20261017, "Bootstrap specification differs")
        contrasts[key] = computed
    research = {}
    for baseline in ("noise", "old"):
        comparison = contrasts[f"reconstruction_minus_{baseline}"]
        research[f"B_vs_{baseline}_at_least5pct"] = comparison["reduction_percent"] >= 5.0
        research[f"B_vs_{baseline}_at_least8_of12_sources"] = comparison["source_wins"] >= 8
    practical = {f"B_{metric}_no_worse_than_{baseline}": means["reconstruction"][metric] <= means[baseline][metric]
                 for baseline in references for metric in ("masked_mse", "full_mse")}
    gate = summary["gate"]
    require(gate["research_clauses"] == research and gate["practical_clauses"] == practical, "Gate clauses disagree with pixels")
    require(gate["research_status"] == ("passed" if all(research.values()) else "not_passed")
            and gate["practical_status"] == ("passed" if all(practical.values()) else "not_passed")
            and gate["eligible_for_scale_up"] == (all(research.values()) and all(practical.values())), "Gate decision differs")
    require(summary["visual_review"] == p["preselected_visual_review"] == config["visual_review"], "Visual sample selection changed")

    class LinkCollector(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links = []
        def handle_starttag(self, tag, attributes):
            self.links.extend(value for key, value in attributes if key in ("src", "href") and value)
    parser = LinkCollector()
    parser.feed((OUT / "index.html").read_text(encoding="utf-8"))
    linked = set()
    for url in parser.links:
        parsed = urlparse(url)
        if parsed.scheme or url.startswith("#"):
            continue
        path = (OUT / unquote(parsed.path)).resolve()
        require(path.exists(), f"Broken report link: {url}")
        linked.add(path)
    for name in ("evaluation_summary.json", "evaluation_records.json", "protocol.json", "inference_config.json"):
        require((OUT / name).resolve() in linked, f"Report does not link required artifact: {name}")
    require(len(parser.links) > 100, "Report lacks expected galleries")
    return {"status": "passed", "model_generations": 216, "reference_records": 72, "output_images_verified": checked_outputs,
            "paired_inference_checks": paired, "pixel_metrics_independently_recomputed": True,
            "double_compositions_independently_recomputed": 216, "source_aggregation_verified": True,
            "contrasts_and_bootstrap_verified": True, "gate": gate, "report_link_count": len(parser.links),
            "evaluator_signature": inference["signature"], "evaluation_summary_sha256": sha(OUT / "evaluation_summary.json"),
            "evaluation_records_sha256": sha(OUT / "evaluation_records.json"), "report_sha256": sha(OUT / "index.html"),
            "limitations": ["Reuses the standard OpenCV Telea and scikit-image SSIM libraries, but imports no evaluator or project metric/composition helper.",
                            "Checks recorded actual inference input hashes; does not rerun GPU inference."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-run-id")
    parser.add_argument("--smoke-updates", type=int, help="Optional cross-check; by default derive smoke budget from both saved run configs")
    parser.add_argument("--evaluation", action="store_true", help="Independently verify all final pixels, source statistics, gate and report after training validation")
    args = parser.parse_args()
    if args.smoke_run_id and (not all(ch.isalnum() or ch in "_-" for ch in args.smoke_run_id) or len(args.smoke_run_id) > 71):
        parser.error("Invalid smoke run ID")
    if args.evaluation and (args.smoke_run_id or args.smoke_updates is not None):
        parser.error("--evaluation cannot be combined with smoke options")
    label = "evaluation" if args.evaluation else f"smoke_{args.smoke_run_id}" if args.smoke_run_id else "training"
    path = OUT / "validation" / f"{label}.json"
    result = {"status": "failed", "validator_path": relative(Path(__file__)), "validator_sha256": sha(Path(__file__)),
              "protocol_audit": None, "training_audit": None, "errors": []}
    code = 0
    try:
        p, digest, result["protocol_audit"] = verify_protocol()
        result["protocol_sha256"] = digest
        frozen = verify_freeze(p, digest)
        if args.evaluation:
            result["evaluation_audit"] = verify_evaluation(p, frozen)
        else:
            result["training_audit"] = verify_training(p, frozen, args.smoke_run_id, args.smoke_updates)
        result["status"] = "passed"
    except Exception as error:
        result["errors"].append({"error": repr(error), "traceback": traceback.format_exc()})
        code = 1
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(json.dumps({"status": result["status"], "output": relative(path), "errors": result["errors"],
                      "training_audit": result["training_audit"], "evaluation_audit": result.get("evaluation_audit")}, ensure_ascii=False))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
