"""Independent CPU audit of the frozen condition-retention pilot.

Does not import its trainer, evaluator, metric helpers, or preprocessing code.
Missing work is labelled incomplete; an incomplete run cannot pass the gate.
Training tensors are loaded through safetensors on CPU, never pickle or CUDA.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image, ImageOps
from safetensors.numpy import load_file as load_safe_numpy
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/condition_retention_pilot_20261017"
MODELS = ROOT / "models/checkpoints/condition_retention_pilot_20261017"
PROTOCOL_SHA = "e68bfe60ad2d0c2d44fa991ea08e989ffddecccb800cc05af0992e8d62c426dd"
PLAN_SHA = "6188431d2b831367c333544ca5e38048b1152f7411b541072eefbb178d2b8018"
METHODS = ("base_masked", "base_retained", "lora_masked", "lora_retained")
SEEDS = (42, 817)
ARMS = ("masked", "retained")
BASELINES = ("input", "telea", "resize_only")
REPORTED_METRICS = ("full_mse", "full_psnr_db", "masked_mse", "masked_psnr_db", "full_ssim",
                    "outside_change_mae", "mask_fraction", "damaged_pixels", "outside_pixels")
AGGREGATE_METRICS = REPORTED_METRICS[:6]
LABELS = ("flip", "clean_vae", "condition_vae", "target_noise", "noise_offset", "timestep", "dropout")
COMMON_HASH_KEYS = {"clean_vae_epsilon", "condition_vae_epsilon", "raw_target_noise", "noise_offset",
                    "target", "clean_latent", "noisy_clean_latent", "timesteps", "unet_mask",
                    "loss_mask", "valid_mask", "time_ids"}
ABS_TOL, REL_TOL = 1e-8, 1e-9


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON number: {value}")))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def local(value, inside=ROOT):
    path = (ROOT / value).resolve()
    path.relative_to(inside.resolve())
    return path


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def require_sha(value):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "Malformed SHA256")


def load_image(path, mode="RGB"):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert(mode)


def same_number(actual, expected):
    if expected is None or isinstance(expected, bool):
        return actual is expected
    return isinstance(actual, (int, float)) and math.isfinite(actual) and math.isclose(
        actual, expected, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def geometry(size):
    width, height = size
    scale = 256 / max(width, height)
    fitted = [max(1, round(width * scale)), max(1, round(height * scale))]
    working = [int(math.ceil(v / 64) * 64) for v in fitted]
    return fitted, working


def array_tensor_sha(array, dtype_name):
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(("torch." + dtype_name).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def reconstruct_condition_hashes(row, flip):
    """Rebuild train conditioning from damaged pixels and mask, without GT."""
    damaged = load_image(local(row["degraded_path"]))
    support = load_image(local(row["mask_path"]), "L")
    if flip:
        damaged, support = ImageOps.mirror(damaged), ImageOps.mirror(support)
    fitted, working = geometry(damaged.size)
    pixels = np.asarray(damaged.resize(fitted, Image.Resampling.LANCZOS))
    pixels = np.pad(pixels, ((0, working[1] - fitted[1]), (0, working[0] - fitted[0]), (0, 0)), mode="edge")
    values = pixels.astype(np.float32) / 127.5 - 1
    values = np.ascontiguousarray(values.transpose(2, 0, 1)[None])
    mask = np.zeros((working[1], working[0]), dtype=np.uint8)
    mask[:fitted[1], :fitted[0]] = np.asarray(support.resize(fitted, Image.Resampling.NEAREST))
    require(np.isin(mask, [0, 255]).all() and bool(mask.any()), "Invalid working mask")
    erased = values * (mask[None, None] < 128)
    return {"masked": array_tensor_sha(erased, "float32"), "retained": array_tensor_sha(values, "float32")}


def independently_measure(reference, prediction, damaged, support):
    reference, prediction, damaged = [np.asarray(v, dtype=np.float64) for v in (reference, prediction, damaged)]
    values = np.asarray(support)
    require(np.isin(values, [0, 255]).all(), "Mask is not binary")
    mask = values > 0
    require(mask.any(), "Empty mask")
    require(reference.shape == prediction.shape == damaged.shape and mask.shape == reference.shape[:2], "Image dimensions differ")
    residual = prediction - reference
    full_mse = float(np.square(residual).sum(dtype=np.float64) / residual.size)
    regional = residual[mask]
    masked_mse = float(np.square(regional).sum(dtype=np.float64) / regional.size)
    psnr = lambda mse: None if mse == 0 else float(20 * math.log10(255) - 10 * math.log10(mse))
    outside = ~mask
    return {
        "full_mse": full_mse, "full_psnr_db": psnr(full_mse),
        "masked_mse": masked_mse, "masked_psnr_db": psnr(masked_mse),
        "perfect_full": full_mse == 0, "perfect_masked": masked_mse == 0,
        "full_ssim": float(structural_similarity(reference, prediction, channel_axis=2, data_range=255.0)),
        "outside_change_mae": float(np.abs(prediction[outside] - damaged[outside]).mean()) if outside.any() else None,
        "outside_reference_mae": float(np.abs(prediction[outside] - reference[outside]).mean()) if outside.any() else None,
        "mask_fraction": float(mask.mean()), "damaged_pixels": int(mask.sum()), "outside_pixels": int(outside.sum()),
    }


def check_metric_record(recorded, measured):
    for key in REPORTED_METRICS:
        expected = measured[key]
        require(key in recorded and same_number(recorded[key], expected),
                f"Metric mismatch {key}: recorded={recorded.get(key)!r}, recomputed={expected!r}")


def check_protocol(result):
    require(sha(OUT / "protocol.json") == PROTOCOL_SHA, "Protocol changed from independently pinned hash")
    require((OUT / "protocol.sha256").read_text(encoding="ascii").strip() == PROTOCOL_SHA, "Protocol hash sidecar differs")
    protocol = read(OUT / "protocol.json")
    rows = protocol["samples"]
    require(len(rows) == 177 and len({r["id"] for r in rows}) == 177, "Expected 177 distinct rows")
    counts = Counter(r["group"] for r in rows)
    require(counts == {"train": 126, "pilot_holdout": 36, "historical_dev": 15}, "Unexpected split counts")
    sources = {}
    for group, expected in (("train", 42), ("pilot_holdout", 12), ("historical_dev", 5)):
        selected = [r for r in rows if r["group"] == group]
        sources[group] = {r["content_group"] for r in selected}
        require(len(sources[group]) == expected and len({r["source_id"] for r in selected}) == expected, "Unexpected source counts")
        for source in {r["source_id"] for r in selected}:
            require({r["level"] for r in selected if r["source_id"] == source} == {"light", "medium", "heavy"}, "Source levels are incomplete")
    require(not any(sources[a] & sources[b] for a, b in (("train", "pilot_holdout"), ("train", "historical_dev"), ("pilot_holdout", "historical_dev"))), "Content group leakage")
    eligible = {r["content_group"] for r in rows if r["group"] in {"train", "pilot_holdout"}}
    ranked = sorted(eligible, key=lambda v: hashlib.sha256(("cond-retention-20261017-v1|" + v).encode()).hexdigest())
    require(set(ranked[:12]) == sources["pilot_holdout"], "Fixed hash-based holdout selection differs")
    # No test row paths or image bytes are read by this verifier.
    for row in rows:
        for role in ("clean", "degraded", "mask"):
            path = local(row[f"{role}_path"])
            require(sha(path) == row[f"{role}_sha256"], f"Changed input: {row['id']} {role}")
    result["protocol"] = {"status": "passed", "sha256": PROTOCOL_SHA, "split_counts": dict(counts), "test_images_read": 0}
    return protocol


def independently_schedule(rows, count):
    rows = sorted(rows, key=lambda row: row["id"])
    schedule = []
    epoch = 0
    while len(schedule) < count:
        order = list(range(len(rows)))
        random.Random(42 + epoch).shuffle(order)
        for position, index in enumerate(order):
            schedule.append({"microstep": len(schedule) + 1, "epoch": epoch,
                             "epoch_position": position, "sample_id": rows[index]["id"]})
            if len(schedule) == count:
                break
        epoch += 1
    return schedule


def independently_seed(step, label):
    digest = hashlib.sha256(f"condition-retention-v1|42|{step}|{label}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


def independently_lr(update):
    index = update - 1
    multiplier = index / 15 if index < 15 else max(0.0, 0.5 * (1 + math.cos(math.pi * (index - 15) / 135)))
    return 2e-5 * multiplier


def compare_adapter_arrays(initial_path, final_path):
    initial, final = load_safe_numpy(str(initial_path)), load_safe_numpy(str(final_path))
    require(set(initial) == set(final) and bool(initial), "Initial/final LoRA keys differ")
    count, changed, delta_sq, max_delta = 0, 0, 0.0, 0.0
    tensor_hashes = {}
    for key in sorted(initial):
        a, b = initial[key], final[key]
        require("lora_" in key and a.shape == b.shape, "Unexpected adapter tensor")
        require(a.dtype == b.dtype == np.float32, "Expected float32 trainable adapter tensors")
        require(np.isfinite(a).all() and np.isfinite(b).all(), "Nonfinite adapter weights")
        count += a.size
        changed += not np.array_equal(a, b)
        delta = b.astype(np.float64) - a.astype(np.float64)
        delta_sq += float(np.square(delta).sum())
        max_delta = max(max_delta, float(np.abs(delta).max()))
        tensor_hashes[key] = hashlib.sha256(a.tobytes()).hexdigest()
    require(count == 5806080 and changed > 0 and delta_sq > 0, "LoRA weights did not change or wrong parameter count")
    return {"parameters": count, "tensor_count": len(initial), "changed_tensor_count": changed,
            "delta_l2": math.sqrt(delta_sq), "max_absolute_delta": max_delta,
            "initial_tensor_set_sha256": canonical_sha(tensor_hashes)}


def verify_training(protocol, result, smoke_id=None):
    logroot = OUT / "smoke" / smoke_id if smoke_id else OUT
    modelroot = MODELS / "smoke" / smoke_id if smoke_id else MODELS
    expected = 8 if smoke_id else 600
    training = {"status": "running", "smoke_run_id": smoke_id, "expected_microsteps_per_arm": expected,
                "arms": {}, "limitations": "Checks recorded gradients and actual adapter deltas; does not replay CUDA backpropagation or regenerate CUDA random tensors."}
    result["training"] = training
    freeze_path = OUT / "training_freeze.json"
    if not freeze_path.exists():
        result["missing"].append(relative(freeze_path))
        training["status"] = "incomplete"
        return
    frozen = read(freeze_path)
    require(canonical_sha(frozen["config"]) == frozen["signature"], "Training freeze signature mismatch")
    require(frozen["config"]["protocol_sha256"] == PROTOCOL_SHA, "Training uses wrong protocol")
    for path, digest in frozen["config"]["source_sha256"].items():
        require(sha(local(path)) == digest, f"Frozen training code changed: {path}")
    rows = [r for r in protocol["samples"] if r["group"] == "train"]
    rows_by_id = {r["id"]: r for r in rows}
    schedule = independently_schedule(rows, 600)
    require(frozen["config"]["train_schedule"] == schedule, "Frozen sample order differs from independent regeneration")
    traces, summaries, init_hashes = {}, {}, {}
    condition_cache = {}
    for arm in ARMS:
        logdir, modeldir = logroot / arm, modelroot / arm
        required = [logdir / "training_summary.json", logdir / "microsteps.jsonl", logdir / "run_config.json",
                    logdir / "initial_adapter.safetensors", logdir / "prompt_record.json", modeldir / "final/adapter_model.safetensors"]
        absent = [relative(path) for path in required if not path.is_file()]
        if absent:
            result["missing"].extend(absent)
            training["arms"][arm] = {"status": "incomplete"}
            continue
        try:
            summary = summaries[arm] = read(logdir / "training_summary.json")
            config = read(logdir / "run_config.json")
            require(summary["status"] == "complete" and summary["training_freeze_signature"] == frozen["signature"], "Training arm not complete or different freeze")
            require(summary["optimizer_steps"] == expected // 4 and summary["microsteps_completed"] == expected and summary["skipped_overflow_updates"] == 0, "Training budget/overflow mismatch")
            require(summary["train_pairs"] == 126 and summary["training_sources"] == 42 and summary["holdout_images_used_in_training"] == 0, "Unexpected training population")
            require(config["parameters"] == frozen["config"]["parameters"] and config["arm"] == arm and config["smoke"] == bool(smoke_id), "Run configuration differs")
            require(config["schedule_sha256"] == canonical_sha(schedule[:expected]), "Run schedule hash differs")
            for path, key in ((logdir / "microsteps.jsonl", "trace_sha256"), (logdir / "initial_adapter.safetensors", "initial_adapter_file_sha256"),
                              (modeldir / "final/adapter_model.safetensors", "adapter_sha256")):
                require(sha(path) == summary[key], f"Training asset hash mismatch: {path.name}")
            prompt_record = read(logdir / "prompt_record.json")
            require(sha(logroot / "prompt.pt") == prompt_record["file_sha256"], "Prompt asset hash differs")
            require({k: v for k, v in prompt_record.items() if k != "file_sha256"} == summary["prompt_record"], "Prompt summary differs")
            trace = traces[arm] = [json.loads(line) for line in (logdir / "microsteps.jsonl").read_text(encoding="utf-8").splitlines()]
            require(len(trace) == expected, "Wrong trace length")
            norms, losses = [], []
            for index, record in enumerate(trace):
                step, common = index + 1, record["common"]
                require({key: common[key] for key in schedule[index]} == schedule[index], f"Sample schedule differs at {step}")
                require(record["common_sha256"] == canonical_sha(common), f"Common record hash differs at {step}")
                seeds = {label: independently_seed(step, label) for label in LABELS}
                require(common["seeds"] == seeds, f"Random seeds differ at {step}")
                flip = random.Random(seeds["flip"]).random() < 0.5
                require(common["flip"] == flip, f"Flip differs at {step}")
                row = rows_by_id[common["sample_id"]]
                fitted, working = geometry(row["original_size"])
                require(common["fitted_size"] == fitted and common["working_size"] == working, f"Geometry differs at {step}")
                require(set(common["hashes"]) == COMMON_HASH_KEYS, "Missing shared tensor hash")
                for value in [*common["hashes"].values(), common["dropout_cuda_rng_sha256"], record["condition_latent_sha256"]]:
                    require_sha(value)
                cache_key = (row["id"], flip)
                if cache_key not in condition_cache:
                    condition_cache[cache_key] = reconstruct_condition_hashes(row, flip)
                require(record["condition_image_sha256"] == condition_cache[cache_key][arm], f"Condition pixels differ from independent reconstruction at {step}")
                require(math.isfinite(record["loss"]) and record["loss"] >= 0, "Invalid loss")
                require(all(math.isfinite(v) for v in record["loss_components"].values()), "Nonfinite loss component")
                losses.append(record["loss"])
                update = record["update"]
                require((update is not None) == (step % 4 == 0), "Optimizer update not on four-microstep boundary")
                if update is not None:
                    require(update["optimizer_step"] == step // 4, "Optimizer counter differs")
                    require(math.isfinite(update["gradient_norm_before_clip"]) and update["gradient_norm_before_clip"] > 0, "Nonpositive or nonfinite gradient norm")
                    require(math.isclose(update["learning_rate"], independently_lr(step // 4), rel_tol=1e-12, abs_tol=1e-15), "Learning rate differs from independent warmup/cosine schedule")
                    require(math.isfinite(update["amp_scale"]) and update["amp_scale"] >= 1024, "Unexpected AMP scaler decrease")
                    norms.append(update["gradient_norm_before_clip"])
            require(same_number(summary["mean_microstep_loss"], sum(losses) / len(losses)), "Mean training loss mismatch")
            delta = compare_adapter_arrays(logdir / "initial_adapter.safetensors", modeldir / "final/adapter_model.safetensors")
            init_hashes[arm] = delta["initial_tensor_set_sha256"]
            training["arms"][arm] = {"status": "passed", "trace_sha256": sha(logdir / "microsteps.jsonl"),
                "microsteps": len(trace), "optimizer_updates": len(norms), "nonzero_lr_updates": len(norms) - 1,
                "gradient_norm_min": min(norms), "gradient_norm_max": max(norms), "adapter_update": delta}
        except Exception as error:
            result["errors"].append({"stage": "training", "arm": arm, "error": repr(error)})
            training["arms"][arm] = {"status": "failed"}
    if all(training["arms"].get(a, {}).get("status") == "passed" for a in ARMS):
        require(init_hashes["masked"] == init_hashes["retained"], "Initial adapter arrays differ between arms")
        require(summaries["masked"]["prompt_record"] == summaries["retained"]["prompt_record"], "Paired prompts differ")
        for a, b in zip(traces["masked"], traces["retained"]):
            require(a["common"] == b["common"], "Paired stochastic inputs or targets differ")
            require(a["condition_latent_sha256"] != b["condition_latent_sha256"], "Condition intervention did not alter latent")
        training.update(status="passed", paired_common_records=expected, changed_condition_latents=expected,
                        independently_reconstructed_condition_inputs=expected * 2, same_initial_adapter_arrays=True)
    else:
        training["status"] = "failed" if any(v["status"] == "failed" for v in training["arms"].values()) else "incomplete"


def record_path(row, method, seed):
    suffix = method if seed is None else f"{method}__seed{seed}"
    return OUT / "predictions" / row["group"] / row["id"] / suffix / "record.json"


def verify_outputs(record, path, row, damaged, clean, mask):
    outputs = {}
    for role, asset in record["outputs"].items():
        image_path = local(asset["path"], path.parent)
        require(sha(image_path) == asset["sha256"], f"Prediction SHA differs: {role}")
        image = outputs[role] = load_image(image_path)
        require(list(image.size) == asset["size"], f"Recorded size differs: {role}")
    require("writeback" in outputs, "Missing primary writeback image")
    require(list(outputs["writeback"].size) == row["original_size"], "Writeback size differs from native size")
    primary = independently_measure(clean, outputs["writeback"], damaged, mask)
    check_metric_record(record["primary_metrics"], primary)
    outside = np.asarray(mask) == 0
    require(np.array_equal(np.asarray(outputs["writeback"])[outside], np.asarray(damaged)[outside]), "Writeback changed an outside-support pixel")
    raw = None
    if record["method"] in METHODS:
        require(set(outputs) == {"raw_working", "raw_native", "writeback"}, "Model output roles differ")
        fitted, working = geometry(row["original_size"])
        require(list(outputs["raw_working"].size) == working, "Raw working image has wrong size")
        projected = outputs["raw_working"].crop((0, 0, *fitted)).resize(row["original_size"], Image.Resampling.LANCZOS)
        require(np.array_equal(np.asarray(projected), np.asarray(outputs["raw_native"])), "Raw native pixels differ from independent crop/resize")
        composite = np.asarray(damaged).copy()
        support = ~outside
        composite[support] = np.asarray(outputs["raw_native"])[support]
        require(np.array_equal(composite, np.asarray(outputs["writeback"])), "Writeback pixels differ from independent binary composition")
        raw = independently_measure(clean, outputs["raw_native"], damaged, mask)
        check_metric_record(record["raw_metrics"], raw)
        stats = record["stats"]
        require(stats["actual_steps"] == stats["unet_condition_checks"] == 12 and stats["finite_decodes"] >= 1, "Inference checks/step budget differ")
        require(stats["geometry"]["original_size"] == row["original_size"] and stats["geometry"]["fitted_size"] == fitted and stats["geometry"]["working_size"] == working, "Inference geometry differs")
        require(stats["geometry"]["time_ids"] == [working[1], working[0], 0, 0, working[1], working[0]], "Inference time IDs differ")
        for key in ("initial_noisy_latent_sha256", "diffusion_noise_sha256", "condition_latent_sha256"):
            require_sha(stats[key])
    elif record["method"] == "input":
        require(np.array_equal(np.asarray(damaged), np.asarray(outputs["writeback"])), "Input baseline differs from original input")
    elif record["method"] == "telea":
        import cv2
        expected = cv2.inpaint(np.asarray(damaged), np.asarray(mask), 3, cv2.INPAINT_TELEA)
        require(np.array_equal(expected, np.asarray(outputs["writeback"])), "Telea differs from fixed native radius3 result")
    elif record["method"] == "resize_only":
        fitted, working = geometry(row["original_size"])
        resized = damaged.resize(fitted, Image.Resampling.LANCZOS)
        expected_native = resized.resize(damaged.size, Image.Resampling.LANCZOS)
        # Right/bottom edge padding is cropped away before native projection.
        expected = np.asarray(damaged).copy()
        expected[~outside] = np.asarray(expected_native)[~outside]
        require(np.array_equal(expected, np.asarray(outputs["writeback"])), "Resize-only writeback differs from independent Lanczos roundtrip")
        if "raw_native" in outputs:
            require(np.array_equal(np.asarray(expected_native), np.asarray(outputs["raw_native"])), "Resize-only raw native pixels differ")
            raw = independently_measure(clean, outputs["raw_native"], damaged, mask)
            check_metric_record(record["raw_metrics"], raw)
    return primary, raw


def independently_aggregate(checked):
    buckets = defaultdict(list)
    for item in checked:
        for output, key in (("writeback_primary", "primary_metrics"), ("raw_diagnostic", "raw_metrics")):
            if item.get(key) is not None:
                buckets[(output, item["group"], item["content_group"], item["method"])].append(item)
    source_rows = []
    for (output, group, source, method), items in sorted(buckets.items()):
        expected = 6 if method in METHODS else 3
        if len(items) != expected:
            continue
        require(len({(r["id"], r["seed"]) for r in items}) == expected, "Duplicate source observations")
        require({r["level"] for r in items} == {"light", "medium", "heavy"}, "Source severity levels differ")
        if method in METHODS:
            require(all({r["seed"] for r in items if r["level"] == level} == set(SEEDS)
                        for level in ("light", "medium", "heavy")), "Incomplete source-level seed pairing")
        key = "primary_metrics" if output == "writeback_primary" else "raw_metrics"
        row = {"output": output, "group": group, "content_group": source, "method": method, "observations": expected}
        for metric in AGGREGATE_METRICS:
            values = [r[key][metric] for r in items if r[key][metric] is not None]
            row[metric] = sum(values) / len(values) if values else None
        source_rows.append(row)
    means = []
    groups = defaultdict(list)
    for row in source_rows:
        groups[(row["output"], row["group"], row["method"])].append(row)
    for (output, group, method), rows in sorted(groups.items()):
        mean = {"output": output, "group": group, "method": method, "n_sources": len(rows)}
        for metric in AGGREGATE_METRICS:
            values = [r[metric] for r in rows if r[metric] is not None]
            mean[metric] = sum(values) / len(values) if values else None
        means.append(mean)
    return source_rows, means


def independent_gate(sources, means, complete):
    if not complete:
        return {"status": "incomplete", "eligible_for_scale_up": False}
    lookup = {(r["content_group"], r["method"]): r for r in sources
              if r["output"] == "writeback_primary" and r["group"] == "pilot_holdout"}
    by_method = {r["method"]: r for r in means if r["output"] == "writeback_primary" and r["group"] == "pilot_holdout"}
    source_ids = sorted({source for source, method in lookup})
    require(len(source_ids) == 12 and all(by_method[m]["n_sources"] == 12 for m in (*METHODS, "input")), "Gate needs all12 sources")
    deltas = [lookup[(source, "lora_retained")]["masked_mse"] - lookup[(source, "lora_masked")]["masked_mse"] for source in source_ids]
    wins = sum(delta < 0 for delta in deltas)
    b, a, original = by_method["lora_retained"], by_method["lora_masked"], by_method["input"]
    clauses = {"B_masked_mse_below_A": b["masked_mse"] < a["masked_mse"], "at_least_7_of_12_sources_improve": wins >= 7,
               "B_masked_mse_no_worse_than_input": b["masked_mse"] <= original["masked_mse"],
               "B_full_mse_no_worse_than_input": b["full_mse"] <= original["full_mse"]}
    passed = all(clauses.values())
    return {"status": "pass" if passed else "not_passed", "eligible_for_scale_up": passed, "clauses": clauses,
            "source_wins": wins, "source_count": 12, "B_minus_A_source_mean_masked_mse": sum(deltas) / len(deltas),
            "unit": "Equal source weights after averaging three severity levels and two fixed seeds; historical_dev excluded.",
            "claim": "Exploratory direction gate from one training seed, not statistical proof or automatic training authorization."}


def compare_summary(path, sources, means, gate):
    summary = read(path)
    require(summary["protocol_sha256"] == PROTOCOL_SHA, "Evaluation summary protocol differs")
    lookup = {(r["output"], r["group"], r["method"]): r for r in means}
    require(len(summary["means"]) == len(lookup), "Group summary row count differs")
    for row in summary["means"]:
        expected = lookup[(row["output"], row["group"], row["method"])]
        require(row["n_sources"] == expected["n_sources"], "Summary source count differs")
        for metric in AGGREGATE_METRICS:
            require(same_number(row[metric], expected[metric]), f"Group summary metric differs: {metric}")
    for output, key in (("writeback_primary", "source_metrics"), ("raw_diagnostic", "raw_source_metrics")):
        lookup = {(r["group"], r["content_group"], r["method"]): r for r in sources if r["output"] == output}
        require(len(summary[key]) == len(lookup), "Source summary row count differs")
        for row in summary[key]:
            expected = lookup[(row["group"], row["content_group"], row["method"])]
            require(row["observations"] == expected["observations"], "Source observation count differs")
            for metric in AGGREGATE_METRICS:
                require(same_number(row[metric], expected[metric]), f"Source summary metric differs: {metric}")
    primary = {(r["group"], r["content_group"], r["method"]): r for r in sources if r["output"] == "writeback_primary"}
    for contrast in summary["contrasts"]:
        group = contrast["group"]
        source_ids = sorted({source for g, source, method in primary if g == group})
        require(contrast["n_sources"] == len(source_ids), "Contrast source count differs")
        score = lambda source, method: primary[(group, source, method)]["masked_mse"]
        if "candidate" in contrast:
            deltas = np.array([score(source, contrast["candidate"]) - score(source, contrast["baseline"]) for source in source_ids])
            require(contrast["candidate_wins"] == int((deltas < 0).sum()), "Contrast source win count differs")
            require(same_number(contrast["candidate_minus_baseline_masked_mse"], float(deltas.mean())), "Contrast mean differs")
        else:
            deltas = np.array([(score(source, "lora_retained") - score(source, "base_retained")) -
                               (score(source, "lora_masked") - score(source, "base_masked")) for source in source_ids])
            require(same_number(contrast["mean"], float(deltas.mean())), "Interaction mean differs")
        generator = np.random.default_rng(20261017)
        draws = deltas[generator.integers(0, len(deltas), size=(5000, len(deltas)))].mean(axis=1)
        interval = np.percentile(draws, [2.5, 97.5])
        require(all(same_number(actual, float(expected)) for actual, expected in zip(contrast["bootstrap95"], interval)), "Source bootstrap interval differs")
    if gate["status"] != "incomplete":
        require(summary["complete"] and summary["observed_model_generations"] == summary["expected_model_generations"] == 408, "Summary model completeness differs")
        require(summary["paired_initialization_checks"] == 102, "Summary paired checks differ")
        require(summary["gate"]["status"] == gate["status"], "Reported gate differs from independent gate")
    return {"status": "passed", "summary_sha256": sha(path)}


def verify_evaluation(protocol, result):
    rows = [r for r in protocol["samples"] if r["group"] in {"pilot_holdout", "historical_dev"}]
    evaluation = {"status": "running", "expected_model_generations": 408, "expected_baseline_records": 153,
                  "formula": "RGB float64 native-size MSE; PSNR=20log10(255)-10log10(MSE); SSIM data_range255 channel_axis2; original binary support.",
                  "tolerance": {"absolute": ABS_TOL, "relative": REL_TOL}, "checked": []}
    result["evaluation"] = evaluation
    plan_path, evaluation_freeze_path = OUT / "preregistered_inference_plan.json", OUT / "inference_config.json"
    for path in (plan_path, evaluation_freeze_path):
        if not path.exists():
            result["missing"].append(relative(path))
    evaluation_freeze = None
    if plan_path.exists():
        require(sha(plan_path) == PLAN_SHA, "Predeclared numeric inference plan changed")
        plan = read(plan_path)
        expected_plan = {"protocol_sha256": PROTOCOL_SHA, "methods": list(METHODS), "rows": 51, "seeds": list(SEEDS),
                         "expected_pipeline_predictions": 408, "long_edge": 256, "strength": 0.4,
                         "num_inference_steps": 30, "guidance_scale": 7.5}
        require(all(plan[k] == value for k, value in expected_plan.items()), "Predeclared inference constants differ")
    if evaluation_freeze_path.exists():
        evaluation_freeze = read(evaluation_freeze_path)
        require(canonical_sha(evaluation_freeze["config"]) == evaluation_freeze["signature"], "Evaluator freeze signature differs")
        require(evaluation_freeze["config"]["preregistered_plan_sha256"] == PLAN_SHA, "Evaluator not bound to pinned preregistration")
        require(evaluation_freeze["config"]["baseline_method_ids"] == list(BASELINES), "Frozen deterministic comparison methods differ")
        for name, digest in evaluation_freeze["config"]["code_sha256"].items():
            require(sha(Path(name)) == digest, f"Frozen evaluation source changed: {name}")
        for name, version in evaluation_freeze["config"]["versions"].items():
            require(importlib.metadata.version(name) == version, f"Frozen evaluation package version changed: {name}")
    configs = {}
    asset_hash_cache = {}
    for method in METHODS:
        path = OUT / "evaluation_configs" / (method + ".json")
        if not path.exists():
            result["missing"].append(relative(path))
            continue
        frozen = configs[method] = read(path)
        config = frozen["config"]
        require(canonical_sha(config) == frozen["signature"] and config["protocol_sha256"] == PROTOCOL_SHA, "Evaluation config signature differs")
        require(evaluation_freeze is not None and config["evaluator_freeze_signature"] == evaluation_freeze["signature"] and config["preregistered_plan_sha256"] == PLAN_SHA, "Method not bound to frozen evaluator/preregistration")
        require(config["method"] == method and config["condition"] == method.split("_", 1)[1], "Evaluation condition/method differs")
        require(config["strength"] == 0.4 and config["planned_steps"] == 30 and config["expected_actual_steps"] == 12 and config["cfg"] == 7.5 and config["seeds"] == list(SEEDS), "Frozen inference parameters differ")
        for name, metadata in config["assets"].items():
            if name not in asset_hash_cache:
                asset_hash_cache[name] = sha(local(name))
            require(asset_hash_cache[name] == metadata["sha256"], f"Changed evaluation asset: {name}")
        for name, digest in config["code_sha256"].items():
            require(sha(Path(name)) == digest, f"Changed frozen evaluation code: {name}")
        require(sha(OUT / "prompt.pt") == config["prompt_sha256"], "Changed evaluation prompt asset")
    checked, records, expected_paths = [], {}, set()
    for row in rows:
        damaged, clean = load_image(local(row["degraded_path"])), load_image(local(row["clean_path"]))
        mask = load_image(local(row["mask_path"]), "L")
        for method, seeds in [*[(method, (None,)) for method in BASELINES], *[(method, SEEDS) for method in METHODS]]:
            for seed in seeds:
                path = record_path(row, method, seed)
                expected_paths.add(path.resolve())
                if not path.exists():
                    result["missing"].append(relative(path))
                    continue
                try:
                    record = read(path)
                    for key in ("id", "source_id", "content_group", "group", "level"):
                        require(record[key] == row[key], f"Record identity differs: {key}")
                    require(record["method"] == method and record["seed"] == seed, "Record method/seed differs")
                    if method in METHODS:
                        require(method in configs, "Missing frozen method config")
                        csig = configs[method]["signature"]
                        require(record["config_signature"] == csig, "Record config signature differs")
                        require(record["inference_signature"] == canonical_sha({"config_signature": csig, "row": row, "seed": seed}), "Record inference signature differs")
                    else:
                        require(record["inference_signature"] == canonical_sha(record["config"]), "Baseline signature differs")
                        require(record["config"]["protocol_sha256"] == PROTOCOL_SHA and record["config"]["row"] == row, "Baseline protocol/input row differs")
                    primary, raw = verify_outputs(record, path, row, damaged, clean, mask)
                    values = {key: record[key] for key in ("id", "source_id", "content_group", "group", "level", "method", "seed")}
                    values.update(primary_metrics=primary, raw_metrics=raw)
                    checked.append(values)
                    records[(row["id"], method, seed)] = record
                    evaluation["checked"].append({"id": row["id"], "method": method, "seed": seed, "record_sha256": sha(path), "status": "passed", "primary_metrics": primary, "raw_metrics": raw})
                except Exception as error:
                    result["errors"].append({"stage": "evaluation", "id": row["id"], "method": method, "seed": seed, "error": repr(error)})
    unexpected = set((OUT / "predictions").glob("*/*/*/record.json")) - expected_paths
    require(not unexpected, "Unexpected prediction records outside frozen population")
    pairs = 0
    for row in rows:
        for seed in SEEDS:
            items = [records.get((row["id"], method, seed)) for method in METHODS]
            if not all(items):
                continue
            for key in ("initial_noisy_latent_sha256", "diffusion_noise_sha256"):
                require(len({r["stats"][key] for r in items}) == 1, f"Unpaired model initialization: {row['id']} seed{seed}")
            for arm in ARMS:
                require(records[(row["id"], "base_" + arm, seed)]["stats"]["condition_latent_sha256"] == records[(row["id"], "lora_" + arm, seed)]["stats"]["condition_latent_sha256"], "Base/LoRA condition differs")
            require(items[0]["stats"]["condition_latent_sha256"] != items[1]["stats"]["condition_latent_sha256"], "Condition intervention did not change evaluation latent")
            pairs += 1
    sources, means = independently_aggregate(checked)
    model_count = sum(r["method"] in METHODS for r in checked)
    baseline_count = len(checked) - model_count
    summary_path = OUT / "evaluation_summary.json"
    if not summary_path.exists():
        result["missing"].append(relative(summary_path))
    complete = model_count == 408 and baseline_count == 153 and pairs == 102 and not result["errors"] and not result["missing"]
    gate = independent_gate(sources, means, complete and result["training"]["status"] == "passed")
    evaluation.update(observed_model_generations=model_count, observed_baseline_records=baseline_count,
                      paired_initialization_checks=pairs, source_metrics=sources, means=means, gate=gate)
    if complete:
        evaluation["summary_verification"] = compare_summary(summary_path, sources, means, gate)
        mirror = OUT / "evaluation_records.json"
        require(mirror.exists(), "Missing full evaluation record collection")
        mirror_records = read(mirror)
        mirror_lookup = {(r["id"], r["method"], r["seed"]): r for r in mirror_records}
        require(len(mirror_records) == len(records) and mirror_lookup == records, "Evaluation record collection differs from individual saved records")
        evaluation["record_collection_sha256"] = sha(mirror)
    else:
        evaluation["summary_verification"] = {"status": "incomplete", "reason": "Aggregate comparison waits for all required records and training checks."}
    evaluation["status"] = "failed" if result["errors"] else ("passed" if complete else "incomplete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-only", action="store_true")
    parser.add_argument("--smoke-run-id")
    args = parser.parse_args()
    if args.smoke_run_id and not args.training_only:
        parser.error("--smoke-run-id requires --training-only")
    if args.smoke_run_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,70}", args.smoke_run_id):
        parser.error("Invalid smoke directory name")
    result = {"status": "running", "verified_at_utc": datetime.now(timezone.utc).isoformat(),
              "script_sha256": sha(Path(__file__)), "protocol_sha256": PROTOCOL_SHA,
              "versions": {name: importlib.metadata.version(name) for name in ("numpy", "Pillow", "scikit-image", "safetensors")},
              "independent_of_experiment_code": True, "errors": [], "missing": []}
    try:
        protocol = check_protocol(result)
        verify_training(protocol, result, args.smoke_run_id)
        if not args.training_only:
            verify_evaluation(protocol, result)
    except Exception as error:
        result["errors"].append({"stage": "verification", "error": repr(error)})
    result["status"] = "failed" if result["errors"] else ("incomplete" if result["missing"] else "passed")
    if result["status"] != "passed" and "gate" in result.get("evaluation", {}):
        gate = result["evaluation"]["gate"]
        gate["numerical_status_before_validation"] = gate["status"]
        gate["status"] = "invalid" if result["errors"] else "incomplete"
        gate["eligible_for_scale_up"] = False
    target = (OUT / "smoke" / args.smoke_run_id if args.smoke_run_id else OUT) / "validation"
    path = target / ("training_verification.json" if args.training_only else "verification.json")
    write(path, result)
    print(json.dumps({"status": result["status"], "errors": len(result["errors"]), "missing": len(result["missing"]), "path": relative(path)}))
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
