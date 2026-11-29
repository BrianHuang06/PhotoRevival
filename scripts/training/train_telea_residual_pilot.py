"""Matched Telea-residual A/B/C pilot over existing frozen SD/LoRA caches.

All arms start at Telea through an identical zero-output residual initialization.
A CPU preflight uses disposable weights; formal training always starts afresh.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
OUT = ROOT / "artifacts/evaluations/telea_residual_pilot_20261018"
MODELS = ROOT / "models/checkpoints/telea_residual_pilot_20261018"
OLD = ROOT / "artifacts/evaluations/pixel_fusion_pilot_20261018"
CACHE = OLD / "cache"
TELEA = OUT / "telea"
ARMS = ("A", "B", "C")
PARAMETERS = dict(seed=42, native_size=[512, 512], optimizer="AdamW", learning_rate=2e-4,
                  weight_decay=1e-4, logical_batch_size=4, physical_batch_size=1,
                  gradient_accumulation=4, optimizer_updates=1500,
                  warmup_updates=50, scheduler="cosine", scheduler_total_updates=1500,
                  gradient_clip_norm=1.0, precision="float32", amp=False,
                  loss="mean_per_image_original_support_normalized_RGB_MSE_0_1",
                  context_loss_weight=0.0, seed_for_train_cache=42,
                  horizontal_flip_probability=0.5, pixel_residual=True, max_residual_uint8=64,
                  final_layer_zero_initialized=True, frozen_SD_and_LoRA=True)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def local(value):
    path = (ROOT / value).resolve()
    path.relative_to(ROOT.resolve())
    return path


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def versions():
    return {name: importlib.metadata.version(name) for name in ("torch", "numpy", "Pillow")}


def protocol():
    p = read(OUT / "protocol.json")
    digest = sha(OUT / "protocol.json")
    if digest != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol changed")
    samples = p["samples"]
    if isinstance(samples, dict):
        samples = [dict(row, group=group) for group, rows in samples.items() for row in rows]
    if len({row["id"] for row in samples}) != len(samples):
        raise ValueError("Repeated sample identity")
    train = sorted((r for r in samples if r["group"] == "train"), key=lambda r: r["id"])
    dev = [r for r in samples if r["group"] == "dev"]
    if len(train) != 192 or len({r["source_id"] for r in train}) != 64 or len(dev) != 36 or len({r["source_id"] for r in dev}) != 12:
        raise ValueError("Expected64x3 train and12x3 dev pairs")
    if {r["source_id"] for r in train} & {r["source_id"] for r in dev}:
        raise ValueError("Train/dev source overlap")
    expected_training = {"seed": 42, "optimizer": "AdamW", "learning_rate": 2e-4,
                         "weight_decay": 1e-4, "optimizer_updates": 1500, "logical_batch_size": 4,
                         "physical_batch_size": 1, "gradient_accumulation": 4, "microsteps": 6000,
                         "warmup_steps": 50, "minimum_learning_rate": 0.0}
    if any(p["training"].get(key) != value for key, value in expected_training.items()):
        raise ValueError("Protocol training parameters differ from this fixed implementation")
    expected_head = {"widths": [24, 48, 96], "input_channels": 14, "max_residual_uint8": 64,
                     "activation": "SiLU", "normalization": "none", "dropout": 0,
                     "training_image_size": [512, 512], "evaluation_image_size": [512, 512],
                     "random_crops": False, "no_learned_multiplicative_gate": True}
    if any(p["head"].get(key) != value for key, value in expected_head.items()):
        raise ValueError("Protocol residual head differs from this fixed implementation")
    if p["telea"]["radius"] != 3 or p["telea"]["native_size"] != [512, 512]:
        raise ValueError("Protocol requires original-resolution radius3 Telea")
    for path, expected in p["reuse"]["frozen_files"].items():
        if sha(local(path)) != expected:
            raise ValueError("A preregistered source artifact changed")
    by_train = {row["id"]: row for row in train}
    check_ids = p["preflight_sample_ids"]
    if (len(check_ids) != 8 or len(set(check_ids)) != 8 or any(value not in by_train for value in check_ids)
            or len({by_train[value]["source_id"] for value in check_ids}) != 8
            or any(by_train[value]["level"] != "medium" for value in check_ids)):
        raise ValueError("Preflight must use eight unique-source training medium samples")
    for row in samples:
        for role in ("clean", "degraded", "mask"):
            local(row[role + "_path"])
    return p, digest, train, dev


def schedule(rows, microsteps, flip):
    output = []
    epoch = 0
    while len(output) < microsteps:
        order = list(rows)
        random.Random(42 + epoch).shuffle(order)
        for row in order:
            step = len(output) + 1
            draw = random.Random(f"pixel-fusion-v1|42|{step}|flip").random()
            output.append(dict(microstep=step, epoch=epoch, sample_id=row["id"], flip=bool(flip and draw < 0.5)))
            if len(output) == microsteps:
                break
        epoch += 1
    return output


def tensor_sha(tensor):
    import torch
    value = tensor.detach().contiguous().cpu()
    digest = hashlib.sha256(str((list(value.shape), str(value.dtype))).encode())
    digest.update(value.view(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def state_fingerprint(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(tensor_sha(value).encode())
    return digest.hexdigest()


def check_data(rows):
    for row in rows:
        for role in ("clean", "degraded", "mask"):
            if sha(local(row[role + "_path"])) != row[role + "_sha256"]:
                raise ValueError(f"Changed input: {row['id']} {role}")


def checked_cache_index(rows, protocol_digest):
    from photo_revival.telea_residual_pilot import cache_record, cache_record_path, load_telea, telea_record_path
    audit_path = OLD / "cache_audit.json"
    audit = read(audit_path)
    if audit.get("status") != "passed" or audit.get("protocol_sha256") != sha(OLD / "protocol.json"):
        raise ValueError("Original SD cache audit must pass before head freeze")
    telea_audit_path = OUT / "telea_audit.json"
    telea_audit = read(telea_audit_path)
    if telea_audit.get("status") != "passed" or telea_audit.get("protocol_sha256") != protocol_digest:
        raise ValueError("Native Telea audit must pass before head freeze")
    output = {}
    telea_output = {}
    for row in rows:
        for source in ("base", "lora"):
            record = cache_record(CACHE, source, row, 42, verify_hashes=True)
            path = cache_record_path(CACHE, source, row["id"], 42)
            if (record["id"], record["source_id"], record["group"], record["method"], record["seed"]) != (row["id"], row["source_id"], "train", source, 42):
                raise ValueError("Cache identity mismatch")
            if record["data_hashes"] != {role: row[role + "_sha256"] for role in ("clean", "degraded", "mask")}:
                raise ValueError("Cache data differs from protocol")
            if audit["record_sha256"].get(relative(path)) != sha(path):
                raise ValueError("SD record differs from the original audit")
            output[relative(path)] = sha(path)
        load_telea(row, TELEA, verify_hashes=True)
        path = telea_record_path(TELEA, row["id"])
        if telea_audit["record_sha256"].get(relative(path)) != sha(path):
            raise ValueError("Telea record differs from the current audit")
        telea_output[relative(path)] = sha(path)
    return output, telea_output, dict(path=relative(audit_path), sha256=sha(audit_path)), dict(path=relative(telea_audit_path), sha256=sha(telea_audit_path))


def copy_normalization(rows, record_index):
    from photo_revival.telea_residual_pilot import load_normalization
    original = OLD / "normalization.json"
    norm = load_normalization(original)
    if (norm["scope"] != "formal_train_only" or norm["n_samples"] != 384
            or norm["training_pair_ids"] != [row["id"] for row in rows]
            or norm["cache_record_index_signature"] != signature(record_index)
            or norm["protocol_sha256"] != sha(OLD / "protocol.json")):
        raise ValueError("Prior normalization was not fit on the exact shared192 training pairs")
    destination = OUT / "normalization.json"
    if destination.exists() and sha(destination) != sha(original):
        raise ValueError("Refusing to overwrite a different normalization")
    if not destination.exists():
        shutil.copyfile(original, destination)
    return dict(path=relative(original), sha256=sha(original), reused_training_pairs=192)


def freeze():
    import torch
    from photo_revival.telea_residual_pilot import MODEL_CONFIG, TeleaResidualHead
    torch.set_num_threads(4)
    _, digest, rows, _ = protocol()
    check_data(rows)
    cache_index, telea_index, audit, telea_audit = checked_cache_index(rows, digest)
    logroot = OUT
    logroot.mkdir(parents=True, exist_ok=True)
    norm_source = copy_normalization(rows, cache_index)
    normalization_path = logroot / "normalization.json"
    torch.manual_seed(42)
    model = TeleaResidualHead()
    initial_state = {name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()}
    initial_fingerprint = state_fingerprint(initial_state)
    initial_path = logroot / "initial_head.pt"
    if initial_path.exists():
        saved = torch.load(initial_path, weights_only=True, map_location="cpu")
        if saved["model_config"] != MODEL_CONFIG or state_fingerprint(saved["model_state"]) != initial_fingerprint:
            raise ValueError("Initial head changed")
    else:
        torch.save(dict(model_config=MODEL_CONFIG, model_state=initial_state), initial_path)
    updates = PARAMETERS["optimizer_updates"]
    sources = [Path(__file__), ROOT / "src/photo_revival/telea_residual_pilot.py"]
    config = dict(protocol_sha256=digest, fit=False, parameters=PARAMETERS, model_config=MODEL_CONFIG,
                  model_parameter_count=sum(p.numel() for p in model.parameters()), versions=versions(),
                  code_sha256={relative(path): sha(path) for path in sources},
                  cache_records=cache_index, cache_scope_audit=audit,
                  telea_records=telea_index, telea_scope_audit=telea_audit, normalization_source=norm_source,
                  normalization_sha256=sha(normalization_path), initial_head_file_sha256=sha(initial_path),
                  initial_head_sha256=initial_fingerprint,
                  sample_ids=[r["id"] for r in rows], optimizer_updates=updates,
                  schedule=schedule(rows, updates * 4, flip=True),
                  loss="mean of4 per-image maskedRGB MSEs per update; no outside/context loss",
                  initialization="seed42; final1x1 weight and bias zero; disposable CPU preflight never carried into formal training")
    wrapped = dict(signature=signature(config), config=config)
    path = logroot / "training_freeze.json"
    if path.exists() and read(path) != wrapped:
        raise ValueError("Frozen head experiment differs; never silently mix runs")
    if not path.exists():
        write(path, wrapped)
    print(json.dumps(dict(frozen=wrapped["signature"], fit=False, pairs=len(rows), parameters=config["model_parameter_count"])), flush=True)
    return wrapped


def verify_freeze(check_cache=True):
    from photo_revival.telea_residual_pilot import MODEL_CONFIG
    _, digest, rows, _ = protocol()
    logroot = OUT
    wrapped = read(logroot / "training_freeze.json")
    cfg = wrapped["config"]
    if (signature(cfg) != wrapped["signature"] or cfg["protocol_sha256"] != digest or
            cfg["parameters"] != PARAMETERS or cfg["model_config"] != MODEL_CONFIG or
            cfg["fit"] or cfg["versions"] != versions()):
        raise ValueError("Frozen configuration changed")
    for path, digest in cfg["code_sha256"].items():
        if sha(local(path)) != digest:
            raise ValueError(f"Frozen code changed: {path}")
    for name, key in (("normalization.json", "normalization_sha256"), ("initial_head.pt", "initial_head_file_sha256")):
        if sha(logroot / name) != cfg[key]:
            raise ValueError(f"Frozen asset changed: {name}")
    if cfg["sample_ids"] != [r["id"] for r in rows] or cfg["schedule"] != schedule(rows, cfg["optimizer_updates"] * 4, flip=True):
        raise ValueError("Frozen sample order or flips changed")
    for name in ("cache_scope_audit", "telea_scope_audit", "normalization_source"):
        item = cfg[name]
        if sha(local(item["path"])) != item["sha256"]:
            raise ValueError("Changed audit/normalization provenance")
    check_data(rows)
    if check_cache:
        for path, digest in cfg["cache_records"].items():
            if sha(local(path)) != digest:
                raise ValueError("Cached record changed after head freeze")
            record = read(local(path))
            for name in ("raw_native", "latent"):
                if sha(local(record["outputs"][name]["path"])) != record["outputs"][name]["sha256"]:
                    raise ValueError("Cached feature changed after head freeze")
        for path, digest in cfg["telea_records"].items():
            if sha(local(path)) != digest:
                raise ValueError("Telea record changed after head freeze")
            item = read(local(path))["outputs"]["writeback"]
            if sha(local(item["path"])) != item["sha256"]:
                raise ValueError("Telea image changed after head freeze")
    return wrapped, rows


def preflight():
    """Engineering checks only: all test updates are CPU-only and discarded."""
    import numpy as np
    import torch
    from photo_revival.telea_residual_pilot import (
        TeleaResidualHead, compose_prediction, load_feature_tensor, load_normalization,
        load_telea, masked_mse, rgb_array,
    )
    torch.set_num_threads(4)
    frozen, rows = verify_freeze()
    path = OUT / "preflight.json"
    if path.exists():
        raise FileExistsError("Preflight already recorded; do not overwrite observations")
    by_id = {row["id"]: row for row in rows}
    frozen_protocol = read(OUT / "protocol.json")
    sample_ids = frozen_protocol["preflight_sample_ids"]
    if not sample_ids or len(sample_ids) != 8:
        raise ValueError("Expected the prior eight preselected training-only check samples")
    selected = [by_id[value] for value in sample_ids]
    normalization = load_normalization(OUT / "normalization.json")
    initial = torch.load(OUT / "initial_head.pt", map_location="cpu", weights_only=True)
    result = dict(status="running", training_freeze_signature=frozen["signature"],
                  protocol_sha256=frozen["config"]["protocol_sha256"],
                  normalization_sha256=frozen["config"]["normalization_sha256"],
                  initial_head_sha256=frozen["config"]["initial_head_sha256"],
                  device="cpu", sample_ids=sample_ids, native_size=[512, 512],
                  initialized_prediction_checks=[], gradient_checks={},
                  disposable_update_learning_rate=2e-4,
                  no_preflight_weights_saved_or_used_for_formal_training=True)
    try:
        model = TeleaResidualHead().eval()
        model.load_state_dict(initial["model_state"], strict=True)
        if bool(model.output.weight.any()) or bool(model.output.bias.any()):
            raise ValueError("Residual final layer was not zero initialized")
        for row in selected:
            degraded = rgb_array(local(row["degraded_path"]))
            telea = load_telea(row, TELEA, verify_hashes=True)
            common = None
            for arm in ARMS:
                x, clean, mask = load_feature_tensor(row, arm, normalization, CACHE, 42, verify_hashes=True)
                if common is None:
                    common = x[:7].clone()
                elif not torch.equal(x[:7], common):
                    raise ValueError("A/B/C preflight image/Telea/mask tensors differ")
                if arm == "A" and bool(x[7:].any()):
                    raise ValueError("A SD channels must be zero after normalization")
                with torch.no_grad():
                    prediction, delta = model(x[None], return_delta=True)
                native = compose_prediction(prediction, degraded, mask[0].numpy().astype(bool))
                if bool(delta.any()) or not np.array_equal(native, telea):
                    raise ValueError("Initial native uint8 prediction must exactly equal Telea")
                support = mask[0].numpy().astype(bool)
                if not np.array_equal(native[~support], degraded[~support]):
                    raise ValueError("Initial composition changed outside-support pixels")
                # An intentionally strong predicted change must still be masked by composition.
                probe = compose_prediction(torch.ones_like(prediction), degraded, support)
                if not np.array_equal(probe[~support], degraded[~support]):
                    raise ValueError("Compositor does not preserve outside-support pixels")
                result["initialized_prediction_checks"].append(dict(
                    id=row["id"], arm=arm, initial_uint8_equals_telea=True, initial_delta_exact_zero=True,
                    outside_exact=True, nonzero_probe_outside_exact=True,
                    initialized_masked_mse=float(masked_mse(prediction, clean[None], mask[None])),
                    native_pixels_sha256=hashlib.sha256(native.tobytes()).hexdigest()))
        # Zero final weights intentionally block encoder gradients on the first pass.
        # One real nonzero-LR disposable update opens the route for SD gradients.
        fixed = selected[0]
        for arm in ("A", "C"):
            model = TeleaResidualHead().train()
            model.load_state_dict(initial["model_state"], strict=True)
            x, clean, mask = load_feature_tensor(fixed, arm, normalization, CACHE, 42)
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
            loss0 = masked_mse(model(x[None]), clean[None], mask[None])
            loss0.backward()
            output_gradient = float(model.output.weight.grad.abs().max())
            initial_sd_gradient = float(model.encoder1.layers[0].weight.grad[:, 7:].abs().max())
            if not math.isfinite(output_gradient) or output_gradient <= 0 or initial_sd_gradient != 0:
                raise ValueError("Zero-output initialization gradient contract failed")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            prediction, delta = model(x[None], return_delta=True)
            loss1 = masked_mse(prediction, clean[None], mask[None])
            loss1.backward()
            sd_gradient = float(model.encoder1.layers[0].weight.grad[:, 7:].abs().max())
            if not math.isfinite(sd_gradient) or (arm == "A" and sd_gradient != 0) or (arm == "C" and sd_gradient <= 0):
                raise ValueError("Post-update SD feature gradient contract failed")
            if not bool(torch.isfinite(prediction).all()) or float(delta.detach().abs().max()) > 64 / 255 + 1e-7:
                raise ValueError("Residual output is nonfinite or exceeds the preregistered bound")
            result["gradient_checks"][arm] = dict(
                sample_id=fixed["id"], initial_output_weight_gradient_max=output_gradient,
                initial_sd_input_weight_gradient_max=initial_sd_gradient,
                after_nonzero_update_sd_input_weight_gradient_max=sd_gradient,
                initial_masked_mse=float(loss0.detach()), after_update_masked_mse=float(loss1.detach()),
                max_absolute_delta_0_1=float(delta.detach().abs().max()),
                weights_changed=state_fingerprint(model.state_dict()) != frozen["config"]["initial_head_sha256"])
        if sha(OUT / "initial_head.pt") != frozen["config"]["initial_head_file_sha256"]:
            raise ValueError("Preflight modified the formal initial checkpoint")
        result.update(status="passed", checked_predictions=24, completed_at=stamp(),
                      initial_checkpoint_unchanged=True)
        write(path, result)
        print(json.dumps(dict(preflight="passed", predictions=24, gradient_checks=result["gradient_checks"])), flush=True)
    except BaseException as error:
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        write(path, result)
        raise


def checked_preflight(frozen):
    value = read(OUT / "preflight.json")
    if (value["status"] != "passed" or value["training_freeze_signature"] != frozen["signature"]
            or value["initial_head_sha256"] != frozen["config"]["initial_head_sha256"]
            or not value["initial_checkpoint_unchanged"]
            or not value["no_preflight_weights_saved_or_used_for_formal_training"]):
        raise ValueError("The frozen CPU engineering preflight must pass before formal training")
    return sha(OUT / "preflight.json")


def train(arm):
    import torch
    from photo_revival.telea_residual_pilot import MODEL_CONFIG, TeleaResidualHead, load_feature_tensor, load_normalization, masked_mse
    frozen, rows = verify_freeze()
    preflight_digest = checked_preflight(frozen)
    logroot, modelroot = OUT, MODELS
    logdir, modeldir = logroot / arm, modelroot / arm
    if logdir.exists() or modeldir.exists():
        raise FileExistsError("Never overwrite/resume a head run, including failures")
    if not torch.cuda.is_available():
        raise ValueError("This bounded training requires CUDA")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    logdir.mkdir(parents=True)
    modeldir.mkdir(parents=True)
    normalization = load_normalization(logroot / "normalization.json")
    initial = torch.load(logroot / "initial_head.pt", weights_only=True, map_location="cpu")
    model = TeleaResidualHead()
    model.load_state_dict(initial["model_state"], strict=True)
    initial_fingerprint = state_fingerprint(model.state_dict())
    if initial_fingerprint != frozen["config"]["initial_head_sha256"]:
        raise ValueError("Head initialization differs from freeze")
    model = model.to("cuda").train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    def lr_scale(step):
        if step < 50:
            return step / 50
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - 50) / (1500 - 50))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    optimizer.zero_grad(set_to_none=True)
    rows_by = {row["id"]: row for row in rows}
    cfg = frozen["config"]
    state = dict(status="running", arm=arm, fit=False, started_at=stamp(), optimizer_steps=0,
                 microsteps_completed=0, skipped_updates=0, training_freeze_signature=frozen["signature"],
                 preflight_sha256=preflight_digest)
    write(logdir / "status.json", state)
    write(logdir / "run_config.json", dict(arm=arm, fit=False, training_freeze_signature=frozen["signature"],
                                           normalization_sha256=cfg["normalization_sha256"], parameters=PARAMETERS))
    started = time.perf_counter()
    trace_path = logdir / "microsteps.jsonl"
    sd_gradient_nonzero = False
    largest_sd_gradient = 0.0
    losses = []
    peer = None
    for other in ARMS:
        path = logroot / other / "microsteps.jsonl"
        if other != arm and path.exists():
            if read(logroot / other / "status.json")["status"] != "complete":
                raise ValueError("Do not pair against an incomplete arm")
            peer = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            break
    try:
        with trace_path.open("x", encoding="utf-8") as stream:
            for item in cfg["schedule"]:
                row = rows_by[item["sample_id"]]
                x, clean, mask = load_feature_tensor(row, arm, normalization, CACHE, 42)
                if item["flip"]:
                    x, clean, mask = (torch.flip(t, (-1,)) for t in (x, clean, mask))
                common = dict(**item, degraded_sha256=tensor_sha(x[:3]), telea_sha256=tensor_sha(x[3:6]),
                              target_sha256=tensor_sha(clean), mask_sha256=tensor_sha(mask))
                if peer is not None and common != peer[item["microstep"] - 1]["common"]:
                    raise ValueError("Paired order/flip/image tensors differ")
                if arm == "A" and bool(x[7:].any()):
                    raise ValueError("A must have zero SD features after normalization")
                feature_digest = tensor_sha(x[7:])
                prediction = model(x[None].to("cuda"))
                loss = masked_mse(prediction, clean[None].to("cuda"), mask[None].to("cuda"))
                if not bool(torch.isfinite(prediction).all()) or not bool(torch.isfinite(loss)):
                    raise ValueError("Nonfinite head output/loss")
                (loss / 4).backward()
                sd_grad = model.encoder1.layers[0].weight.grad[:, 7:]
                if not bool(torch.isfinite(sd_grad).all()):
                    raise ValueError("Nonfinite SD-channel gradient")
                gradient = float(sd_grad.detach().abs().max())
                largest_sd_gradient = max(largest_sd_gradient, gradient)
                sd_gradient_nonzero = sd_gradient_nonzero or gradient > 0
                if arm == "A" and gradient != 0:
                    raise ValueError("Zero SD channels generated data gradients")
                update = None
                if item["microstep"] % 4 == 0:
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if not bool(torch.isfinite(norm)):
                        raise ValueError("Nonfinite gradient; fixed budget may not skip/extend")
                    used_lr = optimizer.param_groups[0]["lr"]
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    state["optimizer_steps"] += 1
                    update = dict(step=state["optimizer_steps"], learning_rate=used_lr, gradient_norm_before_clip=float(norm))
                value = float(loss.detach())
                losses.append(value)
                stream.write(json.dumps(dict(common=common, common_sha256=signature(common), sd_feature_sha256=feature_digest,
                                             loss=value, max_sd_input_weight_gradient=gradient, update=update), allow_nan=False) + "\n")
                stream.flush()
                state["microsteps_completed"] = item["microstep"]
                if update:
                    state.update(elapsed_seconds=time.perf_counter() - started, latest_batch_mean_loss=sum(losses[-4:]) / 4,
                                 peak_cuda_memory_allocated_bytes=torch.cuda.max_memory_allocated())
                    write(logdir / "status.json", state)
                    if state["optimizer_steps"] == 1 or state["optimizer_steps"] % 50 == 0:
                        print(json.dumps(dict(arm=arm, fit=False, update=state["optimizer_steps"], total=cfg["optimizer_updates"],
                                              loss=state["latest_batch_mean_loss"], peak_gpu_GiB=torch.cuda.max_memory_allocated() / 2**30)), flush=True)
                del prediction, loss, x, clean, mask, sd_grad
        if state["optimizer_steps"] != cfg["optimizer_updates"] or state["microsteps_completed"] != cfg["optimizer_updates"] * 4:
            raise ValueError("Incomplete frozen budget")
        final_state = {name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()}
        final_fingerprint = state_fingerprint(final_state)
        if final_fingerprint == initial_fingerprint:
            raise ValueError("Head never changed")
        if arm != "A" and not sd_gradient_nonzero:
            raise ValueError("SD feature channels never received nonzero gradients")
        verify_freeze()
        if checked_preflight(frozen) != preflight_digest:
            raise ValueError("Preflight record changed during training")
        pending = modeldir / "final_pending"
        pending.mkdir()
        torch.save(dict(model_config=MODEL_CONFIG, model_state=final_state, arm=arm, fit=False,
                        normalization_sha256=cfg["normalization_sha256"], training_freeze_signature=frozen["signature"],
                        optimizer_steps=state["optimizer_steps"]), pending / "head.pt")
        pending.rename(modeldir / "final")
        state.update(status="complete", completed_at=stamp(), elapsed_seconds=time.perf_counter() - started)
        summary = dict(**state, normalization_sha256=cfg["normalization_sha256"],
                       initial_head_sha256=initial_fingerprint, initial_head_file_sha256=cfg["initial_head_file_sha256"],
                       final_head_state_sha256=final_fingerprint, final_head_sha256=sha(modeldir / "final/head.pt"),
                       trace_sha256=sha(trace_path), mean_loss=sum(losses) / len(losses),
                       sd_input_gradient_nonzero=sd_gradient_nonzero, largest_sd_input_weight_gradient=largest_sd_gradient,
                       paired_inputs_verified_online=peer is not None, all_finite=True)
        write(logdir / "training_summary.json", summary)
        write(modeldir / "training_summary.json", summary)
        write(logdir / "status.json", state)
        print(json.dumps(dict(complete=arm, fit=False, updates=state["optimizer_steps"], checkpoint=relative(modeldir / "final/head.pt"))), flush=True)
    except BaseException as error:
        state.update(status="failed", error=repr(error), traceback=traceback.format_exc(), failed_at=stamp())
        write(logdir / "status.json", state)
        raise
    finally:
        model = optimizer = None
        torch.cuda.empty_cache()


def audit_pair():
    frozen, _ = verify_freeze()
    preflight_digest = checked_preflight(frozen)
    summaries, traces = {}, {}
    for arm in ARMS:
        summary = read(OUT / arm / "training_summary.json")
        if (summary["status"] != "complete" or summary["optimizer_steps"] != 1500 or summary["microsteps_completed"] != 6000
                or summary["fit"] or summary["skipped_updates"] or not summary["all_finite"]
                or summary["training_freeze_signature"] != frozen["signature"]
                or summary["preflight_sha256"] != preflight_digest):
            raise ValueError("Every formal arm must complete its frozen budget")
        if sha(OUT / arm / "microsteps.jsonl") != summary["trace_sha256"] or sha(MODELS / arm / "final/head.pt") != summary["final_head_sha256"]:
            raise ValueError("Final model or trace changed")
        if summary["initial_head_sha256"] != frozen["config"]["initial_head_sha256"] or summary["normalization_sha256"] != frozen["config"]["normalization_sha256"]:
            raise ValueError("Different head initializations/normalization")
        if summary["final_head_state_sha256"] == summary["initial_head_sha256"] or (arm != "A" and not summary["sd_input_gradient_nonzero"]):
            raise ValueError("Head weights/features did not learn")
        summaries[arm] = summary
        traces[arm] = [json.loads(line) for line in (OUT / arm / "microsteps.jsonl").read_text(encoding="utf-8").splitlines()]
        if len(traces[arm]) != 6000:
            raise ValueError("Trace length mismatch")
    for index in range(6000):
        records = [traces[arm][index] for arm in ARMS]
        if any(r["common"] != records[0]["common"] or r["common_sha256"] != signature(r["common"]) for r in records):
            raise ValueError("Paired image/target/mask/order/flip differs")
        if records[0]["update"] and len({r["update"]["learning_rate"] for r in records}) != 1:
            raise ValueError("Learning-rate schedules differ")
    result = dict(status="passed", training_freeze_signature=frozen["signature"], matched_microsteps=6000,
                  preflight_sha256=preflight_digest,
                  same_initial_head=True, same_order_and_flips=True, same_normalization=True,
                  zero_skipped_updates=True, final_checkpoints={arm: summaries[arm]["final_head_sha256"] for arm in ARMS},
                  trace_sha256={arm: summaries[arm]["trace_sha256"] for arm in ARMS},
                  summary_sha256={arm: sha(OUT / arm / "training_summary.json") for arm in ARMS})
    write(OUT / "training_pair_audit.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--arm", choices=ARMS)
    action.add_argument("--audit-pair", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze()
    elif args.preflight:
        preflight()
    elif args.audit_pair:
        audit_pair()
    else:
        train(args.arm)


if __name__ == "__main__":
    main()
