"""Frozen A/B/C pixel-head pilot; fit C first, then matched formal training.

No SD weights are trained here. Fit uses its own16-cache normalization and never
initializes formal training. All formal arms start from identical seeded weights.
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
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
OUT = ROOT / "artifacts/evaluations/pixel_fusion_pilot_20261018"
MODELS = ROOT / "models/checkpoints/pixel_fusion_pilot_20261018"
CACHE = OUT / "cache"
ARMS = ("A", "B", "C")
PARAMETERS = dict(seed=42, native_size=[512, 512], optimizer="AdamW", learning_rate=2e-4,
                  weight_decay=1e-4, logical_batch_size=4, physical_batch_size=1,
                  gradient_accumulation=4, optimizer_updates=1500, fit_optimizer_updates=300,
                  warmup_updates=50, scheduler="cosine", scheduler_total_updates=1500,
                  gradient_clip_norm=1.0, precision="float32", amp=False,
                  loss="mean_per_image_original_support_normalized_RGB_MSE_0_1",
                  context_loss_weight=0.0, seed_for_train_cache=42,
                  horizontal_flip_probability=0.5, pixel_residual=False)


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
    for row in samples:
        for role in ("clean", "degraded", "mask"):
            local(row[role + "_path"])
    return p, digest, train, dev


def fit_rows(p, train):
    explicit = p.get("fit_sample_ids")
    if explicit is None:
        explicit = p.get("fit", {}).get("sample_ids")
    if explicit is None:
        sources = sorted({r["source_id"] for r in train})[:8]
        rows = [next(r for r in train if r["source_id"] == source and r["level"] == "medium") for source in sources]
    else:
        by = {r["id"]: r for r in train}
        rows = [by[value] for value in explicit]
    if len(rows) != 8 or len({r["source_id"] for r in rows}) != 8 or any(r["level"] != "medium" for r in rows):
        raise ValueError("Fit requires8 preselected unique-source medium train pairs")
    return rows


def roots(fit=False):
    return (OUT / "fit", MODELS / "fit") if fit else (OUT, MODELS)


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


def checked_cache_index(rows, protocol_digest, fit):
    from photo_revival.pixel_fusion_pilot import cache_record, cache_record_path
    audit_path = OUT / ("cache_fit_audit.json" if fit else "cache_audit.json")
    audit = read(audit_path)
    if audit.get("status") != "passed" or audit.get("protocol_sha256") != protocol_digest:
        raise ValueError("Cache scope audit must pass before head freeze")
    output = {}
    for row in rows:
        for source in ("base", "lora"):
            record = cache_record(CACHE, source, row, 42, verify_hashes=True)
            path = cache_record_path(CACHE, source, row["id"], 42)
            if (record["id"], record["source_id"], record["group"], record["method"], record["seed"]) != (row["id"], row["source_id"], "train", source, 42):
                raise ValueError("Cache identity mismatch")
            if record["data_hashes"] != {role: row[role + "_sha256"] for role in ("clean", "degraded", "mask")}:
                raise ValueError("Cache data differs from protocol")
            output[relative(path)] = sha(path)
    return output, dict(path=relative(audit_path), sha256=sha(audit_path))


def build_normalization(rows, record_index, protocol_digest, fit):
    import torch
    from photo_revival.pixel_fusion_pilot import FEATURE_NAMES, load_sd_features
    sum_values = torch.zeros(7, dtype=torch.float64)
    sum_squares = torch.zeros(7, dtype=torch.float64)
    pixels = 0
    for row in rows:
        for source in ("base", "lora"):
            value = load_sd_features(row, source, CACHE, 42).double()
            sum_values += value.sum(dim=(1, 2))
            sum_squares += value.square().sum(dim=(1, 2))
            pixels += value.shape[1] * value.shape[2]
    mean = sum_values / pixels
    variance = (sum_squares / pixels - mean.square()).clamp_min(0)
    std = variance.sqrt().clamp_min(1e-6)
    # Raw RGB already has the fixed[-1,1]scale. Only the four latent
    # channels use pooled train-cache statistics; keep RGB unchanged.
    mean[:3] = 0
    std[:3] = 1
    return dict(schema_version=1, scope="fit_train_only" if fit else "formal_train_only",
                feature_names=FEATURE_NAMES, mean=mean.tolist(), std=std.tolist(),
                population_variance=True, minimum_std=1e-6, cache_seed=42,
                training_pair_ids=[r["id"] for r in rows], n_samples=2 * len(rows), pixels_per_channel=pixels,
                cache_record_index_signature=signature(record_index), protocol_sha256=protocol_digest,
                normalization="rawRGB remains[-1,1]; four native-aligned final scaled latent channels use joint base+LoRA train mean/std; A zero after normalization")


def freeze(fit=False):
    import torch
    from photo_revival.pixel_fusion_pilot import MODEL_CONFIG, PixelFusionHead
    torch.set_num_threads(4)
    p, digest, train, _ = protocol()
    rows = fit_rows(p, train) if fit else train
    check_data(rows)
    cache_index, audit = checked_cache_index(rows, digest, fit)
    logroot, modelroot = roots(fit)
    logroot.mkdir(parents=True, exist_ok=True)
    norm = build_normalization(rows, cache_index, digest, fit)
    normalization_path = logroot / "normalization.json"
    if normalization_path.exists() and read(normalization_path) != norm:
        raise ValueError("Refusing to overwrite a different normalization")
    if not normalization_path.exists():
        write(normalization_path, norm)
    torch.manual_seed(42)
    model = PixelFusionHead()
    initial_state = {name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()}
    initial_fingerprint = state_fingerprint(initial_state)
    initial_path = logroot / "initial_head.pt"
    if initial_path.exists():
        saved = torch.load(initial_path, weights_only=True, map_location="cpu")
        if saved["model_config"] != MODEL_CONFIG or state_fingerprint(saved["model_state"]) != initial_fingerprint:
            raise ValueError("Initial head changed")
    else:
        torch.save(dict(model_config=MODEL_CONFIG, model_state=initial_state), initial_path)
    updates = PARAMETERS["fit_optimizer_updates"] if fit else PARAMETERS["optimizer_updates"]
    sources = [Path(__file__), ROOT / "src/photo_revival/pixel_fusion_pilot.py"]
    config = dict(protocol_sha256=digest, fit=fit, parameters=PARAMETERS, model_config=MODEL_CONFIG,
                  model_parameter_count=sum(p.numel() for p in model.parameters()), versions=versions(),
                  code_sha256={relative(path): sha(path) for path in sources},
                  cache_records=cache_index, cache_scope_audit=audit,
                  normalization_sha256=sha(normalization_path), initial_head_file_sha256=sha(initial_path),
                  initial_head_sha256=initial_fingerprint,
                  sample_ids=[r["id"] for r in rows], optimizer_updates=updates,
                  schedule=schedule(rows, updates * 4, flip=not fit),
                  loss="mean of4 per-image maskedRGB MSEs per update; no outside/context loss",
                  fit_initialization="seed42 original initialization, never carried into formal training")
    wrapped = dict(signature=signature(config), config=config)
    path = logroot / "training_freeze.json"
    if path.exists() and read(path) != wrapped:
        raise ValueError("Frozen head experiment differs; never silently mix runs")
    if not path.exists():
        write(path, wrapped)
    print(json.dumps(dict(frozen=wrapped["signature"], fit=fit, pairs=len(rows), parameters=config["model_parameter_count"])), flush=True)
    return wrapped


def verify_freeze(fit=False, check_cache=True):
    from photo_revival.pixel_fusion_pilot import MODEL_CONFIG
    p, digest, train, _ = protocol()
    rows = fit_rows(p, train) if fit else train
    logroot, _ = roots(fit)
    wrapped = read(logroot / "training_freeze.json")
    cfg = wrapped["config"]
    if (signature(cfg) != wrapped["signature"] or cfg["protocol_sha256"] != digest or
            cfg["parameters"] != PARAMETERS or cfg["model_config"] != MODEL_CONFIG or
            cfg["fit"] != fit or cfg["versions"] != versions()):
        raise ValueError("Frozen configuration changed")
    for path, digest in cfg["code_sha256"].items():
        if sha(local(path)) != digest:
            raise ValueError(f"Frozen code changed: {path}")
    for name, key in (("normalization.json", "normalization_sha256"), ("initial_head.pt", "initial_head_file_sha256")):
        if sha(logroot / name) != cfg[key]:
            raise ValueError(f"Frozen asset changed: {name}")
    if cfg["sample_ids"] != [r["id"] for r in rows] or cfg["schedule"] != schedule(rows, cfg["optimizer_updates"] * 4, flip=not fit):
        raise ValueError("Frozen sample order or flips changed")
    check_data(rows)
    if check_cache:
        for path, digest in cfg["cache_records"].items():
            if sha(local(path)) != digest:
                raise ValueError("Cached record changed after head freeze")
            record = read(local(path))
            for name in ("raw_native", "latent"):
                if sha(local(record["outputs"][name]["path"])) != record["outputs"][name]["sha256"]:
                    raise ValueError("Cached feature changed after head freeze")
    return wrapped, rows


def fit_measure(model, rows, normalization, device):
    import torch
    from photo_revival.pixel_fusion_pilot import load_feature_tensor, masked_mse
    output = []
    model.eval()
    with torch.no_grad():
        for row in rows:
            x, clean, mask = load_feature_tensor(row, "C", normalization, CACHE, 42)
            prediction = model(x[None].to(device))
            target, support = clean[None].to(device), mask[None].to(device)
            loss = float(masked_mse(prediction, target, support))
            original = (x[None, :3].to(device) + 1) / 2
            if not bool(torch.isfinite(prediction).all()) or not math.isfinite(loss):
                raise ValueError("Nonfinite fit observation")
            output.append(dict(id=row["id"], masked_mse=loss, input_masked_mse=float(masked_mse(original, target, support))))
    model.train()
    return output


def train(arm, fit=False):
    import torch
    from photo_revival.pixel_fusion_pilot import MODEL_CONFIG, PixelFusionHead, load_feature_tensor, load_normalization, masked_mse
    if fit and arm != "C":
        raise ValueError("The preregistered fit check trains C only")
    frozen, rows = verify_freeze(fit)
    logroot, modelroot = roots(fit)
    logdir, modeldir = logroot / arm, modelroot / arm
    if logdir.exists() or modeldir.exists():
        raise FileExistsError("Never overwrite/resume a head run, including failures")
    if not torch.cuda.is_available():
        raise ValueError("This bounded training requires CUDA")
    if not fit:
        gate = read(OUT / "fit/fit_gate.json")
        if gate["status"] != "passed":
            raise ValueError("Fit gate must pass before formal training")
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
    model = PixelFusionHead()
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
    state = dict(status="running", arm=arm, fit=fit, started_at=stamp(), optimizer_steps=0,
                 microsteps_completed=0, skipped_updates=0, training_freeze_signature=frozen["signature"])
    write(logdir / "status.json", state)
    write(logdir / "run_config.json", dict(arm=arm, fit=fit, training_freeze_signature=frozen["signature"],
                                           normalization_sha256=cfg["normalization_sha256"], parameters=PARAMETERS))
    started = time.perf_counter()
    trace_path = logdir / "microsteps.jsonl"
    sd_gradient_nonzero = False
    largest_sd_gradient = 0.0
    losses = []
    peer = None
    if not fit:
        for other in ARMS:
            path = logroot / other / "microsteps.jsonl"
            if other != arm and path.exists():
                if read(logroot / other / "status.json")["status"] != "complete":
                    raise ValueError("Do not pair against an incomplete arm")
                peer = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                break
    try:
        before = fit_measure(model, rows, normalization, "cuda") if fit else None
        if fit:
            write(logdir / "fit_before.json", before)
        with trace_path.open("x", encoding="utf-8") as stream:
            for item in cfg["schedule"]:
                row = rows_by[item["sample_id"]]
                x, clean, mask = load_feature_tensor(row, arm, normalization, CACHE, 42)
                if item["flip"]:
                    x, clean, mask = (torch.flip(t, (-1,)) for t in (x, clean, mask))
                common = dict(**item, degraded_sha256=tensor_sha(x[:3]), target_sha256=tensor_sha(clean), mask_sha256=tensor_sha(mask))
                if peer is not None and common != peer[item["microstep"] - 1]["common"]:
                    raise ValueError("Paired order/flip/image tensors differ")
                if arm == "A" and bool(x[4:].any()):
                    raise ValueError("A must have zero SD features after normalization")
                feature_digest = tensor_sha(x[4:])
                prediction = model(x[None].to("cuda"))
                loss = masked_mse(prediction, clean[None].to("cuda"), mask[None].to("cuda"))
                if not bool(torch.isfinite(prediction).all()) or not bool(torch.isfinite(loss)):
                    raise ValueError("Nonfinite head output/loss")
                (loss / 4).backward()
                sd_grad = model.encoder1.layers[0].weight.grad[:, 4:]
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
                        print(json.dumps(dict(arm=arm, fit=fit, update=state["optimizer_steps"], total=cfg["optimizer_updates"],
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
        after = fit_measure(model, rows, normalization, "cuda") if fit else None
        verify_freeze(fit)
        pending = modeldir / "final_pending"
        pending.mkdir()
        torch.save(dict(model_config=MODEL_CONFIG, model_state=final_state, arm=arm, fit=fit,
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
        if fit:
            write(logdir / "fit_after.json", after)
            before_mean = sum(r["masked_mse"] for r in before) / 8
            after_mean = sum(r["masked_mse"] for r in after) / 8
            input_mean = sum(r["input_masked_mse"] for r in after) / 8
            wins = sum(a["masked_mse"] < b["masked_mse"] for a, b in zip(after, before))
            clauses = dict(final_at_most30pct_initial=after_mean <= 0.30 * before_mean,
                           final_better_than_input=after_mean < input_mean, at_least7_of8_improved=wins >= 7,
                           finite_changed_and_sd_gradient=sd_gradient_nonzero and final_fingerprint != initial_fingerprint)
            write(logroot / "fit_gate.json", dict(status="passed" if all(clauses.values()) else "not_passed",
                  clauses=clauses, initial_mean_masked_mse=before_mean, final_mean_masked_mse=after_mean,
                  input_mean_masked_mse=input_mean, samples_improved=wins, training_freeze_signature=frozen["signature"],
                  normalization_sha256=cfg["normalization_sha256"], summary_sha256=sha(logdir / "training_summary.json")))
        print(json.dumps(dict(complete=arm, fit=fit, updates=state["optimizer_steps"], checkpoint=relative(modeldir / "final/head.pt"))), flush=True)
    except BaseException as error:
        state.update(status="failed", error=repr(error), traceback=traceback.format_exc(), failed_at=stamp())
        write(logdir / "status.json", state)
        raise
    finally:
        model = optimizer = None
        torch.cuda.empty_cache()


def audit_pair():
    frozen, _ = verify_freeze(False)
    summaries, traces = {}, {}
    for arm in ARMS:
        summary = read(OUT / arm / "training_summary.json")
        if (summary["status"] != "complete" or summary["optimizer_steps"] != 1500 or summary["microsteps_completed"] != 6000
                or summary["fit"] or summary["skipped_updates"] or not summary["all_finite"]
                or summary["training_freeze_signature"] != frozen["signature"]):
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
    action.add_argument("--arm", choices=ARMS)
    action.add_argument("--audit-pair", action="store_true")
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    if args.fit and args.audit_pair:
        parser.error("Fit has one C arm and uses fit_gate.json")
    if args.freeze:
        freeze(args.fit)
    elif args.audit_pair:
        audit_pair()
    else:
        train(args.arm, args.fit)


if __name__ == "__main__":
    main()
