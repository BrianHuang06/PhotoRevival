"""Independent CPU verification for the pixel fusion pilot.

Imports no project model, cache, loss, training or evaluation helpers. Recreates
the declared geometry, features, head forward pass and measurements from files.
CUDA is hidden before importing Torch. This verifier never runs diffusion.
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
OUT = ROOT / "artifacts/evaluations/pixel_fusion_pilot_20261018"
MODELS = ROOT / "models/checkpoints/pixel_fusion_pilot_20261018"
LEVELS = ("light", "medium", "heavy")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def local(value):
    path = (ROOT / value).resolve()
    path.relative_to(ROOT.resolve())
    return path


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def near(actual, expected, message, *, atol=1e-7, rtol=2e-5):
    require(math.isfinite(float(actual)) and math.isfinite(float(expected)), f"Nonfinite {message}")
    require(math.isclose(float(actual), float(expected), abs_tol=atol, rel_tol=rtol), f"{message}: {actual} differs from {expected}")


def tensor_sha(tensor):
    value = tensor.detach().contiguous().cpu()
    h = hashlib.sha256(str((list(value.shape), str(value.dtype))).encode())
    h.update(value.numpy().tobytes())
    return h.hexdigest()


def state_sha(state):
    h = hashlib.sha256()
    for name in sorted(state):
        h.update(name.encode())
        h.update(tensor_sha(state[name]).encode())
    return h.hexdigest()


def picture(path, mode="RGB"):
    from PIL import Image
    with Image.open(path) as image:
        return image.convert(mode)


def verify_protocol():
    p = read(OUT / "protocol.json")
    require(sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text(encoding="ascii").strip(), "Protocol hash differs")
    rows = p["samples"]
    require(len(rows) == len({r["id"] for r in rows}) == 228, "Protocol count/uniqueness differs")
    require(Counter(r["group"] for r in rows) == Counter(train=192, dev=36), "Protocol split sizes differ")
    for group, count in (("train", 64), ("dev", 12)):
        selected = [r for r in rows if r["group"] == group]
        require(len({r["source_id"] for r in selected}) == count, "Source count differs")
        for source in {r["source_id"] for r in selected}:
            require(Counter(r["level"] for r in selected if r["source_id"] == source) == Counter(LEVELS), "Severity selection differs")
    for key in ("source_id", "content_group", "clean_sha256", "clean_decoded_sha256"):
        require(not ({r[key] for r in rows if r["group"] == "train"} & {r[key] for r in rows if r["group"] == "dev"}), f"Train/dev overlap: {key}")
    import csv
    data = ROOT / "data/work/markedimages_v1/releases/texture_v3_512"
    with (data / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        release = list(csv.DictReader(stream))
    source_ids = {r["source_id"] for r in release if r["split"] == "train"}
    rank = lambda source: hashlib.sha256(("pixel-fusion-20261018-v1|" + source).encode()).hexdigest()
    ranked = sorted(source_ids, key=lambda source: (rank(source), source))
    require(len(source_ids) == 571 and set(ranked[:64]) == {r["source_id"] for r in rows if r["group"] == "train"}, "Training hash selection differs")
    expected_fit = [next(r["id"] for r in rows if r["source_id"] == source and r["level"] == "medium") for source in ranked[:8]]
    require(p["fit_sample_ids"] == expected_fit == p["fit_check"]["sample_ids"], "Eight fit identities differ")
    old = read(ROOT / "artifacts/evaluations/qkvout_full_epoch_step429_seed42/samples.json")
    require({r["id"] for r in rows if r["group"] == "dev"} == {r["sample_id"] for r in old}, "Observed development selection differs")
    old_split = read(local(p["cache"]["lora_checkpoint"]).parent / "split_sample_ids.json")
    require(not ({r["id"] for r in rows if r["group"] == "dev"} & set(old_split["train"])), "Dev was used by old LoRA training")
    checked = {}
    for row in rows:
        require(row["original_size"] == [512, 512], "Non-native512 input declared")
        for role in ("clean", "degraded", "mask"):
            path = local(row[role+"_path"])
            if path not in checked:
                checked[path] = sha(path)
            require(checked[path] == row[role+"_sha256"], "Original input changed")
    for path, item in p["source_assets"].items():
        require(sha(local(path)) == item["sha256"], "Protocol source asset changed")
    return p, {"status": "passed", "train_pairs": 192, "train_sources": 64, "dev_pairs": 36, "dev_sources": 12,
               "source_files_hashed": len(checked), "sealed_test_files_opened": 0}


def verify_cache(p, fit):
    import numpy as np
    from PIL import Image
    frozen = read(OUT / "cache_config.json")
    config = frozen["config"]
    require(signature(config) == frozen["signature"] and config["protocol_sha256"] == sha(OUT / "protocol.json"), "Cache freeze binding differs")
    for path, digest in config["code_sha256"].items():
        require(sha(path) == digest, f"Frozen cache code changed: {path}")
    for path, digest in config["adapter_sha256"].items():
        require(sha(local(path)) == digest, "Cached old adapter changed")
    selected = [next(r for r in p["samples"] if r["id"] == sid) for sid in p["fit_sample_ids"]] if fit else p["samples"]
    record_index, pairs = {}, 0
    for row in selected:
        original, mask = picture(local(row["degraded_path"])), picture(local(row["mask_path"]), "L")
        work = original.resize((256, 256), Image.Resampling.LANCZOS)
        work_mask = mask.resize((256, 256), Image.Resampling.NEAREST)
        for seed in ([42] if row["group"] == "train" else [42, 817]):
            pair = []
            for method in ("base", "lora"):
                path = OUT / "cache" / method / row["id"] / f"seed{seed}" / "record.json"
                r = read(path)
                require((r["id"], r["source_id"], r["group"], r["level"], r["method"], r["seed"])
                        == (row["id"], row["source_id"], row["group"], row["level"], method, seed), "Cache identity differs")
                require(r["cache_signature"] == signature({"config_signature": frozen["signature"], "method": method, "row": row, "seed": seed})
                        and r["config_signature"] == frozen["signature"], "Cache signature differs")
                require(r["geometry"] == {"working_size": [256, 256], "fitted_size": [256, 256], "native_size": [512, 512]}, "Cache geometry differs")
                require(r["data_hashes"] == {role: row[role+"_sha256"] for role in ("clean", "degraded", "mask")}, "Cache input binding differs")
                require(set(r["outputs"]) == {"raw_working", "raw_native", "legacy_final", "latent"}, "Cache output set differs")
                for name, item in r["outputs"].items():
                    asset = local(item["path"])
                    require(asset.parent == path.parent and sha(asset) == item["sha256"], "Cache artifact hash/location differs")
                latent = np.load(local(r["outputs"]["latent"]["path"]), allow_pickle=False)
                require(latent.dtype == np.float32 and latent.shape == (4, 32, 32) and np.isfinite(latent).all() and latent.any(), "Malformed decoder-derived scaled latent")
                raw = picture(local(r["outputs"]["raw_working"]["path"]))
                require(raw.size == (256, 256), "Raw working RGB size differs")
                native = raw.resize((512, 512), Image.Resampling.LANCZOS)
                require(np.array_equal(np.asarray(native), np.asarray(picture(local(r["outputs"]["raw_native"]["path"])))), "Raw native RGB projection differs")
                composite = Image.composite(Image.composite(raw, work, work_mask).resize((512, 512), Image.Resampling.LANCZOS), original, mask)
                require(np.array_equal(np.asarray(composite), np.asarray(picture(local(r["outputs"]["legacy_final"]["path"])))), "Legacy two-stage composition differs")
                require(r["stats"]["actual_steps"] == len(r["stats"]["timesteps"]) == 4, "Unexpected diffusion budget")
                if method == "base":
                    require(r["stats"]["adapter_runtime"] == {"base_without_adapter": True}, "Base contains an adapter")
                else:
                    runtime = r["stats"]["adapter_runtime"]
                    require(runtime["active_adapter"] == "default" and runtime["scale"] == 1.0 and runtime["exact_saved_tensors_matched"] > 0
                            and r["stats"]["audited_adapter_forwards"] > 0 and r["stats"]["largest_adapter_contribution"] > 0, "LoRA runtime contribution absent")
                record_index[relative(path)] = sha(path)
                pair.append(r)
            for key in ("first_latent_sha256", "mask_sha256", "condition_sha256", "text_sha256", "pooled_sha256", "timesteps"):
                require(pair[0]["stats"][key] == pair[1]["stats"][key], f"Base/LoRA inputs differ: {key}")
            for name in ("latent", "raw_native"):
                require(pair[0]["outputs"][name]["sha256"] != pair[1]["outputs"][name]["sha256"], "Base/LoRA features unexpectedly identical")
            pairs += 1
    expected = 16 if fit else 528
    require(len(record_index) == expected, "Cache incomplete")
    audit_path = OUT / ("cache_fit_audit.json" if fit else "cache_audit.json")
    audit = read(audit_path)
    require(audit["status"] == "passed" and audit["records"] == expected and audit["record_sha256"] == record_index,
            "Producer cache audit differs from independent audit")
    return {"status": "passed", "records": expected, "paired_cache_inputs": pairs,
            "independent_double_compositions": expected, "cache_config_signature": frozen["signature"],
            "cache_audit_sha256": sha(audit_path), "limitations": "Checks saved cache evidence and frozen capture code; does not rerun diffusion or reconstruct scheduler latent before FP16 division."}


def mapped_features(row, source, seed=42):
    import numpy as np
    import torch
    from torch.nn import functional as F
    record = read(OUT / "cache" / source / row["id"] / f"seed{seed}" / "record.json")
    raw = np.array(picture(local(record["outputs"]["raw_native"]["path"])), dtype=np.float32)
    rgb = torch.from_numpy(raw / 127.5 - 1).permute(2, 0, 1)
    latent = torch.from_numpy(np.load(local(record["outputs"]["latent"]["path"]), allow_pickle=False).copy())[None]
    # Native512 selected images fit exactly into work256. Keep both specified
    # bilinear interpolation operations rather than changing the feature recipe.
    latent = F.interpolate(latent, size=(256, 256), mode="bilinear", align_corners=False)
    latent = F.interpolate(latent, size=(512, 512), mode="bilinear", align_corners=False)[0]
    return torch.cat((rgb, latent), dim=0)


def input_tensors(row, arm, normalization, seed=42, zero_sd=False):
    import numpy as np
    import torch
    degraded = np.array(picture(local(row["degraded_path"])), dtype=np.float32)
    clean = np.array(picture(local(row["clean_path"])), dtype=np.float32)
    mask = np.array(picture(local(row["mask_path"]), "L"))
    require(np.isin(mask, [0, 255]).all() and (mask > 0).any(), "Invalid training support")
    rgb = torch.from_numpy(degraded / 127.5 - 1).permute(2, 0, 1)
    target = torch.from_numpy(clean / 255).permute(2, 0, 1)
    support = torch.from_numpy((mask > 0).astype(np.float32))[None]
    if arm == "A" or zero_sd:
        sd = torch.zeros((7, 512, 512), dtype=torch.float32)
    else:
        sd = mapped_features(row, "base" if arm == "B" else "lora", seed)
        sd = (sd - torch.tensor(normalization["mean"], dtype=torch.float32)[:, None, None]) / torch.tensor(normalization["std"], dtype=torch.float32)[:, None, None]
    return torch.cat((rgb, support, sd), 0), target, support


def independent_head_forward(value, state):
    from torch.nn import functional as F
    import torch
    def block(x, name):
        for number in (0, 2):
            stem = f"{name}.layers.{number}"
            x = F.silu(F.conv2d(x, state[stem+".weight"], state[stem+".bias"], padding=1))
        return x
    e1 = block(value, "encoder1")
    e2 = block(F.avg_pool2d(e1, 2), "encoder2")
    z = block(F.avg_pool2d(e2, 2), "bottleneck")
    z = block(torch.cat((F.interpolate(z, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2), dim=1), "decoder2")
    z = block(torch.cat((F.interpolate(z, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1), dim=1), "decoder1")
    return torch.sigmoid(F.conv2d(z, state["output.weight"], state["output.bias"]))


def independently_seeded_state():
    import torch
    torch.manual_seed(42)
    specification = [("encoder1", 11, 24), ("encoder2", 24, 48), ("bottleneck", 48, 96),
                     ("decoder2", 144, 48), ("decoder1", 72, 24)]
    state = {}
    for name, input_width, width in specification:
        for number, source_width in ((0, input_width), (2, width)):
            layer = torch.nn.Conv2d(source_width, width, 3, padding=1)
            state[f"{name}.layers.{number}.weight"] = layer.weight.detach()
            state[f"{name}.layers.{number}.bias"] = layer.bias.detach()
    layer = torch.nn.Conv2d(24, 3, 1)
    state["output.weight"], state["output.bias"] = layer.weight.detach(), layer.bias.detach()
    return state


def verify_training(p, fit):
    import numpy as np
    import torch
    torch.set_num_threads(4)
    logroot, modelroot = (OUT / "fit", MODELS / "fit") if fit else (OUT, MODELS)
    frozen = read(logroot / "training_freeze.json")
    cfg = frozen["config"]
    require(signature(cfg) == frozen["signature"] and cfg["protocol_sha256"] == sha(OUT / "protocol.json"), "Head freeze binding differs")
    require(cfg["fit"] == fit and cfg["optimizer_updates"] == (300 if fit else 1500), "Training budget differs")
    parameters = cfg["parameters"]
    for key, expected in {"seed": 42, "native_size": [512, 512], "optimizer": "AdamW", "learning_rate": 2e-4,
                          "weight_decay": 1e-4, "logical_batch_size": 4, "physical_batch_size": 1,
                          "gradient_accumulation": 4, "optimizer_updates": 1500, "fit_optimizer_updates": 300,
                          "warmup_updates": 50, "scheduler_total_updates": 1500, "precision": "float32", "amp": False,
                          "context_loss_weight": 0.0, "pixel_residual": False}.items():
        require(parameters[key] == expected, f"Training parameter differs from design: {key}")
    for path, digest in cfg["code_sha256"].items():
        require(sha(local(path)) == digest, f"Frozen head code changed: {path}")
    for name, key in (("normalization.json", "normalization_sha256"), ("initial_head.pt", "initial_head_file_sha256")):
        require(sha(logroot / name) == cfg[key], "Frozen head artifact changed")
    train = sorted((r for r in p["samples"] if r["group"] == "train"), key=lambda r: r["id"])
    selected = [next(r for r in train if r["id"] == sid) for sid in p["fit_sample_ids"]] if fit else train
    require(cfg["sample_ids"] == [r["id"] for r in selected], "Head training samples differ")
    norm = read(logroot / "normalization.json")
    require(norm["training_pair_ids"] == cfg["sample_ids"] and norm["n_samples"] == 2*len(selected), "Normalization population differs")
    require(norm["mean"][:3] == [0, 0, 0] and norm["std"][:3] == [1, 1, 1], "RGB was standardized instead of fixed[-1,1]")
    sums, squares, pixels = torch.zeros(4, dtype=torch.float64), torch.zeros(4, dtype=torch.float64), 0
    index = {}
    for row in selected:
        for source in ("base", "lora"):
            path = OUT / "cache" / source / row["id"] / "seed42/record.json"
            index[relative(path)] = sha(path)
            value = mapped_features(row, source)[3:].double()
            sums += value.sum(dim=(1, 2)); squares += value.square().sum(dim=(1, 2))
            pixels += 512*512
    expected_mean = sums/pixels
    expected_std = (squares/pixels-expected_mean.square()).clamp_min(0).sqrt().clamp_min(1e-6)
    for actual, expected in zip(norm["mean"][3:], expected_mean):
        near(actual, expected, "Independent latent mean", atol=1e-10, rtol=1e-9)
    for actual, expected in zip(norm["std"][3:], expected_std):
        near(actual, expected, "Independent latent std", atol=1e-10, rtol=1e-9)
    require(norm["pixels_per_channel"] == pixels and cfg["cache_records"] == index and norm["cache_record_index_signature"] == signature(index), "Normalization cache binding differs")
    initial = torch.load(logroot / "initial_head.pt", map_location="cpu", weights_only=True)
    initial_state = initial["model_state"]
    reference_state = independently_seeded_state()
    require(set(initial_state) == set(reference_state) and all(torch.equal(value, reference_state[name]) for name, value in initial_state.items()), "Initial tensors differ from independently constructed seed42 architecture")
    require(state_sha(initial_state) == cfg["initial_head_sha256"], "Initial state fingerprint differs")
    if not fit:
        fit_initial = torch.load(OUT / "fit/initial_head.pt", map_location="cpu", weights_only=True)["model_state"]
        require(all(torch.equal(value, fit_initial[name]) for name, value in initial_state.items()), "Formal did not restart the original random head")
        require(read(OUT / "validation/fit.json")["status"] == "passed" and read(OUT / "fit/fit_gate.json")["status"] == "passed", "Fit must independently pass before formal")
    total_microsteps = (300 if fit else 1500)*4
    expected_schedule, epoch = [], 0
    while len(expected_schedule) < total_microsteps:
        ordered = list(selected)
        random.Random(42+epoch).shuffle(ordered)
        for row in ordered:
            step = len(expected_schedule)+1
            flip = (not fit) and random.Random(f"pixel-fusion-v1|42|{step}|flip").random() < 0.5
            expected_schedule.append({"microstep": step, "epoch": epoch, "sample_id": row["id"], "flip": bool(flip)})
            if len(expected_schedule) == total_microsteps:
                break
        epoch += 1
    require(cfg["schedule"] == expected_schedule, "Independent sample schedule differs")
    all_traces, summaries, finals = {}, {}, {}
    image_hashes = {}
    by_id = {r["id"]: r for r in selected}
    for arm in (("C",) if fit else ("A", "B", "C")):
        summary = read(logroot / arm / "training_summary.json")
        require(summary["status"] == "complete" and summary["optimizer_steps"]*4 == summary["microsteps_completed"] == total_microsteps
                and summary["skipped_updates"] == 0 and summary["all_finite"], "Incomplete or invalid head training")
        require(summary["training_freeze_signature"] == frozen["signature"] and summary["initial_head_sha256"] == cfg["initial_head_sha256"]
                and summary["normalization_sha256"] == cfg["normalization_sha256"], "Head summary binding differs")
        checkpoint = modelroot / arm / "final/head.pt"
        require(sha(checkpoint) == summary["final_head_sha256"] and sha(logroot / arm / "microsteps.jsonl") == summary["trace_sha256"], "Trained head/trace changed")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = saved["model_state"]
        require(set(state) == set(initial_state) and all(torch.isfinite(value).all() for value in state.values()), "Invalid final head tensors")
        require(state_sha(state) == summary["final_head_state_sha256"] != cfg["initial_head_sha256"], "Head unchanged or fingerprint differs")
        trace = [json.loads(line) for line in (logroot / arm / "microsteps.jsonl").read_text(encoding="utf-8").splitlines()]
        require(len(trace) == total_microsteps, "Trace length differs")
        largest_gradient = 0.0
        for step, record, item in zip(range(1, total_microsteps+1), trace, expected_schedule):
            common = record["common"]
            require(all(common[k] == v for k, v in item.items()) and record["common_sha256"] == signature(common), "Trace order/flip changed")
            cache_key = (item["sample_id"], item["flip"], arm)
            if cache_key not in image_hashes:
                x, clean, mask = input_tensors(by_id[item["sample_id"]], arm, norm)
                if item["flip"]:
                    x, clean, mask = (torch.flip(t, (-1,)) for t in (x, clean, mask))
                image_hashes[cache_key] = {"degraded_sha256": tensor_sha(x[:3]), "target_sha256": tensor_sha(clean), "mask_sha256": tensor_sha(mask), "sd_feature_sha256": tensor_sha(x[4:])}
            for key in ("degraded_sha256", "target_sha256", "mask_sha256"):
                require(common[key] == image_hashes[cache_key][key], "Independent training tensor differs")
            require(record["sd_feature_sha256"] == image_hashes[cache_key]["sd_feature_sha256"], "SD feature tensor differs")
            require(math.isfinite(record["loss"]) and 0 <= record["loss"] <= 1, "Invalid sigmoid RGB MSE")
            gradient = record["max_sd_input_weight_gradient"]
            require(math.isfinite(gradient) and gradient >= 0 and (arm != "A" or gradient == 0), "Invalid SD input-channel data gradient")
            largest_gradient = max(largest_gradient, gradient)
            if step % 4:
                require(record["update"] is None, "Premature optimizer step")
            else:
                update = record["update"]
                number = step//4
                require(update["step"] == number and math.isfinite(update["gradient_norm_before_clip"]), "Invalid optimizer record")
                previous = number-1
                scale = previous/50 if previous < 50 else 0.5*(1+math.cos(math.pi*(previous-50)/1450))
                near(update["learning_rate"], 2e-4*scale, "Learning rate", atol=1e-12)
        near(summary["mean_loss"], math.fsum(r["loss"] for r in trace)/total_microsteps, "Mean trace loss")
        near(summary["largest_sd_input_weight_gradient"], largest_gradient, "Largest feature-channel gradient", atol=1e-12)
        require(summary["sd_input_gradient_nonzero"] == (largest_gradient > 0) and (arm == "A" or largest_gradient > 0), "SD feature gradient witness absent")
        all_traces[arm], summaries[arm], finals[arm] = trace, summary, state
    if not fit:
        for index in range(total_microsteps):
            require(all(all_traces[arm][index]["common"] == all_traces["A"][index]["common"] for arm in ("B", "C")), "Formal paired inputs differ")
    gate_result = None
    if fit:
        first_item = expected_schedule[0]
        x0, y0, m0 = input_tensors(by_id[first_item["sample_id"]], "C", norm)
        probe_state = {name: value.detach().clone().requires_grad_(name == "encoder1.layers.0.weight")
                       for name, value in initial_state.items()}
        p0 = independent_head_forward(x0[None], probe_state)[0]
        probe_loss = ((p0-y0).square()*m0).sum()/(3*m0.sum())
        gradient = torch.autograd.grad(probe_loss/4, probe_state["encoder1.layers.0.weight"])[0][:, 4:]
        gradient_max = float(gradient.abs().max())
        require(torch.isfinite(gradient).all() and gradient_max > 0, "Independent head SD-channel gradient is absent")
        near(gradient_max, all_traces["C"][0]["max_sd_input_weight_gradient"], "Independent first-step SD-channel gradient", atol=1e-8, rtol=0.01)
        del x0, y0, m0, probe_state, p0, probe_loss, gradient
        observations = {}
        for phase, state in (("before", initial_state), ("after", finals["C"])):
            logged = read(logroot / "C" / f"fit_{phase}.json")
            require([r["id"] for r in logged] == cfg["sample_ids"], "Fit assessment identities differ")
            measurements = []
            with torch.no_grad():
                for row, item in zip(selected, logged):
                    x, clean, mask = input_tensors(row, "C", norm)
                    pred = independent_head_forward(x[None], state)[0]
                    value = float(((pred.double()-clean.double()).square()*mask.double()).sum()/(3*mask.double().sum()))
                    inp = (x[:3]+1)/2
                    input_value = float(((inp.double()-clean.double()).square()*mask.double()).sum()/(3*mask.double().sum()))
                    near(item["masked_mse"], value, "Independent CPU fit MSE", atol=3e-7, rtol=2e-4)
                    near(item["input_masked_mse"], input_value, "Independent input masked MSE", atol=1e-8)
                    measurements.append({"id": row["id"], "masked_mse": value, "input_masked_mse": input_value})
            observations[phase] = measurements
        initial_mean = math.fsum(r["masked_mse"] for r in observations["before"])/8
        final_mean = math.fsum(r["masked_mse"] for r in observations["after"])/8
        input_mean = math.fsum(r["input_masked_mse"] for r in observations["after"])/8
        wins = sum(after["masked_mse"] < before["masked_mse"] for before, after in zip(observations["before"], observations["after"]))
        clauses = {"final_at_most30pct_initial": final_mean <= 0.30*initial_mean, "final_better_than_input": final_mean < input_mean,
                   "at_least7_of8_improved": wins >= 7, "finite_changed_and_sd_gradient": True}
        gate = read(logroot / "fit_gate.json")
        require(gate["clauses"] == clauses and gate["status"] == ("passed" if all(clauses.values()) else "not_passed"), "Fit gate differs from independent forward measurements")
        near(gate["initial_mean_masked_mse"], initial_mean, "Fit initial mean", atol=3e-7, rtol=2e-4)
        near(gate["final_mean_masked_mse"], final_mean, "Fit final mean", atol=3e-7, rtol=2e-4)
        gate_result = {"status": gate["status"], "clauses": clauses, "independent_initial_mean": initial_mean,
                       "independent_final_mean": final_mean, "independent_input_mean": input_mean, "improved_pairs": wins,
                       "independent_first_step_sd_gradient_max": gradient_max}
    require(not torch.cuda.is_initialized(), "CPU validator initialized CUDA")
    return {"status": "passed", "fit": fit, "microsteps_per_arm": total_microsteps, "arms": list(all_traces),
            "initial_tensors_independently_reproduced": True, "normalization_independently_recomputed": True,
            "training_inputs_independently_recomputed": len(image_hashes), "training_freeze_signature": frozen["signature"],
            "fit_gate": gate_result, "limitations": ["Does not replay all optimizer updates; checks immutable final tensors and all logged inputs/order/gradients/updates.",
                                                     "Fit before/after MSE is independently recomputed through a separate functional CPU head implementation."]}


def verify_evaluation(p):
    import cv2
    import importlib.metadata
    import numpy as np
    import torch
    from html.parser import HTMLParser
    from urllib.parse import unquote, urlparse
    from skimage.metrics import structural_similarity
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    heads, references, seeds = ("A", "B", "C", "C_zero_sd"), ("input", "telea", "old_lora"), (42, 817)
    metrics_names = ("full_mse", "masked_mse", "full_psnr_db", "masked_psnr_db", "full_ssim", "outside_change_mae")
    frozen = read(OUT / "evaluation_freeze.json")
    cfg = frozen["config"]
    require(signature(cfg) == frozen["signature"] and cfg["protocol_sha256"] == sha(OUT / "protocol.json"), "Evaluator freeze differs")
    for path, digest in cfg["files"].items():
        require(sha(local(path)) == digest, "Frozen evaluator code/input changed")
    for package, version in cfg["versions"].items():
        require(importlib.metadata.version(package) == version, "Evaluation package version changed")
    require(cfg["methods"] == ["A", "B", "C"] and cfg["diagnostics"] == ["C_zero_sd"] and cfg["seeds"] == [42, 817], "Evaluation arms differ")
    for stage in ("cache", "training"):
        audited = read(OUT / "validation" / f"{stage}.json")
        require(audited["status"] == "passed" and audited["protocol_sha256"] == cfg["protocol_sha256"], "Independent prerequisite audit missing")
    norm = read(OUT / "normalization.json")
    method_configs, states = {}, {}
    for method in heads:
        wrapped = read(OUT / "evaluation_configs" / f"{method}.json")
        config = wrapped["config"]
        require(signature(config) == wrapped["signature"] and config["evaluator_signature"] == frozen["signature"], "Method freeze differs")
        arm = "C" if method == "C_zero_sd" else method
        require(config["checkpoint_arm"] == arm and config["device"] == "cpu" and config["method"] == method, "Method checkpoint/device differs")
        checkpoint = config["checkpoint"]
        require(sha(local(checkpoint["checkpoint_path"])) == checkpoint["checkpoint_sha256"], "Evaluated head changed")
        require(sha(local(checkpoint["summary_path"])) == checkpoint["summary_sha256"], "Bound training summary changed")
        require(config["normalization_sha256"] == sha(OUT / "normalization.json") and config["cache_audit_sha256"] == sha(OUT / "cache_audit.json"), "Inference features changed")
        audit = config["training_audit"]
        require(sha(local(audit["path"])) == audit["sha256"] and audit["fit_gate_sha256"] == sha(OUT / "fit/fit_gate.json"), "Inference training audit binding changed")
        if arm not in states:
            states[arm] = torch.load(local(checkpoint["checkpoint_path"]), map_location="cpu", weights_only=True)["model_state"]
        method_configs[method] = wrapped

    def score(target, result, original, support):
        c, o, d = [np.asarray(image, dtype=np.float64) for image in (target, result, original)]
        mask = np.asarray(support) > 0
        require(c.shape == o.shape == d.shape == (512, 512, 3) and mask.any(), "Metric image/support invalid")
        difference = o-c
        full = float(np.sum(difference*difference)/difference.size)
        selected = difference[mask]
        damaged = float(np.sum(selected*selected)/selected.size)
        return {"full_mse": full, "masked_mse": damaged,
                "full_psnr_db": None if full == 0 else 20*math.log10(255)-10*math.log10(full),
                "masked_psnr_db": None if damaged == 0 else 20*math.log10(255)-10*math.log10(damaged),
                "full_ssim": float(structural_similarity(c, o, data_range=255, channel_axis=2)),
                "outside_change_mae": float(np.abs(o-d)[~mask].mean()) if (~mask).any() else None,
                "damaged_pixels": int(mask.sum()), "outside_pixels": int((~mask).sum())}

    def values_match(actual, expected, label):
        require(set(actual) == set(expected), f"Different metric keys: {label}")
        for key, value in expected.items():
            if value is None:
                require(actual[key] is None, f"Expected missing metric: {label}/{key}")
            else:
                near(actual[key], value, f"{label}/{key}", atol=1e-8, rtol=1e-10)

    rows = [r for r in p["samples"] if r["group"] == "dev"]
    visual_ids = {r["id"] for r in p["preselected_visual_review"]["samples"]}
    records, checked_images, forward_checks = [], 0, 0
    for row in rows:
        clean, degraded, mask = [picture(local(row[k+"_path"]), "L" if k == "mask" else "RGB") for k in ("clean", "degraded", "mask")]
        support = np.asarray(mask) > 0
        for method in (*references, *heads):
            for seed in ((None,) if method in ("input", "telea") else seeds):
                directory = OUT / "predictions" / row["id"] / (method if seed is None else f"{method}__seed{seed}")
                record = read(directory / "record.json")
                require(tuple(record[k] for k in ("id", "source_id", "level", "method", "seed"))
                        == (row["id"], row["source_id"], row["level"], method, seed), "Output record identity differs")
                expected_signature = signature({"evaluation": frozen["signature"], "row": row, "method": method, "seed": seed,
                                                "cache_audit_sha256": sha(OUT / "cache_audit.json") if method == "old_lora" else None}) if method in references else signature(
                    {"config_signature": method_configs[method]["signature"], "row": row, "seed": seed})
                require(record["inference_signature"] == expected_signature, "Prediction signature mismatch")
                require(set(record["outputs"]) == ({"writeback"} if method in references else {"writeback", "raw_native"}), "Wrong output set")
                images = {}
                for name, asset in record["outputs"].items():
                    path = local(asset["path"])
                    require(path.parent == directory and sha(path) == asset["sha256"], "Prediction image changed/location differs")
                    images[name] = picture(path)
                    require(images[name].size == tuple(asset["size"]) == (512, 512), "Prediction dimensions differ")
                    checked_images += 1
                primary = score(clean, images["writeback"], degraded, mask)
                values_match(record["primary_metrics"], primary, "independent saved-pixel metric")
                require(primary["outside_change_mae"] in (None, 0), "Writeback modified intact input")
                if method in heads:
                    raw_metrics = score(clean, images["raw_native"], degraded, mask)
                    values_match(record["raw_metrics"], raw_metrics, "independent raw metric")
                    rebuilt = np.array(degraded)
                    rebuilt[support] = np.asarray(images["raw_native"])[support]
                    require(np.array_equal(rebuilt, np.asarray(images["writeback"])), "Head output is not exact masked composition")
                    arm = "C" if method == "C_zero_sd" else method
                    x, _, _ = input_tensors(row, arm, norm, seed, zero_sd=method == "C_zero_sd")
                    require(record["stats"]["input_tensor_sha256"] == hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest(), "Independent head input differs")
                    require(record["stats"]["sd_features_zero"] == (method in ("A", "C_zero_sd")), "Ablation input differs")
                    for source in ("base", "lora"):
                        cached = read(OUT / "cache" / source / row["id"] / f"seed{seed}/record.json")
                        require(record["stats"][source+"_cache_signature"] == cached["cache_signature"], "Head cache provenance differs")
                    if row["id"] in visual_ids and seed == 42:
                        with torch.no_grad():
                            prediction = independent_head_forward(x[None], states[arm])[0].permute(1, 2, 0).numpy()
                        rounded = np.clip(np.rint(prediction*255), 0, 255).astype(np.uint8)
                        require(np.array_equal(rounded, np.asarray(images["raw_native"])), "Independent functional CPU head differs on a preregistered visual sample")
                        forward_checks += 1
                elif method == "input":
                    require(np.array_equal(np.asarray(degraded), np.asarray(images["writeback"])), "Input reference differs")
                elif method == "telea":
                    expected = cv2.inpaint(np.asarray(degraded), np.asarray(mask), 3, cv2.INPAINT_TELEA)
                    require(np.array_equal(expected, np.asarray(images["writeback"])), "Telea reference differs")
                else:
                    cached = read(OUT / "cache/lora" / row["id"] / f"seed{seed}/record.json")
                    require(np.array_equal(np.asarray(picture(local(cached["outputs"]["legacy_final"]["path"]))), np.asarray(images["writeback"])), "Old LoRA reference differs from actual cache")
                records.append(record)
    require(len(records) == 432 and checked_images == 720 and forward_checks == 12, "Incomplete output or forward verification")
    key = lambda r: (r["id"], r["method"], r["seed"])
    lookup = {key(r): r for r in records}
    exported = read(OUT / "evaluation_records.json")
    require(len(exported) == len(lookup) == 432 and {key(r): r for r in exported} == lookup, "Exported evaluation table differs")
    for row in rows:
        for method in ("A", "C_zero_sd"):
            for output in ("writeback", "raw_native"):
                require(lookup[(row["id"], method, 42)]["outputs"][output]["sha256"] == lookup[(row["id"], method, 817)]["outputs"][output]["sha256"], "SD-independent head differs across SD seeds")

    def aggregate(metric_key):
        source_rows = []
        for source in sorted({r["source_id"] for r in rows}):
            for method in (*references, *heads):
                chosen = [r for r in records if r["source_id"] == source and r["method"] == method and metric_key in r]
                if not chosen:
                    continue
                count = 3 if method in ("input", "telea") else 6
                require(len(chosen) == count, "Incomplete source aggregate")
                result = {"source_id": source, "method": method, "observations": count}
                for name in metrics_names:
                    values = [r[metric_key][name] for r in chosen if r[metric_key][name] is not None]
                    result[name] = math.fsum(values)/len(values) if values else None
                source_rows.append(result)
        means = {}
        for method in (*references, *heads):
            chosen = [r for r in source_rows if r["method"] == method]
            if chosen:
                require(len(chosen) == 12, "Missing photo source in aggregate")
                means[method] = {"n_sources": 12}
                for name in metrics_names:
                    values = [r[name] for r in chosen if r[name] is not None]
                    means[method][name] = math.fsum(values)/len(values) if values else None
        return source_rows, means
    source_rows, means = aggregate("primary_metrics")
    raw_rows, raw_means = aggregate("raw_metrics")
    summary = read(OUT / "evaluation_summary.json")
    require(summary["status"] == "complete" and summary["missing"] == [], "Incomplete summary")
    require(summary["evaluator_signature"] == frozen["signature"] and summary["protocol_sha256"] == cfg["protocol_sha256"], "Summary freeze binding differs")
    for prefix, count in (("head_predictions", 216), ("diagnostic_predictions", 72), ("references", 144)):
        require(summary["expected_"+prefix] == summary["observed_"+prefix] == count, "Summary observation count differs")
    require(summary["paired_cache_checks"] == 72 and summary["deterministic_identical_seed_checks"] == {"A": 36, "C_zero_sd": 36}, "Summary paired checks differ")
    for name, computed in (("means", means), ("raw_means", raw_means)):
        require(set(summary[name]) == set(computed), "Summary methods differ")
        for method, value in computed.items():
            values_match(summary[name][method], value, name+"/"+method)
    for name, computed in (("source_metrics", source_rows), ("raw_source_metrics", raw_rows)):
        indexed = {(r["source_id"], r["method"]): r for r in summary[name]}
        require(len(indexed) == len(computed), "Source table count differs")
        for row in computed:
            actual = indexed[(row["source_id"], row["method"])]
            keys = (*metrics_names, "observations")
            values_match({k: actual[k] for k in keys}, {k: row[k] for k in keys}, name)
    source_map = {(r["source_id"], r["method"]): r for r in source_rows}
    contrasts = {}
    for candidate, baseline in [("C", v) for v in ("A", "B", "input", "telea", "old_lora")] + [("B", "A"), ("C_zero_sd", "C")]:
        sources = sorted({r["source_id"] for r in rows})
        delta = np.array([source_map[(source, candidate)]["masked_mse"]-source_map[(source, baseline)]["masked_mse"] for source in sources])
        computed = {"n_sources": 12, "mean_masked_mse_delta": float(delta.mean()), "source_wins": int((delta<0).sum()),
                    "reduction_percent": -100*float(delta.mean())/means[baseline]["masked_mse"]}
        name = candidate+"_minus_"+baseline
        actual = summary["contrasts"][name]
        values_match({k: actual[k] for k in computed}, computed, "contrast/"+name)
        draws = delta[np.random.default_rng(20261018).integers(0, 12, size=(10000, 12))].mean(axis=1)
        for a, b in zip(actual["bootstrap95"], np.quantile(draws, [0.025, 0.975])):
            near(a, b, "Source bootstrap quantile", atol=1e-8)
        require(actual["diagnostic_only"] == (candidate == "C_zero_sd") and actual["bootstrap_seed"] == 20261018 and actual["bootstrap_replicates"] == 10000, "Bootstrap/diagnostic declaration differs")
        contrasts[name] = computed
    contribution = {}
    for baseline in ("A", "B"):
        item = contrasts["C_minus_"+baseline]
        contribution[f"C_vs_{baseline}_at_least5pct"] = item["reduction_percent"] >= 5
        contribution[f"C_vs_{baseline}_at_least8_of12_sources"] = item["source_wins"] >= 8
    practical = {f"C_{metric}_no_worse_than_{baseline}": means["C"][metric] <= means[baseline][metric]
                 for baseline in references for metric in ("masked_mse", "full_mse")}
    gate = summary["gate"]
    require(gate["contribution_clauses"] == contribution and gate["practical_clauses"] == practical, "Gate clauses disagree with pixels")
    require(gate["contribution_status"] == ("passed" if all(contribution.values()) else "not_passed")
            and gate["practical_status"] == ("passed" if all(practical.values()) else "not_passed")
            and gate["eligible_for_scale_up"] == (all(contribution.values()) and all(practical.values())), "Gate status differs")
    require(summary["preselected_visual_review"] == p["preselected_visual_review"], "Visual selection changed")
    class Links(HTMLParser):
        def __init__(self):
            super().__init__(); self.links = []
        def handle_starttag(self, tag, attrs):
            self.links += [value for key, value in attrs if key in ("src", "href") and value]
    parser = Links()
    parser.feed((OUT / "index.html").read_text(encoding="utf-8"))
    targets = set()
    for url in parser.links:
        parsed = urlparse(url)
        if parsed.scheme or url.startswith("#"):
            continue
        path = (OUT / unquote(parsed.path)).resolve()
        require(path.exists(), "Missing linked report artifact")
        targets.add(path)
    for name in ("protocol.json", "evaluation_freeze.json", "evaluation_summary.json", "evaluation_records.json"):
        require((OUT/name).resolve() in targets, "Report lacks required evidence link")
    require(not torch.cuda.is_initialized(), "Verifier used CUDA")
    return {"status": "passed", "records": 432, "output_images": 720, "independent_functional_head_checks": 12,
            "independent_head_input_hash_checks": 288, "source_aggregation_and_bootstrap_verified": True,
            "gate": gate, "report_link_count": len(parser.links), "evaluation_summary_sha256": sha(OUT/"evaluation_summary.json"),
            "evaluation_records_sha256": sha(OUT/"evaluation_records.json"), "report_sha256": sha(OUT/"index.html"),
            "limitations": ["Shares standard OpenCV Telea and scikit-image SSIM implementations, but no project metric or model helper.",
                            "Functional head reruns cover all12 preselected medium/seed42 method cases; every saved output is rescored and every head input independently reconstructed."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--cache-fit", action="store_true")
    stage.add_argument("--cache", action="store_true")
    stage.add_argument("--fit", action="store_true")
    stage.add_argument("--training", action="store_true")
    stage.add_argument("--evaluation", action="store_true")
    args = parser.parse_args()
    name = "cache_fit" if args.cache_fit else "cache" if args.cache else "fit" if args.fit else "evaluation" if args.evaluation else "training"
    output = OUT / "validation" / f"{name}.json"
    result = {"status": "failed", "stage": name, "validator_sha256": sha(Path(__file__)), "errors": []}
    exit_code = 0
    try:
        p, result["protocol_audit"] = verify_protocol()
        result["protocol_sha256"] = sha(OUT / "protocol.json")
        if args.cache or args.cache_fit:
            result["cache_audit"] = verify_cache(p, args.cache_fit)
        elif args.evaluation:
            result["evaluation_audit"] = verify_evaluation(p)
        else:
            result["training_audit"] = verify_training(p, args.fit)
        result["status"] = "passed"
    except Exception as error:
        result["errors"].append({"error": repr(error), "traceback": traceback.format_exc()})
        exit_code = 1
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({"output": relative(output), **result}, ensure_ascii=False))
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
