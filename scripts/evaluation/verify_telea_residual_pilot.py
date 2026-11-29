"""Independent CPU audit of the frozen Telea-residual experiment.

No project model, loss, dataset, training or evaluation helper is imported.
All original pixels, residual composition, features, metrics and selected head
forwards are independently reconstructed. CUDA is hidden before Torch import.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import traceback

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/telea_residual_pilot_20261018"
OLD = ROOT / "artifacts/evaluations/pixel_fusion_pilot_20261018"
MODELS = ROOT / "models/checkpoints/telea_residual_pilot_20261018"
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
    import numpy as np
    p = read(OUT / "protocol.json")
    require(sha(OUT / "protocol.json") == (OUT / "protocol.sha256").read_text(encoding="ascii").strip(), "Protocol hash differs")
    previous = read(OLD / "protocol.json")
    require(sha(OLD / "protocol.json") == (OLD / "protocol.sha256").read_text(encoding="ascii").strip(), "Original protocol changed")
    rows = p["samples"]
    require(p["parent_protocol_sha256"] == sha(OLD / "protocol.json"), "Parent protocol binding changed")
    for path, digest in p["reuse"]["frozen_files"].items():
        require(sha(local(path)) == digest, "Reused experiment metadata changed")
    require(p["telea"]["radius"] == 3 and p["head"]["input_channels"] == 14
            and p["head"]["max_residual_uint8"] == 64 and p["head"]["widths"] == [24, 48, 96]
            and p["head"]["normalization"] == "none" and not p["head"]["random_crops"], "Preregistered architecture differs")
    require(p["decision_gates"]["comparisons"] == {
        "telea": {"minimum_masked_mse_reduction": .05, "minimum_source_wins": 8, "total_sources": 12},
        "A": {"minimum_masked_mse_reduction": .05, "minimum_source_wins": 8, "total_sources": 12},
        "B": {"minimum_masked_mse_reduction": 0.0, "strictly_lower": True, "minimum_source_wins": 8, "total_sources": 12}}, "Decision gates changed")
    require(rows == previous["samples"], "New experiment did not retain exactly the frozen source-disjoint data")
    require(len(rows) == len({r["id"] for r in rows}) == 228, "Protocol count/uniqueness differs")
    require(Counter(r["group"] for r in rows) == Counter(train=192, dev=36), "Protocol split sizes differ")
    for group, count in (("train", 64), ("dev", 12)):
        selected = [r for r in rows if r["group"] == group]
        require(len({r["source_id"] for r in selected}) == count, "Source count differs")
        for source in {r["source_id"] for r in selected}:
            require(Counter(r["level"] for r in selected if r["source_id"] == source) == Counter(LEVELS), "Severity selection differs")
    for key in ("source_id", "content_group", "clean_sha256", "clean_decoded_sha256"):
        require(not ({r[key] for r in rows if r["group"] == "train"} & {r[key] for r in rows if r["group"] == "dev"}), f"Train/dev overlap: {key}")
    old_audit = read(OLD / "validation/cache.json")
    require(old_audit["status"] == "passed" and old_audit["protocol_sha256"] == sha(OLD / "protocol.json"), "Original independent data/cache audit absent")
    require(sha(OLD / "cache_audit.json") == old_audit["cache_audit"]["cache_audit_sha256"], "Original cache audit changed")
    checked, decoded_clean = {}, {}
    for row in rows:
        require(row["original_size"] == [512, 512], "Non-native512 input declared")
        pixels = {}
        for role in ("clean", "degraded", "mask"):
            path = local(row[role+"_path"])
            if path not in checked:
                checked[path] = sha(path)
            require(checked[path] == row[role+"_sha256"], "Original input changed")
            pixels[role] = np.asarray(picture(path, "L" if role == "mask" else "RGB"))
        support = pixels["mask"] > 0
        require(pixels["clean"].shape == pixels["degraded"].shape == (512, 512, 3), "Data dimensions differ")
        require(pixels["mask"].shape == (512, 512) and np.isin(pixels["mask"], [0, 255]).all() and support.any(), "Original support invalid")
        require(np.array_equal(pixels["clean"][~support], pixels["degraded"][~support]), "Unmasked pixel differences in data")
        require(int(support.sum()) == row["native_support_pixels"], "Support area changed")
        decoded_clean[row["clean_path"]] = hashlib.sha256(pixels["clean"].tobytes()).hexdigest()
        require(decoded_clean[row["clean_path"]] == row["clean_decoded_sha256"], "Decoded clean pixel hash differs")
    return p, {"status": "passed", "train_pairs": 192, "train_sources": 64, "dev_pairs": 36, "dev_sources": 12,
               "source_files_hashed": len(checked), "decoded_pairs": 228, "sealed_test_files_opened": 0,
               "development_split_is_previously_observed": True}


def mapped_features(row, source, seed=42):
    import numpy as np
    import torch
    from torch.nn import functional as F
    record = read(OLD / "cache" / source / row["id"] / f"seed{seed}" / "record.json")
    raw = np.array(picture(local(record["outputs"]["raw_native"]["path"])), dtype=np.float32)
    rgb = torch.from_numpy(raw / 127.5 - 1).permute(2, 0, 1)
    latent = torch.from_numpy(np.load(local(record["outputs"]["latent"]["path"]), allow_pickle=False).copy())[None]
    latent = F.interpolate(latent, size=(256, 256), mode="bilinear", align_corners=False)
    latent = F.interpolate(latent, size=(512, 512), mode="bilinear", align_corners=False)[0]
    return torch.cat((rgb, latent), dim=0)


def input_tensors(row, arm, normalization, seed=42, zero_sd=False):
    import numpy as np
    import torch
    degraded = np.array(picture(local(row["degraded_path"])), dtype=np.float32)
    clean = np.array(picture(local(row["clean_path"])), dtype=np.float32)
    mask = np.array(picture(local(row["mask_path"]), "L"))
    record = read(OUT / "telea" / row["id"] / "record.json")
    telea = np.array(picture(local(record["outputs"]["writeback"]["path"])), dtype=np.float32)
    require(np.isin(mask, [0, 255]).all() and (mask > 0).any(), "Invalid training support")
    rgb = torch.from_numpy(degraded / 127.5 - 1).permute(2, 0, 1)
    telea_rgb = torch.from_numpy(telea / 127.5 - 1).permute(2, 0, 1)
    target = torch.from_numpy(clean / 255).permute(2, 0, 1)
    support = torch.from_numpy((mask > 0).astype(np.float32))[None]
    if arm == "A" or zero_sd:
        sd = torch.zeros((7, 512, 512), dtype=torch.float32)
    else:
        sd = mapped_features(row, "base" if arm == "B" else "lora", seed)
        sd = (sd - torch.tensor(normalization["mean"], dtype=torch.float32)[:, None, None]) / torch.tensor(normalization["std"], dtype=torch.float32)[:, None, None]
    return torch.cat((rgb, telea_rgb, support, sd), 0), target, support


def independent_head_forward(value, state, return_delta=False):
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
    delta = (64 / 255) * torch.tanh(F.conv2d(z, state["output.weight"], state["output.bias"]))
    result = ((value[:, 3:6] + 1) / 2 + delta).clamp(0, 1)
    return (result, delta) if return_delta else result


def independently_seeded_state():
    import torch
    torch.manual_seed(42)
    specification = [("encoder1", 14, 24), ("encoder2", 24, 48), ("bottleneck", 48, 96),
                     ("decoder2", 144, 48), ("decoder1", 72, 24)]
    state = {}
    for name, input_width, width in specification:
        for number, source_width in ((0, input_width), (2, width)):
            layer = torch.nn.Conv2d(source_width, width, 3, padding=1)
            state[f"{name}.layers.{number}.weight"] = layer.weight.detach()
            state[f"{name}.layers.{number}.bias"] = layer.bias.detach()
    layer = torch.nn.Conv2d(24, 3, 1)
    state["output.weight"], state["output.bias"] = torch.zeros_like(layer.weight), torch.zeros_like(layer.bias)
    return state


def verify_prepared(p):
    import cv2
    import numpy as np
    import torch
    torch.set_num_threads(4)
    old_audit = read(OLD / "cache_audit.json")
    old_config = read(OLD / "cache_config.json")
    telea_config = read(OUT / "telea_config.json")
    require(signature(telea_config["config"]) == telea_config["signature"]
            and telea_config["config"]["protocol_sha256"] == sha(OUT / "protocol.json")
            and telea_config["config"]["radius"] == 3
            and telea_config["config"]["script_sha256"] == sha(ROOT / "scripts/evaluation/prepare_telea_residual_pilot.py"), "Telea generation freeze changed")
    require(old_audit["status"] == "passed" and old_audit["records"] == 528, "Existing SD audit failed")
    require(signature(old_config["config"]) == old_config["signature"], "Old cache configuration changed")
    for path, digest in old_config["config"]["code_sha256"].items():
        require(sha(local(path)) == digest, "Frozen original SD capture code changed")
    telea_index, sd_index, paired = {}, {}, 0
    for row in p["samples"]:
        degraded = np.asarray(picture(local(row["degraded_path"])))
        mask = np.asarray(picture(local(row["mask_path"]), "L"))
        path = OUT / "telea" / row["id"] / "record.json"
        record = read(path)
        require(record["config_signature"] == telea_config["signature"] and record["radius"] == 3
                and record["clean_target_used_for_inpainting"] is False, "Telea generation contract differs")
        require(all(record[key] == row[key] for key in ("id", "source_id", "group", "level")), "Telea cache identity differs")
        require(record["data_hashes"] == {role: row[role+"_sha256"] for role in ("clean", "degraded", "mask")}, "Telea input hash binding differs")
        asset = record["outputs"]["writeback"]
        require(sha(local(asset["path"])) == asset["sha256"] and local(asset["path"]).parent == path.parent, "Telea output hash/path differs")
        actual = np.asarray(picture(local(asset["path"])))
        expected = cv2.inpaint(degraded, mask, 3, cv2.INPAINT_TELEA)
        expected[mask == 0] = degraded[mask == 0]
        require(np.array_equal(actual, expected), "Independent Telea recomputation differs")
        telea_index[relative(path)] = sha(path)
        for seed in ((42,) if row["group"] == "train" else (42, 817)):
            pair = []
            for method in ("base", "lora"):
                old_path = OLD / "cache" / method / row["id"] / f"seed{seed}/record.json"
                cached = read(old_path)
                require(all(cached[key] == row[key] for key in ("id", "source_id", "group", "level")) and cached["method"] == method and cached["seed"] == seed, "SD cache identity differs")
                require(cached["data_hashes"] == {role: row[role+"_sha256"] for role in ("clean", "degraded", "mask")}, "Reused SD cache input binding differs")
                require(cached["geometry"] == {"working_size": [256, 256], "fitted_size": [256, 256], "native_size": [512, 512]}, "SD geometry differs")
                for output in cached["outputs"].values():
                    require(sha(local(output["path"])) == output["sha256"], "Frozen SD output changed")
                require(sha(old_path) == old_audit["record_sha256"][relative(old_path)], "SD record changed since original audit")
                sd_index[relative(old_path)] = sha(old_path)
                pair.append(cached)
            for key in ("first_latent_sha256", "mask_sha256", "condition_sha256", "text_sha256", "pooled_sha256", "timesteps"):
                require(pair[0]["stats"][key] == pair[1]["stats"][key], "Reused SD/LoRA paired inputs differ")
            paired += 1
    audit = read(OUT / "telea_audit.json")
    require(audit["status"] == "passed" and audit["protocol_sha256"] == sha(OUT / "protocol.json") and audit["record_sha256"] == telea_index, "Producer Telea audit differs")
    require(len(sd_index) == 528 and paired == 264 and len(telea_index) == 228, "Incomplete caches")
    require(sha(OUT / "normalization.json") == sha(OLD / "normalization.json"), "Feature normalization was not reused byte-identically")
    norm = read(OUT / "normalization.json")
    train = sorted((row for row in p["samples"] if row["group"] == "train"), key=lambda row: row["id"])
    require(norm["training_pair_ids"] == [row["id"] for row in train] and norm["n_samples"] == 384, "Normalization included wrong samples")
    require(norm["mean"][:3] == [0, 0, 0] and norm["std"][:3] == [1, 1, 1], "RGB normalization differs")
    sums, squares, pixels = torch.zeros(4, dtype=torch.float64), torch.zeros(4, dtype=torch.float64), 0
    index = {}
    for row in train:
        for method in ("base", "lora"):
            path = OLD / "cache" / method / row["id"] / "seed42/record.json"
            index[relative(path)] = sha(path)
            value = mapped_features(row, method)[3:].double()
            sums += value.sum(dim=(1, 2)); squares += value.square().sum(dim=(1, 2))
            pixels += 512*512
    mean = sums/pixels
    std = (squares/pixels-mean.square()).clamp_min(0).sqrt().clamp_min(1e-6)
    for a, b in zip(norm["mean"][3:], mean):
        near(a, b, "Independent training-only latent mean", atol=1e-10, rtol=1e-9)
    for a, b in zip(norm["std"][3:], std):
        near(a, b, "Independent training-only latent std", atol=1e-10, rtol=1e-9)
    require(norm["pixels_per_channel"] == pixels and norm["cache_record_index_signature"] == signature(index), "Normalization source binding differs")
    require(not torch.cuda.is_initialized(), "Verifier initialized CUDA")
    return {"status": "passed", "telea_images_independently_recomputed": 228, "reused_SD_records_verified": 528,
            "paired_SD_input_checks": paired, "normalization_train_only_independently_recomputed": True,
            "telea_audit_sha256": sha(OUT / "telea_audit.json"), "normalization_sha256": sha(OUT / "normalization.json"),
            "cache_audit_sha256": sha(OLD / "cache_audit.json"), "telea_record_sha256": telea_index}


def verify_freeze(p):
    import importlib.metadata
    import torch
    frozen = read(OUT / "training_freeze.json")
    cfg = frozen["config"]
    require(signature(cfg) == frozen["signature"] and cfg["protocol_sha256"] == sha(OUT / "protocol.json"), "Training freeze binding differs")
    require(cfg["fit"] is False and cfg["optimizer_updates"] == 1500, "Formal training budget differs")
    parameters = cfg["parameters"]
    expected_parameters = {"seed": 42, "native_size": [512, 512], "optimizer": "AdamW", "learning_rate": 2e-4,
                           "weight_decay": 1e-4, "logical_batch_size": 4, "physical_batch_size": 1,
                           "gradient_accumulation": 4, "optimizer_updates": 1500, "warmup_updates": 50,
                           "scheduler_total_updates": 1500, "gradient_clip_norm": 1.0, "precision": "float32", "amp": False,
                           "context_loss_weight": 0.0, "pixel_residual": True, "max_residual_uint8": 64,
                           "final_layer_zero_initialized": True, "frozen_SD_and_LoRA": True}
    for key, expected in expected_parameters.items():
        require(parameters[key] == expected, f"Training parameter differs from design: {key}")
    architecture = cfg["model_config"]
    require(architecture["input_channels"] == 14 and architecture["widths"] == [24, 48, 96]
            and architecture["normalization"] == "none" and architecture["dropout"] == 0
            and architecture["pixel_residual"] and architecture["maximum_correction_0_1"] == 64/255
            and architecture["output_initialization"] == "zero_weight_and_bias", "Head architecture differs")
    for path, digest in cfg["code_sha256"].items():
        require(sha(local(path)) == digest, f"Frozen training code changed: {path}")
    for package, version in cfg["versions"].items():
        require(importlib.metadata.version(package) == version, "Training runtime package changed")
    for name, key in (("normalization.json", "normalization_sha256"), ("initial_head.pt", "initial_head_file_sha256")):
        require(sha(OUT / name) == cfg[key], "Frozen head artifact changed")
    require(sha(OUT / "normalization.json") == sha(OLD / "normalization.json"), "Reused normalization changed")
    for key in ("cache_scope_audit", "telea_scope_audit", "normalization_source"):
        require(sha(local(cfg[key]["path"])) == cfg[key]["sha256"], "Training provenance changed")
    selected = sorted((r for r in p["samples"] if r["group"] == "train"), key=lambda r: r["id"])
    require(cfg["sample_ids"] == [r["id"] for r in selected], "Head training samples differ")
    for key, expected in (("cache_records", 384), ("telea_records", 192)):
        require(len(cfg[key]) == expected, "Training cache population differs")
        for path, digest in cfg[key].items():
            require(sha(local(path)) == digest, "Training cache record changed")
            for asset in read(local(path))["outputs"].values():
                require(sha(local(asset["path"])) == asset["sha256"], "Training cache pixels/latents changed")
    initial = torch.load(OUT / "initial_head.pt", map_location="cpu", weights_only=True)
    initial_state = initial["model_state"]
    reference = independently_seeded_state()
    require(set(initial_state) == set(reference) and all(torch.equal(value, reference[name]) for name, value in initial_state.items()),
            "Initial tensors differ from independently constructed zero-output seed42 architecture")
    require(state_sha(initial_state) == cfg["initial_head_sha256"], "Initial state fingerprint differs")
    require(sum(value.numel() for value in initial_state.values()) == cfg["model_parameter_count"], "Parameter count differs")
    expected_schedule, epoch = [], 0
    while len(expected_schedule) < 6000:
        ordered = list(selected)
        random.Random(42+epoch).shuffle(ordered)
        for row in ordered:
            step = len(expected_schedule)+1
            flip = random.Random(f"pixel-fusion-v1|42|{step}|flip").random() < 0.5
            expected_schedule.append({"microstep": step, "epoch": epoch, "sample_id": row["id"], "flip": bool(flip)})
            if len(expected_schedule) == 6000:
                break
        epoch += 1
    require(cfg["schedule"] == expected_schedule, "Independent sample schedule differs")
    return frozen, initial_state, selected


def verify_preflight(p):
    import numpy as np
    import torch
    torch.set_num_threads(4)
    frozen, initial, rows = verify_freeze(p)
    cfg = frozen["config"]
    prepared = read(OUT / "validation/prepared.json")
    require(prepared["status"] == "passed" and prepared["protocol_sha256"] == sha(OUT / "protocol.json"), "Prepared independent audit missing")
    logged = read(OUT / "preflight.json")
    require(logged["status"] == "passed" and logged["device"] == "cpu" and logged["checked_predictions"] == 24,
            "Engineering preflight did not complete")
    for key in ("protocol_sha256", "normalization_sha256", "initial_head_sha256"):
        require(logged[key] == cfg[key], "Preflight configuration binding differs")
    require(logged["training_freeze_signature"] == frozen["signature"] and logged["initial_checkpoint_unchanged"]
            and logged["no_preflight_weights_saved_or_used_for_formal_training"], "Preflight modified formal initialization")
    require(logged["disposable_update_learning_rate"] == 2e-4, "Disposable update LR changed")
    sample_ids = p["preflight_sample_ids"]
    require(logged["sample_ids"] == sample_ids == read(OLD / "protocol.json")["fit_sample_ids"], "Preflight source choice changed")
    selected = [next(row for row in rows if row["id"] == sid) for sid in sample_ids]
    checks = {(item["id"], item["arm"]): item for item in logged["initialized_prediction_checks"]}
    require(len(checks) == len(logged["initialized_prediction_checks"]) == 24, "Incomplete preflight predictions")
    norm = read(OUT / "normalization.json")
    for row in selected:
        degraded = np.array(picture(local(row["degraded_path"])))
        cached = read(OUT / "telea" / row["id"] / "record.json")
        telea = np.array(picture(local(cached["outputs"]["writeback"]["path"])))
        common = None
        for arm in ("A", "B", "C"):
            x, target, mask = input_tensors(row, arm, norm)
            if common is None:
                common = x[:7].clone()
            require(torch.equal(x[:7], common) and (arm != "A" or not bool(x[7:].any())), "A/B/C initial tensors differ")
            with torch.no_grad():
                prediction, delta = independent_head_forward(x[None], initial, return_delta=True)
            require(not bool(delta.any()), "Initial residual is nonzero")
            raw = np.clip(np.rint(prediction[0].permute(1, 2, 0).numpy()*255), 0, 255).astype(np.uint8)
            support = mask[0].numpy().astype(bool)
            composed = degraded.copy()
            composed[support] = raw[support]
            require(np.array_equal(composed, telea) and np.array_equal(composed[~support], degraded[~support]), "Independent initial output is not exact Telea")
            item = checks[(row["id"], arm)]
            require(all(item[key] is True for key in ("initial_uint8_equals_telea", "initial_delta_exact_zero", "outside_exact", "nonzero_probe_outside_exact")), "Preflight preservation checks failed")
            require(item["native_pixels_sha256"] == hashlib.sha256(composed.tobytes()).hexdigest(), "Preflight pixel fingerprint differs")
            loss = ((prediction[0]-target).square()*mask).sum()/(3*mask.sum())
            near(item["initialized_masked_mse"], float(loss), "Independent initialized masked MSE", atol=1e-8, rtol=1e-5)
    gradient_results = {}
    fixed = selected[0]
    for arm in ("A", "C"):
        state = {name: value.detach().clone().requires_grad_(True) for name, value in initial.items()}
        x, target, mask = input_tensors(fixed, arm, norm)
        optimizer = torch.optim.AdamW(list(state.values()), lr=2e-4, weight_decay=1e-4)
        prediction = independent_head_forward(x[None], state)[0]
        loss0 = ((prediction-target).square()*mask).sum()/(3*mask.sum())
        loss0.backward()
        output_gradient = float(state["output.weight"].grad.abs().max())
        first_gradient = float(state["encoder1.layers.0.weight"].grad[:, 7:].abs().max())
        require(output_gradient > 0 and first_gradient == 0, "Independent zero-output gradient contract failed")
        torch.nn.utils.clip_grad_norm_(list(state.values()), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        prediction, delta = independent_head_forward(x[None], state, return_delta=True)
        loss1 = ((prediction[0]-target).square()*mask).sum()/(3*mask.sum())
        loss1.backward()
        next_gradient = float(state["encoder1.layers.0.weight"].grad[:, 7:].abs().max())
        require(math.isfinite(next_gradient) and ((arm == "A" and next_gradient == 0) or (arm == "C" and next_gradient > 0)), "Independent post-update SD gradient failed")
        maximum = float(delta.detach().abs().max())
        require(maximum <= 64/255+1e-7 and bool(torch.isfinite(prediction).all()), "Residual is nonfinite/unbounded")
        computed = dict(initial_output_weight_gradient_max=output_gradient,
                        initial_sd_input_weight_gradient_max=first_gradient,
                        after_nonzero_update_sd_input_weight_gradient_max=next_gradient,
                        initial_masked_mse=float(loss0.detach()), after_update_masked_mse=float(loss1.detach()),
                        max_absolute_delta_0_1=maximum)
        actual = logged["gradient_checks"][arm]
        require(actual["sample_id"] == fixed["id"] and actual["weights_changed"], "Disposable gradient case differs")
        for key, value in computed.items():
            near(actual[key], value, "Independent preflight gradient/measurement "+key, atol=1e-8, rtol=0.003)
        gradient_results[arm] = computed
        del state, x, target, mask, prediction, delta, optimizer, loss0, loss1
    require(sha(OUT / "initial_head.pt") == cfg["initial_head_file_sha256"], "Independent disposable check modified initial file")
    require(not torch.cuda.is_initialized(), "Independent validator initialized CUDA")
    return {"status": "passed", "zero_initialization_predictions_independently_recomputed": 24,
            "initial_tensors_independently_reproduced": True, "gradient_checks": gradient_results,
            "training_freeze_signature": frozen["signature"], "preflight_sha256": sha(OUT / "preflight.json"),
            "limitation": "Engineering learnability and initialization only; disposable updates do not establish quality or generalization."}


def verify_training(p):
    import torch
    torch.set_num_threads(4)
    frozen, initial, selected = verify_freeze(p)
    cfg = frozen["config"]
    audited = read(OUT / "validation/preflight.json")
    require(audited["status"] == "passed" and audited["protocol_sha256"] == cfg["protocol_sha256"]
            and audited["preflight_audit"]["preflight_sha256"] == sha(OUT / "preflight.json"), "Independent preflight missing or changed")
    expected_schedule = cfg["schedule"]
    norm = read(OUT / "normalization.json")
    by_id = {row["id"]: row for row in selected}
    all_traces, summaries, image_hashes = {}, {}, {}
    for arm in ("A", "B", "C"):
        summary = read(OUT / arm / "training_summary.json")
        require(summary["status"] == "complete" and summary["optimizer_steps"] == 1500 and summary["microsteps_completed"] == 6000
                and summary["skipped_updates"] == 0 and summary["all_finite"] and not summary["fit"], "Incomplete or invalid formal training")
        require(summary["training_freeze_signature"] == frozen["signature"] and summary["initial_head_sha256"] == cfg["initial_head_sha256"]
                and summary["normalization_sha256"] == cfg["normalization_sha256"] and summary["preflight_sha256"] == sha(OUT / "preflight.json"), "Training summary binding differs")
        checkpoint = MODELS / arm / "final/head.pt"
        require(sha(checkpoint) == summary["final_head_sha256"] and sha(OUT / arm / "microsteps.jsonl") == summary["trace_sha256"], "Trained head/trace changed")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = saved["model_state"]
        require(set(state) == set(initial) and all(torch.isfinite(value).all() for value in state.values()), "Invalid final head tensors")
        require(saved["arm"] == arm and saved["training_freeze_signature"] == frozen["signature"] and saved["optimizer_steps"] == 1500, "Final checkpoint configuration differs")
        require(state_sha(state) == summary["final_head_state_sha256"] != cfg["initial_head_sha256"], "Head unchanged or fingerprint differs")
        trace = [json.loads(line) for line in (OUT / arm / "microsteps.jsonl").read_text(encoding="utf-8").splitlines()]
        require(len(trace) == 6000, "Trace length differs")
        largest_gradient = 0.0
        for step, record, item in zip(range(1, 6001), trace, expected_schedule):
            common = record["common"]
            require(all(common[k] == v for k, v in item.items()) and record["common_sha256"] == signature(common), "Trace order/flip differs")
            cache_key = (item["sample_id"], item["flip"], arm)
            if cache_key not in image_hashes:
                x, target, mask = input_tensors(by_id[item["sample_id"]], arm, norm)
                if item["flip"]:
                    x, target, mask = (torch.flip(value, (-1,)) for value in (x, target, mask))
                image_hashes[cache_key] = {"degraded_sha256": tensor_sha(x[:3]), "telea_sha256": tensor_sha(x[3:6]),
                                           "target_sha256": tensor_sha(target), "mask_sha256": tensor_sha(mask),
                                           "sd_feature_sha256": tensor_sha(x[7:]),
                                           "initial_loss": float((((x[3:6]+1)/2-target).square()*mask).sum()/(3*mask.sum()))}
            for key in ("degraded_sha256", "telea_sha256", "target_sha256", "mask_sha256"):
                require(common[key] == image_hashes[cache_key][key], "Independent training tensor differs")
            require(record["sd_feature_sha256"] == image_hashes[cache_key]["sd_feature_sha256"], "Independent SD tensor differs")
            require(math.isfinite(record["loss"]) and 0 <= record["loss"] <= 1, "Invalid bounded RGB MSE")
            gradient = record["max_sd_input_weight_gradient"]
            require(math.isfinite(gradient) and gradient >= 0 and (arm != "A" or gradient == 0), "Invalid SD data gradient")
            if step <= 8:
                require(gradient == 0, "Zero final layer plus zero first LR must block first two updates' encoder gradients")
                near(record["loss"], image_hashes[cache_key]["initial_loss"], "Zero-initialized first eight microstep Telea MSE", atol=1e-8, rtol=1e-5)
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
        near(summary["mean_loss"], math.fsum(record["loss"] for record in trace)/6000, "Mean trace loss")
        near(summary["largest_sd_input_weight_gradient"], largest_gradient, "Largest feature-channel gradient", atol=1e-12)
        require(summary["sd_input_gradient_nonzero"] == (largest_gradient > 0) and (arm == "A" or largest_gradient > 0), "SD feature gradient witness absent")
        all_traces[arm], summaries[arm] = trace, summary
    for index in range(6000):
        require(all(all_traces[arm][index]["common"] == all_traces["A"][index]["common"] for arm in ("B", "C")), "Formal paired inputs differ")
    pair_audit = read(OUT / "training_pair_audit.json")
    require(pair_audit["status"] == "passed" and pair_audit["training_freeze_signature"] == frozen["signature"]
            and pair_audit["matched_microsteps"] == 6000 and pair_audit["preflight_sha256"] == sha(OUT / "preflight.json"), "Paired producer audit differs")
    for arm in ("A", "B", "C"):
        require(pair_audit["trace_sha256"][arm] == summaries[arm]["trace_sha256"]
                and pair_audit["final_checkpoints"][arm] == summaries[arm]["final_head_sha256"]
                and pair_audit["summary_sha256"][arm] == sha(OUT / arm / "training_summary.json"), "Paired audit artifact binding differs")
    require(not torch.cuda.is_initialized(), "Verifier initialized CUDA")
    return {"status": "passed", "arms": ["A", "B", "C"], "microsteps_per_arm": 6000,
            "independently_reconstructed_training_inputs": len(image_hashes), "initial_tensors_independently_reproduced": True,
            "training_freeze_signature": frozen["signature"], "training_pair_audit_sha256": sha(OUT / "training_pair_audit.json"),
            "limitation": "Does not replay all optimizer updates; verifies all immutable input/order/gradient/LR records and trained tensor hashes."}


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
    heads, references, seeds = ("A", "B", "C", "C_zero_sd"), ("telea",), (42, 817)
    metrics_names = ("full_mse", "masked_mse", "full_psnr_db", "masked_psnr_db", "full_ssim", "outside_change_mae")
    frozen = read(OUT / "evaluation_freeze.json")
    cfg = frozen["config"]
    require(signature(cfg) == frozen["signature"] and cfg["protocol_sha256"] == sha(OUT / "protocol.json"), "Evaluator freeze differs")
    for path, digest in cfg["files"].items():
        require(sha(local(path)) == digest, "Frozen evaluator code/input changed")
    for package, version in cfg["versions"].items():
        require(importlib.metadata.version(package) == version, "Evaluation package version changed")
    require(cfg["methods"] == ["A", "B", "C"] and cfg["diagnostics"] == ["C_zero_sd"] and cfg["seeds"] == [42, 817], "Evaluation arms differ")
    for stage in ("prepared", "preflight", "training"):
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
        require(config["normalization_sha256"] == sha(OUT / "normalization.json") and config["cache_audit_sha256"] == sha(OLD / "cache_audit.json"), "Inference features changed")
        audit = config["training_audit"]
        require(local(audit["path"]) == OUT / "training_pair_audit.json", "Inference must bind the actual paired training audit")
        require(sha(local(audit["path"])) == audit["sha256"] and audit["preflight_sha256"] == sha(OUT / "preflight.json"), "Inference training audit binding changed")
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
        telea_path = OUT / "telea" / row["id"] / "record.json"
        telea_record = read(telea_path)
        telea_asset = telea_record["outputs"]["writeback"]
        require(sha(local(telea_asset["path"])) == telea_asset["sha256"], "Telea reference changed after preparation")
        telea_pixels = np.array(picture(local(telea_asset["path"])))
        for method in (*references, *heads):
            for seed in ((None,) if method == "telea" else seeds):
                directory = OUT / "predictions" / row["id"] / (method if seed is None else f"{method}__seed{seed}")
                record = read(directory / "record.json")
                require(tuple(record[k] for k in ("id", "source_id", "level", "method", "seed"))
                        == (row["id"], row["source_id"], row["level"], method, seed), "Output record identity differs")
                expected_signature = signature({"evaluation": frozen["signature"], "row": row, "method": method, "seed": seed,
                                                "telea_record_sha256": sha(OUT / "telea" / row["id"] / "record.json")}) if method in references else signature(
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
                    require(record["stats"]["telea_record_sha256"] == sha(telea_path), "Head Telea provenance differs")
                    require(math.isfinite(record["stats"]["max_absolute_delta_0_1"])
                            and 0 <= record["stats"]["max_absolute_delta_0_1"] <= 64/255+1e-7, "Recorded residual bound differs")
                    require(np.max(np.abs(np.asarray(images["raw_native"]).astype(np.int16)-telea_pixels.astype(np.int16))) <= 64, "Saved native head output exceeds 64-level correction bound")
                    for source in ("base", "lora"):
                        cached = read(OLD / "cache" / source / row["id"] / f"seed{seed}/record.json")
                        require(record["stats"][source+"_cache_signature"] == cached["cache_signature"], "Head cache provenance differs")
                    if row["id"] in visual_ids and seed == 42:
                        with torch.no_grad():
                            prediction, delta = independent_head_forward(x[None], states[arm], return_delta=True)
                        rounded = np.clip(np.rint(prediction[0].permute(1, 2, 0).numpy()*255), 0, 255).astype(np.uint8)
                        require(np.array_equal(rounded, np.asarray(images["raw_native"])), "Independent functional CPU head differs on a preregistered visual sample")
                        near(record["stats"]["max_absolute_delta_0_1"], float(delta.abs().max()), "Independent head residual bound", atol=1e-8, rtol=1e-6)
                        forward_checks += 1
                elif method == "telea":
                    expected = cv2.inpaint(np.asarray(degraded), np.asarray(mask), 3, cv2.INPAINT_TELEA)
                    require(np.array_equal(expected, np.asarray(images["writeback"])) and np.array_equal(expected, telea_pixels), "Telea reference differs")
                records.append(record)
    require(len(records) == 324 and checked_images == 612 and forward_checks == 12, "Incomplete output or forward verification")
    key = lambda r: (r["id"], r["method"], r["seed"])
    lookup = {key(r): r for r in records}
    exported = read(OUT / "evaluation_records.json")
    require(len(exported) == len(lookup) == 324 and {key(r): r for r in exported} == lookup, "Exported evaluation table differs")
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
                count = 3 if method == "telea" else 6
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
    for prefix, count in (("head_predictions", 216), ("diagnostic_predictions", 72), ("references", 36)):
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
    for candidate, baseline in [("C", v) for v in ("A", "B", "telea")] + [("B", "A"), ("C_zero_sd", "C")]:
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
        if baseline == "A":
            contribution["C_vs_A_at_least5pct"] = item["reduction_percent"] >= 5
        else:
            contribution["C_vs_B_lower_masked_mse"] = item["mean_masked_mse_delta"] < 0
        contribution[f"C_vs_{baseline}_at_least8_of12_sources"] = item["source_wins"] >= 8
    telea_contrast = contrasts["C_minus_telea"]
    practical = {"C_vs_telea_at_least5pct": telea_contrast["reduction_percent"] >= 5,
                 "C_vs_telea_at_least8_of12_sources": telea_contrast["source_wins"] >= 8}
    practical.update({f"C_full_mse_no_worse_than_{baseline}": means["C"]["full_mse"] <= means[baseline]["full_mse"]
                      for baseline in ("telea", "A", "B")})
    practical["all_methods_outside_unchanged"] = all(r["primary_metrics"]["outside_change_mae"] in (None, 0.0) for r in records)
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
    return {"status": "passed", "records": 324, "output_images": 612, "independent_functional_head_checks": 12,
            "independent_head_input_hash_checks": 288, "source_aggregation_and_bootstrap_verified": True,
            "gate": gate, "report_link_count": len(parser.links), "evaluation_summary_sha256": sha(OUT/"evaluation_summary.json"),
            "evaluation_records_sha256": sha(OUT/"evaluation_records.json"), "report_sha256": sha(OUT/"index.html"),
            "limitations": ["Shares standard OpenCV Telea and scikit-image SSIM implementations, but no project metric or model helper.",
                            "Functional head reruns cover all12 preselected medium/seed42 method cases; every saved output is rescored and every head input independently reconstructed."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepared", "preflight", "training", "evaluation"):
        stage.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    name = next(name for name in ("prepared", "preflight", "training", "evaluation") if getattr(args, name))
    output = OUT / "validation" / f"{name}.json"
    result = {"status": "failed", "stage": name, "validator_sha256": sha(Path(__file__)), "errors": []}
    exit_code = 0
    try:
        p, result["protocol_audit"] = verify_protocol()
        result["protocol_sha256"] = sha(OUT / "protocol.json")
        result[name+"_audit"] = globals()["verify_"+name](p)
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
