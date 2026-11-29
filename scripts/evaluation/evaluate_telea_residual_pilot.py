"""Frozen CPU evaluation of Telea and three matched native-resolution residual heads.

The SDXL/LoRA caches are produced separately. This script never runs diffusion.
A/B/C are separately trained; C_zero_sd is an inference-only dependency diagnostic.
The development photos have already been observed and are not an independent test.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import html
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
OUT = ROOT / "artifacts/evaluations/telea_residual_pilot_20261018"
MODELS = ROOT / "models/checkpoints/telea_residual_pilot_20261018"
SD_OUT = ROOT / "artifacts/evaluations/pixel_fusion_pilot_20261018"
CACHE = SD_OUT / "cache"
ARMS = ("A", "B", "C")
DIAGNOSTICS = ("C_zero_sd",)
REFERENCES = ("telea",)
SEEDS = (42, 817)
METRICS = ("full_mse", "masked_mse", "full_psnr_db", "masked_psnr_db", "full_ssim", "outside_change_mae")
LABELS = {"telea": "Telea · 原尺寸半径3",
          "A": "A · Telea＋修正模块", "B": "B · 额外加入基础 SD 信息", "C": "C · 额外加入 SD＋LoRA 信息",
          "C_zero_sd": "C · 推理时关闭 SD 信息（诊断）"}
LIMITS = [
    "这是已观察的v3开发集：36对、12个照片来源；不是独立测试，也不代表真实破损照片。",
    "使用已知的合成破损掩码，三个头各只有一个训练种子；两个SD推理种子不是两个独立训练实验。",
    "旧SDXL和LoRA被冻结，仅训练原生512分辨率的Telea残差修正头；本轮没有联合微调LoRA。",
    "A从训练开始将七个SD槽置零，其两个推理种子的输出应完全相同，不增加独立样本量。",
    "原始生成RGB与最终潜变量联合输入；本轮不区分二者各自贡献，也不证明潜变量优于RGB。",
    "C_zero_sd仅在同一C权重推理时清零SD条件，会改变输入分布，不能替代独立训练的A对照。",
    "头最后一层零初始化，初始结果等于Telea；修正上限为每通道64/255，再裁剪到[0,1]。初始化不保证训练后无退步。",
    "掩码外不变由写回保证，不能解释为网络学到了正常区域保护能力。",
    "固定192训练对、64来源、1500次更新；最终权重预先固定，不按开发集挑选checkpoint。",
    "候选C须同时达到Telea、无SD修正头A及基础SD修正头B的预设门槛；诊断C_zero_sd不参与晋级决定。",
]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Nonfinite JSON: {x}")))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def local(value):
    path = (ROOT / value).resolve()
    path.relative_to(ROOT.resolve())
    return path


def relative(path):
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def picture(path, mode="RGB"):
    from PIL import Image
    with Image.open(path) as image:
        return image.convert(mode)


def protocol():
    path = OUT / "protocol.json"
    if sha(path) != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol hash mismatch")
    value = read(path)
    rows = value["samples"]
    train = [r for r in rows if r["group"] == "train"]
    dev = [r for r in rows if r["group"] == "dev"]
    if len(rows) != 228 or len(train) != 192 or len(dev) != 36 or len({r["id"] for r in rows}) != 228:
        raise ValueError("Expected unique192 train and36 development samples")
    if len({r["source_id"] for r in train}) != 64 or len({r["source_id"] for r in dev}) != 12:
        raise ValueError("Expected64 training and12 development photo sources")
    if {r["source_id"] for r in train} & {r["source_id"] for r in dev}:
        raise ValueError("Photo source leakage")
    for source in {r["source_id"] for r in rows}:
        members = [r for r in rows if r["source_id"] == source]
        if len(members) != 3 or {r["level"] for r in members} != {"light", "medium", "heavy"}:
            raise ValueError("Every photo source must have exactly three damage levels")
    if any(r["original_size"] != [512, 512] for r in rows):
        raise ValueError("This pilot fixes native512 geometry")
    previous = read(SD_OUT / "protocol.json")
    old_dev = {r["id"]: r for r in previous["samples"] if r["group"] == "dev"}
    if set(old_dev) != {r["id"] for r in dev}:
        raise ValueError("Development samples differ from the fixed old36 pairs")
    for row in dev:
        if any(row[key + "_sha256"] != old_dev[row["id"]][key + "_sha256"] for key in ("clean", "degraded", "mask")):
            raise ValueError("Development input pixels differ from the old benchmark")
    evaluation = value["evaluation"]
    expected = dict(methods=list(ARMS), diagnostic_methods=list(DIAGNOSTICS), references=list(REFERENCES),
                    seeds=list(SEEDS), telea_radius=3, expected_primary_head_outputs=216,
                    expected_diagnostic_head_outputs=72, expected_reference_outputs=36)
    if any(evaluation[key] != item for key, item in expected.items()):
        raise ValueError("Evaluation methods, seed counts, or references differ from this evaluator")
    gates = value["decision_gates"]
    comparisons_expected = {
        "telea": dict(minimum_masked_mse_reduction=.05, minimum_source_wins=8, total_sources=12),
        "A": dict(minimum_masked_mse_reduction=.05, minimum_source_wins=8, total_sources=12),
        "B": dict(minimum_masked_mse_reduction=0.0, strictly_lower=True, minimum_source_wins=8, total_sources=12),
    }
    if (gates["candidate"] != "C" or gates["comparisons"] != comparisons_expected
            or gates["full_mse_comparators"] != ["telea", "A", "B"] or gates["full_mse_rule"] != "no_worse"
            or gates["outside_change_mae"] != 0.0 or gates["bootstrap"]["replicates"] != 10000
            or gates["bootstrap"]["seed"] != 20261018):
        raise ValueError("Screening thresholds differ from the frozen protocol")
    return value, train, dev


def check_sample(row):
    for role in ("clean", "degraded", "mask"):
        if sha(local(row[role + "_path"])) != row[role + "_sha256"]:
            raise ValueError(f"Changed {role} for {row['id']}")


def freeze_evaluation():
    protocol()
    files = [Path(__file__), ROOT / "src/photo_revival/telea_residual_pilot.py",
             ROOT / "src/photo_revival/restoration_inputs.py", OUT / "protocol.json",
             SD_OUT / "protocol.json", SD_OUT / "cache_audit.json", SD_OUT / "cache_config.json",
             OUT / "telea_audit.json", OUT / "telea_config.json"]
    versions = {}
    for name in ("torch", "numpy", "Pillow", "scikit-image", "opencv-python", "opencv-python-headless"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    config = dict(protocol_sha256=sha(OUT / "protocol.json"), files={relative(p): sha(p) for p in files},
                  versions=versions, methods=list(ARMS), diagnostics=list(DIAGNOSTICS), seeds=list(SEEDS),
                  device="cpu", telea_radius=3, final_checkpoint_only=True,
                  aggregation="mean over3 damage levels and2 inference seeds within each source, then equal-source mean",
                  bootstrap_seed=20261018, bootstrap_replicates=10000,
                  contribution_gate=dict(C_vs_A_min_masked_mse_reduction_percent=5.0,
                                         C_vs_B_masked_mse="strictly_lower", min_source_wins_each=8),
                  practical_gate=dict(C_vs_telea_min_masked_mse_reduction_percent=5.0, min_source_wins=8,
                                      full_mse_no_worse_than=["telea", "A", "B"]))
    wrapped = dict(created_at=stamp(), config=config, signature=signature(config))
    destination = OUT / "evaluation_freeze.json"
    if destination.exists():
        if read(destination)["signature"] != wrapped["signature"]:
            raise ValueError("Evaluation already frozen with a different configuration")
        return read(destination)
    write(destination, wrapped)
    return wrapped


def verify_freeze():
    frozen = read(OUT / "evaluation_freeze.json")
    if signature(frozen["config"]) != frozen["signature"]:
        raise ValueError("Invalid evaluator freeze signature")
    for path, digest in frozen["config"]["files"].items():
        if sha(local(path)) != digest:
            raise ValueError(f"Frozen evaluator dependency changed: {path}")
    for name, version in frozen["config"]["versions"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f"Evaluation package version changed: {name}")
    protocol()
    return frozen


def cache_audit():
    path = SD_OUT / "cache_audit.json"
    value = read(path)
    if value.get("status") != "passed" or value.get("protocol_sha256") != sha(SD_OUT / "protocol.json"):
        raise ValueError("Reused complete SD cache audit must pass under its original protocol")
    manifest = value.get("record_sha256")
    if not isinstance(manifest, dict) or len(manifest) != 528 or value.get("scope") != "all":
        raise ValueError("Cache audit must freeze all528 cache records")
    frozen = read(SD_OUT / "cache_config.json")
    if (value["cache_config_sha256"] != sha(SD_OUT / "cache_config.json")
            or signature(frozen["config"]) != frozen["signature"]
            or frozen["config"]["protocol_sha256"] != sha(SD_OUT / "protocol.json")):
        raise ValueError("Cache configuration freeze is invalid or changed")
    return value


def verify_cache(row, method, seed, audit):
    import numpy as np
    from photo_revival import restoration_inputs as inputs
    path = CACHE / method / row["id"] / f"seed{seed}" / "record.json"
    if audit["record_sha256"].get(relative(path)) != sha(path):
        raise ValueError(f"Cache record absent from audited manifest or changed: {path}")
    record = read(path)
    identity = (row["id"], row["source_id"], row["group"], row["level"], method, seed)
    if tuple(record.get(key) for key in ("id", "source_id", "group", "level", "method", "seed")) != identity:
        raise ValueError("Cache identity mismatch")
    if record["data_hashes"] != {key: row[key + "_sha256"] for key in ("clean", "degraded", "mask")}:
        raise ValueError("Cache input hashes differ from the frozen sample")
    frozen = read(SD_OUT / "cache_config.json")
    expected = signature(dict(config_signature=frozen["signature"], method=method, row=row, seed=seed))
    if record.get("cache_signature") != expected or record.get("config_signature") != frozen["signature"]:
        raise ValueError("Cache inference signature does not match the frozen row/method/seed")
    for name in ("latent", "raw_native", "raw_working", "legacy_final"):
        output = record["outputs"][name]
        if sha(local(output["path"])) != output["sha256"]:
            raise ValueError(f"Changed SD cache output {row['id']}:{method}:{name}")
    geometry = record["geometry"]
    if geometry["native_size"] != row["original_size"]:
        raise ValueError("Cache native geometry differs")
    w, h = geometry["working_size"]
    latent = np.load(local(record["outputs"]["latent"]["path"]), allow_pickle=False)
    if latent.dtype != np.float32 or latent.shape != (4, h // 8, w // 8) or not np.isfinite(latent).all():
        raise ValueError("Invalid final scaled latent")
    if list(latent.shape) != record["outputs"]["latent"]["shape"]:
        raise ValueError("Recorded latent shape differs")
    if any(picture(local(record["outputs"][key]["path"])).size != tuple(row["original_size"]) for key in ("raw_native", "legacy_final")):
        raise ValueError("Native cache image geometry differs")
    if record["stats"]["actual_steps"] != 4 or len(record["stats"]["timesteps"]) != 4:
        raise ValueError("Cache must use four actual diffusion steps")
    runtime = record["stats"]["adapter_runtime"]
    if method == "base":
        if runtime != {"base_without_adapter": True} or record["stats"]["audited_adapter_forwards"] != 0:
            raise ValueError("BaseSD cache unexpectedly contains an adapter")
    elif (runtime.get("active_adapter") != "default" or runtime.get("scale") != 1.0
          or runtime.get("active_projections", 0) <= 0 or runtime.get("exact_saved_tensors_matched", 0) <= 0
          or record["stats"]["audited_adapter_forwards"] <= 0 or record["stats"]["largest_adapter_contribution"] <= 0):
        raise ValueError("Old LoRA cache lacks active exact-weight adapter evidence")
    degraded, support = picture(local(row["degraded_path"])), picture(local(row["mask_path"]), "L")
    work, fitted = inputs.prepare_working_image(degraded, 256)
    if list(work.size) != geometry["working_size"] or list(fitted) != geometry["fitted_size"]:
        raise ValueError("Cached working geometry differs from the legacy pipeline")
    work_mask = inputs.mask_to_working(support, fitted, work.size)
    raw = picture(local(record["outputs"]["raw_working"]["path"]))
    if raw.size != work.size:
        raise ValueError("Working raw image dimensions differ")
    native = inputs.to_original(raw, fitted, degraded.size)
    legacy = inputs.composite_writeback(inputs.to_original(inputs.composite_writeback(raw, work, work_mask),
                                                          fitted, degraded.size), degraded, support)
    for name, expected in (("raw_native", native), ("legacy_final", legacy)):
        if not np.array_equal(np.asarray(expected), np.asarray(picture(local(record["outputs"][name]["path"])))):
            raise ValueError(f"Cached {name} differs from the actual pipeline geometry/composition")
    return record


def verify_pair(base, lora):
    if base["geometry"] != lora["geometry"]:
        raise ValueError("BaseSD/LoRA cache geometry mismatch")
    for key in ("first_latent_sha256", "mask_sha256", "condition_sha256", "text_sha256", "pooled_sha256", "timesteps", "actual_steps"):
        if base["stats"][key] != lora["stats"][key]:
            raise ValueError(f"BaseSD/LoRA cache conditions differ: {key}")
    if base["outputs"]["latent"]["sha256"] == lora["outputs"]["latent"]["sha256"]:
        raise ValueError("BaseSD/LoRA have identical final latent: missing adapter contribution suspected")


def training_audit():
    audit_path = OUT / "training_pair_audit.json"
    value = read(audit_path)
    if (value.get("status") != "passed" or value.get("matched_microsteps") != 6000
            or not value.get("same_initial_head") or not value.get("same_order_and_flips")
            or not value.get("same_normalization") or not value.get("zero_skipped_updates")):
        raise ValueError("Matched A/B/C formal training audit must pass before development inference")
    frozen = read(OUT / "training_freeze.json")
    if (signature(frozen["config"]) != frozen["signature"] or frozen["config"]["protocol_sha256"] != sha(OUT / "protocol.json")
            or value["training_freeze_signature"] != frozen["signature"]):
        raise ValueError("Invalid training freeze or a different protocol")
    for path, digest in frozen["config"]["code_sha256"].items():
        if sha(local(path)) != digest:
            raise ValueError("Frozen training implementation changed")
    normalization_sha256 = sha(OUT / "normalization.json")
    if normalization_sha256 != frozen["config"]["normalization_sha256"]:
        raise ValueError("Training feature normalization changed")
    preflight = read(OUT / "preflight.json")
    if (preflight["status"] != "passed" or preflight["training_freeze_signature"] != frozen["signature"]
            or value["preflight_sha256"] != sha(OUT / "preflight.json")):
        raise ValueError("Preregistered CPU engineering preflight did not pass or changed")
    checked, initial = {}, set()
    for arm in ARMS:
        summary_path = OUT / arm / "training_summary.json"
        summary = read(summary_path)
        checkpoint = MODELS / arm / "final/head.pt"
        if (summary.get("status") != "complete" or summary.get("arm") != arm
                or summary.get("optimizer_steps") != 1500 or summary.get("microsteps_completed") != 6000
                or summary.get("training_freeze_signature") != frozen["signature"]
                or summary.get("normalization_sha256") != normalization_sha256
                or summary.get("fit") or summary.get("skipped_updates") or not summary.get("all_finite")):
            raise ValueError(f"Invalid formal training summary: {arm}")
        if (summary["final_head_sha256"] != sha(checkpoint) or value["final_checkpoints"][arm] != sha(checkpoint)
                or value["summary_sha256"][arm] != sha(summary_path)
                or summary["trace_sha256"] != sha(OUT / arm / "microsteps.jsonl")
                or value["trace_sha256"][arm] != summary["trace_sha256"]):
            raise ValueError(f"Final head, training summary, or matched trace changed: {arm}")
        if (summary["initial_head_sha256"] != frozen["config"]["initial_head_sha256"]
                or summary["final_head_state_sha256"] == summary["initial_head_sha256"]
                or (arm != "A" and not summary["sd_input_gradient_nonzero"])):
            raise ValueError("Head weights or SD inputs failed their engineering audit")
        initial.add(summary["initial_head_sha256"])
        checked[arm] = dict(summary_path=relative(summary_path), summary_sha256=sha(summary_path),
                            checkpoint_path=relative(checkpoint), checkpoint_sha256=sha(checkpoint))
    if len(initial) != 1:
        raise ValueError("A/B/C did not share exactly the same initial weights")
    return dict(path=relative(audit_path), sha256=sha(audit_path), training_freeze_signature=frozen["signature"],
                normalization_sha256=normalization_sha256, preflight_sha256=sha(OUT / "preflight.json"), verified=checked)


def metrics(clean, result, degraded, mask):
    import numpy as np
    from skimage.metrics import structural_similarity
    c, r, d = [np.asarray(image, dtype=np.float64) for image in (clean, result, degraded)]
    m = np.asarray(mask) > 0
    if c.shape != r.shape or c.shape != d.shape or c.shape[:2] != m.shape or not m.any():
        raise ValueError("Unaligned evaluation images or empty mask")
    error = (r - c) ** 2
    full, damaged = float(error.mean()), float(error[m].mean())
    psnr = lambda mse: None if mse == 0 else 10 * math.log10(255**2 / mse)
    return dict(full_mse=full, masked_mse=damaged, full_psnr_db=psnr(full), masked_psnr_db=psnr(damaged),
                full_ssim=float(structural_similarity(c, r, data_range=255, channel_axis=2)),
                outside_change_mae=float(abs(r - d)[~m].mean()) if (~m).any() else None,
                damaged_pixels=int(m.sum()), outside_pixels=int((~m).sum()))


def folder(row, method, seed):
    return OUT / "predictions" / row["id"] / (method if seed is None else f"{method}__seed{seed}")


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, "PNG")
    return dict(path=relative(path), sha256=sha(path), size=list(image.size))


def check_record(path, expected_signature=None):
    record = read(path)
    if expected_signature and record["inference_signature"] != expected_signature:
        raise ValueError(f"Stale evaluation record: {path}")
    for output in record["outputs"].values():
        if sha(local(output["path"])) != output["sha256"]:
            raise ValueError("Saved evaluation image changed")
    return record


def verify_telea(row):
    """Recompute Telea from degraded pixels, without using the clean reference."""
    import cv2
    import numpy as np
    path = OUT / "telea" / row["id"] / "record.json"
    audited = read(OUT / "telea_audit.json")
    if (audited["status"] != "passed" or audited["protocol_sha256"] != sha(OUT / "protocol.json")
            or audited["records"] != 228 or audited["train_records"] != 192 or audited["dev_records"] != 36
            or audited["prior_dev_pixel_matches"] != 36
            or audited["telea_config_sha256"] != sha(OUT / "telea_config.json")
            or audited["record_sha256"].get(relative(path)) != sha(path)):
        raise ValueError("Complete audited Telea cache is missing or changed")
    record = read(path)
    if any(record[key] != row[key] for key in ("id", "source_id", "group", "level")):
        raise ValueError("Telea input identity changed")
    if record["data_hashes"] != {role: row[role + "_sha256"] for role in ("clean", "degraded", "mask")}:
        raise ValueError("Telea input hash provenance changed")
    asset = record["outputs"]["writeback"]
    if sha(local(asset["path"])) != asset["sha256"]:
        raise ValueError("Telea cache image changed")
    degraded = np.asarray(picture(local(row["degraded_path"])))
    mask = np.asarray(picture(local(row["mask_path"]), "L"))
    expected = cv2.inpaint(degraded, mask, 3, cv2.INPAINT_TELEA)
    image = picture(local(asset["path"]))
    if image.size != (512, 512) or not np.array_equal(expected, np.asarray(image)):
        raise ValueError("Telea cache differs from native radius3 OpenCV reconstruction")
    if not np.array_equal(np.asarray(image)[mask == 0], degraded[mask == 0]):
        raise ValueError("Telea changed unmasked pixels")
    return record, image


def baselines():
    import cv2
    import numpy as np
    from PIL import Image
    frozen = verify_freeze()
    _, _, rows = protocol()
    for row in rows:
        check_sample(row)
        clean, degraded, mask = [picture(local(row[k + "_path"]), "L" if k == "mask" else "RGB") for k in ("clean", "degraded", "mask")]
        for method in REFERENCES:
            for seed in (None,):
                rsig = signature(dict(evaluation=frozen["signature"], row=row, method=method, seed=seed,
                                      telea_record_sha256=sha(OUT / "telea" / row["id"] / "record.json")))
                directory = folder(row, method, seed)
                if (directory / "record.json").exists():
                    check_record(directory / "record.json", rsig)
                    continue
                cached, output = verify_telea(row)
                provenance = dict(opencv_version=cv2.__version__, radius=3,
                                  telea_record_path=relative(OUT / "telea" / row["id"] / "record.json"),
                                  telea_record_sha256=sha(OUT / "telea" / row["id"] / "record.json"),
                                  source_writeback=cached["outputs"]["writeback"])
                score = metrics(clean, output, degraded, mask)
                if score["outside_change_mae"] not in (None, 0.0):
                    raise ValueError("Reference changed pixels outside the original mask")
                write(directory / "record.json", dict(id=row["id"], source_id=row["source_id"], level=row["level"],
                      method=method, seed=seed, inference_signature=rsig, primary_metrics=score,
                      outputs={"writeback": save_image(directory / "writeback.png", output)}, provenance=provenance))
    print(json.dumps(dict(action="baselines", status="complete", references=36)), flush=True)


def method_config(method):
    frozen = verify_freeze()
    audited = training_audit()
    cache_audit()
    arm = "C" if method == "C_zero_sd" else method
    config = dict(evaluator_signature=frozen["signature"], method=method, checkpoint=audited["verified"][arm],
                  training_audit=audited, cache_audit_sha256=sha(SD_OUT / "cache_audit.json"),
                  normalization_sha256=sha(OUT / "normalization.json"), device="cpu", checkpoint_arm=arm)
    wrapped = dict(config=config, signature=signature(config))
    path = OUT / "evaluation_configs" / (method + ".json")
    if path.exists() and read(path)["signature"] != wrapped["signature"]:
        raise ValueError("Method evaluation configuration already exists and differs")
    write(path, wrapped)
    return wrapped


def infer(method):
    import numpy as np
    from PIL import Image
    import torch
    from photo_revival.telea_residual_pilot import load_head, load_normalization, load_feature_tensor, compose_prediction
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True)
    config = method_config(method)
    audit = cache_audit()
    _, _, rows = protocol()
    arm = "C" if method == "C_zero_sd" else method
    model = load_head(MODELS / arm / "final/head.pt", device="cpu")
    checkpoint = torch.load(MODELS / arm / "final/head.pt", map_location="cpu", weights_only=True)
    if (checkpoint["arm"] != arm or checkpoint["normalization_sha256"] != config["config"]["normalization_sha256"]
            or checkpoint["training_freeze_signature"] != config["config"]["training_audit"]["training_freeze_signature"]):
        raise ValueError("Head checkpoint provenance differs from its training audit")
    if any(not bool(torch.isfinite(p).all()) for p in model.parameters()):
        raise ValueError("Nonfinite head weights")
    normalization = load_normalization(OUT / "normalization.json")
    for row in rows:
        check_sample(row)
        clean, degraded, mask = [picture(local(row[k + "_path"]), "L" if k == "mask" else "RGB") for k in ("clean", "degraded", "mask")]
        telea_record, telea_image = verify_telea(row)
        for seed in SEEDS:
            base, lora = [verify_cache(row, name, seed, audit) for name in ("base", "lora")]
            verify_pair(base, lora)
            rsig = signature(dict(config_signature=config["signature"], row=row, seed=seed))
            directory = folder(row, method, seed)
            if (directory / "record.json").exists():
                check_record(directory / "record.json", rsig)
                continue
            x, target, support = load_feature_tensor(row, arm, normalization, CACHE, seed=seed, verify_hashes=True)
            if method == "C_zero_sd":
                x[7:] = 0
            if x.shape != (14, 512, 512) or not bool(torch.isfinite(x).all()):
                raise ValueError("Invalid native-resolution head input")
            if (method in ("A", "C_zero_sd")) != bool((x[7:] == 0).all()):
                raise ValueError("SD feature ablation differs from the predeclared method")
            expected_rgb = torch.from_numpy(np.array(degraded).astype(np.float32) / 127.5 - 1).permute(2, 0, 1)
            expected_telea = torch.from_numpy(np.array(telea_image).astype(np.float32) / 127.5 - 1).permute(2, 0, 1)
            if (not torch.equal(x[:3], expected_rgb) or not torch.equal(x[3:6], expected_telea)
                    or not torch.equal(x[6:7], support)):
                raise ValueError("Original image or native mask channel differs")
            del target  # Clean reference is never passed to the reconstruction head.
            started = time.perf_counter()
            with torch.inference_mode():
                prediction, delta = model(x.unsqueeze(0), return_delta=True)
            elapsed = time.perf_counter() - started
            if prediction.shape != (1, 3, 512, 512) or not bool(torch.isfinite(prediction).all()):
                raise ValueError("Head output shape or values invalid")
            if float(prediction.min()) < 0 or float(prediction.max()) > 1:
                raise ValueError("Head prediction must remain in clipped RGB range")
            if (not bool(torch.isfinite(delta).all()) or float(delta.abs().max()) > 64 / 255 + 1e-7
                    or not torch.equal(prediction, ((x[None, 3:6] + 1) / 2 + delta).clamp(0, 1))):
                raise ValueError("Prediction differs from bounded Telea residual construction")
            raw = Image.fromarray(np.clip(np.rint(prediction[0].permute(1, 2, 0).numpy() * 255), 0, 255).astype(np.uint8))
            final = Image.fromarray(compose_prediction(prediction, np.asarray(degraded), np.asarray(mask) > 0))
            score = metrics(clean, final, degraded, mask)
            if score["outside_change_mae"] not in (None, 0.0):
                raise ValueError("Head composition changed unmasked pixels")
            outputs = {name: save_image(directory / (name + ".png"), image) for name, image in (("raw_native", raw), ("writeback", final))}
            stats = dict(device="cpu", seconds=elapsed, input_tensor_sha256=hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest(),
                         sd_features_zero=bool((x[7:] == 0).all()), base_cache_signature=base["cache_signature"],
                         max_absolute_delta_0_1=float(delta.abs().max()),
                         telea_record_sha256=sha(OUT / "telea" / row["id"] / "record.json"),
                         lora_cache_signature=lora["cache_signature"], checkpoint_arm=arm, same_checkpoint_diagnostic=method == "C_zero_sd")
            write(directory / "record.json", dict(id=row["id"], source_id=row["source_id"], level=row["level"], method=method,
                  seed=seed, inference_signature=rsig, config_signature=config["signature"], outputs=outputs,
                  primary_metrics=score, raw_metrics=metrics(clean, raw, degraded, mask), stats=stats))
            print(json.dumps(dict(method=method, id=row["id"], seed=seed, masked_mse=score["masked_mse"], seconds=elapsed)), flush=True)


def aggregate(records, score_key):
    grouped = defaultdict(list)
    for record in records:
        if score_key in record:
            grouped[(record["source_id"], record["method"])].append(record)
    sources = []
    for (source, method), members in sorted(grouped.items()):
        expected = 3 if method == "telea" else 6
        if len(members) != expected:
            continue
        if len({(r["id"], r["seed"]) for r in members}) != expected or {r["level"] for r in members} != {"light", "medium", "heavy"}:
            raise ValueError("Duplicate or incomplete source observations")
        result = dict(source_id=source, method=method, observations=expected)
        for name in METRICS:
            values = [r[score_key][name] for r in members if r[score_key][name] is not None]
            result[name] = sum(values) / len(values) if values else None
        sources.append(result)
    means = {}
    for method in (*REFERENCES, *ARMS, *DIAGNOSTICS):
        members = [r for r in sources if r["method"] == method]
        if members:
            means[method] = dict(n_sources=len(members))
            for name in METRICS:
                values = [r[name] for r in members if r[name] is not None]
                means[method][name] = sum(values) / len(values) if values else None
    return sources, means


def comparisons(sources):
    import numpy as np
    lookup = {(r["source_id"], r["method"]): r for r in sources}
    result = {}
    pairs = [("C", baseline) for baseline in ("telea", "A", "B")]
    pairs += [("B", "A"), ("C_zero_sd", "C")]
    for candidate, baseline in pairs:
        ids = sorted(s for s, method in lookup if method == candidate and (s, baseline) in lookup)
        if not ids:
            continue
        delta = np.asarray([lookup[(s, candidate)]["masked_mse"] - lookup[(s, baseline)]["masked_mse"] for s in ids])
        base = float(np.mean([lookup[(s, baseline)]["masked_mse"] for s in ids]))
        draws = delta[np.random.default_rng(20261018).integers(0, len(ids), size=(10000, len(ids)))].mean(axis=1)
        result[candidate + "_minus_" + baseline] = dict(candidate=candidate, baseline=baseline, n_sources=len(ids),
            mean_masked_mse_delta=float(delta.mean()), reduction_percent=None if base == 0 else float(-100 * delta.mean() / base),
            source_wins=int((delta < 0).sum()), bootstrap95=np.quantile(draws, [.025, .975]).tolist(),
            bootstrap_replicates=10000, bootstrap_seed=20261018,
            diagnostic_only=candidate == "C_zero_sd", unit="photo source mean over3 levels and2 inference seeds")
    return result


def report(require_complete=False):
    import numpy as np
    frozen = verify_freeze()
    audited = cache_audit()
    p, _, rows = protocol()
    records, missing = [], []
    paired = 0
    configs = {}
    for method in (*ARMS, *DIAGNOSTICS):
        path = OUT / "evaluation_configs" / (method + ".json")
        if path.exists():
            value = read(path)
            if signature(value["config"]) != value["signature"] or value["config"]["evaluator_signature"] != frozen["signature"]:
                raise ValueError("Invalid method configuration")
            checkpoint = value["config"]["checkpoint"]
            if (sha(local(checkpoint["checkpoint_path"])) != checkpoint["checkpoint_sha256"]
                    or sha(OUT / "normalization.json") != value["config"]["normalization_sha256"]
                    or sha(SD_OUT / "cache_audit.json") != value["config"]["cache_audit_sha256"]):
                raise ValueError("Model, normalization, or cache changed after inference")
            configs[method] = value
    for row in rows:
        check_sample(row)
        clean, degraded, mask = [picture(local(row[k + "_path"]), "L" if k == "mask" else "RGB") for k in ("clean", "degraded", "mask")]
        telea_cache, telea_image = verify_telea(row)
        for seed in SEEDS:
            base, lora = [verify_cache(row, method, seed, audited) for method in ("base", "lora")]
            verify_pair(base, lora)
            paired += 1
        for method in (*REFERENCES, *ARMS, *DIAGNOSTICS):
            for seed in ((None,) if method == "telea" else SEEDS):
                path = folder(row, method, seed) / "record.json"
                if not path.exists():
                    missing.append(dict(id=row["id"], method=method, seed=seed))
                    continue
                if method in REFERENCES:
                    expected = signature(dict(evaluation=frozen["signature"], row=row, method=method, seed=seed,
                                              telea_record_sha256=sha(OUT / "telea" / row["id"] / "record.json")))
                else:
                    expected = signature(dict(config_signature=configs[method]["signature"], row=row, seed=seed))
                record = check_record(path, expected)
                if tuple(record[key] for key in ("id", "source_id", "level", "method", "seed")) != (row["id"], row["source_id"], row["level"], method, seed):
                    raise ValueError("Evaluation record identity mismatch")
                for output_name, metric_name in (("writeback", "primary_metrics"), ("raw_native", "raw_metrics")):
                    if output_name not in record["outputs"]:
                        continue
                    recalculated = metrics(clean, picture(local(record["outputs"][output_name]["path"])), degraded, mask)
                    for name in METRICS:
                        a, b = recalculated[name], record[metric_name][name]
                        if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-9):
                            raise ValueError(f"Saved-pixel metric differs: {path}:{name}")
                output = np.asarray(picture(local(record["outputs"]["writeback"]["path"])))
                if record["primary_metrics"]["outside_change_mae"] not in (None, 0.0):
                    raise ValueError("Saved final output changes unmasked pixels")
                if method in (*ARMS, *DIAGNOSTICS):
                    raw = np.asarray(picture(local(record["outputs"]["raw_native"]["path"])))
                    rebuilt = np.asarray(degraded).copy()
                    support = np.asarray(mask) > 0
                    rebuilt[support] = raw[support]
                    if not np.array_equal(output, rebuilt):
                        raise ValueError("Head output differs from raw residual RGB plus exact outside writeback")
                    if np.abs(raw.astype(np.int16) - np.asarray(telea_image).astype(np.int16)).max() > 64:
                        raise ValueError("Saved pixel correction exceeds the frozen64/255 bound")
                    if record["stats"]["telea_record_sha256"] != sha(OUT / "telea" / row["id"] / "record.json"):
                        raise ValueError("Head inference used a different Telea image")
                elif method == "telea":
                    if not np.array_equal(output, np.asarray(telea_image)):
                        raise ValueError("Telea evaluation reference differs from the head input image")
                records.append(record)
    lookup = {(r["id"], r["method"], r["seed"]): r for r in records}
    duplicate_checks = {"A": 0, "C_zero_sd": 0}
    for row in rows:
        for method in ("A", "C_zero_sd"):
            arms = [lookup.get((row["id"], method, seed)) for seed in SEEDS]
            if all(arms):
                if any(arms[0]["outputs"][name]["sha256"] != arms[1]["outputs"][name]["sha256"] for name in ("writeback", "raw_native")):
                    raise ValueError(f"{method} must be identical for both SD inference seeds")
                if arms[0]["stats"]["input_tensor_sha256"] != arms[1]["stats"]["input_tensor_sha256"]:
                    raise ValueError(f"{method}'s supposedly absent SD features changed its input")
                duplicate_checks[method] += 1
    source, means = aggregate(records, "primary_metrics")
    raw_source, raw_means = aggregate(records, "raw_metrics")
    contrasts = comparisons(source)
    gate = None
    if not missing:
        training_audit()
        contributions = {}
        for baseline in ("A", "B"):
            comparison = contrasts["C_minus_" + baseline]
            if baseline == "A":
                contributions["C_vs_A_at_least5pct"] = comparison["reduction_percent"] is not None and comparison["reduction_percent"] >= 5.0
            else:
                contributions["C_vs_B_lower_masked_mse"] = comparison["mean_masked_mse_delta"] < 0
            contributions[f"C_vs_{baseline}_at_least8_of12_sources"] = comparison["source_wins"] >= 8
        comparison = contrasts["C_minus_telea"]
        practical = dict(C_vs_telea_at_least5pct=comparison["reduction_percent"] is not None and comparison["reduction_percent"] >= 5.0,
                         C_vs_telea_at_least8_of12_sources=comparison["source_wins"] >= 8)
        practical.update({f"C_full_mse_no_worse_than_{baseline}": means["C"]["full_mse"] <= means[baseline]["full_mse"]
                          for baseline in ("telea", "A", "B")})
        practical["all_methods_outside_unchanged"] = all(r["primary_metrics"]["outside_change_mae"] in (None, 0.0) for r in records)
        gate = dict(contribution_status="passed" if all(contributions.values()) else "not_passed", contribution_clauses=contributions,
                    practical_status="passed" if all(practical.values()) else "not_passed", practical_clauses=practical,
                    eligible_for_scale_up=all(contributions.values()) and all(practical.values()),
                    statement="Observed development screening only; diagnostic C_zero_sd cannot establish SD contribution or change the gate")
    summary = dict(status="complete" if not missing else "incomplete", protocol_sha256=sha(OUT / "protocol.json"),
        evaluator_signature=frozen["signature"], expected_head_predictions=216, observed_head_predictions=sum(r["method"] in ARMS for r in records),
        expected_diagnostic_predictions=72, observed_diagnostic_predictions=sum(r["method"] in DIAGNOSTICS for r in records),
        expected_references=36, observed_references=sum(r["method"] in REFERENCES for r in records), missing=missing,
        paired_cache_checks=paired, deterministic_identical_seed_checks=duplicate_checks, means=means, raw_means=raw_means,
        source_metrics=source, raw_source_metrics=raw_source, contrasts=contrasts, gate=gate,
        preselected_visual_review=p.get("preselected_visual_review"), limits=LIMITS)
    write(OUT / "evaluation_summary.json", summary)
    write(OUT / "evaluation_records.json", records)
    render_report(summary, rows, lookup)
    if require_complete and missing:
        raise ValueError(f"Evaluation incomplete: {len(missing)} missing records")
    print(json.dumps(dict(status=summary["status"], gate=gate, missing=len(missing)), ensure_ascii=False), flush=True)
    return summary


def render_report(summary, rows, lookup):
    def link(path):
        return quote(os.path.relpath(Path(path), OUT).replace("\\", "/"), safe="/:.")
    def number(value):
        return "—" if value is None else f"{value:.3f}"
    parts = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Telea＋SDXL＋LoRA 局部修正四组对照</title>',
        '<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1600px;margin:30px auto;padding:0 20px;background:#f5f7fa;color:#17212d}table{border-collapse:collapse;width:100%;background:white}th,td{padding:10px;text-align:left;border-bottom:1px solid #dde3ea}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:8px}figure{margin:0;background:white;padding:8px}img{width:100%;height:220px;object-fit:contain}details,section{margin:22px 0}.note{background:#e8eef7;padding:14px}small{color:#526171}</style>',
        '<h1>Telea＋SDXL＋LoRA：局部残差修正四组对照</h1>',
        f'<p class="note">状态：{html.escape(summary["status"])}；三个训练头 {summary["observed_head_predictions"]}/216；关闭SD诊断 {summary["observed_diagnostic_predictions"]}/72；Telea参照 {summary["observed_references"]}/36。来源等权，统计单位为12个照片来源。</p>',
        '<p>主对照为Telea、A、B、C。三个头采用相同结构、初始化、数据及1500更新预算；A使用原图、Telea与掩码；B额外使用基础SD信息；C额外使用旧SD＋LoRA信息。SD组件冻结，仅训练修正头。头从零修正开始，在原生512尺寸对Telea预测每通道最多64/255的修正，裁剪至[0,1]，掩码外按原图写回。</p>',
        '<table><tr><th>方法</th><th>来源</th><th>破损MSE↓</th><th>整图PSNR↑</th><th>SSIM↑</th><th>整图MSE↓</th></tr>']
    for method in (*REFERENCES, *ARMS, *DIAGNOSTICS):
        value = summary["means"].get(method)
        if value:
            parts.append(f'<tr><td>{LABELS[method]}</td><td>{value["n_sources"]}</td><td>{number(value["masked_mse"])}</td><td>{number(value["full_psnr_db"])}</td><td>{number(value["full_ssim"])}</td><td>{number(value["full_mse"])}</td></tr>')
    parts += ['</table><h2>预设门槛</h2><pre>' + html.escape(json.dumps(summary["gate"], ensure_ascii=False, indent=2)) + '</pre>',
              '<h2>照片来源配对对照</h2><table><tr><th>对照</th><th>MSE下降%</th><th>胜出来源</th><th>平均MSE差与来源bootstrap95%区间</th></tr>']
    for item in summary["contrasts"].values():
        parts.append(f'<tr><td>{LABELS[item["candidate"]]} 对 {LABELS[item["baseline"]]}</td><td>{number(item["reduction_percent"])}</td><td>{item["source_wins"]}/{item["n_sources"]}</td><td>{number(item["mean_masked_mse_delta"])} [{number(item["bootstrap95"][0])}, {number(item["bootstrap95"][1])}]</td></tr>')
    parts += ['</table><h2>范围与限制</h2><ul>' + ''.join('<li>' + html.escape(value) + '</li>' for value in LIMITS) + '</ul>',
              '<p><a href="protocol.json">冻结协议</a> · <a href="evaluation_freeze.json">评价方法冻结</a> · <a href="evaluation_summary.json">完整汇总</a> · <a href="evaluation_records.json">所有记录及图像hash</a></p>']
    def gallery(row, seed):
        panels = [("干净配对参考", local(row["clean_path"])), ("破损输入", local(row["degraded_path"]))]
        for method in ("telea", *ARMS):
            record = lookup.get((row["id"], method, None if method == "telea" else seed))
            if record:
                panels.append((LABELS[method] + " · MSE " + number(record["primary_metrics"]["masked_mse"]), local(record["outputs"]["writeback"]["path"])))
        value = '<div class="grid">' + ''.join(f'<figure><a href="{link(path)}"><img loading="lazy" src="{link(path)}"></a><figcaption>{html.escape(label)}</figcaption></figure>' for label, path in panels) + '</div>'
        diagnostic = lookup.get((row["id"], "C_zero_sd", seed))
        if diagnostic:
            value += '<p><small><a href="' + link(local(diagnostic["outputs"]["writeback"]["path"])) + '">同一C权重关闭SD输入的诊断图（不替代A对照）</a></small></p>'
        return value
    choices = summary.get("preselected_visual_review") or {}
    choices = choices.get("samples", []) if isinstance(choices, dict) else choices
    sample_lookup = {row["id"]: row for row in rows}
    if choices:
        parts.append('<h2>训练前预选样本</h2>')
        for choice in choices:
            row = sample_lookup[choice["id"]]
            parts.append('<section><h3>' + html.escape(row["id"]) + '</h3>' + gallery(row, choice.get("seed", 42)) + '</section>')
    parts.append('<h2>全部36对 · 两个推理种子</h2>')
    for row in rows:
        parts.append('<details><summary>' + html.escape(row["source_id"] + " / " + row["id"]) + '</summary>')
        for seed in SEEDS:
            parts.append('<h3>seed ' + str(seed) + '</h3>' + gallery(row, seed))
        parts.append('</details>')
    parts.append('</html>')
    (OUT / "index.html").write_text("\n".join(parts), encoding="utf-8")


def self_test():
    """CPU-only analytic checks, with no trained model or result-file writes."""
    import numpy as np
    from PIL import Image
    _, train, dev = protocol()
    assert len(train) == 192 and len(dev) == 36
    clean = np.zeros((8, 8, 3), dtype=np.uint8)
    result = clean.copy()
    result[:4, :4] = 10
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[:4, :4] = 255
    score = metrics(Image.fromarray(clean), Image.fromarray(result), Image.fromarray(clean), Image.fromarray(mask))
    assert score["masked_mse"] == 100 and score["full_mse"] == 25 and score["outside_change_mae"] == 0
    records = []
    for source in ("s1", "s2"):
        for method in ("A", "B", "C", "telea"):
            for level in ("light", "medium", "heavy"):
                for seed in ((None,) if method == "telea" else SEEDS):
                    value = {"A": 100.0, "B": 90.0, "C": 80.0, "telea": 70.0}[method]
                    scores = {key: value for key in METRICS}
                    records.append(dict(id=source + level, source_id=source, level=level, seed=seed,
                                        method=method, primary_metrics=scores))
    sources, means = aggregate(records, "primary_metrics")
    contrast = comparisons(sources)
    assert means["C"]["n_sources"] == 2 and means["C"]["masked_mse"] == 80
    assert contrast["C_minus_A"]["reduction_percent"] == 20
    assert contrast["C_minus_B"]["source_wins"] == 2 and contrast["C_minus_telea"]["source_wins"] == 0
    assert contrast["C_minus_A"]["bootstrap95"] == [-20.0, -20.0]
    print(json.dumps(dict(status="passed", device="cpu", writes=0,
                         checks=["frozen sample identities", "analytic uint8 mask/full errors", "source aggregation",
                                 "paired contrasts", "source bootstrap"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--baselines", action="store_true")
    action.add_argument("--method", choices=(*ARMS, *DIAGNOSTICS))
    action.add_argument("--report", action="store_true")
    action.add_argument("--self-test", action="store_true")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.freeze:
        print(json.dumps(dict(frozen=freeze_evaluation()["signature"])), flush=True)
    elif args.baselines:
        baselines()
    elif args.method:
        infer(args.method)
    else:
        report(args.require_complete)


if __name__ == "__main__":
    main()
